// General-purpose FP64 CUDA swept polyline clearance and 92-direction
// convex-hull separating-plane evaluator.
//
// Evaluates certified continuous non-intersection margins for M active 3D
// piecewise-Legendre polylines over a static configuration or a swept [0, 1]
// time interval:
//   1. Piecewise-Legendre centerline endpoint evaluation on GPU.
//   2. Signed capsule clearance and foreign-anchor exclusion margins at both
//      interval endpoints, plus cell midpoint/radius construction.
//   3. 16-cell axis-aligned bounding-box (AABB) broad-phase with fail-closed
//      block-pair buffer overflow detection (dedicated status code -4).
//   4. 256-thread-per-tile (16x16) narrow-phase exact 8-corner swept box
//      projection with per-wire-pair canonical (u, v) reduction, canonical
//      early-stop when planes are disabled, and optional 92-direction
//      convex-hull separating-plane audit (8 vertices, 28 edge closest points,
//      and 56 two-sided face normals with downward-rounded unit normalization
//      (1 - 64 * DBL_EPS) / norm and certified IEEE-754 dot-product, cost,
//      and subtraction rounding bounds).
//
// Compiled with nvcc -O3 -std=c++17 --fmad=false and libcudart only.

#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

constexpr double DBL_EPS = 2.220446049250313080847263336181640625e-16;
constexpr double DBL_MIN_VAL = std::numeric_limits<double>::min();
constexpr double DBL_MAX_VAL = std::numeric_limits<double>::max();
constexpr double UNIT_SCALE = 1.0 - 64.0 * DBL_EPS;
constexpr double DOT_ERR_REL = 8.0 * DBL_EPS;
constexpr double DOT_ERR_ABS = 8.0 * DBL_MIN_VAL;
constexpr double UPPER_NORM_SCALE = 1.0 + 8.0 * DBL_EPS;
constexpr double DOWN_NORM_SCALE = 1.0 - 8.0 * DBL_EPS;
constexpr double EXTRA_BOX = 1.0e-10;
constexpr double SELF_PRUNE_RADIUS = 0.20;
constexpr double SELF_PRUNE_BEND = 0.75;
constexpr double SELF_ARC_EXCLUSION = 0.25;
constexpr int AABB_BLK = 16;

constexpr int SC_OK = 0;
constexpr int SC_ERR_INVALID_ARG = -1;
constexpr int SC_ERR_INVALID_TABLE = -2;
constexpr int SC_ERR_INVALID_INDEX = -3;
constexpr int SC_ERR_OVERFLOW = -4;
constexpr int SC_ERR_INVALID_CONSTANTS = -5;
constexpr int SC_ERR_INVALID_CAPACITY = -6;

#define SC_CUDA_CHECK(call)                                          \
    do {                                                             \
        const cudaError_t sc_err__ = (call);                         \
        if (sc_err__ != cudaSuccess) {                               \
            return -(1000 + static_cast<int>(sc_err__));             \
        }                                                            \
    } while (0)

template <typename T>
inline void sc_free(T*& ptr) {
    if (ptr != nullptr) {
        cudaFree(ptr);
        ptr = nullptr;
    }
}

// Atomic min/max for IEEE-754 FP64 using CAS on uint64_t bit representation.
__device__ __forceinline__ void atomicMinDouble(double* addr, double val) {
    unsigned long long* ull = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *ull;
    while (true) {
        const double cur = __longlong_as_double(static_cast<long long>(old));
        if (!(val < cur)) break;
        const unsigned long long assumed = old;
        old = atomicCAS(
            ull,
            assumed,
            static_cast<unsigned long long>(__double_as_longlong(val))
        );
        if (old == assumed) break;
    }
}

__device__ __forceinline__ void atomicMaxDouble(double* addr, double val) {
    unsigned long long* ull = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *ull;
    while (true) {
        const double cur = __longlong_as_double(static_cast<long long>(old));
        if (!(val > cur)) break;
        const unsigned long long assumed = old;
        old = atomicCAS(
            ull,
            assumed,
            static_cast<unsigned long long>(__double_as_longlong(val))
        );
        if (old == assumed) break;
    }
}

// ============================================================================
// Kernel 1: Piecewise-Legendre Polyline Centerline Evaluation
// ============================================================================
// Evaluates column 0 of base/blocks for all `n_active` polylines at `n_pts`
// sample points:
//   base:   [n_wires, n_segs + 1, 3, d_cols]
//   blocks: [n_wires, n_segs, degree, 3, d_cols]
__global__ void k_eval_polyline_pos_fp64(
    int n_active,
    const int* __restrict__ active_ids,  // [n_active]
    int n_pts,
    int n_segs,
    int degree,
    int d_cols,
    const double* __restrict__ base,
    const double* __restrict__ blocks,
    const int* __restrict__ seg_idx,     // [n_pts]
    const double* __restrict__ weights,  // [n_pts, degree]
    double* __restrict__ xyz_out         // [n_active, n_pts, 3]
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(n_active) * static_cast<size_t>(n_pts);
    if (tid >= total) return;

    const int aw = static_cast<int>(tid / static_cast<size_t>(n_pts));
    const int pt = static_cast<int>(tid % static_cast<size_t>(n_pts));
    const int w = active_ids[aw];
    const int seg = seg_idx[pt];
    const double* Wp = weights + static_cast<size_t>(pt) * static_cast<size_t>(degree);

    const size_t dc = static_cast<size_t>(d_cols);
    const size_t base_off =
        (static_cast<size_t>(w) * static_cast<size_t>(n_segs + 1) + static_cast<size_t>(seg))
        * 3u * dc;
    const size_t blk_off =
        (static_cast<size_t>(w) * static_cast<size_t>(n_segs) + static_cast<size_t>(seg))
        * static_cast<size_t>(degree) * 3u * dc;

    double p0 = base[base_off + 0u * dc];
    double p1 = base[base_off + 1u * dc];
    double p2 = base[base_off + 2u * dc];
    for (int l = 0; l < degree; ++l) {
        const double wl = Wp[l];
        const size_t lo = blk_off + static_cast<size_t>(l) * 3u * dc;
        p0 += wl * blocks[lo + 0u * dc];
        p1 += wl * blocks[lo + 1u * dc];
        p2 += wl * blocks[lo + 2u * dc];
    }

    double* dst = xyz_out + tid * 3u;
    dst[0] = p0;
    dst[1] = p1;
    dst[2] = p2;
}

// Exact IEEE-754 nextafter(x, +inf) / nextafter(x, -inf) for finite x.
__device__ __forceinline__ double nextup_finite(double x) {
    if (x == 0.0) return __longlong_as_double(1LL);
    unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(x));
    bits = (x > 0.0) ? (bits + 1ULL) : (bits - 1ULL);
    return __longlong_as_double(static_cast<long long>(bits));
}

__device__ __forceinline__ double nextdown_finite(double x) {
    if (x == 0.0) return __longlong_as_double(static_cast<long long>(0x8000000000000001ULL));
    unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(x));
    bits = (x > 0.0) ? (bits - 1ULL) : (bits + 1ULL);
    return __longlong_as_double(static_cast<long long>(bits));
}

// Conservative upward-rounded addition for non-negative operands (exact on 0.0).
__device__ __forceinline__ double add_up_nonneg(double a, double b) {
    if (isnan(a) || isnan(b)) return CUDART_INF;
    if (a == 0.0) return b;
    if (b == 0.0) return a;
    const double s = a + b;
    return isfinite(s) ? nextup_finite(s) : CUDART_INF;
}

// Conservative upward-rounded multiplication for non-negative operands (exact on 0.0).
__device__ __forceinline__ double mul_up_nonneg(double a, double b) {
    if (isnan(a) || isnan(b)) return CUDART_INF;
    if (a == 0.0 || b == 0.0) return 0.0;
    const double p = a * b;
    return isfinite(p) ? nextup_finite(p) : CUDART_INF;
}

// Conservative downward-rounded subtraction (<= a - b in exact extended reals).
__device__ __forceinline__ double sub_down(double a, double b) {
    if (isnan(a) || isnan(b)) return -CUDART_INF;
    if (isfinite(a) && isfinite(b)) {
        if (a == b) return 0.0;
        const double d = a - b;
        if (isfinite(d)) return nextdown_finite(d);
        return (d > 0.0) ? DBL_MAX_VAL : -CUDART_INF;
    }
    if (a == CUDART_INF && b != CUDART_INF) return CUDART_INF;
    return -CUDART_INF;
}

// Conservative upward-rounded subtraction (>= a - b in exact extended reals).
__device__ __forceinline__ double sub_up(double a, double b) {
    if (isnan(a) || isnan(b)) return CUDART_INF;
    if (isfinite(a) && isfinite(b)) {
        if (a == b) return 0.0;
        if (a == 0.0) return -b;
        if (b == 0.0) return a;
        const double d = a - b;
        if (isfinite(d)) return nextup_finite(d);
        return (d < 0.0) ? -DBL_MAX_VAL : CUDART_INF;
    }
    if (a == -CUDART_INF && b != -CUDART_INF) return -CUDART_INF;
    return CUDART_INF;
}

// Conservative upward-rounded addition (>= a + b in exact extended reals).
__device__ __forceinline__ double add_up_signed(double a, double b) {
    if (isnan(a) || isnan(b)) return CUDART_INF;
    if (isfinite(a) && isfinite(b)) {
        if (b == 0.0) return a;
        if (a == 0.0) return b;
        if (a == -b) return 0.0;
        const double s = a + b;
        if (isfinite(s)) return nextup_finite(s);
        return (s < 0.0) ? -DBL_MAX_VAL : CUDART_INF;
    }
    if ((a == -CUDART_INF && b != CUDART_INF) || (b == -CUDART_INF && a != CUDART_INF)) {
        return -CUDART_INF;
    }
    return CUDART_INF;
}

// NaN-safe conservative maximum (returns +inf if either operand is NaN).
__device__ __forceinline__ double max_up(double a, double b) {
    if (isnan(a) || isnan(b)) return CUDART_INF;
    return fmax(a, b);
}

// Overflow- and underflow-safe 3D Euclidean norm.
// Fast path (1e-100 <= max|v| <= 1e100) uses exact sqrt((x^2 + y^2) + z^2) with
// zero extra divisions; extreme magnitudes rescale by max|v|.
__device__ __forceinline__ double norm3_safe(double x, double y, double z) {
    if (!isfinite(x) || !isfinite(y) || !isfinite(z)) return CUDART_INF;
    const double m = fmax(fabs(x), fmax(fabs(y), fabs(z)));
    if (m == 0.0) return 0.0;
    if (!isfinite(m)) return CUDART_INF;
    if (m > 1.0e100 || m < 1.0e-100) {
        const double sx = x / m;
        const double sy = y / m;
        const double sz = z / m;
        return m * sqrt((sx * sx + sy * sy) + sz * sz);
    }
    return sqrt((x * x + y * y) + z * z);
}

// Unconditional upward bound on exact ||a - b||_2 (exact 0.0 when equal, +inf on non-finite).
__device__ __forceinline__ double norm3_up_diff(
    double ax, double ay, double az,
    double bx, double by, double bz
) {
    if (!isfinite(ax) || !isfinite(ay) || !isfinite(az)
        || !isfinite(bx) || !isfinite(by) || !isfinite(bz)) {
        return CUDART_INF;
    }
    const double dx = ax - bx;
    const double dy = ay - by;
    const double dz = az - bz;
    if (!isfinite(dx) || !isfinite(dy) || !isfinite(dz)) return CUDART_INF;
    if (dx == 0.0 && dy == 0.0 && dz == 0.0) return 0.0;
    return mul_up_nonneg(norm3_safe(dx, dy, dz), UPPER_NORM_SCALE);
}

// Unconditional downward bound on exact ||(x, y, z)||_2 for finite coordinates.
// Returns -inf if any input is non-finite (fail-closed),
// nextdown_finite(DBL_MAX_VAL * DOWN_NORM_SCALE) if finite inputs overflow the
// Euclidean norm (since norm3_safe can round up by ~5u and overflow even when
// the exact norm is slightly below DBL_MAX), exact 0.0 on zero, and
// nextdown_finite(norm3_safe * DOWN_NORM_SCALE) otherwise.
__device__ __forceinline__ double norm3_lo_finite(double x, double y, double z) {
    if (!isfinite(x) || !isfinite(y) || !isfinite(z)) return -CUDART_INF;
    const double n = norm3_safe(x, y, z);
    if (!isfinite(n)) return nextdown_finite(DBL_MAX_VAL * DOWN_NORM_SCALE);
    if (n == 0.0) return 0.0;
    return fmax(0.0, nextdown_finite(n * DOWN_NORM_SCALE));
}

// Unconditional downward bound on exact ||a - b||_2 for finite 3D endpoints.
// Covers both endpoint-subtraction RN error (<= u) and norm3_safe error (<= 5u)
// via DOWN_NORM_SCALE = 1 - 8*DBL_EPS = 1 - 16u plus nextdown_finite.
// Returns -inf on non-finite inputs (fail-closed) and
// nextdown_finite(DBL_MAX_VAL * DOWN_NORM_SCALE) when finite coordinate
// differences or norm3_safe overflow to +inf.
__device__ __forceinline__ double norm3_lo_diff(
    double ax, double ay, double az,
    double bx, double by, double bz
) {
    if (!isfinite(ax) || !isfinite(ay) || !isfinite(az)
        || !isfinite(bx) || !isfinite(by) || !isfinite(bz)) {
        return -CUDART_INF;
    }
    const double dx = ax - bx;
    const double dy = ay - by;
    const double dz = az - bz;
    if (!isfinite(dx) || !isfinite(dy) || !isfinite(dz)) {
        return nextdown_finite(DBL_MAX_VAL * DOWN_NORM_SCALE);
    }
    const double n = norm3_safe(dx, dy, dz);
    if (!isfinite(n)) return nextdown_finite(DBL_MAX_VAL * DOWN_NORM_SCALE);
    if (n == 0.0) return 0.0;
    return fmax(0.0, nextdown_finite(n * DOWN_NORM_SCALE));
}

// Knuth's Error-Free Transformation TwoDiff: s + e = x - y exactly when finite.
__device__ __forceinline__ void two_diff(double x, double y, double& s, double& e) {
    s = x - y;
    const double bb = s - x;
    e = (x - (s - bb)) - (y + bb);
}

// Unconditional upward bound on exact |(a1 - a0) - (b1 - b0)| via Knuth TwoDiff.
__device__ __forceinline__ double abs_rel_motion_comp(
    double a0, double a1, double b0, double b1
) {
    if (!isfinite(a0) || !isfinite(a1) || !isfinite(b0) || !isfinite(b1)) {
        return CUDART_INF;
    }
    double da_hi, da_lo, db_hi, db_lo, hi, e1, lo_s, lo_e;
    two_diff(a1, a0, da_hi, da_lo);
    two_diff(b1, b0, db_hi, db_lo);
    if (!isfinite(da_hi) || !isfinite(da_lo) || !isfinite(db_hi) || !isfinite(db_lo)) {
        return CUDART_INF;
    }
    two_diff(da_hi, db_hi, hi, e1);
    two_diff(da_lo, db_lo, lo_s, lo_e);
    if (!isfinite(hi) || !isfinite(e1) || !isfinite(lo_s) || !isfinite(lo_e)) {
        return CUDART_INF;
    }
    if (hi == 0.0 && e1 == 0.0 && lo_s == 0.0 && lo_e == 0.0) return 0.0;
    const double t = (lo_e + lo_s) + e1;
    const double val = hi + t;
    if (!isfinite(t) || !isfinite(val)) return CUDART_INF;
    const double mag_sum = add_up_nonneg(
        add_up_nonneg(fabs(hi), fabs(e1)),
        add_up_nonneg(fabs(lo_s), fabs(lo_e))
    );
    const double err_k = mul_up_nonneg(4.0 * DBL_EPS, mag_sum);
    return add_up_nonneg(fabs(val), err_k);
}

// ============================================================================
// Exact 92-Direction Convex-Hull Separating-Plane Support Function
// ============================================================================
// Tests all 8 vertices, C(8, 2) = 28 edge closest points, and C(8, 3) = 56
// face normals (both signs) using the exact downward-rounded unit scale
// (1 - 64 * DBL_EPS) / norm and deducting an unconditional IEEE-754 dot-product
// and endpoint-difference error bound (8 * DBL_EPS * abs_sum + 8 * DBL_MIN)
// via downward-rounded subtraction. Edge vectors and face cross products are
// rescaled by their max components before squaring/crossing, and any non-finite
// direction, dot product, or error bound aborts cleanly so the returned lower
// bound is always finite and >= 0 (never +inf or NaN, even at ~1e160..1e307).
__device__ __forceinline__ double gpu_support_8corners(const double p[8][3]) {
    double best = 0.0;
    auto test_dir = [&](double vx, double vy, double vz, bool both) {
        if (!isfinite(vx) || !isfinite(vy) || !isfinite(vz)) return;
        const double m = fmax(fabs(vx), fmax(fabs(vy), fabs(vz)));
        if (!(m > 0.0) || !isfinite(m)) return;
        vx /= m;
        vy /= m;
        vz /= m;
        const double norm = sqrt((vx * vx + vy * vy) + vz * vz);
        if (!(norm > 0.0) || !isfinite(norm)) return;
        const double inv_len = UNIT_SCALE / norm;
        vx *= inv_len;
        vy *= inv_len;
        vz *= inv_len;
        double lo = CUDART_INF;
        double lo_neg = CUDART_INF;
        for (int q = 0; q < 8; ++q) {
            const double px = p[q][0] * vx;
            const double py = p[q][1] * vy;
            const double pz = p[q][2] * vz;
            const double d = (px + py) + pz;
            const double abs_sum = (fabs(px) + fabs(py)) + fabs(pz);
            const double err = DOT_ERR_REL * abs_sum + DOT_ERR_ABS;
            if (!isfinite(d) || !isfinite(err)) return;
            lo = fmin(lo, sub_down(d, err));
            if (both) {
                lo_neg = fmin(lo_neg, sub_down(-d, err));
            }
        }
        if (isfinite(lo)) best = fmax(best, lo);
        if (both && isfinite(lo_neg)) best = fmax(best, lo_neg);
    };

    for (int i = 0; i < 8; ++i) {
        test_dir(p[i][0], p[i][1], p[i][2], false);
        for (int j = 0; j < i; ++j) {
            const double ux = p[j][0] - p[i][0];
            const double uy = p[j][1] - p[i][1];
            const double uz = p[j][2] - p[i][2];
            if (!isfinite(ux) || !isfinite(uy) || !isfinite(uz)) continue;
            const double um = fmax(fabs(ux), fmax(fabs(uy), fabs(uz)));
            if (!(um > 0.0) || !isfinite(um)) continue;
            const double sux = ux / um;
            const double suy = uy / um;
            const double suz = uz / um;
            const double sden = (sux * sux + suy * suy) + suz * suz;
            if (sden > 0.0 && isfinite(sden)) {
                const double pdot = (p[i][0] * sux + p[i][1] * suy) + p[i][2] * suz;
                if (isfinite(pdot)) {
                    double t = -(pdot / um) / sden;
                    if (isfinite(t)) {
                        t = fmin(1.0, fmax(0.0, t));
                        test_dir(p[i][0] + t * ux, p[i][1] + t * uy, p[i][2] + t * uz, false);
                    }
                }
            }
            for (int k = 0; k < j; ++k) {
                const double vx = p[k][0] - p[i][0];
                const double vy = p[k][1] - p[i][1];
                const double vz = p[k][2] - p[i][2];
                if (!isfinite(vx) || !isfinite(vy) || !isfinite(vz)) continue;
                const double vm = fmax(fabs(vx), fmax(fabs(vy), fabs(vz)));
                if (!(vm > 0.0) || !isfinite(vm)) continue;
                const double svx = vx / vm;
                const double svy = vy / vm;
                const double svz = vz / vm;
                test_dir(
                    suy * svz - suz * svy,
                    suz * svx - sux * svz,
                    sux * svy - suy * svx,
                    true
                );
            }
        }
    }
    return best;
}

// ============================================================================
// Kernel 2: Capsule & Foreign-Anchor Margins + Cell Midpoints / Bounding Radii
// ============================================================================
__global__ void k_swept_capsule_anchor_cells(
    int m,
    int n,
    int n_faces,
    double ds,
    double pad,
    double diam,
    double capsule_half_len,
    double capsule_radius,
    double anchor_clearance,
    const double* __restrict__ x0,       // [m, n+1, 3]
    const double* __restrict__ x1,       // [m, n+1, 3]
    const double* __restrict__ anchors,  // [m, 3]
    const double* __restrict__ sp,       // [m, n+1]
    const double* __restrict__ acc,      // [m, n+1]
    const double* __restrict__ curv,     // [m]
    double* __restrict__ cell_c,         // [m, n, 3]
    double* __restrict__ cell_r,         // [m, n]
    double* __restrict__ wire_max_r,     // [m]
    double* __restrict__ capsule_out,    // [2]
    double* __restrict__ anchor_out      // [2]
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(n + 1);
    const size_t total = static_cast<size_t>(m) * stride;
    if (tid >= total) return;

    const int i = static_cast<int>(tid / stride);
    const int j = static_cast<int>(tid % stride);
    const double sp_ij = sp[tid];
    const double half_ds = mul_up_nonneg(0.5, ds);
    const double half_diam = mul_up_nonneg(0.5, diam);
    const double cover = add_up_nonneg(add_up_nonneg(half_ds, sp_ij), pad);
    const double cap_cost = add_up_nonneg(add_up_nonneg(capsule_radius, half_diam), cover);
    const double anc_cost = add_up_nonneg(cover, add_up_nonneg(anchor_clearance, diam));

    for (int t = 0; t < n_faces; ++t) {
        const double* f = (t == 0) ? x0 : x1;
        const double px = f[3u * tid + 0u];
        const double py = f[3u * tid + 1u];
        const double pz = f[3u * tid + 2u];
        double d_capsule;
        if (!isfinite(px) || !isfinite(py) || !isfinite(pz)) {
            d_capsule = -CUDART_INF;
        } else {
            const double axial_raw = sub_down(fabs(px), capsule_half_len);
            const double axial = (axial_raw > 0.0) ? axial_raw : 0.0;
            const double d_cap_lo = norm3_lo_finite(axial, py, pz);
            d_capsule = sub_down(d_cap_lo, cap_cost);
        }
        atomicMinDouble(&capsule_out[t], d_capsule);

        if (m > 1) {
            double f_min = CUDART_INF;
            for (int l = 0; l < m; ++l) {
                if (l == i) continue;
                const double d_anc_lo = norm3_lo_diff(
                    px, py, pz,
                    anchors[3 * l + 0], anchors[3 * l + 1], anchors[3 * l + 2]
                );
                const double d_anc = sub_down(d_anc_lo, anc_cost);
                f_min = (d_anc < f_min) ? d_anc : f_min;
            }
            atomicMinDouble(&anchor_out[t], f_min);
        }
    }

    if (j > 0) {
        const size_t cid = static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(j - 1);
        const size_t prev = tid - 1u;
        const double x0_px = x0[3u * prev + 0u];
        const double x0_py = x0[3u * prev + 1u];
        const double x0_pz = x0[3u * prev + 2u];
        const double x0_cx = x0[3u * tid + 0u];
        const double x0_cy = x0[3u * tid + 1u];
        const double x0_cz = x0[3u * tid + 2u];
        const double cx = 0.5 * x0_px + 0.5 * x0_cx;
        const double cy = 0.5 * x0_py + 0.5 * x0_cy;
        const double cz = 0.5 * x0_pz + 0.5 * x0_cz;
        cell_c[3u * cid + 0u] = cx;
        cell_c[3u * cid + 1u] = cy;
        cell_c[3u * cid + 2u] = cz;

        const double e0 = norm3_up_diff(x0_px, x0_py, x0_pz, cx, cy, cz);
        const double e1 = norm3_up_diff(x0_cx, x0_cy, x0_cz, cx, cy, cz);
        double end_span = max_up(e0, e1);
        const double half_span = max_up(half_ds, end_span);
        const double sp_cell = max_up(sp[prev], sp_ij);
        if (n_faces > 1) {
            const double e10 = norm3_up_diff(
                x1[3u * prev + 0u], x1[3u * prev + 1u], x1[3u * prev + 2u],
                cx, cy, cz
            );
            const double e11 = norm3_up_diff(
                x1[3u * tid + 0u], x1[3u * tid + 1u], x1[3u * tid + 2u],
                cx, cy, cz
            );
            end_span = max_up(end_span, max_up(e10, e11));
        }
        const double acc_cell = max_up(acc[prev], acc[tid]);
        const double acc_term = mul_up_nonneg(acc_cell, 0.125);
        const double base_span = max_up(
            add_up_nonneg(half_span, sp_cell),
            add_up_nonneg(end_span, acc_term)
        );
        const double ds2 = mul_up_nonneg(ds, ds);
        const double curv_i = curv[i];
        const double curv_term =
            (curv_i == 0.0)
                ? 0.0
                : (isfinite(ds2)
                       ? mul_up_nonneg(mul_up_nonneg(curv_i, ds2), 0.125)
                       : mul_up_nonneg(mul_up_nonneg(mul_up_nonneg(curv_i, ds), ds), 0.125));
        const double r = add_up_nonneg(add_up_nonneg(base_span, curv_term), pad);
        cell_r[cid] = r;
        atomicMaxDouble(&wire_max_r[i], r);
    }
}

// ============================================================================
// Kernel 3: Build 16-Cell Axis-Aligned Bounding Boxes (AABBs)
// ============================================================================
__global__ void k_swept_build_aabbs(
    int m,
    int n,
    int n_blk,
    const double* __restrict__ cell_c,  // [m, n, 3]
    const double* __restrict__ cell_r,  // [m, n]
    double* __restrict__ blk_lo,        // [m, n_blk, 3]
    double* __restrict__ blk_hi         // [m, n_blk, 3]
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(m) * static_cast<size_t>(n_blk);
    if (tid >= total) return;

    const int w = static_cast<int>(tid / static_cast<size_t>(n_blk));
    const int b = static_cast<int>(tid % static_cast<size_t>(n_blk));
    const int begin = b * AABB_BLK;
    const int end = min(n, begin + AABB_BLK);
    double lx = CUDART_INF, ly = CUDART_INF, lz = CUDART_INF;
    double hx = -CUDART_INF, hy = -CUDART_INF, hz = -CUDART_INF;
    for (int j = begin; j < end; ++j) {
        const size_t cid = static_cast<size_t>(w) * static_cast<size_t>(n) + static_cast<size_t>(j);
        const double cx = cell_c[3u * cid + 0u];
        const double cy = cell_c[3u * cid + 1u];
        const double cz = cell_c[3u * cid + 2u];
        const double r = cell_r[cid];
        lx = fmin(lx, sub_down(cx, r));
        ly = fmin(ly, sub_down(cy, r));
        lz = fmin(lz, sub_down(cz, r));
        hx = fmax(hx, add_up_signed(cx, r));
        hy = fmax(hy, add_up_signed(cy, r));
        hz = fmax(hz, add_up_signed(cz, r));
    }
    blk_lo[3u * tid + 0u] = lx;
    blk_lo[3u * tid + 1u] = ly;
    blk_lo[3u * tid + 2u] = lz;
    blk_hi[3u * tid + 0u] = hx;
    blk_hi[3u * tid + 1u] = hy;
    blk_hi[3u * tid + 2u] = hz;
}

// ============================================================================
// Kernel 4: 16-Cell AABB Broad-Phase Overlap Discovery (Fail-Closed Overflow)
// ============================================================================
__global__ void k_swept_broadphase(
    int n_wp,
    int n,
    int n_blk,
    double ds,
    double diam,
    double layer,
    const double* __restrict__ bend,
    const double* __restrict__ wire_max_r,
    const double* __restrict__ blk_lo,
    const double* __restrict__ blk_hi,
    int max_blk_pairs,
    int* __restrict__ out_u,
    int* __restrict__ out_v,
    int* __restrict__ out_ba,
    int* __restrict__ out_bb,
    unsigned long long* __restrict__ n_out,
    int* __restrict__ overflow_flag
) {
    const int ba = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int bb = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (ba >= n_blk || bb >= n_blk) return;

    const double cutoff = add_up_nonneg(diam, layer);
    const double lim = add_up_nonneg(cutoff, EXTRA_BOX);
    const unsigned long long cap = static_cast<unsigned long long>(max_blk_pairs);

    for (int wp = static_cast<int>(blockIdx.z); wp < n_wp; wp += static_cast<int>(gridDim.z)) {
        // Exact inverse of wp = u * (u + 1) / 2 + v for 0 <= v <= u
        long long u_ll = static_cast<long long>(
            floor((sqrt(8.0 * static_cast<double>(wp) + 1.0) - 1.0) * 0.5)
        );
        if (u_ll < 0) u_ll = 0;
        while ((u_ll + 1LL) * (u_ll + 2LL) / 2LL <= static_cast<long long>(wp)) ++u_ll;
        while (u_ll * (u_ll + 1LL) / 2LL > static_cast<long long>(wp)) --u_ll;
        const int u = static_cast<int>(u_ll);
        const int v = static_cast<int>(static_cast<long long>(wp) - u_ll * (u_ll + 1LL) / 2LL);

        if (u == v) {
            if (add_up_nonneg(cutoff, add_up_nonneg(wire_max_r[u], wire_max_r[v])) < SELF_PRUNE_RADIUS
                && bend[u] < SELF_PRUNE_BEND) {
                continue;
            }
            if (bb < ba) continue;
            const int bb_end = min(n, (bb + 1) * AABB_BLK);
            const int ba_begin = ba * AABB_BLK;
            if (static_cast<double>(bb_end - ba_begin) * ds <= SELF_ARC_EXCLUSION) continue;
        }

        const size_t ida = static_cast<size_t>(u) * static_cast<size_t>(n_blk) + static_cast<size_t>(ba);
        const size_t idb = static_cast<size_t>(v) * static_cast<size_t>(n_blk) + static_cast<size_t>(bb);
        if (sub_down(blk_lo[3u * ida + 0u], blk_hi[3u * idb + 0u]) > lim
            || sub_down(blk_lo[3u * idb + 0u], blk_hi[3u * ida + 0u]) > lim) {
            continue;
        }
        if (sub_down(blk_lo[3u * ida + 1u], blk_hi[3u * idb + 1u]) > lim
            || sub_down(blk_lo[3u * idb + 1u], blk_hi[3u * ida + 1u]) > lim) {
            continue;
        }
        if (sub_down(blk_lo[3u * ida + 2u], blk_hi[3u * idb + 2u]) > lim
            || sub_down(blk_lo[3u * idb + 2u], blk_hi[3u * ida + 2u]) > lim) {
            continue;
        }

        const unsigned long long slot = atomicAdd(n_out, 1ULL);
        if (slot < cap) {
            out_u[slot] = u;
            out_v[slot] = v;
            out_ba[slot] = ba;
            out_bb[slot] = bb;
        } else {
            atomicExch(overflow_flag, 1);
        }
    }
}

// ============================================================================
// Kernel 5: Narrow-Phase 8-Corner Swept Projection & 92-Dir Separating Planes
// ============================================================================
// 1 block of 256 threads = one 16x16 cell-pair tile reduced into slot
// wp = u * (u + 1) / 2 + v.
__global__ void k_swept_narrowphase(
    int n_blk_pairs,
    int n,
    double ds,
    double pad,
    double diam,
    double layer,
    int do_planes,
    double plane_trigger,
    double plane_pad,
    const int* __restrict__ in_u,
    const int* __restrict__ in_v,
    const int* __restrict__ in_ba,
    const int* __restrict__ in_bb,
    const double* __restrict__ x0,      // [m, n+1, 3]
    const double* __restrict__ x1,      // [m, n+1, 3]
    const double* __restrict__ acc,     // [m, n+1]
    const double* __restrict__ curv,    // [m]
    const double* __restrict__ cell_c,  // [m, n, 3]
    const double* __restrict__ cell_r,  // [m, n]
    double* __restrict__ g_lower,       // [n_wp]
    double* __restrict__ g_upper,       // [n_wp]
    double* __restrict__ g_speed,       // [n_wp]
    double* __restrict__ g_plane_wire,  // [n_wp]
    unsigned long long* __restrict__ g_counts  // [n_wp, 4]: leaves, calls, retried, layer_boxes
) {
    const int bp = static_cast<int>(blockIdx.x);
    if (bp >= n_blk_pairs) return;
    const int u = in_u[bp];
    const int v = in_v[bp];
    const int tid = static_cast<int>(threadIdx.x);
    const int i = in_ba[bp] * AABB_BLK + (tid >> 4);
    const int j = in_bb[bp] * AABB_BLK + (tid & 15);
    const bool same = (u == v);

    double lo_t = CUDART_INF;
    double hi_t = CUDART_INF;
    double sp_t = 0.0;
    double pw_t = CUDART_INF;
    unsigned int leaves_t = 0u;
    unsigned int calls_t = 0u;
    unsigned int retried_t = 0u;
    unsigned int layer_t = 0u;

    if (i < n && j < n
        && !(same && (j <= i || static_cast<double>(j - i + 1) * ds <= SELF_ARC_EXCLUSION))) {
        leaves_t = 1u;
        const size_t cia = static_cast<size_t>(u) * static_cast<size_t>(n) + static_cast<size_t>(i);
        const size_t cib = static_cast<size_t>(v) * static_cast<size_t>(n) + static_cast<size_t>(j);
        const double dcx = cell_c[3u * cia + 0u] - cell_c[3u * cib + 0u];
        const double dcy = cell_c[3u * cia + 1u] - cell_c[3u * cib + 1u];
        const double dcz = cell_c[3u * cia + 2u] - cell_c[3u * cib + 2u];
        const double dc = norm3_safe(dcx, dcy, dcz);
        const double dc_lo =
            (!isfinite(dc))
                ? CUDART_INF
                : ((dc == 0.0) ? 0.0 : fmax(0.0, nextdown_finite(dc * DOWN_NORM_SCALE)));
        const double cutoff = add_up_nonneg(diam, layer);
        const double rsum = add_up_nonneg(add_up_nonneg(cell_r[cia], cell_r[cib]), cutoff);
        if (!isfinite(dc) || !(dc_lo > rsum)) {
            calls_t = 1u;
            const size_t stride = static_cast<size_t>(n + 1);
            double pts[8][3];
            double nx = 0.0, ny = 0.0, nz = 0.0;
            double hi_d = CUDART_INF;
            for (int t = 0; t < 2; ++t) {
                const double* f = (t == 0) ? x0 : x1;
                for (int l = 0; l < 4; ++l) {
                    const size_t ia =
                        static_cast<size_t>(u) * stride + static_cast<size_t>(i + (l >> 1));
                    const size_t jb =
                        static_cast<size_t>(v) * stride + static_cast<size_t>(j + (l & 1));
                    const double vx = f[3u * ia + 0u] - f[3u * jb + 0u];
                    const double vy = f[3u * ia + 1u] - f[3u * jb + 1u];
                    const double vz = f[3u * ia + 2u] - f[3u * jb + 2u];
                    pts[4 * t + l][0] = vx;
                    pts[4 * t + l][1] = vy;
                    pts[4 * t + l][2] = vz;
                    nx += vx * 0.125;
                    ny += vy * 0.125;
                    nz += vz * 0.125;
                    hi_d = fmin(hi_d, norm3_safe(vx, vy, vz));
                }
            }
            double nx_u = 0.0, ny_u = 0.0, nz_u = 0.0;
            bool proj_ok = isfinite(nx) && isfinite(ny) && isfinite(nz);
            if (proj_ok) {
                const double nm = fmax(fabs(nx), fmax(fabs(ny), fabs(nz)));
                if (nm > 0.0) {
                    const double sx = nx / nm;
                    const double sy = ny / nm;
                    const double sz = nz / nm;
                    const double len = sqrt((sx * sx + sy * sy) + sz * sz);
                    if (len > 0.0 && isfinite(len)) {
                        const double inv_len = UNIT_SCALE / len;
                        nx_u = sx * inv_len;
                        ny_u = sy * inv_len;
                        nz_u = sz * inv_len;
                    } else {
                        proj_ok = false;
                    }
                }
            }
            double proj = CUDART_INF;
            if (proj_ok) {
                for (int q = 0; q < 8; ++q) {
                    const double px = pts[q][0] * nx_u;
                    const double py = pts[q][1] * ny_u;
                    const double pz = pts[q][2] * nz_u;
                    const double d = (px + py) + pz;
                    const double abs_sum = (fabs(px) + fabs(py)) + fabs(pz);
                    const double err = DOT_ERR_REL * abs_sum + DOT_ERR_ABS;
                    if (!isfinite(d) || !isfinite(err)) {
                        proj_ok = false;
                        break;
                    }
                    proj = fmin(proj, sub_down(d, err));
                }
            }
            if (!proj_ok || isnan(proj) || proj == CUDART_INF) proj = -CUDART_INF;
            const double curv_sum = add_up_nonneg(curv[u], curv[v]);
            const double ds2 = mul_up_nonneg(ds, ds);
            const double arc =
                (curv_sum == 0.0)
                    ? 0.0
                    : (isfinite(ds2)
                           ? mul_up_nonneg(curv_sum, ds2)
                           : mul_up_nonneg(mul_up_nonneg(curv_sum, ds), ds));
            const double acc_u = max_up(
                acc[static_cast<size_t>(u) * stride + static_cast<size_t>(i)],
                acc[static_cast<size_t>(u) * stride + static_cast<size_t>(i + 1)]
            );
            const double acc_v = max_up(
                acc[static_cast<size_t>(v) * stride + static_cast<size_t>(j)],
                acc[static_cast<size_t>(v) * stride + static_cast<size_t>(j + 1)]
            );
            const double acc_sum = add_up_nonneg(acc_u, acc_v);
            const double gap_term = mul_up_nonneg(add_up_nonneg(arc, acc_sum), 0.125);
            const double pad2 = mul_up_nonneg(2.0, pad);
            const double slack = add_up_nonneg(add_up_nonneg(gap_term, diam), pad2);
            const double h = sub_down(proj, slack);
            lo_t = h;
            const double hi_d_up = mul_up_nonneg(hi_d, UPPER_NORM_SCALE);
            hi_t = sub_up(hi_d_up, diam);
            if (do_planes) {
                double q_wire = h;
                if (h <= plane_trigger) {
                    retried_t = 1u;
                    const double supp = gpu_support_8corners(pts);
                    const double plane_cost = add_up_nonneg(slack, plane_pad);
                    const double alt = sub_down(supp, plane_cost);
                    if (!isnan(alt)) q_wire = fmax(h, alt);
                }
                if (h < layer) layer_t = 1u;
                pw_t = isnan(q_wire) ? -CUDART_INF : q_wire;
            }
            // Computed after plane audit so pts[8][3] registers are dead before TwoDiff.
            if (!same && h < layer) {
                double rate_d = 0.0;
                for (int l = 0; l < 4; ++l) {
                    const size_t ia =
                        static_cast<size_t>(u) * stride + static_cast<size_t>(i + (l >> 1));
                    const size_t jb =
                        static_cast<size_t>(v) * stride + static_cast<size_t>(j + (l & 1));
                    const double rx = abs_rel_motion_comp(
                        x0[3u * ia + 0u], x1[3u * ia + 0u],
                        x0[3u * jb + 0u], x1[3u * jb + 0u]
                    );
                    const double ry = abs_rel_motion_comp(
                        x0[3u * ia + 1u], x1[3u * ia + 1u],
                        x0[3u * jb + 1u], x1[3u * jb + 1u]
                    );
                    const double rz = abs_rel_motion_comp(
                        x0[3u * ia + 2u], x1[3u * ia + 2u],
                        x0[3u * jb + 2u], x1[3u * jb + 2u]
                    );
                    double r_l;
                    if (!isfinite(rx) || !isfinite(ry) || !isfinite(rz)) {
                        r_l = CUDART_INF;
                    } else if (rx == 0.0 && ry == 0.0 && rz == 0.0) {
                        r_l = 0.0;
                    } else {
                        r_l = mul_up_nonneg(norm3_safe(rx, ry, rz), UPPER_NORM_SCALE);
                    }
                    rate_d = max_up(rate_d, r_l);
                }
                sp_t = add_up_nonneg(
                    add_up_nonneg(
                        add_up_nonneg(rate_d, mul_up_nonneg(arc, 0.25)),
                        mul_up_nonneg(acc_sum, 0.5)
                    ),
                    mul_up_nonneg(4.0, pad)
                );
            }
        }
    }

    __shared__ double s_lo[256];
    __shared__ double s_hi[256];
    __shared__ double s_sp[256];
    __shared__ double s_pw[256];
    __shared__ unsigned int s_c0[256];
    __shared__ unsigned int s_c1[256];
    __shared__ unsigned int s_c2[256];
    __shared__ unsigned int s_c3[256];

    s_lo[tid] = lo_t;
    s_hi[tid] = hi_t;
    s_sp[tid] = sp_t;
    s_pw[tid] = pw_t;
    s_c0[tid] = leaves_t;
    s_c1[tid] = calls_t;
    s_c2[tid] = retried_t;
    s_c3[tid] = layer_t;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_lo[tid] = fmin(s_lo[tid], s_lo[tid + s]);
            s_hi[tid] = fmin(s_hi[tid], s_hi[tid + s]);
            s_sp[tid] = fmax(s_sp[tid], s_sp[tid + s]);
            s_pw[tid] = fmin(s_pw[tid], s_pw[tid + s]);
            s_c0[tid] += s_c0[tid + s];
            s_c1[tid] += s_c1[tid + s];
            s_c2[tid] += s_c2[tid + s];
            s_c3[tid] += s_c3[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const size_t wp = static_cast<size_t>(u) * static_cast<size_t>(u + 1) / 2u
                          + static_cast<size_t>(v);
        if (s_c1[0] > 0u) {
            atomicMinDouble(&g_lower[wp], s_lo[0]);
            atomicMinDouble(&g_upper[wp], s_hi[0]);
            if (s_sp[0] > 0.0) atomicMaxDouble(&g_speed[wp], s_sp[0]);
            if (do_planes) atomicMinDouble(&g_plane_wire[wp], s_pw[0]);
        }
        if (s_c0[0]) atomicAdd(&g_counts[4u * wp + 0u], static_cast<unsigned long long>(s_c0[0]));
        if (s_c1[0]) atomicAdd(&g_counts[4u * wp + 1u], static_cast<unsigned long long>(s_c1[0]));
        if (s_c2[0]) atomicAdd(&g_counts[4u * wp + 2u], static_cast<unsigned long long>(s_c2[0]));
        if (s_c3[0]) atomicAdd(&g_counts[4u * wp + 3u], static_cast<unsigned long long>(s_c3[0]));
    }
}

// ============================================================================
// Persistent GPU Workspace & Uploaded Interpolation Table Handles
// ============================================================================

struct InterpolationTableGpu {
    int n_pts = 0;
    int degree = 0;
    int* d_seg = nullptr;
    double* d_weights = nullptr;

    ~InterpolationTableGpu() {
        sc_free(d_seg);
        sc_free(d_weights);
    }
};

struct SweptClearanceWorkspace {
    int device_id = 0;
    int max_blk_pairs = 0;

    // Curve coefficient staging buffers
    size_t cap_base_bytes = 0;
    size_t cap_blocks_bytes = 0;
    double* d_base0 = nullptr;
    double* d_blocks0 = nullptr;
    double* d_base1 = nullptr;
    double* d_blocks1 = nullptr;

    // Per-active-wire buffers
    int cap_m = 0;
    int* d_active_ids = nullptr;
    double* d_anchors = nullptr;
    double* d_bend = nullptr;
    double* d_curv = nullptr;
    double* d_wire_max_r = nullptr;

    // Per-wire-pair reduction buffers
    int cap_nwp = 0;
    double* d_lo = nullptr;
    double* d_hi = nullptr;
    double* d_spd = nullptr;
    double* d_pw = nullptr;
    unsigned long long* d_counts = nullptr;

    // Endpoint / cell / AABB buffers
    size_t cap_mn1 = 0;
    double* d_x0 = nullptr;
    double* d_x1 = nullptr;
    double* d_sp = nullptr;
    double* d_acc = nullptr;

    size_t cap_mn = 0;
    double* d_cell_c = nullptr;
    double* d_cell_r = nullptr;

    size_t cap_mnblk = 0;
    double* d_blk_lo = nullptr;
    double* d_blk_hi = nullptr;

    // Fixed-capacity broad-phase block-pair buffers
    int* d_bp_u = nullptr;
    int* d_bp_v = nullptr;
    int* d_bp_ba = nullptr;
    int* d_bp_bb = nullptr;

    // Small scalar buffers
    double* d_capsule = nullptr;
    double* d_anchor = nullptr;
    unsigned long long* d_n_pairs = nullptr;
    int* d_overflow = nullptr;

    int ensure_curve(size_t base_bytes, size_t blocks_bytes) {
        if (base_bytes > cap_base_bytes) {
            sc_free(d_base0);
            sc_free(d_base1);
            cap_base_bytes = 0;
            SC_CUDA_CHECK(cudaMalloc(&d_base0, base_bytes));
            SC_CUDA_CHECK(cudaMalloc(&d_base1, base_bytes));
            cap_base_bytes = base_bytes;
        }
        if (blocks_bytes > cap_blocks_bytes) {
            sc_free(d_blocks0);
            sc_free(d_blocks1);
            cap_blocks_bytes = 0;
            SC_CUDA_CHECK(cudaMalloc(&d_blocks0, blocks_bytes));
            SC_CUDA_CHECK(cudaMalloc(&d_blocks1, blocks_bytes));
            cap_blocks_bytes = blocks_bytes;
        }
        return SC_OK;
    }

    int ensure_active(int m, int n_wp) {
        if (m > cap_m) {
            sc_free(d_active_ids);
            sc_free(d_anchors);
            sc_free(d_bend);
            sc_free(d_curv);
            sc_free(d_wire_max_r);
            cap_m = 0;
            const size_t ms = static_cast<size_t>(m);
            SC_CUDA_CHECK(cudaMalloc(&d_active_ids, ms * sizeof(int)));
            SC_CUDA_CHECK(cudaMalloc(&d_anchors, ms * 3u * sizeof(double)));
            SC_CUDA_CHECK(cudaMalloc(&d_bend, ms * sizeof(double)));
            SC_CUDA_CHECK(cudaMalloc(&d_curv, ms * sizeof(double)));
            SC_CUDA_CHECK(cudaMalloc(&d_wire_max_r, ms * sizeof(double)));
            cap_m = m;
        }
        if (n_wp > cap_nwp) {
            sc_free(d_lo);
            sc_free(d_hi);
            sc_free(d_spd);
            sc_free(d_pw);
            sc_free(d_counts);
            cap_nwp = 0;
            const size_t ns = static_cast<size_t>(n_wp);
            SC_CUDA_CHECK(cudaMalloc(&d_lo, ns * sizeof(double)));
            SC_CUDA_CHECK(cudaMalloc(&d_hi, ns * sizeof(double)));
            SC_CUDA_CHECK(cudaMalloc(&d_spd, ns * sizeof(double)));
            SC_CUDA_CHECK(cudaMalloc(&d_pw, ns * sizeof(double)));
            SC_CUDA_CHECK(cudaMalloc(&d_counts, ns * 4u * sizeof(unsigned long long)));
            cap_nwp = n_wp;
        }
        return SC_OK;
    }

    int ensure_grid(int m, int n, int n_blk) {
        const size_t mn1 = static_cast<size_t>(m) * static_cast<size_t>(n + 1);
        const size_t mn = static_cast<size_t>(m) * static_cast<size_t>(n);
        const size_t mnblk = static_cast<size_t>(m) * static_cast<size_t>(n_blk);
        if (mn1 > cap_mn1) {
            sc_free(d_x0);
            sc_free(d_x1);
            sc_free(d_sp);
            sc_free(d_acc);
            cap_mn1 = 0;
            SC_CUDA_CHECK(cudaMalloc(&d_x0, mn1 * 3u * sizeof(double)));
            SC_CUDA_CHECK(cudaMalloc(&d_x1, mn1 * 3u * sizeof(double)));
            SC_CUDA_CHECK(cudaMalloc(&d_sp, mn1 * sizeof(double)));
            SC_CUDA_CHECK(cudaMalloc(&d_acc, mn1 * sizeof(double)));
            cap_mn1 = mn1;
        }
        if (mn > cap_mn) {
            sc_free(d_cell_c);
            sc_free(d_cell_r);
            cap_mn = 0;
            SC_CUDA_CHECK(cudaMalloc(&d_cell_c, mn * 3u * sizeof(double)));
            SC_CUDA_CHECK(cudaMalloc(&d_cell_r, mn * sizeof(double)));
            cap_mn = mn;
        }
        if (mnblk > cap_mnblk) {
            sc_free(d_blk_lo);
            sc_free(d_blk_hi);
            cap_mnblk = 0;
            SC_CUDA_CHECK(cudaMalloc(&d_blk_lo, mnblk * 3u * sizeof(double)));
            SC_CUDA_CHECK(cudaMalloc(&d_blk_hi, mnblk * 3u * sizeof(double)));
            cap_mnblk = mnblk;
        }
        return SC_OK;
    }

    ~SweptClearanceWorkspace() {
        (void)cudaSetDevice(device_id);
        sc_free(d_base0);
        sc_free(d_blocks0);
        sc_free(d_base1);
        sc_free(d_blocks1);
        sc_free(d_active_ids);
        sc_free(d_anchors);
        sc_free(d_bend);
        sc_free(d_curv);
        sc_free(d_wire_max_r);
        sc_free(d_lo);
        sc_free(d_hi);
        sc_free(d_spd);
        sc_free(d_pw);
        sc_free(d_counts);
        sc_free(d_x0);
        sc_free(d_x1);
        sc_free(d_sp);
        sc_free(d_acc);
        sc_free(d_cell_c);
        sc_free(d_cell_r);
        sc_free(d_blk_lo);
        sc_free(d_blk_hi);
        sc_free(d_bp_u);
        sc_free(d_bp_v);
        sc_free(d_bp_ba);
        sc_free(d_bp_bb);
        sc_free(d_capsule);
        sc_free(d_anchor);
        sc_free(d_n_pairs);
        sc_free(d_overflow);
    }
};

} // namespace

extern "C" {

int cells_sc_create(int device_id, int max_blk_pairs, void** handle_out) {
    if (!handle_out || device_id < 0) return SC_ERR_INVALID_ARG;
    *handle_out = nullptr;
    if (max_blk_pairs < 1) return SC_ERR_INVALID_CAPACITY;

    SC_CUDA_CHECK(cudaSetDevice(device_id));
    auto* ctx = new SweptClearanceWorkspace();
    ctx->device_id = device_id;
    ctx->max_blk_pairs = max_blk_pairs;

    const size_t cap = static_cast<size_t>(max_blk_pairs);
    auto fail_with = [&](cudaError_t err) -> int {
        delete ctx;
        return -(1000 + static_cast<int>(err));
    };

    cudaError_t err = cudaSuccess;
    if ((err = cudaMalloc(&ctx->d_bp_u, cap * sizeof(int))) != cudaSuccess) return fail_with(err);
    if ((err = cudaMalloc(&ctx->d_bp_v, cap * sizeof(int))) != cudaSuccess) return fail_with(err);
    if ((err = cudaMalloc(&ctx->d_bp_ba, cap * sizeof(int))) != cudaSuccess) return fail_with(err);
    if ((err = cudaMalloc(&ctx->d_bp_bb, cap * sizeof(int))) != cudaSuccess) return fail_with(err);
    if ((err = cudaMalloc(&ctx->d_capsule, 2u * sizeof(double))) != cudaSuccess) return fail_with(err);
    if ((err = cudaMalloc(&ctx->d_anchor, 2u * sizeof(double))) != cudaSuccess) return fail_with(err);
    if ((err = cudaMalloc(&ctx->d_n_pairs, sizeof(unsigned long long))) != cudaSuccess) return fail_with(err);
    if ((err = cudaMalloc(&ctx->d_overflow, sizeof(int))) != cudaSuccess) return fail_with(err);

    *handle_out = static_cast<void*>(ctx);
    return SC_OK;
}

void cells_sc_destroy(void* handle) {
    if (handle != nullptr) {
        delete static_cast<SweptClearanceWorkspace*>(handle);
    }
}

int cells_sc_table_upload(
    void* handle,
    int n_pts,
    int degree,
    const int* h_seg,
    const double* h_weights,
    void** table_out
) {
    if (!handle || !table_out || !h_seg || !h_weights) return SC_ERR_INVALID_ARG;
    *table_out = nullptr;
    if (n_pts < 2 || degree < 1) return SC_ERR_INVALID_TABLE;

    auto* ctx = static_cast<SweptClearanceWorkspace*>(handle);
    SC_CUDA_CHECK(cudaSetDevice(ctx->device_id));

    auto* tab = new InterpolationTableGpu();
    tab->n_pts = n_pts;
    tab->degree = degree;

    const size_t seg_bytes = static_cast<size_t>(n_pts) * sizeof(int);
    const size_t w_bytes = static_cast<size_t>(n_pts) * static_cast<size_t>(degree) * sizeof(double);
    auto fail_with = [&](cudaError_t err) -> int {
        delete tab;
        return -(1000 + static_cast<int>(err));
    };

    cudaError_t err = cudaSuccess;
    if ((err = cudaMalloc(&tab->d_seg, seg_bytes)) != cudaSuccess) return fail_with(err);
    if ((err = cudaMalloc(&tab->d_weights, w_bytes)) != cudaSuccess) return fail_with(err);
    if ((err = cudaMemcpy(tab->d_seg, h_seg, seg_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) {
        return fail_with(err);
    }
    if ((err = cudaMemcpy(tab->d_weights, h_weights, w_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) {
        return fail_with(err);
    }

    *table_out = static_cast<void*>(tab);
    return SC_OK;
}

void cells_sc_table_destroy(void* handle, void* table_handle) {
    if (table_handle == nullptr) return;
    if (handle != nullptr) {
        auto* ctx = static_cast<SweptClearanceWorkspace*>(handle);
        (void)cudaSetDevice(ctx->device_id);
    }
    delete static_cast<InterpolationTableGpu*>(table_handle);
}

// out_scalars[6]: [capsule_margin, anchor_margin, wire_lower, wire_upper,
//                  max_relative_speed, plane_wire_lower]
// out_counts[4]:  [leaf_pairs, evaluated_boxes, plane_retried, plane_layer_boxes]
int cells_sc_evaluate_swept(
    void* handle,
    void* table_handle,
    int n_wires,
    int n_active,
    const int* h_active_ids,
    int moving,
    int n_segs,
    int degree,
    int d_cols,
    const double* h_base0,
    const double* h_blocks0,
    const double* h_base1,
    const double* h_blocks1,
    const double* h_anchors,          // [n_active, 3]
    const double* h_speed_cover,      // [n_active, n+1]
    const double* h_accel_bound,      // [n_active, n+1]
    const double* h_bend_bound,       // [n_active]
    const double* h_curvature_bound,  // [n_active]
    const double* constants,          // [7]: ds, pad, diameter, layer, capsule_half_len,
                                      //      capsule_radius, anchor_clearance
    int enable_planes,
    double plane_trigger,
    double plane_pad,
    double* out_scalars,              // [6]
    unsigned long long* out_counts    // [4]
) {
    if (!handle || !table_handle || !h_active_ids || !h_base0 || !h_blocks0
        || !h_anchors || !h_speed_cover || !h_accel_bound || !h_bend_bound
        || !h_curvature_bound || !constants || !out_scalars || !out_counts) {
        return SC_ERR_INVALID_ARG;
    }
    if (moving && (!h_base1 || !h_blocks1)) return SC_ERR_INVALID_ARG;
    if (n_wires < 1 || n_active < 1 || n_segs < 1 || degree < 1 || d_cols < 1) {
        return SC_ERR_INVALID_ARG;
    }
    if (n_active > n_wires || n_active > 46340) return SC_ERR_INVALID_INDEX;

    auto* ctx = static_cast<SweptClearanceWorkspace*>(handle);
    auto* tab = static_cast<InterpolationTableGpu*>(table_handle);
    const int n1 = tab->n_pts;
    const int n = n1 - 1;
    if (n < 1 || tab->degree != degree) return SC_ERR_INVALID_TABLE;

    for (int k = 0; k < 7; ++k) {
        if (!std::isfinite(constants[k]) || constants[k] < 0.0) {
            return SC_ERR_INVALID_CONSTANTS;
        }
    }
    if (!(constants[3] > 0.0)) {
        return SC_ERR_INVALID_CONSTANTS;
    }
    if (!std::isfinite(plane_trigger) || !std::isfinite(plane_pad) || plane_pad < 0.0) {
        return SC_ERR_INVALID_CONSTANTS;
    }
    for (int a = 0; a < n_active; ++a) {
        if (h_active_ids[a] < 0 || h_active_ids[a] >= n_wires) {
            return SC_ERR_INVALID_INDEX;
        }
    }

    const double ds = constants[0];
    const double pad = constants[1];
    const double diam = constants[2];
    const double layer = constants[3];
    const double capsule_half_len = constants[4];
    const double capsule_radius = constants[5];
    const double anchor_clearance = constants[6];

    SC_CUDA_CHECK(cudaSetDevice(ctx->device_id));

    const size_t base_bytes =
        static_cast<size_t>(n_wires) * static_cast<size_t>(n_segs + 1)
        * 3u * static_cast<size_t>(d_cols) * sizeof(double);
    const size_t blocks_bytes =
        static_cast<size_t>(n_wires) * static_cast<size_t>(n_segs)
        * static_cast<size_t>(degree) * 3u * static_cast<size_t>(d_cols) * sizeof(double);
    const int n_wp = n_active * (n_active + 1) / 2;
    const int n_blk = (n + AABB_BLK - 1) / AABB_BLK;

    int rc = ctx->ensure_curve(base_bytes, blocks_bytes);
    if (rc != SC_OK) return rc;
    rc = ctx->ensure_active(n_active, n_wp);
    if (rc != SC_OK) return rc;
    rc = ctx->ensure_grid(n_active, n, n_blk);
    if (rc != SC_OK) return rc;

    SC_CUDA_CHECK(cudaMemcpy(
        ctx->d_active_ids, h_active_ids, static_cast<size_t>(n_active) * sizeof(int),
        cudaMemcpyHostToDevice
    ));
    SC_CUDA_CHECK(cudaMemcpy(ctx->d_base0, h_base0, base_bytes, cudaMemcpyHostToDevice));
    SC_CUDA_CHECK(cudaMemcpy(ctx->d_blocks0, h_blocks0, blocks_bytes, cudaMemcpyHostToDevice));

    const size_t n_ep_tot = static_cast<size_t>(n_active) * static_cast<size_t>(n1);
    const unsigned int ep_grid = static_cast<unsigned int>((n_ep_tot + 255u) / 256u);

    k_eval_polyline_pos_fp64<<<ep_grid, 256>>>(
        n_active, ctx->d_active_ids, n1, n_segs, degree, d_cols,
        ctx->d_base0, ctx->d_blocks0, tab->d_seg, tab->d_weights, ctx->d_x0
    );
    SC_CUDA_CHECK(cudaGetLastError());

    if (moving) {
        SC_CUDA_CHECK(cudaMemcpy(ctx->d_base1, h_base1, base_bytes, cudaMemcpyHostToDevice));
        SC_CUDA_CHECK(cudaMemcpy(ctx->d_blocks1, h_blocks1, blocks_bytes, cudaMemcpyHostToDevice));
        k_eval_polyline_pos_fp64<<<ep_grid, 256>>>(
            n_active, ctx->d_active_ids, n1, n_segs, degree, d_cols,
            ctx->d_base1, ctx->d_blocks1, tab->d_seg, tab->d_weights, ctx->d_x1
        );
        SC_CUDA_CHECK(cudaGetLastError());
    }
    const double* d_x1_eff = moving ? ctx->d_x1 : ctx->d_x0;

    SC_CUDA_CHECK(cudaMemcpy(
        ctx->d_anchors, h_anchors, static_cast<size_t>(n_active) * 3u * sizeof(double),
        cudaMemcpyHostToDevice
    ));
    SC_CUDA_CHECK(cudaMemcpy(
        ctx->d_sp, h_speed_cover, n_ep_tot * sizeof(double), cudaMemcpyHostToDevice
    ));
    SC_CUDA_CHECK(cudaMemcpy(
        ctx->d_acc, h_accel_bound, n_ep_tot * sizeof(double), cudaMemcpyHostToDevice
    ));
    SC_CUDA_CHECK(cudaMemcpy(
        ctx->d_bend, h_bend_bound, static_cast<size_t>(n_active) * sizeof(double),
        cudaMemcpyHostToDevice
    ));
    SC_CUDA_CHECK(cudaMemcpy(
        ctx->d_curv, h_curvature_bound, static_cast<size_t>(n_active) * sizeof(double),
        cudaMemcpyHostToDevice
    ));

    const double inf_h = std::numeric_limits<double>::infinity();
    const double init_inf[2] = {inf_h, inf_h};
    SC_CUDA_CHECK(cudaMemcpy(ctx->d_capsule, init_inf, 2u * sizeof(double), cudaMemcpyHostToDevice));
    SC_CUDA_CHECK(cudaMemcpy(ctx->d_anchor, init_inf, 2u * sizeof(double), cudaMemcpyHostToDevice));
    SC_CUDA_CHECK(cudaMemset(ctx->d_wire_max_r, 0, static_cast<size_t>(n_active) * sizeof(double)));

    const int n_faces = moving ? 2 : 1;
    k_swept_capsule_anchor_cells<<<ep_grid, 256>>>(
        n_active, n, n_faces, ds, pad, diam, capsule_half_len, capsule_radius, anchor_clearance,
        ctx->d_x0, d_x1_eff, ctx->d_anchors, ctx->d_sp, ctx->d_acc, ctx->d_curv,
        ctx->d_cell_c, ctx->d_cell_r, ctx->d_wire_max_r, ctx->d_capsule, ctx->d_anchor
    );
    SC_CUDA_CHECK(cudaGetLastError());

    const size_t n_aabb_tot = static_cast<size_t>(n_active) * static_cast<size_t>(n_blk);
    const unsigned int aabb_grid = static_cast<unsigned int>((n_aabb_tot + 255u) / 256u);
    k_swept_build_aabbs<<<aabb_grid, 256>>>(
        n_active, n, n_blk, ctx->d_cell_c, ctx->d_cell_r, ctx->d_blk_lo, ctx->d_blk_hi
    );
    SC_CUDA_CHECK(cudaGetLastError());

    SC_CUDA_CHECK(cudaMemset(ctx->d_n_pairs, 0, sizeof(unsigned long long)));
    SC_CUDA_CHECK(cudaMemset(ctx->d_overflow, 0, sizeof(int)));
    const dim3 bp_block(16u, 16u, 1u);
    const unsigned int bp_grid_z = static_cast<unsigned int>(std::min(n_wp, 65535));
    const dim3 bp_grid(
        static_cast<unsigned int>((n_blk + 15) / 16),
        static_cast<unsigned int>((n_blk + 15) / 16),
        bp_grid_z
    );
    k_swept_broadphase<<<bp_grid, bp_block>>>(
        n_wp, n, n_blk, ds, diam, layer, ctx->d_bend, ctx->d_wire_max_r,
        ctx->d_blk_lo, ctx->d_blk_hi, ctx->max_blk_pairs,
        ctx->d_bp_u, ctx->d_bp_v, ctx->d_bp_ba, ctx->d_bp_bb,
        ctx->d_n_pairs, ctx->d_overflow
    );
    SC_CUDA_CHECK(cudaGetLastError());

    unsigned long long h_nbp_ull = 0ULL;
    int h_over = 0;
    SC_CUDA_CHECK(cudaMemcpy(
        &h_nbp_ull, ctx->d_n_pairs, sizeof(unsigned long long), cudaMemcpyDeviceToHost
    ));
    SC_CUDA_CHECK(cudaMemcpy(&h_over, ctx->d_overflow, sizeof(int), cudaMemcpyDeviceToHost));
    if (h_over != 0 || h_nbp_ull > static_cast<unsigned long long>(ctx->max_blk_pairs)) {
        return SC_ERR_OVERFLOW;
    }

    double h_cap[2] = {inf_h, inf_h};
    double h_anc[2] = {inf_h, inf_h};
    SC_CUDA_CHECK(cudaMemcpy(
        h_cap, ctx->d_capsule, static_cast<size_t>(n_faces) * sizeof(double),
        cudaMemcpyDeviceToHost
    ));
    SC_CUDA_CHECK(cudaMemcpy(
        h_anc, ctx->d_anchor, static_cast<size_t>(n_faces) * sizeof(double),
        cudaMemcpyDeviceToHost
    ));
    if (!moving) {
        h_cap[1] = h_cap[0];
        h_anc[1] = h_anc[0];
    }
    if (h_cap[0] <= 0.0 || h_anc[0] <= 0.0) {
        h_cap[0] = std::max(h_cap[0], h_cap[1]);
        h_anc[0] = std::max(h_anc[0], h_anc[1]);
    }

    double h_lo = layer;
    double h_hi = inf_h;
    double h_spd = 0.0;
    double h_pw = layer;
    unsigned long long h_cnts[4] = {0ULL, 0ULL, 0ULL, 0ULL};

    if (h_nbp_ull > 0ULL) {
        const int h_nbp = static_cast<int>(h_nbp_ull);
        const size_t nwp_s = static_cast<size_t>(n_wp);
        std::vector<double> p_lo(nwp_s, layer);
        std::vector<double> p_hi(nwp_s, inf_h);
        std::vector<double> p_spd(nwp_s, 0.0);
        std::vector<double> p_pw(nwp_s, layer);
        std::vector<unsigned long long> p_cnts(4u * nwp_s, 0ULL);

        SC_CUDA_CHECK(cudaMemcpy(ctx->d_lo, p_lo.data(), nwp_s * sizeof(double), cudaMemcpyHostToDevice));
        SC_CUDA_CHECK(cudaMemcpy(ctx->d_hi, p_hi.data(), nwp_s * sizeof(double), cudaMemcpyHostToDevice));
        SC_CUDA_CHECK(cudaMemcpy(ctx->d_spd, p_spd.data(), nwp_s * sizeof(double), cudaMemcpyHostToDevice));
        SC_CUDA_CHECK(cudaMemcpy(ctx->d_pw, p_pw.data(), nwp_s * sizeof(double), cudaMemcpyHostToDevice));
        SC_CUDA_CHECK(cudaMemset(ctx->d_counts, 0, 4u * nwp_s * sizeof(unsigned long long)));

        k_swept_narrowphase<<<static_cast<unsigned int>(h_nbp), 256>>>(
            h_nbp, n, ds, pad, diam, layer, enable_planes ? 1 : 0, plane_trigger, plane_pad,
            ctx->d_bp_u, ctx->d_bp_v, ctx->d_bp_ba, ctx->d_bp_bb,
            ctx->d_x0, d_x1_eff, ctx->d_acc, ctx->d_curv, ctx->d_cell_c, ctx->d_cell_r,
            ctx->d_lo, ctx->d_hi, ctx->d_spd, ctx->d_pw, ctx->d_counts
        );
        SC_CUDA_CHECK(cudaGetLastError());

        SC_CUDA_CHECK(cudaMemcpy(p_lo.data(), ctx->d_lo, nwp_s * sizeof(double), cudaMemcpyDeviceToHost));
        SC_CUDA_CHECK(cudaMemcpy(p_hi.data(), ctx->d_hi, nwp_s * sizeof(double), cudaMemcpyDeviceToHost));
        SC_CUDA_CHECK(cudaMemcpy(p_spd.data(), ctx->d_spd, nwp_s * sizeof(double), cudaMemcpyDeviceToHost));
        SC_CUDA_CHECK(cudaMemcpy(p_pw.data(), ctx->d_pw, nwp_s * sizeof(double), cudaMemcpyDeviceToHost));
        SC_CUDA_CHECK(cudaMemcpy(
            p_cnts.data(), ctx->d_counts, 4u * nwp_s * sizeof(unsigned long long),
            cudaMemcpyDeviceToHost
        ));

        // Canonical (u, v) wire-pair reduction with early-stop when planes are disabled.
        for (int wp = 0; wp < n_wp; ++wp) {
            const size_t wps = static_cast<size_t>(wp);
            h_lo = std::min(h_lo, p_lo[wps]);
            h_hi = std::min(h_hi, p_hi[wps]);
            h_spd = std::max(h_spd, p_spd[wps]);
            h_pw = std::min(h_pw, p_pw[wps]);
            for (int c = 0; c < 4; ++c) {
                h_cnts[c] += p_cnts[4u * wps + static_cast<size_t>(c)];
            }
            if (!enable_planes && h_lo <= 0.0) break;
        }
    }

    out_scalars[0] = h_cap[0];
    out_scalars[1] = h_anc[0];
    out_scalars[2] = h_lo;
    out_scalars[3] = h_hi;
    out_scalars[4] = h_spd;
    out_scalars[5] = h_pw;
    for (int c = 0; c < 4; ++c) {
        out_counts[c] = h_cnts[c];
    }
    return SC_OK;
}

} // extern "C"
