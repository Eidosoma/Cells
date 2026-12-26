// General-purpose FP64 CUDA continuous periodic cube-contact continuum operator.
//
// Solves linear isotropic diffusion in M independent periodic rectangular boxes
// [0, Lx) x [0, Ly) x [0, Lz) coupled to N moving cubic bodies of side W:
//   - Lag-0 & lag-1 short-range interactions are integrated directly in real
//     space via Gauss-Legendre quadrature over the exact 1D periodic cube-to-cube
//     heat kernel (IEEE-754 remainder, exp, erfc; zero voxel interpolation).
//   - All older interactions (lag >= 2) are propagated through exact orthonormal
//     real trigonometric modes with cube form factors sinc(W * f) and analytic
//     exponential damping exp(-4 * pi^2 * D * |f|^2 * dt).
//
// Modes:
//   - mode = 0 (SHARED):        M coupled chambers; all N bodies in chamber m share
//                               one deficit spectrum and interact spatially.
//   - mode = 1 (FOCAL_SELF):    M * N independent periodic boxes; each body sees only
//                               its own past emissions (zero peer interaction).
//   - mode = 2 (FOCAL_MATCHED): M * N independent periodic boxes for spatial self-wakes
//                               plus a spatially homogeneous matched-control peer
//                               deficit shift (either peer sum within chamber m or an
//                               explicit external matched-control total per chamber).
//
// Define PCC_HOST_MATH_ONLY before including this file under a plain C++17 host
// compiler (g++) to unit-test the exact production real-space kernel math directly.

#include <cmath>
#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define PCC_HD __host__ __device__ __forceinline__
#else
#define PCC_HD inline
#endif

namespace cells_pcc_math {

constexpr double INV_SQRT_PI = 0.564189583547756286948079451560772585844;
constexpr double TWO_PI = 6.283185307179586476925286766559005768394;
constexpr double TAIL_SIGMA_CUTOFF = 9.0;

// FMA-immune IEEE-754 double-double error-free primitives (exact under both
// --fmad=true and --fmad=false, preserving ~106 bits across signed cancellation
// and long-horizon accumulation).
PCC_HD double dadd_rn(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dadd_rn(a, b);
#else
    volatile double r = a + b;
    return r;
#endif
}

PCC_HD double dsub_rn(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dsub_rn(a, b);
#else
    volatile double r = a - b;
    return r;
#endif
}

PCC_HD double dmul_rn(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dmul_rn(a, b);
#else
    volatile double r = a * b;
    return r;
#endif
}

PCC_HD void two_sum(double a, double b, double &s, double &e) {
    s = dadd_rn(a, b);
    const double bb = dsub_rn(s, a);
    e = dadd_rn(dsub_rn(a, dsub_rn(s, bb)), dsub_rn(b, bb));
}

PCC_HD void two_prod(double a, double b, double &p, double &e) {
    p = dmul_rn(a, b);
#ifdef __CUDA_ARCH__
    e = __fma_rn(a, b, -p);
#else
    e = std::fma(a, b, -p);
#endif
}

PCC_HD void dd_add_d(double &hi, double &lo, double x) {
    double s = 0.0, e = 0.0;
    two_sum(hi, x, s, e);
    const double c = dadd_rn(lo, e);
    two_sum(s, c, hi, lo);
}

PCC_HD void dd_add_dd(
    double a_hi, double a_lo,
    double b_hi, double b_lo,
    double &out_hi, double &out_lo
) {
    double s = 0.0, e = 0.0, t = 0.0, f = 0.0, s2 = 0.0, e2 = 0.0;
    two_sum(a_hi, b_hi, s, e);
    two_sum(a_lo, b_lo, t, f);
    two_sum(s, dadd_rn(e, t), s2, e2);
    two_sum(s2, dadd_rn(e2, f), out_hi, out_lo);
}

PCC_HD void dd_mul_dd(
    double a_hi, double a_lo,
    double b_hi, double b_lo,
    double &out_hi, double &out_lo
) {
    double p = 0.0, e = 0.0;
    two_prod(a_hi, b_hi, p, e);
    const double c = dadd_rn(e, dadd_rn(dmul_rn(a_hi, b_lo), dmul_rn(a_lo, b_hi)));
    two_sum(p, c, out_hi, out_lo);
}

PCC_HD void dd_inv(double a_hi, double a_lo, double &out_hi, double &out_lo) {
    const double q0 = 1.0 / a_hi;
    double p_hi = 0.0, p_lo = 0.0;
    dd_mul_dd(a_hi, a_lo, q0, 0.0, p_hi, p_lo);
    double r_hi = 0.0, r_lo = 0.0;
    dd_add_dd(1.0, 0.0, -p_hi, -p_lo, r_hi, r_lo);
    const double q1 = r_hi / a_hi;
    two_sum(q0, q1, out_hi, out_lo);
}

PCC_HD void dd_sqrt(double a_hi, double a_lo, double &out_hi, double &out_lo) {
    const double s0 = sqrt(a_hi);
    double sq_hi = 0.0, sq_lo = 0.0;
    two_prod(s0, s0, sq_hi, sq_lo);
    double r_hi = 0.0, r_lo = 0.0;
    dd_add_dd(a_hi, a_lo, -sq_hi, -sq_lo, r_hi, r_lo);
    const double s1 = r_hi / (2.0 * s0);
    two_sum(s0, s1, out_hi, out_lo);
}

// Tail-regularized second antiderivative of the 1D Gaussian heat kernel:
//   A(x, b) = (b / 2) * (exp(-u^2) / sqrt(pi) - u * erfc(u)),  u = |x| / b.
// Satisfies d^2 A / dx^2 = (1 / (sqrt(pi) * b)) * exp(-x^2 / b^2) - delta(x).
PCC_HD double antiderivative_1d(double x, double b) {
    if (b <= 0.0) return 0.0;
    const double u = fabs(x) / b;
    if (u > TAIL_SIGMA_CUTOFF) return 0.0;
    return 0.5 * b * (exp(-u * u) * INV_SQRT_PI - u * erfc(u));
}

// Exact 1D periodic cube-to-cube heat kernel at shortest periodic separation
// d in [0, period / 2], diffusion length b = sqrt(4 * D * tau), cube side `width`,
// and box period `period > width > 0`.
PCC_HD double kernel_1d(double d, double b, double width, double period) {
    const double lim = width + TAIL_SIGMA_CUTOFF * b;
    if (d > lim) return 0.0;

    auto image_contrib = [&](double x) -> double {
        return fmax(0.0, width - x)
             + antiderivative_1d(x + width, b)
             - 2.0 * antiderivative_1d(x, b)
             + antiderivative_1d(x - width, b);
    };

    double v = image_contrib(d);
    for (int j = 1; ; ++j) {
        const double x = d + static_cast<double>(j) * period;
        if (x > lim) break;
        v += image_contrib(x);
    }
    for (int j = 1; ; ++j) {
        const double x = static_cast<double>(j) * period - d;
        if (x > lim) break;
        v += image_contrib(x);
    }
    return v / (width * width);
}

// Exact 3D space-time averaged cube-to-cube short-lag integrals (lag 0 & lag 1)
// using IEEE-754 remainder wrapping and precomputed Gauss-Legendre table
// `nodes[n_nodes, 3] = (b, w_lag0, w_lag1)`.
PCC_HD double eval_short_pair_lag0(
    double xi, double yi, double zi,
    double xj, double yj, double zj,
    double width, double lx, double ly, double lz,
    int n_nodes,
    const double* nodes
) {
    const double dx = fabs(remainder(xi - xj, lx));
    const double dy = fabs(remainder(yi - yj, ly));
    const double dz = fabs(remainder(zi - zj, lz));
    const double reach = fmax(dx, fmax(dy, dz));
    double k0 = 0.0;
    for (int n = 0; n < n_nodes; ++n) {
        const double w_now = nodes[3 * n + 1];
        if (w_now == 0.0) continue;
        const double b = nodes[3 * n + 0];
        if (reach > width + TAIL_SIGMA_CUTOFF * b) continue;
        const double a = kernel_1d(dx, b, width, lx)
                       * kernel_1d(dy, b, width, ly)
                       * kernel_1d(dz, b, width, lz);
        k0 += w_now * a;
    }
    return k0;
}

PCC_HD double eval_short_pair_lag1(
    double xi, double yi, double zi,
    double xj, double yj, double zj,
    double width, double lx, double ly, double lz,
    int n_nodes,
    const double* nodes
) {
    const double dx = fabs(remainder(xi - xj, lx));
    const double dy = fabs(remainder(yi - yj, ly));
    const double dz = fabs(remainder(zi - zj, lz));
    const double reach = fmax(dx, fmax(dy, dz));
    double k1 = 0.0;
    for (int n = 0; n < n_nodes; ++n) {
        const double w_prev = nodes[3 * n + 2];
        if (w_prev == 0.0) continue;
        const double b = nodes[3 * n + 0];
        if (reach > width + TAIL_SIGMA_CUTOFF * b) continue;
        const double a = kernel_1d(dx, b, width, lx)
                       * kernel_1d(dy, b, width, ly)
                       * kernel_1d(dz, b, width, lz);
        k1 += w_prev * a;
    }
    return k1;
}

} // namespace cells_pcc_math

#ifndef PCC_HOST_MATH_ONLY

#include <cuda_runtime.h>
#include <climits>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

enum : int {
    PCC_MODE_SHARED = 0,
    PCC_MODE_FOCAL_SELF = 1,
    PCC_MODE_FOCAL_MATCHED = 2,
    PCC_ERR_INVALID_ARG = -1,
    PCC_ERR_INVALID_MODE = -2,
    PCC_ERR_NO_PENDING_OFFER = -3,
    PCC_ERR_UNEXPECTED_MATCHED = -4,
    PCC_ERR_NONFINITE_INPUT = -5,
    PCC_ERR_NONPOSITIVE_OFFER = -20
};

#define PCC_CUDA_CHECK(call)                                                      \
    do {                                                                          \
        cudaError_t _e = (call);                                                  \
        if (_e != cudaSuccess) {                                                  \
            std::fprintf(stderr, "periodic_cube_contact CUDA error %d (%s) at %s:%d\n", \
                         static_cast<int>(_e), cudaGetErrorString(_e),            \
                         __FILE__, __LINE__);                                     \
            return -1000 - static_cast<int>(_e);                                  \
        }                                                                         \
    } while (0)

__device__ __forceinline__ double warp_sum_d(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void warp_dd_sum(double &hi, double &lo) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const double o_hi = __shfl_down_sync(0xffffffffu, hi, off);
        const double o_lo = __shfl_down_sync(0xffffffffu, lo, off);
        cells_pcc_math::dd_add_dd(hi, lo, o_hi, o_lo, hi, lo);
    }
}

__device__ __forceinline__ double wrap_periodic_0L(double pos, double period) {
    double r = fmod(pos, period);
    if (r < 0.0) r += period;
    if (r >= period) r = 0.0;
    return r;
}

// Compute 1D orthonormal real trigonometric cube form factors:
//   ax[M*N, nx], ay[M*N, ny], az[M*N, nz]
// where scale_d[k] = sinc(W * freq_d[k]) * sqrt((freq_d[k] == 0 ? 1 : 2) / L_d).
__global__ void k_cube_form_factors(
    int M, int N,
    int nx, int ny, int nz,
    double lx, double ly, double lz,
    const double* __restrict__ freq_x, const double* __restrict__ scale_x,
    const double* __restrict__ freq_y, const double* __restrict__ scale_y,
    const double* __restrict__ freq_z, const double* __restrict__ scale_z,
    const double* __restrict__ pos, // [M * N * 3]
    double* __restrict__ ax,        // [M * N * nx]
    double* __restrict__ ay,        // [M * N * ny]
    double* __restrict__ az         // [M * N * nz]
) {
    const int total_cells = M * N;
    const int max_n = max(nx, max(ny, nz));
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t cell = gid / static_cast<size_t>(max_n);
    const int k = static_cast<int>(gid - cell * static_cast<size_t>(max_n));
    if (cell >= static_cast<size_t>(total_cells)) return;

    const double px = pos[3 * cell + 0];
    const double py = pos[3 * cell + 1];
    const double pz = pos[3 * cell + 2];

    if (k < nx) {
        const double r = wrap_periodic_0L(px, lx);
        const double t = (r * cells_pcc_math::TWO_PI) * freq_x[k];
        const int mx = (nx + 1) >> 1;
        const double val = (k < mx) ? cos(t) : -sin(t);
        ax[cell * static_cast<size_t>(nx) + k] = val * scale_x[k];
    }
    if (k < ny) {
        const double r = wrap_periodic_0L(py, ly);
        const double t = (r * cells_pcc_math::TWO_PI) * freq_y[k];
        const int my = (ny + 1) >> 1;
        const double val = (k < my) ? cos(t) : -sin(t);
        ay[cell * static_cast<size_t>(ny) + k] = val * scale_y[k];
    }
    if (k < nz) {
        const double r = wrap_periodic_0L(pz, lz);
        const double t = (r * cells_pcc_math::TWO_PI) * freq_z[k];
        const int mz = (nz + 1) >> 1;
        const double val = (k < mz) ? cos(t) : -sin(t);
        az[cell * static_cast<size_t>(nz) + k] = val * scale_z[k];
    }
}

// Deterministic warp-parallel lag-0 + lag-1 real-space contraction for SHARED chambers.
// 1 warp (32 threads) per (m, i) body; zero atomics, exact deterministic lane reduction.
__global__ void k_short_lag_shared(
    int M, int N, int n_nodes, int has_prev,
    double width, double lx, double ly, double lz,
    const double* __restrict__ nodes, // [n_nodes * 3]
    const double* __restrict__ pos,   // [M * N * 3]
    const double* __restrict__ prev,  // [M * N * 3]
    const double* __restrict__ last,  // [M * N]
    double* __restrict__ out_short    // [M * N]
) {
    const int cell = blockIdx.x;
    if (cell >= M * N) return;
    const int m = cell / N;
    const int lane = threadIdx.x & 31;

    if (!has_prev) {
        if (lane == 0) out_short[cell] = 0.0;
        return;
    }

    const double xi = pos[3 * static_cast<size_t>(cell) + 0];
    const double yi = pos[3 * static_cast<size_t>(cell) + 1];
    const double zi = pos[3 * static_cast<size_t>(cell) + 2];

    const size_t base = static_cast<size_t>(m) * static_cast<size_t>(N);
    const double* pos_m = pos + base * 3;
    const double* prev_m = prev + base * 3;
    const double* last_m = last + base;

    double acc = 0.0;
    for (int j = lane; j < N; j += 32) {
        const double qj = last_m[j];
        if (qj == 0.0) continue;
        const double k0 = cells_pcc_math::eval_short_pair_lag0(
            xi, yi, zi,
            pos_m[3 * j + 0], pos_m[3 * j + 1], pos_m[3 * j + 2],
            width, lx, ly, lz, n_nodes, nodes
        );
        const double k1 = cells_pcc_math::eval_short_pair_lag1(
            xi, yi, zi,
            prev_m[3 * j + 0], prev_m[3 * j + 1], prev_m[3 * j + 2],
            width, lx, ly, lz, n_nodes, nodes
        );
        acc += (k0 + k1) * qj;
    }
    acc = warp_sum_d(acc);
    if (lane == 0) out_short[cell] = acc;
}

// Diagonal lag-0 + lag-1 short-range self-contact contraction for FOCAL_SELF and FOCAL_MATCHED.
__global__ void k_short_lag_focal(
    int M, int N, int n_nodes, int has_prev,
    double width, double lx, double ly, double lz,
    double self_k0,
    const double* __restrict__ nodes, // [n_nodes * 3]
    const double* __restrict__ pos,   // [M * N * 3]
    const double* __restrict__ prev,  // [M * N * 3]
    const double* __restrict__ last,  // [M * N]
    double* __restrict__ out_short    // [M * N]
) {
    const int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= M * N) return;
    if (!has_prev) {
        out_short[cell] = 0.0;
        return;
    }
    const double qi = last[cell];
    if (qi == 0.0) {
        out_short[cell] = 0.0;
        return;
    }
    const size_t c3 = 3 * static_cast<size_t>(cell);
    const double k1 = cells_pcc_math::eval_short_pair_lag1(
        pos[c3 + 0], pos[c3 + 1], pos[c3 + 2],
        prev[c3 + 0], prev[c3 + 1], prev[c3 + 2],
        width, lx, ly, lz, n_nodes, nodes
    );
    out_short[cell] = (self_k0 + k1) * qi;
}

// Evaluate offered concentrations c_offer[m, i] combining background, lag >= 2
// spectral field, short-range lag 0–1 deficit, and optional homogeneous matched
// peer deficit shift. Fails closed via err_flag if any offer is non-positive or NaN.
__global__ void k_eval_offer(
    int M, int N,
    int nx, int ny, int nz,
    int mode,
    double c_bg_uM,
    double inv_vol,
    const double* __restrict__ carry,     // [n_modes]
    const double* __restrict__ delayed,   // [M or M*N, n_modes]
    const double* __restrict__ ax,        // [M*N, nx]
    const double* __restrict__ ay,        // [M*N, ny]
    const double* __restrict__ az,        // [M*N, nz]
    const double* __restrict__ short_val, // [M*N]
    const double* __restrict__ incoming,  // [M*N] nullable (FOCAL_MATCHED)
    const double* __restrict__ prior_u,   // [M*N] nullable (FOCAL_MATCHED)
    double* __restrict__ offer_out,       // [M*N]
    int* __restrict__ err_flag            // [1] device error flag
) {
    const int cell = blockIdx.x;
    if (cell >= M * N) return;
    const int m = cell / N;
    const int is_focal = (mode != PCC_MODE_SHARED) ? 1 : 0;
    const int n_yz = ny * nz;
    const int n_modes = nx * n_yz;
    const int tid = threadIdx.x;

    const double* ax_c = ax + static_cast<size_t>(cell) * static_cast<size_t>(nx);
    const double* ay_c = ay + static_cast<size_t>(cell) * static_cast<size_t>(ny);
    const double* az_c = az + static_cast<size_t>(cell) * static_cast<size_t>(nz);
    const size_t spec_idx = static_cast<size_t>(is_focal ? cell : m);
    const double* del_ptr = delayed + spec_idx * static_cast<size_t>(n_modes);

    double sum = 0.0;
    for (int k = tid; k < n_modes; k += blockDim.x) {
        const int ix = k / n_yz;
        const int rem = k - ix * n_yz;
        const int iy = rem / nz;
        const int iz = rem - iy * nz;
        const double basis = (ax_c[ix] * ay_c[iy]) * az_c[iz];
        sum += basis * (carry[k] * del_ptr[k]);
    }

    __shared__ double warp_buf[8];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    sum = warp_sum_d(sum);
    if (lane == 0) warp_buf[wid] = sum;
    __syncthreads();

    if (tid == 0) {
        double total_old = 0.0;
        const int n_warps = blockDim.x >> 5;
        for (int w = 0; w < n_warps; ++w) {
            total_old += warp_buf[w];
        }
        double shift = 0.0;
        if (mode == PCC_MODE_FOCAL_MATCHED && incoming && prior_u) {
            shift = (incoming[cell] + 0.5 * prior_u[cell]) * inv_vol;
        }
        const double offer = c_bg_uM - (total_old + short_val[cell] + shift);
        offer_out[cell] = offer;
        if (!(isfinite(offer) && offer > 0.0)) {
            if (err_flag) atomicCAS(err_flag, 0, PCC_ERR_NONPOSITIVE_OFFER);
        }
    }
}

// Update homogeneous matched-control peer deficit accumulators (mode == FOCAL_MATCHED).
// 1 warp (32 threads) per chamber m. If matched_totals == nullptr, deterministically
// sums chamber m's own body withdrawals in double-double precision so each body sees
// its peers' exact mean uptake without signed-cancellation or subtraction loss.
__global__ void k_update_matched_port(
    int M, int N,
    const double* __restrict__ q,              // [M * N]
    const double* __restrict__ matched_totals, // [M] nullable
    double* __restrict__ incoming,             // [M * N]
    double* __restrict__ incoming_err,         // [M * N]
    double* __restrict__ prior_u               // [M * N]
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int lane = threadIdx.x & 31;
    const size_t base = static_cast<size_t>(m) * static_cast<size_t>(N);

    double tot_hi = 0.0;
    double tot_lo = 0.0;
    if (matched_totals) {
        tot_hi = matched_totals[m];
    } else {
        for (int j = lane; j < N; j += 32) {
            cells_pcc_math::dd_add_d(tot_hi, tot_lo, q[base + j]);
        }
        warp_dd_sum(tot_hi, tot_lo);
        tot_hi = __shfl_sync(0xffffffffu, tot_hi, 0);
        tot_lo = __shfl_sync(0xffffffffu, tot_lo, 0);
    }

    for (int i = lane; i < N; i += 32) {
        const size_t cell = base + i;
        double u_hi = tot_hi;
        double u_lo = tot_lo;
        cells_pcc_math::dd_add_d(u_hi, u_lo, -q[cell]);
        prior_u[cell] = u_hi;
        double inc_hi = incoming[cell];
        double inc_lo = incoming_err[cell];
        cells_pcc_math::dd_add_dd(inc_hi, inc_lo, u_hi, u_lo, inc_hi, inc_lo);
        incoming[cell] = inc_hi;
        incoming_err[cell] = inc_lo;
    }
}

// Advance spectral modes & compensated mass accounting for SHARED chambers (1 thread per (m, k)).
__global__ void k_take_shared(
    int M, int N,
    int nx, int ny, int nz,
    int has_prev,
    double inv_vol_hi, double inv_vol_lo,
    double inv_sqrt_vol_hi, double inv_sqrt_vol_lo,
    const double* __restrict__ decay,   // [n_modes]
    const double* __restrict__ carry,   // [n_modes]
    const double* __restrict__ ax,      // [M * N * nx]
    const double* __restrict__ ay,      // [M * N * ny]
    const double* __restrict__ az,      // [M * N * nz]
    const double* __restrict__ q,       // [M * N]
    double* __restrict__ delayed,       // [M * n_modes]
    double* __restrict__ delayed_err,   // [M]
    double* __restrict__ recent,        // [M * n_modes]
    double* __restrict__ recent_err,    // [M]
    double* __restrict__ cum_uptake,    // [M]
    double* __restrict__ cum_err,       // [M]
    double* __restrict__ deficit_mean   // [M]
) {
    const int n_yz = ny * nz;
    const int n_modes = nx * n_yz;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(n_modes);
    if (gid >= total) return;

    const int m = static_cast<int>(gid / static_cast<size_t>(n_modes));
    const int k = static_cast<int>(gid - static_cast<size_t>(m) * static_cast<size_t>(n_modes));
    const size_t base_cell = static_cast<size_t>(m) * static_cast<size_t>(N);

    if (k == 0) {
        double d_hi = delayed[gid];
        double d_lo = delayed_err[m];
        if (has_prev) {
            cells_pcc_math::dd_add_dd(d_hi, d_lo, recent[gid], recent_err[m], d_hi, d_lo);
        }
        double q_hi = 0.0, q_lo = 0.0;
        for (int i = 0; i < N; ++i) {
            cells_pcc_math::dd_add_d(q_hi, q_lo, q[base_cell + static_cast<size_t>(i)]);
        }
        double r_hi = 0.0, r_lo = 0.0;
        cells_pcc_math::dd_mul_dd(q_hi, q_lo, inv_sqrt_vol_hi, inv_sqrt_vol_lo, r_hi, r_lo);
        delayed[gid] = d_hi;
        delayed_err[m] = d_lo;
        recent[gid] = r_hi;
        recent_err[m] = r_lo;

        double cu_hi = cum_uptake[m];
        double cu_lo = cum_err[m];
        cells_pcc_math::dd_add_dd(cu_hi, cu_lo, q_hi, q_lo, cu_hi, cu_lo);
        cum_uptake[m] = cu_hi;
        cum_err[m] = cu_lo;

        double def_hi = 0.0, def_lo = 0.0;
        cells_pcc_math::dd_mul_dd(cu_hi, cu_lo, inv_vol_hi, inv_vol_lo, def_hi, def_lo);
        deficit_mean[m] = def_hi;
        return;
    }

    const int ix = k / n_yz;
    const int rem = k - ix * n_yz;
    const int iy = rem / nz;
    const int iz = rem - iy * nz;

    double d = delayed[gid];
    if (has_prev) d += recent[gid];
    d *= decay[k];

    double ch = 0.0;
    for (int i = 0; i < N; ++i) {
        const size_t c = base_cell + static_cast<size_t>(i);
        const double qc = q[c];
        const double b_xy = ax[c * static_cast<size_t>(nx) + ix]
                          * ay[c * static_cast<size_t>(ny) + iy];
        ch += b_xy * (az[c * static_cast<size_t>(nz) + iz] * qc);
    }
    delayed[gid] = d;
    recent[gid] = carry[k] * ch;
}

// Advance spectral modes & compensated mass accounting for FOCAL_SELF / FOCAL_MATCHED.
__global__ void k_take_focal(
    int M, int N,
    int nx, int ny, int nz,
    int has_prev,
    int is_matched,
    double inv_vol_hi, double inv_vol_lo,
    double inv_sqrt_vol_hi, double inv_sqrt_vol_lo,
    const double* __restrict__ decay,        // [n_modes]
    const double* __restrict__ carry,        // [n_modes]
    const double* __restrict__ ax,           // [M * N * nx]
    const double* __restrict__ ay,           // [M * N * ny]
    const double* __restrict__ az,           // [M * N * nz]
    const double* __restrict__ q,            // [M * N]
    const double* __restrict__ incoming,     // [M * N] nullable
    const double* __restrict__ incoming_err, // [M * N] nullable
    double* __restrict__ delayed,            // [M * N * n_modes]
    double* __restrict__ delayed_err,        // [M * N]
    double* __restrict__ recent,             // [M * N * n_modes]
    double* __restrict__ recent_err,         // [M * N]
    double* __restrict__ cum_uptake,         // [M * N]
    double* __restrict__ cum_err,            // [M * N]
    double* __restrict__ deficit_mean        // [M * N]
) {
    const int n_yz = ny * nz;
    const int n_modes = nx * n_yz;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N) * static_cast<size_t>(n_modes);
    if (gid >= total) return;

    const size_t cell = gid / static_cast<size_t>(n_modes);
    const int k = static_cast<int>(gid - cell * static_cast<size_t>(n_modes));

    if (k == 0) {
        double d_hi = delayed[gid];
        double d_lo = delayed_err[cell];
        if (has_prev) {
            cells_pcc_math::dd_add_dd(d_hi, d_lo, recent[gid], recent_err[cell], d_hi, d_lo);
        }
        const double qc = q[cell];
        double r_hi = 0.0, r_lo = 0.0;
        cells_pcc_math::dd_mul_dd(qc, 0.0, inv_sqrt_vol_hi, inv_sqrt_vol_lo, r_hi, r_lo);
        delayed[gid] = d_hi;
        delayed_err[cell] = d_lo;
        recent[gid] = r_hi;
        recent_err[cell] = r_lo;

        double cu_hi = cum_uptake[cell];
        double cu_lo = cum_err[cell];
        cells_pcc_math::dd_add_d(cu_hi, cu_lo, qc);
        cum_uptake[cell] = cu_hi;
        cum_err[cell] = cu_lo;

        double tot_hi = cu_hi;
        double tot_lo = cu_lo;
        if (is_matched && incoming && incoming_err) {
            cells_pcc_math::dd_add_dd(
                tot_hi, tot_lo, incoming[cell], incoming_err[cell], tot_hi, tot_lo
            );
        }
        double def_hi = 0.0, def_lo = 0.0;
        cells_pcc_math::dd_mul_dd(tot_hi, tot_lo, inv_vol_hi, inv_vol_lo, def_hi, def_lo);
        deficit_mean[cell] = def_hi;
        return;
    }

    const int ix = k / n_yz;
    const int rem = k - ix * n_yz;
    const int iy = rem / nz;
    const int iz = rem - iy * nz;

    double d = delayed[gid];
    if (has_prev) d += recent[gid];
    d *= decay[k];

    const double qc = q[cell];
    const double basis = (ax[cell * static_cast<size_t>(nx) + ix]
                        * ay[cell * static_cast<size_t>(ny) + iy])
                        * az[cell * static_cast<size_t>(nz) + iz];
    delayed[gid] = d;
    recent[gid] = carry[k] * (basis * qc);
}

// Assemble full end-of-step deficit spectrum: delayed + recent (+ incoming/sqrt(V) at k=0),
// combining the k=0 mode in double-double precision.
__global__ void k_assemble_spectrum(
    int n_spectra, int n_modes, int is_matched,
    double inv_sqrt_vol_hi, double inv_sqrt_vol_lo,
    const double* __restrict__ delayed,
    const double* __restrict__ delayed_err,
    const double* __restrict__ recent,
    const double* __restrict__ recent_err,
    const double* __restrict__ incoming,
    const double* __restrict__ incoming_err,
    double* __restrict__ spectrum_out
) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(n_spectra) * static_cast<size_t>(n_modes);
    if (gid >= total) return;
    const size_t s = gid / static_cast<size_t>(n_modes);
    const int k = static_cast<int>(gid - s * static_cast<size_t>(n_modes));
    if (k == 0) {
        double v_hi = 0.0, v_lo = 0.0;
        cells_pcc_math::dd_add_dd(
            delayed[gid], delayed_err[s], recent[gid], recent_err[s], v_hi, v_lo
        );
        if (is_matched && incoming && incoming_err) {
            double inc_hi = 0.0, inc_lo = 0.0;
            cells_pcc_math::dd_mul_dd(
                incoming[s], incoming_err[s], inv_sqrt_vol_hi, inv_sqrt_vol_lo, inc_hi, inc_lo
            );
            cells_pcc_math::dd_add_dd(v_hi, v_lo, inc_hi, inc_lo, v_hi, v_lo);
        }
        spectrum_out[gid] = v_hi;
        return;
    }
    spectrum_out[gid] = delayed[gid] + recent[gid];
}

// Re-initialize cumulative uptake & mean deficit from an imported spectrum's k=0 mode.
__global__ void k_init_cum_from_spectrum(
    int n_spectra, int n_modes,
    double sqrt_vol_hi, double sqrt_vol_lo,
    double inv_sqrt_vol_hi, double inv_sqrt_vol_lo,
    const double* __restrict__ delayed,
    double* __restrict__ cum_uptake,
    double* __restrict__ cum_err,
    double* __restrict__ deficit_mean
) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_spectra) return;
    const double m0 = delayed[static_cast<size_t>(s) * static_cast<size_t>(n_modes)];
    double cu_hi = 0.0, cu_lo = 0.0;
    cells_pcc_math::dd_mul_dd(m0, 0.0, sqrt_vol_hi, sqrt_vol_lo, cu_hi, cu_lo);
    cum_uptake[s] = cu_hi;
    cum_err[s] = cu_lo;
    double def_hi = 0.0, def_lo = 0.0;
    cells_pcc_math::dd_mul_dd(m0, 0.0, inv_sqrt_vol_hi, inv_sqrt_vol_lo, def_hi, def_lo);
    deficit_mean[s] = def_hi;
}

struct PccHandle {
    int device_id = 0;
    int M = 0;
    int N = 0;
    int mode = PCC_MODE_SHARED;
    int nx = 0, ny = 0, nz = 0;
    int n_modes = 0;
    int n_nodes = 0;
    int n_spectra = 0;
    int step_idx = 0;
    int offer_ready = 0;

    double lx = 0.0, ly = 0.0, lz = 0.0;
    double width = 0.0;
    double c_bg_uM = 0.0;
    double self_k0 = 0.0;
    double sqrt_vol_hi = 0.0, sqrt_vol_lo = 0.0;
    double inv_vol = 0.0, inv_vol_hi = 0.0, inv_vol_lo = 0.0;
    double inv_sqrt_vol_hi = 0.0, inv_sqrt_vol_lo = 0.0;

    // Constant tables on device
    double *d_freq_x = nullptr, *d_scale_x = nullptr;
    double *d_freq_y = nullptr, *d_scale_y = nullptr;
    double *d_freq_z = nullptr, *d_scale_z = nullptr;
    double *d_decay = nullptr, *d_carry = nullptr;
    double *d_nodes = nullptr;

    // Working & persistent state buffers
    double *d_pos = nullptr, *d_prev = nullptr, *d_last = nullptr, *d_q = nullptr;
    double *d_ax = nullptr, *d_ay = nullptr, *d_az = nullptr;
    double *d_short = nullptr, *d_offer = nullptr;
    double *d_delayed = nullptr, *d_delayed_err = nullptr;
    double *d_recent = nullptr, *d_recent_err = nullptr;
    double *d_spectrum = nullptr;
    double *d_incoming = nullptr, *d_incoming_err = nullptr, *d_prior_u = nullptr;
    double *d_matched_totals = nullptr;
    double *d_cum_uptake = nullptr, *d_cum_err = nullptr, *d_deficit_mean = nullptr;
    int *d_err_flag = nullptr;

    cudaStream_t stream = nullptr;
    cudaStream_t last_stream = nullptr;
    cudaEvent_t sync_ev = nullptr;
    int has_stream_work = 0;
    int err_unchecked = 0;
    std::vector<void*> allocs;
};

void pcc_destroy(PccHandle* h) {
    if (!h) return;
    cudaSetDevice(h->device_id);
    if (h->has_stream_work && h->sync_ev && h->last_stream && h->last_stream != h->stream) {
        if (cudaEventRecord(h->sync_ev, h->last_stream) == cudaSuccess) {
            cudaEventSynchronize(h->sync_ev);
        }
    }
    if (h->stream) cudaStreamSynchronize(h->stream);
    for (void* p : h->allocs) cudaFree(p);
    if (h->sync_ev) cudaEventDestroy(h->sync_ev);
    if (h->stream) cudaStreamDestroy(h->stream);
    delete h;
}

int pcc_wait_for_prev_stream(PccHandle* h, cudaStream_t target) {
    if (h->has_stream_work && h->last_stream != target) {
        PCC_CUDA_CHECK(cudaEventRecord(h->sync_ev, h->last_stream));
        PCC_CUDA_CHECK(cudaStreamWaitEvent(target, h->sync_ev, 0));
    }
    return 0;
}

void pcc_mark_stream_work(PccHandle* h, cudaStream_t st, bool synced) {
    h->last_stream = st;
    h->has_stream_work = synced ? 0 : 1;
}

bool host_all_finite(const double* arr, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(arr[i])) return false;
    }
    return true;
}

int pcc_launch_offer(
    PccHandle* h,
    const double* d_pos_src,
    double* d_offer_dst,
    cudaStream_t stream
) {
    const size_t mn = static_cast<size_t>(h->M) * static_cast<size_t>(h->N);
    if (d_pos_src != h->d_pos) {
        PCC_CUDA_CHECK(cudaMemcpyAsync(
            h->d_pos, d_pos_src, mn * 3u * sizeof(double), cudaMemcpyDeviceToDevice, stream
        ));
    }
    // Preserve sticky device error flag across consecutive unchecked async steps
    // so an earlier positivity violation (-20) can never be erased by a later step.
    if (!h->err_unchecked) {
        PCC_CUDA_CHECK(cudaMemsetAsync(h->d_err_flag, 0, sizeof(int), stream));
    }

    const int max_n = (h->nx > h->ny ? (h->nx > h->nz ? h->nx : h->nz)
                                     : (h->ny > h->nz ? h->ny : h->nz));
    const size_t n_fac = mn * static_cast<size_t>(max_n);
    const unsigned int fac_blocks = static_cast<unsigned int>((n_fac + 127u) / 128u);
    k_cube_form_factors<<<fac_blocks, 128, 0, stream>>>(
        h->M, h->N, h->nx, h->ny, h->nz, h->lx, h->ly, h->lz,
        h->d_freq_x, h->d_scale_x, h->d_freq_y, h->d_scale_y, h->d_freq_z, h->d_scale_z,
        h->d_pos, h->d_ax, h->d_ay, h->d_az
    );

    const int has_prev = (h->step_idx > 0) ? 1 : 0;
    if (h->mode == PCC_MODE_SHARED) {
        k_short_lag_shared<<<static_cast<unsigned int>(mn), 32, 0, stream>>>(
            h->M, h->N, h->n_nodes, has_prev, h->width, h->lx, h->ly, h->lz,
            h->d_nodes, h->d_pos, h->d_prev, h->d_last, h->d_short
        );
    } else {
        const unsigned int f_blocks = static_cast<unsigned int>((mn + 127u) / 128u);
        k_short_lag_focal<<<f_blocks, 128, 0, stream>>>(
            h->M, h->N, h->n_nodes, has_prev, h->width, h->lx, h->ly, h->lz,
            h->self_k0, h->d_nodes, h->d_pos, h->d_prev, h->d_last, h->d_short
        );
    }

    k_eval_offer<<<static_cast<unsigned int>(mn), 128, 0, stream>>>(
        h->M, h->N, h->nx, h->ny, h->nz, h->mode, h->c_bg_uM, h->inv_vol,
        h->d_carry, h->d_delayed, h->d_ax, h->d_ay, h->d_az, h->d_short,
        h->d_incoming, h->d_prior_u, d_offer_dst, h->d_err_flag
    );
    PCC_CUDA_CHECK(cudaGetLastError());
    h->offer_ready = 1;
    return 0;
}

int pcc_launch_take(
    PccHandle* h,
    const double* d_q_src,
    const double* d_matched_totals_src,
    cudaStream_t stream
) {
    if (!h->offer_ready) return PCC_ERR_NO_PENDING_OFFER;
    if (d_matched_totals_src && h->mode != PCC_MODE_FOCAL_MATCHED) {
        return PCC_ERR_UNEXPECTED_MATCHED;
    }
    const size_t mn = static_cast<size_t>(h->M) * static_cast<size_t>(h->N);
    const size_t total_modes = static_cast<size_t>(h->n_spectra) * static_cast<size_t>(h->n_modes);
    const int has_prev = (h->step_idx > 0) ? 1 : 0;

    if (d_q_src != h->d_q) {
        PCC_CUDA_CHECK(cudaMemcpyAsync(
            h->d_q, d_q_src, mn * sizeof(double), cudaMemcpyDeviceToDevice, stream
        ));
    }

    if (h->mode == PCC_MODE_FOCAL_MATCHED) {
        k_update_matched_port<<<static_cast<unsigned int>(h->M), 32, 0, stream>>>(
            h->M, h->N, h->d_q, d_matched_totals_src,
            h->d_incoming, h->d_incoming_err, h->d_prior_u
        );
    }

    const unsigned int blocks = static_cast<unsigned int>((total_modes + 255u) / 256u);
    if (h->mode == PCC_MODE_SHARED) {
        k_take_shared<<<blocks, 256, 0, stream>>>(
            h->M, h->N, h->nx, h->ny, h->nz, has_prev,
            h->inv_vol_hi, h->inv_vol_lo, h->inv_sqrt_vol_hi, h->inv_sqrt_vol_lo,
            h->d_decay, h->d_carry, h->d_ax, h->d_ay, h->d_az,
            h->d_q, h->d_delayed, h->d_delayed_err, h->d_recent, h->d_recent_err,
            h->d_cum_uptake, h->d_cum_err, h->d_deficit_mean
        );
    } else {
        const int is_matched = (h->mode == PCC_MODE_FOCAL_MATCHED) ? 1 : 0;
        k_take_focal<<<blocks, 256, 0, stream>>>(
            h->M, h->N, h->nx, h->ny, h->nz, has_prev, is_matched,
            h->inv_vol_hi, h->inv_vol_lo, h->inv_sqrt_vol_hi, h->inv_sqrt_vol_lo,
            h->d_decay, h->d_carry, h->d_ax, h->d_ay, h->d_az,
            h->d_q, h->d_incoming, h->d_incoming_err,
            h->d_delayed, h->d_delayed_err, h->d_recent, h->d_recent_err,
            h->d_cum_uptake, h->d_cum_err, h->d_deficit_mean
        );
    }

    PCC_CUDA_CHECK(cudaMemcpyAsync(
        h->d_prev, h->d_pos, mn * 3u * sizeof(double), cudaMemcpyDeviceToDevice, stream
    ));
    PCC_CUDA_CHECK(cudaMemcpyAsync(
        h->d_last, h->d_q, mn * sizeof(double), cudaMemcpyDeviceToDevice, stream
    ));
    PCC_CUDA_CHECK(cudaGetLastError());
    ++h->step_idx;
    h->offer_ready = 0;
    return 0;
}

} // namespace

extern "C" {

int cells_pcc_open(
    int device_id,
    int M, int N, int mode,
    int nx, int ny, int nz,
    int n_nodes,
    double lx, double ly, double lz,
    double width, double c_bg_uM, double self_k0,
    const double* h_freq_x, const double* h_scale_x,
    const double* h_freq_y, const double* h_scale_y,
    const double* h_freq_z, const double* h_scale_z,
    const double* h_decay, const double* h_carry,
    const double* h_nodes,
    void** handle_out
) {
    if (!handle_out) return PCC_ERR_INVALID_ARG;
    *handle_out = nullptr;
    if (mode < PCC_MODE_SHARED || mode > PCC_MODE_FOCAL_MATCHED) return PCC_ERR_INVALID_MODE;
    if (M <= 0 || N <= 0 || nx <= 0 || ny <= 0 || nz <= 0 || n_nodes <= 0) {
        return PCC_ERR_INVALID_ARG;
    }
    const int64_t mn64 = static_cast<int64_t>(M) * static_cast<int64_t>(N);
    const int64_t nyz64 = static_cast<int64_t>(ny) * static_cast<int64_t>(nz);
    const int64_t nmodes64 = static_cast<int64_t>(nx) * nyz64;
    if (mn64 <= 0 || mn64 > INT_MAX || nyz64 <= 0 || nyz64 > INT_MAX ||
        nmodes64 <= 0 || nmodes64 > INT_MAX) {
        return PCC_ERR_INVALID_ARG;
    }
    if (!(std::isfinite(lx) && lx > 0.0 && std::isfinite(ly) && ly > 0.0 &&
          std::isfinite(lz) && lz > 0.0 && std::isfinite(width) && width > 0.0 &&
          width < lx && width < ly && width < lz &&
          std::isfinite(c_bg_uM) && c_bg_uM > 0.0 &&
          std::isfinite(self_k0) && self_k0 >= 0.0)) {
        return PCC_ERR_INVALID_ARG;
    }
    if (!h_freq_x || !h_scale_x || !h_freq_y || !h_scale_y || !h_freq_z || !h_scale_z ||
        !h_decay || !h_carry || !h_nodes) {
        return PCC_ERR_INVALID_ARG;
    }

    PCC_CUDA_CHECK(cudaSetDevice(device_id));

    auto* h = new PccHandle();
    h->device_id = device_id;
    h->M = M;
    h->N = N;
    h->mode = mode;
    h->nx = nx;
    h->ny = ny;
    h->nz = nz;
    h->n_modes = static_cast<int>(nmodes64);
    h->n_nodes = n_nodes;
    h->n_spectra = (mode == PCC_MODE_SHARED) ? M : static_cast<int>(mn64);
    h->lx = lx;
    h->ly = ly;
    h->lz = lz;
    h->width = width;
    h->c_bg_uM = c_bg_uM;
    h->self_k0 = self_k0;

    double xy_hi = 0.0, xy_lo = 0.0, vol_hi = 0.0, vol_lo = 0.0;
    cells_pcc_math::two_prod(lx, ly, xy_hi, xy_lo);
    cells_pcc_math::dd_mul_dd(xy_hi, xy_lo, lz, 0.0, vol_hi, vol_lo);
    cells_pcc_math::dd_sqrt(vol_hi, vol_lo, h->sqrt_vol_hi, h->sqrt_vol_lo);
    cells_pcc_math::dd_inv(vol_hi, vol_lo, h->inv_vol_hi, h->inv_vol_lo);
    cells_pcc_math::dd_inv(
        h->sqrt_vol_hi, h->sqrt_vol_lo, h->inv_sqrt_vol_hi, h->inv_sqrt_vol_lo
    );
    h->inv_vol = h->inv_vol_hi;

    auto fail = [&](int rc) {
        (void)cudaGetLastError();
        pcc_destroy(h);
        return rc;
    };
    if (cudaStreamCreate(&h->stream) != cudaSuccess) return fail(-1001);
    if (cudaEventCreateWithFlags(&h->sync_ev, cudaEventDisableTiming) != cudaSuccess) {
        return fail(-1001);
    }
    h->last_stream = h->stream;
    h->has_stream_work = 0;
    h->err_unchecked = 0;

    auto dalloc_f64 = [&](size_t count) -> double* {
        if (count == 0) return nullptr;
        double* p = nullptr;
        if (cudaMalloc(&p, count * sizeof(double)) != cudaSuccess) return nullptr;
        h->allocs.push_back(p);
        return p;
    };
    auto dalloc_i32 = [&](size_t count) -> int* {
        if (count == 0) return nullptr;
        int* p = nullptr;
        if (cudaMalloc(&p, count * sizeof(int)) != cudaSuccess) return nullptr;
        h->allocs.push_back(p);
        return p;
    };

    const size_t mn = static_cast<size_t>(M) * static_cast<size_t>(N);
    const size_t n_spec_total = static_cast<size_t>(h->n_spectra) * static_cast<size_t>(h->n_modes);

    h->d_freq_x = dalloc_f64(nx); h->d_scale_x = dalloc_f64(nx);
    h->d_freq_y = dalloc_f64(ny); h->d_scale_y = dalloc_f64(ny);
    h->d_freq_z = dalloc_f64(nz); h->d_scale_z = dalloc_f64(nz);
    h->d_decay = dalloc_f64(h->n_modes);
    h->d_carry = dalloc_f64(h->n_modes);
    h->d_nodes = dalloc_f64(static_cast<size_t>(n_nodes) * 3u);

    h->d_pos = dalloc_f64(mn * 3u);
    h->d_prev = dalloc_f64(mn * 3u);
    h->d_last = dalloc_f64(mn);
    h->d_q = dalloc_f64(mn);
    h->d_ax = dalloc_f64(mn * static_cast<size_t>(nx));
    h->d_ay = dalloc_f64(mn * static_cast<size_t>(ny));
    h->d_az = dalloc_f64(mn * static_cast<size_t>(nz));
    h->d_short = dalloc_f64(mn);
    h->d_offer = dalloc_f64(mn);
    h->d_delayed = dalloc_f64(n_spec_total);
    h->d_delayed_err = dalloc_f64(h->n_spectra);
    h->d_recent = dalloc_f64(n_spec_total);
    h->d_recent_err = dalloc_f64(h->n_spectra);
    h->d_spectrum = dalloc_f64(n_spec_total);
    h->d_cum_uptake = dalloc_f64(h->n_spectra);
    h->d_cum_err = dalloc_f64(h->n_spectra);
    h->d_deficit_mean = dalloc_f64(h->n_spectra);
    h->d_err_flag = dalloc_i32(1);

    if (mode == PCC_MODE_FOCAL_MATCHED) {
        h->d_incoming = dalloc_f64(mn);
        h->d_incoming_err = dalloc_f64(mn);
        h->d_prior_u = dalloc_f64(mn);
        h->d_matched_totals = dalloc_f64(M);
        if (!h->d_incoming || !h->d_incoming_err || !h->d_prior_u || !h->d_matched_totals) {
            return fail(-1002);
        }
    }

    if (!h->d_freq_x || !h->d_scale_x || !h->d_freq_y || !h->d_scale_y ||
        !h->d_freq_z || !h->d_scale_z || !h->d_decay || !h->d_carry || !h->d_nodes ||
        !h->d_pos || !h->d_prev || !h->d_last || !h->d_q ||
        !h->d_ax || !h->d_ay || !h->d_az || !h->d_short || !h->d_offer ||
        !h->d_delayed || !h->d_delayed_err || !h->d_recent || !h->d_recent_err || !h->d_spectrum ||
        !h->d_cum_uptake || !h->d_cum_err || !h->d_deficit_mean || !h->d_err_flag) {
        return fail(-1002);
    }

    if (cudaMemcpyAsync(h->d_freq_x, h_freq_x, static_cast<size_t>(nx) * sizeof(double), cudaMemcpyHostToDevice, h->stream) != cudaSuccess ||
        cudaMemcpyAsync(h->d_scale_x, h_scale_x, static_cast<size_t>(nx) * sizeof(double), cudaMemcpyHostToDevice, h->stream) != cudaSuccess ||
        cudaMemcpyAsync(h->d_freq_y, h_freq_y, static_cast<size_t>(ny) * sizeof(double), cudaMemcpyHostToDevice, h->stream) != cudaSuccess ||
        cudaMemcpyAsync(h->d_scale_y, h_scale_y, static_cast<size_t>(ny) * sizeof(double), cudaMemcpyHostToDevice, h->stream) != cudaSuccess ||
        cudaMemcpyAsync(h->d_freq_z, h_freq_z, static_cast<size_t>(nz) * sizeof(double), cudaMemcpyHostToDevice, h->stream) != cudaSuccess ||
        cudaMemcpyAsync(h->d_scale_z, h_scale_z, static_cast<size_t>(nz) * sizeof(double), cudaMemcpyHostToDevice, h->stream) != cudaSuccess ||
        cudaMemcpyAsync(h->d_decay, h_decay, static_cast<size_t>(h->n_modes) * sizeof(double), cudaMemcpyHostToDevice, h->stream) != cudaSuccess ||
        cudaMemcpyAsync(h->d_carry, h_carry, static_cast<size_t>(h->n_modes) * sizeof(double), cudaMemcpyHostToDevice, h->stream) != cudaSuccess ||
        cudaMemcpyAsync(h->d_nodes, h_nodes, static_cast<size_t>(n_nodes) * 3u * sizeof(double), cudaMemcpyHostToDevice, h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_prev, 0, mn * 3u * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_last, 0, mn * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_delayed, 0, n_spec_total * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_delayed_err, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_recent, 0, n_spec_total * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_recent_err, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_cum_uptake, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_cum_err, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_deficit_mean, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_err_flag, 0, sizeof(int), h->stream) != cudaSuccess) {
        return fail(-1003);
    }
    if (mode == PCC_MODE_FOCAL_MATCHED) {
        if (cudaMemsetAsync(h->d_incoming, 0, mn * sizeof(double), h->stream) != cudaSuccess ||
            cudaMemsetAsync(h->d_incoming_err, 0, mn * sizeof(double), h->stream) != cudaSuccess ||
            cudaMemsetAsync(h->d_prior_u, 0, mn * sizeof(double), h->stream) != cudaSuccess) {
            return fail(-1003);
        }
    }
    if (cudaStreamSynchronize(h->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return fail(-1004);
    }

    *handle_out = static_cast<void*>(h);
    return 0;
}

int cells_pcc_offer(
    void* handle,
    const double* h_pos,       // [M * N * 3]
    double* h_offer_out        // [M * N]
) {
    if (!handle || !h_pos || !h_offer_out) return PCC_ERR_INVALID_ARG;
    auto* h = static_cast<PccHandle*>(handle);
    const size_t mn = static_cast<size_t>(h->M) * static_cast<size_t>(h->N);
    if (!host_all_finite(h_pos, mn * 3u)) return PCC_ERR_NONFINITE_INPUT;

    PCC_CUDA_CHECK(cudaSetDevice(h->device_id));
    {
        const int w_rc = pcc_wait_for_prev_stream(h, h->stream);
        if (w_rc != 0) return w_rc;
    }
    PCC_CUDA_CHECK(cudaMemcpyAsync(
        h->d_pos, h_pos, mn * 3u * sizeof(double), cudaMemcpyHostToDevice, h->stream
    ));
    const int rc = pcc_launch_offer(h, h->d_pos, h->d_offer, h->stream);
    if (rc != 0) return rc;

    int err_flag = 0;
    PCC_CUDA_CHECK(cudaMemcpyAsync(
        h_offer_out, h->d_offer, mn * sizeof(double), cudaMemcpyDeviceToHost, h->stream
    ));
    PCC_CUDA_CHECK(cudaMemcpyAsync(
        &err_flag, h->d_err_flag, sizeof(int), cudaMemcpyDeviceToHost, h->stream
    ));
    PCC_CUDA_CHECK(cudaStreamSynchronize(h->stream));
    pcc_mark_stream_work(h, h->stream, true);
    h->err_unchecked = 0;
    if (err_flag != 0) {
        h->offer_ready = 0;
        return err_flag;
    }
    return 0;
}

int cells_pcc_take(
    void* handle,
    const double* h_q,              // [M * N]
    const double* h_matched_totals  // [M] nullable (only valid in FOCAL_MATCHED)
) {
    if (!handle || !h_q) return PCC_ERR_INVALID_ARG;
    auto* h = static_cast<PccHandle*>(handle);
    if (!h->offer_ready) return PCC_ERR_NO_PENDING_OFFER;
    if (h_matched_totals && h->mode != PCC_MODE_FOCAL_MATCHED) {
        return PCC_ERR_UNEXPECTED_MATCHED;
    }
    const size_t mn = static_cast<size_t>(h->M) * static_cast<size_t>(h->N);
    if (!host_all_finite(h_q, mn)) return PCC_ERR_NONFINITE_INPUT;
    if (h_matched_totals && !host_all_finite(h_matched_totals, static_cast<size_t>(h->M))) {
        return PCC_ERR_NONFINITE_INPUT;
    }

    PCC_CUDA_CHECK(cudaSetDevice(h->device_id));
    {
        const int w_rc = pcc_wait_for_prev_stream(h, h->stream);
        if (w_rc != 0) return w_rc;
    }
    PCC_CUDA_CHECK(cudaMemcpyAsync(
        h->d_q, h_q, mn * sizeof(double), cudaMemcpyHostToDevice, h->stream
    ));
    const double* d_mt = nullptr;
    if (h_matched_totals) {
        PCC_CUDA_CHECK(cudaMemcpyAsync(
            h->d_matched_totals, h_matched_totals,
            static_cast<size_t>(h->M) * sizeof(double), cudaMemcpyHostToDevice, h->stream
        ));
        d_mt = h->d_matched_totals;
    }
    const int rc = pcc_launch_take(h, h->d_q, d_mt, h->stream);
    if (rc != 0) return rc;
    PCC_CUDA_CHECK(cudaStreamSynchronize(h->stream));
    pcc_mark_stream_work(h, h->stream, true);
    return 0;
}

int cells_pcc_step(
    void* handle,
    const double* h_pos,            // [M * N * 3]
    const double* h_q,              // [M * N]
    const double* h_matched_totals, // [M] nullable
    double* h_offer_out             // [M * N]
) {
    const int rc_offer = cells_pcc_offer(handle, h_pos, h_offer_out);
    if (rc_offer != 0) return rc_offer;
    return cells_pcc_take(handle, h_q, h_matched_totals);
}

int cells_pcc_offer_device(
    void* handle,
    const double* d_pos,      // device [M * N * 3]
    double* d_offer_out,      // device [M * N]
    void* cuda_stream,        // cudaStream_t or nullptr (uses handle stream)
    int sync                  // 0 = async device-to-device, 1 = sync & check err_flag
) {
    if (!handle || !d_pos || !d_offer_out) return PCC_ERR_INVALID_ARG;
    auto* h = static_cast<PccHandle*>(handle);
    PCC_CUDA_CHECK(cudaSetDevice(h->device_id));
    cudaStream_t st = cuda_stream ? static_cast<cudaStream_t>(cuda_stream) : h->stream;
    {
        const int w_rc = pcc_wait_for_prev_stream(h, st);
        if (w_rc != 0) return w_rc;
    }

    const int rc = pcc_launch_offer(h, d_pos, d_offer_out, st);
    if (rc != 0) return rc;
    if (sync) {
        int err_flag = 0;
        PCC_CUDA_CHECK(cudaMemcpyAsync(
            &err_flag, h->d_err_flag, sizeof(int), cudaMemcpyDeviceToHost, st
        ));
        PCC_CUDA_CHECK(cudaStreamSynchronize(st));
        pcc_mark_stream_work(h, st, true);
        h->err_unchecked = 0;
        if (err_flag != 0) {
            h->offer_ready = 0;
            return err_flag;
        }
    } else {
        pcc_mark_stream_work(h, st, false);
        h->err_unchecked = 1;
    }
    return 0;
}

int cells_pcc_take_device(
    void* handle,
    const double* d_q,              // device [M * N]
    const double* d_matched_totals, // device [M] nullable
    void* cuda_stream,              // cudaStream_t or nullptr
    int sync                        // 0 = async device-to-device, 1 = sync
) {
    if (!handle || !d_q) return PCC_ERR_INVALID_ARG;
    auto* h = static_cast<PccHandle*>(handle);
    if (!h->offer_ready) return PCC_ERR_NO_PENDING_OFFER;
    if (d_matched_totals && h->mode != PCC_MODE_FOCAL_MATCHED) {
        return PCC_ERR_UNEXPECTED_MATCHED;
    }
    PCC_CUDA_CHECK(cudaSetDevice(h->device_id));
    cudaStream_t st = cuda_stream ? static_cast<cudaStream_t>(cuda_stream) : h->stream;
    {
        const int w_rc = pcc_wait_for_prev_stream(h, st);
        if (w_rc != 0) return w_rc;
    }

    const int rc = pcc_launch_take(h, d_q, d_matched_totals, st);
    if (rc != 0) return rc;
    if (sync) {
        PCC_CUDA_CHECK(cudaStreamSynchronize(st));
        pcc_mark_stream_work(h, st, true);
    } else {
        pcc_mark_stream_work(h, st, false);
    }
    return 0;
}

int cells_pcc_get_spectrum(
    void* handle,
    double* h_spectrum_out // [n_spectra * n_modes]
) {
    if (!handle || !h_spectrum_out) return PCC_ERR_INVALID_ARG;
    auto* h = static_cast<PccHandle*>(handle);
    PCC_CUDA_CHECK(cudaSetDevice(h->device_id));
    {
        const int w_rc = pcc_wait_for_prev_stream(h, h->stream);
        if (w_rc != 0) return w_rc;
    }

    const size_t total = static_cast<size_t>(h->n_spectra) * static_cast<size_t>(h->n_modes);
    const unsigned int blocks = static_cast<unsigned int>((total + 255u) / 256u);
    const int is_matched = (h->mode == PCC_MODE_FOCAL_MATCHED) ? 1 : 0;
    k_assemble_spectrum<<<blocks, 256, 0, h->stream>>>(
        h->n_spectra, h->n_modes, is_matched,
        h->inv_sqrt_vol_hi, h->inv_sqrt_vol_lo,
        h->d_delayed, h->d_delayed_err,
        h->d_recent, h->d_recent_err,
        h->d_incoming, h->d_incoming_err,
        h->d_spectrum
    );
    PCC_CUDA_CHECK(cudaGetLastError());
    PCC_CUDA_CHECK(cudaMemcpyAsync(
        h_spectrum_out, h->d_spectrum, total * sizeof(double), cudaMemcpyDeviceToHost, h->stream
    ));
    PCC_CUDA_CHECK(cudaStreamSynchronize(h->stream));
    pcc_mark_stream_work(h, h->stream, true);
    return 0;
}

int cells_pcc_set_spectrum(
    void* handle,
    const double* h_spectrum_in // [n_spectra * n_modes]
) {
    if (!handle || !h_spectrum_in) return PCC_ERR_INVALID_ARG;
    auto* h = static_cast<PccHandle*>(handle);
    const size_t total = static_cast<size_t>(h->n_spectra) * static_cast<size_t>(h->n_modes);
    if (!host_all_finite(h_spectrum_in, total)) return PCC_ERR_NONFINITE_INPUT;

    PCC_CUDA_CHECK(cudaSetDevice(h->device_id));
    {
        const int w_rc = pcc_wait_for_prev_stream(h, h->stream);
        if (w_rc != 0) return w_rc;
    }
    const size_t mn = static_cast<size_t>(h->M) * static_cast<size_t>(h->N);

    PCC_CUDA_CHECK(cudaMemcpyAsync(
        h->d_delayed, h_spectrum_in, total * sizeof(double), cudaMemcpyHostToDevice, h->stream
    ));
    PCC_CUDA_CHECK(cudaMemsetAsync(
        h->d_delayed_err, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream
    ));
    PCC_CUDA_CHECK(cudaMemsetAsync(h->d_recent, 0, total * sizeof(double), h->stream));
    PCC_CUDA_CHECK(cudaMemsetAsync(
        h->d_recent_err, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream
    ));
    PCC_CUDA_CHECK(cudaMemsetAsync(h->d_prev, 0, mn * 3u * sizeof(double), h->stream));
    PCC_CUDA_CHECK(cudaMemsetAsync(h->d_last, 0, mn * sizeof(double), h->stream));
    PCC_CUDA_CHECK(cudaMemsetAsync(h->d_err_flag, 0, sizeof(int), h->stream));
    if (h->mode == PCC_MODE_FOCAL_MATCHED) {
        PCC_CUDA_CHECK(cudaMemsetAsync(h->d_incoming, 0, mn * sizeof(double), h->stream));
        PCC_CUDA_CHECK(cudaMemsetAsync(h->d_incoming_err, 0, mn * sizeof(double), h->stream));
        PCC_CUDA_CHECK(cudaMemsetAsync(h->d_prior_u, 0, mn * sizeof(double), h->stream));
    }

    const unsigned int s_blocks = static_cast<unsigned int>((h->n_spectra + 127) / 128);
    k_init_cum_from_spectrum<<<s_blocks, 128, 0, h->stream>>>(
        h->n_spectra, h->n_modes,
        h->sqrt_vol_hi, h->sqrt_vol_lo,
        h->inv_sqrt_vol_hi, h->inv_sqrt_vol_lo,
        h->d_delayed, h->d_cum_uptake, h->d_cum_err, h->d_deficit_mean
    );
    PCC_CUDA_CHECK(cudaGetLastError());
    PCC_CUDA_CHECK(cudaStreamSynchronize(h->stream));
    pcc_mark_stream_work(h, h->stream, true);
    h->step_idx = 0;
    h->offer_ready = 0;
    h->err_unchecked = 0;
    return 0;
}

int cells_pcc_get_deficit(
    void* handle,
    double* h_deficit_mean_out // [M] for SHARED, [M * N] for FOCAL_SELF / FOCAL_MATCHED
) {
    if (!handle || !h_deficit_mean_out) return PCC_ERR_INVALID_ARG;
    auto* h = static_cast<PccHandle*>(handle);
    PCC_CUDA_CHECK(cudaSetDevice(h->device_id));
    {
        const int w_rc = pcc_wait_for_prev_stream(h, h->stream);
        if (w_rc != 0) return w_rc;
    }
    PCC_CUDA_CHECK(cudaMemcpyAsync(
        h_deficit_mean_out, h->d_deficit_mean,
        static_cast<size_t>(h->n_spectra) * sizeof(double),
        cudaMemcpyDeviceToHost, h->stream
    ));
    PCC_CUDA_CHECK(cudaStreamSynchronize(h->stream));
    pcc_mark_stream_work(h, h->stream, true);
    return 0;
}

int cells_pcc_get_last_error(void* handle, int* h_err_flag_out) {
    if (!handle || !h_err_flag_out) return PCC_ERR_INVALID_ARG;
    auto* h = static_cast<PccHandle*>(handle);
    PCC_CUDA_CHECK(cudaSetDevice(h->device_id));
    {
        const int w_rc = pcc_wait_for_prev_stream(h, h->stream);
        if (w_rc != 0) return w_rc;
    }
    PCC_CUDA_CHECK(cudaMemcpyAsync(
        h_err_flag_out, h->d_err_flag, sizeof(int), cudaMemcpyDeviceToHost, h->stream
    ));
    PCC_CUDA_CHECK(cudaStreamSynchronize(h->stream));
    pcc_mark_stream_work(h, h->stream, true);
    h->err_unchecked = 0;
    return 0;
}

int cells_pcc_close(void* handle) {
    pcc_destroy(static_cast<PccHandle*>(handle));
    return 0;
}

} // extern "C"

#endif // PCC_HOST_MATH_ONLY
