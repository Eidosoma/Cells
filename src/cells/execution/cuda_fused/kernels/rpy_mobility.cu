// Neutral FP64 + Certified Mixed-Precision CUDA backend for dense generalized
// Rotne-Prager-Yamakawa (RPY) Stokes hydrodynamics.
//
// Physical/mathematical formulation:
//   - Zuk, Wajnryb, Mizerski & Szymczak (2014), J. Fluid Mech. 741, R5:
//       * Eq. (3.1): Translational RPY mobility for spheres of arbitrary radii
//         (non-overlapping, partially overlapping, and complete inclusion),
//         with optional partition coupling modes and C-fold cyclic sector copies
//         about the x-axis.
//       * Eqs. (3.2)-(3.5): Equal-shell and split-shell (force radius b,
//         torque radius u) tangent-projected force-torque (G) and
//         torque-torque (D) coupling blocks for the trailing m <= n sites.
//   - Certified dense SPD resistance solve (M F = J, R = copies * J^T F):
//       * Pure FP64 mode: cusolverDnDpotrf + Dpotrs + cublasDgemm on a working
//         copy d_M_work while keeping d_M untouched for exact per-column FP64
//         residual certification max_c ||(d_M @ F - J)[:, c]||_2 / ||J[:, c]||_2.
//       * Mixed-precision iterative refinement mode: FP32 Spotrf preconditioner
//         with exact FP64 cublasDgemm residuals against untouched d_M, plus
//         automatic fail-closed fallback to exact FP64 Dpotrf whenever Spotrf
//         fails or the exact FP64 relative residual exceeds fallback_tol.
//   - Pure-FP64 augmented Cholesky whitened factor solve (Y, Z, bare, forces,
//     torque, R, min_diag_L, min_diag_LS).
//   - Ordered block mobility decomposition (block-diagonal -> leading subset ->
//     full coupled) with exact bilinear contrast forms and GPU Hager-Higham
//     1-norm reciprocal condition number estimator (rcond).
//
// Compiled with nvcc -O3 -std=c++17 --fmad=false -Xcompiler -fPIC,-O3,-ffp-contract=off,-Wall,-Wextra,-Werror
// and CUBLAS_PEDANTIC_MATH enabled on the cuBLAS handle.

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {

constexpr double PI_VAL = 3.141592653589793238462643383279502884;
constexpr double COINCIDENT_TOL = 1.0e-12;
constexpr size_t PINNED_STAGING_THRESHOLD_DOUBLES = 65536;

// Error code mapping matching decode_rpy_error() in rpy_mobility.py:
//    0           : Success
//   -1           : Invalid handle, null pointer, or invalid dimension/parameter
//   -2           : Invalid (zero or non-finite) RHS column norm
//   -3           : Invalid coupling mode or cyclic copy count
//   -4           : Invalid block_cuts partition
//    1           : Non-positive or non-finite radius detected on device
//    2           : Coincident or nearly coincident sites (r < 1e-12) detected on device
//    3           : Mismatched trailing site force radii detected on device
//    100 + info  : Cholesky factorization (Dpotrf) failed at leading minor `info`
//    200 + info  : Triangular solve (Dpotrs) failed at argument `info`
//   -(1000 + e)  : CUDA runtime error cudaError_t(e)
//   -(2000 + s)  : cuBLAS status error cublasStatus_t(s)
//   -(3000 + s)  : cuSOLVER status error cusolverStatus_t(s)

inline int map_cuda_err(cudaError_t err) {
    return (err == cudaSuccess) ? 0 : -(1000 + static_cast<int>(err));
}

inline int map_cublas_err(cublasStatus_t st) {
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : -(2000 + static_cast<int>(st));
}

inline int map_cusolver_err(cusolverStatus_t st) {
    return (st == CUSOLVER_STATUS_SUCCESS) ? 0 : -(3000 + static_cast<int>(st));
}

#define CHECK_CUDA(expr)                             \
    do {                                             \
        const cudaError_t _e = (expr);               \
        if (_e != cudaSuccess) return map_cuda_err(_e); \
    } while (0)

#define CHECK_CUBLAS(expr)                                 \
    do {                                                   \
        const cublasStatus_t _s = (expr);                  \
        if (_s != CUBLAS_STATUS_SUCCESS) return map_cublas_err(_s); \
    } while (0)

#define CHECK_CUSOLVER(expr)                                   \
    do {                                                       \
        const cusolverStatus_t _s = (expr);                    \
        if (_s != CUSOLVER_STATUS_SUCCESS) return map_cusolver_err(_s); \
    } while (0)

// Atomic min/max for FP64 using CAS on uint64_t bit representation.
// Propagates NaN stickily so device-side residual/pivot checks never swallow NaN.
__device__ __forceinline__ void atomicMinDouble(double* addr, double val) {
    unsigned long long* ull = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *ull;
    while (true) {
        const double cur = __longlong_as_double(static_cast<long long>(old));
        if (isnan(cur)) break;
        if (!isnan(val) && !(val < cur)) break;
        const unsigned long long assumed = old;
        old = atomicCAS(
            ull, assumed, static_cast<unsigned long long>(__double_as_longlong(val))
        );
        if (old == assumed) break;
    }
}

__device__ __forceinline__ void atomicMaxDouble(double* addr, double val) {
    unsigned long long* ull = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *ull;
    while (true) {
        const double cur = __longlong_as_double(static_cast<long long>(old));
        if (isnan(cur)) break;
        if (!isnan(val) && !(val > cur)) break;
        const unsigned long long assumed = old;
        old = atomicCAS(
            ull, assumed, static_cast<unsigned long long>(__double_as_longlong(val))
        );
        if (old == assumed) break;
    }
}

__device__ __forceinline__ double max_abs_nan_sticky(double a, double b) {
    if (isnan(a)) return a;
    if (isnan(b)) return b;
    return (a > b) ? a : b;
}

// ============================================================================
// Device Kernels: Exact Translational & Tangent-Spin Generalized RPY
// ============================================================================

__global__ void k_rpy_dense_fp64(
    int n,
    double eta,
    const double* __restrict__ xyz,   // [n, 3]
    const double* __restrict__ rad,   // [n]
    const int* __restrict__ group,    // [n]
    int coupling,                     // 0, 1, or 2
    int copies,                       // >= 1
    double* __restrict__ M_col,       // [3n, 3n] column-major
    int* __restrict__ err_flag
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || j >= n || i < j) return;

    const double scale = 1.0 / (6.0 * PI_VAL * eta);
    const int ii = group[i];
    const int jj = group[j];
    const double a = rad[i];
    const double b = rad[j];
    if (!(a > 0.0) || !(b > 0.0)) {
        atomicExch(err_flag, 1);
        return;
    }

    const double xi = xyz[3 * i + 0], yi = xyz[3 * i + 1], zi = xyz[3 * i + 2];
    const double yx = xyz[3 * j + 0], yy = xyz[3 * j + 1], yz = xyz[3 * j + 2];

    // Unconditionally guard against coincident distinct input sites regardless of coupling.
    if (i != j) {
        const double h0 = xi - yx;
        const double l0 = yi - yy;
        const double t0 = zi - yz;
        const double d0 = sqrt(h0 * h0 + l0 * l0 + t0 * t0);
        if (!(d0 >= COINCIDENT_TOL)) {
            atomicExch(err_flag, 2);
            return;
        }
    }

    double m00 = 0.0, m10 = 0.0, m20 = 0.0;
    double m01 = 0.0, m11 = 0.0, m21 = 0.0;
    double m02 = 0.0, m12 = 0.0, m22 = 0.0;
    const double inv_copies = 1.0 / static_cast<double>(copies);

    for (int k = 0; k < copies; ++k) {
        if (coupling < 2 && ((ii < 0) != (jj < 0))) continue;
        if (coupling == 0 && ii >= 0 && (ii != jj || k != 0)) continue;
        const double ang = static_cast<double>(k) * (2.0 * PI_VAL * inv_copies);
        const double c = (k == 0) ? 1.0 : cos(ang);
        const double s = (k == 0) ? 0.0 : sin(ang);
        const double u = yx;
        const double v = c * yy - s * yz;
        const double w = s * yy + c * yz;

        const double h = xi - u;
        const double l = yi - v;
        const double t = zi - w;
        const double d2 = h * h + l * l + t * t;
        const double d = sqrt(d2);
        if ((i != j || k != 0) && !(d >= COINCIDENT_TOL)) {
            atomicExch(err_flag, 2);
            return;
        }

        double A = 0.0, B = 0.0;
        if (i == j && k == 0) {
            A = scale / a;
            B = 0.0;
        } else if (d >= a + b) {
            const double q = (a * a + b * b) / d2;
            const double f = 0.75 * scale / d;
            A = f * (1.0 + q / 3.0);
            B = f * (1.0 - q) / d2;
        } else if (d <= fabs(a - b)) {
            A = scale / fmax(a, b);
            B = 0.0;
        } else {
            const double dm = (a - b) * (a - b);
            const double y1 = dm + 3.0 * d2;
            const double z = dm - d2;
            const double f = scale / (32.0 * a * b * d * d2);
            A = f * (16.0 * d * d2 * (a + b) - y1 * y1);
            B = 3.0 * f * z * z / d2;
        }

        const double hh = A + B * h * h;
        const double ll = A + B * l * l;
        const double tt = A + B * t * t;
        const double hl = B * h * l;
        const double ht = B * h * t;
        const double lt = B * l * t;

        m00 += hh;
        m10 += hl;
        m20 += ht;
        m01 += c * hl + s * ht;
        m11 += c * ll + s * lt;
        m21 += c * lt + s * tt;
        m02 += -s * hl + c * ht;
        m12 += -s * ll + c * lt;
        m22 += -s * lt + c * tt;
    }

    const size_t ld = static_cast<size_t>(3 * n);
    double* c0 = M_col + static_cast<size_t>(3 * i) + ld * static_cast<size_t>(3 * j);
    double* c1 = c0 + ld;
    double* c2 = c1 + ld;

    if (i != j) {
        c0[0] = m00; c0[1] = m10; c0[2] = m20;
        c1[0] = m01; c1[1] = m11; c1[2] = m21;
        c2[0] = m02; c2[1] = m12; c2[2] = m22;

        double* u0 = M_col + static_cast<size_t>(3 * j) + ld * static_cast<size_t>(3 * i);
        double* u1 = u0 + ld;
        double* u2 = u1 + ld;
        u0[0] = m00; u0[1] = m01; u0[2] = m02;
        u1[0] = m10; u1[1] = m11; u1[2] = m12;
        u2[0] = m20; u2[1] = m21; u2[2] = m22;
    } else {
        // Exact symmetrization of diagonal 3x3 block for cyclic copies >= 1.
        const double s10 = 0.5 * (m10 + m01);
        const double s20 = 0.5 * (m20 + m02);
        const double s21 = 0.5 * (m21 + m12);
        c0[0] = m00; c0[1] = s10; c0[2] = s20;
        c1[0] = s10; c1[1] = m11; c1[2] = s21;
        c2[0] = s20; c2[1] = s21; c2[2] = m22;
    }
}

// Translational RPY Eq. (3.1) assembled into leading [0:3n, 0:3n] of an augmented
// matrix with arbitrary leading dimension ld >= 3n (full coupling, single copy).
__global__ void k_rpy_dense_ld_fp64(
    int n,
    int ld_i,
    double eta,
    const double* __restrict__ xyz,
    const double* __restrict__ rad,
    double* __restrict__ A_col,
    int* __restrict__ err_flag
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || j >= n || i < j) return;

    const double scale = 1.0 / (6.0 * PI_VAL * eta);
    const double a = rad[i];
    const double b = rad[j];
    if (!(a > 0.0) || !(b > 0.0)) {
        atomicExch(err_flag, 1);
        return;
    }

    const double h = xyz[3 * i + 0] - xyz[3 * j + 0];
    const double l = xyz[3 * i + 1] - xyz[3 * j + 1];
    const double t = xyz[3 * i + 2] - xyz[3 * j + 2];
    const double d2 = h * h + l * l + t * t;
    const double d = sqrt(d2);
    if (i != j && !(d >= COINCIDENT_TOL)) {
        atomicExch(err_flag, 2);
        return;
    }

    double A = 0.0, B = 0.0;
    if (i == j) {
        A = scale / a;
        B = 0.0;
    } else if (d >= a + b) {
        const double q = (a * a + b * b) / d2;
        const double f = 0.75 * scale / d;
        A = f * (1.0 + q / 3.0);
        B = f * (1.0 - q) / d2;
    } else if (d <= fabs(a - b)) {
        A = scale / fmax(a, b);
        B = 0.0;
    } else {
        const double dm = (a - b) * (a - b);
        const double y1 = dm + 3.0 * d2;
        const double z = dm - d2;
        const double f = scale / (32.0 * a * b * d * d2);
        A = f * (16.0 * d * d2 * (a + b) - y1 * y1);
        B = 3.0 * f * z * z / d2;
    }

    const double hh = A + B * h * h;
    const double ll = A + B * l * l;
    const double tt = A + B * t * t;
    const double hl = B * h * l;
    const double ht = B * h * t;
    const double lt = B * l * t;

    const size_t ld = static_cast<size_t>(ld_i);
    double* c0 = A_col + static_cast<size_t>(3 * i) + ld * static_cast<size_t>(3 * j);
    c0[0] = hh; c0[1] = hl; c0[2] = ht;
    double* c1 = c0 + ld;
    c1[0] = hl; c1[1] = ll; c1[2] = lt;
    double* c2 = c1 + ld;
    c2[0] = ht; c2[1] = lt; c2[2] = tt;

    if (i != j) {
        double* u0 = A_col + static_cast<size_t>(3 * j) + ld * static_cast<size_t>(3 * i);
        u0[0] = hh; u0[1] = hl; u0[2] = ht;
        double* u1 = u0 + ld;
        u1[0] = hl; u1[1] = ll; u1[2] = lt;
        double* u2 = u1 + ld;
        u2[0] = ht; u2[1] = lt; u2[2] = tt;
    }
}

// Check distinct leading sites [0, n_lead) for coincident pairs (r < 1e-12).
__global__ void k_check_leading_coincident_fp64(
    int n_lead,
    const double* __restrict__ x,
    int* __restrict__ err_flag
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n_lead || j >= i) return;
    const double dx = x[3 * i + 0] - x[3 * j + 0];
    const double dy = x[3 * i + 1] - x[3 * j + 1];
    const double dz = x[3 * i + 2] - x[3 * j + 2];
    const double r = sqrt(dx * dx + dy * dy + dz * dz);
    if (!(r >= COINCIDENT_TOL)) {
        atomicExch(err_flag, 2);
    }
}

// Tangent-spin generalized RPY blocks G[3n, m] and D[m, m] (Zuk et al. 2014 Eqs. 3.2-3.5).
// Equal-shell when torque_radius <= 0.0 (uses radius[n - 1]); split-shell when torque_radius > 0.0.
__global__ void k_axial_rpy_fp64(
    int n,
    int m,
    double eta,
    double torque_radius,
    const double* __restrict__ x,       // [n, 3]
    const double* __restrict__ radius,  // [n]
    const double* __restrict__ tang,    // [m, 3]
    double* __restrict__ G_col,         // [3n, m] col-major
    double* __restrict__ D_col,         // [m, m] col-major
    int* __restrict__ err_flag
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (k >= m || j >= n) return;

    const double scale = 1.0 / (8.0 * PI_VAL * eta);
    const double b_tail = radius[n - 1];
    const double a = (torque_radius > 0.0) ? torque_radius : b_tail;
    const double b = radius[j];
    if (!(b_tail > 0.0) || !(a > 0.0) || !(b > 0.0)) {
        atomicExch(err_flag, 1);
        return;
    }

    const int i = n - m + k;
    if (j == 0 && radius[i] != b_tail) {
        atomicExch(err_flag, 3);
        return;
    }

    const double rr = scale / (a * a * a);
    const double vx = tang[3 * k + 0];
    const double vy = tang[3 * k + 1];
    const double vz = tang[3 * k + 2];
    const size_t ldG = static_cast<size_t>(3 * n);
    double* col = G_col + ldG * static_cast<size_t>(k);

    if (i == j) {
        col[3 * j + 0] = 0.0;
        col[3 * j + 1] = 0.0;
        col[3 * j + 2] = 0.0;
        D_col[static_cast<size_t>(m) * static_cast<size_t>(k) + static_cast<size_t>(k)] = rr;
        return;
    }

    const double dx = x[3 * i + 0] - x[3 * j + 0];
    const double dy = x[3 * i + 1] - x[3 * j + 1];
    const double dz = x[3 * i + 2] - x[3 * j + 2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    const double r = sqrt(r2);
    if (!(r >= COINCIDENT_TOL)) {
        atomicExch(err_flag, 2);
        return;
    }

    double coeff = 0.0;
    if (r >= a + b) {
        coeff = scale / (r * r2);
    } else if (r <= fabs(a - b)) {
        coeff = (a > b) ? rr : 0.0;
    } else {
        const double h = (a - b) + r;
        const double q = (b - a) + r;
        const double p = (a + b) - r;
        coeff = rr * h * h * (3.0 * p * q + 2.0 * b * h)
              / (16.0 * b * r * r2);
    }
    col[3 * j + 0] = coeff * (dy * vz - dz * vy);
    col[3 * j + 1] = coeff * (dz * vx - dx * vz);
    col[3 * j + 2] = coeff * (dx * vy - dy * vx);

    if (j >= n - m && j < i) {
        const int l = j - (n - m);
        const double wx = tang[3 * l + 0];
        const double wy = tang[3 * l + 1];
        const double wz = tang[3 * l + 2];
        const double dot = vx * wx + vy * wy + vz * wz;
        const double radial = (vx * dx + vy * dy + vz * dz) * (wx * dx + wy * dy + wz * dz) / r2;
        double z = 0.0;
        if (r >= 2.0 * a) {
            z = scale * (3.0 * radial - dot) / (2.0 * r * r2);
        } else {
            const double u = r / a;
            z = rr * (
                (1.0 - u * (54.0 - 5.0 * u * u) / 64.0) * dot
                + u * (18.0 - 3.0 * u * u) * radial / 64.0
            );
        }
        D_col[static_cast<size_t>(m) * static_cast<size_t>(k) + static_cast<size_t>(l)] = z;
        D_col[static_cast<size_t>(m) * static_cast<size_t>(l) + static_cast<size_t>(k)] = z;
    }
}

// Assemble tangent-spin blocks s*G, s*G^T, s^2*D directly into augmented (3n+m)x(3n+m)
// symmetric column-major matrix A_col (ld = 3n + m).
__global__ void k_axial_rpy_into_aug_fp64(
    int n,
    int m,
    double eta,
    double angular_scale,
    double torque_radius,
    const double* __restrict__ x,
    const double* __restrict__ radius,
    const double* __restrict__ tang,
    double* __restrict__ A_col,
    int* __restrict__ err_flag
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (k >= m || j >= n) return;

    const int d = 3 * n;
    const size_t ld = static_cast<size_t>(d + m);
    const double scale = 1.0 / (8.0 * PI_VAL * eta);
    const double b_tail = radius[n - 1];
    const double a = (torque_radius > 0.0) ? torque_radius : b_tail;
    const double b = radius[j];
    if (!(b_tail > 0.0) || !(a > 0.0) || !(b > 0.0)) {
        atomicExch(err_flag, 1);
        return;
    }

    const int i = n - m + k;
    if (j == 0 && radius[i] != b_tail) {
        atomicExch(err_flag, 3);
        return;
    }

    const double rr = scale / (a * a * a);
    const double vx = tang[3 * k + 0];
    const double vy = tang[3 * k + 1];
    const double vz = tang[3 * k + 2];

    if (i == j) {
        A_col[static_cast<size_t>(3 * j + 0) + ld * static_cast<size_t>(d + k)] = 0.0;
        A_col[static_cast<size_t>(3 * j + 1) + ld * static_cast<size_t>(d + k)] = 0.0;
        A_col[static_cast<size_t>(3 * j + 2) + ld * static_cast<size_t>(d + k)] = 0.0;
        A_col[static_cast<size_t>(d + k) + ld * static_cast<size_t>(3 * j + 0)] = 0.0;
        A_col[static_cast<size_t>(d + k) + ld * static_cast<size_t>(3 * j + 1)] = 0.0;
        A_col[static_cast<size_t>(d + k) + ld * static_cast<size_t>(3 * j + 2)] = 0.0;
        A_col[static_cast<size_t>(d + k) + ld * static_cast<size_t>(d + k)] =
            angular_scale * angular_scale * rr;
        return;
    }

    const double dx = x[3 * i + 0] - x[3 * j + 0];
    const double dy = x[3 * i + 1] - x[3 * j + 1];
    const double dz = x[3 * i + 2] - x[3 * j + 2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    const double r = sqrt(r2);
    if (!(r >= COINCIDENT_TOL)) {
        atomicExch(err_flag, 2);
        return;
    }

    double coeff = 0.0;
    if (r >= a + b) {
        coeff = scale / (r * r2);
    } else if (r <= fabs(a - b)) {
        coeff = (a > b) ? rr : 0.0;
    } else {
        const double h = (a - b) + r;
        const double q = (b - a) + r;
        const double p = (a + b) - r;
        coeff = rr * h * h * (3.0 * p * q + 2.0 * b * h)
              / (16.0 * b * r * r2);
    }
    const double g0 = angular_scale * coeff * (dy * vz - dz * vy);
    const double g1 = angular_scale * coeff * (dz * vx - dx * vz);
    const double g2 = angular_scale * coeff * (dx * vy - dy * vx);

    A_col[static_cast<size_t>(3 * j + 0) + ld * static_cast<size_t>(d + k)] = g0;
    A_col[static_cast<size_t>(3 * j + 1) + ld * static_cast<size_t>(d + k)] = g1;
    A_col[static_cast<size_t>(3 * j + 2) + ld * static_cast<size_t>(d + k)] = g2;
    A_col[static_cast<size_t>(d + k) + ld * static_cast<size_t>(3 * j + 0)] = g0;
    A_col[static_cast<size_t>(d + k) + ld * static_cast<size_t>(3 * j + 1)] = g1;
    A_col[static_cast<size_t>(d + k) + ld * static_cast<size_t>(3 * j + 2)] = g2;

    if (j >= n - m && j < i) {
        const int l = j - (n - m);
        const double wx = tang[3 * l + 0];
        const double wy = tang[3 * l + 1];
        const double wz = tang[3 * l + 2];
        const double dot = vx * wx + vy * wy + vz * wz;
        const double radial = (vx * dx + vy * dy + vz * dz) * (wx * dx + wy * dy + wz * dz) / r2;
        double z = 0.0;
        if (r >= 2.0 * a) {
            z = scale * (3.0 * radial - dot) / (2.0 * r * r2);
        } else {
            const double u = r / a;
            z = rr * (
                (1.0 - u * (54.0 - 5.0 * u * u) / 64.0) * dot
                + u * (18.0 - 3.0 * u * u) * radial / 64.0
            );
        }
        const double zu = angular_scale * angular_scale * z;
        A_col[static_cast<size_t>(d + k) + ld * static_cast<size_t>(d + l)] = zu;
        A_col[static_cast<size_t>(d + l) + ld * static_cast<size_t>(d + k)] = zu;
    }
}

// ============================================================================
// Device Utility Kernels (Casts, Copies, Norms, Hager-Higham Vectors)
// ============================================================================

__global__ void k_cast_f64_to_f32(
    size_t count, const double* __restrict__ src, float* __restrict__ dst
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) dst[idx] = static_cast<float>(src[idx]);
}

__global__ void k_add_f32_into_f64(
    size_t count, const float* __restrict__ delta, double* __restrict__ x
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) x[idx] += static_cast<double>(delta[idx]);
}

__global__ void k_copy_f64(
    size_t count, const double* __restrict__ src, double* __restrict__ dst
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) dst[idx] = src[idx];
}

__global__ void k_min_diag_fp64(
    int start, int count, int ld, const double* __restrict__ A_col, double* __restrict__ out_min
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;
    const size_t idx = static_cast<size_t>(start + tid);
    const double val = A_col[idx + static_cast<size_t>(ld) * idx];
    atomicMinDouble(out_min, val);
}

__global__ void k_scale_block_fp64(
    int rows,
    int cols,
    int ld_src,
    int ld_dst,
    double alpha,
    const double* __restrict__ src,
    double* __restrict__ dst
) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= rows || c >= cols) return;
    dst[static_cast<size_t>(r) + static_cast<size_t>(ld_dst) * static_cast<size_t>(c)] =
        alpha * src[static_cast<size_t>(r) + static_cast<size_t>(ld_src) * static_cast<size_t>(c)];
}

__global__ void k_copy_submat_fp64(
    int rows,
    int cols,
    int ld_src,
    int ld_dst,
    const double* __restrict__ src,
    double* __restrict__ dst
) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= rows || c >= cols) return;
    dst[static_cast<size_t>(r) + static_cast<size_t>(ld_dst) * static_cast<size_t>(c)] =
        src[static_cast<size_t>(r) + static_cast<size_t>(ld_src) * static_cast<size_t>(c)];
}

__global__ void k_block_max_abs_fp64(
    int rows, int cols, int ld, const double* __restrict__ A_col, double* __restrict__ out_max
) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= rows || c >= cols) return;
    const double v = fabs(
        A_col[static_cast<size_t>(r) + static_cast<size_t>(ld) * static_cast<size_t>(c)]
    );
    atomicMaxDouble(out_max, v);
}

// Validate that every column of J_col[rows, cols] has strictly positive finite max-abs.
__global__ void k_validate_rhs_cols_fp64(
    int rows, int cols, int ld, const double* __restrict__ J_col, int* __restrict__ err_flag
) {
    const int col = blockIdx.x;
    if (col >= cols) return;
    const double* cptr = J_col + static_cast<size_t>(ld) * static_cast<size_t>(col);
    double local_max = 0.0;
    for (int i = threadIdx.x; i < rows; i += blockDim.x) {
        local_max = max_abs_nan_sticky(local_max, fabs(cptr[i]));
    }
    __shared__ double s_max[256];
    s_max[threadIdx.x] = local_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_max[threadIdx.x] = max_abs_nan_sticky(s_max[threadIdx.x], s_max[threadIdx.x + s]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const double col_max = s_max[0];
        if (!isfinite(col_max) || !(col_max > 0.0)) {
            atomicExch(err_flag, -2);
        }
    }
}

// Exact max_c (||R[:, c]||_2 / ||B[:, c]||_2) with scaled 2-norms, sticky NaN, and
// fail-closed +inf if ||B[:, c]||_2 == 0 or ||R[:, c]||_2 == inf.
__global__ void k_max_col_rel_res_fp64(
    int rows_r,
    int rows_b,
    int cols,
    int ld_r,
    const double* __restrict__ R_col,
    int ld_b,
    const double* __restrict__ B_col,
    double* __restrict__ out_max
) {
    const int col = blockIdx.x;
    if (col >= cols) return;
    const double* rptr = R_col + static_cast<size_t>(ld_r) * static_cast<size_t>(col);
    const double* bptr = B_col + static_cast<size_t>(ld_b) * static_cast<size_t>(col);

    double local_sr = 0.0;
    for (int i = threadIdx.x; i < rows_r; i += blockDim.x) {
        local_sr = max_abs_nan_sticky(local_sr, fabs(rptr[i]));
    }
    double local_sb = 0.0;
    for (int i = threadIdx.x; i < rows_b; i += blockDim.x) {
        local_sb = max_abs_nan_sticky(local_sb, fabs(bptr[i]));
    }

    __shared__ double s_r[256];
    __shared__ double s_b[256];
    s_r[threadIdx.x] = local_sr;
    s_b[threadIdx.x] = local_sb;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_r[threadIdx.x] = max_abs_nan_sticky(s_r[threadIdx.x], s_r[threadIdx.x + s]);
            s_b[threadIdx.x] = max_abs_nan_sticky(s_b[threadIdx.x], s_b[threadIdx.x + s]);
        }
        __syncthreads();
    }

    const double sr = s_r[0];
    const double sb = s_b[0];
    __syncthreads();

    if (isnan(sr) || isnan(sb) || isinf(sb)) {
        if (threadIdx.x == 0) {
            atomicMaxDouble(out_max, __longlong_as_double(0x7ff8000000000000LL));
        }
        return;
    }
    if (isinf(sr) || !(sb > 0.0)) {
        if (threadIdx.x == 0) {
            atomicMaxDouble(out_max, __longlong_as_double(0x7ff0000000000000LL));
        }
        return;
    }
    if (sr == 0.0) {
        return;
    }

    double local_sum_r = 0.0;
    for (int i = threadIdx.x; i < rows_r; i += blockDim.x) {
        const double v = rptr[i] / sr;
        local_sum_r += v * v;
    }
    double local_sum_b = 0.0;
    for (int i = threadIdx.x; i < rows_b; i += blockDim.x) {
        const double v = bptr[i] / sb;
        local_sum_b += v * v;
    }

    s_r[threadIdx.x] = local_sum_r;
    s_b[threadIdx.x] = local_sum_b;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_r[threadIdx.x] += s_r[threadIdx.x + s];
            s_b[threadIdx.x] += s_b[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const double ratio = (sr / sb) * sqrt(s_r[0] / s_b[0]);
        atomicMaxDouble(out_max, ratio);
    }
}

// Exact max_c (||(A - B)[:, c]||_2 / ||B[:, c]||_2) with scaled 2-norms, sticky NaN,
// and fail-closed +inf if ||B[:, c]||_2 == 0 or ||(A - B)[:, c]||_2 == inf.
__global__ void k_max_col_diff_rel_res_fp64(
    int rows,
    int cols,
    int ld_a,
    const double* __restrict__ A_col,
    int ld_b,
    const double* __restrict__ B_col,
    double* __restrict__ out_max
) {
    const int col = blockIdx.x;
    if (col >= cols) return;
    const double* aptr = A_col + static_cast<size_t>(ld_a) * static_cast<size_t>(col);
    const double* bptr = B_col + static_cast<size_t>(ld_b) * static_cast<size_t>(col);

    double local_sr = 0.0;
    double local_sb = 0.0;
    for (int i = threadIdx.x; i < rows; i += blockDim.x) {
        const double bv = bptr[i];
        const double rv = aptr[i] - bv;
        local_sr = max_abs_nan_sticky(local_sr, fabs(rv));
        local_sb = max_abs_nan_sticky(local_sb, fabs(bv));
    }

    __shared__ double s_r[256];
    __shared__ double s_b[256];
    s_r[threadIdx.x] = local_sr;
    s_b[threadIdx.x] = local_sb;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_r[threadIdx.x] = max_abs_nan_sticky(s_r[threadIdx.x], s_r[threadIdx.x + s]);
            s_b[threadIdx.x] = max_abs_nan_sticky(s_b[threadIdx.x], s_b[threadIdx.x + s]);
        }
        __syncthreads();
    }

    const double sr = s_r[0];
    const double sb = s_b[0];
    __syncthreads();

    if (isnan(sr) || isnan(sb) || isinf(sb)) {
        if (threadIdx.x == 0) {
            atomicMaxDouble(out_max, __longlong_as_double(0x7ff8000000000000LL));
        }
        return;
    }
    if (isinf(sr) || !(sb > 0.0)) {
        if (threadIdx.x == 0) {
            atomicMaxDouble(out_max, __longlong_as_double(0x7ff0000000000000LL));
        }
        return;
    }
    if (sr == 0.0) {
        return;
    }

    double local_sum_r = 0.0;
    double local_sum_b = 0.0;
    for (int i = threadIdx.x; i < rows; i += blockDim.x) {
        const double bv = bptr[i];
        const double vr = (aptr[i] - bv) / sr;
        const double vb = bv / sb;
        local_sum_r += vr * vr;
        local_sum_b += vb * vb;
    }

    s_r[threadIdx.x] = local_sum_r;
    s_b[threadIdx.x] = local_sum_b;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_r[threadIdx.x] += s_r[threadIdx.x + s];
            s_b[threadIdx.x] += s_b[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const double ratio = (sr / sb) * sqrt(s_r[0] / s_b[0]);
        atomicMaxDouble(out_max, ratio);
    }
}

__global__ void k_col_abs_sum_max_fp64(
    int dim, const double* __restrict__ M_col, double* __restrict__ out_max
) {
    const int col = blockIdx.x;
    if (col >= dim) return;
    double sum = 0.0;
    const double* cptr = M_col + static_cast<size_t>(dim) * static_cast<size_t>(col);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        sum += fabs(cptr[i]);
    }
    __shared__ double sdata[256];
    sdata[threadIdx.x] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicMaxDouble(out_max, sdata[0]);
}

__global__ void k_sign_vec_fp64(
    int dim, const double* __restrict__ v, double* __restrict__ sgn
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) sgn[i] = (v[i] >= 0.0) ? 1.0 : -1.0;
}

__global__ void k_unit_vec_fp64(int dim, int hot_idx, double* __restrict__ x) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) x[i] = (i == hot_idx) ? 1.0 : 0.0;
}

__global__ void k_const_vec_fp64(int dim, double val, double* __restrict__ x) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) x[i] = val;
}

// Higham (1988) alternating test vector with exact unit 1-norm:
// x_i = (-1)^i * (1 + i / (dim - 1)) / (1.5 * dim), dim >= 2.
__global__ void k_higham_alt_vec_fp64(int dim, double* __restrict__ x) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) {
        const double sign = ((i & 1) == 0) ? 1.0 : -1.0;
        const double inv_norm = 1.0 / (1.5 * static_cast<double>(dim));
        const double ramp = 1.0 + static_cast<double>(i) / static_cast<double>(dim - 1);
        x[i] = sign * ramp * inv_norm;
    }
}

// ============================================================================
// Persistent GPU Workspace (Monotonic Capacity, Zero Per-Call cudaMalloc)
// ============================================================================

struct RpyWorkspace {
    int device_id = 0;
    cublasHandle_t cublas = nullptr;
    cusolverDnHandle_t cusolver = nullptr;

    // Fixed scalar device buffers
    int* d_err = nullptr;
    int* d_info = nullptr;
    double* d_scalar0 = nullptr;
    double* d_scalar1 = nullptr;

    // Core fluid matrices & RHS buffers
    int cap_dim = 0;
    int cap_nrhs = 0;
    double* d_xyz = nullptr;
    double* d_rad = nullptr;
    int* d_group = nullptr;
    double* d_M = nullptr;
    double* d_M_work = nullptr;
    float* d_Mf = nullptr;
    double* d_J = nullptr;
    double* d_F = nullptr;
    double* d_Res = nullptr;
    float* d_df = nullptr;
    double* d_R = nullptr;
    int lwork_d = 0;
    int lwork_s = 0;
    double* d_work_d = nullptr;
    float* d_work_s = nullptr;

    // Persistent tangent / axial-block buffers
    int cap_tang_m = 0;
    double* d_tang = nullptr;
    size_t cap_G_elems = 0;
    double* d_G = nullptr;
    size_t cap_D_elems = 0;
    double* d_D = nullptr;

    // Persistent coupled-spin whitened-factor buffers
    size_t cap_J_tr_elems = 0;
    double* d_J_tr = nullptr;
    double* d_bare = nullptr;
    size_t cap_spin_elems = 0;
    double* d_spin_in = nullptr;
    size_t cap_chk_elems = 0;
    double* d_chk = nullptr;
    size_t cap_tmp_mat_elems = 0;
    double* d_tmp_mat = nullptr;

    // Persistent ordered-block-resolve buffers
    size_t cap_probe_elems = 0;
    double* d_Jr = nullptr;
    double* d_F0 = nullptr;
    double* d_F1 = nullptr;
    double* d_F2 = nullptr;
    double* d_app0 = nullptr;
    double* d_app1 = nullptr;
    double* d_app2 = nullptr;
    size_t cap_diff_elems = 0;
    double* d_diff = nullptr;
    size_t cap_form_elems = 0;
    double* d_form = nullptr;
    size_t cap_blk_mat_elems = 0;
    double* d_blk = nullptr;
    size_t cap_blk_rhs_elems = 0;
    double* d_rhs_b = nullptr;
    int cap_hager_dim = 0;
    double* d_x = nullptr;
    double* d_v = nullptr;
    double* d_z = nullptr;

    // Reusable pinned host staging buffer for large D2H copies
    size_t pinned_staging_doubles = 0;
    double* h_pin = nullptr;
    size_t cap_h_pin_doubles = 0;

    // Workspace telemetry counters
    unsigned long long alloc_events = 0;
    unsigned long long pinned_d2h_transfers = 0;
    unsigned long long pinned_d2h_chunks = 0;

    int copy_d2h_fast(double* dst, const double* d_src, size_t n_doubles) {
        if (n_doubles == 0) return 0;
        const size_t chunk = pinned_staging_doubles;
        if (chunk == 0 || n_doubles <= PINNED_STAGING_THRESHOLD_DOUBLES) {
            CHECK_CUDA(
                cudaMemcpy(dst, d_src, n_doubles * sizeof(double), cudaMemcpyDeviceToHost)
            );
            return 0;
        }
        if (cap_h_pin_doubles < chunk) {
            if (h_pin) {
                cudaFreeHost(h_pin);
                h_pin = nullptr;
                cap_h_pin_doubles = 0;
            }
            if (cudaMallocHost(&h_pin, chunk * sizeof(double)) == cudaSuccess) {
                cap_h_pin_doubles = chunk;
            } else {
                h_pin = nullptr;
                cap_h_pin_doubles = 0;
            }
        }
        if (!h_pin) {
            CHECK_CUDA(
                cudaMemcpy(dst, d_src, n_doubles * sizeof(double), cudaMemcpyDeviceToHost)
            );
            return 0;
        }
        ++pinned_d2h_transfers;
        for (size_t off = 0; off < n_doubles; off += chunk) {
            const size_t cnt = std::min(chunk, n_doubles - off);
            const size_t bytes = cnt * sizeof(double);
            CHECK_CUDA(cudaMemcpy(h_pin, d_src + off, bytes, cudaMemcpyDeviceToHost));
            std::memcpy(dst + off, h_pin, bytes);
            ++pinned_d2h_chunks;
        }
        return 0;
    }

    int ensure_dpotrf_work(int dim_sub) {
        int need_d = 0;
        CHECK_CUSOLVER(
            cusolverDnDpotrf_bufferSize(
                cusolver, CUBLAS_FILL_MODE_LOWER, dim_sub, d_M_work, dim_sub, &need_d
            )
        );
        if (need_d > lwork_d) {
            cudaFree(d_work_d);
            d_work_d = nullptr;
            lwork_d = 0;
            CHECK_CUDA(
                cudaMalloc(&d_work_d, static_cast<size_t>(std::max(1, need_d)) * sizeof(double))
            );
            lwork_d = need_d;
            ++alloc_events;
        }
        return 0;
    }

    int ensure_spotrf_work(int dim_sub) {
        int need_s = 0;
        CHECK_CUSOLVER(
            cusolverDnSpotrf_bufferSize(
                cusolver, CUBLAS_FILL_MODE_LOWER, dim_sub, d_Mf, dim_sub, &need_s
            )
        );
        if (need_s > lwork_s) {
            cudaFree(d_work_s);
            d_work_s = nullptr;
            lwork_s = 0;
            CHECK_CUDA(
                cudaMalloc(&d_work_s, static_cast<size_t>(std::max(1, need_s)) * sizeof(float))
            );
            lwork_s = need_s;
            ++alloc_events;
        }
        return 0;
    }

    int ensure_fluid(int dim, int nrhs) {
        if (dim <= cap_dim && nrhs <= cap_nrhs) return 0;
        const int new_dim = std::max(dim, cap_dim);
        const int new_nrhs = std::max(nrhs, cap_nrhs);
        if (new_dim > cap_dim) {
            cudaFree(d_xyz); d_xyz = nullptr;
            cudaFree(d_rad); d_rad = nullptr;
            cudaFree(d_group); d_group = nullptr;
            cudaFree(d_M); d_M = nullptr;
            cudaFree(d_M_work); d_M_work = nullptr;
            cudaFree(d_Mf); d_Mf = nullptr;
            cudaFree(d_work_d); d_work_d = nullptr;
            cudaFree(d_work_s); d_work_s = nullptr;
            cap_dim = 0;
            lwork_d = 0;
            lwork_s = 0;

            const size_t nM = static_cast<size_t>(new_dim) * static_cast<size_t>(new_dim);
            CHECK_CUDA(cudaMalloc(&d_xyz, static_cast<size_t>(new_dim) * sizeof(double)));
            CHECK_CUDA(cudaMalloc(&d_rad, static_cast<size_t>(new_dim) * sizeof(double)));
            CHECK_CUDA(cudaMalloc(&d_group, static_cast<size_t>(new_dim) * sizeof(int)));
            CHECK_CUDA(cudaMalloc(&d_M, nM * sizeof(double)));
            CHECK_CUDA(cudaMalloc(&d_M_work, nM * sizeof(double)));
            CHECK_CUDA(cudaMalloc(&d_Mf, nM * sizeof(float)));

            int need_d = 0, need_s = 0;
            CHECK_CUSOLVER(
                cusolverDnDpotrf_bufferSize(
                    cusolver, CUBLAS_FILL_MODE_LOWER, new_dim, d_M, new_dim, &need_d
                )
            );
            CHECK_CUSOLVER(
                cusolverDnSpotrf_bufferSize(
                    cusolver, CUBLAS_FILL_MODE_LOWER, new_dim, d_Mf, new_dim, &need_s
                )
            );
            CHECK_CUDA(
                cudaMalloc(&d_work_d, static_cast<size_t>(std::max(1, need_d)) * sizeof(double))
            );
            CHECK_CUDA(
                cudaMalloc(&d_work_s, static_cast<size_t>(std::max(1, need_s)) * sizeof(float))
            );
            lwork_d = need_d;
            lwork_s = need_s;
            cap_dim = new_dim;
            ++alloc_events;
        }
        cudaFree(d_J); d_J = nullptr;
        cudaFree(d_F); d_F = nullptr;
        cudaFree(d_Res); d_Res = nullptr;
        cudaFree(d_df); d_df = nullptr;
        cudaFree(d_R); d_R = nullptr;
        cap_nrhs = 0;

        const size_t nJ = static_cast<size_t>(cap_dim) * static_cast<size_t>(new_nrhs);
        CHECK_CUDA(cudaMalloc(&d_J, nJ * sizeof(double)));
        CHECK_CUDA(cudaMalloc(&d_F, nJ * sizeof(double)));
        CHECK_CUDA(cudaMalloc(&d_Res, nJ * sizeof(double)));
        CHECK_CUDA(cudaMalloc(&d_df, nJ * sizeof(float)));
        CHECK_CUDA(
            cudaMalloc(
                &d_R, static_cast<size_t>(new_nrhs) * static_cast<size_t>(new_nrhs) * sizeof(double)
            )
        );
        cap_nrhs = new_nrhs;
        ++alloc_events;
        return 0;
    }

    int ensure_tang(int m) {
        if (m <= cap_tang_m) return 0;
        cudaFree(d_tang); d_tang = nullptr;
        cap_tang_m = 0;
        CHECK_CUDA(cudaMalloc(&d_tang, static_cast<size_t>(3) * static_cast<size_t>(m) * sizeof(double)));
        cap_tang_m = m;
        ++alloc_events;
        return 0;
    }

    int ensure_axial(int n, int m) {
        const int dim_coords = 3 * n;
        if (dim_coords > cap_dim) {
            const int rc = ensure_fluid(dim_coords, std::max(1, cap_nrhs));
            if (rc != 0) return rc;
        }
        {
            const int rc = ensure_tang(m);
            if (rc != 0) return rc;
        }
        const size_t need_G = static_cast<size_t>(3 * n) * static_cast<size_t>(m);
        if (need_G > cap_G_elems) {
            cudaFree(d_G); d_G = nullptr;
            cap_G_elems = 0;
            CHECK_CUDA(cudaMalloc(&d_G, need_G * sizeof(double)));
            cap_G_elems = need_G;
            ++alloc_events;
        }
        const size_t need_D = static_cast<size_t>(m) * static_cast<size_t>(m);
        if (need_D > cap_D_elems) {
            cudaFree(d_D); d_D = nullptr;
            cap_D_elems = 0;
            CHECK_CUDA(cudaMalloc(&d_D, need_D * sizeof(double)));
            cap_D_elems = need_D;
            ++alloc_events;
        }
        return 0;
    }

    int ensure_spin(int d, int m, int n_tr, int n_tot) {
        const size_t need_J_tr = static_cast<size_t>(d) * static_cast<size_t>(n_tr);
        if (need_J_tr > cap_J_tr_elems) {
            cudaFree(d_J_tr); d_J_tr = nullptr;
            cudaFree(d_bare); d_bare = nullptr;
            cap_J_tr_elems = 0;
            CHECK_CUDA(cudaMalloc(&d_J_tr, need_J_tr * sizeof(double)));
            CHECK_CUDA(cudaMalloc(&d_bare, need_J_tr * sizeof(double)));
            cap_J_tr_elems = need_J_tr;
            ++alloc_events;
        }
        const size_t need_spin = static_cast<size_t>(m) * static_cast<size_t>(n_tot);
        if (need_spin > cap_spin_elems) {
            cudaFree(d_spin_in); d_spin_in = nullptr;
            cap_spin_elems = 0;
            CHECK_CUDA(cudaMalloc(&d_spin_in, need_spin * sizeof(double)));
            cap_spin_elems = need_spin;
            ++alloc_events;
        }
        const size_t need_chk = static_cast<size_t>(d + m) * static_cast<size_t>(n_tot);
        if (need_chk > cap_chk_elems) {
            cudaFree(d_chk); d_chk = nullptr;
            cap_chk_elems = 0;
            CHECK_CUDA(cudaMalloc(&d_chk, need_chk * sizeof(double)));
            cap_chk_elems = need_chk;
            ++alloc_events;
        }
        const size_t need_tmp = static_cast<size_t>(n_tot) * static_cast<size_t>(n_tot);
        if (need_tmp > cap_tmp_mat_elems) {
            cudaFree(d_tmp_mat); d_tmp_mat = nullptr;
            cap_tmp_mat_elems = 0;
            CHECK_CUDA(cudaMalloc(&d_tmp_mat, need_tmp * sizeof(double)));
            cap_tmp_mat_elems = need_tmp;
            ++alloc_events;
        }
        return 0;
    }

    int ensure_block_resolve(int dim, int n_probe, int n_all, int max_blk) {
        const size_t need_probe = static_cast<size_t>(dim) * static_cast<size_t>(n_probe);
        if (need_probe > cap_probe_elems) {
            cudaFree(d_Jr); d_Jr = nullptr;
            cudaFree(d_F0); d_F0 = nullptr;
            cudaFree(d_F1); d_F1 = nullptr;
            cudaFree(d_F2); d_F2 = nullptr;
            cudaFree(d_app0); d_app0 = nullptr;
            cudaFree(d_app1); d_app1 = nullptr;
            cudaFree(d_app2); d_app2 = nullptr;
            cap_probe_elems = 0;
            CHECK_CUDA(cudaMalloc(&d_Jr, need_probe * sizeof(double)));
            CHECK_CUDA(cudaMalloc(&d_F0, need_probe * sizeof(double)));
            CHECK_CUDA(cudaMalloc(&d_F1, need_probe * sizeof(double)));
            CHECK_CUDA(cudaMalloc(&d_F2, need_probe * sizeof(double)));
            CHECK_CUDA(cudaMalloc(&d_app0, need_probe * sizeof(double)));
            CHECK_CUDA(cudaMalloc(&d_app1, need_probe * sizeof(double)));
            CHECK_CUDA(cudaMalloc(&d_app2, need_probe * sizeof(double)));
            cap_probe_elems = need_probe;
            ++alloc_events;
        }
        const size_t need_diff = std::max(
            need_probe, static_cast<size_t>(dim) * static_cast<size_t>(n_all)
        );
        if (need_diff > cap_diff_elems) {
            cudaFree(d_diff); d_diff = nullptr;
            cap_diff_elems = 0;
            CHECK_CUDA(cudaMalloc(&d_diff, need_diff * sizeof(double)));
            cap_diff_elems = need_diff;
            ++alloc_events;
        }
        const size_t need_form = static_cast<size_t>(n_probe) * static_cast<size_t>(n_probe);
        if (need_form > cap_form_elems) {
            cudaFree(d_form); d_form = nullptr;
            cap_form_elems = 0;
            CHECK_CUDA(cudaMalloc(&d_form, need_form * sizeof(double)));
            cap_form_elems = need_form;
            ++alloc_events;
        }
        const size_t need_blk = static_cast<size_t>(max_blk) * static_cast<size_t>(max_blk);
        if (need_blk > cap_blk_mat_elems) {
            cudaFree(d_blk); d_blk = nullptr;
            cap_blk_mat_elems = 0;
            CHECK_CUDA(cudaMalloc(&d_blk, need_blk * sizeof(double)));
            cap_blk_mat_elems = need_blk;
            ++alloc_events;
        }
        const size_t need_rhs_b = static_cast<size_t>(max_blk) * static_cast<size_t>(n_probe);
        if (need_rhs_b > cap_blk_rhs_elems) {
            cudaFree(d_rhs_b); d_rhs_b = nullptr;
            cap_blk_rhs_elems = 0;
            CHECK_CUDA(cudaMalloc(&d_rhs_b, need_rhs_b * sizeof(double)));
            cap_blk_rhs_elems = need_rhs_b;
            ++alloc_events;
        }
        if (dim > cap_hager_dim) {
            cudaFree(d_x); d_x = nullptr;
            cudaFree(d_v); d_v = nullptr;
            cudaFree(d_z); d_z = nullptr;
            cap_hager_dim = 0;
            CHECK_CUDA(cudaMalloc(&d_x, static_cast<size_t>(dim) * sizeof(double)));
            CHECK_CUDA(cudaMalloc(&d_v, static_cast<size_t>(dim) * sizeof(double)));
            CHECK_CUDA(cudaMalloc(&d_z, static_cast<size_t>(dim) * sizeof(double)));
            cap_hager_dim = dim;
            ++alloc_events;
        }
        return 0;
    }

    ~RpyWorkspace() {
        cudaSetDevice(device_id);
        if (cublas) cublasDestroy(cublas);
        if (cusolver) cusolverDnDestroy(cusolver);
        cudaFree(d_err);
        cudaFree(d_info);
        cudaFree(d_scalar0);
        cudaFree(d_scalar1);
        cudaFree(d_xyz);
        cudaFree(d_rad);
        cudaFree(d_group);
        cudaFree(d_M);
        cudaFree(d_M_work);
        cudaFree(d_Mf);
        cudaFree(d_J);
        cudaFree(d_F);
        cudaFree(d_Res);
        cudaFree(d_df);
        cudaFree(d_R);
        cudaFree(d_work_d);
        cudaFree(d_work_s);
        cudaFree(d_tang);
        cudaFree(d_G);
        cudaFree(d_D);
        cudaFree(d_J_tr);
        cudaFree(d_bare);
        cudaFree(d_spin_in);
        cudaFree(d_chk);
        cudaFree(d_tmp_mat);
        cudaFree(d_Jr);
        cudaFree(d_F0);
        cudaFree(d_F1);
        cudaFree(d_F2);
        cudaFree(d_app0);
        cudaFree(d_app1);
        cudaFree(d_app2);
        cudaFree(d_diff);
        cudaFree(d_form);
        cudaFree(d_blk);
        cudaFree(d_rhs_b);
        cudaFree(d_x);
        cudaFree(d_v);
        cudaFree(d_z);
        if (h_pin) cudaFreeHost(h_pin);
    }
};

// ============================================================================
// Per-Column RHS Validation & Exact Per-Column Relative Residual Helpers
// ============================================================================

static int validate_rhs_cols_ctx(
    RpyWorkspace* ctx, int rows, int cols, int ld, const double* d_J_col
) {
    if (rows <= 0 || cols <= 0 || ld < rows) return -1;
    CHECK_CUDA(cudaMemset(ctx->d_err, 0, sizeof(int)));
    k_validate_rhs_cols_fp64<<<static_cast<unsigned>(cols), 256>>>(
        rows, cols, ld, d_J_col, ctx->d_err
    );
    CHECK_CUDA(cudaGetLastError());
    int h_err = 0;
    CHECK_CUDA(cudaMemcpy(&h_err, ctx->d_err, sizeof(int), cudaMemcpyDeviceToHost));
    return h_err;
}

static int compute_max_col_rel_res_ctx(
    RpyWorkspace* ctx,
    int rows_r,
    int rows_b,
    int cols,
    int ld_r,
    const double* d_R_col,
    int ld_b,
    const double* d_B_col,
    double* out_val
) {
    if (rows_r <= 0 || rows_b <= 0 || cols <= 0 || ld_r < rows_r || ld_b < rows_b) return -1;
    CHECK_CUDA(cudaMemset(ctx->d_scalar0, 0, sizeof(double)));
    k_max_col_rel_res_fp64<<<static_cast<unsigned>(cols), 256>>>(
        rows_r, rows_b, cols, ld_r, d_R_col, ld_b, d_B_col, ctx->d_scalar0
    );
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaMemcpy(out_val, ctx->d_scalar0, sizeof(double), cudaMemcpyDeviceToHost));
    return 0;
}

static int compute_max_col_diff_rel_res_ctx(
    RpyWorkspace* ctx,
    int rows,
    int cols,
    int ld_a,
    const double* d_A_col,
    int ld_b,
    const double* d_B_col,
    double* out_val
) {
    if (rows <= 0 || cols <= 0 || ld_a < rows || ld_b < rows) return -1;
    CHECK_CUDA(cudaMemset(ctx->d_scalar0, 0, sizeof(double)));
    k_max_col_diff_rel_res_fp64<<<static_cast<unsigned>(cols), 256>>>(
        rows, cols, ld_a, d_A_col, ld_b, d_B_col, ctx->d_scalar0
    );
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaMemcpy(out_val, ctx->d_scalar0, sizeof(double), cudaMemcpyDeviceToHost));
    return 0;
}

// ============================================================================
// Core Certified Dense SPD Resistance Solver (Untouched d_M Residual Gate)
// ============================================================================

static int solve_spd_dense_ctx(
    RpyWorkspace* ctx,
    int dim,
    int nrhs,
    double copies_scale,
    int use_mixed_ir,
    int max_iters,
    double ir_tol,
    double fallback_tol,
    double* h_R_col_out,
    double* h_F_col_out,
    double* out_stats
) {
    const size_t nM = static_cast<size_t>(dim) * static_cast<size_t>(dim);
    const size_t nJ = static_cast<size_t>(dim) * static_cast<size_t>(nrhs);
    if (nJ > static_cast<size_t>(INT_MAX)) return -1;

    const int rc_rhs = validate_rhs_cols_ctx(ctx, dim, nrhs, dim, ctx->d_J);
    if (rc_rhs != 0) return rc_rhs;

    const double one = 1.0, minus_one = -1.0, zero = 0.0;
    double rel_res = 1.0;
    int it_used = 0;
    int fell_back = 0;
    bool solved = false;

    if (use_mixed_ir) {
        const int rc_ws = ctx->ensure_spotrf_work(dim);
        if (rc_ws != 0) return rc_ws;
        k_cast_f64_to_f32<<<static_cast<unsigned>((nM + 255) / 256), 256>>>(
            nM, ctx->d_M, ctx->d_Mf
        );
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUSOLVER(
            cusolverDnSpotrf(
                ctx->cusolver, CUBLAS_FILL_MODE_LOWER, dim, ctx->d_Mf, dim,
                ctx->d_work_s, ctx->lwork_s, ctx->d_info
            )
        );
        int info_s = 0;
        CHECK_CUDA(cudaMemcpy(&info_s, ctx->d_info, sizeof(int), cudaMemcpyDeviceToHost));
        if (info_s == 0) {
            k_cast_f64_to_f32<<<static_cast<unsigned>((nJ + 255) / 256), 256>>>(
                nJ, ctx->d_J, ctx->d_df
            );
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUSOLVER(
                cusolverDnSpotrs(
                    ctx->cusolver, CUBLAS_FILL_MODE_LOWER, dim, nrhs, ctx->d_Mf, dim,
                    ctx->d_df, dim, ctx->d_info
                )
            );
            int info_solve = 0;
            CHECK_CUDA(cudaMemcpy(&info_solve, ctx->d_info, sizeof(int), cudaMemcpyDeviceToHost));
            if (info_solve == 0) {
                CHECK_CUDA(cudaMemset(ctx->d_F, 0, nJ * sizeof(double)));
                k_add_f32_into_f64<<<static_cast<unsigned>((nJ + 255) / 256), 256>>>(
                    nJ, ctx->d_df, ctx->d_F
                );
                CHECK_CUDA(cudaGetLastError());

                for (int it = 0; it < max_iters; ++it) {
                    k_copy_f64<<<static_cast<unsigned>((nJ + 255) / 256), 256>>>(
                        nJ, ctx->d_J, ctx->d_Res
                    );
                    CHECK_CUBLAS(
                        cublasDgemm(
                            ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            dim, nrhs, dim, &minus_one, ctx->d_M, dim, ctx->d_F, dim,
                            &one, ctx->d_Res, dim
                        )
                    );
                    const int rc_res = compute_max_col_rel_res_ctx(
                        ctx, dim, dim, nrhs, dim, ctx->d_Res, dim, ctx->d_J, &rel_res
                    );
                    if (rc_res != 0) return rc_res;
                    if (!std::isfinite(rel_res)) {
                        break;
                    }
                    if (rel_res < ir_tol) {
                        solved = true;
                        break;
                    }
                    ++it_used;
                    k_cast_f64_to_f32<<<static_cast<unsigned>((nJ + 255) / 256), 256>>>(
                        nJ, ctx->d_Res, ctx->d_df
                    );
                    CHECK_CUSOLVER(
                        cusolverDnSpotrs(
                            ctx->cusolver, CUBLAS_FILL_MODE_LOWER, dim, nrhs, ctx->d_Mf, dim,
                            ctx->d_df, dim, ctx->d_info
                        )
                    );
                    k_add_f32_into_f64<<<static_cast<unsigned>((nJ + 255) / 256), 256>>>(
                        nJ, ctx->d_df, ctx->d_F
                    );
                    CHECK_CUDA(cudaGetLastError());
                }
                if (!solved && std::isfinite(rel_res)) {
                    k_copy_f64<<<static_cast<unsigned>((nJ + 255) / 256), 256>>>(
                        nJ, ctx->d_J, ctx->d_Res
                    );
                    CHECK_CUBLAS(
                        cublasDgemm(
                            ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                            dim, nrhs, dim, &minus_one, ctx->d_M, dim, ctx->d_F, dim,
                            &one, ctx->d_Res, dim
                        )
                    );
                    const int rc_res = compute_max_col_rel_res_ctx(
                        ctx, dim, dim, nrhs, dim, ctx->d_Res, dim, ctx->d_J, &rel_res
                    );
                    if (rc_res != 0) return rc_res;
                    if (std::isfinite(rel_res) && rel_res <= fallback_tol) {
                        solved = true;
                    }
                }
            }
        }
        if (!solved) fell_back = 1;
    }

    if (!solved) {
        // Pure FP64 exact factorization (always keep d_M untouched for residual check).
        const int rc_wd = ctx->ensure_dpotrf_work(dim);
        if (rc_wd != 0) return rc_wd;
        k_copy_f64<<<static_cast<unsigned>((nM + 255) / 256), 256>>>(
            nM, ctx->d_M, ctx->d_M_work
        );
        k_copy_f64<<<static_cast<unsigned>((nJ + 255) / 256), 256>>>(
            nJ, ctx->d_J, ctx->d_F
        );
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUSOLVER(
            cusolverDnDpotrf(
                ctx->cusolver, CUBLAS_FILL_MODE_LOWER, dim, ctx->d_M_work, dim,
                ctx->d_work_d, ctx->lwork_d, ctx->d_info
            )
        );
        int info_d = 0;
        CHECK_CUDA(cudaMemcpy(&info_d, ctx->d_info, sizeof(int), cudaMemcpyDeviceToHost));
        if (info_d != 0) return 100 + info_d;

        CHECK_CUSOLVER(
            cusolverDnDpotrs(
                ctx->cusolver, CUBLAS_FILL_MODE_LOWER, dim, nrhs, ctx->d_M_work, dim,
                ctx->d_F, dim, ctx->d_info
            )
        );
        CHECK_CUDA(cudaMemcpy(&info_d, ctx->d_info, sizeof(int), cudaMemcpyDeviceToHost));
        if (info_d != 0) return 200 + info_d;

        k_copy_f64<<<static_cast<unsigned>((nJ + 255) / 256), 256>>>(
            nJ, ctx->d_J, ctx->d_Res
        );
        CHECK_CUBLAS(
            cublasDgemm(
                ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                dim, nrhs, dim, &minus_one, ctx->d_M, dim, ctx->d_F, dim,
                &one, ctx->d_Res, dim
            )
        );
        const int rc_res = compute_max_col_rel_res_ctx(
            ctx, dim, dim, nrhs, dim, ctx->d_Res, dim, ctx->d_J, &rel_res
        );
        if (rc_res != 0) return rc_res;
    }

    CHECK_CUBLAS(
        cublasDgemm(
            ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            nrhs, nrhs, dim, &copies_scale, ctx->d_J, dim, ctx->d_F, dim, &zero, ctx->d_R, nrhs
        )
    );
    CHECK_CUDA(
        cudaMemcpy(
            h_R_col_out, ctx->d_R,
            static_cast<size_t>(nrhs) * static_cast<size_t>(nrhs) * sizeof(double),
            cudaMemcpyDeviceToHost
        )
    );
    if (h_F_col_out) {
        const int rc_copy = ctx->copy_d2h_fast(h_F_col_out, ctx->d_F, nJ);
        if (rc_copy != 0) return rc_copy;
    }
    if (out_stats) {
        out_stats[0] = rel_res;
        out_stats[1] = static_cast<double>(it_used);
        out_stats[2] = static_cast<double>(fell_back);
    }
    return 0;
}

}  // namespace

extern "C" {

void* cells_rpy_create(int device_id, int pinned_staging_mb) {
    if (device_id < 0 || pinned_staging_mb < 0) return nullptr;
    if (cudaSetDevice(device_id) != cudaSuccess) return nullptr;

    auto* ctx = new RpyWorkspace();
    ctx->device_id = device_id;
    ctx->pinned_staging_doubles =
        (static_cast<size_t>(pinned_staging_mb) * 1024ULL * 1024ULL) / sizeof(double);

    if (cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS) {
        delete ctx;
        return nullptr;
    }
    if (cublasSetMathMode(ctx->cublas, CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_SUCCESS) {
        delete ctx;
        return nullptr;
    }
    if (cusolverDnCreate(&ctx->cusolver) != CUSOLVER_STATUS_SUCCESS) {
        delete ctx;
        return nullptr;
    }
    if (cudaMalloc(&ctx->d_err, sizeof(int)) != cudaSuccess
        || cudaMalloc(&ctx->d_info, sizeof(int)) != cudaSuccess
        || cudaMalloc(&ctx->d_scalar0, sizeof(double)) != cudaSuccess
        || cudaMalloc(&ctx->d_scalar1, sizeof(double)) != cudaSuccess) {
        delete ctx;
        return nullptr;
    }
    return static_cast<void*>(ctx);
}

void cells_rpy_destroy(void* handle) {
    delete static_cast<RpyWorkspace*>(handle);
}

int cells_rpy_get_workspace_stats(void* handle, unsigned long long* out_stats) {
    if (!handle || !out_stats) return -1;
    const auto* ctx = static_cast<const RpyWorkspace*>(handle);
    out_stats[0] = ctx->alloc_events;
    out_stats[1] = ctx->pinned_d2h_transfers;
    out_stats[2] = ctx->pinned_d2h_chunks;
    out_stats[3] = static_cast<unsigned long long>(ctx->cap_dim);
    return 0;
}

int cells_rpy_mobility(
    void* handle,
    int n,
    double eta,
    const double* h_xyz,
    const double* h_rad,
    const int* h_group,
    int coupling,
    int copies,
    double* h_M_col_out
) {
    if (!handle || !h_xyz || !h_rad || !h_group || !h_M_col_out || n <= 0 || !(eta > 0.0)) {
        return -1;
    }
    if (coupling < 0 || coupling > 2 || copies < 1) return -3;

    auto* ctx = static_cast<RpyWorkspace*>(handle);
    CHECK_CUDA(cudaSetDevice(ctx->device_id));
    const int dim = 3 * n;
    const int rc_ens = ctx->ensure_fluid(dim, 1);
    if (rc_ens != 0) return rc_ens;

    CHECK_CUDA(cudaMemset(ctx->d_err, 0, sizeof(int)));
    CHECK_CUDA(
        cudaMemcpy(ctx->d_xyz, h_xyz, static_cast<size_t>(dim) * sizeof(double), cudaMemcpyHostToDevice)
    );
    CHECK_CUDA(
        cudaMemcpy(ctx->d_rad, h_rad, static_cast<size_t>(n) * sizeof(double), cudaMemcpyHostToDevice)
    );
    CHECK_CUDA(
        cudaMemcpy(ctx->d_group, h_group, static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice)
    );

    dim3 block(16, 16);
    dim3 grid((n + 15) / 16, (n + 15) / 16);
    k_rpy_dense_fp64<<<grid, block>>>(
        n, eta, ctx->d_xyz, ctx->d_rad, ctx->d_group, coupling, copies, ctx->d_M, ctx->d_err
    );
    CHECK_CUDA(cudaGetLastError());

    int h_err = 0;
    CHECK_CUDA(cudaMemcpy(&h_err, ctx->d_err, sizeof(int), cudaMemcpyDeviceToHost));
    if (h_err != 0) return h_err;

    return ctx->copy_d2h_fast(h_M_col_out, ctx->d_M, static_cast<size_t>(dim) * static_cast<size_t>(dim));
}

int cells_rpy_resistance(
    void* handle,
    int n,
    int nrhs,
    double eta,
    const double* h_xyz,
    const double* h_rad,
    const int* h_group,
    int coupling,
    int copies,
    const double* h_J_col,
    int use_mixed_ir,
    int max_iters,
    double ir_tol,
    double fallback_tol,
    double* h_R_col_out,
    double* h_F_col_out,
    double* out_stats
) {
    if (!handle || !h_xyz || !h_rad || !h_group || !h_J_col || !h_R_col_out
        || n <= 0 || nrhs <= 0 || !(eta > 0.0) || max_iters < 0) {
        return -1;
    }
    if (coupling < 0 || coupling > 2 || copies < 1) return -3;

    auto* ctx = static_cast<RpyWorkspace*>(handle);
    CHECK_CUDA(cudaSetDevice(ctx->device_id));
    const int dim = 3 * n;
    const int rc_ens = ctx->ensure_fluid(dim, nrhs);
    if (rc_ens != 0) return rc_ens;
    const size_t nJ = static_cast<size_t>(dim) * static_cast<size_t>(nrhs);

    CHECK_CUDA(cudaMemset(ctx->d_err, 0, sizeof(int)));
    CHECK_CUDA(
        cudaMemcpy(ctx->d_xyz, h_xyz, static_cast<size_t>(dim) * sizeof(double), cudaMemcpyHostToDevice)
    );
    CHECK_CUDA(
        cudaMemcpy(ctx->d_rad, h_rad, static_cast<size_t>(n) * sizeof(double), cudaMemcpyHostToDevice)
    );
    CHECK_CUDA(
        cudaMemcpy(ctx->d_group, h_group, static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice)
    );
    CHECK_CUDA(cudaMemcpy(ctx->d_J, h_J_col, nJ * sizeof(double), cudaMemcpyHostToDevice));

    dim3 block(16, 16);
    dim3 grid((n + 15) / 16, (n + 15) / 16);
    k_rpy_dense_fp64<<<grid, block>>>(
        n, eta, ctx->d_xyz, ctx->d_rad, ctx->d_group, coupling, copies, ctx->d_M, ctx->d_err
    );
    CHECK_CUDA(cudaGetLastError());

    int h_err = 0;
    CHECK_CUDA(cudaMemcpy(&h_err, ctx->d_err, sizeof(int), cudaMemcpyDeviceToHost));
    if (h_err != 0) return h_err;

    return solve_spd_dense_ctx(
        ctx, dim, nrhs, static_cast<double>(copies),
        use_mixed_ir, max_iters, ir_tol, fallback_tol,
        h_R_col_out, h_F_col_out, out_stats
    );
}

int cells_rpy_axial_blocks(
    void* handle,
    int n,
    int m,
    double eta,
    double torque_radius,
    const double* h_xyz,
    const double* h_rad,
    const double* h_tang,
    double* h_G_col_out,
    double* h_D_col_out
) {
    if (!handle || !h_xyz || !h_rad || !h_tang || !h_G_col_out || !h_D_col_out
        || n <= 0 || m <= 0 || m > n || !(eta > 0.0)) {
        return -1;
    }

    auto* ctx = static_cast<RpyWorkspace*>(handle);
    CHECK_CUDA(cudaSetDevice(ctx->device_id));
    const int rc_ens = ctx->ensure_axial(n, m);
    if (rc_ens != 0) return rc_ens;

    CHECK_CUDA(cudaMemset(ctx->d_err, 0, sizeof(int)));
    CHECK_CUDA(
        cudaMemcpy(
            ctx->d_xyz, h_xyz, static_cast<size_t>(3 * n) * sizeof(double), cudaMemcpyHostToDevice
        )
    );
    CHECK_CUDA(
        cudaMemcpy(ctx->d_rad, h_rad, static_cast<size_t>(n) * sizeof(double), cudaMemcpyHostToDevice)
    );
    CHECK_CUDA(
        cudaMemcpy(
            ctx->d_tang, h_tang, static_cast<size_t>(3 * m) * sizeof(double), cudaMemcpyHostToDevice
        )
    );

    dim3 block(16, 16);
    const int n_lead = n - m;
    if (n_lead > 1) {
        k_check_leading_coincident_fp64<<<dim3((n_lead + 15) / 16, (n_lead + 15) / 16), block>>>(
            n_lead, ctx->d_xyz, ctx->d_err
        );
    }
    dim3 grid((m + 15) / 16, (n + 15) / 16);
    k_axial_rpy_fp64<<<grid, block>>>(
        n, m, eta, torque_radius, ctx->d_xyz, ctx->d_rad, ctx->d_tang,
        ctx->d_G, ctx->d_D, ctx->d_err
    );
    CHECK_CUDA(cudaGetLastError());

    int h_err = 0;
    CHECK_CUDA(cudaMemcpy(&h_err, ctx->d_err, sizeof(int), cudaMemcpyDeviceToHost));
    if (h_err != 0) return h_err;

    const int rc_g = ctx->copy_d2h_fast(
        h_G_col_out, ctx->d_G, static_cast<size_t>(3 * n) * static_cast<size_t>(m)
    );
    if (rc_g != 0) return rc_g;
    return ctx->copy_d2h_fast(
        h_D_col_out, ctx->d_D, static_cast<size_t>(m) * static_cast<size_t>(m)
    );
}

int cells_rpy_joint_mobility(
    void* handle,
    int n,
    int m,
    double eta,
    double angular_scale,
    double torque_radius,
    const double* h_xyz,
    const double* h_rad,
    const double* h_tang,
    double* h_M_aug_col_out
) {
    if (!handle || !h_xyz || !h_rad || !h_tang || !h_M_aug_col_out
        || n <= 0 || m <= 0 || m > n || !(eta > 0.0) || !(angular_scale > 0.0)) {
        return -1;
    }

    auto* ctx = static_cast<RpyWorkspace*>(handle);
    CHECK_CUDA(cudaSetDevice(ctx->device_id));
    const int d = 3 * n;
    const int tot = d + m;
    const int rc_ens = ctx->ensure_fluid(tot, 1);
    if (rc_ens != 0) return rc_ens;
    const int rc_t = ctx->ensure_tang(m);
    if (rc_t != 0) return rc_t;

    CHECK_CUDA(cudaMemset(ctx->d_err, 0, sizeof(int)));
    CHECK_CUDA(
        cudaMemcpy(ctx->d_xyz, h_xyz, static_cast<size_t>(d) * sizeof(double), cudaMemcpyHostToDevice)
    );
    CHECK_CUDA(
        cudaMemcpy(ctx->d_rad, h_rad, static_cast<size_t>(n) * sizeof(double), cudaMemcpyHostToDevice)
    );
    CHECK_CUDA(
        cudaMemcpy(
            ctx->d_tang, h_tang, static_cast<size_t>(3 * m) * sizeof(double), cudaMemcpyHostToDevice
        )
    );

    dim3 b16(16, 16);
    k_rpy_dense_ld_fp64<<<dim3((n + 15) / 16, (n + 15) / 16), b16>>>(
        n, tot, eta, ctx->d_xyz, ctx->d_rad, ctx->d_M, ctx->d_err
    );
    k_axial_rpy_into_aug_fp64<<<dim3((m + 15) / 16, (n + 15) / 16), b16>>>(
        n, m, eta, angular_scale, torque_radius, ctx->d_xyz, ctx->d_rad, ctx->d_tang,
        ctx->d_M, ctx->d_err
    );
    CHECK_CUDA(cudaGetLastError());

    int h_err = 0;
    CHECK_CUDA(cudaMemcpy(&h_err, ctx->d_err, sizeof(int), cudaMemcpyDeviceToHost));
    if (h_err != 0) return h_err;

    return ctx->copy_d2h_fast(
        h_M_aug_col_out, ctx->d_M, static_cast<size_t>(tot) * static_cast<size_t>(tot)
    );
}

int cells_rpy_joint_resistance(
    void* handle,
    int n,
    int m,
    int nrhs,
    double eta,
    double angular_scale,
    double torque_radius,
    const double* h_xyz,
    const double* h_rad,
    const double* h_tang,
    const double* h_J_aug_col,
    int use_mixed_ir,
    int max_iters,
    double ir_tol,
    double fallback_tol,
    double* h_R_col_out,
    double* h_F_col_out,
    double* out_stats
) {
    if (!handle || !h_xyz || !h_rad || !h_tang || !h_J_aug_col || !h_R_col_out
        || n <= 0 || m <= 0 || m > n || nrhs <= 0 || !(eta > 0.0) || !(angular_scale > 0.0)
        || max_iters < 0) {
        return -1;
    }

    auto* ctx = static_cast<RpyWorkspace*>(handle);
    CHECK_CUDA(cudaSetDevice(ctx->device_id));
    const int d = 3 * n;
    const int tot = d + m;
    const int rc_ens = ctx->ensure_fluid(tot, nrhs);
    if (rc_ens != 0) return rc_ens;
    const int rc_t = ctx->ensure_tang(m);
    if (rc_t != 0) return rc_t;

    CHECK_CUDA(cudaMemset(ctx->d_err, 0, sizeof(int)));
    CHECK_CUDA(
        cudaMemcpy(ctx->d_xyz, h_xyz, static_cast<size_t>(d) * sizeof(double), cudaMemcpyHostToDevice)
    );
    CHECK_CUDA(
        cudaMemcpy(ctx->d_rad, h_rad, static_cast<size_t>(n) * sizeof(double), cudaMemcpyHostToDevice)
    );
    CHECK_CUDA(
        cudaMemcpy(
            ctx->d_tang, h_tang, static_cast<size_t>(3 * m) * sizeof(double), cudaMemcpyHostToDevice
        )
    );
    CHECK_CUDA(
        cudaMemcpy(
            ctx->d_J, h_J_aug_col,
            static_cast<size_t>(tot) * static_cast<size_t>(nrhs) * sizeof(double),
            cudaMemcpyHostToDevice
        )
    );

    dim3 b16(16, 16);
    k_rpy_dense_ld_fp64<<<dim3((n + 15) / 16, (n + 15) / 16), b16>>>(
        n, tot, eta, ctx->d_xyz, ctx->d_rad, ctx->d_M, ctx->d_err
    );
    k_axial_rpy_into_aug_fp64<<<dim3((m + 15) / 16, (n + 15) / 16), b16>>>(
        n, m, eta, angular_scale, torque_radius, ctx->d_xyz, ctx->d_rad, ctx->d_tang,
        ctx->d_M, ctx->d_err
    );
    CHECK_CUDA(cudaGetLastError());

    int h_err = 0;
    CHECK_CUDA(cudaMemcpy(&h_err, ctx->d_err, sizeof(int), cudaMemcpyDeviceToHost));
    if (h_err != 0) return h_err;

    return solve_spd_dense_ctx(
        ctx, tot, nrhs, 1.0,
        use_mixed_ir, max_iters, ir_tol, fallback_tol,
        h_R_col_out, h_F_col_out, out_stats
    );
}

// Pure-FP64 augmented Cholesky whitened factor solve.
// out_stats[8]: [err_lt, err_full, err_bare, err_top, err_bot, zero_pad_err, min_diag_L, min_diag_LS]
int cells_rpy_coupled_spin_factors(
    void* handle,
    int n,
    int m,
    int n_tr,
    int n_tot,
    double eta,
    double angular_scale,
    double torque_radius,
    const double* h_xyz,
    const double* h_rad,
    const double* h_tang,
    const double* h_J_tr_col,
    const double* h_spin_col,
    double* h_Y_col_out,
    double* h_Z_col_out,
    double* h_bare_col_out,
    double* h_forces_col_out,
    double* h_torque_col_out,
    double* h_R_col_out,
    double* h_R_bare_col_out,
    double* h_R_extra_col_out,
    double* out_stats
) {
    if (!handle || !h_xyz || !h_rad || !h_tang || !h_J_tr_col || !h_spin_col
        || n <= 0 || m <= 0 || m > n || n_tr <= 0 || n_tot < n_tr
        || !(eta > 0.0) || !(angular_scale > 0.0)) {
        return -1;
    }

    auto* ctx = static_cast<RpyWorkspace*>(handle);
    CHECK_CUDA(cudaSetDevice(ctx->device_id));
    const int d = 3 * n;
    const int tot = d + m;
    const size_t nA = static_cast<size_t>(tot) * static_cast<size_t>(tot);
    const size_t nRhs = static_cast<size_t>(tot) * static_cast<size_t>(n_tot);
    const size_t nJtr = static_cast<size_t>(d) * static_cast<size_t>(n_tr);
    if (nRhs > static_cast<size_t>(INT_MAX)) return -1;

    int rc = ctx->ensure_fluid(tot, n_tot);
    if (rc != 0) return rc;
    rc = ctx->ensure_tang(m);
    if (rc != 0) return rc;
    rc = ctx->ensure_spin(d, m, n_tr, n_tot);
    if (rc != 0) return rc;

    CHECK_CUDA(cudaMemset(ctx->d_err, 0, sizeof(int)));
    CHECK_CUDA(
        cudaMemcpy(ctx->d_xyz, h_xyz, static_cast<size_t>(d) * sizeof(double), cudaMemcpyHostToDevice)
    );
    CHECK_CUDA(
        cudaMemcpy(ctx->d_rad, h_rad, static_cast<size_t>(n) * sizeof(double), cudaMemcpyHostToDevice)
    );
    CHECK_CUDA(
        cudaMemcpy(
            ctx->d_tang, h_tang, static_cast<size_t>(3 * m) * sizeof(double), cudaMemcpyHostToDevice
        )
    );
    CHECK_CUDA(cudaMemcpy(ctx->d_J_tr, h_J_tr_col, nJtr * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA(
        cudaMemcpy(
            ctx->d_spin_in, h_spin_col,
            static_cast<size_t>(m) * static_cast<size_t>(n_tot) * sizeof(double),
            cudaMemcpyHostToDevice
        )
    );

    dim3 b16(16, 16);
    k_rpy_dense_ld_fp64<<<dim3((n + 15) / 16, (n + 15) / 16), b16>>>(
        n, tot, eta, ctx->d_xyz, ctx->d_rad, ctx->d_M, ctx->d_err
    );
    k_axial_rpy_into_aug_fp64<<<dim3((m + 15) / 16, (n + 15) / 16), b16>>>(
        n, m, eta, angular_scale, torque_radius, ctx->d_xyz, ctx->d_rad, ctx->d_tang,
        ctx->d_M, ctx->d_err
    );
    CHECK_CUDA(cudaGetLastError());

    int h_err = 0;
    CHECK_CUDA(cudaMemcpy(&h_err, ctx->d_err, sizeof(int), cudaMemcpyDeviceToHost));
    if (h_err != 0) return h_err;

    // Build full RHS in ctx->d_J: [0:d, 0:n_tr]=J_tr, [0:d, n_tr:n_tot]=0, [d:tot, :]=s*spin
    CHECK_CUDA(cudaMemset(ctx->d_J, 0, nRhs * sizeof(double)));
    k_copy_submat_fp64<<<dim3((d + 15) / 16, (n_tr + 15) / 16), b16>>>(
        d, n_tr, d, tot, ctx->d_J_tr, ctx->d_J
    );
    k_scale_block_fp64<<<dim3((m + 15) / 16, (n_tot + 15) / 16), b16>>>(
        m, n_tot, m, tot, angular_scale, ctx->d_spin_in, ctx->d_J + d
    );
    CHECK_CUDA(cudaGetLastError());

    rc = validate_rhs_cols_ctx(ctx, d, n_tr, d, ctx->d_J_tr);
    if (rc != 0) return rc;
    rc = validate_rhs_cols_ctx(ctx, tot, n_tot, tot, ctx->d_J);
    if (rc != 0) return rc;

    // Exact FP64 Cholesky L of untouched d_M into d_M_work
    rc = ctx->ensure_dpotrf_work(tot);
    if (rc != 0) return rc;
    k_copy_f64<<<static_cast<unsigned>((nA + 255) / 256), 256>>>(nA, ctx->d_M, ctx->d_M_work);
    CHECK_CUSOLVER(
        cusolverDnDpotrf(
            ctx->cusolver, CUBLAS_FILL_MODE_LOWER, tot, ctx->d_M_work, tot,
            ctx->d_work_d, ctx->lwork_d, ctx->d_info
        )
    );
    int info = 0;
    CHECK_CUDA(cudaMemcpy(&info, ctx->d_info, sizeof(int), cudaMemcpyDeviceToHost));
    if (info != 0) return 100 + info;

    const double init_inf = 1.0e300;
    CHECK_CUDA(cudaMemcpy(ctx->d_scalar0, &init_inf, sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(ctx->d_scalar1, &init_inf, sizeof(double), cudaMemcpyHostToDevice));
    k_min_diag_fp64<<<(d + 255) / 256, 256>>>(0, d, tot, ctx->d_M_work, ctx->d_scalar0);
    k_min_diag_fp64<<<(m + 255) / 256, 256>>>(d, m, tot, ctx->d_M_work, ctx->d_scalar1);
    double min_diag_L = 0.0, min_diag_LS_scaled = 0.0;
    CHECK_CUDA(cudaMemcpy(&min_diag_L, ctx->d_scalar0, sizeof(double), cudaMemcpyDeviceToHost));
    CHECK_CUDA(
        cudaMemcpy(&min_diag_LS_scaled, ctx->d_scalar1, sizeof(double), cudaMemcpyDeviceToHost)
    );
    const double min_diag_LS = min_diag_LS_scaled / angular_scale;

    const double one = 1.0, minus_one = -1.0, zero = 0.0;

    // Forward solve: fields = L^{-1} RHS (stored in ctx->d_Res)
    k_copy_f64<<<static_cast<unsigned>((nRhs + 255) / 256), 256>>>(nRhs, ctx->d_J, ctx->d_Res);
    CHECK_CUBLAS(
        cublasDtrsm(
            ctx->cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
            CUBLAS_DIAG_NON_UNIT, tot, n_tot, &one, ctx->d_M_work, tot, ctx->d_Res, tot
        )
    );

    double zero_pad_err = 0.0;
    if (n_tot > n_tr) {
        CHECK_CUDA(cudaMemset(ctx->d_scalar0, 0, sizeof(double)));
        k_block_max_abs_fp64<<<dim3((d + 15) / 16, (n_tot - n_tr + 15) / 16), b16>>>(
            d, n_tot - n_tr, tot,
            ctx->d_Res + static_cast<size_t>(tot) * static_cast<size_t>(n_tr),
            ctx->d_scalar0
        );
        CHECK_CUDA(cudaMemcpy(&zero_pad_err, ctx->d_scalar0, sizeof(double), cudaMemcpyDeviceToHost));
    }

    // Backward solve: applied = L^{-T} fields (stored in ctx->d_F)
    k_copy_f64<<<static_cast<unsigned>((nRhs + 255) / 256), 256>>>(nRhs, ctx->d_Res, ctx->d_F);
    CHECK_CUBLAS(
        cublasDtrsm(
            ctx->cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T,
            CUBLAS_DIAG_NON_UNIT, tot, n_tot, &one, ctx->d_M_work, tot, ctx->d_F, tot
        )
    );

    // Bare translational forces: bare = L[0:d, 0:d]^{-T} Y
    k_copy_submat_fp64<<<dim3((d + 15) / 16, (n_tr + 15) / 16), b16>>>(
        d, n_tr, tot, d, ctx->d_Res, ctx->d_bare
    );
    CHECK_CUBLAS(
        cublasDtrsm(
            ctx->cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T,
            CUBLAS_DIAG_NON_UNIT, d, n_tr, &one, ctx->d_M_work, tot, ctx->d_bare, d
        )
    );

    // Copy whitened factors & generalized tractions to host
    if (h_Y_col_out) {
        CHECK_CUDA(
            cudaMemcpy2D(
                h_Y_col_out, static_cast<size_t>(d) * sizeof(double),
                ctx->d_Res, static_cast<size_t>(tot) * sizeof(double),
                static_cast<size_t>(d) * sizeof(double), static_cast<size_t>(n_tr),
                cudaMemcpyDeviceToHost
            )
        );
    }
    if (h_Z_col_out) {
        CHECK_CUDA(
            cudaMemcpy2D(
                h_Z_col_out, static_cast<size_t>(m) * sizeof(double),
                ctx->d_Res + d, static_cast<size_t>(tot) * sizeof(double),
                static_cast<size_t>(m) * sizeof(double), static_cast<size_t>(n_tot),
                cudaMemcpyDeviceToHost
            )
        );
    }
    if (h_bare_col_out) {
        CHECK_CUDA(
            cudaMemcpy(h_bare_col_out, ctx->d_bare, nJtr * sizeof(double), cudaMemcpyDeviceToHost)
        );
    }
    if (h_forces_col_out) {
        CHECK_CUDA(
            cudaMemcpy2D(
                h_forces_col_out, static_cast<size_t>(d) * sizeof(double),
                ctx->d_F, static_cast<size_t>(tot) * sizeof(double),
                static_cast<size_t>(d) * sizeof(double), static_cast<size_t>(n_tot),
                cudaMemcpyDeviceToHost
            )
        );
    }
    if (h_torque_col_out) {
        k_scale_block_fp64<<<dim3((m + 15) / 16, (n_tot + 15) / 16), b16>>>(
            m, n_tot, tot, m, angular_scale, ctx->d_F + d, ctx->d_spin_in
        );
        CHECK_CUDA(
            cudaMemcpy(
                h_torque_col_out, ctx->d_spin_in,
                static_cast<size_t>(m) * static_cast<size_t>(n_tot) * sizeof(double),
                cudaMemcpyDeviceToHost
            )
        );
    }

    // Resistance blocks: R = fields^T fields, R_bare = Y^T Y, R_extra = Z^T Z
    CHECK_CUBLAS(
        cublasDgemm(
            ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            n_tot, n_tot, tot, &one, ctx->d_Res, tot, ctx->d_Res, tot, &zero, ctx->d_R, n_tot
        )
    );
    if (h_R_col_out) {
        CHECK_CUDA(
            cudaMemcpy(
                h_R_col_out, ctx->d_R,
                static_cast<size_t>(n_tot) * static_cast<size_t>(n_tot) * sizeof(double),
                cudaMemcpyDeviceToHost
            )
        );
    }
    if (h_R_bare_col_out) {
        CHECK_CUBLAS(
            cublasDgemm(
                ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                n_tr, n_tr, d, &one, ctx->d_Res, tot, ctx->d_Res, tot, &zero, ctx->d_tmp_mat, n_tr
            )
        );
        CHECK_CUDA(
            cudaMemcpy(
                h_R_bare_col_out, ctx->d_tmp_mat,
                static_cast<size_t>(n_tr) * static_cast<size_t>(n_tr) * sizeof(double),
                cudaMemcpyDeviceToHost
            )
        );
    }
    if (h_R_extra_col_out) {
        CHECK_CUBLAS(
            cublasDgemm(
                ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                n_tot, n_tot, m, &one, ctx->d_Res + d, tot, ctx->d_Res + d, tot,
                &zero, ctx->d_tmp_mat, n_tot
            )
        );
        CHECK_CUDA(
            cudaMemcpy(
                h_R_extra_col_out, ctx->d_tmp_mat,
                static_cast<size_t>(n_tot) * static_cast<size_t>(n_tot) * sizeof(double),
                cudaMemcpyDeviceToHost
            )
        );
    }

    // Exact untouched-M per-column relative residual diagnostics
    // err_lt = max_c ||(L^T @ applied - fields)[:, c]||_2 / ||fields[:, c]||_2
    CHECK_CUBLAS(
        cublasDtrmm(
            ctx->cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T,
            CUBLAS_DIAG_NON_UNIT, tot, n_tot, &one, ctx->d_M_work, tot, ctx->d_F, tot,
            ctx->d_chk, tot
        )
    );
    CHECK_CUBLAS(
        cublasDaxpy(ctx->cublas, static_cast<int>(nRhs), &minus_one, ctx->d_Res, 1, ctx->d_chk, 1)
    );
    double err_lt = 0.0;
    rc = compute_max_col_rel_res_ctx(
        ctx, tot, tot, n_tot, tot, ctx->d_chk, tot, ctx->d_Res, &err_lt
    );
    if (rc != 0) return rc;

    // err_full, err_top, err_bot per column against untouched ctx->d_M and ||rhs[:, c]||_2
    k_copy_f64<<<static_cast<unsigned>((nRhs + 255) / 256), 256>>>(nRhs, ctx->d_J, ctx->d_chk);
    CHECK_CUBLAS(
        cublasDgemm(
            ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            tot, n_tot, tot, &one, ctx->d_M, tot, ctx->d_F, tot, &minus_one, ctx->d_chk, tot
        )
    );
    double err_full = 0.0, err_top = 0.0, err_bot = 0.0;
    rc = compute_max_col_rel_res_ctx(
        ctx, tot, tot, n_tot, tot, ctx->d_chk, tot, ctx->d_J, &err_full
    );
    if (rc != 0) return rc;
    rc = compute_max_col_rel_res_ctx(
        ctx, d, tot, n_tot, tot, ctx->d_chk, tot, ctx->d_J, &err_top
    );
    if (rc != 0) return rc;
    rc = compute_max_col_rel_res_ctx(
        ctx, m, tot, n_tot, tot, ctx->d_chk + d, tot, ctx->d_J, &err_bot
    );
    if (rc != 0) return rc;

    // err_bare = max_c ||(M[0:d, 0:d] @ bare - J_tr)[:, c]||_2 / ||J_tr[:, c]||_2
    k_copy_f64<<<static_cast<unsigned>((nJtr + 255) / 256), 256>>>(nJtr, ctx->d_J_tr, ctx->d_chk);
    CHECK_CUBLAS(
        cublasDgemm(
            ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            d, n_tr, d, &one, ctx->d_M, tot, ctx->d_bare, d, &minus_one, ctx->d_chk, d
        )
    );
    double err_bare = 0.0;
    rc = compute_max_col_rel_res_ctx(
        ctx, d, d, n_tr, d, ctx->d_chk, d, ctx->d_J_tr, &err_bare
    );
    if (rc != 0) return rc;

    if (out_stats) {
        out_stats[0] = err_lt;
        out_stats[1] = err_full;
        out_stats[2] = err_bare;
        out_stats[3] = err_top;
        out_stats[4] = err_bot;
        out_stats[5] = zero_pad_err;
        out_stats[6] = min_diag_L;
        out_stats[7] = min_diag_LS;
    }
    return 0;
}

// Ordered block mobility decomposition (block-diagonal -> leading subset -> full)
// with exact bilinear contrast forms and GPU Hager-Higham 1-norm rcond estimator.
// out_stats[6]: [res_all, res_block, res_lead, res_full, rcond, norm1_M]
int cells_rpy_ordered_block_resolve(
    void* handle,
    int n,
    double eta,
    const double* h_xyz,
    const double* h_rad,
    const int* h_group,
    int n_blocks,
    const int* h_block_cuts,
    int n_probe,
    int n_all,
    const double* h_J_probe_col,
    const double* h_J_all_col,
    double* h_F_block_col_out,
    double* h_F_lead_col_out,
    double* h_F_full_col_out,
    double* h_F_all_col_out,
    double* h_form01_col_out,
    double* h_form12_col_out,
    double* out_stats
) {
    if (!handle || !h_xyz || !h_rad || !h_group || !h_block_cuts || !h_J_probe_col || !h_J_all_col
        || !h_F_block_col_out || !h_F_lead_col_out || !h_F_full_col_out || !h_F_all_col_out
        || !h_form01_col_out || !h_form12_col_out
        || n <= 0 || n_blocks < 2 || n_probe <= 0 || n_all <= 0 || !(eta > 0.0)) {
        return -1;
    }

    const int dim = 3 * n;
    if (h_block_cuts[0] != 0 || h_block_cuts[n_blocks] != dim) return -4;
    int max_blk = 0;
    for (int b = 0; b < n_blocks; ++b) {
        const int bl = h_block_cuts[b + 1] - h_block_cuts[b];
        if (bl <= 0) return -4;
        max_blk = std::max(max_blk, bl);
    }
    const int lead_dim = h_block_cuts[n_blocks - 1];
    const int tail_dim = dim - lead_dim;
    if (lead_dim <= 0 || tail_dim <= 0) return -4;

    const size_t nM = static_cast<size_t>(dim) * static_cast<size_t>(dim);
    const size_t nJp = static_cast<size_t>(dim) * static_cast<size_t>(n_probe);
    const size_t nJa = static_cast<size_t>(dim) * static_cast<size_t>(n_all);
    if (nJp > static_cast<size_t>(INT_MAX) || nJa > static_cast<size_t>(INT_MAX)) return -1;

    auto* ctx = static_cast<RpyWorkspace*>(handle);
    CHECK_CUDA(cudaSetDevice(ctx->device_id));
    int rc = ctx->ensure_fluid(dim, std::max(n_probe, n_all));
    if (rc != 0) return rc;
    rc = ctx->ensure_block_resolve(dim, n_probe, n_all, max_blk);
    if (rc != 0) return rc;

    CHECK_CUDA(cudaMemset(ctx->d_err, 0, sizeof(int)));
    CHECK_CUDA(
        cudaMemcpy(ctx->d_xyz, h_xyz, static_cast<size_t>(dim) * sizeof(double), cudaMemcpyHostToDevice)
    );
    CHECK_CUDA(
        cudaMemcpy(ctx->d_rad, h_rad, static_cast<size_t>(n) * sizeof(double), cudaMemcpyHostToDevice)
    );
    CHECK_CUDA(
        cudaMemcpy(ctx->d_group, h_group, static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice)
    );
    CHECK_CUDA(cudaMemcpy(ctx->d_Jr, h_J_probe_col, nJp * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(ctx->d_J, h_J_all_col, nJa * sizeof(double), cudaMemcpyHostToDevice));

    rc = validate_rhs_cols_ctx(ctx, dim, n_probe, dim, ctx->d_Jr);
    if (rc != 0) return rc;
    rc = validate_rhs_cols_ctx(ctx, dim, n_all, dim, ctx->d_J);
    if (rc != 0) return rc;

    // 1. Assemble full translational mobility M into ctx->d_M (kept untouched)
    dim3 b16(16, 16);
    k_rpy_dense_fp64<<<dim3((n + 15) / 16, (n + 15) / 16), b16>>>(
        n, eta, ctx->d_xyz, ctx->d_rad, ctx->d_group, 2, 1, ctx->d_M, ctx->d_err
    );
    CHECK_CUDA(cudaGetLastError());
    int h_err = 0;
    CHECK_CUDA(cudaMemcpy(&h_err, ctx->d_err, sizeof(int), cudaMemcpyDeviceToHost));
    if (h_err != 0) return h_err;

    // Exact 1-norm ||M||_1 on GPU
    CHECK_CUDA(cudaMemset(ctx->d_scalar0, 0, sizeof(double)));
    k_col_abs_sum_max_fp64<<<dim, 256>>>(dim, ctx->d_M, ctx->d_scalar0);
    double norm1_M = 0.0;
    CHECK_CUDA(cudaMemcpy(&norm1_M, ctx->d_scalar0, sizeof(double), cudaMemcpyDeviceToHost));

    // 2. Stage 1 (block-diagonal): solve M[b, b] F_block[b] = J_probe[b]
    k_copy_f64<<<static_cast<unsigned>((nJp + 255) / 256), 256>>>(nJp, ctx->d_Jr, ctx->d_F0);
    for (int b = 0; b < n_blocks; ++b) {
        const int a0 = h_block_cuts[b];
        const int bl = h_block_cuts[b + 1] - a0;
        rc = ctx->ensure_dpotrf_work(bl);
        if (rc != 0) return rc;
        k_copy_submat_fp64<<<dim3((bl + 15) / 16, (bl + 15) / 16), b16>>>(
            bl, bl, dim, bl,
            ctx->d_M + static_cast<size_t>(a0) + static_cast<size_t>(dim) * static_cast<size_t>(a0),
            ctx->d_blk
        );
        k_copy_submat_fp64<<<dim3((bl + 15) / 16, (n_probe + 15) / 16), b16>>>(
            bl, n_probe, dim, bl, ctx->d_Jr + a0, ctx->d_rhs_b
        );
        CHECK_CUSOLVER(
            cusolverDnDpotrf(
                ctx->cusolver, CUBLAS_FILL_MODE_LOWER, bl, ctx->d_blk, bl,
                ctx->d_work_d, ctx->lwork_d, ctx->d_info
            )
        );
        int inf = 0;
        CHECK_CUDA(cudaMemcpy(&inf, ctx->d_info, sizeof(int), cudaMemcpyDeviceToHost));
        if (inf != 0) return 100 + inf;
        CHECK_CUSOLVER(
            cusolverDnDpotrs(
                ctx->cusolver, CUBLAS_FILL_MODE_LOWER, bl, n_probe, ctx->d_blk, bl,
                ctx->d_rhs_b, bl, ctx->d_info
            )
        );
        CHECK_CUDA(cudaMemcpy(&inf, ctx->d_info, sizeof(int), cudaMemcpyDeviceToHost));
        if (inf != 0) return 200 + inf;
        k_copy_submat_fp64<<<dim3((bl + 15) / 16, (n_probe + 15) / 16), b16>>>(
            bl, n_probe, bl, dim, ctx->d_rhs_b, ctx->d_F0 + a0
        );
    }

    // 3. Full Cholesky factor L of untouched M in ctx->d_M_work
    rc = ctx->ensure_dpotrf_work(dim);
    if (rc != 0) return rc;
    k_copy_f64<<<static_cast<unsigned>((nM + 255) / 256), 256>>>(nM, ctx->d_M, ctx->d_M_work);
    CHECK_CUSOLVER(
        cusolverDnDpotrf(
            ctx->cusolver, CUBLAS_FILL_MODE_LOWER, dim, ctx->d_M_work, dim,
            ctx->d_work_d, ctx->lwork_d, ctx->d_info
        )
    );
    int info = 0;
    CHECK_CUDA(cudaMemcpy(&info, ctx->d_info, sizeof(int), cudaMemcpyDeviceToHost));
    if (info != 0) return 100 + info;

    // 4. Stage 2 (leading subset): keep tail from F0, solve leading [0:lead_dim] via L[0:lead, 0:lead]
    k_copy_f64<<<static_cast<unsigned>((nJp + 255) / 256), 256>>>(nJp, ctx->d_F0, ctx->d_F1);
    k_copy_submat_fp64<<<dim3((lead_dim + 15) / 16, (n_probe + 15) / 16), b16>>>(
        lead_dim, n_probe, dim, dim, ctx->d_Jr, ctx->d_F1
    );
    CHECK_CUSOLVER(
        cusolverDnDpotrs(
            ctx->cusolver, CUBLAS_FILL_MODE_LOWER, lead_dim, n_probe, ctx->d_M_work, dim,
            ctx->d_F1, dim, ctx->d_info
        )
    );
    CHECK_CUDA(cudaMemcpy(&info, ctx->d_info, sizeof(int), cudaMemcpyDeviceToHost));
    if (info != 0) return 200 + info;

    // 5. Stage 3 (full coupled): solve full L against J_probe -> d_F2 and against J_all -> d_F
    k_copy_f64<<<static_cast<unsigned>((nJp + 255) / 256), 256>>>(nJp, ctx->d_Jr, ctx->d_F2);
    CHECK_CUSOLVER(
        cusolverDnDpotrs(
            ctx->cusolver, CUBLAS_FILL_MODE_LOWER, dim, n_probe, ctx->d_M_work, dim,
            ctx->d_F2, dim, ctx->d_info
        )
    );
    CHECK_CUDA(cudaMemcpy(&info, ctx->d_info, sizeof(int), cudaMemcpyDeviceToHost));
    if (info != 0) return 200 + info;

    k_copy_f64<<<static_cast<unsigned>((nJa + 255) / 256), 256>>>(nJa, ctx->d_J, ctx->d_F);
    CHECK_CUSOLVER(
        cusolverDnDpotrs(
            ctx->cusolver, CUBLAS_FILL_MODE_LOWER, dim, n_all, ctx->d_M_work, dim,
            ctx->d_F, dim, ctx->d_info
        )
    );
    CHECK_CUDA(cudaMemcpy(&info, ctx->d_info, sizeof(int), cudaMemcpyDeviceToHost));
    if (info != 0) return 200 + info;

    // 6. Exact untouched-M residuals & bilinear contrast forms
    const double one = 1.0, minus_one = -1.0, zero = 0.0;

    // 6a. res_all = max_c ||(M @ F_all - J_all)[:, c]||_2 / ||J_all[:, c]||_2
    k_copy_f64<<<static_cast<unsigned>((nJa + 255) / 256), 256>>>(nJa, ctx->d_J, ctx->d_diff);
    CHECK_CUBLAS(
        cublasDgemm(
            ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            dim, n_all, dim, &one, ctx->d_M, dim, ctx->d_F, dim, &minus_one, ctx->d_diff, dim
        )
    );
    double res_all = 0.0;
    rc = compute_max_col_rel_res_ctx(
        ctx, dim, dim, n_all, dim, ctx->d_diff, dim, ctx->d_J, &res_all
    );
    if (rc != 0) return rc;

    // 6b. d_app0 = M^(0) @ F0 -> res_block
    for (int b = 0; b < n_blocks; ++b) {
        const int a0 = h_block_cuts[b];
        const int bl = h_block_cuts[b + 1] - a0;
        CHECK_CUBLAS(
            cublasDgemm(
                ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                bl, n_probe, bl, &one,
                ctx->d_M + static_cast<size_t>(a0) + static_cast<size_t>(dim) * static_cast<size_t>(a0),
                dim, ctx->d_F0 + a0, dim, &zero, ctx->d_app0 + a0, dim
            )
        );
    }
    double res_block = 0.0;
    rc = compute_max_col_diff_rel_res_ctx(
        ctx, dim, n_probe, dim, ctx->d_app0, dim, ctx->d_Jr, &res_block
    );
    if (rc != 0) return rc;

    // 6c. form01 = F1^T @ (M^(0) F0 - M^(1) F0)
    CHECK_CUBLAS(
        cublasDgemm(
            ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            lead_dim, n_probe, lead_dim, &one, ctx->d_M, dim, ctx->d_F0, dim,
            &zero, ctx->d_app1, dim
        )
    );
    CHECK_CUBLAS(
        cublasDgemm(
            ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            tail_dim, n_probe, tail_dim, &one,
            ctx->d_M + static_cast<size_t>(lead_dim) + static_cast<size_t>(dim) * static_cast<size_t>(lead_dim),
            dim, ctx->d_F0 + lead_dim, dim, &zero, ctx->d_app1 + lead_dim, dim
        )
    );
    k_copy_f64<<<static_cast<unsigned>((nJp + 255) / 256), 256>>>(nJp, ctx->d_app0, ctx->d_diff);
    CHECK_CUBLAS(
        cublasDaxpy(ctx->cublas, static_cast<int>(nJp), &minus_one, ctx->d_app1, 1, ctx->d_diff, 1)
    );
    CHECK_CUBLAS(
        cublasDgemm(
            ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            n_probe, n_probe, dim, &one, ctx->d_F1, dim, ctx->d_diff, dim,
            &zero, ctx->d_form, n_probe
        )
    );
    CHECK_CUDA(
        cudaMemcpy(
            h_form01_col_out, ctx->d_form,
            static_cast<size_t>(n_probe) * static_cast<size_t>(n_probe) * sizeof(double),
            cudaMemcpyDeviceToHost
        )
    );

    // 6d. d_app1 = M^(1) @ F1 -> res_lead
    CHECK_CUBLAS(
        cublasDgemm(
            ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            lead_dim, n_probe, lead_dim, &one, ctx->d_M, dim, ctx->d_F1, dim,
            &zero, ctx->d_app1, dim
        )
    );
    CHECK_CUBLAS(
        cublasDgemm(
            ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            tail_dim, n_probe, tail_dim, &one,
            ctx->d_M + static_cast<size_t>(lead_dim) + static_cast<size_t>(dim) * static_cast<size_t>(lead_dim),
            dim, ctx->d_F1 + lead_dim, dim, &zero, ctx->d_app1 + lead_dim, dim
        )
    );
    double res_lead = 0.0;
    rc = compute_max_col_diff_rel_res_ctx(
        ctx, dim, n_probe, dim, ctx->d_app1, dim, ctx->d_Jr, &res_lead
    );
    if (rc != 0) return rc;

    // 6e. form12 = F2^T @ (M^(1) F1 - M F1)
    CHECK_CUBLAS(
        cublasDgemm(
            ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            dim, n_probe, dim, &one, ctx->d_M, dim, ctx->d_F1, dim, &zero, ctx->d_app2, dim
        )
    );
    k_copy_f64<<<static_cast<unsigned>((nJp + 255) / 256), 256>>>(nJp, ctx->d_app1, ctx->d_diff);
    CHECK_CUBLAS(
        cublasDaxpy(ctx->cublas, static_cast<int>(nJp), &minus_one, ctx->d_app2, 1, ctx->d_diff, 1)
    );
    CHECK_CUBLAS(
        cublasDgemm(
            ctx->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            n_probe, n_probe, dim, &one, ctx->d_F2, dim, ctx->d_diff, dim,
            &zero, ctx->d_form, n_probe
        )
    );
    CHECK_CUDA(
        cudaMemcpy(
            h_form12_col_out, ctx->d_form,
            static_cast<size_t>(n_probe) * static_cast<size_t>(n_probe) * sizeof(double),
            cudaMemcpyDeviceToHost
        )
    );

    // 6f. d_app2 = M @ F2 -> res_full
    CHECK_CUBLAS(
        cublasDgemm(
            ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            dim, n_probe, dim, &one, ctx->d_M, dim, ctx->d_F2, dim, &zero, ctx->d_app2, dim
        )
    );
    double res_full = 0.0;
    rc = compute_max_col_diff_rel_res_ctx(
        ctx, dim, n_probe, dim, ctx->d_app2, dim, ctx->d_Jr, &res_full
    );
    if (rc != 0) return rc;

    // 7. Hager-Higham 1-norm ||M^{-1}||_1 estimator on GPU using L in d_M_work
    k_const_vec_fp64<<<(dim + 255) / 256, 256>>>(dim, 1.0 / static_cast<double>(dim), ctx->d_x);
    double est = 0.0;
    for (int it = 0; it < 5; ++it) {
        k_copy_f64<<<(dim + 255) / 256, 256>>>(dim, ctx->d_x, ctx->d_v);
        CHECK_CUSOLVER(
            cusolverDnDpotrs(
                ctx->cusolver, CUBLAS_FILL_MODE_LOWER, dim, 1, ctx->d_M_work, dim,
                ctx->d_v, dim, ctx->d_info
            )
        );
        double cur = 0.0;
        CHECK_CUBLAS(cublasDasum(ctx->cublas, dim, ctx->d_v, 1, &cur));
        if (it > 0 && cur <= est) break;
        est = cur;
        k_sign_vec_fp64<<<(dim + 255) / 256, 256>>>(dim, ctx->d_v, ctx->d_z);
        CHECK_CUSOLVER(
            cusolverDnDpotrs(
                ctx->cusolver, CUBLAS_FILL_MODE_LOWER, dim, 1, ctx->d_M_work, dim,
                ctx->d_z, dim, ctx->d_info
            )
        );
        int idx_max_1 = 1;
        CHECK_CUBLAS(cublasIdamax(ctx->cublas, dim, ctx->d_z, 1, &idx_max_1));
        const int j_hot = idx_max_1 - 1;
        double z_hot = 0.0, zx = 0.0;
        CHECK_CUDA(cudaMemcpy(&z_hot, ctx->d_z + j_hot, sizeof(double), cudaMemcpyDeviceToHost));
        CHECK_CUBLAS(cublasDdot(ctx->cublas, dim, ctx->d_z, 1, ctx->d_x, 1, &zx));
        if (std::fabs(z_hot) <= zx) break;
        k_unit_vec_fp64<<<(dim + 255) / 256, 256>>>(dim, j_hot, ctx->d_x);
    }
    if (dim > 1) {
        // Higham (1988) alternating ramp check vector (unit 1-norm)
        k_higham_alt_vec_fp64<<<(dim + 255) / 256, 256>>>(dim, ctx->d_v);
        CHECK_CUSOLVER(
            cusolverDnDpotrs(
                ctx->cusolver, CUBLAS_FILL_MODE_LOWER, dim, 1, ctx->d_M_work, dim,
                ctx->d_v, dim, ctx->d_info
            )
        );
        double est_alt = 0.0;
        CHECK_CUBLAS(cublasDasum(ctx->cublas, dim, ctx->d_v, 1, &est_alt));
        if (est_alt > est) est = est_alt;
    }
    const double rcond = (norm1_M > 0.0 && est > 0.0) ? (1.0 / (norm1_M * est)) : 0.0;

    // Copy solutions back to host
    rc = ctx->copy_d2h_fast(h_F_block_col_out, ctx->d_F0, nJp);
    if (rc != 0) return rc;
    rc = ctx->copy_d2h_fast(h_F_lead_col_out, ctx->d_F1, nJp);
    if (rc != 0) return rc;
    rc = ctx->copy_d2h_fast(h_F_full_col_out, ctx->d_F2, nJp);
    if (rc != 0) return rc;
    rc = ctx->copy_d2h_fast(h_F_all_col_out, ctx->d_F, nJa);
    if (rc != 0) return rc;

    if (out_stats) {
        out_stats[0] = res_all;
        out_stats[1] = res_block;
        out_stats[2] = res_lead;
        out_stats[3] = res_full;
        out_stats[4] = rcond;
        out_stats[5] = norm1_M;
    }
    return 0;
}

}  // extern "C"
