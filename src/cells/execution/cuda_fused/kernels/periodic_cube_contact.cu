// General-purpose FP64 CUDA continuous periodic cube-contact continuum operator.
//
// Solves linear isotropic diffusion in M independent periodic rectangular boxes
// [0, Lx) x [0, Ly) x [0, Lz) coupled to N moving cubic bodies of side W:
//   - Lag-0 & lag-1 short-range interactions are integrated directly in real
//     space via composite multi-panel Gauss-Legendre quadrature over the exact
//     1D periodic cube-to-cube heat kernel in pure-arithmetic FMA-immune
//     double-double precision (IEEE-754 remainder + DD exp/erfc; zero voxel
//     interpolation, two-word (short_hi, short_lo) debit).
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
#include <cstring>

#ifdef __CUDACC__
#define PCC_HD __host__ __device__ __forceinline__
#else
#define PCC_HD inline
#endif

namespace cells_pcc_math {

constexpr double INV_SQRT_PI_HI = 0.5641895835477563;     // 0x1.20dd750429b6dp-1
constexpr double INV_SQRT_PI_LO = 7.66772980658294e-18;   // 0x1.1ae3a914fed80p-57
constexpr double LN2_HI = 0.6931471805599453;             // 0x1.62e42fefa39efp-1
constexpr double LN2_LO = 2.3190468138462996e-17;         // 0x1.abc9e3b39803fp-56
constexpr double INV_LN2 = 1.4426950408889634;            // 0x1.71547652b82fep+0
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

PCC_HD double ddiv_rn(double a, double b) {
#ifdef __CUDA_ARCH__
    return __ddiv_rn(a, b);
#else
    volatile double r = a / b;
    return r;
#endif
}

PCC_HD uint64_t double_to_u64(double x) {
#ifdef __CUDA_ARCH__
    return static_cast<uint64_t>(__double_as_longlong(x));
#else
    uint64_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
#endif
}

PCC_HD double u64_to_double(uint64_t u) {
#ifdef __CUDA_ARCH__
    return __longlong_as_double(static_cast<long long>(u));
#else
    double x = 0.0;
    std::memcpy(&x, &u, sizeof(x));
    return x;
#endif
}

PCC_HD bool is_finite_d(double x) {
#ifdef __CUDA_ARCH__
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}

PCC_HD double quiet_nan_d() {
    return u64_to_double(0x7ff8000000000000ULL);
}

PCC_HD double fabs_d(double x) {
#ifdef __CUDA_ARCH__
    return fabs(x);
#else
    return std::fabs(x);
#endif
}

PCC_HD double fmax_d(double a, double b) {
#ifdef __CUDA_ARCH__
    return fmax(a, b);
#else
    return std::fmax(a, b);
#endif
}

PCC_HD double copysign_d(double x, double y) {
#ifdef __CUDA_ARCH__
    return copysign(x, y);
#else
    return std::copysign(x, y);
#endif
}

PCC_HD double frexp_d(double x, int *e) {
#ifdef __CUDA_ARCH__
    return frexp(x, e);
#else
    return std::frexp(x, e);
#endif
}

PCC_HD double ldexp_d(double x, int e) {
#ifdef __CUDA_ARCH__
    return ldexp(x, e);
#else
    return std::ldexp(x, e);
#endif
}

PCC_HD double floor_d(double x) {
#ifdef __CUDA_ARCH__
    return floor(x);
#else
    return std::floor(x);
#endif
}

PCC_HD double remainder_d(double x, double y) {
#ifdef __CUDA_ARCH__
    return remainder(x, y);
#else
    return std::remainder(x, y);
#endif
}

PCC_HD double inf_d() {
    return u64_to_double(0x7ff0000000000000ULL);
}

PCC_HD double nan_d() {
    return u64_to_double(0x7ff8000000000000ULL);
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

PCC_HD void dd_div_dd(
    double a_hi, double a_lo,
    double b_hi, double b_lo,
    double &out_hi, double &out_lo
) {
    const double q0 = ddiv_rn(a_hi, b_hi);
    double p0 = 0.0, p1 = 0.0, r0 = 0.0, r1 = 0.0;
    dd_mul_dd(q0, 0.0, b_hi, b_lo, p0, p1);
    dd_add_dd(a_hi, a_lo, -p0, -p1, r0, r1);
    const double q1 = ddiv_rn(dadd_rn(r0, r1), b_hi);
    two_sum(q0, q1, out_hi, out_lo);
}

PCC_HD void dd_inv(double a_hi, double a_lo, double &out_hi, double &out_lo) {
    dd_div_dd(1.0, 0.0, a_hi, a_lo, out_hi, out_lo);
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

// Branchless 3-limb (~159-bit) compensated expansion primitives matching Python
// `_td_*` bitwise under both --fmad=true and --fmad=false.
#ifdef __CUDACC__
[[maybe_unused]] static __host__ __device__ __noinline__
#else
inline
#endif
void td_renorm4(
    double a0, double a1, double a2, double a3,
    double &r0, double &r1, double &r2
) {
    double t0 = a0, t1 = a1, t2 = a2, t3 = a3;
    two_sum(t2, t3, t2, t3);
    two_sum(t1, t2, t1, t2);
    two_sum(t0, t1, t0, t1);

    two_sum(t0, t1, t0, t1);
    two_sum(t1, t2, t1, t2);
    two_sum(t2, t3, t2, t3);

    two_sum(t2, t3, t2, t3);
    two_sum(t1, t2, t1, t2);
    two_sum(t0, t1, t0, t1);

    two_sum(t0, t1, t0, t1);
    two_sum(t1, t2, t1, t2);
    two_sum(t0, t1, t0, t1);
    two_sum(t1, t2, t1, t2);
    r0 = t0;
    r1 = t1;
    r2 = t2;
}

PCC_HD void td_add_d(double &a0, double &a1, double &a2, double x) {
    td_renorm4(a0, a1, a2, x, a0, a1, a2);
}

PCC_HD void td_add_td(
    double a0, double a1, double a2,
    double b0, double b1, double b2,
    double &r0, double &r1, double &r2
) {
    td_renorm4(a0, a1, a2, b0, r0, r1, r2);
    td_renorm4(r0, r1, r2, b1, r0, r1, r2);
    td_renorm4(r0, r1, r2, b2, r0, r1, r2);
}

PCC_HD void td_sub_mul_d(
    double &r0, double &r1, double &r2,
    double q, double v0, double v1, double v2
) {
    double p = 0.0, e = 0.0;
    two_prod(q, v0, p, e);
    td_add_d(r0, r1, r2, -p);
    td_add_d(r0, r1, r2, -e);
    if (v1 != 0.0) {
        two_prod(q, v1, p, e);
        td_add_d(r0, r1, r2, -p);
        td_add_d(r0, r1, r2, -e);
    }
    if (v2 != 0.0) {
        two_prod(q, v2, p, e);
        td_add_d(r0, r1, r2, -p);
        td_add_d(r0, r1, r2, -e);
    }
}

PCC_HD void td_mul_d(
    double m, double b0, double b1, double b2,
    double &r0, double &r1, double &r2
) {
    double p0 = 0.0, e0 = 0.0, p1 = 0.0, e1 = 0.0;
    two_prod(m, b0, p0, e0);
    two_prod(m, b1, p1, e1);
    td_renorm4(p0, e0, p1, e1, r0, r1, r2);
    if (b2 != 0.0) {
        td_add_d(r0, r1, r2, dmul_rn(m, b2));
    }
}

#ifdef __CUDACC__
[[maybe_unused]] static __host__ __device__ __noinline__
#else
inline
#endif
void td_mul_td(
    double a0, double a1, double a2,
    double b0, double b1, double b2,
    double &r0, double &r1, double &r2
) {
    double p = 0.0, e = 0.0;
    two_prod(a0, b0, r0, r1);
    r2 = 0.0;
    if (b1 != 0.0) {
        two_prod(a0, b1, p, e);
        td_add_d(r0, r1, r2, p);
        td_add_d(r0, r1, r2, e);
    }
    if (a1 != 0.0) {
        two_prod(a1, b0, p, e);
        td_add_d(r0, r1, r2, p);
        td_add_d(r0, r1, r2, e);
    }
    if (b2 != 0.0) {
        two_prod(a0, b2, p, e);
        td_add_d(r0, r1, r2, p);
        td_add_d(r0, r1, r2, e);
    }
    if (a1 != 0.0 && b1 != 0.0) {
        two_prod(a1, b1, p, e);
        td_add_d(r0, r1, r2, p);
        td_add_d(r0, r1, r2, e);
    }
    if (a2 != 0.0) {
        two_prod(a2, b0, p, e);
        td_add_d(r0, r1, r2, p);
        td_add_d(r0, r1, r2, e);
    }
    if (a1 != 0.0 && b2 != 0.0) {
        td_add_d(r0, r1, r2, dmul_rn(a1, b2));
    }
    if (a2 != 0.0 && b1 != 0.0) {
        td_add_d(r0, r1, r2, dmul_rn(a2, b1));
    }
}

PCC_HD void td_sqrt(
    double v0, double v1, double v2,
    double &out0, double &out1, double &out2
) {
    const double s0 = sqrt(v0);
    double r0 = v0, r1 = v1, r2 = v2;
    td_sub_mul_d(r0, r1, r2, s0, s0, 0.0, 0.0);
    const double s1 = ddiv_rn(r0, dmul_rn(2.0, s0));
    td_sub_mul_d(r0, r1, r2, dmul_rn(2.0, s1), s0, 0.0, 0.0);
    td_sub_mul_d(r0, r1, r2, s1, s1, 0.0, 0.0);
    const double s2 = ddiv_rn(r0, dmul_rn(2.0, s0));
    td_renorm4(s0, s1, s2, 0.0, out0, out1, out2);
}

PCC_HD void td_inv(
    double a0, double a1, double a2,
    double &out0, double &out1, double &out2
) {
    int exp_a = 0;
    (void)frexp_d(a0, &exp_a);
    const int ea = -exp_a;
    const double a0_s = ldexp_d(a0, ea);
    const double a1_s = ldexp_d(a1, ea);
    const double a2_s = ldexp_d(a2, ea);
    const double q0 = ddiv_rn(1.0, a0_s);
    double r0 = 1.0, r1 = 0.0, r2 = 0.0;
    td_sub_mul_d(r0, r1, r2, q0, a0_s, a1_s, a2_s);
    const double q1 = ddiv_rn(r0, a0_s);
    td_sub_mul_d(r0, r1, r2, q1, a0_s, a1_s, a2_s);
    const double q2 = ddiv_rn(r0, a0_s);
    td_sub_mul_d(r0, r1, r2, q2, a0_s, a1_s, a2_s);
    const double q3 = ddiv_rn(r0, a0_s);
    double s0 = 0.0, s1 = 0.0, s2 = 0.0;
    td_renorm4(q0, q1, q2, q3, s0, s1, s2);
    out0 = ldexp_d(s0, ea);
    out1 = ldexp_d(s1, ea);
    out2 = ldexp_d(s2, ea);
}

PCC_HD double td_to_f64_rn(double s0, double s1, double s2) {
    if (!is_finite_d(s0)) return s0;
    constexpr double TWO_1020 = 0x1.0p+1020;
    constexpr double TWO_M1020 = 0x1.0p-1020;
    const bool scaled = (fabs_d(s0) >= TWO_1020);
    if (scaled) {
        s0 = dmul_rn(s0, 0.25);
        s1 = (s1 != 0.0 && fabs_d(s1) < TWO_M1020)
           ? copysign_d(TWO_M1020, s1)
           : dmul_rn(s1, 0.25);
        s2 = (s2 != 0.0 && fabs_d(s2) < TWO_M1020)
           ? copysign_d(TWO_M1020, s2)
           : dmul_rn(s2, 0.25);
    }
    two_sum(s0, s1, s0, s1);
    two_sum(s1, s2, s1, s2);
    two_sum(s0, s1, s0, s1);
    double res = 0.0;
    if (s1 == 0.0) {
        res = dadd_rn(s0, s2);
    } else {
        if (s2 != 0.0) {
            uint64_t u = double_to_u64(s1);
            if ((u & 1ULL) == 0ULL) {
                u = ((s1 > 0.0) == (s2 > 0.0)) ? (u + 1ULL) : (u - 1ULL);
                s1 = u64_to_double(u);
            }
        }
        res = dadd_rn(s0, s1);
    }
    return scaled ? dmul_rn(res, 4.0) : res;
}

#ifdef __CUDACC__
[[maybe_unused]] static __host__ __device__ __noinline__
#else
inline
#endif
double td_div_td_scaled_rn(
    double t0, double t1, double t2,
    double v0, double v1, double v2,
    int extra_shift
) {
    if (t0 == 0.0) return 0.0;
    if (!is_finite_d(t0) || !is_finite_d(v0)) return ddiv_rn(t0, v0);
    int exp_t = 0;
    int exp_v = 0;
    (void)frexp_d(t0, &exp_t);
    (void)frexp_d(v0, &exp_v);
    const int shift = (exp_t - exp_v) + extra_shift;
    if (shift > 1030) return copysign_d(inf_d(), t0);
    if (shift < -1080) return 0.0;

    constexpr double TWO_M1020 = 0x1.0p-1020;
    const int et = -exp_t;
    const int ev = -exp_v;
    const double t0_s = ldexp_d(t0, et);
    double t1_s = ldexp_d(t1, et);
    if (t1 != 0.0 && t1_s == 0.0) t1_s = copysign_d(TWO_M1020, t1);
    double t2_s = ldexp_d(t2, et);
    if (t2 != 0.0 && t2_s == 0.0) t2_s = copysign_d(TWO_M1020, t2);
    const double v0_s = ldexp_d(v0, ev);
    const double v1_s = ldexp_d(v1, ev);
    const double v2_s = ldexp_d(v2, ev);

    const double q0 = ddiv_rn(t0_s, v0_s);
    double r0 = t0_s, r1 = t1_s, r2 = t2_s;
    td_sub_mul_d(r0, r1, r2, q0, v0_s, v1_s, v2_s);
    const double q1 = ddiv_rn(r0, v0_s);
    td_sub_mul_d(r0, r1, r2, q1, v0_s, v1_s, v2_s);
    const double q2 = ddiv_rn(r0, v0_s);
    td_sub_mul_d(r0, r1, r2, q2, v0_s, v1_s, v2_s);
    const double q3 = ddiv_rn(r0, v0_s);

    double s0 = 0.0, s1 = 0.0, s2 = 0.0;
    td_renorm4(q0, q1, q2, q3, s0, s1, s2);
    two_sum(s0, s1, s0, s1);
    two_sum(s1, s2, s1, s2);
    two_sum(s0, s1, s0, s1);
    if (s1 != 0.0 && s2 == 0.0) {
        double m0 = t0_s, m1 = t1_s, m2 = t2_s;
        td_sub_mul_d(m0, m1, m2, s0, v0_s, v1_s, v2_s);
        td_sub_mul_d(m0, m1, m2, s1, v0_s, v1_s, v2_s);
        s2 = ddiv_rn(m0, v0_s);
    }

    int e_s0 = 0;
    (void)frexp_d(s0, &e_s0);
    const int e_q = e_s0 + shift;
    if (e_q < -1075) return 0.0;
    if (e_q <= -1021) {
        const double sub_thresh = ldexp_d(1.0, -1022 - shift);
        const bool is_sub = (e_q <= -1022) ||
            (fabs_d(s0) == sub_thresh && s1 != 0.0 && ((s0 > 0.0) != (s1 > 0.0)));
        if (is_sub) {
            const double c_shift = copysign_d(sub_thresh, s0);
            double y0 = 0.0, y1 = 0.0, y2 = 0.0;
            td_renorm4(c_shift, s0, s1, s2, y0, y1, y2);
            const double y_rn = td_to_f64_rn(y0, y1, y2);
            return ldexp_d(dsub_rn(y_rn, c_shift), shift);
        }
    }
    const double q_rn = td_to_f64_rn(s0, s1, s2);
    if (q_rn == 0.0) return 0.0;
    int e_rn = 0;
    (void)frexp_d(q_rn, &e_rn);
    if (e_rn + shift > 1024) return copysign_d(inf_d(), q_rn);
    return ldexp_d(q_rn, shift);
}

PCC_HD double td_div_td_rn(
    double t0, double t1, double t2,
    double v0, double v1, double v2
) {
    return td_div_td_scaled_rn(t0, t1, t2, v0, v1, v2, 0);
}

PCC_HD void sort3_abs_desc(double &x0, double &x1, double &x2) {
    if (fabs_d(x0) < fabs_d(x1)) { double t = x0; x0 = x1; x1 = t; }
    if (fabs_d(x1) < fabs_d(x2)) { double t = x1; x1 = x2; x2 = t; }
    if (fabs_d(x0) < fabs_d(x1)) { double t = x0; x0 = x1; x1 = t; }
}

PCC_HD void sort4_abs_desc(double &x0, double &x1, double &x2, double &x3) {
    if (fabs_d(x0) < fabs_d(x1)) { double t = x0; x0 = x1; x1 = t; }
    if (fabs_d(x2) < fabs_d(x3)) { double t = x2; x2 = x3; x3 = t; }
    if (fabs_d(x0) < fabs_d(x2)) { double t = x0; x0 = x2; x2 = t; }
    if (fabs_d(x1) < fabs_d(x3)) { double t = x1; x1 = x3; x3 = t; }
    if (fabs_d(x1) < fabs_d(x2)) { double t = x1; x1 = x2; x2 = t; }
}

PCC_HD void split_scale_td(
    double &x0, double &x1, double &x2, int shift,
    double &s0, double &s1, double &s2
) {
    s0 = 0.0; s1 = 0.0; s2 = 0.0;
    double r0 = 0.0, r1 = 0.0, r2 = 0.0;
    int ex = 0;
    if (x0 != 0.0) {
        (void)frexp_d(x0, &ex);
        if (ex + shift < -800) r0 = x0; else s0 = ldexp_d(x0, shift);
    }
    if (x1 != 0.0) {
        (void)frexp_d(x1, &ex);
        if (ex + shift < -800) r1 = x1; else s1 = ldexp_d(x1, shift);
    }
    if (x2 != 0.0) {
        (void)frexp_d(x2, &ex);
        if (ex + shift < -800) r2 = x2; else s2 = ldexp_d(x2, shift);
    }
    if (s0 == 0.0) { s0 = s1; s1 = s2; s2 = 0.0; }
    if (s0 == 0.0) { s0 = s1; s1 = 0.0; }
    if (s1 == 0.0) { s1 = s2; s2 = 0.0; }
    if (r0 == 0.0) { r0 = r1; r1 = r2; r2 = 0.0; }
    if (r0 == 0.0) { r0 = r1; r1 = 0.0; }
    if (r1 == 0.0) { r1 = r2; r2 = 0.0; }
    x0 = r0; x1 = r1; x2 = r2;
}

PCC_HD void split_scale_qd(
    double &x0, double &x1, double &x2, double &x3, int shift,
    double &s0, double &s1, double &s2, double &s3
) {
    s0 = 0.0; s1 = 0.0; s2 = 0.0; s3 = 0.0;
    double r0 = 0.0, r1 = 0.0, r2 = 0.0, r3 = 0.0;
    int ex = 0;
    if (x0 != 0.0) {
        (void)frexp_d(x0, &ex);
        if (ex + shift < -800) r0 = x0; else s0 = ldexp_d(x0, shift);
    }
    if (x1 != 0.0) {
        (void)frexp_d(x1, &ex);
        if (ex + shift < -800) r1 = x1; else s1 = ldexp_d(x1, shift);
    }
    if (x2 != 0.0) {
        (void)frexp_d(x2, &ex);
        if (ex + shift < -800) r2 = x2; else s2 = ldexp_d(x2, shift);
    }
    if (x3 != 0.0) {
        (void)frexp_d(x3, &ex);
        if (ex + shift < -800) r3 = x3; else s3 = ldexp_d(x3, shift);
    }
    sort4_abs_desc(s0, s1, s2, s3);
    sort4_abs_desc(r0, r1, r2, r3);
    x0 = r0; x1 = r1; x2 = r2; x3 = r3;
}

// Exact 3-limb offer (2*(c_bg - old - short_hi - short_lo)*V - (2*D + 2*I + p)) / (2*V).
// Keeps short_hi, short_lo, and the 3-limb k = 0 delayed mass D separate through
// subtraction and sign evaluation (Lean PeriodicOffer.split_decision) and uses
// bounded iterative deferred-limb scaling uniformly for zero and nonzero D, I, p
// (preserving monotonicity across I = p = 0 vs I > 0 and D = 0 vs D > 0) so extreme
// exponent spans never underflow or subnormal-truncate lower limbs before cancellation.
#ifdef __CUDACC__
[[maybe_unused]] static __host__ __device__ __noinline__
#else
inline
#endif
double td_peer_offer_rn(
    double c_bg, double old_val, double short_val,
    double i0, double i1, double i2,
    double p0, double p1, double p2,
    double v0, double v1, double v2,
    double short_lo = 0.0,
    double d0 = 0.0, double d1 = 0.0, double d2 = 0.0
) {
    if (!is_finite_d(c_bg) || !is_finite_d(old_val) || !is_finite_d(short_val) ||
        !is_finite_d(short_lo) ||
        !is_finite_d(d0) || !is_finite_d(d1) || !is_finite_d(d2) ||
        !is_finite_d(i0) || !is_finite_d(i1) || !is_finite_d(i2) ||
        !is_finite_d(p0) || !is_finite_d(p1) || !is_finite_d(p2) ||
        !is_finite_d(v0)) {
        return nan_d();
    }
    double c0 = c_bg, c1 = -old_val, c2 = -short_val, c3 = -short_lo;
    sort4_abs_desc(c0, c1, c2, c3);
    sort3_abs_desc(i0, i1, i2);
    sort3_abs_desc(p0, p1, p2);
    sort3_abs_desc(d0, d1, d2);

    int exp_v = 0;
    (void)frexp_d(v0, &exp_v);
    const int ev = -exp_v;
    const double v0_s = ldexp_d(v0, ev);
    const double v1_s = ldexp_d(v1, ev);
    const double v2_s = ldexp_d(v2, ev);

    double res0 = 0.0, res1 = 0.0, res2 = 0.0;
    int res_shift = 0;
    constexpr int SENTINEL = -100000;

    for (int pass = 0; pass < 10; ++pass) {
        int ex_tmp = 0;
        int exp_cv = SENTINEL;
        int exp_i2 = SENTINEL;
        int exp_p = SENTINEL;
        int exp_r = SENTINEL;
        int exp_d2 = SENTINEL;
        if (c0 != 0.0) {
            (void)frexp_d(c0, &ex_tmp);
            exp_cv = 1 + ex_tmp + exp_v;
        }
        if (i0 != 0.0) {
            (void)frexp_d(i0, &ex_tmp);
            exp_i2 = 1 + ex_tmp;
        }
        if (p0 != 0.0) {
            (void)frexp_d(p0, &exp_p);
        }
        if (res0 != 0.0) {
            (void)frexp_d(res0, &ex_tmp);
            exp_r = ex_tmp + res_shift;
        }
        if (d0 != 0.0) {
            (void)frexp_d(d0, &ex_tmp);
            exp_d2 = 1 + ex_tmp;
        }

        int exps[5] = {exp_cv, exp_i2, exp_p, exp_r, exp_d2};
        int tags[5] = {0, 1, 2, 3, 4};
        auto cmp_swap = [&](int a, int b) {
            if (exps[a] < exps[b]) {
                const int te = exps[a]; exps[a] = exps[b]; exps[b] = te;
                const int tt = tags[a]; tags[a] = tags[b]; tags[b] = tt;
            }
        };
        cmp_swap(0, 1); cmp_swap(2, 3);
        cmp_swap(0, 2); cmp_swap(1, 3);
        cmp_swap(1, 2);
        cmp_swap(3, 4); cmp_swap(2, 3);
        cmp_swap(1, 2); cmp_swap(0, 1);

        const int exp_max = exps[0];
        if (exp_max == SENTINEL) return 0.0;

        const int e_scale = -exp_max;
        const int ec = e_scale - ev + 1;
        const int ei = e_scale + 1;
        const int ep = e_scale;
        const int er = e_scale + res_shift;
        const int ed = e_scale + 1;

        double n0 = 0.0, n1 = 0.0, n2 = 0.0;
        for (int t = 0; t < 5; ++t) {
            if (exps[t] == SENTINEL) break;
            const int tag = tags[t];
            if (tag == 0) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                split_scale_qd(c0, c1, c2, c3, ec, s0, s1, s2, s3);
                td_renorm4(s0, s1, s2, s3, s0, s1, s2);
                if (s0 != 0.0) {
                    double a0 = 0.0, a1 = 0.0, a2 = 0.0;
                    td_mul_td(s0, s1, s2, v0_s, v1_s, v2_s, a0, a1, a2);
                    td_add_td(n0, n1, n2, a0, a1, a2, n0, n1, n2);
                }
            } else if (tag == 1) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0;
                split_scale_td(i0, i1, i2, ei, s0, s1, s2);
                if (s0 != 0.0) {
                    td_add_td(n0, n1, n2, -s0, -s1, -s2, n0, n1, n2);
                }
            } else if (tag == 2) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0;
                split_scale_td(p0, p1, p2, ep, s0, s1, s2);
                if (s0 != 0.0) {
                    td_add_td(n0, n1, n2, -s0, -s1, -s2, n0, n1, n2);
                }
            } else if (tag == 3) {
                const double r0_s = ldexp_d(res0, er);
                const double r1_s = ldexp_d(res1, er);
                const double r2_s = ldexp_d(res2, er);
                td_add_td(n0, n1, n2, r0_s, r1_s, r2_s, n0, n1, n2);
            } else {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0;
                split_scale_td(d0, d1, d2, ed, s0, s1, s2);
                if (s0 != 0.0) {
                    td_add_td(n0, n1, n2, -s0, -s1, -s2, n0, n1, n2);
                }
            }
        }

        const bool has_rem = (c0 != 0.0 || i0 != 0.0 || p0 != 0.0 || d0 != 0.0);
        if (!has_rem || pass == 9) {
            return td_div_td_scaled_rn(n0, n1, n2, v0_s, v1_s, v2_s, ev - e_scale - 1);
        }
        if (n0 == 0.0) {
            res0 = 0.0; res1 = 0.0; res2 = 0.0; res_shift = 0;
            continue;
        }
        int e_n0 = 0;
        (void)frexp_d(n0, &e_n0);
        if (e_n0 < -600) {
            res0 = n0; res1 = n1; res2 = n2; res_shift = -e_scale;
            continue;
        }
        return td_div_td_scaled_rn(n0, n1, n2, v0_s, v1_s, v2_s, ev - e_scale - 1);
    }
    return 0.0;
}

// Pure-arithmetic ~100-bit exp(-(z0 + z1)) for z >= 0 (0-ULP CPU == GPU parity,
// FMA-immune under both --fmad=false and --fmad=true).
#ifdef __CUDACC__
[[maybe_unused]] static __host__ __device__ __noinline__
#else
inline
#endif
void dd_exp_neg(double z0, double z1, double &out0, double &out1) {
    if (z0 == 0.0 && z1 == 0.0) {
        out0 = 1.0; out1 = 0.0;
        return;
    }
    if (z0 > 700.0) {
        out0 = 0.0; out1 = 0.0;
        return;
    }
    const int k = static_cast<int>(floor_d(dadd_rn(dmul_rn(z0, INV_LN2), 0.5)));
    double kl0 = 0.0, kl1 = 0.0, r0 = 0.0, r1 = 0.0;
    dd_mul_dd(static_cast<double>(k), 0.0, LN2_HI, LN2_LO, kl0, kl1);
    dd_add_dd(kl0, kl1, -z0, -z1, r0, r1);
    r0 = dmul_rn(r0, 0.25);
    r1 = dmul_rn(r1, 0.25);
    double s0 = 1.0, s1 = 0.0;
    for (int m = 15; m >= 1; --m) {
        double t0 = 0.0, t1 = 0.0, p0 = 0.0, p1 = 0.0;
        dd_div_dd(r0, r1, static_cast<double>(m), 0.0, t0, t1);
        dd_mul_dd(s0, s1, t0, t1, p0, p1);
        dd_add_dd(1.0, 0.0, p0, p1, s0, s1);
    }
    dd_mul_dd(s0, s1, s0, s1, s0, s1);
    dd_mul_dd(s0, s1, s0, s1, s0, s1);
    out0 = ldexp_d(s0, -k);
    out1 = ldexp_d(s1, -k);
}

// Pure-arithmetic double-double tail-regularized second antiderivative of the
// 1D Gaussian heat kernel:
//   A(x, b) = (b / 2) * (exp(-u^2) / sqrt(pi) - u * erfc(u)),  u = |x| / (b + b_lo).
// Uses zero host/device transcendental calls for guaranteed 0-ULP CPU == GPU
// parity and ~85-100 bit accuracy across u in [0, 9].
#ifdef __CUDACC__
[[maybe_unused]] static __host__ __device__ __noinline__
#else
inline
#endif
void antiderivative_1d_dd(double x, double b, double b_lo, double &out0, double &out1) {
    if (!is_finite_d(x) || !is_finite_d(b) || !is_finite_d(b_lo)) {
        out0 = quiet_nan_d(); out1 = 0.0;
        return;
    }
    if (b <= 0.0) {
        out0 = 0.0; out1 = 0.0;
        return;
    }
    const double ax = fabs_d(x);
    if (ax > dmul_rn(TAIL_SIGMA_CUTOFF, b)) {
        out0 = 0.0; out1 = 0.0;
        return;
    }
    const double hb0 = dmul_rn(0.5, b);
    const double hb1 = dmul_rn(0.5, b_lo);
    if (ax == 0.0) {
        dd_mul_dd(hb0, hb1, INV_SQRT_PI_HI, INV_SQRT_PI_LO, out0, out1);
        return;
    }
    double u0 = 0.0, u1 = 0.0, u2_0 = 0.0, u2_1 = 0.0;
    dd_div_dd(ax, 0.0, b, b_lo, u0, u1);
    dd_mul_dd(u0, u1, u0, u1, u2_0, u2_1);
    double e0 = 0.0, e1 = 0.0, ep0 = 0.0, ep1 = 0.0;
    dd_exp_neg(u2_0, u2_1, e0, e1);
    dd_mul_dd(e0, e1, INV_SQRT_PI_HI, INV_SQRT_PI_LO, ep0, ep1);
    double g0 = 0.0, g1 = 0.0;
    if (u0 <= 2.4) {
        const int t_depth = (u0 <= 0.5) ? 22 : (u0 <= 1.0) ? 30 : (u0 <= 1.6) ? 40 : 52;
        const double tu2_0 = dmul_rn(2.0, u2_0);
        const double tu2_1 = dmul_rn(2.0, u2_1);
        double s0 = 1.0, s1 = 0.0;
        for (int k = t_depth; k >= 1; --k) {
            double t0 = 0.0, t1 = 0.0, p0 = 0.0, p1 = 0.0;
            dd_div_dd(tu2_0, tu2_1, static_cast<double>(2 * k - 1), 0.0, t0, t1);
            dd_mul_dd(s0, s1, t0, t1, p0, p1);
            dd_add_dd(1.0, 0.0, p0, p1, s0, s1);
        }
        double m0 = 0.0, m1 = 0.0;
        dd_mul_dd(ep0, ep1, s0, s1, m0, m1);
        dd_add_dd(m0, m1, -u0, -u1, g0, g1);
    } else {
        const int cf_depth =
            (u0 > 6.5) ? 26 : (u0 > 5.0) ? 34 : (u0 > 4.0) ? 44 : (u0 > 3.2) ? 56 : 76;
        double c0 = 0.0, c1 = 0.0;
        for (int m = cf_depth; m >= 1; --m) {
            double d0 = 0.0, d1 = 0.0;
            dd_add_dd(u0, u1, c0, c1, d0, d1);
            dd_div_dd(dmul_rn(0.5, static_cast<double>(m)), 0.0, d0, d1, c0, c1);
        }
        double den0 = 0.0, den1 = 0.0, f0 = 0.0, f1 = 0.0;
        dd_add_dd(u0, u1, c0, c1, den0, den1);
        dd_div_dd(c0, c1, den0, den1, f0, f1);
        dd_mul_dd(ep0, ep1, f0, f1, g0, g1);
    }
    dd_mul_dd(hb0, hb1, g0, g1, out0, out1);
}

PCC_HD void antiderivative_1d_dd(double x, double b, double &out0, double &out1) {
    antiderivative_1d_dd(x, b, 0.0, out0, out1);
}

PCC_HD double antiderivative_1d(double x, double b) {
    double hi = 0.0, lo = 0.0;
    antiderivative_1d_dd(x, b, 0.0, hi, lo);
    return hi;
}

// Double-double 1D periodic cube-to-cube heat kernel at shortest periodic
// separation d in [0, period / 2], diffusion length (b + b_lo) = sqrt(4 * D * tau),
// cube side `width`, and box period `period > width > 0`.
#ifdef __CUDACC__
[[maybe_unused]] static __host__ __device__ __noinline__
#else
inline
#endif
void kernel_1d_dd(
    double d, double b, double b_lo, double width, double period,
    double &out0, double &out1
) {
    if (!is_finite_d(d) || !is_finite_d(b) || !is_finite_d(b_lo) ||
        !is_finite_d(width) || !is_finite_d(period) || !(width > 0.0) || !(period > 0.0)) {
        out0 = quiet_nan_d(); out1 = 0.0;
        return;
    }
    const double lim = dadd_rn(width, dmul_rn(TAIL_SIGMA_CUTOFF, b));
    if (!is_finite_d(lim)) {
        out0 = quiet_nan_d(); out1 = 0.0;
        return;
    }
    if (d > lim) {
        out0 = 0.0; out1 = 0.0;
        return;
    }

    auto image_contrib_dd = [&](double x, double &r0, double &r1) {
        double lin0 = 0.0, lin1 = 0.0;
        if (x < width) two_sum(width, -x, lin0, lin1);
        double ap0 = 0.0, ap1 = 0.0, a00 = 0.0, a01 = 0.0, am0 = 0.0, am1 = 0.0;
        antiderivative_1d_dd(dadd_rn(x, width), b, b_lo, ap0, ap1);
        antiderivative_1d_dd(x, b, b_lo, a00, a01);
        antiderivative_1d_dd(dsub_rn(x, width), b, b_lo, am0, am1);
        double s0 = 0.0, s1 = 0.0;
        dd_add_dd(lin0, lin1, ap0, ap1, s0, s1);
        dd_add_dd(s0, s1, dmul_rn(-2.0, a00), dmul_rn(-2.0, a01), s0, s1);
        dd_add_dd(s0, s1, am0, am1, r0, r1);
    };

    double v0 = 0.0, v1 = 0.0;
    image_contrib_dd(d, v0, v1);
    for (int j = 1; ; ++j) {
        const double x = dadd_rn(d, dmul_rn(static_cast<double>(j), period));
        if (!(x <= lim)) break;
        double t0 = 0.0, t1 = 0.0;
        image_contrib_dd(x, t0, t1);
        dd_add_dd(v0, v1, t0, t1, v0, v1);
    }
    for (int j = 1; ; ++j) {
        const double x = dsub_rn(dmul_rn(static_cast<double>(j), period), d);
        if (!(x <= lim)) break;
        double t0 = 0.0, t1 = 0.0;
        image_contrib_dd(x, t0, t1);
        dd_add_dd(v0, v1, t0, t1, v0, v1);
    }
    double w2_0 = 0.0, w2_1 = 0.0;
    two_prod(width, width, w2_0, w2_1);
    dd_div_dd(v0, v1, w2_0, w2_1, out0, out1);
}

PCC_HD void kernel_1d_dd(
    double d, double b, double width, double period,
    double &out0, double &out1
) {
    kernel_1d_dd(d, b, 0.0, width, period, out0, out1);
}

PCC_HD double kernel_1d(double d, double b, double width, double period) {
    double hi = 0.0, lo = 0.0;
    kernel_1d_dd(d, b, 0.0, width, period, hi, lo);
    return hi;
}

// Double-double 3D space-time averaged cube-to-cube short-lag integrals
// (lag 0 & lag 1) using IEEE-754 remainder wrapping and precomputed double-double
// composite Gauss-Legendre tables `nodes[n_nodes, 3]` and optional `nodes_lo[n_nodes, 3]`
// carrying high/low words for `(b, w_lag0, w_lag1)`.
#ifdef __CUDACC__
[[maybe_unused]] static __host__ __device__ __noinline__
#else
inline
#endif
void eval_short_pair_lag0_dd(
    double xi, double yi, double zi,
    double xj, double yj, double zj,
    double width, double lx, double ly, double lz,
    int n_nodes,
    const double* nodes,
    const double* nodes_lo,
    double &out0, double &out1
) {
    const double dx = fabs_d(remainder_d(dsub_rn(xi, xj), lx));
    const double dy = fabs_d(remainder_d(dsub_rn(yi, yj), ly));
    const double dz = fabs_d(remainder_d(dsub_rn(zi, zj), lz));
    if (!is_finite_d(dx) || !is_finite_d(dy) || !is_finite_d(dz)) {
        out0 = quiet_nan_d(); out1 = 0.0;
        return;
    }
    const double reach = fmax_d(dx, fmax_d(dy, dz));
    double k0_hi = 0.0, k0_lo = 0.0;
    for (int n = 0; n < n_nodes; ++n) {
        const double w_now = nodes[3 * n + 1];
        if (w_now == 0.0) continue;
        const double b = nodes[3 * n + 0];
        if (reach > dadd_rn(width, dmul_rn(TAIL_SIGMA_CUTOFF, b))) continue;
        const double b_lo = nodes_lo ? nodes_lo[3 * n + 0] : 0.0;
        const double w_now_lo = nodes_lo ? nodes_lo[3 * n + 1] : 0.0;
        double kx0 = 0.0, kx1 = 0.0, ky0 = 0.0, ky1 = 0.0, kz0 = 0.0, kz1 = 0.0;
        kernel_1d_dd(dx, b, b_lo, width, lx, kx0, kx1);
        kernel_1d_dd(dy, b, b_lo, width, ly, ky0, ky1);
        kernel_1d_dd(dz, b, b_lo, width, lz, kz0, kz1);
        double a0 = 0.0, a1 = 0.0, t0 = 0.0, t1 = 0.0;
        dd_mul_dd(kx0, kx1, ky0, ky1, a0, a1);
        dd_mul_dd(a0, a1, kz0, kz1, a0, a1);
        dd_mul_dd(w_now, w_now_lo, a0, a1, t0, t1);
        dd_add_dd(k0_hi, k0_lo, t0, t1, k0_hi, k0_lo);
    }
    out0 = k0_hi;
    out1 = k0_lo;
}

PCC_HD void eval_short_pair_lag0_dd(
    double xi, double yi, double zi,
    double xj, double yj, double zj,
    double width, double lx, double ly, double lz,
    int n_nodes,
    const double* nodes,
    double &out0, double &out1
) {
    eval_short_pair_lag0_dd(
        xi, yi, zi, xj, yj, zj, width, lx, ly, lz, n_nodes, nodes, nullptr, out0, out1
    );
}

#ifdef __CUDACC__
[[maybe_unused]] static __host__ __device__ __noinline__
#else
inline
#endif
void eval_short_pair_lag1_dd(
    double xi, double yi, double zi,
    double xj, double yj, double zj,
    double width, double lx, double ly, double lz,
    int n_nodes,
    const double* nodes,
    const double* nodes_lo,
    double &out0, double &out1
) {
    const double dx = fabs_d(remainder_d(dsub_rn(xi, xj), lx));
    const double dy = fabs_d(remainder_d(dsub_rn(yi, yj), ly));
    const double dz = fabs_d(remainder_d(dsub_rn(zi, zj), lz));
    if (!is_finite_d(dx) || !is_finite_d(dy) || !is_finite_d(dz)) {
        out0 = quiet_nan_d(); out1 = 0.0;
        return;
    }
    const double reach = fmax_d(dx, fmax_d(dy, dz));
    double k1_hi = 0.0, k1_lo = 0.0;
    for (int n = 0; n < n_nodes; ++n) {
        const double w_prev = nodes[3 * n + 2];
        if (w_prev == 0.0) continue;
        const double b = nodes[3 * n + 0];
        if (reach > dadd_rn(width, dmul_rn(TAIL_SIGMA_CUTOFF, b))) continue;
        const double b_lo = nodes_lo ? nodes_lo[3 * n + 0] : 0.0;
        const double w_prev_lo = nodes_lo ? nodes_lo[3 * n + 2] : 0.0;
        double kx0 = 0.0, kx1 = 0.0, ky0 = 0.0, ky1 = 0.0, kz0 = 0.0, kz1 = 0.0;
        kernel_1d_dd(dx, b, b_lo, width, lx, kx0, kx1);
        kernel_1d_dd(dy, b, b_lo, width, ly, ky0, ky1);
        kernel_1d_dd(dz, b, b_lo, width, lz, kz0, kz1);
        double a0 = 0.0, a1 = 0.0, t0 = 0.0, t1 = 0.0;
        dd_mul_dd(kx0, kx1, ky0, ky1, a0, a1);
        dd_mul_dd(a0, a1, kz0, kz1, a0, a1);
        dd_mul_dd(w_prev, w_prev_lo, a0, a1, t0, t1);
        dd_add_dd(k1_hi, k1_lo, t0, t1, k1_hi, k1_lo);
    }
    out0 = k1_hi;
    out1 = k1_lo;
}

PCC_HD void eval_short_pair_lag1_dd(
    double xi, double yi, double zi,
    double xj, double yj, double zj,
    double width, double lx, double ly, double lz,
    int n_nodes,
    const double* nodes,
    double &out0, double &out1
) {
    eval_short_pair_lag1_dd(
        xi, yi, zi, xj, yj, zj, width, lx, ly, lz, n_nodes, nodes, nullptr, out0, out1
    );
}

PCC_HD double eval_short_pair_lag0(
    double xi, double yi, double zi,
    double xj, double yj, double zj,
    double width, double lx, double ly, double lz,
    int n_nodes,
    const double* nodes,
    const double* nodes_lo = nullptr
) {
    double hi = 0.0, lo = 0.0;
    eval_short_pair_lag0_dd(
        xi, yi, zi, xj, yj, zj, width, lx, ly, lz, n_nodes, nodes, nodes_lo, hi, lo
    );
    return hi;
}

PCC_HD double eval_short_pair_lag1(
    double xi, double yi, double zi,
    double xj, double yj, double zj,
    double width, double lx, double ly, double lz,
    int n_nodes,
    const double* nodes,
    const double* nodes_lo = nullptr
) {
    double hi = 0.0, lo = 0.0;
    eval_short_pair_lag1_dd(
        xi, yi, zi, xj, yj, zj, width, lx, ly, lz, n_nodes, nodes, nodes_lo, hi, lo
    );
    return hi;
}

// Fast hardware-FP64 short-lag antiderivative, 1D kernel, and compensated pair
// integrals (used by `short_lag_precision="fp64"` and Pass 1 of `"auto"`).
PCC_HD double antiderivative_1d_fp64(double x, double b) {
    if (!is_finite_d(x) || !is_finite_d(b)) return quiet_nan_d();
    if (b <= 0.0) return 0.0;
    const double ax = fabs_d(x);
    if (ax > TAIL_SIGMA_CUTOFF * b) return 0.0;
    if (ax == 0.0) return 0.5 * b * INV_SQRT_PI_HI;
    const double u = ax / b;
    double g = 0.0;
#ifdef __CUDA_ARCH__
    if (u <= 4.0) {
        g = exp(-u * u) * INV_SQRT_PI_HI - u * erfc(u);
    } else {
        g = exp(-u * u) * (INV_SQRT_PI_HI - u * erfcx(u));
    }
#else
    if (u <= 4.0) {
        g = std::exp(-u * u) * INV_SQRT_PI_HI - u * std::erfc(u);
    } else {
        double c = 0.0;
        for (int m = 18; m >= 1; --m) {
            c = (0.5 * static_cast<double>(m)) / (u + c);
        }
        g = std::exp(-u * u) * INV_SQRT_PI_HI * (c / (u + c));
    }
#endif
    if (!is_finite_d(g)) return quiet_nan_d();
    return (g > 0.0) ? (0.5 * b * g) : 0.0;
}

PCC_HD double kernel_1d_fp64(double d, double b, double width, double period) {
    if (!is_finite_d(d) || !is_finite_d(b) ||
        !is_finite_d(width) || !is_finite_d(period) || !(width > 0.0) || !(period > 0.0)) {
        return quiet_nan_d();
    }
    const double lim = width + TAIL_SIGMA_CUTOFF * b;
    if (!is_finite_d(lim)) return quiet_nan_d();
    if (d > lim) return 0.0;
    auto img = [&](double x) -> double {
        const double lin = (x < width) ? (width - x) : 0.0;
        return lin
             + antiderivative_1d_fp64(x + width, b)
             - 2.0 * antiderivative_1d_fp64(x, b)
             + antiderivative_1d_fp64(x - width, b);
    };
    double val = img(d);
    for (int j = 1; ; ++j) {
        const double x = d + static_cast<double>(j) * period;
        if (!(x <= lim)) break;
        val += img(x);
    }
    for (int j = 1; ; ++j) {
        const double x = static_cast<double>(j) * period - d;
        if (!(x <= lim)) break;
        val += img(x);
    }
    return val / (width * width);
}

#ifdef __CUDACC__
[[maybe_unused]] static __host__ __device__ __noinline__
#else
inline
#endif
void eval_short_pair_lag0_fp64(
    double xi, double yi, double zi,
    double xj, double yj, double zj,
    double width, double lx, double ly, double lz,
    int n_nodes,
    const double* nodes,
    double &out0, double &out1
) {
    const double dx = fabs_d(remainder_d(dsub_rn(xi, xj), lx));
    const double dy = fabs_d(remainder_d(dsub_rn(yi, yj), ly));
    const double dz = fabs_d(remainder_d(dsub_rn(zi, zj), lz));
    if (!is_finite_d(dx) || !is_finite_d(dy) || !is_finite_d(dz)) {
        out0 = quiet_nan_d(); out1 = 0.0;
        return;
    }
    const double reach = fmax_d(dx, fmax_d(dy, dz));
    double k0_hi = 0.0, k0_lo = 0.0;
    for (int n = 0; n < n_nodes; ++n) {
        const double w_now = nodes[3 * n + 1];
        if (w_now == 0.0) continue;
        const double b = nodes[3 * n + 0];
        if (reach > width + TAIL_SIGMA_CUTOFF * b) continue;
        const double kx = kernel_1d_fp64(dx, b, width, lx);
        const double ky = kernel_1d_fp64(dy, b, width, ly);
        const double kz = kernel_1d_fp64(dz, b, width, lz);
        dd_add_d(k0_hi, k0_lo, w_now * ((kx * ky) * kz));
    }
    out0 = k0_hi;
    out1 = k0_lo;
}

#ifdef __CUDACC__
[[maybe_unused]] static __host__ __device__ __noinline__
#else
inline
#endif
void eval_short_pair_lag1_fp64(
    double xi, double yi, double zi,
    double xj, double yj, double zj,
    double width, double lx, double ly, double lz,
    int n_nodes,
    const double* nodes,
    double &out0, double &out1
) {
    const double dx = fabs_d(remainder_d(dsub_rn(xi, xj), lx));
    const double dy = fabs_d(remainder_d(dsub_rn(yi, yj), ly));
    const double dz = fabs_d(remainder_d(dsub_rn(zi, zj), lz));
    if (!is_finite_d(dx) || !is_finite_d(dy) || !is_finite_d(dz)) {
        out0 = quiet_nan_d(); out1 = 0.0;
        return;
    }
    const double reach = fmax_d(dx, fmax_d(dy, dz));
    double k1_hi = 0.0, k1_lo = 0.0;
    for (int n = 0; n < n_nodes; ++n) {
        const double w_prev = nodes[3 * n + 2];
        if (w_prev == 0.0) continue;
        const double b = nodes[3 * n + 0];
        if (reach > width + TAIL_SIGMA_CUTOFF * b) continue;
        const double kx = kernel_1d_fp64(dx, b, width, lx);
        const double ky = kernel_1d_fp64(dy, b, width, ly);
        const double kz = kernel_1d_fp64(dz, b, width, lz);
        dd_add_d(k1_hi, k1_lo, w_prev * ((kx * ky) * kz));
    }
    out0 = k1_hi;
    out1 = k1_lo;
}

} // namespace cells_pcc_math

#ifndef PCC_HOST_MATH_ONLY

#include <cuda_runtime.h>
#include <climits>
#include <cstdio>
#include <vector>

namespace {

enum : int {
    PCC_MODE_SHARED = 0,
    PCC_MODE_FOCAL_SELF = 1,
    PCC_MODE_FOCAL_MATCHED = 2,
    PCC_PREC_DOUBLE_DOUBLE = 0,
    PCC_PREC_AUTO = 1,
    PCC_PREC_FP64 = 2,
    PCC_EVAL_FINAL = 0,
    PCC_EVAL_AUTO_P1 = 1,
    PCC_EVAL_QUAD_STAGE = 2,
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

__device__ __forceinline__ void warp_dd_sum(double &a0, double &a1) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const double o0 = __shfl_down_sync(0xffffffffu, a0, off);
        const double o1 = __shfl_down_sync(0xffffffffu, a1, off);
        cells_pcc_math::dd_add_dd(a0, a1, o0, o1, a0, a1);
    }
}

__device__ __forceinline__ void warp_td_sum(double &a0, double &a1, double &a2) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const double o0 = __shfl_down_sync(0xffffffffu, a0, off);
        const double o1 = __shfl_down_sync(0xffffffffu, a1, off);
        const double o2 = __shfl_down_sync(0xffffffffu, a2, off);
        cells_pcc_math::td_add_td(a0, a1, a2, o0, o1, o2, a0, a1, a2);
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
// 1 warp (32 threads) per (m, i) body; zero atomics, deterministic DD lane reduction.
// When `refine_flag`/`refine_mask` are non-null (Pass 2 of `short_lag_precision="auto"`),
// unflagged blocks exit immediately before executing any DD arithmetic.
__global__ void k_short_lag_shared(
    int M, int N, int n_nodes, int has_prev,
    double width, double lx, double ly, double lz,
    const double* __restrict__ nodes,    // [n_nodes * 3]
    const double* __restrict__ nodes_lo, // [n_nodes * 3]
    const double* __restrict__ pos,      // [M * N * 3]
    const double* __restrict__ prev,     // [M * N * 3]
    const double* __restrict__ last,     // [M * N]
    const int* __restrict__ refine_flag, // [1] nullable
    const int* __restrict__ refine_mask, // [M * N] nullable
    double* __restrict__ out_short,      // [M * N]
    double* __restrict__ out_short_lo,   // [M * N]
    double* __restrict__ out_short_abs   // [M * N] nullable
) {
    if (refine_flag && *refine_flag == 0) return;
    const int cell = blockIdx.x;
    if (cell >= M * N) return;
    if (refine_mask && !refine_mask[cell]) return;
    const int m = cell / N;
    const int lane = threadIdx.x & 31;

    if (!has_prev) {
        if (lane == 0) {
            out_short[cell] = 0.0;
            out_short_lo[cell] = 0.0;
            if (out_short_abs) out_short_abs[cell] = 0.0;
        }
        return;
    }

    const double xi = pos[3 * static_cast<size_t>(cell) + 0];
    const double yi = pos[3 * static_cast<size_t>(cell) + 1];
    const double zi = pos[3 * static_cast<size_t>(cell) + 2];

    const size_t base = static_cast<size_t>(m) * static_cast<size_t>(N);
    const double* pos_m = pos + base * 3;
    const double* prev_m = prev + base * 3;
    const double* last_m = last + base;

    double acc_hi = 0.0, acc_lo = 0.0, acc_abs = 0.0;
    for (int j = lane; j < N; j += 32) {
        const double qj = last_m[j];
        if (qj == 0.0) continue;
        double k0_hi = 0.0, k0_lo = 0.0, k1_hi = 0.0, k1_lo = 0.0;
        cells_pcc_math::eval_short_pair_lag0_dd(
            xi, yi, zi,
            pos_m[3 * j + 0], pos_m[3 * j + 1], pos_m[3 * j + 2],
            width, lx, ly, lz, n_nodes, nodes, nodes_lo, k0_hi, k0_lo
        );
        cells_pcc_math::eval_short_pair_lag1_dd(
            xi, yi, zi,
            prev_m[3 * j + 0], prev_m[3 * j + 1], prev_m[3 * j + 2],
            width, lx, ly, lz, n_nodes, nodes, nodes_lo, k1_hi, k1_lo
        );
        double kt_hi = 0.0, kt_lo = 0.0, t_hi = 0.0, t_lo = 0.0;
        cells_pcc_math::dd_add_dd(k0_hi, k0_lo, k1_hi, k1_lo, kt_hi, kt_lo);
        cells_pcc_math::dd_mul_dd(kt_hi, kt_lo, qj, 0.0, t_hi, t_lo);
        cells_pcc_math::dd_add_dd(acc_hi, acc_lo, t_hi, t_lo, acc_hi, acc_lo);
        if (out_short_abs) {
            acc_abs += cells_pcc_math::fabs_d(qj) *
                       (cells_pcc_math::fabs_d(k0_hi) + cells_pcc_math::fabs_d(k1_hi));
        }
    }
    warp_dd_sum(acc_hi, acc_lo);
    if (out_short_abs) acc_abs = warp_sum_d(acc_abs);
    if (lane == 0) {
        out_short[cell] = acc_hi;
        out_short_lo[cell] = acc_lo;
        if (out_short_abs) out_short_abs[cell] = acc_abs;
    }
}

// Fast hardware-FP64 warp-parallel lag-0 + lag-1 contraction for SHARED chambers.
__global__ void k_short_lag_shared_fp64(
    int M, int N, int n_nodes, int has_prev,
    double width, double lx, double ly, double lz,
    const double* __restrict__ nodes, // [n_nodes * 3]
    const double* __restrict__ pos,   // [M * N * 3]
    const double* __restrict__ prev,  // [M * N * 3]
    const double* __restrict__ last,  // [M * N]
    double* __restrict__ out_short,   // [M * N]
    double* __restrict__ out_short_lo,// [M * N]
    double* __restrict__ out_short_abs// [M * N] nullable (AUTO mode cancellation bound)
) {
    const int cell = blockIdx.x;
    if (cell >= M * N) return;
    const int m = cell / N;
    const int lane = threadIdx.x & 31;

    if (!has_prev) {
        if (lane == 0) {
            out_short[cell] = 0.0;
            out_short_lo[cell] = 0.0;
            if (out_short_abs) out_short_abs[cell] = 0.0;
        }
        return;
    }

    const double xi = pos[3 * static_cast<size_t>(cell) + 0];
    const double yi = pos[3 * static_cast<size_t>(cell) + 1];
    const double zi = pos[3 * static_cast<size_t>(cell) + 2];

    const size_t base = static_cast<size_t>(m) * static_cast<size_t>(N);
    const double* pos_m = pos + base * 3;
    const double* prev_m = prev + base * 3;
    const double* last_m = last + base;

    double acc_hi = 0.0, acc_lo = 0.0, acc_abs = 0.0;
    for (int j = lane; j < N; j += 32) {
        const double qj = last_m[j];
        if (qj == 0.0) continue;
        double k0_hi = 0.0, k0_lo = 0.0, k1_hi = 0.0, k1_lo = 0.0;
        cells_pcc_math::eval_short_pair_lag0_fp64(
            xi, yi, zi,
            pos_m[3 * j + 0], pos_m[3 * j + 1], pos_m[3 * j + 2],
            width, lx, ly, lz, n_nodes, nodes, k0_hi, k0_lo
        );
        cells_pcc_math::eval_short_pair_lag1_fp64(
            xi, yi, zi,
            prev_m[3 * j + 0], prev_m[3 * j + 1], prev_m[3 * j + 2],
            width, lx, ly, lz, n_nodes, nodes, k1_hi, k1_lo
        );
        double kt_hi = 0.0, kt_lo = 0.0, t_hi = 0.0, t_lo = 0.0;
        cells_pcc_math::dd_add_dd(k0_hi, k0_lo, k1_hi, k1_lo, kt_hi, kt_lo);
        cells_pcc_math::dd_mul_dd(kt_hi, kt_lo, qj, 0.0, t_hi, t_lo);
        cells_pcc_math::dd_add_dd(acc_hi, acc_lo, t_hi, t_lo, acc_hi, acc_lo);
        if (out_short_abs) {
            acc_abs += cells_pcc_math::fabs_d(qj) *
                       (cells_pcc_math::fabs_d(k0_hi) + cells_pcc_math::fabs_d(k1_hi));
        }
    }
    warp_dd_sum(acc_hi, acc_lo);
    if (out_short_abs) acc_abs = warp_sum_d(acc_abs);
    if (lane == 0) {
        out_short[cell] = acc_hi;
        out_short_lo[cell] = acc_lo;
        if (out_short_abs) out_short_abs[cell] = acc_abs;
    }
}

// Diagonal lag-0 + lag-1 short-range self-contact contraction for FOCAL_SELF and FOCAL_MATCHED.
__global__ void k_short_lag_focal(
    int M, int N, int n_nodes, int has_prev,
    double width, double lx, double ly, double lz,
    double self_k0_hi, double self_k0_lo,
    const double* __restrict__ nodes,    // [n_nodes * 3]
    const double* __restrict__ nodes_lo, // [n_nodes * 3]
    const double* __restrict__ pos,      // [M * N * 3]
    const double* __restrict__ prev,     // [M * N * 3]
    const double* __restrict__ last,     // [M * N]
    const int* __restrict__ refine_flag, // [1] nullable
    const int* __restrict__ refine_mask, // [M * N] nullable
    double* __restrict__ out_short,      // [M * N]
    double* __restrict__ out_short_lo,   // [M * N]
    double* __restrict__ out_short_abs   // [M * N] nullable
) {
    if (refine_flag && *refine_flag == 0) return;
    const int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= M * N) return;
    if (refine_mask && !refine_mask[cell]) return;
    if (!has_prev) {
        out_short[cell] = 0.0;
        out_short_lo[cell] = 0.0;
        if (out_short_abs) out_short_abs[cell] = 0.0;
        return;
    }
    const double qi = last[cell];
    if (qi == 0.0) {
        out_short[cell] = 0.0;
        out_short_lo[cell] = 0.0;
        if (out_short_abs) out_short_abs[cell] = 0.0;
        return;
    }
    const size_t c3 = 3 * static_cast<size_t>(cell);
    double k1_hi = 0.0, k1_lo = 0.0;
    cells_pcc_math::eval_short_pair_lag1_dd(
        pos[c3 + 0], pos[c3 + 1], pos[c3 + 2],
        prev[c3 + 0], prev[c3 + 1], prev[c3 + 2],
        width, lx, ly, lz, n_nodes, nodes, nodes_lo, k1_hi, k1_lo
    );
    double tot_hi = 0.0, tot_lo = 0.0, sh_hi = 0.0, sh_lo = 0.0;
    cells_pcc_math::dd_add_dd(self_k0_hi, self_k0_lo, k1_hi, k1_lo, tot_hi, tot_lo);
    cells_pcc_math::dd_mul_dd(tot_hi, tot_lo, qi, 0.0, sh_hi, sh_lo);
    out_short[cell] = sh_hi;
    out_short_lo[cell] = sh_lo;
    if (out_short_abs) {
        out_short_abs[cell] = cells_pcc_math::fabs_d(qi) *
            (cells_pcc_math::fabs_d(self_k0_hi) + cells_pcc_math::fabs_d(k1_hi));
    }
}

// Fast hardware-FP64 diagonal lag-0 + lag-1 contraction for FOCAL_SELF and FOCAL_MATCHED.
__global__ void k_short_lag_focal_fp64(
    int M, int N, int n_nodes, int has_prev,
    double width, double lx, double ly, double lz,
    double self_k0_hi, double self_k0_lo,
    const double* __restrict__ nodes,     // [n_nodes * 3]
    const double* __restrict__ pos,       // [M * N * 3]
    const double* __restrict__ prev,      // [M * N * 3]
    const double* __restrict__ last,      // [M * N]
    double* __restrict__ out_short,       // [M * N]
    double* __restrict__ out_short_lo,    // [M * N]
    double* __restrict__ out_short_abs    // [M * N] nullable
) {
    const int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= M * N) return;
    if (!has_prev) {
        out_short[cell] = 0.0;
        out_short_lo[cell] = 0.0;
        if (out_short_abs) out_short_abs[cell] = 0.0;
        return;
    }
    const double qi = last[cell];
    if (qi == 0.0) {
        out_short[cell] = 0.0;
        out_short_lo[cell] = 0.0;
        if (out_short_abs) out_short_abs[cell] = 0.0;
        return;
    }
    const size_t c3 = 3 * static_cast<size_t>(cell);
    double k1_hi = 0.0, k1_lo = 0.0;
    cells_pcc_math::eval_short_pair_lag1_fp64(
        pos[c3 + 0], pos[c3 + 1], pos[c3 + 2],
        prev[c3 + 0], prev[c3 + 1], prev[c3 + 2],
        width, lx, ly, lz, n_nodes, nodes, k1_hi, k1_lo
    );
    double tot_hi = 0.0, tot_lo = 0.0, sh_hi = 0.0, sh_lo = 0.0;
    cells_pcc_math::dd_add_dd(self_k0_hi, self_k0_lo, k1_hi, k1_lo, tot_hi, tot_lo);
    cells_pcc_math::dd_mul_dd(tot_hi, tot_lo, qi, 0.0, sh_hi, sh_lo);
    out_short[cell] = sh_hi;
    out_short_lo[cell] = sh_lo;
    if (out_short_abs) {
        out_short_abs[cell] = cells_pcc_math::fabs_d(qi) *
            (cells_pcc_math::fabs_d(self_k0_hi) + cells_pcc_math::fabs_d(k1_hi));
    }
}

// Evaluate offered concentrations c_offer[m, i] combining background, lag >= 2
// k != 0 spectral field, exact 3-limb k = 0 delayed mass, two-word short-range
// lag 0–1 deficit (short_val, short_lo), and optional homogeneous matched peer
// deficit shift in 3-limb sign-preserving arithmetic.
// `eval_mode`:
//   - PCC_EVAL_FINAL (0): final evaluation; records -20 on non-positive / NaN offer.
//   - PCC_EVAL_AUTO_P1 (1): AUTO Pass-1; flags cells for exact DD (and quad band).
//   - PCC_EVAL_QUAD_STAGE (2): flags cells inside near-zero quad band for next stage,
//     and checks positivity immediately on unflagged (already resolved) cells.
__global__ void k_eval_offer(
    int M, int N,
    int nx, int ny, int nz,
    int mode,
    int eval_mode,
    double c_bg_uM,
    double short_guard_eps,
    double band_tol,
    double vol_0, double vol_1, double vol_2,
    const double* __restrict__ carry,            // [n_modes]
    const double* __restrict__ delayed,          // [M or M*N, n_modes]
    const double* __restrict__ delayed_mass,     // [M or M*N]
    const double* __restrict__ delayed_mass_err, // [M or M*N]
    const double* __restrict__ delayed_mass_err2,// [M or M*N]
    const double* __restrict__ ax,               // [M*N, nx]
    const double* __restrict__ ay,               // [M*N, ny]
    const double* __restrict__ az,               // [M*N, nz]
    const double* __restrict__ short_val,        // [M*N]
    const double* __restrict__ short_lo,         // [M*N]
    const double* __restrict__ short_abs,        // [M*N] nullable
    const double* __restrict__ incoming,         // [M*N] nullable (FOCAL_MATCHED)
    const double* __restrict__ incoming_err,     // [M*N] nullable (FOCAL_MATCHED)
    const double* __restrict__ incoming_err2,    // [M*N] nullable (FOCAL_MATCHED)
    const double* __restrict__ prior_u,          // [M*N] nullable (FOCAL_MATCHED)
    const double* __restrict__ prior_u_err,      // [M*N] nullable (FOCAL_MATCHED)
    const double* __restrict__ prior_u_err2,     // [M*N] nullable (FOCAL_MATCHED)
    const int* __restrict__ in_flag,             // [1] nullable
    const int* __restrict__ in_mask,             // [M*N] nullable
    double* __restrict__ offer_out,              // [M*N]
    int* __restrict__ err_flag,                  // [1] device error flag
    int* __restrict__ out_flag,                  // [1] nullable
    int* __restrict__ out_mask                   // [M*N] nullable
) {
    if (in_flag && *in_flag == 0) return;
    const int cell = blockIdx.x;
    if (cell >= M * N) return;
    if (in_mask && !in_mask[cell]) return;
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

    // Exclude k = 0 (assembled in exact 3-limb delayed_mass below).
    double sum = 0.0;
    for (int k = (tid == 0 ? blockDim.x : tid); k < n_modes; k += blockDim.x) {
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
        const double dm0 = delayed_mass[spec_idx];
        const double dm1 = delayed_mass_err[spec_idx];
        const double dm2 = delayed_mass_err2[spec_idx];
        double offer = 0.0;
        if (mode == PCC_MODE_FOCAL_MATCHED && incoming && incoming_err && incoming_err2 &&
            prior_u && prior_u_err && prior_u_err2) {
            offer = cells_pcc_math::td_peer_offer_rn(
                c_bg_uM, total_old, short_val[cell],
                incoming[cell], incoming_err[cell], incoming_err2[cell],
                prior_u[cell], prior_u_err[cell], prior_u_err2[cell],
                vol_0, vol_1, vol_2,
                short_lo[cell],
                dm0, dm1, dm2
            );
        } else {
            offer = cells_pcc_math::td_peer_offer_rn(
                c_bg_uM, total_old, short_val[cell],
                0.0, 0.0, 0.0,
                0.0, 0.0, 0.0,
                vol_0, vol_1, vol_2,
                short_lo[cell],
                dm0, dm1, dm2
            );
        }
        offer_out[cell] = offer;
        if (eval_mode == PCC_EVAL_AUTO_P1) {
            double peer_mag = 0.0;
            if (mode == PCC_MODE_FOCAL_MATCHED && incoming && prior_u) {
                peer_mag = cells_pcc_math::ddiv_rn(
                    cells_pcc_math::dadd_rn(
                        cells_pcc_math::fabs_d(incoming[cell]),
                        cells_pcc_math::dmul_rn(0.5, cells_pcc_math::fabs_d(prior_u[cell]))
                    ),
                    vol_0
                );
            }
            const double dm_mag = cells_pcc_math::ddiv_rn(cells_pcc_math::fabs_d(dm0), vol_0);
            const double s_mag = short_abs
                ? short_abs[cell]
                : cells_pcc_math::fabs_d(short_val[cell]);
            const double scale = cells_pcc_math::fmax_d(
                1.0,
                cells_pcc_math::dadd_rn(
                    cells_pcc_math::dadd_rn(
                        cells_pcc_math::fabs_d(c_bg_uM),
                        cells_pcc_math::dadd_rn(cells_pcc_math::fabs_d(total_old), dm_mag)
                    ),
                    cells_pcc_math::dadd_rn(s_mag, peer_mag)
                )
            );
            const double guard = cells_pcc_math::dmul_rn(short_guard_eps, scale);
            int need_dd = (!(isfinite(offer) && isfinite(guard) && offer > guard)) ? 1 : 0;
            if (!need_dd && band_tol > 0.0 && s_mag > 0.0) {
                const double qband = cells_pcc_math::dadd_rn(
                    cells_pcc_math::dmul_rn(band_tol, s_mag), guard
                );
                if (!(isfinite(offer) && isfinite(qband) &&
                      cells_pcc_math::fabs_d(offer) > qband)) {
                    need_dd = 1;
                }
            }
            if (out_mask) out_mask[cell] = need_dd;
            if (need_dd && out_flag) atomicExch(out_flag, 1);
        } else if (eval_mode == PCC_EVAL_QUAD_STAGE) {
            const double s_mag = short_abs
                ? short_abs[cell]
                : cells_pcc_math::fabs_d(short_val[cell]);
            const double qband = cells_pcc_math::dmul_rn(band_tol, s_mag);
            const int need_q = (s_mag > 0.0 &&
                !(isfinite(offer) && isfinite(qband) &&
                  cells_pcc_math::fabs_d(offer) > qband)) ? 1 : 0;
            if (out_mask) out_mask[cell] = need_q;
            if (need_q) {
                if (out_flag) atomicExch(out_flag, 1);
            } else if (!(isfinite(offer) && offer > 0.0)) {
                if (err_flag) atomicCAS(err_flag, 0, PCC_ERR_NONPOSITIVE_OFFER);
            }
        } else {
            if (!(isfinite(offer) && offer > 0.0)) {
                if (err_flag) atomicCAS(err_flag, 0, PCC_ERR_NONPOSITIVE_OFFER);
            }
        }
    }
}

// Update homogeneous matched-control peer deficit accumulators (mode == FOCAL_MATCHED).
// 1 warp (32 threads) per chamber m. If matched_totals == nullptr, deterministically
// sums chamber m's own body withdrawals in 3-limb (~159-bit) precision via a 32-lane
// warp tree reduction (`warp_td_sum`) so each body sees its peers' exact mean uptake
// without signed-cancellation or subtraction loss. Matches CPU sequential accumulation
// to 0 ULP across the 159-bit expansion width (adversarial multi-body cancellation
// spanning >159 bits across >=4 scales can differ in truncation order).
__global__ void k_update_matched_port(
    int M, int N,
    const double* __restrict__ q,              // [M * N]
    const double* __restrict__ matched_totals, // [M] nullable
    double* __restrict__ incoming,             // [M * N]
    double* __restrict__ incoming_err,         // [M * N]
    double* __restrict__ incoming_err2,        // [M * N]
    double* __restrict__ prior_u,              // [M * N]
    double* __restrict__ prior_u_err,          // [M * N]
    double* __restrict__ prior_u_err2          // [M * N]
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int lane = threadIdx.x & 31;
    const size_t base = static_cast<size_t>(m) * static_cast<size_t>(N);

    double tot_0 = 0.0;
    double tot_1 = 0.0;
    double tot_2 = 0.0;
    if (matched_totals) {
        tot_0 = matched_totals[m];
    } else {
        for (int j = lane; j < N; j += 32) {
            cells_pcc_math::td_add_d(tot_0, tot_1, tot_2, q[base + j]);
        }
        warp_td_sum(tot_0, tot_1, tot_2);
        tot_0 = __shfl_sync(0xffffffffu, tot_0, 0);
        tot_1 = __shfl_sync(0xffffffffu, tot_1, 0);
        tot_2 = __shfl_sync(0xffffffffu, tot_2, 0);
    }

    for (int i = lane; i < N; i += 32) {
        const size_t cell = base + i;
        double u_0 = tot_0;
        double u_1 = tot_1;
        double u_2 = tot_2;
        cells_pcc_math::td_add_d(u_0, u_1, u_2, -q[cell]);
        prior_u[cell] = u_0;
        prior_u_err[cell] = u_1;
        prior_u_err2[cell] = u_2;
        double inc_0 = incoming[cell];
        double inc_1 = incoming_err[cell];
        double inc_2 = incoming_err2[cell];
        cells_pcc_math::td_add_td(inc_0, inc_1, inc_2, u_0, u_1, u_2, inc_0, inc_1, inc_2);
        incoming[cell] = inc_0;
        incoming_err[cell] = inc_1;
        incoming_err2[cell] = inc_2;
    }
}

// Advance spectral modes & compensated mass accounting for SHARED chambers (1 thread per (m, k)).
__global__ void k_take_shared(
    int M, int N,
    int nx, int ny, int nz,
    int has_prev,
    double vol_0, double vol_1, double vol_2,
    double inv_sqrt_vol_0, double inv_sqrt_vol_1, double inv_sqrt_vol_2,
    const double* __restrict__ decay,   // [n_modes]
    const double* __restrict__ carry,   // [n_modes]
    const double* __restrict__ ax,      // [M * N * nx]
    const double* __restrict__ ay,      // [M * N * ny]
    const double* __restrict__ az,      // [M * N * nz]
    const double* __restrict__ q,       // [M * N]
    double* __restrict__ delayed,       // [M * n_modes]
    double* __restrict__ delayed_err,   // [M]
    double* __restrict__ delayed_err2,  // [M]
    double* __restrict__ recent,        // [M * n_modes]
    double* __restrict__ recent_err,    // [M]
    double* __restrict__ recent_err2,   // [M]
    double* __restrict__ delayed_mass,      // [M]
    double* __restrict__ delayed_mass_err,  // [M]
    double* __restrict__ delayed_mass_err2, // [M]
    double* __restrict__ recent_mass,       // [M]
    double* __restrict__ recent_mass_err,   // [M]
    double* __restrict__ recent_mass_err2,  // [M]
    double* __restrict__ cum_uptake,    // [M]
    double* __restrict__ cum_err,       // [M]
    double* __restrict__ cum_err2,      // [M]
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
        double d_0 = delayed[gid];
        double d_1 = delayed_err[m];
        double d_2 = delayed_err2[m];
        double dm_0 = delayed_mass[m];
        double dm_1 = delayed_mass_err[m];
        double dm_2 = delayed_mass_err2[m];
        if (has_prev) {
            cells_pcc_math::td_add_td(
                d_0, d_1, d_2, recent[gid], recent_err[m], recent_err2[m], d_0, d_1, d_2
            );
            cells_pcc_math::td_add_td(
                dm_0, dm_1, dm_2,
                recent_mass[m], recent_mass_err[m], recent_mass_err2[m],
                dm_0, dm_1, dm_2
            );
        }
        double q_0 = 0.0, q_1 = 0.0, q_2 = 0.0;
        for (int i = 0; i < N; ++i) {
            cells_pcc_math::td_add_d(q_0, q_1, q_2, q[base_cell + static_cast<size_t>(i)]);
        }
        double r_0 = 0.0, r_1 = 0.0, r_2 = 0.0;
        cells_pcc_math::td_mul_td(
            q_0, q_1, q_2, inv_sqrt_vol_0, inv_sqrt_vol_1, inv_sqrt_vol_2, r_0, r_1, r_2
        );
        delayed[gid] = d_0;
        delayed_err[m] = d_1;
        delayed_err2[m] = d_2;
        recent[gid] = r_0;
        recent_err[m] = r_1;
        recent_err2[m] = r_2;
        delayed_mass[m] = dm_0;
        delayed_mass_err[m] = dm_1;
        delayed_mass_err2[m] = dm_2;
        recent_mass[m] = q_0;
        recent_mass_err[m] = q_1;
        recent_mass_err2[m] = q_2;

        double cu_0 = cum_uptake[m];
        double cu_1 = cum_err[m];
        double cu_2 = cum_err2[m];
        cells_pcc_math::td_add_td(cu_0, cu_1, cu_2, q_0, q_1, q_2, cu_0, cu_1, cu_2);
        cum_uptake[m] = cu_0;
        cum_err[m] = cu_1;
        cum_err2[m] = cu_2;

        deficit_mean[m] = cells_pcc_math::td_div_td_rn(cu_0, cu_1, cu_2, vol_0, vol_1, vol_2);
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
    double vol_0, double vol_1, double vol_2,
    double inv_sqrt_vol_0, double inv_sqrt_vol_1, double inv_sqrt_vol_2,
    const double* __restrict__ decay,         // [n_modes]
    const double* __restrict__ carry,         // [n_modes]
    const double* __restrict__ ax,            // [M * N * nx]
    const double* __restrict__ ay,            // [M * N * ny]
    const double* __restrict__ az,            // [M * N * nz]
    const double* __restrict__ q,             // [M * N]
    const double* __restrict__ incoming,      // [M * N] nullable
    const double* __restrict__ incoming_err,  // [M * N] nullable
    const double* __restrict__ incoming_err2, // [M * N] nullable
    double* __restrict__ delayed,             // [M * N * n_modes]
    double* __restrict__ delayed_err,         // [M * N]
    double* __restrict__ delayed_err2,        // [M * N]
    double* __restrict__ recent,              // [M * N * n_modes]
    double* __restrict__ recent_err,          // [M * N]
    double* __restrict__ recent_err2,         // [M * N]
    double* __restrict__ delayed_mass,        // [M * N]
    double* __restrict__ delayed_mass_err,    // [M * N]
    double* __restrict__ delayed_mass_err2,   // [M * N]
    double* __restrict__ recent_mass,         // [M * N]
    double* __restrict__ recent_mass_err,     // [M * N]
    double* __restrict__ recent_mass_err2,    // [M * N]
    double* __restrict__ cum_uptake,          // [M * N]
    double* __restrict__ cum_err,             // [M * N]
    double* __restrict__ cum_err2,            // [M * N]
    double* __restrict__ deficit_mean         // [M * N]
) {
    const int n_yz = ny * nz;
    const int n_modes = nx * n_yz;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N) * static_cast<size_t>(n_modes);
    if (gid >= total) return;

    const size_t cell = gid / static_cast<size_t>(n_modes);
    const int k = static_cast<int>(gid - cell * static_cast<size_t>(n_modes));

    if (k == 0) {
        double d_0 = delayed[gid];
        double d_1 = delayed_err[cell];
        double d_2 = delayed_err2[cell];
        double dm_0 = delayed_mass[cell];
        double dm_1 = delayed_mass_err[cell];
        double dm_2 = delayed_mass_err2[cell];
        if (has_prev) {
            cells_pcc_math::td_add_td(
                d_0, d_1, d_2, recent[gid], recent_err[cell], recent_err2[cell], d_0, d_1, d_2
            );
            cells_pcc_math::td_add_td(
                dm_0, dm_1, dm_2,
                recent_mass[cell], recent_mass_err[cell], recent_mass_err2[cell],
                dm_0, dm_1, dm_2
            );
        }
        const double qc = q[cell];
        double r_0 = 0.0, r_1 = 0.0, r_2 = 0.0;
        cells_pcc_math::td_mul_d(
            qc, inv_sqrt_vol_0, inv_sqrt_vol_1, inv_sqrt_vol_2, r_0, r_1, r_2
        );
        delayed[gid] = d_0;
        delayed_err[cell] = d_1;
        delayed_err2[cell] = d_2;
        recent[gid] = r_0;
        recent_err[cell] = r_1;
        recent_err2[cell] = r_2;
        delayed_mass[cell] = dm_0;
        delayed_mass_err[cell] = dm_1;
        delayed_mass_err2[cell] = dm_2;
        recent_mass[cell] = qc;
        recent_mass_err[cell] = 0.0;
        recent_mass_err2[cell] = 0.0;

        double cu_0 = cum_uptake[cell];
        double cu_1 = cum_err[cell];
        double cu_2 = cum_err2[cell];
        cells_pcc_math::td_add_d(cu_0, cu_1, cu_2, qc);
        cum_uptake[cell] = cu_0;
        cum_err[cell] = cu_1;
        cum_err2[cell] = cu_2;

        double tot_0 = cu_0;
        double tot_1 = cu_1;
        double tot_2 = cu_2;
        if (is_matched && incoming && incoming_err && incoming_err2) {
            cells_pcc_math::td_add_td(
                tot_0, tot_1, tot_2,
                incoming[cell], incoming_err[cell], incoming_err2[cell],
                tot_0, tot_1, tot_2
            );
        }
        deficit_mean[cell] = cells_pcc_math::td_div_td_rn(
            tot_0, tot_1, tot_2, vol_0, vol_1, vol_2
        );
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
// combining the k=0 mode in 3-limb (~159-bit) precision before rounding once to FP64.
__global__ void k_assemble_spectrum(
    int n_spectra, int n_modes, int is_matched,
    double inv_sqrt_vol_0, double inv_sqrt_vol_1, double inv_sqrt_vol_2,
    const double* __restrict__ delayed,
    const double* __restrict__ delayed_err,
    const double* __restrict__ delayed_err2,
    const double* __restrict__ recent,
    const double* __restrict__ recent_err,
    const double* __restrict__ recent_err2,
    const double* __restrict__ incoming,
    const double* __restrict__ incoming_err,
    const double* __restrict__ incoming_err2,
    double* __restrict__ spectrum_out
) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(n_spectra) * static_cast<size_t>(n_modes);
    if (gid >= total) return;
    const size_t s = gid / static_cast<size_t>(n_modes);
    const int k = static_cast<int>(gid - s * static_cast<size_t>(n_modes));
    if (k == 0) {
        double v_0 = 0.0, v_1 = 0.0, v_2 = 0.0;
        cells_pcc_math::td_add_td(
            delayed[gid], delayed_err[s], delayed_err2[s],
            recent[gid], recent_err[s], recent_err2[s],
            v_0, v_1, v_2
        );
        if (is_matched && incoming && incoming_err && incoming_err2) {
            double inc_0 = 0.0, inc_1 = 0.0, inc_2 = 0.0;
            cells_pcc_math::td_mul_td(
                incoming[s], incoming_err[s], incoming_err2[s],
                inv_sqrt_vol_0, inv_sqrt_vol_1, inv_sqrt_vol_2,
                inc_0, inc_1, inc_2
            );
            cells_pcc_math::td_add_td(v_0, v_1, v_2, inc_0, inc_1, inc_2, v_0, v_1, v_2);
        }
        spectrum_out[gid] = cells_pcc_math::td_to_f64_rn(v_0, v_1, v_2);
        return;
    }
    spectrum_out[gid] = delayed[gid] + recent[gid];
}

// Re-initialize cumulative uptake, k=0 delayed mass, & mean deficit from an imported spectrum.
__global__ void k_init_cum_from_spectrum(
    int n_spectra, int n_modes,
    double vol_0, double vol_1, double vol_2,
    double sqrt_vol_0, double sqrt_vol_1, double sqrt_vol_2,
    const double* __restrict__ delayed,
    double* __restrict__ delayed_mass,
    double* __restrict__ delayed_mass_err,
    double* __restrict__ delayed_mass_err2,
    double* __restrict__ cum_uptake,
    double* __restrict__ cum_err,
    double* __restrict__ cum_err2,
    double* __restrict__ deficit_mean
) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_spectra) return;
    const double m0 = delayed[static_cast<size_t>(s) * static_cast<size_t>(n_modes)];
    double cu_0 = 0.0, cu_1 = 0.0, cu_2 = 0.0;
    cells_pcc_math::td_mul_d(m0, sqrt_vol_0, sqrt_vol_1, sqrt_vol_2, cu_0, cu_1, cu_2);
    delayed_mass[s] = cu_0;
    delayed_mass_err[s] = cu_1;
    delayed_mass_err2[s] = cu_2;
    cum_uptake[s] = cu_0;
    cum_err[s] = cu_1;
    cum_err2[s] = cu_2;
    deficit_mean[s] = cells_pcc_math::td_div_td_rn(cu_0, cu_1, cu_2, vol_0, vol_1, vol_2);
}

struct PccQuadStage {
    int n_nodes = 0;
    double* d_nodes = nullptr;
    double* d_nodes_lo = nullptr;
    double self_k0_hi = 0.0;
    double self_k0_lo = 0.0;
    double band_tol = 0.0;
};

struct PccHandle {
    int device_id = 0;
    int M = 0;
    int N = 0;
    int mode = PCC_MODE_SHARED;
    int short_lag_precision = PCC_PREC_DOUBLE_DOUBLE;
    int auto_force_dd = 0;
    int nx = 0, ny = 0, nz = 0;
    int n_modes = 0;
    int n_nodes = 0;
    int n_spectra = 0;
    int step_idx = 0;
    int offer_ready = 0;

    double lx = 0.0, ly = 0.0, lz = 0.0;
    double width = 0.0;
    double c_bg_uM = 0.0;
    double short_guard_eps = 1.0e-10;
    double self_k0 = 0.0;
    double self_k0_hi = 0.0, self_k0_lo = 0.0;
    double vol_0 = 0.0, vol_1 = 0.0, vol_2 = 0.0;
    double sqrt_vol_0 = 0.0, sqrt_vol_1 = 0.0, sqrt_vol_2 = 0.0;
    double inv_sqrt_vol_0 = 0.0, inv_sqrt_vol_1 = 0.0, inv_sqrt_vol_2 = 0.0;
    double sqrt_vol_hi = 0.0, sqrt_vol_lo = 0.0;
    double inv_vol = 0.0, inv_vol_hi = 0.0, inv_vol_lo = 0.0;
    double inv_sqrt_vol_hi = 0.0, inv_sqrt_vol_lo = 0.0;

    // Constant tables on device
    double *d_freq_x = nullptr, *d_scale_x = nullptr;
    double *d_freq_y = nullptr, *d_scale_y = nullptr;
    double *d_freq_z = nullptr, *d_scale_z = nullptr;
    double *d_decay = nullptr, *d_carry = nullptr;
    double *d_nodes = nullptr, *d_nodes_lo = nullptr;

    // Working & persistent state buffers
    double *d_pos = nullptr, *d_prev = nullptr, *d_last = nullptr, *d_q = nullptr;
    double *d_ax = nullptr, *d_ay = nullptr, *d_az = nullptr;
    double *d_short = nullptr, *d_short_lo = nullptr, *d_short_abs = nullptr, *d_offer = nullptr;
    double *d_delayed = nullptr, *d_delayed_err = nullptr, *d_delayed_err2 = nullptr;
    double *d_recent = nullptr, *d_recent_err = nullptr, *d_recent_err2 = nullptr;
    double *d_delayed_mass = nullptr, *d_delayed_mass_err = nullptr, *d_delayed_mass_err2 = nullptr;
    double *d_recent_mass = nullptr, *d_recent_mass_err = nullptr, *d_recent_mass_err2 = nullptr;
    double *d_spectrum = nullptr;
    double *d_incoming = nullptr, *d_incoming_err = nullptr, *d_incoming_err2 = nullptr;
    double *d_prior_u = nullptr, *d_prior_u_err = nullptr, *d_prior_u_err2 = nullptr;
    double *d_matched_totals = nullptr;
    double *d_cum_uptake = nullptr, *d_cum_err = nullptr, *d_cum_err2 = nullptr;
    double *d_deficit_mean = nullptr;
    int *d_err_flag = nullptr;
    int *d_refine_flag = nullptr;
    int *d_refine_mask = nullptr;
    int *d_quad_flag[2] = {nullptr, nullptr};
    int *d_quad_mask[2] = {nullptr, nullptr};
    std::vector<PccQuadStage> quad_stages;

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
    const unsigned int f_blocks = static_cast<unsigned int>((mn + 127u) / 128u);

    auto launch_short_dd_tbl = [&](
        int n_nodes_cur,
        const double* d_nodes_cur,
        const double* d_nodes_lo_cur,
        double self_k0_hi_cur,
        double self_k0_lo_cur,
        const int* ref_flag,
        const int* ref_mask,
        double* short_abs_out
    ) {
        if (h->mode == PCC_MODE_SHARED) {
            k_short_lag_shared<<<static_cast<unsigned int>(mn), 32, 0, stream>>>(
                h->M, h->N, n_nodes_cur, has_prev, h->width, h->lx, h->ly, h->lz,
                d_nodes_cur, d_nodes_lo_cur, h->d_pos, h->d_prev, h->d_last,
                ref_flag, ref_mask, h->d_short, h->d_short_lo, short_abs_out
            );
        } else {
            k_short_lag_focal<<<f_blocks, 128, 0, stream>>>(
                h->M, h->N, n_nodes_cur, has_prev, h->width, h->lx, h->ly, h->lz,
                self_k0_hi_cur, self_k0_lo_cur, d_nodes_cur, d_nodes_lo_cur,
                h->d_pos, h->d_prev, h->d_last, ref_flag, ref_mask,
                h->d_short, h->d_short_lo, short_abs_out
            );
        }
    };
    auto launch_short_fp64 = [&](double* short_abs_out) {
        if (h->mode == PCC_MODE_SHARED) {
            k_short_lag_shared_fp64<<<static_cast<unsigned int>(mn), 32, 0, stream>>>(
                h->M, h->N, h->n_nodes, has_prev, h->width, h->lx, h->ly, h->lz,
                h->d_nodes, h->d_pos, h->d_prev, h->d_last, h->d_short, h->d_short_lo,
                short_abs_out
            );
        } else {
            k_short_lag_focal_fp64<<<f_blocks, 128, 0, stream>>>(
                h->M, h->N, h->n_nodes, has_prev, h->width, h->lx, h->ly, h->lz,
                h->self_k0_hi, h->self_k0_lo, h->d_nodes,
                h->d_pos, h->d_prev, h->d_last, h->d_short, h->d_short_lo,
                short_abs_out
            );
        }
    };
    auto launch_eval_offer = [&](
        int eval_mode,
        double band_tol,
        const double* short_abs_ptr,
        const int* in_flag,
        const int* in_mask,
        int* out_flag,
        int* out_mask
    ) {
        k_eval_offer<<<static_cast<unsigned int>(mn), 128, 0, stream>>>(
            h->M, h->N, h->nx, h->ny, h->nz, h->mode, eval_mode, h->c_bg_uM,
            h->short_guard_eps, band_tol,
            h->vol_0, h->vol_1, h->vol_2,
            h->d_carry, h->d_delayed,
            h->d_delayed_mass, h->d_delayed_mass_err, h->d_delayed_mass_err2,
            h->d_ax, h->d_ay, h->d_az,
            h->d_short, h->d_short_lo, short_abs_ptr,
            h->d_incoming, h->d_incoming_err, h->d_incoming_err2,
            h->d_prior_u, h->d_prior_u_err, h->d_prior_u_err2,
            in_flag, in_mask,
            d_offer_dst, h->d_err_flag, out_flag, out_mask
        );
    };

    const bool use_quad = (has_prev != 0) && !h->quad_stages.empty() &&
                          (h->short_lag_precision != PCC_PREC_FP64);
    auto run_quad_stages = [&]() -> int {
        const size_t n_stages = h->quad_stages.size();
        for (size_t s = 0; s < n_stages; ++s) {
            const int cur = static_cast<int>(s & 1u);
            const int nxt = static_cast<int>((s + 1u) & 1u);
            const bool has_next = (s + 1u) < n_stages;
            if (has_next) {
                PCC_CUDA_CHECK(cudaMemsetAsync(h->d_quad_flag[nxt], 0, sizeof(int), stream));
                PCC_CUDA_CHECK(cudaMemsetAsync(h->d_quad_mask[nxt], 0, mn * sizeof(int), stream));
            }
            const PccQuadStage& st = h->quad_stages[s];
            launch_short_dd_tbl(
                st.n_nodes, st.d_nodes, st.d_nodes_lo,
                st.self_k0_hi, st.self_k0_lo,
                h->d_quad_flag[cur], h->d_quad_mask[cur],
                has_next ? h->d_short_abs : nullptr
            );
            if (has_next) {
                launch_eval_offer(
                    PCC_EVAL_QUAD_STAGE,
                    h->quad_stages[s + 1u].band_tol,
                    h->d_short_abs,
                    h->d_quad_flag[cur], h->d_quad_mask[cur],
                    h->d_quad_flag[nxt], h->d_quad_mask[nxt]
                );
            } else {
                launch_eval_offer(
                    PCC_EVAL_FINAL, 0.0, nullptr,
                    h->d_quad_flag[cur], h->d_quad_mask[cur],
                    nullptr, nullptr
                );
            }
        }
        return 0;
    };

    if (h->short_lag_precision == PCC_PREC_DOUBLE_DOUBLE ||
        (h->short_lag_precision == PCC_PREC_AUTO && h->auto_force_dd)) {
        if (!use_quad) {
            launch_short_dd_tbl(
                h->n_nodes, h->d_nodes, h->d_nodes_lo, h->self_k0_hi, h->self_k0_lo,
                nullptr, nullptr, nullptr
            );
            launch_eval_offer(PCC_EVAL_FINAL, 0.0, nullptr, nullptr, nullptr, nullptr, nullptr);
        } else {
            PCC_CUDA_CHECK(cudaMemsetAsync(h->d_quad_flag[0], 0, sizeof(int), stream));
            launch_short_dd_tbl(
                h->n_nodes, h->d_nodes, h->d_nodes_lo, h->self_k0_hi, h->self_k0_lo,
                nullptr, nullptr, h->d_short_abs
            );
            launch_eval_offer(
                PCC_EVAL_QUAD_STAGE,
                h->quad_stages[0].band_tol,
                h->d_short_abs,
                nullptr, nullptr,
                h->d_quad_flag[0], h->d_quad_mask[0]
            );
            const int qrc = run_quad_stages();
            if (qrc != 0) return qrc;
        }
    } else if (h->short_lag_precision == PCC_PREC_FP64) {
        launch_short_fp64(nullptr);
        launch_eval_offer(PCC_EVAL_FINAL, 0.0, nullptr, nullptr, nullptr, nullptr, nullptr);
    } else {
        // AUTO: Pass 1 fast hardware FP64 (tracking short_abs);
        // Pass 2 early-exits in ~2 us when *d_refine_flag == 0, or refines ONLY
        // flagged near-zero/non-positive/cancelling cells in exact DD (followed by
        // optional near-zero cosh-1 quadrature stages on still-flagged cells).
        PCC_CUDA_CHECK(cudaMemsetAsync(h->d_refine_flag, 0, sizeof(int), stream));
        launch_short_fp64(h->d_short_abs);
        const double p1_band = use_quad ? h->quad_stages[0].band_tol : 0.0;
        launch_eval_offer(
            PCC_EVAL_AUTO_P1, p1_band, h->d_short_abs,
            nullptr, nullptr, h->d_refine_flag, h->d_refine_mask
        );
        if (!use_quad) {
            launch_short_dd_tbl(
                h->n_nodes, h->d_nodes, h->d_nodes_lo, h->self_k0_hi, h->self_k0_lo,
                h->d_refine_flag, h->d_refine_mask, nullptr
            );
            launch_eval_offer(
                PCC_EVAL_FINAL, 0.0, nullptr,
                h->d_refine_flag, h->d_refine_mask, nullptr, nullptr
            );
        } else {
            PCC_CUDA_CHECK(cudaMemsetAsync(h->d_quad_flag[0], 0, sizeof(int), stream));
            PCC_CUDA_CHECK(cudaMemsetAsync(h->d_quad_mask[0], 0, mn * sizeof(int), stream));
            launch_short_dd_tbl(
                h->n_nodes, h->d_nodes, h->d_nodes_lo, h->self_k0_hi, h->self_k0_lo,
                h->d_refine_flag, h->d_refine_mask, h->d_short_abs
            );
            launch_eval_offer(
                PCC_EVAL_QUAD_STAGE,
                h->quad_stages[0].band_tol,
                h->d_short_abs,
                h->d_refine_flag, h->d_refine_mask,
                h->d_quad_flag[0], h->d_quad_mask[0]
            );
            const int qrc = run_quad_stages();
            if (qrc != 0) return qrc;
        }
    }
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
            h->d_incoming, h->d_incoming_err, h->d_incoming_err2,
            h->d_prior_u, h->d_prior_u_err, h->d_prior_u_err2
        );
    }

    const unsigned int blocks = static_cast<unsigned int>((total_modes + 255u) / 256u);
    if (h->mode == PCC_MODE_SHARED) {
        k_take_shared<<<blocks, 256, 0, stream>>>(
            h->M, h->N, h->nx, h->ny, h->nz, has_prev,
            h->vol_0, h->vol_1, h->vol_2,
            h->inv_sqrt_vol_0, h->inv_sqrt_vol_1, h->inv_sqrt_vol_2,
            h->d_decay, h->d_carry, h->d_ax, h->d_ay, h->d_az,
            h->d_q, h->d_delayed, h->d_delayed_err, h->d_delayed_err2,
            h->d_recent, h->d_recent_err, h->d_recent_err2,
            h->d_delayed_mass, h->d_delayed_mass_err, h->d_delayed_mass_err2,
            h->d_recent_mass, h->d_recent_mass_err, h->d_recent_mass_err2,
            h->d_cum_uptake, h->d_cum_err, h->d_cum_err2, h->d_deficit_mean
        );
    } else {
        const int is_matched = (h->mode == PCC_MODE_FOCAL_MATCHED) ? 1 : 0;
        k_take_focal<<<blocks, 256, 0, stream>>>(
            h->M, h->N, h->nx, h->ny, h->nz, has_prev, is_matched,
            h->vol_0, h->vol_1, h->vol_2,
            h->inv_sqrt_vol_0, h->inv_sqrt_vol_1, h->inv_sqrt_vol_2,
            h->d_decay, h->d_carry, h->d_ax, h->d_ay, h->d_az,
            h->d_q, h->d_incoming, h->d_incoming_err, h->d_incoming_err2,
            h->d_delayed, h->d_delayed_err, h->d_delayed_err2,
            h->d_recent, h->d_recent_err, h->d_recent_err2,
            h->d_delayed_mass, h->d_delayed_mass_err, h->d_delayed_mass_err2,
            h->d_recent_mass, h->d_recent_mass_err, h->d_recent_mass_err2,
            h->d_cum_uptake, h->d_cum_err, h->d_cum_err2, h->d_deficit_mean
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
    int short_lag_precision,
    int nx, int ny, int nz,
    int n_nodes,
    double lx, double ly, double lz,
    double width, double c_bg_uM, double self_k0,
    const double* h_freq_x, const double* h_scale_x,
    const double* h_freq_y, const double* h_scale_y,
    const double* h_freq_z, const double* h_scale_z,
    const double* h_decay, const double* h_carry,
    const double* h_nodes,
    const double* h_nodes_lo, // [n_nodes * 3] nullable (low words for b, w_lag0, w_lag1)
    void** handle_out
) {
    if (!handle_out) return PCC_ERR_INVALID_ARG;
    *handle_out = nullptr;
    if (mode < PCC_MODE_SHARED || mode > PCC_MODE_FOCAL_MATCHED) return PCC_ERR_INVALID_MODE;
    if (short_lag_precision < PCC_PREC_DOUBLE_DOUBLE || short_lag_precision > PCC_PREC_FP64) {
        return PCC_ERR_INVALID_ARG;
    }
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
    if (!host_all_finite(h_nodes, static_cast<size_t>(n_nodes) * 3u) ||
        (h_nodes_lo && !host_all_finite(h_nodes_lo, static_cast<size_t>(n_nodes) * 3u))) {
        return PCC_ERR_NONFINITE_INPUT;
    }

    PCC_CUDA_CHECK(cudaSetDevice(device_id));

    auto* h = new PccHandle();
    h->device_id = device_id;
    h->M = M;
    h->N = N;
    h->mode = mode;
    h->short_lag_precision = short_lag_precision;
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
    double b_max_nodes = 0.0;
    for (int i = 0; i < n_nodes; ++i) {
        const double bi = std::fabs(h_nodes[3 * i]);
        if (bi > b_max_nodes) b_max_nodes = bi;
    }
    const double bw_ratio = b_max_nodes / width;
    const double scaled_eps = 1.0e-12 * bw_ratio * bw_ratio;
    h->short_guard_eps = (scaled_eps > 1.0e-10) ? scaled_eps : 1.0e-10;
    h->auto_force_dd = (!std::isfinite(h->short_guard_eps) || h->short_guard_eps >= 0.1) ? 1 : 0;
    if (mode != PCC_MODE_SHARED) {
        cells_pcc_math::eval_short_pair_lag0_dd(
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            width, lx, ly, lz, n_nodes, h_nodes, h_nodes_lo,
            h->self_k0_hi, h->self_k0_lo
        );
    } else {
        h->self_k0_hi = 0.0;
        h->self_k0_lo = 0.0;
    }

    double xy_hi = 0.0, xy_lo = 0.0, vol_hi = 0.0, vol_lo = 0.0;
    cells_pcc_math::two_prod(lx, ly, xy_hi, xy_lo);
    double p0 = 0.0, e0 = 0.0, p1 = 0.0, e1 = 0.0;
    cells_pcc_math::two_prod(xy_hi, lz, p0, e0);
    cells_pcc_math::two_prod(xy_lo, lz, p1, e1);
    cells_pcc_math::td_renorm4(p0, e0, p1, e1, h->vol_0, h->vol_1, h->vol_2);
    cells_pcc_math::td_sqrt(
        h->vol_0, h->vol_1, h->vol_2, h->sqrt_vol_0, h->sqrt_vol_1, h->sqrt_vol_2
    );
    cells_pcc_math::td_inv(
        h->sqrt_vol_0, h->sqrt_vol_1, h->sqrt_vol_2,
        h->inv_sqrt_vol_0, h->inv_sqrt_vol_1, h->inv_sqrt_vol_2
    );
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
    h->d_nodes_lo = dalloc_f64(static_cast<size_t>(n_nodes) * 3u);

    h->d_pos = dalloc_f64(mn * 3u);
    h->d_prev = dalloc_f64(mn * 3u);
    h->d_last = dalloc_f64(mn);
    h->d_q = dalloc_f64(mn);
    h->d_ax = dalloc_f64(mn * static_cast<size_t>(nx));
    h->d_ay = dalloc_f64(mn * static_cast<size_t>(ny));
    h->d_az = dalloc_f64(mn * static_cast<size_t>(nz));
    h->d_short = dalloc_f64(mn);
    h->d_short_lo = dalloc_f64(mn);
    h->d_offer = dalloc_f64(mn);
    h->d_delayed = dalloc_f64(n_spec_total);
    h->d_delayed_err = dalloc_f64(h->n_spectra);
    h->d_delayed_err2 = dalloc_f64(h->n_spectra);
    h->d_recent = dalloc_f64(n_spec_total);
    h->d_recent_err = dalloc_f64(h->n_spectra);
    h->d_recent_err2 = dalloc_f64(h->n_spectra);
    h->d_delayed_mass = dalloc_f64(h->n_spectra);
    h->d_delayed_mass_err = dalloc_f64(h->n_spectra);
    h->d_delayed_mass_err2 = dalloc_f64(h->n_spectra);
    h->d_recent_mass = dalloc_f64(h->n_spectra);
    h->d_recent_mass_err = dalloc_f64(h->n_spectra);
    h->d_recent_mass_err2 = dalloc_f64(h->n_spectra);
    h->d_spectrum = dalloc_f64(n_spec_total);
    h->d_cum_uptake = dalloc_f64(h->n_spectra);
    h->d_cum_err = dalloc_f64(h->n_spectra);
    h->d_cum_err2 = dalloc_f64(h->n_spectra);
    h->d_deficit_mean = dalloc_f64(h->n_spectra);
    h->d_err_flag = dalloc_i32(1);
    if (short_lag_precision == PCC_PREC_AUTO && !h->auto_force_dd) {
        h->d_refine_flag = dalloc_i32(1);
        h->d_refine_mask = dalloc_i32(mn);
        h->d_short_abs = dalloc_f64(mn);
        if (!h->d_refine_flag || !h->d_refine_mask || !h->d_short_abs) {
            return fail(-1002);
        }
    }

    if (mode == PCC_MODE_FOCAL_MATCHED) {
        h->d_incoming = dalloc_f64(mn);
        h->d_incoming_err = dalloc_f64(mn);
        h->d_incoming_err2 = dalloc_f64(mn);
        h->d_prior_u = dalloc_f64(mn);
        h->d_prior_u_err = dalloc_f64(mn);
        h->d_prior_u_err2 = dalloc_f64(mn);
        h->d_matched_totals = dalloc_f64(M);
        if (!h->d_incoming || !h->d_incoming_err || !h->d_incoming_err2 ||
            !h->d_prior_u || !h->d_prior_u_err || !h->d_prior_u_err2 || !h->d_matched_totals) {
            return fail(-1002);
        }
    }

    if (!h->d_freq_x || !h->d_scale_x || !h->d_freq_y || !h->d_scale_y ||
        !h->d_freq_z || !h->d_scale_z || !h->d_decay || !h->d_carry ||
        !h->d_nodes || !h->d_nodes_lo ||
        !h->d_pos || !h->d_prev || !h->d_last || !h->d_q ||
        !h->d_ax || !h->d_ay || !h->d_az || !h->d_short || !h->d_short_lo || !h->d_offer ||
        !h->d_delayed || !h->d_delayed_err || !h->d_delayed_err2 ||
        !h->d_recent || !h->d_recent_err || !h->d_recent_err2 ||
        !h->d_delayed_mass || !h->d_delayed_mass_err || !h->d_delayed_mass_err2 ||
        !h->d_recent_mass || !h->d_recent_mass_err || !h->d_recent_mass_err2 ||
        !h->d_spectrum ||
        !h->d_cum_uptake || !h->d_cum_err || !h->d_cum_err2 || !h->d_deficit_mean || !h->d_err_flag) {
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
        (h_nodes_lo
            ? cudaMemcpyAsync(h->d_nodes_lo, h_nodes_lo, static_cast<size_t>(n_nodes) * 3u * sizeof(double), cudaMemcpyHostToDevice, h->stream)
            : cudaMemsetAsync(h->d_nodes_lo, 0, static_cast<size_t>(n_nodes) * 3u * sizeof(double), h->stream)) != cudaSuccess ||
        cudaMemsetAsync(h->d_prev, 0, mn * 3u * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_last, 0, mn * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_delayed, 0, n_spec_total * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_delayed_err, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_delayed_err2, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_recent, 0, n_spec_total * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_recent_err, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_recent_err2, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_delayed_mass, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_delayed_mass_err, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_delayed_mass_err2, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_recent_mass, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_recent_mass_err, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_recent_mass_err2, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_cum_uptake, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_cum_err, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_cum_err2, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_deficit_mean, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream) != cudaSuccess ||
        cudaMemsetAsync(h->d_err_flag, 0, sizeof(int), h->stream) != cudaSuccess) {
        return fail(-1003);
    }
    if (mode == PCC_MODE_FOCAL_MATCHED) {
        if (cudaMemsetAsync(h->d_incoming, 0, mn * sizeof(double), h->stream) != cudaSuccess ||
            cudaMemsetAsync(h->d_incoming_err, 0, mn * sizeof(double), h->stream) != cudaSuccess ||
            cudaMemsetAsync(h->d_incoming_err2, 0, mn * sizeof(double), h->stream) != cudaSuccess ||
            cudaMemsetAsync(h->d_prior_u, 0, mn * sizeof(double), h->stream) != cudaSuccess ||
            cudaMemsetAsync(h->d_prior_u_err, 0, mn * sizeof(double), h->stream) != cudaSuccess ||
            cudaMemsetAsync(h->d_prior_u_err2, 0, mn * sizeof(double), h->stream) != cudaSuccess) {
            return fail(-1003);
        }
    }
    if (cudaStreamSynchronize(h->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return fail(-1004);
    }

    *handle_out = static_cast<void*>(h);
    return 0;
}

int cells_pcc_add_quad_refine_stage(
    void* handle,
    int n_nodes,
    const double* h_nodes,    // [n_nodes * 3]
    const double* h_nodes_lo, // [n_nodes * 3] nullable
    double band_tol
) {
    if (!handle || n_nodes <= 0 || !h_nodes) return PCC_ERR_INVALID_ARG;
    if (!(std::isfinite(band_tol) && band_tol > 0.0)) return PCC_ERR_INVALID_ARG;
    const size_t n_vals = static_cast<size_t>(n_nodes) * 3u;
    if (!host_all_finite(h_nodes, n_vals) || (h_nodes_lo && !host_all_finite(h_nodes_lo, n_vals))) {
        return PCC_ERR_NONFINITE_INPUT;
    }
    auto* h = static_cast<PccHandle*>(handle);
    PCC_CUDA_CHECK(cudaSetDevice(h->device_id));
    {
        const int w_rc = pcc_wait_for_prev_stream(h, h->stream);
        if (w_rc != 0) return w_rc;
    }
    const size_t mn = static_cast<size_t>(h->M) * static_cast<size_t>(h->N);
    auto dalloc_f64 = [&](size_t count) -> double* {
        double* p = nullptr;
        if (cudaMalloc(&p, count * sizeof(double)) != cudaSuccess) return nullptr;
        h->allocs.push_back(p);
        return p;
    };
    auto dalloc_i32 = [&](size_t count) -> int* {
        int* p = nullptr;
        if (cudaMalloc(&p, count * sizeof(int)) != cudaSuccess) return nullptr;
        h->allocs.push_back(p);
        return p;
    };
    if (!h->d_short_abs) {
        h->d_short_abs = dalloc_f64(mn);
        if (!h->d_short_abs) return -1002;
    }
    for (int k = 0; k < 2; ++k) {
        if (!h->d_quad_flag[k]) {
            h->d_quad_flag[k] = dalloc_i32(1);
            if (!h->d_quad_flag[k]) return -1002;
        }
        if (!h->d_quad_mask[k]) {
            h->d_quad_mask[k] = dalloc_i32(mn);
            if (!h->d_quad_mask[k]) return -1002;
        }
    }
    double* d_nodes_r = dalloc_f64(n_vals);
    double* d_nodes_lo_r = dalloc_f64(n_vals);
    if (!d_nodes_r || !d_nodes_lo_r) return -1002;
    PCC_CUDA_CHECK(cudaMemcpyAsync(
        d_nodes_r, h_nodes, n_vals * sizeof(double), cudaMemcpyHostToDevice, h->stream
    ));
    if (h_nodes_lo) {
        PCC_CUDA_CHECK(cudaMemcpyAsync(
            d_nodes_lo_r, h_nodes_lo, n_vals * sizeof(double), cudaMemcpyHostToDevice, h->stream
        ));
    } else {
        PCC_CUDA_CHECK(cudaMemsetAsync(d_nodes_lo_r, 0, n_vals * sizeof(double), h->stream));
    }
    double k0_hi = 0.0, k0_lo = 0.0;
    if (h->mode != PCC_MODE_SHARED) {
        cells_pcc_math::eval_short_pair_lag0_dd(
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            h->width, h->lx, h->ly, h->lz, n_nodes, h_nodes, h_nodes_lo,
            k0_hi, k0_lo
        );
    }
    PCC_CUDA_CHECK(cudaStreamSynchronize(h->stream));
    pcc_mark_stream_work(h, h->stream, true);
    PccQuadStage st{};
    st.n_nodes = n_nodes;
    st.d_nodes = d_nodes_r;
    st.d_nodes_lo = d_nodes_lo_r;
    st.self_k0_hi = k0_hi;
    st.self_k0_lo = k0_lo;
    st.band_tol = band_tol;
    h->quad_stages.push_back(st);
    return 0;
}

int cells_pcc_offer(
    void* handle,
    const double* h_pos,       // [M * N * 3]
    double* h_offer_out        // [M * N]
) {
    if (!handle) return PCC_ERR_INVALID_ARG;
    auto* h = static_cast<PccHandle*>(handle);
    h->offer_ready = 0;
    if (!h_pos || !h_offer_out) return PCC_ERR_INVALID_ARG;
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
    if (!handle) return PCC_ERR_INVALID_ARG;
    auto* h = static_cast<PccHandle*>(handle);
    h->offer_ready = 0;
    if (!d_pos || !d_offer_out) return PCC_ERR_INVALID_ARG;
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
        h->inv_sqrt_vol_0, h->inv_sqrt_vol_1, h->inv_sqrt_vol_2,
        h->d_delayed, h->d_delayed_err, h->d_delayed_err2,
        h->d_recent, h->d_recent_err, h->d_recent_err2,
        h->d_incoming, h->d_incoming_err, h->d_incoming_err2,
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
    PCC_CUDA_CHECK(cudaMemsetAsync(
        h->d_delayed_err2, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream
    ));
    PCC_CUDA_CHECK(cudaMemsetAsync(h->d_recent, 0, total * sizeof(double), h->stream));
    PCC_CUDA_CHECK(cudaMemsetAsync(
        h->d_recent_err, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream
    ));
    PCC_CUDA_CHECK(cudaMemsetAsync(
        h->d_recent_err2, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream
    ));
    PCC_CUDA_CHECK(cudaMemsetAsync(
        h->d_recent_mass, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream
    ));
    PCC_CUDA_CHECK(cudaMemsetAsync(
        h->d_recent_mass_err, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream
    ));
    PCC_CUDA_CHECK(cudaMemsetAsync(
        h->d_recent_mass_err2, 0, static_cast<size_t>(h->n_spectra) * sizeof(double), h->stream
    ));
    PCC_CUDA_CHECK(cudaMemsetAsync(h->d_prev, 0, mn * 3u * sizeof(double), h->stream));
    PCC_CUDA_CHECK(cudaMemsetAsync(h->d_last, 0, mn * sizeof(double), h->stream));
    PCC_CUDA_CHECK(cudaMemsetAsync(h->d_err_flag, 0, sizeof(int), h->stream));
    if (h->mode == PCC_MODE_FOCAL_MATCHED) {
        PCC_CUDA_CHECK(cudaMemsetAsync(h->d_incoming, 0, mn * sizeof(double), h->stream));
        PCC_CUDA_CHECK(cudaMemsetAsync(h->d_incoming_err, 0, mn * sizeof(double), h->stream));
        PCC_CUDA_CHECK(cudaMemsetAsync(h->d_incoming_err2, 0, mn * sizeof(double), h->stream));
        PCC_CUDA_CHECK(cudaMemsetAsync(h->d_prior_u, 0, mn * sizeof(double), h->stream));
        PCC_CUDA_CHECK(cudaMemsetAsync(h->d_prior_u_err, 0, mn * sizeof(double), h->stream));
        PCC_CUDA_CHECK(cudaMemsetAsync(h->d_prior_u_err2, 0, mn * sizeof(double), h->stream));
    }

    const unsigned int s_blocks = static_cast<unsigned int>((h->n_spectra + 127) / 128);
    k_init_cum_from_spectrum<<<s_blocks, 128, 0, h->stream>>>(
        h->n_spectra, h->n_modes,
        h->vol_0, h->vol_1, h->vol_2,
        h->sqrt_vol_0, h->sqrt_vol_1, h->sqrt_vol_2,
        h->d_delayed,
        h->d_delayed_mass, h->d_delayed_mass_err, h->d_delayed_mass_err2,
        h->d_cum_uptake, h->d_cum_err, h->d_cum_err2, h->d_deficit_mean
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
