// Hook B: Optional 5-shaft rigid/viscoelastic Stokes-pivot hydrodynamics,
// register-resident 5x5 Cholesky-damped interior Newton solver, SO(3) Rodrigues
// rigid-body kinematics, and geodesic tangent parallel transport.
//
// All device code compiles out completely via `if constexpr (HAS_STOKES_PIVOT)`
// when disabled (0 extra registers, 0 extra constant-table references).
#pragma once

#include "common.cuh"

#if defined(__CUDA_ARCH__)
#define CELLS_PIVOT_UNROLL _Pragma("unroll")
#else
#define CELLS_PIVOT_UNROLL
#endif

// Backward-compatible fallback defaults for Stage 3 compile-time constants
// when a header is rendered without PIVOT_COUPLING_MODE,
// PIVOT_HAS_BODY_ROLL_RATIO, or c_pivot_body_roll_ratio. Unqualified lookup
// inside `cells_cuda_fused::detail` finds any `cells_cuda_fused::*` constant
// emitted in `fused_graph.cuh` first and falls back here only when absent.
namespace cells_cuda_fused_pivot_defaults {
#ifndef PIVOT_COUPLING_MODE
[[maybe_unused]] inline constexpr int PIVOT_COUPLING_MODE = 0;
#endif
#ifndef PIVOT_HAS_BODY_ROLL_RATIO
[[maybe_unused]] inline constexpr int PIVOT_HAS_BODY_ROLL_RATIO = 0;
#endif
#ifndef c_pivot_body_roll_ratio
[[maybe_unused]] inline constexpr double c_pivot_body_roll_ratio[1] = {1.0};
#endif
} // namespace cells_cuda_fused_pivot_defaults

namespace cells_cuda_fused {

// ---------------------------------------------------------------------------
// Compile-time configuration & constant-table shape verification
// ---------------------------------------------------------------------------

namespace detail {

template <typename T> struct is_pivot_R_shape { static constexpr bool value = false; };
template <> struct is_pivot_R_shape<double[32][5][5]> { static constexpr bool value = true; };
template <> struct is_pivot_R_shape<const double[32][5][5]> { static constexpr bool value = true; };

template <typename T> struct is_pivot_body_shape { static constexpr bool value = false; };
template <> struct is_pivot_body_shape<double[32][2][5]> { static constexpr bool value = true; };
template <> struct is_pivot_body_shape<const double[32][2][5]> { static constexpr bool value = true; };

template <typename T> struct is_pivot_link_shape { static constexpr bool value = false; };
template <> struct is_pivot_link_shape<double[32][5]> { static constexpr bool value = true; };
template <> struct is_pivot_link_shape<const double[32][5]> { static constexpr bool value = true; };

template <typename T> struct is_pivot_ratio_shape { static constexpr bool value = false; };
template <> struct is_pivot_ratio_shape<double[32]> { static constexpr bool value = true; };
template <> struct is_pivot_ratio_shape<const double[32]> { static constexpr bool value = true; };

template <typename T> struct is_pivot_axis_shape { static constexpr bool value = false; };
template <> struct is_pivot_axis_shape<double[5][2]> { static constexpr bool value = true; };
template <> struct is_pivot_axis_shape<const double[5][2]> { static constexpr bool value = true; };

template <typename T> struct is_pivot_drag_shape { static constexpr bool value = false; };
template <> struct is_pivot_drag_shape<double[2]> { static constexpr bool value = true; };
template <> struct is_pivot_drag_shape<const double[2]> { static constexpr bool value = true; };

constexpr int resolve_pivot_coupling_mode() {
    using namespace ::cells_cuda_fused_pivot_defaults;
    return PIVOT_COUPLING_MODE;
}

constexpr int resolve_pivot_has_body_roll_ratio() {
    using namespace ::cells_cuda_fused_pivot_defaults;
    return PIVOT_HAS_BODY_ROLL_RATIO;
}

constexpr bool resolve_pivot_body_roll_ratio_shape() {
    using namespace ::cells_cuda_fused_pivot_defaults;
    return is_pivot_ratio_shape<decltype(c_pivot_body_roll_ratio)>::value;
}

constexpr int PIVOT_COUPLING_MODE_VAL = resolve_pivot_coupling_mode();
constexpr int PIVOT_HAS_BODY_ROLL_RATIO_VAL = resolve_pivot_has_body_roll_ratio();
constexpr bool PIVOT_BODY_ROLL_RATIO_SHAPE_OK = resolve_pivot_body_roll_ratio_shape();

// Overloaded constant-table accessors allow disabled graphs to emit `[1]`
// sentinels while keeping exact compile-time indexing when HAS_STOKES_PIVOT == 1.
__device__ __forceinline__ double load_pivot_R(
    const double (&arr)[32][5][5], int mask, int i, int k
) {
    return arr[mask][i][k];
}
template <typename Sentinel>
__device__ __forceinline__ double load_pivot_R(const Sentinel &, int, int, int) {
    return 0.0;
}

__device__ __forceinline__ double load_pivot_body(
    const double (&arr)[32][2][5], int mask, int r, int i
) {
    return arr[mask][r][i];
}
template <typename Sentinel>
__device__ __forceinline__ double load_pivot_body(const Sentinel &, int, int, int) {
    return 0.0;
}

__device__ __forceinline__ double load_pivot_link(
    const double (&arr)[32][5], int mask, int i
) {
    return arr[mask][i];
}
template <typename Sentinel>
__device__ __forceinline__ double load_pivot_link(const Sentinel &, int, int) {
    return 0.0;
}

__device__ __forceinline__ double load_pivot_ratio(const double (&arr)[32], int mask) {
    return arr[mask];
}
template <typename Sentinel>
__device__ __forceinline__ double load_pivot_ratio(const Sentinel &, int) {
    return 0.0;
}

__device__ __forceinline__ double load_pivot_axis(const double (&arr)[5][2], int i, int a) {
    return arr[i][a];
}
template <typename Sentinel>
__device__ __forceinline__ double load_pivot_axis(const Sentinel &, int, int) {
    return 0.0;
}

__device__ __forceinline__ double load_pivot_drag(const double (&arr)[2], int a) {
    return arr[a];
}
template <typename Sentinel>
__device__ __forceinline__ double load_pivot_drag(const Sentinel &, int) {
    return 0.0;
}

__device__ __forceinline__ double load_pivot_body_roll_ratio_arr(
    const double (&arr)[32], int mask
) {
    return arr[mask];
}
template <typename Sentinel>
__device__ __forceinline__ double load_pivot_body_roll_ratio_arr(const Sentinel &, int) {
    return 1.0;
}

template <int HasRollRatio>
__device__ __forceinline__ double load_pivot_body_roll_ratio_impl(int mask) {
    if constexpr (HasRollRatio != 0) {
        using namespace ::cells_cuda_fused_pivot_defaults;
        return load_pivot_body_roll_ratio_arr(c_pivot_body_roll_ratio, mask);
    } else {
        (void)mask;
        return 1.0;
    }
}

__device__ __forceinline__ double load_pivot_body_roll_ratio(int mask) {
    return load_pivot_body_roll_ratio_impl<PIVOT_HAS_BODY_ROLL_RATIO_VAL>(mask);
}

__device__ __forceinline__ int pivot_popcount5(int mask) {
    int n = 0;
    CELLS_PIVOT_UNROLL
    for (int i = 0; i < 5; ++i) {
        n += (mask >> i) & 1;
    }
    return n;
}

__device__ __forceinline__ bool pivot_isfinite(double v) {
    using std::isfinite;
    return isfinite(v);
}

// Effective viscoelastic relaxation stiffness k (s^-1) in mask_averaged mode.
// Returns 0.0 when tau <= 0.0 (rigid limit); otherwise viscoelastic_stiffness
// if > 0.0, else 0.75 / tau.
__device__ __forceinline__ double pivot_mask_averaged_stiffness() {
    if constexpr (HAS_STOKES_PIVOT != 0) {
        if (pivot_visco_tau_s <= 0.0) {
            return 0.0;
        }
        if (pivot_visco_stiffness > 0.0) {
            return pivot_visco_stiffness;
        }
        return 0.75 / pivot_visco_tau_s;
    } else {
        return 0.0;
    }
}

// Effective viscoelastic hinge stiffness K_eff (in kB*T units).
// - direct mode: viscoelastic_stiffness * pivot_drag[1] (0.0 in rigid mode)
// - mask_averaged mode: pivot_drag[0] * k (0.0 when tau <= 0.0)
__device__ __forceinline__ double pivot_effective_hinge_stiffness() {
    if constexpr (HAS_STOKES_PIVOT != 0) {
        if constexpr (PIVOT_COUPLING_MODE_VAL == 1) {
            const double s_perp = load_pivot_drag(c_pivot_drag, 0);
            const double k_ma = pivot_mask_averaged_stiffness();
            if (pivot_visco_tau_s <= 0.0 || k_ma <= 0.0 || s_perp <= 0.0) {
                return 0.0;
            }
            return s_perp * k_ma;
        } else {
            const double scale = load_pivot_drag(c_pivot_drag, 1);
            if (pivot_visco_tau_s <= 0.0 || pivot_visco_stiffness <= 0.0 || scale <= 0.0) {
                return 0.0;
            }
            return pivot_visco_stiffness * scale;
        }
    } else {
        return 0.0;
    }
}

// Exact small-angle Taylor series for theta < 1e-6:
//   sinc(theta) = sin(theta) / theta
//   cosc(theta) = (1 - cos(theta)) / theta^2
//   c2(theta)   = (theta - sin(theta)) / theta^3
__device__ __forceinline__ void rodrigues_coeffs(
    double theta, double &sinc, double &cosc, double &c2
) {
    if (theta < 1.0e-6) {
        const double t2 = theta * theta;
        const double t4 = t2 * t2;
        sinc = 1.0 - t2 * (1.0 / 6.0) + t4 * (1.0 / 120.0);
        cosc = 0.5 - t2 * (1.0 / 24.0) + t4 * (1.0 / 720.0);
        c2 = (1.0 / 6.0) - t2 * (1.0 / 120.0) + t4 * (1.0 / 5040.0);
        return;
    }
    const double inv_t = 1.0 / theta;
    const double inv_t2 = inv_t * inv_t;
    const double sin_t = sin(theta);
    const double cos_t = cos(theta);
    sinc = sin_t * inv_t;
    cosc = (1.0 - cos_t) * inv_t2;
    c2 = (theta - sin_t) * inv_t2 * inv_t;
}

__device__ __forceinline__ Vec3 rodrigues_rotate(Vec3 phi, Vec3 v) {
    const double theta = sqrt(dot3(phi, phi));
    double sinc, cosc, c2;
    rodrigues_coeffs(theta, sinc, cosc, c2);
    (void)c2;
    const Vec3 pxv = cross3(phi, v);
    const Vec3 pxpxv = cross3(phi, pxv);
    return {{
        v[0] + sinc * pxv[0] + cosc * pxpxv[0],
        v[1] + sinc * pxv[1] + cosc * pxpxv[1],
        v[2] + sinc * pxv[2] + cosc * pxpxv[2]
    }};
}

__device__ __forceinline__ void orthonormalize_ht(
    Vec3 h, Vec3 tangent, Vec3 &e0, Vec3 &e1
) {
    const double inv_hn = 1.0 / sqrt(dot3(h, h));
    e0 = {{h[0] * inv_hn, h[1] * inv_hn, h[2] * inv_hn}};
    const double proj = dot3(tangent, e0);
    const Vec3 t_proj = {{
        tangent[0] - proj * e0[0],
        tangent[1] - proj * e0[1],
        tangent[2] - proj * e0[2]
    }};
    const double inv_tn = 1.0 / sqrt(dot3(t_proj, t_proj));
    e1 = {{t_proj[0] * inv_tn, t_proj[1] * inv_tn, t_proj[2] * inv_tn}};
}

__device__ __forceinline__ void orthonormalize_frame(
    Vec3 h, Vec3 tangent, Vec3 &e0, Vec3 &e1, Vec3 &e2
) {
    orthonormalize_ht(h, tangent, e0, e1);
    e2 = cross3(e0, e1);
}

} // namespace detail

static_assert(HAS_STOKES_PIVOT == 0 || HAS_STOKES_PIVOT == 1,
              "HAS_STOKES_PIVOT must be 0 or 1");
static_assert(HAS_STOKES_PIVOT == 0 || N_SHAFTS == 5,
              "Hook B Stokes-pivot hydrodynamics requires N_SHAFTS == 5");
static_assert(HAS_STOKES_PIVOT == 0 || detail::is_pivot_R_shape<decltype(c_pivot_R)>::value,
              "HAS_STOKES_PIVOT == 1 requires c_pivot_R[32][5][5]");
static_assert(HAS_STOKES_PIVOT == 0 || detail::is_pivot_body_shape<decltype(c_pivot_body)>::value,
              "HAS_STOKES_PIVOT == 1 requires c_pivot_body[32][2][5]");
static_assert(HAS_STOKES_PIVOT == 0 || detail::is_pivot_link_shape<decltype(c_pivot_link)>::value,
              "HAS_STOKES_PIVOT == 1 requires c_pivot_link[32][5]");
static_assert(HAS_STOKES_PIVOT == 0 || detail::is_pivot_ratio_shape<decltype(c_pivot_ratio)>::value,
              "HAS_STOKES_PIVOT == 1 requires c_pivot_ratio[32]");
static_assert(HAS_STOKES_PIVOT == 0 || detail::is_pivot_axis_shape<decltype(c_pivot_axis)>::value,
              "HAS_STOKES_PIVOT == 1 requires c_pivot_axis[5][2]");
static_assert(HAS_STOKES_PIVOT == 0 || detail::is_pivot_drag_shape<decltype(c_pivot_drag)>::value,
              "HAS_STOKES_PIVOT == 1 requires c_pivot_drag[2]");
static_assert(detail::PIVOT_COUPLING_MODE_VAL == 0 || detail::PIVOT_COUPLING_MODE_VAL == 1,
              "PIVOT_COUPLING_MODE must be 0 (direct) or 1 (mask_averaged)");
static_assert(detail::PIVOT_HAS_BODY_ROLL_RATIO_VAL == 0 || detail::PIVOT_HAS_BODY_ROLL_RATIO_VAL == 1,
              "PIVOT_HAS_BODY_ROLL_RATIO must be 0 or 1");
static_assert(HAS_STOKES_PIVOT == 0 || detail::PIVOT_HAS_BODY_ROLL_RATIO_VAL == 0 ||
                  detail::PIVOT_BODY_ROLL_RATIO_SHAPE_OK,
              "PIVOT_HAS_BODY_ROLL_RATIO == 1 requires c_pivot_body_roll_ratio[32]");

// ---------------------------------------------------------------------------
// ABI Struct: Instantaneous 5-shaft Stokes-pivot operating point
// ---------------------------------------------------------------------------

struct PivotPoint {
    double j[5];
    double speed;
    double spin;
    double roll_rate;
    double rate_perp[2];
    double abs_omega[5];
    double rel_omega[5];
    double shaft_current_mM_s;
    double delivered_work_pJ_s;
    double motor_heat_pJ_s;
    double fluid_viscous_pJ_s;
    double hinge_heat_pJ_s;
    double storage_pJ;
    double shape_target[2];
    double shape_rate[2];
    double max_residual;
    int newton_iters;
};

// ---------------------------------------------------------------------------
// 5x5 Resistance System Assembly (matches hooks.py::assemble_stokes_pivot_system)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void assemble_stokes_pivot_system(
    int mask, const double shape[2], double M[5][5], double bias_work[5],
    double dt = 0.0
) {
    if constexpr (HAS_STOKES_PIVOT != 0) {
        if (mask < 0 || mask >= 32) {
            CELLS_PIVOT_UNROLL
            for (int i = 0; i < 5; ++i) {
                bias_work[i] = 0.0;
                CELLS_PIVOT_UNROLL
                for (int k = 0; k < 5; ++k) M[i][k] = 0.0;
            }
            return;
        }
        const double ratio = detail::load_pivot_ratio(c_pivot_ratio, mask);
        if constexpr (detail::PIVOT_COUPLING_MODE_VAL == 1) {
            double c0[5];
            double c1[5];
            CELLS_PIVOT_UNROLL
            for (int i = 0; i < 5; ++i) {
                if ((mask >> i) & 1) {
                    const double gain = ratio * detail::load_pivot_link(c_pivot_link, mask, i);
                    c0[i] = gain * detail::load_pivot_axis(c_pivot_axis, i, 0);
                    c1[i] = gain * detail::load_pivot_axis(c_pivot_axis, i, 1);
                } else {
                    c0[i] = 0.0;
                    c1[i] = 0.0;
                }
            }

            const double s_perp = detail::load_pivot_drag(c_pivot_drag, 0);
            const int n_act = detail::pivot_popcount5(mask);
            const double w = 1.0 / static_cast<double>(n_act > 0 ? n_act : 1);
            const double z = 1.0 + w * static_cast<double>(n_act);
            const double tau = pivot_visco_tau_s;
            const double k_ma = detail::pivot_mask_averaged_stiffness();

            double d_v = 0.0;
            if (tau > 0.0) {
                d_v = 1.0 / (4.0 * z - 1.0 + 2.0 * z * k_ma * dt);
                const double o0 = -2.0 * k_ma * d_v * shape[0];
                const double o1 = -2.0 * k_ma * d_v * shape[1];
                CELLS_PIVOT_UNROLL
                for (int i = 0; i < 5; ++i) {
                    bias_work[i] = -s_perp * w * (c0[i] * o0 + c1[i] * o1);
                }
            } else {
                CELLS_PIVOT_UNROLL
                for (int i = 0; i < 5; ++i) {
                    bias_work[i] = 0.0;
                }
            }
            const double alpha = (1.0 + d_v) / z;

            CELLS_PIVOT_UNROLL
            for (int i = 0; i < 5; ++i) {
                const double ci0 = c0[i];
                const double ci1 = c1[i];
                CELLS_PIVOT_UNROLL
                for (int k = 0; k < 5; ++k) {
                    const double cc = ci0 * c0[k] + ci1 * c1[k];
                    const double delta_ik = (i == k) ? 1.0 : 0.0;
                    const double rik = detail::load_pivot_R(c_pivot_R, mask, i, k);
                    const double rki = detail::load_pivot_R(c_pivot_R, mask, k, i);
                    M[i][k] = 0.5 * (rik + rki) + s_perp * w * (delta_ik - alpha * w) * cc;
                }
            }
        } else {
            (void)dt;
            double c0[5];
            double c1[5];
            CELLS_PIVOT_UNROLL
            for (int i = 0; i < 5; ++i) {
                const double gain = ratio * detail::load_pivot_link(c_pivot_link, mask, i);
                c0[i] = gain * detail::load_pivot_axis(c_pivot_axis, i, 0);
                c1[i] = gain * detail::load_pivot_axis(c_pivot_axis, i, 1);
            }

            const double d_perp = detail::load_pivot_drag(c_pivot_drag, 0);
            const double k_eff = detail::pivot_effective_hinge_stiffness();
            const double tau = pivot_visco_tau_s;

            double inv_trans = 1.0 / d_perp;
            if (k_eff > 0.0 && tau > 0.0) {
                const double safe_tau = (tau > 0.0) ? tau : 1.0;
                const double safe_k_eff = (k_eff > 0.0) ? k_eff : 1.0;
                const double gamma_h = safe_k_eff * safe_tau;
                inv_trans += 1.0 / gamma_h;
                const double inv_tau = 1.0 / safe_tau;
                const double s0 = shape[0];
                const double s1 = shape[1];
                CELLS_PIVOT_UNROLL
                for (int i = 0; i < 5; ++i) {
                    bias_work[i] = -inv_tau * (c0[i] * s0 + c1[i] * s1);
                }
            } else {
                CELLS_PIVOT_UNROLL
                for (int i = 0; i < 5; ++i) {
                    bias_work[i] = 0.0;
                }
            }

            CELLS_PIVOT_UNROLL
            for (int i = 0; i < 5; ++i) {
                const double ci0 = c0[i];
                const double ci1 = c1[i];
                CELLS_PIVOT_UNROLL
                for (int k = 0; k < 5; ++k) {
                    const double cc = ci0 * c0[k] + ci1 * c1[k];
                    const double rik = detail::load_pivot_R(c_pivot_R, mask, i, k);
                    const double rki = detail::load_pivot_R(c_pivot_R, mask, k, i);
                    M[i][k] = 0.5 * (rik + rki) + inv_trans * cc;
                }
            }
        }
    } else {
        (void)mask;
        (void)shape;
        (void)dt;
        CELLS_PIVOT_UNROLL
        for (int i = 0; i < 5; ++i) {
            bias_work[i] = 0.0;
            CELLS_PIVOT_UNROLL
            for (int k = 0; k < 5; ++k) M[i][k] = 0.0;
        }
    }
}

// ---------------------------------------------------------------------------
// Register-Resident Unrolled 5x5 SPD Cholesky Solver (L L^T x = rhs)
// ---------------------------------------------------------------------------
// Reads only the lower triangle of H. Fails closed (returns false) on any
// non-positive diagonal pivot or non-finite intermediate/output value.

__device__ __forceinline__ bool cholesky_solve_5x5(
    const double H[5][5], const double rhs[5], double x[5]
) {
    // Row 0
    double s = H[0][0];
    if (!(detail::pivot_isfinite(s) && s > 0.0)) return false;
    const double l00 = sqrt(s);

    // Row 1
    const double l10 = H[1][0] / l00;
    if (!detail::pivot_isfinite(l10)) return false;
    s = H[1][1] - l10 * l10;
    if (!(detail::pivot_isfinite(s) && s > 0.0)) return false;
    const double l11 = sqrt(s);

    // Row 2
    const double l20 = H[2][0] / l00;
    if (!detail::pivot_isfinite(l20)) return false;
    const double l21 = (H[2][1] - l20 * l10) / l11;
    if (!detail::pivot_isfinite(l21)) return false;
    s = H[2][2] - l20 * l20 - l21 * l21;
    if (!(detail::pivot_isfinite(s) && s > 0.0)) return false;
    const double l22 = sqrt(s);

    // Row 3
    const double l30 = H[3][0] / l00;
    if (!detail::pivot_isfinite(l30)) return false;
    const double l31 = (H[3][1] - l30 * l10) / l11;
    if (!detail::pivot_isfinite(l31)) return false;
    const double l32 = (H[3][2] - l30 * l20 - l31 * l21) / l22;
    if (!detail::pivot_isfinite(l32)) return false;
    s = H[3][3] - l30 * l30 - l31 * l31 - l32 * l32;
    if (!(detail::pivot_isfinite(s) && s > 0.0)) return false;
    const double l33 = sqrt(s);

    // Row 4
    const double l40 = H[4][0] / l00;
    if (!detail::pivot_isfinite(l40)) return false;
    const double l41 = (H[4][1] - l40 * l10) / l11;
    if (!detail::pivot_isfinite(l41)) return false;
    const double l42 = (H[4][2] - l40 * l20 - l41 * l21) / l22;
    if (!detail::pivot_isfinite(l42)) return false;
    const double l43 = (H[4][3] - l40 * l30 - l41 * l31 - l42 * l32) / l33;
    if (!detail::pivot_isfinite(l43)) return false;
    s = H[4][4] - l40 * l40 - l41 * l41 - l42 * l42 - l43 * l43;
    if (!(detail::pivot_isfinite(s) && s > 0.0)) return false;
    const double l44 = sqrt(s);

    // Forward substitution: L y = rhs
    const double y0 = rhs[0] / l00;
    if (!detail::pivot_isfinite(y0)) return false;
    const double y1 = (rhs[1] - l10 * y0) / l11;
    if (!detail::pivot_isfinite(y1)) return false;
    const double y2 = (rhs[2] - l20 * y0 - l21 * y1) / l22;
    if (!detail::pivot_isfinite(y2)) return false;
    const double y3 = (rhs[3] - l30 * y0 - l31 * y1 - l32 * y2) / l33;
    if (!detail::pivot_isfinite(y3)) return false;
    const double y4 = (rhs[4] - l40 * y0 - l41 * y1 - l42 * y2 - l43 * y3) / l44;
    if (!detail::pivot_isfinite(y4)) return false;

    // Backward substitution: L^T x = y
    const double x4 = y4 / l44;
    if (!detail::pivot_isfinite(x4)) return false;
    const double x3 = (y3 - l43 * x4) / l33;
    if (!detail::pivot_isfinite(x3)) return false;
    const double x2 = (y2 - l32 * x3 - l42 * x4) / l22;
    if (!detail::pivot_isfinite(x2)) return false;
    const double x1 = (y1 - l21 * x2 - l31 * x3 - l41 * x4) / l11;
    if (!detail::pivot_isfinite(x1)) return false;
    const double x0 = (y0 - l10 * x1 - l20 * x2 - l30 * x3 - l40 * x4) / l00;
    if (!detail::pivot_isfinite(x0)) return false;

    x[0] = x0;
    x[1] = x1;
    x[2] = x2;
    x[3] = x3;
    x[4] = x4;
    return true;
}

// ---------------------------------------------------------------------------
// 5-Shaft Cholesky-Damped Interior Newton Solver (matches hooks.py::solve_stokes_pivot)
// ---------------------------------------------------------------------------
// Each shaft's CW state is encoded directly in `active[i]` (0 => CCW gear +1,
// nonzero => CW gear -1; mask = sum_i ((active[i] != 0) << i)), matching
// SwimmerBody::active[5] and hooks.py::solve_stokes_pivot.
// Returns false on any domain, SPD, Newton, residual, force/torque/power
// closure, or entropy/heat violation (caller sets ERR_PIVOT_SOLVE_FAILED = 25).

__device__ __noinline__ bool stokes_pivot_solve(
    const int active[5], double drv, double h_free_mM, const double shape[2],
    PivotPoint &out, double dt = 0.0, const double* j_warm = nullptr
) {
    if constexpr (HAS_STOKES_PIVOT != 0) {
        if (!(detail::pivot_isfinite(drv) &&
              detail::pivot_isfinite(h_free_mM) && h_free_mM >= 0.0 &&
              detail::pivot_isfinite(shape[0]) && detail::pivot_isfinite(shape[1]) &&
              detail::pivot_isfinite(dt) && dt >= 0.0 &&
              detail::pivot_isfinite(attempt_s) && attempt_s > 0.0 &&
              detail::pivot_isfinite(intermediate) &&
              detail::pivot_isfinite(pause_factor) && pause_factor >= 0.0 &&
              detail::pivot_isfinite(angle) && angle > 0.0 &&
              detail::pivot_isfinite(ions) && ions > 0.0 &&
              detail::pivot_isfinite(kb_pJ) && kb_pJ > 0.0)) {
            return false;
        }
        const double d_perp = detail::load_pivot_drag(c_pivot_drag, 0);
        if (!(detail::pivot_isfinite(d_perp) && d_perp > 0.0)) {
            return false;
        }

        int mask = 0;
        CELLS_PIVOT_UNROLL
        for (int i = 0; i < 5; ++i) {
            const int bit = (active[i] != 0) ? 1 : 0;
            mask |= (bit << i);
        }

        double M[5][5];
        double bias_work[5];
        assemble_stokes_pivot_system(mask, shape, M, bias_work, dt);

        // Exact serial-motor domain bounds matching common.cuh::eval_shafts_warm_impl
        const double u = exp((drv - intermediate) * 0.5);
        const double inv_u = 1.0 / u;
        const double a = u + inv_u + 1.0;
        const double cap = attempt_s / (1.0 + h_free_mM * pause_factor);
        const double lo = -cap * inv_u;
        const double hi = cap * u / a;
        const double span = hi - lo;
        if (!(detail::pivot_isfinite(lo) && detail::pivot_isfinite(hi) &&
              detail::pivot_isfinite(span) && span > 0.0)) {
            return false;
        }

        const double j_init = (lo < 0.0 && 0.0 < hi) ? 0.0 : (0.5 * (lo + hi));
        double j[5] = {j_init, j_init, j_init, j_init, j_init};
        if (j_warm != nullptr) {
            bool warm_ok = true;
            CELLS_PIVOT_UNROLL
            for (int i = 0; i < 5; ++i) {
                const double jw = j_warm[i];
                if (!(detail::pivot_isfinite(jw) && lo < jw && jw < hi)) {
                    warm_ok = false;
                }
            }
            if (warm_ok) {
                CELLS_PIVOT_UNROLL
                for (int i = 0; i < 5; ++i) {
                    j[i] = j_warm[i];
                }
            }
        }

        constexpr double INV_095 = 1.0 / 0.95;
        bool converged = false;
        int iters_done = 0;

        for (int it = 0; it < PIVOT_MAX_NEWTON_ITERS; ++it) {
            iters_done = it + 1;
            double res_vec[5];
            double diag_add[5];
            double max_abs_r = 0.0;

            CELLS_PIVOT_UNROLL
            for (int i = 0; i < 5; ++i) {
                const double li = j[i] - lo;
                const double hi_i = hi - j[i];
                if (!(li > 0.0 && hi_i > 0.0)) {
                    return false;
                }
                // Symmetrized M: read lower triangle so only 15 scalars stay live
                const double mj =
                    M[i >= 0 ? i : 0][i >= 0 ? 0 : i] * j[0] +
                    M[i >= 1 ? i : 1][i >= 1 ? 1 : i] * j[1] +
                    M[i >= 2 ? i : 2][i >= 2 ? 2 : i] * j[2] +
                    M[i >= 3 ? i : 3][i >= 3 ? 3 : i] * j[3] +
                    M[i >= 4 ? i : 4][i >= 4 ? 4 : i] * j[4];
                const double ri = mj + bias_work[i] - (intermediate + log(a * hi_i / li));
                if (!detail::pivot_isfinite(ri)) {
                    return false;
                }
                res_vec[i] = ri;
                diag_add[i] = span / (li * hi_i);
                const double abs_ri = fabs(ri);
                if (abs_ri > max_abs_r) max_abs_r = abs_ri;
            }

            // Symmetric SPD Hessian H = M + diag(span / ((j[i] - lo) * (hi - j[i])))
            double H[5][5];
            CELLS_PIVOT_UNROLL
            for (int i = 0; i < 5; ++i) {
                CELLS_PIVOT_UNROLL
                for (int k = 0; k < i; ++k) {
                    H[i][k] = M[i][k];
                }
                H[i][i] = M[i][i] + diag_add[i];
                CELLS_PIVOT_UNROLL
                for (int k = i + 1; k < 5; ++k) {
                    H[i][k] = 0.0;
                }
            }

            double step[5];
            if (!cholesky_solve_5x5(H, res_vec, step)) {
                return false;
            }

            double scale = 1.0;
            CELLS_PIVOT_UNROLL
            for (int i = 0; i < 5; ++i) {
                const double f_lo = step[i] / (j[i] - lo);
                const double f_hi = -step[i] / (hi - j[i]);
                scale = fmax(scale, fmax(f_lo, f_hi) * INV_095);
            }
            if (!detail::pivot_isfinite(scale)) {
                return false;
            }
            const double inv_scale = (scale == 1.0) ? 1.0 : (1.0 / scale);

            bool fixed = true;
            CELLS_PIVOT_UNROLL
            for (int i = 0; i < 5; ++i) {
                const double nj = j[i] - step[i] * inv_scale;
                if (!(detail::pivot_isfinite(nj) && lo < nj && nj < hi)) {
                    return false;
                }
                if (nj != j[i]) fixed = false;
                j[i] = nj;
            }

            if (max_abs_r <= pivot_newton_tol || fixed) {
                double post_r = 0.0;
                CELLS_PIVOT_UNROLL
                for (int i = 0; i < 5; ++i) {
                    const double mj =
                        M[i >= 0 ? i : 0][i >= 0 ? 0 : i] * j[0] +
                        M[i >= 1 ? i : 1][i >= 1 ? 1 : i] * j[1] +
                        M[i >= 2 ? i : 2][i >= 2 ? 2 : i] * j[2] +
                        M[i >= 3 ? i : 3][i >= 3 ? 3 : i] * j[3] +
                        M[i >= 4 ? i : 4][i >= 4 ? 4 : i] * j[4];
                    const double ri =
                        mj + bias_work[i] - (intermediate + log(a * (hi - j[i]) / (j[i] - lo)));
                    if (!detail::pivot_isfinite(ri)) {
                        return false;
                    }
                    post_r = fmax(post_r, fabs(ri));
                }
                if (post_r <= pivot_newton_tol) {
                    converged = true;
                    break;
                }
            }
        }

        if (!converged) {
            return false;
        }

        // Exact mechanical outputs and fail-closed physical closure checks
        const double residual_scale = fmax(1.0, span);
        double max_eq_res = 0.0;
        double delivered_kt = 0.0;
        double motor_heat_kt = 0.0;
        double j_sum = 0.0;

        CELLS_PIVOT_UNROLL
        for (int i = 0; i < 5; ++i) {
            const double wi =
                M[i >= 0 ? i : 0][i >= 0 ? 0 : i] * j[0] +
                M[i >= 1 ? i : 1][i >= 1 ? 1 : i] * j[1] +
                M[i >= 2 ? i : 2][i >= 2 ? 2 : i] * j[2] +
                M[i >= 3 ? i : 3][i >= 3 ? 3 : i] * j[3] +
                M[i >= 4 ? i : 4][i >= 4 ? 4 : i] * j[4] +
                bias_work[i];
            const double rr = exp(wi - intermediate);
            const double j_calc = cap * (u - rr * inv_u) / (a + rr);
            const double eq_res = fabs(j_calc - j[i]) / residual_scale;
            if (!(detail::pivot_isfinite(eq_res) && eq_res < pivot_residual_tol)) {
                return false;
            }
            if (eq_res > max_eq_res) max_eq_res = eq_res;

            const double q_i_pJ_s = j[i] * (drv - wi) * kb_pJ;
            if (!(detail::pivot_isfinite(q_i_pJ_s) && q_i_pJ_s >= pivot_min_heat_tol)) {
                return false;
            }
            delivered_kt += j[i] * wi;
            motor_heat_kt += j[i] * (drv - wi);
            j_sum += j[i];
        }

        double rel_omega[5];
        double speed = 0.0;
        double spin = 0.0;
        CELLS_PIVOT_UNROLL
        for (int i = 0; i < 5; ++i) {
            const double gear_i = ((mask >> i) & 1) ? -1.0 : 1.0;
            rel_omega[i] = gear_i * angle * j[i];
            speed += detail::load_pivot_body(c_pivot_body, mask, 0, i) * rel_omega[i];
            spin += detail::load_pivot_body(c_pivot_body, mask, 1, i) * rel_omega[i];
        }

        double roll_rate = spin;
        if constexpr (detail::PIVOT_HAS_BODY_ROLL_RATIO_VAL != 0) {
            const double roll_ratio = detail::load_pivot_body_roll_ratio(mask);
            if (!detail::pivot_isfinite(roll_ratio)) {
                return false;
            }
            roll_rate = spin * roll_ratio;
        }

        double axial_visc_kt = 0.0;
        CELLS_PIVOT_UNROLL
        for (int i = 0; i < 5; ++i) {
            double rj_i = 0.0;
            CELLS_PIVOT_UNROLL
            for (int k = 0; k < 5; ++k) {
                rj_i += detail::load_pivot_R(c_pivot_R, mask, i, k) * j[k];
            }
            axial_visc_kt += j[i] * rj_i;
        }

        const double ratio = detail::load_pivot_ratio(c_pivot_ratio, mask);
        const double tau = pivot_visco_tau_s;
        double rate_perp0 = 0.0;
        double rate_perp1 = 0.0;
        double fluid_visc_kt = 0.0;
        double shape_target0 = 0.0;
        double shape_target1 = 0.0;
        double shape_rate0 = 0.0;
        double shape_rate1 = 0.0;
        double hinge_heat_kt = 0.0;
        double storage_kt = 0.0;
        double dstorage_dt_kt = 0.0;
        double body_torque_res = 0.0;
        double hinge_torque_res = 0.0;

        if constexpr (detail::PIVOT_COUPLING_MODE_VAL == 1) {
            const double s_perp = d_perp;
            const int n_act = detail::pivot_popcount5(mask);
            const double w_act = 1.0 / static_cast<double>(n_act > 0 ? n_act : 1);
            const double z = 1.0 + w_act * static_cast<double>(n_act);
            const double k_ma = detail::pivot_mask_averaged_stiffness();
            double d_v = 0.0;
            double o0 = 0.0;
            double o1 = 0.0;
            if (tau > 0.0) {
                d_v = 1.0 / (4.0 * z - 1.0 + 2.0 * z * k_ma * dt);
                o0 = -2.0 * k_ma * d_v * shape[0];
                o1 = -2.0 * k_ma * d_v * shape[1];
            }
            const double alpha = (1.0 + d_v) / z;

            double c0[5];
            double c1[5];
            double b_agg0 = 0.0;
            double b_agg1 = 0.0;
            CELLS_PIVOT_UNROLL
            for (int i = 0; i < 5; ++i) {
                if ((mask >> i) & 1) {
                    const double gain = ratio * detail::load_pivot_link(c_pivot_link, mask, i);
                    c0[i] = gain * detail::load_pivot_axis(c_pivot_axis, i, 0);
                    c1[i] = gain * detail::load_pivot_axis(c_pivot_axis, i, 1);
                    b_agg0 += w_act * j[i] * c0[i];
                    b_agg1 += w_act * j[i] * c1[i];
                } else {
                    c0[i] = 0.0;
                    c1[i] = 0.0;
                }
            }

            rate_perp0 = alpha * b_agg0 + o0;
            rate_perp1 = alpha * b_agg1 + o1;
            if (tau > 0.0) {
                shape_rate0 = 2.0 * d_v * b_agg0 + 2.0 * z * o0;
                shape_rate1 = 2.0 * d_v * b_agg1 + 2.0 * z * o1;
            }
            const double b_vec0 = rate_perp0 - shape_rate0;
            const double b_vec1 = rate_perp1 - shape_rate1;

            const double node_visc = 0.5 * (
                (rate_perp0 * rate_perp0 + rate_perp1 * rate_perp1) +
                (b_vec0 * b_vec0 + b_vec1 * b_vec1) +
                (shape_rate0 * shape_rate0 + shape_rate1 * shape_rate1)
            );
            double shaft_visc = 0.0;
            CELLS_PIVOT_UNROLL
            for (int i = 0; i < 5; ++i) {
                if ((mask >> i) & 1) {
                    const double dx0 = j[i] * c0[i] - rate_perp0;
                    const double dx1 = j[i] * c1[i] - rate_perp1;
                    shaft_visc += w_act * (dx0 * dx0 + dx1 * dx1);
                }
            }
            fluid_visc_kt = axial_visc_kt + s_perp * (node_visc + shaft_visc);
            hinge_heat_kt = 0.0;

            if (tau > 0.0) {
                const double k_eff_ma = s_perp * k_ma;
                const double inv_2zk = 1.0 / (2.0 * z * k_ma);
                shape_target0 = b_agg0 * inv_2zk;
                shape_target1 = b_agg1 * inv_2zk;
                storage_kt = 0.5 * k_eff_ma * (shape[0] * shape[0] + shape[1] * shape[1]);
                const double s_mid0 = shape[0] + 0.5 * dt * shape_rate0;
                const double s_mid1 = shape[1] + 0.5 * dt * shape_rate1;
                dstorage_dt_kt = k_eff_ma * (s_mid0 * shape_rate0 + s_mid1 * shape_rate1);

                const double shear_scale = fmax(
                    1.0,
                    fmax(
                        fmax(fabs(shape_rate0), fabs(shape_rate1)),
                        fmax(k_ma * fabs(shape[0]), k_ma * fabs(shape[1]))
                    )
                );
                const double hres0 = fabs(
                    (1.0 + 0.5 * k_ma * dt) * shape_rate0 - 0.5 * rate_perp0 + k_ma * shape[0]
                );
                const double hres1 = fabs(
                    (1.0 + 0.5 * k_ma * dt) * shape_rate1 - 0.5 * rate_perp1 + k_ma * shape[1]
                );
                hinge_torque_res = fmax(hres0, hres1) / shear_scale;
            }

            const double hub_scale = fmax(
                1.0,
                fmax(
                    fmax(fabs(b_agg0), fabs(b_agg1)),
                    fmax(fabs(rate_perp0), fabs(rate_perp1))
                )
            );
            const double bres0 = fabs(z * rate_perp0 - 0.5 * shape_rate0 - b_agg0);
            const double bres1 = fabs(z * rate_perp1 - 0.5 * shape_rate1 - b_agg1);
            body_torque_res = fmax(bres0, bres1) / hub_scale;
        } else {
            double q_perp0 = 0.0;
            double q_perp1 = 0.0;
            CELLS_PIVOT_UNROLL
            for (int i = 0; i < 5; ++i) {
                const double gain = ratio * detail::load_pivot_link(c_pivot_link, mask, i);
                q_perp0 += (gain * detail::load_pivot_axis(c_pivot_axis, i, 0)) * j[i];
                q_perp1 += (gain * detail::load_pivot_axis(c_pivot_axis, i, 1)) * j[i];
            }
            rate_perp0 = q_perp0 / d_perp;
            rate_perp1 = q_perp1 / d_perp;

            const double trans_visc_kt =
                d_perp * (rate_perp0 * rate_perp0 + rate_perp1 * rate_perp1);
            fluid_visc_kt = axial_visc_kt + trans_visc_kt;

            const double k_eff = detail::pivot_effective_hinge_stiffness();
            if (k_eff > 0.0 && tau > 0.0) {
                const double safe_tau = (tau > 0.0) ? tau : 1.0;
                const double safe_k_eff = (k_eff > 0.0) ? k_eff : 1.0;
                const double gamma_h = safe_k_eff * safe_tau;
                shape_target0 = q_perp0 / safe_k_eff;
                shape_target1 = q_perp1 / safe_k_eff;
                const double ds0 = (shape_target0 - shape[0]) / safe_tau;
                const double ds1 = (shape_target1 - shape[1]) / safe_tau;
                shape_rate0 = ds0;
                shape_rate1 = ds1;
                hinge_heat_kt = gamma_h * (ds0 * ds0 + ds1 * ds1);
                storage_kt = 0.5 * safe_k_eff * (shape[0] * shape[0] + shape[1] * shape[1]);
                dstorage_dt_kt = safe_k_eff * (shape[0] * ds0 + shape[1] * ds1);
                const double hres0 = fabs(q_perp0 - (safe_k_eff * shape[0] + gamma_h * ds0));
                const double hres1 = fabs(q_perp1 - (safe_k_eff * shape[1] + gamma_h * ds1));
                hinge_torque_res = fmax(hres0, hres1);
            }

            const double bres0 = fabs(q_perp0 - d_perp * rate_perp0);
            const double bres1 = fabs(q_perp1 - d_perp * rate_perp1);
            body_torque_res = fmax(bres0, bres1);
        }

        const double power_res_kt =
            fabs(delivered_kt - (fluid_visc_kt + hinge_heat_kt + dstorage_dt_kt));
        const double power_scale = fmax(1.0, fabs(delivered_kt));
        if (!(detail::pivot_isfinite(body_torque_res) && body_torque_res < pivot_force_torque_tol &&
              detail::pivot_isfinite(hinge_torque_res) && hinge_torque_res < pivot_force_torque_tol &&
              detail::pivot_isfinite(power_res_kt) &&
              (power_res_kt / power_scale) < pivot_force_torque_tol)) {
            return false;
        }

        const double shaft_current_mM_s = j_sum / ions;
        const double delivered_work_pJ_s = delivered_kt * kb_pJ;
        const double motor_heat_pJ_s = motor_heat_kt * kb_pJ;
        const double fluid_viscous_pJ_s = fluid_visc_kt * kb_pJ;
        const double hinge_heat_pJ_s = hinge_heat_kt * kb_pJ;
        const double storage_pJ = storage_kt * kb_pJ;

        if (!(detail::pivot_isfinite(speed) && detail::pivot_isfinite(spin) &&
              detail::pivot_isfinite(roll_rate) &&
              detail::pivot_isfinite(rate_perp0) && detail::pivot_isfinite(rate_perp1) &&
              detail::pivot_isfinite(shaft_current_mM_s) &&
              detail::pivot_isfinite(delivered_work_pJ_s) &&
              detail::pivot_isfinite(motor_heat_pJ_s) &&
              detail::pivot_isfinite(fluid_viscous_pJ_s) &&
              detail::pivot_isfinite(hinge_heat_pJ_s) &&
              detail::pivot_isfinite(storage_pJ) &&
              detail::pivot_isfinite(shape_target0) &&
              detail::pivot_isfinite(shape_target1) &&
              detail::pivot_isfinite(shape_rate0) &&
              detail::pivot_isfinite(shape_rate1))) {
            return false;
        }

        CELLS_PIVOT_UNROLL
        for (int i = 0; i < 5; ++i) {
            out.j[i] = j[i];
            out.rel_omega[i] = rel_omega[i];
            out.abs_omega[i] = spin + rel_omega[i];
        }
        out.speed = speed;
        out.spin = spin;
        out.roll_rate = roll_rate;
        out.rate_perp[0] = rate_perp0;
        out.rate_perp[1] = rate_perp1;
        out.shaft_current_mM_s = shaft_current_mM_s;
        out.delivered_work_pJ_s = delivered_work_pJ_s;
        out.motor_heat_pJ_s = motor_heat_pJ_s;
        out.fluid_viscous_pJ_s = fluid_viscous_pJ_s;
        out.hinge_heat_pJ_s = hinge_heat_pJ_s;
        out.storage_pJ = storage_pJ;
        out.shape_target[0] = shape_target0;
        out.shape_target[1] = shape_target1;
        out.shape_rate[0] = shape_rate0;
        out.shape_rate[1] = shape_rate1;
        out.max_residual = max_eq_res;
        out.newton_iters = iters_done;
        return true;
    } else {
        (void)active;
        (void)drv;
        (void)h_free_mM;
        (void)shape;
        (void)dt;
        (void)j_warm;
        out = PivotPoint{};
        return false;
    }
}

// Warm-start convenience overload (dt = 0.0, optional j_warm pointer).
__device__ __forceinline__ bool stokes_pivot_solve(
    const int active[5], double drv, double h_free_mM, const double shape[2],
    PivotPoint &out, const double* j_warm
) {
    return stokes_pivot_solve(active, drv, h_free_mM, shape, out, 0.0, j_warm);
}

// Checked convenience overload verifying explicit CW shaft count `cw` against
// `active[5]` (matching hooks.py::solve_stokes_pivot's optional `cw` check).
__device__ __forceinline__ bool stokes_pivot_solve(
    const int active[5], int cw, double drv, double h_free_mM, const double shape[2],
    PivotPoint &out, double dt = 0.0, const double* j_warm = nullptr
) {
    if constexpr (HAS_STOKES_PIVOT != 0) {
        int cw_count = 0;
        CELLS_PIVOT_UNROLL
        for (int i = 0; i < 5; ++i) {
            cw_count += (active[i] != 0) ? 1 : 0;
        }
        if (cw != cw_count) {
            return false;
        }
        return stokes_pivot_solve(active, drv, h_free_mM, shape, out, dt, j_warm);
    } else {
        (void)active;
        (void)cw;
        (void)drv;
        (void)h_free_mM;
        (void)shape;
        (void)dt;
        (void)j_warm;
        out = PivotPoint{};
        return false;
    }
}

// Checked convenience overload with warm-start pointer (dt = 0.0).
__device__ __forceinline__ bool stokes_pivot_solve(
    const int active[5], int cw, double drv, double h_free_mM, const double shape[2],
    PivotPoint &out, const double* j_warm
) {
    return stokes_pivot_solve(active, cw, drv, h_free_mM, shape, out, 0.0, j_warm);
}

// Predict midpoint viscoelastic bundle shape at t + dt / 2 for 2nd-order midpoint
// integration (matches hooks.py::stokes_pivot_predict_midpoint_shape).
//   - Rigid mode (pivot_visco_tau_s <= 0.0): exact 0-ULP pass-through (shape_mid = shape).
//   - Direct viscoelastic mode: explicit midpoint shape_mid = shape + 0.5 * dt * start_pt.shape_rate.
//   - Mask-averaged viscoelastic mode: shape_mid = shape with mid_dt_pivot = dt (the dt-implicit
//     Schur solve already evaluates the exact Crank-Nicolson midpoint shape + 0.5 * dt * shape_rate).
__device__ __forceinline__ void stokes_pivot_predict_midpoint_shape(
    const double shape[2],
    const PivotPoint &start_pt,
    double dt,
    double shape_mid[2],
    double &mid_dt_pivot
) {
    if constexpr (HAS_STOKES_PIVOT != 0) {
        shape_mid[0] = shape[0];
        shape_mid[1] = shape[1];
        mid_dt_pivot = 0.0;
        if (pivot_visco_tau_s > 0.0 && dt > 0.0) {
            if constexpr (detail::PIVOT_COUPLING_MODE_VAL == 1) {
                mid_dt_pivot = dt;
            } else {
                shape_mid[0] = shape[0] + 0.5 * dt * start_pt.shape_rate[0];
                shape_mid[1] = shape[1] + 0.5 * dt * start_pt.shape_rate[1];
            }
        }
    } else {
        (void)shape;
        (void)start_pt;
        (void)dt;
        shape_mid[0] = 0.0;
        shape_mid[1] = 0.0;
        mid_dt_pivot = 0.0;
    }
}

// ---------------------------------------------------------------------------
// SO(3) Rodrigues Travel + Exact Exponential Viscoelastic Shear Update
// (matches hooks.py::stokes_pivot_travel)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void stokes_pivot_travel(
    Vec3 &x, Vec3 &h, Vec3 &tangent, double shape[2], const PivotPoint &pt,
    double dt, double &delta_storage_pJ, double &hinge_heat_pJ
) {
    if constexpr (HAS_STOKES_PIVOT != 0) {
        Vec3 e0, e1, e2;
        detail::orthonormalize_frame(h, tangent, e0, e1, e2);

        const Vec3 omega = {{
            pt.roll_rate * e0[0] + pt.rate_perp[0] * e1[0] + pt.rate_perp[1] * e2[0],
            pt.roll_rate * e0[1] + pt.rate_perp[0] * e1[1] + pt.rate_perp[1] * e2[1],
            pt.roll_rate * e0[2] + pt.rate_perp[0] * e1[2] + pt.rate_perp[1] * e2[2]
        }};
        const Vec3 phi = {{omega[0] * dt, omega[1] * dt, omega[2] * dt}};

        const double theta = sqrt(dot3(phi, phi));
        double sinc, cosc, c2;
        detail::rodrigues_coeffs(theta, sinc, cosc, c2);

        const Vec3 pxe0 = cross3(phi, e0);
        const Vec3 pxpxe0 = cross3(phi, pxe0);

        Vec3 mean_dir;
        if constexpr (PIVOT_USE_EXACT_HELICAL != 0) {
            mean_dir = {{
                e0[0] + cosc * pxe0[0] + c2 * pxpxe0[0],
                e0[1] + cosc * pxe0[1] + c2 * pxpxe0[1],
                e0[2] + cosc * pxe0[2] + c2 * pxpxe0[2]
            }};
        } else {
            (void)c2;
            const Vec3 half_phi = {{0.5 * phi[0], 0.5 * phi[1], 0.5 * phi[2]}};
            mean_dir = detail::rodrigues_rotate(half_phi, e0);
        }

        const double dist = pt.speed * dt;
        x[0] += dist * mean_dir[0];
        x[1] += dist * mean_dir[1];
        x[2] += dist * mean_dir[2];

        const Vec3 h_rot = {{
            e0[0] + sinc * pxe0[0] + cosc * pxpxe0[0],
            e0[1] + sinc * pxe0[1] + cosc * pxpxe0[1],
            e0[2] + sinc * pxe0[2] + cosc * pxpxe0[2]
        }};
        const Vec3 pxe1 = cross3(phi, e1);
        const Vec3 pxpxe1 = cross3(phi, pxe1);
        const Vec3 t_rot = {{
            e1[0] + sinc * pxe1[0] + cosc * pxpxe1[0],
            e1[1] + sinc * pxe1[1] + cosc * pxpxe1[1],
            e1[2] + sinc * pxe1[2] + cosc * pxpxe1[2]
        }};
        detail::orthonormalize_ht(h_rot, t_rot, h, tangent);

        const double k_eff = detail::pivot_effective_hinge_stiffness();
        const double tau = pivot_visco_tau_s;
        if constexpr (detail::PIVOT_COUPLING_MODE_VAL == 1) {
            if (k_eff > 0.0 && tau > 0.0 && dt > 0.0) {
                const double s0_old = shape[0];
                const double s1_old = shape[1];
                const double ds0 = dt * pt.shape_rate[0];
                const double ds1 = dt * pt.shape_rate[1];
                shape[0] = s0_old + ds0;
                shape[1] = s1_old + ds1;
                delta_storage_pJ =
                    0.5 * k_eff * ((2.0 * s0_old + ds0) * ds0 + (2.0 * s1_old + ds1) * ds1) * kb_pJ;
                hinge_heat_pJ = 0.0;
            } else {
                delta_storage_pJ = 0.0;
                hinge_heat_pJ = 0.0;
            }
        } else {
            if (k_eff > 0.0 && tau > 0.0 && dt > 0.0) {
                const double safe_tau = (tau > 0.0) ? tau : 1.0;
                const double s0_old = shape[0];
                const double s1_old = shape[1];
                const double diff0 = pt.shape_target[0] - s0_old;
                const double diff1 = pt.shape_target[1] - s1_old;
                const double phi_exp = -expm1(-dt / safe_tau);
                const double ds0 = phi_exp * diff0;
                const double ds1 = phi_exp * diff1;
                shape[0] = s0_old + ds0;
                shape[1] = s1_old + ds1;
                delta_storage_pJ =
                    0.5 * k_eff * ((2.0 * s0_old + ds0) * ds0 + (2.0 * s1_old + ds1) * ds1) * kb_pJ;
                const double phi2_exp = -expm1(-2.0 * dt / safe_tau);
                hinge_heat_pJ =
                    0.5 * k_eff * (diff0 * diff0 + diff1 * diff1) * phi2_exp * kb_pJ;
            } else {
                delta_storage_pJ = 0.0;
                hinge_heat_pJ = 0.0;
            }
        }
    } else {
        (void)x;
        (void)h;
        (void)tangent;
        (void)shape;
        (void)pt;
        (void)dt;
        delta_storage_pJ = 0.0;
        hinge_heat_pJ = 0.0;
    }
}

// ---------------------------------------------------------------------------
// Geodesic Parallel-Transport Heading Deflection (matches hooks.py::stokes_pivot_kick)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void stokes_pivot_kick(
    Vec3 &h, Vec3 &tangent, double dtheta, double azimuth
) {
    if constexpr (HAS_STOKES_PIVOT != 0) {
        Vec3 e0, e1;
        detail::orthonormalize_ht(h, tangent, e0, e1);
        if (dtheta == 0.0) {
            h = e0;
            tangent = e1;
            return;
        }

        const Vec3 perp = perpendicular(e0, azimuth);
        const double cs = cos(dtheta);
        const double sn = sin(dtheta);
        const double sh = sin(0.5 * dtheta);
        const double one_minus_c = 2.0 * sh * sh;

        const Vec3 h_next = {{
            cs * e0[0] + sn * perp[0],
            cs * e0[1] + sn * perp[1],
            cs * e0[2] + sn * perp[2]
        }};

        // Geodesic rotation axis u = e0 x perp (unit vector since e0 _|_ perp)
        const Vec3 u = cross3(e0, perp);
        const Vec3 uxt = cross3(u, e1);
        const Vec3 uxuxt = cross3(u, uxt);
        const Vec3 t_next = {{
            e1[0] + sn * uxt[0] + one_minus_c * uxuxt[0],
            e1[1] + sn * uxt[1] + one_minus_c * uxuxt[1],
            e1[2] + sn * uxt[2] + one_minus_c * uxuxt[2]
        }};
        detail::orthonormalize_ht(h_next, t_next, h, tangent);
    } else {
        (void)h;
        (void)tangent;
        (void)dtheta;
        (void)azimuth;
    }
}

} // namespace cells_cuda_fused

#undef CELLS_PIVOT_UNROLL
