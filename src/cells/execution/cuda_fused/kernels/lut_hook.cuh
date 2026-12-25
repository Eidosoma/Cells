// Hook A: Optional 3D tensor-product polynomial coupled-activity lookup table
// (L2-resident read-only global buffer accessed via __ldg) with closed-form
// pair and exact 3^K contact-patch equilibrium fallbacks, plus optional
// split electrical-logistic + bound-fraction membrane-ion readout.
//
// All functionality compiles out cleanly via `if constexpr` when
// HAS_COUPLED_LUT == 0 and ION_READOUT_MODE == 0, guaranteeing 0-ULP
// invariance on disabled graphs.
#pragma once

#include "common.cuh"

namespace cells_cuda_fused {

// Named Hook A mode constants matching hooks.py (IonReadoutMode,
// CoupledActivityFallbackMode).
constexpr int ION_READOUT_ELECTRICAL_LOGISTIC  = 0;
constexpr int ION_READOUT_SPLIT_BOUND_FRACTION = 1;

constexpr int LUT_FALLBACK_FAIL_CLOSED         = 0;
constexpr int LUT_FALLBACK_CLAMP_BOUNDARY      = 1;
constexpr int LUT_FALLBACK_ANALYTIC_PAIR       = 2;
constexpr int LUT_FALLBACK_EXACT_CONTACT_PATCH = 3;

namespace lut_detail {

__device__ __forceinline__ double ldg_f64(const double* __restrict__ ptr) {
#ifdef __CUDA_ARCH__
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ bool is_finite(double x) {
#ifdef __CUDA_ARCH__
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}

__device__ __forceinline__ double quiet_nan_f64() {
#ifdef __CUDA_ARCH__
    return __longlong_as_double(0x7ff8000000000000LL);
#else
    return std::numeric_limits<double>::quiet_NaN();
#endif
}

template <int K>
struct Pow3 {
    static constexpr int value = 3 * Pow3<K - 1>::value;
};

template <>
struct Pow3<0> {
    static constexpr int value = 1;
};

template <int DEG>
constexpr int POLY3D_N_TERMS = ((DEG + 1) * (DEG + 2) * (DEG + 3)) / 6;

__device__ __forceinline__ int clamp_bin_index(double val) {
    if constexpr (HAS_COUPLED_LUT != 0 && LUT_HAS_COEFFS != 0 && LUT_BINS >= 1) {
        constexpr double SAFE_STEP = (LUT_STEP > 0.0) ? LUT_STEP : 1.0;
        const int raw = static_cast<int>(floor((val - LUT_MIN) / SAFE_STEP));
        if (raw < 0) return 0;
        if (raw >= LUT_BINS) return LUT_BINS - 1;
        return raw;
    } else {
        (void)val;
        return 0;
    }
}

__device__ __forceinline__ double local_coord(double val, int bin_idx) {
    if constexpr (HAS_COUPLED_LUT != 0 && LUT_HAS_COEFFS != 0 && LUT_BINS >= 1) {
        return (val - (LUT_MIN + static_cast<double>(bin_idx) * LUT_STEP + LUT_COORD_OFF))
             * LUT_INV_COORD_SCALE;
    } else {
        (void)val;
        (void)bin_idx;
        return 0.0;
    }
}

template <int K, int HAS_COUPLING>
__device__ __forceinline__ bool eval_exact_contact_patch_impl(
    double p0,
    double p1,
    double p2,
    int cls,
    double &out
) {
    static_assert(K >= 2 && K <= 6, "EXACT_CONTACT_PATCH requires 2 <= K <= 6");
    if (!is_finite(LUT_CORR_G)) {
        out = 0.0;
        return false;
    }
    double cw[3];
#ifdef __CUDA_ARCH__
    #pragma unroll
#endif
    for (int b = 0; b < 3; ++b) {
        const double wb = c_lut_class_weights[b];
        if (!(is_finite(wb) && wb > 0.0)) {
            out = 0.0;
            return false;
        }
        cw[b] = wb;
    }

    constexpr int N_STATES = 1 << K;
    constexpr int N_COMP = Pow3<K>::value;

    // Precompute shifted Boltzmann interaction factors exp(E(s) - max_E).
    // Keep outer state loops rolled on device to keep fallback register count low.
    double boltz[N_STATES];
    double max_e = 0.0;
#ifdef __CUDA_ARCH__
    #pragma unroll 1
#endif
    for (int st = 0; st < N_STATES; ++st) {
        double e_val = 0.0;
#ifdef __CUDA_ARCH__
        #pragma unroll 1
#endif
        for (int a = 0; a < K; ++a) {
            const double sa = ((st >> a) & 1) ? 1.0 : -1.0;
            for (int b = a + 1; b < K; ++b) {
                const double sb = ((st >> b) & 1) ? 1.0 : -1.0;
                double j_ab;
                if constexpr (HAS_COUPLING != 0) {
                    j_ab = c_lut_patch_coupling[a][b];
                } else {
                    constexpr double INV_KM1 = 1.0 / static_cast<double>(K - 1);
                    j_ab = INV_KM1;
                }
                e_val += j_ab * sa * sb;
            }
        }
        const double e_st = LUT_CORR_G * e_val;
        if (!is_finite(e_st)) {
            out = 0.0;
            return false;
        }
        boltz[st] = e_st;
        max_e = (st == 0) ? e_st : fmax(max_e, e_st);
    }
#ifdef __CUDA_ARCH__
    #pragma unroll 1
#endif
    for (int st = 0; st < N_STATES; ++st) {
        boltz[st] = exp(boltz[st] - max_e);
    }

    const double pv[3] = {p0, p1, p2};
    const double qv[3] = {1.0 - p0, 1.0 - p1, 1.0 - p2};
    double weighted_act_sum = 0.0;
    double denom_weight = 0.0;
    int comp_classes[K];

    // Enumerate all 3^K patch class compositions deterministically in base-3 order.
#ifdef __CUDA_ARCH__
    #pragma unroll 1
#endif
    for (int code = 0; code < N_COMP; ++code) {
        int rem = code;
        double comp_prob = 1.0;
        int n_target = 0;
        for (int site = 0; site < K; ++site) {
            const int cs = rem % 3;
            rem /= 3;
            comp_classes[site] = cs;
            comp_prob *= cw[cs];
            if (cs == cls) ++n_target;
        }
        if (n_target == 0) continue;

        double z_part = 0.0;
        double active_target_sum = 0.0;
#ifdef __CUDA_ARCH__
        #pragma unroll 1
#endif
        for (int st = 0; st < N_STATES; ++st) {
            double wt = boltz[st];
            int target_on = 0;
            for (int site = 0; site < K; ++site) {
                const int cs = comp_classes[site];
                const int bit = (st >> site) & 1;
                wt *= bit ? pv[cs] : qv[cs];
                if (bit && cs == cls) ++target_on;
            }
            z_part += wt;
            active_target_sum += wt * static_cast<double>(target_on);
        }
        if (!(z_part > 0.0 && is_finite(z_part))) {
            out = 0.0;
            return false;
        }
        weighted_act_sum += comp_prob * (active_target_sum / z_part);
        denom_weight += comp_prob * static_cast<double>(n_target);
    }

    if (!(denom_weight > 0.0 && is_finite(denom_weight))) {
        out = 0.0;
        return false;
    }
    const double res = weighted_act_sum / denom_weight;
    if (!(is_finite(res) && res >= 0.0 && res <= 1.0)) {
        out = 0.0;
        return false;
    }
    out = res;
    return true;
}

} // namespace lut_detail

// Exact reverse nested 3D Horner polynomial evaluation matching
// hooks.py::eval_poly3d_horner operation-for-operation.
// Monomial ordering: outer i = 0..DEGREE, middle j = 0..(DEGREE - i),
// inner k = 0..(DEGREE - i - j) for u^i * v^j * w^k (C(DEGREE + 3, 3) terms).
template <int DEGREE>
__device__ __forceinline__ double eval_poly3d_horner(
    const double* __restrict__ coeffs,
    double u,
    double v,
    double w
) {
    static_assert(DEGREE >= 0 && DEGREE <= 12,
                  "eval_poly3d_horner requires 0 <= DEGREE <= 12");
    if constexpr (DEGREE == 0) {
        (void)u;
        (void)v;
        (void)w;
        return lut_detail::ldg_f64(&coeffs[0]);
    } else {
        constexpr int N_TERMS = lut_detail::POLY3D_N_TERMS<DEGREE>;
        int idx = N_TERMS - 1;
        double acc_u = 0.0;
        for (int i = DEGREE; i >= 0; --i) {
            const int rem_i = DEGREE - i;
            double acc_v = 0.0;
            for (int j = rem_i; j >= 0; --j) {
                const int k_max = rem_i - j;
                double acc_w = lut_detail::ldg_f64(&coeffs[idx]);
                --idx;
                for (int t = 0; t < k_max; ++t) {
                    acc_w = acc_w * w + lut_detail::ldg_f64(&coeffs[idx]);
                    --idx;
                }
                acc_v = (j == rem_i) ? acc_w : (acc_v * v + acc_w);
            }
            acc_u = (i == DEGREE) ? acc_v : (acc_u * u + acc_v);
        }
        return acc_u;
    }
}

// Closed-form correlated equilibrium fallback for class cls in {0, 1, 2}.
// Kept __noinline__ so out-of-domain 3^K x 2^K loops add zero register
// pressure to the hot polynomial LUT fast path.
__device__ __noinline__ bool eval_coupled_activity_fallback(
    const double p[3],
    int cls,
    double &out
) {
    if constexpr (HAS_COUPLED_LUT == 0 ||
                  (LUT_FALLBACK_MODE != LUT_FALLBACK_ANALYTIC_PAIR &&
                   LUT_FALLBACK_MODE != LUT_FALLBACK_EXACT_CONTACT_PATCH)) {
        (void)p;
        (void)cls;
        out = 0.0;
        return false;
    } else {
        if (cls < 0 || cls >= 3) {
            out = 0.0;
            return false;
        }
        const double p0 = p[0];
        const double p1 = p[1];
        const double p2 = p[2];
        if (!(lut_detail::is_finite(p0) && lut_detail::is_finite(p1) && lut_detail::is_finite(p2))) {
            out = 0.0;
            return false;
        }
        if (!(p0 >= 0.0 && p0 <= 1.0 &&
              p1 >= 0.0 && p1 <= 1.0 &&
              p2 >= 0.0 && p2 <= 1.0)) {
            out = 0.0;
            return false;
        }
        if constexpr (!(LUT_CORR_RHO > -1.0 && LUT_CORR_RHO < 1.0)) {
            out = 0.0;
            return false;
        } else if constexpr (LUT_FALLBACK_MODE == LUT_FALLBACK_ANALYTIC_PAIR) {
            const double pv[3] = {p0, p1, p2};
            const double pc = pv[cls];
            if constexpr (LUT_CORR_RHO == 0.0) {
                out = pc;
                return true;
            } else {
                const double sc = 2.0 * pc - 1.0;
                double total = 0.0;
                double w_sum = 0.0;
#ifdef __CUDA_ARCH__
                #pragma unroll
#endif
                for (int b = 0; b < 3; ++b) {
                    const double wb = c_lut_class_weights[b];
                    if (!(lut_detail::is_finite(wb) && wb > 0.0)) {
                        out = 0.0;
                        return false;
                    }
                    const double sb = 2.0 * pv[b] - 1.0;
                    const double num = pc * (1.0 + LUT_CORR_RHO * sb);
                    const double den = 1.0 + LUT_CORR_RHO * sc * sb;
                    if (!(den > 0.0 && lut_detail::is_finite(den))) {
                        out = 0.0;
                        return false;
                    }
                    total += wb * (num / den);
                    w_sum += wb;
                }
                const double res = total / w_sum;
                if (!(lut_detail::is_finite(res) && res >= 0.0 && res <= 1.0)) {
                    out = 0.0;
                    return false;
                }
                out = res;
                return true;
            }
        } else {
            // LUT_FALLBACK_MODE == LUT_FALLBACK_EXACT_CONTACT_PATCH
            if constexpr (LUT_PATCH_SIZE < 2 || LUT_PATCH_SIZE > 6) {
                out = 0.0;
                return false;
            } else {
                const double pv[3] = {p0, p1, p2};
                if constexpr (LUT_CORR_RHO == 0.0) {
                    out = pv[cls];
                    return true;
                } else {
                    constexpr int SAFE_K =
                        (LUT_PATCH_SIZE >= 2 && LUT_PATCH_SIZE <= 6) ? LUT_PATCH_SIZE : 2;
                    constexpr int SAFE_HAS_COUPLING =
                        (LUT_PATCH_SIZE >= 2 && LUT_PATCH_SIZE <= 6 && LUT_HAS_PATCH_COUPLING != 0)
                            ? 1
                            : 0;
                    return lut_detail::eval_exact_contact_patch_impl<SAFE_K, SAFE_HAS_COUPLING>(
                        p0, p1, p2, cls, out
                    );
                }
            }
        }
    }
}

// Evaluate coupled activity for a single sensor class cls in {0, 1, 2}.
// Compiles out to a direct pass-through (out = p[cls]; return true;) when
// HAS_COUPLED_LUT == 0.
__device__ __forceinline__ bool eval_coupled_activity_one(
    const double* __restrict__ d_coupled_lut,
    const double p[3],
    int cls,
    double &out
) {
    if constexpr (!HAS_COUPLED_LUT) {
        (void)d_coupled_lut;
        out = p[cls];
        return true;
    } else {
        if (cls < 0 || cls >= 3) {
            out = 0.0;
            return false;
        }
        const double p0 = p[0];
        const double p1 = p[1];
        const double p2 = p[2];
        if (!(lut_detail::is_finite(p0) && lut_detail::is_finite(p1) && lut_detail::is_finite(p2))) {
            out = 0.0;
            return false;
        }

        if constexpr (!LUT_HAS_COEFFS) {
            (void)d_coupled_lut;
            if constexpr (LUT_FALLBACK_MODE == LUT_FALLBACK_ANALYTIC_PAIR ||
                          LUT_FALLBACK_MODE == LUT_FALLBACK_EXACT_CONTACT_PATCH) {
                return eval_coupled_activity_fallback(p, cls, out);
            } else {
                out = 0.0;
                return false;
            }
        } else {
            if (d_coupled_lut == nullptr) {
                out = 0.0;
                return false;
            }
            if constexpr (LUT_BINS < 1 || LUT_DEGREE < 1 || LUT_DEGREE > 12 ||
                          LUT_N_TERMS != lut_detail::POLY3D_N_TERMS<LUT_DEGREE>) {
                out = 0.0;
                return false;
            } else {
                if (!(LUT_STEP > 0.0 && lut_detail::is_finite(LUT_MIN) &&
                      lut_detail::is_finite(LUT_MAX) && lut_detail::is_finite(LUT_STEP) &&
                      lut_detail::is_finite(LUT_COORD_OFF) &&
                      lut_detail::is_finite(LUT_INV_COORD_SCALE))) {
                    out = 0.0;
                    return false;
                }

                double q0 = p0, q1 = p1, q2 = p2;
                const bool in_domain =
                    (p0 >= LUT_MIN && p0 <= LUT_MAX) &&
                    (p1 >= LUT_MIN && p1 <= LUT_MAX) &&
                    (p2 >= LUT_MIN && p2 <= LUT_MAX);
                if (!in_domain) {
                    if constexpr (LUT_FALLBACK_MODE == LUT_FALLBACK_FAIL_CLOSED) {
                        out = 0.0;
                        return false;
                    } else if constexpr (LUT_FALLBACK_MODE == LUT_FALLBACK_CLAMP_BOUNDARY) {
                        q0 = fmin(LUT_MAX, fmax(LUT_MIN, p0));
                        q1 = fmin(LUT_MAX, fmax(LUT_MIN, p1));
                        q2 = fmin(LUT_MAX, fmax(LUT_MIN, p2));
                    } else if constexpr (LUT_FALLBACK_MODE == LUT_FALLBACK_ANALYTIC_PAIR ||
                                         LUT_FALLBACK_MODE == LUT_FALLBACK_EXACT_CONTACT_PATCH) {
                        return eval_coupled_activity_fallback(p, cls, out);
                    } else {
                        out = 0.0;
                        return false;
                    }
                }

                const int ix = lut_detail::clamp_bin_index(q0);
                const int iy = lut_detail::clamp_bin_index(q1);
                const int iz = lut_detail::clamp_bin_index(q2);
                const double u = lut_detail::local_coord(q0, ix);
                const double v = lut_detail::local_coord(q1, iy);
                const double w = lut_detail::local_coord(q2, iz);

                const size_t cell_idx =
                    ((static_cast<size_t>(ix) * static_cast<size_t>(LUT_BINS) +
                      static_cast<size_t>(iy)) *
                         static_cast<size_t>(LUT_BINS) +
                     static_cast<size_t>(iz)) *
                        static_cast<size_t>(3) +
                    static_cast<size_t>(cls);
                const size_t cell_base = cell_idx * static_cast<size_t>(LUT_N_TERMS);

                constexpr int SAFE_DEGREE = (LUT_DEGREE >= 0 && LUT_DEGREE <= 12) ? LUT_DEGREE : 0;
                const double val = eval_poly3d_horner<SAFE_DEGREE>(
                    d_coupled_lut + cell_base, u, v, w
                );
                if (!lut_detail::is_finite(val)) {
                    out = 0.0;
                    return false;
                }
                if (val < 0.0 || val > 1.0) {
                    if constexpr (LUT_FALLBACK_MODE == LUT_FALLBACK_FAIL_CLOSED) {
                        out = 0.0;
                        return false;
                    } else if constexpr (LUT_FALLBACK_MODE == LUT_FALLBACK_CLAMP_BOUNDARY) {
                        out = fmin(1.0, fmax(0.0, val));
                        return true;
                    } else if constexpr (LUT_FALLBACK_MODE == LUT_FALLBACK_ANALYTIC_PAIR ||
                                         LUT_FALLBACK_MODE == LUT_FALLBACK_EXACT_CONTACT_PATCH) {
                        return eval_coupled_activity_fallback(p, cls, out);
                    } else {
                        out = 0.0;
                        return false;
                    }
                }
                out = val;
                return true;
            }
        }
    }
}

// Evaluate coupled activities for all 3 sensor classes.
// Hoists domain check, bin indexing, and local coordinates once across all 3
// classes on the LUT fast path.
__device__ __forceinline__ bool eval_coupled_activity_all(
    const double* __restrict__ d_coupled_lut,
    const double p[3],
    double out[3]
) {
    if constexpr (!HAS_COUPLED_LUT) {
        (void)d_coupled_lut;
        out[0] = p[0];
        out[1] = p[1];
        out[2] = p[2];
        return true;
    } else {
        const double p0 = p[0];
        const double p1 = p[1];
        const double p2 = p[2];
        if (!(lut_detail::is_finite(p0) && lut_detail::is_finite(p1) && lut_detail::is_finite(p2))) {
            out[0] = out[1] = out[2] = 0.0;
            return false;
        }

        if constexpr (!LUT_HAS_COEFFS) {
            (void)d_coupled_lut;
            if constexpr (LUT_FALLBACK_MODE == LUT_FALLBACK_ANALYTIC_PAIR ||
                          LUT_FALLBACK_MODE == LUT_FALLBACK_EXACT_CONTACT_PATCH) {
                for (int c = 0; c < 3; ++c) {
                    if (!eval_coupled_activity_fallback(p, c, out[c])) {
                        out[0] = out[1] = out[2] = 0.0;
                        return false;
                    }
                }
                return true;
            } else {
                out[0] = out[1] = out[2] = 0.0;
                return false;
            }
        } else {
            if (d_coupled_lut == nullptr) {
                out[0] = out[1] = out[2] = 0.0;
                return false;
            }
            if constexpr (LUT_BINS < 1 || LUT_DEGREE < 1 || LUT_DEGREE > 12 ||
                          LUT_N_TERMS != lut_detail::POLY3D_N_TERMS<LUT_DEGREE>) {
                out[0] = out[1] = out[2] = 0.0;
                return false;
            } else {
                if (!(LUT_STEP > 0.0 && lut_detail::is_finite(LUT_MIN) &&
                      lut_detail::is_finite(LUT_MAX) && lut_detail::is_finite(LUT_STEP) &&
                      lut_detail::is_finite(LUT_COORD_OFF) &&
                      lut_detail::is_finite(LUT_INV_COORD_SCALE))) {
                    out[0] = out[1] = out[2] = 0.0;
                    return false;
                }

                double q0 = p0, q1 = p1, q2 = p2;
                const bool in_domain =
                    (p0 >= LUT_MIN && p0 <= LUT_MAX) &&
                    (p1 >= LUT_MIN && p1 <= LUT_MAX) &&
                    (p2 >= LUT_MIN && p2 <= LUT_MAX);
                if (!in_domain) {
                    if constexpr (LUT_FALLBACK_MODE == LUT_FALLBACK_FAIL_CLOSED) {
                        out[0] = out[1] = out[2] = 0.0;
                        return false;
                    } else if constexpr (LUT_FALLBACK_MODE == LUT_FALLBACK_CLAMP_BOUNDARY) {
                        q0 = fmin(LUT_MAX, fmax(LUT_MIN, p0));
                        q1 = fmin(LUT_MAX, fmax(LUT_MIN, p1));
                        q2 = fmin(LUT_MAX, fmax(LUT_MIN, p2));
                    } else if constexpr (LUT_FALLBACK_MODE == LUT_FALLBACK_ANALYTIC_PAIR ||
                                         LUT_FALLBACK_MODE == LUT_FALLBACK_EXACT_CONTACT_PATCH) {
                        for (int c = 0; c < 3; ++c) {
                            if (!eval_coupled_activity_fallback(p, c, out[c])) {
                                out[0] = out[1] = out[2] = 0.0;
                                return false;
                            }
                        }
                        return true;
                    } else {
                        out[0] = out[1] = out[2] = 0.0;
                        return false;
                    }
                }

                const int ix = lut_detail::clamp_bin_index(q0);
                const int iy = lut_detail::clamp_bin_index(q1);
                const int iz = lut_detail::clamp_bin_index(q2);
                const double u = lut_detail::local_coord(q0, ix);
                const double v = lut_detail::local_coord(q1, iy);
                const double w = lut_detail::local_coord(q2, iz);

                const size_t voxel_base =
                    ((static_cast<size_t>(ix) * static_cast<size_t>(LUT_BINS) +
                      static_cast<size_t>(iy)) *
                         static_cast<size_t>(LUT_BINS) +
                     static_cast<size_t>(iz)) *
                    static_cast<size_t>(3) * static_cast<size_t>(LUT_N_TERMS);

                constexpr int SAFE_DEGREE = (LUT_DEGREE >= 0 && LUT_DEGREE <= 12) ? LUT_DEGREE : 0;
                for (int c = 0; c < 3; ++c) {
                    const size_t cell_base =
                        voxel_base + static_cast<size_t>(c) * static_cast<size_t>(LUT_N_TERMS);
                    const double val = eval_poly3d_horner<SAFE_DEGREE>(
                        d_coupled_lut + cell_base, u, v, w
                    );
                    if (!lut_detail::is_finite(val)) {
                        out[0] = out[1] = out[2] = 0.0;
                        return false;
                    }
                    if (val < 0.0 || val > 1.0) {
                        if constexpr (LUT_FALLBACK_MODE == LUT_FALLBACK_FAIL_CLOSED) {
                            out[0] = out[1] = out[2] = 0.0;
                            return false;
                        } else if constexpr (LUT_FALLBACK_MODE == LUT_FALLBACK_CLAMP_BOUNDARY) {
                            out[c] = fmin(1.0, fmax(0.0, val));
                        } else if constexpr (LUT_FALLBACK_MODE == LUT_FALLBACK_ANALYTIC_PAIR ||
                                             LUT_FALLBACK_MODE == LUT_FALLBACK_EXACT_CONTACT_PATCH) {
                            if (!eval_coupled_activity_fallback(p, c, out[c])) {
                                out[0] = out[1] = out[2] = 0.0;
                                return false;
                            }
                        } else {
                            out[0] = out[1] = out[2] = 0.0;
                            return false;
                        }
                    } else {
                        out[c] = val;
                    }
                }
                return true;
            }
        }
    }
}

// Evaluate centered membrane-ion sensory readout.
// ION_READOUT_MODE == 0: baseline electrical-logistic pass-through (e_ion - 0.5).
// ION_READOUT_MODE == 1: split electrical-logistic + bound-fraction readout
// matching hooks.py::eval_split_ion_readout; returns quiet NaN on invalid
// non-positive or non-finite inputs so callers fail closed.
__device__ __forceinline__ double eval_split_ion_readout(
    double e_ion,
    double x_bound,
    double x_free
) {
    if constexpr (ION_READOUT_MODE == ION_READOUT_SPLIT_BOUND_FRACTION) {
        const double denom = x_bound + x_free;
        if (!(lut_detail::is_finite(e_ion) && lut_detail::is_finite(x_bound) &&
              lut_detail::is_finite(x_free) && x_bound > 0.0 && x_free > 0.0 &&
              denom > 0.0 && lut_detail::is_finite(denom))) {
            return lut_detail::quiet_nan_f64();
        }
        const double f_ion = x_bound / denom;
        return ion_readout_elec_weight * (e_ion - ion_readout_elec_ref)
             + ion_readout_bound_weight * (f_ion - ion_readout_bound_ref);
    } else {
        (void)x_bound;
        (void)x_free;
        return e_ion - 0.5;
    }
}

} // namespace cells_cuda_fused
