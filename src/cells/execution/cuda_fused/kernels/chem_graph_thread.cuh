// Thread-per-cell fused chemical graph evaluator (coalesced SoA, zero large local stack arrays).
// Performs a single fused pass over covalent site patterns for collective team activity and
// workload competition, straight-line codegen for non-site reactions, and per-class cached
// hypercube loops with algebraic 8-op pair fusion when NET_MODE == 0.
#pragma once

#include "lut_hook.cuh"

#ifndef CELLS_CUDA_FUSED_JUMP_STAGE3_COMPAT
#define CELLS_CUDA_FUSED_JUMP_STAGE3_COMPAT

namespace cells_cuda_fused_jump_defaults {
enum : int {
    JUMP_REMAINDER_MODE = 0,
    JUMP_CHEMISTRY_INTEGRATOR = 0
};
[[maybe_unused]] inline constexpr int16_t c_sp_to_jump_slot[1] = {-1};
} // namespace cells_cuda_fused_jump_defaults

namespace cells_cuda_fused {

namespace jump_cfg {
using namespace ::cells_cuda_fused_jump_defaults;
constexpr int REMAINDER_MODE = JUMP_REMAINDER_MODE;
constexpr int CHEMISTRY_INTEGRATOR = JUMP_CHEMISTRY_INTEGRATOR;
__device__ __forceinline__ int sp_to_jump_slot(int i) {
    return static_cast<int>(c_sp_to_jump_slot[i]);
}
} // namespace jump_cfg

namespace jump_compat_detail {

template <typename T>
__device__ __forceinline__ bool is_null_view(T* p) {
    return p == nullptr;
}

template <typename T>
__device__ __forceinline__ bool is_null_view(const T* p) {
    return p == nullptr;
}

template <typename View>
__device__ __forceinline__ bool is_null_view(const View &v) {
    return v.ptr == nullptr;
}

} // namespace jump_compat_detail

// Returns continuous concentration for species `i`:
//   - When HAS_DISCRETE_JUMPS && jump_cfg::REMAINDER_MODE == 1 ("evolving"):
//     y_rem = x[i] - copies[s] * QUANTUM_UM for jump species, x[i] otherwise.
//   - Otherwise ("frozen" or disabled): x[i] directly (0-ULP D560 invariance).
template <typename XArr, typename CopiesArr>
__device__ __forceinline__ double continuous_conc(
    XArr x,
    CopiesArr copies,
    int i
) {
    if constexpr (HAS_DISCRETE_JUMPS && jump_cfg::REMAINDER_MODE == 1) {
        const int s = jump_cfg::sp_to_jump_slot(i);
        if (s >= 0) {
            if (jump_compat_detail::is_null_view(copies)) {
                return __builtin_nan("");
            }
            return x[i] - static_cast<double>(copies[s]) * QUANTUM_UM;
        }
    } else {
        (void)copies;
    }
    return x[i];
}

template <typename XArr>
__device__ __forceinline__ double continuous_conc(
    XArr x,
    decltype(nullptr),
    int i
) {
    if constexpr (HAS_DISCRETE_JUMPS && jump_cfg::REMAINDER_MODE == 1) {
        const int s = jump_cfg::sp_to_jump_slot(i);
        if (s >= 0) {
            return __builtin_nan("");
        }
    }
    return x[i];
}

} // namespace cells_cuda_fused
#endif

namespace cells_cuda_fused {

constexpr bool CONT_SITE_PAIRS_ACTIVE =
    (N_PAIRS > 0 && SITE_FIRST >= 0 &&
     (!HAS_DISCRETE_JUMPS || !JUMP_REPLACES_SITE_PAIRS || jump_cfg::REMAINDER_MODE == 1));

struct TeamsAccess {
    double a[N_CLASSES];
    double mean;
    double factor[N_CLASSES][2];
    double binding;
    double renewal;
};

template <typename XArr>
__device__ __noinline__ int eval_teams_and_access(
    XArr x,
    const double* __restrict__ p,
    double pmf,
    double q,
    double fluctuation,
    TeamsAccess &ta,
    const double* __restrict__ d_coupled_lut = nullptr
) {
    if constexpr (USE_SENSOR_FEEDBACK && IDX_REDOX_OX >= 0 && IDX_REDOX_RED >= 0 &&
                  IDX_PROTON_BOUND >= 0 && IDX_PROTON_FREE >= 0 && IDX_PROTON_PORT >= MOL) {
        q = x[IDX_REDOX_OX] / (x[IDX_REDOX_OX] + x[IDX_REDOX_RED]);
        pmf += 1000.0 * thermal * log((x[IDX_PROTON_BOUND] / x[IDX_PROTON_FREE]) * (rest_h / p[IDX_PROTON_PORT - MOL]));
    }
    double report = 0.0;
    if constexpr (USE_PRIMARY_CARRIER && IDX_CARRIER_PRIMARY >= 0) {
        report = x[IDX_CARRIER_PRIMARY] * INV_TOTAL_CARRIER_PRIMARY - rest_carrier_primary;
    } else if constexpr (!USE_PRIMARY_CARRIER && IDX_CARRIER_FALLBACK >= 0) {
        report = x[IDX_CARRIER_FALLBACK] * INV_TOTAL_CARRIER_FALLBACK - rest_carrier_fallback;
    }
    const double shared = (FINITE_ENERGY_MODE ? energy_redox_gain : redox_logit) * (q - rest_q)
                        - carrier_report_logit * report;

    double shift[N_CLASSES];
    double w[N_CLASSES][4];
    #pragma unroll
    for (int i = 0; i < N_CLASSES; ++i) {
        shift[i] = 0.0;
        w[i][0] = w[i][1] = w[i][2] = w[i][3] = 0.0;
    }

    if constexpr (TOTAL_SITES > 0 && SITE_FIRST >= 0) {
        #pragma unroll
        for (int cls = 0; cls < N_CLASSES; ++cls) {
            const int s_off = CLS_SITE_OFF[cls];
            const int s_cnt = CLS_SITE_CNT[cls];
            double sh_c = 0.0;
            double w0 = 0.0, w1 = 0.0, w2 = 0.0, w3 = 0.0;
            for (int j = 0; j < s_cnt; ++j) {
                const int g = s_off + j;
                const double s = x[SITE_FIRST + g];
                sh_c += s * c_mark_weight[g];
                if constexpr (WORKLOAD_COMPETITION) {
                    w0 += c_demand[0][g] * s;
                    w1 += c_demand[1][g] * s;
                    w2 += c_demand[2][g] * s;
                    w3 += c_demand[3][g] * s;
                }
            }
            shift[cls] = site_logit * (sh_c * c_inv_chain_totals[cls] - c_setpoint[cls]);
            if constexpr (WORKLOAD_COMPETITION) {
                w[cls][0] = w0; w[cls][1] = w1; w[cls][2] = w2; w[cls][3] = w3;
            }
        }
    }

    if constexpr (IDX_LIGAND_BOUND >= 0 && LIGAND_TEAM_CLASS >= 0 && LIGAND_TEAM_CLASS < N_CLASSES) {
        shift[LIGAND_TEAM_CLASS] -= engagement_logit * (x[IDX_LIGAND_BOUND] * INV_TOTAL_LIGAND_CLASS - rest_bound);
    }
    if constexpr (PMF_TEAM_CLASS >= 0 && PMF_TEAM_CLASS < N_CLASSES) {
        if constexpr (ION_READOUT_MODE == ION_READOUT_SPLIT_BOUND_FRACTION &&
                      IDX_PROTON_BOUND >= 0 && IDX_PROTON_FREE >= 0) {
            const double e_ion = logistic((pmf - rest_pmf) * (0.001 * INV_THERMAL));
            const double readout = eval_split_ion_readout(e_ion, x[IDX_PROTON_BOUND], x[IDX_PROTON_FREE]);
            if (!isfinite(readout)) return 2;
            const double ion_gain = FINITE_ENERGY_MODE ? energy_proton_gain : pmf_logit;
            shift[PMF_TEAM_CLASS] += ion_gain * readout;
        } else if constexpr (FINITE_ENERGY_MODE) {
            shift[PMF_TEAM_CLASS] += energy_proton_gain * (logistic((pmf - rest_pmf) * (0.001 * INV_THERMAL)) - 0.5);
        } else {
            shift[PMF_TEAM_CLASS] += pmf_logit * tanh((pmf - rest_pmf) / pmf_scale_mV);
        }
    }

    ta.mean = 0.0;
    if constexpr (HAS_COUPLED_LUT != 0) {
        double p_unc[N_CLASSES];
        #pragma unroll
        for (int i = 0; i < N_CLASSES; ++i) {
            double local = 0.0;
            #pragma unroll
            for (int m = 0; m < N_CLASSES; ++m) {
                local += c_mixture[i][m] * shift[m];
            }
            p_unc[i] = logistic(rest_logit + team_gain * (local + shared) + fluctuation);
        }
        if (!eval_coupled_activity_all(d_coupled_lut, p_unc, ta.a)) {
            return ERR_LUT_OUT_OF_DOMAIN;
        }
        #pragma unroll
        for (int i = 0; i < N_CLASSES; ++i) {
            ta.mean += c_abundance[i] * ta.a[i];
        }
    } else {
        (void)d_coupled_lut;
        #pragma unroll
        for (int i = 0; i < N_CLASSES; ++i) {
            double local = 0.0;
            #pragma unroll
            for (int m = 0; m < N_CLASSES; ++m) {
                local += c_mixture[i][m] * shift[m];
            }
            ta.a[i] = logistic(rest_logit + team_gain * (local + shared) + fluctuation);
            ta.mean += c_abundance[i] * ta.a[i];
        }
    }

    if constexpr (WORKLOAD_COMPETITION && ACTIVITY_FACTOR_ENABLED && N_PAIRS > 0) {
        const double x_d = x[IDX_DONOR], x_b = x[IDX_BYPRODUCT];
        const double p_e = (IDX_ERASE_COSUB < MOL) ? x[IDX_ERASE_COSUB] : p[IDX_ERASE_COSUB - MOL];
        const double x_p = x[IDX_ERASE_PROD];
        constexpr double num_w = write_k_act + 1.0 - basal_act;
        constexpr double num_e = erase_k_act + basal_act;
        #pragma unroll
        for (int i = 0; i < N_CLASSES; ++i) {
            ta.factor[i][0] = (c_budget[i][0] * num_w) /
                ((c_half_sat[i][0] + w[i][0] * x_d + w[i][1] * x_b) * (write_k_act + 1.0 - ta.a[i]));
            ta.factor[i][1] = (c_budget[i][1] * num_e) /
                ((c_half_sat[i][1] + w[i][2] * p_e + w[i][3] * x_p) * (erase_k_act + ta.a[i]));
        }
    } else {
        if constexpr (WORKLOAD_COMPETITION && N_PAIRS > 0) {
            const double x_d = x[IDX_DONOR], x_b = x[IDX_BYPRODUCT];
            const double p_e = (IDX_ERASE_COSUB < MOL) ? x[IDX_ERASE_COSUB] : p[IDX_ERASE_COSUB - MOL];
            const double x_p = x[IDX_ERASE_PROD];
            #pragma unroll
            for (int i = 0; i < N_CLASSES; ++i) {
                ta.factor[i][0] = c_budget[i][0] / (c_half_sat[i][0] + w[i][0] * x_d + w[i][1] * x_b);
                ta.factor[i][1] = c_budget[i][1] / (c_half_sat[i][1] + w[i][2] * p_e + w[i][3] * x_p);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < N_CLASSES; ++i) { ta.factor[i][0] = 1.0; ta.factor[i][1] = 1.0; }
        }
        if constexpr (ACTIVITY_FACTOR_ENABLED) {
            #pragma unroll
            for (int i = 0; i < N_CLASSES; ++i) {
                ta.factor[i][0] *= (write_k_act + 1.0 - basal_act) / (write_k_act + 1.0 - ta.a[i]);
                ta.factor[i][1] *= (erase_k_act + basal_act) / (erase_k_act + ta.a[i]);
            }
        }
    }

    static_assert(
        !POWER_BINDING_ENABLED || BINDING_EXPONENT == 1 || BINDING_EXPONENT == 2,
        "Unsupported BINDING_EXPONENT (must be 1 or 2 when POWER_BINDING_ENABLED)"
    );
    if constexpr (POWER_BINDING_ENABLED && IDX_BINDING_REG >= 0) {
        const double u = x[IDX_BINDING_REG] * INV_BINDING_REF;
        ta.binding = (BINDING_EXPONENT == 1) ? u : (u * u);
    } else {
        ta.binding = 1.0;
    }

    if constexpr (RENEWAL_ENABLED && IDX_ENERGY_PORT >= MOL && IDX_REDUCTANT_PORT >= MOL && IDX_CARBON_PORT >= MOL) {
        const double da = p[IDX_ENERGY_PORT - MOL] + c_renewal_K[0];
        const double da2 = da * da;
        const double num = sq(sq(c_renewal_ref[0])) * c_renewal_ref[1] * c_renewal_ref[2];
        const double den = (da2 * da2) * (p[IDX_REDUCTANT_PORT - MOL] + c_renewal_K[1]) * (p[IDX_CARBON_PORT - MOL] + c_renewal_K[2]);
        ta.renewal = num / den;
    } else {
        ta.renewal = 0.0;
    }
    return 0;
}

template <typename XArr, typename CopiesArr>
struct EvolvingContView {
    XArr x;
    CopiesArr copies;
    __device__ __forceinline__ double operator[](int i) const {
        return continuous_conc(x, copies, i);
    }
};

template <int NET_MODE, bool COMPUTE_HEAT, bool USE_CACHED_LOG,
          typename XArr, typename DArr, typename RefArr = const double*,
          typename CopiesArr = const int32_t*>
__device__ __noinline__ bool eval_derivative_thread(
    XArr x,
    const double* __restrict__ p,
    double pmf,
    double q,
    const double* __restrict__ cw,
    double fluctuation,
    DArr d,
    double* __restrict__ net,          // NET_MODE==1: [CHANNELS], NET_MODE==2: SoA rxn
    double &stimulus_out,
    double &heat_out,
    double &work_out,
    double* __restrict__ rc_soa = nullptr,
    int stride = 0,
    int b = 0,
    double h_scale = 0.0,
    RefArr x_ref = RefArr{},
    RefArr log_ref = RefArr{},
    const double* __restrict__ log_p = nullptr,
    const double* __restrict__ d_coupled_lut = nullptr,
    int* __restrict__ err_code_out = nullptr,
    CopiesArr copies = CopiesArr{}
) {
    (void)x_ref; (void)log_ref;
    if constexpr (HAS_DISCRETE_JUMPS && jump_cfg::REMAINDER_MODE == 1) {
        if (jump_compat_detail::is_null_view(copies)) {
            if (err_code_out) *err_code_out = ERR_JUMP_STEP_FAILED;
            return false;
        }
    } else {
        (void)copies;
    }
    // Validate positivity and zero non-site entries of d (site entries are written once below)
    if constexpr (CONT_SITE_PAIRS_ACTIVE && TOTAL_SITES > 0) {
        for (int i = 0; i < SITE_FIRST; ++i) {
            const double v = x[i];
            if (!is_valid_species_conc(i, v)) return false;
            if constexpr (HAS_DISCRETE_JUMPS && jump_cfg::REMAINDER_MODE == 1) {
                const double yr = continuous_conc(x, copies, i);
                if (!is_valid_species_conc(i, yr)) {
                    if (err_code_out) *err_code_out = ERR_JUMP_STEP_FAILED;
                    return false;
                }
            }
            d[i] = 0.0;
        }
        for (int i = SITE_FIRST; i < SITE_FIRST + TOTAL_SITES; ++i) {
            const double v = x[i];
            if (!is_valid_species_conc(i, v)) return false;
            if constexpr (HAS_DISCRETE_JUMPS && jump_cfg::REMAINDER_MODE == 1) {
                const double yr = continuous_conc(x, copies, i);
                if (!is_valid_species_conc(i, yr)) {
                    if (err_code_out) *err_code_out = ERR_JUMP_STEP_FAILED;
                    return false;
                }
            }
        }
        for (int i = SITE_FIRST + TOTAL_SITES; i < MOL; ++i) {
            const double v = x[i];
            if (!is_valid_species_conc(i, v)) return false;
            if constexpr (HAS_DISCRETE_JUMPS && jump_cfg::REMAINDER_MODE == 1) {
                const double yr = continuous_conc(x, copies, i);
                if (!is_valid_species_conc(i, yr)) {
                    if (err_code_out) *err_code_out = ERR_JUMP_STEP_FAILED;
                    return false;
                }
            }
            d[i] = 0.0;
        }
    } else {
        for (int i = 0; i < MOL; ++i) {
            const double v = x[i];
            if (!is_valid_species_conc(i, v)) return false;
            if constexpr (HAS_DISCRETE_JUMPS && jump_cfg::REMAINDER_MODE == 1) {
                const double yr = continuous_conc(x, copies, i);
                if (!is_valid_species_conc(i, yr)) {
                    if (err_code_out) *err_code_out = ERR_JUMP_STEP_FAILED;
                    return false;
                }
            }
            d[i] = 0.0;
        }
    }
    #pragma unroll
    for (int i = 0; i < BND; ++i) {
        const double v = p[i];
        if (!(v > 0.0 && isfinite(v))) return false;
        d[MOL + i] = 0.0;
    }

    TeamsAccess ta;
    if constexpr (HAS_COUPLED_LUT != 0 || ION_READOUT_MODE != 0) {
        const int ta_rc = eval_teams_and_access(x, p, pmf, q, fluctuation, ta, d_coupled_lut);
        if (ta_rc != 0) {
            if (err_code_out) *err_code_out = ta_rc;
            return false;
        }
    } else {
        (void)d_coupled_lut; (void)err_code_out;
        eval_teams_and_access(x, p, pmf, q, fluctuation, ta);
    }
    stimulus_out = ta.mean;
    if (!(stimulus_out >= 0.0 && stimulus_out <= 1.0)) return false;

    double gate[N_GATES];
    gate[0] = 1.0;
    if constexpr (IDX_ENERGY_PORT >= MOL) {
        gate[1] = stimulus_out / (energy_half + p[IDX_ENERGY_PORT - MOL]);
    } else {
        gate[1] = stimulus_out;
    }
    gate[2] = 1.0 - stimulus_out;
    if constexpr (IDX_ERASE_ENZYME >= 0) {
        gate[3] = stimulus_out * x[IDX_ERASE_ENZYME];
    } else {
        gate[3] = stimulus_out;
    }
    #pragma unroll
    for (int i = 0; i < N_SHAFTS; ++i) {
        gate[4 + N_SHAFTS + i] = cw[i] * release_fraction;
        gate[4 + i] = 1.0 - gate[4 + N_SHAFTS + i];
    }

    // 1. Pre-write reactions (evaluated on continuous remainder y_rem in evolving mode)
    if constexpr (HAS_DISCRETE_JUMPS && jump_cfg::REMAINDER_MODE == 1) {
        EvolvingContView<XArr, CopiesArr> y_cont{x, copies};
        compiled_eval_rxns_pre<NET_MODE>(
            y_cont, p, gate, cw, ta.binding, ta.renewal, d, net, rc_soa, stride, b, h_scale
        );
    } else {
        compiled_eval_rxns_pre<NET_MODE>(
            x, p, gate, cw, ta.binding, ta.renewal, d, net, rc_soa, stride, b, h_scale
        );
    }

    // 2. Covalent site write/erase hypercube pairs in contiguous per-class blocks
    if constexpr (CONT_SITE_PAIRS_ACTIVE) {
        const double x_don = continuous_conc(x, copies, IDX_DONOR);
        const double x_byp = continuous_conc(x, copies, IDX_BYPRODUCT);
        const double p_ecs = (IDX_ERASE_COSUB < MOL)
            ? continuous_conc(x, copies, IDX_ERASE_COSUB)
            : p[IDX_ERASE_COSUB - MOL];
        const double x_epr = continuous_conc(x, copies, IDX_ERASE_PROD);
        const double x_enz = (IDX_ERASE_ENZYME >= 0) ? x[IDX_ERASE_ENZYME] : 1.0;
        double sum_W = 0.0, sum_E = 0.0;

        double sx[MAX_CLASS_SITES], sd[MAX_CLASS_SITES];

        #pragma unroll
        for (int cls = 0; cls < N_CLASSES; ++cls) {
            const int s_off = CLS_SITE_OFF[cls];
            const int sbase = SITE_FIRST + s_off;
            const int scnt = CLS_SITE_CNT[cls];
            const double a_c = ta.a[cls];
            const double mw = (1.0 - a_c) * ta.factor[cls][0];
            const double me = (a_c * x_enz) * ta.factor[cls][1];
            const double mw_don = mw * x_don, mw_byp = mw * x_byp;
            const double me_ecs = me * p_ecs, me_epr = me * x_epr;
            const int beg = PAIR_CLS_OFF[cls], end = PAIR_CLS_OFF[cls + 1];

            if constexpr (NET_MODE == 0 || NET_MODE == 2) {
                // Fused algebraic path shared across endpoint (NET_MODE==0) and
                // study/forensic extent tracking (NET_MODE==2) so all 4 recording
                // tiers produce bitwise-identical (0-ULP) state trajectories.
                double wf_acc = 0.0, wr_acc = 0.0, ef_acc = 0.0, er_acc = 0.0;
                for (int s = 0; s < scnt; ++s) {
                    const double xs = continuous_conc(x, copies, sbase + s);
                    const int g = s_off + s;
                    sx[s] = xs;
                    sd[s] = 0.0;
                    wf_acc += c_site_wf_sum[g] * xs;
                    wr_acc += c_site_wr_sum[g] * xs;
                    ef_acc += c_site_ef_sum[g] * xs;
                    er_acc += c_site_er_sum[g] * xs;
                }
                sum_W += wf_acc * mw_don - wr_acc * mw_byp;
                sum_E += ef_acc * me_ecs - er_acc * me_epr;
                for (int pair = beg; pair < end; ++pair) {
                    const int lo = c_pair_lo_rel[pair];
                    const int hi = c_pair_hi_rel[pair];
                    const double x_lo = sx[lo], x_hi = sx[hi];
                    const double fwd_lo = c_pair_aw_wf[pair] * mw_don + c_pair_ae_er[pair] * me_epr;
                    const double rev_hi = c_pair_aw_wr[pair] * mw_byp + c_pair_ae_ef[pair] * me_ecs;
                    const double net_flip = fwd_lo * x_lo - rev_hi * x_hi;
                    sd[lo] = __dsub_rn(sd[lo], net_flip);
                    sd[hi] = __dadd_rn(sd[hi], net_flip);
                    if constexpr (NET_MODE == 2) {
                        const double W = (c_pair_aw_wf[pair] * x_lo) * mw_don - (c_pair_aw_wr[pair] * x_hi) * mw_byp;
                        const double E = (c_pair_ae_ef[pair] * x_hi) * me_ecs - (c_pair_ae_er[pair] * x_lo) * me_epr;
                        const int w_idx = WRITE_FIRST + 2 * pair;
                        acc_extent_soa(net, rc_soa, stride, b, w_idx, h_scale * W);
                        acc_extent_soa(net, rc_soa, stride, b, w_idx + 1, h_scale * E);
                    }
                }
            } else {
                for (int s = 0; s < scnt; ++s) {
                    sx[s] = continuous_conc(x, copies, sbase + s);
                    sd[s] = 0.0;
                }
                for (int pair = beg; pair < end; ++pair) {
                    const int lo = c_pair_lo_rel[pair];
                    const int hi = c_pair_hi_rel[pair];
                    const double x_lo = sx[lo], x_hi = sx[hi];
                    const double W = (c_pair_aw_wf[pair] * x_lo) * mw_don - (c_pair_aw_wr[pair] * x_hi) * mw_byp;
                    const double E = (c_pair_ae_ef[pair] * x_hi) * me_ecs - (c_pair_ae_er[pair] * x_lo) * me_epr;
                    const int w_idx = WRITE_FIRST + 2 * pair;
                    if constexpr (NET_MODE == 1) {
                        net[w_idx] = W;
                        net[w_idx + 1] = E;
                    }
                    const double net_flip = W - E;
                    sd[lo] -= net_flip;
                    sd[hi] += net_flip;
                    sum_W += W;
                    sum_E += E;
                }
            }
            for (int s = 0; s < scnt; ++s) {
                d[sbase + s] = sd[s];
            }
        }
        d[IDX_DONOR] -= sum_W;
        d[IDX_BYPRODUCT] += sum_W;
        d[IDX_ERASE_COSUB] -= sum_E;
        d[IDX_ERASE_PROD] += sum_E;
    } else if constexpr (NET_MODE == 1 && N_PAIRS > 0) {
        for (int pair = 0; pair < N_PAIRS; ++pair) {
            const int w_idx = WRITE_FIRST + 2 * pair;
            net[w_idx] = 0.0;
            net[w_idx + 1] = 0.0;
        }
    }

    // 3. Post-write reactions (evaluated on continuous remainder y_rem in evolving mode)
    if constexpr (HAS_DISCRETE_JUMPS && jump_cfg::REMAINDER_MODE == 1) {
        EvolvingContView<XArr, CopiesArr> y_cont{x, copies};
        compiled_eval_rxns_post<NET_MODE>(
            y_cont, p, gate, cw, ta.binding, ta.renewal, d, net, rc_soa, stride, b, h_scale
        );
    } else {
        compiled_eval_rxns_post<NET_MODE>(
            x, p, gate, cw, ta.binding, ta.renewal, d, net, rc_soa, stride, b, h_scale
        );
    }

    heat_out = 0.0;
    work_out = 0.0;
    if constexpr (COMPUTE_HEAT) {
        const double scale = 0.001 * gibbs_scale;
        // When USE_CACHED_LOG is true, the MOL species heat sum is fused into integrate_step_thread's
        // single zero-division inv_x pass. Only boundary ports are accumulated here.
        if constexpr (!USE_CACHED_LOG) {
            for (int k = 0; k < MOL; ++k) {
                const double dk = d[k];
                if (dk != 0.0) {
                    const double yk = continuous_conc(x, copies, k);
                    if (!(yk > 0.0)) return false;
                    heat_out += (-dk * (c_signal_mu[k] + log(yk)) * scale);
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < BND; ++i) {
            const int k = MOL + i;
            const double dk = d[k];
            if (dk != 0.0) {
                const double ly = USE_CACHED_LOG ? log_p[i] : log(p[i]);
                const double e = -dk * (c_signal_mu[k] + ly) * scale;
                heat_out += e;
                if (c_port_external[i]) work_out += e;
            }
        }
    }
    if constexpr (COMPUTE_HEAT && USE_CACHED_LOG) {
        return isfinite(heat_out) && isfinite(work_out);
    }
    return (heat_out >= -1.0e-13) && isfinite(heat_out) && isfinite(work_out);
}

} // namespace cells_cuda_fused
