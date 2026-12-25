// Warp-per-cell (32 lanes/cell) SMEM-resident zero-atomic chemical graph evaluator.
// Parallelizes all non-site reactions (deterministic CSR gather), all covalent write/erase
// pairs (deterministic ascending-order pattern gather), all site-class reductions, and all
// chemical heat reductions across 32 lanes with zero atomics and zero register spilling.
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

constexpr bool WARP_CONT_SITE_PAIRS_ACTIVE =
    (N_PAIRS > 0 && SITE_FIRST >= 0 &&
     (!HAS_DISCRETE_JUMPS || !JUMP_REPLACES_SITE_PAIRS || jump_cfg::REMAINDER_MODE == 1));

struct WarpChemSmem {
    double y[NV];
    double d[NV];
    double pair_net[WARP_CONT_SITE_PAIRS_ACTIVE ? N_PAIRS : 1];
    double ns_rate[N_NONSITE_RXNS > 0 ? N_NONSITE_RXNS : 1];
    double a[N_CLASSES];
    double factor[N_CLASSES][2];
    double gate[N_GATES];
    double cw[N_SHAFTS];
    double stimulus;
    double binding;
    double renewal;
    double heat;
    double work;
    int ok;
};

template <int NET_MODE, bool COMPUTE_HEAT, bool USE_CACHED_LOG>
__device__ __noinline__ bool eval_derivative_warp(
    int lane,
    WarpChemSmem &sm,
    const double* __restrict__ x_in,   // [MOL]
    const double* __restrict__ p_in,   // [BND]
    double pmf,
    double q,
    const double* __restrict__ cw_in,  // [N_SHAFTS]
    double fluctuation,
    double* __restrict__ net_out,      // NET_MODE==1: [CHANNELS], NET_MODE==2: SoA rxn
    double* __restrict__ rc_soa = nullptr,
    int stride = 0,
    int b = 0,
    double h_scale = 0.0,
    const double* __restrict__ x_ref = nullptr,
    const double* __restrict__ log_ref = nullptr,
    const double* __restrict__ log_p = nullptr,
    const double* __restrict__ d_coupled_lut = nullptr,
    int* __restrict__ err_code_out = nullptr,
    const int32_t* __restrict__ jump_copies = nullptr
) {
    (void)x_ref; (void)log_ref;
    if constexpr (HAS_COUPLED_LUT == 0 && ION_READOUT_MODE == 0) {
        (void)d_coupled_lut;
        if constexpr (!(HAS_DISCRETE_JUMPS && jump_cfg::REMAINDER_MODE == 1)) {
            (void)err_code_out;
        }
    }
    // 1. Load y[0..NV-1], validate positivity/finiteness, zero d[0..NV-1] across 32 lanes
    int local_ok = 1;
    for (int i = lane; i < NV; i += 32) {
        const double v = (i < MOL) ? x_in[i] : p_in[i - MOL];
        if (i < MOL ? !is_valid_species_conc(i, v) : !(v > 0.0 && isfinite(v))) local_ok = 0;
        sm.y[i] = v;
        sm.d[i] = 0.0;
    }
    if (lane < N_SHAFTS) sm.cw[lane] = cw_in[lane];
    if (lane == 0) sm.ok = 1;
    __syncwarp();
    if (!__all_sync(0xffffffffu, local_ok)) return false;

    // 2. Cooperative reduction over covalent site classes across all 32 lanes
    double s_cls[N_CLASSES];
    double w_cls[N_CLASSES][4];
    #pragma unroll
    for (int cls = 0; cls < N_CLASSES; ++cls) {
        s_cls[cls] = 0.0;
        w_cls[cls][0] = w_cls[cls][1] = w_cls[cls][2] = w_cls[cls][3] = 0.0;
    }

    if constexpr (TOTAL_SITES > 0 && SITE_FIRST >= 0) {
        #pragma unroll
        for (int cls = 0; cls < N_CLASSES; ++cls) {
            const int s_off = CLS_SITE_OFF[cls];
            const int s_cnt = CLS_SITE_CNT[cls];
            double sc = 0.0;
            double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
            for (int j = lane; j < s_cnt; j += 32) {
                const int g = s_off + j;
                const double sv = sm.y[SITE_FIRST + g];
                sc += sv * c_mark_weight[g];
                if constexpr (WORKLOAD_COMPETITION) {
                    d0 += c_demand[0][g] * sv;
                    d1 += c_demand[1][g] * sv;
                    d2 += c_demand[2][g] * sv;
                    d3 += c_demand[3][g] * sv;
                }
            }
            s_cls[cls] = warp_sum(sc);
            if constexpr (WORKLOAD_COMPETITION) {
                w_cls[cls][0] = warp_sum(d0);
                w_cls[cls][1] = warp_sum(d1);
                w_cls[cls][2] = warp_sum(d2);
                w_cls[cls][3] = warp_sum(d3);
            }
        }
    }

    // 3. Lane 0 computes lightweight collective team scalars & gate[N_GATES] (zero serial reactions!)
    //    When HAS_COUPLED_LUT == 1, lanes 0..2 evaluate the 3 sensor classes in parallel.
    if constexpr (HAS_COUPLED_LUT != 0) {
        if (lane == 0) {
            sm.ok = 1;
            double q_eff = q, pmf_eff = pmf;
            if constexpr (USE_SENSOR_FEEDBACK && IDX_REDOX_OX >= 0 && IDX_REDOX_RED >= 0 &&
                          IDX_PROTON_BOUND >= 0 && IDX_PROTON_FREE >= 0 && IDX_PROTON_PORT >= MOL) {
                q_eff = sm.y[IDX_REDOX_OX] / (sm.y[IDX_REDOX_OX] + sm.y[IDX_REDOX_RED]);
                pmf_eff += 1000.0 * thermal * log((sm.y[IDX_PROTON_BOUND] / sm.y[IDX_PROTON_FREE]) * (rest_h / sm.y[IDX_PROTON_PORT]));
            }
            double report = 0.0;
            if constexpr (USE_PRIMARY_CARRIER && IDX_CARRIER_PRIMARY >= 0) {
                report = sm.y[IDX_CARRIER_PRIMARY] * INV_TOTAL_CARRIER_PRIMARY - rest_carrier_primary;
            } else if constexpr (!USE_PRIMARY_CARRIER && IDX_CARRIER_FALLBACK >= 0) {
                report = sm.y[IDX_CARRIER_FALLBACK] * INV_TOTAL_CARRIER_FALLBACK - rest_carrier_fallback;
            }
            const double shared = (FINITE_ENERGY_MODE ? energy_redox_gain : redox_logit) * (q_eff - rest_q)
                                - carrier_report_logit * report;

            double shift[N_CLASSES];
            #pragma unroll
            for (int i = 0; i < N_CLASSES; ++i) {
                shift[i] = (TOTAL_SITES > 0) ? (site_logit * (s_cls[i] * c_inv_chain_totals[i] - c_setpoint[i])) : 0.0;
            }
            if constexpr (IDX_LIGAND_BOUND >= 0 && LIGAND_TEAM_CLASS >= 0 && LIGAND_TEAM_CLASS < N_CLASSES) {
                shift[LIGAND_TEAM_CLASS] -= engagement_logit * (sm.y[IDX_LIGAND_BOUND] * INV_TOTAL_LIGAND_CLASS - rest_bound);
            }
            if constexpr (PMF_TEAM_CLASS >= 0 && PMF_TEAM_CLASS < N_CLASSES) {
                if constexpr (ION_READOUT_MODE == ION_READOUT_SPLIT_BOUND_FRACTION &&
                              IDX_PROTON_BOUND >= 0 && IDX_PROTON_FREE >= 0) {
                    const double e_ion = logistic((pmf_eff - rest_pmf) * (0.001 * INV_THERMAL));
                    const double readout = eval_split_ion_readout(e_ion, sm.y[IDX_PROTON_BOUND], sm.y[IDX_PROTON_FREE]);
                    if (!isfinite(readout)) {
                        sm.ok = 0;
                    } else {
                        const double ion_gain = FINITE_ENERGY_MODE ? energy_proton_gain : pmf_logit;
                        shift[PMF_TEAM_CLASS] += ion_gain * readout;
                    }
                } else if constexpr (FINITE_ENERGY_MODE) {
                    shift[PMF_TEAM_CLASS] += energy_proton_gain * (logistic((pmf_eff - rest_pmf) * (0.001 * INV_THERMAL)) - 0.5);
                } else {
                    shift[PMF_TEAM_CLASS] += pmf_logit * tanh((pmf_eff - rest_pmf) / pmf_scale_mV);
                }
            }
            if (sm.ok) {
                #pragma unroll
                for (int i = 0; i < N_CLASSES; ++i) {
                    double loc = 0.0;
                    #pragma unroll
                    for (int m = 0; m < N_CLASSES; ++m) {
                        loc += c_mixture[i][m] * shift[m];
                    }
                    sm.a[i] = logistic(rest_logit + team_gain * (loc + shared) + fluctuation);
                }
            }
        }
        __syncwarp();
        if (!sm.ok) return false;

        // 3-lane parallel Hook A coupled-activity lookup (lanes 0, 1, 2)
        double p_loc[3];
        p_loc[0] = sm.a[0];
        p_loc[1] = sm.a[1];
        p_loc[2] = sm.a[2];
        double act_lane = 0.0;
        int lut_ok = 1;
        if (lane < 3) {
            lut_ok = eval_coupled_activity_one(d_coupled_lut, p_loc, lane, act_lane) ? 1 : 0;
        }
        if (!__all_sync(0xffffffffu, lut_ok)) {
            if (lane == 0) {
                sm.ok = -ERR_LUT_OUT_OF_DOMAIN;
                if (err_code_out) *err_code_out = ERR_LUT_OUT_OF_DOMAIN;
            }
            __syncwarp();
            return false;
        }
        __syncwarp();
        if (lane < 3) {
            sm.a[lane] = act_lane;
        }
        __syncwarp();

        if (lane == 0) {
            double mean = 0.0;
            #pragma unroll
            for (int i = 0; i < N_CLASSES; ++i) {
                mean += c_abundance[i] * sm.a[i];
            }
            sm.stimulus = mean;
            sm.ok = (mean >= 0.0 && mean <= 1.0) ? 1 : 0;

            if constexpr (WORKLOAD_COMPETITION && ACTIVITY_FACTOR_ENABLED && N_PAIRS > 0) {
                const double x_d = sm.y[IDX_DONOR], x_b = sm.y[IDX_BYPRODUCT];
                const double p_e = sm.y[IDX_ERASE_COSUB], x_p = sm.y[IDX_ERASE_PROD];
                constexpr double num_w = write_k_act + 1.0 - basal_act;
                constexpr double num_e = erase_k_act + basal_act;
                #pragma unroll
                for (int i = 0; i < N_CLASSES; ++i) {
                    sm.factor[i][0] = (c_budget[i][0] * num_w) /
                        ((c_half_sat[i][0] + w_cls[i][0] * x_d + w_cls[i][1] * x_b) * (write_k_act + 1.0 - sm.a[i]));
                    sm.factor[i][1] = (c_budget[i][1] * num_e) /
                        ((c_half_sat[i][1] + w_cls[i][2] * p_e + w_cls[i][3] * x_p) * (erase_k_act + sm.a[i]));
                }
            } else {
                if constexpr (WORKLOAD_COMPETITION && N_PAIRS > 0) {
                    const double x_d = sm.y[IDX_DONOR], x_b = sm.y[IDX_BYPRODUCT];
                    const double p_e = sm.y[IDX_ERASE_COSUB], x_p = sm.y[IDX_ERASE_PROD];
                    #pragma unroll
                    for (int i = 0; i < N_CLASSES; ++i) {
                        sm.factor[i][0] = c_budget[i][0] / (c_half_sat[i][0] + w_cls[i][0] * x_d + w_cls[i][1] * x_b);
                        sm.factor[i][1] = c_budget[i][1] / (c_half_sat[i][1] + w_cls[i][2] * p_e + w_cls[i][3] * x_p);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < N_CLASSES; ++i) { sm.factor[i][0] = 1.0; sm.factor[i][1] = 1.0; }
                }
                if constexpr (ACTIVITY_FACTOR_ENABLED) {
                    #pragma unroll
                    for (int i = 0; i < N_CLASSES; ++i) {
                        sm.factor[i][0] *= (write_k_act + 1.0 - basal_act) / (write_k_act + 1.0 - sm.a[i]);
                        sm.factor[i][1] *= (erase_k_act + basal_act) / (erase_k_act + sm.a[i]);
                    }
                }
            }

            static_assert(
                !POWER_BINDING_ENABLED || BINDING_EXPONENT == 1 || BINDING_EXPONENT == 2,
                "Unsupported BINDING_EXPONENT (must be 1 or 2 when POWER_BINDING_ENABLED)"
            );
            if constexpr (POWER_BINDING_ENABLED && IDX_BINDING_REG >= 0) {
                const double u = sm.y[IDX_BINDING_REG] * INV_BINDING_REF;
                sm.binding = (BINDING_EXPONENT == 1) ? u : (u * u);
            } else {
                sm.binding = 1.0;
            }
            if constexpr (RENEWAL_ENABLED && IDX_ENERGY_PORT >= MOL && IDX_REDUCTANT_PORT >= MOL && IDX_CARBON_PORT >= MOL) {
                const double da = sm.y[IDX_ENERGY_PORT] + c_renewal_K[0];
                const double da2 = da * da;
                const double num = sq(sq(c_renewal_ref[0])) * c_renewal_ref[1] * c_renewal_ref[2];
                const double den = (da2 * da2) * (sm.y[IDX_REDUCTANT_PORT] + c_renewal_K[1]) * (sm.y[IDX_CARBON_PORT] + c_renewal_K[2]);
                sm.renewal = num / den;
            } else {
                sm.renewal = 0.0;
            }

            sm.gate[0] = 1.0;
            if constexpr (IDX_ENERGY_PORT >= MOL) {
                sm.gate[1] = mean / (energy_half + sm.y[IDX_ENERGY_PORT]);
            } else {
                sm.gate[1] = mean;
            }
            sm.gate[2] = 1.0 - mean;
            if constexpr (IDX_ERASE_ENZYME >= 0) {
                sm.gate[3] = mean * sm.y[IDX_ERASE_ENZYME];
            } else {
                sm.gate[3] = mean;
            }
            #pragma unroll
            for (int i = 0; i < N_SHAFTS; ++i) {
                sm.gate[4 + N_SHAFTS + i] = sm.cw[i] * release_fraction;
                sm.gate[4 + i] = 1.0 - sm.gate[4 + N_SHAFTS + i];
            }
        }
        __syncwarp();
        if (sm.ok <= 0) return false;
    } else {
    if (lane == 0) {
        double q_eff = q, pmf_eff = pmf;
        if constexpr (USE_SENSOR_FEEDBACK && IDX_REDOX_OX >= 0 && IDX_REDOX_RED >= 0 &&
                      IDX_PROTON_BOUND >= 0 && IDX_PROTON_FREE >= 0 && IDX_PROTON_PORT >= MOL) {
            q_eff = sm.y[IDX_REDOX_OX] / (sm.y[IDX_REDOX_OX] + sm.y[IDX_REDOX_RED]);
            pmf_eff += 1000.0 * thermal * log((sm.y[IDX_PROTON_BOUND] / sm.y[IDX_PROTON_FREE]) * (rest_h / sm.y[IDX_PROTON_PORT]));
        }
        double report = 0.0;
        if constexpr (USE_PRIMARY_CARRIER && IDX_CARRIER_PRIMARY >= 0) {
            report = sm.y[IDX_CARRIER_PRIMARY] * INV_TOTAL_CARRIER_PRIMARY - rest_carrier_primary;
        } else if constexpr (!USE_PRIMARY_CARRIER && IDX_CARRIER_FALLBACK >= 0) {
            report = sm.y[IDX_CARRIER_FALLBACK] * INV_TOTAL_CARRIER_FALLBACK - rest_carrier_fallback;
        }
        const double shared = (FINITE_ENERGY_MODE ? energy_redox_gain : redox_logit) * (q_eff - rest_q)
                            - carrier_report_logit * report;

        double shift[N_CLASSES];
        #pragma unroll
        for (int i = 0; i < N_CLASSES; ++i) {
            shift[i] = (TOTAL_SITES > 0) ? (site_logit * (s_cls[i] * c_inv_chain_totals[i] - c_setpoint[i])) : 0.0;
        }
        if constexpr (IDX_LIGAND_BOUND >= 0 && LIGAND_TEAM_CLASS >= 0 && LIGAND_TEAM_CLASS < N_CLASSES) {
            shift[LIGAND_TEAM_CLASS] -= engagement_logit * (sm.y[IDX_LIGAND_BOUND] * INV_TOTAL_LIGAND_CLASS - rest_bound);
        }
        bool ion_ok = true;
        if constexpr (PMF_TEAM_CLASS >= 0 && PMF_TEAM_CLASS < N_CLASSES) {
            if constexpr (ION_READOUT_MODE == ION_READOUT_SPLIT_BOUND_FRACTION &&
                          IDX_PROTON_BOUND >= 0 && IDX_PROTON_FREE >= 0) {
                const double e_ion = logistic((pmf_eff - rest_pmf) * (0.001 * INV_THERMAL));
                const double readout = eval_split_ion_readout(e_ion, sm.y[IDX_PROTON_BOUND], sm.y[IDX_PROTON_FREE]);
                if (!isfinite(readout)) {
                    ion_ok = false;
                } else {
                    const double ion_gain = FINITE_ENERGY_MODE ? energy_proton_gain : pmf_logit;
                    shift[PMF_TEAM_CLASS] += ion_gain * readout;
                }
            } else if constexpr (FINITE_ENERGY_MODE) {
                shift[PMF_TEAM_CLASS] += energy_proton_gain * (logistic((pmf_eff - rest_pmf) * (0.001 * INV_THERMAL)) - 0.5);
            } else {
                shift[PMF_TEAM_CLASS] += pmf_logit * tanh((pmf_eff - rest_pmf) / pmf_scale_mV);
            }
        }

        double mean = 0.0;
        #pragma unroll
        for (int i = 0; i < N_CLASSES; ++i) {
            double loc = 0.0;
            #pragma unroll
            for (int m = 0; m < N_CLASSES; ++m) {
                loc += c_mixture[i][m] * shift[m];
            }
            sm.a[i] = logistic(rest_logit + team_gain * (loc + shared) + fluctuation);
            mean += c_abundance[i] * sm.a[i];
        }
        sm.stimulus = mean;
        sm.ok = (ion_ok && mean >= 0.0 && mean <= 1.0) ? 1 : 0;

        if constexpr (WORKLOAD_COMPETITION && ACTIVITY_FACTOR_ENABLED && N_PAIRS > 0) {
            const double x_d = sm.y[IDX_DONOR], x_b = sm.y[IDX_BYPRODUCT];
            const double p_e = sm.y[IDX_ERASE_COSUB], x_p = sm.y[IDX_ERASE_PROD];
            constexpr double num_w = write_k_act + 1.0 - basal_act;
            constexpr double num_e = erase_k_act + basal_act;
            #pragma unroll
            for (int i = 0; i < N_CLASSES; ++i) {
                sm.factor[i][0] = (c_budget[i][0] * num_w) /
                    ((c_half_sat[i][0] + w_cls[i][0] * x_d + w_cls[i][1] * x_b) * (write_k_act + 1.0 - sm.a[i]));
                sm.factor[i][1] = (c_budget[i][1] * num_e) /
                    ((c_half_sat[i][1] + w_cls[i][2] * p_e + w_cls[i][3] * x_p) * (erase_k_act + sm.a[i]));
            }
        } else {
            if constexpr (WORKLOAD_COMPETITION && N_PAIRS > 0) {
                const double x_d = sm.y[IDX_DONOR], x_b = sm.y[IDX_BYPRODUCT];
                const double p_e = sm.y[IDX_ERASE_COSUB], x_p = sm.y[IDX_ERASE_PROD];
                #pragma unroll
                for (int i = 0; i < N_CLASSES; ++i) {
                    sm.factor[i][0] = c_budget[i][0] / (c_half_sat[i][0] + w_cls[i][0] * x_d + w_cls[i][1] * x_b);
                    sm.factor[i][1] = c_budget[i][1] / (c_half_sat[i][1] + w_cls[i][2] * p_e + w_cls[i][3] * x_p);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < N_CLASSES; ++i) { sm.factor[i][0] = 1.0; sm.factor[i][1] = 1.0; }
            }
            if constexpr (ACTIVITY_FACTOR_ENABLED) {
                #pragma unroll
                for (int i = 0; i < N_CLASSES; ++i) {
                    sm.factor[i][0] *= (write_k_act + 1.0 - basal_act) / (write_k_act + 1.0 - sm.a[i]);
                    sm.factor[i][1] *= (erase_k_act + basal_act) / (erase_k_act + sm.a[i]);
                }
            }
        }

        static_assert(
            !POWER_BINDING_ENABLED || BINDING_EXPONENT == 1 || BINDING_EXPONENT == 2,
            "Unsupported BINDING_EXPONENT (must be 1 or 2 when POWER_BINDING_ENABLED)"
        );
        if constexpr (POWER_BINDING_ENABLED && IDX_BINDING_REG >= 0) {
            const double u = sm.y[IDX_BINDING_REG] * INV_BINDING_REF;
            sm.binding = (BINDING_EXPONENT == 1) ? u : (u * u);
        } else {
            sm.binding = 1.0;
        }
        if constexpr (RENEWAL_ENABLED && IDX_ENERGY_PORT >= MOL && IDX_REDUCTANT_PORT >= MOL && IDX_CARBON_PORT >= MOL) {
            const double da = sm.y[IDX_ENERGY_PORT] + c_renewal_K[0];
            const double da2 = da * da;
            const double num = sq(sq(c_renewal_ref[0])) * c_renewal_ref[1] * c_renewal_ref[2];
            const double den = (da2 * da2) * (sm.y[IDX_REDUCTANT_PORT] + c_renewal_K[1]) * (sm.y[IDX_CARBON_PORT] + c_renewal_K[2]);
            sm.renewal = num / den;
        } else {
            sm.renewal = 0.0;
        }

        sm.gate[0] = 1.0;
        if constexpr (IDX_ENERGY_PORT >= MOL) {
            sm.gate[1] = mean / (energy_half + sm.y[IDX_ENERGY_PORT]);
        } else {
            sm.gate[1] = mean;
        }
        sm.gate[2] = 1.0 - mean;
        if constexpr (IDX_ERASE_ENZYME >= 0) {
            sm.gate[3] = mean * sm.y[IDX_ERASE_ENZYME];
        } else {
            sm.gate[3] = mean;
        }
        #pragma unroll
        for (int i = 0; i < N_SHAFTS; ++i) {
            sm.gate[4 + N_SHAFTS + i] = sm.cw[i] * release_fraction;
            sm.gate[4 + i] = 1.0 - sm.gate[4 + N_SHAFTS + i];
        }
    }
    __syncwarp();
    if (!sm.ok) return false;
    }

    // 3.5. In evolving-remainder mode, subtract integer copies in-place so all continuous
    //      non-site reactions, continuous site write/erase pairs, and instantaneous heat
    //      operate strictly on continuous remainders y_rem = x - copies * QUANTUM_UM while
    //      signaling teams and workload factors (steps 2-3 above) read total x.
    if constexpr (HAS_DISCRETE_JUMPS && jump_cfg::REMAINDER_MODE == 1) {
        int rem_ok = (jump_copies != nullptr) ? 1 : 0;
        if (rem_ok) {
            for (int s = lane; s < N_JUMP_SPECIES; s += 32) {
                const int sp = static_cast<int>(c_jump_sp_idx[s]);
                const double y_rem = sm.y[sp] - static_cast<double>(jump_copies[s]) * QUANTUM_UM;
                if (!(y_rem > 0.0 && isfinite(y_rem))) {
                    rem_ok = 0;
                } else {
                    sm.y[sp] = y_rem;
                }
            }
        }
        __syncwarp();
        if (!__all_sync(0xffffffffu, rem_ok)) {
            if (lane == 0) {
                sm.ok = -ERR_JUMP_STEP_FAILED;
                if (err_code_out) *err_code_out = ERR_JUMP_STEP_FAILED;
            }
            __syncwarp();
            return false;
        }
    } else {
        (void)jump_copies;
    }

    // 4. All 32 lanes evaluate all non-site reactions in parallel
    const double bind_s = sm.binding;
    const double renew_s = sm.renewal;
    for (int slot = lane; slot < N_NONSITE_RXNS; slot += 32) {
        sm.ns_rate[slot] = compiled_eval_nonsite_one<NET_MODE>(
            slot, sm.y, sm.y + MOL, sm.gate, sm.cw, bind_s, renew_s,
            net_out, rc_soa, stride, b, h_scale
        );
    }

    // 5. All 32 lanes evaluate all covalent write/erase pairs in parallel
    double sum_W = 0.0, sum_E = 0.0;
    if constexpr (WARP_CONT_SITE_PAIRS_ACTIVE) {
        const double y_don = sm.y[IDX_DONOR], y_byp = sm.y[IDX_BYPRODUCT];
        const double y_ecs = sm.y[IDX_ERASE_COSUB], y_epr = sm.y[IDX_ERASE_PROD];
        const double y_enz = (IDX_ERASE_ENZYME >= 0)
            ? ((HAS_DISCRETE_JUMPS && jump_cfg::REMAINDER_MODE == 1) ? x_in[IDX_ERASE_ENZYME] : sm.y[IDX_ERASE_ENZYME])
            : 1.0;
        double mw_don[N_CLASSES], mw_byp[N_CLASSES], me_ecs[N_CLASSES], me_epr[N_CLASSES];
        #pragma unroll
        for (int c = 0; c < N_CLASSES; ++c) {
            const double mw = (1.0 - sm.a[c]) * sm.factor[c][0];
            const double me = (sm.a[c] * y_enz) * sm.factor[c][1];
            mw_don[c] = mw * y_don;
            mw_byp[c] = mw * y_byp;
            me_ecs[c] = me * y_ecs;
            me_epr[c] = me * y_epr;
        }
        double local_W = 0.0, local_E = 0.0;
        for (int pair = lane; pair < N_PAIRS; pair += 32) {
            const int cls = c_pair_cls[pair];
            const int lo = c_pair_lo[pair];
            const int hi = c_pair_hi[pair];
            const double y_lo = sm.y[lo], y_hi = sm.y[hi];
            const double W = (c_pair_aw_wf[pair] * y_lo) * mw_don[cls] - (c_pair_aw_wr[pair] * y_hi) * mw_byp[cls];
            const double E = (c_pair_ae_ef[pair] * y_hi) * me_ecs[cls] - (c_pair_ae_er[pair] * y_lo) * me_epr[cls];
            if constexpr (NET_MODE == 1) {
                const int w_idx = WRITE_FIRST + 2 * pair;
                net_out[w_idx] = W;
                net_out[w_idx + 1] = E;
            } else if constexpr (NET_MODE == 2) {
                const int w_idx = WRITE_FIRST + 2 * pair;
                acc_extent_soa(net_out, rc_soa, stride, b, w_idx, h_scale * W);
                acc_extent_soa(net_out, rc_soa, stride, b, w_idx + 1, h_scale * E);
            }
            sm.pair_net[pair] = W - E;
            local_W += W;
            local_E += E;
        }
        sum_W = warp_sum(local_W);
        sum_E = warp_sum(local_E);
    } else if constexpr (NET_MODE == 1 && N_PAIRS > 0) {
        for (int pair = lane; pair < N_PAIRS; pair += 32) {
            const int w_idx = WRITE_FIRST + 2 * pair;
            net_out[w_idx] = 0.0;
            net_out[w_idx + 1] = 0.0;
        }
    }
    __syncwarp();

    // 6. Zero-atomic deterministic CSR gather for all non-site species across 32 lanes
    for (int s = lane; s < N_NONSITE_SP; s += 32) {
        double acc = 0.0;
        for (int p = c_ns_sp_off[s]; p < c_ns_sp_off[s + 1]; ++p) {
            acc += c_ns_sp_stoich[p] * sm.ns_rate[c_ns_sp_slot[p]];
        }
        sm.d[c_ns_sp_id[s]] = acc;
    }

    // 7. Zero-atomic deterministic gather for all site patterns across 32 lanes
    if constexpr (WARP_CONT_SITE_PAIRS_ACTIVE && TOTAL_SITES > 0) {
        for (int s = lane; s < TOTAL_SITES; s += 32) {
            const int deg = c_pat_deg[s];
            double acc = 0.0;
            #pragma unroll
            for (int m = 0; m < MAX_PAT_DEG; ++m) {
                if (m < deg) {
                    const double pn = sm.pair_net[c_pat_pair[s][m]];
                    acc += (c_pat_sign[s][m] > 0) ? pn : -pn;
                }
            }
            sm.d[SITE_FIRST + s] = acc;
        }
        __syncwarp();
        if (lane == 0) {
            sm.d[IDX_DONOR] -= sum_W;
            sm.d[IDX_BYPRODUCT] += sum_W;
            sm.d[IDX_ERASE_COSUB] -= sum_E;
            sm.d[IDX_ERASE_PROD] += sum_E;
        }
    }
    __syncwarp();

    // 8. Cooperative heat & external work reduction across 32 lanes
    double h_loc = 0.0, w_loc = 0.0;
    if constexpr (COMPUTE_HEAT) {
        const double scale = 0.001 * gibbs_scale;
        if constexpr (!USE_CACHED_LOG) {
            for (int k = lane; k < NV; k += 32) {
                const double dk = sm.d[k];
                if (dk != 0.0) {
                    if (!(sm.y[k] > 0.0)) {
                        h_loc = __builtin_nan("");
                    } else {
                        const double e = -dk * (c_signal_mu[k] + log(sm.y[k])) * scale;
                        h_loc += e;
                        if (k >= MOL && c_port_external[k - MOL]) w_loc += e;
                    }
                }
            }
        } else {
            for (int i = lane; i < BND; i += 32) {
                const int k = MOL + i;
                const double dk = sm.d[k];
                if (dk != 0.0) {
                    const double e = -dk * (c_signal_mu[k] + log_p[i]) * scale;
                    h_loc += e;
                    if (c_port_external[i]) w_loc += e;
                }
            }
        }
    }
    const double h_tot = warp_sum(h_loc);
    const double w_tot = warp_sum(w_loc);
    if (lane == 0) {
        sm.heat = h_tot;
        sm.work = w_tot;
    }
    __syncwarp();
    if constexpr (COMPUTE_HEAT && USE_CACHED_LOG) {
        return isfinite(h_tot) && isfinite(w_tot);
    }
    return (h_tot >= -1.0e-13) && isfinite(h_tot) && isfinite(w_tot);
}

} // namespace cells_cuda_fused
