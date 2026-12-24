// Hook C: Optional hybrid continuous-ODE + discrete integer-molecule Poisson midpoint
// stepper with stateless counter-addressed SplitMix64 hazard channels, exact secant-
// reservoir detailed balance, deterministic tie-broken warp argmin reduction, and exact
// FMA-immune EFT energy/mass ledger closure.
//
// All discrete-jump instructions, SMEM arrays, and channel evaluations compile out
// completely via `if constexpr (HAS_DISCRETE_JUMPS)` when disabled (0-ULP invariance).
#pragma once

#include "common.cuh"

namespace cells_cuda_fused {

// Matches common.cuh::ERR_JUMP_STEP_FAILED / hooks.py::ERR_JUMP_STEP_FAILED (26).
constexpr int JUMP_ERR_STEP_FAILED = 26;
constexpr double JUMP_POS_INF = __builtin_huge_val();
constexpr double JUMP_QUIET_NAN = __builtin_nan("");

// Compile-time SMEM dimensions (single-element [1] sentinels when disabled).
constexpr int JUMP_SMEM_CH  = (HAS_DISCRETE_JUMPS && N_JUMP_CHANNELS > 0) ? N_JUMP_CHANNELS : 1;
constexpr int JUMP_SMEM_SP  = (HAS_DISCRETE_JUMPS && N_JUMP_SPECIES > 0) ? N_JUMP_SPECIES : 1;
constexpr int JUMP_SMEM_GRP = (HAS_DISCRETE_JUMPS && N_ACTIVITY_GROUPS > 0) ? N_ACTIVITY_GROUPS : 1;
constexpr int JUMP_SMEM_CLS = (HAS_DISCRETE_JUMPS && N_CLASSES > 0) ? N_CLASSES : 1;

// Typed coalesced SoA views for thread-per-cell discrete-jump state arrays.
template <typename T>
struct JumpSoA {
    T* __restrict__ ptr;
    int stride;
    __device__ __forceinline__ T& operator[](int i) const {
        return ptr[static_cast<ptrdiff_t>(i) * stride];
    }
};

template <typename T>
struct ConstJumpSoA {
    const T* __restrict__ ptr;
    int stride;
    __device__ __forceinline__ const T& operator[](int i) const {
        return ptr[static_cast<ptrdiff_t>(i) * stride];
    }
};

// ---------------------------------------------------------------------------
// Stateless counter-addressed SplitMix64 PRNG (0-ULP match to hooks.py)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint64_t splitmix64_step(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

__device__ __forceinline__ double splitmix64_u01(
    uint64_t key,
    uint32_t ch,
    uint32_t ord,
    uint64_t salt = JUMP_PRNG_SALT
) {
    const uint64_t tag = (static_cast<uint64_t>(ch) << 32) | static_cast<uint64_t>(ord);
    const uint64_t mixed = splitmix64_step(tag + salt);
    const uint64_t w = splitmix64_step(key ^ mixed);
    // FMA-immune round-to-nearest-even matching Python `(float(w >> 11) + 0.5) * (2.0**-53)`.
    return __dmul_rn(__dadd_rn(static_cast<double>(w >> 11), 0.5), 0x1.0p-53);
}

__device__ __forceinline__ double splitmix64_exp_threshold(
    uint64_t key,
    uint32_t ch,
    uint32_t ord,
    uint64_t salt = JUMP_PRNG_SALT
) {
    return -log(splitmix64_u01(key, ch, ord, salt));
}

// ---------------------------------------------------------------------------
// Fail-safe secant logarithmic mean & reservoir factor
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool secant_mean_log_checked(double z, double delta, double &out) {
    const double z_end = z + delta;
    if (!(isfinite(z) && isfinite(delta) && isfinite(z_end) && z > 0.0 && z_end > 0.0)) {
        out = JUMP_QUIET_NAN;
        return false;
    }
    const double d = delta / z;
    double ml = 0.0;
    if (fabs(d) < 1.0e-3) {
        ml = log(z) + d * (0.5 + d * ((-1.0 / 6.0) + d * ((1.0 / 12.0) + d * (-0.05 + d * (1.0 / 30.0)))));
    } else {
        ml = log(z) + ((1.0 + d) * log1p(d) - d) / d;
    }
    if (!isfinite(ml)) {
        out = JUMP_QUIET_NAN;
        return false;
    }
    out = ml;
    return true;
}

__device__ __forceinline__ double secant_reservoir(double z, double delta) {
    double ml = 0.0;
    if (!secant_mean_log_checked(z, delta, ml)) {
        return JUMP_QUIET_NAN;
    }
    const double r = exp(ml);
    return isfinite(r) ? r : JUMP_QUIET_NAN;
}

// ---------------------------------------------------------------------------
// Deterministic warp-level reductions (5-step butterfly + lane-0 broadcast)
// ---------------------------------------------------------------------------

// Minimizes (h_val, ch_val) with strict ascending channel tie-breaking:
//   (oh < h_val) || (oh == h_val && och < ch_val)
// Matches ascending serial scan e = 0..N-1 bit-for-bit.
__device__ __forceinline__ void warp_argmin(
    double h_val,
    int ch_val,
    double &min_h,
    int &min_ch
) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const double oh = __shfl_down_sync(0xFFFFFFFFu, h_val, offset);
        const int och = __shfl_down_sync(0xFFFFFFFFu, ch_val, offset);
        if ((oh < h_val) || (oh == h_val && och < ch_val)) {
            h_val = oh;
            ch_val = och;
        }
    }
    min_h = __shfl_sync(0xFFFFFFFFu, h_val, 0);
    min_ch = __shfl_sync(0xFFFFFFFFu, ch_val, 0);
}

// Returns the lowest-lane non-zero error code across the warp (0 if all lanes are 0).
__device__ __forceinline__ int warp_first_nonzero(int err) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const int other = __shfl_down_sync(0xFFFFFFFFu, err, offset);
        if (err == 0 && other != 0) err = other;
    }
    return __shfl_sync(0xFFFFFFFFu, err, 0);
}

// ---------------------------------------------------------------------------
// Warp SMEM state, compact scalar audit stats, and bounded forensic log helper
// ---------------------------------------------------------------------------

// Embedded inside WarpSwimSmem.
// Footprint: 16,776 B (16.38 KiB) for (768 ch, 80 sp, 48 grp, 3 cls); 80 B when disabled.
struct WarpJumpSmem {
    double remaining[JUMP_SMEM_CH];
    double rate[JUMP_SMEM_CH];
    double rem_conc[JUMP_SMEM_SP];
    double group_act[JUMP_SMEM_GRP];
    double work_den[JUMP_SMEM_CLS][2];
    double erase_enz;
    double min_h;
    uint32_t fired[JUMP_SMEM_CH];
    int32_t copies[JUMP_SMEM_SP];
    int min_ch;
    int rc;
};

struct JumpAuxStats {
    double jump_heat_tot;
    double jump_heat_err;
    double min_jump_heat;
    uint32_t total_jumps;
    int max_sub_iters;

    __device__ __forceinline__ void init() {
        jump_heat_tot = 0.0;
        jump_heat_err = 0.0;
        min_jump_heat = JUMP_POS_INF;
        total_jumps = 0u;
        max_sub_iters = 0;
    }
};

struct JumpLogView {
    double* __restrict__ log_out;   // [B, max_jump_log, 2] or nullptr
    int* __restrict__ counts;       // [B] or nullptr
    int* __restrict__ overflow;     // [B] or nullptr (set to 1 on overflow)
    int max_jump_log;
    int b;
};

__device__ __forceinline__ void record_jump_log(
    const JumpLogView &log_view,
    double t_now,
    int e_win
) {
    if (log_view.max_jump_log <= 0 || !log_view.log_out || !log_view.counts) {
        return;
    }
    const int idx = log_view.counts[log_view.b];
    if (idx < log_view.max_jump_log) {
        double* dst = log_view.log_out
            + (static_cast<size_t>(log_view.b) * static_cast<size_t>(log_view.max_jump_log)
               + static_cast<size_t>(idx)) * 2u;
        dst[0] = t_now;
        dst[1] = static_cast<double>(e_win);
        log_view.counts[log_view.b] = idx + 1;
    } else if (log_view.overflow) {
        log_view.overflow[log_view.b] = 1;
    }
}

__device__ __forceinline__ void record_jump_log(
    double* __restrict__ log_out,
    int* __restrict__ counts,
    int* __restrict__ overflow,
    int max_jump_log,
    int b,
    double t_now,
    int e_win
) {
    record_jump_log(JumpLogView{log_out, counts, overflow, max_jump_log, b}, t_now, e_win);
}

// ---------------------------------------------------------------------------
// State initialization and coalesced warp SMEM load/store helpers
// ---------------------------------------------------------------------------

template <typename XArr, typename RemArr, typename FiredArr, typename CopiesArr, typename RemConcArr>
__device__ __forceinline__ bool init_jump_state_thread(
    XArr x_init,
    uint64_t prng_key,
    RemArr remaining,
    FiredArr fired,
    CopiesArr copies,
    RemConcArr rem_conc,
    JumpAuxStats &stats
) {
    stats.init();
    if constexpr (!HAS_DISCRETE_JUMPS) {
        (void)x_init; (void)prng_key; (void)remaining; (void)fired;
        (void)copies; (void)rem_conc;
        return true;
    } else {
        for (int s = 0; s < N_JUMP_SPECIES; ++s) {
            const int sp = static_cast<int>(c_jump_sp_idx[s]);
            const int32_t cp = c_jump_init_copies[s];
            const double rem = x_init[sp] - static_cast<double>(cp) * QUANTUM_UM;
            if (!(cp >= 0 && isfinite(rem) && rem > 0.0)) {
                return false;
            }
            copies[s] = cp;
            rem_conc[s] = rem;
        }
        for (int e = 0; e < N_JUMP_CHANNELS; ++e) {
            fired[e] = 0u;
            const double haz = splitmix64_exp_threshold(
                prng_key,
                JUMP_PRNG_CH_OFFSET + static_cast<uint32_t>(e),
                0u
            );
            if (!(isfinite(haz) && haz >= 0.0)) {
                return false;
            }
            remaining[e] = haz;
        }
        return true;
    }
}

__device__ __forceinline__ void load_jump_smem_warp(
    int lane,
    WarpJumpSmem &js,
    const double* __restrict__ g_remaining,
    const uint32_t* __restrict__ g_fired,
    const int32_t* __restrict__ g_copies,
    const double* __restrict__ g_rem_conc,
    int B,
    int b
) {
    if constexpr (!HAS_DISCRETE_JUMPS) {
        (void)lane; (void)js; (void)g_remaining; (void)g_fired;
        (void)g_copies; (void)g_rem_conc; (void)B; (void)b;
        return;
    } else {
        for (int e = lane; e < N_JUMP_CHANNELS; e += 32) {
            const size_t idx = static_cast<size_t>(e) * static_cast<size_t>(B) + static_cast<size_t>(b);
            js.remaining[e] = g_remaining[idx];
            js.fired[e] = g_fired[idx];
        }
        for (int s = lane; s < N_JUMP_SPECIES; s += 32) {
            const size_t idx = static_cast<size_t>(s) * static_cast<size_t>(B) + static_cast<size_t>(b);
            js.copies[s] = g_copies[idx];
            js.rem_conc[s] = g_rem_conc[idx];
        }
        __syncwarp();
    }
}

__device__ __forceinline__ void store_jump_smem_warp(
    int lane,
    const WarpJumpSmem &js,
    double* __restrict__ g_remaining,
    uint32_t* __restrict__ g_fired,
    int32_t* __restrict__ g_copies,
    double* __restrict__ g_rem_conc,
    int B,
    int b
) {
    if constexpr (!HAS_DISCRETE_JUMPS) {
        (void)lane; (void)js; (void)g_remaining; (void)g_fired;
        (void)g_copies; (void)g_rem_conc; (void)B; (void)b;
        return;
    } else {
        for (int e = lane; e < N_JUMP_CHANNELS; e += 32) {
            const size_t idx = static_cast<size_t>(e) * static_cast<size_t>(B) + static_cast<size_t>(b);
            g_remaining[idx] = js.remaining[e];
            g_fired[idx] = js.fired[e];
        }
        for (int s = lane; s < N_JUMP_SPECIES; s += 32) {
            const size_t idx = static_cast<size_t>(s) * static_cast<size_t>(B) + static_cast<size_t>(b);
            g_copies[idx] = js.copies[s];
            g_rem_conc[idx] = js.rem_conc[s];
        }
    }
}

// ---------------------------------------------------------------------------
// Default half-transfer midpoint group-activity & workload-factor evaluators
// ---------------------------------------------------------------------------

struct IdentityCoupledActivity {
    __device__ __forceinline__ int operator()(
        const double* __restrict__ p_uncoupled,
        int cls,
        double &act_out
    ) const {
        act_out = p_uncoupled[cls];
        return 0;
    }
};

// Thread-per-cell group activity and workload factor evaluation at (x_mid, p_mid).
// Accepts an optional CoupledActFn mapping uncoupled p[N_CLASSES] -> coupled activity
// (e.g. Hook A LUT); defaults to uncoupled IdentityCoupledActivity.
template <typename XArr, typename CoupledActFn = IdentityCoupledActivity>
__device__ __forceinline__ int eval_jump_group_modifiers_thread(
    XArr x_mid,
    const double* __restrict__ p_mid,
    double pmf_mid,
    double q_mid,
    double fluctuation,
    double* __restrict__ group_act_out,
    double (*work_factor_out)[2],
    double &erase_enz_out,
    CoupledActFn coupled_fn = CoupledActFn{},
    bool use_custom_pmf_shift = false,
    double custom_pmf_shift = 0.0
) {
    if constexpr (!HAS_DISCRETE_JUMPS) {
        (void)x_mid; (void)p_mid; (void)pmf_mid; (void)q_mid; (void)fluctuation;
        (void)group_act_out; (void)work_factor_out; (void)erase_enz_out;
        (void)coupled_fn; (void)use_custom_pmf_shift; (void)custom_pmf_shift;
        return 0;
    } else {
        double q_eff = q_mid;
        double pmf_eff = pmf_mid;
        if constexpr (USE_SENSOR_FEEDBACK && IDX_REDOX_OX >= 0 && IDX_REDOX_RED >= 0 &&
                      IDX_PROTON_BOUND >= 0 && IDX_PROTON_FREE >= 0 && IDX_PROTON_PORT >= MOL) {
            q_eff = x_mid[IDX_REDOX_OX] / (x_mid[IDX_REDOX_OX] + x_mid[IDX_REDOX_RED]);
            pmf_eff += 1000.0 * thermal * log(
                (x_mid[IDX_PROTON_BOUND] / x_mid[IDX_PROTON_FREE]) * (rest_h / p_mid[IDX_PROTON_PORT - MOL])
            );
        }
        double report = 0.0;
        if constexpr (USE_PRIMARY_CARRIER && IDX_CARRIER_PRIMARY >= 0) {
            report = x_mid[IDX_CARRIER_PRIMARY] * INV_TOTAL_CARRIER_PRIMARY - rest_carrier_primary;
        } else if constexpr (!USE_PRIMARY_CARRIER && IDX_CARRIER_FALLBACK >= 0) {
            report = x_mid[IDX_CARRIER_FALLBACK] * INV_TOTAL_CARRIER_FALLBACK - rest_carrier_fallback;
        }
        const double shared = (FINITE_ENERGY_MODE ? energy_redox_gain : redox_logit) * (q_eff - rest_q)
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
                    const double s = x_mid[SITE_FIRST + g];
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
            shift[LIGAND_TEAM_CLASS] -= engagement_logit * (x_mid[IDX_LIGAND_BOUND] * INV_TOTAL_LIGAND_CLASS - rest_bound);
        }
        if constexpr (PMF_TEAM_CLASS >= 0 && PMF_TEAM_CLASS < N_CLASSES) {
            if (use_custom_pmf_shift) {
                shift[PMF_TEAM_CLASS] += custom_pmf_shift;
            } else if constexpr (FINITE_ENERGY_MODE) {
                shift[PMF_TEAM_CLASS] += energy_proton_gain * (logistic((pmf_eff - rest_pmf) * (0.001 * INV_THERMAL)) - 0.5);
            } else {
                shift[PMF_TEAM_CLASS] += pmf_logit * tanh((pmf_eff - rest_pmf) / pmf_scale_mV);
            }
        }

        if constexpr (WORKLOAD_COMPETITION && IDX_DONOR >= 0 && IDX_BYPRODUCT >= 0 &&
                      IDX_ERASE_COSUB >= 0 && IDX_ERASE_PROD >= 0) {
            const double x_d = x_mid[IDX_DONOR];
            const double x_b = x_mid[IDX_BYPRODUCT];
            const double p_e = (IDX_ERASE_COSUB < MOL) ? x_mid[IDX_ERASE_COSUB] : p_mid[IDX_ERASE_COSUB - MOL];
            const double x_p = x_mid[IDX_ERASE_PROD];
            #pragma unroll
            for (int i = 0; i < N_CLASSES; ++i) {
                work_factor_out[i][0] = c_budget[i][0] / (c_half_sat[i][0] + w[i][0] * x_d + w[i][1] * x_b);
                work_factor_out[i][1] = c_budget[i][1] / (c_half_sat[i][1] + w[i][2] * p_e + w[i][3] * x_p);
            }
        } else {
            (void)w;
            #pragma unroll
            for (int i = 0; i < N_CLASSES; ++i) {
                work_factor_out[i][0] = 1.0;
                work_factor_out[i][1] = 1.0;
            }
        }

        if constexpr (IDX_ERASE_ENZYME >= 0) {
            erase_enz_out = x_mid[IDX_ERASE_ENZYME];
        } else {
            erase_enz_out = 1.0;
        }

        for (int g = 0; g < N_ACTIVITY_GROUPS; ++g) {
            double p_unc[N_CLASSES];
            #pragma unroll
            for (int i = 0; i < N_CLASSES; ++i) {
                double loc = 0.0;
                #pragma unroll
                for (int m = 0; m < N_CLASSES; ++m) {
                    loc += c_mixture[i][m] * (shift[m] + c_jump_grp_shift[g][m]);
                }
                p_unc[i] = logistic(rest_logit + team_gain * (loc + shared) + fluctuation);
            }
            const int cls_g = static_cast<int>(c_jump_grp_cls[g]);
            double act_g = 0.0;
            const int c_rc = coupled_fn(p_unc, cls_g, act_g);
            if (c_rc != 0) return c_rc;
            if (!isfinite(act_g)) return JUMP_ERR_STEP_FAILED;
            group_act_out[g] = act_g;
        }
        return 0;
    }
}

// 32-lane warp-parallel group activity and workload factor evaluation at (x_mid, p_mid).
// Distributes site reductions and all N_ACTIVITY_GROUPS calls across all 32 lanes.
template <typename CoupledActFn = IdentityCoupledActivity>
__device__ __noinline__ int eval_jump_group_modifiers_warp(
    int lane,
    const double* __restrict__ x_mid,
    const double* __restrict__ p_mid,
    double pmf_mid,
    double q_mid,
    double fluctuation,
    WarpJumpSmem &js,
    CoupledActFn coupled_fn = CoupledActFn{},
    bool use_custom_pmf_shift = false,
    double custom_pmf_shift = 0.0
) {
    if constexpr (!HAS_DISCRETE_JUMPS) {
        (void)lane; (void)x_mid; (void)p_mid; (void)pmf_mid; (void)q_mid;
        (void)fluctuation; (void)js; (void)coupled_fn;
        (void)use_custom_pmf_shift; (void)custom_pmf_shift;
        return 0;
    } else {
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
                    const double sv = x_mid[SITE_FIRST + g];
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

        double shared = 0.0;
        double shift[N_CLASSES];
        #pragma unroll
        for (int i = 0; i < N_CLASSES; ++i) shift[i] = 0.0;

        if (lane == 0) {
            double q_eff = q_mid;
            double pmf_eff = pmf_mid;
            if constexpr (USE_SENSOR_FEEDBACK && IDX_REDOX_OX >= 0 && IDX_REDOX_RED >= 0 &&
                          IDX_PROTON_BOUND >= 0 && IDX_PROTON_FREE >= 0 && IDX_PROTON_PORT >= MOL) {
                q_eff = x_mid[IDX_REDOX_OX] / (x_mid[IDX_REDOX_OX] + x_mid[IDX_REDOX_RED]);
                pmf_eff += 1000.0 * thermal * log(
                    (x_mid[IDX_PROTON_BOUND] / x_mid[IDX_PROTON_FREE]) * (rest_h / p_mid[IDX_PROTON_PORT - MOL])
                );
            }
            double report = 0.0;
            if constexpr (USE_PRIMARY_CARRIER && IDX_CARRIER_PRIMARY >= 0) {
                report = x_mid[IDX_CARRIER_PRIMARY] * INV_TOTAL_CARRIER_PRIMARY - rest_carrier_primary;
            } else if constexpr (!USE_PRIMARY_CARRIER && IDX_CARRIER_FALLBACK >= 0) {
                report = x_mid[IDX_CARRIER_FALLBACK] * INV_TOTAL_CARRIER_FALLBACK - rest_carrier_fallback;
            }
            shared = (FINITE_ENERGY_MODE ? energy_redox_gain : redox_logit) * (q_eff - rest_q)
                   - carrier_report_logit * report;

            #pragma unroll
            for (int i = 0; i < N_CLASSES; ++i) {
                shift[i] = (TOTAL_SITES > 0)
                    ? (site_logit * (s_cls[i] * c_inv_chain_totals[i] - c_setpoint[i]))
                    : 0.0;
            }
            if constexpr (IDX_LIGAND_BOUND >= 0 && LIGAND_TEAM_CLASS >= 0 && LIGAND_TEAM_CLASS < N_CLASSES) {
                shift[LIGAND_TEAM_CLASS] -= engagement_logit * (x_mid[IDX_LIGAND_BOUND] * INV_TOTAL_LIGAND_CLASS - rest_bound);
            }
            if constexpr (PMF_TEAM_CLASS >= 0 && PMF_TEAM_CLASS < N_CLASSES) {
                if (use_custom_pmf_shift) {
                    shift[PMF_TEAM_CLASS] += custom_pmf_shift;
                } else if constexpr (FINITE_ENERGY_MODE) {
                    shift[PMF_TEAM_CLASS] += energy_proton_gain * (logistic((pmf_eff - rest_pmf) * (0.001 * INV_THERMAL)) - 0.5);
                } else {
                    shift[PMF_TEAM_CLASS] += pmf_logit * tanh((pmf_eff - rest_pmf) / pmf_scale_mV);
                }
            }

            if constexpr (WORKLOAD_COMPETITION && IDX_DONOR >= 0 && IDX_BYPRODUCT >= 0 &&
                          IDX_ERASE_COSUB >= 0 && IDX_ERASE_PROD >= 0) {
                const double x_d = x_mid[IDX_DONOR];
                const double x_b = x_mid[IDX_BYPRODUCT];
                const double p_e = (IDX_ERASE_COSUB < MOL) ? x_mid[IDX_ERASE_COSUB] : p_mid[IDX_ERASE_COSUB - MOL];
                const double x_p = x_mid[IDX_ERASE_PROD];
                #pragma unroll
                for (int i = 0; i < N_CLASSES; ++i) {
                    js.work_den[i][0] = c_budget[i][0] / (c_half_sat[i][0] + w_cls[i][0] * x_d + w_cls[i][1] * x_b);
                    js.work_den[i][1] = c_budget[i][1] / (c_half_sat[i][1] + w_cls[i][2] * p_e + w_cls[i][3] * x_p);
                }
            } else {
                (void)w_cls;
                #pragma unroll
                for (int i = 0; i < N_CLASSES; ++i) {
                    js.work_den[i][0] = 1.0;
                    js.work_den[i][1] = 1.0;
                }
            }

            if constexpr (IDX_ERASE_ENZYME >= 0) {
                js.erase_enz = x_mid[IDX_ERASE_ENZYME];
            } else {
                js.erase_enz = 1.0;
            }
        }

        // Broadcast lane-0 scalars to all 32 lanes with zero extra SMEM
        shared = __shfl_sync(0xFFFFFFFFu, shared, 0);
        #pragma unroll
        for (int i = 0; i < N_CLASSES; ++i) {
            shift[i] = __shfl_sync(0xFFFFFFFFu, shift[i], 0);
        }

        int lane_err = 0;
        for (int g = lane; g < N_ACTIVITY_GROUPS; g += 32) {
            double p_unc[N_CLASSES];
            #pragma unroll
            for (int i = 0; i < N_CLASSES; ++i) {
                double loc = 0.0;
                #pragma unroll
                for (int m = 0; m < N_CLASSES; ++m) {
                    loc += c_mixture[i][m] * (shift[m] + c_jump_grp_shift[g][m]);
                }
                p_unc[i] = logistic(rest_logit + team_gain * (loc + shared) + fluctuation);
            }
            const int cls_g = static_cast<int>(c_jump_grp_cls[g]);
            double act_g = 0.0;
            const int c_rc = coupled_fn(p_unc, cls_g, act_g);
            if (c_rc != 0) {
                if (lane_err == 0) lane_err = c_rc;
            } else if (!isfinite(act_g)) {
                if (lane_err == 0) lane_err = JUMP_ERR_STEP_FAILED;
            } else {
                js.group_act[g] = act_g;
            }
        }
        const int out_rc = warp_first_nonzero(lane_err);
        __syncwarp();
        return out_rc;
    }
}

// ---------------------------------------------------------------------------
// Exact half-transfer midpoint propensity & discrete jump firing
// ---------------------------------------------------------------------------

// Evaluates exact half-transfer midpoint propensity for directed channel `e`.
// Preserves discrete detailed balance ln(r_fwd / r_rev) = -dG_jump / k_B T to machine precision.
// Matches hooks.py::eval_jump_channel_propensity.
template <bool APPLY_ACTIVITY_FACTOR = (ACTIVITY_FACTOR_ENABLED != 0),
          typename XArr, typename CopiesArr>
__device__ __forceinline__ bool eval_jump_channel_propensity(
    int e,
    XArr x_mid,
    const double* __restrict__ p_mid,
    CopiesArr copies,
    const double* __restrict__ group_act,
    const double (*work_factor)[2],
    double erase_enzyme_conc,
    double &rate_out
) {
    if constexpr (!HAS_DISCRETE_JUMPS) {
        (void)e; (void)x_mid; (void)p_mid; (void)copies;
        (void)group_act; (void)work_factor; (void)erase_enzyme_conc;
        rate_out = 0.0;
        return true;
    } else {
        const int src = static_cast<int>(c_jump_src[e]);
        const int32_t cp = copies[src];
        if (cp < 0) {
            rate_out = JUMP_QUIET_NAN;
            return false;
        }
        if (cp == 0) {
            rate_out = 0.0;
            return true;
        }

        const int src_sp = static_cast<int>(c_jump_sp_idx[src]);
        const double r_site = secant_reservoir(x_mid[src_sp], -QUANTUM_UM);
        if (!(isfinite(r_site) && r_site > 0.0)) {
            rate_out = JUMP_QUIET_NAN;
            return false;
        }

        const int cin = static_cast<int>(c_jump_cin[e]);
        double r_cof = 1.0;
        if (cin >= 0) {
            if (cin < MOL) {
                const double xc_val = x_mid[cin];
                if (!(isfinite(xc_val) && xc_val > 0.0)) {
                    rate_out = JUMP_QUIET_NAN;
                    return false;
                }
                if (xc_val <= QUANTUM_UM) {
                    rate_out = 0.0;
                    return true;
                }
                r_cof = secant_reservoir(xc_val, -QUANTUM_UM);
            } else {
                r_cof = p_mid[cin - MOL];
            }
            if (!(isfinite(r_cof) && r_cof > 0.0)) {
                rate_out = JUMP_QUIET_NAN;
                return false;
            }
        }

        const int grp = static_cast<int>(c_jump_grp[e]);
        const double a_c = group_act[grp];
        if (!isfinite(a_c)) {
            rate_out = JUMP_QUIET_NAN;
            return false;
        }

        const int cls_id = static_cast<int>(c_jump_cls[e]);
        const int direc = static_cast<int>(c_jump_dir[e]);
        const double wf = work_factor ? work_factor[cls_id][direc] : 1.0;
        double mod = 0.0;
        if (direc == 0) {
            mod = (1.0 - a_c) * wf;
            if constexpr (APPLY_ACTIVITY_FACTOR) {
                constexpr double num_w = write_k_act + 1.0 - basal_act;
                mod *= num_w / (write_k_act + 1.0 - a_c);
            }
        } else {
            mod = (a_c * erase_enzyme_conc) * wf;
            if constexpr (APPLY_ACTIVITY_FACTOR) {
                constexpr double num_e = erase_k_act + basal_act;
                mod *= num_e / (erase_k_act + a_c);
            }
        }

        const double rate = c_jump_rate_const[e] * mod * r_site * r_cof;
        if (!(isfinite(rate) && rate >= 0.0)) {
            rate_out = JUMP_QUIET_NAN;
            return false;
        }
        rate_out = rate;
        return true;
    }
}

// Executes one discrete molecular jump on channel `e_win`:
//   - Verifies copies[src] > 0 and positive post-jump concentrations (fail closed).
//   - Books exact internal-species secant jump heat into `disc_signal`, external-port
//     bath work into `disc_exchange` + `(additional_bath, additional_bath_err)`, and all
//     port molar deltas (+/- 0.001 * QUANTUM_UM) into `correction[port]` (matching
//     `channel_heat_physical` with zero double-counting).
//   - Updates discrete site concentrations exactly as `copies[s] * QUANTUM_UM + rem_conc[s]`
//     with `xc = 0.0`, internal cofactors via FMA-immune `plus(x[c], xc[c], +/- QUANTUM_UM)`,
//     and refreshes `log_x`/`inv_x` for the 2-4 touched species when `FAST_LOG`.
//   - Accumulates parent reaction extent when `TRACK_EXTENTS`.
//   - Draws next Exp(1) threshold via stateless SplitMix64 (`++fired[e_win]`).
template <bool TRACK_EXTENTS, bool FAST_LOG,
          typename XArr, typename XcArr, typename LogArr, typename InvArr,
          typename CopiesArr, typename RemConcArr, typename RemArr, typename FiredArr>
__device__ __forceinline__ bool jump_fire_common(
    int e_win,
    double t_now,
    XArr x,
    XcArr xc,
    LogArr log_x,
    InvArr inv_x,
    const double* __restrict__ p_mid,
    const double* __restrict__ log_p_mid,
    CopiesArr copies,
    RemConcArr rem_conc,
    RemArr remaining,
    FiredArr fired,
    double* __restrict__ correction,
    double &disc_signal,
    double &disc_exchange,
    double &additional_bath,
    double &additional_bath_err,
    double &signal_mid,
    double &signal_mid_err,
    double &min_bio,
    double* __restrict__ reactions_soa,
    double* __restrict__ rc_soa,
    int stride,
    int b,
    uint64_t prng_key,
    JumpAuxStats &stats,
    const JumpLogView &log_view
) {
    if constexpr (!HAS_DISCRETE_JUMPS) {
        (void)e_win; (void)t_now; (void)x; (void)xc; (void)log_x; (void)inv_x;
        (void)p_mid; (void)log_p_mid; (void)copies; (void)rem_conc;
        (void)remaining; (void)fired; (void)correction;
        (void)disc_signal; (void)disc_exchange;
        (void)additional_bath; (void)additional_bath_err;
        (void)signal_mid; (void)signal_mid_err; (void)min_bio;
        (void)reactions_soa; (void)rc_soa; (void)stride; (void)b;
        (void)prng_key; (void)stats; (void)log_view;
        return true;
    } else {
        if (e_win < 0 || e_win >= N_JUMP_CHANNELS) {
            return false;
        }
        const int src = static_cast<int>(c_jump_src[e_win]);
        const int dst = static_cast<int>(c_jump_dst[e_win]);
        const int32_t old_src_cp = copies[src];
        if (old_src_cp <= 0) {
            return false;
        }

        const int src_sp = static_cast<int>(c_jump_sp_idx[src]);
        const int dst_sp = static_cast<int>(c_jump_sp_idx[dst]);
        const int cin = static_cast<int>(c_jump_cin[e_win]);
        const int cout = static_cast<int>(c_jump_cout[e_win]);
        const double q = QUANTUM_UM;
        const double chem_scale = 0.001 * gibbs_scale;

        const double x_src = x[src_sp];
        const double x_dst = x[dst_sp];

        double ml_src = 0.0, ml_dst = 0.0;
        if (!secant_mean_log_checked(x_src, -q, ml_src) ||
            !secant_mean_log_checked(x_dst, +q, ml_dst)) {
            return false;
        }

        double j_heat_int = 0.0;
        double j_heat_ports = 0.0;
        double j_exch = 0.0;

        j_heat_int += -chem_scale * (-q) * (c_signal_mu[src_sp] + ml_src);
        j_heat_int += -chem_scale * (+q) * (c_signal_mu[dst_sp] + ml_dst);

        int pk_in = -1;
        if (cin >= 0) {
            if (cin < MOL) {
                double ml_cin = 0.0;
                if (!secant_mean_log_checked(x[cin], -q, ml_cin)) {
                    return false;
                }
                j_heat_int += -chem_scale * (-q) * (c_signal_mu[cin] + ml_cin);
            } else {
                pk_in = cin - MOL;
                if (!(isfinite(p_mid[pk_in]) && p_mid[pk_in] > 0.0)) {
                    return false;
                }
                const double lp = (FAST_LOG && log_p_mid) ? log_p_mid[pk_in] : log(p_mid[pk_in]);
                const double ep = -chem_scale * (-q) * (c_signal_mu[cin] + lp);
                j_heat_ports += ep;
                if (c_port_external[pk_in] != 0) {
                    j_exch += ep;
                }
            }
        }

        int pk_out = -1;
        if (cout >= 0) {
            if (cout < MOL) {
                double ml_cout = 0.0;
                if (!secant_mean_log_checked(x[cout], +q, ml_cout)) {
                    return false;
                }
                j_heat_int += -chem_scale * (+q) * (c_signal_mu[cout] + ml_cout);
            } else {
                pk_out = cout - MOL;
                if (!(isfinite(p_mid[pk_out]) && p_mid[pk_out] > 0.0)) {
                    return false;
                }
                const double lp = (FAST_LOG && log_p_mid) ? log_p_mid[pk_out] : log(p_mid[pk_out]);
                const double ep = -chem_scale * (+q) * (c_signal_mu[cout] + lp);
                j_heat_ports += ep;
                if (c_port_external[pk_out] != 0) {
                    j_exch += ep;
                }
            }
        }

        const double j_heat_total = j_heat_int + j_heat_ports;
        if (!(isfinite(j_heat_int) && isfinite(j_heat_ports) && isfinite(j_exch) && isfinite(j_heat_total))) {
            return false;
        }

        // Exact integer + fixed-remainder discrete site update (zero long-horizon drift)
        const int32_t new_src_cp = old_src_cp - 1;
        const int32_t new_dst_cp = copies[dst] + 1;
        const double new_x_src = __dadd_rn(__dmul_rn(static_cast<double>(new_src_cp), q), rem_conc[src]);
        const double new_x_dst = __dadd_rn(__dmul_rn(static_cast<double>(new_dst_cp), q), rem_conc[dst]);
        if (!(isfinite(new_x_src) && new_x_src > 0.0 && isfinite(new_x_dst) && new_x_dst > 0.0)) {
            return false;
        }

        // Validate and compute internal cofactor updates before mutating state
        double new_x_cin = 0.0, new_xc_cin = 0.0;
        if (cin >= 0 && cin < MOL) {
            new_x_cin = x[cin];
            new_xc_cin = xc[cin];
            plus(new_x_cin, new_xc_cin, -q);
            if (!(isfinite(new_x_cin) && new_x_cin > 0.0)) {
                return false;
            }
        }
        double new_x_cout = 0.0, new_xc_cout = 0.0;
        if (cout >= 0 && cout < MOL) {
            new_x_cout = (cout == cin) ? new_x_cin : x[cout];
            new_xc_cout = (cout == cin) ? new_xc_cin : xc[cout];
            plus(new_x_cout, new_xc_cout, +q);
            if (!(isfinite(new_x_cout) && new_x_cout > 0.0)) {
                return false;
            }
        }

        // Draw next Exp(1) threshold before committing
        const uint32_t next_ord = fired[e_win] + 1u;
        const double next_haz = splitmix64_exp_threshold(
            prng_key,
            JUMP_PRNG_CH_OFFSET + static_cast<uint32_t>(e_win),
            next_ord
        );
        if (!(isfinite(next_haz) && next_haz >= 0.0)) {
            return false;
        }

        // Commit state, port molar deltas, secant heat, extents, and PRNG renewal
        copies[src] = new_src_cp;
        copies[dst] = new_dst_cp;
        x[src_sp] = new_x_src;
        xc[src_sp] = 0.0;
        x[dst_sp] = new_x_dst;
        xc[dst_sp] = 0.0;
        min_bio = fmin(min_bio, fmin(new_x_src, new_x_dst));

        if constexpr (FAST_LOG) {
            log_x[src_sp] = log(new_x_src);
            inv_x[src_sp] = 1.0 / new_x_src;
            log_x[dst_sp] = log(new_x_dst);
            inv_x[dst_sp] = 1.0 / new_x_dst;
        } else {
            (void)log_x; (void)inv_x; (void)log_p_mid;
        }

        if (cin >= 0) {
            if (cin < MOL) {
                x[cin] = new_x_cin;
                xc[cin] = new_xc_cin;
                min_bio = fmin(min_bio, new_x_cin);
                if constexpr (FAST_LOG) {
                    log_x[cin] = log(new_x_cin);
                    inv_x[cin] = 1.0 / new_x_cin;
                }
            } else {
                correction[pk_in] += 0.001 * (-q);
            }
        }
        if (cout >= 0) {
            if (cout < MOL) {
                x[cout] = new_x_cout;
                xc[cout] = new_xc_cout;
                min_bio = fmin(min_bio, new_x_cout);
                if constexpr (FAST_LOG) {
                    log_x[cout] = log(new_x_cout);
                    inv_x[cout] = 1.0 / new_x_cout;
                }
            } else {
                correction[pk_out] += 0.001 * (+q);
            }
        }

        disc_signal += j_heat_int;
        disc_exchange += j_exch;
        plus(additional_bath, additional_bath_err, j_exch);
        plus(signal_mid, signal_mid_err, j_heat_total);
        plus(stats.jump_heat_tot, stats.jump_heat_err, j_heat_total);
        stats.min_jump_heat = fmin(stats.min_jump_heat, j_heat_total);
        stats.total_jumps += 1u;

        if constexpr (TRACK_EXTENTS) {
            if (reactions_soa && rc_soa) {
                const int prid = static_cast<int>(c_jump_prxn[e_win]);
                const double psgn = static_cast<double>(c_jump_psgn[e_win]);
                acc_extent_soa(reactions_soa, rc_soa, stride, b, prid, psgn * q);
            }
        } else {
            (void)reactions_soa; (void)rc_soa; (void)stride; (void)b;
        }

        fired[e_win] = next_ord;
        remaining[e_win] = next_haz;
        record_jump_log(log_view, t_now, e_win);
        return true;
    }
}

// Convenience alias matching Section 4 ABI contract name `jump_fire(...)`.
template <bool TRACK_EXTENTS, bool FAST_LOG,
          typename XArr, typename XcArr, typename LogArr, typename InvArr,
          typename CopiesArr, typename RemConcArr, typename RemArr, typename FiredArr>
__device__ __forceinline__ bool jump_fire(
    int e_win,
    double t_now,
    XArr x,
    XcArr xc,
    LogArr log_x,
    InvArr inv_x,
    const double* __restrict__ p_mid,
    const double* __restrict__ log_p_mid,
    CopiesArr copies,
    RemConcArr rem_conc,
    RemArr remaining,
    FiredArr fired,
    double* __restrict__ correction,
    double &disc_signal,
    double &disc_exchange,
    double &additional_bath,
    double &additional_bath_err,
    double &signal_mid,
    double &signal_mid_err,
    double &min_bio,
    double* __restrict__ reactions_soa,
    double* __restrict__ rc_soa,
    int stride,
    int b,
    uint64_t prng_key,
    JumpAuxStats &stats,
    const JumpLogView &log_view
) {
    return jump_fire_common<TRACK_EXTENTS, FAST_LOG>(
        e_win, t_now, x, xc, log_x, inv_x, p_mid, log_p_mid,
        copies, rem_conc, remaining, fired, correction,
        disc_signal, disc_exchange, additional_bath, additional_bath_err,
        signal_mid, signal_mid_err, min_bio,
        reactions_soa, rc_soa, stride, b, prng_key, stats, log_view
    );
}

// ---------------------------------------------------------------------------
// Thread-per-cell hybrid continuous-ODE + discrete-jump midpoint stepper
// ---------------------------------------------------------------------------
// Uses coalesced SoA global arrays for remaining/fired/copies/rem_conc and does
// NOT allocate a global rate[N_JUMP_CHANNELS * B] buffer: fuses propensity into
// the argmin pass and recomputes on the fly during elapse(h).
//
// Callback contracts:
//   - cont_rhs_fn.eval_predict(XArr x_in, DArr d_out) -> int (0 = ok)
//   - cont_rhs_fn.eval_midpoint(XArr x_mid, DArr d_out, double h,
//                               double &heat_b, double &work_b) -> int (0 = ok)
//   - group_mod_fn(XArr x_mid, const double* p_mid, double* group_act_out,
//                  double (*work_factor_out)[2], double &erase_enz_out) -> int (0 = ok)
template <bool TRACK_EXTENTS, bool FAST_LOG,
          bool APPLY_ACTIVITY_FACTOR = (ACTIVITY_FACTOR_ENABLED != 0),
          typename XArr, typename XcArr, typename LogArr, typename InvArr,
          typename PredArr, typename DArr,
          typename RemArr, typename FiredArr, typename CopiesArr, typename RemConcArr,
          typename ContRhsFn, typename GroupModFn>
__device__ __forceinline__ int step_hybrid_discrete_jump_thread(
    double h_chem,
    double t_start,
    XArr x,
    XcArr xc,
    LogArr log_x,
    InvArr inv_x,
    PredArr pred,
    DArr d_buf,
    const double* __restrict__ p_mid,
    const double* __restrict__ log_p_mid,
    RemArr remaining,
    FiredArr fired,
    CopiesArr copies,
    RemConcArr rem_conc,
    double* __restrict__ correction,
    double &disc_signal,
    double &disc_exchange,
    double &additional_bath,
    double &additional_bath_err,
    double &signal_mid,
    double &signal_mid_err,
    double &min_bio,
    double* __restrict__ reactions_soa,
    double* __restrict__ rc_soa,
    int stride,
    int b,
    uint64_t prng_key,
    JumpAuxStats &stats,
    const JumpLogView &log_view,
    ContRhsFn &&cont_rhs_fn,
    GroupModFn &&group_mod_fn
) {
    if constexpr (!HAS_DISCRETE_JUMPS) {
        (void)h_chem; (void)t_start; (void)x; (void)xc; (void)log_x; (void)inv_x;
        (void)pred; (void)d_buf; (void)p_mid; (void)log_p_mid;
        (void)remaining; (void)fired; (void)copies; (void)rem_conc; (void)correction;
        (void)disc_signal; (void)disc_exchange;
        (void)additional_bath; (void)additional_bath_err;
        (void)signal_mid; (void)signal_mid_err; (void)min_bio;
        (void)reactions_soa; (void)rc_soa; (void)stride; (void)b;
        (void)prng_key; (void)stats; (void)log_view;
        (void)cont_rhs_fn; (void)group_mod_fn;
        return 0;
    } else {
        if (!(isfinite(h_chem) && h_chem > 0.0)) {
            return JUMP_ERR_STEP_FAILED;
        }

        const double chem_scale = 0.001 * gibbs_scale;
        double group_act[JUMP_SMEM_GRP];
        double work_factor[JUMP_SMEM_CLS][2];
        double erase_enz = 1.0;

        double elapsed = 0.0;
        while (elapsed < h_chem) {
            const double rem_t = h_chem - elapsed;

            // 1. Predict continuous RHS d0 at current state x
            const int pred_rc = cont_rhs_fn.eval_predict(x, d_buf);
            if (pred_rc != 0) return pred_rc;
            for (int i = 0; i < NV; ++i) {
                if (!isfinite(d_buf[i])) return JUMP_ERR_STEP_FAILED;
            }

            // 2. Fixed-point midpoint horizon refinement (propensity fused into argmin)
            double h = rem_t;
            int e_win = -1;
            bool hit = false;
            bool converged = false;

            for (int it = 0; it < JUMP_MAX_MIDPOINT_ITERS; ++it) {
                if ((it + 1) > stats.max_sub_iters) {
                    stats.max_sub_iters = it + 1;
                }
                for (int i = 0; i < MOL; ++i) {
                    const double xm = x[i] + 0.5 * h * d_buf[i];
                    if (!(isfinite(xm) && xm > 0.0)) return JUMP_ERR_STEP_FAILED;
                    pred[i] = xm;
                }

                const int gm_rc = group_mod_fn(pred, p_mid, group_act, work_factor, erase_enz);
                if (gm_rc != 0) return gm_rc;

                double h_best = JUMP_POS_INF;
                int e_best = -1;
                for (int e = 0; e < N_JUMP_CHANNELS; ++e) {
                    double re_val = 0.0;
                    if (!eval_jump_channel_propensity<APPLY_ACTIVITY_FACTOR>(
                            e, pred, p_mid, copies, group_act, work_factor, erase_enz, re_val)) {
                        return JUMP_ERR_STEP_FAILED;
                    }
                    if (re_val > 0.0) {
                        const double haz_e = remaining[e];
                        if (!(isfinite(haz_e) && haz_e >= 0.0)) {
                            return JUMP_ERR_STEP_FAILED;
                        }
                        const double he = haz_e / re_val;
                        // Strict '<' enforces smallest channel index on exact ties (matches warp_argmin)
                        if (he < h_best) {
                            h_best = he;
                            e_best = e;
                        }
                    }
                }

                double h_new = rem_t;
                if (e_best >= 0 && h_best <= rem_t) {
                    if (!(isfinite(h_best) && h_best >= 0.0)) return JUMP_ERR_STEP_FAILED;
                    h_new = h_best;
                    e_win = e_best;
                    hit = true;
                } else {
                    h_new = rem_t;
                    e_win = -1;
                    hit = false;
                }

                if (fabs(h_new - h) <= JUMP_MIDPOINT_TOL_S) {
                    h = h_new;
                    converged = true;
                    break;
                }
                h = h_new;
            }
            if (!converged) return JUMP_ERR_STEP_FAILED;

            // 3. Re-evaluate converged midpoint state `pred` and group modifiers
            for (int i = 0; i < MOL; ++i) {
                const double xm = x[i] + 0.5 * h * d_buf[i];
                if (!(isfinite(xm) && xm > 0.0)) return JUMP_ERR_STEP_FAILED;
                pred[i] = xm;
            }
            {
                const int gm_rc = group_mod_fn(pred, p_mid, group_act, work_factor, erase_enz);
                if (gm_rc != 0) return gm_rc;
            }

            // 4. Advance continuous ODE over h using midpoint derivative d_mid (overwrites d_buf; pred stays intact)
            if (h > 0.0) {
                double heat_b = 0.0;
                double work_b = 0.0;
                const int mid_rc = cont_rhs_fn.eval_midpoint(pred, d_buf, h, heat_b, work_b);
                if (mid_rc != 0) return mid_rc;
                for (int i = 0; i < NV; ++i) {
                    if (!isfinite(d_buf[i])) return JUMP_ERR_STEP_FAILED;
                }

                double hsum = 0.0;
                double heat_b_mol = 0.0;
                double step_min_bio = min_bio;
                for (int i = 0; i < MOL; ++i) {
                    const double di = d_buf[i];
                    double xi = x[i];
                    double xci = xc[i];
                    const double xi_old = xi;
                    const double pi = pred[i];
                    if constexpr (FAST_LOG) {
                        const double lxi = log_x[i];
                        const double inv_xi = inv_x[i];
                        if (di != 0.0) {
                            const double dx_i = h * di;
                            if (!(xi_old + dx_i > 0.0)) return JUMP_ERR_STEP_FAILED;
                            const double u_mid = (pi - xi_old) * inv_xi;
                            const double ly_mid = (fabs(u_mid) < 1.0e-3) ? (lxi + fast_log1p_small(u_mid)) : log(pi);
                            heat_b_mol -= di * (c_signal_mu[i] + ly_mid);
                            const double ml = mean_log_from_cached_inv(lxi, inv_xi, dx_i);
                            hsum -= di * (c_signal_mu[i] + ml);
                        }
                        plus(xi, xci, h * di);
                        x[i] = xi;
                        xc[i] = xci;
                        if (!(xi > 0.0 && isfinite(xi))) return JUMP_ERR_STEP_FAILED;
                        step_min_bio = fmin(step_min_bio, fmin(xi, pi));
                        if (di != 0.0) {
                            const double u_new = (xi - xi_old) * inv_xi;
                            if (fabs(u_new) < 1.0e-3) {
                                log_x[i] = lxi + fast_log1p_small(u_new);
                                const double r1 = inv_xi * (1.0 - u_new * (1.0 - u_new));
                                inv_x[i] = r1 * (2.0 - xi * r1);
                            } else {
                                log_x[i] = log(xi);
                                inv_x[i] = 1.0 / xi;
                            }
                        }
                    } else {
                        if (di != 0.0) {
                            const double dx_i = h * di;
                            double ml = 0.0;
                            if (!secant_mean_log_checked(xi_old, dx_i, ml)) return JUMP_ERR_STEP_FAILED;
                            hsum -= di * (c_signal_mu[i] + ml);
                        }
                        plus(xi, xci, h * di);
                        x[i] = xi;
                        xc[i] = xci;
                        if (!(xi > 0.0 && isfinite(xi))) return JUMP_ERR_STEP_FAILED;
                        step_min_bio = fmin(step_min_bio, fmin(xi, pi));
                    }
                }
                if constexpr (FAST_LOG) {
                    heat_b += chem_scale * heat_b_mol;
                    if (!(heat_b >= -1.0e-13 && isfinite(heat_b))) return 7;
                }
                min_bio = step_min_bio;
                disc_signal += chem_scale * h * hsum;
                #pragma unroll
                for (int k = 0; k < BND; ++k) {
                    correction[k] += 0.001 * h * d_buf[MOL + k];
                }
                plus(signal_mid, signal_mid_err, h * heat_b);
                disc_exchange += h * work_b;
                plus(additional_bath, additional_bath_err, h * work_b);
            }

            // 5. Elapse hazards across all channels (recomputing rate_e on the fly at pred, zero global rate[])
            for (int e = 0; e < N_JUMP_CHANNELS; ++e) {
                double re_val = 0.0;
                if (!eval_jump_channel_propensity<APPLY_ACTIVITY_FACTOR>(
                        e, pred, p_mid, copies, group_act, work_factor, erase_enz, re_val)) {
                    return JUMP_ERR_STEP_FAILED;
                }
                double haz = remaining[e] - h * re_val;
                if (!hit || e != e_win) {
                    if (!(isfinite(haz) && haz >= -JUMP_HAZARD_OVERSHOOT_TOL)) {
                        return JUMP_ERR_STEP_FAILED;
                    }
                    if (haz < 0.0) haz = 0.0;
                }
                remaining[e] = haz;
            }

            elapsed = hit ? (elapsed + h) : h_chem;

            // 6. Fire winning discrete jump channel
            if (hit) {
                if (!jump_fire_common<TRACK_EXTENTS, FAST_LOG>(
                        e_win,
                        t_start + elapsed,
                        x, xc, log_x, inv_x,
                        p_mid, log_p_mid,
                        copies, rem_conc, remaining, fired,
                        correction,
                        disc_signal, disc_exchange,
                        additional_bath, additional_bath_err,
                        signal_mid, signal_mid_err,
                        min_bio,
                        reactions_soa, rc_soa, stride, b,
                        prng_key,
                        stats,
                        log_view)) {
                    return JUMP_ERR_STEP_FAILED;
                }
            }
        }
        return 0;
    }
}

// ---------------------------------------------------------------------------
// Warp-per-cell (32 lanes/cell) SMEM-resident hybrid midpoint stepper
// ---------------------------------------------------------------------------
// Parallelizes group_act evaluation, 768-channel propensity + hazard-ratio evaluation,
// deterministic tie-broken warp_argmin, continuous ODE advance, and hazard elapse across
// all 32 lanes with lane-0 jump_fire + __syncwarp().
//
// Callback contracts:
//   - cont_rhs_fn.eval_predict(int lane, const double* x_in, double* d_out) -> int (0 = ok)
//   - cont_rhs_fn.eval_midpoint(int lane, const double* x_mid, double* d_out, double h,
//                               double &heat_b, double &work_b) -> int (0 = ok)
//   - group_mod_fn(int lane, const double* x_mid, const double* p_mid,
//                  WarpJumpSmem &js) -> int (0 = ok)
template <bool TRACK_EXTENTS, bool FAST_LOG,
          bool APPLY_ACTIVITY_FACTOR = (ACTIVITY_FACTOR_ENABLED != 0),
          typename ContRhsFn, typename GroupModFn>
__device__ __noinline__ int step_hybrid_discrete_jump_warp(
    int lane,
    WarpJumpSmem &js,
    double h_chem,
    double t_start,
    double* __restrict__ x,
    double* __restrict__ xc,
    double* __restrict__ log_x,
    double* __restrict__ inv_x,
    double* __restrict__ pred,
    double* __restrict__ d_buf,
    const double* __restrict__ p_mid,
    const double* __restrict__ log_p_mid,
    double* __restrict__ correction,
    double &disc_signal,
    double &disc_exchange,
    double &additional_bath,
    double &additional_bath_err,
    double &signal_mid,
    double &signal_mid_err,
    double &min_bio,
    double* __restrict__ reactions_soa,
    double* __restrict__ rc_soa,
    int stride,
    int b,
    uint64_t prng_key,
    JumpAuxStats &stats,
    const JumpLogView &log_view,
    ContRhsFn &&cont_rhs_fn,
    GroupModFn &&group_mod_fn
) {
    if constexpr (!HAS_DISCRETE_JUMPS) {
        (void)lane; (void)js; (void)h_chem; (void)t_start;
        (void)x; (void)xc; (void)log_x; (void)inv_x; (void)pred; (void)d_buf;
        (void)p_mid; (void)log_p_mid; (void)correction;
        (void)disc_signal; (void)disc_exchange;
        (void)additional_bath; (void)additional_bath_err;
        (void)signal_mid; (void)signal_mid_err; (void)min_bio;
        (void)reactions_soa; (void)rc_soa; (void)stride; (void)b;
        (void)prng_key; (void)stats; (void)log_view;
        (void)cont_rhs_fn; (void)group_mod_fn;
        return 0;
    } else {
        if (!(isfinite(h_chem) && h_chem > 0.0)) {
            return JUMP_ERR_STEP_FAILED;
        }

        const double chem_scale = 0.001 * gibbs_scale;
        double elapsed = 0.0;

        while (elapsed < h_chem) {
            const double rem_t = h_chem - elapsed;

            // 1. Predict continuous RHS d0 at current state x
            const int pred_rc = cont_rhs_fn.eval_predict(lane, x, d_buf);
            if (pred_rc != 0) return pred_rc;
            int d0_ok = 1;
            for (int i = lane; i < NV; i += 32) {
                if (!isfinite(d_buf[i])) d0_ok = 0;
            }
            if (!__all_sync(0xFFFFFFFFu, d0_ok)) return JUMP_ERR_STEP_FAILED;

            // 2. Fixed-point midpoint horizon refinement across 32 lanes
            double h = rem_t;
            int e_win = -1;
            bool hit = false;
            bool converged = false;

            for (int it = 0; it < JUMP_MAX_MIDPOINT_ITERS; ++it) {
                if (lane == 0 && (it + 1) > stats.max_sub_iters) {
                    stats.max_sub_iters = it + 1;
                }
                int mid_ok = 1;
                for (int i = lane; i < MOL; i += 32) {
                    const double xm = x[i] + 0.5 * h * d_buf[i];
                    pred[i] = xm;
                    if (!(isfinite(xm) && xm > 0.0)) mid_ok = 0;
                }
                __syncwarp();
                if (!__all_sync(0xFFFFFFFFu, mid_ok)) return JUMP_ERR_STEP_FAILED;

                const int gm_rc = group_mod_fn(lane, pred, p_mid, js);
                if (gm_rc != 0) return gm_rc;

                double local_h = JUMP_POS_INF;
                int local_ch = -1;
                int rate_ok = 1;
                for (int e = lane; e < N_JUMP_CHANNELS; e += 32) {
                    double re_val = 0.0;
                    if (!eval_jump_channel_propensity<APPLY_ACTIVITY_FACTOR>(
                            e, pred, p_mid, js.copies, js.group_act, js.work_den, js.erase_enz, re_val)) {
                        rate_ok = 0;
                    } else {
                        js.rate[e] = re_val;
                        if (re_val > 0.0) {
                            const double haz_e = js.remaining[e];
                            if (!(isfinite(haz_e) && haz_e >= 0.0)) {
                                rate_ok = 0;
                            } else {
                                const double he = haz_e / re_val;
                                if (he < local_h) {
                                    local_h = he;
                                    local_ch = e;
                                }
                            }
                        }
                    }
                }
                if (!__all_sync(0xFFFFFFFFu, rate_ok)) return JUMP_ERR_STEP_FAILED;

                double min_h = JUMP_POS_INF;
                int min_ch = -1;
                warp_argmin(local_h, local_ch, min_h, min_ch);
                if (lane == 0) {
                    js.min_h = min_h;
                    js.min_ch = min_ch;
                }

                double h_new = rem_t;
                if (min_ch >= 0 && min_h <= rem_t) {
                    if (!(isfinite(min_h) && min_h >= 0.0)) return JUMP_ERR_STEP_FAILED;
                    h_new = min_h;
                    e_win = min_ch;
                    hit = true;
                } else {
                    h_new = rem_t;
                    e_win = -1;
                    hit = false;
                }

                if (fabs(h_new - h) <= JUMP_MIDPOINT_TOL_S) {
                    h = h_new;
                    converged = true;
                    break;
                }
                h = h_new;
            }
            if (!converged) return JUMP_ERR_STEP_FAILED;

            // 3. Re-evaluate converged midpoint state `pred`, group modifiers, and `js.rate` across 32 lanes
            int mid_ok = 1;
            for (int i = lane; i < MOL; i += 32) {
                const double xm = x[i] + 0.5 * h * d_buf[i];
                pred[i] = xm;
                if (!(isfinite(xm) && xm > 0.0)) mid_ok = 0;
            }
            __syncwarp();
            if (!__all_sync(0xFFFFFFFFu, mid_ok)) return JUMP_ERR_STEP_FAILED;

            {
                const int gm_rc = group_mod_fn(lane, pred, p_mid, js);
                if (gm_rc != 0) return gm_rc;
            }

            int rate_ok = 1;
            for (int e = lane; e < N_JUMP_CHANNELS; e += 32) {
                double re_val = 0.0;
                if (!eval_jump_channel_propensity<APPLY_ACTIVITY_FACTOR>(
                        e, pred, p_mid, js.copies, js.group_act, js.work_den, js.erase_enz, re_val)) {
                    rate_ok = 0;
                } else {
                    js.rate[e] = re_val;
                }
            }
            __syncwarp();
            if (!__all_sync(0xFFFFFFFFu, rate_ok)) return JUMP_ERR_STEP_FAILED;

            // 4. Advance continuous ODE over h using midpoint derivative d_mid
            if (h > 0.0) {
                double heat_b = 0.0;
                double work_b = 0.0;
                const int mid_rc = cont_rhs_fn.eval_midpoint(lane, pred, d_buf, h, heat_b, work_b);
                if (mid_rc != 0) return mid_rc;

                int dm_ok = 1;
                for (int i = lane; i < NV; i += 32) {
                    if (!isfinite(d_buf[i])) dm_ok = 0;
                }
                if (!__all_sync(0xFFFFFFFFu, dm_ok)) return JUMP_ERR_STEP_FAILED;

                double local_hsum = 0.0;
                double local_heat_b_mol = 0.0;
                double local_min_bio = INF_D;
                int x_ok = 1;
                for (int i = lane; i < MOL; i += 32) {
                    const double di = d_buf[i];
                    const double xi_old = x[i];
                    const double pi = pred[i];
                    if constexpr (FAST_LOG) {
                        const double lxi = log_x[i];
                        const double inv_xi = inv_x[i];
                        if (di != 0.0) {
                            const double dx_i = h * di;
                            const double u_mid = (pi - xi_old) * inv_xi;
                            const double ly_mid = (fabs(u_mid) < 1.0e-3) ? (lxi + fast_log1p_small(u_mid)) : log(pi);
                            local_heat_b_mol -= di * (c_signal_mu[i] + ly_mid);
                            if (!(xi_old + dx_i > 0.0)) {
                                x_ok = 0;
                            } else {
                                const double ml = mean_log_from_cached_inv(lxi, inv_xi, dx_i);
                                local_hsum -= di * (c_signal_mu[i] + ml);
                            }
                        }
                        plus(x[i], xc[i], h * di);
                        const double xi_new = x[i];
                        if (!(xi_new > 0.0 && isfinite(xi_new))) x_ok = 0;
                        local_min_bio = fmin(local_min_bio, fmin(xi_new, pi));
                        if (di != 0.0 && x_ok) {
                            const double u_new = (xi_new - xi_old) * inv_xi;
                            if (fabs(u_new) < 1.0e-3) {
                                log_x[i] = lxi + fast_log1p_small(u_new);
                                const double r1 = inv_xi * (1.0 - u_new * (1.0 - u_new));
                                inv_x[i] = r1 * (2.0 - xi_new * r1);
                            } else {
                                log_x[i] = log(xi_new);
                                inv_x[i] = 1.0 / xi_new;
                            }
                        }
                    } else {
                        if (di != 0.0) {
                            const double dx_i = h * di;
                            double ml = 0.0;
                            if (!secant_mean_log_checked(xi_old, dx_i, ml)) {
                                x_ok = 0;
                            } else {
                                local_hsum -= di * (c_signal_mu[i] + ml);
                            }
                        }
                        plus(x[i], xc[i], h * di);
                        const double xi_new = x[i];
                        if (!(xi_new > 0.0 && isfinite(xi_new))) x_ok = 0;
                        local_min_bio = fmin(local_min_bio, fmin(xi_new, pi));
                    }
                }
                if (!__all_sync(0xFFFFFFFFu, x_ok)) return JUMP_ERR_STEP_FAILED;

                const double hsum = warp_sum(local_hsum);
                const double heat_b_mol = FAST_LOG ? warp_sum(local_heat_b_mol) : 0.0;
                const double step_min_bio = warp_min(local_min_bio);
                if (lane == 0) {
                    js.rc = 0;
                    double hb = heat_b;
                    if constexpr (FAST_LOG) {
                        hb += chem_scale * heat_b_mol;
                        if (!(hb >= -1.0e-13 && isfinite(hb))) js.rc = 7;
                    }
                    if (js.rc == 0) {
                        min_bio = fmin(min_bio, step_min_bio);
                        disc_signal += chem_scale * h * hsum;
                        #pragma unroll
                        for (int k = 0; k < BND; ++k) {
                            correction[k] += 0.001 * h * d_buf[MOL + k];
                        }
                        plus(signal_mid, signal_mid_err, h * hb);
                        disc_exchange += h * work_b;
                        plus(additional_bath, additional_bath_err, h * work_b);
                    }
                }
                __syncwarp();
                if (js.rc != 0) return js.rc;
            }

            // 5. 32-lane parallel hazard elapse with overshoot guard
            int ov_ok = 1;
            for (int e = lane; e < N_JUMP_CHANNELS; e += 32) {
                double haz = js.remaining[e] - h * js.rate[e];
                if (!hit || e != e_win) {
                    if (!(isfinite(haz) && haz >= -JUMP_HAZARD_OVERSHOOT_TOL)) {
                        ov_ok = 0;
                    } else if (haz < 0.0) {
                        haz = 0.0;
                    }
                }
                js.remaining[e] = haz;
            }
            __syncwarp();
            if (!__all_sync(0xFFFFFFFFu, ov_ok)) return JUMP_ERR_STEP_FAILED;

            elapsed = hit ? (elapsed + h) : h_chem;

            // 6. Lane-0 jump firing + warp sync
            if (hit) {
                if (lane == 0) {
                    const bool ok = jump_fire_common<TRACK_EXTENTS, FAST_LOG>(
                        e_win,
                        t_start + elapsed,
                        x, xc, log_x, inv_x,
                        p_mid, log_p_mid,
                        js.copies, js.rem_conc, js.remaining, js.fired,
                        correction,
                        disc_signal, disc_exchange,
                        additional_bath, additional_bath_err,
                        signal_mid, signal_mid_err,
                        min_bio,
                        reactions_soa, rc_soa, stride, b,
                        prng_key,
                        stats,
                        log_view
                    );
                    js.rc = ok ? 0 : JUMP_ERR_STEP_FAILED;
                }
                __syncwarp();
                if (js.rc != 0) return js.rc;
            }
        }
        return 0;
    }
}

} // namespace cells_cuda_fused
