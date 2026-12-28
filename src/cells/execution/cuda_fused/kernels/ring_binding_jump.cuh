// Stage 5 Wave 3 (2B.5): General cooperative discrete ring-binding jump channels.
//
// Implements N_SHAFTS x 4 reversible cooperative ring-binding pairs (8 * N_SHAFTS
// directed jump channels appended immediately after Hook C site channels at indices
// `N_JUMP_CHANNELS + 8 * j + m`, `m in 0..7`):
//   - Pair 0 (m = 0, 1): empty + free_sub <-> unbound            (symmetric 0.5*d_ell, unthinned)
//   - Pair 1 (m = 2, 3): unbound + local_j <-> bound             (m=2 thinned / LOCAL_LIMIT)
//   - Pair 2 (m = 4, 5): bound + water <-> unbound + fl + Pi + H (m=5 thinned / REVERSE_LIMIT)
//   - Pair 3 (m = 6, 7): bound + water <-> empty + fs + fl + Pi + H (m=7 thinned / REVERSE_LIMIT)
//
// Zero extra kinetic barrier tables, +0 B WarpSwimSmem, +0 B __constant__ (all 4 small
// lookup arrays live in .rodata / __ldg), and compiles out completely via `if constexpr`
// when `HAS_COOP_RING_JUMPS == 0` (0-ULP default invariance).
#pragma once

#ifndef CELLS_CUDA_FUSED_COOP_RING_COMPAT
#define CELLS_CUDA_FUSED_COOP_RING_COMPAT

namespace cells_cuda_fused_coop_ring_defaults {
enum : int {
    HAS_COOP_RING_JUMPS = 0,
    N_RING_JUMP_CHANNELS = 0,
    RING_FREE_SUB_IDX = -1,
    RING_FREE_LIG_IDX = -1,
    RING_WATER_IDX = -1,
    RING_PI_IDX = -1,
    RING_PROTON_IDX = -1
};
constexpr uint32_t RING_JUMP_PRNG_CH_OFFSET = 0u;
constexpr double INV_QUANTUM_UM = 0.0;
[[maybe_unused]] inline constexpr int16_t c_ring_local_lig_idx[1] = {0};
[[maybe_unused]] inline constexpr double c_ring_kfwd[1] = {0.0};
[[maybe_unused]] inline constexpr double c_ring_krev[1] = {0.0};
[[maybe_unused]] inline constexpr int16_t c_ring_rxn_id[1] = {0};
} // namespace cells_cuda_fused_coop_ring_defaults

namespace cells_cuda_fused {

namespace coop_ring_cfg {
using namespace ::cells_cuda_fused_coop_ring_defaults;
constexpr int ENABLED = HAS_COOP_RING_JUMPS;
constexpr int N_CHANNELS = N_RING_JUMP_CHANNELS;
constexpr uint32_t PRNG_CH_OFFSET = RING_JUMP_PRNG_CH_OFFSET;
constexpr double INV_Q = INV_QUANTUM_UM;
constexpr int FREE_SUB_IDX = RING_FREE_SUB_IDX;
constexpr int FREE_LIG_IDX = RING_FREE_LIG_IDX;
constexpr int WATER_IDX = RING_WATER_IDX;
constexpr int PI_IDX = RING_PI_IDX;
constexpr int PROTON_IDX = RING_PROTON_IDX;

__device__ __forceinline__ int local_lig_idx(int shaft) {
    if constexpr (ENABLED != 0) {
        return static_cast<int>(jump_detail::ldg_ro(&c_ring_local_lig_idx[shaft]));
    } else {
        (void)shaft;
        return -1;
    }
}

__device__ __forceinline__ double kfwd(int idx) {
    if constexpr (ENABLED != 0) {
        return jump_detail::ldg_ro(&c_ring_kfwd[idx]);
    } else {
        (void)idx;
        return 0.0;
    }
}

__device__ __forceinline__ double krev(int idx) {
    if constexpr (ENABLED != 0) {
        return jump_detail::ldg_ro(&c_ring_krev[idx]);
    } else {
        (void)idx;
        return 0.0;
    }
}

__device__ __forceinline__ int rxn_id(int idx) {
    if constexpr (ENABLED != 0) {
        return static_cast<int>(jump_detail::ldg_ro(&c_ring_rxn_id[idx]));
    } else {
        (void)idx;
        return -1;
    }
}
} // namespace coop_ring_cfg

constexpr int TOTAL_JUMP_CHANNELS =
    (HAS_DISCRETE_JUMPS != 0)
        ? (N_JUMP_CHANNELS + (coop_ring_cfg::ENABLED != 0 ? coop_ring_cfg::N_CHANNELS : 0))
        : 0;

namespace ring_jump_detail {

constexpr int POLICY_REVERSIBLE_MARK_SWITCH = 4;
constexpr int POLICY_IMPOSED_DIRECTION_TAPE = 5;

__device__ __forceinline__ double rj_add_rn(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dadd_rn(a, b);
#else
    return a + b;
#endif
}

__device__ __forceinline__ double rj_sub_rn(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dsub_rn(a, b);
#else
    return a - b;
#endif
}

__device__ __forceinline__ double rj_mul_rn(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}

__device__ __forceinline__ bool read_table_ldg(
    const double* __restrict__ d_table,
    int shaft,
    int n_sites,
    int state,
    int dir,
    int max_ring_sites,
    double &val_out
) {
    if (!d_table || shaft < 0 || shaft >= N_SHAFTS ||
        max_ring_sites < 0 || n_sites < 0 || n_sites > max_ring_sites ||
        (state != 0 && state != 1) || (dir != 0 && dir != 1)) {
        val_out = JUMP_QUIET_NAN;
        return false;
    }
    const int flat = (((shaft * (max_ring_sites + 1) + n_sites) * 2 + state) * 2 + dir);
#ifdef __CUDA_ARCH__
    const double v = __ldg(d_table + flat);
#else
    const double v = d_table[flat];
#endif
    if (!isfinite(v)) {
        val_out = JUMP_QUIET_NAN;
        return false;
    }
    val_out = v;
    return true;
}

template <typename XArr>
__device__ __forceinline__ bool decode_ring_triplet(
    XArr x,
    int shaft,
    int &a_out,
    int &b_out,
    int &k_out,
    int &n_out
) {
    const int r_base = RING_FIRST + 3 * shaft;
    const double xe = x[r_base + 0];
    const double xu = x[r_base + 1];
    const double xb = x[r_base + 2];
    if (!(isfinite(xe) && isfinite(xu) && isfinite(xb))) {
        return false;
    }
    const double inv_q = coop_ring_cfg::INV_Q;
    const long long al = llround(xe * inv_q);
    const long long bl = llround(xu * inv_q);
    const long long kl = llround(xb * inv_q);
    if (al < 0 || bl < 0 || kl < 0 || (al + bl + kl) != static_cast<long long>(MAX_RING_SITES)) {
        return false;
    }
    const double q = QUANTUM_UM;
    const double tol = 1.0e-9 * q;
    if (fabs(xe - static_cast<double>(al) * q) > tol ||
        fabs(xu - static_cast<double>(bl) * q) > tol ||
        fabs(xb - static_cast<double>(kl) * q) > tol) {
        return false;
    }
    a_out = static_cast<int>(al);
    b_out = static_cast<int>(bl);
    k_out = static_cast<int>(kl);
    n_out = MAX_RING_SITES - a_out;
    return true;
}

// Offset-cancelling table differences for cooperative potential:
//   ell(j, n, k, s) = W[j, n, s, 0] + W[j, n, s, 1] * k + (use_dir_log ? L[j, n, s, d] : 0)
__device__ __forceinline__ bool delta_ell_n(
    const double* __restrict__ d_ring_weight,
    const double* __restrict__ d_switch_log,
    int shaft,
    int n_before,
    int n_after,
    int k_before,
    int ring_state,
    int dir_bit,
    bool use_dir_log,
    double &d_ell_out
) {
    double w0_b = 0.0, w1_b = 0.0, w0_a = 0.0, w1_a = 0.0;
    if (!read_table_ldg(d_ring_weight, shaft, n_before, ring_state, 0, MAX_RING_SITES, w0_b) ||
        !read_table_ldg(d_ring_weight, shaft, n_before, ring_state, 1, MAX_RING_SITES, w1_b) ||
        !read_table_ldg(d_ring_weight, shaft, n_after, ring_state, 0, MAX_RING_SITES, w0_a) ||
        !read_table_ldg(d_ring_weight, shaft, n_after, ring_state, 1, MAX_RING_SITES, w1_a)) {
        d_ell_out = JUMP_QUIET_NAN;
        return false;
    }
    const double dw0 = rj_sub_rn(w0_a, w0_b);
    const double dw1 = rj_sub_rn(w1_a, w1_b);
    double d_ell = rj_add_rn(dw0, rj_mul_rn(dw1, static_cast<double>(k_before)));
    if (use_dir_log) {
        double l_b = 0.0, l_a = 0.0;
        if (!read_table_ldg(d_switch_log, shaft, n_before, ring_state, dir_bit, MAX_RING_SITES, l_b) ||
            !read_table_ldg(d_switch_log, shaft, n_after, ring_state, dir_bit, MAX_RING_SITES, l_a)) {
            d_ell_out = JUMP_QUIET_NAN;
            return false;
        }
        d_ell = rj_add_rn(d_ell, rj_sub_rn(l_a, l_b));
    }
    if (!isfinite(d_ell)) {
        d_ell_out = JUMP_QUIET_NAN;
        return false;
    }
    d_ell_out = d_ell;
    return true;
}

__device__ __forceinline__ bool delta_ell_nk_plus(
    const double* __restrict__ d_ring_weight,
    const double* __restrict__ d_switch_log,
    int shaft,
    int n_before,
    int k_before,
    int ring_state,
    int dir_bit,
    bool use_dir_log,
    double &d_ell_out
) {
    double dn = 0.0, w1_a = 0.0;
    if (!delta_ell_n(
            d_ring_weight, d_switch_log, shaft, n_before, n_before + 1, k_before,
            ring_state, dir_bit, use_dir_log, dn) ||
        !read_table_ldg(d_ring_weight, shaft, n_before + 1, ring_state, 1, MAX_RING_SITES, w1_a)) {
        d_ell_out = JUMP_QUIET_NAN;
        return false;
    }
    const double d_ell = rj_add_rn(dn, w1_a);
    if (!isfinite(d_ell)) {
        d_ell_out = JUMP_QUIET_NAN;
        return false;
    }
    d_ell_out = d_ell;
    return true;
}

__device__ __forceinline__ bool delta_ell_nk_minus(
    const double* __restrict__ d_ring_weight,
    const double* __restrict__ d_switch_log,
    int shaft,
    int n_before,
    int k_before,
    int ring_state,
    int dir_bit,
    bool use_dir_log,
    double &d_ell_out
) {
    double dn = 0.0, w1_a = 0.0;
    if (!delta_ell_n(
            d_ring_weight, d_switch_log, shaft, n_before, n_before - 1, k_before,
            ring_state, dir_bit, use_dir_log, dn) ||
        !read_table_ldg(d_ring_weight, shaft, n_before - 1, ring_state, 1, MAX_RING_SITES, w1_a)) {
        d_ell_out = JUMP_QUIET_NAN;
        return false;
    }
    const double d_ell = rj_sub_rn(dn, w1_a);
    if (!isfinite(d_ell)) {
        d_ell_out = JUMP_QUIET_NAN;
        return false;
    }
    d_ell_out = d_ell;
    return true;
}

template <typename LogViewT>
__device__ __forceinline__ void record_ring_thinning_log(
    LogViewT* flog,
    double t_prop,
    int ch_id,
    double ratio
) {
    if (!flog || flog->max_log == 0u || !flog->log_out || !flog->count_out) {
        return;
    }
    const uint32_t idx = *(flog->count_out);
    if (idx < flog->max_log) {
        double* dst = flog->log_out + static_cast<size_t>(idx) * 3u;
        dst[0] = t_prop;
        dst[1] = static_cast<double>(ch_id);
        dst[2] = ratio;
        *(flog->count_out) = idx + 1u;
    } else if (flog->overflow_out) {
        *(flog->overflow_out) = 1;
    }
}

} // namespace ring_jump_detail

// ---------------------------------------------------------------------------
// Register-only cooperative ring-jump context (EBO empty when disabled)
// ---------------------------------------------------------------------------
template <int ENABLED = coop_ring_cfg::ENABLED, typename TrackerT = void, typename LogViewT = void>
struct RingJumpCtx {
    static constexpr int IS_ENABLED = 0;
};

template <typename TrackerT, typename LogViewT>
struct RingJumpCtx<1, TrackerT, LogViewT> {
    static constexpr int IS_ENABLED = 1;
    const int8_t* __restrict__ ring_states;
    const double* __restrict__ cw;
    const double* __restrict__ d_ring_weight;
    const double* __restrict__ d_switch_log;
    int policy;
    TrackerT* __restrict__ trk;
    LogViewT* __restrict__ flog;
    double* __restrict__ switch_heat_tot;
    double* __restrict__ switch_heat_err;
    double* __restrict__ switch_dG_tot;
    double* __restrict__ switch_dG_err;
    double t_sub_end;
};

// Unified cofactor reservoir helper (internal species secant reservoir vs boundary port).
template <typename XArr>
__device__ __forceinline__ bool eval_cofactor_reservoir(
    int idx,
    XArr x,
    const double* __restrict__ p_mid,
    double &res_out
) {
    if (idx < MOL) {
        const double xv = x[idx];
        if (!(isfinite(xv) && xv > 0.0)) {
            res_out = JUMP_QUIET_NAN;
            return false;
        }
        if (xv <= QUANTUM_UM) {
            res_out = 0.0;
            return true;
        }
        const double r = secant_reservoir(xv, -QUANTUM_UM);
        if (!(isfinite(r) && r > 0.0)) {
            res_out = JUMP_QUIET_NAN;
            return false;
        }
        res_out = r;
        return true;
    }
    const int pk = idx - MOL;
    if (pk < 0 || pk >= BND) {
        res_out = JUMP_QUIET_NAN;
        return false;
    }
    const double pv = p_mid[pk];
    if (!(isfinite(pv) && pv > 0.0)) {
        res_out = JUMP_QUIET_NAN;
        return false;
    }
    res_out = pv;
    return true;
}

// Validate initial ring integer quantization and draw initial Exp(1) ring hazards.
template <typename XArr, typename RemArr, typename FiredArr>
__device__ __forceinline__ bool init_ring_jump_hazards(
    XArr x_init,
    uint64_t prng_key,
    RemArr remaining,
    FiredArr fired
) {
    if constexpr (coop_ring_cfg::ENABLED == 0) {
        (void)x_init; (void)prng_key; (void)remaining; (void)fired;
        return true;
    } else {
        for (int j = 0; j < N_SHAFTS; ++j) {
            int a = 0, b = 0, k = 0, n = 0;
            if (!ring_jump_detail::decode_ring_triplet(x_init, j, a, b, k, n)) {
                return false;
            }
        }
        for (int r = 0; r < coop_ring_cfg::N_CHANNELS; ++r) {
            const int e = N_JUMP_CHANNELS + r;
            fired[e] = 0u;
            const double haz = splitmix64_exp_threshold(
                prng_key,
                coop_ring_cfg::PRNG_CH_OFFSET + 2u * static_cast<uint32_t>(r),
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

// Exact proposal propensity evaluation (s^-1) for cooperative ring-binding channel `r in 0..8*N_SHAFTS-1`.
template <typename XArr, typename CtxT>
__device__ __forceinline__ bool eval_ring_jump_propensity(
    int r,
    XArr x,
    const double* __restrict__ p_mid,
    const CtxT &ctx,
    double &rate_out
) {
    if constexpr (coop_ring_cfg::ENABLED == 0 || CtxT::IS_ENABLED == 0) {
        (void)r; (void)x; (void)p_mid; (void)ctx;
        rate_out = 0.0;
        return true;
    } else {
        if (r < 0 || r >= coop_ring_cfg::N_CHANNELS || !ctx.ring_states || !ctx.cw) {
            rate_out = JUMP_QUIET_NAN;
            return false;
        }
        const int j = r >> 3;
        const int m = r & 7;
        int a = 0, b = 0, k = 0, n = 0;
        if (!ring_jump_detail::decode_ring_triplet(x, j, a, b, k, n)) {
            rate_out = JUMP_QUIET_NAN;
            return false;
        }
        const int s = static_cast<int>(ctx.ring_states[j]);
        if (s != 0 && s != 1) {
            rate_out = JUMP_QUIET_NAN;
            return false;
        }
        const double cw_j = ctx.cw[j];
        const bool is_cw = (cw_j != 0.0);
        const int dir_bit = is_cw ? 1 : 0;
        const bool reversible =
            (ring_cfg::COUPLE_DIR_LOG != 0) &&
            (ctx.policy == ring_jump_detail::POLICY_REVERSIBLE_MARK_SWITCH ||
             ctx.policy == ring_jump_detail::POLICY_IMPOSED_DIRECTION_TAPE);

        // Zero-rate lock across all 8 ring-binding channels when reversible && is_cw && n == 0
        if (reversible && is_cw && n == 0) {
            rate_out = 0.0;
            return true;
        }

        const double xgate = (CW_EXCHANGE_GATE_ENABLED != 0 && is_cw) ? cw_access : 1.0;
        const double keep = 1.0 - cw_j * release_fraction;
        const double rel_part = 1.0 - keep;
        const int p_base = 4 * j;
        double rate = 0.0;

        if (m == 0) {
            if (a > 0) {
                double res_fs = 0.0;
                if (!eval_cofactor_reservoir(coop_ring_cfg::FREE_SUB_IDX, x, p_mid, res_fs)) {
                    rate_out = JUMP_QUIET_NAN;
                    return false;
                }
                if (res_fs > 0.0) {
                    double d_ell = 0.0;
                    if (!ring_jump_detail::delta_ell_n(
                            ctx.d_ring_weight, ctx.d_switch_log, j, n, n + 1, k,
                            s, dir_bit, reversible, d_ell)) {
                        rate_out = JUMP_QUIET_NAN;
                        return false;
                    }
                    rate = (((xgate * coop_ring_cfg::kfwd(p_base + 0)) * res_fs) * static_cast<double>(a))
                         * exp(0.5 * d_ell);
                }
            }
        } else if (m == 1) {
            if (b > 0 && (!reversible || !is_cw || n > 1)) {
                double d_ell = 0.0;
                if (!ring_jump_detail::delta_ell_n(
                        ctx.d_ring_weight, ctx.d_switch_log, j, n, n - 1, k,
                        s, dir_bit, reversible, d_ell)) {
                    rate_out = JUMP_QUIET_NAN;
                    return false;
                }
                rate = ((xgate * coop_ring_cfg::krev(p_base + 0)) * static_cast<double>(b))
                     * exp(0.5 * d_ell);
            }
        } else if (m == 2) {
            if (b > 0) {
                double w1 = 0.0;
                if (!ring_jump_detail::read_table_ldg(
                        ctx.d_ring_weight, j, n, s, 1, MAX_RING_SITES, w1)) {
                    rate_out = JUMP_QUIET_NAN;
                    return false;
                }
                rate = ((coop_ring_cfg::kfwd(p_base + 1) * RING_LOCAL_SUPPORT_LIMIT) * static_cast<double>(b))
                     * exp(w1);
            }
        } else if (m == 3) {
            if (k > 0) {
                rate = coop_ring_cfg::krev(p_base + 1) * static_cast<double>(k);
            }
        } else if (m == 4) {
            if (k > 0 && keep > 0.0) {
                double res_w = 0.0;
                if (!eval_cofactor_reservoir(coop_ring_cfg::WATER_IDX, x, p_mid, res_w)) {
                    rate_out = JUMP_QUIET_NAN;
                    return false;
                }
                rate = ((keep * coop_ring_cfg::kfwd(p_base + 2)) * static_cast<double>(k)) * res_w;
            }
        } else if (m == 5) {
            if (b > 0 && keep > 0.0) {
                double w1 = 0.0;
                if (!ring_jump_detail::read_table_ldg(
                        ctx.d_ring_weight, j, n, s, 1, MAX_RING_SITES, w1)) {
                    rate_out = JUMP_QUIET_NAN;
                    return false;
                }
                rate = (((keep * coop_ring_cfg::krev(p_base + 2)) * static_cast<double>(b))
                        * RING_REVERSE_SUPPORT_LIMIT) * exp(w1);
            }
        } else if (m == 6) {
            if (k > 0 && rel_part > 0.0 && (!reversible || !is_cw || n > 1)) {
                double res_w = 0.0;
                if (!eval_cofactor_reservoir(coop_ring_cfg::WATER_IDX, x, p_mid, res_w)) {
                    rate_out = JUMP_QUIET_NAN;
                    return false;
                }
                rate = ((rel_part * coop_ring_cfg::kfwd(p_base + 3)) * static_cast<double>(k)) * res_w;
            }
        } else { // m == 7
            if (a > 0 && rel_part > 0.0) {
                double res_fs = 0.0;
                if (!eval_cofactor_reservoir(coop_ring_cfg::FREE_SUB_IDX, x, p_mid, res_fs)) {
                    rate_out = JUMP_QUIET_NAN;
                    return false;
                }
                if (res_fs > 0.0) {
                    double d_ell = 0.0;
                    if (!ring_jump_detail::delta_ell_nk_plus(
                            ctx.d_ring_weight, ctx.d_switch_log, j, n, k,
                            s, dir_bit, reversible, d_ell)) {
                        rate_out = JUMP_QUIET_NAN;
                        return false;
                    }
                    rate = ((((rel_part * coop_ring_cfg::krev(p_base + 3)) * res_fs)
                             * static_cast<double>(a)) * RING_REVERSE_SUPPORT_LIMIT) * exp(d_ell);
                }
            }
        }

        if (!(isfinite(rate) && rate >= 0.0)) {
            rate_out = JUMP_QUIET_NAN;
            return false;
        }
        rate_out = rate;
        return true;
    }
}

// Fail-closed Lewis-Shedler thinning acceptance for thinned ring-binding channels (m in {2, 5, 7}).
template <typename TrackerT, typename LogViewT>
__device__ __forceinline__ bool ring_thinning_accept(
    TrackerT &trk,
    double t_prop,
    int e_win,
    bool is_local,
    double actual,
    double limit,
    double u_acc,
    bool &accepted,
    int &err_code,
    LogViewT* flog
) {
    accepted = false;
    err_code = 0;
    if (!(isfinite(t_prop) && isfinite(trk.last_thinned_time) && t_prop >= trk.last_thinned_time)) {
        err_code = ERR_THINNED_TIME_NONMONOTONIC;
        return false;
    }
    if (!(isfinite(limit) && limit > 0.0 && isfinite(actual) && actual >= 0.0 && actual <= limit)) {
        err_code = ERR_SUPPORT_BOUND_VIOLATION;
        return false;
    }
    const double ratio = actual / limit;
    if (!isfinite(ratio)) {
        err_code = ERR_SUPPORT_BOUND_VIOLATION;
        return false;
    }
    if (is_local) {
        trk.max_local_ratio = fmax(trk.max_local_ratio, ratio);
    } else {
        trk.max_reverse_ratio = fmax(trk.max_reverse_ratio, ratio);
    }
    trk.last_thinned_time = t_prop;
    trk.thinned_count += 1u;
    ring_jump_detail::record_ring_thinning_log(flog, t_prop, e_win, ratio);
    accepted = (ring_jump_detail::rj_mul_rn(u_acc, limit) < actual);
    return true;
}

// Execute one cooperative ring-binding jump channel (lane 0 in warp mode, per-thread in thread mode).
// Returns 0 on success (accepted or cleanly rejected thinned offer), or unified device error code
// (ERR_JUMP_STEP_FAILED=26, ERR_THINNED_TIME_NONMONOTONIC=27, ERR_SUPPORT_BOUND_VIOLATION=28).
template <bool TRACK_EXTENTS, bool FAST_LOG,
          typename XArr, typename XcArr, typename LogArr, typename InvArr,
          typename RemArr, typename FiredArr, typename CtxT>
__device__ __forceinline__ int fire_ring_jump_common(
    int e_win,
    double t_prop,
    XArr x,
    XcArr xc,
    LogArr log_x,
    InvArr inv_x,
    const double* __restrict__ p_mid,
    const double* __restrict__ log_p_mid,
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
    const JumpLogView &log_view,
    const CtxT &ctx
) {
    if constexpr (coop_ring_cfg::ENABLED == 0 || CtxT::IS_ENABLED == 0) {
        (void)e_win; (void)t_prop; (void)x; (void)xc; (void)log_x; (void)inv_x;
        (void)p_mid; (void)log_p_mid; (void)remaining; (void)fired; (void)correction;
        (void)disc_signal; (void)disc_exchange;
        (void)additional_bath; (void)additional_bath_err;
        (void)signal_mid; (void)signal_mid_err; (void)min_bio;
        (void)reactions_soa; (void)rc_soa; (void)stride; (void)b;
        (void)prng_key; (void)stats; (void)log_view; (void)ctx;
        return 0;
    } else {
        const int r = e_win - N_JUMP_CHANNELS;
        if (r < 0 || r >= coop_ring_cfg::N_CHANNELS ||
            !ctx.ring_states || !ctx.cw ||
            !ctx.switch_heat_tot || !ctx.switch_heat_err ||
            !ctx.switch_dG_tot || !ctx.switch_dG_err) {
            return JUMP_ERR_STEP_FAILED;
        }
        const int j = r >> 3;
        const int m = r & 7;
        int a = 0, b_cnt = 0, k = 0, n = 0;
        if (!ring_jump_detail::decode_ring_triplet(x, j, a, b_cnt, k, n)) {
            return JUMP_ERR_STEP_FAILED;
        }
        const int s = static_cast<int>(ctx.ring_states[j]);
        if (s != 0 && s != 1) {
            return JUMP_ERR_STEP_FAILED;
        }
        const int dir_bit = (ctx.cw[j] != 0.0) ? 1 : 0;
        const bool reversible =
            (ring_cfg::COUPLE_DIR_LOG != 0) &&
            (ctx.policy == ring_jump_detail::POLICY_REVERSIBLE_MARK_SWITCH ||
             ctx.policy == ring_jump_detail::POLICY_IMPOSED_DIRECTION_TAPE);

        const int r_base = RING_FIRST + 3 * j;
        const int e_sp = r_base + 0;
        const int u_sp = r_base + 1;
        const int b_sp = r_base + 2;
        const int fs_idx = coop_ring_cfg::FREE_SUB_IDX;
        const int loc_idx = coop_ring_cfg::local_lig_idx(j);
        const int fl_idx = coop_ring_cfg::FREE_LIG_IDX;
        const int wat_idx = coop_ring_cfg::WATER_IDX;
        const int pi_idx = coop_ring_cfg::PI_IDX;
        const int pr_idx = coop_ring_cfg::PROTON_IDX;

        int src_sp = 0, dst_sp = 0, z_src = 0, z_dst = 0;
        int pair_i = 0;
        double psgn = 1.0;
        int cin_idx[4] = {-1, -1, -1, -1};
        int cout_idx[4] = {-1, -1, -1, -1};
        int n_cin = 0, n_cout = 0;
        bool is_thinned = false;
        bool is_local = false;

        if (m == 0) {
            src_sp = e_sp; dst_sp = u_sp; z_src = a; z_dst = b_cnt;
            pair_i = 0; psgn = 1.0;
            cin_idx[0] = fs_idx; n_cin = 1;
        } else if (m == 1) {
            src_sp = u_sp; dst_sp = e_sp; z_src = b_cnt; z_dst = a;
            pair_i = 0; psgn = -1.0;
            cout_idx[0] = fs_idx; n_cout = 1;
        } else if (m == 2) {
            src_sp = u_sp; dst_sp = b_sp; z_src = b_cnt; z_dst = k;
            pair_i = 1; psgn = 1.0;
            cin_idx[0] = loc_idx; n_cin = 1;
            is_thinned = true; is_local = true;
        } else if (m == 3) {
            src_sp = b_sp; dst_sp = u_sp; z_src = k; z_dst = b_cnt;
            pair_i = 1; psgn = -1.0;
            cout_idx[0] = loc_idx; n_cout = 1;
        } else if (m == 4) {
            src_sp = b_sp; dst_sp = u_sp; z_src = k; z_dst = b_cnt;
            pair_i = 2; psgn = 1.0;
            cin_idx[0] = wat_idx; n_cin = 1;
            cout_idx[0] = fl_idx; cout_idx[1] = pi_idx; cout_idx[2] = pr_idx; n_cout = 3;
        } else if (m == 5) {
            src_sp = u_sp; dst_sp = b_sp; z_src = b_cnt; z_dst = k;
            pair_i = 2; psgn = -1.0;
            cin_idx[0] = fl_idx; cin_idx[1] = pi_idx; cin_idx[2] = pr_idx; n_cin = 3;
            cout_idx[0] = wat_idx; n_cout = 1;
            is_thinned = true; is_local = false;
        } else if (m == 6) {
            src_sp = b_sp; dst_sp = e_sp; z_src = k; z_dst = a;
            pair_i = 3; psgn = 1.0;
            cin_idx[0] = wat_idx; n_cin = 1;
            cout_idx[0] = fs_idx; cout_idx[1] = fl_idx; cout_idx[2] = pi_idx; cout_idx[3] = pr_idx;
            n_cout = 4;
        } else { // m == 7
            src_sp = e_sp; dst_sp = b_sp; z_src = a; z_dst = k;
            pair_i = 3; psgn = -1.0;
            cin_idx[0] = fs_idx; cin_idx[1] = fl_idx; cin_idx[2] = pi_idx; cin_idx[3] = pr_idx;
            n_cin = 4;
            cout_idx[0] = wat_idx; n_cout = 1;
            is_thinned = true; is_local = false;
        }

        if (z_src <= 0) {
            return JUMP_ERR_STEP_FAILED;
        }

        const uint32_t cur_ord = fired[e_win];
        const uint32_t next_ord = cur_ord + 1u;
        const uint32_t ch_haz = coop_ring_cfg::PRNG_CH_OFFSET + 2u * static_cast<uint32_t>(r);
        const double next_haz = splitmix64_exp_threshold(prng_key, ch_haz, next_ord);
        if (!(isfinite(next_haz) && next_haz >= 0.0)) {
            return JUMP_ERR_STEP_FAILED;
        }

        bool accepted = true;
        if (is_thinned) {
            if (!ctx.trk) {
                return JUMP_ERR_STEP_FAILED;
            }
            double actual = 0.0;
            double limit = 0.0;
            if (is_local) {
                if (!eval_cofactor_reservoir(loc_idx, x, p_mid, actual)) {
                    return JUMP_ERR_STEP_FAILED;
                }
                limit = RING_LOCAL_SUPPORT_LIMIT;
            } else {
                double r_fl = 0.0, r_pi = 0.0, r_h = 0.0;
                if (!eval_cofactor_reservoir(fl_idx, x, p_mid, r_fl) ||
                    !eval_cofactor_reservoir(pi_idx, x, p_mid, r_pi) ||
                    !eval_cofactor_reservoir(pr_idx, x, p_mid, r_h)) {
                    return JUMP_ERR_STEP_FAILED;
                }
                actual = (r_fl * r_pi) * r_h;
                limit = RING_REVERSE_SUPPORT_LIMIT;
            }
            const double u_acc = splitmix64_u01(prng_key, ch_haz + 1u, cur_ord);
            int th_err = 0;
            if (!ring_thinning_accept(
                    *ctx.trk, t_prop, e_win, is_local, actual, limit, u_acc,
                    accepted, th_err, ctx.flog)) {
                return th_err;
            }
        }

        // Always advance ordinal & redraw Exp(1) threshold (both accepted and rejected)
        fired[e_win] = next_ord;
        remaining[e_win] = next_haz;
        if (!accepted) {
            return 0;
        }

        const double q = QUANTUM_UM;
        const double chem_scale = 0.001 * gibbs_scale;

        // 1. Exact discrete Stirling chemical-potential delta for ring species (zero remainder)
        double j_heat_int = 0.0;
        double j_heat_ports = 0.0;
        double j_exch = 0.0;
        j_heat_int += -chem_scale * (-q) * (c_signal_mu[src_sp] + log(q * static_cast<double>(z_src)));
        j_heat_int += -chem_scale * (+q) * (c_signal_mu[dst_sp] + log(q * static_cast<double>(z_dst + 1)));

        // 2. Multi-cofactor trial-then-commit validation (before any state mutation)
        double cin_nx[4] = {0.0, 0.0, 0.0, 0.0};
        double cin_nxc[4] = {0.0, 0.0, 0.0, 0.0};
        double cout_nx[4] = {0.0, 0.0, 0.0, 0.0};
        double cout_nxc[4] = {0.0, 0.0, 0.0, 0.0};

        for (int ci = 0; ci < n_cin; ++ci) {
            const int c = cin_idx[ci];
            if (c < MOL) {
                double ml = 0.0;
                if (!secant_mean_log_checked(x[c], -q, ml)) {
                    return JUMP_ERR_STEP_FAILED;
                }
                double nx = x[c], nxc = xc[c];
                plus(nx, nxc, -q);
                if (!(isfinite(nx) && nx > 0.0)) {
                    return JUMP_ERR_STEP_FAILED;
                }
                j_heat_int += -chem_scale * (-q) * (c_signal_mu[c] + ml);
                cin_nx[ci] = nx;
                cin_nxc[ci] = nxc;
            } else {
                const int pk = c - MOL;
                if (pk < 0 || pk >= BND) return JUMP_ERR_STEP_FAILED;
                const double lp = (FAST_LOG && log_p_mid) ? log_p_mid[pk] : log(p_mid[pk]);
                const double ep = -chem_scale * (-q) * (c_signal_mu[c] + lp);
                j_heat_ports += ep;
                if (c_port_external[pk] != 0) j_exch += ep;
            }
        }
        for (int co = 0; co < n_cout; ++co) {
            const int c = cout_idx[co];
            if (c < MOL) {
                double ml = 0.0;
                if (!secant_mean_log_checked(x[c], +q, ml)) {
                    return JUMP_ERR_STEP_FAILED;
                }
                double nx = x[c], nxc = xc[c];
                plus(nx, nxc, +q);
                if (!(isfinite(nx) && nx > 0.0)) {
                    return JUMP_ERR_STEP_FAILED;
                }
                j_heat_int += -chem_scale * (+q) * (c_signal_mu[c] + ml);
                cout_nx[co] = nx;
                cout_nxc[co] = nxc;
            } else {
                const int pk = c - MOL;
                if (pk < 0 || pk >= BND) return JUMP_ERR_STEP_FAILED;
                const double lp = (FAST_LOG && log_p_mid) ? log_p_mid[pk] : log(p_mid[pk]);
                const double ep = -chem_scale * (+q) * (c_signal_mu[c] + lp);
                j_heat_ports += ep;
                if (c_port_external[pk] != 0) j_exch += ep;
            }
        }

        // 3. Exact offset-cancelling cooperative potential difference d_ell = ell(after) - ell(before)
        double d_ell = 0.0;
        bool ell_ok = false;
        if (m == 0) {
            ell_ok = ring_jump_detail::delta_ell_n(
                ctx.d_ring_weight, ctx.d_switch_log, j, n, n + 1, k, s, dir_bit, reversible, d_ell
            );
        } else if (m == 1) {
            ell_ok = ring_jump_detail::delta_ell_n(
                ctx.d_ring_weight, ctx.d_switch_log, j, n, n - 1, k, s, dir_bit, reversible, d_ell
            );
        } else if (m == 2 || m == 5) {
            ell_ok = ring_jump_detail::read_table_ldg(
                ctx.d_ring_weight, j, n, s, 1, MAX_RING_SITES, d_ell
            );
        } else if (m == 3 || m == 4) {
            double w1 = 0.0;
            ell_ok = ring_jump_detail::read_table_ldg(
                ctx.d_ring_weight, j, n, s, 1, MAX_RING_SITES, w1
            );
            d_ell = -w1;
        } else if (m == 6) {
            ell_ok = ring_jump_detail::delta_ell_nk_minus(
                ctx.d_ring_weight, ctx.d_switch_log, j, n, k, s, dir_bit, reversible, d_ell
            );
        } else { // m == 7
            ell_ok = ring_jump_detail::delta_ell_nk_plus(
                ctx.d_ring_weight, ctx.d_switch_log, j, n, k, s, dir_bit, reversible, d_ell
            );
        }
        if (!ell_ok) {
            return JUMP_ERR_STEP_FAILED;
        }

        const double q_coop = ring_jump_detail::rj_mul_rn(kb_pJ, d_ell);
        const double dG_coop = -q_coop;
        const double j_tot = j_heat_int + j_heat_ports + q_coop;
        if (!(isfinite(j_heat_int) && isfinite(j_heat_ports) &&
              isfinite(j_exch) && isfinite(q_coop) && isfinite(j_tot))) {
            return JUMP_ERR_STEP_FAILED;
        }

        // 4. Commit exact zero-drift integer ring concentrations + cofactors + ledger + extents
        const double x_src_new = ring_jump_detail::rj_mul_rn(static_cast<double>(z_src - 1), q);
        const double x_dst_new = ring_jump_detail::rj_mul_rn(static_cast<double>(z_dst + 1), q);
        x[src_sp] = x_src_new;
        xc[src_sp] = 0.0;
        x[dst_sp] = x_dst_new;
        xc[dst_sp] = 0.0;
        if constexpr (FAST_LOG) {
            log_x[src_sp] = (z_src > 1) ? log(x_src_new) : 0.0;
            inv_x[src_sp] = (z_src > 1) ? (1.0 / x_src_new) : 0.0;
            log_x[dst_sp] = log(x_dst_new);
            inv_x[dst_sp] = 1.0 / x_dst_new;
        } else {
            (void)log_x; (void)inv_x; (void)log_p_mid;
        }

        for (int ci = 0; ci < n_cin; ++ci) {
            const int c = cin_idx[ci];
            if (c < MOL) {
                x[c] = cin_nx[ci];
                xc[c] = cin_nxc[ci];
                if constexpr (FAST_LOG) {
                    log_x[c] = log(cin_nx[ci]);
                    inv_x[c] = 1.0 / cin_nx[ci];
                }
                min_bio = fmin(min_bio, cin_nx[ci]);
            } else {
                correction[c - MOL] += 0.001 * (-q);
            }
        }
        for (int co = 0; co < n_cout; ++co) {
            const int c = cout_idx[co];
            if (c < MOL) {
                x[c] = cout_nx[co];
                xc[c] = cout_nxc[co];
                if constexpr (FAST_LOG) {
                    log_x[c] = log(cout_nx[co]);
                    inv_x[c] = 1.0 / cout_nx[co];
                }
                min_bio = fmin(min_bio, cout_nx[co]);
            } else {
                correction[c - MOL] += 0.001 * (+q);
            }
        }

        disc_signal += j_heat_int;
        disc_exchange += j_exch;
        plus(additional_bath, additional_bath_err, j_exch);
        plus(signal_mid, signal_mid_err, j_heat_int + j_heat_ports);
        plus(*ctx.switch_heat_tot, *ctx.switch_heat_err, q_coop);
        plus(*ctx.switch_dG_tot, *ctx.switch_dG_err, dG_coop);
        plus(stats.jump_heat_tot, stats.jump_heat_err, j_tot);
        stats.min_jump_heat = fmin(stats.min_jump_heat, j_tot);
        stats.total_jumps += 1u;

        if constexpr (TRACK_EXTENTS) {
            if (reactions_soa && rc_soa) {
                const int prid = coop_ring_cfg::rxn_id(4 * j + pair_i);
                acc_extent_soa(reactions_soa, rc_soa, stride, b, prid, psgn * q);
            }
        } else {
            (void)reactions_soa; (void)rc_soa; (void)stride; (void)b;
        }

        record_jump_log(log_view, t_prop, e_win);
        return 0;
    }
}

} // namespace cells_cuda_fused
#endif
