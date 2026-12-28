// Hook D: Optional zero-heap streaming Poisson refresh queue (<= 20 streams),
// Lewis-Shedler thinning hook with monotonicity and support-bound auditing,
// reversible bidirectional mark-switch policy, and deterministic imposed
// direction-tape replay using __ldg() read-only global lookup tables.
//
// All device code compiles out cleanly via `if constexpr (HAS_SWITCH_RINGS != 0)`
// when disabled, guaranteeing 0-ULP invariance, zero extra registers, zero SMEM,
// and zero __constant__ footprint on disabled graphs.
//
// Reuses stateless counter-addressed SplitMix64 primitives (`splitmix64_step`,
// `splitmix64_u01`, `splitmix64_exp_threshold`) from `discrete_jump.cuh` with
// zero duplicate PRNG definitions.
//
// Thermodynamic heat sign convention for read-only global `d_switch_log`:
//   `d_switch_log[switch_table_index(shaft, n_sites, state, dir, max_ring_sites)]`
//   stores the dimensionless transition free-energy change
//       log_q = dG_transition / (k_B T) = ln(k_reverse / k_forward)
//   for switching out of `state` (0 or 1) in direction `dir`
//   (`dir = 0`: entry 0 -> 1; `dir = 1`: exit 1 -> 0).
//   On an accepted switch, the exact heat dissipated to the bath is:
//       transition_heat_pJ = -kb_t_pJ * log_q = -dG_transition
//                          = +k_B T * ln(k_forward / k_reverse),
//   preserving exact world free-energy closure (dG_transition + Q_bath == 0)
//   and exact zero cycle heat around any closed 0 -> 1 -> 0 loop at fixed n_sites.
#pragma once

#include "common.cuh"
#include "discrete_jump.cuh"
#include <type_traits>

#if defined(__CUDA_ARCH__)
#define CELLS_POISSON_UNROLL _Pragma("unroll")
#else
#define CELLS_POISSON_UNROLL
#endif

namespace cells_cuda_fused {

// ---------------------------------------------------------------------------
// Unified Hook D device error codes & policy constants
// ---------------------------------------------------------------------------
// Uses RING_ERR_* / RING_POLICY_* names so Stage 2b's unified `common.cuh`
// error-code enum (`ERR_THINNED_TIME_NONMONOTONIC`, etc.) causes zero
// redefinition when wired in.
constexpr int RING_ERR_INVALID_MARK              = 12;
constexpr int RING_ERR_RATE_BOUND_VIOLATION      = 22;
constexpr int RING_ERR_THINNED_TIME_NONMONOTONIC = 27;
constexpr int RING_ERR_SUPPORT_BOUND_VIOLATION   = 28;
constexpr int RING_ERR_DIRECTION_TAPE_INVALID    = 29;

constexpr int RING_POLICY_REVERSIBLE_MARK_SWITCH = 4;
constexpr int RING_POLICY_IMPOSED_DIRECTION_TAPE = 5;

// Named Stage 3 Hook D mode constants matching hooks.py
// (RingOccupancyMode, RefreshTransitionMode).
constexpr int RING_OCC_BOUND_SPECIES           = 0;
constexpr int RING_OCC_COMPLEMENT_EMPTY        = 1;

constexpr int RING_REFRESH_AUDIT_ONLY          = 0;
constexpr int RING_REFRESH_BOLTZMANN_RING_FLIP = 1;
constexpr int RING_REFRESH_OCCUPANCY_STEP      = 2;

constexpr int RING_SWITCH_TABLE_DIRECTION      = 0;
constexpr int RING_SWITCH_TABLE_CONFORMATIONAL = 1;

constexpr int MAX_REFRESH_STREAMS = 20;

// ---------------------------------------------------------------------------
// FMA-immune FP64 rounding, finiteness, and read-only __ldg() helpers
// ---------------------------------------------------------------------------

namespace poisson_detail {

__device__ __forceinline__ bool is_finite_f64(double x) {
#ifdef __CUDA_ARCH__
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}

__device__ __forceinline__ long long llround_f64(double x) {
#ifdef __CUDA_ARCH__
    return llround(x);
#else
    return std::llround(x);
#endif
}

__device__ __forceinline__ double exp_f64(double x) {
#ifdef __CUDA_ARCH__
    return exp(x);
#else
    return std::exp(x);
#endif
}

__device__ __forceinline__ double log_f64(double x) {
#ifdef __CUDA_ARCH__
    return log(x);
#else
    return std::log(x);
#endif
}

__device__ __forceinline__ double log1p_f64(double x) {
#ifdef __CUDA_ARCH__
    return log1p(x);
#else
    return std::log1p(x);
#endif
}

__device__ __forceinline__ double fabs_f64(double x) {
#ifdef __CUDA_ARCH__
    return fabs(x);
#else
    return std::fabs(x);
#endif
}

__device__ __forceinline__ double logistic_f64(double z) {
    if (z >= 0.0) {
        return 1.0 / (1.0 + exp_f64(-z));
    }
    const double ez = exp_f64(z);
    return ez / (1.0 + ez);
}

__device__ __forceinline__ double secant_mean_log_f64(double x0, double dx) {
    const double d = dx / x0;
    if (fabs_f64(d) < 1.0e-3) {
        return log_f64(x0) + d * (
            0.5 + d * ((-1.0 / 6.0) + d * ((1.0 / 12.0) + d * (-0.05 + d * (1.0 / 30.0))))
        );
    }
    return log_f64(x0) + ((1.0 + d) * log1p_f64(d) - d) / d;
}

} // namespace poisson_detail

__device__ __forceinline__ double dadd_rn(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dadd_rn(a, b);
#else
    return a + b;
#endif
}

__device__ __forceinline__ double dsub_rn(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dsub_rn(a, b);
#else
    return a - b;
#endif
}

__device__ __forceinline__ double dmul_rn(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}

__device__ __forceinline__ double ldg_f64(const double* __restrict__ ptr) {
#ifdef __CUDA_ARCH__
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ int32_t ldg_i32(const int32_t* __restrict__ ptr) {
#ifdef __CUDA_ARCH__
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

// Flat C-contiguous index into read-only global ring lookup tables of shape
// [n_shafts, max_ring_sites + 1, 2, 2]:
//   - ring_weight_table
//   - switch_rate_table
//   - switch_log_table
__device__ __forceinline__ constexpr int switch_table_index(
    int shaft,
    int n_sites,
    int state,
    int dir,
    int max_ring_sites
) {
    return (((shaft * (max_ring_sites + 1) + n_sites) * 2 + state) * 2 + dir);
}

// Bounds-checked read-only __ldg() loader for any [n_shafts, max_ring_sites+1, 2, 2]
// ring lookup table (ring_weight_table, switch_rate_table, switch_log_table).
__device__ __forceinline__ bool read_ring_table_entry(
    const double* __restrict__ d_table,
    int shaft,
    int n_sites,
    int state,
    int dir,
    int max_ring_sites,
    double &val_out
) {
    if constexpr (HAS_SWITCH_RINGS == 0) {
        (void)d_table; (void)shaft; (void)n_sites;
        (void)state; (void)dir; (void)max_ring_sites;
        val_out = 0.0;
        return true;
    } else {
        if (!d_table || shaft < 0 || shaft >= N_SHAFTS ||
            max_ring_sites < 0 || n_sites < 0 || n_sites > max_ring_sites ||
            (state != 0 && state != 1) || (dir != 0 && dir != 1)) {
            val_out = 0.0;
            return false;
        }
        const int idx = switch_table_index(shaft, n_sites, state, dir, max_ring_sites);
        const double v = ldg_f64(&d_table[idx]);
        if (!poisson_detail::is_finite_f64(v)) {
            val_out = 0.0;
            return false;
        }
        val_out = v;
        return true;
    }
}

// ---------------------------------------------------------------------------
// Zero-heap streaming Poisson refresh queue (<= 408 B/cell, exact k-way merge)
// ---------------------------------------------------------------------------
// Generates and merges up to MAX_REFRESH_STREAMS independent homogeneous
// Poisson refresh streams on the fly using stateless counter-addressed
// SplitMix64 channels:
//   - arrival inter-event threshold channel: `channel_base + 2u * s`
//   - paired uniform U(0,1) draw channel:    `channel_base + 2u * s + 1u`
// Strictly minimizes `(next_time[s], s)` (ascending `(time, stream)` tie-break)
// and updates arrival times via FMA-immune `dadd_rn(next_time[s], dmul_rn(thresh, inv_rate))`,
// matching a pre-generated and `(time, stream)`-sorted reference event list 0-ULP
// at any simulation horizon with zero heap allocation and zero overflow risk.
struct StreamingRefreshQueue {
    double   next_time[MAX_REFRESH_STREAMS]; // 160 B
    double   next_draw[MAX_REFRESH_STREAMS]; // 160 B
    uint32_t next_ord[MAX_REFRESH_STREAMS];  //  80 B
    int      n_active;                       //   4 B
    int      _pad;                           //   4 B

    __device__ __forceinline__ bool init(
        uint64_t key64,
        int n_shafts,
        int streams_per_shaft,
        const double* __restrict__ inv_refresh_rate,
        uint32_t channel_base,
        uint64_t salt = 0ull
    ) {
        if constexpr (HAS_SWITCH_RINGS == 0) {
            (void)key64; (void)n_shafts; (void)streams_per_shaft;
            (void)inv_refresh_rate; (void)channel_base; (void)salt;
            return true;
        } else {
            n_active = 0;
            _pad = 0;

            if (n_shafts < 0 || streams_per_shaft < 0) {
                return false;
            }
            if (n_shafts == 0 || streams_per_shaft == 0) {
                for (int s = 0; s < MAX_REFRESH_STREAMS; ++s) {
                    next_time[s] = INF_D;
                    next_draw[s] = 0.0;
                    next_ord[s]  = 0u;
                }
                return true;
            }
            if (n_shafts > MAX_REFRESH_STREAMS || streams_per_shaft > MAX_REFRESH_STREAMS) {
                return false;
            }
            const int total = n_shafts * streams_per_shaft;
            if (total > MAX_REFRESH_STREAMS || !inv_refresh_rate) {
                return false;
            }
            // Guard against uint32_t channel index wraparound.
            if (static_cast<uint64_t>(channel_base) + 2ull * static_cast<uint64_t>(total) > 0x100000000ull) {
                return false;
            }
            for (int j = 0; j < n_shafts; ++j) {
                const double inv_r = inv_refresh_rate[j];
                if (!(poisson_detail::is_finite_f64(inv_r) && inv_r > 0.0)) {
                    return false;
                }
            }

            for (int s = 0; s < total; ++s) {
                const int j = s / streams_per_shaft;
                const double inv_r = inv_refresh_rate[j];
                const uint32_t ch_time = channel_base + 2u * static_cast<uint32_t>(s);
                const uint32_t ch_draw = ch_time + 1u;
                const double thresh = splitmix64_exp_threshold(key64, ch_time, 0u, salt);
                const double t0 = dmul_rn(thresh, inv_r);
                const double u0 = splitmix64_u01(key64, ch_draw, 0u, salt);
                if (!(poisson_detail::is_finite_f64(t0) && t0 >= 0.0 &&
                      poisson_detail::is_finite_f64(u0) && u0 > 0.0 && u0 < 1.0)) {
                    n_active = 0;
                    return false;
                }
                next_ord[s]  = 0u;
                next_time[s] = t0;
                next_draw[s] = u0;
            }
            for (int s = total; s < MAX_REFRESH_STREAMS; ++s) {
                next_time[s] = INF_D;
                next_draw[s] = 0.0;
                next_ord[s]  = 0u;
            }
            n_active = total;
            return true;
        }
    }

    // Linear scan over s = 0 .. n_active - 1 strictly minimizing (next_time[s], s).
    // Returns false and sets (t_min = INF_D, s_min = -1) when no stream is active.
    __device__ __forceinline__ bool peek_next(double &t_min, int &s_min) const {
        if constexpr (HAS_SWITCH_RINGS == 0) {
            t_min = INF_D;
            s_min = -1;
            return false;
        } else {
            if (n_active <= 0) {
                t_min = INF_D;
                s_min = -1;
                return false;
            }
            const int n = (n_active <= MAX_REFRESH_STREAMS) ? n_active : MAX_REFRESH_STREAMS;
            double best_t = next_time[0];
            int best_s = 0;
            for (int s = 1; s < n; ++s) {
                const double ts = next_time[s];
                // Strict '<' preserves ascending stream-index tie-breaking: (time, stream).
                if (ts < best_t) {
                    best_t = ts;
                    best_s = s;
                }
            }
            t_min = best_t;
            s_min = best_s;
            return true;
        }
    }

    // Advances stream `s` to ordinal `next_ord[s] + 1`, accumulating the next
    // Exp(1) * inv_refresh_rate[s / streams_per_shaft] inter-arrival time via
    // FMA-immune `dadd_rn` + `dmul_rn` and refreshing `next_draw[s]`.
    __device__ __forceinline__ bool consume_and_advance(
        int s,
        uint64_t key64,
        int streams_per_shaft,
        const double* __restrict__ inv_refresh_rate,
        uint32_t channel_base,
        uint64_t salt = 0ull
    ) {
        if constexpr (HAS_SWITCH_RINGS == 0) {
            (void)s; (void)key64; (void)streams_per_shaft;
            (void)inv_refresh_rate; (void)channel_base; (void)salt;
            return true;
        } else {
            if (s < 0 || s >= n_active || s >= MAX_REFRESH_STREAMS ||
                streams_per_shaft <= 0 || !inv_refresh_rate) {
                return false;
            }
            if (next_ord[s] == 0xFFFFFFFFu) {
                return false;
            }
            const int j = s / streams_per_shaft;
            const double inv_r = inv_refresh_rate[j];
            if (!(poisson_detail::is_finite_f64(inv_r) && inv_r > 0.0)) {
                return false;
            }
            const uint32_t ord = next_ord[s] + 1u;
            const uint32_t ch_time = channel_base + 2u * static_cast<uint32_t>(s);
            const uint32_t ch_draw = ch_time + 1u;
            const double thresh = splitmix64_exp_threshold(key64, ch_time, ord, salt);
            const double dt = dmul_rn(thresh, inv_r);
            const double t_next = dadd_rn(next_time[s], dt);
            const double u_next = splitmix64_u01(key64, ch_draw, ord, salt);
            if (!(poisson_detail::is_finite_f64(t_next) && t_next >= next_time[s] &&
                  poisson_detail::is_finite_f64(u_next) && u_next > 0.0 && u_next < 1.0)) {
                return false;
            }
            next_ord[s]  = ord;
            next_time[s] = t_next;
            next_draw[s] = u_next;
            return true;
        }
    }

    // Convenience peek + read + advance helper returning the popped event's
    // (time, stream, uniform draw, ordinal) atomically.
    __device__ __forceinline__ bool pop_next(
        uint64_t key64,
        int streams_per_shaft,
        const double* __restrict__ inv_refresh_rate,
        uint32_t channel_base,
        double &t_out,
        int &s_out,
        double &draw_out,
        uint32_t &ord_out,
        uint64_t salt = 0ull
    ) {
        if constexpr (HAS_SWITCH_RINGS == 0) {
            (void)key64; (void)streams_per_shaft; (void)inv_refresh_rate;
            (void)channel_base; (void)salt;
            t_out = INF_D;
            s_out = -1;
            draw_out = 0.0;
            ord_out = 0u;
            return false;
        } else {
            double t_min = INF_D;
            int s_min = -1;
            if (!peek_next(t_min, s_min)) {
                t_out = INF_D;
                s_out = -1;
                draw_out = 0.0;
                ord_out = 0u;
                return false;
            }
            const double u_cur = next_draw[s_min];
            const uint32_t o_cur = next_ord[s_min];
            if (!consume_and_advance(s_min, key64, streams_per_shaft, inv_refresh_rate, channel_base, salt)) {
                t_out = INF_D;
                s_out = -1;
                draw_out = 0.0;
                ord_out = 0u;
                return false;
            }
            t_out = t_min;
            s_out = s_min;
            draw_out = u_cur;
            ord_out = o_cur;
            return true;
        }
    }
};

static_assert(sizeof(StreamingRefreshQueue) == 408, "StreamingRefreshQueue must be exactly 408 bytes");
static_assert(alignof(StreamingRefreshQueue) == 8, "StreamingRefreshQueue must be 8-byte aligned");

// ---------------------------------------------------------------------------
// Lewis-Shedler thinning hook & support-bound auditing (zero heap)
// ---------------------------------------------------------------------------
// Tracks scalar monotonicity and support-ratio maxima in registers / CellAux
// and optionally logs `(t_prop, ch_id, local_ratio)` into a caller-allocated
// bounded forensic buffer with an explicit overflow flag.
//
// Ratio definitions (upper_bound > 0.0 guaranteed before division):
//   local_ratio   = local_rate / upper_bound   (in [0, 1], checked <= local_limit)
//   reverse_ratio = reverse_rate / upper_bound (in [0, inf), checked <= reverse_limit)
struct ThinningTracker {
    double   last_thinned_time;
    uint32_t thinned_count;
    double   max_local_ratio;
    double   max_reverse_ratio;

    __device__ __forceinline__ void init(double t0 = 0.0) {
        last_thinned_time = t0;
        thinned_count     = 0u;
        max_local_ratio   = 0.0;
        max_reverse_ratio = 0.0;
    }
};

static_assert(sizeof(ThinningTracker) == 32, "ThinningTracker must be 32 bytes");

struct ThinningLogView {
    double* __restrict__   log_out;      // [max_log * 3]: (t_prop, ch_id, local_ratio)
    uint32_t* __restrict__ count_out;    // per-cell recorded entry count (<= max_log)
    uint32_t               max_log;      // maximum rows writable into log_out
    int* __restrict__      overflow_out; // set to 1 when a valid entry exceeds max_log (nullable)
};

__device__ __forceinline__ void record_thinning_log(
    ThinningLogView *flog,
    double t_prop,
    int ch_id,
    double local_ratio
) {
    if constexpr (HAS_SWITCH_RINGS == 0) {
        (void)flog; (void)t_prop; (void)ch_id; (void)local_ratio;
        return;
    } else {
        if (!flog || flog->max_log == 0u || !flog->log_out || !flog->count_out) {
            return;
        }
        const uint32_t idx = *(flog->count_out);
        if (idx < flog->max_log) {
            double* dst = flog->log_out + static_cast<size_t>(idx) * 3u;
            dst[0] = t_prop;
            dst[1] = static_cast<double>(ch_id);
            dst[2] = local_ratio;
            *(flog->count_out) = idx + 1u;
        } else if (flog->overflow_out) {
            *(flog->overflow_out) = 1;
        }
    }
}

__device__ __forceinline__ bool thinning_offer(
    ThinningTracker &trk,
    double t_prop,
    int ch_id,
    double local_rate,
    double upper_bound,
    double reverse_rate,
    double draw_u01,
    double local_limit,
    double reverse_limit,
    bool &accepted,
    int &err_code,
    ThinningLogView *flog = nullptr
) {
    if constexpr (HAS_SWITCH_RINGS == 0) {
        (void)trk; (void)t_prop; (void)ch_id; (void)local_rate;
        (void)upper_bound; (void)reverse_rate; (void)draw_u01;
        (void)local_limit; (void)reverse_limit; (void)flog;
        accepted = false;
        err_code = 0;
        return true;
    } else {
        accepted = false;
        err_code = 0;

        // 1. Strict proposal timestamp finiteness & non-decreasing monotonicity guard.
        if (!(poisson_detail::is_finite_f64(t_prop) &&
              poisson_detail::is_finite_f64(trk.last_thinned_time) &&
              t_prop >= trk.last_thinned_time)) {
            err_code = RING_ERR_THINNED_TIME_NONMONOTONIC;
            return false;
        }

        // 2. Envelope validity and local / reverse support-bound audit.
        if (!(poisson_detail::is_finite_f64(upper_bound) && upper_bound > 0.0 &&
              poisson_detail::is_finite_f64(local_rate) && local_rate >= 0.0 &&
              local_rate <= upper_bound &&
              poisson_detail::is_finite_f64(reverse_rate) && reverse_rate >= 0.0 &&
              poisson_detail::is_finite_f64(local_limit) && local_limit >= 0.0 &&
              poisson_detail::is_finite_f64(reverse_limit) && reverse_limit >= 0.0 &&
              poisson_detail::is_finite_f64(draw_u01) && draw_u01 >= 0.0 && draw_u01 <= 1.0)) {
            err_code = RING_ERR_SUPPORT_BOUND_VIOLATION;
            return false;
        }

        const double local_ratio   = local_rate / upper_bound;
        const double reverse_ratio = reverse_rate / upper_bound;
        if (!(poisson_detail::is_finite_f64(local_ratio) &&
              poisson_detail::is_finite_f64(reverse_ratio) &&
              local_ratio <= local_limit &&
              reverse_ratio <= reverse_limit)) {
            err_code = RING_ERR_SUPPORT_BOUND_VIOLATION;
            return false;
        }

        // 3. Commit tracker updates, Lewis-Shedler acceptance test, and bounded log.
        trk.last_thinned_time = t_prop;
        if (local_ratio > trk.max_local_ratio) {
            trk.max_local_ratio = local_ratio;
        }
        if (reverse_ratio > trk.max_reverse_ratio) {
            trk.max_reverse_ratio = reverse_ratio;
        }
        accepted = (dmul_rn(draw_u01, upper_bound) < local_rate);
        trk.thinned_count += 1u;
        record_thinning_log(flog, t_prop, ch_id, local_ratio);
        return true;
    }
}

__device__ __forceinline__ bool thinning_support_ok(
    const ThinningTracker &trk,
    double local_limit,
    double reverse_limit
) {
    if constexpr (HAS_SWITCH_RINGS == 0) {
        (void)trk; (void)local_limit; (void)reverse_limit;
        return true;
    } else {
        return poisson_detail::is_finite_f64(trk.max_local_ratio) &&
               poisson_detail::is_finite_f64(trk.max_reverse_ratio) &&
               poisson_detail::is_finite_f64(local_limit) &&
               poisson_detail::is_finite_f64(reverse_limit) &&
               trk.max_local_ratio >= 0.0 &&
               trk.max_reverse_ratio >= 0.0 &&
               trk.max_local_ratio <= local_limit &&
               trk.max_reverse_ratio <= reverse_limit;
    }
}

// ---------------------------------------------------------------------------
// Reversible bidirectional mark-switch & imposed direction-tape replay
// ---------------------------------------------------------------------------

// Evaluates a bidirectional thinning mark (`mark_token > 0`: entry dir=0;
// `mark_token < 0`: exit dir=1) against persistent read-only global tables
// `d_switch_rate` and `d_switch_log` via `__ldg()`.
//
// Outputs:
//   - `did_switch`: true iff state flips (`0 -> 1` on entry or `1 -> 0` on exit)
//   - `new_state`: updated binary conformational ring state in `{0, 1}`
//   - `recorded_dir_token`: `+1` on entry switch, `-1` on exit switch, `0` otherwise
//   - `transition_heat_pJ`: `-kb_t_pJ * log_q` on accepted switch, `0.0` otherwise
//   - `err_code`: `0` on success, `12` on invalid shaft/token, `22` on null table,
//     out-of-range site count/state, invalid bound/draw, or rate outside `[0, bound]`.
template <int SWITCH_TABLE_MODE = ring_cfg::SWITCH_TABLE_MODE>
__device__ __forceinline__ bool eval_reversible_mark_switch(
    const double* __restrict__ d_switch_rate,
    const double* __restrict__ d_switch_log,
    int shaft,
    int n_sites,
    int max_ring_sites,
    int ring_state,
    int mark_token,
    double mark_draw,
    double entry_bound_rate_s,
    double exit_bound_rate_s,
    bool &did_switch,
    int &new_state,
    int32_t &recorded_dir_token,
    double &transition_heat_pJ,
    int &err_code,
    double kb_t_pJ = kb_pJ,
    int ring_conf_state = -1
) {
    did_switch = false;
    new_state = ring_state;
    recorded_dir_token = 0;
    transition_heat_pJ = 0.0;
    err_code = 0;

    if constexpr (HAS_SWITCH_RINGS == 0) {
        (void)d_switch_rate; (void)d_switch_log; (void)shaft;
        (void)n_sites; (void)max_ring_sites; (void)mark_token;
        (void)mark_draw; (void)entry_bound_rate_s; (void)exit_bound_rate_s;
        (void)kb_t_pJ; (void)ring_conf_state;
        return true;
    } else {
        if (shaft < 0 || shaft >= N_SHAFTS || mark_token == 0) {
            err_code = RING_ERR_INVALID_MARK;
            return false;
        }
        if (!d_switch_rate || !d_switch_log ||
            max_ring_sites < 0 || n_sites < 0 || n_sites > max_ring_sites ||
            (ring_state != 0 && ring_state != 1) ||
            !(poisson_detail::is_finite_f64(mark_draw) && mark_draw >= 0.0 && mark_draw <= 1.0) ||
            !(poisson_detail::is_finite_f64(kb_t_pJ) && kb_t_pJ > 0.0)) {
            err_code = RING_ERR_RATE_BOUND_VIOLATION;
            return false;
        }

        const int dir = (mark_token > 0) ? 0 : 1;
        const double bound = (dir == 0) ? entry_bound_rate_s : exit_bound_rate_s;
        if (!(poisson_detail::is_finite_f64(bound) && bound > 0.0)) {
            err_code = RING_ERR_RATE_BOUND_VIOLATION;
            return false;
        }

        if constexpr (SWITCH_TABLE_MODE == RING_SWITCH_TABLE_CONFORMATIONAL) {
            if (ring_conf_state != 0 && ring_conf_state != 1) {
                err_code = RING_ERR_RATE_BOUND_VIOLATION;
                return false;
            }
            const int rate_idx = switch_table_index(
                shaft, n_sites, ring_conf_state, dir, max_ring_sites
            );
            const double rate = ldg_f64(&d_switch_rate[rate_idx]);
            if (!(poisson_detail::is_finite_f64(rate) && rate >= 0.0 && rate <= bound)) {
                err_code = RING_ERR_RATE_BOUND_VIOLATION;
                return false;
            }

            const bool eligible = (dir == 0 && ring_state == 0) || (dir == 1 && ring_state == 1);
            if (eligible && (dmul_rn(mark_draw, bound) < rate)) {
                const int ns_dir = (dir == 0) ? 1 : 0;
                const int log_cur_idx = switch_table_index(
                    shaft, n_sites, ring_conf_state, ring_state, max_ring_sites
                );
                const int log_new_idx = switch_table_index(
                    shaft, n_sites, ring_conf_state, ns_dir, max_ring_sites
                );
                const double log_cur = ldg_f64(&d_switch_log[log_cur_idx]);
                const double log_new = ldg_f64(&d_switch_log[log_new_idx]);
                if (!(poisson_detail::is_finite_f64(log_cur) &&
                      poisson_detail::is_finite_f64(log_new))) {
                    err_code = RING_ERR_RATE_BOUND_VIOLATION;
                    return false;
                }
                const double d_log = dsub_rn(log_new, log_cur);
                const double heat = dmul_rn(kb_t_pJ, d_log);
                if (!(poisson_detail::is_finite_f64(d_log) &&
                      poisson_detail::is_finite_f64(heat))) {
                    err_code = RING_ERR_RATE_BOUND_VIOLATION;
                    return false;
                }
                did_switch = true;
                new_state = ns_dir;
                recorded_dir_token = (dir == 0) ? 1 : -1;
                transition_heat_pJ = heat;
            }
            return true;
        } else {
            (void)ring_conf_state;
            const int idx = switch_table_index(shaft, n_sites, ring_state, dir, max_ring_sites);
            const double rate = ldg_f64(&d_switch_rate[idx]);
            if (!(poisson_detail::is_finite_f64(rate) && rate >= 0.0 && rate <= bound)) {
                err_code = RING_ERR_RATE_BOUND_VIOLATION;
                return false;
            }

            const bool eligible = (dir == 0 && ring_state == 0) || (dir == 1 && ring_state == 1);
            if (eligible && (dmul_rn(mark_draw, bound) < rate)) {
                const double log_q = ldg_f64(&d_switch_log[idx]);
                if (!poisson_detail::is_finite_f64(log_q)) {
                    err_code = RING_ERR_RATE_BOUND_VIOLATION;
                    return false;
                }
                const double heat = dmul_rn(-kb_t_pJ, log_q);
                if (!poisson_detail::is_finite_f64(heat)) {
                    err_code = RING_ERR_RATE_BOUND_VIOLATION;
                    return false;
                }
                did_switch = true;
                new_state = (dir == 0) ? 1 : 0;
                recorded_dir_token = (dir == 0) ? 1 : -1;
                transition_heat_pJ = heat;
            }
            return true;
        }
    }
}

// Replays a pre-recorded signed per-mark direction tape `direction_tape[mark_idx]`
// strictly in `{-1, 0, +1}`:
//   - `+1`: requires `ring_state == 0`, switches `0 -> 1` (dir = 0)
//   - `-1`: requires `ring_state == 1`, switches `1 -> 0` (dir = 1)
//   - ` 0`: preserves `ring_state`, books `0.0` heat
// Fails closed with `RING_ERR_DIRECTION_TAPE_INVALID (29)` on null tape,
// negative `mark_idx`, token outside `{-1, 0, +1}`, invalid `ring_state`, or
// incompatible transition (`+1` from state `1`, or `-1` from state `0`).
// Books exact thermodynamic transition heat whenever `did_switch` is true
// (zero missing heat accounting on imposed replay).
template <int SWITCH_TABLE_MODE = ring_cfg::SWITCH_TABLE_MODE>
__device__ __forceinline__ bool eval_imposed_direction_tape(
    const int32_t* __restrict__ direction_tape,
    int mark_idx,
    const double* __restrict__ d_switch_log,
    int shaft,
    int n_sites,
    int max_ring_sites,
    int ring_state,
    bool &did_switch,
    int &new_state,
    double &transition_heat_pJ,
    int &err_code,
    double kb_t_pJ = kb_pJ,
    int ring_conf_state = -1
) {
    did_switch = false;
    new_state = ring_state;
    transition_heat_pJ = 0.0;
    err_code = 0;

    if constexpr (HAS_SWITCH_RINGS == 0) {
        (void)direction_tape; (void)mark_idx; (void)d_switch_log;
        (void)shaft; (void)n_sites; (void)max_ring_sites; (void)kb_t_pJ;
        (void)ring_conf_state;
        return true;
    } else {
        if (!direction_tape || mark_idx < 0 || (ring_state != 0 && ring_state != 1)) {
            err_code = RING_ERR_DIRECTION_TAPE_INVALID;
            return false;
        }
        if (shaft < 0 || shaft >= N_SHAFTS) {
            err_code = RING_ERR_INVALID_MARK;
            return false;
        }
        if (!d_switch_log || max_ring_sites < 0 || n_sites < 0 || n_sites > max_ring_sites ||
            !(poisson_detail::is_finite_f64(kb_t_pJ) && kb_t_pJ > 0.0)) {
            err_code = RING_ERR_RATE_BOUND_VIOLATION;
            return false;
        }
        if constexpr (SWITCH_TABLE_MODE == RING_SWITCH_TABLE_CONFORMATIONAL) {
            if (ring_conf_state != 0 && ring_conf_state != 1) {
                err_code = RING_ERR_RATE_BOUND_VIOLATION;
                return false;
            }
        }

        const int32_t dir_tok = ldg_i32(&direction_tape[mark_idx]);
        if (dir_tok == 0) {
            return true;
        }
        if (dir_tok != 1 && dir_tok != -1) {
            err_code = RING_ERR_DIRECTION_TAPE_INVALID;
            return false;
        }
        if ((dir_tok == 1 && ring_state != 0) || (dir_tok == -1 && ring_state != 1)) {
            err_code = RING_ERR_DIRECTION_TAPE_INVALID;
            return false;
        }

        const int ns_dir = (dir_tok == 1) ? 1 : 0;
        double heat = 0.0;
        if constexpr (SWITCH_TABLE_MODE == RING_SWITCH_TABLE_CONFORMATIONAL) {
            const int log_cur_idx = switch_table_index(
                shaft, n_sites, ring_conf_state, ring_state, max_ring_sites
            );
            const int log_new_idx = switch_table_index(
                shaft, n_sites, ring_conf_state, ns_dir, max_ring_sites
            );
            const double log_cur = ldg_f64(&d_switch_log[log_cur_idx]);
            const double log_new = ldg_f64(&d_switch_log[log_new_idx]);
            if (!(poisson_detail::is_finite_f64(log_cur) &&
                  poisson_detail::is_finite_f64(log_new))) {
                err_code = RING_ERR_RATE_BOUND_VIOLATION;
                return false;
            }
            const double d_log = dsub_rn(log_new, log_cur);
            heat = dmul_rn(kb_t_pJ, d_log);
            if (!(poisson_detail::is_finite_f64(d_log) &&
                  poisson_detail::is_finite_f64(heat))) {
                err_code = RING_ERR_RATE_BOUND_VIOLATION;
                return false;
            }
        } else {
            (void)ring_conf_state;
            const int dir = (dir_tok == 1) ? 0 : 1;
            const int idx = switch_table_index(shaft, n_sites, ring_state, dir, max_ring_sites);
            const double log_q = ldg_f64(&d_switch_log[idx]);
            if (!poisson_detail::is_finite_f64(log_q)) {
                err_code = RING_ERR_RATE_BOUND_VIOLATION;
                return false;
            }
            heat = dmul_rn(-kb_t_pJ, log_q);
            if (!poisson_detail::is_finite_f64(heat)) {
                err_code = RING_ERR_RATE_BOUND_VIOLATION;
                return false;
            }
        }

        did_switch = true;
        new_state = ns_dir;
        transition_heat_pJ = heat;
        return true;
    }
}

// Applies an accepted reversible or imposed ring switch to `SwimmerBody`
// (`active[shaft]`, `cw`, `entries`/`returns`), books transition heat into an
// FMA-immune two-word Kahan accumulator via `plus()`, and optionally records
// the compact viz switch event `(time_s, shaft, token, cw)` without out-of-bounds
// writes (matching `swimmer_driver.cu::process_event_device`).
__device__ __forceinline__ void apply_ring_switch_to_body(
    SwimmerBody &body,
    int shaft,
    bool did_switch,
    int new_state,
    int mark_token,
    double mark_time_s,
    double transition_heat_pJ,
    double &heat_tot,
    double &heat_err,
    double* __restrict__ sw_events_b = nullptr,
    int* __restrict__ sw_count_b = nullptr,
    int max_sw = 0
) {
    if constexpr (HAS_SWITCH_RINGS == 0) {
        (void)body; (void)shaft; (void)did_switch; (void)new_state;
        (void)mark_token; (void)mark_time_s; (void)transition_heat_pJ;
        (void)heat_tot; (void)heat_err;
        (void)sw_events_b; (void)sw_count_b; (void)max_sw;
        return;
    } else {
        if (!did_switch || shaft < 0 || shaft >= N_SHAFTS) {
            return;
        }
        const bool was_cw = (body.active[shaft] != 0);
        if (new_state != 0) {
            if (!was_cw) {
                body.active[shaft] = (mark_token > 0) ? mark_token : 1;
                body.cw += 1;
                body.entries += 1;
            }
        } else {
            if (was_cw) {
                body.active[shaft] = 0;
                if (body.cw > 0) {
                    body.cw -= 1;
                }
                body.returns += 1;
            }
        }
        plus(heat_tot, heat_err, transition_heat_pJ);

        if (sw_events_b && sw_count_b) {
            const int idx = *sw_count_b;
            *sw_count_b = idx + 1;
            if (idx >= 0 && idx < max_sw) {
                double* sw = sw_events_b + static_cast<size_t>(idx) * 4u;
                sw[0] = mark_time_s;
                sw[1] = static_cast<double>(shaft);
                sw[2] = static_cast<double>(mark_token);
                sw[3] = static_cast<double>(body.cw);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 3 Hook D completeness: declarative ring occupancy, zero-ring guards,
// refresh-driven transitions (boltzmann_ring_flip / occupancy_step), and
// decoupled native-ring yoked mechanical replay.
// ---------------------------------------------------------------------------

// Sentinel type indicating no Kahan compensation array is bound for in-place
// species updates in `process_refresh_transition_device`.
struct NullKahanArr {};

namespace poisson_detail {

// Exact dimensionless free-energy change f(x0 + dx) - f(x0) for
// f(x) = x * (mu0 + ln(x) - 1), handling both strictly positive interiors
// and continuous zero-boundary transitions (x0 == 0 or x0 + dx == 0).
__device__ __forceinline__ bool secant_chem_potential_delta(
    double x0,
    double dx,
    double mu0,
    double &dG_dimless_out
) {
    const double x1 = dadd_rn(x0, dx);
    if (!(is_finite_f64(x0) && is_finite_f64(dx) && is_finite_f64(mu0) &&
          is_finite_f64(x1) && x0 >= 0.0 && x1 >= 0.0)) {
        dG_dimless_out = 0.0;
        return false;
    }
    if (dx == 0.0) {
        dG_dimless_out = 0.0;
        return true;
    }
    double dg = 0.0;
    if (x0 > 0.0 && x1 > 0.0) {
        const double ml = secant_mean_log_f64(x0, dx);
        dg = dmul_rn(dx, dadd_rn(mu0, ml));
    } else if (x0 == 0.0 && x1 > 0.0) {
        dg = dmul_rn(x1, dsub_rn(dadd_rn(mu0, log_f64(x1)), 1.0));
    } else if (x0 > 0.0 && x1 == 0.0) {
        dg = -dmul_rn(x0, dsub_rn(dadd_rn(mu0, log_f64(x0)), 1.0));
    } else {
        dG_dimless_out = 0.0;
        return false;
    }
    if (!is_finite_f64(dg)) {
        dG_dimless_out = 0.0;
        return false;
    }
    dG_dimless_out = dg;
    return true;
}

template <typename XcArr>
__device__ __forceinline__ void trial_kahan_update(
    double x_old,
    XcArr xc,
    int idx,
    double dx,
    double &x_new,
    double &xc_new
) {
    if constexpr (std::is_same_v<std::decay_t<XcArr>, NullKahanArr>) {
        (void)xc; (void)idx;
        x_new = dadd_rn(x_old, dx);
        xc_new = 0.0;
    } else if constexpr (std::is_pointer_v<std::decay_t<XcArr>>) {
        if (xc) {
            x_new = x_old;
            xc_new = xc[idx];
            plus(x_new, xc_new, dx);
        } else {
            x_new = dadd_rn(x_old, dx);
            xc_new = 0.0;
        }
    } else {
        x_new = x_old;
        xc_new = xc[idx];
        plus(x_new, xc_new, dx);
    }
}

template <typename XcArr>
__device__ __forceinline__ void commit_kahan_err(XcArr xc, int idx, double xc_new) {
    if constexpr (std::is_same_v<std::decay_t<XcArr>, NullKahanArr>) {
        (void)xc; (void)idx; (void)xc_new;
    } else if constexpr (std::is_pointer_v<std::decay_t<XcArr>>) {
        if (xc) {
            xc[idx] = xc_new;
        }
    } else {
        xc[idx] = xc_new;
    }
}

} // namespace poisson_detail

// Returns true iff `species_idx` lies in the contiguous 3-species-per-shaft ring block
// `[ring_first, ring_first + 3 * n_shafts)`.
__device__ __forceinline__ bool is_ring_species_index(
    int species_idx,
    int ring_first = RING_FIRST,
    int n_shafts = N_SHAFTS
) {
    return (ring_first >= 0) && (n_shafts > 0) &&
           (species_idx >= ring_first) && (species_idx < ring_first + 3 * n_shafts);
}

// Concentration domain guard: when `ALLOW_ZERO_RING != 0 && HAS_SWITCH_RINGS != 0`,
// permits `val >= 0.0` (finite) on discrete ring species slots while retaining
// strict `val > 0.0` everywhere else (exact D560 default when `ALLOW_ZERO_RING == 0`).
template <int ALLOW_ZERO_RING = 0>
__device__ __forceinline__ bool is_valid_ring_species_conc(
    int species_idx,
    double val,
    int ring_first = RING_FIRST,
    int n_shafts = N_SHAFTS
) {
    if (!poisson_detail::is_finite_f64(val)) {
        return false;
    }
    if constexpr (HAS_SWITCH_RINGS != 0 && ALLOW_ZERO_RING != 0) {
        if (is_ring_species_index(species_idx, ring_first, n_shafts)) {
            return val >= 0.0;
        }
    } else {
        (void)species_idx; (void)ring_first; (void)n_shafts;
    }
    return val > 0.0;
}

// Declarative discrete ring-occupancy readout gated by `if constexpr (OCC_MODE)`:
//   - `OCC_MODE == RING_OCC_BOUND_SPECIES (0)` (D560 default):
//       rounds `x[ring_first + 3*shaft + 2] * inv_unit_to_uM` and clamps to `[0, max_ring_sites]`.
//   - `OCC_MODE == RING_OCC_COMPLEMENT_EMPTY (1)`:
//       rounds `empty = llround(x[ring_first + 3*shaft + 0] * inv_unit_to_uM)`; fails closed
//       (`return -1`) if non-finite or `empty < 0 || empty > max_ring_sites`; returns
//       `max_ring_sites - empty`.
template <int OCC_MODE = RING_OCC_BOUND_SPECIES, typename XArr>
__device__ __forceinline__ int ring_occupancy_from_state(
    XArr x,
    int shaft,
    int max_ring_sites = MAX_RING_SITES,
    int ring_first = RING_FIRST,
    double inv_unit_to_uM = INV_UNIT_TO_UM
) {
    if constexpr (HAS_SWITCH_RINGS == 0) {
        (void)x; (void)shaft; (void)max_ring_sites;
        (void)ring_first; (void)inv_unit_to_uM;
        return 0;
    } else {
        if (ring_first < 0 || shaft < 0 || shaft >= N_SHAFTS || max_ring_sites < 0 ||
            !(poisson_detail::is_finite_f64(inv_unit_to_uM) && inv_unit_to_uM > 0.0)) {
            return -1;
        }
        const int base = ring_first + 3 * shaft;
        if constexpr (OCC_MODE == RING_OCC_BOUND_SPECIES) {
            const double occ = x[base + 2];
            if (!poisson_detail::is_finite_f64(occ)) {
                return -1;
            }
            const double scaled = dmul_rn(occ, inv_unit_to_uM);
            if (!poisson_detail::is_finite_f64(scaled)) {
                return -1;
            }
            if (scaled <= 0.0) {
                return 0;
            }
            if (scaled >= static_cast<double>(max_ring_sites)) {
                return max_ring_sites;
            }
            const long long raw = poisson_detail::llround_f64(scaled);
            if (raw <= 0ll) return 0;
            if (raw >= static_cast<long long>(max_ring_sites)) return max_ring_sites;
            return static_cast<int>(raw);
        } else if constexpr (OCC_MODE == RING_OCC_COMPLEMENT_EMPTY) {
            const double empty_conc = x[base + 0];
            if (!poisson_detail::is_finite_f64(empty_conc)) {
                return -1;
            }
            const double scaled = dmul_rn(empty_conc, inv_unit_to_uM);
            if (!poisson_detail::is_finite_f64(scaled) ||
                scaled < -1.0 ||
                scaled > static_cast<double>(max_ring_sites) + 1.0) {
                return -1;
            }
            const long long empty = poisson_detail::llround_f64(scaled);
            if (empty < 0ll || empty > static_cast<long long>(max_ring_sites)) {
                return -1;
            }
            return max_ring_sites - static_cast<int>(empty);
        } else {
            return -1;
        }
    }
}

// Fail-closed discrete bound-site count readout:
//   `k = llround(x[ring_first + 3*shaft + 2] * inv_unit_to_uM)` in `[0, max_ring_sites]`,
//   returning `-1` on non-finite concentration or out-of-range integer count.
template <typename XArr>
__device__ __forceinline__ int ring_bound_sites_from_state(
    XArr x,
    int shaft,
    int max_ring_sites = MAX_RING_SITES,
    int ring_first = RING_FIRST,
    double inv_unit_to_uM = INV_UNIT_TO_UM
) {
    if constexpr (HAS_SWITCH_RINGS == 0) {
        (void)x; (void)shaft; (void)max_ring_sites;
        (void)ring_first; (void)inv_unit_to_uM;
        return 0;
    } else {
        if (ring_first < 0 || shaft < 0 || shaft >= N_SHAFTS || max_ring_sites < 0 ||
            !(poisson_detail::is_finite_f64(inv_unit_to_uM) && inv_unit_to_uM > 0.0)) {
            return -1;
        }
        const int base = ring_first + 3 * shaft;
        const double bound_conc = x[base + 2];
        if (!poisson_detail::is_finite_f64(bound_conc)) {
            return -1;
        }
        const double scaled = dmul_rn(bound_conc, inv_unit_to_uM);
        if (!poisson_detail::is_finite_f64(scaled) ||
            scaled < -1.0 ||
            scaled > static_cast<double>(max_ring_sites) + 1.0) {
            return -1;
        }
        const long long k_val = poisson_detail::llround_f64(scaled);
        if (k_val < 0ll || k_val > static_cast<long long>(max_ring_sites)) {
            return -1;
        }
        return static_cast<int>(k_val);
    }
}

// Unified refresh-driven transition processor gated by `if constexpr`:
//   - `RING_REFRESH_TRANSITION_MODE == 0` (`audit_only`, D560 default):
//       evaluates `thinning_offer(...)` identically to D560 with zero state mutation.
//   - `RING_REFRESH_TRANSITION_MODE == 1` (`boltzmann_ring_flip`):
//       evaluates conformational log-potentials
//         ell(s') = W[j, n, s', 0] + W[j, n, s', 1] * k
//                 + (COUPLE_DIR_LOG ? L[j, n, s', d_bit] : 0),
//       draws Gibbs outcome `s_new = (draw_u01 < logistic(ell(1) - ell(0)))`,
//       and on flip books exact detailed-balance heat
//         `Q_flip = kb_t_pJ * (ell(s_new) - ell(s_cur))` and `delta_G = -Q_flip`.
//   - `RING_REFRESH_TRANSITION_MODE == 2` (`occupancy_step`):
//       evaluates `thinning_offer(...)`; on acceptance shifts `±unit_to_uM` between
//       empty (`ring_first + 3*j + 0`) and occupied-unbound (`ring_first + 3*j + 1`)
//       species with fail-closed integer/zero-floor guards and exact secant
//       chemical-potential heat booking (`Q_step + delta_G == 0`).
template <
    int RING_REFRESH_TRANSITION_MODE = RING_REFRESH_AUDIT_ONLY,
    int COUPLE_DIR_LOG = 1,
    int ALLOW_ZERO_RING = 0,
    typename XArr,
    typename XcArr = NullKahanArr
>
__device__ __forceinline__ bool process_refresh_transition_device(
    ThinningTracker &trk,
    double t_pop,
    int stream_id,
    int streams_per_shaft,
    int shaft,
    int n_sites,
    int k_bound,
    int max_ring_sites,
    int ring_state,
    int native_dir_bit,
    double draw_u01,
    double upper_bound,
    double local_limit,
    double reverse_limit,
    const double* __restrict__ d_ring_weight,
    const double* __restrict__ d_switch_log,
    const int8_t* __restrict__ step_deltas,
    XArr x,
    XcArr xc,
    int ring_first,
    double unit_to_uM_val,
    double inv_unit_to_uM_val,
    double mu_empty,
    double mu_occ,
    bool &accepted,
    bool &did_transition,
    int &new_ring_state,
    int &applied_delta_n,
    double &transition_heat_pJ,
    double &delta_G_pJ,
    int &err_code,
    ThinningLogView *flog = nullptr,
    double kb_t_pJ = kb_pJ,
    double gibbs_scale_val = gibbs_scale,
    bool zero_cw_empty_lock = false,
    bool couple_dir_log = (COUPLE_DIR_LOG != 0)
) {
    accepted = false;
    did_transition = false;
    new_ring_state = ring_state;
    applied_delta_n = 0;
    transition_heat_pJ = 0.0;
    delta_G_pJ = 0.0;
    err_code = 0;

    if constexpr (HAS_SWITCH_RINGS == 0) {
        (void)trk; (void)t_pop; (void)stream_id; (void)streams_per_shaft;
        (void)shaft; (void)n_sites; (void)k_bound; (void)max_ring_sites;
        (void)native_dir_bit; (void)draw_u01; (void)upper_bound;
        (void)local_limit; (void)reverse_limit;
        (void)d_ring_weight; (void)d_switch_log; (void)step_deltas;
        (void)x; (void)xc; (void)ring_first; (void)unit_to_uM_val; (void)inv_unit_to_uM_val;
        (void)mu_empty; (void)mu_occ; (void)flog; (void)kb_t_pJ; (void)gibbs_scale_val;
        (void)zero_cw_empty_lock; (void)couple_dir_log;
        return true;
    } else if constexpr (RING_REFRESH_TRANSITION_MODE == RING_REFRESH_AUDIT_ONLY) {
        (void)streams_per_shaft; (void)k_bound; (void)native_dir_bit;
        (void)d_switch_log; (void)step_deltas; (void)x; (void)xc;
        (void)ring_first; (void)unit_to_uM_val; (void)inv_unit_to_uM_val;
        (void)mu_empty; (void)mu_occ; (void)kb_t_pJ; (void)gibbs_scale_val;
        (void)zero_cw_empty_lock; (void)couple_dir_log;

        double w_fwd = 0.0, w_rev = 0.0;
        if (!read_ring_table_entry(d_ring_weight, shaft, n_sites, ring_state, 0, max_ring_sites, w_fwd) ||
            !read_ring_table_entry(d_ring_weight, shaft, n_sites, ring_state, 1, max_ring_sites, w_rev)) {
            err_code = RING_ERR_SUPPORT_BOUND_VIOLATION;
            return false;
        }
        return thinning_offer(
            trk, t_pop, stream_id, w_fwd, upper_bound, w_rev, draw_u01,
            local_limit, reverse_limit, accepted, err_code, flog
        );
    } else if constexpr (RING_REFRESH_TRANSITION_MODE == RING_REFRESH_BOLTZMANN_RING_FLIP) {
        (void)streams_per_shaft; (void)upper_bound; (void)local_limit; (void)reverse_limit;
        (void)step_deltas; (void)x; (void)xc; (void)ring_first;
        (void)unit_to_uM_val; (void)inv_unit_to_uM_val;
        (void)mu_empty; (void)mu_occ; (void)gibbs_scale_val;

        // 1. Strict proposal timestamp monotonicity check
        if (!(poisson_detail::is_finite_f64(t_pop) &&
              poisson_detail::is_finite_f64(trk.last_thinned_time) &&
              t_pop >= trk.last_thinned_time)) {
            err_code = RING_ERR_THINNED_TIME_NONMONOTONIC;
            return false;
        }

        // 2. Domain & parameter guards
        if (shaft < 0 || shaft >= N_SHAFTS || max_ring_sites < 0 ||
            n_sites < 0 || n_sites > max_ring_sites ||
            k_bound < 0 || k_bound > max_ring_sites ||
            (ring_state != 0 && ring_state != 1) ||
            (native_dir_bit != 0 && native_dir_bit != 1) ||
            !(poisson_detail::is_finite_f64(draw_u01) && draw_u01 >= 0.0 && draw_u01 <= 1.0) ||
            !(poisson_detail::is_finite_f64(kb_t_pJ) && kb_t_pJ > 0.0)) {
            err_code = RING_ERR_SUPPORT_BOUND_VIOLATION;
            return false;
        }

        // Zero-rate lock when reversible && is_cw && n == 0 (matches cooperative ring jumps)
        if (zero_cw_empty_lock && native_dir_bit != 0 && n_sites == 0) {
            trk.last_thinned_time = t_pop;
            trk.thinned_count += 1u;
            return true;
        }

        // 3. Load conformational log-potential tables via __ldg
        double w00 = 0.0, w01 = 0.0, w10 = 0.0, w11 = 0.0;
        if (!read_ring_table_entry(d_ring_weight, shaft, n_sites, 0, 0, max_ring_sites, w00) ||
            !read_ring_table_entry(d_ring_weight, shaft, n_sites, 0, 1, max_ring_sites, w01) ||
            !read_ring_table_entry(d_ring_weight, shaft, n_sites, 1, 0, max_ring_sites, w10) ||
            !read_ring_table_entry(d_ring_weight, shaft, n_sites, 1, 1, max_ring_sites, w11)) {
            err_code = RING_ERR_SUPPORT_BOUND_VIOLATION;
            return false;
        }

        const double kf = static_cast<double>(k_bound);
        const double dw0 = dsub_rn(w10, w00);
        const double dw1 = dsub_rn(w11, w01);
        double delta_ell = dadd_rn(dw0, dmul_rn(dw1, kf));

        if constexpr (COUPLE_DIR_LOG != 0) {
            if (couple_dir_log) {
                double l0 = 0.0, l1 = 0.0;
                if (!read_ring_table_entry(d_switch_log, shaft, n_sites, 0, native_dir_bit, max_ring_sites, l0) ||
                    !read_ring_table_entry(d_switch_log, shaft, n_sites, 1, native_dir_bit, max_ring_sites, l1)) {
                    err_code = RING_ERR_SUPPORT_BOUND_VIOLATION;
                    return false;
                }
                const double d_log = dsub_rn(l1, l0);
                delta_ell = dadd_rn(delta_ell, d_log);
            }
        } else {
            (void)d_switch_log;
            (void)couple_dir_log;
        }

        if (!poisson_detail::is_finite_f64(delta_ell)) {
            err_code = RING_ERR_SUPPORT_BOUND_VIOLATION;
            return false;
        }

        const double p1 = poisson_detail::logistic_f64(delta_ell);
        const int s_new = (draw_u01 < p1) ? 1 : 0;

        // 4. Advance monotonicity tracker & telemetry unconditionally on valid offer
        trk.last_thinned_time = t_pop;
        trk.thinned_count += 1u;

        if (s_new != ring_state) {
            const double d_ell = (s_new == 1) ? delta_ell : (-delta_ell);
            const double q_flip = dmul_rn(kb_t_pJ, d_ell);
            if (!poisson_detail::is_finite_f64(q_flip)) {
                err_code = RING_ERR_SUPPORT_BOUND_VIOLATION;
                return false;
            }
            accepted = true;
            did_transition = true;
            new_ring_state = s_new;
            transition_heat_pJ = q_flip;
            delta_G_pJ = -q_flip;
            record_thinning_log(flog, t_pop, stream_id, 1.0);
        }
        return true;
    } else if constexpr (RING_REFRESH_TRANSITION_MODE == RING_REFRESH_OCCUPANCY_STEP) {
        (void)k_bound; (void)native_dir_bit; (void)d_switch_log; (void)kb_t_pJ;
        (void)zero_cw_empty_lock; (void)couple_dir_log;

        // 1. Evaluate Lewis-Shedler thinning offer identically to audit_only
        double w_fwd = 0.0, w_rev = 0.0;
        if (!read_ring_table_entry(d_ring_weight, shaft, n_sites, ring_state, 0, max_ring_sites, w_fwd) ||
            !read_ring_table_entry(d_ring_weight, shaft, n_sites, ring_state, 1, max_ring_sites, w_rev)) {
            err_code = RING_ERR_SUPPORT_BOUND_VIOLATION;
            return false;
        }
        if (!thinning_offer(
                trk, t_pop, stream_id, w_fwd, upper_bound, w_rev, draw_u01,
                local_limit, reverse_limit, accepted, err_code, flog)) {
            return false;
        }
        if (!accepted) {
            return true;
        }

        // 2. Decode per-stream occupancy step delta_n in {-1, 0, +1}
        if (streams_per_shaft <= 0 || stream_id < 0 || !step_deltas) {
            err_code = RING_ERR_SUPPORT_BOUND_VIOLATION;
            return false;
        }
        const int delta_n = static_cast<int>(step_deltas[stream_id % streams_per_shaft]);
        if (delta_n != -1 && delta_n != 0 && delta_n != 1) {
            err_code = RING_ERR_SUPPORT_BOUND_VIOLATION;
            return false;
        }
        if (delta_n == 0) {
            return true;
        }

        // 3. Validate bounds & concentration zero-floor BEFORE mutating state
        if (ring_first < 0 || shaft < 0 || shaft >= N_SHAFTS || max_ring_sites < 0 ||
            n_sites < 0 || n_sites > max_ring_sites ||
            !(poisson_detail::is_finite_f64(unit_to_uM_val) && unit_to_uM_val > 0.0) ||
            !(poisson_detail::is_finite_f64(inv_unit_to_uM_val) && inv_unit_to_uM_val > 0.0) ||
            !(poisson_detail::is_finite_f64(gibbs_scale_val) && gibbs_scale_val > 0.0) ||
            !poisson_detail::is_finite_f64(mu_empty) ||
            !poisson_detail::is_finite_f64(mu_occ)) {
            err_code = RING_ERR_SUPPORT_BOUND_VIOLATION;
            return false;
        }

        const int idx_empty = ring_first + 3 * shaft + 0;
        const int idx_occ   = ring_first + 3 * shaft + 1;
        const double x_empty = x[idx_empty];
        const double x_occ   = x[idx_occ];
        if (!(poisson_detail::is_finite_f64(x_empty) && poisson_detail::is_finite_f64(x_occ))) {
            err_code = RING_ERR_SUPPORT_BOUND_VIOLATION;
            return false;
        }

        const double sc_empty = dmul_rn(x_empty, inv_unit_to_uM_val);
        const double sc_occ   = dmul_rn(x_occ, inv_unit_to_uM_val);
        const double hi_guard = static_cast<double>(max_ring_sites) + 1.0;
        if (!(poisson_detail::is_finite_f64(sc_empty) && poisson_detail::is_finite_f64(sc_occ)) ||
            sc_empty < -1.0 || sc_empty > hi_guard ||
            sc_occ < -1.0 || sc_occ > hi_guard) {
            err_code = RING_ERR_SUPPORT_BOUND_VIOLATION;
            return false;
        }

        const long long n_empty = poisson_detail::llround_f64(sc_empty);
        const long long n_occ   = poisson_detail::llround_f64(sc_occ);
        const long long n_empty_new = n_empty - static_cast<long long>(delta_n);
        const long long n_occ_new   = n_occ   + static_cast<long long>(delta_n);
        const int n_sites_new = n_sites + delta_n;
        const long long ms_ll = static_cast<long long>(max_ring_sites);
        if (n_empty < 0ll || n_empty > ms_ll ||
            n_occ < 0ll || n_occ > ms_ll ||
            n_empty_new < 0ll || n_empty_new > ms_ll ||
            n_occ_new < 0ll || n_occ_new > ms_ll ||
            n_sites_new < 0 || n_sites_new > max_ring_sites) {
            err_code = RING_ERR_SUPPORT_BOUND_VIOLATION;
            return false;
        }

        const double dx_empty = (delta_n > 0) ? (-unit_to_uM_val) : unit_to_uM_val;
        const double dx_occ   = (delta_n > 0) ? unit_to_uM_val : (-unit_to_uM_val);

        double x_empty_new = 0.0, xc_empty_new = 0.0;
        double x_occ_new   = 0.0, xc_occ_new   = 0.0;
        poisson_detail::trial_kahan_update(x_empty, xc, idx_empty, dx_empty, x_empty_new, xc_empty_new);
        poisson_detail::trial_kahan_update(x_occ,   xc, idx_occ,   dx_occ,   x_occ_new,   xc_occ_new);

        const bool floor_ok = (ALLOW_ZERO_RING != 0)
            ? (x_empty_new >= 0.0 && x_occ_new >= 0.0)
            : (x_empty_new > 0.0 && x_occ_new > 0.0);
        if (!(poisson_detail::is_finite_f64(x_empty_new) &&
              poisson_detail::is_finite_f64(x_occ_new) &&
              floor_ok)) {
            err_code = RING_ERR_SUPPORT_BOUND_VIOLATION;
            return false;
        }

        // 4. Exact secant chemical-potential heat closure
        double dg_empty = 0.0, dg_occ = 0.0;
        if (!poisson_detail::secant_chem_potential_delta(x_empty, dx_empty, mu_empty, dg_empty) ||
            !poisson_detail::secant_chem_potential_delta(x_occ, dx_occ, mu_occ, dg_occ)) {
            err_code = RING_ERR_SUPPORT_BOUND_VIOLATION;
            return false;
        }
        const double chem_scale = dmul_rn(0.001, gibbs_scale_val);
        const double q_step = dmul_rn(-chem_scale, dadd_rn(dg_empty, dg_occ));
        if (!poisson_detail::is_finite_f64(q_step)) {
            err_code = RING_ERR_SUPPORT_BOUND_VIOLATION;
            return false;
        }

        // 5. Commit mass-conserving concentration mutation & thermodynamic ledger outputs
        x[idx_empty] = x_empty_new;
        x[idx_occ]   = x_occ_new;
        poisson_detail::commit_kahan_err(xc, idx_empty, xc_empty_new);
        poisson_detail::commit_kahan_err(xc, idx_occ,   xc_occ_new);

        did_transition = true;
        applied_delta_n = delta_n;
        transition_heat_pJ = q_step;
        delta_G_pJ = -q_step;
        return true;
    } else {
        (void)trk; (void)t_pop; (void)stream_id; (void)streams_per_shaft;
        (void)shaft; (void)n_sites; (void)k_bound; (void)max_ring_sites;
        (void)native_dir_bit; (void)draw_u01; (void)upper_bound;
        (void)local_limit; (void)reverse_limit;
        (void)d_ring_weight; (void)d_switch_log; (void)step_deltas;
        (void)x; (void)xc; (void)ring_first; (void)unit_to_uM_val; (void)inv_unit_to_uM_val;
        (void)mu_empty; (void)mu_occ; (void)flog; (void)kb_t_pJ; (void)gibbs_scale_val;
        err_code = RING_ERR_SUPPORT_BOUND_VIOLATION;
        return false;
    }
}

// Evaluates a yoked-control decoupled direction-tape mark:
//   1. Native internal chemical switch ring advances independently via
//      `eval_reversible_mark_switch(...)` against `native_state`, returning exact
//      chemical switch heat `native_heat_pJ`.
//   2. Imposed mechanical shaft replay validates `direction_tape[mark_idx] in {-1, 0, +1}`
//      strictly against mechanical shaft state `mech_state` (failing closed with
//      `RING_ERR_DIRECTION_TAPE_INVALID = 29` on illegal `+1` when active or `-1` when
//      inactive) and injects ZERO chemical switch heat (zero double-counting).
template <int SWITCH_TABLE_MODE = ring_cfg::SWITCH_TABLE_MODE>
__device__ __forceinline__ bool eval_decoupled_direction_tape_device(
    const int32_t* __restrict__ direction_tape,
    int mark_idx,
    const double* __restrict__ d_switch_rate,
    const double* __restrict__ d_switch_log,
    int shaft,
    int n_sites,
    int max_ring_sites,
    int native_state,
    int mech_state,
    int mark_token,
    double mark_draw,
    double entry_bound_rate_s,
    double exit_bound_rate_s,
    bool &native_did_switch,
    int &new_native_state,
    int32_t &native_recorded_dir_token,
    double &native_heat_pJ,
    bool &mech_did_switch,
    int &new_mech_state,
    int &err_code,
    double kb_t_pJ = kb_pJ,
    int ring_conf_state = -1
) {
    native_did_switch = false;
    new_native_state = native_state;
    native_recorded_dir_token = 0;
    native_heat_pJ = 0.0;
    mech_did_switch = false;
    new_mech_state = mech_state;
    err_code = 0;

    if constexpr (HAS_SWITCH_RINGS == 0) {
        (void)direction_tape; (void)mark_idx; (void)d_switch_rate; (void)d_switch_log;
        (void)shaft; (void)n_sites; (void)max_ring_sites; (void)mark_token;
        (void)mark_draw; (void)entry_bound_rate_s; (void)exit_bound_rate_s;
        (void)kb_t_pJ; (void)ring_conf_state;
        return true;
    } else {
        if (shaft < 0 || shaft >= N_SHAFTS || mark_token == 0) {
            err_code = RING_ERR_INVALID_MARK;
            return false;
        }
        if (!direction_tape || mark_idx < 0 || (mech_state != 0 && mech_state != 1)) {
            err_code = RING_ERR_DIRECTION_TAPE_INVALID;
            return false;
        }

        const int32_t dir_tok = ldg_i32(&direction_tape[mark_idx]);
        if (dir_tok != -1 && dir_tok != 0 && dir_tok != 1) {
            err_code = RING_ERR_DIRECTION_TAPE_INVALID;
            return false;
        }
        if ((dir_tok == 1 && mech_state != 0) || (dir_tok == -1 && mech_state != 1)) {
            err_code = RING_ERR_DIRECTION_TAPE_INVALID;
            return false;
        }

        // Advance native internal chemical switch ring independently
        bool nat_sw = false;
        int nat_new = native_state;
        int32_t nat_rec = 0;
        double nat_heat = 0.0;
        int nat_err = 0;
        if (!eval_reversible_mark_switch<SWITCH_TABLE_MODE>(
                d_switch_rate, d_switch_log,
                shaft, n_sites, max_ring_sites, native_state,
                mark_token, mark_draw, entry_bound_rate_s, exit_bound_rate_s,
                nat_sw, nat_new, nat_rec, nat_heat, nat_err, kb_t_pJ, ring_conf_state)) {
            err_code = nat_err;
            return false;
        }

        native_did_switch = nat_sw;
        new_native_state = nat_new;
        native_recorded_dir_token = nat_rec;
        native_heat_pJ = nat_heat;

        mech_did_switch = (dir_tok != 0);
        new_mech_state = (dir_tok == 1) ? 1 : ((dir_tok == -1) ? 0 : mech_state);
        return true;
    }
}

// Applies an accepted native internal chemical switch to decoupled native shaft tracking
// (`native_active[N_SHAFTS]`, `native_cw`, `native_active_mask`) and books exact
// switch heat and conformational free-energy change via FMA-immune Kahan `plus()`.
__device__ __forceinline__ void apply_native_ring_switch(
    int* __restrict__ native_active,
    int &native_cw,
    uint8_t &native_active_mask,
    int shaft,
    bool native_did_switch,
    int new_native_state,
    int mark_token,
    double native_heat_pJ,
    double &heat_tot,
    double &heat_err,
    double &dG_tot,
    double &dG_err
) {
    if constexpr (HAS_SWITCH_RINGS == 0) {
        (void)native_active; (void)native_cw; (void)native_active_mask;
        (void)shaft; (void)native_did_switch; (void)new_native_state;
        (void)mark_token; (void)native_heat_pJ;
        (void)heat_tot; (void)heat_err; (void)dG_tot; (void)dG_err;
        return;
    } else {
        if (!native_did_switch || !native_active || shaft < 0 || shaft >= N_SHAFTS) {
            return;
        }
        const bool was_cw = (native_active[shaft] != 0);
        if (new_native_state != 0) {
            if (!was_cw) {
                native_active[shaft] = (mark_token > 0) ? mark_token : 1;
                native_cw += 1;
                if (shaft < 8) {
                    native_active_mask = static_cast<uint8_t>(
                        native_active_mask | static_cast<uint8_t>(1u << shaft)
                    );
                }
            }
        } else {
            if (was_cw) {
                native_active[shaft] = 0;
                if (native_cw > 0) {
                    native_cw -= 1;
                }
                if (shaft < 8) {
                    native_active_mask = static_cast<uint8_t>(
                        native_active_mask & static_cast<uint8_t>(~(1u << shaft))
                    );
                }
            }
        }
        plus(heat_tot, heat_err, native_heat_pJ);
        plus(dG_tot, dG_err, -native_heat_pJ);
    }
}

} // namespace cells_cuda_fused
