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

} // namespace poisson_detail

__device__ __forceinline__ double dadd_rn(double a, double b) {
#ifdef __CUDA_ARCH__
    return __dadd_rn(a, b);
#else
    return a + b;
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
    double kb_t_pJ = kb_pJ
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
        (void)kb_t_pJ;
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

// Replays a pre-recorded signed per-mark direction tape `direction_tape[mark_idx]`
// strictly in `{-1, 0, +1}`:
//   - `+1`: requires `ring_state == 0`, switches `0 -> 1` (dir = 0)
//   - `-1`: requires `ring_state == 1`, switches `1 -> 0` (dir = 1)
//   - ` 0`: preserves `ring_state`, books `0.0` heat
// Fails closed with `RING_ERR_DIRECTION_TAPE_INVALID (29)` on null tape,
// negative `mark_idx`, token outside `{-1, 0, +1}`, invalid `ring_state`, or
// incompatible transition (`+1` from state `1`, or `-1` from state `0`).
// Books exact thermodynamic transition heat `-kb_t_pJ * ldg_f64(&d_switch_log[idx])`
// whenever `did_switch` is true (zero missing heat accounting on imposed replay).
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
    double kb_t_pJ = kb_pJ
) {
    did_switch = false;
    new_state = ring_state;
    transition_heat_pJ = 0.0;
    err_code = 0;

    if constexpr (HAS_SWITCH_RINGS == 0) {
        (void)direction_tape; (void)mark_idx; (void)d_switch_log;
        (void)shaft; (void)n_sites; (void)max_ring_sites; (void)kb_t_pJ;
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

        const int dir = (dir_tok == 1) ? 0 : 1;
        const int idx = switch_table_index(shaft, n_sites, ring_state, dir, max_ring_sites);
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
        new_state = (dir_tok == 1) ? 1 : 0;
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
        if (new_state != 0) {
            body.active[shaft] = (mark_token > 0) ? mark_token : 1;
            body.cw += 1;
            body.entries += 1;
        } else {
            body.active[shaft] = 0;
            if (body.cw > 0) {
                body.cw -= 1;
            }
            body.returns += 1;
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

} // namespace cells_cuda_fused
