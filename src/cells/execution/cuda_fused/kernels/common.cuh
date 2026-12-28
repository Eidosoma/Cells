// Common IEEE-754 FP64 primitives, FMA-immune two-word Kahan EFT,
// counter-based Philox-4x32-10 PRNG, buffered proton capacitor & active cycles,
// warm-start multi-shaft rotary motor solver, 3D kinematics, runtime environmental
// field sampling, and 16-knot piecewise degree-5 barycentric Chebyshev lookup.
#pragma once

#include "fused_graph.cuh"
#include <cmath>
#include <cstdint>
#include <limits>

namespace cells_cuda_fused {

enum ViewIdx {
    view_time_s = 0,
    view_x, view_y, view_z,
    view_hx, view_hy, view_hz,
    view_tx, view_ty, view_tz,
    view_remaining, view_angular, view_free_s,
    view_cw, view_entries, view_returns, view_turns,
    view_distance_um, view_held_uM, view_exposure_uM_s, view_speed_um_s,
    view_energy_ratio, view_pH, view_pmf_mV, view_voltage_mV, view_redox_fraction,
    view_activity, view_surrogate_log, view_fixed_transport_mM, view_leak_mM, view_shaft_mM,
    view_body_heat_pJ, view_bath_pJ, view_fluid_heat_pJ, view_shaft_work_pJ,
    view_reaction_heat_pJ, view_additional_bath_pJ, view_fuel_G_pJ,
    view_minimum_step_heat_pJ, view_minimum_biochemical_uM, view_minimum_pool_mM,
    view_minimum_energy_ratio, view_substeps, view_arc_ends, view_last_dt_s,
    view_minimum_acceptor_mM, view_signal_charge_mM,
    view_reference_log_substrate, view_molecular_log_substrate,
    view_reference_substrate_mM, view_molecular_substrate_mM,
    view_motor_base,
    view_occupancy_base = view_motor_base + N_SHAFTS,
    view_sites_base = view_occupancy_base + N_SHAFTS,
    view_COUNT = view_sites_base + N_SHAFTS
};

enum EventIdx {
    event_time_s = 0, event_shaft, event_token, event_draw, event_threshold,
    event_duration, event_angle, event_azimuth, event_applied,
    event_free, event_ready, event_switch, event_start,
    event_cw_before, event_arc_before, event_x, event_hx,
    event_field, event_energy_ratio, event_pmf_mV,
    event_token_base,
    event_rate_base = event_token_base + N_SHAFTS,
    event_COUNT = event_rate_base + N_SHAFTS
};

constexpr int EVENT_COLUMNS = 7;
constexpr double KICK_S = 0.0125;
constexpr double INF_D = 1e308;
constexpr double TWO_PI_D = 6.283185307179586476925286766559;
constexpr double PI_D = 3.1415926535897932384626433832795;

// Unified device error codes (1..23 baseline unchanged; 24..29 Hooks A-D).
constexpr int ERR_LUT_OUT_OF_DOMAIN         = 24;
constexpr int ERR_PIVOT_SOLVE_FAILED        = 25;
constexpr int ERR_JUMP_STEP_FAILED          = 26;
constexpr int ERR_THINNED_TIME_NONMONOTONIC = 27;
constexpr int ERR_SUPPORT_BOUND_VIOLATION   = 28;
constexpr int ERR_DIRECTION_TAPE_INVALID    = 29;

} // namespace cells_cuda_fused

// Backward-compatible fallback defaults for Stage 3 Hook D compile-time constants
// when compiling standalone tests against headers lacking these constexprs.
namespace cells_cuda_fused_ring_defaults {
enum : int {
    RING_OCCUPANCY_MODE = 0,
    REFRESH_TRANSITION_MODE = 0,
    REFRESH_COUPLE_DIR_LOG = 1,
    ALLOW_ZERO_RING_SPECIES = 0,
    DISABLE_CONT_RING_EXCHANGE = 0,
    RING_SWITCH_TABLE_MODE = 0
};
[[maybe_unused]] inline constexpr int8_t c_refresh_step_delta[1] = {0};
} // namespace cells_cuda_fused_ring_defaults

namespace cells_cuda_fused {

namespace ring_cfg {
using namespace ::cells_cuda_fused_ring_defaults;
constexpr int OCC_MODE = RING_OCCUPANCY_MODE;
constexpr int REFRESH_MODE = REFRESH_TRANSITION_MODE;
constexpr int COUPLE_DIR_LOG = REFRESH_COUPLE_DIR_LOG;
constexpr int ALLOW_ZERO_RING = ALLOW_ZERO_RING_SPECIES;
constexpr int DISABLE_CONT_EXCHANGE = DISABLE_CONT_RING_EXCHANGE;
constexpr int SWITCH_TABLE_MODE = RING_SWITCH_TABLE_MODE;
__device__ __forceinline__ const int8_t* refresh_step_deltas() {
    return c_refresh_step_delta;
}
} // namespace ring_cfg

__device__ __forceinline__ bool is_ring_slot(int i) {
    return (RING_FIRST >= 0) && (i >= RING_FIRST) && (i < RING_FIRST + 3 * N_SHAFTS);
}

__device__ __forceinline__ bool is_valid_species_conc(int i, double v) {
    if (!isfinite(v)) return false;
    if constexpr (HAS_SWITCH_RINGS != 0 && ring_cfg::ALLOW_ZERO_RING != 0) {
        if (is_ring_slot(i)) return v >= 0.0;
    } else {
        (void)i;
    }
    return v > 0.0;
}

// FMA-immune Kahan compensated addition (safe under both --fmad=false and --fmad=true).
__device__ __forceinline__ void plus(double &total, double &err, double value) {
    kahan_plus(total, err, value);
}

__device__ __forceinline__ double logistic(double z) {
    if (z >= 0.0) {
        return 1.0 / (1.0 + exp(-z));
    }
    const double ez = exp(z);
    return ez / (1.0 + ez);
}

// Convergent degree-6 log1p(u) for |u| < 1e-3 (truncation error < 1.5e-22 << 2^-53).
__device__ __forceinline__ double fast_log1p_small(double u) {
    return u * (1.0 + u * (-0.5 + u * ((1.0 / 3.0) + u * (-0.25 + u * (0.2 - u * (1.0 / 6.0))))));
}

__device__ __forceinline__ double warp_sum(double val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return __shfl_sync(0xffffffffu, val, 0);
}

__device__ __forceinline__ double warp_min(double val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmin(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    return __shfl_sync(0xffffffffu, val, 0);
}

__device__ __forceinline__ double compiled_chemical_charge_warp(int lane, const double* __restrict__ x) {
    if constexpr (N_CHARGED == 0) {
        (void)lane; (void)x;
        return 0.0;
    }
    double q = 0.0;
    for (int i = lane; i < N_CHARGED; i += 32) {
        const int idx = c_charge_idx[i];
        q += c_charge_z[i] * (x[idx] - c_signal0[idx]);
    }
    return warp_sum(q) * 0.001;
}

__device__ __forceinline__ double mean_log_from_cached_inv(double log_amount, double inv_amount, double delta) {
    const double d = delta * inv_amount;
    if (fabs(d) < 1.0e-3) {
        return log_amount + d * (0.5 + d * ((-1.0 / 6.0) + d * ((1.0 / 12.0) + d * (-0.05 + d * (1.0 / 30.0)))));
    }
    return log_amount + ((1.0 + d) * log1p(d) - d) / d;
}

__device__ __forceinline__ double mean_log_from_cached(double log_amount, double amount, double delta) {
    return mean_log_from_cached_inv(log_amount, 1.0 / amount, delta);
}

__device__ __forceinline__ double mean_log(double amount, double delta) {
    return mean_log_from_cached(log(amount), amount, delta);
}

// Exact secant mean-log supporting the 0 * log(0) = 0 endpoint limit for
// allow_zero_ring_species=True slots. Fails closed (returns false) on
// negative or non-finite endpoints without ever invoking log(0) or log1p(-1).
__device__ __forceinline__ bool mean_log_allow_zero_exact(
    double x_old, double dx, double &ml_out
) {
    if (!(isfinite(x_old) && isfinite(dx) && x_old >= 0.0)) {
        ml_out = 0.0;
        return false;
    }
    if (dx == 0.0) {
        ml_out = (x_old > 0.0) ? log(x_old) : 0.0;
        return isfinite(ml_out);
    }
    const double x_new = x_old + dx;
    if (!(isfinite(x_new) && x_new >= 0.0)) {
        ml_out = 0.0;
        return false;
    }
    if (x_old == 0.0) {
        // 0 -> x_new > 0: (x_new*(log(x_new) - 1) - 0) / x_new = log(x_new) - 1
        ml_out = log(x_new) - 1.0;
        return isfinite(ml_out);
    }
    if (x_new == 0.0) {
        // x_old > 0 -> 0: (0 - x_old*(log(x_old) - 1)) / (-x_old) = log(x_old) - 1
        ml_out = log(x_old) - 1.0;
        return isfinite(ml_out);
    }
    const double d = dx / x_old;
    if (fabs(d) < 1.0e-3) {
        ml_out = log(x_old) + d * (0.5 + d * ((-1.0 / 6.0) + d * ((1.0 / 12.0) + d * (-0.05 + d * (1.0 / 30.0)))));
    } else if (1.0 + d > 0.0) {
        ml_out = log(x_old) + ((1.0 + d) * log1p(d) - d) / d;
    } else {
        ml_out = (x_new * log(x_new) - x_old * log(x_old) - dx) / dx;
    }
    return isfinite(ml_out);
}

__device__ __forceinline__ bool mean_log_allow_zero_cached(
    double x_old, double lxi, double inv_xi, double dx, double &ml_out
) {
    if (!(isfinite(x_old) && isfinite(dx) && x_old >= 0.0)) {
        ml_out = 0.0;
        return false;
    }
    if (dx == 0.0) {
        ml_out = (x_old > 0.0 && inv_xi > 0.0) ? lxi : ((x_old > 0.0) ? log(x_old) : 0.0);
        return isfinite(ml_out);
    }
    const double x_new = x_old + dx;
    if (!(isfinite(x_new) && x_new >= 0.0)) {
        ml_out = 0.0;
        return false;
    }
    if (x_old == 0.0) {
        ml_out = log(x_new) - 1.0;
        return isfinite(ml_out);
    }
    if (x_new == 0.0) {
        ml_out = (inv_xi > 0.0 && isfinite(lxi)) ? (lxi - 1.0) : (log(x_old) - 1.0);
        return isfinite(ml_out);
    }
    if (inv_xi > 0.0 && isfinite(inv_xi)) {
        const double d = dx * inv_xi;
        if (fabs(d) < 1.0e-3) {
            ml_out = lxi + d * (0.5 + d * ((-1.0 / 6.0) + d * ((1.0 / 12.0) + d * (-0.05 + d * (1.0 / 30.0)))));
            return isfinite(ml_out);
        }
        if (1.0 + d > 0.0) {
            ml_out = lxi + ((1.0 + d) * log1p(d) - d) / d;
            return isfinite(ml_out);
        }
    }
    return mean_log_allow_zero_exact(x_old, dx, ml_out);
}

__device__ __forceinline__ double fast_log_at_point_allow_zero(
    double y_pt, double y_old, double lxi, double inv_xi
) {
    if (!(y_pt > 0.0)) return 0.0;
    if (y_old > 0.0 && inv_xi > 0.0) {
        const double u = (y_pt - y_old) * inv_xi;
        if (fabs(u) < 1.0e-3) {
            return lxi + fast_log1p_small(u);
        }
    }
    return log(y_pt);
}

__device__ __forceinline__ void update_cached_log_inv_allow_zero(
    double y_new, double y_old, double lxi, double inv_xi,
    double &log_out, double &inv_out
) {
    if (y_new > 0.0) {
        if (y_old > 0.0 && inv_xi > 0.0) {
            const double u_new = (y_new - y_old) * inv_xi;
            if (fabs(u_new) < 1.0e-3) {
                log_out = lxi + fast_log1p_small(u_new);
                const double r1 = inv_xi * (1.0 - u_new * (1.0 - u_new));
                inv_out = r1 * (2.0 - y_new * r1);
                return;
            }
        }
        log_out = log(y_new);
        inv_out = 1.0 / y_new;
    } else {
        log_out = 0.0;
        inv_out = 0.0;
    }
}

// ---------------------------------------------------------------------------
// Counter-based Philox-4x32-10 PRNG (Salmon et al. 2011)
// ---------------------------------------------------------------------------

struct Philox4 {
    uint32_t v[4];
};

__device__ __forceinline__ Philox4 philox4x32_10(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
    uint32_t k0, uint32_t k1
) {
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;
    uint32_t x0 = c0, x1 = c1, x2 = c2, x3 = c3;
    uint32_t rk0 = k0, rk1 = k1;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint32_t lo0 = M0 * x0;
        const uint32_t hi0 = __umulhi(M0, x0);
        const uint32_t lo1 = M1 * x2;
        const uint32_t hi1 = __umulhi(M1, x2);
        const uint32_t nx0 = hi1 ^ x1 ^ rk0;
        const uint32_t nx1 = lo1;
        const uint32_t nx2 = hi0 ^ x3 ^ rk1;
        const uint32_t nx3 = lo0;
        x0 = nx0; x1 = nx1; x2 = nx2; x3 = nx3;
        rk0 += W0;
        rk1 += W1;
    }
    return Philox4{{x0, x1, x2, x3}};
}

// Convert two uint32 words to a strictly-in-(0, 1) 53-bit IEEE-754 float64.
__device__ __forceinline__ double philox_u01(uint32_t u0, uint32_t u1) {
    const uint64_t bits53 = ((static_cast<uint64_t>(u0) << 32) | static_cast<uint64_t>(u1)) >> 11;
    return (static_cast<double>(bits53) + 0.5) * 0x1.0p-53;
}

struct PhiloxTapeParams {
    double bound_rate_s;
    double exit_bound_rate_s;
    double mean_cw_duration_s;
    double mean_turn_angle_rad;
    double turn_angle_spread_rad;
    double noise_sigma;
    double noise_tau_s;
    double issue_dt_s;
    int max_marks_per_shaft;
};

// ---------------------------------------------------------------------------
// Buffered proton capacitor, bulk pools, and active bioenergetic cycles
// ---------------------------------------------------------------------------

struct Rates {
    double cell[NS];
    double cycle[NR > 0 ? NR : 1];
    double shaft, speed, work, viscous, heat, boundary, leak, min_heat;
    double field_debit, field_work;

    __device__ __forceinline__ void zero() {
        #pragma unroll
        for (int i = 0; i < NS; ++i) cell[i] = 0.0;
        #pragma unroll
        for (int k = 0; k < (NR > 0 ? NR : 1); ++k) cycle[k] = 0.0;
        shaft = speed = work = viscous = heat = boundary = leak = min_heat = 0.0;
        field_debit = field_work = 0.0;
    }
};

struct Local {
    double total[NS];
    double free_c[NS];
    double voltage;
    double h;

    template <typename DeltaArr>
    __device__ __forceinline__ void init(DeltaArr delta, double chem_charge_mM) {
        double charge = 0.0;
        #pragma unroll
        for (int i = 0; i < NS; ++i) {
            const double di = delta[i];
            total[i] = c_model_initial[i] + di;
            free_c[i] = total[i];
            charge += c_valence[i] * di;
        }
        voltage = v0 + voltage_scale * charge + chem_charge_mM * voltage_scale;
        const double den = kd + buffer_total - total[POOL_H];
        h = 2.0 * kd * total[POOL_H] / (den + sqrt(den * den + 4.0 * kd * total[POOL_H]));
        free_c[POOL_H] = h;
    }

    __device__ __forceinline__ double ph() const { return -log10(h * 0.001); }
    __device__ __forceinline__ double drive() const { return 1000.0 * (voltage + thermal * log(h / c_outside[POOL_H])); }
    __device__ __forceinline__ double redox_fraction() const {
        return total[POOL_QOX] / (total[POOL_QOX] + total[POOL_QRED]);
    }

    __device__ __forceinline__ double gibbs() const {
        const double bound = total[POOL_H] - h;
        double g = 0.0;
        for (int i = 0; i <= NS; ++i) {
            const double n = (i == NS) ? bound : ((i == POOL_B) ? (free_c[i] - bound) : free_c[i]);
            const double d = n - c_gibbs_ref[i];
            double xlog = 0.0;
            if (n != 0.0) {
                const double ref = c_gibbs_ref[i];
                const double log_ratio = (n > 0.5 * ref && 0.5 * n < ref)
                    ? log1p(d / ref)
                    : (log(n) - log(ref));
                xlog = n * log_ratio;
            }
            g += d * c_gibbs_mu[i] + xlog - d;
        }
        return gibbs_scale * g + 0.5 * capacitance * 1e12 * (voltage - v0) * (voltage + v0);
    }
};

__device__ __forceinline__ void fill_ports(const Local &l, double g_mM, double* __restrict__ p) {
    #pragma unroll
    for (int i = 0; i < BND; ++i) {
        const int k = c_port_map[i];
        p[i] = 1000.0 * (k == POOL_FIELD ? g_mM : (c_port_external[i] ? c_outside[k] : l.free_c[k]));
    }
}

namespace motor_detail {

// Overloaded constant-table loaders let HAS_STOKES_PIVOT == 1 emit [1] sentinels
// for legacy motor tables while preserving exact compile-time indexing when disabled.
__device__ __forceinline__ double load_grouped(
    const double (&arr)[N_SHAFTS + 1][2][2], int cw, int i, int j
) {
    return arr[cw][i][j];
}
template <typename Sentinel>
__device__ __forceinline__ double load_grouped(const Sentinel &, int, int, int) {
    return 0.0;
}

__device__ __forceinline__ double load_motor_gears(
    const double (&arr)[N_SHAFTS + 1][N_SHAFTS], int cw, int n
) {
    return arr[cw][n];
}
template <typename Sentinel>
__device__ __forceinline__ double load_motor_gears(const Sentinel &, int, int) {
    return 0.0;
}

__device__ __forceinline__ double load_motor_body(
    const double (&arr)[N_SHAFTS + 1][2][N_SHAFTS], int cw, int r, int n
) {
    return arr[cw][r][n];
}
template <typename Sentinel>
__device__ __forceinline__ double load_motor_body(const Sentinel &, int, int, int) {
    return 0.0;
}

__device__ __forceinline__ double load_hydro_coupling(
    const double (&arr)[N_SHAFTS + 1][N_SHAFTS], int cw, int n
) {
    return arr[cw][n];
}
template <typename Sentinel>
__device__ __forceinline__ double load_hydro_coupling(const Sentinel &, int, int) {
    return 0.0;
}

__device__ __forceinline__ double load_fluid(const double (&arr)[4], int i) {
    return arr[i];
}
template <typename Sentinel>
__device__ __forceinline__ double load_fluid(const Sentinel &, int) {
    return 0.0;
}

} // namespace motor_detail

template <bool WANT_PHASES>
__device__ __forceinline__ bool eval_shafts_warm_impl(
    int cw, double drv, double h, Rates &out,
    double &j0_cache, double &j1_cache, int &cw_cache,
    double* __restrict__ omega_out,
    double* __restrict__ spin_out
) {
    if constexpr (HAS_STOKES_PIVOT != 0) {
        (void)cw; (void)drv; (void)h; (void)out;
        (void)j0_cache; (void)j1_cache; (void)cw_cache;
        (void)omega_out; (void)spin_out;
        return false;
    } else {
    const int ng = (cw == 0 || cw == N_SHAFTS) ? 1 : 2;
    const int first0 = 0, first1 = cw;
    const int cnt0 = (ng == 1) ? N_SHAFTS : cw;
    const int cnt1 = N_SHAFTS - cw;
    const double r00 = motor_detail::load_grouped(c_grouped, cw, 0, 0);
    const double r01 = motor_detail::load_grouped(c_grouped, cw, 0, 1);
    const double r10 = motor_detail::load_grouped(c_grouped, cw, 1, 0);
    const double r11 = motor_detail::load_grouped(c_grouped, cw, 1, 1);
    const double u = exp((drv - intermediate) * 0.5);
    const double inv_u = 1.0 / u;
    const double a = u + inv_u + 1.0;
    const double cap = attempt_s / (1.0 + h * pause_factor);
    const double lo = -cap * inv_u;
    const double hi = cap * u / a;
    const double span = hi - lo;

    double j0 = 0.0, j1 = 0.0;
    if (cw == cw_cache && j0_cache > lo && j0_cache < hi &&
        (ng == 1 || (j1_cache > lo && j1_cache < hi))) {
        j0 = j0_cache;
        j1 = (ng == 2) ? j1_cache : 0.0;
    }

    constexpr double INV_095 = 1.0 / 0.95;
    for (int it = 0; it < 14; ++it) {
        const double l0 = j0 - lo, h0 = hi - j0;
        const double inv_p0 = 1.0 / (l0 * h0);
        const double inv_l0 = h0 * inv_p0;
        const double inv_h0 = l0 * inv_p0;
        const double res0 = r00 * j0 + r01 * j1 - (intermediate + log(a * h0 * inv_l0));
        const double d0 = r00 + span * inv_p0;
        double s0, s1 = 0.0;
        double inv_l1 = 0.0, inv_h1 = 0.0;
        if (ng == 1) {
            s0 = res0 / d0;
        } else {
            const double l1 = j1 - lo, h1 = hi - j1;
            const double inv_p1 = 1.0 / (l1 * h1);
            inv_l1 = h1 * inv_p1;
            inv_h1 = l1 * inv_p1;
            const double res1 = r10 * j0 + r11 * j1 - (intermediate + log(a * h1 * inv_l1));
            const double d1 = r11 + span * inv_p1;
            const double inv_det = 1.0 / (d0 * d1 - r01 * r10);
            s0 = (d1 * res0 - r01 * res1) * inv_det;
            s1 = (d0 * res1 - r10 * res0) * inv_det;
        }
        double scale = 1.0;
        scale = fmax(scale, fmax(s0 * inv_l0, -s0 * inv_h0) * INV_095);
        if (ng == 2) {
            scale = fmax(scale, fmax(s1 * inv_l1, -s1 * inv_h1) * INV_095);
        }
        const double inv_scale = (scale == 1.0) ? 1.0 : (1.0 / scale);
        const double nj0 = j0 - s0 * inv_scale;
        const double nj1 = (ng == 2) ? (j1 - s1 * inv_scale) : 0.0;
        const bool fixed = (nj0 == j0) && (ng == 1 || nj1 == j1);
        j0 = nj0;
        j1 = nj1;
        if (fixed) break;
    }

    double omega[N_SHAFTS];
    double spin = 0.0, delivered = 0.0, motor_heat = 0.0;
    const double jv[2] = {j0, j1};
    const double wv[2] = {r00 * j0 + r01 * j1, r10 * j0 + r11 * j1};
    const int firsts[2] = {first0, first1};
    const int cnts[2] = {cnt0, cnt1};
    for (int k = 0; k < ng; ++k) {
        const double rr = exp(wv[k] - intermediate);
        if (!(fabs(cap * (u - rr * inv_u) / (a + rr) - jv[k]) <= 1.0e-5)) return false;
        for (int n = firsts[k]; n < firsts[k] + cnts[k]; ++n) {
            out.shaft += jv[k];
            omega[n] = motor_detail::load_motor_gears(c_motor_gears, cw, n) * angle * jv[k];
            out.speed += motor_detail::load_motor_body(c_motor_body, cw, 0, n) * omega[n];
            spin += motor_detail::load_motor_body(c_motor_body, cw, 1, n) * omega[n];
            delivered += jv[k] * wv[k];
            motor_heat += jv[k] * (drv - wv[k]);
            out.min_heat = fmin(out.min_heat, jv[k] * (drv - wv[k]) * kb_pJ);
        }
    }
    j0_cache = j0;
    j1_cache = j1;
    cw_cache = cw;
    if constexpr (WANT_PHASES) {
        if (omega_out) {
            #pragma unroll
            for (int n = 0; n < N_SHAFTS; ++n) omega_out[n] = omega[n];
        }
        if (spin_out) *spin_out = spin;
    } else {
        (void)omega_out;
        (void)spin_out;
    }
    out.work = delivered * kb_pJ;
    out.heat += motor_heat * kb_pJ;
    out.shaft *= INV_IONS;
    const double f0 = motor_detail::load_fluid(c_fluid, 0);
    const double f1 = motor_detail::load_fluid(c_fluid, 1);
    const double f2 = motor_detail::load_fluid(c_fluid, 2);
    const double f3 = motor_detail::load_fluid(c_fluid, 3);
    double power = f2 * out.speed * out.speed + f3 * spin * spin;
    constexpr double INV_SHAFTS = 1.0 / static_cast<double>(N_SHAFTS);
    #pragma unroll
    for (int i = 0; i < N_SHAFTS; ++i) {
        const double abs_w = omega[i] + spin;
        power += f0 * out.speed * out.speed * INV_SHAFTS
               + 2.0 * motor_detail::load_hydro_coupling(c_hydro_coupling, cw, i) * out.speed * abs_w
               + f1 * abs_w * abs_w * INV_SHAFTS;
    }
    out.viscous = power * 1.0e-6;
    return true;
    }
}

__device__ __noinline__ bool eval_shafts_warm(
    int cw, double drv, double h, Rates &out,
    double &j0_cache, double &j1_cache, int &cw_cache
) {
    return eval_shafts_warm_impl<false>(cw, drv, h, out, j0_cache, j1_cache, cw_cache, nullptr, nullptr);
}

__device__ __noinline__ bool eval_shafts_warm_phases(
    int cw, double drv, double h, Rates &out,
    double &j0_cache, double &j1_cache, int &cw_cache,
    double* __restrict__ omega_out,
    double* __restrict__ spin_out
) {
    return eval_shafts_warm_impl<true>(cw, drv, h, out, j0_cache, j1_cache, cw_cache, omega_out, spin_out);
}

template <bool WANT_PHASES>
__device__ __forceinline__ bool eval_flux_fast_impl(
    const Local &s, double g_mM, double low_valve, int cw, Rates &out,
    double &j0_cache, double &j1_cache, int &cw_cache,
    double* __restrict__ logs_out,
    double* __restrict__ inv_free_out,
    const double* __restrict__ ref_free,
    const double* __restrict__ ref_logs,
    const double* __restrict__ ref_inv_free,
    double* __restrict__ omega_out,
    double* __restrict__ spin_out
) {
    out.zero();
    if (!(s.h > 0.0 && g_mM > 0.0 && isfinite(s.voltage)) || cw < 0 || cw > N_SHAFTS) return false;
    double logs[NS];
    #pragma unroll
    for (int i = 0; i < NS; ++i) {
        if (!(s.free_c[i] > 0.0)) return false;
        logs[i] = 0.0;
    }
    #pragma unroll
    for (int q = 0; q < N_LOG_POOLS; ++q) {
        const int i = c_log_pools[q];
        double lv;
        if (ref_free) {
            const double rf = ref_free[i];
            const double u = ref_inv_free ? ((s.free_c[i] - rf) * ref_inv_free[i]) : ((s.free_c[i] - rf) / rf);
            lv = (fabs(u) < 1.0e-3) ? (ref_logs[i] + fast_log1p_small(u)) : log(s.free_c[i] * c_inv_free_kinetic0[i]);
        } else {
            lv = log(s.free_c[i] * c_inv_free_kinetic0[i]);
        }
        logs[i] = lv;
    }
    if (logs_out) {
        #pragma unroll
        for (int i = 0; i < NS; ++i) logs_out[i] = logs[i];
    }
    if (inv_free_out) {
        #pragma unroll
        for (int i = 0; i < NS; ++i) {
            inv_free_out[i] = c_is_log_pool[i] ? (1.0 / s.free_c[i]) : 0.0;
        }
    }
    const double lg = log(g_mM * INV_OUTSIDE_FIELD);
    const double v = s.voltage * INV_THERMAL;
    const double v_rel = (s.voltage - v0) * INV_THERMAL;
    double boundary[NS];
    #pragma unroll
    for (int i = 0; i < NS; ++i) boundary[i] = 0.0;

    compiled_eval_cycles(s.free_c, logs, g_mM, lg, v_rel, low_valve,
                         out.cycle, out.cell, boundary, out.heat, out.min_heat);

    const double drv = log(c_outside[POOL_H] / s.h) - v;
    const double ghk = (fabs(v) < 1.0e-8) ? (1.0 - v * 0.5 + v * v * (1.0 / 12.0)) : (v / expm1(v));
    out.leak = leak_scale * ghk * (c_outside[POOL_H] - s.h * exp(v));
    const double leak_q = out.leak * drv * gibbs_scale;
    out.heat += leak_q;
    out.min_heat = fmin(out.min_heat, leak_q);
    if constexpr (WANT_PHASES) {
        if (!eval_shafts_warm_phases(cw, drv, s.h, out, j0_cache, j1_cache, cw_cache, omega_out, spin_out))
            return false;
    } else {
        (void)omega_out; (void)spin_out;
        if (!eval_shafts_warm(cw, drv, s.h, out, j0_cache, j1_cache, cw_cache))
            return false;
    }

    out.cell[POOL_H] += out.shaft + out.leak;
    boundary[POOL_H] += out.shaft + out.leak;
    #pragma unroll
    for (int i = 0; i < NS; ++i) {
        out.boundary += boundary[i] * (c_mu_out[i] + (i == POOL_FIELD ? lg : 0.0)) * gibbs_scale;
    }
    out.field_debit = boundary[POOL_FIELD];
    out.field_work = out.field_debit * (c_mu_out[POOL_FIELD] + lg) * gibbs_scale;
    return isfinite(out.heat) && isfinite(out.boundary) && isfinite(out.speed);
}

__device__ __noinline__ bool eval_flux_fast(
    const Local &s, double g_mM, double low_valve, int cw, Rates &out,
    double &j0_cache, double &j1_cache, int &cw_cache,
    double* __restrict__ logs_out = nullptr,
    double* __restrict__ inv_free_out = nullptr,
    const double* __restrict__ ref_free = nullptr,
    const double* __restrict__ ref_logs = nullptr,
    const double* __restrict__ ref_inv_free = nullptr
) {
    return eval_flux_fast_impl<false>(
        s, g_mM, low_valve, cw, out, j0_cache, j1_cache, cw_cache,
        logs_out, inv_free_out, ref_free, ref_logs, ref_inv_free, nullptr, nullptr
    );
}

__device__ __noinline__ bool eval_flux_fast_phases(
    const Local &s, double g_mM, double low_valve, int cw, Rates &out,
    double &j0_cache, double &j1_cache, int &cw_cache,
    double* __restrict__ logs_out,
    double* __restrict__ inv_free_out,
    const double* __restrict__ ref_free,
    const double* __restrict__ ref_logs,
    const double* __restrict__ ref_inv_free,
    double* __restrict__ omega_out,
    double* __restrict__ spin_out
) {
    return eval_flux_fast_impl<true>(
        s, g_mM, low_valve, cw, out, j0_cache, j1_cache, cw_cache,
        logs_out, inv_free_out, ref_free, ref_logs, ref_inv_free, omega_out, spin_out
    );
}

__device__ __forceinline__ bool eval_flux(const Local &s, double g_mM, double low_valve, int cw, Rates &out) {
    double j0 = 0.0, j1 = 0.0;
    int cw_c = -1;
    return eval_flux_fast(s, g_mM, low_valve, cw, out, j0, j1, cw_c);
}

// Warp-parallel physical flux evaluator (pool logs, active cycles, and CSR pool gather across 32 lanes)
struct WarpFluxScratch {
    double logs[NS];
    double cyc_r[N_ACTIVE_CYCLES > 0 ? N_ACTIVE_CYCLES : 1];
    double cyc_q[N_ACTIVE_CYCLES > 0 ? N_ACTIVE_CYCLES : 1];
    double boundary[NS];
    int ok;
};

template <bool WANT_PHASES>
__device__ __forceinline__ bool eval_flux_warp_impl(
    int lane,
    WarpFluxScratch &fs,
    const Local &s,
    double g_mM,
    double low_valve,
    int cw,
    Rates &out,
    double &j0_cache,
    double &j1_cache,
    int &cw_cache,
    double* __restrict__ logs_out,
    double* __restrict__ inv_free_out,
    const double* __restrict__ ref_free,
    const double* __restrict__ ref_logs,
    const double* __restrict__ ref_inv_free,
    double* __restrict__ omega_out,
    double* __restrict__ spin_out
) {
    for (int i = lane; i < NS; i += 32) {
        out.cell[i] = 0.0;
        fs.boundary[i] = 0.0;
        fs.logs[i] = 0.0;
    }
    for (int i = lane; i < NR; i += 32) out.cycle[i] = 0.0;
    if (lane == 0) {
        out.shaft = out.speed = out.work = out.viscous = out.heat = out.boundary = out.leak = out.min_heat = 0.0;
        out.field_debit = out.field_work = 0.0;
        fs.ok = (s.h > 0.0 && g_mM > 0.0 && isfinite(s.voltage) && cw >= 0 && cw <= N_SHAFTS) ? 1 : 0;
    }
    int pos_ok = 1;
    for (int i = lane; i < NS; i += 32) {
        if (!(s.free_c[i] > 0.0)) pos_ok = 0;
    }
    __syncwarp();
    if (!fs.ok || !__all_sync(0xffffffffu, pos_ok)) return false;

    // 1. All active log pools in parallel across warp lanes
    for (int q = lane; q < N_LOG_POOLS; q += 32) {
        const int i = c_log_pools[q];
        double lv;
        if (ref_free) {
            const double rf = ref_free[i];
            const double u = ref_inv_free ? ((s.free_c[i] - rf) * ref_inv_free[i]) : ((s.free_c[i] - rf) / rf);
            lv = (fabs(u) < 1.0e-3) ? (ref_logs[i] + fast_log1p_small(u)) : log(s.free_c[i] * c_inv_free_kinetic0[i]);
        } else {
            lv = log(s.free_c[i] * c_inv_free_kinetic0[i]);
        }
        fs.logs[i] = lv;
    }
    __syncwarp();
    if (logs_out) {
        for (int i = lane; i < NS; i += 32) logs_out[i] = fs.logs[i];
    }
    if (inv_free_out) {
        for (int i = lane; i < NS; i += 32) {
            inv_free_out[i] = c_is_log_pool[i] ? (1.0 / s.free_c[i]) : 0.0;
        }
    }

    const double lg = log(g_mM * INV_OUTSIDE_FIELD);
    const double v = s.voltage * INV_THERMAL;
    const double v_rel = (s.voltage - v0) * INV_THERMAL;
    double reg0 = 1.0, reg1 = 1.0, reg2 = 1.0;
    if constexpr (HAS_REGULATION) {
        const double u_reg = (s.free_c[POOL_EHI] / s.free_c[POOL_ELO]) * INV_REG_U0;
        const double v_reg = s.free_c[REG_SUBSTRATE_POOL] * INV_REG_V0;
        reg0 = 1.0 + REG_WEIGHT * (2.0 * v_reg / (1.0 + v_reg) - 1.0);
        reg1 = 1.0 + REG_WEIGHT * (2.0 / (1.0 + u_reg) - 1.0);
        reg2 = 1.0 + REG_WEIGHT * (2.0 * u_reg / (1.0 + u_reg) - 1.0);
    }

    // 2. All active bioenergetic cycles in parallel across warp lanes
    double q_lane = 0.0;
    double min_q_lane = 0.0;
    for (int slot = lane; slot < N_ACTIVE_CYCLES; slot += 32) {
        double r_val = 0.0, q_val = 0.0;
        compiled_eval_cycle_one(slot, s.free_c, fs.logs, g_mM, lg, v_rel, low_valve, reg0, reg1, reg2, r_val, q_val);
        fs.cyc_r[slot] = r_val;
        fs.cyc_q[slot] = q_val;
        out.cycle[c_active_cyc_id[slot]] = r_val;
        q_lane += q_val;
        min_q_lane = fmin(min_q_lane, q_val);
    }
    const double cyc_heat = warp_sum(q_lane);
    const double cyc_min_q = warp_min(min_q_lane);
    __syncwarp();

    // 3. Zero-atomic CSR gather for cell[0..NS-1] and boundary[0..NS-1]
    for (int i = lane; i < NS; i += 32) {
        double c_acc = 0.0;
        for (int p = c_pool_cyc_off[i]; p < c_pool_cyc_off[i + 1]; ++p) {
            c_acc += fs.cyc_r[c_pool_cyc_slot[p]] * c_pool_cyc_nu[p];
        }
        out.cell[i] = c_acc;
        double b_acc = 0.0;
        for (int p = c_bnd_cyc_off[i]; p < c_bnd_cyc_off[i + 1]; ++p) {
            b_acc += fs.cyc_r[c_bnd_cyc_slot[p]] * c_bnd_cyc_nu[p];
        }
        fs.boundary[i] = b_acc;
    }
    __syncwarp();

    // 4. Proton leak + warm-start rotary motor Newton solve
    if (lane == 0) {
        out.heat = cyc_heat;
        out.min_heat = cyc_min_q;
        const double drv = log(c_outside[POOL_H] / s.h) - v;
        const double ghk = (fabs(v) < 1.0e-8) ? (1.0 - v * 0.5 + v * v * (1.0 / 12.0)) : (v / expm1(v));
        out.leak = leak_scale * ghk * (c_outside[POOL_H] - s.h * exp(v));
        const double leak_q = out.leak * drv * gibbs_scale;
        out.heat += leak_q;
        out.min_heat = fmin(out.min_heat, leak_q);
        if constexpr (WANT_PHASES) {
            fs.ok = eval_shafts_warm_phases(cw, drv, s.h, out, j0_cache, j1_cache, cw_cache, omega_out, spin_out) ? 1 : 0;
        } else {
            (void)omega_out; (void)spin_out;
            fs.ok = eval_shafts_warm(cw, drv, s.h, out, j0_cache, j1_cache, cw_cache) ? 1 : 0;
        }
        if (fs.ok) {
            out.cell[POOL_H] += out.shaft + out.leak;
            fs.boundary[POOL_H] += out.shaft + out.leak;
        }
    }
    __syncwarp();
    if (!fs.ok) return false;

    double b_work = 0.0;
    for (int i = lane; i < NS; i += 32) {
        b_work += fs.boundary[i] * (c_mu_out[i] + (i == POOL_FIELD ? lg : 0.0)) * gibbs_scale;
    }
    const double b_tot = warp_sum(b_work);
    if (lane == 0) {
        out.boundary = b_tot;
        out.field_debit = fs.boundary[POOL_FIELD];
        out.field_work = out.field_debit * (c_mu_out[POOL_FIELD] + lg) * gibbs_scale;
        fs.ok = (isfinite(out.heat) && isfinite(out.boundary) && isfinite(out.speed)) ? 1 : 0;
    }
    __syncwarp();
    return fs.ok != 0;
}

__device__ __noinline__ bool eval_flux_warp(
    int lane,
    WarpFluxScratch &fs,
    const Local &s,
    double g_mM,
    double low_valve,
    int cw,
    Rates &out,
    double &j0_cache,
    double &j1_cache,
    int &cw_cache,
    double* __restrict__ logs_out = nullptr,
    double* __restrict__ inv_free_out = nullptr,
    const double* __restrict__ ref_free = nullptr,
    const double* __restrict__ ref_logs = nullptr,
    const double* __restrict__ ref_inv_free = nullptr
) {
    return eval_flux_warp_impl<false>(
        lane, fs, s, g_mM, low_valve, cw, out, j0_cache, j1_cache, cw_cache,
        logs_out, inv_free_out, ref_free, ref_logs, ref_inv_free, nullptr, nullptr
    );
}

__device__ __noinline__ bool eval_flux_warp_phases(
    int lane,
    WarpFluxScratch &fs,
    const Local &s,
    double g_mM,
    double low_valve,
    int cw,
    Rates &out,
    double &j0_cache,
    double &j1_cache,
    int &cw_cache,
    double* __restrict__ logs_out,
    double* __restrict__ inv_free_out,
    const double* __restrict__ ref_free,
    const double* __restrict__ ref_logs,
    const double* __restrict__ ref_inv_free,
    double* __restrict__ omega_out,
    double* __restrict__ spin_out
) {
    return eval_flux_warp_impl<true>(
        lane, fs, s, g_mM, low_valve, cw, out, j0_cache, j1_cache, cw_cache,
        logs_out, inv_free_out, ref_free, ref_logs, ref_inv_free, omega_out, spin_out
    );
}

// ---------------------------------------------------------------------------
// 3D Swimmer body kinematics
// ---------------------------------------------------------------------------

struct Vec3 {
    double a[3];
    __device__ __forceinline__ double& operator[](int i) { return a[i]; }
    __device__ __forceinline__ double operator[](int i) const { return a[i]; }
};

__device__ __forceinline__ double dot3(Vec3 x, Vec3 y) {
    return x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
}

__device__ __forceinline__ Vec3 cross3(Vec3 x, Vec3 y) {
    return {{x[1] * y[2] - x[2] * y[1],
             x[2] * y[0] - x[0] * y[2],
             x[0] * y[1] - x[1] * y[0]}};
}

__device__ __forceinline__ Vec3 perpendicular(Vec3 h, double az) {
    const Vec3 axis = (fabs(h[2]) < 0.8) ? Vec3{{0.0, 0.0, 1.0}} : Vec3{{0.0, 1.0, 0.0}};
    Vec3 t = cross3(h, axis);
    const double inv_len = 1.0 / sqrt(dot3(t, t));
    t[0] *= inv_len; t[1] *= inv_len; t[2] *= inv_len;
    Vec3 b = cross3(h, t);
    double sn, cs;
    sincos(az, &sn, &cs);
    return {{cs * t[0] + sn * b[0], cs * t[1] + sn * b[1], cs * t[2] + sn * b[2]}};
}

template <int STOKES_PIVOT_FLAG>
struct SwimmerPivotStorage {
    __device__ __host__ __forceinline__ double* shape_ptr() { return nullptr; }
    __device__ __host__ __forceinline__ const double* shape_ptr() const { return nullptr; }
    __device__ __host__ __forceinline__ double shape_at(int) const { return 0.0; }
    __device__ __host__ __forceinline__ void zero_shape() {}
};

template <>
struct SwimmerPivotStorage<1> {
    double shape[2];
    __device__ __host__ __forceinline__ double* shape_ptr() { return shape; }
    __device__ __host__ __forceinline__ const double* shape_ptr() const { return shape; }
    __device__ __host__ __forceinline__ double shape_at(int i) const { return shape[i]; }
    __device__ __host__ __forceinline__ void zero_shape() { shape[0] = 0.0; shape[1] = 0.0; }
};

struct SwimmerBody : SwimmerPivotStorage<HAS_STOKES_PIVOT> {
    Vec3 x, h, tangent;
    int active[N_SHAFTS];
    int cw, entries, returns, turns;
    double remaining, angular, free_time, hazard;
    double disruption[N_SHAFTS];
    double bundle_time;

    __device__ __forceinline__ bool init(
        double hx, double hy, double hz, const double* __restrict__ t_init = nullptr
    ) {
        bool ok = true;
        x = {{0.0, 0.0, 0.0}};
        h = {{hx, hy, hz}};
        if constexpr (HAS_STOKES_PIVOT != 0) {
            const double h2 = dot3(h, h);
            if (!(isfinite(h2) && h2 > 1.0e-24)) {
                ok = false;
                h = {{1.0, 0.0, 0.0}};
                tangent = {{0.0, 1.0, 0.0}};
            } else {
                const double inv_h = 1.0 / sqrt(h2);
                h[0] *= inv_h; h[1] *= inv_h; h[2] *= inv_h;
                if (t_init) {
                    const Vec3 t_raw = {{t_init[0], t_init[1], t_init[2]}};
                    const double t_raw2 = dot3(t_raw, t_raw);
                    const double proj = dot3(t_raw, h);
                    if (!(isfinite(t_raw[0]) && isfinite(t_raw[1]) && isfinite(t_raw[2]) &&
                          isfinite(t_raw2) && fabs(sqrt(t_raw2) - 1.0) <= 1.0e-6 &&
                          isfinite(proj) && fabs(proj) <= 1.0e-6)) {
                        ok = false;
                        tangent = perpendicular(h, 0.0);
                    } else {
                        Vec3 t0 = {{
                            t_raw[0] - proj * h[0],
                            t_raw[1] - proj * h[1],
                            t_raw[2] - proj * h[2]
                        }};
                        const double t0_2 = dot3(t0, t0);
                        if (!(isfinite(t0_2) && t0_2 > 1.0e-12)) {
                            ok = false;
                            tangent = perpendicular(h, 0.0);
                        } else {
                            const double inv_t = 1.0 / sqrt(t0_2);
                            tangent = {{t0[0] * inv_t, t0[1] * inv_t, t0[2] * inv_t}};
                        }
                    }
                } else {
                    tangent = perpendicular(h, 0.0);
                }
            }
            zero_shape();
        } else {
            (void)t_init;
            tangent = {{0.0, 0.0, 0.0}};
        }
        #pragma unroll
        for (int i = 0; i < N_SHAFTS; ++i) { active[i] = 0; disruption[i] = 0.0; }
        cw = entries = returns = turns = 0;
        remaining = angular = free_time = bundle_time = 0.0;
        hazard = base_entry;
        return ok;
    }

    __device__ __forceinline__ void kick(double az) {
        const double cosine = exp(-2.0 * diffusion * free_time);
        Vec3 next = perpendicular(h, az);
        const double sine = sqrt(fmax(0.0, 1.0 - cosine * cosine));
        #pragma unroll
        for (int i = 0; i < 3; ++i) next[i] = h[i] * cosine + next[i] * sine;
        const Vec3 k = cross3(h, next);
        const Vec3 kt = cross3(k, tangent);
        const Vec3 kkt = cross3(k, kt);
        const double inv_1pc = 1.0 / (1.0 + cosine);
        #pragma unroll
        for (int i = 0; i < 3; ++i) tangent[i] += kt[i] + kkt[i] * inv_1pc;
        h = next;
        free_time = 0.0;
    }

    __device__ __forceinline__ void advance_motion(double dt, double speed) {
        const double arc = fmin(dt, remaining);
        const double sn = sin(angular * arc);
        const double cs = cos(angular * arc);
        if (arc == 0.0 || angular == 0.0) {
            #pragma unroll
            for (int k = 0; k < 3; ++k) x[k] += speed * dt * h[k];
        } else {
            const double half = angular * arc * 0.5;
            const double ch = cos(half), sh = sin(half);
            const double sinc_h = sh / half;
            const double c2 = cos(2.0 * half), s2 = sin(2.0 * half);
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                const double mean = (h[k] * ch + tangent[k] * sh) * sinc_h;
                const double dir_int = arc * mean + (dt - arc) * (h[k] * c2 + tangent[k] * s2);
                x[k] += speed * dir_int;
            }
        }
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const double hk = h[k], tk = tangent[k];
            h[k] = hk * cs + tk * sn;
            tangent[k] = tk * cs - hk * sn;
        }
        remaining = fmax(0.0, remaining - dt);
        free_time += dt - arc;
    }

    __device__ __forceinline__ bool switch_shaft(const double *m, double proposal_bound) {
        const int shaft = static_cast<int>(m[1]);
        const int token = static_cast<int>(m[2]);
        const int before = cw;
        if (token > 0 && active[shaft] == 0 && m[3] < hazard / proposal_bound) {
            active[shaft] = token;
            cw++;
            entries++;
        } else if (token < 0 && active[shaft] == -token) {
            active[shaft] = 0;
            cw--;
            returns++;
        }
        return before != cw;
    }

    __device__ __forceinline__ bool apply_mark(const double *m, double proposal_bound) {
        const int before = cw;
        const bool changed = switch_shaft(m, proposal_bound);
        if constexpr (HAS_STOKES_PIVOT != 0) {
            if (before == 0 && cw > 0) {
                turns++;
            }
        } else {
            if (before == 0 && cw > 0 && remaining <= 1.0e-12) {
                turns++;
                tangent = perpendicular(h, m[6]);
                remaining = m[4];
                angular = m[5] / remaining;
            }
        }
        return changed;
    }

    __device__ __forceinline__ bool bundle_mark(
        const double *r, bool start, double &angle_out, double proposal_bound
    ) {
        if constexpr (!BUNDLE_ENABLED) return apply_mark(r, proposal_bound);
        const double dt = r[0] - bundle_time;
        bundle_time = r[0];
        double mean = 0.0;
        constexpr double INV_SHAFTS = 1.0 / static_cast<double>(N_SHAFTS);
        #pragma unroll
        for (int k = 0; k < N_SHAFTS; ++k) {
            const bool is_cw = (active[k] != 0);
            const double tau = is_cw ? disrupt_tau : recover_tau;
            disruption[k] += (double(is_cw) - disruption[k]) * (-expm1(-dt / tau));
            mean += INV_SHAFTS * disruption[k];
        }
        if (!start) return apply_mark(r, proposal_bound);
        const double d = 0.5 * (mean + disruption[static_cast<int>(r[1])]);
        angle_out = r[5] + angle_gain * d * sin(r[5]);
        double adjusted[7];
        #pragma unroll
        for (int k = 0; k < 7; ++k) adjusted[k] = r[k];
        adjusted[5] = angle_out;
        return apply_mark(adjusted, proposal_bound);
    }
};

template <typename XArr>
__device__ __forceinline__ void compute_proposals(XArr x, double* __restrict__ out_cmd) {
    const double bound = base_entry / bias;
    if constexpr (RING_FIRST < 0) {
        #pragma unroll
        for (int j = 0; j < N_SHAFTS; ++j) out_cmd[j] = base_entry;
        return;
    }
    #pragma unroll
    for (int j = 0; j < N_SHAFTS; ++j) {
        const int k = RING_FIRST + 3 * j;
        const double u = x[k + 1];
        const double b_cnt = x[k + 2];
        const double sites = u + b_cnt;
        if (!(isfinite(u) && isfinite(b_cnt) && u >= 0.0 && b_cnt >= 0.0)) {
            out_cmd[j] = __builtin_nan("");
        } else if (sites <= 0.0) {
            out_cmd[j] = 0.0;
        } else if (b_cnt <= 0.0) {
            if (prop_hill == 0.0) {
                const double z = prop_gain * (sites * INV_UNIT_TO_UM - prop_n0);
                const double offset = prop_limit * tanh(z * INV_PROP_LIMIT);
                out_cmd[j] = bound * logistic(prop_rest_logit + offset);
            } else {
                out_cmd[j] = (prop_hill < 0.0) ? bound : 0.0;
            }
        } else {
            const double z = prop_gain * (sites * INV_UNIT_TO_UM - prop_n0);
            const double offset = prop_limit * tanh(z * INV_PROP_LIMIT);
            out_cmd[j] = bound * logistic(prop_rest_logit + prop_hill * log((b_cnt / sites) * INV_PROP_FRACTION0) + offset);
        }
    }
}

// Runtime environmental field parameters (passed in kernel args -> zero recompile per world).
constexpr int FIELD_MODE_GAUSSIAN_PLUME = 0;
constexpr int FIELD_MODE_LOGISTIC_SLOPE = 1;
constexpr int FIELD_MODE_CONSTANT = 2;

struct WorldFieldParams {
    int field_mode; // 0=gaussian_plume, 1=logistic_slope, 2=constant
    double offset;
    double scale;
    double velocity;
    double diff;
    double sigma;
    double c0;
    double floor;
    double amp;
    double base;
};

__device__ __forceinline__ double world_field_uM(
    const WorldFieldParams &w,
    double x0, double hx0, double speed, double exchange_dt, double edge_s, int sign
) {
    if (w.field_mode == FIELD_MODE_CONSTANT) return w.base;
    if (sign == 0) return w.base;
    const double loc = x0 + 0.5 * exchange_dt * hx0 * speed;
    const double dist = w.offset + sign * loc;
    if (w.field_mode == FIELD_MODE_LOGISTIC_SLOPE) {
        const double span = 2.0 * (w.base - w.floor);
        return w.floor + span * logistic(dist / (64.0 * w.scale));
    }
    const double tm = edge_s + 0.5 * exchange_dt;
    const double width = sqrt(w.sigma * w.sigma + 2.0 * w.diff * tm);
    const double dq = (dist - (w.c0 + w.velocity * tm)) / width;
    return w.floor + w.amp * exp(-0.5 * dq * dq) / width;
}

// GPU-resident 16-knot piecewise degree-5 barycentric Chebyshev lookup table
struct ChebyshevLookup {
    const double* grid;       // [16]
    const double* nodes;      // [16] = log(grid)
    const double* weights;    // [6]  = [0.5, -1, 1, -1, 1, -0.5]
    const double* data;       // [16 * n_issues * N_SHAFTS]
    const double* values;     // [16 * n_issues * N_SHAFTS] = log-odds
    const uint8_t* same;      // [n_issues * N_SHAFTS]
    int n_issues;
    double upper;

    __device__ __forceinline__ bool eval(int j, double g_uM, double* __restrict__ out_cmd) const {
        if (!(j >= 0 && j < n_issues && isfinite(g_uM) && g_uM >= grid[0] && g_uM <= grid[15])) {
            return false;
        }
        int lo = 0, hi = 16;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (grid[mid] < g_uM) lo = mid + 1;
            else hi = mid;
        }
        const int i = lo;
        if (i < 16 && g_uM == grid[i]) {
            const int base = (i * n_issues + j) * N_SHAFTS;
            #pragma unroll
            for (int s = 0; s < N_SHAFTS; ++s) out_cmd[s] = data[base + s];
            return true;
        }
        int a = ((i > 0 ? (i - 1) : 0) / 5) * 5;
        if (a > 10) a = 10;
        const double lg = log(g_uM);
        double wsum = 0.0;
        double wloc[6];
        int exact_m = -1;
        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            const double d = lg - nodes[a + m];
            if (d == 0.0) { exact_m = m; break; }
            wloc[m] = weights[m] / d;
            wsum += wloc[m];
        }
        if (exact_m >= 0) {
            const int base = ((a + exact_m) * n_issues + j) * N_SHAFTS;
            #pragma unroll
            for (int s = 0; s < N_SHAFTS; ++s) out_cmd[s] = data[base + s];
            return true;
        }
        const double inv_w = 1.0 / wsum;
        #pragma unroll
        for (int s = 0; s < N_SHAFTS; ++s) {
            if (same[j * N_SHAFTS + s]) {
                out_cmd[s] = data[j * N_SHAFTS + s];
            } else {
                double y = 0.0;
                #pragma unroll
                for (int m = 0; m < 6; ++m) {
                    y += (wloc[m] * inv_w) * values[((a + m) * n_issues + j) * N_SHAFTS + s];
                }
                out_cmd[s] = upper * logistic(y);
            }
        }
        return true;
    }
};

// Secant ChannelHeat (physical pools + internal ports).
// Reuses init_logs[NS] and init_inv_free[NS] from eval_flux(initial) to avoid redundant log/div calls.
__device__ __noinline__ void channel_heat_physical(
    const Local &first,
    const Rates &mid,
    const double* __restrict__ port_corr,
    double dt,
    double &body_heat,
    double &signal_heat,
    double exchange_heat,
    const double* __restrict__ init_logs = nullptr,
    const double* __restrict__ init_inv_free = nullptr
) {
    double shift[NS];
    double dz = 0.0;
    #pragma unroll
    for (int i = 0; i < NS; ++i) {
        shift[i] = dt * mid.cell[i];
        dz += c_valence[i] * shift[i];
    }
    #pragma unroll
    for (int i = 0; i < BND; ++i) {
        if (!c_port_external[i]) shift[c_port_map[i]] += port_corr[i];
    }
    const double v = (first.voltage + 0.5 * voltage_scale * dz) * INV_THERMAL;
    double mu[NS];
    #pragma unroll
    for (int i = 0; i < NS; ++i) {
        mu[i] = 0.0;
        if (i == POOL_H) {
            const double tot1 = first.total[POOL_H] + 0.21132486540518712 * shift[POOL_H];
            const double b1 = kd + buffer_total - tot1;
            const double lh1 = log(2.0 * kd * tot1 / (b1 + sqrt(b1 * b1 + 4.0 * kd * tot1)));
            const double tot2 = first.total[POOL_H] + 0.7886751345948129 * shift[POOL_H];
            const double b2 = kd + buffer_total - tot2;
            const double lh2 = log(2.0 * kd * tot2 / (b2 + sqrt(b2 * b2 + 4.0 * kd * tot2)));
            mu[i] = c_body_mu[i] + 0.5 * (lh1 + lh2);
        } else if (shift[i] != 0.0 || mid.cell[i] != 0.0) {
            double ml;
            if (init_logs && c_is_log_pool[i]) {
                ml = init_inv_free
                    ? mean_log_from_cached_inv(init_logs[i] + c_log_free_kinetic0[i], init_inv_free[i], shift[i])
                    : mean_log_from_cached(init_logs[i] + c_log_free_kinetic0[i], first.free_c[i], shift[i]);
            } else {
                ml = mean_log(first.free_c[i], shift[i]);
            }
            mu[i] = c_body_mu[i] + ml;
        }
        body_heat -= dt * mid.cell[i] * (mu[i] + c_valence[i] * v) * gibbs_scale;
    }
    #pragma unroll
    for (int i = 0; i < BND; ++i) {
        if (!c_port_external[i]) {
            signal_heat -= port_corr[i] * mu[c_port_map[i]] * gibbs_scale;
        }
    }
    body_heat += dt * (mid.boundary - mid.work);
    signal_heat += exchange_heat;
}

// Warp-parallel secant ChannelHeat (all NS pools in parallel across warp lanes)
__device__ __noinline__ void channel_heat_physical_warp(
    int lane,
    double* __restrict__ sm_mu,      // [NS] in SMEM
    double* __restrict__ sm_shift,   // [NS] in SMEM
    const Local &first,
    const Rates &mid,
    const double* __restrict__ port_corr,
    double dt,
    double &body_heat,
    double &signal_heat,
    double exchange_heat,
    const double* __restrict__ init_logs = nullptr,
    const double* __restrict__ init_inv_free = nullptr
) {
    double dz_lane = 0.0;
    for (int i = lane; i < NS; i += 32) {
        const double sh = dt * mid.cell[i];
        sm_shift[i] = sh;
        dz_lane += c_valence[i] * sh;
    }
    const double dz = warp_sum(dz_lane);
    __syncwarp();
    if (lane == 0) {
        #pragma unroll
        for (int i = 0; i < BND; ++i) {
            if (!c_port_external[i]) sm_shift[c_port_map[i]] += port_corr[i];
        }
    }
    __syncwarp();
    const double v = (first.voltage + 0.5 * voltage_scale * dz) * INV_THERMAL;
    double bh_lane = 0.0;
    for (int i = lane; i < NS; i += 32) {
        const double sh = sm_shift[i];
        double mu_i = 0.0;
        if (i == POOL_H) {
            const double tot1 = first.total[POOL_H] + 0.21132486540518712 * sh;
            const double b1 = kd + buffer_total - tot1;
            const double lh1 = log(2.0 * kd * tot1 / (b1 + sqrt(b1 * b1 + 4.0 * kd * tot1)));
            const double tot2 = first.total[POOL_H] + 0.7886751345948129 * sh;
            const double b2 = kd + buffer_total - tot2;
            const double lh2 = log(2.0 * kd * tot2 / (b2 + sqrt(b2 * b2 + 4.0 * kd * tot2)));
            mu_i = c_body_mu[i] + 0.5 * (lh1 + lh2);
        } else if (sh != 0.0 || mid.cell[i] != 0.0) {
            double ml;
            if (init_logs && c_is_log_pool[i]) {
                ml = init_inv_free
                    ? mean_log_from_cached_inv(init_logs[i] + c_log_free_kinetic0[i], init_inv_free[i], sh)
                    : mean_log_from_cached(init_logs[i] + c_log_free_kinetic0[i], first.free_c[i], sh);
            } else {
                ml = mean_log(first.free_c[i], sh);
            }
            mu_i = c_body_mu[i] + ml;
        }
        sm_mu[i] = mu_i;
        bh_lane += -dt * mid.cell[i] * (mu_i + c_valence[i] * v) * gibbs_scale;
    }
    const double bh_sum = warp_sum(bh_lane);
    __syncwarp();
    double sh_lane = 0.0;
    for (int i = lane; i < BND; i += 32) {
        if (!c_port_external[i]) {
            sh_lane += -port_corr[i] * sm_mu[c_port_map[i]] * gibbs_scale;
        }
    }
    const double sh_sum = warp_sum(sh_lane);
    if (lane == 0) {
        body_heat += bh_sum + dt * (mid.boundary - mid.work);
        signal_heat += sh_sum + exchange_heat;
    }
}

} // namespace cells_cuda_fused
