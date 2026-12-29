// Fused CUDA C++17 execution driver for declarative chemical-mechanical swimmer graphs:
//   - Single-step batched RHS evaluation (thread-per-cell & warp-per-cell),
//   - On-GPU Philox-4x32-10 event tape generation (headings, kicks, noise, sorted motor marks),
//   - Full batched multi-step trajectory integration with all 4 neutral command policies
//     (closed_loop, fixed_baseline, imposed_schedule, 16-knot barycentric Chebyshev lookup),
//   - Dual dispatch: coalesced SoA thread-per-cell (B > auto_warp_max_batch) and
//     SMEM-resident 32-lane warp-per-cell (B <= auto_warp_max_batch, warps_per_block = 1),
//   - Exact-log audit mode vs zero-division cached-log secant heat,
//   - CUDA Graph (cudaGraph_t / cudaGraphExec_t) outer window pipeline,
//   - Multi-GPU device selection via cudaSetDevice(device_id) and separate CUDA-event timings.

#include "chem_graph_thread.cuh"
#include "chem_graph_warp.cuh"
#include "hydro_5x5.cuh"
#include "discrete_jump.cuh"
#include "poisson_stream.cuh"
#include <cuda_runtime.h>
#include <climits>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace cells_cuda_fused;

namespace driver_detail {

constexpr int HOST_ERR_DIRECTION_TAPE_LENGTH = -12;
constexpr int HOST_ERR_SMEM_EXCEEDED         = -13;
constexpr int HOST_ERR_DEVICE_TABLE_MISSING  = -14;

constexpr int HAS_ACTIVE_REFRESH_QUEUE =
    (HAS_SWITCH_RINGS != 0 && REFRESH_STREAMS_PER_SHAFT > 0) ? 1 : 0;

// Adapter passing Hook A coupled-activity LUT into Hook C discrete-jump modifiers.
struct HookACoupledAdapter {
    const double* __restrict__ d_coupled_lut;
    __device__ __forceinline__ int operator()(
        const double* __restrict__ p_uncoupled,
        int cls,
        double &act_out
    ) const {
        if constexpr (HAS_COUPLED_LUT != 0) {
            return eval_coupled_activity_one(d_coupled_lut, p_uncoupled, cls, act_out)
                ? 0
                : ERR_LUT_OUT_OF_DOMAIN;
        } else {
            (void)d_coupled_lut;
            act_out = p_uncoupled[cls];
            return 0;
        }
    }
};

template <int STOKES_PIVOT_FLAG>
struct CellPivotAux {
    __device__ __host__ __forceinline__ void init_pivot_aux() {}
    __device__ __host__ __forceinline__ double elastic_storage() const { return 0.0; }
    __device__ __host__ __forceinline__ double hinge_heat() const { return 0.0; }
    __device__ __forceinline__ void set_elastic_storage(double) {}
    __device__ __forceinline__ void add_hinge_heat(double) {}
    __device__ __forceinline__ const double* warm_j_for_mask(int) const { return nullptr; }
    __device__ __forceinline__ void save_warm_j(int, const double*) {}
};

template <>
struct CellPivotAux<1> {
    double elastic_storage_pJ;
    double hinge_heat_pJ;
    double hinge_heat_err;
    double j_warm[5];
    int mask_warm;
    __device__ __host__ __forceinline__ void init_pivot_aux() {
        elastic_storage_pJ = 0.0;
        hinge_heat_pJ = 0.0;
        hinge_heat_err = 0.0;
        for (int i = 0; i < 5; ++i) j_warm[i] = 0.0;
        mask_warm = -1;
    }
    __device__ __host__ __forceinline__ double elastic_storage() const { return elastic_storage_pJ; }
    __device__ __host__ __forceinline__ double hinge_heat() const { return hinge_heat_pJ; }
    __device__ __forceinline__ void set_elastic_storage(double val) { elastic_storage_pJ = val; }
    __device__ __forceinline__ void add_hinge_heat(double dv) {
        plus(hinge_heat_pJ, hinge_heat_err, dv);
    }
    __device__ __forceinline__ const double* warm_j_for_mask(int mask) const {
        return (mask == mask_warm) ? j_warm : nullptr;
    }
    __device__ __forceinline__ void save_warm_j(int mask, const double j_sol[5]) {
        #pragma unroll
        for (int i = 0; i < 5; ++i) j_warm[i] = j_sol[i];
        mask_warm = mask;
    }
};

__device__ __forceinline__ int pivot_mask_from_active(const int active[N_SHAFTS]) {
    int mask = 0;
    #pragma unroll
    for (int i = 0; i < N_SHAFTS; ++i) {
        if (active[i] != 0) mask |= (1 << i);
    }
    return mask;
}

template <int DISCRETE_JUMPS_FLAG>
struct CellJumpAux {
    __device__ __forceinline__ void init_jump_aux() {}
    __device__ __forceinline__ JumpAuxStats* jump_stats_ptr() { return nullptr; }
    __device__ __forceinline__ const JumpAuxStats* jump_stats_ptr() const { return nullptr; }
    __device__ __forceinline__ void write_jump_stats(double*) const {}
};

template <>
struct CellJumpAux<1> {
    JumpAuxStats jump_stats;
    __device__ __host__ __forceinline__ void init_jump_aux() {
        jump_stats.jump_heat_tot = 0.0;
        jump_stats.jump_heat_err = 0.0;
        jump_stats.min_jump_heat = JUMP_POS_INF;
        jump_stats.total_jumps = 0u;
        jump_stats.max_sub_iters = 0;
    }
    __device__ __forceinline__ JumpAuxStats* jump_stats_ptr() { return &jump_stats; }
    __device__ __forceinline__ const JumpAuxStats* jump_stats_ptr() const { return &jump_stats; }
    __device__ __forceinline__ void write_jump_stats(double* dst) const {
        dst[0] = jump_stats.jump_heat_tot;
        dst[1] = jump_stats.min_jump_heat;
        dst[2] = static_cast<double>(jump_stats.total_jumps);
        dst[3] = static_cast<double>(jump_stats.max_sub_iters);
    }
};

template <int SWITCH_RINGS_FLAG>
struct CellSwitchAux {
    __device__ __forceinline__ void init_switch_aux() {}
    __device__ __forceinline__ void init_native_from_body(const SwimmerBody &) {}
    __device__ __host__ __forceinline__ int ring_state_at(int) const { return 0; }
    __device__ __host__ __forceinline__ void set_ring_state(int, int) {}
    __device__ __forceinline__ int native_active_bit(int) const { return 0; }
    __device__ __forceinline__ void fill_chem_cw(
        const SwimmerBody &m, int, int, double* __restrict__ cw_out
    ) const {
        #pragma unroll
        for (int j = 0; j < N_SHAFTS; ++j) cw_out[j] = (m.active[j] != 0) ? 1.0 : 0.0;
    }
    __device__ __forceinline__ ThinningTracker* thinning_ptr() { return nullptr; }
    __device__ __forceinline__ const int8_t* ring_states_ptr() const { return nullptr; }
    __device__ __forceinline__ double* switch_heat_tot_ptr() { return nullptr; }
    __device__ __forceinline__ double* switch_heat_err_ptr() { return nullptr; }
    __device__ __forceinline__ double* switch_dG_tot_ptr() { return nullptr; }
    __device__ __forceinline__ double* switch_dG_err_ptr() { return nullptr; }
    __device__ __forceinline__ void add_switch_heat(double) {}
    __device__ __forceinline__ void add_switch_dG(double) {}
    __device__ __forceinline__ void apply_native_switch(int, bool, int, int, double) {}
    __device__ __forceinline__ void apply_switch_to_body(
        SwimmerBody &, int, bool, int, int, double, double, double*, int*, int
    ) {}
    __device__ __forceinline__ void write_switch_stats(double*) const {}
    __device__ __forceinline__ void write_ring_states(int*) const {}
    __device__ __forceinline__ void write_native_ring_states(const SwimmerBody &, int, int, int*) const {}
};

template <>
struct CellSwitchAux<1> {
    ThinningTracker thinning;
    double switch_heat_tot;
    double switch_heat_err;
    double switch_dG_tot;
    double switch_dG_err;
    int native_active[N_SHAFTS];
    int native_cw;
    uint8_t native_active_mask;
    int8_t ring_states[N_SHAFTS];
    __device__ __forceinline__ void init_switch_aux() {
        thinning.init(0.0);
        switch_heat_tot = 0.0;
        switch_heat_err = 0.0;
        switch_dG_tot = 0.0;
        switch_dG_err = 0.0;
        native_cw = 0;
        native_active_mask = 0u;
        #pragma unroll
        for (int j = 0; j < N_SHAFTS; ++j) {
            native_active[j] = 0;
            ring_states[j] = 0;
        }
    }
    __device__ __forceinline__ void init_native_from_body(const SwimmerBody &m) {
        native_cw = m.cw;
        uint8_t mask = 0u;
        #pragma unroll
        for (int j = 0; j < N_SHAFTS; ++j) {
            native_active[j] = m.active[j];
            if (m.active[j] != 0 && j < 8) {
                mask = static_cast<uint8_t>(mask | static_cast<uint8_t>(1u << j));
            }
        }
        native_active_mask = mask;
    }
    __device__ __host__ __forceinline__ int ring_state_at(int j) const {
        return static_cast<int>(ring_states[j]);
    }
    __device__ __host__ __forceinline__ void set_ring_state(int j, int st) {
        ring_states[j] = static_cast<int8_t>(st);
    }
    __device__ __forceinline__ int native_active_bit(int j) const {
        return (native_active[j] != 0) ? 1 : 0;
    }
    __device__ __forceinline__ void fill_chem_cw(
        const SwimmerBody &m, int policy, int decoupled, double* __restrict__ cw_out
    ) const {
        if (decoupled != 0 && policy == RING_POLICY_IMPOSED_DIRECTION_TAPE) {
            #pragma unroll
            for (int j = 0; j < N_SHAFTS; ++j) cw_out[j] = (native_active[j] != 0) ? 1.0 : 0.0;
        } else {
            #pragma unroll
            for (int j = 0; j < N_SHAFTS; ++j) cw_out[j] = (m.active[j] != 0) ? 1.0 : 0.0;
        }
    }
    __device__ __forceinline__ ThinningTracker* thinning_ptr() { return &thinning; }
    __device__ __forceinline__ const int8_t* ring_states_ptr() const { return ring_states; }
    __device__ __forceinline__ double* switch_heat_tot_ptr() { return &switch_heat_tot; }
    __device__ __forceinline__ double* switch_heat_err_ptr() { return &switch_heat_err; }
    __device__ __forceinline__ double* switch_dG_tot_ptr() { return &switch_dG_tot; }
    __device__ __forceinline__ double* switch_dG_err_ptr() { return &switch_dG_err; }
    __device__ __forceinline__ void add_switch_heat(double dv) {
        plus(switch_heat_tot, switch_heat_err, dv);
    }
    __device__ __forceinline__ void add_switch_dG(double dv) {
        plus(switch_dG_tot, switch_dG_err, dv);
    }
    __device__ __forceinline__ void apply_native_switch(
        int shaft, bool did_sw, int new_st, int token, double native_heat_pJ
    ) {
        apply_native_ring_switch(
            native_active, native_cw, native_active_mask,
            shaft, did_sw, new_st, token, native_heat_pJ,
            switch_heat_tot, switch_heat_err,
            switch_dG_tot, switch_dG_err
        );
    }
    __device__ __forceinline__ void apply_switch_to_body(
        SwimmerBody &m, int shaft, bool did_switch, int new_state, int token,
        double t_now, double trans_heat_pJ,
        double* sw_events_b, int* sw_count_b, int max_sw
    ) {
        apply_ring_switch_to_body(
            m, shaft, did_switch, new_state, token, t_now, trans_heat_pJ,
            switch_heat_tot, switch_heat_err,
            sw_events_b, sw_count_b, max_sw
        );
    }
    __device__ __forceinline__ void write_switch_stats(double* dst) const {
        dst[0] = switch_heat_tot;
        dst[1] = switch_dG_tot;
        dst[2] = static_cast<double>(thinning.thinned_count);
        dst[3] = thinning.max_local_ratio;
        dst[4] = thinning.max_reverse_ratio;
    }
    __device__ __forceinline__ void write_ring_states(int* dst) const {
        #pragma unroll
        for (int j = 0; j < N_SHAFTS; ++j) dst[j] = static_cast<int>(ring_states[j]);
    }
    __device__ __forceinline__ void write_native_ring_states(
        const SwimmerBody &m, int policy, int decoupled, int* dst
    ) const {
        if (decoupled != 0 && policy == RING_POLICY_IMPOSED_DIRECTION_TAPE) {
            #pragma unroll
            for (int j = 0; j < N_SHAFTS; ++j) dst[j] = (native_active[j] != 0) ? 1 : 0;
        } else {
            #pragma unroll
            for (int j = 0; j < N_SHAFTS; ++j) dst[j] = (m.active[j] != 0) ? 1 : 0;
        }
    }
};

template <int STOKES_PIVOT_FLAG>
struct WarpPivotStorage {
    __device__ __forceinline__ PivotPoint* pivot_start_ptr() { return nullptr; }
    __device__ __forceinline__ PivotPoint* pivot_mid_ptr() { return nullptr; }
};

template <>
struct WarpPivotStorage<1> {
    PivotPoint pivot_start;
    PivotPoint pivot_mid;
    __device__ __forceinline__ PivotPoint* pivot_start_ptr() { return &pivot_start; }
    __device__ __forceinline__ PivotPoint* pivot_mid_ptr() { return &pivot_mid; }
};

template <int REFRESH_QUEUE_FLAG>
struct WarpRefreshStorage {
    __device__ __forceinline__ StreamingRefreshQueue* refresh_ptr() { return nullptr; }
    __device__ __forceinline__ const StreamingRefreshQueue* refresh_ptr() const { return nullptr; }
};

template <>
struct WarpRefreshStorage<1> {
    StreamingRefreshQueue refresh_queue;
    __device__ __forceinline__ StreamingRefreshQueue* refresh_ptr() { return &refresh_queue; }
    __device__ __forceinline__ const StreamingRefreshQueue* refresh_ptr() const { return &refresh_queue; }
};

template <typename XArr>
__device__ __forceinline__ bool compute_split_ion_pmf_shift(
    XArr x_mid,
    const double* __restrict__ p_mid,
    double pmf_mid,
    double &shift_out
) {
    if constexpr (ION_READOUT_MODE == ION_READOUT_SPLIT_BOUND_FRACTION &&
                  PMF_TEAM_CLASS >= 0 && PMF_TEAM_CLASS < N_CLASSES &&
                  IDX_PROTON_BOUND >= 0 && IDX_PROTON_FREE >= 0) {
        double pmf_eff = pmf_mid;
        if constexpr (USE_SENSOR_FEEDBACK && IDX_REDOX_OX >= 0 && IDX_REDOX_RED >= 0 &&
                      IDX_PROTON_PORT >= MOL) {
            pmf_eff += 1000.0 * thermal * log(
                (x_mid[IDX_PROTON_BOUND] / x_mid[IDX_PROTON_FREE]) * (rest_h / p_mid[IDX_PROTON_PORT - MOL])
            );
        }
        const double e_ion = logistic((pmf_eff - rest_pmf) * (0.001 * INV_THERMAL));
        const double readout = eval_split_ion_readout(
            e_ion, x_mid[IDX_PROTON_BOUND], x_mid[IDX_PROTON_FREE]
        );
        if (!isfinite(readout)) {
            shift_out = 0.0;
            return false;
        }
        const double ion_gain = FINITE_ENERGY_MODE ? energy_proton_gain : pmf_logit;
        shift_out = ion_gain * readout;
        return isfinite(shift_out);
    } else {
        (void)x_mid; (void)p_mid; (void)pmf_mid;
        shift_out = 0.0;
        return true;
    }
}

// Hook B thread-per-cell physical flux evaluator using 5x5 Stokes-pivot hydrodynamics.
__device__ __noinline__ int eval_flux_pivot_thread(
    const Local &s,
    double g_mM,
    double low_valve,
    const int active[N_SHAFTS],
    const double* __restrict__ shape,
    Rates &out,
    PivotPoint &pt_out,
    double* __restrict__ logs_out,
    double* __restrict__ inv_free_out,
    const double* __restrict__ ref_free,
    const double* __restrict__ ref_logs,
    const double* __restrict__ ref_inv_free,
    int domain_err,
    double dt_pivot = 0.0,
    const double* __restrict__ j_warm = nullptr
) {
    if constexpr (HAS_STOKES_PIVOT == 0) {
        (void)s; (void)g_mM; (void)low_valve; (void)active; (void)shape;
        (void)out; (void)pt_out; (void)logs_out; (void)inv_free_out;
        (void)ref_free; (void)ref_logs; (void)ref_inv_free; (void)domain_err;
        (void)dt_pivot; (void)j_warm;
        return domain_err;
    } else {
        out.zero();
        if (!(s.h > 0.0 && g_mM > 0.0 && isfinite(s.voltage)) || !shape) return domain_err;
        double logs[NS];
        #pragma unroll
        for (int i = 0; i < NS; ++i) {
            if (!(s.free_c[i] > 0.0)) return domain_err;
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

        if (!stokes_pivot_solve(active, drv, s.h, shape, pt_out, dt_pivot, j_warm)) {
            return ERR_PIVOT_SOLVE_FAILED;
        }
        out.shaft = pt_out.shaft_current_mM_s;
        out.speed = pt_out.speed;
        out.work = pt_out.delivered_work_pJ_s;
        out.viscous = pt_out.fluid_viscous_pJ_s;
        out.heat += pt_out.motor_heat_pJ_s;
        out.min_heat = fmin(out.min_heat, pt_out.motor_heat_pJ_s);

        out.cell[POOL_H] += out.shaft + out.leak;
        boundary[POOL_H] += out.shaft + out.leak;
        #pragma unroll
        for (int i = 0; i < NS; ++i) {
            out.boundary += boundary[i] * (c_mu_out[i] + (i == POOL_FIELD ? lg : 0.0)) * gibbs_scale;
        }
        out.field_debit = boundary[POOL_FIELD];
        out.field_work = out.field_debit * (c_mu_out[POOL_FIELD] + lg) * gibbs_scale;
        return (isfinite(out.heat) && isfinite(out.boundary) && isfinite(out.speed)) ? 0 : domain_err;
    }
}

// Hook B warp-parallel physical flux evaluator using 5x5 Stokes-pivot hydrodynamics.
__device__ __noinline__ int eval_flux_pivot_warp(
    int lane,
    WarpFluxScratch &fs,
    const Local &s,
    double g_mM,
    double low_valve,
    const int active[N_SHAFTS],
    const double* __restrict__ shape,
    Rates &out,
    PivotPoint &pt_out,
    double* __restrict__ logs_out,
    double* __restrict__ inv_free_out,
    const double* __restrict__ ref_free,
    const double* __restrict__ ref_logs,
    const double* __restrict__ ref_inv_free,
    int domain_err,
    double dt_pivot = 0.0,
    const double* __restrict__ j_warm = nullptr
) {
    if constexpr (HAS_STOKES_PIVOT == 0) {
        (void)lane; (void)fs; (void)s; (void)g_mM; (void)low_valve;
        (void)active; (void)shape; (void)out; (void)pt_out;
        (void)logs_out; (void)inv_free_out; (void)ref_free;
        (void)ref_logs; (void)ref_inv_free; (void)domain_err; (void)dt_pivot; (void)j_warm;
        return domain_err;
    } else {
        for (int i = lane; i < NS; i += 32) {
            out.cell[i] = 0.0;
            fs.boundary[i] = 0.0;
            fs.logs[i] = 0.0;
        }
        for (int i = lane; i < NR; i += 32) out.cycle[i] = 0.0;
        if (lane == 0) {
            out.shaft = out.speed = out.work = out.viscous = out.heat = out.boundary = out.leak = out.min_heat = 0.0;
            out.field_debit = out.field_work = 0.0;
            fs.ok = (s.h > 0.0 && g_mM > 0.0 && isfinite(s.voltage) && shape != nullptr) ? 1 : 0;
        }
        int pos_ok = 1;
        for (int i = lane; i < NS; i += 32) {
            if (!(s.free_c[i] > 0.0)) pos_ok = 0;
        }
        __syncwarp();
        if (!fs.ok || !__all_sync(0xffffffffu, pos_ok)) return domain_err;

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

        if (lane == 0) {
            out.heat = cyc_heat;
            out.min_heat = cyc_min_q;
            const double drv = log(c_outside[POOL_H] / s.h) - v;
            const double ghk = (fabs(v) < 1.0e-8) ? (1.0 - v * 0.5 + v * v * (1.0 / 12.0)) : (v / expm1(v));
            out.leak = leak_scale * ghk * (c_outside[POOL_H] - s.h * exp(v));
            const double leak_q = out.leak * drv * gibbs_scale;
            out.heat += leak_q;
            out.min_heat = fmin(out.min_heat, leak_q);
            if (!stokes_pivot_solve(active, drv, s.h, shape, pt_out, dt_pivot, j_warm)) {
                fs.ok = -ERR_PIVOT_SOLVE_FAILED;
            } else {
                out.shaft = pt_out.shaft_current_mM_s;
                out.speed = pt_out.speed;
                out.work = pt_out.delivered_work_pJ_s;
                out.viscous = pt_out.fluid_viscous_pJ_s;
                out.heat += pt_out.motor_heat_pJ_s;
                out.min_heat = fmin(out.min_heat, pt_out.motor_heat_pJ_s);
                out.cell[POOL_H] += out.shaft + out.leak;
                fs.boundary[POOL_H] += out.shaft + out.leak;
                fs.ok = 1;
            }
        }
        __syncwarp();
        if (fs.ok <= 0) return (fs.ok < 0) ? (-fs.ok) : domain_err;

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
        return fs.ok ? 0 : domain_err;
    }
}

// Direct Hook A GPU probe kernel (evaluates eval_coupled_activity_all across N query triples)
__global__ void k_probe_coupled_lut(
    int N,
    const double* __restrict__ d_coupled_lut,
    const double* __restrict__ p_in,   // [N, 3]
    double* __restrict__ out,          // [N, 3]
    int* __restrict__ status_out       // [N]
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double p[3] = {p_in[i * 3 + 0], p_in[i * 3 + 1], p_in[i * 3 + 2]};
    double a[3] = {0.0, 0.0, 0.0};
    const bool ok = eval_coupled_activity_all(d_coupled_lut, p, a);
    out[i * 3 + 0] = a[0];
    out[i * 3 + 1] = a[1];
    out[i * 3 + 2] = a[2];
    status_out[i] = ok ? 0 : ERR_LUT_OUT_OF_DOMAIN;
}

// Direct Hook B GPU probe kernel (evaluates stokes_pivot_solve across N mask/state queries)
constexpr int PIVOT_PROBE_COLS = 28;

__global__ void k_probe_stokes_pivot(
    int N,
    const int* __restrict__ masks_in,      // [N]
    const double* __restrict__ drv_in,     // [N]
    const double* __restrict__ free_h_in,  // [N]
    const double* __restrict__ shape_in,   // [N, 2]
    double* __restrict__ out,              // [N, 28]
    int* __restrict__ status_out           // [N]
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    double* dst = out + static_cast<size_t>(i) * PIVOT_PROBE_COLS;
    if constexpr (HAS_STOKES_PIVOT == 0) {
        (void)masks_in; (void)drv_in; (void)free_h_in; (void)shape_in;
        for (int k = 0; k < PIVOT_PROBE_COLS; ++k) dst[k] = 0.0;
        status_out[i] = ERR_PIVOT_SOLVE_FAILED;
        return;
    } else {
        const int mask = masks_in[i];
        int active[5];
        #pragma unroll
        for (int s = 0; s < 5; ++s) active[s] = ((mask >> s) & 1) ? 1 : 0;
        const double shape[2] = {shape_in[i * 2 + 0], shape_in[i * 2 + 1]};
        PivotPoint pt{};
        const bool ok = (mask >= 0 && mask < 32) &&
            stokes_pivot_solve(active, drv_in[i], free_h_in[i], shape, pt);
        if (!ok) {
            for (int k = 0; k < PIVOT_PROBE_COLS; ++k) dst[k] = 0.0;
            status_out[i] = ERR_PIVOT_SOLVE_FAILED;
            return;
        }
        #pragma unroll
        for (int s = 0; s < 5; ++s) dst[s] = pt.j[s];
        dst[5] = pt.speed;
        dst[6] = pt.spin;
        dst[7] = pt.rate_perp[0];
        dst[8] = pt.rate_perp[1];
        #pragma unroll
        for (int s = 0; s < 5; ++s) dst[9 + s] = pt.abs_omega[s];
        #pragma unroll
        for (int s = 0; s < 5; ++s) dst[14 + s] = pt.rel_omega[s];
        dst[19] = pt.shaft_current_mM_s;
        dst[20] = pt.delivered_work_pJ_s;
        dst[21] = pt.motor_heat_pJ_s;
        dst[22] = pt.fluid_viscous_pJ_s;
        dst[23] = pt.hinge_heat_pJ_s;
        dst[24] = pt.storage_pJ;
        dst[25] = pt.shape_target[0];
        dst[26] = pt.shape_target[1];
        dst[27] = pt.max_residual;
        status_out[i] = 0;
    }
}

// Direct Hook D GPU probe kernels (StreamingRefreshQueue & eval_reversible_mark_switch)
__global__ void k_probe_refresh_queue(
    int n_events,
    uint64_t key64,
    uint64_t salt,
    double* __restrict__ times_out,
    int* __restrict__ streams_out,
    double* __restrict__ draws_out,
    uint32_t* __restrict__ ords_out,
    int* __restrict__ status_out
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if constexpr (HAS_ACTIVE_REFRESH_QUEUE == 0) {
        (void)n_events; (void)key64; (void)salt;
        (void)times_out; (void)streams_out; (void)draws_out; (void)ords_out;
        *status_out = ERR_SUPPORT_BOUND_VIOLATION;
        return;
    } else {
        StreamingRefreshQueue q{};
        if (!q.init(
                key64, N_SHAFTS, REFRESH_STREAMS_PER_SHAFT, c_inv_refresh_rate,
                REFRESH_PRNG_CH_BASE, salt)) {
            *status_out = ERR_SUPPORT_BOUND_VIOLATION;
            return;
        }
        for (int i = 0; i < n_events; ++i) {
            double t_ev = INF_D, u_ev = 0.0;
            int s_ev = -1;
            uint32_t o_ev = 0u;
            if (!q.pop_next(
                    key64, REFRESH_STREAMS_PER_SHAFT, c_inv_refresh_rate,
                    REFRESH_PRNG_CH_BASE, t_ev, s_ev, u_ev, o_ev, salt)) {
                *status_out = ERR_THINNED_TIME_NONMONOTONIC;
                return;
            }
            times_out[i] = t_ev;
            streams_out[i] = s_ev;
            draws_out[i] = u_ev;
            ords_out[i] = o_ev;
        }
        *status_out = 0;
    }
}

__global__ void k_probe_switch_rings(
    int N,
    const double* __restrict__ d_switch_rate,
    const double* __restrict__ d_switch_log,
    const int* __restrict__ shaft_in,
    const int* __restrict__ nsites_in,
    const int* __restrict__ state_in,
    const int* __restrict__ token_in,
    const double* __restrict__ draw_in,
    double entry_bound,
    double exit_bound,
    int* __restrict__ did_switch_out,
    int* __restrict__ new_state_out,
    int32_t* __restrict__ rec_dir_out,
    double* __restrict__ heat_out,
    int* __restrict__ status_out
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    if constexpr (HAS_SWITCH_RINGS == 0) {
        (void)d_switch_rate; (void)d_switch_log;
        (void)shaft_in; (void)nsites_in; (void)state_in;
        (void)token_in; (void)draw_in; (void)entry_bound; (void)exit_bound;
        did_switch_out[i] = 0;
        new_state_out[i] = state_in[i];
        rec_dir_out[i] = 0;
        heat_out[i] = 0.0;
        status_out[i] = RING_ERR_RATE_BOUND_VIOLATION;
        return;
    } else {
        bool did_sw = false;
        int new_st = state_in[i];
        int32_t rec_tok = 0;
        double heat = 0.0;
        int err_c = 0;
        bool ok = false;
        if constexpr (ring_cfg::SWITCH_TABLE_MODE == RING_SWITCH_TABLE_CONFORMATIONAL) {
            const int raw_st = state_in[i];
            const int dir_bit = (raw_st >= 0 && raw_st <= 3) ? (raw_st & 1) : raw_st;
            const int conf_s = (raw_st >= 0 && raw_st <= 3) ? ((raw_st >> 1) & 1) : -1;
            ok = eval_reversible_mark_switch(
                d_switch_rate, d_switch_log,
                shaft_in[i], nsites_in[i], MAX_RING_SITES, dir_bit,
                token_in[i], draw_in[i], entry_bound, exit_bound,
                did_sw, new_st, rec_tok, heat, err_c, kb_pJ, conf_s
            );
        } else {
            ok = eval_reversible_mark_switch(
                d_switch_rate, d_switch_log,
                shaft_in[i], nsites_in[i], MAX_RING_SITES, state_in[i],
                token_in[i], draw_in[i], entry_bound, exit_bound,
                did_sw, new_st, rec_tok, heat, err_c, kb_pJ
            );
        }
        did_switch_out[i] = did_sw ? 1 : 0;
        new_state_out[i] = new_st;
        rec_dir_out[i] = rec_tok;
        heat_out[i] = heat;
        status_out[i] = ok ? 0 : err_c;
    }
}

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", int(_e),          \
                    cudaGetErrorString(_e), __FILE__, __LINE__);               \
            return -1000 - int(_e);                                            \
        }                                                                      \
    } while (0)

// RAII owner for all CUDA allocations, streams, events, and graphs in an entrypoint.
struct CudaResources {
    std::vector<void*> allocs;
    std::vector<cudaEvent_t> events;
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    bool capturing = false;

    template <typename T>
    cudaError_t malloc_dev(T*& ptr, size_t count) {
        if (count == 0) {
            ptr = nullptr;
            return cudaSuccess;
        }
        cudaError_t rc = cudaMalloc(&ptr, count * sizeof(T));
        if (rc == cudaSuccess) {
            allocs.push_back(ptr);
        } else {
            ptr = nullptr;
        }
        return rc;
    }

    cudaError_t create_stream() {
        return cudaStreamCreate(&stream);
    }

    cudaError_t create_event(cudaEvent_t& ev) {
        ev = nullptr;
        cudaError_t rc = cudaEventCreate(&ev);
        if (rc == cudaSuccess) events.push_back(ev);
        return rc;
    }

    ~CudaResources() {
        if (capturing && stream) {
            cudaGraph_t abandoned = nullptr;
            cudaStreamEndCapture(stream, &abandoned);
            if (abandoned) cudaGraphDestroy(abandoned);
            capturing = false;
        }
        if (graph_exec) cudaGraphExecDestroy(graph_exec);
        if (graph) cudaGraphDestroy(graph);
        for (cudaEvent_t ev : events) cudaEventDestroy(ev);
        if (stream) cudaStreamDestroy(stream);
        for (void* p : allocs) cudaFree(p);
    }
};

// ============================================================================
// On-GPU Philox-4x32-10 tape generation kernels
// ============================================================================

struct MarkRow {
    double v[7];
};

__device__ __forceinline__ bool mark_less(const MarkRow &a, const MarkRow &b) {
    if (a.v[0] != b.v[0]) return a.v[0] < b.v[0];
    if (a.v[1] != b.v[1]) return a.v[1] < b.v[1];
    return a.v[2] < b.v[2];
}

__device__ __noinline__ void heapsort_marks(MarkRow* arr, int n) {
    if (n <= 1) return;
    auto sift_down = [&](int start, int end) {
        int root = start;
        while (true) {
            int child = 2 * root + 1;
            if (child >= end) break;
            if (child + 1 < end && mark_less(arr[child], arr[child + 1])) child++;
            if (mark_less(arr[root], arr[child])) {
                MarkRow tmp = arr[root];
                arr[root] = arr[child];
                arr[child] = tmp;
                root = child;
            } else {
                break;
            }
        }
    };
    for (int start = (n - 2) / 2; start >= 0; --start) sift_down(start, n);
    for (int end = n - 1; end > 0; --end) {
        MarkRow tmp = arr[end];
        arr[end] = arr[0];
        arr[0] = tmp;
        sift_down(0, end);
    }
}

__global__ void k_philox_count_and_streams(
    int B,
    int n_issues,
    double horizon,
    PhiloxTapeParams tp,
    const uint64_t* __restrict__ keys,
    double* __restrict__ headings_out,   // [B, 3]
    double* __restrict__ kicks_out,      // [B, n_issues]
    double* __restrict__ noise_out,      // [B, n_issues + 1]
    int* __restrict__ mark_counts_out    // [B]
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const uint64_t key64 = keys[b];
    const uint32_t k0 = static_cast<uint32_t>(key64 & 0xFFFFFFFFull);
    const uint32_t k1 = static_cast<uint32_t>(key64 >> 32);

    // Stream 0: isotropic unit heading
    {
        const Philox4 r = philox4x32_10(0u, 0u, 0u, 0u, k0, k1);
        const double hz = 2.0 * philox_u01(r.v[0], r.v[1]) - 1.0;
        const double rad = sqrt(fmax(0.0, 1.0 - hz * hz));
        double sn, cs;
        sincos(TWO_PI_D * philox_u01(r.v[2], r.v[3]), &sn, &cs);
        headings_out[b * 3 + 0] = rad * cs;
        headings_out[b * 3 + 1] = rad * sn;
        headings_out[b * 3 + 2] = hz;
    }

    // Stream 1: rotational diffusion kick azimuths
    double* kb = kicks_out + static_cast<size_t>(b) * n_issues;
    for (int i = 0; i < n_issues; ++i) {
        const Philox4 r = philox4x32_10(static_cast<uint32_t>(i), 0u, 0u, 1u, k0, k1);
        kb[i] = TWO_PI_D * philox_u01(r.v[0], r.v[1]);
    }

    // Stream 2: issue-clock OU / Gaussian fluctuations
    double* nb = noise_out + static_cast<size_t>(b) * (n_issues + 1);
    if (tp.noise_sigma == 0.0) {
        for (int i = 0; i <= n_issues; ++i) nb[i] = 0.0;
    } else {
        const double rho = (tp.noise_tau_s > 0.0) ? exp(-tp.issue_dt_s / tp.noise_tau_s) : 0.0;
        const double innov = tp.noise_sigma * sqrt(fmax(0.0, 1.0 - rho * rho));
        double prev = 0.0;
        for (int i = 0; i <= n_issues; ++i) {
            const Philox4 r = philox4x32_10(static_cast<uint32_t>(i), 0u, 0u, 2u, k0, k1);
            const double u1 = philox_u01(r.v[0], r.v[1]);
            const double u2 = philox_u01(r.v[2], r.v[3]);
            const double z = sqrt(-2.0 * log(u1)) * cos(TWO_PI_D * u2);
            prev = (i == 0) ? (tp.noise_sigma * z) : (rho * prev + innov * z);
            nb[i] = prev;
        }
    }

    // Stream 3: count Poisson marks across all N_SHAFTS (fail closed with -1 on overflow)
    int cnt = 0;
    bool overflowed = false;
    const bool reversible_exits = (tp.exit_bound_rate_s > 0.0);
    if (tp.bound_rate_s > 0.0) {
        const double inv_rate = 1.0 / tp.bound_rate_s;
        for (int s = 0; s < N_SHAFTS; ++s) {
            double t_cur = 0.0;
            bool reached_horizon = false;
            for (int step = 0; step < tp.max_marks_per_shaft; ++step) {
                const Philox4 p = philox4x32_10(static_cast<uint32_t>(step), static_cast<uint32_t>(s), 0u, 3u, k0, k1);
                t_cur += -log(philox_u01(p.v[0], p.v[1])) * inv_rate;
                if (!(t_cur < horizon)) {
                    reached_horizon = true;
                    break;
                }
                cnt += 1;
                if (!reversible_exits) {
                    const Philox4 q = philox4x32_10(static_cast<uint32_t>(step), static_cast<uint32_t>(s), 1u, 3u, k0, k1);
                    const double dur = fmax(1.0e-4, -log(philox_u01(q.v[0], q.v[1])) * tp.mean_cw_duration_s);
                    if (t_cur + dur < horizon) cnt += 1;
                }
            }
            if (!reached_horizon) {
                overflowed = true;
                break;
            }
        }
    }
    if (!overflowed && reversible_exits) {
        const double inv_exit = 1.0 / tp.exit_bound_rate_s;
        for (int s = 0; s < N_SHAFTS; ++s) {
            double t_ex = 0.0;
            bool reached_exit = false;
            for (int step = 0; step < tp.max_marks_per_shaft; ++step) {
                const Philox4 pe = philox4x32_10(static_cast<uint32_t>(step), static_cast<uint32_t>(s), 3u, 3u, k0, k1);
                t_ex += -log(philox_u01(pe.v[0], pe.v[1])) * inv_exit;
                if (!(t_ex < horizon)) {
                    reached_exit = true;
                    break;
                }
                cnt += 1;
            }
            if (!reached_exit) {
                overflowed = true;
                break;
            }
        }
    }
    mark_counts_out[b] = overflowed ? -1 : cnt;
}

__global__ void k_philox_fill_marks(
    int B,
    double horizon,
    PhiloxTapeParams tp,
    const uint64_t* __restrict__ keys,
    const int* __restrict__ mark_offsets,
    double* __restrict__ marks_out       // [total_marks, 7]
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const int beg = mark_offsets[b];
    const int cnt = mark_offsets[b + 1] - beg;
    const bool reversible_exits = (tp.exit_bound_rate_s > 0.0);
    if (cnt <= 0 || (tp.bound_rate_s <= 0.0 && !reversible_exits)) return;

    const uint64_t key64 = keys[b];
    const uint32_t k0 = static_cast<uint32_t>(key64 & 0xFFFFFFFFull);
    const uint32_t k1 = static_cast<uint32_t>(key64 >> 32);

    MarkRow* rows = reinterpret_cast<MarkRow*>(marks_out + static_cast<size_t>(beg) * EVENT_COLUMNS);
    int pos = 0;
    if (tp.bound_rate_s > 0.0) {
        const double inv_rate = 1.0 / tp.bound_rate_s;
        for (int s = 0; s < N_SHAFTS; ++s) {
            double t_cur = 0.0;
            int token = 1;
            for (int step = 0; step < tp.max_marks_per_shaft; ++step) {
                const Philox4 p = philox4x32_10(static_cast<uint32_t>(step), static_cast<uint32_t>(s), 0u, 3u, k0, k1);
                const Philox4 q = philox4x32_10(static_cast<uint32_t>(step), static_cast<uint32_t>(s), 1u, 3u, k0, k1);
                t_cur += -log(philox_u01(p.v[0], p.v[1])) * inv_rate;
                if (!(t_cur < horizon)) break;
                const double u_draw = philox_u01(p.v[2], p.v[3]);
                const double dur = fmax(1.0e-4, -log(philox_u01(q.v[0], q.v[1])) * tp.mean_cw_duration_s);
                const double u_ang = philox_u01(q.v[2], q.v[3]);
                const Philox4 w = philox4x32_10(static_cast<uint32_t>(step), static_cast<uint32_t>(s), 2u, 3u, k0, k1);
                const double u_az = philox_u01(w.v[0], w.v[1]);
                const double ang = fmin(PI_D - 1.0e-3, fmax(0.05, tp.mean_turn_angle_rad + tp.turn_angle_spread_rad * (2.0 * u_ang - 1.0)));
                const double az = TWO_PI_D * u_az;
                rows[pos++] = MarkRow{{t_cur, double(s), double(token), u_draw, dur, ang, az}};
                if (!reversible_exits) {
                    const double t_exit = t_cur + dur;
                    if (t_exit < horizon) {
                        rows[pos++] = MarkRow{{t_exit, double(s), double(-token), 0.0, 0.0, 0.0, 0.0}};
                    }
                }
                token++;
            }
        }
    }
    if (reversible_exits) {
        const double inv_exit = 1.0 / tp.exit_bound_rate_s;
        for (int s = 0; s < N_SHAFTS; ++s) {
            double t_ex = 0.0;
            int ex_tok = 1;
            for (int step = 0; step < tp.max_marks_per_shaft; ++step) {
                const Philox4 pe = philox4x32_10(static_cast<uint32_t>(step), static_cast<uint32_t>(s), 3u, 3u, k0, k1);
                t_ex += -log(philox_u01(pe.v[0], pe.v[1])) * inv_exit;
                if (!(t_ex < horizon)) break;
                const double u_ex = philox_u01(pe.v[2], pe.v[3]);
                rows[pos++] = MarkRow{{t_ex, double(s), double(-ex_tok), u_ex, 0.0, 0.0, 0.0}};
                ex_tok++;
            }
        }
    }
    heapsort_marks(rows, pos);
}

// ============================================================================
// Single-step batched RHS kernels (thread-per-cell & warp-per-cell)
// ============================================================================

__global__ void k_rhs_thread(
    int B,
    const double* __restrict__ x_in,      // [B, MOL]
    const double* __restrict__ delta_in,  // [B, NS]
    const double* __restrict__ g_in,      // [B] (uM)
    const double* __restrict__ dir_in,    // [B, N_SHAFTS]
    const double* __restrict__ noise_in,  // [B]
    const double* __restrict__ d_coupled_lut,
    double* __restrict__ d_scratch,       // [B, NV]
    double* __restrict__ out_deriv,       // [B, MOL + NS]
    double* __restrict__ out_rates,       // [B, CHANNELS + NR]
    double* __restrict__ out_extras,      // [B, 13]
    int* __restrict__ status_out          // [B]
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const double* x = x_in + static_cast<size_t>(b) * MOL;
    const double* delta = delta_in + static_cast<size_t>(b) * NS;
    const double* dir = dir_in + static_cast<size_t>(b) * N_SHAFTS;
    const double g_mM = g_in[b] * 0.001;
    const double noise = noise_in[b];

    Local initial;
    initial.init(delta, compiled_chemical_charge(x));

    Rates phys;
    if constexpr (HAS_STOKES_PIVOT != 0) {
        int active[N_SHAFTS];
        #pragma unroll
        for (int i = 0; i < N_SHAFTS; ++i) active[i] = (dir[i] != 0.0) ? 1 : 0;
        const double shape0[2] = {0.0, 0.0};
        PivotPoint pt{};
        const int fl_rc = eval_flux_pivot_thread(
            initial, g_mM, 0.5, active, shape0, phys, pt,
            nullptr, nullptr, nullptr, nullptr, nullptr, 1
        );
        if (fl_rc != 0) {
            status_out[b] = fl_rc;
            return;
        }
    } else {
        int cw_cnt = 0;
        #pragma unroll
        for (int i = 0; i < N_SHAFTS; ++i) cw_cnt += static_cast<int>(dir[i]);
        if (!eval_flux(initial, g_mM, 0.5, cw_cnt, phys)) {
            status_out[b] = 1;
            return;
        }
    }

    double p[BND];
    fill_ports(initial, g_mM, p);
    double* d = d_scratch + static_cast<size_t>(b) * NV;
    double* orates = out_rates + static_cast<size_t>(b) * (CHANNELS + NR);
    double stim = 0.0, heat = 0.0, work = 0.0;
    int deriv_err = 2;
    const int32_t* init_cp = (HAS_DISCRETE_JUMPS && jump_cfg::REMAINDER_MODE == 1)
        ? c_jump_init_copies : nullptr;
    if (!eval_derivative_thread<1, true, false>(
            x, p, initial.drive(), initial.redox_fraction(), dir, noise, d, orates,
            stim, heat, work, nullptr, 0, 0, 0.0, static_cast<const double*>(nullptr),
            static_cast<const double*>(nullptr), nullptr, d_coupled_lut, &deriv_err, init_cp)) {
        status_out[b] = deriv_err;
        return;
    }

    double* od = out_deriv + static_cast<size_t>(b) * (MOL + NS);
    for (int i = 0; i < MOL; ++i) od[i] = d[i];
    #pragma unroll
    for (int i = 0; i < BND; ++i) {
        if (!c_port_external[i]) phys.cell[c_port_map[i]] += 0.001 * d[MOL + i];
    }
    #pragma unroll
    for (int i = 0; i < NS; ++i) od[MOL + i] = phys.cell[i];
    #pragma unroll
    for (int i = 0; i < NR; ++i) orates[CHANNELS + i] = phys.cycle[i];

    double* oe = out_extras + static_cast<size_t>(b) * 13;
    oe[0] = stim;
    oe[1] = initial.voltage;
    oe[2] = initial.ph();
    oe[3] = initial.drive();
    oe[4] = initial.redox_fraction();
    oe[5] = heat;
    oe[6] = work;
    oe[7] = phys.heat;
    oe[8] = phys.boundary;
    oe[9] = phys.work;
    oe[10] = phys.viscous;
    oe[11] = phys.leak;
    oe[12] = phys.shaft;
    status_out[b] = 0;
}

constexpr int RHS_WARPS_PER_BLOCK = 4;

__global__ void k_rhs_warp(
    int B,
    const double* __restrict__ x_in,
    const double* __restrict__ delta_in,
    const double* __restrict__ g_in,
    const double* __restrict__ dir_in,
    const double* __restrict__ noise_in,
    const double* __restrict__ d_coupled_lut,
    double* __restrict__ out_deriv,
    double* __restrict__ out_rates,
    double* __restrict__ out_extras,
    int* __restrict__ status_out
) {
    __shared__ WarpChemSmem sm_block[RHS_WARPS_PER_BLOCK];
    __shared__ WarpFluxScratch sm_flux[RHS_WARPS_PER_BLOCK];
    __shared__ double sm_p[RHS_WARPS_PER_BLOCK][BND];
    __shared__ Local sm_local[RHS_WARPS_PER_BLOCK];
    __shared__ Rates sm_phys[RHS_WARPS_PER_BLOCK];
    __shared__ int sm_cw[RHS_WARPS_PER_BLOCK];
    __shared__ int sm_active[RHS_WARPS_PER_BLOCK][N_SHAFTS];
    __shared__ PivotPoint sm_pt[HAS_STOKES_PIVOT ? RHS_WARPS_PER_BLOCK : 1];

    const int warp_local = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * RHS_WARPS_PER_BLOCK + warp_local;
    if (b >= B) return;

    const double* x = x_in + static_cast<size_t>(b) * MOL;
    const double* delta = delta_in + static_cast<size_t>(b) * NS;
    const double* dir = dir_in + static_cast<size_t>(b) * N_SHAFTS;
    const double g_mM = g_in[b] * 0.001;
    const double noise = noise_in[b];

    const double q_chem = compiled_chemical_charge_warp(lane, x);
    if (lane == 0) {
        sm_local[warp_local].init(delta, q_chem);
        int cw_cnt = 0;
        #pragma unroll
        for (int i = 0; i < N_SHAFTS; ++i) {
            cw_cnt += static_cast<int>(dir[i]);
            sm_active[warp_local][i] = (dir[i] != 0.0) ? 1 : 0;
        }
        sm_cw[warp_local] = cw_cnt;
        fill_ports(sm_local[warp_local], g_mM, sm_p[warp_local]);
    }
    __syncwarp();

    if constexpr (HAS_STOKES_PIVOT != 0) {
        const double shape0[2] = {0.0, 0.0};
        const int fl_rc = eval_flux_pivot_warp(
            lane, sm_flux[warp_local], sm_local[warp_local], g_mM, 0.5,
            sm_active[warp_local], shape0, sm_phys[warp_local], sm_pt[warp_local],
            nullptr, nullptr, nullptr, nullptr, nullptr, 1
        );
        if (fl_rc != 0) {
            if (lane == 0) status_out[b] = fl_rc;
            return;
        }
    } else {
        (void)sm_pt;
        double j0 = 0.0, j1 = 0.0;
        int cw_c = -1;
        if (!eval_flux_warp(lane, sm_flux[warp_local], sm_local[warp_local], g_mM, 0.5, sm_cw[warp_local],
                            sm_phys[warp_local], j0, j1, cw_c)) {
            if (lane == 0) status_out[b] = 1;
            return;
        }
    }

    WarpChemSmem &sm = sm_block[warp_local];
    double* orates = out_rates + static_cast<size_t>(b) * (CHANNELS + NR);
    const double drv = sm_local[warp_local].drive();
    const double qf = sm_local[warp_local].redox_fraction();
    int deriv_err = 2;
    const int32_t* init_cp = (HAS_DISCRETE_JUMPS && jump_cfg::REMAINDER_MODE == 1)
        ? c_jump_init_copies : nullptr;
    if (!eval_derivative_warp<1, true, false>(
            lane, sm, x, sm_p[warp_local], drv, qf, dir, noise, orates,
            nullptr, 0, 0, 0.0, nullptr, nullptr, nullptr, d_coupled_lut, &deriv_err, init_cp)) {
        if (lane == 0) status_out[b] = (sm.ok < 0) ? (-sm.ok) : deriv_err;
        return;
    }

    double* od = out_deriv + static_cast<size_t>(b) * (MOL + NS);
    for (int i = lane; i < MOL; i += 32) od[i] = sm.d[i];
    if (lane == 0) {
        Rates &phys = sm_phys[warp_local];
        #pragma unroll
        for (int i = 0; i < BND; ++i) {
            if (!c_port_external[i]) phys.cell[c_port_map[i]] += 0.001 * sm.d[MOL + i];
        }
        #pragma unroll
        for (int i = 0; i < NS; ++i) od[MOL + i] = phys.cell[i];
        #pragma unroll
        for (int i = 0; i < NR; ++i) orates[CHANNELS + i] = phys.cycle[i];
        double* oe = out_extras + static_cast<size_t>(b) * 13;
        oe[0] = sm.stimulus;
        oe[1] = sm_local[warp_local].voltage;
        oe[2] = sm_local[warp_local].ph();
        oe[3] = drv;
        oe[4] = qf;
        oe[5] = sm.heat;
        oe[6] = sm.work;
        oe[7] = phys.heat;
        oe[8] = phys.boundary;
        oe[9] = phys.work;
        oe[10] = phys.viscous;
        oe[11] = phys.leak;
        oe[12] = phys.shaft;
        status_out[b] = 0;
    }
}

// ============================================================================
// Multi-step Batched Swimmer State & Kernels
// ============================================================================

struct CellAux : CellPivotAux<HAS_STOKES_PIVOT>, CellJumpAux<HAS_DISCRETE_JUMPS>, CellSwitchAux<HAS_SWITCH_RINGS> {
    SwimmerBody m;
    double g;
    double bath_g;
    double fluctuation;
    double body_mid, body_mid_e;
    double signal_mid, signal_mid_e;
    double lowest_channel_heat;
    double shaft_j0, shaft_j1;
    int shaft_cw;
    int mark;
    int tick;
    int sign;
    int policy;       // 0=closed_loop, 1=fixed_baseline, 2=imposed, 3=chebyshev, 4=reversible_switch, 5=direction_tape
    int table_idx;    // for chebyshev lookup
    int has_levels;   // 1 if prescribed bath levels array supplied
    int err_code;
    double post_switch_until_s; // WS-3E post-switch local sub-stepping window horizon (-1.0 inactive)
};

struct WarpCellCold;

struct DeviceBatch {
    int B;
    WorldFieldParams world;
    const double* worlds_arr;   // [B * 10] per-cell world overrides or nullptr (WS-3E)
    double proposal_bound_rate_s;
    // Coalesced SoA hot state [dim * B]
    double* x;          // [MOL * B]
    double* xc;         // [MOL * B]
    double* log_x;      // [MOL * B]
    double* inv_x;      // [MOL * B]
    double* pred;       // [MOL * B] (thread-mode scratch, nullable in warp mode)
    double* d_buf;      // [NV * B]  (thread-mode scratch, nullable in warp mode)
    double* delta;      // [NS * B]
    double* dc;         // [NS * B]
    double* ext;        // [NR * B]
    double* ec;         // [NR * B]
    double* reactions;  // [CHANNELS * B] (nullable if !track_extents)
    double* rc;         // [CHANNELS * B] (nullable if !track_extents)
    double* v;          // [view_COUNT * B]
    double* err;        // [view_COUNT * B]
    double* cmd;        // [N_SHAFTS * B]
    double* prop0;      // [N_SHAFTS * B]
    CellAux* aux;       // [B]

    // Immutable per-trajectory inputs
    const double* marks;       // [total_marks * 7]
    const int* mark_offsets;   // [B + 1]
    const double* kicks;       // [B * n_kicks]
    const double* noise;       // [B * (n_kicks + 1)]
    const double* imposed;     // [B * (n_issues + 1) * N_SHAFTS] or nullptr
    const double* levels;      // [B * n_frames] or nullptr
    int n_kicks;
    int n_issues;
    int n_frames;

    // Optional 16-knot Chebyshev lookup tables
    const double* n_grid;      // [16]
    const double* n_nodes;     // [16]
    const double* n_weights;   // [6]
    const double* n_data;      // [n_tables * 16 * (n_issues + 1) * N_SHAFTS]
    const double* n_values;    // [n_tables * 16 * (n_issues + 1) * N_SHAFTS]
    const uint8_t* n_same;     // [n_tables * (n_issues + 1) * N_SHAFTS]
    double n_upper;

    // Outputs
    double* events_out;        // [total_marks * event_COUNT]
    double* proposed_out;      // [B * (n_issues + 1) * N_SHAFTS]
    double* applied_out;       // [B * (n_issues + 1) * N_SHAFTS]
    double* frames_view;       // [B * (n_frames + 1) * view_COUNT] or nullptr
    double* frames_low;        // [B * (n_frames + 1)]
    double* frames_delta;      // [B * (n_frames + 1) * NS] or nullptr
    double* frames_x;          // [B * (n_frames + 1) * MOL] or nullptr
    double* frames_cycles;     // [B * (n_frames + 1) * NR] or nullptr
    double* frames_extents;    // [B * (n_frames + 1) * CHANNELS] or nullptr
    double* final_view;        // [B * view_COUNT]
    double* final_delta;       // [B * NS]
    double* final_x;           // [B * MOL]
    double* final_cycles;      // [B * NR]
    double* final_extents;     // [B * CHANNELS] or nullptr
    double* final_heat;        // [B * 3]
    double* final_low;         // [B]
    int record_frames;         // 0=compact/viz, 1=full forensic frames

    // Optional compact decimated viz telemetry & discrete motor-switch events
    int viz_stride;            // 0=off, >0=record frame f when f % viz_stride == 0
    int n_viz_frames;          // (n_frames / viz_stride) + 1 when viz_stride > 0
    int n_viz_channels;
    const int* viz_col_ids;    // [n_viz_channels]
    double* viz_frames;        // [B * n_viz_frames * n_viz_channels] or nullptr
    int max_switch_events;
    double* switch_events_out; // [B * max_switch_events * 4] or nullptr
    int* switch_counts_out;    // [B] or nullptr

    // Statically-gated unwrapped rotor phases + body counter-roll (allocated only if ACCUM_PHASES)
    double* rotor_phase;        // [(N_SHAFTS + 1) * B] SoA or nullptr
    double* rotor_phase_e;      // [(N_SHAFTS + 1) * B] SoA or nullptr
    double* final_rotor_phases; // [B * (N_SHAFTS + 1)] or nullptr

    // Hook A: persistent read-only device LUT pointer (L2-cached via __ldg)
    const double* coupled_lut;

    // Hook B: final pivot aux [B, 4]: {shape0, shape1, elastic_storage_pJ, hinge_heat_pJ}
    double* final_pivot_aux;

    // Hook C: per-cell PRNG keys, discrete-jump state, RK3 scratch & bounded forensic log
    const uint64_t* cell_keys;
    double* jump_remaining;     // Thread: [N_JUMP_CHANNELS * B] SoA; Warp: [B * N_JUMP_CHANNELS] coalesced
    double* jump_rate;          // Warp: [B * N_JUMP_CHANNELS] coalesced or nullptr
    uint32_t* jump_fired;       // Thread: [N_JUMP_CHANNELS * B] SoA; Warp: [B * N_JUMP_CHANNELS] coalesced
    int32_t* jump_copies;       // [N_JUMP_SPECIES * B] SoA or nullptr
    double* jump_rem_conc;      // [N_JUMP_SPECIES * B] SoA or nullptr
    double* d_a_buf;            // Thread RK3 stage-A scratch [NV * B] or nullptr
    double* d_b_buf;            // Thread RK3 stage-B scratch [NV * B] or nullptr
    double* rk3_net_a;          // RK3 extent scratch [B * CHANNELS] or nullptr
    double* rk3_net_b;          // RK3 extent scratch [B * CHANNELS] or nullptr
    int32_t* final_jump_copies; // [B * N_JUMP_SPECIES] or nullptr
    int max_jump_log;
    double* jump_log_out;       // [B * max_jump_log * 2] or nullptr
    int* jump_log_counts;       // [B] or nullptr
    int* jump_log_overflow;     // [B] or nullptr
    double* final_jump_stats;   // [B * 4] or nullptr

    // Hook D: switch rings, reversible mark-switch, imposed direction tape, refresh queue & thinning
    double exit_bound_rate_s;
    const double* ring_weight_table;     // persistent read-only global (__ldg) or nullptr
    const double* switch_rate_table;     // persistent read-only global (__ldg) or nullptr
    const double* switch_log_table;      // persistent read-only global (__ldg) or nullptr
    const int32_t* direction_tape_in;    // [total_marks] or nullptr
    int32_t* direction_tape_out;         // [total_marks] or nullptr
    StreamingRefreshQueue* refresh_queues; // [B] when HAS_ACTIVE_REFRESH_QUEUE else nullptr
    int max_thinned_log;
    double* thinned_log_out;             // [B * max_thinned_log * 3] or nullptr
    uint32_t* thinned_log_counts;        // [B] or nullptr
    int* thinned_log_overflow;           // [B] or nullptr
    double* final_switch_stats;          // [B * 5] or nullptr
    int* final_ring_states;              // [B * N_SHAFTS] or nullptr
    int decoupled_native_ring;           // 1 => IMPOSED_DIRECTION_TAPE decouples chemical vs mechanical ring

    // WS-3A L2-resident cold warp state [B] (allocated only in warp mode)
    WarpCellCold* warp_cold;

    // WS-3E adaptive initial-exchange & post-switch local sub-stepping controls
    int launch_double_first_exchange;
    int post_switch_substep_factor;
    double post_switch_window_s;

    // Stage 5 Wave 2B: exchange-Hz bath tape, exchange bath recording, decoupled native outputs,
    // and zero-SMEM sparse sample_frames snapshots
    const double* bath_tape;             // [B * bath_tape_len] or nullptr
    int bath_tape_start;                 // inclusive exchange index
    int bath_tape_end;                   // exclusive exchange index
    int bath_tape_len;                   // bath_tape_end - bath_tape_start
    int n_total_exch;                    // total exchange intervals across n_frames
    double* exch_bath_out;               // [B * (n_total_exch + 1)] or nullptr
    int32_t* native_direction_tape_out;  // [total_marks] or nullptr
    int* final_native_ring_states;       // [B * N_SHAFTS] or nullptr
    int n_sample_frames;                 // S >= 0
    const int* sample_frame_to_slot;     // [n_frames + 1] -> slot in [0, S) or -1
    double* sample_view;                 // [B * S * view_COUNT] or nullptr
    double* sample_delta;                // [B * S * NS] or nullptr
    double* sample_x;                    // [B * S * MOL] or nullptr
    int* sample_rings;                   // [B * S * N_SHAFTS] or nullptr
    int32_t* sample_copies;              // [B * S * N_JUMP_SPECIES] or nullptr
    double* sample_cycles;               // [B * S * NR] or nullptr
    double* sample_extents;              // [B * S * CHANNELS] or nullptr
    double* sample_tangent;              // [B * S * 3] or nullptr
    double* sample_pivot_shape;          // [B * S * 2] or nullptr
};

__device__ __forceinline__ WorldFieldParams load_cell_world(const DeviceBatch &db, int b) {
    if (!db.worlds_arr) return db.world;
    const double* wa = db.worlds_arr + static_cast<size_t>(b) * 10u;
    WorldFieldParams w;
    w.field_mode = static_cast<int>(llround(wa[0]));
    w.offset   = wa[1];
    w.scale    = wa[2];
    w.velocity = wa[3];
    w.diff     = wa[4];
    w.sigma    = wa[5];
    w.c0       = wa[6];
    w.floor    = wa[7];
    w.amp      = wa[8];
    w.base     = wa[9];
    return w;
}

__device__ __noinline__ double eval_cell_exch_g_mM(
    const DeviceBatch &db,
    int b,
    const CellAux &aux,
    double speed,
    double exchange_dt,
    double edge_s,
    int exch_idx
) {
    if (db.bath_tape && db.bath_tape_len > 0) {
        if (exch_idx >= db.bath_tape_start && exch_idx < db.bath_tape_end) {
            return db.bath_tape[
                static_cast<size_t>(b) * db.bath_tape_len + (exch_idx - db.bath_tape_start)
            ] * 0.001;
        }
        if (exch_idx == db.n_total_exch && db.bath_tape_end == db.n_total_exch) {
            return db.bath_tape[
                static_cast<size_t>(b) * db.bath_tape_len + (db.bath_tape_len - 1)
            ] * 0.001;
        }
    }
    const WorldFieldParams my_world = load_cell_world(db, b);
    if (my_world.field_mode == FIELD_MODE_CONSTANT) {
        return aux.bath_g;
    }
    return world_field_uM(
        my_world, aux.m.x[0], aux.m.h[0], speed, exchange_dt, edge_s, aux.sign
    ) * 0.001;
}

template <typename VArr, typename ErrArr>
__device__ __noinline__ void write_viz_frame_device(
    const DeviceBatch &db,
    int b,
    int viz_slot,
    const CellAux &aux,
    VArr v,
    ErrArr err
) {
    if (!db.viz_frames || !db.viz_col_ids || viz_slot < 0 || viz_slot >= db.n_viz_frames) return;
    const int B = db.B;
    double* dst = db.viz_frames
        + (static_cast<size_t>(b) * db.n_viz_frames + viz_slot) * db.n_viz_channels;
    for (int c = 0; c < db.n_viz_channels; ++c) {
        const int col = db.viz_col_ids[c];
        if (col >= 0 && col < view_COUNT) {
            dst[c] = v[col];
        } else if (col == -1) {
            dst[c] = err[view_exposure_uM_s];
        } else if (col == -2) {
            dst[c] = db.rotor_phase ? db.rotor_phase[static_cast<ptrdiff_t>(N_SHAFTS) * B + b] : 0.0;
        } else if (col <= -10 && col > -10 - N_SHAFTS) {
            const int s_idx = -(col + 10);
            dst[c] = db.rotor_phase ? db.rotor_phase[static_cast<ptrdiff_t>(s_idx) * B + b] : 0.0;
        } else if (col == -20) {
            dst[c] = aux.m.shape_at(0);
        } else if (col == -21) {
            dst[c] = aux.m.shape_at(1);
        } else if (col == -22) {
            dst[c] = aux.elastic_storage();
        } else if (col == -23) {
            dst[c] = aux.hinge_heat();
        } else {
            dst[c] = 0.0;
        }
    }
}

template <typename XArr, typename DeltaArr, typename ExtArr, typename VArr>
__device__ __noinline__ void write_sample_frame_device(
    const DeviceBatch &db,
    int b,
    int slot,
    const CellAux &aux,
    XArr x,
    DeltaArr delta,
    ExtArr ext,
    VArr v,
    const int32_t* __restrict__ warp_copies = nullptr
) {
    if (slot < 0 || slot >= db.n_sample_frames) return;
    const int B = db.B;
    const size_t sidx = static_cast<size_t>(b) * db.n_sample_frames + static_cast<size_t>(slot);
    if (db.sample_view) {
        double* dst = db.sample_view + sidx * view_COUNT;
        for (int i = 0; i < view_COUNT; ++i) dst[i] = v[i];
    }
    if (db.sample_delta) {
        double* dst = db.sample_delta + sidx * NS;
        for (int i = 0; i < NS; ++i) dst[i] = delta[i];
    }
    if (db.sample_x) {
        double* dst = db.sample_x + sidx * MOL;
        for (int i = 0; i < MOL; ++i) dst[i] = x[i];
    }
    if constexpr (HAS_SWITCH_RINGS != 0) {
        if (db.sample_rings) {
            aux.write_ring_states(db.sample_rings + sidx * N_SHAFTS);
        }
    }
    if constexpr (HAS_DISCRETE_JUMPS != 0 && N_JUMP_SPECIES > 0) {
        if (db.sample_copies) {
            int32_t* dst = db.sample_copies + sidx * N_JUMP_SPECIES;
            if (warp_copies) {
                for (int i = 0; i < N_JUMP_SPECIES; ++i) dst[i] = warp_copies[i];
            } else if (db.jump_copies) {
                for (int i = 0; i < N_JUMP_SPECIES; ++i) {
                    dst[i] = db.jump_copies[static_cast<ptrdiff_t>(i) * B + b];
                }
            }
        }
    } else {
        (void)warp_copies;
    }
    if (db.sample_cycles && NR > 0) {
        double* dst = db.sample_cycles + sidx * NR;
        for (int i = 0; i < NR; ++i) dst[i] = ext[i];
    }
    if (db.sample_extents && db.reactions) {
        double* dst = db.sample_extents + sidx * CHANNELS;
        for (int i = 0; i < CHANNELS; ++i) {
            dst[i] = db.reactions[static_cast<ptrdiff_t>(i) * B + b];
        }
    }
    if constexpr (HAS_STOKES_PIVOT != 0) {
        if (db.sample_tangent) {
            double* dst = db.sample_tangent + sidx * 3;
            dst[0] = aux.m.tangent[0];
            dst[1] = aux.m.tangent[1];
            dst[2] = aux.m.tangent[2];
        }
        if (db.sample_pivot_shape) {
            double* dst = db.sample_pivot_shape + sidx * 2;
            dst[0] = aux.m.shape_at(0);
            dst[1] = aux.m.shape_at(1);
        }
    }
}

__device__ __forceinline__ void plus_soa(SoA tot, SoA err, int idx, double val) {
    double t = tot[idx], e = err[idx];
    plus(t, e, val);
    tot[idx] = t;
    err[idx] = e;
}

template <typename XArr, typename DeltaArr, typename VArr>
__device__ __noinline__ int observe_into_v(
    XArr x,
    DeltaArr delta,
    const CellAux &aux,
    VArr v,
    const double* __restrict__ d_coupled_lut = nullptr
) {
    Local l;
    l.init(delta, compiled_chemical_charge(x));
    double min_pool = v[view_minimum_pool_mM];
    #pragma unroll
    for (int i = 0; i < NS; ++i) min_pool = fmin(min_pool, l.total[i]);
    v[view_minimum_pool_mM] = min_pool;
    v[view_minimum_energy_ratio] = fmin(v[view_minimum_energy_ratio], l.total[POOL_EHI] / l.total[POOL_ELO]);
    v[view_minimum_acceptor_mM] = fmin(v[view_minimum_acceptor_mM], l.total[POOL_O2]);

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        v[view_x + k] = aux.m.x[k];
        v[view_hx + k] = aux.m.h[k];
        v[view_tx + k] = aux.m.tangent[k];
    }
    v[view_remaining] = aux.m.remaining;
    v[view_angular] = aux.m.angular;
    v[view_free_s] = aux.m.free_time;
    v[view_cw] = aux.m.cw;
    v[view_entries] = aux.m.entries;
    v[view_returns] = aux.m.returns;
    v[view_turns] = aux.m.turns;
    v[view_held_uM] = aux.g * 1000.0;
    v[view_energy_ratio] = l.total[POOL_EHI] / l.total[POOL_ELO];
    v[view_pH] = l.ph();
    const double drv = l.drive();
    const double qf = l.redox_fraction();
    v[view_pmf_mV] = drv;
    v[view_voltage_mV] = l.voltage * 1000.0;
    v[view_redox_fraction] = qf;

    double p_tmp[BND];
    fill_ports(l, aux.g, p_tmp);
    TeamsAccess ta;
    int obs_rc = 0;
    if constexpr (HAS_COUPLED_LUT != 0 || ION_READOUT_MODE != 0) {
        obs_rc = eval_teams_and_access(x, p_tmp, drv, qf, aux.fluctuation, ta, d_coupled_lut);
        v[view_activity] = (obs_rc == 0) ? ta.mean : 0.0;
    } else {
        (void)d_coupled_lut;
        eval_teams_and_access(x, p_tmp, drv, qf, aux.fluctuation, ta);
        v[view_activity] = ta.mean;
    }
    v[view_fuel_G_pJ] = l.gibbs();
    v[view_signal_charge_mM] = compiled_chemical_charge(x);
    #pragma unroll
    for (int j = 0; j < N_SHAFTS; ++j) {
        v[view_motor_base + j] = aux.m.active[j];
        if constexpr (RING_FIRST >= 0) {
            const int idx = RING_FIRST + 3 * j;
            const double sites = x[idx + 1] + x[idx + 2];
            v[view_occupancy_base + j] = (sites > 0.0) ? (x[idx + 2] / sites) : 0.0;
            v[view_sites_base + j] = sites / unit_to_uM;
        } else {
            v[view_occupancy_base + j] = 0.0;
            v[view_sites_base + j] = 0.0;
        }
    }
    return obs_rc;
}

template <typename XArr, typename DeltaArr>
__device__ __noinline__ int process_event_device(
    XArr x,
    DeltaArr delta,
    CellAux &aux,
    const double* __restrict__ r,
    const double* __restrict__ command,
    double proposal_bound_rate_s,
    double* __restrict__ e,
    double* __restrict__ sw_events_b = nullptr,
    int* __restrict__ sw_count_b = nullptr,
    int max_sw = 0
) {
    const int j = static_cast<int>(r[1]);
    const int token = static_cast<int>(r[2]);
    if (j < 0 || j >= N_SHAFTS || token == 0) return 12;
    const double bound = proposal_bound_rate_s;
    if (!(bound > 0.0 && isfinite(bound))) return 22;
    if (!(command[j] >= 0.0 && isfinite(command[j])) || (token > 0 && command[j] > bound)) {
        return 22;
    }
    const bool ready = (aux.m.cw == 0) && (aux.m.remaining <= 1.0e-12);
    if (e) {
        Local l{};
        l.init(delta, compiled_chemical_charge(x));
        e[event_time_s] = r[0];
        e[event_shaft] = j;
        e[event_token] = token;
        e[event_draw] = r[3];
        e[event_threshold] = r[3] * bound;
        e[event_duration] = r[4];
        e[event_angle] = r[5];
        e[event_azimuth] = r[6];
        e[event_applied] = command[j];
        e[event_free] = (aux.m.active[j] == 0) ? 1.0 : 0.0;
        e[event_ready] = ready ? 1.0 : 0.0;
        e[event_cw_before] = aux.m.cw;
        e[event_arc_before] = aux.m.remaining;
        e[event_x] = aux.m.x[0];
        e[event_hx] = aux.m.h[0];
        e[event_field] = 1000.0 * aux.g;
        e[event_energy_ratio] = l.total[POOL_EHI] / l.total[POOL_ELO];
        e[event_pmf_mV] = l.drive();
        #pragma unroll
        for (int k = 0; k < N_SHAFTS; ++k) {
            e[event_token_base + k] = aux.m.active[k];
            e[event_rate_base + k] = command[k];
        }
    }
    aux.m.hazard = command[j];
    const bool enter = (token > 0) && (aux.m.active[j] == 0) && (r[3] < command[j] / bound);
    const int turns_before = aux.m.turns;
    double angle_out = r[5];
    const bool changed = aux.m.bundle_mark(r, enter && ready, angle_out, bound);
    if (token > 0 && enter != changed) return 13;
    if (changed && sw_events_b && sw_count_b) {
        const int idx = *sw_count_b;
        *sw_count_b = idx + 1;
        if (idx < max_sw) {
            double* sw = sw_events_b + static_cast<size_t>(idx) * 4;
            sw[0] = r[0];
            sw[1] = static_cast<double>(j);
            sw[2] = static_cast<double>(token);
            sw[3] = static_cast<double>(aux.m.cw);
        }
    }
    if (e) {
        e[event_angle] = angle_out;
        e[event_switch] = changed ? 1.0 : 0.0;
        e[event_start] = (aux.m.turns != turns_before) ? 1.0 : 0.0;
    }
    return 0;
}

template <typename XArr>
__device__ __forceinline__ int ring_discrete_sites(XArr x, int shaft) {
    if constexpr (HAS_SWITCH_RINGS == 0 || RING_FIRST < 0) {
        (void)x; (void)shaft;
        return 0;
    } else {
        return ring_occupancy_from_state<ring_cfg::OCC_MODE>(
            x, shaft, MAX_RING_SITES, RING_FIRST, INV_UNIT_TO_UM
        );
    }
}

template <typename XArr, typename DeltaArr>
__device__ __noinline__ int process_switch_ring_event_device(
    XArr x,
    DeltaArr delta,
    CellAux &aux,
    const DeviceBatch &db,
    int mark_idx,
    const double* __restrict__ r,
    const int32_t* __restrict__ dir_in_b,
    int32_t* __restrict__ dir_out_b,
    int32_t* __restrict__ nat_dir_out_b,
    double* __restrict__ e,
    double* __restrict__ sw_events_b,
    int* __restrict__ sw_count_b,
    int max_sw
) {
    if constexpr (HAS_SWITCH_RINGS == 0) {
        (void)x; (void)delta; (void)aux; (void)db; (void)mark_idx;
        (void)r; (void)dir_in_b; (void)dir_out_b; (void)nat_dir_out_b; (void)e;
        (void)sw_events_b; (void)sw_count_b; (void)max_sw;
        return RING_ERR_RATE_BOUND_VIOLATION;
    } else {
        const int j = static_cast<int>(r[1]);
        const int token = static_cast<int>(r[2]);
        if (j < 0 || j >= N_SHAFTS || token == 0) return RING_ERR_INVALID_MARK;
        const int n_sites = ring_discrete_sites(x, j);
        if (n_sites < 0) return RING_ERR_RATE_BOUND_VIOLATION;
        const int before_cw = aux.m.cw;
        const int turns_before = aux.m.turns;
        const bool ready = (aux.m.cw == 0) && (aux.m.remaining <= 1.0e-12);
        const double bound_for_dir = (token > 0) ? db.proposal_bound_rate_s : db.exit_bound_rate_s;
        const bool is_decoupled_replay =
            (aux.policy == RING_POLICY_IMPOSED_DIRECTION_TAPE) && (db.decoupled_native_ring != 0);
        int cur_state = 0;
        if constexpr (ring_cfg::REFRESH_MODE == RING_REFRESH_BOLTZMANN_RING_FLIP) {
            // In boltzmann_ring_flip mode, aux.ring_states[j] tracks the independent
            // conformational sub-state mutated by refresh events; motor direction state
            // is owned strictly by aux.m.active[j] (or aux.native_active[j] in decoupled replay).
            cur_state = is_decoupled_replay
                ? aux.native_active_bit(j)
                : ((aux.m.active[j] != 0) ? 1 : 0);
        } else {
            cur_state = aux.ring_state_at(j);
        }

        const int ring_conf_state = aux.ring_state_at(j);
        const int rate_axis2 =
            (ring_cfg::SWITCH_TABLE_MODE == RING_SWITCH_TABLE_CONFORMATIONAL)
                ? ring_conf_state
                : cur_state;
        double eval_rate = 0.0;
        if (aux.policy == RING_POLICY_REVERSIBLE_MARK_SWITCH || is_decoupled_replay) {
            const int dir_idx = (token > 0) ? 0 : 1;
            read_ring_table_entry(
                db.switch_rate_table, j, n_sites, rate_axis2, dir_idx, MAX_RING_SITES, eval_rate
            );
        }
        if (e) {
            Local l{};
            l.init(delta, compiled_chemical_charge(x));
            e[event_time_s] = r[0];
            e[event_shaft] = j;
            e[event_token] = token;
            e[event_draw] = r[3];
            e[event_threshold] = r[3] * bound_for_dir;
            e[event_duration] = r[4];
            e[event_angle] = r[5];
            e[event_azimuth] = r[6];
            e[event_applied] = eval_rate;
            e[event_free] = (cur_state == 0) ? 1.0 : 0.0;
            e[event_ready] = ready ? 1.0 : 0.0;
            e[event_cw_before] = aux.m.cw;
            e[event_arc_before] = aux.m.remaining;
            e[event_x] = aux.m.x[0];
            e[event_hx] = aux.m.h[0];
            e[event_field] = 1000.0 * aux.g;
            e[event_energy_ratio] = l.total[POOL_EHI] / l.total[POOL_ELO];
            e[event_pmf_mV] = l.drive();
            #pragma unroll
            for (int k = 0; k < N_SHAFTS; ++k) {
                e[event_token_base + k] = aux.m.active[k];
                e[event_rate_base + k] = (k == j) ? eval_rate : 0.0;
            }
        }

        if (is_decoupled_replay) {
            const int mech_state = (aux.m.active[j] != 0) ? 1 : 0;
            bool nat_sw = false, mech_sw = false;
            int new_nat = cur_state, new_mech = mech_state;
            int32_t nat_rec = 0;
            double nat_heat = 0.0;
            int dec_err = 0;
            if (!eval_decoupled_direction_tape_device(
                    dir_in_b, mark_idx, db.switch_rate_table, db.switch_log_table,
                    j, n_sites, MAX_RING_SITES, cur_state, mech_state, token, r[3],
                    db.proposal_bound_rate_s, db.exit_bound_rate_s,
                    nat_sw, new_nat, nat_rec, nat_heat, mech_sw, new_mech, dec_err,
                    kb_pJ, ring_conf_state)) {
                return dec_err;
            }
            if (dir_out_b) {
                dir_out_b[mark_idx] = mech_sw ? ((new_mech != 0) ? 1 : -1) : 0;
            }
            if (nat_dir_out_b) {
                nat_dir_out_b[mark_idx] = nat_rec;
            }
            if (nat_sw) {
                if constexpr (ring_cfg::REFRESH_MODE != RING_REFRESH_BOLTZMANN_RING_FLIP) {
                    aux.set_ring_state(j, new_nat);
                }
                aux.apply_native_switch(j, true, new_nat, token, nat_heat);
            }
            if (mech_sw) {
                double dummy_h = 0.0, dummy_he = 0.0;
                apply_ring_switch_to_body(
                    aux.m, j, true, new_mech, token, r[0], 0.0,
                    dummy_h, dummy_he, sw_events_b, sw_count_b, max_sw
                );
                if constexpr (HAS_STOKES_PIVOT != 0) {
                    if (before_cw == 0 && aux.m.cw > 0) {
                        aux.m.turns++;
                    }
                } else {
                    if (before_cw == 0 && aux.m.cw > 0 && aux.m.remaining <= 1.0e-12) {
                        aux.m.turns++;
                        if (r[4] > 0.0) {
                            aux.m.tangent = perpendicular(aux.m.h, r[6]);
                            aux.m.remaining = r[4];
                            aux.m.angular = r[5] / aux.m.remaining;
                        }
                    }
                }
            }
            if (e) {
                e[event_switch] = mech_sw ? 1.0 : 0.0;
                e[event_start] = (aux.m.turns != turns_before) ? 1.0 : 0.0;
            }
            return 0;
        }

        bool did_switch = false;
        int new_state = cur_state;
        int32_t rec_dir_tok = 0;
        double trans_heat_pJ = 0.0;
        int sw_err = 0;

        if (aux.policy == RING_POLICY_REVERSIBLE_MARK_SWITCH) {
            if (!eval_reversible_mark_switch(
                    db.switch_rate_table, db.switch_log_table,
                    j, n_sites, MAX_RING_SITES, cur_state, token, r[3],
                    db.proposal_bound_rate_s, db.exit_bound_rate_s,
                    did_switch, new_state, rec_dir_tok, trans_heat_pJ, sw_err,
                    kb_pJ, ring_conf_state)) {
                return sw_err;
            }
        } else {
            if (!eval_imposed_direction_tape(
                    dir_in_b, mark_idx, db.switch_log_table,
                    j, n_sites, MAX_RING_SITES, cur_state,
                    did_switch, new_state, trans_heat_pJ, sw_err,
                    kb_pJ, ring_conf_state)) {
                return sw_err;
            }
            rec_dir_tok = did_switch ? ((new_state != 0) ? 1 : -1) : 0;
        }

        if (dir_out_b) {
            dir_out_b[mark_idx] = rec_dir_tok;
        }
        if (nat_dir_out_b) {
            nat_dir_out_b[mark_idx] = rec_dir_tok;
        }

        if (did_switch) {
            if constexpr (ring_cfg::REFRESH_MODE != RING_REFRESH_BOLTZMANN_RING_FLIP) {
                aux.set_ring_state(j, new_state);
            }
            aux.add_switch_dG(-trans_heat_pJ);
            aux.apply_switch_to_body(
                aux.m, j, did_switch, new_state, token, r[0], trans_heat_pJ,
                sw_events_b, sw_count_b, max_sw
            );
            if constexpr (HAS_STOKES_PIVOT != 0) {
                if (before_cw == 0 && aux.m.cw > 0) {
                    aux.m.turns++;
                }
            } else {
                if (before_cw == 0 && aux.m.cw > 0 && aux.m.remaining <= 1.0e-12) {
                    aux.m.turns++;
                    if (r[4] > 0.0) {
                        aux.m.tangent = perpendicular(aux.m.h, r[6]);
                        aux.m.remaining = r[4];
                        aux.m.angular = r[5] / aux.m.remaining;
                    }
                }
            }
        }

        if (e) {
            e[event_switch] = did_switch ? 1.0 : 0.0;
            e[event_start] = (aux.m.turns != turns_before) ? 1.0 : 0.0;
        }
        return 0;
    }
}

template <bool TRACK_EXTENTS, bool FAST_LOG, typename XArr, typename XcArr, typename LogArr, typename InvArr, typename VArr, typename ErrArr>
__device__ __forceinline__ int process_refresh_events_at_time(
    XArr x,
    XcArr xc,
    LogArr log_x,
    InvArr inv_x,
    VArr v,
    ErrArr err,
    CellAux &aux,
    StreamingRefreshQueue &rq,
    const DeviceBatch &db,
    int b,
    double t,
    double* __restrict__ next_ref_t_out = nullptr
) {
    if constexpr (HAS_ACTIVE_REFRESH_QUEUE == 0) {
        (void)x; (void)xc; (void)log_x; (void)inv_x; (void)v; (void)err;
        (void)aux; (void)rq; (void)db; (void)b; (void)t; (void)next_ref_t_out;
        return 0;
    } else {
        double t_r_cur = INF_D;
        int s_r_cur = -1;
        const uint64_t rkey = db.cell_keys ? db.cell_keys[b] : static_cast<uint64_t>(b);
        while (rq.peek_next(t_r_cur, s_r_cur) && t_r_cur == t) {
            double t_pop = INF_D, u_pop = 0.0;
            int s_pop = -1;
            uint32_t ord_pop = 0u;
            if (!rq.pop_next(
                    rkey, REFRESH_STREAMS_PER_SHAFT, c_inv_refresh_rate,
                    REFRESH_PRNG_CH_BASE, t_pop, s_pop, u_pop, ord_pop, JUMP_PRNG_SALT)) {
                return ERR_THINNED_TIME_NONMONOTONIC;
            }
            constexpr int REF_STRIDE = (REFRESH_STREAMS_PER_SHAFT > 0) ? REFRESH_STREAMS_PER_SHAFT : 1;
            const int r_shaft = s_pop / REF_STRIDE;
            const int r_sites = ring_discrete_sites(x, r_shaft);
            if (r_sites < 0) return ERR_SUPPORT_BOUND_VIOLATION;
            const int r_state = aux.ring_state_at(r_shaft);
            const double upper_b = c_refresh_rate[r_shaft];
            int k_bound = 0;
            if constexpr (ring_cfg::REFRESH_MODE == RING_REFRESH_BOLTZMANN_RING_FLIP) {
                k_bound = ring_bound_sites_from_state(
                    x, r_shaft, MAX_RING_SITES, RING_FIRST, INV_UNIT_TO_UM
                );
                if (k_bound < 0) return ERR_SUPPORT_BOUND_VIOLATION;
            }
            const int nat_dir_bit = (
                db.decoupled_native_ring != 0 && aux.policy == RING_POLICY_IMPOSED_DIRECTION_TAPE
            ) ? aux.native_active_bit(r_shaft) : ((aux.m.active[r_shaft] != 0) ? 1 : 0);
            const double mu_empty = (RING_FIRST >= 0) ? c_signal_mu[RING_FIRST + 3 * r_shaft + 0] : 0.0;
            const double mu_occ = (RING_FIRST >= 0) ? c_signal_mu[RING_FIRST + 3 * r_shaft + 1] : 0.0;

            bool accepted = false;
            bool did_transition = false;
            int new_state = r_state;
            int applied_delta_n = 0;
            double trans_heat_pJ = 0.0;
            double delta_G_pJ = 0.0;
            int th_err = 0;
            ThinningLogView flog_view{
                db.thinned_log_out
                    ? (db.thinned_log_out + static_cast<size_t>(b) * db.max_thinned_log * 3u)
                    : nullptr,
                db.thinned_log_counts ? (db.thinned_log_counts + b) : nullptr,
                static_cast<uint32_t>(db.max_thinned_log),
                db.thinned_log_overflow ? (db.thinned_log_overflow + b) : nullptr
            };
            ThinningLogView* flog_ptr = (db.max_thinned_log > 0) ? &flog_view : nullptr;
            const bool is_ring_pol =
                (aux.policy == RING_POLICY_REVERSIBLE_MARK_SWITCH ||
                 aux.policy == RING_POLICY_IMPOSED_DIRECTION_TAPE);
            const bool couple_dir_log = (ring_cfg::COUPLE_DIR_LOG != 0) && is_ring_pol;
            const bool zero_cw_empty_lock = (coop_ring_cfg::ENABLED != 0) && couple_dir_log;
            if (!process_refresh_transition_device<
                    ring_cfg::REFRESH_MODE, ring_cfg::COUPLE_DIR_LOG, ring_cfg::ALLOW_ZERO_RING>(
                    *aux.thinning_ptr(), t_pop, s_pop, REFRESH_STREAMS_PER_SHAFT,
                    r_shaft, r_sites, k_bound, MAX_RING_SITES, r_state, nat_dir_bit,
                    u_pop, upper_b, RING_LOCAL_SUPPORT_LIMIT, RING_REVERSE_SUPPORT_LIMIT,
                    db.ring_weight_table, db.switch_log_table, ring_cfg::refresh_step_deltas(),
                    x, xc, RING_FIRST, unit_to_uM, INV_UNIT_TO_UM, mu_empty, mu_occ,
                    accepted, did_transition, new_state, applied_delta_n,
                    trans_heat_pJ, delta_G_pJ, th_err, flog_ptr, kb_pJ, gibbs_scale,
                    zero_cw_empty_lock, couple_dir_log)) {
                return th_err;
            }
            if constexpr (ring_cfg::REFRESH_MODE == RING_REFRESH_BOLTZMANN_RING_FLIP) {
                (void)log_x; (void)inv_x; (void)v; (void)err;
                if (did_transition) {
                    aux.set_ring_state(r_shaft, new_state);
                    aux.add_switch_heat(trans_heat_pJ);
                    aux.add_switch_dG(delta_G_pJ);
                }
            } else if constexpr (ring_cfg::REFRESH_MODE == RING_REFRESH_OCCUPANCY_STEP) {
                if (did_transition) {
                    double q_tot = v[view_reaction_heat_pJ];
                    double q_err = err[view_reaction_heat_pJ];
                    plus(q_tot, q_err, trans_heat_pJ);
                    v[view_reaction_heat_pJ] = q_tot;
                    err[view_reaction_heat_pJ] = q_err;
                    if constexpr (FAST_LOG) {
                        const int idx_e = RING_FIRST + 3 * r_shaft + 0;
                        const int idx_o = RING_FIRST + 3 * r_shaft + 1;
                        const double xe = x[idx_e], xo = x[idx_o];
                        log_x[idx_e] = (xe > 0.0) ? log(xe) : 0.0;
                        inv_x[idx_e] = (xe > 0.0) ? (1.0 / xe) : 0.0;
                        log_x[idx_o] = (xo > 0.0) ? log(xo) : 0.0;
                        inv_x[idx_o] = (xo > 0.0) ? (1.0 / xo) : 0.0;
                    } else {
                        (void)log_x; (void)inv_x;
                    }
                    if constexpr (TRACK_EXTENTS && EXCHANGE_FIRST >= 0 && EXCHANGE_STRIDE > 0) {
                        if (db.reactions && db.rc && applied_delta_n != 0) {
                            const int ex_id = EXCHANGE_FIRST + r_shaft * EXCHANGE_STRIDE;
                            if (ex_id >= 0 && ex_id < CHANNELS) {
                                acc_extent_soa(
                                    db.reactions, db.rc, db.B, b, ex_id,
                                    static_cast<double>(applied_delta_n) * unit_to_uM
                                );
                            }
                        }
                    }
                }
            } else {
                (void)log_x; (void)inv_x; (void)v; (void)err;
                (void)did_transition; (void)applied_delta_n; (void)trans_heat_pJ; (void)delta_G_pJ;
            }
        }
        if (next_ref_t_out) *next_ref_t_out = t_r_cur;
        return 0;
    }
}

template <typename XArr, typename RemArr, typename FiredArr, typename CopiesArr, typename RemConcArr>
__device__ __forceinline__ bool init_jump_state_seeded_thread(
    XArr x_init,
    const int32_t* __restrict__ seed_copies_b,
    uint64_t prng_key,
    RemArr remaining,
    FiredArr fired,
    CopiesArr copies,
    RemConcArr rem_conc,
    JumpAuxStats &stats
) {
    stats.init();
    if constexpr (!HAS_DISCRETE_JUMPS) {
        (void)x_init; (void)seed_copies_b; (void)prng_key; (void)remaining; (void)fired;
        (void)copies; (void)rem_conc;
        return true;
    } else {
        for (int s = 0; s < N_JUMP_SPECIES; ++s) {
            const int sp = static_cast<int>(c_jump_sp_idx[s]);
            const int32_t cp = seed_copies_b[s];
            const double rem = x_init[sp] - static_cast<double>(cp) * QUANTUM_UM;
            if (!(cp >= 0 && isfinite(rem) && rem > 0.0)) {
                return false;
            }
            copies[s] = cp;
            if (!jump_compat_detail::is_null_view(rem_conc)) {
                rem_conc[s] = rem;
            }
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
        if constexpr (coop_ring_cfg::ENABLED != 0) {
            if (!init_ring_jump_hazards(x_init, prng_key, remaining, fired)) {
                return false;
            }
        }
        return true;
    }
}

__global__ void k_init_cells(
    DeviceBatch db,
    const double* __restrict__ seed_x,            // [MOL] or [B, MOL]
    const double* __restrict__ seed_delta,        // [NS] or [B, NS]
    const double* __restrict__ headings,          // [B, 3]
    const double* __restrict__ initial_tangents,  // [B, 3] or nullptr
    const double* __restrict__ bath_uM,           // [B]
    const int* __restrict__ signs,                // [B]
    const int* __restrict__ policies,             // [B]
    const int* __restrict__ table_ids,            // [B]
    const int* __restrict__ has_levels,           // [B]
    int track_extents,
    int warp_jump_layout,
    int seed_x_batched = 0,
    int seed_delta_batched = 0,
    const int* __restrict__ initial_ring_states = nullptr,
    const int32_t* __restrict__ seed_jump_copies = nullptr,
    const double* __restrict__ initial_pivot_shape = nullptr,
    const int* __restrict__ initial_motor_states = nullptr
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= db.B) return;
    const int B = db.B;
    const WorldFieldParams my_world = load_cell_world(db, b);
    const double* seed_x_b = seed_x_batched
        ? (seed_x + static_cast<size_t>(b) * MOL) : seed_x;
    const double* seed_delta_b = seed_delta_batched
        ? (seed_delta + static_cast<size_t>(b) * NS) : seed_delta;

    SoA x_s{db.x + b, B}, delta_s{db.delta + b, B}, v_s{db.v + b, B};
    double min_bio = INF_D;
    for (int i = 0; i < MOL; ++i) {
        const double xv = seed_x_b[i];
        x_s[i] = xv;
        db.xc[static_cast<ptrdiff_t>(i) * B + b] = 0.0;
        if constexpr (HAS_SWITCH_RINGS != 0 && ring_cfg::ALLOW_ZERO_RING != 0) {
            db.log_x[static_cast<ptrdiff_t>(i) * B + b] = (xv > 0.0) ? log(xv) : 0.0;
            db.inv_x[static_cast<ptrdiff_t>(i) * B + b] = (xv > 0.0) ? (1.0 / xv) : 0.0;
            if (!is_ring_slot(i)) min_bio = fmin(min_bio, xv);
        } else {
            db.log_x[static_cast<ptrdiff_t>(i) * B + b] = log(xv);
            db.inv_x[static_cast<ptrdiff_t>(i) * B + b] = 1.0 / xv;
            min_bio = fmin(min_bio, xv);
        }
    }
    for (int i = 0; i < NS; ++i) {
        delta_s[i] = seed_delta_b[i];
        db.dc[static_cast<ptrdiff_t>(i) * B + b] = 0.0;
    }
    for (int i = 0; i < NR; ++i) {
        db.ext[static_cast<ptrdiff_t>(i) * B + b] = 0.0;
        db.ec[static_cast<ptrdiff_t>(i) * B + b] = 0.0;
    }
    if (track_extents && db.reactions) {
        for (int i = 0; i < CHANNELS; ++i) {
            db.reactions[static_cast<ptrdiff_t>(i) * B + b] = 0.0;
            db.rc[static_cast<ptrdiff_t>(i) * B + b] = 0.0;
        }
    }
    for (int i = 0; i < view_COUNT; ++i) {
        v_s[i] = 0.0;
        db.err[static_cast<ptrdiff_t>(i) * B + b] = 0.0;
    }
    v_s[view_minimum_biochemical_uM] = min_bio;
    v_s[view_minimum_pool_mM] = INF_D;
    v_s[view_minimum_energy_ratio] = INF_D;
    v_s[view_minimum_acceptor_mM] = INF_D;

    CellAux aux;
    const bool body_ok = aux.m.init(
        headings[b * 3 + 0], headings[b * 3 + 1], headings[b * 3 + 2],
        initial_tangents ? (initial_tangents + static_cast<size_t>(b) * 3) : nullptr
    );
    aux.init_pivot_aux();
    aux.init_jump_aux();
    aux.init_switch_aux();
    bool pivot_shape_ok = true;
    if constexpr (HAS_STOKES_PIVOT != 0) {
        if (initial_pivot_shape) {
            const double s0 = initial_pivot_shape[static_cast<size_t>(b) * 2 + 0];
            const double s1 = initial_pivot_shape[static_cast<size_t>(b) * 2 + 1];
            if (!(isfinite(s0) && isfinite(s1))) {
                pivot_shape_ok = false;
            } else {
                aux.m.shape_ptr()[0] = s0;
                aux.m.shape_ptr()[1] = s1;
                const double k_eff = detail::pivot_effective_hinge_stiffness();
                if (k_eff > 0.0 && pivot_visco_tau_s > 0.0) {
                    aux.set_elastic_storage(0.5 * k_eff * (s0 * s0 + s1 * s1) * kb_pJ);
                }
            }
        }
    } else {
        (void)initial_pivot_shape;
    }
    aux.sign = signs[b];
    aux.policy = policies[b];
    aux.table_idx = table_ids[b];
    aux.has_levels = has_levels[b];
    aux.bath_g = bath_uM[b] * 0.001;
    if (aux.sign == 0 && aux.has_levels && db.levels) {
        aux.g = db.levels[static_cast<size_t>(b) * db.n_frames + 0] * 0.001;
    } else if (db.bath_tape && db.bath_tape_start == 0 && db.bath_tape_end > 0) {
        aux.g = db.bath_tape[static_cast<size_t>(b) * db.bath_tape_len + 0] * 0.001;
    } else if (my_world.field_mode == FIELD_MODE_CONSTANT) {
        aux.g = aux.bath_g;
    } else {
        aux.g = world_field_uM(my_world, 0.0, 0.0, 0.0, 0.0, 0.0, aux.sign) * 0.001;
    }
    aux.fluctuation = 0.0;
    aux.body_mid = aux.body_mid_e = 0.0;
    aux.signal_mid = aux.signal_mid_e = 0.0;
    aux.lowest_channel_heat = 0.0;
    aux.shaft_j0 = 0.0;
    aux.shaft_j1 = 0.0;
    aux.shaft_cw = -1;
    aux.mark = 0;
    aux.tick = 0;
    aux.post_switch_until_s = -1.0;
    aux.err_code = !(body_ok && pivot_shape_ok)
        ? ERR_PIVOT_SOLVE_FAILED
        : ((aux.g > 0.0 && isfinite(aux.g)) ? 0 : 23);

    if constexpr (HAS_DISCRETE_JUMPS != 0) {
        if (db.jump_log_counts) db.jump_log_counts[b] = 0;
        if (db.jump_log_overflow) db.jump_log_overflow[b] = 0;
        if (aux.err_code == 0) {
            JumpSoA<int32_t> j_cop{db.jump_copies + b, B};
            JumpSoA<double> j_rc{db.jump_rem_conc + b, B};
            const uint64_t jkey = db.cell_keys ? db.cell_keys[b] : static_cast<uint64_t>(b);
            const int32_t* seed_cp_b = seed_jump_copies
                ? (seed_jump_copies + static_cast<size_t>(b) * N_JUMP_SPECIES) : nullptr;
            bool j_ok = false;
            if (warp_jump_layout != 0) {
                const size_t ch_off = static_cast<size_t>(b) * static_cast<size_t>(TOTAL_JUMP_CHANNELS);
                if (seed_cp_b) {
                    j_ok = init_jump_state_seeded_thread(
                        ConstSoA(x_s), seed_cp_b, jkey,
                        db.jump_remaining + ch_off, db.jump_fired + ch_off,
                        j_cop, j_rc, *aux.jump_stats_ptr()
                    );
                } else {
                    j_ok = init_jump_state_thread(
                        ConstSoA(x_s), jkey,
                        db.jump_remaining + ch_off, db.jump_fired + ch_off,
                        j_cop, j_rc, *aux.jump_stats_ptr()
                    );
                }
            } else {
                JumpSoA<double> j_rem{db.jump_remaining + b, B};
                JumpSoA<uint32_t> j_fir{db.jump_fired + b, B};
                if (seed_cp_b) {
                    j_ok = init_jump_state_seeded_thread(
                        ConstSoA(x_s), seed_cp_b, jkey, j_rem, j_fir, j_cop, j_rc,
                        *aux.jump_stats_ptr()
                    );
                } else {
                    j_ok = init_jump_state_thread(
                        ConstSoA(x_s), jkey, j_rem, j_fir, j_cop, j_rc, *aux.jump_stats_ptr()
                    );
                }
            }
            if (!j_ok) {
                aux.err_code = ERR_JUMP_STEP_FAILED;
            } else if constexpr (jump_cfg::REMAINDER_MODE == 1) {
                // Evolving remainder mode: cache log_x/inv_x and min_bio on continuous remainder y_rem!
                ConstJumpSoA<int32_t> j_cop_c{db.jump_copies + b, B};
                double min_rem = INF_D;
                for (int i = 0; i < MOL; ++i) {
                    const double ri = continuous_conc(ConstSoA(x_s), j_cop_c, i);
                    if (!is_valid_species_conc(i, ri)) {
                        aux.err_code = ERR_JUMP_STEP_FAILED;
                        break;
                    }
                    if constexpr (HAS_SWITCH_RINGS != 0 && ring_cfg::ALLOW_ZERO_RING != 0) {
                        db.log_x[static_cast<ptrdiff_t>(i) * B + b] = (ri > 0.0) ? log(ri) : 0.0;
                        db.inv_x[static_cast<ptrdiff_t>(i) * B + b] = (ri > 0.0) ? (1.0 / ri) : 0.0;
                        if (!is_ring_slot(i)) min_rem = fmin(min_rem, ri);
                    } else {
                        db.log_x[static_cast<ptrdiff_t>(i) * B + b] = log(ri);
                        db.inv_x[static_cast<ptrdiff_t>(i) * B + b] = 1.0 / ri;
                        min_rem = fmin(min_rem, ri);
                    }
                }
                if (aux.err_code == 0) {
                    v_s[view_minimum_biochemical_uM] = min_rem;
                }
            }
        }
    } else {
        (void)warp_jump_layout;
        (void)seed_jump_copies;
    }

    if constexpr (HAS_SWITCH_RINGS != 0) {
        const bool is_ring_pol =
            (aux.policy == RING_POLICY_REVERSIBLE_MARK_SWITCH) ||
            (aux.policy == RING_POLICY_IMPOSED_DIRECTION_TAPE);
        int init_cw = 0;
        #pragma unroll
        for (int j = 0; j < N_SHAFTS; ++j) {
            const int st = initial_ring_states
                ? initial_ring_states[static_cast<size_t>(b) * N_SHAFTS + j]
                : static_cast<int>(c_init_ring_states[j]);
            const int dm = initial_motor_states
                ? initial_motor_states[static_cast<size_t>(b) * N_SHAFTS + j]
                : (is_ring_pol ? st : 0);
            if (st != 0 && st != 1) {
                if (aux.err_code == 0) aux.err_code = RING_ERR_INVALID_MARK;
            } else if (dm != 0 && dm != 1) {
                if (aux.err_code == 0) aux.err_code = RING_ERR_INVALID_MARK;
            } else if (!is_ring_pol && dm != 0) {
                if (aux.err_code == 0) aux.err_code = 12;
            } else {
                aux.set_ring_state(j, st);
                if (is_ring_pol) {
                    if constexpr (ring_cfg::SWITCH_TABLE_MODE != RING_SWITCH_TABLE_CONFORMATIONAL) {
                        if (initial_motor_states && dm != st) {
                            if (aux.err_code == 0) aux.err_code = RING_ERR_INVALID_MARK;
                        }
                    }
                    if (dm != 0) {
                        aux.m.active[j] = 1;
                        init_cw += 1;
                    }
                }
            }
        }
        if (is_ring_pol) {
            aux.m.cw = init_cw;
        }
        aux.init_native_from_body(aux.m);
        if (db.thinned_log_counts) db.thinned_log_counts[b] = 0u;
        if (db.thinned_log_overflow) db.thinned_log_overflow[b] = 0;
        if constexpr (HAS_ACTIVE_REFRESH_QUEUE != 0) {
            if (aux.err_code == 0 && db.refresh_queues) {
                const uint64_t rkey = db.cell_keys ? db.cell_keys[b] : static_cast<uint64_t>(b);
                if (!db.refresh_queues[b].init(
                        rkey, N_SHAFTS, REFRESH_STREAMS_PER_SHAFT, c_inv_refresh_rate,
                        REFRESH_PRNG_CH_BASE, JUMP_PRNG_SALT)) {
                    aux.err_code = ERR_SUPPORT_BOUND_VIOLATION;
                }
            }
        }
    } else {
        (void)initial_ring_states;
        if (initial_motor_states) {
            #pragma unroll
            for (int j = 0; j < N_SHAFTS; ++j) {
                const int dm = initial_motor_states[static_cast<size_t>(b) * N_SHAFTS + j];
                if (dm != 0) {
                    if (aux.err_code == 0) aux.err_code = 12;
                }
            }
        }
    }

    if (aux.err_code == 0) {
        const int obs_rc = observe_into_v(ConstSoA(x_s), ConstSoA(delta_s), aux, v_s, db.coupled_lut);
        if (obs_rc != 0) aux.err_code = obs_rc;
    }

    double p0[N_SHAFTS];
    compute_proposals(ConstSoA(x_s), p0);
    for (int j = 0; j < N_SHAFTS; ++j) {
        if (!(isfinite(p0[j]) && p0[j] >= 0.0)) {
            if (aux.err_code == 0) aux.err_code = 21;
        }
        db.prop0[static_cast<ptrdiff_t>(j) * B + b] = p0[j];
    }
    db.aux[b] = aux;

    if (db.rotor_phase && db.rotor_phase_e) {
        for (int j = 0; j <= N_SHAFTS; ++j) {
            db.rotor_phase[static_cast<ptrdiff_t>(j) * B + b] = 0.0;
            db.rotor_phase_e[static_cast<ptrdiff_t>(j) * B + b] = 0.0;
        }
    }
    if (db.switch_counts_out) db.switch_counts_out[b] = 0;
    if (db.exch_bath_out) {
        db.exch_bath_out[static_cast<size_t>(b) * (db.n_total_exch + 1) + 0] = aux.g * 1000.0;
    }
    if (db.frames_low) db.frames_low[static_cast<size_t>(b) * (db.n_frames + 1) + 0] = 0.0;
    if (db.viz_stride > 0) {
        write_viz_frame_device(db, b, 0, aux, ConstSoA(v_s), ConstSoA{db.err + b, B});
    }
    if (db.sample_frame_to_slot && db.sample_frame_to_slot[0] >= 0) {
        write_sample_frame_device(
            db, b, db.sample_frame_to_slot[0], aux,
            ConstSoA(x_s), ConstSoA(delta_s), ConstSoA{db.ext + b, B}, ConstSoA(v_s)
        );
    }
    if (db.record_frames) {
        const size_t base_f = static_cast<size_t>(b) * (db.n_frames + 1);
        for (int i = 0; i < view_COUNT; ++i) db.frames_view[base_f * view_COUNT + i] = v_s[i];
        for (int i = 0; i < NS; ++i) db.frames_delta[base_f * NS + i] = delta_s[i];
        for (int i = 0; i < MOL; ++i) db.frames_x[base_f * MOL + i] = x_s[i];
        for (int i = 0; i < NR; ++i) db.frames_cycles[base_f * NR + i] = 0.0;
        if (db.frames_extents) {
            for (int i = 0; i < CHANNELS; ++i) db.frames_extents[base_f * CHANNELS + i] = 0.0;
        }
    }
}

template <typename XArr>
__device__ __noinline__ bool issue_command_device(
    const DeviceBatch &db,
    int b,
    int issue_idx,
    XArr x_loc,
    double g_mM,
    double* __restrict__ cmd_out
) {
    const int B = db.B;
    double prop[N_SHAFTS];
    compute_proposals(x_loc, prop);
    #pragma unroll
    for (int j = 0; j < N_SHAFTS; ++j) {
        if (!(isfinite(prop[j]) && prop[j] >= 0.0)) {
            return false;
        }
    }
    const size_t p_off = (static_cast<size_t>(b) * (db.n_issues + 1) + issue_idx) * N_SHAFTS;
    if (db.proposed_out) {
        #pragma unroll
        for (int j = 0; j < N_SHAFTS; ++j) db.proposed_out[p_off + j] = prop[j];
    }
    const int pol = db.aux[b].policy;
    if (pol == 0) { // CLOSED_LOOP
        #pragma unroll
        for (int j = 0; j < N_SHAFTS; ++j) cmd_out[j] = prop[j];
    } else if (pol == 1) { // FIXED_BASELINE
        #pragma unroll
        for (int j = 0; j < N_SHAFTS; ++j) cmd_out[j] = db.prop0[static_cast<ptrdiff_t>(j) * B + b];
    } else if (pol == 2) { // IMPOSED_SCHEDULE
        #pragma unroll
        for (int j = 0; j < N_SHAFTS; ++j) cmd_out[j] = db.imposed[p_off + j];
    } else if (pol == 3) { // CHEBYSHEV_LOOKUP
        const int tidx = db.aux[b].table_idx;
        const int ni = db.n_issues + 1;
        ChebyshevLookup tbl;
        tbl.grid = db.n_grid;
        tbl.nodes = db.n_nodes;
        tbl.weights = db.n_weights;
        tbl.data = db.n_data + static_cast<size_t>(tidx) * 16 * ni * N_SHAFTS;
        tbl.values = db.n_values + static_cast<size_t>(tidx) * 16 * ni * N_SHAFTS;
        tbl.same = db.n_same + static_cast<size_t>(tidx) * ni * N_SHAFTS;
        tbl.n_issues = ni;
        tbl.upper = db.n_upper;
        if (!tbl.eval(issue_idx, g_mM * 1000.0, cmd_out)) {
            return false;
        }
    } else if (pol == RING_POLICY_REVERSIBLE_MARK_SWITCH || pol == RING_POLICY_IMPOSED_DIRECTION_TAPE) {
        if constexpr (HAS_SWITCH_RINGS == 0) {
            return false;
        } else {
            #pragma unroll
            for (int j = 0; j < N_SHAFTS; ++j) cmd_out[j] = prop[j];
        }
    } else {
        return false;
    }
    #pragma unroll
    for (int j = 0; j < N_SHAFTS; ++j) {
        if (!(isfinite(cmd_out[j]) && cmd_out[j] >= 0.0)) {
            return false;
        }
    }
    if (db.applied_out) {
        #pragma unroll
        for (int j = 0; j < N_SHAFTS; ++j) db.applied_out[p_off + j] = cmd_out[j];
    }
    return true;
}

// ============================================================================
// Thread-per-cell full integration step (zero large local stack arrays; SoA)
// ============================================================================
template <bool TRACK_EXTENTS, bool FAST_LOG, bool ACCUM_PHASES = false>
__device__ __noinline__ int integrate_step_thread(
    double dt,
    int subdiv,
    const DeviceBatch &db,
    int b,
    CellAux &aux,
    double t_step_start = 0.0,
    double t_step_end = -1.0
) {
    if constexpr (HAS_DISCRETE_JUMPS == 0) {
        (void)t_step_start;
        (void)t_step_end;
    } else if constexpr (coop_ring_cfg::ENABLED == 0) {
        (void)t_step_end;
    }
    if (!(dt > 0.0)) return 1;
    const int B = db.B;
    SoA x{db.x + b, B}, xc{db.xc + b, B}, log_x{db.log_x + b, B}, inv_x{db.inv_x + b, B};
    SoA pred{db.pred + b, B}, d_buf{db.d_buf + b, B};
    SoA delta{db.delta + b, B}, dc{db.dc + b, B};
    SoA ext{db.ext + b, B}, ec{db.ec + b, B};
    SoA v{db.v + b, B}, err{db.err + b, B};

    Local initial{};
    initial.init(ConstSoA(delta), compiled_chemical_charge(ConstSoA(x)));
    {
        double mp = v[view_minimum_pool_mM];
        #pragma unroll
        for (int i = 0; i < NS; ++i) mp = fmin(mp, initial.total[i]);
        v[view_minimum_pool_mM] = mp;
        v[view_minimum_energy_ratio] = fmin(v[view_minimum_energy_ratio], initial.total[POOL_EHI] / initial.total[POOL_ELO]);
        v[view_minimum_acceptor_mM] = fmin(v[view_minimum_acceptor_mM], initial.total[POOL_O2]);
    }

    Rates start, mid;
    double init_logs[NS], init_inv_free[NS];
    PivotPoint start_pt{};
    int piv_mask = 0;
    if constexpr (HAS_STOKES_PIVOT != 0) {
        piv_mask = pivot_mask_from_active(aux.m.active);
        const int fl0_rc = eval_flux_pivot_thread(
            initial, aux.g, 0.5, aux.m.active, aux.m.shape_ptr(), start, start_pt,
            FAST_LOG ? init_logs : nullptr,
            FAST_LOG ? init_inv_free : nullptr,
            nullptr, nullptr, nullptr, 2, 0.0,
            aux.warm_j_for_mask(piv_mask)
        );
        if (fl0_rc != 0) return fl0_rc;
        aux.save_warm_j(piv_mask, start_pt.j);
    } else {
        (void)start_pt; (void)piv_mask;
        if (!eval_flux_fast(initial, aux.g, 0.5, aux.m.cw, start,
                            aux.shaft_j0, aux.shaft_j1, aux.shaft_cw,
                            FAST_LOG ? init_logs : nullptr,
                            FAST_LOG ? init_inv_free : nullptr))
            return 2;
    }

    double half[NS];
    #pragma unroll
    for (int k = 0; k < NS; ++k) half[k] = delta[k] + 0.5 * dt * start.cell[k];

    double cw[N_SHAFTS];
    aux.fill_chem_cw(aux.m, aux.policy, db.decoupled_native_ring, cw);

    {
        double p0[BND];
        fill_ports(initial, aux.g, p0);
        double stim = 0.0, heat = 0.0, work = 0.0;
        if constexpr (HAS_DISCRETE_JUMPS && jump_cfg::REMAINDER_MODE == 1) {
            ConstJumpSoA<int32_t> j_cop0{db.jump_copies + b, B};
            int pred_err = 3;
            if (!eval_derivative_thread<0, false, false>(
                    ConstSoA(x), p0, initial.drive(), initial.redox_fraction(), cw, aux.fluctuation,
                    d_buf, nullptr, stim, heat, work,
                    nullptr, 0, 0, 0.0, ConstSoA{}, ConstSoA{}, nullptr,
                    db.coupled_lut, &pred_err, j_cop0))
                return pred_err;
        } else if constexpr (HAS_COUPLED_LUT != 0 || ION_READOUT_MODE != 0) {
            int pred_err = 3;
            if (!eval_derivative_thread<0, false, false>(
                    ConstSoA(x), p0, initial.drive(), initial.redox_fraction(), cw, aux.fluctuation,
                    d_buf, nullptr, stim, heat, work,
                    nullptr, 0, 0, 0.0, ConstSoA{}, ConstSoA{}, nullptr,
                    db.coupled_lut, &pred_err))
                return pred_err;
        } else {
            if (!eval_derivative_thread<0, false, false>(
                    ConstSoA(x), p0, initial.drive(), initial.redox_fraction(), cw, aux.fluctuation,
                    d_buf, nullptr, stim, heat, work))
                return 3;
        }
        for (int k = 0; k < MOL; ++k) pred[k] = x[k] + 0.5 * dt * d_buf[k];
        #pragma unroll
        for (int k = 0; k < BND; ++k) {
            if (!c_port_external[k]) half[c_port_map[k]] += 0.0005 * dt * d_buf[MOL + k];
        }
    }

    Local middle{};
    middle.init(static_cast<const double*>(half), compiled_chemical_charge(ConstSoA(pred)));
    double mid_omega[ACCUM_PHASES ? N_SHAFTS : 1];
    double mid_spin = 0.0;
    PivotPoint mid_pt{};
    if constexpr (HAS_STOKES_PIVOT != 0) {
        double shape_mid[2];
        double mid_dt_pivot = 0.0;
        stokes_pivot_predict_midpoint_shape(
            aux.m.shape_ptr(), start_pt, dt, shape_mid, mid_dt_pivot
        );
        const int fl1_rc = eval_flux_pivot_thread(
            middle, aux.g, 0.5, aux.m.active, shape_mid, mid, mid_pt,
            nullptr, nullptr,
            FAST_LOG ? initial.free_c : nullptr,
            FAST_LOG ? init_logs : nullptr,
            FAST_LOG ? init_inv_free : nullptr,
            4, mid_dt_pivot,
            aux.warm_j_for_mask(piv_mask)
        );
        if (fl1_rc != 0) return fl1_rc;
        aux.save_warm_j(piv_mask, mid_pt.j);
        if constexpr (ACCUM_PHASES) {
            #pragma unroll
            for (int k = 0; k < N_SHAFTS; ++k) mid_omega[k] = mid_pt.rel_omega[k];
            mid_spin = mid_pt.roll_rate;
        } else {
            (void)mid_omega; (void)mid_spin;
        }
    } else {
        (void)mid_pt;
        if constexpr (ACCUM_PHASES) {
            if (!eval_flux_fast_phases(middle, aux.g, 0.5, aux.m.cw, mid,
                                       aux.shaft_j0, aux.shaft_j1, aux.shaft_cw,
                                       nullptr, nullptr,
                                       FAST_LOG ? initial.free_c : nullptr,
                                       FAST_LOG ? init_logs : nullptr,
                                       FAST_LOG ? init_inv_free : nullptr,
                                       mid_omega, &mid_spin))
                return 4;
        } else {
            (void)mid_omega; (void)mid_spin;
            if (!eval_flux_fast(middle, aux.g, 0.5, aux.m.cw, mid,
                                aux.shaft_j0, aux.shaft_j1, aux.shaft_cw,
                                nullptr, nullptr,
                                FAST_LOG ? initial.free_c : nullptr,
                                FAST_LOG ? init_logs : nullptr,
                                FAST_LOG ? init_inv_free : nullptr))
                return 4;
        }
    }
    {
        double mp = v[view_minimum_pool_mM];
        #pragma unroll
        for (int i = 0; i < NS; ++i) mp = fmin(mp, middle.total[i]);
        v[view_minimum_pool_mM] = mp;
        v[view_minimum_energy_ratio] = fmin(v[view_minimum_energy_ratio], middle.total[POOL_EHI] / middle.total[POOL_ELO]);
        v[view_minimum_acceptor_mM] = fmin(v[view_minimum_acceptor_mM], middle.total[POOL_O2]);
    }

    double correction[BND];
    #pragma unroll
    for (int k = 0; k < BND; ++k) correction[k] = 0.0;

    double disc_signal = 0.0, disc_body = 0.0, disc_exchange = 0.0;
    double p_mid[BND], log_p_mid[BND];
    fill_ports(middle, aux.g, p_mid);
    if constexpr (FAST_LOG) {
        #pragma unroll
        for (int k = 0; k < BND; ++k) log_p_mid[k] = log(p_mid[k]);
    }
    const double h_chem = dt / subdiv;
    const double pmf_mid = middle.drive();
    const double q_mid = middle.redox_fraction();
    const double chem_scale = 0.001 * gibbs_scale;
    constexpr int STAGE_B_NET = TRACK_EXTENTS ? 2 : 0;

    if constexpr (HAS_DISCRETE_JUMPS != 0) {
        (void)chem_scale;
        JumpSoA<double> j_rem{db.jump_remaining + b, B};
        JumpSoA<uint32_t> j_fir{db.jump_fired + b, B};
        JumpSoA<int32_t> j_cop{db.jump_copies + b, B};
        JumpSoA<double> j_rc{db.jump_rem_conc + b, B};
        const uint64_t jkey = db.cell_keys ? db.cell_keys[b] : static_cast<uint64_t>(b);
        const JumpLogView log_view{
            db.jump_log_out, db.jump_log_counts, db.jump_log_overflow, db.max_jump_log, b
        };
        double add_bath = v[view_additional_bath_pJ];
        double add_bath_e = err[view_additional_bath_pJ];
        double min_bio = v[view_minimum_biochemical_uM];

        struct ThreadContRhs {
            const double* __restrict__ p_mid;
            const double* __restrict__ log_p_mid;
            const double* __restrict__ cw;
            double pmf_mid;
            double q_mid;
            double fluctuation;
            const double* __restrict__ coupled_lut;
            double* __restrict__ reactions;
            double* __restrict__ rc_soa;
            int B;
            int b;
            ConstSoA x_ref;
            ConstSoA log_ref;
            ConstJumpSoA<int32_t> copies;

            __device__ __forceinline__ int eval_predict(ConstSoA x_in, SoA d_out) const {
                double stim = 0.0, heat = 0.0, work = 0.0;
                int err_c = 6;
                if (!eval_derivative_thread<0, false, false>(
                        x_in, p_mid, pmf_mid, q_mid, cw, fluctuation, d_out, nullptr,
                        stim, heat, work, nullptr, 0, 0, 0.0, ConstSoA{}, ConstSoA{}, nullptr,
                        coupled_lut, &err_c, copies)) {
                    return err_c;
                }
                return 0;
            }

            __device__ __forceinline__ int eval_midpoint(
                ConstSoA x_mid, SoA d_out, double h_sub, double &heat_b, double &work_b
            ) const {
                double stim = 0.0;
                int err_c = 7;
                if (!eval_derivative_thread<STAGE_B_NET, true, FAST_LOG>(
                        x_mid, p_mid, pmf_mid, q_mid, cw, fluctuation, d_out,
                        TRACK_EXTENTS ? reactions : nullptr,
                        stim, heat_b, work_b,
                        TRACK_EXTENTS ? rc_soa : nullptr, B, b, h_sub,
                        x_ref, log_ref,
                        FAST_LOG ? log_p_mid : nullptr,
                        coupled_lut, &err_c, copies)) {
                    return err_c;
                }
                return 0;
            }

            __device__ __forceinline__ int eval_stage(
                ConstSoA x_in, SoA d_out, double* __restrict__ net_stage,
                double &heat_out, double &work_out
            ) const {
                constexpr int RK3_STAGE_NET = TRACK_EXTENTS ? 1 : 0;
                double stim = 0.0;
                int err_c = 7;
                if (!eval_derivative_thread<RK3_STAGE_NET, true, FAST_LOG>(
                        x_in, p_mid, pmf_mid, q_mid, cw, fluctuation, d_out,
                        TRACK_EXTENTS ? net_stage : nullptr,
                        stim, heat_out, work_out,
                        nullptr, 0, 0, 0.0,
                        x_ref, log_ref,
                        FAST_LOG ? log_p_mid : nullptr,
                        coupled_lut, &err_c, copies)) {
                    return err_c;
                }
                return 0;
            }
        };

        ThreadContRhs cont_rhs{
            p_mid, log_p_mid, cw, pmf_mid, q_mid, aux.fluctuation,
            db.coupled_lut, db.reactions, db.rc, B, b, ConstSoA(x), ConstSoA(log_x),
            ConstJumpSoA<int32_t>{db.jump_copies + b, B}
        };

        auto group_mod = [&](ConstSoA x_mid, const double* __restrict__ pm,
                             double* __restrict__ g_act, double (*wf)[2], double &enz) -> int {
            double cshift = 0.0;
            bool use_cshift = false;
            if constexpr (ION_READOUT_MODE == ION_READOUT_SPLIT_BOUND_FRACTION) {
                if (!compute_split_ion_pmf_shift(x_mid, pm, pmf_mid, cshift)) {
                    return ERR_JUMP_STEP_FAILED;
                }
                use_cshift = true;
            }
            HookACoupledAdapter adapter{db.coupled_lut};
            return eval_jump_group_modifiers_thread(
                x_mid, pm, pmf_mid, q_mid, aux.fluctuation,
                g_act, wf, enz, adapter, use_cshift, cshift
            );
        };

        SoA d_a_soa{db.d_a_buf ? (db.d_a_buf + b) : nullptr, B};
        SoA d_b_soa{db.d_b_buf ? (db.d_b_buf + b) : nullptr, B};
        double* rk3_na = db.rk3_net_a ? (db.rk3_net_a + static_cast<size_t>(b) * CHANNELS) : nullptr;
        double* rk3_nb = db.rk3_net_b ? (db.rk3_net_b + static_cast<size_t>(b) * CHANNELS) : nullptr;

        for (int j = 0; j < subdiv; ++j) {
            const double t_j_start = t_step_start + static_cast<double>(j) * h_chem;
            int j_rc_code = 0;
            if constexpr (coop_ring_cfg::ENABLED != 0) {
                const double t_end_eff = (t_step_end >= 0.0) ? t_step_end : (t_step_start + dt);
                const double t_j_end = (j + 1 < subdiv)
                    ? (t_step_start + static_cast<double>(j + 1) * h_chem)
                    : t_end_eff;
                ThinningLogView flog_view{
                    db.thinned_log_out
                        ? (db.thinned_log_out + static_cast<size_t>(b) * db.max_thinned_log * 3u)
                        : nullptr,
                    db.thinned_log_counts ? (db.thinned_log_counts + b) : nullptr,
                    static_cast<uint32_t>(db.max_thinned_log),
                    db.thinned_log_overflow ? (db.thinned_log_overflow + b) : nullptr
                };
                ThinningLogView* flog_ptr = (db.max_thinned_log > 0) ? &flog_view : nullptr;
                RingJumpCtx<1, ThinningTracker, ThinningLogView> ring_ctx{
                    aux.ring_states_ptr(),
                    cw,
                    db.ring_weight_table,
                    db.switch_log_table,
                    aux.policy,
                    aux.thinning_ptr(),
                    flog_ptr,
                    aux.switch_heat_tot_ptr(),
                    aux.switch_heat_err_ptr(),
                    aux.switch_dG_tot_ptr(),
                    aux.switch_dG_err_ptr(),
                    t_j_end
                };
                j_rc_code = step_hybrid_discrete_jump_thread<TRACK_EXTENTS, FAST_LOG>(
                    h_chem, t_j_start,
                    x, xc, log_x, inv_x, pred, d_buf, p_mid,
                    FAST_LOG ? log_p_mid : nullptr,
                    j_rem, j_fir, j_cop, j_rc,
                    correction, disc_signal, disc_exchange,
                    add_bath, add_bath_e,
                    aux.signal_mid, aux.signal_mid_e,
                    min_bio,
                    TRACK_EXTENTS ? db.reactions : nullptr,
                    TRACK_EXTENTS ? db.rc : nullptr,
                    B, b, jkey, *aux.jump_stats_ptr(), log_view,
                    cont_rhs, group_mod,
                    d_a_soa, d_b_soa, rk3_na, rk3_nb, ring_ctx
                );
            } else {
                j_rc_code = step_hybrid_discrete_jump_thread<TRACK_EXTENTS, FAST_LOG>(
                    h_chem, t_j_start,
                    x, xc, log_x, inv_x, pred, d_buf, p_mid,
                    FAST_LOG ? log_p_mid : nullptr,
                    j_rem, j_fir, j_cop, j_rc,
                    correction, disc_signal, disc_exchange,
                    add_bath, add_bath_e,
                    aux.signal_mid, aux.signal_mid_e,
                    min_bio,
                    TRACK_EXTENTS ? db.reactions : nullptr,
                    TRACK_EXTENTS ? db.rc : nullptr,
                    B, b, jkey, *aux.jump_stats_ptr(), log_view,
                    cont_rhs, group_mod,
                    d_a_soa, d_b_soa, rk3_na, rk3_nb
                );
            }
            if (j_rc_code != 0) return j_rc_code;
        }
        v[view_additional_bath_pJ] = add_bath;
        err[view_additional_bath_pJ] = add_bath_e;
        v[view_minimum_biochemical_uM] = min_bio;
    } else {
    for (int j = 0; j < subdiv; ++j) {
        double stim_a = 0.0, heat_a = 0.0, work_a = 0.0;
        if constexpr (HAS_COUPLED_LUT != 0 || ION_READOUT_MODE != 0) {
            int err_a = 6;
            if (!eval_derivative_thread<0, false, false>(
                    ConstSoA(x), p_mid, pmf_mid, q_mid, cw, aux.fluctuation,
                    d_buf, nullptr, stim_a, heat_a, work_a,
                    nullptr, 0, 0, 0.0, ConstSoA{}, ConstSoA{}, nullptr,
                    db.coupled_lut, &err_a))
                return err_a;
        } else {
            if (!eval_derivative_thread<0, false, false>(
                    ConstSoA(x), p_mid, pmf_mid, q_mid, cw, aux.fluctuation,
                    d_buf, nullptr, stim_a, heat_a, work_a))
                return 6;
        }
        for (int i = 0; i < MOL; ++i) pred[i] = x[i] + 0.5 * h_chem * d_buf[i];

        double stim_b = 0.0, heat_b = 0.0, work_b = 0.0;
        if constexpr (HAS_COUPLED_LUT != 0 || ION_READOUT_MODE != 0) {
            int err_b = 7;
            if (!eval_derivative_thread<STAGE_B_NET, true, FAST_LOG>(
                    ConstSoA(pred), p_mid, pmf_mid, q_mid, cw, aux.fluctuation, d_buf,
                    TRACK_EXTENTS ? db.reactions : nullptr,
                    stim_b, heat_b, work_b,
                    TRACK_EXTENTS ? db.rc : nullptr, B, b, h_chem,
                    ConstSoA(x), ConstSoA(log_x),
                    FAST_LOG ? log_p_mid : nullptr,
                    db.coupled_lut, &err_b))
                return err_b;
        } else {
            if (!eval_derivative_thread<STAGE_B_NET, true, FAST_LOG>(
                    ConstSoA(pred), p_mid, pmf_mid, q_mid, cw, aux.fluctuation, d_buf,
                    TRACK_EXTENTS ? db.reactions : nullptr,
                    stim_b, heat_b, work_b,
                    TRACK_EXTENTS ? db.rc : nullptr, B, b, h_chem,
                    ConstSoA(x), ConstSoA(log_x),
                    FAST_LOG ? log_p_mid : nullptr))
                return 7;
        }

        // Single fused zero-division pass: stage-b MOL heat + secant ChannelHeat::chemical
        // + FMA-immune Kahan x update + degree-6 log1p & 1-step Newton inv_x update
        double hsum = 0.0;
        double heat_b_mol = 0.0;
        double min_bio = v[view_minimum_biochemical_uM];
        for (int i = 0; i < MOL; ++i) {
            const double di = d_buf[i];
            double xi = x[i];
            double xci = xc[i];
            const double xi_old = xi;
            const double pi = pred[i];
            if constexpr (FAST_LOG) {
                const double lxi = log_x[i];
                const double inv_xi = inv_x[i];
                if constexpr (HAS_SWITCH_RINGS != 0 && ring_cfg::ALLOW_ZERO_RING != 0) {
                    const bool ring_slot = is_ring_slot(i);
                    if (di != 0.0) {
                        const double dx_i = h_chem * di;
                        if (ring_slot) {
                            const double ly_mid = fast_log_at_point_allow_zero(pi, xi_old, lxi, inv_xi);
                            heat_b_mol -= di * (c_signal_mu[i] + ly_mid);
                            double ml = 0.0;
                            if (!mean_log_allow_zero_cached(xi_old, lxi, inv_xi, dx_i, ml)) return 8;
                            hsum -= di * (c_signal_mu[i] + ml);
                        } else {
                            const double u_mid = (pi - xi_old) * inv_xi;
                            const double ly_mid = (fabs(u_mid) < 1.0e-3) ? (lxi + fast_log1p_small(u_mid)) : log(pi);
                            heat_b_mol -= di * (c_signal_mu[i] + ly_mid);
                            const double ml = mean_log_from_cached_inv(lxi, inv_xi, dx_i);
                            hsum -= di * (c_signal_mu[i] + ml);
                        }
                    }
                    plus(xi, xci, h_chem * di);
                    x[i] = xi;
                    xc[i] = xci;
                    if (!is_valid_species_conc(i, xi)) return 8;
                    if (!ring_slot) {
                        min_bio = fmin(min_bio, fmin(xi, pi));
                        const double u_new = (xi - xi_old) * inv_xi;
                        if (fabs(u_new) < 1.0e-3) {
                            log_x[i] = lxi + fast_log1p_small(u_new);
                            const double r1 = inv_xi * (1.0 - u_new * (1.0 - u_new));
                            inv_x[i] = r1 * (2.0 - xi * r1);
                        } else {
                            log_x[i] = log(xi);
                            inv_x[i] = 1.0 / xi;
                        }
                    } else if (di != 0.0) {
                        update_cached_log_inv_allow_zero(xi, xi_old, lxi, inv_xi, log_x[i], inv_x[i]);
                    }
                } else {
                    if (di != 0.0) {
                        const double u_mid = (pi - xi_old) * inv_xi;
                        const double ly_mid = (fabs(u_mid) < 1.0e-3) ? (lxi + fast_log1p_small(u_mid)) : log(pi);
                        heat_b_mol -= di * (c_signal_mu[i] + ly_mid);
                        const double ml = mean_log_from_cached_inv(lxi, inv_xi, h_chem * di);
                        hsum -= di * (c_signal_mu[i] + ml);
                    }
                    plus(xi, xci, h_chem * di);
                    x[i] = xi;
                    xc[i] = xci;
                    if (!is_valid_species_conc(i, xi)) return 8;
                    min_bio = fmin(min_bio, fmin(xi, pi));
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
                if constexpr (HAS_SWITCH_RINGS != 0 && ring_cfg::ALLOW_ZERO_RING != 0) {
                    const bool ring_slot = is_ring_slot(i);
                    if (di != 0.0) {
                        if (ring_slot) {
                            double ml = 0.0;
                            if (!mean_log_allow_zero_exact(xi_old, h_chem * di, ml)) return 8;
                            hsum -= di * (c_signal_mu[i] + ml);
                        } else {
                            hsum -= di * (c_signal_mu[i] + mean_log(xi_old, h_chem * di));
                        }
                    }
                    plus(xi, xci, h_chem * di);
                    x[i] = xi;
                    xc[i] = xci;
                    if (!is_valid_species_conc(i, xi)) return 8;
                    if (!ring_slot) min_bio = fmin(min_bio, fmin(xi, pi));
                } else {
                    if (di != 0.0) {
                        hsum -= di * (c_signal_mu[i] + mean_log(xi_old, h_chem * di));
                    }
                    plus(xi, xci, h_chem * di);
                    x[i] = xi;
                    xc[i] = xci;
                    if (!is_valid_species_conc(i, xi)) return 8;
                    min_bio = fmin(min_bio, fmin(xi, pi));
                }
            }
        }
        if constexpr (FAST_LOG) {
            heat_b += chem_scale * heat_b_mol;
            if (!(heat_b >= -1.0e-13 && isfinite(heat_b))) return 7;
        }
        v[view_minimum_biochemical_uM] = min_bio;
        disc_signal += chem_scale * h_chem * hsum;

        #pragma unroll
        for (int k = 0; k < BND; ++k) correction[k] += 0.001 * h_chem * d_buf[MOL + k];
        plus(aux.signal_mid, aux.signal_mid_e, h_chem * heat_b);
        disc_exchange += h_chem * work_b;
        plus_soa(v, err, view_additional_bath_pJ, h_chem * work_b);
    }
    }

    #pragma unroll
    for (int k = 0; k < NS; ++k) plus_soa(delta, dc, k, dt * mid.cell[k]);
    #pragma unroll
    for (int k = 0; k < NR; ++k) plus_soa(ext, ec, k, dt * mid.cycle[k]);
    #pragma unroll
    for (int i = 0; i < BND; ++i) {
        if (!c_port_external[i]) {
            const int k = c_port_map[i];
            plus_soa(delta, dc, k, correction[i]);
        }
    }

    if constexpr (HAS_STOKES_PIVOT != 0) {
        double d_storage_pJ = 0.0, step_hinge_heat_pJ = 0.0;
        stokes_pivot_travel(
            aux.m.x, aux.m.h, aux.m.tangent, aux.m.shape_ptr(), mid_pt, dt,
            d_storage_pJ, step_hinge_heat_pJ
        );
        aux.m.free_time += dt;
        const double k_eff = detail::pivot_effective_hinge_stiffness();
        if (k_eff > 0.0 && pivot_visco_tau_s > 0.0) {
            // Exact step-integrated viscoelastic hinge work guarantees < 1e-14 pJ closure
            // for both world free energy and mechanical power balance.
            mid.work = mid_pt.fluid_viscous_pJ_s + (step_hinge_heat_pJ + d_storage_pJ) / dt;
            aux.add_hinge_heat(step_hinge_heat_pJ);
            const double s0 = aux.m.shape_at(0), s1 = aux.m.shape_at(1);
            aux.set_elastic_storage(0.5 * k_eff * (s0 * s0 + s1 * s1) * kb_pJ);
        }
    } else {
        aux.m.advance_motion(dt, mid.speed);
    }
    if constexpr (ACCUM_PHASES) {
        SoA rp{db.rotor_phase + b, B}, rpe{db.rotor_phase_e + b, B};
        #pragma unroll
        for (int k = 0; k < N_SHAFTS; ++k) plus_soa(rp, rpe, k, dt * mid_omega[k]);
        plus_soa(rp, rpe, N_SHAFTS, dt * mid_spin);
    }
    plus_soa(v, err, view_distance_um, dt * mid.speed);
    plus_soa(v, err, view_exposure_uM_s, dt * aux.g * 1000.0);
    plus_soa(v, err, view_leak_mM, dt * mid.leak);
    plus_soa(v, err, view_shaft_mM, dt * mid.shaft);
    plus(aux.body_mid, aux.body_mid_e, dt * mid.heat);

    channel_heat_physical(initial, mid, correction, dt, disc_body, disc_signal, disc_exchange,
                          FAST_LOG ? init_logs : nullptr,
                          FAST_LOG ? init_inv_free : nullptr);
    if (!isfinite(disc_body + disc_signal)) return 19;
    if constexpr (HAS_DISCRETE_JUMPS != 0) {
        aux.lowest_channel_heat = fmin(aux.lowest_channel_heat, disc_body);
        if (aux.lowest_channel_heat < -1.0e-13) return 20;
    } else {
        aux.lowest_channel_heat = fmin(aux.lowest_channel_heat, fmin(disc_body, disc_signal));
        if (aux.lowest_channel_heat < -1.0e-13) return 20;
    }

    plus_soa(v, err, view_body_heat_pJ, disc_body);
    plus_soa(v, err, view_reaction_heat_pJ, disc_signal);
    plus_soa(v, err, view_bath_pJ, dt * mid.boundary);
    const double lg_uM = log(aux.g * 1000.0);
    plus_soa(v, err, view_reference_log_substrate, dt * mid.field_debit * lg_uM);
    if constexpr (IDX_FIELD_PORT >= MOL) {
        plus_soa(v, err, view_molecular_log_substrate, -correction[IDX_FIELD_PORT - MOL] * lg_uM);
        plus_soa(v, err, view_molecular_substrate_mM, -correction[IDX_FIELD_PORT - MOL]);
    }
    plus_soa(v, err, view_fluid_heat_pJ, dt * mid.viscous);
    plus_soa(v, err, view_shaft_work_pJ, dt * mid.work);
    v[view_minimum_step_heat_pJ] = fmin(v[view_minimum_step_heat_pJ], dt * mid.min_heat);
    v[view_speed_um_s] = mid.speed;
    v[view_last_dt_s] = dt;
    v[view_substeps] += 1.0;
    return 0;
}

template <bool TRACK_EXTENTS, bool FAST_LOG, bool ACCUM_PHASES = false>
__global__ void k_advance_issues_thread(
    DeviceBatch db,
    int frame_start,
    int frame_count,
    double h_phys,
    int step_ticks,
    int exchange_ticks,
    int chem_subdiv,
    const double* __restrict__ step_bath = nullptr,
    int bath_stride = 0,
    int allow_finalize = 1,
    double* __restrict__ step_pos_out = nullptr,
    double* __restrict__ step_heading_out = nullptr,
    double* __restrict__ step_uptake_out = nullptr,
    int* __restrict__ step_err_out = nullptr
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= db.B) return;
    const int B = db.B;

    CellAux aux = db.aux[b];
    if (aux.err_code != 0) {
        if (step_err_out) step_err_out[b] = aux.err_code;
        return;
    }

    SoA x{db.x + b, B}, xc{db.xc + b, B}, log_x{db.log_x + b, B}, inv_x{db.inv_x + b, B};
    SoA delta{db.delta + b, B}, ext{db.ext + b, B};
    SoA v{db.v + b, B}, err{db.err + b, B};

    const int m_begin = db.mark_offsets[b];
    const int m_count = db.mark_offsets[b + 1] - m_begin;
    const double* marks_b = db.marks + static_cast<size_t>(m_begin) * EVENT_COLUMNS;
    double* events_b = db.events_out ? (db.events_out + static_cast<size_t>(m_begin) * event_COUNT) : nullptr;
    const double* kicks_b = db.kicks + static_cast<size_t>(b) * db.n_kicks;
    const double* noise_b = db.noise + static_cast<size_t>(b) * (db.n_kicks + 1);
    const double* levels_b = db.levels ? (db.levels + static_cast<size_t>(b) * db.n_frames) : nullptr;
    const double exch_dt = exchange_ticks * h_phys;
    const int half_ticks = step_ticks / 2;

    double cmd[N_SHAFTS];
    if ((frame_start & 1) != 0) {
        #pragma unroll
        for (int k = 0; k < N_SHAFTS; ++k) {
            cmd[k] = db.cmd[static_cast<ptrdiff_t>(k) * B + b];
        }
    }
    [[maybe_unused]] double min_ref_t = INF_D;
    if constexpr (HAS_ACTIVE_REFRESH_QUEUE != 0) {
        int s_tmp = -1;
        if (!db.refresh_queues || !db.refresh_queues[b].peek_next(min_ref_t, s_tmp)) {
            min_ref_t = INF_D;
        }
    }

    for (int df = 0; df < frame_count && aux.err_code == 0; ++df) {
        const int fr = frame_start + df;
        const int issue = fr >> 1;
        const int half_idx = fr & 1;

        const int frame_tick = issue * step_ticks + half_idx * half_ticks;
        const int frame_exch = frame_tick / exchange_ticks;
        double forced_uM = 0.0;
        if (step_bath) {
            const double b_uM = step_bath[bath_stride ? (static_cast<size_t>(df) * B + b) : b];
            if (!(isfinite(b_uM) && b_uM > 0.0)) {
                aux.err_code = 17;
                break;
            }
            forced_uM = b_uM;
            aux.g = forced_uM * 0.001;
        } else {
            forced_uM = (aux.sign == 0 && aux.has_levels && levels_b) ? levels_b[fr] : 0.0;
            if (forced_uM > 0.0) {
                aux.g = forced_uM * 0.001;
            } else if (fr > 0) {
                const double edge_start = frame_tick * h_phys;
                aux.g = eval_cell_exch_g_mM(
                    db, b, aux, v[view_speed_um_s], exch_dt, edge_start, frame_exch
                );
                if (!(isfinite(aux.g) && aux.g > 0.0)) {
                    aux.err_code = 17;
                    break;
                }
            }
        }
        if (db.exch_bath_out && frame_exch <= db.n_total_exch) {
            db.exch_bath_out[static_cast<size_t>(b) * (db.n_total_exch + 1) + frame_exch] =
                aux.g * 1000.0;
        }

        if (half_idx == 0) {
            if (!issue_command_device(db, b, issue, ConstSoA(x), aux.g, cmd)) {
                aux.err_code = 21;
                break;
            }

            // Periodic exact (log_x, inv_x) refresh at every issue boundary (zero drift)
            if constexpr (FAST_LOG) {
                if constexpr (HAS_DISCRETE_JUMPS && jump_cfg::REMAINDER_MODE == 1) {
                    ConstJumpSoA<int32_t> j_cop_c{db.jump_copies + b, B};
                    for (int i = 0; i < MOL; ++i) {
                        const double ri = continuous_conc(ConstSoA(x), j_cop_c, i);
                        if constexpr (HAS_SWITCH_RINGS != 0 && ring_cfg::ALLOW_ZERO_RING != 0) {
                            log_x[i] = (ri > 0.0) ? log(ri) : 0.0;
                            inv_x[i] = (ri > 0.0) ? (1.0 / ri) : 0.0;
                        } else {
                            log_x[i] = log(ri);
                            inv_x[i] = 1.0 / ri;
                        }
                    }
                } else {
                    for (int i = 0; i < MOL; ++i) {
                        const double xi = x[i];
                        if constexpr (HAS_SWITCH_RINGS != 0 && ring_cfg::ALLOW_ZERO_RING != 0) {
                            log_x[i] = (xi > 0.0) ? log(xi) : 0.0;
                            inv_x[i] = (xi > 0.0) ? (1.0 / xi) : 0.0;
                        } else {
                            log_x[i] = log(xi);
                            inv_x[i] = 1.0 / xi;
                        }
                    }
                }
            }
        }

        for (int j_sub = 0; j_sub < half_ticks && aux.err_code == 0; j_sub += exchange_ticks) {
            const int j = half_idx * half_ticks + j_sub;
            const int tick_from = issue * step_ticks + j;
            const int tick_last = tick_from + exchange_ticks;

            double t = tick_from * h_phys;
            for (int ti = tick_from + 1; ti <= tick_last && aux.err_code == 0; ++ti) {
                aux.fluctuation = noise_b[(ti - 1) / step_ticks];
                const double edge = ti * h_phys;
                while (t < edge && aux.err_code == 0) {
                    const double t_mark = (aux.mark < m_count)
                        ? marks_b[aux.mark * EVENT_COLUMNS] : INF_D;
                    const double t_exp = (aux.m.remaining > 0.0) ? (t + aux.m.remaining) : INF_D;
                    double subedge = edge;
                    if (db.post_switch_substep_factor > 1) {
                        const double step_sub = h_phys / static_cast<double>(db.post_switch_substep_factor);
                        if (t < aux.post_switch_until_s && (edge - t) > step_sub * (1.0 + 1.0e-8)) {
                            subedge = t + step_sub;
                        }
                    }
                    double next = fmin(subedge, fmin(t_mark, t_exp));
                    if constexpr (HAS_ACTIVE_REFRESH_QUEUE != 0) {
                        next = fmin(next, min_ref_t);
                    }
                    if (next < t || (next == t && next != t_exp)) {
                        aux.err_code = 18;
                        break;
                    }
                    if (next > t) {
                        const int rc = integrate_step_thread<TRACK_EXTENTS, FAST_LOG, ACCUM_PHASES>(
                            next - t, chem_subdiv, db, b, aux, t, next
                        );
                        if (rc != 0) {
                            aux.err_code = rc;
                            break;
                        }
                    }
                    t = next;
                    if (t == t_exp) {
                        aux.m.remaining = 0.0;
                        v[view_arc_ends] += 1.0;
                    }
                    if (t == edge && (ti % step_ticks == 0)) {
                        if constexpr (HAS_STOKES_PIVOT != 0) {
                            const double dtheta = 2.0 * asin(
                                fmin(1.0, sqrt(0.5 * (-expm1(-2.0 * diffusion * aux.m.free_time))))
                            );
                            stokes_pivot_kick(aux.m.h, aux.m.tangent, dtheta, kicks_b[ti / step_ticks - 1]);
                            aux.m.free_time = 0.0;
                        } else {
                            aux.m.kick(kicks_b[ti / step_ticks - 1]);
                        }
                    }
                    if constexpr (HAS_ACTIVE_REFRESH_QUEUE != 0) {
                        if (t >= min_ref_t && aux.err_code == 0 && db.refresh_queues) {
                            double next_ref = INF_D;
                            const int r_rc = process_refresh_events_at_time<TRACK_EXTENTS, FAST_LOG>(
                                x, xc, log_x, inv_x, v, err, aux, db.refresh_queues[b], db, b, t,
                                &next_ref
                            );
                            if (r_rc != 0) {
                                aux.err_code = r_rc;
                                break;
                            }
                            min_ref_t = next_ref;
                        }
                    }
                    while (aux.err_code == 0 && aux.mark < m_count && t == marks_b[aux.mark * EVENT_COLUMNS]) {
                        double* sw_ev = db.switch_events_out
                            ? (db.switch_events_out + static_cast<size_t>(b) * db.max_switch_events * 4)
                            : nullptr;
                        int* sw_cnt = db.switch_counts_out ? (db.switch_counts_out + b) : nullptr;
                        const int old_cw = aux.m.cw;
                        int rc = 0;
                        if constexpr (HAS_SWITCH_RINGS != 0) {
                            if (aux.policy == RING_POLICY_REVERSIBLE_MARK_SWITCH ||
                                aux.policy == RING_POLICY_IMPOSED_DIRECTION_TAPE) {
                                const int32_t* dir_in_b = db.direction_tape_in
                                    ? (db.direction_tape_in + m_begin) : nullptr;
                                int32_t* dir_out_b = db.direction_tape_out
                                    ? (db.direction_tape_out + m_begin) : nullptr;
                                int32_t* nat_dir_out_b = db.native_direction_tape_out
                                    ? (db.native_direction_tape_out + m_begin) : nullptr;
                                rc = process_switch_ring_event_device(
                                    ConstSoA(x), ConstSoA(delta), aux, db, aux.mark,
                                    marks_b + aux.mark * EVENT_COLUMNS,
                                    dir_in_b, dir_out_b, nat_dir_out_b,
                                    events_b ? (events_b + aux.mark * event_COUNT) : nullptr,
                                    sw_ev, sw_cnt, db.max_switch_events
                                );
                            } else {
                                rc = process_event_device(
                                    ConstSoA(x), ConstSoA(delta), aux,
                                    marks_b + aux.mark * EVENT_COLUMNS,
                                    cmd,
                                    db.proposal_bound_rate_s,
                                    events_b ? (events_b + aux.mark * event_COUNT) : nullptr,
                                    sw_ev, sw_cnt, db.max_switch_events
                                );
                            }
                        } else {
                            rc = process_event_device(
                                ConstSoA(x), ConstSoA(delta), aux,
                                marks_b + aux.mark * EVENT_COLUMNS,
                                cmd,
                                db.proposal_bound_rate_s,
                                events_b ? (events_b + aux.mark * event_COUNT) : nullptr,
                                sw_ev, sw_cnt, db.max_switch_events
                            );
                        }
                        if (rc != 0) {
                            aux.err_code = rc;
                            break;
                        }
                        if (db.post_switch_substep_factor > 1 && aux.m.cw != old_cw) {
                            aux.post_switch_until_s = t + db.post_switch_window_s;
                        }
                        ++aux.mark;
                    }
                    if (aux.err_code == 0 && t == edge && (ti % exchange_ticks == 0)) {
                        const int next_exch = ti / exchange_ticks;
                        const double eff_exch_dt =
                            (db.launch_double_first_exchange && ti == exchange_ticks)
                            ? (2.0 * exch_dt) : exch_dt;
                        if (forced_uM > 0.0) {
                            aux.g = forced_uM * 0.001;
                        } else {
                            aux.g = eval_cell_exch_g_mM(
                                db, b, aux, v[view_speed_um_s], eff_exch_dt, edge, next_exch
                            );
                            if (!(isfinite(aux.g) && aux.g > 0.0)) {
                                aux.err_code = 17;
                                break;
                            }
                        }
                        if (db.exch_bath_out && next_exch <= db.n_total_exch) {
                            db.exch_bath_out[
                                static_cast<size_t>(b) * (db.n_total_exch + 1) + next_exch
                            ] = aux.g * 1000.0;
                        }
                    }
                }
            }
            if (aux.err_code != 0) break;
            aux.tick = tick_last;
            aux.fluctuation = noise_b[tick_last / step_ticks];
            v[view_time_s] = t;
        }
        if (aux.err_code != 0) break;

        const int out_frame = fr + 1;
        if (db.frames_low) {
            db.frames_low[static_cast<size_t>(b) * (db.n_frames + 1) + out_frame] = err[view_exposure_uM_s];
        }
        const int sample_slot = db.sample_frame_to_slot ? db.sample_frame_to_slot[out_frame] : -1;
        const bool do_viz = (db.viz_stride > 0) && ((out_frame % db.viz_stride) == 0);
        const bool need_obs = db.record_frames || do_viz || (sample_slot >= 0 && db.sample_view != nullptr);
        if (need_obs || sample_slot >= 0) {
            if (need_obs) {
                const int obs_rc = observe_into_v(ConstSoA(x), ConstSoA(delta), aux, v, db.coupled_lut);
                if (obs_rc != 0) {
                    aux.err_code = obs_rc;
                    break;
                }
            }
            if (do_viz) {
                write_viz_frame_device(db, b, out_frame / db.viz_stride, aux, ConstSoA(v), ConstSoA(err));
            }
            if (sample_slot >= 0) {
                write_sample_frame_device(
                    db, b, sample_slot, aux,
                    ConstSoA(x), ConstSoA(delta), ConstSoA(ext), ConstSoA(v)
                );
            }
            if (db.record_frames) {
                const size_t fidx = static_cast<size_t>(b) * (db.n_frames + 1) + out_frame;
                for (int i = 0; i < view_COUNT; ++i) db.frames_view[fidx * view_COUNT + i] = v[i];
                for (int i = 0; i < NS; ++i) db.frames_delta[fidx * NS + i] = delta[i];
                for (int i = 0; i < MOL; ++i) db.frames_x[fidx * MOL + i] = x[i];
                for (int i = 0; i < NR; ++i) db.frames_cycles[fidx * NR + i] = ext[i];
                if constexpr (TRACK_EXTENTS) {
                    if (db.frames_extents) {
                        for (int i = 0; i < CHANNELS; ++i) {
                            db.frames_extents[fidx * CHANNELS + i] = db.reactions[static_cast<ptrdiff_t>(i) * B + b];
                        }
                    }
                }
            }
        }
    }

    if (((frame_start + frame_count) & 1) != 0 && aux.err_code == 0) {
        #pragma unroll
        for (int k = 0; k < N_SHAFTS; ++k) {
            db.cmd[static_cast<ptrdiff_t>(k) * B + b] = cmd[k];
        }
    }

    if (allow_finalize != 0 &&
        ((aux.err_code == 0 && frame_start + frame_count == db.n_frames) || aux.err_code != 0)) {
        if (aux.err_code == 0) {
            if (!issue_command_device(db, b, db.n_issues, ConstSoA(x), aux.g, cmd)) {
                aux.err_code = 21;
            }
        }
        if (aux.err_code == 0) {
            const int obs_rc = observe_into_v(ConstSoA(x), ConstSoA(delta), aux, v, db.coupled_lut);
            if (obs_rc != 0) aux.err_code = obs_rc;
        }
        if constexpr (HAS_STOKES_PIVOT != 0) {
            if (db.final_pivot_aux) {
                double* pa = db.final_pivot_aux + static_cast<size_t>(b) * 4;
                pa[0] = aux.m.shape_at(0);
                pa[1] = aux.m.shape_at(1);
                pa[2] = aux.elastic_storage();
                pa[3] = aux.hinge_heat();
            }
        }
        if constexpr (HAS_DISCRETE_JUMPS != 0) {
            if (db.final_jump_stats) {
                aux.write_jump_stats(db.final_jump_stats + static_cast<size_t>(b) * 4);
            }
            if (db.final_jump_copies && db.jump_copies) {
                int32_t* cp_dst = db.final_jump_copies + static_cast<size_t>(b) * N_JUMP_SPECIES;
                for (int s_i = 0; s_i < N_JUMP_SPECIES; ++s_i) {
                    cp_dst[s_i] = db.jump_copies[static_cast<ptrdiff_t>(s_i) * B + b];
                }
            }
        }
        if constexpr (HAS_SWITCH_RINGS != 0) {
            if (db.final_switch_stats) {
                aux.write_switch_stats(db.final_switch_stats + static_cast<size_t>(b) * 5);
            }
            if (db.final_ring_states) {
                aux.write_ring_states(db.final_ring_states + static_cast<size_t>(b) * N_SHAFTS);
            }
            if (db.final_native_ring_states) {
                aux.write_native_ring_states(
                    aux.m, aux.policy, db.decoupled_native_ring,
                    db.final_native_ring_states + static_cast<size_t>(b) * N_SHAFTS
                );
            }
        }
        if (db.final_view) {
            for (int i = 0; i < view_COUNT; ++i) db.final_view[static_cast<size_t>(b) * view_COUNT + i] = v[i];
        }
        if (db.final_delta) {
            for (int i = 0; i < NS; ++i) db.final_delta[static_cast<size_t>(b) * NS + i] = delta[i];
        }
        if (db.final_x) {
            for (int i = 0; i < MOL; ++i) db.final_x[static_cast<size_t>(b) * MOL + i] = x[i];
        }
        if (db.final_cycles) {
            for (int i = 0; i < NR; ++i) db.final_cycles[static_cast<size_t>(b) * NR + i] = ext[i];
        }
        if constexpr (TRACK_EXTENTS) {
            if (db.final_extents) {
                for (int i = 0; i < CHANNELS; ++i) {
                    db.final_extents[static_cast<size_t>(b) * CHANNELS + i] = db.reactions[static_cast<ptrdiff_t>(i) * B + b];
                }
            }
        }
        if constexpr (ACCUM_PHASES) {
            if (db.final_rotor_phases && db.rotor_phase) {
                for (int j = 0; j <= N_SHAFTS; ++j) {
                    db.final_rotor_phases[static_cast<size_t>(b) * (N_SHAFTS + 1) + j] =
                        db.rotor_phase[static_cast<ptrdiff_t>(j) * B + b];
                }
            }
        }
        if (db.final_heat) {
            db.final_heat[static_cast<size_t>(b) * 3 + 0] = aux.body_mid;
            db.final_heat[static_cast<size_t>(b) * 3 + 1] = aux.signal_mid;
            db.final_heat[static_cast<size_t>(b) * 3 + 2] = aux.lowest_channel_heat;
        }
        if (db.final_low) db.final_low[b] = err[view_exposure_uM_s];
    }

    if (step_pos_out) {
        step_pos_out[static_cast<size_t>(b) * 3 + 0] = aux.m.x[0];
        step_pos_out[static_cast<size_t>(b) * 3 + 1] = aux.m.x[1];
        step_pos_out[static_cast<size_t>(b) * 3 + 2] = aux.m.x[2];
    }
    if (step_heading_out) {
        step_heading_out[static_cast<size_t>(b) * 3 + 0] = aux.m.h[0];
        step_heading_out[static_cast<size_t>(b) * 3 + 1] = aux.m.h[1];
        step_heading_out[static_cast<size_t>(b) * 3 + 2] = aux.m.h[2];
    }
    if (step_uptake_out) {
        step_uptake_out[b] = v[view_molecular_substrate_mM];
    }
    if (step_err_out) {
        step_err_out[b] = aux.err_code;
    }

    db.aux[b] = aux;
}

// ============================================================================
// Warp-per-cell (32 lanes/cell) SMEM-resident integrator (warps_per_block = 1)
// Hot SMEM <= 12 KiB; cold per-step scratch lives in L2-resident WarpCellCold.
// ============================================================================
struct WarpSwimSmem
    : WarpJumpHotStorage<HAS_DISCRETE_JUMPS, jump_cfg::REMAINDER_MODE>,
      WarpRk3Storage<(HAS_DISCRETE_JUMPS != 0 && jump_cfg::CHEMISTRY_INTEGRATOR == 1) ? 1 : 0> {
    WarpChemSmem chem;
    double x[MOL];
    double pred[MOL];
    double p_buf[BND];
    double log_p[BND];
    double corr[BND];
    double cmd[N_SHAFTS];
    double cw[N_SHAFTS];
    double disc_signal;
    double disc_body;
    double disc_exchange;
    int rc;
};

struct WarpCellCold
    : WarpPivotStorage<HAS_STOKES_PIVOT>,
      WarpRefreshStorage<HAS_ACTIVE_REFRESH_QUEUE> {
    WarpFluxScratch flux_s;
    double xc[MOL];
    double log_x[MOL];
    double inv_x[MOL];
    double delta[NS];
    double dc[NS];
    double half[NS];
    double init_logs[NS];
    double init_inv_free[NS];
    double ch_mu[NS];
    double ch_shift[NS];
    double ext[NR > 0 ? NR : 1];
    double ec[NR > 0 ? NR : 1];
    double v[view_COUNT];
    double err[view_COUNT];
    Local initial;
    Local middle;
    Rates start_r;
    Rates mid_r;
    CellAux aux;
};

template <int HAS_COOP_RING = coop_ring_cfg::ENABLED>
struct WarpRingJumpArgs {
    __device__ __forceinline__ static WarpRingJumpArgs make(const DeviceBatch &, int, double) {
        return WarpRingJumpArgs{};
    }
    __device__ __forceinline__ const double* ring_weight() const { return nullptr; }
    __device__ __forceinline__ const double* switch_log() const { return nullptr; }
    __device__ __forceinline__ double t_end() const { return -1.0; }
    __device__ __forceinline__ ThinningLogView make_flog(int) const {
        return ThinningLogView{nullptr, nullptr, 0u, nullptr};
    }
    __device__ __forceinline__ int max_flog() const { return 0; }
};

template <>
struct WarpRingJumpArgs<1> {
    const double* d_ring_weight;
    const double* d_switch_log;
    double* thinned_log_out;
    uint32_t* thinned_log_counts;
    int* thinned_log_overflow;
    int max_thinned_log;
    double t_step_end;
    __device__ __forceinline__ static WarpRingJumpArgs make(
        const DeviceBatch &db, int, double t_end_v
    ) {
        return WarpRingJumpArgs{
            db.ring_weight_table,
            db.switch_log_table,
            db.thinned_log_out,
            db.thinned_log_counts,
            db.thinned_log_overflow,
            db.max_thinned_log,
            t_end_v
        };
    }
    __device__ __forceinline__ const double* ring_weight() const { return d_ring_weight; }
    __device__ __forceinline__ const double* switch_log() const { return d_switch_log; }
    __device__ __forceinline__ double t_end() const { return t_step_end; }
    __device__ __forceinline__ ThinningLogView make_flog(int b) const {
        return ThinningLogView{
            thinned_log_out
                ? (thinned_log_out + static_cast<size_t>(b) * max_thinned_log * 3u)
                : nullptr,
            thinned_log_counts ? (thinned_log_counts + b) : nullptr,
            static_cast<uint32_t>(max_thinned_log),
            thinned_log_overflow ? (thinned_log_overflow + b) : nullptr
        };
    }
    __device__ __forceinline__ int max_flog() const { return max_thinned_log; }
};

template <int HAS_HOOK_A, int HAS_HOOK_C, typename = void>
struct WarpHookArgs : WarpRingJumpArgs<0> {
    __device__ __forceinline__ static WarpHookArgs make(const DeviceBatch &, int, double, double = -1.0) {
        return WarpHookArgs{};
    }
    __device__ __forceinline__ const double* lut() const { return nullptr; }
    __device__ __forceinline__ double t_start() const { return 0.0; }
    __device__ __forceinline__ uint64_t jkey() const { return 0ull; }
    __device__ __forceinline__ JumpLogView log_view(int) const {
        return JumpLogView{nullptr, nullptr, nullptr, 0, 0};
    }
    __device__ __forceinline__ WarpJumpL2View l2() const {
        return WarpJumpL2View{nullptr, nullptr, nullptr};
    }
    __device__ __forceinline__ double* rk3_net_a() const { return nullptr; }
    __device__ __forceinline__ double* rk3_net_b() const { return nullptr; }
};

template <typename Unused>
struct WarpHookArgs<1, 0, Unused> : WarpRingJumpArgs<0> {
    const double* coupled_lut;
    __device__ __forceinline__ static WarpHookArgs make(const DeviceBatch &db, int, double, double = -1.0) {
        WarpHookArgs out{};
        out.coupled_lut = db.coupled_lut;
        return out;
    }
    __device__ __forceinline__ const double* lut() const { return coupled_lut; }
    __device__ __forceinline__ double t_start() const { return 0.0; }
    __device__ __forceinline__ uint64_t jkey() const { return 0ull; }
    __device__ __forceinline__ JumpLogView log_view(int) const {
        return JumpLogView{nullptr, nullptr, nullptr, 0, 0};
    }
    __device__ __forceinline__ WarpJumpL2View l2() const {
        return WarpJumpL2View{nullptr, nullptr, nullptr};
    }
    __device__ __forceinline__ double* rk3_net_a() const { return nullptr; }
    __device__ __forceinline__ double* rk3_net_b() const { return nullptr; }
};

template <int HAS_HOOK_A, typename Unused>
struct WarpHookArgs<HAS_HOOK_A, 1, Unused> : WarpRingJumpArgs<coop_ring_cfg::ENABLED> {
    const double* coupled_lut;
    double t_step_start;
    uint64_t cell_key;
    double* jump_log_out;
    int* jump_log_counts;
    int* jump_log_overflow;
    int max_jump_log;
    WarpJumpL2View jump_l2;
    double* rk3_na;
    double* rk3_nb;
    __device__ __forceinline__ static WarpHookArgs make(
        const DeviceBatch &db, int b, double t_start_v, double t_end_v = -1.0
    ) {
        WarpHookArgs out{};
        static_cast<WarpRingJumpArgs<coop_ring_cfg::ENABLED>&>(out) =
            WarpRingJumpArgs<coop_ring_cfg::ENABLED>::make(db, b, t_end_v);
        out.coupled_lut = db.coupled_lut;
        out.t_step_start = t_start_v;
        out.cell_key = db.cell_keys ? db.cell_keys[b] : static_cast<uint64_t>(b);
        out.jump_log_out = db.jump_log_out;
        out.jump_log_counts = db.jump_log_counts;
        out.jump_log_overflow = db.jump_log_overflow;
        out.max_jump_log = db.max_jump_log;
        out.jump_l2 = WarpJumpL2View::for_cell(db.jump_remaining, db.jump_rate, db.jump_fired, b);
        out.rk3_na = db.rk3_net_a ? (db.rk3_net_a + static_cast<size_t>(b) * CHANNELS) : nullptr;
        out.rk3_nb = db.rk3_net_b ? (db.rk3_net_b + static_cast<size_t>(b) * CHANNELS) : nullptr;
        return out;
    }
    __device__ __forceinline__ const double* lut() const { return coupled_lut; }
    __device__ __forceinline__ double t_start() const { return t_step_start; }
    __device__ __forceinline__ uint64_t jkey() const { return cell_key; }
    __device__ __forceinline__ JumpLogView log_view(int b) const {
        return JumpLogView{jump_log_out, jump_log_counts, jump_log_overflow, max_jump_log, b};
    }
    __device__ __forceinline__ WarpJumpL2View l2() const { return jump_l2; }
    __device__ __forceinline__ double* rk3_net_a() const { return rk3_na; }
    __device__ __forceinline__ double* rk3_net_b() const { return rk3_nb; }
};

template <bool TRACK_EXTENTS, bool FAST_LOG, bool ACCUM_PHASES = false>
__device__ __noinline__ int integrate_step_warp(
    int lane,
    WarpSwimSmem &s,
    WarpCellCold &c,
    double dt,
    int subdiv,
    double* __restrict__ reactions_soa,
    double* __restrict__ rc_soa,
    double* __restrict__ rotor_phase_soa,
    double* __restrict__ rotor_phase_e_soa,
    int B,
    int b,
    int decoupled_native_ring,
    WarpHookArgs<HAS_COUPLED_LUT, HAS_DISCRETE_JUMPS> hook_args
) {
    if constexpr (HAS_COUPLED_LUT == 0 && HAS_DISCRETE_JUMPS == 0) {
        (void)hook_args;
    }
    if (lane == 0) s.rc = (dt > 0.0) ? 0 : 1;
    __syncwarp();
    if (s.rc) return s.rc;

    const double q_init = compiled_chemical_charge_warp(lane, s.x);
    if (lane == 0) {
        c.initial.init(c.delta, q_init);
        double mp = c.v[view_minimum_pool_mM];
        #pragma unroll
        for (int i = 0; i < NS; ++i) mp = fmin(mp, c.initial.total[i]);
        c.v[view_minimum_pool_mM] = mp;
        c.v[view_minimum_energy_ratio] = fmin(c.v[view_minimum_energy_ratio], c.initial.total[POOL_EHI] / c.initial.total[POOL_ELO]);
        c.v[view_minimum_acceptor_mM] = fmin(c.v[view_minimum_acceptor_mM], c.initial.total[POOL_O2]);
        c.aux.fill_chem_cw(c.aux.m, c.aux.policy, decoupled_native_ring, s.cw);
        fill_ports(c.initial, c.aux.g, s.p_buf);
    }
    __syncwarp();

    int piv_mask = 0;
    if constexpr (HAS_STOKES_PIVOT != 0) {
        piv_mask = pivot_mask_from_active(c.aux.m.active);
        const int fl0_rc = eval_flux_pivot_warp(
            lane, c.flux_s, c.initial, c.aux.g, 0.5, c.aux.m.active, c.aux.m.shape_ptr(),
            c.start_r, *c.pivot_start_ptr(),
            FAST_LOG ? c.init_logs : nullptr,
            FAST_LOG ? c.init_inv_free : nullptr,
            nullptr, nullptr, nullptr, 2, 0.0,
            c.aux.warm_j_for_mask(piv_mask)
        );
        if (fl0_rc != 0) return fl0_rc;
        if (lane == 0) c.aux.save_warm_j(piv_mask, c.pivot_start_ptr()->j);
        __syncwarp();
    } else {
        (void)piv_mask;
        if (!eval_flux_warp(lane, c.flux_s, c.initial, c.aux.g, 0.5, c.aux.m.cw, c.start_r,
                            c.aux.shaft_j0, c.aux.shaft_j1, c.aux.shaft_cw,
                            FAST_LOG ? c.init_logs : nullptr,
                            FAST_LOG ? c.init_inv_free : nullptr))
            return 2;
    }

    const double drv0 = c.initial.drive();
    const double qf0 = c.initial.redox_fraction();
    if constexpr (HAS_DISCRETE_JUMPS && jump_cfg::REMAINDER_MODE == 1) {
        if (!eval_derivative_warp<0, false, false>(
                lane, s.chem, s.x, s.p_buf, drv0, qf0, s.cw, c.aux.fluctuation, nullptr,
                nullptr, 0, 0, 0.0, nullptr, nullptr, nullptr, hook_args.lut(), nullptr,
                s.jump_hot_ptr()->copies)) {
            return (s.chem.ok < 0) ? (-s.chem.ok) : 3;
        }
    } else if constexpr (HAS_COUPLED_LUT != 0 || ION_READOUT_MODE != 0) {
        if (!eval_derivative_warp<0, false, false>(
                lane, s.chem, s.x, s.p_buf, drv0, qf0, s.cw, c.aux.fluctuation, nullptr,
                nullptr, 0, 0, 0.0, nullptr, nullptr, nullptr, hook_args.lut(), nullptr)) {
            return (s.chem.ok < 0) ? (-s.chem.ok) : 3;
        }
    } else {
        if (!eval_derivative_warp<0, false, false>(
                lane, s.chem, s.x, s.p_buf, drv0, qf0, s.cw, c.aux.fluctuation, nullptr)) {
            return 3;
        }
    }
    for (int i = lane; i < MOL; i += 32) s.pred[i] = s.x[i] + 0.5 * dt * s.chem.d[i];
    for (int i = lane; i < NS; i += 32) c.half[i] = c.delta[i] + 0.5 * dt * c.start_r.cell[i];
    __syncwarp();

    const double q_mid_chem = compiled_chemical_charge_warp(lane, s.pred);
    if (lane == 0) {
        #pragma unroll
        for (int k = 0; k < BND; ++k) {
            if (!c_port_external[k]) c.half[c_port_map[k]] += 0.0005 * dt * s.chem.d[MOL + k];
        }
        c.middle.init(c.half, q_mid_chem);
        double mp = c.v[view_minimum_pool_mM];
        #pragma unroll
        for (int i = 0; i < NS; ++i) mp = fmin(mp, c.middle.total[i]);
        c.v[view_minimum_pool_mM] = mp;
        c.v[view_minimum_energy_ratio] = fmin(c.v[view_minimum_energy_ratio], c.middle.total[POOL_EHI] / c.middle.total[POOL_ELO]);
        c.v[view_minimum_acceptor_mM] = fmin(c.v[view_minimum_acceptor_mM], c.middle.total[POOL_O2]);
        fill_ports(c.middle, c.aux.g, s.p_buf);
        #pragma unroll
        for (int k = 0; k < BND; ++k) s.corr[k] = 0.0;
        s.disc_signal = s.disc_body = s.disc_exchange = 0.0;
    }
    __syncwarp();
    if constexpr (FAST_LOG) {
        for (int i = lane; i < BND; i += 32) s.log_p[i] = log(s.p_buf[i]);
        __syncwarp();
    }

    double mid_omega[ACCUM_PHASES ? N_SHAFTS : 1];
    double mid_spin = 0.0;
    if constexpr (HAS_STOKES_PIVOT != 0) {
        PivotPoint &pmid = *c.pivot_mid_ptr();
        double shape_mid[2];
        double mid_dt_pivot = 0.0;
        stokes_pivot_predict_midpoint_shape(
            c.aux.m.shape_ptr(), *c.pivot_start_ptr(), dt, shape_mid, mid_dt_pivot
        );
        const int fl1_rc = eval_flux_pivot_warp(
            lane, c.flux_s, c.middle, c.aux.g, 0.5, c.aux.m.active, shape_mid,
            c.mid_r, pmid,
            nullptr, nullptr,
            FAST_LOG ? c.initial.free_c : nullptr,
            FAST_LOG ? c.init_logs : nullptr,
            FAST_LOG ? c.init_inv_free : nullptr,
            4, mid_dt_pivot,
            c.aux.warm_j_for_mask(piv_mask)
        );
        if (fl1_rc != 0) return fl1_rc;
        if (lane == 0) {
            c.aux.save_warm_j(piv_mask, pmid.j);
            if constexpr (ACCUM_PHASES) {
                #pragma unroll
                for (int k = 0; k < N_SHAFTS; ++k) mid_omega[k] = pmid.rel_omega[k];
                mid_spin = pmid.roll_rate;
            }
        }
        if constexpr (!ACCUM_PHASES) {
            (void)mid_omega; (void)mid_spin;
        }
        __syncwarp();
    } else {
        if constexpr (ACCUM_PHASES) {
            if (!eval_flux_warp_phases(lane, c.flux_s, c.middle, c.aux.g, 0.5, c.aux.m.cw, c.mid_r,
                                       c.aux.shaft_j0, c.aux.shaft_j1, c.aux.shaft_cw,
                                       nullptr, nullptr,
                                       FAST_LOG ? c.initial.free_c : nullptr,
                                       FAST_LOG ? c.init_logs : nullptr,
                                       FAST_LOG ? c.init_inv_free : nullptr,
                                       mid_omega, &mid_spin))
                return 4;
        } else {
            (void)mid_omega; (void)mid_spin;
            if (!eval_flux_warp(lane, c.flux_s, c.middle, c.aux.g, 0.5, c.aux.m.cw, c.mid_r,
                                c.aux.shaft_j0, c.aux.shaft_j1, c.aux.shaft_cw,
                                nullptr, nullptr,
                                FAST_LOG ? c.initial.free_c : nullptr,
                                FAST_LOG ? c.init_logs : nullptr,
                                FAST_LOG ? c.init_inv_free : nullptr))
                return 4;
        }
    }

    const double h_chem = dt / subdiv;
    const double pmf_mid = c.middle.drive();
    const double q_mid = c.middle.redox_fraction();
    const double chem_scale = 0.001 * gibbs_scale;

    constexpr int STAGE_B_NET = TRACK_EXTENTS ? 2 : 0;
    if constexpr (HAS_DISCRETE_JUMPS != 0) {
        (void)chem_scale;
        const JumpLogView log_view = hook_args.log_view(b);
        const uint64_t jkey = hook_args.jkey();
        const double t_step_start = hook_args.t_start();
        const double* coupled_lut = hook_args.lut();

        struct WarpContRhs {
            WarpChemSmem &sm;
            const double* __restrict__ p_buf;
            const double* __restrict__ log_p;
            const double* __restrict__ cw;
            const double* __restrict__ x_ref;
            const double* __restrict__ log_ref;
            double pmf_mid;
            double q_mid;
            double fluctuation;
            const double* __restrict__ coupled_lut;
            double* __restrict__ reactions_soa;
            double* __restrict__ rc_soa;
            int B;
            int b;
            const int32_t* __restrict__ copies;

            __device__ __forceinline__ int eval_predict(
                int l, const double* __restrict__ x_in, double* __restrict__ d_out
            ) const {
                (void)d_out;
                if (!eval_derivative_warp<0, false, false>(
                        l, sm, x_in, p_buf, pmf_mid, q_mid, cw, fluctuation, nullptr,
                        nullptr, 0, 0, 0.0, nullptr, nullptr, nullptr, coupled_lut, nullptr,
                        copies)) {
                    return (sm.ok < 0) ? (-sm.ok) : 6;
                }
                return 0;
            }

            __device__ __forceinline__ int eval_midpoint(
                int l, const double* __restrict__ x_mid, double* __restrict__ d_out,
                double h_sub, double &heat_b, double &work_b
            ) const {
                (void)d_out;
                if (!eval_derivative_warp<STAGE_B_NET, true, FAST_LOG>(
                        l, sm, x_mid, p_buf, pmf_mid, q_mid, cw, fluctuation,
                        TRACK_EXTENTS ? reactions_soa : nullptr,
                        TRACK_EXTENTS ? rc_soa : nullptr, B, b, h_sub,
                        FAST_LOG ? x_ref : nullptr,
                        FAST_LOG ? log_ref : nullptr,
                        FAST_LOG ? log_p : nullptr,
                        coupled_lut, nullptr, copies)) {
                    return (sm.ok < 0) ? (-sm.ok) : 7;
                }
                heat_b = sm.heat;
                work_b = sm.work;
                return 0;
            }

            __device__ __forceinline__ int eval_stage(
                int l, const double* __restrict__ x_in, double* __restrict__ d_out,
                double* __restrict__ net_stage, double &heat_out, double &work_out
            ) const {
                (void)d_out;
                constexpr int RK3_STAGE_NET = TRACK_EXTENTS ? 1 : 0;
                if (!eval_derivative_warp<RK3_STAGE_NET, true, FAST_LOG>(
                        l, sm, x_in, p_buf, pmf_mid, q_mid, cw, fluctuation,
                        TRACK_EXTENTS ? net_stage : nullptr,
                        nullptr, 0, 0, 0.0,
                        FAST_LOG ? x_ref : nullptr,
                        FAST_LOG ? log_ref : nullptr,
                        FAST_LOG ? log_p : nullptr,
                        coupled_lut, nullptr, copies)) {
                    return (sm.ok < 0) ? (-sm.ok) : 7;
                }
                heat_out = sm.heat;
                work_out = sm.work;
                return 0;
            }
        };

        WarpContRhs cont_rhs{
            s.chem, s.p_buf, s.log_p, s.cw, s.x, c.log_x,
            pmf_mid, q_mid, c.aux.fluctuation, coupled_lut,
            reactions_soa, rc_soa, B, b, s.jump_hot_ptr()->copies
        };

        auto group_mod = [&](int l, const double* __restrict__ x_mid,
                             const double* __restrict__ pm, WarpJumpHotSmem &js) -> int {
            double cshift = 0.0;
            bool use_cshift = false;
            if constexpr (ION_READOUT_MODE == ION_READOUT_SPLIT_BOUND_FRACTION) {
                int ok_s = 1;
                if (l == 0) {
                    ok_s = compute_split_ion_pmf_shift(x_mid, pm, pmf_mid, cshift) ? 1 : 0;
                }
                ok_s = __shfl_sync(0xffffffffu, ok_s, 0);
                if (!ok_s) return ERR_JUMP_STEP_FAILED;
                cshift = __shfl_sync(0xffffffffu, cshift, 0);
                use_cshift = true;
            }
            HookACoupledAdapter adapter{coupled_lut};
            return eval_jump_group_modifiers_warp(
                l, x_mid, pm, pmf_mid, q_mid, c.aux.fluctuation, js, adapter, use_cshift, cshift
            );
        };

        for (int j = 0; j < subdiv; ++j) {
            const double t_j_start = t_step_start + static_cast<double>(j) * h_chem;
            int j_rc_code = 0;
            if constexpr (coop_ring_cfg::ENABLED != 0) {
                const double t_end_raw = hook_args.t_end();
                const double t_end_eff = (t_end_raw >= 0.0) ? t_end_raw : (t_step_start + dt);
                const double t_j_end = (j + 1 < subdiv)
                    ? (t_step_start + static_cast<double>(j + 1) * h_chem)
                    : t_end_eff;
                ThinningLogView flog_view = hook_args.make_flog(b);
                ThinningLogView* flog_ptr = (hook_args.max_flog() > 0) ? &flog_view : nullptr;
                RingJumpCtx<1, ThinningTracker, ThinningLogView> ring_ctx{
                    c.aux.ring_states_ptr(),
                    s.cw,
                    hook_args.ring_weight(),
                    hook_args.switch_log(),
                    c.aux.policy,
                    c.aux.thinning_ptr(),
                    flog_ptr,
                    c.aux.switch_heat_tot_ptr(),
                    c.aux.switch_heat_err_ptr(),
                    c.aux.switch_dG_tot_ptr(),
                    c.aux.switch_dG_err_ptr(),
                    t_j_end
                };
                j_rc_code = step_hybrid_discrete_jump_warp<TRACK_EXTENTS, FAST_LOG>(
                    lane, *s.jump_hot_ptr(), hook_args.l2(),
                    h_chem, t_j_start,
                    s.x, c.xc, c.log_x, c.inv_x, s.pred, s.chem.d,
                    s.p_buf, FAST_LOG ? s.log_p : nullptr,
                    s.corr, s.disc_signal, s.disc_exchange,
                    c.v[view_additional_bath_pJ], c.err[view_additional_bath_pJ],
                    c.aux.signal_mid, c.aux.signal_mid_e,
                    c.v[view_minimum_biochemical_uM],
                    TRACK_EXTENTS ? reactions_soa : nullptr,
                    TRACK_EXTENTS ? rc_soa : nullptr,
                    B, b, jkey, *c.aux.jump_stats_ptr(), log_view,
                    cont_rhs, group_mod,
                    s.rk3_ptr(), hook_args.rk3_net_a(), hook_args.rk3_net_b(), ring_ctx
                );
            } else {
                j_rc_code = step_hybrid_discrete_jump_warp<TRACK_EXTENTS, FAST_LOG>(
                    lane, *s.jump_hot_ptr(), hook_args.l2(),
                    h_chem, t_j_start,
                    s.x, c.xc, c.log_x, c.inv_x, s.pred, s.chem.d,
                    s.p_buf, FAST_LOG ? s.log_p : nullptr,
                    s.corr, s.disc_signal, s.disc_exchange,
                    c.v[view_additional_bath_pJ], c.err[view_additional_bath_pJ],
                    c.aux.signal_mid, c.aux.signal_mid_e,
                    c.v[view_minimum_biochemical_uM],
                    TRACK_EXTENTS ? reactions_soa : nullptr,
                    TRACK_EXTENTS ? rc_soa : nullptr,
                    B, b, jkey, *c.aux.jump_stats_ptr(), log_view,
                    cont_rhs, group_mod,
                    s.rk3_ptr(), hook_args.rk3_net_a(), hook_args.rk3_net_b()
                );
            }
            if (j_rc_code != 0) return j_rc_code;
        }
    } else {
    for (int j = 0; j < subdiv; ++j) {
        if constexpr (HAS_COUPLED_LUT != 0 || ION_READOUT_MODE != 0) {
            if (!eval_derivative_warp<0, false, false>(
                    lane, s.chem, s.x, s.p_buf, pmf_mid, q_mid, s.cw, c.aux.fluctuation, nullptr,
                    nullptr, 0, 0, 0.0, nullptr, nullptr, nullptr, hook_args.lut(), nullptr))
                return (s.chem.ok < 0) ? (-s.chem.ok) : 6;
        } else {
            if (!eval_derivative_warp<0, false, false>(
                    lane, s.chem, s.x, s.p_buf, pmf_mid, q_mid, s.cw, c.aux.fluctuation, nullptr))
                return 6;
        }
        for (int i = lane; i < MOL; i += 32) s.pred[i] = s.x[i] + 0.5 * h_chem * s.chem.d[i];
        __syncwarp();

        if constexpr (HAS_COUPLED_LUT != 0 || ION_READOUT_MODE != 0) {
            if (!eval_derivative_warp<STAGE_B_NET, true, FAST_LOG>(
                    lane, s.chem, s.pred, s.p_buf, pmf_mid, q_mid, s.cw, c.aux.fluctuation,
                    TRACK_EXTENTS ? reactions_soa : nullptr,
                    TRACK_EXTENTS ? rc_soa : nullptr, B, b, h_chem,
                    FAST_LOG ? s.x : nullptr,
                    FAST_LOG ? c.log_x : nullptr,
                    FAST_LOG ? s.log_p : nullptr,
                    hook_args.lut(), nullptr))
                return (s.chem.ok < 0) ? (-s.chem.ok) : 7;
        } else {
            if (!eval_derivative_warp<STAGE_B_NET, true, FAST_LOG>(
                    lane, s.chem, s.pred, s.p_buf, pmf_mid, q_mid, s.cw, c.aux.fluctuation,
                    TRACK_EXTENTS ? reactions_soa : nullptr,
                    TRACK_EXTENTS ? rc_soa : nullptr, B, b, h_chem,
                    FAST_LOG ? s.x : nullptr,
                    FAST_LOG ? c.log_x : nullptr,
                    FAST_LOG ? s.log_p : nullptr))
                return 7;
        }

        double local_hsum = 0.0;
        double local_heat_b_mol = 0.0;
        double local_min_bio = INF_D;
        int local_ok = 1;
        for (int i = lane; i < MOL; i += 32) {
            const double di = s.chem.d[i];
            const double xi_old = s.x[i];
            const double pi = s.pred[i];
            if constexpr (FAST_LOG) {
                const double lxi = c.log_x[i];
                const double inv_xi = c.inv_x[i];
                if constexpr (HAS_SWITCH_RINGS != 0 && ring_cfg::ALLOW_ZERO_RING != 0) {
                    const bool ring_slot = is_ring_slot(i);
                    if (di != 0.0) {
                        const double dx_i = h_chem * di;
                        if (ring_slot) {
                            const double ly_mid = fast_log_at_point_allow_zero(pi, xi_old, lxi, inv_xi);
                            local_heat_b_mol -= di * (c_signal_mu[i] + ly_mid);
                            double ml = 0.0;
                            if (!mean_log_allow_zero_cached(xi_old, lxi, inv_xi, dx_i, ml)) {
                                local_ok = 0;
                            } else {
                                local_hsum -= di * (c_signal_mu[i] + ml);
                            }
                        } else {
                            const double u_mid = (pi - xi_old) * inv_xi;
                            const double ly_mid = (fabs(u_mid) < 1.0e-3) ? (lxi + fast_log1p_small(u_mid)) : log(pi);
                            local_heat_b_mol -= di * (c_signal_mu[i] + ly_mid);
                            const double ml = mean_log_from_cached_inv(lxi, inv_xi, dx_i);
                            local_hsum -= di * (c_signal_mu[i] + ml);
                        }
                    }
                    plus(s.x[i], c.xc[i], h_chem * di);
                    const double xi_new = s.x[i];
                    if (!is_valid_species_conc(i, xi_new)) local_ok = 0;
                    if (!ring_slot) {
                        local_min_bio = fmin(local_min_bio, fmin(xi_new, pi));
                        const double u_new = (xi_new - xi_old) * inv_xi;
                        if (fabs(u_new) < 1.0e-3) {
                            c.log_x[i] = lxi + fast_log1p_small(u_new);
                            const double r1 = inv_xi * (1.0 - u_new * (1.0 - u_new));
                            c.inv_x[i] = r1 * (2.0 - xi_new * r1);
                        } else {
                            c.log_x[i] = log(xi_new);
                            c.inv_x[i] = 1.0 / xi_new;
                        }
                    } else if (di != 0.0 && local_ok) {
                        update_cached_log_inv_allow_zero(xi_new, xi_old, lxi, inv_xi, c.log_x[i], c.inv_x[i]);
                    }
                } else {
                    if (di != 0.0) {
                        const double u_mid = (pi - xi_old) * inv_xi;
                        const double ly_mid = (fabs(u_mid) < 1.0e-3) ? (lxi + fast_log1p_small(u_mid)) : log(pi);
                        local_heat_b_mol -= di * (c_signal_mu[i] + ly_mid);
                        const double ml = mean_log_from_cached_inv(lxi, inv_xi, h_chem * di);
                        local_hsum -= di * (c_signal_mu[i] + ml);
                    }
                    plus(s.x[i], c.xc[i], h_chem * di);
                    const double xi_new = s.x[i];
                    if (!is_valid_species_conc(i, xi_new)) local_ok = 0;
                    local_min_bio = fmin(local_min_bio, fmin(xi_new, pi));
                    const double u_new = (xi_new - xi_old) * inv_xi;
                    if (fabs(u_new) < 1.0e-3) {
                        c.log_x[i] = lxi + fast_log1p_small(u_new);
                        const double r1 = inv_xi * (1.0 - u_new * (1.0 - u_new));
                        c.inv_x[i] = r1 * (2.0 - xi_new * r1);
                    } else {
                        c.log_x[i] = log(xi_new);
                        c.inv_x[i] = 1.0 / xi_new;
                    }
                }
            } else {
                if constexpr (HAS_SWITCH_RINGS != 0 && ring_cfg::ALLOW_ZERO_RING != 0) {
                    const bool ring_slot = is_ring_slot(i);
                    if (di != 0.0) {
                        if (ring_slot) {
                            double ml = 0.0;
                            if (!mean_log_allow_zero_exact(xi_old, h_chem * di, ml)) {
                                local_ok = 0;
                            } else {
                                local_hsum -= di * (c_signal_mu[i] + ml);
                            }
                        } else {
                            local_hsum -= di * (c_signal_mu[i] + mean_log(xi_old, h_chem * di));
                        }
                    }
                    plus(s.x[i], c.xc[i], h_chem * di);
                    const double xi_new = s.x[i];
                    if (!is_valid_species_conc(i, xi_new)) local_ok = 0;
                    if (!ring_slot) local_min_bio = fmin(local_min_bio, fmin(xi_new, pi));
                } else {
                    if (di != 0.0) {
                        local_hsum -= di * (c_signal_mu[i] + mean_log(xi_old, h_chem * di));
                    }
                    plus(s.x[i], c.xc[i], h_chem * di);
                    const double xi_new = s.x[i];
                    if (!is_valid_species_conc(i, xi_new)) local_ok = 0;
                    local_min_bio = fmin(local_min_bio, fmin(xi_new, pi));
                }
            }
        }
        if (!__all_sync(0xffffffffu, local_ok)) return 8;
        const double hsum = warp_sum(local_hsum);
        const double heat_b_mol = FAST_LOG ? warp_sum(local_heat_b_mol) : 0.0;
        const double min_bio = warp_min(local_min_bio);
        if (lane == 0) {
            double hb = s.chem.heat;
            if constexpr (FAST_LOG) {
                hb += chem_scale * heat_b_mol;
                if (!(hb >= -1.0e-13 && isfinite(hb))) s.rc = 7;
            }
            c.v[view_minimum_biochemical_uM] = fmin(c.v[view_minimum_biochemical_uM], min_bio);
            s.disc_signal += chem_scale * h_chem * hsum;
            #pragma unroll
            for (int k = 0; k < BND; ++k) s.corr[k] += 0.001 * h_chem * s.chem.d[MOL + k];
            plus(c.aux.signal_mid, c.aux.signal_mid_e, h_chem * hb);
            s.disc_exchange += h_chem * s.chem.work;
            plus(c.v[view_additional_bath_pJ], c.err[view_additional_bath_pJ], h_chem * s.chem.work);
        }
        __syncwarp();
        if (s.rc) return s.rc;
    }
    }

    for (int i = lane; i < NS; i += 32) plus(c.delta[i], c.dc[i], dt * c.mid_r.cell[i]);
    for (int i = lane; i < NR; i += 32) plus(c.ext[i], c.ec[i], dt * c.mid_r.cycle[i]);
    __syncwarp();

    if (lane == 0) {
        #pragma unroll
        for (int i = 0; i < BND; ++i) {
            if (!c_port_external[i]) {
                const int k = c_port_map[i];
                plus(c.delta[k], c.dc[k], s.corr[i]);
            }
        }
        if constexpr (HAS_STOKES_PIVOT != 0) {
            const PivotPoint &pmid = *c.pivot_mid_ptr();
            double d_storage_pJ = 0.0, step_hinge_heat_pJ = 0.0;
            stokes_pivot_travel(
                c.aux.m.x, c.aux.m.h, c.aux.m.tangent, c.aux.m.shape_ptr(), pmid, dt,
                d_storage_pJ, step_hinge_heat_pJ
            );
            c.aux.m.free_time += dt;
            const double k_eff = detail::pivot_effective_hinge_stiffness();
            if (k_eff > 0.0 && pivot_visco_tau_s > 0.0) {
                c.mid_r.work = pmid.fluid_viscous_pJ_s + (step_hinge_heat_pJ + d_storage_pJ) / dt;
                c.aux.add_hinge_heat(step_hinge_heat_pJ);
                const double s0 = c.aux.m.shape_at(0), s1 = c.aux.m.shape_at(1);
                c.aux.set_elastic_storage(0.5 * k_eff * (s0 * s0 + s1 * s1) * kb_pJ);
            }
        } else {
            c.aux.m.advance_motion(dt, c.mid_r.speed);
        }
        if constexpr (ACCUM_PHASES) {
            SoA rp{rotor_phase_soa + b, B}, rpe{rotor_phase_e_soa + b, B};
            #pragma unroll
            for (int k = 0; k < N_SHAFTS; ++k) plus_soa(rp, rpe, k, dt * mid_omega[k]);
            plus_soa(rp, rpe, N_SHAFTS, dt * mid_spin);
        }
        plus(c.v[view_distance_um], c.err[view_distance_um], dt * c.mid_r.speed);
        plus(c.v[view_exposure_uM_s], c.err[view_exposure_uM_s], dt * c.aux.g * 1000.0);
        plus(c.v[view_leak_mM], c.err[view_leak_mM], dt * c.mid_r.leak);
        plus(c.v[view_shaft_mM], c.err[view_shaft_mM], dt * c.mid_r.shaft);
        plus(c.aux.body_mid, c.aux.body_mid_e, dt * c.mid_r.heat);
    }
    __syncwarp();

    channel_heat_physical_warp(
        lane, c.ch_mu, c.ch_shift, c.initial, c.mid_r, s.corr, dt,
        s.disc_body, s.disc_signal, s.disc_exchange,
        FAST_LOG ? c.init_logs : nullptr,
        FAST_LOG ? c.init_inv_free : nullptr
    );
    __syncwarp();

    if (lane == 0) {
        if (!isfinite(s.disc_body + s.disc_signal)) { s.rc = 19; }
        else {
            if constexpr (HAS_DISCRETE_JUMPS != 0) {
                c.aux.lowest_channel_heat = fmin(c.aux.lowest_channel_heat, s.disc_body);
            } else {
                c.aux.lowest_channel_heat = fmin(c.aux.lowest_channel_heat, fmin(s.disc_body, s.disc_signal));
            }
            if (c.aux.lowest_channel_heat < -1.0e-13) { s.rc = 20; }
            else {
                plus(c.v[view_body_heat_pJ], c.err[view_body_heat_pJ], s.disc_body);
                plus(c.v[view_reaction_heat_pJ], c.err[view_reaction_heat_pJ], s.disc_signal);
                plus(c.v[view_bath_pJ], c.err[view_bath_pJ], dt * c.mid_r.boundary);
                const double lg_uM = log(c.aux.g * 1000.0);
                plus(c.v[view_reference_log_substrate], c.err[view_reference_log_substrate], dt * c.mid_r.field_debit * lg_uM);
                if constexpr (IDX_FIELD_PORT >= MOL) {
                    plus(c.v[view_molecular_log_substrate], c.err[view_molecular_log_substrate], -s.corr[IDX_FIELD_PORT - MOL] * lg_uM);
                    plus(c.v[view_molecular_substrate_mM], c.err[view_molecular_substrate_mM], -s.corr[IDX_FIELD_PORT - MOL]);
                }
                plus(c.v[view_fluid_heat_pJ], c.err[view_fluid_heat_pJ], dt * c.mid_r.viscous);
                plus(c.v[view_shaft_work_pJ], c.err[view_shaft_work_pJ], dt * c.mid_r.work);
                c.v[view_minimum_step_heat_pJ] = fmin(c.v[view_minimum_step_heat_pJ], dt * c.mid_r.min_heat);
                c.v[view_speed_um_s] = c.mid_r.speed;
                c.v[view_last_dt_s] = dt;
                c.v[view_substeps] += 1.0;
            }
        }
    }
    __syncwarp();
    return s.rc;
}

template <bool TRACK_EXTENTS, bool FAST_LOG, bool ACCUM_PHASES = false>
__global__ void k_advance_issues_warp(
    DeviceBatch db,
    int frame_start,
    int frame_count,
    double h_phys,
    int step_ticks,
    int exchange_ticks,
    int chem_subdiv,
    const double* __restrict__ step_bath = nullptr,
    int bath_stride = 0,
    int allow_finalize = 1,
    double* __restrict__ step_pos_out = nullptr,
    double* __restrict__ step_heading_out = nullptr,
    double* __restrict__ step_uptake_out = nullptr,
    int* __restrict__ step_err_out = nullptr
) {
    extern __shared__ unsigned char smem_raw[];
    WarpSwimSmem* sm_arr = reinterpret_cast<WarpSwimSmem*>(smem_raw);
    const int warp_local = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * (blockDim.x >> 5) + warp_local;
    if (b >= db.B) return;

    const int B = db.B;
    WarpSwimSmem &s = sm_arr[warp_local];
    WarpCellCold &c = db.warp_cold[b];

    if (frame_start == 0) {
        if (lane == 0) c.aux = db.aux[b];
        __syncwarp();
        if (c.aux.err_code != 0) {
            if (lane == 0 && step_err_out) step_err_out[b] = c.aux.err_code;
            return;
        }

        for (int i = lane; i < MOL; i += 32) {
            const size_t idx = static_cast<size_t>(i) * B + b;
            c.xc[i] = db.xc[idx];
            if constexpr (FAST_LOG) {
                c.log_x[i] = db.log_x[idx];
                c.inv_x[i] = db.inv_x[idx];
            }
        }
        for (int i = lane; i < NS; i += 32) {
            const size_t idx = static_cast<size_t>(i) * B + b;
            c.delta[i] = db.delta[idx];
            c.dc[i] = db.dc[idx];
        }
        for (int i = lane; i < NR; i += 32) {
            const size_t idx = static_cast<size_t>(i) * B + b;
            c.ext[i] = db.ext[idx];
            c.ec[i] = db.ec[idx];
        }
        for (int i = lane; i < view_COUNT; i += 32) {
            const size_t idx = static_cast<size_t>(i) * B + b;
            c.v[i] = db.v[idx];
            c.err[i] = db.err[idx];
        }
        if constexpr (HAS_ACTIVE_REFRESH_QUEUE != 0) {
            if (lane == 0 && db.refresh_queues) {
                *c.refresh_ptr() = db.refresh_queues[b];
            }
        }
    } else {
        int err_init = (lane == 0) ? c.aux.err_code : 0;
        err_init = __shfl_sync(0xffffffffu, err_init, 0);
        if (err_init != 0) {
            if (lane == 0 && step_err_out) step_err_out[b] = err_init;
            return;
        }
    }

    for (int i = lane; i < MOL; i += 32) {
        s.x[i] = db.x[static_cast<size_t>(i) * B + b];
    }
    if constexpr (HAS_DISCRETE_JUMPS != 0) {
        load_jump_hot_smem_warp(
            lane, *s.jump_hot_ptr(), db.jump_copies, db.jump_rem_conc, B, b
        );
    }
    if ((frame_start & 1) != 0 && lane < N_SHAFTS) {
        s.cmd[lane] = db.cmd[static_cast<ptrdiff_t>(lane) * B + b];
    }
    __syncwarp();

    const int m_begin = db.mark_offsets[b];
    const int m_count = db.mark_offsets[b + 1] - m_begin;
    const double* marks_b = db.marks + static_cast<size_t>(m_begin) * EVENT_COLUMNS;
    const int half_ticks = step_ticks / 2;
    [[maybe_unused]] double min_ref_t = INF_D;
    if constexpr (HAS_ACTIVE_REFRESH_QUEUE != 0) {
        if (lane == 0) {
            int s_tmp = -1;
            if (!db.refresh_queues || !c.refresh_ptr()->peek_next(min_ref_t, s_tmp)) {
                min_ref_t = INF_D;
            }
        }
        min_ref_t = __shfl_sync(0xffffffffu, min_ref_t, 0);
    }

    for (int df = 0; df < frame_count && c.aux.err_code == 0; ++df) {
        const int fr = frame_start + df;
        const int issue = fr >> 1;
        const int half_idx = fr & 1;

        bool is_forced = false;
        if (step_bath) {
            const double b_uM = step_bath[bath_stride ? (static_cast<size_t>(df) * B + b) : b];
            if (!(isfinite(b_uM) && b_uM > 0.0)) {
                if (lane == 0) c.aux.err_code = 17;
            } else {
                is_forced = true;
                if (lane == 0) c.aux.g = b_uM * 0.001;
            }
        } else if (lane == 0) {
            const double lv_uM = (c.aux.sign == 0 && c.aux.has_levels && db.levels)
                ? db.levels[static_cast<size_t>(b) * db.n_frames + fr] : 0.0;
            if (lv_uM > 0.0) {
                is_forced = true;
                c.aux.g = lv_uM * 0.001;
            } else if (fr > 0) {
                const int frame_tick = issue * step_ticks + half_idx * half_ticks;
                const double edge_start = frame_tick * h_phys;
                c.aux.g = eval_cell_exch_g_mM(
                    db, b, c.aux, c.v[view_speed_um_s], exchange_ticks * h_phys, edge_start,
                    frame_tick / exchange_ticks
                );
                if (!(isfinite(c.aux.g) && c.aux.g > 0.0)) {
                    c.aux.err_code = 17;
                }
            }
        }
        if (lane == 0 && c.aux.err_code == 0 && db.exch_bath_out) {
            const int frame_exch = (issue * step_ticks + half_idx * half_ticks) / exchange_ticks;
            if (frame_exch <= db.n_total_exch) {
                db.exch_bath_out[static_cast<size_t>(b) * (db.n_total_exch + 1) + frame_exch] =
                    c.aux.g * 1000.0;
            }
        }
        __syncwarp();
        if (c.aux.err_code != 0) break;

        if (half_idx == 0) {
            if (lane == 0) {
                if (!issue_command_device(db, b, issue, s.x, c.aux.g, s.cmd)) {
                    c.aux.err_code = 21;
                }
            }
            if constexpr (FAST_LOG) {
                if constexpr (HAS_DISCRETE_JUMPS && jump_cfg::REMAINDER_MODE == 1) {
                    for (int i = lane; i < MOL; i += 32) {
                        const double ri = continuous_conc(s.x, s.jump_hot_ptr()->copies, i);
                        if constexpr (HAS_SWITCH_RINGS != 0 && ring_cfg::ALLOW_ZERO_RING != 0) {
                            c.log_x[i] = (ri > 0.0) ? log(ri) : 0.0;
                            c.inv_x[i] = (ri > 0.0) ? (1.0 / ri) : 0.0;
                        } else {
                            c.log_x[i] = log(ri);
                            c.inv_x[i] = 1.0 / ri;
                        }
                    }
                } else {
                    for (int i = lane; i < MOL; i += 32) {
                        const double xi = s.x[i];
                        if constexpr (HAS_SWITCH_RINGS != 0 && ring_cfg::ALLOW_ZERO_RING != 0) {
                            c.log_x[i] = (xi > 0.0) ? log(xi) : 0.0;
                            c.inv_x[i] = (xi > 0.0) ? (1.0 / xi) : 0.0;
                        } else {
                            c.log_x[i] = log(xi);
                            c.inv_x[i] = 1.0 / xi;
                        }
                    }
                }
            }
            __syncwarp();
            if (c.aux.err_code != 0) break;
        }

        for (int j_sub = 0; j_sub < half_ticks && c.aux.err_code == 0; j_sub += exchange_ticks) {
            const int j = half_idx * half_ticks + j_sub;
            const int tick_from = issue * step_ticks + j;
            const int tick_last = tick_from + exchange_ticks;

            double t = tick_from * h_phys;
            for (int ti = tick_from + 1; ti <= tick_last && c.aux.err_code == 0; ++ti) {
                if (lane == 0) {
                    c.aux.fluctuation =
                        db.noise[static_cast<size_t>(b) * (db.n_kicks + 1) + (ti - 1) / step_ticks];
                }
                __syncwarp();
                const double edge = ti * h_phys;
                while (t < edge && c.aux.err_code == 0) {
                    const double t_mark = (c.aux.mark < m_count)
                        ? marks_b[c.aux.mark * EVENT_COLUMNS] : INF_D;
                    const double t_exp = (c.aux.m.remaining > 0.0) ? (t + c.aux.m.remaining) : INF_D;
                    double subedge = edge;
                    if (db.post_switch_substep_factor > 1) {
                        const double step_sub = h_phys / static_cast<double>(db.post_switch_substep_factor);
                        if (t < c.aux.post_switch_until_s && (edge - t) > step_sub * (1.0 + 1.0e-8)) {
                            subedge = t + step_sub;
                        }
                    }
                    double next = fmin(subedge, fmin(t_mark, t_exp));
                    if constexpr (HAS_ACTIVE_REFRESH_QUEUE != 0) {
                        next = fmin(next, min_ref_t);
                    }
                    if (next < t || (next == t && next != t_exp)) {
                        if (lane == 0) c.aux.err_code = 18;
                        __syncwarp();
                        break;
                    }
                    if (next > t) {
                        const auto hook_args =
                            WarpHookArgs<HAS_COUPLED_LUT, HAS_DISCRETE_JUMPS>::make(db, b, t, next);
                        const int rc = integrate_step_warp<TRACK_EXTENTS, FAST_LOG, ACCUM_PHASES>(
                            lane, s, c, next - t, chem_subdiv, db.reactions, db.rc,
                            db.rotor_phase, db.rotor_phase_e, B, b, db.decoupled_native_ring, hook_args
                        );
                        if (rc != 0) {
                            if (lane == 0) c.aux.err_code = rc;
                            __syncwarp();
                            break;
                        }
                    }
                    t = next;
                    if (lane == 0) {
                        if (t == t_exp) {
                            c.aux.m.remaining = 0.0;
                            c.v[view_arc_ends] += 1.0;
                        }
                        if (t == edge && (ti % step_ticks == 0)) {
                            const double kick_val =
                                db.kicks[static_cast<size_t>(b) * db.n_kicks + (ti / step_ticks - 1)];
                            if constexpr (HAS_STOKES_PIVOT != 0) {
                                const double dtheta = 2.0 * asin(
                                    fmin(1.0, sqrt(0.5 * (-expm1(-2.0 * diffusion * c.aux.m.free_time))))
                                );
                                stokes_pivot_kick(c.aux.m.h, c.aux.m.tangent, dtheta, kick_val);
                                c.aux.m.free_time = 0.0;
                            } else {
                                c.aux.m.kick(kick_val);
                            }
                        }
                        if constexpr (HAS_ACTIVE_REFRESH_QUEUE != 0) {
                            if (t >= min_ref_t && c.aux.err_code == 0 && db.refresh_queues) {
                                double next_ref = INF_D;
                                const int r_rc = process_refresh_events_at_time<TRACK_EXTENTS, FAST_LOG>(
                                    s.x, c.xc, c.log_x, c.inv_x, c.v, c.err, c.aux, *c.refresh_ptr(), db, b, t,
                                    &next_ref
                                );
                                if (r_rc != 0) c.aux.err_code = r_rc;
                                else min_ref_t = next_ref;
                            }
                        }
                        while (c.aux.err_code == 0 && c.aux.mark < m_count && t == marks_b[c.aux.mark * EVENT_COLUMNS]) {
                            double* ev_out = db.events_out
                                ? (db.events_out + static_cast<size_t>(m_begin + c.aux.mark) * event_COUNT)
                                : nullptr;
                            double* sw_ev = db.switch_events_out
                                ? (db.switch_events_out + static_cast<size_t>(b) * db.max_switch_events * 4)
                                : nullptr;
                            int* sw_cnt = db.switch_counts_out ? (db.switch_counts_out + b) : nullptr;
                            const int old_cw = c.aux.m.cw;
                            int rc = 0;
                            if constexpr (HAS_SWITCH_RINGS != 0) {
                                if (c.aux.policy == RING_POLICY_REVERSIBLE_MARK_SWITCH ||
                                    c.aux.policy == RING_POLICY_IMPOSED_DIRECTION_TAPE) {
                                    const int32_t* dir_in_b = db.direction_tape_in
                                        ? (db.direction_tape_in + m_begin) : nullptr;
                                    int32_t* dir_out_b = db.direction_tape_out
                                        ? (db.direction_tape_out + m_begin) : nullptr;
                                    int32_t* nat_dir_out_b = db.native_direction_tape_out
                                        ? (db.native_direction_tape_out + m_begin) : nullptr;
                                    rc = process_switch_ring_event_device(
                                        s.x, c.delta, c.aux, db, c.aux.mark,
                                        marks_b + c.aux.mark * EVENT_COLUMNS,
                                        dir_in_b, dir_out_b, nat_dir_out_b,
                                        ev_out,
                                        sw_ev, sw_cnt, db.max_switch_events
                                    );
                                } else {
                                    rc = process_event_device(
                                        s.x, c.delta, c.aux,
                                        marks_b + c.aux.mark * EVENT_COLUMNS,
                                        s.cmd,
                                        db.proposal_bound_rate_s,
                                        ev_out,
                                        sw_ev, sw_cnt, db.max_switch_events
                                    );
                                }
                            } else {
                                rc = process_event_device(
                                    s.x, c.delta, c.aux,
                                    marks_b + c.aux.mark * EVENT_COLUMNS,
                                    s.cmd,
                                    db.proposal_bound_rate_s,
                                    ev_out,
                                    sw_ev, sw_cnt, db.max_switch_events
                                );
                            }
                            if (rc != 0) { c.aux.err_code = rc; break; }
                            if (db.post_switch_substep_factor > 1 && c.aux.m.cw != old_cw) {
                                c.aux.post_switch_until_s = t + db.post_switch_window_s;
                            }
                            ++c.aux.mark;
                        }
                        if (c.aux.err_code == 0 && t == edge && (ti % exchange_ticks == 0)) {
                            const int next_exch = ti / exchange_ticks;
                            if (!is_forced) {
                                const double exch_dt_loc = exchange_ticks * h_phys;
                                const double eff_exch_dt =
                                    (db.launch_double_first_exchange && ti == exchange_ticks)
                                    ? (2.0 * exch_dt_loc) : exch_dt_loc;
                                c.aux.g = eval_cell_exch_g_mM(
                                    db, b, c.aux, c.v[view_speed_um_s], eff_exch_dt, edge, next_exch
                                );
                                if (!(isfinite(c.aux.g) && c.aux.g > 0.0)) {
                                    c.aux.err_code = 17;
                                }
                            }
                            if (c.aux.err_code == 0 && db.exch_bath_out && next_exch <= db.n_total_exch) {
                                db.exch_bath_out[
                                    static_cast<size_t>(b) * (db.n_total_exch + 1) + next_exch
                                ] = c.aux.g * 1000.0;
                            }
                        }
                    }
                    __syncwarp();
                    if constexpr (HAS_ACTIVE_REFRESH_QUEUE != 0) {
                        min_ref_t = __shfl_sync(0xffffffffu, min_ref_t, 0);
                    }
                }
            }
            if (c.aux.err_code != 0) break;
            if (lane == 0) {
                c.aux.tick = tick_last;
                c.aux.fluctuation =
                    db.noise[static_cast<size_t>(b) * (db.n_kicks + 1) + tick_last / step_ticks];
                c.v[view_time_s] = t;
            }
            __syncwarp();
        }
        if (c.aux.err_code != 0) break;

        const int out_frame = fr + 1;
        if (lane == 0 && db.frames_low) {
            db.frames_low[static_cast<size_t>(b) * (db.n_frames + 1) + out_frame] = c.err[view_exposure_uM_s];
        }
        const int sample_slot = db.sample_frame_to_slot ? db.sample_frame_to_slot[out_frame] : -1;
        const bool do_viz = (db.viz_stride > 0) && ((out_frame % db.viz_stride) == 0);
        const bool need_obs = db.record_frames || do_viz || (sample_slot >= 0 && db.sample_view != nullptr);
        if (need_obs || sample_slot >= 0) {
            if (lane == 0) {
                if (need_obs) {
                    const int obs_rc = observe_into_v(s.x, c.delta, c.aux, c.v, db.coupled_lut);
                    if (obs_rc != 0) c.aux.err_code = obs_rc;
                }
                if (c.aux.err_code == 0) {
                    if (do_viz) {
                        write_viz_frame_device(db, b, out_frame / db.viz_stride, c.aux, c.v, c.err);
                    }
                    if (sample_slot >= 0) {
                        const int32_t* w_cop = nullptr;
                        if constexpr (HAS_DISCRETE_JUMPS != 0) {
                            w_cop = s.jump_hot_ptr()->copies;
                        }
                        write_sample_frame_device(
                            db, b, sample_slot, c.aux, s.x, c.delta, c.ext, c.v, w_cop
                        );
                    }
                }
            }
            __syncwarp();
            if (c.aux.err_code != 0) break;
            if (db.record_frames) {
                const size_t fidx = static_cast<size_t>(b) * (db.n_frames + 1) + out_frame;
                for (int i = lane; i < view_COUNT; i += 32) db.frames_view[fidx * view_COUNT + i] = c.v[i];
                for (int i = lane; i < NS; i += 32) db.frames_delta[fidx * NS + i] = c.delta[i];
                for (int i = lane; i < MOL; i += 32) db.frames_x[fidx * MOL + i] = s.x[i];
                for (int i = lane; i < NR; i += 32) db.frames_cycles[fidx * NR + i] = c.ext[i];
                if constexpr (TRACK_EXTENTS) {
                    if (db.frames_extents) {
                        for (int i = lane; i < CHANNELS; i += 32) {
                            db.frames_extents[fidx * CHANNELS + i] = db.reactions[static_cast<size_t>(i) * B + b];
                        }
                    }
                }
            }
        }
    }

    if (((frame_start + frame_count) & 1) != 0 && c.aux.err_code == 0 && lane < N_SHAFTS) {
        db.cmd[static_cast<ptrdiff_t>(lane) * B + b] = s.cmd[lane];
    }

    const bool finished = (allow_finalize != 0) &&
        ((c.aux.err_code != 0) || (frame_start + frame_count == db.n_frames));
    if (finished) {
        if (lane == 0 && c.aux.err_code == 0) {
            if (!issue_command_device(db, b, db.n_issues, s.x, c.aux.g, s.cmd)) {
                c.aux.err_code = 21;
            }
            if (c.aux.err_code == 0) {
                const int obs_rc = observe_into_v(s.x, c.delta, c.aux, c.v, db.coupled_lut);
                if (obs_rc != 0) c.aux.err_code = obs_rc;
            }
        }
        __syncwarp();
        if (db.final_view) {
            for (int i = lane; i < view_COUNT; i += 32) db.final_view[static_cast<size_t>(b) * view_COUNT + i] = c.v[i];
        }
        if (db.final_delta) {
            for (int i = lane; i < NS; i += 32) db.final_delta[static_cast<size_t>(b) * NS + i] = c.delta[i];
        }
        if (db.final_x) {
            for (int i = lane; i < MOL; i += 32) db.final_x[static_cast<size_t>(b) * MOL + i] = s.x[i];
        }
        if (db.final_cycles) {
            for (int i = lane; i < NR; i += 32) db.final_cycles[static_cast<size_t>(b) * NR + i] = c.ext[i];
        }
        if constexpr (TRACK_EXTENTS) {
            if (db.final_extents) {
                for (int i = lane; i < CHANNELS; i += 32) {
                    db.final_extents[static_cast<size_t>(b) * CHANNELS + i] = db.reactions[static_cast<size_t>(i) * B + b];
                }
            }
        }
        if constexpr (HAS_DISCRETE_JUMPS != 0) {
            if (db.final_jump_copies) {
                for (int s_i = lane; s_i < N_JUMP_SPECIES; s_i += 32) {
                    db.final_jump_copies[static_cast<size_t>(b) * N_JUMP_SPECIES + s_i] =
                        s.jump_hot_ptr()->copies[s_i];
                }
            }
        }
        if (lane == 0) {
            if constexpr (ACCUM_PHASES) {
                if (db.final_rotor_phases && db.rotor_phase) {
                    for (int j = 0; j <= N_SHAFTS; ++j) {
                        db.final_rotor_phases[static_cast<size_t>(b) * (N_SHAFTS + 1) + j] =
                            db.rotor_phase[static_cast<ptrdiff_t>(j) * B + b];
                    }
                }
            }
            if (db.final_heat) {
                db.final_heat[static_cast<size_t>(b) * 3 + 0] = c.aux.body_mid;
                db.final_heat[static_cast<size_t>(b) * 3 + 1] = c.aux.signal_mid;
                db.final_heat[static_cast<size_t>(b) * 3 + 2] = c.aux.lowest_channel_heat;
            }
            if (db.final_low) db.final_low[b] = c.err[view_exposure_uM_s];
            if constexpr (HAS_STOKES_PIVOT != 0) {
                if (db.final_pivot_aux) {
                    double* pa = db.final_pivot_aux + static_cast<size_t>(b) * 4;
                    pa[0] = c.aux.m.shape_at(0);
                    pa[1] = c.aux.m.shape_at(1);
                    pa[2] = c.aux.elastic_storage();
                    pa[3] = c.aux.hinge_heat();
                }
            }
            if constexpr (HAS_DISCRETE_JUMPS != 0) {
                if (db.final_jump_stats) {
                    c.aux.write_jump_stats(db.final_jump_stats + static_cast<size_t>(b) * 4);
                }
            }
            if constexpr (HAS_SWITCH_RINGS != 0) {
                if (db.final_switch_stats) {
                    c.aux.write_switch_stats(db.final_switch_stats + static_cast<size_t>(b) * 5);
                }
                if (db.final_ring_states) {
                    c.aux.write_ring_states(db.final_ring_states + static_cast<size_t>(b) * N_SHAFTS);
                }
                if (db.final_native_ring_states) {
                    c.aux.write_native_ring_states(
                        c.aux.m, c.aux.policy, db.decoupled_native_ring,
                        db.final_native_ring_states + static_cast<size_t>(b) * N_SHAFTS
                    );
                }
            }
        }
    }

    __syncwarp();
    for (int i = lane; i < MOL; i += 32) {
        db.x[static_cast<size_t>(i) * B + b] = s.x[i];
    }
    if constexpr (HAS_DISCRETE_JUMPS != 0) {
        store_jump_hot_smem_warp(
            lane, *s.jump_hot_ptr(), db.jump_copies, db.jump_rem_conc, B, b
        );
    }
    if (finished) {
        for (int i = lane; i < MOL; i += 32) {
            const size_t idx = static_cast<size_t>(i) * B + b;
            db.xc[idx] = c.xc[i];
            if constexpr (FAST_LOG) {
                db.log_x[idx] = c.log_x[i];
                db.inv_x[idx] = c.inv_x[i];
            }
        }
        for (int i = lane; i < NS; i += 32) {
            const size_t idx = static_cast<size_t>(i) * B + b;
            db.delta[idx] = c.delta[i];
            db.dc[idx] = c.dc[i];
        }
        for (int i = lane; i < NR; i += 32) {
            const size_t idx = static_cast<size_t>(i) * B + b;
            db.ext[idx] = c.ext[i];
            db.ec[idx] = c.ec[i];
        }
        for (int i = lane; i < view_COUNT; i += 32) {
            const size_t idx = static_cast<size_t>(i) * B + b;
            db.v[idx] = c.v[i];
            db.err[idx] = c.err[i];
        }
        if constexpr (HAS_ACTIVE_REFRESH_QUEUE != 0) {
            if (lane == 0 && db.refresh_queues) {
                db.refresh_queues[b] = *c.refresh_ptr();
            }
        }
        if (lane == 0) db.aux[b] = c.aux;
    }
    if (lane == 0) {
        if (step_pos_out) {
            step_pos_out[static_cast<size_t>(b) * 3 + 0] = c.aux.m.x[0];
            step_pos_out[static_cast<size_t>(b) * 3 + 1] = c.aux.m.x[1];
            step_pos_out[static_cast<size_t>(b) * 3 + 2] = c.aux.m.x[2];
        }
        if (step_heading_out) {
            step_heading_out[static_cast<size_t>(b) * 3 + 0] = c.aux.m.h[0];
            step_heading_out[static_cast<size_t>(b) * 3 + 1] = c.aux.m.h[1];
            step_heading_out[static_cast<size_t>(b) * 3 + 2] = c.aux.m.h[2];
        }
        if (step_uptake_out) {
            step_uptake_out[b] = c.v[view_molecular_substrate_mM];
        }
        if (step_err_out) {
            step_err_out[b] = c.aux.err_code;
        }
    }
}

template <bool TRACK_EXTENTS, bool ACCUM_PHASES>
__global__ void k_finalize_session(
    DeviceBatch db,
    int cur_issue,
    int from_warp_cold
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= db.B) return;
    const int B = db.B;
    ConstSoA x{db.x + b, B};
    double cmd[N_SHAFTS];

    if (from_warp_cold != 0) {
        WarpCellCold &c = db.warp_cold[b];
        if (cur_issue >= 0 && c.aux.err_code == 0) {
            if (!issue_command_device(db, b, cur_issue, x, c.aux.g, cmd)) {
                c.aux.err_code = 21;
            }
        }
        if (c.aux.err_code == 0) {
            const int obs_rc = observe_into_v(x, c.delta, c.aux, c.v, db.coupled_lut);
            if (obs_rc != 0) c.aux.err_code = obs_rc;
        }
        if (db.final_view) {
            for (int i = 0; i < view_COUNT; ++i) db.final_view[static_cast<size_t>(b) * view_COUNT + i] = c.v[i];
        }
        if (db.final_delta) {
            for (int i = 0; i < NS; ++i) db.final_delta[static_cast<size_t>(b) * NS + i] = c.delta[i];
        }
        if (db.final_x) {
            for (int i = 0; i < MOL; ++i) db.final_x[static_cast<size_t>(b) * MOL + i] = x[i];
        }
        if (db.final_cycles) {
            for (int i = 0; i < NR; ++i) db.final_cycles[static_cast<size_t>(b) * NR + i] = c.ext[i];
        }
        if constexpr (TRACK_EXTENTS) {
            if (db.final_extents && db.reactions) {
                for (int i = 0; i < CHANNELS; ++i) {
                    db.final_extents[static_cast<size_t>(b) * CHANNELS + i] =
                        db.reactions[static_cast<ptrdiff_t>(i) * B + b];
                }
            }
        }
        if constexpr (ACCUM_PHASES) {
            if (db.final_rotor_phases && db.rotor_phase) {
                for (int j = 0; j <= N_SHAFTS; ++j) {
                    db.final_rotor_phases[static_cast<size_t>(b) * (N_SHAFTS + 1) + j] =
                        db.rotor_phase[static_cast<ptrdiff_t>(j) * B + b];
                }
            }
        }
        if constexpr (HAS_STOKES_PIVOT != 0) {
            if (db.final_pivot_aux) {
                double* pa = db.final_pivot_aux + static_cast<size_t>(b) * 4;
                pa[0] = c.aux.m.shape_at(0);
                pa[1] = c.aux.m.shape_at(1);
                pa[2] = c.aux.elastic_storage();
                pa[3] = c.aux.hinge_heat();
            }
        }
        if constexpr (HAS_DISCRETE_JUMPS != 0) {
            if (db.final_jump_stats) {
                c.aux.write_jump_stats(db.final_jump_stats + static_cast<size_t>(b) * 4);
            }
            if (db.final_jump_copies && db.jump_copies) {
                int32_t* cp_dst = db.final_jump_copies + static_cast<size_t>(b) * N_JUMP_SPECIES;
                for (int s_i = 0; s_i < N_JUMP_SPECIES; ++s_i) {
                    cp_dst[s_i] = db.jump_copies[static_cast<ptrdiff_t>(s_i) * B + b];
                }
            }
        }
        if constexpr (HAS_SWITCH_RINGS != 0) {
            if (db.final_switch_stats) {
                c.aux.write_switch_stats(db.final_switch_stats + static_cast<size_t>(b) * 5);
            }
            if (db.final_ring_states) {
                c.aux.write_ring_states(db.final_ring_states + static_cast<size_t>(b) * N_SHAFTS);
            }
            if (db.final_native_ring_states) {
                c.aux.write_native_ring_states(
                    c.aux.m, c.aux.policy, db.decoupled_native_ring,
                    db.final_native_ring_states + static_cast<size_t>(b) * N_SHAFTS
                );
            }
        }
        if (db.final_heat) {
            db.final_heat[static_cast<size_t>(b) * 3 + 0] = c.aux.body_mid;
            db.final_heat[static_cast<size_t>(b) * 3 + 1] = c.aux.signal_mid;
            db.final_heat[static_cast<size_t>(b) * 3 + 2] = c.aux.lowest_channel_heat;
        }
        if (db.final_low) db.final_low[b] = c.err[view_exposure_uM_s];
        db.aux[b] = c.aux;
    } else {
        CellAux aux = db.aux[b];
        SoA delta{db.delta + b, B}, ext{db.ext + b, B}, v{db.v + b, B}, err{db.err + b, B};
        if (cur_issue >= 0 && aux.err_code == 0) {
            if (!issue_command_device(db, b, cur_issue, x, aux.g, cmd)) {
                aux.err_code = 21;
            }
        }
        if (aux.err_code == 0) {
            const int obs_rc = observe_into_v(x, ConstSoA(delta), aux, v, db.coupled_lut);
            if (obs_rc != 0) aux.err_code = obs_rc;
        }
        if (db.final_view) {
            for (int i = 0; i < view_COUNT; ++i) db.final_view[static_cast<size_t>(b) * view_COUNT + i] = v[i];
        }
        if (db.final_delta) {
            for (int i = 0; i < NS; ++i) db.final_delta[static_cast<size_t>(b) * NS + i] = delta[i];
        }
        if (db.final_x) {
            for (int i = 0; i < MOL; ++i) db.final_x[static_cast<size_t>(b) * MOL + i] = x[i];
        }
        if (db.final_cycles) {
            for (int i = 0; i < NR; ++i) db.final_cycles[static_cast<size_t>(b) * NR + i] = ext[i];
        }
        if constexpr (TRACK_EXTENTS) {
            if (db.final_extents && db.reactions) {
                for (int i = 0; i < CHANNELS; ++i) {
                    db.final_extents[static_cast<size_t>(b) * CHANNELS + i] =
                        db.reactions[static_cast<ptrdiff_t>(i) * B + b];
                }
            }
        }
        if constexpr (ACCUM_PHASES) {
            if (db.final_rotor_phases && db.rotor_phase) {
                for (int j = 0; j <= N_SHAFTS; ++j) {
                    db.final_rotor_phases[static_cast<size_t>(b) * (N_SHAFTS + 1) + j] =
                        db.rotor_phase[static_cast<ptrdiff_t>(j) * B + b];
                }
            }
        }
        if constexpr (HAS_STOKES_PIVOT != 0) {
            if (db.final_pivot_aux) {
                double* pa = db.final_pivot_aux + static_cast<size_t>(b) * 4;
                pa[0] = aux.m.shape_at(0);
                pa[1] = aux.m.shape_at(1);
                pa[2] = aux.elastic_storage();
                pa[3] = aux.hinge_heat();
            }
        }
        if constexpr (HAS_DISCRETE_JUMPS != 0) {
            if (db.final_jump_stats) {
                aux.write_jump_stats(db.final_jump_stats + static_cast<size_t>(b) * 4);
            }
            if (db.final_jump_copies && db.jump_copies) {
                int32_t* cp_dst = db.final_jump_copies + static_cast<size_t>(b) * N_JUMP_SPECIES;
                for (int s_i = 0; s_i < N_JUMP_SPECIES; ++s_i) {
                    cp_dst[s_i] = db.jump_copies[static_cast<ptrdiff_t>(s_i) * B + b];
                }
            }
        }
        if constexpr (HAS_SWITCH_RINGS != 0) {
            if (db.final_switch_stats) {
                aux.write_switch_stats(db.final_switch_stats + static_cast<size_t>(b) * 5);
            }
            if (db.final_ring_states) {
                aux.write_ring_states(db.final_ring_states + static_cast<size_t>(b) * N_SHAFTS);
            }
            if (db.final_native_ring_states) {
                aux.write_native_ring_states(
                    aux.m, aux.policy, db.decoupled_native_ring,
                    db.final_native_ring_states + static_cast<size_t>(b) * N_SHAFTS
                );
            }
        }
        if (db.final_heat) {
            db.final_heat[static_cast<size_t>(b) * 3 + 0] = aux.body_mid;
            db.final_heat[static_cast<size_t>(b) * 3 + 1] = aux.signal_mid;
            db.final_heat[static_cast<size_t>(b) * 3 + 2] = aux.lowest_channel_heat;
        }
        if (db.final_low) db.final_low[b] = err[view_exposure_uM_s];
        db.aux[b] = aux;
    }
}

template <bool TRACK_EXTENTS, bool FAST_LOG, bool ACCUM_PHASES>
void launch_advance_frames(
    cudaStream_t stream,
    const DeviceBatch &db,
    int kernel_mode,
    int frame_start,
    int frame_count,
    double h_phys,
    int step_ticks,
    int exchange_ticks,
    int chem_subdiv,
    int threads_per_block,
    const double* step_bath = nullptr,
    int bath_stride = 0,
    int allow_finalize = 1,
    double* step_pos_out = nullptr,
    double* step_heading_out = nullptr,
    double* step_uptake_out = nullptr,
    int* step_err_out = nullptr
) {
    if (kernel_mode == 0) {
        const int blocks = (db.B + threads_per_block - 1) / threads_per_block;
        k_advance_issues_thread<TRACK_EXTENTS, FAST_LOG, ACCUM_PHASES><<<blocks, threads_per_block, 0, stream>>>(
            db, frame_start, frame_count, h_phys, step_ticks, exchange_ticks, chem_subdiv,
            step_bath, bath_stride, allow_finalize,
            step_pos_out, step_heading_out, step_uptake_out, step_err_out
        );
    } else {
        // warps_per_blk = 1 spreads small/medium batches (B <= auto_warp_max_batch) across all SMs
        const int warps_per_blk = 1;
        const size_t smem_bytes = sizeof(WarpSwimSmem) * warps_per_blk;
        const int blocks = (db.B + warps_per_blk - 1) / warps_per_blk;
        k_advance_issues_warp<TRACK_EXTENTS, FAST_LOG, ACCUM_PHASES><<<blocks, warps_per_blk * 32, smem_bytes, stream>>>(
            db, frame_start, frame_count, h_phys, step_ticks, exchange_ticks, chem_subdiv,
            step_bath, bath_stride, allow_finalize,
            step_pos_out, step_heading_out, step_uptake_out, step_err_out
        );
    }
}

void dispatch_finalize_session(
    cudaStream_t stream,
    const DeviceBatch &db,
    int track_extents,
    int accum_phases,
    int cur_issue,
    int from_warp_cold
) {
    const int blk = (db.B + 64 - 1) / 64;
    const int key = ((track_extents != 0) << 1) | (accum_phases != 0);
    switch (key) {
        case 0: k_finalize_session<false, false><<<blk, 64, 0, stream>>>(db, cur_issue, from_warp_cold); break;
        case 1: k_finalize_session<false, true ><<<blk, 64, 0, stream>>>(db, cur_issue, from_warp_cold); break;
        case 2: k_finalize_session<true,  false><<<blk, 64, 0, stream>>>(db, cur_issue, from_warp_cold); break;
        default: k_finalize_session<true, true ><<<blk, 64, 0, stream>>>(db, cur_issue, from_warp_cold); break;
    }
}

template <bool TRACK_EXTENTS, bool FAST_LOG, bool ACCUM_PHASES>
cudaError_t set_kernel_attr_one(int kernel_mode) {
    if (kernel_mode == 1) {
        const int smem_bytes = static_cast<int>(sizeof(WarpSwimSmem));
        cudaError_t e1 = cudaFuncSetAttribute(
            k_advance_issues_warp<TRACK_EXTENTS, FAST_LOG, ACCUM_PHASES>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_bytes
        );
        if (e1 != cudaSuccess) return e1;
        return cudaFuncSetAttribute(
            k_advance_issues_warp<TRACK_EXTENTS, FAST_LOG, ACCUM_PHASES>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared
        );
    }
    return cudaFuncSetAttribute(
        k_advance_issues_thread<TRACK_EXTENTS, FAST_LOG, ACCUM_PHASES>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxL1
    );
}

template <bool TRACK_EXTENTS, bool FAST_LOG, bool ACCUM_PHASES>
cudaError_t query_warp_occupancy_one(int &blocks_out) {
    const size_t smem_bytes = sizeof(WarpSwimSmem);
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_out,
        k_advance_issues_warp<TRACK_EXTENTS, FAST_LOG, ACCUM_PHASES>,
        32,
        smem_bytes
    );
}

cudaError_t prepare_kernel_attrs(int kernel_mode, int track_extents, int fast_log, int accum_phases) {
    const int key = ((track_extents != 0) << 2) | ((fast_log != 0) << 1) | (accum_phases != 0);
    switch (key) {
        case 0: return set_kernel_attr_one<false, false, false>(kernel_mode);
        case 1: return set_kernel_attr_one<false, false, true>(kernel_mode);
        case 2: return set_kernel_attr_one<false, true,  false>(kernel_mode);
        case 3: return set_kernel_attr_one<false, true,  true>(kernel_mode);
        case 4: return set_kernel_attr_one<true,  false, false>(kernel_mode);
        case 5: return set_kernel_attr_one<true,  false, true>(kernel_mode);
        case 6: return set_kernel_attr_one<true,  true,  false>(kernel_mode);
        default: return set_kernel_attr_one<true, true,  true>(kernel_mode);
    }
}

void dispatch_advance_frames(
    cudaStream_t stream,
    const DeviceBatch &db,
    int kernel_mode,
    int track_extents,
    int fast_log,
    int accum_phases,
    int frame_start,
    int frame_count,
    double h_phys,
    int step_ticks,
    int exchange_ticks,
    int chem_subdiv,
    int threads_per_block,
    const double* step_bath = nullptr,
    int bath_stride = 0,
    int allow_finalize = 1,
    double* step_pos_out = nullptr,
    double* step_heading_out = nullptr,
    double* step_uptake_out = nullptr,
    int* step_err_out = nullptr
) {
    const int key = ((track_extents != 0) << 2) | ((fast_log != 0) << 1) | (accum_phases != 0);
    switch (key) {
        case 0: launch_advance_frames<false, false, false>(stream, db, kernel_mode, frame_start, frame_count, h_phys, step_ticks, exchange_ticks, chem_subdiv, threads_per_block, step_bath, bath_stride, allow_finalize, step_pos_out, step_heading_out, step_uptake_out, step_err_out); break;
        case 1: launch_advance_frames<false, false, true >(stream, db, kernel_mode, frame_start, frame_count, h_phys, step_ticks, exchange_ticks, chem_subdiv, threads_per_block, step_bath, bath_stride, allow_finalize, step_pos_out, step_heading_out, step_uptake_out, step_err_out); break;
        case 2: launch_advance_frames<false, true,  false>(stream, db, kernel_mode, frame_start, frame_count, h_phys, step_ticks, exchange_ticks, chem_subdiv, threads_per_block, step_bath, bath_stride, allow_finalize, step_pos_out, step_heading_out, step_uptake_out, step_err_out); break;
        case 3: launch_advance_frames<false, true,  true >(stream, db, kernel_mode, frame_start, frame_count, h_phys, step_ticks, exchange_ticks, chem_subdiv, threads_per_block, step_bath, bath_stride, allow_finalize, step_pos_out, step_heading_out, step_uptake_out, step_err_out); break;
        case 4: launch_advance_frames<true,  false, false>(stream, db, kernel_mode, frame_start, frame_count, h_phys, step_ticks, exchange_ticks, chem_subdiv, threads_per_block, step_bath, bath_stride, allow_finalize, step_pos_out, step_heading_out, step_uptake_out, step_err_out); break;
        case 5: launch_advance_frames<true,  false, true >(stream, db, kernel_mode, frame_start, frame_count, h_phys, step_ticks, exchange_ticks, chem_subdiv, threads_per_block, step_bath, bath_stride, allow_finalize, step_pos_out, step_heading_out, step_uptake_out, step_err_out); break;
        case 6: launch_advance_frames<true,  true,  false>(stream, db, kernel_mode, frame_start, frame_count, h_phys, step_ticks, exchange_ticks, chem_subdiv, threads_per_block, step_bath, bath_stride, allow_finalize, step_pos_out, step_heading_out, step_uptake_out, step_err_out); break;
        default: launch_advance_frames<true, true,  true >(stream, db, kernel_mode, frame_start, frame_count, h_phys, step_ticks, exchange_ticks, chem_subdiv, threads_per_block, step_bath, bath_stride, allow_finalize, step_pos_out, step_heading_out, step_uptake_out, step_err_out); break;
    }
}

void dispatch_advance(
    cudaStream_t stream,
    const DeviceBatch &db,
    int kernel_mode,
    int track_extents,
    int fast_log,
    int accum_phases,
    int issue_start,
    int issue_count,
    double h_phys,
    int step_ticks,
    int exchange_ticks,
    int chem_subdiv,
    int threads_per_block
) {
    dispatch_advance_frames(
        stream, db, kernel_mode, track_extents, fast_log, accum_phases,
        2 * issue_start, 2 * issue_count,
        h_phys, step_ticks, exchange_ticks, chem_subdiv, threads_per_block
    );
}

struct CellsCfSession {
    int device_id = 0;
    int B = 0;
    int n_issues = 0;
    int n_frames = 0;
    int total_marks = 0;
    double h_phys = 0.0;
    int step_ticks = 0;
    int exchange_ticks = 0;
    int chem_subdiv = 0;
    int kernel_mode = 0;
    int track_extents = 1;
    int fast_log = 1;
    int threads_per_block = 64;
    int record_frames = 0;
    int viz_stride = 0;
    int n_viz_frames = 0;
    int n_viz_channels = 0;
    int max_switch_events = 0;
    int accumulate_rotor_phases = 0;
    int max_jump_log = 0;
    int max_thinned_log = 0;
    int use_gpu_philox = 0;
    int cur_frame = 0;
    int finished = 0;
    int first_err_code = 0;
    int n_total_exch = 0;
    int record_exch_bath = 0;
    int record_native_direction_tape = 0;

    DeviceBatch db{};
    CudaResources res;
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    cudaEvent_t ev2 = nullptr;
    cudaEvent_t ev3 = nullptr;

    double* d_step_bath = nullptr;
    size_t d_step_bath_cap = 0;
    double* d_step_pos = nullptr;
    double* d_step_heading = nullptr;
    double* d_step_uptake = nullptr;
    int* d_step_err = nullptr;

    double* h_pin_bath = nullptr;
    size_t h_pin_bath_cap = 0;
    double* h_pin_pos = nullptr;
    double* h_pin_heading = nullptr;
    double* h_pin_uptake = nullptr;
    int* h_pin_err = nullptr;

    double sum_h2d_ms = 0.0;
    double sum_kernel_ms = 0.0;
    double sum_d2h_ms = 0.0;

    ~CellsCfSession() {
        if (device_id >= 0) cudaSetDevice(device_id);
        if (res.stream) cudaStreamSynchronize(res.stream);
        if (d_step_bath) { cudaFree(d_step_bath); d_step_bath = nullptr; }
        if (h_pin_bath) { cudaFreeHost(h_pin_bath); h_pin_bath = nullptr; }
        if (h_pin_pos) { cudaFreeHost(h_pin_pos); h_pin_pos = nullptr; }
        if (h_pin_heading) { cudaFreeHost(h_pin_heading); h_pin_heading = nullptr; }
        if (h_pin_uptake) { cudaFreeHost(h_pin_uptake); h_pin_uptake = nullptr; }
        if (h_pin_err) { cudaFreeHost(h_pin_err); h_pin_err = nullptr; }
    }
};

} // namespace driver_detail

using namespace driver_detail;

// ============================================================================
// Extern "C" ABI for Python ctypes
// ============================================================================

extern "C" int cells_cf_get_device_count() {
    int cnt = 0;
    if (cudaGetDeviceCount(&cnt) != cudaSuccess) return 0;
    return cnt;
}

extern "C" int cells_cf_get_warp_smem_bytes() {
    return static_cast<int>(sizeof(WarpSwimSmem));
}

extern "C" int cells_cf_get_warp_occupancy(
    int device_id,
    int track_extents,
    int fast_log,
    int accum_phases
) {
    if (device_id >= 0) CUDA_CHECK(cudaSetDevice(device_id));
    CUDA_CHECK(prepare_kernel_attrs(1, track_extents, fast_log, accum_phases));
    int blocks = 0;
    const int key = ((track_extents != 0) << 2) | ((fast_log != 0) << 1) | (accum_phases != 0);
    cudaError_t rc = cudaSuccess;
    switch (key) {
        case 0: rc = query_warp_occupancy_one<false, false, false>(blocks); break;
        case 1: rc = query_warp_occupancy_one<false, false, true >(blocks); break;
        case 2: rc = query_warp_occupancy_one<false, true,  false>(blocks); break;
        case 3: rc = query_warp_occupancy_one<false, true,  true >(blocks); break;
        case 4: rc = query_warp_occupancy_one<true,  false, false>(blocks); break;
        case 5: rc = query_warp_occupancy_one<true,  false, true >(blocks); break;
        case 6: rc = query_warp_occupancy_one<true,  true,  false>(blocks); break;
        default: rc = query_warp_occupancy_one<true, true,  true >(blocks); break;
    }
    CUDA_CHECK(rc);
    return blocks;
}

extern "C" int cells_cf_get_device_info(
    int device_id,
    int* sm_major_out,
    int* sm_minor_out,
    int* sm_count_out,
    int* l2_bytes_out,
    long long* total_mem_out,
    long long* max_optin_smem_out
) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    if (sm_major_out) *sm_major_out = prop.major;
    if (sm_minor_out) *sm_minor_out = prop.minor;
    if (sm_count_out) *sm_count_out = prop.multiProcessorCount;
    if (l2_bytes_out) *l2_bytes_out = prop.l2CacheSize;
    if (total_mem_out) *total_mem_out = static_cast<long long>(prop.totalGlobalMem);
    if (max_optin_smem_out) {
        *max_optin_smem_out = static_cast<long long>(prop.sharedMemPerBlockOptin);
    }
    return 0;
}

extern "C" int cells_cf_generate_tapes(
    int device_id,
    int B,
    int n_issues,
    double horizon,
    double bound_rate_s,
    double exit_bound_rate_s,
    double mean_cw_duration_s,
    double mean_turn_angle_rad,
    double turn_angle_spread_rad,
    double noise_sigma,
    double noise_tau_s,
    double issue_dt_s,
    int max_marks_per_shaft,
    const uint64_t* h_keys,
    double* h_headings_out,     // [B, 3]
    double* h_kicks_out,        // [B, n_issues]
    double* h_noise_out,        // [B, n_issues + 1]
    int* h_mark_offsets_out,    // [B + 1]
    int max_total_marks,
    double* h_marks_out,        // [max_total_marks, 7] (nullable if pass 1 count-only)
    double* kernel_ms_out
) {
    if (B <= 0 || n_issues <= 0 || max_marks_per_shaft <= 0 || !h_keys || !h_mark_offsets_out) {
        return -1;
    }
    if (!(isfinite(exit_bound_rate_s) && exit_bound_rate_s >= 0.0)) {
        return -11;
    }
    if (device_id >= 0) CUDA_CHECK(cudaSetDevice(device_id));

    CudaResources res;
    CUDA_CHECK(res.create_stream());
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(res.create_event(ev0));
    CUDA_CHECK(res.create_event(ev1));

    PhiloxTapeParams tp{
        bound_rate_s, exit_bound_rate_s, mean_cw_duration_s, mean_turn_angle_rad,
        turn_angle_spread_rad, noise_sigma, noise_tau_s,
        issue_dt_s, max_marks_per_shaft
    };

    uint64_t* d_keys = nullptr;
    double *d_headings = nullptr, *d_kicks = nullptr, *d_noise = nullptr, *d_marks = nullptr;
    int *d_counts = nullptr, *d_offsets = nullptr;

    CUDA_CHECK(res.malloc_dev(d_keys, size_t(B)));
    CUDA_CHECK(res.malloc_dev(d_headings, size_t(B) * 3));
    CUDA_CHECK(res.malloc_dev(d_kicks, size_t(B) * n_issues));
    CUDA_CHECK(res.malloc_dev(d_noise, size_t(B) * (n_issues + 1)));
    CUDA_CHECK(res.malloc_dev(d_counts, size_t(B)));
    CUDA_CHECK(cudaMemcpyAsync(d_keys, h_keys, size_t(B) * sizeof(uint64_t), cudaMemcpyHostToDevice, res.stream));

    CUDA_CHECK(cudaEventRecord(ev0, res.stream));

    const int blk = (B + 63) / 64;
    k_philox_count_and_streams<<<blk, 64, 0, res.stream>>>(
        B, n_issues, horizon, tp, d_keys, d_headings, d_kicks, d_noise, d_counts
    );
    CUDA_CHECK(cudaGetLastError());

    std::vector<int> h_counts(B);
    CUDA_CHECK(cudaMemcpyAsync(h_counts.data(), d_counts, size_t(B) * sizeof(int), cudaMemcpyDeviceToHost, res.stream));
    CUDA_CHECK(cudaStreamSynchronize(res.stream));

    int64_t running = 0;
    h_mark_offsets_out[0] = 0;
    for (int b = 0; b < B; ++b) {
        if (h_counts[b] < 0) return -5; // Philox max_marks_per_shaft overflow
        running += static_cast<int64_t>(h_counts[b]);
        if (running > static_cast<int64_t>(INT_MAX)) return -6; // int32 total_marks overflow
        h_mark_offsets_out[b + 1] = static_cast<int>(running);
    }
    const int total_marks = h_mark_offsets_out[B];

    int rc = 0;
    if (h_marks_out) {
        if (total_marks > max_total_marks) {
            rc = -2;
        } else if (total_marks > 0) {
            CUDA_CHECK(res.malloc_dev(d_offsets, size_t(B + 1)));
            CUDA_CHECK(res.malloc_dev(d_marks, size_t(total_marks) * EVENT_COLUMNS));
            CUDA_CHECK(cudaMemcpyAsync(d_offsets, h_mark_offsets_out, size_t(B + 1) * sizeof(int), cudaMemcpyHostToDevice, res.stream));
            k_philox_fill_marks<<<blk, 64, 0, res.stream>>>(B, horizon, tp, d_keys, d_offsets, d_marks);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpyAsync(h_marks_out, d_marks, size_t(total_marks) * EVENT_COLUMNS * sizeof(double), cudaMemcpyDeviceToHost, res.stream));
        }
    }

    CUDA_CHECK(cudaEventRecord(ev1, res.stream));
    if (h_headings_out) {
        CUDA_CHECK(cudaMemcpyAsync(h_headings_out, d_headings, size_t(B) * 3 * sizeof(double), cudaMemcpyDeviceToHost, res.stream));
    }
    if (h_kicks_out) {
        CUDA_CHECK(cudaMemcpyAsync(h_kicks_out, d_kicks, size_t(B) * n_issues * sizeof(double), cudaMemcpyDeviceToHost, res.stream));
    }
    if (h_noise_out) {
        CUDA_CHECK(cudaMemcpyAsync(h_noise_out, d_noise, size_t(B) * (n_issues + 1) * sizeof(double), cudaMemcpyDeviceToHost, res.stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(res.stream));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    if (kernel_ms_out) *kernel_ms_out = double(ms);
    return rc;
}

extern "C" int cells_cf_upload_readonly_f64(
    int device_id,
    const double* h_data,
    size_t n_elems,
    uint64_t* dev_ptr_out
) {
    if (!dev_ptr_out) return -1;
    *dev_ptr_out = 0ull;
    if (n_elems == 0) return 0;
    if (!h_data) return -1;
    if (device_id >= 0) CUDA_CHECK(cudaSetDevice(device_id));
    double* d_buf = nullptr;
    CUDA_CHECK(cudaMalloc(&d_buf, n_elems * sizeof(double)));
    const cudaError_t cpy_rc = cudaMemcpy(
        d_buf, h_data, n_elems * sizeof(double), cudaMemcpyHostToDevice
    );
    if (cpy_rc != cudaSuccess) {
        cudaFree(d_buf);
        fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", int(cpy_rc),
                cudaGetErrorString(cpy_rc), __FILE__, __LINE__);
        return -1000 - int(cpy_rc);
    }
    *dev_ptr_out = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_buf));
    return 0;
}

extern "C" int cells_cf_free_readonly(int device_id, uint64_t dev_ptr) {
    if (dev_ptr == 0ull) return 0;
    if (device_id >= 0) CUDA_CHECK(cudaSetDevice(device_id));
    void* ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(dev_ptr));
    CUDA_CHECK(cudaFree(ptr));
    return 0;
}

extern "C" int cells_cf_probe_coupled_lut(
    int device_id,
    int N,
    uint64_t d_coupled_lut_addr,
    const double* h_p,       // [N, 3]
    double* h_out,           // [N, 3]
    int* h_status            // [N]
) {
    if (N <= 0 || !h_p || !h_out || !h_status) return -1;
    if constexpr (HAS_COUPLED_LUT != 0 && LUT_HAS_COEFFS != 0) {
        if (d_coupled_lut_addr == 0ull) return HOST_ERR_DEVICE_TABLE_MISSING;
    }
    if (device_id >= 0) CUDA_CHECK(cudaSetDevice(device_id));

    CudaResources res;
    CUDA_CHECK(res.create_stream());
    double *d_p = nullptr, *d_out = nullptr;
    int *d_status = nullptr;
    CUDA_CHECK(res.malloc_dev(d_p, size_t(N) * 3));
    CUDA_CHECK(res.malloc_dev(d_out, size_t(N) * 3));
    CUDA_CHECK(res.malloc_dev(d_status, size_t(N)));
    CUDA_CHECK(cudaMemcpyAsync(d_p, h_p, size_t(N) * 3 * sizeof(double), cudaMemcpyHostToDevice, res.stream));

    const double* d_lut = reinterpret_cast<const double*>(static_cast<uintptr_t>(d_coupled_lut_addr));
    const int tpb = 128;
    const int blk = (N + tpb - 1) / tpb;
    k_probe_coupled_lut<<<blk, tpb, 0, res.stream>>>(N, d_lut, d_p, d_out, d_status);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpyAsync(h_out, d_out, size_t(N) * 3 * sizeof(double), cudaMemcpyDeviceToHost, res.stream));
    CUDA_CHECK(cudaMemcpyAsync(h_status, d_status, size_t(N) * sizeof(int), cudaMemcpyDeviceToHost, res.stream));
    CUDA_CHECK(cudaStreamSynchronize(res.stream));
    return 0;
}

extern "C" int cells_cf_probe_stokes_pivot(
    int device_id,
    int N,
    const int* h_masks,      // [N]
    const double* h_drv,     // [N]
    const double* h_free_h,  // [N]
    const double* h_shape,   // [N, 2]
    double* h_out,           // [N, 28]
    int* h_status            // [N]
) {
    if (N <= 0 || !h_masks || !h_drv || !h_free_h || !h_shape || !h_out || !h_status) return -1;
    if (device_id >= 0) CUDA_CHECK(cudaSetDevice(device_id));

    CudaResources res;
    CUDA_CHECK(res.create_stream());
    int *d_masks = nullptr, *d_status = nullptr;
    double *d_drv = nullptr, *d_free_h = nullptr, *d_shape = nullptr, *d_out = nullptr;
    CUDA_CHECK(res.malloc_dev(d_masks, size_t(N)));
    CUDA_CHECK(res.malloc_dev(d_drv, size_t(N)));
    CUDA_CHECK(res.malloc_dev(d_free_h, size_t(N)));
    CUDA_CHECK(res.malloc_dev(d_shape, size_t(N) * 2));
    CUDA_CHECK(res.malloc_dev(d_out, size_t(N) * PIVOT_PROBE_COLS));
    CUDA_CHECK(res.malloc_dev(d_status, size_t(N)));

    CUDA_CHECK(cudaMemcpyAsync(d_masks, h_masks, size_t(N) * sizeof(int), cudaMemcpyHostToDevice, res.stream));
    CUDA_CHECK(cudaMemcpyAsync(d_drv, h_drv, size_t(N) * sizeof(double), cudaMemcpyHostToDevice, res.stream));
    CUDA_CHECK(cudaMemcpyAsync(d_free_h, h_free_h, size_t(N) * sizeof(double), cudaMemcpyHostToDevice, res.stream));
    CUDA_CHECK(cudaMemcpyAsync(d_shape, h_shape, size_t(N) * 2 * sizeof(double), cudaMemcpyHostToDevice, res.stream));

    const int tpb = 64;
    const int blk = (N + tpb - 1) / tpb;
    k_probe_stokes_pivot<<<blk, tpb, 0, res.stream>>>(
        N, d_masks, d_drv, d_free_h, d_shape, d_out, d_status
    );
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpyAsync(h_out, d_out, size_t(N) * PIVOT_PROBE_COLS * sizeof(double), cudaMemcpyDeviceToHost, res.stream));
    CUDA_CHECK(cudaMemcpyAsync(h_status, d_status, size_t(N) * sizeof(int), cudaMemcpyDeviceToHost, res.stream));
    CUDA_CHECK(cudaStreamSynchronize(res.stream));
    return 0;
}

extern "C" int cells_cf_probe_refresh_queue(
    int device_id,
    int n_events,
    uint64_t key64,
    uint64_t salt,
    double* h_times_out,     // [n_events]
    int* h_streams_out,      // [n_events]
    double* h_draws_out,     // [n_events]
    uint32_t* h_ords_out,    // [n_events]
    int* h_status_out        // [1]
) {
    if (n_events <= 0 || !h_times_out || !h_streams_out || !h_draws_out || !h_ords_out || !h_status_out) {
        return -1;
    }
    if (device_id >= 0) CUDA_CHECK(cudaSetDevice(device_id));

    CudaResources res;
    CUDA_CHECK(res.create_stream());
    double *d_times = nullptr, *d_draws = nullptr;
    int *d_streams = nullptr, *d_status = nullptr;
    uint32_t *d_ords = nullptr;
    CUDA_CHECK(res.malloc_dev(d_times, size_t(n_events)));
    CUDA_CHECK(res.malloc_dev(d_streams, size_t(n_events)));
    CUDA_CHECK(res.malloc_dev(d_draws, size_t(n_events)));
    CUDA_CHECK(res.malloc_dev(d_ords, size_t(n_events)));
    CUDA_CHECK(res.malloc_dev(d_status, size_t(1)));

    k_probe_refresh_queue<<<1, 1, 0, res.stream>>>(
        n_events, key64, salt, d_times, d_streams, d_draws, d_ords, d_status
    );
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpyAsync(h_times_out, d_times, size_t(n_events) * sizeof(double), cudaMemcpyDeviceToHost, res.stream));
    CUDA_CHECK(cudaMemcpyAsync(h_streams_out, d_streams, size_t(n_events) * sizeof(int), cudaMemcpyDeviceToHost, res.stream));
    CUDA_CHECK(cudaMemcpyAsync(h_draws_out, d_draws, size_t(n_events) * sizeof(double), cudaMemcpyDeviceToHost, res.stream));
    CUDA_CHECK(cudaMemcpyAsync(h_ords_out, d_ords, size_t(n_events) * sizeof(uint32_t), cudaMemcpyDeviceToHost, res.stream));
    CUDA_CHECK(cudaMemcpyAsync(h_status_out, d_status, sizeof(int), cudaMemcpyDeviceToHost, res.stream));
    CUDA_CHECK(cudaStreamSynchronize(res.stream));
    return 0;
}

extern "C" int cells_cf_probe_switch_rings(
    int device_id,
    int N,
    uint64_t d_switch_rate_addr,
    uint64_t d_switch_log_addr,
    const int* h_shaft,      // [N]
    const int* h_nsites,     // [N]
    const int* h_state,      // [N]
    const int* h_token,      // [N]
    const double* h_draw,    // [N]
    double entry_bound,
    double exit_bound,
    int* h_did_switch,       // [N]
    int* h_new_state,        // [N]
    int32_t* h_rec_dir,      // [N]
    double* h_heat_pJ,       // [N]
    int* h_status            // [N]
) {
    if (N <= 0 || !h_shaft || !h_nsites || !h_state || !h_token || !h_draw ||
        !h_did_switch || !h_new_state || !h_rec_dir || !h_heat_pJ || !h_status) {
        return -1;
    }
    if constexpr (HAS_SWITCH_RINGS != 0) {
        if (d_switch_rate_addr == 0ull || d_switch_log_addr == 0ull) {
            return HOST_ERR_DEVICE_TABLE_MISSING;
        }
    }
    if (device_id >= 0) CUDA_CHECK(cudaSetDevice(device_id));

    CudaResources res;
    CUDA_CHECK(res.create_stream());
    int *d_shaft = nullptr, *d_nsites = nullptr, *d_state = nullptr, *d_token = nullptr;
    int *d_did = nullptr, *d_newst = nullptr, *d_status = nullptr;
    int32_t *d_recdir = nullptr;
    double *d_draw = nullptr, *d_heat = nullptr;

    CUDA_CHECK(res.malloc_dev(d_shaft, size_t(N)));
    CUDA_CHECK(res.malloc_dev(d_nsites, size_t(N)));
    CUDA_CHECK(res.malloc_dev(d_state, size_t(N)));
    CUDA_CHECK(res.malloc_dev(d_token, size_t(N)));
    CUDA_CHECK(res.malloc_dev(d_draw, size_t(N)));
    CUDA_CHECK(res.malloc_dev(d_did, size_t(N)));
    CUDA_CHECK(res.malloc_dev(d_newst, size_t(N)));
    CUDA_CHECK(res.malloc_dev(d_recdir, size_t(N)));
    CUDA_CHECK(res.malloc_dev(d_heat, size_t(N)));
    CUDA_CHECK(res.malloc_dev(d_status, size_t(N)));

    CUDA_CHECK(cudaMemcpyAsync(d_shaft, h_shaft, size_t(N) * sizeof(int), cudaMemcpyHostToDevice, res.stream));
    CUDA_CHECK(cudaMemcpyAsync(d_nsites, h_nsites, size_t(N) * sizeof(int), cudaMemcpyHostToDevice, res.stream));
    CUDA_CHECK(cudaMemcpyAsync(d_state, h_state, size_t(N) * sizeof(int), cudaMemcpyHostToDevice, res.stream));
    CUDA_CHECK(cudaMemcpyAsync(d_token, h_token, size_t(N) * sizeof(int), cudaMemcpyHostToDevice, res.stream));
    CUDA_CHECK(cudaMemcpyAsync(d_draw, h_draw, size_t(N) * sizeof(double), cudaMemcpyHostToDevice, res.stream));

    const double* d_sr = reinterpret_cast<const double*>(static_cast<uintptr_t>(d_switch_rate_addr));
    const double* d_sl = reinterpret_cast<const double*>(static_cast<uintptr_t>(d_switch_log_addr));
    const int tpb = 128;
    const int blk = (N + tpb - 1) / tpb;
    k_probe_switch_rings<<<blk, tpb, 0, res.stream>>>(
        N, d_sr, d_sl, d_shaft, d_nsites, d_state, d_token, d_draw,
        entry_bound, exit_bound, d_did, d_newst, d_recdir, d_heat, d_status
    );
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpyAsync(h_did_switch, d_did, size_t(N) * sizeof(int), cudaMemcpyDeviceToHost, res.stream));
    CUDA_CHECK(cudaMemcpyAsync(h_new_state, d_newst, size_t(N) * sizeof(int), cudaMemcpyDeviceToHost, res.stream));
    CUDA_CHECK(cudaMemcpyAsync(h_rec_dir, d_recdir, size_t(N) * sizeof(int32_t), cudaMemcpyDeviceToHost, res.stream));
    CUDA_CHECK(cudaMemcpyAsync(h_heat_pJ, d_heat, size_t(N) * sizeof(double), cudaMemcpyDeviceToHost, res.stream));
    CUDA_CHECK(cudaMemcpyAsync(h_status, d_status, size_t(N) * sizeof(int), cudaMemcpyDeviceToHost, res.stream));
    CUDA_CHECK(cudaStreamSynchronize(res.stream));
    return 0;
}

extern "C" int cells_cf_eval_rhs_batch(
    int device_id,
    int B,
    int kernel_mode, // 0=thread, 1=warp
    const double* h_x,
    const double* h_delta,
    const double* h_g,
    const double* h_dir,
    const double* h_noise,
    double* h_out_deriv,
    double* h_out_rates,
    double* h_out_extras,
    int* h_status,
    double* kernel_ms_out,
    uint64_t d_coupled_lut_addr
) {
    if (B <= 0 || !h_x || !h_delta || !h_g || !h_dir || !h_noise ||
        !h_out_deriv || !h_out_rates || !h_out_extras || !h_status) {
        return -1;
    }
    if constexpr (HAS_COUPLED_LUT != 0 && LUT_HAS_COEFFS != 0) {
        if (d_coupled_lut_addr == 0ull) return HOST_ERR_DEVICE_TABLE_MISSING;
    }
    if (device_id >= 0) CUDA_CHECK(cudaSetDevice(device_id));

    CudaResources res;
    CUDA_CHECK(res.create_stream());
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(res.create_event(ev0));
    CUDA_CHECK(res.create_event(ev1));

    double *d_x = nullptr, *d_delta = nullptr, *d_g = nullptr, *d_dir = nullptr, *d_noise = nullptr;
    double *d_dscratch = nullptr, *d_deriv = nullptr, *d_rates = nullptr, *d_extras = nullptr;
    int *d_status = nullptr;

    CUDA_CHECK(res.malloc_dev(d_x, size_t(B) * MOL));
    CUDA_CHECK(res.malloc_dev(d_delta, size_t(B) * NS));
    CUDA_CHECK(res.malloc_dev(d_g, size_t(B)));
    CUDA_CHECK(res.malloc_dev(d_dir, size_t(B) * N_SHAFTS));
    CUDA_CHECK(res.malloc_dev(d_noise, size_t(B)));
    if (kernel_mode == 0) CUDA_CHECK(res.malloc_dev(d_dscratch, size_t(B) * NV));
    CUDA_CHECK(res.malloc_dev(d_deriv, size_t(B) * (MOL + NS)));
    CUDA_CHECK(res.malloc_dev(d_rates, size_t(B) * (CHANNELS + NR)));
    CUDA_CHECK(res.malloc_dev(d_extras, size_t(B) * 13));
    CUDA_CHECK(res.malloc_dev(d_status, size_t(B)));

    CUDA_CHECK(cudaMemcpyAsync(d_x, h_x, size_t(B) * MOL * sizeof(double), cudaMemcpyHostToDevice, res.stream));
    CUDA_CHECK(cudaMemcpyAsync(d_delta, h_delta, size_t(B) * NS * sizeof(double), cudaMemcpyHostToDevice, res.stream));
    CUDA_CHECK(cudaMemcpyAsync(d_g, h_g, size_t(B) * sizeof(double), cudaMemcpyHostToDevice, res.stream));
    CUDA_CHECK(cudaMemcpyAsync(d_dir, h_dir, size_t(B) * N_SHAFTS * sizeof(double), cudaMemcpyHostToDevice, res.stream));
    CUDA_CHECK(cudaMemcpyAsync(d_noise, h_noise, size_t(B) * sizeof(double), cudaMemcpyHostToDevice, res.stream));

    const double* d_lut = reinterpret_cast<const double*>(static_cast<uintptr_t>(d_coupled_lut_addr));
    CUDA_CHECK(cudaEventRecord(ev0, res.stream));
    if (kernel_mode == 0) {
        const int tpb = 64;
        const int blk = (B + tpb - 1) / tpb;
        k_rhs_thread<<<blk, tpb, 0, res.stream>>>(
            B, d_x, d_delta, d_g, d_dir, d_noise, d_lut, d_dscratch, d_deriv, d_rates, d_extras, d_status
        );
    } else {
        const int blk = (B + RHS_WARPS_PER_BLOCK - 1) / RHS_WARPS_PER_BLOCK;
        k_rhs_warp<<<blk, RHS_WARPS_PER_BLOCK * 32, 0, res.stream>>>(
            B, d_x, d_delta, d_g, d_dir, d_noise, d_lut, d_deriv, d_rates, d_extras, d_status
        );
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev1, res.stream));

    CUDA_CHECK(cudaMemcpyAsync(h_out_deriv, d_deriv, size_t(B) * (MOL + NS) * sizeof(double), cudaMemcpyDeviceToHost, res.stream));
    CUDA_CHECK(cudaMemcpyAsync(h_out_rates, d_rates, size_t(B) * (CHANNELS + NR) * sizeof(double), cudaMemcpyDeviceToHost, res.stream));
    CUDA_CHECK(cudaMemcpyAsync(h_out_extras, d_extras, size_t(B) * 13 * sizeof(double), cudaMemcpyDeviceToHost, res.stream));
    CUDA_CHECK(cudaMemcpyAsync(h_status, d_status, size_t(B) * sizeof(int), cudaMemcpyDeviceToHost, res.stream));
    CUDA_CHECK(cudaStreamSynchronize(res.stream));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    if (kernel_ms_out) *kernel_ms_out = double(ms);
    return 0;
}

struct CellsCfWave2bArgs {
    int seed_x_batched;
    int seed_delta_batched;
    int bath_tape_start;
    int bath_tape_end;
    int record_exch_bath;
    int max_native_direction_tape_out;
    int record_native_direction_tape;
    int n_sample_frames;
    const int* h_initial_ring_states;
    const int32_t* h_seed_jump_copies;
    const double* h_initial_pivot_shape;
    const double* h_bath_tape;
    double* h_exch_bath_out;
    int32_t* h_native_direction_tape_out;
    int* h_final_native_ring_states;
    const int* h_sample_frame_to_slot;
    double* h_sample_view;
    double* h_sample_delta;
    double* h_sample_x;
    int* h_sample_rings;
    int32_t* h_sample_copies;
    double* h_sample_cycles;
    double* h_sample_extents;
    double* h_sample_tangent;
    double* h_sample_pivot_shape;
    const int* h_initial_motor_states;
};

struct CellsCfWave2bFinishArgs {
    int max_native_direction_tape_out;
    int max_exch_bath_len;
    int32_t* h_native_direction_tape_out;
    int* h_final_native_ring_states;
    double* h_exch_bath_out;
};

static int cells_cf_run_trajectories_batch_impl(
    int device_id,
    int B,
    const double* h_world_params, // [10]
    int n_issues,
    double h_phys,
    int step_ticks,
    int exchange_ticks,
    int chem_subdiv,
    int kernel_mode,     // 0=thread, 1=warp
    int track_extents,   // 0=lean, 1=full extents
    int fast_log,        // 0=exact_log audit mode, 1=cached_log
    int issues_per_node, // <= 0 => n_issues (single node), >0 => multi-node CUDA Graph pipeline
    int use_cuda_graph,  // 0=direct stream, 1=capture & launch cudaGraphExec_t
    int threads_per_block,
    int record_frames,   // 0=compact/viz, 1=full forensic frames
    // 4-tier viz, discrete switch, and rotor-phase controls
    int viz_stride,               // 0=off, >0=decimated frame stride
    int n_viz_channels,           // number of compact viz channels
    const int* h_viz_col_ids,     // [n_viz_channels] or nullptr
    int max_switch_events,        // 0=off, >0=compact switch event capacity per cell
    int accumulate_rotor_phases,  // 0=off (statically gated), 1=on
    // Initial conditions & per-trajectory controls
    const double* h_seed_x,       // [MOL]
    const double* h_seed_delta,   // [NS]
    const double* h_headings,     // [B, 3]
    const double* h_bath_uM,      // [B]
    const int* h_signs,           // [B]
    const int* h_policies,        // [B]
    const int* h_table_ids,       // [B]
    const int* h_has_levels,      // [B]
    int total_marks,
    const double* h_marks,        // [total_marks * 7]
    const int* h_mark_offsets,    // [B + 1]
    const double* h_kicks,        // [B * n_issues]
    const double* h_noise,        // [B * (n_issues + 1)]
    const double* h_imposed,      // [B * (n_issues + 1) * N_SHAFTS] or nullptr
    const double* h_levels,       // [B * (2 * n_issues)] or nullptr
    // Optional on-GPU Philox-4x32-10 tape generation (zero host tape prep / H2D)
    int use_gpu_philox,
    const uint64_t* h_philox_keys,    // [B] or nullptr
    const double* h_philox_params,    // [7] or nullptr
    int max_marks_per_shaft,
    double proposal_bound_rate_s,     // authoritative motor proposal-rate bound (s^-1)
    // Chebyshev lookup tables (nullable if n_tables == 0)
    int n_tables,
    const double* h_n_grid,       // [16]
    const double* h_n_nodes,      // [16]
    const double* h_n_weights,    // [6]
    const double* h_n_data,       // [n_tables * 16 * (n_issues + 1) * N_SHAFTS]
    const double* h_n_values,     // [n_tables * 16 * (n_issues + 1) * N_SHAFTS]
    const uint8_t* h_n_same,      // [n_tables * (n_issues + 1) * N_SHAFTS]
    double n_upper,
    // Outputs (host buffers)
    double* h_events_out,         // [total_marks * event_COUNT] or nullptr
    double* h_proposed_out,       // [B * (n_issues + 1) * N_SHAFTS] or nullptr
    double* h_applied_out,        // [B * (n_issues + 1) * N_SHAFTS] or nullptr
    double* h_frames_view,        // [B * (2*n_issues + 1) * view_COUNT] or nullptr
    double* h_frames_low,         // [B * (2*n_issues + 1)] or nullptr
    double* h_frames_delta,       // [B * (2*n_issues + 1) * NS] or nullptr
    double* h_frames_x,           // [B * (2*n_issues + 1) * MOL] or nullptr
    double* h_frames_cycles,      // [B * (2*n_issues + 1) * NR] or nullptr
    double* h_frames_extents,     // [B * (2*n_issues + 1) * CHANNELS] or nullptr
    double* h_viz_frames,         // [B * n_viz_frames * n_viz_channels] or nullptr
    double* h_switch_events_out,  // [B * max_switch_events * 4] or nullptr
    int* h_switch_counts_out,     // [B] or nullptr
    double* h_final_rotor_phases, // [B * (N_SHAFTS + 1)] or nullptr
    double* h_final_view,         // [B * view_COUNT]
    double* h_final_delta,        // [B * NS]
    double* h_final_x,            // [B * MOL]
    double* h_final_cycles,       // [B * NR]
    double* h_final_extents,      // [B * CHANNELS] or nullptr
    double* h_final_heat,         // [B * 3]
    double* h_final_low,          // [B]
    int* h_err_codes,             // [B]
    double* h_timings_ms,         // [4]: {h2d_ms, capture_ms, kernel_ms, d2h_ms}
    // Hooks A, B, C optional arguments
    uint64_t d_coupled_lut_addr,      // persistent read-only device LUT pointer (0 if unused)
    const double* h_initial_tangents, // [B, 3] or nullptr (Hook B)
    double* h_final_pivot_aux,        // [B, 4] or nullptr (Hook B)
    int max_jump_log,                 // >= 0 bounded forensic jump log capacity per cell (Hook C)
    double* h_jump_log_out,           // [B, max_jump_log, 2] or nullptr
    int* h_jump_log_counts,           // [B] or nullptr
    int* h_jump_log_overflow,         // [B] or nullptr
    double* h_final_jump_stats,       // [B, 4] or nullptr
    // Hook D optional arguments
    double exit_bound_rate_s,            // 0.0 when unidirectional baseline
    uint64_t d_ring_weight_addr,         // persistent read-only device table pointer (0 if unused)
    uint64_t d_switch_rate_addr,         // persistent read-only device table pointer (0 if unused)
    uint64_t d_switch_log_addr,          // persistent read-only device table pointer (0 if unused)
    const int32_t* h_direction_tape,     // [total_marks] flat CSR or nullptr
    const int* h_direction_tape_offsets, // [B + 1] per-cell offsets for length check or nullptr
    int32_t* h_direction_tape_out,       // [total_marks] optional recording output or nullptr
    int max_direction_tape_out,          // >= 0 capacity of h_direction_tape_out
    int max_thinned_log,                 // >= 0 bounded forensic thinning log capacity per cell
    double* h_thinned_log_out,           // [B, max_thinned_log, 3] or nullptr
    uint32_t* h_thinned_log_counts,      // [B] or nullptr
    int* h_thinned_log_overflow,         // [B] or nullptr
    double* h_final_switch_stats,        // [B, 5] or nullptr
    int* h_final_ring_states,            // [B, N_SHAFTS] or nullptr
    // Stage 3 optional arguments
    int decoupled_native_ring,           // 0=off, 1=native chemical ring decoupled from imposed mechanical tape
    int launch_double_first_exchange,    // 0=off, 1=double dt on first exchange tick
    double post_switch_window_s,         // >= 0.0 s local refinement window after shaft switch
    int post_switch_substep_factor,      // [1, 16] local substep factor inside post_switch_window_s
    const double* h_worlds_batch,        // [B, 10] heterogeneous per-cell WorldFieldParams or nullptr
    int32_t* h_final_jump_copies,        // [B, N_JUMP_SPECIES] or nullptr
    const CellsCfWave2bArgs* ext
) {
    if (B <= 0 || n_issues <= 0 || step_ticks <= 0 || exchange_ticks <= 0 || chem_subdiv <= 0 ||
        (step_ticks & 1) != 0 || ((step_ticks / 2) % exchange_ticks) != 0 ||
        !h_world_params || !h_seed_x || !h_seed_delta || !h_bath_uM || !h_signs || !h_policies ||
        !h_table_ids || !h_has_levels || !h_err_codes) {
        return -1;
    }
    const int n_frames_chk = 2 * n_issues;
    const int n_total_exch = n_frames_chk * ((step_ticks / 2) / exchange_ticks);
    const int seed_x_batched = (ext && ext->seed_x_batched != 0) ? 1 : 0;
    const int seed_delta_batched = (ext && ext->seed_delta_batched != 0) ? 1 : 0;
    const int* h_initial_ring_states = ext ? ext->h_initial_ring_states : nullptr;
    const int* h_initial_motor_states = ext ? ext->h_initial_motor_states : nullptr;
    const int32_t* h_seed_jump_copies = ext ? ext->h_seed_jump_copies : nullptr;
    const double* h_initial_pivot_shape = ext ? ext->h_initial_pivot_shape : nullptr;
    const double* h_bath_tape = ext ? ext->h_bath_tape : nullptr;
    const int bath_tape_start = ext ? ext->bath_tape_start : 0;
    const int bath_tape_end = ext ? ext->bath_tape_end : 0;
    double* h_exch_bath_out = ext ? ext->h_exch_bath_out : nullptr;
    int32_t* h_native_direction_tape_out = ext ? ext->h_native_direction_tape_out : nullptr;
    const int max_native_direction_tape_out = ext ? ext->max_native_direction_tape_out : 0;
    int* h_final_native_ring_states = ext ? ext->h_final_native_ring_states : nullptr;
    const int n_sample_frames = ext ? ext->n_sample_frames : 0;
    const int* h_sample_frame_to_slot = ext ? ext->h_sample_frame_to_slot : nullptr;
    double* h_sample_view = ext ? ext->h_sample_view : nullptr;
    double* h_sample_delta = ext ? ext->h_sample_delta : nullptr;
    double* h_sample_x = ext ? ext->h_sample_x : nullptr;
    int* h_sample_rings = ext ? ext->h_sample_rings : nullptr;
    int32_t* h_sample_copies = ext ? ext->h_sample_copies : nullptr;
    double* h_sample_cycles = ext ? ext->h_sample_cycles : nullptr;
    double* h_sample_extents = ext ? ext->h_sample_extents : nullptr;
    double* h_sample_tangent = ext ? ext->h_sample_tangent : nullptr;
    double* h_sample_pivot_shape = ext ? ext->h_sample_pivot_shape : nullptr;

    if (h_initial_ring_states) {
        if constexpr (HAS_SWITCH_RINGS == 0) {
            return HOST_ERR_DEVICE_TABLE_MISSING;
        } else {
            for (size_t i = 0; i < size_t(B) * N_SHAFTS; ++i) {
                if (h_initial_ring_states[i] != 0 && h_initial_ring_states[i] != 1) return -1;
            }
        }
    }
    if (h_initial_motor_states) {
        for (int b = 0; b < B; ++b) {
            bool is_ring_pol = false;
            if constexpr (HAS_SWITCH_RINGS != 0) {
                is_ring_pol =
                    (h_policies[b] == RING_POLICY_REVERSIBLE_MARK_SWITCH) ||
                    (h_policies[b] == RING_POLICY_IMPOSED_DIRECTION_TAPE);
            }
            for (int j = 0; j < N_SHAFTS; ++j) {
                const int dm = h_initial_motor_states[static_cast<size_t>(b) * N_SHAFTS + j];
                if (dm != 0 && dm != 1) return -1;
                if (!is_ring_pol && dm != 0) return -1;
            }
        }
    }
    if (h_seed_jump_copies) {
        if constexpr (HAS_DISCRETE_JUMPS == 0) {
            return HOST_ERR_DEVICE_TABLE_MISSING;
        } else {
            for (size_t i = 0; i < size_t(B) * N_JUMP_SPECIES; ++i) {
                if (h_seed_jump_copies[i] < 0) return -1;
            }
        }
    }
    if (h_initial_pivot_shape) {
        if constexpr (HAS_STOKES_PIVOT == 0) {
            return HOST_ERR_DEVICE_TABLE_MISSING;
        } else {
            for (size_t i = 0; i < size_t(B) * 2u; ++i) {
                if (!isfinite(h_initial_pivot_shape[i])) return -1;
            }
        }
    }
    if (h_bath_tape) {
        if (h_levels != nullptr) return -1;
        if (bath_tape_start < 0 || bath_tape_start > bath_tape_end || bath_tape_end > n_total_exch) {
            return -1;
        }
    }
    if (max_native_direction_tape_out < 0 ||
        (max_native_direction_tape_out > 0 && !h_native_direction_tape_out)) {
        return -1;
    }
    if (h_native_direction_tape_out || h_final_native_ring_states) {
        if constexpr (HAS_SWITCH_RINGS == 0) {
            return HOST_ERR_DEVICE_TABLE_MISSING;
        }
    }
    if (n_sample_frames < 0) return -1;
    if (n_sample_frames > 0) {
        if (!h_sample_frame_to_slot) return -1;
        for (int f = 0; f <= n_frames_chk; ++f) {
            const int sl = h_sample_frame_to_slot[f];
            if (sl != -1 && (sl < 0 || sl >= n_sample_frames)) return -1;
        }
        if (h_sample_rings) {
            if constexpr (HAS_SWITCH_RINGS == 0) return HOST_ERR_DEVICE_TABLE_MISSING;
        }
        if (h_sample_copies) {
            if constexpr (HAS_DISCRETE_JUMPS == 0) return HOST_ERR_DEVICE_TABLE_MISSING;
        }
        if (h_sample_tangent || h_sample_pivot_shape) {
            if constexpr (HAS_STOKES_PIVOT == 0) return HOST_ERR_DEVICE_TABLE_MISSING;
        }
        if (h_sample_extents && !track_extents) return -1;
    }
    if (post_switch_substep_factor < 1 || post_switch_substep_factor > 16 ||
        !isfinite(post_switch_window_s) || post_switch_window_s < 0.0 ||
        (post_switch_substep_factor > 1 && !(post_switch_window_s > 0.0)) ||
        (post_switch_window_s > 0.0 && post_switch_substep_factor == 1)) {
        return -1;
    }
    if (decoupled_native_ring != 0) {
        if constexpr (HAS_SWITCH_RINGS == 0) {
            return HOST_ERR_DEVICE_TABLE_MISSING;
        }
    }
    if constexpr (HAS_COUPLED_LUT != 0 && LUT_HAS_COEFFS != 0) {
        if (d_coupled_lut_addr == 0ull) return HOST_ERR_DEVICE_TABLE_MISSING;
    }
    if constexpr (HAS_DISCRETE_JUMPS != 0) {
        if (!h_philox_keys) return -1;
    }
    if constexpr (HAS_SWITCH_RINGS != 0) {
        if (d_ring_weight_addr == 0ull || d_switch_rate_addr == 0ull || d_switch_log_addr == 0ull) {
            return HOST_ERR_DEVICE_TABLE_MISSING;
        }
        if (!h_philox_keys) return -1;
    }
    if (max_jump_log < 0 ||
        (max_jump_log > 0 && (!h_jump_log_out || !h_jump_log_counts || !h_jump_log_overflow))) {
        return -1;
    }
    if (max_thinned_log < 0 ||
        (max_thinned_log > 0 && (!h_thinned_log_out || !h_thinned_log_counts || !h_thinned_log_overflow))) {
        return -1;
    }
    if (max_direction_tape_out < 0 || (max_direction_tape_out > 0 && !h_direction_tape_out)) {
        return -1;
    }
    if (!(isfinite(exit_bound_rate_s) && exit_bound_rate_s >= 0.0)) {
        return -11;
    }
    for (int b = 0; b < B; ++b) {
        if constexpr (
            HAS_SWITCH_RINGS != 0 &&
            ring_cfg::COUPLE_DIR_LOG != 0 &&
            (ring_cfg::REFRESH_MODE == RING_REFRESH_BOLTZMANN_RING_FLIP ||
             coop_ring_cfg::ENABLED != 0)
        ) {
            if (h_policies[b] != RING_POLICY_REVERSIBLE_MARK_SWITCH &&
                h_policies[b] != RING_POLICY_IMPOSED_DIRECTION_TAPE) {
                return -1;
            }
        }
        if (h_policies[b] == 2 && !h_imposed) return -2;
        if (h_policies[b] == 3 && (n_tables <= 0 || h_table_ids[b] < 0 || h_table_ids[b] >= n_tables)) {
            return -3;
        }
        if (h_policies[b] == RING_POLICY_REVERSIBLE_MARK_SWITCH ||
            h_policies[b] == RING_POLICY_IMPOSED_DIRECTION_TAPE) {
            if constexpr (HAS_SWITCH_RINGS == 0) {
                return HOST_ERR_DEVICE_TABLE_MISSING;
            }
        }
        if (h_policies[b] == RING_POLICY_REVERSIBLE_MARK_SWITCH && !(exit_bound_rate_s > 0.0)) {
            return -11;
        }
        if (h_policies[b] == RING_POLICY_IMPOSED_DIRECTION_TAPE) {
            if (!h_direction_tape) return HOST_ERR_DIRECTION_TAPE_LENGTH;
            if (decoupled_native_ring != 0 && !(exit_bound_rate_s > 0.0)) return -11;
        }
        if (h_has_levels[b] != 0 && !h_levels) return -7;
    }
    if (viz_stride < 0 || (viz_stride > 0 && (n_viz_channels <= 0 || !h_viz_col_ids || !h_viz_frames))) {
        return -8;
    }
    if (max_switch_events < 0 || (max_switch_events > 0 && (!h_switch_events_out || !h_switch_counts_out))) {
        return -9;
    }
    if (!(proposal_bound_rate_s > 0.0 && isfinite(proposal_bound_rate_s))) {
        return -11;
    }
    if (use_gpu_philox && h_philox_params) {
        if (fabs(h_philox_params[0] - proposal_bound_rate_s) >
            1.0e-12 * fmax(1.0, proposal_bound_rate_s)) {
            return -11;
        }
    }
    const int fm = static_cast<int>(llround(h_world_params[0]));
    if (fm != FIELD_MODE_GAUSSIAN_PLUME && fm != FIELD_MODE_LOGISTIC_SLOPE &&
        fm != FIELD_MODE_CONSTANT) {
        return -10;
    }
    if (!(h_world_params[9] > 0.0 && isfinite(h_world_params[9]))) {
        return -10;
    }
    if (h_worlds_batch) {
        for (int b = 0; b < B; ++b) {
            const double* wb = h_worlds_batch + static_cast<size_t>(b) * 10u;
            const int fmb = static_cast<int>(llround(wb[0]));
            if (fmb != FIELD_MODE_GAUSSIAN_PLUME && fmb != FIELD_MODE_LOGISTIC_SLOPE &&
                fmb != FIELD_MODE_CONSTANT) {
                return -10;
            }
            if (!(wb[9] > 0.0 && isfinite(wb[9]))) {
                return -10;
            }
        }
    }
    if (device_id >= 0) CUDA_CHECK(cudaSetDevice(device_id));
    int eff_dev = device_id;
    if (eff_dev < 0) CUDA_CHECK(cudaGetDevice(&eff_dev));
    if (kernel_mode == 1) {
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, eff_dev));
        if (sizeof(WarpSwimSmem) > static_cast<size_t>(prop.sharedMemPerBlockOptin)) {
            return HOST_ERR_SMEM_EXCEEDED;
        }
    }
    const int n_frames = 2 * n_issues;
    const int n_viz_frames = (viz_stride > 0) ? ((n_frames / viz_stride) + 1) : 0;
    const int chunk = (issues_per_node <= 0 || issues_per_node > n_issues) ? n_issues : issues_per_node;
    const int tpb = (threads_per_block > 0) ? threads_per_block : 64;

    CudaResources res;
    CUDA_CHECK(res.create_stream());
    cudaEvent_t e_start = nullptr, e_h2d = nullptr, e_cap = nullptr, e_kern = nullptr, e_d2h = nullptr;
    CUDA_CHECK(res.create_event(e_start));
    CUDA_CHECK(res.create_event(e_h2d));
    CUDA_CHECK(res.create_event(e_cap));
    CUDA_CHECK(res.create_event(e_kern));
    CUDA_CHECK(res.create_event(e_d2h));

    DeviceBatch db{};
    db.B = B;
    db.world.field_mode = fm;
    db.world.offset   = h_world_params[1];
    db.world.scale    = h_world_params[2];
    db.world.velocity = h_world_params[3];
    db.world.diff     = h_world_params[4];
    db.world.sigma    = h_world_params[5];
    db.world.c0       = h_world_params[6];
    db.world.floor    = h_world_params[7];
    db.world.amp      = h_world_params[8];
    db.world.base     = h_world_params[9];
    db.proposal_bound_rate_s = proposal_bound_rate_s;
    db.n_kicks = n_issues;
    db.n_issues = n_issues;
    db.n_frames = n_frames;
    db.n_upper = n_upper;
    db.record_frames = record_frames;
    db.viz_stride = viz_stride;
    db.n_viz_frames = n_viz_frames;
    db.n_viz_channels = n_viz_channels;
    db.max_switch_events = max_switch_events;
    db.coupled_lut = reinterpret_cast<const double*>(static_cast<uintptr_t>(d_coupled_lut_addr));
    db.max_jump_log = (HAS_DISCRETE_JUMPS != 0) ? max_jump_log : 0;
    db.exit_bound_rate_s = exit_bound_rate_s;
    db.ring_weight_table = reinterpret_cast<const double*>(static_cast<uintptr_t>(d_ring_weight_addr));
    db.switch_rate_table = reinterpret_cast<const double*>(static_cast<uintptr_t>(d_switch_rate_addr));
    db.switch_log_table = reinterpret_cast<const double*>(static_cast<uintptr_t>(d_switch_log_addr));
    db.max_thinned_log = (HAS_SWITCH_RINGS != 0) ? max_thinned_log : 0;
    db.decoupled_native_ring = (HAS_SWITCH_RINGS != 0 && decoupled_native_ring != 0) ? 1 : 0;
    db.launch_double_first_exchange = (launch_double_first_exchange != 0) ? 1 : 0;
    db.post_switch_substep_factor = post_switch_substep_factor;
    db.post_switch_window_s = post_switch_window_s;
    db.bath_tape_start = bath_tape_start;
    db.bath_tape_end = bath_tape_end;
    db.bath_tape_len = (h_bath_tape && bath_tape_end > bath_tape_start) ? (bath_tape_end - bath_tape_start) : 0;
    db.n_total_exch = n_total_exch;
    db.n_sample_frames = n_sample_frames;

    #define ALLOC(ptr, cnt) CUDA_CHECK(res.malloc_dev((ptr), (cnt)))
    #define H2D(dst, src, cnt) do { if ((cnt) > 0 && (src)) { CUDA_CHECK(cudaMemcpyAsync((dst), (src), (cnt) * sizeof(*(dst)), cudaMemcpyHostToDevice, res.stream)); } } while (0)
    #define D2H(dst, src, cnt) do { if ((cnt) > 0 && (dst) && (src)) { CUDA_CHECK(cudaMemcpyAsync((dst), (src), (cnt) * sizeof(*(dst)), cudaMemcpyDeviceToHost, res.stream)); } } while (0)

    // State allocations
    ALLOC(db.x, size_t(MOL) * B);
    ALLOC(db.xc, size_t(MOL) * B);
    ALLOC(db.log_x, size_t(MOL) * B);
    ALLOC(db.inv_x, size_t(MOL) * B);
    if (kernel_mode == 0) {
        ALLOC(db.pred, size_t(MOL) * B);
        ALLOC(db.d_buf, size_t(NV) * B);
    } else {
        ALLOC(db.warp_cold, size_t(B));
    }
    ALLOC(db.delta, size_t(NS) * B);
    ALLOC(db.dc, size_t(NS) * B);
    ALLOC(db.ext, size_t(NR > 0 ? NR : 1) * B);
    ALLOC(db.ec, size_t(NR > 0 ? NR : 1) * B);
    if (track_extents) {
        ALLOC(db.reactions, size_t(CHANNELS) * B);
        ALLOC(db.rc, size_t(CHANNELS) * B);
    }
    ALLOC(db.v, size_t(view_COUNT) * B);
    ALLOC(db.err, size_t(view_COUNT) * B);
    ALLOC(db.cmd, size_t(N_SHAFTS) * B);
    ALLOC(db.prop0, size_t(N_SHAFTS) * B);
    ALLOC(db.aux, size_t(B));
    if (accumulate_rotor_phases) {
        ALLOC(db.rotor_phase, size_t(N_SHAFTS + 1) * B);
        ALLOC(db.rotor_phase_e, size_t(N_SHAFTS + 1) * B);
        if (h_final_rotor_phases) ALLOC(db.final_rotor_phases, size_t(B) * (N_SHAFTS + 1));
    }
    if constexpr (HAS_STOKES_PIVOT != 0) {
        if (h_final_pivot_aux) ALLOC(db.final_pivot_aux, size_t(B) * 4);
    } else {
        (void)h_final_pivot_aux;
    }
    if constexpr (HAS_DISCRETE_JUMPS != 0) {
        ALLOC(db.jump_remaining, size_t(TOTAL_JUMP_CHANNELS > 0 ? TOTAL_JUMP_CHANNELS : 1) * B);
        ALLOC(db.jump_fired, size_t(TOTAL_JUMP_CHANNELS > 0 ? TOTAL_JUMP_CHANNELS : 1) * B);
        if (kernel_mode == 1) {
            ALLOC(db.jump_rate, size_t(TOTAL_JUMP_CHANNELS > 0 ? TOTAL_JUMP_CHANNELS : 1) * B);
        }
        ALLOC(db.jump_copies, size_t(N_JUMP_SPECIES > 0 ? N_JUMP_SPECIES : 1) * B);
        ALLOC(db.jump_rem_conc, size_t(N_JUMP_SPECIES > 0 ? N_JUMP_SPECIES : 1) * B);
        if constexpr (jump_cfg::CHEMISTRY_INTEGRATOR == 1) {
            if (kernel_mode == 0) {
                ALLOC(db.d_a_buf, size_t(NV) * B);
                ALLOC(db.d_b_buf, size_t(NV) * B);
            }
            if (track_extents) {
                ALLOC(db.rk3_net_a, size_t(CHANNELS) * B);
                ALLOC(db.rk3_net_b, size_t(CHANNELS) * B);
            }
        }
        if (max_jump_log > 0) {
            ALLOC(db.jump_log_out, size_t(B) * max_jump_log * 2);
            ALLOC(db.jump_log_counts, size_t(B));
            ALLOC(db.jump_log_overflow, size_t(B));
        }
        if (h_final_jump_stats) ALLOC(db.final_jump_stats, size_t(B) * 4);
        if (h_final_jump_copies) {
            ALLOC(db.final_jump_copies, size_t(B) * (N_JUMP_SPECIES > 0 ? N_JUMP_SPECIES : 1));
        }
    } else {
        (void)h_final_jump_stats;
        (void)h_final_jump_copies;
    }
    if constexpr (HAS_SWITCH_RINGS != 0) {
        if constexpr (HAS_ACTIVE_REFRESH_QUEUE != 0) {
            ALLOC(db.refresh_queues, size_t(B));
        }
        if (max_thinned_log > 0) {
            ALLOC(db.thinned_log_out, size_t(B) * max_thinned_log * 3);
            ALLOC(db.thinned_log_counts, size_t(B));
            ALLOC(db.thinned_log_overflow, size_t(B));
        }
        if (h_final_switch_stats) ALLOC(db.final_switch_stats, size_t(B) * 5);
        if (h_final_ring_states) ALLOC(db.final_ring_states, size_t(B) * N_SHAFTS);
        if (h_final_native_ring_states) ALLOC(db.final_native_ring_states, size_t(B) * N_SHAFTS);
    } else {
        (void)h_final_switch_stats;
        (void)h_final_ring_states;
        (void)h_final_native_ring_states;
    }

    // Input allocations
    double *d_seed_x = nullptr, *d_seed_delta = nullptr, *d_headings = nullptr, *d_bath = nullptr;
    double *d_initial_tangents = nullptr, *d_worlds_batch = nullptr;
    double *d_initial_pivot_shape = nullptr, *d_bath_tape = nullptr;
    int *d_initial_ring_states = nullptr, *d_initial_motor_states = nullptr;
    int *d_sample_frame_to_slot = nullptr;
    int32_t *d_seed_jump_copies = nullptr;
    int *d_signs = nullptr, *d_policies = nullptr, *d_table_ids = nullptr, *d_has_levels = nullptr;
    double *d_marks = nullptr, *d_kicks = nullptr, *d_noise = nullptr, *d_imposed = nullptr, *d_levels = nullptr;
    int *d_mark_offsets = nullptr;
    int *d_viz_col_ids = nullptr;

    ALLOC(d_seed_x, size_t(MOL) * (seed_x_batched ? size_t(B) : 1u));
    ALLOC(d_seed_delta, size_t(NS) * (seed_delta_batched ? size_t(B) : 1u));
    ALLOC(d_headings, size_t(B) * 3);
    if (h_initial_tangents) ALLOC(d_initial_tangents, size_t(B) * 3);
    if (h_initial_pivot_shape) ALLOC(d_initial_pivot_shape, size_t(B) * 2u);
    if (h_initial_ring_states) ALLOC(d_initial_ring_states, size_t(B) * N_SHAFTS);
    if (h_initial_motor_states) ALLOC(d_initial_motor_states, size_t(B) * N_SHAFTS);
    if constexpr (HAS_DISCRETE_JUMPS != 0 && N_JUMP_SPECIES > 0) {
        if (h_seed_jump_copies) ALLOC(d_seed_jump_copies, size_t(B) * N_JUMP_SPECIES);
    }
    if (h_bath_tape && db.bath_tape_len > 0) {
        ALLOC(d_bath_tape, size_t(B) * static_cast<size_t>(db.bath_tape_len));
    }
    if (h_worlds_batch) ALLOC(d_worlds_batch, size_t(B) * 10u);
    ALLOC(d_bath, size_t(B));
    ALLOC(d_signs, size_t(B));
    ALLOC(d_policies, size_t(B));
    ALLOC(d_table_ids, size_t(B));
    ALLOC(d_has_levels, size_t(B));
    ALLOC(d_mark_offsets, size_t(B + 1));
    ALLOC(d_kicks, size_t(B) * n_issues);
    ALLOC(d_noise, size_t(B) * (n_issues + 1));
    if (h_imposed) ALLOC(d_imposed, size_t(B) * (n_issues + 1) * N_SHAFTS);
    if (h_levels) ALLOC(d_levels, size_t(B) * n_frames);
    if (viz_stride > 0) {
        ALLOC(d_viz_col_ids, size_t(n_viz_channels));
        ALLOC(db.viz_frames, size_t(B) * n_viz_frames * n_viz_channels);
    }
    if (max_switch_events > 0) {
        ALLOC(db.switch_events_out, size_t(B) * max_switch_events * 4);
        ALLOC(db.switch_counts_out, size_t(B));
    }

    uint64_t* d_philox_keys = nullptr;
    uint64_t* d_cell_keys = nullptr;
    int* d_philox_counts = nullptr;
    int actual_total_marks = total_marks;
    if (use_gpu_philox) {
        if (!h_philox_keys || !h_philox_params || max_marks_per_shaft <= 0) return -4;
        ALLOC(d_philox_keys, size_t(B));
        ALLOC(d_philox_counts, size_t(B));
    } else {
        if (!h_headings || !h_mark_offsets || !h_kicks || !h_noise || (total_marks > 0 && !h_marks)) {
            return -1;
        }
        ALLOC(d_marks, size_t(total_marks > 0 ? total_marks : 1) * EVENT_COLUMNS);
        if constexpr (HAS_DISCRETE_JUMPS != 0 || HAS_SWITCH_RINGS != 0) {
            ALLOC(d_cell_keys, size_t(B));
        }
    }

    double *d_n_grid = nullptr, *d_n_nodes = nullptr, *d_n_weights = nullptr, *d_n_data = nullptr, *d_n_values = nullptr;
    uint8_t *d_n_same = nullptr;
    if (n_tables > 0) {
        const size_t ni = size_t(n_issues) + 1;
        ALLOC(d_n_grid, 16);
        ALLOC(d_n_nodes, 16);
        ALLOC(d_n_weights, 6);
        ALLOC(d_n_data, size_t(n_tables) * 16 * ni * N_SHAFTS);
        ALLOC(d_n_values, size_t(n_tables) * 16 * ni * N_SHAFTS);
        ALLOC(d_n_same, size_t(n_tables) * ni * N_SHAFTS);
    }

    // Phase 1: H2D (and on-GPU Philox-4x32-10 tape generation if enabled)
    CUDA_CHECK(cudaEventRecord(e_start, res.stream));
    H2D(d_seed_x, h_seed_x, size_t(MOL) * (seed_x_batched ? size_t(B) : 1u));
    H2D(d_seed_delta, h_seed_delta, size_t(NS) * (seed_delta_batched ? size_t(B) : 1u));
    if (h_initial_tangents) H2D(d_initial_tangents, h_initial_tangents, size_t(B) * 3);
    if (h_initial_pivot_shape) H2D(d_initial_pivot_shape, h_initial_pivot_shape, size_t(B) * 2u);
    if (h_initial_ring_states) H2D(d_initial_ring_states, h_initial_ring_states, size_t(B) * N_SHAFTS);
    if (h_initial_motor_states) H2D(d_initial_motor_states, h_initial_motor_states, size_t(B) * N_SHAFTS);
    if constexpr (HAS_DISCRETE_JUMPS != 0 && N_JUMP_SPECIES > 0) {
        if (h_seed_jump_copies) H2D(d_seed_jump_copies, h_seed_jump_copies, size_t(B) * N_JUMP_SPECIES);
    }
    if (h_bath_tape && db.bath_tape_len > 0) {
        H2D(d_bath_tape, h_bath_tape, size_t(B) * static_cast<size_t>(db.bath_tape_len));
    }
    db.bath_tape = d_bath_tape;
    if (h_worlds_batch) H2D(d_worlds_batch, h_worlds_batch, size_t(B) * 10u);
    db.worlds_arr = d_worlds_batch;
    H2D(d_bath, h_bath_uM, size_t(B));
    H2D(d_signs, h_signs, size_t(B));
    H2D(d_policies, h_policies, size_t(B));
    H2D(d_table_ids, h_table_ids, size_t(B));
    H2D(d_has_levels, h_has_levels, size_t(B));
    if (viz_stride > 0) H2D(d_viz_col_ids, h_viz_col_ids, size_t(n_viz_channels));
    std::vector<int> actual_offsets_vec;
    if (use_gpu_philox) {
        H2D(d_philox_keys, h_philox_keys, size_t(B));
        PhiloxTapeParams tp{
            h_philox_params[0], exit_bound_rate_s, h_philox_params[1], h_philox_params[2],
            h_philox_params[3], h_philox_params[4], h_philox_params[5],
            h_philox_params[6], max_marks_per_shaft
        };
        const double horizon = n_issues * tp.issue_dt_s;
        const int pblk = (B + 63) / 64;
        k_philox_count_and_streams<<<pblk, 64, 0, res.stream>>>(
            B, n_issues, horizon, tp, d_philox_keys, d_headings, d_kicks, d_noise, d_philox_counts
        );
        CUDA_CHECK(cudaGetLastError());
        std::vector<int> h_counts(B);
        actual_offsets_vec.assign(B + 1, 0);
        D2H(h_counts.data(), d_philox_counts, size_t(B));
        CUDA_CHECK(cudaStreamSynchronize(res.stream));
        int64_t running = 0;
        for (int b = 0; b < B; ++b) {
            if (h_counts[b] < 0) return -5; // Philox max_marks_per_shaft overflow
            running += static_cast<int64_t>(h_counts[b]);
            if (running > static_cast<int64_t>(INT_MAX)) return -6; // int32 total_marks overflow
            actual_offsets_vec[b + 1] = static_cast<int>(running);
        }
        actual_total_marks = actual_offsets_vec[B];
        ALLOC(d_marks, size_t(actual_total_marks > 0 ? actual_total_marks : 1) * EVENT_COLUMNS);
        H2D(d_mark_offsets, actual_offsets_vec.data(), size_t(B + 1));
        if (actual_total_marks > 0) {
            k_philox_fill_marks<<<pblk, 64, 0, res.stream>>>(
                B, horizon, tp, d_philox_keys, d_mark_offsets, d_marks
            );
            CUDA_CHECK(cudaGetLastError());
        }
    } else {
        H2D(d_headings, h_headings, size_t(B) * 3);
        if (total_marks > 0) H2D(d_marks, h_marks, size_t(total_marks) * EVENT_COLUMNS);
        H2D(d_mark_offsets, h_mark_offsets, size_t(B + 1));
        H2D(d_kicks, h_kicks, size_t(B) * n_issues);
        H2D(d_noise, h_noise, size_t(B) * (n_issues + 1));
        if constexpr (HAS_DISCRETE_JUMPS != 0 || HAS_SWITCH_RINGS != 0) {
            H2D(d_cell_keys, h_philox_keys, size_t(B));
        }
    }

    // Hook D per-cell direction-tape length check (-12 on mismatch) & H2D / output allocation
    int32_t* d_direction_tape_in = nullptr;
    int32_t* d_direction_tape_out = nullptr;
    int32_t* d_native_direction_tape_out = nullptr;
    if constexpr (HAS_SWITCH_RINGS != 0) {
        const int* chk_offs = use_gpu_philox ? actual_offsets_vec.data() : h_mark_offsets;
        if (h_direction_tape) {
            if (!h_direction_tape_offsets) return HOST_ERR_DIRECTION_TAPE_LENGTH;
            for (int b = 0; b < B; ++b) {
                const int exp_len = chk_offs[b + 1] - chk_offs[b];
                const int got_len = h_direction_tape_offsets[b + 1] - h_direction_tape_offsets[b];
                if (got_len != exp_len) return HOST_ERR_DIRECTION_TAPE_LENGTH;
            }
            if (actual_total_marks > 0) {
                ALLOC(d_direction_tape_in, size_t(actual_total_marks));
                H2D(d_direction_tape_in, h_direction_tape, size_t(actual_total_marks));
            }
        }
        if (h_direction_tape_out) {
            if (actual_total_marks > max_direction_tape_out) {
                return HOST_ERR_DIRECTION_TAPE_LENGTH;
            }
            if (actual_total_marks > 0) {
                ALLOC(d_direction_tape_out, size_t(actual_total_marks));
                CUDA_CHECK(cudaMemsetAsync(
                    d_direction_tape_out, 0, size_t(actual_total_marks) * sizeof(int32_t), res.stream
                ));
            }
        }
        if (h_native_direction_tape_out) {
            if (actual_total_marks > max_native_direction_tape_out) {
                return HOST_ERR_DIRECTION_TAPE_LENGTH;
            }
            if (actual_total_marks > 0) {
                ALLOC(d_native_direction_tape_out, size_t(actual_total_marks));
                CUDA_CHECK(cudaMemsetAsync(
                    d_native_direction_tape_out, 0, size_t(actual_total_marks) * sizeof(int32_t), res.stream
                ));
            }
        }
    } else {
        (void)h_direction_tape;
        (void)h_direction_tape_offsets;
        (void)h_direction_tape_out;
        (void)max_direction_tape_out;
        (void)h_native_direction_tape_out;
        (void)max_native_direction_tape_out;
    }
    if (h_imposed) H2D(d_imposed, h_imposed, size_t(B) * (n_issues + 1) * N_SHAFTS);
    if (h_levels) H2D(d_levels, h_levels, size_t(B) * n_frames);
    if (n_tables > 0) {
        const size_t ni = size_t(n_issues) + 1;
        H2D(d_n_grid, h_n_grid, 16);
        H2D(d_n_nodes, h_n_nodes, 16);
        H2D(d_n_weights, h_n_weights, 6);
        H2D(d_n_data, h_n_data, size_t(n_tables) * 16 * ni * N_SHAFTS);
        H2D(d_n_values, h_n_values, size_t(n_tables) * 16 * ni * N_SHAFTS);
        H2D(d_n_same, h_n_same, size_t(n_tables) * ni * N_SHAFTS);
    }

    // Output allocations
    if (h_events_out && !use_gpu_philox) {
        ALLOC(db.events_out, size_t(actual_total_marks > 0 ? actual_total_marks : 1) * event_COUNT);
    }
    if (h_proposed_out) ALLOC(db.proposed_out, size_t(B) * (n_issues + 1) * N_SHAFTS);
    if (h_applied_out) ALLOC(db.applied_out, size_t(B) * (n_issues + 1) * N_SHAFTS);
    if (h_frames_low) ALLOC(db.frames_low, size_t(B) * (n_frames + 1));
    if (record_frames) {
        ALLOC(db.frames_view, size_t(B) * (n_frames + 1) * view_COUNT);
        ALLOC(db.frames_delta, size_t(B) * (n_frames + 1) * NS);
        ALLOC(db.frames_x, size_t(B) * (n_frames + 1) * MOL);
        ALLOC(db.frames_cycles, size_t(B) * (n_frames + 1) * (NR > 0 ? NR : 1));
        if (track_extents && h_frames_extents) {
            ALLOC(db.frames_extents, size_t(B) * (n_frames + 1) * CHANNELS);
        }
    }
    if (h_exch_bath_out) {
        ALLOC(db.exch_bath_out, size_t(B) * (static_cast<size_t>(n_total_exch) + 1u));
    }
    if (n_sample_frames > 0) {
        ALLOC(d_sample_frame_to_slot, size_t(n_frames) + 1u);
        H2D(d_sample_frame_to_slot, h_sample_frame_to_slot, size_t(n_frames) + 1u);
        db.sample_frame_to_slot = d_sample_frame_to_slot;
        const size_t bs = size_t(B) * static_cast<size_t>(n_sample_frames);
        if (h_sample_view) ALLOC(db.sample_view, bs * view_COUNT);
        if (h_sample_delta) ALLOC(db.sample_delta, bs * NS);
        if (h_sample_x) ALLOC(db.sample_x, bs * MOL);
        if constexpr (HAS_SWITCH_RINGS != 0) {
            if (h_sample_rings) ALLOC(db.sample_rings, bs * N_SHAFTS);
        } else {
            (void)h_sample_rings;
        }
        if constexpr (HAS_DISCRETE_JUMPS != 0 && N_JUMP_SPECIES > 0) {
            if (h_sample_copies) ALLOC(db.sample_copies, bs * N_JUMP_SPECIES);
        } else {
            (void)h_sample_copies;
        }
        if (h_sample_cycles && NR > 0) ALLOC(db.sample_cycles, bs * NR);
        if (track_extents && h_sample_extents) ALLOC(db.sample_extents, bs * CHANNELS);
        if constexpr (HAS_STOKES_PIVOT != 0) {
            if (h_sample_tangent) ALLOC(db.sample_tangent, bs * 3u);
            if (h_sample_pivot_shape) ALLOC(db.sample_pivot_shape, bs * 2u);
        } else {
            (void)h_sample_tangent;
            (void)h_sample_pivot_shape;
        }
    }
    ALLOC(db.final_view, size_t(B) * view_COUNT);
    ALLOC(db.final_delta, size_t(B) * NS);
    ALLOC(db.final_x, size_t(B) * MOL);
    ALLOC(db.final_cycles, size_t(B) * (NR > 0 ? NR : 1));
    if (track_extents && h_final_extents) ALLOC(db.final_extents, size_t(B) * CHANNELS);
    ALLOC(db.final_heat, size_t(B) * 3);
    ALLOC(db.final_low, size_t(B));

    db.marks = d_marks;
    db.mark_offsets = d_mark_offsets;
    db.kicks = d_kicks;
    db.noise = d_noise;
    db.imposed = d_imposed;
    db.levels = d_levels;
    db.n_grid = d_n_grid;
    db.n_nodes = d_n_nodes;
    db.n_weights = d_n_weights;
    db.n_data = d_n_data;
    db.n_values = d_n_values;
    db.n_same = d_n_same;
    db.viz_col_ids = d_viz_col_ids;
    db.cell_keys = use_gpu_philox ? d_philox_keys : d_cell_keys;
    db.direction_tape_in = d_direction_tape_in;
    db.direction_tape_out = d_direction_tape_out;
    db.native_direction_tape_out = d_native_direction_tape_out;
    CUDA_CHECK(cudaEventRecord(e_h2d, res.stream));

    // Phase 2 & 3: Capture outer CUDA Graph window pipeline (thread-local mode) and execute
    const int warp_jump_layout = (kernel_mode == 1) ? 1 : 0;
    auto emit_pipeline = [&]() {
        const int init_blk = (B + 64 - 1) / 64;
        k_init_cells<<<init_blk, 64, 0, res.stream>>>(
            db, d_seed_x, d_seed_delta, d_headings, d_initial_tangents, d_bath,
            d_signs, d_policies, d_table_ids, d_has_levels, track_extents, warp_jump_layout,
            seed_x_batched, seed_delta_batched, d_initial_ring_states,
            d_seed_jump_copies, d_initial_pivot_shape, d_initial_motor_states
        );
        for (int ist = 0; ist < n_issues; ist += chunk) {
            const int icnt = (ist + chunk <= n_issues) ? chunk : (n_issues - ist);
            dispatch_advance(
                res.stream, db, kernel_mode, track_extents, fast_log, accumulate_rotor_phases,
                ist, icnt, h_phys, step_ticks, exchange_ticks, chem_subdiv, tpb
            );
        }
    };

    CUDA_CHECK(prepare_kernel_attrs(kernel_mode, track_extents, fast_log, accumulate_rotor_phases));

    if (use_cuda_graph) {
        CUDA_CHECK(cudaStreamSynchronize(res.stream));
        CUDA_CHECK(cudaStreamBeginCapture(res.stream, cudaStreamCaptureModeThreadLocal));
        res.capturing = true;
        emit_pipeline();
        cudaError_t end_rc = cudaStreamEndCapture(res.stream, &res.graph);
        res.capturing = false;
        CUDA_CHECK(end_rc);
        CUDA_CHECK(cudaGraphInstantiate(&res.graph_exec, res.graph, 0));
        CUDA_CHECK(cudaEventRecord(e_cap, res.stream));
        CUDA_CHECK(cudaGraphLaunch(res.graph_exec, res.stream));
        CUDA_CHECK(cudaEventRecord(e_kern, res.stream));
    } else {
        CUDA_CHECK(cudaEventRecord(e_cap, res.stream));
        emit_pipeline();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(e_kern, res.stream));
    }

    // Phase 4: D2H
    if (actual_total_marks > 0 && db.events_out && h_events_out) {
        D2H(h_events_out, db.events_out, size_t(actual_total_marks) * event_COUNT);
    }
    D2H(h_proposed_out, db.proposed_out, size_t(B) * (n_issues + 1) * N_SHAFTS);
    D2H(h_applied_out, db.applied_out, size_t(B) * (n_issues + 1) * N_SHAFTS);
    D2H(h_frames_low, db.frames_low, size_t(B) * (n_frames + 1));
    if (record_frames) {
        D2H(h_frames_view, db.frames_view, size_t(B) * (n_frames + 1) * view_COUNT);
        D2H(h_frames_delta, db.frames_delta, size_t(B) * (n_frames + 1) * NS);
        D2H(h_frames_x, db.frames_x, size_t(B) * (n_frames + 1) * MOL);
        if (NR > 0) D2H(h_frames_cycles, db.frames_cycles, size_t(B) * (n_frames + 1) * NR);
        if (track_extents) D2H(h_frames_extents, db.frames_extents, size_t(B) * (n_frames + 1) * CHANNELS);
    }
    if (viz_stride > 0) {
        D2H(h_viz_frames, db.viz_frames, size_t(B) * n_viz_frames * n_viz_channels);
    }
    if (max_switch_events > 0) {
        D2H(h_switch_events_out, db.switch_events_out, size_t(B) * max_switch_events * 4);
        D2H(h_switch_counts_out, db.switch_counts_out, size_t(B));
    }
    if (accumulate_rotor_phases && h_final_rotor_phases) {
        D2H(h_final_rotor_phases, db.final_rotor_phases, size_t(B) * (N_SHAFTS + 1));
    }
    D2H(h_final_view, db.final_view, size_t(B) * view_COUNT);
    D2H(h_final_delta, db.final_delta, size_t(B) * NS);
    D2H(h_final_x, db.final_x, size_t(B) * MOL);
    if (NR > 0) D2H(h_final_cycles, db.final_cycles, size_t(B) * NR);
    if (track_extents) D2H(h_final_extents, db.final_extents, size_t(B) * CHANNELS);
    D2H(h_final_heat, db.final_heat, size_t(B) * 3);
    D2H(h_final_low, db.final_low, size_t(B));
    if constexpr (HAS_STOKES_PIVOT != 0) {
        if (h_final_pivot_aux && db.final_pivot_aux) {
            D2H(h_final_pivot_aux, db.final_pivot_aux, size_t(B) * 4);
        }
    }
    if constexpr (HAS_DISCRETE_JUMPS != 0) {
        if (max_jump_log > 0) {
            D2H(h_jump_log_out, db.jump_log_out, size_t(B) * max_jump_log * 2);
            D2H(h_jump_log_counts, db.jump_log_counts, size_t(B));
            D2H(h_jump_log_overflow, db.jump_log_overflow, size_t(B));
        }
        if (h_final_jump_stats && db.final_jump_stats) {
            D2H(h_final_jump_stats, db.final_jump_stats, size_t(B) * 4);
        }
        if (h_final_jump_copies && db.final_jump_copies && N_JUMP_SPECIES > 0) {
            D2H(h_final_jump_copies, db.final_jump_copies, size_t(B) * N_JUMP_SPECIES);
        }
    }
    if constexpr (HAS_SWITCH_RINGS != 0) {
        if (actual_total_marks > 0 && h_direction_tape_out && db.direction_tape_out) {
            D2H(h_direction_tape_out, db.direction_tape_out, size_t(actual_total_marks));
        }
        if (actual_total_marks > 0 && h_native_direction_tape_out && db.native_direction_tape_out) {
            D2H(h_native_direction_tape_out, db.native_direction_tape_out, size_t(actual_total_marks));
        }
        if (max_thinned_log > 0) {
            D2H(h_thinned_log_out, db.thinned_log_out, size_t(B) * max_thinned_log * 3);
            D2H(h_thinned_log_counts, db.thinned_log_counts, size_t(B));
            D2H(h_thinned_log_overflow, db.thinned_log_overflow, size_t(B));
        }
        if (h_final_switch_stats && db.final_switch_stats) {
            D2H(h_final_switch_stats, db.final_switch_stats, size_t(B) * 5);
        }
        if (h_final_ring_states && db.final_ring_states) {
            D2H(h_final_ring_states, db.final_ring_states, size_t(B) * N_SHAFTS);
        }
        if (h_final_native_ring_states && db.final_native_ring_states) {
            D2H(h_final_native_ring_states, db.final_native_ring_states, size_t(B) * N_SHAFTS);
        }
    }
    if (h_exch_bath_out && db.exch_bath_out) {
        D2H(h_exch_bath_out, db.exch_bath_out, size_t(B) * (static_cast<size_t>(n_total_exch) + 1u));
    }
    if (n_sample_frames > 0) {
        const size_t bs = size_t(B) * static_cast<size_t>(n_sample_frames);
        D2H(h_sample_view, db.sample_view, bs * view_COUNT);
        D2H(h_sample_delta, db.sample_delta, bs * NS);
        D2H(h_sample_x, db.sample_x, bs * MOL);
        if constexpr (HAS_SWITCH_RINGS != 0) {
            D2H(h_sample_rings, db.sample_rings, bs * N_SHAFTS);
        }
        if constexpr (HAS_DISCRETE_JUMPS != 0 && N_JUMP_SPECIES > 0) {
            D2H(h_sample_copies, db.sample_copies, bs * N_JUMP_SPECIES);
        }
        if (NR > 0) D2H(h_sample_cycles, db.sample_cycles, bs * NR);
        if (track_extents) D2H(h_sample_extents, db.sample_extents, bs * CHANNELS);
        if constexpr (HAS_STOKES_PIVOT != 0) {
            D2H(h_sample_tangent, db.sample_tangent, bs * 3u);
            D2H(h_sample_pivot_shape, db.sample_pivot_shape, bs * 2u);
        }
    }
    std::vector<CellAux> h_aux(B);
    D2H(h_aux.data(), db.aux, size_t(B));
    CUDA_CHECK(cudaEventRecord(e_d2h, res.stream));
    CUDA_CHECK(cudaStreamSynchronize(res.stream));
    CUDA_CHECK(cudaGetLastError());

    for (int b = 0; b < B; ++b) h_err_codes[b] = h_aux[b].err_code;

    float t_h2d = 0.0f, t_cap = 0.0f, t_kern = 0.0f, t_d2h = 0.0f;
    cudaEventElapsedTime(&t_h2d, e_start, e_h2d);
    cudaEventElapsedTime(&t_cap, e_h2d, e_cap);
    cudaEventElapsedTime(&t_kern, e_cap, e_kern);
    cudaEventElapsedTime(&t_d2h, e_kern, e_d2h);
    if (h_timings_ms) {
        h_timings_ms[0] = double(t_h2d);
        h_timings_ms[1] = double(t_cap);
        h_timings_ms[2] = double(t_kern);
        h_timings_ms[3] = double(t_d2h);
    }

    #undef ALLOC
    #undef H2D
    #undef D2H
    return 0;
}

extern "C" int cells_cf_run_trajectories_batch(
    int device_id, int B, const double* h_world_params, int n_issues,
    double h_phys, int step_ticks, int exchange_ticks, int chem_subdiv,
    int kernel_mode, int track_extents, int fast_log, int issues_per_node,
    int use_cuda_graph, int threads_per_block, int record_frames,
    int viz_stride, int n_viz_channels, const int* h_viz_col_ids,
    int max_switch_events, int accumulate_rotor_phases,
    const double* h_seed_x, const double* h_seed_delta, const double* h_headings,
    const double* h_bath_uM, const int* h_signs, const int* h_policies,
    const int* h_table_ids, const int* h_has_levels, int total_marks,
    const double* h_marks, const int* h_mark_offsets, const double* h_kicks,
    const double* h_noise, const double* h_imposed, const double* h_levels,
    int use_gpu_philox, const uint64_t* h_philox_keys, const double* h_philox_params,
    int max_marks_per_shaft, double proposal_bound_rate_s,
    int n_tables, const double* h_n_grid, const double* h_n_nodes,
    const double* h_n_weights, const double* h_n_data, const double* h_n_values,
    const uint8_t* h_n_same, double n_upper,
    double* h_events_out, double* h_proposed_out, double* h_applied_out,
    double* h_frames_view, double* h_frames_low, double* h_frames_delta,
    double* h_frames_x, double* h_frames_cycles, double* h_frames_extents,
    double* h_viz_frames, double* h_switch_events_out, int* h_switch_counts_out,
    double* h_final_rotor_phases, double* h_final_view, double* h_final_delta,
    double* h_final_x, double* h_final_cycles, double* h_final_extents,
    double* h_final_heat, double* h_final_low, int* h_err_codes, double* h_timings_ms,
    uint64_t d_coupled_lut_addr, const double* h_initial_tangents,
    double* h_final_pivot_aux, int max_jump_log, double* h_jump_log_out,
    int* h_jump_log_counts, int* h_jump_log_overflow, double* h_final_jump_stats,
    double exit_bound_rate_s, uint64_t d_ring_weight_addr, uint64_t d_switch_rate_addr,
    uint64_t d_switch_log_addr, const int32_t* h_direction_tape,
    const int* h_direction_tape_offsets, int32_t* h_direction_tape_out,
    int max_direction_tape_out, int max_thinned_log, double* h_thinned_log_out,
    uint32_t* h_thinned_log_counts, int* h_thinned_log_overflow,
    double* h_final_switch_stats, int* h_final_ring_states,
    int decoupled_native_ring, int launch_double_first_exchange,
    double post_switch_window_s, int post_switch_substep_factor,
    const double* h_worlds_batch, int32_t* h_final_jump_copies
) {
    return cells_cf_run_trajectories_batch_impl(
        device_id, B, h_world_params, n_issues, h_phys, step_ticks, exchange_ticks, chem_subdiv,
        kernel_mode, track_extents, fast_log, issues_per_node, use_cuda_graph, threads_per_block,
        record_frames, viz_stride, n_viz_channels, h_viz_col_ids, max_switch_events,
        accumulate_rotor_phases, h_seed_x, h_seed_delta, h_headings, h_bath_uM, h_signs,
        h_policies, h_table_ids, h_has_levels, total_marks, h_marks, h_mark_offsets, h_kicks,
        h_noise, h_imposed, h_levels, use_gpu_philox, h_philox_keys, h_philox_params,
        max_marks_per_shaft, proposal_bound_rate_s, n_tables, h_n_grid, h_n_nodes, h_n_weights,
        h_n_data, h_n_values, h_n_same, n_upper, h_events_out, h_proposed_out, h_applied_out,
        h_frames_view, h_frames_low, h_frames_delta, h_frames_x, h_frames_cycles, h_frames_extents,
        h_viz_frames, h_switch_events_out, h_switch_counts_out, h_final_rotor_phases, h_final_view,
        h_final_delta, h_final_x, h_final_cycles, h_final_extents, h_final_heat, h_final_low,
        h_err_codes, h_timings_ms, d_coupled_lut_addr, h_initial_tangents, h_final_pivot_aux,
        max_jump_log, h_jump_log_out, h_jump_log_counts, h_jump_log_overflow, h_final_jump_stats,
        exit_bound_rate_s, d_ring_weight_addr, d_switch_rate_addr, d_switch_log_addr,
        h_direction_tape, h_direction_tape_offsets, h_direction_tape_out, max_direction_tape_out,
        max_thinned_log, h_thinned_log_out, h_thinned_log_counts, h_thinned_log_overflow,
        h_final_switch_stats, h_final_ring_states, decoupled_native_ring,
        launch_double_first_exchange, post_switch_window_s, post_switch_substep_factor,
        h_worlds_batch, h_final_jump_copies, nullptr
    );
}

extern "C" int cells_cf_run_trajectories_batch_ext(
    int device_id, int B, const double* h_world_params, int n_issues,
    double h_phys, int step_ticks, int exchange_ticks, int chem_subdiv,
    int kernel_mode, int track_extents, int fast_log, int issues_per_node,
    int use_cuda_graph, int threads_per_block, int record_frames,
    int viz_stride, int n_viz_channels, const int* h_viz_col_ids,
    int max_switch_events, int accumulate_rotor_phases,
    const double* h_seed_x, const double* h_seed_delta, const double* h_headings,
    const double* h_bath_uM, const int* h_signs, const int* h_policies,
    const int* h_table_ids, const int* h_has_levels, int total_marks,
    const double* h_marks, const int* h_mark_offsets, const double* h_kicks,
    const double* h_noise, const double* h_imposed, const double* h_levels,
    int use_gpu_philox, const uint64_t* h_philox_keys, const double* h_philox_params,
    int max_marks_per_shaft, double proposal_bound_rate_s,
    int n_tables, const double* h_n_grid, const double* h_n_nodes,
    const double* h_n_weights, const double* h_n_data, const double* h_n_values,
    const uint8_t* h_n_same, double n_upper,
    double* h_events_out, double* h_proposed_out, double* h_applied_out,
    double* h_frames_view, double* h_frames_low, double* h_frames_delta,
    double* h_frames_x, double* h_frames_cycles, double* h_frames_extents,
    double* h_viz_frames, double* h_switch_events_out, int* h_switch_counts_out,
    double* h_final_rotor_phases, double* h_final_view, double* h_final_delta,
    double* h_final_x, double* h_final_cycles, double* h_final_extents,
    double* h_final_heat, double* h_final_low, int* h_err_codes, double* h_timings_ms,
    uint64_t d_coupled_lut_addr, const double* h_initial_tangents,
    double* h_final_pivot_aux, int max_jump_log, double* h_jump_log_out,
    int* h_jump_log_counts, int* h_jump_log_overflow, double* h_final_jump_stats,
    double exit_bound_rate_s, uint64_t d_ring_weight_addr, uint64_t d_switch_rate_addr,
    uint64_t d_switch_log_addr, const int32_t* h_direction_tape,
    const int* h_direction_tape_offsets, int32_t* h_direction_tape_out,
    int max_direction_tape_out, int max_thinned_log, double* h_thinned_log_out,
    uint32_t* h_thinned_log_counts, int* h_thinned_log_overflow,
    double* h_final_switch_stats, int* h_final_ring_states,
    int decoupled_native_ring, int launch_double_first_exchange,
    double post_switch_window_s, int post_switch_substep_factor,
    const double* h_worlds_batch, int32_t* h_final_jump_copies,
    const CellsCfWave2bArgs* ext
) {
    return cells_cf_run_trajectories_batch_impl(
        device_id, B, h_world_params, n_issues, h_phys, step_ticks, exchange_ticks, chem_subdiv,
        kernel_mode, track_extents, fast_log, issues_per_node, use_cuda_graph, threads_per_block,
        record_frames, viz_stride, n_viz_channels, h_viz_col_ids, max_switch_events,
        accumulate_rotor_phases, h_seed_x, h_seed_delta, h_headings, h_bath_uM, h_signs,
        h_policies, h_table_ids, h_has_levels, total_marks, h_marks, h_mark_offsets, h_kicks,
        h_noise, h_imposed, h_levels, use_gpu_philox, h_philox_keys, h_philox_params,
        max_marks_per_shaft, proposal_bound_rate_s, n_tables, h_n_grid, h_n_nodes, h_n_weights,
        h_n_data, h_n_values, h_n_same, n_upper, h_events_out, h_proposed_out, h_applied_out,
        h_frames_view, h_frames_low, h_frames_delta, h_frames_x, h_frames_cycles, h_frames_extents,
        h_viz_frames, h_switch_events_out, h_switch_counts_out, h_final_rotor_phases, h_final_view,
        h_final_delta, h_final_x, h_final_cycles, h_final_extents, h_final_heat, h_final_low,
        h_err_codes, h_timings_ms, d_coupled_lut_addr, h_initial_tangents, h_final_pivot_aux,
        max_jump_log, h_jump_log_out, h_jump_log_counts, h_jump_log_overflow, h_final_jump_stats,
        exit_bound_rate_s, d_ring_weight_addr, d_switch_rate_addr, d_switch_log_addr,
        h_direction_tape, h_direction_tape_offsets, h_direction_tape_out, max_direction_tape_out,
        max_thinned_log, h_thinned_log_out, h_thinned_log_counts, h_thinned_log_overflow,
        h_final_switch_stats, h_final_ring_states, decoupled_native_ring,
        launch_double_first_exchange, post_switch_window_s, post_switch_substep_factor,
        h_worlds_batch, h_final_jump_copies, ext
    );
}

// ============================================================================
// Track B: Persistent GPU-Resident Stateful Step Session C ABI
// ============================================================================

static int cells_cf_session_open_impl(
    int device_id,
    int B,
    const double* h_world_params, // [10]
    int n_issues,
    double h_phys,
    int step_ticks,
    int exchange_ticks,
    int chem_subdiv,
    int kernel_mode,              // 0=thread, 1=warp
    int track_extents,            // 0=lean, 1=full extents
    int fast_log,                 // 0=exact_log, 1=cached_log
    int threads_per_block,
    int record_frames,            // 0=off, 1=full forensic frames
    int record_events,            // 0=off, 1=per-mark events
    int record_cmd_schedules,     // 0=off, 1=proposed+applied schedules
    int record_frames_low,        // 0=off, 1=exposure low words
    int record_frames_extents,    // 0=off, 1=per-frame reaction extents
    int viz_stride,               // 0=off, >0=decimated frame stride
    int n_viz_channels,
    const int* h_viz_col_ids,     // [n_viz_channels] or nullptr
    int max_switch_events,
    int accumulate_rotor_phases,
    // Initial conditions & per-trajectory inputs
    const double* h_seed_x,       // [MOL]
    const double* h_seed_delta,   // [NS]
    const double* h_headings,     // [B, 3]
    const double* h_bath_uM,      // [B]
    const int* h_signs,           // [B]
    const int* h_policies,        // [B]
    const int* h_table_ids,       // [B]
    const int* h_has_levels,      // [B]
    int total_marks,
    const double* h_marks,        // [total_marks * 7]
    const int* h_mark_offsets,    // [B + 1]
    const double* h_kicks,        // [B * n_issues]
    const double* h_noise,        // [B * (n_issues + 1)]
    const double* h_imposed,      // [B * (n_issues + 1) * N_SHAFTS] or nullptr
    const double* h_levels,       // [B * (2 * n_issues)] or nullptr
    // Optional on-GPU Philox-4x32-10 tape generation
    int use_gpu_philox,
    const uint64_t* h_philox_keys,    // [B] or nullptr
    const double* h_philox_params,    // [7] or nullptr
    int max_marks_per_shaft,
    double proposal_bound_rate_s,
    // Chebyshev lookup tables (nullable if n_tables == 0)
    int n_tables,
    const double* h_n_grid,
    const double* h_n_nodes,
    const double* h_n_weights,
    const double* h_n_data,
    const double* h_n_values,
    const uint8_t* h_n_same,
    double n_upper,
    // Hooks A, B, C optional arguments
    uint64_t d_coupled_lut_addr,
    const double* h_initial_tangents,
    int max_jump_log,
    // Hook D optional arguments
    double exit_bound_rate_s,
    uint64_t d_ring_weight_addr,
    uint64_t d_switch_rate_addr,
    uint64_t d_switch_log_addr,
    const int32_t* h_direction_tape,
    const int* h_direction_tape_offsets,
    int record_direction_tape,
    int max_thinned_log,
    // Stage 3 optional arguments
    int decoupled_native_ring,
    int launch_double_first_exchange,
    double post_switch_window_s,
    int post_switch_substep_factor,
    const double* h_worlds_batch,
    // Init frame-0 readouts & opaque handle output
    double* h_init_pos_out,       // [B, 3] or nullptr
    double* h_init_heading_out,   // [B, 3] or nullptr
    double* h_init_uptake_out,    // [B] or nullptr
    int* h_init_err_out,          // [B]
    void** handle_out,
    const CellsCfWave2bArgs* ext
) {
    if (!handle_out || !h_init_err_out ||
        B <= 0 || n_issues <= 0 || step_ticks <= 0 || exchange_ticks <= 0 || chem_subdiv <= 0 ||
        (step_ticks & 1) != 0 || ((step_ticks / 2) % exchange_ticks) != 0 ||
        !h_world_params || !h_seed_x || !h_seed_delta || !h_bath_uM || !h_signs || !h_policies ||
        !h_table_ids || !h_has_levels) {
        return -1;
    }
    *handle_out = nullptr;
    const int n_frames_chk = 2 * n_issues;
    const int n_total_exch = n_frames_chk * ((step_ticks / 2) / exchange_ticks);
    const int seed_x_batched = (ext && ext->seed_x_batched != 0) ? 1 : 0;
    const int seed_delta_batched = (ext && ext->seed_delta_batched != 0) ? 1 : 0;
    const int* h_initial_ring_states = ext ? ext->h_initial_ring_states : nullptr;
    const int* h_initial_motor_states = ext ? ext->h_initial_motor_states : nullptr;
    const int32_t* h_seed_jump_copies = ext ? ext->h_seed_jump_copies : nullptr;
    const double* h_initial_pivot_shape = ext ? ext->h_initial_pivot_shape : nullptr;
    const double* h_bath_tape = ext ? ext->h_bath_tape : nullptr;
    const int bath_tape_start = ext ? ext->bath_tape_start : 0;
    const int bath_tape_end = ext ? ext->bath_tape_end : 0;
    const int record_exch_bath = (ext && ext->record_exch_bath != 0) ? 1 : 0;
    const int record_native_direction_tape =
        (ext && ext->record_native_direction_tape != 0) ? 1 : 0;

    if (h_initial_ring_states) {
        if constexpr (HAS_SWITCH_RINGS == 0) {
            return HOST_ERR_DEVICE_TABLE_MISSING;
        } else {
            for (size_t i = 0; i < size_t(B) * N_SHAFTS; ++i) {
                if (h_initial_ring_states[i] != 0 && h_initial_ring_states[i] != 1) return -1;
            }
        }
    }
    if (h_initial_motor_states) {
        for (int b = 0; b < B; ++b) {
            bool is_ring_pol = false;
            if constexpr (HAS_SWITCH_RINGS != 0) {
                is_ring_pol =
                    (h_policies[b] == RING_POLICY_REVERSIBLE_MARK_SWITCH) ||
                    (h_policies[b] == RING_POLICY_IMPOSED_DIRECTION_TAPE);
            }
            for (int j = 0; j < N_SHAFTS; ++j) {
                const int dm = h_initial_motor_states[static_cast<size_t>(b) * N_SHAFTS + j];
                if (dm != 0 && dm != 1) return -1;
                if (!is_ring_pol && dm != 0) return -1;
            }
        }
    }
    if (h_seed_jump_copies) {
        if constexpr (HAS_DISCRETE_JUMPS == 0) {
            return HOST_ERR_DEVICE_TABLE_MISSING;
        } else {
            for (size_t i = 0; i < size_t(B) * N_JUMP_SPECIES; ++i) {
                if (h_seed_jump_copies[i] < 0) return -1;
            }
        }
    }
    if (h_initial_pivot_shape) {
        if constexpr (HAS_STOKES_PIVOT == 0) {
            return HOST_ERR_DEVICE_TABLE_MISSING;
        } else {
            for (size_t i = 0; i < size_t(B) * 2u; ++i) {
                if (!isfinite(h_initial_pivot_shape[i])) return -1;
            }
        }
    }
    if (h_bath_tape) {
        if (h_levels != nullptr) return -1;
        if (bath_tape_start < 0 || bath_tape_start > bath_tape_end || bath_tape_end > n_total_exch) {
            return -1;
        }
    }
    if (record_native_direction_tape != 0) {
        if constexpr (HAS_SWITCH_RINGS == 0) {
            return HOST_ERR_DEVICE_TABLE_MISSING;
        }
    }
    if (post_switch_substep_factor < 1 || post_switch_substep_factor > 16 ||
        !isfinite(post_switch_window_s) || post_switch_window_s < 0.0 ||
        (post_switch_substep_factor > 1 && !(post_switch_window_s > 0.0)) ||
        (post_switch_window_s > 0.0 && post_switch_substep_factor == 1)) {
        return -1;
    }
    if (decoupled_native_ring != 0) {
        if constexpr (HAS_SWITCH_RINGS == 0) {
            return HOST_ERR_DEVICE_TABLE_MISSING;
        }
    }
    if constexpr (HAS_COUPLED_LUT != 0 && LUT_HAS_COEFFS != 0) {
        if (d_coupled_lut_addr == 0ull) return HOST_ERR_DEVICE_TABLE_MISSING;
    }
    if constexpr (HAS_DISCRETE_JUMPS != 0) {
        if (!h_philox_keys) return -1;
    }
    if constexpr (HAS_SWITCH_RINGS != 0) {
        if (d_ring_weight_addr == 0ull || d_switch_rate_addr == 0ull || d_switch_log_addr == 0ull) {
            return HOST_ERR_DEVICE_TABLE_MISSING;
        }
        if (!h_philox_keys) return -1;
    }
    if (max_jump_log < 0 || max_thinned_log < 0) return -1;
    if (!(isfinite(exit_bound_rate_s) && exit_bound_rate_s >= 0.0)) return -11;
    for (int b = 0; b < B; ++b) {
        if constexpr (
            HAS_SWITCH_RINGS != 0 &&
            ring_cfg::COUPLE_DIR_LOG != 0 &&
            (ring_cfg::REFRESH_MODE == RING_REFRESH_BOLTZMANN_RING_FLIP ||
             coop_ring_cfg::ENABLED != 0)
        ) {
            if (h_policies[b] != RING_POLICY_REVERSIBLE_MARK_SWITCH &&
                h_policies[b] != RING_POLICY_IMPOSED_DIRECTION_TAPE) {
                return -1;
            }
        }
        if (h_policies[b] == 2 && !h_imposed) return -2;
        if (h_policies[b] == 3 && (n_tables <= 0 || h_table_ids[b] < 0 || h_table_ids[b] >= n_tables)) {
            return -3;
        }
        if (h_policies[b] == RING_POLICY_REVERSIBLE_MARK_SWITCH ||
            h_policies[b] == RING_POLICY_IMPOSED_DIRECTION_TAPE) {
            if constexpr (HAS_SWITCH_RINGS == 0) {
                return HOST_ERR_DEVICE_TABLE_MISSING;
            }
        }
        if (h_policies[b] == RING_POLICY_REVERSIBLE_MARK_SWITCH && !(exit_bound_rate_s > 0.0)) {
            return -11;
        }
        if (h_policies[b] == RING_POLICY_IMPOSED_DIRECTION_TAPE) {
            if (!h_direction_tape) return HOST_ERR_DIRECTION_TAPE_LENGTH;
            if (decoupled_native_ring != 0 && !(exit_bound_rate_s > 0.0)) return -11;
        }
        if (h_has_levels[b] != 0 && !h_levels) return -7;
    }
    if (viz_stride < 0 || (viz_stride > 0 && (n_viz_channels <= 0 || !h_viz_col_ids))) {
        return -8;
    }
    if (max_switch_events < 0) return -9;
    if (!(proposal_bound_rate_s > 0.0 && isfinite(proposal_bound_rate_s))) return -11;
    if (use_gpu_philox && h_philox_params) {
        if (fabs(h_philox_params[0] - proposal_bound_rate_s) >
            1.0e-12 * fmax(1.0, proposal_bound_rate_s)) {
            return -11;
        }
    }
    const int fm = static_cast<int>(llround(h_world_params[0]));
    if (fm != FIELD_MODE_GAUSSIAN_PLUME && fm != FIELD_MODE_LOGISTIC_SLOPE &&
        fm != FIELD_MODE_CONSTANT) {
        return -10;
    }
    if (!(h_world_params[9] > 0.0 && isfinite(h_world_params[9]))) return -10;
    if (h_worlds_batch) {
        for (int b = 0; b < B; ++b) {
            const double* wb = h_worlds_batch + static_cast<size_t>(b) * 10u;
            const int fmb = static_cast<int>(llround(wb[0]));
            if (fmb != FIELD_MODE_GAUSSIAN_PLUME && fmb != FIELD_MODE_LOGISTIC_SLOPE &&
                fmb != FIELD_MODE_CONSTANT) {
                return -10;
            }
            if (!(wb[9] > 0.0 && isfinite(wb[9]))) return -10;
        }
    }

    if (device_id >= 0) CUDA_CHECK(cudaSetDevice(device_id));
    int eff_dev = device_id;
    if (eff_dev < 0) CUDA_CHECK(cudaGetDevice(&eff_dev));
    if (kernel_mode == 1) {
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, eff_dev));
        if (sizeof(WarpSwimSmem) > static_cast<size_t>(prop.sharedMemPerBlockOptin)) {
            return HOST_ERR_SMEM_EXCEEDED;
        }
    }

    const int n_frames = 2 * n_issues;
    const int n_viz_frames = (viz_stride > 0) ? ((n_frames / viz_stride) + 1) : 0;
    const int tpb = (threads_per_block > 0) ? threads_per_block : 64;

    auto* sess = new CellsCfSession();
    auto fail = [&](int code) -> int { delete sess; return code; };

    sess->device_id = eff_dev;
    sess->B = B;
    sess->n_issues = n_issues;
    sess->n_frames = n_frames;
    sess->total_marks = total_marks;
    sess->h_phys = h_phys;
    sess->step_ticks = step_ticks;
    sess->exchange_ticks = exchange_ticks;
    sess->chem_subdiv = chem_subdiv;
    sess->kernel_mode = kernel_mode;
    sess->track_extents = track_extents;
    sess->fast_log = fast_log;
    sess->threads_per_block = tpb;
    sess->record_frames = record_frames;
    sess->viz_stride = viz_stride;
    sess->n_viz_frames = n_viz_frames;
    sess->n_viz_channels = n_viz_channels;
    sess->max_switch_events = max_switch_events;
    sess->accumulate_rotor_phases = accumulate_rotor_phases;
    sess->max_jump_log = (HAS_DISCRETE_JUMPS != 0) ? max_jump_log : 0;
    sess->max_thinned_log = (HAS_SWITCH_RINGS != 0) ? max_thinned_log : 0;
    sess->use_gpu_philox = use_gpu_philox;
    sess->n_total_exch = n_total_exch;
    sess->record_exch_bath = record_exch_bath;
    sess->record_native_direction_tape = record_native_direction_tape;

    #define S_CHECK(call) do { cudaError_t _e = (call); if (_e != cudaSuccess) return fail(-1000 - int(_e)); } while (0)
    #define S_ALLOC(ptr, cnt) S_CHECK(sess->res.malloc_dev((ptr), (cnt)))
    #define S_H2D(dst, src, cnt) do { if ((cnt) > 0 && (src)) { S_CHECK(cudaMemcpyAsync((dst), (src), (cnt) * sizeof(*(dst)), cudaMemcpyHostToDevice, sess->res.stream)); } } while (0)
    #define S_D2H(dst, src, cnt) do { if ((cnt) > 0 && (dst) && (src)) { S_CHECK(cudaMemcpyAsync((dst), (src), (cnt) * sizeof(*(dst)), cudaMemcpyDeviceToHost, sess->res.stream)); } } while (0)

    S_CHECK(sess->res.create_stream());
    S_CHECK(sess->res.create_event(sess->ev0));
    S_CHECK(sess->res.create_event(sess->ev1));
    S_CHECK(sess->res.create_event(sess->ev2));
    S_CHECK(sess->res.create_event(sess->ev3));

    DeviceBatch &db = sess->db;
    db.B = B;
    db.world.field_mode = fm;
    db.world.offset   = h_world_params[1];
    db.world.scale    = h_world_params[2];
    db.world.velocity = h_world_params[3];
    db.world.diff     = h_world_params[4];
    db.world.sigma    = h_world_params[5];
    db.world.c0       = h_world_params[6];
    db.world.floor    = h_world_params[7];
    db.world.amp      = h_world_params[8];
    db.world.base     = h_world_params[9];
    db.proposal_bound_rate_s = proposal_bound_rate_s;
    db.n_kicks = n_issues;
    db.n_issues = n_issues;
    db.n_frames = n_frames;
    db.n_upper = n_upper;
    db.record_frames = record_frames;
    db.viz_stride = viz_stride;
    db.n_viz_frames = n_viz_frames;
    db.n_viz_channels = n_viz_channels;
    db.max_switch_events = max_switch_events;
    db.coupled_lut = reinterpret_cast<const double*>(static_cast<uintptr_t>(d_coupled_lut_addr));
    db.max_jump_log = sess->max_jump_log;
    db.exit_bound_rate_s = exit_bound_rate_s;
    db.ring_weight_table = reinterpret_cast<const double*>(static_cast<uintptr_t>(d_ring_weight_addr));
    db.switch_rate_table = reinterpret_cast<const double*>(static_cast<uintptr_t>(d_switch_rate_addr));
    db.switch_log_table = reinterpret_cast<const double*>(static_cast<uintptr_t>(d_switch_log_addr));
    db.max_thinned_log = sess->max_thinned_log;
    db.decoupled_native_ring = (HAS_SWITCH_RINGS != 0 && decoupled_native_ring != 0) ? 1 : 0;
    db.launch_double_first_exchange = (launch_double_first_exchange != 0) ? 1 : 0;
    db.post_switch_substep_factor = post_switch_substep_factor;
    db.post_switch_window_s = post_switch_window_s;
    db.bath_tape_start = bath_tape_start;
    db.bath_tape_end = bath_tape_end;
    db.bath_tape_len = (h_bath_tape && bath_tape_end > bath_tape_start) ? (bath_tape_end - bath_tape_start) : 0;
    db.n_total_exch = n_total_exch;

    // Persistent device state allocations (identical layout to monolithic run)
    S_ALLOC(db.x, size_t(MOL) * B);
    S_ALLOC(db.xc, size_t(MOL) * B);
    S_ALLOC(db.log_x, size_t(MOL) * B);
    S_ALLOC(db.inv_x, size_t(MOL) * B);
    if (kernel_mode == 0) {
        S_ALLOC(db.pred, size_t(MOL) * B);
        S_ALLOC(db.d_buf, size_t(NV) * B);
    } else {
        S_ALLOC(db.warp_cold, size_t(B));
    }
    S_ALLOC(db.delta, size_t(NS) * B);
    S_ALLOC(db.dc, size_t(NS) * B);
    S_ALLOC(db.ext, size_t(NR > 0 ? NR : 1) * B);
    S_ALLOC(db.ec, size_t(NR > 0 ? NR : 1) * B);
    if (track_extents) {
        S_ALLOC(db.reactions, size_t(CHANNELS) * B);
        S_ALLOC(db.rc, size_t(CHANNELS) * B);
    }
    S_ALLOC(db.v, size_t(view_COUNT) * B);
    S_ALLOC(db.err, size_t(view_COUNT) * B);
    S_ALLOC(db.cmd, size_t(N_SHAFTS) * B);
    S_ALLOC(db.prop0, size_t(N_SHAFTS) * B);
    S_ALLOC(db.aux, size_t(B));
    if (accumulate_rotor_phases) {
        S_ALLOC(db.rotor_phase, size_t(N_SHAFTS + 1) * B);
        S_ALLOC(db.rotor_phase_e, size_t(N_SHAFTS + 1) * B);
        S_ALLOC(db.final_rotor_phases, size_t(B) * (N_SHAFTS + 1));
    }
    if constexpr (HAS_STOKES_PIVOT != 0) {
        S_ALLOC(db.final_pivot_aux, size_t(B) * 4);
    }
    if constexpr (HAS_DISCRETE_JUMPS != 0) {
        S_ALLOC(db.jump_remaining, size_t(TOTAL_JUMP_CHANNELS > 0 ? TOTAL_JUMP_CHANNELS : 1) * B);
        S_ALLOC(db.jump_fired, size_t(TOTAL_JUMP_CHANNELS > 0 ? TOTAL_JUMP_CHANNELS : 1) * B);
        if (kernel_mode == 1) {
            S_ALLOC(db.jump_rate, size_t(TOTAL_JUMP_CHANNELS > 0 ? TOTAL_JUMP_CHANNELS : 1) * B);
        }
        S_ALLOC(db.jump_copies, size_t(N_JUMP_SPECIES > 0 ? N_JUMP_SPECIES : 1) * B);
        S_ALLOC(db.jump_rem_conc, size_t(N_JUMP_SPECIES > 0 ? N_JUMP_SPECIES : 1) * B);
        if constexpr (jump_cfg::CHEMISTRY_INTEGRATOR == 1) {
            if (kernel_mode == 0) {
                S_ALLOC(db.d_a_buf, size_t(NV) * B);
                S_ALLOC(db.d_b_buf, size_t(NV) * B);
            }
            if (track_extents) {
                S_ALLOC(db.rk3_net_a, size_t(CHANNELS) * B);
                S_ALLOC(db.rk3_net_b, size_t(CHANNELS) * B);
            }
        }
        if (sess->max_jump_log > 0) {
            S_ALLOC(db.jump_log_out, size_t(B) * sess->max_jump_log * 2);
            S_ALLOC(db.jump_log_counts, size_t(B));
            S_ALLOC(db.jump_log_overflow, size_t(B));
        }
        S_ALLOC(db.final_jump_stats, size_t(B) * 4);
        if constexpr (N_JUMP_SPECIES > 0) {
            S_ALLOC(db.final_jump_copies, size_t(B) * N_JUMP_SPECIES);
        }
    }
    if constexpr (HAS_SWITCH_RINGS != 0) {
        if constexpr (HAS_ACTIVE_REFRESH_QUEUE != 0) {
            S_ALLOC(db.refresh_queues, size_t(B));
        }
        if (sess->max_thinned_log > 0) {
            S_ALLOC(db.thinned_log_out, size_t(B) * sess->max_thinned_log * 3);
            S_ALLOC(db.thinned_log_counts, size_t(B));
            S_ALLOC(db.thinned_log_overflow, size_t(B));
        }
        S_ALLOC(db.final_switch_stats, size_t(B) * 5);
        S_ALLOC(db.final_ring_states, size_t(B) * N_SHAFTS);
        if (decoupled_native_ring != 0) {
            S_ALLOC(db.final_native_ring_states, size_t(B) * N_SHAFTS);
        }
    }

    // Persistent step readout device buffers + pinned host staging buffers
    S_ALLOC(sess->d_step_pos, size_t(B) * 3);
    S_ALLOC(sess->d_step_heading, size_t(B) * 3);
    S_ALLOC(sess->d_step_uptake, size_t(B));
    S_ALLOC(sess->d_step_err, size_t(B));
    S_CHECK(cudaMalloc(&sess->d_step_bath, size_t(B) * sizeof(double)));
    sess->d_step_bath_cap = size_t(B);
    S_CHECK(cudaHostAlloc(&sess->h_pin_bath, size_t(B) * sizeof(double), cudaHostAllocDefault));
    sess->h_pin_bath_cap = size_t(B);
    S_CHECK(cudaHostAlloc(&sess->h_pin_pos, size_t(B) * 3 * sizeof(double), cudaHostAllocDefault));
    S_CHECK(cudaHostAlloc(&sess->h_pin_heading, size_t(B) * 3 * sizeof(double), cudaHostAllocDefault));
    S_CHECK(cudaHostAlloc(&sess->h_pin_uptake, size_t(B) * sizeof(double), cudaHostAllocDefault));
    S_CHECK(cudaHostAlloc(&sess->h_pin_err, size_t(B) * sizeof(int), cudaHostAllocDefault));

    // Input allocations
    double *d_seed_x = nullptr, *d_seed_delta = nullptr, *d_headings = nullptr, *d_bath = nullptr;
    double *d_initial_tangents = nullptr, *d_worlds_batch = nullptr;
    double *d_initial_pivot_shape = nullptr, *d_bath_tape = nullptr;
    int *d_initial_ring_states = nullptr, *d_initial_motor_states = nullptr;
    int32_t *d_seed_jump_copies = nullptr;
    int *d_signs = nullptr, *d_policies = nullptr, *d_table_ids = nullptr, *d_has_levels = nullptr;
    double *d_marks = nullptr, *d_kicks = nullptr, *d_noise = nullptr, *d_imposed = nullptr, *d_levels = nullptr;
    int *d_mark_offsets = nullptr, *d_viz_col_ids = nullptr;

    S_ALLOC(d_seed_x, size_t(MOL) * (seed_x_batched ? size_t(B) : 1u));
    S_ALLOC(d_seed_delta, size_t(NS) * (seed_delta_batched ? size_t(B) : 1u));
    S_ALLOC(d_headings, size_t(B) * 3);
    if (h_initial_tangents) S_ALLOC(d_initial_tangents, size_t(B) * 3);
    if (h_initial_pivot_shape) S_ALLOC(d_initial_pivot_shape, size_t(B) * 2u);
    if (h_initial_ring_states) S_ALLOC(d_initial_ring_states, size_t(B) * N_SHAFTS);
    if (h_initial_motor_states) S_ALLOC(d_initial_motor_states, size_t(B) * N_SHAFTS);
    if constexpr (HAS_DISCRETE_JUMPS != 0 && N_JUMP_SPECIES > 0) {
        if (h_seed_jump_copies) S_ALLOC(d_seed_jump_copies, size_t(B) * N_JUMP_SPECIES);
    }
    if (h_bath_tape && db.bath_tape_len > 0) {
        S_ALLOC(d_bath_tape, size_t(B) * static_cast<size_t>(db.bath_tape_len));
    }
    if (h_worlds_batch) S_ALLOC(d_worlds_batch, size_t(B) * 10u);
    S_ALLOC(d_bath, size_t(B));
    S_ALLOC(d_signs, size_t(B));
    S_ALLOC(d_policies, size_t(B));
    S_ALLOC(d_table_ids, size_t(B));
    S_ALLOC(d_has_levels, size_t(B));
    S_ALLOC(d_mark_offsets, size_t(B + 1));
    S_ALLOC(d_kicks, size_t(B) * n_issues);
    S_ALLOC(d_noise, size_t(B) * (n_issues + 1));
    if (h_imposed) S_ALLOC(d_imposed, size_t(B) * (n_issues + 1) * N_SHAFTS);
    if (h_levels) S_ALLOC(d_levels, size_t(B) * n_frames);
    if (viz_stride > 0) {
        S_ALLOC(d_viz_col_ids, size_t(n_viz_channels));
        S_ALLOC(db.viz_frames, size_t(B) * n_viz_frames * n_viz_channels);
    }
    if (max_switch_events > 0) {
        S_ALLOC(db.switch_events_out, size_t(B) * max_switch_events * 4);
        S_ALLOC(db.switch_counts_out, size_t(B));
    }

    uint64_t* d_philox_keys = nullptr;
    uint64_t* d_cell_keys = nullptr;
    int* d_philox_counts = nullptr;
    int actual_total_marks = total_marks;
    if (use_gpu_philox) {
        if (!h_philox_keys || !h_philox_params || max_marks_per_shaft <= 0) return fail(-4);
        S_ALLOC(d_philox_keys, size_t(B));
        S_ALLOC(d_philox_counts, size_t(B));
    } else {
        if (!h_headings || !h_mark_offsets || !h_kicks || !h_noise || (total_marks > 0 && !h_marks)) {
            return fail(-1);
        }
        S_ALLOC(d_marks, size_t(total_marks > 0 ? total_marks : 1) * EVENT_COLUMNS);
        if constexpr (HAS_DISCRETE_JUMPS != 0 || HAS_SWITCH_RINGS != 0) {
            S_ALLOC(d_cell_keys, size_t(B));
        }
    }

    double *d_n_grid = nullptr, *d_n_nodes = nullptr, *d_n_weights = nullptr, *d_n_data = nullptr, *d_n_values = nullptr;
    uint8_t *d_n_same = nullptr;
    if (n_tables > 0) {
        const size_t ni = size_t(n_issues) + 1;
        S_ALLOC(d_n_grid, 16);
        S_ALLOC(d_n_nodes, 16);
        S_ALLOC(d_n_weights, 6);
        S_ALLOC(d_n_data, size_t(n_tables) * 16 * ni * N_SHAFTS);
        S_ALLOC(d_n_values, size_t(n_tables) * 16 * ni * N_SHAFTS);
        S_ALLOC(d_n_same, size_t(n_tables) * ni * N_SHAFTS);
    }

    // H2D & optional on-GPU Philox mark generation
    S_CHECK(cudaEventRecord(sess->ev0, sess->res.stream));
    S_H2D(d_seed_x, h_seed_x, size_t(MOL) * (seed_x_batched ? size_t(B) : 1u));
    S_H2D(d_seed_delta, h_seed_delta, size_t(NS) * (seed_delta_batched ? size_t(B) : 1u));
    if (h_initial_tangents) S_H2D(d_initial_tangents, h_initial_tangents, size_t(B) * 3);
    if (h_initial_pivot_shape) S_H2D(d_initial_pivot_shape, h_initial_pivot_shape, size_t(B) * 2u);
    if (h_initial_ring_states) S_H2D(d_initial_ring_states, h_initial_ring_states, size_t(B) * N_SHAFTS);
    if (h_initial_motor_states) S_H2D(d_initial_motor_states, h_initial_motor_states, size_t(B) * N_SHAFTS);
    if constexpr (HAS_DISCRETE_JUMPS != 0 && N_JUMP_SPECIES > 0) {
        if (h_seed_jump_copies) S_H2D(d_seed_jump_copies, h_seed_jump_copies, size_t(B) * N_JUMP_SPECIES);
    }
    if (h_bath_tape && db.bath_tape_len > 0) {
        S_H2D(d_bath_tape, h_bath_tape, size_t(B) * static_cast<size_t>(db.bath_tape_len));
    }
    db.bath_tape = d_bath_tape;
    if (h_worlds_batch) S_H2D(d_worlds_batch, h_worlds_batch, size_t(B) * 10u);
    db.worlds_arr = d_worlds_batch;
    S_H2D(d_bath, h_bath_uM, size_t(B));
    S_H2D(d_signs, h_signs, size_t(B));
    S_H2D(d_policies, h_policies, size_t(B));
    S_H2D(d_table_ids, h_table_ids, size_t(B));
    S_H2D(d_has_levels, h_has_levels, size_t(B));
    if (viz_stride > 0) S_H2D(d_viz_col_ids, h_viz_col_ids, size_t(n_viz_channels));

    std::vector<int> actual_offsets_vec;
    if (use_gpu_philox) {
        S_H2D(d_philox_keys, h_philox_keys, size_t(B));
        PhiloxTapeParams tp{
            h_philox_params[0], exit_bound_rate_s, h_philox_params[1], h_philox_params[2],
            h_philox_params[3], h_philox_params[4], h_philox_params[5],
            h_philox_params[6], max_marks_per_shaft
        };
        const double horizon = n_issues * tp.issue_dt_s;
        const int pblk = (B + 63) / 64;
        k_philox_count_and_streams<<<pblk, 64, 0, sess->res.stream>>>(
            B, n_issues, horizon, tp, d_philox_keys, d_headings, d_kicks, d_noise, d_philox_counts
        );
        S_CHECK(cudaGetLastError());
        std::vector<int> h_counts(B);
        actual_offsets_vec.assign(B + 1, 0);
        S_D2H(h_counts.data(), d_philox_counts, size_t(B));
        S_CHECK(cudaStreamSynchronize(sess->res.stream));
        int64_t running = 0;
        for (int b = 0; b < B; ++b) {
            if (h_counts[b] < 0) return fail(-5);
            running += static_cast<int64_t>(h_counts[b]);
            if (running > static_cast<int64_t>(INT_MAX)) return fail(-6);
            actual_offsets_vec[b + 1] = static_cast<int>(running);
        }
        actual_total_marks = actual_offsets_vec[B];
        S_ALLOC(d_marks, size_t(actual_total_marks > 0 ? actual_total_marks : 1) * EVENT_COLUMNS);
        S_H2D(d_mark_offsets, actual_offsets_vec.data(), size_t(B + 1));
        if (actual_total_marks > 0) {
            k_philox_fill_marks<<<pblk, 64, 0, sess->res.stream>>>(
                B, horizon, tp, d_philox_keys, d_mark_offsets, d_marks
            );
            S_CHECK(cudaGetLastError());
        }
    } else {
        S_H2D(d_headings, h_headings, size_t(B) * 3);
        if (total_marks > 0) S_H2D(d_marks, h_marks, size_t(total_marks) * EVENT_COLUMNS);
        S_H2D(d_mark_offsets, h_mark_offsets, size_t(B + 1));
        S_H2D(d_kicks, h_kicks, size_t(B) * n_issues);
        S_H2D(d_noise, h_noise, size_t(B) * (n_issues + 1));
        if constexpr (HAS_DISCRETE_JUMPS != 0 || HAS_SWITCH_RINGS != 0) {
            S_H2D(d_cell_keys, h_philox_keys, size_t(B));
        }
    }
    sess->total_marks = actual_total_marks;

    int32_t* d_direction_tape_in = nullptr;
    int32_t* d_direction_tape_out = nullptr;
    int32_t* d_native_direction_tape_out = nullptr;
    if constexpr (HAS_SWITCH_RINGS != 0) {
        const int* chk_offs = use_gpu_philox ? actual_offsets_vec.data() : h_mark_offsets;
        if (h_direction_tape) {
            if (!h_direction_tape_offsets) return fail(HOST_ERR_DIRECTION_TAPE_LENGTH);
            for (int b = 0; b < B; ++b) {
                const int exp_len = chk_offs[b + 1] - chk_offs[b];
                const int got_len = h_direction_tape_offsets[b + 1] - h_direction_tape_offsets[b];
                if (got_len != exp_len) return fail(HOST_ERR_DIRECTION_TAPE_LENGTH);
            }
            if (actual_total_marks > 0) {
                S_ALLOC(d_direction_tape_in, size_t(actual_total_marks));
                S_H2D(d_direction_tape_in, h_direction_tape, size_t(actual_total_marks));
            }
        }
        if (record_direction_tape && actual_total_marks > 0) {
            S_ALLOC(d_direction_tape_out, size_t(actual_total_marks));
            S_CHECK(cudaMemsetAsync(
                d_direction_tape_out, 0, size_t(actual_total_marks) * sizeof(int32_t), sess->res.stream
            ));
        }
        if (record_native_direction_tape && actual_total_marks > 0) {
            S_ALLOC(d_native_direction_tape_out, size_t(actual_total_marks));
            S_CHECK(cudaMemsetAsync(
                d_native_direction_tape_out, 0, size_t(actual_total_marks) * sizeof(int32_t), sess->res.stream
            ));
        }
    } else {
        (void)h_direction_tape;
        (void)h_direction_tape_offsets;
        (void)record_direction_tape;
        (void)record_native_direction_tape;
    }

    if (h_imposed) S_H2D(d_imposed, h_imposed, size_t(B) * (n_issues + 1) * N_SHAFTS);
    if (h_levels) S_H2D(d_levels, h_levels, size_t(B) * n_frames);
    if (n_tables > 0) {
        const size_t ni = size_t(n_issues) + 1;
        S_H2D(d_n_grid, h_n_grid, 16);
        S_H2D(d_n_nodes, h_n_nodes, 16);
        S_H2D(d_n_weights, h_n_weights, 6);
        S_H2D(d_n_data, h_n_data, size_t(n_tables) * 16 * ni * N_SHAFTS);
        S_H2D(d_n_values, h_n_values, size_t(n_tables) * 16 * ni * N_SHAFTS);
        S_H2D(d_n_same, h_n_same, size_t(n_tables) * ni * N_SHAFTS);
    }

    // Recording & final output buffers
    if (record_events && !use_gpu_philox) {
        S_ALLOC(db.events_out, size_t(actual_total_marks > 0 ? actual_total_marks : 1) * event_COUNT);
    }
    if (record_cmd_schedules) {
        S_ALLOC(db.proposed_out, size_t(B) * (n_issues + 1) * N_SHAFTS);
        S_ALLOC(db.applied_out, size_t(B) * (n_issues + 1) * N_SHAFTS);
    }
    if (record_frames_low) {
        S_ALLOC(db.frames_low, size_t(B) * (n_frames + 1));
    }
    if (record_frames) {
        S_ALLOC(db.frames_view, size_t(B) * (n_frames + 1) * view_COUNT);
        S_ALLOC(db.frames_delta, size_t(B) * (n_frames + 1) * NS);
        S_ALLOC(db.frames_x, size_t(B) * (n_frames + 1) * MOL);
        S_ALLOC(db.frames_cycles, size_t(B) * (n_frames + 1) * (NR > 0 ? NR : 1));
        if (track_extents && record_frames_extents) {
            S_ALLOC(db.frames_extents, size_t(B) * (n_frames + 1) * CHANNELS);
        }
    }
    if (record_exch_bath) {
        S_ALLOC(db.exch_bath_out, size_t(B) * (static_cast<size_t>(n_total_exch) + 1u));
    }
    S_ALLOC(db.final_view, size_t(B) * view_COUNT);
    S_ALLOC(db.final_delta, size_t(B) * NS);
    S_ALLOC(db.final_x, size_t(B) * MOL);
    S_ALLOC(db.final_cycles, size_t(B) * (NR > 0 ? NR : 1));
    if (track_extents) S_ALLOC(db.final_extents, size_t(B) * CHANNELS);
    S_ALLOC(db.final_heat, size_t(B) * 3);
    S_ALLOC(db.final_low, size_t(B));

    db.marks = d_marks;
    db.mark_offsets = d_mark_offsets;
    db.kicks = d_kicks;
    db.noise = d_noise;
    db.imposed = d_imposed;
    db.levels = d_levels;
    db.n_grid = d_n_grid;
    db.n_nodes = d_n_nodes;
    db.n_weights = d_n_weights;
    db.n_data = d_n_data;
    db.n_values = d_n_values;
    db.n_same = d_n_same;
    db.viz_col_ids = d_viz_col_ids;
    db.cell_keys = use_gpu_philox ? d_philox_keys : d_cell_keys;
    db.direction_tape_in = d_direction_tape_in;
    db.direction_tape_out = d_direction_tape_out;
    db.native_direction_tape_out = d_native_direction_tape_out;
    S_CHECK(cudaEventRecord(sess->ev1, sess->res.stream));

    S_CHECK(prepare_kernel_attrs(kernel_mode, track_extents, fast_log, accumulate_rotor_phases));

    const int init_blk = (B + 64 - 1) / 64;
    const int warp_jump_layout = (kernel_mode == 1) ? 1 : 0;
    k_init_cells<<<init_blk, 64, 0, sess->res.stream>>>(
        db, d_seed_x, d_seed_delta, d_headings, d_initial_tangents, d_bath,
        d_signs, d_policies, d_table_ids, d_has_levels, track_extents, warp_jump_layout,
        seed_x_batched, seed_delta_batched, d_initial_ring_states,
        d_seed_jump_copies, d_initial_pivot_shape, d_initial_motor_states
    );
    S_CHECK(cudaGetLastError());
    S_CHECK(cudaEventRecord(sess->ev2, sess->res.stream));

    std::vector<CellAux> h_aux(B);
    S_D2H(h_aux.data(), db.aux, size_t(B));
    S_CHECK(cudaEventRecord(sess->ev3, sess->res.stream));
    S_CHECK(cudaStreamSynchronize(sess->res.stream));

    for (int b = 0; b < B; ++b) {
        h_init_err_out[b] = h_aux[b].err_code;
        if (sess->first_err_code == 0 && h_aux[b].err_code != 0) {
            sess->first_err_code = h_aux[b].err_code;
        }
        if (h_init_pos_out) {
            h_init_pos_out[static_cast<size_t>(b) * 3 + 0] = h_aux[b].m.x.a[0];
            h_init_pos_out[static_cast<size_t>(b) * 3 + 1] = h_aux[b].m.x.a[1];
            h_init_pos_out[static_cast<size_t>(b) * 3 + 2] = h_aux[b].m.x.a[2];
        }
        if (h_init_heading_out) {
            h_init_heading_out[static_cast<size_t>(b) * 3 + 0] = h_aux[b].m.h.a[0];
            h_init_heading_out[static_cast<size_t>(b) * 3 + 1] = h_aux[b].m.h.a[1];
            h_init_heading_out[static_cast<size_t>(b) * 3 + 2] = h_aux[b].m.h.a[2];
        }
        if (h_init_uptake_out) {
            h_init_uptake_out[b] = 0.0;
        }
    }

    float t01 = 0.0f, t12 = 0.0f, t23 = 0.0f;
    cudaEventElapsedTime(&t01, sess->ev0, sess->ev1);
    cudaEventElapsedTime(&t12, sess->ev1, sess->ev2);
    cudaEventElapsedTime(&t23, sess->ev2, sess->ev3);
    sess->sum_h2d_ms += double(t01);
    sess->sum_kernel_ms += double(t12);
    sess->sum_d2h_ms += double(t23);

    *handle_out = static_cast<void*>(sess);
    #undef S_CHECK
    #undef S_ALLOC
    #undef S_H2D
    #undef S_D2H
    return 0;
}

extern "C" int cells_cf_session_open(
    int device_id, int B, const double* h_world_params, int n_issues,
    double h_phys, int step_ticks, int exchange_ticks, int chem_subdiv,
    int kernel_mode, int track_extents, int fast_log, int threads_per_block,
    int record_frames, int record_events, int record_cmd_schedules,
    int record_frames_low, int record_frames_extents, int viz_stride,
    int n_viz_channels, const int* h_viz_col_ids, int max_switch_events,
    int accumulate_rotor_phases,
    const double* h_seed_x, const double* h_seed_delta, const double* h_headings,
    const double* h_bath_uM, const int* h_signs, const int* h_policies,
    const int* h_table_ids, const int* h_has_levels, int total_marks,
    const double* h_marks, const int* h_mark_offsets, const double* h_kicks,
    const double* h_noise, const double* h_imposed, const double* h_levels,
    int use_gpu_philox, const uint64_t* h_philox_keys, const double* h_philox_params,
    int max_marks_per_shaft, double proposal_bound_rate_s,
    int n_tables, const double* h_n_grid, const double* h_n_nodes,
    const double* h_n_weights, const double* h_n_data, const double* h_n_values,
    const uint8_t* h_n_same, double n_upper,
    uint64_t d_coupled_lut_addr, const double* h_initial_tangents, int max_jump_log,
    double exit_bound_rate_s, uint64_t d_ring_weight_addr, uint64_t d_switch_rate_addr,
    uint64_t d_switch_log_addr, const int32_t* h_direction_tape,
    const int* h_direction_tape_offsets, int record_direction_tape, int max_thinned_log,
    int decoupled_native_ring, int launch_double_first_exchange,
    double post_switch_window_s, int post_switch_substep_factor,
    const double* h_worlds_batch,
    double* h_init_pos_out, double* h_init_heading_out, double* h_init_uptake_out,
    int* h_init_err_out, void** handle_out
) {
    return cells_cf_session_open_impl(
        device_id, B, h_world_params, n_issues, h_phys, step_ticks, exchange_ticks, chem_subdiv,
        kernel_mode, track_extents, fast_log, threads_per_block, record_frames, record_events,
        record_cmd_schedules, record_frames_low, record_frames_extents, viz_stride, n_viz_channels,
        h_viz_col_ids, max_switch_events, accumulate_rotor_phases, h_seed_x, h_seed_delta,
        h_headings, h_bath_uM, h_signs, h_policies, h_table_ids, h_has_levels, total_marks,
        h_marks, h_mark_offsets, h_kicks, h_noise, h_imposed, h_levels, use_gpu_philox,
        h_philox_keys, h_philox_params, max_marks_per_shaft, proposal_bound_rate_s, n_tables,
        h_n_grid, h_n_nodes, h_n_weights, h_n_data, h_n_values, h_n_same, n_upper,
        d_coupled_lut_addr, h_initial_tangents, max_jump_log, exit_bound_rate_s,
        d_ring_weight_addr, d_switch_rate_addr, d_switch_log_addr, h_direction_tape,
        h_direction_tape_offsets, record_direction_tape, max_thinned_log, decoupled_native_ring,
        launch_double_first_exchange, post_switch_window_s, post_switch_substep_factor,
        h_worlds_batch, h_init_pos_out, h_init_heading_out, h_init_uptake_out,
        h_init_err_out, handle_out, nullptr
    );
}

extern "C" int cells_cf_session_open_ext(
    int device_id, int B, const double* h_world_params, int n_issues,
    double h_phys, int step_ticks, int exchange_ticks, int chem_subdiv,
    int kernel_mode, int track_extents, int fast_log, int threads_per_block,
    int record_frames, int record_events, int record_cmd_schedules,
    int record_frames_low, int record_frames_extents, int viz_stride,
    int n_viz_channels, const int* h_viz_col_ids, int max_switch_events,
    int accumulate_rotor_phases,
    const double* h_seed_x, const double* h_seed_delta, const double* h_headings,
    const double* h_bath_uM, const int* h_signs, const int* h_policies,
    const int* h_table_ids, const int* h_has_levels, int total_marks,
    const double* h_marks, const int* h_mark_offsets, const double* h_kicks,
    const double* h_noise, const double* h_imposed, const double* h_levels,
    int use_gpu_philox, const uint64_t* h_philox_keys, const double* h_philox_params,
    int max_marks_per_shaft, double proposal_bound_rate_s,
    int n_tables, const double* h_n_grid, const double* h_n_nodes,
    const double* h_n_weights, const double* h_n_data, const double* h_n_values,
    const uint8_t* h_n_same, double n_upper,
    uint64_t d_coupled_lut_addr, const double* h_initial_tangents, int max_jump_log,
    double exit_bound_rate_s, uint64_t d_ring_weight_addr, uint64_t d_switch_rate_addr,
    uint64_t d_switch_log_addr, const int32_t* h_direction_tape,
    const int* h_direction_tape_offsets, int record_direction_tape, int max_thinned_log,
    int decoupled_native_ring, int launch_double_first_exchange,
    double post_switch_window_s, int post_switch_substep_factor,
    const double* h_worlds_batch,
    double* h_init_pos_out, double* h_init_heading_out, double* h_init_uptake_out,
    int* h_init_err_out, void** handle_out,
    const CellsCfWave2bArgs* ext
) {
    return cells_cf_session_open_impl(
        device_id, B, h_world_params, n_issues, h_phys, step_ticks, exchange_ticks, chem_subdiv,
        kernel_mode, track_extents, fast_log, threads_per_block, record_frames, record_events,
        record_cmd_schedules, record_frames_low, record_frames_extents, viz_stride, n_viz_channels,
        h_viz_col_ids, max_switch_events, accumulate_rotor_phases, h_seed_x, h_seed_delta,
        h_headings, h_bath_uM, h_signs, h_policies, h_table_ids, h_has_levels, total_marks,
        h_marks, h_mark_offsets, h_kicks, h_noise, h_imposed, h_levels, use_gpu_philox,
        h_philox_keys, h_philox_params, max_marks_per_shaft, proposal_bound_rate_s, n_tables,
        h_n_grid, h_n_nodes, h_n_weights, h_n_data, h_n_values, h_n_same, n_upper,
        d_coupled_lut_addr, h_initial_tangents, max_jump_log, exit_bound_rate_s,
        d_ring_weight_addr, d_switch_rate_addr, d_switch_log_addr, h_direction_tape,
        h_direction_tape_offsets, record_direction_tape, max_thinned_log, decoupled_native_ring,
        launch_double_first_exchange, post_switch_window_s, post_switch_substep_factor,
        h_worlds_batch, h_init_pos_out, h_init_heading_out, h_init_uptake_out,
        h_init_err_out, handle_out, ext
    );
}

extern "C" int cells_cf_session_step(
    void* handle,
    const double* h_bath_uM,      // [B] or nullptr (world-driven)
    int n_frames,
    double* h_out_pos,            // [B, 3] or nullptr
    double* h_out_heading,        // [B, 3] or nullptr
    double* h_out_uptake,         // [B] or nullptr
    int* h_err_codes,             // [B] or nullptr
    double* out_kern_ms           // scalar or nullptr
) {
    if (!handle || n_frames <= 0) return -1;
    auto* sess = static_cast<CellsCfSession*>(handle);
    if (sess->finished || sess->cur_frame + n_frames > sess->n_frames) return -1;
    if (sess->first_err_code != 0) return sess->first_err_code;
    CUDA_CHECK(cudaSetDevice(sess->device_id));

    const int B = sess->B;
    const double* d_bath = nullptr;
    CUDA_CHECK(cudaEventRecord(sess->ev0, sess->res.stream));
    if (h_bath_uM) {
        std::memcpy(sess->h_pin_bath, h_bath_uM, size_t(B) * sizeof(double));
        CUDA_CHECK(cudaMemcpyAsync(
            sess->d_step_bath, sess->h_pin_bath, size_t(B) * sizeof(double),
            cudaMemcpyHostToDevice, sess->res.stream
        ));
        d_bath = sess->d_step_bath;
    }
    CUDA_CHECK(cudaEventRecord(sess->ev1, sess->res.stream));

    dispatch_advance_frames(
        sess->res.stream, sess->db, sess->kernel_mode,
        sess->track_extents, sess->fast_log, sess->accumulate_rotor_phases,
        sess->cur_frame, n_frames,
        sess->h_phys, sess->step_ticks, sess->exchange_ticks, sess->chem_subdiv,
        sess->threads_per_block,
        d_bath, 0, 0,
        h_out_pos ? sess->d_step_pos : nullptr,
        h_out_heading ? sess->d_step_heading : nullptr,
        h_out_uptake ? sess->d_step_uptake : nullptr,
        sess->d_step_err
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(sess->ev2, sess->res.stream));

    if (h_out_pos) {
        CUDA_CHECK(cudaMemcpyAsync(
            sess->h_pin_pos, sess->d_step_pos, size_t(B) * 3 * sizeof(double),
            cudaMemcpyDeviceToHost, sess->res.stream
        ));
    }
    if (h_out_heading) {
        CUDA_CHECK(cudaMemcpyAsync(
            sess->h_pin_heading, sess->d_step_heading, size_t(B) * 3 * sizeof(double),
            cudaMemcpyDeviceToHost, sess->res.stream
        ));
    }
    if (h_out_uptake) {
        CUDA_CHECK(cudaMemcpyAsync(
            sess->h_pin_uptake, sess->d_step_uptake, size_t(B) * sizeof(double),
            cudaMemcpyDeviceToHost, sess->res.stream
        ));
    }
    CUDA_CHECK(cudaMemcpyAsync(
        sess->h_pin_err, sess->d_step_err, size_t(B) * sizeof(int),
        cudaMemcpyDeviceToHost, sess->res.stream
    ));
    CUDA_CHECK(cudaEventRecord(sess->ev3, sess->res.stream));
    CUDA_CHECK(cudaStreamSynchronize(sess->res.stream));

    int first_err = 0;
    for (int b = 0; b < B; ++b) {
        if (sess->h_pin_err[b] != 0) {
            first_err = sess->h_pin_err[b];
            break;
        }
    }
    if (first_err != 0) sess->first_err_code = first_err;

    if (h_out_pos) std::memcpy(h_out_pos, sess->h_pin_pos, size_t(B) * 3 * sizeof(double));
    if (h_out_heading) std::memcpy(h_out_heading, sess->h_pin_heading, size_t(B) * 3 * sizeof(double));
    if (h_out_uptake) std::memcpy(h_out_uptake, sess->h_pin_uptake, size_t(B) * sizeof(double));
    if (h_err_codes) std::memcpy(h_err_codes, sess->h_pin_err, size_t(B) * sizeof(int));

    float t01 = 0.0f, t12 = 0.0f, t23 = 0.0f;
    cudaEventElapsedTime(&t01, sess->ev0, sess->ev1);
    cudaEventElapsedTime(&t12, sess->ev1, sess->ev2);
    cudaEventElapsedTime(&t23, sess->ev2, sess->ev3);
    sess->sum_h2d_ms += double(t01);
    sess->sum_kernel_ms += double(t12);
    sess->sum_d2h_ms += double(t23);
    if (out_kern_ms) *out_kern_ms = double(t12);
    sess->cur_frame += n_frames;
    if (first_err != 0 && !h_err_codes) return first_err;
    return 0;
}

extern "C" int cells_cf_session_step_prescribed(
    void* handle,
    const double* h_bath_frames,  // [n_frames, B] frame-major C-contiguous
    int n_frames,
    int* h_err_codes,             // [B] or nullptr
    double* out_kern_ms           // scalar or nullptr
) {
    if (!handle || !h_bath_frames || n_frames <= 0) return -1;
    auto* sess = static_cast<CellsCfSession*>(handle);
    if (sess->finished || sess->cur_frame + n_frames > sess->n_frames) return -1;
    if (sess->first_err_code != 0) return sess->first_err_code;
    CUDA_CHECK(cudaSetDevice(sess->device_id));

    const int B = sess->B;
    const size_t need = size_t(n_frames) * size_t(B);
    if (need > sess->d_step_bath_cap) {
        double* new_bath = nullptr;
        CUDA_CHECK(cudaMalloc(&new_bath, need * sizeof(double)));
        if (sess->d_step_bath) {
            cudaFree(sess->d_step_bath);
        }
        sess->d_step_bath = new_bath;
        sess->d_step_bath_cap = need;
    }

    CUDA_CHECK(cudaEventRecord(sess->ev0, sess->res.stream));
    if (need <= sess->h_pin_bath_cap) {
        std::memcpy(sess->h_pin_bath, h_bath_frames, need * sizeof(double));
        CUDA_CHECK(cudaMemcpyAsync(
            sess->d_step_bath, sess->h_pin_bath, need * sizeof(double),
            cudaMemcpyHostToDevice, sess->res.stream
        ));
    } else {
        CUDA_CHECK(cudaMemcpyAsync(
            sess->d_step_bath, h_bath_frames, need * sizeof(double),
            cudaMemcpyHostToDevice, sess->res.stream
        ));
    }
    CUDA_CHECK(cudaEventRecord(sess->ev1, sess->res.stream));

    dispatch_advance_frames(
        sess->res.stream, sess->db, sess->kernel_mode,
        sess->track_extents, sess->fast_log, sess->accumulate_rotor_phases,
        sess->cur_frame, n_frames,
        sess->h_phys, sess->step_ticks, sess->exchange_ticks, sess->chem_subdiv,
        sess->threads_per_block,
        sess->d_step_bath, 1, 0,
        nullptr, nullptr, nullptr,
        sess->d_step_err
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(sess->ev2, sess->res.stream));

    CUDA_CHECK(cudaMemcpyAsync(
        sess->h_pin_err, sess->d_step_err, size_t(B) * sizeof(int),
        cudaMemcpyDeviceToHost, sess->res.stream
    ));
    CUDA_CHECK(cudaEventRecord(sess->ev3, sess->res.stream));
    CUDA_CHECK(cudaStreamSynchronize(sess->res.stream));

    int first_err = 0;
    for (int b = 0; b < B; ++b) {
        if (sess->h_pin_err[b] != 0) {
            first_err = sess->h_pin_err[b];
            break;
        }
    }
    if (first_err != 0) sess->first_err_code = first_err;
    if (h_err_codes) std::memcpy(h_err_codes, sess->h_pin_err, size_t(B) * sizeof(int));

    float t01 = 0.0f, t12 = 0.0f, t23 = 0.0f;
    cudaEventElapsedTime(&t01, sess->ev0, sess->ev1);
    cudaEventElapsedTime(&t12, sess->ev1, sess->ev2);
    cudaEventElapsedTime(&t23, sess->ev2, sess->ev3);
    sess->sum_h2d_ms += double(t01);
    sess->sum_kernel_ms += double(t12);
    sess->sum_d2h_ms += double(t23);
    if (out_kern_ms) *out_kern_ms = double(t12);
    sess->cur_frame += n_frames;
    if (first_err != 0 && !h_err_codes) return first_err;
    return 0;
}

extern "C" int cells_cf_session_step_device_ptrs(
    void* handle,
    uint64_t d_bath_uM_addr,      // [B] device double* or 0 (world-driven)
    int n_frames,
    uint64_t d_out_pos_addr,      // [B, 3] device double* or 0
    uint64_t d_out_uptake_addr,   // [B] device double* or 0
    double* out_kern_ms           // scalar or nullptr
) {
    if (!handle || n_frames <= 0) return -1;
    auto* sess = static_cast<CellsCfSession*>(handle);
    if (sess->finished || sess->cur_frame + n_frames > sess->n_frames) return -1;
    if (sess->first_err_code != 0) return sess->first_err_code;
    CUDA_CHECK(cudaSetDevice(sess->device_id));

    const int B = sess->B;
    const double* d_bath = reinterpret_cast<const double*>(static_cast<uintptr_t>(d_bath_uM_addr));
    double* d_pos = reinterpret_cast<double*>(static_cast<uintptr_t>(d_out_pos_addr));
    double* d_upt = reinterpret_cast<double*>(static_cast<uintptr_t>(d_out_uptake_addr));

    CUDA_CHECK(cudaEventRecord(sess->ev1, sess->res.stream));
    dispatch_advance_frames(
        sess->res.stream, sess->db, sess->kernel_mode,
        sess->track_extents, sess->fast_log, sess->accumulate_rotor_phases,
        sess->cur_frame, n_frames,
        sess->h_phys, sess->step_ticks, sess->exchange_ticks, sess->chem_subdiv,
        sess->threads_per_block,
        d_bath, 0, 0,
        d_pos, nullptr, d_upt, sess->d_step_err
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(sess->ev2, sess->res.stream));
    CUDA_CHECK(cudaMemcpyAsync(
        sess->h_pin_err, sess->d_step_err, size_t(B) * sizeof(int),
        cudaMemcpyDeviceToHost, sess->res.stream
    ));
    CUDA_CHECK(cudaEventRecord(sess->ev3, sess->res.stream));
    CUDA_CHECK(cudaStreamSynchronize(sess->res.stream));

    int first_err = 0;
    for (int b = 0; b < B; ++b) {
        if (sess->h_pin_err[b] != 0) {
            first_err = sess->h_pin_err[b];
            break;
        }
    }
    if (first_err != 0) sess->first_err_code = first_err;

    float t12 = 0.0f, t23 = 0.0f;
    cudaEventElapsedTime(&t12, sess->ev1, sess->ev2);
    cudaEventElapsedTime(&t23, sess->ev2, sess->ev3);
    sess->sum_kernel_ms += double(t12);
    sess->sum_d2h_ms += double(t23);
    if (out_kern_ms) *out_kern_ms = double(t12);
    sess->cur_frame += n_frames;
    if (first_err != 0) return first_err;
    return 0;
}

static int cells_cf_session_finish_impl(
    void* handle,
    double* h_events_out,
    double* h_proposed_out,
    double* h_applied_out,
    double* h_frames_view,
    double* h_frames_low,
    double* h_frames_delta,
    double* h_frames_x,
    double* h_frames_cycles,
    double* h_frames_extents,
    double* h_viz_frames,
    double* h_switch_events_out,
    int* h_switch_counts_out,
    double* h_final_rotor_phases,
    double* h_final_view,
    double* h_final_delta,
    double* h_final_x,
    double* h_final_cycles,
    double* h_final_extents,
    double* h_final_heat,
    double* h_final_low,
    int* h_err_codes,
    double* h_timings_ms,
    // Hooks B, C, D outputs
    double* h_final_pivot_aux,
    double* h_jump_log_out,
    int* h_jump_log_counts,
    int* h_jump_log_overflow,
    double* h_final_jump_stats,
    int32_t* h_direction_tape_out,
    int max_direction_tape_out,
    double* h_thinned_log_out,
    uint32_t* h_thinned_log_counts,
    int* h_thinned_log_overflow,
    double* h_final_switch_stats,
    int* h_final_ring_states,
    int32_t* h_final_jump_copies,
    int* h_completed_marks_out,
    const CellsCfWave2bFinishArgs* ext
) {
    if (!handle || !h_err_codes) return -1;
    auto* sess = static_cast<CellsCfSession*>(handle);
    if (sess->finished) return -1;
    CUDA_CHECK(cudaSetDevice(sess->device_id));

    const int B = sess->B;
    const int n_issues = sess->n_issues;
    const int n_frames = sess->n_frames;
    const int actual_total_marks = sess->total_marks;
    DeviceBatch &db = sess->db;

    int32_t* h_native_direction_tape_out = ext ? ext->h_native_direction_tape_out : nullptr;
    const int max_native_direction_tape_out = ext ? ext->max_native_direction_tape_out : 0;
    int* h_final_native_ring_states = ext ? ext->h_final_native_ring_states : nullptr;
    double* h_exch_bath_out = ext ? ext->h_exch_bath_out : nullptr;
    const int max_exch_bath_len = ext ? ext->max_exch_bath_len : 0;

    if (h_direction_tape_out && sess->cur_frame < sess->n_frames) {
        return HOST_ERR_DIRECTION_TAPE_LENGTH;
    }
    if (h_direction_tape_out && actual_total_marks > max_direction_tape_out) {
        return HOST_ERR_DIRECTION_TAPE_LENGTH;
    }
    if (h_native_direction_tape_out && sess->cur_frame < sess->n_frames) {
        return HOST_ERR_DIRECTION_TAPE_LENGTH;
    }
    if (h_native_direction_tape_out && actual_total_marks > max_native_direction_tape_out) {
        return HOST_ERR_DIRECTION_TAPE_LENGTH;
    }
    if (h_exch_bath_out && max_exch_bath_len < sess->n_total_exch + 1) {
        return -1;
    }

    const int cur_issue = ((sess->cur_frame & 1) == 0) ? (sess->cur_frame / 2) : -1;
    const int from_warp_cold = (sess->kernel_mode == 1 && sess->cur_frame > 0) ? 1 : 0;

    CUDA_CHECK(cudaEventRecord(sess->ev1, sess->res.stream));
    dispatch_finalize_session(
        sess->res.stream, db, sess->track_extents, sess->accumulate_rotor_phases,
        cur_issue, from_warp_cold
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(sess->ev2, sess->res.stream));

    #define F_D2H(dst, src, cnt) do { if ((cnt) > 0 && (dst) && (src)) { CUDA_CHECK(cudaMemcpyAsync((dst), (src), (cnt) * sizeof(*(dst)), cudaMemcpyDeviceToHost, sess->res.stream)); } } while (0)

    if (actual_total_marks > 0 && db.events_out && h_events_out) {
        F_D2H(h_events_out, db.events_out, size_t(actual_total_marks) * event_COUNT);
    }
    F_D2H(h_proposed_out, db.proposed_out, size_t(B) * (n_issues + 1) * N_SHAFTS);
    F_D2H(h_applied_out, db.applied_out, size_t(B) * (n_issues + 1) * N_SHAFTS);
    F_D2H(h_frames_low, db.frames_low, size_t(B) * (n_frames + 1));
    if (sess->record_frames) {
        F_D2H(h_frames_view, db.frames_view, size_t(B) * (n_frames + 1) * view_COUNT);
        F_D2H(h_frames_delta, db.frames_delta, size_t(B) * (n_frames + 1) * NS);
        F_D2H(h_frames_x, db.frames_x, size_t(B) * (n_frames + 1) * MOL);
        if (NR > 0) F_D2H(h_frames_cycles, db.frames_cycles, size_t(B) * (n_frames + 1) * NR);
        if (sess->track_extents) {
            F_D2H(h_frames_extents, db.frames_extents, size_t(B) * (n_frames + 1) * CHANNELS);
        }
    }
    if (sess->viz_stride > 0) {
        F_D2H(h_viz_frames, db.viz_frames, size_t(B) * sess->n_viz_frames * sess->n_viz_channels);
    }
    if (sess->max_switch_events > 0) {
        F_D2H(h_switch_events_out, db.switch_events_out, size_t(B) * sess->max_switch_events * 4);
        F_D2H(h_switch_counts_out, db.switch_counts_out, size_t(B));
    }
    if (sess->accumulate_rotor_phases && h_final_rotor_phases) {
        F_D2H(h_final_rotor_phases, db.final_rotor_phases, size_t(B) * (N_SHAFTS + 1));
    }
    F_D2H(h_final_view, db.final_view, size_t(B) * view_COUNT);
    F_D2H(h_final_delta, db.final_delta, size_t(B) * NS);
    F_D2H(h_final_x, db.final_x, size_t(B) * MOL);
    if (NR > 0) F_D2H(h_final_cycles, db.final_cycles, size_t(B) * NR);
    if (sess->track_extents) F_D2H(h_final_extents, db.final_extents, size_t(B) * CHANNELS);
    F_D2H(h_final_heat, db.final_heat, size_t(B) * 3);
    F_D2H(h_final_low, db.final_low, size_t(B));
    if constexpr (HAS_STOKES_PIVOT != 0) {
        F_D2H(h_final_pivot_aux, db.final_pivot_aux, size_t(B) * 4);
    } else {
        (void)h_final_pivot_aux;
    }
    if constexpr (HAS_DISCRETE_JUMPS != 0) {
        if (sess->max_jump_log > 0) {
            F_D2H(h_jump_log_out, db.jump_log_out, size_t(B) * sess->max_jump_log * 2);
            F_D2H(h_jump_log_counts, db.jump_log_counts, size_t(B));
            F_D2H(h_jump_log_overflow, db.jump_log_overflow, size_t(B));
        }
        F_D2H(h_final_jump_stats, db.final_jump_stats, size_t(B) * 4);
        if constexpr (N_JUMP_SPECIES > 0) {
            F_D2H(h_final_jump_copies, db.final_jump_copies, size_t(B) * N_JUMP_SPECIES);
        }
    } else {
        (void)h_jump_log_out; (void)h_jump_log_counts; (void)h_jump_log_overflow;
        (void)h_final_jump_stats; (void)h_final_jump_copies;
    }
    if constexpr (HAS_SWITCH_RINGS != 0) {
        if (actual_total_marks > 0 && h_direction_tape_out && db.direction_tape_out) {
            F_D2H(h_direction_tape_out, db.direction_tape_out, size_t(actual_total_marks));
        }
        if (actual_total_marks > 0 && h_native_direction_tape_out && db.native_direction_tape_out) {
            F_D2H(h_native_direction_tape_out, db.native_direction_tape_out, size_t(actual_total_marks));
        }
        if (sess->max_thinned_log > 0) {
            F_D2H(h_thinned_log_out, db.thinned_log_out, size_t(B) * sess->max_thinned_log * 3);
            F_D2H(h_thinned_log_counts, db.thinned_log_counts, size_t(B));
            F_D2H(h_thinned_log_overflow, db.thinned_log_overflow, size_t(B));
        }
        F_D2H(h_final_switch_stats, db.final_switch_stats, size_t(B) * 5);
        F_D2H(h_final_ring_states, db.final_ring_states, size_t(B) * N_SHAFTS);
        if (h_final_native_ring_states && db.final_native_ring_states) {
            F_D2H(h_final_native_ring_states, db.final_native_ring_states, size_t(B) * N_SHAFTS);
        }
    } else {
        (void)h_direction_tape_out; (void)max_direction_tape_out;
        (void)h_native_direction_tape_out; (void)max_native_direction_tape_out;
        (void)h_thinned_log_out; (void)h_thinned_log_counts; (void)h_thinned_log_overflow;
        (void)h_final_switch_stats; (void)h_final_ring_states;
        (void)h_final_native_ring_states;
    }
    if (h_exch_bath_out && db.exch_bath_out) {
        F_D2H(h_exch_bath_out, db.exch_bath_out, size_t(B) * (static_cast<size_t>(sess->n_total_exch) + 1u));
    }

    std::vector<CellAux> h_aux(B);
    F_D2H(h_aux.data(), db.aux, size_t(B));
    CUDA_CHECK(cudaEventRecord(sess->ev3, sess->res.stream));
    CUDA_CHECK(cudaStreamSynchronize(sess->res.stream));
    CUDA_CHECK(cudaGetLastError());

    for (int b = 0; b < B; ++b) {
        h_err_codes[b] = h_aux[b].err_code;
        if (h_completed_marks_out) h_completed_marks_out[b] = h_aux[b].mark;
    }

    float t12 = 0.0f, t23 = 0.0f;
    cudaEventElapsedTime(&t12, sess->ev1, sess->ev2);
    cudaEventElapsedTime(&t23, sess->ev2, sess->ev3);
    sess->sum_kernel_ms += double(t12);
    sess->sum_d2h_ms += double(t23);
    if (h_timings_ms) {
        h_timings_ms[0] = sess->sum_h2d_ms;
        h_timings_ms[1] = 0.0;
        h_timings_ms[2] = sess->sum_kernel_ms;
        h_timings_ms[3] = sess->sum_d2h_ms;
    }
    sess->finished = 1;
    #undef F_D2H
    return 0;
}

extern "C" int cells_cf_session_finish(
    void* handle, double* h_events_out, double* h_proposed_out, double* h_applied_out,
    double* h_frames_view, double* h_frames_low, double* h_frames_delta, double* h_frames_x,
    double* h_frames_cycles, double* h_frames_extents, double* h_viz_frames,
    double* h_switch_events_out, int* h_switch_counts_out, double* h_final_rotor_phases,
    double* h_final_view, double* h_final_delta, double* h_final_x, double* h_final_cycles,
    double* h_final_extents, double* h_final_heat, double* h_final_low, int* h_err_codes,
    double* h_timings_ms, double* h_final_pivot_aux, double* h_jump_log_out,
    int* h_jump_log_counts, int* h_jump_log_overflow, double* h_final_jump_stats,
    int32_t* h_direction_tape_out, int max_direction_tape_out, double* h_thinned_log_out,
    uint32_t* h_thinned_log_counts, int* h_thinned_log_overflow, double* h_final_switch_stats,
    int* h_final_ring_states, int32_t* h_final_jump_copies, int* h_completed_marks_out
) {
    return cells_cf_session_finish_impl(
        handle, h_events_out, h_proposed_out, h_applied_out, h_frames_view, h_frames_low,
        h_frames_delta, h_frames_x, h_frames_cycles, h_frames_extents, h_viz_frames,
        h_switch_events_out, h_switch_counts_out, h_final_rotor_phases, h_final_view,
        h_final_delta, h_final_x, h_final_cycles, h_final_extents, h_final_heat, h_final_low,
        h_err_codes, h_timings_ms, h_final_pivot_aux, h_jump_log_out, h_jump_log_counts,
        h_jump_log_overflow, h_final_jump_stats, h_direction_tape_out, max_direction_tape_out,
        h_thinned_log_out, h_thinned_log_counts, h_thinned_log_overflow, h_final_switch_stats,
        h_final_ring_states, h_final_jump_copies, h_completed_marks_out, nullptr
    );
}

extern "C" int cells_cf_session_finish_ext(
    void* handle, double* h_events_out, double* h_proposed_out, double* h_applied_out,
    double* h_frames_view, double* h_frames_low, double* h_frames_delta, double* h_frames_x,
    double* h_frames_cycles, double* h_frames_extents, double* h_viz_frames,
    double* h_switch_events_out, int* h_switch_counts_out, double* h_final_rotor_phases,
    double* h_final_view, double* h_final_delta, double* h_final_x, double* h_final_cycles,
    double* h_final_extents, double* h_final_heat, double* h_final_low, int* h_err_codes,
    double* h_timings_ms, double* h_final_pivot_aux, double* h_jump_log_out,
    int* h_jump_log_counts, int* h_jump_log_overflow, double* h_final_jump_stats,
    int32_t* h_direction_tape_out, int max_direction_tape_out, double* h_thinned_log_out,
    uint32_t* h_thinned_log_counts, int* h_thinned_log_overflow, double* h_final_switch_stats,
    int* h_final_ring_states, int32_t* h_final_jump_copies, int* h_completed_marks_out,
    const CellsCfWave2bFinishArgs* ext
) {
    return cells_cf_session_finish_impl(
        handle, h_events_out, h_proposed_out, h_applied_out, h_frames_view, h_frames_low,
        h_frames_delta, h_frames_x, h_frames_cycles, h_frames_extents, h_viz_frames,
        h_switch_events_out, h_switch_counts_out, h_final_rotor_phases, h_final_view,
        h_final_delta, h_final_x, h_final_cycles, h_final_extents, h_final_heat, h_final_low,
        h_err_codes, h_timings_ms, h_final_pivot_aux, h_jump_log_out, h_jump_log_counts,
        h_jump_log_overflow, h_final_jump_stats, h_direction_tape_out, max_direction_tape_out,
        h_thinned_log_out, h_thinned_log_counts, h_thinned_log_overflow, h_final_switch_stats,
        h_final_ring_states, h_final_jump_copies, h_completed_marks_out, ext
    );
}

extern "C" int cells_cf_session_close(void* handle) {
    if (!handle) return 0;
    delete static_cast<CellsCfSession*>(handle);
    return 0;
}
