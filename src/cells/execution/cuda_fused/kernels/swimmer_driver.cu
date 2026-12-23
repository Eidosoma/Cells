// Fused CUDA C++17 execution driver for declarative chemical-mechanical swimmer graphs:
//   - Single-step batched RHS evaluation (thread-per-cell & warp-per-cell),
//   - On-GPU Philox-4x32-10 event tape generation (headings, kicks, noise, sorted motor marks),
//   - Full batched multi-step trajectory integration with all 4 neutral command policies
//     (closed_loop, fixed_baseline, imposed_schedule, 16-knot barycentric Chebyshev lookup),
//   - Dual dispatch: coalesced SoA thread-per-cell (B >= 512) and SMEM-resident 32-lane
//     warp-per-cell (B = 1..256, warps_per_block = 1),
//   - Exact-log audit mode vs zero-division cached-log secant heat,
//   - CUDA Graph (cudaGraph_t / cudaGraphExec_t) outer window pipeline,
//   - Multi-GPU device selection via cudaSetDevice(device_id) and separate CUDA-event timings.

#include "chem_graph_thread.cuh"
#include "chem_graph_warp.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace cells_cuda_fused;

namespace {

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", int(_e),          \
                    cudaGetErrorString(_e), __FILE__, __LINE__);               \
            return -1000 - int(_e);                                            \
        }                                                                      \
    } while (0)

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

    // Stream 3: count Poisson marks across all N_SHAFTS
    int cnt = 0;
    if (tp.bound_rate_s > 0.0) {
        const double inv_rate = 1.0 / tp.bound_rate_s;
        for (int s = 0; s < N_SHAFTS; ++s) {
            double t_cur = 0.0;
            for (int step = 0; step < tp.max_marks_per_shaft; ++step) {
                const Philox4 p = philox4x32_10(static_cast<uint32_t>(step), static_cast<uint32_t>(s), 0u, 3u, k0, k1);
                const Philox4 q = philox4x32_10(static_cast<uint32_t>(step), static_cast<uint32_t>(s), 1u, 3u, k0, k1);
                t_cur += -log(philox_u01(p.v[0], p.v[1])) * inv_rate;
                if (!(t_cur < horizon)) break;
                const double dur = fmax(1.0e-4, -log(philox_u01(q.v[0], q.v[1])) * tp.mean_cw_duration_s);
                cnt += 1;
                if (t_cur + dur < horizon) cnt += 1;
            }
        }
    }
    mark_counts_out[b] = cnt;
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
    if (cnt <= 0 || tp.bound_rate_s <= 0.0) return;

    const uint64_t key64 = keys[b];
    const uint32_t k0 = static_cast<uint32_t>(key64 & 0xFFFFFFFFull);
    const uint32_t k1 = static_cast<uint32_t>(key64 >> 32);
    const double inv_rate = 1.0 / tp.bound_rate_s;

    MarkRow* rows = reinterpret_cast<MarkRow*>(marks_out + static_cast<size_t>(beg) * EVENT_COLUMNS);
    int pos = 0;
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
            const double t_exit = t_cur + dur;
            if (t_exit < horizon) {
                rows[pos++] = MarkRow{{t_exit, double(s), double(-token), 0.0, 0.0, 0.0, 0.0}};
            }
            token++;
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
    int cw_cnt = 0;
    #pragma unroll
    for (int i = 0; i < N_SHAFTS; ++i) cw_cnt += static_cast<int>(dir[i]);

    Rates phys;
    if (!eval_flux(initial, g_mM, 0.5, cw_cnt, phys)) {
        status_out[b] = 1;
        return;
    }

    double p[BND];
    fill_ports(initial, g_mM, p);
    double* d = d_scratch + static_cast<size_t>(b) * NV;
    double* orates = out_rates + static_cast<size_t>(b) * (CHANNELS + NR);
    double stim = 0.0, heat = 0.0, work = 0.0;
    if (!eval_derivative_thread<1, true, false>(
            x, p, initial.drive(), initial.redox_fraction(), dir, noise, d, orates, stim, heat, work)) {
        status_out[b] = 2;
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
        for (int i = 0; i < N_SHAFTS; ++i) cw_cnt += static_cast<int>(dir[i]);
        sm_cw[warp_local] = cw_cnt;
        fill_ports(sm_local[warp_local], g_mM, sm_p[warp_local]);
    }
    __syncwarp();

    double j0 = 0.0, j1 = 0.0;
    int cw_c = -1;
    if (!eval_flux_warp(lane, sm_flux[warp_local], sm_local[warp_local], g_mM, 0.5, sm_cw[warp_local],
                        sm_phys[warp_local], j0, j1, cw_c)) {
        if (lane == 0) status_out[b] = 1;
        return;
    }

    WarpChemSmem &sm = sm_block[warp_local];
    double* orates = out_rates + static_cast<size_t>(b) * (CHANNELS + NR);
    const double drv = sm_local[warp_local].drive();
    const double qf = sm_local[warp_local].redox_fraction();
    if (!eval_derivative_warp<1, true, false>(
            lane, sm, x, sm_p[warp_local], drv, qf, dir, noise, orates)) {
        if (lane == 0) status_out[b] = 2;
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

struct CellAux {
    SwimmerBody m;
    double g;
    double fluctuation;
    double body_mid, body_mid_e;
    double signal_mid, signal_mid_e;
    double lowest_channel_heat;
    double shaft_j0, shaft_j1;
    int shaft_cw;
    int mark;
    int tick;
    int sign;
    int policy;       // 0=closed_loop, 1=fixed_baseline, 2=imposed, 3=chebyshev
    int table_idx;    // for chebyshev lookup
    int has_levels;   // 1 if prescribed bath levels array supplied
    int err_code;
};

struct DeviceBatch {
    int B;
    WorldFieldParams world;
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
    int record_frames;         // 0=compact endpoints+events+proposals+low, 1=full frames
};

__device__ __forceinline__ void plus_soa(SoA tot, SoA err, int idx, double val) {
    double t = tot[idx], e = err[idx];
    plus(t, e, val);
    tot[idx] = t;
    err[idx] = e;
}

template <typename XArr, typename DeltaArr, typename VArr>
__device__ __noinline__ void observe_into_v(
    XArr x,
    DeltaArr delta,
    const CellAux &aux,
    VArr v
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
    eval_teams_and_access(x, p_tmp, drv, qf, aux.fluctuation, ta);
    v[view_activity] = ta.mean;
    v[view_fuel_G_pJ] = l.gibbs();
    v[view_signal_charge_mM] = compiled_chemical_charge(x);
    #pragma unroll
    for (int j = 0; j < N_SHAFTS; ++j) {
        v[view_motor_base + j] = aux.m.active[j];
        if constexpr (RING_FIRST >= 0) {
            const int idx = RING_FIRST + 3 * j;
            const double sites = x[idx + 1] + x[idx + 2];
            v[view_occupancy_base + j] = x[idx + 2] / sites;
            v[view_sites_base + j] = sites / unit_to_uM;
        } else {
            v[view_occupancy_base + j] = 0.0;
            v[view_sites_base + j] = 0.0;
        }
    }
}

template <typename XArr, typename DeltaArr>
__device__ __noinline__ int process_event_device(
    XArr x,
    DeltaArr delta,
    CellAux &aux,
    const double* __restrict__ r,
    const double* __restrict__ command,
    double* __restrict__ e
) {
    const int j = static_cast<int>(r[1]);
    const int token = static_cast<int>(r[2]);
    if (j < 0 || j >= N_SHAFTS || token == 0) return 12;
    const double bound = base_entry / bias;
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
    const bool changed = aux.m.bundle_mark(r, enter && ready, angle_out);
    if (token > 0 && enter != changed) return 13;
    if (e) {
        e[event_angle] = angle_out;
        e[event_switch] = changed ? 1.0 : 0.0;
        e[event_start] = (aux.m.turns != turns_before) ? 1.0 : 0.0;
    }
    return 0;
}

__global__ void k_init_cells(
    DeviceBatch db,
    const double* __restrict__ seed_x,      // [MOL]
    const double* __restrict__ seed_delta,  // [NS]
    const double* __restrict__ headings,    // [B, 3]
    const double* __restrict__ bath_uM,     // [B]
    const int* __restrict__ signs,          // [B]
    const int* __restrict__ policies,       // [B]
    const int* __restrict__ table_ids,      // [B]
    const int* __restrict__ has_levels,     // [B]
    int track_extents
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= db.B) return;
    const int B = db.B;

    SoA x_s{db.x + b, B}, delta_s{db.delta + b, B}, v_s{db.v + b, B};
    double min_bio = INF_D;
    for (int i = 0; i < MOL; ++i) {
        const double xv = seed_x[i];
        x_s[i] = xv;
        db.xc[static_cast<ptrdiff_t>(i) * B + b] = 0.0;
        db.log_x[static_cast<ptrdiff_t>(i) * B + b] = log(xv);
        db.inv_x[static_cast<ptrdiff_t>(i) * B + b] = 1.0 / xv;
        min_bio = fmin(min_bio, xv);
    }
    for (int i = 0; i < NS; ++i) {
        delta_s[i] = seed_delta[i];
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
    aux.m.init(headings[b * 3 + 0], headings[b * 3 + 1], headings[b * 3 + 2]);
    aux.g = bath_uM[b] * 0.001;
    aux.fluctuation = 0.0;
    aux.body_mid = aux.body_mid_e = 0.0;
    aux.signal_mid = aux.signal_mid_e = 0.0;
    aux.lowest_channel_heat = 0.0;
    aux.shaft_j0 = 0.0;
    aux.shaft_j1 = 0.0;
    aux.shaft_cw = -1;
    aux.mark = 0;
    aux.tick = 0;
    aux.sign = signs[b];
    aux.policy = policies[b];
    aux.table_idx = table_ids[b];
    aux.has_levels = has_levels[b];
    aux.err_code = 0;

    observe_into_v(ConstSoA(x_s), ConstSoA(delta_s), aux, v_s);
    db.aux[b] = aux;

    double p0[N_SHAFTS];
    compute_proposals(ConstSoA(x_s), p0);
    for (int j = 0; j < N_SHAFTS; ++j) db.prop0[static_cast<ptrdiff_t>(j) * B + b] = p0[j];

    if (db.frames_low) db.frames_low[static_cast<size_t>(b) * (db.n_frames + 1) + 0] = 0.0;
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
__device__ __noinline__ void issue_command_device(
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
    } else { // CHEBYSHEV_LOOKUP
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
        tbl.eval(issue_idx, g_mM * 1000.0, cmd_out);
    }
    if (db.applied_out) {
        #pragma unroll
        for (int j = 0; j < N_SHAFTS; ++j) db.applied_out[p_off + j] = cmd_out[j];
    }
}

// ============================================================================
// Thread-per-cell full integration step (zero large local stack arrays; SoA)
// ============================================================================
template <bool TRACK_EXTENTS, bool FAST_LOG>
__device__ __noinline__ int integrate_step_thread(
    double dt,
    int subdiv,
    const DeviceBatch &db,
    int b,
    CellAux &aux
) {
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
    if (!eval_flux_fast(initial, aux.g, 0.5, aux.m.cw, start,
                        aux.shaft_j0, aux.shaft_j1, aux.shaft_cw,
                        FAST_LOG ? init_logs : nullptr,
                        FAST_LOG ? init_inv_free : nullptr))
        return 2;

    double half[NS];
    #pragma unroll
    for (int k = 0; k < NS; ++k) half[k] = delta[k] + 0.5 * dt * start.cell[k];

    double cw[N_SHAFTS];
    #pragma unroll
    for (int j = 0; j < N_SHAFTS; ++j) cw[j] = (aux.m.active[j] != 0) ? 1.0 : 0.0;

    {
        double p0[BND];
        fill_ports(initial, aux.g, p0);
        double stim = 0.0, heat = 0.0, work = 0.0;
        if (!eval_derivative_thread<0, false, false>(
                ConstSoA(x), p0, initial.drive(), initial.redox_fraction(), cw, aux.fluctuation,
                d_buf, nullptr, stim, heat, work))
            return 3;
        for (int k = 0; k < MOL; ++k) pred[k] = x[k] + 0.5 * dt * d_buf[k];
        #pragma unroll
        for (int k = 0; k < BND; ++k) {
            if (!c_port_external[k]) half[c_port_map[k]] += 0.0005 * dt * d_buf[MOL + k];
        }
    }

    Local middle{};
    middle.init(static_cast<const double*>(half), compiled_chemical_charge(ConstSoA(pred)));
    if (!eval_flux_fast(middle, aux.g, 0.5, aux.m.cw, mid,
                        aux.shaft_j0, aux.shaft_j1, aux.shaft_cw,
                        nullptr, nullptr,
                        FAST_LOG ? initial.free_c : nullptr,
                        FAST_LOG ? init_logs : nullptr,
                        FAST_LOG ? init_inv_free : nullptr))
        return 4;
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

    for (int j = 0; j < subdiv; ++j) {
        double stim_a = 0.0, heat_a = 0.0, work_a = 0.0;
        if (!eval_derivative_thread<0, false, false>(
                ConstSoA(x), p_mid, pmf_mid, q_mid, cw, aux.fluctuation,
                d_buf, nullptr, stim_a, heat_a, work_a))
            return 6;
        for (int i = 0; i < MOL; ++i) pred[i] = x[i] + 0.5 * h_chem * d_buf[i];

        double stim_b = 0.0, heat_b = 0.0, work_b = 0.0;
        if (!eval_derivative_thread<STAGE_B_NET, true, FAST_LOG>(
                ConstSoA(pred), p_mid, pmf_mid, q_mid, cw, aux.fluctuation, d_buf,
                TRACK_EXTENTS ? db.reactions : nullptr,
                stim_b, heat_b, work_b,
                TRACK_EXTENTS ? db.rc : nullptr, B, b, h_chem,
                ConstSoA(x), ConstSoA(log_x),
                FAST_LOG ? log_p_mid : nullptr))
            return 7;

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
                if (!(xi > 0.0 && isfinite(xi))) return 8;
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
            } else {
                if (di != 0.0) {
                    hsum -= di * (c_signal_mu[i] + mean_log(xi_old, h_chem * di));
                }
                plus(xi, xci, h_chem * di);
                x[i] = xi;
                xc[i] = xci;
                if (!(xi > 0.0 && isfinite(xi))) return 8;
                min_bio = fmin(min_bio, fmin(xi, pi));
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

    aux.m.advance_motion(dt, mid.speed);
    plus_soa(v, err, view_distance_um, dt * mid.speed);
    plus_soa(v, err, view_exposure_uM_s, dt * aux.g * 1000.0);
    plus_soa(v, err, view_leak_mM, dt * mid.leak);
    plus_soa(v, err, view_shaft_mM, dt * mid.shaft);
    plus(aux.body_mid, aux.body_mid_e, dt * mid.heat);

    channel_heat_physical(initial, mid, correction, dt, disc_body, disc_signal, disc_exchange,
                          FAST_LOG ? init_logs : nullptr,
                          FAST_LOG ? init_inv_free : nullptr);
    if (!isfinite(disc_body + disc_signal)) return 19;
    aux.lowest_channel_heat = fmin(aux.lowest_channel_heat, fmin(disc_body, disc_signal));
    if (aux.lowest_channel_heat < -1.0e-13) return 20;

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

template <bool TRACK_EXTENTS, bool FAST_LOG>
__global__ void k_advance_issues_thread(
    DeviceBatch db,
    int issue_start,
    int issue_count,
    double h_phys,
    int step_ticks,
    int exchange_ticks,
    int chem_subdiv
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= db.B) return;
    const int B = db.B;

    CellAux aux = db.aux[b];
    if (aux.err_code != 0) return;

    SoA x{db.x + b, B}, log_x{db.log_x + b, B}, inv_x{db.inv_x + b, B};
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

    double cmd[N_SHAFTS];
    for (int io = 0; io < issue_count && aux.err_code == 0; ++io) {
        const int issue = issue_start + io;
        issue_command_device(db, b, issue, ConstSoA(x), aux.g, cmd);

        // Periodic exact (log_x, inv_x) refresh at every issue boundary (zero drift)
        if constexpr (FAST_LOG) {
            for (int i = 0; i < MOL; ++i) {
                const double xi = x[i];
                log_x[i] = log(xi);
                inv_x[i] = 1.0 / xi;
            }
        }

        for (int j = 0; j < step_ticks && aux.err_code == 0; j += exchange_ticks) {
            const int tick_from = issue * step_ticks + j;
            const int tick_last = tick_from + exchange_ticks;
            const int half_idx = (j >= step_ticks / 2) ? 1 : 0;
            const int frame_idx = 2 * issue + half_idx;
            const double forced_uM = (aux.sign == 0 && aux.has_levels && levels_b)
                ? levels_b[frame_idx] : 0.0;
            if (forced_uM > 0.0) aux.g = forced_uM * 0.001;

            double t = tick_from * h_phys;
            for (int ti = tick_from + 1; ti <= tick_last && aux.err_code == 0; ++ti) {
                aux.fluctuation = noise_b[(ti - 1) / step_ticks];
                const double edge = ti * h_phys;
                while (t < edge && aux.err_code == 0) {
                    const double t_mark = (aux.mark < m_count)
                        ? marks_b[aux.mark * EVENT_COLUMNS] : INF_D;
                    const double t_exp = (aux.m.remaining > 0.0) ? (t + aux.m.remaining) : INF_D;
                    const double next = fmin(edge, fmin(t_mark, t_exp));
                    if (next < t || (next == t && next != t_exp)) {
                        aux.err_code = 18;
                        break;
                    }
                    if (next > t) {
                        const int rc = integrate_step_thread<TRACK_EXTENTS, FAST_LOG>(
                            next - t, chem_subdiv, db, b, aux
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
                        aux.m.kick(kicks_b[ti / step_ticks - 1]);
                    }
                    while (aux.mark < m_count && t == marks_b[aux.mark * EVENT_COLUMNS]) {
                        const int rc = process_event_device(
                            ConstSoA(x), ConstSoA(delta), aux,
                            marks_b + aux.mark * EVENT_COLUMNS,
                            cmd,
                            events_b ? (events_b + aux.mark * event_COUNT) : nullptr
                        );
                        if (rc != 0) {
                            aux.err_code = rc;
                            break;
                        }
                        ++aux.mark;
                    }
                    if (aux.err_code == 0 && t == edge && (ti % exchange_ticks == 0)) {
                        if (forced_uM > 0.0) {
                            aux.g = forced_uM * 0.001;
                        } else if (aux.sign != 0) {
                            aux.g = world_field_uM(
                                db.world, aux.m.x[0], aux.m.h[0], v[view_speed_um_s],
                                exch_dt, edge, aux.sign
                            ) * 0.001;
                        }
                    }
                }
            }
            if (aux.err_code != 0) break;
            aux.tick = tick_last;
            aux.fluctuation = noise_b[tick_last / step_ticks];
            v[view_time_s] = t;

            const bool is_frame = ((j + exchange_ticks) % (step_ticks / 2)) == 0;
            if (is_frame) {
                const int out_frame = 2 * issue + 1 + half_idx;
                if (db.frames_low) {
                    db.frames_low[static_cast<size_t>(b) * (db.n_frames + 1) + out_frame] = err[view_exposure_uM_s];
                }
                if (db.record_frames) {
                    observe_into_v(ConstSoA(x), ConstSoA(delta), aux, v);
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
    }

    if (aux.err_code == 0 && issue_start + issue_count == db.n_issues) {
        issue_command_device(db, b, db.n_issues, ConstSoA(x), aux.g, cmd);
        observe_into_v(ConstSoA(x), ConstSoA(delta), aux, v);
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
        if (db.final_heat) {
            db.final_heat[static_cast<size_t>(b) * 3 + 0] = aux.body_mid;
            db.final_heat[static_cast<size_t>(b) * 3 + 1] = aux.signal_mid;
            db.final_heat[static_cast<size_t>(b) * 3 + 2] = aux.lowest_channel_heat;
        }
        if (db.final_low) db.final_low[b] = err[view_exposure_uM_s];
    }

    db.aux[b] = aux;
}

// ============================================================================
// Warp-per-cell (32 lanes/cell) SMEM-resident integrator (warps_per_block = 1)
// ============================================================================
struct WarpSwimSmem {
    WarpChemSmem chem;
    WarpFluxScratch flux_s;
    double x[MOL];
    double xc[MOL];
    double pred[MOL];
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
    double p_buf[BND];
    double log_p[BND];
    double corr[BND];
    double cmd[N_SHAFTS];
    double cw[N_SHAFTS];
    Local initial;
    Local middle;
    Rates start_r;
    Rates mid_r;
    CellAux aux;
    double disc_signal;
    double disc_body;
    double disc_exchange;
    int rc;
};

template <bool TRACK_EXTENTS, bool FAST_LOG>
__device__ __noinline__ int integrate_step_warp(
    int lane,
    WarpSwimSmem &s,
    double dt,
    int subdiv,
    double* __restrict__ reactions_soa,
    double* __restrict__ rc_soa,
    int B,
    int b
) {
    if (lane == 0) s.rc = (dt > 0.0) ? 0 : 1;
    __syncwarp();
    if (s.rc) return s.rc;

    const double q_init = compiled_chemical_charge_warp(lane, s.x);
    if (lane == 0) {
        s.initial.init(s.delta, q_init);
        double mp = s.v[view_minimum_pool_mM];
        #pragma unroll
        for (int i = 0; i < NS; ++i) mp = fmin(mp, s.initial.total[i]);
        s.v[view_minimum_pool_mM] = mp;
        s.v[view_minimum_energy_ratio] = fmin(s.v[view_minimum_energy_ratio], s.initial.total[POOL_EHI] / s.initial.total[POOL_ELO]);
        s.v[view_minimum_acceptor_mM] = fmin(s.v[view_minimum_acceptor_mM], s.initial.total[POOL_O2]);
        #pragma unroll
        for (int j = 0; j < N_SHAFTS; ++j) s.cw[j] = (s.aux.m.active[j] != 0) ? 1.0 : 0.0;
        fill_ports(s.initial, s.aux.g, s.p_buf);
    }
    __syncwarp();

    if (!eval_flux_warp(lane, s.flux_s, s.initial, s.aux.g, 0.5, s.aux.m.cw, s.start_r,
                        s.aux.shaft_j0, s.aux.shaft_j1, s.aux.shaft_cw,
                        FAST_LOG ? s.init_logs : nullptr,
                        FAST_LOG ? s.init_inv_free : nullptr))
        return 2;

    const double drv0 = s.initial.drive();
    const double qf0 = s.initial.redox_fraction();
    if (!eval_derivative_warp<0, false, false>(
            lane, s.chem, s.x, s.p_buf, drv0, qf0, s.cw, s.aux.fluctuation, nullptr)) {
        return 3;
    }
    for (int i = lane; i < MOL; i += 32) s.pred[i] = s.x[i] + 0.5 * dt * s.chem.d[i];
    for (int i = lane; i < NS; i += 32) s.half[i] = s.delta[i] + 0.5 * dt * s.start_r.cell[i];
    __syncwarp();

    const double q_mid_chem = compiled_chemical_charge_warp(lane, s.pred);
    if (lane == 0) {
        #pragma unroll
        for (int k = 0; k < BND; ++k) {
            if (!c_port_external[k]) s.half[c_port_map[k]] += 0.0005 * dt * s.chem.d[MOL + k];
        }
        s.middle.init(s.half, q_mid_chem);
        double mp = s.v[view_minimum_pool_mM];
        #pragma unroll
        for (int i = 0; i < NS; ++i) mp = fmin(mp, s.middle.total[i]);
        s.v[view_minimum_pool_mM] = mp;
        s.v[view_minimum_energy_ratio] = fmin(s.v[view_minimum_energy_ratio], s.middle.total[POOL_EHI] / s.middle.total[POOL_ELO]);
        s.v[view_minimum_acceptor_mM] = fmin(s.v[view_minimum_acceptor_mM], s.middle.total[POOL_O2]);
        fill_ports(s.middle, s.aux.g, s.p_buf);
        #pragma unroll
        for (int k = 0; k < BND; ++k) s.corr[k] = 0.0;
        s.disc_signal = s.disc_body = s.disc_exchange = 0.0;
    }
    __syncwarp();
    if constexpr (FAST_LOG) {
        for (int i = lane; i < BND; i += 32) s.log_p[i] = log(s.p_buf[i]);
        __syncwarp();
    }

    if (!eval_flux_warp(lane, s.flux_s, s.middle, s.aux.g, 0.5, s.aux.m.cw, s.mid_r,
                        s.aux.shaft_j0, s.aux.shaft_j1, s.aux.shaft_cw,
                        nullptr, nullptr,
                        FAST_LOG ? s.initial.free_c : nullptr,
                        FAST_LOG ? s.init_logs : nullptr,
                        FAST_LOG ? s.init_inv_free : nullptr))
        return 4;

    const double h_chem = dt / subdiv;
    const double pmf_mid = s.middle.drive();
    const double q_mid = s.middle.redox_fraction();
    const double chem_scale = 0.001 * gibbs_scale;

    constexpr int STAGE_B_NET = TRACK_EXTENTS ? 2 : 0;
    for (int j = 0; j < subdiv; ++j) {
        if (!eval_derivative_warp<0, false, false>(
                lane, s.chem, s.x, s.p_buf, pmf_mid, q_mid, s.cw, s.aux.fluctuation, nullptr))
            return 6;
        for (int i = lane; i < MOL; i += 32) s.pred[i] = s.x[i] + 0.5 * h_chem * s.chem.d[i];
        __syncwarp();

        if (!eval_derivative_warp<STAGE_B_NET, true, FAST_LOG>(
                lane, s.chem, s.pred, s.p_buf, pmf_mid, q_mid, s.cw, s.aux.fluctuation,
                TRACK_EXTENTS ? reactions_soa : nullptr,
                TRACK_EXTENTS ? rc_soa : nullptr, B, b, h_chem,
                FAST_LOG ? s.x : nullptr,
                FAST_LOG ? s.log_x : nullptr,
                FAST_LOG ? s.log_p : nullptr))
            return 7;

        double local_hsum = 0.0;
        double local_heat_b_mol = 0.0;
        double local_min_bio = INF_D;
        int local_ok = 1;
        for (int i = lane; i < MOL; i += 32) {
            const double di = s.chem.d[i];
            const double xi_old = s.x[i];
            const double pi = s.pred[i];
            if constexpr (FAST_LOG) {
                const double lxi = s.log_x[i];
                const double inv_xi = s.inv_x[i];
                if (di != 0.0) {
                    const double u_mid = (pi - xi_old) * inv_xi;
                    const double ly_mid = (fabs(u_mid) < 1.0e-3) ? (lxi + fast_log1p_small(u_mid)) : log(pi);
                    local_heat_b_mol -= di * (c_signal_mu[i] + ly_mid);
                    const double ml = mean_log_from_cached_inv(lxi, inv_xi, h_chem * di);
                    local_hsum -= di * (c_signal_mu[i] + ml);
                }
                plus(s.x[i], s.xc[i], h_chem * di);
                const double xi_new = s.x[i];
                if (!(xi_new > 0.0 && isfinite(xi_new))) local_ok = 0;
                local_min_bio = fmin(local_min_bio, fmin(xi_new, pi));
                const double u_new = (xi_new - xi_old) * inv_xi;
                if (fabs(u_new) < 1.0e-3) {
                    s.log_x[i] = lxi + fast_log1p_small(u_new);
                    const double r1 = inv_xi * (1.0 - u_new * (1.0 - u_new));
                    s.inv_x[i] = r1 * (2.0 - xi_new * r1);
                } else {
                    s.log_x[i] = log(xi_new);
                    s.inv_x[i] = 1.0 / xi_new;
                }
            } else {
                if (di != 0.0) {
                    local_hsum -= di * (c_signal_mu[i] + mean_log(xi_old, h_chem * di));
                }
                plus(s.x[i], s.xc[i], h_chem * di);
                const double xi_new = s.x[i];
                if (!(xi_new > 0.0 && isfinite(xi_new))) local_ok = 0;
                local_min_bio = fmin(local_min_bio, fmin(xi_new, pi));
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
            s.v[view_minimum_biochemical_uM] = fmin(s.v[view_minimum_biochemical_uM], min_bio);
            s.disc_signal += chem_scale * h_chem * hsum;
            #pragma unroll
            for (int k = 0; k < BND; ++k) s.corr[k] += 0.001 * h_chem * s.chem.d[MOL + k];
            plus(s.aux.signal_mid, s.aux.signal_mid_e, h_chem * hb);
            s.disc_exchange += h_chem * s.chem.work;
            plus(s.v[view_additional_bath_pJ], s.err[view_additional_bath_pJ], h_chem * s.chem.work);
        }
        __syncwarp();
        if (s.rc) return s.rc;
    }

    for (int i = lane; i < NS; i += 32) plus(s.delta[i], s.dc[i], dt * s.mid_r.cell[i]);
    for (int i = lane; i < NR; i += 32) plus(s.ext[i], s.ec[i], dt * s.mid_r.cycle[i]);
    __syncwarp();

    if (lane == 0) {
        #pragma unroll
        for (int i = 0; i < BND; ++i) {
            if (!c_port_external[i]) {
                const int k = c_port_map[i];
                plus(s.delta[k], s.dc[k], s.corr[i]);
            }
        }
        s.aux.m.advance_motion(dt, s.mid_r.speed);
        plus(s.v[view_distance_um], s.err[view_distance_um], dt * s.mid_r.speed);
        plus(s.v[view_exposure_uM_s], s.err[view_exposure_uM_s], dt * s.aux.g * 1000.0);
        plus(s.v[view_leak_mM], s.err[view_leak_mM], dt * s.mid_r.leak);
        plus(s.v[view_shaft_mM], s.err[view_shaft_mM], dt * s.mid_r.shaft);
        plus(s.aux.body_mid, s.aux.body_mid_e, dt * s.mid_r.heat);
    }
    __syncwarp();

    channel_heat_physical_warp(
        lane, s.ch_mu, s.ch_shift, s.initial, s.mid_r, s.corr, dt,
        s.disc_body, s.disc_signal, s.disc_exchange,
        FAST_LOG ? s.init_logs : nullptr,
        FAST_LOG ? s.init_inv_free : nullptr
    );
    __syncwarp();

    if (lane == 0) {
        if (!isfinite(s.disc_body + s.disc_signal)) { s.rc = 19; }
        else {
            s.aux.lowest_channel_heat = fmin(s.aux.lowest_channel_heat, fmin(s.disc_body, s.disc_signal));
            if (s.aux.lowest_channel_heat < -1.0e-13) { s.rc = 20; }
            else {
                plus(s.v[view_body_heat_pJ], s.err[view_body_heat_pJ], s.disc_body);
                plus(s.v[view_reaction_heat_pJ], s.err[view_reaction_heat_pJ], s.disc_signal);
                plus(s.v[view_bath_pJ], s.err[view_bath_pJ], dt * s.mid_r.boundary);
                const double lg_uM = log(s.aux.g * 1000.0);
                plus(s.v[view_reference_log_substrate], s.err[view_reference_log_substrate], dt * s.mid_r.field_debit * lg_uM);
                if constexpr (IDX_FIELD_PORT >= MOL) {
                    plus(s.v[view_molecular_log_substrate], s.err[view_molecular_log_substrate], -s.corr[IDX_FIELD_PORT - MOL] * lg_uM);
                    plus(s.v[view_molecular_substrate_mM], s.err[view_molecular_substrate_mM], -s.corr[IDX_FIELD_PORT - MOL]);
                }
                plus(s.v[view_fluid_heat_pJ], s.err[view_fluid_heat_pJ], dt * s.mid_r.viscous);
                plus(s.v[view_shaft_work_pJ], s.err[view_shaft_work_pJ], dt * s.mid_r.work);
                s.v[view_minimum_step_heat_pJ] = fmin(s.v[view_minimum_step_heat_pJ], dt * s.mid_r.min_heat);
                s.v[view_speed_um_s] = s.mid_r.speed;
                s.v[view_last_dt_s] = dt;
                s.v[view_substeps] += 1.0;
            }
        }
    }
    __syncwarp();
    return s.rc;
}

template <bool TRACK_EXTENTS, bool FAST_LOG>
__global__ void k_advance_issues_warp(
    DeviceBatch db,
    int issue_start,
    int issue_count,
    double h_phys,
    int step_ticks,
    int exchange_ticks,
    int chem_subdiv
) {
    extern __shared__ unsigned char smem_raw[];
    WarpSwimSmem* sm_arr = reinterpret_cast<WarpSwimSmem*>(smem_raw);
    const int warp_local = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * (blockDim.x >> 5) + warp_local;
    if (b >= db.B) return;

    const int B = db.B;
    WarpSwimSmem &s = sm_arr[warp_local];
    if (lane == 0) s.aux = db.aux[b];
    __syncwarp();
    if (s.aux.err_code != 0) return;

    for (int i = lane; i < MOL; i += 32) {
        const size_t idx = static_cast<size_t>(i) * B + b;
        s.x[i] = db.x[idx];
        s.xc[i] = db.xc[idx];
        if constexpr (FAST_LOG) {
            s.log_x[i] = db.log_x[idx];
            s.inv_x[i] = db.inv_x[idx];
        }
    }
    for (int i = lane; i < NS; i += 32) {
        const size_t idx = static_cast<size_t>(i) * B + b;
        s.delta[i] = db.delta[idx];
        s.dc[i] = db.dc[idx];
    }
    for (int i = lane; i < NR; i += 32) {
        const size_t idx = static_cast<size_t>(i) * B + b;
        s.ext[i] = db.ext[idx];
        s.ec[i] = db.ec[idx];
    }
    for (int i = lane; i < view_COUNT; i += 32) {
        const size_t idx = static_cast<size_t>(i) * B + b;
        s.v[i] = db.v[idx];
        s.err[i] = db.err[idx];
    }
    __syncwarp();

    const int m_begin = db.mark_offsets[b];
    const int m_count = db.mark_offsets[b + 1] - m_begin;
    const double* marks_b = db.marks + static_cast<size_t>(m_begin) * EVENT_COLUMNS;
    double* events_b = db.events_out ? (db.events_out + static_cast<size_t>(m_begin) * event_COUNT) : nullptr;
    const double* kicks_b = db.kicks + static_cast<size_t>(b) * db.n_kicks;
    const double* noise_b = db.noise + static_cast<size_t>(b) * (db.n_kicks + 1);
    const double* levels_b = db.levels ? (db.levels + static_cast<size_t>(b) * db.n_frames) : nullptr;
    const double exch_dt = exchange_ticks * h_phys;

    for (int io = 0; io < issue_count && s.aux.err_code == 0; ++io) {
        const int issue = issue_start + io;
        if (lane == 0) issue_command_device(db, b, issue, s.x, s.aux.g, s.cmd);
        if constexpr (FAST_LOG) {
            for (int i = lane; i < MOL; i += 32) {
                const double xi = s.x[i];
                s.log_x[i] = log(xi);
                s.inv_x[i] = 1.0 / xi;
            }
        }
        __syncwarp();

        for (int j = 0; j < step_ticks && s.aux.err_code == 0; j += exchange_ticks) {
            const int tick_from = issue * step_ticks + j;
            const int tick_last = tick_from + exchange_ticks;
            const int half_idx = (j >= step_ticks / 2) ? 1 : 0;
            const int frame_idx = 2 * issue + half_idx;
            const double forced_uM = (s.aux.sign == 0 && s.aux.has_levels && levels_b)
                ? levels_b[frame_idx] : 0.0;
            if (lane == 0 && forced_uM > 0.0) s.aux.g = forced_uM * 0.001;
            __syncwarp();

            double t = tick_from * h_phys;
            for (int ti = tick_from + 1; ti <= tick_last && s.aux.err_code == 0; ++ti) {
                if (lane == 0) s.aux.fluctuation = noise_b[(ti - 1) / step_ticks];
                __syncwarp();
                const double edge = ti * h_phys;
                while (t < edge && s.aux.err_code == 0) {
                    const double t_mark = (s.aux.mark < m_count)
                        ? marks_b[s.aux.mark * EVENT_COLUMNS] : INF_D;
                    const double t_exp = (s.aux.m.remaining > 0.0) ? (t + s.aux.m.remaining) : INF_D;
                    const double next = fmin(edge, fmin(t_mark, t_exp));
                    if (next < t || (next == t && next != t_exp)) {
                        if (lane == 0) s.aux.err_code = 18;
                        __syncwarp();
                        break;
                    }
                    if (next > t) {
                        const int rc = integrate_step_warp<TRACK_EXTENTS, FAST_LOG>(
                            lane, s, next - t, chem_subdiv, db.reactions, db.rc, B, b
                        );
                        if (rc != 0) {
                            if (lane == 0) s.aux.err_code = rc;
                            __syncwarp();
                            break;
                        }
                    }
                    t = next;
                    if (lane == 0) {
                        if (t == t_exp) {
                            s.aux.m.remaining = 0.0;
                            s.v[view_arc_ends] += 1.0;
                        }
                        if (t == edge && (ti % step_ticks == 0)) {
                            s.aux.m.kick(kicks_b[ti / step_ticks - 1]);
                        }
                        while (s.aux.mark < m_count && t == marks_b[s.aux.mark * EVENT_COLUMNS]) {
                            const int rc = process_event_device(
                                s.x, s.delta, s.aux,
                                marks_b + s.aux.mark * EVENT_COLUMNS,
                                s.cmd,
                                events_b ? (events_b + s.aux.mark * event_COUNT) : nullptr
                            );
                            if (rc != 0) { s.aux.err_code = rc; break; }
                            ++s.aux.mark;
                        }
                        if (s.aux.err_code == 0 && t == edge && (ti % exchange_ticks == 0)) {
                            if (forced_uM > 0.0) {
                                s.aux.g = forced_uM * 0.001;
                            } else if (s.aux.sign != 0) {
                                s.aux.g = world_field_uM(
                                    db.world, s.aux.m.x[0], s.aux.m.h[0], s.v[view_speed_um_s],
                                    exch_dt, edge, s.aux.sign
                                ) * 0.001;
                            }
                        }
                    }
                    __syncwarp();
                }
            }
            if (s.aux.err_code != 0) break;
            if (lane == 0) {
                s.aux.tick = tick_last;
                s.aux.fluctuation = noise_b[tick_last / step_ticks];
                s.v[view_time_s] = t;
            }
            __syncwarp();

            const bool is_frame = ((j + exchange_ticks) % (step_ticks / 2)) == 0;
            if (is_frame) {
                const int out_frame = 2 * issue + 1 + half_idx;
                if (lane == 0 && db.frames_low) {
                    db.frames_low[static_cast<size_t>(b) * (db.n_frames + 1) + out_frame] = s.err[view_exposure_uM_s];
                }
                if (db.record_frames) {
                    if (lane == 0) observe_into_v(s.x, s.delta, s.aux, s.v);
                    __syncwarp();
                    const size_t fidx = static_cast<size_t>(b) * (db.n_frames + 1) + out_frame;
                    for (int i = lane; i < view_COUNT; i += 32) db.frames_view[fidx * view_COUNT + i] = s.v[i];
                    for (int i = lane; i < NS; i += 32) db.frames_delta[fidx * NS + i] = s.delta[i];
                    for (int i = lane; i < MOL; i += 32) db.frames_x[fidx * MOL + i] = s.x[i];
                    for (int i = lane; i < NR; i += 32) db.frames_cycles[fidx * NR + i] = s.ext[i];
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
    }

    if (s.aux.err_code == 0 && issue_start + issue_count == db.n_issues) {
        if (lane == 0) {
            issue_command_device(db, b, db.n_issues, s.x, s.aux.g, s.cmd);
            observe_into_v(s.x, s.delta, s.aux, s.v);
        }
        __syncwarp();
        if (db.final_view) {
            for (int i = lane; i < view_COUNT; i += 32) db.final_view[static_cast<size_t>(b) * view_COUNT + i] = s.v[i];
        }
        if (db.final_delta) {
            for (int i = lane; i < NS; i += 32) db.final_delta[static_cast<size_t>(b) * NS + i] = s.delta[i];
        }
        if (db.final_x) {
            for (int i = lane; i < MOL; i += 32) db.final_x[static_cast<size_t>(b) * MOL + i] = s.x[i];
        }
        if (db.final_cycles) {
            for (int i = lane; i < NR; i += 32) db.final_cycles[static_cast<size_t>(b) * NR + i] = s.ext[i];
        }
        if constexpr (TRACK_EXTENTS) {
            if (db.final_extents) {
                for (int i = lane; i < CHANNELS; i += 32) {
                    db.final_extents[static_cast<size_t>(b) * CHANNELS + i] = db.reactions[static_cast<size_t>(i) * B + b];
                }
            }
        }
        if (lane == 0) {
            if (db.final_heat) {
                db.final_heat[static_cast<size_t>(b) * 3 + 0] = s.aux.body_mid;
                db.final_heat[static_cast<size_t>(b) * 3 + 1] = s.aux.signal_mid;
                db.final_heat[static_cast<size_t>(b) * 3 + 2] = s.aux.lowest_channel_heat;
            }
            if (db.final_low) db.final_low[b] = s.err[view_exposure_uM_s];
        }
    }

    __syncwarp();
    for (int i = lane; i < MOL; i += 32) {
        const size_t idx = static_cast<size_t>(i) * B + b;
        db.x[idx] = s.x[i];
        db.xc[idx] = s.xc[i];
        if constexpr (FAST_LOG) {
            db.log_x[idx] = s.log_x[i];
            db.inv_x[idx] = s.inv_x[i];
        }
    }
    for (int i = lane; i < NS; i += 32) {
        const size_t idx = static_cast<size_t>(i) * B + b;
        db.delta[idx] = s.delta[i];
        db.dc[idx] = s.dc[i];
    }
    for (int i = lane; i < NR; i += 32) {
        const size_t idx = static_cast<size_t>(i) * B + b;
        db.ext[idx] = s.ext[i];
        db.ec[idx] = s.ec[i];
    }
    for (int i = lane; i < view_COUNT; i += 32) {
        const size_t idx = static_cast<size_t>(i) * B + b;
        db.v[idx] = s.v[i];
        db.err[idx] = s.err[i];
    }
    if (lane == 0) db.aux[b] = s.aux;
}

template <bool TRACK_EXTENTS, bool FAST_LOG>
void launch_advance(
    cudaStream_t stream,
    const DeviceBatch &db,
    int kernel_mode,
    int issue_start,
    int issue_count,
    double h_phys,
    int step_ticks,
    int exchange_ticks,
    int chem_subdiv,
    int threads_per_block
) {
    if (kernel_mode == 0) {
        const int blocks = (db.B + threads_per_block - 1) / threads_per_block;
        k_advance_issues_thread<TRACK_EXTENTS, FAST_LOG><<<blocks, threads_per_block, 0, stream>>>(
            db, issue_start, issue_count, h_phys, step_ticks, exchange_ticks, chem_subdiv
        );
    } else {
        // warps_per_blk = 1 spreads small/medium batches (B = 1..256) across all SMs
        const int warps_per_blk = 1;
        const size_t smem_bytes = sizeof(WarpSwimSmem) * warps_per_blk;
        const int blocks = (db.B + warps_per_blk - 1) / warps_per_blk;
        k_advance_issues_warp<TRACK_EXTENTS, FAST_LOG><<<blocks, warps_per_blk * 32, smem_bytes, stream>>>(
            db, issue_start, issue_count, h_phys, step_ticks, exchange_ticks, chem_subdiv
        );
    }
}

void prepare_kernel_attrs(int kernel_mode, int track_extents, int fast_log) {
    if (kernel_mode == 1) {
        const int smem_bytes = static_cast<int>(sizeof(WarpSwimSmem));
        if (track_extents && fast_log) {
            cudaFuncSetAttribute(k_advance_issues_warp<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        } else if (track_extents && !fast_log) {
            cudaFuncSetAttribute(k_advance_issues_warp<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        } else if (!track_extents && fast_log) {
            cudaFuncSetAttribute(k_advance_issues_warp<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        } else {
            cudaFuncSetAttribute(k_advance_issues_warp<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        }
    } else {
        if (track_extents && fast_log) {
            cudaFuncSetAttribute(k_advance_issues_thread<true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1);
        } else if (track_extents && !fast_log) {
            cudaFuncSetAttribute(k_advance_issues_thread<true, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1);
        } else if (!track_extents && fast_log) {
            cudaFuncSetAttribute(k_advance_issues_thread<false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1);
        } else {
            cudaFuncSetAttribute(k_advance_issues_thread<false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1);
        }
    }
}

void dispatch_advance(
    cudaStream_t stream,
    const DeviceBatch &db,
    int kernel_mode,
    int track_extents,
    int fast_log,
    int issue_start,
    int issue_count,
    double h_phys,
    int step_ticks,
    int exchange_ticks,
    int chem_subdiv,
    int threads_per_block
) {
    if (track_extents && fast_log) {
        launch_advance<true, true>(stream, db, kernel_mode, issue_start, issue_count, h_phys, step_ticks, exchange_ticks, chem_subdiv, threads_per_block);
    } else if (track_extents && !fast_log) {
        launch_advance<true, false>(stream, db, kernel_mode, issue_start, issue_count, h_phys, step_ticks, exchange_ticks, chem_subdiv, threads_per_block);
    } else if (!track_extents && fast_log) {
        launch_advance<false, true>(stream, db, kernel_mode, issue_start, issue_count, h_phys, step_ticks, exchange_ticks, chem_subdiv, threads_per_block);
    } else {
        launch_advance<false, false>(stream, db, kernel_mode, issue_start, issue_count, h_phys, step_ticks, exchange_ticks, chem_subdiv, threads_per_block);
    }
}

} // namespace

// ============================================================================
// Extern "C" ABI for Python ctypes
// ============================================================================

extern "C" int cells_cf_get_device_count() {
    int cnt = 0;
    if (cudaGetDeviceCount(&cnt) != cudaSuccess) return 0;
    return cnt;
}

extern "C" int cells_cf_get_device_info(
    int device_id,
    int* sm_major_out,
    int* sm_minor_out,
    int* sm_count_out,
    int* l2_bytes_out,
    long long* total_mem_out
) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    if (sm_major_out) *sm_major_out = prop.major;
    if (sm_minor_out) *sm_minor_out = prop.minor;
    if (sm_count_out) *sm_count_out = prop.multiProcessorCount;
    if (l2_bytes_out) *l2_bytes_out = prop.l2CacheSize;
    if (total_mem_out) *total_mem_out = static_cast<long long>(prop.totalGlobalMem);
    return 0;
}

extern "C" int cells_cf_generate_tapes(
    int device_id,
    int B,
    int n_issues,
    double horizon,
    double bound_rate_s,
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
    if (B <= 0 || n_issues <= 0 || !h_keys || !h_mark_offsets_out) return -1;
    if (device_id >= 0) CUDA_CHECK(cudaSetDevice(device_id));

    PhiloxTapeParams tp{
        bound_rate_s, mean_cw_duration_s, mean_turn_angle_rad,
        turn_angle_spread_rad, noise_sigma, noise_tau_s,
        issue_dt_s, max_marks_per_shaft
    };

    uint64_t* d_keys = nullptr;
    double *d_headings = nullptr, *d_kicks = nullptr, *d_noise = nullptr, *d_marks = nullptr;
    int *d_counts = nullptr, *d_offsets = nullptr;

    CUDA_CHECK(cudaMalloc(&d_keys, size_t(B) * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_headings, size_t(B) * 3 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_kicks, size_t(B) * n_issues * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_noise, size_t(B) * (n_issues + 1) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_counts, size_t(B) * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_keys, h_keys, size_t(B) * sizeof(uint64_t), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));

    const int blk = (B + 63) / 64;
    k_philox_count_and_streams<<<blk, 64>>>(
        B, n_issues, horizon, tp, d_keys, d_headings, d_kicks, d_noise, d_counts
    );
    CUDA_CHECK(cudaGetLastError());

    std::vector<int> h_counts(B);
    CUDA_CHECK(cudaMemcpy(h_counts.data(), d_counts, size_t(B) * sizeof(int), cudaMemcpyDeviceToHost));
    h_mark_offsets_out[0] = 0;
    for (int b = 0; b < B; ++b) h_mark_offsets_out[b + 1] = h_mark_offsets_out[b] + h_counts[b];
    const int total_marks = h_mark_offsets_out[B];

    int rc = 0;
    if (h_marks_out) {
        if (total_marks > max_total_marks) {
            rc = -2;
        } else if (total_marks > 0) {
            CUDA_CHECK(cudaMalloc(&d_offsets, size_t(B + 1) * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_marks, size_t(total_marks) * EVENT_COLUMNS * sizeof(double)));
            CUDA_CHECK(cudaMemcpy(d_offsets, h_mark_offsets_out, size_t(B + 1) * sizeof(int), cudaMemcpyHostToDevice));
            k_philox_fill_marks<<<blk, 64>>>(B, horizon, tp, d_keys, d_offsets, d_marks);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(h_marks_out, d_marks, size_t(total_marks) * EVENT_COLUMNS * sizeof(double), cudaMemcpyDeviceToHost));
        }
    }

    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    if (kernel_ms_out) *kernel_ms_out = double(ms);

    if (h_headings_out) CUDA_CHECK(cudaMemcpy(h_headings_out, d_headings, size_t(B) * 3 * sizeof(double), cudaMemcpyDeviceToHost));
    if (h_kicks_out) CUDA_CHECK(cudaMemcpy(h_kicks_out, d_kicks, size_t(B) * n_issues * sizeof(double), cudaMemcpyDeviceToHost));
    if (h_noise_out) CUDA_CHECK(cudaMemcpy(h_noise_out, d_noise, size_t(B) * (n_issues + 1) * sizeof(double), cudaMemcpyDeviceToHost));

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    if (d_marks) cudaFree(d_marks);
    if (d_offsets) cudaFree(d_offsets);
    cudaFree(d_counts); cudaFree(d_noise); cudaFree(d_kicks); cudaFree(d_headings); cudaFree(d_keys);
    return rc;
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
    double* kernel_ms_out
) {
    if (B <= 0) return -1;
    if (device_id >= 0) CUDA_CHECK(cudaSetDevice(device_id));
    double *d_x = nullptr, *d_delta = nullptr, *d_g = nullptr, *d_dir = nullptr, *d_noise = nullptr;
    double *d_dscratch = nullptr, *d_deriv = nullptr, *d_rates = nullptr, *d_extras = nullptr;
    int *d_status = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x, size_t(B) * MOL * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_delta, size_t(B) * NS * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_g, size_t(B) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_dir, size_t(B) * N_SHAFTS * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_noise, size_t(B) * sizeof(double)));
    if (kernel_mode == 0) CUDA_CHECK(cudaMalloc(&d_dscratch, size_t(B) * NV * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_deriv, size_t(B) * (MOL + NS) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_rates, size_t(B) * (CHANNELS + NR) * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_extras, size_t(B) * 13 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_status, size_t(B) * sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x, size_t(B) * MOL * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_delta, h_delta, size_t(B) * NS * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g, h_g, size_t(B) * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dir, h_dir, size_t(B) * N_SHAFTS * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_noise, h_noise, size_t(B) * sizeof(double), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    if (kernel_mode == 0) {
        const int tpb = 64;
        const int blk = (B + tpb - 1) / tpb;
        k_rhs_thread<<<blk, tpb>>>(B, d_x, d_delta, d_g, d_dir, d_noise, d_dscratch, d_deriv, d_rates, d_extras, d_status);
    } else {
        const int blk = (B + RHS_WARPS_PER_BLOCK - 1) / RHS_WARPS_PER_BLOCK;
        k_rhs_warp<<<blk, RHS_WARPS_PER_BLOCK * 32>>>(B, d_x, d_delta, d_g, d_dir, d_noise, d_deriv, d_rates, d_extras, d_status);
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    CUDA_CHECK(cudaGetLastError());
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    if (kernel_ms_out) *kernel_ms_out = double(ms);

    CUDA_CHECK(cudaMemcpy(h_out_deriv, d_deriv, size_t(B) * (MOL + NS) * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_rates, d_rates, size_t(B) * (CHANNELS + NR) * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_extras, d_extras, size_t(B) * 13 * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_status, d_status, size_t(B) * sizeof(int), cudaMemcpyDeviceToHost));

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    if (d_dscratch) cudaFree(d_dscratch);
    cudaFree(d_x); cudaFree(d_delta); cudaFree(d_g); cudaFree(d_dir); cudaFree(d_noise);
    cudaFree(d_deriv); cudaFree(d_rates); cudaFree(d_extras); cudaFree(d_status);
    return 0;
}

extern "C" int cells_cf_run_trajectories_batch(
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
    int record_frames,   // 0=compact, 1=full frames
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
    double* h_events_out,         // [total_marks * event_COUNT]
    double* h_proposed_out,       // [B * (n_issues + 1) * N_SHAFTS]
    double* h_applied_out,        // [B * (n_issues + 1) * N_SHAFTS]
    double* h_frames_view,        // [B * (2*n_issues + 1) * view_COUNT] or nullptr
    double* h_frames_low,         // [B * (2*n_issues + 1)] or nullptr
    double* h_frames_delta,       // [B * (2*n_issues + 1) * NS] or nullptr
    double* h_frames_x,           // [B * (2*n_issues + 1) * MOL] or nullptr
    double* h_frames_cycles,      // [B * (2*n_issues + 1) * NR] or nullptr
    double* h_frames_extents,     // [B * (2*n_issues + 1) * CHANNELS] or nullptr
    double* h_final_view,         // [B * view_COUNT]
    double* h_final_delta,        // [B * NS]
    double* h_final_x,            // [B * MOL]
    double* h_final_cycles,       // [B * NR]
    double* h_final_extents,      // [B * CHANNELS] or nullptr
    double* h_final_heat,         // [B * 3]
    double* h_final_low,          // [B]
    int* h_err_codes,             // [B]
    double* h_timings_ms          // [4]: {h2d_ms, capture_ms, kernel_ms, d2h_ms}
) {
    if (B <= 0 || n_issues <= 0 || !h_world_params) return -1;
    for (int b = 0; b < B; ++b) {
        if (h_policies[b] == 2 && !h_imposed) return -2;
        if (h_policies[b] == 3 && (n_tables <= 0 || h_table_ids[b] < 0 || h_table_ids[b] >= n_tables)) return -3;
    }
    if (device_id >= 0) CUDA_CHECK(cudaSetDevice(device_id));
    const int n_frames = 2 * n_issues;
    const int chunk = (issues_per_node <= 0 || issues_per_node > n_issues) ? n_issues : issues_per_node;
    const int tpb = (threads_per_block > 0) ? threads_per_block : 64;

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaEvent_t e_start, e_h2d, e_cap, e_kern, e_d2h;
    CUDA_CHECK(cudaEventCreate(&e_start));
    CUDA_CHECK(cudaEventCreate(&e_h2d));
    CUDA_CHECK(cudaEventCreate(&e_cap));
    CUDA_CHECK(cudaEventCreate(&e_kern));
    CUDA_CHECK(cudaEventCreate(&e_d2h));

    DeviceBatch db{};
    db.B = B;
    db.world.is_slope = (h_world_params[0] != 0.0) ? 1 : 0;
    db.world.offset   = h_world_params[1];
    db.world.scale    = h_world_params[2];
    db.world.velocity = h_world_params[3];
    db.world.diff     = h_world_params[4];
    db.world.sigma    = h_world_params[5];
    db.world.c0       = h_world_params[6];
    db.world.floor    = h_world_params[7];
    db.world.amp      = h_world_params[8];
    db.world.base     = h_world_params[9];
    db.n_kicks = n_issues;
    db.n_issues = n_issues;
    db.n_frames = n_frames;
    db.n_upper = n_upper;
    db.record_frames = record_frames;

    std::vector<void*> allocs;
    auto dev_alloc = [&](auto*& ptr, size_t count) -> cudaError_t {
        if (count == 0) { ptr = nullptr; return cudaSuccess; }
        cudaError_t rc = cudaMalloc(&ptr, count * sizeof(*ptr));
        if (rc == cudaSuccess) allocs.push_back(ptr);
        return rc;
    };
    auto cleanup = [&]() {
        for (void* p : allocs) cudaFree(p);
        cudaEventDestroy(e_start); cudaEventDestroy(e_h2d);
        cudaEventDestroy(e_cap); cudaEventDestroy(e_kern); cudaEventDestroy(e_d2h);
        cudaStreamDestroy(stream);
    };
    #define ALLOC(ptr, cnt) do { cudaError_t _rc = dev_alloc((ptr), (cnt)); if (_rc != cudaSuccess) { cleanup(); return -1000 - int(_rc); } } while (0)
    #define H2D(dst, src, cnt) do { if ((cnt) > 0 && (src)) { cudaError_t _rc = cudaMemcpyAsync((dst), (src), (cnt) * sizeof(*(dst)), cudaMemcpyHostToDevice, stream); if (_rc != cudaSuccess) { cleanup(); return -1000 - int(_rc); } } } while (0)
    #define D2H(dst, src, cnt) do { if ((cnt) > 0 && (dst) && (src)) { cudaError_t _rc = cudaMemcpyAsync((dst), (src), (cnt) * sizeof(*(dst)), cudaMemcpyDeviceToHost, stream); if (_rc != cudaSuccess) { cleanup(); return -1000 - int(_rc); } } } while (0)

    // State allocations
    ALLOC(db.x, size_t(MOL) * B);
    ALLOC(db.xc, size_t(MOL) * B);
    ALLOC(db.log_x, size_t(MOL) * B);
    ALLOC(db.inv_x, size_t(MOL) * B);
    if (kernel_mode == 0) {
        ALLOC(db.pred, size_t(MOL) * B);
        ALLOC(db.d_buf, size_t(NV) * B);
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

    // Input allocations
    double *d_seed_x = nullptr, *d_seed_delta = nullptr, *d_headings = nullptr, *d_bath = nullptr;
    int *d_signs = nullptr, *d_policies = nullptr, *d_table_ids = nullptr, *d_has_levels = nullptr;
    double *d_marks = nullptr, *d_kicks = nullptr, *d_noise = nullptr, *d_imposed = nullptr, *d_levels = nullptr;
    int *d_mark_offsets = nullptr;

    ALLOC(d_seed_x, MOL);
    ALLOC(d_seed_delta, NS);
    ALLOC(d_headings, size_t(B) * 3);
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

    uint64_t* d_philox_keys = nullptr;
    int* d_philox_counts = nullptr;
    int actual_total_marks = total_marks;
    if (use_gpu_philox) {
        if (!h_philox_keys || !h_philox_params) { cleanup(); return -4; }
        ALLOC(d_philox_keys, size_t(B));
        ALLOC(d_philox_counts, size_t(B));
    } else {
        ALLOC(d_marks, size_t(total_marks > 0 ? total_marks : 1) * EVENT_COLUMNS);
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
    CUDA_CHECK(cudaEventRecord(e_start, stream));
    H2D(d_seed_x, h_seed_x, MOL);
    H2D(d_seed_delta, h_seed_delta, NS);
    H2D(d_bath, h_bath_uM, size_t(B));
    H2D(d_signs, h_signs, size_t(B));
    H2D(d_policies, h_policies, size_t(B));
    H2D(d_table_ids, h_table_ids, size_t(B));
    H2D(d_has_levels, h_has_levels, size_t(B));
    if (use_gpu_philox) {
        H2D(d_philox_keys, h_philox_keys, size_t(B));
        PhiloxTapeParams tp{
            h_philox_params[0], h_philox_params[1], h_philox_params[2],
            h_philox_params[3], h_philox_params[4], h_philox_params[5],
            h_philox_params[6], max_marks_per_shaft
        };
        const double horizon = n_issues * tp.issue_dt_s;
        const int pblk = (B + 63) / 64;
        k_philox_count_and_streams<<<pblk, 64, 0, stream>>>(
            B, n_issues, horizon, tp, d_philox_keys, d_headings, d_kicks, d_noise, d_philox_counts
        );
        std::vector<int> h_counts(B);
        std::vector<int> h_offs(B + 1, 0);
        D2H(h_counts.data(), d_philox_counts, size_t(B));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int b = 0; b < B; ++b) h_offs[b + 1] = h_offs[b] + h_counts[b];
        actual_total_marks = h_offs[B];
        ALLOC(d_marks, size_t(actual_total_marks > 0 ? actual_total_marks : 1) * EVENT_COLUMNS);
        H2D(d_mark_offsets, h_offs.data(), size_t(B + 1));
        if (actual_total_marks > 0) {
            k_philox_fill_marks<<<pblk, 64, 0, stream>>>(
                B, horizon, tp, d_philox_keys, d_mark_offsets, d_marks
            );
        }
    } else {
        H2D(d_headings, h_headings, size_t(B) * 3);
        if (total_marks > 0) H2D(d_marks, h_marks, size_t(total_marks) * EVENT_COLUMNS);
        H2D(d_mark_offsets, h_mark_offsets, size_t(B + 1));
        H2D(d_kicks, h_kicks, size_t(B) * n_issues);
        H2D(d_noise, h_noise, size_t(B) * (n_issues + 1));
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
    CUDA_CHECK(cudaEventRecord(e_h2d, stream));

    // Phase 2 & 3: Capture outer CUDA Graph window pipeline (optional) and execute
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;

    auto emit_pipeline = [&]() {
        const int init_blk = (B + 64 - 1) / 64;
        k_init_cells<<<init_blk, 64, 0, stream>>>(
            db, d_seed_x, d_seed_delta, d_headings, d_bath,
            d_signs, d_policies, d_table_ids, d_has_levels, track_extents
        );
        for (int ist = 0; ist < n_issues; ist += chunk) {
            const int icnt = (ist + chunk <= n_issues) ? chunk : (n_issues - ist);
            dispatch_advance(
                stream, db, kernel_mode, track_extents, fast_log,
                ist, icnt, h_phys, step_ticks, exchange_ticks, chem_subdiv, tpb
            );
        }
    };

    prepare_kernel_attrs(kernel_mode, track_extents, fast_log);

    if (use_cuda_graph) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        emit_pipeline();
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, 0));
        CUDA_CHECK(cudaEventRecord(e_cap, stream));
        CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        CUDA_CHECK(cudaEventRecord(e_kern, stream));
    } else {
        CUDA_CHECK(cudaEventRecord(e_cap, stream));
        emit_pipeline();
        CUDA_CHECK(cudaEventRecord(e_kern, stream));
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
    D2H(h_final_view, db.final_view, size_t(B) * view_COUNT);
    D2H(h_final_delta, db.final_delta, size_t(B) * NS);
    D2H(h_final_x, db.final_x, size_t(B) * MOL);
    if (NR > 0) D2H(h_final_cycles, db.final_cycles, size_t(B) * NR);
    if (track_extents) D2H(h_final_extents, db.final_extents, size_t(B) * CHANNELS);
    D2H(h_final_heat, db.final_heat, size_t(B) * 3);
    D2H(h_final_low, db.final_low, size_t(B));
    std::vector<CellAux> h_aux(B);
    D2H(h_aux.data(), db.aux, size_t(B));
    CUDA_CHECK(cudaEventRecord(e_d2h, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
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

    if (graph_exec) cudaGraphExecDestroy(graph_exec);
    if (graph) cudaGraphDestroy(graph);
    cleanup();
    return 0;
}
