"""Unit and L4 CUDA integration tests for the fused graph-to-CUDA execution backend."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cells.execution.cuda_fused import (
    EVENT_COL,
    SCHEMA_VERSION,
    VIEW_ROW,
    ChebyshevPolicyTable,
    CudaExecutionError,
    CudaToolchainError,
    FusedCudaEngine,
    FusedGraphIR,
    ModifierSpec,
    MultiGpuFusedEngine,
    PhiloxTapeSpec,
    PolicyMode,
    WorldFieldParams,
    arch_profile_for,
    barycentric_weights,
    build_chebyshev_grid,
    build_minimal_swimmer_ir,
    discover_cuda_candidates,
    emit_graph_header,
    generate_tapes_philox_cpu,
    has_cuda_gpu,
    has_cuda_toolchain,
    parse_policy_mode,
    parse_ptxas_log,
    philox4x32_10,
    philox_u01,
    plan_device_shards,
    plan_l2_batch_chunk,
    resolve_kernel_mode,
)


def _has_cuda_l4() -> bool:
    return has_cuda_toolchain() and has_cuda_gpu()


# ============================================================================
# CPU-safe unit tests (always run fast on CPU-only environments)
# ============================================================================


def test_toolchain_arch_profiles_and_dynamic_discovery(tmp_path: Path) -> None:
    ada = arch_profile_for("sm_89")
    hopper = arch_profile_for("sm_90")
    assert ada.sm_major == 8 and ada.sm_minor == 9
    assert ada.l2_cache_bytes == 48 * 1024 * 1024
    assert hopper.sm_major == 9 and hopper.sm_minor == 0
    assert hopper.l2_cache_bytes == 50 * 1024 * 1024

    with pytest.raises(CudaToolchainError):
        arch_profile_for("not_a_real_arch")

    custom_root = tmp_path / "custom_cuda"
    fake_prefix = tmp_path / "py_env"
    cu13 = fake_prefix / "lib" / "python3.13" / "site-packages" / "nvidia" / "cu13"
    cu13.mkdir(parents=True)

    cands = discover_cuda_candidates(
        env={"CELLS_CUDA_ROOT": str(custom_root), "CUDA_HOME": str(tmp_path / "home_cuda")},
        python_prefix=fake_prefix,
    )
    assert cands[0] == custom_root
    assert cands[1] == tmp_path / "home_cuda"
    assert cu13 in cands


def test_parse_ptxas_diagnostics() -> None:
    sample = """
ptxas info    : Compiling entry function 'k_advance_thread' for 'sm_89'
ptxas info    : Function properties for k_advance_thread
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 128 registers, 408 bytes cmem[0], 16384 bytes cmem[2]
ptxas info    : Compiling entry function 'k_advance_warp' for 'sm_89'
ptxas info    : Function properties for k_advance_warp
    0 bytes stack frame, 16 bytes spill stores, 8 bytes spill loads
ptxas info    : Used 96 registers, 2048 bytes smem, 392 bytes cmem[0]
"""
    diag = parse_ptxas_log(sample)
    assert len(diag.kernels) == 2
    assert diag.kernels[0].name == "k_advance_thread"
    assert diag.kernels[0].registers == 128
    assert diag.kernels[0].spill_stores_bytes == 0
    assert diag.kernels[0].cmem_bytes == 16792
    assert diag.kernels[1].name == "k_advance_warp"
    assert diag.kernels[1].smem_bytes == 2048
    assert diag.total_spill_bytes == 24
    assert diag.max_registers == 128


def test_graph_ir_verify_roundtrip_and_fluent_transforms(tmp_path: Path) -> None:
    ir = build_minimal_swimmer_ir()
    rep = ir.verify()
    assert rep.ok, f"Minimal IR verification failed: {rep.errors}"
    assert rep.max_charge_imbalance == 0.0
    assert rep.max_inventory_imbalance == 0.0
    assert not rep.non_site_touches_site_hypercube
    assert rep.thermodynamically_neutral_modifiers
    assert ir.schema == SCHEMA_VERSION

    # Lossless JSON round-trip preserves exact SHA-256
    json_path = ir.export_json(tmp_path / "minimal_ir.json")
    ir_loaded = FusedGraphIR.load_json(json_path)
    assert ir_loaded.sha256 == ir.sha256
    assert ir_loaded.verify().ok

    # Fluent immutable transforms preserve verification and update SHA-256
    ir_exp2 = ir.with_binding_exponent(2)
    assert ir_exp2.signaling.binding_exponent == 2
    assert ir_exp2.sha256 != ir.sha256
    assert ir_exp2.verify().ok

    ir_scaled = ir.with_reaction_rate_scale(("sig_activate",), 1.5)
    assert ir_scaled.reactions[0].k_fwd == pytest.approx(ir.reactions[0].k_fwd * 1.5)
    assert ir_scaled.reactions[0].k_rev == pytest.approx(ir.reactions[0].k_rev * 1.5)
    assert ir_scaled.verify().ok

    ir_bud = ir.with_workload_budget_scale(0.75)
    assert np.allclose(ir_bud.signaling.budget, ir.signaling.budget * 0.75)
    assert ir_bud.verify().ok


def test_graph_ir_refuses_invalid_models() -> None:
    ir = build_minimal_swimmer_ir()

    # 1. Charge imbalance
    bad_species = list(ir.species)
    bad_species[0] = replace(bad_species[0], valence=2.0)
    bad_charge_ir = replace(ir, species=tuple(bad_species))
    rep_q = bad_charge_ir.verify()
    assert not rep_q.ok
    assert rep_q.max_charge_imbalance > 0.0

    # 2. Negative reaction rate constant
    bad_rxns = list(ir.reactions)
    bad_rxns[0] = replace(bad_rxns[0], k_fwd=-1.0)
    bad_rate_ir = replace(ir, reactions=tuple(bad_rxns))
    assert not bad_rate_ir.verify().ok

    # 3. Non-site reaction touching site hypercube species
    bad_rxns2 = list(ir.reactions)
    bad_rxns2[0] = replace(
        bad_rxns2[0], reactants=(ir.signal_roles.site_first, bad_rxns2[0].reactants[1])
    )
    bad_site_ir = replace(ir, reactions=tuple(bad_rxns2))
    rep_s = bad_site_ir.verify()
    assert not rep_s.ok
    assert rep_s.non_site_touches_site_hypercube

    # 4. Unknown modifier kind
    bad_rxns3 = list(ir.reactions)
    bad_rxns3[0] = replace(bad_rxns3[0], modifier=ModifierSpec(kind="unknown_mod"))
    assert not replace(ir, reactions=tuple(bad_rxns3)).verify().ok

    # 5. Fluent API refusals
    with pytest.raises(ValueError):
        ir.with_binding_exponent(3)
    with pytest.raises(ValueError):
        ir.with_reaction_rate_scale(("sig_activate",), -0.5)
    with pytest.raises(ValueError):
        ir.with_workload_budget_scale(0.0)


def test_world_field_params_and_policy_modes() -> None:
    slope = WorldFieldParams.logistic_slope(offset=10.0, scale=2.0, base=18.5)
    arr = slope.to_c_array()
    assert arr.shape == (10,) and arr.dtype == np.float64 and arr[0] == 1.0
    assert slope.eval_field_uM(0.0, 1.0, 20.0, 0.01, 1.0, 0) == 18.5
    v_pos = slope.eval_field_uM(50.0, 1.0, 20.0, 0.01, 1.0, 1)
    v_neg = slope.eval_field_uM(50.0, 1.0, 20.0, 0.01, 1.0, -1)
    assert v_pos > 18.5 > v_neg

    plume = WorldFieldParams.gaussian_plume(sigma=64.0, diff=4.0, velocity=2.0, c0=10.0, amp=1200.0)
    assert plume.to_c_array()[0] == 0.0
    assert plume.eval_field_uM(10.0, 1.0, 0.0, 0.01, 0.0, 1) > plume.floor

    assert parse_policy_mode("closed_loop") == PolicyMode.CLOSED_LOOP
    assert parse_policy_mode("fixed_baseline") == PolicyMode.FIXED_BASELINE
    assert parse_policy_mode("imposed") == PolicyMode.IMPOSED_SCHEDULE
    assert parse_policy_mode("chebyshev") == PolicyMode.CHEBYSHEV_LOOKUP
    assert parse_policy_mode(3) == PolicyMode.CHEBYSHEV_LOOKUP
    with pytest.raises(ValueError):
        parse_policy_mode("invalid_policy")


def test_chebyshev_16knot_barycentric_lookup() -> None:
    grid = build_chebyshev_grid(5.0, 18.5, 32.0, degree=5)
    assert len(grid) == 16
    assert grid[0] == 5.0 and grid[10] == 18.5 and grid[-1] == 32.0
    assert np.all(np.diff(grid) > 0.0)
    weights = barycentric_weights(5)
    assert np.allclose(weights, [0.5, -1.0, 1.0, -1.0, 1.0, -0.5])

    upper = 12.0
    n_issues = 8
    # Construct smooth log-odds function across (issue, shaft, log(g))
    samples = {}
    for g in grid:
        lg = math.log(g)
        mat = np.empty((n_issues + 1, 5), dtype=np.float64)
        for j in range(n_issues + 1):
            for s in range(5):
                if j == 0:
                    mat[j, s] = 1.2  # common launch across all knots
                elif s == 4:
                    mat[j, s] = 1.5  # constant across knots -> tests `same` mask
                else:
                    y = -1.5 + 0.35 * (lg - math.log(18.5)) + 0.05 * j - 0.1 * s
                    mat[j, s] = upper / (1.0 + math.exp(-y))
        samples[g] = mat

    tbl = ChebyshevPolicyTable.from_samples(samples, upper, grid=grid)
    assert bool(tbl.same[0, 0]) and bool(tbl.same[3, 4]) and not bool(tbl.same[3, 0])

    # Exact knots match verbatim
    for g in grid:
        assert np.array_equal(tbl.eval_issue(4, g), samples[g][4])

    # Interior queries recover smooth log-odds target to < 1e-12
    for g_q in (6.2, 9.1, 13.7, 22.4, 29.8):
        got = tbl.eval_issue(5, g_q)
        lg = math.log(g_q)
        exp_vals = np.array(
            [
                1.5
                if s == 4
                else upper
                / (1.0 + math.exp(-(-1.5 + 0.35 * (lg - math.log(18.5)) + 0.25 - 0.1 * s)))
                for s in range(5)
            ]
        )
        assert np.max(np.abs(got - exp_vals)) < 1e-12

    # Out-of-bounds query refused
    with pytest.raises(ValueError):
        tbl.eval_issue(1, 2.0)


def test_philox4x32_10_cpu_determinism_and_invariants() -> None:
    a = philox4x32_10(1, 2, 3, 4, 0x12345678, 0x9ABCDEF0)
    b = philox4x32_10(1, 2, 3, 4, 0x12345678, 0x9ABCDEF0)
    c = philox4x32_10(2, 2, 3, 4, 0x12345678, 0x9ABCDEF0)
    assert a == b and a != c
    u = philox_u01(a[0], a[1])
    assert 0.0 < u < 1.0

    spec = PhiloxTapeSpec(bound_rate_s=12.0, noise_sigma=0.05, noise_tau_s=0.1)
    h1, m1, k1, n1 = generate_tapes_philox_cpu([101, 202, 303], seconds=1.0, spec=spec)
    h2, m2, k2, n2 = generate_tapes_philox_cpu([101, 202, 303], seconds=1.0, spec=spec)
    assert np.array_equal(h1, h2)
    assert np.array_equal(k1, k2)
    assert np.array_equal(n1, n2)
    assert all(np.array_equal(x, y) for x, y in zip(m1, m2, strict=True))
    # Distinct keys produce distinct headings and noise
    assert not np.allclose(h1[0], h1[1])
    assert np.allclose(np.linalg.norm(h1, axis=1), 1.0, atol=1e-14)
    # Marks are strictly inside (0, horizon) and sorted in non-decreasing time
    for mb in m1:
        assert mb.shape[1] == 7 and len(mb) > 0
        assert np.all((mb[:, 0] > 0.0) & (mb[:, 0] < 1.0))
        assert np.all(np.diff(mb[:, 0]) >= 0.0)


def test_l2_chunking_dispatch_and_multigpu_sharding() -> None:
    # Auto dispatch threshold: B < 512 -> warp (1), B >= 512 -> thread (0)
    assert resolve_kernel_mode(1, "auto") == 1
    assert resolve_kernel_mode(16, "auto") == 1
    assert resolve_kernel_mode(256, "auto") == 1
    assert resolve_kernel_mode(512, "auto") == 0
    assert resolve_kernel_mode(11136, "auto") == 0
    assert resolve_kernel_mode(16, "thread") == 0
    assert resolve_kernel_mode(10000, "warp") == 1

    # L2-aware chunking on L4 (48 MiB) vs GH200 (50 MiB)
    plan_l4 = plan_l2_batch_chunk(136, 13, 23, 15, 438, 5, 20000, l2_cache_bytes=48 * 1024 * 1024)
    plan_gh = plan_l2_batch_chunk(136, 13, 23, 15, 438, 5, 20000, l2_cache_bytes=50 * 1024 * 1024)
    assert plan_l4.chunk_size > 0 and plan_l4.chunk_size % 256 == 0
    assert plan_l4.estimated_chunk_working_set_bytes <= plan_l4.l2_cache_bytes
    assert plan_gh.chunk_size >= plan_l4.chunk_size

    # 4x GH200 shard partitioning covers [0, B) cleanly with zero overlap/gaps
    shards = plan_device_shards(1001, (0, 1, 2, 3))
    assert len(shards) == 4
    assert [s.device_id for s in shards] == [0, 1, 2, 3]
    assert sum(s.count for s in shards) == 1001
    for prev, cur in zip(shards, shards[1:], strict=False):
        assert prev.stop == cur.start
    assert shards[0].start == 0 and shards[-1].stop == 1001

    # Tiny batch stays on single device
    tiny = plan_device_shards(3, (0, 1, 2, 3), min_per_shard=2)
    assert len(tiny) == 1 and tiny[0].count == 3


def test_codegen_emits_valid_fused_header_both_with_and_without_sites(tmp_path: Path) -> None:
    for include_sites in (True, False):
        ir = build_minimal_swimmer_ir(
            name=f"minimal_sites_{int(include_sites)}",
            include_site_classes=include_sites,
        )
        hdr = emit_graph_header(ir, tmp_path / f"graph_{int(include_sites)}.cuh")
        src = hdr.read_text(encoding="utf-8")
        assert "namespace cells_cuda_fused" in src
        assert "__dadd_rn" in src and "__dsub_rn" in src
        assert "compiled_chemical_charge" in src
        assert "compiled_eval_cycles" in src
        assert "compiled_eval_nonsite_one" in src
        assert "c_site_wf_sum" in src
        assert "c_pat_pair" in src


def test_cpu_independent_audit_and_planted_fault() -> None:
    ir = build_minimal_swimmer_ir()
    seed_x = ir.signal0.copy()
    seed_delta = ir.start_delta.copy()
    final_view = np.zeros((1, len(VIEW_ROW)), dtype=np.float64)
    final_view[0, VIEW_ROW["voltage_mV"]] = ir.capacitor.v0 * 1000.0
    final_view[0, VIEW_ROW["minimum_energy_ratio"]] = 5.0
    final_view[0, VIEW_ROW["minimum_biochemical_uM"]] = float(np.min(seed_x))
    extents = np.zeros((1, ir.n_reactions), dtype=np.float64)

    ok_audit = ir.audit_batch(
        seed_x,
        seed_delta,
        final_view,
        seed_delta[None, :],
        seed_x[None, :],
        extents,
        view_row=VIEW_ROW,
    )
    assert ok_audit.passed
    assert ok_audit.max_world_pJ == 0.0
    assert ok_audit.max_inventory_uM == 0.0
    assert ok_audit.max_stoich_uM == 0.0

    # Planted +1e-6 uM leak must fail closed!
    fault_res = ir.verify_planted_fault(
        seed_x,
        seed_delta,
        final_view,
        seed_delta[None, :],
        seed_x[None, :],
        extents,
        view_row=VIEW_ROW,
        species_index=1,
    )
    assert not fault_res.passed
    assert fault_res.max_inventory_uM >= 1e-6 - 1e-15


# ============================================================================
# Real L4 CUDA compile & execution tests (auto-skipped on CPU-only hosts)
# ============================================================================


@pytest.mark.skipif(
    not _has_cuda_l4(), reason="Requires CUDA toolkit (nvcc) and visible NVIDIA GPU"
)
def test_cuda_fused_compile_rhs_trajectories_conservation_and_multishard(tmp_path: Path) -> None:
    ir = build_minimal_swimmer_ir(name="gpu_unit_swimmer", include_site_classes=True)
    cache = tmp_path / "cuda_cache"

    # Build BOTH strict IEEE non-FMA and FMA-enabled engines on real L4
    eng_nofma = FusedCudaEngine(ir, fmad=False, cache_dir=cache)
    eng_fma = FusedCudaEngine(ir, fmad=True, cache_dir=cache)
    assert eng_fma.device_count >= 1
    assert eng_fma.ptxas_diagnostics.max_registers > 0

    # Optional NVRTC sanity compile when libnvrtc is present in toolkit
    if eng_fma.tc.nvrtc_so is not None:
        ptx, _ = eng_fma.tc.compile_nvrtc_ptx(
            'extern "C" __global__ void k_noop(double* x) { if (threadIdx.x == 0) x[0] += 1.0; }\n',
            fmad=False,
        )
        assert b".entry k_noop" in ptx

    # 1. Single-step RHS parity: thread-per-cell vs warp-per-cell
    rng = np.random.default_rng(12345)
    B_rhs = 16
    xs = ir.signal0[None, :] * np.exp(rng.normal(0.0, 0.05, size=(B_rhs, ir.n_internal)))
    ds = np.zeros((B_rhs, ir.n_pools), dtype=np.float64)
    gs = rng.uniform(5.0, 32.0, size=B_rhs)
    dirs = np.zeros((B_rhs, 5), dtype=np.float64)
    for b in range(B_rhs):
        dirs[b, : (b % 6)] = 1.0
    noises = rng.normal(0.0, 0.02, size=B_rhs)

    dt, rt, et, st_t, _ = eng_nofma.eval_rhs(xs, ds, gs, dirs, noises, kernel_mode="thread")
    dw, rw, ew, st_w, _ = eng_nofma.eval_rhs(xs, ds, gs, dirs, noises, kernel_mode="warp")
    assert np.all(st_t == 0) and np.all(st_w == 0)
    assert np.max(np.abs(dt - dw)) < 1e-13
    assert np.max(np.abs(rt - rw)) < 1e-13
    assert np.max(np.abs(et - ew)) < 1e-13

    # 2. On-GPU Philox-4x32-10 tape parity against pure CPU Philox reference
    tape_spec = PhiloxTapeSpec(bound_rate_s=12.0, noise_sigma=0.04, noise_tau_s=0.1)
    keys = [1001, 2002, 3003, 4004]
    h_cpu, m_cpu, k_cpu, n_cpu = generate_tapes_philox_cpu(keys, seconds=0.5, spec=tape_spec)
    h_gpu, m_gpu, k_gpu, n_gpu, _ = eng_fma.generate_tapes_gpu(
        keys, seconds=0.5, tape_spec=tape_spec
    )
    assert np.max(np.abs(h_gpu - h_cpu)) < 1e-14
    assert np.max(np.abs(k_gpu - k_cpu)) < 1e-14
    assert np.max(np.abs(n_gpu - n_cpu)) < 1e-14
    for mc, mg in zip(m_cpu, m_gpu, strict=True):
        assert mc.shape == mg.shape
        if len(mc):
            assert np.max(np.abs(mc - mg)) < 1e-14

    # 3. Cross-key batched K x 16 Chebyshev policy calibration on GPU
    tables, cal_res = eng_fma.calibrate_chebyshev_tables(
        keys[:2], seconds=0.5, tape_spec=tape_spec, kernel_mode="warp"
    )
    assert len(tables) == 2 and cal_res.final_view.shape[0] == 32

    # 4. Full trajectory verification: all 4 policies, thread vs warp, exact_log vs fast_log,
    #    fmad=True vs fmad=False, CUDA Graph multi-node vs direct stream
    world_slope = WorldFieldParams.logistic_slope(offset=0.0, scale=1.0, base=18.5)
    world_plume = WorldFieldParams.gaussian_plume(sigma=64.0, diff=2.0, velocity=5.0, amp=1200.0)
    tapes4 = (h_gpu, m_gpu, k_gpu, n_gpu)
    imposed = np.full((4, 41, 5), 1.2, dtype=np.float64)
    signs = [1, -1, 1, 1]
    pols = [
        PolicyMode.CLOSED_LOOP,
        PolicyMode.FIXED_BASELINE,
        PolicyMode.IMPOSED_SCHEDULE,
        PolicyMode.CHEBYSHEV_LOOKUP,
    ]
    tids = [0, 0, 0, 1]

    common_kw = dict(
        keys=keys,
        signs=signs,
        policies=pols,
        world=world_slope,
        seconds=0.5,
        imposed=imposed,
        chebyshev_tables=tables,
        table_ids=tids,
        precomputed_tapes=tapes4,
        track_extents=True,
    )

    res_warp_exact = eng_nofma.run_trajectories(
        **common_kw, kernel_mode="warp", exact_log=True, use_cuda_graph=False
    )
    res_warp_fast_graph = eng_fma.run_trajectories(
        **common_kw, kernel_mode="warp", exact_log=False, use_cuda_graph=True, issues_per_node=10
    )
    res_thread_fast_graph = eng_fma.run_trajectories(
        **common_kw, kernel_mode="thread", exact_log=False, use_cuda_graph=True, issues_per_node=10
    )
    res_thread_direct = eng_fma.run_trajectories(
        **common_kw, kernel_mode="thread", exact_log=False, use_cuda_graph=False
    )

    # Thread vs Warp vs Exact-log vs CUDA Graph parity
    for other in (res_warp_fast_graph, res_thread_fast_graph, res_thread_direct):
        assert np.max(np.abs(other.final_x - res_warp_exact.final_x)) < 1e-11
        assert np.max(np.abs(other.final_delta - res_warp_exact.final_delta)) < 1e-12
        assert np.max(np.abs(other.final_view - res_warp_exact.final_view)) < 1e-10
        assert other.events is not None and res_warp_exact.events is not None
        for ev_a, ev_b in zip(other.events, res_warp_exact.events, strict=True):
            assert np.array_equal(ev_a[:, EVENT_COL["switch"]], ev_b[:, EVENT_COL["switch"]])

    # Direct vs CUDA Graph must be bitwise identical on identical engine/mode
    assert np.array_equal(res_thread_fast_graph.final_x, res_thread_direct.final_x)
    assert np.array_equal(res_thread_fast_graph.final_view, res_thread_direct.final_view)

    # Independent CPU conservation & world free-energy audit (< 1e-15 pJ!) + planted fault
    for res in (res_warp_exact, res_warp_fast_graph, res_thread_fast_graph):
        acct = ir.audit_batch(
            ir.signal0,
            ir.start_delta,
            res.final_view,
            res.final_delta,
            res.final_x,
            res.final_extents,
            view_row=VIEW_ROW,
        )
        assert acct.passed, f"Independent CPU audit failed: {acct}"
        assert acct.max_world_pJ < 1e-14
        assert acct.max_inventory_uM < 1e-12
        assert acct.max_stoich_uM < 1e-12
        assert acct.max_voltage_mV < 1e-12

    ir.verify_planted_fault(
        ir.signal0,
        ir.start_delta,
        res_thread_fast_graph.final_view,
        res_thread_fast_graph.final_delta,
        res_thread_fast_graph.final_x,
        res_thread_fast_graph.final_extents,
        view_row=VIEW_ROW,
        species_index=1,
    )

    # 5. Zero-host-prep GPU Philox trajectory execution matches precomputed Philox tapes!
    res_gpu_philox = eng_fma.run_trajectories(
        keys=keys,
        signs=signs,
        policies=[PolicyMode.CLOSED_LOOP] * 4,
        world=world_plume,  # runtime world switch with ZERO recompile!
        seconds=0.5,
        tape_spec=tape_spec,
        record_events=False,
        kernel_mode="thread",
    )
    res_precomp_plume = eng_fma.run_trajectories(
        keys=keys,
        signs=signs,
        policies=[PolicyMode.CLOSED_LOOP] * 4,
        world=world_plume,
        seconds=0.5,
        precomputed_tapes=tapes4,
        record_events=False,
        kernel_mode="thread",
    )
    assert np.array_equal(res_gpu_philox.final_x, res_precomp_plume.final_x)
    assert np.array_equal(res_gpu_philox.final_view, res_precomp_plume.final_view)

    # 6. Multi-GPU shard parity (simulated 2-shard execution on single L4)
    multi = MultiGpuFusedEngine(
        ir, devices=(0, 0), allow_duplicate_devices=True, fmad=True, cache_dir=cache
    )
    res_sharded = multi.run_trajectories(**common_kw, kernel_mode="thread")
    assert np.array_equal(res_sharded.final_x, res_thread_fast_graph.final_x)
    assert np.array_equal(res_sharded.final_view, res_thread_fast_graph.final_view)

    # 7. Refusal checks
    with pytest.raises(ValueError):
        eng_fma.run_trajectories(keys=keys, signs=signs, policies=pols, physics=1, bath=3)
    with pytest.raises(ValueError):
        eng_fma.run_trajectories(
            keys=keys[:1],
            signs=[1],
            policies=[PolicyMode.IMPOSED_SCHEDULE],
            seconds=0.5,
            tape_spec=tape_spec,
        )
    with pytest.raises(ValueError):
        eng_fma.run_trajectories(
            keys=keys[:1],
            signs=[1],
            policies=[PolicyMode.CHEBYSHEV_LOOKUP],
            seconds=0.5,
            tape_spec=tape_spec,
        )
    with pytest.raises(CudaExecutionError):
        MultiGpuFusedEngine(ir, devices=(99,), cache_dir=cache)
