"""Unit and L4 CUDA integration tests for the fused graph-to-CUDA execution backend."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cells.execution.cuda_fused import (
    DEFAULT_VIZ_CHANNELS,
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
    RecordingPolicy,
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
    render_graph_header,
    resolve_kernel_mode,
    resolve_recording_policy,
    resolve_viz_channel_layout,
    validate_clocks,
)
from cells.execution.cuda_fused.engine import (
    _partition_indices,
    _slice_tables_for_indices,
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


def test_parse_ptxas_diagnostics_no_callee_double_count() -> None:
    sample = """
ptxas info    : Compiling entry function 'k_advance_thread' for 'sm_89'
ptxas info    : Function properties for k_advance_thread
    160 bytes stack frame, 364 bytes spill stores, 404 bytes spill loads
ptxas info    : Function properties for _ZN16cells_cuda_fused21eval_derivative_threadE
    80 bytes stack frame, 248 bytes spill stores, 536 bytes spill loads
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
    # Cumulative entry spill ONLY (callee 248/536 must NOT be added on top)
    assert diag.kernels[0].spill_stores_bytes == 364
    assert diag.kernels[0].spill_loads_bytes == 404
    assert diag.kernels[0].cmem_bytes == 16792
    assert diag.kernels[1].name == "k_advance_warp"
    assert diag.kernels[1].smem_bytes == 2048
    assert diag.total_spill_bytes == 364 + 404 + 16 + 8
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


def test_graph_ir_refuses_invalid_models_and_codegen_injection() -> None:
    ir = build_minimal_swimmer_ir()

    # 1. Charge imbalance
    bad_species = list(ir.species)
    bad_species[0] = replace(bad_species[0], valence=2.0)
    bad_charge_ir = replace(ir, species=tuple(bad_species))
    rep_q = bad_charge_ir.verify()
    assert not rep_q.ok and rep_q.max_charge_imbalance > 0.0

    # 2. Negative reaction rate constant
    bad_rxns = list(ir.reactions)
    bad_rxns[0] = replace(bad_rxns[0], k_fwd=-1.0)
    assert not replace(ir, reactions=tuple(bad_rxns)).verify().ok

    # 3. Non-site reaction touching site hypercube species
    bad_rxns2 = list(ir.reactions)
    bad_rxns2[0] = replace(
        bad_rxns2[0], reactants=(ir.signal_roles.site_first, bad_rxns2[0].reactants[1])
    )
    rep_s = replace(ir, reactions=tuple(bad_rxns2)).verify()
    assert not rep_s.ok and rep_s.non_site_touches_site_hypercube

    # 4. Unknown modifier kind
    bad_rxns3 = list(ir.reactions)
    bad_rxns3[0] = replace(bad_rxns3[0], modifier=ModifierSpec(kind="unknown_mod"))
    assert not replace(ir, reactions=tuple(bad_rxns3)).verify().ok

    # 5. NaN in signal_mu & +inf in model_initial
    nan_mu = ir.signal_mu.copy()
    nan_mu[0] = math.nan
    assert not replace(ir, signal_mu=nan_mu).verify().ok
    inf_init = ir.model_initial.copy()
    inf_init[0] = math.inf
    assert not replace(ir, model_initial=inf_init).verify().ok

    # 6. Negative outside[field_pool]
    bad_out = ir.outside.copy()
    bad_out[ir.pool_roles.field_pool] = -1.0
    assert not replace(ir, outside=bad_out).verify().ok

    # 7. Inverted write_first > write_end
    bad_sr_inv = replace(ir.signal_roles, write_first=10, write_end=6)
    assert not replace(ir, signal_roles=bad_sr_inv).verify().ok

    # 8. Invalid site cofactor binding donor_idx = -1 when n_pairs > 0
    bad_sr_don = replace(ir.signal_roles, donor_idx=-1)
    assert not replace(ir, signal_roles=bad_sr_don).verify().ok

    # 9. Out-of-bounds ModifierSpec.shaft and ModifierSpec.gate_id
    bad_rxns_shaft = list(ir.reactions)
    bad_rxns_shaft[ir.signal_roles.exchange_first] = replace(
        bad_rxns_shaft[ir.signal_roles.exchange_first],
        modifier=ModifierSpec(kind="rotor_direction_gate", shaft=99),
    )
    assert not replace(ir, reactions=tuple(bad_rxns_shaft)).verify().ok

    bad_rxns_gate = list(ir.reactions)
    bad_rxns_gate[0] = replace(
        bad_rxns_gate[0], modifier=ModifierSpec(kind="collective_gate", gate_id=99)
    )
    assert not replace(ir, reactions=tuple(bad_rxns_gate)).verify().ok

    # 10. Lowered share[0] = 0.0 inconsistent with cycles[0].share
    bad_share = ir.share.copy()
    bad_share[0] = 0.0
    assert not replace(ir, share=bad_share).verify().ok

    # 11. n_classes == 0
    bad_sig_zero = replace(ir.signaling, class_names=(), class_site_counts=())
    assert not replace(ir, signaling=bad_sig_zero).verify().ok

    # 12. C++ directive injection via newlines in ir.name is sanitized
    evil_ir = replace(ir, name="evil\n#error INJECTED_CPP_DIRECTIVE\n//")
    hdr_src = render_graph_header(evil_ir)
    for line in hdr_src.splitlines():
        assert not line.lstrip().startswith("#error")

    # 13. Fluent API refusals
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


def test_recording_policy_contract_and_clock_validation() -> None:
    # Default maps to study / off
    p_def = RecordingPolicy()
    assert p_def.tier == "study" and p_def.recording == "off" and p_def.checks_enabled

    p_ep = RecordingPolicy(tier="endpoint")
    assert p_ep.recording == "off" and p_ep.base_tier == "endpoint" and not p_ep.checks_enabled

    p_viz = RecordingPolicy(recording="viz", viz_hz=20.0, accumulate_rotor_phases=True)
    assert p_viz.tier == "viz" and p_viz.checks_enabled
    stride, chs, col_ids, times = resolve_viz_channel_layout(p_viz, n_shafts=5, n_frames=160)
    assert stride == 8 and len(times) == 21
    assert "rotor_phase0" in chs and "body_roll" in chs
    assert col_ids[chs.index("body_roll")] == -2
    assert col_ids[chs.index("rotor_phase0")] == -10

    p_for = resolve_recording_policy(recording="full")
    assert p_for.tier == "forensic" and p_for.checks_enabled

    # Conflict & refusal checks
    with pytest.raises(ValueError):
        RecordingPolicy(tier="study", recording="viz")
    with pytest.raises(ValueError):
        RecordingPolicy(tier="study", viz_stride=4)
    with pytest.raises(ValueError):
        RecordingPolicy(tier="endpoint", viz_hz=20.0)
    with pytest.raises(ValueError):
        RecordingPolicy(tier="study", base_tier="endpoint")
    with pytest.raises(ValueError):
        RecordingPolicy(tier="study", accumulate_rotor_phases=True)
    with pytest.raises(ValueError):
        RecordingPolicy(tier="endpoint", accumulate_rotor_phases=True)
    with pytest.raises(ValueError):
        RecordingPolicy(
            tier="viz",
            viz_channels=("x", "y"),
            channel_mask={"x": True, "y": False},
        )
    with pytest.raises(ValueError):
        resolve_viz_channel_layout(
            RecordingPolicy(tier="viz", viz_channels=("x", "rotor_phase0")),
            n_shafts=5,
            n_frames=80,
        )
    with pytest.raises(ValueError):
        resolve_viz_channel_layout(
            RecordingPolicy(tier="viz", viz_hz=320.0), n_shafts=5, n_frames=80
        )

    # Integer channel_mask selects subset of DEFAULT_VIZ_CHANNELS
    p_mask = RecordingPolicy(tier="viz", channel_mask=0b1011)
    _, ch_m, _, _ = resolve_viz_channel_layout(p_mask, n_shafts=5, n_frames=80)
    assert ch_m == (DEFAULT_VIZ_CHANNELS[0], DEFAULT_VIZ_CHANNELS[1], DEFAULT_VIZ_CHANNELS[3])

    # Clock validation rejects incommensurate (4 * physics) % bath != 0
    assert validate_clocks(1.0, physics=1, bath=1, chemistry=2) == (80, 160, 64, 4, 0.0125 / 64)
    assert validate_clocks(1.0, physics=1, bath=4, chemistry=2)[3] == 1
    with pytest.raises(ValueError):
        validate_clocks(1.0, physics=1, bath=8, chemistry=2)
    with pytest.raises(ValueError):
        validate_clocks(1.0, physics=1, bath=3, chemistry=2)
    with pytest.raises(ValueError):
        validate_clocks(0.0)


def test_chebyshev_16knot_barycentric_lookup() -> None:
    grid = build_chebyshev_grid(5.0, 18.5, 32.0, degree=5)
    assert len(grid) == 16
    assert grid[0] == 5.0 and grid[10] == 18.5 and grid[-1] == 32.0
    assert np.all(np.diff(grid) > 0.0)
    weights = barycentric_weights(5)
    assert np.allclose(weights, [0.5, -1.0, 1.0, -1.0, 1.0, -0.5])

    upper = 12.0
    n_issues = 8
    samples = {}
    for g in grid:
        lg = math.log(g)
        mat = np.empty((n_issues + 1, 5), dtype=np.float64)
        for j in range(n_issues + 1):
            for s in range(5):
                if j == 0:
                    mat[j, s] = 1.2
                elif s == 4:
                    mat[j, s] = 1.5
                else:
                    y = -1.5 + 0.35 * (lg - math.log(18.5)) + 0.05 * j - 0.1 * s
                    mat[j, s] = upper / (1.0 + math.exp(-y))
        samples[g] = mat

    tbl = ChebyshevPolicyTable.from_samples(samples, upper, grid=grid)
    assert bool(tbl.same[0, 0]) and bool(tbl.same[3, 4]) and not bool(tbl.same[3, 0])

    for g in grid:
        assert np.array_equal(tbl.eval_issue(4, g), samples[g][4])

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

    with pytest.raises(ValueError):
        tbl.eval_issue(1, 2.0)


def test_philox4x32_10_cpu_determinism_and_overflow_refusal() -> None:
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
    assert not np.allclose(h1[0], h1[1])
    assert np.allclose(np.linalg.norm(h1, axis=1), 1.0, atol=1e-14)
    for mb in m1:
        assert mb.shape[1] == 7 and len(mb) > 0
        assert np.all((mb[:, 0] > 0.0) & (mb[:, 0] < 1.0))
        assert np.all(np.diff(mb[:, 0]) >= 0.0)

    # Overflow of max_marks_per_shaft fails closed with ValueError (never silent truncation)
    tiny_cap = PhiloxTapeSpec(bound_rate_s=50.0, max_marks_per_shaft=5)
    with pytest.raises(ValueError, match="max_marks_per_shaft"):
        generate_tapes_philox_cpu([101], seconds=5.0, spec=tiny_cap)


def test_l2_chunking_dispatch_table_remapping_and_multigpu_sharding() -> None:
    assert resolve_kernel_mode(1, "auto") == 1
    assert resolve_kernel_mode(16, "auto") == 1
    assert resolve_kernel_mode(256, "auto") == 1
    assert resolve_kernel_mode(512, "auto") == 0
    assert resolve_kernel_mode(11136, "auto") == 0
    assert resolve_kernel_mode(16, "thread") == 0
    assert resolve_kernel_mode(10000, "warp") == 1

    # Generic L2 chunking (without SM count)
    plan_l4 = plan_l2_batch_chunk(136, 13, 23, 15, 438, 5, 20000, l2_cache_bytes=48 * 1024 * 1024)
    plan_gh = plan_l2_batch_chunk(136, 13, 23, 15, 438, 5, 20000, l2_cache_bytes=50 * 1024 * 1024)
    assert plan_l4.chunk_size > 0 and plan_l4.chunk_size % 256 == 0
    assert plan_l4.estimated_chunk_working_set_bytes <= plan_l4.l2_cache_bytes
    assert plan_gh.chunk_size >= plan_l4.chunk_size

    # SM-wave-aligned L4 chunking: B = 11,136 (3 waves of 58 * 64) runs as 1 single launch!
    plan_l4_wave = plan_l2_batch_chunk(
        136, 13, 23, 15, 438, 5, 11136,
        l2_cache_bytes=48 * 1024 * 1024,
        sm_count=58,
        threads_per_block=64,
        total_global_mem_bytes=24 * 1024**3,
    )
    assert plan_l4_wave.n_chunks == 1 and plan_l4_wave.chunk_size == 11136

    # Huge batch splits along exact SM-wave multiples
    plan_l4_big = plan_l2_batch_chunk(
        136, 13, 23, 15, 438, 5, 30000,
        l2_cache_bytes=48 * 1024 * 1024,
        sm_count=58,
        threads_per_block=64,
        total_global_mem_bytes=24 * 1024**3,
    )
    assert plan_l4_big.chunk_size % (58 * 64) == 0 and plan_l4_big.n_chunks >= 2

    # 4x GH200 shard partitioning covers [0, B) cleanly with zero overlap/gaps
    shards = plan_device_shards(1001, (0, 1, 2, 3))
    assert len(shards) == 4
    assert [s.device_id for s in shards] == [0, 1, 2, 3]
    assert sum(s.count for s in shards) == 1001
    for prev, cur in zip(shards, shards[1:], strict=False):
        assert prev.stop == cur.start
    assert shards[0].start == 0 and shards[-1].stop == 1001

    tiny = plan_device_shards(3, (0, 1, 2, 3), min_per_shard=2)
    assert len(tiny) == 1 and tiny[0].count == 3

    # Key-preserving index partition keeps complete tables on one shard + local table remapping
    tids = np.array([0, 2, 1, 0, 3, 2, 1, 3], dtype=np.int32)
    groups = _partition_indices(8, 2, table_ids=tids)
    assert len(groups) == 2
    assert set(tids[groups[0]].tolist()).isdisjoint(set(tids[groups[1]].tolist()))
    assert np.array_equal(np.sort(np.concatenate(groups)), np.arange(8))

    grid = build_chebyshev_grid()
    dummy_tables = [
        ChebyshevPolicyTable.from_samples(
            {g: np.full((3, 5), 1.0 + 0.1 * k, dtype=np.float64) for g in grid},
            12.0,
            grid=grid,
        )
        for k in range(4)
    ]
    sub_tabs, local_tids = _slice_tables_for_indices(dummy_tables, tids, groups[0])
    assert sub_tabs is not None and local_tids is not None
    assert len(sub_tabs) == 2 and set(local_tids.tolist()) == {0, 1}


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


def test_cpu_independent_audit_study_quick_and_cancelling_fault() -> None:
    ir = build_minimal_swimmer_ir()
    seed_x = ir.signal0.copy()
    seed_delta = ir.start_delta.copy()
    final_view = np.zeros((1, len(VIEW_ROW)), dtype=np.float64)
    final_view[0, VIEW_ROW["voltage_mV"]] = ir.capacitor.v0 * 1000.0
    final_view[0, VIEW_ROW["minimum_energy_ratio"]] = 5.0
    final_view[0, VIEW_ROW["minimum_biochemical_uM"]] = float(np.min(seed_x))
    extents = np.zeros((1, ir.n_reactions), dtype=np.float64)
    cycles = np.zeros((1, ir.n_cycles), dtype=np.float64)

    # Full study audit (cycles + extents) passes with zero unmeasured checks
    ok_study = ir.audit_batch(
        seed_x,
        seed_delta,
        final_view,
        seed_delta[None, :],
        seed_x[None, :],
        extents,
        final_cycles=cycles,
        mode="study",
        view_row=VIEW_ROW,
    )
    assert ok_study.passed and ok_study.mode == "study"
    assert ok_study.unmeasured_checks == ()
    assert ok_study.max_world_pJ == 0.0
    assert ok_study.max_pools_mM == 0.0
    assert ok_study.max_cell_work_pJ == 0.0
    assert ok_study.max_network_work_pJ == 0.0

    # Quick audit explicitly flags omitted checks as None (never silent 0.0)
    ok_quick = ir.audit_batch(
        seed_x,
        seed_delta,
        final_view,
        seed_delta[None, :],
        seed_x[None, :],
        None,
        mode="quick",
        view_row=VIEW_ROW,
    )
    assert ok_quick.passed and ok_quick.mode == "quick"
    assert ok_quick.max_stoich_uM is None and "stoich_uM" in ok_quick.unmeasured_checks
    assert ok_quick.max_pools_mM is None and "pools_mM" in ok_quick.unmeasured_checks

    # Study mode refuses missing extents/cycles
    with pytest.raises(ValueError):
        ir.audit_batch(
            seed_x, seed_delta, final_view, seed_delta[None, :], seed_x[None, :],
            None, mode="study", view_row=VIEW_ROW,
        )

    # Planted +1e-6 uM leak AND cancelling heat+bath (+1e-6 pJ each) both fail closed!
    fault_res = ir.verify_planted_fault(
        seed_x,
        seed_delta,
        final_view,
        seed_delta[None, :],
        seed_x[None, :],
        extents,
        final_cycles=cycles,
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
def test_cuda_fused_compile_rhs_trajectories_tiers_and_multishard(tmp_path: Path) -> None:
    ir = build_minimal_swimmer_ir(name="gpu_unit_swimmer", include_site_classes=True)
    cache = tmp_path / "cuda_cache"

    # Build BOTH strict IEEE non-FMA and FMA-enabled engines on real L4
    eng_nofma = FusedCudaEngine(ir, fmad=False, cache_dir=cache)
    eng_fma = FusedCudaEngine(ir, fmad=True, cache_dir=cache)
    assert eng_fma.device_count >= 1
    assert eng_fma.ptxas_diagnostics.max_registers > 0

    # Mutating IR via dataclasses.replace (stale ir.sha256) must NOT collide in cache key
    mut_sig_mu = ir.signal_mu.copy()
    mut_sig_mu[0] += 0.0
    ir_replaced_same = replace(ir, signal_mu=mut_sig_mu)
    assert render_graph_header(ir_replaced_same) == render_graph_header(ir)
    mut_cap = replace(ir.capacitor, leak_scale=ir.capacitor.leak_scale * 1.1)
    ir_replaced_diff = replace(ir, capacitor=mut_cap)
    assert ir_replaced_diff.sha256 == ir.sha256  # stale sha256!
    assert render_graph_header(ir_replaced_diff) != render_graph_header(ir)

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

    # 3. Fixed-motor-history batched Chebyshev calibration (donors CLOSED_LOOP + 15 IMPOSED knots)
    tables, cal_res = eng_fma.calibrate_chebyshev_tables(
        keys[:2],
        seconds=0.5,
        tape_spec=tape_spec,
        extra_levels_per_key=(10.0, 25.0),
        kernel_mode="warp",
    )
    assert len(tables) == 2
    assert cal_res.metadata["calibration_mode"] == "fixed_motor_history_imposed"
    # 2 keys * (15 off-center knots + 2 extra validation levels) = 34 imposed branches
    assert cal_res.final_view.shape[0] == 34
    assert cal_res.metadata["donor_result"].final_view.shape[0] == 2
    assert set(cal_res.metadata["extra_proposed"][keys[0]].keys()) == {10.0, 25.0}
    # Central knot 18.5 matches donor schedule verbatim
    assert np.array_equal(
        tables[0].data[10], cal_res.metadata["donor_proposed"][keys[0]]
    )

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

    # Full independent study CPU audit (cycles + extents + cancelling heat+bath planted fault)
    for res in (res_warp_exact, res_warp_fast_graph, res_thread_fast_graph):
        acct = ir.audit_batch(
            ir.signal0,
            ir.start_delta,
            res.final_view,
            res.final_delta,
            res.final_x,
            res.final_extents,
            final_cycles=res.final_cycles,
            mode="study",
            view_row=VIEW_ROW,
        )
        assert acct.passed and acct.unmeasured_checks == ()
        assert acct.max_world_pJ < 1e-14
        assert acct.max_inventory_uM < 1e-12
        assert acct.max_stoich_uM is not None and acct.max_stoich_uM < 1e-12
        assert acct.max_pools_mM is not None and acct.max_pools_mM < 1e-12
        assert acct.max_cell_work_pJ is not None and acct.max_cell_work_pJ < 1e-14
        assert acct.max_network_work_pJ is not None and acct.max_network_work_pJ < 1e-14
        assert acct.max_voltage_mV < 1e-12

    ir.verify_planted_fault(
        ir.signal0,
        ir.start_delta,
        res_thread_fast_graph.final_view,
        res_thread_fast_graph.final_delta,
        res_thread_fast_graph.final_x,
        res_thread_fast_graph.final_extents,
        final_cycles=res_thread_fast_graph.final_cycles,
        view_row=VIEW_ROW,
        species_index=1,
    )

    # 5. Unified 4-tier Recording Contract: 0-ULP bitwise invariance + viz D2H/phases/switches
    tier_kw = dict(
        keys=keys,
        signs=signs,
        policies=pols,
        world=world_slope,
        seconds=0.5,
        imposed=imposed,
        chebyshev_tables=tables,
        table_ids=tids,
        precomputed_tapes=tapes4,
    )
    for kmode in ("thread", "warp"):
        r_ep = eng_fma.run_trajectories(**tier_kw, tier="endpoint", kernel_mode=kmode)
        r_st = eng_fma.run_trajectories(**tier_kw, tier="study", kernel_mode=kmode)
        r_vz = eng_fma.run_trajectories(
            **tier_kw,
            tier="viz",
            viz_hz=20.0,
            accumulate_rotor_phases=True,
            kernel_mode=kmode,
        )
        r_fr = eng_fma.run_trajectories(**tier_kw, tier="forensic", kernel_mode=kmode)

        # Bitwise 0-ULP invariance across all 4 tiers!
        for r_other in (r_ep, r_vz, r_fr):
            assert np.array_equal(r_other.final_x, r_st.final_x)
            assert np.array_equal(r_other.final_delta, r_st.final_delta)
            assert np.array_equal(r_other.final_view, r_st.final_view)
            assert np.array_equal(r_other.final_cycles, r_st.final_cycles)

        # Tier storage/metadata invariants
        assert r_ep.final_extents is None and r_ep.frames_view is None and r_ep.frames_low is None
        assert "final_extents" in r_ep.metadata["unmeasured_fields"]
        assert (
            r_st.final_extents is not None
            and r_st.frames_view is None
            and r_st.frames_low is None
        )
        assert r_st.metadata["unmeasured_fields"] == ()
        assert r_vz.viz_frames is not None and r_vz.viz_times_s is not None
        assert r_vz.final_rotor_phases is not None and r_vz.final_rotor_phases.shape == (4, 6)
        assert np.all(np.isfinite(r_vz.final_rotor_phases))
        assert np.max(np.abs(r_vz.final_rotor_phases)) > 0.0
        assert r_vz.viz_switches is not None and r_fr.events is not None
        for sw_v, ev_f in zip(r_vz.viz_switches, r_fr.events, strict=True):
            sw_full_t = ev_f[ev_f[:, EVENT_COL["switch"]] == 1.0, EVENT_COL["time_s"]]
            assert np.array_equal(sw_v[:, 0], sw_full_t)

        # Viz D2H/VRAM <= 2% of forensic per-frame payload
        forensic_bytes = (
            r_fr.frames_view.nbytes
            + r_fr.frames_delta.nbytes
            + r_fr.frames_x.nbytes
            + r_fr.frames_cycles.nbytes
            + (r_fr.frames_extents.nbytes if r_fr.frames_extents is not None else 0)
        )
        assert r_vz.viz_frames.nbytes <= 0.02 * forensic_bytes

    # Deterministic two-pass hero subset replay matches Pass-1 endpoints bit-for-bit!
    r_pass1 = eng_fma.run_trajectories(**tier_kw, tier="study", kernel_mode="thread")
    hero_idx = [1, 3]
    r_hero = eng_fma.run_trajectories(
        keys=[keys[i] for i in hero_idx],
        signs=[signs[i] for i in hero_idx],
        policies=[pols[i] for i in hero_idx],
        world=world_slope,
        seconds=0.5,
        imposed=imposed[hero_idx],
        chebyshev_tables=tables,
        table_ids=[tids[i] for i in hero_idx],
        precomputed_tapes=(
            tapes4[0][hero_idx],
            [tapes4[1][i] for i in hero_idx],
            tapes4[2][hero_idx],
            tapes4[3][hero_idx],
        ),
        tier="viz",
        viz_hz=20.0,
        accumulate_rotor_phases=True,
        kernel_mode="thread",
    )
    assert np.array_equal(r_hero.final_x, r_pass1.final_x[hero_idx])
    assert np.array_equal(r_hero.final_view, r_pass1.final_view[hero_idx])

    # 6. Zero-host-prep GPU Philox matches precomputed Philox tapes!
    res_gpu_philox = eng_fma.run_trajectories(
        keys=keys,
        signs=signs,
        policies=[PolicyMode.CLOSED_LOOP] * 4,
        world=world_plume,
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

    # 7. Concurrent 4-shard MultiGpuFusedEngine under DEFAULT use_cuda_graph=True!
    #    (Regression test for cudaStreamCaptureModeThreadLocal fix!)
    multi4 = MultiGpuFusedEngine(
        ir, devices=(0, 0, 0, 0), allow_duplicate_devices=True, fmad=True, cache_dir=cache
    )
    keys8 = keys + keys
    signs8 = signs + signs
    pols8 = pols + pols
    tids8 = [0, 1, 0, 1, 1, 0, 1, 0]
    imposed8 = np.concatenate([imposed, imposed], axis=0)
    tapes8 = (
        np.concatenate([tapes4[0], tapes4[0]], axis=0),
        tapes4[1] + tapes4[1],
        np.concatenate([tapes4[2], tapes4[2]], axis=0),
        np.concatenate([tapes4[3], tapes4[3]], axis=0),
    )
    ref_single8 = eng_fma.run_trajectories(
        keys=keys8, signs=signs8, policies=pols8, world=world_slope, seconds=0.5,
        imposed=imposed8, chebyshev_tables=tables, table_ids=tids8,
        precomputed_tapes=tapes8, tier="study", kernel_mode="thread", use_cuda_graph=True,
    )
    for _ in range(3):
        res_m4 = multi4.run_trajectories(
            keys=keys8, signs=signs8, policies=pols8, world=world_slope, seconds=0.5,
            imposed=imposed8, chebyshev_tables=tables, table_ids=tids8,
            precomputed_tapes=tapes8, tier="study", kernel_mode="thread", use_cuda_graph=True,
        )
        assert np.array_equal(res_m4.final_x, ref_single8.final_x)
        assert np.array_equal(res_m4.final_view, ref_single8.final_view)
        assert np.array_equal(res_m4.final_extents, ref_single8.final_extents)

    # Chunked single-GPU execution with local table remapping matches unchunked bit-for-bit
    res_chunked8 = eng_fma.run_trajectories(
        keys=keys8, signs=signs8, policies=pols8, world=world_slope, seconds=0.5,
        imposed=imposed8, chebyshev_tables=tables, table_ids=tids8,
        precomputed_tapes=tapes8, tier="study", kernel_mode="thread", max_batch_chunk=3,
    )
    assert np.array_equal(res_chunked8.final_x, ref_single8.final_x)
    assert np.array_equal(res_chunked8.final_view, ref_single8.final_view)
    assert res_chunked8.timings_ms["wall_ms"] >= res_chunked8.timings_ms["kernel_ms"]

    # 8. GPU Fail-closed refusal checks
    # 8a. GPU Chebyshev OOB query fails closed with error code 21
    with pytest.raises(CudaExecutionError, match="21"):
        eng_fma.run_trajectories(
            keys=keys[:2],
            signs=[0, 0],
            policies=[PolicyMode.CHEBYSHEV_LOOKUP, PolicyMode.CHEBYSHEV_LOOKUP],
            bath_uM=[2.0, 60.0],
            seconds=0.5,
            chebyshev_tables=tables,
            table_ids=[0, 1],
            tape_spec=tape_spec,
            record_events=False,
            kernel_mode="thread",
        )
    # 8b. GPU Philox max_marks_per_shaft overflow fails closed (both tape gen & direct run)
    tiny_spec = PhiloxTapeSpec(bound_rate_s=50.0, max_marks_per_shaft=5)
    with pytest.raises(ValueError, match="max_marks_per_shaft"):
        eng_fma.generate_tapes_gpu(keys[:1], seconds=5.0, tape_spec=tiny_spec)
    with pytest.raises(ValueError, match="max_marks_per_shaft"):
        eng_fma.run_trajectories(
            keys=keys[:1], signs=[0], policies=[PolicyMode.CLOSED_LOOP],
            seconds=5.0, tape_spec=tiny_spec, record_events=False,
        )
    # 8c. Pre-launch shape & clock & spec validation refusals
    with pytest.raises(ValueError):
        eng_fma.run_trajectories(keys=keys, signs=signs, policies=pols, physics=1, bath=8)
    with pytest.raises(ValueError):
        eng_fma.run_trajectories(
            keys=keys[:1], signs=[0], policies=[PolicyMode.CLOSED_LOOP],
            bath_uM=[18.5, 18.5], seconds=0.5, tape_spec=tape_spec,
        )
    with pytest.raises(ValueError):
        eng_fma.run_trajectories(
            keys=keys[:1], signs=[1], policies=[PolicyMode.IMPOSED_SCHEDULE],
            seconds=0.5, tape_spec=tape_spec,
        )
    with pytest.raises(ValueError):
        eng_fma.run_trajectories(
            keys=keys[:1], signs=[1], policies=[PolicyMode.IMPOSED_SCHEDULE],
            imposed=np.ones((1, 10, 5)), seconds=0.5, tape_spec=tape_spec,
        )
    with pytest.raises(ValueError):
        eng_fma.run_trajectories(
            keys=keys[:1], signs=[0], policies=[PolicyMode.CLOSED_LOOP],
            levels=np.ones((1, 5)), seconds=0.5, tape_spec=tape_spec,
        )
    with pytest.raises(ValueError):
        eng_fma.run_trajectories(
            keys=keys[:1], signs=[1], policies=[PolicyMode.CHEBYSHEV_LOOKUP],
            seconds=0.5, tape_spec=tape_spec,
        )
    with pytest.raises(ValueError):
        eng_fma.run_trajectories(
            keys=keys[:1], signs=[1], policies=[PolicyMode.CHEBYSHEV_LOOKUP],
            chebyshev_tables=tables, table_ids=[99], seconds=0.5, tape_spec=tape_spec,
        )
    with pytest.raises(ValueError):
        eng_fma.run_trajectories(
            keys=keys[:1], signs=[0], policies=[PolicyMode.CLOSED_LOOP],
            seconds=0.5, tape_spec=PhiloxTapeSpec(n_shafts=3),
        )
    with pytest.raises(ValueError):
        eng_fma.run_trajectories(
            keys=keys[:1], signs=[0], policies=[PolicyMode.CLOSED_LOOP],
            seconds=0.5, tape_spec=PhiloxTapeSpec(issue_dt_s=0.02),
        )
    with pytest.raises(CudaExecutionError):
        MultiGpuFusedEngine(ir, devices=(99,), cache_dir=cache)
