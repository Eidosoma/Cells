"""Unit and L4 CUDA integration tests for the fused graph-to-CUDA execution backend."""

from __future__ import annotations

import copy
import ctypes as ct
import json
import math
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cells.execution.cuda_fused import (
    DEFAULT_AUTO_WARP_MAX_BATCH,
    DEFAULT_VIZ_CHANNELS,
    ERR_DIRECTION_TAPE_INVALID,
    ERR_JUMP_STEP_FAILED,
    ERR_LUT_OUT_OF_DOMAIN,
    ERR_PIVOT_SOLVE_FAILED,
    ERR_SUPPORT_BOUND_VIOLATION,
    ERR_THINNED_TIME_NONMONOTONIC,
    EVENT_COL,
    HOST_ERR_DEVICE_TABLE_MISSING,
    HOST_ERR_DIRECTION_TAPE_LENGTH,
    HOST_ERR_SMEM_EXCEEDED,
    MAX_CONSTANT_BYTES,
    MAX_REFRESH_STREAMS,
    SCHEMA_VERSION,
    VIEW_ROW,
    AdaptiveSubstepConfig,
    ChebyshevPolicyTable,
    CoupledActivityFallbackMode,
    CoupledActivityLutSpec,
    CudaDeviceInfo,
    CudaExecutionError,
    CudaToolchainError,
    DirectionTapeBundle,
    DiscreteJumpSpec,
    FusedCudaEngine,
    FusedCudaSession,
    FusedGraphIR,
    IonReadoutMode,
    ModifierSpec,
    MultiGpuFusedEngine,
    PhiloxTapeSpec,
    PolicyMode,
    PrecomputedTapes,
    PtxasDiagnostics,
    ReactionSpec,
    RecordingPolicy,
    SessionStepSnapshot,
    SpeciesSpec,
    StokesPivotSpec,
    StreamingRefreshQueueCpu,
    SwitchRingSpec,
    SwitchTableMode,
    ThinningTrackerCpu,
    WorldFieldMode,
    WorldFieldParams,
    apply_refresh_transition_cpu,
    arch_profile_for,
    barycentric_weights,
    build_chebyshev_grid,
    build_minimal_swimmer_ir,
    compute_auto_warp_max_batch,
    compute_ring_occupancy_cpu,
    continuous_remainder_concentrations,
    decode_cuda_error,
    default_motor_bound_rate,
    discover_cuda_candidates,
    emit_graph_header,
    eval_coupled_activity_fallback,
    eval_coupled_activity_lut,
    eval_decoupled_direction_tape_cpu,
    eval_imposed_direction_tape_cpu,
    eval_jump_channel_propensity,
    eval_poly3d_horner,
    eval_reversible_mark_switch_cpu,
    eval_split_ion_readout,
    extract_mark_schedule,
    generate_tapes_philox_cpu,
    has_cuda_gpu,
    has_cuda_toolchain,
    parse_policy_mode,
    parse_ptxas_log,
    philox4x32_10,
    philox_u01,
    plan_device_shards,
    plan_l2_batch_chunk,
    quaternions_from_heading_tangent,
    render_graph_header,
    resolve_kernel_mode,
    resolve_proposal_bound_rate,
    resolve_proposal_bounds,
    resolve_recording_policy,
    resolve_viz_channel_layout,
    resolve_world_and_bath,
    separable_free_energy_pJ,
    solve_stokes_pivot,
    splitmix64_exp_threshold,
    splitmix64_u01,
    step_hybrid_discrete_jump_cpu,
    step_hybrid_discrete_jump_rk3_cpu,
    stokes_pivot_kick,
    stokes_pivot_midpoint_step,
    stokes_pivot_travel,
    thinning_offer_cpu,
    validate_clocks,
    validate_direction_tape_schedules,
)
from cells.execution.cuda_fused.engine import (
    _build_cache_header_bytes,
    _partition_indices,
    _slice_direction_tapes,
    _slice_precomputed_tapes,
    _slice_tables_for_indices,
)
from cells.execution.cuda_fused.graph_ir import philox_initial_headings
from cells.execution.cuda_fused.hooks import (
    CooperativeRingJumpCpuContext,
    CooperativeRingJumpSpec,
    eval_ring_jump_propensity_cpu,
    fire_ring_jump_cpu,
    init_ring_jump_hazards_cpu,
    ring_delta_ell_cpu,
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

    # 14. Finding 4 Repro 1: mutating erase reaction 14 endpoints to match reaction 16 via JSON
    ir_dict = ir.to_dict()
    d_erase_mismatch = copy.deepcopy(ir_dict)
    d_erase_mismatch["reactions"][14]["reactants"] = list(ir_dict["reactions"][16]["reactants"])
    d_erase_mismatch["reactions"][14]["products"] = list(ir_dict["reactions"][16]["products"])
    ir_erase_mismatch = FusedGraphIR.from_dict(d_erase_mismatch)
    rep_em = ir_erase_mismatch.verify()
    assert not rep_em.ok
    assert any("erase rxn 14" in err for err in rep_em.errors)
    with pytest.raises(ValueError, match="invalid FusedGraphIR"):
        render_graph_header(ir_erase_mismatch)

    # 15. Finding 4 Repro 2: changing pair 2's declared class from 0 -> 1 via JSON
    #     (even updating writing_class and modifier.team_class, endpoints lie outside class 1)
    d_cls_mismatch = copy.deepcopy(ir_dict)
    d_cls_mismatch["signaling"]["writing_class"][4] = 1
    d_cls_mismatch["signaling"]["writing_class"][5] = 1
    d_cls_mismatch["reactions"][17]["modifier"]["team_class"] = 1
    d_cls_mismatch["reactions"][18]["modifier"]["team_class"] = 1
    ir_cls_mismatch = FusedGraphIR.from_dict(d_cls_mismatch)
    rep_cm = ir_cls_mismatch.verify()
    assert not rep_cm.ok
    assert any("outside declared class 1" in err for err in rep_cm.errors)
    with pytest.raises(ValueError, match="invalid FusedGraphIR"):
        render_graph_header(ir_cls_mismatch)

    # 16. Additional pair/custom-graph consistency refusals
    # 16a. Split writing_class between write and erase of same pair
    d_split_cls = copy.deepcopy(ir_dict)
    d_split_cls["signaling"]["writing_class"][5] = 1
    assert not FusedGraphIR.from_dict(d_split_cls).verify().ok
    # 16b. Mismatched modifier.site_access vs lowered site_access array
    d_acc = copy.deepcopy(ir_dict)
    d_acc["signaling"]["site_access"][0] = 2.0
    assert not FusedGraphIR.from_dict(d_acc).verify().ok
    # 16c. site_write_erase reaction placed outside [write_first, write_end)
    d_oob_mod = copy.deepcopy(ir_dict)
    d_oob_mod["reactions"][0]["modifier"]["kind"] = "site_write_erase"
    assert not FusedGraphIR.from_dict(d_oob_mod).verify().ok
    # 16d. Cofactor species overlapping site hypercube block
    d_cof = copy.deepcopy(ir_dict)
    d_cof["signal_roles"]["donor_idx"] = ir.signal_roles.site_first
    assert not FusedGraphIR.from_dict(d_cof).verify().ok
    # 16e. B1: n_pairs == 0 with non-empty site block (total_sites > 0 / site_first >= 0) refused
    d_zero_pairs = copy.deepcopy(ir_dict)
    wf = d_zero_pairs["signal_roles"]["write_first"]
    we = d_zero_pairs["signal_roles"]["write_end"]
    kept_rxns = d_zero_pairs["reactions"][:wf] + d_zero_pairs["reactions"][we:]
    for new_i, rxn_d in enumerate(kept_rxns):
        rxn_d["id"] = new_i
    d_zero_pairs["reactions"] = kept_rxns
    d_zero_pairs["signal_roles"]["write_end"] = wf
    d_zero_pairs["signaling"]["writing_class"] = []
    d_zero_pairs["signaling"]["site_access"] = []
    ir_zero_pairs = FusedGraphIR.from_dict(d_zero_pairs)
    assert not ir_zero_pairs.verify().ok
    with pytest.raises(ValueError, match="invalid FusedGraphIR"):
        render_graph_header(ir_zero_pairs)
    # 16f. B2: power_binding with unsupported exponent (3, 0, -1) or unset binding_regulator_idx
    for bad_exp in (3, 0, -1):
        d_exp = copy.deepcopy(ir_dict)
        d_exp["signaling"]["binding_exponent"] = bad_exp
        d_exp["reactions"][1]["modifier"]["exponent"] = bad_exp
        ir_bad_exp = FusedGraphIR.from_dict(d_exp)
        assert not ir_bad_exp.verify().ok
        with pytest.raises(ValueError, match="invalid FusedGraphIR"):
            render_graph_header(ir_bad_exp)
    d_breg = copy.deepcopy(ir_dict)
    d_breg["signal_roles"]["binding_regulator_idx"] = -1
    assert not FusedGraphIR.from_dict(d_breg).verify().ok
    # 16g. NB1: malformed rxn id / negative reactant / wrong inventory_matrix shape return ok=False
    d_bad_id = copy.deepcopy(ir_dict)
    d_bad_id["reactions"][14]["id"] = 999
    assert not FusedGraphIR.from_dict(d_bad_id).verify().ok
    d_neg_sp = copy.deepcopy(ir_dict)
    d_neg_sp["reactions"][0]["reactants"] = (-999, *d_neg_sp["reactions"][0]["reactants"][1:])
    assert not FusedGraphIR.from_dict(d_neg_sp).verify().ok
    d_bad_inv = copy.deepcopy(ir_dict)
    d_bad_inv["arrays"]["inventory_matrix"] = [[1.0, 2.0]]
    assert not FusedGraphIR.from_dict(d_bad_inv).verify().ok
    # 16h. NB3.4: renewal_enabled=True with unset reductant/carbon ports refused
    d_ren = copy.deepcopy(ir_dict)
    d_ren["signaling"]["renewal_enabled"] = True
    assert not FusedGraphIR.from_dict(d_ren).verify().ok

    # 17. Finding 3 Repro 1: flattened 1-D km table (3x2 -> 6,) via JSON must fail closed
    d_flat_km = copy.deepcopy(ir_dict)
    d_flat_km["arrays"]["km"] = [x for row in d_flat_km["arrays"]["km"] for x in row]
    ir_flat_km = FusedGraphIR.from_dict(json.loads(json.dumps(d_flat_km)))
    rep_flat_km = ir_flat_km.verify()
    assert not rep_flat_km.ok
    assert any("km must be rank-2" in err for err in rep_flat_km.errors)
    with pytest.raises(ValueError, match="invalid FusedGraphIR"):
        render_graph_header(ir_flat_km)

    # Also refuse both km & sat_index flattened, mismatched sat_index shape, or bad sentinels
    d_flat_both = copy.deepcopy(d_flat_km)
    d_flat_both["arrays"]["sat_index"] = [
        x for row in d_flat_both["arrays"]["sat_index"] for x in row
    ]
    assert not FusedGraphIR.from_dict(d_flat_both).verify().ok

    d_sat_shape = copy.deepcopy(ir_dict)
    d_sat_shape["arrays"]["sat_index"] = [[row[0]] for row in d_sat_shape["arrays"]["sat_index"]]
    assert not FusedGraphIR.from_dict(d_sat_shape).verify().ok

    d_bad_active_sent = copy.deepcopy(ir_dict)
    d_bad_active_sent["arrays"]["sat_index"][2][0] = -1
    assert not FusedGraphIR.from_dict(d_bad_active_sent).verify().ok

    d_bad_pad_sent = copy.deepcopy(ir_dict)
    d_bad_pad_sent["arrays"]["sat_index"][1][1] = -2
    assert not FusedGraphIR.from_dict(d_bad_pad_sent).verify().ok

    # Valid exact sentinel -1 on inactive padding slots (km == 0.0) is accepted
    d_ok_pad_sent = copy.deepcopy(ir_dict)
    d_ok_pad_sent["arrays"]["sat_index"][1][1] = -1
    d_ok_pad_sent["arrays"]["sat_index"][2][1] = -1
    assert FusedGraphIR.from_dict(d_ok_pad_sent).verify().ok

    # 18. Finding 3 Repro 2: cycle declared saturation 0.01 -> 1.0 mismatching km table must fail
    d_sat_mis = copy.deepcopy(ir_dict)
    d_sat_mis["cycles"][2]["saturation"] = [[12, 1.0]]
    ir_sat_mis = FusedGraphIR.from_dict(json.loads(json.dumps(d_sat_mis)))
    rep_sat_mis = ir_sat_mis.verify()
    assert not rep_sat_mis.ok
    assert any("saturation term 0 mismatch" in err for err in rep_sat_mis.errors)
    with pytest.raises(ValueError, match="invalid FusedGraphIR"):
        render_graph_header(ir_sat_mis)

    # Also refuse declared saturation index mismatch and term count mismatch
    d_sat_idx = copy.deepcopy(ir_dict)
    d_sat_idx["cycles"][2]["saturation"] = [[11, 0.01]]
    assert not FusedGraphIR.from_dict(d_sat_idx).verify().ok

    d_sat_cnt = copy.deepcopy(ir_dict)
    d_sat_cnt["cycles"][2]["saturation"] = []
    assert not FusedGraphIR.from_dict(d_sat_cnt).verify().ok

    # Updating BOTH declared saturation and compiled km table to 1.0 passes and updates codegen
    d_sat_both = copy.deepcopy(ir_dict)
    d_sat_both["cycles"][2]["saturation"] = [[12, 1.0]]
    d_sat_both["arrays"]["km"][2][0] = 1.0
    ir_sat_1 = FusedGraphIR.from_dict(d_sat_both)
    assert ir_sat_1.verify().ok
    hdr_km_001 = render_graph_header(ir)
    hdr_km_100 = render_graph_header(ir_sat_1)
    assert f"((g_mM) + ({float(0.01).hex()}))" in hdr_km_001
    assert f"((g_mM) + ({float(1.0).hex()}))" in hdr_km_100
    assert "const double sat = 1.0;" not in hdr_km_001
    assert "const double sat = 1.0;" not in hdr_km_100

    # Defensive codegen check also refuses flattened km / saturation mismatch even if verify skipped
    ok_rep = ir.verify()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(FusedGraphIR, "verify", lambda self: ok_rep)
        with pytest.raises(ValueError, match="Codegen refused malformed saturation"):
            render_graph_header(ir_flat_km)
        with pytest.raises(ValueError, match="Codegen refused cycle 2"):
            render_graph_header(ir_sat_mis)


def test_world_field_params_and_policy_modes() -> None:
    # Constant bath has explicit CONSTANT mode (NOT slope) and returns exact level across signs
    bath7 = WorldFieldParams.constant_bath(7.0)
    assert bath7.field_mode == WorldFieldMode.CONSTANT and not bath7.is_slope
    arr_c = bath7.to_c_array()
    assert arr_c.shape == (10,) and arr_c.dtype == np.float64 and arr_c[0] == 2.0
    for sgn in (-1, 0, 1):
        assert bath7.eval_field_uM(64.0, 1.0, 20.0, 0.01, 1.0, sgn) == 7.0
        assert bath7.eval_field_uM(0.0, 0.0, 0.0, 0.0, 0.0, sgn) == 7.0
    with pytest.raises(ValueError):
        WorldFieldParams.constant_bath(0.0)
    with pytest.raises(ValueError):
        WorldFieldParams.constant_bath(-3.0)
    with pytest.raises(ValueError):
        WorldFieldParams.constant_bath(math.nan)
    with pytest.raises(ValueError):
        WorldFieldParams(
            name="bad_const",
            origin=0,
            is_slope=True,
            offset=0.0,
            scale=1.0,
            velocity=0.0,
            diff=0.0,
            sigma=1.0,
            c0=0.0,
            floor=7.0,
            amp=0.0,
            base=7.0,
            field_mode=WorldFieldMode.CONSTANT,
        )

    slope = WorldFieldParams.logistic_slope(offset=10.0, scale=2.0, base=18.5)
    arr = slope.to_c_array()
    assert arr.shape == (10,) and arr.dtype == np.float64 and arr[0] == 1.0
    assert slope.field_mode == WorldFieldMode.LOGISTIC_SLOPE
    assert slope.eval_field_uM(0.0, 1.0, 20.0, 0.01, 1.0, 0) == 18.5
    v_pos = slope.eval_field_uM(50.0, 1.0, 20.0, 0.01, 1.0, 1)
    v_neg = slope.eval_field_uM(50.0, 1.0, 20.0, 0.01, 1.0, -1)
    assert v_pos > 18.5 > v_neg

    plume = WorldFieldParams.gaussian_plume(sigma=64.0, diff=4.0, velocity=2.0, c0=10.0, amp=1200.0)
    assert plume.field_mode == WorldFieldMode.GAUSSIAN_PLUME
    assert plume.to_c_array()[0] == 0.0
    assert plume.eval_field_uM(10.0, 1.0, 0.0, 0.01, 0.0, 1) > plume.floor

    # Numerical limit #3: steep logistic gradient must not overflow on host (exact finite floor/top)
    steep_neg = WorldFieldParams.logistic_slope(offset=-64.0, scale=0.001, base=18.5, floor=5.0)
    steep_pos = WorldFieldParams.logistic_slope(offset=64.0, scale=0.001, base=18.5, floor=5.0)
    assert steep_neg.eval_field_uM(0.0, 0.0, 0.0, 0.0, 0.0, 1) == 5.0
    assert steep_neg.eval_field_uM(0.0, 0.0, 0.0, 0.0, 0.0, -1) == 5.0
    assert steep_neg.eval_field_uM(0.0, 0.0, 0.0, 0.0, 0.0, 0) == 18.5
    assert steep_pos.eval_field_uM(0.0, 0.0, 0.0, 0.0, 0.0, 1) == 32.0
    assert steep_pos.eval_field_uM(0.0, 0.0, 0.0, 0.0, 0.0, -1) == 32.0
    for extreme_scale in (1.0e-6, 1.0e-12):
        s_lo = WorldFieldParams.logistic_slope(
            offset=-64.0, scale=extreme_scale, base=18.5, floor=5.0
        )
        s_hi = WorldFieldParams.logistic_slope(
            offset=64.0, scale=extreme_scale, base=18.5, floor=5.0
        )
        v_lo = s_lo.eval_field_uM(0.0, 0.0, 0.0, 0.0, 0.0, 1)
        v_hi = s_hi.eval_field_uM(0.0, 0.0, 0.0, 0.0, 0.0, 1)
        assert math.isfinite(v_lo) and v_lo == 5.0
        assert math.isfinite(v_hi) and v_hi == 32.0

    # Authoritative host world + bath resolution fails closed on contradictory overrides
    signs3 = np.array([-1, 0, 1], dtype=np.int32)
    _, b_steep_neg = resolve_world_and_bath(
        batch_size=3,
        world=steep_neg,
        default_world=WorldFieldParams.constant_bath(18.5),
        bath_uM=None,
        signs=signs3,
    )
    assert np.array_equal(b_steep_neg, np.array([5.0, 18.5, 5.0]))
    _, b_steep_pos = resolve_world_and_bath(
        batch_size=3,
        world=steep_pos,
        default_world=WorldFieldParams.constant_bath(18.5),
        bath_uM=None,
        signs=signs3,
    )
    assert np.array_equal(b_steep_pos, np.array([32.0, 18.5, 32.0]))
    w_res, b_res = resolve_world_and_bath(
        batch_size=3,
        world=bath7,
        default_world=WorldFieldParams.constant_bath(18.5),
        bath_uM=None,
        signs=signs3,
    )
    assert w_res == bath7 and np.array_equal(b_res, np.array([7.0, 7.0, 7.0]))
    with pytest.raises(ValueError, match="Contradictory bath_uM"):
        resolve_world_and_bath(
            batch_size=3,
            world=bath7,
            default_world=WorldFieldParams.constant_bath(18.5),
            bath_uM=18.5,
            signs=signs3,
        )
    with pytest.raises(ValueError, match="Contradictory bath_uM"):
        resolve_world_and_bath(
            batch_size=3,
            world=None,
            default_world=bath7,
            bath_uM=18.5,
            signs=signs3,
            has_explicit_default_world=True,
        )
    slope64 = WorldFieldParams.logistic_slope(offset=64.0, scale=1.0, base=18.5)
    _, b_slope64 = resolve_world_and_bath(
        batch_size=3,
        world=slope64,
        default_world=WorldFieldParams.constant_bath(18.5),
        bath_uM=None,
        signs=signs3,
    )
    expected_64 = 5.0 + 27.0 / (1.0 + math.exp(-1.0))
    assert np.allclose(b_slope64, [expected_64, 18.5, expected_64], rtol=0.0, atol=1e-14)
    # Per-cell bath sweep allowed for signs==0 without explicit world, refused for nonzero signs
    _, b_cal = resolve_world_and_bath(
        batch_size=2,
        world=None,
        default_world=WorldFieldParams.constant_bath(18.5),
        bath_uM=np.array([5.0, 25.0]),
        signs=np.array([0, 0], dtype=np.int32),
    )
    assert np.array_equal(b_cal, np.array([5.0, 25.0]))
    with pytest.raises(ValueError, match="signs == 0"):
        resolve_world_and_bath(
            batch_size=2,
            world=None,
            default_world=WorldFieldParams.constant_bath(18.5),
            bath_uM=np.array([5.0, 25.0]),
            signs=np.array([1, 1], dtype=np.int32),
        )

    # Authoritative motor proposal-rate bound validation (Finding 4)
    ir = build_minimal_swimmer_ir()
    pol_cl = np.array([int(PolicyMode.CLOSED_LOOP)], dtype=np.int32)
    pol_imp = np.array([int(PolicyMode.IMPOSED_SCHEDULE)], dtype=np.int32)
    assert default_motor_bound_rate(ir.motor.base_entry, ir.motor.bias) == 12.0
    assert resolve_proposal_bound_rate(ir, pol_cl) == 12.0
    assert (
        resolve_proposal_bound_rate(
            ir,
            pol_imp,
            imposed_arr=np.full((1, 5, 5), 12.0, dtype=np.float64),
        )
        == 12.0
    )
    # Exact boundary parity: 1 ULP above 12.0 is refused on host matching strict device check
    with pytest.raises(ValueError, match="exceeds proposal_bound_rate_s"):
        resolve_proposal_bound_rate(
            ir,
            pol_imp,
            imposed_arr=np.full((1, 5, 5), np.nextafter(12.0, math.inf), dtype=np.float64),
        )
    # Explicit raw base_entry/bias (11.999999999999998) accepts CLOSED_LOOP, refuses imposed=12.0
    raw_div = ir.motor.base_entry / ir.motor.bias
    assert resolve_proposal_bound_rate(ir, pol_cl, proposal_bound_rate_s=raw_div) == raw_div
    with pytest.raises(ValueError, match="exceeds proposal_bound_rate_s"):
        resolve_proposal_bound_rate(
            ir,
            pol_imp,
            proposal_bound_rate_s=raw_div,
            imposed_arr=np.full((1, 5, 5), 12.0, dtype=np.float64),
        )
    assert resolve_proposal_bound_rate(
        ir, pol_cl, tape_spec=PhiloxTapeSpec(bound_rate_s=24.0)
    ) == pytest.approx(24.0)
    # Tagged precomputed tapes carry bound_rate_s; untagged precomputed tapes fail closed
    cpu_tapes_24 = generate_tapes_philox_cpu(
        [101], seconds=0.05, spec=PhiloxTapeSpec(bound_rate_s=24.0)
    )
    assert resolve_proposal_bound_rate(ir, pol_cl, precomputed_tapes=cpu_tapes_24) == 24.0
    assert resolve_proposal_bound_rate(ir, pol_cl, precomputed_tapes=dict(cpu_tapes_24)) == 24.0
    assert (
        resolve_proposal_bound_rate(
            ir, pol_cl, precomputed_tapes=cpu_tapes_24, proposal_bound_rate_s=24.0
        )
        == 24.0
    )
    raw_untagged_tuple = tuple(cpu_tapes_24)
    raw_untagged_dict = {k: v for k, v in dict(cpu_tapes_24).items() if k != "bound_rate_s"}
    with pytest.raises(ValueError, match="untagged precomputed"):
        resolve_proposal_bound_rate(ir, pol_cl, precomputed_tapes=raw_untagged_tuple)
    with pytest.raises(ValueError, match="untagged precomputed"):
        resolve_proposal_bound_rate(ir, pol_cl, precomputed_tapes=raw_untagged_dict)
    assert (
        resolve_proposal_bound_rate(
            ir, pol_cl, precomputed_tapes=raw_untagged_tuple, proposal_bound_rate_s=24.0
        )
        == 24.0
    )
    with pytest.raises(ValueError, match="Contradictory"):
        resolve_proposal_bound_rate(
            ir, pol_cl, precomputed_tapes=cpu_tapes_24, proposal_bound_rate_s=12.0
        )
    with pytest.raises(ValueError, match="Contradictory"):
        resolve_proposal_bound_rate(
            ir,
            pol_cl,
            precomputed_tapes=cpu_tapes_24,
            tape_spec=PhiloxTapeSpec(bound_rate_s=12.0),
        )
    with pytest.raises(ValueError, match="below the graph motor command ceiling"):
        resolve_proposal_bound_rate(ir, pol_cl, tape_spec=PhiloxTapeSpec(bound_rate_s=6.0))
    with pytest.raises(ValueError, match="strictly positive"):
        resolve_proposal_bound_rate(ir, pol_imp, proposal_bound_rate_s=0.0)
    with pytest.raises(ValueError, match="Contradictory"):
        resolve_proposal_bound_rate(
            ir,
            pol_cl,
            tape_spec=PhiloxTapeSpec(bound_rate_s=24.0),
            proposal_bound_rate_s=12.0,
        )
    with pytest.raises(ValueError, match="exceeds proposal_bound_rate_s"):
        resolve_proposal_bound_rate(
            ir,
            pol_imp,
            proposal_bound_rate_s=12.0,
            imposed_arr=np.full((1, 5, 5), 15.0, dtype=np.float64),
        )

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
    tapes1 = generate_tapes_philox_cpu([101, 202, 303], seconds=1.0, spec=spec)
    tapes2 = generate_tapes_philox_cpu([101, 202, 303], seconds=1.0, spec=spec)
    assert isinstance(tapes1, PrecomputedTapes)
    assert "bound_rate_s" in tapes1 and tapes1["bound_rate_s"] == 12.0
    assert tapes1.bound_rate_s == 12.0 and dict(tapes1)["bound_rate_s"] == 12.0
    sub_tapes = tapes1.select([0, 2])
    assert sub_tapes["bound_rate_s"] == 12.0 and sub_tapes.headings.shape == (2, 3)
    h1, m1, k1, n1 = tapes1
    h2, m2, k2, n2 = tapes2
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
    # Wave 0: dynamic SM-aware auto_warp_max_batch helper, overrides, & CudaDeviceInfo
    assert DEFAULT_AUTO_WARP_MAX_BATCH == 896
    for sm_in, expected in (
        (None, 896),
        (16, 256),
        (58, 928),
        (64, 1024),
        (132, 1024),
        (np.int64(58), 928),
    ):
        assert compute_auto_warp_max_batch(sm_in) == expected
    for bad_sm in (0, -1, -58, True, False, np.bool_(True), "58", 58.0):
        with pytest.raises(ValueError):
            compute_auto_warp_max_batch(bad_sm)  # type: ignore[arg-type]

    assert resolve_kernel_mode(1, "auto") == 1
    assert resolve_kernel_mode(16, "auto") == 1
    assert resolve_kernel_mode(256, "auto") == 1
    assert resolve_kernel_mode(512, "auto") == 1
    assert resolve_kernel_mode(896, "auto") == 1
    assert resolve_kernel_mode(897, "auto") == 0
    assert resolve_kernel_mode(11136, "auto") == 0
    assert resolve_kernel_mode(512, "auto", auto_warp_max_batch=511) == 0
    assert resolve_kernel_mode(511, "auto", auto_warp_max_batch=511) == 1
    assert resolve_kernel_mode(1, "auto", auto_warp_max_batch=0) == 0
    assert resolve_kernel_mode(16, "thread") == 0
    assert resolve_kernel_mode(10000, "warp") == 1
    # SM-aware crossover & explicit override precedence
    for sm_cnt, thresh in ((16, 256), (58, 928), (132, 1024)):
        assert resolve_kernel_mode(thresh, "auto", sm_count=sm_cnt) == 1
        assert resolve_kernel_mode(thresh + 1, "auto", sm_count=sm_cnt) == 0
    assert resolve_kernel_mode(300, "auto", auto_warp_max_batch=200, sm_count=132) == 0
    assert resolve_kernel_mode(300, "auto", auto_warp_max_batch=400, sm_count=16) == 1
    for bad_override in (-1, True, False, np.bool_(False), "512", 512.0):
        with pytest.raises(ValueError):
            resolve_kernel_mode(16, "auto", auto_warp_max_batch=bad_override)  # type: ignore[arg-type]
    for bad_sm in (0, -1, True, "58"):
        with pytest.raises(ValueError):
            resolve_kernel_mode(16, "auto", sm_count=bad_sm)  # type: ignore[arg-type]

    # Stage 5 Wave 1: has_discrete_jumps warp lock in auto mode + strict bool & upfront validation
    assert resolve_kernel_mode(897, "auto", has_discrete_jumps=True) == 1
    assert resolve_kernel_mode(11136, "auto", has_discrete_jumps=True) == 1
    assert resolve_kernel_mode(1025, "auto", sm_count=58, has_discrete_jumps=True) == 1
    assert resolve_kernel_mode(512, "auto", auto_warp_max_batch=0, has_discrete_jumps=True) == 1
    assert resolve_kernel_mode(512, "auto", auto_warp_max_batch=64, has_discrete_jumps=True) == 1
    for explicit_thread in ("thread", "thread_per_cell", "soa", 0):
        assert resolve_kernel_mode(11136, explicit_thread, has_discrete_jumps=True) == 0
    for explicit_warp in ("warp", "warp_per_cell", "smem", 1):
        assert resolve_kernel_mode(16, explicit_warp, has_discrete_jumps=True) == 1
    for bad_flag in (1, 0, "true", None, np.bool_(True), np.bool_(False)):
        with pytest.raises(ValueError, match="has_discrete_jumps"):
            resolve_kernel_mode(16, "auto", has_discrete_jumps=bad_flag)  # type: ignore[arg-type]
    for bad_b in (0, -4, True, False, "16", 16.0):
        with pytest.raises(ValueError, match="batch_size"):
            resolve_kernel_mode(bad_b, "auto", has_discrete_jumps=True)  # type: ignore[arg-type]
    for bad_km in ("bogus", 2, -1, True, False, 1.0):
        with pytest.raises(ValueError, match="kernel_mode"):
            resolve_kernel_mode(16, bad_km, has_discrete_jumps=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="auto_warp_max_batch"):
        resolve_kernel_mode(16, "auto", auto_warp_max_batch=-1, has_discrete_jumps=True)
    with pytest.raises(ValueError, match="sm_count"):
        resolve_kernel_mode(16, "auto", sm_count=0, has_discrete_jumps=True)

    info_default = CudaDeviceInfo(0, 8, 9, 58, 48 * 1024 * 1024, 24 * 1024**3)
    assert info_default.max_optin_smem_bytes == 0
    info_optin = CudaDeviceInfo(1, 9, 0, 132, 50 * 1024 * 1024, 96 * 1024**3, 232448)
    assert info_optin.max_optin_smem_bytes == 232448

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

    # Other #3: Duration + RecordingPolicy-aware VRAM chunking
    # 1) 25 s endpoint/study on 24 GiB L4 keeps B = 11,136 at 1 balanced launch (no regression)
    plan_ep_25s = plan_l2_batch_chunk(
        136, 13, 23, 15, 438, 5, 11136,
        l2_cache_bytes=48 * 1024 * 1024,
        sm_count=58,
        threads_per_block=64,
        total_global_mem_bytes=24 * 1024**3,
        seconds=25.0,
        recording_policy=RecordingPolicy(tier="endpoint"),
    )
    plan_st_25s = plan_l2_batch_chunk(
        136, 13, 23, 15, 438, 5, 11136,
        l2_cache_bytes=48 * 1024 * 1024,
        sm_count=58,
        threads_per_block=64,
        total_global_mem_bytes=24 * 1024**3,
        seconds=25.0,
        recording_policy=RecordingPolicy(tier="study"),
    )
    assert plan_ep_25s.n_chunks == 1 and plan_ep_25s.chunk_size == 11136
    assert plan_st_25s.n_chunks == 1 and plan_st_25s.chunk_size == 11136
    # Optional command schedules save 2 * 2001 * 5 * 8 = 160,080 B/cell (1.66 GiB at B=11,136)
    plan_ep_with_cmd = plan_l2_batch_chunk(
        136, 13, 23, 15, 438, 5, 11136,
        l2_cache_bytes=48 * 1024 * 1024,
        sm_count=58,
        threads_per_block=64,
        total_global_mem_bytes=24 * 1024**3,
        seconds=25.0,
        recording_policy=RecordingPolicy(tier="endpoint"),
        record_command_schedules=True,
    )
    cmd_delta = plan_ep_with_cmd.vram_bytes_per_cell - plan_ep_25s.vram_bytes_per_cell
    assert cmd_delta == 2 * 2001 * 5 * 8

    # 2) 25 s forensic on 24 GiB MUST split B = 11,136 into multiple chunks within VRAM budget!
    ir_min = build_minimal_swimmer_ir()
    plan_for_min = plan_l2_batch_chunk(
        ir_min.n_internal, ir_min.n_ports, ir_min.n_pools, ir_min.n_cycles,
        ir_min.n_reactions, ir_min.n_shafts, 11136,
        l2_cache_bytes=48 * 1024 * 1024,
        sm_count=58,
        threads_per_block=64,
        total_global_mem_bytes=24 * 1024**3,
        seconds=25.0,
        recording_policy=RecordingPolicy(tier="forensic"),
    )
    assert plan_for_min.n_chunks >= 5 and plan_for_min.chunk_size < 3712
    assert plan_for_min.vram_budget_bytes is not None
    assert plan_for_min.estimated_chunk_vram_bytes <= plan_for_min.vram_budget_bytes

    # NB2: fixed_vram_bytes preserves estimated_chunk_vram_bytes <= vram_budget_bytes
    plan_for_fixed = plan_l2_batch_chunk(
        ir_min.n_internal, ir_min.n_ports, ir_min.n_pools, ir_min.n_cycles,
        ir_min.n_reactions, ir_min.n_shafts, 11136,
        l2_cache_bytes=48 * 1024 * 1024,
        sm_count=58,
        threads_per_block=64,
        total_global_mem_bytes=24 * 1024**3,
        seconds=25.0,
        recording_policy=RecordingPolicy(tier="forensic"),
        fixed_vram_bytes=2 * 1024**3,
    )
    assert plan_for_fixed.vram_budget_bytes == int(0.45 * 24 * 1024**3)
    assert plan_for_fixed.estimated_chunk_vram_bytes <= plan_for_fixed.vram_budget_bytes
    assert plan_for_fixed.chunk_size < plan_for_min.chunk_size

    plan_for_full = plan_l2_batch_chunk(
        136, 13, 23, 15, 438, 5, 11136,
        l2_cache_bytes=48 * 1024 * 1024,
        sm_count=58,
        threads_per_block=64,
        total_global_mem_bytes=24 * 1024**3,
        seconds=25.0,
        recording_policy=RecordingPolicy(tier="forensic"),
    )
    assert plan_for_full.n_chunks >= 20
    assert plan_for_full.vram_budget_bytes is not None
    assert plan_for_full.estimated_chunk_vram_bytes <= plan_for_full.vram_budget_bytes

    # 3) Viz tier respects viz_stride & channel count in VRAM estimation
    plan_viz_20hz = plan_l2_batch_chunk(
        ir_min.n_internal, ir_min.n_ports, ir_min.n_pools, ir_min.n_cycles,
        ir_min.n_reactions, ir_min.n_shafts, 11136,
        sm_count=58, threads_per_block=64, total_global_mem_bytes=24 * 1024**3,
        seconds=25.0, recording_policy=RecordingPolicy(tier="viz", viz_hz=20.0),
    )
    plan_viz_160hz = plan_l2_batch_chunk(
        ir_min.n_internal, ir_min.n_ports, ir_min.n_pools, ir_min.n_cycles,
        ir_min.n_reactions, ir_min.n_shafts, 11136,
        sm_count=58, threads_per_block=64, total_global_mem_bytes=24 * 1024**3,
        seconds=25.0, recording_policy=RecordingPolicy(tier="viz", viz_hz=160.0),
    )
    assert plan_viz_160hz.vram_bytes_per_cell > plan_viz_20hz.vram_bytes_per_cell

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

    # Mocked heterogeneous MultiGpuFusedEngine & FusedCudaEngine per-device cache/dispatch (CPU)
    import cells.execution.cuda_fused.engine as _eng_mod

    device_props = {
        0: (8, 9, 16, 6 * 1024 * 1024, 8 * 1024**3, 101376),
        1: (9, 0, 58, 48 * 1024 * 1024, 24 * 1024**3, 232448),
    }
    info_calls: dict[int, int] = {0: 0, 1: 0}
    rhs_launches: list[tuple[int, int, int]] = []
    traj_launches: list[tuple[int, int, int]] = []

    class _FakeFn:
        def __init__(self, fn) -> None:
            self._fn = fn
            self.argtypes: list[object] = []
            self.restype: object = None

        def __call__(self, *args):
            return self._fn(*args)

    class _FakeDll:
        def __init__(self) -> None:
            def _get_dev_count() -> int:
                return len(device_props)

            def _get_dev_info(dev, sm_maj, sm_min, sm_cnt, l2_b, mem_b, optin_b) -> int:
                info_calls[int(dev)] += 1
                maj, mn, sm, l2, mem, optin = device_props[int(dev)]
                sm_maj._obj.value = maj
                sm_min._obj.value = mn
                sm_cnt._obj.value = sm
                l2_b._obj.value = l2
                mem_b._obj.value = mem
                optin_b._obj.value = optin
                return 0

            def _eval_rhs(dev, b_sz, km, *rest) -> int:
                rhs_launches.append((int(dev), int(b_sz), int(km)))
                status_ptr = rest[-3]
                ct.memset(status_ptr, 0, int(b_sz) * ct.sizeof(ct.c_int))
                return 0

            def _run_traj(dev, b_sz, _world, _ni, _h, _st, _et, _ch, km, *rest) -> int:
                traj_launches.append((int(dev), int(b_sz), int(km)))
                err_ptr = rest[-30]
                ct.memset(err_ptr, 0, int(b_sz) * ct.sizeof(ct.c_int))
                return 0

            def _upload_ro(dev, _ptr_in, _n_elems, dev_ptr_out) -> int:
                dev_ptr_out._obj.value = 0x100000 + int(dev)
                return 0

            self.cells_cf_get_device_count = _FakeFn(_get_dev_count)
            self.cells_cf_get_warp_smem_bytes = _FakeFn(lambda: 7264)
            self.cells_cf_get_warp_occupancy = _FakeFn(lambda *args: 8)
            self.cells_cf_get_device_info = _FakeFn(_get_dev_info)
            self.cells_cf_generate_tapes = _FakeFn(lambda *args: 0)
            self.cells_cf_upload_readonly_f64 = _FakeFn(_upload_ro)
            self.cells_cf_free_readonly = _FakeFn(lambda *args: 0)
            self.cells_cf_probe_coupled_lut = _FakeFn(lambda *args: 0)
            self.cells_cf_probe_stokes_pivot = _FakeFn(lambda *args: 0)
            self.cells_cf_probe_refresh_queue = _FakeFn(lambda *args: 0)
            self.cells_cf_probe_switch_rings = _FakeFn(lambda *args: 0)
            self.cells_cf_eval_rhs_batch = _FakeFn(_eval_rhs)
            self.cells_cf_run_trajectories_batch = _FakeFn(_run_traj)
            self.cells_cf_session_open = _FakeFn(lambda *args: 0)
            self.cells_cf_session_step = _FakeFn(lambda *args: 0)
            self.cells_cf_session_step_prescribed = _FakeFn(lambda *args: 0)
            self.cells_cf_session_step_device_ptrs = _FakeFn(lambda *args: 0)
            self.cells_cf_session_finish = _FakeFn(lambda *args: 0)
            self.cells_cf_session_close = _FakeFn(lambda *args: 0)

    fake_dll = _FakeDll()
    fake_tc = type("_FakeTc", (), {"arch_profile": arch_profile_for("sm_89")})()

    # Invalid explicit auto_warp_max_batch fails closed before toolchain discovery
    for bad_ov in (-1, True, "512"):
        with pytest.raises(ValueError):
            FusedCudaEngine(ir_min, auto_warp_max_batch=bad_ov)  # type: ignore[arg-type]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            FusedCudaEngine,
            "_build",
            lambda self: (Path("fake.so"), 0.0, "fakeid", PtxasDiagnostics("", ())),
        )
        mp.setattr(_eng_mod.ct, "CDLL", lambda path: fake_dll)

        multi_het = MultiGpuFusedEngine(ir_min, devices=(0, 1), toolchain=fake_tc)
        assert len(fake_dll.cells_cf_get_device_info.argtypes) == 7
        assert multi_het.primary.auto_warp_max_batch == 256
        assert multi_het.device_infos[0].max_optin_smem_bytes == 101376
        assert multi_het.device_infos[1].max_optin_smem_bytes == 232448
        assert multi_het.auto_warp_max_batch_by_device == {0: 256, 1: 928}
        assert info_calls == {0: 1, 1: 1}

        # eval_rhs applies target device's SM-aware threshold (B=300: dev0->thread, dev1->warp)
        x300 = np.repeat(ir_min.signal0[None, :], 300, axis=0)
        d300 = np.zeros((300, ir_min.n_pools), dtype=np.float64)
        g300 = np.full(300, 18.5, dtype=np.float64)
        dir300 = np.zeros((300, ir_min.n_shafts), dtype=np.float64)
        n300 = np.zeros(300, dtype=np.float64)
        multi_het.primary.eval_rhs(x300, d300, g300, dir300, n300, device_id=0)
        multi_het.primary.eval_rhs(x300, d300, g300, dir300, n300, device_id=1)
        assert rhs_launches == [(0, 300, 0), (1, 300, 1)]

        # Heterogeneous multi-GPU run (B=600 -> 300/shard): dev0 uses thread (0), dev1 uses warp (1)
        res_het = multi_het.run_trajectories(
            keys=list(range(600)),
            signs=[0] * 600,
            policies=[PolicyMode.CLOSED_LOOP] * 600,
            seconds=0.0125,
            tier="endpoint",
            record_events=False,
        )
        assert dict((d, (b, km)) for d, b, km in traj_launches) == {
            0: (300, 0),
            1: (300, 1),
        }
        assert res_het.metadata["auto_warp_max_batch"] in (256, 928)
        # Cached device info never re-queries cudaGetDeviceProperties across repeated launches
        assert info_calls == {0: 1, 1: 1}

        # Explicit auto_warp_max_batch=0 forces thread mode on all devices
        traj_launches.clear()
        multi_ov0 = MultiGpuFusedEngine(
            ir_min, devices=(0, 1), toolchain=fake_tc, auto_warp_max_batch=0
        )
        assert multi_ov0.auto_warp_max_batch_by_device == {0: 0, 1: 0}
        res_ov0 = multi_ov0.run_trajectories(
            keys=[1, 2, 3, 4],
            signs=[0] * 4,
            policies=[PolicyMode.CLOSED_LOOP] * 4,
            seconds=0.0125,
            tier="endpoint",
            record_events=False,
        )
        assert dict((d, (b, km)) for d, b, km in traj_launches) == {
            0: (2, 0),
            1: (2, 0),
        }
        assert res_ov0.metadata["auto_warp_max_batch"] == 0

        # Stage 5 Wave 1: Hook C IR locks auto trajectory dispatch to warp even above
        # auto_warp_max_batch=0, while preserving metadata['auto_warp_max_batch'], explicit
        # kernel_mode='thread', and unlocked eval_rhs.
        ir_min_c = _make_hook_c_ir(ir_min)
        rhs_launches.clear()
        traj_launches.clear()
        eng_c_ov0 = FusedCudaEngine(ir_min_c, toolchain=fake_tc, auto_warp_max_batch=0)
        eng_c_ov0.eval_rhs(x300[:4], d300[:4], g300[:4], dir300[:4], n300[:4], kernel_mode="auto")
        assert rhs_launches == [(0, 4, 0)]
        res_c_auto = eng_c_ov0.run_trajectories(
            keys=[1, 2, 3, 4],
            signs=[0] * 4,
            policies=[PolicyMode.CLOSED_LOOP] * 4,
            seconds=0.0125,
            tier="endpoint",
            record_events=False,
            kernel_mode="auto",
        )
        assert traj_launches[-1] == (0, 4, 1)
        assert res_c_auto.metadata["kernel_mode"] == "warp"
        assert res_c_auto.metadata["auto_warp_max_batch"] == 0
        res_c_th = eng_c_ov0.run_trajectories(
            keys=[1, 2, 3, 4],
            signs=[0] * 4,
            policies=[PolicyMode.CLOSED_LOOP] * 4,
            seconds=0.0125,
            tier="endpoint",
            record_events=False,
            kernel_mode="thread",
        )
        assert traj_launches[-1] == (0, 4, 0)
        assert res_c_th.metadata["kernel_mode"] == "thread"


def test_codegen_emits_valid_fused_header_both_with_and_without_sites(tmp_path: Path) -> None:
    def _parse_int_arr(src: str, name: str) -> list[int]:
        m = re.search(rf"\b{re.escape(name)}(?:\[[^\]]+\])+\s*=\s*(\{{.*?\}});", src)
        assert m is not None, f"Missing array {name}"
        return [int(tok) for tok in re.findall(r"-?\d+", m.group(1))]

    def _parse_double_arr(src: str, name: str) -> list[float]:
        m = re.search(rf"\b{re.escape(name)}(?:\[[^\]]+\])+\s*=\s*(\{{.*?\}});", src)
        assert m is not None, f"Missing array {name}"
        vals: list[float] = []
        for tok in re.findall(r"-?0x[0-9a-fA-FpP.+-]+|-?\d+\.\d+(?:[eE][+-]?\d+)?", m.group(1)):
            vals.append(float.fromhex(tok) if tok.startswith(("0x", "-0x")) else float(tok))
        return vals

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

        # Stage 5 Wave 1: lockstep .rodata CSR tables replace switch (slot) with +0 B __constant__
        assert "switch (slot)" not in src
        assert "ro_ldg(&c_cyc_drive0[slot])" in src
        assert "ro_ldg(&c_ns_rxn_id[slot])" in src
        assert "constexpr bool NS_HAS_HIGH_MOL = false;" in src
        for ro_sym in (
            "c_cyc_drive0",
            "c_cyc_field_nu",
            "c_cyc_charge_nu",
            "c_cyc_pref",
            "c_cyc_inv_sh",
            "c_cyc_valve_kind",
            "c_cyc_reg_kind",
            "c_cyc_in_off",
            "c_cyc_sat_off",
            "c_cyc_in_pool",
            "c_cyc_in_nu",
            "c_cyc_sat_sid",
            "c_cyc_sat_km",
            "c_ns_rxn_id",
            "c_ns_kfwd",
            "c_ns_krev",
            "c_ns_lhs_off",
            "c_ns_rhs_off",
            "c_ns_cat_kind",
            "c_ns_cat_arg",
            "c_ns_scale_kind",
            "c_ns_lhs_sp",
            "c_ns_rhs_sp",
            "c_ns_lhs_exp",
            "c_ns_rhs_exp",
        ):
            assert re.search(rf"\[\[maybe_unused\]\] __device__ const \S+ {ro_sym}\[", src), (
                f"Expected {ro_sym} in .rodata"
            )
            assert not re.search(rf"__constant__ \S+ {ro_sym}\[", src), (
                f"{ro_sym} must not use __constant__"
            )

        # Finding 4: verify emitted CUDA pair + non-site tables reconstruct the exact
        # full declared stoichiometric matrix [n_species_total, n_reactions] for every class.
        full_stoich = np.vstack([ir.stoichiometry_internal(), ir.stoichiometry_ports()])
        recon_thread = np.zeros_like(full_stoich)
        recon_warp = np.zeros_like(full_stoich)

        sr = ir.signal_roles
        pre_range = (
            list(range(0, sr.write_first)) if ir.n_pairs > 0 else list(range(ir.n_reactions))
        )
        post_range = list(range(sr.write_end, ir.n_reactions)) if ir.n_pairs > 0 else []
        ns_rxns = pre_range + post_range

        ns_sp_id = _parse_int_arr(src, "c_ns_sp_id")
        ns_sp_off = _parse_int_arr(src, "c_ns_sp_off")
        ns_sp_slot = _parse_int_arr(src, "c_ns_sp_slot")
        ns_sp_stoich = _parse_double_arr(src, "c_ns_sp_stoich")
        for s_pos, sp in enumerate(ns_sp_id):
            for idx in range(ns_sp_off[s_pos], ns_sp_off[s_pos + 1]):
                rxn_id = ns_rxns[ns_sp_slot[idx]]
                recon_warp[sp, rxn_id] += ns_sp_stoich[idx]
                recon_thread[sp, rxn_id] += ns_sp_stoich[idx]

        if ir.n_pairs > 0:
            cls_off = _parse_int_arr(src, "CLS_SITE_OFF")
            cls_cnt = _parse_int_arr(src, "CLS_SITE_CNT")
            pair_cls_off = _parse_int_arr(src, "PAIR_CLS_OFF")
            pair_lo = _parse_int_arr(src, "c_pair_lo")
            pair_hi = _parse_int_arr(src, "c_pair_hi")
            pair_lo_rel = _parse_int_arr(src, "c_pair_lo_rel")
            pair_hi_rel = _parse_int_arr(src, "c_pair_hi_rel")
            pair_cls = _parse_int_arr(src, "c_pair_cls")
            pat_deg = _parse_int_arr(src, "c_pat_deg")
            pat_pair_flat = _parse_int_arr(src, "c_pat_pair")
            pat_sign_flat = _parse_int_arr(src, "c_pat_sign")
            m_deg = re.search(r"constexpr int MAX_PAT_DEG = (\d+);", src)
            assert m_deg is not None
            max_deg = int(m_deg.group(1))

            for cls in range(ir.n_classes):
                sbase = sr.site_first + cls_off[cls]
                for p in range(pair_cls_off[cls], pair_cls_off[cls + 1]):
                    assert pair_cls[p] == cls
                    assert 0 <= pair_lo_rel[p] < cls_cnt[cls]
                    assert 0 <= pair_hi_rel[p] < cls_cnt[cls]
                    assert sbase + pair_lo_rel[p] == pair_lo[p]
                    assert sbase + pair_hi_rel[p] == pair_hi[p]
                    w_id = sr.write_first + 2 * p
                    e_id = w_id + 1
                    # Thread kernel equations: d[lo] -= (W - E), d[hi] += (W - E) + cofactors
                    recon_thread[sbase + pair_lo_rel[p], w_id] -= 1.0
                    recon_thread[sbase + pair_hi_rel[p], w_id] += 1.0
                    recon_thread[sr.donor_idx, w_id] -= 1.0
                    recon_thread[sr.byproduct_idx, w_id] += 1.0
                    recon_thread[sbase + pair_hi_rel[p], e_id] -= 1.0
                    recon_thread[sbase + pair_lo_rel[p], e_id] += 1.0
                    recon_thread[sr.erase_cosubstrate_idx, e_id] -= 1.0
                    recon_thread[sr.erase_product_idx, e_id] += 1.0
                    # Warp kernel cofactor scatter
                    recon_warp[sr.donor_idx, w_id] -= 1.0
                    recon_warp[sr.byproduct_idx, w_id] += 1.0
                    recon_warp[sr.erase_cosubstrate_idx, e_id] -= 1.0
                    recon_warp[sr.erase_product_idx, e_id] += 1.0

            # Warp kernel pattern gather table
            for s_idx in range(ir.total_sites):
                for m_i in range(pat_deg[s_idx]):
                    p_id = pat_pair_flat[s_idx * max_deg + m_i]
                    sgn = pat_sign_flat[s_idx * max_deg + m_i]
                    w_id = sr.write_first + 2 * p_id
                    e_id = w_id + 1
                    recon_warp[sr.site_first + s_idx, w_id] += float(sgn)
                    recon_warp[sr.site_first + s_idx, e_id] -= float(sgn)

            # Verify pre-aggregated site cofactor rate sums match pair tables
            aw_wf = _parse_double_arr(src, "c_pair_aw_wf")
            aw_wr = _parse_double_arr(src, "c_pair_aw_wr")
            ae_ef = _parse_double_arr(src, "c_pair_ae_ef")
            ae_er = _parse_double_arr(src, "c_pair_ae_er")
            exp_wf = np.zeros(ir.total_sites, dtype=np.float64)
            exp_wr = np.zeros(ir.total_sites, dtype=np.float64)
            exp_ef = np.zeros(ir.total_sites, dtype=np.float64)
            exp_er = np.zeros(ir.total_sites, dtype=np.float64)
            for p in range(ir.n_pairs):
                exp_wf[pair_lo[p] - sr.site_first] += aw_wf[p]
                exp_wr[pair_hi[p] - sr.site_first] += aw_wr[p]
                exp_ef[pair_hi[p] - sr.site_first] += ae_ef[p]
                exp_er[pair_lo[p] - sr.site_first] += ae_er[p]
            assert np.allclose(_parse_double_arr(src, "c_site_wf_sum"), exp_wf, rtol=0, atol=1e-15)
            assert np.allclose(_parse_double_arr(src, "c_site_wr_sum"), exp_wr, rtol=0, atol=1e-15)
            assert np.allclose(_parse_double_arr(src, "c_site_ef_sum"), exp_ef, rtol=0, atol=1e-15)
            assert np.allclose(_parse_double_arr(src, "c_site_er_sum"), exp_er, rtol=0, atol=1e-15)

        assert np.array_equal(recon_thread, full_stoich)
        assert np.array_equal(recon_warp, full_stoich)

    # Stage 5 Wave 1 edge cases: high-molecularity reaction (>5) and 0 active cycles
    ir_base = build_minimal_swimmer_ir(name="wave1_edge_base", include_site_classes=True)
    neutral_ids = [
        s.id for s in ir_base.species if s.id < ir_base.signal_roles.site_first and s.valence == 0.0
    ]
    a_sp, b_sp = neutral_ids[0], neutral_ids[1]
    dmu_hm = 6.0 * (ir_base.species[b_sp].mu0 - ir_base.species[a_sp].mu0)
    rxn_hm = ReactionSpec(
        id=len(ir_base.reactions),
        name="high_mol_6to6",
        reactants=(a_sp,) * 6,
        products=(b_sp,) * 6,
        k_fwd=0.01,
        k_rev=0.01 * math.exp(dmu_hm),
        modifier=ModifierSpec(kind="mass_action"),
    )
    ir_hm = replace(
        ir_base,
        name="wave1_high_mol",
        reactions=ir_base.reactions + (rxn_hm,),
        inventory_matrix=None,
    )._rehash()
    hdr_hm = render_graph_header(ir_hm)
    assert "constexpr bool NS_HAS_HIGH_MOL = true;" in hdr_hm
    assert 6 in _parse_int_arr(hdr_hm, "c_ns_lhs_exp")
    assert 6 in _parse_int_arr(hdr_hm, "c_ns_rhs_exp")

    ir_zero_cyc = replace(
        ir_base,
        name="wave1_zero_cyc",
        cycles=tuple(replace(c, active=False, capacity=0.0) for c in ir_base.cycles),
        capacity=np.zeros_like(ir_base.capacity),
    )._rehash()
    hdr_zc = render_graph_header(ir_zero_cyc)
    assert "constexpr int N_ACTIVE_CYCLES = 0;" in hdr_zc
    assert "[[maybe_unused]] __device__ const double c_cyc_drive0[1] = {0.0};" in hdr_zc
    assert "[[maybe_unused]] __device__ const int32_t c_cyc_in_off[1] = {0};" in hdr_zc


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

    # Finding 1 Repro 1: 2-cell batch with 1 pJ fault in cell 2; dropping row 2 of final_view
    # (or any sibling array) MUST fail closed with ValueError, never broadcast row 0 to pass!
    fv2 = np.repeat(final_view, 2, axis=0)
    fv2[1, VIEW_ROW["body_heat_pJ"]] = 1.0
    fx2 = np.repeat(seed_x[None, :], 2, axis=0)
    fd2 = np.repeat(seed_delta[None, :], 2, axis=0)
    ext2 = np.zeros((2, ir.n_reactions), dtype=np.float64)
    cyc2 = np.zeros((2, ir.n_cycles), dtype=np.float64)

    res_full2 = ir.audit_batch(
        seed_x, seed_delta, fv2, fd2, fx2, ext2, final_cycles=cyc2, mode="study", view_row=VIEW_ROW
    )
    assert not res_full2.passed and res_full2.max_world_pJ == pytest.approx(1.0)

    with pytest.raises(ValueError, match="final_view"):
        ir.audit_batch(
            seed_x, seed_delta, fv2[:1], fd2, fx2, ext2, final_cycles=cyc2,
            mode="study", view_row=VIEW_ROW,
        )
    with pytest.raises(ValueError, match="final_delta"):
        ir.audit_batch(
            seed_x, seed_delta, fv2, fd2[:1], fx2, ext2, final_cycles=cyc2,
            mode="study", view_row=VIEW_ROW,
        )
    with pytest.raises(ValueError, match="final_extents"):
        ir.audit_batch(
            seed_x, seed_delta, fv2, fd2, fx2, ext2[:1], final_cycles=cyc2,
            mode="study", view_row=VIEW_ROW,
        )
    with pytest.raises(ValueError, match="final_cycles"):
        ir.audit_batch(
            seed_x, seed_delta, fv2, fd2, fx2, ext2, final_cycles=cyc2[:1],
            mode="study", view_row=VIEW_ROW,
        )
    with pytest.raises(ValueError, match="out of bounds"):
        ir.audit_batch(
            seed_x, seed_delta, fv2[:, :5], fd2, fx2, ext2, final_cycles=cyc2,
            mode="study", view_row=VIEW_ROW,
        )
    with pytest.raises(ValueError, match="final_x"):
        ir.audit_batch(
            seed_x, seed_delta, fv2[:0], fd2[:0], fx2[:0], ext2[:0], final_cycles=cyc2[:0],
            mode="study", view_row=VIEW_ROW,
        )
    with pytest.raises(ValueError, match="final_view"):
        ir.verify_planted_fault(
            seed_x, seed_delta, fv2[:1], fd2, fx2, ext2, final_cycles=cyc2, view_row=VIEW_ROW
        )

    # Finding 1 Repro 2: nonfinite minimum_energy_ratio (NaN/+inf) and negative/zero minima
    # MUST fail closed directly inside passed!
    for bad_er in (math.nan, math.inf, -math.inf, 0.0, -1.0):
        fv_bad_er = np.repeat(final_view, 2, axis=0)
        fv_bad_er[1, VIEW_ROW["minimum_energy_ratio"]] = bad_er
        r_er = ir.audit_batch(
            seed_x, seed_delta, fv_bad_er, fd2, fx2, ext2, final_cycles=cyc2,
            mode="study", view_row=VIEW_ROW,
        )
        assert not r_er.passed

    for bad_bio in (-0.5, 0.0, math.nan, math.inf):
        fv_bad_bio = final_view.copy()
        fv_bad_bio[0, VIEW_ROW["minimum_biochemical_uM"]] = bad_bio
        r_bio = ir.audit_batch(
            seed_x, seed_delta, fv_bad_bio, seed_delta[None, :], seed_x[None, :],
            extents, final_cycles=cycles, mode="study", view_row=VIEW_ROW,
        )
        assert not r_bio.passed

    fv_bad_pool = final_view.copy()
    fv_bad_pool[0, VIEW_ROW["minimum_pool_mM"]] = -0.1
    assert not ir.audit_batch(
        seed_x, seed_delta, fv_bad_pool, seed_delta[None, :], seed_x[None, :],
        extents, final_cycles=cycles, mode="study", view_row=VIEW_ROW,
    ).passed

    # NB3.5: +inf in final_x returns passed=False cleanly without RuntimeWarning
    fx_inf = seed_x[None, :].copy()
    fx_inf[0, 0] = math.inf
    r_inf = ir.audit_batch(
        seed_x, seed_delta, final_view, seed_delta[None, :], fx_inf,
        extents, final_cycles=cycles, mode="study", view_row=VIEW_ROW,
    )
    assert not r_inf.passed


def _make_hook_a_ir(
    base_ir: FusedGraphIR,
    *,
    bins: int = 4,
    degree: int = 3,
    domain_min: float = 0.0,
    bin_step: float = 0.25,
    fallback_mode: int = int(CoupledActivityFallbackMode.FAIL_CLOSED),
    ion_mode: int = int(IonReadoutMode.SPLIT_BOUND_FRACTION),
    elec_weight: float = 0.7,
    bound_weight: float = -0.3,
    coeff_shift: float = 0.0,
) -> FusedGraphIR:
    orig_cnts = tuple(base_ir.signaling.class_site_counts)
    if len(orig_cnts) == 2:
        cnts3 = (orig_cnts[0], orig_cnts[1], 0)
        ct_arr = np.array(
            [base_ir.signaling.chain_totals[0], base_ir.signaling.chain_totals[1], 1.0],
            dtype=np.float64,
        )
    else:
        cnts3 = (0, 0, 0)
        ct_arr = np.ones(3, dtype=np.float64)
    sig3 = replace(
        base_ir.signaling,
        class_names=("cls0", "cls1", "cls2"),
        class_site_counts=cnts3,
        setpoint=np.array([0.5, 0.5, 0.5], dtype=np.float64),
        abundance=np.array([0.4, 0.35, 0.25], dtype=np.float64),
        mixture=np.eye(3, dtype=np.float64),
        chain_totals=ct_arr,
        budget=np.ones((3, 2), dtype=np.float64),
        half_sat=np.ones((3, 2), dtype=np.float64),
        ion_readout_mode=int(ion_mode),
        ion_readout_elec_ref=0.5,
        ion_readout_bound_ref=0.5,
        ion_readout_elec_weight=float(elec_weight),
        ion_readout_bound_weight=float(bound_weight),
    )
    sr3 = replace(
        base_ir.signal_roles,
        pmf_team_class=2,
        proton_bound_idx=0,
        proton_free_idx=1,
    )
    n_terms = math.comb(degree + 3, 3)
    coeffs = np.zeros((bins, bins, bins, 3, n_terms), dtype=np.float64)
    # Represent exact linear polynomial a_c(p) = clip_safe(0.2 + 0.6 * p_c + coeff_shift)
    # Monomial order: (0,0,0)=0, (0,0,1)=1 (w), (0,1,0)=degree+1 (v), (1,0,0)=comb(degree+2,2) (u)
    idx_w = 1
    idx_v = degree + 1
    idx_u = math.comb(degree + 2, 2)
    half = 0.5 * bin_step
    for ix in range(bins):
        cx = domain_min + ix * bin_step + half
        for iy in range(bins):
            cy = domain_min + iy * bin_step + half
            for iz in range(bins):
                cz = domain_min + iz * bin_step + half
                coeffs[ix, iy, iz, 0, 0] = 0.2 + 0.6 * cx + coeff_shift
                coeffs[ix, iy, iz, 0, idx_u] = 0.6 * half
                coeffs[ix, iy, iz, 1, 0] = 0.2 + 0.6 * cy + coeff_shift
                coeffs[ix, iy, iz, 1, idx_v] = 0.6 * half
                coeffs[ix, iy, iz, 2, 0] = 0.2 + 0.6 * cz + coeff_shift
                coeffs[ix, iy, iz, 2, idx_w] = 0.6 * half
    cw = (
        np.array([0.4, 0.35, 0.25], dtype=np.float64)
        if fallback_mode
        in (
            int(CoupledActivityFallbackMode.ANALYTIC_PAIR),
            int(CoupledActivityFallbackMode.EXACT_CONTACT_PATCH),
        )
        else None
    )
    lut = CoupledActivityLutSpec(
        bins=bins,
        degree=degree,
        domain_min=domain_min,
        bin_step=bin_step,
        coord_offset=half,
        coord_scale=half,
        coeffs=coeffs,
        fallback_mode=fallback_mode,
        patch_size=3
        if fallback_mode == int(CoupledActivityFallbackMode.EXACT_CONTACT_PATCH)
        else 0,
        correlation_rho=0.25 if cw is not None else 0.0,
        class_weights=cw,
    )
    return replace(base_ir, signaling=sig3, signal_roles=sr3, coupled_activity_lut=lut)._rehash()


def _make_hook_b_ir(base_ir: FusedGraphIR, *, viscoelastic: bool = False) -> FusedGraphIR:
    R = np.zeros((32, 5, 5), dtype=np.float64)
    body = np.zeros((32, 2, 5), dtype=np.float64)
    link = np.zeros((32, 5), dtype=np.float64)
    ratio = np.full(32, 0.5, dtype=np.float64)
    for m in range(32):
        R[m] = np.eye(5) * 0.08 + 0.004 * np.ones((5, 5))
        body[m, 0] = 0.025
        body[m, 1] = -0.004
        for s in range(5):
            link[m, s] = 0.015 if ((m >> s) & 1) else -0.015
    ang = np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False)
    axes = np.column_stack([np.cos(ang), np.sin(ang)]).astype(np.float64)
    drag = np.array([1.2, 0.8], dtype=np.float64)
    piv = StokesPivotSpec(
        resistance_matrix=R,
        body_velocity_map=body,
        pivot_link=link,
        pivot_ratio=ratio,
        shaft_axes=axes,
        pivot_drag=drag,
        viscoelastic_tau_s=0.05 if viscoelastic else 0.0,
        viscoelastic_stiffness=2.5 if viscoelastic else 0.0,
    )
    return replace(base_ir, stokes_pivot=piv)._rehash()


def _make_hook_c_ir(
    base_ir: FusedGraphIR,
    *,
    omitted_site_pair_rxn_ids: tuple[int, ...] = (),
) -> FusedGraphIR:
    # Build discrete jump channels aligned with the IR's exact molecule quantum
    # (1000.0 / capacitor.ions) and exact detailed balance across all non-omitted pairs.
    n_classes = len(base_ir.signaling.setpoint)
    q_uM = 1000.0 / float(base_ir.capacitor.ions)
    if base_ir.n_pairs > 0 and base_ir.signal_roles.site_first >= 0:
        sr = base_ir.signal_roles
        om_set = set(omitted_site_pair_rxn_ids)
        sp_to_slot: dict[int, int] = {}
        sp_list: list[int] = []
        cp_list: list[int] = []

        def _reg_sp(gidx: int) -> int:
            if gidx not in sp_to_slot:
                sp_to_slot[gidx] = len(sp_list)
                sp_list.append(gidx)
                cp_list.append(max(1, int(math.floor(base_ir.signal0[gidx] / q_uM)) - 1))
            return sp_to_slot[gidx]

        src_l: list[int] = []
        dst_l: list[int] = []
        cin_l: list[int] = []
        cout_l: list[int] = []
        rc_l: list[float] = []
        tcls_l: list[int] = []
        dir_l: list[int] = []
        rev_l: list[int] = []
        prid_l: list[int] = []
        psgn_l: list[int] = []
        grp_l: list[int] = []

        for p_idx in range(base_ir.n_pairs):
            rid_w = sr.write_first + 2 * p_idx
            rid_e = rid_w + 1
            rx_w = base_ir.reactions[rid_w]
            rx_e = base_ir.reactions[rid_e]
            cls_w = int(rx_w.modifier.team_class)
            cls_e = int(rx_e.modifier.team_class)
            if rid_w not in om_set:
                lo_slot = _reg_sp(int(rx_w.reactants[0]))
                hi_slot = _reg_sp(int(rx_w.products[0]))
                don_sp = int(rx_w.reactants[1])
                byp_sp = int(rx_w.products[1])
                acc_w = float(base_ir.signaling.site_access[2 * p_idx])
                # Write forward & reverse
                src_l.extend((lo_slot, hi_slot))
                dst_l.extend((hi_slot, lo_slot))
                cin_l.extend((don_sp, byp_sp))
                cout_l.extend((byp_sp, don_sp))
                rc_l.extend((acc_w * rx_w.k_fwd / q_uM, acc_w * rx_w.k_rev / q_uM))
                tcls_l.extend((cls_w, cls_w))
                dir_l.extend((0, 0))
                rev_l.extend((0, 1))
                prid_l.extend((rid_w, rid_w))
                psgn_l.extend((1, -1))
                grp_l.extend((cls_w, cls_w))
            if rid_e not in om_set:
                hi_slot = _reg_sp(int(rx_e.reactants[0]))
                lo_slot = _reg_sp(int(rx_e.products[0]))
                ecs_sp = int(rx_e.reactants[1])
                epr_sp = int(rx_e.products[1])
                acc_e = float(base_ir.signaling.site_access[2 * p_idx + 1])
                # Erase forward & reverse
                src_l.extend((hi_slot, lo_slot))
                dst_l.extend((lo_slot, hi_slot))
                cin_l.extend((ecs_sp, epr_sp))
                cout_l.extend((epr_sp, ecs_sp))
                rc_l.extend((acc_e * rx_e.k_fwd / q_uM, acc_e * rx_e.k_rev / q_uM))
                tcls_l.extend((cls_e, cls_e))
                dir_l.extend((1, 1))
                rev_l.extend((0, 1))
                prid_l.extend((rid_e, rid_e))
                psgn_l.extend((1, -1))
                grp_l.extend((cls_e, cls_e))

        n_grp = max(1, max(grp_l) + 1)
        dj = DiscreteJumpSpec(
            species_indices=np.array(sp_list, dtype=np.int32),
            initial_copies=np.array(cp_list, dtype=np.int32),
            molecule_quantum_uM=q_uM,
            src_species=np.array(src_l, dtype=np.int32),
            dst_species=np.array(dst_l, dtype=np.int32),
            cofactor_in=np.array(cin_l, dtype=np.int32),
            cofactor_out=np.array(cout_l, dtype=np.int32),
            rate_const=np.array(rc_l, dtype=np.float64),
            team_class=np.array(tcls_l, dtype=np.int32),
            direction=np.array(dir_l, dtype=np.int8),
            is_reverse=np.array(rev_l, dtype=np.int8),
            parent_rxn_id=np.array(prid_l, dtype=np.int32),
            parent_rxn_sign=np.array(psgn_l, dtype=np.int8),
            channel_group=np.array(grp_l, dtype=np.int32),
            n_activity_groups=n_grp,
            group_team_class=np.arange(n_grp, dtype=np.int32),
            group_shift_delta=np.zeros((n_grp, n_classes), dtype=np.float64),
            replaces_continuous_site_pairs=True,
            omitted_site_pair_rxn_ids=omitted_site_pair_rxn_ids,
        )
    else:
        rx0 = base_ir.reactions[0]
        sp0 = int(rx0.reactants[0])
        sp1 = int(rx0.products[0])
        cin0 = int(rx0.reactants[1]) if len(rx0.reactants) > 1 else -1
        cout0 = int(rx0.products[1]) if len(rx0.products) > 1 else -1
        cp0 = max(1, int(math.floor(base_ir.signal0[sp0] / q_uM)) - 1)
        cp1 = max(1, int(math.floor(base_ir.signal0[sp1] / q_uM)) - 1)
        k_fwd = float(rx0.k_fwd)
        k_rev = float(rx0.k_rev)
        dj = DiscreteJumpSpec(
            species_indices=np.array([sp0, sp1], dtype=np.int32),
            initial_copies=np.array([cp0, cp1], dtype=np.int32),
            molecule_quantum_uM=q_uM,
            src_species=np.array([0, 1], dtype=np.int32),
            dst_species=np.array([1, 0], dtype=np.int32),
            cofactor_in=np.array([cin0, cout0], dtype=np.int32),
            cofactor_out=np.array([cout0, cin0], dtype=np.int32),
            rate_const=np.array([k_fwd / q_uM, k_rev / q_uM], dtype=np.float64),
            team_class=np.array([0, 0], dtype=np.int32),
            direction=np.array([0, 0], dtype=np.int8),
            is_reverse=np.array([0, 1], dtype=np.int8),
            parent_rxn_id=np.array([0, 0], dtype=np.int32),
            parent_rxn_sign=np.array([1, -1], dtype=np.int8),
            channel_group=np.array([0, 0], dtype=np.int32),
            n_activity_groups=1,
            group_team_class=np.array([0], dtype=np.int32),
            group_shift_delta=np.zeros((1, n_classes), dtype=np.float64),
            replaces_continuous_site_pairs=True,
        )
    return replace(base_ir, discrete_jumps=dj)._rehash()


def test_hooks_a_b_c_spec_verify_sidecar_codegen_and_audit(tmp_path: Path) -> None:
    base = build_minimal_swimmer_ir(include_site_classes=True)
    base_no_sites = build_minimal_swimmer_ir(include_site_classes=False)
    ir_a = _make_hook_a_ir(base_no_sites)
    ir_b_rigid = _make_hook_b_ir(base, viscoelastic=False)
    ir_b_visco = _make_hook_b_ir(base, viscoelastic=True)
    ir_c = _make_hook_c_ir(base)
    ir_abc = _make_hook_c_ir(_make_hook_b_ir(_make_hook_a_ir(base), viscoelastic=True))

    for label, ir_cand in (
        ("A", ir_a),
        ("B_rigid", ir_b_rigid),
        ("B_visco", ir_b_visco),
        ("C", ir_c),
        ("ABC", ir_abc),
    ):
        rep = ir_cand.verify()
        assert rep.ok, f"Hook {label} verify failed: {rep.errors}"

    # Refusals on malformed Hook A, B, C specs
    bad_ion = replace(
        base_no_sites,
        signaling=replace(base_no_sites.signaling, ion_readout_mode=9),
    )
    assert not bad_ion.verify().ok

    bad_lut_no_coeffs = replace(
        ir_a,
        coupled_activity_lut=replace(
            ir_a.coupled_activity_lut,  # type: ignore[arg-type]
            coeffs=None,
            coeffs_sha256="",
            fallback_mode=int(CoupledActivityFallbackMode.FAIL_CLOSED),
        ),
    )
    assert not bad_lut_no_coeffs.verify().ok

    bad_lut_sha = replace(
        ir_a,
        coupled_activity_lut=replace(
            ir_a.coupled_activity_lut,  # type: ignore[arg-type]
            coeffs_sha256="0" * 64,
        ),
    )
    assert not bad_lut_sha.verify().ok

    bad_R = ir_b_rigid.stokes_pivot.resistance_matrix.copy()  # type: ignore[union-attr]
    bad_R[0] = -np.eye(5)
    bad_piv = replace(
        ir_b_rigid,
        stokes_pivot=replace(ir_b_rigid.stokes_pivot, resistance_matrix=bad_R),  # type: ignore[arg-type]
    )
    assert not bad_piv.verify().ok

    bad_visco = replace(
        ir_b_rigid,
        stokes_pivot=replace(
            ir_b_rigid.stokes_pivot,  # type: ignore[arg-type]
            viscoelastic_tau_s=0.05,
            viscoelastic_stiffness=0.0,
        ),
    )
    assert not bad_visco.verify().ok

    bad_dj = replace(
        ir_c,
        discrete_jumps=replace(
            ir_c.discrete_jumps,  # type: ignore[arg-type]
            initial_copies=np.full(
                ir_c.discrete_jumps.n_jump_species,  # type: ignore[union-attr]
                -1,
                dtype=np.int32,
            ),
        ),
    )
    assert not bad_dj.verify().ok

    # Blocker 4 refusals: replaces_continuous_site_pairs=False and non-site continuous overlap
    bad_dj_no_replace = replace(
        ir_c,
        discrete_jumps=replace(
            ir_c.discrete_jumps,  # type: ignore[arg-type]
            replaces_continuous_site_pairs=False,
        ),
    )
    assert not bad_dj_no_replace.verify().ok
    bad_dj_overlap = _make_hook_c_ir(base_no_sites)
    assert not bad_dj_overlap.verify().ok

    # Blocker 5a refusal: catalyst cofactor (cofactor_in == cofactor_out >= 0)
    cat_cin = ir_c.discrete_jumps.cofactor_in.copy()  # type: ignore[union-attr]
    cat_cout = ir_c.discrete_jumps.cofactor_out.copy()  # type: ignore[union-attr]
    cat_cout[0] = cat_cin[0]
    bad_dj_cat = replace(
        ir_c,
        discrete_jumps=replace(
            ir_c.discrete_jumps,  # type: ignore[arg-type]
            cofactor_in=cat_cin,
            cofactor_out=cat_cout,
        ),
    )
    rep_cat = bad_dj_cat.verify()
    assert not rep_cat.ok and any("catalyst" in err for err in rep_cat.errors)

    # JSON + .npy sidecar round-trip and tamper refusal
    json_path = tmp_path / "hook_abc.json"
    ir_abc.export_json(json_path, save_external_tables=True)
    reloaded = FusedGraphIR.load_json(json_path)
    assert reloaded.verify().ok
    assert reloaded.sha256 == ir_abc.sha256
    assert reloaded.coupled_activity_lut is not None and ir_abc.coupled_activity_lut is not None
    assert reloaded.coupled_activity_lut.coeffs_sha256 == ir_abc.coupled_activity_lut.coeffs_sha256
    assert np.array_equal(reloaded.coupled_activity_lut.coeffs, ir_abc.coupled_activity_lut.coeffs)
    assert reloaded.stokes_pivot is not None and ir_abc.stokes_pivot is not None
    assert np.array_equal(
        reloaded.stokes_pivot.resistance_matrix, ir_abc.stokes_pivot.resistance_matrix
    )
    assert reloaded.discrete_jumps is not None and ir_abc.discrete_jumps is not None
    assert np.array_equal(reloaded.discrete_jumps.rate_const, ir_abc.discrete_jumps.rate_const)

    # Tampering sidecar .npy bytes fails closed on load_json()
    sidecar_files = list(tmp_path.glob("*.npy"))
    assert sidecar_files, "Expected external .npy sidecar for Hook A LUT coeffs"
    arr_tamper = np.load(sidecar_files[0])
    arr_tamper.flat[0] += 1.0
    np.save(sidecar_files[0], arr_tamper)
    with pytest.raises(ValueError, match="SHA-256"):
        FusedGraphIR.load_json(json_path)

    # Codegen checks: disabled vs enabled, zero raw LUT text, cache stability, <= 52 KiB guard
    hdr_base = render_graph_header(base)
    assert "constexpr int HAS_COUPLED_LUT = 0;" in hdr_base
    assert "constexpr int HAS_STOKES_PIVOT = 0;" in hdr_base
    assert "constexpr int HAS_DISCRETE_JUMPS = 0;" in hdr_base
    assert "constexpr int ION_READOUT_MODE = 0;" in hdr_base

    ir_a_shifted = _make_hook_a_ir(base_no_sites, coeff_shift=0.05)
    assert ir_a_shifted.sha256 != ir_a.sha256
    hdr_a1 = render_graph_header(ir_a)
    hdr_a2 = render_graph_header(ir_a_shifted)
    assert "constexpr int HAS_COUPLED_LUT = 1;" in hdr_a1
    assert "constexpr int ION_READOUT_MODE = 1;" in hdr_a1
    assert "c_lut_coeffs" not in hdr_a1
    # Mutating ONLY lut.coeffs values yields byte-identical header body -> zero NVCC recompile!
    assert _build_cache_header_bytes(hdr_a1) == _build_cache_header_bytes(hdr_a2)

    hdr_b = render_graph_header(ir_b_visco)
    assert "constexpr int HAS_STOKES_PIVOT = 1;" in hdr_b
    assert "c_pivot_R[32][5][5]" in hdr_b
    assert "c_grouped[1]" in hdr_b

    hdr_c = render_graph_header(ir_c)
    assert "constexpr int HAS_DISCRETE_JUMPS = 1;" in hdr_c
    assert "constexpr int JUMP_REPLACES_SITE_PAIRS = 1;" in hdr_c
    assert "c_pair_lo[1]" in hdr_c and "c_pat_pair[1][1]" in hdr_c

    hdr_abc = render_graph_header(ir_abc)
    m_cb = re.search(r"total_constant_bytes=(\d+)", hdr_abc)
    assert m_cb is not None and int(m_cb.group(1)) <= MAX_CONSTANT_BYTES

    # Constant-memory budget refusal (> 52 KiB) using a valid non-overlapping site-pair Hook C IR
    huge_grp = 3600
    assert ir_c.discrete_jumps is not None
    g_cls = np.zeros(huge_grp, dtype=np.int32)
    for g_i in range(ir_c.discrete_jumps.n_activity_groups):
        g_cls[g_i] = ir_c.discrete_jumps.group_team_class[g_i]
    dj_huge = replace(
        ir_c.discrete_jumps,
        n_activity_groups=huge_grp,
        group_team_class=g_cls,
        group_shift_delta=np.zeros((huge_grp, base.n_classes), dtype=np.float64),
    )
    ir_huge = replace(base, discrete_jumps=dj_huge)._rehash()
    assert ir_huge.verify().ok, ir_huge.verify().errors
    with pytest.raises(ValueError, match="52 KiB"):
        render_graph_header(ir_huge)

    # plan_l2_batch_chunk accounts for Hook A LUT bytes and Hook C per-cell SoA bytes
    p0 = plan_l2_batch_chunk(
        base.n_internal, base.n_ports, base.n_pools, base.n_cycles,
        base.n_reactions, base.n_shafts, 64,
    )
    p_ac = plan_l2_batch_chunk(
        base.n_internal, base.n_ports, base.n_pools, base.n_cycles,
        base.n_reactions, base.n_shafts, 64,
        coupled_lut_bytes=54_743_040,
        n_jump_channels=768,
        n_jump_species=80,
        max_jump_log=128,
        has_stokes_pivot=True,
    )
    assert p_ac.vram_bytes_per_cell > p0.vram_bytes_per_cell + 12 * (768 + 80)

    # Extended Hook B viz channels -20..-23 & unified error decoder
    _, ch_names, col_ids, _ = resolve_viz_channel_layout(
        RecordingPolicy(
            tier="viz",
            viz_channels=(
                "x", "pivot_shape0", "pivot_shape1", "elastic_storage_pJ", "hinge_heat_pJ",
            ),
        ),
        n_shafts=5,
        n_frames=80,
    )
    assert ch_names == ("x", "pivot_shape0", "pivot_shape1", "elastic_storage_pJ", "hinge_heat_pJ")
    assert col_ids[1:].tolist() == [-20, -21, -22, -23]
    for code in (
        ERR_LUT_OUT_OF_DOMAIN,
        ERR_PIVOT_SOLVE_FAILED,
        ERR_JUMP_STEP_FAILED,
        ERR_THINNED_TIME_NONMONOTONIC,
        ERR_SUPPORT_BOUND_VIOLATION,
        ERR_DIRECTION_TAPE_INVALID,
        HOST_ERR_DIRECTION_TAPE_LENGTH,
        HOST_ERR_SMEM_EXCEEDED,
        HOST_ERR_DEVICE_TABLE_MISSING,
    ):
        assert "Unknown" not in decode_cuda_error(code)

    # Hook B audit_batch mechanical power closure pass, planted fault refusal, and unmeasured flag
    sx = ir_b_visco.signal0.copy()
    sd = ir_b_visco.start_delta.copy()
    fv = np.zeros((1, len(VIEW_ROW)), dtype=np.float64)
    fv[0, VIEW_ROW["voltage_mV"]] = ir_b_visco.capacitor.v0 * 1000.0
    fv[0, VIEW_ROW["minimum_energy_ratio"]] = 5.0
    fv[0, VIEW_ROW["minimum_biochemical_uM"]] = float(np.min(sx))
    fv[0, VIEW_ROW["shaft_work_pJ"]] = 1.5
    fv[0, VIEW_ROW["fluid_heat_pJ"]] = 1.0
    fv[0, VIEW_ROW["body_heat_pJ"]] = -1.5
    fv[0, VIEW_ROW["bath_pJ"]] = 0.0  # balances world energy (shaft_work - bath == 0)

    ok_mech = ir_b_visco.audit_batch(
        sx, sd, fv, sd[None, :], sx[None, :], None,
        mode="quick", view_row=VIEW_ROW,
        hinge_heat_pJ=np.array([0.3]),
        elastic_storage_pJ=np.array([0.2]),
    )
    assert ok_mech.passed and ok_mech.max_mechanical_work_pJ == pytest.approx(0.0, abs=1e-15)

    bad_mech = ir_b_visco.audit_batch(
        sx, sd, fv, sd[None, :], sx[None, :], None,
        mode="quick", view_row=VIEW_ROW,
        hinge_heat_pJ=np.array([0.3 + 1e-6]),
        elastic_storage_pJ=np.array([0.2]),
    )
    assert not bad_mech.passed and bad_mech.max_mechanical_work_pJ >= 1e-6 - 1e-15

    unmeas_mech = ir_b_visco.audit_batch(
        sx, sd, fv, sd[None, :], sx[None, :], None,
        mode="quick", view_row=VIEW_ROW,
    )
    assert unmeas_mech.max_mechanical_work_pJ is None
    assert "mechanical_work_pJ" in unmeas_mech.unmeasured_checks

    # Blocker 3: strict initial_tangents orthonormality & pre-launch MultiGpuFusedEngine refusals
    import cells.execution.cuda_fused.engine as _eng_mod

    class _MinFn:
        def __init__(self, fn) -> None:
            self._fn = fn
            self.argtypes: list[object] = []
            self.restype: object = None

        def __call__(self, *args):
            return self._fn(*args)

    upload_calls: list[int] = []
    launch_calls: list[int] = []

    class _MinDll:
        def __init__(self) -> None:
            def _info(_dev, sm_maj, sm_min, sm_cnt, l2_b, mem_b, optin_b) -> int:
                sm_maj._obj.value, sm_min._obj.value, sm_cnt._obj.value = 8, 9, 16
                l2_b._obj.value, mem_b._obj.value, optin_b._obj.value = 6 << 20, 8 << 30, 101376
                return 0

            def _up(dev, _p, _n, out_p) -> int:
                upload_calls.append(int(dev))
                out_p._obj.value = 0x2000 + int(dev)
                return 0

            def _run(dev, *_args) -> int:
                launch_calls.append(int(dev))
                return 0

            self.cells_cf_get_device_count = _MinFn(lambda: 2)
            self.cells_cf_get_warp_smem_bytes = _MinFn(lambda: 7264)
            self.cells_cf_get_warp_occupancy = _MinFn(lambda *a: 8)
            self.cells_cf_get_device_info = _MinFn(_info)
            self.cells_cf_generate_tapes = _MinFn(lambda *a: 0)
            self.cells_cf_upload_readonly_f64 = _MinFn(_up)
            self.cells_cf_free_readonly = _MinFn(lambda *a: 0)
            self.cells_cf_probe_coupled_lut = _MinFn(lambda *a: 0)
            self.cells_cf_probe_stokes_pivot = _MinFn(lambda *a: 0)
            self.cells_cf_probe_refresh_queue = _MinFn(lambda *a: 0)
            self.cells_cf_probe_switch_rings = _MinFn(lambda *a: 0)
            self.cells_cf_eval_rhs_batch = _MinFn(lambda *a: 0)
            self.cells_cf_run_trajectories_batch = _MinFn(_run)
            self.cells_cf_session_open = _MinFn(lambda *a: 0)
            self.cells_cf_session_step = _MinFn(lambda *a: 0)
            self.cells_cf_session_step_prescribed = _MinFn(lambda *a: 0)
            self.cells_cf_session_step_device_ptrs = _MinFn(lambda *a: 0)
            self.cells_cf_session_finish = _MinFn(lambda *a: 0)
            self.cells_cf_session_close = _MinFn(lambda *a: 0)

    fake_tc = type("_FakeTc", (), {"arch_profile": arch_profile_for("sm_89")})()
    k4 = [11, 22, 33, 44]
    h_philox = philox_initial_headings(k4)
    # Build exact orthonormal tangents perpendicular to h_philox
    t_orth = np.cross(h_philox, np.array([[0.0, 0.0, 1.0]]))
    t_orth /= np.linalg.norm(t_orth, axis=1, keepdims=True)
    t_non_unit = 5.0 * t_orth
    t_45deg = h_philox + t_orth
    t_45deg /= np.linalg.norm(t_45deg, axis=1, keepdims=True)
    pre_tapes = generate_tapes_philox_cpu(k4, 0.0125)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            FusedCudaEngine,
            "_build",
            lambda self: (Path("fake.so"), 0.0, "fakeid", PtxasDiagnostics("", ())),
        )
        mp.setattr(_eng_mod.ct, "CDLL", lambda path: _MinDll())

        # Single-GPU Hook B engine refuses non-unit, 45-deg, and collinear on-GPU Philox tangents
        eng_b_mock = FusedCudaEngine(ir_b_visco, toolchain=fake_tc)
        for bad_t, ptapes in (
            (t_non_unit, pre_tapes),
            (t_45deg, pre_tapes),
            (h_philox, None),
        ):
            with pytest.raises(ValueError, match="initial_tangents"):
                eng_b_mock.run_trajectories(
                    keys=k4, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                    seconds=0.0125, tier="endpoint", precomputed_tapes=ptapes,
                    initial_tangents=bad_t,
                )
        eng_b_mock.close()
        with pytest.raises(CudaExecutionError, match="closed"):
            eng_b_mock.probe_stokes_pivot(np.array([0], dtype=np.int32), [6.0], [1e-4])
        with pytest.raises(CudaExecutionError, match="closed"):
            eng_b_mock.probe_refresh_queue(4, 123)
        with pytest.raises(CudaExecutionError, match="closed"):
            eng_b_mock.probe_switch_rings([0], [0], [0], [1], [0.5])

        # Multi-GPU engine refuses stokes_pivot=None BEFORE pre-warming Hook A tables or threads
        multi_a_mock = MultiGpuFusedEngine(ir_a, devices=(0, 1), toolchain=fake_tc)
        upload_calls.clear()
        with pytest.raises(ValueError, match="stokes_pivot"):
            multi_a_mock.run_trajectories(
                keys=k4, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                seconds=0.0125, tier="endpoint", initial_tangents=t_orth,
            )
        assert upload_calls == [] and launch_calls == []
        multi_a_mock.close()

        # Multi-GPU Hook B engine refuses non-unit & non-orthogonal tangents before launching shards
        multi_b_mock = MultiGpuFusedEngine(ir_b_visco, devices=(0, 1), toolchain=fake_tc)
        for bad_t, ptapes in ((t_non_unit, pre_tapes), (t_45deg, pre_tapes), (h_philox, None)):
            with pytest.raises(ValueError, match="initial_tangents"):
                multi_b_mock.run_trajectories(
                    keys=k4, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                    seconds=0.0125, tier="endpoint", precomputed_tapes=ptapes,
                    initial_tangents=bad_t,
                )
        assert launch_calls == []
        multi_b_mock.close()


def test_hooks_a_b_c_cpu_reference_primitives() -> None:
    base_no_sites = build_minimal_swimmer_ir(include_site_classes=False)
    ir_a = _make_hook_a_ir(
        base_no_sites, fallback_mode=int(CoupledActivityFallbackMode.FAIL_CLOSED)
    )
    assert ir_a.coupled_activity_lut is not None and ir_a.coupled_activity_lut.coeffs is not None

    # Hook A: 3D Horner exactness + split ion readout + analytic & contact-patch fallbacks
    rng = np.random.default_rng(7)
    for _ in range(10):
        p = rng.uniform(0.01, 0.99, size=3)
        a_lut = eval_coupled_activity_lut(p, ir_a.coupled_activity_lut)
        assert np.allclose(a_lut, 0.2 + 0.6 * p, rtol=0.0, atol=1e-14)
    with pytest.raises(ValueError):
        eval_coupled_activity_lut(np.array([-0.1, 0.5, 0.5]), ir_a.coupled_activity_lut)

    c_poly = rng.uniform(-1.0, 1.0, size=math.comb(3 + 3, 3))
    u, v, w = 0.2, -0.3, 0.4
    explicit = 0.0
    idx = 0
    for i in range(4):
        for j in range(4 - i):
            for k in range(4 - i - j):
                explicit += c_poly[idx] * (u**i) * (v**j) * (w**k)
                idx += 1
    assert eval_poly3d_horner(c_poly, 3, u, v, w) == pytest.approx(explicit, abs=1e-15)
    assert eval_split_ion_readout(0.6, 3.0, 1.0, 0.5, 0.5, 0.7, -0.3) == pytest.approx(
        0.7 * 0.1 - 0.3 * 0.25, abs=1e-15
    )

    ir_a_pair = _make_hook_a_ir(
        base_no_sites, fallback_mode=int(CoupledActivityFallbackMode.ANALYTIC_PAIR)
    )
    ir_a_patch = _make_hook_a_ir(
        base_no_sites, fallback_mode=int(CoupledActivityFallbackMode.EXACT_CONTACT_PATCH)
    )
    assert ir_a_pair.coupled_activity_lut is not None
    assert ir_a_patch.coupled_activity_lut is not None
    # Query at rho=0.25 with coeffs=None tests pure fallback paths
    lut_pair_only = replace(ir_a_pair.coupled_activity_lut, coeffs=None, coeffs_sha256="")
    lut_patch_only = replace(ir_a_patch.coupled_activity_lut, coeffs=None, coeffs_sha256="")
    a_pair = eval_coupled_activity_lut(np.array([0.3, 0.5, 0.7]), lut_pair_only)
    a_patch = eval_coupled_activity_lut(np.array([0.3, 0.5, 0.7]), lut_patch_only)
    assert np.all((a_pair > 0.0) & (a_pair < 1.0)) and np.all((a_patch > 0.0) & (a_patch < 1.0))

    # Hook B: 32-mask Cholesky Newton (rigid & viscoelastic), SO(3) Rodrigues, kick, quaternion
    ir_b_v = _make_hook_b_ir(base_no_sites, viscoelastic=True)
    assert ir_b_v.stokes_pivot is not None
    cap, mot = ir_b_v.capacitor, ir_b_v.motor
    for mask in range(32):
        active = [(mask >> s) & 1 for s in range(5)]
        pt = solve_stokes_pivot(
            ir_b_v.stokes_pivot,
            active,
            sum(active),
            drv=6.0,
            h_free_mM=1e-4,
            shape=np.array([0.02, -0.01]),
            attempt_s=mot.attempt_s,
            intermediate=mot.intermediate,
            pause_factor=mot.pause_factor,
            angle=mot.angle,
            ions=cap.ions,
            kb_pJ=cap.kb_pJ,
        )
        assert pt.max_residual < 1e-14
        x0 = np.zeros(3)
        h0 = np.array([1.0, 0.0, 0.0])
        t0 = np.array([0.0, 1.0, 0.0])
        sh0 = np.array([0.02, -0.01])
        x1, h1, t1, sh1, d_st, h_heat = stokes_pivot_travel(
            x0, h0, t0, sh0, pt, 0.002, ir_b_v.stokes_pivot, kb_pJ=cap.kb_pJ
        )
        assert abs(np.linalg.norm(h1) - 1.0) < 1e-14
        assert abs(np.linalg.norm(t1) - 1.0) < 1e-14
        assert abs(float(np.dot(h1, t1))) < 1e-14
        assert h_heat >= 0.0 and np.all(np.isfinite(x1)) and sh1.shape == (2,)
        # Exact exponential hinge work identity
        piv_v = ir_b_v.stokes_pivot
        k_eff = piv_v.viscoelastic_stiffness * float(piv_v.pivot_drag[1])
        phi_exp = -math.expm1(-0.002 / piv_v.viscoelastic_tau_s)
        expected_w = phi_exp * k_eff * float(np.dot(pt.shape_target, pt.shape_target - sh0))
        expected_w *= cap.kb_pJ
        assert (d_st + h_heat) == pytest.approx(expected_w, rel=1e-12, abs=1e-15)
        hk, tk = stokes_pivot_kick(h1, t1, dtheta=0.15, azimuth=1.2)
        assert abs(np.linalg.norm(hk) - 1.0) < 1e-14 and abs(float(np.dot(hk, tk))) < 1e-14
        q_xyzw = quaternions_from_heading_tangent(hk[None, :], tk[None, :])[0]
        assert abs(np.linalg.norm(q_xyzw) - 1.0) < 1e-14

    # Hook C: SplitMix64 determinism, discrete detailed balance, and CPU hybrid midpoint step
    u_a = splitmix64_u01(12345, 7, 3, 99)
    u_b = splitmix64_u01(12345, 7, 3, 99)
    assert u_a == u_b and 0.0 < u_a < 1.0

    ir_c = _make_hook_c_ir(build_minimal_swimmer_ir(include_site_classes=True))
    assert ir_c.verify().ok
    assert ir_c.discrete_jumps is not None
    dj = ir_c.discrete_jumps
    x0_c = ir_c.signal0.copy()
    p0_c = np.full(ir_c.n_ports, 100.0, dtype=np.float64)
    g_act = np.full(dj.n_activity_groups, 0.4, dtype=np.float64)
    wf = np.ones((ir_c.n_classes, 2), dtype=np.float64)
    r_fwd = eval_jump_channel_propensity(
        dj, 0, x0_c, p0_c, dj.initial_copies, g_act,
        workload_factor=wf, erase_enzyme_conc=1.0,
    )
    # After 1 forward jump, reverse propensity satisfies exact discrete detailed balance
    q = dj.molecule_quantum_uM
    x1_c = x0_c.copy()
    sp0, sp1 = int(dj.species_indices[0]), int(dj.species_indices[1])
    cin0, cout0 = int(dj.cofactor_in[0]), int(dj.cofactor_out[0])
    x1_c[sp0] -= q
    x1_c[sp1] += q
    if 0 <= cin0 < ir_c.n_internal:
        x1_c[cin0] -= q
    if 0 <= cout0 < ir_c.n_internal:
        x1_c[cout0] += q
    cp1 = dj.initial_copies.copy()
    cp1[0] -= 1
    cp1[1] += 1
    r_rev = eval_jump_channel_propensity(
        dj, 1, x1_c, p0_c, cp1, g_act,
        workload_factor=wf, erase_enzyme_conc=1.0,
    )
    assert r_fwd > 0.0 and r_rev > 0.0
    # Secant chemical potential diff for (sp0 + cin -> sp1 + cout) equals k_B T * ln(r_fwd / r_rev)
    def _secant_ml(z_hi: float, z_lo: float) -> float:
        return (z_hi * math.log(z_hi) - z_lo * math.log(z_lo)) / q - 1.0

    dG_kt = (ir_c.signal_mu[sp1] + _secant_ml(x1_c[sp1], x0_c[sp1])) - (
        ir_c.signal_mu[sp0] + _secant_ml(x0_c[sp0], x1_c[sp0])
    )
    if cin0 >= ir_c.n_internal:
        dG_kt -= ir_c.signal_mu[cin0] + math.log(p0_c[cin0 - ir_c.n_internal])
    elif cin0 >= 0:
        dG_kt -= ir_c.signal_mu[cin0] + _secant_ml(x0_c[cin0], x1_c[cin0])
    if cout0 >= ir_c.n_internal:
        dG_kt += ir_c.signal_mu[cout0] + math.log(p0_c[cout0 - ir_c.n_internal])
    elif cout0 >= 0:
        dG_kt += ir_c.signal_mu[cout0] + _secant_ml(x1_c[cout0], x0_c[cout0])
    assert math.log(r_fwd / r_rev) == pytest.approx(-dG_kt, rel=1e-12, abs=1e-12)

    # Single CPU hybrid step conserves total copy count sp0 + sp1 exactly
    res_step = step_hybrid_discrete_jump_cpu(
        dj,
        h_chem=0.005,
        t_start=0.0,
        x=x0_c.copy(),
        p_mid=p0_c,
        copies=dj.initial_copies.copy(),
        rem_conc=x0_c[dj.species_indices] - dj.initial_copies * dj.molecule_quantum_uM,
        remaining=np.full(dj.n_jump_channels, 0.05, dtype=np.float64),
        fired=np.zeros(dj.n_jump_channels, dtype=np.uint32),
        signal_mu=ir_c.signal_mu,
        port_external=ir_c.port_external,
        gibbs_scale=ir_c.capacitor.gibbs_scale,
        prng_key=77,
        eval_cont_rhs=lambda _x, _p: np.zeros(ir_c.n_internal + ir_c.n_ports, dtype=np.float64),
        eval_group_modifiers=lambda _x, _p: (g_act, wf, 1.0),
    )
    assert int(np.sum(res_step.copies)) == int(np.sum(dj.initial_copies))
    assert math.isfinite(res_step.disc_signal_pJ)

    # Sub-quantum internal continuous cofactor: (a) 0 < x_mid[cin] <= q yields 0 propensity cleanly;
    # (b) x_mid[cin] <= 0 or NaN fails closed; (c) firing when x[cin] <= q still fails closed (26).
    ch_int = next(
        e for e in range(dj.n_jump_channels) if 0 <= int(dj.cofactor_in[e]) < ir_c.n_internal
    )
    cin_int = int(dj.cofactor_in[ch_int])
    for sub_q_val in (0.5 * q, q):
        x_sub = x0_c.copy()
        x_sub[cin_int] = sub_q_val
        assert (
            eval_jump_channel_propensity(
                dj, ch_int, x_sub, p0_c, dj.initial_copies, g_act,
                workload_factor=wf, erase_enzyme_conc=1.0,
            )
            == 0.0
        )
    for bad_cof in (0.0, -1e-6, float("nan")):
        x_bad = x0_c.copy()
        x_bad[cin_int] = bad_cof
        with pytest.raises(ValueError, match=str(ERR_JUMP_STEP_FAILED)):
            eval_jump_channel_propensity(
                dj, ch_int, x_bad, p0_c, dj.initial_copies, g_act,
                workload_factor=wf, erase_enzyme_conc=1.0,
            )
    h_drain = 0.002
    x_fire = x0_c.copy()
    x_fire[cin_int] = 1.4 * q
    x_mid_probe = x_fire.copy()
    x_mid_probe[cin_int] = 1.1 * q
    r_probe = eval_jump_channel_propensity(
        dj, ch_int, x_mid_probe, p0_c, dj.initial_copies, g_act,
        workload_factor=wf, erase_enzyme_conc=1.0,
    )
    assert r_probe > 0.0
    rem_fire = np.full(dj.n_jump_channels, 1.0e9, dtype=np.float64)
    rem_fire[ch_int] = (1.0 - 1.0e-11) * h_drain * r_probe
    rhs_drain = np.zeros(ir_c.n_internal + ir_c.n_ports, dtype=np.float64)
    rhs_drain[cin_int] = -0.6 * q / h_drain
    with pytest.raises(
        ValueError,
        match=(
            rf"ERR_JUMP_STEP_FAILED \({ERR_JUMP_STEP_FAILED}\): "
            r"cofactor_in=.*depleted below quantum"
        ),
    ):
        step_hybrid_discrete_jump_cpu(
            dj,
            h_chem=h_drain,
            t_start=0.0,
            x=x_fire,
            p_mid=p0_c,
            copies=dj.initial_copies.copy(),
            rem_conc=x_fire[dj.species_indices] - dj.initial_copies * q,
            remaining=rem_fire,
            fired=np.zeros(dj.n_jump_channels, dtype=np.uint32),
            signal_mu=ir_c.signal_mu,
            port_external=ir_c.port_external,
            gibbs_scale=ir_c.capacitor.gibbs_scale,
            prng_key=77,
            eval_cont_rhs=lambda _x, _p: rhs_drain,
            eval_group_modifiers=lambda _x, _p: (g_act, wf, 1.0),
        )


def _make_hook_d_ir(
    base_ir: FusedGraphIR,
    *,
    max_ring_sites: int = 16,
    refresh_streams_per_shaft: int = 2,
    entry_bound: float = 6.0,
    exit_bound: float = 6.0,
    prng_base: int = 0,
    rate_shift: float = 0.0,
    local_support_limit: float = 0.400,
    reverse_support_limit: float = 1.0e5,
    initial_ring_states: tuple[int, ...] = (0, 0, 0, 0, 0),
    ring_weight_scale: float = 0.1,
) -> FusedGraphIR:
    n_s = base_ir.n_shafts
    rw = np.full((n_s, max_ring_sites + 1, 2, 2), ring_weight_scale, dtype=np.float64)
    sr = np.zeros((n_s, max_ring_sites + 1, 2, 2), dtype=np.float64)
    sl = np.zeros((n_s, max_ring_sites + 1, 2, 2), dtype=np.float64)
    for n in range(max_ring_sites + 1):
        frac = n / float(max(max_ring_sites, 1))
        kf = 0.8 + 3.2 * frac + rate_shift
        kr = 4.2 - 3.2 * frac + rate_shift
        sr[:, n, 0, 0] = kf
        sr[:, n, 1, 1] = kr
        sl[:, n, 0, 0] = math.log(kr / kf)
        sl[:, n, 1, 1] = math.log(kf / kr)
    rings = SwitchRingSpec.create(
        n_shafts=n_s,
        max_ring_sites=max_ring_sites,
        refresh_streams_per_shaft=refresh_streams_per_shaft,
        refresh_rates_s=np.full(n_s, 2.0, dtype=np.float64),
        ring_weight_table=rw,
        switch_rate_table=sr,
        switch_log_table=sl,
        entry_bound_rate_s=entry_bound,
        exit_bound_rate_s=exit_bound,
        thinned_channel_mask=np.ones(15, dtype=np.uint8),
        local_support_limit=local_support_limit,
        reverse_support_limit=reverse_support_limit,
        refresh_prng_channel_base=prng_base,
        initial_ring_states=initial_ring_states,
    )
    return replace(base_ir, switch_rings=rings)._rehash()


def _make_coop_ring_jump_ir(
    base_ir: FusedGraphIR,
    *,
    max_ring_sites: int = 34,
    init_counts: tuple[int, int, int] = (10, 14, 10),
    chemistry_integrator: str = "rk3_simpson",
    remainder_mode: str = "evolving",
    refresh_rate_s: float = 12.0,
    local_support_limit: float = 4.0,
    reverse_support_limit: float = 1.0e4,
    ring_rate_scale: float = 200.0,
    couple_direction_log: bool = True,
    with_hooks_ab: bool = True,
    initial_ring_states: tuple[int, ...] = (0, 0, 0, 0, 0),
    ring_weight_offset: float = 0.0,
) -> FusedGraphIR:
    """Build a valid Hook A+B+C+D IR with 40 cooperative ring-binding jump channels."""
    assert sum(init_counts) == max_ring_sites
    ir0 = _make_hook_b_ir(_make_hook_a_ir(base_ir), viscoelastic=True) if with_hooks_ab else base_ir
    ns = ir0.n_shafts
    sr0 = ir0.signal_roles
    q_uM = 1000.0 / float(ir0.capacitor.ions)

    old_ni = ir0.n_internal
    old_ports = [s for s in ir0.species if s.id >= old_ni]
    old_pm = [int(v) for v in ir0.port_map]
    old_pe = [int(v) for v in ir0.port_external]

    new_int_species = list(ir0.species[:old_ni])
    rf0 = sr0.ring_first
    for j in range(ns):
        for off, cnt in enumerate(init_counts):
            sp_i = rf0 + 3 * j + off
            new_int_species[sp_i] = replace(
                new_int_species[sp_i],
                initial=float(cnt) * q_uM,
                valence=(1.0 if off == 2 else 0.0),
                mu0=(-21.0 if off == 2 else new_int_species[sp_i].mu0),
            )

    local_lig_indices: list[int] = []
    for j in range(ns):
        sp_id = len(new_int_species)
        local_lig_indices.append(sp_id)
        new_int_species.append(
            SpeciesSpec(
                id=sp_id,
                name=f"local_lig_{j}",
                kind="internal",
                valence=1.0,
                mu0=-20.5 + 0.05 * j,
                initial=0.35,
            )
        )
    new_ni = len(new_int_species)

    def _remap(old_id: int) -> int:
        if old_id < 0 or old_id < old_ni:
            return old_id
        return new_ni + (old_id - old_ni)

    new_ports = [replace(p, id=new_ni + idx) for idx, p in enumerate(old_ports)]
    p_h_id = new_ni + len(new_ports)
    new_ports.append(
        SpeciesSpec(
            id=p_h_id,
            name="p_H",
            kind="port_internal",
            valence=float(ir0.pool_valence[0]),
            mu0=float(ir0.body_mu[0] - math.log(1000.0)),
            initial=float(1000.0 * ir0.free_kinetic0[0]),
            pool_map=0,
        )
    )
    new_pm = old_pm + [0]
    new_pe = old_pe + [0]
    all_species = tuple(new_int_species + new_ports)
    sig_mu = np.array([s.mu0 for s in all_species], dtype=np.float64)
    sig_z = np.array([s.valence for s in all_species[:new_ni]], dtype=np.float64)
    sig0 = np.array([s.initial for s in all_species[:new_ni]], dtype=np.float64)

    free_sub_idx = 0
    free_lig_idx = 1
    pi_port_idx = _remap(old_ni + 2)
    water_port_idx = _remap(old_ni + 4)
    proton_port_idx = p_h_id

    ex_old_start = sr0.exchange_first
    ex_old_end = ex_old_start + ns * sr0.exchange_stride
    new_rxns: list[ReactionSpec] = []
    old_to_new_rid: dict[int, int] = {}

    for r in ir0.reactions[:ex_old_start]:
        nid = len(new_rxns)
        old_to_new_rid[r.id] = nid
        new_rxns.append(
            replace(
                r,
                id=nid,
                reactants=tuple(_remap(s) for s in r.reactants),
                products=tuple(_remap(s) for s in r.products),
            )
        )

    new_ex_first = len(new_rxns)
    for j in range(ns):
        e_sp = rf0 + 3 * j + 0
        u_sp = rf0 + 3 * j + 1
        b_sp = rf0 + 3 * j + 2
        loc_j = local_lig_indices[j]
        pair_defs = (
            (f"ring_p0_sub_{j}", (e_sp, free_sub_idx), (u_sp,), 0.8 * ring_rate_scale),
            (f"ring_p1_bind_{j}", (u_sp, loc_j), (b_sp,), 1.4 * ring_rate_scale),
            (
                f"ring_p2_hyd_{j}",
                (b_sp, water_port_idx),
                (u_sp, free_lig_idx, pi_port_idx, proton_port_idx),
                2.0e-7 * ring_rate_scale,
            ),
            (
                f"ring_p3_rel_{j}",
                (b_sp, water_port_idx),
                (e_sp, free_sub_idx, free_lig_idx, pi_port_idx, proton_port_idx),
                1.5e-7 * ring_rate_scale,
            ),
        )
        for nm, r_sp, p_sp, kf in pair_defs:
            dmu = sum(float(sig_mu[s]) for s in p_sp) - sum(float(sig_mu[s]) for s in r_sp)
            new_rxns.append(
                ReactionSpec(
                    id=len(new_rxns),
                    name=nm,
                    reactants=r_sp,
                    products=p_sp,
                    k_fwd=kf,
                    k_rev=kf * math.exp(dmu),
                    modifier=ModifierSpec(kind="mass_action"),
                )
            )

    for r in ir0.reactions[ex_old_end:]:
        nid = len(new_rxns)
        old_to_new_rid[r.id] = nid
        new_rxns.append(
            replace(
                r,
                id=nid,
                reactants=tuple(_remap(s) for s in r.reactants),
                products=tuple(_remap(s) for s in r.products),
            )
        )

    new_w_first = old_to_new_rid[sr0.write_first] if sr0.write_first >= 0 else -1
    new_w_end = (old_to_new_rid[sr0.write_end - 1] + 1) if sr0.write_end > sr0.write_first else -1
    new_sr = replace(
        sr0,
        ring_first=rf0,
        site_first=sr0.site_first,
        write_first=new_w_first,
        write_end=new_w_end,
        exchange_first=new_ex_first,
        exchange_stride=4,
        binding_rxn_id=old_to_new_rid[sr0.binding_rxn_id] if sr0.binding_rxn_id >= 0 else -1,
        renewal_rxn_id=old_to_new_rid[sr0.renewal_rxn_id] if sr0.renewal_rxn_id >= 0 else -1,
        redox_ox_idx=_remap(sr0.redox_ox_idx),
        redox_red_idx=_remap(sr0.redox_red_idx),
        proton_bound_idx=_remap(sr0.proton_bound_idx),
        proton_free_idx=_remap(sr0.proton_free_idx),
        proton_port_idx=proton_port_idx,
        carrier_primary_idx=_remap(sr0.carrier_primary_idx),
        carrier_fallback_idx=_remap(sr0.carrier_fallback_idx),
        ligand_bound_idx=_remap(sr0.ligand_bound_idx),
        donor_idx=_remap(sr0.donor_idx),
        byproduct_idx=_remap(sr0.byproduct_idx),
        erase_cosubstrate_idx=_remap(sr0.erase_cosubstrate_idx),
        erase_product_idx=_remap(sr0.erase_product_idx),
        erase_enzyme_idx=_remap(sr0.erase_enzyme_idx),
        binding_regulator_idx=_remap(sr0.binding_regulator_idx),
        energy_port_idx=_remap(sr0.energy_port_idx),
        reductant_port_idx=_remap(sr0.reductant_port_idx),
        carbon_port_idx=_remap(sr0.carbon_port_idx),
        field_port_idx=_remap(sr0.field_port_idx),
    )

    ir_rebuilt = FusedGraphIR.create(
        name=f"{base_ir.name}_w3_coop",
        species=all_species,
        pools=ir0.pools,
        reactions=tuple(new_rxns),
        cycles=ir0.cycles,
        pool_roles=ir0.pool_roles,
        signal_roles=new_sr,
        capacitor=ir0.capacitor,
        motor=replace(ir0.motor, unit_to_uM=q_uM),
        signaling=ir0.signaling,
        model_initial=ir0.model_initial,
        outside=ir0.outside,
        free_kinetic0=ir0.free_kinetic0,
        mu_out=ir0.mu_out,
        gibbs_ref=ir0.gibbs_ref,
        gibbs_mu=ir0.gibbs_mu,
        pool_valence=ir0.pool_valence,
        inside_nu=ir0.inside_nu,
        outside_nu=ir0.outside_nu,
        drive0=ir0.drive0,
        charge_nu=ir0.charge_nu,
        capacity=ir0.capacity,
        share=ir0.share,
        km=ir0.km,
        sat_index=ir0.sat_index,
        outside_activity=ir0.outside_activity,
        body_mu=ir0.body_mu,
        signal0=sig0,
        start_delta=ir0.start_delta,
        signal_mu=sig_mu,
        signal_z=sig_z,
        port_map=np.array(new_pm, dtype=np.int32),
        port_external=np.array(new_pe, dtype=np.int32),
        inventory_matrix=None,
        coupled_activity_lut=ir0.coupled_activity_lut,
        stokes_pivot=ir0.stokes_pivot,
    )

    ir_c = _make_hook_c_ir(ir_rebuilt)
    assert ir_c.discrete_jumps is not None
    dj_base = ir_c.discrete_jumps
    rbj = CooperativeRingJumpSpec.create(
        local_ligand_indices=local_lig_indices,
        free_subunit_idx=free_sub_idx,
        free_ligand_idx=free_lig_idx,
        water_port_idx=water_port_idx,
        pi_port_idx=pi_port_idx,
        proton_port_idx=proton_port_idx,
    )
    dj = replace(
        dj_base,
        replaces_continuous_site_pairs=(remainder_mode == "frozen"),
        remainder_mode=remainder_mode,
        chemistry_integrator=chemistry_integrator,
        ring_binding_jumps=rbj,
    )

    rw = np.zeros((ns, max_ring_sites + 1, 2, 2), dtype=np.float64)
    sr_t = np.zeros((ns, max_ring_sites + 1, 2, 2), dtype=np.float64)
    sl_t = np.zeros((ns, max_ring_sites + 1, 2, 2), dtype=np.float64)
    for sh in range(ns):
        for n in range(max_ring_sites + 1):
            frac = n / float(max(max_ring_sites, 1))
            rw[sh, n, 0, 0] = ring_weight_offset + 0.06 * n - 0.12 * sh
            rw[sh, n, 0, 1] = -0.18 + 0.04 * frac
            rw[sh, n, 1, 0] = ring_weight_offset - 0.08 * n + 0.15 * sh
            rw[sh, n, 1, 1] = 0.24 - 0.05 * frac
            kf0, kr0 = 1.1 + 1.8 * frac, 3.2 - 1.5 * frac
            kf1, kr1 = 3.8 - 1.2 * frac, 1.0 + 1.4 * frac
            sr_t[sh, n, 0, 0], sr_t[sh, n, 0, 1] = kf0, kr0
            sr_t[sh, n, 1, 0], sr_t[sh, n, 1, 1] = kf1, kr1
            sl_t[sh, n, 0, 0] = 0.15 * (sh + 1) - 0.02 * n
            sl_t[sh, n, 0, 1] = sl_t[sh, n, 0, 0] + math.log(kf0 / kr0)
            sl_t[sh, n, 1, 0] = -0.10 * (sh + 1) + 0.03 * n
            sl_t[sh, n, 1, 1] = sl_t[sh, n, 1, 0] + math.log(kf1 / kr1)

    rbj_prng_end = (
        rbj.resolved_prng_channel_offset(dj.prng_channel_offset, dj.n_jump_channels)
        + 2 * rbj.n_channels
    )
    sw = SwitchRingSpec.create(
        n_shafts=ns,
        max_ring_sites=max_ring_sites,
        refresh_streams_per_shaft=(0 if refresh_rate_s == 0.0 else 2),
        refresh_rates_s=np.full(ns, refresh_rate_s, dtype=np.float64),
        ring_weight_table=rw,
        switch_rate_table=sr_t,
        switch_log_table=sl_t,
        entry_bound_rate_s=float(np.max(sr_t[..., 0])) + 1.0,
        exit_bound_rate_s=float(np.max(sr_t[..., 1])) + 1.0,
        thinned_channel_mask=np.tile(np.array([0, 0, 1, 0, 0, 1, 0, 1], dtype=np.uint8), ns),
        local_support_limit=local_support_limit,
        reverse_support_limit=reverse_support_limit,
        refresh_prng_channel_base=rbj_prng_end,
        initial_ring_states=initial_ring_states,
        ring_occupancy_mode="complement_empty",
        refresh_transition_mode="boltzmann_ring_flip",
        refresh_couple_direction_log=couple_direction_log,
        switch_table_mode=SwitchTableMode.CONFORMATIONAL,
        allow_zero_ring_species=True,
        continuous_ring_exchange_disabled=True,
    )
    return replace(ir_c, discrete_jumps=dj, switch_rings=sw)._rehash()


def test_hook_d_spec_tapes_bounds_codegen_and_audit(tmp_path: Path) -> None:
    base = build_minimal_swimmer_ir(include_site_classes=True)
    ir_d = _make_hook_d_ir(base, max_ring_sites=56, refresh_streams_per_shaft=4)
    ir_abc = _make_hook_c_ir(_make_hook_b_ir(_make_hook_a_ir(base), viscoelastic=True))
    assert ir_abc.discrete_jumps is not None
    ir_abcd = _make_hook_d_ir(
        ir_abc,
        max_ring_sites=56,
        refresh_streams_per_shaft=4,
        prng_base=ir_abc.discrete_jumps.n_jump_channels,
    )
    assert ir_d.verify().ok, ir_d.verify().errors
    assert ir_abcd.verify().ok, ir_abcd.verify().errors
    assert ir_d.switch_rings is not None
    assert ir_d.switch_rings.nbytes == 3 * 5 * 57 * 2 * 2 * 8

    # PolicyMode Hook D parsing
    assert parse_policy_mode("reversible_mark_switch") == PolicyMode.REVERSIBLE_MARK_SWITCH
    assert parse_policy_mode("reversible_switch") == PolicyMode.REVERSIBLE_MARK_SWITCH
    assert parse_policy_mode(4) == PolicyMode.REVERSIBLE_MARK_SWITCH
    assert parse_policy_mode("imposed_direction_tape") == PolicyMode.IMPOSED_DIRECTION_TAPE
    assert parse_policy_mode("direction_tape") == PolicyMode.IMPOSED_DIRECTION_TAPE
    assert parse_policy_mode(5) == PolicyMode.IMPOSED_DIRECTION_TAPE

    # Refusals on malformed SwitchRingSpec
    sr_ok = ir_d.switch_rings
    for bad_spec in (
        replace(sr_ok, refresh_streams_per_shaft=3),
        replace(sr_ok, refresh_rates_s=np.zeros(5, dtype=np.float64)),
        replace(sr_ok, entry_bound_rate_s=1.0),
        replace(sr_ok, exit_bound_rate_s=1.0),
        replace(sr_ok, initial_ring_states=(0, 0, 2, 0, 0)),
        replace(sr_ok, tables_sha256="0" * 64),
    ):
        assert not replace(base, switch_rings=bad_spec).verify().ok
    # Overlapping Hook C + Hook D PRNG channel range fails closed (both offset=0 & offset>0)
    bad_prng_overlap = _make_hook_d_ir(ir_abc, max_ring_sites=16, prng_base=0)
    assert not bad_prng_overlap.verify().ok
    ir_abc_off100 = replace(
        ir_abc,
        discrete_jumps=replace(ir_abc.discrete_jumps, prng_channel_offset=100),
    )._rehash()
    bad_prng_off = _make_hook_d_ir(ir_abc_off100, max_ring_sites=16, prng_base=100)
    rep_off = bad_prng_off.verify()
    assert not rep_off.ok and any("PRNG" in err for err in rep_off.errors)
    ok_prng_off = _make_hook_d_ir(
        ir_abc_off100,
        max_ring_sites=16,
        prng_base=100 + ir_abc_off100.discrete_jumps.n_jump_channels,  # type: ignore[union-attr]
    )
    assert ok_prng_off.verify().ok

    # JSON + .npy sidecar round-trip for combined A+B+C+D and tamper refusal
    jpath = tmp_path / "hook_abcd.json"
    ir_abcd.export_json(jpath, save_external_tables=True)
    reloaded = FusedGraphIR.load_json(jpath)
    assert reloaded.verify().ok
    assert reloaded.sha256 == ir_abcd.sha256
    assert reloaded.switch_rings is not None and ir_abcd.switch_rings is not None
    assert np.array_equal(
        reloaded.switch_rings.switch_rate_table, ir_abcd.switch_rings.switch_rate_table
    )
    assert np.array_equal(
        reloaded.switch_rings.switch_log_table, ir_abcd.switch_rings.switch_log_table
    )
    sr_sidecars = sorted(tmp_path.glob("hook_abcd_switch_rings_switch_rate*.npy"))
    assert sr_sidecars, "Expected stem-scoped .npy sidecar for Hook D switch_rate_table"
    tampered = np.load(sr_sidecars[0])
    tampered.flat[0] += 0.25
    np.save(sr_sidecars[0], tampered)
    with pytest.raises(ValueError, match="SHA-256"):
        FusedGraphIR.load_json(jpath)

    # DirectionTapeBundle validation, .select(), .concat(), and refusals
    dt0 = DirectionTapeBundle(
        tapes=(np.array([1, 0, -1], dtype=np.int32), np.array([0, 1], dtype=np.int32)),
        bound_rate_s=6.0,
        exit_bound_rate_s=5.0,
        n_shafts=5,
    )
    assert len(dt0) == 2
    dt_sel = dt0.select([1, 0])
    assert np.array_equal(dt_sel.tapes[0], dt0.tapes[1])
    assert dt_sel.bound_rate_s == 6.0 and dt_sel.exit_bound_rate_s == 5.0
    dt_cat = DirectionTapeBundle.concat([dt0.select([0]), dt0.select([1])])
    assert np.array_equal(dt_cat.tapes[0], dt0.tapes[0])
    assert np.array_equal(dt_cat.tapes[1], dt0.tapes[1])
    sliced_dt = _slice_direction_tapes(dt0, np.array([1], dtype=np.int64))
    assert isinstance(sliced_dt, DirectionTapeBundle) and sliced_dt.exit_bound_rate_s == 5.0

    with pytest.raises(ValueError):
        DirectionTapeBundle.concat([dt0, replace(dt0, exit_bound_rate_s=None)])
    for bad_arr in (
        np.array([True, False], dtype=np.bool_),
        np.array([1.0, 0.0], dtype=np.float64),
        np.array([math.nan], dtype=np.float64),
        np.array([2, 0], dtype=np.int32),
        np.array([[-1, 1]], dtype=np.int32),
    ):
        with pytest.raises(ValueError):
            DirectionTapeBundle(tapes=(bad_arr,), bound_rate_s=6.0)

    # D595 Finding #3: DirectionTapeBundle.initial_motor_states normalization, I/O, slicing, concat
    assert dt0.initial_motor_states is None
    assert "initial_motor_states" not in dt0.to_dict()
    assert DirectionTapeBundle.from_dict(dt0.to_dict()).initial_motor_states is None
    ims_1d = np.array([1, 0, 1, 0, 1], dtype=np.int64)
    dt_ims_1d = DirectionTapeBundle(
        tapes=dt0.tapes, bound_rate_s=6.0, exit_bound_rate_s=5.0, n_shafts=5,
        initial_motor_states=ims_1d,
    )
    ims_1d[0] = 0  # mutating caller buffer must not mutate frozen bundle
    assert dt_ims_1d.initial_motor_states is not None
    assert dt_ims_1d.initial_motor_states.dtype == np.int32
    assert dt_ims_1d.initial_motor_states.shape == (2, 5)
    assert dt_ims_1d.initial_motor_states.flags.c_contiguous
    assert np.array_equal(dt_ims_1d.initial_motor_states, [[1, 0, 1, 0, 1], [1, 0, 1, 0, 1]])
    ims_2d = np.array([[0, 1, 0, 1, 0], [1, 0, 1, 0, 1]], dtype=np.int32)
    dt_ims = DirectionTapeBundle(
        tapes=dt0.tapes, bound_rate_s=6.0, exit_bound_rate_s=5.0, n_shafts=5,
        initial_motor_states=ims_2d,
    )
    dt_ims_dict = dt_ims.to_dict()
    assert "initial_motor_states" in dt_ims_dict
    assert np.array_equal(dt_ims_dict["initial_motor_states"], ims_2d)
    dt_ims_rt = DirectionTapeBundle.from_dict(dt_ims_dict)
    assert dt_ims_rt.initial_motor_states is not None
    assert np.array_equal(dt_ims_rt.initial_motor_states, ims_2d)
    dt_ims_list_rt = DirectionTapeBundle.from_dict(
        {**dt_ims_dict, "initial_motor_states": ims_2d.tolist()}
    )
    assert dt_ims_list_rt.initial_motor_states is not None
    assert np.array_equal(dt_ims_list_rt.initial_motor_states, ims_2d)
    dt_ims_sel = dt_ims.select([1, 0])
    assert dt_ims_sel.initial_motor_states is not None
    assert np.array_equal(dt_ims_sel.initial_motor_states, ims_2d[[1, 0]])
    dt_ims_cat = DirectionTapeBundle.concat([dt_ims.select([0]), dt_ims.select([1])])
    assert dt_ims_cat.initial_motor_states is not None
    assert np.array_equal(dt_ims_cat.initial_motor_states, ims_2d)
    sliced_ims_b = _slice_direction_tapes(dt_ims, np.array([1], dtype=np.int64))
    assert isinstance(sliced_ims_b, DirectionTapeBundle)
    assert sliced_ims_b.initial_motor_states is not None
    assert np.array_equal(sliced_ims_b.initial_motor_states, ims_2d[[1]])
    sliced_ims_m = _slice_direction_tapes(dt_ims_dict, np.array([1], dtype=np.int64))
    assert isinstance(sliced_ims_m, dict)
    assert np.array_equal(sliced_ims_m["initial_motor_states"], ims_2d[[1]])
    sliced_ims_1d_m = _slice_direction_tapes(
        {"tapes": list(dt0.tapes), "bound_rate_s": 6.0, "initial_motor_states": [1, 0, 0, 1, 0]},
        np.array([1], dtype=np.int64),
    )
    assert isinstance(sliced_ims_1d_m, dict)
    assert np.array_equal(sliced_ims_1d_m["initial_motor_states"], [[1, 0, 0, 1, 0]])
    sliced_ims_none_m = _slice_direction_tapes(
        {"tapes": list(dt0.tapes), "bound_rate_s": 6.0, "initial_motor_states": None},
        np.array([0], dtype=np.int64),
    )
    assert isinstance(sliced_ims_none_m, dict) and sliced_ims_none_m["initial_motor_states"] is None
    with pytest.raises(ValueError, match="initial_motor_states"):
        DirectionTapeBundle.concat([dt0, dt_ims])
    for bad_ims in (
        np.zeros((2, 5), dtype=np.bool_),
        np.zeros((2, 5), dtype=np.float64),
        np.array([[True, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=object),
        [[True, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
        [[1 << 100, 0, 0, 0, 0], [0, 0, 0, 0, 0]],
        np.full((2, 5), 2, dtype=np.int32),
        np.full((2, 5), -1, dtype=np.int32),
        np.zeros((3, 5), dtype=np.int32),
        np.zeros((2, 4), dtype=np.int32),
        "01010",
    ):
        with pytest.raises(ValueError, match="initial_motor_states"):
            DirectionTapeBundle(
                tapes=dt0.tapes, bound_rate_s=6.0, n_shafts=5,
                initial_motor_states=bad_ims,  # type: ignore[arg-type]
            )

    # Reversible PhiloxTapeSpec & PrecomputedTapes CPU generation + .select()/.concat()
    ts_rev = PhiloxTapeSpec(bound_rate_s=6.0, exit_bound_rate_s=5.5, n_shafts=5)
    tapes_rev = generate_tapes_philox_cpu([11, 22, 33], seconds=0.5, spec=ts_rev)
    assert tapes_rev.bound_rate_s == 6.0 and tapes_rev.exit_bound_rate_s == 5.5
    tapes_sub = tapes_rev.select([2, 0])
    assert tapes_sub.exit_bound_rate_s == 5.5
    tapes_re = PrecomputedTapes.concat([tapes_rev.select([0]), tapes_rev.select([1, 2])])
    assert tapes_re.exit_bound_rate_s == 5.5
    with pytest.raises(ValueError):
        PrecomputedTapes.concat([tapes_rev, generate_tapes_philox_cpu([11], seconds=0.5)])
    has_pos = any(np.any(m[:, 2] > 0.0) for m in tapes_rev.marks)
    has_neg = any(np.any(m[:, 2] < 0.0) for m in tapes_rev.marks)
    assert has_pos and has_neg
    for mb in tapes_rev.marks:
        order = [(float(r[0]), int(r[1]), int(r[2])) for r in mb]
        assert order == sorted(order)

    # resolve_proposal_bounds fail-closed matrix
    pol_rev = np.array([int(PolicyMode.REVERSIBLE_MARK_SWITCH)] * 2, dtype=np.int32)
    pol_dir = np.array([int(PolicyMode.IMPOSED_DIRECTION_TAPE)] * 2, dtype=np.int32)
    pol_cl = np.array([int(PolicyMode.CLOSED_LOOP)] * 2, dtype=np.int32)

    assert resolve_proposal_bounds(ir_d, pol_rev) == (6.0, 6.0)
    assert resolve_proposal_bounds(ir_d, pol_dir, direction_tape=dt0) == (6.0, 5.0)
    # Missing switch_rings refused
    with pytest.raises(ValueError, match="switch_rings"):
        resolve_proposal_bounds(base, pol_rev)
    with pytest.raises(ValueError, match="switch_rings"):
        resolve_proposal_bounds(base, pol_dir, direction_tape=dt0)
    # Missing direction_tape for IMPOSED_DIRECTION_TAPE refused
    with pytest.raises(ValueError, match="direction_tape"):
        resolve_proposal_bounds(ir_d, pol_dir)
    # Untagged raw direction_tape without explicit bounds refused
    raw_dt = [np.array([1, 0], dtype=np.int32), np.array([0], dtype=np.int32)]
    with pytest.raises(ValueError, match="untagged direction_tape"):
        resolve_proposal_bounds(ir_d, pol_dir, direction_tape=raw_dt)
    # Contradictory entry or exit bounds refused
    with pytest.raises(ValueError, match="Contradictory"):
        resolve_proposal_bounds(ir_d, pol_dir, direction_tape=dt0, proposal_bound_rate_s=7.0)
    with pytest.raises(ValueError, match="Contradictory"):
        resolve_proposal_bounds(ir_d, pol_dir, direction_tape=dt0, exit_bound_rate_s=7.0)
    with pytest.raises(ValueError, match="Contradictory"):
        resolve_proposal_bounds(
            ir_d, pol_dir, direction_tape=dt0, precomputed_tapes=tapes_rev.select([0, 1])
        )
    with pytest.raises(ValueError, match="Contradictory"):
        resolve_proposal_bounds(
            ir_d,
            pol_rev,
            tape_spec=PhiloxTapeSpec(bound_rate_s=6.0, exit_bound_rate_s=None),
            exit_bound_rate_s=6.0,
        )
    # Undersized entry or exit ceiling refused
    with pytest.raises(ValueError, match="below switch_rate_table"):
        resolve_proposal_bounds(ir_d, pol_rev, proposal_bound_rate_s=2.0, exit_bound_rate_s=6.0)
    with pytest.raises(ValueError, match="below switch_rate_table"):
        resolve_proposal_bounds(ir_d, pol_rev, proposal_bound_rate_s=6.0, exit_bound_rate_s=2.0)
    # Reversible exit_bound_rate_s mixed with baseline paired-exit policy refused
    with pytest.raises(ValueError, match="unidirectional"):
        resolve_proposal_bounds(ir_d, pol_cl, exit_bound_rate_s=6.0)

    # Codegen checks: disabled baseline, Hook D standalone, combined A+B+C+D <= 52 KiB,
    # zero raw lookup tables in header, and .so cache hit when ONLY table floats change!
    hdr_base = render_graph_header(base)
    assert "constexpr int HAS_SWITCH_RINGS = 0;" in hdr_base
    assert "constexpr int REFRESH_STREAMS_PER_SHAFT = 0;" in hdr_base
    ir_d_shifted = _make_hook_d_ir(
        base, max_ring_sites=56, refresh_streams_per_shaft=4, rate_shift=0.1
    )
    assert ir_d_shifted.sha256 != ir_d.sha256
    hdr_d1 = render_graph_header(ir_d)
    hdr_d2 = render_graph_header(ir_d_shifted)
    assert "constexpr int HAS_SWITCH_RINGS = 1;" in hdr_d1
    assert "constexpr int MAX_RING_SITES = 56;" in hdr_d1
    assert "constexpr int REFRESH_STREAMS_PER_SHAFT = 4;" in hdr_d1
    assert "c_ring_weight" not in hdr_d1 and "c_switch_rate" not in hdr_d1
    assert _build_cache_header_bytes(hdr_d1) == _build_cache_header_bytes(hdr_d2)

    hdr_abcd = render_graph_header(ir_abcd)
    m_cb = re.search(r"total_constant_bytes=(\d+)", hdr_abcd)
    assert m_cb is not None and int(m_cb.group(1)) <= MAX_CONSTANT_BYTES

    # plan_l2_batch_chunk accounts for switch_ring_bytes + 408 B StreamingRefreshQueue
    p0 = plan_l2_batch_chunk(
        base.n_internal, base.n_ports, base.n_pools, base.n_cycles,
        base.n_reactions, base.n_shafts, 64,
    )
    p_d = plan_l2_batch_chunk(
        base.n_internal, base.n_ports, base.n_pools, base.n_cycles,
        base.n_reactions, base.n_shafts, 64,
        exit_bound_rate_s=6.0,
        switch_ring_bytes=ir_d.switch_rings.nbytes,
        has_switch_rings=True,
        has_refresh_queue=True,
        has_direction_tape=True,
        max_thinned_log=32,
    )
    assert p_d.vram_bytes_per_cell > p0.vram_bytes_per_cell + 408

    # audit_batch Hook D switch-ring energy closure + planted fault refusal
    sx = ir_d.signal0.copy()
    sd = ir_d.start_delta.copy()
    fv = np.zeros((1, len(VIEW_ROW)), dtype=np.float64)
    fv[0, VIEW_ROW["voltage_mV"]] = ir_d.capacitor.v0 * 1000.0
    fv[0, VIEW_ROW["minimum_energy_ratio"]] = 5.0
    fv[0, VIEW_ROW["minimum_biochemical_uM"]] = float(np.min(sx))
    ok_sw = ir_d.audit_batch(
        sx, sd, fv, sd[None, :], sx[None, :], None,
        mode="quick", view_row=VIEW_ROW,
        switch_heat_pJ=np.array([0.05]),
        switch_dG_pJ=np.array([-0.05]),
    )
    assert ok_sw.passed and ok_sw.max_switch_work_pJ == pytest.approx(0.0, abs=1e-15)
    bad_sw = ir_d.audit_batch(
        sx, sd, fv, sd[None, :], sx[None, :], None,
        mode="quick", view_row=VIEW_ROW,
        switch_heat_pJ=np.array([0.05 + 1e-6]),
        switch_dG_pJ=np.array([-0.05]),
    )
    assert not bad_sw.passed and bad_sw.max_switch_work_pJ is not None
    assert bad_sw.max_switch_work_pJ >= 1e-6 - 1e-15
    unmeas_sw = ir_d.audit_batch(
        sx, sd, fv, sd[None, :], sx[None, :], None, mode="quick", view_row=VIEW_ROW
    )
    assert unmeas_sw.passed and "switch_ring_heat_pJ" in unmeas_sw.unmeasured_checks

    # B2/B4/B5: Partial Mapping slicing across chunked & MultiGpuFusedEngine, baseline
    # record_direction_tape refusal, and upfront Multi-GPU hook-option refusals (0 uploads/runs)
    import cells.execution.cuda_fused.engine as _eng_mod

    k4 = [11, 22, 33, 44]
    t4_rev = generate_tapes_philox_cpu(
        k4, 0.0125, spec=PhiloxTapeSpec(bound_rate_s=6.0, exit_bound_rate_s=5.5, n_shafts=5)
    )
    z_tapes = [np.zeros(len(m), dtype=np.int32) for m in t4_rev.marks]
    idx2 = np.array([1, 3], dtype=np.int64)

    # Exact Mapping key preservation in _slice_direction_tapes & _slice_precomputed_tapes
    dt_map_ex = {"tapes": z_tapes, "exit_bound_rate_s": 5.5}
    dt_map_ex_sub = _slice_direction_tapes(dt_map_ex, idx2)
    assert isinstance(dt_map_ex_sub, dict)
    assert set(dt_map_ex_sub.keys()) == {"tapes", "exit_bound_rate_s"}
    assert dt_map_ex_sub["exit_bound_rate_s"] == 5.5

    dt_map_en = {"tapes": z_tapes, "bound_rate_s": 6.0}
    dt_map_en_sub = _slice_direction_tapes(dt_map_en, idx2)
    assert isinstance(dt_map_en_sub, dict)
    assert set(dt_map_en_sub.keys()) == {"tapes", "bound_rate_s"}
    assert dt_map_en_sub["bound_rate_s"] == 6.0

    pt_map_en = {
        "headings": t4_rev.headings,
        "marks": t4_rev.marks,
        "kicks": t4_rev.kicks,
        "noise": t4_rev.noise,
        "bound_rate_s": 6.0,
    }
    pt_map_en_sub = _slice_precomputed_tapes(pt_map_en, idx2)
    assert isinstance(pt_map_en_sub, dict)
    assert "exit_bound_rate_s" not in pt_map_en_sub and pt_map_en_sub["bound_rate_s"] == 6.0

    class _MockFnD:
        def __init__(self, fn) -> None:
            self._fn = fn
            self.argtypes: list[object] = []
            self.restype: object = None

        def __call__(self, *args):
            return self._fn(*args)

    d_uploads: list[int] = []
    d_launches: list[tuple[int, int, float, float]] = []

    class _MockDllD:
        def __init__(self) -> None:
            def _info(_dev, sm_maj, sm_min, sm_cnt, l2_b, mem_b, optin_b) -> int:
                sm_maj._obj.value, sm_min._obj.value, sm_cnt._obj.value = 8, 9, 16
                l2_b._obj.value, mem_b._obj.value, optin_b._obj.value = 6 << 20, 8 << 30, 101376
                return 0

            def _up(dev, _p, _n, out_p) -> int:
                d_uploads.append(int(dev))
                out_p._obj.value = 0x4000 + len(d_uploads)
                return 0

            def _run(dev, b_sz, *rest) -> int:
                # proposal_bound_rate_s at index 37 of rest (arg 39), exit_bound at -20
                prop_b = float(rest[37])
                exit_b = float(rest[-20])
                d_launches.append((int(dev), int(b_sz), prop_b, exit_b))
                err_ptr = rest[-30]
                ct.memset(err_ptr, 0, int(b_sz) * ct.sizeof(ct.c_int))
                return 0

            self.cells_cf_get_device_count = _MockFnD(lambda: 2)
            self.cells_cf_get_warp_smem_bytes = _MockFnD(lambda: 7264)
            self.cells_cf_get_warp_occupancy = _MockFnD(lambda *a: 8)
            self.cells_cf_get_device_info = _MockFnD(_info)
            self.cells_cf_generate_tapes = _MockFnD(lambda *a: 0)
            self.cells_cf_upload_readonly_f64 = _MockFnD(_up)
            self.cells_cf_free_readonly = _MockFnD(lambda *a: 0)
            self.cells_cf_probe_coupled_lut = _MockFnD(lambda *a: 0)
            self.cells_cf_probe_stokes_pivot = _MockFnD(lambda *a: 0)
            self.cells_cf_probe_refresh_queue = _MockFnD(lambda *a: 0)
            self.cells_cf_probe_switch_rings = _MockFnD(lambda *a: 0)
            self.cells_cf_eval_rhs_batch = _MockFnD(lambda *a: 0)
            self.cells_cf_run_trajectories_batch = _MockFnD(_run)
            self.cells_cf_session_open = _MockFnD(lambda *a: 0)
            self.cells_cf_session_step = _MockFnD(lambda *a: 0)
            self.cells_cf_session_step_prescribed = _MockFnD(lambda *a: 0)
            self.cells_cf_session_step_device_ptrs = _MockFnD(lambda *a: 0)
            self.cells_cf_session_finish = _MockFnD(lambda *a: 0)
            self.cells_cf_session_close = _MockFnD(lambda *a: 0)

    fake_tc_d = type("_FakeTcD", (), {"arch_profile": arch_profile_for("sm_89")})()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            FusedCudaEngine,
            "_build",
            lambda self: (Path("fake.so"), 0.0, "fakeid", PtxasDiagnostics("", ())),
        )
        mp.setattr(_eng_mod.ct, "CDLL", lambda path: _MockDllD())

        eng_d_mock = FusedCudaEngine(ir_d, toolchain=fake_tc_d)
        multi_d_mock = MultiGpuFusedEngine(ir_d, devices=(0, 1), toolchain=fake_tc_d)

        # B2: Partial Mapping forms succeed with exact (6.0, 5.5) across chunked & Multi-GPU
        for extra_kw in (
            {"direction_tape": dt_map_ex, "proposal_bound_rate_s": 6.0},
            {"direction_tape": dt_map_en, "exit_bound_rate_s": 5.5},
            {
                "precomputed_tapes": pt_map_en,
                "direction_tape": dt_map_en,
                "exit_bound_rate_s": 5.5,
            },
        ):
            d_launches.clear()
            r_chk = eng_d_mock.run_trajectories(
                keys=k4,
                signs=[0] * 4,
                policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
                seconds=0.0125,
                tier="endpoint",
                record_events=False,
                max_batch_chunk=2,
                **extra_kw,
            )
            assert r_chk.metadata["proposal_bound_rate_s"] == 6.0
            assert r_chk.metadata["exit_bound_rate_s"] == 5.5
            assert len(d_launches) == 2
            assert all(pb == 6.0 and xb == 5.5 for _, _, pb, xb in d_launches)

            d_launches.clear()
            r_mg = multi_d_mock.run_trajectories(
                keys=k4,
                signs=[0] * 4,
                policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
                seconds=0.0125,
                tier="endpoint",
                record_events=False,
                **extra_kw,
            )
            assert r_mg.metadata["proposal_bound_rate_s"] == 6.0
            assert r_mg.metadata["exit_bound_rate_s"] == 5.5
            assert len(d_launches) == 2
            assert all(pb == 6.0 and xb == 5.5 for _, _, pb, xb in d_launches)

        # B4: record_direction_tape=True on baseline policy fails closed upfront (single & multi)
        d_launches.clear()
        for runner in (eng_d_mock, multi_d_mock):
            with pytest.raises(ValueError, match="record_direction_tape"):
                runner.run_trajectories(
                    keys=k4,
                    signs=[0] * 4,
                    policies=[PolicyMode.CLOSED_LOOP] * 4,
                    seconds=0.0125,
                    tier="endpoint",
                    record_direction_tape=True,
                )
        assert d_launches == []

        eng_d_mock.close()
        multi_d_mock.close()

        # B5: MultiGpuFusedEngine refuses invalid record_direction_tape / max_thinned_log /
        # max_jump_log upfront with 0 table uploads and 0 worker launches!
        multi_base_mock = MultiGpuFusedEngine(base, devices=(0, 1), toolchain=fake_tc_d)
        d_uploads.clear()
        d_launches.clear()
        for bad_kw in (
            {"record_direction_tape": True},
            {"record_direction_tape": 1},
            {"max_thinned_log": 4},
            {"max_thinned_log": -1},
            {"max_thinned_log": True},
            {"max_jump_log": 4},
            {"max_jump_log": -1},
            {"max_jump_log": True},
        ):
            with pytest.raises(ValueError):
                multi_base_mock.run_trajectories(
                    keys=k4,
                    signs=[0] * 4,
                    policies=[PolicyMode.CLOSED_LOOP] * 4,
                    seconds=0.0125,
                    tier="endpoint",
                    **bad_kw,
                )
        assert d_uploads == [] and d_launches == []
        multi_base_mock.close()


def test_hook_d_cpu_reference_primitives() -> None:
    # 1. Bit-exact 10,000-event check across 20 streams vs pre-generated (time, stream) sorted list
    n_shafts = 5
    m_per_shaft = 4
    n_active = n_shafts * m_per_shaft
    assert n_active == MAX_REFRESH_STREAMS
    rates = np.array([1.5, 2.0, 2.5, 3.0, 3.5], dtype=np.float64)
    key64 = 0xCAFEBABE12345678
    ch_base = 1024
    salt = 0x517CC1B727220A95
    n_events = 10_000

    q = StreamingRefreshQueueCpu(
        key64=key64,
        n_shafts=n_shafts,
        streams_per_shaft=m_per_shaft,
        refresh_rates_s=rates,
        channel_base=ch_base,
        salt=salt,
    )
    q_times = np.empty(n_events, dtype=np.float64)
    q_streams = np.empty(n_events, dtype=np.int32)
    q_draws = np.empty(n_events, dtype=np.float64)
    q_ords = np.empty(n_events, dtype=np.uint32)
    for i in range(n_events):
        t_ev, s_ev, u_ev, o_ev = q.pop_next()
        q_times[i] = t_ev
        q_streams[i] = s_ev
        q_draws[i] = u_ev
        q_ords[i] = o_ev

    # Pre-generate each stream independently up to slightly beyond the max observed time, then sort
    t_cut = float(q_times[-1])
    inv_rates = 1.0 / rates
    ref_events: list[tuple[float, int, float, int]] = []
    for s in range(n_active):
        inv_r = float(inv_rates[s // m_per_shaft])
        t_acc = 0.0
        ord_i = 0
        while True:
            dt = splitmix64_exp_threshold(key64, ch_base + 2 * s, ord_i, salt) * inv_r
            t_acc += dt
            u_i = splitmix64_u01(key64, ch_base + 2 * s + 1, ord_i, salt)
            ref_events.append((t_acc, s, u_i, ord_i))
            if t_acc > t_cut:
                break
            ord_i += 1
    ref_events.sort(key=lambda item: (item[0], item[1]))
    ref_slice = ref_events[:n_events]
    assert np.array_equal(q_times, np.array([e[0] for e in ref_slice], dtype=np.float64))
    assert np.array_equal(q_streams, np.array([e[1] for e in ref_slice], dtype=np.int32))
    assert np.array_equal(q_draws, np.array([e[2] for e in ref_slice], dtype=np.float64))
    assert np.array_equal(q_ords, np.array([e[3] for e in ref_slice], dtype=np.uint32))

    # 2. Lewis-Shedler thinning_offer_cpu: monotonicity (err 27), support bounds (err 28), log
    tr = ThinningTrackerCpu()
    log_buf: list[tuple[float, int, float]] = []
    ok, acc, err, ov = thinning_offer_cpu(
        tr, 0.1, 0, 0.2, 2.0, 0.2, 0.05, 0.4, 1.0e5, log_out=log_buf, max_log=1
    )
    assert ok and acc and err == 0 and not ov and len(log_buf) == 1
    # Monotonicity violation -> err 27
    ok_m, _, err_m, _ = thinning_offer_cpu(tr, 0.05, 0, 0.2, 2.0, 0.2, 0.5, 0.4, 1.0e5)
    assert not ok_m and err_m == ERR_THINNED_TIME_NONMONOTONIC
    # Local support violation -> err 28
    ok_l, _, err_l, _ = thinning_offer_cpu(tr, 0.2, 0, 1.0, 2.0, 0.2, 0.5, 0.4, 1.0e5)
    assert not ok_l and err_l == ERR_SUPPORT_BOUND_VIOLATION
    # Reverse support violation -> err 28 (reverse_ratio = reverse_rate / upper_bound > 1e5)
    ok_r, _, err_r, _ = thinning_offer_cpu(tr, 0.2, 0, 0.1, 2.0, 3.0e5, 0.5, 0.4, 1.0e5)
    assert not ok_r and err_r == ERR_SUPPORT_BOUND_VIOLATION

    # 3. Reversible mark-switch & imposed direction-tape CPU references (cycle heat == 0, err 29)
    base = build_minimal_swimmer_ir(include_site_classes=True)
    ir_d = _make_hook_d_ir(base, max_ring_sites=16, refresh_streams_per_shaft=2)
    assert ir_d.switch_rings is not None
    sr = ir_d.switch_rings
    kb_pJ = ir_d.capacitor.kb_pJ

    ok_e, sw_e, st1, rec_e, q_e, err_e = eval_reversible_mark_switch_cpu(
        sr, 0, 8, 0, +1, 0.01, entry_bound_rate_s=6.0, exit_bound_rate_s=6.0, kb_t_pJ=kb_pJ
    )
    assert ok_e and sw_e and st1 == 1 and rec_e == 1 and err_e == 0
    ok_x, sw_x, st0, rec_x, q_x, err_x = eval_reversible_mark_switch_cpu(
        sr, 0, 8, 1, -1, 0.01, entry_bound_rate_s=6.0, exit_bound_rate_s=6.0, kb_t_pJ=kb_pJ
    )
    assert ok_x and sw_x and st0 == 0 and rec_x == -1 and err_x == 0
    assert (q_e + q_x) == pytest.approx(0.0, abs=1e-18)

    # Ceiling violation -> err 22
    ok_b, _, _, _, _, err_b = eval_reversible_mark_switch_cpu(
        sr, 0, 8, 0, +1, 0.01, entry_bound_rate_s=0.5, exit_bound_rate_s=6.0, kb_t_pJ=kb_pJ
    )
    assert not ok_b and err_b == 22

    # Imposed direction-tape replays donor cycle bit-for-bit & refuses invalid transition (err 29)
    tape_seq = np.array([rec_e, rec_x], dtype=np.int32)
    ok_i0, sw_i0, st_i1, qi0, err_i0 = eval_imposed_direction_tape_cpu(
        tape_seq, 0, sr, 0, 8, 0, kb_t_pJ=kb_pJ
    )
    ok_i1, sw_i1, st_i0, qi1, err_i1 = eval_imposed_direction_tape_cpu(
        tape_seq, 1, sr, 0, 8, st_i1, kb_t_pJ=kb_pJ
    )
    assert ok_i0 and sw_i0 and st_i1 == 1 and qi0 == q_e and err_i0 == 0
    assert ok_i1 and sw_i1 and st_i0 == 0 and qi1 == q_x and err_i1 == 0
    # Replaying +1 while already in state 1 fails closed with ERR_DIRECTION_TAPE_INVALID = 29
    ok_bad, _, _, _, err_bad = eval_imposed_direction_tape_cpu(
        np.array([1], dtype=np.int32), 0, sr, 0, 8, 1, kb_t_pJ=kb_pJ
    )
    assert not ok_bad and err_bad == ERR_DIRECTION_TAPE_INVALID


def test_d560_external_review_fixes_p0_p1() -> None:
    """Regression coverage for all 6 D560 external review findings (4 P0 + 2 P1)."""
    base = build_minimal_swimmer_ir(include_site_classes=True)
    ir_c = _make_hook_c_ir(base)
    assert ir_c.verify().ok and ir_c.discrete_jumps is not None
    dj = ir_c.discrete_jumps

    # --- P0 #1: with_reaction_rate_scale propagates to Hook C + verify catches drift/tampering ---
    rx0_id = int(dj.parent_rxn_id[0])
    rx0_name = ir_c.reactions[rx0_id].name
    ir_c_2x = ir_c.with_reaction_rate_scale((rx0_name,), 2.0)
    assert ir_c_2x.verify().ok and ir_c_2x.discrete_jumps is not None
    assert ir_c_2x.sha256 != ir_c.sha256
    assert render_graph_header(ir_c_2x) != render_graph_header(ir_c)
    dj2 = ir_c_2x.discrete_jumps
    for e in range(dj.n_jump_channels):
        exp = (2.0 if int(dj.parent_rxn_id[e]) == rx0_id else 1.0) * float(dj.rate_const[e])
        assert float(dj2.rate_const[e]) == pytest.approx(exp, rel=1e-14, abs=0.0)
    # First jump time halves when channel 0 rate doubles
    p0_c = np.full(ir_c.n_ports, 100.0, dtype=np.float64)
    g_act = np.full(dj.n_activity_groups, 0.4, dtype=np.float64)
    wf = np.ones((ir_c.n_classes, 2), dtype=np.float64)
    r1 = eval_jump_channel_propensity(
        dj, 0, ir_c.signal0, p0_c, dj.initial_copies, g_act, workload_factor=wf, signaling=ir_c
    )
    r2 = eval_jump_channel_propensity(
        dj2, 0, ir_c_2x.signal0, p0_c, dj2.initial_copies, g_act,
        workload_factor=wf, signaling=ir_c_2x,
    )
    assert r2 == pytest.approx(2.0 * r1, rel=1e-14)
    rem_init = np.full(dj.n_jump_channels, 1.0e9, dtype=np.float64)
    rem_init[0] = 0.001 * r1

    def _zero_rhs(_x: np.ndarray, _p: np.ndarray) -> np.ndarray:
        return np.zeros(ir_c.n_internal + ir_c.n_ports, dtype=np.float64)

    s1 = step_hybrid_discrete_jump_cpu(
        dj, h_chem=0.01, x=ir_c.signal0.copy(), p_mid=p0_c, copies=dj.initial_copies.copy(),
        remaining=rem_init.copy(), fired=np.zeros(dj.n_jump_channels, dtype=np.uint32),
        prng_key=7, signal_mu=ir_c.signal_mu, port_external=ir_c.port_external,
        gibbs_scale=ir_c.capacitor.gibbs_scale, eval_cont_rhs=_zero_rhs,
        eval_group_modifiers=lambda _x, _p: (g_act, wf, 1.0), max_jump_log=4, signaling=ir_c,
    )
    s2 = step_hybrid_discrete_jump_cpu(
        dj2, h_chem=0.01, x=ir_c_2x.signal0.copy(), p_mid=p0_c, copies=dj2.initial_copies.copy(),
        remaining=rem_init.copy(), fired=np.zeros(dj2.n_jump_channels, dtype=np.uint32),
        prng_key=7, signal_mu=ir_c_2x.signal_mu, port_external=ir_c_2x.port_external,
        gibbs_scale=ir_c_2x.capacitor.gibbs_scale, eval_cont_rhs=_zero_rhs,
        eval_group_modifiers=lambda _x, _p: (g_act, wf, 1.0), max_jump_log=4, signaling=ir_c_2x,
    )
    assert len(s1.jump_log) >= 1 and len(s2.jump_log) >= 1
    assert s2.jump_log[0][1] == 0 and s1.jump_log[0][1] == 0
    assert s2.jump_log[0][0] == pytest.approx(0.5 * s1.jump_log[0][0], rel=1e-12)

    # Single-sided forward rate tampering & parent-reaction drift must fail closed
    tampered_rc = dj.rate_const.copy()
    tampered_rc[0] *= 2.0
    ir_tampered = replace(ir_c, discrete_jumps=replace(dj, rate_const=tampered_rc))._rehash()
    rep_t = ir_tampered.verify()
    assert not rep_t.ok and any("detailed-balance" in e or "disagrees" in e for e in rep_t.errors)

    # Undeclared site-pair omission fails closed; explicit omitted_site_pair_rxn_ids passes & logs
    sr_r = base.signal_roles
    om_pair = (sr_r.write_first + 2, sr_r.write_first + 3)
    ir_om_ok = _make_hook_c_ir(base, omitted_site_pair_rxn_ids=om_pair)
    rep_om_ok = ir_om_ok.verify()
    assert rep_om_ok.ok and any("omitted" in n for n in rep_om_ok.notes)
    ir_om_silent = replace(
        ir_om_ok,
        discrete_jumps=replace(ir_om_ok.discrete_jumps, omitted_site_pair_rxn_ids=()),  # type: ignore[arg-type]
    )._rehash()
    assert not ir_om_silent.verify().ok

    # --- P0 #2: Hook C Python propensity matches CUDA activity-factor formula ON and OFF ---
    sig = ir_c.signaling
    assert sig.activity_factor_enabled
    a_val = 0.4
    r_off_w = eval_jump_channel_propensity(
        dj, 0, ir_c.signal0, p0_c, dj.initial_copies, g_act,
        workload_factor=wf, apply_activity_factor=False,
    )
    r_on_w = eval_jump_channel_propensity(
        dj, 0, ir_c.signal0, p0_c, dj.initial_copies, g_act,
        workload_factor=wf, signaling=ir_c,
    )
    exp_af_w = (sig.write_k_act + 1.0 - sig.basal_act) / (sig.write_k_act + 1.0 - a_val)
    assert r_on_w == pytest.approx(r_off_w * exp_af_w, rel=1e-14)
    ch_erase = next(e for e in range(dj.n_jump_channels) if int(dj.direction[e]) == 1)
    r_off_e = eval_jump_channel_propensity(
        dj, ch_erase, ir_c.signal0, p0_c, dj.initial_copies, g_act,
        workload_factor=wf, apply_activity_factor=False,
    )
    r_on_e = eval_jump_channel_propensity(
        dj, ch_erase, ir_c.signal0, p0_c, dj.initial_copies, g_act,
        workload_factor=wf, signaling=ir_c,
    )
    exp_af_e = (sig.erase_k_act + sig.basal_act) / (sig.erase_k_act + a_val)
    assert r_on_e == pytest.approx(r_off_e * exp_af_e, rel=1e-14)

    # --- P0 #3: Strict motor tape dict preservation, duration/shaft/mode & schedule validation ---
    ir_d = _make_hook_d_ir(base, max_ring_sites=16, refresh_streams_per_shaft=2)
    base_tape = generate_tapes_philox_cpu(
        [11, 22], seconds=0.125, spec=PhiloxTapeSpec(bound_rate_s=6.0, n_shafts=5)
    )
    base_dict = dict(base_tape)
    assert "exit_bound_rate_s" in base_dict and base_dict["exit_bound_rate_s"] is None
    assert base_dict["event_mode"] == "baseline" and base_dict["n_shafts"] == 5
    assert base_dict["duration_s"] == pytest.approx(0.125)
    assert PrecomputedTapes.from_dict(base_dict).exit_bound_rate_s is None
    # Baseline tape converted to dict MUST NOT default to positive exit_bound_rate_s on Hook D!
    with pytest.raises(ValueError, match="exit_bound_rate_s"):
        resolve_proposal_bounds(
            ir_d,
            np.array([int(PolicyMode.REVERSIBLE_MARK_SWITCH)] * 2, dtype=np.int32),
            precomputed_tapes=base_dict,
        )
    # Mismatched duration (125 ms tape on 250 ms run) and mismatched n_shafts (1 vs 5) refused
    import cells.execution.cuda_fused.engine as _eng_mod

    eng_stub = object.__new__(FusedCudaEngine)
    eng_stub.ir = ir_d
    eng_stub.default_world = WorldFieldParams.constant_bath(18.5)
    eng_stub._has_explicit_default_world = True
    rev_125 = generate_tapes_philox_cpu(
        [11, 22],
        seconds=0.125,
        spec=PhiloxTapeSpec(bound_rate_s=6.0, exit_bound_rate_s=6.0, n_shafts=5),
    )
    with pytest.raises(ValueError, match="duration_s|n_issues|kicks"):
        eng_stub._validate_inputs(
            B=2, n_issues=20, n_frames=40, world=None, bath_uM=None,
            signs_arr=np.zeros(2, dtype=np.int32), seed_x=None, seed_delta=None,
            pol_arr=np.full(2, int(PolicyMode.REVERSIBLE_MARK_SWITCH), dtype=np.int32),
            imposed=None, levels=None, chebyshev_tables=None, table_ids=None,
            precomputed_tapes=rev_125, tape_spec=None,
        )
    tape_1sh = generate_tapes_philox_cpu(
        [11, 22],
        seconds=0.125,
        spec=PhiloxTapeSpec(bound_rate_s=6.0, exit_bound_rate_s=6.0, n_shafts=1),
    )
    with pytest.raises(ValueError, match="n_shafts"):
        eng_stub._validate_inputs(
            B=2, n_issues=10, n_frames=20, world=None, bath_uM=None,
            signs_arr=np.zeros(2, dtype=np.int32), seed_x=None, seed_delta=None,
            pol_arr=np.full(2, int(PolicyMode.REVERSIBLE_MARK_SWITCH), dtype=np.int32),
            imposed=None, levels=None, chebyshev_tables=None, table_ids=None,
            precomputed_tapes=tape_1sh, tape_spec=None,
        )
    # Schedule-bound DirectionTapeBundle catches equal-length cross-cell swap unless opted in
    m_a = np.array([[0.01, 0.0, 1.0, 0.2, 0.1, 1.0, 0.5], [0.05, 0.0, -1.0, 0.3, 0.0, 0.0, 0.0]])
    m_b = np.array([[0.01, 1.0, 1.0, 0.2, 0.1, 1.0, 0.5], [0.05, 1.0, -1.0, 0.3, 0.0, 0.0, 0.0]])
    dt_bound = DirectionTapeBundle(
        tapes=(np.array([1, -1], dtype=np.int32), np.array([1, -1], dtype=np.int32)),
        bound_rate_s=6.0, exit_bound_rate_s=6.0, n_shafts=5,
        issue_dt_s=0.0125, n_issues=10, duration_s=0.125,
        event_schedules=(extract_mark_schedule(m_a), extract_mark_schedule(m_b)),
    )
    assert DirectionTapeBundle.from_dict(dt_bound.to_dict()).schedule_fingerprints == (
        dt_bound.schedule_fingerprints
    )
    dt_swapped = dt_bound.select([1, 0])
    # Equal event count (2 == 2) but shaft 1 != shaft 0 -> refused by default
    with pytest.raises(ValueError, match="shaft mismatch"):
        validate_direction_tape_schedules(dt_swapped.event_schedules or (), [m_a, m_b])
    validate_direction_tape_schedules(
        dt_swapped.event_schedules or (), [m_a, m_b], allow_cross_schedule_intervention=True
    )
    # CPU reference eval_imposed_direction_tape_cpu also enforces schedule identity
    assert ir_d.switch_rings is not None
    ok_mm, _, _, _, err_mm = eval_imposed_direction_tape_cpu(
        dt_swapped.tapes[0], 0, ir_d.switch_rings, 0, 4, 0,
        event_time_s=0.01, mark_token=1,
        expected_schedule=dt_swapped.event_schedules[0],  # type: ignore[index]
    )
    assert not ok_mm and err_mm == ERR_DIRECTION_TAPE_INVALID
    ok_opt, sw_opt, st_opt, _, err_opt = eval_imposed_direction_tape_cpu(
        dt_swapped.tapes[0], 0, ir_d.switch_rings, 0, 4, 0,
        event_time_s=0.01, mark_token=1,
        expected_schedule=dt_swapped.event_schedules[0],  # type: ignore[index]
        allow_cross_schedule_intervention=True,
    )
    assert ok_opt and sw_opt and st_opt == 1 and err_opt == 0
    # Engine pre-launch rejects swapped schedule (accepts with allow_cross_schedule_intervention)
    pt_ab = PrecomputedTapes(
        rev_125.headings, [m_a, m_b], rev_125.kicks, rev_125.noise,
        bound_rate_s=6.0, exit_bound_rate_s=6.0, n_shafts=5, issue_dt_s=0.0125, n_issues=10,
    )
    with pytest.raises(ValueError, match="shaft mismatch"):
        eng_stub._validate_inputs(
            B=2, n_issues=10, n_frames=20, world=None, bath_uM=None,
            signs_arr=np.zeros(2, dtype=np.int32), seed_x=None, seed_delta=None,
            pol_arr=np.full(2, int(PolicyMode.IMPOSED_DIRECTION_TAPE), dtype=np.int32),
            imposed=None, levels=None, chebyshev_tables=None, table_ids=None,
            precomputed_tapes=pt_ab, tape_spec=None, direction_tape=dt_swapped,
        )
    eng_stub._validate_inputs(
        B=2, n_issues=10, n_frames=20, world=None, bath_uM=None,
        signs_arr=np.zeros(2, dtype=np.int32), seed_x=None, seed_delta=None,
        pol_arr=np.full(2, int(PolicyMode.IMPOSED_DIRECTION_TAPE), dtype=np.int32),
        imposed=None, levels=None, chebyshev_tables=None, table_ids=None,
        precomputed_tapes=pt_ab, tape_spec=None, direction_tape=dt_swapped,
        allow_cross_schedule_intervention=True,
    )
    sliced_m = _eng_mod._slice_direction_tapes(dt_bound.to_dict(), np.array([1]))
    assert isinstance(sliced_m, dict) and sliced_m["event_schedules"]

    # --- P0 #4: Study-mode audit completeness (no zero-fill) + SwitchRingSpec reciprocal logs ---
    ir_bd = _make_hook_d_ir(_make_hook_b_ir(base, viscoelastic=True), max_ring_sites=16)
    sx, sd = ir_bd.signal0.copy(), ir_bd.start_delta.copy()
    fv = np.zeros((1, len(VIEW_ROW)), dtype=np.float64)
    fv[0, VIEW_ROW["voltage_mV"]] = ir_bd.capacitor.v0 * 1000.0
    fv[0, VIEW_ROW["minimum_energy_ratio"]] = 5.0
    fv[0, VIEW_ROW["minimum_biochemical_uM"]] = float(np.min(sx))
    fv[0, VIEW_ROW["shaft_work_pJ"]] = 1.5
    fv[0, VIEW_ROW["fluid_heat_pJ"]] = 1.0
    fv[0, VIEW_ROW["body_heat_pJ"]] = -1.5
    fv[0, VIEW_ROW["bath_pJ"]] = 0.0
    z_ext = np.zeros((1, ir_bd.n_reactions), dtype=np.float64)
    z_cyc = np.zeros((1, ir_bd.n_cycles), dtype=np.float64)
    # Row 1: Complete study audit passes cleanly with zero unmeasured checks
    aud_ok = ir_bd.audit_batch(
        sx, sd, fv, sd[None, :], sx[None, :], z_ext, final_cycles=z_cyc,
        mode="study", view_row=VIEW_ROW,
        hinge_heat_pJ=np.array([0.3]), elastic_storage_pJ=np.array([0.2]),
        switch_heat_pJ=np.array([0.05]), switch_dG_pJ=np.array([-0.05]),
    )
    assert aud_ok.passed and aud_ok.unmeasured_checks == ()
    # Row 2: Missing Hook D partner (never zero-filled!) fails study audit
    aud_miss_d = ir_bd.audit_batch(
        sx, sd, fv, sd[None, :], sx[None, :], z_ext, final_cycles=z_cyc,
        mode="study", view_row=VIEW_ROW,
        hinge_heat_pJ=np.array([0.3]), elastic_storage_pJ=np.array([0.2]),
        switch_heat_pJ=np.array([0.05]), switch_dG_pJ=None,
    )
    assert not aud_miss_d.passed and "switch_ring_heat_pJ" in aud_miss_d.unmeasured_checks
    # Row 3: Missing Hook B elastic_storage_pJ (never zero-filled!) fails study audit
    aud_miss_b = ir_bd.audit_batch(
        sx, sd, fv, sd[None, :], sx[None, :], z_ext, final_cycles=z_cyc,
        mode="study", view_row=VIEW_ROW,
        hinge_heat_pJ=np.array([0.3]), elastic_storage_pJ=None,
        switch_heat_pJ=np.array([0.05]), switch_dG_pJ=np.array([-0.05]),
    )
    assert not aud_miss_b.passed and "mechanical_work_pJ" in aud_miss_b.unmeasured_checks
    # Row 4: Perturbed switch_dG_pJ fails study audit
    aud_pert = ir_bd.audit_batch(
        sx, sd, fv, sd[None, :], sx[None, :], z_ext, final_cycles=z_cyc,
        mode="study", view_row=VIEW_ROW,
        hinge_heat_pJ=np.array([0.3]), elastic_storage_pJ=np.array([0.2]),
        switch_heat_pJ=np.array([0.05]), switch_dG_pJ=np.array([-0.05 + 1e-6]),
    )
    assert not aud_pert.passed
    # Sign-flipped reverse switch_log_table rejected by SwitchRingSpec.verify()
    assert ir_bd.switch_rings is not None
    bad_sl = ir_bd.switch_rings.switch_log_table.copy()
    bad_sl[:, :, 1, 1] = -bad_sl[:, :, 1, 1]
    bad_sr_spec = SwitchRingSpec.create(
        n_shafts=ir_bd.switch_rings.n_shafts,
        max_ring_sites=ir_bd.switch_rings.max_ring_sites,
        refresh_streams_per_shaft=ir_bd.switch_rings.refresh_streams_per_shaft,
        refresh_rates_s=ir_bd.switch_rings.refresh_rates_s,
        ring_weight_table=ir_bd.switch_rings.ring_weight_table,
        switch_rate_table=ir_bd.switch_rings.switch_rate_table,
        switch_log_table=bad_sl,
        entry_bound_rate_s=ir_bd.switch_rings.entry_bound_rate_s,
        exit_bound_rate_s=ir_bd.switch_rings.exit_bound_rate_s,
    )
    sr_errs = bad_sr_spec.verify(ir_bd.n_shafts)
    assert sr_errs and any("cycle heat" in e or "disagrees" in e for e in sr_errs)

    # --- P1 #5: Hook A [0, 1] activity bounds on quadratic overshoot (0.959, 0.999, 0.999) ---
    # f(u) = 0.959 + 0.12*u - 0.08*u^2 -> f(0)=0.959, f(0.5)=0.999, f(1)=0.999, f(0.75)=1.004 > 1
    deg = 2
    n_terms = math.comb(deg + 3, 3)
    coeffs = np.zeros((1, 1, 1, 3, n_terms), dtype=np.float64)
    idx_map: dict[tuple[int, int, int], int] = {}
    ti = 0
    for ii in range(deg + 1):
        for jj in range(deg + 1 - ii):
            for kk in range(deg + 1 - ii - jj):
                idx_map[(ii, jj, kk)] = ti
                ti += 1
    for c_i in range(3):
        coeffs[0, 0, 0, c_i, idx_map[(0, 0, 0)]] = 0.959
        coeffs[0, 0, 0, c_i, idx_map[(1, 0, 0)]] = 0.12
        coeffs[0, 0, 0, c_i, idx_map[(2, 0, 0)]] = -0.08
    p_ov = np.array([0.75, 0.5, 0.5], dtype=np.float64)
    assert eval_poly3d_horner(coeffs[0, 0, 0, 0], deg, 0.75, 0.5, 0.5) == pytest.approx(1.004)
    cw_u = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
    lut_fc = CoupledActivityLutSpec.create(
        bins=1, degree=deg, domain_min=0.0, bin_step=1.0, coeffs=coeffs,
        fallback_mode=CoupledActivityFallbackMode.FAIL_CLOSED,
    )
    with pytest.raises(ValueError, match=str(ERR_LUT_OUT_OF_DOMAIN)):
        eval_coupled_activity_lut(p_ov, lut_fc)
    lut_cl = CoupledActivityLutSpec.create(
        bins=1, degree=deg, domain_min=0.0, bin_step=1.0, coeffs=coeffs,
        fallback_mode=CoupledActivityFallbackMode.CLAMP_BOUNDARY,
    )
    assert np.all(eval_coupled_activity_lut(p_ov, lut_cl) == 1.0)
    lut_ap = CoupledActivityLutSpec.create(
        bins=1, degree=deg, domain_min=0.0, bin_step=1.0, coeffs=coeffs,
        fallback_mode=CoupledActivityFallbackMode.ANALYTIC_PAIR,
        correlation_rho=0.25, class_weights=cw_u,
    )
    a_ap = eval_coupled_activity_lut(p_ov, lut_ap)
    assert np.all((a_ap >= 0.0) & (a_ap <= 1.0))
    assert a_ap[0] == pytest.approx(eval_coupled_activity_fallback(p_ov, 0, lut_ap), abs=1e-15)

    # --- P1 #6: Hook B 2nd-order midpoint shape predictor achieves ~4.0x convergence ---
    base_ns = build_minimal_swimmer_ir(include_site_classes=False)
    ir_bv = _make_hook_b_ir(base_ns, viscoelastic=True)
    assert ir_bv.stokes_pivot is not None
    cap, mot = ir_bv.capacitor, ir_bv.motor
    for cmode in ("direct", "mask_averaged"):
        spec_m = replace(ir_bv.stokes_pivot, coupling_mode=cmode)
        t_horizon = float(spec_m.viscoelastic_tau_s)

        def _run_n(n_steps: int, sp: StokesPivotSpec = spec_m, th: float = t_horizon) -> np.ndarray:
            dt_s = th / float(n_steps)
            x = np.zeros(3, dtype=np.float64)
            h = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            t = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            sh = np.array([0.05, -0.03], dtype=np.float64)
            for _ in range(n_steps):
                x, h, t, sh, _, _, _ = stokes_pivot_midpoint_step(
                    x, h, t, sh, [1, 0, 1, 0, 0],
                    drv_start=6.0, h_free_start_mM=1e-4, drv_mid=6.0, h_free_mid_mM=1e-4,
                    dt=dt_s, spec=sp, attempt_s=mot.attempt_s, intermediate=mot.intermediate,
                    pause_factor=mot.pause_factor, angle=mot.angle, ions=cap.ions, kb_pJ=cap.kb_pJ,
                )
            return sh

        sh_ref = _run_n(128)
        errs = [float(np.linalg.norm(_run_n(n) - sh_ref)) for n in (4, 8, 16, 32)]
        ratios = [errs[i] / errs[i + 1] for i in range(len(errs) - 1)]
        assert all(3.7 <= r <= 4.4 for r in ratios), f"{cmode} ratios={ratios}"

    # --- D576 Branch C (#1a & #1b): Calibration metadata, horizon/exact marks, full finish ---
    from cells.execution.cuda_fused.engine import BatchResult, MultiGpuFusedEngine

    t25_11 = generate_tapes_philox_cpu(
        [11], seconds=0.025, spec=PhiloxTapeSpec(bound_rate_s=12.0, n_shafts=5, issue_dt_s=0.0125)
    )
    t25_22 = generate_tapes_philox_cpu(
        [22], seconds=0.025, spec=PhiloxTapeSpec(bound_rate_s=12.0, n_shafts=5, issue_dt_s=0.0125)
    )
    t50_11 = generate_tapes_philox_cpu(
        [11], seconds=0.050, spec=PhiloxTapeSpec(bound_rate_s=12.0, n_shafts=5, issue_dt_s=0.025)
    )
    t1sh_11 = generate_tapes_philox_cpu(
        [11], seconds=0.025, spec=PhiloxTapeSpec(bound_rate_s=12.0, n_shafts=1, issue_dt_s=0.0125)
    )
    t25_11_1d = PrecomputedTapes(
        t25_11.headings[0], t25_11.marks[0], t25_11.kicks[0], t25_11.noise[0],
        bound_rate_s=12.0, n_shafts=5, issue_dt_s=0.0125, n_issues=2, duration_s=0.025,
    )
    t25_22_1d = PrecomputedTapes(
        t25_22.headings[0], t25_22.marks[0], t25_22.kicks[0], t25_22.noise[0],
        bound_rate_s=12.0, n_shafts=5, issue_dt_s=0.0125, n_issues=2, duration_s=0.025,
    )
    asm_ok = _eng_mod._assemble_key_tapes([11, 22], {11: t25_11_1d, 22: t25_22_1d})
    assert isinstance(asm_ok, PrecomputedTapes)
    assert asm_ok.n_shafts == 5 and asm_ok.n_issues == 2 and asm_ok.event_mode == "baseline"
    assert asm_ok.issue_dt_s == pytest.approx(0.0125, rel=0.0, abs=1e-15)
    assert asm_ok.duration_s == pytest.approx(0.025, rel=0.0, abs=1e-15)
    # Batch-1 PrecomputedTapes and dict inputs also preserve all metadata
    asm_b1 = _eng_mod._assemble_key_tapes([11, 22], {11: t25_11, 22: t25_22})
    assert isinstance(asm_b1, PrecomputedTapes) and asm_b1.n_shafts == 5 and asm_b1.n_issues == 2
    dict_no_bound = {
        "headings": t1sh_11.headings[0], "marks": t1sh_11.marks[0],
        "kicks": t1sh_11.kicks[0], "noise": t1sh_11.noise[0],
        "n_shafts": 1, "issue_dt_s": 0.0125, "n_issues": 2, "duration_s": 0.025,
    }
    asm_dict = _eng_mod._assemble_key_tapes([11], {11: dict_no_bound})
    assert isinstance(asm_dict, dict) and asm_dict["n_shafts"] == 1 and asm_dict["n_issues"] == 2
    # Mixed-shaft and mixed tagged/untagged key dicts are refused
    with pytest.raises(ValueError, match="n_shafts"):
        _eng_mod._assemble_key_tapes([11, 22], {11: t25_11, 22: t1sh_11})
    raw_22 = (t25_22.headings[0], t25_22.marks[0], t25_22.kicks[0], t25_22.noise[0])
    with pytest.raises(ValueError, match="bound_rate_s|untagged"):
        _eng_mod._assemble_key_tapes([11, 22], {11: t25_11_1d, 22: raw_22})

    # Calibration (single-GPU and multi-GPU, fresh & flat_donors) refuses mismatched donors
    # and preserves full PrecomputedTapes metadata on both donor and imposed-branch runs
    cal_seen: list[PrecomputedTapes] = []

    def _stub_run_for_cal(self_eng, **kw):
        n_b = len(kw["keys"])
        n_iss, n_fr, st_t, _, hp = _eng_mod.validate_clocks(kw.get("seconds", 25.0))
        pol_a = np.ascontiguousarray(
            [int(parse_policy_mode(p)) for p in kw["policies"]], dtype=np.int32
        )
        sg_a = np.ascontiguousarray(kw["signs"], dtype=np.int32)
        prim = self_eng.primary if isinstance(self_eng, MultiGpuFusedEngine) else self_eng
        prim._validate_inputs(
            B=n_b, n_issues=n_iss, n_frames=n_fr, world=kw.get("world"),
            bath_uM=kw.get("bath_uM"), signs_arr=sg_a, seed_x=kw.get("seed_x"),
            seed_delta=kw.get("seed_delta"), pol_arr=pol_a, imposed=kw.get("imposed"),
            levels=None, chebyshev_tables=None, table_ids=None,
            precomputed_tapes=kw.get("precomputed_tapes"), tape_spec=kw.get("tape_spec"),
            proposal_bound_rate_s=kw.get("proposal_bound_rate_s"),
            allow_per_cell_bath_override=bool(kw.get("_allow_per_cell_bath_override", False)),
            step_ticks=st_t, h_phys=hp,
        )
        pt_in = kw.get("precomputed_tapes")
        assert isinstance(pt_in, PrecomputedTapes)
        cal_seen.append(pt_in)
        return BatchResult(
            final_view=np.zeros((n_b, 66)), final_delta=np.zeros((n_b, base.n_pools)),
            final_x=np.zeros((n_b, base.n_internal)), final_cycles=np.zeros((n_b, base.n_cycles)),
            final_extents=None, final_heat=np.zeros((n_b, 3)), final_low=np.zeros(n_b),
            events=None, proposed=np.full((n_b, n_iss + 1, base.n_shafts), 2.0),
            applied=None, frames_low=None, frames_view=None, frames_delta=None,
            frames_x=None, frames_cycles=None, frames_extents=None,
            err_codes=np.zeros(n_b, dtype=np.int32), timings_ms={"wall_ms": 0.1},
        )

    eng_cal = object.__new__(FusedCudaEngine)
    eng_cal.ir = base
    eng_cal.default_world = WorldFieldParams.constant_bath(18.5)
    eng_cal._has_explicit_default_world = True
    mg_cal = object.__new__(MultiGpuFusedEngine)
    mg_cal.primary = eng_cal
    mg_cal.devices = (0, 1)
    with pytest.MonkeyPatch.context() as mp_cal:
        mp_cal.setattr(FusedCudaEngine, "run_trajectories", _stub_run_for_cal)
        mp_cal.setattr(MultiGpuFusedEngine, "run_trajectories", _stub_run_for_cal)
        for runner_obj in (eng_cal, mg_cal):
            for bad_map, pat in (
                ({11: t50_11}, "issue_dt_s|duration_s"),
                ({11: t1sh_11}, "n_shafts"),
                ({11: dict_no_bound}, "n_shafts"),
                ({11: t25_11, 22: t1sh_11}, "n_shafts"),
                ({11: t25_11_1d, 22: raw_22}, "bound_rate_s|untagged"),
            ):
                k_req = list(bad_map.keys())
                n_before_cal = len(cal_seen)
                with pytest.raises(ValueError, match=pat):
                    runner_obj.calibrate_chebyshev_tables(
                        k_req, seconds=0.025, precomputed_key_tapes=bad_map,
                    )
                assert len(cal_seen) == n_before_cal
            # Valid fresh donor + imposed branches
            cal_seen.clear()
            tabs_ok, _ = runner_obj.calibrate_chebyshev_tables(
                [11, 22], seconds=0.025, precomputed_key_tapes={11: t25_11, 22: t25_22},
            )
            assert len(tabs_ok) == 2 and len(cal_seen) == 2
            for pt_seen in cal_seen:
                assert pt_seen.n_shafts == 5 and pt_seen.n_issues == 2
                assert pt_seen.issue_dt_s == pytest.approx(0.0125, rel=0.0, abs=1e-15)
                assert pt_seen.duration_s == pytest.approx(0.025, rel=0.0, abs=1e-15)
            # Reused flat_donors still validates & preserves metadata on imposed branches
            cal_seen.clear()
            flat_d = {11: np.full((3, 5), 2.0), 22: np.full((3, 5), 2.0)}
            with pytest.raises(ValueError, match="issue_dt_s|duration_s"):
                runner_obj.calibrate_chebyshev_tables(
                    [11], seconds=0.025, flat_donors={11: flat_d[11]},
                    precomputed_key_tapes={11: t50_11},
                )
            tabs_fd, _ = runner_obj.calibrate_chebyshev_tables(
                [11, 22], seconds=0.025, flat_donors=flat_d,
                precomputed_key_tapes={11: t25_11_1d, 22: t25_22_1d},
            )
            assert len(tabs_fd) == 2 and len(cal_seen) == 1 and cal_seen[0].n_shafts == 5

    # Finding 2b: calibrate_chebyshev_tables rank-2 per-cell initial states & extra kwargs
    ir_cal_full = _make_hook_d_ir(
        _make_hook_c_ir(_make_hook_b_ir(_make_hook_a_ir(base), viscoelastic=True)),
        max_ring_sites=56,
        refresh_streams_per_shaft=0,
        prng_base=64,
    )
    assert ir_cal_full.discrete_jumps is not None
    eng_cal_f = object.__new__(FusedCudaEngine)
    eng_cal_f.ir = ir_cal_full
    eng_cal_f.default_world = WorldFieldParams.constant_bath(18.5)
    eng_cal_f._has_explicit_default_world = True
    mg_cal_f = object.__new__(MultiGpuFusedEngine)
    mg_cal_f.primary = eng_cal_f
    mg_cal_f.devices = (0, 1)
    cal_kw_calls: list[dict[str, object]] = []

    def _stub_run_for_cal_r2(self, **kw):
        n_b = len(kw["keys"])
        n_iss = int(round(float(kw["seconds"]) / 0.0125))
        cal_kw_calls.append(dict(kw))
        return BatchResult(
            final_view=np.zeros((n_b, 66)),
            final_delta=np.zeros((n_b, ir_cal_full.n_pools)),
            final_x=np.zeros((n_b, ir_cal_full.n_internal)),
            final_cycles=np.zeros((n_b, ir_cal_full.n_cycles)),
            final_extents=None,
            final_heat=np.zeros((n_b, 3)),
            final_low=np.zeros(n_b),
            events=None,
            proposed=np.full((n_b, n_iss + 1, ir_cal_full.n_shafts), 2.0),
            applied=None,
            frames_low=None,
            frames_view=None,
            frames_delta=None,
            frames_x=None,
            frames_cycles=None,
            frames_extents=None,
            err_codes=np.zeros(n_b, dtype=np.int32),
            timings_ms={"wall_ms": 0.1},
        )

    sx_c2 = np.repeat(ir_cal_full.signal0[None, :], 2, axis=0)
    sx_c2[0, 0] *= 1.07
    sx_c2[1, 0] *= 0.91
    sd_c2 = np.repeat(ir_cal_full.start_delta[None, :], 2, axis=0)
    sd_c2[0, 0] += 0.015
    sd_c2[1, 0] -= 0.02
    rs_c2 = np.array([[1, 0, 1, 0, 0], [0, 1, 0, 1, 1]], dtype=np.int32)
    ms_c2 = np.zeros((2, 5), dtype=np.int32)
    cp_c2 = np.repeat(ir_cal_full.discrete_jumps.initial_copies[None, :], 2, axis=0)
    cp_c2[1, 0] = max(0, int(cp_c2[1, 0]) - 1)
    tan_c2 = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    shp_c2 = np.array([[0.01, -0.02], [-0.03, 0.04]], dtype=np.float64)
    flat_c1 = {11: np.full((3, 5), 2.0)}
    flat_c2 = {11: np.full((3, 5), 2.0), 22: np.full((3, 5), 2.0)}
    with pytest.MonkeyPatch.context() as mp_c2:
        mp_c2.setattr(FusedCudaEngine, "run_trajectories", _stub_run_for_cal_r2)
        mp_c2.setattr(MultiGpuFusedEngine, "run_trajectories", _stub_run_for_cal_r2)
        for runner_obj in (eng_cal_f, mg_cal_f):
            # 1) Fresh donors: Step 1 gets (2, ...), Step 2 gets repeat(..., 15, axis=0)
            cal_kw_calls.clear()
            tabs_r2, _ = runner_obj.calibrate_chebyshev_tables(
                [11, 22],
                seconds=0.025,
                seed_x=sx_c2,
                seed_delta=sd_c2,
                initial_ring_states=rs_c2,
                initial_motor_states=ms_c2,
                seed_jump_copies=cp_c2,
                initial_tangents=tan_c2,
                initial_pivot_shape=shp_c2,
            )
            assert len(tabs_r2) == 2 and len(cal_kw_calls) == 2
            c_don, c_br = cal_kw_calls
            assert c_don["keys"] == [11, 22] and len(c_br["keys"]) == 30
            assert np.array_equal(c_don["seed_x"], sx_c2)
            assert np.array_equal(c_br["seed_x"], np.repeat(sx_c2, 15, axis=0))
            assert np.array_equal(c_don["seed_delta"], sd_c2)
            assert np.array_equal(c_br["seed_delta"], np.repeat(sd_c2, 15, axis=0))
            assert np.array_equal(c_don["initial_ring_states"], rs_c2)
            assert np.array_equal(c_br["initial_ring_states"], np.repeat(rs_c2, 15, axis=0))
            assert np.array_equal(c_don["initial_motor_states"], ms_c2)
            assert np.array_equal(c_br["initial_motor_states"], np.repeat(ms_c2, 15, axis=0))
            assert np.array_equal(c_don["seed_jump_copies"], cp_c2)
            assert np.array_equal(c_br["seed_jump_copies"], np.repeat(cp_c2, 15, axis=0))
            assert np.array_equal(c_don["initial_tangents"], tan_c2)
            assert np.array_equal(c_br["initial_tangents"], np.repeat(tan_c2, 15, axis=0))
            assert np.array_equal(c_don["initial_pivot_shape"], shp_c2)
            assert np.array_equal(c_br["initial_pivot_shape"], np.repeat(shp_c2, 15, axis=0))

            # 2) Partial flat_donors: Step 1 gets ONLY row 1 (key 22), Step 2 gets all 30
            cal_kw_calls.clear()
            runner_obj.calibrate_chebyshev_tables(
                [11, 22],
                seconds=0.025,
                flat_donors=flat_c1,
                seed_x=sx_c2,
                seed_delta=sd_c2,
                initial_ring_states=rs_c2,
                seed_jump_copies=cp_c2,
                initial_tangent=tan_c2,
                initial_pivot_shape=shp_c2,
            )
            assert len(cal_kw_calls) == 2
            assert cal_kw_calls[0]["keys"] == [22]
            assert np.array_equal(cal_kw_calls[0]["seed_x"], sx_c2[[1]])
            assert np.array_equal(cal_kw_calls[0]["seed_delta"], sd_c2[[1]])
            assert np.array_equal(cal_kw_calls[0]["initial_ring_states"], rs_c2[[1]])
            assert np.array_equal(cal_kw_calls[0]["seed_jump_copies"], cp_c2[[1]])
            assert np.array_equal(cal_kw_calls[0]["initial_tangents"], tan_c2[[1]])
            assert np.array_equal(cal_kw_calls[0]["initial_pivot_shape"], shp_c2[[1]])
            assert np.array_equal(cal_kw_calls[1]["seed_x"], np.repeat(sx_c2, 15, axis=0))

            # 3) All cached flat_donors: Step 1 skipped, Step 2 gets all 30 expanded rows
            cal_kw_calls.clear()
            runner_obj.calibrate_chebyshev_tables(
                [11, 22], seconds=0.025, flat_donors=flat_c2, seed_x=sx_c2, seed_delta=sd_c2,
            )
            assert len(cal_kw_calls) == 1
            assert np.array_equal(cal_kw_calls[0]["seed_x"], np.repeat(sx_c2, 15, axis=0))
            assert np.array_equal(cal_kw_calls[0]["seed_delta"], np.repeat(sd_c2, 15, axis=0))

            # 4) Duplicate keys: identical rank-2 rows pass; differing rows fail closed (0 calls)
            cal_kw_calls.clear()
            sx_same = np.repeat(sx_c2[:1], 2, axis=0)
            runner_obj.calibrate_chebyshev_tables([11, 11], seconds=0.025, seed_x=sx_same)
            assert len(cal_kw_calls) == 2
            assert cal_kw_calls[0]["keys"] == [11]
            assert np.array_equal(cal_kw_calls[0]["seed_x"], sx_same[[0]])
            assert np.array_equal(cal_kw_calls[1]["seed_x"], np.repeat(sx_same, 15, axis=0))

            cal_kw_calls.clear()
            with pytest.raises(ValueError, match="Duplicate key 11.*conflicting seed_x"):
                runner_obj.calibrate_chebyshev_tables([11, 11], seconds=0.025, seed_x=sx_c2)
            with pytest.raises(ValueError, match="seed_x"):
                runner_obj.calibrate_chebyshev_tables(
                    [11, 22], seconds=0.025, seed_x=np.repeat(ir_cal_full.signal0[None, :], 3, 0)
                )
            with pytest.raises(ValueError, match="both initial_tangent and initial_tangents"):
                runner_obj.calibrate_chebyshev_tables(
                    [11, 22], seconds=0.025, initial_tangent=tan_c2, initial_tangents=tan_c2
                )
            with pytest.raises(ValueError, match="Non-zero initial_motor_states"):
                runner_obj.calibrate_chebyshev_tables(
                    [11, 22], seconds=0.025, initial_motor_states=[1, 0, 0, 0, 0]
                )
            assert cal_kw_calls == []
        # Missing Hook C/D/B feature refused upfront with 0 launches
        cal_kw_calls.clear()
        with pytest.raises(ValueError, match="discrete_jumps"):
            eng_cal.calibrate_chebyshev_tables([11, 22], seconds=0.025, seed_jump_copies=cp_c2)
        with pytest.raises(ValueError, match="switch_rings"):
            eng_cal.calibrate_chebyshev_tables([11, 22], seconds=0.025, initial_ring_states=rs_c2)
        with pytest.raises(ValueError, match="stokes_pivot"):
            eng_cal.calibrate_chebyshev_tables([11, 22], seconds=0.025, initial_pivot_shape=shp_c2)
        assert cal_kw_calls == []

    # #1b: Host horizon, monotonicity, 0.5 ps clock diff, exact shaft/token checks
    eng_b1 = object.__new__(FusedCudaEngine)
    eng_b1.ir = base
    eng_b1.default_world = WorldFieldParams.constant_bath(18.5)
    eng_b1._has_explicit_default_world = True

    def _val_mark(m_rows: np.ndarray, *, dt_tag: float = 0.0125, dur_tag: float | None = None):
        pt_m = PrecomputedTapes(
            np.array([[1.0, 0.0, 0.0]]), [m_rows], np.zeros((1, 2)), np.zeros((1, 3)),
            bound_rate_s=12.0, n_shafts=5, issue_dt_s=dt_tag, n_issues=2,
            duration_s=(2.0 * dt_tag if dur_tag is None else dur_tag),
        )
        return eng_b1._validate_inputs(
            B=1, n_issues=2, n_frames=4, world=None, bath_uM=None,
            signs_arr=np.zeros(1, dtype=np.int32), seed_x=None, seed_delta=None,
            pol_arr=np.array([int(PolicyMode.CLOSED_LOOP)], dtype=np.int32),
            imposed=None, levels=None, chebyshev_tables=None, table_ids=None,
            precomputed_tapes=pt_m, tape_spec=None,
        )

    # Valid: generated on-time schedule, exact-end t == 0.025 s, and simultaneous marks
    eng_b1._validate_inputs(
        B=1, n_issues=2, n_frames=4, world=None, bath_uM=None,
        signs_arr=np.zeros(1, dtype=np.int32), seed_x=None, seed_delta=None,
        pol_arr=np.array([int(PolicyMode.CLOSED_LOOP)], dtype=np.int32),
        imposed=None, levels=None, chebyshev_tables=None, table_ids=None,
        precomputed_tapes=t25_11, tape_spec=None,
    )
    _val_mark(np.array([[0.01, 0.0, 1.0, 0.5, 0.1, 1.0, 0.5],
                        [0.01, 1.0, -2.0, 0.2, 0.0, 0.0, 0.0],
                        [0.025, 4.0, 2.0, 0.3, 0.1, 1.0, 0.5]]))
    for bad_m, bad_dt, err_re in (
        (np.array([[0.026, 0.0, 1.0, 0.5, 0.1, 1.0, 0.5]]), 0.0125, "horizon"),
        (np.array([[0.015, 0.0, 1.0, 0.5, 0.1, 1.0, 0.5],
                   [0.010, 0.0, -1.0, 0.2, 0.0, 0.0, 0.0]]), 0.0125, "non-decreasing"),
        (np.array([[0.0, 0.0, 1.0, 0.5, 0.1, 1.0, 0.5]]), 0.0125, "non-positive"),
        (np.array([[0.025 + 5.0e-13, 0.0, 1.0, 0.5, 0.1, 1.0, 0.5]]), 0.0125, "horizon"),
        (np.array([[0.010, 0.0, 1.0, 0.5, 0.1, 1.0, 0.5]]), 0.0125 + 5.0e-13, "issue_dt_s"),
        (np.array([[0.010, 0.9999999999999999, 1.0, 0.5, 0.1, 1.0, 0.5]]), 0.0125, "shaft"),
        (np.array([[0.010, 0.0, 0.5, 0.5, 0.1, 1.0, 0.5]]), 0.0125, "token"),
        (np.array([[0.010, 0.0, 0.0, 0.5, 0.1, 1.0, 0.5]]), 0.0125, "token"),
    ):
        with pytest.raises(ValueError, match=err_re):
            _val_mark(bad_m, dt_tag=bad_dt)
    with pytest.raises(ValueError, match="shaft"):
        extract_mark_schedule(np.array([[0.01, 0.9999999999999999, 1.0]]))
    with pytest.raises(ValueError, match="token"):
        extract_mark_schedule(np.array([[0.01, 0.0, 0.5]]))

    # #1b: Full-length FusedCudaSession.finish() fails closed if completed_marks != m_tot
    from cells.execution.cuda_fused.session import FusedCudaSession

    cm_stub: list[int] = [0]

    class _MinSessDll:
        def cells_cf_session_finish(self, _h, *args):
            np.ctypeslib.as_array(args[20], shape=(1,))[:] = 0
            np.ctypeslib.as_array(args[21], shape=(4,))[:] = [0.1, 0.0, 0.2, 0.1]
            np.ctypeslib.as_array(args[35], shape=(1,))[:] = cm_stub
            return 0

        def cells_cf_session_finish_ext(self, _h, *args):
            return self.cells_cf_session_finish(_h, *args[:-1])

        def cells_cf_session_close(self, _h):
            return 0

    def _mk_sess_for_finish(cur_fr: int, *, decoupled: bool = False) -> FusedCudaSession:
        s_obj = object.__new__(FusedCudaSession)
        s_eng = object.__new__(FusedCudaEngine)
        s_eng.ir = ir_d
        s_eng._closed = False
        s_eng.dll = _MinSessDll()
        s_obj._engine = s_eng
        s_obj._handle = ct.c_void_p(0x7777)
        s_obj._closed = False
        s_obj._finished = False
        s_obj._device_error = None
        s_obj._t_open0 = 0.0
        s_obj._frame_dt_s = 0.00625
        s_obj._frame_hz = 160.0
        s_obj._issue_dt_s = 0.0125
        s_obj._B = 1
        s_obj._dev = 0
        s_obj._km = 1
        s_obj._eff_auto_warp = 896
        s_obj._n_issues = 2
        s_obj._n_frames = 4
        s_obj._step_ticks = 64
        s_obj._exchange_ticks = 4
        s_obj._n_total_exch = 32
        s_obj._h_phys = 0.0125 / 64.0
        s_obj._cur_frame = cur_fr
        s_obj._use_gpu_philox = 0
        s_obj._total_marks = 1
        s_obj._offsets = np.array([0, 1], dtype=np.int32)
        s_obj._marks_flat = np.array([[0.01, 0.0, 1.0, 0.5, 0.1, 1.0, 0.5]], dtype=np.float64)
        s_obj._prep_ms = 0.0
        s_obj._pol_obj = None
        s_obj._resolved_tier = "forensic"
        s_obj._eff_track_extents = False
        s_obj._eff_record_frames = False
        s_obj._eff_record_events = True
        s_obj._eff_record_exp_frames = False
        s_obj._eff_accum_phases = False
        s_obj._eff_capture_switches = False
        s_obj._eff_record_cmd_schedules = False
        s_obj._eff_viz_stride = 0
        s_obj._viz_ch_names = None
        s_obj._viz_times_s = None
        s_obj._n_viz_ch = 0
        s_obj._eff_max_sw = 0
        s_obj._eff_max_jump_log = 0
        s_obj._eff_record_dir_tape = True
        s_obj._eff_max_thinned_log = 0
        s_obj._eff_decoupled_native = decoupled
        s_obj._eff_record_exch_bath = False
        s_obj._bath_tape_window = None
        s_obj._eff_adaptive = None
        s_obj._eff_proposal_bound = 6.0
        s_obj._eff_exit_bound = 6.0
        s_obj._has_worlds_batch = False
        s_obj._vram_bytes_per_cell = 0
        return s_obj

    for bad_cm_full in ([0], [-1], [2]):
        cm_stub[:] = bad_cm_full
        with pytest.raises(CudaExecutionError, match="completed_marks"):
            _mk_sess_for_finish(cur_fr=4).finish(require_complete=True)
        with pytest.raises(CudaExecutionError, match="completed_marks"):
            _mk_sess_for_finish(cur_fr=4, decoupled=True).finish(require_complete=True)
    for bad_cm_part in ([-2], [2]):
        cm_stub[:] = bad_cm_part
        with pytest.raises(CudaExecutionError, match="completed_marks"):
            _mk_sess_for_finish(cur_fr=2).finish(require_complete=False)
    cm_stub[:] = [1]
    ok_fin = _mk_sess_for_finish(cur_fr=4).finish(require_complete=True)
    assert ok_fin.direction_tape is not None and ok_fin.direction_tape.complete is True
    ok_fin_dec = _mk_sess_for_finish(cur_fr=4, decoupled=True).finish(require_complete=True)
    assert ok_fin_dec.direction_tape is not None and ok_fin_dec.direction_tape.complete is True
    assert (
        ok_fin_dec.native_direction_tape is not None
        and ok_fin_dec.native_direction_tape.complete is True
    )
    part_fin_dec = _mk_sess_for_finish(cur_fr=2, decoupled=True).finish(require_complete=False)
    assert part_fin_dec.direction_tape is None and part_fin_dec.native_direction_tape is None


def test_stage3_hooks_rodata_substep_worlds_and_audit(tmp_path: Path) -> None:
    """Compact CPU tests for Stage 3: hash invariance, .rodata/52KiB, Hook B/C/D, WS-3E & audit."""
    import cells.execution.cuda_fused.engine as _eng_mod

    # --- 1. D560 default IR hash invariance ---
    base = build_minimal_swimmer_ir(include_site_classes=True)
    ir_b_def = _make_hook_b_ir(base, viscoelastic=True)
    assert ir_b_def.stokes_pivot is not None
    ir_b_explicit_def = replace(
        ir_b_def,
        stokes_pivot=replace(
            ir_b_def.stokes_pivot, coupling_mode="direct", body_roll_ratio=None
        ),
    )._rehash()
    assert ir_b_explicit_def.sha256 == ir_b_def.sha256
    assert render_graph_header(ir_b_explicit_def) == render_graph_header(ir_b_def)

    ir_c_def = _make_hook_c_ir(base)
    assert ir_c_def.discrete_jumps is not None
    ir_c_explicit_def = replace(
        ir_c_def,
        discrete_jumps=replace(
            ir_c_def.discrete_jumps, remainder_mode="frozen", chemistry_integrator="midpoint"
        ),
    )._rehash()
    assert ir_c_explicit_def.sha256 == ir_c_def.sha256

    ir_d_def = _make_hook_d_ir(base, max_ring_sites=34, refresh_streams_per_shaft=4)
    assert ir_d_def.switch_rings is not None
    ir_d_explicit_def = replace(
        ir_d_def,
        switch_rings=replace(
            ir_d_def.switch_rings,
            ring_occupancy_mode="bound_species",
            refresh_transition_mode="audit_only",
            refresh_couple_direction_log=True,
            refresh_step_deltas=None,
            allow_zero_ring_species=False,
            continuous_ring_exchange_disabled=False,
        ),
    )._rehash()
    assert ir_d_explicit_def.sha256 == ir_d_def.sha256

    # Toggling Stage 3 modes updates sha256 & emitted constexpr macros
    ir_b_ma = replace(
        ir_b_def,
        stokes_pivot=replace(
            ir_b_def.stokes_pivot,
            coupling_mode="mask_averaged",
            body_roll_ratio=np.linspace(0.65, 1.0, 32, dtype=np.float64),
        ),
    )._rehash()
    assert ir_b_ma.sha256 != ir_b_def.sha256
    hdr_b_ma = render_graph_header(ir_b_ma)
    assert "constexpr int PIVOT_COUPLING_MODE = 1;" in hdr_b_ma
    assert "constexpr int PIVOT_HAS_BODY_ROLL_RATIO = 1;" in hdr_b_ma

    # --- 2. Full-size 136-sp / 14-port / 192-pair / 768-ch / 48-grp codegen <= 52 KiB + .rodata ---
    base_a = _make_hook_a_ir(base)
    orig_site_first = base_a.signal_roles.site_first
    n_non_site_int = 56
    site_first = n_non_site_int
    cls_counts, cls_bits = (32, 32, 16), (5, 5, 4)
    total_sites = sum(cls_counts)  # 80
    n_internal = n_non_site_int + total_sites  # 136
    orig_ports = [s for s in base_a.species if s.id >= base_a.n_internal]
    n_ports = 14
    species = [base_a.species[i] for i in range(orig_site_first)]
    for i in range(orig_site_first, n_non_site_int):
        species.append(
            SpeciesSpec(
                id=i, name=f"pad_sp_{i}", kind="internal", valence=0.0, mu0=0.0, initial=1.0
            )
        )
    mark_weight: list[float] = []
    mark_class: list[int] = []
    for c_id, cnt in enumerate(cls_counts):
        for pat in range(cnt):
            w = bin(pat).count("1")
            species.append(
                SpeciesSpec(
                    id=len(species), name=f"s_c{c_id}_{pat}", kind="internal",
                    valence=0.0, mu0=-0.2 * w, initial=0.5,
                )
            )
            mark_weight.append(float(w))
            mark_class.append(c_id)
    pm_list, pe_list = [], []
    for j in range(n_ports):
        src_p = orig_ports[j] if j < len(orig_ports) else orig_ports[-1]
        species.append(replace(src_p, id=n_internal + j, name=f"port_{j}"))
        pm_list.append(
            int(base_a.port_map[j]) if j < len(base_a.port_map) else int(base_a.port_map[-1])
        )
        pe_list.append(
            int(base_a.port_external[j])
            if j < len(base_a.port_external)
            else int(base_a.port_external[-1])
        )

    def _remap(old_id: int) -> int:
        if old_id < 0 or old_id < orig_site_first:
            return old_id
        return n_internal + (old_id - base_a.n_internal)

    sr0 = base_a.signal_roles
    rxns: list[ReactionSpec] = [
        replace(
            r, id=idx,
            reactants=tuple(_remap(s) for s in r.reactants),
            products=tuple(_remap(s) for s in r.products),
        )
        for idx, r in enumerate(
            [r for r in base_a.reactions if not (sr0.write_first <= r.id < sr0.write_end)]
        )
    ]
    while len(rxns) < 54:
        rid = len(rxns)
        sp_a = orig_site_first + (rid % (n_non_site_int - orig_site_first - 1))
        rxns.append(
            ReactionSpec(
                id=rid, name=f"pad_r_{rid}", reactants=(sp_a,), products=(sp_a + 1,),
                k_fwd=1.0, k_rev=1.0, modifier=ModifierSpec(kind="mass_action"),
            )
        )
    w_first = len(rxns)
    don, byp = _remap(sr0.donor_idx), _remap(sr0.byproduct_idx)
    ecs, epr = _remap(sr0.erase_cosubstrate_idx), _remap(sr0.erase_product_idx)
    sig_mu = np.array([s.mu0 for s in species], dtype=np.float64)
    w_cls: list[int] = []
    s_acc: list[float] = []
    off = 0
    for c_id, (cnt, bits) in enumerate(zip(cls_counts, cls_bits, strict=True)):
        for pat in range(cnt):
            for bit in range(bits):
                if (pat & (1 << bit)) == 0:
                    lo_sp = site_first + off + pat
                    hi_sp = site_first + off + (pat | (1 << bit))
                    dmu_w = (sig_mu[hi_sp] + sig_mu[byp]) - (sig_mu[lo_sp] + sig_mu[don])
                    dmu_e = (sig_mu[lo_sp] + sig_mu[epr]) - (sig_mu[hi_sp] + sig_mu[ecs])
                    rxns.append(
                        ReactionSpec(
                            id=len(rxns), name=f"w_{c_id}_{pat}_{bit}",
                            reactants=(lo_sp, don), products=(hi_sp, byp),
                            k_fwd=0.8, k_rev=0.8 * math.exp(dmu_w),
                            modifier=ModifierSpec(
                                kind="site_write_erase",
                                team_class=c_id,
                                direction=0,
                                site_access=1.0,
                            ),
                        )
                    )
                    rxns.append(
                        ReactionSpec(
                            id=len(rxns), name=f"e_{c_id}_{pat}_{bit}",
                            reactants=(hi_sp, ecs), products=(lo_sp, epr),
                            k_fwd=0.6, k_rev=0.6 * math.exp(dmu_e),
                            modifier=ModifierSpec(
                                kind="site_write_erase",
                                team_class=c_id,
                                direction=1,
                                site_access=1.0,
                            ),
                        )
                    )
                    w_cls.extend((c_id, c_id))
                    s_acc.extend((1.0, 1.0))
        off += cnt
    w_end = len(rxns)
    assert w_end - w_first == 2 * 192
    new_sr = replace(
        sr0,
        ring_first=_remap(sr0.ring_first), site_first=site_first,
        write_first=w_first, write_end=w_end,
        redox_ox_idx=_remap(sr0.redox_ox_idx), redox_red_idx=_remap(sr0.redox_red_idx),
        proton_bound_idx=_remap(sr0.proton_bound_idx), proton_free_idx=_remap(sr0.proton_free_idx),
        proton_port_idx=_remap(sr0.proton_port_idx),
        carrier_primary_idx=_remap(sr0.carrier_primary_idx),
        carrier_fallback_idx=_remap(sr0.carrier_fallback_idx),
        ligand_bound_idx=_remap(sr0.ligand_bound_idx),
        donor_idx=don, byproduct_idx=byp, erase_cosubstrate_idx=ecs, erase_product_idx=epr,
        erase_enzyme_idx=_remap(sr0.erase_enzyme_idx),
        binding_regulator_idx=_remap(sr0.binding_regulator_idx),
        energy_port_idx=_remap(sr0.energy_port_idx),
        reductant_port_idx=_remap(sr0.reductant_port_idx),
        carbon_port_idx=_remap(sr0.carbon_port_idx),
        field_port_idx=_remap(sr0.field_port_idx),
    )
    new_sig = replace(
        base_a.signaling,
        class_site_counts=cls_counts,
        chain_totals=np.array([float(c) * 0.5 for c in cls_counts], dtype=np.float64),
        mark_weight=np.array(mark_weight, dtype=np.float64),
        mark_class=np.array(mark_class, dtype=np.int32),
        site_access=np.array(s_acc, dtype=np.float64),
        writing_class=np.array(w_cls, dtype=np.int32),
        demand=np.ones((4, total_sites), dtype=np.float64),
    )
    ir_136 = FusedGraphIR.create(
        name="s3_136sp_768ch", species=tuple(species), pools=base_a.pools,
        reactions=tuple(rxns), cycles=base_a.cycles, pool_roles=base_a.pool_roles,
        signal_roles=new_sr, capacitor=base_a.capacitor, motor=base_a.motor, signaling=new_sig,
        model_initial=base_a.model_initial, outside=base_a.outside,
        free_kinetic0=base_a.free_kinetic0, mu_out=base_a.mu_out,
        gibbs_ref=base_a.gibbs_ref, gibbs_mu=base_a.gibbs_mu, pool_valence=base_a.pool_valence,
        inside_nu=base_a.inside_nu, outside_nu=base_a.outside_nu, drive0=base_a.drive0,
        charge_nu=base_a.charge_nu, capacity=base_a.capacity, share=base_a.share,
        km=base_a.km, sat_index=base_a.sat_index, outside_activity=base_a.outside_activity,
        body_mu=base_a.body_mu,
        signal0=np.array([s.initial for s in species[:n_internal]], dtype=np.float64),
        start_delta=base_a.start_delta, signal_mu=sig_mu,
        signal_z=np.array([s.valence for s in species[:n_internal]], dtype=np.float64),
        port_map=np.array(pm_list, dtype=np.int32),
        port_external=np.array(pe_list, dtype=np.int32),
        inventory_matrix=None,
        coupled_activity_lut=base_a.coupled_activity_lut,
    )
    ir_136 = _make_hook_c_ir(_make_hook_b_ir(ir_136, viscoelastic=True))
    assert ir_136.stokes_pivot is not None and ir_136.discrete_jumps is not None
    dj136 = ir_136.discrete_jumps
    dj48 = replace(
        dj136,
        n_activity_groups=48,
        channel_group=np.array(
            [int(dj136.team_class[i]) + 3 * ((i // 4) % 16) for i in range(dj136.n_jump_channels)],
            dtype=np.int32,
        ),
        group_team_class=np.array([g % 3 for g in range(48)], dtype=np.int32),
        group_shift_delta=np.zeros((48, 3), dtype=np.float64),
        replaces_continuous_site_pairs=False,
        remainder_mode="evolving",
        chemistry_integrator="rk3_simpson",
    )
    ir_136 = replace(
        ir_136,
        stokes_pivot=replace(
            ir_136.stokes_pivot,
            coupling_mode="mask_averaged",
            body_roll_ratio=np.linspace(0.7, 1.0, 32, dtype=np.float64),
        ),
        discrete_jumps=dj48,
    )._rehash()
    ir_136 = _make_hook_d_ir(
        ir_136, max_ring_sites=56, refresh_streams_per_shaft=4, prng_base=dj48.n_jump_channels
    )
    assert ir_136.switch_rings is not None
    ir_136 = replace(
        ir_136,
        switch_rings=replace(
            ir_136.switch_rings,
            ring_occupancy_mode="complement_empty",
            refresh_transition_mode="boltzmann_ring_flip",
            refresh_couple_direction_log=True,
            allow_zero_ring_species=True,
            continuous_ring_exchange_disabled=True,
        ),
    )._rehash()
    assert ir_136.verify().ok, ir_136.verify().errors
    hdr_136 = render_graph_header(ir_136)
    m_sz = re.search(r"total_constant_bytes=(\d+)\s+total_rodata_bytes=(\d+)", hdr_136)
    assert m_sz is not None
    assert int(m_sz.group(1)) <= MAX_CONSTANT_BYTES
    assert int(m_sz.group(2)) > 0
    assert "__device__ const double c_jump_rate_const[768]" in hdr_136
    assert "constexpr int JUMP_REMAINDER_MODE = 1;" in hdr_136
    assert "constexpr int JUMP_CHEMISTRY_INTEGRATOR = 1;" in hdr_136
    assert "constexpr int RING_OCCUPANCY_MODE = 1;" in hdr_136
    assert "constexpr int REFRESH_TRANSITION_MODE = 1;" in hdr_136

    # --- 3. Hook B Stage 3 CPU reference: mask_averaged, body_roll_ratio, power identity ---
    cap, mot = ir_b_ma.capacitor, ir_b_ma.motor
    assert ir_b_ma.stokes_pivot is not None
    for mask in (0, 1, 7, 31):
        act = [(mask >> s) & 1 for s in range(5)]
        for cmode in ("direct", "mask_averaged"):
            for tau_v, k_v in ((0.0, 0.0), (0.05, 12.0)):
                sp_t = replace(
                    ir_b_ma.stokes_pivot,
                    coupling_mode=cmode,
                    viscoelastic_tau_s=tau_v,
                    viscoelastic_stiffness=k_v,
                )
                pt = solve_stokes_pivot(
                    sp_t,
                    act,
                    sum(act),
                    6.0,
                    shape=np.array([0.04, -0.02]),
                    kb_pJ=cap.kb_pJ,
                    attempt_s=mot.attempt_s,
                    intermediate=mot.intermediate,
                    pause_factor=mot.pause_factor,
                    angle=mot.angle,
                    ions=cap.ions,
                    dt=1e-4,
                )
                assert pt.newton_iters > 0 and pt.max_residual < sp_t.residual_tol
                sh0 = np.array([0.04, -0.02], dtype=np.float64)
                k_eff = k_v * float(
                    sp_t.pivot_drag[0] if cmode == "mask_averaged" else sp_t.pivot_drag[1]
                )
                s_eval = sh0 + 0.5 * 1e-4 * pt.shape_rate if cmode == "mask_averaged" else sh0
                d_stor_dt = (
                    k_eff * float(np.dot(s_eval, pt.shape_rate)) * cap.kb_pJ
                    if tau_v > 0.0
                    else 0.0
                )
                assert pt.delivered_work_pJ_s == pytest.approx(
                    pt.fluid_viscous_pJ_s + pt.hinge_heat_pJ_s + d_stor_dt, rel=0.0, abs=1e-13
                )
                assert pt.roll_rate == pytest.approx(
                    pt.spin * float(sp_t.body_roll_ratio[mask]), rel=1e-14, abs=1e-15
                )

    # --- 4. Hook C Stage 3 CPU: evolving remainder, RK3/Simpson O(h^3), separable free energy ---
    ir_c_ev = replace(
        ir_c_def,
        discrete_jumps=replace(
            ir_c_def.discrete_jumps,
            replaces_continuous_site_pairs=False,
            remainder_mode="evolving",
            chemistry_integrator="rk3_simpson",
        ),
    )._rehash()
    assert ir_c_ev.verify().ok, ir_c_ev.verify().errors
    dj_ev = ir_c_ev.discrete_jumps
    assert dj_ev is not None
    x_seed = ir_c_ev.signal0.copy()
    cp_init = dj_ev.initial_copies.copy()
    y_rem = continuous_remainder_concentrations(dj_ev, x_seed, cp_init)
    for s_i, sp_i in enumerate(dj_ev.species_indices.tolist()):
        assert x_seed[sp_i] == pytest.approx(
            y_rem[sp_i] + float(cp_init[s_i]) * dj_ev.molecule_quantum_uM, abs=1e-15
        )
    with pytest.raises(ValueError, match=str(ERR_JUMP_STEP_FAILED)):
        continuous_remainder_concentrations(dj_ev, x_seed, cp_init + 10_000_000)

    # O(h^3) vs O(h^2) convergence on smooth nonlinear reversible pair A + B <-> C (no jumps)
    q_ev = dj_ev.molecule_quantum_uM
    n_int_s = ir_c_ev.n_internal
    n_bnd_s = ir_c_ev.n_ports
    p_const = np.full(n_bnd_s, 1.0, dtype=np.float64)
    mu_s = ir_c_ev.signal_mu
    k_nl_ratio = math.exp(float(mu_s[2] - mu_s[0] - mu_s[1]))
    k_nl_f = 0.15 / max(1.0, k_nl_ratio)
    k_nl_r = k_nl_f * k_nl_ratio

    def _nl_rhs(x_in: np.ndarray, _p: np.ndarray, cp_in: np.ndarray | None = None) -> np.ndarray:
        yc = continuous_remainder_concentrations(
            dj_ev, x_in, cp_in if cp_in is not None else cp_init
        )
        d = np.zeros(n_int_s + n_bnd_s, dtype=np.float64)
        fl = k_nl_f * yc[0] * yc[1] - k_nl_r * yc[2]
        d[0] = -fl
        d[1] = -fl
        d[2] = +fl
        return d

    def _zero_gm(_x: np.ndarray, _p: np.ndarray):
        return (
            np.zeros(dj_ev.n_activity_groups, dtype=np.float64),
            np.ones((ir_c_ev.n_classes, 2)),
            1.0,
        )

    def _run_integrator(n_steps: int, use_rk3: bool) -> tuple[np.ndarray, float]:
        dt_s = 0.2 / float(n_steps)
        xc = x_seed.copy()
        cp = cp_init.copy()
        rem_h = np.full(dj_ev.n_jump_channels, 1e9, dtype=np.float64)
        fir = np.zeros(dj_ev.n_jump_channels, dtype=np.uint32)
        q_tot = 0.0
        fn = step_hybrid_discrete_jump_rk3_cpu if use_rk3 else step_hybrid_discrete_jump_cpu
        spec_run = dj_ev if use_rk3 else replace(dj_ev, chemistry_integrator="midpoint")
        for _ in range(n_steps):
            res = fn(
                spec_run, h_chem=dt_s, x=xc, p_mid=p_const, copies=cp, remaining=rem_h,
                fired=fir, prng_key=7, signal_mu=mu_s, port_external=ir_c_ev.port_external,
                gibbs_scale=ir_c_ev.capacitor.gibbs_scale, eval_cont_rhs=_nl_rhs,
                eval_group_modifiers=_zero_gm,
            )
            xc, cp, rem_h, fir = res.x, res.copies, res.remaining, res.fired
            q_tot += res.disc_signal_pJ
        return xc, q_tot

    x_ref_nl, _ = _run_integrator(64, True)
    e_mid = [float(np.linalg.norm(_run_integrator(n, False)[0] - x_ref_nl)) for n in (2, 4, 8)]
    e_rk3 = [float(np.linalg.norm(_run_integrator(n, True)[0] - x_ref_nl)) for n in (2, 4, 8)]
    assert 3.7 <= (e_mid[0] / e_mid[1]) <= 4.3
    assert 7.5 <= (e_rk3[0] / e_rk3[1]) <= 8.5 and e_rk3[2] < e_mid[2] * 0.1

    # Separable free-energy telescoping with BOTH continuous evolution + discrete jumps
    def _act_gm(_x: np.ndarray, _p: np.ndarray):
        return (
            np.full(dj_ev.n_activity_groups, 0.5, dtype=np.float64),
            np.ones((ir_c_ev.n_classes, 2)),
            1.0,
        )

    rem_fast = np.full(dj_ev.n_jump_channels, 1e-4, dtype=np.float64)
    fir0 = np.zeros(dj_ev.n_jump_channels, dtype=np.uint32)
    step_ev = step_hybrid_discrete_jump_rk3_cpu(
        dj_ev, h_chem=0.02, x=x_seed, p_mid=p_const, copies=cp_init,
        remaining=rem_fast, fired=fir0, prng_key=1234, signal_mu=mu_s,
        port_external=ir_c_ev.port_external, gibbs_scale=ir_c_ev.capacitor.gibbs_scale,
        eval_cont_rhs=_nl_rhs, eval_group_modifiers=_act_gm,
    )
    assert step_ev.total_jumps > 0
    g_d0, g_c0 = separable_free_energy_pJ(
        dj_ev, x_seed, cp_init, mu_s, ir_c_ev.capacitor.gibbs_scale
    )
    g_d1, g_c1 = separable_free_energy_pJ(
        dj_ev, step_ev.x, step_ev.copies, mu_s, ir_c_ev.capacitor.gibbs_scale
    )
    # Internal separable free energy telescopes identically against internal secant + Stirling heat
    sep_res = abs((g_d1 - g_d0) + (g_c1 - g_c0) + step_ev.disc_signal_pJ)
    assert sep_res < 1e-14

    # audit_batch(mode="study") on evolving IR: passes with final_jump_copies, fails if omitted/bad
    sd0 = ir_c_ev.start_delta.copy()
    fv_ev = np.zeros((1, len(VIEW_ROW)), dtype=np.float64)
    fv_ev[0, VIEW_ROW["voltage_mV"]] = ir_c_ev.capacitor.v0 * 1000.0
    fv_ev[0, VIEW_ROW["minimum_energy_ratio"]] = 5.0
    fv_ev[0, VIEW_ROW["minimum_biochemical_uM"]] = float(np.min(y_rem))
    # Pure discrete 1-copy jump on channel 0 -> exact separable dG_sig balance
    x_j1 = x_seed.copy()
    cp_j1 = cp_init.copy()
    s_src0, s_dst0 = int(dj_ev.src_species[0]), int(dj_ev.dst_species[0])
    sp_src0, sp_dst0 = int(dj_ev.species_indices[s_src0]), int(dj_ev.species_indices[s_dst0])
    cin0, cout0 = int(dj_ev.cofactor_in[0]), int(dj_ev.cofactor_out[0])
    cp_j1[s_src0] -= 1
    cp_j1[s_dst0] += 1
    x_j1[sp_src0] -= q_ev
    x_j1[sp_dst0] += q_ev
    if 0 <= cin0 < n_int_s:
        x_j1[cin0] -= q_ev
    if 0 <= cout0 < n_int_s:
        x_j1[cout0] += q_ev
    ext_j1 = np.zeros((1, ir_c_ev.n_reactions), dtype=np.float64)
    ext_j1[0, int(dj_ev.parent_rxn_id[0])] = float(dj_ev.parent_rxn_sign[0]) * q_ev
    cyc_j1 = np.zeros((1, ir_c_ev.n_cycles), dtype=np.float64)
    g0_tot = sum(
        separable_free_energy_pJ(dj_ev, x_seed, cp_init, mu_s, ir_c_ev.capacitor.gibbs_scale)
    )
    g1_tot = sum(
        separable_free_energy_pJ(dj_ev, x_j1, cp_j1, mu_s, ir_c_ev.capacitor.gibbs_scale)
    )
    sig_q_j1 = 0.001 * float(np.dot(x_j1 - ir_c_ev.signal0, ir_c_ev.signal_z))
    fv_ev[0, VIEW_ROW["voltage_mV"]] = (
        ir_c_ev.capacitor.v0 + ir_c_ev.capacitor.voltage_scale * sig_q_j1
    ) * 1000.0
    fv_ev[0, VIEW_ROW["reaction_heat_pJ"]] = -(g1_tot - g0_tot)
    aud_ev_ok = ir_c_ev.audit_batch(
        x_seed, sd0, fv_ev, sd0[None, :], x_j1[None, :], ext_j1,
        final_cycles=cyc_j1, mode="study", view_row=VIEW_ROW,
        final_jump_copies=cp_j1[None, :],
    )
    assert aud_ev_ok.passed and aud_ev_ok.max_world_pJ < 1e-14
    aud_ev_miss = ir_c_ev.audit_batch(
        x_seed, sd0, fv_ev, sd0[None, :], x_j1[None, :], ext_j1,
        final_cycles=cyc_j1, mode="study", view_row=VIEW_ROW,
    )
    assert not aud_ev_miss.passed
    assert "separable_jump_free_energy_pJ" in aud_ev_miss.unmeasured_checks
    fv_ev_bad = fv_ev.copy()
    fv_ev_bad[0, VIEW_ROW["reaction_heat_pJ"]] += 1e-6
    aud_ev_bad = ir_c_ev.audit_batch(
        x_seed, sd0, fv_ev_bad, sd0[None, :], x_j1[None, :], ext_j1,
        final_cycles=cyc_j1, mode="study", view_row=VIEW_ROW,
        final_jump_copies=cp_j1[None, :],
    )
    assert not aud_ev_bad.passed

    # --- 5. Hook D Stage 3 CPU: complement_empty, boltzmann_ring_flip, occupancy_step, decoupled -
    unit_uM = 1.0 / (6.02214076e23 * base.capacitor.volume * 1e-6)
    rf = base.signal_roles.ring_first
    x_ring = base.signal0.copy()
    x_ring[rf + 0] = 10.0 * unit_uM  # empty sites on shaft 0 -> complement = 34 - 10 = 24
    x_ring[rf + 1] = 18.0 * unit_uM
    x_ring[rf + 2] = 6.0 * unit_uM
    assert (
        compute_ring_occupancy_cpu(
            x_ring, 0, ring_first=rf, max_ring_sites=34, unit_to_uM=unit_uM,
            ring_occupancy_mode="complement_empty",
        )
        == 24
    )
    x_bad_ring = x_ring.copy()
    x_bad_ring[rf + 0] = 40.0 * unit_uM
    with pytest.raises(ValueError):
        compute_ring_occupancy_cpu(
            x_bad_ring, 0, ring_first=rf, max_ring_sites=34, unit_to_uM=unit_uM,
            ring_occupancy_mode="complement_empty",
        )

    # Boltzmann ring flip closed 0 -> 1 -> 0 cycle heat == 0
    sw_bf = replace(
        ir_d_def.switch_rings,
        ring_occupancy_mode="complement_empty",
        refresh_transition_mode="boltzmann_ring_flip",
        refresh_couple_direction_log=True,
        allow_zero_ring_species=True,
    )
    trk_bf = ThinningTrackerCpu()
    r01 = apply_refresh_transition_cpu(
        sw_bf, trk_bf, 0.01, 0, 0.0, x_ring, 0,
        ring_first=rf, unit_to_uM=unit_uM, native_dir_bit=1, kb_t_pJ=base.capacitor.kb_pJ,
    )
    assert r01.ok and r01.did_transition and r01.new_ring_state == 1
    r10 = apply_refresh_transition_cpu(
        sw_bf, trk_bf, 0.02, 0, 1.0, x_ring, 1,
        ring_first=rf, unit_to_uM=unit_uM, native_dir_bit=1, kb_t_pJ=base.capacitor.kb_pJ,
    )
    assert r10.ok and r10.did_transition and r10.new_ring_state == 0
    assert abs(r01.transition_heat_pJ + r10.transition_heat_pJ) < 1e-15
    assert abs(r01.delta_G_pJ + r10.delta_G_pJ) < 1e-15

    # Occupancy step mutation + zero-floor refusal + disabled continuous ring exchange codegen
    sw_occ = replace(
        ir_d_def.switch_rings,
        refresh_transition_mode="occupancy_step",
        refresh_step_deltas=(1, -1, 1, -1),
        allow_zero_ring_species=False,
        continuous_ring_exchange_disabled=True,
    )
    ir_d_occ = replace(base, switch_rings=sw_occ)._rehash()
    assert ir_d_occ.verify().ok, ir_d_occ.verify().errors
    hdr_occ = render_graph_header(ir_d_occ)
    assert "constexpr int DISABLE_CONT_RING_EXCHANGE = 1;" in hdr_occ
    x_occ = x_ring.copy()
    trk_occ = ThinningTrackerCpu()
    r_step = apply_refresh_transition_cpu(
        sw_occ, trk_occ, 0.01, 0, 0.0, x_occ, 0,
        ring_first=rf, unit_to_uM=unit_uM, signal_mu=base.signal_mu,
        kb_t_pJ=base.capacitor.kb_pJ, gibbs_scale=base.capacitor.gibbs_scale,
    )
    assert r_step.ok and r_step.did_transition and r_step.applied_delta_n == 1
    assert x_occ[rf + 0] == pytest.approx(9.0 * unit_uM, abs=1e-15)
    assert x_occ[rf + 1] == pytest.approx(19.0 * unit_uM, abs=1e-15)
    # Zero-floor refusal when empty drops to 0 with allow_zero_ring_species=False
    x_floor = x_ring.copy()
    x_floor[rf + 0] = 1.0 * unit_uM
    r_fl = apply_refresh_transition_cpu(
        sw_occ, trk_occ, 0.02, 0, 0.0, x_floor, 0,
        ring_first=rf, unit_to_uM=unit_uM, signal_mu=base.signal_mu,
        kb_t_pJ=base.capacitor.kb_pJ, gibbs_scale=base.capacitor.gibbs_scale,
    )
    assert not r_fl.ok and r_fl.err_code == ERR_SUPPORT_BOUND_VIOLATION

    # B1 graph guard: allow_zero_ring_species=True rejects active continuous ring reactions
    ir_zero_bad = replace(
        base,
        switch_rings=replace(
            ir_d_def.switch_rings,
            allow_zero_ring_species=True,
            continuous_ring_exchange_disabled=False,
        ),
    )._rehash()
    rep_zero_bad = ir_zero_bad.verify()
    assert not rep_zero_bad.ok and any(
        "allow_zero_ring_species=True" in e for e in rep_zero_bad.errors
    )
    ir_zero_ok = replace(
        base,
        switch_rings=replace(
            ir_d_def.switch_rings,
            allow_zero_ring_species=True,
            continuous_ring_exchange_disabled=True,
        ),
    )._rehash()
    assert ir_zero_ok.verify().ok, ir_zero_ok.verify().errors
    # Custom active non-exchange reaction modifying a ring slot is also refused
    extra_ring_rxn = ReactionSpec(
        id=base.n_reactions,
        name="extra_ring_leak",
        reactants=(rf,),
        products=(rf + 1,),
        k_fwd=0.1,
        k_rev=0.1,
        modifier=ModifierSpec(kind="mass_action"),
    )
    ir_zero_extra = replace(
        ir_zero_ok, reactions=ir_zero_ok.reactions + (extra_ring_rxn,)
    )._rehash()
    rep_zero_extra = ir_zero_extra.verify()
    assert not rep_zero_extra.ok and any(
        "extra_ring_leak" in e for e in rep_zero_extra.errors
    )

    # N1 graph guard: occupancy_step requires valid exchange_first/stride and (-1, +1) stoich
    ir_occ_bad_ex = replace(
        ir_d_occ,
        signal_roles=replace(ir_d_occ.signal_roles, exchange_first=-1),
    )._rehash()
    assert not ir_occ_bad_ex.verify().ok
    ex0 = ir_d_occ.signal_roles.exchange_first
    bad_rxns = list(ir_d_occ.reactions)
    bad_rxns[ex0] = replace(bad_rxns[ex0], reactants=(rf + 1,), products=(rf,))
    ir_occ_bad_st = replace(ir_d_occ, reactions=tuple(bad_rxns))._rehash()
    rep_occ_st = ir_occ_bad_st.verify()
    assert not rep_occ_st.ok and any("occupancy_step" in e for e in rep_occ_st.errors)

    # Bug #1 pre-flight guard: out-of-range ring empty / bound counts refused in verify()
    ir_comp_oob = replace(
        base,
        switch_rings=replace(
            ir_d_def.switch_rings,
            ring_occupancy_mode="complement_empty",
            allow_zero_ring_species=True,
            continuous_ring_exchange_disabled=True,
        ),
    )._rehash()
    rep_comp_oob = ir_comp_oob.verify()
    assert not rep_comp_oob.ok and any("complement_empty" in e for e in rep_comp_oob.errors)

    # Valid scaled complement_empty + boltzmann_ring_flip IR passes verify(); bad seed_x refused
    u_m = float(base.motor.unit_to_uM)
    sig0_sc = base.signal0.copy()
    sp_sc = list(base.species)
    for sh_i in range(base.n_shafts):
        for off_k, cnt_k in ((0, 10.0), (1, 18.0), (2, 6.0)):
            idx_k = rf + 3 * sh_i + off_k
            sig0_sc[idx_k] = cnt_k * u_m
            sp_sc[idx_k] = replace(sp_sc[idx_k], initial=cnt_k * u_m)
    ir_comp_ok = replace(
        base,
        species=tuple(sp_sc),
        signal0=sig0_sc,
        switch_rings=replace(
            ir_d_def.switch_rings,
            ring_occupancy_mode="complement_empty",
            refresh_transition_mode="boltzmann_ring_flip",
            refresh_couple_direction_log=True,
            allow_zero_ring_species=True,
            continuous_ring_exchange_disabled=True,
        ),
    )._rehash()
    assert ir_comp_ok.verify().ok, ir_comp_ok.verify().errors
    # Out-of-range k_bound (> 34) under boltzmann_ring_flip refused in verify()
    sig0_kb_bad = sig0_sc.copy()
    sp_kb_bad = list(sp_sc)
    sig0_kb_bad[rf + 2] = 40.0 * u_m
    sp_kb_bad[rf + 2] = replace(sp_kb_bad[rf + 2], initial=40.0 * u_m)
    rep_kb_bad = (
        replace(ir_comp_ok, species=tuple(sp_kb_bad), signal0=sig0_kb_bad)._rehash().verify()
    )
    assert not rep_kb_bad.ok and any("boltzmann_ring_flip" in e for e in rep_kb_bad.errors)

    # B1 C++17 kernel helper verification: 0->x, x->0, 0->0, x->y & <0 fail-closed (FAST_LOG 0/1)
    import shutil
    import subprocess

    if shutil.which("g++"):
        b1_dir = tmp_path / "b1_zero_ring_cpp"
        b1_dir.mkdir()
        (b1_dir / "fused_graph.cuh").write_text(render_graph_header(ir_zero_ok), encoding="utf-8")
        kdir = Path(__file__).resolve().parents[2] / "src/cells/execution/cuda_fused/kernels"
        cpp_src = b1_dir / "test_b1.cpp"
        cpp_src.write_text(
            """
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
using std::isfinite; using std::isnan; using std::isinf; using std::fabs;
using std::sqrt; using std::exp; using std::log; using std::log1p;
using std::expm1; using std::sin; using std::cos; using std::fmax; using std::fmin;
#define __device__
#define __host__
#define __forceinline__ inline
#define __noinline__
#define __restrict__
#define __constant__ static const
template <typename T> inline T __ldg(const T* p) { return *p; }
inline uint32_t __umulhi(uint32_t a, uint32_t b) { return uint32_t((uint64_t(a)*b)>>32); }
inline double __dadd_rn(double a, double b) { return a + b; }
inline double __dsub_rn(double a, double b) { return a - b; }
inline double __dmul_rn(double a, double b) { return a * b; }
inline double __ddiv_rn(double a, double b) { return a / b; }
inline double __fma_rn(double a, double b, double c) { return std::fma(a, b, c); }
inline double rsqrt(double x) { return 1.0 / std::sqrt(x); }
inline unsigned __shfl_sync(unsigned, unsigned v, int) { return v; }
inline int __shfl_sync(unsigned, int v, int) { return v; }
inline double __shfl_sync(unsigned, double v, int) { return v; }
inline double __shfl_down_sync(unsigned, double v, int) { return v; }
inline int __all_sync(unsigned, int p) { return p ? 1 : 0; }
inline void __syncwarp(unsigned = 0xffffffffu) {}
#include "common.cuh"
static double gibbs(double x, double mu) {
    return (x > 0.0) ? (x * (mu + std::log(x) - 1.0)) : 0.0;
}
int main() {
    using namespace cells_cuda_fused;
    const double mu = -1.7;
    double lxi = 0.0, inv_xi = 0.0, ml_c = 0.0, ml_e = 0.0;
    // 1. 0 -> 0 (di == 0): stays clean at 0.0 with 0 log/inv
    if (!mean_log_allow_zero_cached(0.0, 0.0, 0.0, 0.0, ml_c) || ml_c != 0.0) return 1;
    if (!mean_log_allow_zero_exact(0.0, 0.0, ml_e) || ml_e != 0.0) return 2;
    // 2. 0 -> 5e-4: midpoint ly_mid == log(2.5e-4), exact Gibbs telescoping, cache refreshed
    const double ly_m = fast_log_at_point_allow_zero(2.5e-4, 0.0, lxi, inv_xi);
    if (std::fabs(ly_m - std::log(2.5e-4)) > 1e-15) return 3;
    if (!mean_log_allow_zero_cached(0.0, lxi, inv_xi, 5e-4, ml_c)) return 4;
    if (!mean_log_allow_zero_exact(0.0, 5e-4, ml_e)) return 5;
    if (std::fabs(ml_c - ml_e) > 1e-15) return 6;
    if (std::fabs((gibbs(5e-4, mu) - gibbs(0.0, mu)) - 5e-4 * (mu + ml_c)) > 1e-15) return 7;
    update_cached_log_inv_allow_zero(5e-4, 0.0, lxi, inv_xi, lxi, inv_xi);
    if (std::fabs(lxi - std::log(5e-4)) > 1e-15 || std::fabs(inv_xi - 2000.0) > 1e-11) return 8;
    // 3. 5e-4 -> 5.002e-4 (tiny positive step after awakening from 0): cache stays exact
    if (!mean_log_allow_zero_cached(5e-4, lxi, inv_xi, 2e-7, ml_c)) return 9;
    if (!mean_log_allow_zero_exact(5e-4, 2e-7, ml_e)) return 10;
    if (std::fabs((gibbs(5.002e-4, mu) - gibbs(5e-4, mu)) - 2e-7 * (mu + ml_c)) > 1e-16) return 11;
    update_cached_log_inv_allow_zero(5.002e-4, 5e-4, lxi, inv_xi, lxi, inv_xi);
    if (std::fabs(lxi - std::log(5.002e-4)) > 1e-15) return 12;
    // 4. 5.002e-4 -> 0 (exact drain to 0): exact Gibbs telescoping, zero NaN, cache cleared
    if (!mean_log_allow_zero_cached(5.002e-4, lxi, inv_xi, -5.002e-4, ml_c)) return 13;
    if (!mean_log_allow_zero_exact(5.002e-4, -5.002e-4, ml_e)) return 14;
    if (std::fabs(ml_c - ml_e) > 1e-14) return 15;
    if (std::fabs((gibbs(0.0, mu) - gibbs(5.002e-4, mu)) - (-5.002e-4) * (mu + ml_c)) > 1e-15)
        return 16;
    update_cached_log_inv_allow_zero(0.0, 5.002e-4, lxi, inv_xi, lxi, inv_xi);
    if (lxi != 0.0 || inv_xi != 0.0) return 17;
    // 5. Negative endpoint fails closed in both cached & exact modes
    if (mean_log_allow_zero_cached(0.0, 0.0, 0.0, -1e-4, ml_c)) return 18;
    if (mean_log_allow_zero_exact(1e-4, -2e-4, ml_e)) return 19;
    return 0;
}
""",
            encoding="utf-8",
        )
        exe = b1_dir / "test_b1"
        comp = subprocess.run(
            [
                "g++", "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas",
                f"-I{b1_dir}", f"-I{kdir}", str(cpp_src), "-o", str(exe), "-lm",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert comp.returncode == 0, f"B1 C++17 compile failed: {comp.stderr}"
        run_b1 = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
        assert run_b1.returncode == 0, f"B1 C++17 check failed rc={run_b1.returncode}"

    # Decoupled native ring replay: native chemical heat booked, mech_heat == 0, bad token refused
    dec_ok = eval_decoupled_direction_tape_cpu(
        np.array([1], dtype=np.int32), 0, ir_d_def.switch_rings,
        shaft=0, n_sites=10, native_state=0, mech_state=0, mark_token=1, mark_draw=0.0,
        kb_t_pJ=base.capacitor.kb_pJ,
    )
    assert dec_ok.ok and dec_ok.native_did_switch and dec_ok.mech_did_switch
    assert dec_ok.mech_heat_pJ == 0.0
    assert dec_ok.native_dG_pJ == pytest.approx(-dec_ok.native_heat_pJ)
    dec_bad = eval_decoupled_direction_tape_cpu(
        np.array([1], dtype=np.int32), 0, ir_d_def.switch_rings,
        shaft=0, n_sites=10, native_state=0, mech_state=1, mark_token=1, mark_draw=0.0,
    )
    assert not dec_bad.ok and dec_bad.err_code == ERR_DIRECTION_TAPE_INVALID

    # --- 6. WS-3E AdaptiveSubstepConfig + world_params_batch validation & mocked slicing ---
    cfg_canon = AdaptiveSubstepConfig(
        launch_double_first_exchange=True,
        post_switch_window_s=0.00625,
        post_switch_substep_factor=4,
    )
    cfg_alias = AdaptiveSubstepConfig(
        launch_pair=True, post_switch_window_s=0.00625, post_switch_factor=4
    )
    assert cfg_canon == cfg_alias and cfg_canon.verify() == () and cfg_canon.is_active
    assert cfg_canon.launch_pair is True and cfg_canon.post_switch_factor == 4
    assert AdaptiveSubstepConfig.from_dict(cfg_canon.to_dict()) == cfg_canon
    with pytest.raises(ValueError, match="Conflicting"):
        AdaptiveSubstepConfig(launch_double_first_exchange=True, launch_pair=False)
    for bad_cfg in (
        AdaptiveSubstepConfig(launch_double_first_exchange=1),  # type: ignore[arg-type]
        AdaptiveSubstepConfig(post_switch_window_s=0.0, post_switch_substep_factor=4),
        AdaptiveSubstepConfig(post_switch_window_s=0.01, post_switch_substep_factor=1),
        AdaptiveSubstepConfig(post_switch_window_s=0.01, post_switch_substep_factor=17),
        AdaptiveSubstepConfig(post_switch_window_s=-0.01, post_switch_substep_factor=2),
    ):
        assert len(bad_cfg.verify()) > 0

    w_c1 = WorldFieldParams.constant_bath(18.5)
    w_c2 = WorldFieldParams.constant_bath(22.0)
    w_sl = WorldFieldParams.logistic_slope(offset=10.0, scale=1.0, floor=5.0, base=18.5)
    w_pl = WorldFieldParams.gaussian_plume(
        offset=20.0, sigma=64.0, floor=5.0, amp=1728.0, base=18.5
    )
    w_batch = [w_c1, w_c2, w_sl, w_pl]
    signs4 = np.array([0, 0, 1, -1], dtype=np.int32)
    w0, bath_het = resolve_world_and_bath(
        batch_size=4, world=None, default_world=w_c1, bath_uM=None, signs=signs4,
        world_params_batch=w_batch,
    )
    assert w0 == w_c1
    assert bath_het[0] == pytest.approx(18.5) and bath_het[1] == pytest.approx(22.0)
    assert bath_het[2] == pytest.approx(w_sl.eval_field_uM(0.0, 0.0, 0.0, 0.0, 0.0, 1))
    assert bath_het[3] == pytest.approx(w_pl.eval_field_uM(0.0, 0.0, 0.0, 0.0, 0.0, -1))
    with pytest.raises(ValueError, match="Cannot supply both"):
        resolve_world_and_bath(
            batch_size=4, world=w_c1, default_world=w_c1, bath_uM=None, signs=signs4,
            world_params_batch=w_batch,
        )
    with pytest.raises(ValueError, match="length"):
        resolve_world_and_bath(
            batch_size=4, world=None, default_world=w_c1, bath_uM=None, signs=signs4,
            world_params_batch=[w_c1, w_c2],
        )
    bad_bath = bath_het.copy()
    bad_bath[1] += 1.0
    with pytest.raises(ValueError, match="Contradictory bath_uM\\[1\\]"):
        resolve_world_and_bath(
            batch_size=4, world=None, default_world=w_c1, bath_uM=bad_bath, signs=signs4,
            world_params_batch=w_batch,
        )

    # Mocked chunked & multi-GPU engine check for smem, occupancy, adaptive_substep & worlds_batch
    s3_calls: list[tuple[int, int, int, int, float, int, np.ndarray | None]] = []
    s3_uploads: list[int] = []

    class _S3Fn:
        def __init__(self, fn) -> None:
            self._fn = fn
            self.argtypes: list[object] = []
            self.restype: object = None

        def __call__(self, *args):
            return self._fn(*args)

    class _S3Dll:
        def __init__(self) -> None:
            def _info(_dev, sm_maj, sm_min, sm_cnt, l2_b, mem_b, optin_b) -> int:
                sm_maj._obj.value, sm_min._obj.value, sm_cnt._obj.value = 8, 9, 58
                l2_b._obj.value, mem_b._obj.value, optin_b._obj.value = 48 << 20, 24 << 30, 101376
                return 0

            def _up(dev, _p, _n, out_p) -> int:
                s3_uploads.append(int(dev))
                out_p._obj.value = 0x5000 + len(s3_uploads)
                return 0

            def _run(dev, b_sz, *rest) -> int:
                dec_flag, dbl_flag, win_s, fac_i, wbatch_ptr, _jcp_ptr = rest[-6:]
                wb_copy = None
                if bool(wbatch_ptr):
                    wb_copy = np.ctypeslib.as_array(wbatch_ptr, shape=(int(b_sz), 10)).copy()
                s3_calls.append(
                    (
                        int(dev),
                        int(b_sz),
                        int(dec_flag),
                        int(dbl_flag),
                        float(win_s),
                        int(fac_i),
                        wb_copy,
                    )
                )
                ct.memset(rest[-30], 0, int(b_sz) * ct.sizeof(ct.c_int))
                return 0

            self.cells_cf_get_device_count = _S3Fn(lambda: 2)
            self.cells_cf_get_warp_smem_bytes = _S3Fn(lambda: 10488)
            self.cells_cf_get_warp_occupancy = _S3Fn(lambda *a: 8)
            self.cells_cf_get_device_info = _S3Fn(_info)
            self.cells_cf_generate_tapes = _S3Fn(lambda *a: 0)
            self.cells_cf_upload_readonly_f64 = _S3Fn(_up)
            self.cells_cf_free_readonly = _S3Fn(lambda *a: 0)
            self.cells_cf_probe_coupled_lut = _S3Fn(lambda *a: 0)
            self.cells_cf_probe_stokes_pivot = _S3Fn(lambda *a: 0)
            self.cells_cf_probe_refresh_queue = _S3Fn(lambda *a: 0)
            self.cells_cf_probe_switch_rings = _S3Fn(lambda *a: 0)
            self.cells_cf_eval_rhs_batch = _S3Fn(lambda *a: 0)
            self.cells_cf_run_trajectories_batch = _S3Fn(_run)
            self.cells_cf_session_open = _S3Fn(lambda *a: 0)
            self.cells_cf_session_step = _S3Fn(lambda *a: 0)
            self.cells_cf_session_step_prescribed = _S3Fn(lambda *a: 0)
            self.cells_cf_session_step_device_ptrs = _S3Fn(lambda *a: 0)
            self.cells_cf_session_finish = _S3Fn(lambda *a: 0)
            self.cells_cf_session_close = _S3Fn(lambda *a: 0)

    fake_tc3 = type("_FakeTc3", (), {"arch_profile": arch_profile_for("sm_89")})()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            FusedCudaEngine, "_build",
            lambda self: (Path("fake.so"), 0.0, "fakeid", PtxasDiagnostics("", ())),
        )
        mp.setattr(_eng_mod.ct, "CDLL", lambda path: _S3Dll())

        eng_s3 = FusedCudaEngine(base, toolchain=fake_tc3)
        assert eng_s3.warp_smem_bytes == 10488 <= 12288
        assert eng_s3.get_warp_occupancy() == 8
        # Chunked heterogeneous worlds + AdaptiveSubstepConfig
        res_chk = eng_s3.run_trajectories(
            keys=[1, 2, 3, 4], signs=signs4, policies=[PolicyMode.CLOSED_LOOP] * 4,
            world_params_batch=w_batch, adaptive_substep=cfg_canon,
            seconds=0.0125, tier="endpoint", record_events=False, max_batch_chunk=2,
        )
        assert len(s3_calls) == 2
        assert res_chk.metadata["heterogeneous_worlds"] is True
        assert res_chk.metadata["adaptive_substep"]["post_switch_substep_factor"] == 4
        assert np.allclose(s3_calls[0][6], np.stack([w_c1.to_c_array(), w_c2.to_c_array()]))
        assert np.allclose(s3_calls[1][6], np.stack([w_sl.to_c_array(), w_pl.to_c_array()]))
        assert all(c[3] == 1 and c[4] == 0.00625 and c[5] == 4 for c in s3_calls)

        # Multi-GPU upfront refusal on decoupled_native_ring=True without switch_rings -> 0 launches
        multi_s3 = MultiGpuFusedEngine(base, devices=(0, 1), toolchain=fake_tc3)
        s3_calls.clear()
        s3_uploads.clear()
        with pytest.raises(ValueError, match="decoupled_native_ring"):
            multi_s3.run_trajectories(
                keys=[1, 2, 3, 4], signs=signs4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                decoupled_native_ring=True, seconds=0.0125, tier="endpoint", record_events=False,
            )
        with pytest.raises(ValueError, match="adaptive_substep"):
            multi_s3.run_trajectories(
                keys=[1, 2, 3, 4], signs=signs4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                adaptive_substep=AdaptiveSubstepConfig(
                    post_switch_window_s=0.01, post_switch_substep_factor=1
                ),
                seconds=0.0125, tier="endpoint", record_events=False,
            )
        assert s3_calls == [] and s3_uploads == []
        # Multi-GPU slicing of world_params_batch
        multi_s3.run_trajectories(
            keys=[1, 2, 3, 4], signs=signs4, policies=[PolicyMode.CLOSED_LOOP] * 4,
            world_params_batch=w_batch, adaptive_substep=cfg_canon,
            seconds=0.0125, tier="endpoint", record_events=False,
        )
        assert len(s3_calls) == 2
        assert sum(c[1] for c in s3_calls) == 4
        assert all(c[6] is not None and c[6].shape[0] == c[1] for c in s3_calls)

        # Bug #1 upfront seed_x bounds refusal in FusedCudaEngine._validate_inputs() (0 launches)
        eng_comp = FusedCudaEngine(ir_comp_ok, toolchain=fake_tc3)
        s3_calls.clear()
        sx_oob_empty = ir_comp_ok.signal0.copy()
        sx_oob_empty[rf] = 40.0 * u_m
        with pytest.raises(ValueError, match="complement_empty"):
            eng_comp.run_trajectories(
                keys=[1, 2], signs=[0, 0], policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 2,
                seed_x=sx_oob_empty, seconds=0.0125, tier="endpoint", record_events=False,
            )
        sx_oob_bound = ir_comp_ok.signal0.copy()
        sx_oob_bound[rf + 2] = 40.0 * u_m
        with pytest.raises(ValueError, match="boltzmann_ring_flip"):
            eng_comp.run_trajectories(
                keys=[1, 2], signs=[0, 0], policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 2,
                seed_x=sx_oob_bound, seconds=0.0125, tier="endpoint", record_events=False,
            )
        assert s3_calls == []


def test_stage4_track_a_and_hook_c_copy_audit(tmp_path: Path) -> None:
    """Verify Hook D conformational switch-table indexing & Hook C copy-conservation audit."""
    base = build_minimal_swimmer_ir(name="s4_a_base", include_site_classes=True)
    ns = base.n_shafts
    ms = 6

    # 1. Build a valid conformational-state switch-ring spec with asymmetric rates across conf_s
    rw = np.zeros((ns, ms + 1, 2, 2), dtype=np.float64)
    sr = np.zeros((ns, ms + 1, 2, 2), dtype=np.float64)
    sl = np.zeros((ns, ms + 1, 2, 2), dtype=np.float64)
    for sh in range(ns):
        for n in range(ms + 1):
            rw[sh, n, 0, 0] = -0.25 - 0.02 * sh
            rw[sh, n, 0, 1] = 0.08
            rw[sh, n, 1, 0] = 0.35 + 0.03 * sh
            rw[sh, n, 1, 1] = -0.05
            # Conformation 0 favors CCW (kr > kf); conformation 1 favors CW (kf > kr)
            kf0 = 0.6 + 0.1 * n
            kr0 = 3.2 + 0.05 * n
            kf1 = 4.1 + 0.12 * n
            kr1 = 0.9 + 0.04 * n
            sr[sh, n, 0, 0], sr[sh, n, 0, 1] = kf0, kr0
            sr[sh, n, 1, 0], sr[sh, n, 1, 1] = kf1, kr1
            # State log-potentials L[sh, n, conf_s, dir_bit] with L[s, 1] - L[s, 0] = ln(kf/kr)
            sl[sh, n, 0, 0] = 0.15 * (sh + 1)
            sl[sh, n, 0, 1] = sl[sh, n, 0, 0] + math.log(kf0 / kr0)
            sl[sh, n, 1, 0] = -0.22 * (sh + 1) + 0.05 * n
            sl[sh, n, 1, 1] = sl[sh, n, 1, 0] + math.log(kf1 / kr1)

    eb = float(np.max(sr[..., 0])) + 1.0
    xb = float(np.max(sr[..., 1])) + 1.0
    sw_conf = SwitchRingSpec.create(
        n_shafts=ns,
        max_ring_sites=ms,
        refresh_streams_per_shaft=2,
        refresh_rates_s=np.full(ns, 4.0, dtype=np.float64),
        ring_weight_table=rw,
        switch_rate_table=sr,
        switch_log_table=sl,
        entry_bound_rate_s=eb,
        exit_bound_rate_s=xb,
        refresh_transition_mode="boltzmann_ring_flip",
        refresh_couple_direction_log=True,
        switch_table_mode=SwitchTableMode.CONFORMATIONAL,
    )
    assert sw_conf.switch_table_mode == "conformational"
    assert sw_conf.switch_table_mode_enum == SwitchTableMode.CONFORMATIONAL
    assert sw_conf.has_stage3_extensions
    assert sw_conf.verify(ns) == ()

    # Serialization roundtrip + legacy payload without switch_table_mode defaults to "direction"
    d_conf = sw_conf.to_dict(sidecar_dir=tmp_path, save_external=True)
    assert d_conf["switch_table_mode"] == "conformational"
    sw_conf_rt = SwitchRingSpec.from_dict(d_conf, sidecar_dir=tmp_path)
    assert sw_conf_rt.switch_table_mode == "conformational"
    assert sw_conf_rt.verify(ns) == ()

    # Default "direction" IR SHA-256 & codegen invariance
    sw_dir = _make_hook_d_ir(base, max_ring_sites=ms).switch_rings
    assert sw_dir is not None
    d_dir_legacy = sw_dir.to_dict(sidecar_dir=tmp_path, save_external=True, table_prefix="leg")
    d_dir_legacy.pop("switch_table_mode", None)
    sw_dir_rt = SwitchRingSpec.from_dict(d_dir_legacy, sidecar_dir=tmp_path)
    assert sw_dir_rt.switch_table_mode == "direction"
    ir_dir = replace(base, switch_rings=sw_dir)._rehash()
    ir_dir_rt = replace(base, switch_rings=sw_dir_rt)._rehash()
    assert ir_dir.sha256 == ir_dir_rt.sha256
    hdr_dir = render_graph_header(ir_dir)
    assert "constexpr int RING_SWITCH_TABLE_MODE = 0;" in hdr_dir
    sig_conf = base.signal0.copy()
    sp_conf = list(base.species)
    rf_c = base.signal_roles.ring_first
    for sh in range(ns):
        for off in range(3):
            idx_r = rf_c + 3 * sh + off
            sig_conf[idx_r] = min(float(sig_conf[idx_r]), 2.0 * base.motor.unit_to_uM)
            sp_conf[idx_r] = replace(sp_conf[idx_r], initial=float(sig_conf[idx_r]))
    ir_conf = replace(
        base,
        signal0=sig_conf,
        species=tuple(sp_conf),
        switch_rings=sw_conf,
    )._rehash()
    assert ir_conf.verify().ok, ir_conf.verify().errors
    hdr_conf = render_graph_header(ir_conf)
    assert "constexpr int RING_SWITCH_TABLE_MODE = 1;" in hdr_conf
    assert _build_cache_header_bytes(hdr_conf) != _build_cache_header_bytes(hdr_dir)

    # Negative verify() checks: invalid mode combo, broken detailed balance, one-sided zero,
    # non-zero dL at zero rate, and catastrophic cancellation breaking 4-state cycle closure
    sw_bad_combo = SwitchRingSpec.create(
        n_shafts=ns, max_ring_sites=ms, refresh_streams_per_shaft=2,
        refresh_rates_s=np.full(ns, 4.0), ring_weight_table=np.abs(rw),
        switch_rate_table=sr, switch_log_table=sl,
        entry_bound_rate_s=eb, exit_bound_rate_s=xb,
        refresh_transition_mode="audit_only",
        switch_table_mode="conformational",
    )
    assert any("boltzmann_ring_flip" in e for e in sw_bad_combo.verify(ns))

    sl_bad_db = sl.copy()
    sl_bad_db[0, 2, 1, 1] += 0.25
    sw_bad_db = SwitchRingSpec.create(
        n_shafts=ns, max_ring_sites=ms, refresh_streams_per_shaft=2,
        refresh_rates_s=np.full(ns, 4.0), ring_weight_table=rw,
        switch_rate_table=sr, switch_log_table=sl_bad_db,
        entry_bound_rate_s=eb, exit_bound_rate_s=xb,
        refresh_transition_mode="boltzmann_ring_flip",
        switch_table_mode="conformational",
    )
    errs_db = sw_bad_db.verify(ns)
    assert any("ln(k_entry/k_exit)" in e for e in errs_db)
    assert any("4-state kinetic cycle" in e for e in errs_db)

    sr_onesided = sr.copy()
    sr_onesided[1, 1, 0, 1] = 0.0
    sw_onesided = SwitchRingSpec.create(
        n_shafts=ns, max_ring_sites=ms, refresh_streams_per_shaft=2,
        refresh_rates_s=np.full(ns, 4.0), ring_weight_table=rw,
        switch_rate_table=sr_onesided, switch_log_table=sl,
        entry_bound_rate_s=eb, exit_bound_rate_s=xb,
        refresh_transition_mode="boltzmann_ring_flip",
        switch_table_mode="conformational",
    )
    assert any("one-sided zero" in e for e in sw_onesided.verify(ns))

    rw_huge = rw.copy()
    rw_huge[0, 0, 0, 0] = 0.0
    rw_huge[0, 0, 1, 0] = 1.0e14
    sw_bad_cyc = SwitchRingSpec.create(
        n_shafts=ns, max_ring_sites=ms, refresh_streams_per_shaft=2,
        refresh_rates_s=np.full(ns, 4.0), ring_weight_table=rw_huge,
        switch_rate_table=sr, switch_log_table=sl,
        entry_bound_rate_s=eb, exit_bound_rate_s=xb,
        refresh_transition_mode="boltzmann_ring_flip",
        switch_table_mode="conformational",
    )
    assert any("4-state cycle" in e for e in sw_bad_cyc.verify(ns))

    # Common additive offset in ring_weight_table cancels cleanly in state-difference log-ratio
    for exp_b in (19, 52):
        b_off = float(2.0**exp_b)
        u_b = math.ulp(b_off)
        rw_off = np.broadcast_to(np.array([[b_off, 0.0], [b_off, u_b]]), (1, ms + 1, 2, 2)).copy()
        sr_off = np.broadcast_to(np.array([math.exp(u_b), 1.0]), (1, ms + 1, 2, 2)).copy()
        sl_off = np.broadcast_to(np.array([0.5 * u_b, 1.5 * u_b]), (1, ms + 1, 2, 2)).copy()
        sw_off = SwitchRingSpec.create(
            n_shafts=1, max_ring_sites=ms, refresh_streams_per_shaft=2,
            refresh_rates_s=[4.0], ring_weight_table=rw_off,
            switch_rate_table=sr_off, switch_log_table=sl_off,
            entry_bound_rate_s=8.0, exit_bound_rate_s=8.0,
            refresh_transition_mode="boltzmann_ring_flip",
            ring_occupancy_mode="complement_empty",
            refresh_couple_direction_log=True,
            switch_table_mode="conformational",
            allow_zero_ring_species=True,
        )
        assert sw_off.verify(1) == ()
        st_off = base.motor.unit_to_uM * np.array([ms - 2, 1, 1], dtype=np.float64)
        for d_bit in (0, 1):
            r_off = apply_refresh_transition_cpu(
                sw_off, ThinningTrackerCpu(), 0.01, 0, 0.8, st_off, 0,
                ring_first=0, unit_to_uM=base.motor.unit_to_uM,
                native_dir_bit=d_bit, kb_t_pJ=base.capacitor.kb_pJ,
            )
            assert r_off.ok and r_off.new_ring_state == 0 and r_off.transition_heat_pJ == 0.0

    # N1: switch_table_mode="conformational" + refresh_couple_direction_log=False MUST still
    # reject broken 4-state cycles (asymmetric dL across conf_s) and accept consistent ones!
    sw_uncoupled_bad = SwitchRingSpec.create(
        n_shafts=ns, max_ring_sites=ms, refresh_streams_per_shaft=2,
        refresh_rates_s=np.full(ns, 4.0), ring_weight_table=rw,
        switch_rate_table=sr, switch_log_table=sl,
        entry_bound_rate_s=eb, exit_bound_rate_s=xb,
        refresh_transition_mode="boltzmann_ring_flip",
        refresh_couple_direction_log=False,
        switch_table_mode="conformational",
    )
    assert any("4-state cycle" in e for e in sw_uncoupled_bad.verify(ns))
    sr_unc = sr.copy()
    sl_unc = sl.copy()
    sr_unc[:, :, 1, :] = sr_unc[:, :, 0, :]
    sl_unc[:, :, 1, 1] = sl_unc[:, :, 1, 0] + (sl_unc[:, :, 0, 1] - sl_unc[:, :, 0, 0])
    sw_uncoupled_ok = SwitchRingSpec.create(
        n_shafts=ns, max_ring_sites=ms, refresh_streams_per_shaft=2,
        refresh_rates_s=np.full(ns, 4.0), ring_weight_table=rw,
        switch_rate_table=sr_unc, switch_log_table=sl_unc,
        entry_bound_rate_s=eb, exit_bound_rate_s=xb,
        refresh_transition_mode="boltzmann_ring_flip",
        refresh_couple_direction_log=False,
        switch_table_mode="conformational",
    )
    assert sw_uncoupled_ok.verify(ns) == ()

    # CPU conformational switch + mixed 4-state cycle (0,0)->(1,0)->(1,1)->(0,1)->(0,0) == 0
    kbt = base.capacitor.kb_pJ
    sh_t, n_t = 2, 3
    stream_t = sh_t * sw_conf.refresh_streams_per_shaft
    x_cyc = sig_conf.copy()
    x_cyc[rf_c + 3 * sh_t + 2] = float(n_t) * base.motor.unit_to_uM
    trk = ThinningTrackerCpu()
    r1 = apply_refresh_transition_cpu(
        sw_conf, trk, 0.01, stream_t, 0.0, x_cyc, 0,
        ring_first=rf_c, unit_to_uM=base.motor.unit_to_uM,
        native_dir_bit=0, kb_t_pJ=kbt,
    )
    assert r1.ok and r1.did_transition and r1.new_ring_state == 1
    ok2, sw2, d2, tok2, q2, err2 = eval_reversible_mark_switch_cpu(
        sw_conf, sh_t, n_t, 0, +1, 0.0, kb_t_pJ=kbt, ring_conf_state=1,
    )
    assert ok2 and sw2 and d2 == 1 and tok2 == 1 and err2 == 0
    r3 = apply_refresh_transition_cpu(
        sw_conf, trk, 0.02, stream_t, 1.0, x_cyc, 1,
        ring_first=rf_c, unit_to_uM=base.motor.unit_to_uM,
        native_dir_bit=1, kb_t_pJ=kbt,
    )
    assert r3.ok and r3.did_transition and r3.new_ring_state == 0
    ok4, sw4, d4, tok4, q4, err4 = eval_reversible_mark_switch_cpu(
        sw_conf, sh_t, n_t, 1, -1, 0.0, kb_t_pJ=kbt, ring_conf_state=0,
    )
    assert ok4 and sw4 and d4 == 0 and tok4 == -1 and err4 == 0
    assert abs(r1.transition_heat_pJ + q2 + r3.transition_heat_pJ + q4) < 1e-22

    # Imposed tape & decoupled replay parity + fail-closed on missing ring_conf_state
    ok_imp, did_imp, st_imp, q_imp, err_imp = eval_imposed_direction_tape_cpu(
        np.array([1, -1], dtype=np.int32), 0, sw_conf, sh_t, n_t, 0,
        kb_t_pJ=kbt, ring_conf_state=1,
    )
    assert ok_imp and did_imp and st_imp == 1 and err_imp == 0 and q_imp == q2
    ok_dec = eval_decoupled_direction_tape_cpu(
        np.array([0], dtype=np.int32), 0, sw_conf, sh_t, n_t, 0, 0, +1, 0.0,
        kb_t_pJ=kbt, ring_conf_state=1,
    )
    assert ok_dec.ok and ok_dec.native_did_switch and ok_dec.native_heat_pJ == q2
    assert not ok_dec.mech_did_switch and ok_dec.mech_heat_pJ == 0.0
    ok_miss, *_ = eval_reversible_mark_switch_cpu(sw_conf, sh_t, n_t, 0, +1, 0.0, kb_t_pJ=kbt)
    assert not ok_miss

    # 2. Hook C connected-component copy conservation in FusedGraphIR.audit_batch(mode="study")
    base_c = _make_hook_c_ir(base)
    dj0 = base_c.discrete_jumps
    assert dj0 is not None
    assert dj0.connected_components() == ((0, 1, 2, 3), (4, 5, 6, 7))
    dj_ev = replace(
        dj0,
        replaces_continuous_site_pairs=False,
        remainder_mode="evolving",
        chemistry_integrator="rk3_simpson",
    )
    q_uM = float(dj_ev.molecule_quantum_uM)

    def _run_copy_audit(
        init_cp: np.ndarray, final_cp: np.ndarray | None, alpha: float | None = None
    ):
        x_s = base_c.signal0.copy()
        sp_list = list(base_c.species)
        if alpha is not None:
            sp0 = int(dj_ev.species_indices[0])
            x_s[sp0] = q_uM * (1.0 + alpha)
            sp_list[sp0] = replace(sp_list[sp0], initial=float(x_s[sp0]))
        ir_t = replace(
            base_c,
            signal0=x_s,
            species=tuple(sp_list),
            discrete_jumps=replace(dj_ev, initial_copies=init_cp),
        )._rehash()
        assert ir_t.verify().ok, ir_t.verify().errors
        sd = ir_t.start_delta
        fv = np.zeros((1, len(VIEW_ROW)), dtype=np.float64)
        fv[0, VIEW_ROW["voltage_mV"]] = ir_t.capacitor.v0 * 1000.0
        fv[0, VIEW_ROW["minimum_energy_ratio"]] = 5.0
        fv[0, VIEW_ROW["minimum_biochemical_uM"]] = float(
            np.min(continuous_remainder_concentrations(ir_t.discrete_jumps, x_s, init_cp))
        )
        return ir_t.audit_batch(
            x_s, sd, fv, sd[None, :], x_s[None, :],
            np.zeros((1, ir_t.n_reactions), dtype=np.float64),
            final_cycles=np.zeros((1, ir_t.n_cycles), dtype=np.float64),
            mode="study", view_row=VIEW_ROW,
            final_jump_copies=None if final_cp is None else final_cp[None, :],
        )

    z = dj_ev.initial_copies.copy()
    z[0] -= 1
    a_ok = _run_copy_audit(z, z)
    assert a_ok.passed and a_ok.max_jump_copy_err == 0
    a_miss = _run_copy_audit(z, None)
    assert not a_miss.passed and a_miss.max_jump_copy_err is None
    assert "jump_copy_conservation" in a_miss.unmeasured_checks
    z_swap = z.copy()
    z_swap[[0, 4]] = z[[4, 0]]
    a_swap = _run_copy_audit(z, z_swap)
    assert not a_swap.passed and a_swap.max_jump_copy_err == 1

    # Equal-free-energy remainder root where 1-copy and 0-copy separable free energies match
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if (mid + 1.0) * math.log1p(mid) - mid * math.log(mid) < 1.0:
            lo = mid
        else:
            hi = mid
    z1 = z.copy()
    z1[0] = 1
    z_lost = z1.copy()
    z_lost[0] = 0
    a_one_ok = _run_copy_audit(z1, z1, alpha=mid)
    assert a_one_ok.passed and a_one_ok.max_jump_copy_err == 0
    a_one_lost = _run_copy_audit(z1, z_lost, alpha=mid)
    assert not a_one_lost.passed and a_one_lost.max_jump_copy_err == 1
    a_off_lost = _run_copy_audit(z1, z_lost, alpha=0.125)
    assert not a_off_lost.passed and a_off_lost.max_jump_copy_err == 1

    # B1: frozen-remainder Hook C omitting final_jump_copies MUST fail mode="study" and record
    # "jump_copy_conservation" in unmeasured_checks for BOTH mode="study" and mode="quick"!
    fv_frz = np.zeros((1, len(VIEW_ROW)), dtype=np.float64)
    fv_frz[0, VIEW_ROW["voltage_mV"]] = base_c.capacitor.v0 * 1000.0
    fv_frz[0, VIEW_ROW["minimum_energy_ratio"]] = 5.0
    fv_frz[0, VIEW_ROW["minimum_biochemical_uM"]] = float(np.min(base_c.signal0))
    for aud_mode, expect_pass in (("study", False), ("quick", True)):
        a_frz_miss = base_c.audit_batch(
            base_c.signal0, base_c.start_delta, fv_frz, base_c.start_delta[None, :],
            base_c.signal0[None, :], np.zeros((1, base_c.n_reactions), dtype=np.float64),
            final_cycles=np.zeros((1, base_c.n_cycles), dtype=np.float64),
            mode=aud_mode, view_row=VIEW_ROW, final_jump_copies=None,
        )
        assert a_frz_miss.passed is expect_pass
        assert a_frz_miss.max_jump_copy_err is None
        assert "jump_copy_conservation" in a_frz_miss.unmeasured_checks
    a_frz_ok = base_c.audit_batch(
        base_c.signal0, base_c.start_delta, fv_frz, base_c.start_delta[None, :],
        base_c.signal0[None, :], np.zeros((1, base_c.n_reactions), dtype=np.float64),
        final_cycles=np.zeros((1, base_c.n_cycles), dtype=np.float64),
        mode="study", view_row=VIEW_ROW, final_jump_copies=dj0.initial_copies[None, :],
    )
    assert a_frz_ok.passed and a_frz_ok.max_jump_copy_err == 0
    assert "jump_copy_conservation" not in a_frz_ok.unmeasured_checks

    # 3. Overflow- and subnormal-safe extreme rate-ratio log handling in verify() (B2)
    from cells.execution.cuda_fused.hooks import _safe_log_ratio

    k_lo, k_hi = math.ldexp(1.0, -540), math.ldexp(1.0, 540)
    log_ex_hi = math.log(k_hi) - math.log(k_lo)  # +1080 * ln(2) ~= +748.598955
    k_sub_num = 1.5 * math.ldexp(1.0, -1000)
    k_sub_den = 1.3 * math.ldexp(1.0, 60)
    exact_sub_log = math.log(k_sub_num) - math.log(k_sub_den)
    assert abs(_safe_log_ratio(k_sub_num, k_sub_den) - exact_sub_log) < 1e-12
    sr_ext = sr.copy()
    sl_ext = sl.copy()
    sr_ext[0, 0, 0, 0], sr_ext[0, 0, 0, 1] = k_lo, k_hi
    sl_ext[0, 0, 0, 0], sl_ext[0, 0, 0, 1] = 0.0, -log_ex_hi
    sr_ext[0, 1, 0, 0], sr_ext[0, 1, 0, 1] = k_sub_num, k_sub_den
    sl_ext[0, 1, 0, 0], sl_ext[0, 1, 0, 1] = 0.0, exact_sub_log
    sw_ext = SwitchRingSpec.create(
        n_shafts=ns, max_ring_sites=ms, refresh_streams_per_shaft=2,
        refresh_rates_s=np.full(ns, 4.0), ring_weight_table=rw,
        switch_rate_table=sr_ext, switch_log_table=sl_ext,
        entry_bound_rate_s=k_hi, exit_bound_rate_s=k_hi,
        refresh_transition_mode="boltzmann_ring_flip",
        switch_table_mode="conformational",
    )
    assert sw_ext.verify(ns) == ()
    dj_ext = DiscreteJumpSpec.create(
        molecule_quantum_uM=1.0, species_indices=[0, 1], initial_copies=[2, 2],
        src_species=[0, 1], dst_species=[1, 0], cofactor_in=[-1, -1], cofactor_out=[-1, -1],
        parent_rxn_id=[0, 0], parent_rxn_sign=[1, -1], team_class=[0, 0],
        direction=[0, 0], is_reverse=[0, 1], rate_const=[k_lo, k_hi],
        n_activity_groups=1, channel_group=[0, 0], group_team_class=[0],
        group_shift_delta=[[0.0]],
    )
    rxn_ext = ReactionSpec(0, "ext_pair", (0,), (1,), k_lo, k_hi)
    assert dj_ext.verify(
        2, 2, 1, 1, [rxn_ext], np.array([3.0, 3.0]), 1000.0,
        signal_mu=np.array([-log_ex_hi, 0.0]),
    ) == ()

    # 4. External D571 review regressions (#3a, #3b, #5a, #5b)
    # #3a: Frozen-mode per-site consistency (300/300 -> 298/302 negative rem & 299/301 positive rem)
    zero_rxns = np.zeros((1, base_c.n_reactions), dtype=np.float64)
    zero_cycs = np.zeros((1, base_c.n_cycles), dtype=np.float64)
    for delta_cp in (2, 1):
        cp_frz_bad = dj0.initial_copies.copy()
        cp_frz_bad[0] -= delta_cp
        cp_frz_bad[1] += delta_cp
        a_frz_site = base_c.audit_batch(
            base_c.signal0, base_c.start_delta, fv_frz, base_c.start_delta[None, :],
            base_c.signal0[None, :], zero_rxns, final_cycles=zero_cycs,
            mode="study", view_row=VIEW_ROW, final_jump_copies=cp_frz_bad[None, :],
        )
        assert not a_frz_site.passed and a_frz_site.max_jump_copy_err == 0

    # #3a: Evolving-mode negative implied remainder (300/300 -> 298/302) rejected
    z_ev_base = dj0.initial_copies.copy()
    z_ev_neg = z_ev_base.copy()
    z_ev_neg[0] -= 2
    z_ev_neg[1] += 2
    a_ev_neg = _run_copy_audit(z_ev_base, z_ev_neg)
    assert not a_ev_neg.passed and a_ev_neg.max_jump_copy_err == 0

    # #3b: Extreme 2^62*4 / uint64(2^63)*2 / big-int(2^64) host copy counts never wrap int64
    cp_i64_wrap = dj0.initial_copies.astype(np.int64).copy()
    cp_i64_wrap[0:4] += 1 << 62
    a_i64_wrap = base_c.audit_batch(
        base_c.signal0, base_c.start_delta, fv_frz, base_c.start_delta[None, :],
        base_c.signal0[None, :], zero_rxns, final_cycles=zero_cycs,
        mode="study", view_row=VIEW_ROW, final_jump_copies=cp_i64_wrap[None, :],
    )
    assert not a_i64_wrap.passed and a_i64_wrap.max_jump_copy_err == (1 << 64)

    cp_u64_wrap = dj0.initial_copies.astype(np.uint64).copy()
    cp_u64_wrap[0] += np.uint64(1 << 63)
    cp_u64_wrap[1] += np.uint64(1 << 63)
    a_u64_wrap = base_c.audit_batch(
        base_c.signal0, base_c.start_delta, fv_frz, base_c.start_delta[None, :],
        base_c.signal0[None, :], zero_rxns, final_cycles=zero_cycs,
        mode="study", view_row=VIEW_ROW, final_jump_copies=cp_u64_wrap[None, :],
    )
    assert not a_u64_wrap.passed and a_u64_wrap.max_jump_copy_err == (1 << 64)

    cp_py64 = [int(v) for v in dj0.initial_copies]
    cp_py64[0] += 1 << 64
    a_py64 = base_c.audit_batch(
        base_c.signal0, base_c.start_delta, fv_frz, base_c.start_delta[None, :],
        base_c.signal0[None, :], zero_rxns, final_cycles=zero_cycs,
        mode="study", view_row=VIEW_ROW, final_jump_copies=[cp_py64],
    )
    assert not a_py64.passed and a_py64.max_jump_copy_err == (1 << 64)

    cp_neg = dj0.initial_copies.copy()
    cp_neg[0] = -1
    cp_neg[1] += dj0.initial_copies[0] + 1
    a_neg_cp = base_c.audit_batch(
        base_c.signal0, base_c.start_delta, fv_frz, base_c.start_delta[None, :],
        base_c.signal0[None, :], zero_rxns, final_cycles=zero_cycs,
        mode="study", view_row=VIEW_ROW, final_jump_copies=cp_neg[None, :],
    )
    assert not a_neg_cp.passed

    for bad_final_dtype in (
        np.full((1, dj0.n_jump_species), math.nan, dtype=np.float64),
        np.ones((1, dj0.n_jump_species), dtype=np.bool_),
        [[True] + [int(v) for v in dj0.initial_copies[1:]]],
    ):
        with pytest.raises(ValueError):
            base_c.audit_batch(
                base_c.signal0, base_c.start_delta, fv_frz, base_c.start_delta[None, :],
                base_c.signal0[None, :], zero_rxns, final_cycles=zero_cycs,
                mode="study", view_row=VIEW_ROW, final_jump_copies=bad_final_dtype,
            )

    for bad_seed_cp in (
        dj0.initial_copies.astype(np.uint64) + np.uint64(1 << 63),
        [int(dj0.initial_copies[0]) + (1 << 64)] + [int(v) for v in dj0.initial_copies[1:]],
        np.full(dj0.n_jump_species, -1, dtype=np.int32),
        [True] + [int(v) for v in dj0.initial_copies[1:]],
    ):
        with pytest.raises(ValueError):
            base_c.audit_batch(
                base_c.signal0, base_c.start_delta, fv_frz, base_c.start_delta[None, :],
                base_c.signal0[None, :], zero_rxns, final_cycles=zero_cycs,
                mode="study", view_row=VIEW_ROW,
                final_jump_copies=dj0.initial_copies[None, :],
                seed_jump_copies=bad_seed_cp,
            )

    # #5a: Legacy SwitchTableMode.DIRECTION + BOLTZMANN_RING_FLIP + coupled off-diag +0.5 refused
    for od_idx in ((0, 1), (1, 0)):
        sl_dir_bad = sw_dir.switch_log_table.copy()
        sl_dir_bad[0, 2, od_idx[0], od_idx[1]] += 0.5
        sw_dir_bad = SwitchRingSpec.create(
            n_shafts=ns, max_ring_sites=ms,
            refresh_streams_per_shaft=sw_dir.refresh_streams_per_shaft,
            refresh_rates_s=sw_dir.refresh_rates_s,
            ring_weight_table=sw_dir.ring_weight_table,
            switch_rate_table=sw_dir.switch_rate_table,
            switch_log_table=sl_dir_bad,
            entry_bound_rate_s=sw_dir.entry_bound_rate_s,
            exit_bound_rate_s=sw_dir.exit_bound_rate_s,
            refresh_transition_mode="boltzmann_ring_flip",
            refresh_couple_direction_log=True,
            switch_table_mode="direction",
        )
        errs_dir_od = sw_dir_bad.verify(ns)
        assert any("4-state cycle closure" in e for e in errs_dir_od)

    sl_dir_bal = sw_dir.switch_log_table.copy()
    sl_dir_bal[:, :, 1, 0] = 0.25
    sl_dir_bal[:, :, 0, 1] = -0.25
    sw_dir_bal = SwitchRingSpec.create(
        n_shafts=ns, max_ring_sites=ms,
        refresh_streams_per_shaft=sw_dir.refresh_streams_per_shaft,
        refresh_rates_s=sw_dir.refresh_rates_s,
        ring_weight_table=sw_dir.ring_weight_table,
        switch_rate_table=sw_dir.switch_rate_table,
        switch_log_table=sl_dir_bal,
        entry_bound_rate_s=sw_dir.entry_bound_rate_s,
        exit_bound_rate_s=sw_dir.exit_bound_rate_s,
        refresh_transition_mode="boltzmann_ring_flip",
        refresh_couple_direction_log=True,
        switch_table_mode="direction",
    )
    assert sw_dir_bal.verify(ns) == ()

    # #5b: Inconsistent parent reaction direction, team_class, or reversed stoichiometry refused
    bad_dir_arr = dj0.direction.copy()
    bad_dir_arr[0] = 1
    bad_dir_arr[1] = 1
    rep_bad_dir = (
        replace(base_c, discrete_jumps=replace(dj0, direction=bad_dir_arr))._rehash().verify()
    )
    assert not rep_bad_dir.ok and any("modifier.direction" in e for e in rep_bad_dir.errors)

    bad_tc_arr = dj0.team_class.copy()
    bad_cg_arr = dj0.channel_group.copy()
    bad_tc_arr[0] = 1
    bad_tc_arr[1] = 1
    bad_cg_arr[0] = 1
    bad_cg_arr[1] = 1
    rep_bad_tc = replace(
        base_c, discrete_jumps=replace(dj0, team_class=bad_tc_arr, channel_group=bad_cg_arr)
    )._rehash().verify()
    assert not rep_bad_tc.ok and any("modifier.team_class" in e for e in rep_bad_tc.errors)

    rxns_rev = list(base_c.reactions)
    p0_id = int(dj0.parent_rxn_id[0])
    rxns_rev[p0_id] = replace(
        rxns_rev[p0_id],
        reactants=rxns_rev[p0_id].products,
        products=rxns_rev[p0_id].reactants,
    )
    errs_rev_p = dj0.verify(
        base_c.n_internal, base_c.n_species_total, base_c.n_classes,
        base_c.n_reactions, rxns_rev, base_c.signal0, base_c.capacitor.ions,
        signal_mu=base_c.signal_mu,
    )
    assert any("does not match parent reaction" in e for e in errs_rev_p)

    # 5. Lean pre-landing precision regressions (dev-conf-k2, dev-cycle-k2, dev-gap-offset)
    def _mk_prec_ring(
        t_mode: str,
        coupled: bool,
        rates_arr: np.ndarray,
        logs_arr: np.ndarray,
        weights_arr: np.ndarray,
    ) -> SwitchRingSpec:
        return SwitchRingSpec.create(
            n_shafts=1, max_ring_sites=ms, refresh_streams_per_shaft=2,
            refresh_rates_s=[4.0], ring_weight_table=weights_arr,
            switch_rate_table=rates_arr, switch_log_table=logs_arr,
            entry_bound_rate_s=8.0, exit_bound_rate_s=8.0,
            refresh_transition_mode="boltzmann_ring_flip",
            ring_occupancy_mode="complement_empty",
            refresh_couple_direction_log=coupled,
            switch_table_mode=t_mode,
            allow_zero_ring_species=True,
        )

    b_big = float(2**54)
    ln2 = math.log(2.0)
    # 5a/5b: Conformational uncoupled & shifted coupled cancellation at interior k=2 (dev-conf-k2)
    r_c2 = np.ones((1, ms + 1, 2, 2), dtype=np.float64)
    r_c2[0, 5, 1, 0] = 2.0
    l_c2_base = np.zeros_like(r_c2)
    l_c2_base[0, 5, 1, 1] = ln2
    w_c2_bal = np.zeros_like(r_c2)
    w_c2_bal[0, 5, 1] = (-2.0 * b_big, b_big)
    assert _mk_prec_ring("conformational", False, r_c2, l_c2_base, w_c2_bal).verify(1)
    assert _mk_prec_ring("conformational", True, r_c2, l_c2_base, w_c2_bal).verify(1) == ()
    l_c2_sh = l_c2_base.copy()
    l_c2_sh[0, 5, 0, :] = -b_big
    w_c2_sh = np.zeros_like(r_c2)
    w_c2_sh[0, 5, 1] = (-3.0 * b_big, b_big)
    assert _mk_prec_ring("conformational", True, r_c2, l_c2_sh, w_c2_sh).verify(1)

    # 5c: Direction coupled s-2t = -6a > 1e-10 masked at k!=2 by W slope 2^20 (dev-cycle-k2)
    a_sm = float(2.0**-35)
    s20 = float(2**20)
    r_d2 = np.zeros((1, ms + 1, 2, 2), dtype=np.float64)
    r_d2[:, :, 0, 0] = 1.0
    r_d2[:, :, 1, 1] = 1.0
    w_d2 = np.zeros_like(r_d2)
    w_d2[0, 5, 1] = (-2.0 * s20, s20)
    l_d2_zero = np.zeros_like(r_d2)
    assert _mk_prec_ring("direction", True, r_d2, l_d2_zero, w_d2).verify(1) == ()
    l_d2_bad = np.zeros_like(r_d2)
    l_d2_bad[0, 5] = ((a_sm, 0.0), (-2.0 * a_sm, a_sm))
    assert _mk_prec_ring("direction", True, r_d2, l_d2_bad, w_d2).verify(1)

    # 5d: Individual redraw gap cancellation surviving zero 4-state cycle sum (dev-gap-offset)
    for t_mode in ("direction", "conformational"):
        for b_off, g_val, expect_err in (
            (0.0, ln2, False),
            (b_big, 0.0, False),
            (b_big, ln2, True),
        ):
            r_g = np.ones((1, ms + 1, 2, 2), dtype=np.float64)
            if t_mode == "direction":
                r_g.fill(0.0)
                r_g[:, :, 0, 0] = math.exp(g_val)
                r_g[:, :, 1, 1] = 1.0
            l_g = np.zeros_like(r_g)
            if t_mode == "conformational":
                l_g[:] = ((-b_off, -b_off), (g_val, g_val))
            else:
                l_g[:] = ((-g_val, -b_off), (b_off, g_val))
            w_g = np.zeros_like(r_g)
            w_g[:, :, 1, 0] = -b_off
            errs_g = _mk_prec_ring(t_mode, True, r_g, l_g, w_g).verify(1)
            assert bool(errs_g) is expect_err, (t_mode, b_off, g_val, errs_g)

    # 5e: Large-ring interior-k precision audit (ms=65, 129: B=0 valid vs B=+-2^23 refused)
    b_lr = float(2**23)
    s_lr = float(2.0**-35)
    for ms_lr in (65, 129):
        for t_mode in ("direction", "conformational"):
            for sign_lr in (-1.0, 1.0):
                for b_off, expect_err in ((0.0, False), (sign_lr * b_lr, True)):
                    r_lr = np.ones((1, ms_lr + 1, 2, 2), dtype=np.float64)
                    if t_mode == "direction":
                        r_lr.fill(0.0)
                        r_lr[:, :, 0, 0] = 1.0
                        r_lr[:, :, 1, 1] = 1.0
                    l_lr = np.zeros_like(r_lr)
                    if t_mode == "conformational":
                        l_lr[0, 57, 1, :] = -b_off
                    else:
                        l_lr[0, 57, 0, 1] = b_off
                        l_lr[0, 57, 1, 0] = -b_off
                    w_lr = np.zeros_like(r_lr)
                    w_lr[0, 57, 1] = (b_off, sign_lr * s_lr)
                    sw_lr = SwitchRingSpec.create(
                        n_shafts=1, max_ring_sites=ms_lr, refresh_streams_per_shaft=2,
                        refresh_rates_s=[4.0], ring_weight_table=w_lr,
                        switch_rate_table=r_lr, switch_log_table=l_lr,
                        entry_bound_rate_s=8.0, exit_bound_rate_s=8.0,
                        refresh_transition_mode="boltzmann_ring_flip",
                        ring_occupancy_mode="complement_empty",
                        refresh_couple_direction_log=True,
                        switch_table_mode=t_mode,
                        allow_zero_ring_species=True,
                    )
                    errs_lr = sw_lr.verify(1)
                    assert bool(errs_lr) is expect_err, (ms_lr, t_mode, b_off, errs_lr)

    # 5f: Frozen-site increment check survives stock-level float64 rounding (2^46 uM & 1e12 vol)
    for scale_v, lvl_uM in ((1.0, float(2**46)), (1.0e12, 32.0), (1.0e12, 100.0)):
        cap_s = replace(
            base_c.capacitor,
            ions=scale_v * base_c.capacitor.ions,
            volume=scale_v * base_c.capacitor.volume,
            gibbs_scale=scale_v * base_c.capacitor.gibbs_scale,
            capacitance=scale_v * base_c.capacitor.capacitance,
        )
        dj_s = replace(
            dj0,
            molecule_quantum_uM=dj0.molecule_quantum_uM / scale_v,
            rate_const=dj0.rate_const * scale_v,
        )
        x_s = base_c.signal0.copy()
        sp_s = list(base_c.species)
        for sp_i in dj_s.species_indices[:2]:
            x_s[int(sp_i)] = lvl_uM
            sp_s[int(sp_i)] = replace(sp_s[int(sp_i)], initial=lvl_uM)
        ir_s = replace(
            base_c, capacitor=cap_s, discrete_jumps=dj_s, signal0=x_s, species=tuple(sp_s),
        )._rehash()
        fv_s = fv_frz.copy()
        fv_s[0, VIEW_ROW["minimum_biochemical_uM"]] = float(np.min(x_s))
        for mv_cp, exp_ok in ((0, True), (1, False)):
            cp_s = dj_s.initial_copies.copy()
            cp_s[0] -= mv_cp
            cp_s[1] += mv_cp
            a_s = ir_s.audit_batch(
                x_s, ir_s.start_delta, fv_s, ir_s.start_delta[None, :],
                x_s[None, :], zero_rxns, final_cycles=zero_cycs,
                mode="study", view_row=VIEW_ROW, final_jump_copies=cp_s[None, :],
            )
            assert a_s.passed is exp_ok and a_s.max_jump_copy_err == 0, (
                scale_v, lvl_uM, mv_cp, a_s,
            )

    # 6. D576 Branch C (#4b(i)): DiscreteJumpSpec strict int/bool/range validation
    dj_dict_ok = dj0.to_dict()
    dj_rt = DiscreteJumpSpec.from_dict(dj_dict_ok)
    assert np.array_equal(dj_rt.initial_copies, dj0.initial_copies)
    assert np.array_equal(dj_rt.is_reverse, dj0.is_reverse)

    bad_jump_overrides: tuple[tuple[str, object], ...] = (
        ("initial_copies", [300.75] + [int(v) for v in dj0.initial_copies[1:]]),
        ("initial_copies", np.array([300.75] + [float(v) for v in dj0.initial_copies[1:]])),
        ("initial_copies", [True] + [int(v) for v in dj0.initial_copies[1:]]),
        ("initial_copies", np.ones(dj0.n_jump_species, dtype=np.bool_)),
        ("initial_copies", np.array([True] + [1] * (dj0.n_jump_species - 1), dtype=object)),
        (
            "initial_copies",
            np.array([(1 << 32) + 300] + [1] * (dj0.n_jump_species - 1), dtype=np.int64),
        ),
        ("initial_copies", [(1 << 32) + 300] + [1] * (dj0.n_jump_species - 1)),
        ("is_reverse", np.array([256] + [int(v) for v in dj0.is_reverse[1:]], dtype=np.int32)),
        ("parent_rxn_sign", [256] + [int(v) for v in dj0.parent_rxn_sign[1:]]),
        ("n_activity_groups", 2.9),
        ("n_activity_groups", True),
        ("replaces_continuous_site_pairs", 1),
        ("replaces_continuous_site_pairs", "yes"),
    )
    for bad_field, bad_val in bad_jump_overrides:
        with pytest.raises(ValueError):
            replace(dj0, **{bad_field: bad_val})
        kw_create = dict(dj_dict_ok)
        kw_create[bad_field] = bad_val
        with pytest.raises(ValueError):
            DiscreteJumpSpec.create(**kw_create)
        with pytest.raises(ValueError):
            DiscreteJumpSpec.from_dict(kw_create)

    # 7. Stage 5 Wave 3 (2B.5): CooperativeRingJumpSpec validation, thermodynamics,
    #    zero_cw_empty_lock, CPU reference, study-mode audit + 5 planted faults, & codegen
    ir_rbj = _make_coop_ring_jump_ir(base_c, ring_weight_offset=1.0e6)
    assert ir_rbj.verify().ok, ir_rbj.verify().errors
    assert ir_rbj.discrete_jumps is not None and ir_rbj.switch_rings is not None
    dj_rbj = ir_rbj.discrete_jumps
    rbj0 = dj_rbj.ring_binding_jumps
    sw_rbj = ir_rbj.switch_rings
    assert rbj0 is not None and rbj0.n_shafts == 5 and rbj0.n_channels == 40
    assert dj_rbj.n_ring_jump_channels == 40
    assert dj_rbj.total_jump_channels == dj_rbj.n_jump_channels + 40
    assert rbj0.rodata_bytes() == 74 * 5

    # 7a. Strict Branch-C validation on CooperativeRingJumpSpec (__post_init__, create, from_dict)
    rbj_dict = rbj0.to_dict()
    rbj_rt = CooperativeRingJumpSpec.from_dict(rbj_dict)
    assert np.array_equal(rbj_rt.local_ligand_indices, rbj0.local_ligand_indices)
    assert rbj_rt.proton_port_idx == rbj0.proton_port_idx
    dj_rbj_rt = DiscreteJumpSpec.from_dict(dj_rbj.to_dict())
    assert dj_rbj_rt.ring_binding_jumps is not None
    assert "ring_binding_jumps" not in dj0.to_dict()

    bad_rbj_overrides: tuple[tuple[str, object], ...] = (
        ("local_ligand_indices", [True, 32, 33, 34, 35]),
        ("local_ligand_indices", np.ones(5, dtype=np.bool_)),
        ("local_ligand_indices", [31.5, 32.0, 33.0, 34.0, 35.0]),
        ("local_ligand_indices", []),
        ("local_ligand_indices", [[31, 32]]),
        ("local_ligand_indices", [-1, 32, 33, 34, 35]),
        ("free_subunit_idx", True),
        ("free_subunit_idx", 1.5),
        ("free_ligand_idx", -1),
        ("water_port_idx", (1 << 31)),
        ("pi_port_idx", False),
        ("proton_port_idx", "36"),
        ("prng_channel_offset", True),
        ("prng_channel_offset", -1),
        ("prng_channel_offset", 1 << 32),
    )
    for bad_f, bad_v in bad_rbj_overrides:
        with pytest.raises(ValueError):
            replace(rbj0, **{bad_f: bad_v})
        kw_r = dict(rbj_dict)
        kw_r[bad_f] = bad_v
        with pytest.raises(ValueError):
            CooperativeRingJumpSpec.create(**kw_r)
        with pytest.raises(ValueError):
            CooperativeRingJumpSpec.from_dict(kw_r)

    # 7b. FusedGraphIR.sha256 invariance when ring_binding_jumps=None & verify() refusals
    ir_no_rbj = replace(
        ir_rbj, discrete_jumps=replace(dj_rbj, ring_binding_jumps=None)
    )._rehash()
    assert ir_no_rbj.verify().ok, ir_no_rbj.verify().errors
    assert ir_no_rbj.sha256 != ir_rbj.sha256
    # Missing Hook D
    assert not replace(ir_rbj, switch_rings=None).verify().ok
    # direction mode with refresh_couple_direction_log=True refused
    assert not replace(
        ir_rbj, switch_rings=replace(sw_rbj, switch_table_mode=SwitchTableMode.DIRECTION)
    ).verify().ok
    # allow_zero_ring_species=False or continuous_ring_exchange_disabled=False refused
    assert not replace(
        ir_rbj, switch_rings=replace(sw_rbj, allow_zero_ring_species=False)
    ).verify().ok
    assert not replace(
        ir_rbj, switch_rings=replace(sw_rbj, continuous_ring_exchange_disabled=False)
    ).verify().ok
    # unit_to_uM != molecule_quantum_uM refused
    assert not replace(
        ir_rbj, motor=replace(ir_rbj.motor, unit_to_uM=2.0 * dj_rbj.molecule_quantum_uM)
    ).verify().ok
    # PRNG collision with Hook D refresh streams refused
    assert not replace(
        ir_rbj, switch_rings=replace(sw_rbj, refresh_prng_channel_base=dj_rbj.n_jump_channels)
    ).verify().ok
    # Bad thinned_channel_mask refused
    assert not replace(
        ir_rbj, switch_rings=replace(sw_rbj, thinned_channel_mask=np.ones(40, dtype=np.uint8))
    ).verify().ok
    # Non-quantized ring signal0 refused
    sig_bad_q = ir_rbj.signal0.copy()
    sig_bad_q[ir_rbj.signal_roles.ring_first] += 0.25 * dj_rbj.molecule_quantum_uM
    sp_bad_q = list(ir_rbj.species)
    rf_bad_q = ir_rbj.signal_roles.ring_first
    sp_bad_q[rf_bad_q] = replace(sp_bad_q[rf_bad_q], initial=float(sig_bad_q[rf_bad_q]))
    assert not replace(ir_rbj, signal0=sig_bad_q, species=tuple(sp_bad_q)).verify().ok
    # Detailed-balance mismatch on parent ring reaction refused
    rx_bad_db = list(ir_rbj.reactions)
    ex0_r = ir_rbj.signal_roles.exchange_first
    rx_bad_db[ex0_r] = replace(rx_bad_db[ex0_r], k_rev=rx_bad_db[ex0_r].k_rev * 1.5)
    assert not replace(ir_rbj, reactions=tuple(rx_bad_db)).verify().ok

    # 7c. Exact 4-state (n, k, s, d) cycle closure & +1e6 offset cancellation
    for sh_c in range(5):
        for s_c in (0, 1):
            for d_c in (0, 1):
                # Closed 4-step cycle: (n,k) -> (n+1,k) -> (n+1,k+1) -> (n,k+1) -> (n,k)
                n0_c, k0_c = 12, 5
                cyc_sum = (
                    ring_delta_ell_cpu(sw_rbj, sh_c, n0_c, k0_c, n0_c + 1, k0_c, s_c, d_c)
                    + ring_delta_ell_cpu(sw_rbj, sh_c, n0_c + 1, k0_c, n0_c + 1, k0_c + 1, s_c, d_c)
                    + ring_delta_ell_cpu(sw_rbj, sh_c, n0_c + 1, k0_c + 1, n0_c, k0_c + 1, s_c, d_c)
                    + ring_delta_ell_cpu(sw_rbj, sh_c, n0_c, k0_c + 1, n0_c, k0_c, s_c, d_c)
                )
                assert abs(cyc_sum) < 1.0e-12, (sh_c, s_c, d_c, cyc_sum)
                # Direct (n,k) -> (n+1,k+1) equals sum of legs to < 1e-12 even with +1e6 offset!
                diag_d = ring_delta_ell_cpu(
                    sw_rbj, sh_c, n0_c, k0_c, n0_c + 1, k0_c + 1, s_c, d_c
                )
                legs_d = (
                    ring_delta_ell_cpu(sw_rbj, sh_c, n0_c, k0_c, n0_c + 1, k0_c, s_c, d_c)
                    + ring_delta_ell_cpu(sw_rbj, sh_c, n0_c + 1, k0_c, n0_c + 1, k0_c + 1, s_c, d_c)
                )
                assert abs(diag_d - legs_d) < 1.0e-12

    # 7d. Exact detailed balance ln(r_true_fwd / r_true_rev) == -(dG_stoich + dG_coop)/kT
    #     across all 4 pairs + zero_cw_empty_lock on all 8 channels + n > 1 guards on m=1,6
    rf_r = ir_rbj.signal_roles.ring_first
    q_r = dj_rbj.molecule_quantum_uM
    p_r = np.array(
        [
            18.5
            if (
                int(ir_rbj.port_external[i]) != 0
                and int(ir_rbj.port_map[i]) == ir_rbj.pool_roles.field_pool
            )
            else float(
                (
                    ir_rbj.outside[int(ir_rbj.port_map[i])]
                    if int(ir_rbj.port_external[i]) != 0
                    else ir_rbj.free_kinetic0[int(ir_rbj.port_map[i])]
                )
                * 1000.0
            )
            for i in range(ir_rbj.n_ports)
        ],
        dtype=np.float64,
    )
    kf_r = np.array(
        [ir_rbj.reactions[ex0_r + 4 * j + p].k_fwd for j in range(5) for p in range(4)],
        dtype=np.float64,
    ).reshape(5, 4)
    kr_r = np.array(
        [ir_rbj.reactions[ex0_r + 4 * j + p].k_rev for j in range(5) for p in range(4)],
        dtype=np.float64,
    ).reshape(5, 4)
    rid_r = np.array(
        [ex0_r + 4 * j + p for j in range(5) for p in range(4)],
        dtype=np.int32,
    ).reshape(5, 4)
    ctx_db = CooperativeRingJumpCpuContext(
        switch_rings=sw_rbj,
        ring_states=np.array([1, 0, 1, 0, 1], dtype=np.int32),
        cw=np.array([1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float64),
        policy=int(PolicyMode.REVERSIBLE_MARK_SWITCH),
        ring_first=rf_r,
        ring_kfwd=kf_r,
        ring_krev=kr_r,
        ring_rxn_id=rid_r,
        cw_exchange_gate_enabled=ir_rbj.motor.cw_exchange_gate_enabled,
        cw_access=ir_rbj.motor.cw_access,
        release_fraction=ir_rbj.motor.release_fraction,
        kb_t_pJ=ir_rbj.capacitor.kb_pJ,
        thinning_tracker=ThinningTrackerCpu(),
    )
    x_db = ir_rbj.signal0.copy()
    # Check detailed balance for shaft 0 on all 4 pairs (a=10, b=14, k=10 -> n=24)
    pair_specs_db = (
        (0, 1, 24, 10, 25, 10, (rf_r + 0, rbj0.free_subunit_idx), (rf_r + 1,), 1.0, 1.0),
        (
            2,
            3,
            24,
            10,
            24,
            11,
            (rf_r + 1, int(rbj0.local_ligand_indices[0])),
            (rf_r + 2,),
            float(x_db[int(rbj0.local_ligand_indices[0])]) / sw_rbj.local_support_limit,
            1.0,
        ),
        (
            4,
            5,
            24,
            10,
            24,
            9,
            (rf_r + 2, rbj0.water_port_idx),
            (rf_r + 1, rbj0.free_ligand_idx, rbj0.pi_port_idx, rbj0.proton_port_idx),
            1.0,
            (
                float(x_db[rbj0.free_ligand_idx])
                * float(p_r[rbj0.pi_port_idx - ir_rbj.n_internal])
                * float(p_r[rbj0.proton_port_idx - ir_rbj.n_internal])
            )
            / sw_rbj.reverse_support_limit,
        ),
        (
            6,
            7,
            24,
            10,
            23,
            9,
            (rf_r + 2, rbj0.water_port_idx),
            (
                rf_r + 0,
                rbj0.free_subunit_idx,
                rbj0.free_ligand_idx,
                rbj0.pi_port_idx,
                rbj0.proton_port_idx,
            ),
            1.0,
            (
                float(x_db[rbj0.free_ligand_idx])
                * float(p_r[rbj0.pi_port_idx - ir_rbj.n_internal])
                * float(p_r[rbj0.proton_port_idx - ir_rbj.n_internal])
            )
            / sw_rbj.reverse_support_limit,
        ),
    )
    ring_set_db = set(range(rf_r, rf_r + 15))

    def _secant_ml_db(c0: float, dc: float) -> float:
        c1 = c0 + dc
        return ((c1 * math.log(c1) - c0 * math.log(c0)) - dc) / dc

    for mf, mr, nb, kb, na, ka, lhs_sp, rhs_sp, _acc_f, _acc_r in pair_specs_db:
        # Evaluate forward propensity at before-state and reverse propensity at exact after-state!
        eff_acc_f = (
            math.exp(_secant_ml_db(float(x_db[int(rbj0.local_ligand_indices[0])]), -q_r))
            / sw_rbj.local_support_limit
            if mf == 2
            else 1.0
        )
        r_fwd = eval_ring_jump_propensity_cpu(dj_rbj, mf, x_db, p_r, ctx_db) * eff_acc_f
        x_aft = x_db.copy()
        x_aft[rf_r + 0] = float(sw_rbj.max_ring_sites - na) * q_r
        x_aft[rf_r + 1] = float(na - ka) * q_r
        x_aft[rf_r + 2] = float(ka) * q_r
        for s_l in lhs_sp:
            if s_l < ir_rbj.n_internal and s_l not in ring_set_db:
                x_aft[s_l] -= q_r
        for s_r in rhs_sp:
            if s_r < ir_rbj.n_internal and s_r not in ring_set_db:
                x_aft[s_r] += q_r
        eff_acc_r = (
            (
                math.exp(_secant_ml_db(float(x_aft[rbj0.free_ligand_idx]), -q_r))
                * float(p_r[rbj0.pi_port_idx - ir_rbj.n_internal])
                * float(p_r[rbj0.proton_port_idx - ir_rbj.n_internal])
            )
            / sw_rbj.reverse_support_limit
            if mr in (5, 7)
            else 1.0
        )
        r_rev = eval_ring_jump_propensity_cpu(dj_rbj, mr, x_aft, p_r, ctx_db) * eff_acc_r
        assert r_fwd > 0.0 and r_rev > 0.0
        mu_lhs = 0.0
        for sp_i in lhs_sp:
            if sp_i in ring_set_db:
                mu_lhs += float(ir_rbj.signal_mu[sp_i]) + math.log(float(x_db[sp_i]))
            elif sp_i < ir_rbj.n_internal:
                mu_lhs += float(ir_rbj.signal_mu[sp_i]) + _secant_ml_db(float(x_db[sp_i]), -q_r)
            else:
                mu_lhs += float(ir_rbj.signal_mu[sp_i]) + math.log(
                    float(p_r[sp_i - ir_rbj.n_internal])
                )
        mu_rhs = 0.0
        for sp_i in rhs_sp:
            if sp_i in ring_set_db:
                mu_rhs += float(ir_rbj.signal_mu[sp_i]) + math.log(float(x_aft[sp_i]))
            elif sp_i < ir_rbj.n_internal:
                mu_rhs += float(ir_rbj.signal_mu[sp_i]) + _secant_ml_db(float(x_db[sp_i]), q_r)
            else:
                mu_rhs += float(ir_rbj.signal_mu[sp_i]) + math.log(
                    float(p_r[sp_i - ir_rbj.n_internal])
                )
        d_ell_db = ring_delta_ell_cpu(sw_rbj, 0, nb, kb, na, ka, 1, 1)
        assert abs(math.log(r_fwd / r_rev) - ((mu_lhs - mu_rhs) + d_ell_db)) < 1.0e-11

    # zero_cw_empty_lock at n=0 && CW (all 8 ring channels == 0 + refresh flip == 0)
    x_empty = x_db.copy()
    x_empty[rf_r + 0] = float(sw_rbj.max_ring_sites) * q_r
    x_empty[rf_r + 1] = 0.0
    x_empty[rf_r + 2] = 0.0
    for m_ch in range(8):
        assert eval_ring_jump_propensity_cpu(dj_rbj, m_ch, x_empty, p_r, ctx_db) == 0.0
    trk_lk = ThinningTrackerCpu()
    ref_lk = apply_refresh_transition_cpu(
        sw_rbj, trk_lk, 0.001, 0, 0.0, x_empty, 1,
        ring_first=rf_r, unit_to_uM=q_r, native_dir_bit=1, zero_cw_empty_lock=True,
    )
    assert (
        ref_lk.ok
        and not ref_lk.accepted
        and not ref_lk.did_transition
        and ref_lk.new_ring_state == 1
        and ref_lk.transition_heat_pJ == 0.0
    )
    # Symmetric n > 1 guards on m=1 and m=6 at n=1 && CW
    x_n1 = x_db.copy()
    x_n1[rf_r + 0] = float(sw_rbj.max_ring_sites - 1) * q_r
    x_n1[rf_r + 1] = q_r
    x_n1[rf_r + 2] = 0.0
    assert eval_ring_jump_propensity_cpu(dj_rbj, 1, x_n1, p_r, ctx_db) == 0.0
    x_n1b = x_db.copy()
    x_n1b[rf_r + 0] = float(sw_rbj.max_ring_sites - 1) * q_r
    x_n1b[rf_r + 1] = 0.0
    x_n1b[rf_r + 2] = q_r
    assert eval_ring_jump_propensity_cpu(dj_rbj, 6, x_n1b, p_r, ctx_db) == 0.0

    # 7e. CPU hybrid step (midpoint + RK3), fail-closed ERR 27 & 28, study audit, & 5 faults
    rem_c = np.full(dj_rbj.total_jump_channels, 1.0e9, dtype=np.float64)
    fir_c = np.zeros(dj_rbj.total_jump_channels, dtype=np.uint32)
    rr_c, fr_c = init_ring_jump_hazards_cpu(
        dj_rbj, ir_rbj.signal0, 777, ring_first=rf_r, max_ring_sites=sw_rbj.max_ring_sites
    )
    rem_c[dj_rbj.n_jump_channels :] = rr_c
    fir_c[dj_rbj.n_jump_channels :] = fr_c
    for step_fn_w3 in (step_hybrid_discrete_jump_cpu, step_hybrid_discrete_jump_rk3_cpu):
        ctx_run = CooperativeRingJumpCpuContext(
            switch_rings=sw_rbj, ring_states=np.zeros(5, dtype=np.int32),
            cw=np.zeros(5, dtype=np.float64), policy=int(PolicyMode.REVERSIBLE_MARK_SWITCH),
            ring_first=rf_r, ring_kfwd=kf_r, ring_krev=kr_r, ring_rxn_id=rid_r,
            cw_exchange_gate_enabled=ir_rbj.motor.cw_exchange_gate_enabled,
            cw_access=ir_rbj.motor.cw_access, release_fraction=ir_rbj.motor.release_fraction,
            kb_t_pJ=ir_rbj.capacitor.kb_pJ, thinning_tracker=ThinningTrackerCpu(),
        )
        res_w3 = step_fn_w3(
            dj_rbj, h_chem=0.002, t_start=0.0, x=ir_rbj.signal0.copy(), p_mid=p_r,
            copies=dj_rbj.initial_copies.copy(),
            rem_conc=ir_rbj.signal0[dj_rbj.species_indices] - dj_rbj.initial_copies * q_r,
            remaining=rem_c.copy(), fired=fir_c.copy(), prng_key=777,
            signal_mu=ir_rbj.signal_mu, port_external=ir_rbj.port_external,
            gibbs_scale=ir_rbj.capacitor.gibbs_scale,
            eval_cont_rhs=lambda _x, _p: np.zeros(ir_rbj.n_species_total, dtype=np.float64),
            eval_group_modifiers=lambda _x, _p: (np.zeros(dj_rbj.n_activity_groups), None, 1.0),
            extents=np.zeros(ir_rbj.n_reactions, dtype=np.float64),
            eval_cont_extents=lambda _x, _p: np.zeros(ir_rbj.n_reactions, dtype=np.float64),
            ring_ctx=ctx_run, t_sub_end=0.002,
        )
        assert res_w3.total_jumps > 0
        assert ctx_run.thinning_tracker.thinned_count > 0
        assert ctx_run.thinning_tracker.max_local_ratio > 0.0
        assert ctx_run.thinning_tracker.max_reverse_ratio > 0.0
        assert abs(res_w3.switch_heat_pJ + res_w3.switch_dG_pJ) < 1.0e-18

    # Fail-closed ERR_SUPPORT_BOUND_VIOLATION (28) on undersized local & reverse limits
    for ch_off_b, loc_b, rev_b in ((2, 0.01, 1.0e4), (5, 4.0, 100.0)):
        sw_bad_lim = replace(sw_rbj, local_support_limit=loc_b, reverse_support_limit=rev_b)
        ctx_lim = CooperativeRingJumpCpuContext(
            switch_rings=sw_bad_lim, ring_states=np.zeros(5, dtype=np.int32),
            cw=np.zeros(5, dtype=np.float64), policy=int(PolicyMode.REVERSIBLE_MARK_SWITCH),
            ring_first=rf_r, ring_kfwd=kf_r, ring_krev=kr_r, ring_rxn_id=rid_r,
            cw_exchange_gate_enabled=ir_rbj.motor.cw_exchange_gate_enabled,
            cw_access=ir_rbj.motor.cw_access, release_fraction=ir_rbj.motor.release_fraction,
            kb_t_pJ=ir_rbj.capacitor.kb_pJ, thinning_tracker=ThinningTrackerCpu(),
        )
        with pytest.raises(ValueError, match=str(ERR_SUPPORT_BOUND_VIOLATION)):
            fire_ring_jump_cpu(
                dj_rbj, dj_rbj.n_jump_channels + ch_off_b, 0.001, ir_rbj.signal0.copy(), p_r,
                rem_c.copy(), fir_c.copy(), np.zeros(ir_rbj.n_ports), ir_rbj.signal_mu,
                ir_rbj.port_external, 0.001 * ir_rbj.capacitor.gibbs_scale, 777, ctx_lim, None,
            )

    # Fail-closed ERR_THINNED_TIME_NONMONOTONIC (27) when t_prop < last_thinned_time
    trk_nm = ThinningTrackerCpu(last_thinned_time=0.05)
    ctx_nm = CooperativeRingJumpCpuContext(
        switch_rings=sw_rbj, ring_states=np.zeros(5, dtype=np.int32),
        cw=np.zeros(5, dtype=np.float64), policy=int(PolicyMode.REVERSIBLE_MARK_SWITCH),
        ring_first=rf_r, ring_kfwd=kf_r, ring_krev=kr_r, ring_rxn_id=rid_r,
        cw_exchange_gate_enabled=ir_rbj.motor.cw_exchange_gate_enabled,
        cw_access=ir_rbj.motor.cw_access, release_fraction=ir_rbj.motor.release_fraction,
        kb_t_pJ=ir_rbj.capacitor.kb_pJ, thinning_tracker=trk_nm,
    )
    with pytest.raises(ValueError, match=str(ERR_THINNED_TIME_NONMONOTONIC)):
        fire_ring_jump_cpu(
            dj_rbj, dj_rbj.n_jump_channels + 2, 0.001, ir_rbj.signal0.copy(), p_r,
            rem_c.copy(), fir_c.copy(), np.zeros(ir_rbj.n_ports), ir_rbj.signal_mu,
            ir_rbj.port_external, 0.001 * ir_rbj.capacitor.gibbs_scale, 777, ctx_nm, None,
        )

    # Study-mode audit on a 1-jump exact synthetic state + all 5 planted faults
    x_1j = ir_rbj.signal0.copy()
    pcorr_1j = np.zeros(ir_rbj.n_ports, dtype=np.float64)
    ext_1j = np.zeros(ir_rbj.n_reactions, dtype=np.float64)
    ctx_1j = CooperativeRingJumpCpuContext(
        switch_rings=sw_rbj, ring_states=np.zeros(5, dtype=np.int32),
        cw=np.zeros(5, dtype=np.float64), policy=int(PolicyMode.REVERSIBLE_MARK_SWITCH),
        ring_first=rf_r, ring_kfwd=kf_r, ring_krev=kr_r, ring_rxn_id=rid_r,
        cw_exchange_gate_enabled=ir_rbj.motor.cw_exchange_gate_enabled,
        cw_access=ir_rbj.motor.cw_access, release_fraction=ir_rbj.motor.release_fraction,
        kb_t_pJ=ir_rbj.capacitor.kb_pJ, thinning_tracker=ThinningTrackerCpu(),
    )
    acc_1j, j_int_1j, _, j_exc_1j, q_coop_1j, dG_coop_1j, _ = fire_ring_jump_cpu(
        dj_rbj, dj_rbj.n_jump_channels + 0, 0.001, x_1j, p_r,
        rem_c.copy(), fir_c.copy(), pcorr_1j, ir_rbj.signal_mu, ir_rbj.port_external,
        0.001 * ir_rbj.capacitor.gibbs_scale, 777, ctx_1j, ext_1j,
    )
    assert acc_1j
    fv_1j = np.zeros((1, len(VIEW_ROW)), dtype=np.float64)
    fv_1j[0, VIEW_ROW["voltage_mV"]] = 1000.0 * ir_rbj.capacitor.v0
    fv_1j[0, VIEW_ROW["minimum_energy_ratio"]] = 5.0
    fv_1j[0, VIEW_ROW["minimum_biochemical_uM"]] = float(np.min(x_1j))
    fv_1j[0, VIEW_ROW["reaction_heat_pJ"]] = j_int_1j + j_exc_1j
    fv_1j[0, VIEW_ROW["additional_bath_pJ"]] = j_exc_1j
    z_cycs_r = np.zeros((1, ir_rbj.n_cycles), dtype=np.float64)
    aud_1j = ir_rbj.audit_batch(
        ir_rbj.signal0, ir_rbj.start_delta, fv_1j, ir_rbj.start_delta[None, :],
        x_1j[None, :], ext_1j[None, :], final_cycles=z_cycs_r, mode="study", view_row=VIEW_ROW,
        hinge_heat_pJ=np.zeros(1), elastic_storage_pJ=np.zeros(1),
        switch_heat_pJ=np.array([q_coop_1j]), switch_dG_pJ=np.array([dG_coop_1j]),
        final_jump_copies=dj_rbj.initial_copies[None, :],
        final_ring_states=np.zeros((1, 5), dtype=np.int32),
    )
    assert aud_1j.passed and aud_1j.max_world_pJ < 1.0e-15
    assert aud_1j.max_switch_work_pJ is not None and aud_1j.max_switch_work_pJ < 1.0e-15
    assert aud_1j.max_jump_copy_err == 0
    # Planted faults 1..5: +1 copy, +0.25*q rem, cancelling +eps/-eps, flipped sign, omitted rings
    x_p1 = x_1j.copy()
    x_p1[rf_r] += q_r
    assert not ir_rbj.audit_batch(
        ir_rbj.signal0, ir_rbj.start_delta, fv_1j, ir_rbj.start_delta[None, :],
        x_p1[None, :], ext_1j[None, :], final_cycles=z_cycs_r, mode="study", view_row=VIEW_ROW,
        hinge_heat_pJ=np.zeros(1), elastic_storage_pJ=np.zeros(1),
        switch_heat_pJ=np.array([q_coop_1j]), switch_dG_pJ=np.array([dG_coop_1j]),
        final_jump_copies=dj_rbj.initial_copies[None, :],
        final_ring_states=np.zeros((1, 5), dtype=np.int32),
    ).passed
    x_p2 = x_1j.copy()
    x_p2[rf_r + 1] += 0.25 * q_r
    assert not ir_rbj.audit_batch(
        ir_rbj.signal0, ir_rbj.start_delta, fv_1j, ir_rbj.start_delta[None, :],
        x_p2[None, :], ext_1j[None, :], final_cycles=z_cycs_r, mode="study", view_row=VIEW_ROW,
        hinge_heat_pJ=np.zeros(1), elastic_storage_pJ=np.zeros(1),
        switch_heat_pJ=np.array([q_coop_1j]), switch_dG_pJ=np.array([dG_coop_1j]),
        final_jump_copies=dj_rbj.initial_copies[None, :],
        final_ring_states=np.zeros((1, 5), dtype=np.int32),
    ).passed
    eps_p = 1.0e-5
    assert not ir_rbj.audit_batch(
        ir_rbj.signal0, ir_rbj.start_delta, fv_1j, ir_rbj.start_delta[None, :],
        x_1j[None, :], ext_1j[None, :], final_cycles=z_cycs_r, mode="study", view_row=VIEW_ROW,
        hinge_heat_pJ=np.zeros(1), elastic_storage_pJ=np.zeros(1),
        switch_heat_pJ=np.array([q_coop_1j - eps_p]), switch_dG_pJ=np.array([dG_coop_1j + eps_p]),
        final_jump_copies=dj_rbj.initial_copies[None, :],
        final_ring_states=np.zeros((1, 5), dtype=np.int32),
    ).passed
    assert not ir_rbj.audit_batch(
        ir_rbj.signal0, ir_rbj.start_delta, fv_1j, ir_rbj.start_delta[None, :],
        x_1j[None, :], ext_1j[None, :], final_cycles=z_cycs_r, mode="study", view_row=VIEW_ROW,
        hinge_heat_pJ=np.zeros(1), elastic_storage_pJ=np.zeros(1),
        switch_heat_pJ=np.array([-q_coop_1j]), switch_dG_pJ=np.array([-dG_coop_1j]),
        final_jump_copies=dj_rbj.initial_copies[None, :],
        final_ring_states=np.zeros((1, 5), dtype=np.int32),
    ).passed
    aud_p5 = ir_rbj.audit_batch(
        ir_rbj.signal0, ir_rbj.start_delta, fv_1j, ir_rbj.start_delta[None, :],
        x_1j[None, :], ext_1j[None, :], final_cycles=z_cycs_r, mode="study", view_row=VIEW_ROW,
        hinge_heat_pJ=np.zeros(1), elastic_storage_pJ=np.zeros(1),
        switch_heat_pJ=np.array([q_coop_1j]), switch_dG_pJ=np.array([dG_coop_1j]),
        final_jump_copies=dj_rbj.initial_copies[None, :],
        final_ring_states=None,
    )
    assert not aud_p5.passed and "cooperative_ring_potential_pJ" in aud_p5.unmeasured_checks

    # 7f. L2 chunk planning accounts for +40 channels & codegen keeps +0 B __constant__
    p_no_r = plan_l2_batch_chunk(
        136, 14, 10, 8, 438, 5, 512, n_jump_channels=768, n_jump_species=80
    )
    p_wi_r = plan_l2_batch_chunk(
        136, 14, 10, 8, 438, 5, 512, n_jump_channels=808, n_jump_species=80
    )
    assert p_wi_r.vram_bytes_per_cell > p_no_r.vram_bytes_per_cell
    hdr_no_r = render_graph_header(ir_no_rbj)
    hdr_wi_r = render_graph_header(ir_rbj)
    m_no_r = re.search(r"total_constant_bytes=(\d+)\s+total_rodata_bytes=(\d+)", hdr_no_r)
    m_wi_r = re.search(r"total_constant_bytes=(\d+)\s+total_rodata_bytes=(\d+)", hdr_wi_r)
    assert m_no_r is not None and m_wi_r is not None
    assert int(m_wi_r.group(1)) == int(m_no_r.group(1))  # +0 B __constant__!
    assert int(m_wi_r.group(2)) > int(m_no_r.group(2))
    assert "constexpr int HAS_COOP_RING_JUMPS = 1;" in hdr_wi_r
    assert "constexpr int N_RING_JUMP_CHANNELS = 40;" in hdr_wi_r
    assert "__device__ const double c_ring_kfwd[20]" in hdr_wi_r
    assert "__device__ const double c_ring_krev[20]" in hdr_wi_r
    assert "__device__ const int16_t c_ring_local_lig_idx[5]" in hdr_wi_r
    assert "__device__ const int16_t c_ring_rxn_id[20]" in hdr_wi_r

    # 7g. D582 Findings 1a & 1b: audit_batch default use_direction_log, constant-dL guard,
    #     direction-mode pure flip, and unified policy-coupled 4-step cooperative ring cycle
    ln2_f = math.log(2.0)
    ms_u = sw_rbj.max_ring_sites
    ns_u = ir_rbj.n_shafts
    # Build conformational uncoupled IR with constant 2:1 rate ratio (+ln2) + (n,s)-gauge offset
    sr_u_c = np.zeros((ns_u, ms_u + 1, 2, 2), dtype=np.float64)
    sl_u_c = np.zeros((ns_u, ms_u + 1, 2, 2), dtype=np.float64)
    for sh_i in range(ns_u):
        for n_i in range(ms_u + 1):
            for s_i in range(2):
                sr_u_c[sh_i, n_i, s_i, 0] = 2.0 + 0.5 * s_i  # 2:1 ratio => dL == +ln(2)
                sr_u_c[sh_i, n_i, s_i, 1] = 1.0 + 0.25 * s_i
                gauge_ns = 0.07 * n_i - 0.13 * s_i + 0.2 * sh_i
                sl_u_c[sh_i, n_i, s_i, 0] = gauge_ns
                sl_u_c[sh_i, n_i, s_i, 1] = gauge_ns + ln2_f
    sw_u_conf = SwitchRingSpec.create(
        n_shafts=ns_u, max_ring_sites=ms_u, refresh_streams_per_shaft=2,
        refresh_rates_s=sw_rbj.refresh_rates_s, ring_weight_table=sw_rbj.ring_weight_table,
        switch_rate_table=sr_u_c, switch_log_table=sl_u_c,
        entry_bound_rate_s=4.0, exit_bound_rate_s=4.0,
        thinned_channel_mask=sw_rbj.thinned_channel_mask,
        local_support_limit=sw_rbj.local_support_limit,
        reverse_support_limit=sw_rbj.reverse_support_limit,
        refresh_prng_channel_base=sw_rbj.refresh_prng_channel_base,
        initial_ring_states=sw_rbj.initial_ring_states,
        ring_occupancy_mode="complement_empty",
        refresh_transition_mode="boltzmann_ring_flip",
        refresh_couple_direction_log=False,
        switch_table_mode=SwitchTableMode.CONFORMATIONAL,
        allow_zero_ring_species=True,
        continuous_ring_exchange_disabled=True,
    )
    ir_u_conf = replace(ir_rbj, switch_rings=sw_u_conf)._rehash()
    assert ir_u_conf.verify().ok, ir_u_conf.verify().errors
    assert "constexpr int REFRESH_COUPLE_DIR_LOG = 0;" in render_graph_header(ir_u_conf)

    # Single shaft-0 direction flip (d: 0->1) with no ring/chemical change => Q = +kBT * ln(2)
    kb_u = float(ir_u_conf.capacitor.kb_pJ)
    fv_u = np.zeros((1, len(VIEW_ROW)), dtype=np.float64)
    fv_u[0, VIEW_ROW["voltage_mV"]] = ir_u_conf.capacitor.v0 * 1000.0
    fv_u[0, VIEW_ROW["minimum_energy_ratio"]] = 5.0
    fv_u[0, VIEW_ROW["minimum_biochemical_uM"]] = float(np.min(ir_u_conf.signal0))
    fv_u[0, VIEW_ROW["motor0"]] = 1.0
    z_ext_u = np.zeros((1, ir_u_conf.n_reactions), dtype=np.float64)
    z_cyc_u = np.zeros((1, ir_u_conf.n_cycles), dtype=np.float64)
    q_ln2 = kb_u * ln2_f
    # Default audit_batch (policies=None, use_direction_log=None) PASSES valid +ln(2) heat
    aud_u_ok = ir_u_conf.audit_batch(
        ir_u_conf.signal0, ir_u_conf.start_delta, fv_u, ir_u_conf.start_delta[None, :],
        ir_u_conf.signal0[None, :], z_ext_u, final_cycles=z_cyc_u, mode="study",
        view_row=VIEW_ROW, hinge_heat_pJ=np.zeros(1), elastic_storage_pJ=np.zeros(1),
        switch_heat_pJ=np.array([q_ln2]), switch_dG_pJ=np.array([-q_ln2]),
        final_jump_copies=dj_rbj.initial_copies[None, :],
        final_ring_states=np.zeros((1, ns_u), dtype=np.int32),
    )
    assert aud_u_ok.passed and aud_u_ok.unmeasured_checks == ()
    assert aud_u_ok.max_switch_work_pJ is not None and aud_u_ok.max_switch_work_pJ < 1.0e-15
    # Default audit_batch FAILS deliberately zeroed 0/0 heat!
    aud_u_zero = ir_u_conf.audit_batch(
        ir_u_conf.signal0, ir_u_conf.start_delta, fv_u, ir_u_conf.start_delta[None, :],
        ir_u_conf.signal0[None, :], z_ext_u, final_cycles=z_cyc_u, mode="study",
        view_row=VIEW_ROW, hinge_heat_pJ=np.zeros(1), elastic_storage_pJ=np.zeros(1),
        switch_heat_pJ=np.zeros(1), switch_dG_pJ=np.zeros(1),
        final_jump_copies=dj_rbj.initial_copies[None, :],
        final_ring_states=np.zeros((1, ns_u), dtype=np.int32),
    )
    assert not aud_u_zero.passed
    assert aud_u_zero.max_switch_work_pJ is not None
    assert abs(aud_u_zero.max_switch_work_pJ - q_ln2) < 1.0e-15
    # Under explicit non-ring policy (CLOSED_LOOP), motor books 0 switch heat => 0/0 PASSES
    aud_u_cl = ir_u_conf.audit_batch(
        ir_u_conf.signal0, ir_u_conf.start_delta, fv_u, ir_u_conf.start_delta[None, :],
        ir_u_conf.signal0[None, :], z_ext_u, final_cycles=z_cyc_u, mode="study",
        view_row=VIEW_ROW, hinge_heat_pJ=np.zeros(1), elastic_storage_pJ=np.zeros(1),
        switch_heat_pJ=np.zeros(1), switch_dG_pJ=np.zeros(1),
        final_jump_copies=dj_rbj.initial_copies[None, :],
        final_ring_states=np.zeros((1, ns_u), dtype=np.int32),
        policies=[PolicyMode.CLOSED_LOOP],
    )
    assert aud_u_cl.passed and aud_u_cl.unmeasured_checks == ()
    ir_u_conf.verify_planted_fault(
        ir_u_conf.signal0, ir_u_conf.start_delta, fv_u, ir_u_conf.start_delta[None, :],
        ir_u_conf.signal0[None, :], z_ext_u, final_cycles=z_cyc_u, view_row=VIEW_ROW,
        switch_heat_pJ=np.array([q_ln2]), switch_dG_pJ=np.array([-q_ln2]),
        final_jump_copies=dj_rbj.initial_copies[None, :],
        final_ring_states=np.zeros((1, ns_u), dtype=np.int32),
        policies=[PolicyMode.REVERSIBLE_MARK_SWITCH],
    )
    # Contradictory use_direction_log vs policies refused
    with pytest.raises(ValueError, match="contradicts"):
        ir_u_conf.audit_batch(
            ir_u_conf.signal0, ir_u_conf.start_delta, fv_u, ir_u_conf.start_delta[None, :],
            ir_u_conf.signal0[None, :], z_ext_u, final_cycles=z_cyc_u, mode="study",
            view_row=VIEW_ROW, hinge_heat_pJ=np.zeros(1), elastic_storage_pJ=np.zeros(1),
            switch_heat_pJ=np.array([q_ln2]), switch_dG_pJ=np.array([-q_ln2]),
            final_jump_copies=dj_rbj.initial_copies[None, :],
            final_ring_states=np.zeros((1, ns_u), dtype=np.int32),
            policies=[PolicyMode.REVERSIBLE_MARK_SWITCH],
            use_direction_log=False,
        )
    with pytest.raises(ValueError, match="contradicts"):
        ir_u_conf.audit_batch(
            ir_u_conf.signal0, ir_u_conf.start_delta, fv_u, ir_u_conf.start_delta[None, :],
            ir_u_conf.signal0[None, :], z_ext_u, final_cycles=z_cyc_u, mode="study",
            view_row=VIEW_ROW, hinge_heat_pJ=np.zeros(1), elastic_storage_pJ=np.zeros(1),
            switch_heat_pJ=np.zeros(1), switch_dG_pJ=np.zeros(1),
            final_jump_copies=dj_rbj.initial_copies[None, :],
            final_ring_states=np.zeros((1, ns_u), dtype=np.int32),
            policies=[PolicyMode.CLOSED_LOOP],
            use_direction_log=True,
        )

    # Direction mode + refresh_couple_direction_log=False: pure conformational flip passes cleanly
    sr_u_d = np.zeros((ns_u, ms_u + 1, 2, 2), dtype=np.float64)
    sl_u_d = np.zeros((ns_u, ms_u + 1, 2, 2), dtype=np.float64)
    sr_u_d[:, :, 0, 0] = 2.0
    sr_u_d[:, :, 1, 1] = 1.0
    sl_u_d[:, :, 0, 0] = -ln2_f
    sl_u_d[:, :, 1, 1] = ln2_f
    sw_u_dir = SwitchRingSpec.create(
        n_shafts=ns_u, max_ring_sites=ms_u, refresh_streams_per_shaft=2,
        refresh_rates_s=sw_rbj.refresh_rates_s, ring_weight_table=sw_rbj.ring_weight_table,
        switch_rate_table=sr_u_d, switch_log_table=sl_u_d,
        entry_bound_rate_s=4.0, exit_bound_rate_s=4.0,
        thinned_channel_mask=sw_rbj.thinned_channel_mask,
        local_support_limit=sw_rbj.local_support_limit,
        reverse_support_limit=sw_rbj.reverse_support_limit,
        refresh_prng_channel_base=sw_rbj.refresh_prng_channel_base,
        initial_ring_states=sw_rbj.initial_ring_states,
        ring_occupancy_mode="complement_empty",
        refresh_transition_mode="boltzmann_ring_flip",
        refresh_couple_direction_log=False,
        switch_table_mode=SwitchTableMode.DIRECTION,
        allow_zero_ring_species=True,
        continuous_ring_exchange_disabled=True,
    )
    ir_u_dir = replace(ir_rbj, switch_rings=sw_u_dir)._rehash()
    assert ir_u_dir.verify().ok, ir_u_dir.verify().errors
    n0_sh0 = ms_u - 10
    k0_sh0 = 10
    rw_ud = sw_u_dir.ring_weight_table
    dw_flip = (rw_ud[0, n0_sh0, 1, 0] - rw_ud[0, n0_sh0, 0, 0]) + (
        rw_ud[0, n0_sh0, 1, 1] - rw_ud[0, n0_sh0, 0, 1]
    ) * float(k0_sh0)
    fv_flip = fv_u.copy()
    fv_flip[0, VIEW_ROW["motor0"]] = 0.0
    aud_dir_flip = ir_u_dir.audit_batch(
        ir_u_dir.signal0, ir_u_dir.start_delta, fv_flip, ir_u_dir.start_delta[None, :],
        ir_u_dir.signal0[None, :], z_ext_u, final_cycles=z_cyc_u, mode="study",
        view_row=VIEW_ROW, hinge_heat_pJ=np.zeros(1), elastic_storage_pJ=np.zeros(1),
        switch_heat_pJ=np.array([kb_u * dw_flip]), switch_dG_pJ=np.array([-kb_u * dw_flip]),
        final_jump_copies=dj_rbj.initial_copies[None, :],
        final_ring_states=np.array([[1, 0, 0, 0, 0]], dtype=np.int32),
    )
    assert aud_dir_flip.passed and aud_dir_flip.unmeasured_checks == ()
    assert aud_dir_flip.max_switch_work_pJ is not None and aud_dir_flip.max_switch_work_pJ < 1.0e-15

    # Non-conservative (n, s)-varying dL with refresh_couple_direction_log=False refused everywhere
    ir_bad_dl = replace(ir_rbj, switch_rings=replace(sw_rbj, refresh_couple_direction_log=False))
    rep_bad_dl = ir_bad_dl.verify()
    assert not rep_bad_dl.ok and any("constant per-shaft" in e for e in rep_bad_dl.errors)
    with pytest.raises(ValueError, match="constant per-shaft"):
        render_graph_header(ir_bad_dl)
    with pytest.raises(ValueError, match="non-conservative uncoupled"):
        ir_bad_dl.audit_batch(
            ir_bad_dl.signal0, ir_bad_dl.start_delta, fv_u, ir_bad_dl.start_delta[None, :],
            ir_bad_dl.signal0[None, :], z_ext_u, final_cycles=z_cyc_u, mode="study",
            view_row=VIEW_ROW, hinge_heat_pJ=np.zeros(1), elastic_storage_pJ=np.zeros(1),
            switch_heat_pJ=np.zeros(1), switch_dG_pJ=np.zeros(1),
            final_jump_copies=dj_rbj.initial_copies[None, :],
            final_ring_states=np.zeros((1, ns_u), dtype=np.int32),
        )
    # direction mode + refresh_couple_direction_log=True refused by audit_batch
    ir_bad_dir_cpl = replace(
        ir_rbj, switch_rings=replace(sw_u_dir, refresh_couple_direction_log=True)
    )
    with pytest.raises(ValueError, match="does not define a state potential"):
        ir_bad_dir_cpl.audit_batch(
            ir_bad_dir_cpl.signal0, ir_bad_dir_cpl.start_delta, fv_u,
            ir_bad_dir_cpl.start_delta[None, :], ir_bad_dir_cpl.signal0[None, :],
            z_ext_u, final_cycles=z_cyc_u, mode="study", view_row=VIEW_ROW,
            hinge_heat_pJ=np.zeros(1), elastic_storage_pJ=np.zeros(1),
            switch_heat_pJ=np.zeros(1), switch_dG_pJ=np.zeros(1),
            final_jump_copies=dj_rbj.initial_copies[None, :],
            final_ring_states=np.zeros((1, ns_u), dtype=np.int32),
            use_direction_log=True,
        )

    # 7h. D595 Finding #1: Decoupled motor audit fail-closed (IMPOSED_DIRECTION_TAPE /
    #     decoupled_native_ring=True never silently falls back to mechanical final_view[:, motor])
    fv_dec_0 = fv_u.copy()
    fv_dec_0[0, VIEW_ROW["motor0"]] = 0.0  # mechanical motor stayed at 0 (imposed all-zero tape)
    d_nat_fin_1 = np.array([[1, 0, 0, 0, 0]], dtype=np.int32)  # native chemical ring flipped 0->1
    z_rings_1 = np.zeros((1, ns_u), dtype=np.int32)
    base_dec_kw = dict(
        seed_x=ir_u_conf.signal0,
        seed_delta=ir_u_conf.start_delta,
        final_view=fv_dec_0,
        final_delta=ir_u_conf.start_delta[None, :],
        final_x=ir_u_conf.signal0[None, :],
        final_extents=z_ext_u,
        final_cycles=z_cyc_u,
        view_row=VIEW_ROW,
        hinge_heat_pJ=np.zeros(1),
        elastic_storage_pJ=np.zeros(1),
        final_jump_copies=dj_rbj.initial_copies[None, :],
        final_ring_states=z_rings_1,
    )
    # Row 1: correct decoupled heat + omitted chemical endpoint -> FAIL (study & quick)
    for m_dec in ("study", "quick"):
        aud_dec_omit_ok = ir_u_conf.audit_batch(
            **base_dec_kw,
            mode=m_dec,
            switch_heat_pJ=np.array([q_ln2]),
            switch_dG_pJ=np.array([-q_ln2]),
            policies=[PolicyMode.IMPOSED_DIRECTION_TAPE],
        )
        assert not aud_dec_omit_ok.passed
        assert "cooperative_ring_potential_pJ" in aud_dec_omit_ok.unmeasured_checks
    # Row 2: erased 0/0 heat + omitted chemical endpoint -> FAIL (study & quick, even if rings=None)
    for m_dec in ("study", "quick"):
        aud_dec_omit_zero = ir_u_conf.audit_batch(
            **base_dec_kw,
            mode=m_dec,
            switch_heat_pJ=np.zeros(1),
            switch_dG_pJ=np.zeros(1),
            policies=[PolicyMode.IMPOSED_DIRECTION_TAPE],
        )
        assert not aud_dec_omit_zero.passed
        assert "cooperative_ring_potential_pJ" in aud_dec_omit_zero.unmeasured_checks
    aud_dec_q_norings = ir_u_conf.audit_batch(
        **{**base_dec_kw, "final_ring_states": None},
        mode="quick",
        switch_heat_pJ=np.zeros(1),
        switch_dG_pJ=np.zeros(1),
        policies=[PolicyMode.IMPOSED_DIRECTION_TAPE],
    )
    assert not aud_dec_q_norings.passed
    assert "cooperative_ring_potential_pJ" in aud_dec_q_norings.unmeasured_checks
    # Row 3: explicit final_native_ring_states or final_motor_states -> correct PASSES, 0/0 FAILS
    for ep_kw in (
        {"final_native_ring_states": d_nat_fin_1, "decoupled_native_ring": True},
        {"final_native_ring_states": d_nat_fin_1},
        {"final_motor_states": d_nat_fin_1, "decoupled_native_ring": True},
        {
            "final_motor_states": d_nat_fin_1,
            "final_native_ring_states": d_nat_fin_1,
            "decoupled_native_ring": True,
        },
    ):
        aud_ep_ok = ir_u_conf.audit_batch(
            **base_dec_kw,
            mode="study",
            switch_heat_pJ=np.array([q_ln2]),
            switch_dG_pJ=np.array([-q_ln2]),
            policies=[PolicyMode.IMPOSED_DIRECTION_TAPE],
            **ep_kw,
        )
        assert aud_ep_ok.passed and aud_ep_ok.unmeasured_checks == ()
        assert aud_ep_ok.max_switch_work_pJ is not None and aud_ep_ok.max_switch_work_pJ < 1.0e-15
        aud_ep_zero = ir_u_conf.audit_batch(
            **base_dec_kw,
            mode="study",
            switch_heat_pJ=np.zeros(1),
            switch_dG_pJ=np.zeros(1),
            policies=[PolicyMode.IMPOSED_DIRECTION_TAPE],
            **ep_kw,
        )
        assert not aud_ep_zero.passed
        assert aud_ep_zero.max_switch_work_pJ is not None
        assert abs(aud_ep_zero.max_switch_work_pJ - q_ln2) < 1.0e-15
    # Row 4: decoupled_native_ring=True with policies=None fails closed when omitted,
    # and passes when final_native_ring_states is provided
    for m_dec in ("study", "quick"):
        for sw_h_v, sw_g_v in ((np.array([q_ln2]), np.array([-q_ln2])), (np.zeros(1), np.zeros(1))):
            aud_pol_none = ir_u_conf.audit_batch(
                **base_dec_kw,
                mode=m_dec,
                switch_heat_pJ=sw_h_v,
                switch_dG_pJ=sw_g_v,
                decoupled_native_ring=True,
            )
            assert not aud_pol_none.passed
            assert "cooperative_ring_potential_pJ" in aud_pol_none.unmeasured_checks
    aud_pol_none_ok = ir_u_conf.audit_batch(
        **base_dec_kw,
        mode="study",
        switch_heat_pJ=np.array([q_ln2]),
        switch_dG_pJ=np.array([-q_ln2]),
        decoupled_native_ring=True,
        final_native_ring_states=d_nat_fin_1,
    )
    assert aud_pol_none_ok.passed and aud_pol_none_ok.unmeasured_checks == ()
    # Explicitly coupled IMPOSED_DIRECTION_TAPE (decoupled_native_ring=False) allows view fallback
    aud_cpl_imp_ok = ir_u_conf.audit_batch(
        **{**base_dec_kw, "final_view": fv_u},
        mode="study",
        switch_heat_pJ=np.array([q_ln2]),
        switch_dG_pJ=np.array([-q_ln2]),
        policies=[PolicyMode.IMPOSED_DIRECTION_TAPE],
        decoupled_native_ring=False,
    )
    assert aud_cpl_imp_ok.passed and aud_cpl_imp_ok.unmeasured_checks == ()
    aud_cpl_imp_zero = ir_u_conf.audit_batch(
        **{**base_dec_kw, "final_view": fv_u},
        mode="study",
        switch_heat_pJ=np.zeros(1),
        switch_dG_pJ=np.zeros(1),
        policies=[PolicyMode.IMPOSED_DIRECTION_TAPE],
        decoupled_native_ring=False,
    )
    assert not aud_cpl_imp_zero.passed
    # Strict consistency & type refusals
    with pytest.raises(ValueError, match="decoupled_native_ring"):
        ir_u_conf.audit_batch(**base_dec_kw, decoupled_native_ring=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="IMPOSED_DIRECTION_TAPE"):
        ir_u_conf.audit_batch(
            **base_dec_kw,
            policies=[PolicyMode.REVERSIBLE_MARK_SWITCH],
            decoupled_native_ring=True,
        )
    with pytest.raises(ValueError, match="use_direction_log=False"):
        ir_u_conf.audit_batch(
            **base_dec_kw,
            use_direction_log=False,
            decoupled_native_ring=True,
        )
    with pytest.raises(ValueError, match="decoupled_native_ring=False"):
        ir_u_conf.audit_batch(
            **base_dec_kw,
            decoupled_native_ring=False,
            final_native_ring_states=d_nat_fin_1,
        )
    with pytest.raises(ValueError, match="disagrees"):
        ir_u_conf.audit_batch(
            **base_dec_kw,
            final_motor_states=z_rings_1,
            final_native_ring_states=d_nat_fin_1,
            decoupled_native_ring=True,
        )
    with pytest.raises(ValueError, match="switch_rings"):
        base.audit_batch(
            base.signal0, base.start_delta, fv_dec_0, base.start_delta[None, :],
            base.signal0[None, :], z_ext_u, final_cycles=z_cyc_u, view_row=VIEW_ROW,
            decoupled_native_ring=True,
        )
    with pytest.raises(ValueError, match="switch_rings"):
        base.audit_batch(
            base.signal0, base.start_delta, fv_dec_0, base.start_delta[None, :],
            base.signal0[None, :], z_ext_u, final_cycles=z_cyc_u, view_row=VIEW_ROW,
            final_native_ring_states=d_nat_fin_1,
        )
    for bad_fnr in (
        np.zeros((1, ns_u), dtype=np.bool_),
        np.zeros((1, ns_u), dtype=np.float64),
        np.full((1, ns_u), 2, dtype=np.int32),
        np.zeros((ns_u,), dtype=np.int32),
    ):
        with pytest.raises(ValueError, match="final_native_ring_states"):
            ir_u_conf.audit_batch(**base_dec_kw, final_native_ring_states=bad_fnr)
    # verify_planted_fault forwards decoupled_native_ring & final_native_ring_states cleanly
    ir_u_conf.verify_planted_fault(
        ir_u_conf.signal0, ir_u_conf.start_delta, fv_dec_0, ir_u_conf.start_delta[None, :],
        ir_u_conf.signal0[None, :], z_ext_u, final_cycles=z_cyc_u, view_row=VIEW_ROW,
        switch_heat_pJ=np.array([q_ln2]), switch_dG_pJ=np.array([-q_ln2]),
        final_jump_copies=dj_rbj.initial_copies[None, :],
        final_ring_states=z_rings_1,
        final_native_ring_states=d_nat_fin_1,
        decoupled_native_ring=True,
        policies=[PolicyMode.IMPOSED_DIRECTION_TAPE],
    )
    # Mixed 2-cell batch in verify_planted_fault + row-1 disagreement refusal
    ir_u_conf.verify_planted_fault(
        ir_u_conf.signal0, ir_u_conf.start_delta, np.vstack([fv_u, fv_dec_0]),
        np.repeat(ir_u_conf.start_delta[None, :], 2, axis=0),
        np.repeat(ir_u_conf.signal0[None, :], 2, axis=0),
        np.repeat(z_ext_u, 2, axis=0),
        final_cycles=np.repeat(z_cyc_u, 2, axis=0),
        view_row=VIEW_ROW,
        switch_heat_pJ=np.array([q_ln2, q_ln2]),
        switch_dG_pJ=np.array([-q_ln2, -q_ln2]),
        final_jump_copies=np.repeat(dj_rbj.initial_copies[None, :], 2, axis=0),
        final_ring_states=np.zeros((2, ns_u), dtype=np.int32),
        final_native_ring_states=np.vstack([d_nat_fin_1, d_nat_fin_1]),
        decoupled_native_ring=True,
        policies=[PolicyMode.REVERSIBLE_MARK_SWITCH, PolicyMode.IMPOSED_DIRECTION_TAPE],
    )
    with pytest.raises(ValueError, match="disagrees"):
        ir_u_conf.verify_planted_fault(
            ir_u_conf.signal0, ir_u_conf.start_delta, np.vstack([fv_u, fv_dec_0]),
            np.repeat(ir_u_conf.start_delta[None, :], 2, axis=0),
            np.repeat(ir_u_conf.signal0[None, :], 2, axis=0),
            np.repeat(z_ext_u, 2, axis=0),
            final_cycles=np.repeat(z_cyc_u, 2, axis=0),
            view_row=VIEW_ROW,
            switch_heat_pJ=np.array([q_ln2, q_ln2]),
            switch_dG_pJ=np.array([-q_ln2, -q_ln2]),
            final_jump_copies=np.repeat(dj_rbj.initial_copies[None, :], 2, axis=0),
            final_ring_states=np.zeros((2, ns_u), dtype=np.int32),
            final_motor_states=np.vstack([d_nat_fin_1, z_rings_1]),
            final_native_ring_states=np.vstack([d_nat_fin_1, d_nat_fin_1]),
            decoupled_native_ring=True,
            policies=[PolicyMode.REVERSIBLE_MARK_SWITCH, PolicyMode.IMPOSED_DIRECTION_TAPE],
        )

    # Finding 1b: 4-step closed cycle (n=4,s=0)->(5,0)->(5,1)->(4,1)->(4,0) gives 0.000000 kBT
    # under BOTH REVERSIBLE_MARK_SWITCH and CLOSED_LOOP on CPU ref!
    for pol_1b in (PolicyMode.REVERSIBLE_MARK_SWITCH, PolicyMode.CLOSED_LOOP):
        x_cyc = ir_rbj.signal0.copy()
        x_cyc[rf_r + 0] = float(ms_u - 4) * q_r
        x_cyc[rf_r + 1] = 4.0 * q_r
        x_cyc[rf_r + 2] = 0.0
        ctx_1b = CooperativeRingJumpCpuContext(
            switch_rings=sw_rbj,
            ring_states=np.zeros(ns_u, dtype=np.int32),
            cw=np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
            policy=int(pol_1b),
            ring_first=rf_r,
            ring_kfwd=kf_r,
            ring_krev=kr_r,
            ring_rxn_id=rid_r,
            cw_exchange_gate_enabled=ir_rbj.motor.cw_exchange_gate_enabled,
            cw_access=ir_rbj.motor.cw_access,
            release_fraction=ir_rbj.motor.release_fraction,
            kb_t_pJ=kb_u,
            thinning_tracker=ThinningTrackerCpu(),
        )
        hz_1b = np.ones(dj_rbj.total_jump_channels, dtype=np.float64)
        or_1b = np.zeros(dj_rbj.total_jump_channels, dtype=np.uint32)
        dp_1b = np.zeros_like(p_r)
        ext_1b = np.zeros(ir_rbj.n_reactions, dtype=np.float64)
        # Step 1: (n=4, s=0) -> (n=5, s=0) via m=0
        ok1, _, _, _, q1, _, _ = fire_ring_jump_cpu(
            dj_rbj, dj_rbj.n_jump_channels + 0, 0.001, x_cyc, p_r, hz_1b, or_1b, dp_1b,
            ir_rbj.signal_mu, ir_rbj.port_external, 0.001 * ir_rbj.capacitor.gibbs_scale, 1,
            ctx_1b, ext_1b,
        )
        assert ok1
        # Step 2: (n=5, s=0) -> (n=5, s=1) via boltzmann_ring_flip
        trk_1b = ThinningTrackerCpu()
        rf1 = apply_refresh_transition_cpu(
            sw_rbj, trk_1b, 0.002, 0, 0.0, x_cyc, 0,
            ring_first=rf_r, unit_to_uM=q_r, native_dir_bit=1, kb_t_pJ=kb_u, policy=int(pol_1b),
        )
        assert rf1.ok and rf1.did_transition and rf1.new_ring_state == 1
        ctx_1b.ring_states[0] = 1
        # Step 3: (n=5, s=1) -> (n=4, s=1) via m=1
        ok3, _, _, _, q3, _, _ = fire_ring_jump_cpu(
            dj_rbj, dj_rbj.n_jump_channels + 1, 0.003, x_cyc, p_r, hz_1b, or_1b, dp_1b,
            ir_rbj.signal_mu, ir_rbj.port_external, 0.001 * ir_rbj.capacitor.gibbs_scale, 1,
            ctx_1b, ext_1b,
        )
        assert ok3
        # Step 4: (n=4, s=1) -> (n=4, s=0) via boltzmann_ring_flip
        rf2 = apply_refresh_transition_cpu(
            sw_rbj, trk_1b, 0.004, 0, 1.0, x_cyc, 1,
            ring_first=rf_r, unit_to_uM=q_r, native_dir_bit=1, kb_t_pJ=kb_u, policy=int(pol_1b),
        )
        assert rf2.ok and rf2.did_transition and rf2.new_ring_state == 0
        cyc_kbt = (q1 + rf1.transition_heat_pJ + q3 + rf2.transition_heat_pJ) / kb_u
        assert abs(cyc_kbt) < 1.0e-12, (pol_1b, cyc_kbt)

    # Non-ring policies refused fail-closed when refresh_couple_direction_log=True on coop/boltzmann
    for non_ring_p in (
        PolicyMode.CLOSED_LOOP,
        PolicyMode.FIXED_BASELINE,
        PolicyMode.IMPOSED_SCHEDULE,
        PolicyMode.CHEBYSHEV_LOOKUP,
    ):
        with pytest.raises(ValueError, match="refresh_couple_direction_log=True"):
            resolve_proposal_bounds(ir_rbj, np.array([int(non_ring_p)], dtype=np.int32))


def test_stage4_track_b_session_host_validation_and_lifecycle() -> None:
    """Verify FusedCudaSession ABI bindings, host pre-launch refusals, and step/finish lifecycle."""
    from cells.execution.cuda_fused import engine as _eng_mod

    base = build_minimal_swimmer_ir(name="s4_b_sess", include_site_classes=True)
    calls: list[tuple[object, ...]] = []
    cur_frame_dev = [0]
    closed_handles: list[int] = []
    next_handle = [0x1234]

    class _SessFn:
        def __init__(self, fn):
            self._fn = fn
            self.argtypes = None
            self.restype = None

        def __call__(self, *args):
            return self._fn(*args)

    def _info(dev, maj, mn, sm, l2, gmem, optin):
        maj._obj.value, mn._obj.value, sm._obj.value = 8, 9, 58
        l2._obj.value, gmem._obj.value, optin._obj.value = 48 * 1024 * 1024, 24 * 1024**3, 101376
        return 0

    def _sess_open(*args):
        B = int(args[1])
        h_pos, h_hdg, h_upt, h_err, h_out = args[-5:]
        if h_pos:
            arr_p = np.ctypeslib.as_array(h_pos, shape=(B, 3))
            arr_p[:] = 0.0
        if h_hdg:
            arr_h = np.ctypeslib.as_array(h_hdg, shape=(B, 3))
            arr_h[:] = [1.0, 0.0, 0.0]
        if h_upt:
            np.ctypeslib.as_array(h_upt, shape=(B,))[:] = 0.0
        np.ctypeslib.as_array(h_err, shape=(B,))[:] = 0
        hid = next_handle[0]
        next_handle[0] += 1
        h_out._obj.value = hid
        cur_frame_dev[0] = 0
        calls.append(("open", B, int(args[3]), hid))
        return 0

    def _sess_step(handle, h_bath, nf, h_pos, h_hdg, h_upt, h_err, out_ms):
        B = 4
        cur_frame_dev[0] += int(nf)
        bath_vals = None
        if h_bath:
            bath_vals = np.ctypeslib.as_array(h_bath, shape=(B,)).copy()
        np.ctypeslib.as_array(h_pos, shape=(B, 3))[:] = float(cur_frame_dev[0])
        np.ctypeslib.as_array(h_hdg, shape=(B, 3))[:] = [0.0, 1.0, 0.0]
        np.ctypeslib.as_array(h_upt, shape=(B,))[:] = 0.25 * float(cur_frame_dev[0])
        np.ctypeslib.as_array(h_err, shape=(B,))[:] = 0
        out_ms._obj.value = 1.25
        calls.append(("step", int(nf), bath_vals))
        return 0

    def _sess_prescribed(handle, h_bf, nf, h_err, out_ms):
        B = 4
        arr = np.ctypeslib.as_array(h_bf, shape=(int(nf), B)).copy()
        cur_frame_dev[0] += int(nf)
        np.ctypeslib.as_array(h_err, shape=(B,))[:] = 0
        out_ms._obj.value = 2.5
        calls.append(("prescribed", int(nf), arr.shape))
        return 0

    def _sess_device(handle, d_bath, nf, d_pos, d_upt, out_ms):
        cur_frame_dev[0] += int(nf)
        out_ms._obj.value = 0.75
        calls.append(("device", int(nf), int(d_bath.value), int(d_pos.value), int(d_upt.value)))
        return 0

    def _sess_finish(handle, *args):
        B = 4
        h_err = args[20]
        h_tim = args[21]
        np.ctypeslib.as_array(h_err, shape=(B,))[:] = 0
        np.ctypeslib.as_array(h_tim, shape=(4,))[:] = [0.5, 0.0, 4.5, 0.3]
        calls.append(("finish", cur_frame_dev[0]))
        return 0

    def _sess_close(handle):
        closed_handles.append(int(handle.value))
        calls.append(("close", int(handle.value)))
        return 0

    class _SessDll:
        def __init__(self):
            self.cells_cf_get_device_count = _SessFn(lambda: 1)
            self.cells_cf_get_warp_smem_bytes = _SessFn(lambda: 1712)
            self.cells_cf_get_warp_occupancy = _SessFn(lambda *a: 8)
            self.cells_cf_get_device_info = _SessFn(_info)
            self.cells_cf_generate_tapes = _SessFn(lambda *a: 0)
            self.cells_cf_upload_readonly_f64 = _SessFn(lambda *a: 0)
            self.cells_cf_free_readonly = _SessFn(lambda *a: 0)
            self.cells_cf_probe_coupled_lut = _SessFn(lambda *a: 0)
            self.cells_cf_probe_stokes_pivot = _SessFn(lambda *a: 0)
            self.cells_cf_probe_refresh_queue = _SessFn(lambda *a: 0)
            self.cells_cf_probe_switch_rings = _SessFn(lambda *a: 0)
            self.cells_cf_eval_rhs_batch = _SessFn(lambda *a: 0)
            self.cells_cf_run_trajectories_batch = _SessFn(lambda *a: 0)
            self.cells_cf_session_open = _SessFn(_sess_open)
            self.cells_cf_session_step = _SessFn(_sess_step)
            self.cells_cf_session_step_prescribed = _SessFn(_sess_prescribed)
            self.cells_cf_session_step_device_ptrs = _SessFn(_sess_device)
            self.cells_cf_session_finish = _SessFn(_sess_finish)
            self.cells_cf_session_close = _SessFn(_sess_close)

    fake_tc = type("_FakeTcS", (), {"arch_profile": arch_profile_for("sm_89")})()
    dll = _SessDll()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            FusedCudaEngine, "_build",
            lambda self: (Path("fake.so"), 0.0, "fake_s4", PtxasDiagnostics("", ())),
        )
        mp.setattr(_eng_mod.ct, "CDLL", lambda path: dll)
        eng = FusedCudaEngine(base, toolchain=fake_tc)

        # Verify all 6 Track B session C ABI symbols are bound with argtypes/restype
        for sym in (
            "cells_cf_session_open",
            "cells_cf_session_step",
            "cells_cf_session_step_prescribed",
            "cells_cf_session_step_device_ptrs",
            "cells_cf_session_finish",
            "cells_cf_session_close",
        ):
            fn = getattr(dll, sym)
            assert fn.argtypes is not None and fn.restype == ct.c_int

        # N3: open_session validates device_id strictly before touching CUDA
        n_open_before = len(calls)
        for bad_dev in (-1, True, 1.5, "0"):
            with pytest.raises(ValueError, match="device_id"):
                eng.open_session(
                    keys=[1, 2, 3, 4], signs=[0, 0, 0, 0], policies=[PolicyMode.CLOSED_LOOP] * 4,
                    world=WorldFieldParams.constant_bath(18.5), seconds=0.05, tier="endpoint",
                    record_events=False, device_id=bad_dev,  # type: ignore[arg-type]
                )
        assert len(calls) == n_open_before

        # Total horizon: 0.05 s = 4 issues = 8 frames (160 Hz)
        with eng.open_session(
            keys=[1, 2, 3, 4],
            signs=[0, 0, 0, 0],
            policies=[PolicyMode.CLOSED_LOOP] * 4,
            world=WorldFieldParams.constant_bath(18.5),
            seconds=0.05,
            tier="study",
            record_events=False,
        ) as sess:
            assert isinstance(sess, FusedCudaSession)
            assert sess.batch_size == 4 and sess.total_frames == 8 and sess.frame_index == 0
            assert sess.initial_snapshot.frame_index == 0

            # Host pre-launch refusals (zero CUDA step calls!)
            n_before = len(calls)
            for bad_nf in (0, -2, True, 1.5, 9):
                with pytest.raises(ValueError):
                    sess.step(18.5, n_frames=bad_nf)  # type: ignore[arg-type]
            for bad_bath in (
                0.0, -1.0, math.nan, math.inf, True,
                np.array([18.5, 18.5]),
                np.array([18.5, math.nan, 18.5, 18.5]),
                np.array([18.5, 0.0, 18.5, 18.5]),
                np.ones((4, 1)),
            ):
                with pytest.raises(ValueError):
                    sess.step(bad_bath, n_frames=1)  # type: ignore[arg-type]
            for bad_presc in (
                np.ones((4, 2)),
                np.ones((0, 4)),
                np.ones((9, 4)),
                np.full((2, 4), -1.0),
                np.array([[1.0, math.nan, 1.0, 1.0]]),
                np.ones((2, 4), dtype=bool),
            ):
                with pytest.raises(ValueError):
                    sess.step_prescribed(bad_presc)
            with pytest.raises(ValueError):
                sess.step_device(d_bath_ptr=-1, n_frames=1)
            with pytest.raises(ValueError):
                sess.step_device(d_bath_ptr=True, n_frames=1)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="incomplete"):
                sess.finish()
            assert len(calls) == n_before  # 0 invalid CUDA calls!

            # 160 Hz 1-frame step, then 80 Hz 2-frame step, then prescribed 2 frames,
            # then step() (verifying N4 NaN uptake delta after step_prescribed), then device 2
            s1 = sess.step(np.full(4, 20.0), n_frames=1)
            assert isinstance(s1, SessionStepSnapshot)
            assert s1.frame_index == 1 and math.isclose(s1.time_s, 0.00625)
            assert np.allclose(s1.uptake_mM, 0.25) and np.allclose(s1.cumulative_uptake_mM, 0.25)

            s2 = sess.step(21.0, n_frames=2)
            assert s2.frame_index == 3 and np.allclose(s2.uptake_mM, 0.50)
            assert np.allclose(s2.cumulative_uptake_mM, 0.75)

            k_ms_p = sess.step_prescribed(np.full((2, 4), 19.0))
            assert sess.frame_index == 5 and k_ms_p == 2.5

            # N4: step() immediately after step_prescribed reports NaN uptake_mM, exact cumulative
            s3 = sess.step(20.0, n_frames=1)
            assert s3.frame_index == 6
            assert np.all(np.isnan(s3.uptake_mM))
            assert np.allclose(s3.cumulative_uptake_mM, 1.50)

            k_ms_d = sess.step_device(d_bath_ptr=0xABCD, n_frames=2, d_pos_ptr=0xBEEF)
            assert sess.frame_index == 8 and sess.remaining_frames == 0 and k_ms_d == 0.75

            # Horizon overflow refused now that remaining_frames == 0
            with pytest.raises(ValueError, match="exceeds"):
                sess.step(18.5, n_frames=1)

            res = sess.finish()
            assert sess.is_finished and sess.is_closed
            assert res.metadata["session_mode"] is True
            assert res.metadata["completed_frames"] == 8
            assert res.timings_ms["kernel_ms"] == 4.5

            # Calling step / finish again after finish() fails closed
            with pytest.raises(RuntimeError, match="finished"):
                sess.step(18.5, n_frames=1)
            with pytest.raises(RuntimeError, match="finished"):
                sess.finish()

        # Idempotent close() — handle freed exactly once
        assert closed_handles == [0x1234]

        # B4: step_device failing with non-zero device error code fails closed immediately
        # and latches so subsequent step/step_prescribed/step_device calls are refused!
        orig_dev_fn = dll.cells_cf_session_step_device_ptrs._fn
        dll.cells_cf_session_step_device_ptrs._fn = lambda *a: 28
        try:
            with eng.open_session(
                keys=[1, 2, 3, 4], signs=[0, 0, 0, 0], policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=WorldFieldParams.constant_bath(18.5), seconds=0.05, tier="endpoint",
                record_events=False,
            ) as sess_err:
                with pytest.raises(CudaExecutionError, match="rc=28"):
                    sess_err.step_device(d_bath_ptr=0x1000, n_frames=2)
                n_after_err = len(calls)
                with pytest.raises(CudaExecutionError, match="halted after a prior device error"):
                    sess_err.step(18.5, n_frames=1)
                with pytest.raises(CudaExecutionError, match="halted after a prior device error"):
                    sess_err.step_prescribed(np.full((1, 4), 18.5))
                with pytest.raises(CudaExecutionError, match="halted after a prior device error"):
                    sess_err.step_device(d_bath_ptr=0x1000, n_frames=1)
                assert len(calls) == n_after_err
                # Post-mortem early finish(require_complete=False) remains permitted
                res_err = sess_err.finish(require_complete=False)
                assert res_err.metadata["completed_frames"] == 2
        finally:
            dll.cells_cf_session_step_device_ptrs._fn = orig_dev_fn

        # N-L4-1: decode_cuda_error(17) decodes non-positive/non-finite external step bath cleanly
        from cells.execution.cuda_fused.engine import decode_cuda_error

        err17_msg = decode_cuda_error(17)
        assert "Unknown" not in err17_msg and "bath" in err17_msg.lower()

        # B-L4-1: open_session(world=None, bath_uM=...) cleanly overrides default_world for
        # externally driven sessions, while explicit contradictory world + bath_uM still refuses!
        eng_def_w = FusedCudaEngine(
            base,
            default_world=WorldFieldParams.logistic_slope(
                offset=15.0, scale=1.0, floor=5.0, base=18.5
            ),
            toolchain=fake_tc,
        )
        per_cell_b0 = np.array([14.0, 14.3, 14.6, 14.9], dtype=np.float64)
        with eng_def_w.open_session(
            keys=[1, 2, 3, 4], signs=[0, 0, 0, 0], policies=[PolicyMode.CLOSED_LOOP] * 4,
            world=None, bath_uM=per_cell_b0, seconds=0.05, tier="endpoint", record_events=False,
        ) as sess_ovr:
            assert sess_ovr.batch_size == 4
        with pytest.raises(ValueError, match="Contradictory"):
            eng_def_w.open_session(
                keys=[1, 2, 3, 4], signs=[0, 0, 0, 0], policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=WorldFieldParams.constant_bath(18.5), bath_uM=per_cell_b0,
                seconds=0.05, tier="endpoint", record_events=False,
            )

        # Calling step() after explicit close() without finish() fails closed
        sess2 = eng.open_session(
            keys=[1, 2, 3, 4], signs=[0, 0, 0, 0], policies=[PolicyMode.CLOSED_LOOP] * 4,
            world=WorldFieldParams.constant_bath(18.5), seconds=0.025, tier="endpoint",
            record_events=False,
        )
        sess2.close()
        sess2.close()
        assert closed_handles == [0x1234, 0x1235, 0x1236, 0x1237]
        with pytest.raises(RuntimeError, match="closed"):
            sess2.step(18.5, n_frames=1)
        with pytest.raises(RuntimeError, match="closed"):
            sess2.finish()

        # Stage 5 Wave 1: FusedCudaSession locks auto dispatch to warp for Hook C IRs even when
        # auto_warp_max_batch=0, while preserving metadata['auto_warp_max_batch'] and explicit
        # kernel_mode='thread'.
        base_c = _make_hook_c_ir(base)
        eng_c_sess = FusedCudaEngine(base_c, toolchain=fake_tc, auto_warp_max_batch=0)
        with eng_c_sess.open_session(
            keys=[1, 2, 3, 4],
            signs=[0, 0, 0, 0],
            policies=[PolicyMode.CLOSED_LOOP] * 4,
            world=WorldFieldParams.constant_bath(18.5),
            seconds=0.025,
            tier="endpoint",
            record_events=False,
            kernel_mode="auto",
        ) as sess_c_auto:
            assert sess_c_auto._km == 1
            sess_c_auto.step(18.5, n_frames=4)
            res_c_sess = sess_c_auto.finish()
            assert res_c_sess.metadata["kernel_mode"] == "warp"
            assert res_c_sess.metadata["auto_warp_max_batch"] == 0
        with eng_c_sess.open_session(
            keys=[1, 2, 3, 4],
            signs=[0, 0, 0, 0],
            policies=[PolicyMode.CLOSED_LOOP] * 4,
            world=WorldFieldParams.constant_bath(18.5),
            seconds=0.025,
            tier="endpoint",
            record_events=False,
            kernel_mode="thread",
        ) as sess_c_th:
            assert sess_c_th._km == 0

        # Bug #2 (D571): DirectionTapeBundle.complete validation, serialization, slicing,
        # upfront replay refusal on run_trajectories & open_session, and partial-run
        # finish(require_complete=False) tape suppression & exact buffer trimming (CPU mock).
        assert len(dll.cells_cf_session_finish.argtypes) == 37

        dt_ok = DirectionTapeBundle(
            tapes=(np.array([1, 0], dtype=np.int32), np.array([-1], dtype=np.int32)),
            bound_rate_s=6.0,
            exit_bound_rate_s=5.0,
            n_shafts=5,
            issue_dt_s=0.0125,
            n_issues=2,
            duration_s=0.025,
        )
        assert dt_ok.complete is True
        dt_part = replace(dt_ok, complete=False)
        assert dt_part.complete is False
        assert dt_part.to_dict()["complete"] is False
        assert DirectionTapeBundle.from_dict(dt_part.to_dict()).complete is False
        dt_legacy_dict = dt_ok.to_dict()
        dt_legacy_dict.pop("complete")
        assert DirectionTapeBundle.from_dict(dt_legacy_dict).complete is True
        assert dt_part.select([1]).complete is False
        dt_part_cat = DirectionTapeBundle.concat([dt_part.select([0]), dt_part.select([1])])
        assert dt_part_cat.complete is False
        with pytest.raises(ValueError, match="complete"):
            DirectionTapeBundle(tapes=dt_ok.tapes, bound_rate_s=6.0, complete=1)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="complete"):
            DirectionTapeBundle.from_dict({**dt_ok.to_dict(), "complete": "yes"})
        with pytest.raises(ValueError, match="Contradictory complete"):
            DirectionTapeBundle.concat([dt_ok, dt_part])
        sliced_ok = _eng_mod._slice_direction_tapes(dt_ok.to_dict(), np.array([1]))
        assert isinstance(sliced_ok, dict) and sliced_ok["complete"] is True
        with pytest.raises(ValueError, match="incomplete"):
            _eng_mod._slice_direction_tapes(dt_part.to_dict(), np.array([1]))

        ns_r, ms_r = base.n_shafts, 4
        rw_r = np.zeros((ns_r, ms_r + 1, 2, 2), dtype=np.float64)
        sr_r = np.full((ns_r, ms_r + 1, 2, 2), 2.0, dtype=np.float64)
        sl_r = np.zeros((ns_r, ms_r + 1, 2, 2), dtype=np.float64)
        sw_r = SwitchRingSpec.create(
            n_shafts=ns_r, max_ring_sites=ms_r, refresh_streams_per_shaft=0,
            refresh_rates_s=np.zeros(ns_r), ring_weight_table=rw_r,
            switch_rate_table=sr_r, switch_log_table=sl_r,
            entry_bound_rate_s=6.0, exit_bound_rate_s=5.0,
        )
        ir_ring = replace(base, switch_rings=sw_r)._rehash()

        finish_log: list[tuple[bool, int]] = []
        mock_completed_marks: list[list[int] | None] = [None]

        def _upload_ro(_dev, _ptr, _n, out_ptr):
            out_ptr._obj.value = 0x9001
            return 0

        def _sess_finish_partial(handle, *args):
            B = 4
            h_ev, h_prop, h_app = args[0], args[1], args[2]
            h_fv, h_fl, h_fd, h_fx, h_fc, h_fe, h_viz = args[3:10]
            h_err, h_tim = args[20], args[21]
            h_dt_out, max_dt = args[27], int(args[28])
            h_cm = args[35]
            finish_log.append((bool(h_dt_out), max_dt))
            np.ctypeslib.as_array(h_err, shape=(B,))[:] = 0
            np.ctypeslib.as_array(h_tim, shape=(4,))[:] = [0.1, 0.0, 1.0, 0.1]
            if h_ev:
                ev_arr = np.ctypeslib.as_array(h_ev, shape=(6, 30))
                ev_arr[:] = np.arange(6, dtype=np.float64)[:, None]
            if h_prop:
                np.ctypeslib.as_array(h_prop, shape=(B, 3, 5))[:] = 1.0
            if h_app:
                np.ctypeslib.as_array(h_app, shape=(B, 3, 5))[:] = 2.0
            if h_fv:
                np.ctypeslib.as_array(h_fv, shape=(B, 5, 66))[:] = 3.0
            if h_fl:
                np.ctypeslib.as_array(h_fl, shape=(B, 5))[:] = 4.0
            if h_fd:
                np.ctypeslib.as_array(h_fd, shape=(B, 5, base.n_pools))[:] = 5.0
            if h_fx:
                np.ctypeslib.as_array(h_fx, shape=(B, 5, base.n_internal))[:] = 6.0
            if h_fc:
                np.ctypeslib.as_array(h_fc, shape=(B, 5, base.n_cycles))[:] = 7.0
            if h_fe:
                np.ctypeslib.as_array(h_fe, shape=(B, 5, base.n_reactions))[:] = 8.0
            if h_viz:
                np.ctypeslib.as_array(h_viz, shape=(B, 3, len(DEFAULT_VIZ_CHANNELS)))[:] = 9.0
            if h_dt_out and max_dt > 0:
                np.ctypeslib.as_array(h_dt_out, shape=(max_dt,))[:] = 1
            if h_cm and mock_completed_marks[0] is not None:
                np.ctypeslib.as_array(h_cm, shape=(B,))[:] = mock_completed_marks[0]
            calls.append(("finish_partial", cur_frame_dev[0], bool(h_dt_out)))
            return 0

        orig_upload = dll.cells_cf_upload_readonly_f64._fn
        orig_finish = dll.cells_cf_session_finish._fn
        dll.cells_cf_upload_readonly_f64._fn = _upload_ro
        dll.cells_cf_session_finish._fn = _sess_finish_partial
        try:
            eng_ring = FusedCudaEngine(ir_ring, toolchain=fake_tc)
            # Precomputed 4-cell marks on 0.025 s (4 frames: 0, 6.25, 12.5, 18.75, 25 ms):
            # cell 0: [0.002, 0.016091], cell 1: [0.016091],
            # cell 2: [0.0125], cell 3: [0.004, 0.020]
            def _mk_rows(ts: list[float]) -> np.ndarray:
                if not ts:
                    return np.zeros((0, 7), dtype=np.float64)
                arr = np.zeros((len(ts), 7), dtype=np.float64)
                arr[:, 0] = ts
                arr[:, 1] = 0.0
                arr[:, 2] = 1.0
                arr[:, 3] = 0.5
                return arr

            pre_part = PrecomputedTapes(
                headings=np.tile([1.0, 0.0, 0.0], (4, 1)),
                marks=[
                    _mk_rows([0.002, 0.016091]),
                    _mk_rows([0.016091]),
                    _mk_rows([0.0125]),
                    _mk_rows([0.004, 0.020]),
                ],
                kicks=np.zeros((4, 2), dtype=np.float64),
                noise=np.zeros((4, 3), dtype=np.float64),
                bound_rate_s=6.0,
                exit_bound_rate_s=5.0,
                event_mode="reversible",
                n_shafts=5,
                issue_dt_s=0.0125,
                n_issues=2,
                duration_s=0.025,
            )
            dt_inc_4 = DirectionTapeBundle(
                tapes=tuple(np.zeros(len(m), dtype=np.int32) for m in pre_part.marks),
                bound_rate_s=6.0,
                exit_bound_rate_s=5.0,
                n_shafts=5,
                issue_dt_s=0.0125,
                n_issues=2,
                duration_s=0.025,
                complete=False,
            )
            n_calls_pre = len(calls)
            for bad_dt in (dt_inc_4, dt_inc_4.to_dict(), {**dt_inc_4.to_dict(), "complete": 1}):
                with pytest.raises(ValueError, match="complete"):
                    eng_ring.run_trajectories(
                        keys=[1, 2, 3, 4], signs=[0] * 4,
                        policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
                        world=WorldFieldParams.constant_bath(18.5), seconds=0.025,
                        precomputed_tapes=pre_part, direction_tape=bad_dt,
                    )
                with pytest.raises(ValueError, match="complete"):
                    eng_ring.open_session(
                        keys=[1, 2, 3, 4], signs=[0] * 4,
                        policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
                        world=WorldFieldParams.constant_bath(18.5), seconds=0.025,
                        precomputed_tapes=pre_part, direction_tape=bad_dt,
                    )
            assert len(calls) == n_calls_pre  # Refused upfront before CUDA!

            # Test partial trimming at cur_frame = 0, 1 (device completed_marks), 1 (host fallback),
            # 2 (boundary mark at 12.5 ms inclusive), and complete 4/4 with require_complete=False
            for n_steps, dev_cm, exp_ev_lens, exp_fr, exp_iss in (
                (0, [0, 0, 0, 0], [0, 0, 0, 0], 1, 1),
                (1, [1, 0, 0, 1], [1, 0, 0, 1], 2, 1),
                (1, None, [1, 0, 0, 1], 2, 1),
                (2, None, [1, 0, 1, 1], 3, 2),
            ):
                mock_completed_marks[0] = dev_cm
                with eng_ring.open_session(
                    keys=[1, 2, 3, 4], signs=[0] * 4,
                    policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                    world=WorldFieldParams.constant_bath(18.5), seconds=0.025,
                    precomputed_tapes=pre_part, tier="forensic",
                    record_direction_tape=True, record_command_schedules=True,
                ) as sp:
                    if n_steps > 0:
                        sp.step(None, n_frames=n_steps)
                    rp = sp.finish(require_complete=False)
                assert finish_log[-1] == (False, 0)  # Partial run suppresses C-ABI tape extraction
                assert rp.direction_tape is None
                assert rp.metadata["partial_run"] is True
                assert rp.metadata["direction_tape_suppressed"] is True
                assert rp.metadata["completed_frames"] == n_steps
                assert rp.metadata["total_frames"] == 4
                assert math.isclose(rp.metadata["completed_time_s"], n_steps * 0.00625)
                assert math.isclose(rp.metadata["total_time_s"], 0.025)
                assert rp.events is not None
                assert [ev.shape for ev in rp.events] == [(k, 30) for k in exp_ev_lens]
                assert rp.frames_view is not None and rp.frames_view.shape == (4, exp_fr, 66)
                assert rp.frames_low is not None and rp.frames_low.shape == (4, exp_fr)
                assert rp.frames_delta is not None
                assert rp.frames_delta.shape == (4, exp_fr, base.n_pools)
                assert rp.frames_x is not None and rp.frames_x.shape == (4, exp_fr, base.n_internal)
                assert rp.frames_cycles is not None
                assert rp.frames_cycles.shape == (4, exp_fr, base.n_cycles)
                assert rp.frames_extents is not None
                assert rp.frames_extents.shape == (4, exp_fr, base.n_reactions)
                assert rp.proposed is not None and rp.proposed.shape == (4, exp_iss, 5)
                assert rp.applied is not None and rp.applied.shape == (4, exp_iss, 5)

            # Viz tier partial trimming (viz_stride=2 over 4 frames -> cur_frame=1->1, 2->2)
            for n_steps, exp_viz in ((1, 1), (2, 2)):
                with eng_ring.open_session(
                    keys=[1, 2, 3, 4], signs=[0] * 4,
                    policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                    world=WorldFieldParams.constant_bath(18.5), seconds=0.025,
                    precomputed_tapes=pre_part, tier="viz", viz_stride=2,
                ) as sv:
                    sv.step(None, n_frames=n_steps)
                    rv = sv.finish(require_complete=False)
                assert rv.viz_frames is not None and rv.viz_frames.shape[1] == exp_viz
                assert rv.viz_times_s is not None and rv.viz_times_s.shape == (exp_viz,)

            # Complete 4/4 run with require_complete=False still exports complete direction_tape
            mock_completed_marks[0] = [2, 1, 1, 2]
            with eng_ring.open_session(
                keys=[1, 2, 3, 4], signs=[0] * 4,
                policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                world=WorldFieldParams.constant_bath(18.5), seconds=0.025,
                precomputed_tapes=pre_part, tier="forensic",
                record_direction_tape=True, record_command_schedules=True,
            ) as sc:
                sc.step(None, n_frames=4)
                rc_full = sc.finish(require_complete=False)
            assert finish_log[-1] == (True, 6)
            assert rc_full.direction_tape is not None and rc_full.direction_tape.complete is True
            assert rc_full.metadata["partial_run"] is False
            assert rc_full.metadata["direction_tape_suppressed"] is False
            assert rc_full.frames_view is not None and rc_full.frames_view.shape == (4, 5, 66)
            assert rc_full.proposed is not None and rc_full.proposed.shape == (4, 3, 5)
            eng_ring.close()
        finally:
            dll.cells_cf_upload_readonly_f64._fn = orig_upload
            dll.cells_cf_session_finish._fn = orig_finish

        # =====================================================================
        # Stage 5 Wave 2B (2B.4 + 2B.6) CPU host validation, audit_batch rank-2,
        # VRAM sizing, and L2-chunking / MultiGpuFusedEngine sharding tests
        # =====================================================================
        from cells.execution.cuda_fused.engine import (
            _CellsCfWave2bArgs,
            _CellsCfWave2bFinishArgs,
        )

        ir_full = _make_hook_c_ir(_make_hook_b_ir(_make_hook_a_ir(base), viscoelastic=True))
        assert ir_full.discrete_jumps is not None
        ir_full = _make_hook_d_ir(
            ir_full,
            max_ring_sites=56,
            refresh_streams_per_shaft=0,
            prng_base=ir_full.discrete_jumps.n_jump_channels,
        )
        assert ir_full.switch_rings is not None and ir_full.stokes_pivot is not None
        ir_rigid_b = _make_hook_b_ir(base, viscoelastic=False)

        ext_calls: list[dict[str, object]] = []

        def _fake_run_ext(*args):
            B_loc = int(args[1])
            n_iss_loc = int(args[3])
            step_t = int(args[5])
            exch_t = int(args[6])
            sx_ptr, sd_ptr = args[20], args[21]
            keys_ptr = args[36]
            h_fv, h_fd, h_fx = args[61], args[62], args[63]
            h_err, h_tim = args[68], args[69]
            h_fcp = args[97]
            ext_p = args[98]
            ext_s = ext_p._obj
            keys_loc = np.ctypeslib.as_array(keys_ptr, shape=(B_loc,)).copy()
            n_mol_l = ir_full.n_internal
            n_ns_l = ir_full.n_pools
            n_sh_l = ir_full.n_shafts
            n_jcp_l = ir_full.discrete_jumps.n_jump_species
            n_fr_l = 2 * n_iss_loc
            n_ex_l = n_fr_l * ((step_t // 2) // exch_t)
            sx_loc = np.ctypeslib.as_array(
                sx_ptr, shape=(B_loc, n_mol_l) if ext_s.seed_x_batched else (n_mol_l,)
            ).copy()
            sd_loc = np.ctypeslib.as_array(
                sd_ptr, shape=(B_loc, n_ns_l) if ext_s.seed_delta_batched else (n_ns_l,)
            ).copy()
            rings_in = (
                np.ctypeslib.as_array(ext_s.h_initial_ring_states, shape=(B_loc, n_sh_l)).copy()
                if ext_s.h_initial_ring_states
                else None
            )
            motors_in = (
                np.ctypeslib.as_array(ext_s.h_initial_motor_states, shape=(B_loc, n_sh_l)).copy()
                if ext_s.h_initial_motor_states
                else None
            )
            copies_in = (
                np.ctypeslib.as_array(ext_s.h_seed_jump_copies, shape=(B_loc, n_jcp_l)).copy()
                if ext_s.h_seed_jump_copies
                else None
            )
            shape_in = (
                np.ctypeslib.as_array(ext_s.h_initial_pivot_shape, shape=(B_loc, 2)).copy()
                if ext_s.h_initial_pivot_shape
                else None
            )
            bt_len = max(0, int(ext_s.bath_tape_end) - int(ext_s.bath_tape_start))
            bt_in = (
                np.ctypeslib.as_array(ext_s.h_bath_tape, shape=(B_loc, bt_len)).copy()
                if (ext_s.h_bath_tape and bt_len > 0)
                else None
            )
            ext_calls.append(
                {
                    "B": B_loc,
                    "keys": keys_loc.tolist(),
                    "sx_batched": int(ext_s.seed_x_batched),
                    "sd_batched": int(ext_s.seed_delta_batched),
                    "sx_col0": (sx_loc[:, 0] if sx_loc.ndim == 2 else sx_loc[:1]).tolist(),
                    "sd_col0": (sd_loc[:, 0] if sd_loc.ndim == 2 else sd_loc[:1]).tolist(),
                    "rings_in": None if rings_in is None else rings_in.tolist(),
                    "motors_in": None if motors_in is None else motors_in.tolist(),
                    "copies_in": None if copies_in is None else copies_in.tolist(),
                    "shape_in": None if shape_in is None else shape_in.tolist(),
                    "bt_win": (int(ext_s.bath_tape_start), int(ext_s.bath_tape_end)),
                    "bt_in": None if bt_in is None else bt_in.tolist(),
                    "n_sf": int(ext_s.n_sample_frames),
                }
            )
            np.ctypeslib.as_array(h_err, shape=(B_loc,))[:] = 0
            np.ctypeslib.as_array(h_tim, shape=(4,))[:] = [0.1, 0.0, 0.5, 0.1]
            # Encode cell key cleanly into final & Wave 2B outputs for reassembly checks
            np.ctypeslib.as_array(h_fv, shape=(B_loc, 66))[:] = keys_loc[:, None].astype(float)
            np.ctypeslib.as_array(h_fd, shape=(B_loc, n_ns_l))[:] = sd_loc
            np.ctypeslib.as_array(h_fx, shape=(B_loc, n_mol_l))[:] = sx_loc
            if h_fcp:
                np.ctypeslib.as_array(h_fcp, shape=(B_loc, n_jcp_l))[:] = (
                    copies_in if copies_in is not None else 0
                )
            if ext_s.h_exch_bath_out:
                eb = np.ctypeslib.as_array(ext_s.h_exch_bath_out, shape=(B_loc, n_ex_l + 1))
                eb[:] = keys_loc[:, None].astype(float) + np.arange(n_ex_l + 1)[None, :] * 0.01
            if ext_s.h_final_native_ring_states:
                nr = np.ctypeslib.as_array(
                    ext_s.h_final_native_ring_states, shape=(B_loc, n_sh_l)
                )
                nr[:] = (keys_loc[:, None] % 2).astype(np.int32)
            m_offs = np.ctypeslib.as_array(args[30], shape=(B_loc + 1,)) if args[30] else None
            tot_m = int(m_offs[-1]) if m_offs is not None else 0
            if m_offs is not None and args[83] and tot_m > 0:
                dt_o = np.ctypeslib.as_array(args[83], shape=(tot_m,))
                for bi in range(B_loc):
                    dt_o[int(m_offs[bi]) : int(m_offs[bi + 1])] = 1
            if m_offs is not None and ext_s.h_native_direction_tape_out and tot_m > 0:
                ndt_o = np.ctypeslib.as_array(ext_s.h_native_direction_tape_out, shape=(tot_m,))
                for bi in range(B_loc):
                    ndt_o[int(m_offs[bi]) : int(m_offs[bi + 1])] = (
                        -1 if (int(keys_loc[bi]) % 2 == 0) else 1
                    )
            n_sf_l = int(ext_s.n_sample_frames)
            if n_sf_l > 0:
                if ext_s.h_sample_view:
                    np.ctypeslib.as_array(
                        ext_s.h_sample_view, shape=(B_loc, n_sf_l, 66)
                    )[:] = keys_loc[:, None, None].astype(float)
                if ext_s.h_sample_delta:
                    np.ctypeslib.as_array(
                        ext_s.h_sample_delta, shape=(B_loc, n_sf_l, n_ns_l)
                    )[:] = keys_loc[:, None, None].astype(float) * 0.1
                if ext_s.h_sample_x:
                    np.ctypeslib.as_array(
                        ext_s.h_sample_x, shape=(B_loc, n_sf_l, n_mol_l)
                    )[:] = keys_loc[:, None, None].astype(float) * 0.2
                if ext_s.h_sample_rings:
                    np.ctypeslib.as_array(
                        ext_s.h_sample_rings, shape=(B_loc, n_sf_l, n_sh_l)
                    )[:] = (keys_loc[:, None, None] % 2).astype(np.int32)
                if ext_s.h_sample_copies:
                    np.ctypeslib.as_array(
                        ext_s.h_sample_copies, shape=(B_loc, n_sf_l, n_jcp_l)
                    )[:] = keys_loc[:, None, None].astype(np.int32)
                if ext_s.h_sample_cycles:
                    np.ctypeslib.as_array(
                        ext_s.h_sample_cycles, shape=(B_loc, n_sf_l, ir_full.n_cycles)
                    )[:] = keys_loc[:, None, None].astype(float) * 0.3
                if ext_s.h_sample_extents:
                    np.ctypeslib.as_array(
                        ext_s.h_sample_extents, shape=(B_loc, n_sf_l, ir_full.n_reactions)
                    )[:] = keys_loc[:, None, None].astype(float) * 0.4
                if ext_s.h_sample_tangent:
                    np.ctypeslib.as_array(
                        ext_s.h_sample_tangent, shape=(B_loc, n_sf_l, 3)
                    )[:] = keys_loc[:, None, None].astype(float) * 0.5
                if ext_s.h_sample_pivot_shape:
                    np.ctypeslib.as_array(
                        ext_s.h_sample_pivot_shape, shape=(B_loc, n_sf_l, 2)
                    )[:] = keys_loc[:, None, None].astype(float) * 0.6
            return 0

        class _Wave2bDll(_SessDll):
            def __init__(self):
                super().__init__()
                self.cells_cf_upload_readonly_f64 = _SessFn(_upload_ro)
                self.cells_cf_run_trajectories_batch_ext = _SessFn(_fake_run_ext)
                self.cells_cf_session_open_ext = _SessFn(lambda *a: _sess_open(*a[:-1]))
                self.cells_cf_session_finish_ext = _SessFn(lambda *a: _sess_finish(*a[:-1]))

        dll_w2b = _Wave2bDll()
        mp.setattr(_eng_mod.ct, "CDLL", lambda path: dll_w2b)
        eng_w2b_base = FusedCudaEngine(base, toolchain=fake_tc)
        eng_w2b_rigid = FusedCudaEngine(ir_rigid_b, toolchain=fake_tc)
        eng_w2b_full = FusedCudaEngine(ir_full, toolchain=fake_tc)

        # Verify *_ext C ABI symbols are bound with exact struct pointer trailing argtype
        assert dll_w2b.cells_cf_run_trajectories_batch_ext.argtypes[-1] == ct.POINTER(
            _CellsCfWave2bArgs
        )
        assert dll_w2b.cells_cf_session_open_ext.argtypes[-1] == ct.POINTER(_CellsCfWave2bArgs)
        assert dll_w2b.cells_cf_session_finish_ext.argtypes[-1] == ct.POINTER(
            _CellsCfWave2bFinishArgs
        )

        # 2B.4 upfront host refusals (zero CUDA launches!)
        n_ext0 = len(ext_calls)
        k4 = [11, 22, 33, 44]
        sx_ok4 = np.repeat(ir_full.signal0[None, :], 4, axis=0)
        sd_ok4 = np.repeat(ir_full.start_delta[None, :], 4, axis=0)
        h4_w2b = philox_initial_headings(np.asarray(k4, dtype=np.uint64))
        t4_w2b = np.zeros((4, 3), dtype=np.float64)
        for bi in range(4):
            ax_b = np.array([0.0, 0.0, 1.0]) if abs(h4_w2b[bi, 2]) < 0.8 else np.array([0, 1, 0.0])
            tv = np.cross(h4_w2b[bi], ax_b)
            t4_w2b[bi] = tv / np.linalg.norm(tv)

        # Bad seed_x / seed_delta (rank-2 wrong rows, bool, NaN, negative, pool underflow)
        for bad_sx in (
            np.repeat(base.signal0[None, :], 3, axis=0),
            np.ones((4, base.n_internal), dtype=bool),
            np.where(np.arange(base.n_internal)[None, :] == 0, -1.0, base.signal0[None, :]).repeat(
                4, axis=0
            ),
            np.where(
                np.arange(base.n_internal)[None, :] == 0, math.nan, base.signal0[None, :]
            ).repeat(4, axis=0),
        ):
            with pytest.raises(ValueError, match="seed_x"):
                eng_w2b_base.run_trajectories(
                    keys=k4, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                    seconds=0.025, seed_x=bad_sx, tier="endpoint", record_events=False,
                )
        for bad_sd in (
            np.zeros((3, base.n_pools), dtype=np.float64),
            np.zeros((4, base.n_pools), dtype=bool),
            np.full((4, base.n_pools), math.nan),
            np.full((4, base.n_pools), -1.0e6),
        ):
            with pytest.raises(ValueError, match="seed_delta"):
                eng_w2b_base.run_trajectories(
                    keys=k4, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                    seconds=0.025, seed_delta=bad_sd, tier="endpoint", record_events=False,
                )

        # Bad initial_ring_states, seed_jump_copies, initial_tangent(s), initial_pivot_shape
        with pytest.raises(ValueError, match="switch_rings"):
            eng_w2b_base.run_trajectories(
                keys=k4, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                seconds=0.025, initial_ring_states=np.zeros((4, 5), dtype=np.int32),
            )
        for bad_rs in (
            np.full((4, 5), 2, dtype=np.int32),
            np.full((4, 5), -1, dtype=np.int32),
            np.zeros((3, 5), dtype=np.int32),
            np.zeros((4, 5), dtype=bool),
            np.zeros((4, 5), dtype=np.float64),
        ):
            with pytest.raises(ValueError, match="initial_ring_states"):
                eng_w2b_full.run_trajectories(
                    keys=k4, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                    seconds=0.025, initial_ring_states=bad_rs,
                )

        # D583: CooperativeRingJumpSpec package re-export + initial_motor_states strict validation
        import cells.execution.cuda_fused as _cf_pkg

        assert _cf_pkg.CooperativeRingJumpSpec is CooperativeRingJumpSpec
        assert "CooperativeRingJumpSpec" in _cf_pkg.__all__
        assert _cf_pkg.__all__ == sorted(_cf_pkg.__all__)

        for bad_ms in (
            np.full((4, 5), 2, dtype=np.int32),
            np.full((4, 5), -1, dtype=np.int32),
            np.zeros((3, 5), dtype=np.int32),
            np.zeros((4, 5), dtype=bool),
            np.zeros((4, 5), dtype=np.float64),
            np.array([True, False, False, False, False], dtype=object),
        ):
            with pytest.raises(ValueError, match="initial_motor_states"):
                eng_w2b_full.run_trajectories(
                    keys=k4, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                    seconds=0.025, initial_motor_states=bad_ms,  # type: ignore[arg-type]
                )
        # Non-zero initial_motor_states refused on baseline (no switch_rings) & non-ring policies
        with pytest.raises(ValueError, match="Non-zero initial_motor_states"):
            eng_w2b_base.run_trajectories(
                keys=k4, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                seconds=0.025, initial_motor_states=[1, 0, 0, 0, 0],
            )
        with pytest.raises(ValueError, match="Non-zero initial_motor_states"):
            eng_w2b_full.run_trajectories(
                keys=k4, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                seconds=0.025, initial_motor_states=[1, 0, 0, 0, 0],
            )
        # Under SwitchTableMode.DIRECTION (ir_full), initial_motor_states must match effective rings
        with pytest.raises(ValueError, match="SwitchTableMode.DIRECTION"):
            eng_w2b_full.run_trajectories(
                keys=k4, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                seconds=0.025,
                initial_ring_states=[1, 0, 1, 0, 1],
                initial_motor_states=[0, 0, 0, 0, 0],
            )
        with pytest.raises(ValueError, match="SwitchTableMode.DIRECTION"):
            eng_w2b_full.run_trajectories(
                keys=k4, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                seconds=0.025,
                initial_motor_states=[1, 0, 0, 0, 0],
            )
        with pytest.raises(ValueError, match="discrete_jumps"):
            eng_w2b_base.run_trajectories(
                keys=k4, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                seconds=0.025, seed_jump_copies=np.zeros((4, 1), dtype=np.int32),
            )
        n_jcp = ir_full.discrete_jumps.n_jump_species
        for bad_cp in (
            np.full((4, n_jcp), -1, dtype=np.int32),
            np.zeros((3, n_jcp), dtype=np.int32),
            np.zeros((4, n_jcp), dtype=bool),
            np.zeros((4, n_jcp), dtype=np.float64),
            np.full((4, n_jcp), 10_000_000, dtype=np.int32),  # exceeds seed_x / quantum
        ):
            with pytest.raises(ValueError, match="seed_jump_copies"):
                eng_w2b_full.run_trajectories(
                    keys=k4, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                    seconds=0.025, seed_jump_copies=bad_cp,
                )
        with pytest.raises(ValueError, match="both initial_tangent and initial_tangents"):
            eng_w2b_full.run_trajectories(
                keys=k4, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                seconds=0.025, initial_tangent=t4_w2b, initial_tangents=t4_w2b,
            )
        with pytest.raises(ValueError, match="stokes_pivot"):
            eng_w2b_base.run_trajectories(
                keys=k4, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                seconds=0.025, initial_pivot_shape=np.zeros((4, 2)),
            )
        with pytest.raises(ValueError, match="viscoelastic"):
            eng_w2b_rigid.run_trajectories(
                keys=k4, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                seconds=0.025, initial_pivot_shape=np.array([0.01, -0.02]),
            )
        for bad_sh in (
            np.zeros((3, 2), dtype=np.float64),
            np.zeros((4, 2), dtype=bool),
            np.full((4, 2), math.nan),
        ):
            with pytest.raises(ValueError, match="initial_pivot_shape"):
                eng_w2b_full.run_trajectories(
                    keys=k4, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                    seconds=0.025, initial_pivot_shape=bad_sh,
                )

        # 2B.6 bath_tape_uM, bath_tape_window, record_exch_bath, sample_frames, sample_fields
        with pytest.raises(ValueError, match="bath_tape_window requires bath_tape_uM"):
            eng_w2b_base.run_trajectories(
                keys=k4, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                seconds=0.025, bath_tape_window=(0, 8),
            )
        with pytest.raises(ValueError, match="Cannot supply both levels and bath_tape_uM"):
            eng_w2b_base.run_trajectories(
                keys=k4, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                seconds=0.025, levels=np.full((4, 4), 18.5), bath_tape_uM=np.full((4, 32), 18.5),
            )
        with pytest.raises(ValueError, match="record_exch_bath"):
            eng_w2b_base.run_trajectories(
                keys=k4, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                seconds=0.025, record_exch_bath=1,  # type: ignore[arg-type]
            )
        for bad_bt, bad_win in (
            (np.full((4, 31), 18.5), None),
            (np.full((3, 32), 18.5), None),
            (np.full((4, 32), 0.0), None),
            (np.full((4, 32), math.nan), None),
            (np.ones((4, 32), dtype=bool), None),
            (np.full((4, 8), 18.5), (-1, 7)),
            (np.full((4, 8), 18.5), (10, 8)),
            (np.full((4, 8), 18.5), (28, 36)),
            (np.full((4, 7), 18.5), (8, 16)),
            (np.full((4, 8), 18.5), (True, 8)),
        ):
            with pytest.raises(ValueError):
                eng_w2b_base.run_trajectories(
                    keys=k4, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                    seconds=0.025, bath_tape_uM=bad_bt, bath_tape_window=bad_win,
                )
        with pytest.raises(ValueError, match="Contradictory constant world"):
            eng_w2b_base.run_trajectories(
                keys=k4, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=WorldFieldParams.constant_bath(10.0), seconds=0.025,
                bath_tape_uM=np.full((4, 32), 20.0),
            )
        with pytest.raises(ValueError, match="Contradictory bath_uM"):
            eng_w2b_base.run_trajectories(
                keys=k4, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                bath_uM=10.0, seconds=0.025, bath_tape_uM=np.full((4, 32), 20.0),
            )
        with pytest.raises(ValueError, match="sample_fields requires sample_frames"):
            eng_w2b_base.run_trajectories(
                keys=k4, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                seconds=0.025, sample_fields=("x",),
            )
        for bad_sf in (
            [],
            [0, 2, 2],
            [2, 1],
            [-1, 2],
            [0, 5],
            [True, 2],
            [0.0, 2.0],
            [[0, 2]],
            [0, 1 << 100],
        ):
            with pytest.raises(ValueError, match="sample_frames"):
                eng_w2b_base.run_trajectories(
                    keys=k4, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                    seconds=0.025, sample_frames=bad_sf,  # type: ignore[arg-type]
                )
        sf_rng, _, _, _ = eng_w2b_base._validate_sample_frames(
            n_frames=4, eff_track_extents=False, sample_frames=range(0, 3), sample_fields=None
        )
        assert sf_rng is not None and np.array_equal(sf_rng, [0, 1, 2])
        for bad_flds in (
            (),
            ("unknown_field",),
            ("x", "x"),
            ("extents",),
            ("rings",),
            ("copies",),
            ("tangent",),
            ("pivot_shape",),
        ):
            with pytest.raises(ValueError, match="sample_fields"):
                eng_w2b_base.run_trajectories(
                    keys=k4, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                    seconds=0.025, tier="endpoint", sample_frames=[0, 2], sample_fields=bad_flds,
                )
        assert len(ext_calls) == n_ext0  # Zero CUDA launches on invalid inputs!

        # audit_batch rank-2 per-cell seed_x / seed_delta / seed_jump_copies (pass + planted fault)
        sx_aud = np.repeat(ir_full.signal0[None, :], 3, axis=0)
        sx_aud[1, 0] *= 1.08
        sx_aud[2, 0] *= 0.93
        sd_aud = np.repeat(ir_full.start_delta[None, :], 3, axis=0)
        sd_aud[1, 0] += 0.02
        sd_aud[2, 0] -= 0.015
        cp_aud = np.repeat(ir_full.discrete_jumps.initial_copies[None, :], 3, axis=0)
        sp0_f = int(ir_full.discrete_jumps.species_indices[0])
        q_f = float(ir_full.discrete_jumps.molecule_quantum_uM)
        cp_aud[1, 0] += 1
        sx_aud[1, sp0_f] += q_f
        if cp_aud[2, 0] > 0:
            cp_aud[2, 0] -= 1
            sx_aud[2, sp0_f] -= q_f
        fv_aud = np.zeros((3, 66), dtype=np.float64)
        cap_f = ir_full.capacitor
        q_aud = 0.001 * ((sx_aud - ir_full.signal0[None, :]) @ ir_full.signal_z)
        v_aud = cap_f.v0 + cap_f.voltage_scale * (sd_aud @ ir_full.pool_valence + q_aud)
        fv_aud[:, VIEW_ROW["voltage_mV"]] = v_aud * 1000.0
        fv_aud[:, VIEW_ROW["minimum_energy_ratio"]] = 1.0
        fv_aud[:, VIEW_ROW["minimum_biochemical_uM"]] = 1.0
        aud_r2 = ir_full.audit_batch(
            sx_aud, sd_aud, fv_aud, sd_aud, sx_aud,
            np.zeros((3, ir_full.n_reactions), dtype=np.float64),
            final_cycles=np.zeros((3, ir_full.n_cycles), dtype=np.float64),
            mode="study", view_row=VIEW_ROW,
            hinge_heat_pJ=np.zeros(3), elastic_storage_pJ=np.zeros(3),
            switch_heat_pJ=np.zeros(3), switch_dG_pJ=np.zeros(3),
            final_jump_copies=cp_aud, seed_jump_copies=cp_aud,
        )
        assert aud_r2.passed and aud_r2.max_world_pJ < 1e-14 and aud_r2.max_jump_copy_err == 0
        # Plant single-cell stoichiometry & copy fault on row 2 -> must fail closed!
        cp_bad = cp_aud.copy()
        cp_bad[2, 0] += 1
        aud_r2_bad = ir_full.audit_batch(
            sx_aud, sd_aud, fv_aud, sd_aud, sx_aud,
            np.zeros((3, ir_full.n_reactions), dtype=np.float64),
            final_cycles=np.zeros((3, ir_full.n_cycles), dtype=np.float64),
            mode="study", view_row=VIEW_ROW,
            hinge_heat_pJ=np.zeros(3), elastic_storage_pJ=np.zeros(3),
            switch_heat_pJ=np.zeros(3), switch_dG_pJ=np.zeros(3),
            final_jump_copies=cp_bad, seed_jump_copies=cp_aud,
        )
        assert not aud_r2_bad.passed and aud_r2_bad.max_jump_copy_err == 1

        # plan_l2_batch_chunk VRAM accounting grows strictly with Wave 2B buffers
        p_base_v = plan_l2_batch_chunk(
            base.n_internal, base.n_ports, base.n_pools, base.n_cycles,
            base.n_reactions, base.n_shafts, 64, n_issues=20, n_frames=40,
        )
        p_w2b_v = plan_l2_batch_chunk(
            base.n_internal, base.n_ports, base.n_pools, base.n_cycles,
            base.n_reactions, base.n_shafts, 64, n_issues=20, n_frames=40,
            n_sample_frames=5, sample_bytes_per_frame_per_cell=1024,
            bath_tape_len=320, record_exch_bath=True, n_total_exch=320,
            has_native_direction_tape=True,
        )
        assert p_w2b_v.vram_bytes_per_cell > p_base_v.vram_bytes_per_cell

        # L2 batch chunking (max_batch_chunk=2) & MultiGpuFusedEngine sharding (2 shards)
        # slice ALL rank-2 inputs and reassemble ALL Wave 2B outputs in exact original row order!
        pre_w2b = PrecomputedTapes(
            headings=h4_w2b.copy(),
            marks=[
                np.array([[0.004, 0.0, 1.0, 0.2, 0.1, 1.0, 0.5]], dtype=np.float64)
                for _ in range(4)
            ],
            kicks=np.zeros((4, 2), dtype=np.float64),
            noise=np.zeros((4, 3), dtype=np.float64),
            bound_rate_s=float(ir_full.switch_rings.entry_bound_rate_s),
            exit_bound_rate_s=float(ir_full.switch_rings.exit_bound_rate_s),
            event_mode="reversible",
            n_shafts=5,
            issue_dt_s=0.0125,
            n_issues=2,
            duration_s=0.025,
        )
        dt_w2b = DirectionTapeBundle(
            tapes=tuple(np.array([1], dtype=np.int32) for _ in range(4)),
            bound_rate_s=float(ir_full.switch_rings.entry_bound_rate_s),
            exit_bound_rate_s=float(ir_full.switch_rings.exit_bound_rate_s),
            n_shafts=5,
            issue_dt_s=0.0125,
            n_issues=2,
            duration_s=0.025,
        )
        sx_var4 = sx_ok4.copy()
        for bi in range(4):
            sx_var4[bi, 0] *= 1.0 + 0.02 * bi
        sd_var4 = sd_ok4.copy()
        for bi in range(4):
            sd_var4[bi, 0] += 0.01 * bi
        rings_var4 = np.array(
            [[0, 0, 0, 0, 0], [1, 0, 1, 0, 0], [0, 1, 0, 1, 0], [1, 1, 1, 1, 1]],
            dtype=np.int32,
        )
        copies_var4 = np.repeat(ir_full.discrete_jumps.initial_copies[None, :], 4, axis=0)
        for bi in range(4):
            copies_var4[bi, 0] += bi
            sx_var4[bi, sp0_f] += float(bi) * q_f
        shape_var4 = np.array(
            [[0.0, 0.0], [0.01, -0.02], [-0.03, 0.04], [0.05, 0.06]], dtype=np.float64
        )
        bt_var4 = np.array(
            [[12.0 + 2.0 * bi + 0.1 * t for t in range(16)] for bi in range(4)],
            dtype=np.float64,
        )
        w2b_run_kw = dict(
            keys=k4,
            signs=[0] * 4,
            policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
            world=WorldFieldParams.constant_bath(18.5),
            seconds=0.025,
            seed_x=sx_var4,
            seed_delta=sd_var4,
            initial_ring_states=rings_var4,
            initial_motor_states=rings_var4,
            seed_jump_copies=copies_var4,
            initial_tangent=t4_w2b,
            initial_pivot_shape=shape_var4,
            bath_tape_uM=bt_var4,
            bath_tape_window=(8, 24),
            record_exch_bath=True,
            precomputed_tapes=pre_w2b,
            direction_tape=dt_w2b,
            record_direction_tape=True,
            decoupled_native_ring=True,
            sample_frames=[0, 2, 4],
            tier="study",
        )
        ext_calls.clear()
        r_chk = eng_w2b_full.run_trajectories(**w2b_run_kw, max_batch_chunk=2)
        assert len(ext_calls) == 2 and r_chk.metadata["n_parts"] == 2
        assert ext_calls[0]["motors_in"] == rings_var4[:2].tolist()
        assert ext_calls[1]["motors_in"] == rings_var4[2:].tolist()
        assert ext_calls[0]["bt_win"] == (8, 24) and ext_calls[1]["bt_win"] == (8, 24)
        assert r_chk.exch_bath_uM is not None and r_chk.exch_bath_uM.shape == (4, 33)
        assert np.allclose(r_chk.exch_bath_uM[:, 0], np.asarray(k4, dtype=float))
        assert r_chk.native_direction_tape is not None and r_chk.direction_tape is not None
        assert r_chk.direction_tape.initial_motor_states is not None
        assert np.array_equal(r_chk.direction_tape.initial_motor_states, rings_var4)
        assert r_chk.native_direction_tape.initial_motor_states is not None
        assert np.array_equal(r_chk.native_direction_tape.initial_motor_states, rings_var4)
        assert [int(t[0]) for t in r_chk.native_direction_tape.tapes] == [1, -1, 1, -1]
        assert r_chk.final_native_ring_states is not None
        assert np.array_equal(
            r_chk.final_native_ring_states[:, 0], np.asarray([k % 2 for k in k4], dtype=np.int32)
        )
        assert r_chk.sample_frames is not None and np.array_equal(r_chk.sample_frames, [0, 2, 4])
        assert r_chk.sample_times_s is not None and np.allclose(
            r_chk.sample_times_s, [0.0, 0.0125, 0.025]
        )
        for s_arr, scale_f in (
            (r_chk.sample_view, 1.0),
            (r_chk.sample_delta, 0.1),
            (r_chk.sample_x, 0.2),
            (r_chk.sample_cycles, 0.3),
            (r_chk.sample_extents, 0.4),
            (r_chk.sample_tangent, 0.5),
            (r_chk.sample_pivot_shape, 0.6),
        ):
            assert s_arr is not None and s_arr.shape[:2] == (4, 3)
            assert np.allclose(s_arr[:, 0, 0], np.asarray(k4, dtype=float) * scale_f)
        assert r_chk.sample_rings is not None and r_chk.sample_copies is not None
        assert np.array_equal(r_chk.sample_copies[:, 0, 0], np.asarray(k4, dtype=np.int32))

        mg_w2b = MultiGpuFusedEngine(
            ir_full, devices=[0, 0], allow_duplicate_devices=True, toolchain=fake_tc
        )
        try:
            ext_calls.clear()
            r_mg = mg_w2b.run_trajectories(**w2b_run_kw)
            assert len(ext_calls) == 2 and r_mg.metadata["n_parts"] == 2
            # Verify MultiGpuFusedEngine slices initial_motor_states identically per shard
            by_key_m = {int(k4[i]): rings_var4[i].tolist() for i in range(4)}
            for ec_m in ext_calls:
                ks_m = ec_m["keys"]
                ms_m = ec_m["motors_in"]
                assert isinstance(ks_m, list) and isinstance(ms_m, list)
                assert ms_m == [by_key_m[int(kv)] for kv in ks_m]
            # B1 regression: len(index_groups) == 1 fast path (1-device & B == 1) MUST forward
            # initial_motor_states and fail closed on invalid entries!
            mg_w2b_1dev = MultiGpuFusedEngine(ir_full, devices=[0], toolchain=fake_tc)
            try:
                ext_calls.clear()
                mg_w2b_1dev.run_trajectories(**w2b_run_kw)
                assert len(ext_calls) == 1
                assert ext_calls[0]["motors_in"] == rings_var4.tolist()
                ext_calls.clear()
                with pytest.raises(ValueError, match="initial_motor_states"):
                    mg_w2b_1dev.run_trajectories(
                        keys=k4, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                        seconds=0.025, initial_motor_states=[2, 0, 0, 0, 0],
                        tier="endpoint", record_events=False,
                    )
                assert ext_calls == []
            finally:
                mg_w2b_1dev.close()
            ext_calls.clear()
            mg_w2b.run_trajectories(
                keys=k4[:1], signs=[0], policies=[PolicyMode.REVERSIBLE_MARK_SWITCH],
                seconds=0.025,
                initial_ring_states=rings_var4[:1],
                initial_motor_states=rings_var4[:1],
                tier="endpoint", record_events=False,
            )
            assert len(ext_calls) == 1 and ext_calls[0]["motors_in"] == rings_var4[:1].tolist()
            ext_calls.clear()
            with pytest.raises(ValueError, match="initial_motor_states"):
                mg_w2b.run_trajectories(
                    keys=k4[:1], signs=[0], policies=[PolicyMode.REVERSIBLE_MARK_SWITCH],
                    seconds=0.025, initial_motor_states=[2, 0, 0, 0, 0],
                    tier="endpoint", record_events=False,
                )
            assert ext_calls == []
            # Verify all-zero initial_motor_states accepted on baseline (no switch_rings)
            ext_calls.clear()
            eng_w2b_base.run_trajectories(
                keys=k4, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                seconds=0.025, initial_motor_states=np.zeros(5, dtype=np.int32),
                tier="endpoint", record_events=False,
            )
            assert len(ext_calls) == 1 and ext_calls[0]["motors_in"] == [[0] * 5] * 4
            # Verify decoupled (s0 != d0) accepted under SwitchTableMode.CONFORMATIONAL + session
            ir_conf_w2b = _make_coop_ring_jump_ir(base)
            eng_w2b_conf = FusedCudaEngine(ir_conf_w2b, toolchain=fake_tc)
            try:
                dm_dec_4 = (1 - rings_var4).astype(np.int32)
                assert ir_conf_w2b.switch_rings is not None
                pre_conf4 = PrecomputedTapes(
                    headings=h4_w2b.copy(),
                    marks=[
                        np.array([[0.004, 0.0, 1.0, 0.2, 0.1, 1.0, 0.5]], dtype=np.float64)
                        for _ in range(4)
                    ],
                    kicks=np.zeros((4, 2), dtype=np.float64),
                    noise=np.zeros((4, 3), dtype=np.float64),
                    bound_rate_s=float(ir_conf_w2b.switch_rings.entry_bound_rate_s),
                    exit_bound_rate_s=float(ir_conf_w2b.switch_rings.exit_bound_rate_s),
                    event_mode="reversible",
                    n_shafts=5,
                    issue_dt_s=0.0125,
                    n_issues=2,
                    duration_s=0.025,
                )
                # D595 Finding #3: donor with d0 != s0 records initial_motor_states on bundle,
                # and replay without explicit initial_motor_states automatically restores d0!
                ext_calls.clear()
                r_don_dec = eng_w2b_conf.run_trajectories(
                    keys=k4, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                    world=WorldFieldParams.constant_bath(18.5), seconds=0.025,
                    precomputed_tapes=pre_conf4,
                    initial_ring_states=rings_var4,
                    initial_motor_states=dm_dec_4,
                    record_direction_tape=True,
                    tier="endpoint", record_events=False,
                )
                assert r_don_dec.direction_tape is not None
                assert r_don_dec.direction_tape.initial_motor_states is not None
                assert np.array_equal(r_don_dec.direction_tape.initial_motor_states, dm_dec_4)
                # Replay BOTH DirectionTapeBundle and Mapping to_dict() without initial_motor_states
                for dt_in_rep in (r_don_dec.direction_tape, r_don_dec.direction_tape.to_dict()):
                    ext_calls.clear()
                    r_rep_dec = eng_w2b_conf.run_trajectories(
                        keys=k4, signs=[0] * 4, policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
                        world=WorldFieldParams.constant_bath(18.5), seconds=0.025,
                        precomputed_tapes=pre_conf4,
                        direction_tape=dt_in_rep,
                        initial_ring_states=rings_var4,
                        record_direction_tape=True, decoupled_native_ring=True,
                        tier="endpoint", record_events=False,
                    )
                    assert len(ext_calls) == 1 and ext_calls[0]["motors_in"] == dm_dec_4.tolist()
                    assert r_rep_dec.direction_tape is not None
                    assert r_rep_dec.native_direction_tape is not None
                    assert np.array_equal(
                        r_rep_dec.direction_tape.initial_motor_states, dm_dec_4
                    )
                    assert np.array_equal(
                        r_rep_dec.native_direction_tape.initial_motor_states, dm_dec_4
                    )
                # Chunked (max_batch_chunk=2) & Multi-GPU (2 shards) replay preserve dm_dec_4
                ext_calls.clear()
                r_rep_chk = eng_w2b_conf.run_trajectories(
                    keys=k4, signs=[0] * 4, policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
                    world=WorldFieldParams.constant_bath(18.5), seconds=0.025,
                    precomputed_tapes=pre_conf4,
                    direction_tape=r_don_dec.direction_tape,
                    initial_ring_states=rings_var4,
                    record_direction_tape=True, decoupled_native_ring=True,
                    max_batch_chunk=2, tier="endpoint", record_events=False,
                )
                assert len(ext_calls) == 2
                assert ext_calls[0]["motors_in"] == dm_dec_4[:2].tolist()
                assert ext_calls[1]["motors_in"] == dm_dec_4[2:].tolist()
                assert r_rep_chk.direction_tape is not None
                assert np.array_equal(r_rep_chk.direction_tape.initial_motor_states, dm_dec_4)
                assert r_rep_chk.native_direction_tape is not None
                assert np.array_equal(
                    r_rep_chk.native_direction_tape.initial_motor_states, dm_dec_4
                )
                mg_conf = MultiGpuFusedEngine(
                    ir_conf_w2b, devices=[0, 0], allow_duplicate_devices=True, toolchain=fake_tc
                )
                try:
                    ext_calls.clear()
                    r_rep_mg = mg_conf.run_trajectories(
                        keys=k4, signs=[0] * 4, policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
                        world=WorldFieldParams.constant_bath(18.5), seconds=0.025,
                        precomputed_tapes=pre_conf4,
                        direction_tape=r_don_dec.direction_tape,
                        initial_ring_states=rings_var4,
                        record_direction_tape=True, decoupled_native_ring=True,
                        tier="endpoint", record_events=False,
                    )
                    assert len(ext_calls) == 2
                    by_key_dm = {int(k4[i]): dm_dec_4[i].tolist() for i in range(4)}
                    for ec_dm in ext_calls:
                        assert ec_dm["motors_in"] == [by_key_dm[int(kv)] for kv in ec_dm["keys"]]
                    assert r_rep_mg.direction_tape is not None
                    assert np.array_equal(r_rep_mg.direction_tape.initial_motor_states, dm_dec_4)
                    assert r_rep_mg.native_direction_tape is not None
                    assert np.array_equal(
                        r_rep_mg.native_direction_tape.initial_motor_states, dm_dec_4
                    )
                    # Contradictory explicit initial_motor_states refused upfront on Multi-GPU!
                    ext_calls.clear()
                    with pytest.raises(ValueError, match="disagrees"):
                        mg_conf.run_trajectories(
                            keys=k4, signs=[0] * 4,
                            policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
                            world=WorldFieldParams.constant_bath(18.5), seconds=0.025,
                            precomputed_tapes=pre_conf4,
                            direction_tape=r_don_dec.direction_tape,
                            initial_ring_states=rings_var4,
                            initial_motor_states=rings_var4,
                            tier="endpoint", record_events=False,
                        )
                    assert ext_calls == []
                finally:
                    mg_conf.close()
                # Mixed-batch synthesis: IMPOSED cells use tape d0; REVERSIBLE cells use s0!
                ext_calls.clear()
                eng_w2b_conf.run_trajectories(
                    keys=k4, signs=[0] * 4,
                    policies=[
                        PolicyMode.IMPOSED_DIRECTION_TAPE,
                        PolicyMode.REVERSIBLE_MARK_SWITCH,
                        PolicyMode.IMPOSED_DIRECTION_TAPE,
                        PolicyMode.REVERSIBLE_MARK_SWITCH,
                    ],
                    world=WorldFieldParams.constant_bath(18.5), seconds=0.025,
                    precomputed_tapes=pre_conf4,
                    direction_tape=r_don_dec.direction_tape,
                    initial_ring_states=rings_var4,
                    tier="endpoint", record_events=False,
                )
                exp_mixed_m = np.array(
                    [dm_dec_4[0], rings_var4[1], dm_dec_4[2], rings_var4[3]], dtype=np.int32
                )
                assert len(ext_calls) == 1 and ext_calls[0]["motors_in"] == exp_mixed_m.tolist()
                # Contradictory explicit initial_motor_states refused upfront (0 CUDA launches)
                ext_calls.clear()
                with pytest.raises(ValueError, match="disagrees"):
                    eng_w2b_conf.run_trajectories(
                        keys=k4, signs=[0] * 4, policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
                        world=WorldFieldParams.constant_bath(18.5), seconds=0.025,
                        precomputed_tapes=pre_conf4,
                        direction_tape=r_don_dec.direction_tape,
                        initial_ring_states=rings_var4,
                        initial_motor_states=rings_var4,
                        tier="endpoint", record_events=False,
                    )
                assert ext_calls == []
                # Matching explicit initial_motor_states succeeds
                eng_w2b_conf.run_trajectories(
                    keys=k4, signs=[0] * 4, policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
                    world=WorldFieldParams.constant_bath(18.5), seconds=0.025,
                    precomputed_tapes=pre_conf4,
                    direction_tape=r_don_dec.direction_tape,
                    initial_ring_states=rings_var4,
                    initial_motor_states=dm_dec_4,
                    tier="endpoint", record_events=False,
                )
                assert len(ext_calls) == 1 and ext_calls[0]["motors_in"] == dm_dec_4.tolist()
                # SwitchTableMode.DIRECTION (eng_w2b_full) fails closed if tape has d0 != s0!
                dt_dir_mismatch = replace(dt_w2b, initial_motor_states=dm_dec_4)
                ext_calls.clear()
                with pytest.raises(ValueError, match="SwitchTableMode.DIRECTION"):
                    eng_w2b_full.run_trajectories(
                        keys=k4, signs=[0] * 4, policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
                        world=WorldFieldParams.constant_bath(18.5), seconds=0.025,
                        precomputed_tapes=pre_w2b,
                        direction_tape=dt_dir_mismatch,
                        initial_ring_states=rings_var4,
                        tier="endpoint", record_events=False,
                    )
                assert ext_calls == []

                # Session recording & replay with d0 != s0 (+ mismatch refusal)
                sess_m_ext: list[list[list[int]] | None] = []
                orig_open_ext = dll_w2b.cells_cf_session_open_ext._fn
                orig_fin = dll_w2b.cells_cf_session_finish._fn
                orig_fin_ext = dll_w2b.cells_cf_session_finish_ext._fn

                def _cap_open_ext(*a):
                    ext_o = a[-1]._obj
                    sess_m_ext.append(
                        np.ctypeslib.as_array(ext_o.h_initial_motor_states, shape=(4, 5))
                        .copy()
                        .tolist()
                        if ext_o.h_initial_motor_states
                        else None
                    )
                    return orig_open_ext(*a)

                def _fin_mark_ok(h, *a):
                    rc_f = orig_fin(h, *a)
                    if a[35]:
                        np.ctypeslib.as_array(a[35], shape=(4,))[:] = 1
                    return rc_f

                def _fin_ext_mark_ok(h, *a):
                    rc_f = orig_fin_ext(h, *a)
                    if a[35]:
                        np.ctypeslib.as_array(a[35], shape=(4,))[:] = 1
                    return rc_f

                dll_w2b.cells_cf_session_open_ext._fn = _cap_open_ext
                dll_w2b.cells_cf_session_finish._fn = _fin_mark_ok
                dll_w2b.cells_cf_session_finish_ext._fn = _fin_ext_mark_ok
                try:
                    with eng_w2b_conf.open_session(
                        keys=k4, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                        world=WorldFieldParams.constant_bath(18.5), seconds=0.025,
                        precomputed_tapes=pre_conf4,
                        initial_ring_states=rings_var4,
                        initial_motor_states=dm_dec_4,
                        record_direction_tape=True,
                        tier="endpoint", record_events=False,
                    ) as s_dec_m:
                        assert sess_m_ext == [dm_dec_4.tolist()]
                        s_dec_m.step(None, n_frames=4)
                        r_s_don = s_dec_m.finish()
                    assert r_s_don.direction_tape is not None
                    assert np.array_equal(r_s_don.direction_tape.initial_motor_states, dm_dec_4)
                    # Session replay WITHOUT explicit initial_motor_states restores dm_dec_4!
                    sess_m_ext.clear()
                    with eng_w2b_conf.open_session(
                        keys=k4, signs=[0] * 4, policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
                        world=WorldFieldParams.constant_bath(18.5), seconds=0.025,
                        precomputed_tapes=pre_conf4,
                        direction_tape=r_s_don.direction_tape,
                        initial_ring_states=rings_var4,
                        record_direction_tape=True, decoupled_native_ring=True,
                        tier="endpoint", record_events=False,
                    ) as s_rep_m:
                        assert sess_m_ext == [dm_dec_4.tolist()]
                        s_rep_m.step(None, n_frames=4)
                        r_s_rep = s_rep_m.finish()
                    assert r_s_rep.direction_tape is not None
                    assert r_s_rep.native_direction_tape is not None
                    assert np.array_equal(r_s_rep.direction_tape.initial_motor_states, dm_dec_4)
                    assert np.array_equal(
                        r_s_rep.native_direction_tape.initial_motor_states, dm_dec_4
                    )
                    # Contradictory explicit initial_motor_states refused before session open!
                    sess_m_ext.clear()
                    with pytest.raises(ValueError, match="disagrees"):
                        eng_w2b_conf.open_session(
                            keys=k4, signs=[0] * 4,
                            policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
                            world=WorldFieldParams.constant_bath(18.5), seconds=0.025,
                            precomputed_tapes=pre_conf4,
                            direction_tape=r_s_don.direction_tape,
                            initial_ring_states=rings_var4,
                            initial_motor_states=rings_var4,
                            tier="endpoint", record_events=False,
                        )
                    assert sess_m_ext == []
                finally:
                    dll_w2b.cells_cf_session_open_ext._fn = orig_open_ext
                    dll_w2b.cells_cf_session_finish._fn = orig_fin
                    dll_w2b.cells_cf_session_finish_ext._fn = orig_fin_ext
            finally:
                eng_w2b_conf.close()
            assert np.array_equal(r_mg.final_view, r_chk.final_view)
            assert np.array_equal(r_mg.final_x, r_chk.final_x)
            assert np.array_equal(r_mg.final_delta, r_chk.final_delta)
            assert np.array_equal(r_mg.exch_bath_uM, r_chk.exch_bath_uM)
            assert np.array_equal(r_mg.final_native_ring_states, r_chk.final_native_ring_states)
            assert r_mg.direction_tape is not None and r_mg.native_direction_tape is not None
            assert np.array_equal(r_mg.direction_tape.initial_motor_states, rings_var4)
            assert np.array_equal(r_mg.native_direction_tape.initial_motor_states, rings_var4)
            for bi in range(4):
                assert np.array_equal(
                    r_mg.native_direction_tape.tapes[bi], r_chk.native_direction_tape.tapes[bi]
                )
            assert np.array_equal(r_mg.sample_view, r_chk.sample_view)
            assert np.array_equal(r_mg.sample_x, r_chk.sample_x)
            assert np.array_equal(r_mg.sample_rings, r_chk.sample_rings)
            assert np.array_equal(r_mg.sample_copies, r_chk.sample_copies)
            assert np.array_equal(r_mg.sample_tangent, r_chk.sample_tangent)
            assert np.array_equal(r_mg.sample_pivot_shape, r_chk.sample_pivot_shape)
        finally:
            mg_w2b.close()
        eng_w2b_base.close()
        eng_w2b_rigid.close()
        eng_w2b_full.close()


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
    assert eng_fma.device_info.max_optin_smem_bytes > 0
    assert eng_fma.auto_warp_max_batch == compute_auto_warp_max_batch(eng_fma.device_info.sm_count)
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

    # Finding 3 GPU rate check: cycle saturation responds accurately at low vs high substrate
    g_sat_uM = np.array([1.0, 100.0], dtype=np.float64)
    x_sat = np.repeat(ir.signal0[None, :], 2, axis=0)
    d_sat = np.zeros((2, ir.n_pools), dtype=np.float64)
    dir_sat = np.zeros((2, 5), dtype=np.float64)
    noise_sat = np.zeros(2, dtype=np.float64)
    for kmode in ("thread", "warp"):
        _, rates_sat, _, st_sat, _ = eng_nofma.eval_rhs(
            x_sat, d_sat, g_sat_uM, dir_sat, noise_sat, kernel_mode=kmode
        )
        assert np.all(st_sat == 0)
        cyc_rates = rates_sat[:, ir.n_reactions :]
        for row_i, guM in enumerate(g_sat_uM):
            g_mM = float(guM) * 0.001
            lg = math.log(g_mM / float(ir.outside[ir.pool_roles.field_pool]))
            for k_c in range(ir.n_cycles):
                aff = float(ir.drive0[k_c]) + float(
                    ir.outside_nu[k_c, ir.pool_roles.field_pool]
                ) * lg
                sat_expected = 1.0
                for sid, km_v in ir.cycles[k_c].saturation:
                    if sid < ir.n_pools:
                        c_val = float(ir.free_kinetic0[sid])
                    elif sid == ir.pool_roles.field_pool + ir.n_pools:
                        c_val = g_mM
                    else:
                        c_val = float(ir.outside[sid - ir.n_pools])
                    sat_expected *= c_val / (c_val + km_v)
                r_expected = (
                    -float(ir.capacity[k_c])
                    * float(ir.outside_activity[k_c])
                    * sat_expected
                    * math.expm1(aff / float(ir.share[k_c]))
                )
                assert abs(float(cyc_rates[row_i, k_c]) - r_expected) < 1e-13
        # Cycle 2 (substrate_import, Km=0.01 mM): ratio of (rate / unsaturated_rate) is ~10x
        # between 1 uM (sat=1/11) and 100 uM (sat=10/11), proving saturation is active on GPU!
        lg_lo = math.log(0.001 / float(ir.outside[ir.pool_roles.field_pool]))
        lg_hi = math.log(0.100 / float(ir.outside[ir.pool_roles.field_pool]))
        nosat_lo = -float(ir.capacity[2]) * math.expm1(
            (float(ir.drive0[2]) + float(ir.outside_nu[2, ir.pool_roles.field_pool]) * lg_lo)
            / float(ir.share[2])
        )
        nosat_hi = -float(ir.capacity[2]) * math.expm1(
            (float(ir.drive0[2]) + float(ir.outside_nu[2, ir.pool_roles.field_pool]) * lg_hi)
            / float(ir.share[2])
        )
        assert cyc_rates[0, 2] / nosat_lo == pytest.approx(0.001 / 0.011, rel=1e-12)
        assert cyc_rates[1, 2] / nosat_hi == pytest.approx(0.100 / 0.110, rel=1e-12)

    # 2. On-GPU Philox-4x32-10 tape parity against pure CPU Philox reference
    tape_spec = PhiloxTapeSpec(bound_rate_s=12.0, noise_sigma=0.04, noise_tau_s=0.1)
    keys = [1001, 2002, 3003, 4004]
    cpu_tapes4 = generate_tapes_philox_cpu(keys, seconds=0.5, spec=tape_spec)
    gpu_tapes4 = eng_fma.generate_tapes_gpu(keys, seconds=0.5, tape_spec=tape_spec)
    assert isinstance(cpu_tapes4, PrecomputedTapes) and cpu_tapes4["bound_rate_s"] == 12.0
    assert isinstance(gpu_tapes4, PrecomputedTapes) and gpu_tapes4["bound_rate_s"] == 12.0
    h_cpu, m_cpu, k_cpu, n_cpu = cpu_tapes4
    h_gpu, m_gpu, k_gpu, n_gpu, _ = gpu_tapes4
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
    # Finding 2b live L4: calibrate_chebyshev_tables with distinct rank-2 seed_x/seed_delta
    # matches calibrating each cell individually to 0-ULP (both fresh and partial flat_donors)
    sx_c_gpu = np.repeat(ir.signal0[None, :], 2, axis=0)
    sx_c_gpu[0, 0] *= 1.08
    sx_c_gpu[1, 0] *= 0.92
    sd_c_gpu = np.repeat(ir.start_delta[None, :], 2, axis=0)
    sd_c_gpu[0, 0] += 0.02
    sd_c_gpu[1, 0] -= 0.015
    t_r2_all, _ = eng_fma.calibrate_chebyshev_tables(
        keys[:2], seconds=0.05, seed_x=sx_c_gpu, seed_delta=sd_c_gpu,
        tape_spec=tape_spec, kernel_mode="warp",
    )
    t_s0, c_s0 = eng_fma.calibrate_chebyshev_tables(
        [keys[0]], seconds=0.05, seed_x=sx_c_gpu[0], seed_delta=sd_c_gpu[0],
        tape_spec=tape_spec, kernel_mode="warp",
    )
    t_s1, _ = eng_fma.calibrate_chebyshev_tables(
        [keys[1]], seconds=0.05, seed_x=sx_c_gpu[1], seed_delta=sd_c_gpu[1],
        tape_spec=tape_spec, kernel_mode="warp",
    )
    assert np.array_equal(t_r2_all[0].data, t_s0[0].data)
    assert np.array_equal(t_r2_all[1].data, t_s1[0].data)
    t_r2_part, _ = eng_fma.calibrate_chebyshev_tables(
        keys[:2], seconds=0.05, seed_x=sx_c_gpu, seed_delta=sd_c_gpu,
        flat_donors={keys[0]: c_s0.metadata["donor_proposed"][keys[0]]},
        tape_spec=tape_spec, kernel_mode="warp",
    )
    assert np.array_equal(t_r2_part[0].data, t_s0[0].data)
    assert np.array_equal(t_r2_part[1].data, t_s1[0].data)

    # 4. Full trajectory verification: all 4 policies, thread vs warp, exact_log vs fast_log,
    #    fmad=True vs fmad=False, CUDA Graph multi-node vs direct stream
    world_slope = WorldFieldParams.logistic_slope(offset=0.0, scale=1.0, base=18.5)
    world_plume = WorldFieldParams.gaussian_plume(sigma=64.0, diff=2.0, velocity=5.0, amp=1200.0)
    tapes4 = gpu_tapes4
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

        # Tier storage/metadata invariants (Other #3: command schedules skipped outside forensic!)
        assert r_ep.final_extents is None and r_ep.frames_view is None and r_ep.frames_low is None
        assert r_ep.proposed is None and r_ep.applied is None
        assert r_ep.metadata["record_command_schedules"] is False
        assert "final_extents" in r_ep.metadata["unmeasured_fields"]
        assert (
            r_st.final_extents is not None
            and r_st.frames_view is None
            and r_st.frames_low is None
            and r_st.proposed is None
            and r_st.applied is None
        )
        assert r_st.metadata["unmeasured_fields"] == ()
        assert r_st.metadata["auto_warp_max_batch"] == eng_fma.auto_warp_max_batch
        assert r_vz.viz_frames is not None and r_vz.viz_times_s is not None
        assert r_vz.proposed is None and r_vz.applied is None
        assert r_fr.proposed is not None and r_fr.applied is not None
        assert r_fr.proposed.shape == (4, 41, 5) and r_fr.applied.shape == (4, 41, 5)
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
        precomputed_tapes=tapes4.select(hero_idx),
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
    tapes8 = PrecomputedTapes.concat([tapes4, tapes4])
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

    # 8. Finding 3 GPU regression checks: constant bath exposure & motor proposal-rate invariance
    # 8a-env: Constant bath 7.0 uM runs at EXACT 7.0 uM at launch and every exchange across signs
    w_const7 = WorldFieldParams.constant_bath(7.0)
    for kmode in ("thread", "warp"):
        r_c7 = eng_fma.run_trajectories(
            keys=keys[:3],
            signs=[-1, 0, 1],
            policies=[PolicyMode.CLOSED_LOOP] * 3,
            world=w_const7,
            seconds=0.5,
            tier="forensic",
            kernel_mode=kmode,
        )
        assert r_c7.frames_view is not None
        assert np.allclose(r_c7.frames_view[:, :, VIEW_ROW["held_uM"]], 7.0, rtol=0.0, atol=1e-14)
        assert np.allclose(r_c7.final_view[:, VIEW_ROW["held_uM"]], 7.0, rtol=0.0, atol=1e-14)
        assert np.allclose(
            r_c7.final_view[:, VIEW_ROW["exposure_uM_s"]] / 0.5, 7.0, rtol=0.0, atol=1e-12
        )
    # Contradictory bath override on constant_bath(7.0) fails closed
    with pytest.raises(ValueError, match="Contradictory bath_uM"):
        eng_fma.run_trajectories(
            keys=keys[:2],
            signs=[0, 1],
            policies=[PolicyMode.CLOSED_LOOP] * 2,
            world=w_const7,
            bath_uM=18.5,
            seconds=0.5,
        )

    # 8b-motor: Free-shaft switching entry rate invariant across 12/s vs 24/s proposal bounds
    keys_m = list(range(2000, 2032))
    sec_m = 2.0
    n_iss_m = int(round(sec_m / 0.0125))
    imp_m = np.full((len(keys_m), n_iss_m + 1, 5), 1.2, dtype=np.float64)
    implied_rates: dict[float, float] = {}
    acc_fracs: dict[float, float] = {}
    for br in (12.0, 24.0):
        rm = eng_fma.run_trajectories(
            keys=keys_m,
            signs=[0] * len(keys_m),
            policies=[PolicyMode.IMPOSED_SCHEDULE] * len(keys_m),
            world=WorldFieldParams.constant_bath(18.5),
            seconds=sec_m,
            imposed=imp_m,
            tape_spec=PhiloxTapeSpec(bound_rate_s=br),
            record_events=True,
            kernel_mode="thread",
        )
        assert rm.events is not None
        assert rm.metadata["proposal_bound_rate_s"] == pytest.approx(br)
        free_props = 0
        free_accepts = 0
        for ev in rm.events:
            pos = ev[:, EVENT_COL["token"]] > 0
            if np.any(pos):
                assert np.allclose(
                    ev[pos, EVENT_COL["threshold"]],
                    ev[pos, EVENT_COL["draw"]] * br,
                    rtol=0.0,
                    atol=1e-14,
                )
            pos_free = pos & (ev[:, EVENT_COL["free"]] == 1.0)
            if np.any(pos_free):
                exp_sw = ev[pos_free, EVENT_COL["draw"]] < (ev[pos_free, EVENT_COL["applied"]] / br)
                assert np.array_equal(ev[pos_free, EVENT_COL["switch"]] == 1.0, exp_sw)
            free_props += int(np.sum(pos_free))
            free_accepts += int(np.sum(pos_free & (ev[:, EVENT_COL["switch"]] == 1.0)))
        acc_fracs[br] = free_accepts / free_props
        implied_rates[br] = br * acc_fracs[br]
    # Acceptance fraction halves (10% -> 5%) while implied entry rate remains ~1.2/s!
    assert abs(acc_fracs[12.0] - 0.10) < 0.02
    assert abs(acc_fracs[24.0] - 0.05) < 0.015
    assert abs(implied_rates[12.0] - 1.2) < 0.2
    assert abs(implied_rates[24.0] - 1.2) < 0.2
    assert abs(implied_rates[24.0] - implied_rates[12.0]) < 0.25

    # 8c-finding4: Tagged 24/s precomputed tapes replay bit-for-bit WITHOUT repeating tape_spec;
    # untagged replay and contradictory bounds both fail closed!
    spec24 = PhiloxTapeSpec(bound_rate_s=24.0)
    ref_direct24 = eng_fma.run_trajectories(
        keys=keys_m,
        signs=[0] * len(keys_m),
        policies=[PolicyMode.IMPOSED_SCHEDULE] * len(keys_m),
        world=WorldFieldParams.constant_bath(18.5),
        seconds=sec_m,
        imposed=imp_m,
        tape_spec=spec24,
        record_events=True,
        kernel_mode="thread",
    )
    tapes24_gpu = eng_fma.generate_tapes_gpu(keys_m, seconds=sec_m, tape_spec=spec24)
    assert tapes24_gpu["bound_rate_s"] == 24.0
    for tagged_input in (tapes24_gpu, dict(tapes24_gpu)):
        rep24 = eng_fma.run_trajectories(
            keys=keys_m,
            signs=[0] * len(keys_m),
            policies=[PolicyMode.IMPOSED_SCHEDULE] * len(keys_m),
            world=WorldFieldParams.constant_bath(18.5),
            seconds=sec_m,
            imposed=imp_m,
            precomputed_tapes=tagged_input,
            record_events=True,
            kernel_mode="thread",
        )
        assert rep24.metadata["proposal_bound_rate_s"] == 24.0
        assert np.array_equal(rep24.final_view, ref_direct24.final_view)
        assert np.array_equal(rep24.final_x, ref_direct24.final_x)
        assert rep24.events is not None and ref_direct24.events is not None
        for ev_r, ev_d in zip(rep24.events, ref_direct24.events, strict=True):
            assert np.array_equal(ev_r[:, EVENT_COL["switch"]], ev_d[:, EVENT_COL["switch"]])
            assert np.array_equal(ev_r[:, EVENT_COL["threshold"]], ev_d[:, EVENT_COL["threshold"]])
    rep24_multi = multi4.run_trajectories(
        keys=keys_m,
        signs=[0] * len(keys_m),
        policies=[PolicyMode.IMPOSED_SCHEDULE] * len(keys_m),
        world=WorldFieldParams.constant_bath(18.5),
        seconds=sec_m,
        imposed=imp_m,
        precomputed_tapes=tapes24_gpu,
        record_events=True,
        kernel_mode="thread",
    )
    assert rep24_multi.metadata["proposal_bound_rate_s"] == 24.0
    assert np.array_equal(rep24_multi.final_view, ref_direct24.final_view)
    assert rep24_multi.events is not None and ref_direct24.events is not None
    for ev_r, ev_d in zip(rep24_multi.events, ref_direct24.events, strict=True):
        assert np.array_equal(ev_r[:, EVENT_COL["switch"]], ev_d[:, EVENT_COL["switch"]])

    # Untagged precomputed tapes without explicit proposal_bound_rate_s / tape_spec fail closed
    untagged24_tuple = (
        tapes24_gpu[0],
        tapes24_gpu[1],
        tapes24_gpu[2],
        tapes24_gpu[3],
    )
    untagged24_dict = {
        "headings": tapes24_gpu[0],
        "marks": tapes24_gpu[1],
        "kicks": tapes24_gpu[2],
        "noise": tapes24_gpu[3],
    }
    for bad_untagged in (untagged24_tuple, untagged24_dict):
        with pytest.raises(ValueError, match="untagged precomputed"):
            eng_fma.run_trajectories(
                keys=keys_m,
                signs=[0] * len(keys_m),
                policies=[PolicyMode.IMPOSED_SCHEDULE] * len(keys_m),
                world=WorldFieldParams.constant_bath(18.5),
                seconds=sec_m,
                imposed=imp_m,
                precomputed_tapes=bad_untagged,
                record_events=True,
            )
    with pytest.raises(ValueError, match="untagged precomputed"):
        multi4.run_trajectories(
            keys=keys_m,
            signs=[0] * len(keys_m),
            policies=[PolicyMode.IMPOSED_SCHEDULE] * len(keys_m),
            world=WorldFieldParams.constant_bath(18.5),
            seconds=sec_m,
            imposed=imp_m,
            precomputed_tapes=untagged24_tuple,
            record_events=True,
        )
    # Contradictory tagged bound_rate_s=24.0 vs proposal_bound_rate_s=12.0 fails closed
    with pytest.raises(ValueError, match="Contradictory"):
        eng_fma.run_trajectories(
            keys=keys_m,
            signs=[0] * len(keys_m),
            policies=[PolicyMode.IMPOSED_SCHEDULE] * len(keys_m),
            world=WorldFieldParams.constant_bath(18.5),
            seconds=sec_m,
            imposed=imp_m,
            precomputed_tapes=tapes24_gpu,
            proposal_bound_rate_s=12.0,
        )
    with pytest.raises(ValueError, match="Contradictory"):
        multi4.run_trajectories(
            keys=keys_m,
            signs=[0] * len(keys_m),
            policies=[PolicyMode.IMPOSED_SCHEDULE] * len(keys_m),
            world=WorldFieldParams.constant_bath(18.5),
            seconds=sec_m,
            imposed=imp_m,
            precomputed_tapes=tapes24_gpu,
            proposal_bound_rate_s=12.0,
        )

    # 8d-boundary: exact command == 12.0 against default base_entry/bias succeeds with 0 error-22
    imp_exact12 = np.full((4, 41, 5), 12.0, dtype=np.float64)
    for kmode in ("thread", "warp"):
        r_b12 = eng_fma.run_trajectories(
            keys=keys,
            signs=[0] * 4,
            policies=[PolicyMode.IMPOSED_SCHEDULE] * 4,
            world=WorldFieldParams.constant_bath(18.5),
            seconds=0.5,
            imposed=imp_exact12,
            record_events=True,
            kernel_mode=kmode,
        )
        assert np.all(r_b12.err_codes == 0)
        assert r_b12.metadata["proposal_bound_rate_s"] == 12.0
        assert r_b12.events is not None
        pos_free_cnt = 0
        for ev in r_b12.events:
            pf = (ev[:, EVENT_COL["token"]] > 0) & (ev[:, EVENT_COL["free"]] == 1.0)
            pos_free_cnt += int(np.sum(pf))
            assert np.all(ev[pf, EVENT_COL["switch"]] == 1.0)
        assert pos_free_cnt > 0
    # 1 ULP above 12.0 fails on host; device guard still returns error 22 on command > bound
    with pytest.raises(ValueError, match="exceeds proposal_bound_rate_s"):
        eng_fma.run_trajectories(
            keys=keys,
            signs=[0] * 4,
            policies=[PolicyMode.IMPOSED_SCHEDULE] * 4,
            world=WorldFieldParams.constant_bath(18.5),
            seconds=0.5,
            imposed=np.full((4, 41, 5), np.nextafter(12.0, math.inf), dtype=np.float64),
            record_events=True,
        )
    import cells.execution.cuda_fused.engine as _cuda_engine_mod

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            _cuda_engine_mod,
            "resolve_proposal_bound_rate",
            lambda *args, **kwargs: ir.motor.base_entry / ir.motor.bias,
        )
        for kmode in ("thread", "warp"):
            with pytest.raises(CudaExecutionError, match="22"):
                eng_fma.run_trajectories(
                    keys=keys,
                    signs=[0] * 4,
                    policies=[PolicyMode.IMPOSED_SCHEDULE] * 4,
                    world=WorldFieldParams.constant_bath(18.5),
                    seconds=0.5,
                    imposed=imp_exact12,
                    record_events=False,
                    kernel_mode=kmode,
                )

    # 8e-numlim3: steep logistic gradient (offset=-64/+64, scale=0.001) runs cleanly on host + GPU
    for off_v, exp_edge in ((-64.0, 5.0), (64.0, 32.0)):
        w_steep = WorldFieldParams.logistic_slope(offset=off_v, scale=0.001, base=18.5, floor=5.0)
        for kmode in ("thread", "warp"):
            r_st = eng_fma.run_trajectories(
                keys=keys[:3],
                signs=[-1, 0, 1],
                policies=[PolicyMode.CLOSED_LOOP] * 3,
                world=w_steep,
                seconds=0.125,
                tier="forensic",
                kernel_mode=kmode,
            )
            assert np.all(r_st.err_codes == 0)
            assert r_st.frames_view is not None
            assert np.all(np.isfinite(r_st.frames_view))
            assert np.allclose(
                r_st.frames_view[:, 0, VIEW_ROW["held_uM"]],
                [exp_edge, 18.5, exp_edge],
                rtol=0.0,
                atol=1e-14,
            )
            assert np.allclose(
                r_st.final_view[:, VIEW_ROW["held_uM"]],
                [exp_edge, 18.5, exp_edge],
                rtol=0.0,
                atol=1e-14,
            )

    # 9. GPU Fail-closed refusal checks
    # 9a. GPU Chebyshev OOB query fails closed with error code 21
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
    # 9b. GPU Philox max_marks_per_shaft overflow fails closed (both tape gen & direct run)
    tiny_spec = PhiloxTapeSpec(bound_rate_s=50.0, max_marks_per_shaft=5)
    with pytest.raises(ValueError, match="max_marks_per_shaft"):
        eng_fma.generate_tapes_gpu(keys[:1], seconds=5.0, tape_spec=tiny_spec)
    with pytest.raises(ValueError, match="max_marks_per_shaft"):
        eng_fma.run_trajectories(
            keys=keys[:1], signs=[0], policies=[PolicyMode.CLOSED_LOOP],
            seconds=5.0, tape_spec=tiny_spec, record_events=False,
        )
    # 9c. Pre-launch shape & clock & spec validation refusals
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
    with pytest.raises(ValueError, match="below the graph motor command ceiling"):
        eng_fma.run_trajectories(
            keys=keys[:1], signs=[0], policies=[PolicyMode.CLOSED_LOOP],
            seconds=0.5, tape_spec=PhiloxTapeSpec(bound_rate_s=6.0),
        )
    with pytest.raises(CudaExecutionError):
        MultiGpuFusedEngine(ir, devices=(99,), cache_dir=cache)


@pytest.mark.skipif(
    not _has_cuda_l4(),
    reason="Requires CUDA toolkit + NVIDIA GPU",
)
def test_cuda_l4_hooks_a_b_c_parity(tmp_path: Path) -> None:
    cache = tmp_path / "cuda_hooks_cache"
    base = build_minimal_swimmer_ir(name="hooks_base_sites", include_site_classes=True)
    base_no_sites = build_minimal_swimmer_ir(name="hooks_base_nosites", include_site_classes=False)
    world_const = WorldFieldParams.constant_bath(18.5)
    keys = [101, 202, 303, 404]

    # 1. Hook A: 10,000-point probe parity + eval_rhs + trajectory + OOB err=24
    ir_a = _make_hook_a_ir(
        base_no_sites,
        bins=4,
        degree=3,
        domain_min=0.0,
        bin_step=0.25,
        fallback_mode=int(CoupledActivityFallbackMode.FAIL_CLOSED),
        ion_mode=int(IonReadoutMode.SPLIT_BOUND_FRACTION),
        elec_weight=0.7,
        bound_weight=-0.3,
    )
    with FusedCudaEngine(ir_a, default_world=world_const, fmad=True, cache_dir=cache) as eng_a:
        assert ir_a.coupled_activity_lut is not None
        rng = np.random.default_rng(17)
        pts = rng.uniform(0.01, 0.99, size=(10_000, 3))
        gpu_a, st_a = eng_a.probe_coupled_lut(pts)
        assert np.all(st_a == 0)
        cpu_a = np.array([eval_coupled_activity_lut(p, ir_a.coupled_activity_lut) for p in pts])
        assert np.max(np.abs(gpu_a - cpu_a)) < 1e-13

        # Out-of-domain query fails closed with ERR_LUT_OUT_OF_DOMAIN = 24
        oob = np.array([[-0.05, 0.5, 0.5], [0.5, 1.05, 0.5]], dtype=np.float64)
        _, st_oob = eng_a.probe_coupled_lut(oob)
        assert np.all(st_oob == ERR_LUT_OUT_OF_DOMAIN)

        # eval_rhs thread vs warp parity with Hook A active
        x_rhs = np.tile(ir_a.signal0[None, :], (4, 1))
        d_rhs = np.tile(ir_a.start_delta[None, :], (4, 1))
        dir_rhs = np.zeros((4, ir_a.n_shafts), dtype=np.float64)
        noise_rhs = np.zeros(4, dtype=np.float64)
        drv_th, rts_th, ext_th, st_th, _ = eng_a.eval_rhs(
            x_rhs, d_rhs, np.full(4, 18.5), dir_rhs, noise_rhs, kernel_mode="thread"
        )
        drv_wp, rts_wp, ext_wp, st_wp, _ = eng_a.eval_rhs(
            x_rhs, d_rhs, np.full(4, 18.5), dir_rhs, noise_rhs, kernel_mode="warp"
        )
        assert np.all(st_th == 0) and np.all(st_wp == 0)
        assert np.allclose(drv_th, drv_wp, rtol=1e-13, atol=1e-14)
        assert np.allclose(rts_th, rts_wp, rtol=1e-13, atol=1e-14)
        assert np.allclose(ext_th, ext_wp, rtol=1e-13, atol=1e-14)

        for kmode in ("thread", "warp"):
            ra = eng_a.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=world_const, seconds=0.125, tier="study", kernel_mode=kmode,
            )
            aud_a = ir_a.audit_batch(
                ir_a.signal0, ir_a.start_delta, ra.final_view, ra.final_delta,
                ra.final_x, ra.final_extents, final_cycles=ra.final_cycles,
                mode="study", view_row=VIEW_ROW,
            )
            assert aud_a.passed and aud_a.max_world_pJ < 1e-14

    # 2. Hook B: 32-mask probe parity + rigid/viscoelastic trajectories + SO(3) + @3 pose + closure
    for visco in (False, True):
        ir_b = _make_hook_b_ir(base, viscoelastic=visco)
        assert ir_b.stokes_pivot is not None
        with FusedCudaEngine(ir_b, default_world=world_const, fmad=True, cache_dir=cache) as eng_b:
            masks = np.arange(32, dtype=np.int32)
            drv = np.full(32, 6.0, dtype=np.float64)
            free_h = np.full(32, 1e-4, dtype=np.float64)
            sh = np.tile(np.array([[0.02, -0.01]]), (32, 1)) if visco else np.zeros((32, 2))
            fields, st_b = eng_b.probe_stokes_pivot(masks, drv, free_h, sh)
            assert np.all(st_b == 0)
            for m in range(32):
                act_m = [(m >> s) & 1 for s in range(5)]
                ref_pt = solve_stokes_pivot(
                    ir_b.stokes_pivot,
                    act_m,
                    sum(act_m),
                    drv=6.0,
                    h_free_mM=1e-4,
                    shape=sh[m],
                    attempt_s=ir_b.motor.attempt_s,
                    intermediate=ir_b.motor.intermediate,
                    pause_factor=ir_b.motor.pause_factor,
                    angle=ir_b.motor.angle,
                    ions=ir_b.capacitor.ions,
                    kb_pJ=ir_b.capacitor.kb_pJ,
                )
                assert np.allclose(fields["j"][m], ref_pt.j, rtol=1e-12, atol=1e-13)
                assert fields["speed"][m] == pytest.approx(ref_pt.speed, rel=1e-12, abs=1e-13)
                assert fields["delivered_work_pJ_s"][m] == pytest.approx(
                    ref_pt.delivered_work_pJ_s, rel=1e-12, abs=1e-13
                )

            rb_th = eng_b.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=world_const, seconds=0.125, tier="viz", base_tier="study",
                viz_stride=4,
                viz_channels=(
                    "x", "hx", "hy", "hz", "tx", "ty", "tz",
                    "pivot_shape0", "pivot_shape1", "elastic_storage_pJ", "hinge_heat_pJ",
                    "rotor_phase0", "body_roll",
                ),
                accumulate_rotor_phases=True,
                kernel_mode="thread",
            )
            rb_wp = eng_b.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=world_const, seconds=0.125, tier="study", kernel_mode="warp",
            )
            assert rb_th.final_pivot_aux is not None and rb_wp.final_pivot_aux is not None
            assert rb_th.final_rotor_phases is not None
            assert np.all(np.isfinite(rb_th.final_rotor_phases))
            assert np.allclose(rb_th.final_view, rb_wp.final_view, rtol=1e-12, atol=1e-12)
            # SO(3) orthonormality + @3 quaternion extraction
            for b_i in range(4):
                hv = rb_th.final_view[b_i, VIEW_ROW["hx"] : VIEW_ROW["hz"] + 1]
                tv = rb_th.final_view[b_i, VIEW_ROW["tx"] : VIEW_ROW["tz"] + 1]
                assert abs(np.linalg.norm(hv) - 1.0) < 1e-14
                assert abs(np.linalg.norm(tv) - 1.0) < 1e-14
                assert abs(float(np.dot(hv, tv))) < 1e-14
                q_xyzw = quaternions_from_heading_tangent(hv[None, :], tv[None, :])[0]
                assert abs(np.linalg.norm(q_xyzw) - 1.0) < 1e-14
            aud_b = ir_b.audit_batch(
                ir_b.signal0, ir_b.start_delta, rb_th.final_view, rb_th.final_delta,
                rb_th.final_x, rb_th.final_extents, final_cycles=rb_th.final_cycles,
                mode="study", view_row=VIEW_ROW,
                hinge_heat_pJ=rb_th.final_hinge_heat_pJ,
                elastic_storage_pJ=rb_th.final_elastic_storage_pJ,
            )
            assert aud_b.passed
            assert aud_b.max_world_pJ < 1e-14
            assert aud_b.max_mechanical_work_pJ is not None and aud_b.max_mechanical_work_pJ < 1e-13

    # 3. Hook C: thread vs warp exact jump-sequence parity + study audit < 1e-14 pJ + overflow flag
    ir_c = _make_hook_c_ir(base)
    with FusedCudaEngine(ir_c, default_world=world_const, fmad=True, cache_dir=cache) as eng_c:
        rc_th = eng_c.run_trajectories(
            keys=keys, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
            world=world_const, seconds=0.125, tier="study", kernel_mode="thread",
            max_jump_log=256,
        )
        rc_wp = eng_c.run_trajectories(
            keys=keys, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
            world=world_const, seconds=0.125, tier="study", kernel_mode="warp",
            max_jump_log=256,
        )
        assert rc_th.final_jump_stats is not None and rc_wp.final_jump_stats is not None
        assert rc_th.jump_logs is not None and rc_wp.jump_logs is not None
        assert np.array_equal(rc_th.final_jump_stats[:, 2], rc_wp.final_jump_stats[:, 2])
        for lt, lw in zip(rc_th.jump_logs, rc_wp.jump_logs, strict=True):
            assert lt.shape == lw.shape
            if lt.shape[0] > 0:
                assert np.array_equal(lt[:, 1], lw[:, 1])
        aud_c = ir_c.audit_batch(
            ir_c.signal0, ir_c.start_delta, rc_th.final_view, rc_th.final_delta,
            rc_th.final_x, rc_th.final_extents, final_cycles=rc_th.final_cycles,
            mode="study", view_row=VIEW_ROW,
            final_jump_copies=rc_th.final_jump_copies,
        )
        assert aud_c.passed and aud_c.max_world_pJ < 1e-14 and aud_c.max_jump_copy_err == 0
        fault_c = ir_c.verify_planted_fault(
            ir_c.signal0, ir_c.start_delta, rc_th.final_view, rc_th.final_delta,
            rc_th.final_x, rc_th.final_extents, final_cycles=rc_th.final_cycles,
            view_row=VIEW_ROW,
            final_jump_copies=rc_th.final_jump_copies,
        )
        assert not fault_c.passed

    # 4. Combined Hooks A + B + C simultaneously (site-pair replacement + LUT + visco pivot)
    ir_abc = _make_hook_c_ir(_make_hook_b_ir(_make_hook_a_ir(base), viscoelastic=True))
    with FusedCudaEngine(ir_abc, default_world=world_const, fmad=True, cache_dir=cache) as eng_abc:
        for kmode in ("thread", "warp"):
            r_abc = eng_abc.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=world_const, seconds=0.125, tier="study", kernel_mode=kmode,
                max_jump_log=64,
            )
            aud_abc = ir_abc.audit_batch(
                ir_abc.signal0, ir_abc.start_delta, r_abc.final_view, r_abc.final_delta,
                r_abc.final_x, r_abc.final_extents, final_cycles=r_abc.final_cycles,
                mode="study", view_row=VIEW_ROW,
                hinge_heat_pJ=r_abc.final_hinge_heat_pJ,
                elastic_storage_pJ=r_abc.final_elastic_storage_pJ,
                final_jump_copies=r_abc.final_jump_copies,
            )
            assert aud_abc.passed and aud_abc.max_jump_copy_err == 0
            assert aud_abc.max_world_pJ < 1e-14
            assert aud_abc.max_mechanical_work_pJ is not None
            assert aud_abc.max_mechanical_work_pJ < 1e-13


@pytest.mark.skipif(
    not _has_cuda_l4(),
    reason="Requires CUDA toolkit + NVIDIA GPU",
)
def test_cuda_l4_hook_d_parity(tmp_path: Path) -> None:
    cache = tmp_path / "cuda_hook_d_cache"
    base = build_minimal_swimmer_ir(name="hook_d_base", include_site_classes=True)
    world_const = WorldFieldParams.constant_bath(18.5)
    keys = [101, 202, 303, 404, 505, 606, 707, 808]

    # 1. GPU StreamingRefreshQueue bit-exact 10,000-event parity across 20 streams + switch probe
    ir_d = _make_hook_d_ir(base, max_ring_sites=56, refresh_streams_per_shaft=4)
    assert ir_d.switch_rings is not None
    with FusedCudaEngine(ir_d, default_world=world_const, fmad=True, cache_dir=cache) as eng_d:
        n_ev = 10_000
        key64 = 0x123456789ABCDEF0
        salt = 0x517CC1B727220A95
        gt, gs, gd, go, gst = eng_d.probe_refresh_queue(n_ev, key64, salt=salt)
        assert gst == 0
        q_cpu = StreamingRefreshQueueCpu(
            key64=key64,
            n_shafts=ir_d.n_shafts,
            streams_per_shaft=ir_d.switch_rings.refresh_streams_per_shaft,
            refresh_rates_s=ir_d.switch_rings.refresh_rates_s,
            channel_base=ir_d.switch_rings.refresh_prng_channel_base,
            salt=salt,
        )
        ct_arr = np.empty(n_ev, dtype=np.float64)
        cs_arr = np.empty(n_ev, dtype=np.int32)
        cd_arr = np.empty(n_ev, dtype=np.float64)
        co_arr = np.empty(n_ev, dtype=np.uint32)
        for i in range(n_ev):
            ct_arr[i], cs_arr[i], cd_arr[i], co_arr[i] = q_cpu.pop_next()
        assert np.allclose(gt, ct_arr, rtol=1e-15, atol=1e-13)
        assert int(np.max(np.abs(gt.view(np.int64) - ct_arr.view(np.int64)))) <= 2
        assert np.array_equal(gs, cs_arr)
        assert np.array_equal(gd, cd_arr)
        assert np.array_equal(go, co_arr)

        # Direct probe_switch_rings parity vs CPU
        rng = np.random.default_rng(42)
        n_q = 256
        q_sh = rng.integers(0, 5, size=n_q, dtype=np.int32)
        q_ns = rng.integers(0, 57, size=n_q, dtype=np.int32)
        q_st = rng.integers(0, 2, size=n_q, dtype=np.int32)
        q_tk = np.where(rng.integers(0, 2, size=n_q) == 0, 1, -1).astype(np.int32)
        q_dr = rng.uniform(0.0, 1.0, size=n_q)
        g_sw, g_st = eng_d.probe_switch_rings(q_sh, q_ns, q_st, q_tk, q_dr)
        assert np.all(g_st == 0)
        for i in range(n_q):
            ok_c, did_c, nst_c, rdir_c, h_c, err_c = eval_reversible_mark_switch_cpu(
                ir_d.switch_rings,
                int(q_sh[i]),
                int(q_ns[i]),
                int(q_st[i]),
                int(q_tk[i]),
                float(q_dr[i]),
                entry_bound_rate_s=ir_d.switch_rings.entry_bound_rate_s,
                exit_bound_rate_s=ir_d.switch_rings.exit_bound_rate_s,
                kb_t_pJ=ir_d.capacitor.kb_pJ,
            )
            assert ok_c and err_c == 0
            assert int(g_sw["did_switch"][i]) == int(did_c)
            assert int(g_sw["new_state"][i]) == nst_c
            assert int(g_sw["recorded_dir"][i]) == rdir_c
            assert g_sw["heat_pJ"][i] == pytest.approx(h_c, rel=1e-14, abs=1e-18)

        # 2. Reversible GPU vs CPU Philox tape generation parity
        ts_rev = PhiloxTapeSpec(bound_rate_s=6.0, exit_bound_rate_s=6.0, n_shafts=5)
        tapes_gpu = eng_d.generate_tapes_gpu(keys, seconds=0.25, tape_spec=ts_rev)
        tapes_cpu = generate_tapes_philox_cpu(keys, seconds=0.25, spec=ts_rev)
        assert tapes_gpu.exit_bound_rate_s == 6.0
        assert np.allclose(tapes_gpu.headings, tapes_cpu.headings, rtol=0.0, atol=1e-14)
        for mg, mc in zip(tapes_gpu.marks, tapes_cpu.marks, strict=True):
            assert mg.shape == mc.shape
            if mg.size > 0:
                assert np.allclose(mg, mc, rtol=0.0, atol=1e-14)

        # 3. REVERSIBLE_MARK_SWITCH donor run (thread vs warp < 1e-13, study audit < 1e-14 pJ)
        r_don_th = eng_d.run_trajectories(
            keys=keys,
            signs=[0] * len(keys),
            policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * len(keys),
            world=world_const,
            seconds=0.25,
            tier="study",
            precomputed_tapes=tapes_gpu,
            record_direction_tape=True,
            max_thinned_log=32,
            kernel_mode="thread",
        )
        r_don_wp = eng_d.run_trajectories(
            keys=keys,
            signs=[0] * len(keys),
            policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * len(keys),
            world=world_const,
            seconds=0.25,
            tier="study",
            precomputed_tapes=tapes_gpu,
            record_direction_tape=True,
            max_thinned_log=32,
            kernel_mode="warp",
        )
        assert r_don_th.direction_tape is not None and r_don_wp.direction_tape is not None
        assert r_don_th.final_switch_stats is not None and r_don_th.final_ring_states is not None
        assert np.allclose(r_don_th.final_view, r_don_wp.final_view, rtol=1e-13, atol=1e-13)
        assert np.array_equal(r_don_th.final_ring_states, r_don_wp.final_ring_states)
        for dt_t, dt_w in zip(
            r_don_th.direction_tape.tapes, r_don_wp.direction_tape.tapes, strict=True
        ):
            assert np.array_equal(dt_t, dt_w)
        aud_d = ir_d.audit_batch(
            ir_d.signal0,
            ir_d.start_delta,
            r_don_th.final_view,
            r_don_th.final_delta,
            r_don_th.final_x,
            r_don_th.final_extents,
            final_cycles=r_don_th.final_cycles,
            mode="study",
            view_row=VIEW_ROW,
            switch_heat_pJ=r_don_th.final_switch_heat_pJ,
            switch_dG_pJ=r_don_th.final_switch_dG_pJ,
        )
        assert aud_d.passed and aud_d.max_world_pJ < 1e-14
        assert aud_d.max_switch_work_pJ is not None and aud_d.max_switch_work_pJ < 1e-14

        # 4. IMPOSED_DIRECTION_TAPE donor->follower bit-exact replay (single, chunked, 4-shard)
        r_fol_single = eng_d.run_trajectories(
            keys=keys,
            signs=[0] * len(keys),
            policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * len(keys),
            world=world_const,
            seconds=0.25,
            tier="study",
            precomputed_tapes=tapes_gpu,
            direction_tape=r_don_th.direction_tape,
            kernel_mode="warp",
        )
        r_fol_chunked = eng_d.run_trajectories(
            keys=keys,
            signs=[0] * len(keys),
            policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * len(keys),
            world=world_const,
            seconds=0.25,
            tier="study",
            precomputed_tapes=tapes_gpu,
            direction_tape=r_don_th.direction_tape,
            max_batch_chunk=3,
            kernel_mode="warp",
        )
        assert r_fol_single.final_ring_states is not None
        assert r_fol_chunked.final_ring_states is not None
        assert np.array_equal(r_fol_single.final_ring_states, r_don_wp.final_ring_states)
        assert np.array_equal(r_fol_chunked.final_ring_states, r_don_wp.final_ring_states)
        assert np.array_equal(r_fol_single.final_view, r_don_wp.final_view)
        assert np.array_equal(r_fol_chunked.final_view, r_don_wp.final_view)

        # Length mismatch on GPU Philox fails closed with -12 (HOST_ERR_DIRECTION_TAPE_LENGTH)
        bad_len_dt = DirectionTapeBundle(
            tapes=tuple(np.zeros(1, dtype=np.int32) for _ in keys),
            bound_rate_s=6.0,
            exit_bound_rate_s=6.0,
            n_shafts=5,
        )
        with pytest.raises(ValueError, match="-12|mismatch"):
            eng_d.run_trajectories(
                keys=keys,
                signs=[0] * len(keys),
                policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * len(keys),
                world=world_const,
                seconds=0.25,
                tier="endpoint",
                record_events=False,
                direction_tape=bad_len_dt,
            )

    with MultiGpuFusedEngine(
        ir_d,
        devices=(0, 0, 0, 0),
        allow_duplicate_devices=True,
        default_world=world_const,
        fmad=True,
        cache_dir=cache,
    ) as multi4_d:
        r_fol_multi = multi4_d.run_trajectories(
            keys=keys,
            signs=[0] * len(keys),
            policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * len(keys),
            world=world_const,
            seconds=0.25,
            tier="study",
            precomputed_tapes=tapes_gpu,
            direction_tape=r_don_th.direction_tape,
            use_cuda_graph=True,
            kernel_mode="warp",
        )
        assert r_fol_multi.final_ring_states is not None
        assert np.array_equal(r_fol_multi.final_ring_states, r_don_wp.final_ring_states)
        assert np.array_equal(r_fol_multi.final_view, r_don_wp.final_view)

    # 5. Thinning support-bound violation fails closed with ERR_SUPPORT_BOUND_VIOLATION = 28
    ir_d_bad_sup = _make_hook_d_ir(
        base, max_ring_sites=16, refresh_streams_per_shaft=2, local_support_limit=0.01
    )
    with FusedCudaEngine(ir_d_bad_sup, default_world=world_const, fmad=True, cache_dir=cache) as eb:
        with pytest.raises(CudaExecutionError, match=str(ERR_SUPPORT_BOUND_VIOLATION)):
            eb.run_trajectories(
                keys=keys[:2],
                signs=[0, 0],
                policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 2,
                world=world_const,
                seconds=0.5,
                tier="endpoint",
                record_events=False,
            )

    # 6. Combined Hooks A + B + C + D ALL enabled simultaneously
    ir_abc = _make_hook_c_ir(_make_hook_b_ir(_make_hook_a_ir(base), viscoelastic=True))
    assert ir_abc.discrete_jumps is not None
    ir_abcd = _make_hook_d_ir(
        ir_abc,
        max_ring_sites=56,
        refresh_streams_per_shaft=4,
        prng_base=ir_abc.discrete_jumps.n_jump_channels,
    )
    with FusedCudaEngine(ir_abcd, default_world=world_const, fmad=True, cache_dir=cache) as e_all:
        for kmode in ("thread", "warp"):
            r_all = e_all.run_trajectories(
                keys=keys[:4],
                signs=[0] * 4,
                policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                world=world_const,
                seconds=0.125,
                tier="study",
                record_direction_tape=True,
                max_jump_log=32,
                max_thinned_log=32,
                kernel_mode=kmode,
            )
            aud_all = ir_abcd.audit_batch(
                ir_abcd.signal0,
                ir_abcd.start_delta,
                r_all.final_view,
                r_all.final_delta,
                r_all.final_x,
                r_all.final_extents,
                final_cycles=r_all.final_cycles,
                mode="study",
                view_row=VIEW_ROW,
                hinge_heat_pJ=r_all.final_hinge_heat_pJ,
                elastic_storage_pJ=r_all.final_elastic_storage_pJ,
                switch_heat_pJ=r_all.final_switch_heat_pJ,
                switch_dG_pJ=r_all.final_switch_dG_pJ,
                final_jump_copies=r_all.final_jump_copies,
            )
            assert (
                aud_all.passed
                and aud_all.max_world_pJ < 1e-14
                and aud_all.max_jump_copy_err == 0
            )
            assert aud_all.max_mechanical_work_pJ is not None
            assert aud_all.max_mechanical_work_pJ < 1e-13
            assert aud_all.max_switch_work_pJ is not None
            assert aud_all.max_switch_work_pJ < 1e-14


@pytest.mark.skipif(
    not _has_cuda_l4(),
    reason="Requires CUDA toolkit + NVIDIA GPU",
)
def test_cuda_l4_stage3_occupancy_and_parity(tmp_path: Path) -> None:
    cache = tmp_path / "cuda_stage3_cache"
    base = build_minimal_swimmer_ir(name="s3_base", include_site_classes=True)
    world_const = WorldFieldParams.constant_bath(18.5)
    world_slope = WorldFieldParams.logistic_slope(offset=15.0, scale=1.0, floor=5.0, base=18.5)
    world_plume = WorldFieldParams.gaussian_plume(
        offset=20.0, sigma=64.0, floor=5.0, amp=1728.0, base=18.5
    )
    keys = [11, 22, 33, 44, 55, 66]
    w_mix6 = [world_const, world_const, world_slope, world_slope, world_plume, world_plume]

    # 1. Baseline smem <= 12 KiB, >= 8 warps/SM, multi-node Graph 0-ULP, mixed worlds 0-ULP
    with FusedCudaEngine(base, default_world=world_const, fmad=True, cache_dir=cache) as eng0:
        assert eng0.warp_smem_bytes <= 12288
        assert eng0.get_warp_occupancy(track_extents=True, fast_log=True) >= 8
        r_1node = eng0.run_trajectories(
            keys=keys, signs=[0, 0, 1, 1, -1, -1], policies=[PolicyMode.CLOSED_LOOP] * 6,
            world_params_batch=w_mix6,
            seconds=0.125, tier="study", kernel_mode="warp", issues_per_node=0, use_cuda_graph=True,
        )
        r_mnode = eng0.run_trajectories(
            keys=keys, signs=[0, 0, 1, 1, -1, -1], policies=[PolicyMode.CLOSED_LOOP] * 6,
            world_params_batch=w_mix6,
            seconds=0.125, tier="study", kernel_mode="warp", issues_per_node=2, use_cuda_graph=True,
        )
        assert np.array_equal(r_1node.final_view, r_mnode.final_view)
        assert np.array_equal(r_1node.final_x, r_mnode.final_x)
        # Heterogeneous worlds match separate homogeneous launches bit-for-bit (0-ULP)
        r_hom_sl = eng0.run_trajectories(
            keys=keys[2:4], signs=[1, 1], policies=[PolicyMode.CLOSED_LOOP] * 2,
            world=world_slope, seconds=0.125, tier="study", kernel_mode="warp",
        )
        assert np.array_equal(r_1node.final_view[2:4], r_hom_sl.final_view)

        # AdaptiveSubstepConfig thread vs warp parity
        ad_cfg = AdaptiveSubstepConfig(
            launch_double_first_exchange=True,
            post_switch_window_s=0.00625,
            post_switch_substep_factor=4,
        )
        r_ad_th = eng0.run_trajectories(
            keys=keys[:4], signs=[1] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
            world=world_slope, adaptive_substep=ad_cfg, seconds=0.125, tier="study",
            kernel_mode="thread",
        )
        r_ad_wp = eng0.run_trajectories(
            keys=keys[:4], signs=[1] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
            world=world_slope, adaptive_substep=ad_cfg, seconds=0.125, tier="study",
            kernel_mode="warp",
        )
        assert np.allclose(r_ad_th.final_view, r_ad_wp.final_view, rtol=1e-13, atol=1e-13)

    # 2. Combined Stage 3 A+B+C+D (mask_avg, roll_ratio, evolving/rk3, complement/boltzmann)
    ir_s3 = _make_hook_c_ir(_make_hook_b_ir(_make_hook_a_ir(base), viscoelastic=True))
    assert ir_s3.stokes_pivot is not None and ir_s3.discrete_jumps is not None
    ir_s3 = replace(
        ir_s3,
        stokes_pivot=replace(
            ir_s3.stokes_pivot,
            coupling_mode="mask_averaged",
            body_roll_ratio=np.linspace(0.75, 1.0, 32, dtype=np.float64),
        ),
        discrete_jumps=replace(
            ir_s3.discrete_jumps,
            replaces_continuous_site_pairs=False,
            remainder_mode="evolving",
            chemistry_integrator="rk3_simpson",
        ),
    )._rehash()
    ir_s3 = _make_hook_d_ir(
        ir_s3, max_ring_sites=34, refresh_streams_per_shaft=4,
        prng_base=ir_s3.discrete_jumps.n_jump_channels,
    )
    assert ir_s3.switch_rings is not None
    # Scale ring slots cleanly into [0, max_ring_sites * unit_to_uM] for complement_empty/boltzmann
    rf3 = ir_s3.signal_roles.ring_first
    u3 = float(ir_s3.motor.unit_to_uM)
    sig0_s3 = ir_s3.signal0.copy()
    sp_s3 = list(ir_s3.species)
    for sh_i in range(ir_s3.n_shafts):
        for off_k, cnt_k in ((0, 10.0), (1, 18.0), (2, 6.0)):
            idx_k = rf3 + 3 * sh_i + off_k
            sig0_s3[idx_k] = cnt_k * u3
            sp_s3[idx_k] = replace(sp_s3[idx_k], initial=cnt_k * u3)
    ir_s3 = replace(
        ir_s3,
        species=tuple(sp_s3),
        signal0=sig0_s3,
        switch_rings=replace(
            ir_s3.switch_rings,
            ring_occupancy_mode="complement_empty",
            refresh_transition_mode="boltzmann_ring_flip",
            refresh_couple_direction_log=True,
            allow_zero_ring_species=True,
            continuous_ring_exchange_disabled=True,
        ),
    )._rehash()
    assert ir_s3.verify().ok, ir_s3.verify().errors
    with FusedCudaEngine(ir_s3, default_world=world_const, fmad=True, cache_dir=cache) as eng3:
        assert eng3.warp_smem_bytes <= 12288
        assert eng3.get_warp_occupancy(track_extents=True, fast_log=True) >= 8
        r3_th = eng3.run_trajectories(
            keys=keys[:4], signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
            world=world_const, seconds=0.1, tier="study", record_direction_tape=True,
            kernel_mode="thread",
        )
        r3_wp = eng3.run_trajectories(
            keys=keys[:4], signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
            world=world_const, seconds=0.1, tier="study", record_direction_tape=True,
            kernel_mode="warp",
        )
        assert r3_th.final_jump_copies is not None and r3_wp.final_jump_copies is not None
        assert r3_th.final_extents is not None and r3_wp.final_extents is not None
        assert np.array_equal(r3_th.final_jump_copies, r3_wp.final_jump_copies)
        assert np.allclose(r3_th.final_view, r3_wp.final_view, rtol=1e-13, atol=1e-13)
        assert np.allclose(r3_th.final_extents, r3_wp.final_extents, rtol=1e-13, atol=1e-13)
        # Wave 2A RK3 study-vs-endpoint invariance (0-ULP warp + thread-vs-warp endpoint parity)
        r3_wp_ep = eng3.run_trajectories(
            keys=keys[:4], signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
            world=world_const, seconds=0.1, tier="endpoint", record_direction_tape=True,
            kernel_mode="warp",
        )
        r3_th_ep = eng3.run_trajectories(
            keys=keys[:4], signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
            world=world_const, seconds=0.1, tier="endpoint", record_direction_tape=True,
            kernel_mode="thread",
        )
        assert r3_wp_ep.final_jump_copies is not None and r3_th_ep.final_jump_copies is not None
        assert np.array_equal(r3_wp.final_view, r3_wp_ep.final_view)
        assert np.array_equal(r3_wp.final_x, r3_wp_ep.final_x)
        assert np.array_equal(r3_wp.final_delta, r3_wp_ep.final_delta)
        assert np.array_equal(r3_wp.final_cycles, r3_wp_ep.final_cycles)
        assert np.array_equal(r3_wp.final_jump_copies, r3_wp_ep.final_jump_copies)
        assert np.array_equal(r3_th_ep.final_jump_copies, r3_wp_ep.final_jump_copies)
        assert np.allclose(r3_th_ep.final_view, r3_wp_ep.final_view, rtol=1e-13, atol=1e-13)
        # Bug #2 invariant: Boltzmann ring flips never corrupt SwimmerBody entries/returns/cw
        don_ent = r3_wp.final_view[:, VIEW_ROW["entries"]]
        don_ret = r3_wp.final_view[:, VIEW_ROW["returns"]]
        don_cw = r3_wp.final_view[:, VIEW_ROW["cw"]]
        assert np.all(don_ent >= don_ret)
        assert np.all(don_cw == (don_ent - don_ret))
        aud3 = ir_s3.audit_batch(
            ir_s3.signal0, ir_s3.start_delta, r3_wp.final_view, r3_wp.final_delta,
            r3_wp.final_x, r3_wp.final_extents, final_cycles=r3_wp.final_cycles,
            mode="study", view_row=VIEW_ROW,
            hinge_heat_pJ=r3_wp.final_hinge_heat_pJ,
            elastic_storage_pJ=r3_wp.final_elastic_storage_pJ,
            switch_heat_pJ=r3_wp.final_switch_heat_pJ,
            switch_dG_pJ=r3_wp.final_switch_dG_pJ,
            final_jump_copies=r3_wp.final_jump_copies,
        )
        assert aud3.passed and aud3.max_world_pJ < 1e-14 and aud3.max_jump_copy_err == 0

        # Decoupled native ring replay (thread vs warp parity + exact yoked body + ledger closure)
        assert r3_th.direction_tape is not None
        r3_dec_th = eng3.run_trajectories(
            keys=keys[:4], signs=[0] * 4, policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
            world=world_const, seconds=0.1, tier="study",
            direction_tape=r3_th.direction_tape, decoupled_native_ring=True, kernel_mode="thread",
        )
        r3_dec_wp = eng3.run_trajectories(
            keys=keys[:4], signs=[0] * 4, policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
            world=world_const, seconds=0.1, tier="study",
            direction_tape=r3_th.direction_tape, decoupled_native_ring=True, kernel_mode="warp",
        )
        assert np.all(r3_dec_th.err_codes == 0) and np.all(r3_dec_wp.err_codes == 0)
        assert np.allclose(r3_dec_th.final_view, r3_dec_wp.final_view, rtol=1e-13, atol=1e-13)
        assert np.array_equal(r3_dec_wp.final_view[:, VIEW_ROW["entries"]], don_ent)
        assert np.array_equal(r3_dec_wp.final_view[:, VIEW_ROW["returns"]], don_ret)
        assert np.array_equal(r3_dec_wp.final_view[:, VIEW_ROW["cw"]], don_cw)
        aud3_dec = ir_s3.audit_batch(
            ir_s3.signal0, ir_s3.start_delta, r3_dec_wp.final_view, r3_dec_wp.final_delta,
            r3_dec_wp.final_x, r3_dec_wp.final_extents, final_cycles=r3_dec_wp.final_cycles,
            mode="study", view_row=VIEW_ROW,
            hinge_heat_pJ=r3_dec_wp.final_hinge_heat_pJ,
            elastic_storage_pJ=r3_dec_wp.final_elastic_storage_pJ,
            switch_heat_pJ=r3_dec_wp.final_switch_heat_pJ,
            switch_dG_pJ=r3_dec_wp.final_switch_dG_pJ,
            final_jump_copies=r3_dec_wp.final_jump_copies,
        )
        assert aud3_dec.passed and aud3_dec.max_world_pJ < 1e-14


@pytest.mark.skipif(
    not _has_cuda_l4(),
    reason="Requires CUDA toolkit + NVIDIA GPU",
)
def test_cuda_l4_stage4_conformational_and_session_parity(tmp_path: Path) -> None:
    """Live L4 parity for Track A conformational switching & Track B 0-ULP persistent session."""
    cache = tmp_path / "cuda_stage4_cache"
    base = build_minimal_swimmer_ir(name="s4_l4_base", include_site_classes=True)
    world_const = WorldFieldParams.constant_bath(18.5)
    world_slope = WorldFieldParams.logistic_slope(offset=15.0, scale=1.0, floor=5.0, base=18.5)
    keys = [101, 202, 303, 404]

    # 1. Track A: Conformational switch-table indexing + boltzmann_ring_flip on live L4
    ns, ms = base.n_shafts, 6
    rw = np.zeros((ns, ms + 1, 2, 2), dtype=np.float64)
    sr = np.zeros((ns, ms + 1, 2, 2), dtype=np.float64)
    sl = np.zeros((ns, ms + 1, 2, 2), dtype=np.float64)
    for sh in range(ns):
        for n in range(ms + 1):
            rw[sh, n, 0, 0], rw[sh, n, 0, 1] = -0.25, 0.08
            rw[sh, n, 1, 0], rw[sh, n, 1, 1] = 0.35, -0.05
            kf0, kr0 = 0.8 + 0.1 * n, 3.0 + 0.05 * n
            kf1, kr1 = 4.2 + 0.12 * n, 0.9 + 0.04 * n
            sr[sh, n, 0, 0], sr[sh, n, 0, 1] = kf0, kr0
            sr[sh, n, 1, 0], sr[sh, n, 1, 1] = kf1, kr1
            sl[sh, n, 0, 0] = 0.12 * (sh + 1)
            sl[sh, n, 0, 1] = sl[sh, n, 0, 0] + math.log(kf0 / kr0)
            sl[sh, n, 1, 0] = -0.18 * (sh + 1) + 0.03 * n
            sl[sh, n, 1, 1] = sl[sh, n, 1, 0] + math.log(kf1 / kr1)
    sw_conf = SwitchRingSpec.create(
        n_shafts=ns, max_ring_sites=ms, refresh_streams_per_shaft=2,
        refresh_rates_s=np.full(ns, 6.0), ring_weight_table=rw,
        switch_rate_table=sr, switch_log_table=sl,
        entry_bound_rate_s=float(np.max(sr[..., 0])) + 1.0,
        exit_bound_rate_s=float(np.max(sr[..., 1])) + 1.0,
        refresh_transition_mode="boltzmann_ring_flip",
        refresh_couple_direction_log=True,
        switch_table_mode=SwitchTableMode.CONFORMATIONAL,
    )
    sig_c = base.signal0.copy()
    sp_c = list(base.species)
    rf = base.signal_roles.ring_first
    for sh in range(ns):
        for off in range(3):
            idx_r = rf + 3 * sh + off
            sig_c[idx_r] = min(float(sig_c[idx_r]), 2.0 * base.motor.unit_to_uM)
            sp_c[idx_r] = replace(sp_c[idx_r], initial=float(sig_c[idx_r]))
    ir_conf = replace(base, signal0=sig_c, species=tuple(sp_c), switch_rings=sw_conf)._rehash()
    assert ir_conf.verify().ok, ir_conf.verify().errors

    with FusedCudaEngine(ir_conf, default_world=world_const, fmad=True, cache_dir=cache) as eng_a:
        assert eng_a.warp_smem_bytes <= 12288
        assert eng_a.get_warp_occupancy() >= 8
        ra_th = eng_a.run_trajectories(
            keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
            world=world_const, seconds=0.1, tier="study", record_direction_tape=True,
            kernel_mode="thread",
        )
        ra_wp = eng_a.run_trajectories(
            keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
            world=world_const, seconds=0.1, tier="study", record_direction_tape=True,
            kernel_mode="warp",
        )
        assert np.allclose(ra_th.final_view, ra_wp.final_view, rtol=1e-13, atol=1e-13)
        aud_a = ir_conf.audit_batch(
            ir_conf.signal0, ir_conf.start_delta, ra_wp.final_view, ra_wp.final_delta,
            ra_wp.final_x, ra_wp.final_extents, final_cycles=ra_wp.final_cycles,
            mode="study", view_row=VIEW_ROW,
            switch_heat_pJ=ra_wp.final_switch_heat_pJ, switch_dG_pJ=ra_wp.final_switch_dG_pJ,
        )
        assert aud_a.passed and aud_a.max_world_pJ < 1e-14

    # 2. Track B: 0-ULP parity between monolithic run_trajectories and open_session
    # (80 Hz n_frames=2, 160 Hz n_frames=1, and single-launch step_prescribed) on thread & warp
    sec = 0.075  # 6 issues = 12 frames (160 Hz)
    n_fr = 12
    levels_mat = np.array(
        [[14.0 + 0.5 * f + 0.3 * b for f in range(n_fr)] for b in range(4)],
        dtype=np.float64,
    )
    with FusedCudaEngine(base, default_world=world_slope, fmad=True, cache_dir=cache) as eng_b:
        assert eng_b.warp_smem_bytes <= 12288
        assert eng_b.get_warp_occupancy() >= 8
        for km in ("thread", "warp"):
            # World-driven slope: monolithic vs n_frames=2 (80 Hz) vs n_frames=1 (160 Hz)
            ref_w = eng_b.run_trajectories(
                keys=keys, signs=[1, -1, 1, -1], policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=world_slope, seconds=sec, tier="study", kernel_mode=km,
            )
            for step_nf in (2, 1):
                with eng_b.open_session(
                    keys=keys, signs=[1, -1, 1, -1], policies=[PolicyMode.CLOSED_LOOP] * 4,
                    world=world_slope, seconds=sec, tier="study", kernel_mode=km,
                ) as sess:
                    while sess.remaining_frames > 0:
                        snap = sess.step(None, n_frames=step_nf)
                        assert snap.positions.shape == (4, 3) and snap.headings.shape == (4, 3)
                    got = sess.finish()
                assert np.array_equal(got.final_view, ref_w.final_view)
                assert np.array_equal(got.final_x, ref_w.final_x)
                assert np.array_equal(got.final_delta, ref_w.final_delta)
                assert np.array_equal(got.final_extents, ref_w.final_extents)
                aud_s = base.audit_batch(
                    base.signal0, base.start_delta, got.final_view, got.final_delta,
                    got.final_x, got.final_extents, final_cycles=got.final_cycles,
                    mode="study", view_row=VIEW_ROW,
                )
                assert aud_s.passed and aud_s.max_world_pJ < 1e-14

            # Prescribed per-frame bath: monolithic levels vs step(1-frame) vs step_prescribed
            ref_p = eng_b.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=None, levels=levels_mat, seconds=sec, tier="study", kernel_mode=km,
            )
            with eng_b.open_session(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=None, bath_uM=levels_mat[:, 0], seconds=sec, tier="study",
                kernel_mode=km,
            ) as sess_p1:
                for fi in range(n_fr):
                    sess_p1.step(levels_mat[:, fi], n_frames=1)
                got_p1 = sess_p1.finish()
            assert np.array_equal(got_p1.final_view, ref_p.final_view)
            assert np.array_equal(got_p1.final_x, ref_p.final_x)
            assert np.array_equal(got_p1.final_delta, ref_p.final_delta)

            with eng_b.open_session(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=None, bath_uM=levels_mat[:, 0], seconds=sec, tier="study",
                kernel_mode=km,
            ) as sess_pp:
                sess_pp.step_prescribed(np.ascontiguousarray(levels_mat.T))
                got_pp = sess_pp.finish()
            assert np.array_equal(got_pp.final_view, ref_p.final_view)
            assert np.array_equal(got_pp.final_x, ref_p.final_x)
            assert np.array_equal(got_pp.final_delta, ref_p.final_delta)

            # B3: Early finish(require_complete=False) on odd cur_frame must NOT overwrite
            # the recorded proposed/applied command schedule at cur_issue = cur_frame // 2
            with eng_b.open_session(
                keys=keys, signs=[1, -1, 1, -1], policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=world_slope, seconds=sec, tier="forensic",
                record_command_schedules=True, kernel_mode=km,
            ) as sess_odd:
                sess_odd.step(None, n_frames=3)
                got_odd = sess_odd.finish(require_complete=False)
            assert got_odd.proposed is not None and got_odd.applied is not None
            ref_for = eng_b.run_trajectories(
                keys=keys, signs=[1, -1, 1, -1], policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=world_slope, seconds=sec, tier="forensic",
                record_command_schedules=True, kernel_mode=km,
            )
            assert ref_for.proposed is not None and ref_for.applied is not None
            assert got_odd.proposed.shape == (4, 2, 5) and got_odd.applied.shape == (4, 2, 5)
            assert got_odd.frames_view is not None and got_odd.frames_view.shape == (4, 4, 66)
            assert np.array_equal(got_odd.proposed, ref_for.proposed[:, :2, :])
            assert np.array_equal(got_odd.applied, ref_for.applied[:, :2, :])

            # Bug #1 (D571): Chemical exposure timing after explicit bath pulse -> None revert,
            # covering constant bath, per-cell varying bath, logistic_slope, gaussian_plume,
            # step_prescribed -> step(None), step_device(ptr) -> step_device(0), and
            # CHEBYSHEV_LOOKUP command-selection ordering at fr=0 and fr=2 (both thread & warp).
            world_10 = WorldFieldParams.constant_bath(10.0)
            frame_dt = 0.00625
            with eng_b.open_session(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=world_10, seconds=0.025, tier="forensic", kernel_mode=km,
            ) as s_pulse:
                s_pulse.step(bath_uM=30.0, n_frames=1)
                s_pulse.step(bath_uM=None, n_frames=1)
                r_pulse = s_pulse.finish(require_complete=False)
            assert r_pulse.frames_view is not None and r_pulse.frames_view.shape == (4, 3, 66)
            exp_col = VIEW_ROW["exposure_uM_s"]
            held_col = VIEW_ROW["held_uM"]
            fv_p = r_pulse.frames_view
            f0_mean = (fv_p[:, 1, exp_col] - fv_p[:, 0, exp_col]) / frame_dt
            f1_mean = (fv_p[:, 2, exp_col] - fv_p[:, 1, exp_col]) / frame_dt
            assert np.allclose(f0_mean, 30.0, rtol=0.0, atol=1e-12)
            assert np.allclose(f1_mean, 10.0, rtol=0.0, atol=1e-12)
            assert np.allclose(r_pulse.frames_view[:, 1, held_col], 30.0, rtol=0.0, atol=1e-12)
            assert np.allclose(r_pulse.frames_view[:, 2, held_col], 10.0, rtol=0.0, atol=1e-12)

            # Per-cell varying bath override preserved on step(None) revert
            per_cell_bath = np.array([10.0, 14.0, 18.0, 22.0], dtype=np.float64)
            with eng_b.open_session(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=None, bath_uM=per_cell_bath, seconds=0.025, tier="forensic", kernel_mode=km,
            ) as s_var:
                s_var.step(bath_uM=30.0, n_frames=1)
                s_var.step(bath_uM=None, n_frames=1)
                r_var = s_var.finish(require_complete=False)
            assert r_var.frames_view is not None
            fv_v = r_var.frames_view
            f1_var = (fv_v[:, 2, exp_col] - fv_v[:, 1, exp_col]) / frame_dt
            assert np.allclose(f1_var, per_cell_bath, rtol=0.0, atol=1e-12)

            # step_prescribed -> step(None) revert in 10 uM constant bath
            with eng_b.open_session(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=world_10, seconds=0.025, tier="forensic", kernel_mode=km,
            ) as s_pr:
                s_pr.step_prescribed(np.full((1, 4), 30.0, dtype=np.float64))
                s_pr.step(bath_uM=None, n_frames=1)
                r_pr = s_pr.finish(require_complete=False)
            assert r_pr.frames_view is not None
            f1_pr = (r_pr.frames_view[:, 2, exp_col] - r_pr.frames_view[:, 1, exp_col]) / frame_dt
            assert np.allclose(f1_pr, 10.0, rtol=0.0, atol=1e-12)
            assert np.array_equal(r_pr.final_view, r_pulse.final_view)

            # step_device(ptr) -> step_device(0) revert in 10 uM constant bath
            d_bath_ptr = ct.c_uint64(0)
            bath30 = np.full(4, 30.0, dtype=np.float64)
            rc_up = eng_b.dll.cells_cf_upload_readonly_f64(
                eng_b.device_id, bath30.ctypes.data_as(ct.POINTER(ct.c_double)),
                ct.c_size_t(4), ct.byref(d_bath_ptr),
            )
            assert rc_up == 0 and d_bath_ptr.value != 0
            try:
                with eng_b.open_session(
                    keys=keys, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                    world=world_10, seconds=0.025, tier="forensic", kernel_mode=km,
                ) as s_dev:
                    s_dev.step_device(d_bath_ptr=int(d_bath_ptr.value), n_frames=1)
                    s_dev.step_device(d_bath_ptr=0, n_frames=1)
                    r_dev = s_dev.finish(require_complete=False)
            finally:
                eng_b.dll.cells_cf_free_readonly(eng_b.device_id, d_bath_ptr)
            assert r_dev.frames_view is not None
            fv_d = r_dev.frames_view
            f1_dev = (fv_d[:, 2, exp_col] - fv_d[:, 1, exp_col]) / frame_dt
            assert np.allclose(f1_dev, 10.0, rtol=0.0, atol=1e-12)
            assert np.array_equal(r_dev.final_view, r_pulse.final_view)

            # Spatial logistic_slope: pulse(30 uM) -> step(None) immediately reverts to slope field
            with eng_b.open_session(
                keys=keys, signs=[1, -1, 1, -1], policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=world_slope, seconds=0.025, tier="forensic", kernel_mode=km,
            ) as s_slp:
                s_slp.step(bath_uM=30.0, n_frames=1)
                s_slp.step(bath_uM=None, n_frames=1)
                r_slp = s_slp.finish(require_complete=False)
            assert r_slp.frames_view is not None
            fv_s = r_slp.frames_view
            f1_slp = (fv_s[:, 2, exp_col] - fv_s[:, 1, exp_col]) / frame_dt
            # Compare against frame 1 end held_uM (slope changes < 0.05 uM over 6.25 ms,
            # whereas stale 30 uM first-exchange carryover would add ~1.44 uM excess)
            assert np.all(np.abs(f1_slp - r_slp.frames_view[:, 2, held_col]) < 0.05)

            # Spatial gaussian_plume: (a) 0-ULP complete monolithic parity (preserves fr==0
            # exchange_dt=0.0 init), and (b) pulse(30 uM) -> step(None) immediate revert
            world_plume = WorldFieldParams.gaussian_plume(
                offset=20.0, velocity=15.0, diff=40.0, sigma=64.0,
                c0=0.0, floor=5.0, amp=640.0, base=18.5,
            )
            ref_pl = eng_b.run_trajectories(
                keys=keys, signs=[1, -1, 1, -1], policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=world_plume, seconds=0.025, tier="study", kernel_mode=km,
            )
            with eng_b.open_session(
                keys=keys, signs=[1, -1, 1, -1], policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=world_plume, seconds=0.025, tier="study", kernel_mode=km,
            ) as s_pl_full:
                for _ in range(4):
                    s_pl_full.step(None, n_frames=1)
                got_pl_full = s_pl_full.finish()
            assert np.array_equal(got_pl_full.final_view, ref_pl.final_view)
            assert np.array_equal(got_pl_full.final_x, ref_pl.final_x)
            assert np.array_equal(got_pl_full.final_delta, ref_pl.final_delta)
            with eng_b.open_session(
                keys=keys, signs=[1, -1, 1, -1], policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=world_plume, seconds=0.025, tier="forensic", kernel_mode=km,
            ) as s_pl_rev:
                s_pl_rev.step(bath_uM=30.0, n_frames=1)
                s_pl_rev.step(bath_uM=None, n_frames=1)
                r_pl_rev = s_pl_rev.finish(require_complete=False)
            assert r_pl_rev.frames_view is not None
            fv_pl = r_pl_rev.frames_view
            f1_pl = (fv_pl[:, 2, exp_col] - fv_pl[:, 1, exp_col]) / frame_dt
            assert np.all(np.abs(f1_pl - r_pl_rev.frames_view[:, 2, held_col]) < 0.05)

            # PolicyMode.CHEBYSHEV_LOOKUP command-selection ordering at fr=0 (explicit 30 uM)
            # and fr=2 (restored 10 uM) matches monolithic levels to 0-ULP on both thread & warp
            cheb_grid = np.asarray(
                build_chebyshev_grid(5.0, 18.5, 32.0, degree=5), dtype=np.float64
            )
            cheb_upper = default_motor_bound_rate(base.motor.base_entry, base.motor.bias)
            cheb_data = np.empty((16, 3, 5), dtype=np.float64)
            for k_i, g_k in enumerate(cheb_grid):
                lg_k = math.log(float(g_k))
                for j_i in range(3):
                    for s_i in range(5):
                        yv = -1.2 + 0.9 * (lg_k - math.log(18.5)) + 0.1 * j_i - 0.08 * s_i
                        cheb_data[k_i, j_i, s_i] = cheb_upper / (1.0 + math.exp(-yv))
            cheb_p = cheb_data / cheb_upper
            cheb_tbl = ChebyshevPolicyTable(
                grid=cheb_grid,
                nodes=np.ascontiguousarray(np.log(cheb_grid), dtype=np.float64),
                weights=barycentric_weights(5),
                data=np.ascontiguousarray(cheb_data, dtype=np.float64),
                values=np.ascontiguousarray(np.log(cheb_p) - np.log1p(-cheb_p), dtype=np.float64),
                same=np.zeros((3, 5), dtype=np.uint8),
                upper=float(cheb_upper),
                degree=5,
            )
            cheb_levels = np.tile(np.array([30.0, 30.0, 10.0, 10.0], dtype=np.float64), (4, 1))
            ref_cheb = eng_b.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.CHEBYSHEV_LOOKUP] * 4,
                world=None, levels=cheb_levels, chebyshev_tables=[cheb_tbl],
                table_ids=[0, 0, 0, 0], seconds=0.025, tier="forensic",
                record_command_schedules=True, kernel_mode=km,
            )
            with eng_b.open_session(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.CHEBYSHEV_LOOKUP] * 4,
                world=world_10, chebyshev_tables=[cheb_tbl], table_ids=[0, 0, 0, 0],
                seconds=0.025, tier="forensic", record_command_schedules=True, kernel_mode=km,
            ) as s_cheb:
                s_cheb.step(bath_uM=30.0, n_frames=2)
                s_cheb.step(bath_uM=None, n_frames=2)
                got_cheb = s_cheb.finish()
            assert got_cheb.applied is not None and ref_cheb.applied is not None
            assert np.array_equal(got_cheb.applied, ref_cheb.applied)
            assert np.array_equal(got_cheb.final_view, ref_cheb.final_view)
            assert np.array_equal(got_cheb.final_x, ref_cheb.final_x)
            assert np.array_equal(got_cheb.final_delta, ref_cheb.final_delta)
            exp_cmd_fr0 = cheb_tbl.eval_issue(0, 30.0)
            exp_cmd_fr2 = cheb_tbl.eval_issue(1, 10.0)
            assert not np.allclose(exp_cmd_fr0, cheb_tbl.eval_issue(0, 10.0), rtol=0.0, atol=1e-2)
            assert not np.allclose(exp_cmd_fr2, cheb_tbl.eval_issue(1, 30.0), rtol=0.0, atol=1e-2)
            assert np.allclose(got_cheb.applied[:, 0, :], exp_cmd_fr0, rtol=0.0, atol=1e-13)
            assert np.allclose(got_cheb.applied[:, 1, :], exp_cmd_fr2, rtol=0.0, atol=1e-13)

    # 3. Stage 5 Wave 1: live L4 fmad=False 0-ULP parity across CSR evaluators + min_ref_t
    #    refresh guard + Hook C auto-warp lock (direct, multi-node CUDA graph, & session)
    ir_w1 = _make_hook_c_ir(_make_hook_b_ir(_make_hook_a_ir(base), viscoelastic=True))
    assert ir_w1.discrete_jumps is not None
    ir_w1 = _make_hook_d_ir(
        ir_w1,
        max_ring_sites=56,
        refresh_streams_per_shaft=4,
        prng_base=ir_w1.discrete_jumps.n_jump_channels,
        local_support_limit=1.0,
    )
    assert ir_w1.switch_rings is not None
    ir_w1 = replace(
        ir_w1,
        switch_rings=replace(
            ir_w1.switch_rings,
            refresh_rates_s=np.full(ir_w1.n_shafts, 12.0, dtype=np.float64),
            refresh_transition_mode="boltzmann_ring_flip",
            refresh_couple_direction_log=True,
        ),
    )._rehash()
    assert ir_w1.verify().ok, ir_w1.verify().errors
    with FusedCudaEngine(
        ir_w1,
        default_world=world_const,
        fmad=False,
        auto_warp_max_batch=0,
        cache_dir=cache,
    ) as eng_w1:
        assert eng_w1.warp_smem_bytes <= 12288
        assert eng_w1.get_warp_occupancy(track_extents=True, fast_log=True) >= 8
        warn_w1 = [
            ln
            for ln in (eng_w1.ptxas_diagnostics.raw_log or "").splitlines()
            if "warning" in ln.lower() and "ptxas info" not in ln.lower()
        ]
        assert warn_w1 == []
        rhs_warp_k = [k for k in eng_w1.ptxas_diagnostics.kernels if "k_rhs_warp" in k.name]
        assert rhs_warp_k and all(
            k.spill_stores_bytes == 0 and k.spill_loads_bytes == 0 for k in rhs_warp_k
        )

        # Single-step RHS parity (CSR .rodata evaluators under fmad=False)
        x_w1 = np.repeat(ir_w1.signal0[None, :], 4, axis=0)
        d_w1 = np.zeros((4, ir_w1.n_pools), dtype=np.float64)
        g_w1 = np.full(4, 18.5, dtype=np.float64)
        dir_w1 = np.zeros((4, ir_w1.n_shafts), dtype=np.float64)
        n_w1 = np.zeros(4, dtype=np.float64)
        dw_th, rw_th, ew_th, sw_th, _ = eng_w1.eval_rhs(
            x_w1, d_w1, g_w1, dir_w1, n_w1, kernel_mode="thread"
        )
        dw_wp, rw_wp, ew_wp, sw_wp, _ = eng_w1.eval_rhs(
            x_w1, d_w1, g_w1, dir_w1, n_w1, kernel_mode="warp"
        )
        assert np.all(sw_th == 0) and np.all(sw_wp == 0)
        assert np.allclose(dw_th, dw_wp, rtol=1e-13, atol=1e-13)
        assert np.allclose(rw_th, rw_wp, rtol=1e-13, atol=1e-13)
        assert np.allclose(ew_th, ew_wp, rtol=1e-13, atol=1e-13)

        # Auto dispatch locks to warp even when B=4 > auto_warp_max_batch=0
        w1_sec = 0.075  # 6 issues = 12 frames
        w1_pols = [PolicyMode.REVERSIBLE_MARK_SWITCH] * 4
        r_auto = eng_w1.run_trajectories(
            keys=keys, signs=[0] * 4, policies=w1_pols, world=world_const, seconds=w1_sec,
            tier="study", record_direction_tape=True, max_jump_log=64, max_thinned_log=64,
            kernel_mode="auto", use_cuda_graph=False,
        )
        assert r_auto.metadata["kernel_mode"] == "warp"
        assert r_auto.metadata["auto_warp_max_batch"] == 0

        # Direct == multi-node CUDA graph == persistent FusedCudaSession (0-ULP, warp & thread)
        for km in ("warp", "thread"):
            r_dir = (
                r_auto
                if km == "warp"
                else eng_w1.run_trajectories(
                    keys=keys, signs=[0] * 4, policies=w1_pols, world=world_const, seconds=w1_sec,
                    tier="study", record_direction_tape=True, max_jump_log=64, max_thinned_log=64,
                    kernel_mode="thread", use_cuda_graph=False,
                )
            )
            assert r_dir.metadata["kernel_mode"] == km
            r_grp = eng_w1.run_trajectories(
                keys=keys, signs=[0] * 4, policies=w1_pols, world=world_const, seconds=w1_sec,
                tier="study", record_direction_tape=True, max_jump_log=64, max_thinned_log=64,
                kernel_mode=km, use_cuda_graph=True, issues_per_node=2,
            )
            with eng_w1.open_session(
                keys=keys, signs=[0] * 4, policies=w1_pols, world=world_const, seconds=w1_sec,
                tier="study", record_direction_tape=True, max_jump_log=64, max_thinned_log=64,
                kernel_mode=("auto" if km == "warp" else "thread"),
            ) as sess_w1:
                sess_w1.step(None, n_frames=1)
                sess_w1.step(None, n_frames=3)
                while sess_w1.remaining_frames > 0:
                    sess_w1.step(None, n_frames=min(2, sess_w1.remaining_frames))
                r_ses = sess_w1.finish()
            assert r_ses.metadata["kernel_mode"] == km
            assert r_ses.metadata["auto_warp_max_batch"] == 0
            for r_cmp in (r_grp, r_ses):
                assert np.array_equal(r_cmp.final_view, r_dir.final_view)
                assert np.array_equal(r_cmp.final_x, r_dir.final_x)
                assert np.array_equal(r_cmp.final_delta, r_dir.final_delta)
                assert np.array_equal(r_cmp.final_cycles, r_dir.final_cycles)
                assert np.array_equal(r_cmp.final_extents, r_dir.final_extents)
                assert np.array_equal(r_cmp.final_jump_copies, r_dir.final_jump_copies)
                assert np.array_equal(r_cmp.final_jump_stats, r_dir.final_jump_stats)
                assert np.array_equal(r_cmp.final_switch_stats, r_dir.final_switch_stats)
                assert np.array_equal(r_cmp.final_ring_states, r_dir.final_ring_states)
            aud_w1 = ir_w1.audit_batch(
                ir_w1.signal0, ir_w1.start_delta, r_ses.final_view, r_ses.final_delta,
                r_ses.final_x, r_ses.final_extents, final_cycles=r_ses.final_cycles,
                mode="study", view_row=VIEW_ROW,
                hinge_heat_pJ=r_ses.final_hinge_heat_pJ,
                elastic_storage_pJ=r_ses.final_elastic_storage_pJ,
                switch_heat_pJ=r_ses.final_switch_heat_pJ,
                switch_dG_pJ=r_ses.final_switch_dG_pJ,
                final_jump_copies=r_ses.final_jump_copies,
            )
            assert (
                aud_w1.passed
                and aud_w1.max_world_pJ < 1e-14
                and aud_w1.max_jump_copy_err == 0
            )
            assert aud_w1.max_mechanical_work_pJ is not None
            assert aud_w1.max_mechanical_work_pJ < 1e-13
            assert aud_w1.max_switch_work_pJ is not None
            assert aud_w1.max_switch_work_pJ < 1e-14

    # 4. Bug #2 (D571): Live L4 partial-run finish(require_complete=False) replay suppression,
    # exact buffer trimming, C-ABI refusal, and complete 4/4 0-ULP replayable tape (thread & warp)
    with FusedCudaEngine(ir_conf, default_world=world_const, fmad=True, cache_dir=cache) as eng_r:
        tspec_r = PhiloxTapeSpec(
            bound_rate_s=sw_conf.entry_bound_rate_s,
            exit_bound_rate_s=sw_conf.exit_bound_rate_s,
            n_shafts=ns,
        )
        base_tapes_r = eng_r.generate_tapes_gpu(keys, 0.025, tspec_r)

        def _make_mark_arr(rows: list[tuple[float, int, int, float]]) -> np.ndarray:
            if not rows:
                return np.zeros((0, 7), dtype=np.float64)
            arr = np.zeros((len(rows), 7), dtype=np.float64)
            for idx_r, (tm, sh, tok, dr) in enumerate(rows):
                arr[idx_r] = [tm, float(sh), float(tok), dr, 0.14, 1.0, 0.5]
            return arr

        det_tapes_r = PrecomputedTapes(
            headings=base_tapes_r.headings.copy(),
            marks=[
                _make_mark_arr([(0.003, 0, 1, 0.1), (0.018, 1, 1, 0.2)]),
                _make_mark_arr([(0.016091, 0, 1, 0.15)]),
                _make_mark_arr([]),
                _make_mark_arr([(0.002, 0, 1, 0.1), (0.010, 2, 1, 0.2), (0.021, 3, -1, 0.1)]),
            ],
            kicks=base_tapes_r.kicks.copy(),
            noise=base_tapes_r.noise.copy(),
            bound_rate_s=float(sw_conf.entry_bound_rate_s),
            exit_bound_rate_s=float(sw_conf.exit_bound_rate_s),
            event_mode="reversible",
            n_shafts=ns,
            issue_dt_s=0.0125,
            n_issues=2,
            duration_s=0.025,
        )

        # Defense-in-depth: DirectionTapeBundle(complete=False) refused upfront before CUDA
        bad_dt_gpu = DirectionTapeBundle(
            tapes=tuple(np.zeros(len(m), dtype=np.int32) for m in det_tapes_r.marks),
            bound_rate_s=float(sw_conf.entry_bound_rate_s),
            exit_bound_rate_s=float(sw_conf.exit_bound_rate_s),
            n_shafts=ns,
            issue_dt_s=0.0125,
            n_issues=2,
            duration_s=0.025,
            complete=False,
        )
        with pytest.raises(ValueError, match="incomplete"):
            eng_r.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
                world=world_const, seconds=0.025, precomputed_tapes=det_tapes_r,
                direction_tape=bad_dt_gpu,
            )
        with pytest.raises(ValueError, match="incomplete"):
            eng_r.open_session(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
                world=world_const, seconds=0.025, precomputed_tapes=det_tapes_r,
                direction_tape=bad_dt_gpu,
            )

        for km in ("thread", "warp"):
            ref_r = eng_r.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                world=world_const, seconds=0.025, precomputed_tapes=det_tapes_r,
                tier="forensic", record_direction_tape=True,
                record_command_schedules=True, kernel_mode=km,
            )
            assert ref_r.direction_tape is not None and ref_r.direction_tape.complete is True
            assert ref_r.events is not None

            # Partial stops at 0, 1 (before 16.091 ms mark on cell 1), and 2 (even cut)
            for cut_fr, exp_counts, exp_n_fr, exp_n_iss in (
                (0, [0, 0, 0, 0], 1, 1),
                (1, [1, 0, 0, 1], 2, 1),
                (2, [1, 0, 0, 2], 3, 2),
            ):
                with eng_r.open_session(
                    keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                    world=world_const, seconds=0.025, precomputed_tapes=det_tapes_r,
                    tier="forensic", record_direction_tape=True,
                    record_command_schedules=True, kernel_mode=km,
                ) as s_cut:
                    if cut_fr > 0:
                        s_cut.step(None, n_frames=cut_fr)
                    if cut_fr == 1:
                        # Direct C-ABI refusal on partial direction-tape extraction
                        dummy_err = np.zeros(4, dtype=np.int32)
                        dummy_dt = np.zeros(6, dtype=np.int32)
                        null_dp = ct.POINTER(ct.c_double)()
                        null_ip = ct.POINTER(ct.c_int)()
                        null_u32p = ct.POINTER(ct.c_uint32)()
                        null_i32p = ct.POINTER(ct.c_int32)()
                        rc_cabi = eng_r.dll.cells_cf_session_finish(
                            s_cut._handle,
                            null_dp, null_dp, null_dp, null_dp, null_dp,
                            null_dp, null_dp, null_dp, null_dp, null_dp,
                            null_dp, null_ip, null_dp, null_dp, null_dp,
                            null_dp, null_dp, null_dp, null_dp, null_dp,
                            dummy_err.ctypes.data_as(ct.POINTER(ct.c_int)),
                            null_dp, null_dp, null_dp, null_ip, null_ip,
                            null_dp, dummy_dt.ctypes.data_as(ct.POINTER(ct.c_int32)), 6,
                            null_dp, null_u32p, null_ip, null_dp, null_ip,
                            null_i32p, null_ip,
                        )
                        assert rc_cabi == HOST_ERR_DIRECTION_TAPE_LENGTH
                    res_cut = s_cut.finish(require_complete=False)

                assert res_cut.direction_tape is None
                assert res_cut.metadata["partial_run"] is True
                assert res_cut.metadata["direction_tape_suppressed"] is True
                assert res_cut.metadata["completed_frames"] == cut_fr
                assert math.isclose(res_cut.metadata["completed_time_s"], cut_fr * 0.00625)
                assert math.isclose(res_cut.metadata["total_time_s"], 0.025)
                assert res_cut.frames_view is not None
                assert res_cut.frames_view.shape == (4, exp_n_fr, 66)
                assert res_cut.frames_low is not None
                assert res_cut.frames_low.shape == (4, exp_n_fr)
                assert res_cut.frames_delta is not None
                assert res_cut.frames_delta.shape[1] == exp_n_fr
                assert res_cut.frames_x is not None
                assert res_cut.frames_x.shape[1] == exp_n_fr
                assert res_cut.frames_cycles is not None
                assert res_cut.frames_cycles.shape[1] == exp_n_fr
                assert res_cut.frames_extents is not None
                assert res_cut.frames_extents.shape[1] == exp_n_fr
                assert res_cut.proposed is not None and res_cut.proposed.shape == (4, exp_n_iss, 5)
                assert res_cut.applied is not None and res_cut.applied.shape == (4, exp_n_iss, 5)
                assert np.all(np.isfinite(res_cut.frames_view))
                assert np.all(np.isfinite(res_cut.frames_low))
                assert np.all(np.isfinite(res_cut.frames_delta))
                assert np.all(np.isfinite(res_cut.frames_x))
                assert np.all(np.isfinite(res_cut.frames_cycles))
                assert np.all(np.isfinite(res_cut.frames_extents))
                assert np.all(np.isfinite(res_cut.proposed))
                assert np.all(np.isfinite(res_cut.applied))
                assert res_cut.events is not None
                for b_i, exp_n in enumerate(exp_counts):
                    assert res_cut.events[b_i].shape == (exp_n, 30)
                    assert np.all(np.isfinite(res_cut.events[b_i]))
                    if exp_n > 0:
                        assert np.array_equal(res_cut.events[b_i], ref_r.events[b_i][:exp_n])
                aud_cut = ir_conf.audit_batch(
                    ir_conf.signal0, ir_conf.start_delta, res_cut.final_view,
                    res_cut.final_delta, res_cut.final_x, res_cut.final_extents,
                    final_cycles=res_cut.final_cycles, mode="study", view_row=VIEW_ROW,
                    switch_heat_pJ=res_cut.final_switch_heat_pJ,
                    switch_dG_pJ=res_cut.final_switch_dG_pJ,
                )
                assert aud_cut.passed and aud_cut.max_world_pJ < 1e-14

            # Partial viz tier trimming on live L4
            with eng_r.open_session(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                world=world_const, seconds=0.025, precomputed_tapes=det_tapes_r,
                tier="viz", viz_stride=2, kernel_mode=km,
            ) as s_viz:
                s_viz.step(None, n_frames=2)
                r_viz = s_viz.finish(require_complete=False)
            assert r_viz.viz_frames is not None and r_viz.viz_frames.shape[1] == 2
            assert r_viz.viz_times_s is not None and r_viz.viz_times_s.shape == (2,)
            assert np.all(np.isfinite(r_viz.viz_frames))

            # Complete 4/4 session exports replayable tape matching monolithic 0-ULP
            with eng_r.open_session(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                world=world_const, seconds=0.025, precomputed_tapes=det_tapes_r,
                tier="forensic", record_direction_tape=True,
                record_command_schedules=True, kernel_mode=km,
            ) as s_full:
                s_full.step(None, n_frames=2)
                s_full.step(None, n_frames=2)
                res_full = s_full.finish()
            assert res_full.direction_tape is not None and res_full.direction_tape.complete is True
            assert res_full.metadata["partial_run"] is False
            assert res_full.metadata["direction_tape_suppressed"] is False
            assert np.array_equal(res_full.final_view, ref_r.final_view)
            assert np.array_equal(res_full.final_x, ref_r.final_x)
            assert np.array_equal(res_full.final_delta, ref_r.final_delta)
            for b_i in range(4):
                assert np.array_equal(
                    res_full.direction_tape.tapes[b_i], ref_r.direction_tape.tapes[b_i]
                )
            rep_full = eng_r.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
                world=world_const, seconds=0.025, precomputed_tapes=det_tapes_r,
                direction_tape=res_full.direction_tape, tier="study", kernel_mode=km,
            )
            assert np.array_equal(rep_full.final_view, ref_r.final_view)
            assert np.array_equal(rep_full.final_x, ref_r.final_x)
            assert np.array_equal(rep_full.final_delta, ref_r.final_delta)

    # =========================================================================
    # 5. Stage 5 Wave 2B.4: Per-cell rank-2 initial states (Hooks A+B+C+D)
    #    0-ULP parity vs individual B=1 runs + open_session + rank-2 audit_batch
    # =========================================================================
    from cells.execution.cuda_fused.hooks import _effective_hinge_stiffness

    with FusedCudaEngine(
        ir_w1, default_world=world_const, fmad=False, auto_warp_max_batch=0, cache_dir=cache
    ) as eng_w2b:
        assert ir_w1.discrete_jumps is not None and ir_w1.stokes_pivot is not None
        dj_w1 = ir_w1.discrete_jumps
        sx_2d = np.repeat(ir_w1.signal0[None, :], 4, axis=0)
        sd_2d = np.repeat(ir_w1.start_delta[None, :], 4, axis=0)
        cp_2d = np.repeat(dj_w1.initial_copies[None, :], 4, axis=0)
        # Vary per-cell chemical state, pools, discrete copies, rings, tangents, & pivot shapes
        ring_set = set(range(ir_w1.signal_roles.ring_first, ir_w1.signal_roles.ring_first + 15))
        jump_set = set(int(i) for i in dj_w1.species_indices.tolist())
        non_special = [
            i for i in range(ir_w1.n_internal) if i not in ring_set and i not in jump_set
        ]
        for bi in range(4):
            sx_2d[bi, non_special[0]] *= 1.0 + 0.04 * (bi - 1.5)
            sd_2d[bi, 0] += 0.008 * (bi - 1.5)
            cp_2d[bi, 0] = int(dj_w1.initial_copies[0]) + bi
            sx_2d[bi, int(dj_w1.species_indices[0])] += float(bi) * float(dj_w1.molecule_quantum_uM)
        rings_2d = np.array(
            [[0, 0, 0, 0, 0], [1, 0, 1, 0, 0], [0, 1, 0, 1, 1], [1, 1, 1, 1, 1]],
            dtype=np.int32,
        )
        h_w1 = philox_initial_headings(np.asarray(keys, dtype=np.uint64))
        tan_2d = np.empty((4, 3), dtype=np.float64)
        for bi in range(4):
            ax = np.array([0.0, 0.0, 1.0]) if abs(h_w1[bi, 2]) < 0.8 else np.array([0.0, 1.0, 0.0])
            e1 = np.cross(h_w1[bi], ax)
            e1 = e1 / np.linalg.norm(e1)
            e2 = np.cross(h_w1[bi], e1)
            ang = 0.35 * bi + 0.2
            tan_2d[bi] = math.cos(ang) * e1 + math.sin(ang) * e2
        shape_2d = np.array(
            [[0.0, 0.0], [0.015, -0.01], [-0.02, 0.025], [0.03, 0.012]],
            dtype=np.float64,
        )
        k_eff_w1 = _effective_hinge_stiffness(ir_w1.stokes_pivot)
        seed_el_w1 = 0.5 * k_eff_w1 * np.sum(shape_2d**2, axis=1) * float(ir_w1.capacitor.kb_pJ)

        for km in ("warp", "thread"):
            r_batch = eng_w2b.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                world=world_const, seconds=0.025,
                seed_x=sx_2d, seed_delta=sd_2d, initial_ring_states=rings_2d,
                seed_jump_copies=cp_2d, initial_tangent=tan_2d, initial_pivot_shape=shape_2d,
                tier="study", kernel_mode=km, use_cuda_graph=False,
            )
            # 0-ULP parity against 4 independent B=1 single-cell runs
            for bi in range(4):
                r_one = eng_w2b.run_trajectories(
                    keys=[keys[bi]], signs=[0], policies=[PolicyMode.REVERSIBLE_MARK_SWITCH],
                    world=world_const, seconds=0.025,
                    seed_x=sx_2d[bi], seed_delta=sd_2d[bi], initial_ring_states=rings_2d[bi],
                    seed_jump_copies=cp_2d[bi], initial_tangent=tan_2d[bi],
                    initial_pivot_shape=shape_2d[bi],
                    tier="study", kernel_mode=km, use_cuda_graph=False,
                )
                assert np.array_equal(r_batch.final_view[bi : bi + 1], r_one.final_view)
                assert np.array_equal(r_batch.final_x[bi : bi + 1], r_one.final_x)
                assert np.array_equal(r_batch.final_delta[bi : bi + 1], r_one.final_delta)
                assert np.array_equal(r_batch.final_cycles[bi : bi + 1], r_one.final_cycles)
                assert np.array_equal(r_batch.final_extents[bi : bi + 1], r_one.final_extents)
                assert np.array_equal(r_batch.final_pivot_aux[bi : bi + 1], r_one.final_pivot_aux)
                assert np.array_equal(
                    r_batch.final_jump_copies[bi : bi + 1], r_one.final_jump_copies
                )
                assert np.array_equal(
                    r_batch.final_ring_states[bi : bi + 1], r_one.final_ring_states
                )

            # 0-ULP parity via persistent FusedCudaSession with rank-2 initial states
            with eng_w2b.open_session(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                world=world_const, seconds=0.025,
                seed_x=sx_2d, seed_delta=sd_2d, initial_ring_states=rings_2d,
                seed_jump_copies=cp_2d, initial_tangent=tan_2d, initial_pivot_shape=shape_2d,
                tier="study", kernel_mode=km,
            ) as sess_r2:
                sess_r2.step(None, n_frames=2)
                sess_r2.step(None, n_frames=2)
                r_sess_r2 = sess_r2.finish()
            assert np.array_equal(r_sess_r2.final_view, r_batch.final_view)
            assert np.array_equal(r_sess_r2.final_x, r_batch.final_x)
            assert np.array_equal(r_sess_r2.final_delta, r_batch.final_delta)
            assert np.array_equal(r_sess_r2.final_pivot_aux, r_batch.final_pivot_aux)
            assert np.array_equal(r_sess_r2.final_jump_copies, r_batch.final_jump_copies)
            assert np.array_equal(r_sess_r2.final_ring_states, r_batch.final_ring_states)

            # Independent rank-2 conservation & free-energy audit
            aud_2b4 = ir_w1.audit_batch(
                sx_2d, sd_2d, r_batch.final_view, r_batch.final_delta, r_batch.final_x,
                r_batch.final_extents, final_cycles=r_batch.final_cycles,
                mode="study", view_row=VIEW_ROW,
                hinge_heat_pJ=r_batch.final_hinge_heat_pJ,
                elastic_storage_pJ=r_batch.final_elastic_storage_pJ,
                seed_elastic_storage_pJ=seed_el_w1,
                switch_heat_pJ=r_batch.final_switch_heat_pJ,
                switch_dG_pJ=r_batch.final_switch_dG_pJ,
                final_jump_copies=r_batch.final_jump_copies,
                seed_jump_copies=cp_2d,
            )
            assert aud_2b4.passed and aud_2b4.max_world_pJ < 1e-14
            assert aud_2b4.max_jump_copy_err == 0
            assert aud_2b4.max_mechanical_work_pJ is not None
            assert aud_2b4.max_mechanical_work_pJ < 1e-13
            assert aud_2b4.max_switch_work_pJ is not None
            assert aud_2b4.max_switch_work_pJ < 1e-14

        # 2B.6 Zero-SMEM sparse sample_frames on Hooks A+B+C+D (default all 9 + opt-in subset +
        # 0-ULP default invariance + rank-2 checkpoint restart conservation)
        for km in ("warp", "thread"):
            r_no_sf = eng_w2b.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                world=world_const, seconds=0.025, tier="study", kernel_mode=km,
            )
            r_sf = eng_w2b.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                world=world_const, seconds=0.025, tier="study",
                sample_frames=[0, 2, 4], kernel_mode=km,
            )
            assert np.array_equal(r_sf.final_view, r_no_sf.final_view)
            assert np.array_equal(r_sf.final_x, r_no_sf.final_x)
            assert np.array_equal(r_sf.final_delta, r_no_sf.final_delta)
            assert np.array_equal(r_sf.final_jump_copies, r_no_sf.final_jump_copies)
            assert r_sf.sample_frames is not None and np.array_equal(r_sf.sample_frames, [0, 2, 4])
            assert r_sf.sample_view is not None and r_sf.sample_delta is not None
            assert r_sf.sample_x is not None and r_sf.sample_rings is not None
            assert r_sf.sample_copies is not None and r_sf.sample_cycles is not None
            assert r_sf.sample_extents is not None and r_sf.sample_tangent is not None
            assert r_sf.sample_pivot_shape is not None
            # Terminal sample slot (frame 4 == n_frames) matches final outputs to 0-ULP!
            assert np.array_equal(r_sf.sample_view[:, 2, :], r_sf.final_view)
            assert np.array_equal(r_sf.sample_delta[:, 2, :], r_sf.final_delta)
            assert np.array_equal(r_sf.sample_x[:, 2, :], r_sf.final_x)
            assert np.array_equal(r_sf.sample_rings[:, 2, :], r_sf.final_ring_states)
            assert np.array_equal(r_sf.sample_copies[:, 2, :], r_sf.final_jump_copies)
            assert np.array_equal(r_sf.sample_cycles[:, 2, :], r_sf.final_cycles)
            assert np.array_equal(r_sf.sample_extents[:, 2, :], r_sf.final_extents)
            assert np.array_equal(r_sf.sample_pivot_shape[:, 2, :], r_sf.final_pivot_aux[:, :2])
            tx_c = VIEW_ROW["tx"]
            assert np.array_equal(r_sf.sample_tangent[:, 2, :], r_sf.final_view[:, tx_c : tx_c + 3])

            # Opt-in subset allocates only requested fields; omitted fields stay None
            r_sub = eng_w2b.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                world=world_const, seconds=0.025, tier="study",
                sample_frames=[0, 2, 4], sample_fields=("x", "delta", "rings", "copies"),
                kernel_mode=km,
            )
            assert r_sub.sample_view is None and r_sub.sample_cycles is None
            assert r_sub.sample_extents is None and r_sub.sample_tangent is None
            assert r_sub.sample_pivot_shape is None
            assert np.array_equal(r_sub.sample_x, r_sf.sample_x)
            assert np.array_equal(r_sub.sample_delta, r_sf.sample_delta)
            assert np.array_equal(r_sub.sample_rings, r_sf.sample_rings)
            assert np.array_equal(r_sub.sample_copies, r_sf.sample_copies)

            # Mid-run checkpoint restart from frame 2 using ALL 6 rank-2 states passes study audit
            hx_c = VIEW_ROW["hx"]
            mid_tapes = eng_w2b.generate_tapes_gpu(
                keys, 0.0125, PhiloxTapeSpec(
                    bound_rate_s=float(ir_w1.switch_rings.entry_bound_rate_s),
                    exit_bound_rate_s=float(ir_w1.switch_rings.exit_bound_rate_s),
                    n_shafts=ir_w1.n_shafts,
                )
            )
            mid_tapes_h = PrecomputedTapes(
                headings=r_sf.sample_view[:, 1, hx_c : hx_c + 3].copy(),
                marks=mid_tapes.marks, kicks=mid_tapes.kicks, noise=mid_tapes.noise,
                bound_rate_s=mid_tapes.bound_rate_s, exit_bound_rate_s=mid_tapes.exit_bound_rate_s,
                event_mode="reversible", n_shafts=ir_w1.n_shafts,
                issue_dt_s=0.0125, n_issues=1, duration_s=0.0125,
            )
            r_ckpt = eng_w2b.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                world=world_const, seconds=0.0125, precomputed_tapes=mid_tapes_h,
                seed_x=r_sf.sample_x[:, 1, :], seed_delta=r_sf.sample_delta[:, 1, :],
                initial_ring_states=r_sf.sample_rings[:, 1, :],
                seed_jump_copies=r_sf.sample_copies[:, 1, :],
                initial_tangent=r_sf.sample_tangent[:, 1, :],
                initial_pivot_shape=r_sf.sample_pivot_shape[:, 1, :],
                tier="study", kernel_mode=km,
            )
            mid_el = (
                0.5 * k_eff_w1 * np.sum(r_sf.sample_pivot_shape[:, 1, :] ** 2, axis=1)
                * float(ir_w1.capacitor.kb_pJ)
            )
            aud_ckpt = ir_w1.audit_batch(
                r_sf.sample_x[:, 1, :], r_sf.sample_delta[:, 1, :],
                r_ckpt.final_view, r_ckpt.final_delta, r_ckpt.final_x,
                r_ckpt.final_extents, final_cycles=r_ckpt.final_cycles,
                mode="study", view_row=VIEW_ROW,
                hinge_heat_pJ=r_ckpt.final_hinge_heat_pJ,
                elastic_storage_pJ=r_ckpt.final_elastic_storage_pJ,
                seed_elastic_storage_pJ=mid_el,
                switch_heat_pJ=r_ckpt.final_switch_heat_pJ,
                switch_dG_pJ=r_ckpt.final_switch_dG_pJ,
                final_jump_copies=r_ckpt.final_jump_copies,
                seed_jump_copies=r_sf.sample_copies[:, 1, :],
            )
            assert aud_ckpt.passed and aud_ckpt.max_world_pJ < 1e-14
            assert aud_ckpt.max_jump_copy_err == 0
            assert aud_ckpt.max_mechanical_work_pJ is not None
            assert aud_ckpt.max_mechanical_work_pJ < 1e-13

    # =========================================================================
    # 6. Stage 5 Wave 2B.6: Exchange-Hz bath_tape_uM, bath_tape_window, &
    #    record_exch_bath (1280 Hz & 2560 Hz, thread & warp, CHEBYSHEV_LOOKUP)
    # =========================================================================
    with FusedCudaEngine(base, default_world=world_slope, fmad=True, cache_dir=cache) as eng_bt:
        exp_c = VIEW_ROW["exposure_uM_s"]
        held_c = VIEW_ROW["held_uM"]
        lvl4 = np.array(
            [
                [30.0, 22.0, 10.0, 16.0],
                [14.0, 28.0, 18.0, 12.0],
                [25.0, 15.0, 20.0, 30.0],
                [10.0, 10.0, 26.0, 26.0],
            ],
            dtype=np.float64,
        )
        for bath_div in (1, 2):  # 1280 Hz & 2560 Hz
            exch_pf = 8 * bath_div
            n_tot_ex = 4 * exch_pf
            exch_dt_s = 0.025 / n_tot_ex
            bt_frame_const = np.ascontiguousarray(np.repeat(lvl4, exch_pf, axis=1))
            for km in ("thread", "warp"):
                ref_lv = eng_bt.run_trajectories(
                    keys=keys, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                    world=None, levels=lvl4, seconds=0.025, bath=bath_div,
                    tier="study", record_command_schedules=True, kernel_mode=km,
                )
                got_bt = eng_bt.run_trajectories(
                    keys=keys, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                    world=None, bath_tape_uM=bt_frame_const, record_exch_bath=True,
                    seconds=0.025, bath=bath_div,
                    tier="study", record_command_schedules=True, kernel_mode=km,
                )
                assert np.array_equal(got_bt.final_view, ref_lv.final_view)
                assert np.array_equal(got_bt.final_x, ref_lv.final_x)
                assert np.array_equal(got_bt.final_delta, ref_lv.final_delta)
                assert np.array_equal(got_bt.final_cycles, ref_lv.final_cycles)
                assert np.array_equal(got_bt.final_extents, ref_lv.final_extents)
                assert np.array_equal(got_bt.applied, ref_lv.applied)
                assert got_bt.exch_bath_uM is not None
                assert got_bt.exch_bath_uM.shape == (4, n_tot_ex + 1)
                assert np.array_equal(
                    got_bt.exch_bath_uM[:, :-1], (bt_frame_const * 0.001) * 1000.0
                )
                assert np.allclose(
                    got_bt.exch_bath_uM[:, :-1], bt_frame_const, rtol=1e-14, atol=1e-14
                )
                assert np.array_equal(got_bt.exch_bath_uM[:, -1], got_bt.final_view[:, held_c])
                exp_recon = np.sum(got_bt.exch_bath_uM[:, :-1], axis=1) * exch_dt_s
                assert np.allclose(exp_recon, got_bt.final_view[:, exp_c], rtol=0.0, atol=1e-12)

            # Sub-frame modulation at 2560 Hz (bath=2): varies within each 160-Hz frame
            if bath_div == 2:
                t_idx = np.arange(n_tot_ex, dtype=np.float64)
                phase_mod = 2.0 * math.pi * t_idx[None, :] / 16.0 + np.arange(4)[:, None]
                bt_mod = np.ascontiguousarray(18.5 + 8.0 * np.sin(phase_mod))
                for km in ("thread", "warp"):
                    r_mod = eng_bt.run_trajectories(
                        keys=keys, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                        world=None, bath_tape_uM=bt_mod, record_exch_bath=True,
                        seconds=0.025, bath=2, tier="study", kernel_mode=km,
                    )
                    assert r_mod.exch_bath_uM is not None
                    assert np.array_equal(
                        r_mod.exch_bath_uM[:, :-1], (bt_mod * 0.001) * 1000.0
                    )
                    assert np.allclose(
                        r_mod.exch_bath_uM[:, :-1], bt_mod, rtol=1e-14, atol=1e-14
                    )
                    assert np.allclose(
                        np.sum(r_mod.exch_bath_uM[:, :-1], axis=1) * exch_dt_s,
                        r_mod.final_view[:, exp_c],
                        rtol=0.0,
                        atol=1e-12,
                    )

        # Windowed bath_tape_window=(8, 24) inside spatial logistic_slope world + exact replay
        win_pulse = np.full((4, 16), 31.0, dtype=np.float64)
        for km in ("thread", "warp"):
            r_pure_sp = eng_bt.run_trajectories(
                keys=keys, signs=[1, -1, 1, -1], policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=world_slope, seconds=0.025, record_exch_bath=True,
                tier="study", kernel_mode=km,
            )
            r_win = eng_bt.run_trajectories(
                keys=keys, signs=[1, -1, 1, -1], policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=world_slope, seconds=0.025,
                bath_tape_uM=win_pulse, bath_tape_window=(8, 24), record_exch_bath=True,
                tier="study", kernel_mode=km,
            )
            assert r_pure_sp.exch_bath_uM is not None and r_win.exch_bath_uM is not None
            # Pre-window [0:8] matches pure spatial run to 0-ULP
            assert np.array_equal(r_win.exch_bath_uM[:, :8], r_pure_sp.exch_bath_uM[:, :8])
            # Inside window [8:24] matches prescribed 31.0 uM verbatim
            assert np.array_equal(r_win.exch_bath_uM[:, 8:24], (win_pulse * 0.001) * 1000.0)
            assert np.allclose(r_win.exch_bath_uM[:, 8:24], win_pulse, rtol=1e-14, atol=1e-14)
            # Post-window [24:] immediately reverts to spatial slope (< 25 uM, not stale 31 uM!)
            assert np.all(r_win.exch_bath_uM[:, 24:] < 25.0)
            # Replaying recorded exch_bath_uM[:, :-1] as full bath_tape_uM reproduces to machine eps
            r_rep_eb = eng_bt.run_trajectories(
                keys=keys, signs=[1, -1, 1, -1], policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=world_slope, seconds=0.025,
                bath_tape_uM=r_win.exch_bath_uM[:, :-1], bath_tape_window=(0, 32),
                tier="study", kernel_mode=km,
            )
            assert np.allclose(r_rep_eb.final_x, r_win.final_x, rtol=1e-13, atol=1e-13)
            assert np.allclose(r_rep_eb.final_delta, r_win.final_delta, rtol=1e-13, atol=1e-13)
            assert np.allclose(r_rep_eb.final_cycles, r_win.final_cycles, rtol=1e-13, atol=1e-13)
            assert np.allclose(r_rep_eb.final_extents, r_win.final_extents, rtol=1e-13, atol=1e-13)
            non_held = [c for c in range(r_win.final_view.shape[1]) if c != held_c]
            assert np.allclose(
                r_rep_eb.final_view[:, non_held],
                r_win.final_view[:, non_held],
                rtol=1e-13,
                atol=1e-13,
            )
            assert np.allclose(
                r_rep_eb.final_view[:, held_c],
                r_win.exch_bath_uM[:, -2],
                rtol=1e-14,
                atol=1e-14,
            )

            # CHEBYSHEV_LOOKUP command timing with bath_tape_uM matches levels to 0-ULP
            bt_cheb = np.ascontiguousarray(np.repeat(cheb_levels, 8, axis=1))
            ref_cheb_bt = eng_bt.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.CHEBYSHEV_LOOKUP] * 4,
                world=None, levels=cheb_levels, chebyshev_tables=[cheb_tbl],
                table_ids=[0, 0, 0, 0], seconds=0.025, tier="study",
                record_command_schedules=True, kernel_mode=km,
            )
            got_cheb_bt = eng_bt.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.CHEBYSHEV_LOOKUP] * 4,
                world=None, bath_tape_uM=bt_cheb, chebyshev_tables=[cheb_tbl],
                table_ids=[0, 0, 0, 0], seconds=0.025, tier="study",
                record_command_schedules=True, kernel_mode=km,
            )
            assert np.array_equal(got_cheb_bt.applied, ref_cheb_bt.applied)
            assert np.array_equal(got_cheb_bt.final_view, ref_cheb_bt.final_view)

            # Session record_exch_bath=True partial trimming: step(30, 1) -> step(None, 1)
            with eng_bt.open_session(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=WorldFieldParams.constant_bath(10.0), seconds=0.025,
                record_exch_bath=True, tier="study", kernel_mode=km,
            ) as s_eb:
                s_eb.step(bath_uM=30.0, n_frames=1)
                s_eb.step(bath_uM=None, n_frames=1)
                r_s_eb = s_eb.finish(require_complete=False)
            assert r_s_eb.exch_bath_uM is not None and r_s_eb.exch_bath_uM.shape == (4, 17)
            assert np.allclose(r_s_eb.exch_bath_uM[:, :8], 30.0, rtol=0.0, atol=1e-12)
            assert np.allclose(r_s_eb.exch_bath_uM[:, 8:], 10.0, rtol=0.0, atol=1e-12)

    # =========================================================================
    # 7. Stage 5 Wave 2B.6: Separate native vs imposed switch outputs under
    #    decoupled_native_ring=True (run_trajectories + open_session)
    # =========================================================================
    with FusedCudaEngine(ir_conf, default_world=world_const, fmad=True, cache_dir=cache) as eng_d:
        m_base = VIEW_ROW["motor0"]
        for km in ("thread", "warp"):
            ref_nat = eng_d.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                world=world_const, seconds=0.025, precomputed_tapes=det_tapes_r,
                tier="study", record_direction_tape=True, kernel_mode=km,
            )
            assert ref_nat.direction_tape is not None
            # Build an imposed tape strictly different from native decisions (all-zero no-switch!)
            zero_imp_dt = DirectionTapeBundle(
                tapes=tuple(np.zeros(len(t), dtype=np.int32) for t in ref_nat.direction_tape.tapes),
                bound_rate_s=ref_nat.direction_tape.bound_rate_s,
                exit_bound_rate_s=ref_nat.direction_tape.exit_bound_rate_s,
                n_shafts=ns,
                event_mode="reversible",
                issue_dt_s=0.0125,
                n_issues=2,
                duration_s=0.025,
                event_schedules=ref_nat.direction_tape.event_schedules,
            )
            res_dec = eng_d.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
                world=world_const, seconds=0.025, precomputed_tapes=det_tapes_r,
                direction_tape=zero_imp_dt, record_direction_tape=True,
                decoupled_native_ring=True, tier="study", kernel_mode=km,
            )
            assert res_dec.direction_tape is not None
            assert res_dec.native_direction_tape is not None
            assert res_dec.final_native_ring_states is not None
            # Imposed mechanical motors stayed at 0 (CCW) while native switched cleanly!
            assert np.all(res_dec.final_view[:, m_base : m_base + ns] == 0.0)
            nat_expected_motors = (ref_nat.final_view[:, m_base : m_base + ns] != 0.0).astype(
                np.int32
            )
            assert np.any(nat_expected_motors != 0)
            assert np.array_equal(res_dec.final_native_ring_states, nat_expected_motors)
            for bi in range(4):
                assert np.all(res_dec.direction_tape.tapes[bi] == 0)
                assert np.array_equal(
                    res_dec.native_direction_tape.tapes[bi], ref_nat.direction_tape.tapes[bi]
                )
            # Replaying native_direction_tape reproduces ref_nat to 0-ULP!
            rep_nat = eng_d.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
                world=world_const, seconds=0.025, precomputed_tapes=det_tapes_r,
                direction_tape=res_dec.native_direction_tape, tier="study", kernel_mode=km,
            )
            assert np.array_equal(rep_nat.final_view, ref_nat.final_view)
            assert np.array_equal(rep_nat.final_x, ref_nat.final_x)

            # Session: complete exports both tapes + native rings; partial suppresses BOTH tapes
            with eng_d.open_session(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
                world=world_const, seconds=0.025, precomputed_tapes=det_tapes_r,
                direction_tape=zero_imp_dt, record_direction_tape=True,
                decoupled_native_ring=True, tier="study", kernel_mode=km,
            ) as s_dec_full:
                s_dec_full.step(None, n_frames=4)
                r_s_dec = s_dec_full.finish()
            assert r_s_dec.native_direction_tape is not None
            assert np.array_equal(r_s_dec.final_native_ring_states, nat_expected_motors)
            for bi in range(4):
                assert np.array_equal(
                    r_s_dec.native_direction_tape.tapes[bi], ref_nat.direction_tape.tapes[bi]
                )
            with eng_d.open_session(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
                world=world_const, seconds=0.025, precomputed_tapes=det_tapes_r,
                direction_tape=zero_imp_dt, record_direction_tape=True,
                decoupled_native_ring=True, tier="study", kernel_mode=km,
            ) as s_dec_part:
                s_dec_part.step(None, n_frames=1)
                r_s_dp = s_dec_part.finish(require_complete=False)
            assert r_s_dp.direction_tape is None and r_s_dp.native_direction_tape is None

    # =========================================================================
    # 8. Stage 5 Wave 2B.4 + 2B.6: Lossless viscoelastic Hook B checkpoint
    #    restart (sample_frames -> 2B.4 initial_tangent + initial_pivot_shape)
    # =========================================================================
    ir_bv = _make_hook_b_ir(base, viscoelastic=True)
    assert ir_bv.stokes_pivot is not None
    k_eff_bv = _effective_hinge_stiffness(ir_bv.stokes_pivot)
    with FusedCudaEngine(ir_bv, default_world=world_const, fmad=False, cache_dir=cache) as eng_bv:
        tspec_bv = PhiloxTapeSpec(bound_rate_s=12.0, n_shafts=ir_bv.n_shafts)
        t_bv_full = eng_bv.generate_tapes_gpu(keys, 0.025, tspec_bv)
        # Enter shaft 0 at t=2 ms, return CCW at t=8 ms -> non-zero viscoelastic shape & rotated
        # tangent at frame 2 (t=12.5 ms) with cw=0 and free_time=0; second half at t=16 ms (3.5 ms)
        mk_bv_full = [
            np.array(
                [
                    [0.002, 0.0, 1.0, 0.0, 0.14, 1.0, 0.5],
                    [0.008, 0.0, -1.0, 0.0, 0.14, 1.0, 0.5],
                    [0.016, 1.0, 1.0, 0.0, 0.14, 1.0, 0.5],
                ],
                dtype=np.float64,
            )
            for _ in range(4)
        ]
        pre_bv_full = PrecomputedTapes(
            headings=t_bv_full.headings.copy(), marks=mk_bv_full,
            kicks=t_bv_full.kicks.copy(), noise=t_bv_full.noise.copy(),
            bound_rate_s=12.0, event_mode="baseline", n_shafts=ir_bv.n_shafts,
            issue_dt_s=0.0125, n_issues=2, duration_s=0.025,
        )
        hx_c = VIEW_ROW["hx"]
        x_c = VIEW_ROW["x"]
        for km in ("thread", "warp"):
            r_mono = eng_bv.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=world_const, seconds=0.025, precomputed_tapes=pre_bv_full,
                sample_frames=[0, 2, 4], tier="study", kernel_mode=km, exact_log=True,
            )
            assert r_mono.sample_x is not None and r_mono.sample_delta is not None
            assert r_mono.sample_view is not None and r_mono.sample_tangent is not None
            assert r_mono.sample_pivot_shape is not None
            assert r_mono.sample_cycles is not None and r_mono.sample_extents is not None
            # Confirm midpoint viscoelastic shape is strictly non-zero!
            assert float(np.max(np.abs(r_mono.sample_pivot_shape[:, 1, :]))) > 1e-4

            mk_bv_half2 = [
                np.array([[0.016 - 0.0125, 1.0, 1.0, 0.0, 0.14, 1.0, 0.5]], dtype=np.float64)
                for _ in range(4)
            ]
            pre_bv_half2 = PrecomputedTapes(
                headings=r_mono.sample_view[:, 1, hx_c : hx_c + 3].copy(),
                marks=mk_bv_half2,
                kicks=t_bv_full.kicks[:, 1:].copy(),
                noise=t_bv_full.noise[:, 1:].copy(),
                bound_rate_s=12.0, event_mode="baseline", n_shafts=ir_bv.n_shafts,
                issue_dt_s=0.0125, n_issues=1, duration_s=0.0125,
            )
            r_cont = eng_bv.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=world_const, seconds=0.0125, precomputed_tapes=pre_bv_half2,
                seed_x=r_mono.sample_x[:, 1, :], seed_delta=r_mono.sample_delta[:, 1, :],
                initial_tangent=r_mono.sample_tangent[:, 1, :],
                initial_pivot_shape=r_mono.sample_pivot_shape[:, 1, :],
                tier="study", kernel_mode=km, exact_log=True,
            )
            assert np.allclose(r_cont.final_x, r_mono.final_x, rtol=0.0, atol=1e-13)
            assert np.allclose(r_cont.final_delta, r_mono.final_delta, rtol=0.0, atol=1e-13)
            assert np.allclose(
                r_cont.final_pivot_aux[:, :3], r_mono.final_pivot_aux[:, :3], rtol=0.0, atol=1e-13
            )
            assert np.allclose(
                r_cont.final_view[:, hx_c : hx_c + 6],
                r_mono.final_view[:, hx_c : hx_c + 6],
                rtol=0.0,
                atol=1e-13,
            )
            mono_disp = (
                r_mono.final_view[:, x_c : x_c + 3] - r_mono.sample_view[:, 1, x_c : x_c + 3]
            )
            assert np.allclose(
                r_cont.final_view[:, x_c : x_c + 3], mono_disp, rtol=0.0, atol=1e-12
            )
            assert np.allclose(
                r_cont.final_cycles,
                r_mono.final_cycles - r_mono.sample_cycles[:, 1, :],
                rtol=0.0,
                atol=1e-13,
            )
            assert np.allclose(
                r_cont.final_extents,
                r_mono.final_extents - r_mono.sample_extents[:, 1, :],
                rtol=0.0,
                atol=1e-13,
            )
            # Mechanical work & world energy closure with non-zero seed_elastic_storage_pJ!
            mid_el_bv = (
                0.5 * k_eff_bv * np.sum(r_mono.sample_pivot_shape[:, 1, :] ** 2, axis=1)
                * float(ir_bv.capacitor.kb_pJ)
            )
            aud_bv = ir_bv.audit_batch(
                r_mono.sample_x[:, 1, :], r_mono.sample_delta[:, 1, :],
                r_cont.final_view, r_cont.final_delta, r_cont.final_x,
                r_cont.final_extents, final_cycles=r_cont.final_cycles,
                mode="study", view_row=VIEW_ROW,
                hinge_heat_pJ=r_cont.final_hinge_heat_pJ,
                elastic_storage_pJ=r_cont.final_elastic_storage_pJ,
                seed_elastic_storage_pJ=mid_el_bv,
            )
            assert aud_bv.passed and aud_bv.max_world_pJ < 1e-14
            assert aud_bv.max_mechanical_work_pJ is not None
            assert aud_bv.max_mechanical_work_pJ < 1e-13
            # Zeroing initial_pivot_shape diverges cleanly, proving shape is live in physics
            r_zero_sh = eng_bv.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=world_const, seconds=0.0125, precomputed_tapes=pre_bv_half2,
                seed_x=r_mono.sample_x[:, 1, :], seed_delta=r_mono.sample_delta[:, 1, :],
                initial_tangent=r_mono.sample_tangent[:, 1, :],
                initial_pivot_shape=np.zeros((4, 2), dtype=np.float64),
                tier="study", kernel_mode=km, exact_log=True,
            )
            sh_diff = r_zero_sh.final_pivot_aux[:, :2] - r_mono.final_pivot_aux[:, :2]
            assert float(np.max(np.abs(sh_diff))) > 1e-5

    # =========================================================================
    # 9. Stage 5 Wave 3 (2B.5): Live L4 40 cooperative ring-binding jump channels
    #    (rk3_simpson + fmad=False + +1e5 offset + zero_cw_empty_lock + rank-2
    #    decoupled + session 0-ULP + study audit < 1e-15 pJ + ERR 28 fail-closed)
    # =========================================================================
    ir_w3 = _make_coop_ring_jump_ir(
        base,
        chemistry_integrator="rk3_simpson",
        remainder_mode="evolving",
        refresh_rate_s=24.0,
        ring_weight_offset=1.0e5,
    )
    assert ir_w3.verify().ok, ir_w3.verify().errors
    assert ir_w3.discrete_jumps is not None and ir_w3.switch_rings is not None
    rf_w3 = ir_w3.signal_roles.ring_first
    ex0_w3 = ir_w3.signal_roles.exchange_first
    q_w3 = ir_w3.discrete_jumps.molecule_quantum_uM
    cap_w3 = ir_w3.switch_rings.max_ring_sites

    with FusedCudaEngine(ir_w3, default_world=world_const, fmad=False, cache_dir=cache) as eng_w3:
        assert eng_w3.warp_smem_bytes <= 12288
        assert eng_w3.get_warp_occupancy(track_extents=True, fast_log=False) >= 8
        warn_w3 = [
            ln
            for ln in (eng_w3.ptxas_diagnostics.raw_log or "").splitlines()
            if "warning" in ln.lower() and "ptxas info" not in ln.lower()
        ]
        assert warn_w3 == []

        r3_th = eng_w3.run_trajectories(
            keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
            world=world_const, seconds=0.05, tier="study", record_direction_tape=True,
            max_jump_log=128, max_thinned_log=128, kernel_mode="thread",
        )
        r3_wp = eng_w3.run_trajectories(
            keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
            world=world_const, seconds=0.05, tier="study", record_direction_tape=True,
            max_jump_log=128, max_thinned_log=128, kernel_mode="warp",
        )
        assert r3_wp.final_jump_stats is not None and r3_wp.final_switch_stats is not None
        assert int(np.sum(r3_wp.final_jump_stats[:, 2])) > 0
        assert int(np.sum(r3_wp.final_switch_stats[:, 2])) > 0
        assert float(np.max(r3_wp.final_switch_stats[:, 3])) > 0.0
        assert float(np.max(r3_wp.final_switch_stats[:, 4])) > 0.0
        assert np.array_equal(
            r3_th.final_x[:, rf_w3 : rf_w3 + 15], r3_wp.final_x[:, rf_w3 : rf_w3 + 15]
        )
        assert np.array_equal(r3_th.final_jump_copies, r3_wp.final_jump_copies)
        assert np.array_equal(r3_th.final_jump_stats, r3_wp.final_jump_stats)
        assert np.array_equal(r3_th.final_switch_stats, r3_wp.final_switch_stats)
        assert np.array_equal(r3_th.final_ring_states, r3_wp.final_ring_states)
        assert np.array_equal(r3_th.final_switch_heat_pJ, r3_wp.final_switch_heat_pJ)
        assert np.array_equal(r3_th.final_switch_dG_pJ, r3_wp.final_switch_dG_pJ)
        assert np.allclose(r3_th.final_view, r3_wp.final_view, rtol=1e-14, atol=1e-14)
        assert np.allclose(r3_th.final_x, r3_wp.final_x, rtol=1e-14, atol=1e-14)

        # Persistent session 0-ULP parity on warp
        with eng_w3.open_session(
            keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
            world=world_const, seconds=0.05, tier="study", record_direction_tape=True,
            max_jump_log=128, max_thinned_log=128, kernel_mode="warp",
        ) as s_w3:
            s_w3.step(None, n_frames=1)
            s_w3.step(None, n_frames=3)
            while s_w3.remaining_frames > 0:
                s_w3.step(None, n_frames=min(2, s_w3.remaining_frames))
            r3_ses = s_w3.finish()
        assert np.array_equal(r3_ses.final_view, r3_wp.final_view)
        assert np.array_equal(r3_ses.final_x, r3_wp.final_x)
        assert np.array_equal(r3_ses.final_ring_states, r3_wp.final_ring_states)
        assert np.array_equal(r3_ses.final_switch_dG_pJ, r3_wp.final_switch_dG_pJ)

        aud_w3 = ir_w3.audit_batch(
            ir_w3.signal0, ir_w3.start_delta, r3_wp.final_view, r3_wp.final_delta,
            r3_wp.final_x, r3_wp.final_extents, final_cycles=r3_wp.final_cycles,
            mode="study", view_row=VIEW_ROW,
            hinge_heat_pJ=r3_wp.final_hinge_heat_pJ,
            elastic_storage_pJ=r3_wp.final_elastic_storage_pJ,
            switch_heat_pJ=r3_wp.final_switch_heat_pJ,
            switch_dG_pJ=r3_wp.final_switch_dG_pJ,
            final_jump_copies=r3_wp.final_jump_copies,
            final_ring_states=r3_wp.final_ring_states,
        )
        assert aud_w3.passed and aud_w3.max_world_pJ < 1e-15
        assert aud_w3.max_switch_work_pJ is not None and aud_w3.max_switch_work_pJ < 1e-15
        assert aud_w3.max_jump_copy_err == 0

        # Reuse SAME engine for zero_cw_empty_lock + rank-2 decoupled_native_ring!
        tspec_w3 = PhiloxTapeSpec(
            bound_rate_s=ir_w3.switch_rings.entry_bound_rate_s,
            exit_bound_rate_s=ir_w3.switch_rings.exit_bound_rate_s,
            n_shafts=ns,
        )
        t_w3 = eng_w3.generate_tapes_gpu(keys, 0.05, tspec_w3)
        pre_zm_w3 = PrecomputedTapes(
            headings=t_w3.headings.copy(),
            marks=[np.zeros((0, 7), dtype=np.float64) for _ in range(4)],
            kicks=t_w3.kicks.copy(), noise=t_w3.noise.copy(),
            bound_rate_s=ir_w3.switch_rings.entry_bound_rate_s,
            exit_bound_rate_s=ir_w3.switch_rings.exit_bound_rate_s,
            event_mode="reversible", n_shafts=ns, issue_dt_s=0.0125, n_issues=4, duration_s=0.05,
        )
        sx_emp = np.repeat(ir_w3.signal0[None, :], 4, axis=0)
        for sh_e in range(ns):
            sx_emp[:, rf_w3 + 3 * sh_e + 0] = float(cap_w3) * q_w3
            sx_emp[:, rf_w3 + 3 * sh_e + 1] = 0.0
            sx_emp[:, rf_w3 + 3 * sh_e + 2] = 0.0
        cw_r_w3 = np.ones((4, ns), dtype=np.int32)
        for km in ("thread", "warp"):
            r_lk_w3 = eng_w3.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                world=world_const, seconds=0.05, precomputed_tapes=pre_zm_w3,
                seed_x=sx_emp, initial_ring_states=cw_r_w3, tier="study", kernel_mode=km,
            )
            assert np.array_equal(
                r_lk_w3.final_x[:, rf_w3 : rf_w3 + 15], sx_emp[:, rf_w3 : rf_w3 + 15]
            )
            assert np.all(r_lk_w3.final_extents[:, ex0_w3 : ex0_w3 + 20] == 0.0)
            assert np.array_equal(r_lk_w3.final_ring_states, cw_r_w3)
            assert r_lk_w3.final_switch_stats is not None
            assert np.all(r_lk_w3.final_switch_stats[:, 0] == 0.0)
            assert np.all(r_lk_w3.final_switch_stats[:, 1] == 0.0)
            assert np.all(r_lk_w3.final_switch_stats[:, 2] > 0.0)
            assert np.all(r_lk_w3.final_switch_stats[:, 3:5] == 0.0)

        sx_r2 = np.repeat(ir_w3.signal0[None, :], 4, axis=0)
        ir_r2_st = np.array(
            [[0, 1, 0, 1, 0], [1, 0, 1, 0, 1], [0, 0, 1, 1, 0], [1, 1, 0, 0, 1]],
            dtype=np.int32,
        )
        for bi, (aa, bb, kk) in enumerate(((12, 12, 10), (8, 16, 10), (14, 10, 10), (6, 14, 14))):
            for sh_e in range(ns):
                sx_r2[bi, rf_w3 + 3 * sh_e + 0] = float(aa) * q_w3
                sx_r2[bi, rf_w3 + 3 * sh_e + 1] = float(bb) * q_w3
                sx_r2[bi, rf_w3 + 3 * sh_e + 2] = float(kk) * q_w3
        r_nat_w3 = eng_w3.run_trajectories(
            keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
            world=world_const, seconds=0.05, precomputed_tapes=t_w3,
            seed_x=sx_r2, initial_ring_states=ir_r2_st,
            tier="study", record_direction_tape=True, kernel_mode="warp",
        )
        assert r_nat_w3.direction_tape is not None
        z_dt_w3 = DirectionTapeBundle(
            tapes=tuple(np.zeros(len(t), dtype=np.int32) for t in r_nat_w3.direction_tape.tapes),
            bound_rate_s=r_nat_w3.direction_tape.bound_rate_s,
            exit_bound_rate_s=r_nat_w3.direction_tape.exit_bound_rate_s,
            n_shafts=ns, event_mode="reversible", issue_dt_s=0.0125, n_issues=4, duration_s=0.05,
            event_schedules=r_nat_w3.direction_tape.event_schedules,
        )
        r_d_th = eng_w3.run_trajectories(
            keys=keys, signs=[0] * 4, policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
            world=world_const, seconds=0.05, precomputed_tapes=t_w3, direction_tape=z_dt_w3,
            record_direction_tape=True, decoupled_native_ring=True,
            seed_x=sx_r2, initial_ring_states=ir_r2_st, tier="study", kernel_mode="thread",
        )
        r_d_wp = eng_w3.run_trajectories(
            keys=keys, signs=[0] * 4, policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
            world=world_const, seconds=0.05, precomputed_tapes=t_w3, direction_tape=z_dt_w3,
            record_direction_tape=True, decoupled_native_ring=True,
            seed_x=sx_r2, initial_ring_states=ir_r2_st, tier="study", kernel_mode="warp",
        )
        assert np.array_equal(
            r_d_th.final_x[:, rf_w3 : rf_w3 + 15], r_d_wp.final_x[:, rf_w3 : rf_w3 + 15]
        )
        assert np.array_equal(r_d_th.final_ring_states, r_d_wp.final_ring_states)
        assert np.array_equal(r_d_th.final_native_ring_states, r_d_wp.final_native_ring_states)
        assert np.array_equal(r_d_th.final_switch_dG_pJ, r_d_wp.final_switch_dG_pJ)
        aud_d_w3 = ir_w3.audit_batch(
            sx_r2, ir_w3.start_delta, r_d_wp.final_view, r_d_wp.final_delta,
            r_d_wp.final_x, r_d_wp.final_extents, final_cycles=r_d_wp.final_cycles,
            mode="study", view_row=VIEW_ROW,
            hinge_heat_pJ=r_d_wp.final_hinge_heat_pJ,
            elastic_storage_pJ=r_d_wp.final_elastic_storage_pJ,
            switch_heat_pJ=r_d_wp.final_switch_heat_pJ,
            switch_dG_pJ=r_d_wp.final_switch_dG_pJ,
            final_jump_copies=r_d_wp.final_jump_copies,
            initial_ring_states=ir_r2_st,
            final_ring_states=r_d_wp.final_ring_states,
            initial_motor_states=ir_r2_st,
            final_native_ring_states=r_d_wp.final_native_ring_states,
            decoupled_native_ring=True,
            policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
        )
        assert aud_d_w3.passed and aud_d_w3.max_world_pJ < 1e-15
        assert aud_d_w3.max_switch_work_pJ is not None and aud_d_w3.max_switch_work_pJ < 1e-15
        assert aud_d_w3.max_jump_copy_err == 0
        # Omitting final_native_ring_states / final_motor_states fails closed on decoupled audit
        aud_d_w3_omit = ir_w3.audit_batch(
            sx_r2, ir_w3.start_delta, r_d_wp.final_view, r_d_wp.final_delta,
            r_d_wp.final_x, r_d_wp.final_extents, final_cycles=r_d_wp.final_cycles,
            mode="study", view_row=VIEW_ROW,
            hinge_heat_pJ=r_d_wp.final_hinge_heat_pJ,
            elastic_storage_pJ=r_d_wp.final_elastic_storage_pJ,
            switch_heat_pJ=r_d_wp.final_switch_heat_pJ,
            switch_dG_pJ=r_d_wp.final_switch_dG_pJ,
            final_jump_copies=r_d_wp.final_jump_copies,
            initial_ring_states=ir_r2_st,
            final_ring_states=r_d_wp.final_ring_states,
            initial_motor_states=ir_r2_st,
            decoupled_native_ring=True,
            policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
        )
        assert not aud_d_w3_omit.passed
        assert "cooperative_ring_potential_pJ" in aud_d_w3_omit.unmeasured_checks

        # =====================================================================
        # 10. D583: initial_motor_states decoupling d0 from s0 on live L4
        #     (0-ULP None invariance, CCW launch w/ equilibrium rings, mixed
        #     rank-2 (s0, d0), thread==warp & session 0-ULP, mid-run restart,
        #     decoupled_native_ring, & audit_batch < 1e-14 pJ)
        # =====================================================================
        m0_c = VIEW_ROW["motor0"]
        cw_c = VIEW_ROW["cw"]
        # 10a. initial_motor_states=None gives 0-ULP bitwise identity with explicit d0 == s0
        r_eq_m = eng_w3.run_trajectories(
            keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
            world=world_const, seconds=0.05, precomputed_tapes=t_w3,
            seed_x=sx_r2, initial_ring_states=ir_r2_st, initial_motor_states=ir_r2_st,
            tier="study", record_direction_tape=True, kernel_mode="warp",
        )
        assert np.array_equal(r_eq_m.final_view, r_nat_w3.final_view)
        assert np.array_equal(r_eq_m.final_x, r_nat_w3.final_x)
        assert np.array_equal(r_eq_m.final_ring_states, r_nat_w3.final_ring_states)
        assert np.array_equal(r_eq_m.final_jump_copies, r_nat_w3.final_jump_copies)
        assert np.array_equal(r_eq_m.final_switch_dG_pJ, r_nat_w3.final_switch_dG_pJ)

        # 10b. CCW launch (d0=0) with equilibrium rings (s0=ir_r2_st) AND mixed rank-2 (s0, d0)
        dm_ccw = np.zeros((4, ns), dtype=np.int32)
        dm_mix = np.array(
            [[0, 0, 0, 0, 0], [0, 1, 0, 1, 0], [1, 1, 0, 0, 1], [0, 0, 1, 1, 0]],
            dtype=np.int32,
        )
        assert not np.array_equal(dm_mix, ir_r2_st)
        for dm_case in (dm_ccw, dm_mix):
            r_dm_th = eng_w3.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                world=world_const, seconds=0.05, precomputed_tapes=t_w3,
                seed_x=sx_r2, initial_ring_states=ir_r2_st, initial_motor_states=dm_case,
                tier="forensic", sample_frames=[0, 4, 8], kernel_mode="thread",
            )
            r_dm_wp = eng_w3.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                world=world_const, seconds=0.05, precomputed_tapes=t_w3,
                seed_x=sx_r2, initial_ring_states=ir_r2_st, initial_motor_states=dm_case,
                tier="forensic", sample_frames=[0, 4, 8], kernel_mode="warp",
            )
            assert r_dm_wp.frames_view is not None and r_dm_wp.sample_view is not None
            assert r_dm_wp.sample_rings is not None
            assert np.array_equal(
                r_dm_wp.frames_view[:, 0, m0_c : m0_c + ns], dm_case.astype(np.float64)
            )
            assert np.array_equal(
                r_dm_wp.sample_view[:, 0, m0_c : m0_c + ns], dm_case.astype(np.float64)
            )
            assert np.array_equal(
                r_dm_wp.frames_view[:, 0, cw_c], np.sum(dm_case, axis=1, dtype=np.float64)
            )
            assert np.array_equal(r_dm_wp.sample_rings[:, 0, :], ir_r2_st)
            assert np.array_equal(r_dm_th.final_ring_states, r_dm_wp.final_ring_states)
            assert np.array_equal(r_dm_th.final_jump_copies, r_dm_wp.final_jump_copies)
            assert np.array_equal(r_dm_th.final_switch_dG_pJ, r_dm_wp.final_switch_dG_pJ)
            assert np.allclose(r_dm_th.final_view, r_dm_wp.final_view, rtol=1e-14, atol=1e-14)
            assert np.allclose(r_dm_th.final_x, r_dm_wp.final_x, rtol=1e-14, atol=1e-14)

            with eng_w3.open_session(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                world=world_const, seconds=0.05, precomputed_tapes=t_w3,
                seed_x=sx_r2, initial_ring_states=ir_r2_st, initial_motor_states=dm_case,
                tier="study", kernel_mode="warp",
            ) as sess_dm:
                sess_dm.step(None, n_frames=3)
                sess_dm.step(None, n_frames=5)
                r_dm_ses = sess_dm.finish()
            assert np.array_equal(r_dm_ses.final_view, r_dm_wp.final_view)
            assert np.array_equal(r_dm_ses.final_x, r_dm_wp.final_x)
            assert np.array_equal(r_dm_ses.final_ring_states, r_dm_wp.final_ring_states)
            assert np.array_equal(r_dm_ses.final_jump_copies, r_dm_wp.final_jump_copies)
            assert np.array_equal(r_dm_ses.final_switch_dG_pJ, r_dm_wp.final_switch_dG_pJ)

            aud_dm = ir_w3.audit_batch(
                sx_r2, ir_w3.start_delta, r_dm_wp.final_view, r_dm_wp.final_delta,
                r_dm_wp.final_x, r_dm_wp.final_extents, final_cycles=r_dm_wp.final_cycles,
                mode="study", view_row=VIEW_ROW,
                hinge_heat_pJ=r_dm_wp.final_hinge_heat_pJ,
                elastic_storage_pJ=r_dm_wp.final_elastic_storage_pJ,
                switch_heat_pJ=r_dm_wp.final_switch_heat_pJ,
                switch_dG_pJ=r_dm_wp.final_switch_dG_pJ,
                final_jump_copies=r_dm_wp.final_jump_copies,
                initial_ring_states=ir_r2_st,
                final_ring_states=r_dm_wp.final_ring_states,
                initial_motor_states=dm_case,
            )
            assert aud_dm.passed and aud_dm.unmeasured_checks == ()
            assert aud_dm.max_world_pJ < 1e-15 and aud_dm.max_jump_copy_err == 0
            assert aud_dm.max_switch_work_pJ is not None and aud_dm.max_switch_work_pJ < 1e-15

        # 10c. Mid-run restart from snapshot (s_mid != d_mid):
        #   (i) Deterministic exact continuation (empty rings + zero site copies + all CW
        #       zero_cw_empty_lock, s0 != d0)
        assert ir_w3.stokes_pivot is not None
        k_eff_w3 = _effective_hinge_stiffness(ir_w3.stokes_pivot)
        z_cp_w3 = np.zeros((4, ir_w3.discrete_jumps.n_jump_species), dtype=np.int32)
        pre_zm_25 = PrecomputedTapes(
            headings=t_w3.headings.copy(),
            marks=[np.zeros((0, 7), dtype=np.float64) for _ in range(4)],
            kicks=t_w3.kicks[:, :2].copy(), noise=t_w3.noise[:, :3].copy(),
            bound_rate_s=ir_w3.switch_rings.entry_bound_rate_s,
            exit_bound_rate_s=ir_w3.switch_rings.exit_bound_rate_s,
            event_mode="reversible", n_shafts=ns, issue_dt_s=0.0125, n_issues=2, duration_s=0.025,
        )
        r_det_mono = eng_w3.run_trajectories(
            keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
            world=world_const, seconds=0.025, precomputed_tapes=pre_zm_25,
            seed_x=sx_emp, seed_jump_copies=z_cp_w3,
            initial_ring_states=ir_r2_st, initial_motor_states=cw_r_w3,
            tier="study", sample_frames=[0, 2, 4], kernel_mode="warp",
        )
        assert r_det_mono.sample_x is not None and r_det_mono.sample_delta is not None
        assert r_det_mono.sample_view is not None and r_det_mono.sample_rings is not None
        assert r_det_mono.sample_copies is not None
        assert r_det_mono.sample_tangent is not None and r_det_mono.sample_pivot_shape is not None
        s_det_mid = r_det_mono.sample_rings[:, 1, :].copy()
        d_det_mid = np.rint(r_det_mono.sample_view[:, 1, m0_c : m0_c + ns]).astype(np.int32)
        assert np.array_equal(s_det_mid, ir_r2_st) and np.array_equal(d_det_mid, cw_r_w3)
        hx_c_w3 = VIEW_ROW["hx"]
        pre_zm_h2 = PrecomputedTapes(
            headings=r_det_mono.sample_view[:, 1, hx_c_w3 : hx_c_w3 + 3].copy(),
            marks=[np.zeros((0, 7), dtype=np.float64) for _ in range(4)],
            kicks=t_w3.kicks[:, 1:2].copy(), noise=t_w3.noise[:, 1:3].copy(),
            bound_rate_s=ir_w3.switch_rings.entry_bound_rate_s,
            exit_bound_rate_s=ir_w3.switch_rings.exit_bound_rate_s,
            event_mode="reversible", n_shafts=ns, issue_dt_s=0.0125, n_issues=1, duration_s=0.0125,
        )
        r_det_cont = eng_w3.run_trajectories(
            keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
            world=world_const, seconds=0.0125, precomputed_tapes=pre_zm_h2,
            seed_x=r_det_mono.sample_x[:, 1, :], seed_delta=r_det_mono.sample_delta[:, 1, :],
            seed_jump_copies=r_det_mono.sample_copies[:, 1, :],
            initial_tangent=r_det_mono.sample_tangent[:, 1, :],
            initial_pivot_shape=r_det_mono.sample_pivot_shape[:, 1, :],
            initial_ring_states=s_det_mid, initial_motor_states=d_det_mid,
            tier="study", kernel_mode="warp",
        )
        # Thinned refresh timestamps split the RK3 exchange step at distinct sub-points
        # (O(h_chem^3) ~ 7e-11), while discrete copies, rings, and motors match 0-ULP.
        assert np.allclose(r_det_cont.final_x, r_det_mono.final_x, rtol=0.0, atol=1e-9)
        assert np.allclose(r_det_cont.final_delta, r_det_mono.final_delta, rtol=0.0, atol=1e-9)
        assert np.array_equal(r_det_cont.final_ring_states, r_det_mono.final_ring_states)
        assert np.array_equal(r_det_cont.final_jump_copies, r_det_mono.final_jump_copies)
        assert np.array_equal(
            r_det_cont.final_view[:, m0_c : m0_c + ns], r_det_mono.final_view[:, m0_c : m0_c + ns]
        )
        mid_el_det = (
            0.5 * k_eff_w3 * np.sum(r_det_mono.sample_pivot_shape[:, 1, :] ** 2, axis=1)
            * float(ir_w3.capacitor.kb_pJ)
        )
        aud_det_c = ir_w3.audit_batch(
            r_det_mono.sample_x[:, 1, :], r_det_mono.sample_delta[:, 1, :],
            r_det_cont.final_view, r_det_cont.final_delta, r_det_cont.final_x,
            r_det_cont.final_extents, final_cycles=r_det_cont.final_cycles,
            mode="study", view_row=VIEW_ROW,
            hinge_heat_pJ=r_det_cont.final_hinge_heat_pJ,
            elastic_storage_pJ=r_det_cont.final_elastic_storage_pJ,
            seed_elastic_storage_pJ=mid_el_det,
            switch_heat_pJ=r_det_cont.final_switch_heat_pJ,
            switch_dG_pJ=r_det_cont.final_switch_dG_pJ,
            seed_jump_copies=r_det_mono.sample_copies[:, 1, :],
            final_jump_copies=r_det_cont.final_jump_copies,
            initial_ring_states=s_det_mid,
            final_ring_states=r_det_cont.final_ring_states,
            initial_motor_states=d_det_mid,
        )
        assert aud_det_c.passed and aud_det_c.unmeasured_checks == ()
        assert aud_det_c.max_world_pJ < 1e-15 and aud_det_c.max_jump_copy_err == 0
        # Omitting initial_motor_states couples d0=s_det_mid!=d_det_mid, proving d0 is live
        r_det_coupled = eng_w3.run_trajectories(
            keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
            world=world_const, seconds=0.0125, precomputed_tapes=pre_zm_h2,
            seed_x=r_det_mono.sample_x[:, 1, :], seed_delta=r_det_mono.sample_delta[:, 1, :],
            seed_jump_copies=r_det_mono.sample_copies[:, 1, :],
            initial_tangent=r_det_mono.sample_tangent[:, 1, :],
            initial_pivot_shape=r_det_mono.sample_pivot_shape[:, 1, :],
            initial_ring_states=s_det_mid,
            tier="study", kernel_mode="warp",
        )
        assert not np.array_equal(
            r_det_coupled.final_view[:, m0_c : m0_c + ns],
            r_det_mono.final_view[:, m0_c : m0_c + ns],
        )

        #   (ii) Active jumps+flips mid-run branch restart from r_dm_wp frame 4 (s_mid != d_mid)
        assert r_dm_wp.sample_x is not None and r_dm_wp.sample_delta is not None
        assert r_dm_wp.sample_copies is not None
        assert r_dm_wp.sample_tangent is not None and r_dm_wp.sample_pivot_shape is not None
        s_act_mid = r_dm_wp.sample_rings[:, 1, :].copy()
        d_act_mid = np.rint(r_dm_wp.sample_view[:, 1, m0_c : m0_c + ns]).astype(np.int32)
        assert not np.array_equal(s_act_mid, d_act_mid)
        pre_act_h2 = PrecomputedTapes(
            headings=r_dm_wp.sample_view[:, 1, hx_c_w3 : hx_c_w3 + 3].copy(),
            marks=[np.zeros((0, 7), dtype=np.float64) for _ in range(4)],
            kicks=t_w3.kicks[:, 2:4].copy(), noise=t_w3.noise[:, 2:5].copy(),
            bound_rate_s=ir_w3.switch_rings.entry_bound_rate_s,
            exit_bound_rate_s=ir_w3.switch_rings.exit_bound_rate_s,
            event_mode="reversible", n_shafts=ns, issue_dt_s=0.0125, n_issues=2, duration_s=0.025,
        )
        r_act_br = eng_w3.run_trajectories(
            keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
            world=world_const, seconds=0.025, precomputed_tapes=pre_act_h2,
            seed_x=r_dm_wp.sample_x[:, 1, :], seed_delta=r_dm_wp.sample_delta[:, 1, :],
            seed_jump_copies=r_dm_wp.sample_copies[:, 1, :],
            initial_tangent=r_dm_wp.sample_tangent[:, 1, :],
            initial_pivot_shape=r_dm_wp.sample_pivot_shape[:, 1, :],
            initial_ring_states=s_act_mid, initial_motor_states=d_act_mid,
            tier="study", sample_frames=[0, 4], kernel_mode="warp",
        )
        assert r_act_br.sample_view is not None and r_act_br.sample_rings is not None
        assert np.array_equal(
            r_act_br.sample_view[:, 0, m0_c : m0_c + ns], d_act_mid.astype(np.float64)
        )
        assert np.array_equal(r_act_br.sample_rings[:, 0, :], s_act_mid)
        mid_el_act = (
            0.5 * k_eff_w3 * np.sum(r_dm_wp.sample_pivot_shape[:, 1, :] ** 2, axis=1)
            * float(ir_w3.capacitor.kb_pJ)
        )
        aud_act_br = ir_w3.audit_batch(
            r_dm_wp.sample_x[:, 1, :], r_dm_wp.sample_delta[:, 1, :],
            r_act_br.final_view, r_act_br.final_delta, r_act_br.final_x,
            r_act_br.final_extents, final_cycles=r_act_br.final_cycles,
            mode="study", view_row=VIEW_ROW,
            hinge_heat_pJ=r_act_br.final_hinge_heat_pJ,
            elastic_storage_pJ=r_act_br.final_elastic_storage_pJ,
            seed_elastic_storage_pJ=mid_el_act,
            switch_heat_pJ=r_act_br.final_switch_heat_pJ,
            switch_dG_pJ=r_act_br.final_switch_dG_pJ,
            seed_jump_copies=r_dm_wp.sample_copies[:, 1, :],
            final_jump_copies=r_act_br.final_jump_copies,
            initial_ring_states=s_act_mid,
            final_ring_states=r_act_br.final_ring_states,
            initial_motor_states=d_act_mid,
        )
        assert aud_act_br.passed and aud_act_br.unmeasured_checks == ()
        assert aud_act_br.max_world_pJ < 1e-14 and aud_act_br.max_jump_copy_err == 0
        assert aud_act_br.max_switch_work_pJ is not None and aud_act_br.max_switch_work_pJ < 1e-14

        # 10d. decoupled_native_ring=True with decoupled (s0, d0) (s0 != d0)
        dm_dec = 1 - ir_r2_st
        r_dd_th = eng_w3.run_trajectories(
            keys=keys, signs=[0] * 4, policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
            world=world_const, seconds=0.05, precomputed_tapes=t_w3, direction_tape=z_dt_w3,
            record_direction_tape=True, decoupled_native_ring=True,
            seed_x=sx_r2, initial_ring_states=ir_r2_st, initial_motor_states=dm_dec,
            tier="study", sample_frames=[0, 8], kernel_mode="thread",
        )
        r_dd_wp = eng_w3.run_trajectories(
            keys=keys, signs=[0] * 4, policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
            world=world_const, seconds=0.05, precomputed_tapes=t_w3, direction_tape=z_dt_w3,
            record_direction_tape=True, decoupled_native_ring=True,
            seed_x=sx_r2, initial_ring_states=ir_r2_st, initial_motor_states=dm_dec,
            tier="study", sample_frames=[0, 8], kernel_mode="warp",
        )
        assert r_dd_wp.sample_view is not None and r_dd_wp.sample_rings is not None
        assert np.array_equal(
            r_dd_wp.sample_view[:, 0, m0_c : m0_c + ns], dm_dec.astype(np.float64)
        )
        assert np.array_equal(r_dd_wp.sample_rings[:, 0, :], ir_r2_st)
        # Mechanical motor stays at dm_dec (all-zero imposed tape) while native motor evolves!
        assert np.array_equal(
            r_dd_wp.final_view[:, m0_c : m0_c + ns], dm_dec.astype(np.float64)
        )
        assert np.array_equal(r_dd_th.final_ring_states, r_dd_wp.final_ring_states)
        assert np.array_equal(r_dd_th.final_native_ring_states, r_dd_wp.final_native_ring_states)
        assert np.array_equal(r_dd_th.final_switch_dG_pJ, r_dd_wp.final_switch_dG_pJ)
        assert r_dd_wp.direction_tape is not None and r_dd_wp.native_direction_tape is not None
        assert np.array_equal(r_dd_wp.direction_tape.initial_motor_states, dm_dec)
        assert np.array_equal(r_dd_wp.native_direction_tape.initial_motor_states, dm_dec)
        # Replaying native_direction_tape WITHOUT passing initial_motor_states preserves dm_dec!
        r_dd_rep = eng_w3.run_trajectories(
            keys=keys, signs=[0] * 4, policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
            world=world_const, seconds=0.05, precomputed_tapes=t_w3,
            direction_tape=r_dd_wp.native_direction_tape,
            seed_x=sx_r2, initial_ring_states=ir_r2_st,
            tier="study", sample_frames=[0, 8], kernel_mode="warp",
        )
        assert np.all(r_dd_rep.err_codes == 0) and r_dd_rep.sample_view is not None
        assert np.array_equal(
            r_dd_rep.sample_view[:, 0, m0_c : m0_c + ns], dm_dec.astype(np.float64)
        )
        assert np.array_equal(
            np.rint(r_dd_rep.final_view[:, m0_c : m0_c + ns]).astype(np.int32),
            r_dd_wp.final_native_ring_states,
        )
        aud_dd = ir_w3.audit_batch(
            sx_r2, ir_w3.start_delta, r_dd_wp.final_view, r_dd_wp.final_delta,
            r_dd_wp.final_x, r_dd_wp.final_extents, final_cycles=r_dd_wp.final_cycles,
            mode="study", view_row=VIEW_ROW,
            hinge_heat_pJ=r_dd_wp.final_hinge_heat_pJ,
            elastic_storage_pJ=r_dd_wp.final_elastic_storage_pJ,
            switch_heat_pJ=r_dd_wp.final_switch_heat_pJ,
            switch_dG_pJ=r_dd_wp.final_switch_dG_pJ,
            final_jump_copies=r_dd_wp.final_jump_copies,
            initial_ring_states=ir_r2_st,
            final_ring_states=r_dd_wp.final_ring_states,
            initial_motor_states=dm_dec,
            final_native_ring_states=r_dd_wp.final_native_ring_states,
            decoupled_native_ring=True,
            policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
        )
        assert aud_dd.passed and aud_dd.unmeasured_checks == ()
        assert aud_dd.max_world_pJ < 1e-15 and aud_dd.max_jump_copy_err == 0
        assert aud_dd.max_switch_work_pJ is not None and aud_dd.max_switch_work_pJ < 1e-15
        aud_dd_omit_zero = ir_w3.audit_batch(
            sx_r2, ir_w3.start_delta, r_dd_wp.final_view, r_dd_wp.final_delta,
            r_dd_wp.final_x, r_dd_wp.final_extents, final_cycles=r_dd_wp.final_cycles,
            mode="study", view_row=VIEW_ROW,
            hinge_heat_pJ=r_dd_wp.final_hinge_heat_pJ,
            elastic_storage_pJ=r_dd_wp.final_elastic_storage_pJ,
            switch_heat_pJ=np.zeros(4),
            switch_dG_pJ=np.zeros(4),
            final_jump_copies=r_dd_wp.final_jump_copies,
            initial_ring_states=ir_r2_st,
            final_ring_states=r_dd_wp.final_ring_states,
            initial_motor_states=dm_dec,
            decoupled_native_ring=True,
            policies=[PolicyMode.IMPOSED_DIRECTION_TAPE] * 4,
        )
        assert not aud_dd_omit_zero.passed
        assert "cooperative_ring_potential_pJ" in aud_dd_omit_zero.unmeasured_checks

        # Finding 2a live L4: empty ring (a=CAP, b=0, k=0) & unbound-only (b>0, k=0)
        # produce strictly finite 0.0 proposals (zero NaN, err_code == 0) on thread & warp
        sx_empty = ir_w3.signal0.copy()
        sx_empty[rf_w3 + 0] = float(cap_w3) * q_w3
        sx_empty[rf_w3 + 1] = 0.0
        sx_empty[rf_w3 + 2] = 0.0
        sx_empty[rf_w3 + 3] = float(cap_w3 - 10) * q_w3
        sx_empty[rf_w3 + 4] = 10.0 * q_w3
        sx_empty[rf_w3 + 5] = 0.0
        for km in ("thread", "warp"):
            r_emp = eng_w3.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                world=world_const, seconds=0.05, seed_x=sx_empty,
                initial_ring_states=np.zeros(ns, dtype=np.int32),
                initial_motor_states=np.zeros(ns, dtype=np.int32),
                record_command_schedules=True, tier="endpoint", kernel_mode=km,
            )
            assert np.all(r_emp.err_codes == 0)
            assert r_emp.proposed is not None and r_emp.applied is not None
            assert np.all(np.isfinite(r_emp.proposed)) and np.all(r_emp.proposed >= 0.0)
            assert np.all(np.isfinite(r_emp.applied)) and np.all(r_emp.applied >= 0.0)
            assert np.all(r_emp.proposed[:, 0, 0] == 0.0)
            assert np.all(r_emp.proposed[:, 0, 1] == 0.0)

        # Finding 1b live L4: non-ring baseline policy refused fail-closed on coupled Hook D IR
        with pytest.raises(ValueError, match="refresh_couple_direction_log=True"):
            eng_w3.run_trajectories(
                keys=keys, signs=[0] * 4, policies=[PolicyMode.CLOSED_LOOP] * 4,
                world=world_const, seconds=0.05, tier="endpoint",
            )

    # Finding 1a + 2a (prop_hill == 0.0, b == 0.0) live L4 GPU verification on uncoupled coop IR
    ln2_g = math.log(2.0)
    assert ir_w3.switch_rings is not None
    sw_w3_0 = ir_w3.switch_rings
    sr_ug = np.zeros_like(sw_w3_0.switch_rate_table)
    sl_ug = np.zeros_like(sw_w3_0.switch_log_table)
    for sh_i in range(ir_w3.n_shafts):
        for n_i in range(sw_w3_0.max_ring_sites + 1):
            for s_i in range(2):
                sr_ug[sh_i, n_i, s_i, 0] = 6.0  # 2:1 => dL = +ln(2), guarantees switches in 0.1s
                sr_ug[sh_i, n_i, s_i, 1] = 3.0
                g_off = 0.05 * n_i - 0.1 * s_i
                sl_ug[sh_i, n_i, s_i, 0] = g_off
                sl_ug[sh_i, n_i, s_i, 1] = g_off + ln2_g
    sw_unc_g = SwitchRingSpec.create(
        n_shafts=ir_w3.n_shafts,
        max_ring_sites=sw_w3_0.max_ring_sites,
        refresh_streams_per_shaft=sw_w3_0.refresh_streams_per_shaft,
        refresh_rates_s=sw_w3_0.refresh_rates_s,
        ring_weight_table=sw_w3_0.ring_weight_table,
        switch_rate_table=sr_ug,
        switch_log_table=sl_ug,
        entry_bound_rate_s=8.0,
        exit_bound_rate_s=8.0,
        thinned_channel_mask=sw_w3_0.thinned_channel_mask,
        local_support_limit=sw_w3_0.local_support_limit,
        reverse_support_limit=sw_w3_0.reverse_support_limit,
        refresh_prng_channel_base=sw_w3_0.refresh_prng_channel_base,
        initial_ring_states=sw_w3_0.initial_ring_states,
        ring_occupancy_mode=sw_w3_0.ring_occupancy_mode,
        refresh_transition_mode=sw_w3_0.refresh_transition_mode,
        refresh_couple_direction_log=False,
        switch_table_mode=SwitchTableMode.CONFORMATIONAL,
        allow_zero_ring_species=True,
        continuous_ring_exchange_disabled=True,
    )
    ir_unc_g = replace(
        ir_w3,
        motor=replace(ir_w3.motor, prop_hill=0.0),
        switch_rings=sw_unc_g,
    )._rehash()
    assert ir_unc_g.verify().ok, ir_unc_g.verify().errors
    with FusedCudaEngine(ir_unc_g, default_world=world_const, fmad=False, cache_dir=cache) as e_ug:
        r_ug_th = e_ug.run_trajectories(
            keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
            world=world_const, seconds=0.1, seed_x=sx_empty,
            initial_ring_states=np.zeros(ns, dtype=np.int32),
            initial_motor_states=np.zeros(ns, dtype=np.int32),
            record_command_schedules=True, tier="study", kernel_mode="thread",
        )
        r_ug_wp = e_ug.run_trajectories(
            keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
            world=world_const, seconds=0.1, seed_x=sx_empty,
            initial_ring_states=np.zeros(ns, dtype=np.int32),
            initial_motor_states=np.zeros(ns, dtype=np.int32),
            record_command_schedules=True, tier="study", kernel_mode="warp",
        )
        assert np.all(r_ug_th.err_codes == 0) and np.all(r_ug_wp.err_codes == 0)
        assert np.all(r_ug_wp.final_view[:, VIEW_ROW["entries"]] > 0.0)
        assert np.allclose(r_ug_th.final_view, r_ug_wp.final_view, rtol=1e-13, atol=1e-13)
        assert np.array_equal(r_ug_th.final_ring_states, r_ug_wp.final_ring_states)
        assert np.array_equal(r_ug_th.final_jump_copies, r_ug_wp.final_jump_copies)
        # prop_hill == 0.0: shaft 0 (sites=0) == 0.0; shaft 1 (sites=10, b=0) == analytic logistic
        assert r_ug_wp.proposed is not None and np.all(np.isfinite(r_ug_wp.proposed))
        assert np.all(r_ug_wp.proposed[:, 0, 0] == 0.0)
        m_ug = ir_unc_g.motor
        z_sh1 = m_ug.prop_gain * (10.0 - m_ug.prop_n0)
        off_sh1 = m_ug.prop_limit * math.tanh(z_sh1 / m_ug.prop_limit)
        exp_sh1 = (m_ug.base_entry / m_ug.bias) / (
            1.0 + math.exp(-(m_ug.prop_rest_logit + off_sh1))
        )
        assert np.allclose(r_ug_wp.proposed[:, 0, 1], exp_sh1, rtol=0.0, atol=1e-14)
        # Default audit_batch PASSES valid heat & FAILS erased 0/0 heat!
        aud_ug = ir_unc_g.audit_batch(
            sx_empty, ir_unc_g.start_delta, r_ug_wp.final_view, r_ug_wp.final_delta,
            r_ug_wp.final_x, r_ug_wp.final_extents, final_cycles=r_ug_wp.final_cycles,
            mode="study", view_row=VIEW_ROW,
            hinge_heat_pJ=r_ug_wp.final_hinge_heat_pJ,
            elastic_storage_pJ=r_ug_wp.final_elastic_storage_pJ,
            switch_heat_pJ=r_ug_wp.final_switch_heat_pJ,
            switch_dG_pJ=r_ug_wp.final_switch_dG_pJ,
            final_jump_copies=r_ug_wp.final_jump_copies,
            initial_ring_states=np.zeros(ns, dtype=np.int32),
            final_ring_states=r_ug_wp.final_ring_states,
            initial_motor_states=np.zeros(ns, dtype=np.int32),
        )
        assert aud_ug.passed and aud_ug.unmeasured_checks == ()
        assert aud_ug.max_world_pJ < 1e-14 and aud_ug.max_jump_copy_err == 0
        assert aud_ug.max_switch_work_pJ is not None and aud_ug.max_switch_work_pJ < 1e-14
        aud_ug_erased = ir_unc_g.audit_batch(
            sx_empty, ir_unc_g.start_delta, r_ug_wp.final_view, r_ug_wp.final_delta,
            r_ug_wp.final_x, r_ug_wp.final_extents, final_cycles=r_ug_wp.final_cycles,
            mode="study", view_row=VIEW_ROW,
            hinge_heat_pJ=r_ug_wp.final_hinge_heat_pJ,
            elastic_storage_pJ=r_ug_wp.final_elastic_storage_pJ,
            switch_heat_pJ=np.zeros(4),
            switch_dG_pJ=np.zeros(4),
            final_jump_copies=r_ug_wp.final_jump_copies,
            initial_ring_states=np.zeros(ns, dtype=np.int32),
            final_ring_states=r_ug_wp.final_ring_states,
            initial_motor_states=np.zeros(ns, dtype=np.int32),
        )
        assert not aud_ug_erased.passed

    # Fail-closed ERR_SUPPORT_BOUND_VIOLATION (28) on undersized local_support_limit
    ir_w3_bad = _make_coop_ring_jump_ir(
        base, chemistry_integrator="rk3_simpson", local_support_limit=0.01
    )
    with FusedCudaEngine(
        ir_w3_bad, default_world=world_const, fmad=False, cache_dir=cache
    ) as e_w3b:
        for km in ("thread", "warp"):
            with pytest.raises(CudaExecutionError, match=f"first={ERR_SUPPORT_BOUND_VIOLATION}:"):
                e_w3b.run_trajectories(
                    keys=keys, signs=[0] * 4, policies=[PolicyMode.REVERSIBLE_MARK_SWITCH] * 4,
                    world=world_const, seconds=0.05, tier="study", kernel_mode=km,
                )
