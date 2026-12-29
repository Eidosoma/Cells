"""Single fused CUDA C++17 graph emitter from a declarative ``FusedGraphIR``.

Lowers an arbitrary verified chemical-mechanical-motor-field graph into one
self-contained CUDA header (``fused_graph.cuh``) with:

1. Exact IEEE-754 hex float64 constants in ``__constant__`` / ``constexpr`` memory,
2. FMA-immune two-word Kahan primitives using ``__dadd_rn`` / ``__dsub_rn``,
3. Straight-line unrolled sparse evaluators for:
   - ``compiled_chemical_charge`` (only nonzero-valence internal species),
   - ``compiled_eval_cycles`` & ``compiled_eval_cycle_one`` (only active cycles,
     single ``sat_num / sat_den`` division, plus CSR gather tables for 32-lane warp mode),
   - ``compiled_eval_rxns_pre`` / ``compiled_eval_rxns_post`` & ``compiled_eval_nonsite_one``
     (binary-squaring power expressions for high-molecularity reactions, compile-time
     neutral modifier bindings, and zero-atomic CSR gather tables for warp mode),
4. Contiguous per-class covalent site write/erase hypercube tables with:
   - Pre-folded ``site_access * k_rate`` constants,
   - Pre-aggregated per-site cofactor rate sums (for the 8-op fused ``NET_MODE == 0``
     thread-per-cell hypercube kernel),
   - Ascending-order per-pattern incident-pair tables for deterministic zero-atomic
     32-lane warp-per-cell accumulation.

Zero large per-thread local stack arrays are emitted, avoiding CUDA 13.x ``cicc``
compile stalls and preserving L1/L2 cache residency.
"""

from __future__ import annotations

import math
import os
import re
import threading
from collections import Counter
from pathlib import Path

import numpy as np

from .graph_ir import FusedGraphIR
from .hooks import (
    CooperativeRingJumpSpec,
    CoupledActivityFallbackMode,
    CoupledActivityLutSpec,
    DiscreteJumpSpec,
    StokesPivotSpec,
    SwitchRingSpec,
    extract_uncoupled_coop_direction_dL,
    verify_ion_readout_params,
)

MAX_CONSTANT_BYTES = 52 * 1024

_INT_CTYPES = ("int", "int32_t", "uint32_t", "int16_t", "uint16_t", "uint8_t", "int8_t")
_CTYPE_SIZES: dict[str, int] = {
    "int8_t": 1,
    "uint8_t": 1,
    "int16_t": 2,
    "uint16_t": 2,
    "int": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "double": 8,
    "int64_t": 8,
    "uint64_t": 8,
}


def _hex(v: float) -> str:
    return float(v).hex()


def _c_array_with_bytes(
    name: str,
    arr: np.ndarray,
    ctype: str = "double",
    prefix: str = "__device__ __constant__",
) -> tuple[str, int]:
    a = np.asarray(arr)
    elem_sz = _CTYPE_SIZES[ctype]
    if a.size == 0:
        # C++ forbids zero-sized arrays; emit a single-element sentinel.
        sentinel = "0" if ctype in _INT_CTYPES else "0.0"
        return f"{prefix} {ctype} {name}[1] = {{{sentinel}}};", elem_sz
    dims = "".join(f"[{d}]" for d in a.shape)

    def fmt(obj: object) -> str:
        if isinstance(obj, list):
            return "{" + ",".join(fmt(x) for x in obj) + "}"
        if ctype in _INT_CTYPES:
            return str(int(obj))  # type: ignore[arg-type]
        return _hex(float(obj))  # type: ignore[arg-type]

    return f"{prefix} {ctype} {name}{dims} = {fmt(a.tolist())};", int(a.size) * elem_sz


def _c_array(
    name: str,
    arr: np.ndarray,
    ctype: str = "double",
    prefix: str = "__device__ __constant__",
) -> str:
    line, _ = _c_array_with_bytes(name, arr, ctype, prefix)
    return line


def _species_expr(idx: int, n_internal: int) -> str:
    return f"x[{idx}]" if idx < n_internal else f"p[{idx - n_internal}]"


def _power_expr(species_counts: list[tuple[int, int]], n_internal: int) -> str:
    """Emit minimal-multiplication binary-squaring product for a reaction side."""
    terms: list[str] = []
    for idx, cnt in species_counts:
        s = _species_expr(idx, n_internal)
        if cnt == 1:
            terms.append(s)
        elif cnt == 2:
            terms.append(f"({s}*{s})")
        elif cnt == 3:
            terms.append(f"({s}*{s}*{s})")
        elif cnt == 4:
            terms.append(f"sq(sq({s}))")
        elif cnt == 5:
            terms.append(f"(sq(sq({s}))*{s})")
        else:
            # Binary exponentiation chain for arbitrary high molecularity
            rem = cnt
            base = s
            parts: list[str] = []
            while rem > 0:
                if rem & 1:
                    parts.append(base)
                rem >>= 1
                if rem > 0:
                    base = f"sq({base})"
            terms.append("(" + "*".join(parts) + ")")
    return "*".join(terms) if terms else "1.0"


def _safe_inv(v: float) -> float:
    return (1.0 / float(v)) if v != 0.0 else 0.0


def _sanitize_comment_token(value: str, fallback: str = "unnamed") -> str:
    """Strip newlines, control chars, and comment-breaking characters for C++ comments."""
    cleaned = re.sub(r"[^A-Za-z0-9_.\- ]+", "_", value.replace("\r", " ").replace("\n", " "))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or fallback


def render_graph_header(ir: FusedGraphIR) -> str:
    """Render the self-contained CUDA C++17 graph header string for a verified ``ir``."""
    report = ir.verify()
    if not report.ok:
        raise ValueError(f"Refusing to emit CUDA code for invalid FusedGraphIR: {report.errors}")

    lines: list[str] = []
    w = lines.append
    total_const_bytes = 0
    total_rodata_bytes = 0

    def emit_const(name: str, arr: np.ndarray, ctype: str = "double") -> None:
        nonlocal total_const_bytes
        line, nbytes = _c_array_with_bytes(name, arr, ctype)
        total_const_bytes += nbytes
        w(line)

    def emit_rodata(name: str, arr: np.ndarray, ctype: str = "double") -> None:
        nonlocal total_rodata_bytes
        line, nbytes = _c_array_with_bytes(
            name, arr, ctype, prefix="[[maybe_unused]] __device__ const"
        )
        total_rodata_bytes += nbytes
        w(line)

    pr = ir.pool_roles
    sr = ir.signal_roles
    cap = ir.capacitor
    mot = ir.motor
    sig = ir.signaling
    lut = ir.coupled_activity_lut
    pivot = ir.stokes_pivot
    dj = ir.discrete_jumps
    sw = ir.switch_rings

    # Defensive Hook A/B/C/D consistency checks before codegen
    ion_errs = verify_ion_readout_params(
        ion_readout_mode=sig.ion_readout_mode,
        elec_ref=sig.ion_readout_elec_ref,
        bound_ref=sig.ion_readout_bound_ref,
        elec_weight=sig.ion_readout_elec_weight,
        bound_weight=sig.ion_readout_bound_weight,
        proton_bound_idx=sr.proton_bound_idx,
        proton_free_idx=sr.proton_free_idx,
        pmf_team_class=sr.pmf_team_class,
        n_internal=ir.n_internal,
        n_classes=ir.n_classes,
    )
    if ion_errs:
        raise ValueError(f"Codegen refused invalid Hook A ion_readout params: {ion_errs}")
    if lut is not None:
        if not isinstance(lut, CoupledActivityLutSpec):
            raise ValueError("Codegen refused non-CoupledActivityLutSpec coupled_activity_lut")
        lut_errs = lut.verify(ir.n_classes)
        if lut_errs:
            raise ValueError(f"Codegen refused invalid Hook A coupled_activity_lut: {lut_errs}")
    if pivot is not None:
        if not isinstance(pivot, StokesPivotSpec):
            raise ValueError("Codegen refused non-StokesPivotSpec stokes_pivot")
        piv_errs = pivot.verify(ir.n_shafts)
        if piv_errs:
            raise ValueError(f"Codegen refused invalid Hook B stokes_pivot: {piv_errs}")
    if dj is not None:
        if not isinstance(dj, DiscreteJumpSpec):
            raise ValueError("Codegen refused non-DiscreteJumpSpec discrete_jumps")
        dj_errs = dj.verify(
            n_internal=ir.n_internal,
            n_species_total=ir.n_species_total,
            n_classes=ir.n_classes,
            n_reactions=ir.n_reactions,
            reactions=ir.reactions,
            signal0=ir.signal0,
            capacitor_ions=cap.ions,
            signal_mu=ir.signal_mu,
        )
        if dj_errs:
            raise ValueError(f"Codegen refused invalid Hook C discrete_jumps: {dj_errs}")
        for _aname, _arr in (
            ("species_indices", dj.species_indices),
            ("src_species", dj.src_species),
            ("dst_species", dj.dst_species),
            ("cofactor_in", dj.cofactor_in),
            ("cofactor_out", dj.cofactor_out),
            ("parent_rxn_id", dj.parent_rxn_id),
            ("channel_group", dj.channel_group),
        ):
            if _arr.size > 0 and (int(np.min(_arr)) < -32768 or int(np.max(_arr)) > 32767):
                raise ValueError(
                    f"Codegen refused Hook C {_aname} exceeding int16_t range [-32768, 32767]"
                )
        for _aname, _arr in (
            ("team_class", dj.team_class),
            ("group_team_class", dj.group_team_class),
        ):
            if _arr.size > 0 and (int(np.min(_arr)) < -128 or int(np.max(_arr)) > 127):
                raise ValueError(
                    f"Codegen refused Hook C {_aname} exceeding int8_t range [-128, 127]"
                )
    rbj: CooperativeRingJumpSpec | None = None
    if dj is not None and dj.ring_binding_jumps is not None:
        if not isinstance(dj.ring_binding_jumps, CooperativeRingJumpSpec):
            raise ValueError("Codegen refused non-CooperativeRingJumpSpec ring_binding_jumps")
        rbj = dj.ring_binding_jumps
    if sw is not None:
        if not isinstance(sw, SwitchRingSpec):
            raise ValueError("Codegen refused non-SwitchRingSpec switch_rings")
        n_rjch = rbj.n_channels if rbj is not None else 0
        rj_off = (
            rbj.resolved_prng_channel_offset(dj.prng_channel_offset, dj.n_jump_channels)
            if (rbj is not None and dj is not None)
            else None
        )
        sw_errs = sw.verify(
            ir.n_shafts,
            n_jump_channels=(dj.n_jump_channels if dj is not None else 0),
            jump_prng_channel_offset=(dj.prng_channel_offset if dj is not None else 0),
            n_ring_jump_channels=n_rjch,
            ring_jump_prng_channel_offset=rj_off,
            ring_first=sr.ring_first,
            n_internal=ir.n_internal,
        )
        if sw_errs:
            raise ValueError(f"Codegen refused invalid Hook D switch_rings: {sw_errs}")
    if rbj is not None:
        if sw is None:
            raise ValueError(
                "Codegen refused CooperativeRingJumpSpec without Hook D switch_rings"
            )
        if (
            not sw.allow_zero_ring_species
            or not sw.continuous_ring_exchange_disabled
            or sw.ring_occupancy_mode != "complement_empty"
            or sw.refresh_transition_mode != "boltzmann_ring_flip"
            or (sw.refresh_couple_direction_log and sw.switch_table_mode != "conformational")
        ):
            raise ValueError(
                "Codegen refused CooperativeRingJumpSpec with incompatible SwitchRingSpec modes"
            )
        if not sw.refresh_couple_direction_log:
            _, dl_cg_errs = extract_uncoupled_coop_direction_dL(sw)
            if dl_cg_errs:
                raise ValueError(
                    "Codegen refused CooperativeRingJumpSpec with non-conservative uncoupled "
                    f"switch_log_table: {dl_cg_errs}"
                )
        assert dj is not None
        rbj_errs = rbj.verify(
            n_shafts=ir.n_shafts,
            n_internal=ir.n_internal,
            n_species_total=ir.n_species_total,
            n_reactions=ir.n_reactions,
            ring_first=sr.ring_first,
            exchange_first=sr.exchange_first,
            exchange_stride=sr.exchange_stride,
            max_ring_sites=sw.max_ring_sites,
            molecule_quantum_uM=dj.molecule_quantum_uM,
            unit_to_uM=mot.unit_to_uM,
            jump_species_indices=dj.species_indices,
            jump_prng_channel_offset=dj.prng_channel_offset,
            n_jump_channels=dj.n_jump_channels,
            reactions=ir.reactions,
            signal0=ir.signal0,
            signal_mu=ir.signal_mu,
            thinned_channel_mask=sw.thinned_channel_mask,
        )
        if rbj_errs:
            raise ValueError(f"Codegen refused invalid CooperativeRingJumpSpec: {rbj_errs}")

    has_coupled_lut = 1 if lut is not None else 0
    ion_readout_mode = int(sig.ion_readout_mode)
    has_stokes_pivot = 1 if pivot is not None else 0
    has_discrete_jumps = 1 if dj is not None else 0
    jump_replaces_site_pairs = 1 if (dj is not None and dj.replaces_continuous_site_pairs) else 0
    has_switch_rings = 1 if sw is not None else 0

    n_pairs = ir.n_pairs
    n_classes = ir.n_classes
    total_sites = ir.total_sites
    if n_pairs == 0 and (total_sites > 0 or sr.site_first >= 0):
        raise ValueError(
            f"Codegen refused n_pairs == 0 with total_sites={total_sites}, "
            f"site_first={sr.site_first}"
        )
    if sig.power_binding_enabled:
        if isinstance(sig.binding_exponent, bool) or sig.binding_exponent not in (1, 2):
            raise ValueError(
                f"Codegen refused unsupported binding_exponent={sig.binding_exponent!r} "
                "(must be 1 or 2)"
            )
        if not (0 <= sr.binding_regulator_idx < ir.n_internal):
            raise ValueError(
                f"Codegen refused power_binding_enabled=True with "
                f"binding_regulator_idx={sr.binding_regulator_idx}"
            )
    if sig.renewal_enabled:
        for pnm in ("energy_port_idx", "reductant_port_idx", "carbon_port_idx"):
            pidx = int(getattr(sr, pnm))
            if not (ir.n_internal <= pidx < ir.n_species_total):
                raise ValueError(
                    f"Codegen refused renewal_enabled=True with {pnm}={pidx}"
                )
    max_class_sites = max(sig.class_site_counts) if sig.class_site_counts else 0
    n_gates = 4 + 2 * ir.n_shafts
    safe_name = _sanitize_comment_token(ir.name)
    safe_sha = re.sub(r"[^0-9a-fA-F]+", "", ir.sha256)

    w("// AUTO-GENERATED from declarative FusedGraphIR. Do not edit by hand.")
    w(f"// graph={safe_name} sha256={safe_sha}")
    w("#pragma once")
    w("#include <cstdint>")
    w("#include <cmath>")
    w("")
    w("namespace cells_cuda_fused {")
    w("")

    # Core compile-time dimensions
    for cname, val in (
        ("NS", ir.n_pools),
        ("NR", ir.n_cycles),
        ("NK", ir.nk),
        ("MOL", ir.n_internal),
        ("BND", ir.n_ports),
        ("NV", ir.n_species_total),
        ("CHANNELS", ir.n_reactions),
        ("N_SHAFTS", ir.n_shafts),
        ("N_GATES", n_gates),
        ("N_CLASSES", max(n_classes, 1)),
        ("N_CLASSES_RAW", n_classes),
        ("TOTAL_SITES", total_sites),
        ("MAX_CLASS_SITES", max(max_class_sites, 1)),
        ("RING_FIRST", sr.ring_first),
        ("SITE_FIRST", sr.site_first),
        ("WRITE_FIRST", sr.write_first),
        ("WRITE_END", sr.write_end),
        ("N_PAIRS", n_pairs),
        ("EXCHANGE_FIRST", sr.exchange_first),
        ("EXCHANGE_STRIDE", sr.exchange_stride),
        ("RENEWAL_ID", sr.renewal_rxn_id),
        ("BINDING_ID", sr.binding_rxn_id),
        ("BINDING_EXPONENT", sig.binding_exponent),
    ):
        w(f"constexpr int {cname} = {val};")

    # Neutral role index bindings
    for cname, val in (
        ("POOL_H", pr.proton_pool),
        ("POOL_B", pr.buffer_pool),
        ("POOL_FIELD", pr.field_pool),
        ("POOL_QOX", pr.redox_ox_pool),
        ("POOL_QRED", pr.redox_red_pool),
        ("POOL_EHI", pr.energy_high_pool),
        ("POOL_ELO", pr.energy_low_pool),
        ("POOL_O2", pr.oxygen_pool),
        ("REG_SUBSTRATE_POOL", pr.reg_substrate_pool),
        ("REG_C0", pr.reg_cycle_ids[0]),
        ("REG_C1", pr.reg_cycle_ids[1]),
        ("REG_C2", pr.reg_cycle_ids[2]),
        ("VALVE_LOW_CYCLE", pr.valve_low_cycle),
        ("VALVE_HIGH_CYCLE", pr.valve_high_cycle),
        ("HAS_REGULATION", 1 if (pr.reg_substrate_pool >= 0 and pr.reg_weight != 0.0) else 0),
        ("IDX_REDOX_OX", sr.redox_ox_idx),
        ("IDX_REDOX_RED", sr.redox_red_idx),
        ("IDX_PROTON_BOUND", sr.proton_bound_idx),
        ("IDX_PROTON_FREE", sr.proton_free_idx),
        ("IDX_PROTON_PORT", sr.proton_port_idx),
        ("IDX_CARRIER_PRIMARY", sr.carrier_primary_idx),
        ("IDX_CARRIER_FALLBACK", sr.carrier_fallback_idx),
        ("IDX_LIGAND_BOUND", sr.ligand_bound_idx),
        ("LIGAND_TEAM_CLASS", sr.ligand_team_class),
        ("PMF_TEAM_CLASS", sr.pmf_team_class),
        ("IDX_DONOR", sr.donor_idx),
        ("IDX_BYPRODUCT", sr.byproduct_idx),
        ("IDX_ERASE_COSUB", sr.erase_cosubstrate_idx),
        ("IDX_ERASE_PROD", sr.erase_product_idx),
        ("IDX_ERASE_ENZYME", sr.erase_enzyme_idx),
        ("IDX_BINDING_REG", sr.binding_regulator_idx),
        ("IDX_ENERGY_PORT", sr.energy_port_idx),
        ("IDX_REDUCTANT_PORT", sr.reductant_port_idx),
        ("IDX_CARBON_PORT", sr.carbon_port_idx),
        ("IDX_FIELD_PORT", sr.field_port_idx),
    ):
        w(f"constexpr int {cname} = {val};")

    # Feature switches
    for cname, flag in (
        ("USE_SENSOR_FEEDBACK", int(sig.use_sensor_feedback)),
        ("USE_PRIMARY_CARRIER", int(sig.use_primary_carrier)),
        ("FINITE_ENERGY_MODE", int(sig.finite_energy)),
        ("WORKLOAD_COMPETITION", int(sig.workload_competition)),
        ("RENEWAL_ENABLED", int(sig.renewal_enabled)),
        ("ACTIVITY_FACTOR_ENABLED", int(sig.activity_factor_enabled)),
        ("POWER_BINDING_ENABLED", int(sig.power_binding_enabled)),
        ("BUNDLE_ENABLED", int(mot.bundle_enabled)),
        ("CW_EXCHANGE_GATE_ENABLED", int(mot.cw_exchange_gate_enabled)),
        ("HAS_COUPLED_LUT", has_coupled_lut),
        ("ION_READOUT_MODE", ion_readout_mode),
        ("HAS_STOKES_PIVOT", has_stokes_pivot),
        ("HAS_DISCRETE_JUMPS", has_discrete_jumps),
        ("JUMP_REPLACES_SITE_PAIRS", jump_replaces_site_pairs),
        ("HAS_SWITCH_RINGS", has_switch_rings),
    ):
        w(f"constexpr int {cname} = {flag};")

    # Hook A compile-time scalars (NEVER embed lut.coeffs as text!)
    lut_has_coeffs = 1 if (lut is not None and lut.coeffs is not None) else 0
    lut_has_patch_coupling = 1 if (lut is not None and lut.patch_coupling is not None) else 0
    lut_bins = int(lut.bins) if (lut is not None and lut.coeffs is not None) else 0
    lut_degree = int(lut.degree) if (lut is not None and lut.coeffs is not None) else 0
    lut_n_terms = int(lut.n_terms) if (lut is not None and lut.coeffs is not None) else 0
    lut_fb = int(lut.fallback_mode) if lut is not None else 0
    lut_patch_size = int(lut.patch_size) if lut is not None else 0
    lut_min = float(lut.domain_min) if (lut is not None and lut.coeffs is not None) else 0.0
    lut_step = float(lut.bin_step) if (lut is not None and lut.coeffs is not None) else 1.0
    lut_max = float(lut.domain_max) if (lut is not None and lut.coeffs is not None) else 0.0
    lut_coord_off = float(lut.coord_offset) if (lut is not None and lut.coeffs is not None) else 0.0
    lut_inv_coord_scale = (
        (1.0 / float(lut.coord_scale)) if (lut is not None and lut.coeffs is not None) else 1.0
    )
    lut_corr_rho = float(lut.correlation_rho) if lut is not None else 0.0
    lut_corr_g = (
        math.atanh(lut_corr_rho)
        if (
            lut is not None
            and lut_fb
            in (
                int(CoupledActivityFallbackMode.ANALYTIC_PAIR),
                int(CoupledActivityFallbackMode.EXACT_CONTACT_PATCH),
            )
        )
        else 0.0
    )
    for cname, val in (
        ("LUT_BINS", lut_bins),
        ("LUT_DEGREE", lut_degree),
        ("LUT_N_TERMS", lut_n_terms),
        ("LUT_FALLBACK_MODE", lut_fb),
        ("LUT_PATCH_SIZE", lut_patch_size),
        ("LUT_HAS_COEFFS", lut_has_coeffs),
        ("LUT_HAS_PATCH_COUPLING", lut_has_patch_coupling),
    ):
        w(f"constexpr int {cname} = {val};")
    for cname, val in (
        ("LUT_MIN", lut_min),
        ("LUT_STEP", lut_step),
        ("LUT_MAX", lut_max),
        ("LUT_COORD_OFF", lut_coord_off),
        ("LUT_INV_COORD_SCALE", lut_inv_coord_scale),
        ("LUT_CORR_RHO", lut_corr_rho),
        ("LUT_CORR_G", lut_corr_g),
        ("ion_readout_elec_ref", sig.ion_readout_elec_ref),
        ("ion_readout_bound_ref", sig.ion_readout_bound_ref),
        ("ion_readout_elec_weight", sig.ion_readout_elec_weight),
        ("ion_readout_bound_weight", sig.ion_readout_bound_weight),
    ):
        w(f"constexpr double {cname} = {_hex(val)};")

    # Hook B compile-time scalars
    pivot_coupling_mode = 1 if (pivot is not None and pivot.coupling_mode == "mask_averaged") else 0
    pivot_has_body_roll_ratio = (
        1 if (pivot is not None and pivot.body_roll_ratio is not None) else 0
    )
    w(f"constexpr int PIVOT_MAX_NEWTON_ITERS = {int(pivot.max_newton_iters) if pivot else 1};")
    w(
        f"constexpr int PIVOT_USE_EXACT_HELICAL = "
        f"{int(pivot.use_exact_helical_integral) if pivot else 0};"
    )
    w(f"constexpr int PIVOT_COUPLING_MODE = {pivot_coupling_mode};")
    w(f"constexpr int PIVOT_HAS_BODY_ROLL_RATIO = {pivot_has_body_roll_ratio};")
    for cname, val in (
        ("pivot_visco_tau_s", pivot.viscoelastic_tau_s if pivot else 0.0),
        ("pivot_visco_stiffness", pivot.viscoelastic_stiffness if pivot else 0.0),
        ("pivot_newton_tol", pivot.newton_tol if pivot else 2.0e-13),
        ("pivot_residual_tol", pivot.residual_tol if pivot else 2.0e-15),
        ("pivot_force_torque_tol", pivot.force_torque_tol if pivot else 1.0e-11),
        ("pivot_min_heat_tol", pivot.min_heat_tol if pivot else -1.0e-16),
    ):
        w(f"constexpr double {cname} = {_hex(val)};")

    # Hook C compile-time scalars
    jump_remainder_mode = 1 if (dj is not None and dj.remainder_mode == "evolving") else 0
    jump_chem_integrator = 1 if (dj is not None and dj.chemistry_integrator == "rk3_simpson") else 0
    for cname, val in (
        ("N_JUMP_SPECIES", dj.n_jump_species if dj else 0),
        ("N_JUMP_CHANNELS", dj.n_jump_channels if dj else 0),
        ("N_ACTIVITY_GROUPS", int(dj.n_activity_groups) if dj else 0),
        ("JUMP_MAX_MIDPOINT_ITERS", int(dj.max_midpoint_iters) if dj else 1),
        ("JUMP_REMAINDER_MODE", jump_remainder_mode),
        ("JUMP_CHEMISTRY_INTEGRATOR", jump_chem_integrator),
    ):
        w(f"constexpr int {cname} = {val};")
    w(f"constexpr uint32_t JUMP_PRNG_CH_OFFSET = {int(dj.prng_channel_offset) if dj else 0}u;")
    w(f"constexpr uint64_t JUMP_PRNG_SALT = {int(dj.prng_seed_salt) if dj else 0}ull;")
    for cname, val in (
        ("QUANTUM_UM", dj.molecule_quantum_uM if dj else 0.0),
        ("INV_QUANTUM_UM", _safe_inv(dj.molecule_quantum_uM) if dj else 0.0),
        ("JUMP_MIDPOINT_TOL_S", dj.midpoint_tol_s if dj else 1.0e-14),
        ("JUMP_HAZARD_OVERSHOOT_TOL", dj.hazard_overshoot_tol if dj else 1.0e-12),
    ):
        w(f"constexpr double {cname} = {_hex(val)};")

    # Wave 3 (2B.5) cooperative ring-binding discrete jump compile-time scalars
    has_coop_ring_jumps = 1 if rbj is not None else 0
    n_ring_jump_ch = rbj.n_channels if rbj is not None else 0
    ring_jump_prng_off = (
        rbj.resolved_prng_channel_offset(dj.prng_channel_offset, dj.n_jump_channels)
        if (rbj is not None and dj is not None)
        else 0
    )
    for cname, val in (
        ("HAS_COOP_RING_JUMPS", has_coop_ring_jumps),
        ("N_RING_JUMP_CHANNELS", n_ring_jump_ch),
        ("RING_FREE_SUB_IDX", int(rbj.free_subunit_idx) if rbj is not None else -1),
        ("RING_FREE_LIG_IDX", int(rbj.free_ligand_idx) if rbj is not None else -1),
        ("RING_WATER_IDX", int(rbj.water_port_idx) if rbj is not None else -1),
        ("RING_PI_IDX", int(rbj.pi_port_idx) if rbj is not None else -1),
        ("RING_PROTON_IDX", int(rbj.proton_port_idx) if rbj is not None else -1),
    ):
        w(f"constexpr int {cname} = {val};")
    w(f"constexpr uint32_t RING_JUMP_PRNG_CH_OFFSET = {int(ring_jump_prng_off)}u;")

    # Hook D compile-time scalars (NEVER embed ring_weight/switch_rate/switch_log tables as text!)
    n_thinned_ch = (
        int(sw.thinned_channel_mask.size)
        if (sw is not None and sw.thinned_channel_mask is not None)
        else 0
    )
    ring_occ_mode = int(sw.ring_occupancy_mode_enum) if sw is not None else 0
    ref_trans_mode = int(sw.refresh_transition_mode_enum) if sw is not None else 0
    ref_couple_dir = int(bool(sw.refresh_couple_direction_log)) if sw is not None else 1
    allow_zero_ring = int(bool(sw.allow_zero_ring_species)) if sw is not None else 0
    disable_cont_ring_exch = (
        int(bool(sw.continuous_ring_exchange_disabled)) if sw is not None else 0
    )
    sw_tbl_mode = int(sw.switch_table_mode_enum) if sw is not None else 0
    for cname, val in (
        ("MAX_RING_SITES", int(sw.max_ring_sites) if sw else 0),
        ("REFRESH_STREAMS_PER_SHAFT", int(sw.refresh_streams_per_shaft) if sw else 0),
        ("N_THINNED_CHANNELS", n_thinned_ch),
        ("RING_OCCUPANCY_MODE", ring_occ_mode),
        ("REFRESH_TRANSITION_MODE", ref_trans_mode),
        ("REFRESH_COUPLE_DIR_LOG", ref_couple_dir),
        ("ALLOW_ZERO_RING_SPECIES", allow_zero_ring),
        ("DISABLE_CONT_RING_EXCHANGE", disable_cont_ring_exch),
        ("RING_SWITCH_TABLE_MODE", sw_tbl_mode),
    ):
        w(f"constexpr int {cname} = {val};")
    prng_base = int(sw.refresh_prng_channel_base) if sw else 0
    w(f"constexpr uint32_t REFRESH_PRNG_CH_BASE = {prng_base}u;")
    for cname, val in (
        ("RING_LOCAL_SUPPORT_LIMIT", sw.local_support_limit if sw else 0.400),
        ("RING_REVERSE_SUPPORT_LIMIT", sw.reverse_support_limit if sw else 1.0e5),
        ("RING_ENTRY_BOUND_RATE", sw.entry_bound_rate_s if sw else 0.0),
        ("RING_EXIT_BOUND_RATE", sw.exit_bound_rate_s if sw else 0.0),
    ):
        w(f"constexpr double {cname} = {_hex(val)};")

    # Physical & signaling scalars
    scalar_items = (
        ("v0", cap.v0),
        ("voltage_scale", cap.voltage_scale),
        ("thermal", cap.thermal),
        ("volume", cap.volume),
        ("gibbs_scale", cap.gibbs_scale),
        ("kb_pJ", cap.kb_pJ),
        ("capacitance", cap.capacitance),
        ("ions", cap.ions),
        ("kd", cap.kd),
        ("buffer_total", cap.buffer_total),
        ("bath_pH", cap.bath_pH),
        ("leak_scale", cap.leak_scale),
        ("angle", mot.angle),
        ("attempt_s", mot.attempt_s),
        ("intermediate", mot.intermediate),
        ("pause_factor", mot.pause_factor),
        ("base_entry", mot.base_entry),
        ("bias", mot.bias),
        ("diffusion", mot.diffusion),
        ("release_fraction", mot.release_fraction),
        ("cw_access", mot.cw_access),
        ("disrupt_tau", mot.disrupt_tau),
        ("recover_tau", mot.recover_tau),
        ("angle_gain", mot.angle_gain),
        ("prop_n0", mot.prop_n0),
        ("prop_fraction0", mot.prop_fraction0),
        ("prop_gain", mot.prop_gain),
        ("prop_limit", mot.prop_limit),
        ("prop_hill", mot.prop_hill),
        ("prop_rest_logit", mot.prop_rest_logit),
        ("unit_to_uM", mot.unit_to_uM),
        ("REG_U0", pr.reg_u0),
        ("REG_V0", pr.reg_v0),
        ("REG_WEIGHT", pr.reg_weight),
        ("energy_half", sig.energy_half),
        ("basal_act", sig.basal_act),
        ("rest_logit", sig.rest_logit),
        ("rest_carrier_fallback", sig.rest_carrier_fallback),
        ("total_carrier_fallback", sig.total_carrier_fallback),
        ("rest_bound", sig.rest_bound),
        ("total_ligand_class", sig.total_ligand_class),
        ("rest_q", sig.rest_q),
        ("rest_pmf", sig.rest_pmf),
        ("team_gain", sig.team_gain),
        ("site_logit", sig.site_logit),
        ("engagement_logit", sig.engagement_logit),
        ("carrier_report_logit", sig.carrier_report_logit),
        ("redox_logit", sig.redox_logit),
        ("pmf_logit", sig.pmf_logit),
        ("pmf_scale_mV", sig.pmf_scale_mV),
        ("rest_h", sig.rest_h),
        ("rest_carrier_primary", sig.rest_carrier_primary),
        ("total_carrier_primary", sig.total_carrier_primary),
        ("energy_redox_gain", sig.energy_redox_gain),
        ("energy_proton_gain", sig.energy_proton_gain),
        ("binding_ref", sig.binding_ref),
        ("write_k_act", sig.write_k_act),
        ("erase_k_act", sig.erase_k_act),
    )
    for cname, val in scalar_items:
        w(f"constexpr double {cname} = {_hex(val)};")

    # Precomputed reciprocals to eliminate expensive FP64 divisions on GPU
    for cname, val in (
        ("INV_THERMAL", _safe_inv(cap.thermal)),
        ("INV_OUTSIDE_FIELD", _safe_inv(float(ir.outside[pr.field_pool]))),
        ("INV_TOTAL_LIGAND_CLASS", _safe_inv(sig.total_ligand_class)),
        ("INV_TOTAL_CARRIER_PRIMARY", _safe_inv(sig.total_carrier_primary)),
        ("INV_TOTAL_CARRIER_FALLBACK", _safe_inv(sig.total_carrier_fallback)),
        ("INV_BINDING_REF", _safe_inv(sig.binding_ref)),
        ("INV_UNIT_TO_UM", _safe_inv(mot.unit_to_uM)),
        ("INV_PROP_FRACTION0", _safe_inv(mot.prop_fraction0)),
        ("INV_PROP_LIMIT", _safe_inv(mot.prop_limit)),
        ("INV_REG_U0", _safe_inv(pr.reg_u0)),
        ("INV_REG_V0", _safe_inv(pr.reg_v0)),
        ("INV_IONS", _safe_inv(cap.ions)),
        ("INV_BOUND", mot.bias / mot.base_entry if mot.base_entry != 0.0 else 0.0),
    ):
        w(f"constexpr double {cname} = {_hex(val)};")
    w("")

    # Physical & signaling constant tables
    # When HAS_STOKES_PIVOT == 1, emit [1] sentinels for legacy motor hydrodynamics tables.
    empty_f64 = np.zeros(0, dtype=np.float64)
    for name, arr, ct in (
        ("c_model_initial", ir.model_initial, "double"),
        ("c_outside", ir.outside, "double"),
        ("c_free_kinetic0", ir.free_kinetic0, "double"),
        ("c_mu_out", ir.mu_out, "double"),
        ("c_gibbs_ref", ir.gibbs_ref, "double"),
        ("c_gibbs_mu", ir.gibbs_mu, "double"),
        ("c_valence", ir.pool_valence, "double"),
        ("c_drive0", ir.drive0, "double"),
        ("c_charge_nu", ir.charge_nu, "double"),
        ("c_capacity", ir.capacity, "double"),
        ("c_share", ir.share, "double"),
        ("c_outside_activity", ir.outside_activity, "double"),
        ("c_motor_body", empty_f64 if has_stokes_pivot else mot.motor_body, "double"),
        ("c_motor_gears", empty_f64 if has_stokes_pivot else mot.motor_gears, "double"),
        ("c_grouped", empty_f64 if has_stokes_pivot else mot.grouped_resistance, "double"),
        ("c_hydro_coupling", empty_f64 if has_stokes_pivot else mot.hydro_coupling, "double"),
        ("c_fluid", empty_f64 if has_stokes_pivot else mot.fluid_coeffs, "double"),
        ("c_body_mu", ir.body_mu, "double"),
        ("c_signal0", ir.signal0, "double"),
        ("c_start_delta", ir.start_delta, "double"),
        ("c_signal_mu", ir.signal_mu, "double"),
        ("c_signal_z", ir.signal_z, "double"),
        ("c_port_map", ir.port_map, "int"),
        ("c_port_external", ir.port_external, "int"),
        ("c_setpoint", sig.setpoint, "double"),
        ("c_abundance", sig.abundance, "double"),
        ("c_mixture", sig.mixture, "double"),
        ("c_mark_weight", sig.mark_weight, "double"),
        ("c_mark_class", sig.mark_class, "int"),
        ("c_chain_totals", sig.chain_totals, "double"),
        (
            "c_inv_chain_totals",
            np.where(sig.chain_totals != 0.0, 1.0 / sig.chain_totals, 0.0),
            "double",
        ),
        (
            "c_demand",
            sig.demand if total_sites > 0 else np.zeros((4, 1), dtype=np.float64),
            "double",
        ),
        ("c_budget", sig.budget, "double"),
        ("c_half_sat", sig.half_sat, "double"),
        ("c_renewal_K", sig.renewal_k, "double"),
        ("c_renewal_ref", sig.renewal_ref, "double"),
        ("c_inv_free_kinetic0", 1.0 / ir.free_kinetic0, "double"),
        ("c_log_free_kinetic0", np.log(ir.free_kinetic0), "double"),
    ):
        emit_const(name, arr, ct)
    w("")

    # Hook A small constant fallback tables (coeffs live in read-only global memory via __ldg!)
    lut_cw_arr = (
        lut.class_weights
        if (lut is not None and lut.class_weights is not None)
        else np.zeros(3, dtype=np.float64)
    )
    lut_pc_arr = (
        lut.patch_coupling
        if (lut is not None and lut.patch_coupling is not None)
        else np.zeros((1, 1), dtype=np.float64)
    )
    emit_const("c_lut_class_weights", lut_cw_arr, "double")
    emit_const("c_lut_patch_coupling", lut_pc_arr, "double")

    # Hook B constant tables (10,592 B enabled; +256 B body_roll_ratio; [1] sentinels disabled)
    if pivot is not None:
        emit_const("c_pivot_R", pivot.resistance_matrix, "double")
        emit_const("c_pivot_body", pivot.body_velocity_map, "double")
        emit_const("c_pivot_link", pivot.pivot_link, "double")
        emit_const("c_pivot_ratio", pivot.pivot_ratio, "double")
        emit_const("c_pivot_axis", pivot.shaft_axes, "double")
        emit_const("c_pivot_drag", pivot.pivot_drag, "double")
        emit_const(
            "c_pivot_body_roll_ratio",
            pivot.body_roll_ratio
            if pivot.body_roll_ratio is not None
            else np.array([1.0], dtype=np.float64),
            "double",
        )
    else:
        for piv_name in (
            "c_pivot_R",
            "c_pivot_body",
            "c_pivot_link",
            "c_pivot_ratio",
            "c_pivot_axis",
            "c_pivot_drag",
        ):
            emit_const(piv_name, empty_f64, "double")
        emit_const("c_pivot_body_roll_ratio", np.array([1.0], dtype=np.float64), "double")

    # Hook C compact tables: species/group tables in __constant__, per-channel tables
    # in __device__ const (.rodata / L2 __ldg) so __constant__ stays <= 52 KiB even
    # with all 4 hooks + evolving remainder + 768+ channels enabled simultaneously!
    def _narrow(arr: np.ndarray, dtype: type[np.signedinteger], label: str) -> np.ndarray:
        info = np.iinfo(dtype)
        a = np.asarray(arr)
        if a.size > 0 and (int(np.min(a)) < info.min or int(np.max(a)) > info.max):
            raise ValueError(
                f"{label} values [{int(np.min(a))}, {int(np.max(a))}] exceed "
                f"{dtype.__name__} range [{info.min}, {info.max}]"
            )
        return a.astype(dtype)

    if dj is not None:
        if jump_remainder_mode == 1:
            sp_to_slot = np.full(ir.n_internal, -1, dtype=np.int16)
            for s_idx, sp_val in enumerate(dj.species_indices.tolist()):
                sp_to_slot[int(sp_val)] = s_idx
            emit_const("c_sp_to_jump_slot", sp_to_slot, "int16_t")
        else:
            emit_const("c_sp_to_jump_slot", np.array([-1], dtype=np.int16), "int16_t")
        emit_const("c_jump_sp_idx", _narrow(dj.species_indices, np.int16, "sp_idx"), "int16_t")
        emit_const("c_jump_init_copies", _narrow(dj.initial_copies, np.int32, "copies"), "int32_t")
        emit_rodata("c_jump_src", _narrow(dj.src_species, np.int16, "src_species"), "int16_t")
        emit_rodata("c_jump_dst", _narrow(dj.dst_species, np.int16, "dst_species"), "int16_t")
        emit_rodata("c_jump_cin", _narrow(dj.cofactor_in, np.int16, "cofactor_in"), "int16_t")
        emit_rodata("c_jump_cout", _narrow(dj.cofactor_out, np.int16, "cofactor_out"), "int16_t")
        emit_rodata("c_jump_prxn", _narrow(dj.parent_rxn_id, np.int16, "parent_rxn"), "int16_t")
        emit_rodata("c_jump_grp", _narrow(dj.channel_group, np.int16, "channel_grp"), "int16_t")
        emit_rodata("c_jump_cls", _narrow(dj.team_class, np.int8, "team_class"), "int8_t")
        emit_rodata("c_jump_dir", _narrow(dj.direction, np.int8, "direction"), "int8_t")
        emit_rodata("c_jump_rev", _narrow(dj.is_reverse, np.int8, "is_reverse"), "int8_t")
        emit_rodata("c_jump_psgn", _narrow(dj.parent_rxn_sign, np.int8, "parent_sgn"), "int8_t")
        emit_rodata("c_jump_rate_const", dj.rate_const, "double")
        emit_const("c_jump_grp_cls", _narrow(dj.group_team_class, np.int8, "grp_cls"), "int8_t")
        emit_const("c_jump_grp_shift", dj.group_shift_delta, "double")
    else:
        empty_i16 = np.zeros(0, dtype=np.int16)
        empty_i32 = np.zeros(0, dtype=np.int32)
        empty_i8 = np.zeros(0, dtype=np.int8)
        emit_const("c_sp_to_jump_slot", np.array([-1], dtype=np.int16), "int16_t")
        emit_const("c_jump_sp_idx", empty_i16, "int16_t")
        emit_const("c_jump_init_copies", empty_i32, "int32_t")
        emit_rodata("c_jump_src", empty_i16, "int16_t")
        emit_rodata("c_jump_dst", empty_i16, "int16_t")
        emit_rodata("c_jump_cin", empty_i16, "int16_t")
        emit_rodata("c_jump_cout", empty_i16, "int16_t")
        emit_rodata("c_jump_prxn", empty_i16, "int16_t")
        emit_rodata("c_jump_grp", empty_i16, "int16_t")
        emit_rodata("c_jump_cls", empty_i8, "int8_t")
        emit_rodata("c_jump_dir", empty_i8, "int8_t")
        emit_rodata("c_jump_rev", empty_i8, "int8_t")
        emit_rodata("c_jump_psgn", empty_i8, "int8_t")
        emit_rodata("c_jump_rate_const", empty_f64, "double")
        emit_const("c_jump_grp_cls", empty_i8, "int8_t")
        emit_const("c_jump_grp_shift", np.zeros((1, max(n_classes, 1)), dtype=np.float64), "double")

    # Wave 3 (2B.5) cooperative ring-binding lookup tables strictly in .rodata (+0 B __constant__!)
    empty_ring_i16 = np.zeros(0, dtype=np.int16)
    if rbj is not None:
        ring_kfwd = np.array(
            [
                float(ir.reactions[sr.exchange_first + 4 * j + p].k_fwd)
                for j in range(ir.n_shafts)
                for p in range(4)
            ],
            dtype=np.float64,
        )
        ring_krev = np.array(
            [
                float(ir.reactions[sr.exchange_first + 4 * j + p].k_rev)
                for j in range(ir.n_shafts)
                for p in range(4)
            ],
            dtype=np.float64,
        )
        ring_rxn_ids = np.array(
            [
                int(sr.exchange_first + 4 * j + p)
                for j in range(ir.n_shafts)
                for p in range(4)
            ],
            dtype=np.int32,
        )
        emit_rodata(
            "c_ring_local_lig_idx",
            _narrow(rbj.local_ligand_indices, np.int16, "ring_local_lig_idx"),
            "int16_t",
        )
        emit_rodata("c_ring_kfwd", ring_kfwd, "double")
        emit_rodata("c_ring_krev", ring_krev, "double")
        emit_rodata(
            "c_ring_rxn_id",
            _narrow(ring_rxn_ids, np.int16, "ring_rxn_id"),
            "int16_t",
        )
    else:
        emit_rodata("c_ring_local_lig_idx", empty_ring_i16, "int16_t")
        emit_rodata("c_ring_kfwd", empty_f64, "double")
        emit_rodata("c_ring_krev", empty_f64, "double")
        emit_rodata("c_ring_rxn_id", empty_ring_i16, "int16_t")

    # Hook D tiny constant scalars/masks ([1] sentinels when disabled; large lookup
    # tables ring_weight / switch_rate / switch_log live in read-only global __ldg!)
    empty_i8_d = np.zeros(0, dtype=np.int8)
    empty_u8_d = np.zeros(0, dtype=np.uint8)
    if sw is not None:
        rr = sw.refresh_rates_s
        inv_rr = np.where(rr > 0.0, 1.0 / np.where(rr > 0.0, rr, 1.0), 0.0)
        emit_const("c_refresh_rate", rr, "double")
        emit_const("c_inv_refresh_rate", inv_rr, "double")
        emit_const("c_init_ring_states", np.array(sw.initial_ring_states, dtype=np.int8), "int8_t")
        emit_const(
            "c_thinned_ch_mask",
            sw.thinned_channel_mask if sw.thinned_channel_mask is not None else empty_u8_d,
            "uint8_t",
        )
        emit_const(
            "c_refresh_step_delta",
            np.array(sw.resolved_refresh_step_deltas, dtype=np.int8)
            if sw.refresh_streams_per_shaft > 0
            else empty_i8_d,
            "int8_t",
        )
    else:
        emit_const("c_refresh_rate", empty_f64, "double")
        emit_const("c_inv_refresh_rate", empty_f64, "double")
        emit_const("c_init_ring_states", empty_i8_d, "int8_t")
        emit_const("c_thinned_ch_mask", empty_u8_d, "uint8_t")
        emit_const("c_refresh_step_delta", empty_i8_d, "int8_t")
    w("")

    # Class offsets/counts as compile-time constexpr arrays for full loop unrolling
    cls_site_off: list[int] = []
    cls_site_cnt: list[int] = []
    acc_off = 0
    for cnt in sig.class_site_counts:
        cls_site_off.append(acc_off)
        cls_site_cnt.append(int(cnt))
        acc_off += int(cnt)
    if not cls_site_off:
        cls_site_off = [0]
        cls_site_cnt = [0]
    w(
        f"__device__ __constant__ int CLS_SITE_OFF[N_CLASSES] = "
        f"{{{', '.join(map(str, cls_site_off))}}};"
    )
    total_const_bytes += 4 * len(cls_site_off)
    w(
        f"__device__ __constant__ int CLS_SITE_CNT[N_CLASSES] = "
        f"{{{', '.join(map(str, cls_site_cnt))}}};"
    )
    total_const_bytes += 4 * len(cls_site_cnt)

    # Write/erase pair tables + per-site cofactor rate sums + warp pattern gather tables.
    # When Hook C replaces continuous site pairs, validate pair tables if n_pairs > 0
    # and emit compact [1] / [1][1] sentinels to reclaim ~15 KiB of __constant__ memory.
    emit_continuous_pairs = n_pairs > 0 and not (has_discrete_jumps and jump_replaces_site_pairs)
    if n_pairs > 0:
        pair_lo = np.empty(n_pairs, dtype=np.int32)
        pair_hi = np.empty(n_pairs, dtype=np.int32)
        pair_cls = np.empty(n_pairs, dtype=np.int32)
        pair_acc_w = np.empty(n_pairs, dtype=np.float64)
        pair_acc_e = np.empty(n_pairs, dtype=np.float64)
        pair_wf = np.empty(n_pairs, dtype=np.float64)
        pair_wr = np.empty(n_pairs, dtype=np.float64)
        pair_ef = np.empty(n_pairs, dtype=np.float64)
        pair_er = np.empty(n_pairs, dtype=np.float64)

        for p in range(n_pairs):
            j = 2 * p
            rx_write = ir.reactions[sr.write_first + j]
            rx_erase = ir.reactions[sr.write_first + j + 1]
            cls_w = int(sig.writing_class[j])
            cls_e = int(sig.writing_class[j + 1])
            if cls_w != cls_e or not (0 <= cls_w < n_classes) or cls_site_cnt[cls_w] <= 0:
                raise ValueError(
                    f"Codegen refused inconsistent pair {p} class ({cls_w}, {cls_e}) "
                    f"for class_site_counts={cls_site_cnt}"
                )
            if (
                rx_write.modifier.kind != "site_write_erase"
                or rx_write.modifier.direction != 0
                or rx_write.modifier.team_class != cls_w
                or rx_erase.modifier.kind != "site_write_erase"
                or rx_erase.modifier.direction != 1
                or rx_erase.modifier.team_class != cls_w
            ):
                raise ValueError(
                    f"Codegen refused inconsistent pair {p} modifier metadata "
                    f"(write={rx_write.modifier}, erase={rx_erase.modifier}, cls={cls_w})"
                )
            if len(rx_write.reactants) != 2 or len(rx_write.products) != 2:
                raise ValueError(f"Codegen refused pair {p} write stoichiometry: {rx_write}")
            lo_sp = int(rx_write.reactants[0])
            hi_sp = int(rx_write.products[0])
            if (
                rx_write.reactants != (lo_sp, sr.donor_idx)
                or rx_write.products != (hi_sp, sr.byproduct_idx)
                or rx_erase.reactants != (hi_sp, sr.erase_cosubstrate_idx)
                or rx_erase.products != (lo_sp, sr.erase_product_idx)
                or lo_sp == hi_sp
            ):
                raise ValueError(
                    f"Codegen refused pair {p} write/erase endpoint or cofactor mismatch: "
                    f"write={rx_write.reactants}->{rx_write.products}, "
                    f"erase={rx_erase.reactants}->{rx_erase.products}"
                )
            cls_lo = sr.site_first + cls_site_off[cls_w]
            cls_hi = cls_lo + cls_site_cnt[cls_w]
            if not (cls_lo <= lo_sp < cls_hi and cls_lo <= hi_sp < cls_hi):
                raise ValueError(
                    f"Codegen refused pair {p} out-of-class endpoints ({lo_sp}, {hi_sp}) "
                    f"for class {cls_w} slice [{cls_lo}, {cls_hi})"
                )
            pair_lo[p] = lo_sp
            pair_hi[p] = hi_sp
            pair_cls[p] = cls_w
            pair_acc_w[p] = float(sig.site_access[j])
            pair_acc_e[p] = float(sig.site_access[j + 1])
            pair_wf[p] = float(rx_write.k_fwd)
            pair_wr[p] = float(rx_write.k_rev)
            pair_ef[p] = float(rx_erase.k_fwd)
            pair_er[p] = float(rx_erase.k_rev)

        if n_pairs > 1 and np.any(np.diff(pair_cls) < 0):
            raise ValueError(
                f"Codegen refused non-monotonic pair_cls ordering: {pair_cls.tolist()}"
            )

        pair_cls_off = [0]
        for c_id in range(n_classes):
            pair_cls_off.append(pair_cls_off[-1] + int(np.sum(pair_cls == c_id)))

        pair_lo_rel = np.array(
            [
                int(pair_lo[p]) - (sr.site_first + cls_site_off[int(pair_cls[p])])
                for p in range(n_pairs)
            ],
            dtype=np.int32,
        )
        pair_hi_rel = np.array(
            [
                int(pair_hi[p]) - (sr.site_first + cls_site_off[int(pair_cls[p])])
                for p in range(n_pairs)
            ],
            dtype=np.int32,
        )
        for p in range(n_pairs):
            cnt_p = cls_site_cnt[int(pair_cls[p])]
            if not (0 <= int(pair_lo_rel[p]) < cnt_p and 0 <= int(pair_hi_rel[p]) < cnt_p):
                raise ValueError(
                    f"Codegen refused out-of-bounds class-local pair indices "
                    f"({int(pair_lo_rel[p])}, {int(pair_hi_rel[p])}) for class size {cnt_p}"
                )
        pair_aw_wf = pair_acc_w * pair_wf
        pair_aw_wr = pair_acc_w * pair_wr
        pair_ae_ef = pair_acc_e * pair_ef
        pair_ae_er = pair_acc_e * pair_er

        # Pre-aggregated per-site cofactor rate sums for fused NET_MODE==0 thread path
        site_wf_sum = np.zeros(total_sites, dtype=np.float64)
        site_wr_sum = np.zeros(total_sites, dtype=np.float64)
        site_ef_sum = np.zeros(total_sites, dtype=np.float64)
        site_er_sum = np.zeros(total_sites, dtype=np.float64)
        for p in range(n_pairs):
            lo_s = int(pair_lo[p]) - sr.site_first
            hi_s = int(pair_hi[p]) - sr.site_first
            site_wf_sum[lo_s] += pair_aw_wf[p]
            site_wr_sum[hi_s] += pair_aw_wr[p]
            site_ef_sum[hi_s] += pair_ae_ef[p]
            site_er_sum[lo_s] += pair_ae_er[p]

        # Deterministic ascending-order pattern gather adjacency table for warp mode
        pat_deg_list: list[list[tuple[int, int]]] = [[] for _ in range(total_sites)]
        for p in range(n_pairs):
            lo_s = int(pair_lo[p]) - sr.site_first
            hi_s = int(pair_hi[p]) - sr.site_first
            pat_deg_list[lo_s].append((p, -1))
            pat_deg_list[hi_s].append((p, 1))
        max_pat_deg = max(len(adj) for adj in pat_deg_list)
        pat_deg = np.array([len(adj) for adj in pat_deg_list], dtype=np.int32)
        pat_pair = np.full((total_sites, max(max_pat_deg, 1)), -1, dtype=np.int32)
        pat_sign = np.zeros((total_sites, max(max_pat_deg, 1)), dtype=np.int32)
        for s_idx, adj in enumerate(pat_deg_list):
            for m, (p_id, sgn) in enumerate(adj):
                pat_pair[s_idx, m] = p_id
                pat_sign[s_idx, m] = sgn
    else:
        pair_cls_off = [0] * (max(n_classes, 1) + 1)
        max_pat_deg = 1
        pair_lo = np.zeros(1, dtype=np.int32)
        pair_hi = np.zeros(1, dtype=np.int32)
        pair_lo_rel = np.zeros(1, dtype=np.int32)
        pair_hi_rel = np.zeros(1, dtype=np.int32)
        pair_cls = np.zeros(1, dtype=np.int32)
        pair_aw_wf = np.zeros(1, dtype=np.float64)
        pair_aw_wr = np.zeros(1, dtype=np.float64)
        pair_ae_ef = np.zeros(1, dtype=np.float64)
        pair_ae_er = np.zeros(1, dtype=np.float64)
        site_wf_sum = np.zeros(max(total_sites, 1), dtype=np.float64)
        site_wr_sum = np.zeros(max(total_sites, 1), dtype=np.float64)
        site_ef_sum = np.zeros(max(total_sites, 1), dtype=np.float64)
        site_er_sum = np.zeros(max(total_sites, 1), dtype=np.float64)
        pat_deg = np.zeros(max(total_sites, 1), dtype=np.int32)
        pat_pair = np.full((max(total_sites, 1), 1), -1, dtype=np.int32)
        pat_sign = np.zeros((max(total_sites, 1), 1), dtype=np.int32)

    w(
        f"__device__ __constant__ int PAIR_CLS_OFF[N_CLASSES + 1] = "
        f"{{{', '.join(map(str, pair_cls_off))}}};"
    )
    total_const_bytes += 4 * len(pair_cls_off)
    if emit_continuous_pairs:
        w(f"constexpr int MAX_PAT_DEG = {max(max_pat_deg, 1)};")
        emit_const("c_pair_lo", pair_lo, "int")
        emit_const("c_pair_hi", pair_hi, "int")
        emit_const("c_pair_lo_rel", pair_lo_rel, "int")
        emit_const("c_pair_hi_rel", pair_hi_rel, "int")
        emit_const("c_pair_cls", pair_cls, "int")
        emit_const("c_pair_aw_wf", pair_aw_wf, "double")
        emit_const("c_pair_aw_wr", pair_aw_wr, "double")
        emit_const("c_pair_ae_ef", pair_ae_ef, "double")
        emit_const("c_pair_ae_er", pair_ae_er, "double")
        emit_const("c_site_wf_sum", site_wf_sum, "double")
        emit_const("c_site_wr_sum", site_wr_sum, "double")
        emit_const("c_site_ef_sum", site_ef_sum, "double")
        emit_const("c_site_er_sum", site_er_sum, "double")
        emit_const("c_pat_deg", pat_deg, "int")
        emit_const("c_pat_pair", pat_pair, "int")
        emit_const("c_pat_sign", pat_sign, "int")
    else:
        w("constexpr int MAX_PAT_DEG = 1;")
        sent_i = np.zeros(1, dtype=np.int32)
        sent_f = np.zeros(1, dtype=np.float64)
        sent_i2d = np.zeros((1, 1), dtype=np.int32)
        emit_const("c_pair_lo", sent_i, "int")
        emit_const("c_pair_hi", sent_i, "int")
        emit_const("c_pair_lo_rel", sent_i, "int")
        emit_const("c_pair_hi_rel", sent_i, "int")
        emit_const("c_pair_cls", sent_i, "int")
        emit_const("c_pair_aw_wf", sent_f, "double")
        emit_const("c_pair_aw_wr", sent_f, "double")
        emit_const("c_pair_ae_ef", sent_f, "double")
        emit_const("c_pair_ae_er", sent_f, "double")
        emit_const("c_site_wf_sum", sent_f, "double")
        emit_const("c_site_wr_sum", sent_f, "double")
        emit_const("c_site_ef_sum", sent_f, "double")
        emit_const("c_site_er_sum", sent_f, "double")
        emit_const("c_pat_deg", sent_i, "int")
        emit_const("c_pat_pair", sent_i2d, "int")
        emit_const("c_pat_sign", sent_i2d, "int")
    w("")

    # Charged species table for warp-parallel chemical_charge
    charged_ids = [i for i in range(ir.n_internal) if float(ir.signal_z[i]) != 0.0]
    w(f"constexpr int N_CHARGED = {len(charged_ids)};")
    emit_const("c_charge_idx", np.array(charged_ids, dtype=np.int32), "int")
    emit_const(
        "c_charge_z",
        np.array([float(ir.signal_z[i]) for i in charged_ids], dtype=np.float64),
        "double",
    )
    w("")

    # Coalesced SoA views, squaring, and FMA-immune two-word Kahan EFT (__dadd_rn / __dsub_rn)
    w("struct ConstSoA {")
    w("    const double* __restrict__ ptr;")
    w("    int stride;")
    w("    __device__ __forceinline__ const double& operator[](int i) const {")
    w("        return ptr[static_cast<ptrdiff_t>(i) * stride];")
    w("    }")
    w("};")
    w("struct SoA {")
    w("    double* __restrict__ ptr;")
    w("    int stride;")
    w("    __device__ __forceinline__ double& operator[](int i) const {")
    w("        return ptr[static_cast<ptrdiff_t>(i) * stride];")
    w("    }")
    w("    __device__ __forceinline__ operator ConstSoA() const { return ConstSoA{ptr, stride}; }")
    w("};")
    w("__device__ __forceinline__ double sq(double x) { return x * x; }")
    w("template <typename T>")
    w("__device__ __forceinline__ T ro_ldg(const T* __restrict__ ptr) {")
    w("#ifdef __CUDA_ARCH__")
    w("    return __ldg(ptr);")
    w("#else")
    w("    return *ptr;")
    w("#endif")
    w("}")
    w("__device__ __forceinline__ double pow_int_exact(double s, int exp) {")
    w("    if (exp <= 0) return 1.0;")
    w("    if (exp == 1) return s;")
    w("    if (exp == 2) return s * s;")
    w("    if (exp == 3) return (s * s) * s;")
    w("    if (exp == 4) return sq(sq(s));")
    w("    if (exp == 5) return sq(sq(s)) * s;")
    w("    int rem = exp;")
    w("    double base = s;")
    w("    double acc = 1.0;")
    w("    bool has_acc = false;")
    w("    while (rem > 0) {")
    w("        if (rem & 1) {")
    w("            acc = has_acc ? (acc * base) : base;")
    w("            has_acc = true;")
    w("        }")
    w("        rem >>= 1;")
    w("        if (rem > 0) base = sq(base);")
    w("    }")
    w("    return acc;")
    w("}")
    w("// FMA-immune two-word Kahan error-free transformation (safe under --fmad=true).")
    w("__device__ __forceinline__ void kahan_plus(double &total, double &err, double value) {")
    w("    const double y = __dsub_rn(value, err);")
    w("    const double t = __dadd_rn(total, y);")
    w("    err = __dsub_rn(__dsub_rn(t, total), y);")
    w("    total = t;")
    w("}")
    w("__device__ __forceinline__ void acc_extent_soa(")
    w("    double* __restrict__ rxn, double* __restrict__ rc, int stride, int b, int k, double dv")
    w(") {")
    w("    const size_t idx = static_cast<size_t>(k) * stride + b;")
    w("    double t = rxn[idx], e = rc[idx];")
    w("    kahan_plus(t, e, dv);")
    w("    rxn[idx] = t; rc[idx] = e;")
    w("}")
    w("")

    # 1. Compiled sparse chemical_charge(x)
    w("// Compiled sparse chemical_charge: sums only nonzero-valence internal species.")
    w("template <typename XArr>")
    w("__device__ __noinline__ double compiled_chemical_charge(XArr x) {")
    if charged_ids:
        w("    double q = 0.0;")
        for i in charged_ids:
            z = float(ir.signal_z[i])
            w(f"    q += ({_hex(z)}) * (x[{i}] - c_signal0[{i}]);")
        w("    return q * 0.001;")
    else:
        w("    (void)x;")
        w("    return 0.0;")
    w("}")
    w("")

    # 2. Compiled sparse active bioenergetic cycles
    # Defensively cross-verify rank-2 (km, sat_index) tables against every cycle's
    # declared saturation spec before lowering so saturation can never be stripped or skewed.
    if (
        ir.km.ndim != 2
        or ir.sat_index.ndim != 2
        or not np.issubdtype(ir.sat_index.dtype, np.integer)
        or ir.km.shape[0] != ir.n_cycles
        or ir.sat_index.shape != ir.km.shape
    ):
        raise ValueError(
            f"Codegen refused malformed saturation tables: km shape={ir.km.shape}, "
            f"sat_index shape={ir.sat_index.shape}, dtype={ir.sat_index.dtype}, "
            f"n_cycles={ir.n_cycles}"
        )
    if len(ir.cycles) != ir.n_cycles:
        raise ValueError(
            f"Codegen refused cycles length {len(ir.cycles)} != n_cycles {ir.n_cycles}"
        )
    verified_cycle_sat: list[list[tuple[int, float]]] = []
    for k in range(ir.n_cycles):
        cyc_spec = ir.cycles[k]
        tbl_sat: list[tuple[int, float]] = []
        for m in range(ir.nk):
            km_v = float(ir.km[k, m])
            sid = int(ir.sat_index[k, m])
            if not math.isfinite(km_v) or km_v < 0.0:
                raise ValueError(f"Codegen refused invalid km[{k},{m}]={km_v!r}")
            if km_v > 0.0:
                if not (0 <= sid < 2 * ir.n_pools):
                    raise ValueError(
                        f"Codegen refused out-of-range sat_index[{k},{m}]={sid} "
                        f"for n_pools={ir.n_pools}"
                    )
                tbl_sat.append((sid, km_v))
            elif sid != -1 and not (0 <= sid < 2 * ir.n_pools):
                raise ValueError(
                    f"Codegen refused invalid inactive sat_index[{k},{m}]={sid} "
                    f"(must be -1 or in [0, {2 * ir.n_pools}))"
                )
        decl_sat: list[tuple[int, float]] = []
        for s_raw, v_raw in cyc_spec.saturation:
            if (
                isinstance(s_raw, (bool, np.bool_))
                or not isinstance(s_raw, (int, np.integer))
                or isinstance(v_raw, (bool, np.bool_))
                or not isinstance(v_raw, (int, float, np.integer, np.floating))
            ):
                raise ValueError(
                    f"Codegen refused cycle {k} ({cyc_spec.name}) non-numeric saturation entry "
                    f"({s_raw!r}, {v_raw!r})"
                )
            decl_sat.append((int(s_raw), float(v_raw)))
        if len(decl_sat) != len(tbl_sat):
            raise ValueError(
                f"Codegen refused cycle {k} ({cyc_spec.name}) saturation count mismatch: "
                f"declared={decl_sat!r} vs table={tbl_sat!r}"
            )
        for t_idx, ((sp_sid, sp_km), (tb_sid, tb_km)) in enumerate(
            zip(decl_sat, tbl_sat, strict=True)
        ):
            if (
                sp_sid != tb_sid
                or not (math.isfinite(sp_km) and sp_km > 0.0)
                or not math.isclose(sp_km, tb_km, rel_tol=1.0e-12, abs_tol=0.0)
            ):
                raise ValueError(
                    f"Codegen refused cycle {k} ({cyc_spec.name}) saturation term {t_idx} "
                    f"mismatch: declared=({sp_sid}, {sp_km!r}) vs table=({tb_sid}, {tb_km!r})"
                )
        verified_cycle_sat.append(tbl_sat)

    def emit_cycle_body(
        k: int, indent: str, rate_var: str = "r", emit_scatter: bool = True
    ) -> None:
        w(f"{indent}double rel = 0.0;")
        for i in range(ir.n_pools):
            nu = float(ir.inside_nu[k, i])
            if nu != 0.0:
                w(f"{indent}rel += ({_hex(nu)}) * logs[{i}];")
        w(f"{indent}double aff = c_drive0[{k}] + rel;")
        field_nu = float(ir.outside_nu[k, pr.field_pool])
        if field_nu != 0.0:
            w(f"{indent}aff += ({_hex(field_nu)}) * lg;")
        cz = float(ir.charge_nu[k])
        if cz != 0.0:
            w(f"{indent}aff += ({_hex(cz)}) * v_rel;")
        sat_terms: list[tuple[str, float]] = []
        for sid, km_v in verified_cycle_sat[k]:
            if sid < ir.n_pools:
                c_expr = f"free_c[{sid}]"
            elif sid == pr.field_pool + ir.n_pools:
                c_expr = "g_mM"
            else:
                c_expr = f"c_outside[{sid - ir.n_pools}]"
            sat_terms.append((c_expr, km_v))
        if sat_terms:
            num_expr = " * ".join(f"({c})" for c, _ in sat_terms)
            den_expr = " * ".join(f"(({c}) + ({_hex(km_v)}))" for c, km_v in sat_terms)
            w(f"{indent}const double sat = ({num_expr}) / ({den_expr});")
        else:
            w(f"{indent}const double sat = 1.0;")
        pref = f"({_hex(-float(ir.capacity[k]) * float(ir.outside_activity[k]))})"
        if k == pr.valve_low_cycle:
            pref += " * low_valve"
        elif k == pr.valve_high_cycle:
            pref += " * (1.0 - low_valve)"
        inv_sh = _hex(1.0 / float(ir.share[k]))
        w(f"{indent}double {rate_var} = {pref} * sat * expm1(aff * ({inv_sh}));")
        if pr.reg_substrate_pool >= 0 and pr.reg_weight != 0.0:
            if k == pr.reg_cycle_ids[0]:
                w(f"{indent}{rate_var} *= reg0;")
            elif k == pr.reg_cycle_ids[1]:
                w(f"{indent}{rate_var} *= reg1;")
            elif k == pr.reg_cycle_ids[2]:
                w(f"{indent}{rate_var} *= reg2;")
        if emit_scatter:
            w(f"{indent}cycle_out[{k}] = {rate_var};")
            for i in range(ir.n_pools):
                nu = float(ir.inside_nu[k, i])
                if nu != 0.0:
                    w(f"{indent}cell_out[{i}] += {rate_var} * ({_hex(nu)});")
            for i in range(ir.n_pools):
                nu = float(ir.outside_nu[k, i])
                if nu != 0.0:
                    w(f"{indent}boundary_out[{i}] -= {rate_var} * ({_hex(nu)});")
            w(f"{indent}const double q = -{rate_var} * aff * gibbs_scale;")
            w(f"{indent}heat_out += q;")
            w(f"{indent}min_heat_out = fmin(min_heat_out, q);")
        else:
            w(f"{indent}rate_out = {rate_var};")
            w(f"{indent}heat_out = -{rate_var} * aff * gibbs_scale;")

    w("// Compiled straight-line active bioenergetic cycles.")
    w("__device__ __noinline__ void compiled_eval_cycles(")
    w("    const double* __restrict__ free_c,")
    w("    const double* __restrict__ logs,")
    w("    double g_mM, double lg, double v_rel, double low_valve,")
    w("    double* __restrict__ cycle_out,")
    w("    double* __restrict__ cell_out,")
    w("    double* __restrict__ boundary_out,")
    w("    double& heat_out, double& min_heat_out")
    w(") {")
    w("    (void)free_c; (void)logs; (void)g_mM; (void)lg; (void)v_rel; (void)low_valve;")
    w("    (void)cell_out; (void)boundary_out; (void)heat_out; (void)min_heat_out;")
    if pr.reg_substrate_pool >= 0 and pr.reg_weight != 0.0:
        w("    const double u_reg = (free_c[POOL_EHI] / free_c[POOL_ELO]) * INV_REG_U0;")
        w("    const double v_reg = free_c[REG_SUBSTRATE_POOL] * INV_REG_V0;")
        w("    const double reg0 = 1.0 + REG_WEIGHT * (2.0 * v_reg / (1.0 + v_reg) - 1.0);")
        w("    const double reg1 = 1.0 + REG_WEIGHT * (2.0 / (1.0 + u_reg) - 1.0);")
        w("    const double reg2 = 1.0 + REG_WEIGHT * (2.0 * u_reg / (1.0 + u_reg) - 1.0);")
    for k in range(ir.n_cycles):
        if float(ir.capacity[k]) == 0.0:
            w(f"    cycle_out[{k}] = 0.0; // inactive cycle {k}")
            continue
        w(f"    {{ // active cycle {k}")
        emit_cycle_body(k, "        ", "r", emit_scatter=True)
        w("    }")
    w("}")
    w("")

    # Warp-parallel single-cycle evaluator + CSR gather tables for pools
    active_cycs = [k for k in range(ir.n_cycles) if float(ir.capacity[k]) != 0.0]
    w(f"constexpr int N_ACTIVE_CYCLES = {len(active_cycs)};")
    emit_const("c_active_cyc_id", np.array(active_cycs, dtype=np.int32), "int")
    pool_cyc_off = [0]
    pool_cyc_slot: list[int] = []
    pool_cyc_nu: list[float] = []
    bnd_cyc_off = [0]
    bnd_cyc_slot: list[int] = []
    bnd_cyc_nu: list[float] = []
    for i in range(ir.n_pools):
        for slot, k in enumerate(active_cycs):
            nu = float(ir.inside_nu[k, i])
            if nu != 0.0:
                pool_cyc_slot.append(slot)
                pool_cyc_nu.append(nu)
            bnu = float(ir.outside_nu[k, i])
            if bnu != 0.0:
                bnd_cyc_slot.append(slot)
                bnd_cyc_nu.append(-bnu)
        pool_cyc_off.append(len(pool_cyc_slot))
        bnd_cyc_off.append(len(bnd_cyc_slot))
    emit_const("c_pool_cyc_off", np.array(pool_cyc_off, dtype=np.int32), "int")
    emit_const("c_pool_cyc_slot", np.array(pool_cyc_slot, dtype=np.int32), "int")
    emit_const("c_pool_cyc_nu", np.array(pool_cyc_nu, dtype=np.float64), "double")
    emit_const("c_bnd_cyc_off", np.array(bnd_cyc_off, dtype=np.int32), "int")
    emit_const("c_bnd_cyc_slot", np.array(bnd_cyc_slot, dtype=np.int32), "int")
    emit_const("c_bnd_cyc_nu", np.array(bnd_cyc_nu, dtype=np.float64), "double")
    w("")
    # Lockstep .rodata CSR tables for warp-parallel compiled_eval_cycle_one (0 B __constant__!)
    has_reg = pr.reg_substrate_pool >= 0 and pr.reg_weight != 0.0
    cyc_drive0: list[float] = []
    cyc_field_nu: list[float] = []
    cyc_charge_nu: list[float] = []
    cyc_pref: list[float] = []
    cyc_inv_sh: list[float] = []
    cyc_valve_kind: list[int] = []
    cyc_reg_kind: list[int] = []
    cyc_in_off: list[int] = [0]
    cyc_in_pool: list[int] = []
    cyc_in_nu: list[float] = []
    cyc_sat_off: list[int] = [0]
    cyc_sat_sid: list[int] = []
    cyc_sat_km: list[float] = []
    for k in active_cycs:
        cyc_drive0.append(float(ir.drive0[k]))
        cyc_field_nu.append(float(ir.outside_nu[k, pr.field_pool]))
        cyc_charge_nu.append(float(ir.charge_nu[k]))
        cyc_pref.append(-float(ir.capacity[k]) * float(ir.outside_activity[k]))
        cyc_inv_sh.append(1.0 / float(ir.share[k]))
        if k == pr.valve_low_cycle:
            cyc_valve_kind.append(1)
        elif k == pr.valve_high_cycle:
            cyc_valve_kind.append(2)
        else:
            cyc_valve_kind.append(0)
        if has_reg and k == pr.reg_cycle_ids[0]:
            cyc_reg_kind.append(1)
        elif has_reg and k == pr.reg_cycle_ids[1]:
            cyc_reg_kind.append(2)
        elif has_reg and k == pr.reg_cycle_ids[2]:
            cyc_reg_kind.append(3)
        else:
            cyc_reg_kind.append(0)
        for i in range(ir.n_pools):
            nu = float(ir.inside_nu[k, i])
            if nu != 0.0:
                cyc_in_pool.append(i)
                cyc_in_nu.append(nu)
        cyc_in_off.append(len(cyc_in_pool))
        for sid, km_v in verified_cycle_sat[k]:
            cyc_sat_sid.append(int(sid))
            cyc_sat_km.append(float(km_v))
        cyc_sat_off.append(len(cyc_sat_sid))
    emit_rodata("c_cyc_drive0", np.array(cyc_drive0, dtype=np.float64), "double")
    emit_rodata("c_cyc_field_nu", np.array(cyc_field_nu, dtype=np.float64), "double")
    emit_rodata("c_cyc_charge_nu", np.array(cyc_charge_nu, dtype=np.float64), "double")
    emit_rodata("c_cyc_pref", np.array(cyc_pref, dtype=np.float64), "double")
    emit_rodata("c_cyc_inv_sh", np.array(cyc_inv_sh, dtype=np.float64), "double")
    emit_rodata("c_cyc_valve_kind", np.array(cyc_valve_kind, dtype=np.int8), "int8_t")
    emit_rodata("c_cyc_reg_kind", np.array(cyc_reg_kind, dtype=np.int8), "int8_t")
    emit_rodata("c_cyc_in_off", np.array(cyc_in_off, dtype=np.int32), "int32_t")
    emit_rodata("c_cyc_sat_off", np.array(cyc_sat_off, dtype=np.int32), "int32_t")
    emit_rodata("c_cyc_in_pool", np.array(cyc_in_pool, dtype=np.int32), "int32_t")
    emit_rodata("c_cyc_in_nu", np.array(cyc_in_nu, dtype=np.float64), "double")
    emit_rodata("c_cyc_sat_sid", np.array(cyc_sat_sid, dtype=np.int32), "int32_t")
    emit_rodata("c_cyc_sat_km", np.array(cyc_sat_km, dtype=np.float64), "double")
    w("")
    w("__device__ __noinline__ void compiled_eval_cycle_one(")
    w("    int slot, const double* __restrict__ free_c, const double* __restrict__ logs,")
    w("    double g_mM, double lg, double v_rel, double low_valve,")
    w("    double reg0, double reg1, double reg2, double &rate_out, double &heat_out")
    w(") {")
    w("    (void)slot; (void)free_c; (void)logs; (void)g_mM; (void)lg; (void)v_rel;")
    w("    (void)low_valve; (void)reg0; (void)reg1; (void)reg2;")
    w("    if constexpr (N_ACTIVE_CYCLES == 0) {")
    w("        rate_out = 0.0;")
    w("        heat_out = 0.0;")
    w("        return;")
    w("    } else {")
    w("        if (slot < 0 || slot >= N_ACTIVE_CYCLES) {")
    w("            rate_out = 0.0;")
    w("            heat_out = 0.0;")
    w("            return;")
    w("        }")
    w("        double rel = 0.0;")
    w("        const int in_b = static_cast<int>(ro_ldg(&c_cyc_in_off[slot]));")
    w("        const int in_e = static_cast<int>(ro_ldg(&c_cyc_in_off[slot + 1]));")
    w("        for (int p = in_b; p < in_e; ++p) {")
    w("            const int pool = static_cast<int>(ro_ldg(&c_cyc_in_pool[p]));")
    w("            rel += ro_ldg(&c_cyc_in_nu[p]) * logs[pool];")
    w("        }")
    w("        double aff = ro_ldg(&c_cyc_drive0[slot]) + rel;")
    w("        const double fnu = ro_ldg(&c_cyc_field_nu[slot]);")
    w("        if (fnu != 0.0) aff += fnu * lg;")
    w("        const double cz = ro_ldg(&c_cyc_charge_nu[slot]);")
    w("        if (cz != 0.0) aff += cz * v_rel;")
    w("        double sat = 1.0;")
    w("        const int sat_b = static_cast<int>(ro_ldg(&c_cyc_sat_off[slot]));")
    w("        const int sat_e = static_cast<int>(ro_ldg(&c_cyc_sat_off[slot + 1]));")
    w("        if (sat_b < sat_e) {")
    w("            double num = 1.0;")
    w("            double den = 1.0;")
    w("            for (int p = sat_b; p < sat_e; ++p) {")
    w("                const int sid = static_cast<int>(ro_ldg(&c_cyc_sat_sid[p]));")
    w("                const double km_v = ro_ldg(&c_cyc_sat_km[p]);")
    w("                const double c_val = (sid < NS)")
    w("                    ? free_c[sid]")
    w("                    : ((sid == POOL_FIELD + NS) ? g_mM : c_outside[sid - NS]);")
    w("                num *= c_val;")
    w("                den *= (c_val + km_v);")
    w("            }")
    w("            sat = num / den;")
    w("        }")
    w("        double pref = ro_ldg(&c_cyc_pref[slot]);")
    w("        const int vkind = static_cast<int>(ro_ldg(&c_cyc_valve_kind[slot]));")
    w("        if (vkind == 1) pref *= low_valve;")
    w("        else if (vkind == 2) pref *= (1.0 - low_valve);")
    w("        double r = (pref * sat) * expm1(aff * ro_ldg(&c_cyc_inv_sh[slot]));")
    w("        if constexpr (HAS_REGULATION) {")
    w("            const int rkind = static_cast<int>(ro_ldg(&c_cyc_reg_kind[slot]));")
    w("            if (rkind == 1) r *= reg0;")
    w("            else if (rkind == 2) r *= reg1;")
    w("            else if (rkind == 3) r *= reg2;")
    w("        }")
    w("        rate_out = r;")
    w("        heat_out = -r * aff * gibbs_scale;")
    w("    }")
    w("}")
    w("")

    # 3. Compiled straight-line non-site reactions
    def rxn_rate_expr(k: int) -> str:
        if (
            disable_cont_ring_exch
            and sr.exchange_first >= 0
            and sr.exchange_stride > 0
            and sr.exchange_first <= k < sr.exchange_first + ir.n_shafts * sr.exchange_stride
        ):
            return "0.0"
        r = ir.reactions[k]
        lhs_counts = sorted(Counter(r.reactants).items())
        rhs_counts = sorted(Counter(r.products).items())
        if len(r.reactants) <= 5 and len(r.products) <= 5:
            f_terms = "".join(f" * {_species_expr(idx, ir.n_internal)}" for idx in r.reactants)
            r_terms = "".join(f" * {_species_expr(idx, ir.n_internal)}" for idx in r.products)
            f_expr = f"({_hex(r.k_fwd)}){f_terms}"
            r_expr = f"({_hex(r.k_rev)}){r_terms}"
        else:
            f_expr = f"({_hex(r.k_fwd)}) * " + _power_expr(lhs_counts, ir.n_internal)
            r_expr = f"({_hex(r.k_rev)}) * " + _power_expr(rhs_counts, ir.n_internal)

        mod = r.modifier
        cat_expr: str | None = None
        if mod.kind == "rotor_direction_gate" and mot.cw_exchange_gate_enabled:
            cat_expr = f"(cw[{mod.shaft}] != 0.0 ? cw_access : 1.0)"
        elif mod.gate_id != 0:
            cat_expr = f"gate[{mod.gate_id}]"

        scale_expr: str | None = None
        if mod.kind == "power_binding" and sig.power_binding_enabled:
            scale_expr = "bind_scale"
        elif mod.kind == "precursor_renewal":
            scale_expr = "renew_scale"
        elif sr.renewal_rxn_id >= 0 and k > sr.renewal_rxn_id and not sig.renewal_enabled:
            scale_expr = "0.0"

        diff_expr = f"({f_expr} - {r_expr})"
        if cat_expr and scale_expr:
            return f"({cat_expr}) * ({scale_expr}) * {diff_expr}"
        if cat_expr:
            return f"({cat_expr}) * {diff_expr}"
        if scale_expr:
            return f"({scale_expr}) * {diff_expr}"
        return diff_expr

    def emit_rxn_block(fn_name: str, rxn_indices: range) -> None:
        w("template <int NET_MODE, typename XArr, typename DArr>")
        w(f"__device__ __noinline__ void {fn_name}(")
        w("    XArr x,")
        w("    const double* __restrict__ p,")
        w("    const double* __restrict__ gate,")
        w("    const double* __restrict__ cw,")
        w("    double bind_scale,")
        w("    double renew_scale,")
        w("    DArr d,")
        w("    double* __restrict__ net,")
        w("    double* __restrict__ rc_soa,")
        w("    int stride,")
        w("    int b,")
        w("    double h_scale")
        w(") {")
        w("    (void)x; (void)p; (void)gate; (void)cw; (void)bind_scale; (void)renew_scale;")
        w("    (void)d; (void)net; (void)rc_soa; (void)stride; (void)b; (void)h_scale;")
        for k in rxn_indices:
            r = ir.reactions[k]
            w(f"    {{ // rxn {k}")
            w(f"        const double v = {rxn_rate_expr(k)};")
            w(f"        if constexpr (NET_MODE == 1) net[{k}] = v;")
            w(
                f"        else if constexpr (NET_MODE == 2) "
                f"acc_extent_soa(net, rc_soa, stride, b, {k}, h_scale * v);"
            )
            net_stoich: Counter[int] = Counter()
            for idx in r.reactants:
                net_stoich[idx] -= 1
            for idx in r.products:
                net_stoich[idx] += 1
            for idx, coeff in sorted(net_stoich.items()):
                if coeff == 1:
                    w(f"        d[{idx}] = __dadd_rn(d[{idx}], v);")
                elif coeff == -1:
                    w(f"        d[{idx}] = __dsub_rn(d[{idx}], v);")
                elif coeff != 0:
                    hc = _hex(float(coeff))
                    w(f"        d[{idx}] = __dadd_rn(d[{idx}], __dmul_rn({hc}, v));")
            w("    }")
        w("}")
        w("")

    pre_range = range(0, sr.write_first) if n_pairs > 0 else range(0, ir.n_reactions)
    post_range = range(sr.write_end, ir.n_reactions) if n_pairs > 0 else range(0, 0)
    emit_rxn_block("compiled_eval_rxns_pre", pre_range)
    emit_rxn_block("compiled_eval_rxns_post", post_range)

    # Warp-parallel non-site reaction evaluator + zero-atomic CSR gather
    ns_rxns = list(pre_range) + list(post_range)
    sp_to_entries: dict[int, list[tuple[int, float]]] = {}
    for slot, k in enumerate(ns_rxns):
        r = ir.reactions[k]
        net_stoich = Counter()
        for idx in r.reactants:
            net_stoich[idx] -= 1
        for idx in r.products:
            net_stoich[idx] += 1
        for idx, coeff in net_stoich.items():
            if coeff != 0:
                sp_to_entries.setdefault(idx, []).append((slot, float(coeff)))
    ns_sp_ids = sorted(sp_to_entries.keys())
    ns_sp_off = [0]
    ns_sp_slot: list[int] = []
    ns_sp_stoich: list[float] = []
    for sp in ns_sp_ids:
        for slot, coeff in sp_to_entries[sp]:
            ns_sp_slot.append(slot)
            ns_sp_stoich.append(coeff)
        ns_sp_off.append(len(ns_sp_slot))

    w(f"constexpr int N_NONSITE_RXNS = {len(ns_rxns)};")
    w(f"constexpr int N_NONSITE_SP = {len(ns_sp_ids)};")
    emit_const("c_ns_sp_id", np.array(ns_sp_ids, dtype=np.int32), "int")
    emit_const("c_ns_sp_off", np.array(ns_sp_off, dtype=np.int32), "int")
    emit_const("c_ns_sp_slot", np.array(ns_sp_slot, dtype=np.int32), "int")
    emit_const("c_ns_sp_stoich", np.array(ns_sp_stoich, dtype=np.float64), "double")
    w("")
    # Lockstep .rodata CSR tables for warp-parallel compiled_eval_nonsite_one (0 B __constant__!)
    ns_rxn_id: list[int] = []
    ns_kfwd: list[float] = []
    ns_krev: list[float] = []
    ns_lhs_off: list[int] = [0]
    ns_rhs_off: list[int] = [0]
    ns_cat_kind: list[int] = []
    ns_cat_arg: list[int] = []
    ns_scale_kind: list[int] = []
    ns_lhs_sp: list[int] = []
    ns_rhs_sp: list[int] = []
    ns_lhs_exp: list[int] = []
    ns_rhs_exp: list[int] = []
    ns_has_high_mol = False
    for k in ns_rxns:
        r = ir.reactions[k]
        ns_rxn_id.append(int(k))
        is_disabled_exch = bool(
            disable_cont_ring_exch
            and sr.exchange_first >= 0
            and sr.exchange_stride > 0
            and sr.exchange_first <= k < sr.exchange_first + ir.n_shafts * sr.exchange_stride
        )
        mod = r.modifier
        if is_disabled_exch:
            ck, ca, sk = 0, 0, 3
        else:
            if mod.kind == "rotor_direction_gate" and mot.cw_exchange_gate_enabled:
                ck, ca = 1, int(mod.shaft)
            elif mod.gate_id != 0:
                ck, ca = 2, int(mod.gate_id)
            else:
                ck, ca = 0, 0

            if mod.kind == "power_binding" and sig.power_binding_enabled:
                sk = 1
            elif mod.kind == "precursor_renewal":
                sk = 2
            elif sr.renewal_rxn_id >= 0 and k > sr.renewal_rxn_id and not sig.renewal_enabled:
                sk = 3
            else:
                sk = 0
        ns_cat_kind.append(ck)
        ns_cat_arg.append(ca)
        ns_scale_kind.append(sk)
        if sk == 3:
            ns_kfwd.append(0.0)
            ns_krev.append(0.0)
            ns_lhs_off.append(len(ns_lhs_sp))
            ns_rhs_off.append(len(ns_rhs_sp))
        else:
            ns_kfwd.append(float(r.k_fwd))
            ns_krev.append(float(r.k_rev))
            if len(r.reactants) <= 5 and len(r.products) <= 5:
                for sp in r.reactants:
                    ns_lhs_sp.append(int(sp))
                    ns_lhs_exp.append(1)
                for sp in r.products:
                    ns_rhs_sp.append(int(sp))
                    ns_rhs_exp.append(1)
            else:
                ns_has_high_mol = True
                for sp, cnt in sorted(Counter(r.reactants).items()):
                    ns_lhs_sp.append(int(sp))
                    ns_lhs_exp.append(int(cnt))
                for sp, cnt in sorted(Counter(r.products).items()):
                    ns_rhs_sp.append(int(sp))
                    ns_rhs_exp.append(int(cnt))
            ns_lhs_off.append(len(ns_lhs_sp))
            ns_rhs_off.append(len(ns_rhs_sp))

    w(f"constexpr bool NS_HAS_HIGH_MOL = {'true' if ns_has_high_mol else 'false'};")
    emit_rodata("c_ns_rxn_id", np.array(ns_rxn_id, dtype=np.int32), "int32_t")
    emit_rodata("c_ns_kfwd", np.array(ns_kfwd, dtype=np.float64), "double")
    emit_rodata("c_ns_krev", np.array(ns_krev, dtype=np.float64), "double")
    emit_rodata("c_ns_lhs_off", np.array(ns_lhs_off, dtype=np.int32), "int32_t")
    emit_rodata("c_ns_rhs_off", np.array(ns_rhs_off, dtype=np.int32), "int32_t")
    emit_rodata("c_ns_cat_kind", np.array(ns_cat_kind, dtype=np.int8), "int8_t")
    emit_rodata("c_ns_cat_arg", np.array(ns_cat_arg, dtype=np.int32), "int32_t")
    emit_rodata("c_ns_scale_kind", np.array(ns_scale_kind, dtype=np.int8), "int8_t")
    emit_rodata("c_ns_lhs_sp", np.array(ns_lhs_sp, dtype=np.int32), "int32_t")
    emit_rodata("c_ns_rhs_sp", np.array(ns_rhs_sp, dtype=np.int32), "int32_t")
    emit_rodata(
        "c_ns_lhs_exp",
        np.array(ns_lhs_exp if ns_has_high_mol else [], dtype=np.int32),
        "int32_t",
    )
    emit_rodata(
        "c_ns_rhs_exp",
        np.array(ns_rhs_exp if ns_has_high_mol else [], dtype=np.int32),
        "int32_t",
    )
    w("")
    w("template <int NET_MODE>")
    w("__device__ __noinline__ double compiled_eval_nonsite_one(")
    w("    int slot, const double* __restrict__ x, const double* __restrict__ p,")
    w("    const double* __restrict__ gate, const double* __restrict__ cw,")
    w("    double bind_scale, double renew_scale,")
    w(
        "    double* __restrict__ net, double* __restrict__ rc_soa, "
        "int stride, int b, double h_scale"
    )
    w(") {")
    w("    (void)slot; (void)x; (void)p; (void)gate; (void)cw; (void)bind_scale;")
    w("    (void)renew_scale; (void)net; (void)rc_soa; (void)stride; (void)b; (void)h_scale;")
    w("    if constexpr (N_NONSITE_RXNS == 0) {")
    w("        return 0.0;")
    w("    } else {")
    w("        if (slot < 0 || slot >= N_NONSITE_RXNS) return 0.0;")
    w("        const int rxn_id = static_cast<int>(ro_ldg(&c_ns_rxn_id[slot]));")
    w("        const int scale_kind = static_cast<int>(ro_ldg(&c_ns_scale_kind[slot]));")
    w("        if (scale_kind == 3) {")
    w("            if constexpr (NET_MODE == 1) net[rxn_id] = 0.0;")
    w("            return 0.0;")
    w("        }")
    w("        double f = ro_ldg(&c_ns_kfwd[slot]);")
    w("        const int lhs_b = static_cast<int>(ro_ldg(&c_ns_lhs_off[slot]));")
    w("        const int lhs_e = static_cast<int>(ro_ldg(&c_ns_lhs_off[slot + 1]));")
    w("        for (int i = lhs_b; i < lhs_e; ++i) {")
    w("            const int sp = static_cast<int>(ro_ldg(&c_ns_lhs_sp[i]));")
    w("            const double sv = (sp < MOL) ? x[sp] : p[sp - MOL];")
    w("            if constexpr (NS_HAS_HIGH_MOL) {")
    w("                f *= pow_int_exact(sv, static_cast<int>(ro_ldg(&c_ns_lhs_exp[i])));")
    w("            } else {")
    w("                f *= sv;")
    w("            }")
    w("        }")
    w("        double r = ro_ldg(&c_ns_krev[slot]);")
    w("        const int rhs_b = static_cast<int>(ro_ldg(&c_ns_rhs_off[slot]));")
    w("        const int rhs_e = static_cast<int>(ro_ldg(&c_ns_rhs_off[slot + 1]));")
    w("        for (int i = rhs_b; i < rhs_e; ++i) {")
    w("            const int sp = static_cast<int>(ro_ldg(&c_ns_rhs_sp[i]));")
    w("            const double sv = (sp < MOL) ? x[sp] : p[sp - MOL];")
    w("            if constexpr (NS_HAS_HIGH_MOL) {")
    w("                r *= pow_int_exact(sv, static_cast<int>(ro_ldg(&c_ns_rhs_exp[i])));")
    w("            } else {")
    w("                r *= sv;")
    w("            }")
    w("        }")
    w("        double cat = 1.0;")
    w("        const int cat_kind = static_cast<int>(ro_ldg(&c_ns_cat_kind[slot]));")
    w("        if (cat_kind == 1) {")
    w("            const int arg = static_cast<int>(ro_ldg(&c_ns_cat_arg[slot]));")
    w("            cat = (cw[arg] != 0.0) ? cw_access : 1.0;")
    w("        } else if (cat_kind == 2) {")
    w("            const int arg = static_cast<int>(ro_ldg(&c_ns_cat_arg[slot]));")
    w("            cat = gate[arg];")
    w("        }")
    w("        double scale = 1.0;")
    w("        if (scale_kind == 1) scale = bind_scale;")
    w("        else if (scale_kind == 2) scale = renew_scale;")
    w("        const double v = (cat * scale) * (f - r);")
    w("        if constexpr (NET_MODE == 1) net[rxn_id] = v;")
    w(
        "        else if constexpr (NET_MODE == 2) "
        "acc_extent_soa(net, rc_soa, stride, b, rxn_id, h_scale * v);"
    )
    w("        return v;")
    w("    }")
    w("}")
    w("")

    # Physical pools that participate in active-cycle flux logs
    used_log_pools = sorted(
        {
            i
            for k in range(ir.n_cycles)
            if float(ir.capacity[k]) != 0.0
            for i in range(ir.n_pools)
            if float(ir.inside_nu[k, i]) != 0.0
        }
    )
    is_log_pool = np.array(
        [1 if i in used_log_pools else 0 for i in range(ir.n_pools)], dtype=np.int32
    )
    w(f"constexpr int N_LOG_POOLS = {len(used_log_pools)};")
    emit_const("c_log_pools", np.array(used_log_pools, dtype=np.int32), "int")
    emit_const("c_is_log_pool", is_log_pool, "int")
    w("")

    port_rxn_ids = ir.port_rxn_ids
    w(f"constexpr int N_PORT_RXNS = {len(port_rxn_ids)};")
    emit_const("c_port_rxn_ids", port_rxn_ids, "int")
    w("")
    if total_const_bytes > MAX_CONSTANT_BYTES:
        raise ValueError(
            f"Codegen refused: total __constant__ memory footprint {total_const_bytes} B "
            f"exceeds 52 KiB budget ({MAX_CONSTANT_BYTES} B)"
        )
    w(f"// total_constant_bytes={total_const_bytes} total_rodata_bytes={total_rodata_bytes}")
    w("} // namespace cells_cuda_fused")
    return "\n".join(lines) + "\n"


def emit_graph_header(ir: FusedGraphIR, out_path: Path) -> Path:
    """Atomically emit a self-contained CUDA C++17 graph header for ``ir`` at ``out_path``."""
    src = render_graph_header(ir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        tmp_path.write_text(src, encoding="utf-8")
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return out_path
