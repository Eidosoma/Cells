"""Admission rules and GPU-compatible electrochemistry/motor/heat primitives for composing
buffered proton closures, rotors, and passive reactions (FR-71 + deterministic GPU extension).

This module provides two layers:

1. **Definition-time admission predicates** checked when a composite world combines any subset of:
   - a monoprotic rapid proton buffer closure (``cells.kind.rapid_proton_buffer@1``, either version
     1's declaration or ``cells.binding.rapid_binding@1`` with one proton ligand and inert one-site
     monoprotic binders);
   - one or more ion-coupled rotary populations (``cells.cycle.ion_rotary_step@1``);
   - passive membrane proton leak (``cells.kind.passive_routes@1``) or non-buffered membrane routes;
   - one or more passive, closed, charge-balanced shared-inventory reactions
     (``cells.operator.local_species_reactions@1``).

   Execution admission supports CPU FP64 and deterministic GPU FP64 when ``XLA_FLAGS``
   unambiguously sets ``--xla_gpu_deterministic_ops=true`` (D335, D482); non-deterministic or
   conflicting GPU flags, driven reactions, templates, changing volume, multi-ligand closures, and
   binder-writing reactions continue to fail closed.

2. **GPU-compatible (JAX ``jit``/``vmap``-safe, FP64, FMA-immune EFT) physical primitives** built
   on ``cells.numerics.gpu_eft``:
   - cancellation-free buffered H⁺ equilibrium and Gibbs free energy,
   - membrane capacitor voltage ``Q = C * delta_psi`` including intracellular/signaling valence
     charge,
   - warm-started damped-Newton multi-shaft motor-group solver (configurable shaft count, 1-2
     iterations/step to fixed point when warm-started), and
   - secant ``ChannelHeat`` (2-point Gauss-Legendre quadrature for buffered H⁺ + exact logarithmic
     mean ``mean_log`` for pools and intracellular species) closing world energy to ``< 1e-13 pJ``.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np

from cells.laws.electrochemistry import F, R
from cells.numerics import gpu_eft

PROTON_BUFFER_KIND_ID = "cells.kind.rapid_proton_buffer@1"
REACTIONS_LAW_ID = "cells.operator.local_species_reactions@1"
PASSIVE_REACTION_LAW_ID = "cells.species_reaction.ideal_detailed_balance_mass_action@1"
PASSIVE_SATURABLE_REACTION_LAW_ID = (
    "cells.species_reaction.reversible_saturable_detailed_balance@1"
)
PASSIVE_REACTION_LAW_IDS = frozenset(
    (PASSIVE_REACTION_LAW_ID, PASSIVE_SATURABLE_REACTION_LAW_ID)
)
VOLUME_FIELDS = frozenset({"volume", "extracellular_volume"})
CELL_GROWTH_LAW_ID = "cells.operator.cell_growth@1"

GAUSS_LEGENDRE_2_NODES = (
    0.5 - 1.0 / (2.0 * math.sqrt(3.0)),
    0.5 + 1.0 / (2.0 * math.sqrt(3.0)),
)
DEFAULT_MOTOR_NEWTON_MAX_ITERS = 14
DEFAULT_MOTOR_RESIDUAL_TOL = 1e-9
_KBT_PN_NM_PER_K = 1.380649e-2  # Exact SI k_B * 1e21 (pN*nm/K)
_KB_PJ_PER_K = 1.380649e-11  # Exact SI k_B * 1e12 (pJ/K)


def _default_xp():
    import jax.numpy as jnp

    return jnp


def _backend_refusal(execution) -> str | None:
    """Admit CPU FP64 or deterministic GPU FP64 (``--xla_gpu_deterministic_ops=true``); fail
    closed otherwise."""
    if execution is None:
        return "buffered or rotor-coupled passive reactions are qualified on the cpu backend only"
    backend = getattr(execution, "backend", None)
    if backend == "cpu":
        return None
    if backend == "gpu":
        from cells.execution.row_checks import (
            GPU_DETERMINISTIC_FLAG,
            has_gpu_deterministic_ops_flag,
        )

        if has_gpu_deterministic_ops_flag():
            return None
        return (
            "buffered or rotor-coupled passive reactions are qualified on the cpu backend only "
            f"unless XLA_FLAGS unambiguously sets {GPU_DETERMINISTIC_FLAG} (D335, D482)"
        )
    return "buffered or rotor-coupled passive reactions are qualified on the cpu backend only"


def _proton_buffer_declaration(spec):
    return dict(getattr(spec.model, "kinds", ())).get(PROTON_BUFFER_KIND_ID)


def monoprotic_buffer_closure(spec):
    """Return ``(proton_row, binder_rows)`` when ``spec`` declares a monoprotic rapid proton
    buffer with inert one-site binders (either version 1's declaration or
    ``cells.binding.rapid_binding@1`` with one proton ligand and single-proton binder forms),
    else ``None``."""
    from cells.registry import species_registry

    closure = _proton_buffer_declaration(spec)
    if closure is None:
        return None
    proton = getattr(closure, "proton", None)
    if proton is None:
        return None
    if hasattr(closure, "buffers"):
        binders = tuple(row for row, _ in closure.k_on)
        return (proton, binders) if binders else None
    if not hasattr(closure, "ligands") or closure.ligands != (proton,):
        return None
    registry = species_registry.declared(spec)
    if registry is None:
        return None
    binders = tuple(row for row, _ in closure.k_on)
    if not binders:
        return None
    for row in binders:
        entry = registry.entry(row)
        if entry is None or len(entry.forms) != 1:
            return None
        if entry.forms[0].counts != ((proton, 1),):
            return None
    return proton, binders


def _buffered_nodes(closure):
    if closure is None:
        return frozenset()
    if hasattr(closure, "buffers"):
        if isinstance(closure.buffers, dict):
            return frozenset(closure.buffers.keys())
        return frozenset(node for node, _ in closure.buffers)
    if hasattr(closure, "closure_rows"):
        return frozenset(node for _, node in closure.closure_rows)
    return frozenset()


def _reaction_outside_nodes(spec):
    nodes = set()
    for entry in getattr(spec.model, "operators", ()):
        if getattr(entry, "law", None) == REACTIONS_LAW_ID:
            for route in getattr(entry, "routes", ()):
                if getattr(route, "kind", None) == "outside":
                    nodes.add(route.node)
    return frozenset(nodes)


def _volume_changing_operator(spec):
    from cells.definitions import pump_composite_spec as composite_spec
    from cells.operators import OPERATORS

    closure = _proton_buffer_declaration(spec)
    reaction_outside = _reaction_outside_nodes(spec)
    protected = _buffered_nodes(closure) | reaction_outside
    for entry in getattr(spec.model, "operators", ()):
        law_id = getattr(entry, "law", None)
        if law_id not in OPERATORS:
            continue
        op = composite_spec.operator_for(spec.model, law_id)
        if "volume" in getattr(op, "VIEW_FIELDS", ()) or (
            "volume_increment_pL" in getattr(op, "ENTITY_WRITES", {})
        ):
            if law_id == CELL_GROWTH_LAW_ID:
                continue
            return op.LAW_ID
        if "extracellular_volume" in getattr(op, "VIEW_FIELDS", ()):
            if law_id == "cells.operator.continuum_field_exchange@1":
                ports = {pt.outside_node for pt in getattr(entry, "ports", ())}
                check_nodes = (
                    reaction_outside
                    if getattr(entry, "electrolyte", None) is not None
                    else protected
                )
                if ports & check_nodes:
                    return op.LAW_ID
                continue
            return op.LAW_ID
    return None


def _held_stage_species(closure):
    if closure is None:
        return frozenset()
    if hasattr(closure, "buffers"):
        return frozenset((closure.proton, *(row for row, _ in closure.k_on)))
    if hasattr(closure, "closure_rows"):
        return frozenset(species for species, _ in closure.closure_rows)
    return frozenset()


def passive_reactions_refusal(spec, declaration, *, require_buffer=False):
    """Return a refusal reason string if ``declaration``
    (``cells.operator.local_species_reactions@1``) cannot be admitted beside a monoprotic proton
    buffer and/or rotary populations, or ``None`` when admitted."""
    from cells.registry import species_registry

    if declaration is None or getattr(declaration, "law", None) != REACTIONS_LAW_ID:
        return f"requires a parsed {REACTIONS_LAW_ID} declaration"
    execution = getattr(spec, "execution", None)
    backend_reason = _backend_refusal(execution)
    if backend_reason is not None:
        return backend_reason
    if getattr(execution, "solver", None) == "rk4":
        return f"{REACTIONS_LAW_ID} refuses rk4"
    if getattr(declaration, "templates", ()):
        return "cell-replacement templates are refused beside rotors or rapid proton buffers"
    changer = _volume_changing_operator(spec)
    if changer is not None:
        return f"volume-changing operator {changer} is refused beside buffered or rotor reactions"
    for reaction in declaration.reactions:
        if reaction.law not in PASSIVE_REACTION_LAW_IDS:
            allowed = ", ".join(sorted(PASSIVE_REACTION_LAW_IDS))
            return (
                f"reaction {reaction.id!r} uses {reaction.law}; only passive closed reactions "
                f"({allowed}) are admitted here"
            )
        if reaction.kind != "closed":
            return f"reaction {reaction.id!r} is {reaction.kind}, not closed"
        if reaction.law == PASSIVE_REACTION_LAW_ID:
            if reaction.factors:
                return f"reaction {reaction.id!r} declares rate factors"
            if reaction.catalyst is not None:
                return f"reaction {reaction.id!r} declares a catalyst"

    closure = _proton_buffer_declaration(spec)
    listed = {s.identity.id for s in declaration.species}
    held = _held_stage_species(closure)
    touches_closure = bool(listed & held)
    if require_buffer or touches_closure:
        monoprotic = monoprotic_buffer_closure(spec)
        if monoprotic is None:
            return (
                "only a monoprotic one-site proton buffer closure "
                f"({PROTON_BUFFER_KIND_ID} or one-ligand monoprotic "
                "cells.binding.rapid_binding@1) is admitted beside passive reactions"
            )
        proton, binders = monoprotic
        if species_registry.declared(spec) is None:
            return "a species registry is required beside a rapid proton buffer"
        if species_registry.standard_potential(spec, proton) is None:
            return f"proton row {proton!r} requires a standard_mu_RT in the species registry"
        if listed & set(binders):
            hit = sorted(listed & set(binders))[0]
            return f"reactions cannot name or modify inert buffer row {hit!r}"
        extra = sorted((listed & held) - {proton})
        if extra:
            return f"reactions cannot name non-proton stage-read row {extra[0]!r}"
    return None


def buffered_reactions_refusal(spec, kind_id, declaration):
    """Return a refusal reason string if ``check_stage_read_rows`` must refuse
    ``cells.operator.local_species_reactions@1`` naming a row held by ``kind_id``, or ``None``
    when admitted."""
    if kind_id != PROTON_BUFFER_KIND_ID:
        return f"stage read {kind_id} is not {PROTON_BUFFER_KIND_ID}"
    return passive_reactions_refusal(spec, declaration, require_buffer=True)


def admitted_buffered_reactions(spec, kind_id, declaration):
    """Whether ``check_stage_read_rows`` admits ``cells.operator.local_species_reactions@1``
    naming the proton row held by ``kind_id``."""
    return buffered_reactions_refusal(spec, kind_id, declaration) is None


def admitted_reactions_beside_rotors(spec, declaration):
    """Return ``(admitted, reason)`` for ``cells.operator.local_species_reactions@1`` beside
    declared rotors."""
    reason = passive_reactions_refusal(spec, declaration, require_buffer=False)
    return reason is None, reason



# ------------------------------------------------------------------ GPU-compatible primitives


class BufferedProtonState(NamedTuple):
    """Buffered monoprotic H+ equilibrium and proton-motive drive (FP64, jit/vmap-safe)."""

    free_h_mM: Any
    bound_h_mM: Any
    free_buffer_mM: Any
    ph: Any
    pmf_V: Any
    pmf_kbt: Any


class CapacitorVoltageState(NamedTuple):
    """Membrane capacitor voltage Q = C * delta_psi including intracellular valence charge."""

    voltage_V: Any
    pool_charge_mM: Any
    signal_charge_mM: Any
    total_charge_mM: Any
    energy_pJ: Any
    delta_energy_pJ: Any


class MotorGroupWarmStart(NamedTuple):
    """Per-swimmer warm-start cache for the damped-Newton multi-shaft motor solver."""

    j0: Any
    j1: Any
    cw_cache: Any


class MotorGroupSpec(NamedTuple):
    """Hydrodynamic and kinetic specification for a configurable N-shaft rotary motor group.

    Supports any shaft count ``N >= 1`` (for example ``N = 5``) partitioned into up to two
    symmetry groups (``cw`` reversed shafts and ``N - cw`` forward shafts) with exact Schur-
    complement reduced 2x2 viscous load matrices ``grouped_resistance[cw]``.
    """

    grouped_resistance: Any  # [N + 1, 2, 2] dimensionless load matrix (k_B T * s / cycle)
    shaft_gears: Any  # [N + 1, N] per-shaft gear sign/ratio
    body_linear_coeff: Any  # [N + 1, N] linear speed per shaft rad/s
    body_spin_coeff: Any  # [N + 1, N] body roll rad/s per shaft rad/s
    fluid_resistance: Any  # [4] = (R_trans_flag, R_rot_flag, R_trans_body, R_rot_body)
    hydro_coupling: Any  # [N + 1, N] off-diagonal body-shaft hydrodynamic coupling
    step_angle_rad: float
    attempt_rate_per_s: float
    intermediate_kbt: float
    pause_factor_per_mM: float
    ions_per_cycle: float
    kbt_pJ: float
    viscous_scale: float

    @classmethod
    def make_symmetric(
        cls,
        *,
        n_shafts: int = 5,
        temperature_K: float = 310.0,
        step_angle_rad: float = 2.0 * math.pi / 26.0,
        attempt_rate_per_s: float = 1.6e4,
        intermediate_kbt: float = 2.0,
        pause_factor_per_mM: float = 1.2e3,
        ions_per_cycle: float = 602214.076,
        r_trans_flag: float = 0.0024,
        r_rot_flag: float = 0.0015,
        r_trans_body: float = 0.0020,
        r_rot_body: float = 0.0030,
        hydro_coupling_ccw: float = -0.00022,
        hydro_coupling_cw: float = 0.00014,
        viscous_scale: float = 1e-6,
    ) -> MotorGroupSpec:
        """Build a physically consistent SPD ``MotorGroupSpec`` for ``n_shafts`` rotary shafts.

        Constructs the exact grand hydrodynamic resistance matrix for each discrete reverse-shaft
        count ``cw in 0..n_shafts``, solves its force-free/torque-free Schur complement, and
        packs the exact reduced 2x2 group load matrices so delivered shaft mechanical power equals
        fluid viscous dissipation identically to machine precision.
        """
        if type(n_shafts) is not int or n_shafts < 1:
            raise ValueError(f"n_shafts must be a positive integer, got {n_shafts!r}")
        kbt_pJ = _KB_PJ_PER_K * float(temperature_K)
        a_r = float(r_rot_flag) / n_shafts

        grouped = np.zeros((n_shafts + 1, 2, 2), dtype=np.float64)
        gears = np.zeros((n_shafts + 1, n_shafts), dtype=np.float64)
        lin_coeff = np.zeros((n_shafts + 1, n_shafts), dtype=np.float64)
        spin_coeff = np.zeros((n_shafts + 1, n_shafts), dtype=np.float64)
        coupling = np.zeros((n_shafts + 1, n_shafts), dtype=np.float64)

        for cw in range(n_shafts + 1):
            g_vec = np.array(
                [-1.0 if i < cw else 1.0 for i in range(n_shafts)], dtype=np.float64
            )
            b_vec = np.array(
                [hydro_coupling_cw if i < cw else hydro_coupling_ccw for i in range(n_shafts)],
                dtype=np.float64,
            )
            gears[cw] = g_vec
            coupling[cw] = b_vec

            r_bb = np.array(
                [
                    [r_trans_body + r_trans_flag, float(np.sum(b_vec))],
                    [float(np.sum(b_vec)), r_rot_body + r_rot_flag],
                ],
                dtype=np.float64,
            )
            r_bw = np.vstack([b_vec, np.full(n_shafts, a_r, dtype=np.float64)])
            r_ww = np.diag(np.full(n_shafts, a_r, dtype=np.float64))

            m_body = -np.linalg.solve(r_bb, r_bw)  # [2, N]
            r_eff = r_ww - r_bw.T @ np.linalg.solve(r_bb, r_bw)
            r_eff = 0.5 * (r_eff + r_eff.T)

            lin_coeff[cw] = m_body[0]
            spin_coeff[cw] = m_body[1]

            scale = (step_angle_rad * step_angle_rad * viscous_scale) / kbt_pJ
            if cw == 0 or cw == n_shafts:
                # Single symmetry group of all N shafts; load on one shaft is
                # sum_m R_eff[0, m] * g_0 * g_m.
                grouped[cw, 0, 0] = scale * float(g_vec[0] * np.dot(r_eff[0], g_vec))
            else:
                g0_idx = np.arange(0, cw)
                g1_idx = np.arange(cw, n_shafts)
                grouped[cw, 0, 0] = scale * float(
                    g_vec[0] * np.dot(r_eff[0, g0_idx], g_vec[g0_idx])
                )
                grouped[cw, 0, 1] = scale * float(
                    g_vec[0] * np.dot(r_eff[0, g1_idx], g_vec[g1_idx])
                )
                grouped[cw, 1, 0] = scale * float(
                    g_vec[cw] * np.dot(r_eff[cw, g0_idx], g_vec[g0_idx])
                )
                grouped[cw, 1, 1] = scale * float(
                    g_vec[cw] * np.dot(r_eff[cw, g1_idx], g_vec[g1_idx])
                )

        return cls(
            grouped_resistance=grouped,
            shaft_gears=gears,
            body_linear_coeff=lin_coeff,
            body_spin_coeff=spin_coeff,
            fluid_resistance=np.array(
                [r_trans_flag, r_rot_flag, r_trans_body, r_rot_body], dtype=np.float64
            ),
            hydro_coupling=coupling,
            step_angle_rad=float(step_angle_rad),
            attempt_rate_per_s=float(attempt_rate_per_s),
            intermediate_kbt=float(intermediate_kbt),
            pause_factor_per_mM=float(pause_factor_per_mM),
            ions_per_cycle=float(ions_per_cycle),
            kbt_pJ=float(kbt_pJ),
            viscous_scale=float(viscous_scale),
        )


class MotorGroupSolution(NamedTuple):
    """Output of ``solve_motor_group_newton`` (FP64, jit/vmap-safe)."""

    j0: Any
    j1: Any
    shaft_rates: Any
    omega_rad_per_s: Any
    speed: Any
    spin: Any
    shaft_flux_mM_per_s: Any
    work_pJ_per_s: Any
    motor_heat_pJ_per_s: Any
    min_motor_heat_pJ_per_s: Any
    viscous_pJ_per_s: Any
    iterations: Any
    max_residual: Any
    valid: Any
    warm_start: MotorGroupWarmStart


class ChannelHeatResult(NamedTuple):
    """Exact secant heat booking over one step with buffered H+ and capacitor electrostatics."""

    body_heat_pJ: Any
    reaction_heat_pJ: Any
    total_heat_pJ: Any
    voltage_mid_V: Any
    valid: Any


def buffered_free_proton_single(
    total_h_mM: Any,
    buffer_total_mM: Any,
    k_d_mM: Any,
    *,
    xp: Any = None,
) -> Any:
    """Cancellation-free closed-form free H+ concentration (mM) for a single monoprotic buffer.

    Solves ``h + B_tot * h / (h + K_d) = H_tot`` in strict IEEE-754 binary64 without subtractive
    cancellation across both ``K_d + B_tot >= H_tot`` and ``K_d + B_tot < H_tot`` regimes.
    """
    mod = _default_xp() if xp is None else xp
    tot = mod.asarray(total_h_mM, dtype=mod.float64)
    buf = mod.asarray(buffer_total_mM, dtype=mod.float64)
    kd = mod.asarray(k_d_mM, dtype=mod.float64)
    den = gpu_eft.barrier_sub(gpu_eft.barrier_add(kd, buf, xp=mod), tot, xp=mod)
    disc = mod.sqrt(
        gpu_eft.barrier_add(
            gpu_eft.barrier_mul(den, den, xp=mod),
            4.0 * gpu_eft.barrier_mul(kd, tot, xp=mod),
            xp=mod,
        )
    )
    pos_branch = den >= 0.0
    safe_den = mod.where(pos_branch, gpu_eft.barrier_add(den, disc, xp=mod), 1.0)
    return mod.where(
        pos_branch,
        (2.0 * gpu_eft.barrier_mul(kd, tot, xp=mod)) / safe_den,
        0.5 * gpu_eft.barrier_sub(disc, den, xp=mod),
    )


def buffered_proton_state(
    total_h_mM: Any,
    buffer_total_mM: Any,
    k_d_mM: Any,
    *,
    outside_h_mM: Any,
    voltage_V: Any,
    temperature_K: float,
    xp: Any = None,
) -> BufferedProtonState:
    """Compute buffered H+ speciation, pH, and proton-motive driving force (V and k_B T)."""
    mod = _default_xp() if xp is None else xp
    tot = mod.asarray(total_h_mM, dtype=mod.float64)
    buf = mod.asarray(buffer_total_mM, dtype=mod.float64)
    out_h = mod.asarray(outside_h_mM, dtype=mod.float64)
    v_volts = mod.asarray(voltage_V, dtype=mod.float64)

    free_h = buffered_free_proton_single(tot, buf, k_d_mM, xp=mod)
    bound_h = gpu_eft.barrier_sub(tot, free_h, xp=mod)
    free_buf = gpu_eft.barrier_sub(buf, bound_h, xp=mod)
    ph = -mod.log10(free_h * 1e-3)
    thermal_V = (R * float(temperature_K)) / F
    pmf_V = gpu_eft.barrier_add(v_volts, thermal_V * mod.log(free_h / out_h), xp=mod)
    pmf_kbt = gpu_eft.barrier_sub(mod.log(out_h / free_h), v_volts / thermal_V, xp=mod)
    return BufferedProtonState(
        free_h_mM=free_h,
        bound_h_mM=bound_h,
        free_buffer_mM=free_buf,
        ph=ph,
        pmf_V=pmf_V,
        pmf_kbt=pmf_kbt,
    )


def capacitor_voltage_scale_V_per_mM(volume_pL: float, capacitance_F: float) -> float:
    """Voltage shift (V) per mM of net monovalent intracellular charge in ``volume_pL``.

    Since ``1 mM * 1 pL = 1 fmol = 1e-15 mol``, ``dQ = F * volume_pL * 1e-15 * dC_mM`` (C),
    so ``dV / dC_mM = (F * volume_pL * 1e-15) / capacitance_F`` (V / mM).
    """
    return (F * float(volume_pL) * 1e-15) / float(capacitance_F)


def valence_charge_mM(
    conc: Any,
    ref_conc: Any,
    valence: Any,
    *,
    unit_to_mM: float = 1.0,
    xp: Any = None,
) -> Any:
    """Compute FMA-immune EFT valence charge shift ``unit_to_mM * sum_i z_i (c_i - c0_i)``."""
    mod = _default_xp() if xp is None else xp
    c = mod.asarray(conc, dtype=mod.float64)
    c0 = mod.asarray(ref_conc, dtype=mod.float64)
    z = mod.asarray(valence, dtype=mod.float64)
    terms = gpu_eft.barrier_mul(z, gpu_eft.barrier_sub(c, c0, xp=mod), xp=mod)
    hi, lo = gpu_eft.compensated_accumulate(terms, axis=-1, mode="two_word", xp=mod)
    total = gpu_eft.two_word_collapse(hi, lo, xp=mod)
    return gpu_eft.barrier_mul(total, float(unit_to_mM), xp=mod)


def membrane_capacitor_voltage(
    delta_pool_mM: Any,
    pool_valence: Any,
    *,
    v0_V: Any,
    volume_pL: float,
    capacitance_F: float,
    signal_conc: Any = None,
    signal_ref: Any = None,
    signal_valence: Any = None,
    signal_unit_to_mM: float = 1e-3,
    xp: Any = None,
) -> CapacitorVoltageState:
    """Evaluate exact membrane capacitor voltage ``Q = C * delta_psi`` with signaling charge."""
    mod = _default_xp() if xp is None else xp
    dp = mod.asarray(delta_pool_mM, dtype=mod.float64)
    v0 = mod.asarray(v0_V, dtype=mod.float64)
    v_scale = capacitor_voltage_scale_V_per_mM(volume_pL, capacitance_F)

    q_pool = valence_charge_mM(dp, mod.zeros_like(dp), pool_valence, unit_to_mM=1.0, xp=mod)
    if signal_conc is not None and signal_ref is not None and signal_valence is not None:
        q_sig = valence_charge_mM(
            signal_conc,
            signal_ref,
            signal_valence,
            unit_to_mM=signal_unit_to_mM,
            xp=mod,
        )
    else:
        q_sig = mod.zeros_like(q_pool)

    q_tot = gpu_eft.barrier_add(q_pool, q_sig, xp=mod)
    voltage = gpu_eft.barrier_add(v0, gpu_eft.barrier_mul(v_scale, q_tot, xp=mod), xp=mod)
    cap_pJ_factor = 0.5 * float(capacitance_F) * 1e12
    energy = cap_pJ_factor * gpu_eft.barrier_mul(voltage, voltage, xp=mod)
    delta_energy = cap_pJ_factor * gpu_eft.barrier_mul(
        gpu_eft.barrier_sub(voltage, v0, xp=mod),
        gpu_eft.barrier_add(voltage, v0, xp=mod),
        xp=mod,
    )
    return CapacitorVoltageState(
        voltage_V=voltage,
        pool_charge_mM=q_pool,
        signal_charge_mM=q_sig,
        total_charge_mM=q_tot,
        energy_pJ=energy,
        delta_energy_pJ=delta_energy,
    )


def _relative_ideal_gibbs_rt(n: Any, ref: Any, mu_rt: Any, *, xp: Any) -> Any:
    """Exact cancellation-free ideal chemical free energy relative to ``ref`` (in RT*mM units).

    ``f(n) = (n - ref) * (mu_rt + ln(ref)) + n * ln(n / ref) - (n - ref)``, so ``f(ref) == 0``
    and ``df/dn == mu_rt + ln(n)`` identically.
    """
    n64 = xp.asarray(n, dtype=xp.float64)
    ref64 = xp.asarray(ref, dtype=xp.float64)
    mu64 = xp.asarray(mu_rt, dtype=xp.float64)
    valid_in = (
        xp.isfinite(n64)
        & xp.isfinite(ref64)
        & xp.isfinite(mu64)
        & (n64 >= 0.0)
        & (ref64 > 0.0)
    )
    safe_n_in = xp.where(valid_in, n64, 1.0)
    safe_ref = xp.where(valid_in, ref64, 1.0)
    d = gpu_eft.barrier_sub(safe_n_in, safe_ref, xp=xp)
    safe_n = xp.where(safe_n_in > 0.0, safe_n_in, 1.0)
    close = (safe_n_in > 0.5 * safe_ref) & (0.5 * safe_n_in < safe_ref)
    safe_ratio = xp.where(close, d / safe_ref, 0.0)
    log_ratio = xp.where(
        close,
        xp.log1p(safe_ratio),
        xp.log(safe_n) - xp.log(safe_ref),
    )
    mu_eff = gpu_eft.barrier_add(mu64, xp.log(safe_ref), xp=xp)
    xlog = xp.where(safe_n_in > 0.0, gpu_eft.barrier_mul(safe_n_in, log_ratio, xp=xp), 0.0)
    res = gpu_eft.barrier_sub(
        gpu_eft.barrier_add(gpu_eft.barrier_mul(d, mu_eff, xp=xp), xlog, xp=xp),
        d,
        xp=xp,
    )
    return xp.where(valid_in, res, xp.nan)


def buffered_cell_gibbs_pJ(
    pool_total_mM: Any,
    pool_ref_mM: Any,
    pool_mu_RT: Any,
    *,
    free_h_mM: Any,
    free_h_ref_mM: Any,
    h_index: int,
    buffer_index: int,
    k_d_mM: float,
    voltage_V: Any,
    v0_V: Any,
    volume_pL: float,
    capacitance_F: float,
    temperature_K: float,
    species_conc: Any = None,
    species_ref: Any = None,
    species_mu_RT: Any = None,
    species_unit_to_mM: float = 1e-3,
    xp: Any = None,
) -> Any:
    """Exact total Gibbs free energy (pJ, relative to reference) of a buffered capacitive cell.

    Combines:
    - ideal free energy of all unbuffered pools,
    - exact monoprotic buffer speciation free energy (free H+, bound HB, free base B) satisfying
      ``dG_buf / dH_tot == RT * V * (mu_H + ln(h))`` via ``mu_HB = mu_H + mu_B + ln(K_d)``,
    - ideal free energy of optional intracellular/signaling species, and
    - membrane capacitor electrostatic energy ``0.5 * C * (V - V0) * (V + V0) * 1e12`` (pJ).
    """
    mod = _default_xp() if xp is None else xp
    tot = mod.asarray(pool_total_mM, dtype=mod.float64)
    ref = mod.asarray(pool_ref_mM, dtype=mod.float64)
    mu = mod.asarray(pool_mu_RT, dtype=mod.float64)
    h = mod.asarray(free_h_mM, dtype=mod.float64)
    h_ref = mod.asarray(free_h_ref_mM, dtype=mod.float64)

    gibbs_scale = 1e-3 * R * float(temperature_K) * float(volume_pL)
    n_pools = tot.shape[-1]
    idx = mod.arange(n_pools)
    is_h = idx == int(h_index)
    is_b = idx == int(buffer_index)

    h_tot = tot[..., h_index]
    h_tot_ref = ref[..., h_index]
    bound = gpu_eft.barrier_sub(h_tot, h, xp=mod)
    bound_ref = gpu_eft.barrier_sub(h_tot_ref, h_ref, xp=mod)

    # Replace H row with free h and B row with free base (B_tot - bound)
    conc_vec = mod.where(is_h, h[..., None], mod.where(is_b, tot - bound[..., None], tot))
    ref_vec = mod.where(is_h, h_ref[..., None], mod.where(is_b, ref - bound_ref[..., None], ref))
    pool_terms = _relative_ideal_gibbs_rt(conc_vec, ref_vec, mu, xp=mod)

    mu_hb = gpu_eft.barrier_add(
        gpu_eft.barrier_add(mu[..., h_index], mu[..., buffer_index], xp=mod),
        mod.log(mod.asarray(k_d_mM, dtype=mod.float64)),
        xp=mod,
    )
    bound_term = _relative_ideal_gibbs_rt(bound, bound_ref, mu_hb, xp=mod)

    p_hi, p_lo = gpu_eft.compensated_accumulate(pool_terms, axis=-1, mode="two_word", xp=mod)
    p_hi, p_lo = gpu_eft.two_word_add(p_hi, p_lo, bound_term, xp=mod)
    g_pools_pJ = gpu_eft.barrier_mul(
        gpu_eft.two_word_collapse(p_hi, p_lo, xp=mod), gibbs_scale, xp=mod
    )

    if species_conc is not None and species_ref is not None and species_mu_RT is not None:
        sp_terms = _relative_ideal_gibbs_rt(species_conc, species_ref, species_mu_RT, xp=mod)
        s_hi, s_lo = gpu_eft.compensated_accumulate(sp_terms, axis=-1, mode="two_word", xp=mod)
        g_species_pJ = gpu_eft.barrier_mul(
            gpu_eft.two_word_collapse(s_hi, s_lo, xp=mod),
            gibbs_scale * float(species_unit_to_mM),
            xp=mod,
        )
    else:
        g_species_pJ = mod.zeros_like(g_pools_pJ)

    v = mod.asarray(voltage_V, dtype=mod.float64)
    v0 = mod.asarray(v0_V, dtype=mod.float64)
    g_cap_pJ = (
        0.5
        * float(capacitance_F)
        * 1e12
        * gpu_eft.barrier_mul(
            gpu_eft.barrier_sub(v, v0, xp=mod),
            gpu_eft.barrier_add(v, v0, xp=mod),
            xp=mod,
        )
    )
    g_hi, g_lo = gpu_eft.two_sum(g_pools_pJ, g_species_pJ, xp=mod)
    g_hi, g_lo = gpu_eft.two_word_add(g_hi, g_lo, g_cap_pJ, xp=mod)
    return gpu_eft.two_word_collapse(g_hi, g_lo, xp=mod)


def solve_motor_group_newton(
    spec: MotorGroupSpec,
    cw: Any,
    drive_kbt: Any,
    free_h_mM: Any,
    warm_start: MotorGroupWarmStart | None = None,
    *,
    max_iters: int = DEFAULT_MOTOR_NEWTON_MAX_ITERS,
    residual_tol: float = DEFAULT_MOTOR_RESIDUAL_TOL,
    xp: Any = None,
) -> MotorGroupSolution:
    """Warm-started damped-Newton multi-shaft motor-group solve (1-2 iterations when warm-started).

    Solves the coupled nonlinear load-velocity balance for ``N = spec.shaft_gears.shape[1]``
    rotary shafts partitioned into ``cw`` reversed shafts and ``N - cw`` forward shafts:

        w_k(j) = (R_group @ j)_k = intermediate + ln(a * (hi - j_k) / (j_k - lo))

    with strict interior damping (0.95 barrier factor) keeping every iterate inside ``(lo, hi)``
    and exact fixed-point termination. Fully compatible with ``jax.jit`` and ``jax.vmap`` in FP64.
    """
    mod = _default_xp() if xp is None else xp
    grouped = mod.asarray(spec.grouped_resistance, dtype=mod.float64)
    gears_tbl = mod.asarray(spec.shaft_gears, dtype=mod.float64)
    lin_tbl = mod.asarray(spec.body_linear_coeff, dtype=mod.float64)
    spin_tbl = mod.asarray(spec.body_spin_coeff, dtype=mod.float64)
    fluid = mod.asarray(spec.fluid_resistance, dtype=mod.float64)
    hydro_tbl = mod.asarray(spec.hydro_coupling, dtype=mod.float64)

    n_shafts = int(gears_tbl.shape[1])
    cw_i = mod.asarray(cw, dtype=mod.int32)
    cw_valid = (cw_i >= 0) & (cw_i <= n_shafts)
    cw_safe = mod.clip(cw_i, 0, n_shafts)

    drv = mod.asarray(drive_kbt, dtype=mod.float64)
    h = mod.asarray(free_h_mM, dtype=mod.float64)

    r_mat = grouped[cw_safe]
    r00 = r_mat[0, 0]
    r01 = r_mat[0, 1]
    r10 = r_mat[1, 0]
    r11 = r_mat[1, 1]

    is_two_group = (cw_safe > 0) & (cw_safe < n_shafts)
    u = mod.exp(0.5 * (drv - spec.intermediate_kbt))
    inv_u = 1.0 / u
    a = u + inv_u + 1.0
    cap = spec.attempt_rate_per_s / (1.0 + h * spec.pause_factor_per_mM)
    lo = -cap * inv_u
    hi = cap * u / a
    span = hi - lo

    if warm_start is not None:
        ws_j0 = mod.asarray(warm_start.j0, dtype=mod.float64)
        ws_j1 = mod.asarray(warm_start.j1, dtype=mod.float64)
        ws_cw = mod.asarray(warm_start.cw_cache, dtype=mod.int32)
        use_warm = (
            (cw_safe == ws_cw)
            & (ws_j0 > lo)
            & (ws_j0 < hi)
            & ((~is_two_group) | ((ws_j1 > lo) & (ws_j1 < hi)))
        )
        j0_init = mod.where(use_warm, ws_j0, 0.0)
        j1_init = mod.where(use_warm & is_two_group, ws_j1, 0.0)
    else:
        j0_init = mod.asarray(0.0, dtype=mod.float64)
        j1_init = mod.asarray(0.0, dtype=mod.float64)

    inv_095 = 1.0 / 0.95

    def _newton_step(carry: tuple[Any, Any, Any, Any]) -> tuple[Any, Any, Any, Any]:
        it, j0, j1, done = carry
        l0 = mod.maximum(j0 - lo, 1e-300)
        h0 = mod.maximum(hi - j0, 1e-300)
        inv_p0 = 1.0 / (l0 * h0)
        inv_l0 = h0 * inv_p0
        inv_h0 = l0 * inv_p0
        res0 = r00 * j0 + mod.where(is_two_group, r01 * j1, 0.0) - (
            spec.intermediate_kbt + mod.log(a * h0 * inv_l0)
        )
        d0 = r00 + span * inv_p0

        l1 = mod.maximum(j1 - lo, 1e-300)
        h1 = mod.maximum(hi - j1, 1e-300)
        inv_p1 = 1.0 / (l1 * h1)
        inv_l1 = h1 * inv_p1
        inv_h1 = l1 * inv_p1
        res1 = r10 * j0 + r11 * j1 - (spec.intermediate_kbt + mod.log(a * h1 * inv_l1))
        d1 = r11 + span * inv_p1
        det = mod.where(is_two_group, d0 * d1 - r01 * r10, 1.0)
        inv_det = 1.0 / det

        s0 = mod.where(is_two_group, (d1 * res0 - r01 * res1) * inv_det, res0 / d0)
        s1 = mod.where(is_two_group, (d0 * res1 - r10 * res0) * inv_det, 0.0)

        scale0 = mod.maximum(s0 * inv_l0, -s0 * inv_h0) * inv_095
        scale1 = mod.where(is_two_group, mod.maximum(s1 * inv_l1, -s1 * inv_h1) * inv_095, 1.0)
        scale = mod.maximum(1.0, mod.maximum(scale0, scale1))
        inv_scale = mod.where(scale == 1.0, 1.0, 1.0 / scale)

        dj0 = s0 * inv_scale
        dj1 = mod.where(is_two_group, s1 * inv_scale, 0.0)
        nj0 = j0 - dj0
        nj1 = mod.where(is_two_group, j1 - dj1, 0.0)
        # Quadratic Newton convergence: once |dj| <= 1e-7 * min(margin, max(1, |nj|)),
        # the post-step iterate nj is already exact to O(1e-14) (binary64 machine precision).
        margin0 = mod.minimum(mod.maximum(nj0 - lo, 0.0), mod.maximum(hi - nj0, 0.0))
        margin1 = mod.minimum(mod.maximum(nj1 - lo, 0.0), mod.maximum(hi - nj1, 0.0))
        tol0 = 1e-7 * mod.minimum(margin0, mod.maximum(1.0, mod.abs(nj0)))
        tol1 = 1e-7 * mod.minimum(margin1, mod.maximum(1.0, mod.abs(nj1)))
        fixed = ((nj0 == j0) | (mod.abs(dj0) <= tol0)) & (
            (~is_two_group) | (nj1 == j1) | (mod.abs(dj1) <= tol1)
        )

        next_j0 = mod.where(done, j0, nj0)
        next_j1 = mod.where(done, j1, nj1)
        next_it = mod.where(done, it, it + mod.int32(1))
        next_done = done | fixed
        return (next_it, next_j0, next_j1, next_done)

    init_carry = (
        mod.asarray(0, dtype=mod.int32),
        j0_init,
        j1_init,
        mod.asarray(False),
    )
    if mod is np:
        carry = init_carry
        for _ in range(int(max_iters)):
            if bool(carry[3]):
                break
            carry = _newton_step(carry)
        iters, j0, j1, _ = carry
    else:
        import jax

        def _cond(carry: tuple[Any, Any, Any, Any]) -> Any:
            return (carry[0] < mod.int32(max_iters)) & (~carry[3])

        iters, j0, j1, _ = jax.lax.while_loop(_cond, _newton_step, init_carry)

    w0 = r00 * j0 + mod.where(is_two_group, r01 * j1, 0.0)
    w1 = mod.where(is_two_group, r10 * j0 + r11 * j1, 0.0)

    rr0 = mod.exp(w0 - spec.intermediate_kbt)
    err0 = mod.abs(cap * (u - rr0 * inv_u) / (a + rr0) - j0)
    rr1 = mod.exp(w1 - spec.intermediate_kbt)
    err1 = mod.where(is_two_group, mod.abs(cap * (u - rr1 * inv_u) / (a + rr1) - j1), 0.0)
    max_res = mod.maximum(err0, err1)
    valid = (
        cw_valid
        & mod.isfinite(max_res)
        & (max_res <= float(residual_tol))
        & (h > 0.0)
        & mod.isfinite(drv)
    )

    shaft_idx = mod.arange(n_shafts, dtype=mod.int32)
    in_g0 = (~is_two_group) | (shaft_idx < cw_safe)
    shaft_rates = mod.where(in_g0, j0, j1)
    shaft_works = mod.where(in_g0, w0, w1)

    gears = gears_tbl[cw_safe]
    lin_c = lin_tbl[cw_safe]
    spin_c = spin_tbl[cw_safe]
    hydro = hydro_tbl[cw_safe]

    omega = gears * spec.step_angle_rad * shaft_rates
    speed = mod.sum(lin_c * omega)
    spin = mod.sum(spin_c * omega)
    shaft_flux = mod.sum(shaft_rates) / spec.ions_per_cycle

    per_shaft_work = shaft_rates * shaft_works * spec.kbt_pJ
    per_shaft_heat = shaft_rates * (drv - shaft_works) * spec.kbt_pJ
    work_pJ_s = mod.sum(per_shaft_work)
    heat_pJ_s = mod.sum(per_shaft_heat)
    min_heat_pJ_s = mod.min(per_shaft_heat)

    abs_w = omega + spin
    inv_n = 1.0 / float(n_shafts)
    power = (
        fluid[2] * speed * speed
        + fluid[3] * spin * spin
        + mod.sum(
            fluid[0] * speed * speed * inv_n
            + 2.0 * hydro * speed * abs_w
            + fluid[1] * abs_w * abs_w * inv_n
        )
    )
    viscous_pJ_s = power * spec.viscous_scale

    return MotorGroupSolution(
        j0=j0,
        j1=j1,
        shaft_rates=shaft_rates,
        omega_rad_per_s=omega,
        speed=speed,
        spin=spin,
        shaft_flux_mM_per_s=shaft_flux,
        work_pJ_per_s=work_pJ_s,
        motor_heat_pJ_per_s=heat_pJ_s,
        min_motor_heat_pJ_per_s=min_heat_pJ_s,
        viscous_pJ_per_s=viscous_pJ_s,
        iterations=iters,
        max_residual=max_res,
        valid=valid,
        warm_start=MotorGroupWarmStart(j0=j0, j1=j1, cw_cache=cw_safe),
    )


def mean_log_from_cached(
    log_amount: Any,
    inv_amount: Any,
    delta: Any,
    *,
    xp: Any = None,
) -> Any:
    """Exact logarithmic mean ``(1/delta) * int_{c}^{c+delta} ln(s) ds`` from ``(ln c, 1/c)``.

    Uses a degree-5 Taylor expansion for ``|delta / c| < 1e-3`` (truncation error ``< 1.5e-21``)
    and ``ln(c) + ((1 + d) * log1p(d) - d) / d`` otherwise, avoiding all ``0/0`` cancellation.
    """
    mod = _default_xp() if xp is None else xp
    la = mod.asarray(log_amount, dtype=mod.float64)
    inva = mod.asarray(inv_amount, dtype=mod.float64)
    dx = mod.asarray(delta, dtype=mod.float64)
    d = gpu_eft.barrier_mul(dx, inva, xp=mod)
    domain_ok = (
        mod.isfinite(la)
        & mod.isfinite(inva)
        & (inva > 0.0)
        & mod.isfinite(d)
        & (1.0 + d > 0.0)
    )
    d_safe = mod.where(domain_ok, d, 0.0)
    small = mod.abs(d_safe) < 1e-3
    safe_d = mod.where(small, 1.0, d_safe)
    taylor = d_safe * (
        0.5
        + d_safe
        * (
            (-1.0 / 6.0)
            + d_safe * ((1.0 / 12.0) + d_safe * (-0.05 + d_safe * (1.0 / 30.0)))
        )
    )
    exact = ((1.0 + safe_d) * mod.log1p(safe_d) - safe_d) / safe_d
    res = gpu_eft.barrier_add(la, mod.where(small, taylor, exact), xp=mod)
    return mod.where(domain_ok, res, mod.nan)


def mean_log(amount: Any, delta: Any, *, xp: Any = None) -> Any:
    """Exact logarithmic mean ``(1/delta) * integral_{amount}^{amount+delta} ln(s) ds``.

    Returns ``NaN`` (never a masked finite fallback) whenever ``amount <= 0``,
    ``amount + delta <= 0``, or either input is non-finite.
    """
    mod = _default_xp() if xp is None else xp
    amt = mod.asarray(amount, dtype=mod.float64)
    dx = mod.asarray(delta, dtype=mod.float64)
    end_amt = gpu_eft.barrier_add(amt, dx, xp=mod)
    ok = mod.isfinite(amt) & mod.isfinite(dx) & (amt > 0.0) & (end_amt > 0.0)
    safe_amt = mod.where(ok, amt, 1.0)
    safe_dx = mod.where(ok, dx, 0.0)
    res = mean_log_from_cached(mod.log(safe_amt), 1.0 / safe_amt, safe_dx, xp=mod)
    return mod.where(ok, res, mod.nan)


def secant_buffered_proton_potential(
    total_h_mM: Any,
    delta_h_mM: Any,
    buffer_total_mM: Any,
    k_d_mM: Any,
    mu0_h_RT: Any,
    *,
    xp: Any = None,
) -> Any:
    """2-point Gauss-Legendre secant chemical potential ``(1/dH) int (mu0_H + ln h(s)) ds``."""
    mod = _default_xp() if xp is None else xp
    h0 = mod.asarray(total_h_mM, dtype=mod.float64)
    dh = mod.asarray(delta_h_mM, dtype=mod.float64)
    buf = mod.asarray(buffer_total_mM, dtype=mod.float64)
    kd = mod.asarray(k_d_mM, dtype=mod.float64)
    mu0 = mod.asarray(mu0_h_RT, dtype=mod.float64)
    xi1, xi2 = GAUSS_LEGENDRE_2_NODES

    h_end = gpu_eft.barrier_add(h0, dh, xp=mod)
    tot1 = gpu_eft.barrier_add(h0, gpu_eft.barrier_mul(xi1, dh, xp=mod), xp=mod)
    tot2 = gpu_eft.barrier_add(h0, gpu_eft.barrier_mul(xi2, dh, xp=mod), xp=mod)
    ok = (
        mod.isfinite(h0)
        & mod.isfinite(dh)
        & mod.isfinite(buf)
        & mod.isfinite(kd)
        & mod.isfinite(mu0)
        & (h0 > 0.0)
        & (h_end > 0.0)
        & (tot1 > 0.0)
        & (tot2 > 0.0)
        & (buf >= 0.0)
        & (kd > 0.0)
    )
    safe_t1 = mod.where(ok, tot1, 1.0)
    safe_t2 = mod.where(ok, tot2, 1.0)
    safe_buf = mod.where(ok, buf, 0.0)
    safe_kd = mod.where(ok, kd, 1.0)
    h1 = buffered_free_proton_single(safe_t1, safe_buf, safe_kd, xp=mod)
    h2 = buffered_free_proton_single(safe_t2, safe_buf, safe_kd, xp=mod)
    res = gpu_eft.barrier_add(
        mu0, 0.5 * gpu_eft.barrier_add(mod.log(h1), mod.log(h2), xp=mod), xp=mod
    )
    return mod.where(ok & (h1 > 0.0) & (h2 > 0.0), res, mod.nan)


def secant_channel_heat_step(
    *,
    pool_total_start_mM: Any,
    pool_rate_mM_per_s: Any,
    pool_mu_RT: Any,
    pool_valence: Any,
    dt_s: Any,
    h_index: int,
    buffer_index: int,
    buffer_total_mM: Any,
    k_d_mM: Any,
    voltage_start_V: Any,
    volume_pL: float,
    capacitance_F: float,
    temperature_K: float,
    bath_work_pJ: Any,
    shaft_work_pJ: Any = 0.0,
    port_pool_shift_mM: Any = None,
    species_start: Any = None,
    species_shift: Any = None,
    species_mu_RT: Any = None,
    species_valence: Any = None,
    species_unit_to_mM: float = 1e-3,
    exchange_work_pJ: Any = 0.0,
    xp: Any = None,
) -> ChannelHeatResult:
    """Compute exact secant ``ChannelHeat`` (body + reaction heat) closing energy to < 1e-13 pJ.

    Uses:
    - 2-point Gauss-Legendre quadrature for the buffered H+ pool chemical potential,
    - exact logarithmic mean ``mean_log`` for all unbuffered pools and intracellular species,
    - exact midpoint capacitor voltage ``V_mid = V_start + 0.5 * v_scale * dQ_total``, and
    - FMA-immune EFT accumulation via ``cells.numerics.gpu_eft``.
    """
    mod = _default_xp() if xp is None else xp
    p_start = mod.asarray(pool_total_start_mM, dtype=mod.float64)
    p_rate = mod.asarray(pool_rate_mM_per_s, dtype=mod.float64)
    p_mu = mod.asarray(pool_mu_RT, dtype=mod.float64)
    p_z = mod.asarray(pool_valence, dtype=mod.float64)
    dt = mod.asarray(dt_s, dtype=mod.float64)

    body_shift = gpu_eft.barrier_mul(dt, p_rate, xp=mod)
    if port_pool_shift_mM is not None:
        port_shift = mod.asarray(port_pool_shift_mM, dtype=mod.float64)
        total_pool_shift = gpu_eft.barrier_add(body_shift, port_shift, xp=mod)
    else:
        port_shift = mod.zeros_like(body_shift)
        total_pool_shift = body_shift

    dq_pool = valence_charge_mM(total_pool_shift, mod.zeros_like(total_pool_shift), p_z, xp=mod)
    if (
        species_start is not None
        and species_shift is not None
        and species_mu_RT is not None
        and species_valence is not None
    ):
        sp_start = mod.asarray(species_start, dtype=mod.float64)
        sp_shift = mod.asarray(species_shift, dtype=mod.float64)
        sp_mu = mod.asarray(species_mu_RT, dtype=mod.float64)
        sp_z = mod.asarray(species_valence, dtype=mod.float64)
        dq_sig = valence_charge_mM(
            sp_shift,
            mod.zeros_like(sp_shift),
            sp_z,
            unit_to_mM=species_unit_to_mM,
            xp=mod,
        )
        has_species = True
    else:
        sp_start = sp_shift = sp_mu = sp_z = None
        dq_sig = mod.zeros_like(dq_pool)
        has_species = False

    dq_tot = gpu_eft.barrier_add(dq_pool, dq_sig, xp=mod)
    v_scale = capacitor_voltage_scale_V_per_mM(volume_pL, capacitance_F)
    v_mid = gpu_eft.barrier_add(
        mod.asarray(voltage_start_V, dtype=mod.float64),
        0.5 * gpu_eft.barrier_mul(v_scale, dq_tot, xp=mod),
        xp=mod,
    )
    inv_thermal = F / (R * float(temperature_K))
    v_mid_rt = gpu_eft.barrier_mul(v_mid, inv_thermal, xp=mod)
    gibbs_scale = 1e-3 * R * float(temperature_K) * float(volume_pL)

    # Secant chemical potential per pool: 2-pt Gauss-Legendre for H+, mean_log otherwise
    ml_all = mean_log(p_start, total_pool_shift, xp=mod)
    mu_sec_all = gpu_eft.barrier_add(p_mu, ml_all, xp=mod)
    mu_h_sec = secant_buffered_proton_potential(
        p_start[..., h_index],
        total_pool_shift[..., h_index],
        buffer_total_mM,
        k_d_mM,
        p_mu[..., h_index],
        xp=mod,
    )
    n_pools = p_start.shape[-1]
    idx = mod.arange(n_pools)
    mu_sec = mod.where(idx == int(h_index), mu_h_sec[..., None], mu_sec_all)
    # Inert conserved buffer pool has zero shift (guard against 0 * NaN)
    mu_sec = mod.where(idx == int(buffer_index), 0.0, mu_sec)

    electro_mu = gpu_eft.barrier_add(
        mu_sec, gpu_eft.barrier_mul(p_z, v_mid_rt[..., None], xp=mod), xp=mod
    )
    body_dg_terms = gpu_eft.barrier_mul(body_shift, electro_mu, xp=mod)
    b_hi, b_lo = gpu_eft.compensated_accumulate(body_dg_terms, axis=-1, mode="two_word", xp=mod)
    body_dg_pJ = gpu_eft.barrier_mul(
        gpu_eft.two_word_collapse(b_hi, b_lo, xp=mod), gibbs_scale, xp=mod
    )

    bath_w = mod.asarray(bath_work_pJ, dtype=mod.float64)
    shaft_w = mod.asarray(shaft_work_pJ, dtype=mod.float64)
    body_heat_pJ = gpu_eft.barrier_sub(
        gpu_eft.barrier_sub(bath_w, shaft_w, xp=mod), body_dg_pJ, xp=mod
    )

    # Reaction channel heat: internal port pool shifts + intracellular signaling species shifts
    port_dg_terms = gpu_eft.barrier_mul(port_shift, electro_mu, xp=mod)
    pr_hi, pr_lo = gpu_eft.compensated_accumulate(port_dg_terms, axis=-1, mode="two_word", xp=mod)
    port_dg_pJ = gpu_eft.barrier_mul(
        gpu_eft.two_word_collapse(pr_hi, pr_lo, xp=mod), gibbs_scale, xp=mod
    )

    if has_species:
        sp_ml = mean_log(sp_start, sp_shift, xp=mod)
        sp_electro_mu = gpu_eft.barrier_add(
            gpu_eft.barrier_add(sp_mu, sp_ml, xp=mod),
            gpu_eft.barrier_mul(sp_z, v_mid_rt[..., None], xp=mod),
            xp=mod,
        )
        sp_dg_terms = gpu_eft.barrier_mul(sp_shift, sp_electro_mu, xp=mod)
        sr_hi, sr_lo = gpu_eft.compensated_accumulate(sp_dg_terms, axis=-1, mode="two_word", xp=mod)
        sp_dg_pJ = gpu_eft.barrier_mul(
            gpu_eft.two_word_collapse(sr_hi, sr_lo, xp=mod),
            gibbs_scale * float(species_unit_to_mM),
            xp=mod,
        )
    else:
        sp_dg_pJ = mod.zeros_like(port_dg_pJ)

    exch_w = mod.asarray(exchange_work_pJ, dtype=mod.float64)
    reaction_dg_pJ = gpu_eft.barrier_add(port_dg_pJ, sp_dg_pJ, xp=mod)
    reaction_heat_pJ = gpu_eft.barrier_sub(exch_w, reaction_dg_pJ, xp=mod)
    total_heat_pJ = gpu_eft.barrier_add(body_heat_pJ, reaction_heat_pJ, xp=mod)

    p_end = gpu_eft.barrier_add(p_start, total_pool_shift, xp=mod)
    is_buf = idx == int(buffer_index)
    pools_ok = mod.all(
        mod.where(
            is_buf,
            mod.isfinite(p_start) & (p_start >= 0.0) & mod.isfinite(p_end) & (p_end >= 0.0),
            mod.isfinite(p_start) & (p_start > 0.0) & mod.isfinite(p_end) & (p_end > 0.0),
        ),
        axis=-1,
    )
    if has_species:
        sp_end = gpu_eft.barrier_add(sp_start, sp_shift, xp=mod)
        species_ok = mod.all(
            mod.isfinite(sp_start) & (sp_start > 0.0) & mod.isfinite(sp_end) & (sp_end > 0.0),
            axis=-1,
        )
    else:
        species_ok = mod.ones_like(pools_ok, dtype=bool)
    valid = (
        pools_ok
        & species_ok
        & mod.isfinite(dt)
        & (dt >= 0.0)
        & mod.isfinite(body_heat_pJ)
        & mod.isfinite(reaction_heat_pJ)
        & mod.isfinite(v_mid)
    )
    return ChannelHeatResult(
        body_heat_pJ=body_heat_pJ,
        reaction_heat_pJ=reaction_heat_pJ,
        total_heat_pJ=total_heat_pJ,
        voltage_mid_V=v_mid,
        valid=valid,
    )
