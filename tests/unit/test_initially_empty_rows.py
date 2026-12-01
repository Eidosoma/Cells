"""FR-59's landing 2 compiled: exact c = 0 (initially_empty) through scalar windows (tier 2).

cells.cycle.nak_atp_mass_action_nonnegative@1 and initially_empty on @3 with
cells.heat.exact_free_energy_heat@1 (docs/EMPTY_POOL_TRANSPORT_DESIGN.md §5 and §9). The world is
invented (validation/empty_pool_transport/worlds.py):
- a cell, a finite pool starting at exact K_o = 0 (initially_empty={"pool": ["K"]}), and a held
  bath at +20 mV;
- the closed-domain Na/K cycle on patch, a Cl route and K and Na leak populations on wall;
- 16 steps of 20 ms, in windows of 4.

The claims:
- **Host and device windows.** Host and device windows from step 0 (including row 0 at exact
  K_o = 0) are bitwise equal on every array and observation (including row 0 NaN columns), and
  their diagnostics agree to rounding.
- **Restarts at row 0, row 1 and mid-run.** Resuming from checkpoints cut at row 0 (exact K_o = 0),
  row 1 (first K_o > 0) and step 8 (mid-run, on device checks) reproduces the continuous rollout bit
  for bit.
- **Independent First Law heat/work check & ledgers.** The energy ledger less the recorded excess
  lies within B_K on every compiled row with zero recorded excess, and total heat and works match an
  independent 60-digit Decimal First Law evaluation from the endpoint state (calling no engine
  helpers) to rounding.
- **Readouts and summary.** Row 0 saves pump_affinity_J_mol and energy_balance_pJ_s as NaN with
  finite amounts, fluxes, cycle rate and metabolic power; later rows are finite; summarize records
  pump_law, initially_empty and undefined_at_empty_rows and serializes with allow_nan=False.

**Why a new file:** it is the only compiled path through an exactly empty row, its device checks
and its restarts from row 0 and row 1 (docs/EMPTY_POOL_TRANSPORT_DESIGN.md §9; D224).

**Its seconds:** about 43 s on one CPU (one window-program compile plus one device-checks compile,
matching test_exact_charged_heat_runs.py). The lead's cold measurement replaces this estimate.
"""

import copy
import dataclasses
import decimal
import json
import math
from decimal import Decimal

import numpy as np
import pytest

from cells.definitions import pump_composite_spec as composite_spec
from cells.definitions.specs import ConfigError, parse_spec
from cells.execution import runner
from cells.execution import windows as exec_windows
from cells.registry import species_registry
from cells.registry.models import get_model
from tests.unit.test_heat_bookings_formula import _identity as identity
from tests.window_row_check_fixtures import assert_agreement, assert_same_windows, windows
from validation.empty_pool_transport import worlds as pool_worlds

STEPS, DT, WIDTH, CUT = 16, 2e-2, 4, 8


def world():
    return pool_worlds.cell_pool(
        0.0,
        dt=DT,
        steps=STEPS,
        bath=True,
        phi_b=0.02,
        bookings=pool_worlds.EXACT_PICKS,
        pump_law=pool_worlds.NONNEGATIVE_PUMP,
        initially_empty={"pool": ["K"]},
        observe_every=5,  # Observed at steps 0, 5, 10, 15 and 16: none at the cut at step 8.
    )


def _independent_bath_first_law_heat_work(spec, start_row, end_row, p):
    """Independent 60-digit Decimal First Law heat and work check on the compiled bath world's
    endpoint state, directly from SI definitions (no engine ledger helpers)."""
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        D = Decimal
        f_const = D("6.02214076e23") * D("1.602176634e-19")
        r_const = D("8.314462618153241")
        t_k = D("310.15")
        rt = r_const * t_k
        cap = D("1e-11")
        v0 = D("-0.050")
        phi_b = D("0.02")
        f_fmol = f_const * D("1e-15")
        dg_chem = D("-37000.0") + rt * (D("0.1") * D("0.1") / (D("1.5") * D("1000"))).ln()

        ni_ref = np.asarray(p.amount_reference)
        no_ref = np.asarray(p.extracellular_amount_reference)
        ni0 = ni_ref + np.asarray(start_row.amount_increment)
        ni1 = ni_ref + np.asarray(end_row.amount_increment)
        no0 = no_ref + np.asarray(start_row.extracellular_amount_increment)
        no1 = no_ref + np.asarray(end_row.extracellular_amount_increment)

        def ideal_f(val):
            n = D(repr(float(val)))
            return D(0) if n == 0 else n * (n.ln() - 1)

        # Finite compartments only: cell 0 and outside node 0 ("pool"; node 1 is held "bath").
        df_chem = D(0)
        f_stored_abs = D(0)
        for s in range(len(spec.model.species_ids)):
            fi1, fi0 = ideal_f(ni1[s, 0]), ideal_f(ni0[s, 0])
            fo1, fo0 = ideal_f(no1[s, 0]), ideal_f(no0[s, 0])
            df_chem += (fi1 - fi0) + (fo1 - fo0)
            f_stored_abs += abs(fi1) + abs(fi0) + abs(fo1) + abs(fo0)
        df_chem *= D("1e-3") * rt
        f_stored_abs *= D("1e-3") * rt

        # Exact capacitor charges at patch (cell - pool) and wall (cell - bath):
        # pool charge = q_pool0 + sum(z * d_pool), cell charge = q_cell0 + sum(z * d_cell).
        # Because patch connects cell-pool (pool has only patch) and wall connects cell-bath:
        # q_patch = -q_pool, q_wall = q_cell - q_patch = q_cell + q_pool.
        z = [D(int(v)) for v in spec.model.valence]
        d_cell = np.asarray(end_row.amount_increment)[:, 0] - np.asarray(start_row.amount_increment)[:, 0]
        d_pool = (
            np.asarray(end_row.extracellular_amount_increment)[:, 0]
            - np.asarray(start_row.extracellular_amount_increment)[:, 0]
        )
        dq_cell = f_fmol * sum(zs * D(repr(float(d_cell[s]))) for s, zs in enumerate(z))
        dq_pool = f_fmol * sum(zs * D(repr(float(d_pool[s]))) for s, zs in enumerate(z))
        q_patch0 = cap * v0
        q_wall0 = cap * v0
        q_patch1 = q_patch0 - dq_pool
        q_wall1 = q_wall0 + dq_cell + dq_pool
        de_cap = D("0.5e12") / cap * (
            (q_patch1 * q_patch1 - q_patch0 * q_patch0) + (q_wall1 * q_wall1 - q_wall0 * q_wall0)
        )

        xi = D(repr(float(np.asarray(end_row.pump_cycles)[0])))
        w_fuel = -D("1e-3") * xi * dg_chem

        bath_c = [D(repr(float(no_ref[s, 1]))) for s in range(len(z))]
        supplied = [D(repr(float(np.asarray(end_row.reservoir_supplied)[s, 1]))) for s in range(len(z))]
        w_res = D("1e-3") * sum(
            (rt * bath_c[s].ln() + z[s] * f_const * phi_b) * supplied[s] for s in range(len(z))
        )
        q_elec = D(repr(float(np.asarray(end_row.electrode_charge_transferred_C)[1])))
        w_elec = D("1e12") * phi_b * q_elec
        q_first_law = w_fuel + w_res + w_elec - df_chem - de_cap
        return dict(
            w_fuel=float(w_fuel),
            w_res=float(w_res),
            w_elec=float(w_elec),
            q_total=float(q_first_law),
            f_stored_abs=float(f_stored_abs),
        )


def test_initially_empty_compiled_windows_device_checks_restarts_and_independent_first_law():
    spec = parse_spec(world())
    model = get_model(spec.model)

    # Full run from step 0 (exact K_o = 0) on host and device checks: bitwise equal.
    host = windows(spec, WIDTH, "host")
    device = windows(spec, WIDTH, "device")
    assert_same_windows(host, device)
    assert assert_agreement(spec, host, device) == len(device)

    # Restart cuts at row 0 (exact K_o = 0), row 1 (first K_o > 0) and mid-run (step 8).
    cut0 = host[0].checkpoint_at(0.0)
    cut1 = host[0].checkpoint_at(DT)
    cut_mid = next(w.final for w in host if w.final.step_index == CUT)
    k_idx = list(spec.model.species_ids).index("K")
    assert float(np.asarray(cut0.state.extracellular_amount_increment)[k_idx, 0]) == 0.0
    assert float(np.asarray(cut1.state.extracellular_amount_increment)[k_idx, 0]) > 0.0

    from_row0 = windows(spec, WIDTH, "device", cut0)
    from_row1 = windows(spec, WIDTH, "device", cut1)
    from_mid = windows(spec, WIDTH, "device", cut_mid)

    assert_same_windows(host[CUT // WIDTH :], from_mid)
    assert assert_agreement(spec, host[CUT // WIDTH :], from_mid) == len(from_mid)
    for resumed in (from_row0, from_row1):
        assert resumed[-1].final.step_index == STEPS
        for a, b in zip(host[-1].final.state, resumed[-1].final.state, strict=True):
            a, b = np.asarray(a), np.asarray(b)
            assert a.dtype == b.dtype and a.tobytes() == b.tobytes()

    # Exact energy ledger within B_K on every compiled row, with zero recorded excess.
    rows = [
        type(w.final.state)(*(np.asarray(v)[k] for v in w.history))
        for w in host
        for k in range(len(w.times))
    ]
    assert len({float(t) for w in host for t in w.times}) == STEPS + 1
    p = model.initial_values(spec)[1]
    for k, row in enumerate(rows[1:], 1):
        residual, bound = identity(model, spec, p, row, k)
        assert residual <= bound
    final_state = host[-1].final.state
    assert not np.any(np.asarray(final_state.exact_heat_excess_pJ))

    # Independent 60-digit Decimal First Law verification of compiled work and total heat.
    ref = _independent_bath_first_law_heat_work(spec, rows[0], final_state, p)
    q_engine = float(
        np.sum(np.asarray(final_state.membrane_dissipated_energy_pJ))
        + np.sum(np.asarray(final_state.channel_dissipated_energy_pJ))
        + np.sum(np.asarray(final_state.pump_dissipated_energy_pJ))
    )
    w_fuel_engine = float(np.sum(np.asarray(final_state.metabolic_work_pJ)))
    w_res_engine = float(np.sum(np.asarray(final_state.reservoir_work_pJ)))
    w_elec_engine = float(np.sum(np.asarray(final_state.electrode_work_pJ)))
    eps = float(np.finfo(float).eps)
    scale = (
        abs(ref["q_total"])
        + abs(ref["w_fuel"])
        + abs(ref["w_res"])
        + abs(ref["w_elec"])
        + ref["f_stored_abs"]
    )
    assert abs(w_fuel_engine - ref["w_fuel"]) <= 64 * eps * (abs(ref["w_fuel"]) + 1e-15)
    assert abs(w_res_engine - ref["w_res"]) <= 64 * eps * (abs(ref["w_res"]) + 1e-15)
    assert abs(w_elec_engine - ref["w_elec"]) <= 64 * eps * (abs(ref["w_elec"]) + 1e-15)
    assert abs(q_engine - ref["q_total"]) <= 512 * eps * scale

    # Row 0 NaN columns vs later finite rows, and JSON-safe summary.
    obs0 = host[0].observations
    assert float(obs0.extracellular_amount[0, k_idx, 0]) == 0.0
    assert np.isnan(obs0.pump_affinity_J_mol[0, 0])
    assert np.isnan(obs0.energy_balance_pJ_s[0, 0])
    assert np.isfinite(obs0.pump_cycle_rate_fmol_s[0, 0])
    assert np.isfinite(obs0.metabolic_power_pJ_s[0, 0])
    obs_last = host[-1].observations
    assert np.all(np.isfinite(obs_last.pump_affinity_J_mol))
    assert np.all(np.isfinite(obs_last.energy_balance_pJ_s))
    stacked = type(final_state)(
        *(np.stack([np.asarray(getattr(r, f)) for r in rows]) for f in final_state._fields)
    )
    summary = model.summarize(stacked, host[-1].diagnostics, spec)
    assert summary["pump_law"] == pool_worlds.NONNEGATIVE_PUMP
    assert summary["initially_empty"] == {"pool": ["K"]}
    assert set(summary["undefined_at_empty_rows"]) == {
        "pump_affinity_J_mol",
        "energy_balance_pJ_s",
    }
    json.dumps(summary, allow_nan=False)


def test_composite_empty_operators_initially_empty_and_check_background_guard():
    """FR-59 landing 2 regression (F1, N1): resolved_pump_composite@1 with operators=[] and
    initially_empty (including a CompositeChange schedule step) runs through check_steps,
    runner.timeline, runner.run, plan_windows and run_windowed bitwise equal to standalone @3;
    direct species_registry.check_background admits only exact 0.0 on initially_empty rows."""
    raw_v3 = pool_worlds.cell_pool(
        0.0,
        dt=DT,
        steps=WIDTH,
        bath=False,
        leak={"K": 1e-12},
        bookings=pool_worlds.EXACT_PICKS,
        pump_law=pool_worlds.NONNEGATIVE_PUMP,
        initially_empty={"pool": ["K"]},
        observe_every=1,
    )
    raw_v3["experiment"]["pump_controls"] = [
        {
            "pump_id": "pump",
            "schedule": [
                {"time": 0.0, "availability": 1.0},
                {"time": 2 * DT, "availability": 0.5},
            ],
        }
    ]
    raw_comp = composite_spec.frozen_definition(raw_v3)
    assert raw_comp["model"]["id"] == composite_spec.MODEL_ID
    assert raw_comp["model"]["operators"] == []

    spec_v3 = parse_spec(raw_v3)
    spec_comp = parse_spec(raw_comp)
    assert len(spec_comp.experiment.changes) == 2
    assert all(
        isinstance(c, composite_spec.CompositeChange) for c in spec_comp.experiment.changes
    )

    comp_model = get_model(spec_comp.model)
    comp_model.check_steps(spec_comp, np.array([DT]), None)
    # Composite StepChecks enforces empty_row_rate identically to standalone @3.
    v3_checks = get_model(spec_v3.model).bind_step_checks(spec_v3)
    comp_checks = comp_model.inner.bind_step_checks(spec_comp)
    assert comp_checks.empty_row_rate == v3_checks.empty_row_rate > 0.0
    leak_v3 = pool_worlds.cell_pool(
        0.0,
        dt=1e-3,
        steps=2,
        leak={"K": 1e-11},
        bookings=pool_worlds.EXACT_PICKS,
        pump_law=pool_worlds.NONNEGATIVE_PUMP,
        initially_empty={"pool": ["K"]},
    )
    v_pool = 1e-6
    pool = leak_v3["model"]["extracellular"][0]
    pool["volume_pL"] = v_pool
    pool["initial_amount_fmol"] = dict(Na=145.0 * v_pool, K=0.0, Cl=145.0 * v_pool)
    pool["fixed_charge_equivalent_fmol"] = pool["initial_charge_C"] / pool_worlds.CHARGE_PER_FMOL
    leak_comp = parse_spec(composite_spec.frozen_definition(leak_v3))
    leak_model = get_model(leak_comp.model)
    leak_model.check_steps(leak_comp, np.array([1e-3]), None)
    with pytest.raises(ConfigError, match="exceeds the initially_empty material-rate bound"):
        leak_model.check_steps(leak_comp, np.array([0.1]), None)

    assert np.array_equal(runner.timeline(spec_v3), runner.timeline(spec_comp))

    # Host runner.run (jit=False avoids a redundant JIT compile) matches standalone @3 bitwise.
    raw_v3_host = copy.deepcopy(raw_v3)
    raw_v3_host["execution"]["jit"] = False
    raw_comp_host = copy.deepcopy(raw_comp)
    raw_comp_host["execution"]["jit"] = False
    res_v3 = runner.run(parse_spec(raw_v3_host))
    res_comp = runner.run(parse_spec(raw_comp_host))
    assert np.array_equal(res_v3.times, res_comp.times)
    for field in res_v3.history._fields:
        a = np.asarray(getattr(res_v3.history, field))
        b = np.asarray(getattr(res_comp.history, field))
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), field
    for field in vars(res_v3.observations):
        a = np.asarray(getattr(res_v3.observations, field))
        b = np.asarray(getattr(res_comp.observations, field))
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), field
    comp_summary = comp_model.summarize(res_comp.history, res_comp.diagnostics, spec_comp)
    assert comp_summary["initially_empty"] == {"pool": ["K"]}
    assert comp_summary["pump_law"] == pool_worlds.NONNEGATIVE_PUMP

    # plan_windows on jit=True specs, and run_windowed (jit=False to stay well inside Tier 2's
    # 90 s cold cap) match standalone @3 and runner.run bitwise across the CompositeChange.
    policy = exec_windows.WindowPolicy(WIDTH, "full", "host")
    plan_v3 = exec_windows.plan_windows(spec_v3, policy)
    plan_comp = exec_windows.plan_windows(spec_comp, policy)
    assert (plan_v3.start_step, plan_v3.window_count, plan_v3.max_observations) == (
        plan_comp.start_step,
        plan_comp.window_count,
        plan_comp.max_observations,
    )
    win_v3 = exec_windows.run_windowed(parse_spec(raw_v3_host), policy)
    win_comp = exec_windows.run_windowed(parse_spec(raw_comp_host), policy)
    assert win_v3.final.step_index == win_comp.final.step_index == WIDTH
    for a, b, c in zip(
        win_v3.final.state, win_comp.final.state, res_comp.final.state, strict=True
    ):
        a, b, c = np.asarray(a), np.asarray(b), np.asarray(c)
        assert a.dtype == b.dtype == c.dtype and a.shape == b.shape == c.shape
        assert a.tobytes() == b.tobytes() == c.tobytes()

    # N1: direct species_registry.check_background admits exact 0.0 and refuses nonzero/non-finite.
    reg = species_registry.build([{"id": "Na"}, {"id": "K"}, {"id": "Cl"}])
    with_reg = dataclasses.replace(
        spec_v3, model=dataclasses.replace(spec_v3.model, species_registry=reg)
    )
    species_registry.check_background(with_reg)
    k_idx = list(spec_v3.model.species_ids).index("K")
    for bad in (-1e-12, 1.0, math.nan, math.inf):
        pool_node = with_reg.model.extracellular[0]
        amounts = list(pool_node.initial_amount_fmol)
        amounts[k_idx] = bad
        bad_pool = dataclasses.replace(pool_node, initial_amount_fmol=tuple(amounts))
        bad_model = dataclasses.replace(
            with_reg.model, extracellular=(bad_pool, *with_reg.model.extracellular[1:])
        )
        with pytest.raises(ConfigError, match="initially_empty"):
            species_registry.check_background(dataclasses.replace(with_reg, model=bad_model))
