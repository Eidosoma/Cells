"""FR-61, FR-62 and FR-81's runs: the rotor axis compiled (docs/ROTARY_LOAD_DESIGN.md §14.7, §15;
docs/ROTOR_EXCHANGE_COMPOSITION_DESIGN.md), tier 2.

**World B:** a composite world with a compartment's pool (cells.operator.cell_owned_compartments@1),
a K+ leak on the owner's wall, and a turned rotor with drag under torque and lock schedules, its
population moving K into the pool and keeping its one-way records. Every ledger closes on the host's
checks and the device's, the records close to the booked cycles, refusal 4 admits the population's
moves at the pool's node by its law's two step terms, and a restart at a breakpoint ends bit for bit.

**FR-81 worlds:**
- **World 1 (scheduled bath composition + rotors):** Arm 1a steps a neutral held-bath substrate
  (5 -> 0.5 -> 2 mM) beside a cell with rapid proton buffering, passive closed reactions, an active
  proton-driven serial rotor, and trapezoid heat; Arm 1b steps KCl for NaCl (K 5 -> 15 mM, Na
  145 -> 135 mM) directly beneath two FR-78 SPD-coupled K-driven rotors (monomial + serial) with
  trapezoid heat. Verified against independent fine-step NumPy ODE references, dt/2 convergence,
  device/host row checks, step-doubled X2 (Arm 1a), and exact bitwise checkpoint restart across
  bath switches.
- **World 2 (liquid routing + active rotor):** two finite extracellular nodes joined by a single
  neutral diffusive face with continuous flow and a partial wash into a collector under exact face
  heat, coupled to a cell with an active K-driven serial rotor and trapezoid heat. Verified for
  exact mass and ion conservation, host/device energy closure, independent NumPy ODE reference,
  dt/2 convergence, and bitwise checkpoint restart across the wash event.
- **Fail-closed refusals:** unqualified operators, out-of-range bath schedules, preserved liquid
  routing refusals (reservoir endpoint, charged face, neutral rotor crossing, charged rotor at
  node-to-node link, X2), and neutral stage-read rows at routed outside nodes stay refused.

This file also holds World A and World B builders and compiled window helpers, which
tests/unit/test_rotary_load_free_rotors.py (world A) and tests/unit/test_rotary_load_restart.py (the
restart across two processes under X2, tier 3) import.
"""

import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest

from cells.definitions import pump_composite_spec as cs
from cells.definitions.energy_check_spec import CHECK_ID as X2_CHECK_ID
from cells.definitions.specs import ConfigError, parse_spec
from cells.execution.ledger_pairs import end_pairs
from cells.execution.runner import run as run_spec
from cells.execution.state import initialise
from cells.kinds import passive_routes, proton_buffer, transporter
from cells.laws.cycles import ion_rotary_serial, ion_rotary_step
from cells.laws.electrochemistry import CHARGE_PER_FMOL, F, R
from cells.laws.mechanics import overdamped_rotor as rotor_law
from cells.models.surface_pump import ENERGY_RTOL
from cells.operators import liquid_routing
from cells.operators import species_reactions as sr
from cells.registry.models import get_model
from tests.unit import test_cycle_kind as tc
from tests.unit import test_liquid_routing as tlr
from tests.window_row_check_fixtures import windows
from validation.tissue import bath_schedule_fixtures as bfx
from validation.tissue import compartment_fixtures as cfx
from validation.tissue import secreted_species_fixtures as fx
from validation.tissue import species_reactions_fixtures as rfx

DT, END = 1e-3, 0.016
BREAK = 0.008  # A breakpoint of both worlds' schedules: a step boundary and an observed row.
OUTPUTS = [k * 0.004 for k in range(5)]


def world_a():
    """Two free rotors (no population): r0's torque switches at 8 ms, r1 is locked from 12 ms."""
    rotors = [tc.shaft("r0", None, (1.5, "rad_per_s"), 2), tc.shaft("r1", None, (0.5, "Hz"))]
    controls = [
        tc.torque("r0", (0.0, 3.0), (BREAK, -1.5)),
        dict(tc.torque("r1", (0.0, 2.0)), lock=[{"time": 0.0, "locked": 0}, {"time": 0.012, "locked": 1}]),
    ]  # fmt: skip
    raw = tc.rotor_world([], rotors, controls, end=END)
    raw["experiment"]["observation_times"] = OUTPUTS
    return raw


def world_b():
    """The compartment's pool beside a turned rotor (the module docstring): K moves from the owner
    (end a of contact_0, the law's P) into ecs_0 (N); its torque switches at 8 ms and it is locked
    from 10 to 13 ms."""
    raw = fx.face_free(dt=DT, end=END, observation_times=OUTPUTS)
    raw = cfx._live(cfx.with_compartments(raw, [cfx.compartment()]))
    population = tc.rotary("m0", ion="K", host=cfx.PATCH, c=3, lam=0.5, zeta=0.5, k=1e-8)
    rotor = tc.shaft("r0", "m0", (0.02, "Hz"), 1, host=cfx.PATCH)
    raw["model"][transporter.MODEL_KEY] = {"populations": [population], "rotors": [rotor]}
    lock = [{"time": 0.0, "locked": 0}, {"time": 0.010, "locked": 1}, {"time": 0.013, "locked": 0}]
    raw["experiment"][transporter.ROTOR_SCHEDULE_KEY] = [
        dict(tc.torque("r0", (0.0, -0.5), (BREAK, -1.5)), lock=lock)
    ]
    return raw


def same_state(a, b):
    return all(
        np.asarray(x).dtype == np.asarray(y).dtype and np.asarray(x).tobytes() == np.asarray(y).tobytes()
        for x, y in zip(a, b, strict=True)
    )


def device_run(spec, checkpoint=None):
    """(the windows of width 4 with the device's row checks, {time: row}, the end-of-run result):
    one compiled window program for a whole run and for a restart from any 4-step boundary."""
    out = windows(spec, 4, "device", checkpoint)
    assert any(w.row_checks.decided_by == "device" for w in out)
    rows = {}
    for w in out:
        for k, t in enumerate(np.asarray(w.times)):
            rows[float(t)] = type(w.final.state)(*(np.asarray(v)[k] for v in w.history))
    return out, rows, SimpleNamespace(spec=spec, final=out[-1].final)


def host_checks(spec, rows):
    """The host's checks of every row (check_values), from t = 0: its diagnostics."""
    model = get_model(spec.model)
    times = sorted(rows)
    history = model.STATE_TYPE(*(np.stack(v) for v in zip(*(rows[t] for t in times), strict=True)))
    steps = np.array([int(round(t / DT)) for t in times])
    return model.check_values(history, spec, steps=steps)


def test_a_turned_rotor_beside_a_compartments_pool_closes_every_ledger_and_restarts_bitwise():
    """World B: every row passes the device's checks and the host's, the one-way records close to
    the booked cycles, the lock holds the rotor's angle bit for bit, the pool takes the moved K,
    and the restart at the breakpoint ends bit for bit. One window program and the row checks':
    about 35 s."""
    spec = parse_spec(world_b())  # The built-in registries, as a registered run's.
    whole, rows, result = device_run(spec)
    f = result.final.state
    first = rows[0.0]
    assert same_state(first, initialise(spec).state)
    diagnostics = host_checks(spec, rows)
    assert diagnostics["max_rotor_energy_error_pJ"] <= 1e-20
    assert diagnostics["max_rotor_turns_error_rad"] <= 1e-10
    assert all(abs(r) <= t for r, t in end_pairs(result).values())
    forward, backward = float(f.cycle_forward_fmol[0, 0]), float(f.cycle_backward_fmol[0, 0])
    cycles = float(f.cycle_count[0, 0])
    assert forward > 0 and backward > 0 and cycles > 0
    assert abs(forward - backward - cycles) <= 1e-12 * (forward + backward)
    # Locked from 10 to 13 ms: the 12 ms row's angle is the 10 ms row's, bit for bit, and the
    # angle grows again after 13 ms.
    angle = {t: np.asarray(rows[t].rotor_angle_rad) for t in (0.010, 0.012, END)}
    assert float(angle[0.010][0]) > 0.0 and angle[0.010].tobytes() == angle[0.012].tobytes()
    assert float(angle[END][0]) > float(angle[0.012][0])
    ids = list(spec.model.species_ids)
    node = [o.id for o in spec.model.extracellular].index(cfx.NODE)
    k = ids.index("K")
    moved = float(f.extracellular_amount_increment[k, node] - first.extracellular_amount_increment[k, node])
    assert moved == pytest.approx(cycles, rel=1e-9)  # One K into the pool per cycle.
    at_break = next(w.final for w in whole if w.final.time == BREAK)
    restarted, _, end = device_run(spec, at_break)
    assert same_state(f, end.final.state)


# ------------------------------------------------------------------ FR-81: bath schedule + rotors


def _host_checks_dt(spec, rows, dt):
    """Host check_values over {time: state} on a uniform grid of step dt."""
    model = get_model(spec.model)
    times = sorted(rows)
    history = model.STATE_TYPE(*(np.stack(v) for v in zip(*(rows[t] for t in times), strict=True)))
    steps = np.array([int(round(t / dt)) for t in times])
    return model.check_values(history, spec, steps=steps)


def _with_x2(raw):
    out = copy.deepcopy(raw)
    out["execution"]["energy_check"] = {"check": X2_CHECK_ID, "integration_error_cap": 2e-3}
    return out


def _ghk_outward(c_in, c_out, v_m, z, p_m_s, area_m2, temperature_K):
    """Passive constant-field outward flux (cell -> outside, fmol/s) and heat rate (pJ/s)."""
    pa = 1e15 * p_m_s * area_m2  # pL/s
    if pa == 0.0:
        return 0.0, 0.0
    if z == 0:
        flux = pa * (c_in - c_out)
        heat = 1e-3 * R * temperature_K * flux * math.log(c_in / c_out)
        return flux, heat
    u = z * F * v_m / (R * temperature_K)
    factor = 1.0 if abs(u) < 1e-12 else u / math.expm1(u)
    flux = pa * factor * (c_in * math.exp(u) - c_out)
    dmu = R * temperature_K * math.log(c_in / c_out) + z * F * v_m
    return flux, 1e-3 * flux * dmu


def _ideal_free_energy_pJ(amounts_fmol, volume_pL, temperature_K):
    """Ideal chemical free energy 1e-3 * R * T * sum n (ln(n/V) - 1) in pJ."""
    n = np.asarray(amounts_fmol, dtype=float)
    c = n / volume_pL
    return float(1e-3 * R * temperature_K * np.sum(n * (np.log(c) - 1.0)))


def _solve_scalar_serial(k_rot, x, w0, r_drag, energy_kT, drive_split):
    """Independent scalar root j = j_serial(x, w0 + r_drag * j) by bisection + Newton."""
    def eval_rate(w):
        d = -x
        delta = d - energy_kT
        l1, l2, l3, l4 = drive_split * delta, -(1.0 - drive_split) * delta, 0.0, w - energy_kT
        m = max(l1, l2, l3, l4)
        e1, e2, e3, e4 = math.exp(l1 - m), math.exp(l2 - m), math.exp(l3 - m), math.exp(l4 - m)
        s = e1 + e2 + e3 + e4
        jp = k_rot * (e1 / s)
        jm = jp * math.exp(x + w)
        lam = e4 / s
        dj_dw = -(lam * jp + (1.0 - lam) * jm)
        return jp - jm, dj_dw

    j_free, _ = eval_rate(w0)
    if r_drag == 0.0:
        return j_free, w0
    sign = -1.0 if j_free < 0.0 else 1.0
    end = sign * min(abs(j_free), abs(x + w0) / r_drag)
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        jm = mid * end
        res = jm - eval_rate(w0 + r_drag * jm)[0]
        if sign * res < 0.0:
            lo = mid
        else:
            hi = mid
    j = 0.5 * (lo + hi) * end
    for _ in range(8):
        net, dj_dw = eval_rate(w0 + r_drag * j)
        j -= (j - net) / (1.0 - r_drag * dj_dw)
    return j, w0 + r_drag * j


def _solve_coupled_2x2(c_p, c_n, v_m, temperature_K, specs, r_mat, torques, count):
    """Independent 2x2 Newton solve for coupled SPD rotors (shaft 0 monomial, shaft 1 serial)."""
    kbt = rotor_law.kbt_pn_nm(temperature_K)
    scale = rotor_law.N_PER_FMOL / count
    thetas = np.array([2.0 * math.pi / s["c"] for s in specs], dtype=float)
    r_tilde = (thetas[:, None] * r_mat * thetas[None, :]) / kbt
    w0 = -thetas * np.asarray(torques, dtype=float) / kbt
    # Both populations move K+ (z = +1, q = -1) from bath (P) to cell (N): psi = F * v_m / RT.
    psi = F * v_m / (R * temperature_K)
    x = math.log(c_n / c_p) + psi

    def motor_rates(w):
        j_out = np.zeros(2)
        dj_dw = np.zeros(2)
        # Shaft 0: ion_rotary_step@1 (monomial, P = bath, N = cell, q = -1)
        s0 = specs[0]
        lam0, zeta0 = s0["lam"], s0["zeta"]
        jp0 = scale * s0["k"] * c_p * math.exp(-zeta0 * psi - lam0 * w[0])
        jm0 = jp0 * math.exp(x + w[0])
        j_out[0] = jp0 - jm0
        dj_dw[0] = -(lam0 * jp0 + (1.0 - lam0) * jm0)
        # Shaft 1: ion_rotary_serial@1
        s1 = specs[1]
        k_rot = scale * s1["k"] / (1.0 + c_n / s1["ki"])
        d = -x
        delta = d - s1["e_kt"]
        l1, l2, l3, l4 = 0.5 * delta, -0.5 * delta, 0.0, w[1] - s1["e_kt"]
        m = max(l1, l2, l3, l4)
        e1, e2, e3, e4 = math.exp(l1 - m), math.exp(l2 - m), math.exp(l3 - m), math.exp(l4 - m)
        s_den = e1 + e2 + e3 + e4
        jp1 = k_rot * (e1 / s_den)
        jm1 = jp1 * math.exp(x + w[1])
        lam1 = e4 / s_den
        j_out[1] = jp1 - jm1
        dj_dw[1] = -(lam1 * jp1 + (1.0 - lam1) * jm1)
        return j_out, dj_dw

    j = np.zeros(2)
    for _ in range(40):
        w = w0 + r_tilde @ j
        net, dj_dw = motor_rates(w)
        res = j - net
        if float(np.max(np.abs(res))) <= 1e-13 * max(1.0, float(np.max(np.abs(j)))):
            break
        jac = np.eye(2) - np.diag(dj_dw) @ r_tilde
        step = np.linalg.solve(jac, res)
        dw = r_tilde @ step
        lim = max(1.0, float(np.max(np.abs(dw))) / 2.0)
        j = j - step / lim
    w = w0 + r_tilde @ j
    omega = thetas * j
    return j, w, omega, x


def _world1a_neutral_bath_buffer_rxn_rotor(dt=1e-3, end=0.012):
    """World 1, Arm 1a: neutral bath switch (5 -> 0.5 -> 2 mM within FR-77 face-free region) +
    cells.kind.rapid_proton_buffer@1 in cell_0 + passive closed
    cells.operator.local_species_reactions@1 (S <-> P_prod and HA <-> H + A) + active H-driven
    cells.cycle.ion_rotary_serial@1 rotor + cells.heat.trapezoid_nonnegative@1."""
    ln10 = math.log(10.0)
    c0_mM = 1000.0
    t_K = 310.0
    v_cell, v_bath = 1.0, 1e6
    area, cap = 5e-10, 5e-12
    v_m0 = -0.060
    pk_b, pk_ha = 7.2, 7.0
    h_cell0 = c0_mM * 10.0 ** (-7.4)
    h_bath0 = c0_mM * 10.0 ** (-6.4)
    b_cell0 = 25.0
    kb = c0_mM * 10.0 ** (-pk_b)
    h_eq0 = h_cell0 + b_cell0 * h_cell0 / (h_cell0 + kb)
    cell_conc = dict(
        Na=10.0, K=140.0, Cl=20.0, H=h_eq0, B=b_cell0, S=1.0, P_prod=0.8, HA=2.0, A=2.0
    )
    bath_conc = dict(
        Na=145.0, K=5.0, Cl=150.0, H=h_bath0, B=1e-9, S=5.0, P_prod=0.5, HA=0.1, A=0.1
    )
    valences = dict(Na=1, K=1, Cl=-1, H=1, B=-1, S=0, P_prod=0, HA=0, A=-1)
    q_cell_fmol = cap * v_m0 / CHARGE_PER_FMOL
    fixed_cell = q_cell_fmol - sum(valences[s] * cell_conc[s] * v_cell for s in valences)
    fixed_bath = -sum(valences[s] * bath_conc[s] * v_bath for s in valences)
    species = [
        dict(id="Na", valence=1, standard_mu_RT=0.0),
        dict(id="K", valence=1, standard_mu_RT=0.0),
        dict(id="Cl", valence=-1, standard_mu_RT=0.0),
        dict(id="H", valence=1, standard_mu_RT=0.0),
        dict(id="B", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-pk_b * ln10),
        dict(id="S", valence=0, standard_mu_RT=0.0),
        dict(id="P_prod", valence=0, standard_mu_RT=-0.5),
        dict(id="HA", valence=0, standard_mu_RT=-pk_ha * ln10),
        dict(id="A", valence=-1, standard_mu_RT=0.0),
    ]
    perm = {s: 0.0 for s in valences}
    perm["K"] = 5e-10
    # S permeates membrane_0 via cells.kind.passive_routes@1 (P*A/V = 0.05/s <= 1.0/s, FR-77),
    # keeping membrane.permeability_m_per_s["S"] = 0 for cells.operator.local_species_reactions@1.
    raw = {
        "schema_version": 1,
        "model": {
            "id": "cells.model.resolved_pump_tissue@3",
            "temperature_K": t_K,
            "standard_concentration_mM": c0_mM,
            "species": species,
            "cells": [
                {
                    "id": "cell_0",
                    "volume_pL": v_cell,
                    "initial_amount_fmol": {s: cell_conc[s] * v_cell for s in valences},
                    "fixed_charge_equivalent_fmol": fixed_cell,
                    "initial_charge_C": cap * v_m0,
                }
            ],
            "extracellular": [
                {
                    "id": "bath",
                    "volume_pL": v_bath,
                    "initial_amount_fmol": {s: bath_conc[s] * v_bath for s in valences},
                    "fixed_charge_equivalent_fmol": fixed_bath,
                    "initial_charge_C": 0.0,
                    "reservoir": True,
                    "boundary_potential_V": 0.0,
                }
            ],
            "closure": {
                "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
                "gauge_reference": None,
            },
            "membranes": [
                {
                    "id": "membrane_0",
                    "inside": "cell_0",
                    "outside": "bath",
                    "area_m2": area,
                    "capacitance_F": cap,
                    "permeability_m_per_s": perm,
                    "law": "cells.route.constant_field@1",
                    "pump": None,
                    "calcium_pump": None,
                }
            ],
            "channels": [],
            "junctions": [],
            "faces": [],
            "heat_bookings": {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING},
            passive_routes.MODEL_KEY: [
                {
                    "id": "s_perm",
                    "patch": "membrane_0",
                    "law": "cells.route.passive_neutral_permeation@1",
                    "species": "S",
                    "permeability_m_per_s": 1e-7,
                }
            ],
            proton_buffer.MODEL_KEY: [
                {
                    "read_id": "cells.kind.rapid_proton_buffer@1",
                    "proton_row": "H",
                    "buffers": {"cell_0": ["B"]},
                    "k_on_per_mM_s": {"B": 1e7},
                }
            ],
            transporter.MODEL_KEY: {
                "populations": [
                    {
                        "id": "m0",
                        "host": "membrane_0",
                        "law": ion_rotary_serial.DECLARED_ID,
                        "orientation": {"N": "a"},
                        "capacity_fmol_s": 1e-5,
                        "roles": {"ion": "H"},
                        "parameters": {
                            "steps_per_turn": 10,
                            "intermediate_energy_kT": 1.5,
                            "inhibition_k_mM": 1e-3,
                        },
                        "held_rows": [],
                        "one_way": True,
                    }
                ],
                "rotors": [
                    {
                        "id": "r0",
                        "host": "membrane_0",
                        "count": 100,
                        "drag": {"value": 0.05, "per": "rad_per_s"},
                        "turned_by": "m0",
                        "external_source": "load",
                    }
                ],
            },
        },
        "experiment": {
            "end_time": end,
            "observation_times": [0.0, 0.004, 0.008, end],
            "membrane_controls": [
                {"membrane_id": "membrane_0", "schedule": [{"time": 0.0, "availability": 1.0}]}
            ],
            "channel_controls": [],
            "pump_controls": [],
            "calcium_pump_controls": [],
            "junction_controls": [],
            "transporter_controls": [
                {"transporter_id": "m0", "schedule": [{"time": 0.0, "availability": 1.0}]}
            ],
            transporter.ROTOR_SCHEDULE_KEY: [
                {"rotor_id": "r0", "torque": [{"time": 0.0, "torque_pN_nm": -0.3}]}
            ],
        },
        "execution": {
            "backend": "cpu",
            "solver": fx.IMEX,
            "field_solver": "cells.solver.capacitive_reduction_gauged_damped_newton@2",
            "precision": "float64",
            "dt": dt,
            "max_steps": int(round(end / dt)) + 4,
            "capacity": 1,
            "extracellular_capacity": 1,
            "membrane_capacity": 1,
            "edge_capacity": 0,
            "face_capacity": 0,
            "channel_capacity": 0,
            "max_trace_bytes": 1 << 28,
            "jit": True,
            "material_balance_atol_fmol": dict.fromkeys(valences, 1e-10),
        },
    }
    raw = cs.frozen_definition(raw)
    listed = [
        dict(id="S", moieties={"S": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
        dict(id="P_prod", moieties={"S": 1}, standard_mu_RT=-0.5, catalogue=None, evidence=None),
        dict(id="H", moieties={"H": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
        dict(id="HA", moieties={"H": 1, "A": 1}, standard_mu_RT=-pk_ha * ln10, catalogue=None, evidence=None),
        dict(id="A", moieties={"A": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
    ]
    rxs = [
        dict(
            id="sub_iso", sites={"cells": ["cell_0"]}, reactants={"S": 1}, products={"P_prod": 1},
            law=sr.PASSIVE_LAW, forward_rate_per_s=5.0, factors=[],
        ),
        dict(
            id="acid_eq", sites={"cells": ["cell_0"]}, reactants={"HA": 1}, products={"H": 1, "A": 1},
            law=sr.PASSIVE_LAW, forward_rate_per_s=2.0, factors=[],
        ),
    ]
    raw = rfx.with_reactions(
        raw, listed, rxs, [("sub_iso", None, [(0.0, 1.0)]), ("acid_eq", None, [(0.0, 1.0)])], c0=c0_mM
    )
    events = [(0.004, ["bath"], {"sub": -4.5}), (0.008, ["bath"], {"sub": -3.0})]
    return bfx.with_bath_schedule(raw, ["bath"], {"sub": {"S": 1}}, events)


def _world1a_reference(end=0.012, sub_dt=2e-5):
    """Independent fine-step RK4 reference for World 1, Arm 1a."""
    ln10 = math.log(10.0)
    c0_mM, t_K = 1000.0, 310.0
    v_bath = 1e6
    area, cap = 5e-10, 5e-12
    pk_b, pk_ha = 7.2, 7.0
    kb = c0_mM * 10.0 ** (-pk_b)
    h_cell0 = c0_mM * 10.0 ** (-7.4)
    h_bath0 = c0_mM * 10.0 ** (-6.4)
    b_cell = 25.0
    h_eq0 = h_cell0 + b_cell * h_cell0 / (h_cell0 + kb)
    v_m0 = -0.060
    # State vector: [K, H_eq, S, P_prod, HA, A, theta, W_res, W_ext, Q_drag, Q_cyc]
    y = np.array([140.0, h_eq0, 1.0, 0.8, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    q0_cell = cap * v_m0
    kbt = rotor_law.kbt_pn_nm(t_K)
    theta_step = 2.0 * math.pi / 10.0
    n_rot = 100.0
    scale = rotor_law.N_PER_FMOL / n_rot
    tau_x = -0.3
    w0 = -theta_step * tau_x / kbt
    r_drag = theta_step * theta_step * 0.05 / kbt
    dmu_sub, dmu_ha = -0.5, pk_ha * ln10

    def free_h(h_eq):
        bq = kb + b_cell - h_eq
        return 2.0 * kb * h_eq / (bq + math.sqrt(bq * bq + 4.0 * kb * h_eq))

    def rhs(state, s_bath):
        n_k, h_eq, n_s, n_p, n_ha, n_a = state[:6]
        h_free = free_h(h_eq)
        v_m = (q0_cell + CHARGE_PER_FMOL * ((n_k - 140.0) + (h_eq - h_eq0) - (n_a - 2.0))) / cap
        j_k, _ = _ghk_outward(n_k, 5.0, v_m, 1, 5e-10, area, t_K)
        j_s, _ = _ghk_outward(n_s, s_bath, v_m, 0, 1e-7, area, t_K)
        # Proton rotor: P = bath, N = cell, z = +1, q = -1
        psi = F * v_m / (R * t_K)
        x = math.log(h_free / h_bath0) + psi
        k_rot = scale * 1e-5 / (1.0 + h_free / 1e-3)
        j_rot, w = _solve_scalar_serial(k_rot, x, w0, r_drag, 1.5, 0.5)
        j_m = j_rot / scale  # fmol/s into cell_0
        omega = theta_step * j_rot
        # Passive reactions in cell_0 (V = 1.0 pL)
        j_sub = 5.0 * (n_s - n_p * math.exp(dmu_sub))
        j_acid = 2.0 * (n_ha - (h_free * n_a / c0_mM) * math.exp(dmu_ha))
        # Reservoir supply rates (leaving bath -> positive supply)
        ds_k = -j_k
        ds_s = -j_s
        ds_h = j_m
        dw_res = 1e-3 * R * t_K * (
            math.log(5.0) * ds_k + math.log(s_bath) * ds_s + math.log(h_bath0) * ds_h
        )
        dw_ext = 1e-9 * n_rot * tau_x * omega
        dq_drag = 1e-9 * n_rot * 0.05 * omega * omega
        dq_cyc = -1e-3 * R * t_K * j_m * (x + w)
        return np.array([
            -j_k,
            j_m + j_acid,
            -j_s - j_sub,
            j_sub,
            -j_acid,
            j_acid,
            omega,
            dw_res,
            dw_ext,
            dq_drag,
            dq_cyc,
        ])

    segments = ((0.0, 0.004, 5.0), (0.004, 0.008, 0.5), (0.008, end, 2.0))
    for t0, t1, s_bath in segments:
        n_sub = int(round((t1 - t0) / sub_dt))
        h = (t1 - t0) / n_sub
        for _ in range(n_sub):
            k1 = rhs(y, s_bath)
            k2 = rhs(y + 0.5 * h * k1, s_bath)
            k3 = rhs(y + 0.5 * h * k2, s_bath)
            k4 = rhs(y + h * k3, s_bath)
            y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    # Ideal-mixing bath reset work across 5 -> 0.5 -> 2 mM telescopes to F(2 mM) - F(5 mM).
    dose_fe = (
        _ideal_free_energy_pJ([2.0 * v_bath], v_bath, t_K)
        - _ideal_free_energy_pJ([5.0 * v_bath], v_bath, t_K)
    )
    return dict(
        K=y[0], H=y[1], S=y[2], P_prod=y[3], HA=y[4], A=y[5],
        theta=y[6], W_res=y[7], W_ext=y[8], Q_drag=y[9], Q_cyc=y[10], dose_fe=dose_fe,
    )


def _world1b_ion_bath_coupled_rotors(dt=1e-3, end=0.012):
    """World 1, Arm 1b: ion bath switch (K 5 -> 15 mM, Na 145 -> 135 mM at t = 4 ms) driving two
    FR-78 SPD-coupled K-driven rotors (ion_rotary_step@1 + ion_rotary_serial@1) with trapezoid
    heat."""
    raw = bfx.ion_world(
        dt=dt, end=end, step_mM=10.0, event_s=0.004, wall_k_m_s=5e-10
    )
    raw["experiment"]["observation_times"] = [0.0, 0.004, 0.008, end]
    r_diag, r_off = 0.08, 0.03
    m = raw["model"]
    patch_id = m["membranes"][0]["id"]
    m["heat_bookings"] = {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING}
    m[transporter.MODEL_KEY] = {
        "populations": [
            {
                "id": "m0",
                "host": patch_id,
                "law": ion_rotary_step.DECLARED_ID,
                "orientation": {"N": "a"},
                "capacity_fmol_s": 5e-6,
                "roles": {"ion": "K"},
                "parameters": {"steps_per_turn": 8, "load_share": 0.4, "voltage_share": 0.5},
                "held_rows": [],
                "one_way": True,
            },
            {
                "id": "m1",
                "host": patch_id,
                "law": ion_rotary_serial.DECLARED_ID,
                "orientation": {"N": "a"},
                "capacity_fmol_s": 1e-5,
                "roles": {"ion": "K"},
                "parameters": {
                    "steps_per_turn": 10,
                    "intermediate_energy_kT": 1.0,
                    "inhibition_k_mM": 200.0,
                },
                "held_rows": [],
                "one_way": True,
            },
        ],
        "rotors": [
            {
                "id": "r0",
                "host": patch_id,
                "count": 100,
                "drag": {"value": r_diag, "per": "rad_per_s"},
                "turned_by": "m0",
                "external_source": "load",
            },
            {
                "id": "r1",
                "host": patch_id,
                "count": 100,
                "drag": {"value": r_diag, "per": "rad_per_s"},
                "turned_by": "m1",
                "external_source": "load",
            },
        ],
        transporter.ROTOR_COUPLINGS_KEY: [
            {
                "id": "pair",
                "rotors": ["r0", "r1"],
                "resistance": {
                    "per": "rad_per_s",
                    "matrix": [[r_diag, r_off], [r_off, r_diag]],
                },
            }
        ],
    }
    raw["experiment"]["transporter_controls"] = [
        {"transporter_id": "m0", "schedule": [{"time": 0.0, "availability": 1.0}]},
        {"transporter_id": "m1", "schedule": [{"time": 0.0, "availability": 1.0}]},
    ]
    raw["experiment"][transporter.ROTOR_SCHEDULE_KEY] = [
        {"rotor_id": "r0", "torque": [{"time": 0.0, "torque_pN_nm": 0.4}]},
        {"rotor_id": "r1", "torque": [{"time": 0.0, "torque_pN_nm": -0.2}]},
    ]
    return raw


def _world1b_reference(spec, end=0.012, sub_dt=2e-5):
    """Independent fine-step RK4 reference for World 1, Arm 1b."""
    m = spec.model
    t_K = m.temperature_K
    ids = list(m.species_ids)
    ik = ids.index("K")
    cell = m.cells[0]
    bath = m.extracellular[0]
    patch = m.membranes[0]
    v_cell, v_bath = cell.volume_pL, bath.volume_pL
    area, cap = patch.area_m2, patch.capacitance_F
    p_k = patch.permeability_m_per_s[ik]
    n_k0 = cell.initial_amount_fmol[ik]
    specs = (
        dict(c=8, lam=0.4, zeta=0.5, k=5e-6),
        dict(c=10, e_kt=1.0, ki=200.0, k=1e-5),
    )
    r_mat = np.array([[0.08, 0.03], [0.03, 0.08]], dtype=float)
    torques = np.array([0.4, -0.2], dtype=float)
    n_rot = 100.0
    scale = rotor_law.N_PER_FMOL / n_rot
    # [n_K, theta0, theta1, W_res, W_ext0, W_ext1, Q_drag_total, Q_cyc0, Q_cyc1]
    y = np.array([n_k0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)

    def rhs(state, k_bath):
        n_k = state[0]
        v_m = (cell.initial_charge_C + CHARGE_PER_FMOL * (n_k - n_k0)) / cap
        j_pass, _ = _ghk_outward(n_k / v_cell, k_bath, v_m, 1, p_k, area, t_K)
        j_rot, w, omega, x = _solve_coupled_2x2(
            k_bath, n_k / v_cell, v_m, t_K, specs, r_mat, torques, n_rot
        )
        j_fmol = j_rot / scale
        ds_k = float(np.sum(j_fmol)) - j_pass
        dw_res = 1e-3 * R * t_K * math.log(k_bath) * ds_k
        dw_ext = 1e-9 * n_rot * torques * omega
        dq_drag = 1e-9 * n_rot * float(omega @ r_mat @ omega)
        dq_cyc = -1e-3 * R * t_K * j_fmol * (x + w)
        return np.array([
            ds_k, omega[0], omega[1], dw_res, dw_ext[0], dw_ext[1], dq_drag, dq_cyc[0], dq_cyc[1]
        ])

    for t0, t1, k_bath in ((0.0, 0.004, 5.0), (0.004, end, 15.0)):
        n_sub = int(round((t1 - t0) / sub_dt))
        h = (t1 - t0) / n_sub
        for _ in range(n_sub):
            k1 = rhs(y, k_bath)
            k2 = rhs(y + 0.5 * h * k1, k_bath)
            k3 = rhs(y + 0.5 * h * k2, k_bath)
            k4 = rhs(y + h * k3, k_bath)
            y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    old_n = [5.0 * v_bath, 145.0 * v_bath]
    new_n = [15.0 * v_bath, 135.0 * v_bath]
    dose_fe = (
        _ideal_free_energy_pJ(new_n, v_bath, t_K) - _ideal_free_energy_pJ(old_n, v_bath, t_K)
    )
    return dict(
        K=y[0], theta=y[1:3], W_res=y[3], W_ext=y[4:6], Q_drag=y[6], Q_cyc=y[7:9], dose_fe=dose_fe
    )


def test_scheduled_bath_switch_composes_with_rotors_buffer_reactions_and_trapezoid_heat():
    """FR-81 World 1 (Arm 1a & Arm 1b): cells.operator.scheduled_bath_composition@1 composes with
    uncoupled and FR-78 coupled rotors, rapid proton buffers, passive closed reactions, and
    trapezoid heat, matching independent fine-step ODE references, converging at dt/2, closing
    every ledger on device and host (and X2), and restarting bit for bit across bath switches."""
    # --- Arm 1a: neutral bath switch (5 -> 0.5 -> 2 mM) + buffer + passive rxns + serial rotor ---
    spec_1a = parse_spec(_world1a_neutral_bath_buffer_rxn_rotor(dt=1e-3, end=0.012))
    whole_1a, rows_1a, res_1a = device_run(spec_1a)
    diag_1a = _host_checks_dt(spec_1a, rows_1a, 1e-3)
    assert diag_1a["max_rotor_energy_error_pJ"] <= 1e-18
    assert diag_1a["max_rotor_turns_error_rad"] <= 1e-10
    assert diag_1a["max_bath_neutrality_error_C"] == 0.0

    # dt/2 run + convergence against independent fine-step ODE reference.
    spec_1a_half = parse_spec(_world1a_neutral_bath_buffer_rxn_rotor(dt=5e-4, end=0.012))
    res_1a_half = run_spec(spec_1a_half)
    ref_1a = _world1a_reference(end=0.012)
    f1 = res_1a.final.state
    f2 = res_1a_half.final.state
    ids_1a = list(spec_1a.model.species_ids)
    _, p1a = get_model(spec_1a.model).initial_values(spec_1a)
    ib = [o.id for o in spec_1a.model.extracellular].index("bath")
    is_ = ids_1a.index("S")
    assert float(np.asarray(f1.bath_held_amount_fmol)[is_, ib]) == pytest.approx(2.0 * 1e6, rel=1e-15)
    assert float(np.asarray(f1.bath_dose_free_energy_pJ)[ib]) == pytest.approx(
        ref_1a["dose_fe"], rel=1e-12
    )
    for label, got1, got2, want in (
        ("W_res", float(f1.reservoir_work_pJ[ib]), float(f2.reservoir_work_pJ[ib]), ref_1a["W_res"]),
        ("W_ext", float(f1.rotor_external_work_pJ[0]), float(f2.rotor_external_work_pJ[0]), ref_1a["W_ext"]),
        ("Q_drag", float(f1.rotor_dissipated_energy_pJ[0]), float(f2.rotor_dissipated_energy_pJ[0]), ref_1a["Q_drag"]),
        ("Q_cyc", float(f1.cycle_dissipated_energy_pJ[0]), float(f2.cycle_dissipated_energy_pJ[0]), ref_1a["Q_cyc"]),
        ("theta", float(f1.rotor_angle_rad[0]), float(f2.rotor_angle_rad[0]), ref_1a["theta"]),
    ):
        assert want != 0.0, label
        err1, err2 = abs(got1 - want), abs(got2 - want)
        assert err1 <= 5e-4 * abs(want), (label, got1, want)
        assert err2 < err1, (label, err1, err2)

    # Bitwise checkpoint restart at t = 0.004 s (exact first bath switch, spanning the second at 8 ms).
    at_switch = next(w.final for w in whole_1a if w.final.time == 0.004)
    restarted_1a = run_spec(spec_1a, at_switch)
    assert same_state(f1, restarted_1a.final.state)

    # Step-doubled X2 passes cleanly across both bath switches on Arm 1a.
    raw_1a_x2 = _with_x2(_world1a_neutral_bath_buffer_rxn_rotor(dt=1e-3, end=0.012))
    res_1a_x2 = run_spec(parse_spec(raw_1a_x2))
    assert res_1a_x2.final.energy_check.counted_q.size > 0
    assert same_state(f1, res_1a_x2.final.state)

    # --- Arm 1b: KCl/NaCl bath switch directly driving FR-78 coupled rotors ---
    spec_1b = parse_spec(_world1b_ion_bath_coupled_rotors(dt=1e-3, end=0.012))
    whole_1b, rows_1b, res_1b = device_run(spec_1b)
    diag_1b = _host_checks_dt(spec_1b, rows_1b, 1e-3)
    assert diag_1b["max_rotor_energy_error_pJ"] <= 1e-18
    assert diag_1b["max_rotor_turns_error_rad"] <= 1e-10
    assert diag_1b["max_bath_neutrality_error_C"] <= 1e-24

    spec_1b_half = parse_spec(_world1b_ion_bath_coupled_rotors(dt=5e-4, end=0.012))
    res_1b_half = run_spec(spec_1b_half)
    ref_1b = _world1b_reference(spec_1b, end=0.012)
    g1, g2 = res_1b.final.state, res_1b_half.final.state
    ib_1b = [o.id for o in spec_1b.model.extracellular].index("bath")
    assert float(np.asarray(g1.bath_dose_free_energy_pJ)[ib_1b]) == pytest.approx(
        ref_1b["dose_fe"], rel=1e-12
    )
    for label, got1, got2, want in (
        ("W_res", float(g1.reservoir_work_pJ[ib_1b]), float(g2.reservoir_work_pJ[ib_1b]), ref_1b["W_res"]),
        ("W_ext0", float(g1.rotor_external_work_pJ[0]), float(g2.rotor_external_work_pJ[0]), ref_1b["W_ext"][0]),
        ("W_ext1", float(g1.rotor_external_work_pJ[1]), float(g2.rotor_external_work_pJ[1]), ref_1b["W_ext"][1]),
        ("Q_drag", float(np.sum(g1.rotor_dissipated_energy_pJ)), float(np.sum(g2.rotor_dissipated_energy_pJ)), ref_1b["Q_drag"]),
        ("Q_cyc0", float(g1.cycle_dissipated_energy_pJ[0]), float(g2.cycle_dissipated_energy_pJ[0]), ref_1b["Q_cyc"][0]),
        ("Q_cyc1", float(g1.cycle_dissipated_energy_pJ[1]), float(g2.cycle_dissipated_energy_pJ[1]), ref_1b["Q_cyc"][1]),
        ("theta0", float(g1.rotor_angle_rad[0]), float(g2.rotor_angle_rad[0]), ref_1b["theta"][0]),
        ("theta1", float(g1.rotor_angle_rad[1]), float(g2.rotor_angle_rad[1]), ref_1b["theta"][1]),
    ):
        assert want != 0.0, label
        err1, err2 = abs(got1 - want), abs(got2 - want)
        assert err1 <= 2e-3 * abs(want), (label, got1, want)
        assert err2 < err1, (label, err1, err2)

    # Control: dropping bath_schedule's reconciliation term K fails @3's reservoir_work after 4 ms.
    model_1b = get_model(spec_1b.model)
    _, p1b = model_1b.initial_values(spec_1b)
    tol_1b = np.asarray(spec_1b.execution.material_balance_atol_fmol)
    rw_idx = list(model_1b.inner.LEDGERS).index("reservoir_work")
    for t_row in (0.004, 0.005, 0.012):
        row = rows_1b[t_row]
        step_k = int(round(t_row / 1e-3))
        _, bounds = model_1b.ledger_limits(
            row, p1b, tol_1b, ENERGY_RTOL[fx.IMEX], steps=step_k, magnitudes=model_1b.magnitudes(row, p1b)
        )
        own = model_1b.inner.balances(model_1b.inner.inner_state(row), model_1b.inner.inner_layout(p1b))
        exceeds = abs(float(own["reservoir_work"][ib_1b])) > float(np.asarray(bounds[rw_idx])[ib_1b])
        assert exceeds == (t_row > 0.004), t_row

    # Bitwise checkpoint restart across the t = 4 ms ion bath switch.
    at_4ms = next(w.final for w in whole_1b if w.final.time == 0.004)
    restarted_1b = run_spec(spec_1b, at_4ms)
    assert same_state(g1, restarted_1b.final.state)


# ------------------------------------------------------------------ FR-81: liquid routing + rotors


def _world2_liquid_routing_and_rotor(dt=1e-3, end=0.012):
    """World 2: two finite extracellular nodes (ecs_0 2.0 pL, ecs_1 1.5 pL) linked by a single
    neutral diffusive face (S), with cells.operator.liquid_routing@1 running continuous flow
    (I -> ecs_0 -> C) and a partial wash event at t = 4 ms under
    cells.heat.exact_free_energy_heat@1 on faces, beside cell_0 with an active K-driven
    cells.cycle.ion_rotary_serial@1 rotor and cells.heat.trapezoid_nonnegative@1."""
    t_K = 310.0
    v_cell, v0, v1 = 1.0, 2.0, 1.5
    area_m, cap_m = 5e-10, 5e-12
    v_m0 = -0.055
    valences = dict(Na=1, K=1, Cl=-1, S=0)
    cell_c = dict(Na=10.0, K=140.0, Cl=20.0, S=1.0)
    e0_c = dict(Na=145.0, K=5.0, Cl=150.0, S=2.0)
    e1_c = dict(Na=145.0, K=5.0, Cl=150.0, S=0.5)
    q_cell_fmol = cap_m * v_m0 / CHARGE_PER_FMOL
    fixed_cell = q_cell_fmol - sum(valences[s] * cell_c[s] * v_cell for s in valences)
    fixed_e0 = -q_cell_fmol - sum(valences[s] * e0_c[s] * v0 for s in valences)
    fixed_e1 = -sum(valences[s] * e1_c[s] * v1 for s in valences)
    species = [
        dict(id="Na", valence=1, standard_mu_RT=0.0),
        dict(id="K", valence=1, standard_mu_RT=0.0),
        dict(id="Cl", valence=-1, standard_mu_RT=0.0),
        dict(id="S", valence=0, standard_mu_RT=0.0),
    ]
    perm_m0 = dict(Na=0.0, K=5e-10, Cl=0.0, S=0.0)
    perm_inert = dict(Na=0.0, K=0.0, Cl=0.0, S=0.0)
    raw = {
        "schema_version": 1,
        "model": {
            "id": "cells.model.resolved_pump_tissue@3",
            "temperature_K": t_K,
            "standard_concentration_mM": 1000.0,
            "species": species,
            "cells": [
                {
                    "id": "cell_0",
                    "volume_pL": v_cell,
                    "initial_amount_fmol": {s: cell_c[s] * v_cell for s in valences},
                    "fixed_charge_equivalent_fmol": fixed_cell,
                    "initial_charge_C": cap_m * v_m0,
                }
            ],
            "extracellular": [
                {
                    "id": "ecs_0",
                    "volume_pL": v0,
                    "initial_amount_fmol": {s: e0_c[s] * v0 for s in valences},
                    "fixed_charge_equivalent_fmol": fixed_e0,
                    "initial_charge_C": -cap_m * v_m0,
                    "reservoir": False,
                    "boundary_potential_V": 0.0,
                },
                {
                    "id": "ecs_1",
                    "volume_pL": v1,
                    "initial_amount_fmol": {s: e1_c[s] * v1 for s in valences},
                    "fixed_charge_equivalent_fmol": fixed_e1,
                    "initial_charge_C": 0.0,
                    "reservoir": False,
                    "boundary_potential_V": 0.0,
                },
            ],
            "closure": {
                "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
                "gauge_reference": "ecs_0",
            },
            "membranes": [
                {
                    "id": "membrane_0",
                    "inside": "cell_0",
                    "outside": "ecs_0",
                    "area_m2": area_m,
                    "capacitance_F": cap_m,
                    "permeability_m_per_s": perm_m0,
                    "law": "cells.route.constant_field@1",
                    "pump": None,
                    "calcium_pump": None,
                },
                {
                    "id": "contact_1",
                    "inside": "cell_0",
                    "outside": "ecs_1",
                    "area_m2": area_m,
                    "capacitance_F": cap_m,
                    "permeability_m_per_s": perm_inert,
                    "law": "cells.route.constant_field@1",
                    "pump": None,
                    "calcium_pump": None,
                },
            ],
            "channels": [],
            "junctions": [],
            "faces": [
                {
                    "id": "face_0",
                    "sender": "ecs_0",
                    "receiver": "ecs_1",
                    "area_m2": 1e-9,
                    "length_m": 1e-5,
                    "diffusivity_m2_per_s": dict(Na=0.0, K=0.0, Cl=0.0, S=1e-10),
                    "law": "cells.route.logmean_electrodiffusion@1",
                }
            ],
            "heat_bookings": {
                "faces": "cells.heat.exact_free_energy_heat@1",
                transporter.KIND_ID: transporter.TRAPEZOID_BOOKING,
            },
            transporter.MODEL_KEY: {
                "populations": [
                    {
                        "id": "m0",
                        "host": "membrane_0",
                        "law": ion_rotary_serial.DECLARED_ID,
                        "orientation": {"N": "a"},
                        "capacity_fmol_s": 8e-6,
                        "roles": {"ion": "K"},
                        "parameters": {
                            "steps_per_turn": 10,
                            "intermediate_energy_kT": 1.0,
                            "inhibition_k_mM": 200.0,
                        },
                        "held_rows": [],
                        "one_way": True,
                    }
                ],
                "rotors": [
                    {
                        "id": "r0",
                        "host": "membrane_0",
                        "count": 100,
                        "drag": {"value": 0.05, "per": "rad_per_s"},
                        "turned_by": "m0",
                        "external_source": "load",
                    }
                ],
            },
        },
        "experiment": {
            "end_time": end,
            "observation_times": [0.0, 0.004, 0.008, end],
            "membrane_controls": [
                {"membrane_id": "membrane_0", "schedule": [{"time": 0.0, "availability": 1.0}]},
                {"membrane_id": "contact_1", "schedule": [{"time": 0.0, "availability": 1.0}]},
            ],
            "channel_controls": [],
            "pump_controls": [],
            "calcium_pump_controls": [],
            "junction_controls": [],
            "transporter_controls": [
                {"transporter_id": "m0", "schedule": [{"time": 0.0, "availability": 1.0}]}
            ],
            transporter.ROTOR_SCHEDULE_KEY: [
                {"rotor_id": "r0", "torque": [{"time": 0.0, "torque_pN_nm": 0.3}]}
            ],
        },
        "execution": {
            "backend": "cpu",
            "solver": fx.IMEX,
            "field_solver": "cells.solver.capacitive_reduction_gauged_damped_newton@2",
            "precision": "float64",
            "dt": dt,
            "max_steps": int(round(end / dt)) + 4,
            "capacity": 1,
            "extracellular_capacity": 2,
            "membrane_capacity": 2,
            "edge_capacity": 0,
            "face_capacity": 1,
            "channel_capacity": 0,
            "max_trace_bytes": 1 << 28,
            "jit": True,
            "material_balance_atol_fmol": dict.fromkeys(valences, 1e-10),
        },
    }
    raw = cs.frozen_definition(raw)
    return tlr.routed(
        raw,
        nodes=("ecs_0",),
        inlets=("I",),
        sinks=(),
        collectors=("C",),
        links=(("I", "ecs_0"), ("ecs_0", "C")),
        flows={("I", "ecs_0"): 20.0, ("ecs_0", "C"): 20.0},
        events=[
            (0.004, (("ecs_0", "C", {"fraction": 0.4}), ("I", "ecs_0", {"volume_pL": 0.8}))),
        ],
        inlet_mM={("I", "S"): 0.2},
    )


def _world2_reference(end=0.012, sub_dt=2e-5):
    """Independent fine-step RK4 reference for World 2 (advection + face diffusion + wash + rotor)."""
    t_K = 310.0
    v_cell, v0, v1 = 1.0, 2.0, 1.5
    area_m, cap_m = 5e-10, 5e-12
    v_m0 = -0.055
    kappa_s = 1e15 * 1e-10 * 1e-9 / 1e-5  # 10.0 pL/s
    q_flow = 20.0  # pL/s
    c_in = 0.2  # mM
    kbt = rotor_law.kbt_pn_nm(t_K)
    theta_step = 2.0 * math.pi / 10.0
    n_rot = 100.0
    scale = rotor_law.N_PER_FMOL / n_rot
    tau_x = 0.3
    w0 = -theta_step * tau_x / kbt
    r_drag = theta_step * theta_step * 0.05 / kbt
    # [n_S0, n_S1, n_SC, V_C, n_K_cell, n_K_0, theta, Q_mix, Q_face, W_ext, Q_drag, Q_cyc]
    y = np.array([4.0, 0.75, 0.0, 0.0, 140.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)

    def rhs(state):
        ns0, ns1, _, _, nk_c, nk_0 = state[:6]
        c0, c1 = ns0 / v0, ns1 / v1
        j_face = kappa_s * (c0 - c1)
        q_face = 1e-3 * R * t_K * j_face * math.log(c0 / c1)
        q_mix = 1e-3 * R * t_K * q_flow * (c_in * math.log(c_in / c0) - (c_in - c0))
        v_m = (cap_m * v_m0 + CHARGE_PER_FMOL * (nk_c - 140.0)) / cap_m
        ck_c, ck_0 = nk_c / v_cell, nk_0 / v0
        j_pass, _ = _ghk_outward(ck_c, ck_0, v_m, 1, 5e-10, area_m, t_K)
        psi = F * v_m / (R * t_K)
        x = math.log(ck_c / ck_0) + psi
        k_rot = scale * 8e-6 / (1.0 + ck_c / 200.0)
        j_rot, w = _solve_scalar_serial(k_rot, x, w0, r_drag, 1.0, 0.5)
        j_m = j_rot / scale
        omega = theta_step * j_rot
        dn_k = j_m - j_pass
        dw_ext = 1e-9 * n_rot * tau_x * omega
        dq_drag = 1e-9 * n_rot * 0.05 * omega * omega
        dq_cyc = -1e-3 * R * t_K * j_m * (x + w)
        return np.array([
            q_flow * (c_in - c0) - j_face,
            j_face,
            q_flow * c0,
            q_flow,
            dn_k,
            -dn_k,
            omega,
            q_mix,
            q_face,
            dw_ext,
            dq_drag,
            dq_cyc,
        ])

    for idx, (t0, t1) in enumerate(((0.0, 0.004), (0.004, end))):
        if idx == 1:
            # Instantaneous partial wash at t = 4 ms: fraction f = 0.4 of ecs_0 -> C, 0.8 pL of I -> ecs_0.
            f = 0.4
            c_old = y[0] / v0
            c_new = (1.0 - f) * c_old + f * c_in
            y[2] += f * y[0]
            y[3] += f * v0
            y[0] = v0 * c_new
            y[7] += 1e-3 * R * t_K * v0 * (
                (1.0 - f) * c_old * math.log(c_old / c_new)
                + f * c_in * math.log(c_in / c_new)
            )
        n_sub = int(round((t1 - t0) / sub_dt))
        h = (t1 - t0) / n_sub
        for _ in range(n_sub):
            k1 = rhs(y)
            k2 = rhs(y + 0.5 * h * k1)
            k3 = rhs(y + 0.5 * h * k2)
            k4 = rhs(y + h * k3)
            y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return dict(
        S0=y[0], S1=y[1], SC=y[2], VC=y[3], K_cell=y[4], K_0=y[5],
        theta=y[6], Q_mix=y[7], Q_face=y[8], W_ext=y[9], Q_drag=y[10], Q_cyc=y[11],
    )


def test_liquid_routing_composes_with_active_rotor_and_conserves_mass_and_energy():
    """FR-81 World 2: cells.operator.liquid_routing@1 (advective flow + partial wash + neutral
    diffusive face under cells.heat.exact_free_energy_heat@1) composes with an active K-driven
    cells.cycle.ion_rotary_serial@1 rotor with cells.heat.trapezoid_nonnegative@1, preserving exact
    mass/ion conservation, host and device energy closure, independent ODE reference agreement,
    dt/2 convergence, and bitwise restart."""
    spec = parse_spec(_world2_liquid_routing_and_rotor(dt=1e-3, end=0.012))
    whole, rows, res = device_run(spec)
    diag = _host_checks_dt(spec, rows, 1e-3)
    assert diag["max_rotor_energy_error_pJ"] <= 1e-18
    assert diag["max_rotor_turns_error_rad"] <= 1e-10
    assert diag["max_routing_material_error_fmol"] <= 1e-12
    assert diag["max_routing_volume_error_pL"] <= 1e-12
    assert diag["max_routing_ions_error_fmol"] <= 1e-12

    # Exact mass conservation of neutral S and all ions across every accepted row.
    _, p = get_model(spec.model).initial_values(spec)
    ids = list(spec.model.species_ids)
    is_, ik = ids.index("S"), ids.index("K")
    outside_ids = [o.id for o in spec.model.extracellular]
    i0, i1 = outside_ids.index("ecs_0"), outside_ids.index("ecs_1")
    init_s = float(np.sum(p.amount_reference[is_]) + np.sum(p.extracellular_amount_reference[is_]))
    init_ions = np.sum(p.amount_reference, axis=1) + np.sum(p.extracellular_amount_reference, axis=1)
    for row in rows.values():
        cells = np.asarray(p.amount_reference) + np.asarray(row.amount_increment)
        out = np.asarray(p.extracellular_amount_reference) + np.asarray(
            row.extracellular_amount_increment
        )
        col_s = float(np.sum(row.routing_collector_fmol[is_]))
        sink_s = float(np.sum(row.routing_sink_fmol[is_]))
        sup_s = float(np.sum(row.routing_inlet_supplied_fmol[is_]))
        total_s = float(np.sum(cells[is_]) + np.sum(out[is_]) + col_s + sink_s)
        assert abs(total_s - (init_s + sup_s)) <= 1e-13
        for idx, z in enumerate(spec.model.valence):
            if z != 0:
                tot_z = float(np.sum(cells[idx]) + np.sum(out[idx]))
                assert abs(tot_z - float(init_ions[idx])) <= 1e-13
                assert float(np.sum(row.routing_collector_fmol[idx])) == 0.0

    # dt/2 convergence against independent fine-step ODE reference.
    spec_half = parse_spec(_world2_liquid_routing_and_rotor(dt=5e-4, end=0.012))
    res_half = run_spec(spec_half)
    ref = _world2_reference(end=0.012)
    f1, f2 = res.final.state, res_half.final.state
    s0_1 = float(p.extracellular_amount_reference[is_, i0] + f1.extracellular_amount_increment[is_, i0])
    s0_2 = float(p.extracellular_amount_reference[is_, i0] + f2.extracellular_amount_increment[is_, i0])
    s1_1 = float(p.extracellular_amount_reference[is_, i1] + f1.extracellular_amount_increment[is_, i1])
    s1_2 = float(p.extracellular_amount_reference[is_, i1] + f2.extracellular_amount_increment[is_, i1])
    for label, got1, got2, want in (
        ("S0", s0_1, s0_2, ref["S0"]),
        ("S1", s1_1, s1_2, ref["S1"]),
        ("SC", float(f1.routing_collector_fmol[is_, 0]), float(f2.routing_collector_fmol[is_, 0]), ref["SC"]),
        ("Q_mix", float(f1.routing_mixing_heat_pJ[i0]), float(f2.routing_mixing_heat_pJ[i0]), ref["Q_mix"]),
        ("Q_face", float(f1.face_dissipated_energy_pJ[0]), float(f2.face_dissipated_energy_pJ[0]), ref["Q_face"]),
        ("theta", float(f1.rotor_angle_rad[0]), float(f2.rotor_angle_rad[0]), ref["theta"]),
        ("W_ext", float(f1.rotor_external_work_pJ[0]), float(f2.rotor_external_work_pJ[0]), ref["W_ext"]),
        ("Q_drag", float(f1.rotor_dissipated_energy_pJ[0]), float(f2.rotor_dissipated_energy_pJ[0]), ref["Q_drag"]),
        ("Q_cyc", float(f1.cycle_dissipated_energy_pJ[0]), float(f2.cycle_dissipated_energy_pJ[0]), ref["Q_cyc"]),
    ):
        assert want != 0.0, label
        err1, err2 = abs(got1 - want), abs(got2 - want)
        assert err1 <= 3e-3 * abs(want), (label, got1, want)
        assert err2 < err1, (label, err1, err2)
    assert float(f1.routing_collector_volume_pL[0]) == pytest.approx(ref["VC"], rel=1e-12)
    k_moved = float(f1.amount_increment[ik, 0])
    assert abs(k_moved) > 0.0 and abs(float(f1.rotor_angle_rad[0])) > 0.0

    # Bitwise checkpoint restart across the t = 4 ms partial wash event.
    at_4ms = next(w.final for w in whole if w.final.time == 0.004)
    restarted = run_spec(spec, at_4ms)
    assert same_state(f1, restarted.final.state)


# ------------------------------------------------------------------ FR-81: fail-closed refusals


def test_rotor_exchange_composition_preserves_fail_closed_refusals():
    """FR-81 parse-only guard checks: unqualified operators stay refused beside rotors,
    out-of-range bath schedules stay refused beside rotors, preserved liquid_routing refusals stay
    intact beside rotors, and neutral stage-read rows at routed outside nodes are refused."""
    # 1. Unqualified operators remain refused by name beside declared rotors.
    from validation.tissue import pump_water_fixtures as water

    base_rotor = _world1a_neutral_bath_buffer_rxn_rotor(dt=1e-3, end=0.012)
    # Build a water-operator world with a declared rotor to isolate the rotor allow-list refusal.
    plain_inner = bfx.ion_world(dt=1e-3, end=0.012, step_mM=10.0, event_s=0.004, wall_k_m_s=5e-10)
    plain_inner["model"]["id"] = "cells.model.resolved_pump_tissue@3"
    plain_inner["model"].pop("inner_model", None)
    plain_inner["model"].pop("operators", None)
    plain_inner["experiment"].pop("bath_composition_events", None)
    plain_patch = plain_inner["model"]["membranes"][0]["id"]
    plain_inner["model"][transporter.MODEL_KEY] = {
        "populations": [],
        "rotors": [
            {
                "id": "r0",
                "host": plain_patch,
                "count": 1,
                "drag": {"value": 0.1, "per": "rad_per_s"},
                "turned_by": None,
                "external_source": "load",
            }
        ],
    }
    plain_inner["experiment"][transporter.ROTOR_SCHEDULE_KEY] = [
        {"rotor_id": "r0", "torque": [{"time": 0.0, "torque_pN_nm": 0.5}]}
    ]
    with_water = cs.frozen_definition(water.with_water(plain_inner))
    with pytest.raises(
        ConfigError,
        match="cells.operator.ideal_osmosis_linear_compliance_water@1 is refused beside the rotor",
    ):
        parse_spec(with_water)

    # 2. Out-of-range bath schedules remain refused beside rotors.
    bad_h_bath = copy.deepcopy(base_rotor)
    bad_h_bath["model"]["operators"][-1]["formula_units"]["HCl"] = {"H": 1, "Cl": 1}
    bad_h_bath["experiment"]["bath_composition_events"].append(
        dict(time=0.010, baths=["bath"], formula_units_mM={"HCl": 1e-4})
    )
    with pytest.raises(ConfigError, match="outside the measured region|no step of that kind"):
        parse_spec(bad_h_bath)

    bad_k_bath = _world1b_ion_bath_coupled_rotors(dt=1e-3, end=0.012)
    bad_k_bath["experiment"]["bath_composition_events"][0]["formula_units_mM"] = {
        "KCl": 60.0, "NaCl": -60.0
    }
    with pytest.raises(ConfigError, match="outside the measured region"):
        parse_spec(bad_k_bath)

    bad_fast_mem = copy.deepcopy(base_rotor)
    bad_fast_mem["model"][passive_routes.MODEL_KEY][0]["permeability_m_per_s"] = 5e-6  # P*A/V = 2.5/s > 1/s
    with pytest.raises(ConfigError, match="face-free neutral steps beyond"):
        parse_spec(bad_fast_mem)

    # 3. Preserved liquid_routing@1 refusals stay intact beside rotors.
    w2 = _world2_liquid_routing_and_rotor(dt=1e-3, end=0.012)
    # 3a. Charged species on routed face refused (FACE_FORM, events-only default face heat).
    bad_face = copy.deepcopy(w2)
    bad_face["model"]["heat_bookings"].pop("faces", None)
    bad_face["experiment"][liquid_routing.FLOWS_KEY] = []
    bad_face["model"]["faces"][0]["diffusivity_m2_per_s"]["K"] = 1e-10
    with pytest.raises(ConfigError, match="carries exactly one neutral species"):
        parse_spec(bad_face)
    # 3b. Reservoir (held bath) as a routed node is refused beside rotors.
    bad_res = copy.deepcopy(w2)
    bad_res["model"]["extracellular"][0]["reservoir"] = True
    bad_res["model"]["closure"]["gauge_reference"] = None
    with pytest.raises(ConfigError, match="held bath"):
        parse_spec(bad_res)
    # 3c. Neutral rotor moving S across a routed node's membrane surface refused (SURFACE).
    bad_surf = copy.deepcopy(w2)
    bad_surf["model"]["faces"] = []
    bad_surf["model"]["heat_bookings"].pop("faces", None)
    bad_surf["model"][transporter.MODEL_KEY]["populations"][0]["roles"] = {"ion": "S"}
    with pytest.raises(ConfigError, match="may cross node ecs_0's surface"):
        parse_spec(bad_surf)
    # 3c. Ion-driven rotor at a node joined by a node-to-node advective link refused (CHARGED_MOVER).
    bad_link = copy.deepcopy(w2)
    bad_link["model"]["faces"] = []
    bad_link["model"]["heat_bookings"].pop("faces", None)
    lr_op = bad_link["model"]["operators"][0]
    lr_op["nodes"] = ["ecs_0", "ecs_1"]
    lr_op["links"] = [
        {"from": "I", "to": "ecs_0"},
        {"from": "ecs_0", "to": "ecs_1"},
        {"from": "ecs_1", "to": "C"},
    ]
    bad_link["experiment"][liquid_routing.FLOWS_KEY] = [
        {"from": "I", "to": "ecs_0", "schedule": [{"time": 0.0, "rate_pL_per_s": 5.0}]},
        {"from": "ecs_0", "to": "ecs_1", "schedule": [{"time": 0.0, "rate_pL_per_s": 5.0}]},
        {"from": "ecs_1", "to": "C", "schedule": [{"time": 0.0, "rate_pL_per_s": 5.0}]},
    ]
    bad_link["experiment"][liquid_routing.EVENTS_KEY] = []
    with pytest.raises(ConfigError, match="no mover of a charged row acts there"):
        parse_spec(bad_link)
    # 3e. X2 remains refused beside liquid_routing@1 at binding (OPTION).
    with pytest.raises(ConfigError, match="execution.energy_check.*is refused beside"):
        initialise(parse_spec(_with_x2(w2)))
    # 3e. Neutral stage-read row at a routed outside node is refused, while charged-only buffering
    # (or cell-only buffering) is admitted.
    def _w2_buffered(binder_valence, buffered_node):
        ln10 = math.log(10.0)
        c0 = 1000.0
        h0 = c0 * 10.0 ** (-7.2)
        kb = c0 * 10.0 ** (-7.2)
        heq = h0 + 10.0 * h0 / (h0 + kb)
        r = copy.deepcopy(w2)
        r["model"]["standard_concentration_mM"] = c0
        r["model"]["species"] += [
            dict(id="H", valence=1, standard_mu_RT=0.0),
            dict(
                id="B",
                valence=binder_valence,
                standard_mu_RT=0.0,
                protonated_standard_mu_RT=-7.2 * ln10,
            ),
        ]
        for nd in (*r["model"]["cells"], *r["model"]["extracellular"]):
            v = nd["volume_pL"]
            h_c = heq if nd["id"] == buffered_node else h0
            b_c = 10.0 if nd["id"] == buffered_node else 1e-6
            nd["initial_amount_fmol"] |= dict(H=h_c * v, B=b_c * v)
            nd["fixed_charge_equivalent_fmol"] -= (h_c + binder_valence * b_c) * v
        for patch in r["model"]["membranes"]:
            patch["permeability_m_per_s"] |= dict(H=0.0, B=0.0)
        for face in r["model"]["faces"]:
            face["diffusivity_m2_per_s"] |= dict(H=0.0, B=0.0)
        r["execution"]["material_balance_atol_fmol"] |= dict(H=1e-10, B=1e-10)
        if binder_valence == 0:
            r["experiment"][liquid_routing.INLETS_KEY].append(
                dict(inlet="I", species="B", schedule=[dict(time=0.0, concentration_mM=1e-6)])
            )
        r["model"][proton_buffer.MODEL_KEY] = [
            dict(
                read_id="cells.kind.rapid_proton_buffer@1",
                proton_row="H",
                buffers={buffered_node: ["B"]},
                k_on_per_mM_s={"B": 1e7},
            )
        ]
        return r

    parse_spec(_w2_buffered(binder_valence=-1, buffered_node="cell_0"))
    parse_spec(_w2_buffered(binder_valence=-1, buffered_node="ecs_0"))
    with pytest.raises(
        ConfigError,
        match=r"species B is held by the stage read of cells.kind.rapid_proton_buffer@1 at ecs_0",
    ):
        parse_spec(_w2_buffered(binder_valence=0, buffered_node="ecs_0"))
