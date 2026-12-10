"""Tier-1 smoke test of cells.operator.scheduled_species_exchange@1 (secreted-species design §2.3).

The operator's half-step on a bound quiescent world of two cells and two finite nodes, in NumPy (no
compile): each rate law against its closed form at O(1) fractions (the saturable one against its
implicit closed form), first-order exports from one cell combined exactly and shared by rate, the
palindromic stages second order against the exact solution of a secretion-uptake pair, the booked
work against the exact free-energy change written out independently (Decimal, 50 digits: the NumPy
dG test of record per law), the host checks closing, the start state selected bitwise at zero rate,
the refusals of a supply shortfall and of a failed saturable solve, the definition refusals with
their messages, and a pool near depletion stored on its anchor's grid and refused below half a
spacing (the representation limit, the independent Lean project's finding of 20 November 2026).
"""

from decimal import Decimal, getcontext
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import expm

from cells.definitions.pump_composite_spec import control_values
from cells.definitions.specs import ConfigError, parse_spec
from cells.operators import species_exchange as exchange
from cells.registry.models import get_model
from validation.tissue import secreted_species_fixtures as fx

getcontext().prec = 50
R_SI = Decimal("6.02214076e23") * Decimal("1.380649e-23")  # N_A k_B, exact (SI 2019).
H = 0.5
ROUTES = [
    ("burst", "contact_0", "export", "flux"),  # cell_0 -> ecs_0
    ("secrete_a", "contact_0", "export", "first_order"),  # cell_0 -> ecs_0
    ("secrete_b", "contact_2", "export", "first_order"),  # cell_0 -> ecs_1
    ("take_up", "contact_1", "import", "first_order"),  # ecs_0 -> cell_1
    ("sink_1", "contact_1", "import", "saturable"),  # ecs_0 -> cell_1, rank 0
    ("sink_0", "contact_0", "import", "saturable"),  # ecs_0 -> cell_0, rank 1
]
CARRIERS = ["cell_0", "cell_0", "cell_0", "cell_1", "cell_1", "cell_0"]
PROFILE = dict(cell_0=1e-3, cell_1=2e-4, ecs_0=5e-4, ecs_1=3e-4)
KM = 5e-4  # mM
ZERO = np.zeros(6)


def definition(**kwargs):
    raw = fx.world(
        cells=(("cell_0", 1.0), ("cell_1", 1.0)),
        nodes=(("ecs_0", 1.0), ("ecs_1", 1.0)),
        contacts=(
            ("contact_0", "cell_0", "ecs_0"),
            ("contact_1", "cell_1", "ecs_0"),
            ("contact_2", "cell_0", "ecs_1"),
        ),
        faces=(("face_0", "ecs_0", "bath", 1e-10, 1e-5), ("face_1", "ecs_1", "bath", 1e-10, 1e-5)),
        concentrations_mM=kwargs.pop("concentrations_mM", PROFILE),
        **kwargs,
    )
    controls = [
        (r[0], c, [(0.0, 0.1, KM)] if r[3] == "saturable" else [(0.0, 0.1)])
        for r, c in zip(ROUTES, CARRIERS, strict=True)
    ]
    return fx.with_exchange(raw, ROUTES, controls)


@pytest.fixture(scope="module")
def bound():
    spec = parse_spec(definition())
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    s = list(spec.model.species_ids).index(fx.SPECIES)
    return spec, model, model.operators[0], state, p, s


def step(op, state, p, rates, h=H, km=KM):
    control = SimpleNamespace(
        exchange_rate=np.asarray(rates, dtype=float),
        exchange_saturation_mM=np.array([0.0, 0.0, 0.0, 0.0, km, km]),
    )
    return op.half_step(state, h, control, p, xp=np)


def pools(state, p, s):
    """(cell_0, cell_1, ecs_0, ecs_1) amounts of S, fmol."""
    cells = np.asarray(p.amount_reference)[s] + state.amount_increment[s]
    outside = (
        np.asarray(p.extracellular_amount_reference)[s] + state.extracellular_amount_increment[s]
    )
    return np.array([cells[0], cells[1], outside[1], outside[2]])


def free_energy(n, volume=1.0):
    n, volume = Decimal(float(n)), Decimal(float(volume))
    return Decimal("1e-3") * R_SI * Decimal("310") * n * ((n / volume).ln() - 1)


def exact_work(before, after):
    return sum(free_energy(b) - free_energy(a) for a, b in zip(before, after, strict=True))


def one(index, value):
    rates = ZERO.copy()
    rates[index] = value
    return rates


def test_each_law_is_its_closed_form_and_books_its_free_energy_change(bound):
    _, _, op, state, p, s = bound
    n0 = pools(state, p, s)
    kappa = 1e-4 * 1e-11 * 1e15 / 1.0  # k_u A / V_o = 1 / s.
    cases = (
        (0, 1e-7, 1e-7 * H),  # Flux: J h.
        (1, 0.8, n0[0] * -np.expm1(-0.8 * H)),  # First-order export.
        (3, 1e-4, n0[2] * -np.expm1(-kappa * H)),  # First-order import (k_u in m/s).
    )
    for index, rate, moved in cases:
        new, ok = step(op, state, p, one(index, rate))
        assert ok
        booked = new.exchange_moved_fmol[index]
        assert abs(abs(booked) - moved) <= 1e-14 * moved, index
        assert np.count_nonzero(new.exchange_moved_fmol) == 1
        work = Decimal(float(new.exchange_work_pJ[index]))
        exact = exact_work(n0, pools(new, p, s))
        assert float(abs(work - exact) / abs(exact)) < 1e-10, index
    # Saturable: b ln(n / n') + (n - n') = a h, with a = A V_max and b = K_M V_o.
    vmax = 1e8  # fmol s^-1 m^-2: a = 1e-3 fmol/s against a pool of 5e-4 fmol.
    new, ok = step(op, state, p, one(4, vmax))
    assert ok
    n, after = n0[2], pools(new, p, s)[2]
    a, b = 1e-11 * vmax, KM * 1.0
    residual = b * np.log(n / after) + (n - after) - a * H
    assert abs(residual) <= 1e-12 * a * H and 0.3 < (n - after) / n < 0.9
    exact = exact_work(n0, pools(new, p, s))
    assert float(abs(Decimal(float(new.exchange_work_pJ[4])) - exact) / abs(exact)) < 1e-10


def test_first_order_exports_from_one_cell_combine_exactly_and_share_by_rate(bound):
    _, _, op, state, p, s = bound
    n0 = pools(state, p, s)[0]
    rates = ZERO.copy()
    rates[1], rates[2] = 0.8, 1.2
    new, ok = step(op, state, p, rates)
    assert ok
    total = n0 * -np.expm1(-(0.8 + 1.2) * H)
    a, b = new.exchange_moved_fmol[1], new.exchange_moved_fmol[2]
    assert abs(a + b - total) <= 1e-15 * total
    assert a / (a + b) == pytest.approx(0.4, rel=1e-14)
    assert pools(new, p, s)[0] == pytest.approx(n0 * np.exp(-2.0 * H), rel=1e-13)


def test_the_palindrome_is_second_order_for_a_secretion_uptake_pair(bound):
    """Secretion into ecs_0 and uptake from it do not commute; the half-step is a symmetric
    composition of exact stages, so its local error falls as h^3 (ratio 8 per halving)."""
    _, _, op, state, p, s = bound
    k, kappa = 1.0, 2.0
    rates = ZERO.copy()
    rates[1], rates[3] = k, kappa * 1e-4  # k_u gives kappa = 1e4 k_u per second here.
    n0 = pools(state, p, s)[[0, 2, 1]]  # cell_0 -> ecs_0 -> cell_1.
    matrix = np.array([[-k, 0.0, 0.0], [k, -kappa, 0.0], [0.0, kappa, 0.0]])
    errors = []
    for h in (0.1, 0.05, 0.025):
        new, ok = step(op, state, p, rates, h=h)
        assert ok
        exact = expm(matrix * h) @ n0
        errors.append(np.max(np.abs(pools(new, p, s)[[0, 2, 1]] - exact)))
    assert 7.0 < errors[0] / errors[1] < 9.0 and 7.0 < errors[1] / errors[2] < 9.0


def test_the_host_checks_close(bound):
    spec, model, op, state, p, s = bound
    rates = np.array([1e-9, 0.2, 0.3, 1e-5, 1e6, 1e6])
    new, ok = step(op, state, p, rates, h=5e-4)
    assert ok
    model.check_values(new, spec, steps=[1])
    assert np.all(new.exchange_moved_fmol[:3] > 0) and np.all(new.exchange_moved_fmol[3:] < 0)


def test_zero_rates_select_the_start_state(bound):
    _, _, op, state, p, s = bound
    idle, ok = step(op, state, p, ZERO)
    assert ok
    for a, b in zip(idle, state, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    moved, _ = step(op, state, p, one(2, 0.5))  # Only cell_0 -> ecs_1.
    ions = np.arange(4) != s
    assert moved.amount_increment[ions].tobytes() == state.amount_increment[ions].tobytes()
    assert moved.extracellular_amount_increment[s, 1] == state.extracellular_amount_increment[s, 1]
    assert np.all(moved.exchange_moved_fmol[[0, 1, 3, 4, 5]] == 0.0)


def test_a_supply_shortfall_and_a_failed_saturable_solve_refuse(bound):
    _, _, op, state, p, s = bound
    with np.errstate(all="ignore"):
        _, ok = step(op, state, p, one(0, 1.0))  # 0.5 fmol from a 1e-3 fmol pool.
    assert not ok
    # Nearly the whole node taken up in one half-step with K_M far below c_o: Newton from the
    # first-order step needs about 23 iterations (u falls by about 1 per step), more than the 8.
    n = pools(state, p, s)[2]
    vmax = n * (1 - 1e-10) / (1e-11 * H)
    with np.errstate(all="ignore"):
        _, ok = step(op, state, p, one(4, vmax), km=1e-15)
    assert not ok


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda raw: raw["model"]["operators"][0]["routes"][3].update(law="flux"), "never a flux"),
        (
            lambda raw: raw["model"]["operators"][0]["routes"][1].update(law="saturable"),
            "export law is flux or first_order",
        ),
        (
            lambda raw: raw["model"]["operators"][0]["routes"][1].update(patch="wall_cell_0"),
            "faces a held bath",
        ),
        (
            lambda raw: raw["model"]["operators"][0]["routes"][1].update(patch="nowhere"),
            "undeclared patch",
        ),
        (
            lambda raw: raw["model"]["operators"][0]["routes"][1].update(direction="across"),
            "direction is one of",
        ),
        (
            lambda raw: raw["experiment"]["exchange_controls"][4]["schedule"][0].update(
                saturation_mM=0.0
            ),
            "K_M of route sink_1",
        ),
        (
            lambda raw: raw["experiment"]["exchange_controls"][1]["schedule"][0].update(rate=-0.1),
            "rate >= 0",
        ),
        (
            lambda raw: raw["experiment"]["exchange_controls"][4]["schedule"][0].pop(
                "saturation_mM"
            ),
            "missing=\\['saturation_mM'\\]",
        ),
        (
            lambda raw: raw["experiment"]["exchange_controls"][1]["schedule"][0].update(
                saturation_mM=1.0
            ),
            "unknown=\\['saturation_mM'\\]",
        ),
        (
            lambda raw: raw["experiment"]["exchange_controls"].append(
                dict(route_id="take_up", carrier_id="cell_0", schedule=[dict(time=0.001, rate=0.1)])
            ),
            "never occupies its slot",
        ),
    ],
)
def test_definition_refusals(change, message):
    raw = definition()
    change(raw)
    with pytest.raises(ConfigError, match=message):
        parse_spec(raw)


def depleted(log_drop):
    """(stored amount fmol, each half-step's validity, exact remainder fmol) of the Lean project's
    closed-pair uptake (lean/checks/species_exchange.py depletion): a 1 fmol node in 1 pL taken to
    e^-log_drop fmol over 1 s by saturable uptake (K_M 1 mM), as two exact half-steps in NumPy."""
    u = -Decimal(log_drop)
    a = float(-u + 1 - u.exp())  # The dose that leaves e^u fmol: b ln(n / q) + n - q = a h.
    raw = fx.face_free(pool_mM=1, node_mM=1.0, end=1.0, dt=1.0)
    area = next(m["area_m2"] for m in raw["model"]["membranes"] if m["id"] == "contact_0")
    routes = [("uptake", "contact_0", "import", "saturable")]
    spec = parse_spec(fx.with_exchange(raw, routes, [("uptake", "cell_0", [(0.0, a / area, 1.0)])]))
    state, p = get_model(spec.model).initial_values(spec)
    controls = control_values(spec, [0.0])
    control = type(controls)(*(v[0] for v in controls))
    row = list(spec.model.species_ids).index(fx.SPECIES)
    node = [n["id"] for n in raw["model"]["extracellular"]].index("ecs_0")
    valid = []
    for _ in range(2):
        with np.errstate(all="ignore"):  # The refused trial reads log(0) in its work.
            state, ok = exchange.exchange_half_step(state, control, 0.5, p, xp=np)
        valid.append(bool(ok))
    return 1.0 + state.extracellular_amount_increment[row, node], valid, float(u.exp())


@pytest.mark.parametrize("log_drop", [4, 35, 38])
def test_a_depleted_pool_is_stored_on_its_anchors_grid_and_refused_below_half_a_spacing(log_drop):
    """The module docstring's resolution near depletion: a 1 fmol anchor's grid is 1.11e-16 fmol
    apart, the stored remainder is the grid point nearest the exact one (e^-4 and e^-35 fmol, the
    latter stored 5.65% high), and below half a spacing (e^-38 fmol) the nearest point is 0, so the
    second half-step is refused."""
    stored, valid, exact = depleted(log_drop)
    spacing = 1.0 - np.nextafter(1.0, 0.0)
    if exact >= spacing / 2:
        assert valid == [True, True] and stored == round(exact / spacing) * spacing
    else:
        assert valid == [True, False] and stored == 0.0


# ------------------------------------------------------------------ FR-84 continuum_field_exchange@1 (Tier 1 host-only)


def _fr84_raw(
    *,
    c_cell=0.5,
    c_grid_init=None,
    grid_shape=(6, 4, 1),
    spacing_m=(1e-6, 1e-6, 1e-6),
    bc_x="periodic",
    bc_y="periodic",
    bc_z="neumann",
    diffusivity=1e-11,
    footprint="trilinear",
    sigma_m=None,
    k_exch=2,
    dt=0.01,
    end=0.10,
    init_pos=(2.5e-6, 1.5e-6, 0.5e-6),
    waypoints=None,
    permeability=1e-8,
    port_reservoir=False,
    port_vol_scale=1.0,
    port_stage_scale=1.0,
    solver=None,
    backend="cpu",
    extra_ports=None,
):
    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe
    from cells.kinds import passive_routes

    nx, ny, nz = grid_shape
    dx, dy, dz = spacing_m
    v_vox = 1e15 * dx * dy * dz
    low = (0.0, 0.0, 0.0)
    if c_grid_init is None:
        c_grid_init = {"form": "uniform", "concentration_mM": 2.0}

    def _bc(kind):
        if isinstance(kind, dict):
            return dict(kind)
        return {"kind": kind}

    boundaries = {
        "x_low": _bc(bc_x),
        "x_high": _bc(bc_x),
        "y_low": _bc(bc_y),
        "y_high": _bc(bc_y),
        "z_low": _bc(bc_z),
        "z_high": _bc(bc_z),
    }
    # Compute exact initial footprint sample for uniform / linear_gradient / explicit_array
    if c_grid_init["form"] == "uniform":
        c0_sample = c_grid_init["concentration_mM"]
    elif c_grid_init["form"] == "linear_gradient":
        xs = low[0] + (np.arange(nx) + 0.5) * dx
        ys = low[1] + (np.arange(ny) + 0.5) * dy
        zs = low[2] + (np.arange(nz) + 0.5) * dz
        Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
        orig = c_grid_init.get("origin_m", low)
        c_arr = (
            c_grid_init["base_mM"]
            + c_grid_init["gradient_mM_per_m"][0] * (X - orig[0])
            + c_grid_init["gradient_mM_per_m"][1] * (Y - orig[1])
            + c_grid_init["gradient_mM_per_m"][2] * (Z - orig[2])
        )
        fp_kind = cg.FOOTPRINT_NAMES[footprint]
        idx, w = cg.compute_stencils(
            np.asarray([init_pos], dtype=np.float64),
            np.asarray(low, dtype=np.float64),
            np.asarray(spacing_m, dtype=np.float64),
            grid_shape,
            np.asarray([boundaries["x_low"]["kind"] == "periodic", boundaries["y_low"]["kind"] == "periodic", boundaries["z_low"]["kind"] == "periodic"]),
            np.asarray([fp_kind], dtype=np.int64),
            np.asarray([0.0 if sigma_m is None else sigma_m], dtype=np.float64),
            cg.FOOTPRINT_SIZES[fp_kind],
            xp=np,
        )
        c0_sample = float(cg.sample_ports(c_arr[None, ...] * v_vox, idx, w, xp=np)[0, 0] / v_vox)
    elif c_grid_init["form"] == "gaussian_pulse":
        xs = low[0] + (np.arange(nx) + 0.5) * dx
        ys = low[1] + (np.arange(ny) + 0.5) * dy
        zs = low[2] + (np.arange(nz) + 0.5) * dz
        Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
        c_arr = np.full((nz, ny, nx), c_grid_init["baseline_mM"], dtype=np.float64)
        for pulse in c_grid_init["pulses"]:
            cx, cy, cz = pulse["center_m"]
            sig = pulse["sigma_m"]
            c_arr += pulse["amplitude_mM"] * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2 + (Z - cz) ** 2) / (2.0 * sig * sig))
        fp_kind = cg.FOOTPRINT_NAMES[footprint]
        idx, w = cg.compute_stencils(
            np.asarray([init_pos], dtype=np.float64),
            np.asarray(low, dtype=np.float64),
            np.asarray(spacing_m, dtype=np.float64),
            grid_shape,
            np.asarray([boundaries["x_low"]["kind"] == "periodic", boundaries["y_low"]["kind"] == "periodic", boundaries["z_low"]["kind"] == "periodic"]),
            np.asarray([fp_kind], dtype=np.int64),
            np.asarray([0.0 if sigma_m is None else sigma_m], dtype=np.float64),
            cg.FOOTPRINT_SIZES[fp_kind],
            xp=np,
        )
        c0_sample = float(cg.sample_ports(c_arr[None, ...] * v_vox, idx, w, xp=np)[0, 0] / v_vox)
    elif c_grid_init["form"] == "explicit_array":
        c_arr = np.asarray(c_grid_init["concentration_mM"], dtype=np.float64).reshape((nz, ny, nx))
        fp_kind = cg.FOOTPRINT_NAMES[footprint]
        idx, w = cg.compute_stencils(
            np.asarray([init_pos], dtype=np.float64),
            np.asarray(low, dtype=np.float64),
            np.asarray(spacing_m, dtype=np.float64),
            grid_shape,
            np.asarray([boundaries["x_low"]["kind"] == "periodic", boundaries["y_low"]["kind"] == "periodic", boundaries["z_low"]["kind"] == "periodic"]),
            np.asarray([fp_kind], dtype=np.int64),
            np.asarray([0.0 if sigma_m is None else sigma_m], dtype=np.float64),
            cg.FOOTPRINT_SIZES[fp_kind],
            xp=np,
        )
        c0_sample = float(cg.sample_ports(c_arr[None, ...] * v_vox, idx, w, xp=np)[0, 0] / v_vox)
    else:
        c0_sample = 1.0

    fp_dict = {"law": footprint}
    if sigma_m is not None:
        fp_dict["sigma_m"] = sigma_m

    ext_nodes = [
        {
            "id": "port_0",
            "volume_pL": v_vox * port_vol_scale,
            "initial_amount_fmol": {
                "Na": 145.0 * v_vox * port_vol_scale,
                "K": 5.0 * v_vox * port_vol_scale,
                "Cl": 150.0 * v_vox * port_vol_scale,
                "S": c0_sample * v_vox * port_vol_scale * port_stage_scale,
            },
            "fixed_charge_equivalent_fmol": 0.0,
            "initial_charge_C": 0.0,
            "reservoir": port_reservoir,
            "boundary_potential_V": 0.0,
        }
    ]
    membranes = [
        {
            "id": "mem_0",
            "inside": "cell_0",
            "outside": "port_0",
            "area_m2": 1e-10,
            "capacitance_F": 1e-12,
            "permeability_m_per_s": {"Na": 0.0, "K": 0.0, "Cl": 0.0, "S": 0.0},
            "law": "cells.route.constant_field@1",
            "pump": None,
            "calcium_pump": None,
        }
    ]
    mem_ctrls = [{"membrane_id": "mem_0", "schedule": [{"time": 0.0, "availability": 1.0}]}]
    ports = [
        {
            "id": "p0",
            "outside_node": "port_0",
            "footprint": fp_dict,
            "exchange_interval_steps": k_exch,
            "initial_position_m": list(init_pos),
        }
    ]
    trajs = {} if waypoints is None else {"p0": waypoints}
    if extra_ports:
        for ep in extra_ports:
            ext_nodes.append(
                {
                    "id": ep["outside_node"],
                    "volume_pL": v_vox,
                    "initial_amount_fmol": {
                        "Na": 145.0 * v_vox,
                        "K": 5.0 * v_vox,
                        "Cl": 150.0 * v_vox,
                        "S": ep.get("c0_mM", c0_sample) * v_vox,
                    },
                    "fixed_charge_equivalent_fmol": 0.0,
                    "initial_charge_C": 0.0,
                    "reservoir": False,
                    "boundary_potential_V": 0.0,
                }
            )
            mem_id = f"mem_{ep['id']}"
            membranes.append(
                {
                    "id": mem_id,
                    "inside": "cell_0",
                    "outside": ep["outside_node"],
                    "area_m2": 1e-10,
                    "capacitance_F": 1e-12,
                    "permeability_m_per_s": {"Na": 0.0, "K": 0.0, "Cl": 0.0, "S": 0.0},
                    "law": "cells.route.constant_field@1",
                    "pump": None,
                    "calcium_pump": None,
                }
            )
            mem_ctrls.append({"membrane_id": mem_id, "schedule": [{"time": 0.0, "availability": 1.0}]})
            ports.append(
                {
                    "id": ep["id"],
                    "outside_node": ep["outside_node"],
                    "footprint": ep.get("footprint", fp_dict),
                    "exchange_interval_steps": ep.get("exchange_interval_steps", k_exch),
                    "initial_position_m": list(ep["initial_position_m"]),
                }
            )
            if "waypoints" in ep:
                trajs[ep["id"]] = ep["waypoints"]

    return {
        "schema_version": 1,
        "model": {
            "id": "cells.model.resolved_pump_composite@1",
            "inner_model": "cells.model.resolved_pump_tissue@3",
            "temperature_K": 310.0,
            "standard_concentration_mM": 1000.0,
            "species": [
                {"id": "Na", "valence": 1, "standard_mu_RT": 0.0},
                {"id": "K", "valence": 1, "standard_mu_RT": 0.0},
                {"id": "Cl", "valence": -1, "standard_mu_RT": 0.0},
                {"id": "S", "valence": 0, "standard_mu_RT": 0.0},
            ],
            "cells": [
                {
                    "id": "cell_0",
                    "volume_pL": 1.0,
                    "initial_amount_fmol": {"Na": 10.0, "K": 140.0, "Cl": 150.0, "S": c_cell},
                    "fixed_charge_equivalent_fmol": 0.0,
                    "initial_charge_C": 0.0,
                }
            ],
            "extracellular": ext_nodes,
            "closure": {
                "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
                "gauge_reference": "port_0",
            },
            "membranes": membranes,
            "channels": [],
            "junctions": [],
            "faces": [],
            passive_routes.MODEL_KEY: [
                {
                    "id": "s_perm",
                    "patch": "mem_0",
                    "law": "cells.route.passive_neutral_permeation@1",
                    "species": "S",
                    "permeability_m_per_s": permeability,
                }
            ],
            "operators": [
                {
                    "law": cfe.LAW_ID,
                    "grid": {
                        "shape": list(grid_shape),
                        "low_m": list(low),
                        "spacing_m": list(spacing_m),
                        "boundaries": boundaries,
                    },
                    "species": [
                        {
                            "id": "S",
                            "diffusivity_m2_per_s": diffusivity,
                            "initial": c_grid_init,
                            "catalogue": None,
                            "evidence": None,
                        }
                    ],
                    "ports": ports,
                }
            ],
        },
        "experiment": {
            "end_time": end,
            "observation_times": [0.0, end],
            "membrane_controls": mem_ctrls,
            "channel_controls": [],
            "pump_controls": [],
            "calcium_pump_controls": [],
            "junction_controls": [],
            cfe.TRAJECTORIES_KEY: trajs,
        },
        "execution": {
            "backend": backend,
            "solver": fx.IMEX if solver is None else solver,
            "field_solver": "cells.solver.capacitive_reduction_gauged_damped_newton@2",
            "precision": "float64",
            "dt": dt,
            "max_steps": int(round(end / dt)) + 4,
            "capacity": 1,
            "extracellular_capacity": len(ext_nodes),
            "membrane_capacity": len(membranes),
            "edge_capacity": 0,
            "face_capacity": 0,
            "channel_capacity": 0,
            "max_trace_bytes": 1 << 28,
            "jit": True,
            "material_balance_atol_fmol": {"Na": 1e-10, "K": 1e-10, "Cl": 1e-10, "S": 1e-10},
        },
    }


def test_continuum_grid_adi_cn_analytical_convergence_dirichlet_and_footprints():
    """FR-84 Tier-1 pure NumPy verification of cells.numerics.continuum_grid: 3D cosine eigenmode
    second-order convergence (periodic & neumann), exact 1D face-centered Dirichlet slab work &
    energy closure, n=2 periodic / n=1 dirichlet edge cases, anisotropic diffusion, and normalized
    compact footprints (nearest, trilinear, gaussian_3x3x3)."""
    from cells.numerics import continuum_grid as cg

    def _adi_layout(shape_xyz, spacing_xyz, diff_s3, bcs_6, c_dir_s6, dt_exch):
        nx_, ny_, nz_ = shape_xyz
        dx_, dy_, dz_ = spacing_xyz
        fx_ = cg.precompute_adi_axis(nx_, int(bcs_6[0]), int(bcs_6[1]), diff_s3[:, 0], dx_, 0.5 * dt_exch)
        fy_ = cg.precompute_adi_axis(ny_, int(bcs_6[2]), int(bcs_6[3]), diff_s3[:, 1], dy_, 0.5 * dt_exch)
        fz_ = cg.precompute_adi_axis(nz_, int(bcs_6[4]), int(bcs_6[5]), diff_s3[:, 2], dz_, dt_exch)
        return SimpleNamespace(
            field_voxel_volume_pL=1e15 * dx_ * dy_ * dz_,
            field_substeps_xyz=(fx_.substeps, fy_.substeps, fz_.substeps),
            field_r_xyz=np.stack((fx_.r_int, fy_.r_int, fz_.r_int), axis=1),
            field_bc_kind=np.asarray(bcs_6, dtype=np.int64).reshape((3, 2)),
            field_bc_dirichlet_mM=np.asarray(c_dir_s6, dtype=np.float64).reshape((-1, 3, 2)),
            field_thomas_x_cp=fx_.cp,
            field_thomas_x_inv_d=fx_.inv_d,
            field_thomas_x_sm_z=fx_.sm_z,
            field_thomas_x_sm_v0=fx_.sm_v0,
            field_thomas_x_sm_vn=fx_.sm_vn,
            field_thomas_x_sm_inv_denom=fx_.sm_inv_denom,
            field_thomas_x_sub_neg=fx_.sub_neg,
            field_thomas_y_cp=fy_.cp,
            field_thomas_y_inv_d=fy_.inv_d,
            field_thomas_y_sm_z=fy_.sm_z,
            field_thomas_y_sm_v0=fy_.sm_v0,
            field_thomas_y_sm_vn=fy_.sm_vn,
            field_thomas_y_sm_inv_denom=fy_.sm_inv_denom,
            field_thomas_y_sub_neg=fy_.sub_neg,
            field_thomas_z_cp=fz_.cp,
            field_thomas_z_inv_d=fz_.inv_d,
            field_thomas_z_sm_z=fz_.sm_z,
            field_thomas_z_sm_v0=fz_.sm_v0,
            field_thomas_z_sm_vn=fz_.sm_vn,
            field_thomas_z_sm_inv_denom=fz_.sm_inv_denom,
            field_thomas_z_sub_neg=fz_.sub_neg,
        )

    # 1. 3D periodic & neumann cosine eigenmode 2nd-order temporal convergence + exact mass/energy closure
    nx, ny, nz = 8, 6, 4
    dx = dy = dz = 1e-6
    v_vox = 1e15 * dx * dy * dz
    t_K = 310.0
    diff = np.array([[2e-11, 1.5e-11, 1e-11]], dtype=np.float64)
    xs = (np.arange(nx) + 0.5) * dx
    ys = (np.arange(ny) + 0.5) * dy
    zs = (np.arange(nz) + 0.5) * dz
    Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
    for bc_code, kx, ky, kz in (
        (cg.BC_PERIODIC, 2.0 * np.pi / (nx * dx), 2.0 * np.pi / (ny * dy), 2.0 * np.pi / (nz * dz)),
        (cg.BC_NEUMANN, np.pi / (nx * dx), np.pi / (ny * dy), np.pi / (nz * dz)),
    ):
        c_init = 2.0 + 0.6 * np.cos(kx * X) * np.cos(ky * Y) * np.cos(kz * Z)
        n0 = c_init[None, ...] * v_vox
        # Exact discrete spatial eigenvalue for cell-centered 2nd-order Laplacian
        lam = (
            diff[0, 0] * (2.0 * np.sin(0.5 * kx * dx) / dx) ** 2
            + diff[0, 1] * (2.0 * np.sin(0.5 * ky * dy) / dy) ** 2
            + diff[0, 2] * (2.0 * np.sin(0.5 * kz * dz) / dz) ** 2
        )
        t_end = 0.04
        exact = (2.0 + 0.6 * np.exp(-lam * t_end) * np.cos(kx * X) * np.cos(ky * Y) * np.cos(kz * Z))[None, ...] * v_vox
        errs = []
        for n_steps in (4, 8):
            dt_step = t_end / n_steps
            p = _adi_layout(
                (nx, ny, nz),
                (dx, dy, dz),
                diff,
                np.full((6,), bc_code, dtype=np.int64),
                np.zeros((1, 6), dtype=np.float64),
                dt_step,
            )
            cur = n0.copy()
            q_tot = np.zeros(1)
            for _ in range(n_steps):
                cur, dq, src, sink, wb, _, ok = cg.adi_cn_3d_step(cur, p, t_K, xp=np)
                assert bool(ok) and float(dq[0]) >= 0.0 and float(src[0]) == 0.0 and float(sink[0]) == 0.0 and float(wb[0]) == 0.0
                q_tot += dq
            assert abs(float(np.sum(cur - n0))) <= 1e-13 * float(np.sum(n0))
            df = float(np.sum(cg.ideal_dF_pJ(n0, cur - n0, v_vox, t_K, xp=np)))
            assert abs(df + float(q_tot[0])) <= 1e-13
            errs.append(float(np.max(np.abs(cur - exact))))
        assert errs[1] < 0.30 * errs[0], (bc_code, errs)  # O(dt^2) -> ~4x drop

    # 2. 1D steady face-centered Dirichlet slab (L_bc = dx/2): linear steady profile & exact energy balance
    nx_d = 6
    dx_d = 1e-6
    v_d = 1e15 * dx_d**3
    c_l, c_h = 1.0, 5.0
    p_dir = _adi_layout(
        (nx_d, 1, 1),
        (dx_d, dx_d, dx_d),
        np.array([[1e-11, 0.0, 0.0]]),
        np.array([cg.BC_DIRICHLET, cg.BC_DIRICHLET, cg.BC_NEUMANN, cg.BC_NEUMANN, cg.BC_NEUMANN, cg.BC_NEUMANN], dtype=np.int64),
        np.array([[c_l, c_h, 0.0, 0.0, 0.0, 0.0]]),
        0.02,
    )
    n_dir = np.full((1, 1, 1, nx_d), 2.5 * v_d, dtype=np.float64)
    n_dir0 = n_dir.copy()
    q_dir = src_dir = sink_dir = w_dir = 0.0
    for _ in range(300):
        n_dir, dq, src, sink, wb, _, ok = cg.adi_cn_3d_step(n_dir, p_dir, t_K, xp=np)
        assert bool(ok) and float(dq[0]) > 0.0
        q_dir += float(dq[0])
        src_dir += float(src[0])
        sink_dir += float(sink[0])
        w_dir += float(wb[0])
    x_centers = (np.arange(nx_d) + 0.5) / nx_d
    c_steady = c_l + (c_h - c_l) * x_centers
    assert np.max(np.abs(n_dir[0, 0, 0] / v_d - c_steady)) < 1e-6
    assert abs(float(np.sum(n_dir - n_dir0)) + sink_dir - src_dir) <= 1e-13
    df_dir = float(np.sum(cg.ideal_dF_pJ(n_dir0, n_dir - n_dir0, v_d, t_K, xp=np)))
    assert abs(df_dir + q_dir - w_dir) <= 1e-13

    # 3. n=2 periodic & n=1 Dirichlet edge cases
    p_n2 = _adi_layout(
        (2, 1, 1), (dx_d, dx_d, dx_d), np.array([[1e-11, 0.0, 0.0]]),
        np.array([cg.BC_PERIODIC, cg.BC_PERIODIC, cg.BC_NEUMANN, cg.BC_NEUMANN, cg.BC_NEUMANN, cg.BC_NEUMANN], dtype=np.int64),
        np.zeros((1, 6)), 0.01,
    )
    n2_0 = np.array([[[[1.0, 4.0]]]]) * v_d
    n2_1, dq2, _, _, _, _, ok2 = cg.adi_cn_3d_step(n2_0, p_n2, t_K, xp=np)
    assert bool(ok2) and float(dq2[0]) > 0.0 and abs(float(np.sum(n2_1 - n2_0))) <= 1e-15
    assert abs(float(np.sum(cg.ideal_dF_pJ(n2_0, n2_1 - n2_0, v_d, t_K, xp=np))) + float(dq2[0])) <= 1e-14

    p_n1 = _adi_layout(
        (1, 1, 1), (dx_d, dx_d, dx_d), np.array([[1e-11, 0.0, 0.0]]),
        np.array([cg.BC_DIRICHLET, cg.BC_DIRICHLET, cg.BC_NEUMANN, cg.BC_NEUMANN, cg.BC_NEUMANN, cg.BC_NEUMANN], dtype=np.int64),
        np.array([[1.0, 3.0, 0.0, 0.0, 0.0, 0.0]]), 0.01,
    )
    n1_0 = np.array([[[[1.2]]]]) * v_d
    n1_1, dq1, src1, sink1, w1, _, ok1 = cg.adi_cn_3d_step(n1_0, p_n1, t_K, xp=np)
    assert bool(ok1) and float(dq1[0]) > 0.0
    assert abs(float(np.sum(cg.ideal_dF_pJ(n1_0, n1_1 - n1_0, v_d, t_K, xp=np))) + float(dq1[0]) - float(w1[0])) <= 1e-14

    # 4. Compact footprints partition of unity, non-negativity, periodic wrap & Neumann clamp
    for name, sigma in (("nearest", 0.0), ("trilinear", 0.0), ("gaussian_3x3x3", 0.7e-6)):
        kind = cg.FOOTPRINT_NAMES[name]
        idx, w = cg.compute_stencils(
            np.array([[0.0, 0.1e-6, 0.0], [5.9e-6, 3.9e-6, 3.9e-6]]),
            np.zeros(3),
            np.array([1e-6, 1e-6, 1e-6]),
            (6, 4, 4),
            np.array([True, False, False]),
            np.array([kind, kind], dtype=np.int64),
            np.array([sigma, sigma]),
            cg.FOOTPRINT_SIZES[kind],
            xp=np,
        )
        assert np.all(idx >= 0) and np.all(idx < 6 * 4 * 4)
        assert np.all(w >= 0.0) and np.all(np.abs(np.sum(w, axis=1) - 1.0) <= 4.0 * np.finfo(float).eps)


def test_continuum_grid_theorem3_finite_amplitude_uptake_secretion_and_zero_invariance():
    """FR-84 Theorem 3 verification across 100x 3D jump: 99.99% uptake, 5x secretion, and exact
    IEEE-754 0.0 zero-uptake invariance on nearest, trilinear, and gaussian_3x3x3 footprints."""
    from cells.numerics import continuum_grid as cg

    rng = np.random.default_rng(84)
    shape = (4, 4, 4)
    v_vox = 1e-3
    t_K = 310.0
    c_grid = np.exp(rng.uniform(np.log(0.05), np.log(5.0), size=(2, 4, 4, 4)))
    grid0 = c_grid * v_vox

    for name, sigma in (("nearest", 0.0), ("trilinear", 0.0), ("gaussian_3x3x3", 0.6e-6)):
        kind = cg.FOOTPRINT_NAMES[name]
        idx, w = cg.compute_stencils(
            np.array([[1.73e-6, 2.18e-6, 0.85e-6]]),
            np.zeros(3),
            np.array([1e-6, 1e-6, 1e-6]),
            shape,
            np.array([True, True, True]),
            np.array([kind], dtype=np.int64),
            np.array([sigma]),
            cg.FOOTPRINT_SIZES[kind],
            xp=np,
        )
        n_in = cg.sample_ports(grid0, idx, w, xp=np)

        # 99.99% single-interval uptake
        n_out_up = 1e-4 * n_in
        g_up, q_up, df_st_up, _, ok_up = cg.unstage_ports(grid0, idx, w, n_in, n_out_up, v_vox, t_K, xp=np)
        assert bool(ok_up) and np.all(g_up > 0.0) and float(q_up[0]) >= 0.0
        if name != "nearest":
            assert float(q_up[0]) > 0.0
        assert np.allclose(np.sum(g_up - grid0, axis=(1, 2, 3)), -(n_in - n_out_up)[:, 0], atol=1e-14, rtol=1e-14)
        df_g_up = float(np.sum(cg.ideal_dF_pJ(grid0, g_up - grid0, v_vox, t_K, xp=np)))
        assert abs(df_g_up - float(df_st_up[0]) + float(q_up[0])) <= 1e-13

        # 5x single-interval secretion
        n_out_sec = 6.0 * n_in
        g_sec, q_sec, df_st_sec, _, ok_sec = cg.unstage_ports(grid0, idx, w, n_in, n_out_sec, v_vox, t_K, xp=np)
        assert bool(ok_sec) and np.all(g_sec > 0.0) and float(q_sec[0]) >= 0.0
        if name != "nearest":
            assert float(q_sec[0]) > 0.0
        assert np.allclose(np.sum(g_sec - grid0, axis=(1, 2, 3)), (n_out_sec - n_in)[:, 0], atol=1e-14, rtol=1e-14)
        df_g_sec = float(np.sum(cg.ideal_dF_pJ(grid0, g_sec - grid0, v_vox, t_K, xp=np)))
        assert abs(df_g_sec - float(df_st_sec[0]) + float(q_sec[0])) <= 1e-13

        # Exact IEEE-754 0.0 zero-uptake invariance
        g_z, q_z, df_st_z, _, ok_z = cg.unstage_ports(grid0, idx, w, n_in, n_in, v_vox, t_K, xp=np)
        assert bool(ok_z) and np.array_equal(g_z, grid0) and float(q_z[0]) == 0.0 and float(df_st_z[0]) == 0.0

    # Cancellation-free accuracy of secretion_jensen_f(u, eta) in tiny-e & tiny-eta corner vs Decimal
    def _phi_dec(x):
        return x * x.ln() - x + Decimal(1)

    for u_val in (1.0 + 9e-5, 1.0 - 9e-5):
        u_d = Decimal.from_float(u_val)
        for eta_val in (1e-16, 1e-12, 1e-6, 1.0):
            eta_d = Decimal.from_float(eta_val)
            want = float(_phi_dec(u_d) - (Decimal(1) + eta_d) * _phi_dec((u_d + eta_d) / (Decimal(1) + eta_d)))
            got = float(cg.secretion_jensen_f(np.array(u_val), np.array(eta_val), xp=np))
            assert got >= 0.0 and abs(got - want) <= 1e-14 * want, (u_val, eta_val, got, want)


@pytest.mark.parametrize(
    "init_form,extra_fp",
    [
        ({"form": "uniform", "concentration_mM": 1.5}, ("nearest", None)),
        ({"form": "linear_gradient", "base_mM": 0.5, "gradient_mM_per_m": [1e5, 0.0, 0.0]}, ("trilinear", None)),
        (
            {
                "form": "gaussian_pulse",
                "baseline_mM": 0.2,
                "pulses": [{"amplitude_mM": 2.0, "center_m": [3e-6, 2e-6, 0.5e-6], "sigma_m": 1.2e-6}],
            },
            ("gaussian_3x3x3", 0.6e-6),
        ),
        ({"form": "explicit_array", "concentration_mM": [1.0 + 0.05 * i for i in range(24)]}, ("trilinear", None)),
    ],
)
def test_continuum_field_exchange_parse_roundtrip_quantities_and_host_step(init_form, extra_fp):
    """Parse/to_dict round-trip across all 4 initial forms and all 3 footprints, R3 QUANTITIES,
    working_size, and host NumPy event/half_step ledger closure."""
    from cells.operators import continuum_field_exchange as cfe

    fp_name, sigma = extra_fp
    raw = _fr84_raw(
        c_grid_init=init_form,
        footprint=fp_name,
        sigma_m=sigma,
        waypoints=[
            {"time": 0.0, "position_m": [2.5e-6, 1.5e-6, 0.5e-6]},
            {"time": 0.05, "position_m": [3.5e-6, 2.0e-6, 0.5e-6]},
            {"time": 0.10, "position_m": [4.5e-6, 2.5e-6, 0.5e-6]},
        ],
    )
    spec = parse_spec(raw)
    assert parse_spec(spec.to_dict()) == spec
    model = get_model(spec.model)
    op = model.operators[0]
    assert op.LAW_ID == cfe.LAW_ID
    assert op.working_size(spec) > 0 and op.fixed_working_size(spec) > 0
    state, p = model.initial_values(spec)
    q = op.quantities(state, p, xp=np)
    assert np.allclose(q["port_concentration_mM"], state.field_sampled_concentration_mM.reshape(-1))
    assert op.quantity_entities(spec, spec.model.operators[0]) == {"field_port_species": (("p0:S", "cell_0"),)}
    controls = control_values(spec, [0.0, 0.01])
    ctrl0 = type(controls)(*(v[0] for v in controls))
    # Run 2 host steps (1 full exchange interval with K_exch = 2)
    cur = state
    for step_idx in range(2):
        ctrl = type(controls)(*(v[step_idx] for v in controls))
        cur, ok_ev = op.event(cur, ctrl, p, xp=np)
        assert bool(ok_ev)
        cur, ok_h1 = op.half_step(cur, 0.005, ctrl, p, xp=np)
        assert bool(ok_h1) and int(cur.field_half_phase[0]) == 1
        cur, ok_h2 = op.half_step(cur, 0.005, ctrl, p, xp=np)
        assert bool(ok_h2) and int(cur.field_half_phase[0]) == 0
        led = op.own_ledgers(cur, p, xp=np)
        assert float(np.max(np.abs(led["field_material"]))) <= 1e-13
        assert float(np.max(np.abs(led["field_debit_sync"]))) <= 1e-13
        assert abs(float(led["field_grid_energy"])) <= 1e-13
    assert bool(op.domain_valid(cur, p, None, xp=np))
    assert bool(op.control_valid(ctrl0, p, xp=np))


def _fr84_refusal_cases():
    from cells.definitions.energy_check_spec import CHECK_ID as X2_ID
    from cells.definitions.projective_spec import METHOD_ID as PROJ_ID
    from cells.kinds import proton_buffer, transporter
    from cells.laws.cycles import ion_rotary_serial
    from cells.operators import continuum_field_exchange as cfe
    from cells.operators import osmotic_water
    from cells.operators import species_reactions as sr
    from validation.tissue import compartment_fixtures as cfx
    from validation.tissue import species_reactions_fixtures as rfx

    def _charged_grid():
        raw = _fr84_raw()
        raw["model"]["operators"][0]["species"][0]["id"] = "Na"
        return raw, cfe.CHARGED_SPECIES, "parse"

    def _stage_read_grid():
        raw = _fr84_raw()
        raw["model"].pop("passive_routes", None)
        raw["model"]["species"].append(
            {
                "id": "BS",
                "valence": 0,
                "standard_mu_RT": 0.0,
                "forms": [{"id": "BS_S", "counts": {"S": 1}, "standard_mu_RT": -5.0}],
            }
        )
        for n in (*raw["model"]["cells"], *raw["model"]["extracellular"]):
            n["initial_amount_fmol"]["BS"] = 1.0 * n["volume_pL"]
        for m in raw["model"]["membranes"]:
            m["permeability_m_per_s"]["BS"] = 0.0
        raw["execution"]["material_balance_atol_fmol"]["BS"] = 1e-10
        raw["model"][proton_buffer.MODEL_KEY] = [
            {
                "read_id": proton_buffer.GENERAL_READ_ID,
                "ligand_rows": ["S"],
                "binders": {"cell_0": ["BS"]},
                "k_on_per_mM_s": {"BS": {"S": 1e6}},
            }
        ]
        return raw, f"stage read|{cfe.STAGE_READ_SPECIES}", "parse"

    def _reservoir_port():
        raw = _fr84_raw(port_reservoir=True)
        raw["model"]["closure"]["gauge_reference"] = None
        return raw, cfe.PORT_MUST_BE_FINITE, "parse"

    def _vol_mismatch():
        return _fr84_raw(port_vol_scale=1.5), cfe.PORT_VOLUME_MISMATCH, "parse"

    def _stage_mismatch():
        return _fr84_raw(port_stage_scale=1.2), cfe.INITIAL_STAGE_MISMATCH, "parse"

    def _non_neutral_perm():
        raw = _fr84_raw()
        raw["model"]["membranes"][0]["permeability_m_per_s"]["K"] = 1e-10
        return raw, cfe.PORT_NON_NEUTRAL, "parse"

    def _rotor_on_port():
        raw = _fr84_raw()
        raw["model"][transporter.MODEL_KEY] = {
            "populations": [
                {
                    "id": "m0",
                    "host": "mem_0",
                    "law": ion_rotary_serial.DECLARED_ID,
                    "orientation": {"N": "a"},
                    "capacity_fmol_s": 1e-5,
                    "roles": {"ion": "K"},
                    "parameters": {"steps_per_turn": 10, "intermediate_energy_kT": 1.0, "inhibition_k_mM": 1e-3},
                    "held_rows": [],
                    "one_way": True,
                }
            ],
            "rotors": [
                {
                    "id": "r0",
                    "host": "mem_0",
                    "count": 10,
                    "drag": {"value": 0.05, "per": "rad_per_s"},
                    "turned_by": "m0",
                    "external_source": "load",
                }
            ],
        }
        raw["experiment"]["transporter_controls"] = [{"transporter_id": "m0", "schedule": [{"time": 0.0, "availability": 1.0}]}]
        raw["experiment"][transporter.ROTOR_SCHEDULE_KEY] = [{"rotor_id": "r0", "torque": [{"time": 0.0, "torque_pN_nm": 0.1}]}]
        return raw, cfe.PORT_NON_NEUTRAL, "parse"

    def _multi_cell():
        raw = _fr84_raw()
        raw["model"]["cells"].append(
            {
                "id": "cell_1",
                "volume_pL": 1.0,
                "initial_amount_fmol": {"Na": 10.0, "K": 140.0, "Cl": 150.0, "S": 0.5},
                "fixed_charge_equivalent_fmol": 0.0,
                "initial_charge_C": 0.0,
            }
        )
        raw["model"]["membranes"].append(
            {
                "id": "mem_1",
                "inside": "cell_1",
                "outside": "port_0",
                "area_m2": 1e-10,
                "capacitance_F": 1e-12,
                "permeability_m_per_s": {"Na": 0.0, "K": 0.0, "Cl": 0.0, "S": 0.0},
                "law": "cells.route.constant_field@1",
                "pump": None,
                "calcium_pump": None,
            }
        )
        raw["experiment"]["membrane_controls"].append({"membrane_id": "mem_1", "schedule": [{"time": 0.0, "availability": 1.0}]})
        raw["execution"]["capacity"] = 2
        raw["execution"]["membrane_capacity"] = 2
        return raw, cfe.MULTI_CELL, "parse"

    def _neg_diff():
        return _fr84_raw(diffusivity=-1e-12), cfe.INVALID_GRID, "parse"

    def _mismatched_periodic():
        raw = _fr84_raw()
        raw["model"]["operators"][0]["grid"]["boundaries"]["x_high"] = {"kind": "neumann"}
        return raw, cfe.INVALID_GRID, "parse"

    def _oob_waypoint():
        return (
            _fr84_raw(
                waypoints=[
                    {"time": 0.0, "position_m": [2.5e-6, 1.5e-6, 0.5e-6]},
                    {"time": 0.05, "position_m": [9.0e-6, 1.5e-6, 0.5e-6]},
                ]
            ),
            cfe.TRAJECTORY_OOB,
            "parse",
        )

    def _bad_interval():
        return _fr84_raw(k_exch=0), cfe.INVALID_INTERVAL, "parse"

    def _stiff_substeps():
        return _fr84_raw(diffusivity=1e-7, dt=0.05, end=0.10, k_exch=1), cfe.STIFF_SUBSTEPS, "parse"

    def _gpu_backend():
        return _fr84_raw(backend="gpu"), cfe.UNSUPPORTED_COMP, "parse"

    def _rk4_solver():
        raw = _fr84_raw(solver="rk4")
        raw["model"].pop("passive_routes", None)
        return raw, cfe.UNSUPPORTED_COMP, "parse"

    def _x2_attached():
        raw = _fr84_raw()
        raw["execution"]["energy_check"] = {"check": X2_ID, "integration_error_cap": 1e-3}
        return raw, cfe.UNSUPPORTED_COMP, "bind"

    def _projective_attached():
        raw = _fr84_raw()
        raw["execution"]["projective"] = {
            "method": PROJ_ID,
            "windows": [{"start_time": 0.0, "end_time": 0.10}],
            "burst_steps": 4,
            "slope_steps": 2,
            "jump": {"rule": "fixed", "steps": 2, "min_steps": 1},
            "tolerance": {"rtol": 1e-3, "atol_amount_fmol": 1e-6, "atol_potential_V": 1e-4},
            "safety": {
                "max_relative_change": 0.1,
                "max_voltage_step_V": 0.01,
                "rejection_shrink": 0.5,
                "cooldown_bursts": 1,
            },
            "row_checks": "host",
        }
        return raw, "execution.projective", "parse"

    def _overlapping_ports_bind():
        raw = _fr84_raw(
            extra_ports=[
                {
                    "id": "p1",
                    "outside_node": "port_1",
                    "initial_position_m": (2.6e-6, 1.5e-6, 0.5e-6),
                }
            ]
        )
        return raw, cfe.OVERLAPPING_PORTS, "parse"

    def _sole_rows_conflict():
        raw = _fr84_raw()
        raw["model"]["species"].append({"id": "P", "valence": 0, "standard_mu_RT": 0.0})
        for n in (*raw["model"]["cells"], *raw["model"]["extracellular"]):
            n["initial_amount_fmol"]["P"] = 1.0 * n["volume_pL"]
        for m in raw["model"]["membranes"]:
            m["permeability_m_per_s"]["P"] = 0.0
        raw["execution"]["material_balance_atol_fmol"]["P"] = 1e-10
        listed = [
            dict(id="S", moieties={"S": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
            dict(id="P", moieties={"S": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
        ]
        rxs = [
            dict(
                id="bad_rxn",
                sites={"outside": ["port_0"]},
                reactants={"S": 1},
                products={"P": 1},
                law=sr.PASSIVE_LAW,
                forward_rate_per_s=1.0,
                factors=[],
            )
        ]
        raw = rfx.with_reactions(raw, listed, rxs, [("bad_rxn", None, [(0.0, 1.0)])], c0=1000.0)
        return raw, "staged from the continuum field grid", "parse"

    def _osmotic_water_refused():
        raw = _fr84_raw()
        raw["model"]["operators"].append(
            {
                "law": osmotic_water.LAW_ID,
                "compartments": [
                    {
                        "id": "cell_0",
                        "impermeant_osmoles_fmol": 0.0,
                        "minimum_volume_pL": 0.2,
                        "maximum_volume_pL": 5.0,
                    }
                ],
                "baths": [{"id": "port_0", "osmolarity_mM": 300.0}],
                "membranes": [
                    {"id": "mem_0", "water_permeability_m_per_s": 1e-5}
                ],
            }
        )
        raw["experiment"]["water_controls"] = []
        return raw, f"{cfe.UNSUPPORTED_COMP}|extracellular_volume|volume", "parse"

    def _compartment_port_refused():
        raw = _fr84_raw()
        raw["model"]["extracellular"].append(
            {
                "id": "bath",
                "volume_pL": 1e6,
                "initial_amount_fmol": {"Na": 145e6, "K": 5e6, "Cl": 150e6, "S": 2e6},
                "fixed_charge_equivalent_fmol": 0.0,
                "initial_charge_C": 0.0,
                "reservoir": True,
                "boundary_potential_V": 0.0,
            }
        )
        raw["model"]["membranes"].append(
            {
                "id": "mem_bath",
                "inside": "cell_0",
                "outside": "bath",
                "area_m2": 1e-10,
                "capacitance_F": 1e-12,
                "permeability_m_per_s": {"Na": 0.0, "K": 0.0, "Cl": 0.0, "S": 0.0},
                "law": "cells.route.constant_field@1",
                "pump": None,
                "calcium_pump": None,
            }
        )
        raw["experiment"]["membrane_controls"].append(
            {"membrane_id": "mem_bath", "schedule": [{"time": 0.0, "availability": 1.0}]}
        )
        raw["model"]["closure"]["gauge_reference"] = None
        raw["execution"]["extracellular_capacity"] = 2
        raw["execution"]["membrane_capacity"] = 2
        raw = cfx.with_compartments(
            raw,
            [cfx.compartment(cid="lumen", node="port_0", patch="mem_0", owner="cell_0", reference=None)],
        )
        return raw, cfe.PORT_MUST_BE_FINITE, "parse"

    def _liquid_routing_refused():
        from tests.unit import test_liquid_routing as tlr

        raw = _fr84_raw()
        raw = tlr.routed(raw, flows={}, inlet_mM={})
        return raw, f"{cfe.UNSUPPORTED_COMP}|liquid_routing", "parse"

    def _face_on_port(law):
        raw = _fr84_raw()
        raw["model"]["extracellular"].append(
            {
                "id": "bath",
                "volume_pL": 1e6,
                "initial_amount_fmol": {"Na": 145e6, "K": 5e6, "Cl": 150e6, "S": 2e6},
                "fixed_charge_equivalent_fmol": 0.0,
                "initial_charge_C": 0.0,
                "reservoir": True,
                "boundary_potential_V": 0.0,
            }
        )
        raw["model"]["membranes"].append(
            {
                "id": "mem_bath",
                "inside": "cell_0",
                "outside": "bath",
                "area_m2": 1e-10,
                "capacitance_F": 1e-12,
                "permeability_m_per_s": {"Na": 0.0, "K": 0.0, "Cl": 0.0, "S": 0.0},
                "law": "cells.route.constant_field@1",
                "pump": None,
                "calcium_pump": None,
            }
        )
        raw["experiment"]["membrane_controls"].append(
            {"membrane_id": "mem_bath", "schedule": [{"time": 0.0, "availability": 1.0}]}
        )
        raw["model"]["closure"]["gauge_reference"] = None
        raw["model"]["faces"].append(
            {
                "id": "face_bath_port",
                "sender": "bath",
                "receiver": "port_0",
                "area_m2": 1e-10,
                "length_m": 1e-5,
                "law": law,
                "diffusivity_m2_per_s": {"Na": 1e-12, "K": 1e-12, "Cl": 1e-12, "S": 1e-12},
            }
        )
        raw["execution"]["extracellular_capacity"] = 2
        raw["execution"]["membrane_capacity"] = 2
        raw["execution"]["face_capacity"] = 1
        return raw, cfe.UNSUPPORTED_COMP, "parse"

    return [
        pytest.param(_charged_grid, id="charged_species"),
        pytest.param(_stage_read_grid, id="stage_read_species"),
        pytest.param(_reservoir_port, id="reservoir_port"),
        pytest.param(_vol_mismatch, id="port_volume_mismatch"),
        pytest.param(_stage_mismatch, id="initial_stage_mismatch"),
        pytest.param(_non_neutral_perm, id="port_non_neutral_membrane"),
        pytest.param(_rotor_on_port, id="rotor_on_port"),
        pytest.param(_multi_cell, id="multi_cell"),
        pytest.param(_neg_diff, id="negative_diffusivity"),
        pytest.param(_mismatched_periodic, id="mismatched_periodic_bc"),
        pytest.param(_oob_waypoint, id="trajectory_oob"),
        pytest.param(_bad_interval, id="invalid_interval"),
        pytest.param(_stiff_substeps, id="stiff_diffusion_substeps"),
        pytest.param(_gpu_backend, id="gpu_backend"),
        pytest.param(_rk4_solver, id="rk4_solver"),
        pytest.param(_x2_attached, id="x2_energy_check"),
        pytest.param(_projective_attached, id="projective_mode"),
        pytest.param(_overlapping_ports_bind, id="overlapping_ports_bind"),
        pytest.param(_sole_rows_conflict, id="sole_rows_conflict"),
        pytest.param(_osmotic_water_refused, id="osmotic_water_partner"),
        pytest.param(_compartment_port_refused, id="compartment_port"),
        pytest.param(_liquid_routing_refused, id="liquid_routing_partner"),
        pytest.param(
            lambda: _face_on_port("cells.route.logmean_electrodiffusion@1"),
            id="extracellular_face_on_port",
        ),
        pytest.param(
            lambda: (
                _face_on_port("cells.route.logmean_electrodiffusion_forms@1")[0],
                f"{cfe.UNSUPPORTED_COMP}|know no forms face",
                "parse",
            ),
            id="forms_face_on_port",
        ),
    ]


@pytest.mark.parametrize("builder", _fr84_refusal_cases())
def test_continuum_field_exchange_definition_and_attached_refusals(builder):
    """All Phase 1 definition-time and bind-time fail-closed refusals raise ConfigError."""
    raw, pattern, stage = builder()
    if stage == "parse":
        with pytest.raises(ConfigError, match=pattern):
            parse_spec(raw)
    else:
        spec = parse_spec(raw)
        with pytest.raises(ConfigError, match=pattern):
            get_model(spec.model).initial_values(spec)


def test_continuum_field_exchange_runtime_refusals():
    """Fail-closed runtime refusals: overlapping moving ports, out-of-bounds position, step size
    mismatch, and own_valid rejecting negative heat, non-positive inventory, or bad clock phase."""
    # 1. Two initially disjoint ports that collide at t = 0.02 -> apply_event returns valid=False
    raw = _fr84_raw(
        grid_shape=(8, 4, 1),
        k_exch=1,
        dt=0.01,
        end=0.04,
        init_pos=(1.5e-6, 1.5e-6, 0.5e-6),
        waypoints=[
            {"time": 0.0, "position_m": [1.5e-6, 1.5e-6, 0.5e-6]},
            {"time": 0.02, "position_m": [3.5e-6, 1.5e-6, 0.5e-6]},
        ],
        extra_ports=[
            {
                "id": "p1",
                "outside_node": "port_1",
                "initial_position_m": (6.5e-6, 1.5e-6, 0.5e-6),
                "waypoints": [
                    {"time": 0.0, "position_m": [6.5e-6, 1.5e-6, 0.5e-6]},
                    {"time": 0.02, "position_m": [3.6e-6, 1.5e-6, 0.5e-6]},
                ],
            }
        ],
    )
    spec = parse_spec(raw)
    model = get_model(spec.model)
    op = model.operators[0]
    state, p = model.initial_values(spec)
    controls = control_values(spec, [0.0, 0.02])
    ctrl_collide = type(controls)(*(v[1] for v in controls))
    st_at_2 = state._replace(field_step_count=np.array([2], dtype=np.int64))
    out, ok = op.event(st_at_2, ctrl_collide, p, xp=np)
    assert not bool(ok) and np.array_equal(out.field_amount_fmol, st_at_2.field_amount_fmol)

    # 2. Out-of-bounds runtime position -> valid=False and start state returned
    ctrl_oob = ctrl_collide._replace(
        field_port_anchor_position_m=np.array([[9.5e-6, 1.5e-6, 0.5e-6], [6.5e-6, 1.5e-6, 0.5e-6]])
    )
    out_oob, ok_oob = op.event(state, ctrl_oob, p, xp=np)
    assert not bool(ok_oob) and not bool(op.control_valid(ctrl_oob, p, xp=np))
    assert np.array_equal(out_oob.field_amount_fmol, state.field_amount_fmol)

    # 3. Step size mismatch -> bind_check_steps raises ConfigError & half_step returns valid=False
    with pytest.raises(ConfigError, match="step_size_mismatch"):
        op.bind_check_steps(spec, spec.model.operators[0], spec.experiment.operators[0].data, model)(
            np.array([0.01, 0.015])
        )
    ctrl0 = type(controls)(*(v[0] for v in controls))
    _, ok_h = op.half_step(state, 0.0075, ctrl0, p, xp=np)
    assert not bool(ok_h)

    # 4. own_valid rejects negative heat, non-positive grid inventory, and non-zero half_phase
    assert not bool(op.domain_valid(state._replace(field_stencil_dissipated_energy_pJ=np.array([-1e-9, 0.0])), p, None, xp=np))
    assert not bool(op.domain_valid(state._replace(field_diff_dissipated_energy_pJ=np.array([-1e-9])), p, None, xp=np))
    bad_grid = state.field_amount_fmol.copy()
    bad_grid[0, 0, 0, 0] = 0.0
    assert not bool(op.domain_valid(state._replace(field_amount_fmol=bad_grid), p, None, xp=np))
    assert not bool(op.domain_valid(state._replace(field_half_phase=np.array([1], dtype=np.int64)), p, None, xp=np))

    # 5. Direct forms_faces guard in _check_port_membranes_and_multi_cell
    from dataclasses import replace

    from cells.operators import continuum_field_exchange as cfe

    fake_forms_spec = replace(
        spec,
        model=replace(
            spec.model,
            forms_faces=(SimpleNamespace(id="forms_face_0", sender="bath", receiver="port_0"),),
        ),
    )
    with pytest.raises(ConfigError, match=cfe.UNSUPPORTED_COMP):
        cfe._check_port_membranes_and_multi_cell(fake_forms_spec, spec.model.operators[0])


def test_continuum_grid_uniform_stencil_return_heat_and_degenerate_limits():
    """FR-84 Theorem 3 degenerate limits: single-voxel (w=1) and zero-transfer (dS=0) give exact
    0.0 heat, whereas a uniform multi-voxel stencil (C_m == C_in, 0 < w_m < 1) eliminates Q_pre
    only and releases strictly positive return homogenization heat Q_ret == dF_stage - dF_grid."""
    from cells.numerics import continuum_grid as cg

    t_K = 310.0
    v_vox = 1.0
    rt_d = Decimal("1e-3") * R_SI * Decimal("310")

    grid_two = np.array([[[[1.0, 1.0]]]], dtype=np.float64)
    idx_two = np.array([[0, 1]], dtype=np.int64)
    w_two = np.array([[0.5, 0.5]], dtype=np.float64)
    n_in = cg.sample_ports(grid_two, idx_two, w_two, xp=np)
    assert float(n_in[0, 0]) == 1.0

    # Uptake dS = +0.5 fmol (n_out = 0.5, voxels 1.0 -> 0.75) and secretion dS = -0.5 fmol (1.5, -> 1.25)
    cases = (
        (
            0.5,
            0.75,
            float(rt_d * (Decimal("0.5") * Decimal("0.5").ln() - Decimal("1.5") * Decimal("0.75").ln())),
        ),
        (
            1.5,
            1.25,
            float(rt_d * (Decimal("1.5") * Decimal("1.5").ln() - Decimal("2.5") * Decimal("1.25").ln())),
        ),
    )
    for n_out_val, vox_after, q_exact in cases:
        n_out = np.array([[n_out_val]], dtype=np.float64)
        g1, q, df_st, mag, ok = cg.unstage_ports(grid_two, idx_two, w_two, n_in, n_out, v_vox, t_K, xp=np)
        assert bool(ok) and np.allclose(g1.ravel(), [vox_after, vox_after], atol=1e-15, rtol=0.0)
        assert np.isfinite(q[0]) and np.isfinite(df_st[0]) and np.isfinite(mag[0])
        assert float(q[0]) > 0.0 and abs(float(q[0]) - q_exact) < 1e-14
        df_grid = float(np.sum(cg.ideal_dF_endpoints_pJ(grid_two, g1, v_vox, t_K, xp=np)))
        assert abs(df_grid - float(df_st[0]) + float(q[0])) < 1e-14

    # Single-voxel w = [1.0] (both signs) and dS = 0 (both stencils) give exact 0.0 heat
    grid_one = np.array([[[[1.0]]]], dtype=np.float64)
    idx_one = np.array([[0]], dtype=np.int64)
    w_one = np.array([[1.0]], dtype=np.float64)
    n_in_one = np.array([[1.0]], dtype=np.float64)
    for n_out_val in (0.5, 1.5, 1.0):
        _, q1, _, _, ok1 = cg.unstage_ports(
            grid_one, idx_one, w_one, n_in_one, np.array([[n_out_val]]), v_vox, t_K, xp=np
        )
        assert bool(ok1) and float(q1[0]) == 0.0
    _, q_zero, df_zero, _, ok_zero = cg.unstage_ports(grid_two, idx_two, w_two, n_in, n_in, v_vox, t_K, xp=np)
    assert bool(ok_zero) and float(q_zero[0]) == 0.0 and float(df_zero[0]) == 0.0


def test_continuum_field_extreme_depletion_and_nonfinite_guards(monkeypatch):
    """FR-84 FP64 extreme-depletion (1 -> 2^-53 vs 1 -> 2^-54 fmol) and nonfinite guards:
    - nearest (w=1): accepts 2^-53, refuses 2^-54 fail-closed preserving voxel 1.0 with finite
      df_stage/mag_stage and zero RuntimeWarning (both unstage_ports [np & jit jnp] and half_step);
    - multi-voxel (w=[0.5, 0.5]): accepts 2^-54 with finite df_stage/mag_stage, zero NaN/RuntimeWarning,
      and < 1e-14 pJ energy closure (both unstage_ports [np & jit jnp] and half_step);
    - apply_event restaging and _grid_energy_residual/_grid_energy_magnitude at 1 -> 2^-54 stay
      finite with zero NaN/RuntimeWarning;
    - planted non-positive / NaN endpoints and monkeypatched nonfinite df_stage fail closed cleanly."""
    import warnings

    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe

    t_K = 310.0
    v_vox = 1.0
    tiny_53 = 2.0**-53
    tiny_54 = 2.0**-54

    unstage_jnp = jax.jit(lambda g, i, w, ni, no: cg.unstage_ports(g, i, w, ni, no, v_vox, t_K, xp=jnp))
    df_jnp = jax.jit(
        lambda s0, s1, vol: (
            cg.ideal_dF_endpoints_pJ(s0, s1, vol, t_K, xp=jnp),
            cg.ideal_dF_endpoints_magnitude_pJ(s0, s1, vol, t_K, xp=jnp),
        )
    )

    def _exact_df_dec(n0, n1, vol):
        n0_d = Decimal.from_float(float(n0))
        n1_d = Decimal.from_float(float(n1))
        v_d = Decimal.from_float(float(vol))
        rt_d = Decimal("1e-3") * R_SI * Decimal("310")
        return float(rt_d * (n1_d * ((n1_d / v_d).ln() - 1) - n0_d * ((n0_d / v_d).ln() - 1)))

    # 1. Kernel unstage_ports & endpoint checks in both NumPy and jitted JAX (zero RuntimeWarning)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for xp, unstage_fn, df_fn in (
            (
                np,
                lambda g, i, w, ni, no: cg.unstage_ports(g, i, w, ni, no, v_vox, t_K, xp=np),
                lambda s0, s1, vol: (
                    cg.ideal_dF_endpoints_pJ(s0, s1, vol, t_K, xp=np),
                    cg.ideal_dF_endpoints_magnitude_pJ(s0, s1, vol, t_K, xp=np),
                ),
            ),
            (jnp, unstage_jnp, df_jnp),
        ):
            g_one = xp.asarray([[[[1.0]]]], dtype=xp.float64)
            idx_one = xp.asarray([[0]], dtype=xp.int64)
            w_one = xp.asarray([[1.0]], dtype=xp.float64)
            n_in = xp.asarray([[1.0]], dtype=xp.float64)

            # Nearest 1.0 -> 2^-53: accepted
            g53, q53, df53, mag53, ok53 = unstage_fn(
                g_one, idx_one, w_one, n_in, xp.asarray([[tiny_53]], dtype=xp.float64)
            )
            assert bool(ok53) and float(np.asarray(g53).ravel()[0]) == tiny_53
            assert float(np.asarray(q53)[0]) == 0.0
            assert np.isfinite(float(np.asarray(df53)[0])) and np.isfinite(float(np.asarray(mag53)[0]))
            df_g53 = float(np.sum(cg.ideal_dF_endpoints_pJ(np.asarray(g_one), np.asarray(g53), v_vox, t_K, xp=np)))
            assert abs(df_g53 - float(np.asarray(df53)[0]) + float(np.asarray(q53)[0])) < 1e-14

            # Nearest 1.0 -> 2^-54: refused fail-closed, original voxel 1.0 preserved, finite df_stage/mag_stage
            g54, q54, df54, mag54, ok54 = unstage_fn(
                g_one, idx_one, w_one, n_in, xp.asarray([[tiny_54]], dtype=xp.float64)
            )
            assert not bool(ok54) and float(np.asarray(g54).ravel()[0]) == 1.0
            assert np.isfinite(float(np.asarray(q54)[0]))
            assert np.isfinite(float(np.asarray(df54)[0])) and np.isfinite(float(np.asarray(mag54)[0]))

            # Multi-voxel w = [0.5, 0.5] at 1.0 -> 2^-54: accepted, finite, exact energy closure
            g_two = xp.asarray([[[[1.0, 1.0]]]], dtype=xp.float64)
            idx_two = xp.asarray([[0, 1]], dtype=xp.int64)
            w_two = xp.asarray([[0.5, 0.5]], dtype=xp.float64)
            gm, qm, dfm, magm, okm = unstage_fn(
                g_two, idx_two, w_two, n_in, xp.asarray([[tiny_54]], dtype=xp.float64)
            )
            assert bool(okm) and np.array_equal(np.asarray(gm).ravel(), np.array([0.5, 0.5]))
            assert np.isfinite(float(np.asarray(qm)[0])) and float(np.asarray(qm)[0]) > 0.0
            assert np.isfinite(float(np.asarray(dfm)[0])) and np.isfinite(float(np.asarray(magm)[0]))
            df_gm = float(np.sum(cg.ideal_dF_endpoints_pJ(np.asarray(g_two), np.asarray(gm), v_vox, t_K, xp=np)))
            assert abs(df_gm - float(np.asarray(dfm)[0]) + float(np.asarray(qm)[0])) < 1e-14

            # Extreme ratio overflow/underflow & s0/volume overflow/underflow vs 50-digit Decimal
            extreme_pairs = [
                (1e-200, 1e200, 1.0),
                (1e-300, 1e10, 1.0),
                (1e200, 1e-200, 1.0),
                (1e300, 2e300, 1e-20),
                (1e-307, 2e-307, 1e15),
            ]
            if xp is np:
                # Subnormal endpoints (< DBL_MIN) checked in NumPy (XLA CPU flushes subnormals to 0)
                extreme_pairs.extend([(1e-315, 1.0, 1.0), (1e-315, 2e-315, 1e15)])
            for s0_v, s1_v, vol_v in extreme_pairs:
                val_e, mag_e = df_fn(
                    xp.asarray(s0_v, dtype=xp.float64),
                    xp.asarray(s1_v, dtype=xp.float64),
                    xp.asarray(vol_v, dtype=xp.float64),
                )
                want_e = _exact_df_dec(s0_v, s1_v, vol_v)
                got_e = float(np.asarray(val_e))
                assert np.isfinite(got_e) and np.isfinite(float(np.asarray(mag_e)))
                assert abs(got_e - want_e) <= 1e-13 * max(abs(want_e), 1e-300), (s0_v, s1_v, vol_v)

            # Ultra-extreme 2-voxel uptake 1e200 -> 1e-200 (gamma underflows to 0 -> phi(0+) == 1.0)
            g_big = xp.asarray([[[[1e200, 1e200]]]], dtype=xp.float64)
            gb1, qb, dfb, magb, okb = unstage_fn(
                g_big, idx_two, w_two, xp.asarray([[1e200]], dtype=xp.float64), xp.asarray([[1e-200]], dtype=xp.float64)
            )
            assert bool(okb) and np.isfinite(float(np.asarray(qb)[0])) and float(np.asarray(qb)[0]) > 0.0
            assert np.isfinite(float(np.asarray(dfb)[0])) and np.isfinite(float(np.asarray(magb)[0]))
            df_gb = float(np.sum(cg.ideal_dF_endpoints_pJ(np.asarray(g_big), np.asarray(gb1), v_vox, t_K, xp=np)))
            assert abs(df_gb - float(np.asarray(dfb)[0]) + float(np.asarray(qb)[0])) < 1e-13 * abs(
                float(np.asarray(dfb)[0])
            )

            # Planted non-positive / NaN endpoint & volume guards + grid = +inf (uptake & secretion)
            for bad_end in (0.0, -1.0, np.nan):
                val, mag_val = df_fn(
                    xp.asarray(1.0, dtype=xp.float64),
                    xp.asarray(bad_end, dtype=xp.float64),
                    xp.asarray(v_vox, dtype=xp.float64),
                )
                assert np.isnan(float(np.asarray(val))) and np.isnan(float(np.asarray(mag_val)))
            for bad_vol in (0.0, -1.0, np.nan, np.inf):
                val_v, mag_v = df_fn(
                    xp.asarray(1.0, dtype=xp.float64),
                    xp.asarray(0.5, dtype=xp.float64),
                    xp.asarray(bad_vol, dtype=xp.float64),
                )
                assert np.isnan(float(np.asarray(val_v))) and np.isnan(float(np.asarray(mag_v)))
            val0, _ = df_fn(
                xp.asarray(0.0, dtype=xp.float64),
                xp.asarray(1.0, dtype=xp.float64),
                xp.asarray(v_vox, dtype=xp.float64),
            )
            assert np.isnan(float(np.asarray(val0)))
            for bad_out in (0.0, np.nan):
                g_bad, _, _, _, ok_bad = unstage_fn(
                    g_two, idx_two, w_two, n_in, xp.asarray([[bad_out]], dtype=xp.float64)
                )
                assert not bool(ok_bad) and np.array_equal(np.asarray(g_bad), np.asarray(g_two))
            g_inf = xp.asarray([[[[np.inf, 1.0]]]], dtype=xp.float64)
            for n_out_v in (0.5, 1.5):
                g_inf_out, _, _, _, ok_inf = unstage_fn(
                    g_inf, idx_two, w_two, n_in, xp.asarray([[n_out_v]], dtype=xp.float64)
                )
                assert not bool(ok_inf) and np.array_equal(np.asarray(g_inf_out), np.asarray(g_inf))

    # 2. Public ContinuumFieldExchange half_step, apply_event & grid energy ledger at 2^-53 vs 2^-54
    # Use spacing (1e-4, 1e-5, 1e-6) so V_vox == 1.0 pL exactly in IEEE-754 float64.
    raw_near = _fr84_raw(
        grid_shape=(2, 1, 1),
        spacing_m=(1e-4, 1e-5, 1e-6),
        bc_x="neumann",
        bc_y="neumann",
        bc_z="neumann",
        diffusivity=0.0,
        footprint="nearest",
        k_exch=1,
        dt=0.01,
        end=0.02,
        init_pos=(0.5e-4, 0.5e-5, 0.5e-6),
        c_grid_init={"form": "explicit_array", "concentration_mM": [tiny_54, 1.0]},
    )
    spec_near = parse_spec(raw_near)
    model_near = get_model(spec_near.model)
    op_near = model_near.operators[0]
    st_near0, p_near0 = model_near.initial_values(spec_near)
    assert float(p_near0.field_voxel_volume_pL) == 1.0
    s_row = int(p_near0.field_species_rows[0])
    p_slot = int(p_near0.field_port_outside_slots[0])
    ctrls_near = control_values(spec_near, [0.0])
    ctrl_near0 = type(ctrls_near)(*(v[0] for v in ctrls_near))
    ctrl_at_vox1 = ctrl_near0._replace(
        field_port_anchor_position_m=np.array([[1.5e-4, 0.5e-5, 0.5e-6]], dtype=np.float64)
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        st_ev, ok_ev = op_near.event(st_near0, ctrl_at_vox1, p_near0, xp=np)
        assert bool(ok_ev)
        st_h1, ok_h1 = op_near.half_step(st_ev, 0.005, ctrl_at_vox1, p_near0, xp=np)
        assert bool(ok_h1)

        # Deplete staging node to 2^-53 (ref=2^-54, inc=2^-54 -> n_now=2^-53): accepted
        inc_53 = st_h1.extracellular_amount_increment.copy()
        inc_53[s_row, p_slot] = tiny_54
        st_post53, ok_post53 = op_near.half_step(
            st_h1._replace(extracellular_amount_increment=inc_53), 0.005, ctrl_at_vox1, p_near0, xp=np
        )
        assert bool(ok_post53) and float(st_post53.field_amount_fmol[0, 0, 0, 1]) == tiny_53
        assert abs(float(op_near.own_ledgers(st_post53, p_near0, xp=np)["field_grid_energy"])) < 1e-14

        # Deplete staging node to 2^-54 (ref=2^-54, inc=0.0 -> n_now=2^-54): refused, voxel 1.0 preserved
        inc_54 = st_h1.extracellular_amount_increment.copy()
        inc_54[s_row, p_slot] = 0.0
        st_post54, ok_post54 = op_near.half_step(
            st_h1._replace(extracellular_amount_increment=inc_54), 0.005, ctrl_at_vox1, p_near0, xp=np
        )
        assert not bool(ok_post54) and float(st_post54.field_amount_fmol[0, 0, 0, 1]) == 1.0

        # apply_event restaging 1.0 -> 2^-54 back onto voxel 0 (ref=2^-54, inc=1.0 -> n_after=2^-54)
        st_restage, ok_restage = op_near.event(st_ev, ctrl_near0, p_near0, xp=np)
        assert bool(ok_restage)
        want_restage = float(cg.ideal_dF_endpoints_pJ(np.array(1.0), np.array(tiny_54), v_vox, t_K, xp=np))
        delta_rf = float(st_restage.field_restage_free_energy_pJ[0] - st_ev.field_restage_free_energy_pJ[0])
        assert np.isfinite(delta_rf) and abs(delta_rf - want_restage) < 1e-14
        assert np.isfinite(float(st_restage.field_energy_magnitude_pJ[0]))

        # _grid_energy_residual & _grid_energy_magnitude at 1.0 -> 2^-54 (finite, exact) and 0.0 (NaN)
        grid_dep = st_near0.field_amount_fmol.copy()
        grid_dep[0, 0, 0, 1] = tiny_54
        row_dep = st_near0._replace(
            field_amount_fmol=grid_dep,
            field_stage_inner_energy_pJ=np.array([want_restage], dtype=np.float64),
        )
        res_dep = float(cfe._grid_energy_residual(row_dep, p_near0, xp=np))
        mag_dep = float(cfe._grid_energy_magnitude(row_dep, p_near0, xp=np))
        assert np.isfinite(res_dep) and abs(res_dep) < 1e-14 and np.isfinite(mag_dep)
        grid_zero = grid_dep.copy()
        grid_zero[0, 0, 0, 1] = 0.0
        assert np.isnan(float(cfe._grid_energy_residual(row_dep._replace(field_amount_fmol=grid_zero), p_near0, xp=np)))

    # 3. Public half_step multi-voxel (w=[0.5, 0.5]) at 1.0 -> 2^-54 + anchor-grid restage refusal
    raw_multi = _fr84_raw(
        grid_shape=(3, 1, 1),
        spacing_m=(1e-4, 1e-5, 1e-6),
        bc_x="neumann",
        bc_y="neumann",
        bc_z="neumann",
        diffusivity=0.0,
        footprint="trilinear",
        k_exch=1,
        dt=0.01,
        end=0.02,
        init_pos=(0.5e-4, 0.5e-5, 0.5e-6),
        c_grid_init={"form": "explicit_array", "concentration_mM": [tiny_54, 1.0, 1.0]},
    )
    spec_multi = parse_spec(raw_multi)
    model_multi = get_model(spec_multi.model)
    op_multi = model_multi.operators[0]
    st_m0, p_m0 = model_multi.initial_values(spec_multi)
    ctrls_m = control_values(spec_multi, [0.0])
    ctrl_mid = type(ctrls_m)(*(v[0] for v in ctrls_m))._replace(
        field_port_anchor_position_m=np.array([[2.0e-4, 0.5e-5, 0.5e-6]], dtype=np.float64)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        st_ev, ok_ev = op_multi.event(st_m0, ctrl_mid, p_m0, xp=np)
        assert bool(ok_ev) and float(st_ev.field_stage_in_amount_fmol[0, 0]) == 1.0
        st_h1, ok_h1 = op_multi.half_step(st_ev, 0.005, ctrl_mid, p_m0, xp=np)
        assert bool(ok_h1)
        inc_54 = st_h1.extracellular_amount_increment.copy()
        inc_54[s_row, p_slot] = 0.0
        st_post, ok_post = op_multi.half_step(
            st_h1._replace(extracellular_amount_increment=inc_54), 0.005, ctrl_mid, p_m0, xp=np
        )
        assert bool(ok_post)
        assert np.array_equal(st_post.field_amount_fmol[0, 0, 0, 1:], np.array([0.5, 0.5]))
        assert np.isfinite(float(st_post.field_stage_inner_energy_pJ[0]))
        assert np.isfinite(float(st_post.field_stencil_dissipated_energy_pJ[0]))
        assert np.isfinite(float(st_post.field_energy_magnitude_pJ[0]))
        assert abs(float(op_multi.own_ledgers(st_post, p_m0, xp=np)["field_grid_energy"])) < 1e-14

    # Unrepresentable restage on 1.0 anchor (ref=1.0, inc=0.0 -> n_in=2^-54 makes ref+inc==0.0): refused
    raw_ref1 = _fr84_raw(
        grid_shape=(2, 1, 1),
        spacing_m=(1e-4, 1e-5, 1e-6),
        bc_x="neumann",
        bc_y="neumann",
        bc_z="neumann",
        diffusivity=0.0,
        footprint="nearest",
        k_exch=1,
        dt=0.01,
        end=0.02,
        init_pos=(0.5e-4, 0.5e-5, 0.5e-6),
        c_grid_init={"form": "explicit_array", "concentration_mM": [1.0, tiny_54]},
    )
    spec_ref1 = parse_spec(raw_ref1)
    model_ref1 = get_model(spec_ref1.model)
    op_ref1 = model_ref1.operators[0]
    st_r1, p_r1 = model_ref1.initial_values(spec_ref1)
    ctrl_r1 = control_values(spec_ref1, [0.0])
    ctrl_r1_v1 = type(ctrl_r1)(*(v[0] for v in ctrl_r1))._replace(
        field_port_anchor_position_m=np.array([[1.5e-4, 0.5e-5, 0.5e-6]], dtype=np.float64)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out_r1, ok_r1 = op_ref1.event(st_r1, ctrl_r1_v1, p_r1, xp=np)
        assert not bool(ok_r1)
        assert np.array_equal(out_r1.extracellular_amount_increment, st_r1.extracellular_amount_increment)

    # Large-ratio restaging in apply_event: 1e-300 -> 1e+10 mM (s1 / s0 > DBL_MAX) succeeds cleanly
    raw_jump = _fr84_raw(
        grid_shape=(2, 1, 1),
        spacing_m=(1e-4, 1e-5, 1e-6),
        bc_x="neumann",
        bc_y="neumann",
        bc_z="neumann",
        diffusivity=0.0,
        footprint="nearest",
        k_exch=1,
        dt=0.01,
        end=0.02,
        init_pos=(0.5e-4, 0.5e-5, 0.5e-6),
        c_grid_init={"form": "explicit_array", "concentration_mM": [1e-300, 1e10]},
    )
    spec_jump = parse_spec(raw_jump)
    model_jump = get_model(spec_jump.model)
    op_jump = model_jump.operators[0]
    st_j0, p_j0 = model_jump.initial_values(spec_jump)
    ctrl_j = control_values(spec_jump, [0.0])
    ctrl_j_v1 = type(ctrl_j)(*(v[0] for v in ctrl_j))._replace(
        field_port_anchor_position_m=np.array([[1.5e-4, 0.5e-5, 0.5e-6]], dtype=np.float64)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        st_j1, ok_j1 = op_jump.event(st_j0, ctrl_j_v1, p_j0, xp=np)
        assert bool(ok_j1)
        want_j = _exact_df_dec(1e-300, 1e10, v_vox)
        got_j = float(st_j1.field_restage_free_energy_pJ[0])
        assert np.isfinite(got_j) and abs(got_j - want_j) <= 1e-13 * abs(want_j)
        assert np.isfinite(float(st_j1.field_energy_magnitude_pJ[0]))

    # 4. Planted nonfinite df_stage guard (df_ok) in unstage_ports
    monkeypatch.setattr(cg, "ideal_dF_endpoints_pJ", lambda *a, **kw: np.full((1, 1), np.nan))
    g_two = np.array([[[[1.0, 1.0]]]], dtype=np.float64)
    g_out, _, df_out, _, ok_planted = cg.unstage_ports(
        g_two,
        np.array([[0, 1]], dtype=np.int64),
        np.array([[0.5, 0.5]], dtype=np.float64),
        np.array([[1.0]]),
        np.array([[0.5]]),
        v_vox,
        t_K,
        xp=np,
    )
    assert not bool(ok_planted) and np.isnan(float(df_out[0])) and np.array_equal(g_out, g_two)


# ------------------------------------------------------------------ FR-84 Phase 2a Law A* (Tier 1 host-only)


def test_continuum_grid_law_a_star_overlap_32_ports_permutation_and_faults():
    """FR-84 Phase 2a Law A* kernel suite (NumPy + jax.jit jnp, zero RuntimeWarning, ~1 s):
    (1) unrescaled Law A counterexample at W_v=2 vs exact Law A* volume partitioning;
    (2) 2-cell 62.5% (W_v=1.25) and 100% (W_v=2.0) overlap with bitwise 0.0 permutation symmetry;
    (3) 32 heavily overlapping ports (max W_v > 6, 100x jump, 99.99% depletion + secretion + zero)
        closing energy, mass, slot debits, and reversed/shuffled permutation invariance;
    (4) disjoint reduction matching Phase 1 unstage_ports;
    (5) planted faults (corrupted sigma, non-positive stock, +inf grid, NaN, OOB index)."""
    import warnings

    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from cells.laws.electrochemistry import R
    from cells.numerics import continuum_grid as cg

    t_K = 310.0
    v_vox = 1.0
    rt = 1e-3 * R * t_K

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # 1. Exact unrescaled Law A counterexample at W_v = 2 (docs §2.1) vs Law A*
        n_v0 = 1.0
        assert n_v0 * (1.0 - 0.6 - 0.6) < 0.0  # Unrescaled 60% uptake drives voxel negative
        df_unrescaled = 2.0 * float(cg.ideal_dF_endpoints_pJ(1.0, 0.8, v_vox, t_K, xp=np))
        df_vox_20 = float(cg.ideal_dF_endpoints_pJ(1.0, 0.6, v_vox, t_K, xp=np))
        assert df_unrescaled - df_vox_20 < -0.10  # Unrescaled Law A violates Second Law (-0.1303 pJ)

        g_1v = np.array([[[[1.0]]]], dtype=np.float64)
        idx_2same = np.array([[0], [0]], dtype=np.int64)
        w_2same = np.array([[1.0], [1.0]], dtype=np.float64)
        sig2, wvox2 = cg.compute_overlap_partitions(idx_2same, w_2same, 1, xp=np)
        assert np.array_equal(wvox2, np.array([2.0]))
        assert np.array_equal(sig2, np.array([0.5, 0.5]))
        nin_2 = cg.sample_ports_partitioned(g_1v, idx_2same, w_2same, sig2, xp=np)
        assert np.array_equal(nin_2, np.array([[0.5, 0.5]]))
        # Symmetric 60% depletion on identical uniform voxel: N' = 0.4 > 0, Q_stencil ~ 0 (< 1e-30)
        g_out2, q2, df2, _, sd2, ok2 = cg.unstage_ports_overlapping(
            g_1v, idx_2same, w_2same, sig2, nin_2, nin_2 * 0.4, v_vox, t_K, xp=np
        )
        assert bool(ok2)
        assert abs(float(g_out2[0, 0, 0, 0]) - 0.4) < 1e-15
        assert np.all(q2 >= 0.0) and float(np.max(q2)) < 1e-30
        assert np.allclose(np.sum(sd2, axis=2), nin_2 * 0.6, atol=1e-15, rtol=0.0)
        df_g2 = float(np.sum(cg.ideal_dF_endpoints_pJ(g_1v, g_out2, v_vox, t_K, xp=np)))
        assert abs(float(np.sum(df2)) - df_g2 - float(np.sum(q2))) < 1e-14
        # Dyadic symmetric 50% depletion: exact bitwise 0.0 heat
        _, q2_dyad, _, _, _, ok2_dyad = cg.unstage_ports_overlapping(
            g_1v, idx_2same, w_2same, sig2, nin_2, nin_2 * 0.5, v_vox, t_K, xp=np
        )
        assert bool(ok2_dyad) and np.all(q2_dyad == 0.0)

        # 2. 2-cell 62.5% overlap (W_v = 1.25) & 100% overlap (W_v = 2.0) on steep gradient, np + jit jnp
        g_grad = np.array([[[[0.01, 1.0, 0.05, 0.5]]]], dtype=np.float64)
        for idx_p, w_p, want_sig in (
            (
                np.array([[0, 1], [1, 2]], dtype=np.int64),
                np.array([[0.375, 0.625], [0.625, 0.375]], dtype=np.float64),
                np.array([0.8, 0.8]),
            ),
            (
                np.array([[0, 1], [0, 1]], dtype=np.int64),
                np.array([[0.25, 0.75], [0.25, 0.75]], dtype=np.float64),
                np.array([1.0 / 1.5, 1.0 / 1.5]),
            ),
        ):
            unstage_2_jnp = jax.jit(
                lambda g, i, wt, no: (
                    lambda sig: (
                        sig,
                        *cg.unstage_ports_overlapping(
                            g,
                            i,
                            wt,
                            sig,
                            cg.sample_ports_partitioned(g, i, wt, sig, xp=jnp),
                            no,
                            v_vox,
                            t_K,
                            xp=jnp,
                        ),
                    )
                )(cg.compute_overlap_partitions(i, wt, 4, xp=jnp)[0])
            )
            sig_np, _ = cg.compute_overlap_partitions(idx_p, w_p, 4, xp=np)
            assert np.allclose(sig_np, want_sig, atol=1e-15, rtol=0.0)
            nin_np = cg.sample_ports_partitioned(g_grad, idx_p, w_p, sig_np, xp=np)
            # Mixed: port 0 depletes 99.9%, port 1 secretes 2x
            nout_np = np.array([[nin_np[0, 0] * 1e-3, nin_np[0, 1] * 3.0]], dtype=np.float64)
            g_np, q_np, df_np, _, sd_np, ok_np = cg.unstage_ports_overlapping(
                g_grad, idx_p, w_p, sig_np, nin_np, nout_np, v_vox, t_K, xp=np
            )
            assert bool(ok_np) and np.all(g_np > 0.0) and np.all(q_np >= 0.0)
            df_g_np = float(np.sum(cg.ideal_dF_endpoints_pJ(g_grad, g_np, v_vox, t_K, xp=np)))
            assert abs(float(np.sum(df_np)) - df_g_np - float(np.sum(q_np))) < 1e-13
            assert np.allclose(np.sum(sd_np, axis=2), nin_np - nout_np, atol=1e-15, rtol=0.0)

            # Bitwise 0.0 permutation invariance for P = 2
            rev2 = np.array([1, 0])
            sig_r, _ = cg.compute_overlap_partitions(idx_p[rev2], w_p[rev2], 4, xp=np)
            g_r, q_r, df_r, _, sd_r, ok_r = cg.unstage_ports_overlapping(
                g_grad, idx_p[rev2], w_p[rev2], sig_r, nin_np[:, rev2], nout_np[:, rev2], v_vox, t_K, xp=np
            )
            assert bool(ok_r)
            assert np.array_equal(g_r, g_np)
            assert np.array_equal(q_r[rev2], q_np)
            assert np.array_equal(sd_r[:, rev2, :], sd_np)

            # JAX JIT parity
            sig_j, g_j, q_j, df_j, _, sd_j, ok_j = unstage_2_jnp(
                jnp.asarray(g_grad), jnp.asarray(idx_p), jnp.asarray(w_p), jnp.asarray(nout_np)
            )
            assert bool(ok_j)
            assert np.max(np.abs(np.asarray(sig_j) - sig_np)) < 1e-15
            assert np.max(np.abs(np.asarray(g_j) - g_np)) < 1e-15
            assert np.max(np.abs(np.asarray(q_j) - q_np)) < 1e-15
            assert np.max(np.abs(np.asarray(sd_j) - sd_np)) < 1e-15

        # 3. 32 heavily overlapping ports (max W_v > 6, 100x jump, 99.99% depletion + secretion + zero)
        rng = np.random.default_rng(20261209)
        shape32 = (4, 4, 2)
        nx, ny, nz = shape32
        n_vox32 = nx * ny * nz
        low32 = np.zeros(3, dtype=np.float64)
        dx32 = np.full(3, 1e-5, dtype=np.float64)
        per32 = np.array([True, True, False])
        # Cluster 32 ports around (1.5e-5, 1.5e-5, 0.8e-5) so max W_v > 6
        pos32 = np.column_stack(
            [
                rng.uniform(1.15e-5, 1.85e-5, size=32),
                rng.uniform(1.15e-5, 1.85e-5, size=32),
                rng.uniform(0.55e-5, 1.05e-5, size=32),
            ]
        )
        fp32 = np.full(32, cg.FOOTPRINT_TRILINEAR, dtype=np.int64)
        idx32, w32 = cg.compute_stencils(
            pos32, low32, dx32, shape32, per32, fp32, np.ones(32), 8, xp=np
        )
        sig32, wvox32 = cg.compute_overlap_partitions(idx32, w32, n_vox32, xp=np)
        assert float(np.max(wvox32)) > 6.0
        w_tilde_check = np.zeros(n_vox32, dtype=np.float64)
        np.add.at(w_tilde_check, idx32, sig32[:, None] * w32)
        assert float(np.max(w_tilde_check)) <= 1.0 + 16.0 * np.finfo(float).eps

        # 100x discontinuous jump, 2 species, scaled so total energy ~ O(1 pJ)
        grid32 = np.full((2, nz, ny, nx), 1e-3, dtype=np.float64)
        grid32[0, :, :, nx // 2 :] = 0.1
        grid32[1, :, : ny // 2, :] = 0.1
        grid32[1, :, ny // 2 :, :] = 1e-3
        nin32 = cg.sample_ports_partitioned(grid32, idx32, w32, sig32, xp=np)
        # Exact undistorted sampling: nin / (sigma * V_vox) == sample_ports / V_vox
        nraw32 = cg.sample_ports(grid32, idx32, w32, xp=np)
        assert np.allclose(nin32 / (sig32[None, :] * v_vox), nraw32 / v_vox, rtol=1e-14, atol=0.0)

        nout32 = nin32.copy()
        nout32[:, :12] = nin32[:, :12] * 1e-4  # 99.99% depletion
        nout32[:, 12:24] = nin32[:, 12:24] * 3.5  # strong secretion
        # ports 24:32 exact zero transfer
        g32_np, q32_np, df32_np, _, sd32_np, ok32_np = cg.unstage_ports_overlapping(
            grid32, idx32, w32, sig32, nin32, nout32, v_vox, t_K, xp=np
        )
        assert bool(ok32_np) and np.all(g32_np > 0.0) and np.all(q32_np >= 0.0)
        assert np.all(q32_np[24:] == 0.0) and np.all(sd32_np[:, 24:, :] == 0.0)
        ds32 = nin32 - nout32
        assert np.max(np.abs(np.sum(sd32_np, axis=2) - ds32)) < 1e-14
        assert np.max(np.abs((g32_np - grid32).sum(axis=(1, 2, 3)) + ds32.sum(axis=1))) < 1e-14
        df_g32 = float(np.sum(cg.ideal_dF_endpoints_pJ(grid32, g32_np, v_vox, t_K, xp=np)))
        assert abs(float(np.sum(df32_np)) - df_g32 - float(np.sum(q32_np))) < 1e-13

        # Reversed and random-shuffled 32-port 0-ULP bitwise permutation invariance (NumPy & JAX)
        part32_jnp = jax.jit(lambda i, wt: cg.compute_overlap_partitions(i, wt, n_vox32, xp=jnp))
        run32_jnp = jax.jit(
            lambda g, i, wt, s, ni, no: cg.unstage_ports_overlapping(
                g, i, wt, s, ni, no, v_vox, t_K, xp=jnp
            )
        )
        sig32_j, _ = part32_jnp(jnp.asarray(idx32), jnp.asarray(w32))
        g32_j, q32_j, df32_j, mag32_j, sd32_j, ok32_j = run32_jnp(
            jnp.asarray(grid32),
            jnp.asarray(idx32),
            jnp.asarray(w32),
            sig32_j,
            jnp.asarray(nin32),
            jnp.asarray(nout32),
        )
        assert bool(ok32_j)
        assert np.max(np.abs(np.asarray(g32_j) - g32_np)) < 1e-15
        assert np.max(np.abs(np.asarray(q32_j) - q32_np)) < 1e-15
        assert np.max(np.abs(np.asarray(sd32_j) - sd32_np)) < 1e-15

        for perm in (np.arange(31, -1, -1), rng.permutation(32)):
            inv_perm = np.argsort(perm)
            nin_p = np.ascontiguousarray(nin32[:, perm])
            nout_p = np.ascontiguousarray(nout32[:, perm])
            sig_p, _ = cg.compute_overlap_partitions(idx32[perm], w32[perm], n_vox32, xp=np)
            g_p, q_p, df_p, _, sd_p, ok_p = cg.unstage_ports_overlapping(
                grid32, idx32[perm], w32[perm], sig_p, nin_p, nout_p, v_vox, t_K, xp=np
            )
            assert bool(ok_p)
            assert np.array_equal(sig_p[inv_perm], sig32)
            assert np.array_equal(g_p, g32_np)
            assert np.array_equal(q_p[inv_perm], q32_np)
            assert np.array_equal(df_p[inv_perm], df32_np)
            assert np.array_equal(sd_p[:, inv_perm, :], sd32_np)

            sig_jp, _ = part32_jnp(jnp.asarray(idx32[perm]), jnp.asarray(w32[perm]))
            g_jp, q_jp, df_jp, mag_jp, sd_jp, ok_jp = run32_jnp(
                jnp.asarray(grid32),
                jnp.asarray(idx32[perm]),
                jnp.asarray(w32[perm]),
                sig_jp,
                jnp.asarray(nin_p),
                jnp.asarray(nout_p),
            )
            assert bool(ok_jp)
            assert np.array_equal(np.asarray(sig_jp)[inv_perm], np.asarray(sig32_j))
            assert np.array_equal(np.asarray(g_jp), np.asarray(g32_j))
            assert np.array_equal(np.asarray(q_jp)[inv_perm], np.asarray(q32_j))
            assert np.array_equal(np.asarray(df_jp)[inv_perm], np.asarray(df32_j))
            assert np.array_equal(np.asarray(mag_jp), np.asarray(mag32_j))
            assert np.array_equal(np.asarray(sd_jp)[:, inv_perm, :], np.asarray(sd32_j))

        # Exact zero-uptake bitwise 0.0 invariance
        g_zero, q_zero, df_zero, _, sd_zero, ok_zero = cg.unstage_ports_overlapping(
            grid32, idx32, w32, sig32, nin32, nin32, v_vox, t_K, xp=np
        )
        assert bool(ok_zero) and np.array_equal(g_zero, grid32)
        assert np.all(q_zero == 0.0) and np.all(df_zero == 0.0) and np.all(sd_zero == 0.0)

        # 3b. Order-invariance IEEE-754 boundary controls (NumPy & compiled CPU JAX):
        #     (a) 3-port allocation across all 6 permutations: exact W[0] == 1 + 2^-52 on all 6/6;
        #     (b) 2-port return (2^-55, 2^-54) on shared 1.0 fmol voxel: both orders refuse & roll back.
        import itertools

        w_ctrl = np.array(
            [[1.0, 0.0], [2.0**-53, 1.0 - 2.0**-53], [2.0**-53, 1.0 - 2.0**-53]],
            dtype=np.float64,
        )
        idx_ctrl = np.array([[0, 1], [0, 1], [0, 1]], dtype=np.int64)
        part_ctrl_jnp = jax.jit(lambda i, wt: cg.compute_overlap_partitions(i, wt, 2, xp=jnp))
        for xp_b, pfn in (
            (np, lambda i, wt: cg.compute_overlap_partitions(i, wt, 2, xp=np)),
            (jnp, part_ctrl_jnp),
        ):
            sig_ref = None
            for perm3 in itertools.permutations(range(3)):
                p_arr = list(perm3)
                sig_c, wv_c = pfn(xp_b.asarray(idx_ctrl[p_arr]), xp_b.asarray(w_ctrl[p_arr]))
                wv_np = np.asarray(wv_c, dtype=np.float64)
                sig_np = np.asarray(sig_c, dtype=np.float64)
                assert wv_np[0] == 1.0 + 2.0**-52
                inv3 = np.argsort(p_arr)
                if sig_ref is None:
                    sig_ref = sig_np[inv3]
                else:
                    assert np.array_equal(sig_np[inv3], sig_ref)

        unstage_2p_jnp = jax.jit(
            lambda g, i, wt, s, ni, no: cg.unstage_ports_overlapping(
                g, i, wt, s, ni, no, v_vox, t_K, xp=jnp
            )
        )
        for xp_b, ufn in (
            (
                np,
                lambda g, i, wt, s, ni, no: cg.unstage_ports_overlapping(
                    g, i, wt, s, ni, no, v_vox, t_K, xp=np
                ),
            ),
            (jnp, unstage_2p_jnp),
        ):
            for order_ab in ((2.0**-55, 2.0**-54), (2.0**-54, 2.0**-55)):
                g_c, q_c, _, _, sd_c, ok_c = ufn(
                    xp_b.asarray([[[[1.0]]]], dtype=xp_b.float64),
                    xp_b.asarray([[0], [0]], dtype=xp_b.int64),
                    xp_b.asarray([[1.0], [1.0]], dtype=xp_b.float64),
                    xp_b.asarray([0.5, 0.5], dtype=xp_b.float64),
                    xp_b.asarray([[0.5, 0.5]], dtype=xp_b.float64),
                    xp_b.asarray([list(order_ab)], dtype=xp_b.float64),
                )
                assert not bool(ok_c)
                assert float(np.asarray(g_c).ravel()[0]) == 1.0
                assert np.all(np.asarray(sd_c) == 0.0)
                assert np.all(np.isfinite(np.asarray(q_c)))

        # 3c. Extreme secretion (1e-300 -> 1e+10), extreme uptake (1e200 -> 1e-200), and sub-ULP
        #     uptake (1 -> 2^-54) under RuntimeWarning=error in both NumPy and compiled CPU JAX
        from decimal import Decimal, localcontext

        with localcontext() as ctx:
            ctx.prec = 70
            rt_dec = Decimal("1e-3") * Decimal("8.31446261815324") * Decimal("310")

            def _df_dec(n0_d: Decimal, n1_d: Decimal, vol_d: Decimal) -> Decimal:
                return rt_dec * (
                    n1_d * ((n1_d / vol_d).ln() - 1) - n0_d * ((n0_d / vol_d).ln() - 1)
                )

            q_nu_dec = float(
                _df_dec(Decimal("1.5e-300"), Decimal("1e10"), Decimal(1))
                - _df_dec(Decimal("1e-300"), Decimal("1e-300") + Decimal("0.5") * (Decimal("1e10") - Decimal("1.5e-300")), Decimal(1))
                - _df_dec(Decimal("2e-300"), Decimal("2e-300") + Decimal("0.5") * (Decimal("1e10") - Decimal("1.5e-300")), Decimal(1))
            )

        extreme_cases = [
            # (grid, idx, w, sigma, n_in, n_out, expect_ok, expected_q_sum)
            ([[[[1e-300]]]], [[0]], [[1.0]], [1.0], [[1e-300]], [[1e10]], True, 0.0),
            ([[[[1e-300, 1e-300]]]], [[0, 1]], [[1.0, 0.0]], [1.0], [[1e-300]], [[1e10]], True, 0.0),
            ([[[[1e-300]]]], [[0], [0]], [[1.0], [1.0]], [0.5, 0.5], [[0.5e-300, 0.5e-300]], [[1e10, 1e10]], True, 0.0),
            ([[[[1e-300, 2e-300]]]], [[0, 1]], [[0.5, 0.5]], [1.0], [[1.5e-300]], [[1e10]], True, q_nu_dec),
            ([[[[1e200]]]], [[0]], [[1.0]], [1.0], [[1e200]], [[1e-200]], False, None),
            ([[[[1e200, 1e200]]]], [[0, 1], [0, 1]], [[0.5, 0.5], [0.5, 0.5]], [0.5, 0.5], [[0.5e200, 0.5e200]], [[1e-200, 1e-200]], True, None),
            ([[[[1.0]]]], [[0]], [[1.0]], [1.0], [[1.0]], [[2.0**-54]], False, None),
            ([[[[1.0]]]], [[0], [0]], [[1.0], [1.0]], [0.5, 0.5], [[0.5, 0.5]], [[2.0**-54, 2.0**-54]], True, None),
        ]
        for g_e, i_e, w_e, s_e, ni_e, no_e, exp_ok, exp_q in extreme_cases:
            for xp_b, ufn in (
                (
                    np,
                    lambda g, i, wt, s, ni, no: cg.unstage_ports_overlapping(
                        g, i, wt, s, ni, no, v_vox, t_K, xp=np
                    ),
                ),
                (jnp, unstage_2p_jnp),
            ):
                ge_out, qe_out, dfe_out, mage_out, sde_out, oke_out = ufn(
                    xp_b.asarray(g_e, dtype=xp_b.float64),
                    xp_b.asarray(i_e, dtype=xp_b.int64),
                    xp_b.asarray(w_e, dtype=xp_b.float64),
                    xp_b.asarray(s_e, dtype=xp_b.float64),
                    xp_b.asarray(ni_e, dtype=xp_b.float64),
                    xp_b.asarray(no_e, dtype=xp_b.float64),
                )
                assert bool(oke_out) is exp_ok
                assert np.all(np.isfinite(np.asarray(qe_out)))
                assert np.all(np.isfinite(np.asarray(dfe_out)))
                assert np.all(np.isfinite(np.asarray(mage_out)))
                if not exp_ok:
                    assert np.array_equal(np.asarray(ge_out), np.asarray(g_e, dtype=np.float64))
                    assert np.all(np.asarray(sde_out) == 0.0)
                else:
                    df_ge = float(
                        np.sum(
                            cg.ideal_dF_endpoints_pJ(
                                np.asarray(g_e, dtype=np.float64),
                                np.asarray(ge_out, dtype=np.float64),
                                v_vox,
                                t_K,
                                xp=np,
                            )
                        )
                    )
                    q_sum = float(np.sum(np.asarray(qe_out)))
                    df_sum = float(np.sum(np.asarray(dfe_out)))
                    assert abs(df_sum - df_ge - q_sum) <= 1e-13 * max(1.0, abs(df_sum), abs(df_ge))
                    if exp_q is not None:
                        assert abs(q_sum - exp_q) <= 1e-14 * max(1.0, abs(exp_q))

        # Tiny u_sec -> 0+ underflow (subnormal flush in XLA CPU at 4e-310 and FP64 underflow at
        # 4e-330): verify zero RuntimeWarning, exact First-Law closure, and NumPy/JAX parity
        idx_u0 = np.array([[0, 1], [0, 1]], dtype=np.int64)
        w_u0 = np.array([[0.25, 0.75], [0.75, 0.25]], dtype=np.float64)
        sig_u0, _ = cg.compute_overlap_partitions(idx_u0, w_u0, 2, xp=np)
        for hi_val, sec_mult in ((1e10, 10.0), (1e30, 10.0), (1e30, 1.0 + 1e-10)):
            g_u0 = np.array([[[[1e-300, hi_val]]]], dtype=np.float64)
            nin_u0 = cg.sample_ports_partitioned(g_u0, idx_u0, w_u0, sig_u0, xp=np)
            nout_u0 = np.array([[1e-300, float(nin_u0[0, 1]) * sec_mult]], dtype=np.float64)
            g_un, q_un, df_un, _, _, ok_un = cg.unstage_ports_overlapping(
                g_u0, idx_u0, w_u0, sig_u0, nin_u0, nout_u0, v_vox, t_K, xp=np
            )
            g_uj, q_uj, df_uj, _, _, ok_uj = unstage_2p_jnp(
                jnp.asarray(g_u0),
                jnp.asarray(idx_u0),
                jnp.asarray(w_u0),
                jnp.asarray(sig_u0),
                jnp.asarray(nin_u0),
                jnp.asarray(nout_u0),
            )
            assert bool(ok_un) and bool(ok_uj)
            q_uj_np = np.asarray(q_uj, dtype=np.float64)
            df_uj_np = np.asarray(df_uj, dtype=np.float64)
            g_uj_np = np.asarray(g_uj, dtype=np.float64)
            assert np.all(q_un > 0.0) and np.all(q_uj_np > 0.0)
            assert np.max(np.abs(q_un - q_uj_np)) <= 1e-13 * max(1.0, float(np.max(np.abs(q_un))))
            for tag_g, tag_q, tag_df in ((g_un, q_un, df_un), (g_uj_np, q_uj_np, df_uj_np)):
                df_g_u0 = float(np.sum(cg.ideal_dF_endpoints_pJ(g_u0, tag_g, v_vox, t_K, xp=np)))
                q_s_u0 = float(np.sum(tag_q))
                df_s_u0 = float(np.sum(tag_df))
                scale_u0 = max(1.0, abs(df_s_u0), abs(df_g_u0), abs(q_s_u0))
                assert abs(df_s_u0 - df_g_u0 - q_s_u0) <= 1e-13 * scale_u0

        # 4. Disjoint reduction (sigma == 1.0) matches Phase 1 unstage_ports
        idx_disj = np.array([[0, 1], [2, 3]], dtype=np.int64)
        w_disj = np.array([[0.3, 0.7], [0.6, 0.4]], dtype=np.float64)
        sig_d, _ = cg.compute_overlap_partitions(idx_disj, w_disj, 4, xp=np)
        assert np.array_equal(sig_d, np.ones(2))
        nin_d = cg.sample_ports(g_grad, idx_disj, w_disj, xp=np)
        nout_d = np.array([[nin_d[0, 0] * 0.25, nin_d[0, 1] * 2.2]], dtype=np.float64)
        gp1, qp1, dfp1, mp1, okp1 = cg.unstage_ports(g_grad, idx_disj, w_disj, nin_d, nout_d, v_vox, t_K, xp=np)
        gp2, qp2, dfp2, mp2, _, okp2 = cg.unstage_ports_overlapping(
            g_grad, idx_disj, w_disj, sig_d, nin_d, nout_d, v_vox, t_K, xp=np
        )
        assert bool(okp1) and bool(okp2)
        assert np.max(np.abs(gp2 - gp1)) <= 1e-15
        assert np.max(np.abs(qp2 - qp1)) <= 1e-15
        assert np.max(np.abs(dfp2 - dfp1)) <= 1e-15
        assert np.max(np.abs(mp2 - mp1)) <= 1e-15

        # 5. Planted faults in both NumPy and jitted JAX (zero RuntimeWarning, input grid preserved)
        for xp, fn in (
            (
                np,
                lambda g, i, wt, s, ni, no: cg.unstage_ports_overlapping(
                    g, i, wt, s, ni, no, v_vox, t_K, xp=np
                ),
            ),
            (jnp, run32_jnp),
        ):
            # 5a. Corrupted sigma = 1.0 when W_v > 1 (volume_partition_invariant)
            gb, _, _, _, _, okb = fn(
                xp.asarray(grid32),
                xp.asarray(idx32),
                xp.asarray(w32),
                xp.ones(32, dtype=xp.float64),
                xp.asarray(nin32),
                xp.asarray(nout32),
            )
            assert not bool(okb) and np.array_equal(np.asarray(gb), grid32)

            # 5b. Invalid sigma (0.0, 1.5, NaN)
            for bad_s in (0.0, 1.5, np.nan):
                s_bad = sig32.copy()
                s_bad[0] = bad_s
                gb, _, _, _, _, okb = fn(
                    xp.asarray(grid32),
                    xp.asarray(idx32),
                    xp.asarray(w32),
                    xp.asarray(s_bad),
                    xp.asarray(nin32),
                    xp.asarray(nout32),
                )
                assert not bool(okb) and np.array_equal(np.asarray(gb), grid32)

            # 5c. Non-positive / NaN / +inf staging inventory
            for bad_v in (0.0, -1.0, np.nan, np.inf):
                no_bad = nout32.copy()
                no_bad[0, 0] = bad_v
                gb, _, _, _, _, okb = fn(
                    xp.asarray(grid32),
                    xp.asarray(idx32),
                    xp.asarray(w32),
                    xp.asarray(sig32),
                    xp.asarray(nin32),
                    xp.asarray(no_bad),
                )
                assert not bool(okb) and np.array_equal(np.asarray(gb), grid32)

            # 5d. +inf and 0.0 grid voxels
            for bad_gv in (np.inf, 0.0, -0.5):
                g_bad = grid32.copy()
                g_bad[0, 0, 0, 0] = bad_gv
                gb, _, _, _, _, okb = fn(
                    xp.asarray(g_bad),
                    xp.asarray(idx32),
                    xp.asarray(w32),
                    xp.asarray(sig32),
                    xp.asarray(nin32),
                    xp.asarray(nout32),
                )
                assert not bool(okb) and np.array_equal(np.asarray(gb), g_bad, equal_nan=True)

            # 5e. Out-of-bounds voxel index
            idx_oob = idx32.copy()
            idx_oob[0, 0] = n_vox32
            gb, _, _, _, _, okb = fn(
                xp.asarray(grid32),
                xp.asarray(idx_oob),
                xp.asarray(w32),
                xp.asarray(sig32),
                xp.asarray(nin32),
                xp.asarray(nout32),
            )
            assert not bool(okb) and np.array_equal(np.asarray(gb), grid32)
            assert rt > 0.0


def test_continuum_field_exchange_phase2a_host_sigma_switching_multi_gauge_and_refusals():
    """FR-84 Phase 2a host-only operator, multi-gauge closure, dynamic sigma_p switching, and
    fail-closed refusal tests (~0.5 s):
    - Pure finite 2-cell world using closure.gauge_references=['port_0', 'port_1'] and
      overlap_mode='volume_partitioned' round-trips through to_dict/parse_spec;
    - Dynamic sigma_p transitions (1.0 -> 0.5 -> 1.0) close BOTH whole-system energy and
      field_grid_energy to < 1e-13 pJ at every mid-interval and boundary step;
    - Extended 6-check raw-voxel auditor and slot-debit conservation pass;
    - All Phase 2a refusals (invalid_overlap_mode, port_nongrid_mover_on_overlapping_port,
      reaction/buffer on overlapping port, multi_gauge_coupled_components) fail closed."""
    from cells.definitions.pump_composite_spec import to_dict
    from cells.operators import continuum_field_exchange as cfe
    from cells.registry.models import get_model

    def _two_cell_pure_finite(
        *,
        overlap_mode="volume_partitioned",
        pos0=(0.5e-6, 0.5e-6, 0.5e-6),
        pos1=(2.5e-6, 0.5e-6, 0.5e-6),
        k_exch=2,
        diffusivity=0.0,
        waypoints=None,
        extra_species=False,
    ):
        raw = _fr84_raw(
            grid_shape=(4, 1, 1),
            spacing_m=(1e-6, 1e-6, 1e-6),
            bc_x="neumann",
            bc_y="neumann",
            bc_z="neumann",
            diffusivity=diffusivity,
            footprint="nearest",
            k_exch=k_exch,
            dt=0.01,
            end=0.06,
            init_pos=pos0,
            c_grid_init={"form": "explicit_array", "concentration_mM": [2.0, 4.0, 1.0, 3.0]},
            extra_ports=[
                {
                    "id": "p1",
                    "outside_node": "port_1",
                    "footprint": {"law": "nearest"},
                    "exchange_interval_steps": k_exch,
                    "initial_position_m": list(pos1),
                }
            ],
        )
        # Re-bind cell_1 to port_1 and make pure finite 2-component closure with gauge_references
        v_vox = 1e-3
        c_init = [2.0, 4.0, 1.0, 3.0]
        i0 = int(pos0[0] // 1e-6)
        i1 = int(pos1[0] // 1e-6)
        raw["model"]["cells"].append(
            {
                "id": "cell_1",
                "volume_pL": 1.0,
                "initial_amount_fmol": {"Na": 10.0, "K": 140.0, "Cl": 150.0, "S": 0.2},
                "fixed_charge_equivalent_fmol": 0.0,
                "initial_charge_C": 0.0,
            }
        )
        raw["model"]["extracellular"][0]["initial_amount_fmol"]["S"] = c_init[i0] * v_vox
        raw["model"]["extracellular"][1]["initial_amount_fmol"]["S"] = c_init[i1] * v_vox
        raw["model"]["membranes"][1]["inside"] = "cell_1"
        raw["model"]["closure"] = {
            "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
            "gauge_reference": None,
            "gauge_references": ["port_0", "port_1"],
        }
        raw["model"]["operators"][0]["overlap_mode"] = overlap_mode
        raw["execution"]["capacity"] = 2
        if waypoints is not None:
            raw["experiment"][cfe.TRAJECTORIES_KEY] = waypoints
        if extra_species:
            raw["model"]["species"].append({"id": "Q", "valence": 0, "standard_mu_RT": 0.0})
            for node in (*raw["model"]["cells"], *raw["model"]["extracellular"]):
                node["initial_amount_fmol"]["Q"] = 1.0 * node["volume_pL"]
            for mem in raw["model"]["membranes"]:
                mem["permeability_m_per_s"]["Q"] = 0.0
            raw["execution"]["material_balance_atol_fmol"]["Q"] = 1e-10
        return raw

    # 1. Round-trip + static variant selection + dynamic sigma_p switching (1.0 -> 0.5 -> 1.0)
    wps = {
        "p0": [
            {"time": 0.0, "position_m": [0.5e-6, 0.5e-6, 0.5e-6]},
            {"time": 0.02, "position_m": [1.5e-6, 0.5e-6, 0.5e-6]},
            {"time": 0.04, "position_m": [0.5e-6, 0.5e-6, 0.5e-6]},
        ],
        "p1": [
            {"time": 0.0, "position_m": [2.5e-6, 0.5e-6, 0.5e-6]},
            {"time": 0.02, "position_m": [1.5e-6, 0.5e-6, 0.5e-6]},
            {"time": 0.04, "position_m": [3.5e-6, 0.5e-6, 0.5e-6]},
        ],
    }
    raw = _two_cell_pure_finite(waypoints=wps, k_exch=2, diffusivity=0.0)
    spec = parse_spec(raw)
    rt_dict = to_dict(spec)
    assert rt_dict["model"]["closure"]["gauge_references"] == ["port_0", "port_1"]
    assert rt_dict["model"]["operators"][0]["overlap_mode"] == cfe.OVERLAP_PARTITIONED
    spec2 = parse_spec(rt_dict)
    assert to_dict(spec2) == rt_dict

    model = get_model(spec.model)
    assert model.operators[0] is cfe.OVERLAP_OPERATOR
    assert cfe.OVERLAP_OPERATOR.VIEW_FIELDS == ("extracellular_volume",)
    state, p = model.initial_values(spec)
    ctrl_all = control_values(spec, [0.0, 0.01, 0.02, 0.03, 0.04, 0.05])
    op = model.operators[0]
    assert np.array_equal(state.field_stage_volume_scale, np.ones(2))

    # Step through 3 intervals (6 steps): interval 0 disjoint (sigma=1), interval 1 stacked on vox 1
    # (sigma=0.5), interval 2 disjoint (sigma=1), checking EVERY mid-interval and boundary balance!
    s_row = int(p.field_species_rows[0])
    p_slots = p.field_port_outside_slots
    v_vox = float(p.field_voxel_volume_pL)
    cur = state
    sigmas_seen = []
    boundary_rows = [cur]
    for step_idx in range(6):
        c_row = type(ctrl_all)(*(v[step_idx] for v in ctrl_all))
        cur, ok_ev = op.event(cur, c_row, p, xp=np)
        assert bool(ok_ev)
        v_view = op.view(cur, p, None, xp=np)["extracellular_volume"]
        assert np.allclose(v_view[p_slots], cur.field_stage_volume_scale * v_vox, atol=0.0, rtol=1e-15)
        if step_idx % 2 == 0:
            sigmas_seen.append(cur.field_stage_volume_scale.copy())
        cur, ok_h1 = op.half_step(cur, 0.005, c_row, p, xp=np)
        assert bool(ok_h1)
        # Simulate coupled uptake on port 0 and secretion on port 1 at the live effective volume
        inc_ext = cur.extracellular_amount_increment.copy()
        inc_cell = cur.amount_increment.copy()
        dn0 = 0.05 * float(cur.field_stage_in_amount_fmol[0, 0])
        dn1 = -0.04 * float(cur.field_stage_in_amount_fmol[0, 1])
        inc_ext[s_row, p_slots[0]] -= dn0
        inc_cell[s_row, 0] += dn0
        inc_ext[s_row, p_slots[1]] -= dn1
        inc_cell[s_row, 1] += dn1
        cur = cur._replace(extracellular_amount_increment=inc_ext, amount_increment=inc_cell)
        cur, ok_h2 = op.half_step(cur, 0.005, c_row, p, xp=np)
        assert bool(ok_h2)
        assert bool(op.domain_valid(cur, p, None, xp=np))
        own = op.own_ledgers(cur, p, xp=np)
        assert float(np.max(np.abs(own["field_material"]))) < 1e-14
        assert float(np.max(np.abs(own["field_debit_sync"]))) < 1e-14
        assert abs(float(own["field_grid_energy"])) < 1e-13
        if step_idx % 2 == 1:
            boundary_rows.append(cur)
            # Check slot_debit sums to last_interval_uptake and equals -(grid_end - grid_start)
            ds_last = cur.field_last_interval_uptake_fmol
            sd_last = cur.field_last_interval_slot_debit_fmol
            assert np.max(np.abs(np.sum(sd_last, axis=2) - ds_last)) < 1e-15
            g_prev = boundary_rows[-2].field_amount_fmol[0].ravel()
            g_curr = cur.field_amount_fmol[0].ravel()
            scat = np.zeros_like(g_prev)
            np.add.at(scat, cur.field_anchored_voxels, sd_last[0])
            assert np.max(np.abs((g_curr - g_prev) + scat)) < 1e-15

    assert np.array_equal(sigmas_seen[0], np.array([1.0, 1.0]))
    assert np.array_equal(sigmas_seen[1], np.array([0.5, 0.5]))
    assert np.array_equal(sigmas_seen[2], np.array([1.0, 1.0]))
    assert float(np.max(np.abs(cur.field_volume_gauge_energy_pJ))) > 0.0

    # 2. Phase 2a refusals
    bad_mode = _two_cell_pure_finite(overlap_mode="bogus_mode")
    with pytest.raises(ConfigError, match=cfe.INVALID_OVERLAP_MODE):
        parse_spec(bad_mode)

    explicit_disj = _two_cell_pure_finite(overlap_mode=cfe.OVERLAP_DISJOINT)
    with pytest.raises(ConfigError, match=cfe.INVALID_OVERLAP_MODE):
        parse_spec(explicit_disj)

    nongrid_native = _two_cell_pure_finite(extra_species=True)
    nongrid_native["model"]["membranes"][0]["permeability_m_per_s"]["Q"] = 1e-8
    with pytest.raises(ConfigError, match=cfe.PORT_NONGRID_MOVER):
        parse_spec(nongrid_native)

    from cells.kinds import passive_routes

    nongrid_passive = _two_cell_pure_finite(extra_species=True)
    nongrid_passive["model"][passive_routes.MODEL_KEY] = [
        {
            "id": "q_route",
            "patch": "mem_0",
            "law": "cells.route.passive_neutral_permeation@1",
            "species": "Q",
            "permeability_m_per_s": 1e-8,
        }
    ]
    with pytest.raises(ConfigError, match=cfe.PORT_NONGRID_MOVER):
        parse_spec(nongrid_passive)

    # Multi-gauge closure refusals (multi_gauge_coupled_components)
    for mutate in (
        lambda r: r["model"]["closure"].update(gauge_references=["port_0"]),
        lambda r: r["model"]["closure"].update(gauge_references=["port_0", "port_0"]),
        lambda r: r["model"]["closure"].update(gauge_reference="port_0"),
        lambda r: r["model"]["extracellular"][0].update(reservoir=True),
        lambda r: r["model"]["extracellular"][1].update(boundary_potential_V=0.01),
        lambda r: (
            r["model"]["membranes"].append(
                {
                    "id": "mem_bridge",
                    "inside": "cell_0",
                    "outside": "port_1",
                    "area_m2": 1e-10,
                    "capacitance_F": 1e-12,
                    "permeability_m_per_s": {"Na": 0.0, "K": 0.0, "Cl": 0.0, "S": 0.0},
                    "law": "cells.route.constant_field@1",
                    "pump": None,
                    "calcium_pump": None,
                }
            ),
            r["experiment"]["membrane_controls"].append(
                {"membrane_id": "mem_bridge", "schedule": [{"time": 0.0, "availability": 1.0}]}
            ),
            r["execution"].update(membrane_capacity=3),
        ),
        lambda r: (
            r["model"]["junctions"].append(
                {
                    "id": "gj_01",
                    "sender": "cell_0",
                    "receiver": "cell_1",
                    "area_m2": 1e-12,
                    "permeability_m_per_s": {"Na": 1e-8, "K": 1e-8, "Cl": 1e-8, "S": 0.0},
                    "law": "cells.route.constant_field@1",
                    "gate": {
                        "law": "cells.junction.junction_voltage_relaxation@1",
                        "threshold_voltage_V": 0.03,
                        "minimum_open_fraction": 0.1,
                        "initial_gate": 1.0,
                    },
                }
            ),
            r["experiment"]["junction_controls"].append(
                {"junction_id": "gj_01", "schedule": [{"time": 0.0, "availability": 1.0}]}
            ),
            r["execution"].update(edge_capacity=1),
        ),
        lambda r: (
            r["model"]["faces"].append(
                {
                    "id": "face_01",
                    "sender": "port_0",
                    "receiver": "port_1",
                    "area_m2": 1e-12,
                    "length_m": 1e-6,
                    "diffusivity_m2_per_s": {"Na": 1e-9, "K": 1e-9, "Cl": 1e-9, "S": 0.0},
                    "law": "cells.route.logmean_electrodiffusion@1",
                }
            ),
            r["execution"].update(face_capacity=1),
        ),
    ):
        cand = _two_cell_pure_finite()
        mutate(cand)
        with pytest.raises(ConfigError, match="multi_gauge_coupled_components"):
            parse_spec(cand)

    # Reaction ON an overlapping continuum port is refused; cytosolic reaction beside overlapping
    # continuum port is admitted in BOTH declaration orders ([reactions, cfe] and [cfe, reactions])
    from cells.operators import species_reactions as sr
    from validation.tissue import species_reactions_fixtures as rfx

    def _with_rx(site_spec, cfe_first=False):
        cand = _two_cell_pure_finite(extra_species=True)
        cand["model"]["species"].append({"id": "P_prod", "valence": 0, "standard_mu_RT": -0.5})
        for node in (*cand["model"]["cells"], *cand["model"]["extracellular"]):
            node["initial_amount_fmol"]["P_prod"] = 0.5 * node["volume_pL"]
        for mem in cand["model"]["membranes"]:
            mem["permeability_m_per_s"]["P_prod"] = 0.0
        cand["execution"]["material_balance_atol_fmol"]["P_prod"] = 1e-10
        cfe_op = cand["model"]["operators"].pop()
        cfe_traj = cand["experiment"].pop(cfe.TRAJECTORIES_KEY)
        listed = [
            dict(id="Q", moieties={"Q": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
            dict(id="P_prod", moieties={"Q": 1}, standard_mu_RT=-0.5, catalogue=None, evidence=None),
        ]
        rxs = [
            dict(
                id="q_iso",
                sites=site_spec,
                reactants={"Q": 1},
                products={"P_prod": 1},
                law=sr.PASSIVE_LAW,
                forward_rate_per_s=2.0,
                factors=[],
            )
        ]
        cand = rfx.with_reactions(cand, listed, rxs, [("q_iso", None, [(0.0, 1.0)])], c0=1000.0)
        if cfe_first:
            cand["model"]["operators"].insert(0, cfe_op)
        else:
            cand["model"]["operators"].append(cfe_op)
        cand["experiment"][cfe.TRAJECTORIES_KEY] = cfe_traj
        return cand

    with pytest.raises(ConfigError, match="changes the volumes it reads|" + cfe.UNSUPPORTED_COMP):
        parse_spec(_with_rx({"outside": ["port_0"]}, cfe_first=False))
    parse_spec(_with_rx({"cells": ["cell_0"]}, cfe_first=False))
    parse_spec(_with_rx({"cells": ["cell_0"]}, cfe_first=True))

    # Rapid proton buffer ON an overlapping continuum port is refused fail-closed in Phase 2a
    import math

    from cells.kinds import proton_buffer

    ln10 = math.log(10.0)
    cand_buf = _two_cell_pure_finite()
    cand_buf["model"]["species"].extend(
        [
            dict(id="H", valence=1, standard_mu_RT=0.0),
            dict(id="B", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-7.0 * ln10),
        ]
    )
    for node in (*cand_buf["model"]["cells"], *cand_buf["model"]["extracellular"]):
        node["initial_amount_fmol"]["H"] = 1e-4 * node["volume_pL"]
        node["initial_amount_fmol"]["B"] = 1e-4 * node["volume_pL"]
    for mem in cand_buf["model"]["membranes"]:
        mem["permeability_m_per_s"]["H"] = 0.0
        mem["permeability_m_per_s"]["B"] = 0.0
    cand_buf["execution"]["material_balance_atol_fmol"]["H"] = 1e-10
    cand_buf["execution"]["material_balance_atol_fmol"]["B"] = 1e-10
    cand_buf["model"][proton_buffer.MODEL_KEY] = [
        {
            "read_id": "cells.kind.rapid_proton_buffer@1",
            "proton_row": "H",
            "buffers": {"port_0": ["B"]},
            "k_on_per_mM_s": {"B": 1e7},
        }
    ]
    with pytest.raises(ConfigError, match=cfe.STAGE_READ_SPECIES):
        parse_spec(cand_buf)

    # 3. Public OverlappingContinuumFieldExchange.half_step order-invariance on (2^-55, 2^-54)
    #    return across BOTH declaration orders in NumPy and compiled CPU JAX
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    def _public_2p_control_spec(order_ab):
        raw_c = _fr84_raw(
            grid_shape=(2, 1, 1),
            spacing_m=(1e-4, 1e-5, 1e-6),  # V_vox == 1.0 pL exact
            bc_x="neumann",
            bc_y="neumann",
            bc_z="neumann",
            diffusivity=0.0,
            footprint="nearest",
            k_exch=1,
            dt=0.01,
            end=0.02,
            init_pos=(0.5e-4, 0.5e-5, 0.5e-6),
            c_grid_init={"form": "explicit_array", "concentration_mM": [2.0**-55, 1.0]},
            extra_ports=[
                {
                    "id": "p1",
                    "outside_node": "port_1",
                    "footprint": {"law": "nearest"},
                    "exchange_interval_steps": 1,
                    "initial_position_m": [0.5e-4, 0.5e-5, 0.5e-6],
                }
            ],
        )
        raw_c["model"]["cells"].append(
            {
                "id": "cell_1",
                "volume_pL": 1.0,
                "initial_amount_fmol": {"Na": 10.0, "K": 140.0, "Cl": 150.0, "S": 0.2},
                "fixed_charge_equivalent_fmol": 0.0,
                "initial_charge_C": 0.0,
            }
        )
        # Anchor initial staging reference at 2^-55 so endpoints 2^-55 and 2^-54 are exact increments
        raw_c["model"]["extracellular"][0]["initial_amount_fmol"]["S"] = 2.0**-55
        raw_c["model"]["extracellular"][1]["initial_amount_fmol"]["S"] = 2.0**-55
        raw_c["model"]["membranes"][1]["inside"] = "cell_1"
        raw_c["model"]["closure"] = {
            "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
            "gauge_reference": None,
            "gauge_references": ["port_0", "port_1"],
        }
        raw_c["model"]["operators"][0]["overlap_mode"] = cfe.OVERLAP_PARTITIONED
        raw_c["execution"]["capacity"] = 2
        spec_c = parse_spec(raw_c)
        mod_c = get_model(spec_c.model)
        op_c = mod_c.operators[0]
        st_c0, p_c0 = mod_c.initial_values(spec_c)
        ctrls_c = control_values(spec_c, [0.0])
        ctrl_v1 = type(ctrls_c)(*(v[0] for v in ctrls_c))._replace(
            field_port_anchor_position_m=np.array(
                [[1.5e-4, 0.5e-5, 0.5e-6], [1.5e-4, 0.5e-5, 0.5e-6]], dtype=np.float64
            )
        )
        st_ev, ok_ev = op_c.event(st_c0, ctrl_v1, p_c0, xp=np)
        assert bool(ok_ev) and np.array_equal(st_ev.field_stage_volume_scale, np.array([0.5, 0.5]))
        st_h1, ok_h1 = op_c.half_step(st_ev, 0.005, ctrl_v1, p_c0, xp=np)
        assert bool(ok_h1)
        inc = st_h1.extracellular_amount_increment.copy()
        sr_c = int(p_c0.field_species_rows[0])
        ps_c = p_c0.field_port_outside_slots
        ref_c = np.asarray(p_c0.extracellular_amount_reference)
        inc[sr_c, ps_c[0]] = order_ab[0] - float(ref_c[sr_c, ps_c[0]])
        inc[sr_c, ps_c[1]] = order_ab[1] - float(ref_c[sr_c, ps_c[1]])
        return op_c, st_h1._replace(extracellular_amount_increment=inc), ctrl_v1, p_c0

    jit_half = jax.jit(
        lambda s, c, pp: cfe.OVERLAP_OPERATOR.half_step(s, 0.005, c, pp, xp=jnp)
    )
    for order_ab in ((2.0**-55, 2.0**-54), (2.0**-54, 2.0**-55)):
        op_c, st_in, ctrl_v1, p_c0 = _public_2p_control_spec(order_ab)
        assert op_c is cfe.OVERLAP_OPERATOR
        out_np, ok_np = op_c.half_step(st_in, 0.005, ctrl_v1, p_c0, xp=np)
        assert not bool(ok_np)
        assert float(out_np.field_amount_fmol[0, 0, 0, 1]) == 1.0
        st_j = type(st_in)(*(jnp.asarray(v) for v in st_in))
        ctrl_j = type(ctrl_v1)(*(jnp.asarray(v) for v in ctrl_v1))
        p_j = type(p_c0)(*(jnp.asarray(v) if isinstance(v, np.ndarray) else v for v in p_c0))
        out_j, ok_j = jit_half(st_j, ctrl_j, p_j)
        assert not bool(ok_j)
        assert float(np.asarray(out_j.field_amount_fmol)[0, 0, 0, 1]) == 1.0

    # 4. Multi-gauge cells.operator.cell_owned_compartments@1 refusal & representatives parity
    from cells.operators import compartments

    cand_comp = _two_cell_pure_finite()
    # Prepend a non-gauge finite outside node o_aux on component 0 before port_0
    cand_comp["model"]["extracellular"].insert(
        0,
        {
            "id": "o_aux",
            "volume_pL": 1e-3,
            "initial_amount_fmol": {"Na": 145e-3, "K": 5e-3, "Cl": 150e-3, "S": 2e-3},
            "fixed_charge_equivalent_fmol": 0.0,
            "initial_charge_C": 0.0,
            "reservoir": False,
            "boundary_potential_V": 0.0,
        },
    )
    cand_comp["model"]["membranes"].append(
        {
            "id": "mem_aux",
            "inside": "cell_0",
            "outside": "o_aux",
            "area_m2": 1e-10,
            "capacitance_F": 1e-12,
            "permeability_m_per_s": {"Na": 0.0, "K": 0.0, "Cl": 0.0, "S": 0.0},
            "law": "cells.route.constant_field@1",
            "pump": None,
            "calcium_pump": None,
        }
    )
    cand_comp["experiment"]["membrane_controls"].append(
        {"membrane_id": "mem_aux", "schedule": [{"time": 0.0, "availability": 1.0}]}
    )
    cand_comp["execution"]["extracellular_capacity"] = 3
    cand_comp["execution"]["membrane_capacity"] = 3
    spec_aux = parse_spec(cand_comp)
    # representatives() must select the declared gauge_references, NOT earlier non-gauge o_aux
    assert compartments.representatives(spec_aux.model) == frozenset({"port_0", "port_1"})
    # Declaring a closed compartment on a closure.gauge_references node must fail closed
    cand_comp["model"]["operators"].append(
        {
            "law": compartments.LAW_ID,
            "compartments": [
                {
                    "id": "c_bad",
                    "node": "port_0",
                    "patch": "mem_0",
                    "owner": "cell_0",
                    "label": "bad",
                    "reference": "test",
                }
            ],
        }
    )
    with pytest.raises(ConfigError, match="is the gauge"):
        parse_spec(cand_comp)



