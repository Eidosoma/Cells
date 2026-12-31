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
        return raw, cfe.MISSING_ELECTROLYTE, "parse"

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
        return raw, cfe.MISSING_ELECTROLYTE, "parse"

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

    # 6. refuse_attached refuses GPU, RK4, X2, projective, and fine_windows across all phases
    for bad_spec in (
        replace(spec, execution=replace(spec.execution, backend="gpu")),
        replace(spec, execution=replace(spec.execution, solver="rk4")),
        replace(spec, energy_check=object()),
        replace(spec, projective=object()),
        replace(spec, fine_windows=object()),
    ):
        with pytest.raises(ConfigError, match=cfe.UNSUPPORTED_COMP) as exc:
            cfe.refuse_attached(bad_spec)
        assert "in Phase 1" not in str(exc.value)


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


def _fr84_phase2b_raw(
    *,
    buffered_outside: bool = True,
    buffered_cell: bool = False,
    n_cells: int = 1,
    overlap_mode: str = "disjoint_only",
    grid_shape=(4, 1, 1),
    spacing_m=(1e-5, 1e-5, 1e-5),
    h_free_ext_mM: float = 1e-4,
    b_ext_mM: float = 1.0,
    pk_b: float = 7.0,
    k_on_ext: float = 1e9,
    h_free_cell_mM: float = 1e-5,
    b_cell_mM: float = 20.0,
    v_m0: float = -0.060,
    leak_perm: float = 1e-6,
    with_rotor: bool = False,
    d_h: float = 1e-9,
    d_b: float = 1e-9,
    gradient_h: tuple | None = None,
    gradient_b: tuple | None = None,
    footprint_law: str = "nearest",
    k_exch: int = 2,
    dt: float = 1e-3,
    n_steps: int = 4,
    initial_positions: list | None = None,
    trajectories: dict | None = None,
    max_lj_V: float = 1e-3,
    cl_init_mM: float = 150.0,
):
    import math

    from cells.definitions import pump_composite_spec as cs
    from cells.kinds import passive_routes, proton_buffer, transporter
    from cells.laws.cycles import ion_rotary_serial
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe
    from validation.tissue import secreted_species_fixtures as fx

    ln10 = math.log(10.0)
    c0_mM = 1000.0
    kb = c0_mM * 10.0 ** (-pk_b)
    v_vox = cg.PL_PER_M3 * spacing_m[0] * spacing_m[1] * spacing_m[2]
    v_cell, area_m2, cap_F = 1.0, 1e-10, 1e-12
    nx, ny, nz = grid_shape
    h_eq_ext0 = (
        h_free_ext_mM + b_ext_mM * h_free_ext_mM / (h_free_ext_mM + kb)
        if buffered_outside
        else h_free_ext_mM
    )
    h_eq_cell0 = (
        h_free_cell_mM + b_cell_mM * h_free_cell_mM / (h_free_cell_mM + kb)
        if buffered_cell
        else h_free_cell_mM
    )
    if initial_positions is None:
        initial_positions = [
            [(i + 0.5) * spacing_m[0], 0.5 * spacing_m[1], 0.5 * spacing_m[2]]
            for i in range(n_cells)
        ]
    init_h = (
        {"form": "linear_gradient", "base_mM": h_eq_ext0, "gradient_mM_per_m": list(gradient_h)}
        if gradient_h is not None
        else {"form": "uniform", "concentration_mM": h_eq_ext0}
    )
    init_b = (
        {"form": "linear_gradient", "base_mM": b_ext_mM, "gradient_mM_per_m": list(gradient_b)}
        if gradient_b is not None
        else {"form": "uniform", "concentration_mM": b_ext_mM}
    )
    xs = (np.arange(nx, dtype=float) + 0.5) * spacing_m[0]
    ys = (np.arange(ny, dtype=float) + 0.5) * spacing_m[1]
    zs = (np.arange(nz, dtype=float) + 0.5) * spacing_m[2]
    if gradient_h is not None:
        gx, gy, gz = gradient_h
        h_grid = ((h_eq_ext0 + gx * xs[None, None, :]) + gy * ys[None, :, None]) + gz * zs[:, None, None]
    else:
        h_grid = np.full((nz, ny, nx), h_eq_ext0, dtype=float)
    if gradient_b is not None:
        gx, gy, gz = gradient_b
        b_grid = ((b_ext_mM + gx * xs[None, None, :]) + gy * ys[None, :, None]) + gz * zs[:, None, None]
    else:
        b_grid = np.full((nz, ny, nx), b_ext_mM, dtype=float)
    fp_code = cg.FOOTPRINT_NAMES[footprint_law]
    k_st = cg.FOOTPRINT_SIZES[fp_code]
    idx0, w0 = cg.compute_stencils(
        np.asarray(initial_positions, dtype=float),
        np.zeros(3, dtype=float),
        np.asarray(spacing_m, dtype=float),
        grid_shape,
        np.zeros(3, dtype=bool),
        np.full(n_cells, fp_code, dtype=np.int64),
        np.ones(n_cells, dtype=float),
        k_st,
        xp=np,
    )
    h_samp = cg.sample_ports((h_grid * v_vox)[None], idx0, w0, xp=np)[0] / v_vox
    b_samp = cg.sample_ports((b_grid * v_vox)[None], idx0, w0, xp=np)[0] / v_vox

    species = [
        dict(id="Na", valence=1, standard_mu_RT=0.0),
        dict(id="K", valence=1, standard_mu_RT=0.0),
        dict(id="Cl", valence=-1, standard_mu_RT=0.0),
        dict(id="H", valence=1, standard_mu_RT=0.0),
    ]
    valences = dict(Na=1, K=1, Cl=-1, H=1)
    if buffered_outside or buffered_cell:
        species.append(
            dict(id="B", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-pk_b * ln10)
        )
        valences["B"] = -1

    cells_list, ext_list, mem_list, pass_list = [], [], [], []
    pops_list, rotors_list, trans_ctrls, rotor_sched, mem_ctrls = [], [], [], [], []
    q_cell_fmol = cap_F * v_m0 / CHARGE_PER_FMOL
    for i in range(n_cells):
        cid, oid, mid = f"cell_{i}", f"port_{i}", f"mem_{i}"
        cc = dict(Na=10.0, K=140.0, Cl=20.0, H=h_eq_cell0)
        oc = dict(Na=145.0, K=5.0, Cl=cl_init_mM, H=float(h_samp[i]))
        if "B" in valences:
            cc["B"] = b_cell_mM if buffered_cell else 1e-6
            oc["B"] = float(b_samp[i]) if buffered_outside else 1e-6
        cells_list.append(
            {
                "id": cid,
                "volume_pL": v_cell,
                "initial_amount_fmol": {s: cc[s] * v_cell for s in valences},
                "fixed_charge_equivalent_fmol": q_cell_fmol - sum(valences[s] * cc[s] * v_cell for s in valences),
                "initial_charge_C": cap_F * v_m0,
            }
        )
        ext_list.append(
            {
                "id": oid,
                "volume_pL": v_vox,
                "initial_amount_fmol": {s: oc[s] * v_vox for s in valences},
                "fixed_charge_equivalent_fmol": -q_cell_fmol - sum(valences[s] * oc[s] * v_vox for s in valences),
                "initial_charge_C": -cap_F * v_m0,
                "reservoir": False,
                "boundary_potential_V": 0.0,
            }
        )
        mem_list.append(
            {
                "id": mid,
                "inside": cid,
                "outside": oid,
                "area_m2": area_m2,
                "capacitance_F": cap_F,
                "permeability_m_per_s": dict.fromkeys(valences, 0.0),
                "law": "cells.route.constant_field@1",
                "pump": None,
                "calcium_pump": None,
            }
        )
        mem_ctrls.append({"membrane_id": mid, "schedule": [{"time": 0.0, "availability": 1.0}]})
        if leak_perm > 0.0:
            pass_list.append(
                {
                    "id": f"h_leak_{i}",
                    "patch": mid,
                    "law": "cells.route.proton_constant_field_leak@1",
                    "species": "H",
                    "permeability_m_per_s": leak_perm,
                }
            )
        if with_rotor:
            pops_list.append(
                {
                    "id": f"rot_pop_{i}",
                    "host": mid,
                    "law": ion_rotary_serial.DECLARED_ID,
                    "orientation": {"N": "a"},
                    "capacity_fmol_s": 1e-6,
                    "roles": {"ion": "H"},
                    "parameters": {
                        "steps_per_turn": 10,
                        "intermediate_energy_kT": 1.5,
                        "inhibition_k_mM": 1e-3,
                    },
                    "held_rows": [],
                    "one_way": True,
                }
            )
            rotors_list.append(
                {
                    "id": f"rotor_{i}",
                    "host": mid,
                    "count": 10,
                    "drag": {"value": 0.05, "per": "rad_per_s"},
                    "turned_by": f"rot_pop_{i}",
                    "external_source": f"load_{i}",
                }
            )
            trans_ctrls.append(
                {"transporter_id": f"rot_pop_{i}", "schedule": [{"time": 0.0, "availability": 1.0}]}
            )
            rotor_sched.append(
                {"rotor_id": f"rotor_{i}", "torque": [{"time": 0.0, "torque_pN_nm": -0.05}]}
            )

    grid_species = [
        {"id": "H", "diffusivity_m2_per_s": d_h, "initial": init_h, "catalogue": None, "evidence": None}
    ]
    if buffered_outside:
        grid_species.append(
            {"id": "B", "diffusivity_m2_per_s": d_b, "initial": init_b, "catalogue": None, "evidence": None}
        )
    closure_block = (
        {
            "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
            "gauge_reference": "port_0",
        }
        if n_cells == 1
        else {
            "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
            "gauge_references": [f"port_{i}" for i in range(n_cells)],
        }
    )
    inner_model = {
        "id": "cells.model.resolved_pump_tissue@3",
        "temperature_K": 310.0,
        "standard_concentration_mM": c0_mM,
        "species": species,
        "cells": cells_list,
        "extracellular": ext_list,
        "closure": closure_block,
        "membranes": mem_list,
        "channels": [],
        "junctions": [],
        "faces": [],
    }
    if pass_list:
        inner_model[passive_routes.MODEL_KEY] = pass_list
    if buffered_outside or buffered_cell:
        buf_map = {}
        for i in range(n_cells):
            if buffered_cell:
                buf_map[f"cell_{i}"] = ["B"]
            if buffered_outside:
                buf_map[f"port_{i}"] = ["B"]
        inner_model[proton_buffer.MODEL_KEY] = [
            {
                "read_id": "cells.kind.rapid_proton_buffer@1",
                "proton_row": "H",
                "buffers": buf_map,
                "k_on_per_mM_s": {"B": k_on_ext},
            }
        ]
    if pops_list:
        inner_model["heat_bookings"] = {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING}
        inner_model[transporter.MODEL_KEY] = {"populations": pops_list, "rotors": rotors_list}
    exp_dict = {
        "end_time": round(n_steps * dt, 10),
        "observation_times": [round(k * dt, 10) for k in range(n_steps + 1)],
        "membrane_controls": mem_ctrls,
        "channel_controls": [],
        "pump_controls": [],
        "calcium_pump_controls": [],
        "junction_controls": [],
    }
    if trans_ctrls:
        exp_dict["transporter_controls"] = trans_ctrls
    if rotor_sched:
        exp_dict[transporter.ROTOR_SCHEDULE_KEY] = rotor_sched
    op_decl = {
        "law": cfe.LAW_ID,
        "grid": {
            "shape": list(grid_shape),
            "low_m": [0.0, 0.0, 0.0],
            "spacing_m": list(spacing_m),
            "boundaries": {k: {"kind": "neumann"} for k in cfe.FACE_KEYS},
        },
        "electrolyte": {
            "counter_ion": "Cl",
            "background_ionic_strength_mM": 150.0,
            "max_liquid_junction_V": max_lj_V,
        },
        "species": grid_species,
        "ports": [
            {
                "id": f"p_{i}",
                "outside_node": f"port_{i}",
                "footprint": {"law": footprint_law},
                "exchange_interval_steps": k_exch,
                "initial_position_m": list(initial_positions[i]),
            }
            for i in range(n_cells)
        ],
    }
    if overlap_mode != "disjoint_only":
        op_decl["overlap_mode"] = overlap_mode
    base_raw = {
        "schema_version": 1,
        "model": inner_model,
        "experiment": exp_dict,
        "execution": {
            "backend": "cpu",
            "solver": fx.IMEX,
            "field_solver": "cells.solver.capacitive_reduction_gauged_damped_newton@2",
            "precision": "float64",
            "dt": dt,
            "max_steps": n_steps + 4,
            "capacity": n_cells,
            "extracellular_capacity": n_cells,
            "membrane_capacity": n_cells,
            "edge_capacity": 0,
            "face_capacity": 0,
            "channel_capacity": 0,
            "max_trace_bytes": 1 << 28,
            "jit": False,
            "material_balance_atol_fmol": dict.fromkeys(valences, 1e-10),
        },
    }
    raw = cs.frozen_definition(base_raw)
    raw["model"]["operators"] = [op_decl]
    raw["experiment"][cfe.TRAJECTORIES_KEY] = {} if trajectories is None else trajectories
    return raw


def _make_box_world_raw(
    *,
    grid_shape=(6, 6, 6),
    spacing_m=(2e-6, 2e-6, 2e-6),
    box_size_m=2e-6,
    c_cell=0.5,
    c_grid_init=None,
    init_pos=(5e-6, 5e-6, 5e-6),
    bc_x="neumann",
    bc_y="neumann",
    bc_z="neumann",
    diffusivity=0.0,
    permeability=1e-7,
    k_exch=2,
    dt=1e-2,
    end=4e-2,
    overlap_mode="disjoint_only",
    storage_mode="total",
    waypoints=None,
    extra_ports=None,
    port_vol_scale=1.0,
    port_stage_scale=1.0,
    cell_volume_pL=0.001,
    area_m2=1e-11,
    cap_F=1e-13,
    jit=False,
):
    """Build a physical-contact (`footprint.law == 'box'`) continuum spec where the exterior
    staging node holds the physical contact volume V_contact = 1e15 * Lx * Ly * Lz independent
    of mesh spacing."""
    import math

    from cells.numerics import continuum_grid as cg

    size_xyz = (
        tuple(float(v) for v in box_size_m)
        if isinstance(box_size_m, (list, tuple))
        else (float(box_size_m),) * 3
    )
    v_contact = cg.PL_PER_M3 * size_xyz[0] * size_xyz[1] * size_xyz[2]
    v_vox = cg.PL_PER_M3 * spacing_m[0] * spacing_m[1] * spacing_m[2]
    raw = _fr84_raw(
        c_cell=c_cell,
        c_grid_init=c_grid_init,
        grid_shape=grid_shape,
        spacing_m=spacing_m,
        bc_x=bc_x,
        bc_y=bc_y,
        bc_z=bc_z,
        diffusivity=diffusivity,
        footprint="nearest",
        k_exch=k_exch,
        dt=dt,
        end=end,
        init_pos=init_pos,
        waypoints=waypoints,
        permeability=permeability,
        extra_ports=extra_ports,
    )
    raw["execution"]["jit"] = jit
    # Scale cell volume & membrane for O(um) physical box scale
    c0 = raw["model"]["cells"][0]
    old_vc = float(c0["volume_pL"])
    c0["volume_pL"] = cell_volume_pL
    c0["initial_amount_fmol"] = {k: v * (cell_volume_pL / old_vc) for k, v in c0["initial_amount_fmol"].items()}
    c0["fixed_charge_equivalent_fmol"] *= cell_volume_pL / old_vc
    for mem in raw["model"]["membranes"]:
        mem["area_m2"] = area_m2
        mem["capacitance_F"] = cap_F
    op = raw["model"]["operators"][0]
    op["grid"]["storage_mode"] = storage_mode
    if overlap_mode != "disjoint_only":
        op["overlap_mode"] = overlap_mode

    # Compute exact initial box-sampled concentration for each port
    nx, ny, nz = grid_shape
    dx, dy, dz = spacing_m
    init_spec = op["species"][0]["initial"]
    if init_spec["form"] == "uniform":
        c_grid = np.full((nz, ny, nx), float(init_spec["concentration_mM"]), dtype=np.float64)
    elif init_spec["form"] == "linear_gradient":
        xs = (np.arange(nx, dtype=np.float64) + 0.5) * dx
        ys = (np.arange(ny, dtype=np.float64) + 0.5) * dy
        zs = (np.arange(nz, dtype=np.float64) + 0.5) * dz
        orig = init_spec.get("origin_m", [0.0, 0.0, 0.0])
        gx, gy, gz = init_spec["gradient_mM_per_m"]
        c_grid = (
            (float(init_spec["base_mM"]) + gx * (xs[None, None, :] - orig[0]))
            + gy * (ys[None, :, None] - orig[1])
            + gz * (zs[:, None, None] - orig[2])
        )
    elif init_spec["form"] == "explicit_array":
        c_grid = np.asarray(init_spec["concentration_mM"], dtype=np.float64).reshape((nz, ny, nx))
    else:
        c_grid = np.full((nz, ny, nx), 2.0, dtype=np.float64)

    box_span = tuple(int(math.ceil(size_xyz[d] / spacing_m[d])) + 1 for d in range(3))
    periodic = np.array(
        [op["grid"]["boundaries"][k]["kind"] == "periodic" for k in ("x_low", "y_low", "z_low")],
        dtype=bool,
    )
    ext_by_id = {e["id"]: e for e in raw["model"]["extracellular"]}
    for p_i, pt in enumerate(op["ports"]):
        pt["footprint"] = {
            "law": "box",
            "size_m": list(box_size_m) if isinstance(box_size_m, (list, tuple)) else float(box_size_m),
        }
        p_pos = np.asarray([pt["initial_position_m"]], dtype=np.float64)
        idx, w = cg.compute_stencils(
            p_pos,
            np.zeros(3, dtype=np.float64),
            np.asarray(spacing_m, dtype=np.float64),
            grid_shape,
            periodic,
            np.asarray([cg.FOOTPRINT_BOX], dtype=np.int64),
            np.asarray([1.0], dtype=np.float64),
            math.prod(box_span),
            box_sizes_m=np.asarray([size_xyz], dtype=np.float64),
            box_span_xyz=box_span,
            xp=np,
        )
        rho_arr = np.asarray([v_contact / v_vox], dtype=np.float64)
        n_samp = float(cg.sample_ports((c_grid * v_vox)[None], idx, w, volume_ratios=rho_arr, xp=np)[0, 0])
        c_samp = n_samp / v_contact
        v_node = v_contact * (port_vol_scale if p_i == 0 else 1.0)
        s_scale = port_stage_scale if p_i == 0 else 1.0
        ext = ext_by_id[pt["outside_node"]]
        ext["volume_pL"] = v_node
        ext["initial_amount_fmol"] = {
            "Na": 145.0 * v_node,
            "K": 5.0 * v_node,
            "Cl": 150.0 * v_node,
            "S": c_samp * v_node * s_scale,
        }
    return raw
