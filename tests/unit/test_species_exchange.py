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

        #     (c) D588 zero-buffer scatter barrier regression: NumPy vs compiled CPU JAX parity
        #         on sub-molecule endpoints (`two_exact`, `four_exact`, `four_mixed`) across all
        #         four overlapping/buffered total & increment unstage kernels (no XLA stock-first
        #         scatter-add fusion). All cases share one (P=4, V=5) shape (1 XLA compile per
        #         kernel), padding `two_exact` with two zero-transfer ports on disjoint voxels.
        bp_d588 = cg.BufferedClosureParams(
            is_general=False,
            is_b4=np.asarray(True),
            lig_idx=np.array([0], dtype=np.int64),
            bind_idx=np.array([1], dtype=np.int64),
            unheld_idx=np.zeros((0,), dtype=np.int64),
            k_mM=np.array([1e-4], dtype=np.float64),
            k_on=np.array([1e8], dtype=np.float64),
            mu_base_prime=np.zeros((1,), dtype=np.float64),
            counts=np.zeros((1, 2, 1), dtype=np.float64),
            present=np.ones((1, 2), dtype=bool),
            log_beta=np.zeros((1, 2), dtype=np.float64),
            comp_l=np.ones((1, 1), dtype=np.float64),
            comp_b=np.ones((1, 1), dtype=np.float64),
            margin_vertices=np.zeros((0, 1), dtype=np.float64),
            step_matrix=np.zeros((0, 0), dtype=np.float64),
            step_from=np.zeros((0,), dtype=np.int64),
            step_ligand=np.zeros((0,), dtype=np.int64),
            step_kon=np.zeros((0,), dtype=np.float64),
            conservation=np.zeros((2, 0), dtype=np.float64),
        )
        jbp_d588 = bp_d588._replace(
            **{k: jnp.asarray(getattr(bp_d588, k)) for k in bp_d588._fields if k != "is_general"}
        )
        tick_d588 = 2.0**-56
        w_d4 = np.ones((4, 1), dtype=np.float64)
        for is_inc, is_buf, kern_d588 in (
            (False, False, cg.unstage_ports_overlapping),
            (False, True, cg.unstage_ports_buffered),
            (True, False, cg.unstage_ports_overlapping_increment),
            (True, True, cg.unstage_ports_buffered_increment),
        ):
            def _eval_d588(*a, xp, _k=kern_d588, _b=is_buf):
                extra = ((bp_d588 if xp is np else jbp_d588),) if _b else ()
                return _k(*a, v_vox, t_K, *extra, xp=xp)

            jit_d588 = jax.jit(lambda *a, _fn=_eval_d588: _fn(*a, xp=jnp))
            s_d588 = 2 if is_buf else 1
            stk_d = np.ones((s_d588, 1, 1, 5), dtype=np.float64)
            base_d = (np.zeros(s_d588, dtype=np.float64),) if is_inc else ()
            for ticks_d588 in ((4, 4), (2, 2, 2, 2), (1, 1, 2, 4)):
                n_act = len(ticks_d588)
                for ord_d588 in (list(range(n_act)), list(reversed(range(n_act)))):
                    ends_act = np.array(ticks_d588, dtype=np.float64)[ord_d588] * tick_d588
                    if n_act == 2:
                        idx_d = np.array([[1], [1], [2], [3]], dtype=np.int64)
                        sig_d = np.array([0.5, 0.5, 1.0, 1.0], dtype=np.float64)
                        st_row = np.array([0.5, 0.5, 1.0, 1.0], dtype=np.float64)
                        fin_row = np.array([ends_act[0], ends_act[1], 1.0, 1.0], dtype=np.float64)
                    else:
                        idx_d = np.ones((4, 1), dtype=np.int64)
                        sig_d = np.full(4, 0.25, dtype=np.float64)
                        st_row = np.full(4, 0.25, dtype=np.float64)
                        fin_row = ends_act
                    st_d = np.vstack((st_row, st_row)) if is_buf else st_row[None, :]
                    fin_d = np.vstack((fin_row, st_row)) if is_buf else fin_row[None, :]
                    chg_d = st_d - fin_d
                    call_args = (
                        stk_d,
                        *base_d,
                        idx_d,
                        w_d4,
                        sig_d,
                        st_d,
                        chg_d if is_inc else fin_d,
                    )
                    expect_ok_d = (not is_inc) or bool(np.all(st_d - chg_d > 0.0))
                    np_res = [np.asarray(x) for x in _eval_d588(*call_args, xp=np)]
                    jx_res = [np.asarray(x) for x in jit_d588(*call_args)]
                    assert bool(np_res[5]) is expect_ok_d
                    assert bool(jx_res[5]) is expect_ok_d
                    assert np.array_equal(np_res[0], jx_res[0])
                    assert np.array_equal(np_res[4], jx_res[4])
                    if expect_ok_d:
                        assert float(np_res[0].ravel()[1]) == 2.0**-53
                        assert float(jx_res[0].ravel()[1]) == 2.0**-53
                        assert np.all(np.isfinite(jx_res[1])) and np.all(jx_res[1] >= 0.0)
                    else:
                        assert np.array_equal(jx_res[0], stk_d)
                        assert not jx_res[4].any()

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


def test_continuum_field_exchange_phase2b_kernels_bdf_equivalence_and_refusals():
    """FR-84 Phase 2b fast host/kernel verification (~2.5 s cold on 1 core, zero world XLA compiles):
    (1) buffered fractional-volume return on v1 mixed [H, B, S] and general L=2
        cells.binding.rapid_binding@1 with 0-ULP port permutation invariance, zero-transfer 0.0 gate,
        exact volume-gauge bridge Psi_vol telescoping, and planted naive H-proportional Q < 0;
    (2) independent SciPy BDF FVM 2nd-order convergence (3.8-4.2x) and < 1e-12 pJ closure for
        equal-D (D_H = D_B), immobile-buffer (D_B = 0), and facilitated (D_H = 16 D_B) diffusion,
        plus general L=2 immobile-binder diffusion under Neumann/periodic/Dirichlet BCs;
    (3) t=0 buffered equivalence (H flux, rotor omega, rotor work <= 1e-11 rel vs unbuffered free H+,
        planted total-H_eq ~227 mV shift) and jit=False 2-cell moving two-plate capacitance
        (Q_c + Q_o <= 1e-26 C, |Q_o + C V_m| <= 1e-25 C, 0.0 C restage shift, < 1e-12 pJ closure);
    (4) all 7 named Phase 2b definition refusals plus runtime liquid-junction, continuum kinetic-lag,
        and counter-ion depletion refusals, with zero RuntimeWarnings."""
    import copy
    import math
    import warnings
    from types import SimpleNamespace

    from scipy.integrate import solve_ivp

    from cells.definitions import pump_composite_spec as cs
    from cells.kinds import passive_routes, proton_buffer
    from cells.laws.electrochemistry import CHARGE_PER_FMOL, F, R
    from cells.laws.reactions import rapid_binding as rb
    from cells.laws.reactions import rapid_proton_buffer as rpb
    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe
    from cells.registry.models import get_model

    def _run_operator_host_steps(spec):
        """Pure-NumPy host step of BufferedContinuumFieldExchange (event + half_step + half_step)
        with zero inner XLA compilation, keeping Tier 1 fast."""
        m = get_model(spec.model)
        op = m.operators[0]
        st, p = m.initial_values(spec)
        dt_h = float(spec.execution.dt)
        n_st = round(float(spec.experiment.end_time) / dt_h)
        times = [round(k * dt_h, 10) for k in range(n_st + 1)]
        ctrls_all = cs.control_values(spec, times)
        states = [st]
        for k in range(n_st):
            ctrl = m.CONTROL_TYPE(*(v[k] for v in ctrls_all))
            st, ok = op.event(st, ctrl, p, xp=np)
            if not bool(ok):
                return False, states, m, p
            st, ok = op.half_step(st, 0.5 * dt_h, ctrl, p, xp=np)
            if not bool(ok):
                return False, states, m, p
            st, ok = op.half_step(st, 0.5 * dt_h, ctrl, p, xp=np)
            if not bool(ok) or not bool(op.domain_valid(st, p, True, xp=np)):
                return False, states, m, p
            states.append(st)
        return True, states, m, p

    T_K = 310.0
    v_vox = 1.0
    k_mM = np.array([1e-4], dtype=np.float64)
    bp_v1 = cg.BufferedClosureParams(
        is_general=False,
        is_b4=np.asarray(True),
        lig_idx=np.array([0], dtype=np.int64),
        bind_idx=np.array([1], dtype=np.int64),
        unheld_idx=np.array([2], dtype=np.int64),
        k_mM=k_mM,
        k_on=np.array([1e8]),
        mu_base_prime=np.zeros((1,)),
        counts=np.zeros((1, 2, 1)),
        present=np.ones((1, 2), dtype=bool),
        log_beta=np.zeros((1, 2)),
        comp_l=np.ones((1, 1)),
        comp_b=np.ones((1, 1)),
        margin_vertices=np.zeros((0, 1)),
        step_matrix=np.zeros((0, 0)),
        step_from=np.zeros((0,), dtype=np.int64),
        step_ligand=np.zeros((0,), dtype=np.int64),
        step_kon=np.zeros((0,)),
        conservation=np.zeros((2, 0)),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # (1a) Mixed [H, B, S] overlapping unstaging + 0-ULP port permutation invariance + 0.0 gate
        grid = np.array(
            [
                [[[0.2, 0.9, 1.4, 0.5]]],
                [[[1.0, 0.8, 1.2, 0.9]]],
                [[[1.5, 2.5, 0.4, 3.0]]],
            ],
            dtype=np.float64,
        )
        idx = np.array([[0, 1], [1, 2]], dtype=np.int64)
        w = np.array([[0.4, 0.6], [0.7, 0.3]], dtype=np.float64)
        sigma, _ = cg.compute_overlap_partitions(idx, w, 4, xp=np)
        n_in = cg.sample_ports_partitioned(grid, idx, w, sigma, xp=np)
        n_out = n_in.copy()
        n_out[0, 0] *= 0.1  # 90% H uptake on port 0
        n_out[0, 1] *= 1.3  # 30% H secretion on port 1
        n_out[2, 0] *= 0.01  # 99% neutral S depletion on port 0
        g_new, q_p, df_p, _, sd, ok = cg.unstage_ports_buffered(
            grid, idx, w, sigma, n_in, n_out, v_vox, T_K, bp_v1, xp=np
        )
        assert bool(ok) and np.all(q_p > 0.0)
        u0, _, _, _ = cg.solve_buffered_equilibrium(
            grid[0:1].reshape(1, -1) / v_vox, grid[1:2].reshape(1, -1) / v_vox, bp_v1, xp=np
        )
        df_grid, _, ok_df = cg.buffered_grid_free_energy_change_pJ(grid, g_new, u0, v_vox, T_K, bp_v1, xp=np)
        assert bool(ok_df) and abs(float(df_grid - np.sum(df_p) + np.sum(q_p))) < 1e-13
        assert np.max(np.abs(np.sum(sd, axis=2) - (n_in - n_out))) <= 1e-15
        # Reversed port order -> exact 0-ULP bitwise grid match
        g_rev, q_rev, _, _, _, ok_r = cg.unstage_ports_buffered(
            grid, idx[::-1], w[::-1], sigma[::-1], n_in[:, ::-1], n_out[:, ::-1], v_vox, T_K, bp_v1, xp=np
        )
        assert bool(ok_r) and np.array_equal(g_new, g_rev) and np.array_equal(q_p, q_rev[::-1])
        # Exact zero-transfer 0.0 gate
        g_z, q_z, df_z, _, sd_z, ok_z = cg.unstage_ports_buffered(
            grid, idx, w, sigma, n_in, n_in, v_vox, T_K, bp_v1, xp=np
        )
        assert bool(ok_z) and np.array_equal(g_z, grid) and np.all(q_z == 0.0) and np.all(df_z == 0.0) and np.all(sd_z == 0.0)

        # (1b) Exact buffered Psi_vol bridge vs direct F_{sigma V0}^{eq} - F_{V0}^{eq}, sigma==1 -> 0.0,
        # huge-voxel change-scale cancellation resistance (V=1e9 pL), and extreme-sigma/K warning guards
        psi_1, _, ok_p1 = cg.volume_gauge_bridge_pJ(n_in, np.ones(2), v_vox, T_K, bp_v1, xp=np)
        assert bool(np.all(ok_p1)) and np.all(psi_1 == 0.0)
        dpsi, _, ok_dp = cg.volume_gauge_bridge_diff_pJ(n_in, n_out, sigma, v_vox, T_K, bp_v1, xp=np)
        df_v0, _, _ = cg.buffered_equilibrium_dF_pJ(n_in, n_out, v_vox, T_K, bp_v1, xp=np)
        df_veff, _, _ = cg.buffered_equilibrium_dF_pJ(n_in, n_out, sigma * v_vox, T_K, bp_v1, xp=np)
        assert bool(np.all(ok_dp)) and np.max(np.abs((df_v0 + dpsi) - df_veff)) < 1e-13

        bp_hb = bp_v1._replace(unheld_idx=np.zeros((0,), dtype=np.int64))
        v_huge = 1e9
        n_h0 = np.array([[0.5001 * v_huge], [1.0 * v_huge]])
        n_h1 = np.array([[0.5001 * v_huge - 1e-3], [1.0 * v_huge]])
        dpsi_h, mag_h, ok_dh = cg.volume_gauge_bridge_diff_pJ(n_h0, n_h1, np.array([0.5]), v_huge, T_K, bp_hb, xp=np)
        df_h0, _, _ = cg.buffered_equilibrium_dF_pJ(n_h0, n_h1, v_huge, T_K, bp_hb, xp=np)
        df_he, _, _ = cg.buffered_equilibrium_dF_pJ(n_h0, n_h1, 0.5 * v_huge, T_K, bp_hb, xp=np)
        assert bool(ok_dh[0]) and abs(float(dpsi_h[0] - (df_he[0] - df_h0[0]))) < 1e-15
        assert float(mag_h[0]) < 1.0  # strictly O(|dn|), not O(V*B)

        # Extreme ratio/depletion & small-K stress on buffered_speciation_change_pJ & volume_gauge_bridge_pJ
        # (np and jax.jit; zero RuntimeWarnings under outer simplefilter("error", RuntimeWarning))
        import jax
        import jax.numpy as jnp

        bp_hb_j = jax.tree_util.tree_map(lambda a: jnp.asarray(a) if isinstance(a, np.ndarray) else a, bp_hb)
        for k_val, h_a, h_b, b_val in [
            (1e-4, 1.0, 1e-17, 1.0),
            (1e-4, 1e-300, 1e10, 1.0),
            (1e-4, 1e10, 1e-300, 1.0),
            (1e-300, 1e10, 1e9, 1e-10),
        ]:
            bp_e = bp_hb._replace(k_mM=np.array([k_val], dtype=np.float64))
            ga = np.array([h_a, b_val], dtype=np.float64).reshape((2, 1, 1, 1))
            gb = np.array([h_b, b_val], dtype=np.float64).reshape((2, 1, 1, 1))
            u_a, _, _, ok_a = cg.solve_buffered_equilibrium(ga[:1].reshape(1, 1), ga[1:].reshape(1, 1), bp_e, xp=np)
            df_e_np, _, ok_e_np = cg.buffered_grid_free_energy_change_pJ(ga, gb, u_a, 1.0, T_K, bp_e, xp=np)
            assert bool(np.all(ok_a)) and bool(ok_e_np) and math.isfinite(float(df_e_np))
            if k_val == 1e-4 and h_a == 1.0:
                df_e_j, _, ok_e_j = jax.jit(
                    lambda a_, b_, u_: cg.buffered_grid_free_energy_change_pJ(a_, b_, u_, 1.0, T_K, bp_hb_j, xp=jnp)
                )(jnp.asarray(ga), jnp.asarray(gb), jnp.asarray(u_a))
                assert bool(ok_e_j) and abs(float(df_e_j) - float(df_e_np)) <= 1e-12 * max(abs(float(df_e_np)), 1.0)
        bp_ext_k = bp_hb._replace(k_mM=np.array([1e-300], dtype=np.float64))
        psi_100, _, ok_100 = cg.volume_gauge_bridge_pJ(np.array([[2.0], [1.0]]), np.array([1e-100]), 1.0, T_K, bp_ext_k, xp=np)
        psi_309, _, ok_309 = cg.volume_gauge_bridge_pJ(np.array([[2.0], [1.0]]), np.array([1e-309]), 1.0, T_K, bp_ext_k, xp=np)
        assert bool(ok_100[0]) and math.isfinite(float(psi_100[0])) and not bool(ok_309[0])

        # _be_1d_facilitated_monoprotic extreme r=1e250 fails closed with zero RuntimeWarnings
        arr_x = np.zeros((2, 1, 1, 4), dtype=np.float64)
        arr_x[0, 0, 0, :] = [1e-200, 1e100, 1e-200, 1e100]
        arr_x[1, 0, 0, :] = 1.0
        out_fac_bad = cg._be_1d_facilitated_monoprotic(
            arr_x, np.full((1, 1, 1, 4), 1e-4), np.full((1, 2, 1, 1, 4), 0.5),
            np.asarray(1e250), np.array([0.0]), cg.BC_NEUMANN, cg.BC_NEUMANN,
            np.array([1e-4]), np.array([1e-4]), np.array([[0.5, 0.5]]), np.array([[0.5, 0.5]]),
            np.zeros((1, 3)), np.ones((1, 4)), np.zeros((1, 4)), np.zeros((1,)), np.zeros((1,)),
            np.ones((1,)), np.zeros((1,)), np.array([1.0]), np.array([1.0]), bp_hb.k_mM, 1.0, xp=np,
        )
        assert not bool(out_fac_bad[-1])

        # (1c) Planted naive H-proportional debit Second-Law counterexample (Q < 0) vs exact return (Q > 0)
        H0, B0, w2 = np.array([1.05, 1.95]), np.array([1.0, 1.0]), np.array([0.8, 0.2])
        H_in, B_in, H_out = float(np.dot(w2, H0)), float(np.dot(w2, B0)), 0.93
        H1_naive = H0 - (w2 * H0 / H_in) * (H_in - H_out)
        df_st_n, _, _ = cg.buffered_equilibrium_dF_pJ(
            np.array([[H_in], [B_in]]), np.array([[H_out], [B_in]]), v_vox, T_K, bp_hb, xp=np
        )
        df_vx_n, _, _ = cg.buffered_equilibrium_dF_pJ(
            np.vstack([H0, B0]), np.vstack([H1_naive, B0]), v_vox, T_K, bp_hb, xp=np
        )
        assert float(df_st_n[0] - np.sum(df_vx_n)) < -0.5
        g_ex, q_ex, df_ex, _, _, ok_ex = cg.unstage_ports_buffered(
            np.vstack([H0, B0]).reshape((2, 1, 1, 2)),
            np.array([[0, 1]], dtype=np.int64),
            w2[None, :],
            np.array([1.0]),
            np.array([[H_in], [B_in]]),
            np.array([[H_out], [B_in]]),
            v_vox,
            T_K,
            bp_hb,
            xp=np,
        )
        assert bool(ok_ex) and float(q_ex[0]) > 0.0

        # (1d) General L=2 cells.binding.rapid_binding@1 (H, Mg + ATP with HATP, MgATP) kernel checks
        ln10 = math.log(10.0)
        net = rb.network(
            ("H", "Mg"),
            (
                (
                    "ATP",
                    (
                        ("ATP", (), 0.0),
                        ("HATP", (("H", 1),), 6.5 * ln10),
                        ("MgATP", (("Mg", 1),), 4.0 * ln10),
                    ),
                    1000.0,
                    (("H", 1e9), ("Mg", 1e8)),
                ),
            ),
        )
        _, cl1, cb1 = rb.connected_sets(np.ones((1, 1), dtype=bool), net["counts"])
        bp_gen = cg.BufferedClosureParams(
            is_general=True,
            is_b4=np.asarray(False),
            lig_idx=np.array([0, 1], dtype=np.int64),
            bind_idx=np.array([2], dtype=np.int64),
            unheld_idx=np.zeros((0,), dtype=np.int64),
            k_mM=np.ones((1,)),
            k_on=np.ones((1,)),
            mu_base_prime=np.zeros((1,)),
            counts=net["counts"],
            present=net["present"],
            log_beta=net["log_beta"],
            comp_l=cl1[:, :, 0],
            comp_b=cb1[:, :, 0],
            margin_vertices=net["margin_vertices"],
            step_matrix=net["step_matrix"],
            step_from=net["step_from"],
            step_ligand=net["step_ligand"],
            step_kon=net["step_kon"],
            conservation=net["conservation"],
        )
        g_gen = np.array(
            [[[[0.6, 1.0, 0.8, 1.2]]], [[[0.9, 1.3, 1.1, 0.7]]], [[[2.0, 1.8, 2.2, 1.9]]]],
            dtype=np.float64,
        )
        u0_g, _, _, ok0_g = cg.solve_buffered_equilibrium(
            g_gen[:2].reshape(2, -1) / v_vox, g_gen[2:3].reshape(1, -1) / v_vox, bp_gen, xp=np
        )
        assert bool(np.all(ok0_g))
        # General cells.binding.rapid_binding@1 deep-depletion ratio (n1/n0 = 1e-17) & huge-voxel dPsi
        g_dep0 = np.array([1.0, 1.0, 2.0], dtype=np.float64).reshape((3, 1, 1, 1))
        g_dep1 = np.array([1e-17, 1.0, 2.0], dtype=np.float64).reshape((3, 1, 1, 1))
        u_dep0, _, _, ok_dep0 = cg.solve_buffered_equilibrium(
            g_dep0[:2].reshape(2, 1), g_dep0[2:].reshape(1, 1), bp_gen, xp=np
        )
        df_dep_g, _, ok_dep_g = cg.buffered_grid_free_energy_change_pJ(
            g_dep0, g_dep1, u_dep0, 1.0, T_K, bp_gen, xp=np
        )
        bp_gen_j = jax.tree_util.tree_map(lambda a: jnp.asarray(a) if isinstance(a, np.ndarray) else a, bp_gen)
        df_dep_gj, _, ok_dep_gj = jax.jit(
            lambda a_, b_, u_: cg.buffered_grid_free_energy_change_pJ(a_, b_, u_, 1.0, T_K, bp_gen_j, xp=jnp)
        )(jnp.asarray(g_dep0), jnp.asarray(g_dep1), jnp.asarray(u_dep0))
        assert bool(np.all(ok_dep0)) and bool(ok_dep_g) and bool(ok_dep_gj) and math.isfinite(float(df_dep_g))
        assert abs(float(df_dep_gj) - float(df_dep_g)) <= 1e-12 * max(abs(float(df_dep_g)), 1.0)
        v_gbig = 1e7
        ng0 = np.array([[1.2 * v_gbig], [0.9 * v_gbig], [2.0 * v_gbig]])
        ng1 = np.array([[1.2 * v_gbig - 1e-3], [0.9 * v_gbig + 5e-4], [2.0 * v_gbig]])
        dpsi_gb, mag_gb, ok_dgb = cg.volume_gauge_bridge_diff_pJ(ng0, ng1, np.array([0.6]), v_gbig, T_K, bp_gen, xp=np)
        df_gb0, _, _ = cg.buffered_equilibrium_dF_pJ(ng0, ng1, v_gbig, T_K, bp_gen, xp=np)
        df_gbe, _, _ = cg.buffered_equilibrium_dF_pJ(ng0, ng1, 0.6 * v_gbig, T_K, bp_gen, xp=np)
        assert bool(ok_dgb[0]) and abs(float(dpsi_gb[0] - (df_gbe[0] - df_gb0[0]))) < 1e-15 and float(mag_gb[0]) < 1.0
        # v1 vs 1-buffer general cells.binding.rapid_binding@1 lag agreement when dB/dt != 0
        net_1b = rb.network(
            ("H",),
            (("B", (("B", (), 0.0), ("HB", (("H", 1),), 7.0 * ln10)), 1000.0, (("H", 1e9),)),),
        )
        _, cl1b, cb1b = rb.connected_sets(np.ones((1, 1), dtype=bool), net_1b["counts"])
        bp_1b_gen = bp_gen._replace(
            lig_idx=np.array([0], dtype=np.int64),
            bind_idx=np.array([1], dtype=np.int64),
            counts=net_1b["counts"],
            present=net_1b["present"],
            log_beta=net_1b["log_beta"],
            comp_l=cl1b[:, :, 0],
            comp_b=cb1b[:, :, 0],
            margin_vertices=net_1b["margin_vertices"],
            step_matrix=net_1b["step_matrix"],
            step_from=net_1b["step_from"],
            step_ligand=net_1b["step_ligand"],
            step_kon=net_1b["step_kon"],
            conservation=net_1b["conservation"],
        )
        g_lag = np.array([0.5001, 1.0], dtype=np.float64).reshape((2, 1, 1, 1))
        r_lag = np.array([0.105, 525.0], dtype=np.float64).reshape((2, 1, 1, 1))
        lag_v1, ok_lv1 = cg.buffered_voxel_lag_check(
            g_lag, r_lag, 1.0, bp_hb._replace(k_on=np.array([1e9])), xp=np
        )
        lag_gn, ok_lgn = cg.buffered_voxel_lag_check(g_lag, r_lag, 1.0, bp_1b_gen, xp=np)
        assert bool(ok_lv1) and bool(ok_lgn) and abs(float(lag_v1) - float(lag_gn)) <= 1e-12 * max(float(lag_v1), 1e-12)
        for bc_kind_x, d_vec in [
            (cg.BC_PERIODIC, np.array([1e-9, 1e-9, 1e-9])),
            (cg.BC_DIRICHLET, np.array([1e-9, 5e-10, 0.0])),
        ]:
            fx_g = cg.precompute_adi_axis(4, bc_kind_x, bc_kind_x, d_vec, 1e-5, 5e-4)
            fy_g = cg.precompute_adi_axis(1, cg.BC_NEUMANN, cg.BC_NEUMANN, np.zeros(3), 1e-5, 5e-4)
            fz_g = cg.precompute_adi_axis(1, cg.BC_NEUMANN, cg.BC_NEUMANN, np.zeros(3), 1e-5, 1e-3)
            bc_k = np.full((3, 2), cg.BC_NEUMANN, dtype=np.int64)
            bc_k[0, :] = bc_kind_x
            bc_c = np.ones((3, 3, 2), dtype=np.float64)
            bc_c[:, 0, 0] = [0.7, 1.0, 2.0]
            bc_c[:, 0, 1] = [1.1, 0.8, 1.9]
            bc_u = np.zeros((2, 3, 2))
            bc_f = np.ones((1, 3, 3, 2))
            for end in (0, 1):
                ub, _, fb, okb = cg.solve_buffered_equilibrium(
                    bc_c[:2, 0, end : end + 1], bc_c[2:3, 0, end : end + 1], bp_gen, xp=np
                )
                assert bool(np.all(okb))
                bc_u[:, 0, end] = ub[:, 0]
                bc_f[:, :, 0, end] = fb[:, :, 0]
            p_g = SimpleNamespace(
                field_voxel_volume_pL=v_vox,
                field_substeps_xyz=np.array([fx_g.substeps, fy_g.substeps, fz_g.substeps], dtype=np.int64),
                field_r_xyz=np.stack([fx_g.r_int, fy_g.r_int, fz_g.r_int], axis=1),
                field_bc_kind=bc_k,
                field_bc_dirichlet_mM=bc_c,
                field_bc_free_u=bc_u,
                field_bc_forms_mM=bc_f,
                field_buf_equal_d_xyz=np.array([bool(np.all(d_vec == d_vec[0])), True, True], dtype=bool),
                field_buf_immobile_binders_xyz=np.array([d_vec[2] == 0.0, True, True], dtype=bool),
                field_thomas_x_cp=fx_g.cp, field_thomas_x_inv_d=fx_g.inv_d, field_thomas_x_sm_z=fx_g.sm_z,
                field_thomas_x_sm_v0=fx_g.sm_v0, field_thomas_x_sm_vn=fx_g.sm_vn,
                field_thomas_x_sm_inv_denom=fx_g.sm_inv_denom, field_thomas_x_sub_neg=fx_g.sub_neg,
                field_thomas_y_cp=fy_g.cp, field_thomas_y_inv_d=fy_g.inv_d, field_thomas_y_sm_z=fy_g.sm_z,
                field_thomas_y_sm_v0=fy_g.sm_v0, field_thomas_y_sm_vn=fy_g.sm_vn,
                field_thomas_y_sm_inv_denom=fy_g.sm_inv_denom, field_thomas_y_sub_neg=fy_g.sub_neg,
                field_thomas_z_cp=fz_g.cp, field_thomas_z_inv_d=fz_g.inv_d, field_thomas_z_sm_z=fz_g.sm_z,
                field_thomas_z_sm_v0=fz_g.sm_v0, field_thomas_z_sm_vn=fz_g.sm_vn,
                field_thomas_z_sm_inv_denom=fz_g.sm_inv_denom, field_thomas_z_sub_neg=fz_g.sub_neg,
            )
            g_nx, q_g, src_g, sink_g, w_g, _, ok_g = cg.adi_cn_3d_step_buffered(g_gen, p_g, T_K, bp_gen, xp=np)
            assert bool(ok_g) and np.all(q_g >= -1e-18)
            df_gg, _, _ = cg.buffered_grid_free_energy_change_pJ(g_gen, g_nx, u0_g, v_vox, T_K, bp_gen, xp=np)
            assert abs(float(df_gg + np.sum(q_g) - np.sum(w_g))) < 1e-13
            assert np.max(np.abs(np.sum(g_nx - g_gen, axis=(1, 2, 3)) + sink_g - src_g)) < 1e-14

        # (2) Independent SciPy BDF FVM 2nd-order convergence for equal-D, immobile-B, and facilitated 16x
        L_box = 8e-5
        nx_c = 16
        dx_c = L_box / nx_c
        xs_c = (np.arange(nx_c) + 0.5) * dx_c
        v_c = cg.PL_PER_M3 * dx_c**3
        for d_h, d_b, t_end, h_fn, b_fn in [
            (1e-9, 1e-9, 0.02, lambda x: 0.4 + 0.25 * np.cos(math.pi * x / L_box), lambda x: 0.8 + 0.15 * np.cos(2 * math.pi * x / L_box)),
            (1.6e-9, 0.0, 0.05, lambda x: 0.55 + 0.45 * np.cos(math.pi * x / L_box), lambda x: 0.5 + 0.1 * np.cos(2 * math.pi * x / L_box)),
            (1.6e-9, 1e-10, 0.05, lambda x: 0.55 + 0.45 * np.cos(math.pi * x / L_box), lambda x: 0.5 + 0.1 * np.cos(2 * math.pi * x / L_box)),
        ]:
            H0_c, B0_c = h_fn(xs_c), b_fn(xs_c)

            def _rhs(_t, y, _dh=d_h, _db=d_b):
                H, B = y[:nx_c], y[nx_c:]
                h, _ = rpb.free_proton(H, B[None, :], k_mM[:, None], xp=np)
                a = B * h / (h + k_mM[0])
                jH = (-_dh * np.diff(h) - _db * np.diff(a)) / dx_c
                jB = -_db * np.diff(B) / dx_c
                dH, dB = np.zeros(nx_c), np.zeros(nx_c)
                dH[:-1] -= jH / dx_c
                dH[1:] += jH / dx_c
                dB[:-1] -= jB / dx_c
                dB[1:] += jB / dx_c
                return np.concatenate([dH, dB])

            sol = solve_ivp(_rhs, (0.0, t_end), np.concatenate([H0_c, B0_c]), method="BDF", rtol=1e-12, atol=1e-14)
            assert sol.success
            H_ref, B_ref = sol.y[:nx_c, -1], sol.y[nx_c:, -1]
            errs = []
            for n_st in (4, 8, 16):
                dt_c = t_end / n_st
                g_c = np.stack([H0_c * v_c, B0_c * v_c], axis=0)[:, None, None, :]
                g_c0 = g_c.copy()
                fx_c = cg.precompute_adi_axis(nx_c, cg.BC_NEUMANN, cg.BC_NEUMANN, np.array([d_h, d_b]), dx_c, 0.5 * dt_c)
                fy_c = cg.precompute_adi_axis(1, cg.BC_NEUMANN, cg.BC_NEUMANN, np.zeros(2), dx_c, 0.5 * dt_c)
                fz_c = cg.precompute_adi_axis(1, cg.BC_NEUMANN, cg.BC_NEUMANN, np.zeros(2), dx_c, dt_c)
                p_c = SimpleNamespace(
                    field_voxel_volume_pL=v_c,
                    field_substeps_xyz=np.array([fx_c.substeps, fy_c.substeps, fz_c.substeps], dtype=np.int64),
                    field_r_xyz=np.stack([fx_c.r_int, fy_c.r_int, fz_c.r_int], axis=1),
                    field_bc_kind=np.full((3, 2), cg.BC_NEUMANN, dtype=np.int64),
                    field_bc_dirichlet_mM=np.ones((2, 3, 2)),
                    field_bc_free_u=np.zeros((1, 3, 2)),
                    field_bc_forms_mM=np.ones((1, 2, 3, 2)),
                    field_buf_equal_d_xyz=np.array([d_h == d_b, True, True], dtype=bool),
                    field_buf_immobile_binders_xyz=np.array([d_b == 0.0, True, True], dtype=bool),
                    field_thomas_x_cp=fx_c.cp, field_thomas_x_inv_d=fx_c.inv_d, field_thomas_x_sm_z=fx_c.sm_z,
                    field_thomas_x_sm_v0=fx_c.sm_v0, field_thomas_x_sm_vn=fx_c.sm_vn,
                    field_thomas_x_sm_inv_denom=fx_c.sm_inv_denom, field_thomas_x_sub_neg=fx_c.sub_neg,
                    field_thomas_y_cp=fy_c.cp, field_thomas_y_inv_d=fy_c.inv_d, field_thomas_y_sm_z=fy_c.sm_z,
                    field_thomas_y_sm_v0=fy_c.sm_v0, field_thomas_y_sm_vn=fy_c.sm_vn,
                    field_thomas_y_sm_inv_denom=fy_c.sm_inv_denom, field_thomas_y_sub_neg=fy_c.sub_neg,
                    field_thomas_z_cp=fz_c.cp, field_thomas_z_inv_d=fz_c.inv_d, field_thomas_z_sm_z=fz_c.sm_z,
                    field_thomas_z_sm_v0=fz_c.sm_v0, field_thomas_z_sm_vn=fz_c.sm_vn,
                    field_thomas_z_sm_inv_denom=fz_c.sm_inv_denom, field_thomas_z_sub_neg=fz_c.sub_neg,
                )
                u0_c, _, _, _ = cg.solve_buffered_equilibrium(
                    g_c0[0:1].reshape(1, -1) / v_c, g_c0[1:2].reshape(1, -1) / v_c, bp_hb, xp=np
                )
                q_sum = np.zeros(2)
                for _ in range(n_st):
                    g_c, dq, _, _, _, _, ok_s = cg.adi_cn_3d_step_buffered(g_c, p_c, T_K, bp_hb, xp=np)
                    assert bool(ok_s) and np.all(dq >= -1e-18)
                    q_sum += dq
                df_c, _, _ = cg.buffered_grid_free_energy_change_pJ(g_c0, g_c, u0_c, v_c, T_K, bp_hb, xp=np)
                assert abs(float(df_c + np.sum(q_sum))) < 1e-12
                errs.append(float(np.max(np.abs(g_c[0, 0, 0] / v_c - H_ref)) + np.max(np.abs(g_c[1, 0, 0] / v_c - B_ref))))
            assert 3.8 <= errs[1] / errs[2] <= 4.2

        # (3a) t=0 buffered equivalence (H flux, rotor omega, rotor work <= 1e-11 rel; planted total-H shift)
        spec_b = parse_spec(_fr84_phase2b_raw(buffered_outside=True, with_rotor=True))
        spec_r = parse_spec(_fr84_phase2b_raw(buffered_outside=False, with_rotor=True))
        spec_p = parse_spec(_fr84_phase2b_raw(buffered_outside=False, h_free_ext_mM=0.5001, with_rotor=True))
        mb, mr, mp = get_model(spec_b.model), get_model(spec_r.model), get_model(spec_p.model)
        sb, pb = mb.initial_values(spec_b)
        sr, pr = mr.initial_values(spec_r)
        sp, pp = mp.initial_values(spec_p)
        cb = mb.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec_b, [0.0])))
        cr = mr.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec_r, [0.0])))
        cp = mp.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec_p, [0.0])))
        rb0, rr0, rp0 = mb.rhs(sb, cb, pb, pb.active, xp=np), mr.rhs(sr, cr, pr, pr.active, xp=np), mp.rhs(sp, cp, pp, pp.active, xp=np)
        hi_b, hi_r = list(spec_b.model.species_ids).index("H"), list(spec_r.model.species_ids).index("H")
        assert abs(float(rb0.amount_increment[hi_b, 0]) - float(rr0.amount_increment[hi_r, 0])) / abs(float(rr0.amount_increment[hi_r, 0])) <= 1e-11
        assert abs(float(rb0.rotor_angle_rad[0]) - float(rr0.rotor_angle_rad[0])) / abs(float(rr0.rotor_angle_rad[0])) <= 1e-11
        assert abs(float(rb0.rotor_external_work_pJ[0]) - float(rr0.rotor_external_work_pJ[0])) / abs(float(rr0.rotor_external_work_pJ[0])) <= 1e-11
        assert abs(float(rp0.amount_increment[hi_r, 0]) / float(rb0.amount_increment[hi_b, 0])) > 1000.0
        assert abs(1e3 * (R * T_K / F) * math.log(0.5001 / 1e-4) - 227.5) < 2.0

        # (3b) jit=False 2-cell moving two-plate capacitance & electroneutral restage (0.0 C shift)
        dx = 1e-5
        raw_2c = _fr84_phase2b_raw(
            buffered_outside=True,
            buffered_cell=True,
            n_cells=2,
            overlap_mode="volume_partitioned",
            grid_shape=(5, 1, 1),
            gradient_h=(2e3, 0.0, 0.0),
            gradient_b=(1e3, 0.0, 0.0),
            d_h=1.6e-9,
            d_b=1e-10,
            footprint_law="trilinear",
            k_exch=2,
            dt=1e-3,
            n_steps=4,
            initial_positions=[[0.5 * dx, 0.5 * dx, 0.5 * dx], [2.5 * dx, 0.5 * dx, 0.5 * dx]],
            trajectories={
                "p_0": [{"time": 0.0, "position_m": [0.5 * dx, 0.5 * dx, 0.5 * dx]}, {"time": 0.004, "position_m": [1.3 * dx, 0.5 * dx, 0.5 * dx]}],
                "p_1": [{"time": 0.0, "position_m": [2.5 * dx, 0.5 * dx, 0.5 * dx]}, {"time": 0.004, "position_m": [3.3 * dx, 0.5 * dx, 0.5 * dx]}],
            },
        )
        spec_2c = parse_spec(raw_2c)
        ok_2c, states_2c, m2, p2 = _run_operator_host_steps(spec_2c)
        assert ok_2c
        z2 = np.asarray(p2.valence)
        for row in states_2c:
            bal = m2.balances(row, p2)
            assert abs(float(bal["energy"])) < 1e-12 and abs(float(bal["field_grid_energy"])) < 1e-12
            qc = np.asarray(p2.initial_cell_charge_C) + CHARGE_PER_FMOL * np.sum(z2 * np.asarray(row.amount_increment), axis=0)
            qo = np.asarray(p2.initial_outside_charge_C) + CHARGE_PER_FMOL * np.sum(z2 * np.asarray(row.extracellular_amount_increment), axis=0)
            assert float(np.max(np.abs(qc + qo))) <= 1e-26
        fin_2c = states_2c[-1]
        dn_g = np.asarray(fin_2c.field_restage_delta_fmol)
        dn_bg = np.asarray(fin_2c.field_counter_ion_restage_delta_fmol)
        assert np.all(np.abs(dn_bg) > 0.0)
        assert float(np.max(np.abs(CHARGE_PER_FMOL * (np.sum(np.asarray(p2.field_species_valence)[:, None] * dn_g, axis=0) + float(p2.field_counter_ion_valence) * dn_bg)))) <= 1e-28
        assert all(float(np.max(np.abs(r.electrode_charge_transferred_C))) == 0.0 for r in states_2c)
        assert all(float(np.max(np.abs(r.electrode_work_pJ))) == 0.0 for r in states_2c)

        # (4) All named Phase 2b definition & runtime refusals
        r_no_el = _fr84_phase2b_raw()
        del r_no_el["model"]["operators"][0]["electrolyte"]
        with pytest.raises(ConfigError, match=cfe.MISSING_ELECTROLYTE):
            parse_spec(r_no_el)

        r_neu_el = _fr84_raw()
        r_neu_el["model"]["operators"][0]["electrolyte"] = {
            "counter_ion": "Cl",
            "background_ionic_strength_mM": 150.0,
        }
        with pytest.raises(ConfigError, match=cfe.INVALID_GRID):
            parse_spec(r_neu_el)

        r_ci_grid = _fr84_phase2b_raw()
        r_ci_grid["model"]["operators"][0]["electrolyte"]["counter_ion"] = "H"
        with pytest.raises(ConfigError, match=cfe.INVALID_COUNTER_ION):
            parse_spec(r_ci_grid)

        r_ci_mov = _fr84_phase2b_raw()
        r_ci_mov["model"]["membranes"][0]["permeability_m_per_s"]["Cl"] = 1e-9
        with pytest.raises(ConfigError, match=cfe.INVALID_COUNTER_ION):
            parse_spec(r_ci_mov)

        r_mm1 = _fr84_phase2b_raw(buffered_cell=True)
        del r_mm1["model"][proton_buffer.MODEL_KEY][0]["buffers"]["port_0"]
        with pytest.raises(ConfigError, match=cfe.BUFFERED_PORT_CLOSURE_MISMATCH):
            parse_spec(r_mm1)

        r_mm2 = _fr84_phase2b_raw()
        r_mm2["model"]["operators"][0]["species"] = r_mm2["model"]["operators"][0]["species"][:1]
        with pytest.raises(ConfigError, match=cfe.BUFFERED_PORT_CLOSURE_MISMATCH):
            parse_spec(r_mm2)

        r_2p = _fr84_phase2b_raw(overlap_mode="volume_partitioned")
        p1 = copy.deepcopy(r_2p["model"]["extracellular"][0])
        p1["id"], p1["initial_charge_C"] = "port_1", 0.0
        p1["fixed_charge_equivalent_fmol"] = -sum(
            dict(Na=1, K=1, Cl=-1, H=1, B=-1)[s] * p1["initial_amount_fmol"][s] for s in p1["initial_amount_fmol"]
        )
        r_2p["model"]["extracellular"].append(p1)
        m1 = copy.deepcopy(r_2p["model"]["membranes"][0])
        m1["id"], m1["outside"] = "mem_1", "port_1"
        r_2p["model"]["membranes"].append(m1)
        r_2p["model"][proton_buffer.MODEL_KEY][0]["buffers"]["port_1"] = ["B"]
        r_2p["model"]["operators"][0]["ports"].append(
            {"id": "p_1", "outside_node": "port_1", "footprint": {"law": "nearest"}, "exchange_interval_steps": 2, "initial_position_m": [1.5e-5, 5e-6, 5e-6]}
        )
        r_2p["experiment"]["membrane_controls"].append({"membrane_id": "mem_1", "schedule": [{"time": 0.0, "availability": 1.0}]})
        r_2p["execution"]["extracellular_capacity"] = 2
        r_2p["execution"]["membrane_capacity"] = 2
        with pytest.raises(ConfigError, match=cfe.MULTI_CHARGED_PORTS_SAME_CELL):
            parse_spec(r_2p)

        r_ud = _fr84_phase2b_raw(buffered_outside=False)
        r_ud["model"]["species"].extend([
            dict(id="Mg", valence=2, standard_mu_RT=0.0),
            dict(id="ATP", valence=-4, standard_mu_RT=0.0, forms=[
                dict(id="HATP", counts={"H": 1}, valence=-3, standard_mu_RT=-6.5 * ln10),
                dict(id="MgATP", counts={"Mg": 1}, valence=-2, standard_mu_RT=-4.0 * ln10),
            ]),
        ])
        for n in (*r_ud["model"]["cells"], *r_ud["model"]["extracellular"]):
            old_h, new_h, mg_a, atp_a = n["initial_amount_fmol"]["H"], 0.8 * n["volume_pL"], 1.0 * n["volume_pL"], 2.0 * n["volume_pL"]
            n["initial_amount_fmol"].update(H=new_h, Mg=mg_a, ATP=atp_a)
            n["fixed_charge_equivalent_fmol"] -= (new_h - old_h) + 2.0 * mg_a - 4.0 * atp_a
        for m in r_ud["model"]["membranes"]:
            m["permeability_m_per_s"].update(Mg=0.0, ATP=0.0)
        r_ud["model"][passive_routes.MODEL_KEY][0]["law"] = "cells.route.proton_constant_field_leak@2"
        r_ud["model"][proton_buffer.MODEL_KEY] = [{
            "read_id": proton_buffer.GENERAL_READ_ID,
            "ligand_rows": ["H", "Mg"],
            "binders": {"port_0": ["ATP"]},
            "k_on_per_mM_s": {"ATP": {"H": 1e9, "Mg": 1e8}},
            "proton_row": "H",
        }]
        r_ud["model"]["operators"][0]["species"] = [
            {"id": "H", "diffusivity_m2_per_s": 1e-9, "initial": {"form": "uniform", "concentration_mM": 0.8}, "catalogue": None, "evidence": None},
            {"id": "Mg", "diffusivity_m2_per_s": 5e-10, "initial": {"form": "uniform", "concentration_mM": 1.0}, "catalogue": None, "evidence": None},
            {"id": "ATP", "diffusivity_m2_per_s": 2e-10, "initial": {"form": "uniform", "concentration_mM": 2.0}, "catalogue": None, "evidence": None},
        ]
        r_ud["execution"]["material_balance_atol_fmol"].update(Mg=1e-10, ATP=1e-10)
        with pytest.raises(ConfigError, match=cfe.UNSUPPORTED_BUFFERED_DIFFUSIVITY):
            parse_spec(r_ud)

        # Ungrounded / floating charged continuum port beside grounded reservoir bath (1-cell & 2-cell)
        for n_fc, om_fc in ((1, "disjoint_only"), (2, "volume_partitioned")):
            r_fl = _fr84_phase2b_raw(n_cells=n_fc, overlap_mode=om_fc)
            v_fl = {sp["id"]: sp["valence"] for sp in r_fl["model"]["species"]}
            r_fl["model"]["extracellular"].append({
                "id": "o_bath",
                "volume_pL": 1000.0,
                "initial_amount_fmol": {k: 1000.0 * (145.0 if k == "Na" else 5.0 if k == "K" else 150.0 if k == "Cl" else 1e-4 if k == "H" else 1e-6) for k in v_fl},
                "fixed_charge_equivalent_fmol": 0.0,
                "initial_charge_C": 0.0,
                "reservoir": True,
                "boundary_potential_V": 0.0,
            })
            r_fl["model"]["extracellular"][-1]["fixed_charge_equivalent_fmol"] = -sum(
                v_fl[k] * r_fl["model"]["extracellular"][-1]["initial_amount_fmol"][k] for k in v_fl
            )
            for ci in range(n_fc):
                r_fl["model"]["membranes"].append({
                    "id": f"mem_bath_{ci}",
                    "inside": f"cell_{ci}",
                    "outside": "o_bath",
                    "area_m2": 1e-10,
                    "capacitance_F": 1e-12,
                    "permeability_m_per_s": {**dict.fromkeys(v_fl, 0.0), "K": 1e-8},
                    "law": "cells.route.constant_field@1",
                    "pump": None,
                    "calcium_pump": None,
                })
                qe_fl = r_fl["model"]["cells"][ci]["initial_charge_C"]
                r_fl["model"]["cells"][ci]["initial_charge_C"] += qe_fl
                r_fl["model"]["cells"][ci]["fixed_charge_equivalent_fmol"] += qe_fl / CHARGE_PER_FMOL
                r_fl["experiment"]["membrane_controls"].append({
                    "membrane_id": f"mem_bath_{ci}",
                    "schedule": [{"time": 0.0, "availability": 1.0}],
                })
            r_fl["model"]["closure"] = {
                "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
                "gauge_reference": None,
            }
            r_fl["execution"]["extracellular_capacity"] = n_fc + 1
            r_fl["execution"]["membrane_capacity"] = 2 * n_fc
            with pytest.raises(ConfigError, match=cfe.UNSUPPORTED_COMP):
                parse_spec(r_fl)

        # Runtime envelope refusals: liquid_junction_envelope, continuum kinetic lag, counter-ion exhaustion
        assert not _run_operator_host_steps(parse_spec(_fr84_phase2b_raw(gradient_h=(5e3, 0.0, 0.0), k_exch=1, n_steps=2, max_lj_V=1e-9)))[0]
        assert not _run_operator_host_steps(parse_spec(_fr84_phase2b_raw(gradient_h=(5e3, 0.0, 0.0), k_on_ext=1.0, leak_perm=0.0, k_exch=1, n_steps=2, max_lj_V=1.0)))[0]
        assert not _run_operator_host_steps(parse_spec(_fr84_phase2b_raw(
            gradient_h=(1e4, 0.0, 0.0),
            cl_init_mM=1e-3,
            k_exch=1,
            n_steps=2,
            max_lj_V=1.0,
            initial_positions=[[3.5e-5, 5e-6, 5e-6]],
            trajectories={"p_0": [{"time": 0.0, "position_m": [3.5e-5, 5e-6, 5e-6]}, {"time": 0.002, "position_m": [0.5e-5, 5e-6, 5e-6]}]},
        )))[0]


def test_continuum_field_exchange_phase2c_face_flux_reservoirs_bdf_and_refusals():
    """FR-84 Phase 2c fast host/kernel verification (~2.5 s cold on 1 core, zero world XLA compiles):
    (1) Exact slab divergence (`axis_totals`) and voxel-by-voxel 3D divergence (`full_faces`) to
        < 1e-13 across periodic, neumann, dirichlet, single/two-face/multi-axis finite_reservoir,
        n=1 single-voxel chamber, mixed finite_reservoir+dirichlet, and buffered Phase 2b diffusion
        (equal-D, immobile-B, facilitated 16x, and general L=2 cells.binding.rapid_binding@1 + unheld neutral);
    (2) Independent SciPy BDF FVM reference for a 2-face finite-reservoir gradient chamber
        (`x_low` high, `x_high` low) & 3D multi-axis reservoirs: O(dx^2 + dt^2) 2nd-order
        convergence (3.8-4.2x), W_bc == 0.0, exact mass & < 1e-12 pJ energy closure, Q_diff >= 0,
        exact n=1 analytical exponential relaxation, and jax.jit parity;
    (3) Coupled host-mode moving-cell 2-face gradient chamber (disjoint & overlapping, K_exch=2),
        parse/to_dict round-trip, working_size / max_working_bytes budgeting, and all Phase 2c
        fail-closed refusals (invalid face_flux_readout, periodic+finite_reservoir, bad volume_pL
        or initial_concentration_mM, unsupported_finite_reservoir_buffered_phase2c, bind-time
        stiff_diffusion_substeps CFL breach, and runtime kernel CFL breach), zero RuntimeWarnings."""
    import copy
    import math
    import warnings
    from types import SimpleNamespace

    from scipy.integrate import solve_ivp

    from cells.definitions import pump_composite_spec as cs
    from cells.execution.resources import row_bytes
    from cells.laws.reactions import rapid_binding as rb
    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe
    from cells.registry.models import get_model

    T_K = 310.0

    def _build_neutral_p(shape, dx_xyz, bc_k, bc_dir, bc_res_v, diffs, dt_exch, res_indices):
        nx, ny, nz = shape
        v_vox = cg.PL_PER_M3 * dx_xyz[0] * dx_xyz[1] * dx_xyz[2]
        taus = (0.5 * dt_exch, 0.5 * dt_exch, dt_exch)
        m_faces = (ny * nz, nx * nz, nx * ny)
        rfacs = [
            cg.precompute_adi_axis_reservoir(
                shape[d],
                int(bc_k[d, 0]),
                int(bc_k[d, 1]),
                diffs[:, d],
                dx_xyz[d],
                taus[d],
                m_faces[d],
                v_vox,
                float(bc_res_v[d, 0]),
                float(bc_res_v[d, 1]),
            )
            for d in range(3)
        ]
        rx, ry, rz = rfacs
        ns = dict(
            field_voxel_volume_pL=v_vox,
            field_substeps_xyz=np.array([rx.axis.substeps, ry.axis.substeps, rz.axis.substeps], dtype=np.int64),
            field_r_xyz=np.stack([rx.axis.r_int, ry.axis.r_int, rz.axis.r_int], axis=1),
            field_bc_kind=bc_k,
            field_bc_dirichlet_mM=bc_dir,
            field_bc_reservoir_volume_pL=bc_res_v,
            field_reservoir_face_indices=np.asarray(res_indices, dtype=np.int64),
        )
        for tag, rf in (("x", rx), ("y", ry), ("z", rz)):
            ax = rf.axis
            ns[f"field_thomas_{tag}_cp"] = ax.cp
            ns[f"field_thomas_{tag}_inv_d"] = ax.inv_d
            ns[f"field_thomas_{tag}_sm_z"] = ax.sm_z
            ns[f"field_thomas_{tag}_sm_v0"] = ax.sm_v0
            ns[f"field_thomas_{tag}_sm_vn"] = ax.sm_vn
            ns[f"field_thomas_{tag}_sm_inv_denom"] = ax.sm_inv_denom
            ns[f"field_thomas_{tag}_sub_neg"] = ax.sub_neg
            ns[f"field_res_{tag}_z_low"] = rf.res_z_low
            ns[f"field_res_{tag}_z_high"] = rf.res_z_high
            ns[f"field_res_{tag}_inv_s00"] = rf.inv_s00
            ns[f"field_res_{tag}_inv_s01"] = rf.inv_s01
            ns[f"field_res_{tag}_inv_s10"] = rf.inv_s10
            ns[f"field_res_{tag}_inv_s11"] = rf.inv_s11
        return SimpleNamespace(**ns), v_vox

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # (1a) Neutral 3D face_flux_readout ("axis_totals" & "full_faces") + finite_reservoir across
        # periodic, neumann, dirichlet, single/two-face/multi-axis finite_reservoir, mixed res+dir, n=1
        rng = np.random.default_rng(20261210)
        configs = [
            # (shape, bc_k, res_vols_3x2, res_c_list, diffs)
            (
                (5, 4, 3),
                np.array([[cg.BC_PERIODIC, cg.BC_PERIODIC], [cg.BC_NEUMANN, cg.BC_NEUMANN], [cg.BC_DIRICHLET, cg.BC_NEUMANN]], dtype=np.int64),
                np.ones((3, 2)),
                [],
                np.array([[1.2e-10, 0.8e-10, 1.5e-10], [0.0, 0.5e-10, 1.0e-10]]),
            ),
            (
                (6, 3, 2),
                np.array([[cg.BC_FINITE_RESERVOIR, cg.BC_FINITE_RESERVOIR], [cg.BC_NEUMANN, cg.BC_NEUMANN], [cg.BC_PERIODIC, cg.BC_PERIODIC]], dtype=np.int64),
                np.array([[50.0, 80.0], [1.0, 1.0], [1.0, 1.0]]),
                [np.array([4.0, 0.3]), np.array([0.2, 2.5])],
                np.array([[1.5e-10, 1.0e-10, 0.9e-10], [0.6e-10, 0.0, 0.4e-10]]),
            ),
            (
                (4, 3, 2),
                np.array([[cg.BC_FINITE_RESERVOIR, cg.BC_DIRICHLET], [cg.BC_NEUMANN, cg.BC_FINITE_RESERVOIR], [cg.BC_FINITE_RESERVOIR, cg.BC_NEUMANN]], dtype=np.int64),
                np.array([[30.0, 1.0], [1.0, 45.0], [60.0, 1.0]]),
                [np.array([3.5, 0.5]), np.array([0.8, 2.2]), np.array([1.7, 1.1])],
                np.array([[1.0e-10, 1.2e-10, 0.8e-10], [0.7e-10, 0.9e-10, 1.1e-10]]),
            ),
            # Single-voxel (Nx=1) chamber between two finite reservoirs (extreme 1e-12 vs 10 mM ratio)
            (
                (1, 2, 2),
                np.array([[cg.BC_FINITE_RESERVOIR, cg.BC_FINITE_RESERVOIR], [cg.BC_NEUMANN, cg.BC_NEUMANN], [cg.BC_NEUMANN, cg.BC_NEUMANN]], dtype=np.int64),
                np.array([[20.0, 35.0], [1.0, 1.0], [1.0, 1.0]]),
                [np.array([10.0, 1e-12]), np.array([1e-12, 8.0])],
                np.array([[2.0e-10, 0.0, 0.0], [1.5e-10, 0.0, 0.0]]),
            ),
        ]
        for shape, bc_k, bc_res_v, res_cs, diffs in configs:
            nx, ny, nz = shape
            s_g = diffs.shape[0]
            res_idx = [2 * d + e for d in range(3) for e in range(2) if int(bc_k[d, e]) == cg.BC_FINITE_RESERVOIR]
            has_res = len(res_idx) > 0
            bc_dir = np.ones((s_g, 3, 2), dtype=np.float64)
            bc_dir[0, :, 0], bc_dir[0, :, 1] = 2.4, 0.6
            bc_dir[1, :, 0], bc_dir[1, :, 1] = 0.5, 1.9
            p_n, v_vox = _build_neutral_p(shape, (1e-5, 1e-5, 1e-5), bc_k, bc_dir, bc_res_v, diffs, 0.05, res_idx)
            grid0 = (0.3 + 2.5 * rng.random((s_g, nz, ny, nx))) * v_vox
            if nx == 1:
                grid0[0] = 1e-6 * v_vox
                grid0[1] = 5.0 * v_vox
            res0 = (
                np.stack(
                    [res_cs[k] * float(bc_res_v[divmod(res_idx[k], 2)]) for k in range(len(res_idx))],
                    axis=1,
                )
                if has_res
                else None
            )
            res_inc0 = np.zeros_like(res0) if has_res else None
            g_ax, dr_ax, q_ax, src_ax, sink_ax, w_ax, _, flx_ax, ok_ax = cg.adi_cn_3d_step_phase2c(
                grid0, res_inc0, p_n, T_K, has_reservoirs=has_res, face_flux_readout=cg.FACE_FLUX_AXIS_TOTALS, res_ref=res0, xp=np
            )
            g_ff, dr_ff, q_ff, src_ff, sink_ff, w_ff, _, flx_ff, ok_ff = cg.adi_cn_3d_step_phase2c(
                grid0, res_inc0, p_n, T_K, has_reservoirs=has_res, face_flux_readout=cg.FACE_FLUX_FULL_FACES, res_ref=res0, xp=np
            )
            assert bool(ok_ax) and bool(ok_ff)
            assert np.array_equal(g_ax, g_ff) and np.array_equal(q_ax, q_ff) and np.array_equal(w_ax, w_ff)
            assert np.all(q_ff >= -1e-18)
            if has_res:
                assert np.array_equal(dr_ax, dr_ff)
            if not np.any(bc_k == cg.BC_DIRICHLET):
                assert np.all(w_ff == 0.0) and np.all(src_ff == 0.0) and np.all(sink_ff == 0.0)

            # Exact voxel-by-voxel 3D divergence for full_faces
            fx_3d, fy_3d, fz_3d = flx_ff
            assert fx_3d.shape == (s_g, nz, ny, nx + 1)
            assert fy_3d.shape == (s_g, nz, ny + 1, nx)
            assert fz_3d.shape == (s_g, nz + 1, ny, nx)
            div_3d = (
                (fx_3d[..., :-1] - fx_3d[..., 1:])
                + (fy_3d[:, :, :-1, :] - fy_3d[:, :, 1:, :])
                + (fz_3d[:, :-1, :, :] - fz_3d[:, 1:, :, :])
            )
            assert float(np.max(np.abs((g_ff - grid0) - div_3d))) < 1e-13

            # Exact axis_totals == plane sum of full_faces
            px, py, pz = flx_ax
            assert float(np.max(np.abs(px - np.sum(fx_3d, axis=(1, 2))))) < 1e-13
            assert float(np.max(np.abs(py - np.sum(fy_3d, axis=(1, 3))))) < 1e-13
            assert float(np.max(np.abs(pz - np.sum(fz_3d, axis=(2, 3))))) < 1e-13

            # Exact slab divergence on any axis whose transverse faces are closed (neumann/periodic)
            closed_d = [
                int(bc_k[d, 0]) in (cg.BC_NEUMANN, cg.BC_PERIODIC)
                and int(bc_k[d, 1]) in (cg.BC_NEUMANN, cg.BC_PERIODIC)
                for d in range(3)
            ]
            for d, (p_d, sum_axes) in enumerate(((px, (1, 2)), (py, (1, 3)), (pz, (2, 3)))):
                if all(closed_d[o] for o in range(3) if o != d):
                    dn_slab = np.sum(g_ax - grid0, axis=sum_axes)
                    assert float(np.max(np.abs((p_d[:, :-1] - p_d[:, 1:]) - dn_slab))) < 1e-13

            # Exact reservoir inventory conservation against boundary plane transfers + < 1e-12 pJ closure
            df_tot = float(np.sum(cg.ideal_dF_endpoints_pJ(grid0, g_ff, v_vox, T_K, xp=np)))
            dm_tot = np.sum(g_ff - grid0, axis=(1, 2, 3))
            if has_res:
                res_vols = np.array([float(bc_res_v[divmod(f, 2)]) for f in res_idx], dtype=np.float64)
                df_tot += float(np.sum(cg.ideal_dF_anchor_change_pJ(res0, dr_ff, res_vols[None, :], T_K, xp=np)))
                dm_tot = dm_tot + np.sum(dr_ff, axis=1)
                planes = (px, py, pz)
                for k, f_idx in enumerate(res_idx):
                    dim_f, end_f = divmod(f_idx, 2)
                    expected_dr = -planes[dim_f][:, 0] if end_f == 0 else planes[dim_f][:, -1]
                    assert float(np.max(np.abs(dr_ff[:, k] - expected_dr))) < 1e-13
            assert float(np.max(np.abs(dm_tot + sink_ff - src_ff))) < 1e-13
            assert abs(df_tot + float(np.sum(q_ff)) - float(np.sum(w_ff))) < 1e-12

        # (1b) Buffered Phase 2b face_flux_readout ("axis_totals" & "full_faces") across equal-D,
        # immobile-B, facilitated 16x, and general L=2 cells.binding.rapid_binding@1 + unheld neutral species
        k_mM = np.array([1e-4], dtype=np.float64)
        bp_v1 = cg.BufferedClosureParams(
            is_general=False, is_b4=np.asarray(True),
            lig_idx=np.array([0], dtype=np.int64), bind_idx=np.array([1], dtype=np.int64),
            unheld_idx=np.array([2], dtype=np.int64), k_mM=k_mM, k_on=np.array([1e8]),
            mu_base_prime=np.zeros((1,)), counts=np.zeros((1, 2, 1)), present=np.ones((1, 2), dtype=bool),
            log_beta=np.zeros((1, 2)), comp_l=np.ones((1, 1)), comp_b=np.ones((1, 1)),
            margin_vertices=np.zeros((0, 1)), step_matrix=np.zeros((0, 0)), step_from=np.zeros((0,), dtype=np.int64),
            step_ligand=np.zeros((0,), dtype=np.int64), step_kon=np.zeros((0,)), conservation=np.zeros((2, 0)),
        )
        for d_h, d_b, bc_x in (
            (1e-9, 1e-9, cg.BC_PERIODIC),
            (1.6e-9, 0.0, cg.BC_NEUMANN),
            (1.6e-9, 1e-10, cg.BC_DIRICHLET),
        ):
            shape_b = (4, 3, 2)
            nx_b, ny_b, nz_b = shape_b
            v_b = 1.0
            d_mat = np.array([[d_h, d_h, 0.5 * d_h], [d_b, d_b, 0.5 * d_b], [5e-10, 4e-10, 3e-10]])
            bc_kb = np.array([[bc_x, bc_x], [cg.BC_NEUMANN, cg.BC_NEUMANN], [cg.BC_PERIODIC, cg.BC_PERIODIC]], dtype=np.int64)
            bc_cb = np.ones((3, 3, 2), dtype=np.float64)
            bc_cb[:, 0, 0] = [0.6, 1.1, 1.8]
            bc_cb[:, 0, 1] = [0.3, 0.9, 0.4]
            bc_ub = np.zeros((1, 3, 2))
            bc_fb = np.ones((1, 2, 3, 2))
            for end in (0, 1):
                ub, _, fb, _ = cg.solve_buffered_equilibrium(bc_cb[0:1, 0, end : end + 1], bc_cb[1:2, 0, end : end + 1], bp_v1, xp=np)
                bc_ub[:, 0, end] = ub[:, 0]
                bc_fb[:, :, 0, end] = fb[:, :, 0]
            p_b, _ = _build_neutral_p(shape_b, (1e-5, 1e-5, 1e-5), bc_kb, bc_cb, np.ones((3, 2)), d_mat, 1e-3, [])
            p_b.field_voxel_volume_pL = v_b
            p_b.field_bc_free_u = bc_ub
            p_b.field_bc_forms_mM = bc_fb
            p_b.field_buf_equal_d_xyz = np.array([d_h == d_b, d_h == d_b, d_h == d_b], dtype=bool)
            p_b.field_buf_immobile_binders_xyz = np.array([d_b == 0.0, d_b == 0.0, d_b == 0.0], dtype=bool)
            g_b0 = np.stack([
                0.25 + 0.5 * rng.random((nz_b, ny_b, nx_b)),
                0.8 + 0.4 * rng.random((nz_b, ny_b, nx_b)),
                0.5 + 1.5 * rng.random((nz_b, ny_b, nx_b)),
            ], axis=0) * v_b
            g_b_ref, q_b_ref, _, _, _, _, ok_br = cg.adi_cn_3d_step_buffered(g_b0, p_b, T_K, bp_v1, xp=np)
            g_b_ax, q_b_ax, _, _, _, _, flx_b_ax, ok_ba = cg.adi_cn_3d_step_buffered_readout(
                g_b0, p_b, T_K, bp_v1, face_flux_readout=cg.FACE_FLUX_AXIS_TOTALS, xp=np
            )
            g_b_ff, q_b_ff, _, _, _, _, flx_b_ff, ok_bf = cg.adi_cn_3d_step_buffered_readout(
                g_b0, p_b, T_K, bp_v1, face_flux_readout=cg.FACE_FLUX_FULL_FACES, xp=np
            )
            assert bool(ok_br) and bool(ok_ba) and bool(ok_bf)
            assert np.array_equal(g_b_ref, g_b_ax) and np.array_equal(g_b_ref, g_b_ff)
            assert np.array_equal(q_b_ref, q_b_ff)
            fx_b, fy_b, fz_b = flx_b_ff
            div_b = (
                (fx_b[..., :-1] - fx_b[..., 1:])
                + (fy_b[:, :, :-1, :] - fy_b[:, :, 1:, :])
                + (fz_b[:, :-1, :, :] - fz_b[:, 1:, :, :])
            )
            assert float(np.max(np.abs((g_b_ff - g_b0) - div_b))) < 1e-13
            assert float(np.max(np.abs(flx_b_ax[0] - np.sum(fx_b, axis=(1, 2))))) < 1e-13
            assert float(np.max(np.abs((flx_b_ax[0][:, :-1] - flx_b_ax[0][:, 1:]) - np.sum(g_b_ax - g_b0, axis=(1, 2))))) < 1e-13

        # General L=2 cells.binding.rapid_binding@1 (immobile binder) full_faces divergence check
        ln10 = math.log(10.0)
        net = rb.network(("H", "Mg"), (("ATP", (("ATP", (), 0.0), ("HATP", (("H", 1),), 6.5 * ln10), ("MgATP", (("Mg", 1),), 4.0 * ln10)), 1000.0, (("H", 1e9), ("Mg", 1e8))),))
        _, cl1, cb1 = rb.connected_sets(np.ones((1, 1), dtype=bool), net["counts"])
        bp_gen = bp_v1._replace(
            is_general=True, is_b4=np.asarray(False),
            lig_idx=np.array([0, 1], dtype=np.int64), bind_idx=np.array([2], dtype=np.int64),
            unheld_idx=np.zeros((0,), dtype=np.int64), counts=net["counts"], present=net["present"],
            log_beta=net["log_beta"], comp_l=cl1[:, :, 0], comp_b=cb1[:, :, 0],
            margin_vertices=net["margin_vertices"], step_matrix=net["step_matrix"],
            step_from=net["step_from"], step_ligand=net["step_ligand"], step_kon=net["step_kon"],
            conservation=net["conservation"],
        )
        bc_kg = np.array([[cg.BC_DIRICHLET, cg.BC_NEUMANN], [cg.BC_NEUMANN, cg.BC_NEUMANN], [cg.BC_NEUMANN, cg.BC_NEUMANN]], dtype=np.int64)
        bc_cg = np.ones((3, 3, 2))
        bc_cg[:, 0, 0] = [0.7, 1.0, 2.0]
        ub_g, _, fb_g, _ = cg.solve_buffered_equilibrium(bc_cg[:2, 0, 0:1], bc_cg[2:3, 0, 0:1], bp_gen, xp=np)
        bc_ug, bc_fg = np.zeros((2, 3, 2)), np.ones((1, 3, 3, 2))
        bc_ug[:, 0, 0], bc_fg[:, :, 0, 0] = ub_g[:, 0], fb_g[:, :, 0]
        p_bg, _ = _build_neutral_p((4, 1, 1), (1e-5, 1e-5, 1e-5), bc_kg, bc_cg, np.ones((3, 2)), np.array([[1e-9, 0.0, 0.0], [5e-10, 0.0, 0.0], [0.0, 0.0, 0.0]]), 1e-3, [])
        p_bg.field_voxel_volume_pL = 1.0
        p_bg.field_bc_free_u, p_bg.field_bc_forms_mM = bc_ug, bc_fg
        p_bg.field_buf_equal_d_xyz = np.array([False, True, True], dtype=bool)
        p_bg.field_buf_immobile_binders_xyz = np.array([True, True, True], dtype=bool)
        g_g0 = np.array([[[[0.6, 1.0, 0.8, 1.2]]], [[[0.9, 1.3, 1.1, 0.7]]], [[[2.0, 1.8, 2.2, 1.9]]]])
        g_g1, _, _, _, _, _, flx_g, ok_gg = cg.adi_cn_3d_step_buffered_readout(
            g_g0, p_bg, T_K, bp_gen, face_flux_readout=cg.FACE_FLUX_FULL_FACES, xp=np
        )
        assert bool(ok_gg) and float(np.max(np.abs((g_g1 - g_g0) - (flx_g[0][..., :-1] - flx_g[0][..., 1:])))) < 1e-13

        # (2a) Independent SciPy BDF FVM reference for 2-face finite-reservoir gradient chamber:
        # temporal O(dt^2) & joint spatial-temporal O(dx^2 + dt^2) 2nd-order convergence + jax.jit parity
        L_x, D_s, t_end = 8e-5, 2e-10, 0.5
        V_l, V_h = 25.0, 40.0
        C_l0, C_h0 = 4.0, 0.4

        def _fvm_bdf_ref(nx_r, ny_r=2):
            dx_r = L_x / nx_r
            v_r = cg.PL_PER_M3 * dx_r * (1e-5) * (1e-5)
            xs_r = (np.arange(nx_r) + 0.5) * dx_r
            c_init = 1.5 + 1.0 * np.cos(math.pi * xs_r / L_x)
            y0 = np.concatenate([c_init * v_r, [C_l0 * V_l, C_h0 * V_h]])
            alpha_r = D_s / (dx_r * dx_r)

            def _rhs(_t, y):
                n_v = y[:nx_r]
                n_l, n_h = y[nx_r], y[nx_r + 1]
                cl, ch = n_l / V_l, n_h / V_h
                j_l = 2.0 * alpha_r * (v_r * cl - n_v[0])
                j_h = 2.0 * alpha_r * (v_r * ch - n_v[-1])
                j_int = alpha_r * (n_v[:-1] - n_v[1:])
                dn = np.zeros(nx_r)
                dn[0] = j_l - j_int[0]
                dn[1:-1] = j_int[:-1] - j_int[1:]
                dn[-1] = j_int[-1] + j_h
                return np.concatenate([dn, [-ny_r * j_l, -ny_r * j_h]])

            sol = solve_ivp(_rhs, (0.0, t_end), y0, method="BDF", rtol=1e-13, atol=1e-15)
            assert sol.success
            return c_init, v_r, sol.y[:nx_r, -1] / v_r, sol.y[nx_r, -1] / V_l, sol.y[nx_r + 1, -1] / V_h

        # Temporal 2nd-order convergence on fixed grid nx=16 against exact FVM BDF
        c0_16, v_16, c_ref_16, cl_ref_16, ch_ref_16 = _fvm_bdf_ref(16, ny_r=2)
        bc_2f = np.array([[cg.BC_FINITE_RESERVOIR, cg.BC_FINITE_RESERVOIR], [cg.BC_NEUMANN, cg.BC_NEUMANN], [cg.BC_NEUMANN, cg.BC_NEUMANN]], dtype=np.int64)
        bc_rv = np.array([[V_l, V_h], [1.0, 1.0], [1.0, 1.0]])
        t_errs = []
        for n_st in (4, 8, 16):
            dt_r = t_end / n_st
            p_r, _ = _build_neutral_p((16, 2, 1), (L_x / 16, 1e-5, 1e-5), bc_2f, np.ones((1, 3, 2)), bc_rv, np.array([[D_s, 0.0, 0.0]]), dt_r, [0, 1])
            g_r = np.broadcast_to((c0_16 * v_16)[None, None, None, :], (1, 1, 2, 16)).copy()
            g_r0 = g_r.copy()
            r_r0 = np.array([[C_l0 * V_l, C_h0 * V_h]], dtype=np.float64)
            dr_r = np.zeros_like(r_r0)
            q_acc = 0.0
            for _ in range(n_st):
                g_r, dr_r, dq, src, sink, w, _, _, ok_s = cg.adi_cn_3d_step_phase2c(
                    g_r, dr_r, p_r, T_K, has_reservoirs=True, face_flux_readout=cg.FACE_FLUX_NONE, res_ref=r_r0, xp=np
                )
                assert bool(ok_s) and float(dq[0]) >= -1e-18 and float(w[0]) == 0.0 and float(src[0]) == 0.0 and float(sink[0]) == 0.0
                q_acc += float(dq[0])
            r_r = r_r0 + dr_r
            # Energy and mass closure
            df_r = float(np.sum(cg.ideal_dF_endpoints_pJ(g_r0, g_r, v_16, T_K, xp=np))) + float(
                np.sum(cg.ideal_dF_anchor_change_pJ(r_r0, dr_r, np.array([[V_l, V_h]]), T_K, xp=np))
            )
            assert abs(df_r + q_acc) < 1e-12
            assert abs(float(np.sum(g_r - g_r0) + np.sum(dr_r))) < 1e-13
            t_errs.append(
                max(
                    float(np.max(np.abs(g_r[0, 0, 0] / v_16 - c_ref_16))),
                    abs(float(r_r[0, 0]) / V_l - cl_ref_16),
                    abs(float(r_r[0, 1]) / V_h - ch_ref_16),
                )
            )
        assert 3.8 <= t_errs[0] / t_errs[1] <= 4.2 and 3.8 <= t_errs[1] / t_errs[2] <= 4.2

        # Spatial+temporal O(dx^2 + dt^2) convergence vs fine nx=128 BDF reference (smooth BCs at t=0)
        C_l0_sm, C_h0_sm = 2.5, 0.5
        def _c0_smooth(xs_arr):
            return 2.5 - 2.0 * (xs_arr / L_x) + 0.5 * np.sin(math.pi * xs_arr / L_x)

        def _fvm_bdf_smooth(nx_r):
            dx_r = L_x / nx_r
            v_r = cg.PL_PER_M3 * dx_r * 1e-5 * 1e-5
            xs_r = (np.arange(nx_r) + 0.5) * dx_r
            c_init = _c0_smooth(xs_r)
            y0 = np.concatenate([c_init * v_r, [C_l0_sm * V_l, C_h0_sm * V_h]])
            alpha_r = D_s / (dx_r * dx_r)

            def _rhs(_t, y):
                n_v = y[:nx_r]
                cl, ch = y[nx_r] / V_l, y[nx_r + 1] / V_h
                j_l = 2.0 * alpha_r * (v_r * cl - n_v[0])
                j_h = 2.0 * alpha_r * (v_r * ch - n_v[-1])
                j_int = alpha_r * (n_v[:-1] - n_v[1:])
                dn = np.zeros(nx_r)
                dn[0] = j_l - j_int[0]
                dn[1:-1] = j_int[:-1] - j_int[1:]
                dn[-1] = j_int[-1] + j_h
                return np.concatenate([dn, [-2.0 * j_l, -2.0 * j_h]])

            sol = solve_ivp(_rhs, (0.0, t_end), y0, method="BDF", rtol=1e-13, atol=1e-15)
            assert sol.success
            return sol.y[:nx_r, -1] / v_r, sol.y[nx_r, -1] / V_l, sol.y[nx_r + 1, -1] / V_h

        c_fine, cl_fine, ch_fine = _fvm_bdf_smooth(128)
        st_errs = []
        for nx_s, n_st in ((8, 8), (16, 16), (32, 32)):
            dx_s = L_x / nx_s
            v_s = cg.PL_PER_M3 * dx_s * 1e-5 * 1e-5
            xs_s = (np.arange(nx_s) + 0.5) * dx_s
            c0_s = _c0_smooth(xs_s)
            p_s, _ = _build_neutral_p((nx_s, 2, 1), (dx_s, 1e-5, 1e-5), bc_2f, np.ones((1, 3, 2)), bc_rv, np.array([[D_s, 0.0, 0.0]]), t_end / n_st, [0, 1])
            g_s = np.broadcast_to((c0_s * v_s)[None, None, None, :], (1, 1, 2, nx_s)).copy()
            r_s0 = np.array([[C_l0_sm * V_l, C_h0_sm * V_h]], dtype=np.float64)
            dr_s = np.zeros_like(r_s0)
            for _ in range(n_st):
                g_s, dr_s, _, _, _, _, _, _, ok_s = cg.adi_cn_3d_step_phase2c(
                    g_s, dr_s, p_s, T_K, has_reservoirs=True, face_flux_readout=cg.FACE_FLUX_NONE, res_ref=r_s0, xp=np
                )
                assert bool(ok_s)
            r_s = r_s0 + dr_s
            c_fine_avg = c_fine.reshape((nx_s, 128 // nx_s)).mean(axis=1)
            st_errs.append(
                max(
                    float(np.max(np.abs(g_s[0, 0, 0] / v_s - c_fine_avg))),
                    abs(float(r_s[0, 0]) / V_l - cl_fine),
                    abs(float(r_s[0, 1]) / V_h - ch_fine),
                )
            )
        assert 3.7 <= st_errs[0] / st_errs[1] <= 4.3 and 3.7 <= st_errs[1] / st_errs[2] <= 4.3

        # (2b) Exact n=1 analytical exponential relaxation between two equal finite reservoirs
        # d(c_l - c_h)/dt = -alpha * (2 V_vox / V_b) * (c_l - c_h) when c_vox(0) == (c_l0 + c_h0)/2
        v_eq, dx_1 = 50.0, 1e-5
        v_1 = cg.PL_PER_M3 * dx_1**3
        lam_1 = (D_s / (dx_1 * dx_1)) * (2.0 * v_1 / v_eq)
        p_1, _ = _build_neutral_p((1, 1, 1), (dx_1, dx_1, dx_1), bc_2f, np.ones((1, 3, 2)), np.array([[v_eq, v_eq], [1.0, 1.0], [1.0, 1.0]]), np.array([[D_s, 0.0, 0.0]]), 0.01, [0, 1])
        g_1 = np.full((1, 1, 1, 1), 2.2 * v_1)
        r_10 = np.array([[4.0 * v_eq, 0.4 * v_eq]])
        dr_1 = np.zeros_like(r_10)
        for _ in range(20):
            g_1, dr_1, _, _, _, _, _, _, ok_1 = cg.adi_cn_3d_step_phase2c(
                g_1, dr_1, p_1, T_K, has_reservoirs=True, face_flux_readout=cg.FACE_FLUX_NONE, res_ref=r_10, xp=np
            )
            assert bool(ok_1)
        r_1 = r_10 + dr_1
        dc_exact = (4.0 - 0.4) * math.exp(-lam_1 * 0.2)
        assert abs((float(r_1[0, 0] - r_1[0, 1]) / v_eq) - dc_exact) < 1e-7

        # (3) Coupled host-mode moving-cell 2-face gradient chamber (disjoint & overlapping, K_exch=2),
        # round-trip serialization, working_size / max_working_bytes accounting
        for om, readout in (("disjoint_only", "axis_totals"), ("volume_partitioned", "full_faces")):
            raw_c = _fr84_raw(
                grid_shape=(6, 2, 1),
                spacing_m=(1e-5, 1e-5, 1e-5),
                bc_x={"kind": "finite_reservoir", "volume_pL": 40.0, "initial_concentration_mM": {"S": 3.0}},
                bc_y="neumann",
                bc_z="neumann",
                diffusivity=1e-10,
                footprint="trilinear",
                k_exch=2,
                dt=0.01,
                end=0.04,
                init_pos=(2.5e-5, 0.5e-5, 0.5e-5),
                waypoints=[
                    {"time": 0.0, "position_m": [2.5e-5, 0.5e-5, 0.5e-5]},
                    {"time": 0.04, "position_m": [3.3e-5, 0.5e-5, 0.5e-5]},
                ],
                permeability=1e-7,
            )
            raw_c["model"]["operators"][0]["grid"]["boundaries"]["x_high"] = {
                "kind": "finite_reservoir",
                "volume_pL": 60.0,
                "initial_concentration_mM": {"S": 0.4},
            }
            raw_c["model"]["operators"][0]["grid"]["face_flux_readout"] = readout
            if om == "volume_partitioned":
                raw_c["model"]["operators"][0]["overlap_mode"] = om
            spec_c = parse_spec(raw_c)
            # Round-trip to_dict -> parse_spec
            spec_rt = parse_spec(cs.to_dict(spec_c))
            assert cs.to_dict(spec_rt) == cs.to_dict(spec_c)

            m_c = get_model(spec_c.model)
            op_c = m_c.operators[0]
            assert op_c._FACE_FLUX_READOUT == readout and op_c._HAS_FINITE_RESERVOIR is True
            st_c, p_c = m_c.initial_values(spec_c)
            dt_c = float(spec_c.execution.dt)
            times_c = [round(k * dt_c, 10) for k in range(5)]
            ctrls_c = cs.control_values(spec_c, times_c)
            for k in range(4):
                ctrl = m_c.CONTROL_TYPE(*(v[k] for v in ctrls_c))
                st_c, ok_e = op_c.event(st_c, ctrl, p_c, xp=np)
                assert bool(ok_e)
                st_c, ok_h1 = op_c.half_step(st_c, 0.5 * dt_c, ctrl, p_c, xp=np)
                assert bool(ok_h1)
                st_c, ok_h2 = op_c.half_step(st_c, 0.5 * dt_c, ctrl, p_c, xp=np)
                assert bool(ok_h2) and bool(op_c.domain_valid(st_c, p_c, True, xp=np))
                bal_c = m_c.balances(st_c, p_c)
                assert abs(float(bal_c["energy"])) < 1e-12
                assert abs(float(bal_c["field_grid_energy"])) < 1e-12
                assert float(np.max(np.abs(bal_c["field_material"]))) < 1e-13
                assert float(np.max(np.abs(bal_c["field_debit_sync"]))) < 1e-14
                assert float(np.max(np.abs(st_c.field_bc_work_pJ))) == 0.0

        # (3b) Macroscopic (V_b = 1e9 & 1e12 pL) and microscopic (V_b = 1e-6 pL) finite_reservoir
        # cancellation-free increment closure through full-model balances & check_values (< 1e-12 pJ, < 1e-13 fmol)
        for v_ext, dt_ext, d_ext in ((1e9, 0.01, 1e-10), (1e12, 0.01, 1e-10), (1e-6, 1e-4, 1e-15)):
            raw_v = _fr84_raw(
                grid_shape=(4, 2, 1),
                spacing_m=(1e-5, 1e-5, 1e-5),
                bc_x={"kind": "finite_reservoir", "volume_pL": v_ext, "initial_concentration_mM": {"S": 4.0}},
                bc_y="neumann",
                bc_z="neumann",
                diffusivity=d_ext,
                footprint="nearest",
                k_exch=1,
                dt=dt_ext,
                end=round(5 * dt_ext, 10),
                init_pos=(1.5e-5, 0.5e-5, 0.5e-5),
                permeability=1e-7,
            )
            raw_v["model"]["operators"][0]["grid"]["boundaries"]["x_high"] = {
                "kind": "finite_reservoir",
                "volume_pL": v_ext,
                "initial_concentration_mM": {"S": 0.2},
            }
            raw_v["execution"]["jit"] = False
            spec_v = parse_spec(raw_v)
            m_v = get_model(spec_v.model)
            op_v = m_v.operators[0]
            st_v, p_v = m_v.initial_values(spec_v)
            times_v = [round(k * dt_ext, 10) for k in range(6)]
            ctrls_v = cs.control_values(spec_v, times_v)
            rows_v = [st_v]
            for k in range(5):
                ctrl_v = m_v.CONTROL_TYPE(*(v[k] for v in ctrls_v))
                st_v, ok_e = op_v.event(st_v, ctrl_v, p_v, xp=np)
                assert bool(ok_e)
                st_v, ok_h1 = op_v.half_step(st_v, 0.5 * dt_ext, ctrl_v, p_v, xp=np)
                assert bool(ok_h1)
                st_v, ok_h2 = op_v.half_step(st_v, 0.5 * dt_ext, ctrl_v, p_v, xp=np)
                assert bool(ok_h2) and bool(op_v.domain_valid(st_v, p_v, True, xp=np))
                rows_v.append(st_v)
                bal_v = m_v.balances(st_v, p_v)
                assert abs(float(bal_v["field_grid_energy"])) < 1e-12
                assert abs(float(bal_v["energy"])) < 1e-12
                assert float(np.max(np.abs(bal_v["field_material"]))) < 1e-13
                assert float(np.max(np.abs(st_v.field_bc_work_pJ))) == 0.0
            hist_v = m_v.STATE_TYPE(*(np.stack([np.asarray(r[i]) for r in rows_v], axis=0) for i in range(len(st_v))))
            m_v.check_values(hist_v, spec_v)
            assert np.all(st_v.field_reservoir_amount_increment_fmol[:, 0] < 0.0)
            assert np.all(st_v.field_reservoir_amount_increment_fmol[:, 1] > 0.0)

        # (3c) Deep (> 500x) small-reservoir depletion regression (verifies BE Schur recon_res_ok
        # does not false-fail once n_res / n_ref < 1/128, closing mass < 1e-13 and energy < 1e-12)
        raw_dep = _fr84_raw(
            grid_shape=(2, 1, 1),
            spacing_m=(1e-5, 1e-5, 1e-5),
            bc_x={"kind": "finite_reservoir", "volume_pL": 0.01, "initial_concentration_mM": {"S": 10.0}},
            bc_y="neumann",
            bc_z="neumann",
            diffusivity=2e-10,
            footprint="nearest",
            k_exch=1,
            dt=0.1,
            end=3.0,
            init_pos=(0.5e-5, 0.5e-5, 0.5e-5),
            permeability=0.0,
        )
        raw_dep["model"]["operators"][0]["species"][0]["initial"]["concentration_mM"] = 1e-10
        raw_dep["model"]["extracellular"][0]["initial_amount_fmol"]["S"] = 1e-10
        raw_dep["model"]["operators"][0]["grid"]["boundaries"]["x_high"] = {
            "kind": "finite_reservoir",
            "volume_pL": 1e4,
            "initial_concentration_mM": {"S": 1e-10},
        }
        raw_dep["execution"]["jit"] = False
        spec_dep = parse_spec(raw_dep)
        m_dep = get_model(spec_dep.model)
        op_dep = m_dep.operators[0]
        st_dep, p_dep = m_dep.initial_values(spec_dep)
        times_dep = [round(k * 0.1, 10) for k in range(31)]
        ctrls_dep = cs.control_values(spec_dep, times_dep)
        rows_dep = [st_dep]
        for k in range(30):
            ctrl_dep = m_dep.CONTROL_TYPE(*(v[k] for v in ctrls_dep))
            st_dep, ok_e = op_dep.event(st_dep, ctrl_dep, p_dep, xp=np)
            assert bool(ok_e)
            st_dep, ok_h1 = op_dep.half_step(st_dep, 0.05, ctrl_dep, p_dep, xp=np)
            assert bool(ok_h1)
            st_dep, ok_h2 = op_dep.half_step(st_dep, 0.05, ctrl_dep, p_dep, xp=np)
            assert bool(ok_h2) and bool(op_dep.domain_valid(st_dep, p_dep, True, xp=np))
            rows_dep.append(st_dep)
            bal_dep = m_dep.balances(st_dep, p_dep)
            assert abs(float(bal_dep["field_grid_energy"])) < 1e-12
            assert abs(float(bal_dep["energy"])) < 1e-12
            assert float(np.max(np.abs(bal_dep["field_material"]))) < 1e-13
        hist_dep = m_dep.STATE_TYPE(*(np.stack([np.asarray(r[i]) for r in rows_dep], axis=0) for i in range(len(st_dep))))
        m_dep.check_values(hist_dep, spec_dep)
        depletion_ratio = float(p_dep.field_reservoir_initial_amount_fmol[0, 0] / st_dep.field_reservoir_amount_fmol[0, 0])
        assert depletion_ratio > 500.0

        # working_size / row_bytes check: full_faces accounts for all 3 face grids (3x larger than none)
        r_ws_none = _fr84_raw(grid_shape=(16, 16, 8), spacing_m=(1e-5, 1e-5, 1e-5), init_pos=(5e-5, 5e-5, 2e-5))
        r_ws_ax = copy.deepcopy(r_ws_none)
        r_ws_ax["model"]["operators"][0]["grid"]["face_flux_readout"] = "axis_totals"
        r_ws_ff = copy.deepcopy(r_ws_none)
        r_ws_ff["model"]["operators"][0]["grid"]["face_flux_readout"] = "full_faces"
        r_ws_res = copy.deepcopy(r_ws_none)
        r_ws_res["model"]["operators"][0]["grid"]["boundaries"]["x_low"] = {
            "kind": "finite_reservoir",
            "volume_pL": 100.0,
            "initial_concentration_mM": {"S": 2.0},
        }
        r_ws_res["model"]["operators"][0]["grid"]["boundaries"]["x_high"] = {
            "kind": "finite_reservoir",
            "volume_pL": 100.0,
            "initial_concentration_mM": {"S": 1.0},
        }
        s_none, s_ax, s_ff, s_res = (
            parse_spec(r_ws_none),
            parse_spec(r_ws_ax),
            parse_spec(r_ws_ff),
            parse_spec(r_ws_res),
        )
        ws_none = get_model(s_none.model).working_size(s_none)
        ws_ax = get_model(s_ax.model).working_size(s_ax)
        ws_ff = get_model(s_ff.model).working_size(s_ff)
        ws_res = get_model(s_res.model).working_size(s_res)
        assert ws_ax - ws_none == (17 + 17 + 9)
        assert ws_ff - ws_none == (8 * 16 * 17 + 8 * 17 * 16 + 9 * 16 * 16)
        assert ws_res - ws_none == 2 * 1 * 2  # amount_fmol + amount_increment_fmol for 2 reservoirs
        assert row_bytes(s_ff, 10) > 2 * row_bytes(s_ax, 10)

        # (4) Exhaustive Phase 2c fail-closed refusals
        # (4a) Invalid face_flux_readout
        for bad_ro in ("bad_mode", 123, True):
            r_bad = _fr84_raw()
            r_bad["model"]["operators"][0]["grid"]["face_flux_readout"] = bad_ro
            with pytest.raises(ConfigError, match=cfe.INVALID_GRID):
                parse_spec(r_bad)

        # (4b) periodic paired with finite_reservoir on opposite face
        r_per = _fr84_raw(bc_x="periodic")
        r_per["model"]["operators"][0]["grid"]["boundaries"]["x_high"] = {
            "kind": "finite_reservoir", "volume_pL": 10.0, "initial_concentration_mM": {"S": 1.0}
        }
        with pytest.raises(ConfigError, match=cfe.INVALID_GRID):
            parse_spec(r_per)

        # (4c) Bad volume_pL or initial_concentration_mM
        for bad_res in (
            {"kind": "finite_reservoir", "volume_pL": 0.0, "initial_concentration_mM": {"S": 1.0}},
            {"kind": "finite_reservoir", "volume_pL": -5.0, "initial_concentration_mM": {"S": 1.0}},
            {"kind": "finite_reservoir", "volume_pL": float("inf"), "initial_concentration_mM": {"S": 1.0}},
            {"kind": "finite_reservoir", "volume_pL": True, "initial_concentration_mM": {"S": 1.0}},
            {"kind": "finite_reservoir", "volume_pL": 10.0, "initial_concentration_mM": {}},
            {"kind": "finite_reservoir", "volume_pL": 10.0, "initial_concentration_mM": {"S": 1.0, "X": 1.0}},
            {"kind": "finite_reservoir", "volume_pL": 10.0, "initial_concentration_mM": {"S": 0.0}},
            {"kind": "finite_reservoir", "volume_pL": 10.0, "initial_concentration_mM": {"S": -1.0}},
        ):
            r_br = _fr84_raw(bc_x="neumann")
            r_br["model"]["operators"][0]["grid"]["boundaries"]["x_low"] = bad_res
            with pytest.raises(ConfigError, match=cfe.INVALID_GRID):
                parse_spec(r_br)

        # (4d) Buffered / electrolyte grid with finite_reservoir -> unsupported_finite_reservoir_buffered_phase2c
        r_buf_res = _fr84_phase2b_raw()
        r_buf_res["model"]["operators"][0]["grid"]["boundaries"]["x_low"] = {
            "kind": "finite_reservoir",
            "volume_pL": 50.0,
            "initial_concentration_mM": {"H": 0.5001, "B": 1.0},
        }
        with pytest.raises(ConfigError, match=cfe.UNSUPPORTED_FINITE_RESERVOIR_BUFFERED):
            parse_spec(r_buf_res)

        # (4e) Bind-time combined reservoir convexity CFL breach -> stiff_diffusion_substeps
        r_cfl = _fr84_raw(
            grid_shape=(4, 4, 4),
            spacing_m=(1e-5, 1e-5, 1e-5),
            bc_x="neumann",
            bc_y="neumann",
            bc_z="neumann",
            diffusivity=1e-9,
            k_exch=1,
            dt=0.05,
            end=0.05,
            init_pos=(1.5e-5, 1.5e-5, 1.5e-5),
        )
        r_cfl["model"]["operators"][0]["grid"]["boundaries"]["x_low"] = {
            "kind": "finite_reservoir",
            "volume_pL": 1e-4,  # M_b * V_vox / V_b = 16 / 1e-4 = 1.6e5 -> requires >> 32 substeps!
            "initial_concentration_mM": {"S": 2.0},
        }
        with pytest.raises(ConfigError, match=cfe.STIFF_SUBSTEPS):
            parse_spec(r_cfl)

        # (4f) Direct runtime kernel CFL breach (r_res > 1.0) fails closed with ok == False & 0 warnings
        p_bad, v_bad = _build_neutral_p((4, 2, 1), (1e-5, 1e-5, 1e-5), bc_2f, np.ones((1, 3, 2)), np.array([[50.0, 50.0], [1.0, 1.0], [1.0, 1.0]]), np.array([[1e-10, 0.0, 0.0]]), 0.01, [0, 1])
        p_bad.field_bc_reservoir_volume_pL = np.array([[1e-6, 50.0], [1.0, 1.0], [1.0, 1.0]])  # triggers r_res_l >> 1
        out_bad = cg.adi_cn_3d_step_phase2c(
            np.full((1, 1, 2, 4), v_bad),
            np.zeros((1, 2), dtype=np.float64),
            p_bad,
            T_K,
            has_reservoirs=True,
            face_flux_readout=cg.FACE_FLUX_NONE,
            res_ref=np.array([[1e-6, 50.0]]),
            xp=np,
        )
        assert not bool(out_bad[-1])


def test_continuum_field_exchange_phase2d_increment_grid_precision_equivalence_and_refusals(
    monkeypatch,
):
    """FR-84 Phase 2d Tier-1 certification:
    1. Independent 80-digit Decimal verification of ideal_dF_increment_change_pJ (incl. 1.0 mM
       centered log1p, 55,000 mM at 1 pL & 1e6 pL, n_base=0.0, extreme tails, NumPy & jax.jit)
       and buffered_speciation_change_increment_pJ (v1 monoprotic & cells.binding.rapid_binding@1).
    2. Zero-drift constant 55,000 mM Water 3D ADI-CN diffusion (D=2e-9, neumann/periodic/
       dirichlet/finite_reservoir + full_faces), 1e-10 fmol spike closure, Law A* overlap closure,
       buffered unstaging/diffusion, baseline_concentration_mM=0.0 trace co-solute, grid_amounts_fmol.
    3. Moderate-concentration total vs increment equivalence (<= 1e-14 rel) across Phase 1, 2a
       (trilinear/gaussian_3x3x3, linear_gradient/gaussian_pulse/explicit_array), 2b facilitated,
       and 2c finite_reservoir + full_faces, plus schema round-trip and working_size accounting.
    4. All 8 planted-fault refusals + D148 static-absence / jaxpr identity on total worlds.
    """
    import copy
    import decimal
    import math
    import warnings

    import jax
    import jax.numpy as jnp

    from cells.execution import runner
    from cells.laws import electrochemistry as ec
    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe

    T_K = 310.15

    # ------------------------------------------------------------------
    # (1) Independent 80-digit Decimal kernel certification
    # ------------------------------------------------------------------
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        D = decimal.Decimal
        R_dec = D(str(ec.R))
        RT_dec = R_dec * D(str(T_K)) * D("1e-3")

        def _dec_ideal_df(nb_f, d0_f, d1_f, v_f):
            nb = D.from_float(float(nb_f))
            d0 = D.from_float(float(d0_f))
            d1 = D.from_float(float(d1_f))
            v = D.from_float(float(v_f))
            n0 = nb + d0
            n1 = nb + d1
            return RT_dec * (n1 * ((n1 / v).ln() - 1) - n0 * ((n0 / v).ln() - 1))

        nb_list, d0_list, d1_list, v_list, ref_list = [], [], [], [], []
        for c_base in (1e-4, 1.0, 150.0, 55000.0):
            for v_vox in (1e-3, 1.0, 1e6):
                nb = c_base * v_vox
                for d0_frac in (0.0, 1e-12, -1e-6):
                    d0 = d0_frac * nb
                    for dd_frac in (1e-18, -1e-18, 1e-15, -1e-15, 1e-12, -1e-8, 0.25, -0.5, 100.0):
                        dd = dd_frac * nb
                        d1 = d0 + dd
                        if nb + d0 <= 0.0 or nb + d1 <= 0.0 or d1 <= -nb:
                            continue
                        nb_list.append(nb)
                        d0_list.append(d0)
                        d1_list.append(d1)
                        v_list.append(v_vox)
                        ref_list.append(_dec_ideal_df(nb, d0, d1, v_vox))
        # Also include n_base == 0.0, exact unchanged d1 == d0, and extreme ratio (<2^-40, >2^40)
        extra_cases = [
            (0.0, 1e-20, 1e-18, 1.0),
            (0.0, 1e-20, 1e-5, 1.0),      # ratio = 1e15 > 2^40
            (0.0, 1e-5, 1e-20, 1.0),      # ratio = 1e-15 < 2^-40
            (55000.0, 0.0, 0.0, 1.0),     # unchanged
            (1.0, 1e-12, 1e-12, 1.0),     # unchanged at 1.0 mM
            (1.0, 1e-12, 2e-12, 1.0),     # centered 1.0 mM log1p
            (1.0, 1e-12, 1e-12 - 1e-18, 1.0),  # tiny negative step at 1.0 mM
            (1.0, 0.0, -1e-18, 1.0),      # tiny negative step starting at exact 1.0 mM
            # Lean Finding 3 near-unit split-log controls across 0.5 * V <= base <= 2.0 * V
            (15.0 / 16.0, 1.0 / 16.0, math.nextafter(1.0 / 16.0, math.inf), 1.0),
            (13.0 / 16.0, 3.0 / 16.0, math.nextafter(3.0 / 16.0, -math.inf), 1.0),
            (2.0, -1.0, math.nextafter(-1.0, math.inf), 1.0),
            (173.0 / 128.0, 83.0 / 128.0, math.nextafter(83.0 / 128.0, math.inf), 2.0),
            (173.0 / 512.0, 83.0 / 512.0, math.nextafter(83.0 / 512.0, -math.inf), 0.5),
            *(
                (
                    num / 256.0,
                    1.0 - num / 256.0,
                    math.nextafter(1.0 - num / 256.0, sign * math.inf),
                    1.0,
                )
                for num in (173, 178, 346, 356, 384)
                for sign in (-1, 1)
            ),
        ]
        for nb, d0, d1, v_vox in extra_cases:
            nb_list.append(nb)
            d0_list.append(d0)
            d1_list.append(d1)
            v_list.append(v_vox)
            ref_list.append(_dec_ideal_df(nb, d0, d1, v_vox))

        nb_a = np.asarray(nb_list, dtype=np.float64)
        d0_a = np.asarray(d0_list, dtype=np.float64)
        d1_a = np.asarray(d1_list, dtype=np.float64)
        v_a = np.asarray(v_list, dtype=np.float64)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            df_np = cg.ideal_dF_increment_change_pJ(nb_a, d0_a, d1_a, v_a, T_K, xp=np)
            mag_np = cg.ideal_dF_increment_change_magnitude_pJ(nb_a, d0_a, d1_a, v_a, T_K, xp=np)
            df_jit, mag_jit = jax.jit(
                lambda nb, d0, d1, v: (
                    cg.ideal_dF_increment_change_pJ(nb, d0, d1, v, T_K, xp=jnp),
                    cg.ideal_dF_increment_change_magnitude_pJ(nb, d0, d1, v, T_K, xp=jnp),
                )
            )(jnp.asarray(nb_a), jnp.asarray(d0_a), jnp.asarray(d1_a), jnp.asarray(v_a))
            df_jit = np.asarray(df_jit)
            mag_jit = np.asarray(mag_jit)

        assert np.all(np.isfinite(df_np)) and np.all(np.isfinite(mag_np))
        assert np.all(np.isfinite(df_jit)) and np.all(np.isfinite(mag_jit))
        assert np.all(mag_np >= np.abs(df_np) - 1e-300)
        max_rel_55k = 0.0
        max_rel_all = 0.0
        for i, ref in enumerate(ref_list):
            got = D.from_float(float(df_np[i]))
            got_j = D.from_float(float(df_jit[i]))
            if ref == 0:
                assert df_np[i] == 0.0 and df_jit[i] == 0.0 and mag_np[i] == 0.0
            else:
                rel = float(abs(got - ref) / abs(ref))
                rel_j = float(abs(got_j - ref) / abs(ref))
                max_rel_all = max(max_rel_all, rel, rel_j)
                c_eff = nb_a[i] / v_a[i] if nb_a[i] > 0.0 else 0.0
                if abs(c_eff - 55000.0) < 1.0:
                    max_rel_55k = max(max_rel_55k, rel, rel_j)
                tol = 1e-15 if (abs(c_eff - 1.0) > 0.1 or abs(d1_a[i] - d0_a[i]) <= 1e-4 * v_a[i]) else 2e-15
                assert rel <= tol, f"case {i} (nb={nb_a[i]}, d0={d0_a[i]}, d1={d1_a[i]}, v={v_a[i]}): rel={rel}"
                assert rel_j <= tol, f"jit case {i}: rel={rel_j}"
                assert (df_np[i] > 0.0) == (ref > 0)
                assert (df_jit[i] > 0.0) == (ref > 0)
        assert max_rel_55k <= 1e-15
        assert max_rel_all <= 2e-15

        # Direct _log_conc_increment centered-log exactness, warning-freedom at 1e308 / inactive
        # lanes, and finite reverse-mode jax.grad across all branches (Lean Finding 3).
        nb_log = np.array([173.0 / 256.0, 384.0 / 256.0, 2.0, 1e308, 1.0, 0.0], dtype=np.float64)
        d_log = np.array([83.0 / 256.0, -0.5, -1.0, 0.0, -2.0, 2.0], dtype=np.float64)
        v_log = np.array([1.0, 1.0, 1.0, 1e308, 0.0, 1.0], dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            lc_np = cg._log_conc_increment(nb_log, d_log, v_log, xp=np)
            lc_j, (g_nb, g_d, g_v) = jax.jit(
                lambda b, d, v: (
                    cg._log_conc_increment(b, d, v, xp=jnp),
                    jax.grad(
                        lambda b_, d_, v_: jnp.sum(cg._log_conc_increment(b_, d_, v_, xp=jnp)),
                        argnums=(0, 1, 2),
                    )(b, d, v),
                )
            )(jnp.asarray(nb_log), jnp.asarray(d_log), jnp.asarray(v_log))
        assert np.all(lc_np[:4] == 0.0) and np.all(np.asarray(lc_j)[:4] == 0.0)
        assert np.all(np.isfinite(lc_np)) and np.all(np.isfinite(np.asarray(lc_j)))
        for g_arr in (g_nb, g_d, g_v):
            assert np.all(np.isfinite(np.asarray(g_arr)))
        assert np.allclose(np.asarray(g_d)[:3], [1.0, 1.0, 1.0], rtol=1e-15, atol=0.0)

        # Buffered speciation 80-digit Decimal check (v1 monoprotic & cells.binding.rapid_binding@1)
        from cells.laws.reactions import rapid_binding as rb_law

        c0_buf = 1000.0
        k_d = 1e-4  # mM (pK = 7.0 at c0 = 1000 mM -> K = 1e-4 mM)
        k_dec = D.from_float(k_d)
        ln_k_dec = k_dec.ln()

        def _dec_buf_feq_from_dec(h_tot_d, b_tot_d, v_d):
            H = h_tot_d / v_d
            B = b_tot_d / v_d
            b_coef = k_dec + B - H
            h = (-b_coef + (b_coef * b_coef + 4 * k_dec * H).sqrt()) / 2
            a = B * h / (h + k_dec)
            bf = B * k_dec / (h + k_dec)
            return (
                RT_dec
                * v_d
                * (
                    h * (h.ln() - 1)
                    + a * (a.ln() - 1 + ln_k_dec)
                    + bf * (bf.ln() - 1)
                )
            )

        bp_v1 = cg.BufferedClosureParams(
            is_general=False,
            is_b4=np.asarray(True),
            lig_idx=np.array([0], dtype=np.int64),
            bind_idx=np.array([1], dtype=np.int64),
            unheld_idx=np.zeros((0,), dtype=np.int64),
            k_mM=np.array([k_d], dtype=np.float64),
            k_on=np.array([1e9], dtype=np.float64),
            mu_base_prime=np.zeros((1,), dtype=np.float64),
            counts=np.zeros((1, 2, 1), dtype=np.float64),
            present=np.ones((1, 2), dtype=bool),
            log_beta=np.zeros((1, 2), dtype=np.float64),
            comp_l=np.ones((1, 1), dtype=np.float64),
            comp_b=np.ones((1, 1), dtype=np.float64),
            margin_vertices=np.zeros((0, 1), dtype=np.float64),
            step_matrix=np.zeros((0, 0), dtype=np.float64),
            step_from=np.zeros((0,), dtype=np.int64),
            step_ligand=np.zeros((0,), dtype=np.int64),
            step_kon=np.zeros((0,), dtype=np.float64),
            conservation=np.zeros((2, 0), dtype=np.float64),
        )
        net_rb = rb_law.network(
            ("H",),
            (
                (
                    "B",
                    (("B", (), 0.0), ("BH", (("H", 1),), 7.0 * math.log(10.0))),
                    c0_buf,
                    (("H", 1e9),),
                ),
            ),
        )
        _, cl_rb, cb_rb = rb_law.connected_sets(np.ones((1, 1), dtype=bool), net_rb["counts"])
        bp_rb = cg.BufferedClosureParams(
            is_general=True,
            is_b4=np.asarray(False),
            lig_idx=np.array([0], dtype=np.int64),
            bind_idx=np.array([1], dtype=np.int64),
            unheld_idx=np.zeros((0,), dtype=np.int64),
            k_mM=np.array([k_d], dtype=np.float64),
            k_on=np.array([1e9], dtype=np.float64),
            mu_base_prime=np.zeros((1,), dtype=np.float64),
            counts=net_rb["counts"],
            present=net_rb["present"],
            log_beta=net_rb["log_beta"],
            comp_l=cl_rb[:, :, 0],
            comp_b=cb_rb[:, :, 0],
            margin_vertices=net_rb["margin_vertices"],
            step_matrix=net_rb["step_matrix"],
            step_from=net_rb["step_from"],
            step_ligand=net_rb["step_ligand"],
            step_kon=net_rb["step_kon"],
            conservation=net_rb["conservation"],
        )
        for label_bp, bp in (("v1", bp_v1), ("rb", bp_rb)):
            for v_vox in (1e-3, 1.0, 1e6):
                h_free0 = 1e-4
                b0_c = 20.0
                h0_c = h_free0 + b0_c * h_free0 / (h_free0 + k_d)
                nb_l = np.array([[h0_c * v_vox]], dtype=np.float64)
                nb_b = np.array([[b0_c * v_vox]], dtype=np.float64)
                u0, _, _, ok0 = cg.solve_buffered_equilibrium(nb_l / v_vox, nb_b / v_vox, bp, xp=np)
                assert bool(np.all(ok0))
                v_d = D.from_float(float(v_vox))
                nl0_d = D.from_float(float(nb_l[0, 0]))
                nb0_d = D.from_float(float(nb_b[0, 0]))
                feq0 = _dec_buf_feq_from_dec(nl0_d, nb0_d, v_d)
                for frac in (1e-15, -1e-15, 1e-20, 1e-8, -1e-4):
                    dn_l = np.array([[frac * nb_l[0, 0]]], dtype=np.float64)
                    dn_b = np.array([[0.5 * frac * nb_b[0, 0]]], dtype=np.float64)
                    u1, _, _, ok1 = cg.solve_buffered_equilibrium(
                        (nb_l + dn_l) / v_vox, (nb_b + dn_b) / v_vox, bp, xp=np
                    )
                    assert bool(np.all(ok1))
                    df_id = float(
                        cg.ideal_dF_increment_change_pJ(
                            nb_l[0, 0], 0.0, dn_l[0, 0], v_vox, T_K, xp=np
                        )
                        + cg.ideal_dF_increment_change_pJ(
                            nb_b[0, 0], 0.0, dn_b[0, 0], v_vox, T_K, xp=np
                        )
                    )
                    d_sc_arr, ok_sc_arr = cg.buffered_speciation_change_increment_pJ(
                        u0, u1, nb_l, dn_l, nb_b, dn_b, v_vox, T_K, bp, xp=np
                    )
                    assert bool(ok_sc_arr[0])
                    d_sc = float(d_sc_arr[0])
                    feq1 = _dec_buf_feq_from_dec(
                        nl0_d + D.from_float(float(dn_l[0, 0])),
                        nb0_d + D.from_float(float(dn_b[0, 0])),
                        v_d,
                    )
                    ref_exact = feq1 - feq0
                    got_exact = D.from_float(df_id + d_sc)
                    rel = float(abs(got_exact - ref_exact) / abs(ref_exact))
                    assert rel <= 1e-14, f"bp={label_bp} v={v_vox} frac={frac}: rel={rel}"

    # ------------------------------------------------------------------
    # (2) Zero-drift 55,000 mM Water 3D ADI-CN + 1e-10 fmol spike + Law A* + buffered
    # ------------------------------------------------------------------
    def _make_inc_p(
        shape,
        spacing,
        bc_codes,
        c_base_arr,
        dir_inc,
        res_vol,
        res_base_inc,
        diff_m2_s,
        dt_exch,
        res_slots=None,
    ):
        nx, ny, nz = shape
        dx, dy, dz = spacing
        v_vox = cg.PL_PER_M3 * dx * dy * dz
        n_base = c_base_arr * v_vox
        s_g = len(c_base_arr)
        taus = (0.5 * dt_exch, 0.5 * dt_exch, dt_exch)
        m_faces = (ny * nz, nx * nz, nx * ny)
        rfacs = [
            cg.precompute_adi_axis_reservoir(
                shape[d],
                int(bc_codes[d, 0]),
                int(bc_codes[d, 1]),
                diff_m2_s[:, d],
                spacing[d],
                taus[d],
                m_faces[d],
                v_vox,
                float(res_vol[d, 0]),
                float(res_vol[d, 1]),
            )
            for d in range(3)
        ]
        rx, ry, rz = rfacs
        bc_dir_mM = c_base_arr[:, None, None] + dir_inc / v_vox
        ns = {
            "field_voxel_volume_pL": float(v_vox),
            "field_substeps_xyz": np.array(
                [rx.axis.substeps, ry.axis.substeps, rz.axis.substeps], dtype=np.int64
            ),
            "field_r_xyz": np.stack([rx.axis.r_int, ry.axis.r_int, rz.axis.r_int], axis=1),
            "field_bc_kind": bc_codes,
            "field_bc_dirichlet_mM": bc_dir_mM,
            "field_baseline_amount_fmol": n_base,
            "field_bc_dirichlet_increment_fmol": dir_inc,
            "field_bc_reservoir_base_increment_fmol": res_base_inc,
            "field_bc_reservoir_volume_pL": res_vol,
            "field_reservoir_face_indices": np.asarray(
                [] if res_slots is None else res_slots, dtype=np.int64
            ),
        }
        if res_slots:
            ns["field_reservoir_initial_amount_fmol"] = np.array(
                [
                    [
                        (c_base_arr[s] + res_base_inc[s, sl // 2, sl % 2] / v_vox)
                        * res_vol[sl // 2, sl % 2]
                        for sl in res_slots
                    ]
                    for s in range(s_g)
                ],
                dtype=np.float64,
            )
        for tag, rf in (("x", rx), ("y", ry), ("z", rz)):
            ax = rf.axis
            ns[f"field_thomas_{tag}_cp"] = ax.cp
            ns[f"field_thomas_{tag}_inv_d"] = ax.inv_d
            ns[f"field_thomas_{tag}_sm_z"] = ax.sm_z
            ns[f"field_thomas_{tag}_sm_v0"] = ax.sm_v0
            ns[f"field_thomas_{tag}_sm_vn"] = ax.sm_vn
            ns[f"field_thomas_{tag}_sm_inv_denom"] = ax.sm_inv_denom
            ns[f"field_thomas_{tag}_sub_neg"] = ax.sub_neg
            ns[f"field_res_{tag}_z_low"] = rf.res_z_low
            ns[f"field_res_{tag}_z_high"] = rf.res_z_high
            ns[f"field_res_{tag}_inv_s00"] = rf.inv_s00
            ns[f"field_res_{tag}_inv_s01"] = rf.inv_s01
            ns[f"field_res_{tag}_inv_s10"] = rf.inv_s10
            ns[f"field_res_{tag}_inv_s11"] = rf.inv_s11
        return SimpleNamespace(**ns), v_vox, n_base

    for v_scale, dx_m in ((1.0, 1e-5), (1e6, 1e-3)):
        shape = (4, 3, 2)
        spacing = (dx_m, dx_m, dx_m)
        dt_ex = 1e-4 if v_scale == 1.0 else 1.0
        for bc_kind, bc_x in (
            ("neumann", (cg.BC_NEUMANN, cg.BC_NEUMANN)),
            ("periodic", (cg.BC_PERIODIC, cg.BC_PERIODIC)),
            ("dirichlet", (cg.BC_DIRICHLET, cg.BC_DIRICHLET)),
            ("finite_reservoir", (cg.BC_FINITE_RESERVOIR, cg.BC_FINITE_RESERVOIR)),
        ):
            bc_codes = np.array(
                [list(bc_x), [cg.BC_PERIODIC, cg.BC_PERIODIC], [cg.BC_NEUMANN, cg.BC_NEUMANN]],
                dtype=np.int64,
            )
            has_r = bc_kind == "finite_reservoir"
            res_vol = np.full((3, 2), 1e9 * v_scale, dtype=np.float64)
            p_w, v_w, nb_w = _make_inc_p(
                shape,
                spacing,
                bc_codes,
                np.array([55000.0]),
                np.zeros((1, 3, 2)),
                res_vol,
                np.zeros((1, 3, 2)),
                np.array([[2e-9, 2e-9, 2e-9]]),
                dt_ex,
                res_slots=[0, 1] if has_r else None,
            )
            d0 = np.zeros((1, 2, 3, 4), dtype=np.float64)
            res_d0 = np.zeros((1, 2), dtype=np.float64) if has_r else np.zeros((1, 0), dtype=np.float64)
            res_ref = p_w.field_reservoir_initial_amount_fmol if has_r else None
            d1, r1, q_d, bs, bsn, w_b, _, (fx_t, fy_t, fz_t), ok = cg.adi_cn_3d_step_phase2c_increment(
                d0,
                res_d0,
                p_w,
                T_K,
                has_reservoirs=has_r,
                face_flux_readout=cg.FACE_FLUX_FULL_FACES,
                res_ref=res_ref,
                xp=np,
            )
            assert bool(ok)
            assert float(np.max(np.abs(d1))) == 0.0
            assert float(q_d[0]) == 0.0 and float(w_b[0]) == 0.0
            assert float(np.max(np.abs(fx_t))) == 0.0 and float(np.max(np.abs(fy_t))) == 0.0

            # 1e-10 fmol local spike closure on 55,000 mM Water
            d_sp = np.zeros((1, 2, 3, 4), dtype=np.float64)
            d_sp[0, 0, 1, 1] = 1e-10
            d2, r2, q2, bs2, bsn2, w2, _, (fx2, fy2, fz2), ok2 = cg.adi_cn_3d_step_phase2c_increment(
                d_sp,
                res_d0,
                p_w,
                T_K,
                has_reservoirs=has_r,
                face_flux_readout=cg.FACE_FLUX_FULL_FACES,
                res_ref=res_ref,
                xp=np,
            )
            assert bool(ok2)
            df_grid = float(
                np.sum(cg.ideal_dF_increment_change_pJ(nb_w[:, None, None, None], d_sp, d2, v_w, T_K, xp=np))
            )
            df_res = 0.0
            m_res = 0.0
            if has_r:
                for idx_r, sl in enumerate((0, 1)):
                    df_res += float(
                        cg.ideal_dF_increment_change_pJ(
                            res_ref[0, idx_r], 0.0, r2[0, idx_r], res_vol[sl // 2, sl % 2], T_K, xp=np
                        )
                    )
                m_res = float(np.sum(r2))
            e_res = abs(df_grid + df_res + float(q2[0]) - float(w2[0]))
            m_err = abs(float(np.sum(d2 - d_sp)) + m_res + float(bsn2[0]) - float(bs2[0]))
            div = (
                (fx2[..., :-1] - fx2[..., 1:])
                + (fy2[:, :, :-1, :] - fy2[:, :, 1:, :])
                + (fz2[:, :-1, :, :] - fz2[:, 1:, :, :])
            )
            div_err = float(np.max(np.abs((d2 - d_sp) - div)))
            assert e_res <= 1e-22, f"{bc_kind} v={v_scale}: e_res={e_res}"
            assert m_err <= 1e-24 and div_err <= 1e-24

    # Law A* overlap closure on 55,000 mM Water (V_vox = 1 pL and 1e6 pL)
    for v_w in (1.0, 1e6):
        nb_w = np.array([55000.0 * v_w], dtype=np.float64)
        d_g = np.zeros((1, 2, 3, 4), dtype=np.float64)
        d_g[0, 0, 1, 1] = 2e-10
        idx_st = np.array([[0, 1, 4, 5, 12, 13, 16, 17], [1, 2, 5, 6, 13, 14, 17, 18]], dtype=np.int64)
        w_st = np.full((2, 8), 0.125, dtype=np.float64)
        sig = np.array([0.806452, 0.806452], dtype=np.float64)
        n_in, _ = cg.sample_ports_partitioned_increment(d_g, nb_w, idx_st, w_st, sig, xp=np)
        ds = np.array([[1e-10, -1e-10]], dtype=np.float64)
        d_new, q_st, df_st, _, slot_d, ok_u = cg.unstage_ports_overlapping_increment(
            d_g, nb_w, idx_st, w_st, sig, n_in, ds, v_w, T_K, xp=np
        )
        assert bool(ok_u)
        df_g = float(np.sum(cg.ideal_dF_increment_change_pJ(nb_w[:, None, None, None], d_g, d_new, v_w, T_K, xp=np)))
        e_ov = abs(df_g + float(np.sum(df_st)) + float(np.sum(q_st)))
        assert e_ov <= 1e-22, f"Law A* v={v_w}: e_ov={e_ov}"
        assert abs(float(np.sum(d_new - d_g)) + float(np.sum(slot_d))) <= 1e-25

    # Regression checks for n==1 mixed-BC n_base=0.0, unmasked inactive branches, and deep-uptake FMA parity
    bc_n1_dir = np.array(
        [[cg.BC_NEUMANN, cg.BC_NEUMANN], [cg.BC_NEUMANN, cg.BC_NEUMANN], [cg.BC_DIRICHLET, cg.BC_NEUMANN]],
        dtype=np.int64,
    )
    dir_inc_n1 = np.zeros((1, 3, 2), dtype=np.float64)
    dir_inc_n1[0, 2, 0] = 2.5
    p_n1_dir, v_n1, nb_n1 = _make_inc_p(
        (4, 2, 1),
        (1e-5, 1e-5, 1e-5),
        bc_n1_dir,
        np.array([0.0]),
        dir_inc_n1,
        np.ones((3, 2), dtype=np.float64),
        np.zeros((1, 3, 2), dtype=np.float64),
        np.array([[1e-10, 1e-10, 1e-10]]),
        1e-3,
    )
    d0_n1 = np.full((1, 1, 2, 4), 1.0, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        d1_n1, q_n1, _, _, wb_n1, _, ok_n1 = cg.adi_cn_3d_step_increment(d0_n1, p_n1_dir, T_K, xp=np)
    assert bool(ok_n1) and np.isfinite(float(q_n1[0])) and float(q_n1[0]) > 0.0
    df_n1 = float(
        np.sum(cg.ideal_dF_increment_change_pJ(nb_n1[:, None, None, None], d0_n1, d1_n1, v_n1, T_K, xp=np))
    )
    assert abs(df_n1 - float(wb_n1[0]) + float(q_n1[0])) < 1e-13
    # Compiled JAX verification of the n==1 Dirichlet+Neumann substep with n_base=0.0
    ax_n1 = cg.precompute_adi_axis(1, cg.BC_DIRICHLET, cg.BC_NEUMANN, np.array([1e-10]), 1e-5, 1e-3)
    z1_j = jnp.zeros((1,), dtype=jnp.float64)
    o1_j = jnp.ones((1,), dtype=jnp.float64)
    d_n1_1d = np.full((1, 2, 4, 1), 1.0, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        sub_np = cg._diffusion_1d_cn_substep_increment(
            d_n1_1d, np.zeros((1,)), np.ones((1,)), np.zeros((1,)), np.zeros((1,)),
            np.ones((1,)), np.zeros((1,)), np.zeros((1,)), 1.0, 1.0,
            ax_n1.r_int, cg.BC_DIRICHLET, cg.BC_NEUMANN,
            np.array([2.5]), np.zeros((1,)), np.array([2.5]), np.zeros((1,)),
            ax_n1.cp, ax_n1.inv_d, ax_n1.sm_z, ax_n1.sm_v0, ax_n1.sm_vn,
            ax_n1.sm_inv_denom, ax_n1.sub_neg, np.zeros((1, 1)), np.zeros((1, 1)),
            np.zeros((1,)), np.zeros((1,)), np.zeros((1,)), np.zeros((1,)),
            1.0, T_K, has_reservoirs=False, face_flux_readout=cg.FACE_FLUX_NONE, xp=np,
        )
    sub_j = jax.jit(
        lambda d_in: cg._diffusion_1d_cn_substep_increment(
            d_in, z1_j, o1_j, z1_j, z1_j, o1_j, z1_j, z1_j, 1.0, 1.0,
            jnp.asarray(ax_n1.r_int, dtype=jnp.float64), cg.BC_DIRICHLET, cg.BC_NEUMANN,
            jnp.array([2.5], dtype=jnp.float64), z1_j, jnp.array([2.5], dtype=jnp.float64), z1_j,
            jnp.asarray(ax_n1.cp, dtype=jnp.float64), jnp.asarray(ax_n1.inv_d, dtype=jnp.float64),
            jnp.asarray(ax_n1.sm_z, dtype=jnp.float64), jnp.asarray(ax_n1.sm_v0, dtype=jnp.float64),
            jnp.asarray(ax_n1.sm_vn, dtype=jnp.float64), jnp.asarray(ax_n1.sm_inv_denom, dtype=jnp.float64),
            jnp.asarray(ax_n1.sub_neg, dtype=jnp.float64), jnp.zeros((1, 1), dtype=jnp.float64),
            jnp.zeros((1, 1), dtype=jnp.float64), z1_j, z1_j, z1_j, z1_j,
            1.0, T_K, has_reservoirs=False, face_flux_readout=cg.FACE_FLUX_NONE, xp=jnp,
        )
    )(jnp.asarray(d_n1_1d, dtype=jnp.float64))
    assert bool(sub_np[-1]) and bool(sub_j[-1])
    assert np.isfinite(float(sub_j[3][0])) and abs(float(sub_j[3][0]) - float(sub_np[3][0])) <= 1e-14
    assert np.array_equal(np.asarray(sub_j[0]), sub_np[0])

    bc_n1_res = np.array(
        [[cg.BC_NEUMANN, cg.BC_NEUMANN], [cg.BC_NEUMANN, cg.BC_NEUMANN], [cg.BC_FINITE_RESERVOIR, cg.BC_NEUMANN]],
        dtype=np.int64,
    )
    res_vol_n1 = np.full((3, 2), 100.0, dtype=np.float64)
    p_n1_res, _, _ = _make_inc_p(
        (4, 2, 1),
        (1e-5, 1e-5, 1e-5),
        bc_n1_res,
        np.array([0.0]),
        np.zeros((1, 3, 2), dtype=np.float64),
        res_vol_n1,
        dir_inc_n1,
        np.array([[1e-10, 1e-10, 1e-10]]),
        1e-3,
        res_slots=[4],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _, _, q_n1r, _, _, _, _, _, ok_n1r = cg.adi_cn_3d_step_phase2c_increment(
            d0_n1,
            np.zeros((1, 1), dtype=np.float64),
            p_n1_res,
            T_K,
            has_reservoirs=True,
            face_flux_readout=cg.FACE_FLUX_NONE,
            res_ref=p_n1_res.field_reservoir_initial_amount_fmol,
            xp=np,
        )
    assert bool(ok_n1r) and np.isfinite(float(q_n1r[0])) and float(q_n1r[0]) > 0.0

    # Single compiled forward jax.jit covering inactive-branch masking (gradient secretion,
    # gradient uptake, padding w==0) AND deep 1-voxel uptake exact q_stencil==0.0 FMA parity
    # (reverse-mode jax.grad finiteness is checked in Tier-3 test_secreted_species_runs.py)
    @jax.jit
    def _unstage_fwd_k2(dg, nb_v, ix_v, wt_v, sg_v, nin_v, ds_v):
        out = cg.unstage_ports_overlapping_increment(
            dg, nb_v, ix_v, wt_v, sg_v, nin_v, ds_v, 1.0, T_K, xp=jnp
        )
        return out[1], out[-1]

    nb_b2 = np.array([5.0], dtype=np.float64)
    idx_b2 = np.array([[0, 1]], dtype=np.int64)
    sig_b2 = np.array([1.0], dtype=np.float64)
    for d_vals, w_vals, ds_val in (
        ([0.0, 4.0], [0.5, 0.5], -0.5),  # gradient secretion (q_pre_up inactive)
        ([0.0, 4.0], [0.5, 0.5], 0.5),   # gradient uptake (term_sec_huge* inactive)
        ([0.0, 0.0], [0.0, 1.0], 2.0),   # inactive padding slot w==0 (n1_phi_port)
    ):
        dg_b2 = np.array([[[d_vals]]], dtype=np.float64)
        w_b2 = np.array([w_vals], dtype=np.float64)
        nin_b2, _ = cg.sample_ports_partitioned_increment(dg_b2, nb_b2, idx_b2, w_b2, sig_b2, xp=np)
        ds_b2 = np.array([[ds_val]], dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            _, q_np_b2, _, _, _, ok_np_b2 = cg.unstage_ports_overlapping_increment(
                dg_b2, nb_b2, idx_b2, w_b2, sig_b2, nin_b2, ds_b2, 1.0, T_K, xp=np
            )
        q_j_b2, ok_j_b2 = _unstage_fwd_k2(
            jnp.asarray(dg_b2, dtype=jnp.float64),
            jnp.asarray(nb_b2, dtype=jnp.float64),
            jnp.asarray(idx_b2, dtype=jnp.int64),
            jnp.asarray(w_b2, dtype=jnp.float64),
            jnp.asarray(sig_b2, dtype=jnp.float64),
            jnp.asarray(nin_b2, dtype=jnp.float64),
            jnp.asarray(ds_b2, dtype=jnp.float64),
        )
        assert bool(ok_np_b2) and bool(ok_j_b2)
        assert np.isfinite(float(q_np_b2[0])) and np.isfinite(float(q_j_b2[0]))
        assert abs(float(q_j_b2[0]) - float(q_np_b2[0])) <= 1e-14

    # Mixed 55,000 mM Water + 0.0-baseline trace gradient secretion (zero warnings)
    nb_mix = np.array([55000.0, 0.0], dtype=np.float64)
    dg_mix = np.array([[[[0.0, 0.0]]], [[[0.5, 2.5]]]], dtype=np.float64)
    w_mix = np.array([[0.5, 0.5]], dtype=np.float64)
    nin_mix, _ = cg.sample_ports_partitioned_increment(dg_mix, nb_mix, idx_b2, w_mix, sig_b2, xp=np)
    ds_mix = np.array([[-1e-10], [-0.5]], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _, q_mix, _, _, _, ok_mix = cg.unstage_ports_overlapping_increment(
            dg_mix, nb_mix, idx_b2, w_mix, sig_b2, nin_mix, ds_mix, 1.0, T_K, xp=np
        )
    assert bool(ok_mix) and np.isfinite(float(q_mix[0]))

    # Deep 1-voxel uptake (reusing _unstage_fwd_k2 via [1.0, 0.0] weights — zero recompile):
    # exact q_stencil == 0.0 parity between NumPy and compiled JAX
    wt_deep = np.array([[1.0, 0.0]], dtype=np.float64)
    for nb_val, n0_val, k_ulp in (
        (0.0, 3.0, 1),
        (0.0, 1.3, 1),
        (0.0, 7.0, 3),
        (1.0, 3.0, 1),
        (55000.0, 55000.0, 1),
    ):
        d0_v = n0_val - nb_val
        ds_v = n0_val - k_ulp * np.spacing(n0_val)
        dg_1 = np.full((1, 1, 1, 2), d0_v, dtype=np.float64)
        nb_1 = np.array([nb_val], dtype=np.float64)
        nin_1 = np.array([[n0_val]], dtype=np.float64)
        ds_1 = np.array([[ds_v]], dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            _, q_np_1, _, _, _, ok_np_1 = cg.unstage_ports_overlapping_increment(
                dg_1, nb_1, idx_b2, wt_deep, sig_b2, nin_1, ds_1, 1.0, T_K, xp=np
            )
        q_j_1, ok_j_1 = _unstage_fwd_k2(
            jnp.asarray(dg_1, dtype=jnp.float64),
            jnp.asarray(nb_1, dtype=jnp.float64),
            jnp.asarray(idx_b2, dtype=jnp.int64),
            jnp.asarray(wt_deep, dtype=jnp.float64),
            jnp.asarray(sig_b2, dtype=jnp.float64),
            jnp.asarray(nin_1, dtype=jnp.float64),
            jnp.asarray(ds_1, dtype=jnp.float64),
        )
        assert bool(ok_np_1) and bool(ok_j_1)
        assert float(q_np_1[0]) == 0.0 and float(q_j_1[0]) == 0.0

    # ------------------------------------------------------------------
    # (3) Moderate-concentration total vs increment equivalence & round-trip & sizing
    # ------------------------------------------------------------------
    def _run_host_steps(raw, n_steps, port_uptake_frac=0.0):
        """Pure-NumPy host rollout of the continuum operator (event + half_step + optional
        synthetic port transfer + half_step), zero inner XLA compilation (fast Tier 1)."""
        r_loc = copy.deepcopy(raw)
        r_loc["execution"]["jit"] = False
        spec = parse_spec(r_loc)
        model = get_model(spec.model)
        op = model.operators[0]
        st, p = model.initial_values(spec)
        dt = float(spec.execution.dt)
        times = [round(k * dt, 10) for k in range(n_steps + 1)]
        ctrls = control_values(spec, times)
        sp_rows = np.asarray(p.field_species_rows, dtype=np.int64)
        port_slots = np.asarray(p.field_port_outside_slots, dtype=np.int64)
        for k in range(n_steps):
            ctrl = model.CONTROL_TYPE(*(v[k] for v in ctrls))
            st, ok = op.event(st, ctrl, p, xp=np)
            assert bool(ok), f"event {k} failed"
            st, ok = op.half_step(st, 0.5 * dt, ctrl, p, xp=np)
            assert bool(ok), f"half1 {k} failed"
            if port_uptake_frac != 0.0:
                inc = np.array(st.extracellular_amount_increment, copy=True)
                ref = np.asarray(p.extracellular_amount_reference)
                for pi, sl in enumerate(port_slots):
                    sign = -1.0 if (pi % 2 == 0) else 1.0
                    du = sign * port_uptake_frac * ref[sp_rows[0], sl]
                    inc[sp_rows[0], sl] += du
                st = st._replace(extracellular_amount_increment=inc)
            st, ok = op.half_step(st, 0.5 * dt, ctrl, p, xp=np)
            assert bool(ok), f"half2 {k} failed"
            assert bool(op.domain_valid(st, p, True, xp=np))
        bal = op.own_ledgers(st, p, xp=np)
        return spec, model, st, p, bal

    # 3a. Phase 1 neutral disjoint (linear_gradient) + baseline_concentration_mM=0.0 check
    raw_p1_tot = _fr84_raw(
        c_grid_init={"form": "linear_gradient", "base_mM": 2.0, "gradient_mM_per_m": [2e5, 0.0, 0.0]},
        bc_x="neumann",
        bc_y="periodic",
        bc_z="neumann",
        dt=0.01,
        end=0.04,
        k_exch=2,
    )
    raw_p1_inc = copy.deepcopy(raw_p1_tot)
    raw_p1_inc["model"]["operators"][0]["grid"]["storage_mode"] = "increment"
    _, m1_t, st1_t, p1_t, _ = _run_host_steps(raw_p1_tot, 4, port_uptake_frac=0.01)
    sp1_i, m1_i, st1_i, p1_i, b1_i = _run_host_steps(raw_p1_inc, 4, port_uptake_frac=0.01)
    g1_t = cfe.grid_amounts_fmol(st1_t, p1_t, xp=np)
    g1_i = cfe.grid_amounts_fmol(st1_i, p1_i, xp=np)
    assert np.allclose(g1_i, g1_t, rtol=1e-14, atol=0.0)
    assert np.allclose(st1_i.field_debited_fmol, st1_t.field_debited_fmol, rtol=1e-14, atol=1e-16)
    assert np.allclose(st1_i.field_diff_dissipated_energy_pJ, st1_t.field_diff_dissipated_energy_pJ, rtol=1e-14, atol=1e-18)
    assert abs(float(b1_i["field_grid_energy"])) < 1e-14
    assert float(np.max(np.abs(b1_i["field_material"]))) < 1e-14
    assert float(np.max(np.abs(b1_i["field_debit_sync"]))) < 1e-14
    # Schema round-trip fidelity (omitted total, explicit total, increment, baseline_concentration_mM=0.0)
    d_omit = parse_spec(raw_p1_tot).to_dict()
    assert "storage_mode" not in d_omit["model"]["operators"][0]["grid"]
    raw_exp_tot = copy.deepcopy(raw_p1_tot)
    raw_exp_tot["model"]["operators"][0]["grid"]["storage_mode"] = "total"
    assert parse_spec(raw_exp_tot).to_dict()["model"]["operators"][0]["grid"]["storage_mode"] == "total"
    d_inc = sp1_i.to_dict()
    assert d_inc["model"]["operators"][0]["grid"]["storage_mode"] == "increment"
    assert "baseline_concentration_mM" not in d_inc["model"]["operators"][0]["species"][0]
    assert parse_spec(d_inc) == sp1_i
    raw_zero_base = copy.deepcopy(raw_p1_inc)
    raw_zero_base["model"]["operators"][0]["species"][0]["baseline_concentration_mM"] = 0.0
    sp_zb, _, st_zb, p_zb, b_zb = _run_host_steps(raw_zero_base, 4, port_uptake_frac=0.01)
    assert float(p_zb.field_baseline_amount_fmol[0]) == 0.0
    assert sp_zb.to_dict()["model"]["operators"][0]["species"][0]["baseline_concentration_mM"] == 0.0
    assert parse_spec(sp_zb.to_dict()) == sp_zb
    assert np.allclose(cfe.grid_amounts_fmol(st_zb, p_zb, xp=np), g1_t, rtol=1e-14, atol=0.0)
    assert abs(float(b_zb["field_grid_energy"])) < 1e-14

    # 3b. Phase 2a Law A* overlapping with gaussian_pulse & explicit_array + gaussian_3x3x3
    for init_form in ("gaussian_pulse", "explicit_array"):
        dx_a = 1e-6
        xs_a = (np.arange(6) + 0.5) * dx_a
        ys_a = (np.arange(4) + 0.5) * dx_a
        zs_a = (np.arange(1) + 0.5) * dx_a
        Za, Ya, Xa = np.meshgrid(zs_a, ys_a, xs_a, indexing="ij")
        if init_form == "gaussian_pulse":
            c_init = {
                "form": "gaussian_pulse",
                "baseline_mM": 2.0,
                "pulses": [{"amplitude_mM": 0.5, "center_m": [2e-6, 1.5e-6, 0.5e-6], "sigma_m": 1.2e-6}],
            }
            c_arr_a = 2.0 + 0.5 * np.exp(
                -((Xa - 2e-6) ** 2 + (Ya - 1.5e-6) ** 2 + (Za - 0.5e-6) ** 2) / (2.0 * (1.2e-6) ** 2)
            )
            fp = "gaussian_3x3x3"
            sig_a = 0.35e-6
        else:
            c_arr_a = (2.0 + 0.1 * np.arange(24, dtype=np.float64)).reshape((1, 4, 6))
            c_init = {"form": "explicit_array", "concentration_mM": c_arr_a.tolist()}
            fp = "trilinear"
            sig_a = None
        fp_k_a = cg.FOOTPRINT_NAMES[fp]
        pos0_a = (1.5e-6, 1.5e-6, 0.5e-6)
        pos1_a = (4.5e-6, 1.5e-6, 0.5e-6)
        idx_p1, w_p1 = cg.compute_stencils(
            np.asarray([pos1_a], dtype=np.float64),
            np.zeros(3),
            np.full(3, dx_a),
            (6, 4, 1),
            np.array([True, True, False]),
            np.array([fp_k_a], dtype=np.int64),
            np.array([0.0 if sig_a is None else sig_a]),
            cg.FOOTPRINT_SIZES[fp_k_a],
            xp=np,
        )
        c0_p1 = float(cg.sample_ports(c_arr_a[None, ...], idx_p1, w_p1, xp=np)[0, 0])
        raw_2a_t = _fr84_raw(
            c_grid_init=c_init,
            footprint=fp,
            sigma_m=sig_a,
            dt=0.01,
            end=0.04,
            k_exch=2,
            init_pos=pos0_a,
            waypoints=[
                {"time": 0.0, "position_m": list(pos0_a)},
                {"time": 0.02, "position_m": [4.45e-6, 1.5e-6, 0.5e-6]},
                {"time": 0.04, "position_m": [4.45e-6, 1.5e-6, 0.5e-6]},
            ],
            extra_ports=[
                {
                    "id": "p_1",
                    "outside_node": "ecs_1",
                    "initial_position_m": pos1_a,
                    "c0_mM": c0_p1,
                }
            ],
        )
        raw_2a_t["model"]["operators"][0]["overlap_mode"] = "volume_partitioned"
        raw_2a_i = copy.deepcopy(raw_2a_t)
        raw_2a_i["model"]["operators"][0]["grid"]["storage_mode"] = "increment"
        _, _, st2a_t, p2a_t, _ = _run_host_steps(raw_2a_t, 4, port_uptake_frac=0.01)
        _, _, st2a_i, p2a_i, b2a_i = _run_host_steps(raw_2a_i, 4, port_uptake_frac=0.01)
        assert float(np.min(st2a_i.field_stage_volume_scale)) < 1.0
        assert np.allclose(cfe.grid_amounts_fmol(st2a_i, p2a_i, xp=np), st2a_t.field_amount_fmol, rtol=1e-14, atol=0.0)
        assert np.allclose(st2a_i.field_stencil_dissipated_energy_pJ, st2a_t.field_stencil_dissipated_energy_pJ, rtol=1e-13, atol=1e-18)
        assert abs(float(b2a_i["field_grid_energy"])) < 1e-13

    # 3c. Phase 2b buffered facilitated (D_H = 16 D_B) + full_faces equivalence
    raw_2b_t = _fr84_phase2b_raw(
        buffered_outside=True,
        buffered_cell=True,
        n_cells=1,
        overlap_mode="volume_partitioned",
        grid_shape=(4, 2, 1),
        spacing_m=(1e-5, 1e-5, 1e-5),
        gradient_h=(1e3, 0.0, 0.0),
        gradient_b=(5e2, 0.0, 0.0),
        d_h=1.6e-9,
        d_b=1e-10,
        footprint_law="trilinear",
        k_exch=2,
        dt=1e-3,
        n_steps=4,
    )
    raw_2b_t["model"]["operators"][0]["grid"]["face_flux_readout"] = "full_faces"
    raw_2b_i = copy.deepcopy(raw_2b_t)
    raw_2b_i["model"]["operators"][0]["grid"]["storage_mode"] = "increment"
    _, _, st2b_t, p2b_t, _ = _run_host_steps(raw_2b_t, 4, port_uptake_frac=0.002)
    _, _, st2b_i, p2b_i, b2b_i = _run_host_steps(raw_2b_i, 4, port_uptake_frac=0.002)
    assert np.allclose(cfe.grid_amounts_fmol(st2b_i, p2b_i, xp=np), st2b_t.field_amount_fmol, rtol=1e-14, atol=0.0)
    assert np.allclose(
        st2b_i.field_last_interval_face_transfer_x_fmol,
        st2b_t.field_last_interval_face_transfer_x_fmol,
        rtol=1e-13,
        atol=1e-16,
    )
    assert abs(float(b2b_i["field_grid_energy"])) < 1e-13
    assert float(np.max(np.abs(b2b_i["field_material"]))) < 1e-13

    # 3d. Phase 2c finite_reservoir (100 pL vs 1e9 pL) + full_faces equivalence + sizing
    raw_2c_t = _fr84_raw(
        grid_shape=(4, 2, 1),
        spacing_m=(1e-5, 1e-5, 1e-5),
        bc_x="neumann",
        bc_y="neumann",
        bc_z="neumann",
        diffusivity=1e-10,
        dt=1e-3,
        end=4e-3,
        k_exch=2,
        init_pos=(1.5e-5, 0.5e-5, 0.5e-5),
    )
    raw_2c_t["model"]["operators"][0]["grid"]["boundaries"]["x_low"] = {
        "kind": "finite_reservoir",
        "volume_pL": 100.0,
        "initial_concentration_mM": {"S": 3.0},
    }
    raw_2c_t["model"]["operators"][0]["grid"]["boundaries"]["x_high"] = {
        "kind": "finite_reservoir",
        "volume_pL": 1e9,
        "initial_concentration_mM": {"S": 1.0},
    }
    raw_2c_t["model"]["operators"][0]["grid"]["face_flux_readout"] = "full_faces"
    raw_2c_i = copy.deepcopy(raw_2c_t)
    raw_2c_i["model"]["operators"][0]["grid"]["storage_mode"] = "increment"
    sp2c_t, m2c_t, st2c_t, p2c_t, _ = _run_host_steps(raw_2c_t, 4, port_uptake_frac=0.01)
    sp2c_i, m2c_i, st2c_i, p2c_i, b2c_i = _run_host_steps(raw_2c_i, 4, port_uptake_frac=0.01)
    assert np.allclose(cfe.grid_amounts_fmol(st2c_i, p2c_i, xp=np), st2c_t.field_amount_fmol, rtol=1e-14, atol=0.0)
    assert np.allclose(
        st2c_i.field_reservoir_amount_increment_fmol,
        st2c_t.field_reservoir_amount_increment_fmol,
        rtol=1e-14,
        atol=1e-16,
    )
    assert np.allclose(
        st2c_i.field_last_interval_face_transfer_x_fmol,
        st2c_t.field_last_interval_face_transfer_x_fmol,
        rtol=1e-14,
        atol=1e-16,
    )
    assert abs(float(b2c_i["field_grid_energy"])) < 1e-13
    # working_size (+S_g*P) & fixed_working_size (+S_g*N_vox + S_g + 6*S_g + 2*S_g*P + 6*S_g)
    s_g_c, p_c, nvox_c = 1, 1, 8
    assert m2c_i.working_size(sp2c_i) - m2c_t.working_size(sp2c_t) == s_g_c * p_c
    assert m2c_i.fixed_working_size(sp2c_i) - m2c_t.fixed_working_size(sp2c_t) == (
        s_g_c * nvox_c + s_g_c + 6 * s_g_c + 2 * s_g_c * p_c + 6 * s_g_c
    )

    # ------------------------------------------------------------------
    # (4) All 8 planted-fault refusals
    # ------------------------------------------------------------------
    # Fault 1: unknown grid.storage_mode
    for bad_sm in ("bogus", 123, True):
        r_bad = copy.deepcopy(raw_p1_tot)
        r_bad["model"]["operators"][0]["grid"]["storage_mode"] = bad_sm
        with pytest.raises(ConfigError, match=cfe.INVALID_GRID):
            parse_spec(r_bad)

    # Fault 2: baseline_concentration_mM in total mode (omitted or explicit)
    for explicit_tot in (False, True):
        r_bad = copy.deepcopy(raw_p1_tot)
        if explicit_tot:
            r_bad["model"]["operators"][0]["grid"]["storage_mode"] = "total"
        r_bad["model"]["operators"][0]["species"][0]["baseline_concentration_mM"] = 2.0
        with pytest.raises(ConfigError, match=cfe.INVALID_GRID):
            parse_spec(r_bad)

    # Fault 3: negative / non-finite / bool baseline_concentration_mM
    for bad_bc in (-1.0, float("nan"), float("inf"), True, "1.0"):
        r_bad = copy.deepcopy(raw_p1_inc)
        r_bad["model"]["operators"][0]["species"][0]["baseline_concentration_mM"] = bad_bc
        with pytest.raises(ConfigError, match=cfe.INVALID_GRID):
            parse_spec(r_bad)

    # Fault 4: buffered + finite_reservoir + storage_mode="increment"
    r_bad_buf = copy.deepcopy(raw_2b_i)
    r_bad_buf["model"]["operators"][0]["grid"]["boundaries"]["x_low"] = {
        "kind": "finite_reservoir",
        "volume_pL": 50.0,
        "initial_concentration_mM": {"H": 0.5001, "B": 1.0},
    }
    with pytest.raises(ConfigError, match=cfe.UNSUPPORTED_FINITE_RESERVOIR_BUFFERED):
        parse_spec(r_bad_buf)

    # Fault 5: runtime voxel depletion (delta <= -n_base or NaN/inf) -> valid==False & domain_valid==False
    op1_i = m1_i.operators[0]
    ctrls_i = control_values(sp1_i, [0.0])
    ctrl0_i = m1_i.CONTROL_TYPE(*(v[0] for v in ctrls_i))
    for bad_val in (-float(p1_i.field_baseline_amount_fmol[0]), float("nan"), float("inf")):
        d_bad = np.array(st1_i.field_amount_increment_fmol, copy=True)
        d_bad[0, 0, 0, 0] = bad_val
        st_bad = st1_i._replace(field_amount_increment_fmol=d_bad)
        assert not bool(op1_i.domain_valid(st_bad, p1_i, True, xp=np))
        assert not bool(m1_i.domain_valid(st_bad, p1_i, True, xp=np))
        st_out, ok_ev = op1_i.event(st_bad, ctrl0_i, p1_i, xp=np)
        assert not bool(ok_ev)
        # Rolled back unchanged
        assert np.array_equal(
            np.asarray(st_out.field_amount_increment_fmol),
            np.asarray(st_bad.field_amount_increment_fmol),
            equal_nan=True,
        )

    # Fault 6: desynced field_stage_in_amount_fmol vs field_port_reference_amount_fmol + field_stage_in_increment_fmol
    st_desync = st1_i._replace(
        field_stage_in_amount_fmol=np.asarray(st1_i.field_stage_in_amount_fmol) + 1e-6
    )
    assert not bool(op1_i.domain_valid(st_desync, p1_i, True, xp=np))
    assert not bool(m1_i.domain_valid(st_desync, p1_i, True, xp=np))

    # Fault 7: cross-mode checkpoint reload (total <-> increment both ways) -> ConfigError
    sp1_t = parse_spec(raw_p1_tot)
    ckpt_t = runner.initialise(sp1_t)
    ckpt_i = runner.initialise(sp1_i)
    with pytest.raises(ConfigError):
        runner.validate_checkpoint(sp1_i, ckpt_t)
    with pytest.raises(ConfigError):
        runner.validate_checkpoint(sp1_t, ckpt_i)

    # Fault 8: planted Thomas solve perturbation at O(1e-11 fmol) on 55,000 mM Water caught fail-closed
    orig_thomas = cg.thomas_solve_last_axis

    def _corrupted_thomas(rhs, cp, inv_d, sub_neg, *, xp=np):
        out = orig_thomas(rhs, cp, inv_d, sub_neg, xp=xp)
        corrupt = np.array(out, copy=True)
        corrupt[..., 1] = corrupt[..., 1] + 1e-11
        return corrupt

    bc_neu = np.full((3, 2), cg.BC_NEUMANN, dtype=np.int64)
    p_th, _, _ = _make_inc_p(
        (4, 2, 1),
        (1e-5, 1e-5, 1e-5),
        bc_neu,
        np.array([55000.0]),
        np.zeros((1, 3, 2)),
        np.ones((3, 2)),
        np.zeros((1, 3, 2)),
        np.array([[2e-9, 0.0, 0.0]]),
        1e-4,
    )
    d_th = np.zeros((1, 1, 2, 4), dtype=np.float64)
    d_th[0, 0, 0, 0] = 1e-10
    with monkeypatch.context() as mp:
        mp.setattr(cg, "thomas_solve_last_axis", _corrupted_thomas)
        out_th = cg.adi_cn_3d_step_increment(d_th, p_th, T_K, xp=np)
    assert not bool(out_th[-1])

    # ------------------------------------------------------------------
    # (5) D148 static-absence & exact jaxpr identity on total worlds
    # ------------------------------------------------------------------
    from cells.operators import OPERATORS

    assert cfe.increment_variant_key(sp1_t.model) is None
    assert m1_t.operators[0] is OPERATORS[cfe.LAW_ID]
    assert get_model(parse_spec(raw_2a_t).model).operators[0] is cfe.OVERLAP_OPERATOR
    assert get_model(parse_spec(raw_2b_t).model).operators[0] is cfe.phase2c_operator(
        "buffered", cfe.FACE_FLUX_FULL_FACES, False
    )
    assert m2c_t.operators[0] is cfe.phase2c_operator("disjoint", cfe.FACE_FLUX_FULL_FACES, True)
    # Omitted vs explicit storage_mode="total" resolve to the identical cached model/state/layout
    sp1_et = parse_spec(raw_exp_tot)
    m1_et = get_model(sp1_et.model)
    assert m1_et is m1_t and m1_et.operators[0] is m1_t.operators[0]
    st_j, p_j = m1_t.initial_values(sp1_t)
    st_et, p_et = m1_et.initial_values(sp1_et)
    assert all(np.array_equal(a, b) for a, b in zip(st_j, st_et))
    assert all(np.array_equal(a, b) for a, b in zip(p_j, p_et))
    ctrls_t = control_values(sp1_t, [0.0])
    ctrl_j = m1_t.CONTROL_TYPE(*(v[0] for v in ctrls_t))
    op_omit = m1_t.operators[0]
    jaxpr_omit = str(
        jax.make_jaxpr(
            lambda s: op_omit.half_step(op_omit.event(s, ctrl_j, p_j, xp=jnp)[0], 0.005, ctrl_j, p_j, xp=jnp)
        )(st_j)
    )
    assert "field_amount_increment_fmol" not in jaxpr_omit


def test_continuum_review_regressions_gaussian_dilute_cap_zero_baseline_and_equal_d(tmp_path):
    """Compact independent regressions for external review Findings 2, 5, 6 (real cell_growth@1),
    9, and 10 (fast pure-NumPy host-step + direct kernel checks, plus tiny compiled-JAX
    exact-at-cap D505 barrier parity)."""
    import jax
    import jax.numpy as jnp

    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe
    from cells.records import continuum_replay as crep
    from cells.records import spatial_replay as srec
    from cells.records import spatial_replay_validate as V
    from tests.unit.test_spatial_replay_recorder import entries as replay_entries
    from tests.unit.test_spatial_replay_recorder import stored as replay_stored

    def _run_ops_host(spec):
        m = get_model(spec.model)
        st, p = m.initial_values(spec)
        dt_h = float(spec.execution.dt)
        n_st = round(float(spec.experiment.end_time) / dt_h)
        times = [round(k * dt_h, 10) for k in range(n_st + 1)]
        ctrls_all = control_values(spec, times)
        hist = [st]
        for k in range(n_st):
            ctrl = m.CONTROL_TYPE(*(np.asarray(v)[k] for v in ctrls_all))
            for op in m.events:
                st, ok = op.event(st, ctrl, p, xp=np)
                if not bool(ok):
                    return False, k, hist, p, m
            for op in m.splits:
                st, ok = m._half_step(op, st, 0.5 * dt_h, ctrl, p, xp=np)
                if not bool(ok):
                    return False, k, hist, p, m
            for op in reversed(m.splits):
                st, ok = m._half_step(op, st, 0.5 * dt_h, ctrl, p, xp=np)
                if not bool(ok):
                    return False, k, hist, p, m
            for op in m.operators:
                if not bool(op.domain_valid(st, p, True, xp=np)):
                    return False, k, hist, p, m
            hist.append(st)
        return True, n_st, hist, p, m

    # 1. Finding 2: narrow Gaussian stencil (3x3x1, (1, 1, 50) um, sigma=0.5 um, z: 25 -> 1 um)
    vals_2 = np.array([[[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]]], dtype=float).ravel().tolist()
    for mode in ("total", "increment"):
        raw2 = _fr84_raw(
            grid_shape=(3, 3, 1),
            spacing_m=(1e-6, 1e-6, 50e-6),
            c_grid_init={"form": "explicit_array", "concentration_mM": vals_2},
            footprint="gaussian_3x3x3",
            sigma_m=0.5e-6,
            init_pos=(1.5e-6, 1.5e-6, 25e-6),
            waypoints=[
                {"time": 0.0, "position_m": [1.5e-6, 1.5e-6, 25e-6]},
                {"time": 1e-3, "position_m": [1.5e-6, 1.5e-6, 1e-6]},
                {"time": 2e-3, "position_m": [1.5e-6, 1.5e-6, 1e-6]},
            ],
            diffusivity=0.0,
            permeability=0.0,
            dt=1e-3,
            end=2e-3,
            k_exch=1,
        )
        raw2["model"]["operators"][0]["grid"]["storage_mode"] = mode
        ok2, _, hist2, _, _ = _run_ops_host(parse_spec(raw2))
        assert ok2
        for st in hist2:
            assert np.isclose(float(st.field_sampled_concentration_mM[0, 0]), 2.0, rtol=1e-14, atol=0.0)
        w_fin = np.asarray(hist2[-1].field_anchored_weights[0])
        v_fin = np.asarray(hist2[-1].field_anchored_voxels[0])
        active_map = {int(v): float(w) for v, w in zip(v_fin, w_fin, strict=True) if w > 0.0}
        assert set(active_map) == set(range(9)) and max(active_map, key=active_map.get) == 4
        assert abs(sum(active_map.values()) - 1.0) <= 16.0 * np.finfo(float).eps
    # Invalid Gaussian rows fail closed with NaN weights (never silent voxel-0 fallback)
    _, w_bad = cg.compute_stencils(
        np.array([[1.5e-6, 1.5e-6, 1.0e-6]], dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.array([1e-6, 1e-6, 50e-6], dtype=np.float64),
        (3, 3, 1),
        np.zeros(3, dtype=bool),
        np.array([cg.FOOTPRINT_GAUSSIAN], dtype=np.int64),
        np.array([0.0], dtype=np.float64),
        27,
        xp=np,
    )
    assert np.all(np.isnan(w_bad))

    # 2. Finding 5: standalone max_dilute_volume_fraction=0.10 moving 2% -> 16% (with & without cell_growth)
    for storage, om, with_g in (
        ("total", "disjoint_only", False),
        ("total", "disjoint_only", True),
        ("total", "volume_partitioned", False),
        ("increment", "disjoint_only", False),
        ("increment", "volume_partitioned", False),
    ):
        raw5 = _fr84_raw(
            grid_shape=(2, 2, 2),
            spacing_m=(1e-6, 1e-6, 1e-6),
            c_grid_init={"form": "uniform", "concentration_mM": 2.0},
            footprint="trilinear",
            init_pos=(1.0e-6, 1.0e-6, 1.0e-6),
            waypoints=[
                {"time": 0.0, "position_m": [1.0e-6, 1.0e-6, 1.0e-6]},
                {"time": 2e-3, "position_m": [0.5e-6, 0.5e-6, 0.5e-6]},
                {"time": 3e-3, "position_m": [0.5e-6, 0.5e-6, 0.5e-6]},
            ],
            diffusivity=0.0,
            permeability=0.0,
            dt=1e-3,
            end=3e-3,
            k_exch=1,
        )
        raw5["model"]["cells"][0]["volume_pL"] = 0.00016
        raw5["model"]["operators"][0]["overlap_mode"] = om
        raw5["model"]["operators"][0]["grid"]["storage_mode"] = storage
        raw5["model"]["operators"][0]["max_dilute_volume_fraction"] = 0.10
        if with_g:
            raw5["model"]["operators"].insert(
                0, {"law": "cells.operator.membrane_entity_state@1", "populations": []}
            )
            raw5["model"]["operators"].append(
                {
                    "law": "cells.operator.cell_growth@1",
                    "cells": [
                        {
                            "cell_id": "cell_0",
                            "patches": [{"membrane_id": "mem_0", "specific_capacitance_F_per_m2": 0.01}],
                            "area_coupling": "explicit",
                        }
                    ],
                    "max_dilute_volume_fraction": 0.10,
                }
            )
            raw5["experiment"]["growth_controls"] = [
                {
                    "cell_id": "cell_0",
                    "schedule": [{"time": 0.0, "volume_rate_pL_per_s": 0.0, "area_rate_m2_per_s": 0.0}],
                }
            ]
        ok5, stopped5, _, _, _ = _run_ops_host(parse_spec(raw5))
        assert (not ok5) and stopped5 == 2, (storage, om, with_g, ok5, stopped5)

    # Exact-at-cap (== 0.10, non-dyadic V_vox=0.003 pL, V_cell=0.0003 pL) acceptance in NumPy & compiled JAX
    raw5_eq = _fr84_raw(
        grid_shape=(2, 2, 2),
        spacing_m=(1e-6, 1e-6, 3e-6),
        c_grid_init={"form": "uniform", "concentration_mM": 2.0},
        footprint="trilinear",
        init_pos=(1.0e-6, 1.0e-6, 3.0e-6),
        waypoints=[
            {"time": 0.0, "position_m": [1.0e-6, 1.0e-6, 3.0e-6]},
            {"time": 1e-3, "position_m": [0.5e-6, 0.5e-6, 1.5e-6]},
            {"time": 2e-3, "position_m": [0.5e-6, 0.5e-6, 1.5e-6]},
        ],
        diffusivity=0.0,
        permeability=0.0,
        dt=1e-3,
        end=2e-3,
        k_exch=1,
    )
    raw5_eq["model"]["cells"][0]["volume_pL"] = 0.0003
    raw5_eq["model"]["operators"][0]["max_dilute_volume_fraction"] = 0.10
    ok5_eq, _, hist5_eq, p5_eq, _ = _run_ops_host(parse_spec(raw5_eq))
    assert ok5_eq
    st_cap = hist5_eq[-1]
    from typing import NamedTuple

    class _CapState(NamedTuple):
        field_anchored_voxels: object
        field_anchored_weights: object

    class _CapLayout(NamedTuple):
        volume: object
        active: object
        field_port_cell_weights: object
        field_voxel_volume_pL: object
        field_max_dilute_volume_fraction: object

    s_cap = _CapState(st_cap.field_anchored_voxels, st_cap.field_anchored_weights)
    q_cap = _CapLayout(
        p5_eq.volume,
        p5_eq.active,
        p5_eq.field_port_cell_weights,
        p5_eq.field_voxel_volume_pL,
        p5_eq.field_max_dilute_volume_fraction,
    )
    assert bool(
        cfe._dilute_volume_fraction_ok(
            s_cap, s_cap.field_anchored_voxels, s_cap.field_anchored_weights, 8, q_cap, xp=np
        )
    )
    j_cap = jax.jit(
        lambda s, q: cfe._dilute_volume_fraction_ok(
            s, s.field_anchored_voxels, s.field_anchored_weights, 8, q, xp=jnp
        )
    )
    s_cap_j = jax.tree.map(jnp.asarray, s_cap)
    q_cap_j = jax.tree.map(jnp.asarray, q_cap)
    assert bool(j_cap(s_cap_j, q_cap_j))
    q_over = q_cap._replace(volume=np.asarray(q_cap.volume) * (1.0 + 1e-12))
    assert not bool(
        cfe._dilute_volume_fraction_ok(
            s_cap, s_cap.field_anchored_voxels, s_cap.field_anchored_weights, 8, q_over, xp=np
        )
    )
    assert not bool(j_cap(s_cap_j, jax.tree.map(jnp.asarray, q_over)))

    # Shared-voxel port-order invariance (Lean ce42d867e): [0.008, 0.035, 0.042] at 0.085 and
    # [0.0075, 0.0082, 0.0084] at nextafter(0.0241, 0.0) across all 6 permutations (init, NumPy, JAX)
    import math
    from itertools import permutations

    s_ord = _CapState(
        np.ones((3, 1), dtype=np.int64),
        np.ones((3, 1), dtype=np.float64),
    )
    s_ord_j = jax.tree.map(jnp.asarray, s_ord)
    j_ord = jax.jit(
        lambda s, q: cfe._dilute_volume_fraction_ok(
            s, s.field_anchored_voxels, s.field_anchored_weights, 4, q, xp=jnp
        )
    )
    for vols_ord, lim_ord in (
        ((0.008, 0.035, 0.042), 0.085),
        ((0.0075, 0.0082, 0.0084), 0.0241),
    ):
        for cap_ord, exp_ord in (
            (math.nextafter(lim_ord, 0.0), False),
            (lim_ord, True),
            (math.nextafter(lim_ord, 1.0), True),
        ):
            for perm in permutations(range(3)):
                pcw = np.eye(3, dtype=np.float64)[list(perm)]
                q_ord = _CapLayout(
                    np.asarray(vols_ord, dtype=np.float64),
                    np.ones(3, dtype=bool),
                    pcw,
                    np.asarray(1.0, dtype=np.float64),
                    np.asarray(cap_ord, dtype=np.float64),
                )
                assert (
                    bool(
                        cfe._dilute_volume_fraction_ok(
                            s_ord, s_ord.field_anchored_voxels, s_ord.field_anchored_weights, 4, q_ord, xp=np
                        )
                    )
                    is exp_ord
                )
                assert bool(j_ord(s_ord_j, jax.tree.map(jnp.asarray, q_ord))) is exp_ord
    # Host init exact-rational check on 3 shared-voxel nearest ports (V_vox = 1.0 pL):
    for vols_ord, cap_ord, perm, exp_ord in (
        ((0.008, 0.035, 0.042), 0.085, (1, 2, 0), True),
        ((0.0075, 0.0082, 0.0084), math.nextafter(0.0241, 0.0), (0, 1, 2), False),
    ):
        raw_ord = _fr84_raw(
            grid_shape=(4, 1, 1),
            spacing_m=(1e-4, 1e-5, 1e-6),
            c_grid_init={"form": "uniform", "concentration_mM": 1.0},
            footprint="nearest",
            init_pos=(1.5e-4, 5e-6, 5e-7),
            diffusivity=0.0,
            permeability=0.0,
            dt=1e-2,
            end=2e-2,
            k_exch=1,
            extra_ports=[
                {"id": f"p{i}", "outside_node": f"port_{i}", "initial_position_m": [1.5e-4, 5e-6, 5e-7]}
                for i in (1, 2)
            ],
        )
        proto_c = raw_ord["model"]["cells"].pop()
        for i, v_i in enumerate(vols_ord):
            raw_ord["model"]["cells"].append(
                {
                    **proto_c,
                    "id": f"cell_{i}",
                    "volume_pL": v_i,
                    "initial_amount_fmol": {k: n * v_i for k, n in proto_c["initial_amount_fmol"].items()},
                }
            )
            raw_ord["model"]["membranes"][i]["inside"] = f"cell_{i}"
        raw_ord["model"]["closure"].update(
            gauge_reference=None, gauge_references=[f"port_{i}" for i in range(3)]
        )
        raw_ord["execution"]["capacity"] = 3
        op_ord = raw_ord["model"]["operators"][0]
        op_ord.update(overlap_mode=cfe.OVERLAP_PARTITIONED, max_dilute_volume_fraction=cap_ord)
        op_ord["ports"] = [op_ord["ports"][i] for i in perm]
        if exp_ord:
            sp_ord = parse_spec(raw_ord)
            get_model(sp_ord.model).initial_values(sp_ord)
        else:
            with pytest.raises(ConfigError, match="initial voxel cellular volume fraction"):
                parse_spec(raw_ord)

    # 3. Finding 6 end-to-end check: real cell_growth@1 states (0.002 -> 0.003 -> 0.004 pL) into ContinuumReplayRecorder
    raw6 = _fr84_raw(
        grid_shape=(2, 2, 2),
        spacing_m=(5e-6, 5e-6, 5e-6),
        c_grid_init={"form": "uniform", "concentration_mM": 2.0},
        footprint="nearest",
        init_pos=(2.5e-6, 2.5e-6, 2.5e-6),
        diffusivity=0.0,
        permeability=0.0,
        dt=1e-3,
        end=2e-3,
        k_exch=1,
    )
    raw6["model"]["cells"][0]["volume_pL"] = 0.002
    raw6["model"]["cells"][0]["initial_amount_fmol"]["S"] = 0.004
    raw6["model"]["operators"].insert(
        0, {"law": "cells.operator.membrane_entity_state@1", "populations": []}
    )
    raw6["model"]["operators"].append(
        {
            "law": "cells.operator.cell_growth@1",
            "cells": [
                {
                    "cell_id": "cell_0",
                    "patches": [{"membrane_id": "mem_0", "specific_capacitance_F_per_m2": 0.01}],
                    "area_coupling": "explicit",
                }
            ],
            "max_dilute_volume_fraction": 0.10,
        }
    )
    raw6["experiment"]["growth_controls"] = [
        {
            "cell_id": "cell_0",
            "schedule": [{"time": 0.0, "volume_rate_pL_per_s": 1.0, "area_rate_m2_per_s": 0.0}],
        }
    ]
    spec6 = parse_spec(raw6)
    ok6, _, hist6, p6, _ = _run_ops_host(spec6)
    assert ok6 and np.allclose([float(p6.volume[0] + s.growth_volume_increment_pL[0]) for s in hist6], [0.002, 0.003, 0.004], rtol=1e-14)
    pkg6 = tmp_path / "growth-e2e-pkg"
    meta6 = crep.ContinuumPackageMetadata(
        experiment={
            "id": "growth-e2e",
            "title": "Growth e2e",
            "question": "Does ContinuumReplayRecorder track real cell_growth@1 volumes?",
            "description": "Real cell_growth@1 host states exported to Spatial Replay v2.",
            "status": "Synthetic unit test fixture: not judged",
            "judgement": {"judged": False},
        },
        subjects=[{"id": "cell_0", "label": "Growing cell", "taxon": 83333}],
        provenance={"says": "Written by tests/unit/test_species_exchange.py."},
        visibility="public",
        licence="MIT",
        created_utc="2026-12-15T00:00:00Z",
        source=srec.producer_source("Growth e2e test", "1.0", clean=True),
    )
    opts6 = crep.ContinuumReplayOptions(
        run_id="growth-e2e",
        run_label="Growth e2e",
        include_intracellular_species=("S",),
        primary_field_species="S",
    )
    with crep.ContinuumReplayRecorder(pkg6, spec6, metadata=meta6, options=opts6) as r6:
        r6.record_initial(0.0, hist6[0])
        for k in (1, 2):
            r6.record_live_segment(
                SimpleNamespace(
                    end_time=k * 1e-3,
                    end_step=k,
                    checkpoint=SimpleNamespace(state=hist6[k]),
                    propulsion=None,
                    observations=None,
                    field_readout=None,
                    port_positions=None,
                )
            )
        rep6 = r6.finalize()
    assert [rep6["readable"], rep6["problems"], rep6["notes"]] == [True, [], []]
    assert V.check(pkg6)["problems"] == []
    tracks6, _ = replay_entries(pkg6, "growth-e2e")
    got6 = replay_stored(pkg6, tracks6["cell-conc-S"][0]["arrays"]["value"], "growth-e2e").ravel()
    assert np.allclose(got6, [2.0, 4.0 / 3.0, 1.0], rtol=1e-12, atol=0.0)

    # 4. Finding 9: explicit zero baseline preserves [3e-17, 1.0] and [1e-18, 1.0] mM (neutral & buffered)
    for trace in (3e-17, 1e-18):
        raw9 = _fr84_raw(
            grid_shape=(2, 1, 1),
            spacing_m=(1e-6, 1e-6, 1e-6),
            c_grid_init={"form": "explicit_array", "concentration_mM": [trace, 1.0]},
            footprint="nearest",
            init_pos=(0.5e-6, 0.5e-6, 0.5e-6),
            diffusivity=0.0,
            permeability=0.0,
            dt=1e-3,
            end=1e-3,
            k_exch=1,
        )
        raw9["model"]["operators"][0]["grid"]["storage_mode"] = "increment"
        raw9["model"]["operators"][0]["species"][0]["baseline_concentration_mM"] = 0.0
        sp9 = parse_spec(raw9)
        m9 = get_model(sp9.model)
        st9, p9 = m9.initial_values(sp9)
        c0_9 = float(
            (p9.field_baseline_amount_fmol[0] + st9.field_amount_increment_fmol[0, 0, 0, 0])
            / p9.field_voxel_volume_pL
        )
        assert np.isclose(c0_9, trace, rtol=1e-14, atol=0.0)

    # 5. Finding 10: equal-D buffered increment diffusion tiny ±5e-17 fmol gradient (r=0.1 -> 4/9 * 5e-17)
    raw10 = _fr84_phase2b_raw(
        buffered_outside=True,
        buffered_cell=False,
        n_cells=1,
        grid_shape=(2, 1, 1),
        spacing_m=(1e-5, 1e-5, 1e-5),
        d_h=4e-8,
        d_b=4e-8,
        leak_perm=0.0,
        k_exch=1,
        dt=1e-3,
        n_steps=1,
    )
    cfe10 = next(o for o in raw10["model"]["operators"] if o["law"] == cfe.LAW_ID)
    cfe10["grid"]["storage_mode"] = "increment"
    cfe10["grid"]["face_flux_readout"] = cfe.FACE_FLUX_FULL_FACES
    sp10 = parse_spec(raw10)
    m10 = get_model(sp10.model)
    st10, p10 = m10.initial_values(sp10)
    bp10 = cfe._closure_params_from_layout(p10)
    d10_init = np.zeros_like(st10.field_amount_increment_fmol)
    d10_init[:, 0, 0, 0] = +5e-17
    d10_init[:, 0, 0, 1] = -5e-17
    p10_init = p10._replace(field_initial_increment_fmol=d10_init.copy())
    d10_out, q10, src10, sink10, work10, mag10, flx10, ok10 = (
        cg.adi_cn_3d_step_buffered_readout_increment(
            d10_init, p10_init, p10_init.temperature, bp10, face_flux_readout=cfe.FACE_FLUX_FULL_FACES, xp=np
        )
    )
    expected10 = (4.0 / 9.0) * 5e-17
    assert bool(ok10)
    assert np.allclose(d10_out[:, 0, 0, 0], expected10, rtol=1e-12, atol=0.0)
    assert np.allclose(d10_out[:, 0, 0, 1], -expected10, rtol=1e-12, atol=0.0)
    assert np.allclose(flx10[0][..., :-1] - flx10[0][..., 1:], d10_out - d10_init, rtol=1e-14, atol=0.0)
    row10 = st10._replace(
        field_amount_increment_fmol=d10_out,
        field_diff_dissipated_energy_pJ=q10,
        field_bc_source_fmol=src10,
        field_bc_sink_fmol=sink10,
        field_bc_work_pJ=work10,
        field_energy_magnitude_pJ=mag10,
    )
    led10 = m10.operators[0].own_ledgers(row10, p10_init, xp=np)
    assert float(np.max(np.abs(led10["field_material"]))) <= 1e-30
    assert abs(float(led10["field_grid_energy"])) <= 1e-20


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


def test_physical_contact_box_stencils_and_refusals():
    """Change 3 Groups 1 & 2: exact 1D-premerged 3D box overlap stencils across 2 um, 1 um,
    anisotropic, periodic-wrapped, and mixed-footprint grids (NumPy == jax.jit), declaration
    round-trip, and fail-closed schema/volume/margin/stage-amount refusals."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe

    # 1. 2 um cube on 2 um mesh: M=(2,2,2), K=8, rho=1, exact interior equivalence to trilinear
    low = np.zeros(3, dtype=np.float64)
    dx2 = np.full(3, 2e-6, dtype=np.float64)
    per_f = np.zeros(3, dtype=bool)
    pts_2um = np.array(
        [
            [3.0e-6, 3.0e-6, 3.0e-6],   # voxel center -> 1 active voxel (weight 1.0)
            [4.0e-6, 4.0e-6, 4.0e-6],   # vertex -> 8 equal 1/8 weights
            [2.37e-6, 3.81e-6, 4.19e-6],  # arbitrary interior point
        ],
        dtype=np.float64,
    )
    idx_box2, w_box2 = cg.compute_stencils(
        pts_2um,
        low,
        dx2,
        (4, 4, 4),
        per_f,
        np.full(3, cg.FOOTPRINT_BOX, dtype=np.int64),
        np.ones(3),
        8,
        box_sizes_m=np.full((3, 3), 2e-6),
        box_span_xyz=(2, 2, 2),
        xp=np,
    )
    idx_tri2, w_tri2 = cg.compute_stencils(
        pts_2um,
        low,
        dx2,
        (4, 4, 4),
        per_f,
        np.full(3, cg.FOOTPRINT_TRILINEAR, dtype=np.int64),
        np.ones(3),
        8,
        xp=np,
    )
    assert idx_box2.shape == (3, 8)
    for p_i in range(3):
        act_b = w_box2[p_i] > 0.0
        act_t = w_tri2[p_i] > 0.0
        map_b = {int(i): float(w) for i, w in zip(idx_box2[p_i, act_b], w_box2[p_i, act_b], strict=True)}
        map_t = {int(i): float(w) for i, w in zip(idx_tri2[p_i, act_t], w_tri2[p_i, act_t], strict=True)}
        assert set(map_b) == set(map_t)
        for v_i in map_b:
            assert np.isclose(map_b[v_i], map_t[v_i], rtol=1e-14, atol=1e-15)
        assert len(map_b) == int(np.sum(act_b))
        assert abs(float(np.sum(w_box2[p_i])) - 1.0) <= 4.0 * np.finfo(float).eps

    # 2. 2 um cube on 1 um mesh: M=(3,3,3), K=27, rho=8
    dx1 = np.full(3, 1e-6, dtype=np.float64)
    pts_1um = np.array(
        [
            [2.0e-6, 2.0e-6, 2.0e-6],  # aligned to [1,3)^3 -> 8 voxels x 1/8 (f = 1.0)
            [2.5e-6, 2.5e-6, 2.5e-6],  # centered at voxel (2,2,2) -> 27 voxels: 1/8, 1/16, 1/32, 1/64
        ],
        dtype=np.float64,
    )
    idx_box1, w_box1 = cg.compute_stencils(
        pts_1um,
        low,
        dx1,
        (6, 6, 6),
        per_f,
        np.full(2, cg.FOOTPRINT_BOX, dtype=np.int64),
        np.ones(2),
        27,
        box_sizes_m=np.full((2, 3), 2e-6),
        box_span_xyz=(3, 3, 3),
        xp=np,
    )
    assert idx_box1.shape == (2, 27)
    act0 = w_box1[0] > 0.0
    assert int(np.sum(act0)) == 8
    assert np.allclose(w_box1[0, act0], 1.0 / 8.0, rtol=0.0, atol=1e-15)
    assert float(np.max(8.0 * w_box1[0])) <= 1.0 + 4.0 * np.finfo(float).eps
    act1 = w_box1[1] > 0.0
    assert int(np.sum(act1)) == 27
    assert np.isclose(float(np.max(w_box1[1])), 1.0 / 8.0, rtol=0.0, atol=1e-15)
    assert np.isclose(float(np.min(w_box1[1, act1])), 1.0 / 64.0, rtol=0.0, atol=1e-15)
    assert float(np.max(8.0 * w_box1[1])) <= 1.0 + 4.0 * np.finfo(float).eps
    for p_i in (0, 1):
        act = w_box1[p_i] > 0.0
        assert len(set(idx_box1[p_i, act].tolist())) == int(np.sum(act))
        assert abs(float(np.sum(w_box1[p_i])) - 1.0) <= 4.0 * np.finfo(float).eps

    # 3. Anisotropic box & mesh: spacing=(1, 2, 0.5) um, size=(2, 2, 1) um -> span=(3, 2, 3), K=18, rho=4
    dx_aniso = np.array([1e-6, 2e-6, 0.5e-6], dtype=np.float64)
    sz_aniso = np.array([[2e-6, 2e-6, 1e-6]], dtype=np.float64)
    pos_aniso = np.array([[2.25e-6, 3.5e-6, 1.25e-6]], dtype=np.float64)
    idx_an, w_an = cg.compute_stencils(
        pos_aniso,
        low,
        dx_aniso,
        (6, 4, 6),
        per_f,
        np.array([cg.FOOTPRINT_BOX], dtype=np.int64),
        np.ones(1),
        18,
        box_sizes_m=sz_aniso,
        box_span_xyz=(3, 2, 3),
        xp=np,
    )
    act_an = w_an[0] > 0.0
    assert len(set(idx_an[0, act_an].tolist())) == int(np.sum(act_an))
    assert abs(float(np.sum(w_an[0])) - 1.0) <= 4.0 * np.finfo(float).eps
    assert float(np.max(4.0 * w_an[0])) <= 1.0 + 4.0 * np.finfo(float).eps
    # Analytical 1D overlaps: x=[1.25, 3.25] -> {1:0.75, 2:1.0, 3:0.25}/2; y=[2.5, 4.5] -> {1:0.75, 2:0.25}; z=[0.75, 1.75] -> {1:0.25, 2:0.5, 3:0.25}/1
    expected_an = {}
    for ix, wx in ((1, 0.375), (2, 0.5), (3, 0.125)):
        for iy, wy in ((1, 0.75), (2, 0.25)):
            for iz, wz in ((1, 0.25), (2, 0.5), (3, 0.25)):
                expected_an[ix + 6 * (iy + 4 * iz)] = wx * wy * wz
    got_an = {int(i): float(w) for i, w in zip(idx_an[0, act_an], w_an[0, act_an], strict=True)}
    assert set(got_an) == set(expected_an)
    for k_v, exp_w in expected_an.items():
        assert np.isclose(got_an[k_v], exp_w, rtol=1e-14, atol=1e-15)

    # 4. Periodic wrap-around pre-merge when M_d > N_d (N=(2,2,2), dx=1 um, L=2 um -> M=(3,3,3) wraps!)
    idx_wrap, w_wrap = cg.compute_stencils(
        np.array([[0.3e-6, 0.7e-6, 1.2e-6]], dtype=np.float64),
        low,
        dx1,
        (2, 2, 2),
        np.ones(3, dtype=bool),
        np.array([cg.FOOTPRINT_BOX], dtype=np.int64),
        np.ones(1),
        27,
        box_sizes_m=np.full((1, 3), 2e-6),
        box_span_xyz=(3, 3, 3),
        xp=np,
    )
    act_wrap = w_wrap[0] > 0.0
    assert int(np.sum(act_wrap)) == 8  # every voxel in 2x2x2 appears AT MOST ONCE!
    assert len(set(idx_wrap[0, act_wrap].tolist())) == 8
    assert np.allclose(w_wrap[0, act_wrap], 1.0 / 8.0, rtol=1e-14, atol=1e-15)
    assert abs(float(np.sum(w_wrap[0])) - 1.0) <= 4.0 * np.finfo(float).eps

    # 5. Mixed-footprint NumPy == jax.jit parity (box + nearest + trilinear + gaussian_3x3x3)
    mix_pos = np.array(
        [
            [2.3e-6, 2.7e-6, 2.5e-6],
            [1.4e-6, 3.2e-6, 2.1e-6],
            [3.6e-6, 2.2e-6, 3.8e-6],
            [2.5e-6, 3.5e-6, 2.5e-6],
        ],
        dtype=np.float64,
    )
    mix_kinds = np.array(
        [cg.FOOTPRINT_BOX, cg.FOOTPRINT_NEAREST, cg.FOOTPRINT_TRILINEAR, cg.FOOTPRINT_GAUSSIAN],
        dtype=np.int64,
    )
    mix_sigmas = np.array([1.0, 1.0, 1.0, 0.75e-6], dtype=np.float64)
    mix_boxes = np.array([[2e-6, 2e-6, 2e-6], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    idx_np, w_np = cg.compute_stencils(
        mix_pos, low, dx1, (6, 6, 6), per_f, mix_kinds, mix_sigmas, 27,
        box_sizes_m=mix_boxes, box_span_xyz=(3, 3, 3), xp=np,
    )
    j_sten = jax.jit(
        lambda pos, kinds, sig, bsz: cg.compute_stencils(
            pos, jnp.asarray(low), jnp.asarray(dx1), (6, 6, 6), jnp.asarray(per_f),
            kinds, sig, 27, box_sizes_m=bsz, box_span_xyz=(3, 3, 3), xp=jnp,
        )
    )
    idx_j, w_j = j_sten(jnp.asarray(mix_pos), jnp.asarray(mix_kinds), jnp.asarray(mix_sigmas), jnp.asarray(mix_boxes))
    assert np.array_equal(idx_np, np.asarray(idx_j))
    assert np.allclose(w_np, np.asarray(w_j), rtol=1e-14, atol=1e-15)

    # 6. Declaration round-trip (isotropic scalar & anisotropic 3-list) + FootprintSpec equality
    for size_val, expect_list in ((2e-6, False), ([2e-6, 2e-6, 1e-6], True)):
        raw_rt = _make_box_world_raw(grid_shape=(6, 6, 6), spacing_m=(1e-6, 1e-6, 1e-6), box_size_m=size_val, init_pos=(3e-6, 3e-6, 3e-6))
        sp_rt = parse_spec(raw_rt)
        decl_rt = sp_rt.model.operators[0]
        d_rt = cfe.declaration_to_dict(decl_rt)
        rt_size = d_rt["ports"][0]["footprint"]["size_m"]
        assert isinstance(rt_size, list) is expect_list
        assert sp_rt.to_dict()["model"]["operators"][0]["ports"][0]["footprint"]["size_m"] == rt_size
    sp_iso_s = parse_spec(_make_box_world_raw(grid_shape=(6, 6, 6), spacing_m=(1e-6, 1e-6, 1e-6), box_size_m=2e-6, init_pos=(3e-6, 3e-6, 3e-6)))
    sp_iso_l = parse_spec(_make_box_world_raw(grid_shape=(6, 6, 6), spacing_m=(1e-6, 1e-6, 1e-6), box_size_m=[2e-6, 2e-6, 2e-6], init_pos=(3e-6, 3e-6, 3e-6)))
    assert sp_iso_s.model.operators[0].ports[0].footprint == sp_iso_l.model.operators[0].ports[0].footprint
    assert isinstance(cfe.declaration_to_dict(sp_iso_s.model.operators[0])["ports"][0]["footprint"]["size_m"], float)
    assert isinstance(cfe.declaration_to_dict(sp_iso_l.model.operators[0])["ports"][0]["footprint"]["size_m"], list)

    # 7. Fail-closed refusals (Group 2)
    # 7a. size_m > grid extent -> INVALID_GRID
    raw_big = _make_box_world_raw(grid_shape=(4, 4, 4), spacing_m=(1e-6, 1e-6, 1e-6), box_size_m=2e-6, init_pos=(2e-6, 2e-6, 2e-6))
    raw_big["model"]["operators"][0]["ports"][0]["footprint"]["size_m"] = 5e-6
    with pytest.raises(ConfigError, match=cfe.INVALID_GRID):
        parse_spec(raw_big)

    # 7b. prod(box_span_xyz) > MAX_BOX_STENCIL_SIZE (8x8x9 = 576 > 512) -> INVALID_GRID
    raw_span = _make_box_world_raw(grid_shape=(12, 12, 12), spacing_m=(1e-6, 1e-6, 1e-6), box_size_m=2e-6, init_pos=(6e-6, 6e-6, 6e-6))
    raw_span["model"]["operators"][0]["ports"][0]["footprint"]["size_m"] = [7e-6, 7e-6, 8e-6]
    raw_span["model"]["extracellular"][0]["volume_pL"] = 1e15 * 7e-6 * 7e-6 * 8e-6
    with pytest.raises(ConfigError, match=cfe.INVALID_GRID):
        parse_spec(raw_span)

    # 7c. node.volume_pL != V_contact (e.g., passing V_vox = 1e-3 instead of 8e-3) -> PORT_VOLUME_MISMATCH
    raw_vmis = _make_box_world_raw(grid_shape=(6, 6, 6), spacing_m=(1e-6, 1e-6, 1e-6), box_size_m=2e-6, init_pos=(3e-6, 3e-6, 3e-6), port_vol_scale=0.125)
    with pytest.raises(ConfigError, match=cfe.PORT_VOLUME_MISMATCH):
        parse_spec(raw_vmis)

    # 7d. initial_position_m within L/2 of non-periodic wall -> TRAJECTORY_OOB
    raw_oob_init = _make_box_world_raw(grid_shape=(6, 6, 6), spacing_m=(1e-6, 1e-6, 1e-6), box_size_m=2e-6, init_pos=(3e-6, 3e-6, 3e-6), bc_x="neumann")
    raw_oob_init["model"]["operators"][0]["ports"][0]["initial_position_m"] = [0.5e-6, 3e-6, 3e-6]
    with pytest.raises(ConfigError, match=cfe.TRAJECTORY_OOB):
        parse_spec(raw_oob_init)

    # 7e. waypoint within L/2 of non-periodic wall -> TRAJECTORY_OOB (but admitted on periodic axis!)
    raw_oob_wp = _make_box_world_raw(
        grid_shape=(6, 6, 6),
        spacing_m=(1e-6, 1e-6, 1e-6),
        box_size_m=2e-6,
        init_pos=(3e-6, 3e-6, 3e-6),
        bc_x="neumann",
        waypoints=[{"time": 0.0, "position_m": [3e-6, 3e-6, 3e-6]}, {"time": 2e-2, "position_m": [5.5e-6, 3e-6, 3e-6]}],
    )
    with pytest.raises(ConfigError, match=cfe.TRAJECTORY_OOB):
        parse_spec(raw_oob_wp)
    raw_per_wp = _make_box_world_raw(
        grid_shape=(6, 6, 6),
        spacing_m=(1e-6, 1e-6, 1e-6),
        box_size_m=2e-6,
        init_pos=(3e-6, 3e-6, 3e-6),
        bc_x="periodic",
        waypoints=[{"time": 0.0, "position_m": [3e-6, 3e-6, 3e-6]}, {"time": 2e-2, "position_m": [5.5e-6, 3e-6, 3e-6]}],
    )
    parse_spec(raw_per_wp)  # periodic x admits center at 5.5 um

    # 7f. initial_amount_fmol != V_contact * C_sample -> INITIAL_STAGE_MISMATCH
    raw_stmis = _make_box_world_raw(grid_shape=(6, 6, 6), spacing_m=(1e-6, 1e-6, 1e-6), box_size_m=2e-6, init_pos=(3e-6, 3e-6, 3e-6), port_stage_scale=0.5)
    with pytest.raises(ConfigError, match=cfe.INITIAL_STAGE_MISMATCH):
        sp_stmis = parse_spec(raw_stmis)
        get_model(sp_stmis.model).initial_values(sp_stmis)

    # 8. D543 regression: compiled CPU jax.jit vs NumPy parity for exact voxel-boundary-aligned
    # adjacent 2 um boxes across 2 um & 1 um grids, periodic & neumann x-walls, total & increment
    # storage (catches XLA reciprocal-division + fusion-split FMA contraction on u_a = u_c - h_d).
    for step in (2, 1):
        expected_support = (2 // step) ** 3
        for mode in (cfe.STORAGE_TOTAL, cfe.STORAGE_INCREMENT):
            compiled_ev = None
            for wall in ("periodic", "neumann"):
                raw_adj = _make_box_world_raw(
                    grid_shape=(4 // step,) * 3,
                    spacing_m=(step * 1e-6,) * 3,
                    c_grid_init={
                        "form": "linear_gradient",
                        "base_mM": 0.5,
                        "gradient_mM_per_m": [5e5, 0.0, 0.0],
                    },
                    bc_x=wall,
                    box_size_m=2e-6,
                    init_pos=(1e-6,) * 3,
                    overlap_mode=cfe.OVERLAP_PARTITIONED,
                    storage_mode=mode,
                    extra_ports=[
                        {
                            "id": "p1",
                            "outside_node": "port_1",
                            "initial_position_m": [3e-6, 1e-6, 1e-6],
                        }
                    ],
                )
                sp_adj = parse_spec(raw_adj)
                m_adj = get_model(sp_adj.model)
                st_adj, p_adj = m_adj.initial_values(sp_adj)
                ctrl_adj = m_adj.CONTROL_TYPE(
                    *(np.asarray(v)[0] for v in control_values(sp_adj, [0.0]))
                )
                op_adj = next(o for o in m_adj.operators if o.LAW_ID == cfe.LAW_ID)
                if compiled_ev is None:
                    compiled_ev = jax.jit(
                        lambda s, c, p_, _op=op_adj: _op.event(s, c, p_, xp=jnp)
                    )
                np_after, ok_np = op_adj.event(st_adj, ctrl_adj, p_adj, xp=np)
                jx_after, ok_jx = compiled_ev(st_adj, ctrl_adj, p_adj)
                assert bool(ok_np) and bool(ok_jx)
                idx_np_ev = np.asarray(np_after.field_anchored_voxels)
                idx_jx_ev = np.asarray(jx_after.field_anchored_voxels)
                w_np_ev = np.asarray(np_after.field_anchored_weights)
                w_jx_ev = np.asarray(jx_after.field_anchored_weights)
                assert np.array_equal(idx_np_ev, idx_jx_ev)
                assert np.allclose(w_np_ev, w_jx_ev, rtol=0.0, atol=1e-15)
                assert np.all(np.count_nonzero(w_jx_ev, axis=1) == expected_support)
                assert np.allclose(
                    np.asarray(jx_after.field_stage_volume_scale), [1.0, 1.0], rtol=1e-14, atol=0.0
                )
                assert np.allclose(
                    np.asarray(jx_after.field_sampled_concentration_mM)[0],
                    [1.0, 2.0],
                    rtol=1e-14,
                    atol=0.0,
                )
                assert np.allclose(
                    np.asarray(jx_after.field_stage_in_amount_fmol)[0],
                    [0.008, 0.016],
                    rtol=1e-14,
                    atol=0.0,
                )

    # Non-dyadic dx boundary alignment (where x * (1 / dx) differs from IEEE x / dx by 1 ULP).
    nd_dx = np.array([3e-6, 0.49e-6, 1.1e-6], dtype=np.float64)
    nd_sz = np.array([[6e-6, 0.98e-6, 2.2e-6]], dtype=np.float64)
    nd_pos = np.array([[14.0 * 3e-6, 12.0 * 0.49e-6, 2.2e-6]], dtype=np.float64)
    nd_per = np.array([True, True, False], dtype=bool)
    nd_kinds = np.array([cg.FOOTPRINT_BOX], dtype=np.int64)
    nd_sig = np.ones(1, dtype=np.float64)
    idx_nd_np, w_nd_np = cg.compute_stencils(
        nd_pos, low, nd_dx, (16, 16, 4), nd_per, nd_kinds, nd_sig, 27,
        box_sizes_m=nd_sz, box_span_xyz=(3, 3, 3), xp=np,
    )
    j_nd = jax.jit(
        lambda p, d, pr, s: cg.compute_stencils(
            p, jnp.asarray(low), d, (16, 16, 4), pr, jnp.asarray(nd_kinds),
            jnp.asarray(nd_sig), 27, box_sizes_m=s, box_span_xyz=(3, 3, 3), xp=jnp,
        )
    )
    idx_nd_jx, w_nd_jx = j_nd(
        jnp.asarray(nd_pos), jnp.asarray(nd_dx), jnp.asarray(nd_per), jnp.asarray(nd_sz)
    )
    assert np.array_equal(idx_nd_np, np.asarray(idx_nd_jx))
    assert np.allclose(w_nd_np, np.asarray(w_nd_jx), rtol=0.0, atol=1e-15)

    # Partial jax.vmap over pos_m with unbatched dx_m preserves IEEE 754 division.
    v_nd = jax.jit(
        jax.vmap(
            lambda p, d, pr, s: cg.compute_stencils(
                p, jnp.asarray(low), d, (16, 16, 4), pr, jnp.asarray(nd_kinds),
                jnp.asarray(nd_sig), 27, box_sizes_m=s, box_span_xyz=(3, 3, 3), xp=jnp,
            ),
            in_axes=(0, None, None, None),
        )
    )
    idx_nd_v, w_nd_v = v_nd(
        jnp.stack([jnp.asarray(nd_pos), jnp.asarray(nd_pos)]),
        jnp.asarray(nd_dx), jnp.asarray(nd_per), jnp.asarray(nd_sz),
    )
    assert np.array_equal(np.asarray(idx_nd_v)[0], idx_nd_np)
    assert np.array_equal(np.asarray(w_nd_v)[0], w_nd_np)

    # 9. External review Finding 2 (High): exact touching faces have 0.0 spurious overlap while
    #    a genuine -1 ULP penetration still produces positive overlap (NumPy == jax.jit, total &
    #    increment). Two 1.6x2x2 um boxes at x=1.2 um ([0.4, 2.0]) and a third at x=2.8 um
    #    ([2.0, 3.6]) on a 1 um uniform 2 mM grid (V_contact = 6.4e-3 pL -> 0.0128 fmol).
    eps64 = float(np.finfo(float).eps)
    sz_f2 = np.tile(np.array([[1.6e-6, 2.0e-6, 2.0e-6]], dtype=np.float64), (3, 1))
    v_c_f2 = cg.PL_PER_M3 * 1.6e-6 * 2.0e-6 * 2.0e-6
    v_vox_f2 = cg.PL_PER_M3 * 1e-6 * 1e-6 * 1e-6
    rho_f2 = np.full(3, v_c_f2 / v_vox_f2, dtype=np.float64)
    g_f2_tot = np.full((1, 4, 4, 6), 2.0e-3, dtype=np.float64)
    nb_f2 = np.array([1.5e-3], dtype=np.float64)
    dg_f2 = g_f2_tot - nb_f2[:, None, None, None]

    def _f2_kernel(pos_a):
        idx_k, w_k = cg.compute_stencils(
            pos_a,
            jnp.zeros(3, dtype=jnp.float64),
            jnp.full(3, 1e-6, dtype=jnp.float64),
            (6, 4, 4),
            jnp.zeros(3, dtype=bool),
            jnp.full(3, cg.FOOTPRINT_BOX, dtype=jnp.int64),
            jnp.ones(3, dtype=jnp.float64),
            27,
            box_sizes_m=jnp.asarray(sz_f2),
            box_span_xyz=(3, 3, 3),
            xp=jnp,
        )
        sig_k, _ = cg.compute_overlap_partitions(
            idx_k, w_k, 6 * 4 * 4, volume_ratios=jnp.asarray(rho_f2), xp=jnp
        )
        st_tot_k = cg.sample_ports_partitioned(
            jnp.asarray(g_f2_tot), idx_k, w_k, sig_k, volume_ratios=jnp.asarray(rho_f2), xp=jnp
        )
        st_inc_k, _ = cg.sample_ports_partitioned_increment(
            jnp.asarray(dg_f2),
            jnp.asarray(nb_f2),
            idx_k,
            w_k,
            sig_k,
            volume_ratios=jnp.asarray(rho_f2),
            xp=jnp,
        )
        return idx_k, w_k, sig_k, st_tot_k, st_inc_k

    j_f2_ker = jax.jit(_f2_kernel)
    for x3_val, expect_overlap in (
        (2.8e-6, False),
        (float(np.nextafter(2.8e-6, -np.inf)), True),
        (float(np.nextafter(2.8e-6, np.inf)), False),
    ):
        pos_f2 = np.array(
            [[1.2e-6, 1.0e-6, 1.0e-6], [1.2e-6, 1.0e-6, 1.0e-6], [x3_val, 1.0e-6, 1.0e-6]],
            dtype=np.float64,
        )
        idx_2j, w_2j, sig_2j, tot_2j, inc_2j = j_f2_ker(jnp.asarray(pos_f2))
        for st_f2 in (cfe.STORAGE_TOTAL, cfe.STORAGE_INCREMENT):
            raw_f2 = _make_box_world_raw(
                grid_shape=(6, 4, 4),
                spacing_m=(1e-6, 1e-6, 1e-6),
                box_size_m=[1.6e-6, 2.0e-6, 2.0e-6],
                c_cell=2.0,
                c_grid_init={"form": "uniform", "concentration_mM": 2.0},
                init_pos=(1.2e-6, 1.0e-6, 1.0e-6),
                overlap_mode=cfe.OVERLAP_PARTITIONED,
                storage_mode=st_f2,
                extra_ports=[
                    {
                        "id": "p1",
                        "outside_node": "port_1",
                        "initial_position_m": [1.2e-6, 1.0e-6, 1.0e-6],
                    },
                    {
                        "id": "p2",
                        "outside_node": "port_2",
                        "initial_position_m": [x3_val, 1.0e-6, 1.0e-6],
                    },
                ],
            )
            sp_f2 = parse_spec(raw_f2)
            m_f2 = get_model(sp_f2.model)
            st_f2_0, p_f2 = m_f2.initial_values(sp_f2)
            ctrl_f2 = m_f2.CONTROL_TYPE(
                *(np.asarray(v)[0] for v in control_values(sp_f2, [0.0]))
            )
            op_f2 = next(o for o in m_f2.operators if o.LAW_ID == cfe.LAW_ID)
            ev_f2_np, ok_f2_np = op_f2.event(st_f2_0, ctrl_f2, p_f2, xp=np)
            assert bool(ok_f2_np)
            idx_f2 = np.asarray(ev_f2_np.field_anchored_voxels)
            w_f2 = np.asarray(ev_f2_np.field_anchored_weights)
            sig_f2 = np.asarray(ev_f2_np.field_stage_volume_scale)
            assert np.array_equal(idx_f2, np.asarray(idx_2j))
            assert np.array_equal(w_f2, np.asarray(w_2j))
            assert np.array_equal(sig_f2, np.asarray(sig_2j))
            w_b3_x1 = float(np.sum(w_f2[2, (idx_f2[2] % 6) == 1]))
            staged_b3 = float(np.asarray(ev_f2_np.field_stage_in_amount_fmol)[0, 2])
            staged_2j = float(
                np.asarray(tot_2j if st_f2 == cfe.STORAGE_TOTAL else inc_2j)[0, 2]
            )
            if expect_overlap:
                assert w_b3_x1 > 0.0
                assert np.allclose(sig_f2, [0.5, 0.5, 0.5], rtol=1e-13, atol=0.0)
                assert np.isclose(staged_b3, 0.0064, rtol=1e-13, atol=0.0)
                assert np.isclose(staged_2j, 0.0064, rtol=1e-13, atol=0.0)
            else:
                assert w_b3_x1 == 0.0
                assert np.allclose(sig_f2, [0.5, 0.5, 1.0], rtol=1e-13, atol=0.0)
                assert np.isclose(staged_b3, 0.0128, rtol=1e-13, atol=0.0)
                assert np.isclose(staged_2j, 0.0128, rtol=1e-13, atol=0.0)

    # 10. External review Finding 3 (Medium): translating a 2 um cube by 100..10000 grid cells
    #     on a 1 um uniform 2 mM grid preserves f_max - 1 <= 2 ULPs and accepts valid zero-transfer
    #     steps on both total and increment storage (host NumPy and compiled CPU JAX).
    rho_f3 = jnp.array([8.0], dtype=jnp.float64)
    g_f3_j = jnp.full((1, 4, 4, 10040), 2.0e-3, dtype=jnp.float64)
    nb_f3_j = jnp.array([2.0e-3], dtype=jnp.float64)
    dg_f3_j = jnp.zeros((1, 4, 4, 10040), dtype=jnp.float64)

    def _f3_kernel(p_arr):
        idx_k, w_k = cg.compute_stencils(
            p_arr,
            jnp.zeros(3, dtype=jnp.float64),
            jnp.full(3, 1e-6, dtype=jnp.float64),
            (10040, 4, 4),
            jnp.zeros(3, dtype=bool),
            jnp.array([cg.FOOTPRINT_BOX], dtype=jnp.int64),
            jnp.ones(1, dtype=jnp.float64),
            27,
            box_sizes_m=jnp.full((1, 3), 2e-6, dtype=jnp.float64),
            box_span_xyz=(3, 3, 3),
            xp=jnp,
        )
        n_in_k = cg.sample_ports(g_f3_j, idx_k, w_k, volume_ratios=rho_f3, xp=jnp)
        _, _, _, _, ok_tot_k = cg.unstage_ports(
            g_f3_j, idx_k, w_k, n_in_k, n_in_k, 1e-3, 310.0, volume_ratios=rho_f3, xp=jnp
        )
        _, _, _, _, ok_inc_k = cg.unstage_ports_increment(
            dg_f3_j,
            nb_f3_j,
            idx_k,
            w_k,
            n_in_k,
            jnp.zeros_like(n_in_k),
            1e-3,
            310.0,
            volume_ratios=rho_f3,
            xp=jnp,
        )
        return idx_k, w_k, ok_tot_k, ok_inc_k

    j_f3_ker = jax.jit(_f3_kernel)
    for x_um in (27.2, 127.2, 127.5, 1027.2, 10027.2):
        p_f3 = np.array([[x_um * 1e-6, 2.0e-6, 2.0e-6]], dtype=np.float64)
        idx_3np, w_3np = cg.compute_stencils(
            p_f3, low, dx1, (10040, 4, 4), per_f,
            np.array([cg.FOOTPRINT_BOX], dtype=np.int64), np.ones(1), 27,
            box_sizes_m=np.full((1, 3), 2e-6), box_span_xyz=(3, 3, 3), xp=np,
        )
        idx_3jx, w_3jx, ok_3tot_jx, ok_3inc_jx = j_f3_ker(jnp.asarray(p_f3))
        assert bool(ok_3tot_jx) and bool(ok_3inc_jx)
        assert np.array_equal(idx_3np, np.asarray(idx_3jx))
        assert np.array_equal(w_3np, np.asarray(w_3jx))
        assert abs(float(np.sum(w_3np[0])) - 1.0) <= 2.0 * eps64
        assert float(np.max(8.0 * w_3np[0])) - 1.0 <= 2.0 * eps64
    for st_f3 in (cfe.STORAGE_TOTAL, cfe.STORAGE_INCREMENT):
        for x_um in (27.2, 127.2, 127.5, 1027.2, 10027.2):
            nx_f3 = int(x_um) + 5
            raw_f3 = _make_box_world_raw(
                grid_shape=(nx_f3, 4, 4),
                spacing_m=(1e-6, 1e-6, 1e-6),
                box_size_m=2.0e-6,
                c_cell=2.0,
                c_grid_init={"form": "uniform", "concentration_mM": 2.0},
                init_pos=(x_um * 1e-6, 2.0e-6, 2.0e-6),
                diffusivity=0.0,
                permeability=1e-7,
                k_exch=1,
                dt=1e-2,
                end=1e-2,
                overlap_mode=cfe.OVERLAP_DISJOINT,
                storage_mode=st_f3,
            )
            sp_f3 = parse_spec(raw_f3)
            m_f3 = get_model(sp_f3.model)
            st_f3_0, p_f3_l = m_f3.initial_values(sp_f3)
            ctrl_f3 = m_f3.CONTROL_TYPE(
                *(np.asarray(v)[0] for v in control_values(sp_f3, [0.0]))
            )
            op_f3 = next(o for o in m_f3.operators if o.LAW_ID == cfe.LAW_ID)
            s1_np, o1_np = op_f3.event(st_f3_0, ctrl_f3, p_f3_l, xp=np)
            s2_np, o2_np = op_f3.half_step(s1_np, 0.005, ctrl_f3, p_f3_l, xp=np)
            s3_np, o3_np = op_f3.half_step(s2_np, 0.005, ctrl_f3, p_f3_l, xp=np)
            assert bool(o1_np) and bool(o2_np) and bool(o3_np)
            f_max_3 = float(np.max(8.0 * np.asarray(s1_np.field_anchored_weights)[0]))
            assert f_max_3 - 1.0 <= 2.0 * eps64

    # 11. External review Finding 5 (Medium/Scaling): O(PK log PK) footprints_overlap (including
    #     within-port duplicates, NaN/zero weights, negative indices, and vmap) + skipping
    #     disabled overlap checks in buffered events keeps peak allocation O(PK) (< 2 MiB).
    import tracemalloc

    from cells.laws.electrochemistry import CHARGE_PER_FMOL

    j_ov_chk = jax.jit(lambda i, w: cg.footprints_overlap(i, w, xp=jnp))
    v_ov_chk = jax.jit(jax.vmap(lambda i, w: cg.footprints_overlap(i, w, xp=jnp)))
    for idx_c, w_c, expect_ov in (
        (
            np.array([[5, 5, 5], [6, 6, 7]], dtype=np.int64),
            np.array([[0.5, 0.3, 0.2], [0.4, 0.4, 0.2]]),
            False,
        ),
        (np.array([[5, 6], [5, 7]], dtype=np.int64), np.array([[0.5, 0.5], [0.0, 1.0]]), False),
        (np.array([[5, 6], [5, 7]], dtype=np.int64), np.array([[0.5, 0.5], [np.nan, 1.0]]), False),
        (np.array([[5, 6], [5, 7]], dtype=np.int64), np.array([[0.5, 0.5], [0.5, 0.5]]), True),
        (np.array([[-3, -1], [-2, -1]], dtype=np.int64), np.array([[0.5, 0.5], [0.5, 0.5]]), True),
    ):
        assert bool(cg.footprints_overlap(idx_c, w_c, xp=np)) is expect_ov
        assert bool(j_ov_chk(jnp.asarray(idx_c), jnp.asarray(w_c))) is expect_ov
    assert np.array_equal(
        np.asarray(
            v_ov_chk(
                jnp.array([[[0, 1], [2, 3]], [[0, 1], [1, 3]]], dtype=jnp.int64),
                jnp.ones((2, 2, 2), dtype=jnp.float64),
            )
        ),
        [False, True],
    )
    for p_mem, cap_mb in ((8, 1.0), (32, 2.0)):
        idx_m = np.arange(p_mem * 512, dtype=np.int64).reshape(p_mem, 512)
        w_m = np.full((p_mem, 512), 1.0 / 512.0, dtype=np.float64)
        tracemalloc.start()
        ov_m = bool(cg.footprints_overlap(idx_m, w_m, xp=np))
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert not ov_m
        assert peak_b < cap_mb * 1024 * 1024

    pos_b8 = [
        [4.0e-6 + (i % 2) * 8.0e-6, 4.0e-6 + ((i // 2) % 2) * 8.0e-6, 4.0e-6 + (i // 4) * 8.0e-6]
        for i in range(8)
    ]
    raw_b8 = _fr84_phase2b_raw(
        buffered_outside=True,
        buffered_cell=False,
        n_cells=8,
        overlap_mode=cfe.OVERLAP_PARTITIONED,
        grid_shape=(16, 16, 16),
        spacing_m=(1e-6, 1e-6, 1e-6),
        d_h=0.0,
        d_b=0.0,
        leak_perm=1e-6,
        with_rotor=False,
        k_exch=1,
        dt=1e-3,
        n_steps=1,
        initial_positions=pos_b8,
    )
    v_c7 = 1e15 * (7.0e-6**3)
    val_b8 = {s["id"]: s["valence"] for s in raw_b8["model"]["species"]}
    for ext_b8 in raw_b8["model"]["extracellular"]:
        old_ve8 = float(ext_b8["volume_pL"])
        ext_b8["volume_pL"] = v_c7
        ext_b8["initial_amount_fmol"] = {
            k: v * (v_c7 / old_ve8) for k, v in ext_b8["initial_amount_fmol"].items()
        }
        q_ext8 = float(ext_b8["initial_charge_C"]) / CHARGE_PER_FMOL
        ext_b8["fixed_charge_equivalent_fmol"] = q_ext8 - sum(
            val_b8[s] * ext_b8["initial_amount_fmol"][s] for s in val_b8
        )
    cfe_b8 = next(o for o in raw_b8["model"]["operators"] if o["law"] == cfe.LAW_ID)
    for pt_b8 in cfe_b8["ports"]:
        pt_b8["footprint"] = {"law": "box", "size_m": 7.0e-6}
    for st_b8_mode in (cfe.STORAGE_TOTAL, cfe.STORAGE_INCREMENT):
        cfe_b8["grid"]["storage_mode"] = st_b8_mode
        sp_b8 = parse_spec(raw_b8)
        m_b8 = get_model(sp_b8.model)
        st_b8, p_b8 = m_b8.initial_values(sp_b8)
        ctrl_b8 = m_b8.CONTROL_TYPE(*(np.asarray(v)[0] for v in control_values(sp_b8, [0.0])))
        op_b8 = next(o for o in m_b8.operators if o.LAW_ID == cfe.LAW_ID)
        assert st_b8.field_anchored_voxels.shape == (8, 512)
        for enforce_flag in (False, True):
            p_cur8 = p_b8._replace(field_enforce_disjoint=np.asarray(enforce_flag, dtype=bool))
            tracemalloc.start()
            _, ok_b8 = op_b8.event(st_b8, ctrl_b8, p_cur8, xp=np)
            _, peak_b8 = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            assert bool(ok_b8)
            assert peak_b8 < 2.0 * 1024 * 1024
    # Overlapping ports refused when field_enforce_disjoint=True, admitted when False (NP & JIT)
    # on a compact P=2 buffered world so Tier-1 compilation stays < 3 s.
    raw_b2 = _fr84_phase2b_raw(
        buffered_outside=True,
        buffered_cell=False,
        n_cells=2,
        overlap_mode=cfe.OVERLAP_PARTITIONED,
        grid_shape=(4, 4, 4),
        spacing_m=(1e-6, 1e-6, 1e-6),
        d_h=0.0,
        d_b=0.0,
        leak_perm=1e-6,
        with_rotor=False,
        k_exch=1,
        dt=1e-3,
        n_steps=1,
        initial_positions=[[1.5e-6, 2.0e-6, 2.0e-6], [2.5e-6, 2.0e-6, 2.0e-6]],
    )
    sp_b2 = parse_spec(raw_b2)
    m_b2 = get_model(sp_b2.model)
    st_b2, p_b2 = m_b2.initial_values(sp_b2)
    ctrl_b2 = m_b2.CONTROL_TYPE(*(np.asarray(v)[0] for v in control_values(sp_b2, [0.0])))
    ctrl_b2_ov = ctrl_b2._replace(
        field_port_anchor_position_m=np.tile(np.array([[1.5e-6, 2.0e-6, 2.0e-6]]), (2, 1))
    )
    op_b2 = next(o for o in m_b2.operators if o.LAW_ID == cfe.LAW_ID)
    j_ev_b2 = jax.jit(lambda s, c, p_: op_b2.event(s, c, p_, xp=jnp))
    for enforce_flag, expect_ok in ((False, True), (True, False)):
        p_cur2 = p_b2._replace(field_enforce_disjoint=np.asarray(enforce_flag, dtype=bool))
        _, ok_ov_np = op_b2.event(st_b2, ctrl_b2_ov, p_cur2, xp=np)
        _, ok_ov_jx = j_ev_b2(st_b2, ctrl_b2_ov, p_cur2)
        assert bool(ok_ov_np) is expect_ok and bool(ok_ov_jx) is expect_ok


def test_physical_contact_box_competition_and_unstaging_closure():
    """Change 3 Group 3: Law A* generalized competition & unstaging closure across neutral and
    buffered, total and increment (including 55,000 mM Water) kernels at rho=8 (2 um cubes on
    1 um mesh), checking isolated cubes, boundary-sharing physically disjoint cubes (sigma=1),
    coincident/overlapping cubes (sigma=1/D_max, 0-ULP permutation invariance), and NumPy == jax.jit."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe

    shape = (8, 6, 6)
    nx, ny, nz = shape
    n_vox = nx * ny * nz
    dx = np.full(3, 1e-6, dtype=np.float64)
    low = np.zeros(3, dtype=np.float64)
    per = np.zeros(3, dtype=bool)
    v_vox = 1e-3  # 1 um^3 in pL
    v_contact = 8e-3  # 2 um^3 in pL
    temp = 310.0

    # Steep 100x spatial gradient across the 8 um x-axis (0.1 mM -> 10.0 mM) + 55,000 mM Water row
    xs = np.linspace(0.0, 1.0, nx)
    ys = np.linspace(0.0, 1.0, ny)
    zs = np.linspace(0.0, 1.0, nz)
    grad_c = 0.1 * (100.0 ** xs[None, None, :]) * (1.0 + 0.5 * ys[None, :, None]) * (1.0 + 0.3 * zs[:, None, None])
    water_c = 55000.0 + 1e-3 * xs[None, None, :] - 5e-4 * ys[None, :, None] + 0.0 * zs[:, None, None]
    grid_2sp = np.stack([grad_c * v_vox, water_c * v_vox], axis=0)
    n_base_2sp = np.array([1.0 * v_vox, 55000.0 * v_vox], dtype=np.float64)
    d_grid_2sp = grid_2sp - n_base_2sp[:, None, None, None]

    def _box_stencils(positions):
        p_arr = np.asarray(positions, dtype=np.float64)
        p_cnt = p_arr.shape[0]
        return cg.compute_stencils(
            p_arr,
            low,
            dx,
            shape,
            per,
            np.full(p_cnt, cg.FOOTPRINT_BOX, dtype=np.int64),
            np.ones(p_cnt),
            27,
            box_sizes_m=np.full((p_cnt, 3), 2e-6),
            box_span_xyz=(3, 3, 3),
            xp=np,
        )

    # 1. Isolated 2 um cube on 1 um mesh (aligned & half-shifted): sigma == 1, Phase 1 + 2a total/inc closure
    for pos_iso in ([[2.0e-6, 2.0e-6, 2.0e-6]], [[2.5e-6, 2.5e-6, 2.5e-6]]):
        idx, w = _box_stencils(pos_iso)
        rho = np.array([8.0], dtype=np.float64)
        sig, d_vox = cg.compute_overlap_partitions(idx, w, n_vox, volume_ratios=rho, xp=np)
        assert np.allclose(sig, [1.0], rtol=0.0, atol=1e-15)
        assert float(np.max(d_vox)) <= 1.0 + 4.0 * np.finfo(float).eps

        n_in = cg.sample_ports(grid_2sp, idx, w, volume_ratios=rho, xp=np)
        # Deep uptake on species 0 (90% depleted) & strong secretion on species 0 (+400%), tiny Water change
        for frac0 in (0.10, 5.0):
            n_out = n_in.copy()
            n_out[0, 0] = n_in[0, 0] * frac0
            n_out[1, 0] = n_in[1, 0] - 1e-6  # tiny 1e-6 fmol Water uptake on 440 fmol stock!
            ds = n_in - n_out

            # Phase 1 disjoint unstage_ports
            g1, q1, df1, _, ok1 = cg.unstage_ports(grid_2sp, idx, w, n_in, n_out, v_vox, temp, volume_ratios=rho, xp=np)
            assert bool(ok1) and float(q1[0]) >= -cg.HEAT_FLOOR_PJ
            assert np.allclose(np.sum(g1 - grid_2sp, axis=(1, 2, 3)) + np.sum(ds, axis=1), 0.0, atol=1e-13)
            df_grid1 = float(np.sum(cg.ideal_dF_endpoints_pJ(grid_2sp, g1, v_vox, temp, xp=np)))
            assert abs(df_grid1 - float(df1[0]) + float(q1[0])) < 1e-12

            # Phase 2a overlapping total & increment (including Water precision!)
            g2, q2, df2, _, sd2, ok2 = cg.unstage_ports_overlapping(
                grid_2sp, idx, w, sig, n_in, n_out, v_vox, temp, volume_ratios=rho, xp=np
            )
            d2, q2i, df2i, _, sd2i, ok2i = cg.unstage_ports_overlapping_increment(
                d_grid_2sp, n_base_2sp, idx, w, sig, n_in, ds, v_vox, temp, volume_ratios=rho, xp=np
            )
            assert bool(ok2) and bool(ok2i)
            assert np.allclose(g2, g1, rtol=1e-14, atol=1e-15)
            assert np.allclose(q2, q1, rtol=1e-13, atol=1e-15)
            assert np.allclose(df2, df1, rtol=1e-13, atol=1e-15)
            assert np.allclose(n_base_2sp[:, None, None, None] + d2, g2, rtol=1e-14, atol=1e-14)
            assert np.allclose(np.sum(sd2, axis=2), ds, rtol=1e-14, atol=1e-15)
            assert np.allclose(sd2i, sd2, rtol=1e-13, atol=1e-14)
            df_grid2i = float(
                np.sum(cg.ideal_dF_increment_change_pJ(n_base_2sp[:, None, None, None], d_grid_2sp, d2, v_vox, temp, xp=np))
            )
            assert abs(df_grid2i - float(df2i[0]) + float(q2i[0])) < 1e-12

            # Phase 1 increment unstage_ports_increment
            d1i, q1i, df1i, _, ok1i = cg.unstage_ports_increment(
                d_grid_2sp, n_base_2sp, idx, w, n_in, ds, v_vox, temp, volume_ratios=rho, xp=np
            )
            assert bool(ok1i) and np.allclose(d1i, d2, rtol=1e-14, atol=1e-15)
            assert np.allclose(q1i, q2i, rtol=1e-14, atol=1e-15)

    # 2. Two physically disjoint 2 um cubes sharing boundary 1 um voxels (x in [0.5,2.5] & [2.5,4.5]):
    #    share voxel plane i_x=2 (each 0.5 um overlap -> D_v <= 1.0 -> sigma_0 == sigma_1 == 1.0!)
    idx_sh, w_sh = _box_stencils([[1.5e-6, 2.5e-6, 2.5e-6], [3.5e-6, 2.5e-6, 2.5e-6]])
    rho2 = np.array([8.0, 8.0], dtype=np.float64)
    assert bool(cg.footprints_overlap(idx_sh, w_sh, xp=np))  # share voxel index i_x=2
    sig_sh, d_sh = cg.compute_overlap_partitions(idx_sh, w_sh, n_vox, volume_ratios=rho2, xp=np)
    assert np.allclose(sig_sh, [1.0, 1.0], rtol=0.0, atol=1e-15)
    assert float(np.max(d_sh)) <= 1.0 + 4.0 * np.finfo(float).eps

    # 3. Two & four overlapping 2 um cubes: coincident (sigma=1/2, 1/4) + partial overlap + 0-ULP permutation + jax.jit
    idx_c2, w_c2 = _box_stencils([[2.5e-6, 2.5e-6, 2.5e-6], [2.5e-6, 2.5e-6, 2.5e-6]])
    sig_c2, _ = cg.compute_overlap_partitions(idx_c2, w_c2, n_vox, volume_ratios=rho2, xp=np)
    assert np.allclose(sig_c2, [0.5, 0.5], rtol=0.0, atol=1e-15)

    idx_c4, w_c4 = _box_stencils([[2.5e-6, 2.5e-6, 2.5e-6]] * 4)
    sig_c4, _ = cg.compute_overlap_partitions(idx_c4, w_c4, n_vox, volume_ratios=np.full(4, 8.0), xp=np)
    assert np.allclose(sig_c4, np.full(4, 0.25), rtol=0.0, atol=1e-15)

    # Partial overlap of 3 cubes with uptake, secretion, and mixed fluxes + 0-ULP permutation invariance
    pos_ov = [[2.2e-6, 2.5e-6, 2.5e-6], [3.0e-6, 2.8e-6, 2.5e-6], [2.6e-6, 2.5e-6, 3.1e-6]]
    idx_ov, w_ov = _box_stencils(pos_ov)
    rho3 = np.full(3, 8.0, dtype=np.float64)
    sig_ov, d_ov = cg.compute_overlap_partitions(idx_ov, w_ov, n_vox, volume_ratios=rho3, xp=np)
    assert np.all((sig_ov > 0.0) & (sig_ov < 1.0))
    # Verify total active occupancy fraction F_tilde_v <= 1 everywhere!
    f_tilde = np.zeros(n_vox, dtype=np.float64)
    for p_i in range(3):
        np.add.at(f_tilde, idx_ov[p_i], sig_ov[p_i] * rho3[p_i] * w_ov[p_i])
    assert float(np.max(f_tilde)) <= 1.0 + 16.0 * np.finfo(float).eps

    n_in_ov = cg.sample_ports_partitioned(grid_2sp, idx_ov, w_ov, sig_ov, volume_ratios=rho3, xp=np)
    n_out_ov = n_in_ov * np.array([[0.3, 2.4, 0.7], [1.0 - 1e-9, 1.0 + 2e-9, 1.0 - 5e-10]])
    ds_ov = n_in_ov - n_out_ov
    g_ov, q_ov, df_ov, _, sd_ov, ok_ov = cg.unstage_ports_overlapping(
        grid_2sp, idx_ov, w_ov, sig_ov, n_in_ov, n_out_ov, v_vox, temp, volume_ratios=rho3, xp=np
    )
    assert bool(ok_ov) and np.all(q_ov >= -cg.HEAT_FLOOR_PJ)
    assert np.allclose(np.sum(g_ov - grid_2sp, axis=(1, 2, 3)) + np.sum(ds_ov, axis=1), 0.0, atol=1e-13)
    df_grid_ov = float(np.sum(cg.ideal_dF_endpoints_pJ(grid_2sp, g_ov, v_vox, temp, xp=np)))
    assert abs(df_grid_ov - float(np.sum(df_ov)) + float(np.sum(q_ov))) < 1e-12

    # Increment + jax.jit parity
    j_unstage_inc = jax.jit(
        lambda dg, nb, i_a, w_a, s_a, ni, ds_a, r_a: cg.unstage_ports_overlapping_increment(
            dg, nb, i_a, w_a, s_a, ni, ds_a, v_vox, temp, volume_ratios=r_a, xp=jnp
        )
    )
    d_ov_np, q_ov_i, df_ov_i, _, sd_ov_i, ok_ov_i = cg.unstage_ports_overlapping_increment(
        d_grid_2sp, n_base_2sp, idx_ov, w_ov, sig_ov, n_in_ov, ds_ov, v_vox, temp, volume_ratios=rho3, xp=np
    )
    d_ov_j, q_ov_j, df_ov_j, _, sd_ov_j, ok_ov_j = j_unstage_inc(
        jnp.asarray(d_grid_2sp), jnp.asarray(n_base_2sp), jnp.asarray(idx_ov), jnp.asarray(w_ov),
        jnp.asarray(sig_ov), jnp.asarray(n_in_ov), jnp.asarray(ds_ov), jnp.asarray(rho3),
    )
    assert bool(ok_ov_i) and bool(ok_ov_j)
    assert np.allclose(n_base_2sp[:, None, None, None] + d_ov_np, g_ov, rtol=1e-14, atol=1e-14)
    assert np.allclose(d_ov_np, np.asarray(d_ov_j), rtol=1e-14, atol=1e-15)
    assert np.allclose(q_ov_i, np.asarray(q_ov_j), rtol=1e-13, atol=1e-15)
    assert np.allclose(df_ov_i, np.asarray(df_ov_j), rtol=1e-13, atol=1e-15)
    df_grid_ovi = float(
        np.sum(cg.ideal_dF_increment_change_pJ(n_base_2sp[:, None, None, None], d_grid_2sp, d_ov_np, v_vox, temp, xp=np))
    )
    assert abs(df_grid_ovi - float(np.sum(df_ov_i)) + float(np.sum(q_ov_i))) < 1e-12

    # 0-ULP port permutation invariance on overlapping cubes!
    perm = [2, 0, 1]
    idx_p, w_p = idx_ov[perm], w_ov[perm]
    sig_p, _ = cg.compute_overlap_partitions(idx_p, w_p, n_vox, volume_ratios=rho3[perm], xp=np)
    assert np.array_equal(sig_p, sig_ov[perm])
    g_p, q_p, df_p, _, _, ok_p = cg.unstage_ports_overlapping(
        grid_2sp, idx_p, w_p, sig_p, n_in_ov[:, perm], n_out_ov[:, perm], v_vox, temp,
        volume_ratios=rho3[perm], xp=np,
    )
    assert bool(ok_p)
    assert np.array_equal(g_p, g_ov)
    assert np.array_equal(q_p, q_ov[perm])
    assert np.array_equal(df_p, df_ov[perm])

    # 4. Buffered Phase 2b total & increment unstaging closure at rho=8 (isolated + overlapping, NumPy == jax.jit)
    raw_b = _fr84_phase2b_raw(buffered_outside=True, n_cells=1, grid_shape=shape, spacing_m=(1e-6, 1e-6, 1e-6))
    sp_b = parse_spec(raw_b)
    _, p_b = get_model(sp_b.model).initial_values(sp_b)
    bp = cfe._closure_params_from_layout(p_b)
    # Build 2-species [H_tot, B_tot] grid with strong spatial gradients
    h_free_g = 1e-4 * (1.0 + 3.0 * xs[None, None, :] + 0.5 * ys[None, :, None] + 0.0 * zs[:, None, None])
    b_tot_g = 1.0 * (1.0 + 0.8 * xs[None, None, :] + 0.0 * ys[None, :, None] + 0.4 * zs[:, None, None])
    k_b = float(bp.k_mM[0])
    h_tot_g = h_free_g + b_tot_g * h_free_g / (h_free_g + k_b)
    g_buf = np.stack([h_tot_g * v_vox, b_tot_g * v_vox], axis=0)
    nb_buf = np.array([float(np.mean(g_buf[0])), float(np.mean(g_buf[1]))], dtype=np.float64)
    dg_buf = g_buf - nb_buf[:, None, None, None]
    u0_buf, _, _, ok_u0 = cg.solve_buffered_equilibrium(
        g_buf[0:1].reshape((1, -1)) / v_vox, g_buf[1:2].reshape((1, -1)) / v_vox, bp, xp=np
    )
    assert bool(np.all(ok_u0))

    n_in_b = cg.sample_ports_partitioned(g_buf, idx_ov, w_ov, sig_ov, volume_ratios=rho3, xp=np)
    # Perturb H_tot (uptake on p0, secretion on p1, mild uptake on p2) keeping B_tot positive
    n_out_b = n_in_b.copy()
    n_out_b[0, :] *= np.array([0.85, 1.15, 0.92])
    n_out_b[1, :] *= np.array([0.95, 1.05, 1.0])
    ds_b = n_in_b - n_out_b

    gb1, qb1, dfb1, _, sdb1, okb1 = cg.unstage_ports_buffered(
        g_buf, idx_ov, w_ov, sig_ov, n_in_b, n_out_b, v_vox, temp, bp, volume_ratios=rho3, xp=np
    )
    dgb1, qbi1, dfbi1, _, sdbi1, okbi1 = cg.unstage_ports_buffered_increment(
        dg_buf, nb_buf, idx_ov, w_ov, sig_ov, n_in_b, ds_b, v_vox, temp, bp, volume_ratios=rho3, xp=np
    )
    j_buf_inc = jax.jit(
        lambda dg, nb, i_a, w_a, s_a, ni, ds_a, r_a: cg.unstage_ports_buffered_increment(
            dg, nb, i_a, w_a, s_a, ni, ds_a, v_vox, temp, bp, volume_ratios=r_a, xp=jnp
        )
    )
    dgb_j, qbi_j, dfbi_j, _, sdbi_j, okbi_j = j_buf_inc(
        jnp.asarray(dg_buf), jnp.asarray(nb_buf), jnp.asarray(idx_ov), jnp.asarray(w_ov),
        jnp.asarray(sig_ov), jnp.asarray(n_in_b), jnp.asarray(ds_b), jnp.asarray(rho3),
    )
    assert bool(okb1) and bool(okbi1) and bool(okbi_j)
    assert np.all(qb1 >= -cg.HEAT_FLOOR_PJ)
    assert np.allclose(np.sum(gb1 - g_buf, axis=(1, 2, 3)) + np.sum(ds_b, axis=1), 0.0, atol=1e-14)
    assert np.allclose(nb_buf[:, None, None, None] + dgb1, gb1, rtol=1e-14, atol=1e-15)
    assert np.allclose(dgb1, np.asarray(dgb_j), rtol=1e-14, atol=1e-15)
    assert np.allclose(qbi1, np.asarray(qbi_j), rtol=1e-13, atol=1e-15)
    assert np.allclose(dfbi1, np.asarray(dfbi_j), rtol=1e-13, atol=1e-15)
    assert np.allclose(sdb1, sdbi1, rtol=1e-13, atol=1e-15)
    df_grid_b, _, ok_dfb = cg.buffered_grid_free_energy_change_pJ(
        g_buf, gb1, u0_buf, v_vox, temp, bp, xp=np
    )
    assert bool(ok_dfb)
    assert abs(float(df_grid_b) - float(np.sum(dfb1)) + float(np.sum(qb1))) < 1e-12
    # Volume-gauge bridge evaluates cleanly on V_contact (v_port = 8e-3 pL)
    dpsi_t, _, ok_vt = cg.volume_gauge_bridge_diff_pJ(
        n_in_b, n_out_b, sig_ov, np.full(3, v_contact), temp, bp, xp=np
    )
    dpsi_i, _, ok_vi = cg.volume_gauge_bridge_diff_increment_pJ(
        n_in_b, ds_b, sig_ov, np.full(3, v_contact), temp, bp, xp=np
    )
    assert bool(np.all(ok_vt)) and bool(np.all(ok_vi))
    assert np.allclose(dpsi_t, dpsi_i, rtol=1e-13, atol=1e-15)

    # 5. Blocker-1 regression: non-dyadic (2 um on 0.75 um, rho=18.96, K=64) and large-rho
    #    (6 um on 1.0 um, rho=216, K=343) compensated proportional normalization keeps
    #    f_max - 1 <= 2 ULPs, isolated sigma == 1.0, and unstage_ports / unstage_ports_increment ok == True
    eps64 = float(np.finfo(float).eps)
    for box_l, dx_s, sh_hr, pos_hr, span_hr in (
        (2.0e-6, 0.75e-6, (6, 6, 6), [[2.25e-6, 2.25e-6, 2.25e-6]], (4, 4, 4)),
        (6.0e-6, 1.0e-6, (8, 8, 8), [[4.0e-6, 4.0e-6, 4.0e-6]], (7, 7, 7)),
    ):
        k_hr = span_hr[0] * span_hr[1] * span_hr[2]
        n_v_hr = sh_hr[0] * sh_hr[1] * sh_hr[2]
        v_vox_hr = cg.PL_PER_M3 * (dx_s**3)
        rho_val = (box_l / dx_s) ** 3
        rho_hr = np.array([rho_val], dtype=np.float64)
        idx_hr, w_hr = cg.compute_stencils(
            np.asarray(pos_hr, dtype=np.float64),
            low,
            np.full(3, dx_s, dtype=np.float64),
            sh_hr,
            per,
            np.array([cg.FOOTPRINT_BOX], dtype=np.int64),
            np.ones(1),
            k_hr,
            box_sizes_m=np.full((1, 3), box_l, dtype=np.float64),
            box_span_xyz=span_hr,
            xp=np,
        )
        assert abs(float(np.sum(w_hr[0])) - 1.0) <= 2.0 * eps64
        assert float(np.max(rho_val * w_hr[0])) - 1.0 <= 2.0 * eps64
        sig_hr, _ = cg.compute_overlap_partitions(idx_hr, w_hr, n_v_hr, volume_ratios=rho_hr, xp=np)
        assert abs(float(sig_hr[0]) - 1.0) <= 2.0 * eps64
        if box_l == 6.0e-6:
            assert float(sig_hr[0]) == 1.0
        xs_h = np.linspace(0.5, 2.5, sh_hr[0])
        g_hr = (xs_h[None, None, :] * np.ones((sh_hr[2], sh_hr[1], 1)) * v_vox_hr)[None]
        nb_hr = np.array([1.5 * v_vox_hr], dtype=np.float64)
        dg_hr = g_hr - nb_hr[:, None, None, None]
        n_in_hr = cg.sample_ports(g_hr, idx_hr, w_hr, volume_ratios=rho_hr, xp=np)
        for fac_hr in (0.4, 2.2):
            n_out_hr = n_in_hr * fac_hr
            ds_hr = n_in_hr - n_out_hr
            g_hr1, q_hr1, df_hr1, _, ok_hr1 = cg.unstage_ports(
                g_hr, idx_hr, w_hr, n_in_hr, n_out_hr, v_vox_hr, temp, volume_ratios=rho_hr, xp=np
            )
            dg_hr1, q_hri, df_hri, _, ok_hri = cg.unstage_ports_increment(
                dg_hr, nb_hr, idx_hr, w_hr, n_in_hr, ds_hr, v_vox_hr, temp, volume_ratios=rho_hr, xp=np
            )
            assert bool(ok_hr1) and bool(ok_hri)
            assert np.allclose(nb_hr[:, None, None, None] + dg_hr1, g_hr1, rtol=1e-13, atol=1e-15)
            df_g_hr = float(np.sum(cg.ideal_dF_endpoints_pJ(g_hr, g_hr1, v_vox_hr, temp, xp=np)))
            assert abs(df_g_hr - float(df_hr1[0]) + float(q_hr1[0])) < 1e-12
            assert np.isclose(float(q_hri[0]), float(q_hr1[0]), rtol=1e-12, atol=1e-15)


def test_physical_contact_one_cube_across_2um_and_1um_meshes_and_d148():
    """Change 3 Group 4 (fast Tier-1 host + D148 verification; compiled buffered+rotor
    run_windowed row_checks='device' + LiveMotorSession.advance_to live in Tier-3
    test_rotary_load_restart_part7.py): one physical 2 um cube contact across 2 um and 1 um
    meshes with the exact same single exterior node (volume_pL = 8e-3 pL), checking zero-flux
    equilibrium, identical active uptake & secretion trajectories (total, increment, buffered
    Phase 2b with K_exch=2), moving & overlapping 2 um cubes on 1 um mesh, dormant-port division
    buffered total & increment at rho=8, LiveMotorSession.sample_field_at 0-ULP parity +
    active/dormant wall-margin refusals, cell_growth dilute-cap invariance, and D148 static-absence."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    from cells.execution.live_session import LiveMotorSession
    from cells.execution.windows import WindowPolicy
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.operators import continuum_field_exchange as cfe

    def _run_coupled_host(spec):
        m = get_model(spec.model)
        st, p = m.initial_values(spec)
        dt_h = float(spec.execution.dt)
        n_st = round(float(spec.experiment.end_time) / dt_h)
        times = [round(k * dt_h, 10) for k in range(n_st + 1)]
        ctrls_all = control_values(spec, times)
        rows = [st]
        for k in range(n_st):
            ctrl = m.CONTROL_TYPE(*(np.asarray(v)[k] for v in ctrls_all))
            cur = st
            for op in m.events:
                if hasattr(m, "_event"):
                    cur, ok_e = m._event(op, cur, ctrl, p, xp=np)
                else:
                    cur, ok_e = op.event(cur, ctrl, p, xp=np)
                assert bool(ok_e), f"host event {k} failed"
            for op in m.splits:
                cur, ok_h1 = m._half_step(op, cur, 0.5 * dt_h, ctrl, p, xp=np)
                assert bool(ok_h1), f"host half1 {k} failed"
            moved, ok_in = m.inner.imex_step(
                m.inner.inner_state(cur),
                dt_h,
                m.control_view(ctrl, cur, p, xp=np),
                m.view(p, cur, xp=np),
                xp=np,
            )
            assert bool(ok_in), f"host inner imex {k} failed"
            cur = cur._replace(**moved._asdict())
            for op in reversed(m.splits):
                cur, ok_h2 = m._half_step(op, cur, 0.5 * dt_h, ctrl, p, xp=np)
                assert bool(ok_h2), f"host half2 {k} failed"
            st = cur
            rows.append(st)
        hist = m.STATE_TYPE(*(np.stack([getattr(r, f) for r in rows], axis=0) for f in m.STATE_TYPE._fields))
        diag = m.check_values(hist, spec, steps=np.arange(len(rows)), layout=p)
        return SimpleNamespace(history=hist, diagnostics=diag, layout=p, model=m)

    # 1. Uniform-field zero-flux equilibrium: exact 0.0 drift on BOTH 2 um and 1 um meshes
    for shape_m, dx_m in (((3, 3, 3), (2e-6, 2e-6, 2e-6)), ((6, 6, 6), (1e-6, 1e-6, 1e-6))):
        raw_eq = _make_box_world_raw(
            grid_shape=shape_m,
            spacing_m=dx_m,
            box_size_m=2e-6,
            c_cell=2.0,
            c_grid_init={"form": "uniform", "concentration_mM": 2.0},
            init_pos=(3e-6, 3e-6, 3e-6),
            permeability=1e-6,
            k_exch=2,
            dt=1e-2,
            end=4e-2,
        )
        res_eq = _run_coupled_host(parse_spec(raw_eq))
        assert float(np.max(np.abs(res_eq.history.amount_increment))) == 0.0
        assert float(np.max(np.abs(res_eq.history.field_debited_fmol))) == 0.0
        assert float(np.max(np.abs(res_eq.history.field_stencil_dissipated_energy_pJ))) == 0.0

    # 2. Uniform-field active uptake (c_cell=0.5 < 2.0) & secretion (c_cell=4.0 > 2.0) across 2 um vs 1 um
    #    with D=0, exact same exterior node o_p (8e-3 pL), across total & increment modes!
    for c_cell_v, ov_mode, st_mode in (
        (0.5, "disjoint_only", "total"),
        (4.0, "volume_partitioned", "total"),
        (0.5, "volume_partitioned", "increment"),
    ):
        raw_2 = _make_box_world_raw(
            grid_shape=(3, 3, 3),
            spacing_m=(2e-6, 2e-6, 2e-6),
            box_size_m=2e-6,
            c_cell=c_cell_v,
            c_grid_init={"form": "uniform", "concentration_mM": 2.0},
            init_pos=(3e-6, 3e-6, 3e-6),  # [2, 4]^3 = 1 voxel on 2 um mesh, 8 voxels on 1 um mesh
            diffusivity=0.0,
            permeability=5e-7,
            k_exch=2,
            dt=1e-2,
            end=4e-2,
            overlap_mode=ov_mode,
            storage_mode=st_mode,
        )
        raw_1 = _make_box_world_raw(
            grid_shape=(6, 6, 6),
            spacing_m=(1e-6, 1e-6, 1e-6),
            box_size_m=2e-6,
            c_cell=c_cell_v,
            c_grid_init={"form": "uniform", "concentration_mM": 2.0},
            init_pos=(3e-6, 3e-6, 3e-6),
            diffusivity=0.0,
            permeability=5e-7,
            k_exch=2,
            dt=1e-2,
            end=4e-2,
            overlap_mode=ov_mode,
            storage_mode=st_mode,
        )
        res_2 = _run_coupled_host(parse_spec(raw_2))
        res_1 = _run_coupled_host(parse_spec(raw_1))
        assert np.allclose(res_1.history.amount_increment, res_2.history.amount_increment, rtol=1e-13, atol=1e-15)
        assert np.allclose(
            res_1.history.extracellular_amount_increment,
            res_2.history.extracellular_amount_increment,
            rtol=1e-13,
            atol=1e-15,
        )
        assert np.allclose(
            res_1.history.field_sampled_concentration_mM,
            res_2.history.field_sampled_concentration_mM,
            rtol=1e-13,
            atol=1e-15,
        )
        assert np.allclose(
            res_1.history.field_post_exchange_concentration_mM,
            res_2.history.field_post_exchange_concentration_mM,
            rtol=1e-13,
            atol=1e-15,
        )
        assert np.allclose(res_1.history.field_debited_fmol, res_2.history.field_debited_fmol, rtol=1e-13, atol=1e-15)
        assert float(np.max(np.abs(res_1.history.field_debited_fmol))) > 1e-7
        assert float(np.max(np.abs(res_2.history.field_stencil_dissipated_energy_pJ))) == 0.0
        if st_mode == "total":
            assert float(np.max(np.abs(res_1.history.field_stencil_dissipated_energy_pJ))) == 0.0
        else:
            assert float(np.max(np.abs(res_1.history.field_stencil_dissipated_energy_pJ))) <= 1e-30
        assert res_2.diagnostics["max_energy_balance_error_pJ"] < 1e-12
        assert res_1.diagnostics["max_energy_balance_error_pJ"] < 1e-12
        assert res_2.diagnostics["max_field_grid_energy_error_pJ"] < 1e-12
        assert res_1.diagnostics["max_field_grid_energy_error_pJ"] < 1e-12

    # 3. Buffered Phase 2b + rotor across 2 um vs 1 um mesh (K_exch=2 mid-interval rows, host parity)
    def _buf_box_raw(shape_m, dx_m, *, with_rotor=False):
        raw_b = _fr84_phase2b_raw(
            buffered_outside=True,
            buffered_cell=False,
            n_cells=1,
            overlap_mode="volume_partitioned",
            grid_shape=shape_m,
            spacing_m=dx_m,
            d_h=0.0,
            d_b=0.0,
            leak_perm=1e-6,
            with_rotor=with_rotor,
            k_exch=2,
            dt=1e-3,
            n_steps=4,
            initial_positions=[[3e-6, 3e-6, 3e-6]],
        )
        v_c = 8e-3  # 2 um cube in pL
        v_cell_b = 1e-3
        area_b = 1e-12
        cap_b = 1e-14
        v_m0 = -0.060
        q_cell = cap_b * v_m0 / CHARGE_PER_FMOL
        val_b = {s["id"]: s["valence"] for s in raw_b["model"]["species"]}
        c_cell_node = raw_b["model"]["cells"][0]
        old_vc_b = float(c_cell_node["volume_pL"])
        c_cell_node["volume_pL"] = v_cell_b
        c_cell_node["initial_amount_fmol"] = {k: v * (v_cell_b / old_vc_b) for k, v in c_cell_node["initial_amount_fmol"].items()}
        c_cell_node["fixed_charge_equivalent_fmol"] = q_cell - sum(
            val_b[s] * c_cell_node["initial_amount_fmol"][s] for s in val_b
        )
        c_cell_node["initial_charge_C"] = cap_b * v_m0
        ext_b = raw_b["model"]["extracellular"][0]
        old_ve_b = float(ext_b["volume_pL"])
        ext_b["volume_pL"] = v_c
        ext_b["initial_amount_fmol"] = {k: v * (v_c / old_ve_b) for k, v in ext_b["initial_amount_fmol"].items()}
        ext_b["fixed_charge_equivalent_fmol"] = -q_cell - sum(
            val_b[s] * ext_b["initial_amount_fmol"][s] for s in val_b
        )
        ext_b["initial_charge_C"] = -cap_b * v_m0
        raw_b["model"]["membranes"][0]["area_m2"] = area_b
        raw_b["model"]["membranes"][0]["capacitance_F"] = cap_b
        cfe_b = next(o for o in raw_b["model"]["operators"] if o["law"] == cfe.LAW_ID)
        cfe_b["ports"][0]["footprint"] = {"law": "box", "size_m": 2e-6}
        return raw_b

    sp_b2 = parse_spec(_buf_box_raw((3, 3, 3), (2e-6, 2e-6, 2e-6), with_rotor=True))
    sp_b1 = parse_spec(_buf_box_raw((6, 6, 6), (1e-6, 1e-6, 1e-6), with_rotor=True))
    res_b2 = _run_coupled_host(sp_b2)
    res_b1 = _run_coupled_host(sp_b1)
    assert np.allclose(res_b1.history.amount_increment, res_b2.history.amount_increment, rtol=1e-12, atol=1e-15)
    assert np.allclose(
        res_b1.history.field_sampled_concentration_mM,
        res_b2.history.field_sampled_concentration_mM,
        rtol=1e-12,
        atol=1e-15,
    )
    assert np.allclose(res_b1.history.field_debited_fmol, res_b2.history.field_debited_fmol, rtol=1e-12, atol=1e-15)
    assert float(np.max(np.abs(res_b1.history.field_stencil_dissipated_energy_pJ))) <= 1e-30
    assert float(np.max(np.abs(res_b2.history.field_stencil_dissipated_energy_pJ))) == 0.0
    assert np.isclose(
        res_b1.diagnostics["max_energy_balance_error_pJ"],
        res_b2.diagnostics["max_energy_balance_error_pJ"],
        rtol=1e-10,
        atol=1e-14,
    )
    assert res_b2.diagnostics["max_energy_balance_error_pJ"] < 2e-11
    assert res_b1.diagnostics["max_energy_balance_error_pJ"] < 2e-11
    assert res_b2.diagnostics["max_field_grid_energy_error_pJ"] < 1e-12
    assert res_b1.diagnostics["max_field_grid_energy_error_pJ"] < 1e-12

    # 4. Moving & overlapping 2 um cubes on 1 um mesh (total & increment): disjoint -> boundary-shared -> overlapping -> separated
    for st_mv in ("total", "increment"):
        raw_mv = _make_box_world_raw(
            grid_shape=(8, 6, 6),
            spacing_m=(1e-6, 1e-6, 1e-6),
            box_size_m=2e-6,
            c_cell=0.5,
            c_grid_init={"form": "linear_gradient", "base_mM": 1.0, "gradient_mM_per_m": [2e5, 0.0, 0.0]},
            init_pos=(1.5e-6, 2.5e-6, 2.5e-6),
            diffusivity=1e-12,
            permeability=5e-7,
            k_exch=1,
            dt=1e-2,
            end=4e-2,
            overlap_mode="volume_partitioned",
            storage_mode=st_mv,
            waypoints=[
                {"time": 0.0, "position_m": [1.5e-6, 2.5e-6, 2.5e-6]},
                {"time": 1e-2, "position_m": [2.5e-6, 2.5e-6, 2.5e-6]},
                {"time": 2e-2, "position_m": [3.5e-6, 2.5e-6, 2.5e-6]},
                {"time": 3e-2, "position_m": [5.5e-6, 2.5e-6, 2.5e-6]},
                {"time": 4e-2, "position_m": [5.5e-6, 2.5e-6, 2.5e-6]},
            ],
            extra_ports=[
                {"id": "p1", "outside_node": "port_1", "initial_position_m": [3.5e-6, 2.5e-6, 2.5e-6]}
            ],
        )
        res_mv = _run_coupled_host(parse_spec(raw_mv))
        sig_hist = np.asarray(res_mv.history.field_stage_volume_scale)
        # Step 1 (t=0 event): centers at 1.5 and 3.5 -> sharing boundary plane i_x=2, sigma == 1.0!
        assert np.allclose(sig_hist[1], [1.0, 1.0], rtol=0.0, atol=1e-14)
        # Step 2 (t=1e-2 event): centers at 2.5 and 3.5 -> overlapping, sigma < 1.0!
        assert np.all(sig_hist[2] < 1.0)
        # Step 3 (t=2e-2 event): coincident at 3.5 -> sigma == 0.5!
        assert np.allclose(sig_hist[3], [0.5, 0.5], rtol=0.0, atol=1e-14)
        # Step 4 (t=3e-2 event): separated (5.5 and 3.5, boundary-shared) -> sigma == 1.0!
        assert np.allclose(sig_hist[4], [1.0, 1.0], rtol=0.0, atol=1e-14)
        assert res_mv.diagnostics["max_energy_balance_error_pJ"] < 1e-12
        assert res_mv.diagnostics["max_field_grid_energy_error_pJ"] < 1e-12

    # 4b. Fast host dormant-port division buffered box (total & increment, rho=8)
    from tests.unit.test_rotary_load_restart_part9 import _msd_tier3_compiled_world

    def _dormant_box_raw(storage_mode="total", *, events=None):
        raw_d = _msd_tier3_compiled_world(
            events=(
                [
                    dict(
                        time=2e-3,
                        mother="cell_0",
                        daughter="cell_1",
                        volume_fraction=0.5,
                        area_fraction=0.5,
                        rotor_fraction=0.5,
                    )
                ]
                if events is None
                else events
            ),
            rotor_split_mode="continuous",
            port_positions=[[12.5e-6, 15.0e-6, 15.0e-6], [15.0e-6, 15.0e-6, 15.0e-6]],
            dt=1e-3,
            end_time=6e-3,
            k_exch=2,
            jit=False,
        )
        cfe_d = next(o for o in raw_d["model"]["operators"] if o["law"] == cfe.LAW_ID)
        cfe_d["grid"]["shape"] = [6, 6, 6]
        cfe_d["grid"]["storage_mode"] = storage_mode
        for pt_d in cfe_d["ports"]:
            pt_d["footprint"] = {"law": "box", "size_m": 10.0e-6}
        val_d = {s["id"]: s["valence"] for s in raw_d["model"]["species"]}
        for enode in raw_d["model"]["extracellular"]:
            enode["volume_pL"] = 1.0
            enode["initial_amount_fmol"] = {k: v * 8.0 for k, v in enode["initial_amount_fmol"].items()}
            q_i = float(enode["initial_charge_C"])
            enode["fixed_charge_equivalent_fmol"] = (q_i / CHARGE_PER_FMOL) - sum(
                val_d[s] * enode["initial_amount_fmol"][s] for s in val_d
            )
        return raw_d

    for st_div in ("total", "increment"):
        res_div = _run_coupled_host(parse_spec(_dormant_box_raw(storage_mode=st_div)))
        sig_d = np.asarray(res_div.history.field_stage_volume_scale)
        assert np.allclose(sig_d[1], [1.0, 1.0], rtol=0.0, atol=1e-14)
        assert np.all(sig_d[3] < 1.0)
        assert np.allclose(sig_d[3, 0], sig_d[3, 1], rtol=1e-14)
        assert res_div.diagnostics["max_field_grid_energy_error_pJ"] < 1e-12
        assert res_div.diagnostics["max_energy_balance_error_pJ"] < 2e-11

    # 4c. Combined Changes 1+2+3 (pure host, < 1 s): two 2 um box cubes on a 1 um 55,000 mM Water
    #     increment mesh (rho=8) with repeated contact/separation AND mid-step sub-tick splits
    #     (field_substep_elapsed_s > 0), verifying < 4.75e-20 fmol on field_debit_sync, moving &
    #     stationary outside separately, and total, plus < 1e-12 pJ field_grid_energy closure!
    dt_w = 0.0009765625  # exact 1/1024 s so 0.25*dt_w and 0.5*dt_w sub-steps are binary64-exact
    n_w = 6
    raw_123 = _make_box_world_raw(
        grid_shape=(8, 6, 6),
        spacing_m=(1e-6, 1e-6, 1e-6),
        box_size_m=2e-6,
        c_cell=55000.0,
        c_grid_init={"form": "linear_gradient", "base_mM": 55000.0, "gradient_mM_per_m": [20.0, 0.0, 0.0]},
        init_pos=(1.5e-6, 2.5e-6, 2.5e-6),
        diffusivity=1e-11,
        permeability=0.0,
        k_exch=1,
        dt=dt_w,
        end=n_w * dt_w,
        overlap_mode="volume_partitioned",
        storage_mode="increment",
        waypoints=[
            {"time": 0.0, "position_m": [1.5e-6, 2.5e-6, 2.5e-6]},
            {"time": 1 * dt_w, "position_m": [3.5e-6, 2.5e-6, 2.5e-6]},
            {"time": 2 * dt_w, "position_m": [1.5e-6, 2.5e-6, 2.5e-6]},
            {"time": 3 * dt_w, "position_m": [3.0e-6, 2.5e-6, 2.5e-6]},
            {"time": 4 * dt_w, "position_m": [5.5e-6, 2.5e-6, 2.5e-6]},
            {"time": 5 * dt_w, "position_m": [3.5e-6, 2.5e-6, 2.5e-6]},
            {"time": 6 * dt_w, "position_m": [5.5e-6, 2.5e-6, 2.5e-6]},
        ],
        extra_ports=[
            {"id": "p1", "outside_node": "port_1", "initial_position_m": [3.5e-6, 2.5e-6, 2.5e-6]}
        ],
    )
    raw_123["model"]["operators"][0]["species"][0]["baseline_concentration_mM"] = 55000.0
    for mem in raw_123["model"]["membranes"]:
        mem["permeability_m_per_s"]["S"] = 1e-8
    # Hold membrane closed during overlap ticks (k=1, 3, 5) and open on separated ticks (k=0, 2, 4, 6)
    # so exact compensated restage keeps field_debit_sync, moving/stationary outside, and total < 4.75e-20 fmol
    sched_123 = [
        {"time": 0.0, "availability": 1.0},
        {"time": 1 * dt_w, "availability": 0.0},
        {"time": 2 * dt_w, "availability": 1.0},
        {"time": 3 * dt_w, "availability": 0.0},
        {"time": 4 * dt_w, "availability": 1.0},
        {"time": 5 * dt_w, "availability": 0.0},
        {"time": 6 * dt_w, "availability": 1.0},
    ]
    for mc in raw_123["experiment"]["membrane_controls"]:
        mc["schedule"] = sched_123
    sp_123 = parse_spec(raw_123)
    m_123 = get_model(sp_123.model)
    st_123, p_123 = m_123.initial_values(sp_123)
    ctrls_123 = control_values(sp_123, [k * dt_w for k in range(n_w + 1)])
    sp_s123 = list(sp_123.model.species_ids).index("S")
    slots_123 = np.asarray(p_123.field_port_outside_slots, dtype=np.int64)
    rows_123 = [st_123]
    water_tol_123 = 4.75e-20
    saw_substep_123 = False
    max_comp_123 = np.zeros(2, dtype=np.float64)
    for k in range(n_w):
        ctrl_k = m_123.CONTROL_TYPE(*(np.asarray(v)[k] for v in ctrls_123))
        sub_dts = (0.25 * dt_w, 0.25 * dt_w, 0.5 * dt_w) if k in (1, 2) else (dt_w,)
        for sub_i, h_sub in enumerate(sub_dts):
            cur = st_123
            for op in m_123.events:
                cur, ok_e = op.event(cur, ctrl_k, p_123, xp=np)
                assert bool(ok_e)
            for op in m_123.splits:
                cur, ok_h1 = m_123._half_step(op, cur, 0.5 * h_sub, ctrl_k, p_123, xp=np)
                assert bool(ok_h1)
            moved, ok_in = m_123.inner.imex_step(
                m_123.inner.inner_state(cur),
                h_sub,
                m_123.control_view(ctrl_k, cur, p_123, xp=np),
                m_123.view(p_123, cur, xp=np),
                xp=np,
            )
            assert bool(ok_in)
            cur = cur._replace(**moved._asdict())
            for op in reversed(m_123.splits):
                cur, ok_h2 = m_123._half_step(op, cur, 0.5 * h_sub, ctrl_k, p_123, xp=np)
                assert bool(ok_h2)
            st_123 = cur
            bal_sub = m_123.balances(st_123, p_123)
            assert float(np.max(np.abs(bal_sub["field_debit_sync"]))) < water_tol_123
            assert abs(float(bal_sub["outside"][sp_s123, slots_123[0]])) < water_tol_123
            assert abs(float(bal_sub["outside"][sp_s123, slots_123[1]])) < water_tol_123
            assert abs(float(bal_sub["total"][sp_s123])) < water_tol_123
            max_comp_123 = np.maximum(
                max_comp_123, np.abs(np.asarray(st_123.field_restage_delta_comp_fmol)[0])
            )
            if sub_i + 1 < len(sub_dts):
                assert float(st_123.field_substep_elapsed_s[0]) > 0.0
                saw_substep_123 = True
            else:
                assert float(st_123.field_substep_elapsed_s[0]) == 0.0
        rows_123.append(st_123)
    assert saw_substep_123
    assert float(max_comp_123[0]) > 1e-16 and float(max_comp_123[1]) > 1e-16
    hist_123 = m_123.STATE_TYPE(
        *(np.stack([getattr(r, f) for r in rows_123], axis=0) for f in m_123.STATE_TYPE._fields)
    )
    diag_123 = m_123.check_values(hist_123, sp_123, steps=np.arange(len(rows_123)), layout=p_123)
    assert diag_123["max_field_grid_energy_error_pJ"] < 1e-12
    assert diag_123["max_energy_balance_error_pJ"] < 1e-11

    # 5. LiveMotorSession.sample_field_at 0-ULP parity + active/dormant non-periodic wall-margin refusals
    raw_ls = _buf_box_raw((6, 6, 6), (1e-6, 1e-6, 1e-6), with_rotor=True)
    cfe_ls = next(o for o in raw_ls["model"]["operators"] if o["law"] == cfe.LAW_ID)
    cfe_ls["species"][0]["initial"] = {"form": "linear_gradient", "base_mM": 5e-4, "gradient_mM_per_m": [1e2, 0.0, 0.0]}
    sp_ls_tmp = parse_spec(
        {
            **raw_ls,
            "model": {
                **raw_ls["model"],
                "extracellular": [
                    {
                        **raw_ls["model"]["extracellular"][0],
                        "initial_amount_fmol": {
                            **raw_ls["model"]["extracellular"][0]["initial_amount_fmol"],
                            "H": (5e-4 + 1e2 * 3e-6) * 8e-3,
                        },
                        "fixed_charge_equivalent_fmol": (
                            raw_ls["model"]["extracellular"][0]["fixed_charge_equivalent_fmol"]
                            + raw_ls["model"]["extracellular"][0]["initial_amount_fmol"]["H"]
                            - (5e-4 + 1e2 * 3e-6) * 8e-3
                        ),
                    }
                ],
            },
        }
    )
    sess = LiveMotorSession(
        sp_ls_tmp,
        policy=WindowPolicy(2, "full", "host"),
        live_direction=False,
        live_resistance=False,
        live_drag=False,
    )
    prev_at_0 = sess.sample_field_at({"p_0": (3.5e-6, 3.0e-6, 3.0e-6)})
    st_cur = type(sess._checkpoint.state)(*(np.asarray(v) for v in sess._checkpoint.state))
    ctrl_ls = sess._model.CONTROL_TYPE(
        *(
            np.asarray([[3.5e-6, 3.0e-6, 3.0e-6]])
            if f == "field_port_anchor_position_m"
            else np.asarray([[0.0, 0.0, 0.0]])
            if f == "field_port_velocity_m_per_s"
            else np.asarray([float(sess.time)])
            if f == "field_port_anchor_time_s"
            else np.asarray(v[0])
            for f, v in zip(sess._model.CONTROL_TYPE._fields, sess._base_change_controls, strict=True)
        )
    )
    st_ev, ok_ev = sess._field_op.event(st_cur, ctrl_ls, sess._host_layout, xp=np)
    assert bool(ok_ev)
    assert np.array_equal(
        prev_at_0.sampled_concentration_mM, np.asarray(st_ev.field_sampled_concentration_mM)
    )
    with pytest.raises(ConfigError, match="non-periodic physical box footprint wall margin"):
        sess.sample_field_at({"p_0": (0.4e-6, 3.0e-6, 3.0e-6)})
    # Nit 2: dormant port moved into non-periodic wall margin fails closed with clear margin error
    from dataclasses import replace as dc_replace

    sess_dorm = LiveMotorSession(
        parse_spec(_dormant_box_raw(storage_mode="total", events=[])),
        policy=WindowPolicy(2, "full", "host"),
        live_direction=False,
        live_resistance=False,
        live_drag=False,
    )
    sess_dorm._checkpoint = dc_replace(
        sess_dorm._checkpoint,
        step_index=2,
        state=sess_dorm._checkpoint.state._replace(field_step_count=np.array([2], dtype=np.int64)),
    )
    with pytest.raises(ConfigError, match="non-periodic physical box footprint wall margin"):
        sess_dorm._prepare_port_update({sess_dorm.port_ids[1]: (2.0e-6, 15.0e-6, 15.0e-6)})

    # 6. cell_growth dilute-cap invariance across 2 um vs 1 um mesh (cell_vol=0.0004 pL, V_contact=0.008 pL -> phi=0.05)
    for shape_c, dx_c in (((4, 4, 4), (2e-6, 2e-6, 2e-6)), ((8, 8, 8), (1e-6, 1e-6, 1e-6))):
        for cap_val, should_pass in ((0.051, True), (0.049, False)):
            raw_cap = _make_box_world_raw(
                grid_shape=shape_c,
                spacing_m=dx_c,
                box_size_m=2e-6,
                init_pos=(3e-6, 3e-6, 3e-6),
                cell_volume_pL=0.0004,
            )
            raw_cap["model"]["operators"][0]["max_dilute_volume_fraction"] = cap_val
            if should_pass:
                sp_cap = parse_spec(raw_cap)
                get_model(sp_cap.model).initial_values(sp_cap)
            else:
                with pytest.raises(ConfigError, match="initial voxel cellular volume fraction"):
                    parse_spec(raw_cap)

    # 7. D148 static-absence & 0-diff jaxpr verification on existing non-box worlds
    legacy_specs = [
        ("disjoint", parse_spec(_fr84_raw(footprint="trilinear", dt=1e-2, end=2e-2))),
        (
            "overlapping",
            parse_spec(
                {
                    **_fr84_raw(footprint="trilinear", dt=1e-2, end=2e-2),
                    "model": {
                        **_fr84_raw(footprint="trilinear", dt=1e-2, end=2e-2)["model"],
                        "operators": [
                            {
                                **_fr84_raw(footprint="trilinear", dt=1e-2, end=2e-2)["model"]["operators"][0],
                                "overlap_mode": cfe.OVERLAP_PARTITIONED,
                            }
                        ],
                    },
                }
            ),
        ),
        ("buffered", parse_spec(_fr84_phase2b_raw(buffered_outside=True, n_steps=2))),
    ]
    raw_inc_leg = _fr84_raw(footprint="trilinear", dt=1e-2, end=2e-2)
    raw_inc_leg["model"]["operators"][0]["grid"]["storage_mode"] = "increment"
    legacy_specs.append(("increment", parse_spec(raw_inc_leg)))

    expected_types = {
        "disjoint": cfe.ContinuumFieldExchange,
        "overlapping": cfe.OverlappingContinuumFieldExchange,
        "buffered": cfe.BufferedContinuumFieldExchange,
    }
    for label, sp_leg in legacy_specs:
        assert cfe.physical_box_span_xyz(sp_leg.model) is None
        m_leg = get_model(sp_leg.model)
        op_leg = next(op for op in m_leg.operators if op.LAW_ID == cfe.LAW_ID)
        if label in expected_types:
            assert type(op_leg) is expected_types[label]
        assert "Box" not in type(op_leg).__name__
        for fld in cfe.PHYSICAL_CONTACT_LAYOUT_FIELDS:
            assert fld not in op_leg.LAYOUT_FIELDS
        st_l, p_l = m_leg.initial_values(sp_leg)
        assert not cfe._has_port_volumes(p_l)
        for fld in cfe.PHYSICAL_CONTACT_LAYOUT_FIELDS:
            assert fld not in p_l._fields
        if label in ("disjoint", "increment"):
            ctrl_all_l = control_values(sp_leg, [0.0])
            ctrl_l = m_leg.CONTROL_TYPE(*(jnp.asarray(v)[0] for v in ctrl_all_l))
            st_lj = jax.tree.map(jnp.asarray, st_l)
            p_lj = jax.tree.map(jnp.asarray, p_l)
            dt_half = 0.5 * sp_leg.execution.dt
            jpr_ev = jax.make_jaxpr(
                lambda s, c, p, _op=op_leg: _op.event(s, c, p, xp=jnp)
            )(st_lj, ctrl_l, p_lj)
            jpr_hs = jax.make_jaxpr(
                lambda s, c, p, _op=op_leg, _h=dt_half: _op.half_step(s, _h, c, p, xp=jnp)
            )(st_lj, ctrl_l, p_lj)
            assert jpr_ev.jaxpr.eqns and jpr_hs.jaxpr.eqns

    # Dormant-port box static variants construct cleanly without duplicate layout fields
    for op_d_box in (
        cfe.dormant_ports_operator("overlapping", (3, 3, 3)),
        cfe.dormant_increment_operator("buffered", (3, 3, 3)),
    ):
        assert len(op_d_box.LAYOUT_FIELDS) == len(set(op_d_box.LAYOUT_FIELDS))
        for fld in cfe.PHYSICAL_CONTACT_LAYOUT_FIELDS:
            assert fld in op_d_box.LAYOUT_FIELDS
    for op_d_leg in (
        cfe.dormant_ports_operator("overlapping"),
        cfe.dormant_increment_operator("buffered"),
    ):
        for fld in cfe.PHYSICAL_CONTACT_LAYOUT_FIELDS:
            assert fld not in op_d_leg.LAYOUT_FIELDS

    # 8. External review Finding 1 complete 20 ms simulation regression: two adjacent 2 um cubes
    #    on a 2 um grid (nx=2, 4 um periodic/reflecting x, 1 mM left & 2 mM right, D=0, passive
    #    neutral exchange for 20 ms) across uncompiled NumPy host and one shared compiled CPU JAX
    #    stepper (periodic + reflecting for both 1.5 mM release -9.888e-6 fmol and 0.5 mM uptake
    #    +9.888e-6 fmol).
    def _f1_spec(c_cell_v, bc_x_v):
        return parse_spec(
            _make_box_world_raw(
                grid_shape=(2, 2, 2),
                spacing_m=(2e-6, 2e-6, 2e-6),
                c_cell=c_cell_v,
                c_grid_init={
                    "form": "linear_gradient",
                    "base_mM": 0.5,
                    "gradient_mM_per_m": [5e5, 0.0, 0.0],
                },
                bc_x=bc_x_v,
                box_size_m=2e-6,
                init_pos=(1e-6, 1e-6, 1e-6),
                diffusivity=0.0,
                permeability=1e-7,
                k_exch=1,
                dt=1e-2,
                end=2e-2,
                overlap_mode=cfe.OVERLAP_PARTITIONED,
                storage_mode=cfe.STORAGE_TOTAL,
                extra_ports=[
                    {
                        "id": "p1",
                        "outside_node": "port_1",
                        "initial_position_m": [3e-6, 1e-6, 1e-6],
                    }
                ],
            )
        )

    sp_f1_proto = _f1_spec(1.5, "periodic")
    m_f1 = get_model(sp_f1_proto.model)
    dt_f1 = float(sp_f1_proto.execution.dt)

    def _f1_compiled_step(s, c, p_):
        cur = s
        ok_all = jnp.asarray(True)
        for op in m_f1.events:
            cur, ok_e = op.event(cur, c, p_, xp=jnp)
            ok_all = ok_all & ok_e
        for op in m_f1.splits:
            cur, ok_h1 = m_f1._half_step(op, cur, 0.5 * dt_f1, c, p_, xp=jnp)
            ok_all = ok_all & ok_h1
        moved, ok_in = m_f1.inner.imex_step(
            m_f1.inner.inner_state(cur),
            dt_f1,
            m_f1.control_view(c, cur, p_, xp=jnp),
            m_f1.view(p_, cur, xp=jnp),
            xp=jnp,
        )
        ok_all = ok_all & ok_in
        cur = cur._replace(**moved._asdict())
        for op in reversed(m_f1.splits):
            cur, ok_h2 = m_f1._half_step(op, cur, 0.5 * dt_f1, c, p_, xp=jnp)
            ok_all = ok_all & ok_h2
        return cur, ok_all

    # Single XLA compile reused across (1.5, 0.5 mM) x (periodic, neumann) full 20 ms runs.
    f1_step_jit = jax.jit(_f1_compiled_step)

    for c_cell_f1, exp_deb_f1 in ((1.5, -9.888131e-6), (0.5, +9.888131e-6)):
        ref_hist = None
        for mode_name, bc_x_f1, run_kind in (
            ("numpy_periodic", "periodic", "host"),
            ("numpy_neumann", "neumann", "host"),
            ("compiled_periodic", "periodic", "jit"),
            ("compiled_neumann", "neumann", "jit"),
        ):
            sp_f1 = _f1_spec(c_cell_f1, bc_x_f1)
            if run_kind == "host":
                h_f1 = _run_coupled_host(sp_f1).history
            else:
                st_f1, p_f1 = m_f1.initial_values(sp_f1)
                ctrls_f1 = control_values(sp_f1, [0.0, 1e-2, 2e-2])
                cur_j = jax.tree.map(jnp.asarray, st_f1)
                p_j = jax.tree.map(jnp.asarray, p_f1)
                rows_f1 = [st_f1]
                for k_f1 in range(2):
                    c_k_j = m_f1.CONTROL_TYPE(*(jnp.asarray(v)[k_f1] for v in ctrls_f1))
                    cur_j, ok_k_j = f1_step_jit(cur_j, c_k_j, p_j)
                    assert bool(ok_k_j), mode_name
                    rows_f1.append(jax.tree.map(np.asarray, cur_j))
                h_f1 = m_f1.STATE_TYPE(
                    *(
                        np.stack([getattr(r, f) for r in rows_f1], axis=0)
                        for f in m_f1.STATE_TYPE._fields
                    )
                )
                m_f1.check_values(h_f1, sp_f1, steps=np.arange(len(rows_f1)), layout=p_f1)
            idx_last = np.asarray(h_f1.field_anchored_voxels)[-1]
            w_last = np.asarray(h_f1.field_anchored_weights)[-1]
            assert idx_last[0, w_last[0] > 0.0].tolist() == [0], mode_name
            assert idx_last[1, w_last[1] > 0.0].tolist() == [1], mode_name
            assert np.allclose(
                np.asarray(h_f1.field_stage_volume_scale)[-1], [1.0, 1.0], rtol=1e-14
            ), mode_name
            assert np.allclose(
                np.asarray(h_f1.field_sampled_concentration_mM)[1, 0], [1.0, 2.0], rtol=1e-14
            ), mode_name
            deb_f1 = float(np.asarray(h_f1.field_debited_fmol)[-1, 0, 0])
            stk0_f1 = float(np.asarray(h_f1.field_amount_fmol)[-1, 0, 0, 0, 0])
            stk1_f1 = float(np.asarray(h_f1.field_amount_fmol)[-1, 0, 0, 0, 1])
            assert np.isclose(deb_f1, exp_deb_f1, rtol=1e-5, atol=0.0), (mode_name, deb_f1)
            assert np.isclose(stk0_f1, 8e-3 - deb_f1, rtol=1e-13, atol=0.0), mode_name
            assert np.isclose(stk1_f1, 16e-3, rtol=1e-14, atol=0.0), mode_name
            if ref_hist is None:
                ref_hist = (deb_f1, stk0_f1)
            else:
                assert np.isclose(deb_f1, ref_hist[0], rtol=1e-12, atol=0.0), mode_name
                assert np.isclose(stk0_f1, ref_hist[1], rtol=1e-13, atol=0.0), mode_name


def test_continuum_compensated_restage_repeated_contact_stationary_ports_and_checkpoints(tmp_path):
    """Fast Tier-1 checks for Change 2 compensated restage low-part accounting (~9 s cold on
    1 CPU core, zero full-world XLA compiles; compiled row_checks='device' + LiveMotorSession
    mid-step reversal lives in Tier-3 test_rotary_load_restart_part6.py):
    - Neutral 3-port 55,000 mM Water repeated contact -> separation -> re-contact -> separation
      (moving p_0, stationary collided p_1, stationary disjoint p_2): host + jitted
      device_balances < 4.75e-20 fmol on field_debit_sync, outside (each port separately), total;
      m.check_values passes; active field_restage_delta_comp_fmol > 1e-13 on both colliding ports.
    - Mid-contact write_snapshot/load_snapshot + jit=False LiveMotorSession save/load 0-ULP
      parity, planted-fault comp-zeroing resume (> 1e-13 permanent error after separation),
      NaN domain_valid refusal, and Change 1+2 mid-step sub-tick split during repeated contact.
    - Continuous nonzero Water flux during overlap (field_debit_sync < 4.75e-20 fmol, zero false
      refusal in check_values), standalone stationary disjoint_only port, buffered 3-port Water
      + H/B/Cl (host + device_balances + counter-ion NaN/summary), D148 static-absence jaxpr
      identity, and fail-closed composite outside-pair mutation guard."""
    import copy

    import jax

    from cells.execution.live_session import LiveMotorSession
    from cells.execution.runner import Checkpoint
    from cells.execution.schedule import event_index
    from cells.execution.windows import WindowPolicy
    from cells.kinds import transporter
    from cells.laws.cycles import ion_rotary_serial
    from cells.models import surface_pump_v3
    from cells.numerics.compensated_sum import OUTSIDE_PAIR_KEY
    from cells.records.io import load_snapshot, write_snapshot
    from cells.registry.models import get_model

    WATER_TOL = 4.75e-20
    dx = 1e-5
    dt = 0.0009765625  # exact binary64 1/1024 s so 0.25*dt sub-steps are exact
    n_steps = 8

    def _neutral_3port_water_raw(*, perm_during_overlap: bool = False, with_motor: bool = False):
        pos0 = (0.5 * dx, 0.5 * dx, 0.5 * dx)
        pos1 = (1.5 * dx, 0.5 * dx, 0.5 * dx)
        pos2 = (4.5 * dx, 0.5 * dx, 0.5 * dx)
        c_vals = [55000.0 + 1e-4 * (i + 0.5) for i in range(6)] * 2
        # 3 contacts (k=1, 3, 5) and 3 separations (k=2, 4, 6..8):
        waypoints = [
            {"time": 0.0, "position_m": list(pos0)},
            {"time": 1 * dt, "position_m": list(pos1)},
            {"time": 2 * dt, "position_m": list(pos0)},
            {"time": 3 * dt, "position_m": list(pos1)},
            {"time": 4 * dt, "position_m": list(pos1)},
            {"time": 5 * dt, "position_m": list(pos0)},
            {"time": 6 * dt, "position_m": list(pos1)},
            {"time": 7 * dt, "position_m": list(pos0)},
            {"time": 8 * dt, "position_m": list(pos0)},
        ]
        raw = _fr84_raw(
            c_cell=55000.0,
            c_grid_init={"form": "explicit_array", "concentration_mM": c_vals},
            grid_shape=(6, 2, 1),
            spacing_m=(dx, dx, dx),
            bc_x="neumann",
            bc_y="neumann",
            bc_z="neumann",
            diffusivity=2e-9,
            footprint="nearest",
            k_exch=1,
            dt=dt,
            end=n_steps * dt,
            init_pos=pos0,
            waypoints=waypoints,
            permeability=0.0,
            extra_ports=[
                {
                    "id": "p_1",
                    "outside_node": "port_1",
                    "initial_position_m": pos1,
                    "c0_mM": c_vals[1],
                },
                {
                    "id": "p_2",
                    "outside_node": "port_2",
                    "initial_position_m": pos2,
                    "c0_mM": c_vals[4],
                },
            ],
        )
        proto_c = raw["model"]["cells"][0]
        raw["model"]["membranes"][0]["permeability_m_per_s"]["S"] = 1e-8
        for i in (1, 2):
            c_i = copy.deepcopy(proto_c)
            c_i["id"] = f"cell_{i}"
            raw["model"]["cells"].append(c_i)
            raw["model"]["membranes"][i]["inside"] = f"cell_{i}"
            raw["model"]["membranes"][i]["permeability_m_per_s"]["S"] = 1e-8
        gauges = ["port_0", "port_1", "port_2"]
        if with_motor:
            c_mot = copy.deepcopy(proto_c)
            c_mot["id"] = "cell_motor"
            raw["model"]["cells"].append(c_mot)
            o_bath = copy.deepcopy(raw["model"]["extracellular"][0])
            o_bath["id"] = "o_bath"
            o_bath["reservoir"] = False
            o_bath["volume_pL"] = 100.0
            o_bath["initial_amount_fmol"] = {
                "Na": 145.0 * 100.0,
                "K": 5.0 * 100.0,
                "Cl": 150.0 * 100.0,
                "S": 55000.0 * 100.0,
            }
            o_bath["fixed_charge_equivalent_fmol"] = 0.0
            raw["model"]["extracellular"].append(o_bath)
            m_bath = copy.deepcopy(raw["model"]["membranes"][0])
            m_bath["id"] = "mem_bath"
            m_bath["inside"] = "cell_motor"
            m_bath["outside"] = "o_bath"
            m_bath["permeability_m_per_s"] = dict.fromkeys(m_bath["permeability_m_per_s"], 0.0)
            raw["model"]["membranes"].append(m_bath)
            raw["experiment"]["membrane_controls"].append(
                {"membrane_id": "mem_bath", "schedule": [{"time": 0.0, "availability": 1.0}]}
            )
            raw["model"]["heat_bookings"] = {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING}
            raw["model"][transporter.MODEL_KEY] = {
                "populations": [
                    {
                        "id": "rot_pop_0",
                        "host": "mem_bath",
                        "law": ion_rotary_serial.DECLARED_ID,
                        "orientation": {"N": "a"},
                        "capacity_fmol_s": 1e-6,
                        "roles": {"ion": "Na"},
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
                        "id": "rotor_0",
                        "host": "mem_bath",
                        "count": 10,
                        "drag": {"value": 0.05, "per": "rad_per_s"},
                        "turned_by": "rot_pop_0",
                        "external_source": "load_0",
                    }
                ],
            }
            raw["experiment"]["transporter_controls"] = [
                {"transporter_id": "rot_pop_0", "schedule": [{"time": 0.0, "availability": 1.0}]}
            ]
            raw["experiment"][transporter.ROTOR_SCHEDULE_KEY] = [
                {"rotor_id": "rotor_0", "torque": [{"time": 0.0, "torque_pN_nm": -0.05}]}
            ]
            gauges.append("o_bath")
        if not perm_during_overlap:
            sched = [
                {"time": 0.0, "availability": 1.0},
                {"time": 1 * dt, "availability": 0.0},
                {"time": 2 * dt, "availability": 1.0},
                {"time": 3 * dt, "availability": 0.0},
                {"time": 5 * dt, "availability": 1.0},
                {"time": 6 * dt, "availability": 0.0},
                {"time": 7 * dt, "availability": 1.0},
            ]
            for mc in raw["experiment"]["membrane_controls"][:2]:
                mc["schedule"] = sched
        raw["model"]["closure"] = {
            "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
            "gauge_reference": None,
            "gauge_references": gauges,
        }
        n_nodes = len(gauges)
        raw["execution"]["capacity"] = n_nodes
        raw["execution"]["extracellular_capacity"] = n_nodes
        raw["execution"]["membrane_capacity"] = n_nodes
        raw["execution"]["jit"] = False
        op = raw["model"]["operators"][0]
        op["overlap_mode"] = "volume_partitioned"
        op["grid"]["storage_mode"] = "increment"
        op["species"][0]["baseline_concentration_mM"] = 55000.0
        return raw

    def _rollout_neutral(
        spec, st_start, p_loc, k_start, k_end, *, overlap_flux=False, split_k=None
    ):
        m_loc = get_model(spec.model)
        op_loc = m_loc.operators[0]
        times_all = [k * dt for k in range(n_steps + 1)]
        ctrls_all = control_values(spec, times_all)
        sp_idx = list(spec.model.species_ids).index("S")
        slots = np.asarray(p_loc.field_port_outside_slots, dtype=np.int64)
        st = st_start
        rows = [st]
        for k in range(k_start, k_end):
            ctrl = m_loc.CONTROL_TYPE(*(v[k] for v in ctrls_all))
            sub_dts = (0.25 * dt, 0.25 * dt, 0.5 * dt) if (split_k == k) else (dt,)
            for sub_i, h_sub in enumerate(sub_dts):
                st, ok = op_loc.event(st, ctrl, p_loc, xp=np)
                assert bool(ok)
                st, ok = op_loc.half_step(st, 0.5 * h_sub, ctrl, p_loc, xp=np)
                assert bool(ok)
                sig = np.asarray(st.field_stage_volume_scale)
                di = np.array(st.amount_increment, copy=True)
                do = np.array(st.extracellular_amount_increment, copy=True)
                hm = np.array(st.membrane_transferred, copy=True)
                for pi, sl in enumerate(slots):
                    if overlap_flux or sig[pi] == 1.0:
                        # Exercise mid-tick sign reversal on sub-step 1 when split_k == k:
                        sign_s = -1.0 if (split_k == k and sub_i == 1) else 1.0
                        dw = sign_s * (-1.23456789e-6) * (pi + 1) * (h_sub / dt)
                        di[sp_idx, pi] += dw
                        do[sp_idx, sl] -= dw
                        hm[sp_idx, pi] -= dw
                st = st._replace(
                    amount_increment=di, extracellular_amount_increment=do, membrane_transferred=hm
                )
                st, ok = op_loc.half_step(st, 0.5 * h_sub, ctrl, p_loc, xp=np)
                assert bool(ok) and bool(op_loc.domain_valid(st, p_loc, True, xp=np))
                if split_k == k and sub_i + 1 < len(sub_dts):
                    assert float(st.field_substep_elapsed_s[0]) > 0.0
                    bal_sub = m_loc.balances(st, p_loc)
                    assert float(np.max(np.abs(bal_sub["field_debit_sync"]))) < WATER_TOL
                    assert float(np.max(np.abs(bal_sub["outside"][sp_idx]))) < WATER_TOL
                    assert abs(float(bal_sub["total"][sp_idx])) < WATER_TOL
            rows.append(st)
        return rows

    def _as_np(tree):
        return jax.tree.map(np.asarray, tree)

    # (A) Neutral 3-port 55,000 mM Water: moving p_0, stationary collided p_1, disjoint p_2
    # Also splits tick k=2 (separation) into 3 sub-steps (Change 1+2 combined check).
    spec_n = parse_spec(_neutral_3port_water_raw(perm_during_overlap=False))
    m_n = get_model(spec_n.model)
    assert m_n.compensated_outside is True
    st0_n, p_n = _as_np(m_n.initial_values(spec_n))
    sp_w = list(spec_n.model.species_ids).index("S")
    all_rows_n = _rollout_neutral(spec_n, st0_n, p_n, 0, n_steps, split_k=2)
    hist_n = m_n.STATE_TYPE(
        *(np.stack([np.asarray(r[i]) for r in all_rows_n], axis=0) for i in range(len(st0_n)))
    )
    m_n.check_values(hist_n, spec_n)

    p_n_dev = jax.tree.map(jax.numpy.asarray, p_n)
    dev_bal_n = jax.jit(lambda r: m_n.device_balances(r, p_n_dev))
    max_sync_n = 0.0
    max_tot_n = 0.0
    max_out_n = np.zeros(3, dtype=np.float64)
    max_comp_n = np.zeros(3, dtype=np.float64)
    for row in all_rows_n:
        bh = m_n.balances(row, p_n)
        bd = dev_bal_n(row)
        assert OUTSIDE_PAIR_KEY not in bh and OUTSIDE_PAIR_KEY not in bd
        max_sync_n = max(
            max_sync_n,
            float(np.max(np.abs(bh["field_debit_sync"]))),
            float(np.max(np.abs(bd["field_debit_sync"]))),
        )
        out_h = np.abs(np.asarray(bh["outside"])[sp_w])
        out_d = np.abs(np.asarray(bd["outside"])[sp_w])
        max_out_n = np.maximum(max_out_n, np.maximum(out_h, out_d))
        max_tot_n = max(max_tot_n, abs(float(bh["total"][sp_w])), abs(float(bd["total"][sp_w])))
        max_comp_n = np.maximum(
            max_comp_n, np.abs(np.asarray(row.field_restage_delta_comp_fmol)[0])
        )

    assert max_sync_n < WATER_TOL, f"neutral field_debit_sync={max_sync_n}"
    assert float(max_out_n[0]) < WATER_TOL, f"moving p_0 outside={max_out_n[0]}"
    assert float(max_out_n[1]) < WATER_TOL, f"stationary collided p_1 outside={max_out_n[1]}"
    assert float(max_out_n[2]) < WATER_TOL, f"stationary disjoint p_2 outside={max_out_n[2]}"
    assert max_tot_n < WATER_TOL, f"neutral total={max_tot_n}"
    assert float(max_comp_n[0]) > 1e-13 and float(max_comp_n[1]) > 1e-13

    # (B) Mid-contact (k=4, 2nd contact) checkpoint persistence: disk + jit=False LiveMotorSession
    st_mid = all_rows_n[4]
    comp4 = np.asarray(st_mid.field_restage_delta_comp_fmol)[0]
    assert abs(float(comp4[0])) > 1e-13 and abs(float(comp4[1])) > 1e-13
    ckpt4 = Checkpoint(st_mid, p_n, 4 * dt, 4, event_index(spec_n, 4 * dt))
    snap_dir = write_snapshot(tmp_path / "water_mid_contact", spec_n, ckpt4)
    reloaded = load_snapshot(snap_dir).checkpoint
    assert (
        np.asarray(reloaded.state.field_restage_delta_comp_fmol).tobytes()
        == np.asarray(st_mid.field_restage_delta_comp_fmol).tobytes()
    )
    resumed_rows = _rollout_neutral(spec_n, reloaded.state, p_n, 4, n_steps)
    for a, b in zip(all_rows_n[-1], resumed_rows[-1], strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()

    # LiveMotorSession mid-contact save_snapshot/load_snapshot 0-ULP persistence on comp low-part
    # (compiled multi-step LiveMotorSession advance + mid-step reversal is in Tier-3 part6):
    spec_live = parse_spec(_neutral_3port_water_raw(perm_during_overlap=False, with_motor=True))
    m_live = get_model(spec_live.model)
    st0_l, p_l = _as_np(m_live.initial_values(spec_live))
    rows_l = _rollout_neutral(spec_live, st0_l, p_l, 0, 4)
    st_l4 = rows_l[-1]
    assert abs(float(st_l4.field_restage_delta_comp_fmol[0, 0])) > 1e-13
    ckpt_l4 = Checkpoint(st_l4, p_l, 4 * dt, 4, event_index(spec_live, 4 * dt))
    pol_host = WindowPolicy(window_steps=4, row_checks="host")
    live_dir = tmp_path / "water_live_host_mid"
    with LiveMotorSession(
        spec_live,
        policy=pol_host,
        checkpoint=ckpt_l4,
        live_direction=False,
        live_resistance=False,
        live_drag=False,
        live_ports=False,
    ) as sess:
        sess.save_snapshot(live_dir)
    with LiveMotorSession.load_snapshot(live_dir, policy=pol_host) as sess_r:
        for a, b in zip(st_l4, sess_r.checkpoint.state, strict=True):
            assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
        bal_live = m_live.balances(
            _as_np(sess_r.checkpoint.state), _as_np(sess_r.checkpoint.layout)
        )
        sp_wl = list(spec_live.model.species_ids).index("S")
        assert float(np.max(np.abs(bal_live["field_debit_sync"]))) < WATER_TOL
        assert float(np.max(np.abs(bal_live["outside"][sp_wl]))) < WATER_TOL
        assert abs(float(bal_live["total"][sp_wl])) < WATER_TOL

    # Planted fault 1: zeroing field_restage_delta_comp_fmol on the mid-contact checkpoint leaves
    # a permanent O(1e-13-1e-12 fmol) discrepancy on moving p_0 and stationary p_1 after separation.
    st_zero_comp = st_mid._replace(
        field_restage_delta_comp_fmol=np.zeros_like(st_mid.field_restage_delta_comp_fmol)
    )
    fault_rows = _rollout_neutral(spec_n, st_zero_comp, p_n, 4, n_steps)
    bal_fault = m_n.balances(fault_rows[-1], p_n)
    assert float(abs(bal_fault["field_debit_sync"][0, 0])) > 1e-13
    assert float(abs(bal_fault["field_debit_sync"][0, 1])) > 1e-13
    assert float(abs(bal_fault["outside"][sp_w, 0])) > 1e-13
    assert float(abs(bal_fault["outside"][sp_w, 1])) > 1e-13
    assert abs(float(bal_fault["total"][sp_w])) > 1e-13

    # Planted fault 2: NaN in field_restage_delta_comp_fmol fails domain_valid fail-closed.
    nan_comp = np.array(st_mid.field_restage_delta_comp_fmol, copy=True)
    nan_comp[0, 0] = np.nan
    st_nan = st_mid._replace(field_restage_delta_comp_fmol=nan_comp)
    assert not bool(m_n.operators[0].domain_valid(st_nan, p_n, True, xp=np))
    assert not bool(m_n.domain_valid(st_nan, p_n, True, xp=np))

    # (C) Nonzero Water flux DURING overlap: field_debit_sync < 4.75e-20 and check_values passes.
    spec_ov = parse_spec(_neutral_3port_water_raw(perm_during_overlap=True))
    st0_ov, p_ov = _as_np(m_n.initial_values(spec_ov))
    rows_ov = _rollout_neutral(spec_ov, st0_ov, p_ov, 0, n_steps, overlap_flux=True)
    hist_ov = m_n.STATE_TYPE(
        *(np.stack([np.asarray(r[i]) for r in rows_ov], axis=0) for i in range(len(st0_ov)))
    )
    m_n.check_values(hist_ov, spec_ov)
    max_sync_ov = max(
        float(np.max(np.abs(m_n.operators[0].own_ledgers(row, p_ov, xp=np)["field_debit_sync"])))
        for row in rows_ov
    )
    assert max_sync_ov < WATER_TOL, f"overlap-flux field_debit_sync={max_sync_ov}"

    # Standalone stationary disjoint_only 55,000 mM Water port: exact outside closure.
    raw_disj = _fr84_raw(
        c_cell=54999.0,
        c_grid_init={"form": "uniform", "concentration_mM": 55000.0},
        grid_shape=(4, 2, 1),
        spacing_m=(dx, dx, dx),
        bc_x="neumann",
        bc_y="neumann",
        bc_z="neumann",
        diffusivity=2e-9,
        footprint="nearest",
        k_exch=1,
        dt=dt,
        end=6 * dt,
        init_pos=(1.5 * dx, 0.5 * dx, 0.5 * dx),
        permeability=1e-8,
    )
    raw_disj["execution"]["jit"] = False
    raw_disj["model"]["operators"][0]["grid"]["storage_mode"] = "increment"
    raw_disj["model"]["operators"][0]["species"][0]["baseline_concentration_mM"] = 55000.0
    sp_disj = parse_spec(raw_disj)
    m_disj = get_model(sp_disj.model)
    op_disj = m_disj.operators[0]
    st_d, p_d = _as_np(m_disj.initial_values(sp_disj))
    ctrls_d = control_values(sp_disj, [k * dt for k in range(7)])
    sp_wd = list(sp_disj.model.species_ids).index("S")
    for k in range(6):
        ctrl = m_disj.CONTROL_TYPE(*(v[k] for v in ctrls_d))
        st_d, ok = op_disj.event(st_d, ctrl, p_d, xp=np)
        assert bool(ok)
        st_d, ok = op_disj.half_step(st_d, 0.5 * dt, ctrl, p_d, xp=np)
        assert bool(ok)
        di = np.array(st_d.amount_increment, copy=True)
        do = np.array(st_d.extracellular_amount_increment, copy=True)
        hm = np.array(st_d.membrane_transferred, copy=True)
        dw = -1.234567e-6
        di[sp_wd, 0] += dw
        do[sp_wd, 0] -= dw
        hm[sp_wd, 0] -= dw
        st_d = st_d._replace(
            amount_increment=di, extracellular_amount_increment=do, membrane_transferred=hm
        )
        st_d, ok = op_disj.half_step(st_d, 0.5 * dt, ctrl, p_d, xp=np)
        assert bool(ok) and bool(op_disj.domain_valid(st_d, p_d, True, xp=np))
        bal = m_disj.balances(st_d, p_d)
        assert float(np.max(np.abs(bal["field_debit_sync"]))) < WATER_TOL
        assert float(np.max(np.abs(bal["outside"][sp_wd]))) < WATER_TOL
        assert abs(float(bal["total"][sp_wd])) < WATER_TOL

    # (D) Buffered 3-port 55,000 mM Water + H/B/Cl repeated contact (host + device_balances)
    pos0_b = [0.5 * dx, 0.5 * dx, 0.5 * dx]
    pos1_b = [1.5 * dx, 0.5 * dx, 0.5 * dx]
    pos2_b = [4.5 * dx, 0.5 * dx, 0.5 * dx]
    raw_buf = _fr84_phase2b_raw(
        n_cells=3,
        overlap_mode="volume_partitioned",
        grid_shape=(6, 2, 1),
        spacing_m=(dx, dx, dx),
        footprint_law="nearest",
        k_exch=1,
        dt=dt,
        n_steps=n_steps,
        initial_positions=[pos0_b, pos1_b, pos2_b],
        trajectories={
            "p_0": [
                {"time": 0.0, "position_m": pos0_b},
                {"time": 1 * dt, "position_m": pos1_b},
                {"time": 2 * dt, "position_m": pos0_b},
                {"time": 3 * dt, "position_m": pos1_b},
                {"time": 4 * dt, "position_m": pos1_b},
                {"time": 5 * dt, "position_m": pos0_b},
                {"time": 6 * dt, "position_m": pos1_b},
                {"time": 7 * dt, "position_m": pos0_b},
                {"time": 8 * dt, "position_m": pos0_b},
            ]
        },
        leak_perm=1e-7,
    )
    raw_buf["model"]["species"].append({"id": "Water", "valence": 0, "standard_mu_RT": 0.0})
    for node in raw_buf["model"]["cells"]:
        node["initial_amount_fmol"]["Water"] = 54999.0 * node["volume_pL"]
    for node in raw_buf["model"]["extracellular"]:
        node["initial_amount_fmol"]["Water"] = 55000.0 * node["volume_pL"]
    for mem in raw_buf["model"]["membranes"]:
        mem["permeability_m_per_s"]["Water"] = 1e-8
    raw_buf["execution"]["material_balance_atol_fmol"]["Water"] = 1e-10
    op_b_raw = raw_buf["model"]["operators"][0]
    op_b_raw["grid"]["storage_mode"] = "increment"
    op_b_raw["species"].append(
        {
            "id": "Water",
            "diffusivity_m2_per_s": 2e-9,
            "baseline_concentration_mM": 55000.0,
            "initial": {"form": "uniform", "concentration_mM": 55000.0},
            "catalogue": None,
            "evidence": None,
        }
    )
    spec_b = parse_spec(raw_buf)
    m_b = get_model(spec_b.model)
    op_b = m_b.operators[0]
    st_b, p_b = _as_np(m_b.initial_values(spec_b))
    ctrls_b = control_values(spec_b, [k * dt for k in range(n_steps + 1)])
    sp_wb = list(spec_b.model.species_ids).index("Water")
    sp_hb = list(spec_b.model.species_ids).index("H")
    g_wb = [s.identity.id for s in spec_b.model.operators[0].species].index("Water")
    slots_b = np.asarray(p_b.field_port_outside_slots, dtype=np.int64)
    rows_b = [st_b]
    for k in range(n_steps):
        ctrl = m_b.CONTROL_TYPE(*(v[k] for v in ctrls_b))
        st_b, ok = op_b.event(st_b, ctrl, p_b, xp=np)
        assert bool(ok)
        st_b, ok = op_b.half_step(st_b, 0.5 * dt, ctrl, p_b, xp=np)
        assert bool(ok)
        sig = np.asarray(st_b.field_stage_volume_scale)
        di = np.array(st_b.amount_increment, copy=True)
        do = np.array(st_b.extracellular_amount_increment, copy=True)
        hm = np.array(st_b.membrane_transferred, copy=True)
        for pi, sl in enumerate(slots_b):
            if sig[pi] == 1.0:
                dw = -1.23456789e-6 * (pi + 1)
                dh = -1.11111e-7 * (pi + 1)
                di[sp_wb, pi] += dw
                do[sp_wb, sl] -= dw
                hm[sp_wb, pi] -= dw
                di[sp_hb, pi] += dh
                do[sp_hb, sl] -= dh
                hm[sp_hb, pi] -= dh
        st_b = st_b._replace(
            amount_increment=di, extracellular_amount_increment=do, membrane_transferred=hm
        )
        st_b, ok = op_b.half_step(st_b, 0.5 * dt, ctrl, p_b, xp=np)
        assert bool(ok) and bool(op_b.domain_valid(st_b, p_b, True, xp=np))
        rows_b.append(st_b)

    max_sync_b, max_tot_b = 0.0, 0.0
    max_out_b = np.zeros(3, dtype=np.float64)
    max_comp_b = np.zeros(3, dtype=np.float64)
    for row in rows_b:
        bh = m_b.balances(row, p_b)
        max_sync_b = max(max_sync_b, float(np.max(np.abs(bh["field_debit_sync"][g_wb]))))
        max_out_b = np.maximum(max_out_b, np.abs(np.asarray(bh["outside"])[sp_wb]))
        max_tot_b = max(max_tot_b, abs(float(bh["total"][sp_wb])))
        max_comp_b = np.maximum(
            max_comp_b, np.abs(np.asarray(row.field_restage_delta_comp_fmol)[g_wb])
        )
    row_zf = rows_b[4]._replace(
        field_restage_delta_comp_fmol=np.zeros_like(rows_b[4].field_restage_delta_comp_fmol)
    )
    max_fault_b = float(np.max(np.abs(m_b.balances(row_zf, p_b)["outside"][sp_wb])))

    assert max_sync_b < WATER_TOL
    assert all(float(max_out_b[i]) < WATER_TOL for i in range(3))
    assert max_tot_b < WATER_TOL
    assert float(max_comp_b[0]) > 1e-13 and float(max_comp_b[1]) > 1e-13
    assert max_fault_b > 1e-13

    # Buffered counter-ion low-part domain_valid refusal & summary folding check
    nan_bg = np.array(st_b.field_counter_ion_restage_delta_comp_fmol, copy=True)
    nan_bg[0] = np.nan
    st_b_nan = st_b._replace(field_counter_ion_restage_delta_comp_fmol=nan_bg)
    assert not bool(op_b.domain_valid(st_b_nan, p_b, True, xp=np))
    assert not bool(m_b.domain_valid(st_b_nan, p_b, True, xp=np))
    st_b_sum = st_b._replace(
        field_counter_ion_restage_delta_fmol=np.array([1.0, 2.0, 3.0]),
        field_counter_ion_restage_delta_comp_fmol=np.array([0.25, -0.5, 0.125]),
    )
    hist_b_sum = m_b.STATE_TYPE(*(np.asarray(v)[None] for v in st_b_sum))
    sum_b = op_b.summary(spec_b, spec_b.model.operators[0], None, hist_b_sum)
    assert sum_b["continuum_field_counter_ion_restage_delta_fmol"] == {
        "p_0": 1.25,
        "p_1": 1.5,
        "p_2": 3.125,
    }

    # (E) D148 static-absence on non-CFE composite world + fail-closed outside-pair guard
    spec_noncfe = parse_spec(definition())
    m_noncfe = get_model(spec_noncfe.model)
    assert m_noncfe.compensated_outside is False
    st_nc, p_nc = _as_np(m_noncfe.initial_values(spec_noncfe))
    bal_nc = m_noncfe.balances(st_nc, p_nc)
    assert OUTSIDE_PAIR_KEY not in bal_nc
    inner_st_nc = m_noncfe.inner.inner_state(st_nc)
    inner_p_nc = m_noncfe.inner.inner_layout(p_nc)
    j_default = str(
        jax.make_jaxpr(
            lambda s: surface_pump_v3.device_balances(
                s, inner_p_nc, structure=m_noncfe.inner.structure, keep_total_pair=True
            )
        )(inner_st_nc)
    )
    j_explicit_false = str(
        jax.make_jaxpr(
            lambda s: surface_pump_v3.device_balances(
                s,
                inner_p_nc,
                structure=m_noncfe.inner.structure,
                keep_total_pair=True,
                keep_outside_pair=False,
            )
        )(inner_st_nc)
    )
    assert j_default == j_explicit_false
    jaxpr_noncfe = str(jax.make_jaxpr(lambda s: m_noncfe.device_balances(s, p_nc))(st_nc))
    assert "_outside_pair" not in jaxpr_noncfe

    # Fail-closed guard: mutating result['outside'] without updating result['_outside_pair'] raises
    class _BrokenOutsideOp:
        LAW_ID = "test.broken_outside@1"

        def adjust_inner(self, row, p, *, xp):
            return row

        def ledger_terms(self, result, row, p, *, xp):
            result["outside"] = result["outside"] + 0.0
            return result, {}

    orig_ops = m_n.operators
    try:
        m_n.operators = (*orig_ops, _BrokenOutsideOp())
        guard_msg = r"updated result\['outside'\] without updating result\['_outside_pair'\]"
        with pytest.raises(RuntimeError, match=guard_msg):
            m_n.balances(all_rows_n[-1], p_n)
        with pytest.raises(RuntimeError, match=guard_msg):
            m_n._host_ledgers_split(all_rows_n[-1], p_n)
    finally:
        m_n.operators = orig_ops


def test_continuum_field_exchange_substep_splits_all_variants():
    """Change 1 (exact motor timing with fixed field clock): verify split field steps across
    all non-dormant continuum_field_exchange@1 variants (total/increment x disjoint/overlapping/
    buffered + phase2c finite_reservoir/axis_totals/full_faces, K_exch=1 and K_exch=2):
    - pending signed transfers carry through mid-step sign reversals with zero ledger residuals;
    - exchange, ADI diffusion, and port moves fire strictly on original field dates k*dt;
    - overshoot refused on host & JAX JIT; own_valid rejects out-of-range elapsed;
    - bind_check_steps accepts (0, (1+STEP_RTOL)*dt] and refuses <=0 / >dt;
    - host == JAX JIT bitwise identity on _field_tick_span_s and unsplit field steps (D148)."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    from cells.execution.schedule import control_values
    from cells.operators import continuum_field_exchange as cfe

    dt = 195.3125e-6  # exact binary64 1/5120 s (195.3125 us)
    sub_tick0 = (48.828125e-6, 48.828125e-6, 97.65625e-6)  # 48.83 us split + reversal + remainder
    sub_tick1 = (dt / 3.0, dt - dt / 3.0)

    # 1. Exact tick-span helper host == JAX JIT parity on dyadic and large non-dyadic step counts.
    jit_tick_span = jax.jit(
        lambda k_arr, dt_val: cfe._field_tick_span_s(k_arr, dt_val, xp=jnp)
    )
    for k_val, dt_val in ((0, dt), (1, dt), (17, dt), (10_000_000, 0.001), (10_000_001, 0.001)):
        k_np = np.asarray(k_val, dtype=np.int64)
        span_np = float(cfe._field_tick_span_s(k_np, dt_val, xp=np))
        span_j = float(np.asarray(jit_tick_span(jnp.asarray(k_val, dtype=jnp.int64), dt_val)))
        assert span_np == span_j
        # Exact Sterbenz sub-step sum matches span identically even at k = 10_000_000.
        t0 = float(np.float64(k_val) * dt_val)
        t1 = float(np.float64(k_val + 1) * dt_val)
        tm = t0 + 0.37 * (t1 - t0)
        assert (tm - t0) + (t1 - tm) == pytest.approx(span_np, rel=1e-15, abs=0.0)

    # 2. bind_check_steps accepts sub-steps in (0, (1 + STEP_RTOL)*dt] and refuses <=0, NaN, >dt.
    raw_chk = _fr84_raw(dt=dt, end=2 * dt, k_exch=2, diffusivity=1e-10)
    sp_chk = parse_spec(raw_chk)
    m_chk = get_model(sp_chk.model)
    op_chk = m_chk.operators[0]
    check_steps = op_chk.bind_check_steps(sp_chk, None, None, m_chk)
    check_steps(np.array([*sub_tick0, dt, dt * (1.0 + 0.5 * cfe.STEP_RTOL)]))
    for bad_steps in (
        np.array([0.0]),
        np.array([-1e-6]),
        np.array([float("nan")]),
        np.array([float("inf")]),
        np.array([dt * (1.0 + 2.0 * cfe.STEP_RTOL)]),
    ):
        with pytest.raises(ConfigError, match="step_size_mismatch"):
            check_steps(bad_steps)

    # Helper to build all non-dormant variants cleanly.
    def _build_variant(
        storage_mode: str,
        base_mode: str,
        k_exch: int,
        *,
        finite_res: bool = False,
        face_flux: str = cfe.FACE_FLUX_NONE,
    ):
        if base_mode == "buffered":
            raw = _fr84_phase2b_raw(
                buffered_outside=True,
                buffered_cell=False,
                n_cells=1,
                grid_shape=(4, 1, 1),
                spacing_m=(1e-5, 1e-5, 1e-5),
                d_h=1e-9,
                d_b=1e-9,
                leak_perm=0.0,
                k_exch=k_exch,
                dt=dt,
                n_steps=4,
                gradient_h=(2e-6, 0.0, 0.0),
                initial_positions=[[0.5e-5, 0.5e-5, 0.5e-5]],
                trajectories={
                    "p_0": [
                        {"time": 0.0, "position_m": [0.5e-5, 0.5e-5, 0.5e-5]},
                        {"time": float(k_exch) * dt, "position_m": [1.5e-5, 0.5e-5, 0.5e-5]},
                    ]
                },
            )
            cfe_op = next(o for o in raw["model"]["operators"] if o["law"] == cfe.LAW_ID)
        else:
            extra_ports = None
            if base_mode == "overlapping":
                extra_ports = [
                    {
                        "id": "p1",
                        "outside_node": "port_1",
                        "initial_position_m": [1.5e-6, 1.5e-6, 0.5e-6],
                        "waypoints": [
                            {"time": 0.0, "position_m": [1.5e-6, 1.5e-6, 0.5e-6]},
                            {"time": float(k_exch) * dt, "position_m": [2.5e-6, 1.5e-6, 0.5e-6]},
                        ],
                    }
                ]
            raw = _fr84_raw(
                grid_shape=(4, 2, 1),
                spacing_m=(1e-6, 1e-6, 1e-6),
                c_grid_init={
                    "form": "linear_gradient",
                    "base_mM": 1.0,
                    "gradient_mM_per_m": [5e5, 0.0, 0.0],
                },
                footprint="trilinear",
                init_pos=(1.5e-6, 1.5e-6, 0.5e-6),
                waypoints=[
                    {"time": 0.0, "position_m": [1.5e-6, 1.5e-6, 0.5e-6]},
                    {"time": float(k_exch) * dt, "position_m": [2.5e-6, 1.5e-6, 0.5e-6]},
                ],
                diffusivity=1e-10,
                permeability=0.0,
                dt=dt,
                end=4 * dt,
                k_exch=k_exch,
                bc_x="neumann",
                bc_y="neumann",
                bc_z="neumann",
                extra_ports=extra_ports,
            )
            cfe_op = next(o for o in raw["model"]["operators"] if o["law"] == cfe.LAW_ID)
            if base_mode == "overlapping":
                cfe_op["overlap_mode"] = cfe.OVERLAP_PARTITIONED
            if finite_res:
                cfe_op["grid"]["boundaries"]["x_low"] = {
                    "kind": "finite_reservoir",
                    "volume_pL": 10.0,
                    "initial_concentration_mM": {"S": 3.0},
                }
        cfe_op["grid"]["storage_mode"] = storage_mode
        if face_flux != cfe.FACE_FLUX_NONE:
            cfe_op["grid"]["face_flux_readout"] = face_flux
        spec = parse_spec(raw)
        model = get_model(spec.model)
        return spec, model

    def _slice_ctrl(ctrls, idx: int):
        return type(ctrls)(*(np.asarray(v)[idx] for v in ctrls))

    variants = [
        ("total", "disjoint", 1, False, cfe.FACE_FLUX_NONE),
        ("total", "disjoint", 2, False, cfe.FACE_FLUX_NONE),
        ("total", "overlapping", 1, False, cfe.FACE_FLUX_NONE),
        ("total", "overlapping", 2, False, cfe.FACE_FLUX_NONE),
        ("total", "buffered", 1, False, cfe.FACE_FLUX_NONE),
        ("total", "buffered", 2, False, cfe.FACE_FLUX_NONE),
        ("increment", "disjoint", 1, False, cfe.FACE_FLUX_NONE),
        ("increment", "disjoint", 2, False, cfe.FACE_FLUX_NONE),
        ("increment", "overlapping", 2, False, cfe.FACE_FLUX_NONE),
        ("increment", "buffered", 2, False, cfe.FACE_FLUX_NONE),
        ("total", "disjoint", 2, True, cfe.FACE_FLUX_AXIS_TOTALS),
        ("total", "overlapping", 2, True, cfe.FACE_FLUX_FULL_FACES),
        ("total", "buffered", 2, False, cfe.FACE_FLUX_AXIS_TOTALS),
    ]

    for storage_mode, base_mode, k_exch, finite_res, face_flux in variants:
        spec, model = _build_variant(
            storage_mode, base_mode, k_exch, finite_res=finite_res, face_flux=face_flux
        )
        op = model.operators[0]
        st, p = model.initial_values(spec)
        assert float(st.field_substep_elapsed_s[0]) == 0.0

        # Build exact split times covering K_exch ticks plus the start of the next exchange interval.
        times = [0.0, sub_tick0[0], sub_tick0[0] + sub_tick0[1]]
        sub_dts = list(sub_tick0)
        if k_exch == 2:
            times.extend([dt, dt + sub_tick1[0]])
            sub_dts.extend(sub_tick1)
        times.append(float(k_exch) * dt)
        t_arr = np.asarray(times, dtype=np.float64)
        ctrls = control_values(spec, t_arr)

        grid_field = (
            "field_amount_increment_fmol"
            if storage_mode == "increment"
            else "field_amount_fmol"
        )
        grid0 = np.asarray(getattr(st, grid_field)).copy()
        diff0 = np.asarray(st.field_diff_dissipated_energy_pJ).copy()

        # Signed transfer profile per sub-step: +dq, -1.5*dq (sign reversal!), +0.7*dq (+ extra for k_exch=2)
        scale_vec = [1.0, -1.5, 0.7] if k_exch == 1 else [1.0, -1.5, 0.7, -0.4, 0.6]
        s_rows = np.asarray(p.field_species_rows, dtype=np.int64)
        p_slots = np.asarray(p.field_port_outside_slots, dtype=np.int64)
        ref_sp = np.asarray(p.extracellular_amount_reference)[np.ix_(s_rows, p_slots)]
        # Small relative signed transfer keeps buffered/neutral amounts strictly positive & low LJ V.
        dq_unit = 1e-6 * ref_sp
        cum_uptake = np.zeros_like(dq_unit)

        for idx, (dt_sub, sc) in enumerate(zip(sub_dts, scale_vec, strict=True)):
            c_i = _slice_ctrl(ctrls, idx)
            st_ev, ok_ev = op.event(st, c_i, p, xp=np)
            assert bool(ok_ev)
            if idx == 0:
                restage_after_ev0 = np.asarray(st_ev.field_restage_delta_fmol).copy()
                pos_after_ev0 = np.asarray(st_ev.field_anchored_voxels).copy()
            else:
                # Mid-step / mid-interval event MUST NOT move port or re-stage!
                assert np.array_equal(np.asarray(st_ev.field_restage_delta_fmol), restage_after_ev0)
                assert np.array_equal(np.asarray(st_ev.field_anchored_voxels), pos_after_ev0)

            h = 0.5 * dt_sub
            st_h1, ok_h1 = op.half_step(st_ev, h, c_i, p, xp=np)
            assert bool(ok_h1)
            assert int(st_h1.field_half_phase[0]) == 1

            # Inject signed transfer on extracellular staging slot: inc_ext -= sc*dq_unit => uptake += sc*dq_unit.
            dq = sc * dq_unit
            inc_ext = np.asarray(st_h1.extracellular_amount_increment).copy()
            inc_ext[np.ix_(s_rows, p_slots)] -= dq
            st_mid = st_h1._replace(extracellular_amount_increment=inc_ext)
            cum_uptake = cum_uptake + dq

            st, ok_h2 = op.half_step(st_mid, h, c_i, p, xp=np)
            assert bool(ok_h2)
            assert int(st.field_half_phase[0]) == 0
            assert bool(op.domain_valid(st, p, True, xp=np))

            # Zero ledger residuals at EVERY split row.
            led = op.own_ledgers(st, p, xp=np)
            for k_led, val in led.items():
                tol_led = 1e-13 if "energy" in k_led else 1e-15
                assert float(np.max(np.abs(val))) <= tol_led, (
                    f"{storage_mode}/{base_mode}/K={k_exch} step {idx} {k_led}={val}"
                )

            is_final_exchange = idx == len(sub_dts) - 1
            if not is_final_exchange:
                # Grid & ADI diffusion untouched until original exchange date!
                assert np.array_equal(np.asarray(getattr(st, grid_field)), grid0)
                assert np.array_equal(np.asarray(st.field_diff_dissipated_energy_pJ), diff0)
                # Pending signed transfer carried cleanly across splits & sign reversals!
                np.testing.assert_allclose(
                    np.asarray(st.field_interval_uptake_fmol),
                    cum_uptake,
                    rtol=1e-10,
                    atol=1e-14 * float(np.max(ref_sp)),
                )
            else:
                # Original exchange date: elapsed reset to 0, step_count == K_exch, uptake committed!
                assert int(st.field_step_count[0]) == k_exch
                assert float(st.field_substep_elapsed_s[0]) == 0.0
                assert float(np.max(np.abs(st.field_interval_uptake_fmol))) == 0.0
                np.testing.assert_allclose(
                    np.asarray(st.field_last_interval_uptake_fmol),
                    cum_uptake,
                    rtol=1e-10,
                    atol=1e-14 * float(np.max(ref_sp)),
                )
                assert float(st.field_diff_dissipated_energy_pJ[0]) > 0.0
                assert not np.array_equal(np.asarray(getattr(st, grid_field)), grid0)

            # Check overshoot refusal from mid-step state (first sub-step leaves elapsed = 48.828125 us).
            if idx == 0:
                h_over = 0.5 * (dt - float(st.field_substep_elapsed_s[0]) + 10.0 * cfe.SUBSTEP_END_RTOL * dt)
                st_ov1, ok_ov1 = op.half_step(st, h_over, c_i, p, xp=np)
                assert not bool(ok_ov1)
                assert np.array_equal(
                    np.asarray(st_ov1.field_substep_elapsed_s),
                    np.asarray(st.field_substep_elapsed_s),
                )
                # Also verify phase-1 overshoot refusal in _second_half*.
                st_p1 = st._replace(field_half_phase=np.array([1], dtype=np.int64))
                _, ok_ov2 = op.half_step(st_p1, h_over, c_i, p, xp=np)
                assert not bool(ok_ov2)

        # Port move fires cleanly at exact exchange date t = K_exch * dt!
        c_end = _slice_ctrl(ctrls, len(sub_dts))
        st_moved, ok_moved = op.event(st, c_end, p, xp=np)
        assert bool(ok_moved)
        assert float(st_moved.field_interval_sample_time_s[0]) == pytest.approx(
            float(k_exch) * dt, rel=0.0, abs=1e-15
        )
        assert not np.array_equal(np.asarray(st_moved.field_restage_delta_fmol), restage_after_ev0)

    # 3. JAX JIT overshoot refusal + D148 bitwise host == JAX parity on unsplit step.
    spec_j, model_j = _build_variant("total", "disjoint", 2)
    op_j = model_j.operators[0]
    st_j0, p_j = model_j.initial_values(spec_j)
    ctrls_j = control_values(spec_j, np.array([0.0, dt], dtype=np.float64))
    c0_np = _slice_ctrl(ctrls_j, 0)
    c0_j = jax.tree.map(jnp.asarray, c0_np)
    st_j_dev = jax.tree.map(jnp.asarray, st_j0)
    p_j_dev = jax.tree.map(lambda x: jnp.asarray(x) if isinstance(x, np.ndarray) else x, p_j)

    @jax.jit
    def _jit_full_step(s_in, h_in, ctrl_in):
        s1, ok1 = op_j.event(s_in, ctrl_in, p_j_dev, xp=jnp)
        s2, ok2 = op_j.half_step(s1, h_in, ctrl_in, p_j_dev, xp=jnp)
        s3, ok3 = op_j.half_step(s2, h_in, ctrl_in, p_j_dev, xp=jnp)
        return s3, ok1 & ok2 & ok3

    # Unsplit host vs JAX JIT bitwise identity (D148):
    s_np1, ok_np1 = op_j.event(st_j0, c0_np, p_j, xp=np)
    s_np2, ok_np2 = op_j.half_step(s_np1, 0.5 * dt, c0_np, p_j, xp=np)
    s_np3, ok_np3 = op_j.half_step(s_np2, 0.5 * dt, c0_np, p_j, xp=np)
    assert bool(ok_np1 and ok_np2 and ok_np3)
    s_jx3, ok_jx3 = _jit_full_step(st_j_dev, jnp.asarray(0.5 * dt, dtype=jnp.float64), c0_j)
    assert bool(ok_jx3)
    assert float(s_np3.field_substep_elapsed_s[0]) == 0.0
    for f_np, f_jx in zip(s_np3, s_jx3, strict=True):
        assert np.array_equal(np.asarray(f_np), np.asarray(f_jx))

    # Overshoot refused identically on JAX JIT!
    st_mid_j = jax.tree.map(
        jnp.asarray, st_j0._replace(field_substep_elapsed_s=np.array([sub_tick0[0]], dtype=np.float64))
    )
    h_over_j = jnp.asarray(0.5 * (dt - sub_tick0[0] + 10.0 * cfe.SUBSTEP_END_RTOL * dt), dtype=jnp.float64)
    s_ov_j, ok_ov_j = _jit_full_step(st_mid_j, h_over_j, c0_j)
    assert not bool(ok_ov_j)
    assert np.array_equal(
        np.asarray(s_ov_j.field_substep_elapsed_s), np.array([sub_tick0[0]], dtype=np.float64)
    )

    # 4. own_valid* rejects negative, >= tick_span, NaN, and inf field_substep_elapsed_s.
    for storage_mode in ("total", "increment"):
        sp_v, m_v = _build_variant(storage_mode, "disjoint", 2)
        op_v = m_v.operators[0]
        st_v, p_v = m_v.initial_values(sp_v)
        assert bool(op_v.domain_valid(st_v, p_v, True, xp=np))
        for bad_el in (-1e-12, dt, dt * 1.1, float("nan"), float("inf")):
            st_bad = st_v._replace(field_substep_elapsed_s=np.array([bad_el], dtype=np.float64))
            assert not bool(op_v.domain_valid(st_bad, p_v, True, xp=np))







