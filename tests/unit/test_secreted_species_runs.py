"""Compiled runs of the secreted-species operators (D150 version 1; design §7).

Species-only worlds (validation/tissue/secreted_species_fixtures), every one started from a
pre-formed profile (the lead's ruling 5), through the runner and its host checks:
* a cell producing and secreting into its node, which clears and leaks to the bath, with saturable
  uptake back: every host check passes on every row, at IMEX and in the face-free world under RK4;
* idle claim 2: zero rates, and operators declared with no routes, give every field, observation
  and diagnostic bitwise equal to the composition without the operators;
* restart before, at and after a founder's schedule change and a replacement event, in process and
  through a written snapshot, bitwise; the newcomer's rates (its template's, zero included) apply
  exactly from the event step;
* a vector-window batch with device checks mixing per-world rates, K_M, V_max and k_u: bitwise
  against the reversed batch and within 1e-12 of each field's scale against each world's own run.
A few minutes of compiles; the tier-1 smoke tests are test_species_turnover.py,
test_species_exchange.py and test_secreted_species.py.
"""

import copy

import jax
import numpy as np
import pytest

from cells.definitions.specs import parse_spec
from cells.execution.runner import run
from cells.registry.models import get_model
from validation.tissue import secreted_species_fixtures as fx

jax.config.update("jax_enable_x64", True)

DT = 1e-3
EVENT = 0.006


def secretion(
    end=0.02,
    *,
    produce=1e-4,
    export=0.1,
    clear=0.5,
    vmax=1e6,
    km=5e-4,
    ku=None,
    solver=fx.IMEX,
    dt=DT,
    faces=True,
):
    builder = fx.secreting_cell if faces else fx.face_free
    raw = builder(end=end, dt=dt, solver=solver, observation_times=fx.grid_times(end, dt, end / 4))
    raw = fx.with_turnover(
        raw,
        [("produce", "cell_0", "production"), ("clear", "ecs_0", "clearance")],
        [("produce", "cell_0", [(0.0, produce)]), ("clear", None, [(0.0, clear)])],
    )
    routes = [
        ("secrete", "contact_0", "export", "first_order"),
        ("sink", "contact_0", "import", "saturable"),
    ]
    controls = [("secrete", "cell_0", [(0.0, export)]), ("sink", "cell_0", [(0.0, vmax, km)])]
    if ku is not None:
        routes.append(("take_up", "contact_0", "import", "first_order"))
        controls.append(("take_up", "cell_0", [(0.0, ku)]))
    return fx.with_exchange(raw, routes, controls)


def same(a, b):
    return all(
        np.asarray(x).tobytes() == np.asarray(y).tobytes() for x, y in zip(a, b, strict=True)
    )


def test_a_species_only_world_closes_every_host_check():
    from cells.registry.models import get_model

    spec = parse_spec(secretion())
    result = run(spec)  # Host checks on every accepted row; raise on failure.
    h = result.history
    assert np.all(np.asarray(h.turnover_produced_fmol)[-1] >= 0)
    assert np.asarray(h.exchange_moved_fmol)[-1][0] > 0 > np.asarray(h.exchange_moved_fmol)[-1][1]
    assert np.asarray(h.turnover_outside_cleared_fmol)[-1].sum() > 0
    summary = get_model(spec.model).summarize(result.history, result.diagnostics, spec)
    assert summary["operators"] == [fx.TURNOVER, fx.EXCHANGE]
    assert summary["exchange_species"] == {fx.SPECIES: dict(catalogue=None, evidence=None)}


def test_the_face_free_world_closes_every_host_check_under_rk4():
    """RK4 is guarded, not refused (§4.2): exact half-steps around @3's RK4 step, whose energy bound
    is the absolute 2e-8 pJ, in the face-free world of the operators' work."""
    spec = parse_spec(
        secretion(
            end=0.002, dt=1e-4, solver="rk4", faces=False, produce=1e-3, export=5.0, clear=2.0
        )
    )
    result = run(spec)
    assert result.diagnostics["max_energy_balance_error_pJ"] < 2e-8


def without_operators(raw):
    plain = copy.deepcopy(raw)
    plain["model"]["operators"] = []
    for key in ("turnover_controls", "exchange_controls"):
        del plain["experiment"][key]
    return plain


def test_idle_operators_equal_the_composition_without_them():
    raw = secretion(produce=0.0, export=0.0, clear=0.0, vmax=0.0)
    plain = run(parse_spec(without_operators(raw)))
    idle = run(parse_spec(raw))
    for name in type(plain.history)._fields:
        assert np.array_equal(
            np.asarray(getattr(idle.history, name)), np.asarray(getattr(plain.history, name))
        ), name
    for name, value in vars(plain.observations).items():
        assert np.array_equal(np.asarray(getattr(idle.observations, name)), np.asarray(value)), name
    for name, value in plain.diagnostics.items():
        assert idle.diagnostics[name] == value, name
    empty = copy.deepcopy(raw)
    for block in empty["model"]["operators"]:
        block["routes"] = []
    empty["experiment"]["turnover_controls"] = []
    empty["experiment"]["exchange_controls"] = []
    routeless = run(parse_spec(empty))
    for name in type(plain.history)._fields:
        assert np.array_equal(
            np.asarray(getattr(routeless.history, name)), np.asarray(getattr(plain.history, name))
        ), name


def swapped(template_rate):
    """Two cells; cell_0's founder changes its export rate at 3 ms, then is replaced at 6 ms by a
    newcomer whose template declares template_rate."""
    end = 0.01
    base = fx.world(
        cells=(("cell_0", 1.0), ("cell_1", 1.0)),
        nodes=(("ecs_0", 1.0), ("ecs_1", 1.0)),
        contacts=(("contact_0", "cell_0", "ecs_0"), ("contact_1", "cell_1", "ecs_1")),
        faces=(("face_0", "ecs_0", "bath", 1e-10, 1e-5), ("face_1", "ecs_1", "bath", 1e-10, 1e-5)),
        junctions=(("junction_0", "cell_0", "cell_1"),),
        end=end,
        observation_times=[0.0, 0.003, EVENT, 0.008, end],
        concentrations_mM=dict(cell_0=1e-3, cell_1=1e-3, ecs_0=5e-4, ecs_1=5e-4),
    )
    template = fx.template(base, "cell_0", "T", s_mM=1.2e-3)
    raw = fx.with_replacement(base, [template], [(EVENT, "cell_0", "T", "c0_new")])
    return fx.with_exchange(
        raw,
        [
            ("sec_0", "contact_0", "export", "first_order"),
            ("sec_1", "contact_1", "export", "first_order"),
        ],
        [("sec_0", "cell_0", [(0.0, 0.2), (0.003, 0.15)]), ("sec_1", "cell_1", [(0.0, 0.2)])],
        templates=[("T", {"sec_0": {"rate": template_rate}})],
    )


@pytest.mark.parametrize("template_rate", [0.1, 0.0])
def test_restart_across_a_schedule_change_and_an_event_is_bitwise(tmp_path, template_rate):
    from cells.records.io import load_snapshot, write_snapshot

    spec = parse_spec(swapped(template_rate))
    result = run(spec)
    moved = np.asarray(result.history.exchange_moved_fmol)[:, 0]
    k = int(round(EVENT / DT))
    if template_rate == 0.0:  # The founder's rate never applies after the event step.
        assert np.all(moved[k + 1 :] == moved[k]) and moved[k] > moved[k - 1]
    for t in (0.002, 0.003, EVENT, 0.008):
        checkpoint = result.checkpoint_at(t)
        resumed = run(spec, checkpoint)
        for a, b in zip(resumed.history, result.history, strict=True):
            assert np.array_equal(np.asarray(a), np.asarray(b)[checkpoint.step_index :]), t
    checkpoint = result.checkpoint_at(EVENT)
    write_snapshot(tmp_path / "checkpoint", result.spec, checkpoint)
    loaded = load_snapshot(tmp_path / "checkpoint")
    again = run(loaded.spec, loaded.checkpoint)
    for a, b in zip(again.history, result.history, strict=True):
        assert np.array_equal(np.asarray(a), np.asarray(b)[checkpoint.step_index :])


def test_a_vector_batch_mixes_per_world_rates_and_law_parameters():
    from cells.execution.batch import BatchSpec, WorldSpec
    from cells.execution.vector_windows import run_vector_windowed
    from cells.execution.windows import WindowPolicy

    specs = [
        parse_spec(secretion(export=0.1, vmax=1e6, km=5e-4, ku=1e-6)),
        parse_spec(secretion(export=0.3, vmax=3e6, km=1e-3, ku=3e-6, produce=2e-4)),
        parse_spec(secretion(export=0.05, vmax=5e5, km=2e-4, ku=2e-6, clear=1.0)),
    ]

    def batch(order):
        worlds = tuple(WorldSpec(i + 1, specs[j]) for i, j in enumerate(order))
        return run_vector_windowed(
            BatchSpec(worlds, len(worlds), 10**6, 2**31), WindowPolicy(4, "checkpoints")
        )

    forward, backward = batch([0, 1, 2]), batch([2, 1, 0])
    for k, spec in enumerate(specs):
        final = forward.worlds[k + 1].final.state
        assert same(final, backward.worlds[3 - k].final.state)
        single = run(spec).history
        for name in type(final)._fields:
            a, b = np.asarray(getattr(final, name)), np.asarray(getattr(single, name))[-1]
            scale = np.max(np.abs(b), initial=0.0)
            if name.endswith("_work_pJ"):  # Differences of free energies: their magnitudes.
                partner = name.replace("_work_pJ", "_energy_magnitude_pJ")
                if hasattr(single, partner):
                    scale = max(scale, np.max(np.asarray(getattr(single, partner))[-1]))
            assert np.max(np.abs(a - b), initial=0.0) <= 1e-12 * scale + 1e-30, (k, name)


def test_a_flux_beyond_the_pool_refuses_the_compiled_step_and_keeps_the_start_state():
    """An export flux larger than the cell's pool over the step: the composite's checked step is
    refused and returns its start state bit for bit (no clipping, no repair)."""
    import jax.numpy as jnp

    from cells.definitions import pump_composite_spec as cs
    from cells.registry.models import get_model

    raw = fx.secreting_cell(end=0.004)
    raw = fx.with_exchange(
        raw, [("burst", "contact_0", "export", "flux")], [("burst", "cell_0", [(0.0, 1e-6)])]
    )
    spec = parse_spec(raw)
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    controls = cs.control_values(spec, [0.0])
    control = type(controls)(*(jnp.asarray(v[0]) for v in controls))
    step = jax.jit(lambda x, c: model.checked_step(x, jnp.asarray(DT), c, p, p.active))
    moved, ok = step(state, control)
    assert bool(ok)
    assert float(np.asarray(moved.exchange_moved_fmol)[0]) == pytest.approx(1e-6 * DT, rel=1e-14)
    pool = float(np.asarray(p.amount_reference)[3, 0])  # 1e-3 fmol of S.
    refused, ok = step(state, control._replace(exchange_rate=jnp.asarray([2 * pool / DT])))
    assert not bool(ok)
    assert same(refused, state)

# ------------------------------------------------------------------ FR-84 compiled end-to-end continuum field runs


def _fr84_single_port_world(
    *,
    c_cell,
    v_cell,
    c_grid_init,
    perm_a,
    perm_b=0.0,
    dt=0.01,
    end=0.10,
    k_exch=5,
    diffusivity=5e-12,
    init_pos=(0.8e-6, 1.0e-6, 0.5e-6),
    waypoints=None,
    obs_times=None,
):
    """Single-port 2-route template with fixed compiled shape (grid (2,2,1), trilinear, 2 passive routes)
    so zero-uptake, deep depletion stationary/moving, secretion, and shared-stock 2-route reuse ONE compile."""
    from cells.kinds import passive_routes
    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe
    from validation.tissue import secreted_species_fixtures as fx

    grid_shape = (2, 2, 1)
    spacing_m = (1e-6, 1e-6, 1e-6)
    nx, ny, nz = grid_shape
    dx, dy, dz = spacing_m
    v_vox = 1e15 * dx * dy * dz  # 1e-3 pL
    low = (0.0, 0.0, 0.0)
    boundaries = {
        "x_low": {"kind": "periodic"},
        "x_high": {"kind": "periodic"},
        "y_low": {"kind": "periodic"},
        "y_high": {"kind": "periodic"},
        "z_low": {"kind": "neumann"},
        "z_high": {"kind": "neumann"},
    }
    xs = (np.arange(nx) + 0.5) * dx
    ys = (np.arange(ny) + 0.5) * dy
    zs = (np.arange(nz) + 0.5) * dz
    Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
    c_arr = (
        c_grid_init["base_mM"]
        + c_grid_init["gradient_mM_per_m"][0] * X
        + c_grid_init["gradient_mM_per_m"][1] * Y
        + c_grid_init["gradient_mM_per_m"][2] * Z
    )
    fp_kind = cg.FOOTPRINT_NAMES["trilinear"]
    idx, w = cg.compute_stencils(
        np.asarray([init_pos], dtype=np.float64),
        np.asarray(low, dtype=np.float64),
        np.asarray(spacing_m, dtype=np.float64),
        grid_shape,
        np.asarray([True, True, False]),
        np.asarray([fp_kind], dtype=np.int64),
        np.asarray([0.0], dtype=np.float64),
        cg.FOOTPRINT_SIZES[fp_kind],
        xp=np,
    )
    c0_sample = float(cg.sample_ports(c_arr[None, ...] * v_vox, idx, w, xp=np)[0, 0] / v_vox)
    n_steps = int(round(end / dt))
    if obs_times is None:
        obs_times = [round(i * dt, 10) for i in range(n_steps + 1)]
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
                    "volume_pL": v_cell,
                    "initial_amount_fmol": {
                        "Na": 10.0 * v_cell,
                        "K": 140.0 * v_cell,
                        "Cl": 150.0 * v_cell,
                        "S": c_cell * v_cell,
                    },
                    "fixed_charge_equivalent_fmol": 0.0,
                    "initial_charge_C": 0.0,
                }
            ],
            "extracellular": [
                {
                    "id": "port_0",
                    "volume_pL": v_vox,
                    "initial_amount_fmol": {
                        "Na": 145.0 * v_vox,
                        "K": 5.0 * v_vox,
                        "Cl": 150.0 * v_vox,
                        "S": c0_sample * v_vox,
                    },
                    "fixed_charge_equivalent_fmol": 0.0,
                    "initial_charge_C": 0.0,
                    "reservoir": False,
                    "boundary_potential_V": 0.0,
                }
            ],
            "closure": {
                "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
                "gauge_reference": "port_0",
            },
            "membranes": [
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
            ],
            "channels": [],
            "junctions": [],
            "faces": [],
            passive_routes.MODEL_KEY: [
                {
                    "id": "s_route_a",
                    "patch": "mem_0",
                    "law": "cells.route.passive_neutral_permeation@1",
                    "species": "S",
                    "permeability_m_per_s": perm_a,
                },
                {
                    "id": "s_route_b",
                    "patch": "mem_0",
                    "law": "cells.route.passive_neutral_permeation@1",
                    "species": "S",
                    "permeability_m_per_s": perm_b,
                },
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
                    "ports": [
                        {
                            "id": "p0",
                            "outside_node": "port_0",
                            "footprint": {"law": "trilinear"},
                            "exchange_interval_steps": k_exch,
                            "initial_position_m": list(init_pos),
                        }
                    ],
                }
            ],
        },
        "experiment": {
            "end_time": end,
            "observation_times": obs_times,
            "membrane_controls": [
                {"membrane_id": "mem_0", "schedule": [{"time": 0.0, "availability": 1.0}]}
            ],
            "channel_controls": [],
            "pump_controls": [],
            "calcium_pump_controls": [],
            "junction_controls": [],
            cfe.TRAJECTORIES_KEY: {} if waypoints is None else {"p0": waypoints},
        },
        "execution": {
            "backend": "cpu",
            "solver": fx.IMEX,
            "field_solver": "cells.solver.capacitive_reduction_gauged_damped_newton@2",
            "precision": "float64",
            "dt": dt,
            "max_steps": n_steps + 4,
            "capacity": 1,
            "extracellular_capacity": 1,
            "membrane_capacity": 1,
            "edge_capacity": 0,
            "face_capacity": 0,
            "channel_capacity": 0,
            "max_trace_bytes": 1 << 28,
            "jit": True,
            "material_balance_atol_fmol": {"Na": 1e-10, "K": 1e-10, "Cl": 1e-10, "S": 1e-10},
        },
    }


def _verify_continuum_ledgers_and_audit(result, *, check_audit=True):
    spec = result.spec
    model = get_model(spec.model)
    _, p = model.initial_values(spec)
    rows = [
        model.STATE_TYPE(*(np.asarray(v)[i] for v in result.history))
        for i in range(len(result.times))
    ]
    for row in rows:
        b = model.balances(row, p)
        assert abs(float(b["energy"])) < 1e-12
        assert abs(float(b["field_grid_energy"])) < 1e-12
        assert float(np.max(np.abs(b["field_material"]))) < 1e-13
        assert float(np.max(np.abs(b["field_debit_sync"]))) < 1e-13
    if check_audit:
        k_exch = int(p.field_exchange_interval_steps)
        v_vox = float(p.field_voxel_volume_pL)
        for m_idx in range(0, len(rows) - k_exch, k_exch):
            row_start = rows[m_idx]
            row_end = rows[m_idx + k_exch]
            assert abs(float(row_end.field_interval_sample_time_s[0]) - float(result.times[m_idx])) <= 1e-15
            voxels = np.asarray(row_end.field_anchored_voxels)
            weights = np.asarray(row_end.field_anchored_weights)
            raw_grid = np.asarray(row_start.field_amount_fmol)
            for s_i in range(raw_grid.shape[0]):
                flat = raw_grid[s_i].ravel()
                for p_i in range(voxels.shape[0]):
                    c_hat = float(np.sum(weights[p_i] * flat[voxels[p_i]]) / v_vox)
                    c_rec = float(row_end.field_sampled_concentration_mM[s_i, p_i])
                    assert abs(c_hat - c_rec) / c_hat < 1e-14
    return rows


def test_continuum_field_exchange_single_port_conservation_depletion_secretion_shared_and_audit(
    tmp_path, monkeypatch
):
    """FR-84 compiled end-to-end single-port suite (one shared XLA compile, ~25 s cold on 1 core):
    (1) zero-uptake translation across periodic seams with exact 0.0 voxel drift, (2) deep depletion
    to c/c_0 <= 1e-4 stationary & moving with < 1e-12 pJ energy closure on both mid-interval and
    boundary steps, (3) secretion with Q_stencil > 0, (4) shared-stock two-route debit-once sync,
    (5) raw-voxel audit reconstruction (< 1e-14 rel) & planted maintained-bath rejection, and
    (6) run_view metadata write & validation."""
    from cells.execution.runner import run
    from cells.operators import continuum_field_exchange as cfe
    from cells.records import run_view
    from cells.records.io import write_run

    grad = {"form": "linear_gradient", "base_mM": 0.2, "gradient_mM_per_m": [2e5, 1e5, 0.0]}

    # 1. Zero-uptake moving across periodic seams -> exact IEEE-754 0.0 voxel drift
    res_zero = run(
        parse_spec(
            _fr84_single_port_world(
                c_cell=1.0,
                v_cell=1.0,
                c_grid_init=grad,
                perm_a=0.0,
                dt=0.01,
                end=0.10,
                k_exch=5,
                diffusivity=0.0,
                init_pos=(0.0, 0.0, 0.5e-6),
                waypoints=[
                    {"time": 0.0, "position_m": [0.0, 0.0, 0.5e-6]},
                    {"time": 0.10, "position_m": [2.0e-6, 2.0e-6, 0.5e-6]},
                ],
            )
        )
    )
    rows_zero = _verify_continuum_ledgers_and_audit(res_zero)
    assert np.array_equal(rows_zero[0].field_amount_fmol, rows_zero[-1].field_amount_fmol)
    assert float(rows_zero[-1].field_stencil_dissipated_energy_pJ[0]) == 0.0
    assert float(rows_zero[-1].field_diff_dissipated_energy_pJ[0]) == 0.0

    # 2a. Deep depletion stationary (c/c_0 <= 1e-4, K_exch = 5 -> checks mid-interval & boundary rows)
    res_stat = run(
        parse_spec(
            _fr84_single_port_world(
                c_cell=1e-7,
                v_cell=500.0,
                c_grid_init=grad,
                perm_a=1e-7,
                dt=0.01,
                end=5.00,
                k_exch=5,
                diffusivity=5e-12,
                init_pos=(0.8e-6, 1.0e-6, 0.5e-6),
            )
        )
    )
    rows_stat = _verify_continuum_ledgers_and_audit(res_stat)
    c0_stat = float(rows_stat[0].field_sampled_concentration_mM[0, 0])
    c_end_stat = float(rows_stat[-1].field_post_exchange_concentration_mM[0, 0])
    assert c_end_stat / c0_stat <= 1e-4
    assert float(rows_stat[-1].field_stencil_dissipated_energy_pJ[0]) > 0.0
    assert float(rows_stat[-1].field_diff_dissipated_energy_pJ[0]) > 0.0

    # 2b. Deep depletion moving (c/c_0 <= 1e-4) + independent audit + planted maintained-bath rejection
    res_mov = run(
        parse_spec(
            _fr84_single_port_world(
                c_cell=1e-7,
                v_cell=500.0,
                c_grid_init=grad,
                perm_a=1e-7,
                dt=0.01,
                end=5.00,
                k_exch=5,
                diffusivity=5e-12,
                init_pos=(0.2e-6, 0.4e-6, 0.5e-6),
                waypoints=[
                    {"time": 0.0, "position_m": [0.2e-6, 0.4e-6, 0.5e-6]},
                    {"time": 2.50, "position_m": [1.3e-6, 1.4e-6, 0.5e-6]},
                    {"time": 5.00, "position_m": [1.9e-6, 1.8e-6, 0.5e-6]},
                ],
            )
        )
    )
    rows_mov = _verify_continuum_ledgers_and_audit(res_mov)
    c0_mov = float(rows_mov[0].field_sampled_concentration_mM[0, 0])
    c_end_mov = float(rows_mov[-1].field_post_exchange_concentration_mM[0, 0])
    assert c_end_mov / c0_mov <= 1e-4
    assert float(rows_mov[-1].field_stencil_dissipated_energy_pJ[0]) > 0.0
    assert float(rows_mov[-1].field_diff_dissipated_energy_pJ[0]) > 0.0
    # Planted maintained-bath substitution at final interval: holding constant c0_mov triggers > 99% mismatch
    v_vox = 1e-3
    row_pre = rows_mov[-6]
    row_fin = rows_mov[-1]
    c_hat_fin = float(
        np.sum(
            np.asarray(row_fin.field_anchored_weights)[0]
            * np.asarray(row_pre.field_amount_fmol)[0].ravel()[np.asarray(row_fin.field_anchored_voxels)[0]]
        )
        / v_vox
    )
    assert abs(c_hat_fin - c0_mov) / c_hat_fin > 0.50

    # 3. Secretion (efflux from cell into gradient grid -> Q_stencil > 0 & < 1e-12 pJ closure)
    res_sec = run(
        parse_spec(
            _fr84_single_port_world(
                c_cell=20.0,
                v_cell=1.0,
                c_grid_init=grad,
                perm_a=2e-8,
                dt=0.01,
                end=0.10,
                k_exch=5,
                diffusivity=5e-12,
                init_pos=(0.9e-6, 0.8e-6, 0.5e-6),
            )
        )
    )
    rows_sec = _verify_continuum_ledgers_and_audit(res_sec)
    assert float(rows_sec[-1].field_debited_fmol[0, 0]) < -1e-4
    assert float(rows_sec[-1].field_stencil_dissipated_energy_pJ[0]) > 0.0
    assert float(rows_sec[-1].field_diff_dissipated_energy_pJ[0]) > 0.0

    # 4. Shared-stock multi-route port: two passive routes sharing port_0 debit the grid once
    res_shared = run(
        parse_spec(
            _fr84_single_port_world(
                c_cell=0.05,
                v_cell=1.0,
                c_grid_init=grad,
                perm_a=3e-8,
                perm_b=2e-8,
                dt=0.01,
                end=0.10,
                k_exch=5,
                diffusivity=5e-12,
                init_pos=(0.8e-6, 0.9e-6, 0.5e-6),
            )
        )
    )
    rows_sh = _verify_continuum_ledgers_and_audit(res_shared)
    # Sum of both routes' passive_transferred equals grid debited amount (plus staging residual)
    s_idx = list(res_shared.spec.model.species_ids).index("S")
    transferred = float(np.sum(np.asarray(rows_sh[-1].passive_transferred)[s_idx]))
    debited = float(rows_sh[-1].field_debited_fmol[0, 0])
    assert transferred > 0.0 and abs(transferred - debited) <= 1e-13

    # 5. run_view write + validate for continuum_field_exchange@1
    monkeypatch.setattr(run_view, "_engine_source", lambda root=None: None)
    write_run(tmp_path / "fr84_view", res_zero, view=run_view.Request({"label": "fr84"}))
    view = (tmp_path / "fr84_view" / "view.json").read_text()
    assert cfe.LAW_ID in view and "continuum_field" in view


def test_continuum_field_exchange_distinct_ports_preserve_opposing_dissipation_heat():
    """FR-84 Invariant 2 Case B (one compiled 2-port shape, ~20 s cold on 1 core): a polarized cell
    at c_c = 5.5 mM facing two distinct physical ports (10 mM vs 1 mM) has net flux J_net ~ 0 while
    retaining macroscopic opposing-port dissipation heat Q_true > 0 matching the analytical rate."""
    import math

    from cells.execution.runner import run
    from cells.kinds import passive_routes
    from cells.laws.electrochemistry import R
    from cells.operators import continuum_field_exchange as cfe
    from validation.tissue import secreted_species_fixtures as fx

    nx, dx = 8, 10e-6
    v_vox = 1e15 * dx**3  # 1.0 pL
    c_grid = [10.0, 10.0, 10.0, 10.0, 1.0, 1.0, 1.0, 1.0]
    raw = {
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
                    "initial_amount_fmol": {"Na": 10.0, "K": 140.0, "Cl": 150.0, "S": 5.5},
                    "fixed_charge_equivalent_fmol": 0.0,
                    "initial_charge_C": 0.0,
                }
            ],
            "extracellular": [
                {
                    "id": "port_hi",
                    "volume_pL": v_vox,
                    "initial_amount_fmol": {"Na": 145.0, "K": 5.0, "Cl": 150.0, "S": 10.0 * v_vox},
                    "fixed_charge_equivalent_fmol": 0.0,
                    "initial_charge_C": 0.0,
                    "reservoir": False,
                    "boundary_potential_V": 0.0,
                },
                {
                    "id": "port_lo",
                    "volume_pL": v_vox,
                    "initial_amount_fmol": {"Na": 145.0, "K": 5.0, "Cl": 150.0, "S": 1.0 * v_vox},
                    "fixed_charge_equivalent_fmol": 0.0,
                    "initial_charge_C": 0.0,
                    "reservoir": False,
                    "boundary_potential_V": 0.0,
                },
            ],
            "closure": {
                "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
                "gauge_reference": "port_hi",
            },
            "membranes": [
                {
                    "id": "mem_hi",
                    "inside": "cell_0",
                    "outside": "port_hi",
                    "area_m2": 1e-10,
                    "capacitance_F": 1e-12,
                    "permeability_m_per_s": {"Na": 0.0, "K": 0.0, "Cl": 0.0, "S": 0.0},
                    "law": "cells.route.constant_field@1",
                    "pump": None,
                    "calcium_pump": None,
                },
                {
                    "id": "mem_lo",
                    "inside": "cell_0",
                    "outside": "port_lo",
                    "area_m2": 1e-10,
                    "capacitance_F": 1e-12,
                    "permeability_m_per_s": {"Na": 0.0, "K": 0.0, "Cl": 0.0, "S": 0.0},
                    "law": "cells.route.constant_field@1",
                    "pump": None,
                    "calcium_pump": None,
                },
            ],
            "channels": [],
            "junctions": [],
            "faces": [],
            passive_routes.MODEL_KEY: [
                {
                    "id": "r_hi",
                    "patch": "mem_hi",
                    "law": "cells.route.passive_neutral_permeation@1",
                    "species": "S",
                    "permeability_m_per_s": 1e-8,  # kappa = 1e-3 pL/s
                },
                {
                    "id": "r_lo",
                    "patch": "mem_lo",
                    "law": "cells.route.passive_neutral_permeation@1",
                    "species": "S",
                    "permeability_m_per_s": 1e-8,
                },
            ],
            "operators": [
                {
                    "law": cfe.LAW_ID,
                    "grid": {
                        "shape": [nx, 1, 1],
                        "low_m": [0.0, 0.0, 0.0],
                        "spacing_m": [dx, dx, dx],
                        "boundaries": {
                            "x_low": {"kind": "neumann"},
                            "x_high": {"kind": "neumann"},
                            "y_low": {"kind": "neumann"},
                            "y_high": {"kind": "neumann"},
                            "z_low": {"kind": "neumann"},
                            "z_high": {"kind": "neumann"},
                        },
                    },
                    "species": [
                        {
                            "id": "S",
                            "diffusivity_m2_per_s": 0.0,
                            "initial": {"form": "explicit_array", "concentration_mM": c_grid},
                            "catalogue": None,
                            "evidence": None,
                        }
                    ],
                    "ports": [
                        {
                            "id": "p_hi",
                            "outside_node": "port_hi",
                            "footprint": {"law": "nearest"},
                            "exchange_interval_steps": 1,
                            "initial_position_m": [1.5 * dx, 0.5 * dx, 0.5 * dx],
                        },
                        {
                            "id": "p_lo",
                            "outside_node": "port_lo",
                            "footprint": {"law": "nearest"},
                            "exchange_interval_steps": 1,
                            "initial_position_m": [6.5 * dx, 0.5 * dx, 0.5 * dx],
                        },
                    ],
                }
            ],
        },
        "experiment": {
            "end_time": 0.10,
            "observation_times": [round(i * 0.01, 6) for i in range(11)],
            "membrane_controls": [
                {"membrane_id": "mem_hi", "schedule": [{"time": 0.0, "availability": 1.0}]},
                {"membrane_id": "mem_lo", "schedule": [{"time": 0.0, "availability": 1.0}]},
            ],
            "channel_controls": [],
            "pump_controls": [],
            "calcium_pump_controls": [],
            "junction_controls": [],
            cfe.TRAJECTORIES_KEY: {},
        },
        "execution": {
            "backend": "cpu",
            "solver": fx.IMEX,
            "field_solver": "cells.solver.capacitive_reduction_gauged_damped_newton@2",
            "precision": "float64",
            "dt": 0.01,
            "max_steps": 14,
            "capacity": 1,
            "extracellular_capacity": 2,
            "membrane_capacity": 2,
            "edge_capacity": 0,
            "face_capacity": 0,
            "channel_capacity": 0,
            "max_trace_bytes": 1 << 28,
            "jit": True,
            "material_balance_atol_fmol": {"Na": 1e-10, "K": 1e-10, "Cl": 1e-10, "S": 1e-10},
        },
    }
    res = run(parse_spec(raw))
    rows = _verify_continuum_ledgers_and_audit(res)
    fin = rows[-1]
    deb_hi, deb_lo = float(fin.field_debited_fmol[0, 0]), float(fin.field_debited_fmol[0, 1])
    assert deb_hi > 0.0 and deb_lo < 0.0
    assert abs(deb_hi + deb_lo) <= 1e-14
    q_dot_true = 1e-3 * 0.5 * 1e-3 * R * 310.0 * (10.0 - 1.0) * math.log(10.0 / 1.0)
    q_got = float(np.sum(fin.passive_dissipated_energy_pJ))
    assert abs(q_got - q_dot_true * 0.10) <= 2e-3 * (q_dot_true * 0.10)


def test_continuum_field_exchange_phase2a_two_cell_overlapping_moving_permutation_and_restart(
    tmp_path, monkeypatch
):
    """FR-84 Phase 2a compiled 2-cell pure-finite overlapping moving world (~25 s cold on 1 core):
    - Pure finite 2-component closure (closure.gauge_references=['port_0', 'port_1']) with
      overlap_mode='volume_partitioned', K_exch=2, trilinear footprints on a 4x2x1 steep gradient;
    - Dynamic sigma_p transitions across 4 intervals: 62.5% overlap (W_v=1.25, sigma=0.8) ->
      100% overlap (W_v=2.0, sigma=0.5) -> disjoint (W_v=1.0, sigma=1.0) -> 62.5% overlap (0.8),
      with simultaneous uptake (2 shared passive routes on cell_0) + secretion (cell_1);
    - Verifies < 1e-12 pJ whole-system & grid-isolated energy closure at every mid-interval and
      boundary row, exact reversed-cell-enumeration permutation invariance, 6-check raw-voxel
      audit (<= 8 eps) + maintained-frame substitution rejection, slot-debit conservation,
      row_checks='device' bitwise parity, bitwise checkpoint restart (mid-interval & boundary),
      and run_view validation."""
    from cells.kinds import passive_routes
    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe
    from cells.records import run_view
    from cells.records.io import write_run
    from tests.window_row_check_fixtures import assert_same_windows, windows
    from validation.tissue import secreted_species_fixtures as fx

    grid_shape = (4, 2, 1)
    nx, ny, nz = grid_shape
    dx = 1e-6
    spacing_m = (dx, dx, dx)
    v_vox = 1e15 * dx**3  # 1e-3 pL
    low = (0.0, 0.0, 0.0)
    c_grid_init = {"form": "linear_gradient", "base_mM": 0.4, "gradient_mM_per_m": [6e5, 3e5, 0.0]}
    xs = (np.arange(nx) + 0.5) * dx
    ys = (np.arange(ny) + 0.5) * dx
    zs = (np.arange(nz) + 0.5) * dx
    Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
    c_arr = (
        c_grid_init["base_mM"]
        + c_grid_init["gradient_mM_per_m"][0] * X
        + c_grid_init["gradient_mM_per_m"][1] * Y
    )
    dt, end, k_exch = 0.01, 0.08, 2  # 8 steps = 4 intervals; window_steps=3 hits mid-interval(3) & bnd(6)

    # Trajectory: t=0 62.5% overlap (W_v=1.25, sigma=0.8) -> t=0.02 100% overlap (W_v=2.0, sigma=0.5)
    # -> t=0.04 disjoint (sigma=1.0) -> t=0.06 back to 62.5% overlap (sigma=0.8)
    wps_a = [
        {"time": 0.0, "position_m": [1.125 * dx, 0.5 * dx, 0.5 * dx]},
        {"time": 0.02, "position_m": [1.5 * dx, 0.5 * dx, 0.5 * dx]},
        {"time": 0.04, "position_m": [0.5 * dx, 0.5 * dx, 0.5 * dx]},
        {"time": 0.06, "position_m": [1.125 * dx, 0.5 * dx, 0.5 * dx]},
    ]
    wps_b = [
        {"time": 0.0, "position_m": [1.875 * dx, 0.5 * dx, 0.5 * dx]},
        {"time": 0.02, "position_m": [1.5 * dx, 0.5 * dx, 0.5 * dx]},
        {"time": 0.04, "position_m": [3.5 * dx, 0.5 * dx, 0.5 * dx]},
        {"time": 0.06, "position_m": [1.875 * dx, 0.5 * dx, 0.5 * dx]},
    ]
    cell_specs = [
        dict(
            cid="cell_0",
            oid="port_0",
            mid="mem_0",
            pid="p0",
            c_cell=0.05,
            routes=[("r0_a", 4e-8), ("r0_b", 2e-8)],
            wps=wps_a,
        ),
        dict(
            cid="cell_1",
            oid="port_1",
            mid="mem_1",
            pid="p1",
            c_cell=12.0,
            routes=[("r1_a", 3e-8), ("r1_b", 0.0)],
            wps=wps_b,
        ),
    ]

    def _build_two_cell(order):
        ordered = [cell_specs[i] for i in order]
        pos0 = np.asarray([c["wps"][0]["position_m"] for c in ordered], dtype=np.float64)
        fp_k = np.full(2, cg.FOOTPRINT_NAMES["trilinear"], dtype=np.int64)
        idx0, w0 = cg.compute_stencils(
            pos0,
            np.asarray(low),
            np.asarray(spacing_m),
            grid_shape,
            np.asarray([True, True, False]),
            fp_k,
            np.ones(2),
            8,
            xp=np,
        )
        c0_samples = cg.sample_ports(c_arr[None, ...] * v_vox, idx0, w0, xp=np)[0] / v_vox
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
                        "id": c["cid"],
                        "volume_pL": 1.0,
                        "initial_amount_fmol": {"Na": 10.0, "K": 140.0, "Cl": 150.0, "S": c["c_cell"]},
                        "fixed_charge_equivalent_fmol": 0.0,
                        "initial_charge_C": 0.0,
                    }
                    for c in ordered
                ],
                "extracellular": [
                    {
                        "id": c["oid"],
                        "volume_pL": v_vox,
                        "initial_amount_fmol": {
                            "Na": 145.0 * v_vox,
                            "K": 5.0 * v_vox,
                            "Cl": 150.0 * v_vox,
                            "S": float(c0_samples[k]) * v_vox,
                        },
                        "fixed_charge_equivalent_fmol": 0.0,
                        "initial_charge_C": 0.0,
                        "reservoir": False,
                        "boundary_potential_V": 0.0,
                    }
                    for k, c in enumerate(ordered)
                ],
                "closure": {
                    "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
                    "gauge_reference": None,
                    "gauge_references": [c["oid"] for c in ordered],
                },
                "membranes": [
                    {
                        "id": c["mid"],
                        "inside": c["cid"],
                        "outside": c["oid"],
                        "area_m2": 1e-10,
                        "capacitance_F": 1e-12,
                        "permeability_m_per_s": {"Na": 0.0, "K": 0.0, "Cl": 0.0, "S": 0.0},
                        "law": "cells.route.constant_field@1",
                        "pump": None,
                        "calcium_pump": None,
                    }
                    for c in ordered
                ],
                "channels": [],
                "junctions": [],
                "faces": [],
                passive_routes.MODEL_KEY: [
                    {
                        "id": rid,
                        "patch": c["mid"],
                        "law": "cells.route.passive_neutral_permeation@1",
                        "species": "S",
                        "permeability_m_per_s": perm,
                    }
                    for c in ordered
                    for rid, perm in c["routes"]
                ],
                "operators": [
                    {
                        "law": cfe.LAW_ID,
                        "overlap_mode": cfe.OVERLAP_PARTITIONED,
                        "grid": {
                            "shape": list(grid_shape),
                            "low_m": list(low),
                            "spacing_m": list(spacing_m),
                            "boundaries": {
                                "x_low": {"kind": "periodic"},
                                "x_high": {"kind": "periodic"},
                                "y_low": {"kind": "periodic"},
                                "y_high": {"kind": "periodic"},
                                "z_low": {"kind": "neumann"},
                                "z_high": {"kind": "neumann"},
                            },
                        },
                        "species": [
                            {
                                "id": "S",
                                "diffusivity_m2_per_s": 5e-12,
                                "initial": c_grid_init,
                                "catalogue": None,
                                "evidence": None,
                            }
                        ],
                        "ports": [
                            {
                                "id": c["pid"],
                                "outside_node": c["oid"],
                                "footprint": {"law": "trilinear"},
                                "exchange_interval_steps": k_exch,
                                "initial_position_m": list(c["wps"][0]["position_m"]),
                            }
                            for c in ordered
                        ],
                    }
                ],
            },
            "experiment": {
                "end_time": end,
                "observation_times": [round(i * dt, 6) for i in range(9)],
                "membrane_controls": [
                    {"membrane_id": c["mid"], "schedule": [{"time": 0.0, "availability": 1.0}]}
                    for c in ordered
                ],
                "channel_controls": [],
                "pump_controls": [],
                "calcium_pump_controls": [],
                "junction_controls": [],
                cfe.TRAJECTORIES_KEY: {c["pid"]: c["wps"] for c in ordered},
            },
            "execution": {
                "backend": "cpu",
                "solver": fx.IMEX,
                "field_solver": "cells.solver.capacitive_reduction_gauged_damped_newton@2",
                "precision": "float64",
                "dt": dt,
                "max_steps": 12,
                "capacity": 2,
                "extracellular_capacity": 2,
                "membrane_capacity": 2,
                "edge_capacity": 0,
                "face_capacity": 0,
                "channel_capacity": 0,
                "max_trace_bytes": 1 << 28,
                "jit": True,
                "material_balance_atol_fmol": {"Na": 1e-10, "K": 1e-10, "Cl": 1e-10, "S": 1e-10},
            },
        }

    spec_fwd = parse_spec(_build_two_cell((0, 1)))
    spec_rev = parse_spec(_build_two_cell((1, 0)))
    model = get_model(spec_fwd.model)
    assert model.operators[0] is cfe.OVERLAP_OPERATOR
    _, p = model.initial_values(spec_fwd)

    # 1. Host vs device window parity (window_steps=3 -> mid-interval step 3 & boundary step 6)
    host_win = windows(spec_fwd, 3, "host")
    dev_win = windows(spec_fwd, 3, "device")
    assert any(w.row_checks.decided_by == "device" for w in dev_win)
    assert_same_windows(host_win, dev_win)

    # Collect all 9 accepted rows (t = 0.00 .. 0.08)
    rows_by_t = {}
    for w in dev_win:
        for k, t in enumerate(np.asarray(w.times)):
            rows_by_t[round(float(t), 10)] = model.STATE_TYPE(*(np.asarray(v)[k] for v in w.history))
    times = sorted(rows_by_t)
    rows = [rows_by_t[t] for t in times]
    assert len(rows) == 9

    # 2. Exact < 1e-12 pJ whole-system & grid-isolated energy closure at every mid-interval & boundary
    for row in rows:
        b = model.balances(row, p)
        assert abs(float(b["energy"])) < 1e-12
        assert abs(float(b["field_grid_energy"])) < 1e-12
        assert float(np.max(np.abs(b["field_material"]))) < 1e-13
        assert float(np.max(np.abs(b["field_debit_sync"]))) < 1e-13

    # Verify dynamic sigma_p switches: 0.8 -> 0.5 -> 1.0 -> 0.8
    sigmas_at_intervals = [np.asarray(rows[m_idx + k_exch].field_stage_volume_scale) for m_idx in (0, 2, 4, 6)]
    assert np.allclose(sigmas_at_intervals[0], [0.8, 0.8], atol=1e-14, rtol=0.0)
    assert np.allclose(sigmas_at_intervals[1], [0.5, 0.5], atol=1e-14, rtol=0.0)
    assert np.allclose(sigmas_at_intervals[2], [1.0, 1.0], atol=1e-14, rtol=0.0)
    assert np.allclose(sigmas_at_intervals[3], [0.8, 0.8], atol=1e-14, rtol=0.0)

    # 3. Independent 6-check raw-voxel auditor (zero solver code imported) + slot-debit conservation
    eps = np.finfo(float).eps
    n_vox = nx * ny * nz
    cum_uptake = np.zeros((1, 2), dtype=np.float64)
    for m_idx in range(0, len(rows) - k_exch, k_exch):
        r_start, r_end = rows[m_idx], rows[m_idx + k_exch]
        # Check 1: sample time
        assert np.allclose(r_end.field_interval_sample_time_s, times[m_idx], atol=1e-15, rtol=0.0)
        voxels = np.asarray(r_end.field_anchored_voxels)
        weights = np.asarray(r_end.field_anchored_weights)
        # Check 2: normalized weights & independent sigma_p reconstruction
        assert np.all(weights >= 0.0) and np.all(np.abs(np.sum(weights, axis=1) - 1.0) <= 4 * eps)
        w_vox = np.zeros(n_vox, dtype=np.float64)
        np.add.at(w_vox, voxels, weights)
        sig_hat = np.array(
            [1.0 / max(1.0, float(np.max(w_vox[voxels[p_i][weights[p_i] > 0]]))) for p_i in range(2)]
        )
        sig_rec = np.asarray(r_end.field_stage_volume_scale)
        assert np.all(np.abs(sig_hat - sig_rec) <= 8 * eps)
        # Check 3: raw-voxel sample reconstruction
        flat_start = np.asarray(r_start.field_amount_fmol)[0].ravel()
        for p_i in range(2):
            c_hat = float(np.sum(weights[p_i] * flat_start[voxels[p_i]]) / v_vox)
            c_rec = float(r_end.field_sampled_concentration_mM[0, p_i])
            assert abs(c_hat - c_rec) <= 8 * eps * max(c_hat, c_rec)
            # Check 4: post-exchange consistency
            c_post = float(r_end.field_post_exchange_concentration_mM[0, p_i])
            du = float(r_end.field_last_interval_uptake_fmol[0, p_i])
            c_post_hat = c_hat - du / (sig_rec[p_i] * v_vox)
            assert abs(c_post - c_post_hat) <= 16 * eps * max(c_hat, c_post)
        # Check 5: slot-debit conservation
        sd = np.asarray(r_end.field_last_interval_slot_debit_fmol)
        assert sd.shape == (1, 2, 8)
        du_arr = np.asarray(r_end.field_last_interval_uptake_fmol)
        assert np.all(
            np.abs(np.sum(sd, axis=2) - du_arr)
            <= 8 * eps * np.maximum(np.abs(du_arr), np.sum(np.abs(sd), axis=2))
        )
        cum_uptake += du_arr
    # Check 6: cumulative transfer reconciliation
    fin = rows[-1]
    assert np.max(np.abs(cum_uptake - np.asarray(fin.field_debited_fmol))) <= 1e-14
    assert float(fin.field_debited_fmol[0, 0]) > 0.0  # cell_0 uptake
    assert float(fin.field_debited_fmol[0, 1]) < 0.0  # cell_1 secretion
    # Planted maintained-frame substitution detection on final interval
    c0_init = float(rows[0].field_sampled_concentration_mM[0, 0])
    c_fin_rec = float(rows[-1].field_sampled_concentration_mM[0, 0])
    assert abs(c_fin_rec - c0_init) / c0_init > 0.05

    # 4. Exact 0-ULP bitwise reversed-cell-enumeration permutation invariance (reuses the same XLA compile!)
    rev_win = windows(spec_rev, 3, "device")
    fin_rev = rev_win[-1].final.state
    assert np.array_equal(np.asarray(fin_rev.field_amount_fmol), np.asarray(fin.field_amount_fmol))
    assert np.array_equal(
        np.asarray(fin_rev.field_debited_fmol)[:, ::-1], np.asarray(fin.field_debited_fmol)
    )
    assert np.array_equal(
        np.asarray(fin_rev.amount_increment)[:, ::-1], np.asarray(fin.amount_increment)
    )

    # 5. Bitwise checkpoint restart from mid-interval (t=0.03, step 3) & exchange boundary (t=0.06, step 6)
    f_dev = dev_win[-1].final.state
    for w in dev_win:
        if round(float(w.final.time), 6) in (0.03, 0.06):
            rest = windows(spec_fwd, 3, "device", w.final)
            f_rest = rest[-1].final.state
            for x_val, y_val in zip(f_dev, f_rest, strict=True):
                assert np.asarray(x_val).tobytes() == np.asarray(y_val).tobytes()

    # 6. run_view write + validate for OverlappingContinuumFieldExchange
    monkeypatch.setattr(run_view, "_engine_source", lambda root=None: None)
    write_run(tmp_path / "fr84_phase2a_view", dev_win[0], view=run_view.Request({"label": "fr84-2a"}))
    view_txt = (tmp_path / "fr84_phase2a_view" / "view.json").read_text()
    assert "field_stage_volume_scale" in view_txt and "field_last_interval_slot_debit_fmol" in view_txt
    assert "view_extracellular_volume" in view_txt


def test_continuum_field_exchange_phase2d_increment_finite_reservoir_equivalence():
    """FR-84 Phase 2d Tier-3 compiled neutral Phase 2c finite_reservoir (1e9 pL) equivalence:
    - Compares storage_mode='increment' vs storage_mode='total' on a compiled 6x3x2 gradient
      chamber bounded by opposing finite_reservoir x-faces (30 pL @ 4.0 mM vs 1e9 pL @ 0.2 mM),
      full_faces readouts, and a moving trilinear port;
    - Verifies <= 1e-14 relative agreement on reconstructed grid inventories, reservoir
      amounts/increments, debits, 3D face transfers, and dissipation heats;
    - Verifies row_checks='device' 0-ULP host-vs-device parity, mid-interval & boundary
      0-ULP checkpoint restart, W_bc == 0.0, < 1e-12 pJ closure, and exact 3D divergence."""
    from cells.operators import continuum_field_exchange as cfe
    from tests.unit.test_species_exchange import _fr84_raw
    from tests.window_row_check_fixtures import assert_same_windows, windows

    dx = 1e-5
    dt = 1e-3
    end = 0.008
    k_exch = 2

    def _build_chamber(storage_mode):
        raw = _fr84_raw(
            c_grid_init={"form": "uniform", "concentration_mM": 2.0},
            grid_shape=(6, 3, 2),
            spacing_m=(dx, dx, dx),
            bc_x="neumann",
            bc_y="neumann",
            bc_z="periodic",
            diffusivity=1e-10,
            footprint="trilinear",
            k_exch=k_exch,
            dt=dt,
            end=end,
            init_pos=(1.5 * dx, 1.5 * dx, 1.0 * dx),
            waypoints=[
                {"time": 0.0, "position_m": [1.5 * dx, 1.5 * dx, 1.0 * dx]},
                {"time": 0.004, "position_m": [3.5 * dx, 1.5 * dx, 1.0 * dx]},
                {"time": 0.008, "position_m": [4.5 * dx, 1.5 * dx, 1.0 * dx]},
            ],
            permeability=1e-7,
        )
        raw["model"]["operators"][0]["overlap_mode"] = "volume_partitioned"
        grid = raw["model"]["operators"][0]["grid"]
        grid["boundaries"]["x_low"] = {
            "kind": "finite_reservoir",
            "volume_pL": 30.0,
            "initial_concentration_mM": {"S": 4.0},
        }
        grid["boundaries"]["x_high"] = {
            "kind": "finite_reservoir",
            "volume_pL": 1e9,
            "initial_concentration_mM": {"S": 0.2},
        }
        grid["face_flux_readout"] = "full_faces"
        if storage_mode == "increment":
            grid["storage_mode"] = "increment"
        raw["execution"]["jit"] = True
        return raw

    spec_tot = parse_spec(_build_chamber("total"))
    spec_inc = parse_spec(_build_chamber("increment"))
    m_tot = get_model(spec_tot.model)
    m_inc = get_model(spec_inc.model)
    assert cfe.increment_variant_key(spec_tot.model) is None
    assert cfe.increment_variant_key(spec_inc.model) == ("overlapping", "full_faces", True)
    _, p_tot = m_tot.initial_values(spec_tot)
    _, p_inc = m_inc.initial_values(spec_inc)

    dev_tot = windows(spec_tot, 3, "device")
    dev_inc = windows(spec_inc, 3, "device")
    host_inc = windows(spec_inc, 3, "host")
    assert any(w.row_checks.decided_by == "device" for w in dev_inc)
    assert_same_windows(host_inc, dev_inc)

    f_tot = dev_tot[-1].final.state
    f_inc = dev_inc[-1].final.state
    g_tot = np.asarray(cfe.grid_amounts_fmol(f_tot, p_tot, xp=np))
    g_inc = np.asarray(cfe.grid_amounts_fmol(f_inc, p_inc, xp=np))
    assert np.allclose(g_inc, g_tot, rtol=1e-14, atol=0.0)
    assert np.allclose(
        np.asarray(f_inc.field_reservoir_amount_fmol),
        np.asarray(f_tot.field_reservoir_amount_fmol),
        rtol=1e-14,
        atol=0.0,
    )
    assert np.allclose(
        np.asarray(f_inc.field_reservoir_amount_increment_fmol),
        np.asarray(f_tot.field_reservoir_amount_increment_fmol),
        rtol=1e-14,
        atol=1e-16,
    )
    assert np.allclose(
        np.asarray(f_inc.field_debited_fmol),
        np.asarray(f_tot.field_debited_fmol),
        rtol=1e-14,
        atol=1e-16,
    )
    assert np.allclose(
        np.asarray(f_inc.field_last_interval_face_transfer_x_fmol),
        np.asarray(f_tot.field_last_interval_face_transfer_x_fmol),
        rtol=1e-14,
        atol=1e-16,
    )
    assert np.allclose(
        np.asarray(f_inc.field_last_interval_face_transfer_y_fmol),
        np.asarray(f_tot.field_last_interval_face_transfer_y_fmol),
        rtol=1e-14,
        atol=1e-16,
    )
    assert np.allclose(
        np.asarray(f_inc.field_last_interval_face_transfer_z_fmol),
        np.asarray(f_tot.field_last_interval_face_transfer_z_fmol),
        rtol=1e-14,
        atol=1e-16,
    )
    assert np.allclose(
        np.asarray(f_inc.field_diff_dissipated_energy_pJ),
        np.asarray(f_tot.field_diff_dissipated_energy_pJ),
        rtol=1e-14,
        atol=1e-18,
    )
    assert np.allclose(
        np.asarray(f_inc.field_stencil_dissipated_energy_pJ),
        np.asarray(f_tot.field_stencil_dissipated_energy_pJ),
        rtol=1e-14,
        atol=1e-18,
    )
    assert float(np.max(np.abs(f_inc.field_bc_work_pJ))) == 0.0

    # Balance closure on every row of increment run
    rows_inc = {}
    for w in dev_inc:
        for k, t in enumerate(np.asarray(w.times)):
            rows_inc[round(float(t), 10)] = m_inc.STATE_TYPE(
                *(np.asarray(v)[k] for v in w.history)
            )
    for row in rows_inc.values():
        b = m_inc.balances(row, p_inc)
        assert abs(float(b["field_grid_energy"])) < 1e-12
        assert abs(float(b["energy"])) < 1e-12
        assert float(np.max(np.abs(b["field_material"]))) < 1e-13
        assert float(np.max(np.abs(b["field_debit_sync"]))) < 1e-13

    # Exact 3D discrete divergence on final exchange interval (t = 0.006 -> 0.008)
    r_prev = rows_inc[0.006]
    r_end = rows_inc[0.008]
    d_exch = np.asarray(r_prev.field_amount_increment_fmol).copy()
    flat_ex = d_exch.reshape((1, -1))
    s_idx = np.arange(1, dtype=np.int64)[:, None, None]
    np.add.at(
        flat_ex,
        (s_idx, np.asarray(r_end.field_anchored_voxels)[None, :, :]),
        -np.asarray(r_end.field_last_interval_slot_debit_fmol),
    )
    fx_a = np.asarray(r_end.field_last_interval_face_transfer_x_fmol)
    fy_a = np.asarray(r_end.field_last_interval_face_transfer_y_fmol)
    fz_a = np.asarray(r_end.field_last_interval_face_transfer_z_fmol)
    div_a = (
        (fx_a[..., :-1] - fx_a[..., 1:])
        + (fy_a[:, :, :-1, :] - fy_a[:, :, 1:, :])
        + (fz_a[:, :-1, :, :] - fz_a[:, 1:, :, :])
    )
    assert float(np.max(np.abs((np.asarray(r_end.field_amount_increment_fmol) - d_exch) - div_a))) < 1e-13

    # Exact 0-ULP mid-interval (0.003 s) & boundary (0.006 s) checkpoint restart
    for w in dev_inc:
        if round(float(w.final.time), 6) in (0.003, 0.006):
            rest = windows(spec_inc, 3, "device", w.final)
            assert same(f_inc, rest[-1].final.state)

    # Reverse-mode jax.grad finiteness on inactive branches (gradient secretion, gradient uptake,
    # inactive padding slot w==0) and deep 1-voxel uptake in unstage_ports_overlapping_increment
    import jax
    import jax.numpy as jnp
    from cells.numerics import continuum_grid as cg

    t_k = float(p_inc.temperature)

    @jax.jit
    def _unstage_vg_k2(dg, nb_v, ix_v, wt_v, sg_v, nin_v, ds_v):
        def _loss(d_in):
            out = cg.unstage_ports_overlapping_increment(
                d_in, nb_v, ix_v, wt_v, sg_v, nin_v, ds_v, 1.0, t_k, xp=jnp
            )
            return jnp.sum(out[1]), (out[1], out[-1])

        (_, (qp, ok_v)), grad_d = jax.value_and_grad(_loss, has_aux=True)(dg)
        return qp, ok_v, grad_d

    idx_g = jnp.asarray([[0, 1]], dtype=jnp.int64)
    sig_g = jnp.asarray([1.0], dtype=jnp.float64)
    for nb_val, d_vals, w_vals, ds_val in (
        (5.0, [0.0, 4.0], [0.5, 0.5], -0.5),
        (5.0, [0.0, 4.0], [0.5, 0.5], 0.5),
        (5.0, [0.0, 0.0], [0.0, 1.0], 2.0),
        (0.0, [1.3, 1.3], [1.0, 0.0], 1.3 - np.spacing(1.3)),
    ):
        dg_a = np.array([[[d_vals]]], dtype=np.float64)
        nb_a = np.array([nb_val], dtype=np.float64)
        w_a = np.array([w_vals], dtype=np.float64)
        nin_a, _ = cg.sample_ports_partitioned_increment(
            dg_a, nb_a, np.array([[0, 1]], dtype=np.int64), w_a, np.array([1.0], dtype=np.float64), xp=np
        )
        qp_g, ok_g, grad_g = _unstage_vg_k2(
            jnp.asarray(dg_a, dtype=jnp.float64),
            jnp.asarray(nb_a, dtype=jnp.float64),
            idx_g,
            jnp.asarray(w_a, dtype=jnp.float64),
            sig_g,
            jnp.asarray(nin_a, dtype=jnp.float64),
            jnp.asarray([[ds_val]], dtype=jnp.float64),
        )
        assert bool(ok_g) and np.isfinite(float(qp_g[0]))
        assert np.all(np.isfinite(np.asarray(grad_g)))
        if nb_val == 0.0:
            assert float(qp_g[0]) == 0.0



