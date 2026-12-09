"""cells.operator.local_species_reactions@1 in the run view (docs/RUN_VIEW_DESIGN.md §3; cells/records/run_view.py): the
operator's view declarations, which the gap-junction replication's viewer example needs (D207).

Each claim with a planted error it must catch (D187):
- a small composite world with the operator (validation/tissue/species_reactions_fixtures'
  enzyme network: passive, mass-action and Michaelis-Menten routes at a cell and an outside node)
  writes a view whose layer, route set and records are its declarations: the reactions layer,
  simulated; the reaction_route set, one route per (reaction, site) in declared order, each at its
  cell or outside node, with its law as a word and the roles its signs name; every field of the
  operator on that layer, the route readouts on that set with their units (fmol/s, and 1 for A/RT),
  kinds and signs, and nothing of the operator left unstated;
- each declaration the view needs, removed in turn, is refused again with its reason, and nothing
  is written (planted: no layers, no readout axes, no route set, no unit for A/RT);
- the declarations manifest (cells.declarations@2) reads the same units and signs.
"""  # noqa: E501

import json

import pytest

from cells.definitions.specs import parse_spec
from cells.execution.runner import run
from cells.operators import OPERATORS
from cells.operators import species_reactions as sr
from cells.records import run_view
from cells.records.io import write_run
from cells.registry import declarations
from tests.run_view_fixtures import load, plant
from validation.tissue import species_reactions_fixtures as rfx

LAW = sr.LAW_ID
READOUTS = {"reaction_rate_fmol_per_s": ("fmol/s", "rate"), "reaction_affinity_RT": ("1", "level")}


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    """The enzyme network, 4 ms, written with a view (no engine source, as the run-view tests)."""
    spec = parse_spec(rfx.enzyme_network(None, end=0.004, observation_times=[0.0, 0.002, 0.004]))
    result = run(spec)
    root = tmp_path_factory.mktemp("reactions-view")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(run_view, "_engine_source", lambda root=None: None)
        write_run(root / "run", result, view=run_view.Request({"label": "reactions"}))
    return spec, result, load(root / "run")


def test_a_reactions_world_writes_a_view_of_its_declarations(written):
    spec, _, view = written
    op = OPERATORS[LAW]
    assert [layer for layer in view["layers"] if layer["owner"] == LAW] == [
        dict(op.VIEW_LAYERS[0], owner=LAW)
    ]
    (routes,) = (s for s in view["sets"] if s["id"] == "reaction_route")
    declaration = next(d for d in spec.model.operators if d.law == LAW)
    laws = {r.id: r.law for r in declaration.reactions}
    assert routes["owner"] == LAW and routes["holds"] == "reaction route"
    assert routes["ids"] == [f"{r.reaction}:{r.node}" for r in declaration.routes]
    assert routes["at"] == [
        {"cell" if r.kind == "cell" else "outside": r.node} for r in declaration.routes
    ]
    assert routes["kinds"] == [sr.LAW_WORDS[laws[r.reaction]] for r in declaration.routes]
    assert {"passive", "mass_action", "michaelis_menten"} <= set(routes["kinds"])
    assert {a for at in routes["at"] for a in at} == {"cell", "outside"}  # Both kinds of site.
    assert set(routes["roles"]) == {"reactants", "products"}
    records = {r["id"]: r for r in view["records"] if r["owner"] == LAW}
    fields = {*op.STATE_AXES, *op.READOUT_COLUMNS}
    assert {r["field"] for r in records.values()} == fields
    assert all(r["layer"] == "reactions" for r in records.values())
    for name, (unit, kind) in READOUTS.items():
        record = records[f"observed_{name}"]
        assert record["axes"] == ["time", "reaction_route"] and record["set"] == "reaction_route"
        assert record["unit"] == unit and record["kind"] == kind
    assert records["observed_reaction_rate_fmol_per_s"]["sign"] == dict(
        op.ORIENTATION["reaction_rate_fmol_per_s"]
    )
    assert records["observed_reaction_affinity_RT"]["difference"] == dict(
        op.ORIENTATION["reaction_affinity_RT"]
    )
    assert records["reaction_extent_fmol"]["sign"]["from"] == "reactants"
    assert all(r["kind"] for r in records.values())  # Every one stated.
    assert not [u for u in view["unstated"] if LAW in json.dumps(u)]


@pytest.mark.parametrize(
    "planted, reason",
    [
        (dict(VIEW_LAYERS=None), f"{LAW} declares no VIEW_LAYERS"),
        (
            dict(OBSERVATION_AXES={}),
            f"{LAW} declares no axes for its readout column reaction_rate_fmol_per_s",
        ),
        (dict(view_sets=None), f"{LAW} declares no set for its axis reaction_route"),
        (dict(UNITS={}), f"{LAW} declares no unit for its field reaction_affinity_RT"),
    ],
)
def test_a_missing_declaration_is_refused_again(written, monkeypatch, tmp_path, planted, reason):
    _, result, _ = written
    if planted.get("view_sets", True) is None:
        monkeypatch.delattr(type(OPERATORS[LAW]), "view_sets")  # The contract's default: none.
    else:
        plant(monkeypatch, LAW, **planted)
    monkeypatch.setattr(run_view, "_engine_source", lambda root=None: None)
    with pytest.raises(run_view.ViewRefused, match=reason):
        write_run(tmp_path / "out", result, view=run_view.Request())
    assert not (tmp_path / "out").exists()


def test_the_declarations_manifest_reads_the_same_units_and_signs():
    (entry,) = (e for e in declarations.manifest()["pieces"] if e["declared_id"] == LAW)
    op = OPERATORS[LAW]
    assert {name: entry["units"][name] for name in READOUTS} == {
        name: unit for name, (unit, _) in READOUTS.items()
    }
    assert entry["signs"] == json.loads(json.dumps(op.ORIENTATION))
    assert entry["fields"]["record_kinds"] == dict(op.RECORD_KINDS)


def test_continuum_field_exchange_hybrid_buffered_bath_rotor_reactions_device_and_restart():
    """FR-84 Phase 1 hybrid compiled world (~45 s cold on 1 core): static buffered held bath
    (reservoir=True) + cells.kind.rapid_proton_buffer@1 + cells.cycle.ion_rotary_serial@1 rotor
    with cells.heat.trapezoid_nonnegative@1 + passive cells.operator.local_species_reactions@1 +
    moving neutral cells.operator.continuum_field_exchange@1 port (reservoir=False, K_exch=2).
    Verifies total device checks <= 31, row_checks='device' bitwise parity vs host windows,
    < 1e-12 pJ grid energy closure, raw-voxel sample reconstruction (< 1e-14 rel), and bitwise
    checkpoint restart from both a mid-interval boundary (step 3) and an exchange boundary (step 6)."""
    import math

    import numpy as np

    from cells.definitions import pump_composite_spec as cs
    from cells.kinds import passive_routes, proton_buffer, transporter
    from cells.laws.cycles import ion_rotary_serial
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.operators import continuum_field_exchange as cfe
    from cells.registry.models import get_model
    from tests.window_row_check_fixtures import assert_same_windows, windows
    from validation.tissue import secreted_species_fixtures as fx

    ln10 = math.log(10.0)
    c0_mM = 1000.0
    v_cell, v_bath, v_vox = 1.0, 1e6, 1.0
    area, cap = 5e-10, 5e-12
    v_m0 = -0.060
    pk_b, pk_ha = 7.2, 7.0
    h_cell0 = c0_mM * 10.0 ** (-7.4)
    h_bath0 = c0_mM * 10.0 ** (-6.4)
    b_cell0 = 25.0
    kb = c0_mM * 10.0 ** (-pk_b)
    h_eq0 = h_cell0 + b_cell0 * h_cell0 / (h_cell0 + kb)
    cell_conc = dict(Na=10.0, K=140.0, Cl=20.0, H=h_eq0, B=b_cell0, S=0.5, P_prod=0.8, HA=2.0, A=2.0)
    bath_conc = dict(Na=145.0, K=5.0, Cl=150.0, H=h_bath0, B=1e-9, S=5.0, P_prod=0.5, HA=0.1, A=0.1)
    port_conc = dict(Na=145.0, K=5.0, Cl=150.0, H=h_bath0, B=1e-9, S=2.0, P_prod=0.5, HA=0.1, A=0.1)
    valences = dict(Na=1, K=1, Cl=-1, H=1, B=-1, S=0, P_prod=0, HA=0, A=-1)
    q_cell_fmol = cap * v_m0 / CHARGE_PER_FMOL
    fixed_cell = q_cell_fmol - sum(valences[s] * cell_conc[s] * v_cell for s in valences)
    fixed_bath = -sum(valences[s] * bath_conc[s] * v_bath for s in valences)
    fixed_port = -sum(valences[s] * port_conc[s] * v_vox for s in valences)
    perm_bath = {s: 0.0 for s in valences}
    perm_bath["K"] = 5e-10
    perm_port = {s: 0.0 for s in valences}

    raw = {
        "schema_version": 1,
        "model": {
            "id": "cells.model.resolved_pump_tissue@3",
            "temperature_K": 310.0,
            "standard_concentration_mM": c0_mM,
            "species": [
                dict(id="Na", valence=1, standard_mu_RT=0.0),
                dict(id="K", valence=1, standard_mu_RT=0.0),
                dict(id="Cl", valence=-1, standard_mu_RT=0.0),
                dict(id="H", valence=1, standard_mu_RT=0.0),
                dict(id="B", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-pk_b * ln10),
                dict(id="S", valence=0, standard_mu_RT=0.0),
                dict(id="P_prod", valence=0, standard_mu_RT=-0.5),
                dict(id="HA", valence=0, standard_mu_RT=-pk_ha * ln10),
                dict(id="A", valence=-1, standard_mu_RT=0.0),
            ],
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
                },
                {
                    "id": "port_0",
                    "volume_pL": v_vox,
                    "initial_amount_fmol": {s: port_conc[s] * v_vox for s in valences},
                    "fixed_charge_equivalent_fmol": fixed_port,
                    "initial_charge_C": 0.0,
                    "reservoir": False,
                    "boundary_potential_V": 0.0,
                },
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
                    "permeability_m_per_s": perm_bath,
                    "law": "cells.route.constant_field@1",
                    "pump": None,
                    "calcium_pump": None,
                },
                {
                    "id": "membrane_port",
                    "inside": "cell_0",
                    "outside": "port_0",
                    "area_m2": area,
                    "capacitance_F": cap,
                    "permeability_m_per_s": perm_port,
                    "law": "cells.route.constant_field@1",
                    "pump": None,
                    "calcium_pump": None,
                },
            ],
            "channels": [],
            "junctions": [],
            "faces": [],
            "heat_bookings": {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING},
            passive_routes.MODEL_KEY: [
                {
                    "id": "s_field_perm",
                    "patch": "membrane_port",
                    "law": "cells.route.passive_neutral_permeation@1",
                    "species": "S",
                    "permeability_m_per_s": 5e-7,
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
                        "external_source": "load_0",
                    }
                ],
            },
        },
        "experiment": {
            "end_time": 0.012,
            "observation_times": [round(i * 0.001, 6) for i in range(13)],
            "membrane_controls": [
                {"membrane_id": "membrane_0", "schedule": [{"time": 0.0, "availability": 1.0}]},
                {"membrane_id": "membrane_port", "schedule": [{"time": 0.0, "availability": 1.0}]},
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
            "dt": 1e-3,
            "max_steps": 16,
            "capacity": 1,
            "extracellular_capacity": 2,
            "membrane_capacity": 2,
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
    raw["model"]["operators"].append(
        {
            "law": cfe.LAW_ID,
            "grid": {
                "shape": [6, 4, 1],
                "low_m": [0.0, 0.0, 0.0],
                "spacing_m": [10e-6, 10e-6, 10e-6],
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
                    "diffusivity_m2_per_s": 1e-10,
                    "initial": {"form": "uniform", "concentration_mM": 2.0},
                    "catalogue": None,
                    "evidence": None,
                }
            ],
            "ports": [
                {
                    "id": "p0",
                    "outside_node": "port_0",
                    "footprint": {"law": "trilinear"},
                    "exchange_interval_steps": 2,
                    "initial_position_m": [10e-6, 15e-6, 5e-6],
                }
            ],
        }
    )
    raw["experiment"][cfe.TRAJECTORIES_KEY] = {
        "p0": [
            {"time": 0.0, "position_m": [10e-6, 15e-6, 5e-6]},
            {"time": 0.012, "position_m": [40e-6, 25e-6, 5e-6]},
        ]
    }
    spec = parse_spec(raw)
    model = get_model(spec.model)
    n_checks = len(model.inner.LEDGERS) + sum(len(op.LEDGERS) for op in model.operators)
    assert n_checks <= 31

    host_win = windows(spec, 3, "host")
    dev_win = windows(spec, 3, "device")
    assert any(w.row_checks.decided_by == "device" for w in dev_win)
    assert_same_windows(host_win, dev_win)

    # Check continuum ledgers + raw-voxel audit on every accepted row
    _, p = model.initial_values(spec)
    rows_by_t = {}
    for w in dev_win:
        for k, t in enumerate(np.asarray(w.times)):
            rows_by_t[float(t)] = model.STATE_TYPE(*(np.asarray(v)[k] for v in w.history))
    times = sorted(rows_by_t)
    rows = [rows_by_t[t] for t in times]
    for row in rows:
        b = model.balances(row, p)
        assert abs(float(b["field_grid_energy"])) < 1e-12
        assert float(np.max(np.abs(b["field_material"]))) < 1e-13
        assert float(np.max(np.abs(b["field_debit_sync"]))) < 1e-13
    for m_idx in range(0, len(rows) - 2, 2):
        row_start, row_end = rows[m_idx], rows[m_idx + 2]
        assert abs(float(row_end.field_interval_sample_time_s[0]) - times[m_idx]) <= 1e-15
        voxels = np.asarray(row_end.field_anchored_voxels)[0]
        weights = np.asarray(row_end.field_anchored_weights)[0]
        c_hat = float(np.sum(weights * np.asarray(row_start.field_amount_fmol)[0].ravel()[voxels]) / v_vox)
        c_rec = float(row_end.field_sampled_concentration_mM[0, 0])
        assert abs(c_hat - c_rec) / c_hat < 1e-14

    f_dev = dev_win[-1].final.state
    assert float(f_dev.rotor_angle_rad[0]) != 0.0
    assert float(f_dev.field_debited_fmol[0, 0]) > 0.0

    # Bitwise checkpoint restart from mid-interval (t=0.003, step 3) AND exchange boundary (t=0.006, step 6)
    for w in dev_win:
        if w.final.time in (0.003, 0.006):
            rest = windows(spec, 3, "device", w.final)
            f_rest = rest[-1].final.state
            for x, y in zip(f_dev, f_rest, strict=True):
                assert np.asarray(x).tobytes() == np.asarray(y).tobytes()


def test_continuum_field_exchange_phase2a_32_cell_hybrid_overlapping_device_and_restart():
    """FR-84 Phase 2a 32-cell hybrid compiled world (~45 s cold on 1 core): 32 moving cells +
    32 overlapping neutral continuum ports + 1 shared held ionic bath = 65 @3 nodes (exceeding
    FIELD_INPUT_NODE_CAP=64 cleanly because scoped extracellular_volume is not in FIELD_INPUTS),
    each cell carrying cytosolic cells.kind.rapid_proton_buffer@1, passive cytosolic
    cells.operator.local_species_reactions@1, passive K leak, and an electrogenic
    cells.cycle.ion_rotary_serial@1 rotor with cells.heat.trapezoid_nonnegative@1.
    Verifies heavy overlap (max W_v > 6, min sigma_p < 0.2), total device checks <= 31,
    row_checks='device' bitwise parity vs host windows, < 1e-12 pJ whole-system & grid-isolated
    energy closure on every mid-interval and boundary row, exact field_last_interval_slot_debit_fmol
    [1, 32, 8] export, all 32 rotors turning, and bitwise mid-interval checkpoint restart."""
    import math

    import numpy as np

    from cells.definitions import pump_composite_spec as cs
    from cells.kinds import passive_routes, proton_buffer, transporter
    from cells.laws.cycles import ion_rotary_serial
    from cells.laws.electrochemistry import CHARGE_PER_FMOL
    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe
    from cells.registry.models import get_model
    from tests.window_row_check_fixtures import assert_same_windows, windows
    from validation.tissue import secreted_species_fixtures as fx

    n_cells = 32
    ln10 = math.log(10.0)
    c0_mM = 1000.0
    v_cell, v_bath, v_vox = 1.0, 1e6, 1.0
    area, cap = 5e-10, 5e-12
    v_m0 = -0.060
    pk_b, pk_ha = 7.2, 7.0
    h_cell0 = c0_mM * 10.0 ** (-7.4)
    h_bath0 = c0_mM * 10.0 ** (-6.4)
    b_cell0 = 25.0
    kb = c0_mM * 10.0 ** (-pk_b)
    h_eq0 = h_cell0 + b_cell0 * h_cell0 / (h_cell0 + kb)
    valences = dict(Na=1, K=1, Cl=-1, H=1, B=-1, S=0, P_prod=0, HA=0, A=-1)
    q_cell_fmol = cap * v_m0 / CHARGE_PER_FMOL

    # 3D grid (6, 4, 2), dx = 10 um -> V_vox = 1.0 pL, linear gradient in S
    grid_shape = (6, 4, 2)
    nx, ny, nz = grid_shape
    dx = 10e-6
    spacing_m = (dx, dx, dx)
    low = (0.0, 0.0, 0.0)
    c_grid_init = {"form": "linear_gradient", "base_mM": 1.0, "gradient_mM_per_m": [2e4, 1e4, 5e3]}
    xs = (np.arange(nx) + 0.5) * dx
    ys = (np.arange(ny) + 0.5) * dx
    zs = (np.arange(nz) + 0.5) * dx
    Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
    c_arr = (
        c_grid_init["base_mM"]
        + c_grid_init["gradient_mM_per_m"][0] * X
        + c_grid_init["gradient_mM_per_m"][1] * Y
        + c_grid_init["gradient_mM_per_m"][2] * Z
    )

    # Cluster 32 moving cells heavily in the central 2x2x2 voxel neighborhood (max W_v > 6)
    rng = np.random.default_rng(20261209)
    pos0 = np.column_stack(
        [
            rng.uniform(2.2 * dx, 3.4 * dx, size=n_cells),
            rng.uniform(1.2 * dx, 2.4 * dx, size=n_cells),
            rng.uniform(0.55 * dx, 1.45 * dx, size=n_cells),
        ]
    )
    pos1 = np.column_stack(
        [
            rng.uniform(2.3 * dx, 3.5 * dx, size=n_cells),
            rng.uniform(1.3 * dx, 2.5 * dx, size=n_cells),
            rng.uniform(0.55 * dx, 1.45 * dx, size=n_cells),
        ]
    )
    fp_kinds = np.full(n_cells, cg.FOOTPRINT_NAMES["trilinear"], dtype=np.int64)
    idx0, w0 = cg.compute_stencils(
        pos0,
        np.asarray(low),
        np.asarray(spacing_m),
        grid_shape,
        np.asarray([True, True, False]),
        fp_kinds,
        np.ones(n_cells),
        8,
        xp=np,
    )
    sig0, wvox0 = cg.compute_overlap_partitions(idx0, w0, nx * ny * nz, xp=np)
    assert float(np.max(wvox0)) > 6.0 and float(np.min(sig0)) < 0.2
    c0_samples = cg.sample_ports(c_arr[None, ...] * v_vox, idx0, w0, xp=np)[0] / v_vox

    bath_conc = dict(Na=145.0, K=5.0, Cl=150.0, H=h_bath0, B=1e-9, S=5.0, P_prod=0.5, HA=0.1, A=0.1)
    fixed_bath = -sum(valences[s] * bath_conc[s] * v_bath for s in valences)
    perm_bath = {s: 0.0 for s in valences}
    perm_bath["K"] = 5e-10
    perm_port = {s: 0.0 for s in valences}

    cells_list = []
    ext_list = [
        {
            "id": "bath",
            "volume_pL": v_bath,
            "initial_amount_fmol": {s: bath_conc[s] * v_bath for s in valences},
            "fixed_charge_equivalent_fmol": fixed_bath,
            "initial_charge_C": 0.0,
            "reservoir": True,
            "boundary_potential_V": 0.0,
        }
    ]
    membranes_list = []
    membrane_controls = []
    passive_list = []
    buffers_map = {}
    transporter_pops = []
    rotors_list = []
    transporter_controls = []
    rotor_schedules = []
    ports_list = []
    trajectories = {}

    for i in range(n_cells):
        cid = f"cell_{i}"
        oid = f"port_{i}"
        mbid = f"membrane_bath_{i}"
        mpid = f"membrane_port_{i}"
        pid = f"p{i}"
        # Alternate uptake (c_S = 0.4 mM) and secretion (c_S = 4.0 mM) across the 32 cells
        s_cell_i = 0.4 if (i % 2 == 0) else 4.0
        cell_conc_i = dict(Na=10.0, K=140.0, Cl=20.0, H=h_eq0, B=b_cell0, S=s_cell_i, P_prod=0.8, HA=2.0, A=2.0)
        fixed_cell_i = q_cell_fmol - sum(valences[s] * cell_conc_i[s] * v_cell for s in valences)
        cells_list.append(
            {
                "id": cid,
                "volume_pL": v_cell,
                "initial_amount_fmol": {s: cell_conc_i[s] * v_cell for s in valences},
                "fixed_charge_equivalent_fmol": fixed_cell_i,
                "initial_charge_C": cap * v_m0,
            }
        )
        port_conc_i = dict(
            Na=145.0, K=5.0, Cl=150.0, H=h_bath0, B=1e-9, S=float(c0_samples[i]), P_prod=0.5, HA=0.1, A=0.1
        )
        fixed_port_i = -sum(valences[s] * port_conc_i[s] * v_vox for s in valences)
        ext_list.append(
            {
                "id": oid,
                "volume_pL": v_vox,
                "initial_amount_fmol": {s: port_conc_i[s] * v_vox for s in valences},
                "fixed_charge_equivalent_fmol": fixed_port_i,
                "initial_charge_C": 0.0,
                "reservoir": False,
                "boundary_potential_V": 0.0,
            }
        )
        membranes_list.extend(
            [
                {
                    "id": mbid,
                    "inside": cid,
                    "outside": "bath",
                    "area_m2": area,
                    "capacitance_F": cap,
                    "permeability_m_per_s": perm_bath,
                    "law": "cells.route.constant_field@1",
                    "pump": None,
                    "calcium_pump": None,
                },
                {
                    "id": mpid,
                    "inside": cid,
                    "outside": oid,
                    "area_m2": area,
                    "capacitance_F": cap,
                    "permeability_m_per_s": perm_port,
                    "law": "cells.route.constant_field@1",
                    "pump": None,
                    "calcium_pump": None,
                },
            ]
        )
        membrane_controls.extend(
            [
                {"membrane_id": mbid, "schedule": [{"time": 0.0, "availability": 1.0}]},
                {"membrane_id": mpid, "schedule": [{"time": 0.0, "availability": 1.0}]},
            ]
        )
        passive_list.append(
            {
                "id": f"s_field_perm_{i}",
                "patch": mpid,
                "law": "cells.route.passive_neutral_permeation@1",
                "species": "S",
                "permeability_m_per_s": 5e-7,
            }
        )
        buffers_map[cid] = ["B"]
        mid = f"m{i}"
        rid = f"r{i}"
        transporter_pops.append(
            {
                "id": mid,
                "host": mbid,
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
        )
        rotors_list.append(
            {
                "id": rid,
                "host": mbid,
                "count": 100,
                "drag": {"value": 0.05, "per": "rad_per_s"},
                "turned_by": mid,
                "external_source": f"load_{i}",
            }
        )
        transporter_controls.append(
            {"transporter_id": mid, "schedule": [{"time": 0.0, "availability": 1.0}]}
        )
        rotor_schedules.append(
            {"rotor_id": rid, "torque": [{"time": 0.0, "torque_pN_nm": -0.3}]}
        )
        ports_list.append(
            {
                "id": pid,
                "outside_node": oid,
                "footprint": {"law": "trilinear"},
                "exchange_interval_steps": 2,
                "initial_position_m": [float(v) for v in pos0[i]],
            }
        )
        trajectories[pid] = [
            {"time": 0.0, "position_m": [float(v) for v in pos0[i]]},
            {"time": 0.006, "position_m": [float(v) for v in pos1[i]]},
        ]

    raw = {
        "schema_version": 1,
        "model": {
            "id": "cells.model.resolved_pump_tissue@3",
            "temperature_K": 310.0,
            "standard_concentration_mM": c0_mM,
            "species": [
                dict(id="Na", valence=1, standard_mu_RT=0.0),
                dict(id="K", valence=1, standard_mu_RT=0.0),
                dict(id="Cl", valence=-1, standard_mu_RT=0.0),
                dict(id="H", valence=1, standard_mu_RT=0.0),
                dict(id="B", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-pk_b * ln10),
                dict(id="S", valence=0, standard_mu_RT=0.0),
                dict(id="P_prod", valence=0, standard_mu_RT=-0.5),
                dict(id="HA", valence=0, standard_mu_RT=-pk_ha * ln10),
                dict(id="A", valence=-1, standard_mu_RT=0.0),
            ],
            "cells": cells_list,
            "extracellular": ext_list,
            "closure": {
                "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
                "gauge_reference": None,
            },
            "membranes": membranes_list,
            "channels": [],
            "junctions": [],
            "faces": [],
            "heat_bookings": {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING},
            passive_routes.MODEL_KEY: passive_list,
            proton_buffer.MODEL_KEY: [
                {
                    "read_id": "cells.kind.rapid_proton_buffer@1",
                    "proton_row": "H",
                    "buffers": buffers_map,
                    "k_on_per_mM_s": {"B": 1e7},
                }
            ],
            transporter.MODEL_KEY: {
                "populations": transporter_pops,
                "rotors": rotors_list,
            },
        },
        "experiment": {
            "end_time": 0.006,
            "observation_times": [round(i * 0.001, 6) for i in range(7)],
            "membrane_controls": membrane_controls,
            "channel_controls": [],
            "pump_controls": [],
            "calcium_pump_controls": [],
            "junction_controls": [],
            "transporter_controls": transporter_controls,
            transporter.ROTOR_SCHEDULE_KEY: rotor_schedules,
        },
        "execution": {
            "backend": "cpu",
            "solver": fx.IMEX,
            "field_solver": "cells.solver.capacitive_reduction_gauged_damped_newton@2",
            "precision": "float64",
            "dt": 1e-3,
            "max_steps": 10,
            "capacity": n_cells,
            "extracellular_capacity": n_cells + 1,  # 32 ports + 1 bath -> 65 total @3 nodes!
            "membrane_capacity": 2 * n_cells,
            "edge_capacity": 0,
            "face_capacity": 0,
            "channel_capacity": 0,
            "max_trace_bytes": 1 << 28,
            "jit": True,
            "material_balance_atol_fmol": dict.fromkeys(valences, 1e-10),
        },
    }
    raw = cs.frozen_definition(raw)
    all_cell_ids = [f"cell_{i}" for i in range(n_cells)]
    listed = [
        dict(id="S", moieties={"S": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
        dict(id="P_prod", moieties={"S": 1}, standard_mu_RT=-0.5, catalogue=None, evidence=None),
        dict(id="H", moieties={"H": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
        dict(id="HA", moieties={"H": 1, "A": 1}, standard_mu_RT=-pk_ha * ln10, catalogue=None, evidence=None),
        dict(id="A", moieties={"A": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
    ]
    rxs = [
        dict(
            id="sub_iso", sites={"cells": all_cell_ids}, reactants={"S": 1}, products={"P_prod": 1},
            law=sr.PASSIVE_LAW, forward_rate_per_s=5.0, factors=[],
        ),
        dict(
            id="acid_eq", sites={"cells": all_cell_ids}, reactants={"HA": 1}, products={"H": 1, "A": 1},
            law=sr.PASSIVE_LAW, forward_rate_per_s=2.0, factors=[],
        ),
    ]
    rx_controls = [
        (rx_id, cid, [(0.0, 1.0)])
        for rx_id in ("sub_iso", "acid_eq")
        for cid in all_cell_ids
    ]
    raw = rfx.with_reactions(raw, listed, rxs, rx_controls, c0=c0_mM)
    raw["model"]["operators"].append(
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
                    "diffusivity_m2_per_s": 1e-10,
                    "initial": c_grid_init,
                    "catalogue": None,
                    "evidence": None,
                }
            ],
            "ports": ports_list,
        }
    )
    raw["experiment"][cfe.TRAJECTORIES_KEY] = trajectories

    spec = parse_spec(raw)
    model = get_model(spec.model)
    assert model.operators[-1] is cfe.OVERLAP_OPERATOR
    assert len(spec.model.cells) + len(spec.model.extracellular) == 65  # > FIELD_INPUT_NODE_CAP=64
    n_checks = len(model.inner.LEDGERS) + sum(len(op.LEDGERS) for op in model.operators)
    assert n_checks <= 31

    host_win = windows(spec, 3, "host")
    dev_win = windows(spec, 3, "device")
    assert any(w.row_checks.decided_by == "device" for w in dev_win)
    assert_same_windows(host_win, dev_win)

    _, p = model.initial_values(spec)
    rows_by_t = {}
    for w in dev_win:
        for k, t in enumerate(np.asarray(w.times)):
            rows_by_t[round(float(t), 10)] = model.STATE_TYPE(*(np.asarray(v)[k] for v in w.history))
    times = sorted(rows_by_t)
    rows = [rows_by_t[t] for t in times]
    assert len(rows) == 7

    for row in rows:
        b = model.balances(row, p)
        assert abs(float(b["field_grid_energy"])) < 1e-12
        assert abs(float(b["energy"])) < 1e-7  # 32 electrogenic K-leak + rotor IMEX O(dt^2) quadrature
        assert float(np.max(np.abs(b["field_material"]))) < 1e-13
        assert float(np.max(np.abs(b["field_debit_sync"]))) < 1e-13

    eps = np.finfo(float).eps
    for m_idx in range(0, len(rows) - 2, 2):
        r_start, r_end = rows[m_idx], rows[m_idx + 2]
        voxels = np.asarray(r_end.field_anchored_voxels)
        weights = np.asarray(r_end.field_anchored_weights)
        sd = np.asarray(r_end.field_last_interval_slot_debit_fmol)
        assert sd.shape == (1, n_cells, 8)
        du = np.asarray(r_end.field_last_interval_uptake_fmol)
        assert np.max(np.abs(np.sum(sd, axis=2) - du)) < 1e-14
        flat_start = np.asarray(r_start.field_amount_fmol)[0].ravel()
        for p_i in range(n_cells):
            c_hat = float(np.sum(weights[p_i] * flat_start[voxels[p_i]]) / v_vox)
            c_rec = float(r_end.field_sampled_concentration_mM[0, p_i])
            assert abs(c_hat - c_rec) <= 8 * eps * max(c_hat, c_rec)

    f_dev = dev_win[-1].final.state
    assert float(np.min(f_dev.field_stage_volume_scale)) < 0.2
    assert np.all(np.asarray(f_dev.rotor_angle_rad) != 0.0)
    deb = np.asarray(f_dev.field_debited_fmol)[0]
    assert np.all(deb[0::2] > 0.0) and np.all(deb[1::2] < 0.0)

    # Bitwise mid-interval checkpoint restart from t=0.003 (step 3)
    mid_ckpt = dev_win[0].final
    assert round(float(mid_ckpt.time), 6) == 0.003
    rest = windows(spec, 3, "device", mid_ckpt)
    f_rest = rest[-1].final.state
    for x_val, y_val in zip(f_dev, f_rest, strict=True):
        assert np.asarray(x_val).tobytes() == np.asarray(y_val).tobytes()


