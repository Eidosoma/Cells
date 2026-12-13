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
    ext = sr.EXTENDED_OPERATOR
    assert {name: entry["units"][name] for name in READOUTS} == {
        name: unit for name, (unit, _) in READOUTS.items()
    }
    assert entry["units"]["reaction_route_heat_pJ"] == ext.UNITS["reaction_route_heat_pJ"]
    assert (
        entry["units"]["reaction_dissipation_rate_pJ_per_s"]
        == ext.UNITS["reaction_dissipation_rate_pJ_per_s"]
    )
    assert entry["signs"] == json.loads(json.dumps(op.ORIENTATION))
    assert entry["fields"]["record_kinds"] == {**op.RECORD_KINDS, **ext.RECORD_KINDS}
    assert "reaction_route_heat_pJ" not in op.RECORD_KINDS
    assert "reaction_dissipation_rate_pJ_per_s" not in op.RECORD_KINDS


def test_increment_mode_continuum_grid_writes_view_constants_and_closes_loop(
    monkeypatch, tmp_path
):
    """FR-84 Phase 2d: increment-mode continuum grid emits RECORD_REFERENCES constants and
    passes run_view validation and loop_closure reconstruction with zero run_view.py edits."""
    import numpy as np

    from cells.definitions.pump_composite_spec import control_values
    from cells.execution.runner import Checkpoint, RunResult
    from cells.operators import continuum_field_exchange as cfe
    from cells.registry.models import get_model
    from tests.unit.test_species_exchange import _fr84_raw

    raw = _fr84_raw(
        c_grid_init={"form": "linear_gradient", "base_mM": 2.0, "gradient_mM_per_m": [1e5, 0.0, 0.0]},
        grid_shape=(2, 2, 1),
        spacing_m=(1e-5, 1e-5, 1e-5),
        bc_x="neumann",
        bc_y="neumann",
        bc_z="neumann",
        diffusivity=1e-10,
        k_exch=2,
        dt=0.01,
        end=0.02,
        init_pos=(0.5e-5, 0.5e-5, 0.5e-5),
    )
    raw["model"]["operators"][0]["grid"]["storage_mode"] = "increment"
    raw["execution"]["jit"] = False
    raw["experiment"]["observation_times"] = [0.0, 0.01, 0.02]
    spec = parse_spec(raw)
    model = get_model(spec.model)
    op = model.operators[0]
    st, p = model.initial_values(spec)
    times = np.array([0.0, 0.01, 0.02], dtype=np.float64)
    ctrls = control_values(spec, times)
    rows = [st]
    for k in range(2):
        ctrl = model.CONTROL_TYPE(*(v[k] for v in ctrls))
        st, ok_e = op.event(st, ctrl, p, xp=np)
        assert bool(ok_e)
        st, ok_h1 = op.half_step(st, 0.005, ctrl, p, xp=np)
        assert bool(ok_h1)
        st, ok_h2 = op.half_step(st, 0.005, ctrl, p, xp=np)
        assert bool(ok_h2)
        rows.append(st)
    history = model.STATE_TYPE(
        *(np.stack([np.asarray(r[i]) for r in rows], axis=0) for i in range(len(st)))
    )
    obs = model.observe_history(times, history, p, spec.experiment.observation_times, spec)
    final_ckpt = Checkpoint(state=rows[-1], layout=p, time=0.02, step_index=2, event_index=0)
    result = RunResult(
        spec=spec,
        final=final_ckpt,
        start_step=0,
        times=times,
        history=history,
        observations=obs,
        timings={},
        diagnostics={},
    )
    out_dir = tmp_path / "inc_view"
    monkeypatch.setattr(run_view, "_engine_source", lambda root=None: None)
    write_run(out_dir, result, view=run_view.Request({"label": "fr84-increment"}))
    view = load(out_dir)
    run_view.validate(view, out_dir)
    const_ids = {c["id"]: c for c in view.get("constants") or []}
    assert "field_baseline_grid_fmol" in const_ids
    assert "field_port_reference_amount_fmol" in const_ids
    records = {r["field"]: r for r in view["records"] if r["owner"] == cfe.LAW_ID}
    assert "field_amount_fmol" not in records
    assert records["field_amount_increment_fmol"]["reference"] == {
        "constant": "field_baseline_grid_fmol"
    }
    assert records["field_stage_in_increment_fmol"]["reference"] == {
        "constant": "field_port_reference_amount_fmol"
    }
    closure = run_view.loop_closure(view, out_dir)
    assert closure["within"] >= 0.0 and "field_amount_increment_fmol" not in closure["zero"]

