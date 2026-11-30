"""FR-38 v3's build: the exporter's extensions, validation/gene_regulation/world_readouts.py.

Seconds: about 20 on one core: the imports, one parse and bind, and the model's own observation
(observe_history, host side) of four hand-set rows. It compiles and steps nothing.
Why (D224): the extensions are shared tooling, and the registration's exporter reads every series
through them. So these are checked before any run reads them:
- the series keyed by ID, the hand-set values under their own names;
- the generations' own counters before and after an event;
- the summed loss, exactly +0.0 without a route;
- the labels as fl(n × share);
- G's exact zero at an unchanged state;
- the refusal kinds by stage.
The world is replace_restart's chase world: one producer, its export into a node lost there,
derived labels and one replacement. The rows here are hand-set, never stepped.
"""

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from cells.definitions.specs import ConfigError, parse_spec
from cells.execution.errors import NumericalError
from cells.registry.models import get_model
from validation.gene_regulation import replace_restart as chase
from validation.gene_regulation import world_readouts as readout

TIMES = (0.0, 600.0, 1200.0, 1800.0)  # Outputs before the event (3000 s): never an event row.
CELL = chase.worlds.CELL


def _bits(x):
    return np.asarray(x, dtype=float).tobytes()


@pytest.fixture(scope="module")
def world():
    """(spec, the observations, readouts, (R's row, the cell's column)) of the chase world's four
    rows: row 0 the initial state, rows 1 and 2 hand-set, row 3 the initial state again but for
    replacement@1's records, which rows 2 and 3 carry."""
    spec = parse_spec(copy.deepcopy(chase.chase_world(labelled=True)))
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    rows = [
        {k: np.array(np.asarray(v), copy=True) for k, v in state._asdict().items()} for _ in TIMES
    ]
    species = list(spec.model.species_ids)
    r, c = species.index("R"), [x.id for x in spec.model.cells].index(CELL)
    rows[1]["amount_increment"][r, c] += 1.0e-9  # The state holds each row's increment.
    rows[1]["poly_initiated_fmol"][0] = 5.0
    rows[2]["poly_initiated_fmol"][0] = 7.0
    rows[1]["poly_export_forward_fmol"][0], rows[1]["poly_export_backward_fmol"][0] = 3.0, 1.0
    rows[1]["poly_degraded_fmol"][:] = np.arange(1, 1 + rows[1]["poly_degraded_fmol"].size) * 0.5
    rows[2]["poly_rep_applied"][0] = 1  # As if one event had applied: g0 departed, g1 born.
    rows[2]["poly_rep_chain_birth_fmol"][0, 0] = 2.0
    rows[2]["poly_rep_chain_departed_fmol"][0, 0] = 2.5
    for k in (2, 3):  # replacement@1's cumulative records, from the event between rows 1 and 2.
        rows[k]["replacement_removed_fmol"][r, c] = 3.0e-9
        rows[k]["replacement_supplied_fmol"][r, c] = 1.0e-9
    m = 0  # R, the owner's first labelled species.
    shares = rows[1]["label_share"]
    shares[m, :, c] = 0.0
    shares[m, 0, c], shares[m, 1, c] = 0.25, 0.75
    history = type(state)(*(np.stack([row[k] for row in rows]) for k in state._fields))
    times = np.asarray(TIMES)
    observations = model.observe_history(times, history, p, times, spec)
    return (
        spec,
        observations,
        readout.readouts(spec, SimpleNamespace(observations=observations)),
        (r, c),
    )


def test_series_keyed_by_id(world):
    spec, obs, out, (r, c) = world
    places = [x.id for x in spec.model.cells] + [x.id for x in spec.model.extracellular]
    for row in spec.model.species_ids:
        for place in places:
            assert f"n_{row}@{place}" in out  # Every row at every place, the held bath's too.
    assert _bits(out[f"n_R@{CELL}"]) == _bits(np.asarray(obs.amount)[:, r, c])
    assert out[f"n_R@{CELL}"][1] != out[f"n_R@{CELL}"][0]
    assert out["int_J_I@tx"].tolist() == [0.0, 5.0, 7.0, 0.0]
    (export,) = [k.split("@")[1] for k in out if k.startswith("int_E_fwd@") and "/" not in k]
    assert out[f"int_E@{export}"][1] == 2.0  # Formed within the row: forward less backward.
    assert all(len(v) == len(TIMES) for v in out.values())


def test_generations(world):
    _, _, out, _ = world
    # g0: X less its birth (0) alive, then the departed total; g1: +0.0, then X less its birth.
    assert out["int_J_I@tx/g0"].tolist() == [0.0, 5.0, 2.5, 0.0]
    assert out["int_J_I@tx/g1"].tolist() == [0.0, 0.0, 5.0, 0.0]
    assert _bits(out["int_J_I@tx/g1"][:2]) == _bits([0.0, 0.0])  # +0.0 before its birth.


def test_summed_loss(world):
    spec, _, out, _ = world
    from cells.definitions.pump_composite_spec import entries

    (block,) = [d for op, d, _ in entries(spec) if op.LAW_ID == readout.POLY]
    for d in block.degradations:
        same = [x for x in block.degradations if (x.polymer, x.cell) == (d.polymer, d.cell)]
        if len(same) == 1:
            assert _bits(out[f"int_D_row@{d.polymer}@{d.cell}"]) == _bits(out[f"int_D@{d.id}"])
    lossless = [k for k in out if k.startswith("int_D_row@") and not any(
        k == f"int_D_row@{x.polymer}@{x.cell}" for x in block.degradations) and not any(
        k == f"int_D_row@{x.polymer}@{x.node}" for x in block.outside_degradations)]  # fmt: skip
    assert lossless, "the chase world has a row with no route at some place"
    for k in lossless:
        assert _bits(out[k]) == _bits(np.zeros(len(TIMES)))  # Exactly +0.0, never omitted.


def test_labels(world):
    spec, obs, out, (r, c) = world
    n = np.asarray(obs.amount)[1, r, c]
    assert out[f"label_R@{CELL}/base"][1] == n * 0.25
    held = {x.id for x in spec.model.extracellular if x.reservoir}
    assert not [k for k in out if k.startswith("label_") and k.split("@")[1].split("/")[0] in held]


def test_free_energy_zero_at_an_unchanged_state(world):
    _, _, out, _ = world
    g = out["G_minus_G0"]
    assert _bits(g[[0, 3]]) == _bits([0.0, 0.0])  # Row 3 is row 0's state: exactly zero.
    assert g[1] != 0.0


def test_a_resumed_run_reads_its_t0_row(world):
    """G_minus_G0, G_out and G_in of a run resumed after its event (rows 2 and 3, origin the run's
    t = 0 row) are the uninterrupted run's, bit for bit (E2)."""
    from dataclasses import fields

    spec, obs, out, _ = world

    def rows(*k):
        cut = {f.name: np.asarray(getattr(obs, f.name))[list(k)] for f in fields(obs)}
        return SimpleNamespace(observations=type(obs)(**cut))

    resumed = readout.readouts(spec, rows(2, 3), origin=readout.readouts(spec, rows(0)))
    for name in ("G_minus_G0", "G_out", "G_in"):
        assert _bits(resumed[name]) == _bits(out[name][2:])
    assert out["G_out"][2] != 0.0  # The event's departing rows are in it.
    origin = readout.origin_row(spec)  # The definition's own t = 0 row is row 0.
    assert all(_bits(origin[k]) == _bits(out[k][:1]) for k in origin)


@pytest.mark.parametrize(
    ("error", "stage", "kind"),
    [
        (ConfigError("unknown key"), "definition", "definition"),
        (
            ConfigError("Estimated trace working storage exceeds max_trace_bytes"),
            "admission",
            "definition",
        ),
        (ConfigError("a stage's step bound"), "admission", "domain"),
        (
            NumericalError("Templated polymerisation accounting failed: poly_machines | x"),
            "run",
            "check",
        ),
        (ValueError("the exporter"), "run", "harness"),
        (MemoryError(), "definition", "harness"),
        (
            NumericalError("a@1 domain failure on [0.0, 1.0]; no invalid step accepted"),
            "run",
            "domain",
        ),
    ],
)
def test_refusal_kinds(error, stage, kind):
    assert readout.refusal_kind(error, stage) == kind


def test_refusal_kind_domain_by_the_models_check(world):
    spec, _, _, _ = world
    model = get_model(spec.model)
    message = model.device_failure_message("domain")
    assert (
        readout.refusal_kind(NumericalError(f"{message} | accepted step 7"), "run", model)
        == "domain"
    )
    assert readout.failed_step(NumericalError(f"{message} | accepted step 7")) == 7


@pytest.mark.parametrize("case", ["parse", "runner", "cap", "load", "unregistered"])
def test_refused_entry_forms(case, tmp_path, monkeypatch):
    """Reading 7's forms of a refusal before any row (with readings 4 and 5), and an unregistered
    (run, key) refused at launch, through campaign.run and campaign.entry. Host side: each case
    fails before any step, so nothing is compiled.
    - parse: the declaration refused at parse: kind `definition`, reading 4's forms;
    - runner: a ConfigError inside the runner before its first row: `definition`, reading 4's forms;
    - cap: the driver's admission against the cap: `harness`, the parsed forms, `time_s` null;
    - load: part 2's checkpoint load fails: `harness`, the parsed forms with the declared restart;
    - unregistered: refused at launch, naming the (run, key), and nothing written."""
    import json

    from cells.execution import runner
    from validation.gene_regulation.fr38_v3 import campaign, worlds

    raw = chase.chase_world(labelled=True)
    if case == "parse":
        raw = {"schema_version": 1, "model": {}, "experiment": {}, "execution": {}, "unknown": 1}
    elif case == "cap":
        raw["execution"]["max_trace_bytes"] = 1
    elif case == "runner":

        def refuse(*args, **kwargs):
            raise ConfigError("a step check of the declaration, before any row")

        monkeypatch.setattr(runner, "timeline", refuse)
    common = dict(plant_kind=None, change=None, judged_as=None)
    runs = [
        dict(name="D unlabelled", family="D", role="twin", labelled=False, keys=["2.0"], **common),
        dict(
            name="A restart",
            family="A",
            role="restart",
            labelled=True,
            **common,
            keys=["part 1", "part 2"],
        ),
    ]
    grid = {"horizon_s": 4800.0}
    inputs = {
        "runs": runs,
        "families": {f: {"grid": grid, "restart": {"checkpoint_s": 2400.0}} for f in ("A", "D")},
    }
    monkeypatch.setattr(worlds, "load", lambda path=None: (inputs, "inputs.json", "0" * 64))
    monkeypatch.setattr(worlds, "definition", lambda *args, **kwargs: copy.deepcopy(raw))
    monkeypatch.setattr(campaign, "source", lambda: {})
    if case == "unregistered":
        with pytest.raises(ValueError, match=r"\('D unlabelled', '0\.25'\) is not registered"):
            campaign.run(None, "D unlabelled", "0.25", tmp_path)
        assert not any(tmp_path.iterdir())
        return
    name, key = ("A restart", "part 2") if case == "load" else ("D unlabelled", "2.0")
    record = json.loads(campaign.run(None, name, key, tmp_path).read_text())
    parsed = case in ("cap", "load")
    kind = "harness" if parsed else "definition"
    assert (record["status"], record["refusal"]["kind"], record["refusal"]["time_s"]) == (
        "refused",
        kind,
        None,
    )
    assert (record["t"], record["series"], record["checks"]) == ([], {}, None)
    if parsed:  # The parsed forms: the parse kept, the declaration's events among them.
        assert record["parsed"] and record["events"]
        if case == "load":  # And part 2's restart block as declared, read from no checkpoint.
            dt = record["definition"]["execution"]["dt"]
            declared = {
                "time_s": 2400.0,
                "step_index": int(2400.0 / dt),
                "through": campaign.THROUGH,
            }
            assert record["restart"] == declared
        return
    entry = campaign.entry(
        record, tmp_path / name.replace(" ", "-") / key.replace(".", "-") / "record.json", inputs
    )
    assert entry["definition"] == json.loads(json.dumps(raw)) and entry["events"] == []
    assert [entry[k] for k in ("inputs", "execution", "energy_check", "restart")] == [None] * 4
