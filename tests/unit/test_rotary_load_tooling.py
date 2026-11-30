"""rotary-load-v1's tooling (validation/rotary_load/), host only, on worlds of this file's own: tier 1.

- **The worlds** parse, and each echo is its block's projection read back from the definition the engine parsed:
  a held drive, a free rotor under a two-level torque and a lock, finite pools whose anchors give V_PN(0) = V₀ and whose
  counter-ion holds each node's inventory charge to its anchor, and the register, whose block is read back from a
  lane's definition. A run refused at parse (a drag submitted per "rpm") echoes its world's block as registered, its
  `definition` holds the declaration submitted, and the exporter refuses the departing echo that 983f16bf's format
  sample held (TABLE §4).
- **The first-run rule** recognises a registered world by value, refuses its job unless it is the registered run at
  the strings note's revision, and fails closed with no registered inputs.
- **The refusal kinds** follow the README's mapping, the naming pass's names included.
- **The exporter** binds each record by its sha256 and lists the runs with no record; the sample replaces every number
  and keeps every string; the constants note is the code's, a departure is named, and a note that repeats a key is
  refused by name, where a last-wins read would pass it (CRITERIA §11).

Its reason: the registered comparison's tooling, checked before the format sample and the rehearsal run it. Its
seconds: about 4 (five parses and one driver run refused at parse: no step, no compile).
"""

import copy
import json
import math

import pytest

from cells.definitions.specs import ConfigError, parse_spec
from cells.execution import energy_check
from cells.execution.errors import NumericalError
from cells.laws.electrochemistry import CHARGE_PER_FMOL
from cells.laws.mechanics import overdamped_rotor as rotor
from validation.rotary_load import constants, driver, exporter, sample, worlds

OUT = [k * 0.125 for k in range(9)]
HELD = dict(
    end_s=1.0, execution={"material_tolerance_fmol": 1e-11}, outputs_s=OUT, temperature_K=300.0, membrane=None,
    ion={"held": True, "start_mM": {"N": 0.5, "P": 30.0}, "valence": 0, "volumes_pL": None},
    population={"capacity_fmol_s": 2e-8, "load_share": 0.25, "slip": None, "steps_per_turn": 5, "voltage_share": 0.75},
    rotor={"count": 3, "drag": {"per": "Hz", "value": 0.04}, "turned": True},
    torque_pN_nm=[[0.0, -3.0]], lock=[[0.0, 0]],
)  # fmt: skip
FREE = dict(
    end_s=1.0, execution={"material_tolerance_fmol": 1e-11}, outputs_s=OUT, temperature_K=300.0, membrane=None,
    ion=None, population=None, rotor={"count": 2, "drag": {"per": "rad_per_s", "value": 1.5}, "turned": False},
    torque_pN_nm=[[0.0, 2.0], [0.375, -1.0]], lock=[[0.0, 0], [0.75, 1]],
)  # fmt: skip
POOLS = dict(
    end_s=1.0, execution={"material_tolerance_fmol": 1e-11}, outputs_s=OUT, temperature_K=300.0,
    membrane={"capacitance_pF": 0.3, "start_voltage_mV": 25.0},
    ion={"held": False, "start_mM": {"N": 0.4, "P": 15.0}, "valence": 1, "volumes_pL": {"N": 0.002, "P": 0.2}},
    population={"capacity_fmol_s": 6e-6, "load_share": 0.5, "slip": None, "steps_per_turn": 9, "voltage_share": 0.5},
    rotor={"count": 128, "drag": {"per": "rad_per_s", "value": 0.2}, "turned": True},
    torque_pN_nm=[[0.0, 0.0], [0.5, -20.0]], lock=[[0.0, 0]],
)  # fmt: skip
REGISTER = dict(end_s=5.0, temperature_K=300.0, register={"drive_kBT": 2.5, "drive_share": 0.25, "lanes": 64,
                                                          "load_kBT": 1.0, "load_share": 0.75, "rate_per_s": 3.0,
                                                          "states": 3})  # fmt: skip


def close(a, b):
    """The echo's comparison (TABLE §4): 1e-12 relative, exact zeros exactly, every key and null alike."""
    if isinstance(a, dict) or isinstance(b, dict):
        return isinstance(a, dict) and isinstance(b, dict) and sorted(a) == sorted(b) and all(
            close(a[k], b[k]) for k in a
        )
    if isinstance(a, list) or isinstance(b, list):
        return isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and all(map(close, a, b))
    if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)):
        return a == b if a == 0 or b == 0 else abs(a - b) <= 1e-12 * abs(b)
    return a == b


@pytest.mark.parametrize(
    ("block", "submitted"),
    [(HELD, None), (FREE, None), (POOLS, None), (HELD, [sample.DEFINITION])],
    ids=["held drive", "free rotor", "finite pools", "held drive refused at parse"],
)  # fmt: skip
def test_a_worlds_definition_parses_and_echoes_its_block(block, submitted, tmp_path, monkeypatch):
    if submitted is not None:  # TABLE §4: the world's block as registered, the declaration submitted under definition.
        monkeypatch.setattr(worlds, "HERE", tmp_path)
        (tmp_path / "inputs.json").write_text(json.dumps({"worlds": {}, "runs": []}))
        monkeypatch.setenv("ROTARY_LOAD_INPUTS", str(tmp_path / "inputs.json"))  # The first-run rule: unregistered.
        job = dict(run="W h=0.0625", arm=3, world="W", block=block, step_s=0.0625, energy_check={"cap": 2e-3},
                   submitted=submitted)  # fmt: skip
        record = driver.run(job, tmp_path / "record.json")
        entry = record["entry"]
        assert (entry["status"], entry["refusal"]["kind"], entry["t"]) == ("refused", "definition", [])
        assert entry["inputs"] == worlds.expected_echo(block, 0.0625) and entry["inputs"]["rotor"]["drag"]["per"] == "Hz"
        assert entry["definition"]["model"]["transporters"]["rotors"][0]["drag"]["per"] == "rpm"
        inputs = {"worlds": {"W": block}, "runs": [dict(name=job["run"], arm=3, world="W")]}
        exporter.export(inputs, {job["run"]: record}, tmp_path / "table")
        old = copy.deepcopy(record)  # 983f16bf's sample echoed the declaration submitted.
        old["entry"]["inputs"]["rotor"]["drag"]["per"] = "rpm"
        with pytest.raises(exporter.ExportError, match="echoes its world's block as registered"):
            exporter.export(inputs, {job["run"]: old}, tmp_path / "old")
        return
    spec = parse_spec(worlds.definition(block, 0.0625, energy_check={"cap": 2e-3}))
    echo = worlds.echo(spec.to_dict(), block)
    assert close(echo, worlds.expected_echo(block, 0.0625)), echo
    assert driver.execution_of(spec) == {
        "energy_check": {"id": worlds.X2, "cap": 2e-3, "other": {}}, "material_tolerance_fmol": 1e-11}
    ids = driver.ids_of(spec)
    assert ids["laws"] == ([] if block is FREE else [worlds.LAW]) and ids["kinds"] == [worlds.KIND]
    if block is POOLS:  # Anchors ±C V0, and each node's inventory charge its anchor (SPEC §1).
        nodes = {n["id"]: n for n in (*spec.to_dict()["model"]["cells"], *spec.to_dict()["model"]["extracellular"])}
        for node in nodes.values():
            amounts = node["initial_amount_fmol"]
            charge = (amounts[worlds.ION] - amounts[worlds.COUNTER]) * CHARGE_PER_FMOL
            assert abs(charge - node["initial_charge_C"]) <= 4e-16 * abs(amounts[worlds.ION] * CHARGE_PER_FMOL)
        assert nodes[worlds.CELL]["initial_charge_C"] == -nodes[worlds.NODE]["initial_charge_C"] > 0


def test_the_registers_lane_definition_parses_and_echoes_its_block():
    spec = parse_spec(worlds.register_definition(REGISTER, 5, 1234))
    world = spec.to_dict()["model"]["world"]
    assert world["founder"]["R2@pool"] == 1 and spec.to_dict()["execution"]["stream"]["lineage"] == 5
    echo = worlds.register_echo(spec.to_dict(), REGISTER, lanes=64)
    assert close(echo, worlds.expected_echo(REGISTER, None)), echo
    assert driver.ids_of(spec) == {"model": worlds.REGISTER_MODEL, "solver": "", "kinds": [],
                                   "laws": [worlds.REGISTER_REACTION], "operators": []}  # fmt: skip


def test_the_first_run_rule_recognises_a_registered_world_by_value(tmp_path, monkeypatch):
    monkeypatch.setattr(worlds, "HERE", tmp_path)
    monkeypatch.delenv("ROTARY_LOAD_INPUTS", raising=False)
    job = dict(block=copy.deepcopy(HELD), registered=False)
    with pytest.raises(worlds.WorldError, match="the first-run rule needs the registered inputs.json"):
        driver.first_run_rule(job)  # Fails closed.
    inputs = tmp_path / "inputs.json"
    inputs.write_text(json.dumps({"worlds": {"W": HELD}, "runs": []}))
    monkeypatch.setenv("ROTARY_LOAD_INPUTS", str(inputs))
    with pytest.raises(driver.Refused, match="the registered 'W'"):
        driver.first_run_rule(job)
    monkeypatch.setenv("ROTARY_LOAD_STRINGS", str(tmp_path / "absent.json"))
    with pytest.raises(driver.Refused, match="steps only at the strings note's revision"):
        driver.first_run_rule(dict(job, registered=True))
    other = copy.deepcopy(HELD)
    other["rotor"]["count"] = 6  # Any other value is another world.
    driver.first_run_rule(dict(block=other, registered=False))


class Model:
    DEVICE_CHECKS = ("domain", "rotor_energy", "dissipation")

    @staticmethod
    def device_failure_message(check):
        return f"Resolved pump accounting failed: {check}"


@pytest.mark.parametrize(
    ("error", "condition", "kind"),
    [
        (ConfigError("transporter 'p': parameter load_share is at most 1.0"), None, "domain"),
        (ConfigError("rotor 'r': drag.per is 'rad_per_s' or 'Hz'"), None, "definition"),
        (ConfigError("IMEX step exceeds a declared kind's explicit-rate bound"), None, "domain"),
        (NumericalError(energy_check.MESSAGE + "the order condition"), None, "check"),
        (NumericalError("Resolved pump accounting failed: rotor_energy | rotor_energy ledger: ..."), None, "check"),
        (NumericalError("ars domain failure on [0.5, 0.5625]"), lambda: ["the argument bound (population 0)"], "domain"),
        (NumericalError("ars domain failure on [0.5, 0.5625]"), lambda: [], "harness"),
        (driver.TimeLimit("the driver's time limit"), None, "harness"),
        (RuntimeError("anything else"), None, "harness"),
    ],
)  # fmt: skip
def test_a_refusal_takes_its_kind(error, condition, kind):
    found, details = driver.classify(error, Model, condition=condition)
    assert found == kind, details


def test_the_exporter_binds_its_records_and_lists_the_missing(tmp_path):
    entry = {key: None for key in exporter.ENTRY_KEYS} | dict(status="completed", world="a", t=[0.0], series={},
                                                               lanes={})  # fmt: skip
    records = {"a h=0.5": dict(kind=driver.RECORD_KIND, run="a h=0.5", arm=3, entry=entry, extra={})}
    inputs = {"worlds": {"a": HELD, "b": HELD},
              "runs": [dict(name="a h=0.5", arm=3, world="a"), dict(name="b h=0.5", arm=3, world="b")]}  # fmt: skip
    sums = exporter.export(inputs, records, tmp_path)
    table = json.loads((tmp_path / "table_arm3.json").read_text())
    assert table["kind"] == exporter.TABLE_KIND and table["missing"] == ["b h=0.5"] and table["units"] == exporter.UNITS
    (name, run), = table["runs"].items()
    assert run["record"] == "records/a h=0.5.json"
    assert run["record_sha256"] == exporter.sha256(tmp_path / run["record"])
    assert (tmp_path / "SHA256SUMS").read_text() == f"{sums['table_arm3.json']}  table_arm3.json\n"


def test_the_sample_replaces_every_number_and_the_constants_note_is_the_codes(tmp_path):
    value = {"a": 3, "b": [1.25, math.nan, True, None, "kept"], "c": {"d": -2}}
    assert sample.replaced(value) == {"a": sample.INTEGER, "b": [sample.REAL, sample.REAL, True, None, "kept"],
                                      "c": {"d": sample.INTEGER}}  # fmt: skip
    note = constants.note("0" * 40)
    assert (note["bracket_halvings"], note["c_forward"], note["c_reverse"], note["argument_bound"]) == (
        rotor.BISECTIONS, rotor.FORWARD_BOUND, rotor.REVERSE_BOUND, rotor.ARGUMENT_BOUND)
    assert constants.departures(note) == []
    assert constants.departures(dict(note, c_reverse=1100.0)) == [
        "c_reverse is the code's 966.0, not 1100.0", "c_reverse lies in [0, 1024]"]
    repeated = json.dumps(dict(note, c_forward=1100.0), indent=1)[:-2] + f',\n "c_forward": {note["c_forward"]!r}\n}}\n'
    (tmp_path / "note.json").write_text(repeated)
    assert json.loads(repeated) == note  # A last-wins read would pass it, the departing first value hidden.
    assert constants.main(["check", str(tmp_path / "note.json")]) == 1
    with pytest.raises(constants.NoteError, match="the note repeats the key 'c_forward'"):
        constants.read(repeated)
