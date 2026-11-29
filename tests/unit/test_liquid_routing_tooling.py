"""Liquid routing's registered tooling (validation/liquid_routing/, the builder's): the exporter's table shape
(TABLE.md §1 to §3), the arm 7 digest, L1's canonical form and its pointers (amendment 5), with no engine.

Its reason (D224): the exporter, the digests and the map's forms are what the judge reads and the checker
recomputes, and a departure in one of them refuses runs or pairs. Pure Python, about 0.5 s on one core (no world is
built or compiled: the definitions' echo is checked by the builder's parse-only passes and smokes).
"""

import hashlib
import json

import numpy as np
import pytest

from validation.liquid_routing import exporter, takeover


def _record(run, status="completed"):
    entry = {key: None for key in exporter.ENTRY}
    entry |= dict(status=status, world="inv-W", t=[0.0, 1.0], series={"n_T_A": [1.0, 0.5]}, events=[], digests={},
                  operators=[], source={key: "x" for key in exporter.SOURCE})  # fmt: skip
    return dict(kind="liquid-routing engine run record, version 1", run=run, entry=entry)


def test_the_table_carries_each_record_and_lists_the_missing(tmp_path):
    records = tmp_path / "records"
    records.mkdir()
    for run in ("inv-W h=1.0", "inv-W h=0.5 refused"):
        (records / f"{run}.json").write_text(json.dumps(_record(run)))
    docs = exporter.export(records, tmp_path / "table", {3: ["inv-W h=1.0", "inv-W h=0.5 refused", "inv-W h=2.0"]})
    doc = docs[3]
    assert set(doc) == {"kind", "arm", "runs", "missing", "units"} and doc["arm"] == 3
    assert doc["kind"] == "liquid-routing engine table, version 1"
    assert doc["units"] == {"amount": "fmol", "volume": "pL", "energy": "pJ", "time": "s"}
    assert doc["missing"] == ["inv-W h=2.0"] and sorted(doc["runs"]) == ["inv-W h=0.5 refused", "inv-W h=1.0"]
    entry = doc["runs"]["inv-W h=1.0"]
    assert set(entry) == set(exporter.ENTRY) | {"record", "record_sha256"}
    copied = tmp_path / "table" / entry["record"]
    assert hashlib.sha256(copied.read_bytes()).hexdigest() == entry["record_sha256"]
    written = (tmp_path / "table" / "table_arm3.json").read_bytes()
    line = (tmp_path / "table" / "SHA256SUMS").read_text()
    assert line == f"{hashlib.sha256(written).hexdigest()}  table_arm3.json\n"


@pytest.mark.parametrize("change", ["drop a key", "add a key", "rename the run"])
def test_a_record_that_departs_from_the_entry_shape_is_refused(tmp_path, change):
    record = _record("inv-W h=1.0")
    if change == "drop a key":
        del record["entry"]["host_patch"]
    elif change == "add a key":
        record["entry"]["H_tot"] = [0.0]  # The judge's to form, never the exporter's.
    else:
        record["run"] = "inv-W h=0.5"
    (tmp_path / "inv-W h=1.0.json").write_text(json.dumps(record))
    with pytest.raises(exporter.ExportError):
        exporter.export(tmp_path, tmp_path / "table", {3: ["inv-W h=1.0"]})


def test_the_digest_hashes_dtype_shape_and_bytes():
    a = np.arange(6, dtype=np.float64).reshape(2, 3)
    header = b'{"dtype":"<f8","shape":[2,3]}\n'
    assert takeover.digest(a) == hashlib.sha256(header + a.tobytes()).hexdigest()
    assert takeover.digest(a) != takeover.digest(a.reshape(3, 2))
    assert takeover.digest(a) != takeover.digest(a.astype(np.float32))
    assert takeover.digest(np.zeros((0, 3))) != takeover.digest(np.zeros((3, 0)))
    assert takeover.digest(np.array(-0.0)) != takeover.digest(np.array(0.0))  # The sign of zero counts.
    part = takeover.select(np.arange(24.0).reshape(2, 3, 4), [None, 1, None])
    assert part.shape == (2, 4) and takeover.digest(part) == takeover.digest(np.arange(24.0).reshape(2, 3, 4)[:, 1])


def test_the_canonical_form_and_the_pointers_follow_l1():
    assert takeover.canonical({"b": 1, "a": [True, None, 0.1, "é"]}) == '{"a":[true,null,0.1,"é"],"b":1.0}'.encode()
    doc = {"model": {"operators": [{"law": "x"}, {"law": "w"}, {"law": "y"}]}, "experiment": {"e": [1], "f": 2}}
    kept = takeover.remove_paths(doc, ["/model/operators/1", "/experiment/e"])
    assert kept == {"model": {"operators": [{"law": "x"}, {"law": "y"}]}, "experiment": {"f": 2}}
    both = takeover.remove_paths(doc, ["/model/operators/0", "/model/operators/2"])  # Resolved before removal.
    assert both["model"]["operators"] == [{"law": "w"}]
    for bad in ("", "/model/operators/3", "/nothing"):
        with pytest.raises((ValueError, KeyError, IndexError)):
            takeover.remove_paths(doc, [bad])


def test_a_wash_is_re_declared_as_the_routers_portions():
    """A3's form: each wash a draw to the one sink and a refill from its buffer's inlet at one fraction, washes at
    one instant one event, the router's entry at the wash's index, so the two sides' shared parts hash alike."""
    wash = {"model": {"operators": [{"law": "x"}, {"law": takeover.WASH, "nodes": ["P", "Q"],
                                                   "ions": "same_as_compartment"}, {"law": "y"}]},
            "experiment": {"other": [1.5], takeover.WASH_EVENTS: [
                {"time": 0.5, "node": "P", "fraction": 1.0, "buffer_mM": {"S": 1e-12}},
                {"time": 0.5, "node": "Q", "fraction": 0.25, "buffer_mM": {"S": 1e-12}},
                {"time": 0.75, "node": "P", "fraction": 0.5, "buffer_mM": {"S": 2.0}}]}}  # fmt: skip
    router = takeover.router_side(wash)
    block = router["model"]["operators"][1]
    assert block["law"] == takeover.ROUTER and block["sinks"] == ["sample"] and block["inlets"] == ["buffer", "buffer_1"]
    events = router["experiment"]["liquid_routing_events"]
    assert [e["time"] for e in events] == [0.5, 0.75] and len(events[0]["portions"]) == 4
    assert events[0]["portions"][2:] == [{"from": "Q", "to": "sample", "fraction": 0.25},
                                         {"from": "buffer", "to": "Q", "fraction": 0.25}]  # fmt: skip
    shared = [takeover.remove_paths(wash, takeover.wash_paths(wash)),
              takeover.remove_paths(router, takeover.router_paths(router))]
    assert takeover.canonical(shared[0]) == takeover.canonical(shared[1])
