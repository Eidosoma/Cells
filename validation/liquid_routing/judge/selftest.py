"""The judge's synthetic checks (CRITERIA.md §6.3 and §10; amendment 5 V5's three arm 7 copies).

Unit checks of each class rule, then an end-to-end rehearsal on ``synth``'s invented worlds: honest, then with
CRITERIA §4's faults, §6.3's three self-tests, arm 7's planted copies, a plant not caught, and the retry.
Run with ``python3 -m validation.liquid_routing.judge selftest``. It writes small files in a scratch folder
(``LR_JUDGE_SCRATCH``, else the system's temporary folder) and removes them.
"""

import copy
import json
import math
import os
import shutil
import sys
import tempfile
from decimal import Decimal

from . import entries as E, num, phase as P, sjson, synth
from .num import dec, ZERO

RESULTS = []


def check(name, condition, detail=""):
    RESULTS.append((name, bool(condition), detail))
    return condition


# --- unit checks ---------------------------------------------------------------------------------------------


def unit_checks():
    obj, dups = sjson.loads(b'{"a": 1, "b": {"c": 2, "c": 3}, "z": -0, "n": NaN, "t": true}')
    check("strict JSON: a duplicate key is found (C16)", dups == ["/b/c"], dups)
    check("strict JSON: -0 keeps its sign", math.copysign(1.0, obj["z"]) < 0)
    check("strict JSON: NaN is read (D5)", obj["n"] != obj["n"])
    check("strict JSON: a boolean is not a number", not sjson.is_number(obj["t"]))
    doc = {"keep": 1, "list": [{"id": 0}, {"id": 1}, {"id": 2}], "deep": {"x": {"y": 2}}}
    cut, problems = sjson.remove_pointers(doc, ["/list/1", "/list/2", "/deep/x/y"])
    check("L1: pointers removed deepest and highest index first",
          not problems and cut == {"keep": 1, "list": [{"id": 0}], "deep": {"x": {}}}, (cut, problems))
    _cut, problems = sjson.remove_pointers(doc, ["", "/nowhere"])
    check("L1: the empty pointer and an unresolved one are problems", len(problems) == 2, problems)
    check("L1: canonical form writes every number as repr(float(x))",
          sjson.canonical_bytes({"b": 4, "a": [1.5, True, None, "é"]}) == '{"a":[1.5,true,null,"é"],"b":4.0}'.encode())
    # V7, as the table in entries.score_stepped states it
    ref = {ONE_T: dec(0)}
    cases = [
        ("both resolved, order in the window, error ≤ τ: pass", (dec("0.016"), dec("0.004"), dec("0.001")), "pass", False),
        ("both resolved, order in the window, error > τ: fail", (dec("1.016"), dec("1.004"), dec("1.001")), "fail", False),
        ("both resolved, order outside, error ≤ τ: inconclusive by order",
         (dec("0.064"), dec("0.008"), dec("0.001")), "inconclusive", True),
        ("both resolved, order outside, error > τ: inconclusive by order",
         (dec("0.064"), dec("0.008"), dec("1.0")), "inconclusive", True),
        ("neither resolved, error ≤ τ: pass", (dec("1e-30"), dec("1e-30"), dec("1e-30")), "pass", False),
        ("neither resolved, error > τ: fail", (dec("1.0"), dec("1.0"), dec("1.0")), "fail", False),
        ("exactly one at rounding, error ≤ τ: inconclusive by order (V7)",
         (dec("0.016"), dec("0.001"), dec("0.001")), "inconclusive", True),
        ("exactly one at rounding, error > τ: fail (V7)", (dec("0.016"), dec("1.0"), dec("1.0")), "fail", False),
    ]
    for name, (y1, y2, y3), outcome, by_order in cases:
        entry = E.score_stepped(E.Entry("x", "y", "S"), 2, {ONE_T: y1}, {ONE_T: y2}, {ONE_T: y3}, ref, ZERO,
                                dec("1e-12"))
        check("S: " + name, entry.outcome == outcome and entry.by_order == by_order,
              (entry.outcome, entry.by_order, entry.cause))
    entry = E.score_local_orders(E.Entry("x", "T2", "L"), [dec("8e-3"), dec("1e-3"), dec("1.25e-4")], [dec("1e-12")] * 3)
    check("L: resolved orders of 3 pass", entry.outcome == "pass")
    entry = E.score_local_orders(E.Entry("x", "T2", "L"), [dec("4e-3"), dec("1e-3"), dec("2.5e-4")], [dec("1e-12")] * 3)
    check("L: a resolved order of 2 is inconclusive by order", entry.outcome == "inconclusive" and entry.by_order)
    entry = E.score_local_orders(E.Entry("x", "T2", "L"), [dec("1e-14")] * 3, [dec("1e-12")] * 3)
    check("L: no resolved pair is reported, not judged (reading J10)", entry.outcome == "reported")
    entry = E.score_local_orders(E.Entry("x", "T4", "L"), [dec("8e-9"), dec("1e-9"), dec("5e-12")], [dec("1e-12")] * 3)
    check("L: a pair with one error at rounding is reported, not judged, and the resolved pair passes "
          "(§3.4 as written, J10 as ruled)",
          entry.outcome == "pass" and not entry.by_order and entry.q[1] is None
          and abs(entry.q[0] - 3) < dec("1e-30") and entry.detail["pairs_unresolved"] == 1,
          (entry.outcome, entry.by_order, entry.q))
    ledgers = {"energy": "pJ", "local": "fmol", "global_charge": "C"}
    good = "stopped: energy ledger: residual 1.25e-03 pJ, tolerance 1.0e-09 pJ; local ledger: residual -2 fmol, " \
           "tolerance 1e-12 fmol"
    holds, occ, cause = E.m1_parse(good, ledgers, need_energy=True)
    check("M1: V6's format holds", holds and len(occ) == 2, cause)
    check("M1: a message without its digits fails (P18)", not E.m1_parse(E.strip_digits(good), ledgers)[0])
    check("M1: a missing digit fails", not E.m1_parse(good.replace("residual 1.25e-03", "residual .25e-03"), ledgers)[0])
    check("M1: a wrong unit fails", not E.m1_parse(good.replace("1.25e-03 pJ", "1.25e-03 fmol"), ledgers)[0])
    check("M1: |residual| > tolerance is needed",
          not E.m1_parse("energy ledger: residual 1e-12 pJ, tolerance 1e-9 pJ", ledgers)[0])
    check("M1: a ledger name preceded by an underscore is not that ledger",
          not E.m1_parse("my_energy ledger: residual 1 pJ, tolerance 0.1 pJ", ledgers)[0])
    check("M1: the energy ledger is needed where V6 asks for it",
          not E.m1_parse("local ledger: residual 1 fmol, tolerance 0.1 fmol", ledgers, need_energy=True)[0])
    check("M2: half a unit in the residual's last printed digit",
          E.half_last_digit("1.25e-03") == dec("5e-6") and E.half_last_digit("12") == dec("0.5"))
    world = {"links_pL_per_s": [["I", "A", [[0.0, 0.5]]], ["A", "K", [[0.0, 0.5]]]],
             "faces_pL_per_s": [["A", "B", {"T": 0.25}]], "events": [], "volumes_pL": {"A": 4.0}, "end_s": 16.0}
    echo = {"links_pL_per_s": [["A", "K", [[0, 0.5]]], ["I", "A", [[0.0, 0.5]]]],
            "faces_pL_per_s": [["B", "A", {"T": 0.25}]], "events": None, "volumes_pL": {"A": 4.0 * (1 + 1e-13)},
            "end_s": 16}
    check("R1: links as a set, a face either way, 4 = 4.0, null = [] for events, 10⁻¹² relative",
          P.echo_departures(world, echo) == [], P.echo_departures(world, echo))
    check("R1: a number off by 10⁻¹⁰ relative departs",
          P.echo_departures(world, dict(echo, volumes_pL={"A": 4.0 * (1 + 1e-10)})) != [])
    check("R1 and J06: an extra key departs", P.echo_departures(world, dict(echo, extra=1)) != [])
    check("amendment 7, item 5: an echo that carries outputs_s or compare_s departs",
          P.echo_departures(world, dict(echo, outputs_s=[1.0])) != []
          and P.echo_departures(world, dict(echo, compare_s=[1.0])) != [])
    check("amendment 7, item 5: a key the block holds and the echo lacks departs",
          P.echo_departures(world, {k: v for k, v in echo.items() if k != "end_s"}) != [])
    check("amendment 7, item 5: key for key at every level (an extra key inside volumes_pL departs)",
          P.echo_departures(world, dict(echo, volumes_pL={"A": 4.0, "Z": 1.0})) != [])
    check("amendment 7, item 5 and J06b: lists other than links and faces compare in order",
          P.echo_departures({"x": [1.0, 2.0]}, {"x": [2.0, 1.0]}) != [])
    check("R1: an exact zero must stay zero", P.echo_departures({"x": 0.0}, {"x": 1e-300}) != [])
    check("counts: m_n, m_q, m_h and e_round (LAWS §9)",
          (num.m_n(4), num.m_q(4), num.m_h(4, 2), num.M_4) == (44, 130, 48, 90)
          and num.e_round(40, 1, Decimal(1)) == num.mul(Decimal(80), num.U))
    check("grid: S is t/h on the grid, None off it (amendment 7, item 7)",
          num.steps_on_grid(16.25, 0.25) == 65 and num.steps_on_grid(0.3, 0.25) is None)
    lit = sjson.Lit
    check("amendment 7, item 7: S is exact on the literals read as decimals (0.3 / 0.1 = 3, 16 / 0.4 = 40)",
          num.steps_on_grid(lit("0.3"), lit("0.1")) == 3 and num.steps_on_grid(lit("16.0"), lit("0.4")) == 40)
    check("amendment 7, item 7: no tolerance enters (1.0000000001 / 1 is off the grid; J19's 10⁻⁹ took it)",
          num.steps_on_grid(lit("1.0000000001"), lit("1.0")) is None)
    check("amendment 7, item 7: the doubles' exact values are not the literals (Decimal(0.3) / Decimal(0.1) is "
          "no integer)", num.steps_on_grid(Decimal(0.3), Decimal(0.1)) is None)
    loaded_inputs = sjson.loads(b'{"s": 0.4, "t": [16.0], "n": 2}', literals=True)[0]
    check("amendment 7, item 7: an inputs file keeps each literal's text",
          loaded_inputs["s"].text == "0.4" and loaded_inputs["s"] == 0.4 and loaded_inputs["n"] == 2
          and num.literal(loaded_inputs["s"]) == Decimal("0.4"))
    from . import table as T
    check("the reading note's G22: the structure-only parse reads no number, so arm is not checked against the "
          "file's name, while the full reader refuses it (J04)",
          T.top_problems({"kind": T.KIND, "arm": 5, "runs": {}, "missing": [], "units": T.UNITS}, 1,
                         structure_only=True) == []
          and T.top_problems({"kind": T.KIND, "arm": 5, "runs": {}, "missing": [], "units": T.UNITS}, 1) != [])
    from . import reference as REF
    good = {"plant": "P8", "run": "P8 flow", "world": "F1", "step_s": 1.0, "times_s": [1.0, 2.0],
            "H_missing": ["1.5", "2.5"]}
    check("the reading note's J27: plants_reported's published form is read, a candidate form refused",
          REF._reported_problems(good) == [] and REF._reported_problems(dict(good, H_missing="1.5")) != []
          and REF._reported_problems({"run": "P8 flow", "H_missing": ["1.5"]}) != [])
    dup, _dups = sjson.loads(b'{"a": {"x": 1, "x": 2}, "b": 3, "b": 3}')
    sites = sjson.dup_sites(dup)
    check("amendment 7, item 2: every occurrence of a repeated key is kept, and a key repeated with equal values "
          "has one occurrence to form from",
          sites == {"/a/x": 2} and sjson.resolve_dups(dup, {"/a/x": 0})["a"]["x"] == 1
          and sjson.resolve_dups(dup, {})["a"]["x"] == 2, sites)


ONE_T = dec(1)


# --- the end-to-end rehearsal ----------------------------------------------------------------------------------


class Rehearsal:
    def __init__(self, base):
        self.base = base
        self.paths = synth.build(os.path.join(base, "set"))
        self.count = 0

    def score(self, table=None, post=None, missing=(), extra_folders=(), retry_owed=None, top=None, note=None,
              takeover=None, references=None, sample_hashes=None, not_judged=None, rehearsal_record=None):
        from .__main__ import score_files
        self.count += 1
        folder = synth.write_table(self.base, "t%03d" % self.count, 0,
                                   table if table is not None else self.paths["table"], missing=missing, extra=top)
        if post:
            post(os.path.join(folder, "table_arm0.json"))
        owed_path = None
        if retry_owed is not None:
            owed_path = os.path.join(self.base, "owed%03d.json" % self.count)
            from .notes import write_retry_owed
            write_retry_owed(owed_path, 1, retry_owed)
        code, record = score_files(0, self.paths["inputs"], references or self.paths["references"],
                                   note or self.paths["note"], takeover or self.paths["map"],
                                   [folder] + list(extra_folders), retry_owed_path=owed_path, quiet=True,
                                   sample_hashes_path=sample_hashes, not_judged_path=not_judged,
                                   rehearsal_record_path=rehearsal_record)
        if record is None:
            raise RuntimeError("the judge refused to score (code %d)" % code)
        return record

    def write(self, name, text):
        path = os.path.join(self.base, "%03d-%s" % (self.count, name))
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        return path

    def references(self, change):
        """A copy of the synthetic reference folder with ``change`` applied to reference_invented.json's object."""
        self.count += 1
        folder = os.path.join(self.base, "refs%03d" % self.count)
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(self.paths["references"], "reference_invented.json"), "r", encoding="utf-8") as handle:
            obj = json.load(handle)
        change(obj)
        with open(os.path.join(folder, "reference_invented.json"), "w", encoding="utf-8") as handle:
            json.dump(obj, handle, sort_keys=True, indent=1)
        return folder

    def table(self):
        return copy.deepcopy(self.paths["table"])


def verdicts(record):
    return record["requests"]["FR-54"]["verdict"], record["requests"]["FR-57"]["verdict"]


def entry_outcomes(record, run, readout_prefix=""):
    return [e["verdict"] for e in record["entries"] if e["run"] == run and e["readout"].startswith(readout_prefix)]


def run_verdict(record, run):
    return record["runs"][run]["verdict"]


def next_double(x):
    return math.nextafter(x, math.inf)


def e2e(base):
    R = Rehearsal(base)
    honest = R.score()
    outcomes = {e["verdict"] for e in honest["entries"]}
    check("rehearsal: honest, both requests pass", verdicts(honest) == ("pass", "pass"), verdicts(honest))
    check("rehearsal: honest, every entry passes or is reported", outcomes <= {"pass", "reported"}, outcomes)
    check("rehearsal: honest, every plant is caught",
          all(p["verdict"] == "caught" for p in honest["plants"].values()),
          {k: p["verdict"] for k, p in honest["plants"].items() if p["verdict"] != "caught"})
    check("rehearsal: honest, nothing flagged and no retry owed", not honest["flags"] and not honest["retry_owed"],
          honest["flags"][:3])
    classes = {e["class"] for e in honest["entries"]}
    check("rehearsal: every class is exercised (E, R, B, S, L, U, N, M, D)",
          {"E", "R", "B", "S", "L", "U", "N", "M", "D"} <= classes, classes)

    # CRITERIA §6.3: one value of one E series moved by one unit in the last place
    t = R.table()
    t["inv-F1L h=2.0"]["series"]["n_U_B"][2] = next_double(t["inv-F1L h=2.0"]["series"]["n_U_B"][2])
    r = R.score(t)
    check("§6.3: one ulp in a twin's E series is flagged and fails", "fail" in entry_outcomes(r, "inv-F1L h=2.0", "twin n_U_B")
          and verdicts(r)[1] == "fail", verdicts(r))
    t = R.table()
    t["inv-G1 h=1.0"]["series"]["V_K"][0] = 5e-324
    r = R.score(t)
    check("§6.3: one ulp off a structural +0.0 fails", run_verdict(r, "inv-G1 h=1.0") == "fail")
    t = R.table()
    t["inv-G1 h=1.0"]["series"]["H_K"][0] = -0.0
    r = R.score(t)
    check("class E: -0.0 is not +0.0", run_verdict(r, "inv-G1 h=1.0") == "fail")
    # CRITERIA §6.3: a missing digit in a message
    t = R.table()
    t["inv-eq-tr default stop"]["refusal"]["message"] = t["inv-eq-tr default stop"]["refusal"]["message"].replace(
        "residual 1.5e-02", "residual .5e-02")
    r = R.score(t)
    check("§6.3: a missing digit in a stop's message fails M1 and FR-54's stopped-run line",
          r["requests"]["FR-54"]["lines"]["stopped-run report"]["verdict"] == "fail" and verdicts(r)[0] == "fail")
    t = R.table()
    t["inv-eq-tr default recorded"]["refusal"]["message"] = "the energy ledger failed"
    r = R.score(t)
    check("amendment 3 item 3: an M1 miss on a recorded run's stop fails the line", verdicts(r)[0] == "fail")
    # CRITERIA §6.3: a swapped twin
    t = R.table()
    for key in ("t", "series"):
        t["inv-N-none exact j=2"][key] = copy.deepcopy(R.paths["table"]["inv-N-none default j=2"][key])
    r = R.score(t)
    check("§6.3: a swapped twin (the other heat's rows) is flagged and fails",
          "fail" in entry_outcomes(r, "inv-N-buffered exact j=2", "twin") and verdicts(r)[0] == "fail", verdicts(r))
    t = R.table()
    for key in ("t", "series"):
        t["inv-F1 h=2.0"][key] = copy.deepcopy(R.paths["table"]["inv-F2 h=2.0"][key])
    r = R.score(t)
    check("§6.3: a swapped twin (the reversed chain's rows) is flagged and fails",
          "fail" in entry_outcomes(r, "inv-F1L h=2.0", "twin") and verdicts(r)[1] == "fail", verdicts(r))
    t = R.table()
    t["inv-N-none exact j=2"] = copy.deepcopy(R.paths["table"]["inv-N-none exact j=1"])
    r = R.score(t)
    check("§6.3: a swapped twin whose echo departs is refused, so its twin entry is not formed",
          "not formed" in entry_outcomes(r, "inv-N-buffered exact j=2", "twin") and verdicts(r)[0] == "inconclusive")

    # CRITERIA §4's faults
    t = R.table()
    t["inv-F2 h=2.0"]["inputs"]["volumes_pL"]["A"] = 5.5
    r = R.score(t)
    check("§4: a departing echo refuses the run and judges nothing of it",
          run_verdict(r, "inv-F2 h=2.0") == "inconclusive" and not entry_outcomes(r, "inv-F2 h=2.0")
          and verdicts(r) == ("pass", "inconclusive"), verdicts(r))
    t = R.table()
    t["inv-F2 h=0.5"]["series"]["n_T_A"][3] = None
    r = R.score(t)
    check("§4: a judged leaf missing refuses that readout, the rest judged",
          "not formed" in entry_outcomes(r, "inv-F2 h=0.5", "n_T_A") and run_verdict(r, "inv-F2 h=0.5") == "inconclusive"
          and entry_outcomes(r, "inv-F2 h=0.5", "n_U_A").count("pass") > 0)
    t = R.table()
    t["inv-F2 h=0.5"]["series"]["n_T_A"][3] = float("nan")
    r = R.score(t)
    check("§4 and D5: a non-finite judged value is a refused readout",
          "not formed" in entry_outcomes(r, "inv-F2 h=0.5", "n_T_A"))
    t = R.table()
    t["inv-H1 h=0.25"]["source"]["checkout_dirty"] = True
    r = R.score(t)
    check("§4: a provenance fault refuses the run, its readouts judged",
          run_verdict(r, "inv-H1 h=0.25") == "inconclusive" and "pass" in entry_outcomes(r, "inv-H1 h=0.25"))
    t["inv-H1 h=0.25"]["series"]["n_T_A"][2] += 1.0
    r = R.score(t)
    check("§4: a fail stands on a run refused for provenance", run_verdict(r, "inv-H1 h=0.25") == "fail"
          and verdicts(r)[1] == "fail")
    t = R.table()
    del t["inv-G1 h=1.0"]["largest_ion_change_fmol"]
    r = R.score(t)
    check("§4: a recorded-only leaf missing is flagged and refuses nothing",
          verdicts(r) == ("pass", "pass") and any(f["key"] == "largest_ion_change_fmol" for f in r["flags"]))
    t = R.table()
    entry = t["inv-G5 h=0.5"]
    entry.update(status="refused", t=[], series={}, refusal={"kind": "domain", "message": "x", "time_s": None})
    r = R.score(t)
    check("§4: a refusal of kind domain refuses the run", run_verdict(r, "inv-G5 h=0.5") == "inconclusive"
          and verdicts(r)[1] == "inconclusive")
    t = R.table()
    entry = t["inv-J1 h=0.25"]
    keep = 5
    entry["t"] = entry["t"][:keep]
    entry["series"] = {k: v[:keep] for k, v in entry["series"].items()}
    entry.update(status="refused", refusal={"kind": "check", "time_s": 2.25, "message":
                                            "energy ledger: residual 2.0e-03 pJ, tolerance 1.0e-09 pJ"})
    r = R.score(t)
    check("§3.7: a judged run that its own check stops fails (D)", run_verdict(r, "inv-J1 h=0.25") == "fail"
          and verdicts(r)[1] == "fail")
    t = R.table()
    del t["inv-eq-mid exact j=1"]
    r = R.score(t, missing=["inv-eq-mid exact j=1"])
    check("§4: a run in missing is refused", run_verdict(r, "inv-eq-mid exact j=1") == "inconclusive"
          and verdicts(r)[0] == "inconclusive")
    t = R.table()
    t["inv-unlisted run"] = copy.deepcopy(t["inv-G1 h=1.0"])
    r = R.score(t)
    check("§4: a name the registration does not list is ignored and recorded",
          verdicts(r) == ("pass", "pass") and any(f["run"] == "inv-unlisted run" for f in r["flags"]))

    def bump_file(path):
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(" ")
    r = R.score(post=bump_file)
    check("TABLE §1 and J03: a table departing from its SHA256SUMS refuses every run, its readouts judged",
          all(v["verdict"] in (None, "inconclusive") for v in r["runs"].values()) and
          verdicts(r) == ("inconclusive", "inconclusive") and len(r["entries"]) == len(honest["entries"]))
    t = R.table()
    t["inv-F2 h=0.5"]["series"]["n_T_A"][3] += 1.0
    r = R.score(t, post=bump_file)
    check("J03: a fail stands in a table departing from its SHA256SUMS", verdicts(r)[1] == "fail")
    t = R.table()
    del t["inv-H1 h=0.5"]["restart"]
    r = R.score(t)
    check("TABLE §3: an absent key is a provenance fault, not a null", run_verdict(r, "inv-H1 h=0.5") == "inconclusive"
          and "pass" in entry_outcomes(r, "inv-H1 h=0.5"))

    def duplicate(path):
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
        text = text.replace('"kind": "liquid-routing engine table, version 1"',
                            '"kind": "liquid-routing engine table, version 1", "kind": "x"', 1)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        folder = os.path.dirname(path)
        with open(os.path.join(folder, "SHA256SUMS"), "w", encoding="utf-8") as handle:
            handle.write("%s  %s\n" % (synth._sha(path), os.path.basename(path)))
    r = R.score(post=duplicate)
    check("C16: a duplicate key refuses the file", verdicts(r) == ("inconclusive", "inconclusive"))
    t = R.table()
    t["inv-F2 h=4.0"]["host_patch"] = {"id": "x", "change": "y"}
    r = R.score(t)
    check("R4: a host_patch outside role plant refuses the run", run_verdict(r, "inv-F2 h=4.0") == "inconclusive")
    t = R.table()
    t["inv-F6 h=4.0 refused"].update(status="completed", refusal=None)
    r = R.score(t)
    check("§3.7: the expected refusal completing fails arm 3", r["arms"]["3"]["verdict"] == "fail"
          and verdicts(r)[1] == "fail")
    t = R.table()
    t["inv-F6 h=4.0 refused"]["refusal"]["kind"] = "definition"
    r = R.score(t)
    check("§3.7: the expected refusal refused another way leaves arm 3 inconclusive",
          r["arms"]["3"]["verdict"] == "inconclusive")
    t = R.table()
    t["inv-eq-tr default stop"].update(status="completed", refusal=None)
    r = R.score(t)
    check("§3.7 and R10: an expected stop that completes leaves arm 2 and the line inconclusive",
          r["arms"]["2"]["verdict"] == "inconclusive"
          and r["requests"]["FR-54"]["lines"]["stopped-run report"]["verdict"] == "inconclusive"
          and verdicts(r)[0] == "inconclusive")
    t = R.table()
    t["inv-G5 h=2.0"]["record_sha256"] = t["inv-G5 h=1.0"]["record_sha256"]
    r = R.score(t)
    check("V5: two runs sharing a record_sha256 are both refused",
          run_verdict(r, "inv-G5 h=2.0") == "inconclusive" and run_verdict(r, "inv-G5 h=1.0") == "inconclusive")
    t = R.table()
    t["inv-N-buffered default j=1"]["events"][0]["node"] = "2"
    r = R.score(t)
    check("R5: an event's node departing is a provenance fault",
          run_verdict(r, "inv-N-buffered default j=1") in ("inconclusive", "fail"))
    t = R.table()
    t["inv-G5 h=1.0 restart"]["restart"]["time_s"] = 3.0
    r = R.score(t)
    check("R7: a restart whose time is not its variant's refuses the support run, its arm inconclusive",
          r["arms"]["4"]["verdict"] == "inconclusive")
    t = R.table()
    t["inv-P8 flow"].update(status="completed", refusal=None)
    r = R.score(t)
    check("§6.3: an engine plant that completes is not caught, and fails its request",
          r["plants"]["P8 flow"]["verdict"] == "not caught" and verdicts(r)[1] == "fail")
    t = R.table()
    t["inv-P8 event"]["host_patch"] = None
    r = R.score(t)
    check("amendment 4 item 7: P8 with no patch is unscorable", r["plants"]["P8 event"]["verdict"] == "unscorable"
          and verdicts(r)[0] == "inconclusive")

    # amendment 5, V5: arm 7's three planted copies
    t = R.table()
    t["inv-pair router"]["digests"]["state_n"] = "f" * 64
    r = R.score(t)
    check("V5: a changed digest fails the pair", run_verdict(r, "inv-pair router") == "fail"
          and verdicts(r)[1] == "fail")
    t = R.table()
    t["inv-pair router"]["digests"]["mapped:cumulative_heat"] = "f" * 64
    r = R.score(t)
    check("V5: a changed mapped record fails the pair", run_verdict(r, "inv-pair router") == "fail")
    t = R.table()
    del t["inv-pair router"]
    r = R.score(t)
    check("V5: a missing router run is refused", run_verdict(r, "inv-pair router") == "inconclusive"
          and r["arms"]["7"]["verdict"] == "inconclusive")
    t = R.table()
    t["inv-pair wash"]["definition"]["world"]["wells"] = 3
    r = R.score(t)
    check("V5 and J23: a wash definition that does not hash to the note's refuses the pair, nothing judged",
          r["arms"]["7"]["verdict"] == "inconclusive" and not [e for e in r["entries"] if e["run"] == "inv-pair router"
                                                               and e["class"] == "E"])
    t = R.table()
    t["inv-pair wash"]["digests"]["only_wash_array"] = "0" * 64
    r = R.score(t)
    check("V5: an array one side alone saves, not named by the map, refuses the pair",
          r["arms"]["7"]["verdict"] == "inconclusive")

    # the retry (CRITERIA §2 and §7; amendment 5 V3 and V7)
    t = R.table()
    t["inv-H1 h=0.5"] = copy.deepcopy(R.paths["extra"]["inv-H1 order 3 at 0.5"])
    first = R.score(t)
    owed = first["retry_owed"]
    check("retry: an order outside its window owes the retry by the naming rule",
          owed == ["inv-H1 h=0.0625 retry"] and verdicts(first)[1] == "inconclusive", (owed, verdicts(first)))
    retry_folder = synth.write_table(R.base, "retry", 0, {"inv-H1 h=0.0625 retry":
                                                          R.paths["extra"]["inv-H1 h=0.0625 retry"]})
    second = R.score(t, extra_folders=[retry_folder], retry_owed=owed)
    superseded = [e for e in second["entries"] if e.get("superseded_by_retry")]
    covered = second["arms"]["5"]["steps_covered"].get("inv-H1 H_A", {})
    check("retry: the finer triple supersedes the entry, and the request passes",
          verdicts(second) == ("pass", "pass") and superseded and covered.get("covers") == ["0.25", "0.125", "0.0625"]
          and covered.get("dropped") == ["0.5"], (verdicts(second), covered))
    third = R.score(t, retry_owed=owed)
    check("retry: an owed retry run that is missing is refused", run_verdict(third, "inv-H1 h=0.0625 retry") ==
          "inconclusive" and verdicts(third)[1] == "inconclusive")
    r = R.score(extra_folders=[retry_folder])
    check("V3: a retry run present and not owed is flagged and not judged",
          verdicts(r) == ("pass", "pass") and any("not owed" in f["what"] for f in r["flags"]))
    amendment7(R, honest)
    bands(honest, R)
    return R


# --- amendment 7 and the reading note of 28 November ------------------------------------------------------------


def _text_with_first(obj, run, key, first):
    """A table's JSON in which ``run``'s entry holds ``key`` twice: ``first``, then its own value (item 2)."""
    parts = []
    for name, entry in obj["runs"].items():
        body = json.dumps(entry, sort_keys=True)
        if name == run:
            body = "{" + json.dumps(key) + ": " + json.dumps(first) + ", " + body[1:]
        parts.append(json.dumps(name) + ": " + body)
    head = json.dumps({k: v for k, v in obj.items() if k != "runs"}, sort_keys=True)[:-1]
    return head + ', "runs": {' + ", ".join(parts) + "}}"


def _rewrite(path, text):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    with open(os.path.join(os.path.dirname(path), "SHA256SUMS"), "w", encoding="utf-8") as handle:
        handle.write("%s  %s\n" % (synth._sha(path), os.path.basename(path)))


def amendment7(R, honest):
    # item 2: a repeated key in a table; the failing occurrence first, where a plain reading takes the last
    bad = copy.deepcopy(R.paths["table"]["inv-F2 h=0.5"]["series"])
    bad["n_T_A"][3] += 1.0

    def first_is_bad(path):
        with open(path, "r", encoding="utf-8") as handle:
            obj = json.load(handle)
        _rewrite(path, _text_with_first(obj, "inv-F2 h=0.5", "series", bad))
    r = R.score(post=first_is_bad)
    check("amendment 7, item 2: a table with a repeated key refuses its runs, each occurrence is judged, and a fail "
          "in the first occurrence stands", run_verdict(r, "inv-F2 h=0.5") == "fail" and verdicts(r)[1] == "fail"
          and run_verdict(r, "inv-F1 h=2.0") == "inconclusive" and len(r["combinations"]["formed"]) == 2,
          (run_verdict(r, "inv-F2 h=0.5"), verdicts(r)))
    # item 2: two repeated keys on one entry, where only a combination of occurrences fails (a twin)
    moved = {}
    for name in ("inv-F1L h=2.0", "inv-F1 h=2.0"):
        series = copy.deepcopy(R.paths["table"][name]["series"])
        series["n_U_B"][2] = next_double(series["n_U_B"][2])
        moved[name] = series

    def both_repeat(path):
        with open(path, "r", encoding="utf-8") as handle:
            obj = json.load(handle)
        text = _text_with_first(obj, "inv-F1L h=2.0", "series", moved["inv-F1L h=2.0"])
        text = text.replace('"inv-F1 h=2.0": {', '"inv-F1 h=2.0": {"series": %s, '
                            % json.dumps(moved["inv-F1 h=2.0"]), 1)
        _rewrite(path, text)
    r = R.score(post=both_repeat)
    check("amendment 7, item 2: where two repeated keys reach one entry, every combination of their occurrences is "
          "formed (a twin differs only across them, and fails)",
          "fail" in entry_outcomes(r, "inv-F1L h=2.0", "twin n_U_B") and verdicts(r)[1] == "fail",
          (entry_outcomes(r, "inv-F1L h=2.0", "twin n_U_B"), len(r.get("combinations", {}).get("formed", []))))
    # item 4: a run's name in two files' runs; the fail is in the second file, which J05 left unjudged
    t = R.table()
    t2 = {"inv-F2 h=0.5": copy.deepcopy(t["inv-F2 h=0.5"])}
    t2["inv-F2 h=0.5"]["series"]["n_T_A"][3] += 1.0
    second = synth.write_table(R.base, "second%03d" % R.count, 0, t2)
    r = R.score(extra_folders=[second])
    causes = r["runs"]["inv-F2 h=0.5"]["causes"]
    check("amendment 7, item 4: a name found in two files is refused, every entry under it is judged as that run, "
          "and a fail in the second file stands",
          run_verdict(r, "inv-F2 h=0.5") == "fail" and any("found 2 times" in c for c in causes)
          and verdicts(r)[1] == "fail", (run_verdict(r, "inv-F2 h=0.5"), causes[:2]))
    # item 2: a refused strings note refuses every run it binds, and their readouts are still judged
    with open(R.paths["note"], "r", encoding="utf-8") as handle:
        text = handle.read()
    note_path = R.write("registered_strings_rehearsal.json",
                        '{"kind": "liquid-routing registered strings, version 1", ' + text.lstrip()[1:])
    r = R.score(note=note_path)
    check("amendment 7, item 2: a strings note with a repeated key is refused, the judge still judges, and every "
          "run it binds is refused", verdicts(r) == ("inconclusive", "inconclusive")
          and r["strings_note"]["refused"] and run_verdict(r, "inv-F2 h=0.5") == "inconclusive", verdicts(r))
    t = R.table()
    t["inv-F2 h=0.5"]["series"]["n_T_A"][3] += 1.0
    r = R.score(t, note=note_path)
    check("amendment 7, item 2: under a refused strings note a fail stands", run_verdict(r, "inv-F2 h=0.5") == "fail"
          and verdicts(r)[1] == "fail")
    note_obj = json.loads(text)
    note_obj.pop("ledgers")
    r = R.score(note=R.write("registered_strings_rehearsal.json", json.dumps(note_obj)))
    check("amendment 7, item 2: a refused note that names no ledger leaves M1 unformed, never a fail of the run's",
          verdicts(r)[0] == "inconclusive" and r["requests"]["FR-54"]["lines"]["stopped-run report"]["verdict"]
          == "inconclusive", (verdicts(r), r["requests"]["FR-54"]["lines"]["stopped-run report"]))
    # item 2: a refused map refuses every pair it binds, and their digests are still compared
    with open(R.paths["map"], "r", encoding="utf-8") as handle:
        text = handle.read()
    map_path = R.write("takeover_map_rehearsal.json",
                       '{"kind": "liquid-routing takeover map, version 2", ' + text.lstrip()[1:])
    r = R.score(takeover=map_path)
    check("amendment 7, item 2: a map with a repeated key refuses every pair it binds",
          r["arms"]["7"]["verdict"] == "inconclusive" and r["takeover_map"]["refused"]
          and run_verdict(r, "inv-pair router") == "inconclusive")
    t = R.table()
    t["inv-pair router"]["digests"]["state_n"] = "f" * 64
    r = R.score(t, takeover=map_path)
    check("amendment 7, item 2: under a refused map a pair's digest fail stands",
          run_verdict(r, "inv-pair router") == "fail" and r["arms"]["7"]["verdict"] == "fail")
    # item 8: what binds a pair, and what a refused pair leaves judged
    cases = [
        ("the exporter omitted the wash side's definition", lambda t: t["inv-pair wash"].pop("definition")),
        ("operators that depart from the note", lambda t: t["inv-pair router"].update(
            operators=sorted(synth.BASE_OPS + [synth.ROUTER, "synthetic.operator.extra@1"]))),
        ("an inputs other than {}", lambda t: t["inv-pair wash"].update(inputs={"x": 1})),
        ("t differing between the sides", lambda t: t["inv-pair router"].update(t=[0.0, 0.5])),
    ]
    for label, change in cases:
        t = R.table()
        change(t)
        r = R.score(t)
        refused = r["arms"]["7"]["verdict"] == "inconclusive" and \
            any("pair refused" in c for c in r["runs"]["inv-pair router"]["causes"])
        t["inv-pair router"]["digests"]["state_n"] = "f" * 64
        r = R.score(t)
        check("amendment 7, item 8: %s refuses a bound pair, and its digest fail stands" % label,
              refused and run_verdict(r, "inv-pair router") == "fail" and r["arms"]["7"]["verdict"] == "fail",
              (refused, run_verdict(r, "inv-pair router")))
    # item 14: an array of a ledger's error is marked true, so it cannot stand in wash_only beside the magnitude
    takeover = json.loads(open(R.paths["map"], encoding="utf-8").read())
    takeover["pairs"]["inv-pair"]["wash_only"]["wash_ledger_error"] = {"reason": "the wash's ledger's error",
                                                                        "record": True}
    map_path = R.write("map-ledger.json", json.dumps(takeover))
    t = R.table()
    t["inv-pair wash"]["digests"]["wash_ledger_error"] = "9" * 64
    r = R.score(t, takeover=map_path)
    refused = r["arms"]["7"]["verdict"] == "inconclusive" and \
        any("at most one" in c for c in r["runs"]["inv-pair router"]["causes"])
    t["inv-pair router"]["digests"]["state_n"] = "f" * 64
    r = R.score(t, takeover=map_path)
    check("amendment 7, item 14: a ledger's error marked true beside the magnitude refuses the pair (V5's marks), "
          "and its digest fail stands", refused and run_verdict(r, "inv-pair router") == "fail", refused)
    takeover = json.loads(open(R.paths["map"], encoding="utf-8").read())
    takeover["pairs"]["inv-pair"]["definition_paths"]["router"] = ["/operators/9"]
    map_path = R.write("map-pointer.json", json.dumps(takeover))
    t = R.table()
    t["inv-pair router"]["digests"]["state_n"] = "f" * 64
    r = R.score(t, takeover=map_path)
    check("amendment 7, item 8: a pointer that does not resolve refuses the pair, and its digest fail stands",
          run_verdict(r, "inv-pair router") == "fail")
    t = R.table()
    t["inv-pair wash"]["definition"]["world"]["wells"] = 3
    t["inv-pair router"]["digests"]["state_n"] = "f" * 64
    r = R.score(t)
    check("amendment 7, item 8: a wash definition hashing to another value is not the registered pair: refused, "
          "and nothing of it judged, its digest difference no evidence",
          run_verdict(r, "inv-pair router") == "inconclusive"
          and not [e for e in r["entries"] if e["run"] == "inv-pair router" and e["class"] == "E"])
    # items 3 and 9: a table whose sha256 is a line of either of the lead's notes of the sample
    probe = synth.write_table(R.base, "probe%03d" % R.count, 0, R.paths["table"])
    digest = synth._sha(os.path.join(probe, "table_arm0.json"))
    notes_dir = os.path.join(R.base, "sample-notes%03d" % R.count)
    os.makedirs(notes_dir, exist_ok=True)
    first = os.path.join(notes_dir, "FORMAT-SAMPLE-SHA256SUMS-2026-11-28")
    regenerated = os.path.join(notes_dir, "FORMAT-SAMPLE-REGENERATED-SHA256SUMS-2026-11-29")
    with open(first, "w", encoding="utf-8") as handle:
        handle.write("%s  table/table_arm1.json\n" % ("0" * 64))
    with open(regenerated, "w", encoding="utf-8") as handle:
        handle.write("%s  table/table_arm0.json\n" % digest)
    r = R.score(sample_hashes=[first, regenerated])
    check("amendment 7, items 3 and 9: a table whose sha256 is a line of the regenerated note refuses every run in "
          "it, and nothing of it is judged",
          all(e["verdict"] == "not formed" for e in r["entries"]) and verdicts(r) == ("inconclusive", "inconclusive"),
          ({e["verdict"] for e in r["entries"]}, verdicts(r)))
    sample_notes(R.base)
    # item 6: τ takes the smallest of the reference's accuracies over the compared times
    def accuracies(obj):
        series = obj["worlds"]["inv-H1"]["series"]["H_A"]
        series["accuracy"] = ["0", "1e-15", "3e-15", "3e-15", "3e-15"]
    refs = R.references(accuracies)
    r = R.score(references=refs)
    got = [e for e in r["entries"] if e["run"] == "inv-H1 h=0.125" and e["readout"] == "H_A" and e["class"] == "S"]
    taken = (Decimal(got[0]["tolerance"]) - 3 * Decimal(got[0]["est"]) - Decimal(got[0]["e_round"])) if got else None
    check("amendment 7, item 6: τ takes the smallest accuracy over the compared times, not the last one's",
          taken is not None and abs(taken - Decimal("1e-15")) <= Decimal("1e-20"), str(taken))
    # item 17: a refused reference leaves every entry that needs none of its values judged, a fail standing
    refs = R.references(lambda obj: obj.pop("kind"))
    t = R.table()
    t["inv-F1L h=2.0"]["series"]["n_U_B"][2] = next_double(t["inv-F1L h=2.0"]["series"]["n_U_B"][2])
    r = R.score(t, references=refs)
    order = [e["verdict"] for e in r["entries"] if e["run"] == "inv-eq-mid default j=3" and e["readout"] == "T4 order"]
    check("amendment 7, item 17: under a refused reference a twin's fail stands, T4's order is formed from the "
          "run's own rows, and the entries that need the reference are not formed",
          verdicts(r)[1] == "fail" and "fail" in entry_outcomes(r, "inv-F1L h=2.0", "twin n_U_B")
          and order and order[0] in ("pass", "reported")
          and "not formed" in entry_outcomes(r, "inv-F1 h=2.0", "n_T_A")
          and any("item 17" in c for c in r["arms"]["3"]["causes"]), (verdicts(r), order))
    # item 11: the lead's phase-2 note, in its form, with the rehearsal's record behind each citation
    record = R.write("rehearsal-record.json", json.dumps({"entries": [
        {"run": "inv-J1 h=0.25", "readout": "n_T_A", "class": "S", "verdict": "fail"}]}))
    def note11(entries):
        return R.write("phase2_not_judged.json", json.dumps({"entries": entries}))
    cited = note11([{"entry": "inv-J1 h=0.125|n_T_A|S", "rests_on": "inv-J1 h=0.25|n_T_A|S"}])
    r = R.score(not_judged=cited, rehearsal_record=record)
    aside = [e for e in r["entries"] if e["run"] == "inv-J1 h=0.125" and e["readout"] == "n_T_A" and e.get("not_judged")]
    check("amendment 7, item 11: an arm 6 entry that cites its recorded miss is recorded and not judged, and arm 6 is "
          "at best inconclusive", aside and r["arms"]["6"]["verdict"] == "inconclusive", r["arms"]["6"]["verdict"])
    for label, entries, rec in (
            ("one whose readout is not its miss's",
             [{"entry": "inv-J1 h=0.125|n_T_A|S", "rests_on": "inv-J1 h=0.25|n_T_B|S"}], record),
            ("one whose miss the rehearsal's record does not hold",
             [{"entry": "inv-J1 h=0.125|n_T_A|S", "rests_on": "inv-J1 h=0.5|n_T_A|S"}], record),
            ("one with no rehearsal record to confirm it",
             [{"entry": "inv-J1 h=0.125|n_T_A|S", "rests_on": "inv-J1 h=0.25|n_T_A|S"}], None),
            ("a name that is no arm 6 entry", [{"entry": "inv-F1 h=2.0|n_T_A|R", "rests_on": "inv-F1 h=2.0|n_T_A|R"}],
             record)):
        r = R.score(not_judged=note11(entries), rehearsal_record=rec)
        check("amendment 7, item 11: %s sets nothing aside, and arm 6 is judged" % label,
              r["arms"]["6"]["verdict"] == "pass" and not [e for e in r["entries"] if e.get("not_judged")]
              and any(f["file"] == "phase2_not_judged.json" for f in r["flags"]), r["arms"]["6"]["verdict"])
    r = R.score(not_judged=R.write("phase2_not_judged.json", json.dumps({"entries": ["inv-J1 h=0.125|n_T_A|S"]})),
                rehearsal_record=record)
    check("amendment 7, item 11: the first form, a list of names, sets nothing aside",
          r["arms"]["6"]["verdict"] == "pass" and r["phase2_note"]["faults"])
    # the reading note's J16: P8 with a provenance fault is scored as it ran
    t = R.table()
    t["inv-P8 flow"].update(status="completed", refusal=None)
    t["inv-P8 flow"]["source"]["checkout_dirty"] = True
    r = R.score(t)
    check("J16 (the lead's correction): a P8 run with a provenance fault that completes is not caught",
          r["plants"]["P8 flow"]["verdict"] == "not caught" and verdicts(r)[1] == "fail", r["plants"]["P8 flow"])
    t = R.table()
    t["inv-P8 event"]["source"]["checkout_dirty"] = True
    r = R.score(t)
    check("J16: a P8 run with a provenance fault, stopped as named with M1 and M2 holding, is unscorable",
          r["plants"]["P8 event"]["verdict"] == "unscorable" and verdicts(r)[0] == "inconclusive")
    t["inv-P8 event"]["refusal"]["message"] = E.strip_digits(t["inv-P8 event"]["refusal"]["message"])
    r = R.score(t)
    check("J16: a P8 run with a provenance fault whose M1 fails is not caught",
          r["plants"]["P8 event"]["verdict"] == "not caught" and verdicts(r)[0] == "fail")
    t = R.table()
    t["inv-P8 event"]["inputs"]["volumes_pL"]["1"] = 9.0
    r = R.score(t)
    check("J16: a P8 run whose echo departs is unscorable, since nothing of it is judged",
          r["plants"]["P8 event"]["verdict"] == "unscorable")
    # CRITERIA §3.7's M2 for P8 event: H_ev of the run's own row at the exchange's time, never the plant's events
    place = lambda rec: [p for p in rec["plants"]["P8 event"]["places"] if p["series"] == "M2"]
    for label, change in (("its events empty", lambda e: e.update(events=[])),
                          ("its exchange's booked heat 0.0", lambda e: e["events"][0].update(heat=0.0))):
        t = R.table()
        change(t["inv-P8 event"])
        r = R.score(t)
        check("CRITERIA §3.7: P8 event's M2 is formed from the run's own row, with %s it is unchanged" % label,
              r["plants"]["P8 event"]["verdict"] == "caught" and place(r) and place(honest)
              and place(r)[0]["tolerance"] == place(honest)[0]["tolerance"]
              and place(r)[0]["statistic"] == place(honest)[0]["statistic"], place(r))
    stop_flags = lambda rec: [f for f in rec["flags"] if f["run"] == "inv-P8 event" and f["key"] == "refusal/time_s"]
    t = R.table()
    t["inv-P8 event"].update(events=[])
    r = R.score(t)
    check("the lead's ruling on P8 event's stop row: the failed row is the first completed row after the exchange, "
          "te + h, the te row stays in series, and nothing is flagged", r["plants"]["P8 event"]["verdict"] == "caught"
          and not stop_flags(r) and t["inv-P8 event"]["refusal"]["time_s"] == 8.25, stop_flags(r))
    t = R.table()
    entry = t["inv-P8 event"]
    entry.update(events=[])
    entry["refusal"]["time_s"] = 8.0  # a failed row named at the exchange's own time, against TABLE L53 and L75
    r = R.score(t)
    message = entry["refusal"]["message"]
    residual = message.split("residual ")[1].split(" ")[0]
    u = Decimal(1) / Decimal(2 ** 53)
    with num_context():
        s_F = num.gas_constant_times(298.15) * (Decimal(4).ln() + 1) * Decimal(15)  # N_x at te, before its supply
        expected = Decimal("1.0e-10") + Decimal("0.5") * Decimal(10) ** Decimal(residual).as_tuple().exponent + \
            64 * 33 * u * s_F
    got = place(r)
    check("the lead's ruling on P8 event's stop row: a failed row named at the exchange's own time is flagged as not "
          "te + h; M2 is formed from the te row, its e_round C4's at the S its failed row gives, with no event term",
          r["plants"]["P8 event"]["verdict"] == "caught" and got and stop_flags(r)
          and abs(Decimal(got[0]["tolerance"]) - expected) <= Decimal("1e-15") * expected,
          (got[0]["tolerance"] if got else None, str(expected), stop_flags(r)))
    # the lead's ruling (amendment 7, item 8): two pairs whose wash sides hash alike are both refused, and judged
    t = R.table()
    for side in ("wash", "router"):
        copy_ = copy.deepcopy(t["inv-pair %s" % side])
        copy_.update(world="inv-pair2", record="records/inv-pair2 %s.json" % side,
                     record_sha256=synth.record_hash("inv-pair2 %s" % side))
        t["inv-pair2 %s" % side] = copy_
    with open(R.paths["note"], "r", encoding="utf-8") as handle:
        note_obj = json.load(handle)
    note_obj["pairs"]["inv-pair2"] = note_obj["pairs"]["inv-pair"]
    for side in ("wash", "router"):
        note_obj["operators"]["inv-pair2 %s" % side] = note_obj["operators"]["inv-pair %s" % side]
    with open(R.paths["map"], "r", encoding="utf-8") as handle:
        takeover = json.load(handle)
    takeover["pairs"]["inv-pair2"] = copy.deepcopy(takeover["pairs"]["inv-pair"])
    note2 = R.write("note-two-pairs.json", json.dumps(note_obj))
    map2 = R.write("map-two-pairs.json", json.dumps(takeover))
    r = R.score(t, note=note2, takeover=map2)
    both = all(any("hash alike" in c for c in r["runs"]["%s router" % p]["causes"]) for p in ("inv-pair", "inv-pair2"))
    t["inv-pair2 router"]["digests"]["state_n"] = "f" * 64
    r2 = R.score(t, note=note2, takeover=map2)
    check("amendment 7, item 8 (the lead's ruling): two pairs whose wash sides hash alike are both refused, their "
          "digests judged, and a fail stands", both and r["arms"]["7"]["verdict"] == "inconclusive"
          and run_verdict(r2, "inv-pair2 router") == "fail" and r2["arms"]["7"]["verdict"] == "fail"
          and run_verdict(r2, "inv-pair router") == "inconclusive", (both, run_verdict(r2, "inv-pair2 router")))
    # amendment 5, L3: a meaningless sample of the strings note's layout parses by structure alone
    sample = {"kind": "liquid-routing registered strings, version 1", "revision": "e" * 40, "lift_revision": None,
              "ids": {"solver": "x.s@1", "router": "x.r@1", "wash": "x.w@1"},
              "operators": {"inv-X h=1.0": ["x.a@1", "x.b@1"]}, "heat_ids": {"inv-X h=1.0": ""},
              "ledgers": {"placeholder_a": "pL", "placeholder_b": "C"}, "pairs": {"inv-x pair": "b" * 64}}
    from . import notes as NOTES
    ok = NOTES.note_layout_problems(sjson.load(R.write("L3-sample.json", json.dumps(sample))))
    bad = NOTES.note_layout_problems(sjson.load(R.write("L3-sample-bad.json", json.dumps(
        dict(sample, ledgers=["placeholder_a"], extra=1)))))
    check("amendment 5, L3: a meaningless strings-note sample parses by structure, its placeholder ledgers asked "
          "nothing, and a departing key or type is found", ok == [] and len(bad) == 2, (ok, bad))
    # item 2: a map whose repeated key's occurrences differ is judged with each
    with open(R.paths["map"], "r", encoding="utf-8") as handle:
        text = handle.read()
    exempt = json.dumps({"state_n": "identity metadata, in this occurrence only"})
    text = text.replace('"both_differ": {}', '"both_differ": %s, "both_differ": {}' % exempt, 1)
    map_path = R.write("map-two-occurrences.json", text)
    t = R.table()
    t["inv-pair router"]["digests"]["state_n"] = "f" * 64
    r = R.score(t, takeover=map_path)
    check("amendment 7, item 2: a map whose repeated key's occurrences differ is judged with each, and a digest that "
          "one occurrence exempts and the other compares fails", run_verdict(r, "inv-pair router") == "fail"
          and len(r["combinations"]["formed"]) == 2, run_verdict(r, "inv-pair router"))
    with open(R.paths["note"], "r", encoding="utf-8") as handle:
        note_obj = json.load(handle)
    other = dict(note_obj["ids"], solver="synthetic.solver.other@1")
    note_text = json.dumps(note_obj).replace('"ids": ', '"ids": %s, "ids": ' % json.dumps(other), 1)
    r = R.score(note=R.write("note-two-occurrences.json", note_text))
    check("amendment 7, item 2: a strings note whose repeated key's occurrences differ is judged with each, every "
          "run it binds refused and none departing by it", len(r["combinations"]["formed"]) == 2
          and verdicts(r) == ("inconclusive", "inconclusive")
          and not [n for n, v in r["runs"].items() if any(c.startswith("echo") for c in v["causes"])],
          (len(r.get("combinations", {}).get("formed", [])), verdicts(r)))


def sample_notes(base):
    """Amendment 7, item 9: the notes' form, and the judge's recomputation of every line before its tag."""
    from . import notes as NOTES
    import hashlib
    root = os.path.join(base, "format_sample")
    files = {"table/table_arm1.json": b"{}", "table/SHA256SUMS": b"x", "table/records/r.json": b"{}",
             "table-retry/records/deeper/q.json": b"[]", "README.md": b"keys"}
    for name, body in files.items():
        path = os.path.join(root, *name.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as handle:
            handle.write(body)
    lines = ["%s  %s" % (hashlib.sha256(body).hexdigest(), name) for name, body in sorted(files.items())]
    note = os.path.join(base, "FORMAT-SAMPLE-SHA256SUMS-2026-11-28")
    with open(note, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    check("amendment 7, item 9: a note of every file, at any depth, recomputes with no departure",
          NOTES.check_sample_note(root, note) == [], NOTES.check_sample_note(root, note))
    with open(note, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines[1:]) + "\n")
    check("amendment 7, item 9: a file of the sample that the note does not list departs",
          any("does not list" in f for f in NOTES.check_sample_note(root, note)))
    with open(note, "w", encoding="utf-8") as handle:
        handle.write("\n".join([lines[0].replace(lines[0][:64], "0" * 64)] + lines[1:]) + "\n")
    check("amendment 7, item 9: a line whose sha256 is not the file's departs",
          any("not the note's" in f for f in NOTES.check_sample_note(root, note)))
    bad = os.path.join(base, "sample-note.txt")
    with open(bad, "w", encoding="utf-8") as handle:
        handle.write("%s  ./README.md\n" % hashlib.sha256(b"keys").hexdigest())
    faults = NOTES.read_sample_note(bad)[1]
    check("amendment 7, item 9: a note not named by the form, or a path not relative with / between parts, departs",
          any("its name" in f for f in faults) and any("not relative" in f for f in faults), faults)


# --- the bands, pinned by hand: one entry per CRITERIA §1 row, with 8u, 32u, C2, C4 and V8 ------------------------


def bands(record, R):
    u = Decimal(1) / Decimal(2 ** 53)
    with num_context():
        RT = num.gas_constant_times(298.15)
        ln = lambda x: Decimal(x).ln()
        lam_eq, lam_N, lam_F, lam_G, lam_J = ln(5), ln(4), -ln(Decimal(1e-12)), ln(4), ln(3)
        sF = lambda lam, total: RT * (lam + 1) * total
        sites = Decimal(3011070.38) / Decimal(602214076)
        trace = Decimal(1e-12)
        N_T_F1 = Decimal(10.0) + Decimal(5e-12) + Decimal(0.625) * trace * 4
        N_U_F1 = Decimal(4.0) + Decimal(5e-12) + Decimal(0.625) * trace * 4
        cases = [
            ("arm 1 amounts, T1: m_f (S + 1) u N_x", "inv-eq-mid exact j=0", "n_T_1", "R", "2", 40 * 2 * u * 21),
            ("T3: (m_f + 24) (S + 1) u s_F", "inv-eq-mid exact j=0", "H_face", "R", "2",
             64 * 2 * u * sF(lam_eq, 21)),
            ("T4's R: m_4 (S + 1) u s_F, no accuracy (J01)", "inv-eq-mid default j=0", "H_face", "R", "0.125",
             90 * 2 * u * sF(lam_eq, 21)),
            ("arm 2's sum after the exchange, with its event term", "inv-N-buffered exact j=2", "sum n_T", "R", "10",
             40 * 41 * u * Decimal("15.75") + 8 * u * Decimal("15.75")),
            ("the exchange's sample: 8 u N_x without its own supply (C3)", "inv-N-buffered exact j=2",
             "exchange sample", "R", "8", 8 * u * 15),
            ("the exchange's heat: 32 u s_F with its own supply (amendment 2 item 2)", "inv-N-buffered exact j=2",
             "exchange heat", "R", "8", 32 * u * sF(lam_N, Decimal("15.75"))),
            ("arms 3 to 5 amounts: m_n (S + 1) u N_x, H = 4", "inv-F1 h=2.0", "n_T_A", "R", "4", 44 * 3 * u * N_T_F1),
            ("labels: m_q (S + 1) u N_x", "inv-F1L h=2.0", "label_T_tag_B", "R", "4", 130 * 3 * u * N_T_F1),
            ("heats of flow: (m_n + m_h) (S + 1) u s_F", "inv-F1 h=2.0", "H_tot", "R", "4",
             (44 + 48) * 3 * u * sF(lam_F, N_T_F1 + N_U_F1)),
            ("a portion's loss: (m_n + m_h) (S + 1) u s_F with its own supply, H = 3, N = 1, and 8 u s_F for its own "
             "delivery and the one before (J12, the lead's scope)", "inv-G1 h=1.0", "portion 1 loss", "R", "3",
             ((42 + 36) * 4 + 2 * 8) * u * sF(lam_G, 5)),
            ("arm 4's amounts after two deliveries: m_n (S + 1) u N_x and 8 u N_x for each (J12, the lead's scope)",
             "inv-G1 h=1.0", "n_T_K", "R", "4", (42 * 5 + 2 * 8) * u * 5),
            ("arm 6 amounts: (m_n + m_f) (S + 1) u N_x", "inv-J1 h=0.25", "n_U_A", "R", "4",
             84 * 17 * u * Decimal("3.5")),
            ("arm 6 heats: (m_n + m_f + m_h) (S + 1) u s_F", "inv-J1 h=0.25", "energy identity", "R", "4",
             132 * 17 * u * sF(lam_J, Decimal("5.5") + Decimal("3.0") + 2 * Decimal("0.25") * Decimal("0.5") * 4)),
            ("V8: 64 (S + 1) u × the sites", "inv-F7 h=2.0", "sites sum (run)", "R", "4", 64 * 3 * u * sites),
        ]
        for name, run, readout, cls, time, expected in cases:
            got = [e for e in record["entries"] if e["run"] == run and e["readout"] == readout and e["class"] == cls
                   and e["time_s"] is not None and Decimal(e["time_s"]) == Decimal(time)]
            ok = len(got) == 1 and got[0]["tolerance"] is not None and \
                abs(Decimal(got[0]["tolerance"]) - expected) <= Decimal("1e-15") * expected
            check("band: " + name, ok, (got[0]["tolerance"] if got else None, str(expected)))
        got = [e for e in record["entries"] if e["run"] == "inv-N-buffered exact j=2" and e["readout"] ==
               "exchange heat" and e["class"] == "S"]
        s_own = sF(lam_N, Decimal("15.75"))
        expected = 64 * 33 * u * s_own + 8 * u * s_own
        check("band: C2, the exchange's heat by class S: (m_f + 24) at S = te/h₃, plus its event term",
              len(got) == 1 and abs(Decimal(got[0]["e_round"]) - expected) <= Decimal("1e-15") * expected,
              (got[0].get("e_round") if got else None, str(expected)))
        message = R.paths["table"]["inv-P8 event"]["refusal"]["message"]
        residual = message.split("residual ")[1].split(" ")[0]
        half = Decimal("0.5") * Decimal(10) ** Decimal(residual).as_tuple().exponent
        expected = Decimal("1.0e-10") + half + 64 * 34 * u * sF(lam_N, Decimal("15.75"))
        place = [p for p in record["plants"]["P8 event"]["places"] if p["series"] == "M2"]
        check("band: C4, P8 event's M2: tolerance + half a digit + (m_f + 24)(S + 1) u s_F at the stop row",
              len(place) == 1 and abs(Decimal(place[0]["tolerance"]) - expected) <= Decimal("1e-15") * expected,
              (place[0]["tolerance"] if place else None, str(expected)))


class num_context:
    def __enter__(self):
        import decimal
        self.saved = decimal.getcontext().copy()
        decimal.getcontext().prec = 60
        return self

    def __exit__(self, *exc):
        import decimal
        decimal.setcontext(self.saved)


# --- the registered shapes: every registered run, meaningless numbers, no reference file --------------------------


def registered_shapes(base):
    """Drive phases 1 and 2, every retry owed, through the registered worlds and names, with structure-valid tables
    of meaningless numbers and no reference file: nothing may crash, every name must be found, every tolerance be
    finite, and no request may pass."""
    from . import world as W, reference as REF, notes as NOTES
    from .__main__ import score_files
    here = os.path.dirname(os.path.abspath(__file__))
    inputs_path = os.path.join(here, "..", "spec", "inputs.json")
    loaded = sjson.load(inputs_path, literals=True)  # amendment 7, item 7: the registered literals
    registry = W.Registry(loaded.obj)
    revision1, revision2 = "a" * 40, "b" * 40
    from .plants import registered_places
    places = registered_places(registry)
    check("amendment 7, item 10: C0's places are its table's 28, by plant, world, step and heat: P17 by plant, "
          "world and step (its row names no heat), P5 at H1's finest step, P19 one row for J1, P8 and P18 none",
          len(places) == 28 and ("P17", "N-buffered", 0.25, None) in places and ("P5", "H1", 0.0625, None) in places
          and ("P19", "J1", None, None) in places and ("P16", "eq-mid", 2.0, "exact") in places
          and not [p for p in places if p[0] in ("P8 event", "P8 flow", "P18")], len(places))
    rows = [{"plant": plant, "check": "R", "class": "R", "world": world, "time_s": 1.0,
             "step_s": step if step is not None else 1.0, "honest": "1", "planted": "2", "distance": "1",
             "expected_tolerance": "0.001", "margin": "1000", "no_margin": False}
            for plant, world, step, heat in places]
    for row, (_plant, _world, _step, heat) in zip(rows, places):
        if heat is not None:
            row["heat"] = heat
    probe = os.path.join(base, "plants-probe.json")
    with open(probe, "w", encoding="utf-8") as handle:
        json.dump({"plants": rows}, handle)
    ref = REF.Reference(probe, 2)
    REF._c0_plants(registry, ref, "probe", 2, places)
    check("amendment 7, item 10: C0 finds a row at every place, P17's row with no heat key among them",
          ref.checks and all(passed for _name, passed in ref.checks), ref.faults)
    REF._c0_plants(registry, ref, "probe less P17", 2, places + [("P17", "N-buffered", 0.5, None)])
    check("amendment 7, item 10: C0 refuses a file that lacks a place", not ref.checks[-1][1], ref.checks[-1])
    meanings = list(NOTES.REQUIRED_MEANINGS)

    def entry(run, revision):
        world = registry.worlds.get(run.world)
        if run.arm == 7:
            digests = {"state": "1" * 64}
            for m in meanings + ["label_removals"]:
                digests["mapped:%s" % m] = "2" * 64
                digests["%s_%s" % (run.side, m)] = "3" * 64
            definition = {"shared": 1, "pair": run.pair, "own": {"side": run.side}}
            ops = sorted(["x.model@1", "x.%s@1" % run.side])
            return {"status": "completed", "world": run.pair, "heat": "exact", "variant": None, "solver": "x.solver@1",
                    "heat_id": "", "operators": ops, "step_s": 1.0, "steps": 1, "t": [0.0], "series": {},
                    "events": [], "inputs": {}, "definition": definition, "checks": {}, "restart": None,
                    "digests": digests, "host_patch": None, "largest_ion_change_fmol": 0.0, "refusal": None,
                    "source": source(revision), "record": "r", "record_sha256": synth.record_hash(run.name)}
        outs = P.outputs_for(registry, run)
        names = REF.required_series(world, run.arm) + ["H_%s" % i for i in world.heat_holders()]
        if world.has_face:
            names.append("H_face")
        names += world.label_series()
        if world.site_node():
            node, ligand = world.site_node(), world.sites["ligand"]
            names += ["n_%s_%s" % (ligand, node), "free_sites_%s" % node, "bound_%s_%s" % (ligand, node)]
        names = sorted(set(names) - {"H_tot"})
        t = [float(time) for _S, time in outs]
        events = []
        for event in world.events:
            if event["kind"] == "exchange":
                events.append({"kind": "exchange", "time_s": event["time_s"], "node": event["node"],
                               "before": {"T": 1.0}, "sample": {"T": 1.0}, "supplied": {"T": 1.0}, "heat": 1.0})
            else:
                events.append({"kind": "delivery", "time_s": event["time_s"], "volume": 1.0, "amount": {"T": 1.0},
                               "loss": 1.0, "resident": 1.0, "arriving": 1.0})
        out = {"status": "completed", "world": run.world, "heat": run.heat, "variant": run.variant,
               "solver": "x.solver@1", "heat_id": "x.heat.%s@1" % run.heat if world.has_face else "",
               "operators": ["x.model@1"], "step_s": run.step, "steps": world.grid_count(run.step), "t": t,
               "series": {n: [1.0] * len(t) for n in names}, "events": events,
               "inputs": world.echo(run.step, no_router=run.no_router), "definition": {}, "checks": {},
               "restart": None, "digests": {}, "host_patch": None, "largest_ion_change_fmol": 0.0, "refusal": None,
               "source": source(revision), "record": "r", "record_sha256": synth.record_hash(run.name)}
        if run.restart_time() is not None:
            out["restart"] = {"time_s": run.restart_time(), "step_index": num.steps_on_grid(run.restart_time(),
                                                                                             run.step),
                              "through": "checkpoint"}
        if run.role in ("expected stop", "plant") or (run.role == "recorded"):
            out.update(status="refused", t=t[:1], series={n: [1.0] for n in names}, events=[],
                       refusal={"kind": "check", "time_s": float(outs[1][1]),
                                "message": "energy ledger: residual 2.5e+01 pJ, tolerance 1e-06 pJ"})
            if run.role == "plant":
                out["host_patch"] = {"id": "x", "change": run.variant}
        if run.role == "expected refusal":
            out.update(status="refused", t=[], series={}, events=[],
                       refusal={"kind": "domain", "message": "throughput above 1", "time_s": None})
        return out

    def source(revision):
        return {"engine_revision": revision, "checkout_dirty": False, "snapshot": "s",
                "snapshot_patch_sha256": sjson.EMPTY_SHA256, "python": "3", "numpy": "x", "scipy": "x", "jax": "x",
                "blas_threads": 1, "machine": "m"}

    def note(path, revision, names, pairs):
        ops = {n: (["x.model@1"] if registry.runs[n].arm != 7 else
                   sorted(["x.model@1", "x.%s@1" % registry.runs[n].side])) for n in names}
        heat_ids = {n: ("x.heat.%s@1" % registry.runs[n].heat if registry.worlds[registry.runs[n].world].has_face
                        else "") for n in names if registry.runs[n].arm != 7}
        obj = {"kind": "liquid-routing registered strings, version 1", "revision": revision, "lift_revision": None,
               "ids": {"solver": "x.solver@1", "router": "x.router@1", "wash": "x.wash@1"}, "operators": ops,
               "heat_ids": heat_ids, "ledgers": {"energy": "pJ"}, "pairs": pairs}
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(obj, handle)

    def tables(folder, names, revision):
        by_arm = {}
        for n in names:
            by_arm.setdefault(registry.runs[n].arm, {})[n] = entry(registry.runs[n], revision)
        path = os.path.join(base, folder)
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "SHA256SUMS"), "w", encoding="utf-8") as sums:
            for arm, runs in sorted(by_arm.items()):
                obj = {"kind": "liquid-routing engine table, version 1", "arm": arm, "runs": runs, "missing": [],
                       "units": {"amount": "fmol", "volume": "pL", "energy": "pJ", "time": "s"}}
                name = "table_arm%d.json" % arm
                with open(os.path.join(path, name), "w", encoding="utf-8") as handle:
                    json.dump(obj, handle)
                sums.write("%s  %s\n" % (synth._sha(os.path.join(path, name)), name))
        return path

    def sound(record, names, label):
        absent = [n for n in names if record["runs"].get(n, {}).get("status") == "missing"]
        infinite = [e for e in record["entries"] if e["tolerance"] in ("Infinity", "NaN")]
        passing = [k for k, v in record["requests"].items() if v["verdict"] == "pass"]
        check("registered shapes, %s: every name found, every tolerance finite, no request passes" % label,
              not absent and not infinite and not passing, (absent[:3], len(infinite), passing))

    pairs = {p: sjson.canonical_sha256({"shared": 1, "pair": p, "own": {"side": "wash"}}) for p in registry.pairs}
    phase1 = sorted(n for n, r in registry.runs.items() if r.arm != 6)
    phase2 = sorted(n for n, r in registry.runs.items() if r.arm == 6)
    note(os.path.join(base, "note1.json"), revision1, phase1, pairs)
    note(os.path.join(base, "note2.json"), revision2, phase2, {})
    takeover = {"kind": "liquid-routing takeover map, version 2", "pairs": {p: {
        "definition_paths": {"wash": ["/own"], "router": ["/own"]},
        "records": {m: {"wash": "wash_%s" % m, "router": "router_%s" % m, "index": None}
                    for m in meanings + ["label_removals"]},
        "both_differ": {}, "wash_only": {}, "router_only": {}} for p in registry.pairs}}
    with open(os.path.join(base, "map.json"), "w", encoding="utf-8") as handle:
        json.dump(takeover, handle)
    empty = os.path.join(base, "no-references")
    os.makedirs(empty, exist_ok=True)
    t1 = tables("table", phase1, revision1)
    code, first = score_files(1, inputs_path, empty, os.path.join(base, "note1.json"), os.path.join(base, "map.json"),
                              [t1], quiet=not os.environ.get("LR_JUDGE_VERBOSE"))
    check("registered shapes: phase 1 scores", first is not None, code)
    if first is None:
        return
    sound(first, phase1, "phase 1, first pass")
    owed = sorted(n for n, c in registry.retry_candidates().items() if c[0] in (1, 2, 5))
    for n in owed:
        registry.register_retry(n)
    tr = tables("table-retry", owed, revision1)
    owed_path = os.path.join(base, "retry_owed.json")
    NOTES.write_retry_owed(owed_path, 1, owed)
    registry = W.Registry(loaded.obj)
    code, second = score_files(1, inputs_path, empty, os.path.join(base, "note1.json"),
                               os.path.join(base, "map.json"), [t1, tr], retry_owed_path=owed_path, quiet=True)
    check("registered shapes: phase 1 scores with every retry of arms 1, 2 and 5 owed (%d runs)" % len(owed),
          second is not None and len(owed) == 21, (code, len(owed)))
    if second is not None:
        sound(second, phase1 + owed, "phase 1 after the retry")
    first_path = os.path.join(base, "phase1.json")
    with open(first_path, "wb") as handle:
        handle.write(sjson.dump_record(second or first))
    t2 = tables("table-arm6", phase2, revision2)
    code, third = score_files(2, inputs_path, empty, os.path.join(base, "note2.json"), None, [t2],
                              phase1_verdict_path=first_path, quiet=True)
    check("registered shapes: phase 2 scores, carrying phase 1's two FR-57 lines",
          third is not None and isinstance(third["requests"]["FR-57"]["lines"]["flow alone"], dict), code)
    if third is not None:
        sound(third, phase2, "phase 2")
    owed2 = ["J1 h=0.0625 retry"]
    registry.register_retry(owed2[0])
    tr2 = tables("table-arm6-retry", owed2, revision2)
    owed2_path = os.path.join(base, "retry_owed_2.json")
    NOTES.write_retry_owed(owed2_path, 2, owed2)
    code, fourth = score_files(2, inputs_path, empty, os.path.join(base, "note2.json"), None, [t2, tr2],
                               retry_owed_path=owed2_path, phase1_verdict_path=first_path, quiet=True)
    check("registered shapes: phase 2 scores with arm 6's retry owed", fourth is not None, code)
    if fourth is not None:
        sound(fourth, phase2 + owed2, "phase 2 after the retry")


def main():
    base = tempfile.mkdtemp(prefix="lr-judge-", dir=os.environ.get("LR_JUDGE_SCRATCH") or None)
    try:
        unit_checks()
        e2e(base)
        shapes = os.path.join(base, "registered-shapes")
        os.makedirs(shapes, exist_ok=True)
        registered_shapes(shapes)
    except Exception as exc:  # a crash is a failed check, reported with the rest
        import traceback
        traceback.print_exc()
        check("the synthetic checks run to the end", False, repr(exc))
    finally:
        shutil.rmtree(base, ignore_errors=True)
    failed = [r for r in RESULTS if not r[1]]
    for name, ok, detail in RESULTS:
        print("%s %s%s" % ("PASS" if ok else "FAIL", name, "" if ok else "  [%s]" % (json.dumps(detail, default=str)[:300])))
    print("%d checks, %d failed" % (len(RESULTS), len(failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
