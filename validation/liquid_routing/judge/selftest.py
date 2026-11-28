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
            "end_s": 16, "outputs_s": "ignored"}
    check("R1: links as a set, a face either way, 4 = 4.0, null = [] for events, 10⁻¹² relative",
          P.echo_departures(world, echo) == [], P.echo_departures(world, echo))
    check("R1: a number off by 10⁻¹⁰ relative departs",
          P.echo_departures(world, dict(echo, volumes_pL={"A": 4.0 * (1 + 1e-10)})) != [])
    check("R1 and J06: an extra key departs", P.echo_departures(world, dict(echo, extra=1)) != [])
    check("R1: an exact zero must stay zero", P.echo_departures({"x": 0.0}, {"x": 1e-300}) != [])
    check("counts: m_n, m_q, m_h and e_round (LAWS §9)",
          (num.m_n(4), num.m_q(4), num.m_h(4, 2), num.M_4) == (44, 130, 48, 90)
          and num.e_round(40, 1, Decimal(1)) == num.mul(Decimal(80), num.U))
    check("grid: S is t/h on the grid, None off it (reading J19)",
          num.steps_on_grid(16.25, 0.25) == 65 and num.steps_on_grid(0.3, 0.25) is None)


ONE_T = dec(1)


# --- the end-to-end rehearsal ----------------------------------------------------------------------------------


class Rehearsal:
    def __init__(self, base):
        self.base = base
        self.paths = synth.build(os.path.join(base, "set"))
        self.count = 0

    def score(self, table=None, post=None, missing=(), extra_folders=(), retry_owed=None, top=None):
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
        code, record = score_files(0, self.paths["inputs"], self.paths["references"], self.paths["note"],
                                   self.paths["map"], [folder] + list(extra_folders), retry_owed_path=owed_path,
                                   quiet=True)
        if record is None:
            raise RuntimeError("the judge refused to score (code %d)" % code)
        return record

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
    check("TABLE §1: a table departing from its SHA256SUMS refuses every run in it",
          all(v["verdict"] in (None, "inconclusive") for v in r["runs"].values()) and
          verdicts(r) == ("inconclusive", "inconclusive"))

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
    return R


def main():
    base = tempfile.mkdtemp(prefix="lr-judge-", dir=os.environ.get("LR_JUDGE_SCRATCH") or None)
    try:
        unit_checks()
        e2e(base)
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
