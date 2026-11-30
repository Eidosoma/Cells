"""The judge's self-tests (CRITERIA.md section 8, items 1 to 15), on invented data only.

    python selftest.py [--out FILE]

Each check states its outcome as CRITERIA.md section 8 does. A check whose outcome rests on an open question
(RULES.md section 18) asserts that the judge reports it held, and is listed as held. The classifier's counts
and READOUTS.md section 2's lists are checked on inputs.json, the one place a registered block is read: by
structure, with no value of a run.
"""

import copy
import hashlib
import json
import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import criteria as cr  # noqa: E402
import identities  # noqa: E402
import judge as J  # noqa: E402
import notes  # noqa: E402
import plantdefs as pd  # noqa: E402
import plants  # noqa: E402
import synth  # noqa: E402
from evaluate import RunResult, _c2_verdict, _equal_series, evaluate_judged, evaluate_support  # noqa: E402
from model import Family  # noqa: E402
from reference import read_reference  # noqa: E402
from strictjson import StrictJSONError, load_bytes, load_path  # noqa: E402
from table import Entry, TableFolder, check_entry, read_table_folder  # noqa: E402

SPEC = os.path.join(os.path.dirname(HERE), "spec")
RESULTS = []
EPS = cr.EPS


def check(item, name, ok, detail="", held=None):
    RESULTS.append({"item": item, "name": name, "ok": bool(ok), "detail": str(detail)[:300], "held": held})


def faults_have(faults, text):
    return any(text in f for f in faults)


class World:
    """The invented worlds, their references and their tables, in a scratch folder."""

    def __init__(self, tmp):
        self.tmp = tmp
        self.reg, self.reg_bytes = load_path(os.path.join(SPEC, "inputs.json"))
        self.inv = synth.invented_inputs(self.reg)
        self.inv_bytes = synth.dumps(self.inv)
        self.fam = {f: Family(f, self.inv) for f in "ACD"}
        note = notes.read_constants(SPEC)
        self.note = note
        self.consts = {f: note.for_family(f, len(self.fam[f].labels)) for f in "ACD"}
        self.n = 0

    def ref_doc(self, f):
        return synth.synth_reference(self.fam[f], self.inv_bytes)

    def read_ref(self, doc, f, raw=None):
        self.n += 1
        p = os.path.join(self.tmp, f"ref_{f}_{self.n}.json")
        with open(p, "wb") as h:
            h.write(raw if raw is not None else synth.dumps(doc))
        return read_reference(p, f, self.inv, self.inv_bytes)

    def entry(self, f, run, key, retry=False):
        return synth.synth_entry(self.fam[f], run, key, retry)

    def c0(self, f, run, key, raw, retry=False):
        return check_entry(self.fam[f], run, key, raw, retry=retry)

    def folder(self, tables, sums="auto", refused_hashes=()):
        self.n += 1
        d = os.path.join(self.tmp, f"table_{self.n}")
        os.makedirs(d)
        lines = []
        for f, t in tables.items():
            raw = t if isinstance(t, bytes) else synth.dumps(t)
            with open(os.path.join(d, f"table_{f}.json"), "wb") as h:
                h.write(raw)
            lines.append(f"{hashlib.sha256(raw).hexdigest()}  table_{f}.json")
        if sums == "auto":
            with open(os.path.join(d, "SHA256SUMS"), "w") as h:
                h.write("\n".join(lines) + "\n")
        elif sums is not None:
            with open(os.path.join(d, "SHA256SUMS"), "w") as h:
                h.write(sums)
        return d, read_table_folder(d, self.inv, families=tuple(tables), refused_hashes=refused_hashes)

    def first(self, f, tweak=None):
        """A first-triple folder for family f, read with C0, after `tweak(table)`."""
        t = synth.synth_table(self.fam[f])
        if tweak:
            tweak(t)
        return self.folder({f: t})[1]


# ---------------------------------------------------------------------- the classifier and the lists
def test_classifier(w):
    for f, want in (("A", 5270), ("C", 189), ("D", 486)):
        fam = Family(f, w.reg)
        run = f
        labs = [s for s in fam.published(run).values() if s.kind == "label"]
        n = sum(sum(1 for c in fam.constant_mask(s, run) if c is True) for s in labs)
        check(0, f"rules 1 to 7 give the protocol's {want} constant label entries in {f}", n == want, n)
    fam = Family("A", w.reg)
    te = fam.te("cell_0")
    after = [(row, lab) for row in fam.labelled_rows for lab in fam.labels
             if fam.label_constant(row, "cell_0", lab, te, "A")]
    check(0, "rule 8 makes 12 removal-record labels constant after the event in A", len(after) == 12, len(after))
    want = {
        "A": {"cell_0": ["M", "N", "Pi", "R", "R_s"], "cell_1": ["M", "N", "Pi", "R", "R_s", "Z", "Zp"],
              "space_0": ["M", "R"]},
        "C": {"cell_0": ["M", "N", "Pi", "R", "R_s", "Z", "Zp"], "space_0": ["M", "R"]},
        "D": {"cell_0": ["M", "M2", "N", "Pi", "R", "R_s"]}}
    for f in "ACD":
        fam = Family(f, w.reg)
        got = {q: sorted(r) for q, r in fam.published_rows(f).items() if r}
        check(0, f"READOUTS.md section 2's published rows in {f}", got == want[f], got)
    fam = Family("A", w.reg)
    pub = fam.published("A")
    labels = [n for n, s in pub.items() if s.kind == "label"]
    gens = [n for n, s in pub.items() if s.attrs.get("generation")]
    check(0, "A publishes R's eleven labels at three places and R_s's at two", len(labels) == 55, len(labels))
    check(0, "A publishes READOUTS.md section 1's ten generation counters per generation", len(gens) == 20, len(gens))
    check(0, "A's removal counters are tx_a's and rel_a's only (LAWS.md section 6)",
          sorted(n for n, s in pub.items() if s.kind == "removal_counter") == ["rem_C@tx_a", "rem_H@rel_a",
                                                                               "rem_W@tx_a"])
    d = Family("D", w.reg)
    extra = [n for n in d.published("D rate0") if n not in d.published("D")]
    check(0, "D rate0 adds its route's two series to D's", extra == ["int_D@deg_R_s", "H_deg@deg_R_s"], extra)


# ---------------------------------------------------------------------- 1. C0
def test_c0(w):
    doc = w.ref_doc("A")
    r = w.read_ref(doc, "A")
    check(1, "a well-formed invented reference has no C0 fault", not r.faults, r.faults[:3])
    d = copy.deepcopy(doc)
    d["units"]["amount"] = "pmol"
    check(1, "a wrong unit is refused, named", faults_have(w.read_ref(d, "A").faults, "unit amount"))
    d = copy.deepcopy(doc)
    s = d["runs"]["A"]["series"]["label_R@cell_0/cell_0-g0-tx_a"]
    s["class"][0], s["accuracy"][0] = "stepped", 0.0
    check(1, "a class against SPEC.md section 8 is refused, named",
          faults_have(w.read_ref(d, "A").faults, "SPEC.md section 8 makes it constant"))
    base_scale = doc["runs"]["A"]["series"]["n_R@cell_0"]["scale"]
    for rel, want in ((1e-11, "refused"), (1e-13, "passes")):
        d = copy.deepcopy(doc)
        d["runs"]["A"]["series"]["n_R@cell_0"]["scale"] = base_scale * (1.0 + rel)
        rr = w.read_ref(d, "A")
        bad = faults_have(rr.faults, "n_R@cell_0: scale")
        check(1, f"a scale off by {rel:g} relative is {want} (amendment 1, item 4)",
              bad if want == "refused" else not bad, rr.faults[:2])
    d = copy.deepcopy(w.ref_doc("D"))
    d["runs"]["D rate0"]["series"]["int_D@deg_R_s"]["scale"] = 1e-30
    check(1, "a zero scale stated as anything but 0.0 is refused (amendment 1, item 4)",
          faults_have(w.read_ref(d, "D").faults, "must be 0.0"))
    d = copy.deepcopy(doc)
    s_ = d["runs"]["A"]["series"]["int_D_row@R@cell_0"]
    s_["class"][0], s_["accuracy"][0] = "stepped", 0.0
    check(1, "a reference that classes int_D_row as stepped at t = 0 is refused (amendment 1, item 10)",
          faults_have(w.read_ref(d, "A").faults, "int_D_row@R@cell_0 at 0.0 s"))
    d = copy.deepcopy(doc)
    d["runs"]["A"]["series"]["n_R@cell_0"]["accuracy"][5] = 2e-11 * d["runs"]["A"]["series"]["n_R@cell_0"]["scale"]
    check(1, "an accuracy above 1e-11 of its scale is refused, named",
          faults_have(w.read_ref(d, "A").faults, "accuracy"))
    d = copy.deepcopy(doc)
    d["runs"]["A"]["checks"].pop("hold_identity")
    check(1, "a missing check is refused, named", faults_have(w.read_ref(d, "A").faults, "hold_identity is missing"))
    d = copy.deepcopy(doc)
    d["runs"]["A"]["series"].pop("n_R@cell_0")
    check(1, "a reference missing a series is refused, named", faults_have(w.read_ref(d, "A").faults, "n_R@cell_0"))

    e = w.entry("A", "A", "0.5")
    check(1, "a well-formed entry has no C0 fault", not w.c0("A", "A", "0.5", e).faults,
          w.c0("A", "A", "0.5", e).faults[:3])
    x = copy.deepcopy(e)
    x["inputs"]["places"]["cell_0"]["volume_pL"] *= 1.0 + 1e-11
    check(1, "an echo off by 1e-11 relative is refused, named",
          faults_have(w.c0("A", "A", "0.5", x).faults, "volume_pL"))
    x = copy.deepcopy(e)
    x["inputs"]["chains"]["tx_a"]["stages"] = 8.0
    check(1, "an integer echoed as a real at an integer-typed key is refused, named",
          faults_have(w.c0("A", "A", "0.5", x).faults, "integer-typed key"))
    x = copy.deepcopy(e)
    x["t"] = x["t"][:-1]
    x["series"] = {k: v[:-1] for k, v in x["series"].items()}
    check(1, "a missing output is refused, named", faults_have(w.c0("A", "A", "0.5", x).faults, "output grid"))
    x = copy.deepcopy(e)
    x["series"].pop("n_R@cell_0")
    check(1, "a missing readout is refused, named", faults_have(w.c0("A", "A", "0.5", x).faults, "n_R@cell_0"))
    t = synth.synth_table(w.fam["A"])
    t["runs"].pop("A unlabelled")
    _, fo = w.folder({"A": t})
    check(1, "a missing run is missing, named", ("A unlabelled", "2.0") in fo.missing)
    tw = w.entry("A", "A unlabelled", "0.5")
    check(1, "an unlabelled twin without labels is not refused", not w.c0("A", "A unlabelled", "0.5", tw).faults)
    for bad in (b'{"a": NaN}', b'{"a": Infinity}', b'{"a": 1e400}'):
        try:
            load_bytes(bad)
            ok = False
        except StrictJSONError as exc:
            ok = "non-finite" in exc.fault
        check(1, f"a non-finite value ({bad.decode()}) is refused, named", ok)
    try:
        load_bytes(b'{"a": 1, "a": 2}')
        ok = False
    except StrictJSONError as exc:
        ok = "duplicate key 'a'" in exc.fault
    check(1, "a duplicate key is refused by name", ok)
    for mut, text in ((lambda s: s.pop("jax"), "source lacks jax"),
                      (lambda s: s.__setitem__("blas_threads", "1"), "blas_threads is not a JSON integer"),
                      (lambda s: s.__setitem__("checkout_dirty", True), "checkout_dirty is true")):
        x = copy.deepcopy(e)
        mut(x["source"])
        check(1, f"source: {text}, refused", faults_have(w.c0("A", "A", "0.5", x).faults, text))
    t = synth.synth_table(w.fam["C"])
    _, fo = w.folder({"C": t}, sums="0" * 64 + "  table_C.json\n")
    ents = [v for (r_, k), v in fo.entries.items()]
    check(1, "a table whose hash departs from SHA256SUMS is refused for it, its entries still read",
          "C" in fo.hash_refused and all(x.hash_refused and not x.faults for x in ents))
    _, fo = w.folder({"C": t}, sums=None)
    check(1, "an absent SHA256SUMS refuses its tables the same way", "C" in fo.hash_refused and
          any("absent" in n for n in fo.notes))
    raw = synth.dumps(t)
    _, fo = w.folder({"C": raw}, refused_hashes=[hashlib.sha256(raw).hexdigest()])
    check(1, "a format sample's table is refused, named", faults_have(list(fo.file_faults.values()), "format sample"))
    t = synth.synth_table(w.fam["C"])
    t["runs"]["C bogus"] = {"0.5": w.entry("C", "C", "0.5")}
    t["runs"]["Pc3"] = {"0.5": w.entry("C", "C", "0.5")}
    _, fo = w.folder({"C": t})
    check(1, "an unregistered run name is refused and caps its family", ("C", "C bogus") in fo.unregistered
          and "C" in fo.capped_families)
    check(1, "an entry under a judge plant's name is ignored and recorded, not refused",
          ("C", "Pc3") in fo.ignored and ("Pc3", "0.5") not in fo.entries)


# ---------------------------------------------------------------------- 2. C1, 3. C2, 4. C3
def test_c1_c2_c3(w):
    check(2, "C1: +0.0 written -0.0 fails", cr.c1([-0.0], [True]) == [0])
    check(2, "C1: one unit in the last place fails", cr.c1([5e-324], [True]) == [0])
    check(2, "C1: +0.0 passes", cr.c1([0.0], [True]) == [])
    kappa, S, s_y = 4, 2400.0, 1.0
    for label, d1, d2 in (("the finer pair", 7e-10, 0.0), ("the coarser pair", 0.0, 56e-10)):
        y4, y2, y1 = np.array([d1 + d2]), np.array([d1]), np.array([0.0])
        o = cr.c2_readout(y4, y2, y1, np.array([0.0]), 0.0, 3, kappa, S, s_y)
        tau = o["tau"]
        at = cr.c2_readout(y4, y2, y1, np.array([tau]), 0.0, 3, kappa, S, s_y)
        over = cr.c2_readout(y4, y2, y1, np.array([1.01 * tau]), 0.0, 3, kappa, S, s_y)
        check(3, f"C2: an entry at tau passes and at 1.01 tau fails, est from {label}",
              at["c2_pass"] and not over["c2_pass"] and abs(o["est"] - 1e-10) < 1e-24, (o["est"], tau))
    e_round = 1e-12
    p = 3
    for q, want in ((p - 0.6, "inconclusive"), (3.6, "inconclusive"), (p - 0.4, "pass"), (3.4, "pass")):
        d1 = 1e-6
        d2 = d1 * 2.0 ** q
        res = RunResult("X", "X", ())
        out = {"c2_pass": True, "max_diff": 0.0, "tau": 1.0}
        out.update(cr.c3(d1, d2, p, e_round))
        _c2_verdict(res, "n_R@cell_0", out, "judged")
        check(4, f"C3: an order of {q:g} is {want}", res.outcome() == want, (res.outcome(), out["q"]))
    out = cr.c3(10 * e_round, 1e-6, p, e_round)
    check(4, "C3: a difference at 10 e_round leaves the order unresolved and reported",
          out["resolved"] is False and out["q"] is not None)
    for name in ("F@pol", "int_S@tx"):
        res = RunResult("X", "X", ())
        out = {"c2_pass": True, "max_diff": 0.0, "tau": 1.0}
        out.update(cr.c3(1e-6, 1e-6 * 2 ** 3.6, p, e_round))
        _c2_verdict(res, name, out, "reported")
        check(4, f"C3: an order of 3.6 in {name} is reported, and the run stays conclusive", res.outcome() == "pass")
        res = RunResult("X", "X", ())
        out = {"c2_pass": False, "max_diff": 2.0, "tau": 1.0}
        out.update(cr.c3(1e-6, 1e-6 * 2 ** 3.0, p, e_round))
        _c2_verdict(res, name, out, "reported")
        check(4, f"C3: {name}'s C2 is still judged (a failing entry with its order in the window fails)",
              res.outcome() == "fail")
        res = RunResult("X", "X", ())
        out = {"c2_pass": False, "max_diff": 2.0, "tau": 1.0}
        out.update(cr.c3(1e-6, 1e-6 * 2 ** 3.6, p, e_round))
        _c2_verdict(res, name, out, "reported")
        check(4, f"C3: a failing C2 entry of {name} with an order of 3.6 fails the run (amendment 1, item 7)",
              res.outcome() == "fail")
    res = RunResult("X", "X", ())
    out = {"c2_pass": False, "entries": [{"ts": 600.0, "tau": 1.0, "diff": 2.0, "g": 0.0, "pass": False}]}
    out.update(cr.c3(1e-6, 1e-6 * 2 ** 3.6, p, e_round))
    _c2_verdict(res, "route2/tx/g0/win/durable@cell_0", out, "reported")
    check(4, "C3: a failing route-2 entry fails the run, its order reported (amendment 1, item 7)",
          res.outcome() == "fail")
    from model import make_series
    check(4, "the reported orders: a heat at p = 2, G_minus_G0 and G's event terms at 3, the stage complexes "
             "and transit at 3 (amendment 1, item 12)",
          make_series("H_tx@tx", "heat").p == 2 and make_series("G_minus_G0", "G").p == 3
          and make_series("G_out", "G_event").p == 3 and make_series("C@tx/1", "complex").p == 3
          and make_series("W@tx", "transit").p == 3)


# ---------------------------------------------------------------------- 5. the retry
def test_retry(w):
    def rr(outcome):
        r = RunResult("A", "A", ())
        if outcome == "fail":
            r.fail("C2", "n_R@cell_0", "x")
        elif outcome == "inconclusive":
            r.inconclusive.append(("n_R@cell_0", 4.0))
        return r
    for second in ("pass", "fail", "inconclusive"):
        m = J.merge_retry(rr("inconclusive"), rr(second))
        verb = {"pass": "passes", "fail": "fails", "inconclusive": "stays inconclusive"}[second]
        check(5, f"the retry: an inconclusive run that {verb} at the retry is {second}", m.outcome() == second)
    first = RunResult("A", "A reordered", ())
    first.fail("E3", "label_R@cell_0/pool0", "x")
    check(5, "the retry: the first triple's equalities stay judged, a fail among them standing",
          J.merge_retry(first, rr("pass")).outcome() == "fail")


# ---------------------------------------------------------------------- 6. survival
def test_survival(w):
    o, _ = cr.ratio_entry(None, 0.9, 1e-9, 1.0, False, False)
    check(6, "survival: an undefined ratio at an active cohort fails", o == "fail")
    for v in (0.0, float("nan"), float("inf")):
        o, _ = cr.ratio_entry(v, None, 1e-9, 1.0, True, True)
        check(6, f"survival: a ratio of {v} where the count at t2 is constant fails", o == "fail")
    o, _ = cr.ratio_entry(None, None, 1e-9, 1.0, True, True)
    check(6, "survival: an undefined ratio where the count at t2 is constant passes", o == "pass")
    o, _ = cr.ratio_entry(0.0, 0.0, 1e-9, 1.0, False, True)
    check(6, "survival: +0.0 where only the count at ts is constant passes", o == "pass")
    for v in (-0.0, 5e-324, 0.5):
        o, _ = cr.ratio_entry(v, 0.0, 1e-9, 1.0, False, True)
        check(6, f"survival: a ratio of {v!r} where only the count at ts is constant fails", o == "fail")
    tol = cr.ratio_tolerance(1e-9, 0.0, 2.0)
    check(6, "survival: the ratio's tolerance stays finite at a zero count at ts", math.isfinite(tol) and tol > 0)
    check(6, "survival: the judge's ratio is undefined where the count at t2 is +0.0",
          cr.survival_ratio(0.0, 0.0) is None and cr.survival_ratio(2.0, 1.0) == 0.5)


# ---------------------------------------------------------------------- 7. route 2
def _counter_series(fam, cohort, run, dA):
    """Series for route 2 on one place: A with increments dA, its row's amounts constant 1.0."""
    n = fam.n_out
    rel = fam.release_of[cohort["chain"]]
    s = {}
    A = np.concatenate([[0.0], np.cumsum(dA)])
    s[f"int_Q@{rel}/{cohort['fate']}"] = A
    for q in cohort["places"]:
        s[f"n_{cohort['row']}@{q}"] = np.ones(n)
    return s


def test_route2(w):
    D = w.fam["D"]
    c_s = next(c for c in D.cohorts if c["row"] == "R_s")
    dA = np.array([2.0 ** -(10 + (i % 3)) for i in range(D.n_out - 1)])
    s = _counter_series(D, c_s, "D", dA)
    f = cr.route2_form(D, c_s, s, "D")
    i1, i2 = D.index_of[D.windows[c_s["window"]]["from_s"]], D.index_of[D.windows[c_s["window"]]["to_s"]]
    want = float(np.sum(dA[i1:i2]))
    check(7, "route 2: at K = 0 it is the window's release sum", all(abs(f[t]["total"] - want) <= 1e-15 * want
                                                                     for t in c_s["ts_s"]))
    c_r = next(c for c in D.cohorts if c["row"] == "R")
    s = _counter_series(D, c_r, "D", dA)
    f = cr.route2_form(D, c_r, s, "D")
    K = sum(r["k"] for r in D.base_routes.values() if r["row"] == "R")
    ok = True
    for ts in c_r["ts_s"]:
        x = 0.0
        for i in range(i1, i2):
            h = D.times[i + 1] - D.times[i]
            x += dA[i] * math.exp(-K * (ts - D.times[i + 1])) * (1 - math.exp(-K * h)) / (K * h)
        ok = ok and abs(f[ts]["cell_0"] - x) <= 1e-12 * x
    check(7, "route 2: at one place without export it equals the known-rate form", ok)
    s0 = _counter_series(D, c_r, "D", np.zeros(D.n_out - 1))
    f0 = cr.route2_form(D, c_r, s0, "D")
    check(7, "route 2: a zero cohort (increments all 0) is +0.0 by rule",
          all(cr.bits(f0[t][q]) == 0 for t in f0 for q in f0[t]))
    s1 = copy.deepcopy(s)
    odd = i1 + 1
    s1[f"n_R@cell_0"] = s1["n_R@cell_0"].copy()
    s1["int_Q@rel/durable"] = s1["int_Q@rel/durable"].copy()
    s1["int_Q@rel/durable"][odd] += 2.0 ** -12
    fine0, fine1 = cr.route2_form(D, c_r, s, "D"), cr.route2_form(D, c_r, s1, "D")
    co0, co1 = cr.route2_form(D, c_r, s, "D", stride=2), cr.route2_form(D, c_r, s1, "D", stride=2)
    check(7, "route 2: the coarse grid keeps every even-index output and drops the odd",
          all(co0[t] == co1[t] for t in co0) and any(fine0[t] != fine1[t] for t in fine0))
    A = w.fam["A"]
    c_a = next(c for c in A.cohorts if c["name"] == "tx_a/g0/w1/short_lived")
    te = A.te("cell_0")
    sa = {}
    rel = A.release_of[c_a["chain"]]
    dAa = np.array([2.0 ** -11] * (A.n_out - 1))
    sa[f"int_Q@{rel}/short_lived/g0"] = np.concatenate([[0.0], np.cumsum(dAa)])
    sa["n_R_s@cell_0"] = np.ones(A.n_out)
    c2 = dict(c_a)
    c2["ts_s"] = [te, A.times[-1]]
    fa = cr.route2_form(A, c2, sa, "A")
    check(7, "route 2: a readout at ts = t_e reads the state before the removal",
          fa[te]["cell_0"] > 0.0 and cr.bits(fa[A.times[-1]]["cell_0"]) == 0)
    e_round = cr.route2_e_round(4, 2400.0, 21, 1.0)
    tau = cr.route2_tau(2.0 ** -30, 2.0 ** -31, 0.0, e_round)
    check(7, "route 2: an entry at its tau passes and at 1.01 tau fails",
          abs(0.0 - tau) <= tau and not abs(0.0 - 1.01 * tau) <= tau)
    narrow = copy.deepcopy(w.inv)
    b = narrow["families"]["D"]
    b["windows"]["win"] = {"from_s": D.times[8], "to_s": D.times[9]}
    Dn = Family("D", narrow)
    cn = next(c for c in Dn.cohorts if c["row"] == "R")
    try:
        cr.route2_grid_error(Dn, cn, _counter_series(Dn, cn, "D", dA), "D")
        ok = False
    except cr.InsufficientResolution:
        ok = True
    check(7, "route 2: a window with no output to drop is refused for insufficient resolution", ok)


# ---------------------------------------------------------------------- 8. C4
def static_series(fam, run):
    """A world at rest: every counter 0, every row and hold at its start; every identity holds exactly."""
    s = {}
    n = fam.n_out
    for name, x in fam.table_series(run, labelled=True).items():
        s[name] = np.zeros(n)
    for q in fam.places:
        for row in fam.rows_at[q]:
            s[f"n_{row}@{q}"] = np.full(n, fam.block["starts"][q][row]["fmol"])
    for ch, v in fam.chains.items():
        H0 = v["release"]["initial_copies"] * fam.copy_fmol
        s[f"H@{v['release']['id']}"] = np.full(n, H0)
        E = H0 if v["release"]["machine"] == "held" else 0.0
        s[f"E@{ch}"] = np.full(n, E)
        M = fam.pools[v["pool"]]["machines_copies"] * fam.copy_fmol
        s[f"F@{v['pool']}"] = np.full(n, M - E)
    for row in fam.labelled_rows:
        for q in fam.places:
            if f"label_{row}@{q}/pool0" in s:
                s[f"label_{row}@{q}/pool0"] = s[f"n_{row}@{q}"].copy()
    return s


def _ident(fam, run, s, consts, name, steps=None):
    t = list(fam.times)
    steps = fam.horizon / 0.5 if steps is None else steps
    for r in identities.identities(fam, run, s, t, steps, consts, labelled=True):
        if r.name == name:
            return r
    raise KeyError(name)


def test_c4(w):
    C = w.fam["C"]
    k = w.consts["C"]
    base = static_series(C, "C")
    names = ["membership_sum R@cell_0", "hold rel", "fate_row R@cell_0", "node R@space_0", "summed_loss R@cell_0",
             "per_producer tx/g0", "machines pol", "residues tx", "moieties phosphorus", "export_parts exp"]
    every = [r for r in identities.identities(C, "C", base, list(C.times), C.horizon / 0.5, k, labelled=True)]
    check(8, "C4: a world at rest satisfies every identity exactly",
          all(r.ok for r in every if not r.held), [r.name for r in every if not r.ok])
    perturb = {"membership_sum R@cell_0": "label_R@cell_0/pool0", "hold rel": "int_Q@rel/durable",
               "fate_row R@cell_0": "n_R@cell_0", "node R@space_0": "n_R@space_0",
               "summed_loss R@cell_0": "int_D_row@R@cell_0", "per_producer tx/g0": "H@rel",
               "machines pol": "F@pol", "residues tx": "W@tx", "moieties phosphorus": "n_Pi@cell_0",
               "export_parts exp": "int_E@exp"}
    i = 7
    for name in names:
        b = _ident(C, "C", base, k, name).rows[i][2]
        out = {}
        for factor in (2.0, 0.5):
            s = {x: v.copy() for x, v in base.items()}
            s[perturb[name]][i] += factor * b
            r = _ident(C, "C", s, k, name)
            out[factor] = r.rows[i][3]
            counts = r.counts
        if name == "export_parts exp":
            check(8, "C4: the export's parts identity is recorded at twice its bound and fails nothing (R09)",
                  out[2.0] is False and counts is False)
        else:
            check(8, f"C4: {name} at twice its bound fails, at half passes", out[2.0] is False and out[0.5] is True,
                  (b, out))
    A = w.fam["A"]
    ka = w.consts["A"]
    s = static_series(A, "A")
    te_i = A.index_of[A.te("cell_0")]
    X = 3.0e-8
    s["replaced_removed_R@cell_0"][te_i + 1:] = X
    s["removed_R@cell_0/pool0"][te_i + 1:] = X
    i = te_i + 3
    b = _ident(A, "A", s, ka, "removal_records_sum R@cell_0").rows[i][2]
    res = {}
    for factor in (2.0, 0.5):
        s2 = {x: v.copy() for x, v in s.items()}
        s2["removed_R@cell_0/pool0"][i] += factor * b
        res[factor] = _ident(A, "A", s2, ka, "removal_records_sum R@cell_0").rows[i][3]
    check(8, "C4: the removal records' sum at twice its bound fails, at half passes",
          res[2.0] is False and res[0.5] is True, (b, res))


# ---------------------------------------------------------------------- 9. E1 to E4
def _entry_obj(w, f, run, key, raw=None):
    raw = raw if raw is not None else w.entry(f, run, key)
    return check_entry(w.fam[f], run, key, raw)


def test_equalities(w):
    A = w.fam["A"]
    a = _entry_obj(w, "A", "A", "0.5")
    tw_raw = w.entry("A", "A unlabelled", "0.5")
    tw_raw["series"]["n_K@bath_0"][3] = float(np.nextafter(tw_raw["series"]["n_K@bath_0"][3], 1e300))
    tw = _entry_obj(w, "A", "A unlabelled", "0.5", tw_raw)
    res = RunResult("A", "A unlabelled", ())
    _equal_series(res, "E1", "0.5", tw, a, A.physical(A.table_series("A unlabelled", labelled=False)), lambda t: True)
    check(9, "E1: one unit in the last place in a named physical series fails (an unpublished row included)",
          res.outcome() == "fail" and res.fails[0][1] == "n_K@bath_0")
    keys = ("2.0", "1.0", "0.5")

    def e1_with(run_checks, twin_checks):
        runs_ = {}
        for r_, ch in (("A", run_checks), ("A unlabelled", twin_checks)):
            for k_ in keys:
                raw_ = w.entry("A", r_, k_)
                raw_["checks"] = copy.deepcopy(ch)
                runs_[(r_, k_)] = _entry_obj(w, "A", r_, k_, raw_)
        return evaluate_support(A, "A unlabelled", {k_: runs_[("A unlabelled", k_)] for k_ in keys},
                                {k_: runs_[("A", k_)] for k_ in keys}, None, w.consts["A"])
    full = {"x2": {"cap": 0.002, "rows": [1.0, 2.0]}, "labels": {"share_sum": 1.0}, "n": 3}
    twin = {"x2": {"cap": 0.002, "rows": [1.0, 2.0]}, "n": 3}
    e1 = [x for x in e1_with(full, twin).fails if x[0] == "E1"]
    check(9, "E1: a twin whose checks lack a path its run holds passes (amendment 1, item 2)", not e1, e1[:2])
    off = copy.deepcopy(twin)
    off["x2"]["rows"][1] = float(np.nextafter(2.0, 3.0))
    e1 = [x for x in e1_with(full, off).fails if x[0] == "E1" and x[1] == "checks"]
    check(9, "E1: a list element one unit off at a shared path fails (amendment 1, item 2)", bool(e1))
    off = copy.deepcopy(twin)
    off["n"] = 3.0
    e1 = [x for x in e1_with(full, off).fails if x[0] == "E1" and x[1] == "checks"]
    check(9, "E1: a leaf of another JSON type at a shared path fails", bool(e1))
    ar = _entry_obj(w, "A", "A reordered", "0.5")
    raw = w.entry("A", "A reordered", "0.5")
    raw["checks"] = {"x": 2.0}
    raw["definition"] = {"order": "reversed"}
    ar2 = _entry_obj(w, "A", "A reordered", "0.5", raw)
    from evaluate import _flag_other_keys
    res = RunResult("A", "A reordered", ())
    _flag_other_keys(res, "E3", "0.5", ar2, a, compare_checks=False)
    check(9, "E3: a checks difference and a recorded-only key's difference are flagged and fail nothing",
          res.outcome() == "pass" and any("checks" in f_ for f_ in res.flags) and any("definition" in f_
                                                                                     for f_ in res.flags))
    lab = "label_R@cell_0/cell_0-g0-tx_a"
    i = 9
    S_h = A.horizon / 0.5
    rho = w.consts["A"]["kappa_R"] * EPS * S_h * float(np.max(np.abs(a.series["n_R@cell_0"])))
    for factor, want in ((1.0, "pass"), (2.0, "fail")):
        araw = w.entry("A", "A", "0.5")
        araw["series"][lab][i] = 0.0
        rraw = w.entry("A", "A reordered", "0.5")
        rraw["series"][lab][i] = factor * rho
        aa, rr = _entry_obj(w, "A", "A", "0.5", araw), _entry_obj(w, "A", "A reordered", "0.5", rraw)
        res = RunResult("A", "A reordered", ())
        labs = {lab: A.table_series("A")[lab]}

        def tol(name):
            return w.consts["A"]["kappa_R"] * EPS * S_h * float(np.max(np.abs(aa.series["n_R@cell_0"])))
        _equal_series(res, "E3", "0.5", rr, aa, labs, lambda t: True, tol=tol)
        check(9, f"E3: a label at {factor:g} rho_R {'passes' if want == 'pass' else 'fails'}", res.outcome() == want)
    D = w.fam["D"]
    d = _entry_obj(w, "D", "D", "0.5")
    raw = w.entry("D", "D rate0", "0.5")
    raw["checks"] = {"x": 3.0}
    d0 = _entry_obj(w, "D", "D rate0", "0.5", raw)
    res = RunResult("D", "D rate0", ())
    _equal_series(res, "E4", "0.5", d0, d, D.table_series("D"), lambda t: True)
    _flag_other_keys(res, "E4", "0.5", d0, d, compare_checks=False)
    check(9, "E4: D rate0 equal to D in every series of D passes, its checks difference flagged only",
          res.outcome() == "pass" and any("checks" in f_ for f_ in res.flags))
    raw = w.entry("D", "D rate0", "0.5")
    raw["series"]["label_R_s@cell_0/pool0"][4] = float(np.nextafter(raw["series"]["label_R_s@cell_0/pool0"][4], 2.0))
    d1 = _entry_obj(w, "D", "D rate0", "0.5", raw)
    res = RunResult("D", "D rate0", ())
    _equal_series(res, "E4", "0.5", d1, d, D.table_series("D"), lambda t: True)
    check(9, "E4: one unit in the last place in a label fails", res.outcome() == "fail")
    restart = {k: _entry_obj(w, "A", "A restart", k) for k in ("part 1", "part 2")}
    sres = evaluate_support(A, "A restart", restart, {"0.5": a}, None, w.consts["A"])
    check(9, "E2: equal series and equal checks pass", not [x for x in sres.fails if x[0] == "E2"],
          [x for x in sres.fails if x[0] == "E2"][:2])
    raw = w.entry("A", "A restart", "part 2")
    raw["checks"] = dict(raw["checks"], extra=0.0)
    r2 = dict(restart, **{"part 2": _entry_obj(w, "A", "A restart", "part 2", raw)})
    sres = evaluate_support(A, "A restart", r2, {"0.5": a}, None, w.consts["A"])
    check(9, "E2: a resumed run whose checks hold a path that A's lack fails (amendment 1, item 2)",
          any(x[0] == "E2" and x[1] == "checks" for x in sres.fails))
    raw = w.entry("A", "A restart", "part 2")
    raw["series"]["label_R@space_0/pool0"][2] = float(np.nextafter(raw["series"]["label_R@space_0/pool0"][2], 2.0))
    restart["part 2"] = _entry_obj(w, "A", "A restart", "part 2", raw)
    sres = evaluate_support(A, "A restart", restart, {"0.5": a}, None, w.consts["A"])
    check(9, "E2: one unit in the last place in part 2's labels fails",
          any(x[0] == "E2" and x[1] == "label_R@space_0/pool0" for x in sres.fails))


# ---------------------------------------------------------------------- 10. refusals
def _ref(w, f):
    return w.read_ref(w.ref_doc(f), f)


def rest_entries(w, f, run, world, mut=None, keys=("2.0", "1.0", "0.5")):
    """C0-read entries of `run` at its rungs, carrying the at-rest world's series; `mut(key, raw)` edits one."""
    fam = w.fam[f]
    out = {}
    for key in keys:
        raw = synth.entry_with(fam, run, key, world)
        if mut:
            raw = mut(key, raw) or raw
        out[key] = check_entry(fam, run, key, raw)
    return out


def rest_reference(w, f, world, extra=None):
    from reference import reference_runs
    fam = w.fam[f]
    values = {}
    for r in reference_runs(fam):
        v = dict((extra or {}).get(r, world))
        for name in fam.table_series(r, labelled=True):
            v.setdefault(name, np.zeros(fam.n_out))   # a run's own series at rest, such as D rate0's idle route
        values[r] = v
    doc = synth.mirror_reference(w.fam[f], w.inv_bytes, values)
    return w.read_ref(doc, f)


def test_refusals(w):
    """Items 10 and 13 on a fixture at rest that satisfies every identity, its reference the engine's mirror."""
    C = w.fam["C"]
    k = w.consts["C"]
    world = synth.rest_world(C, "C", share=0.25)
    res4 = identities.identities(C, "C", world, list(C.times), C.horizon / 0.5, k, labelled=True)
    check(10, "the fixture at rest satisfies every identity", all(r.ok for r in res4 if not r.held and r.counts),
          [r.name for r in res4 if not r.ok and r.counts])
    ref = rest_reference(w, "C", world)
    check(10, "the fixture's mirror reference passes C0", not ref.faults, ref.faults[:3])
    res = evaluate_judged(C, "C", rest_entries(w, "C", "C", world), ref, k)
    check(10, "a run whose every entry holds passes, its verdict final", res.outcome() == "pass" and
          res.final() == "pass", res.summary()["fails"][:3])
    h, g = res.readouts.get("H_tx@tx", {}), res.readouts.get("G_minus_G0", {})
    check(4, "a heat's reported tolerance and order are formed at p = 2, G_minus_G0's at 3 (amendment 1, item 12)",
          h.get("p") == 2 and "tau" in h and "q" in h and g.get("p") == 3 and "tau" in g, (h.get("p"), g.get("p")))
    twin = synth.rest_world(C, "C unlabelled")
    sres = evaluate_support(C, "C unlabelled", rest_entries(w, "C", "C unlabelled", twin),
                            rest_entries(w, "C", "C", world), ref, k)
    check(10, "its unlabelled twin equal in every physical series passes E1 and its own C4 and C1",
          sres.outcome() == "pass", sres.summary()["fails"][:3])

    def bump(key, raw):
        if key in ("2.0", "1.0"):
            i = 20
            d = 1e-9 * (17.0 if key == "2.0" else 1.0)
            raw["series"]["n_Z@cell_0"][i] += d
            raw["series"]["n_Zp@cell_0"][i] -= d
    res = evaluate_judged(C, "C", rest_entries(w, "C", "C", world, bump), ref, k)
    check(10, "a readout whose order is resolved outside its window leaves the run inconclusive",
          res.outcome() == "inconclusive" and any(r[0] == "n_Z@cell_0" for r in res.inconclusive), res.summary())
    e = rest_entries(w, "C", "C", world)
    e.pop("1.0")
    check(10, "refusals: a run with a missing rung and no failing entry is refused",
          evaluate_judged(C, "C", e, ref, k).outcome() == "refused")

    def bad_source(key, raw):
        if key == "2.0":
            raw["source"].pop("jax")

    def c1_fail(key, raw):
        bad_source(key, raw)
        if key == "0.5":
            raw["series"]["int_Q@tx"][0] = 1e-30
    res = evaluate_judged(C, "C", rest_entries(w, "C", "C", world, bad_source), ref, k)
    check(10, "refusals: a rung refused by C0 refuses the run", res.outcome() == "refused", res.summary()["refusals"])
    res = evaluate_judged(C, "C", rest_entries(w, "C", "C", world, c1_fail), ref, k)
    check(10, "refusals: a failing entry beside a refused rung fails the run",
          res.outcome() == "fail" and any(x[0] == "C1" for x in res.fails))
    for kind, want in (("check", "fail"), ("domain", "refused"), ("harness", "refused"), ("definition", "refused")):
        def stop(key, raw, kind=kind):
            if key == "1.0":
                raw["status"] = "refused"
                raw["refusal"] = {"kind": kind, "message": "invented", "time_s": None if kind == "definition" else 60.0}
                raw["t"], raw["series"], raw["checks"] = [], {}, None
                if kind == "definition":   # a refusal at parse, in reading 4's forms (reading 5)
                    raw.update({"inputs": None, "definition": {"declared": "as submitted"}, "execution": None,
                                "events": [], "restart": None, "energy_check": None})
        ents = rest_entries(w, "C", "C", world, stop)
        res = evaluate_judged(C, "C", ents, ref, k)
        label = ("refusals: an honest run stopped by an engine check fails by its record" if kind == "check" else
                 f"refusals: a {kind} refusal, its entry with no rows, forms nothing and refuses the run")
        check(10, label, res.outcome() == want and not ents["1.0"].faults, res.summary()["refusals"])

    def rows_kept(key, raw):
        if key == "1.0":
            raw["status"] = "refused"
            raw["refusal"] = {"kind": "domain", "message": "invented", "time_s": 60.0}
            raw["t"] = raw["t"][:3]
            raw["series"] = {n: v[:3] for n, v in raw["series"].items()}
    ents = rest_entries(w, "C", "C", world, rows_kept)
    check(10, "refusals: a refused entry holding rows departs from the contract, a C0 fault (amendment 1, item 9)",
          faults_have(ents["1.0"].faults, "a refused entry with rows"))

    for label, mut in (("an energy_check departing", lambda raw: raw.__setitem__("energy_check", None)),
                       ("one execution leaf departing",
                        lambda raw: raw["execution"].__setitem__("max_steps", raw["execution"]["max_steps"] + 1))):
        def dep(key, raw, mut=mut):
            if key == "0.5":
                mut(raw)

        def dep_fail(key, raw, mut=mut):
            dep(key, raw)
            if key == "0.5":
                raw["series"]["int_Q@tx"][0] = 1e-30
        ex = synth.execution_keys(C)
        e1 = {key: check_entry(C, "C", key, synth.entry_with(C, "C", key, world) if key != "0.5" else
                               (lambda r_: (dep(key, r_), r_)[1])(synth.entry_with(C, "C", key, world)),
                               exec_keys=ex) for key in ("2.0", "1.0", "0.5")}
        e2 = {key: check_entry(C, "C", key, (lambda r_: (dep_fail(key, r_), r_)[1])(
            synth.entry_with(C, "C", key, world)), exec_keys=ex) for key in ("2.0", "1.0", "0.5")}
        r1, r2 = evaluate_judged(C, "C", e1, ref, k), evaluate_judged(C, "C", e2, ref, k)
        check(10, f"refusals: an honest run with {label} is refused, its readouts judged (amendment 1, items 1, 13)",
              r1.outcome() == "refused" and any("departing" in c for _, c in r1.refusals), r1.summary()["refusals"])
        check(10, f"refusals: {label}, a fail among its readouts stands", r2.outcome() == "fail" and
              any(x[0] == "C1" for x in r2.fails))
    check(10, "refusals: a refused support run leaves its control inconclusive",
          J.verdict_of(["pass", "refused"], ["caught"]) == "inconclusive")
    # The EXECUTION-KEYS note (amendment 1, item 1)
    d = os.path.join(w.tmp, "exec_notes")
    os.makedirs(d, exist_ok=True)
    fams = {f: (w.fam[f].horizon, w.fam[f].n_out) for f in "ACD"}
    note = synth.execution_note(w.fam)
    with open(os.path.join(d, "EXECUTION-KEYS-2026-11-29.json"), "w") as h_:
        json.dump(note, h_)
    nt = notes.read_execution_keys(d, fams)
    check(10, "the EXECUTION-KEYS note reads, each family's keys and W", not nt.refused and
          nt.keys_for("C") == synth.execution_keys(C), nt.faults)
    bad_note = dict(note, kind="cells.other@1")
    cases = (("a missing note", None), ("a malformed note", '{"kind": "cells.fr38_v3.execution_keys@1", "kind": 1}'),
             ("a note of another kind", json.dumps(bad_note)))
    species = {f: set(w.fam[f].block["species"]) for f in "ACD"}
    schema = []
    v = copy.deepcopy(note)
    del v["families"]["C"]["execution"]["jit"]
    schema.append(("a family's execution lacking one of E1's fourteen keys", json.dumps(v), "lacks jit"))
    v = copy.deepcopy(note)
    v["families"]["D"]["execution"]["max_steps"] = float(v["families"]["D"]["execution"]["max_steps"])
    schema.append(("an integer key written as a real", json.dumps(v), "max_steps is not a JSON integer"))
    v = copy.deepcopy(note)
    v["families"]["A"]["execution"]["dt"] = 0.5
    schema.append(("dt left in the execution block", json.dumps(v), "holds dt"))
    v = copy.deepcopy(note)
    v["families"]["D"]["execution"]["material_balance_atol_fmol"]["Q"] = 1e-16
    schema.append(("an atol for an undeclared species", json.dumps(v), "names Q"))
    text = json.dumps(note)
    schema.append(("a duplicate key", text.replace('"backend": "invented",', '"backend": "invented", "backend": "x",', 1),
                   "duplicate key 'backend' at families/A/execution/backend"))
    for label, text_, want in schema:
        dd = os.path.join(w.tmp, f"exec_schema_{len(label)}")
        os.makedirs(dd, exist_ok=True)
        with open(os.path.join(dd, "EXECUTION-KEYS-2026-11-29.json"), "w") as h_:
            h_.write(text_)
        nt = notes.read_execution_keys(dd, fams, species)
        check(10, f"the EXECUTION-KEYS note: {label} refuses it, named (E1's keys and types)",
              nt.refused and faults_have(nt.faults, want), nt.faults[:2])
    nt = notes.read_execution_keys(d, fams, species)
    check(10, "the EXECUTION-KEYS note: an invented note in E1's form reads with no flag",
          not nt.refused and not nt.flags, (nt.faults, nt.flags))
    v = copy.deepcopy(note)
    v["families"]["C"]["execution"]["max_steps"] -= 1
    v["families"]["C"]["W"] = 2 ** 40
    dd = os.path.join(w.tmp, "exec_flags")
    os.makedirs(dd, exist_ok=True)
    with open(os.path.join(dd, "EXECUTION-KEYS-2026-11-29.json"), "w") as h_:
        json.dump(v, h_)
    nt = notes.read_execution_keys(dd, fams, species)
    check(10, "the EXECUTION-KEYS note: max_steps short of the retry and max_trace_bytes short of R06's estimate "
              "are flagged, never refused", not nt.refused and len(nt.flags) == 2
          and any("max_steps" in x for x in nt.flags) and any("max_trace_bytes" in x for x in nt.flags), nt.flags)
    # In both modes the confirmations are formed on the registered inputs.json (the rehearsal's finding)
    spec_r = os.path.join(w.tmp, "exec_registered_spec")
    refs_i = os.path.join(w.tmp, "exec_invented_refs")
    os.makedirs(spec_r, exist_ok=True)
    os.makedirs(refs_i, exist_ok=True)
    with open(os.path.join(spec_r, "inputs.json"), "wb") as h_:
        h_.write(w.reg_bytes)
    for note_name in ("FORMAT-SAMPLE-SHA256SUMS-2026-11-29", "FORMAT-SAMPLE-REGENERATED-SHA256SUMS-2026-11-29"):
        with open(os.path.join(spec_r, note_name), "w") as h_:   # both, so the registered judgement reads on
            h_.write(f"{'a' * 64}  README.md\n")
    with open(os.path.join(refs_i, "invented_inputs.json"), "wb") as h_:
        h_.write(w.inv_bytes)
    reg_fams = {f: Family(f, w.reg) for f in "ACD"}
    with open(os.path.join(spec_r, "EXECUTION-KEYS-2026-11-29.json"), "w") as h_:
        json.dump(synth.execution_note(reg_fams), h_)
    for invented in (True, False):
        rec = J.judge(spec_r, refs_i if invented else spec_r, os.path.join(w.tmp, "no-tables"), invented=invented)
        check(10, f"the EXECUTION-KEYS note's confirmations are formed on the registered inputs "
                  f"({'the rehearsal, invented mode' if invented else 'registered mode'}): a note right for the "
                  f"registered horizons raises no flag", rec.get("execution_keys", {}).get("flags") == [],
              rec.get("execution_keys"))
    for label, text in cases:
        dd = os.path.join(w.tmp, f"exec_{label.replace(' ', '_')}")
        os.makedirs(dd, exist_ok=True)
        if text is not None:
            with open(os.path.join(dd, "EXECUTION-KEYS-2026-11-29.json"), "w") as h_:
                h_.write(text)
        nt = notes.read_execution_keys(dd, fams)
        check(10, f"refusals: {label} leaves no comparison and FR-38 v3 at best inconclusive (amendment 1, item 1)",
              nt.refused and J.aggregate(["pass", "pass", "pass"], cap=nt.refused) == "inconclusive", nt.faults)
    check(10, "refusals: a refused support run leaves its control inconclusive",
          J.verdict_of(["pass", "refused"], ["caught"]) == "inconclusive")
    ents = rest_entries(w, "C", "C", world)
    for e_ in ents.values():
        e_.hash_refused = True
    res = evaluate_judged(C, "C", ents, ref, k)
    ents2 = rest_entries(w, "C", "C", world, lambda key, raw: raw["series"]["int_Q@tx"].__setitem__(0, 1e-30)
                         if key == "0.5" else None)
    for e_ in ents2.values():
        e_.hash_refused = True
    res2 = evaluate_judged(C, "C", ents2, ref, k)
    check(13, "a table refused for its SHA256SUMS keeps its entries judged and caps the verdict",
          res.outcome() == "refused" and res2.outcome() == "fail" and any(x[0] == "C1" for x in res2.fails),
          (res.outcome(), res2.outcome()))


def test_c4_events(w):
    """Item 8 across the event: a world at rest with one replacement, transit removed into rem_W."""
    A = w.fam["A"]
    k = w.consts["A"]
    world = synth.rest_world(A, "A", transit=1e-9)
    t = list(A.times)
    steps = A.horizon / 0.5
    every = identities.identities(A, "A", world, t, steps, k, labelled=True)
    check(8, "C4: a world at rest with one event satisfies every identity across it",
          all(r.ok for r in every if r.counts and not r.held), [r.name for r in every if r.counts and not r.ok])
    te_i = A.index_of[A.te("cell_0")]
    cases = [("per_producer tx_a/g0", "rem_H@rel_a", te_i + 2, "its dead founder"),
             ("per_producer tx_a/g1", "H@rel_a", te_i + 2, "its newcomer"),
             ("per_producer tx_a/g0", "H@rel_a", te_i - 1, "its living founder"),
             ("fate_row R@cell_0", "n_R@cell_0", te_i + 2, "with supplied less removed"),
             ("moieties phosphorus", "n_Pi@cell_1", te_i + 2, "with the event's terms"),
             ("hold rel_a", "int_Q@rel_a/durable", te_i + 2, "with rem_H"),
             ("residues tx_a", "W@tx_a", te_i + 2, "with rem_W")]
    for name, series, i, what in cases:
        b = _ident(A, "A", world, k, name).rows[[r[0] for r in _ident(A, "A", world, k, name).rows].index(i)][2]
        out = {}
        for factor in (2.0, 0.5):
            s2 = {x: v.copy() for x, v in world.items()}
            s2[series][i] += factor * b
            r = _ident(A, "A", s2, k, name)
            out[factor] = dict((row[0], row[3]) for row in r.rows)[i]
        check(8, f"C4: {name}, {what}, at twice its bound fails, at half passes",
              out[2.0] is False and out[0.5] is True, (b, out))
    # The restart's parts (amendment 1, items 11 and 13): S is the horizon over h at both, and part 2's
    # identities read their t = 0 terms and g0's n_f(t_e) from part 1's rows
    a_h = check_entry(A, "A", "0.5", synth.entry_with(A, "A", "0.5", world))
    parts = {p_: check_entry(A, "A restart", p_, synth.entry_with(A, "A restart", p_, world)) for p_ in J.PARTS}
    res = evaluate_support(A, "A restart", parts, {"0.5": a_h}, None, k)
    cp = A.block["restart"]["checkpoint_s"]
    p1 = {r.name: r for r in res.c4.get("part 1", [])}
    p2 = {r.name: r for r in res.c4.get("part 2", [])}
    ref_all = {r.name: r for r in identities.identities(A, "A", world, t, steps, k, labelled=True)}
    i_cp = A.index_of[cp]
    ok = bool(p1) and bool(p2)
    for name in ("hold rel_a", "per_producer tx_a/g0", "moieties phosphorus", "fate_row R@cell_0"):
        last1 = [row for row in p1[name].rows if row[0] == len(parts["part 1"].t) - 1]
        first2 = [row for row in p2[name].rows if row[0] == i_cp]
        want = [row for row in ref_all[name].rows if row[0] == i_cp][0]
        ok = ok and last1 and first2 and last1[0][2] == want[2] and first2[0][2] == want[2] and \
            last1[0][3] and first2[0][3]
    check(8, "C4 on the restart: at part 1's last output and part 2's first, S the horizon over h at both, part 2 "
             "reading part 1's t = 0 rows", ok and res.outcome() == "pass", res.summary()["fails"][:3])


def test_retry_read(w):
    """Item 5: the retry's folder read through C0 with the runs it re-makes, and judged at its three steps."""
    A = w.fam["A"]
    runs = ["A", "A reordered", "A unlabelled", "A restart"]
    t = synth.synth_table(A, runs=runs, retry=True)
    d, fo = w.folder({"A": t})
    fo = read_table_folder(d, w.inv, families=("A",), retry=True, expected_runs={"A": runs})
    keys_ok = all((r, k_) in fo.entries for r in runs[:3] for k_ in J.RETRY_KEYS) and \
        all(("A restart", p_) in fo.entries for p_ in J.PARTS)
    clean = all(not e.faults for e in fo.entries.values())
    steps = {e.raw["step_s"] for (r, k_), e in fo.entries.items() if r == "A restart"}
    check(5, "the retry: its folder reads through C0, every re-made run at 1, 0.5 and 0.25 s, the restart's parts "
             "at 0.25 s", keys_ok and clean and steps == {0.25} and not fo.missing,
          ([e.faults[:2] for e in fo.entries.values() if e.faults][:2], steps, sorted(fo.missing)[:3]))
    ref = _ref(w, "A")
    res = J.evaluate_family(A, fo, ref, w.consts["A"], keys=J.RETRY_KEYS, only=set(runs))
    check(5, "the retry: each re-made run is judged on the retry's steps",
          sorted(res) == sorted(runs) and all(r.keys == (J.PARTS if n == "A restart" else J.RETRY_KEYS)
                                              for n, r in res.items()), {n: r.keys for n, r in res.items()})


# ---------------------------------------------------------------------- 11, 14, 15. plants
def _plant_env(w, f, tweak=None):
    first = w.first(f, tweak)
    ref = _ref(w, f)
    results = J.evaluate_family(w.fam[f], first, ref, w.consts[f])
    return first, ref, results


def _swap(first, w, f, run, key, raw):
    first.entries[(run, key)] = _entry_obj(w, f, run, key, raw)


def _drop_held(first):
    for e in first.entries.values():
        e.held = []
    return first


def test_plants(w):
    A = w.fam["A"]
    f = "A"
    first, ref, results = _plant_env(w, f)
    _drop_held(first)
    k = w.consts[f]
    # Pa1, a world-data plant, caught where a g1 label departs at an honest-passing entry
    lab = "label_R@cell_0/cell_0-g1-tx_a"
    i = A.times.index(1080.0)
    raw = w.entry(f, "Pa1", "0.5")
    raw["series"][lab][i] = 1.5
    _swap(first, w, f, "Pa1", "0.5", raw)
    _drop_held(first)
    pr = plants.score("Pa1", A, first, ref, k, results)
    check(11, "plants: a C2 catch at an honest-passing entry, within the planted distance, catches",
          pr.outcome == "caught", pr.summary())
    raw2 = copy.deepcopy(raw)
    raw2["energy_check"] = {"id": "cells.execution.step_doubled_energy@1", "cap": 0.002, "other": {}}
    _swap(first, w, f, "Pa1", "0.5", raw2)
    check(11, "plants: a plant run with an energy check is unscorable",
          plants.score("Pa1", A, first, ref, k, results).outcome == "unscorable")
    raw2 = copy.deepcopy(raw)
    raw2["inputs"]["places"]["cell_1"]["volume_pL"] = 0.5
    _swap(first, w, f, "Pa1", "0.5", raw2)
    check(11, "plants: a definition differing beyond its change is unscorable",
          plants.score("Pa1", A, first, ref, k, results).outcome == "unscorable")
    raw2 = copy.deepcopy(raw)
    raw2["status"], raw2["refusal"] = "refused", {"kind": "domain", "message": "x", "time_s": 60.0}
    raw2["t"] = raw2["t"][:2]
    raw2["series"] = {n: v[:2] for n, v in raw2["series"].items()}
    _swap(first, w, f, "Pa1", "0.5", raw2)
    check(11, "plants: a refused plant run is unscorable",
          plants.score("Pa1", A, first, ref, k, results).outcome == "unscorable")
    _swap(first, w, f, "Pa1", "0.5", raw)
    _drop_held(first)
    hres = copy.copy(results)
    refused = RunResult("A", "A", ())
    refused.refusals.append(("2.0", "missing"))
    hres["A"] = refused
    check(11, "plants: a plant whose honest run is refused is unscorable",
          plants.score("Pa1", A, first, ref, k, hres).outcome == "unscorable")
    raw3 = w.entry(f, "Pa3", "0.5")
    raw3["series"]["n_M@cell_1"][5] = 0.75
    _swap(first, w, f, "Pa3", "0.5", raw3)
    pr = plants.score("Pa3", A, first, ref, k, results)
    check(11, "plants: a failed negative control is unscorable", pr.outcome == "unscorable" and
          "negative control" in pr.cause, pr.cause)
    small = copy.deepcopy(ref)
    for key in list(small.plants):
        if key[0] == "Pa1":
            small.plants[key] = dict(small.plants[key], planted=1e-30, honest=0.0)
    pr = plants.score("Pa1", A, first, small, k, results)
    check(11, "plants: a planted distance below the honest tolerance, with an honest-passing entry, is not caught",
          pr.outcome == "not caught" and pr.honest_passing > 0, pr.summary())
    raw4 = w.entry(f, "Pa1", "0.5")
    _swap(first, w, f, "Pa1", "0.5", raw4)
    _drop_held(first)
    worse = copy.deepcopy(ref)
    worse.runs["A"]["series"][lab]["value"] = worse.runs["A"]["series"][lab]["value"].copy()
    worse.runs["A"]["series"][lab]["value"][i] = 9.0
    pr = plants.score("Pa1", A, first, worse, k, results)
    check(11, "plants: a plant identical to its honest run is not caught, also where the honest entry is over "
              "tau_h (R01)", pr.outcome == "not caught", pr.summary())
    big = copy.deepcopy(results)
    for name, ro in big["A"].readouts.items():
        if "tau" in ro:
            ro["tau"] = 10.0
    _swap(first, w, f, "Pa1", "0.5", raw)
    _drop_held(first)
    check(11, "plants: a plant is scored with the tolerance it is given, the first triple's at h",
          plants.score("Pa1", A, first, ref, k, results).outcome == "caught"
          and plants.score("Pa1", A, first, ref, k, big).outcome == "not caught")
    # Pa2's E3 catch
    S_h = A.horizon / 0.5
    a_h = first.entries[("A", "0.5")]
    for factor, want in ((2.0, "caught"), (0.5, "not caught")):
        raw5 = w.entry(f, "Pa2", "0.5")
        rho = k["kappa_R"] * EPS * S_h * float(np.max(np.abs(a_h.series["n_R@cell_1"])))
        raw5["series"]["label_R@cell_1/cell_1-g0-tx_b"][i] = 1.0 + factor * rho
        _swap(first, w, f, "Pa2", "0.5", raw5)
        _drop_held(first)
        pr = plants.score("Pa2", A, first, ref, k, results)
        check(11, f"plants: Pa2's E3 catch {'fires on one label beyond' if want == 'caught' else 'stays silent within'}"
                  f" rho_R", pr.outcome == want, pr.summary())
    # Pa5
    p1, p2 = w.entry(f, "Pa5", "part 1"), w.entry(f, "Pa5", "part 2")
    p2["checks"] = {"x": 9.0}
    _swap(first, w, f, "Pa5", "part 1", p1)
    _swap(first, w, f, "Pa5", "part 2", p2)
    _drop_held(first)
    check(11, "plants: Pa5 with equal series and differing checks is not caught",
          plants.score("Pa5", A, first, ref, k, results).outcome == "not caught")
    p1b = copy.deepcopy(p1)
    p1b["series"]["n_R@cell_0"][3] = 1.25
    _swap(first, w, f, "Pa5", "part 1", p1b)
    _drop_held(first)
    check(11, "plants: Pa5 whose part 1 departs is unscorable",
          plants.score("Pa5", A, first, ref, k, results).outcome == "unscorable")
    p2b = copy.deepcopy(p2)
    p2b["series"]["n_R@space_0"][3] = 1.25
    _swap(first, w, f, "Pa5", "part 1", p1)
    _swap(first, w, f, "Pa5", "part 2", p2b)
    _drop_held(first)
    check(11, "plants: Pa5 whose part 2 departs from A is caught by E2",
          plants.score("Pa5", A, first, ref, k, results).outcome == "caught")
    # Pd2: a C0-named missing series
    D = w.fam["D"]
    fd, rd, resd = _plant_env(w, "D")
    pr = plants.score("Pd2", D, fd, rd, w.consts["D"], resd)
    check(11, "plants: a C0-named missing series catches Pd2", pr.outcome == "caught", pr.summary())
    # 14 and 15: N01 and its boundary
    n01 = copy.deepcopy(ref)
    for name in pd.named_readouts(A, "Pa1", "A"):
        s = n01.runs["A"]["series"][name]
        s["value"] = np.where(np.asarray([c == "stepped" for c in s["class"]]), 7.0, s["value"])
    _swap(first, w, f, "Pa1", "0.5", raw)
    _drop_held(first)
    pr = plants.score("Pa1", A, first, n01, k, results)
    check(14, "plants: a plant whose every named readout is honest-inconclusive at h is unscorable (N01)",
          pr.outcome == "unscorable" and "N01" in (pr.cause or ""), pr.summary())
    small = copy.deepcopy(n01)
    for key in list(small.plants):
        if key[0] == "Pa1":
            small.plants[key] = dict(small.plants[key], planted=1e-30, honest=0.0)
    pr = plants.score("Pa1", A, first, small, k, results)
    check(15, "plants: no honest-passing entry and an honest tau_h above the planted distance is unscorable "
              "(N01 governs FR-47's rule)", pr.outcome == "unscorable", pr.summary())
    one = copy.deepcopy(n01)
    s = one.runs["A"]["series"][lab]
    s["value"] = s["value"].copy()
    j = A.times.index(1200.0)
    s["value"][j] = 1.0
    raw6 = w.entry(f, "Pa1", "0.5")
    raw6["series"][lab][i] = 3.0
    _swap(first, w, f, "Pa1", "0.5", raw6)
    _drop_held(first)
    pr = plants.score("Pa1", A, first, one, k, results)
    check(15, "plants: exactly one honest-passing entry, not caught there, is not caught, whatever happens at the "
              "honest-inconclusive entries", pr.outcome == "not caught" and pr.honest_passing == 1, pr.summary())
    check(15, "plants: a must-catch plant not caught fails its control",
          J.verdict_of(["pass"] * 4, ["caught", "caught", "not caught", "caught", "caught"]) == "fail")
    # Amendment 1, item 8: catches at stepped entries only, and the plant entries' layout
    const_lab = "label_R@cell_0/cell_0-g0-tx_a-w2"
    raw7 = w.entry(f, "Pa1", "0.5")
    raw7["series"][const_lab][i] = 5.0
    _swap(first, w, f, "Pa1", "0.5", raw7)
    _drop_held(first)
    pr = plants.score("Pa1", A, first, ref, k, results)
    check(11, "plants: a C2-named plant that departs only at constant entries is not caught (amendment 1, item 8)",
          pr.outcome == "not caught", pr.summary())
    from reference import planted_distance
    e_nse = ref.plants.get(("Pa1", const_lab))
    check(11, "plants: a no-stepped-entry quantity has no planted distance, and so catches nothing",
          e_nse is not None and e_nse["distance_over"] == "no stepped entry" and
          planted_distance(ref, "Pa1", const_lab) is None, e_nse)
    doc = w.ref_doc("D")
    pe = next(x for x in doc["plants"] if x["plant"] == "Pd1" and x["quantity"] == "int_D@deg_R_s")
    ok0 = pe["scale"] == 0.0 and pe["relative_distance"] is None and not w.read_ref(doc, "D").faults
    pe["scale"] = 1.0
    bad = faults_have(w.read_ref(doc, "D").faults, "null relative_distance")
    check(11, "plants: a null relative_distance is accepted with a stated scale of 0.0, and refused with any other",
          ok0 and bad, pe)
    # Amendment 1, item 1: a plant whose execution departs is unscorable
    raw8 = w.entry(f, "Pa1", "0.5")
    raw8["execution"]["max_trace_bytes"] += 1
    first.entries[("Pa1", "0.5")] = check_entry(A, "Pa1", "0.5", raw8, exec_keys=synth.execution_keys(A))
    pr = plants.score("Pa1", A, first, ref, k, results)
    check(10, "plants: a plant whose execution departs is unscorable (amendment 1, item 1)",
          pr.outcome == "unscorable" and "beyond its change" in (pr.cause or ""), pr.summary())
    test_pd4(w)


def test_pd4(w):
    """Amendment 1, item 3: Pd4's C4 catch, either check catching, and N01 per check."""
    D = w.fam["D"]
    k = w.consts["D"]
    world = synth.rest_world(D, "D", share=0.25)
    T = np.asarray(D.times)
    ka, kb = 2.0 ** -40, 3.0 * 2.0 ** -40
    world["int_D@deg_R_a"] = ka * T
    world["int_D@deg_R_b"] = kb * T
    world["int_D_row@R@cell_0"] = world["int_D@deg_R_a"] + world["int_D@deg_R_b"]
    first = TableFolder("x")
    for key in ("2.0", "1.0", "0.5"):
        first.entries[("D", key)] = check_entry(D, "D", key, synth.entry_with(D, "D", key, world))
    ref = rest_reference(w, "D", world)
    results = {"D": evaluate_judged(D, "D", {key: first.entries[("D", key)] for key in ("2.0", "1.0", "0.5")},
                                    ref, k)}
    small = copy.deepcopy(ref)
    small.plants[("Pd4", pd.PD4_SERIES)] = dict(small.plants[("Pd4", pd.PD4_SERIES)], planted=1e-300, honest=0.0)
    pr = plants.score("Pd4", D, first, small, k, results)
    check(11, "plants: a Pd4 that C4 alone catches is caught (either check catches, amendment 1, item 3)",
          pr.outcome == "caught" and all(c[0].startswith("C4") for c in pr.catches), pr.summary())
    inc = copy.deepcopy(small)
    sr = inc.runs["D"]["series"][pd.PD4_SERIES]
    sr["value"] = np.where(np.asarray([c == "stepped" for c in sr["class"]]), 1.0, sr["value"])
    pr = plants.score("Pd4", D, first, inc, k, results)
    check(11, "plants: a Pd4 whose C2 entries are all honest-inconclusive is scored on C4 (N01 per check)",
          pr.outcome == "caught" and pr.honest_passing > 0, pr.summary())
    bad = {kk: v.copy() for kk, v in world.items()}
    bad["int_D_row@R@cell_0"] = bad["int_D@deg_R_a"].copy()   # the honest identity fails at every output t > 0
    f2 = TableFolder("x")
    for key in ("2.0", "1.0", "0.5"):
        f2.entries[("D", key)] = check_entry(D, "D", key, synth.entry_with(D, "D", key, bad))
    pr = plants.score("Pd4", D, f2, small, k, results)
    check(11, "plants: a C4 departure at an output where the honest identity fails does not catch",
          not any(c[0].startswith("C4") for c in pr.catches) and pr.outcome != "caught", pr.summary())


# ---------------------------------------------------------------------- 12. verdicts
def test_verdicts(w):
    check(12, "verdicts: every run passing and every plant caught passes a control",
          J.verdict_of(["pass", "pass"], ["caught"]) == "pass")
    check(12, "verdicts: a failing run fails a control", J.verdict_of(["fail", "pass"], ["caught"]) == "fail")
    check(12, "verdicts: an unscorable plant leaves a control inconclusive, never failed",
          J.verdict_of(["pass"], ["unscorable"]) == "inconclusive")
    check(12, "verdicts: an inconclusive run leaves a control inconclusive",
          J.verdict_of(["inconclusive"], ["caught"]) == "inconclusive")
    D = w.fam["D"]
    caught = {p: "caught" for p in ("Pd1", "Pd2", "Pd3", "Pd4", "Pd5", "Pd6")}
    runs = {n: RunResult("D", n, ()) for n in ("D", "D rate0", "D unlabelled")}
    v = J.control_verdict(D, "d", runs, caught)
    check(12, "verdicts: (d) passes when its three sub-controls pass", v["verdict"] == "pass")
    for readout, sub in (("n_R_s@cell_0", "zero loss"), ("int_D@deg_R_b", "two loss routes"),
                         ("H@rel", "constant stock")):
        runs = {n: RunResult("D", n, ()) for n in ("D", "D rate0", "D unlabelled")}
        runs["D"].fail("C2", readout, "x")
        v = J.control_verdict(D, "d", runs, caught)
        verdicts = {k_: s["verdict"] for k_, s in v["sub_controls"].items()}
        others = [x for k_, x in verdicts.items() if k_ != sub]
        check(12, f"verdicts: a fail in {readout} fails the {sub} sub-control and (d)",
              verdicts[sub] == "fail" and v["verdict"] == "fail" and all(x == "pass" for x in others), verdicts)
    runs = {n: RunResult("D", n, ()) for n in ("D", "D rate0", "D unlabelled")}
    runs["D"].fail("C2", "n_N@cell_0", "x")
    v = J.control_verdict(D, "d", runs, caught)
    check(12, "verdicts: a fail in an entry of family D outside the three lists fails all three",
          all(s["verdict"] == "fail" for s in v["sub_controls"].values()))
    p = dict(caught, Pd6="unscorable")
    runs = {n: RunResult("D", n, ()) for n in ("D", "D rate0", "D unlabelled")}
    v = J.control_verdict(D, "d", runs, p)
    check(12, "verdicts: an unscorable Pd6 leaves the stock sub-control and (d) inconclusive",
          v["sub_controls"]["constant stock"]["verdict"] == "inconclusive" and v["verdict"] == "inconclusive")
    check(12, "verdicts: FR-38 v3 passes when (a), (c) and (d) pass", J.aggregate(["pass", "pass", "pass"]) == "pass")
    check(12, "verdicts: FR-38 v3 fails when one control fails", J.aggregate(["pass", "fail", "inconclusive"]) == "fail")
    check(12, "verdicts: FR-38 v3 is otherwise inconclusive", J.aggregate(["pass", "inconclusive", "pass"]) ==
          "inconclusive")
    check(12, "verdicts: a refused constants note caps FR-38 v3 at inconclusive",
          J.aggregate(["pass", "pass", "pass"], cap=True) == "inconclusive")


# ---------------------------------------------------------------------- 13. the audit's second round
def test_round2(w):
    A, C, D = w.fam["A"], w.fam["C"], w.fam["D"]
    e = w.entry("A", "A", "0.5")
    for label, mut in (("a second event", lambda x: x["events"].append(dict(x["events"][0], generation=2))),
                       ("a moved time", lambda x: x["events"][0].__setitem__("time_s", x["events"][0]["time_s"] + 2.0)),
                       ("none in family A", lambda x: x.__setitem__("events", []))):
        x = copy.deepcopy(e)
        mut(x)
        check(13, f"C0 refuses an entry whose events hold {label}", faults_have(w.c0("A", "A", "0.5", x).faults,
                                                                                "event"))
    x = w.entry("C", "C", "0.5")
    x["events"] = [{"kind": "replacement", "time_s": 60.0, "slot": "cell_0", "template": "T", "generation": 1}]
    check(13, "C0 refuses any event elsewhere", faults_have(w.c0("C", "C", "0.5", x).faults, "event"))
    x = copy.deepcopy(e)
    x["series"]["n_R@cell_0"][4] = 1
    check(13, "a series value written as a JSON integer is a format fault",
          faults_have(w.c0("A", "A", "0.5", x).faults, "n_R@cell_0"))
    v = load_bytes(b'{"x": -0.0}')["x"]
    check(13, "-0.0 written -0.0 reads back as -0.0", cr.bits(v) == cr.bits(-0.0) and math.copysign(1, v) < 0)
    d = w.ref_doc("C")
    d["inputs_sha256"] = "0" * 64
    check(13, "a reference whose inputs_sha256 departs is refused",
          faults_have(w.read_ref(d, "C").faults, "inputs_sha256"))
    for f, run, key in (("A", "A unlabelled", "0.5"), ("D", "D", "0.5"), ("D", "D rate0", "0.5"),
                        ("A", "A restart", "part 1"), ("D", "Pd1", "0.5")):
        ent = w.c0(f, run, key, w.entry(f, run, key))
        check(13, f"the designed echo of {run} {key} passes", not ent.faults, ent.faults[:3])
    ent = w.c0("A", "Pa1", "0.5", w.entry("A", "Pa1", "0.5"))
    check(13, "Pa1's designed echo passes, labels.schedules holding its schedule list (amendment 1, item 13)",
          not ent.faults and not ent.held, ent.faults[:2])
    x = w.entry("A", "Pa1", "0.5")
    sched = x["inputs"]["labels"]["schedules"]
    x["inputs"]["labels"]["schedules"] = {k_: {"species": "R", "source": k_, "schedule": v} for k_, v in sched.items()}
    check(13, "Pa1's labels.schedules in another shape is refused",
          faults_have(w.c0("A", "Pa1", "0.5", x).faults, "schedules"))
    x = w.entry("A", "A", "0.5")
    x["inputs"]["labels"] = None
    x["inputs"].pop("windows")
    check(13, "the twin's difference in a labelled run is refused", faults_have(w.c0("A", "A", "0.5", x).faults,
                                                                             "labels"))
    x = w.entry("D", "D rate0", "0.5")
    x["inputs"]["degradations"].pop("deg_R_s")
    check(13, "D rate0 without its route is refused", faults_have(w.c0("D", "D rate0", "0.5", x).faults, "deg_R_s"))
    x = w.entry("D", "D", "0.5")
    x["inputs"]["degradations"]["deg_R_s"] = copy.deepcopy(w.entry("D", "D rate0", "0.5")["inputs"]["degradations"]
                                                           ["deg_R_s"])
    ent = w.c0("D", "D", "0.5", x)
    check(13, "D with D rate0's route is refused: a key outside the echo (amendment 1, item 6)",
          faults_have(ent.faults, "deg_R_s: a key outside the echo"))
    x = w.entry("C", "C", "0.5")
    x["inputs"]["extra"] = 1.0
    check(13, "an extra key in inputs is refused (amendment 1, item 6)",
          faults_have(w.c0("C", "C", "0.5", x).faults, "inputs/extra"))
    x = w.entry("C", "C", "0.5")
    x["inputs"]["step_s"] = x["inputs"]["grid"]["step_s"]
    check(13, "step_s at the top of inputs is refused: it stands at inputs.grid.step_s (amendment 1, item 13)",
          faults_have(w.c0("C", "C", "0.5", x).faults, "inputs/step_s"))
    x = w.entry("A", "A", "0.5")
    check(13, "an integer events[].generation passes (amendment 1, item 6)",
          type(x["events"][0]["generation"]) is int and not w.c0("A", "A", "0.5", x).faults)
    x["events"][0]["generation"] = 1.0
    check(13, "a real events[].generation is a fault", faults_have(w.c0("A", "A", "0.5", x).faults, "generation"))
    x = w.entry("C", "C", "0.5")
    x["definition"] = {"stages": 8, "missing": None}
    x["execution"]["capacity"] = 64
    x["checks"] = {"steps": 2160, "cap": None}
    x["energy_check"]["other"] = {"rows": 3, "note": None}
    check(13, "integers and nulls inside the recorded objects pass (amendment 1, item 6)",
          not w.c0("C", "C", "0.5", x).faults, w.c0("C", "C", "0.5", x).faults[:2])
    x = w.entry("C", "C", "0.5")
    x["energy_check"]["cap"] = 0
    check(13, "an integer energy_check.cap is a fault", faults_have(w.c0("C", "C", "0.5", x).faults, "cap"))
    for bad in (None, [], "x"):
        x = w.entry("C", "C", "0.5")
        x["checks"] = bad
        ent = w.c0("C", "C", "0.5", x)
        ent_s = check_entry(C, "C", "0.5", x, structure_only=True)
        check(13, f"checks {bad!r} at a completed entry is a fault, in judgement and structure-only (amendment 1, "
                  f"item 2)", faults_have(ent.faults, "checks is not a JSON object")
              and faults_have(ent_s.faults, "checks is not a JSON object"))
    t2 = synth.synth_table(C)
    raw2 = synth.dumps(t2)
    hsh = hashlib.sha256(raw2).hexdigest()
    _, fo = w.folder({"C": raw2}, sums=f"{hsh}  table_C.json\n{hsh}  table_C.json\n")
    check(13, "a SHA256SUMS naming a table twice refuses that table, its entries still judged (amendment 1, "
              "item 14)", "C" in fo.hash_refused and fo.entries and all(e.hash_refused and not e.faults
                                                                       for e in fo.entries.values()))
    x = w.entry("A", "A", "0.5")
    x["inputs"]["grid"]["horizon_s"] = A.block["restart"]["checkpoint_s"]
    check(13, "the restart's part 1 horizon in A is refused", faults_have(w.c0("A", "A", "0.5", x).faults,
                                                                       "horizon_s"))
    x = w.entry("D", "D rate0", "0.5")
    x["inputs"]["degradations"]["deg_R_s"]["k_per_s"]["value"] = 2.0 ** -40
    check(13, "Pd1's change in D rate0 is refused (a declared zero compared exactly)",
          faults_have(w.c0("D", "D rate0", "0.5", x).faults, "declared zero"))
    x = w.entry("A", "A", "0.5")
    x["inputs"]["labels"]["declared"] = list(w.entry("A", "Pa1", "0.5")["inputs"]["labels"]["declared"])
    check(13, "Pa1's change in A is refused", faults_have(w.c0("A", "A", "0.5", x).faults, "declared"))
    x = w.entry("C", "C", "0.5")
    x["inputs"]["places"]["bath_0"]["volume_pL"] = 1
    check(13, "a real-typed echo key holding a JSON integer passes", not w.c0("C", "C", "0.5", x).faults)
    from evaluate import ref_series
    rd = _ref(w, "D")
    check(13, "D rate0's shared series map to the reference's D, and its route's two to its own",
          ref_series(rd, D, "D rate0", "n_R@cell_0") is rd.runs["D"]["series"]["n_R@cell_0"]
          and ref_series(rd, D, "D rate0", "int_D@deg_R_s") is rd.runs["D rate0"]["series"]["int_D@deg_R_s"])



# ---------------------------------------------------------------------- reading 4: an entry refused at parse
def parse_refused(w, f, run, key):
    """An entry refused at parse in reading 4's form."""
    raw = w.entry(f, run, key)
    raw["status"] = "refused"
    raw["refusal"] = {"kind": "definition", "message": "invented", "time_s": None}
    raw["t"], raw["series"] = [], {}
    raw.update({"inputs": None, "definition": {"declared": "as submitted"}, "execution": None, "events": [],
                "restart": None, "energy_check": None, "checks": None})
    return raw


def run_refused(w, f, run, key, kind, time_s):
    """An entry refused after parse (reading 5): the parsed forms, no rows, checks null."""
    raw = w.entry(f, run, key)
    raw["status"] = "refused"
    raw["refusal"] = {"kind": kind, "message": "invented", "time_s": time_s}
    raw["t"], raw["series"], raw["checks"] = [], {}, None
    return raw


def test_parse_refusal(w):
    A, C = w.fam["A"], w.fam["C"]
    ex = {f: synth.execution_keys(w.fam[f]) for f in "AC"}

    def c0(f, run, key, raw, structure_only=False):
        return check_entry(w.fam[f], run, key, raw, exec_keys=ex[f], structure_only=structure_only)

    for f, run, key in (("C", "C", "0.5"), ("A", "A", "0.5"), ("A", "A restart", "part 2"), ("A", "Pa3", "0.5")):
        raw = parse_refused(w, f, run, key)
        j, s_ = c0(f, run, key, raw), c0(f, run, key, raw, structure_only=True)
        check(13, f"reading 4: {run} {key} refused at parse in its form passes C0, in judgement and structure-only",
              not j.faults and not s_.faults and not j.departing, (j.faults[:2], s_.faults[:2], j.departing))
    cases = [
        ("inputs", "an echo of the registered block", lambda r: r.__setitem__("inputs", w.entry("C", "C", "0.5")["inputs"]),
         "inputs is not null at a refusal at parse"),
        ("definition", "null", lambda r: r.__setitem__("definition", None), "definition does not hold"),
        ("execution", "an object", lambda r: r.__setitem__("execution", synth.execution_keys(C)),
         "execution is not null at a refusal at parse"),
        ("energy_check", "an object", lambda r: r.__setitem__("energy_check", {"id": "x", "cap": 0.002, "other": {}}),
         "energy_check is not null at a refusal at parse"),
    ]
    for key_, label, mut, want in cases:
        raw = parse_refused(w, "C", "C", "0.5")
        mut(raw)
        check(13, f"reading 4: {key_} as {label} at a refusal at parse is a fault",
              faults_have(c0("C", "C", "0.5", raw).faults, want))
    raw = parse_refused(w, "A", "A", "0.5")
    raw["events"] = w.entry("A", "A", "0.5")["events"]
    check(13, "reading 4: events holding the registered event at a refusal at parse is a fault",
          faults_have(c0("A", "A", "0.5", raw).faults, "events is not []"))
    raw = parse_refused(w, "A", "A restart", "part 2")
    raw["restart"] = w.entry("A", "A restart", "part 2")["restart"]
    check(13, "reading 4: a part 2's restart object at a refusal at parse is a fault",
          faults_have(c0("A", "A restart", "part 2", raw).faults, "restart is not null at a refusal at parse"))
    # Only there: each form stays the fault it is elsewhere
    raw = w.entry("C", "C", "0.5")
    raw["inputs"] = None
    check(13, "reading 4, only there: inputs null at a completed entry is still a fault",
          faults_have(c0("C", "C", "0.5", raw).faults, "inputs is not an object"))
    raw = w.entry("A", "A", "0.5")
    raw["events"] = []
    check(13, "reading 4, only there: events [] at a completed family-A entry is still a fault",
          faults_have(c0("A", "A", "0.5", raw).faults, "events hold 0 events"))
    raw = w.entry("A", "A restart", "part 2")
    raw["restart"] = None
    check(13, "reading 4, only there: a completed part 2 with restart null is still a fault",
          faults_have(c0("A", "A restart", "part 2", raw).faults, "part 2 without"))
    raw = w.entry("C", "C", "0.5")
    raw["execution"] = None
    check(13, "reading 4, only there: execution null at a completed entry is still a fault",
          faults_have(c0("C", "C", "0.5", raw).faults, "execution is not an object"))
    raw = w.entry("C", "C", "0.5")
    raw["energy_check"] = None
    e = c0("C", "C", "0.5", raw)
    check(13, "reading 4, only there: energy_check null at a completed honest entry is still a departing execution",
          bool(e.departing) and not e.faults)
    raw = run_refused(w, "C", "C", "0.5", "domain", 60.0)
    raw["inputs"] = None
    e = c0("C", "C", "0.5", raw)
    check(13, "reading 4, only there: a refusal at run time takes the usual forms, so inputs null there is a fault",
          faults_have(e.faults, "inputs is not an object"))
    # Reading 5: the kind marks the stage, time_s goes by kind, and checks is null at a refused entry
    for kind, ts_, want in (("harness", None, "passes"), ("harness", 120.0, "passes"), ("domain", 120.0, "passes"),
                            ("check", 120.0, "passes")):
        raw = run_refused(w, "C", "C", "0.5", kind, ts_)
        j, s_ = c0("C", "C", "0.5", raw), c0("C", "C", "0.5", raw, structure_only=True)
        check(13, f"reading 5: a {kind} refusal with time_s {'null' if ts_ is None else 'real'} in the parsed forms "
                  f"{want}", not j.faults and not s_.faults, (j.faults[:2], s_.faults[:2]))
    raw = run_refused(w, "C", "C", "0.5", "harness", None)
    raw.update({"inputs": None, "execution": None, "energy_check": None})
    check(13, "reading 5: a harness refusal in the parse forms is a fault: it keeps the parsed forms",
          faults_have(c0("C", "C", "0.5", raw).faults, "inputs is not an object"))
    raw = parse_refused(w, "C", "C", "0.5")
    raw["refusal"]["time_s"] = 0.0
    check(13, "reading 5: kind definition with a real time_s is a fault",
          faults_have(c0("C", "C", "0.5", raw).faults, "not null at kind definition"))
    for kind in ("domain", "check"):
        raw = run_refused(w, "C", "C", "0.5", kind, None)
        check(13, f"reading 5: kind {kind} with time_s null is a fault",
              faults_have(c0("C", "C", "0.5", raw).faults, f"null at kind {kind}"))
    raw = run_refused(w, "C", "C", "0.5", "domain", 60.0)
    raw["checks"] = {"x": 1.0}
    check(13, "reading 5: checks an object at a refused entry is a fault",
          faults_have(c0("C", "C", "0.5", raw).faults, "checks is not null at a refused entry"))
    raw = parse_refused(w, "C", "C", "0.5")
    raw["checks"] = {}
    check(13, "reading 5: checks an object at a parse refusal is a fault too",
          faults_have(c0("C", "C", "0.5", raw).faults, "checks is not null at a refused entry"))
    # The run: refused by the engine's refusal, with no C0 fault and no departing execution beside it
    world = synth.rest_world(C, "C", share=0.25)
    ref = rest_reference(w, "C", world)
    ents = {}
    for key in ("2.0", "1.0", "0.5"):
        raw = synth.entry_with(C, "C", key, world) if key != "1.0" else parse_refused(w, "C", "C", "1.0")
        ents[key] = check_entry(C, "C", key, raw, exec_keys=ex["C"])
    res = evaluate_judged(C, "C", ents, ref, w.consts["C"])
    causes = [c for _, c in res.refusals]
    check(13, "reading 4: a run with a rung refused at parse is refused by the engine's refusal, not by C0, and no "
              "departing execution is counted beside it",
          res.outcome() == "refused" and causes == ["refused by the engine (definition)"], res.summary()["refusals"])


# ---------------------------------------------------------------------- 14. the audit's third round
def test_round3(w):
    C = w.fam["C"]
    k = w.consts["C"]
    s = static_series(C, "C")
    n = s["n_R@cell_0"][5]
    s["label_R@cell_0/pool0"][5] = n + 50 * EPS * n
    r = _ident(C, "C", s, k, "membership_sum R@cell_0")
    row = r.rows[5]
    rep = [x for x in r.reported if x[0] == 5][0]
    check(14, "a membership residual between the reported and the judged bounds is reported and fails nothing",
          bool(row[3]) and not bool(rep[3]), (row, rep))
    x = w.entry("C", "C", "0.5")
    x["series"]["label_R@bath_0/pool0"] = [0.0] * len(x["t"])
    ent = w.c0("C", "C", "0.5", x)
    check(14, "a label series written at a held bath is recorded only",
          not ent.faults and "label_R@bath_0/pool0" not in C.table_series("C"))
    t = synth.synth_table(C)
    t["runs"]["C extra"] = {"0.5": w.entry("C", "C", "0.5")}
    _, fo = w.folder({"C": t})
    v = J.control_verdict(C, "c", {"C": RunResult("C", "C", ())}, {p: "caught" for p in ("Pc1", "Pc2", "Pc3", "Pc4")},
                          capped="C" in fo.capped_families)
    check(14, "an unregistered run name caps its family at inconclusive (R08)", v["verdict"] == "inconclusive")


# ---------------------------------------------------------------------- the constants note and the sample notes
def test_notes(w):
    check(0, "the filed constants note reads, every value within its ceiling", not w.note.refused, w.note.faults)
    tmp = os.path.join(w.tmp, "notes")
    os.makedirs(tmp, exist_ok=True)
    good = json.load(open(w.note.path))
    for label, mut in (("a duplicate key", None), ("a value above its ceiling", "ceiling"), ("a wrong kind", "kind")):
        p = os.path.join(tmp, f"ENGINE-CONSTANTS-2026-11-29.json")
        if mut is None:
            text = json.dumps(good)[:-1] + ', "kind": "x"}'
        else:
            g = copy.deepcopy(good)
            if mut == "ceiling":
                g["values"]["kappa_A"] = 65
            else:
                g["kind"] = "x"
            text = json.dumps(g)
        open(p, "w").write(text)
        nt = notes.read_constants(tmp)
        want = {"a duplicate key": "duplicate key 'kind'", "a value above its ceiling": "the registration stops",
                "a wrong kind": "kind"}[label]
        check(0, f"the constants note: {label} refuses it, named", nt.refused and faults_have(nt.faults, want),
              nt.faults[:2])
    # A second note on one date takes -2; the latest is by date, then suffix
    order_dir = os.path.join(w.tmp, "notes_order")
    os.makedirs(order_dir, exist_ok=True)

    def file_note(name, kappa_l):
        g = copy.deepcopy(good)
        g["values"]["kappa_L"] = kappa_l
        with open(os.path.join(order_dir, name), "w") as h_:
            json.dump(g, h_)
    file_note("ENGINE-CONSTANTS-2026-11-30.json", 6)
    file_note("ENGINE-CONSTANTS-2026-11-30-2.json", 7)
    with open(os.path.join(order_dir, "ENGINE-CONSTANTS-2026-11-30-2.md"), "w") as h_:
        h_.write("not a note\n")
    nt = notes.read_constants(order_dir)
    check(0, "the constants note: a -2 note beats the bare date on the same date, and is the one read",
          os.path.basename(nt.path) == "ENGINE-CONSTANTS-2026-11-30-2.json" and not nt.refused
          and nt.values["kappa_L"] == 7, (nt.path, nt.faults))
    file_note("ENGINE-CONSTANTS-2026-12-01.json", 8)
    nt = notes.read_constants(order_dir)
    check(0, "the constants note: a later bare date beats an earlier date's -2",
          os.path.basename(nt.path) == "ENGINE-CONSTANTS-2026-12-01.json" and nt.values["kappa_L"] == 8,
          (nt.path, nt.faults))
    nt = notes.read_constants(os.path.join(w.tmp, "nowhere"))
    v = nt.for_family("A", 11)
    check(0, "a missing constants note forms every entry at the ceilings, p = 2 for the one-way counters",
          nt.refused and v["kappa_A"] == 64 and v["p_oneway"] == 2 and v["FLOOR_fmol"] == 1e-20)
    test_sample_notes(w)


def test_sample_notes(w):
    """The lead's ruling on Q8: the two notes, their form, the union refused, and the stop."""
    from table import NoteStop, pre_tag_note, sample_hashes, sample_notes
    spec = os.path.join(w.tmp, "spec_notes")
    os.makedirs(spec, exist_ok=True)
    with open(os.path.join(spec, "inputs.json"), "wb") as h:
        h.write(w.reg_bytes)
    ha, hb, hc = "a" * 64, "b" * 64, "c" * 64
    files = {"FORMAT-SAMPLE-SHA256SUMS-2026-11-29": f"{ha}  table/table_A.json\n",
             "FORMAT-SAMPLE-SHA256SUMS-2026-11-29-2": f"{hb}  table/table_A.json\n",
             "FORMAT-SAMPLE-REGENERATED-SHA256SUMS-2026-11-30": f"{hc}  table/table_A.json\n",
             "FORMAT-SAMPLE-SHA256SUMS-NOTES.md": "not a note\n"}
    for n, text in files.items():
        with open(os.path.join(spec, n), "w") as h:
            h.write(text)
    got = sample_notes(spec)
    check(0, "sample notes: both patterns are read, the -2 suffix among them, other files not",
          sorted(x[0] for x in got) == sorted(n for n in files if not n.endswith(".md")), [x[0] for x in got])
    check(0, "sample notes: the union of their hashes is refused in judgement", sample_hashes(spec) == [ha, hb, hc])
    check(0, "sample notes: the pre-tag note is the latest, -2 after the plain one",
          pre_tag_note(spec)[0] == "FORMAT-SAMPLE-SHA256SUMS-2026-11-29-2")
    for label, data, want in (("a malformed line", b"zz  table/table_A.json\n", "line 1 is malformed"),
                              ("a note that is not UTF-8", b"\xff\xfe\x00", "is not UTF-8"),
                              ("a path listed twice", f"{ha}  x\n{ha}  x\n".encode(), "names x twice")):
        bad = os.path.join(spec, "FORMAT-SAMPLE-REGENERATED-SHA256SUMS-2026-12-01")
        with open(bad, "wb") as h:
            h.write(data)
        try:
            sample_hashes(spec)
            ok = False
        except NoteStop as exc:
            ok = want in str(exc) and "FORMAT-SAMPLE-REGENERATED-SHA256SUMS-2026-12-01" in str(exc)
        rec = J.judge(spec, os.path.join(w.tmp, "no-refs"), os.path.join(w.tmp, "no-tables"))
        check(1, f"sample notes: {label} stops the judgement before any table is read, naming the file and line",
              ok and rec.get("verdict") == "stopped" and want in rec.get("stopped", ""), rec)
        os.remove(bad)
    # A table carrying a hash of the regenerated note is refused (amendment 1, item 5)
    t = synth.synth_table(w.fam["C"])
    raw = synth.dumps(t)
    hreg = hashlib.sha256(raw).hexdigest()
    with open(os.path.join(spec, "FORMAT-SAMPLE-REGENERATED-SHA256SUMS-2026-12-02"), "w") as h:
        h.write(f"{hreg}  table/table_C.json\n")
    _, fo = w.folder({"C": raw}, refused_hashes=sample_hashes(spec))
    check(1, "sample notes: a table whose sha256 is in the regenerated note is refused",
          hreg in sample_hashes(spec) and faults_have(list(fo.file_faults.values()), "format sample"))
    # A missing note stops the judgement (amendment 1, item 5)
    lonely = os.path.join(w.tmp, "spec_no_notes")
    os.makedirs(lonely, exist_ok=True)
    with open(os.path.join(lonely, "inputs.json"), "wb") as h:
        h.write(w.reg_bytes)
    rec = J.judge(lonely, os.path.join(w.tmp, "no-refs"), os.path.join(w.tmp, "no-tables"))
    check(1, "sample notes: a missing note stops the judgement, naming the note",
          rec.get("verdict") == "stopped" and "FORMAT-SAMPLE-SHA256SUMS-<date> is missing" in rec.get("stopped", ""),
          rec)
    with open(os.path.join(lonely, "FORMAT-SAMPLE-SHA256SUMS-2026-11-29"), "w") as h:
        h.write(f"{'d' * 64}  README.md\n")
    rec = J.judge(lonely, os.path.join(w.tmp, "no-refs"), os.path.join(w.tmp, "no-tables"))
    check(1, "sample notes: at the registered judgement a missing regenerated note stops it, naming the note",
          rec.get("verdict") == "stopped" and "REGENERATED" in rec.get("stopped", ""), rec)
    # The sample check: every file of the sample listed by its path under the sample's root
    sample = os.path.join(w.tmp, "sample")
    for folder, retry in (("table", False), ("table-retry", True)):
        d = os.path.join(sample, folder)
        os.makedirs(d, exist_ok=True)
        lines = []
        for f in "ACD":
            raw = synth.dumps(synth.synth_table(w.fam[f], runs=None if not retry else
                                                [n for n, r in w.fam[f].runs.items() if r["role"] != "plant"],
                                                retry=retry))
            with open(os.path.join(d, f"table_{f}.json"), "wb") as h:
                h.write(raw)
            lines.append(f"{hashlib.sha256(raw).hexdigest()}  table_{f}.json")
        with open(os.path.join(d, "SHA256SUMS"), "w") as h:
            h.write("\n".join(lines) + "\n")
    with open(os.path.join(sample, "README.md"), "w") as h:
        h.write("invented\n")
    for n in list(files):
        os.remove(os.path.join(spec, n))
    listing = []
    for root, _, fns in os.walk(sample):
        for fn in sorted(fns):
            rel = os.path.relpath(os.path.join(root, fn), sample).replace(os.sep, "/")
            with open(os.path.join(sample, rel), "rb") as h:
                listing.append(f"{hashlib.sha256(h.read()).hexdigest()}  {rel}")
    note = os.path.join(spec, "FORMAT-SAMPLE-SHA256SUMS-2026-11-29")
    with open(note, "w") as h:
        h.write("\n".join(sorted(listing, key=lambda x: x[66:])) + "\n")
    rep = J.sample_check(spec, sample)
    check(0, "the sample check: a sample whose every file is listed with its hash parses with no fault",
          rep.get("ok"), rep.get("faults", [])[:3])
    with open(os.path.join(sample, "extra.txt"), "w") as h:
        h.write("x\n")
    rep = J.sample_check(spec, sample)
    check(0, "the sample check: a file the note does not list is a fault, named",
          faults_have(rep.get("faults", []), "extra.txt is not listed"))
    os.remove(os.path.join(sample, "extra.txt"))
    with open(os.path.join(sample, "README.md"), "w") as h:
        h.write("changed\n")
    rep = J.sample_check(spec, sample)
    check(0, "the sample check: a departing hash is a fault, named", faults_have(rep.get("faults", []), "README.md"))


def main(argv=None):
    out_path = None
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--out"]:
        out_path = argv[1]
    with tempfile.TemporaryDirectory() as tmp:
        w = World(tmp)
        for test in (test_classifier, test_notes, test_c0, test_c1_c2_c3, test_retry, test_retry_read,
                     test_survival, test_route2, test_c4, test_c4_events, test_equalities, test_refusals, test_plants,
                     test_verdicts, test_round2, test_parse_refusal, test_round3):
            try:
                test(w)
            except Exception as exc:  # a crash is a failed self-test, named
                import traceback
                check(-1, f"{test.__name__} raised {type(exc).__name__}: {exc}", False, traceback.format_exc()[-800:])
    n_ok = sum(r["ok"] for r in RESULTS)
    held = [r for r in RESULTS if r["held"]]
    bad = [r for r in RESULTS if not r["ok"]]
    summary = {"checks": len(RESULTS), "passed": n_ok, "failed": len(bad), "held": len(held),
               "items": sorted({r["item"] for r in RESULTS}), "results": RESULTS}
    for r in RESULTS:
        flag = "ok  " if r["ok"] else "FAIL"
        h = f"  [held: {r['held']}]" if r["held"] else ""
        print(f"{flag} {r['item']:>2}  {r['name']}{h}" + ("" if r["ok"] else f"   -- {r['detail']}"))
    print(f"\n{n_ok} of {len(RESULTS)} checks as stated; {len(bad)} not; {len(held)} rest on an open question")
    if out_path:
        with open(out_path, "w") as h:
            json.dump(summary, h, indent=1, sort_keys=True)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
