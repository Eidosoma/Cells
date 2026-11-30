"""The judge's self-tests T1 to T18 (CRITERIA.md section 6.4), on fabricated sets only.

Each test builds a fabricated set (fabricate.py: the judge's own invented worlds, or the registered arm 6
inputs with a register block the judge forms from LAWS.md section 8), scores it with the code that scores
the registered tables, and checks the stated outcome: the rule fails, refuses or flags as CRITERIA.md says.
T0, first, is the base set: every honest entry passes and every plant is caught, so that each later test's
outcome is its own fault's.

    python -m judge.selftest [--tmp DIR] [--only T1,T2]

Exit status 0 when every test gives its stated outcome.
"""

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from decimal import Decimal
from fractions import Fraction

from . import criteria as C
from . import fabricate as F
from . import jsonio
from . import notes
from . import plants as P
from . import reference as REF
from . import tables as T
from .dec import D, U, ZERO, fdec, use_context
from .registry import Registry
from .verdict import Judgement, read_retry_owed, retry_owed_bytes


class Case:
    def __init__(self, name):
        self.name = name
        self.checks = []
        self.error = None

    def expect(self, desc, cond, got=None):
        self.checks.append((desc, bool(cond), got))
        return bool(cond)

    @property
    def ok(self):
        return self.error is None and bool(self.checks) and all(c[1] for c in self.checks)


# ---------------------------------------------------------------- building and scoring a set

def arm_tables(fab, entries, arm_of=None):
    """{arm: {name: entry}} -> the first tables' docs, one per arm."""
    by_arm = {}
    for name, e in entries.items():
        run = fab.reg.runs.get(name)
        if arm_of and name in arm_of:
            arm = arm_of[name]
        else:
            arm = run.arm if run is not None else fab.reg.worlds[e["world"]].arm
        by_arm.setdefault(arm, {})[name] = e
    return by_arm


def honest_entries(fab, skip=()):
    out = {}
    for name in fab.reg.order:
        run = fab.reg.runs[name]
        if name in skip:
            continue
        if run.role == "plant":
            out[name] = plant_entry(fab, run)
        else:
            out[name] = fab.entry(run)
    return out


def plant_entry(fab, run, mode="series"):
    """A plant run's entry. mode "series": completes with its named series planted (x 1.5 of the honest; P7:
    the pools follow 1.5 m while the angle keeps m)."""
    e = fab.entry(run)
    w = run.world
    if mode != "series":
        return e
    if w.arm == 4:
        outs = run.outputs()
        planted = {s: [] for s in w.series}
        for tf, _ in outs:
            hv = F.pool_series_at(w, tf, fab.perturbation(run))
            pv = F.pool_series_at(w, tf, Decimal("0.5") + fab.perturbation(run))
            for s in w.series:
                v = pv[s] if s in ("n_P", "n_N", "V_PN") else hv[s]
                planted[s].append(0.0 if w.entry_class(s, tf) == "E" else float(v))
        e["series"] = planted
        return e
    for s, vals in e["series"].items():
        e["series"][s] = [v * 1.5 for v in vals]
    if run.plant == "P3":
        # At a stall the angle is near zero: P3's slip turns it (the angle read from the ion transfer).
        e["series"]["theta"] = [v + 0.01 * t for v, t in zip(e["series"]["theta"], e["t"])]
    return e


def write_set(root, fab, entries, arm_of=None, retry_entries=None, sums=True, rehearsal=False, missing=None,
              doc_mut=None):
    if os.path.exists(root):
        shutil.rmtree(root)
    if rehearsal:
        F.write_table(os.path.join(root, "table-rehearsal"), "table_arm0.json", F.table_doc(entries, 0), sums=sums)
    else:
        for arm, ents in sorted(arm_tables(fab, entries, arm_of).items()):
            doc = F.table_doc(ents, arm, missing=(missing or {}).get(arm, ()))
            if doc_mut and arm in doc_mut:
                k, v = doc_mut[arm]
                doc[k] = v
            F.write_table(os.path.join(root, "table"), "table_arm%d.json" % arm, doc, sums=sums)
    if retry_entries:
        for arm, ents in sorted(arm_tables(fab, retry_entries).items()):
            F.write_table(os.path.join(root, "table-retry"), "table_arm%d.json" % arm, F.table_doc(ents, arm))
    return root


_C0_CACHE = {}


def c0_of(fab, path=None):
    key = (fab.root, path or fab.ref_path)
    if key not in _C0_CACHE:
        _C0_CACHE[key] = REF.run_c0(path or fab.ref_path, 0, fab.reg, "registered", places=fab.places)
    return _C0_CACHE[key]


def judge(fab, root, owed=None, final=False, rehearsal=False, strings_path=None, spec=None, ref=None,
          fs_hashes=None, registry=None, refs=None):
    reg = registry or fab.reg
    if refs is None:
        ref = ref if ref is not None else c0_of(fab)
        refs = {w: ref for w in reg.worlds}
    strings = notes.read_strings_note(strings_path or fab.strings_path)
    consts = notes.read_constants_note(spec or fab.spec, strings)
    layout = T.Layout(root, rehearsal=rehearsal)
    if not final:
        layout.retry = "__no_retry_folder_in_the_first_pass__"
    ts = T.read_tables(layout, reg, strings, owed or {}, fs_hashes or set())
    return Judgement(reg, refs, consts, strings, ts, "rehearsal" if rehearsal else "registered", owed=owed or {},
                     retry_pass=final, places=fab.places).score()


def failing(J, owner=None, crit=None, readout=None):
    return [e for e in J.entries if e.outcome == C.FAIL and (owner is None or e.owner == owner)
            and (crit is None or e.crit == crit) and (readout is None or e.readout == readout)]


def summary(J):
    reqs, arms = J.request_verdicts()
    return reqs, {a: v[0] for a, v in arms.items()}


# ---------------------------------------------------------------- T0: the base set

def t0(tmp):
    c = Case("T0 the base set: every honest entry passes, every plant is caught")
    fab = F.Fab(os.path.join(tmp, "base"))
    ref = REF.run_c0(fab.ref_path, 0, fab.reg, "registered", places=fab.places)
    c.expect("C0 accepts the fabricated reference", ref.ok, ref.refusals[:5])
    root = write_set(os.path.join(tmp, "base", "tables"), fab, honest_entries(fab))
    J = judge(fab, root)
    bad = [e.as_dict() for e in J.entries if e.outcome != C.PASS]
    c.expect("every honest entry passes", not bad, bad[:5])
    reqs, arms = summary(J)
    c.expect("every arm passes", all(v == C.PASS for v in arms.values()), arms)
    pl = {p: s.outcome for p, s in J.plant_scores.items()}
    c.expect("every plant is caught", all(v == P.CAUGHT for v in pl.values()),
             {p: (s.outcome, s.places) for p, s in J.plant_scores.items() if s.outcome != P.CAUGHT})
    c.expect("both requests pass", all(v["verdict"] == C.PASS for v in reqs.values()),
             {k: v["verdict"] for k, v in reqs.items()})
    c.expect("no retry is owed", J.retry_owed() == [], J.retry_owed())
    return c



# ---------------------------------------------------------------- helpers for T1 to T18

_BASE = {}


def base(tmp):
    """The shared base set (built once per self-test process) and a fresh copy of its honest entries."""
    root = os.path.dirname(tmp)
    if "fab" not in _BASE:
        fab = F.Fab(os.path.join(root, "_base"))
        _BASE["fab"] = fab
        _BASE["entries"] = honest_entries(fab)
    return _BASE["fab"], copy.deepcopy(_BASE["entries"])


def idx(e, t):
    for i, x in enumerate(e["t"]):
        if abs(x - t) <= 1e-12:
            return i
    raise KeyError(t)


def set_series(e, s, t, v):
    e["series"][s][idx(e, t)] = v


def get_series(e, s, t):
    return e["series"][s][idx(e, t)]


def refuse(e, kind, message, t_stop=None):
    e["status"] = "refused"
    e["refusal"] = {"kind": kind, "message": message, "time_s": t_stop}
    if t_stop is not None and e["t"]:
        keep = [i for i, x in enumerate(e["t"]) if x < t_stop - 1e-12]
        e["t"] = [e["t"][i] for i in keep]
        e["series"] = {k: [v[i] for i in keep] for k, v in e["series"].items()}
    return e


def has_fail_at(J, owner, crit, readout, t):
    return any(e.outcome == C.FAIL and e.owner == owner and e.crit == crit and e.readout == readout
               and (t is None or (e.time is not None and abs(e.time - t) <= 1e-12)) for e in J.entries)


def run_dir(tmp, tag):
    return os.path.join(tmp, tag)


def go(fab, ents, tmp, tag, **kw):
    wkw = {k: kw.pop(k) for k in ("retry_entries", "sums", "missing", "doc_mut", "arm_of") if k in kw}
    root = write_set(run_dir(tmp, tag), fab, ents, **wkw)
    return judge(fab, root, **kw)


def faults_of(J, name):
    return [code for i in J.tables.of(name) for code, _ in i.faults]


def pool_c(h, K=Decimal("0.5"), power=2):
    return K * D(h) ** power


# ---------------------------------------------------------------- T1 to T9

def t1(tmp):
    c = Case("T1 omega written wrongly where a value comes into force")
    fab, ents = base(tmp)
    for name in ("jt-La h=0.125", "jt-C h=0.015625", "jt-R h=0.015625"):
        set_series(ents[name], "omega", 0.0, 0.0)
    e = ents["jt-C h=0.00390625"]
    set_series(e, "omega", 0.3125, get_series(e, "omega", 0.25))
    e = ents["jt-F h=0.00390625"]
    set_series(e, "omega", 0.3125, get_series(e, "omega", 0.25))
    e = ents["jt-F h=0.015625"]
    set_series(e, "omega", 1.0, 1e-3)
    J = go(fab, ents, tmp, "t1")
    c.expect("omega(0) = 0 in a turned arm 3 world fails C3.1", has_fail_at(J, "jt-La h=0.125", "C3.1", "omega", 0.0))
    c.expect("omega(0) = 0 in a turned arm 5 world fails C5.1", has_fail_at(J, "jt-C h=0.015625", "C5.1", "omega", 0.0))
    c.expect("omega(0) = 0 in a free rotor under a torque fails C5.1",
             has_fail_at(J, "jt-R h=0.015625", "C5.1", "omega", 0.0))
    c.expect("omega at a switch time as the old segment's speed fails C5.1",
             has_fail_at(J, "jt-C h=0.00390625", "C5.1", "omega", 0.3125))
    c.expect("omega where a zero-torque segment starts, as the old speed, fails C5.2",
             has_fail_at(J, "jt-F h=0.00390625", "C5.2", "omega", 0.3125))
    c.expect("a non-zero omega at the horizon in the last zero-torque segment fails C5.2",
             has_fail_at(J, "jt-F h=0.015625", "C5.2", "omega", 1.0))
    for name in ("jt-La h=0.125", "jt-C h=0.015625", "jt-R h=0.015625", "jt-C h=0.00390625", "jt-F h=0.00390625",
                 "jt-F h=0.015625"):
        c.expect("%s fails" % name, J.run_verdict(name) == C.FAIL, J.run_verdict(name))
    return c


def t2(tmp):
    c = Case("T2 a structural zero set to the smallest subnormal")
    fab, ents = base(tmp)
    sub = 5e-324
    set_series(ents["jt-La h=0.125"], "theta", 0.0, sub)
    set_series(ents["jt-Z h=0.125"], "drag_heat", 0.25, sub)
    set_series(ents["jt-La h=0.03125"], "external_work", 0.375, sub)
    set_series(ents["jt-W h=0.0625"], "external_work", 0.5, sub)
    set_series(ents["jt-F h=0.015625"], "drag_heat", 0.0, -sub)
    set_series(ents["jt-Fz h=0.015625"], "theta", 0.0625, sub)
    J = go(fab, ents, tmp, "t2")
    c.expect("C3.2 fails theta at t = 0", has_fail_at(J, "jt-La h=0.125", "C3.2", "theta", 0.0))
    c.expect("C3.2 fails drag_heat in a world of zero drag", has_fail_at(J, "jt-Z h=0.125", "C3.2", "drag_heat", 0.25))
    c.expect("C3.2 fails external_work in a world with no torque",
             has_fail_at(J, "jt-La h=0.03125", "C3.2", "external_work", 0.375))
    c.expect("C4.3 fails external_work before the first non-zero torque",
             has_fail_at(J, "jt-W h=0.0625", "C4.3", "external_work", 0.5))
    c.expect("C5.2 fails drag_heat at t = 0 (-2**-1074)", has_fail_at(J, "jt-F h=0.015625", "C5.2", "drag_heat", 0.0))
    c.expect("C5.2 fails theta in a free rotor's leading zero-torque segment (reading 1, item 2)",
             has_fail_at(J, "jt-Fz h=0.015625", "C5.2", "theta", 0.0625))
    w = fab.reg.worlds["jt-Fz"]
    cls = {s: [float(tf) for tf, _ in w.outputs if w.entry_class(s, tf) == "E"] for s in ("theta", "drag_heat",
                                                                                       "external_work", "omega")}
    c.expect("jt-Fz's structural zeros are class E", cls["theta"][:3] == [0.0, 0.0625, 0.125] and
             cls["drag_heat"][:3] == [0.0, 0.0625, 0.125] and cls["external_work"][:3] == [0.0, 0.0625, 0.125]
             and cls["omega"][:2] == [0.0, 0.0625] and 0.125 not in cls["omega"] and 1.0 in cls["omega"], cls)
    return c


def t3(tmp):
    c = Case("T3 D: stops, refusals and an honest run's own checks")
    fab, ents = base(tmp)
    refuse(ents["jt-La h=0.125"], "check", "rotor_energy ledger: residual 1.000e-3 pJ, tolerance 1.000e-8 pJ", 0.25)
    refuse(ents["jt-Lz h=0.125"], "domain", "a step outside the admitted range: dt", None)
    refuse(ents["jt-L1 h=0.125"], "harness", "a crash; rotor_turns ledger: residual 2.000e-3 rad, tolerance "
                                             "1.000e-9 rad", 0.375)
    ents["jt-H h=0.125"]["checks"] = {"energy": {"residual": 2e-8, "tolerance": 1e-8}}
    refuse(ents["jt-Ga"], "check", "local ledger: residual 1.000e-9 fmol, tolerance 1.000e-11 fmol", 6.0)
    ents["jt-Ga"]["lanes"] = {}
    J = go(fab, ents, tmp, "t3")
    c.expect("an honest run refused check fails", J.run_verdict("jt-La h=0.125") == C.FAIL)
    c.expect("an honest run refused domain is refused, not failed",
             J.run_verdict("jt-Lz h=0.125") == C.INCONC, J.run_verdict("jt-Lz h=0.125"))
    c.expect("a harness refusal whose message meets M1's form is a stop, and fails",
             J.run_verdict("jt-L1 h=0.125") == C.FAIL)
    c.expect("a completed honest run whose checks exceed a tolerance fails", J.run_verdict("jt-H h=0.125") == C.FAIL)
    c.expect("a register run refused check fails C6.4", has_fail_at(J, "jt-Ga", "C6.4", "completes", None))
    _, arms = summary(J)
    c.expect("arms 3 and 6 fail", arms[3] == C.FAIL and arms[6] == C.FAIL, arms)
    return c


def _pool_entries(fab, ents, cmap):
    """Regenerate arm 4's jt-W runs (and the restart, at its twin's step) with perturbations by step."""
    for name in ("jt-W h=0.125", "jt-W h=0.0625", "jt-W h=0.03125", "jt-W h=0.0625 restart"):
        run = fab.reg.runs[name]
        ents[name] = fab.entry(run, c=cmap[float(run.h)])
    return ents


def t4(tmp):
    c = Case("T4 a triple whose differences give q = 3")
    fab, ents = base(tmp)
    cm = {h: pool_c(h, Decimal(4), 3) for h in (0.125, 0.0625, 0.03125)}
    _pool_entries(fab, ents, cm)
    J = go(fab, ents, tmp, "t4")
    sr = J.s_results[("jt-W", "n_P")]["first"]
    c.expect("the order is resolved at q = 3", sr.order == "resolved" and abs(float(sr.q) - 3) < 0.01,
             (sr.order, str(sr.q)))
    c.expect("the entry is inconclusive by order and owed", sr.outcome == C.INCONC and sr.owed, (sr.outcome, sr.owed))
    c.expect("the retry owed is jt-W's", J.retry_owed() == ["jt-W h=0.015625 retry"], J.retry_owed())
    c.expect("the finest run is inconclusive, not failed", J.run_verdict("jt-W h=0.03125") == C.INCONC,
             J.run_verdict("jt-W h=0.03125"))
    return c


def t5(tmp):
    c = Case("T5 a triple with exactly one difference at rounding")
    fab, ents = base(tmp)
    lo, hi = Decimal("1e-5"), Decimal("1e-3")
    _pool_entries(fab, ents, {0.125: lo + hi, 0.0625: lo, 0.03125: lo})
    J = go(fab, ents, tmp, "t5a")
    sr = J.s_results[("jt-W", "n_P")]["first"]
    c.expect("one-sided at tau: inconclusive", sr.order == "one-sided" and sr.outcome == C.INCONC,
             (sr.order, sr.outcome, str(sr.err), str(sr.tau)))
    fab, ents = base(tmp)
    _pool_entries(fab, ents, {0.125: 2 * hi, 0.0625: hi, 0.03125: hi})
    J = go(fab, ents, tmp, "t5b")
    sr = J.s_results[("jt-W", "n_P")]["first"]
    c.expect("one-sided above tau: failed", sr.order == "one-sided" and sr.outcome == C.FAIL,
             (sr.order, sr.outcome, str(sr.err), str(sr.tau)))
    c.expect("its run fails", J.run_verdict("jt-W h=0.03125") == C.FAIL)
    return c


def _t6_set(fab, ents, c1):
    K = Decimal("0.5")
    cm = {0.125: c1, 0.0625: pool_c(0.0625, K), 0.03125: pool_c(0.03125, K)}
    return _pool_entries(fab, ents, cm)


def t6(tmp):
    c = Case("T6 the retry: retry_owed.json, the finer triple, and the dropped coarse run")
    K = Decimal("0.5")
    h2, h3 = Decimal("0.0625"), Decimal("0.03125")
    c1 = K * h2 * h2 + 8 * K * (h2 * h2 - h3 * h3)
    fab, ents = base(tmp)
    _t6_set(fab, ents, c1)
    root = write_set(run_dir(tmp, "t6a"), fab, ents)
    J = judge(fab, root)
    owed = J.retry_owed()
    c.expect("the first pass owes jt-W's retry", owed == ["jt-W h=0.015625 retry"], owed)
    path = os.path.join(root, "table-retry", "retry_owed.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(retry_owed_bytes(owed))
    names, _ = read_retry_owed(path)
    c.expect("retry_owed.json names the run", names == ["jt-W h=0.015625 retry"], names)
    with open(path, "rb") as fh:
        doc = json.loads(fh.read())
    c.expect("retry_owed.json has its kind", doc.get("kind") == "rotary-load retry owed, version 1", doc)
    rrun = fab.reg.retry_run("jt-W")
    owed_map = {n: "jt-W" for n in names}
    rent = {rrun.name: fab.entry(rrun, c=pool_c(0.015625, K))}
    F.write_table(os.path.join(root, "table-retry"), "table_arm4.json", F.table_doc(rent, 4))
    J2 = judge(fab, root, owed=owed_map, final=True)
    rec = J2.s_results[("jt-W", "n_P")]
    c.expect("the finer triple is formed, and passes", rec["retry"] is not None and rec["retry"].outcome == C.PASS,
             rec["retry"].outcome if rec["retry"] else None)
    drops = [e for e in J2.entries if e.readout.endswith("(dropped coarse run)")]
    c.expect("the dropped coarse run is judged, within its bound", drops and all(e.outcome == C.PASS for e in drops),
             [e.as_dict() for e in drops if e.outcome != C.PASS][:2])
    c.expect("the retry run owns the owed entries and passes", J2.run_verdict(rrun.name) == C.PASS,
             J2.run_verdict(rrun.name))
    _, arms = summary(J2)
    c.expect("arm 4 passes after the retry", arms[4] == C.PASS, J2.arm_verdict(4))
    # A dropped coarse run whose error is above (h1/h4)^(5/2) tau'.
    fab, ents = base(tmp)
    _t6_set(fab, ents, Decimal("0.2"))
    root = write_set(run_dir(tmp, "t6b"), fab, ents, retry_entries=rent)
    J3 = judge(fab, root, owed=owed_map, final=True)
    drops = [e for e in J3.entries if e.readout.endswith("(dropped coarse run)") and e.outcome == C.FAIL]
    c.expect("a dropped coarse run above its bound fails its entry", bool(drops))
    c.expect("arm 4 fails", J3.arm_verdict(4)[0] == C.FAIL)
    return c


def t7(tmp):
    c = Case("T7 arm 4's starts")
    fab, ents = base(tmp)
    name = "jt-W h=0.03125"
    e = ents[name]
    w = fab.reg.worlds["jt-W"]
    set_series(e, "n_P", 0.0, float(w.nP0 * (1 + 8 * U)))
    e2 = ents["jt-W h=0.125"]
    set_series(e2, "V_PN", 0.0, get_series(e2, "V_PN", 0.0) + 2e-6)
    ref = c0_of(fab)
    case = ref.case("jt-W")
    ej0 = C.ej_from(laws_consts(fab), case["start"])
    om0 = ref.entry("jt-W", "omega", Fraction(0))
    e_om = w.Theta * ej0 + 8 * U * abs(om0[1]) + om0[2]
    set_series(ents["jt-W h=0.0625"], "omega", 0.0, float(om0[1] + 2 * e_om))
    J = go(fab, ents, tmp, "t7")
    c.expect("a start n_P off by 8 u of itself fails C4.2", has_fail_at(J, name, "C4.2", "start n_P", 0.0))
    c.expect("V_PN(0) off by 2e-6 mV fails C4.2", has_fail_at(J, "jt-W h=0.125", "C4.2", "start V_PN", 0.0))
    c.expect("omega(0) off by twice e_omega fails C4.2", has_fail_at(J, "jt-W h=0.0625", "C4.2", "start omega", 0.0))
    return c


def laws_consts(fab):
    s = notes.read_strings_note(fab.strings_path)
    return notes.read_constants_note(fab.spec, s).constants


def t8(tmp):
    c = Case("T8 omega of 2**-1074 inside a lock and inside a zero-torque segment")
    fab, ents = base(tmp)
    set_series(ents["jt-W h=0.03125"], "omega", 2.25, 5e-324)
    set_series(ents["jt-F h=0.015625"], "omega", 0.375, 5e-324)
    J = go(fab, ents, tmp, "t8")
    c.expect("C4.3 fails it inside the lock", has_fail_at(J, "jt-W h=0.03125", "C4.3", "omega", 2.25))
    c.expect("C5.2 fails it inside a zero-torque segment", has_fail_at(J, "jt-F h=0.015625", "C5.2", "omega", 0.375))
    return c


def t9(tmp):
    c = Case("T9 one lane's start shifted by one state")
    fab, ents = base(tmp)
    lanes = ents["jt-Ga"]["lanes"]
    lanes["start"][5] = (lanes["start"][5] + 1) % 3
    J = go(fab, ents, tmp, "t9")
    c.expect("C6.1 fails on start", has_fail_at(J, "jt-Ga", "C6.1", "start", None))
    c.expect("the run fails", J.run_verdict("jt-Ga") == C.FAIL)
    return c



# ---------------------------------------------------------------- T10 to T12

REGISTERED_INPUTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "spec", "inputs.json")


def _z(entries, name):
    for e in entries:
        if e.readout == name:
            return e
    return None


def t10(tmp):
    import math
    c = Case("T10 the Z statistics on lanes drawn from the exact Poisson laws (registered G6 inputs)")
    reg = Registry(REGISTERED_INPUTS)
    for i, wn in enumerate(("G6a", "G6b", "G6c")):
        w = reg.worlds[wn]
        rr = F.register_ref_dict(w)
        lanes = F.register_lanes(w, 7001 + i)
        f, r = lanes["forward"], lanes["reverse"]
        M = w.M
        ents = C.score_register_Z(wn, f, r, rr, w.affinity)
        c.expect("%s: the honest draws pass every Z" % wn, all(e.outcome == C.PASS for e in ents),
                 [(e.readout, str(e.z)) for e in ents if e.outcome != C.PASS])
        sef = math.sqrt(float(rr["forward"]["var"]) / M)
        ser = math.sqrt(float(rr["reverse"]["var"]) / M)
        sen = math.sqrt(float(rr["net"]["var"]) / M)
        df, dr, dn = math.ceil(7 * sef), math.ceil(7 * ser), math.ceil(7 * sen)
        e1 = _z(C.score_register_Z(wn, [x + df for x in f], r, rr, w.affinity), "z_mean forward")
        e2 = _z(C.score_register_Z(wn, f, [x + dr for x in r], rr, w.affinity), "z_mean reverse")
        e3 = _z(C.score_register_Z(wn, [x + dn for x in f], r, rr, w.affinity), "z_mean net")
        c.expect("%s: forward shifted by seven standard errors fails its z_mean" % wn, e1.outcome == C.FAIL, str(e1.z))
        c.expect("%s: reverse shifted fails its z_mean" % wn, e2.outcome == C.FAIL, str(e2.z))
        c.expect("%s: the net shifted fails its z_mean" % wn, e3.outcome == C.FAIL, str(e3.z))
        mf = int(round(float(rr["mu_plus"])))
        mr = int(round(float(rr["mu_minus"])))
        ents = C.score_register_Z(wn, [mf] * M, [mr] * M, rr, w.affinity)
        for key in ("forward", "reverse", "net"):
            e = _z(ents, "z_spread " + key)
            c.expect("%s: lanes at their means fail z_spread %s" % (wn, key), e.outcome == C.FAIL, str(e.z))
        if wn != "G6b":
            e = _z(C.score_register_Z(wn, r, f, rr, w.affinity), "z_L")
            c.expect("%s: forward and reverse exchanged fail z_L" % wn, e.outcome == C.FAIL, str(e.z))
        else:
            sL = (1 / (D(M) * rr["mu_plus"]) + 1 / (D(M) * rr["mu_minus"])).sqrt()
            raised = rr["mu_plus"] * (16 * sL).exp()
            l2 = F.register_lanes(w, 7101, mu_plus=raised)
            e = _z(C.score_register_Z(wn, l2["forward"], l2["reverse"], rr, w.affinity), "z_L")
            c.expect("G6b: the forward mean raised by e^(16 s_L) fails z_L (near 16)", e.outcome == C.FAIL
                     and 10 < abs(float(e.z)) < 22, str(e.z))
    return c


def _plant_stop(ents, name, kind, message, t_stop):
    refuse(ents[name], kind, message, t_stop)


def t11(tmp):
    from .messages import m1
    c = Case("T11 M1: digits removed, another ledger, a residual at its tolerance, no ledger, a name inside another")
    fab, _ = base(tmp)
    s = notes.read_strings_note(fab.strings_path)
    cases = [
        ("digits removed", "P1 jt-Lz h=0.03125", "rotor_energy ledger: residual  pJ, tolerance  pJ", P.NOT_CAUGHT,
         {"rotor_energy"}),
        ("another ledger only", "P1 jt-Lz h=0.03125", "energy ledger: residual 1.000e-3 pJ, tolerance 1.000e-8 pJ",
         P.UNSCORABLE, {"rotor_energy"}),
        ("|residual| at or below its tolerance", "P1 jt-Lz h=0.03125",
         "rotor_energy ledger: residual 1.000e-8 pJ, tolerance 1.000e-8 pJ", P.NOT_CAUGHT, {"rotor_energy"}),
        ("refused check naming no ledger", "P1 jt-Lz h=0.03125", "a check failed on its row", P.NOT_CAUGHT,
         {"rotor_energy"}),
        ("P2 with only rotor_energy's clause", "P2 jt-Z h=0.125",
         "rotor_energy ledger: residual 1.000e-3 pJ, tolerance 1.000e-8 pJ", P.UNSCORABLE, {"energy"}),
    ]
    for i, (desc, run, msg, want, row) in enumerate(cases):
        fab, ents = base(tmp)
        t_stop = 0.5 if run.startswith("P1") else 0.25
        _plant_stop(ents, run, "check", msg, t_stop)
        J = go(fab, ents, tmp, "t11-%d" % i)
        ok, _ = m1(msg, s.ledger_units, row)
        c.expect("%s: M1 fails" % desc, not ok)
        pid = run.split(" ")[0]
        got = J.plant_scores[pid].outcome
        c.expect("%s: scored %s" % (desc, want), got == want, (got, J.plant_scores[pid].places))
        if want == P.NOT_CAUGHT:
            reqs, _ = summary(J)
            c.expect("%s: a plant not caught fails its request" % desc, reqs["FR-62"]["verdict"] == C.FAIL)
    return c


def t12(tmp):
    c = Case("T12 M2: ten tolerances off, two row clauses, and the printed digit's unit")
    fab, ents = base(tmp)
    _plant_stop(ents, "P1 jt-Lz h=0.03125", "check",
                "rotor_energy ledger: residual 5.001000e-4 pJ, tolerance 1.000000e-8 pJ", 0.5)
    J = go(fab, ents, tmp, "t12a")
    c.expect("a residual ten tolerances from R_p fails M2: not caught", J.plant_scores["P1"].outcome == P.NOT_CAUGHT,
             J.plant_scores["P1"].places)
    fab, ents = base(tmp)
    msg = ("local ledger: residual 1.000000e-3 fmol, tolerance 1.000000e-6 fmol; energy ledger: residual "
           "1.010000e-3 pJ, tolerance 1.000000e-6 pJ; outside ledger: residual 1.000000e-3 fmol, tolerance "
           "1.000000e-6 fmol")
    _plant_stop(ents, "P7 jt-W h=0.03125", "check", msg, 1.0)
    J = go(fab, ents, tmp, "t12b")
    c.expect("two row clauses, one ten tolerances off, beside another ledger: not caught",
             J.plant_scores["P7"].outcome == P.NOT_CAUGHT, J.plant_scores["P7"].places)
    fab, ents = base(tmp)
    ok_msg = msg.replace("1.010000e-3 pJ", "1.000000e-3 pJ")
    _plant_stop(ents, "P7 jt-W h=0.03125", "check", ok_msg, 1.0)
    J = go(fab, ents, tmp, "t12c")
    c.expect("both row clauses within M2: caught", J.plant_scores["P7"].outcome == P.CAUGHT, J.plant_scores["P7"].places)
    # The digits rule: three digits after the point and an exponent, 2.000e-6 (unit 1e-9).
    run = fab.reg.runs["P1 jt-Lz h=0.03125"]
    S_stop = 16
    for frac_unit, want in ((Decimal("0.4"), P.CAUGHT), (Decimal("0.6"), P.NOT_CAUGHT)):
        ref = copy.deepcopy(c0_of(fab))
        rep = ref.reported("P1", run.name, "rotor_energy")
        i = [k for k, t in enumerate(rep["times"]) if abs(t - 0.5) <= 1e-12][0]
        sR = rep["scale"][i]
        other = Decimal("1e-8") + 32 * (S_stop + 1) * U * sR + 0
        rep["residual"][i] = Decimal("2e-6") - (other + frac_unit * Decimal("1e-9"))
        fab2, ents = base(tmp)
        _plant_stop(ents, run.name, "check", "rotor_energy ledger: residual 2.000e-6 pJ, tolerance 1.000e-8 pJ", 0.5)
        J = go(fab2, ents, tmp, "t12d-%s" % frac_unit, ref=ref)
        c.expect("a distance %s of the last digit's unit above M2's other terms: %s" % (frac_unit, want),
                 J.plant_scores["P1"].outcome == want, J.plant_scores["P1"].places)
    return c


# ---------------------------------------------------------------- T13

X = "jt-La h=0.125"


def _wrong(e):
    e["series"]["theta"][-1] = e["series"]["theta"][-1] + 1.0


def t13(tmp):
    import math
    c = Case("T13 every fault of CRITERIA.md section 4, one entry each")

    def prov(tag, fn, code, run=X, wrong=True, **kw):
        fab, ents = base(tmp)
        fn(fab, ents)
        if wrong and run in ents:
            if fab.reg.runs.get(run) is not None and fab.reg.runs[run].world.is_register:
                ents[run]["lanes"]["start"][0] = (ents[run]["lanes"]["start"][0] + 1) % 3
            else:
                _wrong(ents[run])
        J = go(fab, ents, tmp, "t13-" + tag, **kw)
        codes = faults_of(J, run)
        c.expect("%s: the fault %s" % (tag, code), code in codes, codes)
        if wrong:
            c.expect("%s: its readouts are judged, a fail standing" % tag, J.run_verdict(run) == C.FAIL,
                     J.run_verdict(run))
        return J

    other = "jt-Lz h=0.125"
    prov("source", lambda f, e: e[X]["source"].pop("python"), "source_incomplete")
    prov("dirty", lambda f, e: e[X]["source"].update(checkout_dirty=True), "checkout_dirty")
    prov("record_sha256", lambda f, e: e[X].update(record_sha256=None), "record_sha256_missing")
    prov("snapshot", lambda f, e: e[X]["source"].update(snapshot=""), "snapshot_missing")
    prov("revision", lambda f, e: e[X]["source"].update(engine_revision="c" * 40), "engine_revision")
    prov("snapshot_patch", lambda f, e: e[X]["source"].update(
        snapshot_patch_sha256=hashlib.sha256(b"x").hexdigest()), "snapshot_patch")
    def share(f, e):
        e[X]["record_sha256"] = e[other]["record_sha256"] = "d" * 64
    prov("shared_record", share, "record_sha256_shared")
    prov("host_patch_honest", lambda f, e: e[X].update(host_patch={"id": "P4", "change": "x", "sha256": "0" * 64}),
         "host_patch_on_honest")
    prov("world", lambda f, e: e[X].update(world="jt-Lz"), "world")
    prov("variant", lambda f, e: e[X].update(variant="another"), "variant")
    prov("plant", lambda f, e: e[X].update(plant="P4"), "plant")
    prov("steps", lambda f, e: e[X].update(steps=99), "steps")
    prov("restart", lambda f, e: e[X].update(restart={"time_s": 0.5, "step_index": 4, "through": "x"}), "restart")
    prov("ids", lambda f, e: e[X]["ids"].update(model="cells.model.other@1"), "ids")
    prov("step_s", lambda f, e: e[X].update(step_s=math.nextafter(0.125, 1.0)), "step_s")
    prov("seed", lambda f, e: e["jt-Ga"].update(seed=999), "seed", run="jt-Ga")
    prov("int_for_bool", lambda f, e: e[X]["inputs"]["ion"].update(held=1), "echo_type")
    prov("bool_for_int", lambda f, e: e[X]["inputs"]["rotor"].update(count=True), "echo_type")
    prov("bool_for_real", lambda f, e: e["jt-W h=0.125"]["inputs"]["ion"].update(valence=True), "echo_type",
         run="jt-W h=0.125")
    prov("real_for_int", lambda f, e: e[X]["inputs"]["lock"][0].__setitem__(1, 0.0), "echo_type")
    prov("missing_key", lambda f, e: e[X].pop("definition"), "missing_key")
    prov("t_order", lambda f, e: e[X]["t"].__setitem__(2, e[X]["t"][1]), "t_order")
    prov("completed_refusal", lambda f, e: e[X].update(refusal={"kind": "domain", "message": "m", "time_s": None}),
         "completed_with_refusal")
    prov("refused_without", lambda f, e: e[X].update(status="refused"), "refused_without_refusal")
    prov("execution", lambda f, e: e[X]["execution"]["energy_check"].update(other={"k": 1}), "execution")
    prov("echo_step_s", lambda f, e: e[X]["inputs"].update(step_s=0.0625), "echo_step_s")
    prov("two_places", lambda f, e: None, "two_places", missing={3: [X]})
    for key, val, code in (("kind", "another kind", "table_kind"), ("arm", 4, "table_arm"),
                           ("units", {"angle": "deg"}, "table_units")):
        prov("table_" + key, lambda f, e: None, code, doc_mut={3: (key, val)})
    prov("strings_absent", lambda f, e: None, "strings_absent", strings_path="/nonexistent/strings.json")
    fab, _ = base(tmp)
    sd = copy.deepcopy(fab.strings_doc)
    sd["runs"].pop(X)
    p_noent = os.path.join(tmp, "strings-noentry.json")
    F.write_json(p_noent, sd)
    prov("strings_no_entry", lambda f, e: None, "strings_no_entry", strings_path=p_noent)
    # The strings note with a key repeated, and one lacking a ledger: refused, every run it binds refused.
    raw = json.dumps(fab.strings_doc, sort_keys=True)
    p_dup = os.path.join(tmp, "strings-dup.json")
    with open(p_dup, "w") as fh:
        fh.write(raw.replace('{"constants_note"', '{"kind": "x", "constants_note"', 1))
    prov("strings_dup", lambda f, e: None, "strings_refused", strings_path=p_dup)
    sd = copy.deepcopy(fab.strings_doc)
    sd["ledgers"].pop("dissipation")
    p_led = os.path.join(tmp, "strings-ledger.json")
    F.write_json(p_led, sd)
    prov("strings_ledger", lambda f, e: None, "strings_refused", strings_path=p_led)
    # A retry run outside table-retry/ (owed, in the first folder).
    fab, ents = base(tmp)
    rrun = fab.reg.retry_run("jt-W")
    ents[rrun.name] = fab.entry(rrun, c=pool_c(0.015625))
    _wrong(ents[rrun.name])
    J = go(fab, ents, tmp, "t13-retry_outside", owed={rrun.name: "jt-W"}, final=True)
    c.expect("retry outside table-retry/: the fault", "retry_outside" in faults_of(J, rrun.name), faults_of(J, rrun.name))
    c.expect("retry outside: judged where it stands, a fail standing", J.run_verdict(rrun.name) == C.FAIL,
             J.run_verdict(rrun.name))
    # The other rows of the table.
    fab, ents = base(tmp)
    ents[X]["inputs"]["end_s"] = 2.0
    _wrong(ents[X])
    J = go(fab, ents, tmp, "t13-echo")
    c.expect("a departing echo: refused, nothing judged", J.run_verdict(X) == "refused" and
             not [e for e in J.entries if e.owner == X], J.run_verdict(X))
    fab, ents = base(tmp)
    ents["P6 jt-H h=0.125"]["inputs"]["rotor"]["drag"] = {"per": "rad_per_s", "value": 0.03 / (2 * math.pi)}
    J = go(fab, ents, tmp, "t13-p6third")
    c.expect("a P6 echo with the converted value and rad_per_s: a departing echo, unscorable",
             J.plant_scores["P6"].outcome == P.UNSCORABLE, J.plant_scores["P6"].places)
    fab, ents = base(tmp)
    ents["P6 jt-H h=0.125"]["inputs"]["rotor"]["drag"] = {"per": "rad_per_s", "value": 0.03}
    J = go(fab, ents, tmp, "t13-p6second")
    c.expect("a P6 echo in its rewritten form (rad_per_s, the declared value): no fault, caught",
             J.plant_scores["P6"].outcome == P.CAUGHT, J.plant_scores["P6"].places)
    fab, ents = base(tmp)
    ents["jt-W h=0.125"]["inputs"]["ion"]["valence"] = 1.0
    J = go(fab, ents, tmp, "t13-valence")
    c.expect("ion.valence 1.0: no fault", not faults_of(J, "jt-W h=0.125") and
             J.run_verdict("jt-W h=0.125") == C.PASS, faults_of(J, "jt-W h=0.125"))
    fab, ents = base(tmp)
    del ents[X]["series"]["drag_heat"]
    _wrong(ents[X])
    J = go(fab, ents, tmp, "t13-leaf")
    dh = [e.outcome for e in J.entries if e.owner == X and e.readout == "drag_heat"]
    c.expect("a judged leaf missing: that readout refused, the rest judged",
             dh and all(o == C.REFUSED for o in dh) and J.run_verdict(X) == C.FAIL, (dh[:3], J.run_verdict(X)))
    fab, ents = base(tmp)
    ents[X]["series"]["drag_heat"] = ents[X]["series"]["drag_heat"][:-1]
    J = go(fab, ents, tmp, "t13-short")
    dh = [e.outcome for e in J.entries if e.owner == X and e.readout == "drag_heat"]
    c.expect("a series shorter than t: refused", dh and all(o == C.REFUSED for o in dh) and
             J.run_verdict(X) == C.INCONC, (dh[:3], J.run_verdict(X)))
    fab, ents = base(tmp)
    ents[X]["series"]["drag_heat"][2] = "x"
    J = go(fab, ents, tmp, "t13-mistyped")
    dh = [e.outcome for e in J.entries if e.owner == X and e.readout == "drag_heat"]
    c.expect("a mistyped leaf: that readout refused", dh.count(C.REFUSED) == 1 and J.run_verdict(X) == C.INCONC,
             (dh, J.run_verdict(X)))
    fab, ents = base(tmp)
    ents[X]["series"]["drag_heat"][3] = float("nan")
    J = go(fab, ents, tmp, "t13-nan")
    c.expect("a non-finite leaf in a completed honest run fails its entry", has_fail_at(J, X, "C3.1", "drag_heat", 0.375))
    fab, ents = base(tmp)
    refuse(ents[X], "domain", "a value outside its domain", None)
    ents[X]["series"]["drag_heat"][2] = float("inf")
    J = go(fab, ents, tmp, "t13-nan-refused")
    dh = [e.outcome for e in J.entries if e.owner == X and e.readout == "drag_heat" and e.time == 0.25]
    c.expect("a non-finite leaf in a refused run's kept rows: a refused readout", dh == [C.REFUSED] and
             J.run_verdict(X) == C.INCONC, (dh, J.run_verdict(X)))
    fab, ents = base(tmp)
    ents["P4 jt-La h=0.03125"]["series"]["theta"][2] = float("nan")
    J = go(fab, ents, tmp, "t13-nan-plant")
    c.expect("a non-finite leaf in a plant run: unscorable there", J.plant_scores["P4"].places[0]["outcome"] ==
             P.UNSCORABLE, J.plant_scores["P4"].places)
    fab, ents = base(tmp)
    ents[X]["series"]["torque"] = [float("nan")] * len(ents[X]["t"])
    J = go(fab, ents, tmp, "t13-recorded")
    flags = [f for i in J.tables.of(X) for f in i.flags]
    c.expect("a recorded-only leaf non-finite: flagged, refusing nothing", any("recorded-only" in f for f in flags)
             and J.run_verdict(X) == C.PASS, (flags, J.run_verdict(X)))
    fab, ents = base(tmp)
    refuse(ents[X], "domain", "rotor_energy ledger: residual 1.000e-3 pJ, tolerance 1.000e-8 pJ", 0.25)
    J = go(fab, ents, tmp, "t13-domain-m1")
    c.expect("a domain refusal whose message meets M1's form: a stop", J.run_verdict(X) == C.FAIL)
    for kind in ("definition", "harness"):
        fab, ents = base(tmp)
        refuse(ents[X], kind, "unnamed", None)
        J = go(fab, ents, tmp, "t13-" + kind)
        c.expect("a %s refusal: refused, not failed" % kind, J.run_verdict(X) == C.INCONC, J.run_verdict(X))
    fab, ents = base(tmp)
    refuse(ents[X], "weird", "unknown", None)
    J = go(fab, ents, tmp, "t13-kind")
    flags = [f for i in J.tables.of(X) for f in i.flags]
    c.expect("a kind outside the four: refused and flagged", J.run_verdict(X) == C.INCONC and
             any("outside the four" in f for f in flags), (J.run_verdict(X), flags))
    fab, ents = base(tmp)
    refuse(ents[X], "check", "a ledger failed", 0.25)
    J = go(fab, ents, tmp, "t13-check")
    c.expect("a check refusal: a stop", J.run_verdict(X) == C.FAIL)
    fab, ents = base(tmp)
    ents.pop(X)
    J = go(fab, ents, tmp, "t13-missing", missing={3: [X]})
    c.expect("a run in missing: refused (missing)", J.run_verdict(X) == "missing" and J.arm_verdict(3)[0] == C.INCONC)
    fab, ents = base(tmp)
    rname = "jt-W h=0.0625 restart"
    e_r = ents[rname]
    i0 = idx(e_r, 1.0)
    e_r["t"] = e_r["t"][:i0] + e_r["t"][i0 + 1:]
    e_r["series"] = {k: v[:i0] + v[i0 + 1:] for k, v in e_r["series"].items()}
    J = go(fab, ents, tmp, "t13-restart-row")
    rr = [e.outcome for e in J.entries if e.readout == "restart theta" and e.time == 1.0]
    c.expect("the restart without its restart-time row: a refused readout (reading 2, item 2)",
             rr == [C.REFUSED] and J.run_verdict("jt-W h=0.0625") == C.INCONC, (rr, J.run_verdict("jt-W h=0.0625")))
    fab, ents = base(tmp)
    ents.pop(X)
    J = go(fab, ents, tmp, "t13-neither")
    c.expect("a run in neither list: missing", J.run_verdict(X) == "missing")
    fab, ents = base(tmp)
    ents["jt-La h=0.5"] = copy.deepcopy(ents[X])
    J = go(fab, ents, tmp, "t13-unregistered", arm_of={"jt-La h=0.5": 3})
    c.expect("an unregistered name: refused, recorded, its table's arm at best inconclusive",
             "jt-La h=0.5" in [i.name for i in J.tables.unregistered] and J.arm_verdict(3)[0] == C.INCONC,
             J.arm_verdict(3))
    fab, ents = base(tmp)
    _wrong(ents[X])
    root = write_set(run_dir(tmp, "t13-sha"), fab, ents)
    with open(os.path.join(root, "table", "table_arm3.json"), "ab") as fh:
        fh.write(b" ")
    J = judge(fab, root)
    c.expect("a table off its SHA256SUMS: every run refused, judged", "table_unbound" in faults_of(J, X) and
             J.run_verdict(X) == C.FAIL and "table_unbound" in faults_of(J, "jt-Z h=0.125"))
    fab, ents = base(tmp)
    J = go(fab, ents, tmp, "t13-nosums", sums=False)
    c.expect("a folder with no SHA256SUMS: every table unbound", "table_unbound" in faults_of(J, X) and
             J.arm_verdict(5)[0] == C.INCONC)
    fab, ents = base(tmp)
    root = write_set(run_dir(tmp, "t13-dup"), fab, ents)
    pth = os.path.join(root, "table", "table_arm3.json")
    with open(pth) as fh:
        txt = fh.read()
    good = json.dumps(ents[X]["series"]["theta"])
    bad = json.dumps(ents[X]["series"]["theta"][:-1] + [ents[X]["series"]["theta"][-1] + 1.0])
    assert txt.count('"theta": ' + good) >= 1
    txt = txt.replace('"theta": ' + good, '"theta": ' + good + ', "theta": ' + bad, 1)
    F.write_table(os.path.join(root, "table"), "table_arm3.json", None, raw=txt.encode())
    J = judge(fab, root)
    culprit = [n for n, insts in J.tables.instances.items() if len(insts) > 1]
    c.expect("a duplicate key: refused, every occurrence formed, a fail standing",
             "table_duplicate_key" in faults_of(J, "jt-Z h=0.125") and any(J.run_verdict(n) == C.FAIL for n in culprit),
             culprit)
    fab, ents = base(tmp)
    root = write_set(run_dir(tmp, "t13-parse"), fab, ents)
    F.write_table(os.path.join(root, "table"), "table_arm3.json", None, raw=b"{not json")
    J = judge(fab, root)
    c.expect("a table that does not parse: its runs missing", J.run_verdict(X) == "missing")
    fab, ents = base(tmp)
    _wrong(ents[X])
    root = write_set(run_dir(tmp, "t13-sample"), fab, ents)
    with open(os.path.join(root, "table", "table_arm3.json"), "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    J = judge(fab, root, fs_hashes={sha})
    c.expect("a format-sample table: refused, nothing judged", J.run_verdict(X) == "refused" and
             not [e for e in J.entries if e.owner == X])
    return c


# ---------------------------------------------------------------- T14 to T18

def t14(tmp):
    c = Case("T14 the engine constants note: above a ceiling, a departing sha256, and a duplicate key")
    fab, ents = base(tmp)
    root = write_set(run_dir(tmp, "t14"), fab, ents)
    spec = os.path.join(tmp, "spec-ceiling")
    cb = F.write_json(os.path.join(spec, F.CONST_NAME), F.constants_note(cp=2000.0))
    sd = copy.deepcopy(fab.strings_doc)
    sd["constants_sha256"] = hashlib.sha256(cb).hexdigest()
    sp = os.path.join(tmp, "strings-ceiling.json")
    F.write_json(sp, sd)
    J = judge(fab, root, strings_path=sp, spec=spec)
    c.expect("above a ceiling: refused", not J.constants_result.valid, J.constants_result.refusals)
    c.expect("the entries formed at the ceilings", J.consts.L_br == 52 and J.consts.c_plus == 1024)
    c.expect("arms 3, 4 and 5 at best inconclusive", all(J.arm_verdict(a)[0] == C.INCONC for a in (3, 4, 5))
             and J.arm_verdict(6)[0] == C.PASS, [J.arm_verdict(a) for a in (3, 4, 5, 6)])
    spec2 = os.path.join(tmp, "spec-sha")
    F.write_json(os.path.join(spec2, F.CONST_NAME), F.constants_note(L=61))
    J = judge(fab, root, spec=spec2)
    c.expect("a sha256 other than the strings note's: refused", not J.constants_result.valid and
             any("sha256" in r for r in J.constants_result.refusals), J.constants_result.refusals)
    c.expect("arms 3 to 5 at best inconclusive", all(J.arm_verdict(a)[0] == C.INCONC for a in (3, 4, 5)))
    # Reading 4, item 5: a note with a duplicate key is refused by name, its sha256 the strings note's.
    spec3 = os.path.join(tmp, "spec-dup")
    os.makedirs(spec3, exist_ok=True)
    raw = json.dumps(F.constants_note(), sort_keys=True).replace('"c_forward": 16.0', '"c_forward": 16.0, '
                                                                 '"c_forward": 17.0', 1).encode()
    assert raw.count(b'"c_forward"') == 2
    with open(os.path.join(spec3, F.CONST_NAME), "wb") as fh:
        fh.write(raw)
    sd = copy.deepcopy(fab.strings_doc)
    sd["constants_sha256"] = hashlib.sha256(raw).hexdigest()
    sp3 = os.path.join(tmp, "strings-dup.json")
    F.write_json(sp3, sd)
    J = judge(fab, root, strings_path=sp3, spec=spec3)
    c.expect("a duplicate key: refused by name", not J.constants_result.valid and
             J.constants_result.refusals == ["a duplicate key: c_forward"], J.constants_result.refusals)
    c.expect("the entries formed at the ceilings, arms 3 to 5 at best inconclusive",
             J.consts.L_br == 52 and J.consts.c_plus == 1024 and J.consts.c_minus == 1024
             and all(J.arm_verdict(a)[0] == C.INCONC for a in (3, 4, 5)) and J.arm_verdict(6)[0] == C.PASS,
             [J.arm_verdict(a)[0] for a in (3, 4, 5, 6)])
    return c


def t15(tmp):
    import math
    c = Case("T15 E bit for bit: one unit in the last place, and a swapped twin")
    fab, ents = base(tmp)
    e = ents["jt-W h=0.03125"]
    set_series(e, "theta", 2.25, math.nextafter(get_series(e, "theta", 2.25), math.inf))
    e = ents["jt-F h=0.015625"]
    set_series(e, "theta", 0.4375, math.nextafter(get_series(e, "theta", 0.4375), -math.inf))
    e = ents["jt-W h=0.0625 restart"]
    a, b = get_series(e, "theta", 1.25), get_series(e, "theta", 1.375)
    set_series(e, "theta", 1.25, b)
    set_series(e, "theta", 1.375, a)
    J = go(fab, ents, tmp, "t15")
    c.expect("one ulp inside the lock fails C4.3", has_fail_at(J, "jt-W h=0.03125", "C4.3", "lock theta", 2.25))
    c.expect("one ulp in a zero-torque segment fails C5.2",
             has_fail_at(J, "jt-F h=0.015625", "C5.2", "segment theta", 0.4375))
    c.expect("a swapped twin fails C4.3's restart", has_fail_at(J, "jt-W h=0.0625", "C4.3", "restart theta", 1.25))
    return c


def t16(tmp):
    c = Case("T16 C0 refuses a reference on each of its rules")
    fab, _ = base(tmp)
    doc0 = fab.ref_doc

    def c0(tag, mut, code=None, accept=False, raw=None):
        d = copy.deepcopy(doc0)
        if mut:
            mut(d)
        p = os.path.join(tmp, "ref-%s.json" % tag)
        if raw is not None:
            os.makedirs(tmp, exist_ok=True)
            with open(p, "w") as fh:
                fh.write(raw(d))
        else:
            F.write_json(p, d)
        r = REF.run_c0(p, 0, fab.reg, "registered", places=fab.places)
        codes = [k for k, _ in r.refusals]
        if accept:
            c.expect("%s: accepted" % tag, r.ok, r.refusals[:3])
        else:
            c.expect("%s: refused (%s)" % (tag, code), (not r.ok) and code in codes, r.refusals[:3])

    S = lambda d, w, s: d["worlds"][w]["series"][s]
    c0("class", lambda d: S(d, "jt-La", "theta")["class"].__setitem__(2, "S"), "class_rule")
    c0("class_outside", lambda d: S(d, "jt-La", "theta")["class"].__setitem__(2, "N"), "class_outside")
    def zero_scale(d):
        S(d, "jt-La", "theta")["scale"][2] = "0"
    c0("zero_scale", zero_scale, "zero_scale")
    def dbl(lst, i):
        lst[i] = F.s40(D(lst[i]) * 2)
    c0("scale_x2", lambda d: dbl(S(d, "jt-La", "drag_heat")["scale"], 3), "scale_formula")
    def coef_x2(d):
        re_ = d["cases"]["jt-La"]["segments"][0]["rate_error"]["drag_heat"]
        re_["alpha"] = F.s40(D(re_["alpha"]) * 2)
    c0("rate_error_x2", coef_x2, "rate_error")
    # A coefficient that cancels: kinetic heat's alpha at the stall, off by 1e-20 and by 1e-40 of its terms.
    w = fab.reg.worlds["jt-S"]
    seg = doc0["cases"]["jt-S"]["segments"][0]
    q = {k: D(seg[k]) for k in ("j_star", "j_plus", "j_minus")}
    ebar = D(seg["e_bar"])
    (_, _, _), (Ma, _, _) = __import__("judge.laws", fromlist=["x"]).rate_error_coefficients(
        "kinetic_heat", w, q, w.torque.entries[0][2], ebar)
    for tag, f_, ok in (("cancel_1e-20", Decimal("1e-20"), False), ("cancel_1e-40", Decimal("1e-40"), True)):
        def mut(d, f_=f_):
            r = d["cases"]["jt-S"]["segments"][0]["rate_error"]["kinetic_heat"]
            r["alpha"] = F.s40(D(r["alpha"]) + f_ * Ma)
        c0(tag, mut, "rate_error", accept=ok)
    c0("key_removed", lambda d: d.pop("planted_series"), "missing_key")
    c0("duplicate_key", None, "duplicate_key", raw=lambda d: json.dumps(d).replace('{"kind": ', '{"arm": 0, "kind": ', 1))
    c0("inputs_sha256", lambda d: d.update(inputs_sha256="0" * 64), "inputs_sha256")
    c0("check_removed", lambda d: d["checks"].pop(0), "check_missing")
    def passes_over_fail(d):
        d["checks"][0].update(residual="2", bound="1", passes=True)
    c0("passes_true_failing", passes_over_fail, "check_passes")
    def fails(d):
        d["checks"][0].update(residual="2", bound="1", passes=False)
    c0("check_fails", fails, "check_fails")
    c0("place_removed", lambda d: d["plants"].pop(0), "plant_place_missing")
    def margin(d):
        r = [x for x in d["plants"] if x["class"] == "R"][0]
        r.update(distance="5", expected_tolerance="1", margin="12")
    c0("margin_restated", margin, "plant_margin")
    def ezero(d):
        r = [x for x in d["plants"] if x["class"] == "E"][0]
        r.update(distance="0")
    c0("e_zero_distance", ezero, "plant_e_zero")
    # Reading 2, item 9: expected_count is a decimal string of at least one (an expectation for a stochastic row).
    def ec(v):
        def m(d):
            r = [x for x in d["plants"] if x["class"] == "E"][0]
            r.update(expected_count=v)
        return m
    c0("expected_count_integer", ec(1), "plant_e_zero")
    c0("expected_count_below_one", ec("0.5"), "plant_e_zero")
    c0("expected_count_expectation", ec("2047.9"), accept=True)
    # Reading 2, item 8: an accuracy at the floor 5e-39 of max(scale, |value|) is admitted where it lies above
    # the bound times the scale (an arm 4 voltage that has barely moved), and nothing above both.
    lim4 = REF.accuracy_limit(4, Decimal(1), Decimal("1e9"))
    lim3 = REF.accuracy_limit(3, Decimal(1), Decimal(1))
    c.expect("the accuracy limit takes the floor where it is higher", lim4 == Decimal("5e-30") and
             lim3 == Decimal("1e-38"), (str(lim4), str(lim3)))
    def acc(d):
        s = S(d, "jt-La", "theta")
        s["accuracy"][2] = F.s40(D(s["scale"][2]) * Decimal("1e-30"))
    c0("accuracy", acc, "accuracy")
    c0("constant", lambda d: d["constants"].update(N_A="6.022e23"), "constants")
    # Arm 4.
    from . import laws as L
    wW = fab.reg.worlds["jt-W"]
    res0 = L.root_pools(wW, ZERO, wW.segments[0].torque)
    t0m = L.root_terms_with_magnitudes(res0, wW.lam)
    def start_up(d):
        st = d["cases"]["jt-W"]["start"]
        st["j_star"] = F.s40(D(st["j_star"]) + Decimal("1e-20") * t0m["j_star"][1])
    c0("start_raised", start_up, "start")
    ms = doc0["cases"]["jt-W"]["max_state"]["j_plus"]
    resm = L.root_pools(wW, D(ms["m"]), wW.segments[ms["segment"]].torque)
    tm = L.root_terms_with_magnitudes(resm, wW.lam)
    def max_up(d):
        mx = d["cases"]["jt-W"]["max"]
        mx["j_plus"] = F.s40(D(mx["j_plus"]) + Decimal("1e-20") * tm["j_plus"][1])
    c0("max_raised", max_up, "max_state_term")
    lock_seg = [s.index for s in wW.segments if s.lock == 1][0]
    c0("max_state_lock", lambda d: d["cases"]["jt-W"]["max_state"]["j_plus"].update(segment=lock_seg), "max_state_lock")
    def m_out(d):
        e_ = d["cases"]["jt-W"]["max_state"]["j_plus"]
        e_["m"] = F.s40(D(e_["m"]) + Decimal("1e-3"))
    c0("max_state_range", m_out, "max_state_range")
    def w_low(d):
        mx = d["cases"]["jt-W"]["max"]
        mx["w"] = F.s40(D(mx["w"]) / 2)
    c0("max_w_low", w_low, "max_lower")
    def mv(d):
        mx = d["cases"]["jt-W"]["max"]
        mx["m_variation"] = F.s40(D(mx["m_variation"]) * Decimal("1.1"))
    c0("m_variation", mv, "m_variation")
    # Accepted: max.w below the |w| a lock output would give (the base reference already is), and a maximum on an
    # output published one unit in its 40th digit below the value formed there.
    tau_l = D(wW.torque.value_at(Fraction(9, 4)))  # the torque in force inside the lock
    w_lock = wW.Theta * abs(tau_l) / wW.kBT
    c.expect("the base max.w lies below a lock output's |w|", D(doc0["cases"]["jt-W"]["max"]["w"]) < w_lock,
             (doc0["cases"]["jt-W"]["max"]["w"], str(w_lock)))
    c0("max_w_below_lock", None, accept=True)
    def one_unit(d):
        mx = d["cases"]["jt-W"]["max"]
        v = D(mx["j_star"])
        mx["j_star"] = F.s40(v - __import__("judge.dec", fromlist=["x"]).unit40(v))
    c0("max_one_unit_below", one_unit, accept=True)
    return c


def t17(tmp):
    c = Case("T17 C6.3's band, and its retry over 2M lanes")
    fab, ents = base(tmp)
    lanes = ents["jt-Ga"]["lanes"]
    f = [x + 4 for x in lanes["forward"]]
    ents["jt-Ga"]["lanes"] = F.lanes_from_counts(fab.reg.worlds["jt-Ga"], f, lanes["reverse"])
    root = write_set(run_dir(tmp, "t17"), fab, ents)
    J = judge(fab, root)
    zf = [e for e in J.entries if e.owner == "jt-Ga" and e.readout == "z_mean forward"][0]
    c.expect("z_mean forward placed in (4.5, 6]: inconclusive", zf.outcome == C.INCONC, str(zf.z))
    c.expect("the retry owed", J.retry_owed() == ["jt-Ga retry"], J.retry_owed())
    rrun = fab.reg.retry_run("jt-Ga")
    rent = fab.entry(rrun)
    F.write_table(os.path.join(root, "table-retry"), "table_arm6.json", F.table_doc({rrun.name: rent}, 6))
    J2 = judge(fab, root, owed={rrun.name: "jt-Ga"}, final=True)
    zs = [e for e in J2.entries if e.owner == "jt-Ga" and e.crit == "C6.3"]
    c.expect("every Z entry formed again over the 2M lanes, and passed",
             len(zs) == 7 and all(e.outcome == C.PASS for e in zs), [(e.readout, str(e.z)) for e in zs])
    c.expect("arm 6 passes", J2.arm_verdict(6)[0] == C.PASS, J2.arm_verdict(6))
    return c


def t18(tmp):
    c = Case("T18 the plants' scoring, one fabricated plant for each outcome")
    fab, ents = base(tmp)
    J = go(fab, ents, tmp, "t18-base")
    c.expect("caught by a named series (P4)", J.plant_scores["P4"].outcome == P.CAUGHT)
    c.expect("P14 caught by its error and its order outside [1.5, 2.5]", J.plant_scores["P14"].outcome == P.CAUGHT,
             J.plant_scores["P14"].places)
    fab, ents = base(tmp)
    _plant_stop(ents, "P1 jt-Lz h=0.03125", "check", "rotor_energy ledger: residual 5.000000e-4 pJ, tolerance "
                "1.000000e-8 pJ; further fields", 0.5)
    J = go(fab, ents, tmp, "t18-stop")
    c.expect("caught by a stop with M1 and M2 (P1)", J.plant_scores["P1"].outcome == P.CAUGHT,
             J.plant_scores["P1"].places)
    fab, ents = base(tmp)
    ents["P4 jt-La h=0.03125"] = fab.entry(fab.reg.runs["P4 jt-La h=0.03125"])
    J = go(fab, ents, tmp, "t18-notcaught")
    c.expect("not caught, completing with every named entry passing", J.plant_scores["P4"].outcome == P.NOT_CAUGHT)
    reqs, _ = summary(J)
    c.expect("a plant not caught fails its request", reqs["FR-62"]["verdict"] == C.FAIL)
    # A Z plant at |z| <= 6: each register world read against a reference whose next world's block is its own.
    fab, ents = base(tmp)
    ref = copy.deepcopy(c0_of(fab))
    ref.register["jt-Gb"] = copy.deepcopy(ref.register["jt-Ga"])
    J = go(fab, ents, tmp, "t18-z", ref=ref)
    z = J.plant_scores["P21"].places[0]
    c.expect("not caught, a Z plant at |z| <= 6", z["outcome"] == P.NOT_CAUGHT and J.plant_scores["P21"].outcome ==
             P.NOT_CAUGHT, z)
    # A one-step S plant between tau' and tau (P7 on n_P), scored with tau' where owed, with tau where not.
    K = Decimal("0.5")
    h2, h3 = Decimal("0.0625"), Decimal("0.03125")
    c1 = K * h2 * h2 + 8 * K * (h2 * h2 - h3 * h3)
    fab, ents = base(tmp)
    _t6_set(fab, ents, c1)
    rrun = fab.reg.retry_run("jt-W")
    rent = {rrun.name: fab.entry(rrun, c=pool_c(0.015625, K))}
    root = write_set(run_dir(tmp, "t18-s-first"), fab, ents)
    Jf = judge(fab, root)
    root2 = write_set(run_dir(tmp, "t18-s-final"), fab, ents, retry_entries=rent)
    Jr = judge(fab, root2, owed={rrun.name: "jt-W"}, final=True)
    tau = Jf.honest_tau(fab.reg.worlds["jt-W"], "n_P")
    taup = Jr.honest_tau(fab.reg.worlds["jt-W"], "n_P")
    c.expect("tau' is below tau", taup is not None and tau is not None and taup < tau, (str(taup), str(tau)))
    delta = (tau + taup) / 2
    for tag, owed, want in (("owed (tau')", True, P.CAUGHT), ("not owed (tau)", False, P.NOT_CAUGHT)):
        fab, ents = base(tmp)
        _t6_set(fab, ents, c1)
        e = ents["P7 jt-W h=0.03125"]
        hon = fab.entry(fab.reg.runs["P7 jt-W h=0.03125"], c=pool_c(0.03125, K))
        e["series"]["n_P"] = [float(D(v) + (delta if i > 0 else 0)) for i, v in enumerate(hon["series"]["n_P"])]
        if owed:
            J = go(fab, ents, tmp, "t18-s-" + tag[:3], retry_entries=rent, owed={rrun.name: "jt-W"}, final=True)
        else:
            J = go(fab, ents, tmp, "t18-s-" + tag[:3])
        got = J.plant_scores["P7"].places[0]["series"].get("n_P")
        c.expect("a one-step S plant between tau' and tau, %s: %s" % (tag, want), got == want, (got, str(delta)))
    fab, ents = base(tmp)
    ents["jt-La h=0.03125"]["source"]["checkout_dirty"] = True
    J = go(fab, ents, tmp, "t18-honest-refused")
    c.expect("unscorable, its honest run refused", J.plant_scores["P4"].places[0]["outcome"] == P.UNSCORABLE,
             J.plant_scores["P4"].places)
    fab, ents = base(tmp)
    refuse(ents["P4 jt-La h=0.03125"], "harness", "a crash", None)
    J = go(fab, ents, tmp, "t18-harness")
    c.expect("unscorable, its run refused harness with no clause", J.plant_scores["P4"].places[0]["outcome"] ==
             P.UNSCORABLE, J.plant_scores["P4"].places)
    fab, ents = base(tmp)
    ents["P4 jt-La h=0.03125"]["source"]["checkout_dirty"] = True
    J = go(fab, ents, tmp, "t18-prov-caught")
    c.expect("a plant run with a provenance fault: its catch unscorable",
             J.plant_scores["P4"].places[0]["outcome"] == P.UNSCORABLE, J.plant_scores["P4"].places)
    fab, ents = base(tmp)
    ents["P4 jt-La h=0.03125"] = fab.entry(fab.reg.runs["P4 jt-La h=0.03125"])
    ents["P4 jt-La h=0.03125"]["source"]["checkout_dirty"] = True
    J = go(fab, ents, tmp, "t18-prov-notcaught")
    c.expect("a plant run with a provenance fault: its not caught standing",
             J.plant_scores["P4"].outcome == P.NOT_CAUGHT, J.plant_scores["P4"].places)
    return c


def t0s(tmp):
    c = Case("T0s the structure-only scan of a fabricated sample: no fault, every entry kind found")
    fab, ents = base(tmp)
    refuse(ents["jt-Lz h=0.125"], "domain", "a value outside its domain", None)
    refuse(ents["jt-L1 h=0.125"], "check", "rotor_energy ledger: residual 1.000e-3 pJ, tolerance 1.000e-8 pJ", 0.25)
    refuse(ents["jt-H h=0.125"], "definition", "a declaration not supported", None)
    ents["jt-H h=0.125"].update(t=[], series={})  # a refusal at parse has no rows (TABLE.md 5)
    refuse(ents["jt-Z h=0.125"], "harness", "a crash", None)
    rrun = fab.reg.retry_run("jt-W")
    root = write_set(run_dir(tmp, "t0s"), fab, ents, retry_entries={rrun.name: fab.entry(rrun)})
    rep = T.structure_scan(root)
    c.expect("no fault", not rep["faults"], rep["faults"][:5])
    want = {"a completed register run (arm 6)", "a completed finite-pool run (arm 4)", "a completed turned rotor",
            "a completed free rotor", "a refused run of kind domain", "a refused run of kind definition",
            "a refused run of kind check", "a refused run of kind harness", "a stopped run", "the restart",
            "a plant with its host_patch", "the retry folder"}
    c.expect("every entry kind found", want <= set(rep["kinds"]), sorted(want - set(rep["kinds"])))
    bad = copy.deepcopy(ents)
    bad["jt-La h=0.125"]["source"]["blas_threads"] = "1"
    bad["jt-La h=0.125"].pop("checks")
    root = write_set(run_dir(tmp, "t0s-bad"), fab, bad)
    rep = T.structure_scan(root)
    c.expect("a mistyped leaf and a missing key are found", len(rep["faults"]) >= 2, rep["faults"][:5])
    # The contract's structure beyond the leaf types, each fault found with its key path.
    bad = copy.deepcopy(ents)
    bad["jt-H h=0.125"]["inputs"]["rotor"]["drag"]["per"] = "rpm"
    bad["jt-H h=0.125"]["t"] = [0.0]
    bad["jt-L1 h=0.125"]["refusal"]["message"] = "a ledger failed"
    bad["jt-La h=0.125"]["inputs"]["ion"]["held"] = 1
    bad["jt-La h=0.125"]["series"].pop("kinetic_heat")
    bad["jt-La h=0.125"]["execution"]["energy_check"]["other"] = {"k": 1}
    bad["jt-Ga"]["step_s"] = 0.5
    root = write_set(run_dir(tmp, "t0s-contract"), fab, bad)
    rep = T.structure_scan(root)
    want = ["runs.jt-H h=0.125.inputs.rotor.drag.per", "runs.jt-H h=0.125.t:", "runs.jt-L1 h=0.125.refusal.message",
            "runs.jt-La h=0.125.inputs.ion.held", "runs.jt-La h=0.125.series.kinetic_heat",
            "runs.jt-La h=0.125.execution.energy_check.other", "runs.jt-Ga.step_s"]
    for w in want:
        c.expect("found with its key path: %s" % w, any(w in f for f in rep["faults"]), rep["faults"][:8])
    return c


def _all_pass(c, J, tag):
    bad = [e.as_dict() for e in J.entries if e.outcome != C.PASS]
    c.expect("%s: every honest entry passes" % tag, not bad, bad[:3])
    reqs, arms = summary(J)
    c.expect("%s: every arm passes" % tag, all(v == C.PASS for v in arms.values()), arms)
    c.expect("%s: every plant is caught" % tag, all(s.outcome == P.CAUGHT for s in J.plant_scores.values()),
             {p: s.places for p, s in J.plant_scores.items() if s.outcome != P.CAUGHT})


def t0d(tmp):
    c = Case("T0d a decimal grid (steps 0.1, 0.025, 0.02, 0.005): the base set's outcomes, registered and rehearsal")
    fab = F.Fab(os.path.join(tmp, "dec"), grid_name="decimal")
    ref = REF.run_c0(fab.ref_path, 0, fab.reg, "registered", places=fab.places)
    c.expect("C0 accepts the decimal-grid reference (registered places)", ref.ok, ref.refusals[:3])
    ents = honest_entries(fab)
    J = judge(fab, write_set(run_dir(tmp, "reg"), fab, ents), ref=ref)
    _all_pass(c, J, "registered layout")
    refi = REF.run_c0(fab.ref_path, 0, fab.reg, "invented")
    c.expect("C0 accepts it in the invented mode (places from its rows)", refi.ok, refi.refusals[:3])
    J = judge(fab, write_set(run_dir(tmp, "reh"), fab, ents, rehearsal=True), rehearsal=True, ref=refi)
    _all_pass(c, J, "rehearsal layout")
    c.expect("the retry's name takes the literal", fab.reg.retry_name("jt-W") == "jt-W h=0.0125 retry",
             fab.reg.retry_name("jt-W"))
    return c


def t0r(tmp):
    from . import plantdefs as PD
    c = Case("T0r the registered inputs' structure, no value computed: places, checks, planted series, lookups")
    reg = Registry(REGISTERED_INPUTS)
    rows = {a: len(PD.expected_rows(reg, a, "registered", [])) for a in (3, 4, 5, 6)}
    c.expect("plant rows per arm 27, 15, 14 and 10", rows == {3: 27, 4: 15, 5: 14, 6: 10}, rows)
    chk = {a: len(REF.required_checks(reg.worlds_of_arm(a))) for a in (3, 4, 5, 6)}
    c.expect("checks per file 98, 10, 11 and 5", chk == {3: 98, 4: 10, 5: 11, 6: 5}, chk)
    c.expect("check 7 for S alone", [n for a in (3,) for n in REF.required_checks(reg.worlds_of_arm(a))
                                     if n.startswith("7 ")] == ["7 S"])
    pl = sorted((p, w, float(h), len(s)) for a in (3, 4, 5, 6) for p, w, h, s in PD.expected_planted(reg, a, "registered", []))
    want = sorted([("P2", "Z-h", 0.0625, 7), ("P4", "L2-h", 0.00390625, 7), ("P6", "H", 0.0625, 7),
                   ("P9", "L2-0", 0.00390625, 1), ("P7", "W4a", 0.0078125, 3), ("P14", "W4a", 0.03125, 3),
                   ("P14", "W4a", 0.015625, 3), ("P14", "W4a", 0.0078125, 3), ("P4", "T5c", 0.00390625, 8),
                   ("P6", "T5f", 0.00390625, 4)])
    c.expect("planted series places", pl == want, pl)
    rr = reg.runs["W4a h=0.015625 restart"]
    c.expect("the restart's twin", reg.twin_of(rr).name == "W4a h=0.015625" and rr.restart_time == 2)
    order = [w.name for w in sorted(reg.worlds_of_arm(6), key=lambda w: (-w.affinity, w.name))]
    c.expect("P21's order G6a, G6b, G6c (then G6a)", order == ["G6a", "G6b", "G6c"], order)
    for pid, places in PD.REGISTERED_PLACES.items():
        for wn, st in places:
            w = reg.worlds.get(wn)
            ok = w is not None and (st in (None, "triple") or reg.honest_run_for(w, Fraction(st)) is not None)
            c.expect("%s's place %s %s is a registered honest run" % (pid, wn, st), ok)
    c.expect("the retry names", sorted(reg.all_retry_names()) == ["G6a retry", "G6b retry", "G6c retry",
                                                                    "W4a h=0.00390625 retry", "W4b h=0.00390625 retry"])
    eng = sorted((r.plant, r.world.name, float(r.h)) for r in reg.plant_runs())
    c.expect("the eleven engine plant runs", len(eng) == 11, eng)
    # The class rule with reading 1's item 2 against SPEC section 4's own enumeration, on every registered entry.
    n, diff = 0, []
    for w in reg.worlds.values():
        if w.is_register:
            continue
        for s in w.series:
            for tf, _ in w.outputs:
                n += 1
                if w.entry_class(s, tf) != _spec4_class(w, s, tf):
                    diff.append((w.name, s, float(tf)))
    c.expect("every registered entry's class is SPEC section 4's (%d entries)" % n, n == 9278 and not diff, diff[:5])
    return c


def _spec4_class(w, series, tf):
    """SPEC.md section 4's enumeration, written out as the text gives it."""
    if series in ("theta", "drag_heat", "external_work", "population_work", "kinetic_heat", "forward",
                  "reverse") and tf == 0:
        return "E"
    if series == "external_work":
        t1 = w.first_nonzero_torque()
        if t1 is None or tf <= t1:
            return "E"
    if series == "drag_heat" and w.drag_value == 0:
        return "E"
    if series == "omega" and (w.locked_at(tf) or (not w.turned and w.torque_at(tf) == 0)):
        return "E"
    if w.arm == 4:
        return "R" if tf == 0 else "S"
    return "R"


def t0a(tmp):
    c = Case("T0a per-arm reference files: C0 with arms 3 to 6, and the judgement with a reference per world")
    fab, ents = base(tmp)
    refs = {}
    for arm in (3, 4, 5, 6):
        p = os.path.join(tmp, "reference_arm%d.json" % arm)
        F.write_json(p, F.make_reference(fab.reg, arm=arm, places=fab.places))
        r = REF.run_c0(p, arm, fab.reg, "registered", places=fab.places)
        c.expect("C0 accepts the arm %d file" % arm, r.ok, r.refusals[:3])
        for w in fab.reg.worlds_of_arm(arm):
            refs[w.name] = r
    J = judge(fab, write_set(run_dir(tmp, "t0a"), fab, ents), refs=refs)
    _all_pass(c, J, "per-arm references")
    return c


def _lambert_w(z):
    """The principal branch of Lambert's W for z > 0, by Halley's iteration in decimal."""
    w = (1 + z).ln()
    for _ in range(200):
        ew = w.exp()
        f = w * ew - z
        wn = w - f / (ew * (w + 1) - (w + 2) * f / (2 * w + 2))
        if abs(wn - w) <= abs(wn) * Decimal("1e-85"):
            return wn
        w = wn
    return w


def t0i(tmp):
    from . import laws as L
    c = Case("T0i independent anchors for the laws, and the tolerances' size at 0.9 and 1.1 of their bounds")
    fab, ents = base(tmp)
    doc = fab.ref_doc
    reg = fab.reg
    # Detailed balance and the books, on the fabricated reference, by LAWS.md 2 and 4 written out here.
    for wn in ("jt-La", "jt-Lz", "jt-L1", "jt-Z", "jt-S", "jt-H", "jt-C"):
        w = reg.worlds[wn]
        segs = doc["cases"][wn]["segments"]
        for k, sd in enumerate(segs):
            jp, jm, X = D(sd["j_plus"]), D(sd["j_minus"]), D(sd["X"])
            c.expect("%s seg %d: j+/j- = e^(-X)" % (wn, k), abs(jp / jm - (-X).exp()) <= Decimal("1e-35") * (jp / jm))
        last = len(w.outputs) - 1
        tot = {"x": ZERO}
        RT = w.kBT * Decimal("1e-9") * L.N_F
        xd = (w.cN0 / w.cP0).ln()
        drawn = ZERO
        for k, sd in enumerate(segs):
            ov = fdec(w.torque_segments[k].overlap(w.end))
            J_ = (D(sd["j_plus"]) - D(sd["j_minus"])) * D(w.N_r) / L.N_F
            drawn += -RT * J_ * xd * ov
        v = {s: D(doc["worlds"][wn]["series"][s]["value"][last]) for s in w.series}
        sc = sum(D(doc["worlds"][wn]["series"][s]["scale"][last]) for s in w.series if s != "omega")
        c.expect("%s: W_p + W_x = D" % wn, abs(v["population_work"] + v["external_work"] - v["drag_heat"])
                 <= Decimal("1e-35") * sc)
        c.expect("%s: -RT J x t + W_x = Q_k + D" % wn, abs(drawn + v["external_work"] - v["kinetic_heat"]
                                                          - v["drag_heat"]) <= Decimal("1e-35") * (sc + abs(drawn)))
    # The root against LAWS.md 3's closed forms at lambda = 0 and 1 (Lambert's W).
    for wn, lam in (("jt-Lz", 0), ("jt-L1", 1)):
        w = reg.worlds[wn]
        bp = w.kappa * w.cP0 * L.N_F / w.N_r
        bm = w.kappa * w.cN0 * L.N_F / w.N_r
        r = w.Theta * w.Theta * w.gamma / w.kBT
        w0 = ZERO
        if lam == 0:
            j = bp - _lambert_w(r * bm * (w0 + r * bp).exp()) / r
        else:
            j = _lambert_w(r * bp * (r * bm - w0).exp()) / r - bm
        js = L.solve_root(bp, bm, D(lam), w0, r)["j_star"]
        c.expect("%s: the root meets the closed form at lambda = %d" % (wn, lam), abs(js - j) <= Decimal("1e-45") * abs(j),
                 (str(js), str(j)))
    # C3.1 at 0.9 and 1.1 of e_theta, written out from CRITERIA.md 1 and LAWS.md 9.1 (L_br 60, c+- 16 filed).
    sd = doc["cases"]["jt-La"]["segments"][0]
    jf, fp, js, jp, jm = (D(sd[k]) for k in ("j_free", "f_prime", "j_star", "j_plus", "j_minus"))
    ej = Decimal(2) ** -60 * abs(jf) * fp + U * (4 * abs(js) + 36 * jp + 36 * jm)
    w = reg.worlds["jt-La"]
    i = [k for k, (tf, _) in enumerate(w.outputs) if tf == Fraction(1, 2)][0]
    ser = doc["worlds"]["jt-La"]["series"]["theta"]
    yref, a, s_ = D(ser["value"][i]), D(ser["accuracy"][i]), D(ser["scale"][i])
    e_theta = Decimal("0.5") * w.Theta * ej + 32 * (4 + 1) * U * s_ + a
    for f_, want in ((Decimal("0.9"), C.PASS), (Decimal("1.1"), C.FAIL)):
        fab2, ents2 = base(tmp)
        set_series(ents2["jt-La h=0.125"], "theta", 0.5, float(yref + f_ * e_theta))
        J = go(fab2, ents2, tmp, "t0i-c31-%s" % f_)
        got = [e for e in J.entries if e.owner == "jt-La h=0.125" and e.crit == "C3.1" and e.readout == "theta"
               and e.time == 0.5][0]
        c.expect("C3.1 at %s of e_theta: %s" % (f_, want), got.outcome == want and abs(got.tol - e_theta) <=
                 Decimal("1e-30") * e_theta, (got.outcome, str(got.tol), str(e_theta)))
    # C4.2's material at 0.9 and 1.1 of K4 (S + 1) u (n_P0 + n_N0), K4 = 64 + 16 + 16.
    w = reg.worlds["jt-W"]
    bound = Decimal(96) * (128 + 1) * U * (w.nP0 + w.nN0)
    for f_, want in ((Decimal("0.9"), C.PASS), (Decimal("1.1"), C.FAIL)):
        fab2, ents2 = base(tmp)
        e = ents2["jt-W h=0.03125"]
        nP0, nN0, nN4 = (D(get_series(e, s, t)) for s, t in (("n_P", 0.0), ("n_N", 0.0), ("n_N", 4.0)))
        set_series(e, "n_P", 4.0, float(nP0 + nN0 - nN4 + f_ * bound))
        J = go(fab2, ents2, tmp, "t0i-c42-%s" % f_)
        got = [x for x in J.entries if x.owner == "jt-W h=0.03125" and x.readout == "material" and x.time == 4.0][0]
        c.expect("C4.2 material at %s of its bound: %s" % (f_, want), got.outcome == want and got.tol == bound,
                 (got.outcome, str(got.stat), str(got.tol), str(bound)))
    # C6.2 at 0.9 and 1.1 of e_b = 16 (n+ + n- + 1) u (|A| + |w|), lane 0 of jt-Ga.
    for f_, want in ((Decimal("0.9"), C.PASS), (Decimal("1.1"), C.FAIL)):
        fab2, ents2 = base(tmp)
        ln = ents2["jt-Ga"]["lanes"]
        fw, rv = ln["forward"][0], ln["reverse"][0]
        eb = 16 * (fw + rv + 1) * U * (3 + 1)
        ln["reservoir_work"][0] = float(2 * (fw - rv) + f_ * eb)
        J = go(fab2, ents2, tmp, "t0i-c62-%s" % f_)
        got = [x for x in J.entries if x.owner == "jt-Ga" and x.crit == "C6.2" and x.readout == "reservoir_work"][0]
        c.expect("C6.2 at %s of e_b: %s" % (f_, want), got.outcome == want, (got.outcome, str(got.stat), str(eb)))
    return c


def t0n(tmp):
    from . import __main__ as CLI
    c = Case("T0n the format-sample notes: every note's lines refused, and a malformed line stops the judgement")
    spec_reg = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "spec")
    first = os.path.join(spec_reg, "FORMAT-SAMPLE-SHA256SUMS-2026-11-29")
    with open(first, "rb") as fh:
        first_raw = fh.read()
    good2 = "".join("%s  table/table_arm%d.json\n" % (hashlib.sha256(("x%d" % k).encode()).hexdigest(), k)
                    for k in (3, 4))

    def spec_with(second, name="FORMAT-SAMPLE-SHA256SUMS-2026-11-29-2"):
        d = os.path.join(tmp, "spec-%d" % len(os.listdir(tmp)) if os.path.isdir(tmp) else "spec-0")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "FORMAT-SAMPLE-SHA256SUMS-2026-11-29"), "wb") as fh:
            fh.write(first_raw)
        if second is not None:
            with open(os.path.join(d, name), "wb") as fh:
                fh.write(second if isinstance(second, bytes) else second.encode())
        return d

    os.makedirs(tmp, exist_ok=True)
    # The branch's own notes, whatever the lead has filed: each read whole, all their lines refused together.
    files, shas = notes.format_sample_notes(spec_reg)
    names = sorted(f for f in os.listdir(spec_reg) if f.startswith("FORMAT-SAMPLE-SHA256SUMS-"))
    names += sorted(f for f in os.listdir(spec_reg) if f.startswith("FORMAT-SAMPLE-REGENERATED-SHA256SUMS-"))
    want = {}
    union = set()
    for nm in names:
        with open(os.path.join(spec_reg, nm), encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        want[nm] = len(lines)
        union |= {ln.split("  ", 1)[0] for ln in lines}
    c.expect("the branch's notes are read, every line of each, all refused together",
             [f for f, _ in files] == names and all(n == want[f] for f, n in files) and shas == union and
             "FORMAT-SAMPLE-SHA256SUMS-2026-11-29" in names, files)
    first_shas = {ln.split("  ", 1)[0] for ln in first_raw.decode("utf-8").splitlines()}
    files, shas2 = notes.format_sample_notes(spec_with(good2))
    c.expect("a second note of the same date is read beside the first, and both notes' lines are refused",
             [f for f, _ in files] == ["FORMAT-SAMPLE-SHA256SUMS-2026-11-29", "FORMAT-SAMPLE-SHA256SUMS-2026-11-29-2"]
             and first_shas <= shas2 and len(shas2) == len(first_shas) + 2, files)
    files, _ = notes.format_sample_notes(spec_with(good2, "FORMAT-SAMPLE-REGENERATED-SHA256SUMS-2026-11-30"))
    c.expect("the regenerated sample's note is read", "FORMAT-SAMPLE-REGENERATED-SHA256SUMS-2026-11-30" in
             [f for f, _ in files], files)
    h = hashlib.sha256(b"y").hexdigest()
    bad = {
        "one space": (good2 + "%s table/table_arm5.json\n" % h, 3),
        "uppercase hex": ("%s  table/table_arm5.json\n" % h.upper() + good2, 1),
        "sha256sum -b's '*'": (good2 + "%s *table/table_arm5.json\n" % h, 3),
        "a blank line": (good2.replace("\n", "\n\n", 1), 2),
        "a trailing space": (good2 + "%s  table/table_arm5.json \n" % h, 3),
        "not utf-8": (b"\xff\xfe" + good2.encode(), 0),
    }
    for desc, (text, line) in bad.items():
        try:
            notes.format_sample_notes(spec_with(text))
            got = None
        except notes.NoteRefused as exc:
            got = exc.problems
        c.expect("%s: refused, naming the file and line %d" % (desc, line),
                 got == [("FORMAT-SAMPLE-SHA256SUMS-2026-11-29-2", line, got[0][2])] if got else False, got)
    files, _ = notes.format_sample_notes(spec_with("not a line\n", "FORMAT-SAMPLE-2-SHA256SUMS-2026-11-29"))
    c.expect("a file outside the two patterns is not read", [f for f, _ in files] ==
             ["FORMAT-SAMPLE-SHA256SUMS-2026-11-29"], files)
    # The judgement stops before any table is read, and records the file and the line.
    fab, ents = base(tmp)
    refs = os.path.join(tmp, "refs")
    os.makedirs(refs, exist_ok=True)
    shutil.copy(fab.inputs_path, os.path.join(refs, "inputs_invented.json"))
    shutil.copy(fab.ref_path, os.path.join(refs, "reference_invented.json"))
    spec = spec_with(good2 + "%s table/table_arm5.json\n" % h)
    shutil.copy(os.path.join(fab.spec, F.CONST_NAME), os.path.join(spec, F.CONST_NAME))
    root = write_set(run_dir(tmp, "t0n-tables"), fab, ents, rehearsal=True)
    out = os.path.join(tmp, "t0n-out")
    called = []
    real = CLI.T.read_tables

    def trap(*a, **k):
        called.append(True)
        return real(*a, **k)
    CLI.T.read_tables = trap
    try:
        rc = CLI.main(["judge", "--rehearsal", "--references", refs, "--spec", spec, "--strings", fab.strings_path,
                       "--tables", root, "--out", out])
    finally:
        CLI.T.read_tables = real
    with open(os.path.join(out, "judge_record.json")) as fh:
        rec = json.load(fh)
    c.expect("the judgement stops (exit 2) before any table is read", rc == 2 and not called, (rc, called))
    c.expect("the record names the file and the line", rec.get("notes") == [
        {"file": "FORMAT-SAMPLE-SHA256SUMS-2026-11-29-2", "line": 3, "reason": rec["notes"][0]["reason"]}]
             if rec.get("notes") else False, rec.get("notes"))
    return c


TESTS = [("T0", t0), ("T0s", t0s), ("T0n", t0n), ("T0d", t0d), ("T0r", t0r), ("T0a", t0a), ("T0i", t0i), ("T1", t1), ("T2", t2), ("T3", t3), ("T4", t4), ("T5", t5), ("T6", t6), ("T7", t7),
         ("T8", t8), ("T9", t9), ("T10", t10), ("T11", t11), ("T12", t12), ("T13", t13), ("T14", t14), ("T15", t15),
         ("T16", t16), ("T17", t17), ("T18", t18)]


def main(argv=None):
    use_context()
    p = argparse.ArgumentParser(prog="judge.selftest")
    p.add_argument("--tmp")
    p.add_argument("--only")
    p.add_argument("--keep", action="store_true")
    args = p.parse_args(argv)
    tmp = args.tmp or tempfile.mkdtemp(prefix="rotary-judge-selftest-")
    os.makedirs(tmp, exist_ok=True)
    only = set(args.only.split(",")) if args.only else None
    results = []
    for name, fn in TESTS:
        if only and name not in only:
            continue
        t0_ = time.time()
        try:
            case = fn(os.path.join(tmp, name))
        except Exception:
            case = Case(name)
            case.error = traceback.format_exc()
        dt = time.time() - t0_
        results.append(case)
        print("%s %s (%.1f s)" % ("PASS" if case.ok else "FAIL", case.name, dt))
        for desc, ok, got in case.checks:
            if not ok:
                print("    not as stated: %s: %s" % (desc, json.dumps(got, default=str)[:1500]))
        if case.error:
            print(case.error)
    n_ok = sum(1 for r in results if r.ok)
    print("%d of %d self-tests give their stated outcome" % (n_ok, len(results)))
    if not args.keep and not args.tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
