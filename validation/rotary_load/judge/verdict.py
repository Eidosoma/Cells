"""The judgement: every entry of every run, the retry (CRITERIA.md section 7), the plants, and the verdicts of
runs, arms and requests (section 8), with the record.

Verdict logic stands here alone. Fail dominates; nothing passes empty; a refused run cannot pass; a refused or
missing support run leaves its judged run at best inconclusive; the three cases where nothing is judged (a
departing echo, a format-sample table, an unregistered name) refuse their run and cap their arm.
"""

import itertools
from fractions import Fraction

from . import criteria as C
from . import jsonio
from . import plants as P
from .dec import dstr
from .plantdefs import REQUEST_ARMS, REQUEST_PLANTS, PLANT_ORDER

RETRY_KIND = "rotary-load retry owed, version 1"


def retry_owed_bytes(names):
    return jsonio.dumps_record({"kind": RETRY_KIND, "runs": sorted(names)})


def read_retry_owed(path):
    raw, res = jsonio.parse_file(path)
    if not res.ok or res.has_dups:
        raise ValueError("retry_owed.json does not parse or repeats a key")
    doc = jsonio.plain(res.obj)
    if not (isinstance(doc, dict) and doc.get("kind") == RETRY_KIND and isinstance(doc.get("runs"), list)):
        raise ValueError("retry_owed.json departs from its form")
    return doc["runs"], jsonio.sha256_bytes(raw)


class Judgement:
    def __init__(self, registry, refs, constants, strings, tables, mode, owed=None, retry_pass=False, places=None):
        """refs: {world name: Reference}; owed: {retry run name: world name} (the final pass), or None."""
        self.registry = registry
        self.refs = refs
        self.constants_result = constants
        self.consts = constants.constants
        self.strings = strings
        self.tables = tables
        self.mode = mode
        self.owed = owed or {}
        self.retry_pass = retry_pass
        self.places = places  # the record and mapping plants' places; None: CRITERIA.md 6.1's
        self.entries = []
        self.s_results = {}  # (world, series) -> {"first": SResult, "retry": SResult or None, "owed": bool}
        self.z_owed = set()
        self.flags = []
        self._held = {}
        self.plant_scores = {}

    # ----- context -----
    def ref_for(self, world):
        ref = self.refs.get(world.name)
        return ref if (ref is not None and ref.ok) else None

    def held_tol(self, world):
        if world.name not in self._held:
            ref = self.ref_for(world)
            self._held[world.name] = C.HeldTolerance(world, ref, self.consts) if ref is not None else None
        return self._held[world.name]

    def plant_rows(self):
        rows = []
        seen = set()
        for ref in self.refs.values():
            if ref is not None and id(ref) not in seen:
                seen.add(id(ref))
                rows.extend(ref.plants)
        return rows

    def honest_tau(self, world, series):
        sr = self.s_results.get((world.name, series))
        if sr is None:
            return None
        if sr.get("owed") and sr.get("retry") is not None and sr["retry"].tau is not None:
            return sr["retry"].tau
        return sr["first"].tau

    def add(self, entries, owner=None):
        for e in entries:
            if owner is not None:
                e.owner = owner
            self.entries.append(e)

    # ----- scoring -----
    def score(self):
        reg = self.registry
        units = self.strings.ledger_units
        names = [n for n in reg.order if reg.runs[n].role != "plant"] + sorted(self.owed)
        for name in names:
            run = reg.runs.get(name) or reg.retry_run(self.owed[name])
            for inst in self.tables.of(name):
                if inst.hard is not None:
                    continue
                self._score_run(run, inst, units)
        for w in reg.worlds_of_arm(4):
            self._score_S_world(w)
        for w in reg.worlds_of_arm(6):
            self._score_Z_world(w)
        self.plant_scores = P.PlantScorer(self).score_all()
        return self

    def _score_run(self, run, inst, units):
        w = run.world
        arm = w.arm
        ref = self.ref_for(w)
        if arm in (3, 5):
            self.add(C.score_rotor_entries(inst, run, ref, self.consts, self.held_tol(w)))
            if arm == 5:
                self.add(C.score_zero_segments(inst, run))
            self.add([C.score_D(inst, units, {3: "C3.3", 5: "C5.3"}[arm])])
        elif arm == 4:
            if run.role == "support":
                twin = self.registry.twin_of(run)
                tinsts = self.tables.of(twin.name) if twin else []
                owner = twin.name if twin else run.name
                for ti in tinsts:
                    if ti.hard is None:
                        self.add(C.score_restart(inst, ti, run, owner))
                if not [ti for ti in tinsts if ti.hard is None]:
                    self.add([C.Entry("C4.3", owner, "restart", None, "E", C.NOT_FORMED,
                                      detail="the twin is not there", inst=inst.id)])
                d = C.score_D(inst, units, "C4.4")
                d.owner = owner
                self.add([d])
                return
            self.add(C.score_rotor_entries(inst, run, ref, self.consts))
            self.add(C.score_identities(inst, run, ref, self.consts))
            self.add(C.score_lock(inst, run))
            self.add([C.score_D(inst, units, "C4.4")])
        elif arm == 6:
            self.add(C.score_register_E(inst, run))
            self.add(C.score_register_R(inst, run))
            self.add([C.score_D(inst, units, "C6.4")])

    def _views(self, runs):
        """Every combination of the runs' instances (each run in two places is judged in each)."""
        lists = []
        for r in runs:
            insts = [i for i in self.tables.of(r.name) if i.hard is None]
            if not insts:
                return []
            lists.append(insts)
        combos = list(itertools.islice(itertools.product(*lists), 64))
        return combos

    def _score_S_world(self, w):
        triple = self.registry.triple(w)
        ref = self.ref_for(w)
        retry_name = self.registry.retry_name(w.name)
        for s in w.series:
            if not C.compared_times(w, s, triple):
                continue
            owner = triple[-1].name if triple else w.name
            if len(triple) != 3:
                self.add([C.Entry("C4.1", owner, s, None, "S", C.NOT_FORMED, detail="no triple")])
                continue
            combos = self._views(triple)
            if not combos or ref is None:
                why = "the reference is refused" if ref is None else "a run of the triple is missing or not judged"
                self.add([C.Entry("C4.1", owner, s, None, "S", C.NOT_FORMED, detail=why)])
                self.s_results[(w.name, s)] = {"first": C.SResult(), "retry": None, "owed": False}
                continue
            first = None
            for views in combos:
                res = C.s_rule(w, s, list(views), triple, ref, self.consts)
                not_owed = any(v.judge_refused or C.stop_state(v, self.strings.ledger_units) != "completed"
                               for v in views)
                if res.owed and not_owed:
                    res.owed = False
                    res.detail = (res.detail or "") + "; not owed: a run of the entry is refused or stopped"
                if first is None or _worse(res.outcome, first.outcome):
                    first = res
                e = _s_entry(owner, s, res, views[-1].id)
                if res.owed:
                    e.owed = True
                self.entries.append(e)
            rec = {"first": first, "retry": None, "owed": first.owed}
            if first.owed and retry_name in self.owed:
                rrun = self.registry.retry_run(w.name)
                rinsts = [i for i in self.tables.of(retry_name) if i.hard is None]
                if rinsts:
                    # The owed entry is formed again on (h2, h3, h4), and the dropped coarse run judged.
                    self.entries[:] = [e for e in self.entries if not (e.crit == "C4.1" and e.readout == s
                                                                         and e.owner == owner and e.owed)]
                    runs4 = triple[1:] + [rrun]
                    for views in self._views(runs4):
                        res2 = C.s_rule(w, s, list(views), runs4, ref, self.consts)
                        if res2.outcome == C.INCONC:
                            res2.detail = "still inconclusive after the retry"
                        rec["retry"] = res2
                        self.entries.append(_s_entry(rrun.name, s, res2, views[-1].id, retry=True))
                        if res2.tau is not None:
                            for v1 in [i for i in self.tables.of(triple[0].name) if i.hard is None]:
                                ok, worst, bound, det = C.dropped_coarse(w, s, v1, triple[0], triple[0].h, rrun.h,
                                                                         res2.tau, ref)
                                self.entries.append(C.Entry(
                                    "C4.1", rrun.name, s + " (dropped coarse run)", None, "S",
                                    C.PASS if ok else C.FAIL, stat=worst, tol=bound,
                                    detail=det or "the pass covers h2 to h4; h1's claim is dropped", inst=v1.id))
            self.s_results[(w.name, s)] = rec

    def _score_Z_world(self, w):
        runs = self.registry.judged_runs_of_world(w)
        ref = self.ref_for(w)
        if not runs:
            return
        run = runs[0]
        insts = [i for i in self.tables.of(run.name) if i.hard is None]
        regref = ref.reg(w.name) if ref is not None else None
        if not insts or regref is None:
            self.add([C.Entry("C6.3", run.name, "Z", None, "Z", C.NOT_FORMED,
                              detail="the run or the reference is not there")])
            return
        retry_name = self.registry.retry_name(w.name)
        for inst in insts:
            counts, bad = C.lane_counts(inst, w.M)
            if counts is None:
                self.add([C.Entry("C6.3", run.name, "Z", None, "Z", C.REFUSED, detail="the counts are refused",
                                  inst=inst.id)])
                continue
            ents = C.score_register_Z(run.name, counts[0], counts[1], regref, w.affinity, inst=inst.id)
            stopped = inst.judge_refused or C.stop_state(inst, self.strings.ledger_units) != "completed"
            owed = any(e.owed for e in ents) and not stopped
            for e in ents:
                if e.owed and stopped:
                    e.owed = False
            if owed:
                self.z_owed.add(w.name)
            if owed and retry_name in self.owed:
                rinsts = [i for i in self.tables.of(retry_name) if i.hard is None]
                if rinsts:
                    rc, _ = C.lane_counts(rinsts[0], w.M)
                    if rc is not None:
                        # Every Z entry of the world formed again over the 2M lanes of both runs.
                        ents = C.score_register_Z(run.name, counts[0] + rc[0], counts[1] + rc[1], regref,
                                                  w.affinity, inst=inst.id, detail="over the 2M lanes of both runs")
                        for e in ents:
                            e.owed = False
            self.add(ents)

    # ----- the retry owed (first pass) -----
    def retry_owed(self):
        out = set()
        for (wname, s), rec in self.s_results.items():
            if rec.get("first") is not None and rec["first"].owed:
                out.add(self.registry.retry_name(wname))
        for wname in self.z_owed:
            out.add(self.registry.retry_name(wname))
        return sorted(out)

    # ----- verdicts -----
    def run_verdict(self, name):
        """CRITERIA.md section 8. A run's entries are those it owns; a support run's own entries (its D, and the
        restart's comparisons, which belong to its judged run) are read as well, so that its status counts."""
        insts = self.tables.of(name)
        ents = [e for e in self.entries if e.owner == name or e.run == name]
        if any(e.outcome == C.FAIL for e in ents):
            return C.FAIL
        if not insts:
            return "missing"
        if any(i.hard is not None for i in insts):
            return "refused"
        if any(e.outcome in (C.INCONC, C.REFUSED, C.NOT_FORMED) for e in ents) or not ents:
            return C.INCONC
        if any(i.judge_refused for i in insts):
            return C.INCONC
        return C.PASS

    def arm_runs(self, arm):
        reg = self.registry
        names = [n for n in reg.order if reg.runs[n].arm == arm and reg.runs[n].role in ("judged", "support")]
        names += [n for n, w in sorted(self.owed.items()) if reg.worlds[w].arm == arm]
        return names

    def arm_verdict(self, arm):
        reasons = []
        vs = {n: self.run_verdict(n) for n in self.arm_runs(arm)}
        if any(v == C.FAIL for v in vs.values()):
            return C.FAIL, ["a judged run fails"]
        for n, v in vs.items():
            if v != C.PASS:
                reasons.append("%s: %s" % (n, v))
        if arm in self.tables.capped_arms:
            reasons.append("its table holds an entry under an unregistered name")
        formed = [e for e in self.entries if self.registry_arm_of(e.owner) == arm
                  and e.outcome in (C.PASS, C.FAIL, C.INCONC)]
        if not formed:
            reasons.append("no judged entry formed")
        if arm in (3, 4, 5) and not self.constants_result.valid:
            reasons.append("the engine constants note is refused: entries formed at the ceilings")
        refused_refs = {r.path for wn, r in self.refs.items() if r is not None and not r.ok
                        and self.registry.worlds[wn].arm == arm}
        missing_refs = [wn for wn, w in self.registry.worlds.items() if w.arm == arm and self.refs.get(wn) is None]
        if refused_refs or missing_refs:
            reasons.append("its reference is refused or missing")
        return (C.INCONC if reasons else C.PASS), reasons

    def registry_arm_of(self, name):
        r = self.registry.runs.get(name)
        if r is not None:
            return r.arm
        w = self.owed.get(name)
        return self.registry.worlds[w].arm if w else None

    def request_verdicts(self):
        out = {}
        arms = {a: self.arm_verdict(a) for a in (3, 4, 5, 6)}
        for req in ("FR-61", "FR-62"):
            lines = {a: arms[a][0] for a in REQUEST_ARMS[req]}
            pls = {p: self.plant_scores[p].outcome for p in REQUEST_PLANTS[req]}
            if any(v == C.FAIL for v in lines.values()) or any(v == P.NOT_CAUGHT for v in pls.values()):
                v = C.FAIL
            elif all(v == C.PASS for v in lines.values()) and all(v == P.CAUGHT for v in pls.values()):
                v = C.PASS
            else:
                v = C.INCONC
            out[req] = {"verdict": v, "lines": {str(a): l for a, l in lines.items()}, "plants": pls}
        return out, arms

    # ----- the record -----
    def record(self, extra=None):
        reqs, arms = self.request_verdicts()
        runs = {}
        for name in list(self.registry.order) + sorted(self.owed):
            insts = self.tables.of(name)
            runs[name] = {
                "verdict": self.run_verdict(name),
                "instances": [{"id": i.id, "status": i.status, "refusal": i.refusal, "faults": i.faults,
                               "hard": i.hard, "unscorable": i.unscorable, "flags": i.flags} for i in insts],
            }
        rec = {
            "kind": "rotary-load judge record, version 1",
            "mode": self.mode,
            "constants": self.consts.describe(),
            "constants_note": {"valid": self.constants_result.valid, "refusals": self.constants_result.refusals},
            "strings_note": {"valid": self.strings.valid, "present": self.strings.present,
                             "refusals": self.strings.refusals, "sha256": self.strings.sha256},
            "tables": [t.describe() for t in self.tables.tables],
            "missing": sorted(self.tables.missing),
            "unregistered": [i.name for i in self.tables.unregistered],
            "table_flags": self.tables.flags,
            "runs": runs,
            "entries": [e.as_dict() for e in self.entries],
            "s_entries": {"%s|%s" % k: {"first": _sres(v.get("first")), "retry": _sres(v.get("retry")),
                                        "owed": v.get("owed")} for k, v in sorted(self.s_results.items())},
            "plants": {p: self.plant_scores[p].as_dict() for p in PLANT_ORDER},
            "arms": {str(a): {"verdict": v[0], "reasons": v[1]} for a, v in arms.items()},
            "requests": reqs,
            "retry_owed": self.retry_owed(),
            "flags": self.flags,
        }
        if extra:
            rec.update(extra)
        return rec


_RANK = {C.FAIL: 0, C.INCONC: 1, C.REFUSED: 2, C.NOT_FORMED: 3, C.PASS: 4}


def _worse(a, b):
    return _RANK.get(a, 9) < _RANK.get(b, 9)


def _s_entry(owner, s, res, inst, retry=False):
    e = C.Entry("C4.1", owner, s, None, "S", res.outcome, stat=res.err, tol=res.tau, q=res.q, factor=res.factor,
                detail=("%s; order %s; d1 %s, d2 %s, e_round %s%s" % (
                    res.detail or "", res.order, dstr(res.d1), dstr(res.d2), dstr(res.e_round),
                    "; formed on (h2, h3, h4)" if retry else "")), inst=inst)
    return e


def _sres(r):
    if r is None:
        return None
    return {"outcome": r.outcome, "tau": dstr(r.tau), "err": dstr(r.err), "est": dstr(r.est), "d1": dstr(r.d1),
            "d2": dstr(r.d2), "q": dstr(r.q), "order": r.order, "e_round": dstr(r.e_round), "owed": r.owed,
            "factor": dstr(r.factor), "times": len(r.times), "partial": r.partial, "detail": r.detail}
