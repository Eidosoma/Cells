"""Run, arm, line and request verdicts (CRITERIA.md §8; amendments 3 item 3, 4 items 1 and 6, 5 V2 V3 V7 R10 C8),
the retry owed (amendment 5, V3 and L2) and the record.
"""

from . import arms as A, arm7 as A7, entries as E, phase as P, plants as PL, readings, variants as V
from .entries import Entry, PASS, FAIL, INCONCLUSIVE, NOT_FORMED, REPORTED

INC = INCONCLUSIVE
VERDICT_KIND = "liquid-routing verdict, version 1"


def worst(*verdicts):
    verdicts = [v for v in verdicts if v is not None]
    if FAIL in verdicts:
        return FAIL
    if INC in verdicts or not verdicts:
        return INC
    return PASS


def _stops_m1(ctx, results):
    """M1 on every stop (CRITERIA §3.7), its form V6's; on P8's and the expected stops, with the energy ledger."""
    m1 = {}
    for name, item in sorted(ctx.found.items()):
        if not item.present or item.echo or not item.stopped or item.run.arm == 7:
            continue
        need_energy = item.run.role in ("expected stop", "plant")
        entry = Entry(name, "M1", "M")
        if not ctx.note.ledgers:
            # amendment 7, item 2: a refused strings note that names no ledger leaves M1 with nothing to read; a
            # fail must be the run's, so the entry is not formed
            entry.not_formed("the strings note names no ledger (it is refused)")
            m1[name] = entry
            results.append(entry)
            continue
        holds, _occ, cause = E.m1_parse(item.refusal.get("message"), ctx.note.ledgers, need_energy=need_energy)
        entry.done(PASS if holds else FAIL, cause)
        m1[name] = entry
        results.append(entry)
    return m1


def judge(registry, refs, note, takeover_map, folders, phase, sample_hashes=(), retry_owed=None,
          not_judged=(), invented=False, phase1_lines=None, inputs_sha256=None, rehearsal_record=None):
    """Judge one phase. ``retry_owed`` is None in a first pass and the owed names in the pass after the retry.

    Amendment 7, items 2 and 4: where a file holds a repeated key whose occurrences differ, or a run's name is found
    in more than one of the phase's files, every entry is formed from each occurrence, and from every combination of
    the occurrences that reach one entry; a fail in any stands (``variants``)."""
    for name in (retry_owed or ()):
        registry.register_retry(name)
    files = P.read_tables(folders, sample_hashes)
    once = lambda choice: _judge_once(registry, refs, note, takeover_map, files, phase, retry_owed, not_judged,
                                      invented, phase1_lines, inputs_sha256, rehearsal_record, choice)
    return V.judge_every_combination(registry, files, note, takeover_map, phase, once)


def _judge_once(registry, refs, note, takeover_map, files, phase, retry_owed, not_judged, invented, phase1_lines,
                inputs_sha256, rehearsal_record, choice):
    """One combination of occurrences: ``choice`` sets each file's, the note's and the map's repeated keys, and
    which occurrence of a twice-found name is judged."""
    V.apply(choice, files, note, takeover_map)
    _files, found, flags = P.build(registry, note, None, phase, files=files, occurrence=choice.get("names"))
    ctx = A.Context(registry, refs, note, found, phase, retry_owed, invented=invented)
    arms_here = P.ARMS[phase]
    if 1 in arms_here:
        A.arm1(ctx)
    if 2 in arms_here:
        A.arm2(ctx)
    for arm in (3, 4, 5, 6):
        if arm in arms_here:
            A.flows(ctx, arm)
    pair_state = A7.arm7(ctx, takeover_map) if 7 in arms_here else {}
    set_aside = _set_aside(ctx, not_judged, rehearsal_record)
    m1 = _stops_m1(ctx, ctx.entries)
    # D, on every run of role judged (CRITERIA §3.7)
    for name, item in found.items():
        if item.run.role != "judged" or not item.present or item.echo:
            continue
        if item.completed:
            ctx.add(Entry(name, "completes", "D").done(PASS))
        elif item.stopped:
            ctx.add(Entry(name, "completes", "D").done(FAIL, "the engine's own check stopped a judged run (§3.7)"))
    final_s = {}
    for entry in ctx.entries:
        if entry.cls == "S" and not entry.excluded:
            world = registry.runs[entry.owner].world if entry.owner in registry.runs else None
            final_s[(world, entry.readout)] = entry
    plant_results = PL.score_all(ctx, final_s, arms=arms_here)
    runs = _run_verdicts(ctx, pair_state)
    arm_verdicts = _arm_verdicts(ctx, runs, arms_here)
    if set_aside and "6" in arm_verdicts:
        # amendment 7, item 11: only where an entry is set aside on a confirmed citation of a recorded miss
        arm_verdicts["6"]["verdict"] = worst(arm_verdicts["6"]["verdict"], INC)
        arm_verdicts["6"]["causes"].append("entries resting on a bound the repeated rehearsal missed are recorded "
                                           "and not judged (V4; amendment 7, item 11)")
    owed = _retry_owed(ctx, phase) if retry_owed is None else []
    candidates = registry.retry_candidates()
    provisional = any(candidates.get(n, (None,))[0] in (1, 2) for n in owed)  # FR-54 waits for its retry
    requests = _requests(ctx, arm_verdicts, plant_results, m1, phase, phase1_lines, provisional)
    flags = flags + ctx.flags
    for pair, state in pair_state.items():
        for what in state["flags"]:
            flags.append({"file": None, "run": "%s router" % pair, "key": "takeover map", "what": what})
    record = {
        "kind": VERDICT_KIND, "protocol": "liquid-routing-v1", "phase": phase,
        "pass": "first" if retry_owed is None else "after the retry",
        "inputs_sha256": inputs_sha256, "strings_note_sha256": note.sha256,
        "takeover_map_sha256": takeover_map.sha256 if takeover_map is not None else None,
        "references": {str(arm): {"sha256": ref.sha256, "c0": "pass" if ref.ok else "refused",
                                  "faults": ref.faults[:20]} for arm, ref in sorted(refs.items())},
        "tables": {t.label: {"sha256": t.loaded.sha256, "integrity": t.integrity, "refused_judged": t.sums,
                             "top": ["%s %s" % kv for kv in t.top]} for t in files},
        "requests": requests,
        "arms": arm_verdicts,
        "runs": runs,
        "plants": {k: v.record() for k, v in sorted(plant_results.items())},
        "entries": sorted((e.record() for e in ctx.entries),
                          key=lambda r: (r["run"], r["readout"], r["class"], r["time_s"] or "")),
        "flags": sorted(flags, key=lambda f: (str(f.get("file")), str(f.get("run")), str(f.get("key")), f["what"])),
        "retry_owed": owed,
        "readings": readings.ids(),
    }
    return record


def _set_aside(ctx, citations, rehearsal_record):
    """Amendment 7, item 11: an arm 6 entry that cites its miss, the repeated rehearsal's recorded miss with the
    entry's own readout and class, is recorded and not judged. An entry with no such citation, or whose cited miss
    the rehearsal's record does not hold, or whose readout or class is not its miss's, is judged like any other; a
    name that is no arm 6 entry is recorded and changes nothing. With no rehearsal record given, no citation can be
    confirmed, so nothing is set aside (the strict fill)."""
    if not citations:
        return []
    misses = set()
    for entry in (rehearsal_record or {}).get("entries") or []:
        if isinstance(entry, dict) and entry.get("verdict") == FAIL:
            misses.add((entry.get("run"), entry.get("readout"), entry.get("class")))
    keyed = {}
    for entry in ctx.entries:
        keyed.setdefault((entry.owner, entry.readout, entry.cls), []).append(entry)
    aside = []
    for cited, rests_on in citations:
        run = ctx.registry.runs.get(cited[0])
        name = "|".join(cited)
        if run is None or run.arm != 6 or cited not in keyed:
            what = "the phase-2 note names %s, which is no arm 6 entry: recorded, and it changes nothing" % name
        elif tuple(cited[1:]) != tuple(rests_on[1:]):
            what = "%s cites %s, whose readout or class is not its own: judged like any other" % (name, "|".join(rests_on))
        elif rehearsal_record is None:
            what = "%s cites %s, and no rehearsal record is given to confirm it: judged like any other" % (
                name, "|".join(rests_on))
        elif tuple(rests_on) not in misses:
            what = "%s cites %s, which the rehearsal's record does not hold as a miss: judged like any other" % (
                name, "|".join(rests_on))
        else:
            for entry in keyed[cited]:
                entry.set_aside = True
                entry.cause = ("recorded and not judged: it rests on %s, a bound the repeated rehearsal missed (V4; "
                               "amendment 7, item 11)" % "|".join(rests_on))
                aside.append(entry)
            continue
        ctx.flags.append({"file": "phase2_not_judged.json", "run": cited[0], "key": "", "what": what})
    return aside


def _run_verdicts(ctx, pair_state):
    registry = ctx.registry
    owned = {}
    for entry in ctx.entries:
        if entry.excluded:
            continue
        owners = [entry.owner]
        run = registry.runs.get(entry.owner)
        if run is not None and run.arm == 7:
            owners = [r for r in entry.reads if r in registry.runs]
        for owner in owners:
            owned.setdefault(owner, []).append(entry)
    runs = {}
    for name, item in sorted(ctx.found.items()):
        run = item.run
        mine = owned.get(name, [])
        outcomes = [e.outcome for e in mine if e.outcome != REPORTED]
        causes = []
        if item.missing:
            causes.append("missing")
        causes += ["file: " + c for c in item.integrity] + ["echo: " + c for c in item.echo]
        causes += ["provenance: " + c for c in item.provenance]
        if item.present and item.status == "refused":
            causes.append("refused, kind %s" % item.refusal_kind)
        if run.arm == 7 and run.pair in pair_state:
            state = pair_state[run.pair]
            causes += ["pair not judged: " + c for c in state["unjudged"]]
            causes += ["pair refused: " + c for c in state["refused"]]
        if run.role == "judged":
            if FAIL in outcomes:
                verdict = FAIL
            elif causes or INC in outcomes or NOT_FORMED in outcomes or not outcomes:
                verdict = INC
                if not outcomes and not causes:
                    causes.append("no judged entry is formed (amendment 4, item 1)")
            else:
                verdict = PASS
        else:
            verdict = None
        runs[name] = {"role": run.role, "arm": run.arm, "verdict": verdict,
                      "status": "missing" if item.missing else item.status,
                      "refusal_kind": item.refusal_kind if item.present else None,
                      "stopped": bool(item.present and item.stopped), "causes": causes,
                      "message": item.refusal.get("message") if item.present and item.refusal else None,
                      "entries": {o: outcomes.count(o) for o in sorted(set(outcomes))},
                      "occurrences": item.occurrences}
    return runs


def _arm_verdicts(ctx, runs, arms_here):
    registry = ctx.registry
    out = {}
    for arm in arms_here:
        names = [n for n, r in runs.items() if r["arm"] == arm]
        verdicts, causes = [], []
        formed = [e for e in ctx.entries if not e.excluded and e.outcome in (PASS, FAIL, INC)
                  and registry.runs.get(e.owner) is not None and registry.runs[e.owner].arm == arm]
        if arm != 7 and ctx.ref(arm) is None:
            # amendment 7, item 17: the entries that need the refused reference are not judged, every other is, and
            # the arm, and its request's line, are then at best inconclusive
            verdicts.append(INC)
            causes.append("its reference is refused by C0 or absent: the entries that need it are not judged "
                          "(amendment 7, item 17)")
        for name in names:
            info, item = runs[name], ctx.found[name]
            role = info["role"]
            if role == "judged":
                verdicts.append(info["verdict"])
                if info["verdict"] != PASS:
                    causes.append("%s: %s" % (name, info["verdict"]))
            elif role == "support":
                if item.refused or info["stopped"]:
                    verdicts.append(INC)
                    causes.append("support run %s is refused, stopped or missing" % name)
            elif role == "expected stop":
                if not (item.present and item.stopped and not item.echo and not item.provenance):
                    verdicts.append(INC)
                    causes.append("expected stop %s did not stop as expected (R10)" % name)
            elif role == "expected refusal":
                verdicts.append(_expected_refusal(item, causes))
        if not formed:
            verdicts.append(INC)
            causes.append("no judged entry is formed (amendment 4, item 1)")
        verdict = worst(*verdicts)
        out[str(arm)] = {"verdict": verdict, "causes": causes, "steps_covered": _steps_covered(ctx, arm)}
    return out


def _expected_refusal(item, causes):
    """``F6 h=4.0 refused``: refused with kind domain, at parse (CRITERIA §3.7, amendment 5 V2)."""
    name = item.run.name
    if item.present and item.completed and not item.echo:
        causes.append("%s completes: the operator admitted a flow its domain refuses (§3.7)" % name)
        return FAIL
    as_expected = (item.present and not item.echo and not item.provenance and item.status == "refused"
                   and item.refusal_kind == (item.run.expects or {}).get("kind")
                   and item.entry.get("t") == [] and item.entry.get("series") == {}
                   and item.refusal.get("time_s") is None)
    if not as_expected:
        causes.append("%s is refused another way, missing, or carries a fault (V2)" % name)
        return INC
    return PASS


def _steps_covered(ctx, arm):
    """V7: the steps each class-S or L entry's verdict covers, and the steps a retry dropped."""
    covered = {}
    for entry in ctx.entries:
        if entry.cls in ("S", "L") and entry.steps is not None and ctx.registry.runs[entry.owner].arm == arm:
            run = ctx.registry.runs[entry.owner]
            key = "%s %s%s" % (run.world, run.heat + " " if arm in (1, 2) else "", entry.readout)
            if entry.superseded:
                covered.setdefault(key, {})["dropped"] = [repr(s) for s in entry.steps[:1]]
            else:
                covered.setdefault(key, {})["covers"] = [repr(s) for s in entry.steps]
    return covered


def _plants_verdict(plant_results, names):
    verdicts, causes = [], []
    for name in names:
        result = plant_results.get(name)
        if result is None:
            verdicts.append(INC)
            causes.append("%s is not scored in this phase" % name)
            continue
        if result.verdict == PL.NOT_CAUGHT:
            verdicts.append(FAIL)
            causes.append("%s not caught" % name)
        elif result.verdict == PL.UNSCORABLE:
            verdicts.append(INC)
            causes.append("%s unscorable: %s" % (name, result.cause))
        else:
            verdicts.append(PASS)
    return verdicts, causes


def _requests(ctx, arm_verdicts, plant_results, m1, phase, phase1_lines, provisional):
    out = {}
    if phase in (0, 1):
        stopped = _stopped_line(ctx, m1)
        lines = {"first step": arm_verdicts["1"], "exchange": arm_verdicts["2"], "stopped-run report": stopped}
        plants_v, plant_causes = _plants_verdict(plant_results, ["P8 event", "P14", "P15", "P16", "P17", "P18"])
        line_v = [v["verdict"] for v in lines.values()]
        if FAIL in line_v or FAIL in plants_v:
            verdict = FAIL
        elif all(v == PASS for v in line_v + plants_v):
            verdict = PASS
        else:
            verdict = INC
        out["FR-54"] = {"verdict": verdict, "lines": lines, "plants": plant_causes,
                        "provisional": provisional}  # the protocol §5 step 12: FR-54 waits for its retry
    flow_alone = takeover = beside = None
    if phase in (0, 1):
        verdicts = [arm_verdicts[a]["verdict"] for a in ("3", "4", "5")]
        plants_v, causes = _plants_verdict(plant_results, ["P1", "P2", "P3", "P4", "P5", "P7", "P8 flow", "P9",
                                                           "P10", "P11"])
        flow_alone = {"verdict": worst(*(verdicts + plants_v)), "arms": {a: arm_verdicts[a]["verdict"]
                                                                          for a in ("3", "4", "5")},
                      "plants": causes}
        takeover = {"verdict": arm_verdicts["7"]["verdict"]}
    elif phase1_lines is not None:
        flow_alone, takeover = phase1_lines.get("flow alone"), phase1_lines.get("takeover")
    if phase in (0, 2):
        plants_v, causes = _plants_verdict(plant_results, ["P19"])
        beside = {"verdict": worst(arm_verdicts["6"]["verdict"], *plants_v), "plants": causes}
    lines = {"flow alone": flow_alone or "not judged in this phase", "takeover": takeover or "not judged in this phase",
             "flow beside diffusion": beside or "not judged"}
    line_v = [v["verdict"] if isinstance(v, dict) else None for v in lines.values()]
    if FAIL in line_v:
        verdict = FAIL
    elif all(v == PASS for v in line_v):
        verdict = PASS
    else:
        verdict = INC
    out["FR-57"] = {"verdict": verdict, "lines": lines}
    return out


def _stopped_line(ctx, m1):
    """FR-54's stopped-run line (amendment 3 item 3, amendment 5 R10)."""
    causes, verdicts = [], []
    for name, entry in sorted(m1.items()):
        if ctx.found[name].run.arm in (1, 2) and entry.outcome == FAIL:
            verdicts.append(FAIL)
            causes.append("M1 misses on %s: %s" % (name, entry.cause))
    expected = [i for i in ctx.found.values() if i.run.role == "expected stop"]
    if not expected:
        verdicts.append(INC)
        causes.append("no expected stop is registered")
    for item in expected:
        name = item.run.name
        if not (item.present and item.stopped and not item.echo and not item.provenance):
            verdicts.append(INC)
            causes.append("%s did not stop as expected (R10)" % name)
        elif name not in m1 or m1[name].outcome != PASS:
            verdicts.append(FAIL if name in m1 and m1[name].outcome == FAIL else INC)  # an unformed M1 is no fail
    return {"verdict": worst(*verdicts) if verdicts else PASS, "causes": causes}


def _retry_owed(ctx, phase):
    """The retry owed by the first pass (amendment 5, V3): entries inconclusive by order, of arms 1, 2 and 5 in
    phase 1 and arm 6 in phase 2, none of whose runs is refused or stopped (CRITERIA §2; reading J22)."""
    registry = ctx.registry
    arms = {0: (1, 2, 5, 6), 1: (1, 2, 5), 2: (6,)}[phase]
    owed = set()
    for entry in ctx.entries:
        if entry.excluded or not entry.by_order or entry.outcome != INC:
            continue
        run = registry.runs.get(entry.owner)
        if run is None or run.arm not in arms or run.retry:
            continue
        if any(ctx.found[r].refused or ctx.found[r].stopped for r in entry.reads if r in ctx.found):
            continue
        name, _step = registry.retry_name(run.arm, run.world, run.heat if run.arm in (1, 2) else None)
        owed.add(name)
        twin = registry.no_exchange_twin(run.world) if run.arm == 2 else None
        if twin is not None:
            owed.add(registry.retry_name(2, twin, run.heat)[0])  # amendment 4 item 2: N-none's with the others
    return sorted(owed)

