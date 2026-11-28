"""The plants (CRITERIA.md §6, amendments 1 item 2, 4 item 7, 5 C12 C13 C17 V6, 6 items 3 and 4).

A plant's places (world, step, heat) come from the references' rows, so the rehearsal's invented plants run
through the same code (amendment 5, D9). C0 checks, for the registered files, that every place CRITERIA §6.1
names has a row (amendment 7, item 10, which takes reading J31): by plant, world, step and heat, a class-S plant's
by world alone, P8 and P18 none; a retry's step is no plant place (item 10, readings J39 and J40). A plant is:
- **caught** when, at every place its rows name, every series it names fails its named check at some entry,
  scored with the honest run's tolerance (§6.3; the reading note's J32), and where §6.1 names a time (P1 and P10,
  "at 8 s") at that time alone, which is their rows' ``time_s``;
- **not caught** when it is formed and some named series passes at a place;
- **unscorable** when an honest run it reads is refused, stopped or missing, or a named entry is not formed.
"""

from decimal import Decimal

from . import num, entries as E, arms as A
from .num import dec, ZERO
from .world import strip

CAUGHT, NOT_CAUGHT, UNSCORABLE = "caught", "not caught", "unscorable"

SPEC = {
    "P1": dict(request="FR-57", line="flow alone", arm=3, check="R", series=["n_T_K"], timed=True,
               partner={"F1": "F2", "F2": "F1"}),
    "P2": dict(request="FR-57", line="flow alone", arm=3, check="R", series=["n_T_B", "n_T_K"]),
    "P3": dict(request="FR-57", line="flow alone", arm=3, check="R", series=["n_T_B", "n_T_K", "V_K"],
               control=["n_T_B", "n_T_K"]),
    "P4": dict(request="FR-57", line="flow alone", arm=3, check="R", series=["n_U_B", "n_U_K"]),
    "P5": dict(request="FR-57", line="flow alone", arm=5, check="S", series=["H_A"]),
    "P7": dict(request="FR-57", line="flow alone", arm=5, check="R", series=["H_tot"], step_key=True),
    "P8 event": dict(request="FR-54", line=None, arm=2, check="engine"),
    "P8 flow": dict(request="FR-57", line="flow alone", arm=3, check="engine"),
    "P9": dict(request="FR-57", line="flow alone", arm=4, check="E", series=["loss"]),
    "P10": dict(request="FR-57", line="flow alone", arm=3, check="R", series=["n_T_K"], timed=True),
    "P11": dict(request="FR-57", line="flow alone", arm=3, check="R", series=["label_T_tag_K"], step_key=True),
    "P14": dict(request="FR-54", line=None, arm=1, check="B", series=["n_T_1", "n_T_2"], step_key=True),
    "P15": dict(request="FR-54", line=None, arm=1, check="B", series=["n_T_1", "n_T_2"], step_key=True),
    "P16": dict(request="FR-54", line=None, arm=1, check="heat"),
    "P17": dict(request="FR-54", line=None, arm=2, check="sample"),
    "P18": dict(request="FR-54", line=None, arm=None, check="M1"),
    "P19": dict(request="FR-57", line="flow beside diffusion", arm=6, check="S", series=["n_T_A"], step_key=True),
}


def registered_places(registry):
    """CRITERIA §6.1's places, as (plant, world, step or None, heat or None), for C0's coverage (amendment 7, item
    10)."""
    def steps(world, heat):
        return [r.step for r in registry.ladder(registry_arm(registry, world), world, heat, with_retry=False)]

    def finest(world):
        return min(steps(world, None))

    # amendment 7, item 10's table. A row names its heat where two heats share a world, P16's alone (amendment 6,
    # item 3); P17's run is the exact one by amendment 6 item 4, and its row names none, so its place is matched by
    # plant, world and step. P5 is at H1's finest step, as the table has it; P19 is one row for J1.
    places = []
    places += [("P1", w, 1.0, None) for w in ("F1", "F2")]
    places += [("P2", w, 1.0, None) for w in ("F1", "F3")]
    places += [("P3", w, 1.0, None) for w in ("F3", "F1")]
    places += [("P4", "F1", 1.0, None), ("P5", "H1", finest("H1"), None), ("P9", "G1", 1.0, None),
               ("P10", "F1", 1.0, None), ("P11", "F1L", 8.0, None), ("P19", "J1", None, None)]
    places += [("P7", w, finest(w), None) for w in ("H2", "H3", "H4")]
    places += [("P14", "r4-mid", s, None) for s in steps("r4-mid", "exact")]
    places += [("P15", w, 0.25, None) for w in ("eq-lo", "eq-mid", "eq-hi")]
    places += [("P16", "eq-mid", s, "default") for s in steps("eq-mid", "default")]
    places += [("P16", "eq-mid", max(steps("eq-mid", "exact")), "exact")]
    places += [("P17", "N-buffered", steps("N-buffered", "exact")[2], None)]
    return places


def registry_arm(registry, world):
    arms = {r.arm for r in registry.runs.values() if r.world == world and r.role == "judged"}
    return min(arms) if arms else None


class Result:
    def __init__(self, plant):
        self.plant = plant
        self.spec = SPEC[plant]
        self.verdict = None
        self.cause = None
        self.places = []
        self.controls = []
        self.margins = []

    def record(self):
        return {"plant": self.plant, "request": self.spec["request"], "line": self.spec["line"],
                "verdict": self.verdict, "cause": self.cause, "places": self.places, "controls": self.controls,
                "margins": self.margins}


def _place_rows(ref, plant):
    rows = ref.plants(plant) if ref is not None else []
    places = {}
    for row in rows:
        try:
            step = float(row["step_s"]) if row.get("step_s") is not None else None
        except (TypeError, ValueError):
            step = None
        key = (row.get("world"), step, row.get("heat"))
        places.setdefault(key, []).append(row)
    return places


def honest_run(ctx, arm, world, step, heat):
    """Amendment 6, item 4: the honest judged run of that world and step, of the kind CRITERIA §6.1's row names."""
    if step is None:
        return None
    return ctx.registry.find(arm, world, step, heat=heat or "exact")


def usable_honest(ctx, run):
    item = ctx.found.get(run.name) if run is not None else None
    if item is None or item.refused or not item.completed:
        return None
    return item


def score_all(ctx, final_entries, arms=None):
    """Every plant of the phase's arms (P18 with arms 1 and 2). ``final_entries`` maps (world, readout) of S
    entries to their final form (C13)."""
    results = {}
    for plant in SPEC:
        arm = SPEC[plant]["arm"]
        if arms is not None and (arm if arm is not None else 2) not in arms:
            continue
        result = Result(plant)
        results[plant] = result
        try:
            _score(ctx, result, final_entries)
        except _Unscorable as exc:
            result.verdict, result.cause = UNSCORABLE, str(exc)
        if result.verdict is None:
            if not result.places:
                result.verdict, result.cause = UNSCORABLE, "no place is formed (amendment 4, item 1)"
            elif any(p["outcome"] == "not formed" for p in result.places):
                result.verdict = UNSCORABLE
                result.cause = result.cause or "a named entry is not formed"
            elif all(p["outcome"] == "caught" for p in result.places):
                result.verdict = CAUGHT
            else:
                result.verdict = NOT_CAUGHT
        ref = ctx.ref(result.spec["arm"]) if result.spec.get("arm") else None
        if ref is not None:
            for row in ref.plants(plant):
                result.margins.append({"world": row.get("world"), "step_s": row.get("step_s"),
                                       "time_s": row.get("time_s"), "check": row.get("check"),
                                       "heat": row.get("heat"), "margin": row.get("margin"),
                                       "no_margin": row.get("no_margin")})
    return results


class _Unscorable(Exception):
    pass


def _place(result, world, step, series, outcome, statistic=None, tolerance=None, cause=None, heat=None):
    result.places.append({"world": world, "step_s": None if step is None else repr(step), "heat": heat,
                          "series": series, "outcome": outcome, "statistic": num.fmt(statistic),
                          "tolerance": num.fmt(tolerance), "cause": cause})


def step_literal(registry, world_name, step):
    """The registered literal of a world's step (amendment 7, item 7), from the run that has it."""
    for run in registry.runs.values():
        if run.world == world_name and run.step is not None and run.step == step:
            return run.step_lit
    return None


def _r_scan(ctx, result, arm, world_name, step, series, planted_at, partner_ref_world=None):
    """R: does the planted series exceed the honest tolerance at some entry? (§6.3)."""
    ref = ctx.ref(arm)
    world = ctx.registry.worlds[world_name]
    h_lit = step_literal(ctx.registry, world_name, step)
    worst, worst_tol, failed, formed = None, None, False, 0
    for t, planted in sorted(planted_at.items()):
        t_lit = world.time_literal(t)  # amendment 7, item 7: S from the registered literals, never from a file
        S = num.steps_on_grid(t_lit, h_lit) if t_lit is not None and h_lit is not None else None
        if S is None:
            continue
        if world.structural_zero(series, t == 0):
            continue
        got = ref.entry(partner_ref_world or world_name, series, t)
        if got is None:
            _place(result, world_name, step, series, "not formed", cause="no reference entry at %s s" % num.fmt(t, 8))
            return
        _cls, expected, accuracy = got
        tolerance = num.add(A.tol_round(world, arm, series, t, S), accuracy)
        statistic = num.absd(num.sub(planted, expected))
        formed += 1
        if worst is None or num.ratio(statistic, tolerance) > num.ratio(worst, worst_tol):
            worst, worst_tol = statistic, tolerance
        if statistic > tolerance:
            failed = True
    if not formed:
        _place(result, world_name, step, series, "not formed", cause="no planted entry at the run's outputs")
        return
    _place(result, world_name, step, series, "caught" if failed else "missed", worst, worst_tol)


def _score(ctx, result, final_entries):
    plant, spec = result.plant, result.spec
    registry = ctx.registry
    if spec["check"] == "engine":
        return _engine(ctx, result)
    if spec["check"] == "M1":
        return _p18(ctx, result)
    ref = ctx.ref(spec["arm"])
    if ref is None:
        raise _Unscorable("the reference file is refused by C0 or absent")
    places = _place_rows(ref, plant)
    if not places:
        raise _Unscorable("the references hold no row of this plant")
    for (world_name, step, heat), rows in sorted(places.items(), key=lambda kv: (str(kv[0][0]), kv[0][1] or 0)):
        if world_name not in registry.worlds:
            raise _Unscorable("a row names world %r, which the inputs do not hold" % world_name)
        base = strip(world_name)
        world = registry.worlds[world_name]
        if spec["check"] == "S":
            ladder_owner = final_entries.get((world_name, spec["series"][0]))
            if ladder_owner is None or ladder_owner.outcome == "not formed":
                raise _Unscorable("the honest class-S entry of %s is not formed" % world_name)
            for run_name in ladder_owner.reads:
                if usable_honest(ctx, registry.runs[run_name]) is None:
                    raise _Unscorable("an honest run it reads (%s) is refused, stopped or missing" % run_name)
            _s_plant(ctx, result, world_name, ladder_owner, ref)
            continue
        run = honest_run(ctx, spec["arm"], world_name, step, heat)
        item = usable_honest(ctx, run)
        if item is None:
            raise _Unscorable("its honest run (%s, %r) is refused, stopped or missing" % (world_name, step))
        if plant in ("P1", "P10"):
            for row in rows:
                t = dec(float(row["time_s"]))
                for series in spec["series"]:
                    if plant == "P1":
                        partner = spec["partner"].get(base)
                        if partner is None:
                            raise _Unscorable("P1 names a world with no reversed partner")
                        partner_world = world_name[:len(world_name) - len(base)] + partner
                        value, cause = item.value(series, t)
                        if value is None:
                            _place(result, world_name, step, series, "not formed", cause=cause)
                            continue
                        _r_scan(ctx, result, 3, world_name, step, series, {t: dec(value)}, partner_world)
                    else:
                        value, cause = item.value(series, num.add(t, t))
                        if value is None:
                            _place(result, world_name, step, series, "not formed", cause=cause)
                            continue
                        _r_scan(ctx, result, 3, world_name, step, series, {t: dec(value)})
            continue
        if plant == "P16":
            _p16(ctx, result, world_name, step, heat, item)
            continue
        if plant == "P17":
            _p17(ctx, result, world_name, step, item)
            continue
        key = "%s|%r" % (world_name, step) if spec.get("step_key") else world_name
        if plant in ("P14", "P15"):
            _b_plant(ctx, result, world_name, step, key, item, ref)
            continue
        if plant == "P9":
            planted = ref.planted(plant, key, "loss")
            if not planted:
                _place(result, world_name, step, "loss", "not formed", cause="no planted series")
                continue
            value = list(planted.values())[0]
            _place(result, world_name, step, "loss", "caught" if value != 0 else "missed",
                   num.absd(value), ZERO)
            continue
        series_list = list(spec["series"])
        control = []
        if plant == "P3" and _equal_volumes(world):
            control = list(spec["control"])
            series_list = [s for s in series_list if s not in control]
        for series in series_list:
            planted = ref.planted(plant, key, series)
            if not planted:
                _place(result, world_name, step, series, "not formed", cause="no planted series %s" % series)
                continue
            _r_scan(ctx, result, spec["arm"], world_name, step, series, planted)
        for series in control:
            planted = ref.planted(plant, key, series)
            if not planted:
                raise _Unscorable("P3's negative control %s in %s is not formed" % (series, world_name))
            before = len(result.places)
            _r_scan(ctx, result, spec["arm"], world_name, step, series, planted)
            place = result.places.pop(before)  # a precondition, not a place the plant must be caught at
            result.controls.append(place)
            if place["outcome"] != "missed":
                raise _Unscorable("P3's negative control is not passed in %s (CRITERIA §6.1)" % world_name)


def _equal_volumes(world):
    volumes = {world.volumes[n] for n in world.nodes}
    return len(volumes) == 1


def _b_plant(ctx, result, world_name, step, key, item, ref):
    """P14 and P15: T2's class B on each well's planted transfer, with the honest run's bound."""
    world = ctx.registry.worlds[world_name]
    a, b, sp, PA = A.two_wells(world)
    h = dec(step)
    m_star, _ = ref.case_value(world_name, step, "m_star")
    if m_star is None:
        _place(result, world_name, step, "transfer", "not formed", cause="no case")
        return
    M_inf = num.absd(num.two_well_limit(world.start[sp][a], world.start[sp][b], world.volumes[a], world.volumes[b]))
    z = num.mul(num.two_well_rate(PA, world.volumes[a], world.volumes[b]), h)
    bound = num.add(num.div(num.mul(M_inf, z, z, z), Decimal(6)), num.e_round(num.M_F, 1, world.start_total(sp)))
    for well, sign in ((a, 1), (b, -1)):
        series = "n_%s_%s" % (sp, well)
        planted = ref.planted(result.plant, key, series)
        if not planted or h not in planted:
            _place(result, world_name, step, series, "not formed", cause="no planted level at h")
            continue
        start = planted.get(ZERO)
        if start is None:
            value, _ = item.value(series, ZERO)
            start = dec(value) if value is not None else None
        if start is None:
            _place(result, world_name, step, series, "not formed", cause="no level at t = 0")
            continue
        moved = num.mul(Decimal(sign), num.sub(start, planted[h]))
        statistic = num.absd(num.sub(moved, m_star))
        _place(result, world_name, step, series, "caught" if statistic > bound else "missed",
               statistic, bound)


def _p16(ctx, result, world_name, step, heat, item):
    """P16: the heat's weight at the step's start, m A(0), formed from the run's own rows (LAWS §11)."""
    world = ctx.registry.worlds[world_name]
    a, b, sp, _PA = A.two_wells(world)
    h = dec(step)
    va0, _ = item.value("n_%s_%s" % (sp, a), ZERO)
    vb0, _ = item.value("n_%s_%s" % (sp, b), ZERO)
    vah, _ = item.value("n_%s_%s" % (sp, a), h)
    D, cause = A.own_D(world, item, sp, a, b, ZERO, h)
    if None in (va0, vb0, vah) or D is None:
        _place(result, world_name, step, "H_face", "not formed", cause=cause or "a level is not formed", heat=heat)
        return
    moved = num.sub(dec(va0), dec(vah))
    A0 = num.mul(world.RT, num.ln(num.div(num.div(dec(va0), world.volumes[a]), num.div(dec(vb0), world.volumes[b]))))
    planted = num.mul(moved, A0)
    s_F = world.s_F(h)
    if heat == "default":
        ref = ctx.ref(1)
        B_def, _ = ref.case_value(world_name, step, "B_def") if ref else (None, None)
        if B_def is None:
            _place(result, world_name, step, "H_face", "not formed", cause="no case", heat=heat)
            return
        tolerance = num.add(B_def, num.e_round(num.M_4, 1, s_F))
    else:
        tolerance = num.e_round(num.M_F + 24, 1, s_F)
    statistic = num.absd(num.sub(planted, D))
    _place(result, world_name, step, "H_face", "caught" if statistic > tolerance else "missed",
           statistic, tolerance, heat=heat)


def _p17(ctx, result, world_name, step, item):
    """P17: the sample as f × the no-event twin's amount one step later, against R's sample = f × before."""
    registry = ctx.registry
    world = registry.worlds[world_name]
    twin_world = registry.no_exchange_twin(world_name)
    twin = registry.find(2, twin_world, step, heat="exact") if twin_world else None
    twin_item = usable_honest(ctx, twin)
    if twin_item is None:
        raise _Unscorable("P17's no-event twin is refused, stopped or missing")
    event = world.exchanges()[0]
    sp = world.crossing_species()[0]
    te = dec(float(event["time_s"]))
    f = dec(float(event["fraction"]))
    later, cause = twin_item.value("n_%s_%s" % (sp, event["node"]), num.add(te, dec(step)))
    events = item.entry.get("events") or []
    before = A.finite_dec((events[0].get("before") or {}).get(sp)) if events and isinstance(events[0], dict) else None
    if later is None or before is None:
        _place(result, world_name, step, "exchange sample", "not formed", cause=cause or "no before")
        return
    planted = num.mul(f, dec(later))
    tolerance = num.mul(Decimal(8), num.U, world.N_x(sp, te))
    statistic = num.absd(num.sub(planted, num.mul(f, before)))
    _place(result, world_name, step, "exchange sample", "caught" if statistic > tolerance else
           "missed", statistic, tolerance)


def _s_plant(ctx, result, world_name, honest, ref):
    """P5 and P19 (S): the planted error at the finest step against the honest τ, the retry's if owed (C13);
    P19 must also leave its order window on its own three registered steps (§6.3)."""
    plant = result.plant
    series = result.spec["series"][0]
    tau = honest.tolerance
    times = sorted(t for t in ctx.registry.worlds[world_name].compare_times())
    reference = {}
    for t in times:
        got = ref.entry(world_name, series, t)
        if got is None:
            _place(result, world_name, None, series, "not formed", cause="no reference entry")
            return
        reference[t] = got[1]
    if plant == "P5":
        planted = ref.planted(plant, world_name, series)
        if not planted or any(planted.get(t) is None for t in times):
            _place(result, world_name, None, series, "not formed", cause="no planted series at the compared times")
            return
        error = max(num.absd(num.sub(planted[t], reference[t])) for t in times)
        _place(result, world_name, None, series, "caught" if error > tau else "missed", error, tau)
        return
    ladder = ctx.registry.ladder(6, world_name, None, with_retry=False)
    columns = []
    for run in ladder:
        planted = ref.planted(plant, "%s|%r" % (world_name, run.step), series)
        if not planted or any(planted.get(t) is None for t in times):
            _place(result, world_name, run.step, series, "not formed", cause="no planted series at a registered step")
            return
        columns.append(planted)
    error = max(num.absd(num.sub(columns[-1][t], reference[t])) for t in times)
    d2 = max(num.absd(num.sub(columns[1][t], columns[0][t])) for t in times)
    d1 = max(num.absd(num.sub(columns[2][t], columns[1][t])) for t in times)
    e_round = honest.detail.get("e_round")
    threshold = num.mul(Decimal(10), e_round) if e_round is not None else None
    low, high = E.window(2)
    if threshold is None or not (d1 > threshold and d2 > threshold):
        order_outside, q = False, None
    else:
        q = num.log2(num.div(d2, d1))
        order_outside = not (low <= q <= high)
    caught = error > tau and order_outside
    _place(result, world_name, None, series, "caught" if caught else "missed", error, tau,
           cause="planted order %s, window [%s, %s]" % (num.fmt(q, 6) if q is not None else "unresolved", low, high))


def _engine(ctx, result):
    """P8: caught if the engine's own energy check stopped it, M1 holds with the energy ledger, and M2 holds."""
    registry = ctx.registry
    plant = result.plant
    runs = [r for r in registry.runs.values() if r.role == "plant" and strip(r.name) == plant]
    if len(runs) != 1:
        raise _Unscorable("no single registered run %r" % plant)
    run = runs[0]
    item = ctx.found.get(run.name)
    if item is None or item.missing or item.integrity:
        raise _Unscorable("the run is missing or its file is not established")
    # the reading note's J16 (the lead's correction of 28 November): a departing echo leaves nothing of the run
    # judged, so the plant is unscorable; a provenance fault is scored as it ran, a fail standing: one that completes
    # is not caught, and so is one whose M1 or M2 fails; one stopped as named with M1 and M2 holding is unscorable,
    # "refused for another reason" (CRITERIA §6.3)
    if item.echo:
        raise _Unscorable("its echo departs, so nothing of it is judged: %s" % "; ".join(item.echo[:2]))
    if item.entry.get("host_patch") is None:
        raise _Unscorable("its host_patch is null (amendment 4, item 7)")
    faults = "; ".join(item.provenance[:2])
    if item.completed:
        _place(result, run.world, run.step, "stop", "missed", cause="it completes: not caught")
        return
    if not item.stopped:
        raise _Unscorable("refused with kind %r, not stopped by its check" % item.refusal_kind)
    message = item.refusal.get("message")
    if not ctx.note.ledgers:
        raise _Unscorable("the strings note names no ledger (it is refused), so M1 cannot be formed")
    holds, occurrences, cause = E.m1_parse(message, ctx.note.ledgers, need_energy=True)
    if not holds:
        _place(result, run.world, run.step, "M1", "missed", cause="M1 does not hold: %s" % cause)
        return
    world = registry.worlds[run.world]
    time_s = dec(float(item.refusal["time_s"]))
    # amendment 7, item 7: S is the registered grid's, at the registered output the stop row is (C7's 10⁻¹² s)
    S = None
    for steps, out in world.outputs(run.step, run.step_lit):
        if num.absd(num.sub(out, time_s)) <= Decimal("1e-12"):
            S, time_s = steps, out
            break
    if S is None:
        raise _Unscorable("the stop row is no registered output of its run")
    if plant == "P8 event":
        event = world.exchanges()[0]
        sp = world.crossing_species()[0]
        te = dec(float(event["time_s"]))
        # The lead's ruling of 28 November on P8 event's stop row: plants_reported's 16.0 for P8 event is the last
        # accepted row, the state the failing step started from (the references' README: "the exchange's heat for
        # P8 event"), so the failed row is matched as 16.0 + h. TABLE L53 makes refusal.time_s "the time of the row
        # that failed" and L75 a stop a check that "failed a completed row"; a row at an event's time is the state
        # before it, and the event acts at the start of the step that leaves it (SPEC arm 2). At P8 event's step the
        # row that failed is the first completed row after the exchange, te + h; the te row comes before it and stays
        # in series (R10 excludes only rows at or after the failed row), and M2 forms H_ev from it (CRITERIA L127).
        # M2's S is the steps to the failed row (C4). A failed row other than te + h is flagged to the checker.
        expected = num.add(te, dec(run.step))
        if time_s != expected:
            ctx.flags.append({"file": item.file.label if item.file else None, "run": run.name, "key": "refusal/time_s",
                              "what": "the failed row is %s s, not the first completed row after the exchange, te + h "
                                      "= %s s (the lead's ruling of 28 November; TABLE L53 and L75)"
                                      % (num.fmt(time_s, 12), num.fmt(expected, 12))})
        row, cause = item.value("n_%s_%s" % (sp, event["node"]), te)
        if row is None:
            raise _Unscorable("the row at the exchange's time is not formed: %s" % cause)
        # CRITERIA §3.7: H_ev of the run's own row at the exchange's time (16 s), from that row's own amount, by
        # LAWS §3's closed form; the plant's events are never read (under its patch the exchange books no heat)
        h_missing = num.exchange_heat(world.RT, dec(row), world.volumes[event["node"]], dec(float(event["fraction"])),
                                      dec(float((event.get("buffer_mM") or {}).get(sp, 0.0))))
        m = num.M_F + 24
    else:
        ref = ctx.ref(result.spec["arm"])
        reported = ref.reported(run.name) if ref else None
        h_missing = None
        if isinstance(reported, dict):
            for t, v in zip(reported["times_s"], reported["H_missing"]):
                if num.absd(num.sub(dec(float(t)), time_s)) <= Decimal("1e-12"):
                    h_missing = dec(v)
        if h_missing is None:
            raise _Unscorable("the stop row is none of plants_reported's times (C12)")
        m = num.m_n(world.H()) + num.m_h(world.H(), world.N())
    entry = E.Entry(run.name, "M2", "M")
    # amendment 5, C4: M2's e_round as written, (m_f + 24) or (m_n + m_h) at S the steps to the stop row, s = s_F.
    # The reading note's J12 does not name M2, so no event term is added here (a question put to the lead)
    E.m2_holds(entry, occurrences, h_missing, num.e_round(m, S, world.s_F(time_s)))
    if entry.outcome == "not formed":
        raise _Unscorable(entry.cause)
    caught = entry.outcome == "pass"
    if caught and item.provenance:
        raise _Unscorable("stopped as named with M1 and M2 holding, and refused for another reason: %s" % faults)
    _place(result, run.world, run.step, "M2", "caught" if caught else "missed",
           entry.statistic, entry.tolerance, cause="caught when its check stopped it and M1 and M2 hold")


def _p18(ctx, result):
    """P18: every stop's message of FR-54's tables (arms 1 and 2) with its digits removed must fail M1."""
    if not ctx.note.ledgers:
        raise _Unscorable("the strings note names no ledger (it is refused), so M1 cannot be formed")
    formed = 0
    for name, item in sorted(ctx.found.items()):
        run = item.run
        if run.arm not in (1, 2) or not item.present or item.echo or not item.stopped:
            continue
        message = E.strip_digits(item.refusal.get("message"))
        holds, _occ, cause = E.m1_parse(message, ctx.note.ledgers)
        formed += 1
        _place(result, run.world, run.step, "M1 of %s" % name, "missed" if holds else "caught",
               cause=cause)
    if not formed:
        raise _Unscorable("no stop in FR-54's tables")
