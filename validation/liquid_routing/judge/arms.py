"""The judged entries of arms 1 to 6 (CRITERIA.md §3, READOUTS.md §3, amendments 1 to 6).

Every entry that can be formed is formed (CRITERIA §4: nothing hides a fail). An entry that reads a run whose
echo departs, or whose file is not established, is not formed. A run refused for provenance is read.
"""

import math
from decimal import Decimal

from . import num, sjson, entries as E
from .entries import Entry
from .num import dec, ZERO, ONE

AMOUNT, VOLUME, LABEL, HEAT = "amount", "volume", "label", "heat"


class Context:
    def __init__(self, registry, refs, note, found, phase, retry_owed, invented=False):
        self.registry = registry
        self.refs = refs
        self.note = note
        self.found = found
        self.phase = phase
        self.retry_owed = set(retry_owed or ())
        self.invented = invented
        self.entries = []
        self.flags = []

    def ref(self, arm):
        ref = self.refs.get(0 if self.invented else arm)
        return ref if ref is not None and ref.ok else None

    def add(self, entry):
        self.entries.append(entry)
        return entry

    def usable(self, run):
        item = self.found.get(run.name) if run is not None else None
        return item if item is not None and item.judged_at_all else None

    def runs(self, arm, roles=("judged",)):
        return [r for r in self.registry.runs.values() if r.arm == arm and r.role in roles
                and r.name in self.found]


def kind_of(series):
    if series.startswith("label_"):
        return LABEL
    if series.startswith("V_"):
        return VOLUME
    if series.startswith("H_"):
        return HEAT
    return AMOUNT


def species_of(world, series):
    if series.startswith("label_"):
        return world.label_species()
    if series.startswith("n_") or series.startswith("supplied_"):
        return series.split("_")[1]
    return None


def count_and_scale(world, arm, series, t, own=None):
    """CRITERIA §1's table: the count m and the scale s of a quantity."""
    H, N = world.H(), world.N()
    kind = kind_of(series)
    if kind == HEAT:
        if arm in (1, 2):
            raise ValueError("arm 1 and 2 heats take their own rows of §1")
        m = num.m_n(H) + num.m_h(H, N) + (num.M_F if arm == 6 else 0)
        return m, world.s_F(t, own)
    if kind == LABEL:
        return num.m_q(H), world.N_x(world.label_species(), t)
    m = num.M_F if arm in (1, 2) else num.m_n(H) + (num.M_F if arm == 6 else 0)
    if kind == VOLUME:
        return m, world.V_end(series[2:])
    return m, world.N_x(species_of(world, series), t, own)


def tol_round(world, arm, series, t, S, own=None):
    """e_round of a quantity at a row, with 8 u s for each event its path crosses (the reading note's J12, as the
    lead ruled its scope: an exchange or one of arm 4's deliveries, each once; a row at an event's time is the
    state before it). Worlds of arms 3, 5 and 6 declare no event, so this adds nothing there."""
    m, s = count_and_scale(world, arm, series, t, own)
    return num.add(num.e_round(m, S, s), num.event_term(s, world.events_before(t)))


def run_value(item, series, t):
    value, cause = item.value(series, t)
    return value, cause


def plus_zero_entry(ctx, item, series, t):
    entry = Entry(item.run.name, series, "E", t, readings=["J11"] if series.startswith("H_") else ())
    value, cause = run_value(item, series, t)
    return ctx.add(E.score_plus_zero(entry, value, cause))


def against_reference(ctx, item, arm, series, t, S, expected_series=None, run_series=None, formed=None):
    """One R entry against the reference, or E where SPEC §4 makes it a structural zero."""
    world = ctx.registry.worlds[item.run.world]
    if world.structural_zero(series, t == 0):
        return None  # SPEC §4's zeros are judged by class E in ``common``, a formed sum's through its parts
    entry = Entry(item.run.name, run_series or series, "R", t)
    ref = ctx.ref(arm)
    if ref is None:
        return ctx.add(entry.not_formed("the reference file is refused by C0 or absent"))
    got = ref.entry(item.run.world, expected_series or series, t)
    if got is None:
        return ctx.add(entry.not_formed("the reference has no entry for %s at %s s" % (series, num.fmt(t, 8))))
    _cls, expected, accuracy = got
    if formed is not None:
        value, cause = formed
    else:
        value, cause = run_value(item, run_series or series, t)
    if value is None:
        return ctx.add(entry.not_formed(cause))
    tolerance = num.add(tol_round(world, arm, series, t, S), accuracy)
    return ctx.add(E.score_within(entry, value, expected, tolerance))


def sum_doubles(item, names, t):
    total = ZERO
    for name in names:
        value, cause = run_value(item, name, t)
        if value is None:
            return None, cause
        total = num.add(total, dec(value))
    return total, None


def outputs_of(ctx, run):
    world = ctx.registry.worlds[run.world]
    outs = world.outputs(run.step, run.step_lit)
    restart = run.restart_time()
    if restart is not None:
        rt = dec(restart)
        outs = [(S, t) for S, t in outs if t >= rt]
    return outs


# --- D, N and the structural zeros, for every completed judged run -------------------------------------------


def common(ctx, item, arm):
    world = ctx.registry.worlds[item.run.world]
    if arm >= 3:
        for holder in world.heat_holders():
            series = "H_%s" % holder
            entry = Entry(item.run.name, series, "N")
            ctx.add(E.score_never_falls(entry, item.all_rows(series)))
    for S, t in outputs_of(ctx, item.run):
        for series in structural_series(world, arm, t == 0):
            plus_zero_entry(ctx, item, series, t)


def structural_series(world, arm, at_zero):
    names = []
    candidates = ["n_%s_%s" % (sp, c) for sp in world.species for c in world.collectors]
    candidates += ["V_%s" % c for c in world.collectors]
    candidates += ["H_%s" % i for i in world.heat_holders()]
    if world.has_face:
        candidates.append("H_face")
    if world.inlets:
        candidates += ["supplied_%s" % sp for sp in world.supplied_species()]
    candidates += world.label_series()
    for series in candidates:
        if world.structural_zero(series, at_zero):
            names.append(series)
    return names


# --- arm 1: two wells, one step ------------------------------------------------------------------------------


def two_wells(world):
    a, b, per = world.faces[0]
    sp = world.crossing_species()[0]
    return a, b, sp, per[sp]


def own_D(world, item, sp, a, b, t0, t1, start=None):
    """D of the run's own levels between two rows (LAWS §1): the free energy its two wells lost."""
    values = {}
    for well in (a, b):
        for t in (t0, t1):
            value, cause = run_value(item, "n_%s_%s" % (sp, well), t)
            if value is None:
                return None, cause
            values[(well, t)] = dec(value)
    if start is not None:
        values[(a, t0)], values[(b, t0)] = start
    RT = world.RT
    parts = [num.free_energy(RT, values[(a, t0)], world.volumes[a]), num.free_energy(RT, values[(b, t0)], world.volumes[b]),
             num.free_energy(RT, values[(a, t1)], world.volumes[a]), num.free_energy(RT, values[(b, t1)], world.volumes[b])]
    if any(p is None for p in parts):
        return None, "a level is negative, so F is not formed"
    return num.sub(num.add(parts[0], parts[1]), num.add(parts[2], parts[3])), None


def arm1(ctx):
    registry = ctx.registry
    for run in ctx.runs(1):
        item = ctx.usable(run)
        if item is None:
            continue
        world = registry.worlds[run.world]
        a, b, sp, PA = two_wells(world)
        h = dec(run.step)
        ref = ctx.ref(1)
        common(ctx, item, 1)
        total = world.start_total(sp)
        e_amount = {S: num.e_round(num.M_F, S, total) for S in (0, 1)}
        # C9: arm 1's R entries at t = 0
        for well in (a, b):
            against_reference(ctx, item, 1, "n_%s_%s" % (sp, well), ZERO, 0)
        # R: the sum n_1 + n_2 at every row
        for S, t in ((0, ZERO), (1, h)):
            entry = Entry(run.name, "sum n_%s" % sp, "R", t)
            value, cause = sum_doubles(item, ["n_%s_%s" % (sp, a), "n_%s_%s" % (sp, b)], t)
            if value is None:
                ctx.add(entry.not_formed(cause))
            else:
                ctx.add(E.score_within(entry, value, total, e_amount[S]))
        # T1 (R): the levels against the published scheme's
        for index, well in enumerate((a, b)):
            entry = Entry(run.name, "n_%s_%s" % (sp, well), "R", h)
            entry.detail["test"] = "T1"
            expected, accuracy = ref.case_value(run.world, run.step, "levels_scheme", index) if ref else (None, None)
            value, cause = run_value(item, "n_%s_%s" % (sp, well), h)
            if expected is None:
                ctx.add(entry.not_formed("the reference's case is refused or absent"))
            elif value is None:
                ctx.add(entry.not_formed(cause))
            else:
                ctx.add(E.score_within(entry, value, expected, num.add(e_amount[1], accuracy)))
        # T2 (B): each well's transfer against the closed form, within the Taylor remainder (C9: default steps too)
        n_a0, n_b0 = world.start[sp][a], world.start[sp][b]
        M_inf = num.absd(num.two_well_limit(n_a0, n_b0, world.volumes[a], world.volumes[b]))
        z = num.mul(num.two_well_rate(PA, world.volumes[a], world.volumes[b]), h)
        bound = num.div(num.mul(M_inf, z, z, z), Decimal(6))
        m_star, _acc = ref.case_value(run.world, run.step, "m_star") if ref else (None, None)
        for well, sign in ((a, 1), (b, -1)):
            entry = Entry(run.name, "transfer via n_%s_%s" % (sp, well), "B", h)
            entry.detail["test"] = "T2"
            v0, c0 = run_value(item, "n_%s_%s" % (sp, well), ZERO)
            vh, ch = run_value(item, "n_%s_%s" % (sp, well), h)
            if m_star is None:
                ctx.add(entry.not_formed("the reference's case is refused or absent"))
            elif v0 is None or vh is None:
                ctx.add(entry.not_formed(c0 or ch))
            else:
                moved = num.mul(Decimal(sign), num.sub(dec(v0), dec(vh)))
                ctx.add(E.score_within(entry, moved, m_star, num.add(bound, e_amount[1])))
        D, cause = own_D(world, item, sp, a, b, ZERO, h)
        s_F = world.s_F(h)
        heat, heat_cause = run_value(item, "H_face", h)
        if run.heat == "exact":
            entry = Entry(run.name, "H_face", "R", h)
            entry.detail["test"] = "T3"
            if D is None or heat is None:
                ctx.add(entry.not_formed(cause or heat_cause))
            else:
                ctx.add(E.score_within(entry, heat, D, num.e_round(num.M_F + 24, 1, s_F)))
        else:
            entry = Entry(run.name, "H_face", "R", h)
            entry.detail["test"] = "T4, against the declared law"
            H_def, acc = ref.case_value(run.world, run.step, "H_def") if ref else (None, None)
            if H_def is None or heat is None:
                ctx.add(entry.not_formed(heat_cause or "the reference's case is refused or absent"))
            else:
                # amendment 7, item 1 (reading J01): T4's class R is CRITERIA §3.4's formula, with no accuracy
                ctx.add(E.score_within(entry, heat, H_def, num.e_round(num.M_4, 1, s_F)))
            entry = Entry(run.name, "H_face", "B", h)
            entry.detail["test"] = "T4, against D of its own levels"
            B_def, _acc = ref.case_value(run.world, run.step, "B_def") if ref else (None, None)
            if B_def is None or heat is None or D is None:
                ctx.add(entry.not_formed(heat_cause or cause or "the reference's case is refused or absent"))
            else:
                ctx.add(E.score_within(entry, heat, D, num.add(B_def, num.e_round(num.M_4, 1, s_F))))
    for world_name, heat in sorted({(r.world, r.heat) for r in ctx.runs(1)}):
        ladder = registry.ladder(1, world_name, heat, with_retry=False)
        if len(ladder) < 4:
            continue
        world = registry.worlds[world_name]
        a, b, sp, _PA = two_wells(world)
        kinds = [("T2 order via n_%s_%s" % (sp, a), a, 1), ("T2 order via n_%s_%s" % (sp, b), b, -1)] \
            if heat == "exact" else [("T4 order", None, None)]
        for readout, well, sign in kinds:
            ladder_entry(ctx, 1, world_name, heat, readout,
                         lambda runs, readout=readout, well=well, sign=sign: _arm1_order(ctx, runs, readout, well, sign))


def _arm1_order(ctx, runs, readout, well, sign):
    world = ctx.registry.worlds[runs[0].world]
    a, b, sp, _PA = two_wells(world)
    entry = Entry(runs[-1].name, readout, "L", reads=[r.name for r in runs])
    entry.steps = [r.step for r in runs]
    ref = ctx.ref(1)
    errors, e_rounds = [], []
    for run in runs:
        item = ctx.usable(run)
        if item is None or not item.completed:
            return entry.not_formed("a run of the ladder is not usable")
        # amendment 7, item 17: T4's order rests on the run's own rows alone, so a refused reference leaves it formed;
        # T2's order needs the reference's m*(h)
        if well is not None and ref is None:
            return entry.not_formed("the reference file is refused by C0 or absent (amendment 7, item 17)")
        h = dec(run.step)
        if well is not None:
            m_star, _ = ref.case_value(run.world, run.step, "m_star")
            v0, _ = run_value(item, "n_%s_%s" % (sp, well), ZERO)
            vh, _ = run_value(item, "n_%s_%s" % (sp, well), h)
            if m_star is None or v0 is None or vh is None:
                return entry.not_formed("an error of the ladder is not formed")
            moved = num.mul(Decimal(sign), num.sub(dec(v0), dec(vh)))
            errors.append(num.absd(num.sub(moved, m_star)))
            e_rounds.append(num.e_round(num.M_F, 1, world.start_total(sp)))
        else:
            D, _ = own_D(world, item, sp, a, b, ZERO, h)
            heat, _ = run_value(item, "H_face", h)
            if D is None or heat is None:
                return entry.not_formed("an error of the ladder is not formed")
            errors.append(num.absd(num.sub(dec(heat), D)))
            e_rounds.append(num.e_round(num.M_4, 1, world.s_F(h)))
    return E.score_local_orders(entry, errors, e_rounds)


def ladder_entry(ctx, arm, world_name, heat, readout, form):
    """An S or L entry on its registered ladder, and, where it is inconclusive by order and its retry is owed,
    again on the finer ladder, which supersedes it (CRITERIA §2 and §7; amendment 5 V3 and V7)."""
    registry = ctx.registry
    ladder = registry.ladder(arm, world_name, heat if arm in (1, 2) else None, with_retry=False)
    first = form(ladder)
    ctx.add(first)
    retry_name, _step = registry.retry_name(arm, world_name, heat if arm in (1, 2) else None)
    retry = registry.retry_runs.get(retry_name)
    if first.by_order and retry is not None:
        second = form(ladder[1:] + [retry])
        first.superseded = True
        ctx.add(second)
        return second
    return first


# --- arm 2: diffusion, an exchange, diffusion ------------------------------------------------------------------


def arm2(ctx):
    registry = ctx.registry
    for run in ctx.runs(2):
        item = ctx.usable(run)
        if item is None:
            continue
        world = registry.worlds[run.world]
        a, b, sp, PA = two_wells(world)
        h = dec(run.step)
        common(ctx, item, 2)
        exchanges = world.exchanges()
        outs = outputs_of(ctx, run)
        start = world.start_total(sp)
        events = item.entry.get("events") if isinstance(item.entry.get("events"), list) else []
        event_numbers = {}
        for index, event in enumerate(exchanges):
            got = events[index] if index < len(events) and isinstance(events[index], dict) else None
            event_numbers[index] = _exchange_numbers(got, sp)
        # amendment 2 item 1: n_1 + n_2 + Σ(sample − supplied) over the exchanges before the row = the start
        for S, t in outs:
            entry = Entry(run.name, "sum n_%s" % sp, "R", t)
            value, cause = sum_doubles(item, ["n_%s_%s" % (sp, a), "n_%s_%s" % (sp, b)], t)
            before = [i for i, e in enumerate(exchanges) if dec(float(e["time_s"])) < t]
            for i in before:
                numbers = event_numbers[i]
                if value is None or numbers is None or numbers.get("sample") is None or numbers.get("supplied") is None:
                    value, cause = None, cause or "the exchange's numbers are not formed"
                    break
                value = num.add(value, num.sub(numbers["sample"], numbers["supplied"]))
            N_x = world.N_x(sp, t)
            # J12: 8 u N_x for each exchange the row's path crosses (the lead's ruling on its scope)
            tolerance = num.add(num.e_round(num.M_F, S, N_x), num.event_term(N_x, world.events_before(t)))
            if value is None:
                ctx.add(entry.not_formed(cause))
            else:
                ctx.add(E.score_within(entry, value, start, tolerance))
        for index, event in enumerate(exchanges):
            raw = events[index].get("before", {}) if index < len(events) and isinstance(events[index], dict) else {}
            raw_before = raw.get(sp) if isinstance(raw, dict) else None
            _exchange_entries(ctx, item, world, event, event_numbers[index], raw_before, a, b, sp, PA, h)
        if run.heat == "exact":
            _exact_heat_identity(ctx, item, world, exchanges, event_numbers, a, b, sp, outs)
        twin_name = registry.no_exchange_twin(run.world)
        if twin_name is not None:
            twin = registry.find(2, twin_name, run.step, heat=run.heat)
            _twin(ctx, run, twin, ["n_%s_%s" % (sp, a), "n_%s_%s" % (sp, b), "H_face"],
                  [(S, t) for S, t in outs if t <= max(dec(float(e["time_s"])) for e in exchanges)])
    for world_name, heat in sorted({(r.world, r.heat) for r in ctx.runs(2)}):
        ladder = registry.ladder(2, world_name, heat, with_retry=False)
        if len(ladder) < 3:
            continue
        world = registry.worlds[world_name]
        a, b, sp, _ = two_wells(world)
        for series in ("n_%s_%s" % (sp, a), "n_%s_%s" % (sp, b), "H_face"):
            ladder_entry(ctx, 2, world_name, heat, series,
                         lambda runs, series=series: _stepped_series(ctx, 2, runs, series))
        for index, _event in enumerate(world.exchanges()):
            for key in ("before", "sample", "heat"):
                ladder_entry(ctx, 2, world_name, heat, "exchange %d %s" % (index, key),
                             lambda runs, key=key, index=index: _stepped_event(ctx, runs, index, key))


def finite_dec(value):
    """A finite JSON number as its exact Decimal; anything else (missing, mistyped, non-finite) as None."""
    double = sjson.as_double(value)
    if double is None or not math.isfinite(double):
        return None
    return dec(double)


def _exchange_numbers(event, sp):
    if not isinstance(event, dict):
        return None
    out = {}
    for key in ("before", "sample", "supplied"):
        block = event.get(key)
        out[key] = finite_dec(block.get(sp)) if isinstance(block, dict) else None
    out["heat"] = finite_dec(event.get("heat"))
    return out


def _exchange_entries(ctx, item, world, event, numbers, raw_before, a, b, sp, PA, h):
    """R on the exchange's numbers from the run's own row, and E on ``before`` (CRITERIA §3.2, C1, C3, R9)."""
    run = item.run
    te = dec(float(event["time_s"]))
    node = event["node"]
    other = b if node == a else a
    f = dec(float(event["fraction"]))
    x = dec(float((event.get("buffer_mM") or {}).get(sp, 0.0)))
    V = world.volumes[node]
    N_x = world.N_x(sp, te)  # C3: without its own supply
    row, row_cause = run_value(item, "n_%s_%s" % (sp, node), te)
    before = numbers.get("before") if numbers else None
    entry = Entry(run.name, "exchange before", "E", te)
    raw = sjson.as_double(raw_before)
    if row is None or raw is None or not math.isfinite(raw):
        ctx.add(entry.not_formed(row_cause or "the exchange's before is not formed"))
    else:
        ctx.add(E.score_equal(entry, [(num.fmt(te, 8), raw, row)]))
    sample = numbers.get("sample") if numbers else None
    supplied = numbers.get("supplied") if numbers else None
    heat = numbers.get("heat") if numbers else None
    entry = Entry(run.name, "exchange sample", "R", te)
    if sample is None or before is None:
        ctx.add(entry.not_formed("the exchange's sample or before is not formed"))
    else:
        ctx.add(E.score_within(entry, sample, num.mul(f, before), num.mul(Decimal(8), num.U, N_x)))
    entry = Entry(run.name, "exchange supplied", "R", te)
    if supplied is None:
        ctx.add(entry.not_formed("the exchange's supplied is not formed"))
    else:
        ctx.add(E.score_within(entry, supplied, num.mul(f, V, x), num.mul(Decimal(8), num.U, N_x)))
    entry = Entry(run.name, "exchange heat", "R", te)
    expected = num.exchange_heat(world.RT, before, V, f, x) if before is not None else None
    if heat is None or expected is None:
        ctx.add(entry.not_formed("the exchange's heat or before is not formed"))
    else:
        ctx.add(E.score_within(entry, heat, expected, num.mul(Decimal(32), num.U, world.s_F(te, own=event))))
    # the first step after it: the scheme's one step from (n_node − sample + supplied, n_other), S = 1 (C1)
    t1 = num.add(te, h)
    other_row, other_cause = run_value(item, "n_%s_%s" % (sp, other), te)
    for well in (a, b):
        entry = Entry(run.name, "n_%s_%s" % (sp, well), "R", t1)
        entry.detail["test"] = "the first step after the exchange"
        value, cause = run_value(item, "n_%s_%s" % (sp, well), t1)
        if None in (row, other_row, sample, supplied) or value is None:
            ctx.add(entry.not_formed(cause or row_cause or other_cause or "the exchange's numbers are not formed"))
            continue
        post = num.add(num.sub(dec(row), sample), supplied)
        levels = {node: post, other: dec(other_row)}
        n_a, n_b = num.scheme_step(levels[a], levels[b], world.volumes[a], world.volumes[b], PA, h)
        expected = n_a if well == a else n_b
        N_after = world.N_x(sp, t1)
        # J12: the step after the exchange crosses it, and every event before it
        tolerance = num.add(num.e_round(num.M_F, 1, N_after), num.event_term(N_after, world.events_before(t1)))
        ctx.add(E.score_within(entry, value, expected, tolerance))


def _exact_heat_identity(ctx, item, world, exchanges, numbers, a, b, sp, outs):
    """Arm 2's exact H_face: the sum over the intervals of D of its own levels, the exchange's jump left out, the
    interval after it starting from the post-exchange levels (CRITERIA §3.2, amendment 3 item 2)."""
    run = item.run
    RT = world.RT

    def F_row(t, override=None):
        total = ZERO
        for well in (a, b):
            if override is not None and well in override:
                level = override[well]
            else:
                value, cause = run_value(item, "n_%s_%s" % (sp, well), t)
                if value is None:
                    return None, cause
                level = dec(value)
            part = num.free_energy(RT, level, world.volumes[well])
            if part is None:
                return None, "a level is negative, so F is not formed"
            total = num.add(total, part)
        return total, None

    times = [dec(float(e["time_s"])) for e in exchanges]
    for S, t in outs:
        if t == 0:
            continue  # its structural zero is judged by class E
        entry = Entry(run.name, "H_face", "R", t)
        entry.detail["test"] = "the exact heat against D of its own levels"
        heat, cause = run_value(item, "H_face", t)
        if heat is None:
            ctx.add(entry.not_formed(cause))
            continue
        expected, start_t, failed = ZERO, ZERO, None
        crossed = 0
        for index, te in enumerate(times):
            if te >= t:
                break
            override = _post(item, exchanges, numbers, index - 1, a, b, sp) if index else None
            if index and override is None:
                failed = "the exchange's numbers are not formed"
                break
            F0, c0 = F_row(start_t, override=override)
            F1, c1 = F_row(te)
            if F0 is None or F1 is None:
                failed = c0 or c1
                break
            expected = num.add(expected, num.sub(F0, F1))
            start_t = te
            crossed += 1
        if failed is None:
            override = _post(item, exchanges, numbers, crossed - 1, a, b, sp) if crossed else None
            if crossed and override is None:
                failed = "the exchange's numbers are not formed"
            else:
                F0, c0 = F_row(start_t, override=override)
                F1, c1 = F_row(t)
                if F0 is None or F1 is None:
                    failed = c0 or c1
                else:
                    expected = num.add(expected, num.sub(F0, F1))
        if failed:
            ctx.add(entry.not_formed(failed))
            continue
        s_F = world.s_F(t)
        # J12: 8 u s_F for each event the row's path crosses
        tolerance = num.add(num.e_round(num.M_F + 24, S, s_F), num.event_term(s_F, world.events_before(t)))
        ctx.add(E.score_within(entry, heat, expected, tolerance))


def _post(item, exchanges, numbers, index, a, b, sp):
    """The post-exchange levels (amendment 3, item 2): n_node − sample + supplied from the exchange's row and
    the event's own numbers, and the other well's row. The node is the registered exchange's."""
    if index < 0 or index >= len(exchanges) or numbers.get(index) is None:
        return None
    values = numbers[index]
    event = exchanges[index]
    te = dec(float(event["time_s"]))
    node = event["node"]
    if node not in (a, b) or values.get("sample") is None or values.get("supplied") is None:
        return None
    row, _ = run_value(item, "n_%s_%s" % (sp, node), te)
    other = b if node == a else a
    other_row, _ = run_value(item, "n_%s_%s" % (sp, other), te)
    if row is None or other_row is None:
        return None
    return {node: num.add(num.sub(dec(row), values["sample"]), values["supplied"]), other: dec(other_row)}


def _stepped_series(ctx, arm, runs, series, formed=None):
    """A class-S entry over the world's compared times (CRITERIA §3.5), owned by the finest run (C8)."""
    world = ctx.registry.worlds[runs[0].world]
    entry = Entry(runs[-1].name, series, "S", reads=[r.name for r in runs])
    entry.steps = [r.step for r in runs]
    ref = ctx.ref(arm)
    if ref is None:
        return entry.not_formed("the reference file is refused by C0 or absent")
    # amendment 7, item 7: a step divides a compared time in exact arithmetic on the registered literals
    compared = [(t, lit) for t, lit in world.compare_literals() if all(num.multiple_of(lit, r.step_lit) for r in runs)]
    times = [t for t, _lit in compared]
    columns = []
    for run in runs:
        item = ctx.usable(run)
        if item is None or not item.completed:
            return entry.not_formed("%s is not usable (refused, stopped or missing)" % run.name)
        column = {}
        for t in times:
            if formed is not None:
                value, _ = formed(item, t)
            else:
                value, _ = run_value(item, series, t)
            column[t] = None if value is None else dec(value)
        columns.append(column)
    reference, accuracies = {}, []
    t_last = max(times) if times else ZERO
    for t in times:
        got = ref.entry(runs[0].world, series, t)
        reference[t] = None if got is None else got[1]
        if got is not None:
            accuracies.append(got[2])
    # amendment 7, item 6 (it replaces reading J13): τ takes the smallest of the reference's accuracies over the
    # compared times
    accuracy = min(accuracies) if accuracies else ZERO
    S_last = num.steps_on_grid(dict(compared)[t_last], runs[-1].step_lit) if times else 0  # amendment 7, item 7
    p = 1 if arm == 5 else 2
    e_round = _stepped_e_round(world, arm, series, t_last, S_last)
    return E.score_stepped(entry, p, columns[0], columns[1], columns[2], reference, accuracy, e_round)


def _stepped_e_round(world, arm, series, t_last, S_last):
    """Class S's e_round: the finest run's S at the last compared time (amendment 5, C5)."""
    if arm == 2:
        sp = world.crossing_species()[0]
        crossed = world.events_before(t_last)  # J12: each event the last compared time's path crosses
        if series == "H_face":
            s = world.s_F(t_last)
            return num.add(num.e_round(num.M_4, S_last, s), num.event_term(s, crossed))
        N_x = world.N_x(sp, t_last)
        return num.add(num.e_round(num.M_F, S_last, N_x), num.event_term(N_x, crossed))
    return tol_round(world, arm, series, t_last, S_last)


def _stepped_event(ctx, runs, index, key):
    """An exchange's before, sample or heat by class S: a one-time readout (CRITERIA §1 and §3.5, C2, C3)."""
    world = ctx.registry.worlds[runs[0].world]
    event = world.exchanges()[index]
    sp = world.crossing_species()[0]
    te = dec(float(event["time_s"]))
    entry = Entry(runs[-1].name, "exchange %s" % key, "S", te, reads=[r.name for r in runs])
    entry.steps = [r.step for r in runs]
    ref = ctx.ref(2)
    block = ref.exchange(runs[0].world) if ref else None
    if block is None:
        return entry.not_formed("the reference's exchange block is refused or absent")
    try:
        expected = dec(block[key])
        accuracy = dec((block.get("accuracy") or {})[key])
    except (KeyError, ValueError, TypeError):
        return entry.not_formed("the reference's exchange %s is not readable (reading J29)" % key)
    columns = []
    for run in runs:
        item = ctx.usable(run)
        if item is None or not item.completed:
            return entry.not_formed("%s is not usable (refused, stopped or missing)" % run.name)
        events = item.entry.get("events") or []
        got = events[index] if index < len(events) else None
        numbers = _exchange_numbers(got, sp) if isinstance(got, dict) else None
        value = numbers.get(key) if numbers else None
        columns.append({te: value})
    S = num.steps_on_grid(event["time_s"], runs[-1].step_lit)  # amendment 7, item 7: on the literals
    earlier = world.events_before(te)  # J12: the events before it; sample and heat cross their own exchange too
    if key == "heat":
        s = world.s_F(te, own=event)
        e_round = num.add(num.e_round(num.M_F + 24, S, s), num.event_term(s, earlier + 1))  # C2; reading J14
    else:
        s = world.N_x(sp, te)  # C3
        e_round = num.add(num.e_round(num.M_F, S, s), num.event_term(s, earlier + (1 if key == "sample" else 0)))
    return E.score_stepped(entry, 2, columns[0], columns[1], columns[2], {te: expected}, accuracy, e_round)


def _twin(ctx, run, twin, series_list, outs, owner=None):
    """E: a twin, bit for bit at every registered output of its row (CRITERIA §3.1, amendment 4 item 4)."""
    owner = owner or run.name
    item = ctx.usable(run)
    other = ctx.usable(twin) if twin is not None else None
    for series in series_list:
        entry = Entry(owner, "twin %s" % series, "E", reads=[run.name] + ([twin.name] if twin else []))
        if item is None:
            ctx.add(entry.not_formed("the run is not usable"))
            continue
        if twin is None or other is None:
            ctx.add(entry.not_formed("the twin run is absent, refused at its echo, or not registered"))
            continue
        pairs = []
        for _S, t in outs:
            a, _ = item.value(series, t)
            b, _ = other.value(series, t)
            pairs.append((num.fmt(t, 8), a, b))
        ctx.add(E.score_equal(entry, pairs))
    if item is not None and other is not None:
        # CRITERIA §3.1: outside the twin row, every other series of a twin is recorded and a difference flagged
        for series in sorted((set(item.series) & set(other.series)) - set(series_list)):
            for _S, t in outs:
                a, _ = item.value(series, t)
                b, _ = other.value(series, t)
                if a is not None and b is not None and not num.same_bits(a, b):
                    ctx.flags.append({"file": None, "run": owner, "key": "series/" + series,
                                      "what": "differs from its twin %s outside the twin row (§3.1)" % twin.name})
                    break


# --- arms 3 to 6 ----------------------------------------------------------------------------------------------


def flows(ctx, arm):
    registry = ctx.registry
    from .reference import required_series
    for run in ctx.runs(arm):
        item = ctx.usable(run)
        if item is None:
            continue
        world = registry.worlds[run.world]
        outs = outputs_of(ctx, run)
        common(ctx, item, arm)
        crossing = world.crossing_species()
        judged_r = [s for s in required_series(world, arm) if s not in ("H_tot", "H_face")]
        if arm == 5:
            judged_r = [s for s in judged_r if not (s.startswith("H_") and s != "H_tot")]
        if arm == 6:
            judged_r = [s for s in judged_r
                        if not (s.startswith("n_") and s.split("_")[1] in crossing) and not s.startswith("supplied_")]
        for S, t in outs:
            for series in judged_r:
                against_reference(ctx, item, arm, series, t, S)
            if arm != 6:
                holders = ["H_%s" % i for i in world.heat_holders()]
                total, cause = sum_doubles(item, holders, t)
                against_reference(ctx, item, arm, "H_tot", t, S, formed=(total, cause))
            _sums(ctx, item, world, arm, S, t)
            if arm == 6:
                _energy_identity(ctx, item, world, S, t)
        _events(ctx, item, world, arm)
        if arm == 5 and run.world in _uniform_worlds(registry):
            _uniform(ctx, item, world, outs)
    _twins(ctx, arm)
    if arm == 3:
        _sites(ctx)
    if arm in (5, 6):
        for world_name in sorted({r.world for r in ctx.runs(arm)}):
            ladder = registry.ladder(arm, world_name, None, with_retry=False)
            if len(ladder) < 3:
                continue
            world = registry.worlds[world_name]
            if arm == 5:
                names = ["H_%s" % i for i in world.heat_holders()]
                for series in names:
                    ladder_entry(ctx, 5, world_name, None, series,
                                 lambda runs, series=series: _stepped_series(ctx, 5, runs, series))
            else:
                crossing = world.crossing_species()
                names = ["n_%s_%s" % (sp, i) for sp in crossing for i in world.amount_holders()] + ["H_face"]
                for series in names:
                    ladder_entry(ctx, 6, world_name, None, series,
                                 lambda runs, series=series: _stepped_series(ctx, 6, runs, series))
                ladder_entry(ctx, 6, world_name, None, "H_tot",
                             lambda runs: _stepped_series(ctx, 6, runs, "H_tot",
                                                          formed=lambda item, t, w=world: _h_tot_with_face(item, w, t)))


def _h_tot_with_face(item, world, t):
    names = ["H_%s" % i for i in world.heat_holders()] + ["H_face"]
    return sum_doubles(item, names, t)


def _uniform_worlds(registry):
    """Arm 5's uniform stream (``H5``): every holder at its inlet's levels, judged by class U (amendment 1 item 5)."""
    found = set()
    for name, world in registry.worlds.items():
        if world.base != "H5" and not _is_uniform(world):
            continue
        found.add(name)
    return found


def _is_uniform(world):
    if not world.inlets or not world.nodes:
        return False
    for sp in world.species:
        concentrations = set()
        for node in world.nodes:
            concentrations.add(num.div(world.start.get(sp, {}).get(node, ZERO), world.volumes[node]))
        for per in world.inlets.values():
            concentrations |= {v for _, v in per.get(sp, [])}
        if len(concentrations) != 1:
            return False
    return True


def _sums(ctx, item, world, arm, S, t):
    """Σ_i n_x,i − supplied_x equals the start; Σ_l label equals its row (CRITERIA §3.2, amendment 1 item 3)."""
    run = item.run
    holders = world.amount_holders()
    site_node = world.site_node()
    ligand = world.sites.get("ligand") if isinstance(world.sites, dict) else None
    m_amount = num.m_n(world.H()) + (num.M_F if arm == 6 else 0)
    for sp in world.species:
        names = ["n_%s_%s" % (sp, i) for i in holders]
        if sp == ligand and site_node:
            names.append("bound_%s_%s" % (sp, site_node))
        entry = Entry(run.name, "sum n_%s" % sp, "R", t)
        value, cause = sum_doubles(item, names, t)
        if value is not None and world.inlets and sp in world.supplied_species():
            supplied, cause = run_value(item, "supplied_%s" % sp, t)
            value = None if supplied is None else num.sub(value, dec(supplied))
        if value is None:
            ctx.add(entry.not_formed(cause))
            continue
        N_x = world.N_x(sp, t)
        # J12: 8 u N_x for each of arm 4's deliveries the row's path crosses
        ctx.add(E.score_within(entry, value, world.start_total(sp),
                               num.add(num.e_round(m_amount, S, N_x), num.event_term(N_x, world.events_before(t)))))
    sp = world.label_species()
    if sp:
        for i in holders:
            names = ["label_%s_%s_%s" % (sp, name, i) for name in world.label_names()]
            entry = Entry(run.name, "sum labels at %s" % i, "R", t)
            value, cause = sum_doubles(item, names, t)
            row, row_cause = run_value(item, "n_%s_%s" % (sp, i), t)
            if value is None or row is None:
                ctx.add(entry.not_formed(cause or row_cause))
                continue
            N_x = world.N_x(sp, t)
            ctx.add(E.score_within(entry, value, dec(row), num.add(num.e_round(num.m_q(world.H()), S, N_x),
                                                                    num.event_term(N_x, world.events_before(t)))))


def _energy_identity(ctx, item, world, S, t):
    """Arm 6: Σ H_<i> + H_face = F(start) + F(supplied) − F(now) on the run's own levels (CRITERIA §3.2, C10)."""
    run = item.run
    if t == 0:
        return None  # at t = 0 every heat is a structural zero, judged by class E
    entry = Entry(run.name, "energy identity", "R", t)
    RT = world.RT
    total, cause = _h_tot_with_face(item, world, t)
    if total is None:
        return ctx.add(entry.not_formed(cause))
    F_start, F_now = ZERO, ZERO
    for sp in world.species:
        for i in world.amount_holders():
            v0, c0 = run_value(item, "n_%s_%s" % (sp, i), ZERO)
            vt, ct = run_value(item, "n_%s_%s" % (sp, i), t)
            if v0 is None or vt is None:
                return ctx.add(entry.not_formed(c0 or ct))
            if i in world.collectors:
                V0, _ = run_value(item, "V_%s" % i, ZERO)
                Vt, cv = run_value(item, "V_%s" % i, t)
                if V0 is None or Vt is None:
                    return ctx.add(entry.not_formed(cv or "V_K is not formed"))
                volumes = (dec(V0), dec(Vt))
            else:
                volumes = (world.volumes[i], world.volumes[i])
            f0 = num.free_energy(RT, dec(v0), volumes[0])
            ft = num.free_energy(RT, dec(vt), volumes[1])
            if f0 is None or ft is None:
                return ctx.add(entry.not_formed("F is not formed at %s (a negative level or no volume)" % i))
            F_start, F_now = num.add(F_start, f0), num.add(F_now, ft)
    F_supplied = ZERO
    for sp in world.supplied_species():
        sources = [per[sp] for per in world.inlets.values() if sp in per]
        values = {v for sched in sources for _, v in sched}
        supplied, cs = run_value(item, "supplied_%s" % sp, t)
        if supplied is None:
            return ctx.add(entry.not_formed(cs))
        if dec(supplied) == 0:
            continue
        if len(sources) != 1 or len(values) != 1 or min(values) <= 0:
            return ctx.add(entry.not_formed("F(supplied) needs one inlet at one concentration (reading J21)"))
        x = values.pop()
        F_supplied = num.add(F_supplied, num.mul(RT, dec(supplied), num.sub(num.ln(x), ONE)))
    expected = num.sub(num.add(F_start, F_supplied), F_now)
    m = num.m_n(world.H()) + num.M_F + num.m_h(world.H(), world.N())
    return ctx.add(E.score_within(entry, total, expected, num.e_round(m, S, world.s_F(t))))


def _events(ctx, item, world, arm):
    """Arm 4's portions: amount, volume and loss by class R; the first portion's loss +0.0 (E)."""
    if arm != 4 or not world.deliveries():
        return
    run = item.run
    ref = ctx.ref(4)
    portions = ref.portions(run.world) if ref else None
    events = item.entry.get("events") if isinstance(item.entry.get("events"), list) else []
    sp = world.species[0]
    for index, event in enumerate(world.deliveries()):
        te = dec(float(event["time_s"]))
        S = num.steps_on_grid(event["time_s"], run.step_lit)  # amendment 7, item 7: on the literals
        crossed = world.events_before(te) + 1  # J12: a portion's own numbers cross its delivery, and every earlier one
        got = events[index] if index < len(events) and isinstance(events[index], dict) else None
        expected = portions[index] if portions and index < len(portions) else None
        amount = (got or {}).get("amount")
        values = {"amount": amount.get(sp) if isinstance(amount, dict) else None,
                  "volume": (got or {}).get("volume"), "loss": (got or {}).get("loss")}
        for key, ref_key in (("amount", "amount"), ("volume", "volume_pL"), ("loss", "loss")):
            value = values[key]
            ok = isinstance(value, float) and num.math.isfinite(value) or \
                (isinstance(value, int) and not isinstance(value, bool))
            if key == "loss" and index == 0:
                entry = Entry(run.name, "portion %d loss" % index, "E", te)
                ctx.add(E.score_plus_zero(entry, float(value) if ok else None, "the first portion's loss is not formed"))
                continue
            entry = Entry(run.name, "portion %d %s" % (index, key), "R", te)
            if not ok:
                ctx.add(entry.not_formed("the portion's %s is missing, mistyped or not finite" % key))
                continue
            if expected is None:
                ctx.add(entry.not_formed("the reference's portion is refused or absent"))
                continue
            try:
                target = dec(expected[ref_key])
                accuracy = dec(expected["accuracy"][ref_key])
            except (KeyError, ValueError, TypeError):
                ctx.add(entry.not_formed("the reference's portion %s is not readable" % ref_key))
                continue
            H, N = world.H(), world.N()
            if key == "amount":
                m, s = num.m_n(H), world.N_x(sp, te, own=event)
            elif key == "volume":
                m, s = num.m_n(H), world.V_end(event.get("to"))
            else:
                m, s = num.m_n(H) + num.m_h(H, N), world.s_F(te, own=event)
            ctx.add(E.score_within(entry, float(value), target,
                                   num.add(num.e_round(m, S, s), num.event_term(s, crossed), accuracy)))


def _uniform(ctx, item, world, outs):
    """U: H5's H_tot and each H_<i> ≤ 8 RT (Σ_x N_x)(S + 1) η² (CRITERIA §3.6, amendment 1 item 5, R3, C6)."""
    run = item.run
    for S, t in outs:
        total_N = num.add(*[world.N_x(sp, t) for sp in world.species])
        ratios = [num.div(world.N_x(sp, t), world.start[sp][i]) for sp in world.species for i in world.nodes
                  if world.start.get(sp, {}).get(i, ZERO) > 0]
        eta = num.mul(Decimal(num.m_n(world.H())), Decimal(S + 1), num.U, max(ratios))
        bound = num.mul(Decimal(8), world.RT, total_N, Decimal(S + 1), eta, eta)
        holders = ["H_%s" % i for i in world.heat_holders()]
        for series in holders + ["H_tot"]:
            entry = Entry(run.name, series, "U", t)
            if series == "H_tot":
                value, cause = sum_doubles(item, holders, t)
            else:
                value, cause = run_value(item, series, t)
            if value is None:
                ctx.add(entry.not_formed(cause))
                continue
            ctx.add(E.score_within(entry, num.absd(dec(value)), ZERO, bound))  # reading J15: |H| ≤ the bound


def _twins(ctx, arm):
    registry = ctx.registry
    for run in ctx.runs(arm):
        world = registry.worlds[run.world]
        base = run.base_world
        outs = outputs_of(ctx, run)
        if arm == 3 and base in ("F1L", "F6L"):
            from .world import twin_world_name, TWIN_LABELLED
            twin_world = twin_world_name(registry, run.world, TWIN_LABELLED[base])
            twin = registry.find(3, twin_world, run.step, heat=run.heat) if twin_world else None
            names = ["n_%s_%s" % (sp, i) for sp in world.species for i in world.amount_holders()]
            names += ["V_%s" % c for c in world.collectors] + ["supplied_%s" % sp for sp in world.supplied_species()]
            names += ["H_%s" % i for i in world.heat_holders()]
            _twin(ctx, run, twin, names, outs)
        if arm == 4 and run.variant is None:
            restart = registry.find_support(4, run.world, run.step, "restart at ")
            if restart is not None:
                rt = dec(restart.restart_time()) if restart.restart_time() is not None else None
                item = ctx.usable(restart)
                restart_outs = [(S, t) for S, t in outs if rt is not None and t > rt]
                if rt is not None and item is not None and rt in item.rows:
                    restart_outs = [(S, t) for S, t in outs if t >= rt]
                names = ["n_%s_%s" % (sp, c) for sp in world.species for c in world.collectors]
                names += ["V_%s" % c for c in world.collectors] + ["supplied_%s" % sp for sp in world.supplied_species()]
                names += ["H_%s" % i for i in world.heat_holders()]
                _twin(ctx, run, restart, names, restart_outs)
        if arm == 6 and world.flow_off() and run.variant is None:
            twin = registry.find(6, run.world, run.step, variant="no router", roles=("support",))
            names = ["n_%s_%s" % (sp, i) for sp in world.species for i in world.nodes if i in world.linked_nodes()]
            names.append("H_face")
            _twin(ctx, run, twin, names, outs)


def _sites(ctx):
    """V8: F7's free sites and bound ligand sum to the sites in both twins; bound at the last output above
    10 e_round in both; only then is the E twin formed. F7 h=1.0 owns both twins' entries (C8)."""
    registry = ctx.registry
    for run in ctx.runs(3):
        world = registry.worlds[run.world]
        node = world.site_node()
        if node is None or run.variant is not None:
            continue
        ligand = world.sites["ligand"]
        twin = registry.find(3, run.world, run.step, variant="no router", roles=("support",))
        sites = world.sites_amount()
        outs = outputs_of(ctx, run)
        last_S, last_t = outs[-1]
        bound_ok = True
        for side in (run, twin):
            item = ctx.usable(side) if side is not None else None
            label = "twin" if side is twin else "run"
            for S, t in outs:
                entry = Entry(run.name, "sites sum (%s)" % label, "R", t, reads=[r.name for r in (run, twin) if r])
                if item is None:
                    ctx.add(entry.not_formed("the no-router twin is absent or not usable"))
                    bound_ok = False
                    break
                value, cause = sum_doubles(item, ["free_sites_%s" % node, "bound_%s_%s" % (ligand, node)], t)
                if value is None:
                    ctx.add(entry.not_formed(cause))
                    continue
                ctx.add(E.score_within(entry, value, sites, num.e_round(num.M_SITES, S, sites)))
            if item is None or side is None:
                bound_ok = False
                continue
            bound, cause = run_value(item, "bound_%s_%s" % (ligand, node), last_t)
            threshold = num.mul(Decimal(10), num.e_round(num.M_SITES, last_S, sites))
            if bound is None or not dec(bound) > threshold:
                bound_ok = False
                ctx.flags.append({"file": None, "run": side.name, "key": "bound_%s_%s" % (ligand, node),
                                  "what": "at the last output it is not above 10 e_round (V8)"})
        names = ["n_%s_%s" % (ligand, node), "free_sites_%s" % node, "bound_%s_%s" % (ligand, node)]
        if bound_ok:
            _twin(ctx, run, twin, names, outs)
        else:
            for series in names:
                entry = Entry(run.name, "twin %s" % series, "E", reads=[r.name for r in (run, twin) if r])
                ctx.add(entry.not_formed("bound ligand at the last output is not above 10 e_round in both twins "
                                         "(V8: nothing passes empty)"))
