"""Arm 7, the takeover (CRITERIA.md §3.8; amendment 4 item 1; amendment 5 V5, L1, R6 and R7; amendment 7, item 8).

Amendment 7, item 8 (it replaces reading J23):
- **A pair is bound** where its wash side's ``definition`` is present and hashes, in L1's canonical form, to the
  strings note's hash for that pair. A bound pair's digests are compared whatever else departs.
- **Not bound:** a wash ``definition`` that is present and hashes to another value is arm 7's departing echo: the
  pair is not the registered one, so it is refused and nothing of it is judged.
- **Refused, and judged:** an omitted ``definition`` on either side; shared parts hashing apart; a pointer that is
  empty or does not resolve; ``operators`` that depart from the note or do not differ by the wash and the router;
  ``t``, ``solver``, ``heat``, ``heat_id``, ``world``, ``variant``, ``step_s`` or ``steps`` differing between the
  sides; an ``inputs`` other than ``{}``; two pairs whose wash sides hash alike (both). Each refuses the pair, and
  every digest that can be compared still is, a fail standing.
- **A map that departs from L1 or V5** (the reading note's J24), or a refused map or strings note (amendment 7,
  item 2), refuses the pair, and every digest that can be compared still is.
"""

from . import notes as N, sjson
from .entries import Entry

SAME_KEYS = ("world", "variant", "step_s", "steps", "t", "solver", "heat", "heat_id")


def _wash_hash(item):
    definition = item.entry.get("definition") if item is not None and item.present and \
        isinstance(item.entry, dict) else None
    if not isinstance(definition, dict):
        return None
    try:
        return sjson.canonical_sha256(definition)
    except ValueError:
        return None


def arm7(ctx, takeover_map):
    registry, note = ctx.registry, ctx.note
    pair_state = {}
    washes = {pair: _wash_hash(ctx.found.get("%s wash" % pair)) for pair in registry.pairs}
    noted = {pair: note.pairs.get(pair) for pair in registry.pairs} if not note.refused else {}
    for pair in registry.pairs:
        wash_run, router_run = registry.runs["%s wash" % pair], registry.runs["%s router" % pair]
        wash, router = ctx.found.get(wash_run.name), ctx.found.get(router_run.name)
        state = {"refused": [], "unjudged": [], "flags": []}
        pair_state[pair] = state
        reads = [wash_run.name, router_run.name]
        if wash is None or router is None or not wash.present or not router.present:
            state["unjudged"].append("a run of the pair is missing or its file is not established")
            continue
        for item in (wash, router):
            if item.echo:
                state["unjudged"].append("%s: %s" % (item.run.name, "; ".join(item.echo)))
        if state["unjudged"]:
            continue
        we, re_ = wash.entry, router.entry
        w_def, r_def = we.get("definition"), re_.get("definition")
        entry_map = takeover_map.pair(pair) if takeover_map is not None else None
        # amendment 7, item 8: what binds a pair
        if note.refused:
            state["refused"].append("the strings note is refused, so no pair is bound by it (amendment 7, item 2)")
        elif not isinstance(w_def, dict):
            state["refused"].append("the wash side's definition is omitted (amendment 7, item 8)")
        elif washes.get(pair) is None:
            state["refused"].append("the wash side's definition has no canonical form (L1), so it binds nothing")
        elif washes[pair] != noted.get(pair):
            state["unjudged"].append("the wash side's definition hashes to another value than the strings note's: "
                                     "not the registered pair, nothing of it judged (V5; amendment 7, item 8)")
            continue
        if not isinstance(r_def, dict):
            state["refused"].append("the router side's definition is omitted (amendment 7, item 8)")
        if washes.get(pair) is not None and any(washes.get(o) == washes[pair] for o in registry.pairs if o != pair):
            state["refused"].append("two pairs' wash sides hash alike: both refused, since all six differ "
                                    "(V5; amendment 7, item 8)")
        if noted.get(pair) is not None and any(noted.get(o) == noted[pair] for o in registry.pairs if o != pair):
            state["refused"].append("the strings note gives two pairs one hash (V5: all six differ; amendment 7, "
                                    "item 8)")
        # C0 (CRITERIA §3.8): the operators differ by the wash on one side and the router on the other (item 8)
        w_ops = set(we.get("operators") or []) if isinstance(we.get("operators"), list) else set()
        r_ops = set(re_.get("operators") or []) if isinstance(re_.get("operators"), list) else set()
        if not (w_ops - r_ops == {note.ids("wash")} and r_ops - w_ops == {note.ids("router")}):
            state["refused"].append("the operators do not differ by the wash and the router alone (C0; amendment 7, "
                                    "item 8)")
        for item in (wash, router):
            for fault in item.pair_faults:
                state["refused"].append("%s: %s" % (item.run.name, fault))
        # V5 and L1: the shared parts hash alike
        paths = entry_map.get("definition_paths") if isinstance(entry_map, dict) else None
        if not (isinstance(w_def, dict) and isinstance(r_def, dict)):
            pass  # an omitted definition is refused above; its shared parts cannot be formed
        elif isinstance(paths, dict) and isinstance(paths.get("wash"), list) and isinstance(paths.get("router"), list):
            w_shared, w_problems = sjson.remove_pointers(w_def, paths["wash"])
            r_shared, r_problems = sjson.remove_pointers(r_def, paths["router"])
            for problem in w_problems + r_problems:
                state["refused"].append("definition_paths: %s (L1; amendment 7, item 8)" % problem)
            try:
                if not w_problems and not r_problems and \
                        sjson.canonical_sha256(w_shared) != sjson.canonical_sha256(r_shared):
                    state["refused"].append("the two sides' shared parts do not hash alike (V5; amendment 7, item 8)")
            except ValueError as exc:
                state["refused"].append("a shared part has no canonical form: %s" % exc)
        else:
            state["refused"].append("the map gives no definition_paths for the pair (L1; amendment 7, item 8)")
        # R7 and amendment 4 item 1: equal on the two sides
        for key in SAME_KEYS:
            if we.get(key) != re_.get(key) or type(we.get(key)) is not type(re_.get(key)):
                state["refused"].append("%s differs between the two sides (R7)" % key)
        # V5 and L1: the map (the reading note's J24); a refused map refuses every pair (amendment 7, item 2)
        problems = N.Map.pair_problems(entry_map, pair) if takeover_map is not None else ["no takeover map"]
        state["refused"].extend(problems)
        if takeover_map is not None and takeover_map.faults:
            state["refused"].append("the takeover map is refused (amendment 7, item 2): %s"
                                    % "; ".join(takeover_map.faults[:2]))
        wd = {k: str(v).lower() for k, v in (we.get("digests") or {}).items()} if isinstance(we.get("digests"), dict) else {}
        rd = {k: str(v).lower() for k, v in (re_.get("digests") or {}).items()} if isinstance(re_.get("digests"), dict) else {}
        entry_map = entry_map if isinstance(entry_map, dict) else {}
        records = entry_map.get("records") if isinstance(entry_map.get("records"), dict) else {}
        both_differ = entry_map.get("both_differ") if isinstance(entry_map.get("both_differ"), dict) else {}
        wash_only = entry_map.get("wash_only") if isinstance(entry_map.get("wash_only"), dict) else {}
        router_only = entry_map.get("router_only") if isinstance(entry_map.get("router_only"), dict) else {}
        plain_w = {k for k in wd if not k.startswith("mapped:")}
        plain_r = {k for k in rd if not k.startswith("mapped:")}
        record_w = {r.get("wash") for r in records.values() if isinstance(r, dict)}
        record_r = {r.get("router") for r in records.values() if isinstance(r, dict)}
        for array in sorted(record_w - plain_w):
            state["refused"].append("the map's wash record %r is not among the wash side's digests (reading J24)" % array)
        for array in sorted(record_r - plain_r):
            state["refused"].append("the map's router record %r is not among the router side's digests" % array)
        for array in sorted(plain_w - plain_r):
            if array not in record_w and array not in wash_only:
                state["refused"].append("the wash side alone saves %r and the map does not name it" % array)
        for array in sorted(plain_r - plain_w):
            if array not in record_r and array not in router_only:
                state["refused"].append("the router side alone saves %r and the map does not name it" % array)
        for array in sorted(both_differ):
            if array not in plain_w or array not in plain_r:
                state["flags"].append("both_differ names %r, which the two sides do not both save" % array)
        matched = 0
        for array in sorted(plain_w & plain_r):
            if array in both_differ:
                continue
            entry = Entry(router_run.name, "digest %s" % array, "E", reads=reads)
            ctx.add(_digest(entry, pair, array, wd[array], rd[array]))
            matched += 1
        mapped = 0
        for meaning in sorted(records):
            key = "mapped:%s" % meaning
            entry = Entry(router_run.name, "record %s" % meaning, "E", reads=reads)
            if key not in wd or key not in rd:
                state["refused"].append("%s is absent from a side's digests (V5)" % key)
                ctx.add(entry.not_formed("%s is absent from a side's digests" % key))
                continue
            ctx.add(_digest(entry, pair, key, wd[key], rd[key]))
            mapped += 1
        if matched == 0:
            state["refused"].append("no array is matched (amendment 4, item 1)")
        if mapped == 0:
            state["refused"].append("no wash record is mapped (amendment 4, item 1)")
    return pair_state


def _digest(entry, pair, name, a, b):
    entry.statistic = None
    if a == b:
        entry.outcome = "pass"
    else:
        entry.outcome = "fail"
        entry.cause = "the digests of %r differ in pair %r" % (name, pair)
    return entry


def pair_of(registry, run_name):
    run = registry.runs.get(run_name)
    return run.pair if run is not None else None

