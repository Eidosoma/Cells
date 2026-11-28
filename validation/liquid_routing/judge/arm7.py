"""Arm 7, the takeover (CRITERIA.md §3.8; amendment 4 item 1; amendment 5 V5, L1, R6 and R7).

Each pair's two runs are bound to the registration by C0: the wash side's whole ``definition`` hashes to the
strings note's, the shared parts hash alike, and the operators differ by the wash and the router alone. A C0
failure refuses the pair and nothing of it is judged (reading J23). A map that departs from L1 and V5 refuses
the pair, and every digest that can be compared still is (reading J24).
"""

from . import notes as N, sjson
from .entries import Entry

SAME_KEYS = ("world", "variant", "step_s", "steps", "t", "solver", "heat", "heat_id")


def arm7(ctx, takeover_map):
    registry, note = ctx.registry, ctx.note
    pair_state = {}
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
        # C0 (CRITERIA §3.8): the operators differ by the wash on one side and the router on the other
        w_ops, r_ops = set(we.get("operators") or []), set(re_.get("operators") or [])
        if not (w_ops - r_ops == {note.ids("wash")} and r_ops - w_ops == {note.ids("router")}):
            state["unjudged"].append("the operators do not differ by the wash and the router alone (C0)")
        # C0 and V5: the definitions
        w_def, r_def = we.get("definition"), re_.get("definition")
        entry_map = takeover_map.pair(pair) if takeover_map is not None else None
        if not isinstance(w_def, dict) or not isinstance(r_def, dict):
            state["unjudged"].append("a definition is missing (amendment 4, item 1)")
        else:
            try:
                wash_hash = sjson.canonical_sha256(w_def)
            except ValueError as exc:
                wash_hash = None
                state["unjudged"].append("the wash definition has no canonical form: %s" % exc)
            if wash_hash is not None and wash_hash != note.pairs.get(pair):
                state["unjudged"].append("the wash side's definition does not hash to the strings note's (V5)")
            paths = (entry_map or {}).get("definition_paths") if isinstance(entry_map, dict) else None
            if isinstance(paths, dict) and isinstance(paths.get("wash"), list) and isinstance(paths.get("router"), list):
                w_shared, w_problems = sjson.remove_pointers(w_def, paths["wash"])
                r_shared, r_problems = sjson.remove_pointers(r_def, paths["router"])
                for problem in w_problems + r_problems:
                    state["unjudged"].append("definition_paths: %s (L1)" % problem)
                try:
                    if not w_problems and not r_problems and \
                            sjson.canonical_sha256(w_shared) != sjson.canonical_sha256(r_shared):
                        state["unjudged"].append("the two sides' shared parts do not hash alike (V5)")
                except ValueError as exc:
                    state["unjudged"].append("a shared part has no canonical form: %s" % exc)
            else:
                state["unjudged"].append("the map gives no definition_paths for the pair")
        if state["unjudged"]:
            continue
        # R7 and amendment 4 item 1: equal on the two sides
        for key in SAME_KEYS:
            if we.get(key) != re_.get(key) or type(we.get(key)) is not type(re_.get(key)):
                state["refused"].append("%s differs between the two sides (R7)" % key)
        # V5 and L1: the map
        problems = N.Map.pair_problems(entry_map, pair) if takeover_map is not None else ["no takeover map"]
        state["refused"].extend(problems)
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

