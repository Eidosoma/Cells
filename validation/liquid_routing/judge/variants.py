"""Every occurrence judged (amendment 7, items 2 and 4).

- **A repeated key** (item 2): a table with a duplicate key is refused as a table whose hash departs is, and every
  entry that can be formed from it is judged: an entry that a repeated key reaches is formed from each of the key's
  occurrences, and where two keys repeat on one entry, from every combination of their occurrences. A fail in any
  stands. Every other file the judge reads is read the same way: the strings note and the takeover map (a refused
  reference is item 17's, and C0 reads nothing of it).
- **A name found twice** (item 4): in two files' ``runs`` of one phase, the run is refused with a provenance fault,
  and every entry under that name is judged as that run, a fail in any standing.

Each such place is a *unit* with its occurrences. A combination sets every unit, and the judge forms everything
once for it. The combinations are chosen so that, for every judged entry, every combination of the units that reach
the runs it reads is formed (a unit inside a run's entry reaches that run; one elsewhere in a table reaches every run
of that table; the note's reach every run, and the map's every pair). An entry's runs are its ``reads``, found by
judging, so the combinations are extended until no entry adds a new set. The merged record takes, for every entry,
run, arm, line, request and plant, the worst outcome over the combinations formed: a fail in any stands.
"""

import itertools
import json

from . import sjson

CAP = 512  # combinations; past it the judge stops and says so, rather than leave a combination unformed

RANK = {"fail": 5, "not caught": 5, "inconclusive": 4, "unscorable": 4, "not formed": 3, "reported": 1, "pass": 0,
        "caught": 0}


class Unit:
    def __init__(self, kind, where, pointer, count, reach, default):
        self.kind = kind          # "table", "note", "map" or "names"
        self.where = where        # the file's label, or the run's name for "names"
        self.pointer = pointer
        self.count = count
        self.reach = reach        # the run names it reaches, or None for every run
        self.default = default

    @property
    def key(self):
        return (self.kind, self.where, self.pointer)

    def describe(self):
        if self.kind == "names":
            return "the name %r, found in %d files' runs (amendment 7, item 4)" % (self.where, self.count)
        return "%s %s at %s: %d occurrences (amendment 7, item 2)" % (self.kind, self.where, self.pointer, self.count)


def _default_index(loaded_obj, pointer):
    """The occurrence a plain reading takes at a site: its last."""
    node = loaded_obj
    tokens = sjson.pointer_tokens(pointer)
    for token in tokens[:-1]:
        if isinstance(node, dict):
            node = node.get(token)
        elif isinstance(node, list) and token.isdigit() and int(token) < len(node):
            node = node[int(token)]
        else:
            return 0
    alts = getattr(node, "alts", None) or {}
    values = alts.get(tokens[-1]) if tokens else None
    if not values:
        return 0
    distinct = sjson._distinct(values)
    last = sjson._key(values[-1])
    return [i for i, v in enumerate(distinct) if sjson._key(v) == last][0]


def units_of(files, note, takeover_map, base_record, registry, phase_names):
    units = []
    for table in files:
        if not table.sites:
            continue
        names = set()
        for obj in _occurrence_objects(table):
            runs = obj.get("runs") if isinstance(obj, dict) else None
            names |= set(runs) if isinstance(runs, dict) else set()
        for pointer, count in sorted(table.sites.items()):
            tokens = sjson.pointer_tokens(pointer)
            reach = {tokens[1]} if len(tokens) > 2 and tokens[0] == "runs" else set(names)
            units.append(Unit("table", table.label, pointer, count, reach & set(phase_names) or reach,
                              _default_index(table.loaded.obj, pointer)))
    for kind, source in (("note", note), ("map", takeover_map)):
        if source is None or not getattr(source, "sites", None):
            continue
        reach = None if kind == "note" else {n for n in phase_names if registry.runs[n].arm == 7}
        for pointer, count in sorted(source.sites.items()):
            units.append(Unit(kind, kind, pointer, count, reach, _default_index(source.loaded.obj, pointer)))
    for name, info in sorted(base_record["runs"].items()):
        count = info.get("occurrences") or 0
        if count > 1:
            units.append(Unit("names", name, "", count, {name}, 0))
    return units


def _occurrence_objects(table):
    """Every resolution of a table's top level that could name runs (its ``runs`` key's occurrences)."""
    obj = table.loaded.obj
    if not isinstance(obj, dict):
        return []
    alts = getattr(obj, "alts", None) or {}
    if "runs" in alts:
        return [{"runs": value} for value in alts["runs"]]
    return [obj]


def apply(choice, files, note, takeover_map):
    """Set every file, the note and the map to one combination's occurrences."""
    by_file = choice.get("tables", {})
    for table in files:
        table.set_choices(by_file.get(table.label, {}))
    if note is not None and hasattr(note, "set_choices"):
        note.set_choices(choice.get("note", {}))
    if takeover_map is not None and hasattr(takeover_map, "set_choices"):
        takeover_map.set_choices(choice.get("map", {}))


def _choice(units, assignment):
    choice = {"tables": {}, "note": {}, "map": {}, "names": {}}
    for unit in units:
        index = assignment.get(unit.key, unit.default)
        if unit.kind == "table":
            choice["tables"].setdefault(unit.where, {})[unit.pointer] = index
        elif unit.kind in ("note", "map"):
            choice[unit.kind][unit.pointer] = index
        else:
            choice["names"][unit.where] = index
    return choice


def _read_sets(record):
    sets = {tuple(sorted(e.get("reads") or [e["run"]])) for e in record["entries"]}
    sets |= {(name,) for name in record["runs"]}
    return sets


def _reaching(units, read_set):
    names = set(read_set)
    return [u for u in units if u.reach is None or u.reach & names]


def judge_every_combination(registry, files, note, takeover_map, phase, once):
    from .phase import phase_runs
    phase_names = phase_runs(registry, phase)
    base_choice = {"tables": {}, "note": {}, "map": {}, "names": {}}
    base = once(base_choice)
    units = units_of(files, note, takeover_map, base, registry, phase_names)
    if not units:
        return base
    full = lambda a: {u.key: a.get(u.key, u.default) for u in units}
    formed = [(full({}), base)]
    seen_sets = set()
    while True:
        sets = set()
        for _assignment, record in formed:
            sets |= _read_sets(record)
        new_sets = sorted(sets - seen_sets)
        seen_sets |= sets
        pending = []
        for read_set in sorted(seen_sets):
            reaching = _reaching(units, read_set)
            if not reaching:
                continue
            for combo in itertools.product(*[range(u.count) for u in reaching]):
                wanted = {u.key: c for u, c in zip(reaching, combo)}
                if any(all(a[k] == v for k, v in wanted.items()) for a, _r in formed):
                    continue
                for partial in pending:
                    if all(partial.get(k, v) == v for k, v in wanted.items()):
                        partial.update(wanted)
                        break
                else:
                    pending.append(dict(wanted))
        if not pending and not new_sets:
            break
        if not pending:
            continue
        if len(formed) + len(pending) > CAP:
            raise SystemExit("amendment 7, items 2 and 4: the occurrences of repeated keys and twice-found names need "
                             "more than %d combinations to form every entry from every combination; the judge stops "
                             "here rather than leave one unformed" % CAP)
        for partial in pending:
            assignment = full(partial)
            formed.append((assignment, once(_choice(units, assignment))))
    return merge(formed, units)


# --- the merged record: the worst outcome over the combinations formed ---------------------------------------


def _rank(value):
    return RANK.get(value, -1) if isinstance(value, str) else -1


def _entry_key(entry):
    return (entry["run"], entry["readout"], entry["class"], entry["time_s"] or "")


def _union(lists):
    out, seen = [], set()
    for items in lists:
        for item in items or []:
            key = json.dumps(item, sort_keys=True, default=str)
            if key not in seen:
                seen.add(key)
                out.append(item)
    return out


def _merge_tree(values):
    present = [v for v in values if v is not None]
    if not present:
        return None
    if all(isinstance(v, dict) for v in present):
        out = {}
        worst = None
        if all("verdict" in v for v in present):
            worst = max(present, key=lambda v: _rank(v.get("verdict")))
            out.update(worst)
        for key in sorted({k for v in present for k in v}):
            items = [v.get(key) for v in present]
            if key == "verdict":
                out[key] = max((i for i in items if i is not None), key=_rank, default=None)
            elif key in ("causes", "plants", "places", "controls", "margins", "flags"):
                out[key] = _union(items)
            elif key == "provisional":
                out[key] = any(bool(i) for i in items)
            elif any(isinstance(i, dict) for i in items):
                out[key] = _merge_tree(items)
            elif worst is not None and key in worst:
                out[key] = worst[key]  # the worst combination's own cause, status and counts
            else:
                out[key] = _merge_tree(items)
        return out
    if all(isinstance(v, list) for v in present):
        return _union(present)
    return present[0]


def merge(formed, units):
    records = [record for _a, record in formed]
    base = dict(records[0])
    entries = {}
    for index, record in enumerate(records):
        for entry in record["entries"]:
            key = _entry_key(entry)
            if key not in entries or _rank(entry["verdict"]) > _rank(entries[key]["verdict"]):
                chosen = dict(entry)
                if index:
                    chosen["combination"] = index
                entries[key] = chosen
    base["entries"] = [entries[k] for k in sorted(entries)]
    base["runs"] = _merge_tree([r["runs"] for r in records])
    base["arms"] = _merge_tree([r["arms"] for r in records])
    base["requests"] = _merge_tree([r["requests"] for r in records])
    base["plants"] = _merge_tree([r["plants"] for r in records])
    base["flags"] = _union([r["flags"] for r in records])
    base["retry_owed"] = sorted(set().union(*[set(r["retry_owed"]) for r in records]))
    base["combinations"] = {
        "why": "amendment 7, items 2 and 4: every entry formed from each occurrence, and every combination of the "
               "occurrences that reach one entry; a fail in any stands",
        "units": [u.describe() for u in units],
        "formed": [{"%s %s %s" % k: v for k, v in sorted(a.items())} for a, _r in formed]}
    return base
