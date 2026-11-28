"""A phase's tables, read against the registration: CRITERIA.md §4's faults, with amendments 4 and 5.

Phase 1 holds arms 1 to 5 and 7 (``table/``, and ``table-retry/`` after the first pass); phase 2 holds arm 6
(``table-arm6/`` and ``table-arm6-retry/``); the rehearsal (phase 0) holds ``table-rehearsal/``, arm 0.
"Missing" is decided over all of a phase's tables together (amendment 5, V3).
"""

import math

from . import num, sjson, table as T
from .num import dec

ARMS = {0: (1, 2, 3, 4, 5, 6, 7), 1: (1, 2, 3, 4, 5, 7), 2: (6,)}


def phase_runs(registry, phase):
    arms = ARMS[phase]
    return sorted(n for n, r in registry.runs.items() if r.arm in arms)


# --- the echo (CRITERIA §4's first row; amendment 4 items 3 and 5; amendment 5 R1, R6 and V2) -----------------------


def _number_equal(a, b):
    """Numbers to 10⁻¹² relative, exact zeros; a JSON 4 equals 4.0 (amendment 5, R1)."""
    a, b = sjson.as_double(a), sjson.as_double(b)
    if a is None or b is None or not (math.isfinite(a) and math.isfinite(b)):
        return False
    if a == 0 or b == 0:
        return a == 0 and b == 0
    return abs(a - b) <= 1e-12 * max(abs(a), abs(b))


def echo_departures(expected, actual, path=""):
    out = []
    if sjson.is_number(expected):
        if not sjson.is_number(actual) or not _number_equal(expected, actual):
            out.append(path or "/")
        return out
    if isinstance(expected, bool) or expected is None or isinstance(expected, str):
        if type(actual) is not type(expected) or actual != expected:
            out.append(path or "/")
        return out
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return [path or "/"]
        # amendment 7, item 5: the opening does not reach inside inputs. At every level the echo holds exactly the
        # keys of its world's block, without outputs_s and compare_s, with step_s (the expected block is so formed,
        # World.echo), so an echo that carries outputs_s or compare_s departs too
        keys_e = set(expected)
        keys_a = set(actual)
        for key in sorted(keys_e ^ keys_a):
            out.append("%s/%s (%s)" % (path, key, "absent" if key in keys_e else "extra"))
        for key in sorted(keys_e & keys_a):
            sub = "%s/%s" % (path, key)
            if key == "links_pL_per_s":
                out.extend(_set_departures(expected[key], actual[key], sub, ordered=True))
            elif key == "faces_pL_per_s":
                out.extend(_set_departures(expected[key], actual[key], sub, ordered=False))
            elif key == "events" and expected[key] in (None, []) and actual[key] in (None, []):
                continue  # R1: null equals [] for events
            else:
                out.extend(echo_departures(expected[key], actual[key], sub))
        return out
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return [path or "/"]
        for index, (e, a) in enumerate(zip(expected, actual)):
            out.extend(echo_departures(e, a, "%s/%d" % (path, index)))
        return out
    return [path or "/"]


def _set_departures(expected, actual, path, ordered):
    """Links as a set of ordered pairs, faces as a set of unordered pairs (R1)."""
    if not isinstance(actual, list) or not all(isinstance(x, list) and len(x) == 3 for x in actual):
        return [path]
    def key(item):
        ends = (item[0], item[1]) if ordered else tuple(sorted((item[0], item[1])))
        return ends
    exp = {}
    for item in expected:
        exp.setdefault(key(item), []).append(item[2])
    act = {}
    for item in actual:
        if not (isinstance(item[0], str) and isinstance(item[1], str)):
            return [path]
        act.setdefault(key(item), []).append(item[2])
    out = []
    for ends in sorted(set(exp) | set(act)):
        if len(exp.get(ends, [])) != 1 or len(act.get(ends, [])) != 1:
            out.append("%s %s" % (path, "→".join(ends)))
            continue
        out.extend(echo_departures(exp[ends][0], act[ends][0], "%s %s" % (path, "→".join(ends))))
    return out


def check_echo(registry, note, item):
    run, entry = item.run, item.entry
    if run.arm == 7:
        # amendment 7, item 8: in arm 7 an inputs other than {} and operators that depart from the note refuse the
        # pair, and its digests are still compared; neither makes the pair a departing echo
        if entry.get("inputs") != {}:
            item.pair_faults.append("inputs is not {} (amendment 4, item 1; amendment 7, item 8)")
        if note.refused:
            item.provenance.append("the strings note is refused (amendment 7, item 2): %s" % "; ".join(note.refused[:2]))
            return
        expected, cause = note.expected_for(registry, run, "operators")
        if cause or entry.get("operators") != expected:
            item.pair_faults.append("operators departs from the strings note (R6; amendment 7, item 8)")
        return
    world = registry.worlds[run.world]
    # TABLE §3 and amendment 7, item 5: every run's inputs, a run refused at parse's too, is its world's block as
    # registered, with its step_s and end_s a number, key for key, never the engine's raw definition
    expected_inputs = world.echo(run.step, no_router=run.no_router)
    departures = echo_departures(expected_inputs, entry.get("inputs"))
    if departures:
        item.echo.append("inputs departs at %s" % ", ".join(departures[:4]))
    if world.has_face and entry.get("heat") != run.heat:
        item.echo.append("heat is not the registered %r (amendment 4, item 5)" % run.heat)
    if note.refused:
        # amendment 7, item 2: a refused strings note refuses every run it binds, and their readouts are still
        # judged, a fail standing; R6's comparison with it is recorded for the checker and makes no departing echo
        item.provenance.append("the strings note is refused (amendment 7, item 2): %s" % "; ".join(note.refused[:2]))
        for key, label in (("solver", None), ("heat_ids", "heat_id"), ("operators", "operators")):
            if key == "solver":
                differs = entry.get("solver") != note.ids("solver")
            else:
                expected, cause = note.expected_for(registry, run, key)
                differs = bool(cause) or entry.get(label) != expected
            if differs:
                item.flags.append((label or key, "departs from the refused strings note (R6; amendment 7, item 2)"))
        return
    if entry.get("solver") != note.ids("solver"):
        item.echo.append("solver is not the strings note's (R6)")
    expected, cause = note.expected_for(registry, run, "heat_ids")
    if cause or entry.get("heat_id") != expected:
        item.echo.append("heat_id departs from the strings note (R6)%s" % (": " + cause if cause else ""))
    expected, cause = note.expected_for(registry, run, "operators")
    if cause or entry.get("operators") != expected:
        item.echo.append("operators departs from the strings note (R6)%s" % (": " + cause if cause else ""))


# --- provenance (CRITERIA §4's third row; amendment 5 R4 to R7, C7, V5) ---------------------------------------------


def check_provenance(registry, note, item, phase):
    run, entry = item.run, item.entry
    source = entry.get("source")
    if not isinstance(source, dict):
        item.provenance.append("source is not an object")
        source = {}
    for key, kind in T.SOURCE_KEYS.items():
        value = source.get(key)
        ok = T.is_int(value) if kind is int else isinstance(value, kind)
        if not ok:
            item.provenance.append("source is incomplete: %s" % key)
    if source.get("checkout_dirty") is True:
        item.provenance.append("checkout_dirty is true")
    if isinstance(source.get("snapshot"), str) and not source["snapshot"]:
        item.provenance.append("the snapshot is missing")
    revision = note.revision
    if phase == 0 and run.arm == 6:
        revision = note.lift_revision  # amendment 5, L3: the rehearsal's revision is checked against its own note
    if source.get("engine_revision") != revision:
        item.provenance.append("engine_revision is not the %s revision" %
                               ("lift branch's" if phase == 0 and run.arm == 6 else "strings note's"))
    if isinstance(source.get("snapshot_patch_sha256"), str) and source["snapshot_patch_sha256"] != sjson.EMPTY_SHA256:
        item.provenance.append("snapshot_patch_sha256 is not an empty file's (R6)")
    if T.is_int(source.get("blas_threads")) and source["blas_threads"] != 1:
        item.flags.append(("source/blas_threads", "not 1 (amendment 4, item 9)"))
    if not (isinstance(entry.get("record"), str) and entry["record"]):
        item.provenance.append("record is missing")
    if not sjson.is_hex(entry.get("record_sha256"), 64):
        item.provenance.append("record_sha256 is missing or not 64 hex digits")
    if entry.get("host_patch") is not None and run.role != "plant":
        item.provenance.append("a host_patch outside role plant (R4)")
    if entry.get("host_patch") is not None and not (isinstance(entry["host_patch"], dict)
                                                    and isinstance(entry["host_patch"].get("id"), str)
                                                    and isinstance(entry["host_patch"].get("change"), str)):
        item.provenance.append("host_patch is not null or {id, change}")
    status = entry.get("status")
    if status not in ("completed", "refused"):
        item.provenance.append("status is not completed or refused")
    refusal = entry.get("refusal")
    if status == "completed" and refusal is not None:
        item.provenance.append("a completed run's refusal is not null (R7)")
    if status == "refused" and (refusal is None or not T.refusal_ok(refusal)):
        item.provenance.append("a refused run's refusal is null or malformed (R7)")
    _own_keys(registry, item)


def _own_keys(registry, item):
    """R7: world, variant, step_s and steps; the restart; an expected stop's rows (arms 1 to 6)."""
    run, entry = item.run, item.entry
    if run.arm == 7:
        if entry.get("world") != run.pair:
            item.provenance.append("world is not the pair (amendment 4, item 1)")
        return
    world = registry.worlds[run.world]
    if entry.get("world") != run.world:
        item.provenance.append("world is not the registered run's (R7)")
    if entry.get("variant") != run.variant or (entry.get("variant") is None) != (run.variant is None):
        item.provenance.append("variant is not the registered run's (R7)")
    step = sjson.as_double(entry.get("step_s"))
    if step is None or step != run.step:
        item.provenance.append("step_s is not the registered run's (R7; reading J07: the registered double, bit for "
                               "bit)")
    if not T.is_int(entry.get("steps")) or entry["steps"] != world.grid_count(run.step, run.step_lit):
        item.provenance.append("steps is not the declared grid's count (R7)")
    restart = entry.get("restart")
    restart_time = run.restart_time()
    if restart_time is None:
        if restart is not None:
            item.provenance.append("restart is not null outside the restart run (amendment 4, item 4)")
    else:
        if not isinstance(restart, dict):
            item.provenance.append("the restart run's restart is null (R7)")
        else:
            time_s = sjson.as_double(restart.get("time_s"))
            index = restart.get("step_index")
            S = num.steps_on_grid(run.restart_literal(), run.step_lit)  # amendment 7, item 7: exact, on literals
            if time_s is None or time_s != restart_time:
                item.provenance.append("restart.time_s is not its variant's time (R7)")
            if not T.is_int(index) or index != S:
                item.provenance.append("restart.step_index is not that time over its step (R7, D9)")
    if run.role == "expected stop" and item.stopped:
        t = entry.get("t")
        time_s = sjson.as_double((entry.get("refusal") or {}).get("time_s"))
        if not (isinstance(t, list) and len(t) >= 1) or time_s is None or not time_s > 0:
            item.provenance.append("the expected stop does not hold its rows and a positive time_s (R7)")


def check_events(registry, item):
    """R5: in a completed run of arms 1 to 6 the events' count, kind, time and node are the world's; a prefix in a
    stopped run. A departure is a provenance fault."""
    run, entry = item.run, item.entry
    if run.arm == 7:
        return
    world = registry.worlds[run.world]
    registered = list(world.events)
    events = entry.get("events")
    if not item.completed and not item.stopped:
        return
    if not isinstance(events, list):
        item.provenance.append("events is not a list (R5)")
        return
    if (item.completed and len(events) != len(registered)) or (item.stopped and len(events) > len(registered)):
        item.provenance.append("the events' count is not the world's (R5)")
        return
    for got, want in zip(events, registered):
        if not isinstance(got, dict) or got.get("kind") != want.get("kind"):
            item.provenance.append("an event's kind is not the world's (R5)")
            return
        if not (sjson.is_finite_number(got.get("time_s"))
                and abs(dec(float(got["time_s"])) - dec(float(want["time_s"]))) <= T.TIME_MATCH):
            item.provenance.append("an event's time is not the world's (R5)")
            return
        if want.get("kind") == "exchange" and got.get("node") != want.get("node"):
            item.provenance.append("an event's node is not the world's (R5)")
            return


def recorded_flags(item):
    entry = item.entry
    if item.run.role == "expected refusal" and sjson.as_double(entry.get("largest_ion_change_fmol")) != 0.0:
        item.flags.append(("largest_ion_change_fmol", "the expected refusal's is not 0.0 (V2)"))
    if item.run.arm != 7 and isinstance(entry.get("digests"), dict) and entry["digests"]:
        item.flags.append(("digests", "not {} outside arm 7"))
    series = entry.get("series") if isinstance(entry.get("series"), dict) else {}
    transfer = series.get("transfer_T")
    if item.run.arm in (1, 2) and item.completed and transfer is None:
        item.flags.append(("series/transfer_T", "recorded-only series missing"))
    if item.extra_rows:
        item.flags.append(("t", "%d extra rows, recorded (C7)" % len(item.extra_rows)))
    if item.stopped:
        time_s = sjson.as_double((entry.get("refusal") or {}).get("time_s"))
        if time_s is not None and any(t is not None and t >= time_s - 1e-12 for t in item.t):
            item.flags.append(("t", "a row at or after the row that failed (R10)"))


def outputs_for(registry, run):
    world = registry.worlds[run.world]
    outs = world.outputs(run.step, run.step_lit)
    restart = run.restart_time()
    if restart is not None:
        outs = [(S, t) for S, t in outs if t >= dec(restart)]
    return outs


def read_tables(folders, sample_hashes=()):
    files = []
    for folder in folders:
        files.extend(T.read_folder(folder, sample_hashes))
    return files


def build(registry, note, folders, phase, sample_hashes=(), files=None, occurrence=None):
    """Read the phase's tables and classify every fault of every registered run found in them. ``files`` are tables
    already read, each set to the combination of occurrences being judged, and ``occurrence`` names the occurrence
    of a name found twice that this combination judges (amendment 7, items 2 and 4)."""
    if files is None:
        files = read_tables(folders, sample_hashes)
    names = phase_runs(registry, phase)
    found, unknown = T.collect(registry, files, names, occurrence)
    flags = []
    candidates = registry.retry_candidates()
    for label, name in unknown:
        what = ("a retry run that is present and not owed: recorded, flagged, not judged (V3)"
                if name in candidates else "a run name the registration does not list: ignored and recorded")
        flags.append({"file": label, "run": name, "key": "", "what": what})
    if phase == 0:
        for table in files:
            for name in table.runs():
                if not name.startswith("inv-"):
                    flags.append({"file": table.label, "run": name, "key": "",
                                  "what": "a rehearsal run without the inv- prefix: a fault of the rehearsal"})
    for item in found.values():
        if item.entry is None or item.integrity:
            continue
        if not isinstance(item.entry, dict):
            item.integrity.append("the entry is not an object")
            continue
        for key, what in T._type_problems(item.entry, item.run.name):
            head = key.split("/")[0]
            if head in T.ECHO_KEYS and item.run.arm == 7:
                item.pair_faults.append("%s %s (amendment 7, item 8)" % (key, what))
            elif head in T.ECHO_KEYS:
                item.echo.append("%s %s" % (key, what))
            elif head in ("definition", "checks", "largest_ion_change_fmol"):
                item.flags.append((key, what))  # recorded only; arm 7's definition is judged by arm7.py
            elif head == "digests" and item.run.arm != 7:
                item.flags.append((key, what))
            # every other key is judged where it is read: provenance below, readouts by row_match and the arms
        for key in T.ENTRY_KEYS:
            if key not in item.entry and key not in T.ECHO_KEYS and \
                    key not in ("definition", "checks", "largest_ion_change_fmol", "t", "series", "events") and \
                    not (key == "digests" and item.run.arm != 7):
                item.provenance.append("%s is absent (TABLE §3: every entry holds all its keys)" % key)
        check_echo(registry, note, item)
        check_provenance(registry, note, item, phase)
        check_events(registry, item)
        if item.run.arm != 7:
            T.row_match(item, outputs_for(registry, item.run))
            T.read_series(item)
        recorded_flags(item)
    shared = {}
    for name, item in found.items():
        if item.entry is not None and isinstance(item.entry, dict) and sjson.is_hex(item.entry.get("record_sha256"), 64):
            shared.setdefault(item.entry["record_sha256"].lower(), []).append(name)
    for digest, names_sharing in shared.items():
        if len(names_sharing) > 1:
            for name in names_sharing:
                found[name].provenance.append("its record_sha256 is shared with %d other runs (V5)"
                                              % (len(names_sharing) - 1))
    for item in found.values():
        for key, what in item.flags:
            flags.append({"file": item.file.label if item.file else None, "run": item.run.name, "key": key,
                          "what": what})
    for table in files:
        for key, what in table.flags:
            flags.append({"file": table.label, "run": None, "key": key, "what": what})
    return files, found, flags
