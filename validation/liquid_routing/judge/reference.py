"""The reader for the references' files (SPEC.md §7, amendment 5 L4) and C0 (CRITERIA.md §4).

C0 runs before any engine table is opened (amendment 5, C15): ``reference_invented.json`` first, then each
reference file. A file C0 refuses is read by nothing: every entry that needs it is not formed.
"""

import os

from . import sjson, num
from .num import dec, ZERO, ONE

KIND = "liquid-routing reference, version 1"
TOP_KEYS = ("arm", "cases", "checks", "constants", "events", "inputs_sha256", "kind", "planted_series", "plants",
            "plants_reported", "provenance", "reported", "worlds")
CLASSES = ("E", "R", "B", "S", "L", "U")  # amendment 1, item 5
CASE_KEYS = ("m_star", "m_R", "levels_exact", "levels_scheme", "D_star", "D_R", "A0", "H_def", "B_def")
PLANT_KEYS = ("plant", "check", "class", "world", "time_s", "step_s", "honest", "planted", "distance",
              "expected_tolerance", "margin", "no_margin")
EXCHANGE_KEYS = ("before", "sample", "supplied", "heat", "class", "time_s", "accuracy")
PORTION_KEYS = ("amount", "volume_pL", "loss", "resident", "arriving", "time_s", "accuracy", "class")
CLOSED = num.Decimal("1e-38")  # amendment 5, R8: a propagator or closed form
INTEGRAL = num.Decimal("1e-12")  # amendment 5, R8: an integral (arm 5's H_holder, arm 6's H_face)


def file_name(arm):
    return "reference_invented.json" if arm == 0 else "reference_arm%d.json" % arm


def worlds_of_arm(registry, arm):
    """The worlds an arm's file holds: those of the arm's judged, support and plant runs (arm 0: every one)."""
    names = set()
    for run in registry.runs.values():
        if run.arm == 7 or run.world not in registry.worlds:
            continue
        if run.role not in ("judged", "support", "plant"):
            continue  # a refused, stopped or recorded run reads no reference
        if arm == 0 or run.arm == arm:
            names.add(run.world)
    return sorted(names)


def arm_of_world(registry, world):
    arms = {r.arm for r in registry.runs.values() if r.world == world and r.role in ("judged", "support", "plant")}
    return min(arms) if arms else None


def required_series(world, arm):
    """The series the judge reads from a world's reference entries (the judged set, amendment 5 V1 and V9)."""
    holders = world.amount_holders()
    site_node = world.site_node()
    ligand = world.sites.get("ligand") if isinstance(world.sites, dict) else None
    names = []
    for sp in world.species:
        for i in holders:
            if i == site_node and sp == ligand:
                continue  # amendment 1, item 3: the E twin alone compares the site node's ligand
            if arm == 6 and world.flow_off() and sp in world.crossing_species() and i in world.nodes:
                continue  # amendment 5, V1: J0's n_T_A and n_T_B are published by nobody
            names.append("n_%s_%s" % (sp, i))
    if arm in (1, 2):
        return names + ["H_face"]
    for c in world.collectors:
        names.append("V_%s" % c)
    if arm in (3, 4, 5):
        names.extend("supplied_%s" % sp for sp in world.supplied_species())
    names.extend(world.label_series())
    if arm == 5:
        names.extend("H_%s" % i for i in world.heat_holders())
    if arm == 6:
        if not world.flow_off():
            names.extend(["H_face", "H_tot"])
    else:
        names.append("H_tot")
    return names


def accuracy_bound(world, arm, series, t):
    """Amendment 5, R8: 10⁻³⁸ of the entry's scale for a closed form, 10⁻¹² of it for an integral."""
    if series.startswith("n_") or series.startswith("supplied_"):
        sp = series.split("_")[1]
        return num.mul(CLOSED, world.N_x(sp, t))
    if series.startswith("label_"):
        return num.mul(CLOSED, world.N_x(world.label_species(), t))
    if series.startswith("V_"):
        return num.mul(CLOSED, world.V_end(series[2:]))
    if series.startswith("H_"):
        integral = (arm == 5 and series not in ("H_tot", "H_face")) or (arm == 6 and series == "H_face")
        return num.mul(INTEGRAL if integral else CLOSED, world.s_F(t))
    return None


class Reference:
    """One reference file: its parsed content, and whether C0 let it be read."""

    def __init__(self, path, arm):
        self.path = path
        self.arm = arm
        self.loaded = sjson.load(path) if path and os.path.exists(path) else None
        self.obj = self.loaded.obj if self.loaded and isinstance(self.loaded.obj, dict) else {}
        self.faults = []
        self.checks = []  # (name, passed)

    @property
    def ok(self):
        return self.loaded is not None and not self.faults

    @property
    def sha256(self):
        return self.loaded.sha256 if self.loaded else None

    def note(self, name, passed, detail=None):
        self.checks.append((name, bool(passed)))
        if not passed:
            self.faults.append(name + (": " + detail if detail else ""))
        return passed

    # --- reading, once C0 has passed ------------------------------------------------------------------

    def series(self, world, series):
        """{time (Decimal): (class, value, accuracy)} for one series, or None."""
        block = (self.obj.get("worlds") or {}).get(world, {})
        entry = (block.get("series") or {}).get(series)
        if not isinstance(entry, dict):
            return None
        out = {}
        for t, c, v, a in zip(block.get("times_s") or [], entry.get("class") or [], entry.get("value") or [],
                              entry.get("accuracy") or []):
            try:
                out[dec(float(t))] = (c, dec(v), dec(a))
            except (ValueError, TypeError):
                continue
        return out

    def entry(self, world, series, t):
        values = self.series(world, series)
        if values is None:
            return None
        return values.get(t)

    def case(self, world, step):
        return (self.obj.get("cases") or {}).get("%s|%r" % (world, step))

    def case_value(self, world, step, key, index=None):
        case = self.case(world, step)
        if not isinstance(case, dict):
            return None, None
        value = case.get(key)
        accuracy = (case.get("accuracy") or {}).get(key)
        try:
            if index is not None:
                return dec(value[index]), dec(accuracy[index])
            return dec(value), dec(accuracy)
        except (ValueError, TypeError, IndexError, KeyError):
            return None, None

    def exchange(self, world):
        """Arm 2's event block in its published form alone, one object a world (the reading note's J29, the lead's
        ruling; confirmed by structure at step 7)."""
        block = (self.obj.get("events") or {}).get(world)
        return block if isinstance(block, dict) else None

    def portions(self, world):
        block = (self.obj.get("events") or {}).get(world)
        return block if isinstance(block, list) else None

    def plants(self, plant=None):
        rows = self.obj.get("plants") or []
        rows = [r for r in rows if isinstance(r, dict)]
        if plant is None:
            return rows
        return [r for r in rows if r.get("plant") == plant]

    def planted(self, plant, key, series):
        """{time (Decimal): value} of a planted series (amendment 1 item 4, amendment 5 L4), or None."""
        block = ((self.obj.get("planted_series") or {}).get(plant) or {}).get(key)
        if not isinstance(block, dict):
            return None
        item = block.get(series)
        if not isinstance(item, dict):
            return None
        try:
            return {dec(float(t)): dec(v) for t, v in zip(item.get("times_s") or [], item.get("value") or [])}
        except (ValueError, TypeError):
            return None

    def reported(self, run_name):
        """plants_reported's entry for an engine plant (amendment 1 item 2, amendment 5 C12), in its published form
        alone (the reading note's J27, the lead's ruling): a list of objects, one an engine plant, named by its run."""
        block = self.obj.get("plants_reported")
        for item in (block if isinstance(block, list) else []):
            if isinstance(item, dict) and item.get("run") == run_name and not _reported_problems(item):
                return item
        return None


# --- C0 ----------------------------------------------------------------------------------------------


def _decimal(value):
    try:
        return dec(value) if isinstance(value, str) else None
    except (ValueError, TypeError):
        return None


REPORTED_KEYS = ("H_missing", "plant", "run", "step_s", "times_s", "world")


def _reported_problems(item):
    """The published form of a ``plants_reported`` entry (J27: keys, nesting and types, confirmed at step 7)."""
    if not isinstance(item, dict) or sorted(item) != sorted(REPORTED_KEYS):
        return ["an entry's keys are not %s" % (REPORTED_KEYS,)]
    problems = []
    if not (isinstance(item["plant"], str) and isinstance(item["run"], str) and isinstance(item["world"], str)):
        problems.append("plant, run and world are not strings")
    if not sjson.is_finite_number(item["step_s"]):
        problems.append("step_s is not a number")
    times, values = item["times_s"], item["H_missing"]
    if not (isinstance(times, list) and times and all(sjson.is_finite_number(t) for t in times)):
        problems.append("times_s is not a list of numbers")
    elif not (isinstance(values, list) and len(values) == len(times) and all(_decimal(v) is not None for v in values)):
        problems.append("H_missing is not a list of decimal strings beside times_s")
    return problems


def c0_file(registry, ref, inputs_sha256, plant_places=None):
    """C0 on one reference file (CRITERIA §4; amendments 1, 5 R8 and L4, 6 item 1)."""
    arm = ref.arm
    label = os.path.basename(ref.path or file_name(arm))
    if ref.loaded is None:
        ref.note(label + ": present", False, "the file is absent")
        return ref
    if not ref.note(label + ": strict JSON", ref.loaded.error is None and not ref.loaded.dups,
                    ref.loaded.error or ("duplicate keys at %s" % ", ".join(ref.loaded.dups[:3]))):
        return ref
    obj = ref.obj
    missing = [k for k in TOP_KEYS if k not in obj]
    ref.note(label + ": top-level keys", not missing, "missing %s" % missing)
    ref.note(label + ": kind", obj.get("kind") == KIND)
    ref.note(label + ": arm", obj.get("arm") == arm and not isinstance(obj.get("arm"), bool))
    ref.note(label + ": inputs_sha256", obj.get("inputs_sha256") == inputs_sha256)
    constants = obj.get("constants") if isinstance(obj.get("constants"), dict) else {}
    ref.note(label + ": constants", _decimal(constants.get("N_A")) == dec(num.N_A_LITERAL)
             and _decimal(constants.get("k_B")) == dec(num.K_B_LITERAL))  # J28 (the lead's ruling): exact decimal
    provenance = obj.get("provenance") if isinstance(obj.get("provenance"), dict) else {}
    ref.note(label + ": provenance", isinstance(provenance.get("revision"), str)
             and provenance.get("sha256_of_this_file_excluded") is True)
    checks = obj.get("checks")
    failing = [c.get("name") for c in (checks or []) if not (isinstance(c, dict) and c.get("passes") is True)]
    ref.note(label + ": every check passes", isinstance(checks, list) and bool(checks) and not failing,
             "not passing: %s" % failing[:5])
    for world_name in worlds_of_arm(registry, arm):
        _c0_world(registry, ref, label, world_name, arm)
    if arm in (0, 1):
        _c0_cases(registry, ref, label, arm)
    _c0_events(registry, ref, label, arm)
    _c0_reported(registry, ref, label, arm)
    _c0_plants(registry, ref, label, arm, plant_places)
    return ref


def _c0_reported(registry, ref, label, arm):
    """plants_reported in its published form (the reading note's J27): an entry for each engine plant of the file's
    arm (each one for the invented file), by its run's name."""
    block = ref.obj.get("plants_reported")
    problems = []
    if not isinstance(block, list):
        problems.append("plants_reported is not a list")
        block = []
    for item in block:
        problems.extend(_reported_problems(item))
    names = [item.get("run") for item in block if isinstance(item, dict)]
    for run in registry.runs.values():
        if run.role == "plant" and (arm == 0 or run.arm == arm) and names.count(run.name) != 1:
            problems.append("no single entry for %s" % run.name)
    ref.note(label + ": plants_reported in its published form", not problems, "; ".join(problems[:3]))


def _c0_world(registry, ref, label, world_name, arm):
    world = registry.worlds[world_name]
    world_arm = arm if arm else arm_of_world(registry, world_name)
    block = (ref.obj.get("worlds") or {}).get(world_name)
    name = "%s: world %s" % (label, world_name)
    if not ref.note(name + " present", isinstance(block, dict)):
        return
    times = block.get("times_s")
    if not ref.note(name + " times_s", isinstance(times, list) and all(sjson.is_finite_number(t) for t in times)):
        return
    times_d = [dec(float(t)) for t in times]
    wanted = [ZERO] if world_arm == 1 else world.reference_times()
    absent_times = [t for t in wanted if t not in times_d]
    ref.note(name + " times", not absent_times, "absent %s" % [num.fmt(t, 6) for t in absent_times[:5]])
    series = block.get("series") if isinstance(block.get("series"), dict) else {}
    absent = [s for s in required_series(world, world_arm) if s not in series]
    ref.note(name + " series", not absent, "absent %s" % absent[:6])
    for s_name, entry in sorted(series.items()):
        problems = _c0_series(world, world_arm, s_name, entry, times_d)
        ref.note("%s series %s" % (name, s_name), not problems, "; ".join(problems[:3]))


def _c0_series(world, arm, s_name, entry, times_d):
    problems = []
    if not isinstance(entry, dict):
        return ["not an object"]
    classes, values, accuracies = entry.get("class"), entry.get("value"), entry.get("accuracy")
    if not all(isinstance(x, list) and len(x) == len(times_d) for x in (classes, values, accuracies)):
        return ["class, value and accuracy are not parallel lists as long as times_s"]
    for t, c, v, a in zip(times_d, classes, values, accuracies):
        value, accuracy = _decimal(v), _decimal(a)
        if c not in CLASSES:
            problems.append("class %r at %s" % (c, num.fmt(t, 6)))
            continue
        if value is None or accuracy is None or accuracy < 0:
            problems.append("value or accuracy not a finite decimal string at %s" % num.fmt(t, 6))
            continue
        structural = world.structural_zero(s_name, t == 0)
        if structural and not (c == "E" and value == 0 and accuracy == 0):
            problems.append("SPEC §4's E entry is %s %s at %s" % (c, v, num.fmt(t, 6)))
        if c == "E" and not structural:
            problems.append("class E where SPEC §4 has no structural zero, at %s" % num.fmt(t, 6))
        bound = accuracy_bound(world, arm, s_name, t)
        if bound is not None and accuracy > bound:
            problems.append("accuracy above R8's bound at %s" % num.fmt(t, 6))
    return problems


def case_scales(world):
    """Amendment 5, R8 and amendment 6 item 1: amounts n₁ + n₂, heats s_F, A0 RT(Λ + 1), B_def max(s_F, it)."""
    total = num.add(*[world.start_total(sp) for sp in world.species])
    s_F = world.s_F(ZERO)
    return total, s_F, num.mul(world.RT, num.add(world.Lambda(), ONE))


def arm1_steps(registry, world_name):
    """Every step of an arm 1 world's judged ladders, with the retry's halving (amendment 2, item 3)."""
    steps = set()
    for heat in ("exact", "default"):
        ladder = registry.ladder(1, world_name, heat, with_retry=False)
        if len(ladder) >= 4:
            steps.update(r.step for r in ladder)
            steps.add(float(num.div(ladder[-1].step_lit, num.TWO)))  # amendment 7, item 7: the exact half
        else:
            steps.update(r.step for r in ladder)
    return sorted(steps, reverse=True)


def _c0_cases(registry, ref, label, arm):
    cases = ref.obj.get("cases") if isinstance(ref.obj.get("cases"), dict) else {}
    for world_name in worlds_of_arm(registry, arm):
        if arm_of_world(registry, world_name) != 1:
            continue
        world = registry.worlds[world_name]
        total, s_F, a0_scale = case_scales(world)
        for step in arm1_steps(registry, world_name):
            key = "%s|%r" % (world_name, step)
            case = cases.get(key)
            name = "%s: case %s" % (label, key)
            if not ref.note(name + " present", isinstance(case, dict)):
                continue
            accuracy = case.get("accuracy") if isinstance(case.get("accuracy"), dict) else {}
            problems = []
            for k in CASE_KEYS:
                value, acc = case.get(k), accuracy.get(k)
                pairs = list(zip(value, acc)) if k.startswith("levels") and isinstance(value, list) and \
                    isinstance(acc, list) and len(value) == 2 == len(acc) else [(value, acc)]
                if k.startswith("levels") and len(pairs) != 2:
                    problems.append("%s is not two values with two accuracies" % k)
                    continue
                for v, a in pairs:
                    vd, ad = _decimal(v), _decimal(a)
                    if vd is None or ad is None or ad < 0:
                        problems.append("%s or its accuracy is not a finite decimal string" % k)
                        continue
                    if k in ("m_star", "m_R") or k.startswith("levels"):
                        scale = total
                    elif k == "A0":
                        scale = a0_scale
                    elif k == "B_def":
                        scale = max(s_F, num.absd(vd))  # amendment 6, item 1
                    else:
                        scale = s_F
                    if ad > num.mul(CLOSED, scale):
                        problems.append("%s's accuracy is above R8's bound" % k)
            ref.note(name, not problems, "; ".join(problems[:3]))


def _c0_events(registry, ref, label, arm):
    events = ref.obj.get("events") if isinstance(ref.obj.get("events"), dict) else {}
    for world_name in worlds_of_arm(registry, arm):
        world = registry.worlds[world_name]
        world_arm = arm if arm else arm_of_world(registry, world_name)
        if world.exchanges() and world_arm == 2:
            # the reading note's J29: the published form alone, one object a world with an exchange
            block = events.get(world_name)
            blocks = [block]
            name = "%s: events %s" % (label, world_name)
            ok = isinstance(block, dict) and len(world.exchanges()) == 1
            if not ref.note(name + " present", ok):
                continue
            for block, event in zip(blocks, world.exchanges()):
                ref.note(name, not _c0_exchange(world, block, event), "; ".join(_c0_exchange(world, block, event)[:3]))
        if world.deliveries() and world_arm == 4:
            block = events.get(world_name)
            name = "%s: events %s" % (label, world_name)
            if not ref.note(name + " present", isinstance(block, list) and len(block) == len(world.deliveries())):
                continue
            problems = []
            for index, (item, event) in enumerate(zip(block, world.deliveries())):
                problems.extend(_c0_portion(world, item, event, index == 0))
            ref.note(name, not problems, "; ".join(problems[:3]))


def _c0_exchange(world, block, event):
    problems = ["missing %s" % k for k in EXCHANGE_KEYS if k not in block]
    if problems:
        return problems
    te = dec(float(event["time_s"]))
    if not (sjson.is_finite_number(block["time_s"]) and dec(float(block["time_s"])) == te):
        problems.append("time_s is not the exchange's")
    accuracy = block.get("accuracy") if isinstance(block.get("accuracy"), dict) else {}
    sp = sorted((event.get("buffer_mM") or {"T": 0}).keys())[0]
    for key in ("before", "sample", "supplied", "heat"):
        value, acc = _decimal(block.get(key)), _decimal(accuracy.get(key))
        if value is None or acc is None or acc < 0:
            problems.append("%s or its accuracy is not a finite decimal string (reading J29)" % key)
            continue
        scale = world.s_F(te, own=event) if key == "heat" else world.N_x(sp, te)  # amendment 5, C3
        if acc > num.mul(CLOSED, scale):
            problems.append("%s's accuracy is above R8's bound" % key)
    return problems


def _c0_portion(world, item, event, first):
    if not isinstance(item, dict):
        return ["a portion that is not an object"]
    problems = ["missing %s" % k for k in PORTION_KEYS if k not in item]
    if problems:
        return problems
    te = dec(float(event["time_s"]))
    accuracy = item.get("accuracy") if isinstance(item.get("accuracy"), dict) else {}
    classes = item.get("class") if isinstance(item.get("class"), dict) else {}
    sp = world.species[0] if world.species else "T"
    for key in ("amount", "volume_pL", "loss", "resident", "arriving"):
        value, acc = _decimal(item.get(key)), _decimal(accuracy.get(key))
        if value is None or acc is None or acc < 0:
            problems.append("%s or its accuracy is not a finite decimal string" % key)
            continue
        if key == "amount":
            scale = world.N_x(sp, te, own=event)
        elif key == "volume_pL":
            scale = world.V_end(event.get("to"))
        else:
            scale = world.s_F(te, own=event)
        if acc > num.mul(CLOSED, scale):
            problems.append("%s's accuracy is above R8's bound" % key)
    for key in ("amount", "loss", "volume_pL"):
        if classes.get(key) not in CLASSES:
            problems.append("class of %s is not one of %s" % (key, CLASSES))
    if first:
        if not (classes.get("loss") == "E" and _decimal(item.get("loss")) == 0 and _decimal(accuracy.get("loss")) == 0):
            problems.append("the first portion's loss is not class E, 0, accuracy 0 (SPEC §4)")
    elif classes.get("loss") == "E":
        problems.append("a later portion's loss is class E")
    return problems


def _c0_plants(registry, ref, label, arm, plant_places):
    plants = ref.obj.get("plants")
    if not ref.note(label + ": plants is a list", isinstance(plants, list)):
        return
    problems = []
    for row in plants:
        if not isinstance(row, dict):
            problems.append("a row that is not an object")
            continue
        absent = [k for k in PLANT_KEYS if k not in row]
        if absent:
            problems.append("%s row lacks %s" % (row.get("plant"), absent))
            continue
        if str(row.get("plant")).startswith("P16") and "heat" not in row:
            problems.append("a P16 row lacks heat (amendment 6, item 3)")
        distance = _decimal(row.get("distance"))
        if row.get("no_margin") is True:
            if not (distance is not None and distance != 0 and _decimal(row.get("expected_tolerance")) == 0
                    and row.get("margin") is None):
                problems.append("%s: a plant with no margin needs a non-zero distance, expected_tolerance \"0\" "
                                "and margin null (amendment 1, item 2)" % row.get("plant"))
        elif row.get("no_margin") is False:
            margin = _decimal(row.get("margin"))
            tolerance = _decimal(row.get("expected_tolerance"))
            if margin is None or margin < 10:
                problems.append("%s at %s: margin below 10 (CRITERIA §6.2)" % (row.get("plant"), row.get("world")))
            elif distance is None or tolerance is None or tolerance <= 0 or num.div(distance, tolerance) < 10:
                problems.append("%s at %s: distance over expected_tolerance below 10 (reading J30)"
                                % (row.get("plant"), row.get("world")))
        else:
            problems.append("%s: no_margin is not a boolean" % row.get("plant"))
    ref.note(label + ": plant rows and margins", not problems, "; ".join(problems[:4]))
    if plant_places:
        absent = []
        for plant, world, step, heat in plant_places:
            rows = [r for r in ref.plants() if r.get("plant") == plant and r.get("world") == world
                    and (step is None or (sjson.is_finite_number(r.get("step_s")) and float(r["step_s"]) == step))
                    and (heat is None or r.get("heat") == heat)]
            if not rows:
                absent.append("%s %s %r%s" % (plant, world, step, "" if heat is None else " " + heat))
        ref.note(label + ": every plant place CRITERIA §6.1 names has a row", not absent,
                 "absent %s (amendment 7, item 10)" % absent[:6])
