"""The plants of CRITERIA.md section 6.1 and LAWS.md section 11: what each names, where it stands, and which
request reads it. The rules are generic over worlds; the registered record and mapping places are
CRITERIA.md section 6.1's table, transcribed as data and read in the registered mode alone. At the rehearsal
the engine plants' places are the invented runs', and the record and mapping plants' are the invented
reference's plant rows (SPEC.md section 7: every plant P1 to P21 has one place)."""

from fractions import Fraction

from .notes import DEFAULT_ROLES
from .registry import HOLDS

ENGINE = "engine"
RECORD = "record"
MAPPING = "mapping"

PLANTS = {
    "P1": {"kind": ENGINE, "request": "FR-62", "stop_roles": ["rotor_energy"]},
    "P2": {"kind": ENGINE, "request": "FR-62", "stop_roles": ["energy"]},
    "P3": {"kind": ENGINE, "request": "FR-62", "stop_roles": ["rotor_turns"]},
    "P4": {"kind": ENGINE, "request": "FR-62", "stop_roles": []},
    "P5": {"kind": ENGINE, "request": "FR-61", "stop_roles": ["rotor_energy"]},
    "P6": {"kind": ENGINE, "request": "FR-61", "stop_roles": []},
    "P7": {"kind": ENGINE, "request": "FR-62", "stop_roles": ["material", "energy"]},
    "P8": {"kind": ENGINE, "request": "FR-61", "stop_roles": ["rotor_turns"]},
    "P9": {"kind": ENGINE, "request": "FR-61", "stop_roles": ["rotor_energy"]},
    "P10": {"kind": MAPPING, "request": "FR-62", "stop_roles": []},
    "P11": {"kind": RECORD, "request": "FR-62", "stop_roles": []},
    "P12": {"kind": RECORD, "request": "FR-62", "stop_roles": []},
    "P13": {"kind": RECORD, "request": "FR-61", "stop_roles": []},
    "P14": {"kind": RECORD, "request": "FR-62", "stop_roles": []},
    "P15": {"kind": RECORD, "request": "FR-61", "stop_roles": []},
    "P16": {"kind": MAPPING, "request": "FR-61", "stop_roles": []},
    "P17": {"kind": RECORD, "request": "FR-61", "stop_roles": []},
    "P18": {"kind": RECORD, "request": "FR-62", "stop_roles": []},
    "P19": {"kind": RECORD, "request": "FR-62", "stop_roles": []},
    "P20": {"kind": RECORD, "request": "FR-62", "stop_roles": []},
    "P21": {"kind": MAPPING, "request": "FR-62", "stop_roles": []},
}
PLANT_ORDER = ["P%d" % i for i in range(1, 22)]
REQUEST_PLANTS = {
    "FR-61": ["P5", "P6", "P8", "P9", "P13", "P15", "P16", "P17"],
    "FR-62": ["P1", "P2", "P3", "P4", "P7", "P10", "P11", "P12", "P14", "P18", "P19", "P20", "P21"],
}
REQUEST_ARMS = {"FR-61": [3, 4, 5], "FR-62": [3, 4, 5, 6]}
E_PLANTS = {"P10", "P15", "P16", "P17", "P18", "P19"}

# CRITERIA.md section 6.1's places of the record and mapping plants (registered mode only).
# (world, step): step a literal, "triple" (W4a's three registered steps), or None (arm 6).
REGISTERED_PLACES = {
    "P10": [("L1-0", "0.00390625")],
    "P11": [("W4a", "0.0078125")],
    "P12": [("W4a", "0.0078125")],
    "P13": [("W4a", "0.0078125")],
    "P14": [("W4a", "triple")],
    "P15": [("W4a", "0.0078125")],
    "P16": [("W4a", "0.015625")],
    "P17": [("T5f", "0.00390625")],
    "P18": [("G6a", None)],
    "P19": [("G6a", None)],
    "P20": [("G6a", None)],
    "P21": [("G6a", None), ("G6b", None), ("G6c", None)],
}

TURNED_SET = ["omega", "theta", "drag_heat", "population_work", "kinetic_heat", "forward", "reverse"]


def role_names(role):
    """A ledger named by its role: the role's own name, or its engine name (the material role is `local`)."""
    return {role, DEFAULT_ROLES.get(role, role)}


def row_is_e(pid):
    return pid in E_PLANTS


def _rcheck(world):
    return {3: "C3.1", 5: "C5.1"}.get(world.arm, "C3.1")


def _zcheck(world):
    return {3: "C3.2", 4: "C4.3", 5: "C5.2"}.get(world.arm, "C3.2")


def engine_named(pid, world):
    """An engine plant's judged path at a place (CRITERIA.md section 6.1), as (check, series, class).
    P4 and P6 name `external_work` where the place's world has a non-zero torque (the registered rows name it at
    T5c, and at L2-h and H it is class E); a free rotor's P6 names omega, theta, drag_heat and external_work."""
    rc = _rcheck(world)
    torque = world.first_nonzero_torque() is not None
    if pid == "P1":
        return [(rc, "population_work", "R")]
    if pid == "P2":
        return [(rc, s, "R") for s in ("omega", "theta", "forward", "reverse", "external_work", "population_work",
                                        "kinetic_heat")]
    if pid in ("P3", "P8", "P9"):
        return [(rc, "theta", "R")]
    if pid == "P4" or (pid == "P6" and world.turned):
        ser = list(TURNED_SET) + (["external_work"] if torque else [])
        return [(rc, s, "R") for s in ser]
    if pid == "P6":
        return [(rc, s, "R") for s in ("omega", "theta", "drag_heat", "external_work")]
    if pid == "P5":
        return [(rc, "drag_heat", "R")]
    if pid == "P7":
        return [("C4.1", s, "S") for s in ("n_P", "n_N", "V_PN")] + [("C4.2", "turns", "R")]
    raise KeyError(pid)


def record_named(pid, world):
    """A record or mapping plant's named checks, as (check, series, class); P21's series is the ratio."""
    if pid == "P10":
        z = _zcheck(world)
        return [(z, "theta", "E"), (z, "drag_heat", "E")]
    if pid == "P11":
        return [("C4.2", "material", "R"), ("C4.1", "n_P", "S")]
    if pid == "P12":
        return [("C4.2", "turns", "R"), ("C4.1", "theta", "S")]
    if pid == "P13":
        return [("C4.2", "rotor_energy", "R"), ("C4.1", "drag_heat", "S")]
    if pid == "P14":
        return [("C4.1", s, "S") for s in ("n_N", "V_PN", "theta")]
    if pid in ("P15", "P16"):
        return [("C4.3", "theta", "E")]
    if pid == "P17":
        return [("C5.2", "theta", "E")]
    if pid == "P18":
        return [("C6.1", s, "E") for s in HOLDS]
    if pid == "P19":
        return [("C6.1", "final", "E")]
    if pid == "P20":
        return [("C6.2", "reservoir_work", "R"), ("C6.2", "heat", "R")]
    if pid == "P21":
        return [("C6.3", None, "Z")]
    raise KeyError(pid)


def _step(lit):
    if lit is None:
        return None
    if lit == "triple":
        return "triple"
    return Fraction(lit)


def record_places(registry, mode, rows, places=None):
    """{pid: [(world name, step)]} for the record and mapping plants: CRITERIA.md section 6.1 in the registered
    mode; the invented reference's rows at the rehearsal (P14's step is the triple). `places` replaces the
    registered table (the self-tests' own worlds)."""
    out = {}
    table = places if places is not None else REGISTERED_PLACES
    for pid in PLANT_ORDER:
        if PLANTS[pid]["kind"] == ENGINE:
            continue
        if mode == "registered":
            out[pid] = [(w, _step(s)) for w, s in table[pid]]
        else:
            seen = []
            for r in rows or []:
                if r.get("plant") != pid:
                    continue
                st = r.get("step_s")
                key = (r.get("world"), "triple" if pid == "P14" else (Fraction(float(st)) if st is not None
                                                                       else None))
                if key not in seen:
                    seen.append(key)
            out[pid] = seen
    return out


def expected_rows(registry, arm, mode, rows, places=None):
    """Every plant row a reference file of this arm (0: the invented file) must hold (SPEC.md section 6)."""
    exp = []
    for run in registry.plant_runs():
        if arm != 0 and run.arm != arm:
            continue
        for check, series, cls in engine_named(run.plant, run.world):
            exp.append({"plant": run.plant, "world": run.world.name, "step": run.h, "series": series,
                        "check": check, "cls": cls})
    places = record_places(registry, mode, rows, places)
    for pid, pl in places.items():
        if mode != "registered" and not pl:
            exp.append({"plant": pid, "world": None, "step": None, "series": None, "check": None, "cls": None})
            continue
        for wname, step in pl:
            w = registry.worlds.get(wname)
            if w is None:
                exp.append({"plant": pid, "world": wname, "step": step, "series": "?", "check": None, "cls": None})
                continue
            if arm != 0 and w.arm != arm:
                continue
            for check, series, cls in record_named(pid, w):
                exp.append({"plant": pid, "world": wname, "step": step, "series": series, "check": check,
                            "cls": cls})
    if mode != "registered":
        have = {r.plant for r in registry.plant_runs()}
        for pid in PLANT_ORDER:
            if PLANTS[pid]["kind"] == ENGINE and pid not in have:
                exp.append({"plant": pid, "world": None, "step": None, "series": None, "check": None,
                            "cls": None})
    return exp


def expected_planted(registry, arm, mode, rows, places=None):
    """(pid, world, step, series) of every planted series SPEC.md section 5 places in planted_series."""
    out = []
    for run in registry.plant_runs():
        if arm != 0 and run.arm != arm:
            continue
        if run.plant in ("P2", "P4", "P6", "P7", "P9"):
            ser = [s for _, s, _ in engine_named(run.plant, run.world) if s != "turns"]
            out.append((run.plant, run.world.name, run.h, ser))
    for wname, _ in record_places(registry, mode, rows, places).get("P14", []):
        w = registry.worlds.get(wname)
        if w is None or (arm != 0 and w.arm != arm):
            continue
        for r in registry.triple(w):
            out.append(("P14", wname, r.h, ["n_N", "V_PN", "theta"]))
    return out
