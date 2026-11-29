"""The table reader (TABLE.md sections 1 to 7) and CRITERIA.md section 4's faults and refusals.

Three cases leave nothing of a run judged (CRITERIA.md section 4): a departing echo of `inputs`, a
format-sample table, and an entry under an unregistered name. Every other fault refuses the run and keeps its
readouts judged, a fail standing. The structure-only mode (TABLE.md section 7) runs the same type checks with
no number read.
"""

import math
import os
import re
from decimal import Decimal
from fractions import Fraction

from . import jsonio
from .dec import D, is_number, is_finite_number, same_bits
from .registry import INTEGER_PATHS

TABLE_KIND = "rotary-load engine table, version 1"
UNITS = {"angle": "rad", "speed": "rad/s", "energy": "pJ", "amount": "fmol", "voltage": "mV", "time": "s",
         "register_energy": "kBT", "register_count": "1"}
TOP_KEYS = ("kind", "arm", "runs", "missing", "units")
ENTRY_KEYS = ("status", "world", "variant", "plant", "ids", "step_s", "steps", "seed", "execution", "t", "series",
              "lanes", "inputs", "definition", "checks", "restart", "host_patch", "refusal", "source", "record",
              "record_sha256")
SOURCE_KEYS = ("engine_revision", "checkout_dirty", "snapshot", "snapshot_patch_sha256", "python", "numpy", "scipy",
               "jax", "blas_threads", "machine")
IDS_KEYS = ("model", "solver", "kinds", "laws", "operators")
REFUSAL_KINDS = ("domain", "definition", "check", "harness")
ROW_EPS = 1e-12  # a row matches a registered output within 10**-12 s (CRITERIA.md section 4)
_TABLE_FILE = re.compile(r"^table_arm(\d+)\.json$")

# Faults that leave nothing of a run judged.
HARD_DEPARTING_ECHO = "departing_echo"
HARD_FORMAT_SAMPLE = "format_sample"
HARD_UNREGISTERED = "unregistered_name"
HARD_NOT_OWED = "retry_not_owed"


class Layout:
    """Where the tables stand: the first tables' folder and the retry's (TABLE.md section 1). At the rehearsal
    the first tables stand in `table-rehearsal/` (TABLE.md section 7); the spec names no rehearsal retry
    folder, and the judge reads `table-retry/` beside it (a reading)."""

    def __init__(self, root, rehearsal=False):
        self.root = root
        self.rehearsal = rehearsal
        self.first = "table-rehearsal" if rehearsal else "table"
        self.retry = "table-retry"


class TableDoc:
    def __init__(self, folder, filename, path):
        self.folder = folder
        self.filename = filename
        self.path = path
        self.sha256 = None
        self.sums_present = False
        self.bound = False
        self.sample = False
        self.parse_error = None
        self.has_dups = False
        m = _TABLE_FILE.match(filename)
        self.file_arm = int(m.group(1)) if m else None
        self.variants = []
        self.top_faults = []  # per variant index: list of faults

    def describe(self):
        return {"folder": self.folder, "file": self.filename, "sha256": self.sha256, "bound": self.bound,
                "sums_present": self.sums_present, "format_sample": self.sample, "parse_error": self.parse_error,
                "duplicate_key": self.has_dups, "variants": len(self.variants)}


class Val:
    __slots__ = ("state", "v")

    def __init__(self, state, v=None):
        self.state = state  # ok, nonfinite, missing, mistyped, dup, norow
        self.v = v

    @property
    def ok(self):
        return self.state == "ok"


class Instance:
    """One occurrence of a run in the tables (a run name in two places, or a table with a repeated key, gives
    several; each is judged)."""

    def __init__(self, name, table, vidx, entry, reg):
        self.name = name
        self.table = table
        self.vidx = vidx
        self.entry = entry
        self.reg = reg
        self.faults = []
        self.hard = None
        self.unscorable = []  # plant-run reasons for unscorable (CRITERIA.md section 6.3)
        self.flags = []
        self.status = "refused"
        self.refusal = None
        self.refusal_kind = None
        self.t = None
        self._series_cache = {}

    @property
    def id(self):
        return "%s#%s/%s:%d" % (self.name, self.table.folder, self.table.filename, self.vidx)

    @property
    def kind(self):
        return "plant" if self.reg is not None and self.reg.role == "plant" else "honest"

    @property
    def judge_refused(self):
        return self.status != "completed" or bool(self.faults) or self.hard is not None

    @property
    def judged_readouts(self):
        return self.hard is None

    def fault(self, code, detail=""):
        self.faults.append((code, detail))

    # ----- rows -----
    def match(self, tval):
        """The row of a registered output: Val('ok', i), or a refused readout (missing, dup, norow)."""
        if self.t is None:
            return Val("norow")
        hits = [i for i, x in enumerate(self.t) if x is not None and abs(x - tval) <= ROW_EPS]
        if not hits:
            return Val("missing")
        if len(hits) > 1:
            return Val("dup")
        return Val("ok", hits[0])

    def series_list(self, name):
        if name in self._series_cache:
            return self._series_cache[name]
        ser = self.entry.get("series") if isinstance(self.entry, dict) else None
        if not isinstance(ser, dict) or name not in ser:
            out = Val("missing")
        else:
            lst = ser[name]
            if not isinstance(lst, list):
                out = Val("mistyped")
            elif self.t is None or len(lst) < len(self.t):
                out = Val("missing")  # a series shorter than t is a refused readout
            elif len(lst) > len(self.t):
                out = Val("mistyped")  # a series longer than t: its rows are unknown (a reading)
            else:
                out = Val("ok", lst)
        self._series_cache[name] = out
        return out

    def value(self, name, tval):
        """The run's value of a series at a registered output."""
        row = self.match(tval)
        if not row.ok:
            return row
        lst = self.series_list(name)
        if not lst.ok:
            return lst
        v = lst.v[row.v]
        if not is_number(v):
            return Val("mistyped", v)
        if isinstance(v, float) and not math.isfinite(v):
            return Val("nonfinite", v)
        return Val("ok", v)

    def lane(self, name, M):
        lanes = self.entry.get("lanes") if isinstance(self.entry, dict) else None
        if not isinstance(lanes, dict) or name not in lanes:
            return Val("missing")
        lst = lanes[name]
        if not isinstance(lst, list) or len(lst) != M:
            return Val("mistyped")
        for v in lst:
            if not is_number(v):
                return Val("mistyped")
        if any(isinstance(v, float) and not math.isfinite(v) for v in lst):
            return Val("nonfinite", lst)
        return Val("ok", lst)


class TableSet:
    def __init__(self, layout):
        self.layout = layout
        self.tables = []
        self.instances = {}  # name -> [Instance]
        self.missing = set()  # registered (or owed) names with no instance
        self.listed_missing = {}  # name -> count in `missing` lists
        self.unregistered = []  # Instance (hard)
        self.capped_arms = set()  # arms at best inconclusive (an unregistered name in their table)
        self.flags = []

    def of(self, name):
        return self.instances.get(name, [])


# ------------------------------------------------------------------ type rules (shared with structure mode)

def _hex64(v):
    return isinstance(v, str) and bool(jsonio.HEX64.match(v))


def entry_type_faults(e, structure_only=False):
    """TABLE.md section 3's keys and types, to the leaf, with no number read. Returns [(code, detail)]."""
    out = []
    if not isinstance(e, dict):
        return [("missing_key", "the entry is not an object")]
    for k in ENTRY_KEYS:
        if k not in e:
            out.append(("missing_key", "lacks %s" % k))
    g = e.get
    if "status" in e and g("status") not in ("completed", "refused"):
        out.append(("status", "status is not completed or refused"))
    if "world" in e and not isinstance(g("world"), str):
        out.append(("world", "world is not a string"))
    for k in ("variant", "plant"):
        if k in e and not (g(k) is None or isinstance(g(k), str)):
            out.append((k, "%s is not a string or null" % k))
    if "ids" in e:
        ids = g("ids")
        if not (isinstance(ids, dict) and set(ids) == set(IDS_KEYS) and isinstance(ids["model"], str)
                and isinstance(ids["solver"], str)
                and all(isinstance(ids[k], list) and all(isinstance(x, str) for x in ids[k])
                        for k in ("kinds", "laws", "operators"))):
            out.append(("ids", "ids departs from its form"))
        elif structure_only and any(ids[k] != sorted(ids[k]) for k in ("kinds", "laws", "operators")):
            out.append(("ids", "ids' lists are not sorted"))
    if "step_s" in e and not (g("step_s") is None or is_number(g("step_s"))):
        out.append(("step_s", "step_s is not a number or null"))
    for k in ("steps", "seed"):
        if k in e and not (g(k) is None or (isinstance(g(k), int) and not isinstance(g(k), bool))):
            out.append((k, "%s is not an integer or null" % k))
    if "execution" in e:
        ex = g("execution")
        ok = isinstance(ex, dict) and set(ex) == {"energy_check", "material_tolerance_fmol"}
        if ok:
            ec = ex["energy_check"]
            if ec is not None and not (isinstance(ec, dict) and set(ec) == {"id", "cap", "other"}
                                       and isinstance(ec["id"], str) and is_number(ec["cap"])
                                       and isinstance(ec["other"], dict)):
                ok = False
            mt = ex["material_tolerance_fmol"]
            if not (mt is None or is_number(mt)):
                ok = False
        if not ok:
            out.append(("execution", "execution departs from its form"))
    if "t" in e:
        t = g("t")
        if not (isinstance(t, list) and all(is_number(x) for x in t)):
            out.append(("t", "t is not a list of numbers"))
    for k in ("series", "lanes"):
        if k in e:
            v = g(k)
            if not (isinstance(v, dict) and all(isinstance(x, list) for x in v.values())):
                out.append((k, "%s is not an object of lists" % k))
            elif structure_only and not all(all(is_number(y) for y in x) for x in v.values()):
                out.append((k, "%s holds a non-number" % k))
    if "inputs" in e and not isinstance(g("inputs"), dict):
        out.append(("inputs", "inputs is not an object"))
    if "checks" in e:
        c = g("checks")
        if not (isinstance(c, dict) and all(isinstance(x, dict) and set(x) >= {"residual", "tolerance"}
                                            and is_number(x["residual"]) and is_number(x["tolerance"])
                                            for x in c.values())):
            out.append(("checks", "checks departs from its form"))
    if "restart" in e:
        r = g("restart")
        if not (r is None or (isinstance(r, dict) and set(r) == {"time_s", "step_index", "through"}
                              and is_number(r["time_s"]) and isinstance(r["step_index"], int)
                              and not isinstance(r["step_index"], bool) and isinstance(r["through"], str))):
            out.append(("restart", "restart departs from its form"))
    if "host_patch" in e:
        h = g("host_patch")
        if not (h is None or (isinstance(h, dict) and set(h) == {"id", "change", "sha256"}
                              and isinstance(h["id"], str) and isinstance(h["change"], str)
                              and (structure_only and isinstance(h["sha256"], str) or _hex64(h["sha256"])))):
            out.append(("host_patch", "host_patch departs from its form"))
    if "refusal" in e:
        r = g("refusal")
        if not (r is None or (isinstance(r, dict) and set(r) == {"kind", "message", "time_s"}
                              and isinstance(r["kind"], str) and isinstance(r["message"], str)
                              and (r["time_s"] is None or is_number(r["time_s"])))):
            out.append(("refusal", "refusal departs from its form"))
        elif isinstance(r, dict) and r["kind"] not in REFUSAL_KINDS:
            out.append(("refusal_kind", "a refusal kind outside the four"))
    if "source" in e:
        s = g("source")
        if not isinstance(s, dict):
            out.append(("source_incomplete", "source is not an object"))
        else:
            for k in SOURCE_KEYS:
                v = s.get(k)
                if k == "snapshot":
                    if not (isinstance(v, str) and v):
                        out.append(("snapshot_missing", "source.snapshot missing"))
                elif k == "checkout_dirty":
                    if not isinstance(v, bool):
                        out.append(("source_incomplete", "source.checkout_dirty is not a boolean"))
                elif k == "blas_threads":
                    if not (isinstance(v, int) and not isinstance(v, bool)):
                        out.append(("source_incomplete", "source.blas_threads is not an integer"))
                elif not isinstance(v, str):
                    out.append(("source_incomplete", "source.%s is not a string" % k))
    if "record" in e and not isinstance(g("record"), str):
        out.append(("record", "record is not a string"))
    if "record_sha256" in e and not (structure_only and isinstance(g("record_sha256"), str)
                                     or _hex64(g("record_sha256"))):
        out.append(("record_sha256_missing", "record_sha256 is not 64 lowercase hex digits"))
    return out


# ------------------------------------------------------------------ the echo (TABLE.md section 4)

def _is_integer_path(path):
    if path in INTEGER_PATHS:
        return True
    return len(path) == 3 and path[0] == "lock" and path[2] == 1


def _num_equal(e, b, path):
    de, db = D(e), D(b)
    if db == 0:
        return de == 0
    if path == ("membrane", "start_voltage_mV"):
        return abs(de - db) <= Decimal("1e-6")
    return abs(de - db) <= Decimal("1e-12") * abs(db)


def _cmp(e, b, path, dep, typ):
    if isinstance(b, dict):
        if not isinstance(e, dict):
            dep.append("%s: not an object" % "/".join(map(str, path)))
            return
        for k in set(b) - set(e):
            dep.append("%s: lacks %s" % ("/".join(map(str, path)), k))
        for k in set(e) - set(b):
            dep.append("%s: holds %s" % ("/".join(map(str, path)), k))
        for k in set(b) & set(e):
            _cmp(e[k], b[k], path + (k,), dep, typ)
        return
    if isinstance(b, list):
        if not isinstance(e, list) or len(e) != len(b):
            dep.append("%s: a list of another length or order" % "/".join(map(str, path)))
            return
        for i, (x, y) in enumerate(zip(e, b)):
            _cmp(x, y, path + (i,), dep, typ)
        return
    p = "/".join(map(str, path))
    if b is None:
        if e is not None:
            dep.append("%s: not null" % p)
        return
    if isinstance(b, str):
        if e != b:
            dep.append("%s: string departs" % p)
        return
    if isinstance(b, bool):
        if isinstance(e, bool):
            if e != b:
                dep.append("%s: boolean departs" % p)
        elif is_number(e) and e == b:
            typ.append("%s: a number for a boolean" % p)
        else:
            dep.append("%s: departs" % p)
        return
    if is_number(b):
        if _is_integer_path(path):
            if isinstance(e, bool):
                (typ if e == b else dep).append("%s: a boolean for an integer" % p)
            elif isinstance(e, int):
                if e != b:
                    dep.append("%s: integer departs" % p)
            elif isinstance(e, float):
                if math.isfinite(e) and e == b:
                    typ.append("%s: a real for an integer-typed key" % p)
                else:
                    dep.append("%s: departs" % p)
            else:
                dep.append("%s: departs" % p)
            return
        if isinstance(e, bool):
            (typ if e == b else dep).append("%s: a boolean for a real-valued key" % p)
            return
        if not is_finite_number(e) or not _num_equal(e, b, path):
            dep.append("%s: number departs" % p)
        return
    dep.append("%s: an unknown form" % p)


def compare_echo(echo, reg):
    """Returns (departing, type_only, step_fault). A plant's echo differs only at its declared change: P3's
    population.slip = {"capacity_fmol_s": kappa/20}; P6's rotor.drag in one of its two forms."""
    w = reg.world
    exp = w.echo_block()
    dep, typ = [], []
    if not isinstance(echo, dict):
        return ["the echo is not an object"], [], True
    step_fault = True
    if "step_s" in echo:
        es = echo["step_s"]
        if reg.step is None:
            step_fault = es is not None
        else:
            step_fault = not (is_number(es) and same_bits(es, reg.step))
    body = {k: v for k, v in echo.items() if k != "step_s"}
    if reg.plant == "P3" and isinstance(exp.get("population"), dict):
        exp = dict(exp)
        pop = dict(exp["population"])
        pop["slip"] = {"capacity_fmol_s": D(pop["capacity_fmol_s"]) / 20}
        exp["population"] = pop
        _cmp_exempt_p3(body, exp, dep, typ)
        return dep, typ, step_fault
    if reg.plant == "P6" and isinstance(exp.get("rotor"), dict):
        drag = exp["rotor"]["drag"]
        alt = {"per": "rad_per_s", "value": drag["value"]}
        dep1, typ1 = [], []
        _cmp(body, exp, (), dep1, typ1)
        if not dep1:
            return dep1, typ1, step_fault
        exp2 = dict(exp)
        rot = dict(exp["rotor"])
        rot["drag"] = alt
        exp2["rotor"] = rot
        dep2, typ2 = [], []
        _cmp(body, exp2, (), dep2, typ2)
        if not dep2:
            return dep2, typ2, step_fault
        return dep1, typ1, step_fault
    _cmp(body, exp, (), dep, typ)
    return dep, typ, step_fault


def _cmp_exempt_p3(body, exp, dep, typ):
    slip_exp = exp["population"]["slip"]
    e_pop = body.get("population") if isinstance(body, dict) else None
    b2 = dict(exp)
    pop2 = dict(exp["population"])
    pop2["slip"] = None
    b2["population"] = pop2
    e2 = dict(body)
    if isinstance(e_pop, dict):
        ep = dict(e_pop)
        slip = ep.get("slip")
        ep["slip"] = None
        e2["population"] = ep
        if not (isinstance(slip, dict) and set(slip) == {"capacity_fmol_s"}
                and is_finite_number(slip["capacity_fmol_s"]) and not isinstance(slip["capacity_fmol_s"], bool)
                and abs(D(slip["capacity_fmol_s"]) - slip_exp["capacity_fmol_s"])
                <= Decimal("1e-12") * slip_exp["capacity_fmol_s"]):
            dep.append("population/slip: P3's slip is {capacity_fmol_s: kappa/20}")
    _cmp(e2, b2, (), dep, typ)


# ------------------------------------------------------------------ reading the folders

def read_folder(root, folder, fs_hashes):
    out = []
    d = os.path.join(root, folder)
    if not os.path.isdir(d):
        return out
    sums_path = os.path.join(d, "SHA256SUMS")
    sums = None
    if os.path.exists(sums_path):
        with open(sums_path, "rb") as fh:
            sums, _ = jsonio.parse_sha256sums(fh.read())
    for fn in sorted(os.listdir(d)):
        if not _TABLE_FILE.match(fn):
            continue
        td = TableDoc(folder, fn, os.path.join(d, fn))
        with open(td.path, "rb") as fh:
            raw = fh.read()
        td.sha256 = jsonio.sha256_bytes(raw)
        td.sums_present = sums is not None
        td.bound = sums is not None and sums.get(fn) == [td.sha256]
        td.sample = td.sha256 in fs_hashes
        res = jsonio.parse_bytes(raw)
        if not res.ok:
            td.parse_error = res.error
        else:
            td.has_dups = res.has_dups
            td.variants = jsonio.variants(res.obj)
        out.append(td)
    return out


def _top_faults(doc, td, rehearsal):
    f = []
    if not isinstance(doc, dict):
        return [("table_kind", "the table is not an object")]
    if doc.get("kind") != TABLE_KIND:
        f.append(("table_kind", "kind departs"))
    want_arm = 0 if rehearsal else td.file_arm
    arm = doc.get("arm")
    if not (isinstance(arm, int) and not isinstance(arm, bool) and arm == want_arm):
        f.append(("table_arm", "arm departs"))
    if doc.get("units") != UNITS:
        f.append(("table_units", "units depart"))
    return f


def read_tables(layout, registry, strings, owed_names, fs_hashes):
    """Read the first tables and the retry's; build every run's instances with their faults."""
    ts = TableSet(layout)
    for folder in (layout.first, layout.retry):
        ts.tables.extend(read_folder(layout.root, folder, fs_hashes))
    retry_names = registry.all_retry_names()
    places = {}
    for td in ts.tables:
        for vidx, doc in enumerate(td.variants):
            tf = _top_faults(doc, td, layout.rehearsal)
            td.top_faults.append(tf)
            if not isinstance(doc, dict):
                continue
            runs = doc.get("runs")
            miss = doc.get("missing")
            if isinstance(miss, list):
                for n in miss:
                    if isinstance(n, str):
                        if vidx == 0:
                            ts.listed_missing[n] = ts.listed_missing.get(n, 0) + 1
                            places[n] = places.get(n, 0) + 1
                        if n not in registry.runs and n not in owed_names:
                            ts.flags.append("missing lists an unregistered name: %s" % n)
            if not isinstance(runs, dict):
                continue
            for name, entry in runs.items():
                reg = registry.runs.get(name)
                if reg is None and name in owed_names:
                    reg = registry.retry_run(owed_names[name])
                inst = Instance(name, td, vidx, entry, reg)
                if vidx == 0:
                    places[name] = places.get(name, 0) + 1
                if reg is None:
                    inst.hard = HARD_NOT_OWED if name in retry_names else HARD_UNREGISTERED
                    if name in retry_names:
                        ts.flags.append("a retry run present and not owed: %s (recorded, not judged)" % name)
                    ts.unregistered.append(inst)
                    arms = (3, 4, 5, 6) if layout.rehearsal else (td.file_arm,)
                    ts.capped_arms.update(a for a in arms if a is not None)
                    ts.instances.setdefault(name, []).append(inst)
                    continue
                _check_instance(inst, td, tf, layout, registry, strings)
                ts.instances.setdefault(name, []).append(inst)
    # One run name in two places of the tables; one record_sha256 for two runs.
    for name, n in places.items():
        if n > 1:
            for inst in ts.of(name):
                inst.fault("two_places", "the run name stands in %d places of the tables" % n)
    by_sha = {}
    for name, insts in ts.instances.items():
        for inst in insts:
            if inst.vidx != 0 or not isinstance(inst.entry, dict):
                continue
            sha = inst.entry.get("record_sha256")
            if _hex64(sha):
                by_sha.setdefault(sha, set()).add(name)
    for sha, names in by_sha.items():
        if len(names) > 1:
            for name in names:
                for inst in ts.of(name):
                    inst.fault("record_sha256_shared", "two runs of the tables share one record_sha256")
    # Missing: every registered run, and every owed retry, with no instance in a parsed table's runs (a run
    # listed in `missing`, in neither list, or in a table that does not parse).
    for name in list(registry.runs) + list(owed_names):
        if not ts.of(name):
            ts.missing.add(name)
    return ts


def _check_instance(inst, td, top_faults, layout, registry, strings):
    reg = inst.reg
    e = inst.entry
    for code, detail in top_faults:
        inst.fault(code, detail)
    if td.sample:
        inst.hard = HARD_FORMAT_SAMPLE
    if not td.sums_present:
        inst.fault("table_unbound", "the folder has no SHA256SUMS")
    elif not td.bound:
        inst.fault("table_unbound", "the table's sha256 is missing from or departs from SHA256SUMS")
    if td.has_dups:
        inst.fault("table_duplicate_key", "the table holds a duplicate key")
    for code, detail in entry_type_faults(e):
        if code == "refusal_kind":
            inst.flags.append("a refusal kind outside the four: flagged to the checker")
            continue
        if code in ("execution",) and reg.role == "plant":
            inst.unscorable.append("execution departs from its form")
            continue
        if code == "checks":
            inst.flags.append("checks departs from its form (flagged)")
            continue
        if code in ("series", "lanes", "inputs"):
            inst.flags.append(detail)
            continue
        inst.fault(code, detail)
    if not isinstance(e, dict):
        return
    st = e.get("status")
    inst.status = st if st in ("completed", "refused") else "refused"
    ref = e.get("refusal")
    if isinstance(ref, dict):
        inst.refusal = ref
        inst.refusal_kind = ref.get("kind")
    if inst.status == "completed" and ref is not None:
        inst.fault("completed_with_refusal", "a completed run with a refusal")
    if st == "refused" and ref is None:
        inst.fault("refused_without_refusal", "a refused run without a refusal")
    t = e.get("t")
    if isinstance(t, list):
        inst.t = [float(x) if is_finite_number(x) else None for x in t]
        good = all(x is not None for x in inst.t) and all(a < b for a, b in zip(inst.t, inst.t[1:]))
        if not good:
            inst.fault("t_order", "t does not strictly increase")
    # The registered run's own keys.
    if e.get("world") != reg.world.name:
        inst.fault("world", "world departs")
    if e.get("variant") != reg.variant:
        inst.fault("variant", "variant departs")
    if e.get("plant") != reg.plant:
        inst.fault("plant", "plant departs")
    steps = e.get("steps")
    if reg.steps is None:
        if steps is not None:
            inst.fault("steps", "steps departs")
    elif not (isinstance(steps, int) and not isinstance(steps, bool) and steps == reg.steps):
        inst.fault("steps", "steps departs from the registered grid's count")
    step_s = e.get("step_s")
    if reg.step is None:
        if step_s is not None:
            inst.fault("step_s", "step_s departs")
    elif not (is_number(step_s) and same_bits(step_s, reg.step)):
        inst.fault("step_s", "step_s other than the registered step bit for bit")
    seed = e.get("seed")
    if reg.seed is None:
        if seed is not None:
            inst.fault("seed", "seed departs")
    elif not (isinstance(seed, int) and not isinstance(seed, bool) and seed == reg.seed):
        inst.fault("seed", "another seed")
    rs = e.get("restart")
    if reg.restart_time is None:
        if rs is not None:
            inst.fault("restart", "restart departs")
    else:
        ok = isinstance(rs, dict) and is_number(rs.get("time_s")) and float(rs["time_s"]) == float(reg.restart_time)
        si = reg.restart_time / reg.h
        ok = ok and si.denominator == 1 and rs.get("step_index") == si.numerator and \
            isinstance(rs.get("step_index"), int) and not isinstance(rs.get("step_index"), bool) and \
            isinstance(rs.get("through"), str)
        if not ok:
            inst.fault("restart", "restart departs from its variant's time")
    # The strings note.
    if not strings.present:
        inst.fault("strings_absent", "the strings note is absent")
    else:
        if not strings.valid:
            inst.fault("strings_refused", "the strings note is refused: " + "; ".join(strings.refusals[:3]))
        exp = strings.run_ids(reg, registry)
        if exp is None:
            inst.fault("strings_no_entry", "the strings note holds no entry for the run")
        elif e.get("ids") != exp:
            inst.fault("ids", "ids depart from the strings note's")
    # The execution (CRITERIA.md section 12).
    _check_execution(inst, e, reg, strings)
    # host_patch.
    hp = e.get("host_patch")
    if reg.role == "plant":
        if hp is None:
            inst.unscorable.append("a null host_patch")
        elif isinstance(hp, dict) and (hp.get("id") != reg.plant or hp.get("change") != reg.variant):
            inst.fault("host_patch", "host_patch departs from the registered plant and its change")
    elif hp is not None:
        inst.fault("host_patch_on_honest", "a host_patch present outside role plant")
    # source.
    src = e.get("source")
    if isinstance(src, dict):
        if src.get("checkout_dirty") is True:
            inst.fault("checkout_dirty", "checkout_dirty true")
        want = strings.revision
        if want is None or src.get("engine_revision") != want:
            inst.fault("engine_revision", "engine_revision other than the strings note's revision")
        if src.get("snapshot_patch_sha256") != jsonio.EMPTY_SHA256:
            inst.fault("snapshot_patch", "snapshot_patch_sha256 other than an empty file's")
    rec = e.get("record")
    if isinstance(rec, str) and rec != "records/%s.json" % inst.name:
        inst.flags.append("record names %s, not records/%s.json" % (rec, inst.name))
    # Recorded-only leaves (series the world does not judge): flagged to the checker, refusing nothing.
    ser = e.get("series")
    if isinstance(ser, dict) and not reg.world.is_register:
        for k, v in ser.items():
            if k in reg.world.series:
                continue
            if not isinstance(v, list) or not all(is_number(x) for x in v):
                inst.flags.append("recorded-only series %s missing a number or mistyped (flagged)" % k)
            elif any(isinstance(x, float) and not math.isfinite(x) for x in v):
                inst.flags.append("recorded-only series %s holds a non-finite value (flagged)" % k)
    # Where the run stands.
    in_retry = td.folder == layout.retry
    if reg.is_retry and not in_retry:
        inst.fault("retry_outside", "a retry run outside table-retry/")
    if not reg.is_retry and in_retry:
        inst.fault("first_run_in_retry", "a first run inside table-retry/ (a reading)")
    if not layout.rehearsal and td.file_arm is not None and td.file_arm != reg.arm:
        inst.fault("wrong_arm_table", "the run stands in another arm's table (a reading)")
    # The echo.
    dep, typ, step_fault = compare_echo(e.get("inputs"), reg)
    if dep:
        inst.hard = inst.hard or HARD_DEPARTING_ECHO
        inst.flags.append("departing echo: " + "; ".join(dep[:5]))
        if reg.role == "plant":
            inst.unscorable.append("a departing echo")
    for d in typ:
        inst.fault("echo_type", d)
    if step_fault:
        inst.fault("echo_step_s", "the echo's step_s departs from the registered step")


def _check_execution(inst, e, reg, strings):
    ex = e.get("execution")
    w = reg.world
    exp_mat = None
    if not w.is_register:
        exp_mat = w.block.get("execution", {}).get("material_tolerance_fmol")
    if not (isinstance(ex, dict) and set(ex) == {"energy_check", "material_tolerance_fmol"}):
        if reg.role == "plant":
            inst.unscorable.append("execution departs")
        else:
            inst.fault("execution", "execution departs from the registered one")
        return
    ec = ex["energy_check"]
    mt = ex["material_tolerance_fmol"]
    mat_ok = (mt is None) if exp_mat is None else (is_number(mt) and same_bits(mt, exp_mat))
    if reg.role == "plant":
        if ec is not None:
            inst.unscorable.append("a plant run that carries an energy check")
        if not mat_ok:
            inst.unscorable.append("another material tolerance")
        return
    if reg.cap is not None:
        x2 = strings.ids.get("x2") if strings.ids else None
        ec_ok = (isinstance(ec, dict) and set(ec) == {"id", "cap", "other"} and isinstance(ec["id"], str)
                 and (x2 is None or ec["id"] == x2) and is_number(ec["cap"]) and same_bits(ec["cap"], reg.cap)
                 and ec["other"] == {} and isinstance(ec["other"], dict))
    else:
        ec_ok = ec is None
    if not (ec_ok and mat_ok):
        inst.fault("execution", "an honest run's execution departs from the registered one")


# ------------------------------------------------------------------ structure-only (TABLE.md section 7)

def structure_scan(root, first="table", retry="table-retry"):
    """Parse a format sample in structure-only mode: keys, nesting and types, no number. Returns a report with
    the faults found and the entry kinds found."""
    rep = {"faults": [], "kinds": set(), "tables": [], "pairs": {}, "recorded": []}
    for folder in (first, retry):
        d = os.path.join(root, folder)
        if not os.path.isdir(d):
            if folder == first:
                rep["faults"].append("no %s/ folder" % folder)
            continue
        sums_path = os.path.join(d, "SHA256SUMS")
        sums = None
        if os.path.exists(sums_path):
            with open(sums_path, "rb") as fh:
                sums, bad = jsonio.parse_sha256sums(fh.read())
            for b in bad:
                rep["faults"].append("%s/SHA256SUMS: a malformed line %r" % (folder, b))
        else:
            rep["faults"].append("%s/ has no SHA256SUMS" % folder)
        if folder == retry:
            rep["kinds"].add("the retry folder")
        tables_here = sorted(fn for fn in os.listdir(d) if _TABLE_FILE.match(fn))
        if sums is not None:
            for nm in sorted(sums):
                if nm not in tables_here:
                    rep["faults"].append("%s/SHA256SUMS: names %s, which is not a table of the folder (SHA256SUMS "
                                         "lists the tables alone, TABLE.md 1)" % (folder, nm))
        for fn in sorted(os.listdir(d)):
            if not _TABLE_FILE.match(fn):
                continue
            p = os.path.join(d, fn)
            with open(p, "rb") as fh:
                raw = fh.read()
            sha = jsonio.sha256_bytes(raw)
            if sums is not None and sums.get(fn) != [sha]:
                rep["faults"].append("%s/%s: sha256 not in SHA256SUMS" % (folder, fn))
            res = jsonio.parse_bytes(raw)
            if not res.ok:
                rep["faults"].append("%s/%s: %s" % (folder, fn, res.error))
                continue
            if res.has_dups:
                rep["faults"].append("%s/%s: a duplicate key" % (folder, fn))
            doc = jsonio.plain(res.obj)
            rep["tables"].append("%s/%s" % (folder, fn))
            _structure_table(rep, folder, fn, doc, d)
    rep["kinds"] = sorted(rep["kinds"])
    rep["pairs"] = {"%s, %s" % k: sorted(v) for k, v in sorted(rep["pairs"].items(), key=lambda kv: str(kv[0]))}
    return rep


def _structure_table(rep, folder, fn, doc, d):
    where = "%s/%s" % (folder, fn)
    if not isinstance(doc, dict):
        rep["faults"].append("%s: not an object" % where)
        return
    for k in TOP_KEYS:
        if k not in doc:
            rep["faults"].append("%s: lacks %s" % (where, k))
    if doc.get("kind") != TABLE_KIND:
        rep["faults"].append("%s: kind departs" % where)
    if not (isinstance(doc.get("arm"), int) and not isinstance(doc.get("arm"), bool)):
        rep["faults"].append("%s: arm is not an integer" % where)
    if doc.get("units") != UNITS:
        rep["faults"].append("%s: units depart" % where)
    miss = doc.get("missing")
    if not (isinstance(miss, list) and all(isinstance(x, str) for x in miss)):
        rep["faults"].append("%s: missing is not a list of names" % where)
    runs = doc.get("runs")
    if not isinstance(runs, dict):
        rep["faults"].append("%s: runs is not an object" % where)
        return
    m = _TABLE_FILE.match(fn)
    file_arm = int(m.group(1)) if m else None
    for name, e in runs.items():
        for code, detail in entry_type_faults(e, structure_only=True):
            rep["faults"].append("%s: runs.%s: %s" % (where, name, detail))
        if not isinstance(e, dict):
            continue
        _structure_kinds(rep, where, name, e, d)
        _structure_contract(rep, where, name, e, d, file_arm)


def _structure_kinds(rep, where, name, e, d):
    K = rep["kinds"]
    st = e.get("status")
    ser = e.get("series") if isinstance(e.get("series"), dict) else {}
    lanes = e.get("lanes") if isinstance(e.get("lanes"), dict) else {}
    t = e.get("t") if isinstance(e.get("t"), list) else []
    if st == "completed":
        if e.get("refusal") is not None:
            rep["faults"].append("%s: %s: a completed run with a refusal" % (where, name))
        if lanes:
            K.add("a completed register run (arm 6)")
        elif {"n_P", "n_N", "V_PN"} <= set(ser):
            K.add("a completed finite-pool run (arm 4)")
        elif "population_work" in ser:
            K.add("a completed turned rotor")
        elif ser:
            K.add("a completed free rotor")
    if st == "refused":
        r = e.get("refusal")
        if r is None:
            rep["faults"].append("%s: %s: a refused run without a refusal" % (where, name))
        elif isinstance(r, dict):
            K.add("a refused run of kind %s" % r.get("kind"))
            if r.get("kind") == "check":
                K.add("a stopped run")
    if e.get("restart") is not None:
        K.add("the restart")
    if e.get("host_patch") is not None:
        K.add("a plant with its host_patch")
    for k, v in ser.items():
        if isinstance(v, list) and len(v) != len(t):
            rep["faults"].append("%s: %s: series %s is not as long as t" % (where, name, k))
    rec = e.get("record")
    if isinstance(rec, str):
        if not os.path.exists(os.path.join(d, rec)):
            rep["faults"].append("%s: %s: record %s not found" % (where, name, rec))


# The echo's structure (TABLE.md section 4): the world block's keys, as inputs.json's schema holds them, with
# step_s added; booleans and the integer-typed keys by type. No number is read.
_ECHO_ROTOR = {"end_s", "ion", "lock", "membrane", "population", "rotor", "temperature_K", "torque_pN_nm", "step_s"}
_ECHO_REGISTER = {"end_s", "register", "temperature_K", "step_s"}
_READOUT_NAMES = {"theta", "omega", "drag_heat", "external_work", "population_work", "kinetic_heat", "forward",
                  "reverse", "n_P", "n_N", "V_PN"}
_LANE_NAMES = {"start", "final", "forward", "reverse", "supplied_drive_hi", "supplied_drive_lo", "supplied_load_lo",
               "supplied_load_hi", "reservoir_work", "heat"}
_FLOOR = {"local", "outside", "total", "charge", "electrode", "global_charge", "energy", "reservoir_work",
          "electrode_work", "metabolic_work", "rotor_energy", "rotor_turns", "dissipation"}


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _keys(out, path, v, want, nullable=False):
    """v is an object holding exactly the keys `want` (or null where nullable). Returns True where it is an
    object to descend into."""
    if v is None and nullable:
        return False
    if not isinstance(v, dict):
        out.append((path, "not an object%s" % (" or null" if nullable else "")))
        return False
    for k in sorted(set(want) - set(v)):
        out.append(("%s.%s" % (path, k), "missing"))
    for k in sorted(set(v) - set(want)):
        out.append(("%s.%s" % (path, k), "a key the world's block does not hold"))
    return True


def _num(out, path, v):
    if not is_number(v):
        out.append((path, "not a number"))


def _echo_structure(e):
    out = []
    p = "inputs"
    if not isinstance(e, dict):
        return [(p, "not an object")]
    register = "register" in e
    _keys(out, p, e, _ECHO_REGISTER if register else _ECHO_ROTOR)
    _num(out, p + ".end_s", e.get("end_s"))
    _num(out, p + ".temperature_K", e.get("temperature_K"))
    st = e.get("step_s")
    if register:
        if st is not None:
            out.append((p + ".step_s", "not null in arm 6"))
        r = e.get("register")
        if _keys(out, p + ".register", r, ("drive_kBT", "drive_share", "lanes", "load_kBT", "load_share",
                                         "rate_per_s", "states")):
            for k, v in r.items():
                if k in ("lanes", "states"):
                    if not _is_int(v):
                        out.append((p + ".register." + k, "not an integer (an integer-typed key)"))
                else:
                    _num(out, p + ".register." + k, v)
        return out
    _num(out, p + ".step_s", st)
    ion = e.get("ion")
    if _keys(out, p + ".ion", ion, ("held", "start_mM", "valence", "volumes_pL"), nullable=True):
        if not isinstance(ion.get("held"), bool):
            out.append((p + ".ion.held", "not a boolean"))
        if _keys(out, p + ".ion.start_mM", ion.get("start_mM"), ("N", "P")):
            for k in ("N", "P"):
                _num(out, p + ".ion.start_mM." + k, ion["start_mM"].get(k))
        _num(out, p + ".ion.valence", ion.get("valence"))
        if _keys(out, p + ".ion.volumes_pL", ion.get("volumes_pL"), ("N", "P"), nullable=True):
            for k in ("N", "P"):
                _num(out, p + ".ion.volumes_pL." + k, ion["volumes_pL"].get(k))
    mem = e.get("membrane")
    if _keys(out, p + ".membrane", mem, ("capacitance_pF", "start_voltage_mV"), nullable=True):
        for k in ("capacitance_pF", "start_voltage_mV"):
            _num(out, p + ".membrane." + k, mem.get(k))
    pop = e.get("population")
    if _keys(out, p + ".population", pop, ("capacity_fmol_s", "load_share", "slip", "steps_per_turn",
                                         "voltage_share"), nullable=True):
        for k in ("capacity_fmol_s", "load_share", "voltage_share"):
            _num(out, p + ".population." + k, pop.get(k))
        if not _is_int(pop.get("steps_per_turn")):
            out.append((p + ".population.steps_per_turn", "not an integer (an integer-typed key)"))
        if _keys(out, p + ".population.slip", pop.get("slip"), ("capacity_fmol_s",), nullable=True):
            _num(out, p + ".population.slip.capacity_fmol_s", pop["slip"].get("capacity_fmol_s"))
    rot = e.get("rotor")
    if _keys(out, p + ".rotor", rot, ("count", "drag", "turned")):
        if not _is_int(rot.get("count")):
            out.append((p + ".rotor.count", "not an integer (an integer-typed key)"))
        if not isinstance(rot.get("turned"), bool):
            out.append((p + ".rotor.turned", "not a boolean"))
        if _keys(out, p + ".rotor.drag", rot.get("drag"), ("per", "value")):
            if rot["drag"].get("per") not in ("rad_per_s", "Hz"):
                out.append((p + ".rotor.drag.per", "neither rad_per_s nor Hz"))
            _num(out, p + ".rotor.drag.value", rot["drag"].get("value"))
    for key, int_value in (("lock", True), ("torque_pN_nm", False)):
        sch = e.get(key)
        if not isinstance(sch, list):
            out.append((p + "." + key, "not a list"))
            continue
        for i, item in enumerate(sch):
            ip = "%s.%s[%d]" % (p, key, i)
            if not (isinstance(item, list) and len(item) == 2):
                out.append((ip, "not a [time_s, value] pair"))
                continue
            _num(out, ip + "[0]", item[0])
            if int_value:
                if not _is_int(item[1]):
                    out.append((ip + "[1]", "a lock value not an integer (an integer-typed key)"))
            else:
                _num(out, ip + "[1]", item[1])
    return out


def _structure_contract(rep, where, name, e, d, file_arm):
    """TABLE.md sections 1 to 5, beyond the leaf types: the echo, the series and lanes a run needs, the keys that
    are null or present by arm and role, the refusal's time, X2's `other`, and each record's binding. Key paths
    are reported; no number is read."""
    F = rep["faults"]
    at = lambda path, msg: F.append("%s: runs.%s.%s: %s" % (where, name, path, msg))
    st = e.get("status")
    ref = e.get("refusal") if isinstance(e.get("refusal"), dict) else None
    rep["pairs"].setdefault((st, ref.get("kind") if ref else None), set()).add("%s %s" % (where, name))
    for path, msg in _echo_structure(e.get("inputs")):
        at(path, msg)
    echo = e.get("inputs") if isinstance(e.get("inputs"), dict) else {}
    register = file_arm == 6 or "register" in echo
    ser = e.get("series") if isinstance(e.get("series"), dict) else {}
    lanes = e.get("lanes") if isinstance(e.get("lanes"), dict) else {}
    if register:
        for k in ("step_s", "steps"):
            if e.get(k) is not None:
                at(k, "not null in arm 6")
        if not _is_int(e.get("seed")):
            at("seed", "not an integer in arm 6")
        if ser:
            at("series", "not {} in arm 6")
        if st == "completed":
            for k in sorted(_LANE_NAMES - set(lanes)):
                at("lanes." + k, "missing (READOUTS.md 2)")
    else:
        if e.get("seed") is not None:
            at("seed", "not null outside arm 6")
        if lanes:
            at("lanes", "not {} outside arm 6")
        if not is_number(e.get("step_s")):
            at("step_s", "not a number in arms 3 to 5")
        if not _is_int(e.get("steps")):
            at("steps", "not an integer in arms 3 to 5")
        if st == "completed":
            rot = echo.get("rotor") if isinstance(echo.get("rotor"), dict) else {}
            ion = echo.get("ion") if isinstance(echo.get("ion"), dict) else None
            need = {"theta", "omega", "drag_heat", "external_work"}
            if rot.get("turned") is True:
                need |= {"population_work", "kinetic_heat", "forward", "reverse"}
            if file_arm == 4 or (ion is not None and ion.get("held") is False):
                need |= {"n_P", "n_N", "V_PN"}
            for k in sorted(need - set(ser)):
                at("series." + k, "missing (a series the world needs, TABLE.md 3)")
        extra = sorted(set(ser) - _READOUT_NAMES)
        if extra:
            rep["recorded"].append("%s: runs.%s.series: extra series %s (allowed, recorded)" % (where, name, extra))
    if ref is not None:
        if ref.get("kind") == "check":
            if not is_number(ref.get("time_s")):
                at("refusal.time_s", "not a number for kind check (TABLE.md 5)")
            # A check's message holds M1's form for a ledger of TABLE.md 6's floor, in its unit (its form only).
            from .messages import clauses
            from .notes import FLOOR_LEDGERS
            cl = clauses(ref.get("message"), {k: {v} for k, v in FLOOR_LEDGERS.items()})
            if not any(c.complete for c in cl):
                at("refusal.message", "no clause in M1's form for a ledger of the floor (TABLE.md 5)")
        elif ref.get("time_s") is not None:
            at("refusal.time_s", "not null for kind %s (TABLE.md 5)" % ref.get("kind"))
        if ref.get("kind") == "definition":
            # Kind definition is a refusal at parse: no rows (TABLE.md 5).
            if e.get("t") != []:
                at("t", "not [] for a refusal at parse (TABLE.md 5)")
            if e.get("series") != {} or e.get("lanes") != {}:
                at("series", "series or lanes not {} for a refusal at parse (TABLE.md 5)")
    ex = e.get("execution") if isinstance(e.get("execution"), dict) else {}
    ec = ex.get("energy_check")
    if isinstance(ec, dict) and ec.get("other") != {}:
        at("execution.energy_check.other", "not {} (TABLE.md 3)")
    plant = e.get("plant")
    hp = e.get("host_patch")
    if (plant is None) != (hp is None):
        at("host_patch", "present without a plant, or absent on a plant run")
    if isinstance(hp, dict) and hp.get("id") != plant:
        at("host_patch.id", "not the entry's plant")
    chk = e.get("checks") if isinstance(e.get("checks"), dict) else {}
    other = sorted(set(chk) - _FLOOR)
    if other:
        rep["recorded"].append("%s: runs.%s.checks: names beyond the thirteen %s (the note may name more)"
                               % (where, name, other))
    for k in sorted(set(e) - set(ENTRY_KEYS)):
        rep["recorded"].append("%s: runs.%s.%s: an extra key (allowed, ignored)" % (where, name, k))
    rec = e.get("record")
    if isinstance(rec, str):
        if rec != "records/%s.json" % name:
            at("record", "not records/<run name>.json (TABLE.md 1)")
        rp = os.path.join(d, rec)
        if os.path.exists(rp):
            if e.get("record_sha256") != jsonio.sha256_file(rp):
                at("record_sha256", "not the sha256 of its record file (TABLE.md 1)")
