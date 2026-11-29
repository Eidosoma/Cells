"""The registered worlds and runs, from inputs.json (or, at the rehearsal, inputs_invented.json).

The classes of SPEC.md section 4 are formed here from each world's block by structure alone, never from a
reference file and never from a world's name, so that the same rules score the invented worlds.

**S = t/h** (CRITERIA.md section 1) is formed on the literals read as decimals (a Lit keeps each JSON real's
literal). On this registration's dyadic grid the literals and their doubles agree exactly.
"""

import re
from decimal import Decimal
from fractions import Fraction

from . import jsonio
from . import laws
from .dec import D, TWO_PI, frac, same_time

ACCUM = ("theta", "drag_heat", "external_work", "population_work", "kinetic_heat", "forward", "reverse")
BASE = ("theta", "omega", "drag_heat", "external_work")
TURNED_ONLY = ("population_work", "kinetic_heat", "forward", "reverse")
POOLS = ("n_P", "n_N", "V_PN")
ROTOR_SERIES = BASE + TURNED_ONLY + POOLS
HOLDS = ("supplied_drive_hi", "supplied_drive_lo", "supplied_load_lo", "supplied_load_hi")
LANE_ARRAYS = ("start", "final", "forward", "reverse") + HOLDS + ("reservoir_work", "heat")

# The echo's integer-typed keys (TABLE.md section 4), as paths; "lock[i][1]" is a lock value.
INTEGER_PATHS = {("rotor", "count"), ("population", "steps_per_turn"), ("register", "lanes"),
                 ("register", "states")}
BOOLEAN_PATHS = {("ion", "held"), ("rotor", "turned")}

_RESTART = re.compile(r"^restart at (\S+) s$")


class Lit(float):
    """A JSON real with its literal kept (CRITERIA.md section 1: S on the literals, read as decimals)."""

    def __new__(cls, s):
        o = float.__new__(cls, s)
        o.lit = s
        return o


class Segment:
    def __init__(self, index, start, end, last, torque, lock):
        self.index = index
        self.start = start  # Fraction
        self.end = end  # Fraction; the next segment's start, or the horizon for the last
        self.last = last
        self.torque = torque
        self.lock = lock

    def contains(self, tf):
        """SPEC.md section 0: [t_k, t_(k+1)), and the last segment includes the horizon."""
        if self.last:
            return self.start <= tf <= self.end
        return self.start <= tf < self.end

    def overlap(self, tf):
        """The overlap of the segment with [0, t]."""
        hi = min(self.end, tf)
        return max(Fraction(0), hi - self.start)


class Schedule:
    def __init__(self, entries, end):
        self.entries = [(frac(t), t, v) for t, v in entries]
        self.end = end

    def value_at(self, tf):
        """The value in force at t: each value from its own time, inclusive (LAWS.md section 0)."""
        val = None
        for t, _, v in self.entries:
            if t <= tf:
                val = v
            else:
                break
        return val

    def segments(self):
        out = []
        n = len(self.entries)
        for i, (t, _, v) in enumerate(self.entries):
            end = self.entries[i + 1][0] if i + 1 < n else self.end
            out.append((t, end, v, i + 1 == n))
        return out


class World:
    def __init__(self, name, block, arm):
        self.name = name
        self.block = block
        self.arm = arm
        self.end = frac(block["end_s"])
        self.end_raw = block["end_s"]
        self.T = D(block["temperature_K"])
        self.kBT = laws.kBT_of(self.T)
        self.RT = laws.RT_of(self.T)
        self.register = block.get("register")
        self.is_register = self.register is not None
        if self.is_register:
            self._init_register()
        else:
            self._init_rotor()

    # ----- arm 6 -----
    def _init_register(self):
        reg = self.register
        self.M = reg["lanes"]
        self.states = reg["states"]
        self.A = D(reg["drive_kBT"])
        self.w = D(reg["load_kBT"])
        self.sigma = D(reg["drive_share"])
        self.lam = D(reg["load_share"])
        self.k0 = D(reg["rate_per_s"])
        self.affinity = self.A - self.w  # exact in decimal from the doubles (CRITERIA.md 3.5)
        self.series = ()
        self.outputs = [(self.end, self.end_raw)]

    # ----- arms 3 to 5 -----
    def _init_rotor(self):
        b = self.block
        rot = b["rotor"]
        self.turned = bool(rot["turned"])
        self.N_r = rot["count"]
        drag = rot["drag"]
        self.drag_per = drag["per"]
        self.drag_value = D(drag["value"])
        self.gamma = self.drag_value if self.drag_per == "rad_per_s" else self.drag_value / TWO_PI
        pop = b.get("population")
        if pop is not None:
            self.steps_per_turn = pop["steps_per_turn"]
            self.Theta = TWO_PI / Decimal(self.steps_per_turn)
            self.kappa = D(pop["capacity_fmol_s"])
            self.lam = D(pop["load_share"])
            self.zeta = D(pop["voltage_share"])
        else:
            self.steps_per_turn = None
            self.Theta = None
            self.kappa = self.lam = self.zeta = None
        ion = b.get("ion")
        self.held = bool(ion["held"]) if ion is not None else None
        if ion is not None:
            self.z = D(ion["valence"])
            self.cP0 = D(ion["start_mM"]["P"])
            self.cN0 = D(ion["start_mM"]["N"])
            vols = ion.get("volumes_pL")
            if vols is not None:
                self.VP = D(vols["P"])
                self.VN = D(vols["N"])
                self.nP0 = self.VP * self.cP0  # exact products of the declared doubles (LAWS.md 6)
                self.nN0 = self.VN * self.cN0
            else:
                self.VP = self.VN = self.nP0 = self.nN0 = None
            self.x_held = (self.cN0 / self.cP0).ln() if self.held else None
        else:
            self.z = None
            self.x_held = None
            self.VP = self.VN = self.nP0 = self.nN0 = None
        mem = b.get("membrane")
        if mem is not None:
            self.C = D(mem["capacitance_pF"])
            self.V0 = D(mem["start_voltage_mV"])
        else:
            self.C = self.V0 = None
        self.torque = Schedule(b["torque_pN_nm"], self.end)
        self.lock = Schedule(b["lock"], self.end)
        self.outputs = [(frac(t), t) for t in b["outputs_s"]]
        cmp_ = b.get("compare_s")
        self.compare = [(frac(t), t) for t in cmp_] if cmp_ is not None else None
        ser = list(BASE)
        if self.turned:
            ser += list(TURNED_ONLY)
        if self.arm == 4:
            ser += list(POOLS)
        self.series = tuple(ser)
        self.torque_segments = [Segment(i, s, e, last, v, None)
                                for i, (s, e, v, last) in enumerate(self.torque.segments())]
        self.segments = self._merged_segments()

    def _merged_segments(self):
        """The torque and lock schedules' segments together (SPEC.md sections 0 and 6), numbered from 0."""
        bps = sorted({Fraction(0)} | {t for t, _, _ in self.torque.entries} | {t for t, _, _ in self.lock.entries})
        bps = [t for t in bps if t <= self.end]
        segs = []
        for i, t in enumerate(bps):
            last = i + 1 == len(bps)
            end = self.end if last else bps[i + 1]
            segs.append(Segment(i, t, end, last, self.torque.value_at(t), self.lock.value_at(t)))
        return segs

    def first_nonzero_torque(self):
        for t, _, v in self.torque.entries:
            if D(v) != 0:
                return t
        return None

    def torque_at(self, tf):
        return D(self.torque.value_at(tf))

    def locked_at(self, tf):
        return self.lock.value_at(tf) == 1

    def segment_at(self, tf, merged=True):
        segs = self.segments if merged else self.torque_segments
        for s in segs:
            if s.contains(tf):
                return s
        return segs[-1]

    def lock_intervals(self):
        """(t_lock, t_unlock) for each lock: the schedule's 1 and the 0 after it, or the horizon."""
        out = []
        ent = self.lock.entries
        for i, (t, _, v) in enumerate(ent):
            if v == 1 and (i == 0 or ent[i - 1][2] != 1):
                t_un = self.end
                for t2, _, v2 in ent[i + 1:]:
                    if v2 != 1:
                        t_un = t2
                        break
                out.append((t, t_un))
        return out

    def zero_torque_segments(self):
        """A free rotor's segments whose level is 0.0 (CRITERIA.md 3.4, C5.2)."""
        if self.turned:
            return []
        return [s for s in self.torque_segments if D(s.torque) == 0]

    def zero_rates(self, seg):
        """The accumulated series whose rate is zero by the world's structure on a segment (LAWS.md sections 1
        and 4): every one while locked; a free rotor's theta, drag_heat and external_work at zero torque; a
        turned rotor's drag_heat at zero drag, external_work at zero torque, population_work at zero torque and
        zero drag (w = 0), and theta, drag_heat, population_work and kinetic_heat where the net flux is zero by
        structure (a held drive of equal levels at zero torque, j_free = 0)."""
        if seg.lock == 1:
            return set(ACCUM)
        zero = set()
        tau0 = D(seg.torque) == 0
        if not self.turned:
            if tau0:
                zero |= {"theta", "drag_heat", "external_work"}
            return zero
        if self.drag_value == 0:
            zero.add("drag_heat")
        if tau0:
            zero.add("external_work")
            if self.drag_value == 0:
                zero.add("population_work")
            if self.held and self.cP0 == self.cN0:
                zero |= {"theta", "drag_heat", "population_work", "kinetic_heat"}
        return zero

    def omega_zero(self, seg):
        """The speed is zero by structure on a segment: locked, a free rotor at zero torque, or a turned rotor
        whose net flux is zero by structure."""
        if seg.lock == 1:
            return True
        if D(seg.torque) != 0:
            return False
        if not self.turned:
            return True
        return bool(self.held) and self.cP0 == self.cN0

    def entry_class(self, series, tf):
        """SPEC.md section 4 by structure, with reading 1's item 2 (READING-1-2026-11-29.md, 132d194f): a
        structural zero is class E wherever it occurs. An accumulated series is E at t = 0, and at every t > 0
        where its rate is zero by structure on every segment that starts before t (it has not moved from 0);
        omega is E where the speed is zero by structure at t (a segment's first time is inside it, the last
        segment holds the horizon). On every registered entry this gives SPEC section 4's enumeration (T0r)."""
        if self.is_register:
            raise ValueError("arm 6 carries no series classes")
        if series in ACCUM:
            if tf == 0:
                return "E"
            if all(series in self.zero_rates(s) for s in self.segments if s.start < tf):
                return "E"
        elif series == "omega":
            if self.omega_zero(self.segment_at(tf)):
                return "E"
        if self.arm == 4:
            return "R" if tf == 0 else "S"
        return "R"

    def is_stall(self):
        """A held turned world whose torque is the stall's: tau = x k_BT / Theta to 1e-12 relative (SPEC.md
        section 8, check 7, read at the rehearsal from structure)."""
        if self.is_register or not self.turned or not self.held or self.Theta is None:
            return False
        if len(self.torque.entries) != 1:
            return False
        tau = D(self.torque.entries[0][2])
        stall = self.x_held * self.kBT / self.Theta
        return tau != 0 and abs(tau - stall) <= abs(stall) * Decimal("1e-12")

    def echo_block(self):
        """The world's block without outputs_s, compare_s and execution (TABLE.md section 4)."""
        return {k: v for k, v in self.block.items() if k not in ("outputs_s", "compare_s", "execution")}


class Run:
    def __init__(self, name, arm, world, role, plant, variant, step, seed, cap, expects, is_retry=False):
        self.name = name
        self.arm = arm
        self.world = world
        self.role = role
        self.plant = plant
        self.variant = variant
        self.step = step  # Lit or None
        self.seed = seed
        self.cap = cap  # Lit or None: X2's cap where the run carries it
        self.expects = expects
        self.is_retry = is_retry
        self.restart_time = None
        if variant is not None and role == "support":
            m = _RESTART.match(variant)
            if m:
                self.restart_time = Fraction(Decimal(m.group(1)))
        self.h = frac(step) if step is not None else None
        self.steps = None
        if self.h is not None:
            q = world.end / self.h
            self.steps = q.numerator if q.denominator == 1 else None

    @property
    def honest(self):
        return self.role != "plant"

    def S(self, tf):
        """Steps to t, exact on the literals; None where h does not divide t."""
        q = tf / self.h
        return q.numerator if q.denominator == 1 else None

    def divides(self, tf):
        return self.h is not None and (tf / self.h).denominator == 1

    def output_literal(self, t, eps=1e-12):
        """The registered output (its literal's Fraction) that a row's double t matches within 1e-12 s."""
        for f, _ in self.outputs():
            if abs(float(f) - t) <= eps:
                return f
        return None

    def outputs(self):
        """t = 0 and the world's outputs that the step divides (SPEC.md section 2); for the restart, those at
        or after its time."""
        w = self.world
        if w.is_register:
            return list(w.outputs)
        outs = [(f, t) for f, t in w.outputs if self.divides(f)]
        if not any(f == 0 for f, _ in outs):
            outs.insert(0, (Fraction(0), 0.0))
        if self.restart_time is not None:
            outs = [(f, t) for f, t in outs if f >= self.restart_time]
        return outs

    def step_times(self):
        n = self.steps or 0
        return [self.h * k for k in range(1, n + 1)]


class Registry:
    def __init__(self, path):
        self.path = path
        raw, res = jsonio.parse_file(path, parse_float=Lit)
        if not res.ok or res.has_dups:
            raise ValueError("%s: %s" % (path, res.error or "a repeated key"))
        self.raw = raw
        self.sha256 = jsonio.sha256_bytes(raw)
        doc = jsonio.plain(res.obj)
        self.doc = doc
        self.schema = doc.get("schema")
        arms = {}
        for r in doc["runs"]:
            a = arms.setdefault(r["world"], r["arm"])
            if a != r["arm"]:
                raise ValueError("world %s has runs of two arms" % r["world"])
        self.worlds = {}
        for name, block in doc["worlds"].items():
            if name in arms:
                self.worlds[name] = World(name, block, arms[name])
        self.runs = {}
        self.order = []
        for r in doc["runs"]:
            step = r["step"]["s"] if r.get("step") else None
            ec = r.get("energy_check")
            run = Run(r["name"], r["arm"], self.worlds[r["world"]], r["role"], r["plant"], r["variant"], step,
                      r["seed"], ec["cap"] if ec else None, r.get("expects"))
            self.runs[run.name] = run
            self.order.append(run.name)
        retry = doc.get("retry") or {}
        self.retry_step = retry.get("arm4_step_s")
        self.retry_seeds = retry.get("arm6_seeds") or {}

    # ----- the retry's registered names (CRITERIA.md section 7) -----
    def retry_name(self, world_name):
        w = self.worlds[world_name]
        if w.arm == 4:
            return "%s h=%s retry" % (world_name, self.retry_step.lit if hasattr(self.retry_step, "lit")
                                      else repr(self.retry_step))
        if w.arm == 6:
            return "%s retry" % world_name
        return None

    def retry_run(self, world_name):
        w = self.worlds[world_name]
        name = self.retry_name(world_name)
        if w.arm == 4:
            caps = [r.cap for r in self.runs.values() if r.world is w and r.role == "judged"]
            cap = caps[0] if caps else None
            return Run(name, 4, w, "judged", None, None, self.retry_step, None, cap, None, is_retry=True)
        if w.arm == 6:
            return Run(name, 6, w, "judged", None, None, None, self.retry_seeds.get(world_name), None, None,
                       is_retry=True)
        return None

    def all_retry_names(self):
        return {self.retry_name(w): w for w, wd in self.worlds.items() if wd.arm in (4, 6)}

    def runs_of_arm(self, arm, roles=None):
        return [self.runs[n] for n in self.order if self.runs[n].arm == arm and (roles is None or
                                                                                  self.runs[n].role in roles)]

    def worlds_of_arm(self, arm):
        return [w for w in self.worlds.values() if w.arm == arm]

    def judged_runs_of_world(self, world, step=None):
        out = []
        for n in self.order:
            r = self.runs[n]
            if r.world is world and r.role == "judged" and (step is None or same_time(r.h, step)):
                out.append(r)
        return out

    def twin_of(self, run):
        """The restart's twin: the judged run of its world and step (CRITERIA.md 3.2, C4.3)."""
        for r in self.judged_runs_of_world(run.world, run.h):
            if r.plant is None and r.variant is None:
                return r
        return None

    def triple(self, world):
        """Arm 4's three halved steps, coarsest first."""
        runs = [r for r in self.judged_runs_of_world(world) if r.variant is None]
        runs.sort(key=lambda r: r.h, reverse=True)
        return runs

    def plant_runs(self):
        return [self.runs[n] for n in self.order if self.runs[n].role == "plant"]

    def honest_run_for(self, world, h):
        for r in self.judged_runs_of_world(world, h):
            if r.variant is None:
                return r
        return None
