"""The registered worlds and runs, read from an inputs file in ``inputs.json``'s schema.

Every number a rule uses comes from the inputs file (amendment 5, D9), so the rehearsal's invented worlds run
through the same code. Arm 7's twelve runs (amendment 4, item 1) and the retry's runs (amendment 4 item 2, as
amendment 5 V3 registers them only when owed) are added by rule.
"""

from decimal import Decimal

from . import num
from .num import dec, ZERO, ONE

PREFIX = "inv-"


def strip(name):
    return name[len(PREFIX):] if name.startswith(PREFIX) else name


def schedule(pairs):
    """A schedule [[time_s, value], ...], each in force from its time (amendment 5, D), as Decimals."""
    return [(dec(float(t)), dec(float(v))) for t, v in pairs]


def value_at(sched, t):
    current = None
    for start, value in sched:
        if start <= t:
            current = value
    return current if current is not None else ZERO


def integral(sched_a, sched_b, t_end):
    """∫₀^t_end a(s) b(s) ds for two piecewise-constant schedules."""
    if t_end <= 0:
        return ZERO
    marks = sorted({ZERO, t_end} | {s for s, _ in sched_a if 0 < s < t_end} | {s for s, _ in sched_b if 0 < s < t_end})
    total = ZERO
    for left, right in zip(marks, marks[1:]):
        total = num.add(total, num.mul(value_at(sched_a, left), value_at(sched_b, left), num.sub(right, left)))
    return total


class World:
    def __init__(self, name, block):
        self.name = name
        self.base = strip(name)
        self.block = block
        self.temperature = dec(float(block["temperature_K"]))
        self.RT = num.gas_constant_times(float(block["temperature_K"]))
        self.volumes = {node: dec(float(v)) for node, v in block.get("volumes_pL", {}).items()}
        self.nodes = sorted(self.volumes)
        self.collectors = list(block.get("collectors") or [])
        self.inlets = {inlet: {sp: schedule(s) for sp, s in species.items()}
                       for inlet, species in (block.get("inlets_mM") or {}).items()}
        self.links = [(link[0], link[1], schedule(link[2])) for link in (block.get("links_pL_per_s") or [])]
        self.faces = [(face[0], face[1], {sp: dec(float(v)) for sp, v in face[2].items()})
                      for face in (block.get("faces_pL_per_s") or [])]
        self.events = list(block.get("events") or [])
        self.labels = block.get("labels")
        self.sites = block.get("sites")
        self.start = {sp: {node: dec(float(v)) for node, v in amounts.items()}
                      for sp, amounts in (block.get("start_fmol") or {}).items()}
        species = set(self.start)
        for per in self.inlets.values():
            species |= set(per)
        self.species = sorted(species)
        self.end_s = block.get("end_s")
        self.outputs_s = block.get("outputs_s")
        self.compare_s = block.get("compare_s")

    # --- structure --------------------------------------------------------------------------------

    @property
    def has_face(self):
        return bool(self.faces)

    def linked_nodes(self):
        touched = set()
        for a, b, _ in self.links:
            touched.add(a)
            touched.add(b)
        return sorted(touched & set(self.nodes))

    def H(self):
        """Inlets, plus the nodes any link touches, plus the collector (CRITERIA.md §1)."""
        return len(self.inlets) + len(self.linked_nodes()) + len(self.collectors)

    def N(self):
        return len(self.species)

    def heat_holders(self):
        """The holders with an ``H_<i>``: nodes and collectors a link touches or a portion enters (amendment 3, C18)."""
        touched = set()
        for a, b, _ in self.links:
            touched.add(a)
            touched.add(b)
        for event in self.events:
            if event.get("kind") == "delivery":
                touched.add(event.get("to"))
        return sorted(touched & (set(self.nodes) | set(self.collectors)))

    def amount_holders(self):
        return list(self.nodes) + list(self.collectors)

    def supplied_species(self):
        species = set()
        for per in self.inlets.values():
            species |= set(per)
        return sorted(species)

    def flow_off(self):
        """Every link's rate is zero throughout (``J0``'s kind: SPEC.md §4's E entries at every output)."""
        return bool(self.links) and all(all(v == 0 for _, v in sched) for _, _, sched in self.links)

    def crossing_species(self):
        return sorted({sp for _, _, per in self.faces for sp, pa in per.items() if pa > 0})

    def site_node(self):
        return self.sites.get("node") if isinstance(self.sites, dict) else None

    def sites_amount(self):
        """copies × sites_per_copy / 602214076 fmol (amendment 5, V8)."""
        return num.div(num.mul(dec(float(self.sites["copies"])), dec(float(self.sites["sites_per_copy"]))),
                       num.SITES_PER_FMOL)

    def exchanges(self):
        return [e for e in self.events if e.get("kind") == "exchange"]

    def deliveries(self):
        return [e for e in self.events if e.get("kind") == "delivery"]

    def label_names(self):
        if not isinstance(self.labels, dict):
            return []
        return list(self.labels.get("names") or [])

    def label_base(self):
        return self.labels.get("base") if isinstance(self.labels, dict) else None

    def label_species(self):
        return self.labels.get("species") if isinstance(self.labels, dict) else None

    def label_series(self):
        sp = self.label_species()
        return ["label_%s_%s_%s" % (sp, name, i) for name in self.label_names() for i in self.amount_holders()]

    # --- scales (LAWS.md §9, READOUTS.md §2, amendment 2 item 2, amendment 5 C3) ---------------------

    def Lambda(self):
        """The largest |ln(c/1 mM)| over every concentration the world declares (LAWS.md §9)."""
        concentrations = []
        for sp, amounts in self.start.items():
            for node, amount in amounts.items():
                if node in self.volumes and self.volumes[node] > 0:
                    concentrations.append(num.div(amount, self.volumes[node]))
        for per in self.inlets.values():
            for sched in per.values():
                concentrations.extend(v for _, v in sched)
        for event in self.exchanges():
            concentrations.extend(dec(float(v)) for v in (event.get("buffer_mM") or {}).values())
        logs = [num.absd(num.ln(c)) for c in concentrations if c > 0]  # reading J20: a declared zero has no log
        return max(logs) if logs else ZERO

    def start_total(self, sp):
        return num.add(*self.start.get(sp, {}).values()) if self.start.get(sp) else ZERO

    def supplied(self, sp, t, own=None):
        """sp delivered to time t by inlets' links, portions and exchanges' buffer; a row at an event's time is the
        state before it (SPEC.md §1). ``own`` is an event whose supply counts too (amendment 2, item 2)."""
        t = dec(t)
        total = ZERO
        for source, _target, rate in self.links:
            if source in self.inlets and sp in self.inlets[source]:
                total = num.add(total, integral(rate, self.inlets[source][sp], t))
        for event in self.events:
            time = dec(float(event["time_s"]))
            if not (time < t or event is own):
                continue
            if event.get("kind") == "delivery":
                inlet = self.inlets.get(event.get("inlet"), {})
                if sp in inlet:
                    total = num.add(total, num.mul(dec(float(event["volume_pL"])), value_at(inlet[sp], time)))
            elif event.get("kind") == "exchange":
                buffer = event.get("buffer_mM") or {}
                if sp in buffer:
                    total = num.add(total, num.mul(dec(float(event["fraction"])), self.volumes[event["node"]],
                                                   dec(float(buffer[sp]))))
        return total

    def N_x(self, sp, t, own=None):
        return num.add(self.start_total(sp), self.supplied(sp, t, own))

    def s_F(self, t, own=None):
        total = num.add(*[self.N_x(sp, t, own) for sp in self.species]) if self.species else ZERO
        return num.mul(self.RT, num.add(self.Lambda(), ONE), total)

    def end(self, h):
        return dec(float(h)) if self.end_s == "one step" else dec(float(self.end_s))

    def V_end(self, collector):
        """The collector's volume at the end of the run (READOUTS.md §2), from the inputs."""
        end = self.end(1.0) if self.end_s != "one step" else ZERO
        total = ZERO
        for _source, target, rate in self.links:
            if target == collector:
                total = num.add(total, integral(rate, [(ZERO, ONE)], end))
        for event in self.deliveries():
            if event.get("to") == collector:
                total = num.add(total, dec(float(event["volume_pL"])))
        return total

    def grid_count(self, h):
        """``steps``: the declared grid's count (amendment 5, R7)."""
        return num.steps_on_grid(self.end(h), h)

    def outputs(self, h):
        """The run's registered outputs as (S, time): t = 0 and the world's times its step divides (SPEC.md §2)."""
        hd = dec(float(h))
        if self.outputs_s == "one step":
            return [(0, ZERO), (1, hd)]
        if self.outputs_s == "every step":
            count = num.steps_on_grid(self.end(h), h)
            return [(k, num.mul(Decimal(k), hd)) for k in range(count + 1)]
        result = [(0, ZERO)]
        for t in self.outputs_s:
            S = num.steps_on_grid(float(t), h)
            if S is not None and S > 0:
                result.append((S, dec(float(t))))
        return result

    def compare_times(self):
        """Class S's compared times: ``compare_s`` where the world has it (arm 2), else every output (D9)."""
        if isinstance(self.compare_s, list):
            return [dec(float(t)) for t in self.compare_s]
        if isinstance(self.outputs_s, list):
            return [dec(float(t)) for t in self.outputs_s]
        return []

    def reference_times(self):
        if isinstance(self.outputs_s, list):
            return [ZERO] + [dec(float(t)) for t in self.outputs_s]
        if isinstance(self.compare_s, list):
            return [ZERO] + [dec(float(t)) for t in self.compare_s]
        return [ZERO]

    # --- the echo (TABLE.md §3, amendment 4 item 3) ----------------------------------------------------

    def echo(self, step, no_router=False):
        block = {key: value for key, value in self.block.items() if key not in ("outputs_s", "compare_s")}
        if block.get("end_s") == "one step":
            block["end_s"] = step
        block["step_s"] = step
        if no_router:
            block["links_pL_per_s"] = []
            block["inlets_mM"] = {}
            block["collectors"] = []
        return block

    # --- SPEC.md §4's structural zeros --------------------------------------------------------------

    def structural_zero(self, series, t_is_zero):
        """True where SPEC.md §4 makes the entry +0.0 by the model's structure."""
        heats = {"H_face", "H_tot"} | {"H_%s" % i for i in self.heat_holders()}
        collector_series = set()
        for c in self.collectors:
            collector_series |= {"n_%s_%s" % (sp, c) for sp in self.species} | {"V_%s" % c}
        if self.flow_off():
            router_heats = {"H_%s" % i for i in self.heat_holders()}
            if series in collector_series or series in router_heats:
                return True
        if not t_is_zero:
            return False
        if series in collector_series or series in heats:
            return True
        if series.startswith("supplied_"):
            return True
        if series.startswith("label_") and isinstance(self.labels, dict):
            parts = series.split("_")
            holder = parts[-1]
            name = "_".join(parts[2:-1])
            if holder in self.collectors:
                return True
            if name != self.label_base():
                share = (self.labels.get("start_shares") or {}).get(holder, {}).get(name, 0)
                return float(share) == 0.0
        return False


class Run:
    """A registered run."""

    def __init__(self, name, arm, world, heat, step, role, variant=None, expects=None, retry=False, pair=None,
                 side=None):
        self.name = name
        self.arm = arm
        self.world = world
        self.heat = heat
        self.step = step
        self.role = role
        self.variant = variant
        self.expects = expects
        self.retry = retry
        self.pair = pair
        self.side = side

    @property
    def base_world(self):
        return strip(self.world)

    def restart_time(self):
        """The restart's time in its variant, ``restart at <t> s`` (amendment 5, R7 and D9)."""
        if isinstance(self.variant, str) and self.variant.startswith("restart at ") and self.variant.endswith(" s"):
            try:
                return float(self.variant[len("restart at "):-2])
            except ValueError:
                return None
        return None

    @property
    def no_router(self):
        return self.variant == "no router"


class Registry:
    def __init__(self, inputs, pairs=None, invented=False):
        self.inputs = inputs
        self.invented = invented
        self.worlds = {name: World(name, block) for name, block in inputs["worlds"].items()}
        self.runs = {}
        self.duplicates = []
        for entry in inputs["runs"]:
            name = entry["name"]
            if name in self.runs:
                self.duplicates.append(name)
                continue
            self.runs[name] = Run(name, entry["arm"], entry["world"], entry["heat"], float(entry["step"]["s"]),
                                  entry["role"], entry.get("variant"), entry.get("expects"))
        for name in self.duplicates:
            self.runs.pop(name, None)  # CRITERIA §4: a name listed twice is ignored and recorded
        placement = inputs.get("placement") or {}
        self.pairs = list(placement.get("arm_7_pairs") or []) or list(pairs or [])
        for pair in self.pairs:
            for side in ("wash", "router"):
                name = "%s %s" % (pair, side)
                self.runs[name] = Run(name, 7, pair, None, None, "judged", pair=pair, side=side)
        self.retry_runs = {}

    # --- ladders and the retry (CRITERIA §2, amendment 4 item 2, amendment 5 V3) -----------------------

    def ladder(self, arm, world, heat=None, with_retry=True):
        """The judged runs of one world (and heat), coarsest first, with its retry run if one is registered."""
        runs = [r for r in self.runs.values()
                if r.arm == arm and r.world == world and r.role == "judged" and not r.retry
                and r.variant is None and (heat is None or r.heat == heat)]
        runs.sort(key=lambda r: -r.step)
        if with_retry:
            for r in self.retry_runs.values():
                if r.arm == arm and r.world == world and (heat is None or r.heat == heat):
                    runs.append(r)
        return runs

    def retry_name(self, arm, world, heat):
        """Amendment 4 item 2's naming rule: the next halving of the ladder's finest step."""
        ladder = self.ladder(arm, world, heat if arm in (1, 2) else None, with_retry=False)
        step = ladder[-1].step / 2.0
        if arm in (1, 2):
            return "%s %s j=%d retry" % (world, heat, len(ladder)), step
        return "%s h=%r retry" % (world, step), step

    def retry_candidates(self):
        """Every retry run the naming rule can register: {name: (arm, world, heat, step)}."""
        found = {}
        for run in self.runs.values():
            if run.role != "judged" or run.retry or run.variant is not None or run.arm not in (1, 2, 5, 6):
                continue
            heat = run.heat if run.arm in (1, 2) else None
            ladder = self.ladder(run.arm, run.world, heat, with_retry=False)
            if len(ladder) < (4 if run.arm == 1 else 3):
                continue
            name, step = self.retry_name(run.arm, run.world, heat)
            found[name] = (run.arm, run.world, run.heat, step)
        return found

    def register_retry(self, name):
        """Register an owed retry run from its name. A name the rule does not give is not registered."""
        candidate = self.retry_candidates().get(name)
        if candidate is None:
            return None
        arm, world, heat, step = candidate
        retry = Run(name, arm, world, heat, step, "judged", None, None, retry=True)
        self.retry_runs[name] = retry
        self.runs[name] = retry
        return retry

    def find_support(self, arm, world, step, prefix):
        found = [r for r in self.runs.values()
                 if r.arm == arm and r.world == world and r.step == step and r.role == "support"
                 and isinstance(r.variant, str) and r.variant.startswith(prefix)]
        return found[0] if len(found) == 1 else None

    def no_exchange_twin(self, world):
        """The no-exchange twin of an exchange world (CRITERIA §3.1): ``N-none`` for ``N-buffered``, ``N-clean``."""
        base = strip(world)
        if base in ("N-buffered", "N-clean"):
            twin = world[:len(world) - len(base)] + "N-none"
            return twin if twin in self.worlds else None
        return None

    def find(self, arm, world, step, heat=None, variant=None, roles=("judged",)):
        """The run of a world and variant at the same step (and heat), not by the name (amendment 5, C14)."""
        found = [r for r in self.runs.values()
                 if r.arm == arm and r.world == world and r.step is not None and r.step == step
                 and r.variant == variant and r.role in roles and (heat is None or r.heat == heat)]
        return found[0] if len(found) == 1 else None


# --- CRITERIA §3.1's twins, by name after the prefix (amendment 1 item 6, amendment 5 C14) ---------------

TWIN_LABELLED = {"F1L": "F1", "F6L": "F6"}


def twin_world_name(registry, world, base_target):
    prefix = world[:len(world) - len(strip(world))]
    name = prefix + base_target
    return name if name in registry.worlds else None
