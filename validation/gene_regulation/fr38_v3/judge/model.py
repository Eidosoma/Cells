"""The family model, formed from a family block (RULES.md sections 3 to 5).

Nothing here is a literal of a registered world. The registered run names that the spec gives a role by name
(`D rate0`, the one run that carries the family's `zero_rate_route`, SPEC.md section 5 and TABLE.md section 3.1)
are read from the run list of the inputs file in use.
"""

import math
from dataclasses import dataclass, field

EPS = 2.0 ** -52
INF = math.inf
ZERO_RATE_RUN = "D rate0"  # SPEC.md section 5; TABLE.md section 3.1


class ModelError(Exception):
    """A family block the judge cannot form a model from (for example, an event version 1 does not admit)."""


@dataclass
class Series:
    """One series of READOUTS.md section 1, with what the criteria need of it."""

    name: str
    kind: str                 # see KINDS
    p: object = None          # 3, 2, or "note" (the constants note's p for the one-way counters)
    kappa: str = None         # "A" or "L"
    status: str = "judged"    # "judged", "reported" or "recorded"
    c3: str = None            # "judged" or "reported"; None where C2 is not formed
    scale: tuple = ("max_abs",)
    attrs: dict = field(default_factory=dict)


# kind -> (p, kappa, status, c3)
KINDS = {
    "amount": (3, "A", "judged", "judged"),
    "hold": (3, "A", "judged", "judged"),
    "machines": (3, "A", "judged", "reported"),
    "stage_sum": (3, "A", "judged", "reported"),
    "counter": (3, "A", "judged", "judged"),
    "net_export": (3, "A", "judged", "judged"),
    "oneway": ("note", "A", "judged", "judged"),
    "removal_counter": (3, "A", "judged", "judged"),
    "record": (3, "A", "judged", "judged"),
    "label": (2, "L", "judged", "judged"),
    "removed": (2, "L", "judged", "judged"),
    "removed_H": (2, "L", "judged", "judged"),
    # Reported readouts carry the orders amendment 1, item 12 gives them (their C2 and C3 are reported only)
    "complex": (3, "A", "reported", None),
    "transit": (3, "A", "reported", None),
    "heat": (2, "A", "reported", None),
    "G": (3, "A", "reported", None),
    "G_event": (3, "A", "reported", None),
}

# LAWS.md section 6's cumulative counters, by kind, for SPEC.md section 8's rule 10
LAWS6_COUNTER_KINDS = {"stage_sum", "counter", "net_export", "oneway", "removal_counter"}


def make_series(name, kind, scale=("max_abs",), **attrs):
    p, kappa, status, c3 = KINDS[kind]
    return Series(name=name, kind=kind, p=p, kappa=kappa, status=status, c3=c3, scale=scale, attrs=attrs)


class Family:
    """A family's world, from its block in an inputs file in `inputs.json`'s schema."""

    def __init__(self, name, inputs):
        self.name = name
        self.inputs = inputs
        self.block = inputs["families"][name]
        b = self.block
        self.constants = inputs["constants"]
        self.copy_fmol = self.constants["copy_fmol"]
        self.runs = {r["name"]: r for r in inputs["runs"] if r["family"] == name}
        self.judge_plants = {p["name"]: p for p in inputs.get("judge_plants", []) if p["family"] == name}

        # Places and rows
        self.places = b["places"]
        self.cells = [q for q, v in self.places.items() if v["kind"] == "cell"]
        self.nodes = [q for q, v in self.places.items() if v["kind"] == "finite node"]
        self.baths = [q for q, v in self.places.items() if v["kind"] == "held bath"]
        self.rows_at = {q: list(b["starts"][q].keys()) for q in self.places}

        # The output grid
        g = b["grid"]
        self.horizon = g["horizon_s"]
        self.every = g["output_every_s"]
        n = self.horizon / self.every
        if n != int(n) or n < 1:
            raise ModelError(f"family {name}: horizon {self.horizon} is not a whole number of outputs")
        self.n_out = int(n) + 1
        self.times = [i * self.every for i in range(self.n_out)]
        self.index_of = {t: i for i, t in enumerate(self.times)}

        # Events and generations
        self.events = sorted(b.get("replacements", []), key=lambda e: e["time_s"])
        self.event_at = {}
        for e in self.events:
            if e["slot"] in self.event_at:
                raise ModelError(f"family {name}: a second event on {e['slot']} (version 1's limit)")
            self.event_at[e["slot"]] = e
        self.gens = {}
        for c in self.cells:
            if c in self.event_at:
                te = self.event_at[c]["time_s"]
                k1 = self.event_at[c]["generation"]
                self.gens[c] = [(0, 0.0, te), (k1, te, INF)]
            else:
                self.gens[c] = [(0, 0.0, INF)]

        # Chains, releases and pools
        self.chains = b["chains"]
        self.release_of = {ch: v["release"]["id"] for ch, v in self.chains.items()}
        self.chain_of_release = {v: k for k, v in self.release_of.items()}
        self.pools = b["pools"]

        # Loss routes and exports
        self.base_routes = {}
        for rid, r in b.get("degradations", {}).items():
            self.base_routes[rid] = {"row": r["row"], "place": r["place"], "monomer": r["monomer"],
                                     "k": r["k_per_s"]["value"], "outside": False}
        for rid, r in b.get("outside_degradations", {}).items():
            self.base_routes[rid] = {"row": r["row"], "place": r["node"], "monomer": r["monomer"],
                                     "k": r["k_per_s"]["value"], "outside": True}
        self.zero_rate = {}
        for rid, r in (b.get("zero_rate_route") or {}).items():
            self.zero_rate[rid] = {"row": r["row"], "place": r["place"], "monomer": r["monomer"],
                                   "k": r["k_per_s"]["value"], "outside": False}
        self.exports = b.get("exports", {})
        self.templates = b.get("templates", {})

        # Labels, in SPEC.md's order
        lab = b.get("labels")
        self.labelled_rows = list(lab["rows"]) if lab else []
        self.base_label = lab["in_force"] if lab else None
        self.labels = list(lab["declared"]) if lab else []
        self.label_meta = {}
        if lab:
            for ch, wins in lab["producers"].items():
                cell = self.chains[ch]["cell"]
                for k, birth, death in self.gens[cell]:
                    root = f"{cell}-g{k}-{ch}"
                    self.labels.append(root)
                    self.label_meta[root] = {"cell": cell, "k": k, "chain": ch, "window": None,
                                             "birth": birth, "death": death}
                    for w in wins:
                        self.labels.append(f"{root}-{w}")
                        self.label_meta[f"{root}-{w}"] = {"cell": cell, "k": k, "chain": ch, "window": w,
                                                          "birth": birth, "death": death}
        self.windows = b.get("windows", {})
        self.cohorts = b.get("cohorts", [])
        self.exported_rows = {e["row"] for e in self.exports.values()}
        self._memo = {}  # pure functions of the block and their arguments; the block is never changed after this

    # ------------------------------------------------------------------ runs
    def reference_run(self, run):
        """The judged run whose reference a table run is compared with, or whose classes it takes."""
        r = self.runs[run]
        while r["role"] == "plant":
            r = self.runs[r["judged_as"]]
        if r["role"] == "judged":
            return r["name"]
        judged = [n for n, v in self.runs.items() if v["role"] == "judged" and n != ZERO_RATE_RUN]
        if len(judged) != 1:
            raise ModelError(f"family {self.name}: support run {run} has no single judged run")
        return judged[0]

    def has_zero_rate(self, run):
        """Whether a run carries the family's zero_rate_route (SPEC.md section 5)."""
        r = self.runs[run]
        while r["role"] == "plant":
            r = self.runs[r["judged_as"]]
        return r["name"] == ZERO_RATE_RUN and bool(self.zero_rate)

    def routes(self, run=None, zero_rate=None):
        """The loss routes of a run: the family's, and its zero-rate route where the run carries it."""
        out = dict(self.base_routes)
        if zero_rate is None:
            zero_rate = run is not None and self.has_zero_rate(run)
        if zero_rate:
            out.update(self.zero_rate)
        return out

    # ------------------------------------------------------------------ helpers
    def chain_at(self, cell):
        return [ch for ch, v in self.chains.items() if v["cell"] == cell]

    def te(self, cell):
        e = self.event_at.get(cell)
        return e["time_s"] if e else None

    def first_event_time(self):
        return self.events[0]["time_s"] if self.events else None

    def residue_mu(self, chain):
        """mu_res = fl(mu_R / L), formed in doubles (LAWS.md section 0)."""
        prod = self.chains[chain]["product"]
        return self.block["species"][prod]["standard_mu_RT"] / self.chains[chain]["residues"]

    def rate_at(self, route, t_start, routes):
        """A route's declared rate in force over an interval starting at t_start."""
        r = routes[route]
        if not r["outside"]:
            cell = r["place"]
            te = self.te(cell)
            if te is not None and t_start >= te:
                tmpl = self.templates[self.event_at[cell]["template"]]
                if route in tmpl["rates"]:
                    return tmpl["rates"][route]["value"]
        return r["k"]

    def k_export_at(self, export, t_start):
        e = self.exports[export]
        te = self.te(e["cell"])
        if te is not None and t_start >= te:
            tmpl = self.templates[self.event_at[e["cell"]]["template"]]
            if export in tmpl["rates"]:
                return tmpl["rates"][export]["value"]
        return e["k_E_per_s"]["value"]

    # ------------------------------------------------------------------ published series
    def published_rows(self, run=None):
        """READOUTS.md section 2: the rows a route of the family moves, at each place."""
        moved = {q: set() for q in self.places}
        for ch, v in self.chains.items():
            c = v["cell"]
            moved[c].update(v["draws"].keys())
            moved[c].update(v["releases"].keys())
            moved[c].update(v["release"]["fates"].values())
        for r in self.routes(run).values():
            moved[r["place"]].update([r["row"], r["monomer"]])
        for e in self.exports.values():
            moved[e["cell"]].add(e["row"])
            moved[e["node"]].add(e["row"])
            moved[e["cell"]].update(e["coupling"].keys())
        return {q: [row for row in self.rows_at[q] if row in moved[q]] for q in self.places}

    def label_places(self, row, run=None):
        """The cells and finite nodes where a labelled row's labels are published."""
        pub = self.published_rows(run)
        return [q for q in self.places if q not in self.baths and row in pub[q]]

    def generation_counters(self, cell):
        """READOUTS.md section 1: the counters a replaced slot's generations hold, with the net export."""
        out = []
        for ch in self.chain_at(cell):
            rel = self.release_of[ch]
            out += [f"int_J_I@{ch}", f"int_S@{ch}", f"int_Q@{ch}",
                    f"int_Q@{rel}/durable", f"int_Q@{rel}/short_lived"]
            for rid, r in self.base_routes.items():
                if not r["outside"] and r["place"] == cell:
                    out.append(f"int_D@{rid}")
            for eid, e in self.exports.items():
                if e["cell"] == cell:
                    out += [f"int_E_fwd@{eid}", f"int_E_bwd@{eid}", f"int_E@{eid}"]
        return out

    def published(self, run=None):
        """Every series READOUTS.md section 2 publishes for the family, in a run (ordered dict name -> Series)."""
        key = ("published", run if self.has_zero_rate_safe(run) else None)
        if key not in self._memo:
            self._memo[key] = self._published(run)
        return dict(self._memo[key])

    def has_zero_rate_safe(self, run):
        return run is not None and run in self.runs and self.has_zero_rate(run)

    def _published(self, run=None):
        out = {}

        def add(s):
            out[s.name] = s

        routes = self.routes(run)
        for q, rows in self.published_rows(run).items():
            for row in rows:
                add(make_series(f"n_{row}@{q}", "amount", row=row, place=q))
        for ch, v in self.chains.items():
            rel = v["release"]["id"]
            add(make_series(f"H@{rel}", "hold", release=rel, chain=ch))
            add(make_series(f"E@{ch}", "machines", chain=ch))
            for j in range(1, v["stages"] + 1):
                add(make_series(f"C@{ch}/{j}", "complex", chain=ch, stage=j))
            add(make_series(f"W@{ch}", "transit", chain=ch))
            add(make_series(f"int_J_I@{ch}", "stage_sum", chain=ch, counter=True))
            add(make_series(f"int_S@{ch}", "stage_sum", chain=ch, counter=True))
            add(make_series(f"int_Q@{ch}", "counter", chain=ch))
            for fate in ("durable", "short_lived"):
                add(make_series(f"int_Q@{rel}/{fate}", "counter", release=rel, fate=fate))
        for pool in self.pools:
            add(make_series(f"F@{pool}", "machines", pool=pool))
        for rid, r in routes.items():
            add(make_series(f"int_D@{rid}", "counter", route=rid))
        for eid in self.exports:
            add(make_series(f"int_E@{eid}", "net_export", export=eid))
            add(make_series(f"int_E_fwd@{eid}", "oneway", export=eid))
            add(make_series(f"int_E_bwd@{eid}", "oneway", export=eid))
        for row, q in self.int_D_rows():
            add(make_series(f"int_D_row@{row}@{q}", "counter", row=row, place=q, summed=True))
        for cell, ev in self.event_at.items():
            for ch in self.chain_at(cell):
                rel = self.release_of[ch]
                add(make_series(f"rem_C@{ch}", "removal_counter", chain=ch, cell=cell))
                add(make_series(f"rem_W@{ch}", "removal_counter", chain=ch, cell=cell))
                add(make_series(f"rem_H@{rel}", "removal_counter", release=rel, cell=cell))
            for row in self.rows_at[cell]:
                add(make_series(f"replaced_removed_{row}@{cell}", "record", row=row, cell=cell))
                add(make_series(f"replaced_supplied_{row}@{cell}", "record", row=row, cell=cell))
            for k, birth, death in self.gens[cell]:
                for base in self.generation_counters(cell):
                    base_s = out.get(base)
                    kind = base_s.kind if base_s else "counter"
                    add(make_series(f"{base}/g{k}", kind, scale=("max_abs_of", base), base=base, k=k,
                                    birth=birth, death=death, cell=cell, generation=True))
            if self.labelled_rows:
                for row in self.labelled_rows:
                    for lab in self.labels:
                        add(make_series(f"removed_{row}@{cell}/{lab}", "removed",
                                        scale=("max_abs_of", f"n_{row}@{cell}"), row=row, cell=cell, label=lab))
                for ch in self.chain_at(cell):
                    rel = self.release_of[ch]
                    for lab in self.labels:
                        add(make_series(f"removed_H@{rel}/{lab}", "removed_H",
                                        scale=("max_abs_of", f"H@{rel}"), release=rel, cell=cell, label=lab))
        for row in self.labelled_rows:
            for q in self.label_places(row, run):
                for lab in self.labels:
                    add(make_series(f"label_{row}@{q}/{lab}", "label", scale=("max_abs_of", f"n_{row}@{q}"),
                                    row=row, place=q, label=lab))
        for ch in self.chains:
            add(make_series(f"H_tx@{ch}", "heat", scale=("heat",), chain=ch))
        for ch, v in self.chains.items():
            rel = v["release"]["id"]
            for fate in ("durable", "short_lived"):
                add(make_series(f"H_rel@{rel}/{fate}", "heat", scale=("heat",), release=rel, fate=fate))
        for rid in routes:
            add(make_series(f"H_deg@{rid}", "heat", scale=("heat",), route=rid))
        for eid in self.exports:
            add(make_series(f"H_exp@{eid}", "heat", scale=("heat",), export=eid))
        add(make_series("G_minus_G0", "G", scale=("G",)))
        if self.events:
            add(make_series("G_out", "G_event"))
            add(make_series("G_in", "G_event"))
            for cell in self.event_at:
                for ch in self.chain_at(cell):
                    add(make_series(f"G_rem@{ch}", "G_event", chain=ch, cell=cell))
        return out

    def int_D_rows(self):
        """The (row, place) pairs that publish int_D_row: each fate row at its chain's cell, and each exported
        row at its node (READOUTS.md section 2)."""
        pairs = []
        for ch, v in self.chains.items():
            for row in v["release"]["fates"].values():
                if (row, v["cell"]) not in pairs:
                    pairs.append((row, v["cell"]))
        for e in self.exports.values():
            if (e["row"], e["node"]) not in pairs:
                pairs.append((e["row"], e["node"]))
        return pairs

    def table_series(self, run, labelled=True):
        """TABLE.md section 4.1: every series an entry of this run carries (ordered dict name -> Series)."""
        key = ("table", run if self.has_zero_rate_safe(run) else None, labelled)
        if key not in self._memo:
            self._memo[key] = self._table_series(run, labelled)
        return dict(self._memo[key])

    def _table_series(self, run, labelled=True):
        out = dict(self.published(run))
        for q in self.places:
            for row in self.rows_at[q]:
                name = f"n_{row}@{q}"
                if name not in out:
                    out[name] = make_series(name, "amount", row=row, place=q)
                    out[name].status = "recorded"
        for row in self.labelled_rows:
            for q in self.places:
                if q in self.baths:
                    continue
                for lab in self.labels:
                    name = f"label_{row}@{q}/{lab}"
                    if name not in out:
                        out[name] = make_series(name, "label", scale=("max_abs_of", f"n_{row}@{q}"),
                                                row=row, place=q, label=lab)
                        out[name].status = "recorded"
        if not labelled:
            out = {k: v for k, v in out.items() if v.kind not in ("label", "removed", "removed_H")}
        return out

    def physical(self, series):
        """E1's physical series: every series but the labels and the removal records by label."""
        return {k: v for k, v in series.items() if v.kind not in ("label", "removed", "removed_H")}

    # ------------------------------------------------------------------ classes (SPEC.md section 8)
    def label_constant(self, row, place, lab, t, run=None):
        """Rules 1 to 7 for `label_<row>@<place>/<lab>` at output time t."""
        if t == 0.0 and lab != "pool0":                                         # rule 1
            return True
        meta = self.label_meta.get(lab)
        if meta is not None:
            if t <= meta["birth"]:                                              # rule 2
                return True
            w = meta["window"]
            if w is not None:
                win = self.windows[w]
                if win["from_s"] >= meta["death"] or win["to_s"] <= meta["birth"]:  # rule 3
                    return True
                if t <= win["from_s"]:                                          # rule 4
                    return True
            if (row not in self.exported_rows and self.places[place]["kind"] == "cell"
                    and place != meta["cell"]):                                 # rule 5
                return True
        te = self.te(place) if self.places[place]["kind"] == "cell" else None
        if row not in self.exported_rows and te is not None and t > te:        # rule 6
            if lab == self.base_label:
                return False
            if meta is not None and meta["cell"] == place and meta["birth"] >= te:
                return False
            return True
        if lab == self.base_label:                                              # rule 7
            in_use = [r for r in self.routes(run).values() if r["row"] == row and r["k"] > 0.0]
            if not in_use and not self.events:
                return True
        return False

    def constant_mask(self, s, run=None, q18=True):
        key = ("mask", s.name, run if self.has_zero_rate_safe(run) else (None if run is None else "plain"), q18)
        if key not in self._memo:
            self._memo[key] = self._constant_mask(s, run, q18)
        return list(self._memo[key])

    def _constant_mask(self, s, run=None, q18=True):
        """The class of each output of series `s` in a run, by SPEC.md section 8 as amendment 1, item 10 amends
        rule 10 (`int_D_row` is constant at t = 0): True where constant, False where stepped. `run` is the
        reference run whose classes apply (RULES.md section 5). `q18` stays a parameter for the self-tests."""
        a = s.attrs
        T = self.times
        k = s.kind
        if k == "label":
            return [self.label_constant(a["row"], a["place"], a["label"], t, run) for t in T]
        if k == "removed":
            te = self.te(a["cell"])
            after = self.label_constant(a["row"], a["cell"], a["label"], te, run)
            return [t <= te or after for t in T]                                # rule 8
        if k == "removed_H":
            te = self.te(a["cell"])
            if a["label"] != self.base_label:                                   # rule 9
                return [True for _ in T]
            return [t <= te for t in T]
        if a.get("generation"):
            return [t == 0.0 or t <= a["birth"] for t in T]                     # rules 10 and 11
        if k in ("removal_counter", "record", "G_event"):
            te = self.te(a["cell"]) if "cell" in a else self.first_event_time()
            return [t <= te for t in T]                                         # rule 11 (and 10 at t = 0)
        if k in ("counter", "heat") and "route" in a and self.routes(run)[a["route"]]["k"] == 0.0:
            return [True for _ in T]                                            # rule 12: an idle route
        mask = [False for _ in T]
        if k == "counter" and a.get("summed"):
            in_use = [r for r in self.routes(run).values()
                      if r["row"] == a["row"] and r["place"] == a["place"] and r["k"] > 0.0]
            if not in_use:
                return [True for _ in T]                                        # rule 12: a row with none
            mask[0] = bool(q18)                                                 # rule 10, as amended
            return mask
        if k in LAWS6_COUNTER_KINDS or k in ("heat", "G", "complex", "transit"):
            mask[0] = True                                                      # rule 10
        if k == "machines" and "chain" in a and self.chains[a["chain"]]["release"]["machine"] == "returned":
            mask[0] = True                                                      # rule 10: E@<chain>, returned
        return mask

    def cohort_constant(self, cohort, t, run=None):
        """Rule 13: a cohort's count or route-2 target is constant where its label's class is constant at every
        one of its places by rules 1 to 7."""
        return all(self.label_constant(cohort["row"], q, cohort["label"], t, run) for q in cohort["places"])
