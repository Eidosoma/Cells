"""FR-38 v3 code-blind references: the entry classes of SPEC.md §8, by structure alone.

Every function here reads only a family block of inputs.json (which sources act, where, and when)
and an output time. None reads a solution. The writer then checks that the model is exactly zero
at every `constant` entry and nonzero at every `stepped` one, as §8 claims its rules are closed.
"""

from __future__ import annotations

import re

LABEL_RE = re.compile(r"^(?P<cell>.+)-g(?P<gen>\d+)-(?P<chain>[^-]+(?:_[^-]+)*)(?:-(?P<win>[^-]+))?$")


class Structure:
    """The structural facts of one family block (run `D rate0` declares the zero-rate route)."""

    def __init__(self, block, run=None):
        self.block = block
        self.run = run
        ch = block["chains"]
        self.chain_cell = {c: ch[c]["cell"] for c in ch}
        self.release_of = {ch[c]["release"]["id"]: c for c in ch}
        self.windows = {w: (float(v["from_s"]), float(v["to_s"])) for w, v in block["windows"].items()}
        self.events = sorted(block["replacements"], key=lambda e: e["time_s"])
        self.births = {}
        for q in block["places"]:
            self.births[q] = [(0.0, 0)]
        for ev in self.events:
            self.births[ev["slot"]].append((float(ev["time_s"]), int(ev["generation"])))
        self.exported_rows = {e["row"] for e in block["exports"].values()}
        routes = []
        for rid, d in block["degradations"].items():
            routes.append((rid, d["row"], d["place"], float(d["k_per_s"]["value"])))
        for rid, d in block["outside_degradations"].items():
            routes.append((rid, d["row"], d["node"], float(d["k_per_s"]["value"])))
        if run == "D rate0":
            for rid, d in block["zero_rate_route"].items():
                routes.append((rid, d["row"], d["place"], float(d["k_per_s"]["value"])))
        self.routes = routes
        self.idle_routes = {r[0] for r in routes if r[3] == 0.0}
        lab = block.get("labels") or {}
        self.labelled = list(lab.get("rows", []))

    # generations of a cell: (birth, death, generation)
    def lives(self, cell):
        b = self.births[cell]
        out = []
        for i, (t_b, g) in enumerate(b):
            t_d = b[i + 1][0] if i + 1 < len(b) else float("inf")
            out.append((t_b, t_d, g))
        return out

    def parse(self, label):
        if label in ("resyn", "pool0"):
            return None
        m = LABEL_RE.match(label)
        if not m:
            raise ValueError(label)
        cell, gen, chain, win = m.group("cell"), int(m.group("gen")), m.group("chain"), m.group("win")
        if chain not in self.chain_cell:
            # a window name may follow a chain name that itself holds underscores
            raise ValueError(label)
        return cell, gen, chain, win

    def life_of(self, cell, gen):
        for t_b, t_d, g in self.lives(cell):
            if g == gen:
                return t_b, t_d
        raise ValueError((cell, gen))

    def has_loss_in_use(self, row):
        return any(r[1] == row and r[3] != 0.0 for r in self.routes)

    def supplied(self, row):
        return any(row in self.block["templates"][ev["template"]]["starts_fmol"] for ev in self.events)

    # ---- rules 1 to 7: a label class at a place -----------------------------------------------
    def label_constant(self, row, place, label, t):
        """True where SPEC.md §8's rules 1 to 7 make label_<row>@<place>/<label> constant at t."""
        if t == 0.0 and label != "pool0":                                         # rule 1
            return True
        p = self.parse(label)
        if p is not None:
            cell, gen, chain, win = p
            t_b, t_d = self.life_of(cell, gen)
            if t_b > 0.0 and t <= t_b:                                            # rule 2
                return True
            if win is not None:
                a, b = self.windows[win]
                if a >= t_d or b <= t_b:                                          # rule 3
                    return True
                if t <= a:                                                        # rule 4
                    return True
            if row not in self.exported_rows and cell != place:                   # rule 5
                return True
        if row not in self.exported_rows:                                         # rule 6
            for ev in self.events:
                if ev["slot"] == place and t > float(ev["time_s"]):
                    newcomer = int(ev["generation"])
                    own = p is not None and p[0] == place and p[1] == newcomer
                    later = p is not None and p[0] == place and p[1] > newcomer
                    if label != "resyn" and not own and not later:
                        return True
        if label == "resyn" and not self.has_loss_in_use(row) and not self.supplied(row):  # rule 7
            return True
        return False

    # ---- the class of every published series entry ------------------------------------------
    def constant(self, name, t):
        """True where SPEC.md §8 makes series `name` at output t a constant +0.0."""
        ev_times = [float(e["time_s"]) for e in self.events]
        t_e = ev_times[0] if ev_times else None
        if name.startswith("label_"):
            row_place, label = name[len("label_"):].split("/", 1)
            row, place = row_place.split("@", 1)
            return self.label_constant(row, place, label, t)
        if name.startswith("removed_H@"):                                         # rule 9
            label = name.split("/", 1)[1]
            if label != "resyn":
                return True
            return t <= t_e
        if name.startswith("removed_"):                                           # rule 8
            row_place, label = name[len("removed_"):].split("/", 1)
            row, place = row_place.split("@", 1)
            if t <= t_e:
                return True
            return self.label_constant(row, place, label, t_e)
        if name.startswith(("rem_", "replaced_removed_", "replaced_supplied_", "G_rem@")) or \
                name in ("G_out", "G_in"):                                        # rule 11
            return t_e is None or t <= t_e
        if "/g" in name and re.search(r"/g\d+$", name):                           # rules 10, 11
            gen = int(name.rsplit("/g", 1)[1])
            if t == 0.0:
                return True
            for ev in self.events:
                if int(ev["generation"]) == gen and t <= float(ev["time_s"]):
                    return True
            return False
        if name.startswith("int_D_row@"):                                         # rules 10, 12
            if t == 0.0:
                return True
            _, row, place = name.split("@")
            return not any(r[1] == row and r[2] == place and r[3] != 0.0 for r in self.routes)
        if name.startswith(("int_D@", "H_deg@")):                                 # rules 10, 12
            if t == 0.0:
                return True
            return name.split("@", 1)[1] in self.idle_routes
        if name.startswith(("int_", "H_tx@", "H_rel@", "H_exp@")) or name == "G_minus_G0":
            return t == 0.0                                                       # rule 10
        if name.startswith(("C@", "W@")):
            return t == 0.0                                                       # rule 10
        if name.startswith("E@"):
            chain = name[2:]
            held = self.block["chains"][chain]["release"]["machine"] == "held"
            return t == 0.0 and not held                                          # rule 10
        return False

    # ---- rule 13: a cohort's count or route-2 target at a sample ------------------------------
    def cohort_constant(self, cohort, t):
        return all(self.label_constant(cohort["row"], q, cohort["label"], t) for q in cohort["places"])
