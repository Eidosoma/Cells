"""FR-38 v3 code-blind references: the worlds' laws as one ODE.

Written from the spec folder (`../spec/`) and the sheet sections that its LAWS.md names, and from
nothing else. It imports no engine module.

The state of a world is every row a route moves, the chains' stage complexes, holds and free
machines, every cumulative counter and heat class, the replaced slots' current-generation
counters, and every membership class of every labelled row at every place it lives
(LAWS.md §1 to §7). Every quantity is carried in the dtype the caller chooses: numpy's long
double (x87 extended, 64-bit significand) for the published files, float64 for quick sizing.

The membership classes follow LAWS.md §4 (erratum J): a forward move leaves at its source's
shares, and an arrival enters at the label in force for its source. Each class is integrated by
its own law; none is formed as a difference of others.

The right-hand side works on a batch of states, shape (B, N), so that an integrator can evaluate
independent stages in one call. Within one output interval it has no explicit time dependence.
"""

from __future__ import annotations

import numpy as np

KIND_CELL = "cell"
KIND_NODE = "finite node"
KIND_BATH = "held bath"
COUNTERS = ("JI", "S", "Q", "Qd", "Qs", "D", "Ef", "Eb")


def label_name(cell, gen, chain, window=None):
    base = f"{cell}-g{gen}-{chain}"
    return base if window is None else f"{base}-{window}"


class World:
    """One family block of inputs.json, compiled into index maps, rates and a right-hand side.

    `variant` selects a plant's change where it changes the laws (SPEC.md §10):
      - "rate0": family D's zero-rate route is declared (`D rate0`), at its value or at
                 `zero_rate_k` (plant Pd1);
      - "Pd5":   deg_R_b's re-synthesis at deg_R_a's affinity, its net move returning M2.
    `label_groups` lists extra sets of membership classes integrated beside the honest set,
    each a dict: name; schedules (chain -> callable t -> label; a chain not named uses its
    derived schedule); transfer ("one_way" | "net_at_cell_shares" | "return_at_resyn"); and
    node_resyn_label (None, or the label that a node's re-synthesis enters).
    """

    def __init__(self, block, constants, dtype=np.longdouble, variant=None, zero_rate_k=None,
                 label_groups=()):
        self.block = block
        self.dt = dt = dtype
        self.variant = variant
        self.RT = dt(constants["RT_kJ_per_mol"])
        self.copy = float(constants["copy_fmol"])
        self.c0 = dt(constants["standard_concentration_mM"])

        # ---- places, species and starts ---------------------------------------------------
        self.places = list(block["places"])
        self.kind = {q: block["places"][q]["kind"] for q in self.places}
        self.vol = {q: dt(block["places"][q]["volume_pL"]) for q in self.places}
        self.species = block["species"]
        self.mu0 = {s: dt(v["standard_mu_RT"]) for s, v in self.species.items()
                    if "standard_mu_RT" in v}
        self.start = {(r, q): dt(block["starts"][q][r]["fmol"])
                      for q in self.places for r in block["starts"][q]}

        # ---- chains, releases and pools ---------------------------------------------------
        ch = block["chains"]
        self.chains = list(ch)
        nch = len(self.chains)
        stages = {int(ch[c]["stages"]) for c in self.chains}
        if len(stages) != 1:
            raise ValueError("every chain must have the same number of stages")
        self.m = stages.pop()
        self.ch_cell = [ch[c]["cell"] for c in self.chains]
        self.ch_L = [int(ch[c]["residues"]) for c in self.chains]
        self.ch_r = []
        for c in self.chains:
            L, m = int(ch[c]["residues"]), int(ch[c]["stages"])
            if L % m:
                raise ValueError("m must divide L")
            self.ch_r.append(L // m)
        self.ch_rd = np.array([dt(r) for r in self.ch_r], dtype=dt)
        self.ch_kappa = np.array([dt(ch[c]["speed_nt_per_s"]) / dt(r)
                                  for c, r in zip(self.chains, self.ch_r)], dtype=dt)
        self.ch_rel = [ch[c]["release"] for c in self.chains]
        self.rel_ids = [rl["id"] for rl in self.ch_rel]
        self.ch_product = [ch[c]["product"] for c in self.chains]
        self.ch_fates = [(rl["fates"]["durable"], rl["fates"]["short_lived"]) for rl in self.ch_rel]
        self.ch_p = np.array([dt(rl["durable_fraction"]) for rl in self.ch_rel], dtype=dt)
        self.ch_tau = np.array([dt(rl["dwell_s"]) for rl in self.ch_rel], dtype=dt)
        self.ch_held = np.array([rl["machine"] == "held" for rl in self.ch_rel])
        for rl in self.ch_rel:
            if rl["machine"] not in ("held", "returned") or rl["label_at"] != "release":
                raise ValueError("machine held|returned, labels marked at release")
        # c_T = T x COPY_FMOL / V_c (LAWS.md §1); copies convert in doubles
        self.ch_cT = np.array([dt(float(ch[c]["template_copies"]) * self.copy) / self.vol[cell]
                               for c, cell in zip(self.chains, self.ch_cell)], dtype=dt)
        self.ch_kI0 = np.array([dt(ch[c]["k_I_per_mM_s"]) for c in self.chains], dtype=dt)
        self.pools = list(block["pools"])
        self.pool_M = np.array([dt(float(block["pools"][p]["machines_copies"]) * self.copy)
                                for p in self.pools], dtype=dt)
        self.ch_pool_i = np.array([self.pools.index(ch[c]["pool"]) for c in self.chains],
                                  dtype=np.int64)
        for c in self.chains:
            if block["pools"][ch[c]["pool"]]["cell"] != ch[c]["cell"]:
                raise ValueError("a pool and its chain share one cell")
        self.ch_H0 = np.array([dt(float(rl["initial_copies"]) * self.copy) for rl in self.ch_rel],
                              dtype=dt)
        # each chain's residue potential: fl(mu_R / L), formed in doubles (LAWS.md §0)
        self.res_mu = {}
        self.row_L = {}
        for i, c in enumerate(self.chains):
            v = dt(float(self.species[self.ch_product[i]]["standard_mu_RT"]) / float(self.ch_L[i]))
            for f in self.ch_fates[i]:
                if self.species[f]["standard_mu_RT"] != self.species[self.ch_product[i]]["standard_mu_RT"]:
                    raise ValueError("a fate row carries its product's potential")
                if f in self.res_mu and (self.res_mu[f] != v or self.row_L[f] != self.ch_L[i]):
                    raise ValueError("one residue potential and length per fate row")
                self.res_mu[f] = v
                self.row_L[f] = self.ch_L[i]
        self.ch_mures = np.array([self.res_mu[p] for p in self.ch_product], dtype=dt)

        # ---- loss routes (degradations, outside degradations, D rate0's route) -------------
        routes = []
        for rid, d in block["degradations"].items():
            routes.append((rid, d["row"], d["place"], d["monomer"], d["k_per_s"]["value"]))
        for rid, d in block["outside_degradations"].items():
            routes.append((rid, d["row"], d["node"], d["monomer"], d["k_per_s"]["value"]))
        if variant == "rate0":
            for rid, d in block["zero_rate_route"].items():
                k = d["k_per_s"]["value"] if zero_rate_k is None else zero_rate_k
                routes.append((rid, d["row"], d["place"], d["monomer"], k))
        self.routes = [r[0] for r in routes]
        nr = len(self.routes)
        self.rt_row = [r[1] for r in routes]
        self.rt_place = [r[2] for r in routes]
        self.rt_mono = [r[3] for r in routes]
        self.rt_k0 = np.array([dt(r[4]) for r in routes], dtype=dt)
        self.rt_L = np.array([dt(self.row_L[r[1]]) for r in routes], dtype=dt)
        self.rt_mures = np.array([self.res_mu[r[1]] for r in routes], dtype=dt)
        if variant == "Pd5":
            self.pd5 = (self.routes.index("deg_R_a"), self.routes.index("deg_R_b"))

        # ---- exports --------------------------------------------------------------------------
        ex = block["exports"]
        self.exports = list(ex)
        ne = len(self.exports)
        self.ex_row = [ex[e]["row"] for e in self.exports]
        self.ex_cell = [ex[e]["cell"] for e in self.exports]
        self.ex_node = [ex[e]["node"] for e in self.exports]
        self.ex_chain = [ex[e]["chain"] for e in self.exports]
        self.ex_coup = [dict(ex[e]["coupling"]) for e in self.exports]
        self.ex_sat = [dict(ex[e]["saturation_mM"]) for e in self.exports]
        self.ex_kE0 = np.array([dt(ex[e]["k_E_per_s"]["value"]) for e in self.exports], dtype=dt)
        for i in range(ne):
            if sorted(r for r, v in self.ex_coup[i].items() if v < 0) != sorted(self.ex_sat[i]):
                raise ValueError("an export saturates in exactly its consumed coupling rows")
            if self.kind[self.ex_node[i]] != KIND_NODE:
                raise ValueError("an export enters a finite node")

        # ---- the rows that a route moves ------------------------------------------------
        moved = set()
        for i, c in enumerate(self.chains):
            cell = self.ch_cell[i]
            moved.update((r, cell) for r in ch[c]["draws"])
            moved.update((r, cell) for r in ch[c]["releases"])
            moved.update((f, cell) for f in self.ch_fates[i])
        for i in range(nr):
            moved.add((self.rt_row[i], self.rt_place[i]))
            moved.add((self.rt_mono[i], self.rt_place[i]))
        for i in range(ne):
            moved.add((self.ex_row[i], self.ex_cell[i]))
            moved.add((self.ex_row[i], self.ex_node[i]))
            moved.update((r, self.ex_cell[i]) for r in self.ex_coup[i])
        sp = list(self.species)
        self.rows = sorted(moved, key=lambda rq: (self.places.index(rq[1]), sp.index(rq[0])))
        self.row_i = {rq: i for i, rq in enumerate(self.rows)}
        nM = len(self.rows)
        self.n0 = np.array([self.start[rq] for rq in self.rows], dtype=dt)
        self.mu0_rows = np.array([self.mu0[r] for r, q in self.rows], dtype=dt)
        self.inv_Vc0 = np.array([dt(1) / (self.vol[q] * self.c0) for r, q in self.rows], dtype=dt)
        self.inv_V = np.array([dt(1) / self.vol[q] for r, q in self.rows], dtype=dt)

        # chain affinity x_tx = mu_res + sum(releases) - sum(draws), as a matrix on mu
        self.A_tx = np.zeros((nM, nch), dtype=dt)
        sat_idx, sat_K = [], []
        for i, c in enumerate(self.chains):
            cell = self.ch_cell[i]
            for r, v in ch[c]["releases"].items():
                self.A_tx[self.row_i[(r, cell)], i] += dt(v)
            for r, v in ch[c]["draws"].items():
                self.A_tx[self.row_i[(r, cell)], i] -= dt(v)
            sat_idx.append([self.row_i[(r, cell)] for r in ch[c]["saturation_mM"]])
            sat_K.append([dt(K) for K in ch[c]["saturation_mM"].values()])
        self.ch_sat_idx, self.ch_sat_K = self._pad(sat_idx, sat_K)
        self.fd_i = np.array([self.row_i[(fd, self.ch_cell[i])] for i, (fd, fs)
                              in enumerate(self.ch_fates)], dtype=np.int64)
        self.fs_i = np.array([self.row_i[(fs, self.ch_cell[i])] for i, (fd, fs)
                              in enumerate(self.ch_fates)], dtype=np.int64)
        self.rt_fi = np.array([self.row_i[(self.rt_row[i], self.rt_place[i])] for i in range(nr)],
                              dtype=np.int64)
        self.rt_mi = np.array([self.row_i[(self.rt_mono[i], self.rt_place[i])] for i in range(nr)],
                              dtype=np.int64)
        self.ex_fc = np.array([self.row_i[(self.ex_row[i], self.ex_cell[i])] for i in range(ne)],
                              dtype=np.int64)
        self.ex_fo = np.array([self.row_i[(self.ex_row[i], self.ex_node[i])] for i in range(ne)],
                              dtype=np.int64)
        self.A_ex = np.zeros((nM, ne), dtype=dt)
        es_idx, es_K = [], []
        for i in range(ne):
            for r, v in self.ex_coup[i].items():
                self.A_ex[self.row_i[(r, self.ex_cell[i])], i] += dt(v)
            es_idx.append([self.row_i[(r, self.ex_cell[i])] for r in self.ex_sat[i]])
            es_K.append([dt(K) for K in self.ex_sat[i].values()])
        self.ex_sat_idx, self.ex_sat_K = self._pad(es_idx, es_K)

        # the stoichiometry of the rows on v = [r S, Qd, Qs, J_r, J_E] (LAWS.md §1 to §3)
        nflux = 3 * nch + nr + ne
        Sm = np.zeros((nflux, nM), dtype=dt)
        for i, c in enumerate(self.chains):
            cell = self.ch_cell[i]
            for r, v in ch[c]["draws"].items():
                Sm[i, self.row_i[(r, cell)]] -= dt(v)
            for r, v in ch[c]["releases"].items():
                Sm[i, self.row_i[(r, cell)]] += dt(v)
            Sm[nch + i, self.fd_i[i]] += 1
            Sm[2 * nch + i, self.fs_i[i]] += 1
        for i in range(nr):
            Sm[3 * nch + i, self.rt_fi[i]] -= 1
            Sm[3 * nch + i, self.rt_mi[i]] += self.rt_L[i]
        for i in range(ne):
            k = 3 * nch + nr + i
            Sm[k, self.ex_fc[i]] -= 1
            Sm[k, self.ex_fo[i]] += 1
            for r, v in self.ex_coup[i].items():
                Sm[k, self.row_i[(r, self.ex_cell[i])]] += dt(v)
        self.Sm = Sm
        self.Pm = np.zeros((nch, len(self.pools)), dtype=dt)
        for i in range(nch):
            self.Pm[i, self.ch_pool_i[i]] = 1

        # ---- replacements and generations -----------------------------------------------
        self.events = sorted(block["replacements"], key=lambda e: e["time_s"])
        self.templates = block["templates"]
        self.births = {q: [(0.0, 0)] for q in self.places}
        for ev in self.events:
            self.births[ev["slot"]].append((float(ev["time_s"]), int(ev["generation"])))

        # ---- labels -------------------------------------------------------------------------
        lab = block.get("labels")
        self.labelled = list(lab["rows"]) if lab else []
        self.windows = {w: (float(v["from_s"]), float(v["to_s"]))
                        for w, v in block.get("windows", {}).items()}
        self.producers = dict(lab["producers"]) if lab else {}
        self.label_list = []
        if lab:
            if lab["in_force"] != "resyn" or "resyn" not in lab["declared"]:
                raise ValueError("the base label is resyn")
            if dict(lab["initial"]) != {"pool0": 1.0}:
                raise ValueError("initial shares are pool0 1.0")
            self.label_list = list(lab["declared"])
            for c in self.producers:
                cell = ch[c]["cell"]
                for t_b, g in self.births[cell]:
                    self.label_list.append(label_name(cell, g, c))
                    for w in self.producers[c]:
                        self.label_list.append(label_name(cell, g, c, w))
        self.lab_i = {l: i for i, l in enumerate(self.label_list)}
        nlab = len(self.label_list)
        # a labelled row's places: where a route moves it, never a held bath
        self.lrow_places = {f: [q for (r, q) in self.rows if r == f and self.kind[q] != KIND_BATH]
                            for f in self.labelled}
        self.groups = [dict(name="honest", schedules={}, transfer="one_way", node_resyn_label=None)]
        self.groups += [dict(g) for g in label_groups]
        ng = len(self.groups)
        self.transfers = []
        for g in self.groups:
            if g["transfer"] not in self.transfers:
                self.transfers.append(g["transfer"])
        self.transfer_groups = {tr: np.array([gi for gi, g in enumerate(self.groups)
                                              if g["transfer"] == tr], dtype=np.int64)
                                for tr in self.transfers}
        plain = [gi for gi, g in enumerate(self.groups) if g["node_resyn_label"] is None]
        self.plain_resyn = np.array(plain, dtype=np.int64) if plain else None
        self.node_relabel = [(gi, g["node_resyn_label"]) for gi, g in enumerate(self.groups)
                             if g["node_resyn_label"] is not None]
        self.return_groups = [gi for gi, g in enumerate(self.groups)
                              if g["transfer"] == "return_at_resyn"]
        # every labelled row's classes live in one matrix over combined (row, place) columns
        self.lab_cols = [(f, q) for f in self.labelled for q in self.lrow_places[f]]
        npl = len(self.lab_cols)
        self.lab_col_i = {fq: j for j, fq in enumerate(self.lab_cols)}
        Rmap = np.zeros((nr, npl), dtype=dt)
        for i in range(nr):
            if (self.rt_row[i], self.rt_place[i]) in self.lab_col_i:
                Rmap[i, self.lab_col_i[(self.rt_row[i], self.rt_place[i])]] = 1
            elif self.rt_row[i] in self.labelled:
                raise ValueError("a loss route on a labelled row outside its places")
        exs = [i for i in range(ne) if self.ex_row[i] in self.labelled]
        P = np.zeros((len(exs), npl, npl), dtype=dt)      # forward: X_c -> X_o
        Bk = np.zeros((len(exs), npl, npl), dtype=dt)     # backward: X_o -> X_c
        Bo = np.zeros((len(exs), npl, npl), dtype=dt)     # backward's departure only (Pc2)
        ce = []
        for k, i in enumerate(exs):
            c = self.lab_col_i[(self.ex_row[i], self.ex_cell[i])]
            o = self.lab_col_i[(self.ex_row[i], self.ex_node[i])]
            P[k, c, c] -= 1
            P[k, c, o] += 1
            Bk[k, o, o] -= 1
            Bk[k, o, c] += 1
            Bo[k, o, o] -= 1
            ce.append(c)
        rel = []   # (chain, column in [Qd | Qs], label column)
        for i in range(nch):
            for k, fate in enumerate(self.ch_fates[i]):
                if fate in self.labelled:
                    rel.append((i, k * nch + i, self.lab_col_i[(fate, self.ch_cell[i])]))
        nodes = np.array([self.kind[q] == KIND_NODE for f, q in self.lab_cols], dtype=bool)
        self.lab_geo = dict(npl=npl, Rmap=Rmap, exs=np.array(exs, dtype=np.int64), P=P, Bk=Bk,
                            Bo=Bo, ce=np.array(ce, dtype=np.int64), rel=rel, nodes=nodes)

        # ---- the state vector's layout ------------------------------------------------------
        npool = len(self.pools)
        off = 0
        lay = {}

        def take(name, size):
            nonlocal off
            lay[name] = slice(off, off + size)
            off += size

        take("rows", nM)
        take("C", nch * self.m)
        take("H", nch)
        take("F", npool)
        sizes = dict(JI=nch, S=nch, Q=nch, Qd=nch, Qs=nch, D=nr, Ef=ne, Eb=ne)
        for name in COUNTERS:
            take("int_" + name, sizes[name])
            take("gen_" + name, sizes[name])
        for name, size in (("Htx", nch), ("Hrd", nch), ("Hrs", nch), ("Hdeg", nr), ("Hexp", ne)):
            take(name, size)
        if self.labelled:
            take("lab", ng * nlab * self.lab_geo["npl"])
        self.lay = lay
        self.size = off

    def _pad(self, idx_lists, K_lists):
        """Index and constant arrays for a product of c / (K + c); a padding entry has K = 0,
        so its factor c / c is exactly 1."""
        width = max([len(x) for x in idx_lists] + [1])
        idx = np.zeros((len(idx_lists), width), dtype=np.int64)
        K = np.zeros((len(idx_lists), width), dtype=self.dt)
        for i, (ii, kk) in enumerate(zip(idx_lists, K_lists)):
            idx[i, :len(ii)] = ii
            K[i, :len(kk)] = kk
        return idx, K

    # ----------------------------------------------------------------------------------------
    # schedules, rates and segment parameters
    # ----------------------------------------------------------------------------------------
    def generation_at(self, cell, t):
        """The generation living at `cell` at time t (a release in the step leaving t_e is g1's)."""
        g = 0
        for t_b, gen in self.births[cell]:
            if t >= t_b:
                g = gen
        return g

    def derived_label(self, chain, t):
        cell = self.block["chains"][chain]["cell"]
        g = self.generation_at(cell, t)
        for w in self.producers[chain]:
            a, b = self.windows[w]
            if a <= t < b:
                return label_name(cell, g, chain, w)
        return label_name(cell, g, chain)

    def segment(self, t):
        """Rates and label routes in force over the output interval that starts at t."""
        dt = self.dt
        kI, kl, kE = self.ch_kI0.copy(), self.rt_k0.copy(), self.ex_kE0.copy()
        for ev in self.events:
            if t >= float(ev["time_s"]):
                rates = self.templates[ev["template"]]["rates"]
                for i, c in enumerate(self.chains):
                    if self.ch_cell[i] == ev["slot"] and c in rates:
                        kI[i] = dt(rates[c]["value"])
                for i, r in enumerate(self.routes):
                    if self.rt_place[i] == ev["slot"] and r in rates:
                        kl[i] = dt(rates[r]["value"])
                for i, e in enumerate(self.exports):
                    if self.ex_cell[i] == ev["slot"] and e in rates:
                        kE[i] = dt(rates[e]["value"])
        cls = []
        for g in self.groups:
            row = []
            for c in self.chains:
                if c not in self.producers:
                    row.append(-1)
                    continue
                sched = g["schedules"].get(c)
                row.append(self.lab_i[sched(t) if sched is not None else self.derived_label(c, t)])
            cls.append(row)
        rel_ix, Kq = None, None
        if self.labelled:
            gg, cc, qq, src = [], [], [], []
            for gi in range(len(self.groups)):
                for i, col, q in self.lab_geo["rel"]:
                    if cls[gi][i] >= 0:
                        gg.append(gi)
                        cc.append(cls[gi][i])
                        qq.append(q)
                        src.append(col)
            if len(set(zip(gg, cc, qq))) != len(gg):
                raise ValueError("two releases into one class at one place")
            rel_ix = tuple(np.array(a, dtype=np.int64) for a in (gg, cc, qq, src))
            Kq = kl @ self.lab_geo["Rmap"]
        return dict(t=t, kI=kI, kl=kl, kE=kE, cls=cls, rel_ix=rel_ix, Kq=Kq)

    # ----------------------------------------------------------------------------------------
    # the start and the right-hand side
    # ----------------------------------------------------------------------------------------
    def initial_state(self):
        dt = self.dt
        y = np.zeros(self.size, dtype=dt)
        y[self.lay["rows"]] = self.n0
        y[self.lay["H"]] = self.ch_H0
        F = self.pool_M.copy()
        for i in range(len(self.chains)):
            if self.ch_held[i]:
                F[self.ch_pool_i[i]] -= self.ch_H0[i]
        if np.any(F < 0):
            raise ValueError("F(0) = M - H(0) must be >= 0")
        y[self.lay["F"]] = F
        if self.labelled:
            ip = self.lab_i["pool0"]
            X = y[self.lay["lab"]].reshape(len(self.groups), len(self.label_list), self.lab_geo["npl"])
            for j, fq in enumerate(self.lab_cols):
                X[:, ip, j] = self.start[fq]
        return y

    def fluxes(self, Y, par):
        """Every flux and potential for a batch of states Y, shape (B, N)."""
        dt = self.dt
        lay = self.lay
        nch = len(self.chains)
        n = Y[:, lay["rows"]]
        lnc = np.log(n * self.inv_Vc0)              # ln(c / c°)
        mu = self.mu0_rows + lnc                    # mu~ / RT
        conc = n * self.inv_V                       # mM
        C = Y[:, lay["C"]].reshape(-1, nch, self.m)
        H = Y[:, lay["H"]]
        F = Y[:, lay["F"]]
        x_tx = self.ch_mures + mu @ self.A_tx
        cs = conc[:, self.ch_sat_idx]
        sat = np.prod(cs / (self.ch_sat_K + cs), axis=2)
        phi = sat * (-np.expm1(x_tx))
        JI = par["kI"] * self.ch_cT * F[:, self.ch_pool_i]
        J = (self.ch_kappa * phi)[:, :, None] * C
        S = J.sum(axis=2)
        Q = J[:, :, -1]
        Qd = self.ch_p * H / self.ch_tau
        Qs = (dt(1) - self.ch_p) * H / self.ch_tau
        yr = mu[:, self.rt_mi] - self.rt_mures - lnc[:, self.rt_fi] / self.rt_L
        if self.variant == "Pd5":
            ia, ib = self.pd5
            y_rs = yr.copy()
            y_rs[:, ib] = yr[:, ia]
        else:
            y_rs = yr
        fwd = par["kl"] * n[:, self.rt_fi]
        resyn = fwd * np.exp(y_rs)
        Jr = fwd * (-np.expm1(y_rs))
        a = mu @ self.A_ex
        es = conc[:, self.ex_sat_idx]
        phiE = np.prod(es / (self.ex_sat_K + es), axis=2)
        xE = lnc[:, self.ex_fo] - lnc[:, self.ex_fc] + a
        Jf = par["kE"] * n[:, self.ex_fc] * phiE
        Jb = Jf * np.exp(xE)
        JE = Jf * (-np.expm1(xE))
        return dict(n=n, lnc=lnc, mu=mu, C=C, H=H, F=F, x_tx=x_tx, phi=phi, JI=JI, J=J, S=S, Q=Q,
                    Qd=Qd, Qs=Qs, yr=yr, fwd=fwd, resyn=resyn, Jr=Jr, a=a, phiE=phiE, xE=xE,
                    Jf=Jf, Jb=Jb, JE=JE)

    def rhs(self, Y, par):
        """dY/dt for a batch of states Y, shape (B, N)."""
        dt = self.dt
        lay = self.lay
        fx = self.fluxes(Y, par)
        B = Y.shape[0]
        dY = np.empty_like(Y)
        J, JI, S, Q, Qd, Qs = fx["J"], fx["JI"], fx["S"], fx["Q"], fx["Qd"], fx["Qs"]
        dC = np.empty_like(J)
        dC[:, :, 0] = JI - J[:, :, 0]
        dC[:, :, 1:] = J[:, :, :-1] - J[:, :, 1:]
        dY[:, lay["C"]] = dC.reshape(B, -1)
        dY[:, lay["H"]] = Q - Qd - Qs
        ret = np.where(self.ch_held, Qd + Qs, Q)
        dY[:, lay["F"]] = (ret - JI) @ self.Pm
        rS = self.ch_rd * S
        v = np.concatenate([rS, Qd, Qs, fx["Jr"], fx["JE"]], axis=1)
        dY[:, lay["rows"]] = v @ self.Sm
        for name, val in (("JI", JI), ("S", S), ("Q", Q), ("Qd", Qd), ("Qs", Qs), ("D", fx["Jr"]),
                          ("Ef", fx["Jf"]), ("Eb", fx["Jb"])):
            dY[:, lay["int_" + name]] = val
            dY[:, lay["gen_" + name]] = val
        RT = self.RT
        lnc, mu = fx["lnc"], fx["mu"]
        dY[:, lay["Htx"]] = rS * (-fx["x_tx"]) * RT
        dY[:, lay["Hrd"]] = Qd * (-lnc[:, self.fd_i]) * RT
        dY[:, lay["Hrs"]] = Qs * (-lnc[:, self.fs_i]) * RT
        dY[:, lay["Hdeg"]] = fx["Jr"] * (mu[:, self.rt_fi] - self.rt_L * mu[:, self.rt_mi]) * RT
        dY[:, lay["Hexp"]] = fx["JE"] * (-fx["xE"]) * RT
        if self.labelled:
            self._label_rhs(Y, dY, fx, par)
        return dY

    def _label_rhs(self, Y, dY, fx, par):
        dt = self.dt
        B = Y.shape[0]
        nlab = len(self.label_list)
        ng = len(self.groups)
        ir = self.lab_i["resyn"]
        geo = self.lab_geo
        npl = geo["npl"]
        sl = self.lay["lab"]
        X = Y[:, sl].reshape(B, ng, nlab, npl)
        base = np.zeros((npl, npl), dtype=dt)
        base[np.arange(npl), np.arange(npl)] = -par["Kq"]                   # -K_q
        exs = geo["exs"]
        Ts = {}
        for tr in self.transfers:
            T = np.broadcast_to(base, (B, npl, npl))
            if len(exs):
                alpha = par["kE"][exs] * fx["phiE"][:, exs]                  # k_E phi_E
                beta = fx["Jb"][:, exs] / fx["n"][:, self.ex_fo[exs]]       # J- / n_o
                if tr == "one_way":
                    T = T + np.einsum("be,eij->bij", alpha, geo["P"]) \
                          + np.einsum("be,eij->bij", beta, geo["Bk"])
                elif tr == "net_at_cell_shares":                            # plant Pc1
                    net = alpha * (-np.expm1(fx["xE"][:, exs]))             # J_E / n_c
                    T = T + np.einsum("be,eij->bij", net, geo["P"])
                elif tr == "return_at_resyn":                               # plant Pc2
                    T = T + np.einsum("be,eij->bij", alpha, geo["P"]) \
                          + np.einsum("be,eij->bij", beta, geo["Bo"])
                else:
                    raise ValueError(tr)
            Ts[tr] = T
        if len(self.transfers) == 1:
            dX = np.matmul(X, Ts[self.transfers[0]][:, None])
        else:
            dX = np.empty_like(X)
            for tr, gsel in self.transfer_groups.items():
                dX[:, gsel] = np.matmul(X[:, gsel], Ts[tr][:, None])
        resyn_q = fx["resyn"] @ geo["Rmap"]                                 # (B, npl)
        if self.plain_resyn is not None:
            dX[:, self.plain_resyn, ir, :] += resyn_q[:, None, :]
        for gi, lbl in self.node_relabel:                                    # plant Pc4
            nodes = geo["nodes"]
            dX[:, gi, ir, ~nodes] += resyn_q[:, ~nodes]
            dX[:, gi, self.lab_i[lbl], nodes] += resyn_q[:, nodes]
        for gi in self.return_groups:                                        # plant Pc2
            for k, e in enumerate(exs):
                dX[:, gi, ir, geo["ce"][k]] += fx["Jb"][:, e]
        gg, cc, qq, src = par["rel_ix"]
        if len(gg):
            QQ = np.concatenate([fx["Qd"], fx["Qs"]], axis=1)
            dX[:, gg, cc, qq] += QQ[:, src]
        dY[:, sl] = dX.reshape(B, -1)

    # ----------------------------------------------------------------------------------------
    # the replacement (LAWS.md §5)
    # ----------------------------------------------------------------------------------------
    def apply_event(self, y, ev, rec):
        """Apply replacement `ev` to the full state y (1-D) in place; book its records in `rec`."""
        dt = self.dt
        lay = self.lay
        slot = ev["slot"]
        tpl = self.templates[ev["template"]]
        nch = len(self.chains)
        RT = self.RT
        V = self.vol[slot]
        rows = y[lay["rows"]]
        g_out_rows, g_in_rows = dt(0), dt(0)
        for r in self.block["starts"][slot]:
            n_new = dt(tpl["starts_fmol"][r]["fmol"])
            if (r, slot) in self.row_i:
                j = self.row_i[(r, slot)]
                n_pre = rows[j]
                rows[j] = n_new
            else:
                n_pre = self.start[(r, slot)]
                if n_new != n_pre:
                    raise ValueError("an unmoved row must be supplied at its own value")
            rec["removed"][r] = rec["removed"].get(r, dt(0)) + n_pre
            rec["supplied"][r] = rec["supplied"].get(r, dt(0)) + n_new
            if r in self.mu0:   # every row with a potential at the slot is in G (reading 1, item 5)
                g_out_rows += n_pre * (self.mu0[r] + np.log(n_pre / (V * self.c0)) - 1)
                g_in_rows += n_new * (self.mu0[r] + np.log(n_new / (V * self.c0)) - 1)
        g_rem_total = dt(0)
        C = y[lay["C"]].reshape(nch, self.m)
        jj = np.array([dt(j) for j in range(self.m)], dtype=dt)
        nlab = len(self.label_list)
        for i, c in enumerate(self.chains):
            if self.ch_cell[i] != slot:
                continue
            Wi = self.ch_rd[i] * np.sum(jj * C[i])
            Ei = np.sum(C[i])
            Hi = y[lay["H"].start + i]
            g_rem = RT * self.ch_mures[i] * (Wi + dt(self.ch_L[i]) * Hi)
            rec["rem_C"][c] = rec["rem_C"].get(c, dt(0)) + Ei
            rec["rem_W"][c] = rec["rem_W"].get(c, dt(0)) + Wi
            rec["rem_H"][self.rel_ids[i]] = rec["rem_H"].get(self.rel_ids[i], dt(0)) + Hi
            rec["G_rem"][c] = rec["G_rem"].get(c, dt(0)) + g_rem
            g_rem_total += g_rem
            for gi in range(len(self.groups)):       # the emptied hold at the base label (erratum E)
                key = (gi, self.rel_ids[i])
                arr = rec["removed_H"].setdefault(key, np.zeros(nlab, dtype=dt))
                arr[self.lab_i["resyn"]] += Hi
            C[i, :] = 0
            y[lay["H"].start + i] = 0
        for k, p in enumerate(self.pools):
            if self.block["pools"][p]["cell"] == slot:
                y[lay["F"].start + k] = self.pool_M[k]
        rec["G_out"] = rec.get("G_out", dt(0)) + RT * g_out_rows + g_rem_total
        rec["G_in"] = rec.get("G_in", dt(0)) + RT * g_in_rows
        ng = len(self.groups)
        if self.labelled:
            X = y[self.lay["lab"]].reshape(ng, nlab, self.lab_geo["npl"])
            for f in self.labelled:
                if (f, slot) not in self.lab_col_i:
                    continue
                q = self.lab_col_i[(f, slot)]
                for gi in range(ng):
                    arr = rec["removed_lab"].setdefault((gi, f), np.zeros(nlab, dtype=dt))
                    arr += X[gi, :, q]
                X[:, :, q] = 0
                X[:, self.lab_i["resyn"], q] = dt(tpl["starts_fmol"][f]["fmol"])
        totals = {}
        owners = dict(JI=self.ch_cell, S=self.ch_cell, Q=self.ch_cell, Qd=self.ch_cell,
                      Qs=self.ch_cell, D=self.rt_place, Ef=self.ex_cell, Eb=self.ex_cell)
        for name in COUNTERS:
            sl = lay["gen_" + name]
            for k, cell in enumerate(owners[name]):
                if cell == slot:
                    totals[(name, k)] = y[sl.start + k]
                    y[sl.start + k] = 0
        rec["gen_departed"].append(dict(time=float(ev["time_s"]), slot=slot,
                                        generation=int(ev["generation"]) - 1, totals=totals))
        return y

    def new_records(self):
        return dict(removed={}, supplied={}, rem_C={}, rem_W={}, rem_H={}, G_rem={},
                    removed_H={}, removed_lab={}, gen_departed=[])
