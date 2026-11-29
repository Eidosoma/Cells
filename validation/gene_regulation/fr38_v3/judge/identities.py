"""C4, the engine-only identities (CRITERIA.md section 3.4; RULES.md section 10), on one entry's series.

Each identity is formed at every output of the entry, with S the entry's steps. The values at t = 0 are read
from the entry's own row at t = 0; where the entry has no such row (a restart's part 2), the identities that
need it are held (Q16).
"""

import numpy as np

from criteria import EPS, c4_bound, left_sum, membership_bound


def _a(series, name):
    return np.asarray(series[name], dtype=np.float64)


def _row0(entry_t):
    return len(entry_t) > 0 and entry_t[0] == 0.0


class Result:
    def __init__(self, name, verdict_counts=True):
        self.name = name
        self.counts = verdict_counts
        self.rows = []          # (output index, residual, bound, ok)
        self.held = None
        self.reported = []      # (output index, residual, reported bound, inside)

    @property
    def ok(self):
        return all(r[3] for r in self.rows)

    def add(self, i, residual, bound):
        self.rows.append((i, float(residual), float(bound), abs(float(residual)) <= float(bound)))

    def worst(self):
        if not self.rows:
            return None
        return max(self.rows, key=lambda r: (abs(r[1]) / r[2]) if r[2] > 0 else (abs(r[1]) * np.inf if r[1] else 0))


def identities(fam, run, series, t, steps, consts, labelled=True, published=None):
    """Every C4 identity of an entry. `series` maps names to arrays as long as `t`; `consts` holds the engine
    constants in use (kappa_I, kappa_M, kappa_M_expected, FLOOR). Returns a list of Result."""
    out = []
    n_t = len(t)
    floor, ki, km = consts["FLOOR_fmol"], consts["kappa_I"], consts["kappa_M"]
    km_exp = consts["kappa_M_expected"]
    have0 = _row0(t)
    routes = fam.routes(run)
    pub = published if published is not None else fam.published(run)

    # Membership sums, at every published place of every labelled row
    if labelled:
        n_l = len(fam.labels)
        for row in fam.labelled_rows:
            for q in fam.label_places(row, run):
                res = Result(f"membership_sum {row}@{q}")
                n = _a(series, f"n_{row}@{q}")
                labs = [_a(series, f"label_{row}@{q}/{lab}") for lab in fam.labels]
                for i in range(n_t):
                    s = left_sum(lab[i] for lab in labs)
                    r = s - n[i]
                    res.add(i, r, membership_bound(km, n_l, n[i]))
                    rb = (km_exp + n_l + 1) * EPS * abs(n[i])
                    res.reported.append((i, float(r), float(rb), bool(abs(r) <= rb)))
                out.append(res)
        # Removal records' sums (a family with an event)
        for cell in fam.event_at:
            for row in fam.labelled_rows:
                res = Result(f"removal_records_sum {row}@{cell}")
                tot = _a(series, f"replaced_removed_{row}@{cell}")
                labs = [_a(series, f"removed_{row}@{cell}/{lab}") for lab in fam.labels]
                for i in range(n_t):
                    r = left_sum(lab[i] for lab in labs) - tot[i]
                    res.add(i, r, membership_bound(km, n_l, tot[i]))
                out.append(res)
            for ch in fam.chain_at(cell):
                rel = fam.release_of[ch]
                res = Result(f"removal_records_sum H@{rel}")
                tot = _a(series, f"rem_H@{rel}")
                labs = [_a(series, f"removed_H@{rel}/{lab}") for lab in fam.labels]
                for i in range(n_t):
                    r = left_sum(lab[i] for lab in labs) - tot[i]
                    res.add(i, r, membership_bound(km, n_l, tot[i]))
                out.append(res)

    def bound(terms):
        return c4_bound(floor, ki, steps, terms)

    def held(name):
        r = Result(name)
        r.held = "Q16: the entry has no row at t = 0"
        out.append(r)

    # The hold, per release
    for ch, v in fam.chains.items():
        rel = v["release"]["id"]
        name = f"hold {rel}"
        if not have0:
            held(name)
            continue
        res = Result(name)
        H = _a(series, f"H@{rel}")
        A = _a(series, f"int_Q@{ch}")
        Qd = _a(series, f"int_Q@{rel}/durable")
        Qs = _a(series, f"int_Q@{rel}/short_lived")
        rem = _a(series, f"rem_H@{rel}") if f"rem_H@{rel}" in pub else np.zeros(n_t)
        for i in range(n_t):
            r = (H[0] + A[i]) - (H[i] + Qd[i] + Qs[i] + rem[i])
            res.add(i, r, bound([H[0], A[i], H[i], Qd[i], Qs[i], rem[i]]))
        out.append(res)

    # Each fate row at its cell
    for ch, v in fam.chains.items():
        rel, cell = v["release"]["id"], v["cell"]
        for fate, row in v["release"]["fates"].items():
            name = f"fate_row {row}@{cell}"
            if not have0:
                held(name)
                continue
            res = Result(name)
            n = _a(series, f"n_{row}@{cell}")
            Q = _a(series, f"int_Q@{rel}/{fate}")
            D = _a(series, f"int_D_row@{row}@{cell}")
            nets = []
            for eid, e in fam.exports.items():
                if e["row"] == row and e["cell"] == cell:
                    nets.append(_a(series, f"int_E_fwd@{eid}") - _a(series, f"int_E_bwd@{eid}"))
            ev = cell in fam.event_at
            sup = _a(series, f"replaced_supplied_{row}@{cell}") if ev else np.zeros(n_t)
            rmv = _a(series, f"replaced_removed_{row}@{cell}") if ev else np.zeros(n_t)
            for i in range(n_t):
                e_sum = 0.0
                for m, x in enumerate(nets):
                    e_sum = x[i] if m == 0 else e_sum + x[i]
                rhs = n[0] + Q[i] - D[i] - e_sum + (sup[i] - rmv[i])
                r = n[i] - rhs
                res.add(i, r, bound([n[i], n[0], Q[i], D[i], sup[i], rmv[i]] + [x[i] for x in nets]))
            out.append(res)

    # The node
    for o in fam.nodes:
        for row in sorted({e["row"] for e in fam.exports.values() if e["node"] == o}):
            name = f"node {row}@{o}"
            if not have0:
                held(name)
                continue
            res = Result(name)
            n = _a(series, f"n_{row}@{o}")
            parts = [(_a(series, f"int_E_fwd@{eid}"), _a(series, f"int_E_bwd@{eid}"))
                     for eid, e in fam.exports.items() if e["node"] == o and e["row"] == row]
            losses = [_a(series, f"int_D@{rid}") for rid, r in routes.items() if r["place"] == o and r["row"] == row]
            for i in range(n_t):
                acc = n[0]
                terms = [n[i], n[0]]
                for f, b in parts:
                    acc = acc + (f[i] - b[i])
                    terms += [f[i], b[i]]
                for d in losses:
                    acc = acc - d[i]
                    terms.append(d[i])
                res.add(i, n[i] - acc, bound(terms))
            out.append(res)

    # The export's parts: an exporter self-check, recorded only (R09)
    for eid in fam.exports:
        res = Result(f"export_parts {eid}", verdict_counts=False)
        net = _a(series, f"int_E@{eid}")
        f, b = _a(series, f"int_E_fwd@{eid}"), _a(series, f"int_E_bwd@{eid}")
        for i in range(n_t):
            res.add(i, net[i] - (f[i] - b[i]), bound([net[i], f[i], b[i]]))
        out.append(res)

    # The summed loss, at every published int_D_row
    for row, q in fam.int_D_rows():
        res = Result(f"summed_loss {row}@{q}")
        tot = _a(series, f"int_D_row@{row}@{q}")
        parts = [_a(series, f"int_D@{rid}") for rid, r in routes.items() if r["row"] == row and r["place"] == q]
        for i in range(n_t):
            s = left_sum(p[i] for p in parts) if parts else 0.0
            res.add(i, tot[i] - s, bound([tot[i]] + [p[i] for p in parts]))
        out.append(res)

    # Per producer and generation
    for ch, v in fam.chains.items():
        rel, cell = v["release"]["id"], v["cell"]
        fates = list(v["release"]["fates"].items())
        exps = [eid for eid, e in fam.exports.items() if e["chain"] == ch]
        replaced = cell in fam.event_at
        for k, birth, death in fam.gens[cell]:
            name = f"per_producer {ch}/g{k}"
            if not have0:
                held(name)
                continue
            sfx = f"/g{k}" if replaced else ""
            res = Result(name)
            H = _a(series, f"H@{rel}")
            A = _a(series, f"int_Q@{ch}{sfx}")
            D = {fate: [_a(series, f"int_D@{rid}{sfx}") for rid, r in routes.items()
                        if r["row"] == row and r["place"] == cell] for fate, row in fates}
            E = [(_a(series, f"int_E_fwd@{eid}{sfx}"), _a(series, f"int_E_bwd@{eid}{sfx}")) for eid in exps]
            nrow = {fate: _a(series, f"n_{row}@{cell}") for fate, row in fates}
            rem = _a(series, f"rem_H@{rel}") if replaced else None
            sup = {fate: _a(series, f"replaced_supplied_{row}@{cell}") for fate, row in fates} if replaced else None
            ie = fam.index_of.get(death) if death != float("inf") else None
            for i in range(n_t):
                ti = t[i]
                if ti < birth or (k > 0 and ti <= birth):
                    continue
                dead = death != float("inf") and ti > death
                Hb = H[0] if k == 0 else 0.0
                Hend = rem[i] if dead else H[i]
                terms = [Hb, A[i], Hend]
                rhs = Hend
                for fate, row in fates:
                    nb = nrow[fate][0] if k == 0 else sup[fate][i]
                    if dead:
                        if ie is None or ie >= n_t:
                            raise ValueError("t_e is not an output of this entry")
                        ne = nrow[fate][ie]
                    else:
                        ne = nrow[fate][i]
                    dsum = left_sum(d[i] for d in D[fate]) if D[fate] else 0.0
                    rhs = rhs + (ne - nb) + dsum
                    terms += [ne, nb, dsum]
                for f, b in E:
                    rhs = rhs + (f[i] - b[i])
                    terms += [f[i], b[i]]
                res.add(i, (Hb + A[i]) - rhs, bound(terms))
            out.append(res)

    # The machines, per pool
    for pool, pv in fam.pools.items():
        res = Result(f"machines {pool}")
        F = _a(series, f"F@{pool}")
        Es = [_a(series, f"E@{ch}") for ch, v in fam.chains.items() if v["pool"] == pool]
        M = pv["machines_copies"] * fam.copy_fmol
        for i in range(n_t):
            acc = F[i]
            for e in Es:
                acc = acc + e[i]
            res.add(i, acc - M, bound([F[i], M] + [e[i] for e in Es]))
        out.append(res)

    # The residues, per chain
    for ch, v in fam.chains.items():
        res = Result(f"residues {ch}")
        L, m = v["residues"], v["stages"]
        r_st = L // m
        S = _a(series, f"int_S@{ch}")
        W = _a(series, f"W@{ch}")
        Q = _a(series, f"int_Q@{ch}")
        remw = _a(series, f"rem_W@{ch}") if f"rem_W@{ch}" in pub else np.zeros(n_t)
        for i in range(n_t):
            lhs = r_st * S[i]
            rhs = W[i] + L * Q[i] + remw[i]
            res.add(i, lhs - rhs, bound([lhs, W[i], L * Q[i], remw[i]]))
        out.append(res)

    # The moieties
    species = fam.block["species"]
    moieties = sorted({m for s in species.values() for m in s.get("moieties", {})})
    for mo in moieties:
        name = f"moieties {mo}"
        if not have0:
            held(name)
            continue
        res = Result(name)
        terms_rows = []
        for q in fam.places:
            for row in fam.rows_at[q]:
                w = species[row].get("moieties", {}).get(mo, 0)
                if w:
                    terms_rows.append((w, _a(series, f"n_{row}@{q}")))
        terms_res = []
        for ch, v in fam.chains.items():
            prod = species[v["product"]]
            wres = prod.get("moieties", {}).get(mo, 0) / v["residues"]
            if wres:
                terms_res.append((wres, v["residues"], _a(series, f"W@{ch}"), _a(series, f"H@{v['release']['id']}"),
                                  ch, v["release"]["id"], v["cell"]))
        ev_terms = []
        for cell in fam.event_at:
            for row in fam.rows_at[cell]:
                w = species[row].get("moieties", {}).get(mo, 0)
                if w:
                    ev_terms.append(("row", w, _a(series, f"replaced_supplied_{row}@{cell}"),
                                     _a(series, f"replaced_removed_{row}@{cell}")))
            for ch in fam.chain_at(cell):
                v = fam.chains[ch]
                prod = species[v["product"]]
                wres = prod.get("moieties", {}).get(mo, 0) / v["residues"]
                if wres:
                    ev_terms.append(("res", wres, v["residues"], _a(series, f"rem_W@{ch}"),
                                     _a(series, f"rem_H@{fam.release_of[ch]}")))

        def total(i):
            acc, terms = 0.0, []
            for w, n in terms_rows:
                acc += w * n[i]
                terms.append(w * n[i])
            for wres, L, W, H, *_ in terms_res:
                x = wres * (W[i] + L * H[i])
                acc += x
                terms.append(x)
            return acc, terms

        T0, terms0 = total(0)
        for i in range(n_t):
            Ti, termsi = total(i)
            ev, termse = 0.0, []
            for e in ev_terms:
                if e[0] == "row":
                    x = e[1] * (e[2][i] - e[3][i])
                    ev += x
                    termse += [e[1] * e[2][i], e[1] * e[3][i]]
                else:
                    x = e[1] * (e[3][i] + e[2] * e[4][i])
                    ev -= x
                    termse.append(x)
            res.add(i, (Ti - T0) - ev, bound(termsi + terms0 + termse))
        out.append(res)
    return out
