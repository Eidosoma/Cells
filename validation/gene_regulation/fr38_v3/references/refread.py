"""FR-38 v3 code-blind references: the published quantities, formed from a solution.

`series` gives every READOUTS.md §2 series of a family (and any extra series a plant needs) as
long-double arrays over the outputs. Survival, route 2, the checks of SPEC.md §9 and route 2's
host form (LAWS.md §9, for sizing plants only) are formed here too.
"""

from __future__ import annotations

from decimal import Decimal, localcontext

import numpy as np

from refmodel import COUNTERS, KIND_NODE

CLOSED_FORM_DIGITS = 50


def stack(sol):
    """Full states at every output, shape (T, N)."""
    return sol["y00"][None, :] + np.array(sol["states"])


def counter_name(world, name, k):
    if name == "JI":
        return f"int_J_I@{world.chains[k]}"
    if name == "S":
        return f"int_S@{world.chains[k]}"
    if name == "Q":
        return f"int_Q@{world.chains[k]}"
    if name == "Qd":
        return f"int_Q@{world.rel_ids[k]}/durable"
    if name == "Qs":
        return f"int_Q@{world.rel_ids[k]}/short_lived"
    if name == "D":
        return f"int_D@{world.routes[k]}"
    if name == "Ef":
        return f"int_E_fwd@{world.exports[k]}"
    if name == "Eb":
        return f"int_E_bwd@{world.exports[k]}"
    raise ValueError(name)


def owner_cell(world, name, k):
    if name in ("JI", "S", "Q", "Qd", "Qs"):
        return world.ch_cell[k]
    if name == "D":
        return world.rt_place[k]
    return world.ex_cell[k]


def series(world, sol, group=0, published_routes=None):
    """Every published series, name -> long-double array over the outputs.

    `published_routes`: the loss routes whose own series are published (family D's `D` leaves
    out the zero-rate route, which `D rate0` publishes).
    """
    dt = world.dt
    lay = world.lay
    Y = stack(sol)
    T = Y.shape[0]
    times = sol["times"]
    out = {}
    rows = Y[:, lay["rows"]]
    for (r, q), j in world.row_i.items():
        out[f"n_{r}@{q}"] = rows[:, j]
    nch = len(world.chains)
    C = Y[:, lay["C"]].reshape(T, nch, world.m)
    H = Y[:, lay["H"]]
    F = Y[:, lay["F"]]
    jj = np.array([dt(j) for j in range(world.m)], dtype=dt)
    for i, c in enumerate(world.chains):
        rid = world.rel_ids[i]
        out[f"H@{rid}"] = H[:, i]
        E = C[:, i, :].sum(axis=1)
        out[f"E@{c}"] = E + H[:, i] if world.ch_held[i] else E
        for j in range(world.m):
            out[f"C@{c}/{j + 1}"] = C[:, i, j]
        out[f"W@{c}"] = world.ch_rd[i] * (C[:, i, :] * jj).sum(axis=1)
    for k, p in enumerate(world.pools):
        out[f"F@{p}"] = F[:, k]
    routes = world.routes if published_routes is None else published_routes
    for name in COUNTERS:
        vals = Y[:, lay["int_" + name]]
        for k in range(vals.shape[1]):
            nm = counter_name(world, name, k)
            if name == "D" and world.routes[k] not in routes:
                continue
            out[nm] = vals[:, k]
    for k, e in enumerate(world.exports):
        out[f"int_E@{e}"] = out[f"int_E_fwd@{e}"] - out[f"int_E_bwd@{e}"]
    # the summed loss of each labelled row at each of its places, routes in declaration order
    Dv = Y[:, lay["int_D"]]
    for f in world.labelled:
        for q in world.lrow_places[f]:
            acc = np.zeros(T, dtype=dt)
            for k, r in enumerate(world.routes):
                if world.rt_row[k] == f and world.rt_place[k] == q:
                    acc = acc + Dv[:, k]
            out[f"int_D_row@{f}@{q}"] = acc
    # heats
    for i, c in enumerate(world.chains):
        out[f"H_tx@{c}"] = Y[:, lay["Htx"]][:, i]
        out[f"H_rel@{world.rel_ids[i]}/durable"] = Y[:, lay["Hrd"]][:, i]
        out[f"H_rel@{world.rel_ids[i]}/short_lived"] = Y[:, lay["Hrs"]][:, i]
    for k, r in enumerate(world.routes):
        if r in routes:
            out[f"H_deg@{r}"] = Y[:, lay["Hdeg"]][:, k]
    for k, e in enumerate(world.exports):
        out[f"H_exp@{e}"] = Y[:, lay["Hexp"]][:, k]
    out["G_minus_G0"] = g_minus_g0(world, sol, Y)
    # labels
    if world.labelled:
        ng, nlab, npl = len(world.groups), len(world.label_list), world.lab_geo["npl"]
        X = Y[:, lay["lab"]].reshape(T, ng, nlab, npl)[:, group]
        for (f, q), col in world.lab_col_i.items():
            for l, li in world.lab_i.items():
                out[f"label_{f}@{q}/{l}"] = X[:, li, col]
    # the replacement's records, generations and removal by label
    if world.events:
        recs = sol["recs"]
        slot = world.events[0]["slot"]
        if any(ev["slot"] != slot for ev in world.events):
            raise ValueError("one replaced slot")
        for r in world.block["starts"][slot]:
            out[f"replaced_removed_{r}@{slot}"] = _rec_series(recs, "removed", r, dt)
            out[f"replaced_supplied_{r}@{slot}"] = _rec_series(recs, "supplied", r, dt)
        for i, c in enumerate(world.chains):
            if world.ch_cell[i] != slot:
                continue
            rid = world.rel_ids[i]
            out[f"rem_C@{c}"] = _rec_series(recs, "rem_C", c, dt)
            out[f"rem_W@{c}"] = _rec_series(recs, "rem_W", c, dt)
            out[f"rem_H@{rid}"] = _rec_series(recs, "rem_H", rid, dt)
            out[f"G_rem@{c}"] = _rec_series(recs, "G_rem", c, dt)
        out["G_out"] = np.array([rc.get("G_out", dt(0)) for rc in recs], dtype=dt)
        out["G_in"] = np.array([rc.get("G_in", dt(0)) for rc in recs], dtype=dt)
        if world.labelled:
            for f in world.labelled:
                if (f, slot) not in world.lab_col_i:
                    continue
                for l, li in world.lab_i.items():
                    out[f"removed_{f}@{slot}/{l}"] = np.array(
                        [rc["removed_lab"][(group, f)][li] if (group, f) in rc["removed_lab"]
                         else dt(0) for rc in recs], dtype=dt)
            for i, c in enumerate(world.chains):
                if world.ch_cell[i] != slot:
                    continue
                rid = world.rel_ids[i]
                for l, li in world.lab_i.items():
                    out[f"removed_H@{rid}/{l}"] = np.array(
                        [rc["removed_H"][(group, rid)][li] if (group, rid) in rc["removed_H"]
                         else dt(0) for rc in recs], dtype=dt)
        out.update(generation_series(world, sol, Y, slot))
    return out


def _rec_series(recs, key, sub, dt):
    return np.array([rc[key].get(sub, dt(0)) for rc in recs], dtype=dt)


def generation_series(world, sol, Y, slot):
    """`<counter>/g<k>` for every counter of the replaced slot's routes (LAWS.md §6; TABLE.md §4)."""
    dt = world.dt
    lay = world.lay
    times = sol["times"]
    recs = sol["recs"]
    lives = []
    b = world.births[slot]
    for i, (t_b, g) in enumerate(b):
        t_d = b[i + 1][0] if i + 1 < len(b) else float("inf")
        lives.append((t_b, t_d, g))
    out = {}
    for name in COUNTERS:
        cur = Y[:, lay["gen_" + name]]
        for k in range(cur.shape[1]):
            if owner_cell(world, name, k) != slot:
                continue
            base = counter_name(world, name, k)
            for t_b, t_d, g in lives:
                vals = []
                for it, t in enumerate(times):
                    if t <= t_b and t_b > 0.0:
                        vals.append(dt(0))                          # before its birth
                    elif t <= t_d:
                        vals.append(cur[it, k])                     # during its life (t_e: pre-event)
                    else:                                           # after its death
                        dep = [d for d in recs[it]["gen_departed"] if d["generation"] == g]
                        vals.append(dep[0]["totals"][(name, k)])
                out[f"{base}/g{g}"] = np.array(vals, dtype=dt)
    for k, e in enumerate(world.exports):
        if world.ex_cell[k] != slot:
            continue
        for t_b, t_d, g in lives:
            out[f"int_E@{e}/g{g}"] = out[f"int_E_fwd@{e}/g{g}"] - out[f"int_E_bwd@{e}/g{g}"]
    return out


def g_terms(world, Y):
    """Per output: each moved row's contribution to G(t) - G(0) over RT, in deviation form."""
    dt = world.dt
    lay = world.lay
    n = Y[:, lay["rows"]]
    n0 = world.n0
    dn = n - n0[None, :]
    lnc = np.log(n * world.inv_Vc0)
    rows = dn * (world.mu0_rows + lnc - dt(1)) + n0 * np.log1p(dn / n0)
    return rows


def g_minus_g0(world, sol, Y):
    """G(t) - G(0) (LAWS.md §7), each term formed as a deviation from the start."""
    dt = world.dt
    lay = world.lay
    T = Y.shape[0]
    rows = g_terms(world, Y).sum(axis=1)
    nch = len(world.chains)
    C = Y[:, lay["C"]].reshape(T, nch, world.m)
    H = Y[:, lay["H"]]
    jj = np.array([dt(j) for j in range(world.m)], dtype=dt)
    held = np.zeros(T, dtype=dt)
    for i in range(nch):
        W = world.ch_rd[i] * (C[:, i, :] * jj).sum(axis=1)
        held = held + world.ch_mures[i] * (W + dt(world.ch_L[i]) * (H[:, i] - world.ch_H0[i]))
    return world.RT * (rows + held)


def to_decimal(x):
    """Exact Decimal of a long double (as a sum of two doubles)."""
    hi = float(x)
    lo = float(x - type(x)(hi))
    return Decimal(hi) + Decimal(lo)


# ---------------------------------------------------------------------------------------------
# route 2's host form (LAWS.md §9), on a world's own counters; used to size plants only
# ---------------------------------------------------------------------------------------------
def _expm_aug(M, dt):
    """exp of a small matrix by scaling and squaring with a Taylor series, in dtype."""
    n = M.shape[0]
    norm = float(np.max(np.sum(np.abs(M), axis=1)))
    s = 0
    while norm > 0.5:
        norm /= 2
        s += 1
    A = M / dt(2 ** s)
    E = np.eye(n, dtype=dt)
    term = np.eye(n, dtype=dt)
    for k in range(1, 40):
        term = term @ A / dt(k)
        E = E + term
        if float(np.max(np.abs(term))) < 1e-40:
            break
    for _ in range(s):
        E = E @ E
    return E


def route2_form(world, ser, cohort, every=1, beta_zero=False, K_override=None):
    """Route 2's form for `cohort` on the outputs of index 0, every, 2 every, ...

    ser: the honest series (n_<row>@<place>, the one-way export counters, the generation's own
    release counter). Returns {ts: {place: value, "total": value}}.
    """
    dt = world.dt
    times = ser["_times"]
    idx = list(range(0, len(times), every))
    grid = [times[i] for i in idx]
    f = cohort["row"]
    places = cohort["places"]
    npl = len(places)
    chain = cohort["chain"]
    ci = world.chains.index(chain)
    cell = world.ch_cell[ci]
    rid = world.rel_ids[ci]
    fate = "durable" if cohort["fate"] == "durable" else "short_lived"
    gen = int(cohort["generation"])
    if world.events:
        A = ser[f"int_Q@{rid}/{fate}/g{gen}"] if f"int_Q@{rid}/{fate}/g{gen}" in ser else \
            ser[f"int_Q@{rid}/{fate}"]
    else:
        A = ser[f"int_Q@{rid}/{fate}"]
    t1, t2 = world.windows[cohort["window"]]
    events = {float(ev["time_s"]): ev for ev in world.events}
    x = np.zeros(npl, dtype=dt)
    started = False
    res = {}
    for a in range(len(idx) - 1):
        i0, i1 = idx[a], idx[a + 1]
        ta, tb = times[i0], times[i1]
        if ta >= t1 and not started:
            started = True
            x = np.zeros(npl, dtype=dt)
        if started and ta in events and events[ta]["slot"] in places:
            x[places.index(events[ta]["slot"])] = 0              # members removed after the readout
        h = dt(tb) - dt(ta)
        par = world.segment(ta)
        K = np.zeros((npl, npl), dtype=dt)
        for k, r in enumerate(world.routes):
            if world.rt_row[k] == f and world.rt_place[k] in places:
                q = places.index(world.rt_place[k])
                K[q, q] -= par["kl"][k] if K_override is None else dt(K_override.get(r, par["kl"][k]))

        def trap(q):
            na = ser[f"n_{f}@{q}"][i0]
            if ta in events and events[ta]["slot"] == q:
                # on the interval leaving t_e the replaced cell starts at its supplied amount
                na = dt(world.templates[events[ta]["template"]]["starts_fmol"][f]["fmol"])
            nb = ser[f"n_{f}@{q}"][i1]
            return (na + nb) * h / dt(2)

        for e_i, e in enumerate(world.exports):
            if world.ex_row[e_i] != f or world.ex_cell[e_i] not in places:
                continue
            c, o = places.index(world.ex_cell[e_i]), places.index(world.ex_node[e_i])
            dEf = ser[f"int_E_fwd@{e}"][i1] - ser[f"int_E_fwd@{e}"][i0]
            dEb = ser[f"int_E_bwd@{e}"][i1] - ser[f"int_E_bwd@{e}"][i0]
            alpha = dEf / trap(world.ex_cell[e_i])
            beta = dt(0) if beta_zero else dEb / trap(world.ex_node[e_i])
            K[c, c] -= alpha
            K[o, c] += alpha
            K[o, o] -= beta
            K[c, o] += beta
        inside = ta >= t1 and tb <= t2
        u = (A[i1] - A[i0]) / h if inside else dt(0)
        M = np.zeros((npl + 1, npl + 1), dtype=dt)
        M[:npl, :npl] = K * h
        M[places.index(cell), npl] = u * h
        E = _expm_aug(M, dt)
        if started:
            x = E[:npl, :npl] @ x + E[:npl, npl]
        if started and tb >= t2:
            res[tb] = {q: x[j] for j, q in enumerate(places)}
            res[tb]["total"] = x.sum()
    return res


def route2_structural_zero(world, ser, cohort):
    """True where every increment of the generation's own release counter over w is exactly 0."""
    dt = world.dt
    ci = world.chains.index(cohort["chain"])
    rid = world.rel_ids[ci]
    fate = "durable" if cohort["fate"] == "durable" else "short_lived"
    key = f"int_Q@{rid}/{fate}/g{cohort['generation']}"
    A = ser[key] if key in ser else ser[f"int_Q@{rid}/{fate}"]
    t1, t2 = world.windows[cohort["window"]]
    times = ser["_times"]
    return all(A[i + 1] - A[i] == 0 for i in range(len(times) - 1) if times[i] >= t1 and times[i + 1] <= t2)


# ---------------------------------------------------------------------------------------------
# SPEC.md §9's checks, on the primary solution
# ---------------------------------------------------------------------------------------------
def checks(world, sol, ser, family, observer_max):
    dt = world.dt
    lay = world.lay
    Y = stack(sol)
    T = Y.shape[0]
    times = sol["times"]
    recs = sol["recs"]
    out = {}
    ev = world.events[0] if world.events else None
    t_e = float(ev["time_s"]) if ev else None

    def mx(a):
        return max(float(np.max(np.abs(np.asarray(a, dtype=dt)))), 0.0)

    # membership_sum, relative to the row
    if world.labelled:
        worst = 0.0
        for (f, q) in world.lab_col_i:
            tot = sum(ser[f"label_{f}@{q}/{l}"] for l in world.label_list)
            worst = max(worst, float(np.max(np.abs(tot - ser[f"n_{f}@{q}"]) / ser[f"n_{f}@{q}"])))
        out["membership_sum"] = worst
    # hold_identity: H(0) + int_Q@chain = H + sum_f int_Q@rel/f + rem_H
    worst = 0.0
    for i, c in enumerate(world.chains):
        rid = world.rel_ids[i]
        rem = ser.get(f"rem_H@{rid}", np.zeros(T, dtype=dt))
        res = world.ch_H0[i] + ser[f"int_Q@{c}"] - ser[f"H@{rid}"] - ser[f"int_Q@{rid}/durable"] \
            - ser[f"int_Q@{rid}/short_lived"] - rem
        worst = max(worst, mx(res))
    out["hold_identity"] = worst
    # per_producer_identity, per producer and generation (CRITERIA.md §3.4's form)
    worst = 0.0
    for i, c in enumerate(world.chains):
        rid = world.rel_ids[i]
        cell = world.ch_cell[i]
        fates = world.ch_fates[i]
        loss_routes = [k for k, r in enumerate(world.routes) if world.rt_row[k] in fates
                       and world.rt_place[k] == cell]
        exps = [k for k, e in enumerate(world.exports) if world.ex_chain[k] == c]
        lives = [(0.0, float("inf"), 0)]
        if world.events and any(e["slot"] == cell for e in world.events):
            b = world.births[cell]
            lives = [(t_b, b[j + 1][0] if j + 1 < len(b) else float("inf"), g) for j, (t_b, g) in enumerate(b)]
        for t_b, t_d, g in lives:
            gs = f"/g{g}" if len(lives) > 1 else ""
            for it, t in enumerate(times):
                if t < t_b or (t_b > 0 and t <= t_b):
                    continue
                if t <= t_d:
                    t_end_i, H_end = it, ser[f"H@{rid}"][it]
                else:
                    t_end_i = times.index(t_d)
                    H_end = ser[f"rem_H@{rid}"][it]
                Hb = world.ch_H0[i] if t_b == 0.0 else dt(0)
                A = ser[f"int_Q@{c}{gs}"][it]
                rhs = H_end
                for k, fate in enumerate(fates):
                    n_end = ser[f"n_{fate}@{cell}"][t_end_i]
                    if t_b == 0.0:
                        n_b = world.start[(fate, cell)]
                    else:
                        n_b = world.dt(world.templates[world.events[0]["template"]]["starts_fmol"][fate]["fmol"])
                    rhs = rhs + (n_end - n_b)
                for k in loss_routes:
                    rhs = rhs + ser[f"int_D@{world.routes[k]}{gs}"][it]
                for k in exps:
                    e = world.exports[k]
                    rhs = rhs + ser[f"int_E_fwd@{e}{gs}"][it] - ser[f"int_E_bwd@{e}{gs}"][it]
                worst = max(worst, abs(float(Hb + A - rhs)))
    out["per_producer_identity"] = worst
    # fate_row_identity, each fate row at each cell
    worst = 0.0
    for i, c in enumerate(world.chains):
        rid = world.rel_ids[i]
        cell = world.ch_cell[i]
        for k, fate in enumerate(world.ch_fates[i]):
            fname = "durable" if k == 0 else "short_lived"
            res = ser[f"n_{fate}@{cell}"] - world.start[(fate, cell)] - ser[f"int_Q@{rid}/{fname}"] \
                + ser[f"int_D_row@{fate}@{cell}"]
            for e_i, e in enumerate(world.exports):
                if world.ex_row[e_i] == fate and world.ex_cell[e_i] == cell:
                    res = res + ser[f"int_E@{e}"]
            if world.events and world.events[0]["slot"] == cell:
                res = res - (ser[f"replaced_supplied_{fate}@{cell}"] - ser[f"replaced_removed_{fate}@{cell}"])
            worst = max(worst, mx(res))
    out["fate_row_identity"] = worst
    # node_identity
    if world.exports:
        worst = 0.0
        nodes = sorted({world.ex_node[k] for k in range(len(world.exports))})
        for o in nodes:
            f = world.ex_row[[k for k in range(len(world.exports)) if world.ex_node[k] == o][0]]
            res = ser[f"n_{f}@{o}"] - world.start[(f, o)]
            for e_i, e in enumerate(world.exports):
                if world.ex_node[e_i] == o:
                    res = res - (ser[f"int_E_fwd@{e}"] - ser[f"int_E_bwd@{e}"])
            for k, r in enumerate(world.routes):
                if world.rt_place[k] == o and world.rt_row[k] == f:
                    res = res + ser[f"int_D@{r}"]
            worst = max(worst, mx(res))
        out["node_identity"] = worst
    # machines and residues
    worst_m, worst_r = 0.0, 0.0
    for k, p in enumerate(world.pools):
        Etot = sum(ser[f"E@{c}"] for i, c in enumerate(world.chains) if world.ch_pool_i[i] == k)
        worst_m = max(worst_m, mx(ser[f"F@{p}"] + Etot - world.pool_M[k]))
    for i, c in enumerate(world.chains):
        remW = ser.get(f"rem_W@{c}", np.zeros(T, dtype=dt))
        res = world.ch_rd[i] * ser[f"int_S@{c}"] - ser[f"W@{c}"] - dt(world.ch_L[i]) * ser[f"int_Q@{c}"] - remW
        worst_r = max(worst_r, mx(res))
    out["machines_identity"] = worst_m
    out["residues_identity"] = worst_r
    # moieties: totals over every row at every place, the transit and the holds
    moieties = sorted({m for s in world.species.values() for m in s.get("moieties", {})})
    worst = 0.0
    n = Y[:, lay["rows"]]
    dn = n - world.n0[None, :]
    nchn = len(world.chains)
    Cst = Y[:, lay["C"]].reshape(T, nchn, world.m)
    jj = np.array([dt(j) for j in range(world.m)], dtype=dt)
    for mo in moieties:
        tot = np.zeros(T, dtype=dt)
        for (r, q), j in world.row_i.items():
            w = world.species[r].get("moieties", {}).get(mo, 0)
            if w:
                tot = tot + dt(w) * dn[:, j]
        for i, c in enumerate(world.chains):
            prod = world.ch_product[i]
            wres = dt(world.species[prod].get("moieties", {}).get(mo, 0)) / dt(world.ch_L[i])
            W = world.ch_rd[i] * (Cst[:, i, :] * jj).sum(axis=1)
            Hh = Y[:, lay["H"]][:, i]
            tot = tot + wres * (W + dt(world.ch_L[i]) * (Hh - world.ch_H0[i]))
        if world.events:
            slot = world.events[0]["slot"]
            # the event's change: rows supplied less removed (an unmoved row is supplied at its
            # own value), less the transit and hold removed
            ch_ev = np.zeros(T, dtype=dt)
            for r in world.block["starts"][slot]:
                w = world.species[r].get("moieties", {}).get(mo, 0)
                if w and (r, slot) in world.row_i:
                    ch_ev = ch_ev + dt(w) * (ser[f"replaced_supplied_{r}@{slot}"] - ser[f"replaced_removed_{r}@{slot}"])
            for i, c in enumerate(world.chains):
                if world.ch_cell[i] != slot:
                    continue
                prod = world.ch_product[i]
                wres = dt(world.species[prod].get("moieties", {}).get(mo, 0)) / dt(world.ch_L[i])
                ch_ev = ch_ev - wres * (ser[f"rem_W@{c}"] + dt(world.ch_L[i]) * ser[f"rem_H@{world.rel_ids[i]}"])
            tot = tot - ch_ev
        worst = max(worst, mx(tot))
    out["moieties_identity"] = worst
    # removal records by label against the removed amounts
    if world.events and world.labelled:
        slot = world.events[0]["slot"]
        worst = 0.0
        for f in world.labelled:
            if (f, slot) in world.lab_col_i:
                tot = sum(ser[f"removed_{f}@{slot}/{l}"] for l in world.label_list)
                worst = max(worst, mx(tot - ser[f"replaced_removed_{f}@{slot}"]))
        for i, c in enumerate(world.chains):
            if world.ch_cell[i] == slot:
                rid = world.rel_ids[i]
                tot = sum(ser[f"removed_H@{rid}/{l}"] for l in world.label_list)
                worst = max(worst, mx(tot - ser[f"rem_H@{rid}"]))
        out["removal_records_sum"] = worst
    # G's identity, across the event in family A
    heats = [v for k, v in ser.items() if k.startswith(("H_tx@", "H_rel@", "H_deg@", "H_exp@"))]
    res = ser["G_minus_G0"] + sum(heats)
    if world.events:
        res = res + ser["G_out"] - ser["G_in"]
    out["G_identity"] = mx(res)
    # closed forms, in 50-digit decimal
    if family in ("A", "D") and world.labelled:
        out["closed_form_pool0_R_s"] = closed_form_pool0(world, ser, "R_s", times)
    if family == "D":
        out["closed_form_pool0_R"] = closed_form_pool0(world, ser, "R", times)
        out["closed_form_window_R"] = closed_form_window(world, ser, times)
    if world.exports:
        out["largest_x_E"] = {e: observer_max["xE"][k] for k, e in enumerate(world.exports)}
    out["largest_y"] = {r: observer_max["y"][k] for k, r in enumerate(world.routes)}
    return out


def closed_form_pool0(world, ser, f, times):
    """max |pool0 class of f - P(0) e^(-K t)| at each place, 0 at a replaced cell after t_e."""
    worst = Decimal(0)
    with localcontext() as ctx:
        ctx.prec = CLOSED_FORM_DIGITS
        for q in world.lrow_places[f]:
            P0 = to_decimal(world.start[(f, q)])
            K = sum((to_decimal(world.rt_k0[k]) for k in range(len(world.routes))
                     if world.rt_row[k] == f and world.rt_place[k] == q), Decimal(0))
            exported = any(world.ex_row[e] == f for e in range(len(world.exports)))
            if exported:
                raise ValueError("the pool0 closed form holds for a row no export moves")
            t_e = None
            for ev in world.events:
                if ev["slot"] == q:
                    t_e = float(ev["time_s"])
            vals = ser[f"label_{f}@{q}/pool0"]
            for it, t in enumerate(times):
                exact = Decimal(0) if (t_e is not None and t > t_e) else P0 * (-K * Decimal(t)).exp()
                worst = max(worst, abs(to_decimal(vals[it]) - exact))
    return float(worst)


def closed_form_window(world, ser, times):
    """max over t >= t2 of |window class of R - C(t2) e^(-K (t - t2))| (family D)."""
    worst = Decimal(0)
    with localcontext() as ctx:
        ctx.prec = CLOSED_FORM_DIGITS
        for c in world.producers:
            for w in world.producers[c]:
                t1, t2 = world.windows[w]
                cell = world.block["chains"][c]["cell"]
                lbl = f"{cell}-g0-{c}-{w}"
                K = sum((to_decimal(world.rt_k0[k]) for k in range(len(world.routes))
                         if world.rt_row[k] == "R" and world.rt_place[k] == cell), Decimal(0))
                vals = ser[f"label_R@{cell}/{lbl}"]
                i2 = times.index(t2)
                C2 = to_decimal(vals[i2])
                for it in range(i2, len(times)):
                    exact = C2 * (-K * (Decimal(times[it]) - Decimal(t2))).exp()
                    worst = max(worst, abs(to_decimal(vals[it]) - exact))
    return float(worst)


class Observer:
    """The largest x_E and y on the primary solve's macro-step grid and outputs (LAWS.md §10)."""

    def __init__(self, world):
        self.world = world
        self.xE = [-np.inf] * len(world.exports)
        self.y = [-np.inf] * len(world.routes)

    def __call__(self, y, par):
        fx = self.world.fluxes(y[None, :], par)
        for k in range(len(self.xE)):
            self.xE[k] = max(self.xE[k], float(fx["xE"][0, k]))
        for k in range(len(self.y)):
            self.y[k] = max(self.y[k], float(fx["yr"][0, k]))

    def result(self):
        return dict(xE=self.xE, y=self.y)
