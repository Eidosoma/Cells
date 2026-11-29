"""C1 to C4, survival, route 2's host form and E1 to E4 (CRITERIA.md section 3; LAWS.md section 9).

Every function here works on binary64 arrays read from a table or a reference; none reads a file.
"""

import math

import numpy as np
from scipy.linalg import expm

EPS = 2.0 ** -52


# ---------------------------------------------------------------------- bit for bit
def bits(x):
    return np.asarray(x, dtype=np.float64).view(np.uint64)


def bit_equal(a, b):
    """Elementwise bit-for-bit equality of two binary64 arrays (+0.0 and -0.0 differ)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return np.zeros(max(a.size, b.size), dtype=bool)
    return bits(a) == bits(b)


def json_bit_equal(a, b):
    """Bit-for-bit equality of two JSON values: reals by encoding, integers by value and type, strings,
    booleans and null exactly, objects with the same keys, lists with the same length, leaf by leaf."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return bits(a) == bits(b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(json_bit_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(json_bit_equal(x, y) for x, y in zip(a, b))
    return a == b


def json_differences(a, b, path=""):
    """The paths where two JSON values are not bit equal (for flags; never a verdict by itself)."""
    if type(a) is not type(b):
        return [path or "<top>"]
    if isinstance(a, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}")
            else:
                out += json_differences(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, list):
        if len(a) != len(b):
            return [f"{path}[len]"]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += json_differences(x, y, f"{path}[{i}]")
        return out
    if isinstance(a, float):
        return [] if bits(a) == bits(b) else [path or "<top>"]
    return [] if a == b else [path or "<top>"]


def checks_subset(twin, run, path=""):
    """Amendment 1, item 2: E1's "bit-equal subset". Every path of the twin's `checks`, through object keys
    recursively, is a path of its run's; at each the same JSON type, every leaf bit equal; a list is a leaf,
    compared whole, element by element, with the same length; the run may hold paths the twin lacks. Returns
    the departing paths."""
    if isinstance(twin, dict):
        if not isinstance(run, dict):
            return [path or "<top>"]
        out = []
        for k in twin:
            if k not in run:
                out.append(f"{path}/{k}")
            else:
                out += checks_subset(twin[k], run[k], f"{path}/{k}")
        return out
    return [] if json_bit_equal(twin, run) else [path or "<top>"]


def checks_equal(a, b):
    """E2: the same paths both ways, bit equal at every leaf (amendment 1, item 2)."""
    return json_differences(a, b)


# ---------------------------------------------------------------------- C1
def c1(values, mask):
    """C1 at the constant entries of one series at one rung: the indices whose value is not +0.0 bit for bit."""
    v = np.asarray(values, dtype=np.float64)
    m = np.asarray([c is True for c in mask], dtype=bool)
    bad = m & (bits(v) != np.uint64(0))
    return [int(i) for i in np.nonzero(bad)[0]]


# ---------------------------------------------------------------------- C2 and C3
def step_estimate(d1, d2, p):
    """est = max(d1 / (2^p - 1), d2 / (2^p (2^p - 1)))."""
    a = 2.0 ** p - 1.0
    return max(d1 / a, d2 / (2.0 ** p * a))


def c2_readout(y4, y2, y1, yref, eref, p, kappa, steps_h, scale):
    """C2 and C3 for one readout over its compared times.

    y4, y2, y1: the engine's values at 4h, 2h and h; yref: the reference's values; eref: the reference's
    largest stated accuracy over the compared times; p: the declared order; kappa: the rounding constant;
    steps_h: S at h; scale: s_y on the engine's own series at h. Every array holds the compared times only.
    """
    y4, y2, y1, yref = (np.asarray(v, dtype=np.float64) for v in (y4, y2, y1, yref))
    d1 = float(np.max(np.abs(y2 - y1))) if y1.size else 0.0
    d2 = float(np.max(np.abs(y4 - y2))) if y1.size else 0.0
    est = step_estimate(d1, d2, p)
    e_round = kappa * EPS * steps_h * scale
    tau = 3.0 * est + eref + e_round
    diff = float(np.max(np.abs(y1 - yref))) if y1.size else 0.0
    out = {"d1": d1, "d2": d2, "est": est, "e_round": e_round, "e_ref": eref, "tau": tau,
           "max_diff": diff, "c2_pass": diff <= tau, "p": p}
    out.update(c3(d1, d2, p, e_round))
    return out


def c3(d1, d2, p, e_round):
    """C3: resolved where both differences exceed 10 e_round; q = log2(d2 / d1) in [p - 0.5, 3.5]."""
    resolved = d1 > 10.0 * e_round and d2 > 10.0 * e_round
    q = math.log2(d2 / d1) if (d1 > 0.0 and d2 > 0.0) else None
    in_window = None
    if resolved:
        in_window = (p - 0.5) <= q <= 3.5
    return {"resolved": resolved, "q": q, "in_window": in_window}


def entry_c2_pass(y_h, y_ref, tau):
    """One compared entry against a readout's tau (used by plant scoring, R01)."""
    return abs(y_h - y_ref) <= tau


# ---------------------------------------------------------------------- survival
def survival_counts(label_series, places, label, row, idx):
    """A cohort's count at output indices idx: the sum over its places, in order, of its label's class."""
    out = []
    for i in idx:
        total = 0.0
        first = True
        for q in places:
            v = float(label_series[f"label_{row}@{q}/{label}"][i])
            total = v if first else total + v
            first = False
        out.append(total)
    return out


def survival_ratio(alive_t2, alive_ts):
    """The judge's ratio: undefined (None) where the count at t2 is +0.0."""
    if bits(alive_t2) == np.uint64(0):
        return None
    return alive_ts / alive_t2


def ratio_entry(ratio_engine, ratio_ref, tau, alive_t2_ref, t2_constant, ts_constant):
    """One survival ratio entry (CRITERIA.md section 3.2). Returns (outcome, detail): outcome is "pass",
    "fail" or "C1"."""
    if t2_constant:
        # The count at t2 is constant: the ratio is reported as undefined; 0, NaN or infinity fails.
        if ratio_engine is None:
            return "pass", "undefined, as the constant count at t2 requires"
        return "fail", f"ratio {ratio_engine!r} where the count at t2 is constant"
    if ts_constant:
        if ratio_engine is not None and bits(ratio_engine) == np.uint64(0):
            return "pass", "+0.0 bit for bit"
        return "fail", f"ratio {ratio_engine!r} where only the count at ts is constant"
    if ratio_engine is None:
        return "fail", "undefined at an active cohort"
    if not math.isfinite(ratio_engine):
        return "fail", f"non-finite ratio {ratio_engine!r}"
    tol = tau * (1.0 + ratio_ref) / alive_t2_ref
    ok = abs(ratio_engine - ratio_ref) <= tol
    return ("pass" if ok else "fail"), {"tol": tol, "diff": abs(ratio_engine - ratio_ref)}


def ratio_tolerance(tau, ratio_ref, alive_t2_ref):
    return tau * (1.0 + ratio_ref) / alive_t2_ref


# ---------------------------------------------------------------------- route 2 (LAWS.md section 9)
class InsufficientResolution(Exception):
    pass


def route2_form(fam, cohort, series, run, stride=1, beta_zero=False, loss_routes=None):
    """LAWS.md section 9's host form on one entry's series, on the outputs of the given stride (1: every
    output; 2: the outputs of even index). Returns {ts: {place: value, "total": value}}.

    beta_zero: Pc3's change (every beta = 0). loss_routes: Pd3's change, {place: [route IDs]} replacing the
    cohort row's routes at that place.
    """
    T = fam.times
    places = list(cohort["places"])
    pos = {q: j for j, q in enumerate(places)}
    n = len(places)
    chain = cohort["chain"]
    cell_p = fam.chains[chain]["cell"]
    row = cohort["row"]
    rel = fam.release_of[chain]
    k = cohort["generation"]
    a_name = f"int_Q@{rel}/{cohort['fate']}/g{k}"
    if a_name not in series:
        a_name = f"int_Q@{rel}/{cohort['fate']}"
    A = np.asarray(series[a_name], dtype=np.float64)
    win = fam.windows[cohort["window"]]
    t1, t2 = win["from_s"], win["to_s"]
    ts_list = list(cohort["ts_s"])
    idx = fam.index_of
    for t in [t1, t2] + ts_list:
        if t not in idx:
            raise InsufficientResolution(f"{t} s is not an output")
    i1, i2 = idx[t1], idx[t2]
    last = max(idx[t] for t in ts_list)
    events = {fam.event_at[c]["time_s"]: c for c in fam.event_at if c in pos}
    if stride == 2:
        for t in [t1, t2] + ts_list + [te for te in events if t1 <= te <= T[last]]:
            if idx[t] % 2:
                raise InsufficientResolution(f"{t} s is an output of odd index")
        if not any(i % 2 for i in range(i1 + 1, i2)):
            raise InsufficientResolution("the window holds no output to drop")
    routes = fam.routes(run)
    exports = [(eid, e) for eid, e in fam.exports.items()
               if e["row"] == row and e["cell"] in pos and e["node"] in pos]
    # The structural zero: every increment of A over the window's intervals exactly 0.
    zero = all(A[i + stride] - A[i] == 0.0 for i in range(i1, i2, stride))
    out = {}
    if zero:
        for t in ts_list:
            out[t] = {q: 0.0 for q in places}
            out[t]["total"] = 0.0
        return out
    x = np.zeros(n)
    ts_set = set(ts_list)
    for i in range(i1, last, stride):
        j = i + stride
        ti, tj = T[i], T[j]
        h = tj - ti
        if ti in events and ti > t1:
            x[pos[events[ti]]] = 0.0            # the removal acts after the readout at t_e
        K = np.zeros((n, n))
        for q in places:
            if loss_routes is not None and q in loss_routes:
                rids = loss_routes[q]
            else:
                rids = [rid for rid, r in routes.items() if r["row"] == row and r["place"] == q]
            kq = 0.0
            for rid in rids:
                kq += fam.rate_at(rid, ti, routes)
            K[pos[q], pos[q]] -= kq
        for eid, e in exports:
            c, o = pos[e["cell"]], pos[e["node"]]
            fwd = np.asarray(series[f"int_E_fwd@{eid}"], dtype=np.float64)
            bwd = np.asarray(series[f"int_E_bwd@{eid}"], dtype=np.float64)
            nc = np.asarray(series[f"n_{row}@{e['cell']}"], dtype=np.float64)
            no = np.asarray(series[f"n_{row}@{e['node']}"], dtype=np.float64)
            nc_start = nc[i]
            if ti in events and events[ti] == e["cell"]:
                sup = np.asarray(series[f"replaced_supplied_{row}@{e['cell']}"], dtype=np.float64)
                nc_start = sup[j] - sup[i]
            Ic = (nc_start + nc[j]) * h / 2.0
            Io = (no[i] + no[j]) * h / 2.0
            alpha = (fwd[j] - fwd[i]) / Ic
            beta = 0.0 if beta_zero else (bwd[j] - bwd[i]) / Io
            K[c, c] -= alpha
            K[o, c] += alpha
            K[o, o] -= beta
            K[c, o] += beta
        u = (A[j] - A[i]) / h if (t1 <= ti and tj <= t2) else 0.0
        M = np.zeros((n + 1, n + 1))
        M[:n, :n] = K * h
        M[pos[cell_p], n] = u * h
        E = expm(M)
        x = E[:n, :n] @ x + E[:n, n]
        if tj in ts_set:
            vals = {q: float(x[pos[q]]) for q in places}
            total = 0.0
            for m, q in enumerate(places):
                total = vals[q] if m == 0 else total + vals[q]
            vals["total"] = total
            out[tj] = vals
    return out


def route2_tau(g, est, eref, e_round):
    """Route 2's tolerance at one sample: 3 g(ts) + 3 est + e_ref + e_round,r2 (CRITERIA.md section 3.2)."""
    return 3.0 * g + 3.0 * est + eref + e_round


def route2_e_round(kappa_a, steps_h, n_out, scale):
    """e_round,r2 = (kappa_A eps S_h + 64 eps N_out) s_y."""
    return (kappa_a * EPS * steps_h + 64.0 * EPS * n_out) * scale


def route2_grid_error(fam, cohort, series_h, run, **change):
    """g(ts): |the form on every output - the form on the outputs of even index|, per readout, at h."""
    fine = route2_form(fam, cohort, series_h, run, stride=1, **change)
    coarse = route2_form(fam, cohort, series_h, run, stride=2, **change)
    return {t: {q: abs(fine[t][q] - coarse[t][q]) for q in fine[t]} for t in fine}, fine


# ---------------------------------------------------------------------- C4 (CRITERIA.md section 3.4)
def c4_bound(floor, kappa_i, steps, terms):
    m = max((abs(float(t)) for t in terms), default=0.0)
    return floor + kappa_i * EPS * steps * m


def c4_check(residual, bound):
    return abs(residual) <= bound


def membership_bound(kappa_m, n_labels, n):
    return (kappa_m + n_labels + 1) * EPS * abs(n)


def left_sum(values):
    """A sum in binary64, left to right, in the given order."""
    total = 0.0
    for m, v in enumerate(values):
        total = float(v) if m == 0 else total + float(v)
    return total
