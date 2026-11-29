"""Synthetic invented worlds for the judge's own checks: inputs, a reference and engine tables, all fabricated.

Nothing here is a registered value or an engine output. Arms 1 and 2 are emulated (the published scheme in
binary64 against decimal closed forms); arms 3 to 6 are fabricated smooth trajectories that keep the run's own
identities (its sums and its energy identity), with class-S series given a step error of the declared order.
They exist only to drive every rule of the judge through its whole path, honest and planted.
"""

import copy
import hashlib
import json
import math
import os
from decimal import Decimal

from . import num, sjson
from .num import dec, ZERO, ONE

RT = num.gas_constant_times(298.15)
SOLVER, ROUTER, WASH, LABELS, SITES = ("synthetic.solver.two_stage@1", "synthetic.operator.router@1",
                                       "synthetic.operator.wash@1", "synthetic.operator.labels@1",
                                       "synthetic.operator.sites@1")
EXACT_HEAT, DEFAULT_HEAT = "synthetic.heat.exact@1", "synthetic.heat.default@1"
REVISION, LIFT = "1" * 40, "2" * 40
BASE_OPS = ["synthetic.model.composite@1"]
GAMMA = ONE - ONE / num.CTX.sqrt(Decimal(2))
DELTA = ONE - ONE / (2 * GAMMA)
TRACE = 1e-12


def s(value):
    return "{:.44E}".format(num.CTX.plus(value)) if value != 0 else "0"


def exp(x):
    return num.CTX.exp(x)


def F(n, V):
    return num.free_energy(RT, n, V)


# --- the invented inputs ---------------------------------------------------------------------------------------


def faced(V1, V2, PA, n1, n2):
    return {"collectors": [], "end_s": "one step", "events": [], "faces_pL_per_s": [["1", "2", {"T": PA}]],
            "inlets_mM": {}, "labels": None, "links_pL_per_s": [], "outputs_s": "one step", "sites": None,
            "start_fmol": {"T": {"1": n1, "2": n2}}, "temperature_K": 298.15, "volumes_pL": {"1": V1, "2": V2}}


def chain(order, VA, VB, Q, start, inlet, end, outputs, species=("T", "U")):
    first, second = order
    return {"collectors": ["K"], "end_s": end, "events": [], "faces_pL_per_s": [],
            "inlets_mM": {"I": {sp: [[0.0, inlet[sp]]] for sp in species}}, "labels": None,
            "links_pL_per_s": [["I", first, [[0.0, Q]]], [first, second, [[0.0, Q]]], [second, "K", [[0.0, Q]]]],
            "outputs_s": outputs, "sites": None, "start_fmol": start, "temperature_K": 298.15,
            "volumes_pL": {"A": VA, "B": VB}}


def invented_inputs():
    worlds = {}
    worlds["inv-eq-mid"] = faced(3.0, 3.0, 0.1875, 15.0, 6.0)
    worlds["inv-eq-tr"] = faced(3.0, 3.0, 0.1875, 12.0, 3e-12)
    two = {"collectors": [], "compare_s": [float(t) for t in range(2, 25, 2)], "end_s": 24.0,
           "events": [{"buffer_mM": {"T": 0.5}, "fraction": 0.5, "kind": "exchange", "node": "1", "time_s": 8.0}],
           "faces_pL_per_s": [["1", "2", {"T": 0.0625}]], "inlets_mM": {}, "labels": None, "links_pL_per_s": [],
           "outputs_s": "every step", "sites": None, "start_fmol": {"T": {"1": 12.0, "2": 3.0}},
           "temperature_K": 298.15, "volumes_pL": {"1": 3.0, "2": 3.0}}
    worlds["inv-N-buffered"] = two
    worlds["inv-N-none"] = dict(copy.deepcopy(two), events=[])
    out8 = [float(t) for t in range(1, 9)]
    start = {"T": {"A": 10.0, "B": 5e-12}, "U": {"A": 5e-12, "B": 4.0}}
    trace = {"T": TRACE, "U": TRACE}
    worlds["inv-F1"] = chain(("A", "B"), 5.0, 5.0, 0.625, start, trace, 8.0, out8)
    worlds["inv-F2"] = chain(("B", "A"), 5.0, 5.0, 0.625, start, trace, 8.0, out8)
    worlds["inv-F1L"] = dict(copy.deepcopy(worlds["inv-F1"]),
                             labels={"base": "plain", "names": ["plain", "tag"], "species": "T",
                                     "start_shares": {"A": {"tag": 1.0}}})
    f7 = chain(("A", "B"), 5.0, 5.0, 0.625, {"L": {"A": 5e-12, "B": 5e-12, "S": 0.004},
                                             "T": {"A": 10.0, "B": 5e-12, "S": 2e-12},
                                             "U": {"A": 5e-12, "B": 4.0, "S": 2e-12}},
               {"L": TRACE, "T": TRACE, "U": TRACE}, 8.0, out8, species=("L", "T", "U"))
    f7["volumes_pL"]["S"] = 2.0
    f7["sites"] = {"copies": 3011070.38, "k_off_per_s": 0.04, "k_on_per_mM_s": 8.0, "ligand": "L", "node": "S",
                   "sites_per_copy": 1, "start_occupancy": 0.0}
    worlds["inv-F7"] = f7
    worlds["inv-F6"] = chain(("A", "B"), 2.0, 3.0, 2.5, start, trace, 8.0, out8)
    worlds["inv-G1"] = {"collectors": ["K"], "end_s": 4.0, "events": [
        {"inlet": "P2", "kind": "delivery", "time_s": 1.0, "to": "K", "volume_pL": 1.5},
        {"inlet": "P4", "kind": "delivery", "time_s": 3.0, "to": "K", "volume_pL": 0.5}],
        "faces_pL_per_s": [], "inlets_mM": {"P2": {"T": [[0.0, 2.0]]}, "P4": {"T": [[0.0, 4.0]]}}, "labels": None,
        "links_pL_per_s": [], "outputs_s": [1.0, 2.0, 3.0, 4.0], "sites": None, "start_fmol": {"T": {}},
        "temperature_K": 298.15, "volumes_pL": {}}
    worlds["inv-G5"] = {"collectors": ["K"], "end_s": 4.0, "events": [], "faces_pL_per_s": [],
                        "inlets_mM": {"I": {"T": [[0.0, 2.0], [2.0, 1.0]]}}, "labels": None,
                        "links_pL_per_s": [["I", "K", [[0.0, 0.5]]]], "outputs_s": [1.0, 2.0, 3.0, 4.0],
                        "sites": None, "start_fmol": {"T": {}}, "temperature_K": 298.15, "volumes_pL": {}}
    out_h = [2.0, 4.0, 6.0, 8.0]
    worlds["inv-H1"] = chain(("A", "B"), 2.0, 2.0, 0.25, {"T": {"A": 6.0, "B": 2.0}}, {"T": 0.5}, 8.0, out_h,
                             species=("T",))
    worlds["inv-H5"] = chain(("A", "B"), 2.0, 2.0, 0.25, {"T": {"A": 3.0, "B": 3.0}}, {"T": 1.5}, 8.0, out_h,
                             species=("T",))
    j1 = chain(("A", "B"), 2.0, 3.0, 0.25, {"T": {"A": 4.0, "B": 1.5}, "U": {"A": 2.0, "B": 1.0}},
               {"T": 0.5, "U": 0.5}, 8.0, out_h)
    j1["faces_pL_per_s"] = [["A", "B", {"T": 0.125, "U": 0.0}]]
    worlds["inv-J1"] = j1
    j0 = copy.deepcopy(j1)
    j0["links_pL_per_s"] = [[a, b, [[0.0, 0.0]]] for a, b, _ in j0["links_pL_per_s"]]
    worlds["inv-J0"] = j0
    runs = []

    def run(arm, name, world, heat, step, role="judged", variant=None, expects=None):
        runs.append({"arm": arm, "expects": expects, "heat": heat, "name": name, "role": role, "step": {"s": step},
                     "variant": variant, "world": world})

    for j, h in enumerate((2.0, 1.0, 0.5, 0.25)):
        run(1, "inv-eq-mid exact j=%d" % j, "inv-eq-mid", "exact", h)
    for j, h in enumerate((0.125, 0.0625, 0.03125, 0.015625)):
        run(1, "inv-eq-mid default j=%d" % j, "inv-eq-mid", "default", h)
    run(1, "inv-eq-tr default recorded", "inv-eq-tr", "default", 0.125, role="recorded")
    run(2, "inv-eq-tr default stop", "inv-eq-tr", "default", 0.4, role="expected stop",
        expects={"kind": "check", "status": "refused"})
    for w in ("inv-N-buffered", "inv-N-none"):
        for heat in ("exact", "default"):
            for j, h in enumerate((1.0, 0.5, 0.25)):
                run(2, "%s %s j=%d" % (w, heat, j), w, heat, h)
    run(2, "inv-P8 event", "inv-N-buffered", "exact", 0.25, role="plant", variant="event heat not booked")
    for w in ("inv-F1", "inv-F2", "inv-F1L"):
        for h in (4.0, 2.0, 0.5):
            run(3, "%s h=%r" % (w, h), w, "exact", h)
    run(3, "inv-F7 h=2.0", "inv-F7", "exact", 2.0)
    run(3, "inv-F7 h=2.0 no router", "inv-F7", "exact", 2.0, role="support", variant="no router")
    run(3, "inv-F6 h=4.0 refused", "inv-F6", "exact", 4.0, role="expected refusal",
        expects={"kind": "domain", "status": "refused"})
    run(3, "inv-P8 flow", "inv-F1", "exact", 2.0, role="plant", variant="flow heat not booked")
    run(4, "inv-G1 h=1.0", "inv-G1", "exact", 1.0)
    for h in (2.0, 1.0, 0.5):
        run(4, "inv-G5 h=%r" % h, "inv-G5", "exact", h)
    run(4, "inv-G5 h=1.0 restart", "inv-G5", "exact", 1.0, role="support", variant="restart at 2.0 s")
    for h in (0.5, 0.25, 0.125):
        run(5, "inv-H1 h=%r" % h, "inv-H1", "exact", h)
    run(5, "inv-H5 h=0.25", "inv-H5", "exact", 0.25)
    for h in (0.5, 0.25, 0.125):
        run(6, "inv-J1 h=%r" % h, "inv-J1", "exact", h)
    run(6, "inv-J0 h=0.25", "inv-J0", "exact", 0.25)
    run(6, "inv-J0 h=0.25 no router", "inv-J0", "exact", 0.25, role="support", variant="no router")
    return {"placement": {"note": "synthetic", "z_def": 0.015625}, "schema": "liquid-routing inputs, version 1",
            "runs": runs, "worlds": worlds}


# --- arm 1 and 2: the published scheme, emulated --------------------------------------------------------------------


def wells(block):
    V1, V2 = dec(block["volumes_pL"]["1"]), dec(block["volumes_pL"]["2"])
    PA = dec(block["faces_pL_per_s"][0][2]["T"])
    return V1, V2, PA


def arm1_case(block, h):
    V1, V2, PA = wells(block)
    n1, n2 = dec(block["start_fmol"]["T"]["1"]), dec(block["start_fmol"]["T"]["2"])
    hd = dec(h)
    k = num.two_well_rate(PA, V1, V2)
    Minf = num.two_well_limit(n1, n2, V1, V2)
    z = k * hd
    m_star = Minf * (1 - exp(-z))
    m_R = Minf * (z - z * z / 2)
    D = lambda m: F(n1, V1) + F(n2, V2) - F(n1 - m, V1) - F(n2 + m, V2)
    c1, c2 = n1 / V1, n2 / V2
    J1 = PA * (c1 - c2)
    c1s, c2s = c1 - hd / 2 * J1 / V1, c2 + hd / 2 * J1 / V2
    H_def = RT * m_R * num.ln(c1s / c2s)
    s_star = Minf * z / 2
    d = s_star - m_R / 2
    Ap = lambda x: RT * (1 / (n1 - x) + 1 / (n2 + x))
    App = lambda x: RT * (1 / (n2 + x) ** 2 - 1 / (n1 - x) ** 2)
    B_def = m_R * d * max(abs(Ap(m_R / 2)), abs(Ap(s_star))) + m_R ** 3 / 24 * max(abs(App(ZERO)), abs(App(m_R)))
    return {"m_star": m_star, "m_R": m_R, "levels_exact": [n1 - m_star, n2 + m_star],
            "levels_scheme": [n1 - m_R, n2 + m_R], "D_star": D(m_star), "D_R": D(m_R), "A0": RT * num.ln(c1 / c2),
            "H_def": H_def, "B_def": B_def}


def f_double(a_n, b_n, V1, V2):
    """F of two wells in binary64, the way an engine might."""
    R = float(RT)
    return R * a_n * (math.log(a_n / V1) - 1) + R * b_n * (math.log(b_n / V2) - 1)


def scheme_double(n1, n2, V1, V2, PA, h):
    k = PA * (1 / V1 + 1 / V2)
    z = k * h
    Minf = (n1 / V1 - n2 / V2) / (1 / V1 + 1 / V2)
    m = Minf * (z - z * z / 2)
    return n1 - m, n2 + m, m


def default_heat_double(n1, n2, V1, V2, PA, h, m):
    J1 = PA * (n1 / V1 - n2 / V2)
    c1s, c2s = n1 / V1 - h / 2 * J1 / V1, n2 / V2 + h / 2 * J1 / V2
    return float(RT) * m * math.log(c1s / c2s)


def arm2_exact(block, times):
    V1, V2, PA = wells(block)
    n1, n2 = dec(block["start_fmol"]["T"]["1"]), dec(block["start_fmol"]["T"]["2"])
    k = num.two_well_rate(PA, V1, V2)
    events = block["events"]
    out = {}
    event_block = None
    seg_start, a, b, heat_before = ZERO, n1, n2, ZERO
    te = dec(events[0]["time_s"]) if events else None
    for t in sorted(times):
        if te is not None and seg_start == 0 and t > te:
            Minf = num.two_well_limit(a, b, V1, V2)
            m = Minf * (1 - exp(-k * te))
            before = a - m
            other = b + m
            heat_before = F(a, V1) + F(b, V2) - F(before, V1) - F(other, V2)
            f, x = dec(events[0]["fraction"]), dec(events[0]["buffer_mM"]["T"])
            sample, supplied = f * before, f * V1 * x
            event_block = {"before": before, "sample": sample, "supplied": supplied,
                           "heat": num.exchange_heat(RT, before, V1, f, x)}
            a, b, seg_start = before - sample + supplied, other, te
        Minf = num.two_well_limit(a, b, V1, V2)
        m = Minf * (1 - exp(-k * (t - seg_start)))
        heat = heat_before + F(a, V1) + F(b, V2) - F(a - m, V1) - F(b + m, V2)
        out[t] = (a - m, b + m, heat)
    if te is not None and event_block is None:
        Minf = num.two_well_limit(n1, n2, V1, V2)
        m = Minf * (1 - exp(-k * te))
        f, x = dec(events[0]["fraction"]), dec(events[0]["buffer_mM"]["T"])
        event_block = {"before": n1 - m, "sample": f * (n1 - m), "supplied": f * V1 * x,
                       "heat": num.exchange_heat(RT, n1 - m, V1, f, x)}
    return out, event_block


def arm2_engine(block, heat, h, stop_after_event=False):
    V1, V2 = float(block["volumes_pL"]["1"]), float(block["volumes_pL"]["2"])
    PA = float(block["faces_pL_per_s"][0][2]["T"])
    n1, n2 = float(block["start_fmol"]["T"]["1"]), float(block["start_fmol"]["T"]["2"])
    steps = int(round(float(block["end_s"]) / h))
    te_index = int(round(float(block["events"][0]["time_s"]) / h)) if block["events"] else None
    t, rows, H, events = [0.0], {"n_T_1": [n1], "n_T_2": [n2], "H_face": [0.0], "transfer_T": [0.0]}, 0.0, []
    moved_total = 0.0
    missing = None
    for k in range(steps):
        if te_index is not None and k == te_index:
            event = block["events"][0]
            f, x = float(event["fraction"]), float(event["buffer_mM"]["T"])
            sample, supplied = f * n1, f * V1 * x
            after = n1 - sample + supplied
            c, c2 = n1 / V1, after / V1
            ev_heat = float(RT) * ((1 - f) * n1 * math.log(c / c2) + f * V1 * x * math.log(x / c2))
            events.append({"kind": "exchange", "time_s": k * h, "node": "1", "before": {"T": n1},
                           "sample": {"T": sample}, "supplied": {"T": supplied}, "heat": ev_heat})
            n1 = after
            if stop_after_event:
                missing = ev_heat
        a, b, m = scheme_double(n1, n2, V1, V2, PA, h)
        if heat == "exact":
            H += f_double(n1, n2, V1, V2) - f_double(a, b, V1, V2)
        else:
            H += default_heat_double(n1, n2, V1, V2, PA, h, m)
        n1, n2 = a, b
        moved_total += m
        if missing is not None:
            return t, rows, events, (k + 1) * h, missing
        t.append((k + 1) * h)
        for key, value in (("n_T_1", n1), ("n_T_2", n2), ("H_face", H), ("transfer_T", moved_total)):
            rows[key].append(value)
    return t, rows, events, None, None


# --- arms 3 to 6: fabricated smooth trajectories ------------------------------------------------------------------


def chain_exact(block, sp, t):
    """LAWS §4's chain I → first → second → K, for one species, in decimal."""
    first, second, _ = block["links_pL_per_s"][1][0], block["links_pL_per_s"][1][1], None
    Q = dec(block["links_pL_per_s"][0][2][0][1])
    V1, V2 = dec(block["volumes_pL"][first]), dec(block["volumes_pL"][second])
    x = dec(block["inlets_mM"]["I"][sp][0][1])
    n1_0, n2_0 = dec(block["start_fmol"][sp][first]), dec(block["start_fmol"][sp][second])
    a, b = Q / V1, Q / V2
    u1, u2 = n1_0 - V1 * x, n2_0 - V2 * x
    E = t * exp(-a * t) if a == b else (exp(-a * t) - exp(-b * t)) / (b - a)
    n1 = V1 * x + u1 * exp(-a * t)
    n2 = V2 * x + u2 * exp(-b * t) + a * u1 * E
    nK = n1_0 + n2_0 + Q * x * t - n1 - n2
    return {first: n1, second: n2, "K": nK}, Q * x * t, Q * t


def flow_reference(block, times):
    """Every fabricated reference series of a flow world, at the given times: amounts, V_K, supplied, labels, the
    state function H_tot (LAWS §5), its split among holders, and F7's sites."""
    species = sorted(block["start_fmol"])
    out = {t: {} for t in times}
    for t in times:
        total = ZERO
        for sp in species:
            amounts, supplied, VK = chain_exact(block, sp, t)
            for node, value in amounts.items():
                out[t]["n_%s_%s" % (sp, node)] = value
            out[t]["supplied_%s" % sp] = supplied
            out[t]["V_K"] = VK
            x = dec(block["inlets_mM"]["I"][sp][0][1])
            for node in ("A", "B"):
                total += F(dec(block["start_fmol"][sp][node]), dec(block["volumes_pL"][node])) - \
                    F(amounts[node], dec(block["volumes_pL"][node]))
            total += supplied * RT * (num.ln(x) - 1) if supplied > 0 else ZERO
            total -= F(amounts["K"], VK) if VK > 0 else ZERO
        out[t]["H_tot"] = total
        out[t]["H_A"], out[t]["H_B"] = total * Decimal("0.3"), total * Decimal("0.5")
        out[t]["H_K"] = total - out[t]["H_A"] - out[t]["H_B"]
        if block.get("labels"):
            first, second = block["links_pL_per_s"][1][0], block["links_pL_per_s"][1][1]
            Q = dec(block["links_pL_per_s"][0][2][0][1])
            a, b = Q / dec(block["volumes_pL"][first]), Q / dec(block["volumes_pL"][second])
            tag0 = dec(block["start_fmol"]["T"]["A"])
            E = t * exp(-a * t) if a == b else (exp(-a * t) - exp(-b * t)) / (b - a)
            tags = {first: tag0 * exp(-a * t), second: a * tag0 * E}
            tags["K"] = tag0 - tags[first] - tags[second]
            for node in (first, second, "K"):
                out[t]["label_T_tag_%s" % node] = tags[node]
                out[t]["label_T_plain_%s" % node] = out[t]["n_T_%s" % node] - tags[node]
        if block.get("sites"):
            sites = dec(block["sites"]["copies"]) / num.SITES_PER_FMOL
            bound = sites * Decimal("0.6") * (1 - exp(-Decimal("0.3") * t))
            L0 = dec(block["start_fmol"]["L"]["S"])
            out[t]["n_L_S"], out[t]["bound_L_S"], out[t]["free_sites_S"] = L0 - bound, bound, sites - bound
            for sp in ("T", "U"):
                out[t]["n_%s_S" % sp] = dec(block["start_fmol"][sp]["S"])
    return out


def j1_reference(block, times):
    out = flow_reference(block, times)
    for t in times:
        out[t]["H_A"], out[t]["H_B"] = out[t]["H_tot"] * Decimal("0.25"), out[t]["H_tot"] * Decimal("0.15")
        out[t]["H_K"] = out[t]["H_tot"] * Decimal("0.1")
        out[t]["H_face"] = out[t]["H_tot"] - out[t]["H_A"] - out[t]["H_B"] - out[t]["H_K"]
    return out


def j1_identity(block, levels, supplied, VK):
    """F(start) + F(supplied) − F(now) of arm 6, in decimal, on given levels."""
    total = ZERO
    for sp in ("T", "U"):
        x = dec(block["inlets_mM"]["I"][sp][0][1])
        for node in ("A", "B"):
            total += F(dec(block["start_fmol"][sp][node]), dec(block["volumes_pL"][node])) - \
                F(levels["n_%s_%s" % (sp, node)], dec(block["volumes_pL"][node]))
        total += supplied[sp] * RT * (num.ln(x) - 1)
        total -= F(levels["n_%s_K" % sp], VK) if VK > 0 else ZERO
    return total


def bump(t):
    """A smooth, non-negative shape for a fabricated step error."""
    return t * exp(-t / 4)


# --- tables ----------------------------------------------------------------------------------------------------


def record_hash(name):
    return hashlib.sha256(("record of " + name).encode()).hexdigest()


def operators_for(run, block):
    if run["arm"] == 7:
        return None
    ops = list(BASE_OPS)
    if block.get("links_pL_per_s") and run.get("variant") != "no router":
        ops.append(ROUTER)
    if block.get("labels"):
        ops.append(LABELS)
    if block.get("sites"):
        ops.append(SITES)
    return sorted(ops)


def heat_id_for(run, block):
    if not block.get("faces_pL_per_s"):
        return ""
    return EXACT_HEAT if run["heat"] == "exact" else DEFAULT_HEAT


def echo(block, step, no_router=False):
    out = {k: copy.deepcopy(v) for k, v in block.items() if k not in ("outputs_s", "compare_s")}
    if out["end_s"] == "one step":
        out["end_s"] = step
    out["step_s"] = step
    if no_router:
        out["links_pL_per_s"], out["inlets_mM"], out["collectors"] = [], {}, []
    return out


def base_entry(run, block, t, series, events=None, status="completed", refusal=None):
    step = run["step"]["s"]
    end = step if block.get("end_s") == "one step" else float(block["end_s"])
    return {"status": status, "world": run["world"], "heat": run["heat"], "variant": run["variant"],
            "solver": SOLVER, "heat_id": heat_id_for(run, block), "operators": operators_for(run, block),
            "step_s": step, "steps": int(round(end / step)), "t": t, "series": series, "events": events or [],
            "inputs": echo(block, step, run.get("variant") == "no router"), "definition": {"declared": run["name"]},
            "checks": {"energy": "ok"}, "restart": None, "digests": {},
            "host_patch": {"id": "no-heat", "change": run["variant"]} if run["role"] == "plant" else None,
            "largest_ion_change_fmol": 0.0, "refusal": refusal,
            "source": {"engine_revision": LIFT if run["arm"] == 6 else REVISION, "checkout_dirty": False,
                       "snapshot": "/snapshots/synthetic", "snapshot_patch_sha256": sjson.EMPTY_SHA256,
                       "python": "3", "numpy": "x", "scipy": "x", "jax": "x", "blas_threads": 1, "machine": "m"},
            "record": "records/%s.json" % run["name"], "record_sha256": record_hash(run["name"])}


def stop_message(residual, tolerance, unit="pJ", ledger="energy"):
    return "the run stopped: %s ledger: residual %s %s, tolerance %s %s" % (ledger, residual, unit, tolerance, unit)


def outputs(block, step):
    if block["outputs_s"] == "one step":
        return [0.0, step]
    if block["outputs_s"] == "every step":
        return [k * step for k in range(int(round(float(block["end_s"]) / step)) + 1)]
    return [0.0] + [t for t in block["outputs_s"] if abs(t / step - round(t / step)) < 1e-12]


def build(directory):
    """Write the synthetic inputs, reference, note, map and rehearsal table; return their paths."""
    os.makedirs(directory, exist_ok=True)
    inputs = invented_inputs()
    worlds = inputs["worlds"]
    runs = {r["name"]: r for r in inputs["runs"]}
    table, extra = {}, {}
    ref_worlds, cases, events_ref, planted, plant_rows, reported = {}, {}, {}, {}, [], []

    def series_block(world, names, times, values, classes):
        return {"times_s": [float(t) for t in times],
                "series": {n: {"class": [classes(n, t) for t in times],
                               "value": ["0" if classes(n, t) == "E" else s(values[t][n]) for t in times],
                               "accuracy": ["0" for _ in times]} for n in names}}

    # arm 1
    eq = worlds["inv-eq-mid"]
    for h in (2.0, 1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125):
        case = arm1_case(eq, h)
        cases["inv-eq-mid|%r" % h] = dict({k: ([s(v) for v in case[k]] if isinstance(case[k], list) else s(case[k]))
                                           for k in case},
                                          accuracy={k: (["0", "0"] if isinstance(case[k], list) else "0") for k in case})
    ref_worlds["inv-eq-mid"] = {"times_s": [0.0], "series": {
        "n_T_1": {"class": ["R"], "value": [s(dec(15.0))], "accuracy": ["0"]},
        "n_T_2": {"class": ["R"], "value": [s(dec(6.0))], "accuracy": ["0"]},
        "H_face": {"class": ["E"], "value": ["0"], "accuracy": ["0"]}}}
    V1, V2, PA = 3.0, 3.0, 0.1875
    for name, run in runs.items():
        if run["world"] != "inv-eq-mid" or run["arm"] != 1:
            continue
        h = run["step"]["s"]
        a, b, m = scheme_double(15.0, 6.0, V1, V2, PA, h)
        if run["heat"] == "exact":
            heat = f_double(15.0, 6.0, V1, V2) - f_double(a, b, V1, V2)
        else:
            heat = default_heat_double(15.0, 6.0, V1, V2, PA, h, m)
        table[name] = base_entry(run, eq, [0.0, h], {"n_T_1": [15.0, a], "n_T_2": [6.0, b], "H_face": [0.0, heat],
                                                     "transfer_T": [0.0, m]})
    tr = worlds["inv-eq-tr"]
    for name in ("inv-eq-tr default recorded", "inv-eq-tr default stop"):
        run = runs[name]
        table[name] = base_entry(run, tr, [0.0], {"n_T_1": [12.0], "n_T_2": [3e-12], "H_face": [0.0],
                                                 "transfer_T": [0.0]}, status="refused",
                                 refusal={"kind": "check", "message": stop_message("1.5e-02", "1.0e-09"),
                                          "time_s": run["step"]["s"]})
    # arm 1's plants
    for h in (2.0, 1.0, 0.5, 0.25):
        n1, n2 = dec(15.0), dec(6.0)
        Minf = num.two_well_limit(n1, n2, dec(V1), dec(V2))
        z1 = dec(h) * dec(PA) / dec(V1)
        moved = Minf * (z1 - z1 * z1 / 2)
        planted.setdefault("P14", {})["inv-eq-mid|%r" % h] = {
            "n_T_1": {"times_s": [0.0, h], "value": [s(n1), s(n1 - moved)]},
            "n_T_2": {"times_s": [0.0, h], "value": [s(n2), s(n2 + moved)]}}
        plant_rows.append(_row("P14", "B", "inv-eq-mid", h, h))
    for h in (0.25,):
        y = [dec(15.0), dec(6.0)]
        g = lambda y: dec(PA) * ((y[0] / dec(V1) + y[1] / dec(V2)) / 2) * num.ln((y[0] / dec(V1)) / (y[1] / dec(V2)))
        hd = dec(h)
        g1 = g(y)
        y2 = [y[0] - GAMMA * hd * g1, y[1] + GAMMA * hd * g1]
        g2 = g(y2)
        moved = hd * (DELTA * g1 + (1 - DELTA) * g2)
        planted.setdefault("P15", {})["inv-eq-mid|%r" % h] = {
            "n_T_1": {"times_s": [0.0, h], "value": [s(y[0]), s(y[0] - moved)]},
            "n_T_2": {"times_s": [0.0, h], "value": [s(y[1]), s(y[1] + moved)]}}
        plant_rows.append(_row("P15", "B", "inv-eq-mid", h, h))
    for h in (0.125, 0.0625, 0.03125, 0.015625):
        plant_rows.append(_row("P16", "B", "inv-eq-mid", h, h, heat="default"))
    plant_rows.append(_row("P16", "R", "inv-eq-mid", 2.0, 2.0, heat="exact"))
    # arm 2
    nb, nn = worlds["inv-N-buffered"], worlds["inv-N-none"]
    for w, block in (("inv-N-buffered", nb), ("inv-N-none", nn)):
        times = [ZERO] + [dec(t) for t in block["compare_s"]]
        exact, event_block = arm2_exact(block, times)
        values = {t: {"n_T_1": exact[t][0], "n_T_2": exact[t][1], "H_face": exact[t][2]} for t in times}
        ref_worlds[w] = series_block(w, ["n_T_1", "n_T_2", "H_face"], times, values,
                                     lambda n, t: "E" if (n == "H_face" and t == 0) else "S")
        if block["events"]:
            events_ref[w] = {"before": s(event_block["before"]), "sample": s(event_block["sample"]),
                             "supplied": s(event_block["supplied"]), "heat": s(event_block["heat"]),
                             "class": {"before": "S", "sample": "S", "supplied": "R", "heat": "S"},
                             "time_s": 8.0, "accuracy": {"before": "0", "sample": "0", "supplied": "0", "heat": "0"}}
            hev = event_block["heat"]
    for name, run in runs.items():
        if run["arm"] != 2 or run["role"] not in ("judged", "plant"):
            continue
        block = worlds[run["world"]]
        h = run["step"]["s"]
        if run["role"] == "plant":
            t, rows, events, stop_t, missing = arm2_engine(block, "exact", h, stop_after_event=True)
            entry = base_entry(run, block, t, rows, events, status="refused",
                               refusal={"kind": "check", "message": stop_message("%.6e" % missing, "1.0e-10"),
                                        "time_s": stop_t})
            table[name] = entry
            # plants_reported in its published form (the reading note's J27)
            reported.append({"plant": "P8", "run": name, "world": run["world"], "step_s": h, "times_s": [stop_t],
                             "H_missing": [s(hev)]})
            continue
        t, rows, events, _, _ = arm2_engine(block, run["heat"], h)
        table[name] = base_entry(run, block, t, rows, events)
    plant_rows.append(_row("P17", "R", "inv-N-buffered", 0.25, 8.0, heat="exact"))
    # arm 3
    for w in ("inv-F1", "inv-F2", "inv-F1L", "inv-F7"):
        block = worlds[w]
        times = [ZERO] + [dec(t) for t in block["outputs_s"]]
        values = flow_reference(block, times)
        names = ["n_%s_%s" % (sp, i) for sp in sorted(block["start_fmol"]) for i in ("A", "B", "K")]
        if block.get("sites"):
            names += ["n_T_S", "n_U_S"]
        names += ["V_K"] + ["supplied_%s" % sp for sp in sorted(block["start_fmol"])] + ["H_tot"]
        if block.get("labels"):
            names += ["label_T_%s_%s" % (l, i) for l in ("plain", "tag") for i in ("A", "B", "K")]
        from .world import World
        wobj = World(w, block)
        ref_worlds[w] = series_block(w, names, times, values,
                                     lambda n, t, wobj=wobj: "E" if wobj.structural_zero(n, t == 0) else "R")
        for name, run in runs.items():
            if run["world"] != w or run["arm"] != 3 or run["role"] not in ("judged", "support"):
                continue
            h = run["step"]["s"]
            outs = outputs(block, h)
            ser = {}
            keys = [n for n in names if n != "H_tot"] + ["H_A", "H_B", "H_K"]
            if block.get("sites"):
                keys += ["n_L_S", "free_sites_S", "bound_L_S"]
            if run["variant"] == "no router":
                keys = ["n_L_S", "free_sites_S", "bound_L_S"]
            for key in keys:
                ser[key] = [_structural(wobj, key, t, values[dec(t)][key]) for t in outs]
            table[name] = base_entry(run, block, outs, ser)
    run = runs["inv-F6 h=4.0 refused"]
    table[run["name"]] = base_entry(run, worlds["inv-F6"], [], {}, status="refused",
                                    refusal={"kind": "domain", "message": "throughput 1.25 above 1 at B",
                                             "time_s": None})
    run = runs["inv-P8 flow"]
    f1_values = flow_reference(worlds["inv-F1"], [ZERO, dec(2.0)])
    table[run["name"]] = base_entry(run, worlds["inv-F1"], [0.0], {k: [0.0] for k in ("V_K",)}, status="refused",
                                    refusal={"kind": "check", "message": stop_message(
                                        "%.6e" % float(f1_values[dec(2.0)]["H_tot"]), "1.0e-10"), "time_s": 2.0})
    reported.append({"plant": "P8", "run": run["name"], "world": run["world"], "step_s": run["step"]["s"],
                     "times_s": [2.0], "H_missing": [s(f1_values[dec(2.0)]["H_tot"])]})
    f1 = flow_reference(worlds["inv-F1"], [ZERO] + [dec(t) for t in worlds["inv-F1"]["outputs_s"]])
    times1 = sorted(f1)
    nA0 = f1[ZERO]["n_T_A"]
    planted["P2"] = {"inv-F1": {
        "n_T_B": {"times_s": [float(t) for t in times1], "value": [s(f1[ZERO]["n_T_B"]) for t in times1]},
        "n_T_K": {"times_s": [float(t) for t in times1],
                  "value": [s(nA0 + Decimal("0.625") * dec(TRACE) * t - f1[t]["n_T_A"]) for t in times1]}}}
    planted["P3"] = {"inv-F1": {
        "n_T_B": {"times_s": [float(t) for t in times1], "value": [s(f1[t]["n_T_B"]) for t in times1]},
        "n_T_K": {"times_s": [float(t) for t in times1], "value": [s(f1[t]["n_T_K"]) for t in times1]},
        "V_K": {"times_s": [float(t) for t in times1], "value": ["0" for t in times1]}}}
    planted["P4"] = {"inv-F1": {k: {"times_s": [float(t) for t in times1],
                                    "value": [s(f1[t][k] * (1 + Decimal("1e-6"))) for t in times1]}
                                for k in ("n_U_B", "n_U_K")}}
    f1l = flow_reference(worlds["inv-F1L"], times1)
    planted["P11"] = {"inv-F1L|4.0": {k: {"times_s": [float(t) for t in times1],
                                          "value": [s(f1l[t][k] * Decimal("1.1")) for t in times1]}
                                      for k in ("label_T_tag_A", "label_T_tag_B", "label_T_tag_K")}}
    for p, w, h, t in (("P1", "inv-F1", 2.0, 4.0), ("P1", "inv-F2", 2.0, 4.0), ("P2", "inv-F1", 2.0, 4.0),
                       ("P3", "inv-F1", 2.0, 4.0), ("P4", "inv-F1", 2.0, 4.0), ("P10", "inv-F1", 2.0, 4.0),
                       ("P11", "inv-F1L", 4.0, 4.0)):
        plant_rows.append(_row(p, "R", w, h, t))
    # arm 4
    g1 = worlds["inv-G1"]
    v1, x1, v2, x2 = dec(1.5), dec(2.0), dec(0.5), dec(4.0)
    n1 = v1 * x1
    y = (n1 + v2 * x2) / (v1 + v2)
    c = n1 / v1
    loss2 = RT * (n1 * num.ln(c / y) + v2 * x2 * num.ln(x2 / y))
    resident2 = RT * (v1 + 0) * y * num.phi(c / y)
    arriving2 = RT * v2 * y * num.phi(x2 / y)
    g_values = {}
    for t in (ZERO, ONE, dec(2), dec(3), dec(4)):
        if t <= 1:
            g_values[t] = {"n_T_K": ZERO, "V_K": ZERO, "supplied_T": ZERO, "H_tot": ZERO}
        elif t <= 3:
            g_values[t] = {"n_T_K": n1, "V_K": v1, "supplied_T": n1, "H_tot": ZERO}
        else:
            g_values[t] = {"n_T_K": n1 + v2 * x2, "V_K": v1 + v2, "supplied_T": n1 + v2 * x2, "H_tot": loss2}
    wobj = World("inv-G1", g1)
    ref_worlds["inv-G1"] = series_block("inv-G1", ["n_T_K", "V_K", "supplied_T", "H_tot"], sorted(g_values), g_values,
                                        lambda n, t: "E" if wobj.structural_zero(n, t == 0) else "R")
    acc5 = {k: "0" for k in ("amount", "volume_pL", "loss", "resident", "arriving")}
    events_ref["inv-G1"] = [
        {"amount": s(n1), "volume_pL": s(v1), "loss": "0", "resident": "0", "arriving": "0", "time_s": 1.0,
         "accuracy": dict(acc5), "class": {"amount": "R", "loss": "E", "volume_pL": "R"}},
        {"amount": s(v2 * x2), "volume_pL": s(v2), "loss": s(loss2), "resident": s(resident2),
         "arriving": s(arriving2), "time_s": 3.0, "accuracy": dict(acc5),
         "class": {"amount": "R", "loss": "R", "volume_pL": "R"}}]
    run = runs["inv-G1 h=1.0"]
    outs = outputs(g1, 1.0)
    ser = {k: [float(g_values[dec(t)][k]) for t in outs] for k in ("n_T_K", "V_K", "supplied_T")}
    ser["H_K"] = [float(g_values[dec(t)]["H_tot"]) for t in outs]
    events = [{"kind": "delivery", "time_s": 1.0, "volume": 1.5, "amount": {"T": float(n1)}, "loss": 0.0,
               "resident": 0.0, "arriving": 0.0},
              {"kind": "delivery", "time_s": 3.0, "volume": 0.5, "amount": {"T": float(v2 * x2)},
               "loss": float(loss2), "resident": float(resident2), "arriving": float(arriving2)}]
    table[run["name"]] = base_entry(run, g1, outs, ser, events)
    eps_V = dec(2.0) ** -10
    res_n = eps_V * dec(TRACE)
    y9 = (res_n + v1 * x1) / (eps_V + v1)
    p9 = RT * (res_n * num.ln(dec(TRACE) / y9) + v1 * x1 * num.ln(x1 / y9))
    planted["P9"] = {"inv-G1": {"loss": {"times_s": [1.0], "value": [s(p9)]}}}
    plant_rows.append(_row("P9", "E", "inv-G1", 1.0, 1.0, no_margin=True))
    g5 = worlds["inv-G5"]
    g5_values = {}
    for t in [ZERO] + [dec(x) for x in g5["outputs_s"]]:
        early = min(t, dec(2))
        late = max(ZERO, t - 2)
        n = dec(0.5) * (2 * early + 1 * late)
        V = dec(0.5) * t
        supplied_F = dec(0.5) * (early * RT * 2 * (num.ln(dec(2)) - 1) + late * RT * 1 * (num.ln(ONE) - 1))
        H = supplied_F - (F(n, V) if V > 0 else ZERO)
        g5_values[t] = {"n_T_K": n, "V_K": V, "supplied_T": n, "H_tot": H if t > 2 else ZERO}
    wobj5 = World("inv-G5", g5)
    ref_worlds["inv-G5"] = series_block("inv-G5", ["n_T_K", "V_K", "supplied_T", "H_tot"], sorted(g5_values),
                                        g5_values, lambda n, t: "E" if wobj5.structural_zero(n, t == 0) else "R")
    for name, run in runs.items():
        if run["world"] != "inv-G5":
            continue
        h = run["step"]["s"]
        outs = outputs(g5, h)
        if run["variant"]:
            outs = [t for t in outs if t >= 2.0]
        ser = {k: [float(g5_values[dec(t)][k]) for t in outs] for k in ("n_T_K", "V_K", "supplied_T")}
        ser["H_K"] = [float(g5_values[dec(t)]["H_tot"]) for t in outs]
        entry = base_entry(run, g5, outs, ser)
        if run["variant"]:
            entry["restart"] = {"time_s": 2.0, "step_index": 2, "through": "checkpoint"}
        table[name] = entry
    # arm 5
    for w in ("inv-H1", "inv-H5"):
        block = worlds[w]
        times = [ZERO] + [dec(t) for t in block["outputs_s"]]
        values = flow_reference(block, times)
        if w == "inv-H5":
            for t in times:
                for k in ("H_tot", "H_A", "H_B", "H_K"):
                    values[t][k] = ZERO
        names = ["n_T_A", "n_T_B", "n_T_K", "V_K", "supplied_T", "H_tot", "H_A", "H_B", "H_K"]
        wobj = World(w, block)
        ref_worlds[w] = series_block(w, names, times, values,
                                     lambda n, t, wobj=wobj, w=w: "E" if wobj.structural_zero(n, t == 0) else
                                     ("U" if w == "inv-H5" and n.startswith("H_") and n != "H_tot" else
                                      ("S" if n in ("H_A", "H_B", "H_K") else "R")))
        def arm5_entry(run, h, effective=None, w=w, block=block, values=values, names=names, wobj=wobj):
            outs = outputs(block, h)
            ser = {}
            k = dec(effective if effective is not None else h)
            for key in names[:-4] + ["H_A", "H_B", "H_K"]:
                column = []
                for t in outs:
                    value = values[dec(t)][key]
                    if w == "inv-H1" and key == "H_A":
                        value = value + Decimal("0.02") * k * values[dec(t)]["H_A"]
                    if w == "inv-H1" and key == "H_K":
                        value = value - Decimal("0.02") * k * values[dec(t)]["H_A"]
                    column.append(_structural(wobj, key, t, value))
                ser[key] = column
            return base_entry(run, block, outs, ser)

        for name, run in runs.items():
            if run["world"] != w:
                continue
            table[name] = arm5_entry(run, run["step"]["s"])
        if w == "inv-H1":
            extra["inv-H1 order 3 at 0.5"] = arm5_entry(runs["inv-H1 h=0.5"], 0.5, effective=1.25)
            retry = {"arm": 5, "name": "inv-H1 h=0.0625 retry", "world": "inv-H1", "heat": "exact",
                     "variant": None, "role": "judged", "step": {"s": 0.0625}, "expects": None}
            extra["inv-H1 h=0.0625 retry"] = arm5_entry(retry, 0.0625)
        if w == "inv-H1":
            planted["P5"] = {w: {"H_A": {"times_s": [float(t) for t in times],
                                         "value": [s(values[t]["H_A"] * Decimal("1.5")) for t in times]}}}
            planted["P7"] = {"%s|%r" % (w, 0.125): {
                "H_tot": {"times_s": [float(t) for t in times],
                          "value": [s(values[t]["H_tot"] * Decimal("1.01")) for t in times]},
                "H_B": {"times_s": [float(t) for t in times], "value": [s(values[t]["H_B"]) for t in times]}}}
            plant_rows.append(_row("P5", "S", w, 0.125, 8.0))
            plant_rows.append(_row("P7", "R", w, 0.125, 8.0))
    # arm 6
    j1 = worlds["inv-J1"]
    times = [ZERO] + [dec(t) for t in j1["outputs_s"]]
    values = j1_reference(j1, times)
    names = ["n_%s_%s" % (sp, i) for sp in ("T", "U") for i in ("A", "B", "K")] + ["V_K", "supplied_T",
                                                                                     "supplied_U", "H_face", "H_tot"]
    wobj = World("inv-J1", j1)
    ref_worlds["inv-J1"] = series_block("inv-J1", names, times, values,
                                        lambda n, t: "E" if wobj.structural_zero(n, t == 0) else
                                        ("S" if n.startswith("n_T_") or n in ("H_face", "H_tot") else "R"))
    for name, run in runs.items():
        if run["world"] != "inv-J1":
            continue
        h = dec(run["step"]["s"])
        outs = outputs(j1, run["step"]["s"])
        ser = {k: [] for k in names[:-2] + ["H_A", "H_B", "H_K", "H_face"]}
        for t in outs:
            v = dict(values[dec(t)])
            shift = Decimal("0.05") * h * h * bump(dec(t))
            v["n_T_A"], v["n_T_B"] = v["n_T_A"] + shift, v["n_T_B"] - shift
            levels = {k: dec(float(v[k])) for k in v if k.startswith("n_")}
            supplied = {sp: dec(float(v["supplied_%s" % sp])) for sp in ("T", "U")}
            identity = j1_identity(j1, levels, supplied, dec(float(v["V_K"])))
            router = [float(v[k]) for k in ("H_A", "H_B", "H_K")]
            v["H_face"] = identity - sum(dec(x) for x in router)
            for k in ser:
                ser[k].append(_structural(wobj, k, t, v[k]))
        table[name] = base_entry(run, j1, outs, ser)
    for h in (0.5, 0.25, 0.125):
        column = []
        for t in times:
            column.append(s(values[t]["n_T_A"] + Decimal("0.2") * dec(h) * bump(t)))
        planted.setdefault("P19", {})["inv-J1|%r" % h] = {"n_T_A": {"times_s": [float(t) for t in times],
                                                                    "value": column}}
    plant_rows.append(_row("P19", "S", "inv-J1", 0.125, 8.0))
    j0 = worlds["inv-J0"]
    V_A, V_B, PA_T = dec(2.0), dec(3.0), dec(0.125)
    j0_vals = {}
    k0 = num.two_well_rate(PA_T, V_A, V_B)
    for t in times:
        Minf = num.two_well_limit(dec(4.0), dec(1.5), V_A, V_B)
        m = Minf * (1 - exp(-k0 * t))
        j0_vals[t] = {"n_T_A": dec(4.0) - m, "n_T_B": dec(1.5) + m, "n_U_A": dec(2.0), "n_U_B": dec(1.0),
                      "n_T_K": ZERO, "n_U_K": ZERO, "V_K": ZERO, "supplied_T": ZERO, "supplied_U": ZERO,
                      "H_A": ZERO, "H_B": ZERO, "H_K": ZERO}
        j0_vals[t]["H_face"] = F(dec(4.0), V_A) + F(dec(1.5), V_B) - F(dec(4.0) - m, V_A) - F(dec(1.5) + m, V_B)
    wobj0 = World("inv-J0", j0)
    ref_worlds["inv-J0"] = series_block("inv-J0", ["n_U_A", "n_U_B", "n_T_K", "n_U_K", "V_K"], times, j0_vals,
                                        lambda n, t: "E" if wobj0.structural_zero(n, t == 0) else "R")
    for name, run in runs.items():
        if run["world"] != "inv-J0":
            continue
        outs = outputs(j0, 0.25)
        keys = ["n_T_A", "n_T_B", "n_U_A", "n_U_B", "H_face"]
        if run["variant"] is None:
            keys += ["n_T_K", "n_U_K", "V_K", "supplied_T", "supplied_U", "H_A", "H_B", "H_K"]
        ser = {}
        for k in keys:
            column = []
            for t in outs:
                v = j0_vals[dec(t)]
                if k == "H_face":
                    a, b = float(v["n_T_A"]), float(v["n_T_B"])
                    value = (F(dec(4.0), V_A) + F(dec(1.5), V_B) + F(dec(2.0), V_A) + F(dec(1.0), V_B)
                             - F(dec(a), V_A) - F(dec(b), V_B) - F(dec(2.0), V_A) - F(dec(1.0), V_B))
                    column.append(0.0 if t == 0 else float(value))
                else:
                    column.append(_structural(wobj0, k, t, v[k]))
            ser[k] = column
        table[name] = base_entry(run, j0, outs, ser)
    # arm 7: one invented pair
    pair = "inv-pair"
    w_def = {"world": {"wells": 2}, "operators": [{"id": "op-a"}, {"id": "wash-op", "events": [1.0, 2.0]}]}
    r_def = {"world": {"wells": 2}, "operators": [{"id": "op-a"}, {"id": "router-op", "portions": [3.0]}]}
    shared = {"state_n": "a" * 64, "rows": "b" * 64, "ledger_energy": "c" * 64}
    meanings = ["latest_sample", "latest_supply", "latest_heat", "cumulative_sample", "cumulative_supply",
                "cumulative_heat", "cumulative_sample_free_energy", "cumulative_buffer_free_energy"]
    w_dig = dict(shared, **{"wash_%s" % m: hashlib.sha256(m.encode()).hexdigest() for m in meanings})
    w_dig["wash_magnitude"] = "d" * 64
    r_dig = dict(shared, **{"router_%s" % m: hashlib.sha256(("r" + m).encode()).hexdigest() for m in meanings})
    r_dig["router_meta"] = "e" * 64
    for m in meanings:
        digest = hashlib.sha256(("mapped " + m).encode()).hexdigest()
        w_dig["mapped:%s" % m] = r_dig["mapped:%s" % m] = digest
    for side, definition, digests, op in (("wash", w_def, w_dig, WASH), ("router", r_def, r_dig, ROUTER)):
        name = "%s %s" % (pair, side)
        run = {"arm": 7, "name": name, "world": pair, "heat": "exact", "variant": None, "role": "judged",
               "step": {"s": 0.5}}
        entry = base_entry(run, {"end_s": 4.0}, [0.0], {})
        entry.update(inputs={}, operators=sorted(BASE_OPS + [op]), definition=definition, digests=digests,
                     heat_id="", steps=8)
        table[name] = entry
    takeover = {"kind": "liquid-routing takeover map, version 2", "pairs": {pair: {
        "definition_paths": {"wash": ["/operators/1"], "router": ["/operators/1"]},
        "records": {m: {"wash": "wash_%s" % m, "router": "router_%s" % m, "index": None} for m in meanings},
        "both_differ": {}, "wash_only": {"wash_magnitude": {"reason": "a rounding scale", "record": True}},
        "router_only": {"router_meta": "identity metadata"}}}}
    # the reference file
    reference = {"kind": "liquid-routing reference, version 1", "arm": 0,
                 "inputs_sha256": None, "constants": {"N_A": "6.02214076e23", "k_B": "1.380649e-23"},
                 "worlds": ref_worlds, "cases": cases, "events": events_ref, "plants": plant_rows,
                 "planted_series": planted, "plants_reported": reported,
                 "checks": [{"name": "synthetic", "residual": "0", "bound": "1", "passes": True}],
                 "reported": [], "provenance": {"revision": "synthetic", "sha256_of_this_file_excluded": True}}
    paths = {}
    paths["inputs"] = _write(directory, "inputs_invented.json", inputs)
    reference["inputs_sha256"] = _sha(paths["inputs"])
    os.makedirs(os.path.join(directory, "references"), exist_ok=True)
    paths["references"] = os.path.join(directory, "references")
    _write(paths["references"], "reference_invented.json", reference)
    note = {"kind": "liquid-routing registered strings, version 1", "revision": REVISION, "lift_revision": LIFT,
            "ids": {"solver": SOLVER, "router": ROUTER, "wash": WASH},
            "operators": {n: e["operators"] for n, e in table.items()},
            "heat_ids": {n: e["heat_id"] for n, e in table.items() if runs.get(n, {}).get("arm", 7) != 7},
            "ledgers": {"energy": "pJ", "local": "fmol", "charge": "C"},
            "pairs": {pair: sjson.canonical_sha256(w_def)}}
    paths["note"] = _write(directory, "registered_strings_rehearsal.json", note)
    paths["map"] = _write(directory, "takeover_map_rehearsal.json", takeover)
    paths["tables"] = write_table(directory, "table-rehearsal", 0, table)
    paths["table"] = table
    paths["extra"] = extra
    return paths


def _structural(world, key, t, value):
    if world.structural_zero(key, t == 0):
        return 0.0
    return float(value)


def _row(plant, cls, world, step, time, heat=None, no_margin=False):
    row = {"plant": plant, "check": cls, "class": cls, "world": world, "time_s": time, "step_s": step,
           "honest": "1", "planted": "2", "distance": "1", "expected_tolerance": "0" if no_margin else "0.001",
           "margin": None if no_margin else "1000", "no_margin": no_margin}
    if heat is not None:
        row["heat"] = heat
    return row


def _write(directory, name, obj):
    path = os.path.join(directory, name)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, sort_keys=True, indent=1)
    return path


def _sha(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def write_table(directory, folder, arm, runs, missing=(), sums=True, extra=None):
    path = os.path.join(directory, folder)
    os.makedirs(path, exist_ok=True)
    for name in os.listdir(path):
        os.remove(os.path.join(path, name))
    obj = {"kind": "liquid-routing engine table, version 1", "arm": arm, "runs": runs, "missing": list(missing),
           "units": {"amount": "fmol", "volume": "pL", "energy": "pJ", "time": "s"}}
    if extra:
        obj.update(extra)
    name = "table_arm%d.json" % arm
    file_path = _write(path, name, obj)
    if sums:
        with open(os.path.join(path, "SHA256SUMS"), "w", encoding="utf-8") as handle:
            handle.write("%s  %s\n" % (_sha(file_path), name))
    return path
