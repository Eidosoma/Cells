"""FR-38 v3 code-blind references: the invented worlds (SPEC.md §12; reading 1, item 3).

Each invented world keeps its family's shape, block for block and key for key (so the builder's
rehearsal can run it), and replaces every volume, rate, dwell, fraction, start, window, event
time, sample time and horizon by a value of its own. Each grid holds 61 outputs. Every window
bound, event, restart, sample and output time is a multiple of 2 s, and t1, t2, t_e and ts are
outputs of even index. The chains' structure (L, m, speed, the draws and releases, N's
saturation), the residue potentials and the coupling stoichiometries are the shape and stay.

`invented_inputs(registered)` returns the whole file, in inputs.json's schema, with the runs'
plant changes moved to the invented windows and event.
"""

from __future__ import annotations

import copy

TRACE_MM = 1e-12


def _mm(V, mM):
    return {"fmol": V * mM, "from": {"mM": mM}}


def _copies(copy_fmol, n):
    return {"fmol": n * copy_fmol, "from": {"copies": n}}


def _rate(stated_num, stated_den=None):
    if stated_den is None:
        return {"stated": repr(float(stated_num)), "value": float(stated_num)}
    return {"stated": f"{stated_num}/{stated_den}", "value": stated_num / stated_den}


def _starts(block, place, V, given, copy_fmol):
    """Every row of the place: the given starts, every other row at the trace."""
    out = {}
    for row in sorted(block["starts"][place]):
        if row in given:
            kind, val = given[row]
            out[row] = _copies(copy_fmol, val) if kind == "copies" else _mm(V, val)
        elif row in ("K", "Y"):
            out[row] = _mm(V, 150.0)
        else:
            out[row] = _mm(V, TRACE_MM)
    return out


def invent_A(reg, copy_fmol):
    b = copy.deepcopy(reg)
    vol = {"cell_0": 0.9, "cell_1": 1.6, "space_0": 0.6, "bath_0": 1.5}
    for q, V in vol.items():
        b["places"][q]["volume_pL"] = V
    ch = b["chains"]
    ch["tx_a"].update(k_I_per_mM_s=1500.0, template_copies=2)
    ch["tx_a"]["release"].update(durable_fraction=0.55, dwell_s=700.0, initial_copies=40)
    ch["tx_b"].update(k_I_per_mM_s=1300.0, template_copies=1)
    ch["tx_b"]["release"].update(durable_fraction=0.3, dwell_s=900.0, initial_copies=30)
    b["pools"]["pol_a"]["machines_copies"] = 5000
    b["pools"]["pol_b"]["machines_copies"] = 7000
    b["degradations"]["deg_R_a"]["k_per_s"] = _rate(1, 1700)
    b["degradations"]["deg_R_s_a"]["k_per_s"] = _rate(1, 500)
    b["degradations"]["deg_R_b"]["k_per_s"] = _rate(1, 2100)
    b["degradations"]["deg_R_s_b"]["k_per_s"] = _rate(1, 450)
    b["outside_degradations"]["deg_R_o"]["k_per_s"] = _rate(1, 900)
    b["exports"]["exp_a"]["k_E_per_s"] = _rate(1, 1100)
    b["exports"]["exp_a"]["saturation_mM"] = {"N": 0.07}
    b["exports"]["exp_b"]["k_E_per_s"] = _rate(1, 700)
    b["exports"]["exp_b"]["saturation_mM"] = {"Z": 0.25}
    b["species"]["Zp"]["standard_mu_RT"] = -7.0
    b["starts"]["cell_0"] = _starts(reg, "cell_0", vol["cell_0"], {
        "N": ("mM", 1.3), "M": ("mM", 0.05), "Pi": ("mM", 3.0), "R": ("copies", 15), "R_s": ("copies", 8)},
        copy_fmol)
    b["starts"]["cell_1"] = _starts(reg, "cell_1", vol["cell_1"], {
        "N": ("mM", 1.9), "M": ("mM", 0.11), "Pi": ("mM", 5.0), "R": ("copies", 22), "R_s": ("copies", 9),
        "Z": ("mM", 0.8), "Zp": ("mM", 0.6)}, copy_fmol)
    b["starts"]["space_0"] = _starts(reg, "space_0", vol["space_0"], {}, copy_fmol)
    b["starts"]["bath_0"] = _starts(reg, "bath_0", vol["bath_0"], {}, copy_fmol)
    tpl = b["templates"]["T_a"]
    tpl["starts_fmol"] = _starts(reg, "cell_0", vol["cell_0"], {
        "N": ("mM", 1.4), "M": ("mM", 0.06), "Pi": ("mM", 3.3), "R": ("copies", 4), "R_s": ("copies", 2)},
        copy_fmol)
    tpl["rates"] = {"deg_R_a": _rate(1, 1300), "deg_R_s_a": _rate(1, 400), "exp_a": _rate(1, 800),
                    "tx_a": {"stated": "2200.0", "value": 2200.0}}
    b["replacements"] = [{"generation": 1, "slot": "cell_0", "template": "T_a", "time_s": 1440.0}]
    b["windows"] = {"w1": {"from_s": 240.0, "to_s": 840.0}, "w2": {"from_s": 2040.0, "to_s": 2640.0}}
    b["samples"] = {"w1": {"t2_s": 840.0, "ts_s": [1080.0, 1440.0, 2160.0, 3000.0]},
                    "w2": {"t2_s": 2640.0, "ts_s": [3120.0, 3600.0]}}
    for c in b["cohorts"]:
        c["t2_s"] = b["samples"][c["window"]]["t2_s"]
        c["ts_s"] = list(b["samples"][c["window"]]["ts_s"])
    b["grid"].update(horizon_s=3600.0, output_every_s=60.0, outputs=61)
    b["restart"] = {"checkpoint_s": 2640.0}
    b["potentials"] = "invented: residue potential within the sheet's section 3.3 range"
    return b


def invent_C(reg, copy_fmol):
    b = copy.deepcopy(reg)
    vol = {"cell_0": 2.0, "space_0": 0.45, "bath_0": 1.6}
    for q, V in vol.items():
        b["places"][q]["volume_pL"] = V
    tx = b["chains"]["tx"]
    tx.update(k_I_per_mM_s=1800.0, template_copies=2)
    tx["release"].update(durable_fraction=0.7, dwell_s=400.0, initial_copies=35)
    b["pools"]["pol"]["machines_copies"] = 6000
    b["degradations"]["deg_R"]["k_per_s"] = _rate(1, 1300)
    b["degradations"]["deg_R_s"]["k_per_s"] = _rate(1, 350)
    b["outside_degradations"]["deg_R_o"]["k_per_s"] = _rate(1, 150)
    b["exports"]["exp"]["k_E_per_s"] = _rate(1, 600)
    b["exports"]["exp"]["saturation_mM"] = {"Z": 0.5}
    b["species"]["Zp"]["standard_mu_RT"] = -2.2
    b["starts"]["cell_0"] = _starts(reg, "cell_0", vol["cell_0"], {
        "N": ("mM", 1.4), "M": ("mM", 2.0e-3), "Pi": ("mM", 3.6), "R": ("copies", 18), "R_s": ("copies", 6),
        "Z": ("mM", 1.5), "Zp": ("mM", 1.0)}, copy_fmol)
    b["starts"]["space_0"] = _starts(reg, "space_0", vol["space_0"], {"M": ("mM", 1.0e-3)}, copy_fmol)
    b["starts"]["bath_0"] = _starts(reg, "bath_0", vol["bath_0"], {}, copy_fmol)
    b["windows"] = {"win": {"from_s": 240.0, "to_s": 600.0}}
    b["samples"] = {"win": {"t2_s": 600.0, "ts_s": [900.0, 1200.0, 1500.0, 1800.0]}}
    for c in b["cohorts"]:
        c["t2_s"] = 600.0
        c["ts_s"] = [900.0, 1200.0, 1500.0, 1800.0]
    b["grid"].update(horizon_s=1800.0, output_every_s=30.0, outputs=61)
    b["potentials"] = "invented: synthetic residue potential, outside the sheet's section 3.3 range"
    return b


def steady_start(block, constants, L=1080, v=45.0):
    """LAWS.md §8's near-steady hold and R at the start's state, for an invented D (rounded)."""
    import math
    c = constants
    ch = block["chains"]["tx"]
    V = block["places"]["cell_0"]["volume_pL"]
    copy_fmol = c["copy_fmol"]
    st = block["starts"]["cell_0"]
    cN, cPi = st["N"]["fmol"] / V, st["Pi"]["fmol"] / V
    mu = lambda s, cc: block["species"][s]["standard_mu_RT"] + math.log(cc / 1000.0)
    mures = block["species"]["R"]["standard_mu_RT"] / L
    x_tx = mures + 2 * mu("Pi", cPi) - mu("N", cN)
    phi = cN / (ch["saturation_mM"]["N"] + cN) * (1 - math.exp(x_tx))
    lam = ch["k_I_per_mM_s"] * ch["template_copies"] * copy_fmol / V
    M_pol = block["pools"]["pol"]["machines_copies"] * copy_fmol
    tau_c = L / (v * phi)
    J = lam * M_pol / (1 + lam * tau_c)
    tau, p = ch["release"]["dwell_s"], ch["release"]["durable_fraction"]
    H0 = J * tau / copy_fmol
    # R(0) solves R = p J / k_net(R); iterate on the affinities at the start's monomers
    R = p * J / (1.0 / 2000.0)
    for _ in range(50):
        cR = R / V
        knet = 0.0
        for rid, d in block["degradations"].items():
            if d["row"] != "R":
                continue
            m = d["monomer"]
            y = mu(m, st[m]["fmol"] / V) - mures - math.log(cR / 1000.0) / L
            knet += d["k_per_s"]["value"] * (1 - math.exp(y))
        R = p * J / knet
    return int(round(H0)), round(R / copy_fmol, 1)


def invent_D(reg, constants):
    copy_fmol = constants["copy_fmol"]
    b = copy.deepcopy(reg)
    vol = {"cell_0": 0.8, "bath_0": 0.9}
    for q, V in vol.items():
        b["places"][q]["volume_pL"] = V
    tx = b["chains"]["tx"]
    tx.update(k_I_per_mM_s=1200.0, template_copies=2)
    tx["release"].update(durable_fraction=0.5, dwell_s=600.0)
    b["pools"]["pol"]["machines_copies"] = 7000
    b["degradations"]["deg_R_a"]["k_per_s"] = _rate(1, 2500)
    b["degradations"]["deg_R_b"]["k_per_s"] = _rate(1, 1100)
    b["starts"]["cell_0"] = _starts(reg, "cell_0", vol["cell_0"], {
        "N": ("mM", 2.0), "M": ("mM", 1.0e-3), "M2": ("mM", 2.0e-3), "Pi": ("mM", 3.2),
        "R": ("copies", 10), "R_s": ("copies", 20)}, copy_fmol)
    b["starts"]["bath_0"] = _starts(reg, "bath_0", vol["bath_0"], {}, copy_fmol)
    H0, R0 = steady_start(b, constants)
    tx["release"]["initial_copies"] = H0
    b["starts"]["cell_0"]["R"] = _copies(copy_fmol, R0)
    b["steady_start"] = {"H0_copies": H0, "R0_copies": R0, "rule": reg["steady_start"]["rule"]}
    b["windows"] = {"win": {"from_s": 300.0, "to_s": 720.0}}
    b["samples"] = {"win": {"t2_s": 720.0, "ts_s": [1020.0, 1380.0, 1800.0]}}
    for c in b["cohorts"]:
        c["t2_s"] = 720.0
        c["ts_s"] = [1020.0, 1380.0, 1800.0]
    b["grid"].update(horizon_s=1800.0, output_every_s=30.0, outputs=61)
    b["potentials"] = "invented: synthetic residue potential, outside the sheet's section 3.3 range"
    return b


def invented_inputs(registered):
    inv = copy.deepcopy(registered)
    cf = registered["constants"]["copy_fmol"]
    inv["families"]["A"] = invent_A(registered["families"]["A"], cf)
    inv["families"]["C"] = invent_C(registered["families"]["C"], cf)
    inv["families"]["D"] = invent_D(registered["families"]["D"], registered["constants"])
    w = inv["families"]["A"]["windows"]
    for run in inv["runs"]:
        if run["name"] == "Pa1":
            run["change"]["schedule"] = [
                {"label": "cell_0-g0-tx_a", "time": 0.0},
                {"label": "cell_0-g0-tx_a-w1", "time": w["w1"]["from_s"]},
                {"label": "cell_0-g0-tx_a", "time": w["w1"]["to_s"]},
                {"label": "cell_0-g0-tx_a-w2", "time": w["w2"]["from_s"]},
                {"label": "cell_0-g0-tx_a", "time": w["w2"]["to_s"]},
            ]
        if run["name"] == "A restart":
            run["variant"] = ("part 1 runs A at 0.5 s from 0 to 2640 s and writes the checkpoint; part 2 "
                              "loads it in a second process and runs to 3600 s")
    inv["governs"] = "the invented worlds of the code-blind references (SPEC.md section 12; reading 1, item 3)"
    return inv


# CRITERIA.md §9's groups, for the record of how each invented world differs
def groups(block):
    import math
    out = {}
    kf = None
    for rid, d in block["degradations"].items():
        if d["row"] == "R":
            kf = d["k_per_s"]["value"] if kf is None else kf
    k_f = kf
    ex = block["exports"]
    if ex:
        e0 = list(ex.values())[0]
        out["k_E/k_f"] = e0["k_E_per_s"]["value"] / k_f
        cell, node = e0["cell"], e0["node"]
        out["V_o/V_c"] = block["places"][node]["volume_pL"] / block["places"][cell]["volume_pL"]
        weak = [e for e in ex.values() if "Z" in e["coupling"]]
        if weak:
            e = weak[0]
            st = block["starts"][e["cell"]]
            V = block["places"][e["cell"]]["volume_pL"]
            a = block["species"]["Zp"]["standard_mu_RT"] + math.log(st["Zp"]["fmol"] / st["Z"]["fmol"])
            out["|a| of the weak coupling"] = abs(a)
    for od in block["outside_degradations"].values():
        out["k_o/k_f"] = od["k_per_s"]["value"] / k_f
    ch = list(block["chains"].values())[0]
    out["tau k_f"] = ch["release"]["dwell_s"] * k_f
    w = list(block["windows"].values())[0]
    out["(t2 - t1) k_f"] = (w["to_s"] - w["from_s"]) * k_f
    if block["replacements"]:
        out["t_e k_f"] = block["replacements"][0]["time_s"] * k_f
    cf = 1.6605390671738468e-09
    V = block["places"][ch["cell"]]["volume_pL"]
    pool = block["pools"][ch["pool"]]["machines_copies"] * cf
    out["k_I c_T M_pol tau"] = ch["k_I_per_mM_s"] * ch["template_copies"] * cf / V * pool * ch["release"]["dwell_s"]
    return out
