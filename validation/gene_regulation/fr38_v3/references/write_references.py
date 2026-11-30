"""FR-38 v3 code-blind references: the writer.

Usage (from this folder; BLAS pinned to one thread):

    python write_references.py --inputs ../spec/inputs.json --out out
    python write_references.py --inputs out/invented_inputs.json --out out --invented

Writes reference_<family>.json (or reference_invented_<family>.json) per family, by SPEC.md §11,
and the run times into <out>/run_times.json (a sidecar the bitwise check excludes). With
--quick it runs the primary method only and prints the plants' sizing and the class check,
writing nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from decimal import getcontext

import numpy as np

import refclass
import refmodel
import refplants
import refread
import refsolve

WRITER_VERSION = "fr38-v3-references 1"
LD = np.longdouble
SAFETY = 4.0
METHODS = {
    "primary": ("GBS", 10, 5.0),
    "refined": ("GBS", 10, 2.5),
    "second": ("GL", 8, 5.0),
}
REPORTED_PREFIXES = ("C@", "W@", "H_tx@", "H_rel@", "H_deg@", "H_exp@", "G_rem@")
REPORTED_NAMES = ("G_minus_G0", "G_out", "G_in")
HEAT_PREFIXES = ("H_tx@", "H_rel@", "H_deg@", "H_exp@")
FINDINGS = []


def finding(msg):
    FINDINGS.append(msg)
    print("FINDING:", msg, flush=True)


def make_method(spec):
    kind, order, step = spec
    if kind == "GBS":
        return refsolve.GBS(order, LD), step
    return refsolve.GaussLegendre(order, LD), step


# ---------------------------------------------------------------------------------------------
# solving
# ---------------------------------------------------------------------------------------------
def solve_family(fam, block, constants, runs, which):
    honest0 = refmodel.World(block, constants, dtype=LD)
    groups = refplants.label_groups(fam, runs, honest0)
    worlds = {"main": refmodel.World(block, constants, dtype=LD, label_groups=groups)}
    if fam == "D":
        worlds["rate0"] = refmodel.World(block, constants, dtype=LD, variant="rate0")
        worlds["Pd1"] = refmodel.World(block, constants, dtype=LD, variant="rate0",
                                       zero_rate_k=refplants.PD1_RATE)
        worlds["Pd5"] = refmodel.World(block, constants, dtype=LD, variant="Pd5")
    sols, observers, timing, counts = {}, {}, {}, {}
    for wname, w in worlds.items():
        methods = which if wname == "main" else ("primary",)
        for mname in methods:
            meth, step = make_method(METHODS[mname])
            obs = refread.Observer(w) if mname == "primary" else None
            t0 = time.perf_counter()
            sol = refsolve.run(w, meth, step, observer=obs)
            timing[f"{wname}/{mname}"] = time.perf_counter() - t0
            info = dict(calls=sol["calls"])
            if isinstance(meth, refsolve.GaussLegendre):
                info.update(steps=meth.steps, iterations=meth.iters, max_iterations=meth.max_used,
                            stalls=meth.stalls, worst_stall_over_tol=meth.worst_stall)
            counts[f"{wname}/{mname}"] = info
            sols[(wname, mname)] = sol
            if obs is not None:
                observers[wname] = obs.result()
            print(f"  {fam} {wname} {mname}: {timing[f'{wname}/{mname}']:.1f} s, {info}", flush=True)
    return worlds, sols, observers, timing, counts


# ---------------------------------------------------------------------------------------------
# entries
# ---------------------------------------------------------------------------------------------
def f64(x):
    return float(np.float64(x))


def value_and_accuracy(P, R, S):
    """Published float64 values and accuracies, from the three solves (long double)."""
    P = np.asarray(P, dtype=LD)
    v64 = P.astype(np.float64)
    rnd = np.abs(v64.astype(LD) - P)
    if R is None:
        diff = np.zeros_like(P)
    else:
        diff = np.maximum(np.abs(P - np.asarray(R, dtype=LD)), np.abs(P - np.asarray(S, dtype=LD)))
    acc = LD(SAFETY) * diff + rnd
    a64 = acc.astype(np.float64)
    a64 = np.where(a64.astype(LD) < acc, np.nextafter(a64, np.inf), a64)
    return v64, a64, diff


def status_of(name):
    if name.startswith(REPORTED_PREFIXES) or name in REPORTED_NAMES:
        return "reported"
    return "judged"


def scales(world, names, v64):
    """READOUTS.md §4's scale of each series, from the published values."""
    dt = world.dt
    out = {}
    heat_names = [n for n in names if n.startswith(HEAT_PREFIXES)]
    heat = 0.0
    if heat_names:
        tot = np.zeros(len(v64[heat_names[0]]))
        for n in heat_names:
            tot = tot + np.abs(v64[n])
        heat = float(np.max(tot))
    for n in names:
        if n.startswith("label_"):
            row_place = n[len("label_"):].split("/", 1)[0]
            out[n] = float(np.max(np.abs(v64["n_" + row_place])))
        elif n.startswith("removed_H@"):
            rid = n[len("removed_H@"):].split("/", 1)[0]
            out[n] = float(np.max(np.abs(v64["H@" + rid])))
        elif n.startswith("removed_"):
            row_place = n[len("removed_"):].split("/", 1)[0]
            out[n] = float(np.max(np.abs(v64["n_" + row_place])))
        elif n.startswith(HEAT_PREFIXES):
            out[n] = heat
        elif n == "G_minus_G0":
            out[n] = heat + g_scale(world, v64)
        elif _is_generation(n):
            base = n.rsplit("/g", 1)[0]
            out[n] = float(np.max(np.abs(v64[base])))
        else:
            out[n] = float(np.max(np.abs(v64[n])))
    return out


def _is_generation(n):
    import re
    return bool(re.search(r"/g\d+$", n)) and not n.startswith(("label_", "removed_"))


def g_scale(world, v64):
    """READOUTS.md §4: max over the outputs of the moving rows' terms, and of the chains'."""
    RT = float(world.RT)
    T = len(v64["G_minus_G0"])
    rows = np.zeros(T)
    for (r, q) in world.rows:
        n = v64[f"n_{r}@{q}"]
        V = float(world.vol[q])
        c0 = float(world.c0)
        mu = float(world.mu0[r])
        rows = rows + n * RT * (abs(mu) + np.abs(np.log(n / (V * c0))) + 1.0)
    chains = np.zeros(T)
    for i, c in enumerate(world.chains):
        chains = chains + RT * abs(float(world.ch_mures[i])) * (
            v64[f"W@{c}"] + world.ch_L[i] * v64[f"H@{world.rel_ids[i]}"])
    return float(np.max(rows)) + float(np.max(chains))


def build_series_block(fam, run, world, struct, times, serP, serR, serS, names, checks_zero):
    v64, acc, diffs = {}, {}, {}
    for n in names:
        v, a, d = value_and_accuracy(serP[n], serR[n] if serR else None, serS[n] if serS else None)
        v64[n], acc[n], diffs[n] = v, a, d
    sc = scales(world, names, v64)
    block = {}
    largest_diff = {}
    for n in names:
        cls, vals, accs = [], [], []
        for it, t in enumerate(times):
            P = serP[n][it]
            if struct.constant(n, t):
                exact_zero = (P == 0) and (serR is None or (serR[n][it] == 0 and serS[n][it] == 0))
                if not exact_zero:
                    finding(f"{run}: {n} at t={t} is classed constant by SPEC.md §8 but the model "
                            f"gives {float(P)!r}")
                cls.append("constant")
                vals.append(0.0)
                accs.append(None)
            else:
                if P == 0 and checks_zero:
                    finding(f"{run}: {n} at t={t} is classed stepped by SPEC.md §8 but the model "
                            f"is exactly zero")
                cls.append("stepped")
                vals.append(f64(v64[n][it]))
                accs.append(float(acc[n][it]))
        block[n] = {"class": cls, "value": vals, "accuracy": accs, "scale": sc[n], "status": status_of(n)}
        if serR is not None:
            largest_diff[n] = float(np.max(np.abs(np.asarray(serP[n], dtype=LD) - np.asarray(serS[n], dtype=LD))))
        if status_of(n) == "judged":
            for it in range(len(times)):
                if cls[it] == "stepped" and accs[it] > 1e-11 * sc[n]:
                    finding(f"{run}: {n} at t={times[it]} accuracy {accs[it]!r} above 1e-11 x scale {sc[n]!r}")
    return block, v64, sc, largest_diff


def stepped_entry(P, R, S):
    v, a, d = value_and_accuracy(np.array([P], dtype=LD), None if R is None else np.array([R], dtype=LD),
                                 None if S is None else np.array([S], dtype=LD))
    return {"class": "stepped", "value": f64(v[0]), "accuracy": float(a[0])}, a[0]


def cohort_count(ser, cohort, it):
    return sum((ser[f"label_{cohort['row']}@{q}/{cohort['label']}"][it] for q in cohort["places"]), LD(0))


def route2_scale(world, cohort, v64):
    ci = world.chains.index(cohort["chain"])
    rid = world.rel_ids[ci]
    fate = cohort["fate"]
    key = f"int_Q@{rid}/{fate}/g{cohort['generation']}"
    if key not in v64:
        key = f"int_Q@{rid}/{fate}"
    return float(np.max(np.abs(v64[key])))


def survival_and_route2(world, struct, block, times, serP, serR, serS, v64, run):
    surv, r2 = [], []
    for cohort in block["cohorts"]:
        f = cohort["row"]
        T = len(times)
        tot = np.zeros(T)
        for q in cohort["places"]:
            tot = tot + v64[f"n_{f}@{q}"]
        count_scale = float(np.max(tot))
        t2 = float(cohort["t2_s"])
        i2 = times.index(t2)
        c2 = struct.cohort_constant(cohort, t2)

        def counts(it):
            P = cohort_count(serP, cohort, it)
            R = cohort_count(serR, cohort, it) if serR else None
            S = cohort_count(serS, cohort, it) if serS else None
            return P, R, S

        P2, R2, S2 = counts(i2)
        for ts in cohort["ts_s"]:
            ts = float(ts)
            its = times.index(ts)
            cs = struct.cohort_constant(cohort, ts)
            Ps, Rs, Ss = counts(its)
            for flag, P in ((c2, P2), (cs, Ps)):
                if flag and P != 0:
                    finding(f"{run}: survival {cohort['name']} count classed constant but nonzero")
            if c2:
                a2 = {"class": "constant", "value": 0.0, "accuracy": None}
            else:
                a2, acc2 = stepped_entry(P2, R2, S2)
            if cs:
                a_s = {"class": "constant", "value": 0.0, "accuracy": None}
            else:
                a_s, accs = stepped_entry(Ps, Rs, Ss)
            if c2:
                ratio = None
            elif cs:
                ratio = {"class": "constant", "value": 0.0, "accuracy": None}
            else:
                r = Ps / P2
                acc_r = (accs + abs(r) * acc2) / (P2 - acc2)
                r64 = np.float64(r)
                acc_r = acc_r + abs(LD(r64) - r)
                a64 = np.float64(acc_r)
                if LD(a64) < acc_r:
                    a64 = np.nextafter(a64, np.inf)
                ratio = {"class": "stepped", "value": float(r64), "accuracy": float(a64)}
                if float(a64) > 1e-11:
                    finding(f"{run}: survival ratio {cohort['name']} at {ts} accuracy {float(a64)!r} above 1e-11")
            for e in (a2, a_s):
                if e["class"] == "stepped" and e["accuracy"] > 1e-11 * count_scale:
                    finding(f"{run}: survival count {cohort['name']} accuracy above 1e-11 x scale")
            surv.append({"cohort": cohort["name"], "t2_s": t2, "ts_s": ts, "alive_t2": a2,
                         "alive_ts": a_s, "ratio": ratio, "scale": count_scale})
            sc2 = route2_scale(world, cohort, v64)
            for q in list(cohort["places"]) + ["total"]:
                if q == "total":
                    P, R, S = counts(its)
                else:
                    nm = f"label_{f}@{q}/{cohort['label']}"
                    P = serP[nm][its]
                    R = serR[nm][its] if serR else None
                    S = serS[nm][its] if serS else None
                if cs:
                    if P != 0:
                        finding(f"{run}: route2 {cohort['name']}@{q} classed constant but nonzero")
                    e = {"class": "constant", "value": 0.0, "accuracy": None}
                else:
                    e, acc = stepped_entry(P, R, S)
                    if e["accuracy"] > 1e-11 * sc2:
                        finding(f"{run}: route2 {cohort['name']}@{q} accuracy above 1e-11 x scale")
                r2.append(dict(cohort=cohort["name"], ts_s=ts, place=q, scale=sc2, **e))
    return surv, r2


# ---------------------------------------------------------------------------------------------
# the plants (SPEC.md §10), sized by CRITERIA.md §6.4
# ---------------------------------------------------------------------------------------------
def plants_block(fam, block, runs, worlds, sols, times, ser, v64, sc, struct, S_h, N_out):
    pl = []
    sizing = []
    w = worlds["main"]
    label_names = [n for n in ser if n.startswith("label_")]
    if fam == "A":
        gser = {gi: refread.series(w, sols[("main", "primary")], group=gi) for gi in (1, 2)}
        pl += refplants.entries_from_series("Pa1", "A", label_names, times, ser, gser[1], sc, S_h, struct)
        # Pa2's catch is E3, over every output
        pl += refplants.entries_from_series("Pa2", "A reordered", label_names, times, ser, gser[2], sc, S_h)
        ev = w.events[0]
        slot, gen = ev["slot"], int(ev["generation"])
        replaced = [c for i, c in enumerate(w.chains) if w.ch_cell[i] == slot]
        target = refmodel.label_name(slot, gen, replaced[0])
        rec_names = [n for n in ser if n.startswith("removed_")]
        planted = {}
        for n in rec_names:
            if n.startswith("removed_H@"):
                planted[n] = ser[n]                       # the hold's record is unchanged (reading 1)
            else:
                row_place, lbl = n[len("removed_"):].split("/", 1)
                row = row_place.split("@")[0]
                planted[n] = ser[f"replaced_removed_{row}@{slot}"] if lbl == target else \
                    np.zeros(len(times), dtype=LD)
        pl += refplants.entries_from_series("Pa3", "A", rec_names, times, ser, planted, sc, S_h, struct)
        t_e = float(ev["time_s"])
        g1 = [n for n in ser if n.endswith(f"/g{gen}") and not n.startswith(("label_", "removed_"))]
        planted = {}
        for n in g1:
            base = n.rsplit("/g", 1)[0]
            planted[n] = np.array([ser[base][it] if t > t_e else LD(0) for it, t in enumerate(times)], dtype=LD)
        pl += refplants.entries_from_series("Pa4", "A", g1, times, ser, planted, sc, S_h, struct)
        for p, rule in (("Pa1", "C2 on labels, 1e-7"), ("Pa3", "C2 on removal records, 1e-7"),
                        ("Pa4", "C2 on generation counters, 1e-8")):
            sizing.append(refplants.summarize(pl, p, rule))
        # Pa2's catch is E3: its labels against rho_R at kappa_R's ceiling
        rho = refplants.CEILING["kappa_R"] * refplants.EPS * S_h
        for e in pl:
            if e["plant"] == "Pa2":
                e["_threshold"] = rho
                e["_margin"] = e["relative_distance"] / rho
        sizing.append(refplants.summarize(pl, "Pa2", "E3 on labels against rho_R at the ceiling"))
    elif fam == "C":
        gser = {gi: refread.series(w, sols[("main", "primary")], group=gi) for gi in (1, 2, 3)}
        both = [n for n in label_names if n.split("@")[1].split("/")[0] in ("cell_0", "space_0")]
        node = [n for n in label_names if n.split("@")[1].split("/")[0] == "space_0"]
        pl += refplants.entries_from_series("Pc1", "C", both, times, ser, gser[1], sc, S_h, struct)
        pl += refplants.entries_from_series("Pc2", "C", both, times, ser, gser[2], sc, S_h, struct)
        pl += refplants.entries_from_series("Pc4", "C", node, times, ser, gser[3], sc, S_h, struct)
        pl += route2_plant("Pc3", "C", w, block, ser, sc, v64, times, S_h, N_out, struct, beta_zero=True)
        for p, rule in (("Pc1", "C2 on labels, 1e-7"), ("Pc2", "C2 on labels, 1e-7"),
                        ("Pc4", "C2 on labels at the node, 1e-7"), ("Pc3", "C2 on route 2, 3 g + rounding")):
            sizing.append(refplants.summarize(pl, p, rule))
    elif fam == "D":
        ser0 = refread.series(worlds["rate0"], sols[("rate0", "primary")])
        ser1 = refread.series(worlds["Pd1"], sols[("Pd1", "primary")])
        names = ["int_D@deg_R_s", "H_deg@deg_R_s", "n_R_s@cell_0", "label_R_s@cell_0/resyn"]
        sc1 = dict(sc)
        sc1["int_D@deg_R_s"] = float(np.max(np.abs(np.asarray(ser0["int_D@deg_R_s"], dtype=np.float64))))
        sc1["H_deg@deg_R_s"] = sc[[n for n in sc if n.startswith("H_deg@")][0]]
        # Pd1's catch is C1, over every output
        pd1 = refplants.entries_from_series("Pd1", "D rate0", names, times, ser0, ser1, sc1, S_h)
        pl += pd1
        pl += route2_plant("Pd3", "D", w, block, ser, sc, v64, times, S_h, N_out, struct,
                           K_override={"deg_R_b": 0.0}, only="tx/g0/win/durable")
        planted = {"int_D_row@R@cell_0": ser["int_D@deg_R_a"]}
        pl += refplants.entries_from_series("Pd4", "D", ["int_D_row@R@cell_0"], times, ser, planted, sc, S_h,
                                            struct)
        ser5 = refread.series(worlds["Pd5"], sols[("Pd5", "primary")])
        names5 = ["n_R@cell_0", "n_M@cell_0", "n_M2@cell_0", "int_D@deg_R_a", "int_D@deg_R_b"] + \
                 [n for n in label_names if n.startswith("label_R@")]
        pl += refplants.entries_from_series("Pd5", "D", names5, times, ser, ser5, sc, S_h, struct)
        pl += survival_plant(w, block, ser, times, S_h, struct)
        sizing.append(dict(plant="Pd1", rule="C1 (no sizing)", entries=4))
        for p, rule in (("Pd3", "C2 on route 2, 3 g + rounding"), ("Pd4", "C2 on the summed loss, 1e-8"),
                        ("Pd6", "C2 on the survival ratio, 1e-6")):
            sizing.append(refplants.summarize(pl, p, rule))
        sizing.append(refplants.summarize(
            pl, "Pd5", "C2 on n_R@cell_0, n_M2@cell_0, R's labels and int_D@deg_R_b (1e-8; labels 1e-7)",
            named=lambda q: q in ("n_R@cell_0", "n_M2@cell_0", "int_D@deg_R_b") or q.startswith("label_R@")))
    for z in sizing:
        if z.get("plant") in ("Pc3", "Pd3"):
            es = [e for e in pl if e["plant"] == z["plant"] and e["distance_over"] == "stepped entries"]
            big = max(es, key=lambda e: e["relative_distance"])
            z["largest_distance_margin"] = big["_margin_at_largest"]
            z["largest_quantity"] = big["quantity"]
    public = []
    for e in pl:
        public.append({k: v for k, v in e.items() if not k.startswith("_")})
    return public, sizing, pl


def route2_plant(plant, run, w, block, ser, sc, v64, times, S_h, N_out, struct, beta_zero=False,
                 K_override=None, only=None):
    """Route 2's plants: one entry per cohort and place (or total), at the ts of its largest
    planted distance over its stepped samples (reading 1, item 2; amendment 1, item 8).

    The honest value is the honest host form on the references' own counters, beside the
    plant's form on the same counters, so that the distance measures the plant's effect alone
    (the lead's ruling after amendment 1); g(ts) is the honest form's grid error there."""
    ser = dict(ser)
    ser["_times"] = times
    out = []
    rounding = refplants.CEILING["kappa_A"] * refplants.EPS * S_h + 64 * refplants.EPS * N_out
    for cohort in block["cohorts"]:
        if only is not None and cohort["name"] != only:
            continue
        sc2 = route2_scale(w, cohort, v64)
        fine = refread.route2_form(w, ser, cohort, every=1)
        coarse = refread.route2_form(w, ser, cohort, every=2)
        planted = refread.route2_form(w, ser, cohort, every=1, beta_zero=beta_zero, K_override=K_override)
        stepped = [float(ts) for ts in cohort["ts_s"] if not struct.cohort_constant(cohort, float(ts))]
        for q in list(cohort["places"]) + ["total"]:
            quantity = f"route2/{cohort['name']}@{q}"
            if not stepped:
                out.append(dict(plant=plant, run=run, quantity=quantity, time_s=None, honest=None,
                                planted=None, relative_distance=0.0, scale=sc2, grid_error=None,
                                distance_over="no stepped entry", _margin=0.0, _margin_at_largest=0.0,
                                _threshold=None, _kind="route2"))
                continue
            rows = []
            for ts in stepped:
                honest = fine[ts][q]                              # the honest form, every output
                d = abs(planted[ts][q] - honest)
                g = abs(fine[ts][q] - coarse[ts][q])
                thr = 3 * float(g) / sc2 + rounding
                rows.append((d, ts, honest, planted[ts][q], g, float(d) / sc2 / thr))
            d, ts, honest, pv, g, m_at = max(rows, key=lambda r: r[0])
            out.append(dict(plant=plant, run=run, quantity=quantity, time_s=ts,
                            honest=float(np.float64(honest)), planted=float(np.float64(pv)),
                            relative_distance=float(d) / sc2, scale=sc2, grid_error=float(np.float64(g)),
                            distance_over="stepped entries", _margin=max(r[5] for r in rows),
                            _margin_at_largest=m_at, _threshold=3 * float(g) / sc2 + rounding,
                            _kind="route2"))
    return out


def survival_plant(w, block, ser, times, S_h, struct):
    """Pd6: the ratio read from the stock, at its largest over the stepped ratio entries."""
    out = []
    thr = max(refplants.EXPECT["ratio"], refplants.CEILING["kappa_L"] * refplants.EPS * S_h)
    for cohort in block["cohorts"]:
        if cohort["name"] != "tx/g0/win/durable":
            continue
        t2 = float(cohort["t2_s"])
        i2 = times.index(t2)
        quantity = f"survival_ratio/{cohort['name']}"
        rows = []
        if not struct.cohort_constant(cohort, t2):
            for ts in cohort["ts_s"]:
                ts = float(ts)
                if struct.cohort_constant(cohort, ts):
                    continue
                its = times.index(ts)
                honest = cohort_count(ser, cohort, its) / cohort_count(ser, cohort, i2)
                planted = ser["n_R@cell_0"][its] / ser["n_R@cell_0"][i2]
                rows.append((abs(planted - honest), ts, honest, planted))
        if not rows:
            out.append(dict(plant="Pd6", run="D", quantity=quantity, time_s=None, honest=None, planted=None,
                            relative_distance=0.0, scale=1.0, distance_over="no stepped entry",
                            _margin=0.0, _threshold=thr, _kind="ratio"))
            continue
        d, ts, honest, planted = max(rows, key=lambda r: r[0])
        out.append(dict(plant="Pd6", run="D", quantity=quantity, time_s=ts,
                        honest=float(np.float64(honest)), planted=float(np.float64(planted)),
                        relative_distance=float(d), scale=1.0, distance_over="stepped entries",
                        _margin=float(d) / thr, _threshold=thr, _kind="ratio"))
    return out


# ---------------------------------------------------------------------------------------------
# provenance
# ---------------------------------------------------------------------------------------------
def git_provenance(here):
    def git(*args):
        return subprocess.run(["git", *args], cwd=here, capture_output=True, text=True, check=True).stdout.strip()

    rel = os.path.relpath(here, git("rev-parse", "--show-toplevel"))
    revision = git("log", "-1", "--format=%H", "--", ".", ":(exclude)out")
    status = git("status", "--porcelain", "--untracked-files=all", "--", ".", ":(exclude)out")
    dirty = sorted(line[3:] for line in status.splitlines() if line.strip())
    return revision, dirty, rel


def provenance_block(here):
    revision, dirty, rel = git_provenance(here)
    import scipy
    return {
        "revision": revision,
        "dirty_paths": dirty,
        "writer_version": WRITER_VERSION,
        "writer_path": rel,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "mpmath": "not used: stdlib decimal, 50 digits",
        "decimal_precision": refread.CLOSED_FORM_DIGITS,
        "gauss_legendre_coefficient_digits": refsolve.GL_DIGITS,
        "long_double": long_double_format(),
        "sha256_of_this_file_excluded": True,
    }


def long_double_format():
    fi = np.finfo(np.longdouble)
    return f"{fi.dtype} with a {fi.nmant + 1}-bit significand, eps {float(fi.eps)!r}"


def method_block(largest, counts):
    return {
        "primary": "Gragg-Bulirsch-Stoer extrapolation (explicit): modified midpoint with Gragg's smoothing on "
                   "the step numbers 2, 4, ..., 20 (k = 10 levels, order 20), Aitken-Neville in h^2, fixed "
                   "macro-step 5 s, in numpy long double, restarted at every output",
        "second": "Gauss-Legendre collocation (implicit), 8 stages (order 16), fixed step 5 s, stage equations by "
                  "fixed-point iteration to 8 eps of each component's scale, in numpy long double, restarted at "
                  "every output",
        "graded_start": "each solve's first macro-step is graded geometrically to 2^-24 of itself (a node's R "
                        "starts at the trace and fills in milliseconds, a near-logarithmic singularity just "
                        "before t = 0 in every integrand that reads its potential)",
        "tolerances": "the refined solve is the primary at a 2.5 s macro-step; accuracy = safety factor x "
                      "max(|primary - refined|, |primary - second|) + the final rounding to float64, per entry, "
                      "each solve carried from its own state from t = 0 (from t_e for the generations' own "
                      "counters, which restart there; from the pre-event state for the removal records)",
        "safety_factor": SAFETY,
        "largest_difference_between_methods": largest,
        "counts": counts,
        "run_time_s": "out/run_times.json",
    }


# ---------------------------------------------------------------------------------------------
# a family's file
# ---------------------------------------------------------------------------------------------
def family_reference(fam, inputs, inputs_sha, which, here, quick=False):
    block = inputs["families"][fam]
    constants = inputs["constants"]
    times = refsolve.output_times(block)
    t0 = time.perf_counter()
    worlds, sols, observers, timing, counts = solve_family(fam, block, constants, inputs["runs"], which)
    w = worlds["main"]
    serP = refread.series(w, sols[("main", "primary")])
    serR = None if quick else refread.series(w, sols[("main", "refined")])
    serS = None if quick else refread.series(w, sols[("main", "second")])
    run = fam
    struct = refclass.Structure(block, run=run)
    names = published_names(fam, w, serP)
    series_block, v64, sc, largest = build_series_block(fam, run, w, struct, times, serP, serR, serS, names, True)
    surv, r2 = survival_and_route2(w, struct, block, times, serP, serR, serS, v64, run)
    chk = refread.checks(w, sols[("main", "primary")], serP, fam, observers["main"])
    runs = {run: {"series": series_block, "survival": surv, "route2": r2, "checks": chk}}
    if fam == "D":
        w0 = worlds["rate0"]
        s0P = refread.series(w0, sols[("rate0", "primary")])
        struct0 = refclass.Structure(block, run="D rate0")
        names0 = ["int_D@deg_R_s", "H_deg@deg_R_s"]
        all0 = published_names(fam, w0, s0P) + names0
        v640 = {n: np.asarray(s0P[n], dtype=LD).astype(np.float64) for n in s0P if not n.startswith("_")}
        sc0 = scales(w0, [n for n in v640], v640)
        blk0 = {}
        for n in names0:
            vals = s0P[n]
            for it, t in enumerate(times):
                if not struct0.constant(n, t) or vals[it] != 0:
                    finding(f"D rate0: {n} at t={t} is not a constant +0.0")
            blk0[n] = {"class": ["constant"] * len(times), "value": [0.0] * len(times),
                       "accuracy": [None] * len(times), "scale": sc0[n], "status": status_of(n)}
        # D rate0 is physically D (E4): its shared series are compared with D's
        for n in names:
            if not quick and n in s0P:
                if np.any(np.asarray(s0P[n], dtype=LD) != np.asarray(serP[n], dtype=LD)):
                    finding(f"D rate0: {n} differs from D's")
        chk0 = refread.checks(w0, sols[("rate0", "primary")], s0P, fam, observers["rate0"])
        runs["D rate0"] = {"series": blk0, "survival": [], "route2": [], "checks": chk0}
    S_h = int(round(float(block["grid"]["horizon_s"]) / 0.5))
    N_out = len(times)
    plants, sizing, _ = plants_block(fam, block, inputs["runs"], worlds, sols, times, serP, v64, sc, struct,
                                     S_h, N_out)
    timing["total"] = time.perf_counter() - t0
    ref = {
        "kind": "cells.fr38_v3.reference@1",
        "family": fam,
        "inputs": block,
        "inputs_sha256": inputs_sha,
        "units": {"amount": "fmol", "energy": "pJ", "time": "s", "volume": "pL",
                  "copy_fmol": constants["copy_fmol"]},
        "times_s": [float(t) for t in times],
        "runs": runs,
        "plants": plants,
        "method": method_block(largest, counts),
        "provenance": provenance_block(here),
    }
    return ref, sizing, timing


def published_names(fam, w, ser):
    """READOUTS.md §2's series for the family's run (D: without the zero-rate route's two)."""
    names = [n for n in ser if not n.startswith("_")]
    if fam == "D":
        names = [n for n in names if n not in ("int_D@deg_R_s", "H_deg@deg_R_s")]
    return names


def dumps(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--families", default="A,C,D")
    ap.add_argument("--invented", action="store_true")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    here = os.path.dirname(os.path.abspath(__file__))
    with open(args.inputs, "rb") as fh:
        raw = fh.read()
    inputs = json.loads(raw)
    sha = hashlib.sha256(raw).hexdigest()
    which = ("primary",) if args.quick else ("primary", "refined", "second")
    run_times = {}
    os.makedirs(args.out, exist_ok=True)
    for fam in args.families.split(","):
        print(f"family {fam}", flush=True)
        ref, sizing, timing = family_reference(fam, inputs, sha, which, here, quick=args.quick)
        run_times[fam] = timing
        print(json.dumps(sizing, indent=1), flush=True)
        if args.quick:
            continue
        name = f"reference_invented_{fam}.json" if args.invented else f"reference_{fam}.json"
        with open(os.path.join(args.out, name), "w") as fh:
            fh.write(dumps(ref))
        side = os.path.join(args.out, "sizing_invented.json" if args.invented else "sizing.json")
        prev = {}
        if os.path.exists(side):
            with open(side) as fh:
                prev = json.load(fh)
        prev[fam] = sizing
        with open(side, "w") as fh:
            fh.write(dumps(prev))
    if not args.quick:
        rt = os.path.join(args.out, "run_times.json")
        prev = {}
        if os.path.exists(rt):
            with open(rt) as fh:
                prev = json.load(fh)
        prev["invented" if args.invented else "registered"] = run_times
        proof = prev.setdefault("hash_seed_proof", {})
        proof["invented" if args.invented else "registered"] = {
            "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
            "hash_randomization": sys.flags.hash_randomization,
            "ignore_environment": sys.flags.ignore_environment,
            "hash_of_fr38": hash("fr38"),
        }
        with open(rt, "w") as fh:
            fh.write(json.dumps(prev, sort_keys=True, indent=1) + "\n")
    print(f"findings: {len(FINDINGS)}", flush=True)
    for f in FINDINGS:
        print("  ", f)
    return 0 if not FINDINGS else 1


if __name__ == "__main__":
    sys.exit(main())
