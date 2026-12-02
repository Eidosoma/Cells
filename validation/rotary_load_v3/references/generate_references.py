"""Generate deterministic pure-stdlib reference JSONs for rotary-load-v3.

Generates:
  - validation/rotary_load_v3/references/inputs_invented.json
  - validation/rotary_load_v3/references/reference_invented.json  (arm = 0)
  - validation/rotary_load_v3/references/reference_arm3.json      (arm = 3)
  - validation/rotary_load_v3/references/reference_arm4.json      (arm = 4)
  - validation/rotary_load_v3/references/reference_arm5.json      (arm = 5)
  - validation/rotary_load_v3/references/reference_arm6.json      (arm = 6)

Strict rules:
- Zero `cells` imports (asserted at runtime).
- Pinned to CPU core 12 when invoked as CLI.
- All derived `Decimal` constants and arithmetic run strictly inside
  `localcontext(prec >= 70)` (default `prec = 80`).
- Canonical JSON serialization (`sort_keys=True`, fixed separators, no timestamps).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any

from .invented_worlds import build_invented_inputs
from .math_core import (
    ARM4_PHYSICAL_SERIES,
    CEILING_K4,
    E_CHARGE_STR,
    FREE_PHYSICAL_SERIES,
    GAP_SERIES,
    K_B_STR,
    N_A_STR,
    N_F_STR,
    RATE_ERROR_COEFF_KEYS,
    RATE_ERROR_FREE_KEYS,
    RATE_ERROR_TURNED_KEYS,
    TURNED_PHYSICAL_SERIES,
    Constants,
    arm4_free_energy,
    assert_no_cells_imports,
    build_merged_segments,
    check12_min_heat_ratio,
    compute_e_b_register,
    compute_e_gap_held,
    compute_e_j,
    compute_e_y_held_full,
    compute_rate_error_coeffs,
    d_float,
    d_frac,
    emulate_f64_arm4,
    emulate_f64_held_world,
    eval_rate_error,
    find_arm4_extrema,
    fmt3_up,
    fmt40,
    integrate_arm4_ars222,
    integrate_arm4_euler,
    integrate_arm4_method_a,
    integrate_arm4_method_b,
    integrate_arm4_p7_exact,
    is_stall_tie,
    make_arm4_params,
    make_constants,
    make_thermal,
    parse_drag,
    solve_p4_root,
    solve_root_bracketed,
    solve_root_closed_form,
)

REF_KIND = "rotary-load reference, version 3"
CONSTANTS_BLOCK = {
    "N_A": N_A_STR,
    "k_B": K_B_STR,
    "e": E_CHARGE_STR,
    "n_f": N_F_STR,
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_revision(repo_root: Path) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip()


def dump_canonical_json(obj: Any, *, pretty: bool = False) -> str:
    if pretty:
        return (
            json.dumps(obj, sort_keys=True, indent=1, separators=(",", ": "), allow_nan=False)
            + "\n"
        )
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"


def _first_nonzero_torque_time(segs: tuple[dict[str, Any], ...]) -> Fraction | None:
    for seg in segs:
        if seg["tau"] != 0:
            return seg["from_frac"]
    return None


def _active_seg_idx(segs: tuple[dict[str, Any], ...], t_f: Fraction) -> int:
    for idx, seg in enumerate(segs):
        if idx == len(segs) - 1:
            if seg["from_frac"] <= t_f <= seg["to_frac"]:
                return idx
        else:
            if seg["from_frac"] <= t_f < seg["to_frac"]:
                return idx
    raise ValueError(f"Time {t_f} outside segment range")


def _make_plant_row(
    *,
    plant: str,
    check: str,
    series: str,
    cls: str,
    world: str,
    step_s: float | None,
    time_s: float,
    honest: str,
    planted: str,
    distance: str,
    expected_tolerance: str,
    margin: str | None,
    no_margin: bool,
    expected_count: int | None = None,
    planted_order: str | None = None,
) -> dict[str, Any]:
    return {
        "plant": plant,
        "check": check,
        "series": series,
        "class": cls,
        "world": world,
        "step_s": step_s,
        "time_s": time_s,
        "honest": honest,
        "planted": planted,
        "distance": distance,
        "expected_tolerance": expected_tolerance,
        "margin": margin,
        "no_margin": no_margin,
        "expected_count": expected_count,
        "planted_order": planted_order,
    }


def _world_steps_map(inputs: dict[str, Any]) -> dict[str, list[float]]:
    out: dict[str, set[float]] = {}
    for run in inputs["runs"]:
        if run["role"] in ("judged", "support") and run["step"] is not None:
            out.setdefault(run["world"], set()).add(float(run["step"]["s"]))
    return {wn: sorted(st, reverse=True) for wn, st in out.items()}


def _world_arm_map(inputs: dict[str, Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    for run in inputs["runs"]:
        if run["role"] == "judged":
            out[run["world"]] = int(run["arm"])
    return out


# ---------------------------------------------------------------------------
# Held-drive (Arm 3 & Arm 5) solver
# ---------------------------------------------------------------------------


def solve_held_world(
    wn: str,
    world: dict[str, Any],
    judged_steps_s: list[float],
    consts: Constants,
    *,
    is_stall_world: bool = False,
) -> dict[str, Any]:
    """Solve one Arm 3 or Arm 5 world (turned or free) and run Checks 1, 2, 3/5, 7, 9, 10."""
    turned = bool(world["rotor"]["turned"])
    segs = build_merged_segments(world)
    out_fracs = [Fraction(t) for t in world["outputs_s"]]
    thermal = make_thermal(consts, world["temperature_K"])
    gamma = parse_drag(world["rotor"]["drag"], consts)
    n_r = Decimal(int(world["rotor"]["count"]))
    t_first_nz_tau = _first_nonzero_torque_time(segs)

    checks: list[dict[str, Any]] = []
    reported: list[dict[str, Any]] = []

    with localcontext() as ctx:
        ctx.prec = consts.prec
        seg_data: list[dict[str, Any]] = []
        case_segments: list[dict[str, Any]] = []

        if turned:
            pop = world["population"]
            spt = int(pop["steps_per_turn"])
            theta_step = consts.TWO_PI / Decimal(spt)
            kap = d_float(pop["capacity_fmol_s"])
            lam = d_float(pop["load_share"])
            c_p = d_float(world["ion"]["start_mM"]["P"])
            c_n = d_float(world["ion"]["start_mM"]["N"])
            x = (c_n / c_p).ln()
            nf_over_nr = consts.N_F / n_r
            nr_over_nf = n_r / consts.N_F
            bp = kap * (c_p / consts.C_STD_MM) * nf_over_nr
            bm = kap * (c_n / consts.C_STD_MM) * nf_over_nr
            r = theta_step * theta_step * gamma / thermal.kBT_pNnm

            max_c1 = Decimal(0)
            c1_bound = (
                Decimal("1e-45") if (gamma == 0 or lam == 0 or lam == 1) else Decimal("1e-50")
            )
            c1_bracket_ok = True
            max_c2 = Decimal(0)
            max_c9 = Decimal(0)
            max_stall_x = Decimal(0)

            for seg in segs:
                tau_x = seg["tau"]
                w0 = -theta_step * tau_x / thermal.kBT_pNnm
                root = solve_root_bracketed(bp, bm, lam, w0, r, x, prec=consts.prec)
                j_closed = solve_root_closed_form(bp, bm, lam, w0, r, prec=consts.prec)
                if j_closed is not None:
                    denom = abs(root.j_star) if root.j_star != 0 else (root.j_plus + root.j_minus)
                    c1_err = abs(j_closed - root.j_star) / denom
                    if c1_err > max_c1:
                        max_c1 = c1_err
                else:
                    scale_f = abs(root.j_star) + root.j_plus + root.j_minus
                    c1_err = abs(root.residual) / scale_f
                    if c1_err > max_c1:
                        max_c1 = c1_err
                lo_b = min(Decimal(0), root.j_free)
                hi_b = max(Decimal(0), root.j_free)
                if not (lo_b <= root.j_star <= hi_b):
                    c1_bracket_ok = False

                # Check 2: detailed balance j+/j- = exp(-X*)
                db_ratio = (root.j_plus / root.j_minus) / (-root.X_star).exp()
                db_err = abs(db_ratio - Decimal(1))
                if db_err > max_c2:
                    max_c2 = db_err

                if abs(root.X_star) > max_stall_x:
                    max_stall_x = abs(root.X_star)

                e_bar = compute_e_j(
                    consts,
                    root.j_free,
                    root.f_prime,
                    root.j_star,
                    root.j_plus,
                    root.j_minus,
                )
                r_ebar = r * e_bar
                if r_ebar > max_c9:
                    max_c9 = r_ebar

                coeffs = compute_rate_error_coeffs(
                    consts,
                    thermal,
                    theta_step,
                    gamma,
                    tau_x,
                    n_r,
                    lam,
                    r,
                    w0,
                    x,
                    c_p,
                    c_n,
                    root,
                    e_bar,
                )
                omega = theta_step * root.j_star
                jp_fmol = root.j_plus * nr_over_nf
                jm_fmol = root.j_minus * nr_over_nf
                j_net_fmol = root.j_star * nr_over_nf
                rates = {
                    "theta": omega,
                    "omega": omega,
                    "drag_heat": n_r * gamma * omega * omega * consts.PN_NM_TO_PJ,
                    "external_work": n_r * tau_x * omega * consts.PN_NM_TO_PJ,
                    "population_work": n_r
                    * thermal.kBT_pNnm
                    * root.j_star
                    * root.w_star
                    * consts.PN_NM_TO_PJ,
                    "kinetic_heat": -n_r
                    * thermal.kBT_pNnm
                    * root.j_star
                    * root.X_star
                    * consts.PN_NM_TO_PJ,
                    "forward": jp_fmol,
                    "reverse": jm_fmol,
                }
                tie = is_stall_tie(consts, root.j_plus, root.j_minus)
                e_rates_ceil = {
                    sname: eval_rate_error(coeffs[sname], e_bar, consts)
                    for sname in RATE_ERROR_TURNED_KEYS
                }
                seg_data.append(
                    {
                        "index": seg["index"],
                        "from_frac": seg["from_frac"],
                        "to_frac": seg["to_frac"],
                        "tau": tau_x,
                        "w0": w0,
                        "root": root,
                        "e_bar": e_bar,
                        "omega": omega,
                        "J_plus": jp_fmol,
                        "J_minus": jm_fmol,
                        "J_net": j_net_fmol,
                        "rates": rates,
                        "coeffs": coeffs,
                        "e_rates": e_rates_ceil,
                        "fwd_small": (not tie) and (jp_fmol < jm_fmol),
                        "rev_small": (not tie) and (jm_fmol < jp_fmol),
                    }
                )
                case_segments.append(
                    {
                        "from_s": seg["from_s"],
                        "to_s": seg["to_s"],
                        "j_star": fmt40(root.j_star),
                        "j_free": fmt40(root.j_free),
                        "j_plus": fmt40(root.j_plus),
                        "j_minus": fmt40(root.j_minus),
                        "f_prime": fmt40(root.f_prime),
                        "e_bar": fmt40(e_bar),
                        "omega": fmt40(omega),
                        "w": fmt40(root.w_star),
                        "X": fmt40(root.X_star),
                        "rate_error": {
                            sname: {ck: fmt40(coeffs[sname][ck]) for ck in RATE_ERROR_COEFF_KEYS}
                            for sname in RATE_ERROR_TURNED_KEYS
                        },
                    }
                )

            checks.append(
                {
                    "name": f"1 {wn}",
                    "residual": fmt3_up(max_c1),
                    "bound": fmt3_up(c1_bound),
                    "passes": bool(c1_bracket_ok and max_c1 <= c1_bound),
                }
            )
            checks.append(
                {
                    "name": f"2 {wn}",
                    "residual": fmt3_up(max_c2),
                    "bound": "1.00e-45",
                    "passes": bool(max_c2 <= Decimal("1e-45")),
                }
            )
            if is_stall_world:
                checks.append(
                    {
                        "name": f"7 {wn}",
                        "residual": fmt3_up(max_stall_x),
                        "bound": "1.00e-14",
                        "passes": bool(max_stall_x <= Decimal("1e-14")),
                    }
                )
            checks.append(
                {
                    "name": f"9 {wn}",
                    "residual": fmt3_up(max_c9),
                    "bound": fmt3_up(consts.TWO_POW_NEG_20),
                    "passes": bool(max_c9 <= consts.TWO_POW_NEG_20),
                }
            )

            series_names = list(TURNED_PHYSICAL_SERIES) + [GAP_SERIES]
        else:
            theta_step = Decimal(0)
            x = Decimal(0)
            for seg in segs:
                tau_x = seg["tau"]
                omega = (tau_x / gamma) if (tau_x != 0 and gamma != 0) else Decimal(0)
                rates = {
                    "theta": omega,
                    "omega": omega,
                    "drag_heat": n_r * gamma * omega * omega * consts.PN_NM_TO_PJ,
                    "external_work": n_r * tau_x * omega * consts.PN_NM_TO_PJ,
                }
                seg_data.append(
                    {
                        "index": seg["index"],
                        "from_frac": seg["from_frac"],
                        "to_frac": seg["to_frac"],
                        "tau": tau_x,
                        "e_bar": Decimal(0),
                        "omega": omega,
                        "rates": rates,
                        "e_rates": {sname: Decimal(0) for sname in RATE_ERROR_FREE_KEYS},
                    }
                )
                case_segments.append(
                    {
                        "from_s": seg["from_s"],
                        "to_s": seg["to_s"],
                        "j_star": None,
                        "j_free": None,
                        "j_plus": None,
                        "j_minus": None,
                        "f_prime": None,
                        "e_bar": None,
                        "omega": fmt40(omega),
                        "w": None,
                        "X": None,
                        "rate_error": {
                            sname: {ck: "0" for ck in RATE_ERROR_COEFF_KEYS}
                            for sname in RATE_ERROR_FREE_KEYS
                        },
                    }
                )
            series_names = list(FREE_PHYSICAL_SERIES)

        # Build series values, scales, classes, accuracies at all outputs
        raw_vals: dict[str, list[Decimal]] = {s: [] for s in series_names}
        raw_scales: dict[str, list[Decimal]] = {s: [] for s in series_names}
        series_json: dict[str, dict[str, list[str]]] = {
            s: {"class": [], "value": [], "accuracy": [], "scale": []} for s in series_names
        }

        max_c3 = Decimal(0)
        max_c5 = Decimal(0)
        c5_shortcut_ok = True

        for t_f in out_fracs:
            t_dec = d_frac(t_f, consts.prec)
            s_idx = _active_seg_idx(segs, t_f)
            active_sd = seg_data[s_idx]

            # Accumulate each rate over [0, t_f]
            acc_vals: dict[str, Decimal] = {}
            acc_tvs: dict[str, Decimal] = {}
            phys_list = TURNED_PHYSICAL_SERIES if turned else FREE_PHYSICAL_SERIES
            for sname in phys_list:
                if sname == "omega":
                    acc_vals[sname] = active_sd["omega"]
                    acc_tvs[sname] = abs(active_sd["omega"])
                else:
                    v_sum = Decimal(0)
                    tv_sum = Decimal(0)
                    for sd in seg_data:
                        ov_lo = max(Fraction(0), sd["from_frac"])
                        ov_hi = min(t_f, sd["to_frac"])
                        if ov_hi > ov_lo:
                            dt = d_frac(ov_hi - ov_lo, consts.prec)
                            rt = sd["rates"][sname]
                            v_sum += rt * dt
                            tv_sum += abs(rt) * dt
                    acc_vals[sname] = v_sum
                    acc_tvs[sname] = tv_sum

            if turned:
                acc_vals[GAP_SERIES] = Decimal(0)
                acc_tvs[GAP_SERIES] = Decimal(0) if t_f == 0 else Decimal(1)

            for sname in series_names:
                val = acc_vals[sname]
                sc = acc_tvs[sname]
                raw_vals[sname].append(val)
                raw_scales[sname].append(sc)

                # Structural class E rules (SPEC.md §4 + CRITERIA.md §3.1/§3.4/§4)
                is_e = False
                if sname == GAP_SERIES:
                    is_e = t_f == 0
                elif sname == "omega":
                    if (not turned) and active_sd["tau"] == 0:
                        is_e = True
                else:
                    if t_f == 0:
                        is_e = True
                    elif sname == "external_work" and (
                        t_first_nz_tau is None or t_f <= t_first_nz_tau
                    ):
                        is_e = True
                    elif sname == "drag_heat" and gamma == 0:
                        is_e = True
                    elif (not turned) and (t_first_nz_tau is None or t_f <= t_first_nz_tau):
                        # Free rotor before first non-zero torque: theta, D, W_x are 0
                        is_e = True

                if is_e:
                    if val != 0 or sc != 0:
                        raise RuntimeError(
                            f"Non-zero value/scale on E entry {wn}.{sname}@{float(t_f)}"
                        )
                    series_json[sname]["class"].append("E")
                    series_json[sname]["value"].append("0")
                    series_json[sname]["accuracy"].append("0")
                    series_json[sname]["scale"].append("0")
                elif sname == GAP_SERIES:
                    series_json[sname]["class"].append("R")
                    series_json[sname]["value"].append("0")
                    series_json[sname]["accuracy"].append("0")
                    series_json[sname]["scale"].append("1")
                else:
                    if sc <= 0:
                        raise RuntimeError(f"Zero scale on R entry {wn}.{sname}@{float(t_f)}")
                    # 40-digit rounding error <= 5e-40*|val|; pad to 1e-39*max(scale, |val|)
                    acc_bound = Decimal("1e-39") * max(sc, abs(val))
                    series_json[sname]["class"].append("R")
                    series_json[sname]["value"].append(fmt40(val))
                    series_json[sname]["accuracy"].append(fmt3_up(acc_bound))
                    series_json[sname]["scale"].append(fmt40(sc))

            # Check 3 (turned worlds) on published outputs t > 0
            if turned and t_f > 0:
                wp = acc_vals["population_work"]
                wx = acc_vals["external_work"]
                dh = acc_vals["drag_heat"]
                qk = acc_vals["kinetic_heat"]
                # -RT * sum(J_k * x * dt_k)
                drive_e = Decimal(0)
                drive_tv = Decimal(0)
                for sd in seg_data:
                    ov_lo = max(Fraction(0), sd["from_frac"])
                    ov_hi = min(t_f, sd["to_frac"])
                    if ov_hi > ov_lo:
                        dt = d_frac(ov_hi - ov_lo, consts.prec)
                        term = -thermal.RT_pJ_fmol * sd["J_net"] * x * dt
                        drive_e += term
                        drive_tv += abs(term)
                den1 = acc_tvs["population_work"] + acc_tvs["external_work"] + acc_tvs["drag_heat"]
                if den1 > 0:
                    max_c3 = max(max_c3, abs(wp + wx - dh) / den1)
                den2 = (
                    drive_tv
                    + acc_tvs["external_work"]
                    + acc_tvs["kinetic_heat"]
                    + acc_tvs["drag_heat"]
                )
                if den2 > 0:
                    max_c3 = max(max_c3, abs(drive_e + wx - qk - dh) / den2)

            # Check 5 (Arm 5 free rotors)
            if (not turned) and t_f > 0:
                th_direct = Decimal(0)
                dh_direct = Decimal(0)
                for sd in seg_data:
                    ov_lo = max(Fraction(0), sd["from_frac"])
                    ov_hi = min(t_f, sd["to_frac"])
                    if ov_hi > ov_lo:
                        dt = d_frac(ov_hi - ov_lo, consts.prec)
                        th_direct += (sd["tau"] / gamma) * dt
                        dh_direct += n_r * (sd["tau"] * sd["tau"] / gamma) * dt * consts.PN_NM_TO_PJ
                if acc_tvs["theta"] > 0:
                    max_c5 = max(max_c5, abs(acc_vals["theta"] - th_direct) / acc_tvs["theta"])
                if acc_tvs["drag_heat"] > 0:
                    max_c5 = max(
                        max_c5, abs(acc_vals["drag_heat"] - dh_direct) / acc_tvs["drag_heat"]
                    )
                d_short = (
                    n_r * gamma * acc_vals["theta"] * acc_vals["theta"] / t_dec * consts.PN_NM_TO_PJ
                )
                if d_short > acc_vals["drag_heat"] * (Decimal(1) + Decimal("1e-40")):
                    c5_shortcut_ok = False

        if turned:
            checks.append(
                {
                    "name": f"3 {wn}",
                    "residual": fmt3_up(max_c3),
                    "bound": "1.00e-40",
                    "passes": bool(max_c3 <= Decimal("1e-40")),
                }
            )
        else:
            checks.append(
                {
                    "name": f"5 {wn}",
                    "residual": fmt3_up(max_c5),
                    "bound": "1.00e-40",
                    "passes": bool(c5_shortcut_ok and max_c5 <= Decimal("1e-40")),
                }
            )

        world_json = {
            "times_s": [float(t) for t in out_fracs],
            "series": series_json,
        }
        case_json = {
            "segments": case_segments,
            "max": None,
            "max_state": None,
            "start": None,
        }

        # Check 10: binary64 emulation
        c10_frac = emulate_f64_held_world(world, judged_steps_s, world_json, case_json, consts)
        checks.append(
            {
                "name": f"10 {wn}",
                "residual": fmt3_up(c10_frac),
                "bound": "1",
                "passes": bool(c10_frac <= Decimal(1)),
            }
        )
        reported.append({"check": f"10 {wn}", "max_f64_fraction": fmt3_up(c10_frac)})

    return {
        "world_json": world_json,
        "case_json": case_json,
        "checks": checks,
        "reported": reported,
        "seg_data": seg_data,
        "segs": segs,
        "out_fracs": out_fracs,
        "raw_vals": raw_vals,
        "raw_scales": raw_scales,
        "theta_step": theta_step,
        "gamma": gamma,
        "n_r": n_r,
        "thermal": thermal,
        "turned": turned,
    }


# ---------------------------------------------------------------------------
# Arm 4 solver
# ---------------------------------------------------------------------------


def solve_arm4_world(
    wn: str,
    world: dict[str, Any],
    judged_steps_s: list[float],
    retry_step_s: float,
    consts: Constants,
) -> dict[str, Any]:
    """Solve one Arm 4 world by two independent methods and run Checks 4, 9, 10, 12."""
    p = make_arm4_params(world, consts)
    traj_a = integrate_arm4_method_a(world, consts, gl_order=16)
    traj_b = integrate_arm4_method_b(world, consts, stages=8, substeps_per_output=1)
    extrema = find_arm4_extrema(world, consts, traj_a)

    out_fracs: list[Fraction] = traj_a["outputs"]
    recs_a = traj_a["records"]
    recs_b = traj_b["records"]
    segs = p.segments
    t_first_nz_tau = _first_nonzero_torque_time(segs)

    checks: list[dict[str, Any]] = []
    reported: list[dict[str, Any]] = []

    with localcontext() as ctx:
        ctx.prec = consts.prec
        # Check 4: A vs B agreement, free energy identity, turns identity, domain, monotonicity
        max_ab_rel = Decimal(0)
        max_fe_rel = Decimal(0)
        max_turns_rel = Decimal(0)
        domain_ok = True
        mono_ok = True

        f0 = arm4_free_energy(p, Decimal(0))
        for t_f in out_fracs:
            va = recs_a[t_f]["values"]
            sc = recs_a[t_f]["scales"]
            vb = recs_b[t_f]
            if not (-p.n_n0 < va["m"] < p.n_p0):
                domain_ok = False
            for sname in ARM4_PHYSICAL_SERIES:
                if sc[sname] > 0:
                    rel = abs(va[sname] - vb[sname]) / sc[sname]
                    if rel > max_ab_rel:
                        max_ab_rel = rel
            ft = arm4_free_energy(p, va["m"])
            fe_res = abs(f0 - ft + va["external_work"] - va["kinetic_heat"] - va["drag_heat"])
            fe_den = abs(f0) + abs(ft) + sc["external_work"] + sc["kinetic_heat"] + sc["drag_heat"]
            if fe_den > 0:
                max_fe_rel = max(max_fe_rel, fe_res / fe_den)
            turns_res = abs(va["theta"] - p.theta_step * p.nf_over_nr * va["m"])
            turns_den = max(sc["theta"], p.theta_step * p.nf_over_nr * sc["m_tv"])
            if turns_den > 0:
                max_turns_rel = max(max_turns_rel, turns_res / turns_den)

        # Monotonicity on every unlocked segment
        for seg in segs:
            if seg["lock"] == 1:
                continue
            seg_outs = [t for t in out_fracs if seg["from_frac"] <= t <= seg["to_frac"]]
            signs: set[int] = set()
            for i in range(len(seg_outs) - 1):
                dm = recs_a[seg_outs[i + 1]]["values"]["m"] - recs_a[seg_outs[i]]["values"]["m"]
                if dm > 0:
                    signs.add(1)
                elif dm < 0:
                    signs.add(-1)
            if len(signs) > 1:
                mono_ok = False

        c4_res = max(max_ab_rel, max_fe_rel, max_turns_rel)
        checks.append(
            {
                "name": f"4 {wn}",
                "residual": fmt3_up(c4_res),
                "bound": "1.00e-30",
                "passes": bool(domain_ok and mono_ok and c4_res <= Decimal("1e-30")),
            }
        )
        reported.append(
            {
                "check": f"4 {wn}",
                "max_ab_rel": fmt3_up(max_ab_rel),
                "max_fe_rel": fmt3_up(max_fe_rel),
                "max_turns_rel": fmt3_up(max_turns_rel),
            }
        )

        # Check 9: r * e_j_max <= 2^-20
        max_b = extrema["max"]
        e_j_max = compute_e_j(
            consts,
            max_b["j_free_fprime"],
            Decimal(1),
            max_b["j_star"],
            max_b["j_plus"],
            max_b["j_minus"],
        )
        c9_val = p.r * e_j_max
        checks.append(
            {
                "name": f"9 {wn}",
                "residual": fmt3_up(c9_val),
                "bound": fmt3_up(consts.TWO_POW_NEG_20),
                "passes": bool(c9_val <= consts.TWO_POW_NEG_20),
            }
        )

        # Build worlds[wn] series
        all_series = list(ARM4_PHYSICAL_SERIES) + [GAP_SERIES]
        series_json: dict[str, dict[str, list[str]]] = {
            s: {"class": [], "value": [], "accuracy": [], "scale": []} for s in all_series
        }
        s_m_by_out: list[Decimal] = []

        for t_f in out_fracs:
            va = recs_a[t_f]["values"]
            sc = recs_a[t_f]["scales"]
            vb = recs_b[t_f]
            s_m_by_out.append(sc["m_tv"])
            seg_now = segs[_active_seg_idx(segs, t_f)]
            locked_now = seg_now["lock"] == 1

            for sname in all_series:
                if sname == GAP_SERIES:
                    if t_f == 0:
                        series_json[sname]["class"].append("E")
                        series_json[sname]["value"].append("0")
                        series_json[sname]["accuracy"].append("0")
                        series_json[sname]["scale"].append("0")
                    else:
                        series_json[sname]["class"].append("S")
                        series_json[sname]["value"].append("0")
                        series_json[sname]["accuracy"].append("0")
                        series_json[sname]["scale"].append("1")
                    continue

                val = va[sname]
                scale_v = sc[sname]
                is_e = False
                is_r_start = False

                if t_f == 0:
                    if sname in ("n_P", "n_N", "V_PN", "omega"):
                        if sname == "omega" and locked_now:
                            is_e = True
                        else:
                            is_r_start = True
                            scale_v = abs(val)
                    else:
                        is_e = True
                else:
                    if sname == "external_work" and (
                        t_first_nz_tau is None or t_f <= t_first_nz_tau
                    ):
                        is_e = True
                    elif sname == "omega" and locked_now:
                        is_e = True

                if is_e:
                    if val != 0:
                        raise RuntimeError(
                            f"Non-zero value on Arm 4 E entry {wn}.{sname}@{float(t_f)}"
                        )
                    series_json[sname]["class"].append("E")
                    series_json[sname]["value"].append("0")
                    series_json[sname]["accuracy"].append("0")
                    series_json[sname]["scale"].append("0")
                else:
                    if scale_v <= 0:
                        raise RuntimeError(
                            f"Zero scale on Arm 4 non-E entry {wn}.{sname}@{float(t_f)}"
                        )
                    ab_diff = abs(val - vb[sname])
                    acc_bound = max(ab_diff, Decimal("1e-39") * scale_v) + Decimal("1e-39") * abs(
                        val
                    )
                    series_json[sname]["class"].append("R" if is_r_start else "S")
                    series_json[sname]["value"].append(fmt40(val))
                    series_json[sname]["accuracy"].append(fmt3_up(acc_bound))
                    series_json[sname]["scale"].append(fmt40(scale_v))

        world_json = {
            "times_s": [float(t) for t in out_fracs],
            "series": series_json,
        }
        case_json = {
            "segments": None,
            "max": {k: fmt40(v) for k, v in extrema["max"].items()},
            "max_state": {
                k: {"m": fmt40(v["m"]), "segment": int(v["segment"])}
                for k, v in extrema["max_state"].items()
            },
            "start": {k: fmt40(v) for k, v in extrema["start"].items()},
        }

        all_steps = sorted(set(judged_steps_s) | {retry_step_s}, reverse=True)
        # Check 10: binary64 ARS(2,2,2) emulation
        c10_frac = emulate_f64_arm4(world, all_steps, world_json, case_json, s_m_by_out, consts)
        checks.append(
            {
                "name": f"10 {wn}",
                "residual": fmt3_up(c10_frac),
                "bound": "1",
                "passes": bool(c10_frac <= Decimal(1)),
            }
        )
        reported.append({"check": f"10 {wn}", "max_f64_fraction": fmt3_up(c10_frac)})

        # Check 12: min heat rate ratio at t_n + gamma_a*h vs t_n across all steps (incl. retry)
        min_ratio = check12_min_heat_ratio(
            world, consts, [Fraction(h) for h in all_steps], traj_a=traj_a
        )
        checks.append(
            {
                "name": f"12 {wn}",
                "residual": fmt3_up(min_ratio),
                "bound": "0.5",
                "passes": bool(min_ratio >= Decimal("0.5")),
            }
        )
        reported.append({"check": f"12 {wn}", "min_heat_rate_ratio": fmt40(min_ratio)})

    return {
        "world_json": world_json,
        "case_json": case_json,
        "checks": checks,
        "reported": reported,
        "params": p,
        "traj_a": traj_a,
        "extrema": extrema,
        "s_m_by_out": s_m_by_out,
        "e_j_max": e_j_max,
    }


# ---------------------------------------------------------------------------
# Arm 6 solver
# ---------------------------------------------------------------------------


def solve_arm6_world(wn: str, world: dict[str, Any], consts: Constants) -> dict[str, Any]:
    """Solve one Arm 6 register world (LAWS.md §8) and run Check 6."""
    reg = world["register"]
    with localcontext() as ctx:
        ctx.prec = consts.prec
        one = Decimal(1)
        three = Decimal(3)
        a_drv = d_float(reg["drive_kBT"])
        sig = d_float(reg["drive_share"])
        w_ld = d_float(reg["load_kBT"])
        lam = d_float(reg["load_share"])
        k0 = d_float(reg["rate_per_s"])
        m_lanes = Decimal(int(reg["lanes"]))
        t_hor = d_float(world["end_s"])

        kap_p = k0 * (sig * a_drv - lam * w_ld).exp()
        kap_m = k0 * (-(one - sig) * a_drv + (one - lam) * w_ld).exp()
        aff = a_drv - w_ld
        mu_p = kap_p * t_hor
        mu_m = kap_m * t_hor

        fwd_mu4 = mu_p + three * mu_p * mu_p
        rev_mu4 = mu_m + three * mu_m * mu_m
        net_mean = mu_p - mu_m
        net_var = mu_p + mu_m
        net_mu4 = net_var + three * net_var * net_var
        ratio_se = (one / (m_lanes * mu_p) + one / (m_lanes * mu_m)).sqrt()

        # Check 6: kappa+/kappa- = exp(A-w) and cumulant forms
        db_err = abs((kap_p / kap_m) / aff.exp() - one)
        # Cumulant forms: Poisson kappa_2=kappa_4=mu; Skellam kappa_2=kappa_4=mu+ + mu-
        c6_err = max(
            db_err,
            abs(fwd_mu4 - (mu_p + three * mu_p * mu_p)) / fwd_mu4,
            abs(rev_mu4 - (mu_m + three * mu_m * mu_m)) / rev_mu4,
            abs(net_mu4 - (net_var + three * net_var * net_var)) / net_mu4,
        )
        check6 = {
            "name": f"6 {wn}",
            "residual": fmt3_up(c6_err),
            "bound": "1.00e-45",
            "passes": bool(c6_err <= Decimal("1e-45")),
        }

        reg_json = {
            "mu_plus": fmt40(mu_p),
            "mu_minus": fmt40(mu_m),
            "affinity": fmt40(aff),
            "forward": {"mean": fmt40(mu_p), "var": fmt40(mu_p), "mu4": fmt40(fwd_mu4)},
            "reverse": {"mean": fmt40(mu_m), "var": fmt40(mu_m), "mu4": fmt40(rev_mu4)},
            "net": {"mean": fmt40(net_mean), "var": fmt40(net_var), "mu4": fmt40(net_mu4)},
            "ratio_se": fmt40(ratio_se),
        }

    return {
        "reg_json": reg_json,
        "check": check6,
        "mu_plus": mu_p,
        "mu_minus": mu_m,
        "affinity": aff,
        "ratio_se": ratio_se,
        "drive_a": a_drv,
        "load_w": w_ld,
        "k0": k0,
        "m_lanes": int(reg["lanes"]),
        "end_s": float(world["end_s"]),
    }


# ---------------------------------------------------------------------------
# Plant computations for Arms 3, 4, 5, 6 (exact LAWS.md §11 + CRITERIA.md §1-§5)
# ---------------------------------------------------------------------------


def _held_best_r_row(
    *,
    plant: str,
    check: str,
    series: str,
    wn: str,
    step_s: float,
    solved: dict[str, Any],
    planted_vals: list[Decimal],
    consts: Constants,
) -> dict[str, Any]:
    """Select the judged R entry with the largest margin for a held-drive plant."""
    h_f = Fraction(step_s)
    out_fracs: list[Fraction] = solved["out_fracs"]
    w_json = solved["world_json"]["series"][series]
    seg_data = solved["seg_data"]
    segs = solved["segs"]
    turned = solved["turned"]
    theta_step = solved["theta_step"]

    best_margin = Decimal(-1)
    best_row: dict[str, Any] | None = None

    with localcontext() as ctx:
        ctx.prec = consts.prec
        for idx, t_f in enumerate(out_fracs):
            if w_json["class"][idx] != "R":
                continue
            v_hon = solved["raw_vals"][series][idx]
            v_plt = planted_vals[idx]
            dist = abs(v_plt - v_hon)
            s_ref = solved["raw_scales"][series][idx]
            a_ref = Decimal(w_json["accuracy"][idx])
            s_idx = _active_seg_idx(segs, t_f)
            tol = compute_e_y_held_full(
                consts,
                seg_data,
                series,
                t_f,
                h_f,
                s_ref,
                a_ref,
                turned,
                theta_step,
                s_idx,
            )
            margin = dist / tol
            if margin > best_margin:
                best_margin = margin
                best_row = _make_plant_row(
                    plant=plant,
                    check=check,
                    series=series,
                    cls="R",
                    world=wn,
                    step_s=step_s,
                    time_s=float(t_f),
                    honest=fmt40(v_hon),
                    planted=fmt40(v_plt),
                    distance=fmt40(dist),
                    expected_tolerance=fmt40(tol),
                    margin=fmt40(margin),
                    no_margin=False,
                )
    if best_row is None:
        raise RuntimeError(f"No judged R row found for {plant} {wn}.{series}")
    return best_row


def _eval_held_planted_series(
    world: dict[str, Any],
    consts: Constants,
    seg_rates_list: list[dict[str, Decimal]],
) -> dict[str, list[Decimal]]:
    """Integrate constant segment rates onto world['outputs_s']."""
    segs = build_merged_segments(world)
    out_fracs = [Fraction(t) for t in world["outputs_s"]]
    keys = list(seg_rates_list[0].keys())
    out: dict[str, list[Decimal]] = {k: [] for k in keys}
    with localcontext() as ctx:
        ctx.prec = consts.prec
        for t_f in out_fracs:
            s_idx = _active_seg_idx(segs, t_f)
            for k in keys:
                if k == "omega":
                    out[k].append(seg_rates_list[s_idx]["omega"])
                else:
                    acc = Decimal(0)
                    for i, seg in enumerate(segs):
                        ov_lo = max(Fraction(0), seg["from_frac"])
                        ov_hi = min(t_f, seg["to_frac"])
                        if ov_hi > ov_lo:
                            acc += seg_rates_list[i][k] * d_frac(ov_hi - ov_lo, consts.prec)
                    out[k].append(acc)
    return out


def _find_plant_run(inputs: dict[str, Any], plant_id: str, arm: int) -> dict[str, Any]:
    for r in inputs["runs"]:
        if r["role"] == "plant" and r["plant"] == plant_id and int(r["arm"]) == arm:
            return r
    raise KeyError(f"No plant run found for {plant_id} in arm {arm}")


def build_arm3_plants(
    inputs: dict[str, Any],
    solved_map: dict[str, dict[str, Any]],
    consts: Constants,
    *,
    p10_world: str,
    p10_step_s: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Compute all 28 Arm 3 plant rows (P1..P10, P22), plants_reported, and planted_series."""
    plants: list[dict[str, Any]] = []
    reported_list: list[dict[str, Any]] = []
    planted_series: dict[str, Any] = {}

    with localcontext() as ctx:
        ctx.prec = consts.prec

        # --- P1: W_p booked as 0; rotor_energy residual R_1(t) = -D*(t) ---
        r_p1 = _find_plant_run(inputs, "P1", 3)
        wn1, h1 = r_p1["world"], float(r_p1["step"]["s"])
        s1 = solved_map[wn1]
        zeros = [Decimal(0)] * len(s1["out_fracs"])
        plants.append(
            _held_best_r_row(
                plant="P1",
                check="C3.1",
                series="population_work",
                wn=wn1,
                step_s=h1,
                solved=s1,
                planted_vals=zeros,
                consts=consts,
            )
        )
        h1_f = Fraction(h1)
        n1 = (Fraction(inputs["worlds"][wn1]["end_s"]) / h1_f).numerator
        d_rate1 = s1["seg_data"][0]["rates"]["drag_heat"]
        t1_list = [float((i + 1) * h1_f) for i in range(n1)]
        r1_list = [fmt40(-d_rate1 * d_frac((i + 1) * h1_f, consts.prec)) for i in range(n1)]
        sc1_list = [fmt40(d_rate1 * d_frac((i + 1) * h1_f, consts.prec)) for i in range(n1)]
        reported_list.append(
            {
                "plant": "P1",
                "run": r_p1["name"],
                "ledger": "rotor_energy",
                "times_s": t1_list,
                "residual": r1_list,
                "scale": sc1_list,
                "truncation": ["0"] * n1,
            }
        )

        # --- P2: loaded affinity x - w in rates and Q_k (Z-h, gamma = 0) ---
        r_p2 = _find_plant_run(inputs, "P2", 3)
        wn2, h2 = r_p2["world"], float(r_p2["step"]["s"])
        w2 = inputs["worlds"][wn2]
        s2 = solved_map[wn2]
        pop2 = w2["population"]
        th2 = s2["thermal"]
        theta_step2 = s2["theta_step"]
        n_r2 = s2["n_r"]
        nr_over_nf2 = n_r2 / consts.N_F
        nf_over_nr2 = consts.N_F / n_r2
        c_p2 = d_float(w2["ion"]["start_mM"]["P"])
        c_n2 = d_float(w2["ion"]["start_mM"]["N"])
        x2 = (c_n2 / c_p2).ln()
        kap2 = d_float(pop2["capacity_fmol_s"])
        lam2 = d_float(pop2["load_share"])
        tau2 = s2["segs"][0]["tau"]
        w0_2 = -theta_step2 * tau2 / th2.kBT_pNnm
        bp2 = kap2 * c_p2 * nf_over_nr2
        bm2 = kap2 * c_n2 * nf_over_nr2
        jp2 = bp2 * (lam2 * w0_2).exp()
        jm2 = bm2 * (-(Decimal(1) - lam2) * w0_2).exp()
        j_p2 = jp2 - jm2
        om_p2 = theta_step2 * j_p2
        p2_rates = {
            "theta": om_p2,
            "omega": om_p2,
            "drag_heat": Decimal(0),
            "external_work": n_r2 * tau2 * om_p2 * consts.PN_NM_TO_PJ,
            "population_work": n_r2 * th2.kBT_pNnm * j_p2 * w0_2 * consts.PN_NM_TO_PJ,
            "kinetic_heat": -n_r2 * th2.kBT_pNnm * j_p2 * (x2 - w0_2) * consts.PN_NM_TO_PJ,
            "forward": jp2 * nr_over_nf2,
            "reverse": jm2 * nr_over_nf2,
        }
        p2_series = _eval_held_planted_series(w2, consts, [p2_rates])
        for sname in (
            "omega",
            "theta",
            "forward",
            "reverse",
            "external_work",
            "population_work",
            "kinetic_heat",
        ):
            plants.append(
                _held_best_r_row(
                    plant="P2",
                    check="C3.1",
                    series=sname,
                    wn=wn2,
                    step_s=h2,
                    solved=s2,
                    planted_vals=p2_series[sname],
                    consts=consts,
                )
            )
        h2_f = Fraction(h2)
        n2 = (Fraction(w2["end_s"]) / h2_f).numerator
        r2_rate = Decimal(2) * p2_rates["external_work"]
        reported_list.append(
            {
                "plant": "P2",
                "run": r_p2["name"],
                "ledger": "energy",
                "times_s": [float((i + 1) * h2_f) for i in range(n2)],
                "residual": [
                    fmt40(r2_rate * d_frac((i + 1) * h2_f, consts.prec)) for i in range(n2)
                ],
                "scale": [
                    fmt40(abs(r2_rate) * d_frac((i + 1) * h2_f, consts.prec)) for i in range(n2)
                ],
                "truncation": ["0"] * n2,
            }
        )
        planted_series["P2"] = {
            f"{wn2}|{h2}": {
                sname: {
                    "times_s": [float(t) for t in s2["out_fracs"]],
                    "value": [fmt40(v) for v in p2_series[sname]],
                }
                for sname in sorted(TURNED_PHYSICAL_SERIES)
            }
        }

        # --- P3: slip mode on stall world S ---
        r_p3 = _find_plant_run(inputs, "P3", 3)
        wn3, h3 = r_p3["world"], float(r_p3["step"]["s"])
        w3 = inputs["worlds"][wn3]
        s3 = solved_map[wn3]
        c_p3 = d_float(w3["ion"]["start_mM"]["P"])
        c_n3 = d_float(w3["ion"]["start_mM"]["N"])
        x3 = (c_n3 / c_p3).ln()
        kap3 = d_float(w3["population"]["capacity_fmol_s"])
        j_s_fmol = (kap3 / Decimal(20)) * (c_p3 / consts.C_STD_MM) * (Decimal(1) - x3.exp())
        j_s_rotor = j_s_fmol * consts.N_F / s3["n_r"]
        r3_rate = s3["theta_step"] * j_s_rotor
        p3_theta = [
            s3["raw_vals"]["theta"][i] + r3_rate * d_frac(t_f, consts.prec)
            for i, t_f in enumerate(s3["out_fracs"])
        ]
        plants.append(
            _held_best_r_row(
                plant="P3",
                check="C3.1",
                series="theta",
                wn=wn3,
                step_s=h3,
                solved=s3,
                planted_vals=p3_theta,
                consts=consts,
            )
        )
        h3_f = Fraction(h3)
        n3 = (Fraction(w3["end_s"]) / h3_f).numerator
        reported_list.append(
            {
                "plant": "P3",
                "run": r_p3["name"],
                "ledger": "rotor_turns",
                "times_s": [float((i + 1) * h3_f) for i in range(n3)],
                "residual": [
                    fmt40(r3_rate * d_frac((i + 1) * h3_f, consts.prec)) for i in range(n3)
                ],
                "scale": [
                    fmt40(abs(r3_rate) * d_frac((i + 1) * h3_f, consts.prec)) for i in range(n3)
                ],
                "truncation": ["0"] * n3,
            }
        )

        # --- P4 (Arm 3): no load in reverse rate on L2-h ---
        r_p4 = _find_plant_run(inputs, "P4", 3)
        wn4, h4 = r_p4["world"], float(r_p4["step"]["s"])
        w4 = inputs["worlds"][wn4]
        s4 = solved_map[wn4]
        p4_rates_list = _compute_p4_segment_rates(w4, s4, consts)
        p4_series = _eval_held_planted_series(w4, consts, p4_rates_list)
        for sname in (
            "omega",
            "theta",
            "drag_heat",
            "population_work",
            "kinetic_heat",
            "forward",
            "reverse",
        ):
            plants.append(
                _held_best_r_row(
                    plant="P4",
                    check="C3.1",
                    series=sname,
                    wn=wn4,
                    step_s=h4,
                    solved=s4,
                    planted_vals=p4_series[sname],
                    consts=consts,
                )
            )
        planted_series["P4"] = {
            f"{wn4}|{h4}": {
                sname: {
                    "times_s": [float(t) for t in s4["out_fracs"]],
                    "value": [fmt40(v) for v in p4_series[sname]],
                }
                for sname in sorted(TURNED_PHYSICAL_SERIES)
            }
        }

        # --- P6 (Arm 3): per-Hz drag read as per-rad/s on H ---
        r_p6 = _find_plant_run(inputs, "P6", 3)
        wn6, h6 = r_p6["world"], float(r_p6["step"]["s"])
        w6 = inputs["worlds"][wn6]
        s6 = solved_map[wn6]
        p6_rates_list = _compute_p6_turned_rates(w6, s6, consts)
        p6_series = _eval_held_planted_series(w6, consts, p6_rates_list)
        for sname in (
            "omega",
            "theta",
            "drag_heat",
            "population_work",
            "kinetic_heat",
            "forward",
            "reverse",
        ):
            plants.append(
                _held_best_r_row(
                    plant="P6",
                    check="C3.1",
                    series=sname,
                    wn=wn6,
                    step_s=h6,
                    solved=s6,
                    planted_vals=p6_series[sname],
                    consts=consts,
                )
            )
        planted_series["P6"] = {
            f"{wn6}|{h6}": {
                sname: {
                    "times_s": [float(t) for t in s6["out_fracs"]],
                    "value": [fmt40(v) for v in p6_series[sname]],
                }
                for sname in sorted(TURNED_PHYSICAL_SERIES)
            }
        }

        # --- P8: angle advanced per fmol of cycles (L3-1) ---
        r_p8 = _find_plant_run(inputs, "P8", 3)
        wn8, h8 = r_p8["world"], float(r_p8["step"]["s"])
        w8 = inputs["worlds"][wn8]
        s8 = solved_map[wn8]
        fac8 = s8["n_r"] / consts.N_F
        p8_theta = [v * fac8 for v in s8["raw_vals"]["theta"]]
        plants.append(
            _held_best_r_row(
                plant="P8",
                check="C3.1",
                series="theta",
                wn=wn8,
                step_s=h8,
                solved=s8,
                planted_vals=p8_theta,
                consts=consts,
            )
        )
        h8_f = Fraction(h8)
        n8 = (Fraction(w8["end_s"]) / h8_f).numerator
        om8 = s8["seg_data"][0]["omega"]
        r8_rate = om8 * (fac8 - Decimal(1))
        reported_list.append(
            {
                "plant": "P8",
                "run": r_p8["name"],
                "ledger": "rotor_turns",
                "times_s": [float((i + 1) * h8_f) for i in range(n8)],
                "residual": [
                    fmt40(r8_rate * d_frac((i + 1) * h8_f, consts.prec)) for i in range(n8)
                ],
                "scale": [
                    fmt40(abs(r8_rate) * d_frac((i + 1) * h8_f, consts.prec)) for i in range(n8)
                ],
                "truncation": ["0"] * n8,
            }
        )

        # --- P9: drag torque lagged one step (L2-0) ---
        r_p9 = _find_plant_run(inputs, "P9", 3)
        wn9, h9 = r_p9["world"], float(r_p9["step"]["s"])
        w9 = inputs["worlds"][wn9]
        s9 = solved_map[wn9]
        h9_f = Fraction(h9)
        h9_dec = d_frac(h9_f, consts.prec)
        n9 = (Fraction(w9["end_s"]) / h9_f).numerator
        th9 = s9["thermal"]
        gamma9 = s9["gamma"]
        theta_step9 = s9["theta_step"]
        n_r9 = s9["n_r"]
        r9 = theta_step9 * theta_step9 * gamma9 / th9.kBT_pNnm
        pop9 = w9["population"]
        lam9 = d_float(pop9["load_share"])
        kap9 = d_float(pop9["capacity_fmol_s"])
        c_p9 = d_float(w9["ion"]["start_mM"]["P"])
        c_n9 = d_float(w9["ion"]["start_mM"]["N"])
        bp9 = kap9 * c_p9 * consts.N_F / n_r9
        bm9 = kap9 * c_n9 * consts.N_F / n_r9
        w0_9 = -theta_step9 * s9["segs"][0]["tau"] / th9.kBT_pNnm

        j_prev = Decimal(0)
        theta_cum = Decimal(0)
        r9_cum = Decimal(0)
        sr9_cum = Decimal(0)
        coeff_r9 = n_r9 * gamma9 * theta_step9 * theta_step9 * h9_dec * consts.PN_NM_TO_PJ

        out_set9 = {t_f: idx for idx, t_f in enumerate(s9["out_fracs"])}
        p9_theta_out = [Decimal(0)] * len(s9["out_fracs"])
        p9_omega_out = [Decimal(0)] * len(s9["out_fracs"])
        t9_steps: list[float] = []
        r9_steps: list[str] = []
        sr9_steps: list[str] = []

        for step_i in range(1, n9 + 1):
            w_lag = w0_9 + r9 * j_prev
            j_cur = bp9 * (-lam9 * w_lag).exp() - bm9 * ((Decimal(1) - lam9) * w_lag).exp()
            theta_cum += theta_step9 * h9_dec * j_cur
            dr9 = coeff_r9 * j_cur * (j_prev - j_cur)
            r9_cum += dr9
            sr9_cum += abs(dr9)
            t_cur_f = step_i * h9_f
            t9_steps.append(float(t_cur_f))
            r9_steps.append(fmt40(r9_cum))
            sr9_steps.append(fmt40(sr9_cum))
            if t_cur_f in out_set9:
                oi = out_set9[t_cur_f]
                p9_theta_out[oi] = theta_cum
                p9_omega_out[oi] = theta_step9 * j_cur
            j_prev = j_cur

        plants.append(
            _held_best_r_row(
                plant="P9",
                check="C3.1",
                series="theta",
                wn=wn9,
                step_s=h9,
                solved=s9,
                planted_vals=p9_theta_out,
                consts=consts,
            )
        )
        reported_list.append(
            {
                "plant": "P9",
                "run": r_p9["name"],
                "ledger": "rotor_energy",
                "times_s": t9_steps,
                "residual": r9_steps,
                "scale": sr9_steps,
                "truncation": ["0"] * n9,
            }
        )
        planted_series["P9"] = {
            f"{wn9}|{h9}": {
                "omega": {
                    "times_s": [float(t) for t in s9["out_fracs"]],
                    "value": [fmt40(v) for v in p9_omega_out],
                },
                "theta": {
                    "times_s": [float(t) for t in s9["out_fracs"]],
                    "value": [fmt40(v) for v in p9_theta_out],
                },
            }
        }

        # --- P10: rows read one output late on L1-0 (C3.2 E on theta, drag_heat at t = 0) ---
        s10 = solved_map[p10_world]
        for sname in ("theta", "drag_heat"):
            v_next = s10["raw_vals"][sname][1]
            plants.append(
                _make_plant_row(
                    plant="P10",
                    check="C3.2",
                    series=sname,
                    cls="E",
                    world=p10_world,
                    step_s=p10_step_s,
                    time_s=0.0,
                    honest="0",
                    planted=fmt40(v_next),
                    distance=fmt40(abs(v_next)),
                    expected_tolerance="0",
                    margin=None,
                    no_margin=True,
                    expected_count=1,
                    planted_order=None,
                )
            )

        # --- P22: D453 blind-spot probe on SR-h / inv-SR (CRITERIA.md §4) ---
        r_p22 = _find_plant_run(inputs, "P22", 3)
        wn22, h22 = r_p22["world"], float(r_p22["step"]["s"])
        s22 = solved_map[wn22]
        sd22 = s22["seg_data"][0]
        jp22 = sd22["J_plus"]
        jm22 = sd22["J_minus"]
        eps20 = consts.TWO_POW_NEG_20
        r_p22_val = (eps20 * jp22) / ((Decimal(1) + eps20) * jp22 + jm22)
        t_end22 = s22["out_fracs"][-1]
        e_gap22 = compute_e_gap_held(consts, s22["seg_data"], t_end22, Fraction(h22))
        margin22 = r_p22_val / e_gap22
        plants.append(
            _make_plant_row(
                plant="P22",
                check="C3.1",
                series=GAP_SERIES,
                cls="R",
                world=wn22,
                step_s=h22,
                time_s=float(t_end22),
                honest="0",
                planted=fmt40(r_p22_val),
                distance=fmt40(r_p22_val),
                expected_tolerance=fmt40(e_gap22),
                margin=fmt40(margin22),
                no_margin=False,
                expected_count=None,
                planted_order=None,
            )
        )

    return plants, reported_list, planted_series


def _compute_p4_segment_rates(
    world: dict[str, Any], solved: dict[str, Any], consts: Constants
) -> list[dict[str, Decimal]]:
    with localcontext() as ctx:
        ctx.prec = consts.prec
        pop = world["population"]
        th = solved["thermal"]
        theta_step = solved["theta_step"]
        gamma = solved["gamma"]
        n_r = solved["n_r"]
        nr_over_nf = n_r / consts.N_F
        nf_over_nr = consts.N_F / n_r
        c_p = d_float(world["ion"]["start_mM"]["P"])
        c_n = d_float(world["ion"]["start_mM"]["N"])
        x = (c_n / c_p).ln()
        kap = d_float(pop["capacity_fmol_s"])
        lam = d_float(pop["load_share"])
        bp = kap * c_p * nf_over_nr
        bm = kap * c_n * nf_over_nr
        r = theta_step * theta_step * gamma / th.kBT_pNnm

        out: list[dict[str, Decimal]] = []
        for seg in solved["segs"]:
            tau_x = seg["tau"]
            w0 = -theta_step * tau_x / th.kBT_pNnm
            j_p = solve_p4_root(bp, bm, lam, w0, r, prec=consts.prec)
            w_p = w0 + r * j_p
            e_fac = (-lam * w_p).exp()
            jp = bp * e_fac
            jm = bm * e_fac
            om = theta_step * j_p
            out.append(
                {
                    "theta": om,
                    "omega": om,
                    "drag_heat": n_r * gamma * om * om * consts.PN_NM_TO_PJ,
                    "external_work": n_r * tau_x * om * consts.PN_NM_TO_PJ,
                    "population_work": n_r * th.kBT_pNnm * j_p * w_p * consts.PN_NM_TO_PJ,
                    "kinetic_heat": -n_r * th.kBT_pNnm * j_p * (x + w_p) * consts.PN_NM_TO_PJ,
                    "forward": jp * nr_over_nf,
                    "reverse": jm * nr_over_nf,
                }
            )
        return out


def _compute_p6_turned_rates(
    world: dict[str, Any], solved: dict[str, Any], consts: Constants
) -> list[dict[str, Decimal]]:
    with localcontext() as ctx:
        ctx.prec = consts.prec
        pop = world["population"]
        th = solved["thermal"]
        theta_step = solved["theta_step"]
        gamma_p = d_float(world["rotor"]["drag"]["value"])  # per-Hz read as per-rad/s!
        n_r = solved["n_r"]
        nr_over_nf = n_r / consts.N_F
        nf_over_nr = consts.N_F / n_r
        c_p = d_float(world["ion"]["start_mM"]["P"])
        c_n = d_float(world["ion"]["start_mM"]["N"])
        x = (c_n / c_p).ln()
        kap = d_float(pop["capacity_fmol_s"])
        lam = d_float(pop["load_share"])
        bp = kap * c_p * nf_over_nr
        bm = kap * c_n * nf_over_nr
        r_p = theta_step * theta_step * gamma_p / th.kBT_pNnm

        out: list[dict[str, Decimal]] = []
        for seg in solved["segs"]:
            tau_x = seg["tau"]
            w0 = -theta_step * tau_x / th.kBT_pNnm
            root = solve_root_bracketed(bp, bm, lam, w0, r_p, x, prec=consts.prec)
            om = theta_step * root.j_star
            out.append(
                {
                    "theta": om,
                    "omega": om,
                    "drag_heat": n_r * gamma_p * om * om * consts.PN_NM_TO_PJ,
                    "external_work": n_r * tau_x * om * consts.PN_NM_TO_PJ,
                    "population_work": n_r
                    * th.kBT_pNnm
                    * root.j_star
                    * root.w_star
                    * consts.PN_NM_TO_PJ,
                    "kinetic_heat": -n_r
                    * th.kBT_pNnm
                    * root.j_star
                    * root.X_star
                    * consts.PN_NM_TO_PJ,
                    "forward": root.j_plus * nr_over_nf,
                    "reverse": root.j_minus * nr_over_nf,
                }
            )
        return out


def _arm4_expected_s_tolerances(
    world: dict[str, Any],
    solved4: dict[str, Any],
    steps_s: list[float],
    consts: Constants,
) -> dict[str, Decimal]:
    """Compute LAWS.md §10 expected honest Class-S tolerances tau_expected = 3*est + e_round."""
    h1, h2, h3 = sorted(steps_s, reverse=True)
    ars1 = integrate_arm4_ars222(world, consts, Fraction(h1))["records"]
    ars2 = integrate_arm4_ars222(world, consts, Fraction(h2))["records"]
    ars3 = integrate_arm4_ars222(world, consts, Fraction(h3))["records"]

    cmp_fracs = [Fraction(t) for t in world["compare_s"]]
    p = solved4["params"]
    recs_a = solved4["traj_a"]["records"]
    t_last = cmp_fracs[-1]
    s3_cnt = (t_last / Fraction(h3)).numerator
    c_max = max(abs(recs_a[t]["values"]["m"]) for t in solved4["traj_a"]["outputs"])

    # Compute S_r for forward/reverse across unlocked segments
    def _sr_steps(sname: str) -> int:
        if sname not in ("forward", "reverse"):
            return 0
        first_sign = 0
        rev_seen = False
        sr = 0
        for seg in p.segments:
            if seg["lock"] == 1:
                continue
            dm = recs_a[seg["to_frac"]]["values"]["m"] - recs_a[seg["from_frac"]]["values"]["m"]
            cur_sign = 1 if dm > 0 else (-1 if dm < 0 else 0)
            if cur_sign != 0:
                if first_sign == 0:
                    first_sign = cur_sign
                elif cur_sign != first_sign:
                    rev_seen = True
            is_larger = (sname == "forward" and cur_sign >= 0) or (
                sname == "reverse" and cur_sign <= 0
            )
            if rev_seen and is_larger:
                sr += ((seg["to_frac"] - seg["from_frac"]) / Fraction(h3)).numerator
        return sr

    out_idx = {Fraction(t): i for i, t in enumerate(world["outputs_s"])}
    w_json = solved4["world_json"]["series"]
    tols: dict[str, Decimal] = {}
    with localcontext() as ctx:
        ctx.prec = consts.prec
        for sname in ARM4_PHYSICAL_SERIES:
            d2 = Decimal(0)
            d1 = Decimal(0)
            for t_f in cmp_fracs:
                if w_json[sname]["class"][out_idx[t_f]] != "S":
                    continue
                d2 = max(d2, abs(ars2[t_f][sname] - ars1[t_f][sname]))
                d1 = max(d1, abs(ars3[t_f][sname] - ars2[t_f][sname]))
            est = max(d1 / Decimal(3), d2 / Decimal(12))
            scale_last = recs_a[t_last]["scales"][sname]
            if sname == "omega":
                scale_last = max(
                    recs_a[t_f]["scales"]["omega"]
                    for t_f in cmp_fracs
                    if w_json["omega"]["class"][out_idx[t_f]] == "S"
                )
            sr = _sr_steps(sname)
            rev_term = Decimal(2) * Decimal(sr + 1) * consts.U * c_max if sr > 0 else Decimal(0)
            e_round = Decimal(CEILING_K4) * Decimal(s3_cnt + 1) * consts.U * scale_last + rev_term
            tols[sname] = Decimal(3) * est + e_round
    return tols


def build_arm4_plants(
    inputs: dict[str, Any],
    solved4_map: dict[str, dict[str, Any]],
    consts: Constants,
    *,
    w4a_name: str,
    restart_time_s: float,
    restart_step_s: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Compute all 15 Arm 4 plant rows (P7, P11-P16), plants_reported, and planted_series."""
    plants: list[dict[str, Any]] = []
    reported_list: list[dict[str, Any]] = []
    planted_series: dict[str, Any] = {}

    w = inputs["worlds"][w4a_name]
    s4 = solved4_map[w4a_name]
    p = s4["params"]
    recs_a = s4["traj_a"]["records"]
    out_fracs: list[Fraction] = s4["traj_a"]["outputs"]
    cmp_fracs = [Fraction(t) for t in w["compare_s"]]
    w_json = s4["world_json"]["series"]
    out_idx = {t_f: i for i, t_f in enumerate(out_fracs)}

    steps_s = _world_steps_map(inputs)[w4a_name]
    h1, h2, h3 = sorted(steps_s, reverse=True)
    h3_f = Fraction(h3)
    tau_s = _arm4_expected_s_tolerances(w, s4, steps_s, consts)
    e_j_max = s4["e_j_max"]
    w_max = s4["extrema"]["max"]["w"]

    def _c42_bound(ident: str, oi: int, t_f: Fraction) -> Decimal:
        with localcontext() as ctx:
            ctx.prec = consts.prec
            s_cnt = (t_f / h3_f).numerator
            t_dec = d_frac(t_f, consts.prec)
            k4_s_u = Decimal(CEILING_K4) * Decimal(s_cnt + 1) * consts.U
            if ident == "material":
                return k4_s_u * (p.n_p0 + p.n_n0)
            if ident == "turns":
                s_theta = recs_a[t_f]["scales"]["theta"]
                s_m = s4["s_m_by_out"][oi]
                return (
                    k4_s_u * (s_theta + p.theta_step * p.nf_over_nr * (p.n_n0 + s_m))
                    + Decimal(2) * p.theta_step * e_j_max * t_dec
                )
            if ident == "rotor_energy":
                s_wp = recs_a[t_f]["scales"]["population_work"]
                s_wx = recs_a[t_f]["scales"]["external_work"]
                s_d = recs_a[t_f]["scales"]["drag_heat"]
                return (
                    k4_s_u * (s_wp + s_wx + s_d)
                    + Decimal(2)
                    * p.n_r
                    * p.thermal.kBT_pNnm
                    * w_max
                    * e_j_max
                    * t_dec
                    * consts.PN_NM_TO_PJ
                )
            raise ValueError(f"Unknown C4.2 identity {ident}")

    def _best_s_row(
        plant: str,
        sname: str,
        planted_by_t: dict[Fraction, Decimal],
        *,
        planted_order: str | None = None,
    ) -> dict[str, Any]:
        with localcontext() as ctx:
            ctx.prec = consts.prec
            best_dist = Decimal(-1)
            best_t = cmp_fracs[0]
            for t_f in cmp_fracs:
                if w_json[sname]["class"][out_idx[t_f]] != "S":
                    continue
                d = abs(planted_by_t[t_f] - recs_a[t_f]["values"][sname])
                if d > best_dist:
                    best_dist = d
                    best_t = t_f
            hon = recs_a[best_t]["values"][sname]
            plt = planted_by_t[best_t]
            tol = tau_s[sname]
            margin = best_dist / tol
            return _make_plant_row(
                plant=plant,
                check="C4.1",
                series=sname,
                cls="S",
                world=w4a_name,
                step_s=h3,
                time_s=float(best_t),
                honest=fmt40(hon),
                planted=fmt40(plt),
                distance=fmt40(best_dist),
                expected_tolerance=fmt40(tol),
                margin=fmt40(margin),
                no_margin=False,
                expected_count=None,
                planted_order=planted_order,
            )

    def _best_c42_row(plant: str, ident: str, res_by_out: list[Decimal]) -> dict[str, Any]:
        with localcontext() as ctx:
            ctx.prec = consts.prec
            best_m = Decimal(-1)
            best_row: dict[str, Any] | None = None
            for oi, t_f in enumerate(out_fracs):
                if t_f == 0:
                    continue
                rv = res_by_out[oi]
                dist = abs(rv)
                tol = _c42_bound(ident, oi, t_f)
                m = dist / tol
                if m > best_m:
                    best_m = m
                    best_row = _make_plant_row(
                        plant=plant,
                        check="C4.2",
                        series=ident,
                        cls="R",
                        world=w4a_name,
                        step_s=h3,
                        time_s=float(t_f),
                        honest="0",
                        planted=fmt40(rv),
                        distance=fmt40(dist),
                        expected_tolerance=fmt40(tol),
                        margin=fmt40(m),
                        no_margin=False,
                    )
            assert best_row is not None
            return best_row

    with localcontext() as ctx:
        ctx.prec = consts.prec

        # --- P7: dm/dt = J+ on W4a h=0.0078125 ---
        r_p7 = _find_plant_run(inputs, "P7", 4)
        p7_exact = integrate_arm4_p7_exact(w, consts, h3_f, stages=5)
        p7_ars = integrate_arm4_ars222(w, consts, h3_f, p7_mode=True)
        p7_recs = p7_exact["records"]

        for sname in ("n_P", "n_N", "V_PN"):
            plants.append(_best_s_row("P7", sname, {t: p7_recs[t][sname] for t in out_fracs}))
        p7_turns_res = [
            p7_recs[t_f]["theta"] - p.theta_step * p.nf_over_nr * (p7_recs[t_f]["n_N"] - p.n_n0)
            for t_f in out_fracs
        ]
        plants.append(_best_c42_row("P7", "turns", p7_turns_res))

        # plants_reported for P7 (material and energy)
        ex_steps = p7_exact["step_residuals"]
        ars_steps = p7_ars["step_residuals"]
        t_steps = [e["t_s"] for e in ex_steps]
        reported_list.append(
            {
                "plant": "P7",
                "run": r_p7["name"],
                "ledger": "material",
                "times_s": t_steps,
                "residual": [fmt40(e["R7m"]) for e in ex_steps],
                "scale": [fmt40(e["s_R7m"]) for e in ex_steps],
                "truncation": [
                    fmt40(Decimal(3) * abs(e["R7m"] - a["R7m"]))
                    for e, a in zip(ex_steps, ars_steps, strict=True)
                ],
            }
        )
        reported_list.append(
            {
                "plant": "P7",
                "run": r_p7["name"],
                "ledger": "energy",
                "times_s": t_steps,
                "residual": [fmt40(e["R7e"]) for e in ex_steps],
                "scale": [fmt40(e["s_R7e"]) for e in ex_steps],
                "truncation": [
                    fmt40(Decimal(3) * abs(e["R7e"] - a["R7e"]))
                    for e, a in zip(ex_steps, ars_steps, strict=True)
                ],
            }
        )
        planted_series["P7"] = {
            f"{w4a_name}|{h3}": {
                sname: {
                    "times_s": [float(t) for t in out_fracs],
                    "value": [fmt40(p7_recs[t][sname]) for t in out_fracs],
                }
                for sname in ("V_PN", "n_N", "n_P")
            }
        }

        # --- P11: n_P(t) = n_P(0) ---
        p11_mat = [p.n_p0 + recs_a[t]["values"]["n_N"] - p.n_p0 - p.n_n0 for t in out_fracs]
        plants.append(_best_c42_row("P11", "material", p11_mat))
        plants.append(_best_s_row("P11", "n_P", {t: p.n_p0 for t in out_fracs}))

        # --- P12: theta_p = Theta * (n_f / N_r) * forward ---
        p12_theta_map = {
            t: p.theta_step * p.nf_over_nr * recs_a[t]["values"]["forward"] for t in out_fracs
        }
        p12_turns = [
            p12_theta_map[t] - p.theta_step * p.nf_over_nr * (recs_a[t]["values"]["n_N"] - p.n_n0)
            for t in out_fracs
        ]
        plants.append(_best_c42_row("P12", "turns", p12_turns))
        plants.append(_best_s_row("P12", "theta", p12_theta_map))

        # --- P13: drag_heat halved ---
        half = Decimal("0.5")
        p13_dh_map = {t: half * recs_a[t]["values"]["drag_heat"] for t in out_fracs}
        p13_re = [
            recs_a[t]["values"]["population_work"]
            + recs_a[t]["values"]["external_work"]
            - p13_dh_map[t]
            for t in out_fracs
        ]
        plants.append(_best_c42_row("P13", "rotor_energy", p13_re))
        plants.append(_best_s_row("P13", "drag_heat", p13_dh_map))

        # --- P14: explicit Euler at the three registered steps ---
        eul1 = integrate_arm4_euler(w, consts, Fraction(h1))
        eul2 = integrate_arm4_euler(w, consts, Fraction(h2))
        eul3 = integrate_arm4_euler(w, consts, Fraction(h3))
        ln2 = Decimal(2).ln()
        for sname in ("n_N", "V_PN", "theta"):
            d2_e = max(abs(eul2[t][sname] - eul1[t][sname]) for t in cmp_fracs)
            d1_e = max(abs(eul3[t][sname] - eul2[t][sname]) for t in cmp_fracs)
            order_e = (d2_e / d1_e).ln() / ln2
            plants.append(
                _best_s_row(
                    "P14",
                    sname,
                    {t: eul3[t][sname] for t in out_fracs},
                    planted_order=fmt40(order_e),
                )
            )
        planted_series["P14"] = {
            f"{w4a_name}|{h_val}": {
                sname: {
                    "times_s": [float(t) for t in out_fracs],
                    "value": [fmt40(eul_recs[t][sname]) for t in out_fracs],
                }
                for sname in sorted(ARM4_PHYSICAL_SERIES)
            }
            for h_val, eul_recs in ((h1, eul1), (h2, eul2), (h3, eul3))
        }

        # --- P15: lock creep theta_p = theta(t_lock) + 2^-20 * Theta * (t - t_lock) ---
        lock_seg = next(seg for seg in p.segments if seg["lock"] == 1)
        t_lock = lock_seg["from_frac"]
        t_unlock = lock_seg["to_frac"]
        lock_outs = [t for t in out_fracs if t_lock < t <= t_unlock]
        th_lock = recs_a[t_lock]["values"]["theta"]
        t_best15 = lock_outs[-1]
        creep_max = consts.TWO_POW_NEG_20 * p.theta_step * d_frac(t_best15 - t_lock, consts.prec)
        plants.append(
            _make_plant_row(
                plant="P15",
                check="C4.3",
                series="theta",
                cls="E",
                world=w4a_name,
                step_s=h3,
                time_s=float(t_best15),
                honest=fmt40(th_lock),
                planted=fmt40(th_lock + creep_max),
                distance=fmt40(creep_max),
                expected_tolerance="0",
                margin=None,
                no_margin=True,
                expected_count=len(lock_outs),
                planted_order=None,
            )
        )

        # --- P16: restart rows read against uninterrupted run's next output ---
        t_rst = Fraction(restart_time_s)
        idx_rst = out_idx[t_rst]
        diff_count = 0
        best_d16 = Decimal(-1)
        best_i16 = idx_rst
        for i in range(idx_rst, len(out_fracs) - 1):
            v_cur = recs_a[out_fracs[i]]["values"]["theta"]
            v_nxt = recs_a[out_fracs[i + 1]]["values"]["theta"]
            d = abs(v_nxt - v_cur)
            if d > 0:
                diff_count += 1
                if d > best_d16:
                    best_d16 = d
                    best_i16 = i
        v_hon16 = recs_a[out_fracs[best_i16]]["values"]["theta"]
        v_plt16 = recs_a[out_fracs[best_i16 + 1]]["values"]["theta"]
        plants.append(
            _make_plant_row(
                plant="P16",
                check="C4.3",
                series="theta",
                cls="E",
                world=w4a_name,
                step_s=restart_step_s,
                time_s=float(out_fracs[best_i16]),
                honest=fmt40(v_hon16),
                planted=fmt40(v_plt16),
                distance=fmt40(best_d16),
                expected_tolerance="0",
                margin=None,
                no_margin=True,
                expected_count=diff_count,
                planted_order=None,
            )
        )

    return plants, reported_list, planted_series


def build_arm5_plants(
    inputs: dict[str, Any],
    solved_map: dict[str, dict[str, Any]],
    consts: Constants,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Compute all 14 Arm 5 plant rows (P4, P5, P6, P17), plants_reported, planted_series."""
    plants: list[dict[str, Any]] = []
    reported_list: list[dict[str, Any]] = []
    planted_series: dict[str, Any] = {}

    with localcontext() as ctx:
        ctx.prec = consts.prec

        # --- P4 on T5c ---
        r_p4 = _find_plant_run(inputs, "P4", 5)
        wn4, h4 = r_p4["world"], float(r_p4["step"]["s"])
        w4 = inputs["worlds"][wn4]
        s4 = solved_map[wn4]
        p4_rates = _compute_p4_segment_rates(w4, s4, consts)
        p4_series = _eval_held_planted_series(w4, consts, p4_rates)
        for sname in (
            "omega",
            "theta",
            "drag_heat",
            "population_work",
            "kinetic_heat",
            "forward",
            "reverse",
            "external_work",
        ):
            plants.append(
                _held_best_r_row(
                    plant="P4",
                    check="C5.1",
                    series=sname,
                    wn=wn4,
                    step_s=h4,
                    solved=s4,
                    planted_vals=p4_series[sname],
                    consts=consts,
                )
            )
        planted_series["P4"] = {
            f"{wn4}|{h4}": {
                sname: {
                    "times_s": [float(t) for t in s4["out_fracs"]],
                    "value": [fmt40(v) for v in p4_series[sname]],
                }
                for sname in sorted(TURNED_PHYSICAL_SERIES)
            }
        }

        # --- P5 on T5f: mean-speed shortcut drag heat ---
        r_p5 = _find_plant_run(inputs, "P5", 5)
        wn5, h5 = r_p5["world"], float(r_p5["step"]["s"])
        w5 = inputs["worlds"][wn5]
        s5 = solved_map[wn5]
        gamma5 = s5["gamma"]
        n_r5 = s5["n_r"]
        p5_dh_out: list[Decimal] = []
        for idx, t_f in enumerate(s5["out_fracs"]):
            if t_f == 0:
                p5_dh_out.append(Decimal(0))
            else:
                th = s5["raw_vals"]["theta"][idx]
                p5_dh_out.append(
                    n_r5 * gamma5 * th * th / d_frac(t_f, consts.prec) * consts.PN_NM_TO_PJ
                )
        plants.append(
            _held_best_r_row(
                plant="P5",
                check="C5.1",
                series="drag_heat",
                wn=wn5,
                step_s=h5,
                solved=s5,
                planted_vals=p5_dh_out,
                consts=consts,
            )
        )
        # plants_reported for P5 at every step time
        h5_f = Fraction(h5)
        n5 = (Fraction(w5["end_s"]) / h5_f).numerator
        t5_steps: list[float] = []
        r5_steps: list[str] = []
        sr5_steps: list[str] = []
        th_cur = Decimal(0)
        dh_cur = Decimal(0)
        h5_dec = d_frac(h5_f, consts.prec)
        for step_i in range(n5):
            t_n = step_i * h5_f
            t_next = (step_i + 1) * h5_f
            sd = s5["seg_data"][_active_seg_idx(s5["segs"], t_n)]
            th_cur += sd["rates"]["theta"] * h5_dec
            dh_cur += sd["rates"]["drag_heat"] * h5_dec
            d_short = (
                n_r5 * gamma5 * th_cur * th_cur / d_frac(t_next, consts.prec) * consts.PN_NM_TO_PJ
            )
            res_5 = dh_cur - d_short
            t5_steps.append(float(t_next))
            r5_steps.append(fmt40(res_5))
            sr5_steps.append(fmt40(dh_cur + d_short))
        reported_list.append(
            {
                "plant": "P5",
                "run": r_p5["name"],
                "ledger": "rotor_energy",
                "times_s": t5_steps,
                "residual": r5_steps,
                "scale": sr5_steps,
                "truncation": ["0"] * n5,
            }
        )

        # --- P6 on T5f: per-Hz drag read as per-rad/s (free rotor divided by 2*pi) ---
        r_p6 = _find_plant_run(inputs, "P6", 5)
        wn6, h6 = r_p6["world"], float(r_p6["step"]["s"])
        s6 = solved_map[wn6]
        inv_2pi = Decimal(1) / consts.TWO_PI
        p6_series = {
            sname: [v * inv_2pi for v in s6["raw_vals"][sname]] for sname in FREE_PHYSICAL_SERIES
        }
        for sname in ("omega", "theta", "drag_heat", "external_work"):
            plants.append(
                _held_best_r_row(
                    plant="P6",
                    check="C5.1",
                    series=sname,
                    wn=wn6,
                    step_s=h6,
                    solved=s6,
                    planted_vals=p6_series[sname],
                    consts=consts,
                )
            )
        planted_series["P6"] = {
            f"{wn6}|{h6}": {
                sname: {
                    "times_s": [float(t) for t in s6["out_fracs"]],
                    "value": [fmt40(v) for v in p6_series[sname]],
                }
                for sname in sorted(FREE_PHYSICAL_SERIES)
            }
        }

        # --- P17 on T5f: zero-torque residence creep theta_p = theta + h * tau_high / gamma ---
        tau_high = max(abs(seg["tau"]) for seg in s5["segs"])
        shift17 = d_frac(h5_f, consts.prec) * tau_high / gamma5
        out_fracs5 = s5["out_fracs"]
        out_idx5 = {t_f: i for i, t_f in enumerate(out_fracs5)}
        p17_times: list[Fraction] = []
        for seg in s5["segs"]:
            if seg["tau"] == 0:
                seg_outs = [t for t in out_fracs5 if seg["from_frac"] <= t <= seg["to_frac"]]
                if len(seg_outs) >= 2:
                    p17_times.extend(seg_outs[1:])
        t_pick17 = p17_times[0]
        th_hon17 = s5["raw_vals"]["theta"][out_idx5[t_pick17]]
        plants.append(
            _make_plant_row(
                plant="P17",
                check="C5.2",
                series="theta",
                cls="E",
                world=wn5,
                step_s=h5,
                time_s=float(t_pick17),
                honest=fmt40(th_hon17),
                planted=fmt40(th_hon17 + shift17),
                distance=fmt40(shift17),
                expected_tolerance="0",
                margin=None,
                no_margin=True,
                expected_count=len(p17_times),
                planted_order=None,
            )
        )

    return plants, reported_list, planted_series


def build_arm6_plants(
    world_order: list[str],
    solved6_map: dict[str, dict[str, Any]],
    consts: Constants,
) -> list[dict[str, Any]]:
    """Compute all 10 Arm 6 plant rows (P18:4, P19:1, P20:2, P21:3)."""
    plants: list[dict[str, Any]] = []
    w_a, w_b, w_c = world_order
    sa = solved6_map[w_a]

    with localcontext() as ctx:
        ctx.prec = consts.prec
        mu_p = sa["mu_plus"]
        mu_m = sa["mu_minus"]
        mu_net = mu_p - mu_m
        m_lanes = Decimal(sa["m_lanes"])
        end_a = sa["end_s"]

        # P18: holds from forward events alone (4 series, E)
        p_diff18 = Decimal(1) - (-mu_m).exp()
        cnt18 = int((m_lanes * p_diff18).to_integral_value())
        for sname, sign in (
            ("supplied_drive_hi", Decimal(1)),
            ("supplied_drive_lo", Decimal(-1)),
            ("supplied_load_lo", Decimal(1)),
            ("supplied_load_hi", Decimal(-1)),
        ):
            hon = sign * mu_net
            plt = sign * mu_p
            plants.append(
                _make_plant_row(
                    plant="P18",
                    check="C6.1",
                    series=sname,
                    cls="E",
                    world=w_a,
                    step_s=None,
                    time_s=end_a,
                    honest=fmt40(hon),
                    planted=fmt40(plt),
                    distance=fmt40(mu_m),
                    expected_tolerance="0",
                    margin=None,
                    no_margin=True,
                    expected_count=cnt18,
                    planted_order=None,
                )
            )

        # P19: final state as (start + n+) mod 3 (1 series, E)
        # Pr(n- != 0 mod 3) = (2/3) * (1 - exp(-1.5*mu_m) * cos(sqrt(3)/2 * mu_m))
        # Using Taylor cos only if exp(-1.5*mu_m) > 1e-60; for mu_m ~ 100 it is ~1e-69!
        damp = (-Decimal("1.5") * mu_m).exp()
        cos_val = (
            Decimal(1)
            if damp < Decimal("1e-50")
            else Decimal.from_float(
                __import__("math").cos(float(Decimal(3).sqrt() * Decimal("0.5") * mu_m))
            )
        )
        p_diff19 = (Decimal(2) / Decimal(3)) * (Decimal(1) - damp * cos_val)
        cnt19 = int((m_lanes * p_diff19).to_integral_value())
        plants.append(
            _make_plant_row(
                plant="P19",
                check="C6.1",
                series="final",
                cls="E",
                world=w_a,
                step_s=None,
                time_s=end_a,
                honest="0",
                planted="1",
                distance="1",
                expected_tolerance="0",
                margin=None,
                no_margin=True,
                expected_count=cnt19,
                planted_order=None,
            )
        )

        # P20: load pair work omitted (reservoir_work, heat = A * nu; C6.2 R)
        e_b = compute_e_b_register(consts, mu_p, mu_m, sa["drive_a"], sa["load_w"], sa["k0"])
        hon20 = sa["affinity"] * mu_net
        plt20 = sa["drive_a"] * mu_net
        dist20 = abs(plt20 - hon20)
        margin20 = dist20 / e_b
        for sname in ("reservoir_work", "heat"):
            plants.append(
                _make_plant_row(
                    plant="P20",
                    check="C6.2",
                    series=sname,
                    cls="R",
                    world=w_a,
                    step_s=None,
                    time_s=end_a,
                    honest=fmt40(hon20),
                    planted=fmt40(plt20),
                    distance=fmt40(dist20),
                    expected_tolerance=fmt40(e_b),
                    margin=fmt40(margin20),
                    no_margin=False,
                )
            )

        # P21: cyclic cross-world scoring (G6a->G6b, G6b->G6c, G6c->G6a; C6.3 Z, ratio)
        pairs = [(w_a, w_b), (w_b, w_c), (w_c, w_a)]
        for w_lanes, w_ref in pairs:
            sl = solved6_map[w_lanes]
            sr = solved6_map[w_ref]
            z_abs = abs(sl["affinity"] - sr["affinity"]) / sr["ratio_se"]
            margin21 = z_abs / Decimal(6)
            plants.append(
                _make_plant_row(
                    plant="P21",
                    check="C6.3",
                    series="ratio",
                    cls="Z",
                    world=w_lanes,
                    step_s=None,
                    time_s=sl["end_s"],
                    honest=fmt40(sr["affinity"]),
                    planted=fmt40(sl["affinity"]),
                    distance=fmt40(z_abs),
                    expected_tolerance="6",
                    margin=fmt40(margin21),
                    no_margin=False,
                )
            )

    return plants


# ---------------------------------------------------------------------------
# Whole-file checks (Check 8 Schedules & Check 11 Power)
# ---------------------------------------------------------------------------


def build_check8_schedules(inputs: dict[str, Any], world_names: list[str]) -> dict[str, Any]:
    """Check 8 (SPEC.md §8): exact rational divisibility of all times by coarsest step."""
    world_steps: dict[str, set[Fraction]] = {}
    for run in inputs["runs"]:
        if run["world"] in world_names and run["step"] is not None:
            world_steps.setdefault(run["world"], set()).add(Fraction(run["step"]["s"]))
    retry_a4 = Fraction(inputs["retry"]["arm4_step_s"])
    for run in inputs["runs"]:
        if run["world"] in world_names and int(run["arm"]) == 4:
            world_steps.setdefault(run["world"], set()).add(retry_a4)

    bad_count = 0
    for wn in world_names:
        w = inputs["worlds"][wn]
        if "register" in w:
            continue
        h_coarse = max(world_steps[wn])
        times: list[float] = [w["end_s"]]
        times.extend(w.get("outputs_s", []))
        times.extend(w.get("compare_s") or [])
        times.extend(t for t, _ in w.get("torque_pN_nm", []))
        times.extend(t for t, _ in w.get("lock", []))
        for run in inputs["runs"]:
            if run["world"] == wn and run["role"] == "support" and run.get("variant"):
                # Parse "restart at <t> s"
                parts = run["variant"].split()
                if len(parts) >= 3 and parts[0] == "restart" and parts[1] == "at":
                    times.append(float(parts[2]))
        for t in times:
            if (Fraction(t) / h_coarse).denominator != 1:
                bad_count += 1
    return {
        "name": "8",
        "residual": str(bad_count),
        "bound": "0",
        "passes": bad_count == 0,
    }


def build_check11_power(
    plants: list[dict[str, Any]], consts: Constants
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Check 11 (SPEC.md §8): every plant margin >= 10 and P14 planted_order <= 1.25."""
    with localcontext() as ctx:
        ctx.prec = consts.prec
        margins = [Decimal(row["margin"]) for row in plants if not row["no_margin"]]
        orders = [
            Decimal(row["planted_order"]) for row in plants if row["planted_order"] is not None
        ]
        e_counts_ok = all(
            (row["expected_count"] is not None and row["expected_count"] >= 1)
            for row in plants
            if row["no_margin"]
        )
        min_margin = min(margins)
        max_order = max(orders) if orders else None
        passes = bool(
            e_counts_ok
            and min_margin >= Decimal(10)
            and (max_order is None or max_order <= Decimal("1.25"))
        )
        chk = {
            "name": "11",
            "residual": fmt3_up(min_margin),
            "bound": "10",
            "passes": passes,
        }
        rep = {
            "check": "11",
            "min_margin": fmt40(min_margin),
            "max_p14_order": fmt40(max_order) if max_order is not None else None,
        }
        return chk, rep


# ---------------------------------------------------------------------------
# Assemble complete arm / invented reference JSONs
# ---------------------------------------------------------------------------


def generate_arm_reference(
    arm: int,
    inputs: dict[str, Any],
    inputs_sha: str,
    revision: str,
    consts: Constants,
) -> dict[str, Any]:
    """Generate reference JSON for arm in {3, 4, 5, 6} or arm == 0 (invented)."""
    assert_no_cells_imports()
    w_arm = _world_arm_map(inputs)
    w_steps = _world_steps_map(inputs)
    retry_a4 = float(inputs["retry"]["arm4_step_s"])

    if arm == 0:
        a3_names = sorted(wn for wn, a in w_arm.items() if a == 3)
        a4_names = sorted(wn for wn, a in w_arm.items() if a == 4)
        a5_names = sorted(wn for wn, a in w_arm.items() if a == 5)
        a6_names = sorted(wn for wn, a in w_arm.items() if a == 6)
        all_names = a3_names + a4_names + a5_names + a6_names
    else:
        a3_names = sorted(wn for wn, a in w_arm.items() if a == 3) if arm == 3 else []
        a4_names = sorted(wn for wn, a in w_arm.items() if a == 4) if arm == 4 else []
        a5_names = sorted(wn for wn, a in w_arm.items() if a == 5) if arm == 5 else []
        a6_names = sorted(wn for wn, a in w_arm.items() if a == 6) if arm == 6 else []
        all_names = a3_names + a4_names + a5_names + a6_names

    worlds_out: dict[str, Any] = {}
    cases_out: dict[str, Any] = {}
    register_out: dict[str, Any] = {}
    plants_out: list[dict[str, Any]] = []
    plants_rep_out: list[dict[str, Any]] = []
    planted_series_out: dict[str, Any] = {}
    checks_out: list[dict[str, Any]] = []
    reported_out: list[dict[str, Any]] = []

    def _merge_planted_series(ps: dict[str, Any]) -> None:
        for pid, sub in ps.items():
            planted_series_out.setdefault(pid, {}).update(sub)

    if a3_names:
        s3_map: dict[str, dict[str, Any]] = {}
        for wn in a3_names:
            is_stall = wn in ("S", "inv-S")
            res = solve_held_world(
                wn, inputs["worlds"][wn], w_steps[wn], consts, is_stall_world=is_stall
            )
            s3_map[wn] = res
            worlds_out[wn] = res["world_json"]
            cases_out[wn] = res["case_json"]
            checks_out.extend(res["checks"])
            reported_out.extend(res["reported"])
        p10_w = "inv-L1-0" if arm == 0 else "L1-0"
        p10_h = min(w_steps[p10_w])
        pl3, pr3, ps3 = build_arm3_plants(inputs, s3_map, consts, p10_world=p10_w, p10_step_s=p10_h)
        plants_out.extend(pl3)
        plants_rep_out.extend(pr3)
        _merge_planted_series(ps3)

    if a4_names:
        s4_map: dict[str, dict[str, Any]] = {}
        for wn in a4_names:
            res = solve_arm4_world(wn, inputs["worlds"][wn], w_steps[wn], retry_a4, consts)
            s4_map[wn] = res
            worlds_out[wn] = res["world_json"]
            cases_out[wn] = res["case_json"]
            checks_out.extend(res["checks"])
            reported_out.extend(res["reported"])
        w4a_w = "inv-W4a" if arm == 0 else "W4a"
        rst_run = next(r for r in inputs["runs"] if r["world"] == w4a_w and r["role"] == "support")
        rst_time = float(rst_run["variant"].split()[2])
        rst_step = float(rst_run["step"]["s"])
        pl4, pr4, ps4 = build_arm4_plants(
            inputs, s4_map, consts, w4a_name=w4a_w, restart_time_s=rst_time, restart_step_s=rst_step
        )
        plants_out.extend(pl4)
        plants_rep_out.extend(pr4)
        _merge_planted_series(ps4)

    if a5_names:
        s5_map: dict[str, dict[str, Any]] = {}
        for wn in a5_names:
            res = solve_held_world(
                wn, inputs["worlds"][wn], w_steps[wn], consts, is_stall_world=False
            )
            s5_map[wn] = res
            worlds_out[wn] = res["world_json"]
            cases_out[wn] = res["case_json"]
            checks_out.extend(res["checks"])
            reported_out.extend(res["reported"])
        pl5, pr5, ps5 = build_arm5_plants(inputs, s5_map, consts)
        plants_out.extend(pl5)
        plants_rep_out.extend(pr5)
        _merge_planted_series(ps5)

    if a6_names:
        s6_map: dict[str, dict[str, Any]] = {}
        for wn in a6_names:
            res = solve_arm6_world(wn, inputs["worlds"][wn], consts)
            s6_map[wn] = res
            register_out[wn] = res["reg_json"]
            checks_out.append(res["check"])
        pl6 = build_arm6_plants(a6_names, s6_map, consts)
        plants_out.extend(pl6)

    chk8 = build_check8_schedules(inputs, all_names)
    checks_out.append(chk8)
    chk11, rep11 = build_check11_power(plants_out, consts)
    checks_out.append(chk11)
    reported_out.append(rep11)

    for c in checks_out:
        if not c["passes"]:
            raise RuntimeError(f"Internal reference check FAILED on arm={arm}: {c}")

    return {
        "kind": REF_KIND,
        "arm": arm,
        "inputs_sha256": inputs_sha,
        "constants": CONSTANTS_BLOCK,
        "worlds": worlds_out,
        "cases": cases_out,
        "register": register_out,
        "plants": plants_out,
        "plants_reported": plants_rep_out,
        "planted_series": planted_series_out,
        "checks": checks_out,
        "reported": reported_out,
        "provenance": {
            "revision": revision,
            "sha256_of_this_file_excluded": True,
        },
    }


def main(argv: list[str] | None = None) -> int:
    os.sched_setaffinity(0, {12})
    assert_no_cells_imports()

    parser = argparse.ArgumentParser(description="Generate rotary-load-v3 reference files.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Output directory for generated JSON files.",
    )
    parser.add_argument(
        "--prec",
        type=int,
        default=80,
        help="Decimal working precision (>= 70, default 80).",
    )
    parser.add_argument(
        "--arms",
        type=int,
        nargs="*",
        default=[0, 3, 4, 5, 6],
        help="Arms to generate (0=invented, 3, 4, 5, 6).",
    )
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[3]
    worlds_path = repo_root / "validation" / "rotary_load_v3" / "spec" / "worlds.json"
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    consts = make_constants(args.prec)
    revision = git_revision(repo_root)

    reg_bytes = worlds_path.read_bytes()
    reg_sha = sha256_bytes(reg_bytes)
    reg_inputs = json.loads(reg_bytes.decode("utf-8"))

    if 0 in args.arms:
        inv_inputs = build_invented_inputs(args.prec)
        inv_str = dump_canonical_json(inv_inputs, pretty=True)
        inv_path = out_dir / "inputs_invented.json"
        inv_path.write_text(inv_str, encoding="utf-8")
        inv_bytes = inv_str.encode("utf-8")
        inv_sha = sha256_bytes(inv_bytes)
        ref_inv = generate_arm_reference(0, inv_inputs, inv_sha, revision, consts)
        ref_inv_path = out_dir / "reference_invented.json"
        ref_inv_str = dump_canonical_json(ref_inv, pretty=False)
        ref_inv_path.write_text(ref_inv_str, encoding="utf-8")
        print(f"Wrote {inv_path.name} ({sha256_bytes(inv_bytes)})")
        print(f"Wrote {ref_inv_path.name} ({sha256_bytes(ref_inv_str.encode('utf-8'))})")

    for arm in (3, 4, 5, 6):
        if arm not in args.arms:
            continue
        ref_obj = generate_arm_reference(arm, reg_inputs, reg_sha, revision, consts)
        ref_path = out_dir / f"reference_arm{arm}.json"
        ref_str = dump_canonical_json(ref_obj, pretty=False)
        ref_path.write_text(ref_str, encoding="utf-8")
        print(f"Wrote {ref_path.name} ({sha256_bytes(ref_str.encode('utf-8'))})")

    assert_no_cells_imports()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
