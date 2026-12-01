"""Generate exact version-2 reference JSON tables for rotary-load-v2.

Produces:
  - reference_arm3.json
  - reference_arm4.json
  - reference_arm5.json
  - reference_arm6.json
  - inputs_invented.json
  - reference_invented.json

Pure Python standard library (`decimal` >= 60 digits, zero `cells` imports).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any

from invented_worlds import build_invented_inputs
from math_core import (
    ARM4_WORLD_SERIES,
    CEIL_K_4,
    E_STR,
    FREE_RATE_ERROR_SERIES,
    FREE_WORLD_SERIES,
    K_B_STR,
    K_OMEGA,
    N_A_STR,
    N_F,
    N_F_STR,
    TURNED_WORLD_SERIES,
    TWO_POW_NEG_20,
    U_F64,
    WORK_PREC,
    WorldConstants,
    arm4_free_energy,
    arm4_state_eval,
    compute_arm6_c62_bound,
    compute_arm35_tolerance,
    compute_e_j,
    compute_register_reference,
    dec_f64,
    emulate_arm4_f64,
    emulate_arm35_f64,
    find_arm4_maxima,
    fmt_acc,
    fmt_dec,
    free_rate_error_coeffs,
    lambert_w_log,
    merge_schedules,
    parse_world_constants,
    solve_arm4_ars222_decimal,
    solve_arm4_euler_decimal,
    solve_arm4_method1_quadrature,
    solve_arm4_method2_irk,
    solve_root_stage,
    stage_rates,
    turned_rate_error_coeffs,
)

# Exact 40-hex commit SHA of tag `rotary-load-v2-criteria-2026-12-01`.
CRITERIA_TAG_REVISION = "558ce483ec2ea4254b16728f6d7484f59a64b355"

CONSTANTS_BLOCK = {
    "N_A": N_A_STR,
    "k_B": K_B_STR,
    "e": E_STR,
    "n_f": N_F_STR,
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dump_canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"


def _world_arm_map(inputs: dict[str, Any]) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for run in inputs["runs"]:
        w = run["world"]
        arm = int(run["arm"])
        if w in mapping and mapping[w] != arm:
            raise ValueError(f"World {w} assigned to multiple arms")
        mapping[w] = arm
    return mapping


def _world_judged_steps(inputs: dict[str, Any], world_name: str) -> list[float]:
    steps: set[float] = set()
    for run in inputs["runs"]:
        if run["world"] == world_name and run["role"] == "judged" and run["step"] is not None:
            steps.add(float(run["step"]["s"]))
    return sorted(steps, reverse=True)


def _world_all_steps(inputs: dict[str, Any], world_name: str, arm: int) -> list[float]:
    steps: set[float] = set()
    for run in inputs["runs"]:
        if run["world"] == world_name and run["step"] is not None:
            steps.add(float(run["step"]["s"]))
    if arm == 4 and inputs["retry"].get("arm4_step_s") is not None:
        steps.add(float(inputs["retry"]["arm4_step_s"]))
    return sorted(steps, reverse=True)


def _find_plant_run_name(inputs: dict[str, Any], plant: str, world: str, step_s: float) -> str:
    for run in inputs["runs"]:
        if (
            run["role"] == "plant"
            and run["plant"] == plant
            and run["world"] == world
            and run["step"] is not None
            and float(run["step"]["s"]) == float(step_s)
        ):
            return str(run["name"])
    raise KeyError(f"No plant run found for {plant} {world} h={step_s}")


def _plant_row(
    *,
    plant: str,
    check: str,
    series: str,
    cls: str,
    world: str,
    step_s: float | None,
    time_s: float,
    honest: Decimal,
    planted: Decimal,
    distance: Decimal,
    expected_tolerance: Decimal,
    margin: Decimal | None,
    no_margin: bool,
    expected_count: int | None = None,
    planted_order: Decimal | None = None,
) -> dict[str, Any]:
    return {
        "plant": plant,
        "check": check,
        "series": series,
        "class": cls,
        "world": world,
        "step_s": step_s,
        "time_s": time_s,
        "honest": fmt_dec(honest),
        "planted": fmt_dec(planted),
        "distance": fmt_dec(distance),
        "expected_tolerance": fmt_dec(expected_tolerance),
        "margin": None if margin is None else fmt_dec(margin),
        "no_margin": no_margin,
        "expected_count": expected_count,
        "planted_order": None if planted_order is None else fmt_dec(planted_order),
    }


def _check_schedules_grid(
    inputs: dict[str, Any],
    world_names: list[str],
    arm_map: dict[str, int],
) -> dict[str, Any]:
    """SPEC.md §8 check 8: every published/schedule/restart time divides coarsest step."""
    bad = 0
    for wname in world_names:
        arm = arm_map[wname]
        w = inputs["worlds"][wname]
        if arm == 6:
            continue
        steps = _world_all_steps(inputs, wname, arm)
        if not steps:
            continue
        coarsest = Fraction(max(steps))
        times_to_check: list[Fraction] = [Fraction(float(w["end_s"]))]
        for t in w["outputs_s"]:
            times_to_check.append(Fraction(float(t)))
        if "compare_s" in w:
            for t in w["compare_s"]:
                times_to_check.append(Fraction(float(t)))
        for t, _ in w["torque_pN_nm"]:
            times_to_check.append(Fraction(float(t)))
        for t, _ in w["lock"]:
            times_to_check.append(Fraction(float(t)))
        for run in inputs["runs"]:
            if run["world"] == wname and run["role"] == "support" and run["variant"]:
                # Format: "restart at <t> s"
                parts = str(run["variant"]).split()
                if len(parts) >= 3 and parts[0] == "restart" and parts[1] == "at":
                    times_to_check.append(Fraction(float(parts[2])))
        for tf in times_to_check:
            q = tf / coarsest
            if q.denominator != 1:
                bad += 1
        # Also verify every step divides coarsest (or coarsest is integer multiple of each step).
        for s in steps:
            q = coarsest / Fraction(s)
            if q.denominator != 1:
                bad += 1
    return {
        "name": "8",
        "residual": str(bad),
        "bound": "0",
        "passes": bad == 0,
    }


# ---------------------------------------------------------------------------
# Arms 3 & 5 solver (piecewise-constant held drive or free rotor)
# ---------------------------------------------------------------------------


def solve_arm35_world(
    world_name: str,
    world: dict[str, Any],
    steps: list[float],
) -> dict[str, Any]:
    """Compute full exact reference, cases, and internal checks for an Arm 3 or 5 world."""
    with localcontext() as ctx:
        ctx.prec = WORK_PREC
        wc = parse_world_constants(world)
        raw_segs = merge_schedules(world["torque_pN_nm"], world["lock"], float(world["end_s"]))
        times_s = [float(t) for t in world["outputs_s"]]
        times_d = [dec_f64(t) for t in times_s]

        seg_internal: list[dict[str, Any]] = []
        seg_json: list[dict[str, Any]] = []

        max_c1 = Decimal(0)
        c1_bound = Decimal("1e-50")
        c1_ok = True
        max_c2 = Decimal(0)
        max_c9 = Decimal(0)

        for seg in raw_segs:
            tau = seg["tau"]
            if wc.turned:
                root = solve_root_stage(
                    wc, wc.c_P0, wc.c_N0, Decimal(0), tau, check_closed_form=True
                )
                rates = stage_rates(wc, root, tau)
                re_coeffs = turned_rate_error_coeffs(wc, root, tau)
                if wc.r == 0 or wc.lam == 0 or wc.lam == 1:
                    assert root.closed_form_rel_diff is not None
                    c1_bound = Decimal("1e-45")
                    if root.closed_form_rel_diff > max_c1:
                        max_c1 = root.closed_form_rel_diff
                else:
                    if root.residual_rel > max_c1:
                        max_c1 = root.residual_rel
                    lo_b = min(Decimal(0), root.j_free)
                    hi_b = max(Decimal(0), root.j_free)
                    if not (lo_b <= root.j_star <= hi_b):
                        c1_ok = False
                # Check 2: detailed balance j+/j- = exp(-X*).
                db_err = abs((root.j_plus / root.j_minus) / (-root.X).exp() - Decimal(1))
                if db_err > max_c2:
                    max_c2 = db_err
                # Check 9: r * e_bar <= 2^-20.
                re_val = wc.r * root.e_bar
                if re_val > max_c9:
                    max_c9 = re_val

                seg_internal.append(
                    {
                        "from_s": seg["from_s"],
                        "to_s": seg["to_s"],
                        "from_f": seg["from_f"],
                        "to_f": seg["to_f"],
                        "tau": tau,
                        "lock": seg["lock"],
                        "root": root,
                        "j_star": root.j_star,
                        "j_free": root.j_free,
                        "j_plus": root.j_plus,
                        "j_minus": root.j_minus,
                        "f_prime": root.f_prime,
                        "e_bar": root.e_bar,
                        "omega": root.omega,
                        "w": root.w,
                        "X": root.X,
                        "J_plus": rates["forward"],
                        "J_minus": rates["reverse"],
                        "J_net": rates["net"],
                        "rates": rates,
                        "rate_error": re_coeffs,
                    }
                )
                seg_json.append(
                    {
                        "from_s": float(seg["from_f"]),
                        "to_s": float(seg["to_f"]),
                        "j_star": fmt_dec(root.j_star),
                        "j_free": fmt_dec(root.j_free),
                        "j_plus": fmt_dec(root.j_plus),
                        "j_minus": fmt_dec(root.j_minus),
                        "f_prime": fmt_dec(root.f_prime),
                        "e_bar": fmt_dec(root.e_bar),
                        "omega": fmt_dec(root.omega),
                        "w": fmt_dec(root.w),
                        "X": fmt_dec(root.X),
                        "rate_error": {
                            s: {k: fmt_dec(v) for k, v in re_coeffs[s].items()}
                            for s in sorted(re_coeffs)
                        },
                    }
                )
            else:
                omega = Decimal(0) if (seg["lock"] or tau == 0) else tau / wc.gamma
                drag_rate = wc.count * wc.gamma * omega * omega * Decimal("1e-9")
                wx_rate = wc.count * tau * omega * Decimal("1e-9")
                rates = {
                    "theta": omega,
                    "drag_heat": drag_rate,
                    "external_work": wx_rate,
                }
                re_coeffs = free_rate_error_coeffs()
                seg_internal.append(
                    {
                        "from_s": seg["from_s"],
                        "to_s": seg["to_s"],
                        "from_f": seg["from_f"],
                        "to_f": seg["to_f"],
                        "tau": tau,
                        "lock": seg["lock"],
                        "root": None,
                        "j_star": None,
                        "j_free": None,
                        "j_plus": None,
                        "j_minus": None,
                        "f_prime": None,
                        "e_bar": None,
                        "omega": omega,
                        "w": None,
                        "X": None,
                        "J_plus": None,
                        "J_minus": None,
                        "J_net": None,
                        "rates": rates,
                        "rate_error": re_coeffs,
                    }
                )
                seg_json.append(
                    {
                        "from_s": float(seg["from_f"]),
                        "to_s": float(seg["to_f"]),
                        "j_star": None,
                        "j_free": None,
                        "j_plus": None,
                        "j_minus": None,
                        "f_prime": None,
                        "e_bar": None,
                        "omega": fmt_dec(omega),
                        "w": None,
                        "X": None,
                        "rate_error": {
                            s: {k: fmt_dec(v) for k, v in re_coeffs[s].items()}
                            for s in FREE_RATE_ERROR_SERIES
                        },
                    }
                )

        # First non-zero torque time (structural E on external_work & free-rotor zeros).
        first_nonzero_tau_t: Decimal | None = None
        for seg in seg_internal:
            if seg["tau"] != 0:
                first_nonzero_tau_t = seg["from_s"]
                break

        series_list = TURNED_WORLD_SERIES if wc.turned else FREE_WORLD_SERIES
        series_dec: dict[str, dict[str, list[Any]]] = {
            s: {"class": [], "value": [], "accuracy": [], "scale": []} for s in series_list
        }

        def seg_at_time(t_val: Decimal) -> dict[str, Any]:
            for idx, sg in enumerate(seg_internal):
                if idx == len(seg_internal) - 1:
                    if sg["from_s"] <= t_val <= sg["to_s"]:
                        return sg
                else:
                    if sg["from_s"] <= t_val < sg["to_s"]:
                        return sg
            raise ValueError(f"Time {t_val} outside segments")

        max_c3 = Decimal(0)
        max_c5_err = Decimal(0)
        c5_cs_ok = True

        for t_val in times_d:
            active = seg_at_time(t_val)
            # Accumulate values and total variations over [0, t_val].
            vals: dict[str, Decimal] = {}
            scales: dict[str, Decimal] = {}
            accum_keys = (
                (
                    "theta",
                    "drag_heat",
                    "external_work",
                    "population_work",
                    "kinetic_heat",
                    "forward",
                    "reverse",
                )
                if wc.turned
                else ("theta", "drag_heat", "external_work")
            )
            for k in accum_keys:
                v_sum = Decimal(0)
                tv_sum = Decimal(0)
                for sg in seg_internal:
                    dt = min(sg["to_s"], t_val) - sg["from_s"]
                    if dt > 0:
                        r_k = sg["rates"][k]
                        v_sum += r_k * dt
                        tv_sum += abs(r_k) * dt
                vals[k] = v_sum
                scales[k] = tv_sum

            vals["omega"] = active["omega"]
            scales["omega"] = abs(active["omega"])
            if wc.turned:
                vals["cycle_one_way_gap_relative"] = Decimal(0)
                scales["cycle_one_way_gap_relative"] = Decimal(0) if t_val == 0 else Decimal(1)

            # Determine exact classes (SPEC.md §4 + CRITERIA.md §4).
            for s in series_list:
                is_e = False
                if s == "omega":
                    if active["lock"] or ((not wc.turned) and active["tau"] == 0):
                        is_e = True
                elif s == "cycle_one_way_gap_relative":
                    is_e = t_val == 0
                elif t_val == 0:
                    is_e = True
                elif s == "external_work" and (
                    first_nonzero_tau_t is None or t_val <= first_nonzero_tau_t
                ):
                    is_e = True
                elif s == "drag_heat" and wc.gamma == 0:
                    is_e = True
                elif (not wc.turned) and (
                    first_nonzero_tau_t is None or t_val <= first_nonzero_tau_t
                ):
                    # Free rotor has identically zero speed, angle, heat, work up to first torque.
                    is_e = True

                if is_e:
                    series_dec[s]["class"].append("E")
                    series_dec[s]["value"].append(Decimal(0))
                    series_dec[s]["accuracy"].append(Decimal(0))
                    series_dec[s]["scale"].append(Decimal(0))
                elif s == "cycle_one_way_gap_relative":
                    series_dec[s]["class"].append("R")
                    series_dec[s]["value"].append(Decimal(0))
                    series_dec[s]["accuracy"].append(Decimal(0))
                    series_dec[s]["scale"].append(Decimal(1))
                else:
                    sc = scales[s]
                    assert sc > 0, f"Zero scale on non-E {world_name} {s} t={t_val}"
                    acc_b = Decimal("1e-39") * sc
                    series_dec[s]["class"].append("R")
                    series_dec[s]["value"].append(vals[s])
                    series_dec[s]["accuracy"].append(acc_b)
                    series_dec[s]["scale"].append(sc)

            # Check 3 (turned identities) & Check 5 (free rotor sums & Cauchy-Schwarz).
            if t_val > 0 and wc.turned:
                id1 = abs(vals["population_work"] + vals["external_work"] - vals["drag_heat"])
                s_id1 = scales["population_work"] + scales["external_work"] + scales["drag_heat"]
                if s_id1 > 0:
                    max_c3 = max(max_c3, id1 / s_id1)
                drive_work = Decimal(0)
                drive_tv = Decimal(0)
                for sg in seg_internal:
                    dt = min(sg["to_s"], t_val) - sg["from_s"]
                    if dt > 0:
                        dw = -wc.RT_pJ_fmol * sg["J_net"] * sg["root"].x * dt
                        drive_work += dw
                        drive_tv += abs(dw)
                id2 = abs(
                    (drive_work + vals["external_work"])
                    - (vals["kinetic_heat"] + vals["drag_heat"])
                )
                s_id2 = (
                    drive_tv
                    + scales["external_work"]
                    + scales["kinetic_heat"]
                    + scales["drag_heat"]
                )
                if s_id2 > 0:
                    max_c3 = max(max_c3, id2 / s_id2)
            elif t_val > 0 and not wc.turned:
                th_sum = Decimal(0)
                d_sum = Decimal(0)
                for sg in seg_internal:
                    dt = min(sg["to_s"], t_val) - sg["from_s"]
                    if dt > 0:
                        th_sum += (sg["tau"] / wc.gamma) * dt
                        d_sum += (
                            wc.count * (sg["tau"] * sg["tau"] / wc.gamma) * dt * Decimal("1e-9")
                        )
                if scales["theta"] > 0:
                    max_c5_err = max(max_c5_err, abs(vals["theta"] - th_sum) / scales["theta"])
                if scales["drag_heat"] > 0:
                    max_c5_err = max(
                        max_c5_err, abs(vals["drag_heat"] - d_sum) / scales["drag_heat"]
                    )
                d_short = (
                    wc.count * wc.gamma * vals["theta"] * vals["theta"] / t_val * Decimal("1e-9")
                )
                if d_short > vals["drag_heat"] * (Decimal(1) + Decimal("1e-45")):
                    c5_cs_ok = False

        # Check 10: independent binary64 emulation across all judged steps.
        max_f64_frac = Decimal(0)
        for h in steps:
            h_d = dec_f64(h)
            f64_rows = emulate_arm35_f64(world, h)
            for idx_t, t_val in enumerate(times_d):
                t_f = times_s[idx_t]
                row_f64 = f64_rows[t_f]
                for s in series_list:
                    cls = series_dec[s]["class"][idx_t]
                    if cls == "E":
                        if row_f64[s] != 0.0:
                            max_f64_frac = Decimal(999)
                        continue
                    ref_v = series_dec[s]["value"][idx_t]
                    ref_sc = series_dec[s]["scale"][idx_t]
                    ref_acc = Decimal(fmt_acc(series_dec[s]["accuracy"][idx_t]))
                    tol = compute_arm35_tolerance(s, t_val, h_d, seg_internal, ref_sc, ref_acc)
                    err = abs(dec_f64(row_f64[s]) - ref_v)
                    frac = err / tol if tol > 0 else Decimal(999)
                    if frac > max_f64_frac:
                        max_f64_frac = frac

        series_json: dict[str, Any] = {}
        for s in series_list:
            series_json[s] = {
                "class": series_dec[s]["class"],
                "value": [fmt_dec(v) for v in series_dec[s]["value"]],
                "accuracy": [fmt_acc(a) for a in series_dec[s]["accuracy"]],
                "scale": [fmt_dec(sc) for sc in series_dec[s]["scale"]],
            }

        checks: list[dict[str, Any]] = []
        reported: list[dict[str, Any]] = []
        if wc.turned:
            checks.append(
                {
                    "name": f"1 {world_name}",
                    "residual": fmt_dec(max_c1),
                    "bound": fmt_dec(c1_bound),
                    "passes": c1_ok and (max_c1 <= c1_bound),
                }
            )
            checks.append(
                {
                    "name": f"2 {world_name}",
                    "residual": fmt_dec(max_c2),
                    "bound": "1e-45",
                    "passes": max_c2 <= Decimal("1e-45"),
                }
            )
            checks.append(
                {
                    "name": f"3 {world_name}",
                    "residual": fmt_dec(max_c3),
                    "bound": "1e-40",
                    "passes": max_c3 <= Decimal("1e-40"),
                }
            )
            if world_name in ("S", "inv-S"):
                x_abs = abs(seg_internal[0]["X"])
                checks.append(
                    {
                        "name": f"7 {world_name}",
                        "residual": fmt_dec(x_abs),
                        "bound": "1e-14",
                        "passes": x_abs <= Decimal("1e-14"),
                    }
                )
            checks.append(
                {
                    "name": f"9 {world_name}",
                    "residual": fmt_dec(max_c9),
                    "bound": fmt_dec(TWO_POW_NEG_20),
                    "passes": max_c9 <= TWO_POW_NEG_20,
                }
            )
        else:
            checks.append(
                {
                    "name": f"5 {world_name}",
                    "residual": fmt_dec(max_c5_err),
                    "bound": "1e-40",
                    "passes": c5_cs_ok and (max_c5_err <= Decimal("1e-40")),
                }
            )

        checks.append(
            {
                "name": f"10 {world_name}",
                "residual": fmt_dec(max_f64_frac),
                "bound": "1",
                "passes": max_f64_frac <= Decimal(1),
            }
        )
        reported.append(
            {
                "name": f"10 {world_name} max_f64_fraction",
                "value": fmt_dec(max_f64_frac),
            }
        )

        return {
            "wc": wc,
            "times_s": times_s,
            "times_d": times_d,
            "segments": seg_internal,
            "series_dec": series_dec,
            "world_json": {"times_s": times_s, "series": series_json},
            "case_json": {
                "segments": seg_json,
                "max": None,
                "max_state": None,
                "start": None,
            },
            "checks": checks,
            "reported": reported,
        }


# ---------------------------------------------------------------------------
# Arm 4 solver (finite pools + capacitor)
# ---------------------------------------------------------------------------


def compute_arm4_s_r(
    seg_endpoints: list[dict[str, Any]],
    step_s_f: Fraction,
    series: str,
) -> int:
    """Count unlocked steps on which `series` is the larger side after a net-flux flip."""
    if series not in ("forward", "reverse"):
        return 0
    prev_sign = 0
    flipped = False
    s_r = 0
    for seg in seg_endpoints:
        if seg["lock"]:
            continue
        dm = seg["m_end"] - seg["m_start"]
        sign = 1 if dm > 0 else (-1 if dm < 0 else 0)
        if sign != 0:
            if prev_sign != 0 and sign != prev_sign:
                flipped = True
            prev_sign = sign
        is_large = (series == "forward" and sign > 0) or (series == "reverse" and sign < 0)
        if flipped and is_large:
            steps_seg = (seg["to_f"] - seg["from_f"]) / step_s_f
            assert steps_seg.denominator == 1
            s_r += steps_seg.numerator
    return s_r


def solve_arm4_world(
    world_name: str,
    world: dict[str, Any],
    judged_steps: list[float],
    retry_step: float,
) -> dict[str, Any]:
    """Compute exact two-method Arm 4 trajectory, cases, ARS(2,2,2) sizing, and checks."""
    with localcontext() as ctx:
        ctx.prec = WORK_PREC
        wc = parse_world_constants(world)
        assert wc.n_P0 is not None and wc.n_N0 is not None
        assert wc.V0_mV is not None and wc.C_pF is not None

        segments = merge_schedules(world["torque_pN_nm"], world["lock"], float(world["end_s"]))
        times_s = [float(t) for t in world["outputs_s"]]
        times_f = [Fraction(t) for t in times_s]
        times_d = [dec_f64(t) for t in times_s]

        m1 = solve_arm4_method1_quadrature(wc, segments, times_f, quad_n=14)
        m2 = solve_arm4_method2_irk(wc, segments, times_f, stages=8, substeps=1)

        # Find exact maxima & start root quantities.
        max_vals, max_state = find_arm4_maxima(wc, m1["seg_endpoints"])
        max_vals["m_variation"] = m1["m_variation"]

        st0 = arm4_state_eval(wc, Decimal(0), segments[0]["tau"], bool(segments[0]["lock"]))
        start_vals = {
            "j_free_fprime": abs(st0["j_free"]) * st0["f_prime"],
            "j_star": abs(st0["j_star"]),
            "j_plus": st0["j_plus"],
            "j_minus": st0["j_minus"],
        }

        # First non-zero torque time.
        first_nonzero_tau_f: Fraction | None = None
        for seg in segments:
            if seg["tau"] != 0:
                first_nonzero_tau_f = seg["from_f"]
                break

        def is_locked_at(t_f: Fraction) -> bool:
            for idx, sg in enumerate(segments):
                if idx == len(segments) - 1:
                    if sg["from_f"] <= t_f <= sg["to_f"]:
                        return bool(sg["lock"])
                else:
                    if sg["from_f"] <= t_f < sg["to_f"]:
                        return bool(sg["lock"])
            return False

        series_dec: dict[str, dict[str, list[Any]]] = {
            s: {"class": [], "value": [], "accuracy": [], "scale": []} for s in ARM4_WORLD_SERIES
        }

        max_m1_m2_rel = Decimal(0)
        max_fe_rel = Decimal(0)
        max_turns_rel = Decimal(0)
        domain_ok = True
        F0 = arm4_free_energy(wc, Decimal(0))

        for idx_t, t_f in enumerate(times_f):
            r1 = m1["rows"][idx_t]
            r2 = m2["rows"][idx_t]
            m_val = r1["m"]
            if not (-wc.n_N0 < m_val < wc.n_P0):
                domain_ok = False

            locked_now = is_locked_at(t_f)
            for s in ARM4_WORLD_SERIES:
                if s == "cycle_one_way_gap_relative":
                    if t_f == 0:
                        series_dec[s]["class"].append("E")
                        series_dec[s]["value"].append(Decimal(0))
                        series_dec[s]["accuracy"].append(Decimal(0))
                        series_dec[s]["scale"].append(Decimal(0))
                    else:
                        series_dec[s]["class"].append("S")
                        series_dec[s]["value"].append(Decimal(0))
                        series_dec[s]["accuracy"].append(Decimal(0))
                        series_dec[s]["scale"].append(Decimal(1))
                    continue

                if t_f == 0:
                    if s in ("n_P", "n_N", "V_PN", "omega"):
                        v = r1[s]
                        sc = abs(v)
                        series_dec[s]["class"].append("R")
                        series_dec[s]["value"].append(v)
                        series_dec[s]["accuracy"].append(Decimal("1e-39") * sc)
                        series_dec[s]["scale"].append(sc)
                    else:
                        series_dec[s]["class"].append("E")
                        series_dec[s]["value"].append(Decimal(0))
                        series_dec[s]["accuracy"].append(Decimal(0))
                        series_dec[s]["scale"].append(Decimal(0))
                    continue

                # t > 0
                is_e = False
                if s == "external_work" and (
                    first_nonzero_tau_f is None or t_f <= first_nonzero_tau_f
                ):
                    is_e = True
                elif s == "omega" and locked_now:
                    is_e = True

                if is_e:
                    series_dec[s]["class"].append("E")
                    series_dec[s]["value"].append(Decimal(0))
                    series_dec[s]["accuracy"].append(Decimal(0))
                    series_dec[s]["scale"].append(Decimal(0))
                else:
                    v1 = r1[s]
                    v2 = r2[s]
                    sc = r1[f"scale_{s}"]
                    assert sc > 0, f"Zero scale on Arm 4 {world_name} {s} t={float(t_f)}"
                    diff = abs(v1 - v2)
                    rel = diff / sc
                    if rel > max_m1_m2_rel:
                        max_m1_m2_rel = rel
                    acc_b = max(Decimal(10) * diff, Decimal("1e-39") * sc)
                    series_dec[s]["class"].append("S")
                    series_dec[s]["value"].append(v1)
                    series_dec[s]["accuracy"].append(acc_b)
                    series_dec[s]["scale"].append(sc)

            if t_f > 0:
                Ft = arm4_free_energy(wc, m_val)
                fe_res = abs(
                    (F0 - Ft + r1["external_work"]) - (r1["kinetic_heat"] + r1["drag_heat"])
                )
                fe_sc = (
                    abs(F0 - Ft)
                    + r1["scale_external_work"]
                    + r1["scale_kinetic_heat"]
                    + r1["scale_drag_heat"]
                )
                if fe_sc > 0:
                    max_fe_rel = max(max_fe_rel, fe_res / fe_sc)
                turns_res = abs(r1["theta"] - wc.Theta * (N_F / wc.count) * m_val)
                if r1["scale_theta"] > 0:
                    max_turns_rel = max(max_turns_rel, turns_res / r1["scale_theta"])

        # Check monotonicity on each unlocked segment (Check 4).
        mono_ok = True
        for seg in m1["seg_endpoints"]:
            if seg["lock"]:
                continue
            tau = seg["tau"]
            m_a = seg["m_start"]
            m_b = seg["m_end"]
            g_a = arm4_state_eval(wc, m_a, tau, False)["net"]
            g_b = arm4_state_eval(wc, m_b, tau, False)["net"]
            if (g_a > 0 and not (m_b > m_a and g_b > 0 and g_b < g_a)) or (
                g_a < 0 and not (m_b < m_a and g_b < 0 and g_b > g_a)
            ):
                mono_ok = False

        # Check 9: r * e_j_max <= 2^-20.
        e_j_max_ceil = compute_e_j(
            max_vals["j_free_fprime"],
            max_vals["j_star"],
            max_vals["j_plus"],
            max_vals["j_minus"],
        )
        c9_val = wc.r * e_j_max_ceil

        # Check 10: binary64 ARS(2,2,2) emulation verifying C4.2 own-row identities & starts.
        e_j_start_ceil = compute_e_j(
            start_vals["j_free_fprime"],
            start_vals["j_star"],
            start_vals["j_plus"],
            start_vals["j_minus"],
        )
        max_f64_frac = Decimal(0)
        for h in judged_steps:
            f64_rows = emulate_arm4_f64(world, h)
            row0 = f64_rows[0.0]
            # Starts at t = 0.
            b_nP0 = Decimal(4) * U_F64 * wc.n_P0
            b_nN0 = Decimal(4) * U_F64 * wc.n_N0
            b_V0 = Decimal("1e-6")
            b_w0 = (
                wc.Theta * e_j_start_ceil
                + K_OMEGA * U_F64 * abs(st0["omega"])
                + Decimal(fmt_acc(series_dec["omega"]["accuracy"][0]))
            )
            max_f64_frac = max(
                max_f64_frac,
                abs(dec_f64(row0["n_P"]) - wc.n_P0) / b_nP0,
                abs(dec_f64(row0["n_N"]) - wc.n_N0) / b_nN0,
                abs(dec_f64(row0["V_PN"]) - wc.V0_mV) / b_V0,
                abs(dec_f64(row0["omega"]) - st0["omega"]) / b_w0,
            )
            for idx_t, t_val in enumerate(times_d):
                t_f_fl = times_s[idx_t]
                rf = f64_rows[t_f_fl]
                S_frac = Fraction(t_f_fl) / Fraction(h)
                S = Decimal(S_frac.numerator)
                r1 = m1["rows"][idx_t]
                # Material identity
                mat_res = abs(
                    dec_f64(rf["n_P"])
                    + dec_f64(rf["n_N"])
                    - dec_f64(row0["n_P"])
                    - dec_f64(row0["n_N"])
                )
                mat_tol = CEIL_K_4 * (S + Decimal(1)) * U_F64 * (wc.n_P0 + wc.n_N0)
                max_f64_frac = max(max_f64_frac, mat_res / mat_tol)
                # Turns identity
                turns_res = abs(
                    dec_f64(rf["theta"])
                    - wc.Theta * (N_F / wc.count) * (dec_f64(rf["n_N"]) - dec_f64(row0["n_N"]))
                )
                turns_tol = (
                    CEIL_K_4
                    * (S + Decimal(1))
                    * U_F64
                    * (r1["scale_theta"] + wc.Theta * (N_F / wc.count) * (wc.n_N0 + r1["tv_m"]))
                    + Decimal(2) * wc.Theta * e_j_max_ceil * t_val
                )
                if turns_tol > 0:
                    max_f64_frac = max(max_f64_frac, turns_res / turns_tol)
                # Rotor energy identity
                re_res = abs(
                    dec_f64(rf["population_work"])
                    + dec_f64(rf["external_work"])
                    - dec_f64(rf["drag_heat"])
                )
                re_tol = (
                    CEIL_K_4
                    * (S + Decimal(1))
                    * U_F64
                    * (
                        r1["scale_population_work"]
                        + r1["scale_external_work"]
                        + r1["scale_drag_heat"]
                    )
                    + Decimal(2) * wc.count * wc.kBT_pJ * max_vals["w"] * e_j_max_ceil * t_val
                )
                if re_tol > 0:
                    max_f64_frac = max(max_f64_frac, re_res / re_tol)

        # Check 12: heat rate ratio >= 0.5 at t_n + gamma_a * h for ALL steps (including retry).
        # Scan every step start t_n across all steps (re-anchoring m at every output grid point
        # from exact m1) with 4-stage RK4 in Decimal, then refine the minimum to 45+ digits.
        gamma_a = Decimal(1) - Decimal(1) / Decimal(2).sqrt()
        all_steps_c12 = sorted(set(judged_steps) | {retry_step}, reverse=True)
        finest_f = Fraction(min(all_steps_c12))
        end_f = Fraction(float(world["end_s"]))
        n_fine = int(end_f / finest_f)
        scan_tol = Decimal("1e-24")

        def rk4_advance(
            m0: Decimal, tau: Decimal, dt: Decimal, hint: Decimal | None
        ) -> tuple[Decimal, Decimal]:
            st1 = arm4_state_eval(wc, m0, tau, False, j_hint=hint, root_tol=scan_tol)
            k1 = st1["net"]
            jh = st1["j_star"]
            k2 = arm4_state_eval(
                wc, m0 + Decimal("0.5") * dt * k1, tau, False, j_hint=jh, root_tol=scan_tol
            )["net"]
            k3 = arm4_state_eval(
                wc, m0 + Decimal("0.5") * dt * k2, tau, False, j_hint=jh, root_tol=scan_tol
            )["net"]
            k4 = arm4_state_eval(wc, m0 + dt * k3, tau, False, j_hint=jh, root_tol=scan_tol)["net"]
            return m0 + (dt / Decimal(6)) * (k1 + Decimal(2) * k2 + Decimal(2) * k3 + k4), jh

        # Build fine trajectory m(t_n) anchored at every exact output point of m1.
        m_fine: dict[Fraction, Decimal] = {}
        st_fine: dict[Fraction, dict[str, Decimal]] = {}
        m_cur = Decimal(0)
        j_hint_c12: Decimal | None = None
        h_fine_d = dec_f64(float(finest_f))
        seg_ptr_c12 = 0
        for i in range(n_fine + 1):
            t_f = finest_f * i
            if t_f in m1["by_time"]:
                m_cur = m1["by_time"][t_f]["m"]
            m_fine[t_f] = m_cur
            while seg_ptr_c12 < len(segments) - 1 and t_f >= segments[seg_ptr_c12]["to_f"]:
                seg_ptr_c12 += 1
            sg = segments[seg_ptr_c12]
            if i < n_fine:
                if sg["lock"]:
                    j_hint_c12 = None
                else:
                    st_tn = arm4_state_eval(
                        wc, m_cur, sg["tau"], False, j_hint=j_hint_c12, root_tol=scan_tol
                    )
                    st_fine[t_f] = st_tn
                    j_hint_c12 = st_tn["j_star"]
                    m_cur, j_hint_c12 = rk4_advance(m_cur, sg["tau"], h_fine_d, j_hint_c12)

        min_heat_ratio = Decimal(10)
        min_c12_loc: tuple[Fraction, Fraction, str, Decimal] | None = None
        for h in all_steps_c12:
            h_f = Fraction(h)
            dt_ga = gamma_a * dec_f64(h)
            n_st = int(end_f / h_f)
            seg_p = 0
            for i in range(n_st):
                t_f = h_f * i
                while seg_p < len(segments) - 1 and t_f >= segments[seg_p]["to_f"]:
                    seg_p += 1
                sg = segments[seg_p]
                if sg["lock"]:
                    continue
                m_tn = m_fine[t_f]
                st_tn = st_fine[t_f]
                m_mid, _ = rk4_advance(m_tn, sg["tau"], dt_ga, st_tn["j_star"])
                st_mid = arm4_state_eval(
                    wc, m_mid, sg["tau"], False, j_hint=st_tn["j_star"], root_tol=scan_tol
                )
                for hk in ("drag_heat", "kinetic_heat"):
                    if st_tn[hk] > 0:
                        ratio = st_mid[hk] / st_tn[hk]
                        if ratio < min_heat_ratio:
                            min_heat_ratio = ratio
                            min_c12_loc = (t_f, h_f, hk, sg["tau"])

        # Re-evaluate the worst (t_n, h, heat_key) to high precision anchored at exact m1.
        if min_c12_loc is not None:
            t_worst_f, h_worst_f, hk_worst, tau_worst = min_c12_loc
            if t_worst_f in m1["by_time"]:
                m_exact_tn = m1["by_time"][t_worst_f]["m"]
            else:
                t_anchor = max(tf for tf in m1["by_time"] if tf <= t_worst_f)
                m_exact_tn = m1["by_time"][t_anchor]["m"]
                dt_anc = dec_f64(float(t_worst_f - t_anchor))
                jh_a: Decimal | None = None
                sub_a = dt_anc / Decimal(8)
                for _ in range(8):
                    s1 = arm4_state_eval(wc, m_exact_tn, tau_worst, False, j_hint=jh_a)
                    k1 = s1["net"]
                    jh_a = s1["j_star"]
                    k2 = arm4_state_eval(
                        wc, m_exact_tn + Decimal("0.5") * sub_a * k1, tau_worst, False, j_hint=jh_a
                    )["net"]
                    k3 = arm4_state_eval(
                        wc, m_exact_tn + Decimal("0.5") * sub_a * k2, tau_worst, False, j_hint=jh_a
                    )["net"]
                    k4 = arm4_state_eval(
                        wc, m_exact_tn + sub_a * k3, tau_worst, False, j_hint=jh_a
                    )["net"]
                    m_exact_tn += (sub_a / Decimal(6)) * (
                        k1 + Decimal(2) * k2 + Decimal(2) * k3 + k4
                    )
            st_exact_tn = arm4_state_eval(wc, m_exact_tn, tau_worst, False)
            dt_ga_w = gamma_a * dec_f64(float(h_worst_f))
            m_tmp = m_exact_tn
            jh_w = st_exact_tn["j_star"]
            sub_dt = dt_ga_w / Decimal(16)
            for _ in range(16):
                s1 = arm4_state_eval(wc, m_tmp, tau_worst, False, j_hint=jh_w)
                k1 = s1["net"]
                jh_w = s1["j_star"]
                k2 = arm4_state_eval(
                    wc, m_tmp + Decimal("0.5") * sub_dt * k1, tau_worst, False, j_hint=jh_w
                )["net"]
                k3 = arm4_state_eval(
                    wc, m_tmp + Decimal("0.5") * sub_dt * k2, tau_worst, False, j_hint=jh_w
                )["net"]
                k4 = arm4_state_eval(wc, m_tmp + sub_dt * k3, tau_worst, False, j_hint=jh_w)["net"]
                m_tmp += (sub_dt / Decimal(6)) * (k1 + Decimal(2) * k2 + Decimal(2) * k3 + k4)
            st_exact_mid = arm4_state_eval(wc, m_tmp, tau_worst, False, j_hint=jh_w)
            min_heat_ratio = st_exact_mid[hk_worst] / st_exact_tn[hk_worst]

        series_json: dict[str, Any] = {}
        for s in ARM4_WORLD_SERIES:
            series_json[s] = {
                "class": series_dec[s]["class"],
                "value": [fmt_dec(v) for v in series_dec[s]["value"]],
                "accuracy": [fmt_acc(a) for a in series_dec[s]["accuracy"]],
                "scale": [fmt_dec(sc) for sc in series_dec[s]["scale"]],
            }

        c4_res = max(max_m1_m2_rel, max_fe_rel, max_turns_rel)
        c12_res = Decimal("0.5") / min_heat_ratio if min_heat_ratio > 0 else Decimal(999)
        checks = [
            {
                "name": f"4 {world_name}",
                "residual": fmt_dec(c4_res),
                "bound": "1e-30",
                "passes": domain_ok and mono_ok and (c4_res <= Decimal("1e-30")),
            },
            {
                "name": f"9 {world_name}",
                "residual": fmt_dec(c9_val),
                "bound": fmt_dec(TWO_POW_NEG_20),
                "passes": c9_val <= TWO_POW_NEG_20,
            },
            {
                "name": f"10 {world_name}",
                "residual": fmt_dec(max_f64_frac),
                "bound": "1",
                "passes": max_f64_frac <= Decimal(1),
            },
            {
                "name": f"12 {world_name}",
                "residual": fmt_dec(c12_res),
                "bound": "1",
                "passes": min_heat_ratio >= Decimal("0.5"),
            },
        ]
        reported = [
            {"name": f"10 {world_name} max_f64_fraction", "value": fmt_dec(max_f64_frac)},
            {"name": f"12 {world_name} min_heat_rate_ratio", "value": fmt_dec(min_heat_ratio)},
        ]

        return {
            "wc": wc,
            "segments": segments,
            "seg_endpoints": m1["seg_endpoints"],
            "times_s": times_s,
            "times_f": times_f,
            "times_d": times_d,
            "m1": m1,
            "series_dec": series_dec,
            "max_vals": max_vals,
            "max_state": max_state,
            "start_vals": start_vals,
            "e_j_max_ceil": e_j_max_ceil,
            "world_json": {"times_s": times_s, "series": series_json},
            "case_json": {
                "segments": None,
                "max": {k: fmt_dec(v) for k, v in max_vals.items()},
                "max_state": max_state,
                "start": {k: fmt_dec(v) for k, v in start_vals.items()},
            },
            "checks": checks,
            "reported": reported,
        }


# ---------------------------------------------------------------------------
# Plant calculators (P1 - P22)
# ---------------------------------------------------------------------------


def _best_r_entry(
    times_s: list[float],
    times_d: list[Decimal],
    series: str,
    step_s: float,
    honest_info: dict[str, Any],
    planted_vals: list[Decimal],
) -> tuple[float, Decimal, Decimal, Decimal, Decimal, Decimal]:
    """Pick output time maximizing margin = |planted - honest| / tol on R entries."""
    step_d = dec_f64(step_s)
    cls_list = honest_info["series_dec"][series]["class"]
    val_list = honest_info["series_dec"][series]["value"]
    sc_list = honest_info["series_dec"][series]["scale"]
    acc_list = honest_info["series_dec"][series]["accuracy"]
    segs = honest_info["segments"]

    best_margin = Decimal(-1)
    best_tuple: tuple[float, Decimal, Decimal, Decimal, Decimal, Decimal] | None = None
    for i, t_val in enumerate(times_d):
        if cls_list[i] != "R":
            continue
        h_v = val_list[i]
        p_v = planted_vals[i]
        dist = abs(p_v - h_v)
        tol = compute_arm35_tolerance(
            series,
            t_val,
            step_d,
            segs,
            sc_list[i],
            Decimal(fmt_acc(acc_list[i])),
        )
        margin = dist / tol
        if margin > best_margin:
            best_margin = margin
            best_tuple = (times_s[i], h_v, p_v, dist, tol, margin)
    assert best_tuple is not None
    return best_tuple


def compute_arm3_plants(
    inputs: dict[str, Any],
    solved: dict[str, dict[str, Any]],
    *,
    p1_world: str,
    p1_step: float,
    p2_world: str,
    p2_step: float,
    p3_world: str,
    p3_step: float,
    p4_world: str,
    p4_step: float,
    p6_world: str,
    p6_step: float,
    p8_world: str,
    p8_step: float,
    p9_world: str,
    p9_step: float,
    p10_world: str,
    p10_step: float,
    p22_world: str,
    p22_step: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Compute all Arm 3 plant rows, plants_reported, and planted_series."""
    plants: list[dict[str, Any]] = []
    plants_reported: list[dict[str, Any]] = []
    planted_series: dict[str, Any] = {}

    with localcontext() as ctx:
        ctx.prec = WORK_PREC

        # --- P1: W_p booked as 0 ---
        h1 = solved[p1_world]
        p1_vals = [Decimal(0) for _ in h1["times_d"]]
        t_b, hv, pv, dist, tol, marg = _best_r_entry(
            h1["times_s"], h1["times_d"], "population_work", p1_step, h1, p1_vals
        )
        plants.append(
            _plant_row(
                plant="P1",
                check="C3.1",
                series="population_work",
                cls="R",
                world=p1_world,
                step_s=p1_step,
                time_s=t_b,
                honest=hv,
                planted=pv,
                distance=dist,
                expected_tolerance=tol,
                margin=marg,
                no_margin=False,
            )
        )
        step_f = Fraction(p1_step)
        end_f = Fraction(float(inputs["worlds"][p1_world]["end_s"]))
        n_steps = int(end_f / step_f)
        d_rate = h1["segments"][0]["rates"]["drag_heat"]
        p1_ts = [float(step_f * i) for i in range(1, n_steps + 1)]
        p1_res = [fmt_dec(-d_rate * dec_f64(t)) for t in p1_ts]
        p1_sc = [fmt_dec(d_rate * dec_f64(t)) for t in p1_ts]
        plants_reported.append(
            {
                "plant": "P1",
                "run": _find_plant_run_name(inputs, "P1", p1_world, p1_step),
                "ledger": "rotor_energy",
                "times_s": p1_ts,
                "residual": p1_res,
                "scale": p1_sc,
                "truncation": ["0"] * len(p1_ts),
            }
        )

        # --- P2: loaded affinity x - w in rates and Q_k (at gamma = 0) ---
        h2 = solved[p2_world]
        wc2 = h2["wc"]
        seg2 = h2["segments"][0]
        tau2 = seg2["tau"]
        r2 = seg2["root"]
        w0_2 = r2.w0
        jp2 = r2.b_plus * (wc2.lam * w0_2).exp()
        jm2 = r2.b_minus * (-(Decimal(1) - wc2.lam) * w0_2).exp()
        j2 = jp2 - jm2
        omega2 = wc2.Theta * j2
        Jp2 = jp2 * wc2.count / N_F
        Jm2 = jm2 * wc2.count / N_F
        J2 = Jp2 - Jm2
        wx2_rate = wc2.count * tau2 * omega2 * Decimal("1e-9")
        wp2_rate = wc2.count * wc2.kBT_pJ * j2 * w0_2
        qk2_rate = -wc2.RT_pJ_fmol * J2 * (r2.x - w0_2)
        p2_rates = {
            "omega": omega2,
            "theta": omega2,
            "drag_heat": Decimal(0),
            "external_work": wx2_rate,
            "population_work": wp2_rate,
            "kinetic_heat": qk2_rate,
            "forward": Jp2,
            "reverse": Jm2,
        }
        p2_series_all: dict[str, list[Decimal]] = {}
        for s in (
            "drag_heat",
            "external_work",
            "forward",
            "kinetic_heat",
            "omega",
            "population_work",
            "reverse",
            "theta",
        ):
            if s == "omega":
                p2_series_all[s] = [p2_rates[s] for _ in h2["times_d"]]
            else:
                p2_series_all[s] = [p2_rates[s] * t for t in h2["times_d"]]
        for s in (
            "omega",
            "theta",
            "forward",
            "reverse",
            "external_work",
            "population_work",
            "kinetic_heat",
        ):
            t_b, hv, pv, dist, tol, marg = _best_r_entry(
                h2["times_s"], h2["times_d"], s, p2_step, h2, p2_series_all[s]
            )
            plants.append(
                _plant_row(
                    plant="P2",
                    check="C3.1",
                    series=s,
                    cls="R",
                    world=p2_world,
                    step_s=p2_step,
                    time_s=t_b,
                    honest=hv,
                    planted=pv,
                    distance=dist,
                    expected_tolerance=tol,
                    margin=marg,
                    no_margin=False,
                )
            )
        planted_series["P2"] = {
            f"{p2_world}|{p2_step}": {
                s: {"times_s": h2["times_s"], "value": [fmt_dec(v) for v in p2_series_all[s]]}
                for s in sorted(p2_series_all)
            }
        }
        step_f2 = Fraction(p2_step)
        n_st2 = int(Fraction(float(inputs["worlds"][p2_world]["end_s"])) / step_f2)
        p2_ts = [float(step_f2 * i) for i in range(1, n_st2 + 1)]
        r2_rate = Decimal(2) * wx2_rate
        s2_rate = abs(-wc2.RT_pJ_fmol * J2 * r2.x) + abs(wx2_rate) + abs(qk2_rate)
        plants_reported.append(
            {
                "plant": "P2",
                "run": _find_plant_run_name(inputs, "P2", p2_world, p2_step),
                "ledger": "energy",
                "times_s": p2_ts,
                "residual": [fmt_dec(r2_rate * dec_f64(t)) for t in p2_ts],
                "scale": [fmt_dec(s2_rate * dec_f64(t)) for t in p2_ts],
                "truncation": ["0"] * len(p2_ts),
            }
        )

        # --- P3: slip mode J_s = (kappa/20)(c_P)(1 - e^x) ---
        h3 = solved[p3_world]
        wc3 = h3["wc"]
        r3 = h3["segments"][0]["root"]
        J_s = (wc3.kappa / Decimal(20)) * wc3.c_P0 * (Decimal(1) - r3.x.exp())
        j_s = J_s * N_F / wc3.count
        theta_p3 = [
            h3["series_dec"]["theta"]["value"][i] + wc3.Theta * j_s * t
            for i, t in enumerate(h3["times_d"])
        ]
        t_b, hv, pv, dist, tol, marg = _best_r_entry(
            h3["times_s"], h3["times_d"], "theta", p3_step, h3, theta_p3
        )
        plants.append(
            _plant_row(
                plant="P3",
                check="C3.1",
                series="theta",
                cls="R",
                world=p3_world,
                step_s=p3_step,
                time_s=t_b,
                honest=hv,
                planted=pv,
                distance=dist,
                expected_tolerance=tol,
                margin=marg,
                no_margin=False,
            )
        )
        step_f3 = Fraction(p3_step)
        n_st3 = int(Fraction(float(inputs["worlds"][p3_world]["end_s"])) / step_f3)
        p3_ts = [float(step_f3 * i) for i in range(1, n_st3 + 1)]
        r3_rate = wc3.Theta * j_s
        s3_rate = abs(wc3.Theta * (r3.j_star + j_s)) + abs(wc3.Theta * r3.j_star)
        plants_reported.append(
            {
                "plant": "P3",
                "run": _find_plant_run_name(inputs, "P3", p3_world, p3_step),
                "ledger": "rotor_turns",
                "times_s": p3_ts,
                "residual": [fmt_dec(r3_rate * dec_f64(t)) for t in p3_ts],
                "scale": [fmt_dec(s3_rate * dec_f64(t)) for t in p3_ts],
                "truncation": ["0"] * len(p3_ts),
            }
        )

        # --- P4: no load in reverse rate: J- = J+ e^x ---
        h4 = solved[p4_world]
        p4_series_all = _solve_p4_held_world(h4["wc"], h4["segments"], h4["times_d"])
        for s in (
            "omega",
            "theta",
            "drag_heat",
            "population_work",
            "kinetic_heat",
            "forward",
            "reverse",
        ):
            t_b, hv, pv, dist, tol, marg = _best_r_entry(
                h4["times_s"], h4["times_d"], s, p4_step, h4, p4_series_all[s]
            )
            plants.append(
                _plant_row(
                    plant="P4",
                    check="C3.1",
                    series=s,
                    cls="R",
                    world=p4_world,
                    step_s=p4_step,
                    time_s=t_b,
                    honest=hv,
                    planted=pv,
                    distance=dist,
                    expected_tolerance=tol,
                    margin=marg,
                    no_margin=False,
                )
            )
        planted_series["P4"] = {
            f"{p4_world}|{p4_step}": {
                s: {"times_s": h4["times_s"], "value": [fmt_dec(v) for v in p4_series_all[s]]}
                for s in sorted(p4_series_all)
            }
        }

        # --- P6: per-Hz drag read as rad/s ---
        h6 = solved[p6_world]
        w6_mod = json.loads(json.dumps(inputs["worlds"][p6_world]))
        w6_mod["rotor"]["drag"]["per"] = "rad_per_s"
        p6_sol = solve_arm35_world(f"{p6_world}_P6", w6_mod, [p6_step])
        for s in (
            "omega",
            "theta",
            "drag_heat",
            "population_work",
            "kinetic_heat",
            "forward",
            "reverse",
        ):
            t_b, hv, pv, dist, tol, marg = _best_r_entry(
                h6["times_s"], h6["times_d"], s, p6_step, h6, p6_sol["series_dec"][s]["value"]
            )
            plants.append(
                _plant_row(
                    plant="P6",
                    check="C3.1",
                    series=s,
                    cls="R",
                    world=p6_world,
                    step_s=p6_step,
                    time_s=t_b,
                    honest=hv,
                    planted=pv,
                    distance=dist,
                    expected_tolerance=tol,
                    margin=marg,
                    no_margin=False,
                )
            )
        planted_series["P6"] = {
            f"{p6_world}|{p6_step}": {
                s: {
                    "times_s": h6["times_s"],
                    "value": [fmt_dec(v) for v in p6_sol["series_dec"][s]["value"]],
                }
                for s in (
                    "drag_heat",
                    "external_work",
                    "forward",
                    "kinetic_heat",
                    "omega",
                    "population_work",
                    "reverse",
                    "theta",
                )
            }
        }

        # --- P8: angle advances per fmol of cycles: theta_p = theta* * N_r / n_f ---
        h8 = solved[p8_world]
        wc8 = h8["wc"]
        ratio_8 = wc8.count / N_F
        theta_p8 = [v * ratio_8 for v in h8["series_dec"]["theta"]["value"]]
        t_b, hv, pv, dist, tol, marg = _best_r_entry(
            h8["times_s"], h8["times_d"], "theta", p8_step, h8, theta_p8
        )
        plants.append(
            _plant_row(
                plant="P8",
                check="C3.1",
                series="theta",
                cls="R",
                world=p8_world,
                step_s=p8_step,
                time_s=t_b,
                honest=hv,
                planted=pv,
                distance=dist,
                expected_tolerance=tol,
                margin=marg,
                no_margin=False,
            )
        )
        step_f8 = Fraction(p8_step)
        n_st8 = int(Fraction(float(inputs["worlds"][p8_world]["end_s"])) / step_f8)
        p8_ts = [float(step_f8 * i) for i in range(1, n_st8 + 1)]
        omega8 = h8["segments"][0]["omega"]
        plants_reported.append(
            {
                "plant": "P8",
                "run": _find_plant_run_name(inputs, "P8", p8_world, p8_step),
                "ledger": "rotor_turns",
                "times_s": p8_ts,
                "residual": [fmt_dec(omega8 * dec_f64(t) * (ratio_8 - Decimal(1))) for t in p8_ts],
                "scale": [
                    fmt_dec(abs(omega8) * dec_f64(t) * (ratio_8 + Decimal(1))) for t in p8_ts
                ],
                "truncation": ["0"] * len(p8_ts),
            }
        )

        # --- P9: drag torque lagged one step ---
        h9 = solved[p9_world]
        wc9 = h9["wc"]
        r9 = h9["segments"][0]["root"]
        step_f9 = Fraction(p9_step)
        h9_d = dec_f64(p9_step)
        n_st9 = int(Fraction(float(inputs["worlds"][p9_world]["end_s"])) / step_f9)
        j_prev = Decimal(0)
        theta_acc = Decimal(0)
        res_acc = Decimal(0)
        sc_acc = Decimal(0)
        coeff_d = wc9.count * wc9.gamma * wc9.Theta * wc9.Theta * h9_d * Decimal("1e-9")
        p9_by_t_omega: dict[Fraction, Decimal] = {Fraction(0): Decimal(0)}
        p9_by_t_theta: dict[Fraction, Decimal] = {Fraction(0): Decimal(0)}
        p9_ts: list[float] = []
        p9_res: list[str] = []
        p9_sc: list[str] = []
        for idx_s in range(1, n_st9 + 1):
            w_lag = r9.w0 + wc9.r * j_prev
            j_cur = (
                r9.b_plus * (-wc9.lam * w_lag).exp()
                - r9.b_minus * ((Decimal(1) - wc9.lam) * w_lag).exp()
            )
            theta_acc += wc9.Theta * h9_d * j_cur
            res_acc += coeff_d * j_cur * (j_prev - j_cur)
            sc_acc += coeff_d * (abs(j_cur * j_prev) + j_cur * j_cur)
            t_f_cur = step_f9 * idx_s
            p9_by_t_omega[t_f_cur] = wc9.Theta * j_cur
            p9_by_t_theta[t_f_cur] = theta_acc
            p9_ts.append(float(t_f_cur))
            p9_res.append(fmt_dec(res_acc))
            p9_sc.append(fmt_dec(sc_acc))
            j_prev = j_cur

        p9_theta_out = [p9_by_t_theta[Fraction(t)] for t in h9["times_s"]]
        p9_omega_out = [p9_by_t_omega[Fraction(t)] for t in h9["times_s"]]
        t_b, hv, pv, dist, tol, marg = _best_r_entry(
            h9["times_s"], h9["times_d"], "theta", p9_step, h9, p9_theta_out
        )
        plants.append(
            _plant_row(
                plant="P9",
                check="C3.1",
                series="theta",
                cls="R",
                world=p9_world,
                step_s=p9_step,
                time_s=t_b,
                honest=hv,
                planted=pv,
                distance=dist,
                expected_tolerance=tol,
                margin=marg,
                no_margin=False,
            )
        )
        planted_series["P9"] = {
            f"{p9_world}|{p9_step}": {
                "omega": {"times_s": h9["times_s"], "value": [fmt_dec(v) for v in p9_omega_out]},
                "theta": {"times_s": h9["times_s"], "value": [fmt_dec(v) for v in p9_theta_out]},
            }
        }
        plants_reported.append(
            {
                "plant": "P9",
                "run": _find_plant_run_name(inputs, "P9", p9_world, p9_step),
                "ledger": "rotor_energy",
                "times_s": p9_ts,
                "residual": p9_res,
                "scale": p9_sc,
                "truncation": ["0"] * len(p9_ts),
            }
        )

        # --- P10: rows read one output late (C3.2 E check at t=0 on theta & drag_heat) ---
        h10 = solved[p10_world]
        for s in ("theta", "drag_heat"):
            v_next = h10["series_dec"][s]["value"][1]
            plants.append(
                _plant_row(
                    plant="P10",
                    check="C3.2",
                    series=s,
                    cls="E",
                    world=p10_world,
                    step_s=p10_step,
                    time_s=0.0,
                    honest=Decimal(0),
                    planted=v_next,
                    distance=abs(v_next),
                    expected_tolerance=Decimal(0),
                    margin=None,
                    no_margin=True,
                    expected_count=1,
                )
            )

        # --- P22: forward flux scaled by 1 + 2^-20 in _population_one_way ---
        h22 = solved[p22_world]
        seg22 = h22["segments"][0]
        Jp22 = seg22["J_plus"]
        Jm22 = seg22["J_minus"]
        r_p22 = (TWO_POW_NEG_20 * Jp22) / ((Decimal(1) + TWO_POW_NEG_20) * Jp22 + Jm22)
        t_end_22 = h22["times_d"][-1]
        tol_22 = compute_arm35_tolerance(
            "cycle_one_way_gap_relative",
            t_end_22,
            dec_f64(p22_step),
            h22["segments"],
            Decimal(1),
            Decimal(0),
        )
        plants.append(
            _plant_row(
                plant="P22",
                check="C3.1",
                series="cycle_one_way_gap_relative",
                cls="R",
                world=p22_world,
                step_s=p22_step,
                time_s=h22["times_s"][-1],
                honest=Decimal(0),
                planted=r_p22,
                distance=r_p22,
                expected_tolerance=tol_22,
                margin=r_p22 / tol_22,
                no_margin=False,
            )
        )

    return plants, plants_reported, planted_series


def _solve_p4_held_world(
    wc: WorldConstants,
    segments: list[dict[str, Any]],
    times_d: list[Decimal],
) -> dict[str, list[Decimal]]:
    """Solve P4 (no load in reverse rate: J- = J+ e^x) on a held-drive world."""
    with localcontext() as ctx:
        ctx.prec = WORK_PREC
        seg_p4: list[dict[str, Any]] = []
        for seg in segments:
            tau = seg["tau"]
            r0 = seg["root"]
            # j = (b+ - b-) * exp(-lam * (w0 + r*j))
            diff_b = r0.b_plus - r0.b_minus
            if wc.lam == 0 or wc.r == 0 or diff_b == 0:
                j_p = diff_b * (-wc.lam * r0.w0).exp()
            else:
                # (lam*r*j) exp(lam*r*j) = lam*r*(b+ - b-) * exp(-lam*w0)
                a_arg = wc.lam * wc.r * diff_b
                if a_arg > 0:
                    j_p = lambert_w_log(a_arg.ln() - wc.lam * r0.w0) / (wc.lam * wc.r)
                else:
                    # Bracketed Newton fallback for negative diff_b (not expected here).
                    lo, hi = diff_b * (-wc.lam * r0.w0).exp(), Decimal(0)
                    if lo > hi:
                        lo, hi = hi, lo
                    j_p = (lo + hi) * Decimal("0.5")
                    for _ in range(100):
                        fv = j_p - diff_b * (-wc.lam * (r0.w0 + wc.r * j_p)).exp()
                        dfv = (
                            Decimal(1)
                            + wc.lam * wc.r * diff_b * (-wc.lam * (r0.w0 + wc.r * j_p)).exp()
                        )
                        j_p -= fv / dfv
                        if abs(fv) <= Decimal("1e-62") * (abs(j_p) + Decimal(1)):
                            break
            w_p = r0.w0 + wc.r * j_p
            X_p = r0.x + w_p
            jp_p = r0.b_plus * (-wc.lam * w_p).exp()
            jm_p = r0.b_minus * (-wc.lam * w_p).exp()
            omega_p = wc.Theta * j_p
            Jp_p = jp_p * wc.count / N_F
            Jm_p = jm_p * wc.count / N_F
            seg_p4.append(
                {
                    "from_s": seg["from_s"],
                    "to_s": seg["to_s"],
                    "omega": omega_p,
                    "rates": {
                        "theta": omega_p,
                        "drag_heat": wc.count * wc.gamma * omega_p * omega_p * Decimal("1e-9"),
                        "external_work": wc.count * tau * omega_p * Decimal("1e-9"),
                        "population_work": wc.count * wc.kBT_pJ * j_p * w_p,
                        "kinetic_heat": -wc.count * wc.kBT_pJ * j_p * X_p,
                        "forward": Jp_p,
                        "reverse": Jm_p,
                    },
                }
            )

        out: dict[str, list[Decimal]] = {
            s: []
            for s in (
                "drag_heat",
                "external_work",
                "forward",
                "kinetic_heat",
                "omega",
                "population_work",
                "reverse",
                "theta",
            )
        }
        for t_val in times_d:
            # Active segment for omega.
            active = seg_p4[-1]
            for idx, sg in enumerate(seg_p4):
                if idx == len(seg_p4) - 1:
                    if sg["from_s"] <= t_val <= sg["to_s"]:
                        active = sg
                        break
                elif sg["from_s"] <= t_val < sg["to_s"]:
                    active = sg
                    break
            out["omega"].append(active["omega"])
            for k in (
                "theta",
                "drag_heat",
                "external_work",
                "population_work",
                "kinetic_heat",
                "forward",
                "reverse",
            ):
                v_sum = Decimal(0)
                for sg in seg_p4:
                    dt = min(sg["to_s"], t_val) - sg["from_s"]
                    if dt > 0:
                        v_sum += sg["rates"][k] * dt
                out[k].append(v_sum)
        return out


def compute_arm4_plants(
    inputs: dict[str, Any],
    solved: dict[str, dict[str, Any]],
    *,
    w4a_name: str,
    judged_steps: list[float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Compute Arm 4 plants P7, P11, P12, P13, P14, P15, P16."""
    plants: list[dict[str, Any]] = []
    plants_reported: list[dict[str, Any]] = []
    planted_series: dict[str, Any] = {}

    with localcontext() as ctx:
        ctx.prec = WORK_PREC
        w4a_spec = inputs["worlds"][w4a_name]
        h4a = solved[w4a_name]
        wc = h4a["wc"]
        assert wc.n_P0 is not None and wc.n_N0 is not None
        segs = h4a["segments"]
        times_s = h4a["times_s"]
        times_f = h4a["times_f"]
        times_d = h4a["times_d"]
        compare_f = [Fraction(float(t)) for t in w4a_spec["compare_s"]]
        compare_idx = [times_f.index(tf) for tf in compare_f]

        # Three registered steps h_1 > h_2 > h_3.
        h1, h2, h3 = sorted(judged_steps, reverse=True)
        h1_f, h2_f, h3_f = Fraction(h1), Fraction(h2), Fraction(h3)
        S3 = Decimal(int(Fraction(float(w4a_spec["end_s"])) / h3_f))
        C_max = max(abs(r["m"]) for r in h4a["m1"]["rows"])

        # ARS(2,2,2) honest step-error sizing model at h1, h2, h3 (LAWS.md §10).
        ars1 = solve_arm4_ars222_decimal(wc, segs, h1_f, times_f)
        ars2 = solve_arm4_ars222_decimal(wc, segs, h2_f, times_f)
        ars3 = solve_arm4_ars222_decimal(wc, segs, h3_f, times_f)

        def expected_s_tau(series: str) -> Decimal:
            d2 = Decimal(0)
            d1 = Decimal(0)
            for tf in compare_f:
                v1, v2, v3 = ars1[tf][series], ars2[tf][series], ars3[tf][series]
                d2 = max(d2, abs(v2 - v1))
                d1 = max(d1, abs(v3 - v2))
            est = max(d1 / Decimal(3), d2 / Decimal(12))
            sc_last = h4a["series_dec"][series]["scale"][-1]
            s_r = compute_arm4_s_r(h4a["seg_endpoints"], h3_f, series)
            e_round = CEIL_K_4 * (S3 + Decimal(1)) * U_F64 * sc_last
            if s_r > 0:
                e_round += Decimal(2) * Decimal(s_r + 1) * U_F64 * C_max
            return Decimal(3) * est + e_round

        def best_s_entry(
            series: str, planted_by_tf: dict[Fraction, Decimal]
        ) -> tuple[float, Decimal, Decimal, Decimal, Decimal, Decimal]:
            tau = expected_s_tau(series)
            best_d = Decimal(-1)
            best_i = compare_idx[0]
            best_p = Decimal(0)
            for idx_t in compare_idx:
                tf = times_f[idx_t]
                hv = h4a["series_dec"][series]["value"][idx_t]
                pv = planted_by_tf[tf]
                d = abs(pv - hv)
                if d > best_d:
                    best_d = d
                    best_i = idx_t
                    best_p = pv
            hv = h4a["series_dec"][series]["value"][best_i]
            return times_s[best_i], hv, best_p, best_d, tau, best_d / tau

        # C4.2 identity tolerances at h3.
        def c42_tol(ident: str, idx_t: int) -> Decimal:
            t_val = times_d[idx_t]
            S = Decimal(int(times_f[idx_t] / h3_f))
            r1 = h4a["m1"]["rows"][idx_t]
            if ident == "material":
                return CEIL_K_4 * (S + Decimal(1)) * U_F64 * (wc.n_P0 + wc.n_N0)
            if ident == "turns":
                return (
                    CEIL_K_4
                    * (S + Decimal(1))
                    * U_F64
                    * (r1["scale_theta"] + wc.Theta * (N_F / wc.count) * (wc.n_N0 + r1["tv_m"]))
                    + Decimal(2) * wc.Theta * h4a["e_j_max_ceil"] * t_val
                )
            if ident == "rotor_energy":
                return (
                    CEIL_K_4
                    * (S + Decimal(1))
                    * U_F64
                    * (
                        r1["scale_population_work"]
                        + r1["scale_external_work"]
                        + r1["scale_drag_heat"]
                    )
                    + Decimal(2)
                    * wc.count
                    * wc.kBT_pJ
                    * h4a["max_vals"]["w"]
                    * h4a["e_j_max_ceil"]
                    * t_val
                )
            raise ValueError(ident)

        # --- P7: dm/dt = J+ while unlocked ---
        end_f = Fraction(float(w4a_spec["end_s"]))
        n_steps_p7 = int(end_f / h3_f)
        p7_step_grid = [h3_f * i for i in range(n_steps_p7 + 1)]
        p7_exact = solve_arm4_method1_quadrature(
            wc,
            segs,
            p7_step_grid,
            quad_n=8,
            rate_key="forward",
            extra_integrals=("R7m", "R7e", "F_rate_p7", "net_transfer"),
        )
        p7_ars = solve_arm4_ars222_decimal(
            wc,
            segs,
            h3_f,
            p7_step_grid,
            rate_key="forward",
            extra_integrals=("R7m", "R7e"),
        )
        p7_by_t = p7_exact["by_time"]

        # P7 C4.1 rows (n_P, n_N, V_PN)
        for s in ("n_P", "n_N", "V_PN"):
            t_b, hv, pv, dist, tol, marg = best_s_entry(s, {tf: p7_by_t[tf][s] for tf in compare_f})
            plants.append(
                _plant_row(
                    plant="P7",
                    check="C4.1",
                    series=s,
                    cls="S",
                    world=w4a_name,
                    step_s=h3,
                    time_s=t_b,
                    honest=hv,
                    planted=pv,
                    distance=dist,
                    expected_tolerance=tol,
                    margin=marg,
                    no_margin=False,
                )
            )
        # P7 C4.2 turns row: theta_p - Theta*(n_f/N_r)*(n_N_p - n_N0) = -Theta*(n_f/N_r)*R7m
        best_m7 = Decimal(-1)
        best_r7_tup = None
        for idx_t in compare_idx:
            tf = times_f[idx_t]
            r_p7 = p7_by_t[tf]
            res_turns = r_p7["theta"] - wc.Theta * (N_F / wc.count) * (r_p7["n_N"] - wc.n_N0)
            tol = c42_tol("turns", idx_t)
            marg = abs(res_turns) / tol
            if marg > best_m7:
                best_m7 = marg
                best_r7_tup = (times_s[idx_t], res_turns, abs(res_turns), tol, marg)
        assert best_r7_tup is not None
        plants.append(
            _plant_row(
                plant="P7",
                check="C4.2",
                series="turns",
                cls="R",
                world=w4a_name,
                step_s=h3,
                time_s=best_r7_tup[0],
                honest=Decimal(0),
                planted=best_r7_tup[1],
                distance=best_r7_tup[2],
                expected_tolerance=best_r7_tup[3],
                margin=best_r7_tup[4],
                no_margin=False,
            )
        )
        planted_series["P7"] = {
            f"{w4a_name}|{h3}": {
                s: {
                    "times_s": times_s,
                    "value": [fmt_dec(p7_by_t[tf][s]) for tf in times_f],
                }
                for s in ("V_PN", "n_N", "n_P")
            }
        }
        p7_run = _find_plant_run_name(inputs, "P7", w4a_name, h3)
        p7_ts_rep = [float(h3_f * i) for i in range(1, n_steps_p7 + 1)]
        p7_tfs_rep = [h3_f * i for i in range(1, n_steps_p7 + 1)]
        plants_reported.append(
            {
                "plant": "P7",
                "run": p7_run,
                "ledger": "material",
                "times_s": p7_ts_rep,
                "residual": [fmt_dec(p7_by_t[tf]["R7m"]) for tf in p7_tfs_rep],
                "scale": [
                    fmt_dec(Decimal(2) * p7_by_t[tf]["tv_m"] + p7_by_t[tf]["tv_net_transfer"])
                    for tf in p7_tfs_rep
                ],
                "truncation": [
                    fmt_dec(Decimal(3) * abs(p7_by_t[tf]["R7m"] - p7_ars[tf]["R7m"]))
                    for tf in p7_tfs_rep
                ],
            }
        )
        plants_reported.append(
            {
                "plant": "P7",
                "run": p7_run,
                "ledger": "energy",
                "times_s": p7_ts_rep,
                "residual": [fmt_dec(p7_by_t[tf]["R7e"]) for tf in p7_tfs_rep],
                "scale": [
                    fmt_dec(
                        p7_by_t[tf]["tv_F_rate_p7"]
                        + p7_by_t[tf]["scale_kinetic_heat"]
                        + p7_by_t[tf]["scale_drag_heat"]
                        + p7_by_t[tf]["scale_external_work"]
                    )
                    for tf in p7_tfs_rep
                ],
                "truncation": [
                    fmt_dec(Decimal(3) * abs(p7_by_t[tf]["R7e"] - p7_ars[tf]["R7e"]))
                    for tf in p7_tfs_rep
                ],
            }
        )

        # --- P11: n_P(t) = n_P(0) ---
        best_m11 = Decimal(-1)
        best_11 = None
        for idx_t in compare_idx:
            m_v = h4a["m1"]["rows"][idx_t]["m"]
            tol = c42_tol("material", idx_t)
            marg = abs(m_v) / tol
            if marg > best_m11:
                best_m11 = marg
                best_11 = (times_s[idx_t], m_v, abs(m_v), tol, marg)
        assert best_11 is not None
        plants.append(
            _plant_row(
                plant="P11",
                check="C4.2",
                series="material",
                cls="R",
                world=w4a_name,
                step_s=h3,
                time_s=best_11[0],
                honest=Decimal(0),
                planted=best_11[1],
                distance=best_11[2],
                expected_tolerance=best_11[3],
                margin=best_11[4],
                no_margin=False,
            )
        )
        t_b, hv, pv, dist, tol, marg = best_s_entry("n_P", {tf: wc.n_P0 for tf in compare_f})
        plants.append(
            _plant_row(
                plant="P11",
                check="C4.1",
                series="n_P",
                cls="S",
                world=w4a_name,
                step_s=h3,
                time_s=t_b,
                honest=hv,
                planted=pv,
                distance=dist,
                expected_tolerance=tol,
                margin=marg,
                no_margin=False,
            )
        )

        # --- P12: theta_p = Theta * (n_f / N_r) * forward ---
        best_m12 = Decimal(-1)
        best_12 = None
        for idx_t in compare_idx:
            r1 = h4a["m1"]["rows"][idx_t]
            res_t = wc.Theta * (N_F / wc.count) * r1["reverse"]
            tol = c42_tol("turns", idx_t)
            marg = abs(res_t) / tol
            if marg > best_m12:
                best_m12 = marg
                best_12 = (times_s[idx_t], res_t, abs(res_t), tol, marg)
        assert best_12 is not None
        plants.append(
            _plant_row(
                plant="P12",
                check="C4.2",
                series="turns",
                cls="R",
                world=w4a_name,
                step_s=h3,
                time_s=best_12[0],
                honest=Decimal(0),
                planted=best_12[1],
                distance=best_12[2],
                expected_tolerance=best_12[3],
                margin=best_12[4],
                no_margin=False,
            )
        )
        t_b, hv, pv, dist, tol, marg = best_s_entry(
            "theta",
            {
                times_f[i]: wc.Theta * (N_F / wc.count) * h4a["m1"]["rows"][i]["forward"]
                for i in compare_idx
            },
        )
        plants.append(
            _plant_row(
                plant="P12",
                check="C4.1",
                series="theta",
                cls="S",
                world=w4a_name,
                step_s=h3,
                time_s=t_b,
                honest=hv,
                planted=pv,
                distance=dist,
                expected_tolerance=tol,
                margin=marg,
                no_margin=False,
            )
        )

        # --- P13: D_p = 0.5 * D ---
        best_m13 = Decimal(-1)
        best_13 = None
        for idx_t in compare_idx:
            r1 = h4a["m1"]["rows"][idx_t]
            res_e = Decimal("0.5") * r1["drag_heat"]
            tol = c42_tol("rotor_energy", idx_t)
            marg = abs(res_e) / tol
            if marg > best_m13:
                best_m13 = marg
                best_13 = (times_s[idx_t], res_e, abs(res_e), tol, marg)
        assert best_13 is not None
        plants.append(
            _plant_row(
                plant="P13",
                check="C4.2",
                series="rotor_energy",
                cls="R",
                world=w4a_name,
                step_s=h3,
                time_s=best_13[0],
                honest=Decimal(0),
                planted=best_13[1],
                distance=best_13[2],
                expected_tolerance=best_13[3],
                margin=best_13[4],
                no_margin=False,
            )
        )
        t_b, hv, pv, dist, tol, marg = best_s_entry(
            "drag_heat",
            {times_f[i]: Decimal("0.5") * h4a["m1"]["rows"][i]["drag_heat"] for i in compare_idx},
        )
        plants.append(
            _plant_row(
                plant="P13",
                check="C4.1",
                series="drag_heat",
                cls="S",
                world=w4a_name,
                step_s=h3,
                time_s=t_b,
                honest=hv,
                planted=pv,
                distance=dist,
                expected_tolerance=tol,
                margin=marg,
                no_margin=False,
            )
        )

        # --- P14: explicit Euler at h1, h2, h3 ---
        eul1 = solve_arm4_euler_decimal(wc, segs, h1_f, times_f)
        eul2 = solve_arm4_euler_decimal(wc, segs, h2_f, times_f)
        eul3 = solve_arm4_euler_decimal(wc, segs, h3_f, times_f)
        ln2 = Decimal(2).ln()
        for s in ("n_N", "V_PN", "theta"):
            d2_e = max(abs(eul2[tf][s] - eul1[tf][s]) for tf in compare_f)
            d1_e = max(abs(eul3[tf][s] - eul2[tf][s]) for tf in compare_f)
            order_e = (d2_e / d1_e).ln() / ln2
            t_b, hv, pv, dist, tol, marg = best_s_entry(s, {tf: eul3[tf][s] for tf in compare_f})
            plants.append(
                _plant_row(
                    plant="P14",
                    check="C4.1",
                    series=s,
                    cls="S",
                    world=w4a_name,
                    step_s=h3,
                    time_s=t_b,
                    honest=hv,
                    planted=pv,
                    distance=dist,
                    expected_tolerance=tol,
                    margin=marg,
                    no_margin=False,
                    planted_order=order_e,
                )
            )
        p14_keys = (
            "V_PN",
            "drag_heat",
            "external_work",
            "forward",
            "kinetic_heat",
            "n_N",
            "n_P",
            "omega",
            "population_work",
            "reverse",
            "theta",
        )
        planted_series["P14"] = {}
        for h_val, eul_map in ((h1, eul1), (h2, eul2), (h3, eul3)):
            planted_series["P14"][f"{w4a_name}|{h_val}"] = {
                s: {
                    "times_s": times_s,
                    "value": [fmt_dec(eul_map[tf][s]) for tf in times_f],
                }
                for s in p14_keys
            }

        # --- P15: lock creep ---
        lock_seg = next(sg for sg in segs if sg["lock"] == 1)
        t_lock_f = lock_seg["from_f"]
        t_unlock_f = lock_seg["to_f"]
        lock_outs = [tf for tf in times_f if t_lock_f < tf <= t_unlock_f]
        theta_lock = h4a["m1"]["by_time"][t_lock_f]["theta"]
        dt_max = dec_f64(float(t_unlock_f)) - dec_f64(float(t_lock_f))
        creep_max = TWO_POW_NEG_20 * wc.Theta * dt_max
        plants.append(
            _plant_row(
                plant="P15",
                check="C4.3",
                series="theta",
                cls="E",
                world=w4a_name,
                step_s=h3,
                time_s=float(t_unlock_f),
                honest=theta_lock,
                planted=theta_lock + creep_max,
                distance=creep_max,
                expected_tolerance=Decimal(0),
                margin=None,
                no_margin=True,
                expected_count=len(lock_outs),
            )
        )

        # --- P16: restart rows read against uninterrupted next output ---
        restart_run = next(
            r for r in inputs["runs"] if r["world"] == w4a_name and r["role"] == "support"
        )
        t_restart_f = Fraction(float(str(restart_run["variant"]).split()[2]))
        restart_step = float(restart_run["step"]["s"])
        diff_count = 0
        best_d16 = Decimal(-1)
        best_16 = None
        for i in range(len(times_f) - 1):
            if times_f[i] < t_restart_f:
                continue
            v_cur = h4a["series_dec"]["theta"]["value"][i]
            v_nxt = h4a["series_dec"]["theta"]["value"][i + 1]
            d16 = abs(v_nxt - v_cur)
            if d16 > 0:
                diff_count += 1
                if d16 > best_d16:
                    best_d16 = d16
                    best_16 = (times_s[i], v_cur, v_nxt, d16)
        assert best_16 is not None
        plants.append(
            _plant_row(
                plant="P16",
                check="C4.3",
                series="theta",
                cls="E",
                world=w4a_name,
                step_s=restart_step,
                time_s=best_16[0],
                honest=best_16[1],
                planted=best_16[2],
                distance=best_16[3],
                expected_tolerance=Decimal(0),
                margin=None,
                no_margin=True,
                expected_count=diff_count,
            )
        )

    return plants, plants_reported, planted_series


def compute_arm5_plants(
    inputs: dict[str, Any],
    solved: dict[str, dict[str, Any]],
    *,
    t5c_name: str,
    t5f_name: str,
    step_s: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Compute Arm 5 plants P4, P5, P6, P17."""
    plants: list[dict[str, Any]] = []
    plants_reported: list[dict[str, Any]] = []
    planted_series: dict[str, Any] = {}

    with localcontext() as ctx:
        ctx.prec = WORK_PREC

        # --- P4 on T5c ---
        h4 = solved[t5c_name]
        p4_series_all = _solve_p4_held_world(h4["wc"], h4["segments"], h4["times_d"])
        for s in (
            "omega",
            "theta",
            "drag_heat",
            "population_work",
            "kinetic_heat",
            "forward",
            "reverse",
            "external_work",
        ):
            t_b, hv, pv, dist, tol, marg = _best_r_entry(
                h4["times_s"], h4["times_d"], s, step_s, h4, p4_series_all[s]
            )
            plants.append(
                _plant_row(
                    plant="P4",
                    check="C5.1",
                    series=s,
                    cls="R",
                    world=t5c_name,
                    step_s=step_s,
                    time_s=t_b,
                    honest=hv,
                    planted=pv,
                    distance=dist,
                    expected_tolerance=tol,
                    margin=marg,
                    no_margin=False,
                )
            )
        planted_series["P4"] = {
            f"{t5c_name}|{step_s}": {
                s: {"times_s": h4["times_s"], "value": [fmt_dec(v) for v in p4_series_all[s]]}
                for s in sorted(p4_series_all)
            }
        }

        # --- P5 on T5f: drag heat from mean speed ---
        h5 = solved[t5f_name]
        wc5 = h5["wc"]
        d_short_out: list[Decimal] = []
        for i, t_val in enumerate(h5["times_d"]):
            if t_val == 0:
                d_short_out.append(Decimal(0))
            else:
                th = h5["series_dec"]["theta"]["value"][i]
                d_short_out.append(wc5.count * wc5.gamma * th * th / t_val * Decimal("1e-9"))
        t_b, hv, pv, dist, tol, marg = _best_r_entry(
            h5["times_s"], h5["times_d"], "drag_heat", step_s, h5, d_short_out
        )
        plants.append(
            _plant_row(
                plant="P5",
                check="C5.1",
                series="drag_heat",
                cls="R",
                world=t5f_name,
                step_s=step_s,
                time_s=t_b,
                honest=hv,
                planted=pv,
                distance=dist,
                expected_tolerance=tol,
                margin=marg,
                no_margin=False,
            )
        )
        step_f5 = Fraction(step_s)
        end_f5 = Fraction(float(inputs["worlds"][t5f_name]["end_s"]))
        n_st5 = int(end_f5 / step_f5)
        segs5 = h5["segments"]
        p5_ts: list[float] = []
        p5_res: list[str] = []
        p5_sc: list[str] = []
        th_cur = Decimal(0)
        d_cur = Decimal(0)
        dp_prev = Decimal(0)
        dp_tv = Decimal(0)
        seg_ptr = 0
        for idx_s in range(1, n_st5 + 1):
            t0_f = step_f5 * (idx_s - 1)
            t1_f = step_f5 * idx_s
            while seg_ptr < len(segs5) - 1 and t0_f >= segs5[seg_ptr]["to_f"]:
                seg_ptr += 1
            sg = segs5[seg_ptr]
            dt = dec_f64(step_s)
            th_cur += sg["rates"]["theta"] * dt
            d_cur += sg["rates"]["drag_heat"] * dt
            t_cur = dec_f64(float(t1_f))
            dp_cur = wc5.count * wc5.gamma * th_cur * th_cur / t_cur * Decimal("1e-9")
            dp_tv += abs(dp_cur - dp_prev)
            dp_prev = dp_cur
            p5_ts.append(float(t1_f))
            p5_res.append(fmt_dec(d_cur - dp_cur))
            p5_sc.append(fmt_dec(d_cur + dp_tv))
        plants_reported.append(
            {
                "plant": "P5",
                "run": _find_plant_run_name(inputs, "P5", t5f_name, step_s),
                "ledger": "rotor_energy",
                "times_s": p5_ts,
                "residual": p5_res,
                "scale": p5_sc,
                "truncation": ["0"] * len(p5_ts),
            }
        )

        # --- P6 on T5f: per-Hz drag read as rad/s ---
        w6_mod = json.loads(json.dumps(inputs["worlds"][t5f_name]))
        w6_mod["rotor"]["drag"]["per"] = "rad_per_s"
        p6_sol = solve_arm35_world(f"{t5f_name}_P6", w6_mod, [step_s])
        for s in ("omega", "theta", "drag_heat", "external_work"):
            t_b, hv, pv, dist, tol, marg = _best_r_entry(
                h5["times_s"], h5["times_d"], s, step_s, h5, p6_sol["series_dec"][s]["value"]
            )
            plants.append(
                _plant_row(
                    plant="P6",
                    check="C5.1",
                    series=s,
                    cls="R",
                    world=t5f_name,
                    step_s=step_s,
                    time_s=t_b,
                    honest=hv,
                    planted=pv,
                    distance=dist,
                    expected_tolerance=tol,
                    margin=marg,
                    no_margin=False,
                )
            )
        planted_series["P6"] = {
            f"{t5f_name}|{step_s}": {
                s: {
                    "times_s": h5["times_s"],
                    "value": [fmt_dec(v) for v in p6_sol["series_dec"][s]["value"]],
                }
                for s in ("drag_heat", "external_work", "omega", "theta")
            }
        }

        # --- P17 on T5f: inside zero-torque residences, theta_p = theta + h * tau_high / gamma ---
        tau_high = max(sg["tau"] for sg in segs5)
        shift_17 = dec_f64(step_s) * tau_high / wc5.gamma
        affected_17: list[int] = []
        for sg in segs5:
            if sg["tau"] != 0:
                continue
            in_seg = [
                i for i, t_val in enumerate(h5["times_d"]) if sg["from_s"] <= t_val <= sg["to_s"]
            ]
            if len(in_seg) > 1:
                affected_17.extend(in_seg[1:])
        assert len(affected_17) >= 1
        first_i = affected_17[0]
        th_hon = h5["series_dec"]["theta"]["value"][first_i]
        plants.append(
            _plant_row(
                plant="P17",
                check="C5.2",
                series="theta",
                cls="E",
                world=t5f_name,
                step_s=step_s,
                time_s=h5["times_s"][first_i],
                honest=th_hon,
                planted=th_hon + shift_17,
                distance=shift_17,
                expected_tolerance=Decimal(0),
                margin=None,
                no_margin=True,
                expected_count=len(affected_17),
            )
        )

    return plants, plants_reported, planted_series


def solve_arm6_worlds_and_plants(
    inputs: dict[str, Any],
    w_names: tuple[str, str, str],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute Arm 6 register expectations, Check 6, and plants P18-P21."""
    reg_json: dict[str, Any] = {}
    reg_dec: dict[str, dict[str, Decimal]] = {}
    checks: list[dict[str, Any]] = []
    plants: list[dict[str, Any]] = []

    with localcontext() as ctx:
        ctx.prec = WORK_PREC
        for wn in w_names:
            w = inputs["worlds"][wn]
            r = compute_register_reference(w)
            reg_dec[wn] = r
            reg_json[wn] = {
                "mu_plus": fmt_dec(r["mu_plus"]),
                "mu_minus": fmt_dec(r["mu_minus"]),
                "affinity": fmt_dec(r["affinity"]),
                "forward": {
                    "mean": fmt_dec(r["fwd_mean"]),
                    "var": fmt_dec(r["fwd_var"]),
                    "mu4": fmt_dec(r["fwd_mu4"]),
                },
                "reverse": {
                    "mean": fmt_dec(r["rev_mean"]),
                    "var": fmt_dec(r["rev_var"]),
                    "mu4": fmt_dec(r["rev_mu4"]),
                },
                "net": {
                    "mean": fmt_dec(r["net_mean"]),
                    "var": fmt_dec(r["net_var"]),
                    "mu4": fmt_dec(r["net_mu4"]),
                },
                "ratio_se": fmt_dec(r["ratio_se"]),
            }
            # Check 6: kappa+/kappa- = exp(A - w) and cumulant identities.
            db_err = abs((r["kappa_plus"] / r["kappa_minus"]) / r["affinity"].exp() - Decimal(1))
            m_err = max(
                abs(r["fwd_mu4"] - (r["mu_plus"] + Decimal(3) * r["mu_plus"] ** 2)) / r["fwd_mu4"],
                abs(r["rev_mu4"] - (r["mu_minus"] + Decimal(3) * r["mu_minus"] ** 2))
                / r["rev_mu4"],
                abs(r["net_mu4"] - (r["net_var"] + Decimal(3) * r["net_var"] ** 2)) / r["net_mu4"],
            )
            c6_res = max(db_err, m_err)
            checks.append(
                {
                    "name": f"6 {wn}",
                    "residual": fmt_dec(c6_res),
                    "bound": "1e-45",
                    "passes": c6_res <= Decimal("1e-45"),
                }
            )

        wa, wb, wc_name = w_names
        ra = reg_dec[wa]
        end_a = float(inputs["worlds"][wa]["end_s"])
        M_int = int(ra["M"])
        p_nonzero_rev = Decimal(1) - (-ra["mu_minus"]).exp()
        exp_cnt_18 = max(1, int((Decimal(M_int) * p_nonzero_rev).to_integral_value()))
        # P18: holds from forward events alone.
        for s, sign in (
            ("supplied_drive_hi", Decimal(1)),
            ("supplied_drive_lo", Decimal(-1)),
            ("supplied_load_lo", Decimal(1)),
            ("supplied_load_hi", Decimal(-1)),
        ):
            hon = sign * (ra["mu_plus"] - ra["mu_minus"])
            pl = sign * ra["mu_plus"]
            plants.append(
                _plant_row(
                    plant="P18",
                    check="C6.1",
                    series=s,
                    cls="E",
                    world=wa,
                    step_s=None,
                    time_s=end_a,
                    honest=hon,
                    planted=pl,
                    distance=ra["mu_minus"],
                    expected_tolerance=Decimal(0),
                    margin=None,
                    no_margin=True,
                    expected_count=exp_cnt_18,
                )
            )
        # P19: final state = (start + n+) mod 3.
        mu_m_f = float(ra["mu_minus"])
        p_mod3_zero = (
            1.0 + 2.0 * math.exp(-1.5 * mu_m_f) * math.cos(0.5 * math.sqrt(3.0) * mu_m_f)
        ) / 3.0
        exp_cnt_19 = max(1, round(M_int * (1.0 - p_mod3_zero)))
        plants.append(
            _plant_row(
                plant="P19",
                check="C6.1",
                series="final",
                cls="E",
                world=wa,
                step_s=None,
                time_s=end_a,
                honest=Decimal(0),
                planted=Decimal(1),
                distance=Decimal(1),
                expected_tolerance=Decimal(0),
                margin=None,
                no_margin=True,
                expected_count=exp_cnt_19,
            )
        )
        # P20: load pair work omitted (reservoir_work = heat = A * nu) at (mu+, mu-).
        nu_exp = ra["mu_plus"] - ra["mu_minus"]
        hon_20 = ra["affinity"] * nu_exp
        pl_20 = ra["A"] * nu_exp
        dist_20 = abs(pl_20 - hon_20)
        tol_20 = compute_arm6_c62_bound(ra["mu_plus"], ra["mu_minus"], ra["A"], ra["w"], ra["k0"])
        for s in ("reservoir_work", "heat"):
            plants.append(
                _plant_row(
                    plant="P20",
                    check="C6.2",
                    series=s,
                    cls="R",
                    world=wa,
                    step_s=None,
                    time_s=end_a,
                    honest=hon_20,
                    planted=pl_20,
                    distance=dist_20,
                    expected_tolerance=tol_20,
                    margin=dist_20 / tol_20,
                    no_margin=False,
                )
            )
        # P21: cyclic cross-world scoring (wa -> wb, wb -> wc, wc -> wa).
        for src, dst in ((wa, wb), (wb, wc_name), (wc_name, wa)):
            r_src = reg_dec[src]
            r_dst = reg_dec[dst]
            z_abs = abs(r_src["affinity"] - r_dst["affinity"]) / r_dst["ratio_se"]
            plants.append(
                _plant_row(
                    plant="P21",
                    check="C6.3",
                    series="ratio",
                    cls="Z",
                    world=src,
                    step_s=None,
                    time_s=float(inputs["worlds"][src]["end_s"]),
                    honest=r_dst["affinity"],
                    planted=r_src["affinity"],
                    distance=z_abs,
                    expected_tolerance=Decimal(6),
                    margin=z_abs / Decimal(6),
                    no_margin=False,
                )
            )

    return reg_json, checks, plants


def _make_check_11(plants: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """SPEC.md §8 check 11: all margins >= 10, all E plants non-zero, P14 order <= 1.25."""
    with localcontext() as ctx:
        ctx.prec = WORK_PREC
        margins = [Decimal(row["margin"]) for row in plants if not row["no_margin"]]
        min_margin = min(margins)
        e_ok = all(
            Decimal(row["distance"]) > 0 and (row["expected_count"] or 0) >= 1
            for row in plants
            if row["no_margin"]
        )
        orders = [
            Decimal(row["planted_order"]) for row in plants if row["planted_order"] is not None
        ]
        max_order = max(orders) if orders else None
        res_ratio = Decimal(10) / min_margin
        if max_order is not None:
            res_ratio = max(res_ratio, max_order / Decimal("1.25"))
        passes = (
            e_ok
            and (min_margin >= Decimal(10))
            and (max_order is None or max_order <= Decimal("1.25"))
        )
        reported = [{"name": "11 min_margin", "value": fmt_dec(min_margin)}]
        if max_order is not None:
            reported.append({"name": "11 p14_max_order", "value": fmt_dec(max_order)})
        return (
            {
                "name": "11",
                "residual": fmt_dec(res_ratio),
                "bound": "1",
                "passes": passes,
            },
            reported,
        )


def _assemble_reference_file(
    *,
    arm: int,
    inputs_sha256: str,
    worlds_json: dict[str, Any],
    cases_json: dict[str, Any],
    register_json: dict[str, Any],
    plants: list[dict[str, Any]],
    plants_reported: list[dict[str, Any]],
    planted_series: dict[str, Any],
    checks: list[dict[str, Any]],
    reported: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "kind": "rotary-load reference, version 2",
        "arm": arm,
        "inputs_sha256": inputs_sha256,
        "constants": CONSTANTS_BLOCK,
        "worlds": worlds_json,
        "cases": cases_json,
        "register": register_json,
        "plants": plants,
        "plants_reported": plants_reported,
        "planted_series": planted_series,
        "checks": checks,
        "reported": reported,
        "provenance": {
            "revision": CRITERIA_TAG_REVISION,
            "sha256_of_this_file_excluded": True,
        },
    }


def generate_registered(worlds_path: Path, out_dir: Path) -> None:
    """Generate reference_arm3.json through reference_arm6.json from worlds.json."""
    raw = worlds_path.read_bytes()
    inputs_sha = sha256_bytes(raw)
    inputs = json.loads(raw.decode("utf-8"))
    arm_map = _world_arm_map(inputs)

    # --- Arm 3 ---
    arm3_names = sorted(w for w, a in arm_map.items() if a == 3)
    solved3: dict[str, dict[str, Any]] = {}
    worlds3: dict[str, Any] = {}
    cases3: dict[str, Any] = {}
    checks3: list[dict[str, Any]] = []
    reported3: list[dict[str, Any]] = []
    for wn in arm3_names:
        res = solve_arm35_world(wn, inputs["worlds"][wn], _world_judged_steps(inputs, wn))
        solved3[wn] = res
        worlds3[wn] = res["world_json"]
        cases3[wn] = res["case_json"]
        checks3.extend(res["checks"])
        reported3.extend(res["reported"])
    plants3, pr3, ps3 = compute_arm3_plants(
        inputs,
        solved3,
        p1_world="L2-0",
        p1_step=0.00390625,
        p2_world="Z-h",
        p2_step=0.0625,
        p3_world="S",
        p3_step=0.0625,
        p4_world="L2-h",
        p4_step=0.00390625,
        p6_world="H",
        p6_step=0.0625,
        p8_world="L3-1",
        p8_step=0.00390625,
        p9_world="L2-0",
        p9_step=0.00390625,
        p10_world="L1-0",
        p10_step=0.00390625,
        p22_world="SR-h",
        p22_step=0.00390625,
    )
    checks3.append(_check_schedules_grid(inputs, arm3_names, arm_map))
    c11_3, rep11_3 = _make_check_11(plants3)
    checks3.append(c11_3)
    reported3.extend(rep11_3)
    ref3 = _assemble_reference_file(
        arm=3,
        inputs_sha256=inputs_sha,
        worlds_json=worlds3,
        cases_json=cases3,
        register_json={},
        plants=plants3,
        plants_reported=pr3,
        planted_series=ps3,
        checks=checks3,
        reported=reported3,
    )
    (out_dir / "reference_arm3.json").write_text(dump_canonical_json(ref3), encoding="utf-8")

    # --- Arm 4 ---
    arm4_names = sorted(w for w, a in arm_map.items() if a == 4)
    retry_h4 = float(inputs["retry"]["arm4_step_s"])
    solved4: dict[str, dict[str, Any]] = {}
    worlds4: dict[str, Any] = {}
    cases4: dict[str, Any] = {}
    checks4: list[dict[str, Any]] = []
    reported4: list[dict[str, Any]] = []
    for wn in arm4_names:
        res = solve_arm4_world(wn, inputs["worlds"][wn], _world_judged_steps(inputs, wn), retry_h4)
        solved4[wn] = res
        worlds4[wn] = res["world_json"]
        cases4[wn] = res["case_json"]
        checks4.extend(res["checks"])
        reported4.extend(res["reported"])
    plants4, pr4, ps4 = compute_arm4_plants(
        inputs,
        solved4,
        w4a_name="W4a",
        judged_steps=_world_judged_steps(inputs, "W4a"),
    )
    checks4.append(_check_schedules_grid(inputs, arm4_names, arm_map))
    c11_4, rep11_4 = _make_check_11(plants4)
    checks4.append(c11_4)
    reported4.extend(rep11_4)
    ref4 = _assemble_reference_file(
        arm=4,
        inputs_sha256=inputs_sha,
        worlds_json=worlds4,
        cases_json=cases4,
        register_json={},
        plants=plants4,
        plants_reported=pr4,
        planted_series=ps4,
        checks=checks4,
        reported=reported4,
    )
    (out_dir / "reference_arm4.json").write_text(dump_canonical_json(ref4), encoding="utf-8")

    # --- Arm 5 ---
    arm5_names = sorted(w for w, a in arm_map.items() if a == 5)
    solved5: dict[str, dict[str, Any]] = {}
    worlds5: dict[str, Any] = {}
    cases5: dict[str, Any] = {}
    checks5: list[dict[str, Any]] = []
    reported5: list[dict[str, Any]] = []
    for wn in arm5_names:
        res = solve_arm35_world(wn, inputs["worlds"][wn], _world_judged_steps(inputs, wn))
        solved5[wn] = res
        worlds5[wn] = res["world_json"]
        cases5[wn] = res["case_json"]
        checks5.extend(res["checks"])
        reported5.extend(res["reported"])
    plants5, pr5, ps5 = compute_arm5_plants(
        inputs, solved5, t5c_name="T5c", t5f_name="T5f", step_s=0.00390625
    )
    checks5.append(_check_schedules_grid(inputs, arm5_names, arm_map))
    c11_5, rep11_5 = _make_check_11(plants5)
    checks5.append(c11_5)
    reported5.extend(rep11_5)
    ref5 = _assemble_reference_file(
        arm=5,
        inputs_sha256=inputs_sha,
        worlds_json=worlds5,
        cases_json=cases5,
        register_json={},
        plants=plants5,
        plants_reported=pr5,
        planted_series=ps5,
        checks=checks5,
        reported=reported5,
    )
    (out_dir / "reference_arm5.json").write_text(dump_canonical_json(ref5), encoding="utf-8")

    # --- Arm 6 ---
    arm6_names = ("G6a", "G6b", "G6c")
    reg6, checks6, plants6 = solve_arm6_worlds_and_plants(inputs, arm6_names)
    checks6.append(_check_schedules_grid(inputs, list(arm6_names), arm_map))
    c11_6, rep11_6 = _make_check_11(plants6)
    checks6.append(c11_6)
    ref6 = _assemble_reference_file(
        arm=6,
        inputs_sha256=inputs_sha,
        worlds_json={},
        cases_json={},
        register_json=reg6,
        plants=plants6,
        plants_reported=[],
        planted_series={},
        checks=checks6,
        reported=rep11_6,
    )
    (out_dir / "reference_arm6.json").write_text(dump_canonical_json(ref6), encoding="utf-8")


def generate_invented(out_dir: Path) -> None:
    """Generate inputs_invented.json and reference_invented.json (arm 0)."""
    inputs = build_invented_inputs()
    inv_text = json.dumps(inputs, sort_keys=True, indent=1, allow_nan=False) + "\n"
    inv_path = out_dir / "inputs_invented.json"
    inv_path.write_text(inv_text, encoding="utf-8")
    inputs_sha = sha256_bytes(inv_text.encode("utf-8"))
    arm_map = _world_arm_map(inputs)

    worlds_all: dict[str, Any] = {}
    cases_all: dict[str, Any] = {}
    checks_all: list[dict[str, Any]] = []
    reported_all: list[dict[str, Any]] = []
    plants_all: list[dict[str, Any]] = []
    pr_all: list[dict[str, Any]] = []
    ps_all: dict[str, Any] = {}

    # Arm 3 invented worlds.
    arm3_names = sorted(w for w, a in arm_map.items() if a == 3)
    solved3: dict[str, dict[str, Any]] = {}
    for wn in arm3_names:
        res = solve_arm35_world(wn, inputs["worlds"][wn], _world_judged_steps(inputs, wn))
        solved3[wn] = res
        worlds_all[wn] = res["world_json"]
        cases_all[wn] = res["case_json"]
        checks_all.extend(res["checks"])
        reported_all.extend(res["reported"])
    p3, pr3, ps3 = compute_arm3_plants(
        inputs,
        solved3,
        p1_world="inv-L0",
        p1_step=0.0078125,
        p2_world="inv-Z",
        p2_step=0.03125,
        p3_world="inv-S",
        p3_step=0.03125,
        p4_world="inv-Lh",
        p4_step=0.0078125,
        p6_world="inv-H",
        p6_step=0.03125,
        p8_world="inv-L1",
        p8_step=0.0078125,
        p9_world="inv-L0",
        p9_step=0.0078125,
        p10_world="inv-L0",
        p10_step=0.0078125,
        p22_world="inv-SR",
        p22_step=0.0078125,
    )
    plants_all.extend(p3)
    pr_all.extend(pr3)
    for k, v in ps3.items():
        ps_all.setdefault(k, {}).update(v)

    # Arm 4 invented worlds.
    arm4_names = sorted(w for w, a in arm_map.items() if a == 4)
    retry_h4 = float(inputs["retry"]["arm4_step_s"])
    solved4: dict[str, dict[str, Any]] = {}
    for wn in arm4_names:
        res = solve_arm4_world(wn, inputs["worlds"][wn], _world_judged_steps(inputs, wn), retry_h4)
        solved4[wn] = res
        worlds_all[wn] = res["world_json"]
        cases_all[wn] = res["case_json"]
        checks_all.extend(res["checks"])
        reported_all.extend(res["reported"])
    p4, pr4, ps4 = compute_arm4_plants(
        inputs,
        solved4,
        w4a_name="inv-W4a",
        judged_steps=_world_judged_steps(inputs, "inv-W4a"),
    )
    plants_all.extend(p4)
    pr_all.extend(pr4)
    for k, v in ps4.items():
        ps_all.setdefault(k, {}).update(v)

    # Arm 5 invented worlds.
    arm5_names = sorted(w for w, a in arm_map.items() if a == 5)
    solved5: dict[str, dict[str, Any]] = {}
    for wn in arm5_names:
        res = solve_arm35_world(wn, inputs["worlds"][wn], _world_judged_steps(inputs, wn))
        solved5[wn] = res
        worlds_all[wn] = res["world_json"]
        cases_all[wn] = res["case_json"]
        checks_all.extend(res["checks"])
        reported_all.extend(res["reported"])
    p5, pr5, ps5 = compute_arm5_plants(
        inputs, solved5, t5c_name="inv-T5c", t5f_name="inv-T5f", step_s=0.0078125
    )
    plants_all.extend(p5)
    pr_all.extend(pr5)
    for k, v in ps5.items():
        ps_all.setdefault(k, {}).update(v)

    # Arm 6 invented worlds.
    arm6_names = ("inv-G6a", "inv-G6b", "inv-G6c")
    reg6, checks6, plants6 = solve_arm6_worlds_and_plants(inputs, arm6_names)
    checks_all.extend(checks6)
    plants_all.extend(plants6)

    checks_all.append(_check_schedules_grid(inputs, sorted(arm_map), arm_map))
    c11, rep11 = _make_check_11(plants_all)
    checks_all.append(c11)
    reported_all.extend(rep11)

    ref_inv = _assemble_reference_file(
        arm=0,
        inputs_sha256=inputs_sha,
        worlds_json=worlds_all,
        cases_json=cases_all,
        register_json=reg6,
        plants=plants_all,
        plants_reported=pr_all,
        planted_series=ps_all,
        checks=checks_all,
        reported=reported_all,
    )
    (out_dir / "reference_invented.json").write_text(dump_canonical_json(ref_inv), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate rotary-load-v2 reference JSONs.")
    default_ref_dir = Path(__file__).resolve().parent
    default_worlds = default_ref_dir.parent / "spec" / "worlds.json"
    parser.add_argument("--worlds", type=Path, default=default_worlds)
    parser.add_argument("--out-dir", type=Path, default=default_ref_dir)
    parser.add_argument("--only", choices=("all", "registered", "invented"), default="all")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.only in ("all", "registered"):
        generate_registered(args.worlds, args.out_dir)
    if args.only in ("all", "invented"):
        generate_invented(args.out_dir)


if __name__ == "__main__":
    main()
