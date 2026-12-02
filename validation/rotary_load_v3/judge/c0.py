"""Strict >= 80-digit Decimal C0 reference verification for ``rotary-load-v3`` (CRITERIA.md §4)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any

from .math_v3 import (
    CALC_PREC,
    CEILING_CONSTANTS,
    E_CHARGE,
    FARADAY,
    K_B,
    N_A,
    N_F,
    compute_arm4_state_root,
    compute_e_j,
    compute_held_drive_segment_root,
    compute_rate_error_coeffs,
    dec_from_float,
    dec_from_str,
    expected_series_for_world,
    held_drive_segment_rates,
    merged_schedule_segments,
    segment_for_time,
    segment_overlap,
    structural_class,
    ulp_sig,
    world_gamma_rad,
    world_kbt_pnnm,
    world_theta_step,
)
from .schema import (
    REFERENCE_KIND_V3,
    is_finite_real,
    is_strict_bool,
    is_strict_int,
    sha256_file,
    strict_load_json,
)

# Strict 80-digit C0 working precision (>= 80 digits per CRITERIA.md §1, §4, §5.3 T21).
C0_PREC = max(CALC_PREC, 80)

REQUIRED_REF_TOP_KEYS = frozenset(
    {
        "kind",
        "arm",
        "inputs_sha256",
        "constants",
        "worlds",
        "cases",
        "register",
        "plants",
        "plants_reported",
        "planted_series",
        "checks",
        "reported",
        "provenance",
    }
)

VALID_CLASSES = frozenset({"E", "R", "S", "Z"})

RATE_ERROR_SERIES = (
    "theta",
    "omega",
    "drag_heat",
    "external_work",
    "population_work",
    "kinetic_heat",
    "forward",
    "reverse",
)

RATE_ERROR_COEFF_KEYS = frozenset({"alpha", "beta_plus", "beta_minus", "beta_net", "beta_const"})

REQUIRED_PLANT_ROW_KEYS = frozenset(
    {
        "plant",
        "check",
        "series",
        "class",
        "world",
        "step_s",
        "time_s",
        "honest",
        "planted",
        "distance",
        "expected_tolerance",
        "margin",
        "no_margin",
        "expected_count",
        "planted_order",
    }
)

# Registered v3 plant places by arm (CRITERIA.md §5.2).
REGISTERED_PLANT_PLACES_BY_ARM: dict[int, set[tuple[str, str]]] = {
    3: {
        ("P1", "L2-0"),
        ("P2", "Z-h"),
        ("P3", "S"),
        ("P4", "L2-h"),
        ("P6", "H"),
        ("P8", "L3-1"),
        ("P9", "L2-0"),
        ("P10", "L1-0"),
        ("P22", "SR-h"),
    },
    4: {
        ("P7", "W4a"),
        ("P11", "W4a"),
        ("P12", "W4a"),
        ("P13", "W4a"),
        ("P14", "W4a"),
        ("P15", "W4a"),
        ("P16", "W4a"),
    },
    5: {
        ("P4", "T5c"),
        ("P5", "T5f"),
        ("P6", "T5f"),
        ("P17", "T5f"),
    },
    6: {
        ("P18", "G6a"),
        ("P19", "G6a"),
        ("P20", "G6a"),
        ("P21", "G6a"),
        ("P21", "G6b"),
        ("P21", "G6c"),
    },
}

ALL_PLANT_IDS = frozenset({f"P{i}" for i in range(1, 23)})

COEFF_RTOL = Decimal("1e-30")
ACC_CLOSED_RTOL = Decimal("1e-38")
ACC_ARM4_S_RTOL = Decimal("1e-30")


@dataclass
class C0Result:
    """Outcome of C0 verification for a single reference JSON file."""

    path: str
    arm: int | None
    accepted: bool
    refusal_reasons: list[str] = field(default_factory=list)
    data: dict[str, Any] | None = None


def _parse_dec_safe(val: Any, label: str, reasons: list[str]) -> Decimal | None:
    if not isinstance(val, str):
        reasons.append(f"{label}: expected decimal string, got {type(val).__name__}")
        return None
    try:
        return dec_from_str(val)
    except (InvalidOperation, ValueError) as exc:
        reasons.append(f"{label}: invalid decimal string {val!r} ({exc})")
        return None


def _infer_world_arms(inputs_data: dict[str, Any]) -> dict[str, int]:
    """Map every world name in inputs to its arm number (3, 4, 5, or 6)."""
    world_arm: dict[str, int] = {}
    for run in inputs_data.get("runs", []):
        w = run.get("world")
        a = run.get("arm")
        if isinstance(w, str) and is_strict_int(a):
            world_arm.setdefault(w, a)
    for w, blk in inputs_data.get("worlds", {}).items():
        if w not in world_arm:
            if "register" in blk:
                world_arm[w] = 6
            elif blk.get("ion") is not None and not blk["ion"].get("held", True):
                world_arm[w] = 4
            elif len(blk.get("torque_pN_nm", [])) > 1:
                world_arm[w] = 5
            else:
                world_arm[w] = 3
    return world_arm


def _is_stall_world(
    world_name: str, world_block: dict[str, Any], case_entry: dict[str, Any] | None
) -> bool:
    """Identify stall world(s) for SPEC.md §8 check 7."""
    if world_name == "S":
        return True
    if (
        case_entry
        and isinstance(case_entry.get("segments"), list)
        and len(case_entry["segments"]) == 1
    ):
        x_str = case_entry["segments"][0].get("X")
        if isinstance(x_str, str):
            try:
                if abs(dec_from_str(x_str)) <= Decimal("1e-14"):
                    return True
            except (InvalidOperation, ValueError):
                pass
    return False


def _check_constants(ref_consts: Any, reasons: list[str]) -> None:
    expected = {
        "N_A": N_A,
        "k_B": K_B,
        "e": E_CHARGE,
        "n_f": N_F,
    }
    if not isinstance(ref_consts, dict):
        reasons.append("constants must be an object")
        return
    for k, exp_val in expected.items():
        if k not in ref_consts:
            reasons.append(f"constants missing key {k!r}")
            continue
        got = _parse_dec_safe(ref_consts[k], f"constants.{k}", reasons)
        if got is not None and got != exp_val:
            reasons.append(f"constants.{k}={ref_consts[k]!r} != {exp_val}")


def _check_held_drive_world(
    wname: str,
    w_arm: int,
    wblk: dict[str, Any],
    wref: dict[str, Any],
    wcase: Any,
    reasons: list[str],
) -> None:
    """Strict 80-digit C0 verification for Arms 3 and 5 worlds."""
    times = wref.get("times_s")
    if not isinstance(times, list):
        reasons.append(f"worlds.{wname}.times_s must be a list")
        return
    exp_times = wblk.get("outputs_s", [])
    if len(times) != len(exp_times) or any(
        Fraction(str(a)) != Fraction(str(b)) for a, b in zip(times, exp_times, strict=True)
    ):
        reasons.append(f"worlds.{wname}.times_s departs from inputs outputs_s")
        return

    series_map = wref.get("series")
    if not isinstance(series_map, dict):
        reasons.append(f"worlds.{wname}.series must be an object")
        return

    req_series = expected_series_for_world(wblk, w_arm)
    for sname in req_series:
        if sname not in series_map:
            reasons.append(f"worlds.{wname}.series missing required series {sname!r}")

    if not isinstance(wcase, dict):
        reasons.append(f"cases.{wname} missing or not an object")
        return
    if (
        wcase.get("max") is not None
        or wcase.get("max_state") is not None
        or wcase.get("start") is not None
    ):
        reasons.append(f"cases.{wname} must have max/max_state/start=null for arm {w_arm}")

    segs = merged_schedule_segments(wblk["torque_pN_nm"], wblk["lock"], wblk["end_s"])
    case_segs = wcase.get("segments")
    if not isinstance(case_segs, list) or len(case_segs) != len(segs):
        reasons.append(f"cases.{wname}.segments count mismatch (expected {len(segs)})")
        return

    turned = bool(wblk["rotor"]["turned"])
    seg_roots_list: list[dict[str, Decimal]] = []
    seg_rates_list: list[dict[str, Decimal]] = []

    with localcontext() as ctx:
        ctx.prec = C0_PREC
        for seg, cseg in zip(segs, case_segs, strict=True):
            idx = seg["index"]
            if not isinstance(cseg, dict):
                reasons.append(f"cases.{wname}.segments[{idx}] must be an object")
                return
            if (
                not is_finite_real(cseg.get("from_s"))
                or not is_finite_real(cseg.get("to_s"))
                or Fraction(str(cseg["from_s"])) != seg["from_frac"]
                or Fraction(str(cseg["to_s"])) != seg["to_frac"]
            ):
                reasons.append(f"cases.{wname}.segments[{idx}] time bounds mismatch")
                return

            om_dec = _parse_dec_safe(
                cseg.get("omega"), f"cases.{wname}.segments[{idx}].omega", reasons
            )
            if om_dec is None:
                return

            # Independent >= 80-digit segment root recomputation from inputs alone.
            exact_root = compute_held_drive_segment_root(wblk, seg["torque"])
            seg_roots_list.append(exact_root)

            exp_om = exact_root["omega"]
            exp_om_mag = exact_root["omega_mag"]
            if exp_om_mag == 0:
                if om_dec != 0:
                    reasons.append(f"cases.{wname}.segments[{idx}].omega must be 0")
            elif abs(om_dec - exp_om) > COEFF_RTOL * exp_om_mag:
                reasons.append(
                    f"cases.{wname}.segments[{idx}].omega departs beyond 1e-30 of exact root"
                )

            if turned:
                needed = ("j_star", "j_free", "j_plus", "j_minus", "f_prime", "e_bar", "w", "X")
                parsed_root: dict[str, Decimal] = {}
                ok_root = True
                for rk in needed:
                    dv = _parse_dec_safe(
                        cseg.get(rk), f"cases.{wname}.segments[{idx}].{rk}", reasons
                    )
                    if dv is None:
                        ok_root = False
                    else:
                        parsed_root[rk] = dv
                if not ok_root:
                    return

                # Verify every published root field against independent 80+ digit solution.
                root_checks = (
                    ("j_star", exact_root["j_star"], exact_root["j_star_mag"]),
                    ("j_free", exact_root["j_free"], exact_root["j_free_mag"]),
                    ("j_plus", exact_root["j_plus"], exact_root["j_plus"]),
                    ("j_minus", exact_root["j_minus"], exact_root["j_minus"]),
                    ("f_prime", exact_root["f_prime"], exact_root["f_prime"]),
                    ("w", exact_root["w"], exact_root["w_mag"]),
                    ("X", exact_root["X"], exact_root["X_mag"]),
                )
                for rk, exp_v, mag_v in root_checks:
                    pub_v = parsed_root[rk]
                    if mag_v == 0:
                        if pub_v != 0:
                            reasons.append(f"cases.{wname}.segments[{idx}].{rk} must be 0")
                    elif abs(pub_v - exp_v) > COEFF_RTOL * mag_v:
                        reasons.append(
                            f"cases.{wname}.segments[{idx}].{rk} departs beyond 1e-30 of exact root"
                        )

                # Verify e_bar against ceiling constants (using full 90-digit U_DEC & 2^-52).
                exp_e_bar = compute_e_j(
                    abs(exact_root["j_free"]) * exact_root["f_prime"],
                    abs(exact_root["j_star"]),
                    exact_root["j_plus"],
                    exact_root["j_minus"],
                    CEILING_CONSTANTS,
                )
                e_bar_pub = parsed_root["e_bar"]
                if exp_e_bar == 0:
                    if e_bar_pub != 0:
                        reasons.append(f"cases.{wname}.segments[{idx}].e_bar != 0")
                elif abs(e_bar_pub - exp_e_bar) > COEFF_RTOL * exp_e_bar:
                    reasons.append(f"cases.{wname}.segments[{idx}].e_bar departs from ceiling e_j")

                # Verify all 5 rate_error coefficients for every series in CRITERIA.md §1.
                re_map = cseg.get("rate_error")
                if not isinstance(re_map, dict):
                    reasons.append(f"cases.{wname}.segments[{idx}].rate_error missing")
                    return
                calc_coeffs = compute_rate_error_coeffs(wblk, seg["torque"], exact_root)
                for sname in RATE_ERROR_SERIES:
                    pub_s = re_map.get(sname)
                    if not isinstance(pub_s, dict):
                        reasons.append(f"cases.{wname}.segments[{idx}].rate_error.{sname} missing")
                        continue
                    missing_ck = RATE_ERROR_COEFF_KEYS - set(pub_s.keys())
                    if missing_ck:
                        reasons.append(
                            f"cases.{wname}.segments[{idx}].rate_error.{sname} "
                            f"missing keys {sorted(missing_ck)}"
                        )
                        continue
                    for ck in sorted(RATE_ERROR_COEFF_KEYS):
                        pub_val = _parse_dec_safe(
                            pub_s[ck],
                            f"cases.{wname}.segments[{idx}].rate_error.{sname}.{ck}",
                            reasons,
                        )
                        if pub_val is None:
                            continue
                        exp_val, term_mag = calc_coeffs[sname][ck]
                        if term_mag == 0:
                            if pub_val != 0:
                                reasons.append(
                                    f"cases.{wname}.segments[{idx}].rate_error.{sname}.{ck}="
                                    f"{pub_val} must be 0"
                                )
                        else:
                            if abs(pub_val - exp_val) > COEFF_RTOL * term_mag:
                                reasons.append(
                                    f"cases.{wname}.segments[{idx}].rate_error.{sname}.{ck} "
                                    f"departs beyond 1e-30 of term magnitude"
                                )

            seg_rates_list.append(held_drive_segment_rates(wblk, seg["torque"], exact_root))

        # Check every published series entry: class, E/non-E scale, accuracy, value, scale.
        for sname, sblk in series_map.items():
            if not isinstance(sblk, dict):
                reasons.append(f"worlds.{wname}.series.{sname} must be an object")
                continue
            for arr_k in ("class", "value", "accuracy", "scale"):
                if not isinstance(sblk.get(arr_k), list) or len(sblk[arr_k]) != len(times):
                    reasons.append(f"worlds.{wname}.series.{sname}.{arr_k} missing or wrong length")
                    break
            else:
                for i, t_val in enumerate(times):
                    cls = sblk["class"][i]
                    if cls not in VALID_CLASSES:
                        reasons.append(f"worlds.{wname}.series.{sname}[{i}] invalid class {cls!r}")
                        continue
                    if sname in req_series:
                        exp_cls = structural_class(wblk, w_arm, sname, t_val, segments=segs)
                        if cls != exp_cls:
                            reasons.append(
                                f"worlds.{wname}.series.{sname}[{i}] class {cls!r} != {exp_cls!r}"
                            )
                    val_d = _parse_dec_safe(
                        sblk["value"][i], f"worlds.{wname}.{sname}.value[{i}]", reasons
                    )
                    acc_d = _parse_dec_safe(
                        sblk["accuracy"][i], f"worlds.{wname}.{sname}.accuracy[{i}]", reasons
                    )
                    sc_d = _parse_dec_safe(
                        sblk["scale"][i], f"worlds.{wname}.{sname}.scale[{i}]", reasons
                    )
                    if val_d is None or acc_d is None or sc_d is None:
                        continue

                    if cls == "E":
                        if val_d != 0 or acc_d != 0 or sc_d != 0:
                            reasons.append(
                                f"worlds.{wname}.{sname}[{i}] class E must have "
                                "value/accuracy/scale == 0"
                            )
                        continue

                    if sc_d <= 0:
                        reasons.append(
                            f"worlds.{wname}.{sname}[{i}] non-E entry has non-positive scale {sc_d}"
                        )
                        continue

                    if acc_d < 0 or acc_d > ACC_CLOSED_RTOL * sc_d:
                        reasons.append(
                            f"worlds.{wname}.{sname}[{i}] accuracy {acc_d} exceeds 1e-38 * scale"
                        )

                    if sname == "cycle_one_way_gap_relative":
                        if val_d != 0 or acc_d != 0 or sc_d != Decimal(1):
                            reasons.append(
                                f"worlds.{wname}.{sname}[{i}] at t>0 must have "
                                "value=0, accuracy=0, scale=1"
                            )
                        continue

                    if sname == "omega":
                        seg = segment_for_time(segs, t_val)
                        exp_v = seg_rates_list[seg["index"]]["omega"]
                        exp_sc = abs(exp_v)
                        tol_v = acc_d + COEFF_RTOL * exp_sc
                        if abs(val_d - exp_v) > tol_v:
                            reasons.append(
                                f"worlds.{wname}.omega[{i}] value departs beyond 1e-30 of exact"
                            )
                        if abs(sc_d - exp_sc) > tol_v:
                            reasons.append(
                                f"worlds.{wname}.omega[{i}] scale {sc_d} "
                                f"departs from |omega*|={exp_sc}"
                            )
                    elif sname in req_series:
                        exp_v = Decimal(0)
                        exp_sc = Decimal(0)
                        for seg, rates in zip(segs, seg_rates_list, strict=True):
                            dt_k = segment_overlap(seg, t_val)
                            if dt_k > 0:
                                exp_v += rates[sname] * dt_k
                                exp_sc += abs(rates[sname]) * dt_k
                        tol_v = acc_d + COEFF_RTOL * exp_sc
                        if abs(val_d - exp_v) > tol_v:
                            reasons.append(
                                f"worlds.{wname}.{sname}[{i}] value departs beyond 1e-30 of scale"
                            )
                        if abs(sc_d - exp_sc) > tol_v:
                            reasons.append(
                                f"worlds.{wname}.{sname}[{i}] scale {sc_d} departs from TV={exp_sc}"
                            )


def _check_arm4_world(
    wname: str,
    wblk: dict[str, Any],
    wref: dict[str, Any],
    wcase: Any,
    reasons: list[str],
) -> None:
    """Strict 80-digit C0 verification for Arm 4 worlds."""
    times = wref.get("times_s")
    if not isinstance(times, list):
        reasons.append(f"worlds.{wname}.times_s must be a list")
        return
    exp_times = wblk.get("outputs_s", [])
    if len(times) != len(exp_times) or any(
        Fraction(str(a)) != Fraction(str(b)) for a, b in zip(times, exp_times, strict=True)
    ):
        reasons.append(f"worlds.{wname}.times_s departs from inputs outputs_s")
        return

    series_map = wref.get("series")
    if not isinstance(series_map, dict):
        reasons.append(f"worlds.{wname}.series must be an object")
        return

    req_series = expected_series_for_world(wblk, 4)
    for sname in req_series:
        if sname not in series_map:
            reasons.append(f"worlds.{wname}.series missing required series {sname!r}")

    if not isinstance(wcase, dict):
        reasons.append(f"cases.{wname} missing or not an object")
        return
    if wcase.get("segments") is not None:
        reasons.append(f"cases.{wname}.segments must be null for arm 4")

    segs = merged_schedule_segments(wblk["torque_pN_nm"], wblk["lock"], wblk["end_s"])
    time_to_idx: dict[Fraction, int] = {Fraction(str(t)): i for i, t in enumerate(times)}
    for seg in segs:
        if seg["from_frac"] not in time_to_idx or seg["to_frac"] not in time_to_idx:
            reasons.append(f"worlds.{wname}: segment knot not in times_s")
            return

    # Parse all required series arrays first so cross-series scale & max checks have values/accs.
    parsed_vals: dict[str, list[Decimal]] = {}
    parsed_accs: dict[str, list[Decimal]] = {}
    parsed_scales: dict[str, list[Decimal]] = {}
    parsed_classes: dict[str, list[str]] = {}

    with localcontext() as ctx:
        ctx.prec = C0_PREC
        for sname, sblk in series_map.items():
            if not isinstance(sblk, dict):
                reasons.append(f"worlds.{wname}.series.{sname} must be an object")
                continue
            if any(
                not isinstance(sblk.get(k), list) or len(sblk[k]) != len(times)
                for k in ("class", "value", "accuracy", "scale")
            ):
                reasons.append(f"worlds.{wname}.series.{sname} parallel list length mismatch")
                continue

            vals_s: list[Decimal] = []
            accs_s: list[Decimal] = []
            scs_s: list[Decimal] = []
            cls_s: list[str] = []
            ok_s = True
            for i, t_val in enumerate(times):
                cls = sblk["class"][i]
                if cls not in VALID_CLASSES:
                    reasons.append(f"worlds.{wname}.{sname}[{i}] invalid class {cls!r}")
                    ok_s = False
                    continue
                if sname in req_series:
                    exp_cls = structural_class(wblk, 4, sname, t_val, segments=segs)
                    if cls != exp_cls:
                        reasons.append(f"worlds.{wname}.{sname}[{i}] class {cls!r} != {exp_cls!r}")
                vd = _parse_dec_safe(
                    sblk["value"][i], f"worlds.{wname}.{sname}.value[{i}]", reasons
                )
                ad = _parse_dec_safe(
                    sblk["accuracy"][i], f"worlds.{wname}.{sname}.accuracy[{i}]", reasons
                )
                sd = _parse_dec_safe(
                    sblk["scale"][i], f"worlds.{wname}.{sname}.scale[{i}]", reasons
                )
                if vd is None or ad is None or sd is None:
                    ok_s = False
                    continue
                vals_s.append(vd)
                accs_s.append(ad)
                scs_s.append(sd)
                cls_s.append(cls)

                if cls == "E":
                    if vd != 0 or ad != 0 or sd != 0:
                        reasons.append(
                            f"worlds.{wname}.{sname}[{i}] class E must have "
                            "value/accuracy/scale == 0"
                        )
                    continue
                if sd <= 0:
                    reasons.append(f"worlds.{wname}.{sname}[{i}] non-E has non-positive scale {sd}")
                    continue
                acc_rtol = ACC_CLOSED_RTOL if cls == "R" else ACC_ARM4_S_RTOL
                if ad < 0 or ad > acc_rtol * sd:
                    reasons.append(
                        f"worlds.{wname}.{sname}[{i}] accuracy {ad} exceeds {acc_rtol} * scale"
                    )
                if sname == "cycle_one_way_gap_relative" and (
                    vd != 0 or ad != 0 or sd != Decimal(1)
                ):
                    reasons.append(
                        f"worlds.{wname}.{sname}[{i}] at t>0 must have value=0, accuracy=0, scale=1"
                    )

            if ok_s:
                parsed_vals[sname] = vals_s
                parsed_accs[sname] = accs_s
                parsed_scales[sname] = scs_s
                parsed_classes[sname] = cls_s

    if any(req not in parsed_vals for req in req_series):
        return

    def tv_and_acc(sname: str, idx: int) -> tuple[Decimal, Decimal]:
        with localcontext() as ctx:
            ctx.prec = C0_PREC
            t_frac = Fraction(str(times[idx]))
            knots = [seg["from_frac"] for seg in segs if seg["from_frac"] < t_frac]
            knots.append(t_frac)
            tv = Decimal(0)
            acc_sum = Decimal(0)
            vals_l = parsed_vals[sname]
            accs_l = parsed_accs[sname]
            for k0, k1 in zip(knots[:-1], knots[1:], strict=False):
                i0 = time_to_idx[k0]
                i1 = time_to_idx[k1]
                tv += abs(vals_l[i1] - vals_l[i0])
                acc_sum += accs_l[i0] + accs_l[i1]
            return tv, acc_sum

    with localcontext() as ctx:
        ctx.prec = C0_PREC
        v0_dec = dec_from_float(wblk["membrane"]["start_voltage_mV"])
        v0_abs = abs(v0_dec)
        c_cap = dec_from_float(wblk["membrane"]["capacitance_pF"])
        z_dec = dec_from_float(wblk["ion"]["valence"])
        theta_step = world_theta_step(int(wblk["population"]["steps_per_turn"]))
        nr = Decimal(int(wblk["rotor"]["count"]))
        gamma = world_gamma_rad(wblk["rotor"]["drag"])
        kbt = world_kbt_pnnm(wblk["temperature_K"])
        turn_factor = theta_step * (N_F / nr)
        volt_factor = abs(z_dec) * FARADAY / c_cap

        # Verify Arm 4 v3 scales at every non-E output.
        for sname in req_series:
            if sname == "cycle_one_way_gap_relative":
                continue
            for i, t_val in enumerate(times):
                cls = parsed_classes[sname][i]
                if cls == "E":
                    continue
                sc_pub = parsed_scales[sname][i]
                vd = parsed_vals[sname][i]
                ad = parsed_accs[sname][i]
                tf = Fraction(str(t_val))
                if tf == 0 or sname == "omega":
                    exp_sc = abs(vd)
                    tol_sc = ad + ulp_sig(exp_sc, 40) * Decimal(10)
                elif sname == "V_PN":
                    tv, tv_acc = tv_and_acc("V_PN", i)
                    exp_sc = max(v0_abs, tv)
                    tol_sc = max(parsed_accs["V_PN"][0], tv_acc) + COEFF_RTOL * exp_sc
                elif sname in ("n_P", "n_N"):
                    max_mag = max(abs(parsed_vals[sname][j]) for j in range(i + 1))
                    max_mag_acc = max(parsed_accs[sname][j] for j in range(i + 1))
                    s_m_t, s_m_acc = tv_and_acc("n_P", i)
                    exp_sc = max(max_mag, s_m_t)
                    tol_sc = max(max_mag_acc, s_m_acc) + COEFF_RTOL * exp_sc
                else:
                    exp_sc, tv_acc = tv_and_acc(sname, i)
                    tol_sc = tv_acc + COEFF_RTOL * exp_sc
                if abs(sc_pub - exp_sc) > tol_sc:
                    reasons.append(
                        f"worlds.{wname}.{sname}[{i}] scale {sc_pub} departs from {exp_sc}"
                    )

        # Verify exact algebraic identities across published Arm 4 rows (catches 28-digit 2*pi!).
        np_vals = parsed_vals["n_P"]
        np_accs = parsed_accs["n_P"]
        nn_vals = parsed_vals["n_N"]
        nn_accs = parsed_accs["n_N"]
        th_vals = parsed_vals["theta"]
        th_accs = parsed_accs["theta"]
        vp_vals = parsed_vals["V_PN"]
        vp_accs = parsed_accs["V_PN"]
        for i, t_val in enumerate(times):
            m_i = nn_vals[i] - nn_vals[0]
            # Material conservation: n_P(t) + n_N(t) == n_P(0) + n_N(0)
            mat_err = abs((np_vals[i] + nn_vals[i]) - (np_vals[0] + nn_vals[0]))
            mat_tol = (
                np_accs[i]
                + nn_accs[i]
                + np_accs[0]
                + nn_accs[0]
                + COEFF_RTOL * (parsed_scales["n_P"][i] + parsed_scales["n_N"][i])
            )
            if mat_err > mat_tol:
                reasons.append(f"worlds.{wname}[{i}] material conservation departs beyond tol")
            # Turns identity: theta(t) == Theta * (n_f / N_r) * m(t)
            if Fraction(str(t_val)) > 0:
                th_err = abs(th_vals[i] - turn_factor * m_i)
                th_tol = (
                    th_accs[i]
                    + turn_factor * (nn_accs[i] + nn_accs[0])
                    + COEFF_RTOL
                    * (parsed_scales["theta"][i] + turn_factor * parsed_scales["n_N"][i])
                )
                if th_err > th_tol:
                    reasons.append(
                        f"worlds.{wname}[{i}] theta departs from Theta*(n_f/N_r)*m beyond 1e-30"
                    )
            # Capacitor identity: V_PN(t) == V_0 - z * F * m(t) / C
            v_err = abs(vp_vals[i] - (v0_dec - z_dec * FARADAY * m_i / c_cap))
            v_tol = (
                vp_accs[i]
                + volt_factor * (nn_accs[i] + nn_accs[0])
                + COEFF_RTOL * (parsed_scales["V_PN"][i] + volt_factor * parsed_scales["n_N"][i])
            )
            if v_err > v_tol:
                reasons.append(f"worlds.{wname}[{i}] V_PN departs from V_0 - z*F*m/C beyond 1e-30")

        # Verify cases.start (recomputed from inputs alone at t=0).
        start_blk = wcase.get("start")
        max_blk = wcase.get("max")
        max_state_blk = wcase.get("max_state")
        if (
            not isinstance(start_blk, dict)
            or not isinstance(max_blk, dict)
            or not isinstance(max_state_blk, dict)
        ):
            reasons.append(f"cases.{wname} missing start, max, or max_state")
            return

        start_keys = ("j_free_fprime", "j_star", "j_plus", "j_minus")
        max_root_keys = ("j_free_fprime", "j_star", "j_plus", "j_minus", "w")
        start_root = compute_arm4_state_root(wblk, Decimal(0), segs[0]["torque"])
        start_pub: dict[str, Decimal] = {}
        for sk in start_keys:
            sv = _parse_dec_safe(start_blk.get(sk), f"cases.{wname}.start.{sk}", reasons)
            if sv is None:
                continue
            start_pub[sk] = sv
            exp_v = start_root[sk]
            mag_v = start_root.get(f"{sk}_mag", exp_v)
            if mag_v == 0:
                if sv != 0:
                    reasons.append(f"cases.{wname}.start.{sk} must be 0")
            elif abs(sv - exp_v) > COEFF_RTOL * mag_v:
                reasons.append(f"cases.{wname}.start.{sk} departs from exact start root")

        # Verify cases.max against cases.max_state.
        max_pub: dict[str, Decimal] = {}
        for mk in max_root_keys:
            mv = _parse_dec_safe(max_blk.get(mk), f"cases.{wname}.max.{mk}", reasons)
            if mv is None:
                continue
            max_pub[mk] = mv

            ms = max_state_blk.get(mk)
            if not isinstance(ms, dict) or "m" not in ms or "segment" not in ms:
                reasons.append(f"cases.{wname}.max_state.{mk} missing m or segment")
                continue
            seg_idx = ms["segment"]
            if not is_strict_int(seg_idx) or not (0 <= seg_idx < len(segs)):
                reasons.append(f"cases.{wname}.max_state.{mk}.segment={seg_idx!r} out of range")
                continue
            seg = segs[seg_idx]
            if seg["lock"] == 1:
                reasons.append(f"cases.{wname}.max_state.{mk} names locked segment {seg_idx}")
                continue

            m_dec = _parse_dec_safe(ms["m"], f"cases.{wname}.max_state.{mk}.m", reasons)
            if m_dec is None:
                continue
            i_from = time_to_idx[seg["from_frac"]]
            i_to = time_to_idx[seg["to_frac"]]
            m_from = np_vals[0] - np_vals[i_from]
            m_to = np_vals[0] - np_vals[i_to]
            lo_m = min(m_from, m_to)
            hi_m = max(m_from, m_to)
            tol_m = (
                np_accs[0]
                + np_accs[i_from]
                + np_accs[i_to]
                + ulp_sig(max(abs(lo_m), abs(hi_m), abs(m_dec)), 40) * Decimal(10)
            )
            if m_dec < lo_m - tol_m or m_dec > hi_m + tol_m:
                reasons.append(
                    f"cases.{wname}.max_state.{mk}.m={m_dec} outside segment {seg_idx} "
                    f"range [{lo_m}, {hi_m}]"
                )
                continue

            try:
                ms_root = compute_arm4_state_root(wblk, m_dec, seg["torque"])
            except ValueError as exc:
                reasons.append(f"cases.{wname}.max_state.{mk} root failed: {exc}")
                continue
            exp_v = ms_root[mk]
            mag_v = ms_root.get(f"{mk}_mag", exp_v)
            if mag_v == 0:
                if mv != 0:
                    reasons.append(f"cases.{wname}.max.{mk} must be 0")
            elif abs(mv - exp_v) > COEFF_RTOL * mag_v:
                reasons.append(f"cases.{wname}.max.{mk} departs from root recomputed at max_state")

            if mk in start_pub:
                tol_st = ulp_sig(mv, 40) + ulp_sig(start_pub[mk], 40)
                if mv < start_pub[mk] - tol_st:
                    reasons.append(f"cases.{wname}.max.{mk} below start.{mk}")

        # Verify max.j_star and max.w >= values formed from omega at every UNLOCKED output.
        omega_vals = parsed_vals["omega"]
        omega_accs = parsed_accs["omega"]

        for i, t_val in enumerate(times):
            seg = segment_for_time(segs, t_val)
            if seg["lock"] == 1:
                continue  # Lock outputs are excluded (T16).
            om_v = omega_vals[i]
            om_a = omega_accs[i]
            tau_x = dec_from_float(seg["torque"])
            if "j_star" in max_pub:
                j_out = abs(om_v) / theta_step
                tol_j = ulp_sig(max_pub["j_star"], 40) + om_a / theta_step + ulp_sig(j_out, 40)
                if max_pub["j_star"] < j_out - tol_j:
                    reasons.append(
                        f"cases.{wname}.max.j_star below unlocked output[{i}] |omega*|/Theta"
                    )
            if "w" in max_pub:
                w_out = theta_step * abs(gamma * om_v - tau_x) / kbt
                tol_w = (
                    ulp_sig(max_pub["w"], 40)
                    + (theta_step * gamma * om_a) / kbt
                    + ulp_sig(w_out, 40)
                )
                if max_pub["w"] < w_out - tol_w:
                    reasons.append(f"cases.{wname}.max.w below unlocked output[{i}] |w*|")

        # Verify max.m_variation = sum over segments of |n_P(t_{k+1}) - n_P(t_k)|.
        mv_pub = _parse_dec_safe(
            max_blk.get("m_variation"), f"cases.{wname}.max.m_variation", reasons
        )
        if mv_pub is not None:
            exp_mv = Decimal(0)
            tol_mv = ulp_sig(mv_pub, 40) * Decimal(10)
            for seg in segs:
                i0 = time_to_idx[seg["from_frac"]]
                i1 = time_to_idx[seg["to_frac"]]
                exp_mv += abs(np_vals[i1] - np_vals[i0])
                tol_mv += np_accs[i0] + np_accs[i1]
            if abs(mv_pub - exp_mv) > tol_mv:
                reasons.append(f"cases.{wname}.max.m_variation={mv_pub} departs from {exp_mv}")


def _check_arm6_world(
    wname: str,
    wblk: dict[str, Any],
    reg_entry: Any,
    reasons: list[str],
) -> None:
    """Verify Arm 6 register expectations against LAWS.md §8 in 80-digit Decimal."""
    if not isinstance(reg_entry, dict):
        reasons.append(f"register.{wname} missing or not an object")
        return

    with localcontext() as ctx:
        ctx.prec = C0_PREC
        reg = wblk["register"]
        a_d = dec_from_float(reg["drive_kBT"])
        w_d = dec_from_float(reg["load_kBT"])
        sig_d = dec_from_float(reg["drive_share"])
        lam_d = dec_from_float(reg["load_share"])
        k0_d = dec_from_float(reg["rate_per_s"])
        t_end = dec_from_float(wblk["end_s"])
        m_lanes = Decimal(int(reg["lanes"]))

        kp = k0_d * (sig_d * a_d - lam_d * w_d).exp()
        km = k0_d * (-(Decimal(1) - sig_d) * a_d + (Decimal(1) - lam_d) * w_d).exp()
        mu_p = kp * t_end
        mu_m = km * t_end
        aff = a_d - w_d
        aff_mag = abs(a_d) + abs(w_d)
        net_mean = mu_p - mu_m
        net_var = mu_p + mu_m
        ratio_se = (Decimal(1) / (m_lanes * mu_p) + Decimal(1) / (m_lanes * mu_m)).sqrt()

        def cmp(label: str, pub_raw: Any, exp: Decimal, mag: Decimal) -> None:
            pv = _parse_dec_safe(pub_raw, label, reasons)
            if pv is None:
                return
            if mag == 0:
                if pv != 0:
                    reasons.append(f"{label} must be 0")
            elif abs(pv - exp) > COEFF_RTOL * mag:
                reasons.append(f"{label} departs from LAWS.md §8 value")

        cmp(f"register.{wname}.mu_plus", reg_entry.get("mu_plus"), mu_p, mu_p)
        cmp(f"register.{wname}.mu_minus", reg_entry.get("mu_minus"), mu_m, mu_m)
        cmp(f"register.{wname}.affinity", reg_entry.get("affinity"), aff, aff_mag)
        cmp(f"register.{wname}.ratio_se", reg_entry.get("ratio_se"), ratio_se, ratio_se)

        expected_moments = {
            "forward": (mu_p, mu_p, mu_p + Decimal(3) * mu_p * mu_p, mu_p),
            "reverse": (mu_m, mu_m, mu_m + Decimal(3) * mu_m * mu_m, mu_m),
            "net": (net_mean, net_var, net_var + Decimal(3) * net_var * net_var, net_var),
        }
        for key, (em, ev, em4, mean_mag) in expected_moments.items():
            blk = reg_entry.get(key)
            if not isinstance(blk, dict):
                reasons.append(f"register.{wname}.{key} missing or not an object")
                continue
            cmp(f"register.{wname}.{key}.mean", blk.get("mean"), em, mean_mag)
            cmp(f"register.{wname}.{key}.var", blk.get("var"), ev, ev)
            cmp(f"register.{wname}.{key}.mu4", blk.get("mu4"), em4, em4)


def _expected_check_names(
    arm: int,
    worlds_in_file: list[tuple[str, int, dict[str, Any]]],
    cases_map: dict[str, Any],
) -> set[str]:
    """Build SPEC.md §8 required check names for the file's arm and worlds."""
    req: set[str] = {"8", "11"}
    for wname, w_arm, wblk in worlds_in_file:
        if w_arm == 3:
            for n in (1, 2, 3, 9, 10):
                req.add(f"{n} {wname}")
            if _is_stall_world(wname, wblk, cases_map.get(wname)):
                req.add(f"7 {wname}")
        elif w_arm == 4:
            for n in (4, 9, 10, 12):
                req.add(f"{n} {wname}")
        elif w_arm == 5:
            req.add(f"10 {wname}")
            if wblk["rotor"]["turned"]:
                for n in (1, 2, 3, 9):
                    req.add(f"{n} {wname}")
            else:
                req.add(f"5 {wname}")
        elif w_arm == 6:
            req.add(f"6 {wname}")
    return req


def _check_checks_block(
    arm: int,
    worlds_in_file: list[tuple[str, int, dict[str, Any]]],
    cases_map: dict[str, Any],
    checks_list: Any,
    reasons: list[str],
) -> None:
    if not isinstance(checks_list, list):
        reasons.append("checks must be a list")
        return

    found_names: set[str] = set()
    for i, item in enumerate(checks_list):
        if not isinstance(item, dict):
            reasons.append(f"checks[{i}] must be an object")
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name:
            reasons.append(f"checks[{i}].name invalid")
            continue
        found_names.add(name)
        passes = item.get("passes")
        if not is_strict_bool(passes):
            reasons.append(f"checks[{name!r}].passes must be bool")
            continue
        res_d = _parse_dec_safe(item.get("residual"), f"checks[{name!r}].residual", reasons)
        bnd_d = _parse_dec_safe(item.get("bound"), f"checks[{name!r}].bound", reasons)
        if res_d is None or bnd_d is None:
            continue
        check_num = name.split()[0]
        if check_num in ("11", "12"):
            # SPEC.md §8: check 11 (min plant margin >= 10) and check 12
            # (min Arm 4 heat-rate ratio >= 0.5) are lower bounds.
            agrees = res_d >= bnd_d
            cmp_sym = ">="
        else:
            agrees = res_d <= bnd_d
            cmp_sym = "<="
        if passes is not agrees:
            reasons.append(
                f"checks[{name!r}].passes={passes} disagrees with "
                f"residual={res_d} {cmp_sym} bound={bnd_d}"
            )
        if not passes:
            reasons.append(f"checks[{name!r}] failed (passes=false)")

    required = _expected_check_names(arm, worlds_in_file, cases_map)
    missing = sorted(required - found_names)
    if missing:
        reasons.append(f"checks missing required SPEC.md §8 entries: {missing}")


def _check_plants_block(
    arm: int,
    plants_list: Any,
    reasons: list[str],
) -> None:
    if not isinstance(plants_list, list):
        reasons.append("plants must be a list")
        return

    seen_places: set[tuple[str, str]] = set()
    seen_plant_ids: set[str] = set()
    p22_rows: list[dict[str, Any]] = []

    with localcontext() as ctx:
        ctx.prec = C0_PREC
        for i, row in enumerate(plants_list):
            if not isinstance(row, dict):
                reasons.append(f"plants[{i}] must be an object")
                continue
            missing_k = REQUIRED_PLANT_ROW_KEYS - set(row.keys())
            if missing_k:
                reasons.append(f"plants[{i}] missing keys {sorted(missing_k)}")
                continue

            pid = row["plant"]
            world = row["world"]
            cls = row["class"]
            if not isinstance(pid, str) or not isinstance(world, str):
                reasons.append(f"plants[{i}] invalid plant/world")
                continue
            seen_places.add((pid, world))
            seen_plant_ids.add(pid)
            if pid == "P22":
                p22_rows.append(row)

            if cls not in VALID_CLASSES:
                reasons.append(f"plants[{i}] ({pid}) invalid class {cls!r}")
                continue

            dist_d = _parse_dec_safe(row["distance"], f"plants[{i}]({pid}).distance", reasons)
            tol_d = _parse_dec_safe(
                row["expected_tolerance"], f"plants[{i}]({pid}).expected_tolerance", reasons
            )
            if dist_d is None or tol_d is None:
                continue

            if cls == "E":
                if row["no_margin"] is not True or row["margin"] is not None:
                    reasons.append(
                        f"plants[{i}]({pid}) class E must have no_margin=true and margin=null"
                    )
                if tol_d != 0:
                    reasons.append(f"plants[{i}]({pid}) class E expected_tolerance must be 0")
                if dist_d <= 0:
                    reasons.append(f"plants[{i}]({pid}) class E must have non-zero distance")
                ec = row["expected_count"]
                if not is_strict_int(ec) or ec < 1:
                    reasons.append(f"plants[{i}]({pid}) class E expected_count must be int >= 1")
            else:
                if row["no_margin"] is not False:
                    reasons.append(f"plants[{i}]({pid}) non-E row must have no_margin=false")
                if tol_d <= 0:
                    reasons.append(f"plants[{i}]({pid}) non-E expected_tolerance must be > 0")
                    continue
                m_pub = _parse_dec_safe(row["margin"], f"plants[{i}]({pid}).margin", reasons)
                if m_pub is None:
                    continue
                ratio = dist_d / tol_d
                if ratio < Decimal(10):
                    reasons.append(f"plants[{i}]({pid}) recomputed margin {ratio} < 10")
                if m_pub < Decimal(10):
                    reasons.append(f"plants[{i}]({pid}) published margin {m_pub} < 10")
                if abs(m_pub - ratio) > max(Decimal("1e-12") * ratio, Decimal("1e-30")):
                    reasons.append(
                        f"plants[{i}]({pid}) published margin {m_pub} disagrees with "
                        f"distance/expected_tolerance={ratio}"
                    )

            if pid == "P14":
                po_d = _parse_dec_safe(
                    row["planted_order"], f"plants[{i}](P14).planted_order", reasons
                )
                if po_d is not None and po_d > Decimal("1.25"):
                    reasons.append(f"plants[{i}](P14) planted_order={po_d} > 1.25")

    if arm in REGISTERED_PLANT_PLACES_BY_ARM:
        missing_places = sorted(REGISTERED_PLANT_PLACES_BY_ARM[arm] - seen_places)
        if missing_places:
            reasons.append(f"plants missing registered arm {arm} places: {missing_places}")
    elif arm == 0:
        missing_pids = sorted(ALL_PLANT_IDS - seen_plant_ids)
        if missing_pids:
            reasons.append(f"invented reference missing plant IDs: {missing_pids}")

    # P22 single margin row check (CRITERIA.md §4 delta table).
    if arm in (0, 3):
        if len(p22_rows) != 1:
            reasons.append(
                f"Expected exactly 1 P22 margin row in arm {arm} reference, found {len(p22_rows)}"
            )
        else:
            p22 = p22_rows[0]
            if (
                p22.get("check") != "C3.1"
                or p22.get("series") != "cycle_one_way_gap_relative"
                or p22.get("class") != "R"
                or p22.get("no_margin") is not False
            ):
                reasons.append(f"P22 margin row schema mismatch: {p22!r}")


def verify_reference_file(
    ref_path: Path,
    inputs_path: Path,
    *,
    expected_arm: int | None = None,
) -> C0Result:
    """Run full strict 80-digit C0 verification on one reference JSON file (CRITERIA.md §4)."""
    reasons: list[str] = []

    if not ref_path.is_file():
        return C0Result(
            path=str(ref_path),
            arm=expected_arm,
            accepted=False,
            refusal_reasons=[f"Reference file missing: {ref_path}"],
        )

    try:
        parsed_inputs = strict_load_json(inputs_path)
        if parsed_inputs.has_duplicates:
            return C0Result(
                path=str(ref_path),
                arm=expected_arm,
                accepted=False,
                refusal_reasons=[f"Inputs file has duplicate keys: {parsed_inputs.duplicate_keys}"],
            )
        inputs_data = parsed_inputs.data
        expected_inputs_sha = sha256_file(inputs_path)
    except (OSError, json.JSONDecodeError) as exc:
        return C0Result(
            path=str(ref_path),
            arm=expected_arm,
            accepted=False,
            refusal_reasons=[f"Failed to read inputs file {inputs_path}: {exc}"],
        )

    try:
        parsed_ref = strict_load_json(ref_path)
    except (OSError, json.JSONDecodeError) as exc:
        return C0Result(
            path=str(ref_path),
            arm=expected_arm,
            accepted=False,
            refusal_reasons=[f"Reference JSON parse failed: {exc}"],
        )

    if parsed_ref.has_duplicates:
        reasons.append(f"Reference JSON has duplicate keys: {parsed_ref.duplicate_keys}")

    data = parsed_ref.data
    if not isinstance(data, dict):
        return C0Result(
            path=str(ref_path),
            arm=expected_arm,
            accepted=False,
            refusal_reasons=[*reasons, "Reference root is not a JSON object"],
        )

    missing_top = REQUIRED_REF_TOP_KEYS - set(data.keys())
    if missing_top:
        reasons.append(f"Reference missing top-level keys: {sorted(missing_top)}")

    if data.get("kind") != REFERENCE_KIND_V3:
        reasons.append(f"Reference kind {data.get('kind')!r} != {REFERENCE_KIND_V3!r}")

    arm = data.get("arm")
    if not is_strict_int(arm) or arm not in (0, 3, 4, 5, 6):
        reasons.append(f"Reference arm invalid: {arm!r}")
        arm_int: int | None = None
    else:
        arm_int = int(arm)
        if expected_arm is not None and arm_int != expected_arm:
            reasons.append(f"Reference arm {arm_int} != expected {expected_arm}")

    if data.get("inputs_sha256") != expected_inputs_sha:
        reasons.append(f"inputs_sha256 {data.get('inputs_sha256')!r} != {expected_inputs_sha!r}")

    _check_constants(data.get("constants"), reasons)

    if arm_int is None or missing_top:
        return C0Result(
            path=str(ref_path),
            arm=arm_int,
            accepted=False,
            refusal_reasons=reasons,
            data=data,
        )

    world_arms = _infer_world_arms(inputs_data)
    all_worlds: dict[str, dict[str, Any]] = inputs_data.get("worlds", {})
    if arm_int == 0:
        worlds_in_file = [(w, world_arms[w], all_worlds[w]) for w in sorted(all_worlds)]
    else:
        worlds_in_file = [
            (w, world_arms[w], all_worlds[w])
            for w in sorted(all_worlds)
            if world_arms.get(w) == arm_int
        ]

    ref_worlds = data.get("worlds")
    ref_cases = data.get("cases")
    ref_register = data.get("register")
    if (
        not isinstance(ref_worlds, dict)
        or not isinstance(ref_cases, dict)
        or not isinstance(ref_register, dict)
    ):
        reasons.append("worlds, cases, and register must be objects")
    else:
        for wname, w_arm, wblk in worlds_in_file:
            if w_arm in (3, 5):
                if wname not in ref_worlds:
                    reasons.append(f"worlds missing arm {w_arm} world {wname!r}")
                    continue
                _check_held_drive_world(
                    wname, w_arm, wblk, ref_worlds[wname], ref_cases.get(wname), reasons
                )
            elif w_arm == 4:
                if wname not in ref_worlds:
                    reasons.append(f"worlds missing arm 4 world {wname!r}")
                    continue
                _check_arm4_world(wname, wblk, ref_worlds[wname], ref_cases.get(wname), reasons)
            elif w_arm == 6:
                _check_arm6_world(wname, wblk, ref_register.get(wname), reasons)

    _check_checks_block(
        arm_int,
        worlds_in_file,
        ref_cases if isinstance(ref_cases, dict) else {},
        data.get("checks"),
        reasons,
    )
    _check_plants_block(arm_int, data.get("plants"), reasons)

    return C0Result(
        path=str(ref_path),
        arm=arm_int,
        accepted=not reasons,
        refusal_reasons=reasons,
        data=data,
    )


def verify_all_references(
    ref_dir: Path,
    worlds_path: Path,
    *,
    invented_inputs_path: Path | None = None,
    invented_ref_path: Path | None = None,
    arms: tuple[int, ...] = (3, 4, 5, 6),
) -> dict[str, C0Result]:
    """Run C0 on ``reference_invented.json`` first (if supplied), then ``reference_arm{k}.json``."""
    results: dict[str, C0Result] = {}
    if invented_ref_path is not None and invented_inputs_path is not None:
        results["invented"] = verify_reference_file(
            invented_ref_path, invented_inputs_path, expected_arm=0
        )
    for arm in arms:
        rpath = ref_dir / f"reference_arm{arm}.json"
        results[f"arm{arm}"] = verify_reference_file(rpath, worlds_path, expected_arm=arm)
    return results
