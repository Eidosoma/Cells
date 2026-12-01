"""Independent verifier for rotary-load-v2 reference JSON tables (SPEC.md §8 & C0).

Pure Python standard library (`decimal` >= 60 digits, zero `cells` imports).
Verifies:
  1. Strict JSON parsing (no duplicate keys at any depth, no NaN/Infinity).
  2. Version 2 schema contract (CRITERIA.md §4, SPEC.md §6, READOUTS.md).
  3. Independent 60-digit C0 recomputation of all 5 rate_error coefficients,
     Arm 4 start and max@max_state, Arm 4 scales, and P22 row structure.
  4. All 12 internal checks of SPEC.md §8 on reference_arm{3..6}.json and
     reference_invented.json, plus independent re-verification of checks on
     published values.
  5. TABLE.md §7 / SPEC.md §7 distinctness & near-tight properties of
     inputs_invented.json against spec/worlds.json, and CRITERIA.md §0 domain
     premises (ARGUMENT_BOUND = 60, normal binary64 range, explicit step admission).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any

from math_core import (
    ARM4_WORLD_SERIES,
    E_CHARGE,
    E_STR,
    F_CONST,
    FREE_RATE_ERROR_SERIES,
    FREE_WORLD_SERIES,
    K_B_STR,
    N_A_STR,
    N_F,
    N_F_STR,
    TURNED_RATE_ERROR_SERIES,
    TURNED_WORLD_SERIES,
    WORK_PREC,
    arm4_free_energy,
    arm4_state_eval,
    compute_register_reference,
    dec_f64,
    free_rate_error_coeffs,
    merge_schedules,
    parse_world_constants,
    solve_root_stage,
    turned_rate_error_coeffs,
)

REQUIRED_TOP_KEYS = {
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

REQUIRED_PLANT_KEYS = {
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

RATE_ERROR_FIVE_KEYS = {"alpha", "beta_plus", "beta_minus", "beta_net", "beta_const"}


def _no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        obj[k] = v
    return obj


def _reject_nonfinite(constant: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {constant}")


def load_strict_json(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    data = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_no_duplicate_keys_hook,
        parse_constant=_reject_nonfinite,
    )
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level JSON must be an object")
    return data, sha


def _rel_close(a: Decimal, b: Decimal, rtol: Decimal, atol: Decimal = Decimal("1e-38")) -> bool:
    if a == 0 and b == 0:
        return True
    scale = max(abs(a), abs(b))
    return abs(a - b) <= max(rtol * scale, atol)


def _world_arm_map(inputs: dict[str, Any]) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for run in inputs["runs"]:
        mapping[run["world"]] = int(run["arm"])
    return mapping


def _expected_check_names(
    inputs: dict[str, Any],
    arm: int,
    world_names: list[str],
    arm_map: dict[str, int],
) -> set[str]:
    expected: set[str] = {"8", "11"}
    for wn in world_names:
        wa = arm_map[wn]
        w = inputs["worlds"][wn]
        if wa == 3:
            for c in (1, 2, 3, 9, 10):
                expected.add(f"{c} {wn}")
            if wn in ("S", "inv-S"):
                expected.add(f"7 {wn}")
        elif wa == 4:
            for c in (4, 9, 10, 12):
                expected.add(f"{c} {wn}")
        elif wa == 5:
            if w["rotor"]["turned"]:
                for c in (1, 2, 3, 9, 10):
                    expected.add(f"{c} {wn}")
            else:
                expected.add(f"5 {wn}")
                expected.add(f"10 {wn}")
        elif wa == 6:
            expected.add(f"6 {wn}")
    return expected


def verify_reference_file(
    ref_path: Path,
    inputs: dict[str, Any],
    inputs_sha: str,
    expected_arm: int,
) -> dict[str, Any]:
    """Run full schema, C0 recomputation, and SPEC.md §8 checks on one reference file."""
    errors: list[str] = []
    ref, _ = load_strict_json(ref_path)

    missing_top = REQUIRED_TOP_KEYS - set(ref.keys())
    if missing_top:
        errors.append(f"{ref_path.name}: missing top-level keys {sorted(missing_top)}")
        return {"ok": False, "errors": errors, "min_margin": None, "plants_seen": set()}

    if ref["kind"] != "rotary-load reference, version 2":
        errors.append(f"{ref_path.name}: bad kind {ref['kind']!r}")
    if ref["arm"] != expected_arm:
        errors.append(f"{ref_path.name}: arm={ref['arm']} != expected {expected_arm}")
    if ref["inputs_sha256"] != inputs_sha:
        errors.append(f"{ref_path.name}: inputs_sha256 mismatch")

    expected_consts = {
        "N_A": N_A_STR,
        "k_B": K_B_STR,
        "e": E_STR,
        "n_f": N_F_STR,
    }
    if ref["constants"] != expected_consts:
        errors.append(f"{ref_path.name}: constants block mismatch")

    arm_map = _world_arm_map(inputs)
    if expected_arm == 0:
        expected_worlds = sorted(inputs["worlds"].keys())
    else:
        expected_worlds = sorted(w for w, a in arm_map.items() if a == expected_arm)

    expected_non6 = [w for w in expected_worlds if arm_map[w] != 6]
    expected_6 = [w for w in expected_worlds if arm_map[w] == 6]

    if sorted(ref["worlds"].keys()) != expected_non6:
        errors.append(
            f"{ref_path.name}: worlds keys {sorted(ref['worlds'].keys())} != {expected_non6}"
        )
    if sorted(ref["cases"].keys()) != expected_non6:
        errors.append(
            f"{ref_path.name}: cases keys {sorted(ref['cases'].keys())} != {expected_non6}"
        )
    if sorted(ref["register"].keys()) != expected_6:
        errors.append(
            f"{ref_path.name}: register keys {sorted(ref['register'].keys())} != {expected_6}"
        )

    with localcontext() as ctx:
        ctx.prec = WORK_PREC

        # Check every non-Arm-6 world's series, classes, scales, and C0 case recomputations.
        for wn in expected_non6:
            wa = arm_map[wn]
            w_in = inputs["worlds"][wn]
            w_ref = ref["worlds"][wn]
            c_ref = ref["cases"][wn]
            wc = parse_world_constants(w_in)
            times_s = w_ref["times_s"]
            if times_s != w_in["outputs_s"]:
                errors.append(f"{ref_path.name}/{wn}: times_s != outputs_s")
            n_t = len(times_s)
            if wa == 4:
                exp_series = set(ARM4_WORLD_SERIES)
            elif wc.turned:
                exp_series = set(TURNED_WORLD_SERIES)
            else:
                exp_series = set(FREE_WORLD_SERIES)

            if set(w_ref["series"].keys()) != exp_series:
                errors.append(
                    f"{ref_path.name}/{wn}: series keys mismatch: "
                    f"{sorted(w_ref['series'].keys())} != {sorted(exp_series)}"
                )

            for sname, sblock in w_ref["series"].items():
                for arr_key in ("class", "value", "accuracy", "scale"):
                    if len(sblock[arr_key]) != n_t:
                        errors.append(f"{ref_path.name}/{wn}/{sname}: length mismatch on {arr_key}")
                for i in range(n_t):
                    cls = sblock["class"][i]
                    Decimal(sblock["value"][i])
                    acc = Decimal(sblock["accuracy"][i])
                    sc = Decimal(sblock["scale"][i])
                    if cls == "E":
                        if (
                            sblock["value"][i] != "0"
                            or sblock["accuracy"][i] != "0"
                            or sblock["scale"][i] != "0"
                        ):
                            errors.append(
                                f"{ref_path.name}/{wn}/{sname}[{i}]: E entry must be all '0'"
                            )
                    else:
                        if sc <= 0:
                            errors.append(
                                f"{ref_path.name}/{wn}/{sname}[{i}]: non-E entry has zero scale"
                            )
                        if wa in (3, 5) and cls != "R":
                            errors.append(
                                f"{ref_path.name}/{wn}/{sname}[{i}]: expected R, got {cls}"
                            )
                        if wa == 4 and i == 0 and cls != "R":
                            errors.append(
                                f"{ref_path.name}/{wn}/{sname}[0]: expected R start, got {cls}"
                            )
                        if wa == 4 and i > 0 and cls != "S":
                            errors.append(
                                f"{ref_path.name}/{wn}/{sname}[{i}]: expected S, got {cls}"
                            )
                        if sname == "cycle_one_way_gap_relative":
                            if (
                                sblock["value"][i] != "0"
                                or sblock["accuracy"][i] != "0"
                                or sblock["scale"][i] != "1"
                            ):
                                errors.append(
                                    f"{ref_path.name}/{wn}/{sname}[{i}]: bad gap non-E entry"
                                )
                        else:
                            acc_limit = (
                                Decimal("1e-38") if (wa in (3, 5) or i == 0) else Decimal("1e-30")
                            )
                            if acc > acc_limit * sc:
                                errors.append(
                                    f"{ref_path.name}/{wn}/{sname}[{i}]: "
                                    f"accuracy {acc} > {acc_limit}*scale"
                                )
                if sname == "cycle_one_way_gap_relative":
                    if sblock["class"][0] != "E":
                        errors.append(f"{ref_path.name}/{wn}/gap[0]: must be E")
                    for i in range(1, n_t):
                        exp_cls = "S" if wa == 4 else "R"
                        if sblock["class"][i] != exp_cls:
                            errors.append(f"{ref_path.name}/{wn}/gap[{i}]: must be {exp_cls}")

            # Independent C0 case checks.
            if wa in (3, 5):
                if (
                    c_ref["max"] is not None
                    or c_ref["max_state"] is not None
                    or c_ref["start"] is not None
                ):
                    errors.append(
                        f"{ref_path.name}/{wn}: Arms 3/5 max/max_state/start must be null"
                    )
                raw_segs = merge_schedules(w_in["torque_pN_nm"], w_in["lock"], float(w_in["end_s"]))
                if len(c_ref["segments"]) != len(raw_segs):
                    errors.append(f"{ref_path.name}/{wn}: segment count mismatch")
                for seg_pub, seg_in in zip(c_ref["segments"], raw_segs, strict=True):
                    if wc.turned:
                        root = solve_root_stage(
                            wc, wc.c_P0, wc.c_N0, Decimal(0), seg_in["tau"], check_closed_form=True
                        )
                        # Check ARGUMENT_BOUND = 60.0 premise (CRITERIA.md §0).
                        plus_parts = abs(wc.lam * root.w)
                        minus_parts = abs((Decimal(1) - wc.lam) * root.w)
                        if plus_parts > Decimal(60) or minus_parts > Decimal(60):
                            errors.append(f"{ref_path.name}/{wn}: violates ARGUMENT_BOUND=60")
                        if (
                            abs(root.x) > Decimal(60)
                            or abs(root.w) > Decimal(60)
                            or abs(root.X) > Decimal(60)
                        ):
                            errors.append(f"{ref_path.name}/{wn}: |x|,|w|,|X| > 60")
                        # Normal binary64 range check (>= 1e-20).
                        if root.j_plus < Decimal("1e-20") or root.j_minus < Decimal("1e-20"):
                            errors.append(f"{ref_path.name}/{wn}: flux below 1e-20 normal margin")
                        # Recompute all 5 rate_error keys.
                        exp_re = turned_rate_error_coeffs(wc, root, seg_in["tau"])
                        if set(seg_pub["rate_error"].keys()) != set(TURNED_RATE_ERROR_SERIES):
                            errors.append(
                                f"{ref_path.name}/{wn}: turned rate_error series mismatch"
                            )
                        for s_re, pub_c in seg_pub["rate_error"].items():
                            if set(pub_c.keys()) != RATE_ERROR_FIVE_KEYS:
                                errors.append(
                                    f"{ref_path.name}/{wn}/{s_re}: rate_error keys != 5 required"
                                )
                            for ck in RATE_ERROR_FIVE_KEYS:
                                if not _rel_close(
                                    Decimal(pub_c[ck]), exp_re[s_re][ck], Decimal("1e-37")
                                ):
                                    errors.append(
                                        f"{ref_path.name}/{wn}/{s_re}/{ck}: C0 rate_error mismatch"
                                    )
                    else:
                        exp_re = free_rate_error_coeffs()
                        if set(seg_pub["rate_error"].keys()) != set(FREE_RATE_ERROR_SERIES):
                            errors.append(f"{ref_path.name}/{wn}: free rate_error series mismatch")
                        for s_re, pub_c in seg_pub["rate_error"].items():
                            if set(pub_c.keys()) != RATE_ERROR_FIVE_KEYS:
                                errors.append(
                                    f"{ref_path.name}/{wn}/{s_re}: rate_error keys != 5 required"
                                )
                            for ck in RATE_ERROR_FIVE_KEYS:
                                if pub_c[ck] != "0":
                                    errors.append(
                                        f"{ref_path.name}/{wn}/{s_re}/{ck}: free rotor must be '0'"
                                    )
            elif wa == 4:
                if c_ref["segments"] is not None:
                    errors.append(f"{ref_path.name}/{wn}: Arm 4 segments must be null")
                raw_segs = merge_schedules(w_in["torque_pN_nm"], w_in["lock"], float(w_in["end_s"]))
                # C0 recomputation of start.
                st0 = arm4_state_eval(wc, Decimal(0), raw_segs[0]["tau"], bool(raw_segs[0]["lock"]))
                exp_start = {
                    "j_free_fprime": abs(st0["j_free"]) * st0["f_prime"],
                    "j_star": abs(st0["j_star"]),
                    "j_plus": st0["j_plus"],
                    "j_minus": st0["j_minus"],
                }
                for sk, sv in exp_start.items():
                    if not _rel_close(Decimal(c_ref["start"][sk]), sv, Decimal("1e-37")):
                        errors.append(f"{ref_path.name}/{wn}: C0 start[{sk}] mismatch")
                # C0 recomputation of max at max_state.
                for mk in ("j_free_fprime", "j_star", "j_plus", "j_minus", "w"):
                    ms = c_ref["max_state"][mk]
                    seg_k = raw_segs[int(ms["segment"])]
                    if seg_k["lock"]:
                        errors.append(
                            f"{ref_path.name}/{wn}: max_state[{mk}] points to locked segment"
                        )
                    st_m = arm4_state_eval(wc, Decimal(ms["m"]), seg_k["tau"], False)
                    if mk == "j_free_fprime":
                        exp_mv = abs(st_m["j_free"]) * st_m["f_prime"]
                    elif mk == "j_star":
                        exp_mv = abs(st_m["j_star"])
                    elif mk == "w":
                        exp_mv = abs(st_m["w"])
                    else:
                        exp_mv = st_m[mk]
                    if not _rel_close(Decimal(c_ref["max"][mk]), exp_mv, Decimal("1e-37")):
                        errors.append(f"{ref_path.name}/{wn}: C0 max[{mk}] mismatch at max_state")
                # Check Arm 4 published free energy, turns, scales, and ARGUMENT_BOUND=60.
                assert wc.n_P0 is not None and wc.n_N0 is not None
                assert wc.C_pF is not None and wc.V0_mV is not None
                F0 = arm4_free_energy(wc, Decimal(0))
                tv_m_pub = Decimal(0)
                prev_m = Decimal(0)
                max_nP_seen = abs(wc.n_P0)
                max_nN_seen = abs(wc.n_N0)
                for i in range(n_t):
                    nP_v = Decimal(w_ref["series"]["n_P"]["value"][i])
                    nN_v = Decimal(w_ref["series"]["n_N"]["value"][i])
                    V_v = Decimal(w_ref["series"]["V_PN"]["value"][i])
                    th_v = Decimal(w_ref["series"]["theta"]["value"][i])
                    wx_v = Decimal(w_ref["series"]["external_work"]["value"][i])
                    qk_v = Decimal(w_ref["series"]["kinetic_heat"]["value"][i])
                    d_v = Decimal(w_ref["series"]["drag_heat"]["value"][i])
                    m_v = (wc.n_P0 - nP_v) if wc.n_P0 <= wc.n_N0 else (nN_v - wc.n_N0)
                    if i > 0:
                        tv_m_pub += abs(m_v - prev_m)
                    prev_m = m_v
                    max_nP_seen = max(max_nP_seen, abs(nP_v))
                    max_nN_seen = max(max_nN_seen, abs(nN_v))
                    # Check V_PN scale = max(|V_0|, s_{V_PN}).
                    exp_sV = max(abs(wc.V0_mV), (abs(wc.valence) * F_CONST / wc.C_pF) * tv_m_pub)
                    if not _rel_close(
                        Decimal(w_ref["series"]["V_PN"]["scale"][i]), exp_sV, Decimal("1e-30")
                    ):
                        errors.append(f"{ref_path.name}/{wn}: V_PN scale mismatch at i={i}")
                    exp_snP = max(max_nP_seen, tv_m_pub)
                    exp_snN = max(max_nN_seen, tv_m_pub)
                    if not _rel_close(
                        Decimal(w_ref["series"]["n_P"]["scale"][i]), exp_snP, Decimal("1e-30")
                    ):
                        errors.append(f"{ref_path.name}/{wn}: n_P scale mismatch at i={i}")
                    if not _rel_close(
                        Decimal(w_ref["series"]["n_N"]["scale"][i]), exp_snN, Decimal("1e-30")
                    ):
                        errors.append(f"{ref_path.name}/{wn}: n_N scale mismatch at i={i}")
                    if not _rel_close(nP_v + nN_v, wc.n_P0 + wc.n_N0, Decimal("1e-35")):
                        errors.append(
                            f"{ref_path.name}/{wn}: material conservation failed at i={i}"
                        )
                    if (
                        abs(V_v - (wc.V0_mV - wc.valence * F_CONST * m_v / wc.C_pF))
                        > Decimal("1e-35") * exp_sV
                    ):
                        errors.append(f"{ref_path.name}/{wn}: capacitor law failed at i={i}")
                    if i > 0:
                        Ft = arm4_free_energy(wc, m_v)
                        fe_sc = abs(F0 - Ft) + abs(wx_v) + abs(qk_v) + abs(d_v)
                        if abs((F0 - Ft + wx_v) - (qk_v + d_v)) > Decimal("1e-30") * fe_sc:
                            errors.append(f"{ref_path.name}/{wn}: free energy law failed at i={i}")
                        th_sc = Decimal(w_ref["series"]["theta"]["scale"][i])
                        if abs(th_v - wc.Theta * (N_F / wc.count) * m_v) > Decimal("1e-30") * th_sc:
                            errors.append(f"{ref_path.name}/{wn}: turns law failed at i={i}")
                    # Verify ARGUMENT_BOUND = 60 on active segment.
                    t_f = Fraction(float(times_s[i]))
                    seg_now = raw_segs[-1]
                    for idx_s, sg in enumerate(raw_segs):
                        if idx_s == len(raw_segs) - 1:
                            if sg["from_f"] <= t_f <= sg["to_f"]:
                                seg_now = sg
                                break
                        elif sg["from_f"] <= t_f < sg["to_f"]:
                            seg_now = sg
                            break
                    if not seg_now["lock"]:
                        st_now = arm4_state_eval(wc, m_v, seg_now["tau"], False)
                        psi_abs = abs((E_CHARGE * st_now["V_PN"] * Decimal("1e-3")) / wc.kBT_J)
                        p_parts = abs(wc.zeta * wc.valence * psi_abs) + abs(wc.lam * st_now["w"])
                        m_parts = abs((Decimal(1) - wc.zeta) * wc.valence * psi_abs) + abs(
                            (Decimal(1) - wc.lam) * st_now["w"]
                        )
                        if p_parts > Decimal(60) or m_parts > Decimal(60):
                            errors.append(
                                f"{ref_path.name}/{wn}: violates ARGUMENT_BOUND=60 at i={i}"
                            )

        # Verify Arm 6 register block independently.
        for wn in expected_6:
            exp_r = compute_register_reference(inputs["worlds"][wn])
            pub_r = ref["register"][wn]
            for k in ("mu_plus", "mu_minus", "affinity", "ratio_se"):
                if not _rel_close(Decimal(pub_r[k]), exp_r[k], Decimal("1e-37")):
                    errors.append(f"{ref_path.name}/{wn}: register.{k} mismatch")
            for grp, pref in (("forward", "fwd"), ("reverse", "rev"), ("net", "net")):
                for mk in ("mean", "var", "mu4"):
                    if not _rel_close(
                        Decimal(pub_r[grp][mk]), exp_r[f"{pref}_{mk}"], Decimal("1e-37")
                    ):
                        errors.append(f"{ref_path.name}/{wn}: register.{grp}.{mk} mismatch")

        # Verify all plants rows, margins >= 10, P22 structure, P14 order <= 1.25.
        plants_seen: set[str] = set()
        min_margin: Decimal | None = None
        p22_rows = []
        for row in ref["plants"]:
            if set(row.keys()) != REQUIRED_PLANT_KEYS:
                errors.append(f"{ref_path.name}: plant row keys mismatch on {row.get('plant')}")
                continue
            plants_seen.add(row["plant"])
            if row["plant"] == "P22":
                p22_rows.append(row)
            if row["no_margin"]:
                if row["expected_tolerance"] != "0" or row["margin"] is not None:
                    errors.append(f"{ref_path.name}: E plant {row['plant']} bad tolerance/margin")
                if Decimal(row["distance"]) <= 0 or (row["expected_count"] or 0) < 1:
                    errors.append(f"{ref_path.name}: E plant {row['plant']} zero distance or count")
            else:
                m_val = Decimal(row["margin"])
                if min_margin is None or m_val < min_margin:
                    min_margin = m_val
                if m_val < Decimal(10):
                    errors.append(
                        f"{ref_path.name}: plant {row['plant']} {row['world']} {row['series']} "
                        f"margin {m_val} < 10"
                    )
                if row["plant"] == "P14":
                    po = Decimal(row["planted_order"])
                    if po > Decimal("1.25"):
                        errors.append(f"{ref_path.name}: P14 planted_order {po} > 1.25")

        if expected_arm in (0, 3):
            if len(p22_rows) != 1:
                errors.append(f"{ref_path.name}: expected exactly 1 P22 row, got {len(p22_rows)}")
            else:
                r22 = p22_rows[0]
                if (
                    r22["check"] != "C3.1"
                    or r22["series"] != "cycle_one_way_gap_relative"
                    or r22["class"] != "R"
                    or r22["honest"] != "0"
                    or r22["no_margin"] is not False
                    or r22["expected_count"] is not None
                    or r22["planted_order"] is not None
                ):
                    errors.append(f"{ref_path.name}: P22 row schema mismatch: {r22}")
                if expected_arm == 3 and (
                    r22["world"] != "SR-h" or r22["step_s"] != 0.00390625 or r22["time_s"] != 1.0
                ):
                    errors.append(f"{ref_path.name}: P22 Arm 3 place mismatch: {r22}")

        # Verify checks block completeness and passing status.
        exp_checks = _expected_check_names(inputs, expected_arm, expected_worlds, arm_map)
        seen_checks: set[str] = set()
        for chk in ref["checks"]:
            cname = chk["name"]
            if cname in seen_checks:
                errors.append(f"{ref_path.name}: duplicate check {cname}")
            seen_checks.add(cname)
            if chk["passes"] is not True:
                errors.append(f"{ref_path.name}: check {cname} did NOT pass: {chk}")
            res_d = Decimal(chk["residual"])
            bnd_d = Decimal(chk["bound"])
            if res_d < 0 or res_d > bnd_d:
                errors.append(
                    f"{ref_path.name}: check {cname} residual {res_d} not in [0, {bnd_d}]"
                )
        if seen_checks != exp_checks:
            errors.append(
                f"{ref_path.name}: checks mismatch: missing={sorted(exp_checks - seen_checks)}, "
                f"extra={sorted(seen_checks - exp_checks)}"
            )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "min_margin": min_margin,
        "plants_seen": plants_seen,
        "check_count": len(ref["checks"]),
    }


def verify_invented_distinctness(
    reg_inputs: dict[str, Any],
    inv_inputs: dict[str, Any],
) -> list[str]:
    """Check SPEC.md §7 and TABLE.md §7 distinctness & near-tight properties."""
    errors: list[str] = []
    if inv_inputs.get("schema") != "rotary-load inputs, version 2":
        errors.append(f"inputs_invented.json: bad schema {inv_inputs.get('schema')!r}")

    for wn in inv_inputs["worlds"]:
        if not wn.startswith("inv-"):
            errors.append(f"invented world {wn!r} missing 'inv-' prefix")
    for run in inv_inputs["runs"]:
        if not str(run["name"]).startswith("inv-"):
            errors.append(f"invented run {run['name']!r} missing 'inv-' prefix")

    # Collect physical literals from worlds.json (excluding structural 0/0.5/1/3/1e-11).
    def extract_literals(inp: dict[str, Any]) -> dict[str, set[float]]:
        out: dict[str, set[float]] = {
            "temp": set(),
            "end_s": set(),
            "conc": set(),
            "vol": set(),
            "cap": set(),
            "drag": set(),
            "torque": set(),
            "C_pF": set(),
            "V0": set(),
            "reg_A": set(),
            "reg_w": set(),
            "reg_k0": set(),
            "seeds": set(),
        }
        for w in inp["worlds"].values():
            out["temp"].add(float(w["temperature_K"]))
            out["end_s"].add(float(w["end_s"]))
            if "register" in w:
                reg = w["register"]
                out["reg_A"].add(float(reg["drive_kBT"]))
                out["reg_w"].add(float(reg["load_kBT"]))
                out["reg_k0"].add(float(reg["rate_per_s"]))
            else:
                if w["ion"] is not None:
                    out["conc"].add(float(w["ion"]["start_mM"]["P"]))
                    out["conc"].add(float(w["ion"]["start_mM"]["N"]))
                    if w["ion"]["volumes_pL"] is not None:
                        out["vol"].add(float(w["ion"]["volumes_pL"]["P"]))
                        out["vol"].add(float(w["ion"]["volumes_pL"]["N"]))
                if w["population"] is not None:
                    out["cap"].add(float(w["population"]["capacity_fmol_s"]))
                dv = float(w["rotor"]["drag"]["value"])
                if dv != 0.0:
                    out["drag"].add(dv)
                for _, tv in w["torque_pN_nm"]:
                    if float(tv) != 0.0:
                        out["torque"].add(float(tv))
                if w["membrane"] is not None:
                    out["C_pF"].add(float(w["membrane"]["capacitance_pF"]))
                    out["V0"].add(float(w["membrane"]["start_voltage_mV"]))
        for r in inp["runs"]:
            if r["seed"] is not None:
                out["seeds"].add(int(r["seed"]))
        for sv in inp["retry"]["arm6_seeds"].values():
            out["seeds"].add(int(sv))
        return out

    reg_lit = extract_literals(reg_inputs)
    inv_lit = extract_literals(inv_inputs)
    for cat in reg_lit:
        overlap = reg_lit[cat] & inv_lit[cat]
        if overlap:
            errors.append(
                f"inputs_invented shares {cat} literals with worlds.json: {sorted(overlap)}"
            )

    # Verify cancellation factor of inv-W4a >= W4a (SPEC.md §7).
    def cancel_factor(w: dict[str, Any]) -> Decimal:
        wc = parse_world_constants(w)
        assert wc.n_P0 is not None and wc.n_N0 is not None
        assert wc.C_pF is not None and wc.V0_mV is not None
        return max(wc.n_P0, wc.n_N0) * abs(wc.valence) * F_CONST / (wc.C_pF * abs(wc.V0_mV))

    cf_reg = cancel_factor(reg_inputs["worlds"]["W4a"])
    cf_inv = cancel_factor(inv_inputs["worlds"]["inv-W4a"])
    if cf_inv < cf_reg:
        errors.append(f"inv-W4a cancellation factor {cf_inv:.2f} < W4a {cf_reg:.2f}")

    # Verify explicit step admission on Arm 4 (W4a, W4b, inv-W4a, inv-W4b): dt * rates <= 1.
    with localcontext() as ctx:
        ctx.prec = WORK_PREC
        for label, inp, wn in (
            ("reg", reg_inputs, "W4a"),
            ("reg", reg_inputs, "W4b"),
            ("inv", inv_inputs, "inv-W4a"),
            ("inv", inv_inputs, "inv-W4b"),
        ):
            w = inp["worlds"][wn]
            wc = parse_world_constants(w)
            assert wc.n_P0 is not None and wc.n_N0 is not None and wc.C_pF is not None
            coarsest = max(
                float(r["step"]["s"])
                for r in inp["runs"]
                if r["world"] == wn and r["step"] is not None
            )
            segs = merge_schedules(w["torque_pN_nm"], w["lock"], float(w["end_s"]))
            st0 = arm4_state_eval(wc, Decimal(0), segs[0]["tau"], False)
            mat_rate = max(st0["forward"], st0["reverse"]) / min(wc.n_P0, wc.n_N0)
            if dec_f64(coarsest) * mat_rate > Decimal(1):
                errors.append(
                    f"{label}/{wn}: coarsest dt * mat_rate = {dec_f64(coarsest) * mat_rate} > 1"
                )

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify rotary-load-v2 reference JSON tables.")
    default_ref_dir = Path(__file__).resolve().parent
    default_worlds = default_ref_dir.parent / "spec" / "worlds.json"
    parser.add_argument("--worlds", type=Path, default=default_worlds)
    parser.add_argument("--ref-dir", type=Path, default=default_ref_dir)
    args = parser.parse_args()

    reg_inputs, reg_sha = load_strict_json(args.worlds)
    inv_inputs, inv_sha = load_strict_json(args.ref_dir / "inputs_invented.json")

    all_errors: list[str] = []
    reg_plants_seen: set[str] = set()
    global_min_margin: Decimal | None = None

    for arm in (3, 4, 5, 6):
        rpath = args.ref_dir / f"reference_arm{arm}.json"
        res = verify_reference_file(rpath, reg_inputs, reg_sha, arm)
        all_errors.extend(res["errors"])
        reg_plants_seen |= res["plants_seen"]
        if res["min_margin"] is not None:
            if global_min_margin is None or res["min_margin"] < global_min_margin:
                global_min_margin = res["min_margin"]
        status = "PASS" if res["ok"] else "FAIL"
        mm = f"{res['min_margin']:.3e}" if res["min_margin"] is not None else "n/a"
        print(
            f"[arm {arm}] {status}: {res['check_count']} checks, "
            f"{len(res['plants_seen'])} plants, min_margin={mm}"
        )

    expected_all_22 = {f"P{i}" for i in range(1, 23)}
    if reg_plants_seen != expected_all_22:
        all_errors.append(
            f"Registered arms missing plants: {sorted(expected_all_22 - reg_plants_seen)}"
        )

    inv_res = verify_reference_file(
        args.ref_dir / "reference_invented.json", inv_inputs, inv_sha, 0
    )
    all_errors.extend(inv_res["errors"])
    if inv_res["plants_seen"] != expected_all_22:
        missing_inv = sorted(expected_all_22 - inv_res["plants_seen"])
        all_errors.append(f"reference_invented.json missing plants: {missing_inv}")
    inv_mm = f"{inv_res['min_margin']:.3e}" if inv_res["min_margin"] is not None else "n/a"
    print(
        f"[arm 0] {'PASS' if inv_res['ok'] else 'FAIL'}: {inv_res['check_count']} checks, "
        f"{len(inv_res['plants_seen'])} plants, min_margin={inv_mm}"
    )

    dist_errs = verify_invented_distinctness(reg_inputs, inv_inputs)
    all_errors.extend(dist_errs)

    if all_errors:
        print("\nERRORS FOUND:")
        for e in all_errors:
            print("  -", e)
        return 1

    print(
        f"\nALL CHECKS PASSED (12/12 SPEC.md §8 checks + C0 schema/rate_error/Arm4/P22 + "
        f"invented distinctness). Registered min_margin across P1-P22 = {global_min_margin:.6e}, "
        f"invented min_margin = {inv_res['min_margin']:.6e}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
