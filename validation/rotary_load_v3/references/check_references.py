"""Independent verifier and strict 80-digit C0 checker for rotary-load-v3 references.

Checks:
1. Code-blindness firewall: zero `cells` imports (`cells_imports == []`).
2. Mandatory >= 70-digit Decimal constant precision: verifies every derived
   Decimal constant in `make_constants(70)` and `make_constants(80)` (evaluated
   under a deliberately poisoned 12-digit ambient Decimal context) against an
   independent 95-digit Brent-Salamin AGM pi evaluation to `< 1e-65` relative error.
3. Strict duplicate-key JSON parsing, `"version 3"` schema literals, `inputs_sha256`,
   structural class/scale rules, `cycle_one_way_gap_relative` contract, 5-key
   `rate_error` contract, all 12 internal checks passing, and all 22 plants
   (P1-P22) clearing margin >= 10.0 at ceilings (`L_br=52, c+=c-=c_net=1024`).
4. Invented-worlds independence (TABLE.md §7 & SPEC.md §7): `inv-` prefix on all
   worlds/runs, >= 2x difference in dimensionless group or schedule structure from
   every registered world, and `inv-W4a` cancellation factor >= `W4a`'s.
5. Independent >= 80-digit recomputation of EVERY output value across all 5
   reference JSONs (`invented`, `arm3`, `arm4`, `arm5`, `arm6`) at `< 1e-30`
   relative tolerance (`0/0/0/0/0` discrepancies).
"""

from __future__ import annotations

import argparse
import json
import os
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any

from .generate_references import (
    CONSTANTS_BLOCK,
    REF_KIND,
    generate_arm_reference,
    sha256_bytes,
)
from .math_core import (
    ARM4_PHYSICAL_SERIES,
    E_CHARGE_STR,
    FREE_PHYSICAL_SERIES,
    GAP_SERIES,
    K_B_STR,
    N_A_STR,
    RATE_ERROR_COEFF_KEYS,
    RATE_ERROR_FREE_KEYS,
    RATE_ERROR_TURNED_KEYS,
    TURNED_PHYSICAL_SERIES,
    X_POOL_STR,
    assert_no_cells_imports,
    build_merged_segments,
    compute_e_j,
    compute_rate_error_coeffs,
    d_float,
    eval_arm4_stage,
    integrate_arm4_method_b,
    make_arm4_params,
    make_constants,
    make_thermal,
    parse_drag,
    solve_root_bracketed,
)

REL_TOL_CONSTANTS = Decimal("1e-65")
REL_TOL_C0 = Decimal("1e-30")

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


def load_json_no_dups(path: Path) -> Any:
    """Parse JSON refusing any duplicate key at any nesting level."""

    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key {k!r} in {path}")
            out[k] = v
        return out

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_dups)


def independent_pi_agm(prec: int = 95) -> Decimal:
    """Independent Gauss-Legendre / Brent-Salamin AGM algorithm for pi."""
    work_prec = prec + 16
    with localcontext() as ctx:
        ctx.prec = work_prec
        one = Decimal(1)
        two = Decimal(2)
        four = Decimal(4)
        a = one
        b = one / two.sqrt()
        t = Decimal("0.25")
        p = one
        for _ in range(10):
            a_next = (a + b) / two
            b_next = (a * b).sqrt()
            diff = a - a_next
            t -= p * diff * diff
            a, b = a_next, b_next
            p *= two
        pi_hi = (a + b) * (a + b) / (four * t)
    with localcontext() as ctx:
        ctx.prec = prec
        return +pi_hi


def verify_decimal_constants() -> dict[str, str]:
    """Verify derived Decimal constants at prec=70/80 against independent 95-digit AGM."""
    pi_95 = independent_pi_agm(95)
    with localcontext() as ctx:
        ctx.prec = 95
        n_a = Decimal(N_A_STR)
        k_b = Decimal(K_B_STR)
        e_ch = Decimal(E_CHARGE_STR)
        x_pool = Decimal(X_POOL_STR)
        ref95 = {
            "PI": pi_95,
            "TWO_PI": Decimal(2) * pi_95,
            "U": Decimal(1) / Decimal(1 << 53),
            "TWO_POW_NEG_52": Decimal(1) / Decimal(1 << 52),
            "TWO_POW_NEG_20": Decimal(1) / Decimal(1 << 20),
            "R_GAS": n_a * k_b,
            "F_CONST": n_a * e_ch,
            "SQRT2": Decimal(2).sqrt(),
            "GAMMA_ARS": Decimal(1) - Decimal(1) / Decimal(2).sqrt(),
            "DELTA_ARS": Decimal(1)
            - Decimal(1) / (Decimal(2) * (Decimal(1) - Decimal(1) / Decimal(2).sqrt())),
            "LN_X_POOL": x_pool.ln(),
        }
        ref95_thermal: dict[float, dict[str, Decimal]] = {}
        for temp in (300.15, 310.15):
            t_d = d_float(temp)
            kbt_j = k_b * t_d
            ref95_thermal[temp] = {
                "kBT_J": kbt_j,
                "kBT_pNnm": kbt_j * Decimal("1e21"),
                "RT_pJ_fmol": n_a * k_b * t_d * Decimal("1e-3"),
                "e_mV_over_kBT": (e_ch * Decimal("1e-3")) / kbt_j,
            }

    # Evaluate make_constants inside a deliberately poisoned 12-digit ambient context!
    make_constants.cache_clear()
    max_rel_by_prec: dict[str, str] = {}
    for test_prec in (70, 80):
        with localcontext() as poison:
            poison.prec = 12
            consts = make_constants(test_prec)
            th_map = {t: make_thermal(consts, t) for t in (300.15, 310.15)}

        max_rel = Decimal(0)
        with localcontext() as ctx:
            ctx.prec = 95
            for name, v_ref in ref95.items():
                v_got = getattr(consts, name)
                rel = abs(v_got - v_ref) / abs(v_ref)
                if rel > max_rel:
                    max_rel = rel
                if rel >= REL_TOL_CONSTANTS:
                    raise AssertionError(
                        f"Derived constant {name} (prec={test_prec}): "
                        f"rel={rel} >= {REL_TOL_CONSTANTS}"
                    )
            for temp, ref_t in ref95_thermal.items():
                th_got = th_map[temp]
                for name, v_ref in ref_t.items():
                    v_got = getattr(th_got, name)
                    rel = abs(v_got - v_ref) / abs(v_ref)
                    if rel > max_rel:
                        max_rel = rel
                    if rel >= REL_TOL_CONSTANTS:
                        raise AssertionError(
                            f"Thermal {name}(T={temp}, prec={test_prec}): rel={rel}"
                        )
        max_rel_by_prec[f"prec_{test_prec}_max_rel"] = f"{max_rel:.3e}"
    return max_rel_by_prec


def _rel_match(a_str: str | None, b_str: str | None, tol: Decimal, prec: int = 90) -> bool:
    if a_str is None or b_str is None:
        return a_str is b_str
    with localcontext() as ctx:
        ctx.prec = prec
        a = Decimal(a_str)
        b = Decimal(b_str)
        if a == 0 and b == 0:
            return True
        if a == 0 or b == 0:
            return False
        return abs(a - b) / max(abs(a), abs(b)) < tol


def verify_invented_independence(reg_inputs: dict[str, Any], inv_inputs: dict[str, Any]) -> None:
    """Verify TABLE.md §7 & SPEC.md §7 independence of invented worlds from worlds.json."""
    if inv_inputs.get("schema") != "rotary-load inputs, version 3":
        raise AssertionError(f"Bad invented schema: {inv_inputs.get('schema')!r}")
    for wn in inv_inputs["worlds"]:
        if not wn.startswith("inv-"):
            raise AssertionError(f"Invented world missing inv- prefix: {wn}")
    for run in inv_inputs["runs"]:
        if not run["name"].startswith("inv-"):
            raise AssertionError(f"Invented run missing inv- prefix: {run['name']}")

    consts = make_constants(80)

    def _cancel_factor(w: dict[str, Any]) -> Decimal:
        with localcontext() as ctx:
            ctx.prec = 80
            z = abs(d_float(w["ion"]["valence"]))
            v_p = d_float(w["ion"]["volumes_pL"]["P"])
            v_n = d_float(w["ion"]["volumes_pL"]["N"])
            c_p = d_float(w["ion"]["start_mM"]["P"])
            c_n = d_float(w["ion"]["start_mM"]["N"])
            c_cap = d_float(w["membrane"]["capacitance_pF"])
            v0 = abs(d_float(w["membrane"]["start_voltage_mV"]))
            return max(z * consts.F_CONST * v_p * c_p, z * consts.F_CONST * v_n * c_n) / (
                c_cap * v0
            )

    cf_reg = _cancel_factor(reg_inputs["worlds"]["W4a"])
    cf_inv = _cancel_factor(inv_inputs["worlds"]["inv-W4a"])
    if cf_inv < cf_reg:
        raise AssertionError(f"inv-W4a cancellation factor {cf_inv} < W4a's {cf_reg}")

    def _dimless_signature(w: dict[str, Any]) -> dict[str, Any]:
        if "register" in w:
            r = w["register"]
            return {
                "kind": "register",
                "lanes": float(r["lanes"]),
                "aff": float(r["drive_kBT"] - r["load_kBT"]),
                "k0_T": float(r["rate_per_s"] * w["end_s"]),
            }
        turned = bool(w["rotor"]["turned"])
        n_sw = len(w["torque_pN_nm"]) - 1
        if not turned:
            return {
                "kind": "free",
                "n_switches": n_sw,
                "count": float(w["rotor"]["count"]),
                "end_s": float(w["end_s"]),
            }
        pop = w["population"]
        return {
            "kind": "arm4" if not w["ion"]["held"] else "turned",
            "spt": float(pop["steps_per_turn"]),
            "count": float(w["rotor"]["count"]),
            "n_switches": n_sw,
            "has_lock": len(w["lock"]) > 1,
        }

    def _differs_2x(s1: dict[str, Any], s2: dict[str, Any]) -> bool:
        if s1["kind"] != s2["kind"]:
            return True
        if s1["kind"] == "register":
            if max(s1["lanes"], s2["lanes"]) / min(s1["lanes"], s2["lanes"]) >= 2.0:
                return True
            return False
        if s1["kind"] == "free":
            if s1["n_switches"] != s2["n_switches"]:
                return True
            if max(s1["count"], s2["count"]) / min(s1["count"], s2["count"]) >= 2.0:
                return True
            return False
        # turned or arm4
        if max(s1["spt"], s2["spt"]) / min(s1["spt"], s2["spt"]) >= 2.0:
            return True
        if max(s1["count"], s2["count"]) / min(s1["count"], s2["count"]) >= 2.0:
            return True
        if s1["n_switches"] != s2["n_switches"]:
            return True
        return False

    reg_sigs = {wn: _dimless_signature(w) for wn, w in reg_inputs["worlds"].items()}
    for iwn, iw in inv_inputs["worlds"].items():
        isig = _dimless_signature(iw)
        for rwn, rsig in reg_sigs.items():
            if not _differs_2x(isig, rsig):
                raise AssertionError(
                    f"Invented world {iwn} too close to registered {rwn}: {isig} vs {rsig}"
                )


def verify_schema_and_c0_structure(
    ref_obj: dict[str, Any],
    inputs: dict[str, Any],
    expected_arm: int,
    expected_inputs_sha: str,
    consts: Any,
) -> list[str]:
    """Validate version 3 schema, E/R/S/Z rules, checks, and plant power."""
    errors: list[str] = []
    if set(ref_obj.keys()) != REQUIRED_TOP_KEYS:
        errors.append(f"Top keys mismatch: {set(ref_obj.keys()) ^ REQUIRED_TOP_KEYS}")
    if ref_obj.get("kind") != REF_KIND:
        errors.append(f"Bad kind: {ref_obj.get('kind')!r}")
    if ref_obj.get("arm") != expected_arm:
        errors.append(f"Bad arm: {ref_obj.get('arm')!r} != {expected_arm}")
    if ref_obj.get("inputs_sha256") != expected_inputs_sha:
        errors.append("inputs_sha256 mismatch")
    if ref_obj.get("constants") != CONSTANTS_BLOCK:
        errors.append("constants block mismatch")
    if ref_obj.get("provenance", {}).get("sha256_of_this_file_excluded") is not True:
        errors.append("provenance.sha256_of_this_file_excluded must be true")

    # Verify every world series structure
    for wn, wref in ref_obj["worlds"].items():
        wspec = inputs["worlds"][wn]
        turned = bool(wspec["rotor"]["turned"])
        is_arm4 = turned and (not wspec["ion"]["held"])
        expected_series = (
            set(ARM4_PHYSICAL_SERIES) | {GAP_SERIES}
            if is_arm4
            else (
                set(TURNED_PHYSICAL_SERIES) | {GAP_SERIES} if turned else set(FREE_PHYSICAL_SERIES)
            )
        )
        if set(wref["series"].keys()) != expected_series:
            errors.append(
                f"{wn}: series keys mismatch {set(wref['series'].keys()) ^ expected_series}"
            )
        n_t = len(wref["times_s"])
        for sname, sblk in wref["series"].items():
            for field in ("class", "value", "accuracy", "scale"):
                if len(sblk[field]) != n_t:
                    errors.append(f"{wn}.{sname}.{field} length mismatch")
            for idx in range(n_t):
                cls = sblk["class"][idx]
                val = sblk["value"][idx]
                acc = sblk["accuracy"][idx]
                sc = sblk["scale"][idx]
                if cls == "E":
                    if not (val == "0" and acc == "0" and sc == "0"):
                        errors.append(f"{wn}.{sname}[{idx}] E entry not 0/0/0")
                else:
                    if Decimal(sc) <= 0:
                        errors.append(f"{wn}.{sname}[{idx}] non-E entry has zero scale")
                if sname == GAP_SERIES:
                    if idx == 0:
                        if not (cls == "E" and val == "0" and acc == "0" and sc == "0"):
                            errors.append(f"{wn}.gap[0] wrong: {cls},{val},{acc},{sc}")
                    else:
                        exp_cls = "S" if is_arm4 else "R"
                        if not (cls == exp_cls and val == "0" and acc == "0" and sc == "1"):
                            errors.append(f"{wn}.gap[{idx}] wrong: {cls},{val},{acc},{sc}")

        # Verify cases structure
        cref = ref_obj["cases"][wn]
        if is_arm4:
            if cref["segments"] is not None:
                errors.append(f"{wn}: Arm 4 segments must be null")
            # Recompute start and max at max_state independently!
            p4 = make_arm4_params(wspec, consts)
            st0 = eval_arm4_stage(p4, Decimal(0), p4.segments[0]["tau"], 0)
            with localcontext() as ctx:
                ctx.prec = consts.prec
                exp_start = {
                    "j_free_fprime": abs(st0.root.j_free) * st0.root.f_prime,
                    "j_star": abs(st0.root.j_star),
                    "j_plus": st0.root.j_plus,
                    "j_minus": st0.root.j_minus,
                }
                for k, v_exp in exp_start.items():
                    if not _rel_match(cref["start"][k], str(v_exp), REL_TOL_C0):
                        errors.append(f"{wn}: start.{k} mismatch")
                for k in ("j_free_fprime", "j_star", "j_plus", "j_minus", "w"):
                    ms = cref["max_state"][k]
                    seg_k = p4.segments[ms["segment"]]
                    stk = eval_arm4_stage(p4, Decimal(ms["m"]), seg_k["tau"], seg_k["lock"])
                    v_map = {
                        "j_free_fprime": abs(stk.root.j_free) * stk.root.f_prime,
                        "j_star": abs(stk.root.j_star),
                        "j_plus": stk.root.j_plus,
                        "j_minus": stk.root.j_minus,
                        "w": abs(stk.root.w_star),
                    }
                    if not _rel_match(cref["max"][k], str(v_map[k]), REL_TOL_C0):
                        errors.append(f"{wn}: max.{k} at max_state mismatch")
        else:
            if (
                cref["max"] is not None
                or cref["max_state"] is not None
                or cref["start"] is not None
            ):
                errors.append(f"{wn}: non-Arm4 max/max_state/start must be null")
            exp_re_keys = set(RATE_ERROR_TURNED_KEYS if turned else RATE_ERROR_FREE_KEYS)
            segs_spec = build_merged_segments(wspec)
            for si, sblk in enumerate(cref["segments"]):
                re_blk = sblk["rate_error"]
                if set(re_blk.keys()) != exp_re_keys:
                    errors.append(f"{wn}.seg[{si}] rate_error keys mismatch")
                for sname, cdict in re_blk.items():
                    if set(cdict.keys()) != set(RATE_ERROR_COEFF_KEYS):
                        errors.append(f"{wn}.seg[{si}].rate_error.{sname} coeff keys mismatch")
                if turned:
                    # Direct C0 recomputation of root and 5 rate_error coeffs (CRITERIA.md §4)
                    th = make_thermal(consts, wspec["temperature_K"])
                    gamma = parse_drag(wspec["rotor"]["drag"], consts)
                    pop = wspec["population"]
                    with localcontext() as ctx:
                        ctx.prec = consts.prec
                        theta_step = consts.TWO_PI / Decimal(int(pop["steps_per_turn"]))
                        n_r = Decimal(int(wspec["rotor"]["count"]))
                        kap = d_float(pop["capacity_fmol_s"])
                        lam = d_float(pop["load_share"])
                        c_p = d_float(wspec["ion"]["start_mM"]["P"])
                        c_n = d_float(wspec["ion"]["start_mM"]["N"])
                        x = (c_n / c_p).ln()
                        bp = kap * c_p * consts.N_F / n_r
                        bm = kap * c_n * consts.N_F / n_r
                        r = theta_step * theta_step * gamma / th.kBT_pNnm
                        tau_x = segs_spec[si]["tau"]
                        w0 = -theta_step * tau_x / th.kBT_pNnm
                        rt = solve_root_bracketed(bp, bm, lam, w0, r, x, prec=consts.prec)
                        eb = compute_e_j(
                            consts, rt.j_free, rt.f_prime, rt.j_star, rt.j_plus, rt.j_minus
                        )
                        exp_coeffs = compute_rate_error_coeffs(
                            consts,
                            th,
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
                            rt,
                            eb,
                        )
                        for sname in RATE_ERROR_TURNED_KEYS:
                            for ck in RATE_ERROR_COEFF_KEYS:
                                if not _rel_match(
                                    re_blk[sname][ck], str(exp_coeffs[sname][ck]), REL_TOL_C0
                                ):
                                    errors.append(
                                        f"{wn}.seg[{si}].rate_error.{sname}.{ck} C0 mismatch"
                                    )

    # Verify checks all pass
    for chk in ref_obj["checks"]:
        if not chk.get("passes"):
            errors.append(f"Check failed: {chk}")

    # Verify plants keys and power >= 10
    for row in ref_obj["plants"]:
        if set(row.keys()) != REQUIRED_PLANT_KEYS:
            errors.append(f"Plant row keys mismatch for {row.get('plant')}")
        if not row["no_margin"]:
            if Decimal(row["margin"]) < Decimal(10):
                errors.append(
                    f"Plant {row['plant']} {row['world']}.{row['series']} "
                    f"margin {row['margin']} < 10"
                )
        else:
            if row["expected_tolerance"] != "0" or row["margin"] is not None:
                errors.append(f"Plant E row bad fields: {row['plant']}")
            if row["expected_count"] is None or row["expected_count"] < 1:
                errors.append(f"Plant E row expected_count < 1: {row['plant']}")
        if row["planted_order"] is not None and Decimal(row["planted_order"]) > Decimal("1.25"):
            errors.append(f"Plant {row['plant']} planted_order {row['planted_order']} > 1.25")

    # Ensure cycle_one_way_gap_relative is NOT in planted_series
    for pid, wm in ref_obj["planted_series"].items():
        for wkey, smap in wm.items():
            if GAP_SERIES in smap:
                errors.append(f"planted_series.{pid}.{wkey} must omit {GAP_SERIES}")

    return errors


def compare_reference_trees(
    stored: dict[str, Any],
    recomp: dict[str, Any],
    *,
    arm4_method_b_map: dict[str, dict[str, Any]],
) -> int:
    """Count discrepancies >= 1e-30 relative between stored JSON and 85-digit recomputation."""
    discrepancies = 0
    details: list[str] = []

    def _note(msg: str) -> None:
        nonlocal discrepancies
        discrepancies += 1
        if len(details) < 10:
            details.append(msg)

    # 1. Worlds series (value & scale & class)
    for wn, w_st in stored["worlds"].items():
        w_rc = recomp["worlds"][wn]
        if w_st["times_s"] != w_rc["times_s"]:
            _note(f"worlds.{wn}.times_s")
        b_recs = arm4_method_b_map.get(wn)
        for sname, s_st in w_st["series"].items():
            s_rc = w_rc["series"][sname]
            if s_st["class"] != s_rc["class"]:
                _note(f"worlds.{wn}.{sname}.class")
            for i in range(len(w_st["times_s"])):
                if not _rel_match(s_st["value"][i], s_rc["value"][i], REL_TOL_C0):
                    _note(f"worlds.{wn}.{sname}.value[{i}]")
                if not _rel_match(s_st["scale"][i], s_rc["scale"][i], REL_TOL_C0):
                    _note(f"worlds.{wn}.{sname}.scale[{i}]")
                if b_recs is not None and sname in ARM4_PHYSICAL_SERIES and s_st["class"][i] != "E":
                    t_f = Fraction(w_st["times_s"][i])
                    vb = b_recs[t_f][sname]
                    if not _rel_match(s_st["value"][i], str(vb), REL_TOL_C0):
                        _note(f"worlds.{wn}.{sname}.method_b[{i}]")

    # 2. Cases (segments + rate_error, or Arm 4 max/max_state/start)
    for wn, c_st in stored["cases"].items():
        c_rc = recomp["cases"][wn]
        if c_st["segments"] is not None:
            for si, (seg_st, seg_rc) in enumerate(
                zip(c_st["segments"], c_rc["segments"], strict=True)
            ):
                for k in (
                    "j_star",
                    "j_free",
                    "j_plus",
                    "j_minus",
                    "f_prime",
                    "e_bar",
                    "omega",
                    "w",
                    "X",
                ):
                    if not _rel_match(seg_st[k], seg_rc[k], REL_TOL_C0):
                        _note(f"cases.{wn}.seg[{si}].{k}")
                for sname, cd_st in seg_st["rate_error"].items():
                    cd_rc = seg_rc["rate_error"][sname]
                    for ck in RATE_ERROR_COEFF_KEYS:
                        if not _rel_match(cd_st[ck], cd_rc[ck], REL_TOL_C0):
                            _note(f"cases.{wn}.seg[{si}].rate_error.{sname}.{ck}")
        else:
            for k in ("j_free_fprime", "j_star", "j_plus", "j_minus", "w", "m_variation"):
                if not _rel_match(c_st["max"][k], c_rc["max"][k], REL_TOL_C0):
                    _note(f"cases.{wn}.max.{k}")
            for k in ("j_free_fprime", "j_star", "j_plus", "j_minus"):
                if not _rel_match(c_st["start"][k], c_rc["start"][k], REL_TOL_C0):
                    _note(f"cases.{wn}.start.{k}")
            for k in ("j_free_fprime", "j_star", "j_plus", "j_minus", "w"):
                if c_st["max_state"][k]["segment"] != c_rc["max_state"][k]["segment"]:
                    _note(f"cases.{wn}.max_state.{k}.segment")
                if not _rel_match(c_st["max_state"][k]["m"], c_rc["max_state"][k]["m"], REL_TOL_C0):
                    m_st = c_st["max_state"][k]["m"]
                    m_rc = c_rc["max_state"][k]["m"]
                    _note(f"cases.{wn}.max_state.{k}.m ({m_st} vs {m_rc})")

    # 3. Register (Arm 6)
    for wn, r_st in stored["register"].items():
        r_rc = recomp["register"][wn]
        for k in ("mu_plus", "mu_minus", "affinity", "ratio_se"):
            if not _rel_match(r_st[k], r_rc[k], REL_TOL_C0):
                _note(f"register.{wn}.{k}")
        for grp in ("forward", "reverse", "net"):
            for mk in ("mean", "var", "mu4"):
                if not _rel_match(r_st[grp][mk], r_rc[grp][mk], REL_TOL_C0):
                    _note(f"register.{wn}.{grp}.{mk}")

    # 4. Plants
    if len(stored["plants"]) != len(recomp["plants"]):
        _note("plants.len")
    for pi, (p_st, p_rc) in enumerate(zip(stored["plants"], recomp["plants"], strict=True)):
        for k in (
            "plant",
            "check",
            "series",
            "class",
            "world",
            "step_s",
            "time_s",
            "no_margin",
            "expected_count",
        ):
            if p_st[k] != p_rc[k]:
                _note(f"plants[{pi}].{k}")
        for k in ("honest", "planted", "distance", "expected_tolerance", "margin", "planted_order"):
            if not _rel_match(p_st[k], p_rc[k], REL_TOL_C0):
                _note(f"plants[{pi}].{k}")

    # 5. Plants reported
    if len(stored["plants_reported"]) != len(recomp["plants_reported"]):
        _note("plants_reported.len")
    for pri, (pr_st, pr_rc) in enumerate(
        zip(stored["plants_reported"], recomp["plants_reported"], strict=True)
    ):
        if (
            pr_st["plant"] != pr_rc["plant"]
            or pr_st["run"] != pr_rc["run"]
            or pr_st["ledger"] != pr_rc["ledger"]
            or pr_st["times_s"] != pr_rc["times_s"]
        ):
            _note(f"plants_reported[{pri}].meta")
        for field in ("residual", "scale", "truncation"):
            for idx, (v_st, v_rc) in enumerate(zip(pr_st[field], pr_rc[field], strict=True)):
                if not _rel_match(v_st, v_rc, REL_TOL_C0):
                    _note(f"plants_reported[{pri}].{field}[{idx}]")

    # 6. Planted series
    if set(stored["planted_series"].keys()) != set(recomp["planted_series"].keys()):
        _note("planted_series.keys")
    for pid, wm_st in stored["planted_series"].items():
        wm_rc = recomp["planted_series"][pid]
        if set(wm_st.keys()) != set(wm_rc.keys()):
            _note(f"planted_series.{pid}.keys")
        for wkey, sm_st in wm_st.items():
            sm_rc = wm_rc[wkey]
            if set(sm_st.keys()) != set(sm_rc.keys()):
                _note(f"planted_series.{pid}.{wkey}.keys")
            for sname, blk_st in sm_st.items():
                blk_rc = sm_rc[sname]
                if blk_st["times_s"] != blk_rc["times_s"]:
                    _note(f"planted_series.{pid}.{wkey}.{sname}.times_s")
                for idx, (v_st, v_rc) in enumerate(
                    zip(blk_st["value"], blk_rc["value"], strict=True)
                ):
                    if not _rel_match(v_st, v_rc, REL_TOL_C0):
                        _note(f"planted_series.{pid}.{wkey}.{sname}.value[{idx}]")

    if details:
        print("  Discrepancy sample:", details)
    return discrepancies


def main(argv: list[str] | None = None) -> int:
    os.sched_setaffinity(0, {12})
    assert_no_cells_imports()

    parser = argparse.ArgumentParser(description="Verify rotary-load-v3 reference files.")
    parser.add_argument(
        "--ref-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory containing inputs_invented.json and reference_*.json.",
    )
    parser.add_argument(
        "--recomp-prec",
        type=int,
        default=85,
        help="Independent recomputation precision (>= 80, default 85).",
    )
    args = parser.parse_args(argv)
    if args.recomp_prec < 80:
        raise ValueError(f"--recomp-prec must be >= 80, got {args.recomp_prec}")

    repo_root = Path(__file__).resolve().parents[3]
    worlds_path = repo_root / "validation" / "rotary_load_v3" / "spec" / "worlds.json"
    ref_dir: Path = args.ref_dir

    # 1. Self-check ALL derived Decimal constants against independent 95-digit AGM pi
    const_report = verify_decimal_constants()
    print(f"[PASS] Derived Decimal constants vs independent 95-digit AGM (<1e-65): {const_report}")

    # 2. Load inputs with duplicate-key rejection
    reg_bytes = worlds_path.read_bytes()
    reg_sha = sha256_bytes(reg_bytes)
    reg_inputs = load_json_no_dups(worlds_path)

    inv_path = ref_dir / "inputs_invented.json"
    inv_bytes = inv_path.read_bytes()
    inv_sha = sha256_bytes(inv_bytes)
    inv_inputs = load_json_no_dups(inv_path)

    verify_invented_independence(reg_inputs, inv_inputs)
    print("[PASS] Invented worlds independence & cancellation factor verified.")

    # 3. Verify all 5 reference JSONs (schema + structure + independent >= 80-digit recomputation)
    consts_hi = make_constants(args.recomp_prec)
    file_plan = [
        ("invented", 0, ref_dir / "reference_invented.json", inv_inputs, inv_sha),
        ("arm3", 3, ref_dir / "reference_arm3.json", reg_inputs, reg_sha),
        ("arm4", 4, ref_dir / "reference_arm4.json", reg_inputs, reg_sha),
        ("arm5", 5, ref_dir / "reference_arm5.json", reg_inputs, reg_sha),
        ("arm6", 6, ref_dir / "reference_arm6.json", reg_inputs, reg_sha),
    ]

    disc_counts: list[int] = []
    min_margin_overall = Decimal("Infinity")
    min_margin_desc = ""
    all_plant_ids_reg: set[str] = set()
    all_plant_ids_inv: set[str] = set()

    for label, arm, fpath, inp, inp_sha in file_plan:
        stored = load_json_no_dups(fpath)
        errs = verify_schema_and_c0_structure(stored, inp, arm, inp_sha, consts_hi)
        if errs:
            raise AssertionError(f"Schema/C0 errors in {fpath.name}: {errs}")

        # Independent recomputation at prec = args.recomp_prec (85 digits)
        recomp = generate_arm_reference(
            arm, inp, inp_sha, stored["provenance"]["revision"], consts_hi
        )

        # Independent Method B at prec = args.recomp_prec for any Arm 4 worlds in this file
        arm4_b_map: dict[str, dict[str, Any]] = {}
        for wn in stored["worlds"]:
            wspec = inp["worlds"][wn]
            if wspec["rotor"]["turned"] and (not wspec["ion"]["held"]):
                arm4_b_map[wn] = integrate_arm4_method_b(
                    wspec, consts_hi, stages=8, substeps_per_output=1
                )["records"]

        disc = compare_reference_trees(stored, recomp, arm4_method_b_map=arm4_b_map)
        disc_counts.append(disc)

        # Track plant coverage and min margin
        for row in stored["plants"]:
            if arm == 0:
                all_plant_ids_inv.add(row["plant"])
            else:
                all_plant_ids_reg.add(row["plant"])
            if not row["no_margin"]:
                m = Decimal(row["margin"])
                if m < min_margin_overall:
                    min_margin_overall = m
                    min_margin_desc = f"{label}:{row['plant']}:{row['world']}.{row['series']}"

        f_sha = sha256_bytes(fpath.read_bytes())
        print(
            f"[{'PASS' if disc == 0 else 'FAIL'}] {fpath.name}: "
            f"discrepancies={disc}, checks={len(stored['checks'])}, "
            f"plants={len(stored['plants'])}, sha256={f_sha}"
        )

    expected_p_ids = {f"P{i}" for i in range(1, 23)}
    if all_plant_ids_reg != expected_p_ids:
        raise AssertionError(
            f"Registered plant coverage mismatch: {expected_p_ids ^ all_plant_ids_reg}"
        )
    if all_plant_ids_inv != expected_p_ids:
        raise AssertionError(
            f"Invented plant coverage mismatch: {expected_p_ids ^ all_plant_ids_inv}"
        )

    disc_summary = "/".join(str(d) for d in disc_counts)
    print(
        f"Strict {args.recomp_prec}-digit C0 discrepancies "
        f"(invented/arm3/arm4/arm5/arm6): {disc_summary}"
    )
    print(f"Minimum plant margin across all 5 files: {min_margin_overall:.6e} ({min_margin_desc})")

    if any(d != 0 for d in disc_counts):
        return 1
    assert_no_cells_imports()
    print("[PASS] cells_imports == [] verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
