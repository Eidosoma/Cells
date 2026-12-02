"""Core scoring engine for ``rotary-load-v3`` (Arms 3-6, M1/M2, P1-P22, Retry, Verdicts)."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any

from .c0 import C0Result, verify_reference_file
from .math_v3 import (
    CALC_PREC,
    CEILING_CONSTANTS,
    LN2_DEC,
    N_F,
    U_DEC,
    EngineConstants,
    arm6_eb_coeffs,
    compute_e_j,
    compute_held_drive_r_tolerance,
    dec_from_float,
    dec_from_str,
    exact_step_count,
    expected_series_for_world,
    float_bits_equal,
    is_zero_either_sign,
    merged_schedule_segments,
    precompute_held_drive_segment_data,
    structural_class,
    world_kbt_pnnm,
    world_theta_step,
)
from .plants import (
    FR61_PLANTS,
    FR62_PLANTS,
    PLANT_SPECS,
    build_plants_reported_index,
    evaluate_plant_stop_path,
    make_p10_entry,
    make_p11_entry,
    make_p12_entry,
    make_p13_entry,
    make_p15_entry,
    make_p17_entry,
    make_p18_entry,
    make_p19_entry,
    make_p20_entry,
    message_meets_m1_form,
)
from .schema import (
    EMPTY_FILE_SHA256,
    EXPECTED_UNITS_V3,
    REQUIRED_ENERGY_CHECK_KEYS,
    REQUIRED_EXECUTION_KEYS,
    REQUIRED_HOST_PATCH_KEYS,
    REQUIRED_IDS_KEYS,
    REQUIRED_LANE_INT_KEYS,
    REQUIRED_LANE_KEYS,
    REQUIRED_REFUSAL_KEYS,
    REQUIRED_RESTART_KEYS,
    REQUIRED_RUN_ENTRY_KEYS,
    REQUIRED_SOURCE_KEYS,
    REQUIRED_TABLE_KEYS,
    RETRY_OWED_KIND_V3,
    TABLE_KIND_V3,
    VALID_REFUSAL_KINDS,
    ConstantsNoteResult,
    ParsedJSON,
    StringsNoteResult,
    check_echo,
    is_finite_real,
    is_hex64,
    is_strict_bool,
    is_strict_int,
    is_strict_real,
    load_and_validate_constants_note,
    load_and_validate_strings_note,
    load_format_sample_hashes,
    parse_sha256sums,
    sha256_file,
    strict_load_json,
)

RESTART_VARIANT_RE = re.compile(r"^restart at ([0-9]+(?:\.[0-9]+)?) s$")
DEFAULT_X2_ID = "cells.execution.step_doubled_energy@1"


def _dec_log2(x: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        return x.ln() / LN2_DEC


def _match_row_index(t_arr: list[Any], t_target: float) -> tuple[str, int | None]:
    """Match registered output time ``t_target`` within 1e-12 s (CRITERIA.md §4)."""
    matches: list[int] = []
    for idx, tv in enumerate(t_arr):
        if is_finite_real(tv) and abs(float(tv) - t_target) <= 1e-12:
            matches.append(idx)
    if not matches:
        return "MISSING", None
    if len(matches) > 1:
        return "DUPLICATE", None
    return "OK", matches[0]


def _series_occurrences(
    entry: dict[str, Any],
    parsed: ParsedJSON | None,
    series_name: str,
) -> list[Any]:
    series = entry.get("series")
    if not isinstance(series, dict):
        return []
    if parsed is not None:
        return parsed.all_values(series, series_name)
    if series_name in series:
        return [series[series_name]]
    return []


def _read_leaf_from_array(
    arr: Any,
    row_idx: int,
    t_len: int,
    *,
    is_completed_honest: bool,
    is_plant: bool,
) -> tuple[str, float | None, str]:
    """Extract and validate one series leaf at ``row_idx``."""
    if not isinstance(arr, list) or len(arr) < t_len or row_idx >= len(arr):
        return "REFUSED", None, "series missing or shorter than t"
    val = arr[row_idx]
    if not is_strict_real(val):
        return "REFUSED", None, f"mistyped leaf {val!r}"
    fval = float(val)
    if not math.isfinite(fval):
        if is_completed_honest:
            return "FAIL", fval, f"non-finite leaf {fval!r} in completed honest run"
        if is_plant:
            return "UNSCORABLE", fval, f"non-finite leaf {fval!r} in plant run"
        return "REFUSED", fval, f"non-finite leaf {fval!r} in refused run"
    return "OK", fval, ""


def _check_clamp_premise_row(
    entry: dict[str, Any],
    parsed: ParsedJSON | None,
    row_idx: int,
    t_len: int,
) -> tuple[str, str]:
    """Check D453 < 0.5 clamp premise on a single row AFTER readout passed tol.

    Returns ``("PASS", "")``, ``("INCONC", reason)``, or ``("REFUSED", reason)``.
    """
    gap_occs = _series_occurrences(entry, parsed, "cycle_one_way_gap_relative")
    if not gap_occs:
        return "REFUSED", "clamp premise: cycle_one_way_gap_relative missing"

    worst = "PASS"
    reason = ""
    for arr in gap_occs:
        if not isinstance(arr, list) or len(arr) < t_len or row_idx >= len(arr):
            return "REFUSED", "clamp premise: cycle_one_way_gap_relative shorter than t"
        v = arr[row_idx]
        if not is_strict_real(v):
            return "REFUSED", f"clamp premise: cycle_one_way_gap_relative mistyped ({v!r})"
        fv = float(v)
        if not math.isfinite(fv) or fv < 0.0:
            return (
                "REFUSED",
                f"clamp premise: cycle_one_way_gap_relative={fv!r} non-finite or < 0",
            )
        if fv >= 0.5:
            worst = "INCONC"
            reason = f"clamp premise violated: cycle_one_way_gap_relative={fv} >= 0.5"
    return worst, reason


def _check_clamp_premise_arm4(
    finest_entry: dict[str, Any],
    finest_parsed: ParsedJSON | None,
    compare_times: list[float],
) -> tuple[str, str]:
    """Check D453 < 0.5 clamp premise on Arm 4 finest run across every compare_s row BEFORE max.

    Returns ``("PASS", "")``, ``("INCONC", reason)``, or ``("REFUSED", reason)``.
    """
    t_arr = finest_entry.get("t")
    if not isinstance(t_arr, list):
        return "REFUSED", "clamp premise: finest run t missing"
    t_len = len(t_arr)
    gap_occs = _series_occurrences(finest_entry, finest_parsed, "cycle_one_way_gap_relative")
    if not gap_occs:
        return "REFUSED", "clamp premise: cycle_one_way_gap_relative missing on finest run"

    row_indices: list[int] = []
    for t_out in compare_times:
        st, idx = _match_row_index(t_arr, t_out)
        if st != "OK" or idx is None:
            return "REFUSED", f"clamp premise: finest run row {t_out} {st.lower()}"
        row_indices.append(idx)

    # Check EVERY compared row BEFORE taking max (CRITERIA.md §3.2, T19).
    max_gap = 0.0
    for arr in gap_occs:
        if not isinstance(arr, list) or len(arr) < t_len:
            return "REFUSED", "clamp premise: cycle_one_way_gap_relative shorter than t"
        for t_out, ridx in zip(compare_times, row_indices, strict=True):
            v = arr[ridx]
            if not is_strict_real(v):
                return (
                    "REFUSED",
                    f"clamp premise: gap mistyped ({v!r}) at t={t_out}",
                )
            fv = float(v)
            if not math.isfinite(fv) or fv < 0.0:
                return (
                    "REFUSED",
                    f"clamp premise: gap={fv!r} non-finite or < 0 at t={t_out}",
                )
            if fv > max_gap:
                max_gap = fv

    if max_gap >= 0.5:
        return "INCONC", f"clamp premise violated: max gap={max_gap} >= 0.5"
    return "PASS", ""


def _compute_arm4_reversal_term(
    world_block: dict[str, Any],
    ref_world: dict[str, Any],
    series_name: str,
    t_last: float,
    h_finest: float,
) -> Decimal:
    """Compute 2(S_r+1) 1_{S_r>0} u C_max(t_last) for Arm 4 forward/reverse (CRITERIA.md §3.3)."""
    if series_name not in ("forward", "reverse"):
        return Decimal(0)
    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        times = ref_world["times_s"]
        nn_vals = [dec_from_str(v) for v in ref_world["series"]["n_N"]["value"]]
        time_to_idx = {Fraction(str(t)): i for i, t in enumerate(times)}
        nn_0 = nn_vals[0]
        t_last_frac = Fraction(str(t_last))
        c_max = max(
            (
                abs(nn_vals[i] - nn_0)
                for i, t in enumerate(times)
                if Fraction(str(t)) <= t_last_frac
            ),
            default=Decimal(0),
        )

        segs = merged_schedule_segments(
            world_block["torque_pN_nm"], world_block["lock"], world_block["end_s"]
        )
        h_frac = Fraction(str(h_finest))
        first_sign = 0
        reversed_flag = False
        s_r = 0

        for seg in segs:
            if seg["from_frac"] >= t_last_frac:
                break
            if seg["lock"] == 1:
                continue
            lo = seg["from_frac"]
            hi = min(seg["to_frac"], t_last_frac)
            if hi <= lo:
                continue
            i0 = time_to_idx.get(lo)
            i1 = time_to_idx.get(hi)
            if i0 is None or i1 is None:
                seg_idxs = [i for i, t in enumerate(times) if lo <= Fraction(str(t)) <= hi]
                if len(seg_idxs) < 2:
                    continue
                i0, i1 = seg_idxs[0], seg_idxs[-1]
            dm = nn_vals[i1] - nn_vals[i0]
            seg_sign = 1 if dm > 0 else (-1 if dm < 0 else 0)
            if seg_sign != 0:
                if first_sign == 0:
                    first_sign = seg_sign
                elif seg_sign != first_sign:
                    reversed_flag = True
            is_larger = (series_name == "forward" and seg_sign > 0) or (
                series_name == "reverse" and seg_sign < 0
            )
            if reversed_flag and is_larger:
                steps_seg = (hi - lo) / h_frac
                if steps_seg.denominator != 1:
                    raise ValueError("Arm 4 segment duration does not divide step")
                s_r += steps_seg.numerator

        if s_r <= 0:
            return Decimal(0)
        return Decimal(2) * Decimal(s_r + 1) * U_DEC * c_max


@dataclass
class RunOccurrence:
    """One loaded run entry occurrence from a table file."""

    run_name: str
    entry: dict[str, Any]
    parsed: ParsedJSON | None
    table_path: str
    table_arm: int | None
    is_from_retry_dir: bool
    table_faults: list[str] = field(default_factory=list)


@dataclass
class RunAssessment:
    """Validated state of one registered run across tables."""

    run_spec: dict[str, Any]
    occurrences: list[RunOccurrence] = field(default_factory=list)
    missing: bool = False
    format_sample_refused: bool = False
    departing_echo: bool = False
    departing_echo_reasons: list[str] = field(default_factory=list)
    provenance_faults: list[str] = field(default_factory=list)
    is_stop: bool = False
    stop_reason: str = ""
    checks_failed: bool = False
    refusal_kind: str | None = None
    unknown_refusal_kind: bool = False
    flags: list[str] = field(default_factory=list)
    # Plant-specific execution/patch flags:
    plant_unscorable_reasons: list[str] = field(default_factory=list)

    @property
    def has_provenance_fault(self) -> bool:
        return bool(self.provenance_faults)

    @property
    def can_judge_readouts(self) -> bool:
        return (
            bool(self.occurrences)
            and not self.missing
            and not self.format_sample_refused
            and not self.departing_echo
        )

    @property
    def is_refused_run(self) -> bool:
        if (
            self.missing
            or self.format_sample_refused
            or self.departing_echo
            or self.provenance_faults
        ):
            return True
        for occ in self.occurrences:
            if occ.entry.get("status") != "completed":
                return True
        return False

    @property
    def is_completed_honest(self) -> bool:
        if self.run_spec.get("role") == "plant":
            return False
        return bool(self.occurrences) and all(
            occ.entry.get("status") == "completed" for occ in self.occurrences
        )


def _lookup_strings_run_ids(
    strings_res: StringsNoteResult,
    run_spec: dict[str, Any],
    all_runs: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if not strings_res.data or not isinstance(strings_res.data.get("runs"), dict):
        return None
    runs_map = strings_res.data["runs"]
    rname = run_spec["name"]
    if rname in runs_map:
        return runs_map[rname]
    # Per TABLE.md §6: a retry run's entry is its world's.
    if run_spec.get("is_retry"):
        world = run_spec["world"]
        for cand in all_runs:
            if (
                cand.get("world") == world
                and cand.get("role") == "judged"
                and cand["name"] in runs_map
            ):
                return runs_map[cand["name"]]
    return None


def _assess_run(
    run_spec: dict[str, Any],
    occurrences: list[RunOccurrence],
    world_block: dict[str, Any],
    strings_res: StringsNoteResult,
    all_runs: list[dict[str, Any]],
    duplicate_record_shas: set[str],
    format_sample_hit: bool,
) -> RunAssessment:
    """Apply all §4 provenance, echo, execution, status, and stop checks to a run."""
    assess = RunAssessment(
        run_spec=run_spec,
        occurrences=occurrences,
        format_sample_refused=format_sample_hit,
    )
    if format_sample_hit:
        return assess
    if not occurrences:
        assess.missing = True
        return assess

    is_plant = run_spec.get("role") == "plant"
    is_retry = bool(run_spec.get("is_retry"))
    arm = int(run_spec["arm"])
    step_s = run_spec["step"]["s"] if isinstance(run_spec.get("step"), dict) else None
    expected_steps = exact_step_count(world_block["end_s"], step_s) if step_s is not None else None

    if len(occurrences) > 1:
        assess.provenance_faults.append(
            f"Run {run_spec['name']!r} appears {len(occurrences)} times across tables"
        )

    if not strings_res.valid:
        assess.provenance_faults.append("Strings note absent or refused")

    expected_ids = _lookup_strings_run_ids(strings_res, run_spec, all_runs)
    if strings_res.valid and expected_ids is None:
        assess.provenance_faults.append(f"Strings note has no entry for run {run_spec['name']!r}")

    for occ in occurrences:
        entry = occ.entry
        if occ.table_faults:
            assess.provenance_faults.extend(occ.table_faults)

        if is_retry and not occ.is_from_retry_dir:
            assess.provenance_faults.append(
                f"Retry run {run_spec['name']!r} found outside table-retry/"
            )

        if not isinstance(entry, dict):
            assess.provenance_faults.append("Run entry is not an object")
            continue

        # 1. Missing required keys of TABLE.md §3
        missing_k = REQUIRED_RUN_ENTRY_KEYS - set(entry.keys())
        if missing_k:
            assess.provenance_faults.append(f"Missing TABLE.md §3 keys: {sorted(missing_k)}")

        # 2. Echo check (departing echo refuses run and blocks all judging!)
        if "inputs" in entry:
            dep_reasons, type_reasons = check_echo(
                entry["inputs"], world_block, run_spec.get("plant"), step_s
            )
            if dep_reasons:
                assess.departing_echo = True
                assess.departing_echo_reasons.extend(dep_reasons)
            if type_reasons:
                assess.provenance_faults.extend(type_reasons)
        else:
            assess.departing_echo = True
            assess.departing_echo_reasons.append("inputs echo missing")

        # 3. Source provenance
        src = entry.get("source")
        if not isinstance(src, dict) or not REQUIRED_SOURCE_KEYS.issubset(src.keys()):
            assess.provenance_faults.append("source incomplete")
        else:
            if not is_strict_bool(src.get("checkout_dirty")) or src["checkout_dirty"] is not False:
                assess.provenance_faults.append(
                    f"source.checkout_dirty={src.get('checkout_dirty')!r}"
                )
            if not isinstance(src.get("snapshot"), str) or not src["snapshot"]:
                assess.provenance_faults.append("source.snapshot missing or empty")
            if src.get("snapshot_patch_sha256") != EMPTY_FILE_SHA256:
                assess.provenance_faults.append(
                    f"source.snapshot_patch_sha256="
                    f"{src.get('snapshot_patch_sha256')!r} != empty-file sha256"
                )
            if (
                strings_res.revision is not None
                and src.get("engine_revision") != strings_res.revision
            ):
                assess.provenance_faults.append(
                    f"source.engine_revision="
                    f"{src.get('engine_revision')!r} != {strings_res.revision!r}"
                )
            if not is_strict_int(src.get("blas_threads")) or src["blas_threads"] < 1:
                assess.provenance_faults.append(
                    f"source.blas_threads={src.get('blas_threads')!r} invalid"
                )
            for sk in ("python", "numpy", "scipy", "jax", "machine"):
                if not isinstance(src.get(sk), str) or not src[sk]:
                    assess.provenance_faults.append(f"source.{sk} missing or empty")

        # 4. record & record_sha256
        rec_sha = entry.get("record_sha256")
        if not is_hex64(rec_sha):
            assess.provenance_faults.append(f"record_sha256 missing or invalid: {rec_sha!r}")
        elif rec_sha in duplicate_record_shas:
            assess.provenance_faults.append(f"duplicate record_sha256 across runs: {rec_sha}")
        if not isinstance(entry.get("record"), str) or not entry["record"]:
            assess.provenance_faults.append("record path missing or empty")

        # 5. host_patch
        hp = entry.get("host_patch")
        if not is_plant:
            if hp is not None:
                assess.provenance_faults.append("host_patch present outside role plant")
        else:
            if (
                not isinstance(hp, dict)
                or set(hp.keys()) != REQUIRED_HOST_PATCH_KEYS
                or hp.get("id") != run_spec.get("plant")
                or not isinstance(hp.get("change"), str)
                or not is_hex64(hp.get("sha256"))
            ):
                assess.plant_unscorable_reasons.append(
                    f"plant host_patch missing or invalid: {hp!r}"
                )

        # 6. world, variant, plant, step_s, steps, seed, restart
        if entry.get("world") != run_spec["world"]:
            assess.provenance_faults.append(
                f"world={entry.get('world')!r} != {run_spec['world']!r}"
            )
        exp_variant = None if is_retry else run_spec.get("variant")
        if entry.get("variant") != exp_variant:
            assess.provenance_faults.append(f"variant={entry.get('variant')!r} != {exp_variant!r}")
        if entry.get("plant") != run_spec.get("plant"):
            assess.provenance_faults.append(
                f"plant={entry.get('plant')!r} != {run_spec.get('plant')!r}"
            )

        act_step = entry.get("step_s")
        if step_s is None:
            if act_step is not None:
                assess.provenance_faults.append(f"step_s={act_step!r} != null")
        else:
            if not is_finite_real(act_step) or not float_bits_equal(float(act_step), float(step_s)):
                assess.provenance_faults.append(f"step_s={act_step!r} != {step_s!r}")

        act_steps = entry.get("steps")
        if expected_steps is None:
            if act_steps is not None:
                assess.provenance_faults.append(f"steps={act_steps!r} != null")
        else:
            if not is_strict_int(act_steps) or act_steps != expected_steps:
                assess.provenance_faults.append(f"steps={act_steps!r} != {expected_steps!r}")

        exp_seed = run_spec.get("seed")
        act_seed = entry.get("seed")
        if exp_seed is None:
            if act_seed is not None:
                assess.provenance_faults.append(f"seed={act_seed!r} != null")
        else:
            if not is_strict_int(act_seed) or act_seed != exp_seed:
                assess.provenance_faults.append(f"seed={act_seed!r} != {exp_seed!r}")

        # restart
        act_rst = entry.get("restart")
        rst_match = RESTART_VARIANT_RE.match(exp_variant) if isinstance(exp_variant, str) else None
        if rst_match is None:
            if act_rst is not None:
                assess.provenance_faults.append(f"restart={act_rst!r} != null")
        else:
            exp_rt = float(rst_match.group(1))
            exp_ri = exact_step_count(exp_rt, step_s) if step_s is not None else None
            if (
                not isinstance(act_rst, dict)
                or set(act_rst.keys()) != REQUIRED_RESTART_KEYS
                or not is_finite_real(act_rst.get("time_s"))
                or not float_bits_equal(float(act_rst["time_s"]), exp_rt)
                or not is_strict_int(act_rst.get("step_index"))
                or act_rst["step_index"] != exp_ri
                or not isinstance(act_rst.get("through"), str)
                or not act_rst["through"]
            ):
                assess.provenance_faults.append(f"restart departing: {act_rst!r}")

        # 7. ids
        act_ids = entry.get("ids")
        if expected_ids is not None:
            if not isinstance(act_ids, dict) or set(act_ids.keys()) != REQUIRED_IDS_KEYS:
                assess.provenance_faults.append("ids layout departing")
            elif act_ids != expected_ids:
                assess.provenance_faults.append(f"ids departing: {act_ids!r} != {expected_ids!r}")

        # 8. execution (CRITERIA.md §4, §6)
        act_ex = entry.get("execution")
        exec_faults: list[str] = []
        if not isinstance(act_ex, dict) or set(act_ex.keys()) != REQUIRED_EXECUTION_KEYS:
            exec_faults.append(f"execution keys invalid: {act_ex!r}")
        else:
            exp_mtol = (
                world_block.get("execution", {}).get("material_tolerance_fmol")
                if arm in (3, 4, 5)
                else None
            )
            act_mtol = act_ex.get("material_tolerance_fmol")
            if exp_mtol is None:
                if act_mtol is not None:
                    exec_faults.append(f"material_tolerance_fmol={act_mtol!r} != null")
            else:
                if not is_finite_real(act_mtol) or not float_bits_equal(
                    float(act_mtol), float(exp_mtol)
                ):
                    exec_faults.append(f"material_tolerance_fmol={act_mtol!r} != {exp_mtol!r}")

            exp_ec = run_spec.get("energy_check")
            act_ec = act_ex.get("energy_check")
            if exp_ec is None:
                if act_ec is not None:
                    exec_faults.append(f"energy_check={act_ec!r} != null")
            else:
                exp_x2_id = strings_res.x2_id or DEFAULT_X2_ID
                exp_cap = float(exp_ec["cap"])
                if not isinstance(act_ec, dict) or set(act_ec.keys()) != REQUIRED_ENERGY_CHECK_KEYS:
                    exec_faults.append(f"energy_check keys invalid: {act_ec!r}")
                else:
                    if act_ec.get("id") != exp_x2_id:
                        exec_faults.append(f"energy_check.id={act_ec.get('id')!r} != {exp_x2_id!r}")
                    if not is_finite_real(act_ec.get("cap")) or not float_bits_equal(
                        float(act_ec["cap"]), exp_cap
                    ):
                        exec_faults.append(f"energy_check.cap={act_ec.get('cap')!r} != {exp_cap!r}")
                    if not isinstance(act_ec.get("other"), dict) or act_ec["other"] != {}:
                        exec_faults.append(f"energy_check.other={act_ec.get('other')!r} != {{}}")

        if exec_faults:
            if is_plant:
                assess.plant_unscorable_reasons.extend(exec_faults)
            else:
                assess.provenance_faults.extend(exec_faults)

        # 9. t strictly increasing
        t_arr = entry.get("t")
        if not isinstance(t_arr, list):
            assess.provenance_faults.append("t is not a list")
        else:
            prev_t: float | None = None
            for i, tv in enumerate(t_arr):
                if not is_finite_real(tv):
                    assess.provenance_faults.append(f"t[{i}]={tv!r} non-finite or mistyped")
                    break
                fv = float(tv)
                if prev_t is not None and fv <= prev_t:
                    assess.provenance_faults.append(
                        f"t not strictly increasing at index {i}: {prev_t} >= {fv}"
                    )
                    break
                prev_t = fv

        # 10. status / refusal / stop / checks (CRITERIA.md §3.6, §3.7, §4)
        status = entry.get("status")
        ref = entry.get("refusal")
        if status == "completed":
            if ref is not None:
                assess.provenance_faults.append("completed run carries non-null refusal")
            # Check engine's own `checks` block on completed honest run (CRITERIA.md §3.7)
            checks = entry.get("checks")
            if not is_plant and isinstance(checks, dict):
                for ck, cv in checks.items():
                    if not isinstance(cv, dict):
                        continue
                    rv = cv.get("residual")
                    tv = cv.get("tolerance")
                    if (
                        not is_finite_real(rv)
                        or not is_finite_real(tv)
                        or abs(float(rv)) > float(tv)
                    ):
                        assess.checks_failed = True
                        assess.stop_reason = (
                            f"completed run checks[{ck!r}] failed: "
                            f"residual={rv!r}, tolerance={tv!r}"
                        )
        elif status == "refused":
            if not isinstance(ref, dict) or set(ref.keys()) != REQUIRED_REFUSAL_KEYS:
                assess.provenance_faults.append("refused run missing valid refusal object")
            else:
                rkind = ref.get("kind")
                rmsg = ref.get("message")
                assess.refusal_kind = rkind if isinstance(rkind, str) else None
                if rkind not in VALID_REFUSAL_KINDS:
                    assess.unknown_refusal_kind = True
                    assess.flags.append(f"refusal.kind outside four valid kinds: {rkind!r}")
                meets_m1 = isinstance(rmsg, str) and message_meets_m1_form(
                    rmsg, strings_res.ledgers
                )
                if rkind == "check" or meets_m1:
                    assess.is_stop = True
                    assess.stop_reason = f"stopped (kind={rkind!r}, meets_m1={meets_m1}): {rmsg!r}"
        else:
            assess.provenance_faults.append(f"invalid status: {status!r}")

    return assess


def _score_held_drive_run(
    assess: RunAssessment,
    world_block: dict[str, Any],
    ref_world: dict[str, Any] | None,
    ref_case: dict[str, Any] | None,
    constants: EngineConstants,
    *,
    is_plant: bool = False,
    series_filter: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Score Arms 3 and 5 entries (C3.1, C3.2, C5.1, C5.2) for one run."""
    entries: list[dict[str, Any]] = []
    if not assess.can_judge_readouts:
        return entries

    run_spec = assess.run_spec
    run_name = run_spec["name"]
    arm = int(run_spec["arm"])
    step_s = float(run_spec["step"]["s"])
    outputs_s: list[float] = [float(x) for x in world_block["outputs_s"]]
    all_series = expected_series_for_world(world_block, arm)
    if series_filter is not None:
        all_series = [s for s in all_series if s in series_filter]
    check_r = "C3.1" if arm == 3 else "C5.1"
    check_e = "C3.2" if arm == 3 else "C5.2"
    is_completed_honest = assess.is_completed_honest

    ref_times_map: dict[Fraction, int] = {}
    if isinstance(ref_world, dict) and isinstance(ref_world.get("times_s"), list):
        ref_times_map = {Fraction(str(t)): i for i, t in enumerate(ref_world["times_s"])}

    segs_world = merged_schedule_segments(
        world_block["torque_pN_nm"], world_block["lock"], world_block["end_s"]
    )
    precomp = (
        precompute_held_drive_segment_data(world_block, ref_case, constants)
        if ref_case is not None
        else None
    )

    for occ in assess.occurrences:
        entry = occ.entry
        t_arr = entry.get("t")
        if not isinstance(t_arr, list):
            continue
        t_len = len(t_arr)

        # Evaluate E structural zeros & R entries at every output on the run's grid.
        for sname in all_series:
            s_occs = _series_occurrences(entry, occ.parsed, sname)
            if not s_occs:
                s_occs = [None]
            for t_out in outputs_s:
                if exact_step_count(t_out, step_s) is None:
                    continue
                cls = structural_class(world_block, arm, sname, t_out, segments=segs_world)
                row_status, row_idx = _match_row_index(t_arr, t_out)

                if cls == "E":
                    # Structural zero of either sign (C3.2 / C5.2) — needs NO reference!
                    if row_status != "OK" or row_idx is None:
                        entries.append(
                            {
                                "run": run_name,
                                "world": run_spec["world"],
                                "arm": arm,
                                "check": check_e,
                                "series": sname,
                                "time_s": t_out,
                                "class": "E",
                                "verdict": "REFUSED",
                                "reason": f"row {t_out} {row_status.lower()}",
                            }
                        )
                        continue
                    for arr in s_occs:
                        lst, fval, lreason = _read_leaf_from_array(
                            arr,
                            row_idx,
                            t_len,
                            is_completed_honest=is_completed_honest,
                            is_plant=is_plant,
                        )
                        if lst != "OK" or fval is None:
                            entries.append(
                                {
                                    "run": run_name,
                                    "world": run_spec["world"],
                                    "arm": arm,
                                    "check": check_e,
                                    "series": sname,
                                    "time_s": t_out,
                                    "class": "E",
                                    "verdict": lst,
                                    "statistic": str(fval),
                                    "tolerance": "0",
                                    "reason": lreason,
                                }
                            )
                            continue
                        ok_z = is_zero_either_sign(fval)
                        entries.append(
                            {
                                "run": run_name,
                                "world": run_spec["world"],
                                "arm": arm,
                                "check": check_e,
                                "series": sname,
                                "time_s": t_out,
                                "class": "E",
                                "verdict": "PASS" if ok_z else "FAIL",
                                "statistic": repr(fval),
                                "tolerance": "0",
                                "reason": "" if ok_z else f"structural zero nonzero: {fval!r}",
                            }
                        )
                    continue

                # Class R (C3.1 / C5.1) — needs accepted reference!
                if ref_world is None or ref_case is None:
                    continue
                t_frac = Fraction(str(t_out))
                if t_frac not in ref_times_map or sname not in ref_world.get("series", {}):
                    continue
                r_idx = ref_times_map[t_frac]
                ref_s = ref_world["series"][sname]
                y_ref = dec_from_str(ref_s["value"][r_idx])
                a_ref = dec_from_str(ref_s["accuracy"][r_idx])
                s_ref = dec_from_str(ref_s["scale"][r_idx])
                tol = compute_held_drive_r_tolerance(
                    world_block,
                    ref_case,
                    sname,
                    t_out,
                    step_s,
                    s_ref,
                    a_ref,
                    constants,
                    precomputed=precomp,
                )

                if row_status != "OK" or row_idx is None:
                    entries.append(
                        {
                            "run": run_name,
                            "world": run_spec["world"],
                            "arm": arm,
                            "check": check_r,
                            "series": sname,
                            "time_s": t_out,
                            "class": "R",
                            "verdict": "REFUSED",
                            "tolerance": str(tol),
                            "reason": f"row {t_out} {row_status.lower()}",
                        }
                    )
                    continue

                for arr in s_occs:
                    lst, fval, lreason = _read_leaf_from_array(
                        arr,
                        row_idx,
                        t_len,
                        is_completed_honest=is_completed_honest,
                        is_plant=is_plant,
                    )
                    if lst != "OK" or fval is None:
                        entries.append(
                            {
                                "run": run_name,
                                "world": run_spec["world"],
                                "arm": arm,
                                "check": check_r,
                                "series": sname,
                                "time_s": t_out,
                                "class": "R",
                                "verdict": lst,
                                "statistic": str(fval),
                                "tolerance": str(tol),
                                "reason": lreason,
                            }
                        )
                        continue
                    with localcontext() as ctx:
                        ctx.prec = CALC_PREC
                        err = abs(dec_from_float(fval) - y_ref)
                        ratio = err / tol if tol > 0 else None
                    # Evaluate |y_run - y_ref| <= e_y(t) FIRST! (FAIL dominates clamp premise!)
                    if err > tol:
                        verdict = "FAIL"
                        reason = f"|err|={err} > tol={tol}"
                    elif sname in ("forward", "reverse") and t_frac > 0:
                        verdict, reason = _check_clamp_premise_row(
                            entry, occ.parsed, row_idx, t_len
                        )
                    else:
                        verdict = "PASS"
                        reason = ""
                    entries.append(
                        {
                            "run": run_name,
                            "world": run_spec["world"],
                            "arm": arm,
                            "check": check_r,
                            "series": sname,
                            "time_s": t_out,
                            "class": "R",
                            "verdict": verdict,
                            "statistic": str(err),
                            "tolerance": str(tol),
                            "ratio": str(ratio) if ratio is not None else None,
                            "reason": reason,
                        }
                    )

        # Arm 5 C5.2: Free rotor zero-torque residence bit-for-bit equality (needs NO reference!).
        if arm == 5 and not world_block["rotor"]["turned"]:
            segs = merged_schedule_segments(
                world_block["torque_pN_nm"], world_block["lock"], world_block["end_s"]
            )
            eq_series = [
                s
                for s in ("theta", "drag_heat", "external_work")
                if series_filter is None or s in series_filter
            ]
            for seg in segs:
                if float(seg["torque"]) != 0.0:
                    continue
                seg_outputs = [
                    t_out
                    for t_out in outputs_s
                    if seg["from_frac"] <= Fraction(str(t_out)) <= seg["to_frac"]
                    and exact_step_count(t_out, step_s) is not None
                ]
                if len(seg_outputs) < 2:
                    continue
                t_first = seg_outputs[0]
                st0, idx0 = _match_row_index(t_arr, t_first)
                for sname in eq_series:
                    s_occs = _series_occurrences(entry, occ.parsed, sname) or [None]
                    for t_out in seg_outputs[1:]:
                        st1, idx1 = _match_row_index(t_arr, t_out)
                        if st0 != "OK" or st1 != "OK" or idx0 is None or idx1 is None:
                            entries.append(
                                {
                                    "run": run_name,
                                    "world": run_spec["world"],
                                    "arm": arm,
                                    "check": "C5.2",
                                    "series": f"{sname}@zero_torque_hold",
                                    "time_s": t_out,
                                    "class": "E",
                                    "verdict": "REFUSED",
                                    "reason": "missing or duplicate residence row",
                                }
                            )
                            continue
                        for arr in s_occs:
                            l0, v0, r0 = _read_leaf_from_array(
                                arr,
                                idx0,
                                t_len,
                                is_completed_honest=is_completed_honest,
                                is_plant=is_plant,
                            )
                            l1, v1, r1 = _read_leaf_from_array(
                                arr,
                                idx1,
                                t_len,
                                is_completed_honest=is_completed_honest,
                                is_plant=is_plant,
                            )
                            if l0 != "OK" or l1 != "OK" or v0 is None or v1 is None:
                                vrd = (
                                    "FAIL"
                                    if "FAIL" in (l0, l1)
                                    else ("UNSCORABLE" if "UNSCORABLE" in (l0, l1) else "REFUSED")
                                )
                                entries.append(
                                    {
                                        "run": run_name,
                                        "world": run_spec["world"],
                                        "arm": arm,
                                        "check": "C5.2",
                                        "series": f"{sname}@zero_torque_hold",
                                        "time_s": t_out,
                                        "class": "E",
                                        "verdict": vrd,
                                        "reason": r0 or r1,
                                    }
                                )
                                continue
                            same = float_bits_equal(v0, v1)
                            entries.append(
                                {
                                    "run": run_name,
                                    "world": run_spec["world"],
                                    "arm": arm,
                                    "check": "C5.2",
                                    "series": f"{sname}@zero_torque_hold",
                                    "time_s": t_out,
                                    "class": "E",
                                    "verdict": "PASS" if same else "FAIL",
                                    "statistic": repr(v1 - v0),
                                    "tolerance": "0",
                                    "reason": "" if same else f"not bit-equal to t={t_first}",
                                }
                            )
    return entries


def _score_arm4_single_run(
    assess: RunAssessment,
    world_block: dict[str, Any],
    ref_world: dict[str, Any] | None,
    ref_case: dict[str, Any] | None,
    constants: EngineConstants,
    *,
    is_plant: bool = False,
) -> list[dict[str, Any]]:
    """Score Arm 4 single-run checks: C4.2 (identities & starts) and C4.3 (zeros & lock)."""
    entries: list[dict[str, Any]] = []
    if not assess.can_judge_readouts:
        return entries

    run_spec = assess.run_spec
    run_name = run_spec["name"]
    world_name = run_spec["world"]
    step_s = float(run_spec["step"]["s"])
    outputs_s: list[float] = [float(x) for x in world_block["outputs_s"]]
    all_series = expected_series_for_world(world_block, 4)
    is_completed_honest = assess.is_completed_honest

    ion = world_block["ion"]
    mem = world_block["membrane"]
    pop = world_block["population"]
    rot = world_block["rotor"]

    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        vp = dec_from_float(ion["volumes_pL"]["P"])
        vn = dec_from_float(ion["volumes_pL"]["N"])
        cp0 = dec_from_float(ion["start_mM"]["P"])
        cn0 = dec_from_float(ion["start_mM"]["N"])
        np0_decl = vp * cp0
        nn0_decl = vn * cn0
        v0_decl = dec_from_float(mem["start_voltage_mV"])
        theta_step = world_theta_step(int(pop["steps_per_turn"]))
        nr = Decimal(int(rot["count"]))
        kbt = world_kbt_pnnm(world_block["temperature_K"])
        k4 = constants.k4

    ref_times_map: dict[Fraction, int] = {}
    if isinstance(ref_world, dict) and isinstance(ref_world.get("times_s"), list):
        ref_times_map = {Fraction(str(t)): i for i, t in enumerate(ref_world["times_s"])}

    # Reference maxima for turns and rotor_energy identities
    e_j_max: Decimal | None = None
    w_max: Decimal | None = None
    s_m_total: Decimal | None = None
    e_j_start: Decimal | None = None
    if isinstance(ref_case, dict):
        mx = ref_case.get("max")
        st = ref_case.get("start")
        if isinstance(mx, dict):
            e_j_max = compute_e_j(
                dec_from_str(mx["j_free_fprime"]),
                dec_from_str(mx["j_star"]),
                dec_from_str(mx["j_plus"]),
                dec_from_str(mx["j_minus"]),
                constants,
            )
            w_max = dec_from_str(mx["w"])
            s_m_total = dec_from_str(mx["m_variation"])
        if isinstance(st, dict):
            e_j_start = compute_e_j(
                dec_from_str(st["j_free_fprime"]),
                dec_from_str(st["j_star"]),
                dec_from_str(st["j_plus"]),
                dec_from_str(st["j_minus"]),
                constants,
            )

    segs = merged_schedule_segments(
        world_block["torque_pN_nm"], world_block["lock"], world_block["end_s"]
    )

    for occ in assess.occurrences:
        entry = occ.entry
        t_arr = entry.get("t")
        if not isinstance(t_arr, list):
            continue
        t_len = len(t_arr)

        # 1. C4.3 structural zeros (needs NO reference!)
        for sname in all_series:
            s_occs = _series_occurrences(entry, occ.parsed, sname) or [None]
            for t_out in outputs_s:
                if exact_step_count(t_out, step_s) is None:
                    continue
                if structural_class(world_block, 4, sname, t_out) != "E":
                    continue
                rst, ridx = _match_row_index(t_arr, t_out)
                if rst != "OK" or ridx is None:
                    entries.append(
                        {
                            "run": run_name,
                            "world": world_name,
                            "arm": 4,
                            "check": "C4.3",
                            "series": sname,
                            "time_s": t_out,
                            "class": "E",
                            "verdict": "REFUSED",
                            "reason": f"row {t_out} {rst.lower()}",
                        }
                    )
                    continue
                for arr in s_occs:
                    lst, fval, lreason = _read_leaf_from_array(
                        arr,
                        ridx,
                        t_len,
                        is_completed_honest=is_completed_honest,
                        is_plant=is_plant,
                    )
                    if lst != "OK" or fval is None:
                        entries.append(
                            {
                                "run": run_name,
                                "world": world_name,
                                "arm": 4,
                                "check": "C4.3",
                                "series": sname,
                                "time_s": t_out,
                                "class": "E",
                                "verdict": lst,
                                "reason": lreason,
                            }
                        )
                        continue
                    ok_z = is_zero_either_sign(fval)
                    entries.append(
                        {
                            "run": run_name,
                            "world": world_name,
                            "arm": 4,
                            "check": "C4.3",
                            "series": sname,
                            "time_s": t_out,
                            "class": "E",
                            "verdict": "PASS" if ok_z else "FAIL",
                            "statistic": repr(fval),
                            "tolerance": "0",
                            "reason": "" if ok_z else f"structural zero nonzero: {fval!r}",
                        }
                    )

        # 2. C4.3 lock bit-for-bit (all series except omega, gap included; no ref needed)
        lock_series = [s for s in all_series if s != "omega"]
        for seg in segs:
            if seg["lock"] != 1:
                continue
            t_lock = seg["from_s"]
            t_unlock = seg["to_s"]
            st_l, idx_l = _match_row_index(t_arr, t_lock)
            lock_targets = [
                t_out
                for t_out in outputs_s
                if seg["from_frac"] < Fraction(str(t_out)) <= seg["to_frac"]
                and exact_step_count(t_out, step_s) is not None
            ]
            for sname in lock_series:
                s_occs = _series_occurrences(entry, occ.parsed, sname) or [None]
                for t_out in lock_targets:
                    st_t, idx_t = _match_row_index(t_arr, t_out)
                    if st_l != "OK" or st_t != "OK" or idx_l is None or idx_t is None:
                        entries.append(
                            {
                                "run": run_name,
                                "world": world_name,
                                "arm": 4,
                                "check": "C4.3",
                                "series": f"{sname}@lock",
                                "time_s": t_out,
                                "class": "E",
                                "verdict": "REFUSED",
                                "reason": "missing or duplicate lock row",
                            }
                        )
                        continue
                    for arr in s_occs:
                        l0, v0, r0 = _read_leaf_from_array(
                            arr,
                            idx_l,
                            t_len,
                            is_completed_honest=is_completed_honest,
                            is_plant=is_plant,
                        )
                        l1, v1, r1 = _read_leaf_from_array(
                            arr,
                            idx_t,
                            t_len,
                            is_completed_honest=is_completed_honest,
                            is_plant=is_plant,
                        )
                        if l0 != "OK" or l1 != "OK" or v0 is None or v1 is None:
                            vrd = (
                                "FAIL"
                                if "FAIL" in (l0, l1)
                                else ("UNSCORABLE" if "UNSCORABLE" in (l0, l1) else "REFUSED")
                            )
                            entries.append(
                                {
                                    "run": run_name,
                                    "world": world_name,
                                    "arm": 4,
                                    "check": "C4.3",
                                    "series": f"{sname}@lock",
                                    "time_s": t_out,
                                    "class": "E",
                                    "verdict": vrd,
                                    "reason": r0 or r1,
                                }
                            )
                            continue
                        same = float_bits_equal(v0, v1)
                        entries.append(
                            {
                                "run": run_name,
                                "world": world_name,
                                "arm": 4,
                                "check": "C4.3",
                                "series": f"{sname}@lock",
                                "time_s": t_out,
                                "class": "E",
                                "verdict": "PASS" if same else "FAIL",
                                "statistic": repr(v1 - v0),
                                "tolerance": "0",
                                "reason": ""
                                if same
                                else f"lock drift vs t={t_lock} (to {t_unlock})",
                            }
                        )

        # 3. C4.2 starts at t = 0
        st0, idx0 = _match_row_index(t_arr, 0.0)

        def read_one(
            sname: str,
            idx: int,
            *,
            _entry: dict[str, Any] = entry,
            _occ: RunOccurrence = occ,
            _t_len: int = t_len,
        ) -> tuple[str, float | None, str]:
            occs_s = _series_occurrences(_entry, _occ.parsed, sname)
            if not occs_s:
                return "REFUSED", None, f"series {sname!r} missing"
            return _read_leaf_from_array(
                occs_s[-1],
                idx,
                _t_len,
                is_completed_honest=is_completed_honest,
                is_plant=is_plant,
            )

        with localcontext() as ctx:
            ctx.prec = CALC_PREC
            # Starts: n_P, n_N, V_PN (need NO reference)
            start_specs = [
                ("n_P", np0_decl, Decimal(4) * U_DEC * np0_decl),
                ("n_N", nn0_decl, Decimal(4) * U_DEC * nn0_decl),
                ("V_PN", v0_decl, Decimal("1e-6")),
            ]
            for sname, exp_v, tol_v in start_specs:
                if st0 != "OK" or idx0 is None:
                    entries.append(
                        {
                            "run": run_name,
                            "world": world_name,
                            "arm": 4,
                            "check": "C4.2",
                            "series": f"start:{sname}",
                            "time_s": 0.0,
                            "class": "R",
                            "verdict": "REFUSED",
                            "tolerance": str(tol_v),
                            "reason": f"t=0 row {st0.lower()}",
                        }
                    )
                    continue
                for arr in _series_occurrences(entry, occ.parsed, sname) or [None]:
                    lst, fv, lreason = _read_leaf_from_array(
                        arr,
                        idx0,
                        t_len,
                        is_completed_honest=is_completed_honest,
                        is_plant=is_plant,
                    )
                    if lst != "OK" or fv is None:
                        entries.append(
                            {
                                "run": run_name,
                                "world": world_name,
                                "arm": 4,
                                "check": "C4.2",
                                "series": f"start:{sname}",
                                "time_s": 0.0,
                                "class": "R",
                                "verdict": lst,
                                "tolerance": str(tol_v),
                                "reason": lreason,
                            }
                        )
                        continue
                    err = abs(dec_from_float(fv) - exp_v)
                    ok = err <= tol_v
                    entries.append(
                        {
                            "run": run_name,
                            "world": world_name,
                            "arm": 4,
                            "check": "C4.2",
                            "series": f"start:{sname}",
                            "time_s": 0.0,
                            "class": "R",
                            "verdict": "PASS" if ok else "FAIL",
                            "statistic": str(err),
                            "tolerance": str(tol_v),
                            "ratio": str(err / tol_v) if tol_v > 0 else None,
                            "reason": "" if ok else f"start {sname} err={err} > {tol_v}",
                        }
                    )

            # Start omega(0) (needs reference omega*(0) and cases.start; skip if locked at t=0 -> E)
            if (
                structural_class(world_block, 4, "omega", 0.0) == "R"
                and ref_world is not None
                and e_j_start is not None
                and Fraction(0) in ref_times_map
            ):
                ri0 = ref_times_map[Fraction(0)]
                om_ref_s = ref_world["series"]["omega"]
                om_ref = dec_from_str(om_ref_s["value"][ri0])
                om_acc = dec_from_str(om_ref_s["accuracy"][ri0])
                tol_om = theta_step * e_j_start + Decimal(8) * U_DEC * abs(om_ref) + om_acc
                if st0 != "OK" or idx0 is None:
                    entries.append(
                        {
                            "run": run_name,
                            "world": world_name,
                            "arm": 4,
                            "check": "C4.2",
                            "series": "start:omega",
                            "time_s": 0.0,
                            "class": "R",
                            "verdict": "REFUSED",
                            "tolerance": str(tol_om),
                            "reason": f"t=0 row {st0.lower()}",
                        }
                    )
                else:
                    for arr in _series_occurrences(entry, occ.parsed, "omega") or [None]:
                        lst, fv, lreason = _read_leaf_from_array(
                            arr,
                            idx0,
                            t_len,
                            is_completed_honest=is_completed_honest,
                            is_plant=is_plant,
                        )
                        if lst != "OK" or fv is None:
                            entries.append(
                                {
                                    "run": run_name,
                                    "world": world_name,
                                    "arm": 4,
                                    "check": "C4.2",
                                    "series": "start:omega",
                                    "time_s": 0.0,
                                    "class": "R",
                                    "verdict": lst,
                                    "tolerance": str(tol_om),
                                    "reason": lreason,
                                }
                            )
                            continue
                        err = abs(dec_from_float(fv) - om_ref)
                        ok = err <= tol_om
                        entries.append(
                            {
                                "run": run_name,
                                "world": world_name,
                                "arm": 4,
                                "check": "C4.2",
                                "series": "start:omega",
                                "time_s": 0.0,
                                "class": "R",
                                "verdict": "PASS" if ok else "FAIL",
                                "statistic": str(err),
                                "tolerance": str(tol_om),
                                "ratio": str(err / tol_om) if tol_om > 0 else None,
                                "reason": "" if ok else f"start omega err={err} > {tol_om}",
                            }
                        )

            # 4. C4.2 own-row identities at every output: material, turns, rotor_energy
            np0_st, np0_run, np0_r = (
                read_one("n_P", idx0)
                if (st0 == "OK" and idx0 is not None)
                else ("REFUSED", None, "t=0 missing")
            )
            nn0_st, nn0_run, nn0_r = (
                read_one("n_N", idx0)
                if (st0 == "OK" and idx0 is not None)
                else ("REFUSED", None, "t=0 missing")
            )

            for t_out in outputs_s:
                s_steps = exact_step_count(t_out, step_s)
                if s_steps is None:
                    continue
                rst, ridx = _match_row_index(t_arr, t_out)
                t_dec = dec_from_float(t_out)

                # (a) material identity (NO reference needed!)
                tol_mat = k4 * Decimal(s_steps + 1) * U_DEC * (np0_decl + nn0_decl)
                if (
                    rst != "OK"
                    or ridx is None
                    or np0_st != "OK"
                    or nn0_st != "OK"
                    or np0_run is None
                    or nn0_run is None
                ):
                    vrd = (
                        "FAIL"
                        if "FAIL" in (np0_st, nn0_st)
                        else ("UNSCORABLE" if "UNSCORABLE" in (np0_st, nn0_st) else "REFUSED")
                    )
                    entries.append(
                        {
                            "run": run_name,
                            "world": world_name,
                            "arm": 4,
                            "check": "C4.2",
                            "series": "material",
                            "time_s": t_out,
                            "class": "R",
                            "verdict": vrd,
                            "tolerance": str(tol_mat),
                            "reason": np0_r or nn0_r or f"row {t_out} {rst.lower()}",
                        }
                    )
                else:
                    lp, vp_r, rp = read_one("n_P", ridx)
                    ln, vn_r, rn = read_one("n_N", ridx)
                    if lp != "OK" or ln != "OK" or vp_r is None or vn_r is None:
                        vrd = (
                            "FAIL"
                            if "FAIL" in (lp, ln)
                            else ("UNSCORABLE" if "UNSCORABLE" in (lp, ln) else "REFUSED")
                        )
                        entries.append(
                            {
                                "run": run_name,
                                "world": world_name,
                                "arm": 4,
                                "check": "C4.2",
                                "series": "material",
                                "time_s": t_out,
                                "class": "R",
                                "verdict": vrd,
                                "tolerance": str(tol_mat),
                                "reason": rp or rn,
                            }
                        )
                    else:
                        err = abs(
                            dec_from_float(vp_r)
                            + dec_from_float(vn_r)
                            - dec_from_float(np0_run)
                            - dec_from_float(nn0_run)
                        )
                        ok = err <= tol_mat
                        entries.append(
                            {
                                "run": run_name,
                                "world": world_name,
                                "arm": 4,
                                "check": "C4.2",
                                "series": "material",
                                "time_s": t_out,
                                "class": "R",
                                "verdict": "PASS" if ok else "FAIL",
                                "statistic": str(err),
                                "tolerance": str(tol_mat),
                                "ratio": str(err / tol_mat) if tol_mat > 0 else None,
                                "reason": "" if ok else f"material residual {err} > {tol_mat}",
                            }
                        )

                # (b) turns and (c) rotor_energy need accepted reference scales + maxima
                t_frac = Fraction(str(t_out))
                if (
                    ref_world is None
                    or e_j_max is None
                    or w_max is None
                    or s_m_total is None
                    or t_frac not in ref_times_map
                ):
                    continue
                ri = ref_times_map[t_frac]
                ref_series = ref_world["series"]

                # turns
                s_theta = dec_from_str(ref_series["theta"]["scale"][ri])
                turn_factor = theta_step * (N_F / nr)
                tol_turns = (
                    k4
                    * Decimal(s_steps + 1)
                    * U_DEC
                    * (s_theta + turn_factor * (nn0_decl + s_m_total))
                    + Decimal(2) * theta_step * e_j_max * t_dec
                )
                if rst != "OK" or ridx is None or nn0_st != "OK" or nn0_run is None:
                    vrd = (
                        "FAIL"
                        if nn0_st == "FAIL"
                        else ("UNSCORABLE" if nn0_st == "UNSCORABLE" else "REFUSED")
                    )
                    entries.append(
                        {
                            "run": run_name,
                            "world": world_name,
                            "arm": 4,
                            "check": "C4.2",
                            "series": "turns",
                            "time_s": t_out,
                            "class": "R",
                            "verdict": vrd,
                            "tolerance": str(tol_turns),
                            "reason": nn0_r or f"row {t_out} {rst.lower()}",
                        }
                    )
                else:
                    lt, vt_r, rt = read_one("theta", ridx)
                    ln, vn_r, rn = read_one("n_N", ridx)
                    if lt != "OK" or ln != "OK" or vt_r is None or vn_r is None:
                        vrd = (
                            "FAIL"
                            if "FAIL" in (lt, ln)
                            else ("UNSCORABLE" if "UNSCORABLE" in (lt, ln) else "REFUSED")
                        )
                        entries.append(
                            {
                                "run": run_name,
                                "world": world_name,
                                "arm": 4,
                                "check": "C4.2",
                                "series": "turns",
                                "time_s": t_out,
                                "class": "R",
                                "verdict": vrd,
                                "tolerance": str(tol_turns),
                                "reason": rt or rn,
                            }
                        )
                    else:
                        err = abs(
                            dec_from_float(vt_r)
                            - turn_factor * (dec_from_float(vn_r) - dec_from_float(nn0_run))
                        )
                        ok = err <= tol_turns
                        entries.append(
                            {
                                "run": run_name,
                                "world": world_name,
                                "arm": 4,
                                "check": "C4.2",
                                "series": "turns",
                                "time_s": t_out,
                                "class": "R",
                                "verdict": "PASS" if ok else "FAIL",
                                "statistic": str(err),
                                "tolerance": str(tol_turns),
                                "ratio": str(err / tol_turns) if tol_turns > 0 else None,
                                "reason": "" if ok else f"turns residual {err} > {tol_turns}",
                            }
                        )

                # rotor_energy
                s_wp = dec_from_str(ref_series["population_work"]["scale"][ri])
                s_wx = dec_from_str(ref_series["external_work"]["scale"][ri])
                s_d = dec_from_str(ref_series["drag_heat"]["scale"][ri])
                tol_re = k4 * Decimal(s_steps + 1) * U_DEC * (s_wp + s_wx + s_d) + Decimal(
                    2
                ) * nr * kbt * w_max * e_j_max * t_dec * Decimal("1e-9")
                if rst != "OK" or ridx is None:
                    entries.append(
                        {
                            "run": run_name,
                            "world": world_name,
                            "arm": 4,
                            "check": "C4.2",
                            "series": "rotor_energy",
                            "time_s": t_out,
                            "class": "R",
                            "verdict": "REFUSED",
                            "tolerance": str(tol_re),
                            "reason": f"row {t_out} {rst.lower()}",
                        }
                    )
                else:
                    lwp, vwp, rwp = read_one("population_work", ridx)
                    lwx, vwx, rwx = read_one("external_work", ridx)
                    ld, vd, rd = read_one("drag_heat", ridx)
                    if (
                        lwp != "OK"
                        or lwx != "OK"
                        or ld != "OK"
                        or vwp is None
                        or vwx is None
                        or vd is None
                    ):
                        vrd = (
                            "FAIL"
                            if "FAIL" in (lwp, lwx, ld)
                            else ("UNSCORABLE" if "UNSCORABLE" in (lwp, lwx, ld) else "REFUSED")
                        )
                        entries.append(
                            {
                                "run": run_name,
                                "world": world_name,
                                "arm": 4,
                                "check": "C4.2",
                                "series": "rotor_energy",
                                "time_s": t_out,
                                "class": "R",
                                "verdict": vrd,
                                "tolerance": str(tol_re),
                                "reason": rwp or rwx or rd,
                            }
                        )
                    else:
                        err = abs(dec_from_float(vwp) + dec_from_float(vwx) - dec_from_float(vd))
                        ok = err <= tol_re
                        entries.append(
                            {
                                "run": run_name,
                                "world": world_name,
                                "arm": 4,
                                "check": "C4.2",
                                "series": "rotor_energy",
                                "time_s": t_out,
                                "class": "R",
                                "verdict": "PASS" if ok else "FAIL",
                                "statistic": str(err),
                                "tolerance": str(tol_re),
                                "ratio": str(err / tol_re) if tol_re > 0 else None,
                                "reason": "" if ok else f"rotor_energy residual {err} > {tol_re}",
                            }
                        )

    return entries


def _score_restart_pair(
    twin_assess: RunAssessment,
    restart_assess: RunAssessment,
    world_block: dict[str, Any],
    *,
    shift_twin_by_one: bool = False,
    series_filter: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Score C4.3 restart bit-for-bit equality (owned by the uninterrupted twin run)."""
    entries: list[dict[str, Any]] = []
    if not twin_assess.can_judge_readouts or not restart_assess.can_judge_readouts:
        return entries

    owner_name = twin_assess.run_spec["name"]
    world_name = twin_assess.run_spec["world"]
    step_s = float(restart_assess.run_spec["step"]["s"])
    variant = restart_assess.run_spec.get("variant") or ""
    m = RESTART_VARIANT_RE.match(variant)
    if not m:
        return entries
    t_restart = float(m.group(1))
    t_restart_frac = Fraction(str(t_restart))
    outputs_s = [
        float(t) for t in world_block["outputs_s"] if exact_step_count(t, step_s) is not None
    ]
    all_series = expected_series_for_world(world_block, 4)
    if series_filter is not None:
        all_series = [s for s in all_series if s in series_filter]

    twin_completed = twin_assess.is_completed_honest
    rst_completed = restart_assess.is_completed_honest

    for occ_t in twin_assess.occurrences:
        for occ_r in restart_assess.occurrences:
            t_twin = occ_t.entry.get("t")
            t_rst = occ_r.entry.get("t")
            if not isinstance(t_twin, list) or not isinstance(t_rst, list):
                continue

            # Compare at every registered output after t_restart, plus t_restart if present.
            has_at_restart = _match_row_index(t_rst, t_restart)[0] == "OK"
            target_outputs = [
                t_out
                for t_out in outputs_s
                if Fraction(str(t_out)) > t_restart_frac
                or (has_at_restart and Fraction(str(t_out)) == t_restart_frac)
            ]
            if not target_outputs:
                # CRITERIA.md §4: "a twin compared at no output is a refused readout"
                entries.append(
                    {
                        "run": owner_name,
                        "world": world_name,
                        "arm": 4,
                        "check": "C4.3",
                        "series": "restart",
                        "time_s": t_restart,
                        "class": "E",
                        "verdict": "REFUSED",
                        "reason": "restart compared at no output",
                    }
                )
                continue

            for sname in all_series:
                t_occs = _series_occurrences(occ_t.entry, occ_t.parsed, sname) or [None]
                r_occs = _series_occurrences(occ_r.entry, occ_r.parsed, sname) or [None]
                for out_pos, t_out in enumerate(target_outputs):
                    if shift_twin_by_one:
                        # P16: compare restart at t_k against twin at next output t_{k+1}.
                        if out_pos + 1 >= len(target_outputs):
                            continue
                        t_twin_target = target_outputs[out_pos + 1]
                    else:
                        t_twin_target = t_out

                    st_t, idx_t = _match_row_index(t_twin, t_twin_target)
                    st_r, idx_r = _match_row_index(t_rst, t_out)
                    if st_t != "OK" or st_r != "OK" or idx_t is None or idx_r is None:
                        entries.append(
                            {
                                "run": owner_name,
                                "world": world_name,
                                "arm": 4,
                                "check": "C4.3",
                                "series": f"{sname}@restart",
                                "time_s": t_out,
                                "class": "E",
                                "verdict": "REFUSED",
                                "reason": f"restart/twin row missing or duplicate at t={t_out}",
                            }
                        )
                        continue
                    for arr_t in t_occs:
                        for arr_r in r_occs:
                            lt, vt, rt = _read_leaf_from_array(
                                arr_t,
                                idx_t,
                                len(t_twin),
                                is_completed_honest=twin_completed,
                                is_plant=False,
                            )
                            lr, vr, rr = _read_leaf_from_array(
                                arr_r,
                                idx_r,
                                len(t_rst),
                                is_completed_honest=rst_completed,
                                is_plant=False,
                            )
                            if lt != "OK" or lr != "OK" or vt is None or vr is None:
                                vrd = "FAIL" if "FAIL" in (lt, lr) else "REFUSED"
                                entries.append(
                                    {
                                        "run": owner_name,
                                        "world": world_name,
                                        "arm": 4,
                                        "check": "C4.3",
                                        "series": f"{sname}@restart",
                                        "time_s": t_out,
                                        "class": "E",
                                        "verdict": vrd,
                                        "reason": rt or rr,
                                    }
                                )
                                continue
                            same = float_bits_equal(vt, vr)
                            entries.append(
                                {
                                    "run": owner_name,
                                    "world": world_name,
                                    "arm": 4,
                                    "check": "C4.3",
                                    "series": f"{sname}@restart",
                                    "time_s": t_out,
                                    "class": "E",
                                    "verdict": "PASS" if same else "FAIL",
                                    "statistic": repr(vr - vt),
                                    "tolerance": "0",
                                    "reason": "" if same else f"restart bit mismatch at t={t_out}",
                                }
                            )
    return entries


def score_class_s_series(
    *,
    world_name: str,
    world_block: dict[str, Any],
    series_name: str,
    triple_assesses: tuple[RunAssessment, RunAssessment, RunAssessment],
    triple_steps: tuple[float, float, float],
    ref_world: dict[str, Any],
    constants: EngineConstants,
    is_retry: bool = False,
    dropped_coarse_assess: RunAssessment | None = None,
    dropped_coarse_step: float | None = None,
) -> tuple[dict[str, Any], bool]:
    """Score one Arm 4 class-S series per CRITERIA.md §3.2, §3.3, and D453 clamp premise.

    Returns ``(entry_dict, retry_owed)``.
    """
    a1, a2, a3 = triple_assesses
    h1, h2, h3 = triple_steps
    owner_name = a3.run_spec["name"]

    compare_all = [float(x) for x in world_block["compare_s"]]
    compare_times = [
        t for t in compare_all if structural_class(world_block, 4, series_name, t) != "E"
    ]
    if not compare_times:
        return (
            {
                "run": owner_name,
                "world": world_name,
                "arm": 4,
                "check": "C4.1",
                "series": series_name,
                "class": "S",
                "verdict": "REFUSED",
                "reason": "no non-E compare_s times",
            },
            False,
        )

    triple_refused_or_stopped = any(
        ax.is_refused_run or ax.is_stop or ax.checks_failed for ax in triple_assesses
    )
    if any(not ax.can_judge_readouts for ax in triple_assesses):
        return (
            {
                "run": owner_name,
                "world": world_name,
                "arm": 4,
                "check": "C4.1",
                "series": series_name,
                "class": "S",
                "verdict": "REFUSED",
                "reason": "one or more runs of triple missing or unjudgeable",
            },
            False,
        )

    ref_times_map = {Fraction(str(t)): i for i, t in enumerate(ref_world["times_s"])}
    ref_s = ref_world["series"][series_name]
    ref_vals: list[Decimal] = []
    ref_accs: list[Decimal] = []
    ref_scales: list[Decimal] = []
    for t_out in compare_times:
        ri = ref_times_map[Fraction(str(t_out))]
        ref_vals.append(dec_from_str(ref_s["value"][ri]))
        ref_accs.append(dec_from_str(ref_s["accuracy"][ri]))
        ref_scales.append(dec_from_str(ref_s["scale"][ri]))

    def extract_vec(
        assess: RunAssessment,
    ) -> tuple[str, list[Decimal] | None, RunOccurrence | None, str]:
        occ = assess.occurrences[-1]
        t_arr = occ.entry.get("t")
        if not isinstance(t_arr, list):
            return "REFUSED", None, occ, "t missing"
        s_occs = _series_occurrences(occ.entry, occ.parsed, series_name)
        if not s_occs:
            return "REFUSED", None, occ, f"series {series_name!r} missing"
        arr = s_occs[-1]
        out_v: list[Decimal] = []
        for t_out in compare_times:
            rst, ridx = _match_row_index(t_arr, t_out)
            if rst != "OK" or ridx is None:
                return "REFUSED", None, occ, f"row {t_out} {rst.lower()}"
            lst, fv, lreason = _read_leaf_from_array(
                arr,
                ridx,
                len(t_arr),
                is_completed_honest=assess.is_completed_honest,
                is_plant=False,
            )
            if lst != "OK" or fv is None:
                return lst, None, occ, lreason
            out_v.append(dec_from_float(fv))
        return "OK", out_v, occ, ""

    s1, v1, _o1, r1 = extract_vec(a1)
    s2, v2, _o2, r2 = extract_vec(a2)
    s3, v3, o3, r3 = extract_vec(a3)
    if (
        s1 != "OK"
        or s2 != "OK"
        or s3 != "OK"
        or v1 is None
        or v2 is None
        or v3 is None
        or o3 is None
    ):
        vrd = "FAIL" if "FAIL" in (s1, s2, s3) else "REFUSED"
        return (
            {
                "run": owner_name,
                "world": world_name,
                "arm": 4,
                "check": "C4.1",
                "series": series_name,
                "class": "S",
                "verdict": vrd,
                "reason": r1 or r2 or r3,
            },
            False,
        )

    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        d2 = max(abs(b - a) for a, b in zip(v1, v2, strict=True))
        d1 = max(abs(c - b) for b, c in zip(v2, v3, strict=True))
        err_finest = max(abs(c - r) for c, r in zip(v3, ref_vals, strict=True))

        a_min = min(ref_accs)
        t_last = compare_times[-1]
        s3_steps = exact_step_count(t_last, h3)
        if s3_steps is None:
            raise ValueError(f"t_last={t_last} does not divide h3={h3}")
        s_last = ref_scales[-1]
        rev_term = _compute_arm4_reversal_term(world_block, ref_world, series_name, t_last, h3)
        e_round = constants.k4 * Decimal(s3_steps + 1) * U_DEC * s_last + rev_term
        est = max(d1 / Decimal(3), d2 / Decimal(12))
        tau = Decimal(3) * est + a_min + e_round
        factor = (Decimal(3) * est / err_finest) if err_finest > 0 else None

        thresh = Decimal(10) * e_round
        res1 = d1 > thresh
        res2 = d2 > thresh
        q_val: Decimal | None = None
        order_state: str

        if res1 and res2:
            order_state = "resolved"
            q_val = _dec_log2(d2 / d1)
            if Decimal("1.5") <= q_val <= Decimal("2.5"):
                verdict = "PASS" if err_finest <= tau else "FAIL"
                owed = False
                reason = "" if verdict == "PASS" else f"err={err_finest} > tau={tau}"
            else:
                verdict = "INCONC"
                owed = (not is_retry) and (not triple_refused_or_stopped)
                reason = f"inconclusive by order: q={q_val:.4f} outside [1.5, 2.5]"
        elif (not res1) and (not res2):
            order_state = "unresolved"
            verdict = "PASS" if err_finest <= tau else "FAIL"
            owed = False
            reason = "" if verdict == "PASS" else f"unresolved err={err_finest} > tau={tau}"
        else:
            order_state = "one_sided"
            if err_finest > tau:
                verdict = "FAIL"
                owed = False
                reason = f"one-sided err={err_finest} > tau={tau}"
            else:
                verdict = "INCONC"
                owed = (not is_retry) and (not triple_refused_or_stopped)
                reason = "one-sided order inconclusive"

        # Dropped coarse run check on retry (CRITERIA.md §3.3, T6):
        coarse_err: Decimal | None = None
        coarse_bound: Decimal | None = None
        if (
            is_retry
            and dropped_coarse_assess is not None
            and dropped_coarse_step is not None
            and verdict != "FAIL"
        ):
            if not dropped_coarse_assess.can_judge_readouts:
                if verdict == "PASS":
                    verdict = "REFUSED"
                    reason = "dropped coarse run missing or unjudgeable"
            else:
                sc, vc, _oc, rc = extract_vec(dropped_coarse_assess)
                ratio_h = (
                    Decimal(Fraction(str(dropped_coarse_step)).numerator)
                    / Decimal(Fraction(str(dropped_coarse_step)).denominator)
                ) / (Decimal(Fraction(str(h3)).numerator) / Decimal(Fraction(str(h3)).denominator))
                coarse_bound = (ratio_h**5).sqrt() * tau
                if sc == "FAIL":
                    verdict = "FAIL"
                    owed = False
                    reason = f"dropped coarse run non-finite: {rc}"
                elif sc != "OK" or vc is None:
                    if verdict == "PASS":
                        verdict = "REFUSED"
                        reason = f"dropped coarse run readout refused: {rc}"
                else:
                    coarse_err = max(abs(c - r) for c, r in zip(vc, ref_vals, strict=True))
                    if coarse_err > coarse_bound:
                        verdict = "FAIL"
                        owed = False
                        reason = (
                            f"dropped coarse run err={coarse_err} > "
                            f"(h1/h4)^(5/2)*tau'={coarse_bound}"
                        )

        # D453 < 0.5 clamp premise on forward and reverse (FAIL ALWAYS DOMINATES!).
        if series_name in ("forward", "reverse") and verdict != "FAIL":
            clamp_vrd, clamp_reason = _check_clamp_premise_arm4(o3.entry, o3.parsed, compare_times)
            if clamp_vrd == "REFUSED":
                verdict = "REFUSED"
                owed = False
                reason = clamp_reason
            elif clamp_vrd == "INCONC":
                verdict = "INCONC"
                owed = False  # Clamp violation owes NO retry (CRITERIA.md §3.2, T19).
                reason = clamp_reason

        ratio_val = err_finest / tau if tau > 0 else None

    return (
        {
            "run": owner_name,
            "world": world_name,
            "arm": 4,
            "check": "C4.1",
            "series": series_name,
            "class": "S",
            "is_retry": is_retry,
            "steps": list(triple_steps),
            "verdict": verdict,
            "statistic": str(err_finest),
            "tolerance": str(tau),
            "ratio": str(ratio_val) if ratio_val is not None else None,
            "d1": str(d1),
            "d2": str(d2),
            "e_round": str(e_round),
            "q": str(q_val) if q_val is not None else None,
            "order_state": order_state,
            "factor": str(factor) if factor is not None else None,
            "coarse_err": str(coarse_err) if coarse_err is not None else None,
            "coarse_bound": str(coarse_bound) if coarse_bound is not None else None,
            "owed_retry": owed,
            "reason": reason,
        },
        owed,
    )


def _extract_arm6_lanes(
    entry: dict[str, Any],
    expected_m: int,
    *,
    is_completed_honest: bool,
    is_plant: bool,
) -> tuple[dict[str, list[Any]], dict[str, tuple[str, str]]]:
    """Validate & extract Arm 6 lane arrays individually (bad length -> REFUSED per array)."""
    lanes = entry.get("lanes")
    extracted: dict[str, list[Any]] = {}
    errors: dict[str, tuple[str, str]] = {}
    if not isinstance(lanes, dict):
        for k in REQUIRED_LANE_KEYS:
            errors[k] = ("REFUSED", "lanes object missing")
        return extracted, errors

    for k in sorted(REQUIRED_LANE_KEYS):
        arr = lanes.get(k)
        if not isinstance(arr, list) or len(arr) != expected_m:
            errors[k] = ("REFUSED", f"lanes.{k} missing or length != {expected_m}")
            continue
        if k in REQUIRED_LANE_INT_KEYS:
            if not all(is_strict_int(x) for x in arr):
                errors[k] = ("REFUSED", f"lanes.{k} contains non-integer")
                continue
            extracted[k] = arr
        else:
            bad_state: tuple[str, str] | None = None
            for idx, x in enumerate(arr):
                if not is_strict_real(x):
                    bad_state = ("REFUSED", f"lanes.{k}[{idx}] mistyped")
                    break
                if not math.isfinite(float(x)):
                    if is_completed_honest:
                        bad_state = ("FAIL", f"lanes.{k}[{idx}] non-finite in completed honest run")
                    elif is_plant:
                        bad_state = ("UNSCORABLE", f"lanes.{k}[{idx}] non-finite in plant run")
                    else:
                        bad_state = ("REFUSED", f"lanes.{k}[{idx}] non-finite in refused run")
                    break
            if bad_state is not None:
                errors[k] = bad_state
                continue
            extracted[k] = arr
    return extracted, errors


def _score_arm6_lane_invariants_and_books(
    assess: RunAssessment,
    world_block: dict[str, Any],
    *,
    is_plant: bool = False,
) -> list[dict[str, Any]]:
    """Score Arm 6 C6.1 (E) and C6.2 (R, v3 exact quadratic e_b) for a single register run."""
    entries: list[dict[str, Any]] = []
    if not assess.can_judge_readouts:
        return entries

    run_name = assess.run_spec["name"]
    world_name = assess.run_spec["world"]
    reg = world_block["register"]
    m_lanes = int(reg["lanes"])
    a_val = float(reg["drive_kBT"])
    w_val = float(reg["load_kBT"])
    k0_val = float(reg["rate_per_s"])
    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        a_minus_w = dec_from_float(a_val) - dec_from_float(w_val)
    is_completed_honest = assess.is_completed_honest

    for occ in assess.occurrences:
        lanes, errs = _extract_arm6_lanes(
            occ.entry, m_lanes, is_completed_honest=is_completed_honest, is_plant=is_plant
        )

        # C6.1: start
        if "start" in errs:
            entries.append(
                {
                    "run": run_name,
                    "world": world_name,
                    "arm": 6,
                    "check": "C6.1",
                    "series": "start",
                    "class": "E",
                    "verdict": errs["start"][0],
                    "reason": errs["start"][1],
                }
            )
        else:
            bad = sum(1 for i, s in enumerate(lanes["start"]) if s != (i % 3))
            entries.append(
                {
                    "run": run_name,
                    "world": world_name,
                    "arm": 6,
                    "check": "C6.1",
                    "series": "start",
                    "class": "E",
                    "verdict": "PASS" if bad == 0 else "FAIL",
                    "statistic": str(bad),
                    "tolerance": "0",
                    "reason": "" if bad == 0 else f"{bad} lanes have wrong start state",
                }
            )

        # C6.1: final & four holds need forward & reverse
        has_counts = "forward" not in errs and "reverse" not in errs
        nu = (
            [f - r for f, r in zip(lanes["forward"], lanes["reverse"], strict=True)]
            if has_counts
            else None
        )

        # final
        if not has_counts or "start" in errs or "final" in errs or nu is None:
            r_err = (
                errs.get("final") or errs.get("start") or errs.get("forward") or errs.get("reverse")
            )
            entries.append(
                {
                    "run": run_name,
                    "world": world_name,
                    "arm": 6,
                    "check": "C6.1",
                    "series": "final",
                    "class": "E",
                    "verdict": r_err[0] if r_err else "REFUSED",
                    "reason": r_err[1] if r_err else "missing count arrays",
                }
            )
        else:
            bad = sum(
                1
                for st, fn, n in zip(lanes["start"], lanes["final"], nu, strict=True)
                if fn != ((st + n) % 3)
            )
            entries.append(
                {
                    "run": run_name,
                    "world": world_name,
                    "arm": 6,
                    "check": "C6.1",
                    "series": "final",
                    "class": "E",
                    "verdict": "PASS" if bad == 0 else "FAIL",
                    "statistic": str(bad),
                    "tolerance": "0",
                    "reason": "" if bad == 0 else f"{bad} lanes have wrong final state",
                }
            )

        # four holds
        hold_signs = (
            ("supplied_drive_hi", 1),
            ("supplied_load_lo", 1),
            ("supplied_drive_lo", -1),
            ("supplied_load_hi", -1),
        )
        for hk, sgn in hold_signs:
            if not has_counts or hk in errs or nu is None:
                r_err = errs.get(hk) or errs.get("forward") or errs.get("reverse")
                entries.append(
                    {
                        "run": run_name,
                        "world": world_name,
                        "arm": 6,
                        "check": "C6.1",
                        "series": hk,
                        "class": "E",
                        "verdict": r_err[0] if r_err else "REFUSED",
                        "reason": r_err[1] if r_err else "missing count arrays",
                    }
                )
            else:
                bad = sum(1 for hv, n in zip(lanes[hk], nu, strict=True) if hv != sgn * n)
                entries.append(
                    {
                        "run": run_name,
                        "world": world_name,
                        "arm": 6,
                        "check": "C6.1",
                        "series": hk,
                        "class": "E",
                        "verdict": "PASS" if bad == 0 else "FAIL",
                        "statistic": str(bad),
                        "tolerance": "0",
                        "reason": "" if bad == 0 else f"{bad} lanes violate {hk} hold",
                    }
                )

        # C6.2: reservoir_work and heat with v3 quadratic e_b(n^+, n^-)
        quad_c, lin_c = arm6_eb_coeffs(a_val, w_val, k0_val)
        for bk in ("reservoir_work", "heat"):
            if not has_counts or bk in errs or nu is None:
                r_err = errs.get(bk) or errs.get("forward") or errs.get("reverse")
                entries.append(
                    {
                        "run": run_name,
                        "world": world_name,
                        "arm": 6,
                        "check": "C6.2",
                        "series": bk,
                        "class": "R",
                        "verdict": r_err[0] if r_err else "REFUSED",
                        "reason": r_err[1] if r_err else "missing count arrays",
                    }
                )
                continue
            max_ratio = Decimal(0)
            worst_err = Decimal(0)
            worst_tol = Decimal(0)
            bad_lanes = 0
            with localcontext() as ctx:
                ctx.prec = CALC_PREC
                for fp, fm, n, val in zip(
                    lanes["forward"], lanes["reverse"], nu, lanes[bk], strict=True
                ):
                    n_tot = Decimal(fp + fm)
                    eb = n_tot * (n_tot + Decimal(1)) * quad_c + (n_tot + Decimal(1)) * lin_c
                    err = abs(dec_from_float(val) - a_minus_w * Decimal(n))
                    ratio = err / eb if eb > 0 else Decimal(0)
                    if ratio > max_ratio:
                        max_ratio = ratio
                        worst_err = err
                        worst_tol = eb
                    if err > eb:
                        bad_lanes += 1
            entries.append(
                {
                    "run": run_name,
                    "world": world_name,
                    "arm": 6,
                    "check": "C6.2",
                    "series": bk,
                    "class": "R",
                    "verdict": "PASS" if bad_lanes == 0 else "FAIL",
                    "statistic": str(worst_err),
                    "tolerance": str(worst_tol),
                    "ratio": str(max_ratio),
                    "reason": "" if bad_lanes == 0 else f"{bad_lanes} lanes exceed v3 e_b",
                }
            )
    return entries


def score_arm6_z_stats(
    *,
    run_name: str,
    world_name: str,
    fwd_all: list[int],
    rev_all: list[int],
    ref_reg: dict[str, Any],
    is_retry: bool,
    run_refused_or_stopped: bool,
    is_completed_honest: bool = True,
) -> tuple[list[dict[str, Any]], bool]:
    """Compute Arm 6 C6.3 Z statistics over M (or 2M on retry) lanes (CRITERIA.md §3.5)."""
    entries: list[dict[str, Any]] = []
    any_owed = False
    m_tot = len(fwd_all)
    if m_tot < 2 or len(rev_all) != m_tot:
        return (
            [
                {
                    "run": run_name,
                    "world": world_name,
                    "arm": 6,
                    "check": "C6.3",
                    "series": "z_all",
                    "class": "Z",
                    "verdict": "REFUSED",
                    "reason": "insufficient or mismatched lanes",
                }
            ],
            False,
        )

    net_all = [f - r for f, r in zip(fwd_all, rev_all, strict=True)]
    m_dec = Decimal(m_tot)

    def classify_z(z_val: Decimal) -> tuple[str, bool]:
        az = abs(z_val)
        if az <= Decimal("4.5"):
            return "PASS", False
        if az <= Decimal("6"):
            return "INCONC", (not is_retry) and (not run_refused_or_stopped)
        return "FAIL", False

    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        for key, arr in (("forward", fwd_all), ("reverse", rev_all), ("net", net_all)):
            rm = dec_from_str(ref_reg[key]["mean"])
            rv = dec_from_str(ref_reg[key]["var"])
            rmu4 = dec_from_str(ref_reg[key]["mu4"])

            y_sum = Decimal(sum(arr))
            y_bar = y_sum / m_dec
            ss = sum((Decimal(x) - y_bar) ** 2 for x in arr)
            s2 = ss / Decimal(m_tot - 1)

            z_mean = (y_bar - rm) / (rv / m_dec).sqrt()
            v_s2 = (rmu4 - rv * rv * Decimal(m_tot - 3) / Decimal(m_tot - 1)) / m_dec
            z_spread = (s2 - rv) / v_s2.sqrt()

            vm, om = classify_z(z_mean)
            vs, os_ = classify_z(z_spread)
            any_owed = any_owed or om or os_
            entries.append(
                {
                    "run": run_name,
                    "world": world_name,
                    "arm": 6,
                    "check": "C6.3",
                    "series": f"{key}_mean",
                    "class": "Z",
                    "is_retry": is_retry,
                    "lanes_count": m_tot,
                    "verdict": vm,
                    "z": str(z_mean),
                    "statistic": str(abs(z_mean)),
                    "tolerance": "4.5",
                    "owed_retry": om,
                    "reason": "" if vm == "PASS" else f"|z_mean|={abs(z_mean):.4f}",
                }
            )
            entries.append(
                {
                    "run": run_name,
                    "world": world_name,
                    "arm": 6,
                    "check": "C6.3",
                    "series": f"{key}_spread",
                    "class": "Z",
                    "is_retry": is_retry,
                    "lanes_count": m_tot,
                    "verdict": vs,
                    "z": str(z_spread),
                    "statistic": str(abs(z_spread)),
                    "tolerance": "4.5",
                    "owed_retry": os_,
                    "reason": "" if vs == "PASS" else f"|z_spread|={abs(z_spread):.4f}",
                }
            )

        # Log-ratio z_L
        n_plus_sum = sum(fwd_all)
        n_minus_sum = sum(rev_all)
        mu_p = dec_from_str(ref_reg["mu_plus"])
        mu_m = dec_from_str(ref_reg["mu_minus"])
        aff = dec_from_str(ref_reg["affinity"])
        se_l = (Decimal(1) / (m_dec * mu_p) + Decimal(1) / (m_dec * mu_m)).sqrt()
        if n_plus_sum <= 0 or n_minus_sum <= 0:
            vl = "FAIL" if is_completed_honest else "REFUSED"
            ol = False
            entries.append(
                {
                    "run": run_name,
                    "world": world_name,
                    "arm": 6,
                    "check": "C6.3",
                    "series": "ratio",
                    "class": "Z",
                    "is_retry": is_retry,
                    "lanes_count": m_tot,
                    "verdict": vl,
                    "z": None,
                    "owed_retry": ol,
                    "reason": f"non-positive lane sum N+={n_plus_sum}, N-={n_minus_sum}",
                }
            )
        else:
            z_l = ((Decimal(n_plus_sum) / Decimal(n_minus_sum)).ln() - aff) / se_l
            vl, ol = classify_z(z_l)
            any_owed = any_owed or ol
            entries.append(
                {
                    "run": run_name,
                    "world": world_name,
                    "arm": 6,
                    "check": "C6.3",
                    "series": "ratio",
                    "class": "Z",
                    "is_retry": is_retry,
                    "lanes_count": m_tot,
                    "verdict": vl,
                    "z": str(z_l),
                    "statistic": str(abs(z_l)),
                    "tolerance": "4.5",
                    "owed_retry": ol,
                    "reason": "" if vl == "PASS" else f"|z_L|={abs(z_l):.4f}",
                }
            )
    return entries, any_owed


def _score_one_step_s_plant(
    plant_entry: dict[str, Any],
    plant_parsed: ParsedJSON | None,
    world_block: dict[str, Any],
    series_name: str,
    ref_world: dict[str, Any],
    honest_tau: Decimal,
) -> tuple[str, str]:
    """Score a one-step Arm 4 S plant (P7, P11-P13) vs honest tau/tau'."""
    compare_times = [
        float(t)
        for t in world_block["compare_s"]
        if structural_class(world_block, 4, series_name, t) != "E"
    ]
    t_arr = plant_entry.get("t")
    if not isinstance(t_arr, list):
        return "UNSCORABLE", "plant t missing"
    s_occs = _series_occurrences(plant_entry, plant_parsed, series_name)
    if not s_occs:
        return "UNSCORABLE", f"plant series {series_name!r} missing"
    arr = s_occs[-1]

    ref_times_map = {Fraction(str(t)): i for i, t in enumerate(ref_world["times_s"])}
    ref_vals = ref_world["series"][series_name]["value"]

    max_err = Decimal(0)
    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        for t_out in compare_times:
            rst, ridx = _match_row_index(t_arr, t_out)
            if rst != "OK" or ridx is None:
                return "UNSCORABLE", f"plant missing row {t_out}"
            lst, fv, lreason = _read_leaf_from_array(
                arr, ridx, len(t_arr), is_completed_honest=False, is_plant=True
            )
            if lst != "OK" or fv is None:
                return "UNSCORABLE", lreason
            ri = ref_times_map[Fraction(str(t_out))]
            err = abs(dec_from_float(fv) - dec_from_str(ref_vals[ri]))
            if err > max_err:
                max_err = err
    if max_err > honest_tau:
        return "CAUGHT", f"max_err={max_err} > honest_tau={honest_tau}"
    return "NOT_CAUGHT", f"max_err={max_err} <= honest_tau={honest_tau}"


def _score_p14_plant(
    world_name: str,
    world_block: dict[str, Any],
    steps_triple: tuple[float, float, float],
    ref_arm4: dict[str, Any],
    honest_s_tols: dict[tuple[str, str], Decimal],
    constants: EngineConstants,
) -> tuple[str, str, dict[str, Any]]:
    """Score P14 (Euler, 3 steps) on n_N, V_PN, theta: err at h3 AND order outside [1.5, 2.5]."""
    p14_map = ref_arm4.get("planted_series", {}).get("P14")
    if not isinstance(p14_map, dict):
        return "UNSCORABLE", "planted_series.P14 missing from reference", {}

    ref_world = ref_arm4["worlds"][world_name]
    ref_times_map = {Fraction(str(t)): i for i, t in enumerate(ref_world["times_s"])}
    h1, h2, h3 = steps_triple

    def find_step_block(h_val: float) -> dict[str, Any] | None:
        h_frac = Fraction(str(h_val))
        for key, blk in p14_map.items():
            parts = key.split("|")
            if len(parts) == 2 and parts[0] == world_name:
                try:
                    if Fraction(parts[1]) == h_frac:
                        return blk
                except ValueError:
                    continue
        return None

    b1 = find_step_block(h1)
    b2 = find_step_block(h2)
    b3 = find_step_block(h3)
    if b1 is None or b2 is None or b3 is None:
        return "UNSCORABLE", f"planted_series.P14 missing steps for {world_name}", {}

    details: dict[str, Any] = {}
    any_not_caught = False
    any_unscorable = False

    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        for sname in ("n_N", "V_PN", "theta"):
            honest_tau = honest_s_tols.get((world_name, sname))
            if honest_tau is None:
                any_unscorable = True
                details[sname] = {"outcome": "UNSCORABLE", "reason": "honest tau missing"}
                continue
            compare_times = [
                float(t)
                for t in world_block["compare_s"]
                if structural_class(world_block, 4, sname, t) != "E"
            ]
            if sname not in b1 or sname not in b2 or sname not in b3:
                any_unscorable = True
                details[sname] = {"outcome": "UNSCORABLE", "reason": "series missing in P14"}
                continue

            def extract_p14(
                blk: dict[str, Any],
                s: str = sname,
                ctimes: list[float] = compare_times,
            ) -> list[Decimal] | None:
                t_map = {Fraction(str(t)): i for i, t in enumerate(blk[s]["times_s"])}
                vals = blk[s]["value"]
                res: list[Decimal] = []
                for t_out in ctimes:
                    tf = Fraction(str(t_out))
                    if tf not in t_map:
                        return None
                    res.append(dec_from_str(str(vals[t_map[tf]])))
                return res

            v1 = extract_p14(b1)
            v2 = extract_p14(b2)
            v3 = extract_p14(b3)
            if v1 is None or v2 is None or v3 is None:
                any_unscorable = True
                details[sname] = {
                    "outcome": "UNSCORABLE",
                    "reason": "missing compare_s times in P14",
                }
                continue

            ref_vals = [
                dec_from_str(ref_world["series"][sname]["value"][ref_times_map[Fraction(str(t))]])
                for t in compare_times
            ]
            d2 = max(abs(b - a) for a, b in zip(v1, v2, strict=True))
            d1 = max(abs(c - b) for b, c in zip(v2, v3, strict=True))
            err3 = max(abs(c - r) for c, r in zip(v3, ref_vals, strict=True))
            s3_steps = exact_step_count(compare_times[-1], h3)
            assert s3_steps is not None
            s_last = dec_from_str(
                ref_world["series"][sname]["scale"][ref_times_map[Fraction(str(compare_times[-1]))]]
            )
            e_round = constants.k4 * Decimal(s3_steps + 1) * U_DEC * s_last
            resolved = d1 > Decimal(10) * e_round and d2 > Decimal(10) * e_round
            q_val = _dec_log2(d2 / d1) if (d1 > 0 and d2 > 0) else None
            order_bad = (
                resolved and q_val is not None and not (Decimal("1.5") <= q_val <= Decimal("2.5"))
            )
            err_bad = err3 > honest_tau
            caught = err_bad and order_bad
            details[sname] = {
                "outcome": "CAUGHT" if caught else "NOT_CAUGHT",
                "err_h3": str(err3),
                "honest_tau": str(honest_tau),
                "q": str(q_val) if q_val is not None else None,
                "resolved": resolved,
            }
            if not caught:
                any_not_caught = True

    if any_not_caught:
        return (
            "NOT_CAUGHT",
            "P14 failed to exceed honest tau AND order window on all 3 series",
            details,
        )
    if any_unscorable:
        return "UNSCORABLE", "P14 missing required inputs or honest tau", details
    return "CAUGHT", "P14 failed both error at h3 and order on n_N, V_PN, theta", details


def score_dataset(
    *,
    inputs_path: Path,
    ref_paths_by_arm: dict[int, Path],
    table_dir: Path,
    strings_path: Path | None,
    constants_path: Path | None = None,
    retry_dir: Path | None = None,
    format_sample_hash_files: list[Path] | None = None,
    invented_inputs_path: Path | None = None,
    invented_ref_path: Path | None = None,
    write_retry_owed_path: Path | None = None,
    rehearsal_mode: bool = False,
) -> dict[str, Any]:
    """Full end-to-end C0 + table parsing + scoring + retry + plant + verdict pipeline."""
    # ------------------------------------------------------------------
    # Step 1: C0 verification BEFORE opening any table (CRITERIA.md §4)
    # ------------------------------------------------------------------
    c0_results: dict[str, C0Result] = {}
    if invented_ref_path is not None and invented_inputs_path is not None:
        inv_c0 = verify_reference_file(invented_ref_path, invented_inputs_path, expected_arm=0)
        c0_results["invented"] = inv_c0
        if not inv_c0.accepted and not rehearsal_mode:
            return {
                "stopped_before_tables": True,
                "reason": "reference_invented.json refused by C0",
                "c0": {
                    k: {"accepted": v.accepted, "reasons": v.refusal_reasons}
                    for k, v in c0_results.items()
                },
            }

    refs_by_arm: dict[int, dict[str, Any] | None] = {}
    ref_accepted_by_arm: dict[int, bool] = {}
    for arm_k, rpath in sorted(ref_paths_by_arm.items()):
        res = verify_reference_file(rpath, inputs_path, expected_arm=arm_k)
        c0_results[f"arm{arm_k}"] = res
        ref_accepted_by_arm[arm_k] = res.accepted
        refs_by_arm[arm_k] = res.data if res.accepted else None

    # Load worlds.json / inputs_invented.json
    parsed_inputs = strict_load_json(inputs_path)
    inputs_data: dict[str, Any] = parsed_inputs.data
    worlds_map: dict[str, dict[str, Any]] = inputs_data["worlds"]
    base_runs: list[dict[str, Any]] = list(inputs_data["runs"])
    retry_cfg: dict[str, Any] = inputs_data.get("retry", {})

    # ------------------------------------------------------------------
    # Step 2: Validate strings note & engine constants note
    # ------------------------------------------------------------------
    strings_res = load_and_validate_strings_note(strings_path)
    resolved_const_path = constants_path
    if resolved_const_path is None and strings_res.constants_note and strings_path is not None:
        cand = strings_path.parent / strings_res.constants_note
        if cand.is_file():
            resolved_const_path = cand
    constants_res: ConstantsNoteResult = load_and_validate_constants_note(
        resolved_const_path,
        expected_sha256=strings_res.constants_sha256 if strings_res.valid else None,
    )
    constants = constants_res.constants if constants_res.valid else CEILING_CONSTANTS

    # ------------------------------------------------------------------
    # Step 3: Load tables from table_dir (and retry_dir if provided)
    # ------------------------------------------------------------------
    fmt_hashes = load_format_sample_hashes(format_sample_hash_files or [])

    # Build map of all base registered runs + potential retry runs
    reg_runs_by_name: dict[str, dict[str, Any]] = {}
    for r in base_runs:
        rc = dict(r)
        rc["is_retry"] = False
        reg_runs_by_name[rc["name"]] = rc

    potential_retry_specs: dict[str, dict[str, Any]] = {}
    arm4_retry_h = retry_cfg.get("arm4_step_s")
    arm4_worlds = sorted({r["world"] for r in base_runs if r["arm"] == 4 and r["role"] == "judged"})
    if arm4_retry_h is not None:
        for w in arm4_worlds:
            rname = f"{w} h={arm4_retry_h} retry"
            potential_retry_specs[rname] = {
                "name": rname,
                "arm": 4,
                "world": w,
                "step": {"s": float(arm4_retry_h)},
                "role": "judged",
                "variant": None,
                "plant": None,
                "expects": None,
                "energy_check": {"cap": 0.002},
                "seed": None,
                "is_retry": True,
            }
    arm6_retry_seeds = retry_cfg.get("arm6_seeds", {})
    for w, rseed in arm6_retry_seeds.items():
        rname = f"{w} retry"
        potential_retry_specs[rname] = {
            "name": rname,
            "arm": 6,
            "world": w,
            "step": None,
            "role": "judged",
            "variant": None,
            "plant": None,
            "expects": None,
            "energy_check": None,
            "seed": int(rseed),
            "is_retry": True,
        }

    run_occurrences: dict[str, list[RunOccurrence]] = {}
    unregistered_runs_by_arm: dict[int, list[str]] = {3: [], 4: [], 5: [], 6: []}
    unparsed_arms: set[int] = set()
    format_sample_tables: list[str] = []
    format_sample_run_names: set[str] = set()
    table_reports: list[dict[str, Any]] = []
    record_sha_owners: dict[str, set[str]] = {}
    flags: list[str] = []

    def ingest_folder(folder: Path, is_retry_folder: bool) -> None:
        if not folder.is_dir():
            return
        sums, sum_errs = parse_sha256sums(folder / "SHA256SUMS")
        table_files = sorted(folder.glob("table_arm*.json"))
        for tpath in table_files:
            tname = tpath.name
            m_arm = re.match(r"^table_arm(\d+)\.json$", tname)
            file_arm = int(m_arm.group(1)) if m_arm else None
            actual_sha = sha256_file(tpath)
            t_faults: list[str] = []

            if actual_sha in fmt_hashes:
                format_sample_tables.append(str(tpath))
                try:
                    p_tmp = strict_load_json(tpath)
                    if isinstance(p_tmp.data, dict) and isinstance(p_tmp.data.get("runs"), dict):
                        for rn in p_tmp.data["runs"]:
                            format_sample_run_names.add(rn)
                except (OSError, json.JSONDecodeError):
                    pass
                table_reports.append(
                    {
                        "path": str(tpath),
                        "sha256": actual_sha,
                        "status": "REFUSED_FORMAT_SAMPLE",
                    }
                )
                continue

            if sum_errs:
                t_faults.extend(sum_errs)
            if tname not in sums:
                t_faults.append(f"{tname} missing from {folder.name}/SHA256SUMS")
            elif sums[tname] != actual_sha:
                t_faults.append(f"{tname} sha256 mismatch vs SHA256SUMS")

            try:
                parsed_t = strict_load_json(tpath)
            except (OSError, json.JSONDecodeError) as exc:
                if file_arm is not None and file_arm in (3, 4, 5, 6):
                    unparsed_arms.add(file_arm)
                table_reports.append(
                    {
                        "path": str(tpath),
                        "sha256": actual_sha,
                        "status": "UNPARSED",
                        "error": str(exc),
                    }
                )
                continue

            if parsed_t.has_duplicates:
                t_faults.append(f"{tname} contains duplicate JSON keys: {parsed_t.duplicate_keys}")

            tdata = parsed_t.data
            if not isinstance(tdata, dict):
                if file_arm is not None and file_arm in (3, 4, 5, 6):
                    unparsed_arms.add(file_arm)
                continue

            if not REQUIRED_TABLE_KEYS.issubset(tdata.keys()):
                t_faults.append(f"{tname} missing top-level keys")
            if tdata.get("kind") != TABLE_KIND_V3:
                t_faults.append(f"{tname} kind={tdata.get('kind')!r} != {TABLE_KIND_V3!r}")
            if not is_strict_int(tdata.get("arm")) or (
                file_arm is not None and tdata.get("arm") != file_arm
            ):
                t_faults.append(f"{tname} arm={tdata.get('arm')!r} != {file_arm!r}")
            if tdata.get("units") != EXPECTED_UNITS_V3:
                t_faults.append(f"{tname} units departing")

            runs_obj = tdata.get("runs")
            if isinstance(runs_obj, dict):
                for rname, rentry in parsed_t.iter_all_items(runs_obj):
                    if isinstance(rentry, dict):
                        rsha = rentry.get("record_sha256")
                        if is_hex64(rsha):
                            record_sha_owners.setdefault(rsha, set()).add(rname)

                    if rname not in reg_runs_by_name and rname not in potential_retry_specs:
                        # Unregistered run name: refused, nothing judged; arm at best INCONC
                        if file_arm in (3, 4, 5, 6):
                            unregistered_runs_by_arm[file_arm].append(rname)
                        else:
                            for ak in (3, 4, 5, 6):
                                unregistered_runs_by_arm[ak].append(rname)
                        flags.append(f"Unregistered run name {rname!r} in {tpath}")
                        continue

                    run_occurrences.setdefault(rname, []).append(
                        RunOccurrence(
                            run_name=rname,
                            entry=rentry,
                            parsed=parsed_t,
                            table_path=str(tpath),
                            table_arm=file_arm,
                            is_from_retry_dir=is_retry_folder,
                            table_faults=list(t_faults),
                        )
                    )

            table_reports.append(
                {
                    "path": str(tpath),
                    "sha256": actual_sha,
                    "status": "REFUSED_FAULTS" if t_faults else "OK",
                    "faults": t_faults,
                }
            )

    ingest_folder(table_dir, is_retry_folder=False)
    if retry_dir is not None:
        ingest_folder(retry_dir, is_retry_folder=True)

    duplicate_record_shas = {sha for sha, owners in record_sha_owners.items() if len(owners) > 1}

    # Helper to lookup reference for arm (in rehearsal_mode arm==0 holds all worlds)
    def get_ref_for_arm(arm: int) -> dict[str, Any] | None:
        if 0 in refs_by_arm:
            return refs_by_arm[0]
        return refs_by_arm.get(arm)

    def ref_is_accepted(arm: int) -> bool:
        if 0 in ref_accepted_by_arm:
            return ref_accepted_by_arm[0]
        return ref_accepted_by_arm.get(arm, False)

    # ------------------------------------------------------------------
    # Step 4: Assess every base registered run
    # ------------------------------------------------------------------
    assessments: dict[str, RunAssessment] = {}
    for rname, rspec in reg_runs_by_name.items():
        assessments[rname] = _assess_run(
            rspec,
            run_occurrences.get(rname, []),
            worlds_map[rspec["world"]],
            strings_res,
            base_runs,
            duplicate_record_shas,
            rname in format_sample_run_names,
        )

    # ------------------------------------------------------------------
    # Step 5: Score honest runs of Arms 3, 4, 5, 6 (first pass)
    # ------------------------------------------------------------------
    all_entries: list[dict[str, Any]] = []
    honest_s_tols: dict[tuple[str, str], Decimal] = {}
    retry_owed_runs: set[str] = set()
    arm4_owed_series: dict[str, set[str]] = {}
    arm6_owed_worlds: set[str] = set()

    # Arms 3 & 5 honest judged runs
    for rname, rspec in reg_runs_by_name.items():
        if rspec["role"] != "judged" or rspec["arm"] not in (3, 5):
            continue
        arm = int(rspec["arm"])
        world = rspec["world"]
        ref_a = get_ref_for_arm(arm)
        ref_w = ref_a["worlds"].get(world) if ref_a else None
        ref_c = ref_a["cases"].get(world) if ref_a else None
        all_entries.extend(
            _score_held_drive_run(assessments[rname], worlds_map[world], ref_w, ref_c, constants)
        )

    # Arm 4 honest single-run checks (C4.2, C4.3)
    ref_arm4 = get_ref_for_arm(4)
    for rname, rspec in reg_runs_by_name.items():
        if rspec["role"] != "judged" or rspec["arm"] != 4:
            continue
        world = rspec["world"]
        ref_w = ref_arm4["worlds"].get(world) if ref_arm4 else None
        ref_c = ref_arm4["cases"].get(world) if ref_arm4 else None
        all_entries.extend(
            _score_arm4_single_run(assessments[rname], worlds_map[world], ref_w, ref_c, constants)
        )

    # Arm 4 restart support run(s)
    restart_owner_map: dict[str, str] = {}
    for rname, rspec in reg_runs_by_name.items():
        if rspec["role"] == "support" and rspec["arm"] == 4:
            # Find uninterrupted twin (same world & step, role=judged)
            twins = [
                rn
                for rn, rs in reg_runs_by_name.items()
                if rs["role"] == "judged"
                and rs["arm"] == 4
                and rs["world"] == rspec["world"]
                and float_bits_equal(float(rs["step"]["s"]), float(rspec["step"]["s"]))
            ]
            if twins:
                twin_name = twins[0]
                restart_owner_map[rname] = twin_name
                all_entries.extend(
                    _score_restart_pair(
                        assessments[twin_name],
                        assessments[rname],
                        worlds_map[rspec["world"]],
                    )
                )

    # Arm 4 C4.1 first pass (triple h1 > h2 > h3)
    arm4_triples: dict[str, tuple[list[str], list[float]]] = {}
    for world in arm4_worlds:
        w_runs = [
            rspec
            for rspec in reg_runs_by_name.values()
            if rspec["arm"] == 4 and rspec["role"] == "judged" and rspec["world"] == world
        ]
        w_runs.sort(key=lambda rs: float(rs["step"]["s"]), reverse=True)
        if len(w_runs) == 3:
            rnames = [rs["name"] for rs in w_runs]
            rsteps = [float(rs["step"]["s"]) for rs in w_runs]
            arm4_triples[world] = (rnames, rsteps)
            if ref_arm4 is not None and world in ref_arm4.get("worlds", {}):
                ref_w = ref_arm4["worlds"][world]
                for sname in expected_series_for_world(worlds_map[world], 4):
                    non_e = [
                        t
                        for t in worlds_map[world]["compare_s"]
                        if structural_class(worlds_map[world], 4, sname, t) != "E"
                    ]
                    if not non_e:
                        continue
                    s_entry, owed = score_class_s_series(
                        world_name=world,
                        world_block=worlds_map[world],
                        series_name=sname,
                        triple_assesses=(
                            assessments[rnames[0]],
                            assessments[rnames[1]],
                            assessments[rnames[2]],
                        ),
                        triple_steps=(rsteps[0], rsteps[1], rsteps[2]),
                        ref_world=ref_w,
                        constants=constants,
                        is_retry=False,
                    )
                    all_entries.append(s_entry)
                    if "tolerance" in s_entry:
                        honest_s_tols[(world, sname)] = dec_from_str(s_entry["tolerance"])
                    if owed and arm4_retry_h is not None:
                        arm4_owed_series.setdefault(world, set()).add(sname)
                        retry_owed_runs.add(f"{world} h={arm4_retry_h} retry")

    # Arm 6 first pass (C6.1, C6.2, C6.3)
    ref_arm6 = get_ref_for_arm(6)
    arm6_judged_by_world: dict[str, str] = {}
    for rname, rspec in reg_runs_by_name.items():
        if rspec["arm"] != 6 or rspec["role"] != "judged":
            continue
        world = rspec["world"]
        arm6_judged_by_world[world] = rname
        all_entries.extend(
            _score_arm6_lane_invariants_and_books(assessments[rname], worlds_map[world])
        )
        if (
            ref_arm6 is not None
            and world in ref_arm6.get("register", {})
            and assessments[rname].can_judge_readouts
        ):
            occ = assessments[rname].occurrences[-1]
            m_lanes = int(worlds_map[world]["register"]["lanes"])
            lanes, errs = _extract_arm6_lanes(
                occ.entry,
                m_lanes,
                is_completed_honest=assessments[rname].is_completed_honest,
                is_plant=False,
            )
            if "forward" not in errs and "reverse" not in errs:
                z_entries, z_owed = score_arm6_z_stats(
                    run_name=rname,
                    world_name=world,
                    fwd_all=lanes["forward"],
                    rev_all=lanes["reverse"],
                    ref_reg=ref_arm6["register"][world],
                    is_retry=False,
                    run_refused_or_stopped=(
                        assessments[rname].is_refused_run
                        or assessments[rname].is_stop
                        or assessments[rname].checks_failed
                    ),
                    is_completed_honest=assessments[rname].is_completed_honest,
                )
                all_entries.extend(z_entries)
                if z_owed:
                    arm6_owed_worlds.add(world)
                    retry_owed_runs.add(f"{world} retry")
            else:
                all_entries.append(
                    {
                        "run": rname,
                        "world": world,
                        "arm": 6,
                        "check": "C6.3",
                        "series": "z_all",
                        "class": "Z",
                        "verdict": "REFUSED",
                        "reason": "missing or invalid forward/reverse lanes",
                    }
                )

    # Emit retry_owed.json if requested (CRITERIA.md §6)
    retry_owed_payload = {
        "kind": RETRY_OWED_KIND_V3,
        "runs": sorted(retry_owed_runs),
    }
    if write_retry_owed_path is not None:
        write_retry_owed_path.parent.mkdir(parents=True, exist_ok=True)
        write_retry_owed_path.write_text(
            json.dumps(retry_owed_payload, indent=1, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    # ------------------------------------------------------------------
    # Step 6: Process owed retries (and flag any unowed retry runs)
    # ------------------------------------------------------------------
    for rname in run_occurrences:
        if rname in potential_retry_specs and rname not in retry_owed_runs:
            flags.append(f"Un-owed retry run present and not judged: {rname!r}")

    for rname in sorted(retry_owed_runs):
        rspec = potential_retry_specs[rname]
        if rname not in run_occurrences:
            # Retry owed but not yet present (first pass without retry tables)
            continue
        assess_r = _assess_run(
            rspec,
            run_occurrences[rname],
            worlds_map[rspec["world"]],
            strings_res,
            base_runs,
            duplicate_record_shas,
            rname in format_sample_run_names,
        )
        assessments[rname] = assess_r
        reg_runs_by_name[rname] = rspec
        world = rspec["world"]

        if rspec["arm"] == 4:
            # Retry run's own R, E, D entries are judged
            ref_w = ref_arm4["worlds"].get(world) if ref_arm4 else None
            ref_c = ref_arm4["cases"].get(world) if ref_arm4 else None
            all_entries.extend(
                _score_arm4_single_run(assess_r, worlds_map[world], ref_w, ref_c, constants)
            )
            # Re-score owed S entries on finer triple (h2, h3, h4) + dropped coarse h1 check
            if ref_w is not None and world in arm4_triples:
                rnames, rsteps = arm4_triples[world]
                h4 = float(rspec["step"]["s"])
                owed_s = sorted(arm4_owed_series.get(world, set()))
                # Replace first-pass owed S entries for verdict purposes by tagging them superseded
                for ent in all_entries:
                    if (
                        ent.get("arm") == 4
                        and ent.get("world") == world
                        and ent.get("check") == "C4.1"
                        and ent.get("series") in owed_s
                        and not ent.get("is_retry")
                    ):
                        ent["superseded_by_retry"] = True

                for sname in owed_s:
                    s_entry, _ = score_class_s_series(
                        world_name=world,
                        world_block=worlds_map[world],
                        series_name=sname,
                        triple_assesses=(
                            assessments[rnames[1]],
                            assessments[rnames[2]],
                            assess_r,
                        ),
                        triple_steps=(rsteps[1], rsteps[2], h4),
                        ref_world=ref_w,
                        constants=constants,
                        is_retry=True,
                        dropped_coarse_assess=assessments[rnames[0]],
                        dropped_coarse_step=rsteps[0],
                    )
                    all_entries.append(s_entry)
                    if "tolerance" in s_entry:
                        honest_s_tols[(world, sname)] = dec_from_str(s_entry["tolerance"])

        elif rspec["arm"] == 6:
            # Retry run's own E, R, D entries are judged
            all_entries.extend(_score_arm6_lane_invariants_and_books(assess_r, worlds_map[world]))
            # Recompute EVERY Z entry of world over 2M combined lanes
            base_rname = arm6_judged_by_world[world]
            base_assess = assessments[base_rname]
            if (
                ref_arm6 is not None
                and world in ref_arm6.get("register", {})
                and base_assess.can_judge_readouts
                and assess_r.can_judge_readouts
            ):
                m_lanes = int(worlds_map[world]["register"]["lanes"])
                lanes1, errs1 = _extract_arm6_lanes(
                    base_assess.occurrences[-1].entry,
                    m_lanes,
                    is_completed_honest=base_assess.is_completed_honest,
                    is_plant=False,
                )
                lanes2, errs2 = _extract_arm6_lanes(
                    assess_r.occurrences[-1].entry,
                    m_lanes,
                    is_completed_honest=assess_r.is_completed_honest,
                    is_plant=False,
                )
                if (
                    "forward" not in errs1
                    and "reverse" not in errs1
                    and "forward" not in errs2
                    and "reverse" not in errs2
                ):
                    for ent in all_entries:
                        if (
                            ent.get("arm") == 6
                            and ent.get("world") == world
                            and ent.get("check") == "C6.3"
                            and not ent.get("is_retry")
                        ):
                            ent["superseded_by_retry"] = True
                    z_entries_2m, _ = score_arm6_z_stats(
                        run_name=base_rname,
                        world_name=world,
                        fwd_all=lanes1["forward"] + lanes2["forward"],
                        rev_all=lanes1["reverse"] + lanes2["reverse"],
                        ref_reg=ref_arm6["register"][world],
                        is_retry=True,
                        run_refused_or_stopped=(
                            base_assess.is_refused_run
                            or base_assess.is_stop
                            or assess_r.is_refused_run
                            or assess_r.is_stop
                        ),
                        is_completed_honest=(
                            base_assess.is_completed_honest and assess_r.is_completed_honest
                        ),
                    )
                    all_entries.extend(z_entries_2m)

    # ------------------------------------------------------------------
    # Step 7: Score Plants P1-P22 (CRITERIA.md §5.1, §5.2)
    # ------------------------------------------------------------------
    plants_reported_index = build_plants_reported_index(refs_by_arm)
    plant_scores = _score_all_plants(
        reg_runs_by_name=reg_runs_by_name,
        assessments=assessments,
        worlds_map=worlds_map,
        refs_by_arm=refs_by_arm,
        get_ref_for_arm=get_ref_for_arm,
        strings_res=strings_res,
        constants=constants,
        honest_s_tols=honest_s_tols,
        arm4_triples=arm4_triples,
        restart_owner_map=restart_owner_map,
        plants_reported_index=plants_reported_index,
    )

    # ------------------------------------------------------------------
    # Step 8: Aggregate Run, Arm, and Request Verdicts (CRITERIA.md §6)
    # ------------------------------------------------------------------
    active_entries = [e for e in all_entries if not e.get("superseded_by_retry")]

    # Group active entries by owning run
    entries_by_run: dict[str, list[dict[str, Any]]] = {}
    for ent in active_entries:
        entries_by_run.setdefault(ent["run"], []).append(ent)

    run_verdicts: dict[str, dict[str, Any]] = {}
    for rname, rspec in reg_runs_by_name.items():
        if rspec["role"] == "plant":
            continue
        assess = assessments[rname]
        own_entries = entries_by_run.get(rname, [])

        # Add D entry (C3.3 / C4.4 / C5.3 / C6.4)
        arm = int(rspec["arm"])
        d_check = {3: "C3.3", 4: "C4.4", 5: "C5.3", 6: "C6.4"}[arm]
        if assess.is_stop or assess.checks_failed:
            d_verdict = "FAIL"
            d_reason = assess.stop_reason
        elif assess.is_refused_run:
            d_verdict = "REFUSED"
            d_reason = (
                "missing"
                if assess.missing
                else (
                    "format sample table"
                    if assess.format_sample_refused
                    else (
                        "departing echo"
                        if assess.departing_echo
                        else (
                            "; ".join(assess.provenance_faults)
                            if assess.provenance_faults
                            else f"refused ({assess.refusal_kind})"
                        )
                    )
                )
            )
        else:
            d_verdict = "PASS"
            d_reason = ""

        # Determine run verdict
        any_entry_fail = any(e["verdict"] == "FAIL" for e in own_entries)
        any_entry_inconc_or_ref = any(e["verdict"] in ("INCONC", "REFUSED") for e in own_entries)

        # Stopped support run fails owning judged run; refused support caps owner at INCONC
        support_failed = False
        support_inconc = False
        for sup_name, owner in restart_owner_map.items():
            if owner == rname:
                sa = assessments[sup_name]
                if sa.is_stop or sa.checks_failed:
                    support_failed = True
                elif sa.is_refused_run:
                    support_inconc = True

        if any_entry_fail or d_verdict == "FAIL" or support_failed:
            r_vrd = "FAIL"
        elif (
            any_entry_inconc_or_ref
            or d_verdict != "PASS"
            or support_inconc
            or (rspec["role"] == "judged" and not own_entries)
        ):
            r_vrd = "INCONC"
        else:
            r_vrd = "PASS"

        run_verdicts[rname] = {
            "arm": arm,
            "world": rspec["world"],
            "role": rspec["role"],
            "verdict": r_vrd,
            "d_check": d_check,
            "d_verdict": d_verdict,
            "d_reason": d_reason,
            "entry_count": len(own_entries),
            "departing_echo": assess.departing_echo,
            "departing_echo_reasons": assess.departing_echo_reasons,
            "provenance_faults": assess.provenance_faults,
            "flags": assess.flags,
        }

    # Arm verdicts (Arms 3, 4, 5, 6)
    arm_verdicts: dict[int, dict[str, Any]] = {}
    for arm in (3, 4, 5, 6):
        arm_judged = [
            rv for rv in run_verdicts.values() if rv["arm"] == arm and rv["role"] == "judged"
        ]
        arm_support = [
            rv for rv in run_verdicts.values() if rv["arm"] == arm and rv["role"] == "support"
        ]
        arm_entries_count = sum(rv["entry_count"] for rv in arm_judged)
        reasons: list[str] = []

        if any(rv["verdict"] == "FAIL" for rv in arm_judged) or any(
            rv["verdict"] == "FAIL" for rv in arm_support
        ):
            a_vrd = "FAIL"
            reasons.append("at least one judged or support run failed")
        else:
            inconc_reasons: list[str] = []
            if not arm_judged or arm_entries_count == 0:
                inconc_reasons.append("no judged entries formed")
            if any(rv["verdict"] != "PASS" for rv in arm_judged):
                inconc_reasons.append("at least one judged run is not PASS")
            if any(rv["verdict"] != "PASS" for rv in arm_support):
                inconc_reasons.append("at least one support run is not PASS")
            if unregistered_runs_by_arm.get(arm):
                inconc_reasons.append(
                    f"unregistered runs in table: {unregistered_runs_by_arm[arm]}"
                )
            if arm in unparsed_arms:
                inconc_reasons.append("table failed to parse")
            if not ref_is_accepted(arm):
                inconc_reasons.append("reference refused by C0")
            if arm in (3, 4, 5) and not constants_res.valid:
                inconc_reasons.append("engine constants note refused (used ceilings)")
            if inconc_reasons:
                a_vrd = "INCONC"
                reasons.extend(inconc_reasons)
            else:
                a_vrd = "PASS"

        arm_verdicts[arm] = {
            "verdict": a_vrd,
            "reasons": reasons,
            "judged_entry_count": arm_entries_count,
        }

    # Request verdicts (FR-61 and FR-62)
    def aggregate_request(arms_req: tuple[int, ...], plants_req: tuple[str, ...]) -> dict[str, Any]:
        req_reasons: list[str] = []
        any_fail = False
        any_inconc = False
        for ak in arms_req:
            av = arm_verdicts[ak]["verdict"]
            if av == "FAIL":
                any_fail = True
                req_reasons.append(f"Arm {ak} FAIL")
            elif av != "PASS":
                any_inconc = True
                req_reasons.append(f"Arm {ak} {av}")
        for pid in plants_req:
            pv = plant_scores.get(pid, {}).get("outcome", "UNSCORABLE")
            if pv == "NOT_CAUGHT":
                any_fail = True
                req_reasons.append(f"Plant {pid} NOT_CAUGHT")
            elif pv != "CAUGHT":
                any_inconc = True
                req_reasons.append(f"Plant {pid} {pv}")
        if any_fail:
            vrd = "FAIL"
        elif any_inconc:
            vrd = "INCONC"
        else:
            vrd = "PASS"
        return {
            "verdict": vrd,
            "arms": list(arms_req),
            "plants": list(plants_req),
            "reasons": req_reasons,
            "note": (
                "Covers registered arms only; "
                "Arm 1 / Arm 2 independent acceptance recorded beside this verdict."
            ),
        }

    request_verdicts = {
        "FR-61": aggregate_request((3, 4, 5), FR61_PLANTS),
        "FR-62": aggregate_request((3, 4, 5, 6), FR62_PLANTS),
    }

    return {
        "stopped_before_tables": False,
        "c0": {
            k: {"accepted": v.accepted, "reasons": v.refusal_reasons} for k, v in c0_results.items()
        },
        "strings_note": {"valid": strings_res.valid, "errors": strings_res.errors},
        "constants_note": {
            "valid": constants_res.valid,
            "sha256": constants_res.sha256,
            "errors": constants_res.errors,
            "used_ceilings": not constants_res.valid,
        },
        "tables": table_reports,
        "format_sample_tables_refused": format_sample_tables,
        "retry_owed": retry_owed_payload,
        "entries": all_entries,
        "runs": run_verdicts,
        "arms": arm_verdicts,
        "plants": plant_scores,
        "requests": request_verdicts,
        "flags": flags,
    }


def _find_honest_run(
    reg_runs_by_name: dict[str, dict[str, Any]],
    world: str,
    step_s: float | None,
    *,
    role: str = "judged",
) -> str | None:
    for rname, rs in reg_runs_by_name.items():
        if rs.get("is_retry") or rs["role"] != role or rs["world"] != world:
            continue
        rstep = rs["step"]["s"] if isinstance(rs.get("step"), dict) else None
        if step_s is None and rstep is None:
            return rname
        if (
            step_s is not None
            and rstep is not None
            and float_bits_equal(float(rstep), float(step_s))
        ):
            return rname
    return None


def _discover_record_mapping_places(
    refs_by_arm: dict[int, dict[str, Any] | None],
    reg_runs_by_name: dict[str, dict[str, Any]],
) -> dict[str, list[tuple[str, float | None]]]:
    """Discover (world, step_s) places for record/mapping plants P10-P21 from refs or fallback."""
    places: dict[str, list[tuple[str, float | None]]] = {}
    for ref in refs_by_arm.values():
        if not isinstance(ref, dict):
            continue
        for row in ref.get("plants", []):
            pid = row.get("plant")
            if pid not in PLANT_SPECS or PLANT_SPECS[pid].kind == "engine":
                continue
            w = row.get("world")
            st = row.get("step_s")
            st_f = float(st) if st is not None else None
            pair = (w, st_f)
            lst = places.setdefault(pid, [])
            if pair not in lst:
                lst.append(pair)

    # Fallback to registered v3 places if a reference was refused by C0
    defaults: dict[str, list[tuple[str, float | None]]] = {
        "P10": [("L1-0", 0.00390625)],
        "P11": [("W4a", 0.0078125)],
        "P12": [("W4a", 0.0078125)],
        "P13": [("W4a", 0.0078125)],
        "P14": [("W4a", 0.0078125)],
        "P15": [("W4a", 0.0078125)],
        "P16": [("W4a", 0.015625)],
        "P17": [("T5f", 0.00390625)],
        "P18": [("G6a", None)],
        "P19": [("G6a", None)],
        "P20": [("G6a", None)],
        "P21": [("G6a", None), ("G6b", None), ("G6c", None)],
    }
    known_worlds = {rs["world"] for rs in reg_runs_by_name.values()}
    for pid, dpairs in defaults.items():
        if pid not in places and all(w in known_worlds for w, _ in dpairs):
            places[pid] = dpairs
    return places


def _score_all_plants(
    *,
    reg_runs_by_name: dict[str, dict[str, Any]],
    assessments: dict[str, RunAssessment],
    worlds_map: dict[str, dict[str, Any]],
    refs_by_arm: dict[int, dict[str, Any] | None],
    get_ref_for_arm: Any,
    strings_res: StringsNoteResult,
    constants: EngineConstants,
    honest_s_tols: dict[tuple[str, str], Decimal],
    arm4_triples: dict[str, tuple[list[str], list[float]]],
    restart_owner_map: dict[str, str],
    plants_reported_index: dict[
        tuple[str, str, str], dict[Fraction, tuple[Decimal, Decimal, Decimal]]
    ],
) -> dict[str, dict[str, Any]]:
    """Score all 22 plants P1-P22 per CRITERIA.md §5.1 and §5.2."""
    results: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Engine plants (P1-P9, P22) — places come from inputs["runs"]!
    # ------------------------------------------------------------------
    engine_runs_by_plant: dict[str, list[dict[str, Any]]] = {}
    for rs in reg_runs_by_name.values():
        if rs["role"] == "plant" and rs.get("plant"):
            engine_runs_by_plant.setdefault(rs["plant"], []).append(rs)

    for pid, spec in PLANT_SPECS.items():
        if spec.kind != "engine":
            continue
        p_runs = engine_runs_by_plant.get(pid, [])
        if not p_runs:
            results[pid] = {
                "plant": pid,
                "kind": "engine",
                "request": spec.request,
                "outcome": "UNSCORABLE",
                "reason": "no plant run registered in inputs",
                "places": [],
            }
            continue

        place_outcomes: list[dict[str, Any]] = []
        for prs in p_runs:
            prname = prs["name"]
            world = prs["world"]
            arm = int(prs["arm"])
            step_s = float(prs["step"]["s"])
            p_assess = assessments[prname]
            honest_name = _find_honest_run(reg_runs_by_name, world, step_s, role="judged")
            h_assess = assessments.get(honest_name) if honest_name else None

            # Check honest run availability
            if (
                h_assess is None
                or h_assess.is_refused_run
                or h_assess.is_stop
                or h_assess.checks_failed
            ):
                place_outcomes.append(
                    {
                        "run": prname,
                        "world": world,
                        "outcome": "UNSCORABLE",
                        "reason": f"honest run {honest_name!r} refused, stopped, or missing",
                    }
                )
                continue

            # Check plant run unscorable prerequisites
            if p_assess.missing or p_assess.format_sample_refused or p_assess.departing_echo:
                place_outcomes.append(
                    {
                        "run": prname,
                        "world": world,
                        "outcome": "UNSCORABLE",
                        "reason": "plant run missing, format-sample, or departing echo",
                    }
                )
                continue

            if p_assess.plant_unscorable_reasons:
                place_outcomes.append(
                    {
                        "run": prname,
                        "world": world,
                        "outcome": "UNSCORABLE",
                        "reason": "; ".join(p_assess.plant_unscorable_reasons),
                    }
                )
                continue

            occ = p_assess.occurrences[-1]
            status = occ.entry.get("status")
            has_prov_fault = p_assess.has_provenance_fault

            # Branch 1: Plant run was refused (evaluate stop path M1 + M2)
            if status == "refused":
                named_ledgers = {
                    strings_res.roles[r] for r in spec.stop_roles if r in strings_res.roles
                }
                ledger_to_roles: dict[str, set[str]] = {}
                for role_name in spec.stop_roles:
                    eng_ledger = strings_res.roles.get(role_name)
                    if eng_ledger is not None:
                        ledger_to_roles.setdefault(eng_ledger, set()).add(role_name)
                se = evaluate_plant_stop_path(
                    plant_id=pid,
                    run_name=prname,
                    refusal=occ.entry.get("refusal"),
                    step_s=step_s,
                    named_ledgers=named_ledgers,
                    all_ledgers=strings_res.ledgers,
                    plants_reported_index=plants_reported_index,
                    ledger_to_roles=ledger_to_roles,
                )
                outcome = se.outcome
                reason = se.reason
                if outcome == "CAUGHT" and has_prov_fault:
                    outcome = "UNSCORABLE"
                    reason = (
                        "catch downgraded to UNSCORABLE by provenance fault: "
                        f"{p_assess.provenance_faults}"
                    )
                place_outcomes.append(
                    {
                        "run": prname,
                        "world": world,
                        "outcome": outcome,
                        "reason": reason,
                        "clauses": se.clauses,
                    }
                )
                continue

            # Branch 2: Plant run completed -> score named completing checks
            ref_a = get_ref_for_arm(arm)
            if ref_a is None or world not in ref_a.get("worlds", {}):
                place_outcomes.append(
                    {
                        "run": prname,
                        "world": world,
                        "outcome": "UNSCORABLE",
                        "reason": "reference refused or missing for plant world",
                    }
                )
                continue
            ref_w = ref_a["worlds"][world]
            ref_c = ref_a["cases"].get(world)

            # Special P22 scoring rule (CRITERIA.md §5.1):
            # CAUGHT iff gap FAILS C3.1 AND both forward and reverse PASS C3.1!
            if spec.is_p22_blind_spot:
                p22_entries = _score_held_drive_run(
                    p_assess,
                    worlds_map[world],
                    ref_w,
                    ref_c,
                    constants,
                    is_plant=True,
                    series_filter={"cycle_one_way_gap_relative", "forward", "reverse"},
                )
                by_s: dict[str, list[dict[str, Any]]] = {
                    "cycle_one_way_gap_relative": [],
                    "forward": [],
                    "reverse": [],
                }
                for e in p22_entries:
                    if e["class"] == "R" and e["series"] in by_s:
                        by_s[e["series"]].append(e)

                if any(not by_s[k] for k in by_s) or any(
                    e["verdict"] in ("UNSCORABLE", "REFUSED") for lst in by_s.values() for e in lst
                ):
                    place_outcomes.append(
                        {
                            "run": prname,
                            "world": world,
                            "outcome": "UNSCORABLE",
                            "reason": "P22 missing, refused, or non-finite required entry",
                        }
                    )
                    continue

                gap_failed = any(e["verdict"] == "FAIL" for e in by_s["cycle_one_way_gap_relative"])
                fwd_passed = all(e["verdict"] == "PASS" for e in by_s["forward"])
                rev_passed = all(e["verdict"] == "PASS" for e in by_s["reverse"])
                if gap_failed and fwd_passed and rev_passed:
                    if has_prov_fault:
                        outcome = "UNSCORABLE"
                        reason = "P22 catch downgraded by provenance fault"
                    else:
                        outcome = "CAUGHT"
                        reason = (
                            "cycle_one_way_gap_relative FAILED C3.1 and forward/reverse PASSED C3.1"
                        )
                else:
                    outcome = "NOT_CAUGHT"
                    reason = (
                        f"P22 condition failed: gap_failed={gap_failed}, "
                        f"fwd_passed={fwd_passed}, rev_passed={rev_passed}"
                    )
                place_outcomes.append(
                    {
                        "run": prname,
                        "world": world,
                        "outcome": outcome,
                        "reason": reason,
                        "gap_failed": gap_failed,
                        "forward_passed": fwd_passed,
                        "reverse_passed": rev_passed,
                    }
                )
                continue

            # Standard completing engine plants (P1-P9)
            if arm in (3, 5):
                named = spec.completing_series_arm3 if arm == 3 else spec.completing_series_arm5
                p_entries = _score_held_drive_run(
                    p_assess,
                    worlds_map[world],
                    ref_w,
                    ref_c,
                    constants,
                    is_plant=True,
                    series_filter=set(named),
                )
                s_outcomes: dict[str, str] = {}
                for sn in named:
                    se_list = [e for e in p_entries if e["series"] == sn and e["class"] == "R"]
                    if not se_list:
                        s_outcomes[sn] = "UNSCORABLE"
                    elif any(e["verdict"] == "UNSCORABLE" for e in se_list):
                        s_outcomes[sn] = "UNSCORABLE"
                    elif any(e["verdict"] == "FAIL" for e in se_list):
                        s_outcomes[sn] = "CAUGHT"
                    elif any(e["verdict"] == "REFUSED" for e in se_list):
                        s_outcomes[sn] = "UNSCORABLE"
                    else:
                        s_outcomes[sn] = "NOT_CAUGHT"
            else:
                # Arm 4 completing engine plant (P7): C4.1 one-step S + C4.2 turns
                s_outcomes = {}
                for sn in spec.completing_series_arm4_s:
                    htau = honest_s_tols.get((world, sn))
                    if htau is None:
                        s_outcomes[f"C4.1:{sn}"] = "UNSCORABLE"
                    else:
                        out_s, _ = _score_one_step_s_plant(
                            occ.entry, occ.parsed, worlds_map[world], sn, ref_w, htau
                        )
                        s_outcomes[f"C4.1:{sn}"] = out_s
                if spec.completing_series_arm4_r:
                    r_entries = _score_arm4_single_run(
                        p_assess, worlds_map[world], ref_w, ref_c, constants, is_plant=True
                    )
                    for id_name in spec.completing_series_arm4_r:
                        id_list = [
                            e for e in r_entries if e["check"] == "C4.2" and e["series"] == id_name
                        ]
                        if not id_list or any(e["verdict"] == "UNSCORABLE" for e in id_list):
                            s_outcomes[f"C4.2:{id_name}"] = "UNSCORABLE"
                        elif any(e["verdict"] == "FAIL" for e in id_list):
                            s_outcomes[f"C4.2:{id_name}"] = "CAUGHT"
                        elif any(e["verdict"] == "REFUSED" for e in id_list):
                            s_outcomes[f"C4.2:{id_name}"] = "UNSCORABLE"
                        else:
                            s_outcomes[f"C4.2:{id_name}"] = "NOT_CAUGHT"

            # Combine series outcomes at this place (NOT_CAUGHT > UNSCORABLE > CAUGHT)
            if any(v == "NOT_CAUGHT" for v in s_outcomes.values()):
                outcome = "NOT_CAUGHT"
                reason = f"named check(s) passed: {s_outcomes}"
            elif any(v == "UNSCORABLE" for v in s_outcomes.values()) or not s_outcomes:
                outcome = "UNSCORABLE"
                reason = f"named check(s) unscorable: {s_outcomes}"
            elif has_prov_fault:
                outcome = "UNSCORABLE"
                reason = f"catch downgraded by provenance fault: {p_assess.provenance_faults}"
            else:
                outcome = "CAUGHT"
                reason = "every named check failed"

            place_outcomes.append(
                {
                    "run": prname,
                    "world": world,
                    "outcome": outcome,
                    "reason": reason,
                    "series_outcomes": s_outcomes,
                }
            )

        # Aggregate across places of this engine plant
        if any(p["outcome"] == "NOT_CAUGHT" for p in place_outcomes):
            overall = "NOT_CAUGHT"
        elif any(p["outcome"] == "UNSCORABLE" for p in place_outcomes):
            overall = "UNSCORABLE"
        else:
            overall = "CAUGHT"

        results[pid] = {
            "plant": pid,
            "kind": "engine",
            "request": spec.request,
            "outcome": overall,
            "places": place_outcomes,
        }

    # ------------------------------------------------------------------
    # Record & Mapping plants (P10-P21)
    # ------------------------------------------------------------------
    rm_places = _discover_record_mapping_places(refs_by_arm, reg_runs_by_name)

    def _make_synthetic_assess(
        base_assess: RunAssessment, new_entry: dict[str, Any]
    ) -> RunAssessment:
        return RunAssessment(
            run_spec=base_assess.run_spec,
            occurrences=[
                RunOccurrence(
                    run_name=base_assess.run_spec["name"],
                    entry=new_entry,
                    parsed=None,
                    table_path="<planted>",
                    table_arm=base_assess.run_spec["arm"],
                    is_from_retry_dir=False,
                )
            ],
        )

    def _honest_ready(rname: str | None) -> RunAssessment | None:
        if rname is None or rname not in assessments:
            return None
        ha = assessments[rname]
        if ha.is_refused_run or ha.is_stop or ha.checks_failed or not ha.occurrences:
            return None
        return ha

    # P10 (mapping: 1 output late -> C3.2 theta, drag_heat)
    p10_places = rm_places.get("P10", [])
    if p10_places:
        w, h = p10_places[0]
        ha = _honest_ready(_find_honest_run(reg_runs_by_name, w, h))
        if ha is None:
            results["P10"] = {
                "plant": "P10",
                "kind": "mapping",
                "request": "FR-62",
                "outcome": "UNSCORABLE",
                "reason": "honest run unavailable",
            }
        else:
            p_ent = make_p10_entry(ha.occurrences[-1].entry)
            pa = _make_synthetic_assess(ha, p_ent)
            ents = _score_held_drive_run(
                pa,
                worlds_map[w],
                None,
                None,
                constants,
                is_plant=True,
                series_filter={"theta", "drag_heat"},
            )
            th_fail = any(
                e["check"] == "C3.2" and e["series"] == "theta" and e["verdict"] == "FAIL"
                for e in ents
            )
            dh_fail = any(
                e["check"] == "C3.2" and e["series"] == "drag_heat" and e["verdict"] == "FAIL"
                for e in ents
            )
            results["P10"] = {
                "plant": "P10",
                "kind": "mapping",
                "request": "FR-62",
                "outcome": "CAUGHT" if (th_fail and dh_fail) else "NOT_CAUGHT",
                "reason": f"theta_fail={th_fail}, drag_heat_fail={dh_fail}",
            }
    else:
        results["P10"] = {
            "plant": "P10",
            "kind": "mapping",
            "request": "FR-62",
            "outcome": "UNSCORABLE",
            "reason": "no place",
        }

    # P11, P12, P13 (Arm 4 record plants: C4.2 identity + C4.1 one-step S)
    ref_arm4 = get_ref_for_arm(4)
    for pid, maker, s_name, id_name in (
        ("P11", lambda e, wb: make_p11_entry(e), "n_P", "material"),
        ("P12", lambda e, wb: make_p12_entry(e, wb), "theta", "turns"),
        ("P13", lambda e, wb: make_p13_entry(e), "drag_heat", "rotor_energy"),
    ):
        spec = PLANT_SPECS[pid]
        pl = rm_places.get(pid, [])
        if not pl:
            results[pid] = {
                "plant": pid,
                "kind": "record",
                "request": spec.request,
                "outcome": "UNSCORABLE",
                "reason": "no place",
            }
            continue
        w, h = pl[0]
        ha = _honest_ready(_find_honest_run(reg_runs_by_name, w, h))
        if ha is None or ref_arm4 is None or w not in ref_arm4.get("worlds", {}):
            results[pid] = {
                "plant": pid,
                "kind": "record",
                "request": spec.request,
                "outcome": "UNSCORABLE",
                "reason": "honest run or reference unavailable",
            }
            continue
        htau = honest_s_tols.get((w, s_name))
        if htau is None:
            results[pid] = {
                "plant": pid,
                "kind": "record",
                "request": spec.request,
                "outcome": "UNSCORABLE",
                "reason": "honest S tau unavailable",
            }
            continue
        p_ent = maker(ha.occurrences[-1].entry, worlds_map[w])
        pa = _make_synthetic_assess(ha, p_ent)
        s_out, s_reason = _score_one_step_s_plant(
            p_ent, None, worlds_map[w], s_name, ref_arm4["worlds"][w], htau
        )
        r_ents = _score_arm4_single_run(
            pa,
            worlds_map[w],
            ref_arm4["worlds"][w],
            ref_arm4["cases"].get(w),
            constants,
            is_plant=True,
        )
        id_ents = [e for e in r_ents if e["check"] == "C4.2" and e["series"] == id_name]
        if not id_ents or any(e["verdict"] == "UNSCORABLE" for e in id_ents):
            id_out = "UNSCORABLE"
        elif any(e["verdict"] == "FAIL" for e in id_ents):
            id_out = "CAUGHT"
        else:
            id_out = "NOT_CAUGHT"

        if "NOT_CAUGHT" in (s_out, id_out):
            ov = "NOT_CAUGHT"
        elif "UNSCORABLE" in (s_out, id_out):
            ov = "UNSCORABLE"
        else:
            ov = "CAUGHT"
        results[pid] = {
            "plant": pid,
            "kind": "record",
            "request": spec.request,
            "outcome": ov,
            "c41_outcome": s_out,
            "c41_reason": s_reason,
            "c42_outcome": id_out,
        }

    # P14 (Euler at 3 steps)
    p14_pl = rm_places.get("P14", [])
    if p14_pl and ref_arm4 is not None:
        w = p14_pl[0][0]
        if w in arm4_triples and all(_honest_ready(rn) is not None for rn in arm4_triples[w][0]):
            rsteps = arm4_triples[w][1]
            out14, r14, det14 = _score_p14_plant(
                w,
                worlds_map[w],
                (rsteps[0], rsteps[1], rsteps[2]),
                ref_arm4,
                honest_s_tols,
                constants,
            )
            results["P14"] = {
                "plant": "P14",
                "kind": "record",
                "request": "FR-62",
                "outcome": out14,
                "reason": r14,
                "details": det14,
            }
        else:
            results["P14"] = {
                "plant": "P14",
                "kind": "record",
                "request": "FR-62",
                "outcome": "UNSCORABLE",
                "reason": "honest Arm 4 triple unavailable",
            }
    else:
        results["P14"] = {
            "plant": "P14",
            "kind": "record",
            "request": "FR-62",
            "outcome": "UNSCORABLE",
            "reason": "no place or reference refused",
        }

    # P15 (lock creep on theta -> C4.3 lock)
    p15_pl = rm_places.get("P15", [])
    if p15_pl:
        w, h = p15_pl[0]
        ha = _honest_ready(_find_honest_run(reg_runs_by_name, w, h))
        if ha is None:
            results["P15"] = {
                "plant": "P15",
                "kind": "record",
                "request": "FR-61",
                "outcome": "UNSCORABLE",
                "reason": "honest run unavailable",
            }
        else:
            p_ent = make_p15_entry(ha.occurrences[-1].entry, worlds_map[w])
            pa = _make_synthetic_assess(ha, p_ent)
            r_ents = _score_arm4_single_run(pa, worlds_map[w], None, None, constants, is_plant=True)
            lock_fails = any(
                e["check"] == "C4.3" and e["series"] == "theta@lock" and e["verdict"] == "FAIL"
                for e in r_ents
            )
            results["P15"] = {
                "plant": "P15",
                "kind": "record",
                "request": "FR-61",
                "outcome": "CAUGHT" if lock_fails else "NOT_CAUGHT",
            }
    else:
        results["P15"] = {
            "plant": "P15",
            "kind": "record",
            "request": "FR-61",
            "outcome": "UNSCORABLE",
            "reason": "no place",
        }

    # P16 (restart 1 output late -> C4.3 restart on theta)
    p16_pl = rm_places.get("P16", [])
    if p16_pl:
        w, h = p16_pl[0]
        twin_name = _find_honest_run(reg_runs_by_name, w, h, role="judged")
        sup_name = _find_honest_run(reg_runs_by_name, w, h, role="support")
        ha_t = _honest_ready(twin_name)
        ha_s = _honest_ready(sup_name)
        if ha_t is None or ha_s is None:
            results["P16"] = {
                "plant": "P16",
                "kind": "mapping",
                "request": "FR-61",
                "outcome": "UNSCORABLE",
                "reason": "twin or restart run unavailable",
            }
        else:
            r_ents = _score_restart_pair(
                ha_t, ha_s, worlds_map[w], shift_twin_by_one=True, series_filter={"theta"}
            )
            rst_fail = any(e["verdict"] == "FAIL" for e in r_ents)
            results["P16"] = {
                "plant": "P16",
                "kind": "mapping",
                "request": "FR-61",
                "outcome": "CAUGHT" if rst_fail else "NOT_CAUGHT",
            }
    else:
        results["P16"] = {
            "plant": "P16",
            "kind": "mapping",
            "request": "FR-61",
            "outcome": "UNSCORABLE",
            "reason": "no place",
        }

    # P17 (T5f zero-torque creep on theta -> C5.2)
    p17_pl = rm_places.get("P17", [])
    if p17_pl:
        w, h = p17_pl[0]
        ha = _honest_ready(_find_honest_run(reg_runs_by_name, w, h))
        if ha is None or h is None:
            results["P17"] = {
                "plant": "P17",
                "kind": "record",
                "request": "FR-61",
                "outcome": "UNSCORABLE",
                "reason": "honest run unavailable",
            }
        else:
            p_ent = make_p17_entry(ha.occurrences[-1].entry, worlds_map[w], h)
            pa = _make_synthetic_assess(ha, p_ent)
            ents = _score_held_drive_run(
                pa, worlds_map[w], None, None, constants, is_plant=True, series_filter={"theta"}
            )
            z_fail = any(
                e["check"] == "C5.2"
                and e["series"] == "theta@zero_torque_hold"
                and e["verdict"] == "FAIL"
                for e in ents
            )
            results["P17"] = {
                "plant": "P17",
                "kind": "record",
                "request": "FR-61",
                "outcome": "CAUGHT" if z_fail else "NOT_CAUGHT",
            }
    else:
        results["P17"] = {
            "plant": "P17",
            "kind": "record",
            "request": "FR-61",
            "outcome": "UNSCORABLE",
            "reason": "no place",
        }

    # P18, P19, P20 (Arm 6 record plants on G6a / invented arm6 world)
    for pid, maker, check_name, series_list in (
        (
            "P18",
            lambda e, wb: make_p18_entry(e),
            "C6.1",
            ("supplied_drive_hi", "supplied_drive_lo", "supplied_load_lo", "supplied_load_hi"),
        ),
        ("P19", lambda e, wb: make_p19_entry(e), "C6.1", ("final",)),
        ("P20", lambda e, wb: make_p20_entry(e, wb), "C6.2", ("reservoir_work", "heat")),
    ):
        pl = rm_places.get(pid, [])
        if not pl:
            results[pid] = {
                "plant": pid,
                "kind": "record",
                "request": "FR-62",
                "outcome": "UNSCORABLE",
                "reason": "no place",
            }
            continue
        w, _ = pl[0]
        ha = _honest_ready(_find_honest_run(reg_runs_by_name, w, None))
        if ha is None:
            results[pid] = {
                "plant": pid,
                "kind": "record",
                "request": "FR-62",
                "outcome": "UNSCORABLE",
                "reason": "honest Arm 6 run unavailable",
            }
            continue
        p_ent = maker(ha.occurrences[-1].entry, worlds_map[w])
        pa = _make_synthetic_assess(ha, p_ent)
        ents = _score_arm6_lane_invariants_and_books(pa, worlds_map[w], is_plant=True)
        ok_all_fail = all(
            any(
                e["check"] == check_name and e["series"] == sn and e["verdict"] == "FAIL"
                for e in ents
            )
            for sn in series_list
        )
        results[pid] = {
            "plant": pid,
            "kind": "record",
            "request": "FR-62",
            "outcome": "CAUGHT" if ok_all_fail else "NOT_CAUGHT",
        }

    # P21 (Arm 6 mapping: each world scored against next world's reference on z_L, |z_L| > 6)
    ref_arm6 = get_ref_for_arm(6)
    p21_pl = rm_places.get("P21", [])
    if p21_pl and ref_arm6 is not None:
        ordered_w = sorted({w for w, _ in p21_pl})
        if len(ordered_w) < 2:
            results["P21"] = {
                "plant": "P21",
                "kind": "mapping",
                "request": "FR-62",
                "outcome": "UNSCORABLE",
                "reason": "fewer than 2 Arm 6 worlds for P21 mapping",
            }
        else:
            p21_details: list[dict[str, Any]] = []
            for idx, w in enumerate(ordered_w):
                next_w = ordered_w[(idx + 1) % len(ordered_w)]
                ha = _honest_ready(_find_honest_run(reg_runs_by_name, w, None))
                if ha is None or next_w not in ref_arm6.get("register", {}):
                    p21_details.append({"world": w, "target_ref": next_w, "outcome": "UNSCORABLE"})
                    continue
                m_lanes = int(worlds_map[w]["register"]["lanes"])
                lanes, errs = _extract_arm6_lanes(
                    ha.occurrences[-1].entry, m_lanes, is_completed_honest=False, is_plant=True
                )
                if "forward" in errs or "reverse" in errs:
                    p21_details.append({"world": w, "target_ref": next_w, "outcome": "UNSCORABLE"})
                    continue
                z_ents, _ = score_arm6_z_stats(
                    run_name=ha.run_spec["name"],
                    world_name=w,
                    fwd_all=lanes["forward"],
                    rev_all=lanes["reverse"],
                    ref_reg=ref_arm6["register"][next_w],
                    is_retry=False,
                    run_refused_or_stopped=False,
                    is_completed_honest=True,
                )
                ratio_ent = next((e for e in z_ents if e["series"] == "ratio"), None)
                if ratio_ent is None or ratio_ent["verdict"] == "REFUSED":
                    p21_details.append({"world": w, "target_ref": next_w, "outcome": "UNSCORABLE"})
                elif ratio_ent["verdict"] == "FAIL":
                    p21_details.append(
                        {
                            "world": w,
                            "target_ref": next_w,
                            "outcome": "CAUGHT",
                            "z_L": ratio_ent.get("z"),
                        }
                    )
                else:
                    # Strictly |z_L| <= 6 -> NOT_CAUGHT (even if in (4.5, 6] band)
                    p21_details.append(
                        {
                            "world": w,
                            "target_ref": next_w,
                            "outcome": "NOT_CAUGHT",
                            "z_L": ratio_ent.get("z"),
                        }
                    )
            if any(d["outcome"] == "NOT_CAUGHT" for d in p21_details):
                ov21 = "NOT_CAUGHT"
            elif any(d["outcome"] == "UNSCORABLE" for d in p21_details):
                ov21 = "UNSCORABLE"
            else:
                ov21 = "CAUGHT"
            results["P21"] = {
                "plant": "P21",
                "kind": "mapping",
                "request": "FR-62",
                "outcome": ov21,
                "places": p21_details,
            }
    else:
        results["P21"] = {
            "plant": "P21",
            "kind": "mapping",
            "request": "FR-62",
            "outcome": "UNSCORABLE",
            "reason": "no place or Arm 6 reference refused",
        }

    return results
