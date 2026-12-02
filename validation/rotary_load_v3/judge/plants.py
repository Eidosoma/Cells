"""Plant definitions (P1-P22), M1/M2 stop-message parsing, and record/mapping plant builders."""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
from typing import Any

from .math_v3 import (
    CALC_PREC,
    N_F,
    U_DEC,
    dec_from_float,
    dec_from_str,
    exact_step_count,
    merged_schedule_segments,
    world_gamma_rad,
    world_theta_step,
)
from .schema import is_finite_real

NUM_PATTERN = r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"

FR61_PLANTS = ("P5", "P6", "P8", "P9", "P13", "P15", "P16", "P17")
FR62_PLANTS = (
    "P1",
    "P2",
    "P3",
    "P4",
    "P7",
    "P10",
    "P11",
    "P12",
    "P14",
    "P18",
    "P19",
    "P20",
    "P21",
    "P22",
)


@dataclass(frozen=True)
class PlantSpec:
    """Metadata and scoring specification for one plant P1-P22 (CRITERIA.md §5)."""

    plant_id: str
    kind: str  # "engine", "record", "mapping"
    request: str  # "FR-61" or "FR-62"
    stop_roles: tuple[str, ...] = ()
    completing_series_arm3: tuple[str, ...] = ()
    completing_series_arm4_s: tuple[str, ...] = ()
    completing_series_arm4_r: tuple[str, ...] = ()
    completing_series_arm5: tuple[str, ...] = ()
    is_p22_blind_spot: bool = False


PLANT_SPECS: dict[str, PlantSpec] = {
    "P1": PlantSpec(
        "P1",
        "engine",
        "FR-62",
        stop_roles=("rotor_energy",),
        completing_series_arm3=("population_work",),
    ),
    "P2": PlantSpec(
        "P2",
        "engine",
        "FR-62",
        stop_roles=("energy",),
        completing_series_arm3=(
            "omega",
            "theta",
            "forward",
            "reverse",
            "external_work",
            "population_work",
            "kinetic_heat",
        ),
    ),
    "P3": PlantSpec(
        "P3", "engine", "FR-62", stop_roles=("rotor_turns",), completing_series_arm3=("theta",)
    ),
    "P4": PlantSpec(
        "P4",
        "engine",
        "FR-62",
        completing_series_arm3=(
            "omega",
            "theta",
            "drag_heat",
            "population_work",
            "kinetic_heat",
            "forward",
            "reverse",
        ),
        completing_series_arm5=(
            "omega",
            "theta",
            "drag_heat",
            "external_work",
            "population_work",
            "kinetic_heat",
            "forward",
            "reverse",
        ),
    ),
    "P5": PlantSpec(
        "P5", "engine", "FR-61", stop_roles=("rotor_energy",), completing_series_arm5=("drag_heat",)
    ),
    "P6": PlantSpec(
        "P6",
        "engine",
        "FR-61",
        completing_series_arm3=(
            "omega",
            "theta",
            "drag_heat",
            "population_work",
            "kinetic_heat",
            "forward",
            "reverse",
        ),
        completing_series_arm5=("omega", "theta", "drag_heat", "external_work"),
    ),
    "P7": PlantSpec(
        "P7",
        "engine",
        "FR-62",
        stop_roles=("material", "energy"),
        completing_series_arm4_s=("n_P", "n_N", "V_PN"),
        completing_series_arm4_r=("turns",),
    ),
    "P8": PlantSpec(
        "P8", "engine", "FR-61", stop_roles=("rotor_turns",), completing_series_arm3=("theta",)
    ),
    "P9": PlantSpec(
        "P9", "engine", "FR-61", stop_roles=("rotor_energy",), completing_series_arm3=("theta",)
    ),
    "P10": PlantSpec("P10", "mapping", "FR-62"),
    "P11": PlantSpec(
        "P11",
        "record",
        "FR-62",
        completing_series_arm4_s=("n_P",),
        completing_series_arm4_r=("material",),
    ),
    "P12": PlantSpec(
        "P12",
        "record",
        "FR-62",
        completing_series_arm4_s=("theta",),
        completing_series_arm4_r=("turns",),
    ),
    "P13": PlantSpec(
        "P13",
        "record",
        "FR-61",
        completing_series_arm4_s=("drag_heat",),
        completing_series_arm4_r=("rotor_energy",),
    ),
    "P14": PlantSpec("P14", "record", "FR-62", completing_series_arm4_s=("n_N", "V_PN", "theta")),
    "P15": PlantSpec("P15", "record", "FR-61"),
    "P16": PlantSpec("P16", "mapping", "FR-61"),
    "P17": PlantSpec("P17", "record", "FR-61"),
    "P18": PlantSpec("P18", "record", "FR-62"),
    "P19": PlantSpec("P19", "record", "FR-62"),
    "P20": PlantSpec("P20", "record", "FR-62"),
    "P21": PlantSpec("P21", "mapping", "FR-62"),
    "P22": PlantSpec("P22", "engine", "FR-62", is_p22_blind_spot=True),
}


@dataclass(frozen=True)
class ParsedClause:
    """One `<ledger> ledger:` clause parsed from a refusal message (CRITERIA.md §3.6)."""

    ledger: str
    unit: str
    complete: bool
    residual_str: str | None = None
    tolerance_str: str | None = None
    residual: Decimal | None = None
    tolerance: Decimal | None = None
    half_ulp: Decimal | None = None
    m1_valid: bool = False


def printed_half_ulp(num_str: str) -> Decimal:
    """Half a unit in the last printed digit: 0.5 * 10^(E - f) (CRITERIA.md §3.6)."""
    s = num_str.strip()
    if "e" in s or "E" in s:
        mant, exp_s = re.split(r"[eE]", s, maxsplit=1)
        exp_val = int(exp_s)
    else:
        mant = s
        exp_val = 0
    if "." in mant:
        frac_digits = len(mant.split(".", 1)[1])
    else:
        frac_digits = 0
    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        return Decimal("0.5") * (Decimal(10) ** (exp_val - frac_digits))


def parse_stop_clauses(message: str, ledgers: dict[str, str]) -> list[ParsedClause]:
    """Parse every `<ledger> ledger:` clause in ``message`` per CRITERIA.md §3.6.

    Guards against substring matches (e.g. ``energy`` inside ``rotor_energy``) by
    requiring `(?<![A-Za-z0-9_])` before the ledger name and matching longest names first.
    """
    if not isinstance(message, str) or not ledgers:
        return []

    sorted_names = sorted(ledgers.keys(), key=len, reverse=True)
    alt = "|".join(re.escape(name) for name in sorted_names)
    clause_re = re.compile(rf"(?<![A-Za-z0-9_])({alt}) ledger:")

    clauses: list[ParsedClause] = []
    for m in clause_re.finditer(message):
        ledger = m.group(1)
        unit = ledgers[ledger]
        tail = message[m.end() :]
        u_esc = re.escape(unit)
        occ_re = re.compile(
            rf"^ residual ({NUM_PATTERN}) {u_esc}, "
            rf"tolerance ({NUM_PATTERN}) {u_esc}(?![A-Za-z0-9_/%])"
        )
        om = occ_re.match(tail)
        if not om:
            clauses.append(ParsedClause(ledger=ledger, unit=unit, complete=False, m1_valid=False))
            continue
        res_s, tol_s = om.group(1), om.group(2)
        try:
            res_d = dec_from_str(res_s)
            tol_d = dec_from_str(tol_s)
            h_ulp = printed_half_ulp(res_s)
        except (InvalidOperation, ValueError):
            clauses.append(
                ParsedClause(
                    ledger=ledger,
                    unit=unit,
                    complete=False,
                    residual_str=res_s,
                    tolerance_str=tol_s,
                    m1_valid=False,
                )
            )
            continue
        m1_ok = tol_d > 0 and abs(res_d) > tol_d
        clauses.append(
            ParsedClause(
                ledger=ledger,
                unit=unit,
                complete=True,
                residual_str=res_s,
                tolerance_str=tol_s,
                residual=res_d,
                tolerance=tol_d,
                half_ulp=h_ulp,
                m1_valid=m1_ok,
            )
        )
    return clauses


def message_meets_m1_form(message: str, ledgers: dict[str, str]) -> bool:
    """True iff message has >=1 complete finite occurrence with |residual| > tolerance > 0."""
    return any(c.m1_valid for c in parse_stop_clauses(message, ledgers))


@dataclass
class StopEvalResult:
    """Result of evaluating M1 and M2 on a plant's stop path."""

    outcome: str  # "CAUGHT", "NOT_CAUGHT", "UNSCORABLE"
    reason: str
    clauses: list[dict[str, Any]] = field(default_factory=list)
    m1_holds: bool = False
    m2_holds: bool | None = None


def build_plants_reported_index(
    refs_by_arm: dict[int, dict[str, Any] | None],
) -> dict[tuple[str, str, str], dict[Fraction, tuple[Decimal, Decimal, Decimal]]]:
    """Index ``plants_reported`` by ``(plant, run_name, ledger) -> {t: (R_p, s_R, tau_R)}``."""
    index: dict[tuple[str, str, str], dict[Fraction, tuple[Decimal, Decimal, Decimal]]] = {}
    for ref in refs_by_arm.values():
        if not isinstance(ref, dict):
            continue
        for item in ref.get("plants_reported", []):
            if not isinstance(item, dict):
                continue
            pid = item.get("plant")
            rname = item.get("run")
            ledger = item.get("ledger")
            times = item.get("times_s")
            res_l = item.get("residual")
            sc_l = item.get("scale")
            tr_l = item.get("truncation")
            if not (
                isinstance(pid, str)
                and isinstance(rname, str)
                and isinstance(ledger, str)
                and isinstance(times, list)
                and isinstance(res_l, list)
                and isinstance(sc_l, list)
                and isinstance(tr_l, list)
                and len(times) == len(res_l) == len(sc_l) == len(tr_l)
            ):
                continue
            tmap: dict[Fraction, tuple[Decimal, Decimal, Decimal]] = {}
            for tv, rv, sv, trv in zip(times, res_l, sc_l, tr_l, strict=True):
                try:
                    tmap[Fraction(str(tv))] = (
                        dec_from_str(str(rv)),
                        dec_from_str(str(sv)),
                        dec_from_str(str(trv)),
                    )
                except (InvalidOperation, ValueError):
                    continue
            index[(pid, rname, ledger)] = tmap
    return index


def evaluate_plant_stop_path(
    *,
    plant_id: str,
    run_name: str,
    refusal: dict[str, Any] | None,
    step_s: float | None,
    named_ledgers: set[str],
    all_ledgers: dict[str, str],
    plants_reported_index: dict[
        tuple[str, str, str], dict[Fraction, tuple[Decimal, Decimal, Decimal]]
    ],
    ledger_to_roles: dict[str, set[str]] | None = None,
) -> StopEvalResult:
    """Evaluate M1 and M2 on a refused plant run per CRITERIA.md §3.6, T11, T12."""
    if not isinstance(refusal, dict):
        return StopEvalResult(outcome="UNSCORABLE", reason="refusal object missing")
    kind = refusal.get("kind")
    msg = refusal.get("message")
    if not isinstance(msg, str):
        return StopEvalResult(outcome="UNSCORABLE", reason="refusal message missing")

    clauses = parse_stop_clauses(msg, all_ledgers)
    meets_m1 = any(c.m1_valid for c in clauses)
    is_stop = (kind == "check") or meets_m1
    if not is_stop:
        return StopEvalResult(
            outcome="UNSCORABLE",
            reason=f"refused with kind={kind!r} and no M1 occurrence",
        )

    if not clauses:
        return StopEvalResult(
            outcome="NOT_CAUGHT",
            reason="stop message names no ledger of the strings note (M1 failed)",
            m1_holds=False,
        )

    row_clauses = [c for c in clauses if c.ledger in named_ledgers]
    clause_records: list[dict[str, Any]] = [
        {
            "ledger": c.ledger,
            "is_row_clause": c.ledger in named_ledgers,
            "complete": c.complete,
            "m1_valid": c.m1_valid,
            "residual": c.residual_str,
            "tolerance": c.tolerance_str,
        }
        for c in clauses
    ]

    if not row_clauses:
        return StopEvalResult(
            outcome="UNSCORABLE",
            reason="stopped by ledger(s) outside the plant row's named ledgers",
            clauses=clause_records,
            m1_holds=False,
        )

    if not all(c.m1_valid for c in row_clauses):
        return StopEvalResult(
            outcome="NOT_CAUGHT",
            reason="M1 failed on at least one row clause",
            clauses=clause_records,
            m1_holds=False,
        )

    # M1 holds on every row clause. Now evaluate M2 on every row clause individually.
    t_stop = refusal.get("time_s")
    if not is_finite_real(t_stop) or step_s is None:
        return StopEvalResult(
            outcome="UNSCORABLE",
            reason="M2 unformed: refusal.time_s or step_s invalid",
            clauses=clause_records,
            m1_holds=True,
            m2_holds=None,
        )
    s_stop = exact_step_count(float(t_stop), step_s)
    if s_stop is None or s_stop < 1:
        return StopEvalResult(
            outcome="UNSCORABLE",
            reason=f"M2 unformed: time_s={t_stop} is not a positive step time of h={step_s}",
            clauses=clause_records,
            m1_holds=True,
            m2_holds=None,
        )

    t_stop_frac = Fraction(str(t_stop))
    any_m2_failed = False
    any_m2_unformed = False

    with localcontext() as ctx:
        ctx.prec = CALC_PREC
        for idx, c in enumerate(clauses):
            if c.ledger not in named_ledgers:
                continue
            assert c.residual is not None and c.tolerance is not None and c.half_ulp is not None
            tmap = plants_reported_index.get((plant_id, run_name, c.ledger))
            if tmap is None and ledger_to_roles:
                for role_name in sorted(ledger_to_roles.get(c.ledger, ())):
                    tmap = plants_reported_index.get((plant_id, run_name, role_name))
                    if tmap is not None:
                        break
            if tmap is None or t_stop_frac not in tmap:
                clause_records[idx]["m2_status"] = "UNFORMED"
                any_m2_unformed = True
                continue
            r_p, s_r, tau_r = tmap[t_stop_frac]
            dist = abs(abs(c.residual) - abs(r_p))
            bound = (
                c.tolerance + c.half_ulp + Decimal(32) * Decimal(s_stop + 1) * U_DEC * s_r + tau_r
            )
            holds = dist <= bound
            clause_records[idx]["m2_status"] = "PASS" if holds else "FAIL"
            clause_records[idx]["m2_distance"] = str(dist)
            clause_records[idx]["m2_bound"] = str(bound)
            if not holds:
                any_m2_failed = True

    if any_m2_failed:
        return StopEvalResult(
            outcome="NOT_CAUGHT",
            reason="M2 failed on at least one row clause",
            clauses=clause_records,
            m1_holds=True,
            m2_holds=False,
        )
    if any_m2_unformed:
        return StopEvalResult(
            outcome="UNSCORABLE",
            reason="M2 unformed: missing plants_reported reference data",
            clauses=clause_records,
            m1_holds=True,
            m2_holds=None,
        )
    return StopEvalResult(
        outcome="CAUGHT",
        reason="stopped with M1 and M2 holding on every row clause",
        clauses=clause_records,
        m1_holds=True,
        m2_holds=True,
    )


# ---------------------------------------------------------------------------
# Record & mapping plant constructors (LAWS.md §11, P10-P21)
# ---------------------------------------------------------------------------


def make_p10_entry(honest_entry: dict[str, Any]) -> dict[str, Any]:
    """P10: rows read one output late: y_p(t_k) = y(t_{k+1}) for k < K_last."""
    p = copy.deepcopy(honest_entry)
    t_old = p["t"]
    if len(t_old) < 2:
        return p
    p["t"] = list(t_old[:-1])
    for sname, vals in list(p["series"].items()):
        if isinstance(vals, list) and len(vals) == len(t_old):
            p["series"][sname] = list(vals[1:])
    return p


def make_p11_entry(honest_entry: dict[str, Any]) -> dict[str, Any]:
    """P11: n_{P,p}(t) = n_P(0) at every row (source pool never debited)."""
    p = copy.deepcopy(honest_entry)
    np_vals = p["series"].get("n_P")
    if isinstance(np_vals, list) and np_vals:
        p["series"]["n_P"] = [np_vals[0]] * len(np_vals)
    return p


def make_p12_entry(honest_entry: dict[str, Any], world_block: dict[str, Any]) -> dict[str, Any]:
    """P12: theta_p = Theta * (n_f / N_r) * forward (angle from forward record alone)."""
    p = copy.deepcopy(honest_entry)
    fwd = p["series"].get("forward")
    if isinstance(fwd, list):
        with localcontext() as ctx:
            ctx.prec = CALC_PREC
            theta_step = world_theta_step(int(world_block["population"]["steps_per_turn"]))
            nr = Decimal(int(world_block["rotor"]["count"]))
            factor = float(theta_step * N_F / nr)
        p["series"]["theta"] = [factor * float(v) for v in fwd]
    return p


def make_p13_entry(honest_entry: dict[str, Any]) -> dict[str, Any]:
    """P13: D_p = 0.5 * D (drag heat halved)."""
    p = copy.deepcopy(honest_entry)
    dh = p["series"].get("drag_heat")
    if isinstance(dh, list):
        p["series"]["drag_heat"] = [0.5 * float(v) for v in dh]
    return p


def make_p15_entry(honest_entry: dict[str, Any], world_block: dict[str, Any]) -> dict[str, Any]:
    """P15: inside lock, theta_p = theta(t_lock) + 2^-20 * Theta * (t - t_lock)."""
    p = copy.deepcopy(honest_entry)
    t_arr = p["t"]
    th = p["series"].get("theta")
    if not isinstance(t_arr, list) or not isinstance(th, list) or len(th) != len(t_arr):
        return p
    segs = merged_schedule_segments(
        world_block["torque_pN_nm"], world_block["lock"], world_block["end_s"]
    )
    theta_step = float(world_theta_step(int(world_block["population"]["steps_per_turn"])))
    creep_rate = math.ldexp(1.0, -20) * theta_step
    new_th = list(th)
    for seg in segs:
        if seg["lock"] != 1:
            continue
        t_lock = seg["from_s"]
        t_unlock = seg["to_s"]
        lock_idx = None
        for idx, tv in enumerate(t_arr):
            if abs(float(tv) - t_lock) <= 1e-12:
                lock_idx = idx
                break
        if lock_idx is None:
            continue
        base_theta = float(th[lock_idx])
        for idx, tv in enumerate(t_arr):
            tf = float(tv)
            if t_lock + 1e-12 < tf <= t_unlock + 1e-12:
                new_th[idx] = base_theta + creep_rate * (tf - t_lock)
    p["series"]["theta"] = new_th
    return p


def make_p17_entry(
    honest_entry: dict[str, Any],
    world_block: dict[str, Any],
    step_s: float,
) -> dict[str, Any]:
    """P17: inside zero-torque residences, theta_p = theta + h * tau_high / gamma after start."""
    p = copy.deepcopy(honest_entry)
    t_arr = p["t"]
    th = p["series"].get("theta")
    if not isinstance(t_arr, list) or not isinstance(th, list) or len(th) != len(t_arr):
        return p
    segs = merged_schedule_segments(
        world_block["torque_pN_nm"], world_block["lock"], world_block["end_s"]
    )
    tau_high = max(abs(float(seg["torque"])) for seg in segs)
    gamma = float(world_gamma_rad(world_block["rotor"]["drag"]))
    shift = step_s * tau_high / gamma
    new_th = list(th)
    for seg in segs:
        if float(seg["torque"]) != 0.0:
            continue
        t_from = seg["from_s"]
        t_to = seg["to_s"]
        seg_indices = [
            idx for idx, tv in enumerate(t_arr) if t_from - 1e-12 <= float(tv) <= t_to + 1e-12
        ]
        for idx in seg_indices[1:]:
            new_th[idx] = float(th[idx]) + shift
    p["series"]["theta"] = new_th
    return p


def make_p18_entry(honest_entry: dict[str, Any]) -> dict[str, Any]:
    """P18: Arm 6 holds from forward events alone."""
    p = copy.deepcopy(honest_entry)
    fwd = p["lanes"].get("forward")
    if isinstance(fwd, list):
        p["lanes"]["supplied_drive_hi"] = list(fwd)
        p["lanes"]["supplied_load_lo"] = list(fwd)
        p["lanes"]["supplied_drive_lo"] = [-int(x) for x in fwd]
        p["lanes"]["supplied_load_hi"] = [-int(x) for x in fwd]
    return p


def make_p19_entry(honest_entry: dict[str, Any]) -> dict[str, Any]:
    """P19: Arm 6 final state as (start + forward) mod 3."""
    p = copy.deepcopy(honest_entry)
    st = p["lanes"].get("start")
    fwd = p["lanes"].get("forward")
    if isinstance(st, list) and isinstance(fwd, list) and len(st) == len(fwd):
        p["lanes"]["final"] = [(int(s) + int(f)) % 3 for s, f in zip(st, fwd, strict=True)]
    return p


def make_p20_entry(honest_entry: dict[str, Any], world_block: dict[str, Any]) -> dict[str, Any]:
    """P20: Arm 6 load pair work omitted: reservoir_work = heat = A * nu."""
    p = copy.deepcopy(honest_entry)
    fwd = p["lanes"].get("forward")
    rev = p["lanes"].get("reverse")
    if isinstance(fwd, list) and isinstance(rev, list) and len(fwd) == len(rev):
        with localcontext() as ctx:
            ctx.prec = CALC_PREC
            a_dec = dec_from_float(world_block["register"]["drive_kBT"])
            vals = [
                float(a_dec * Decimal(int(fp) - int(fm))) for fp, fm in zip(fwd, rev, strict=True)
            ]
        p["lanes"]["reservoir_work"] = list(vals)
        p["lanes"]["heat"] = list(vals)
    return p
