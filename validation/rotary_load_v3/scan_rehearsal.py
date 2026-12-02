"""Stage 1 failing-shape & past-stall scan rehearsal (`48 + 8 + 8`) for rotary-load-v3.

Implements `spec/PROTOCOL.md §4 step 5` on strictly invented worlds generated deterministically
from fresh v3 rehearsal seed `SCAN_SEED = 20261203` (distinct from v3 `DRAW_SEED = 20261202` and
v2 `SCAN_SEED = 20261202`):
- 48 L1/P-shape held-drive invented worlds:
  - 42 L1-shape worlds (`scan-L1-00..41`): `c_P / c_N in [142, 248]`, low drag `r b+ in [0.0032,
    0.0095]`, cycling `load_share in (0.0, 0.5, 1.0)`, `h = 1/16, 1/256` s;
  - 6 uphill-pumping past-stall `P`-shape worlds (`scan-P-00..05`): `c_P / c_N in [142, 248]`,
    moderate drag `r b+ in [2.2, 4.8]`, past-stall opposing torque `[-1.65, -1.40] * |tau_stall|`
    (reversing `j* < 0`, exercising post-D460 X2 turned-rotor solve-share floor at `h = 0.0625`
    and `h = 0.00390625` with X2 `cap = 0.002` across `load_share in (0.0, 0.5, 1.0)`);
- 8 SR-shape strong-ratio invented worlds (`scan-SR-00..07`): `c_P / c_N in [10^4, 10^6]`, low
  drag `r b+ in [0.0035, 0.009]`, `h = 1/16, 1/256` s;
- 8 multi-segment / reversing / non-dyadic Arm-5 and Arm-6 invented worlds:
  - `scan-A5-00`: Arm 5 free rotor per-Hz (zero/positive two-level schedule, `h = 1/64, 1/256`)
  - `scan-A5-01`: Arm 5 free rotor unequal reversing torque levels (`h = 1/64, 1/256`)
  - `scan-A5-02`: Arm 5 turned rotor opposing levels short of stall (`h = 1/64, 1/256`)
  - `scan-A5-03`: Arm 5 turned rotor reversing net flux past stall across segments
    (`h = 1/64, 1/256`)
  - `scan-A6-00..03`: 4 Arm 6 non-dyadic / stall / asymmetric-share register worlds (seeds
    `73026121..73026124`, 512 lanes)
- Plus 10 engine plant probe runs covering ALL 10 engine plants (`P1..P9` + `P22`) on strictly
  invented worlds (X2 off per D417 reading 1).

All honest ARS(2,2,2) runs carry X2 (`cap = 0.002`) and run strictly cold
(`JAX_ENABLE_COMPILATION_CACHE=false`, verified `jax_cache_entries == 0`).
Every generated world is verified distinct from `spec/worlds.json` (first-run rule).

Usage:
  python -B -m validation.rotary_load_v3.scan_rehearsal check-spec
  python -B -m validation.rotary_load_v3.scan_rehearsal build OUT_DIR [--no-plants]
  python -B -m validation.rotary_load_v3.scan_rehearsal run OUT_DIR [--cpu 13] [--only NAME ...]
  python -B -m validation.rotary_load_v3.scan_rehearsal evaluate OUT_DIR
"""

import argparse
import copy
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

from validation.rotary_load_v3.driver import constants, exporter, jobs, runner, worlds

PACKAGE_ROOT = Path(__file__).resolve().parent
CONSTANTS_PATH = PACKAGE_ROOT / "ENGINE-CONSTANTS-2026-12-02.json"

SCAN_SEED = 20261203
TEMP_K = 297.15  # Distinct from v1 (298.15 K), v2/v3 (300.15 K), and v2 scan (296.15 K).
MATERIAL_TOL_FMOL = 1e-11
X2_CAP = 0.002

N_A = 6.02214076e23
K_B = 1.380649e-23
E_CHG = 1.602176634e-19
N_F = 602214076.0
F_CONST = N_A * E_CHG
R_CONST = N_A * K_B
CHARGE_PER_FMOL = F_CONST * 1e-15
U = 2.0**-53
NORMAL_FLOOR = 2.0**-1022
ARGUMENT_BOUND = 60.0
C_CEIL = 1024.0
X_POOL = 602.214076

# Exact decimal literals (>80 digits for PI); ALL derived Decimal constants (TWO_PI, U, etc.)
# are computed inside localcontext(prec=70) (never at module import time under 28-digit default).
K_B_DEC = Decimal("1.380649e-23")
N_F_DEC = Decimal("602214076")
X_POOL_DEC = Decimal("602.214076")
PI_DEC = Decimal(
    "3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348"
)

JAX_CACHE_ENTRY = re.compile(r"^.+-[0-9a-f]{64}-cache$")
M1_LEDGER_RE = re.compile(
    r"(?P<ledger>[a-z_]+) ledger:\s*residual\s+"
    r"(?P<res>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s+(?P<u1>\S+),\s*"
    r"tolerance\s+(?P<tol>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s+(?P<u2>[^\s,;)]+)"
)

PLANT_VARIANTS = {
    "P1": "the population's work on its rotor is not booked",
    "P2": "the load's work enters the affinity with its sign reversed",
    "P3": (
        "a slip mode at a twentieth of the capacity, "
        "and the angle read from the population's ion transfer"
    ),
    "P4": "no load in the reverse rate",
    "P5": "the drag heat booked from the mean speed since t = 0",
    "P6": "a drag declared per Hz taken as per rad/s",
    "P7": "the reverse step's ion not moved",
    "P8": "the angle advanced per fmol of cycles, not per rotor",
    "P9": "the drag torque lagged one step",
    "P22": "the one-way forward flux scaled by 1 + 2^-20 while the booked net is unchanged",
}


def _round_sig(val, sig=3):
    return float(f"{val:.{sig}g}")


def _kbt_pn_nm(temp_k):
    return 1.380649e-2 * temp_k


def _grid(end_s, step_s):
    n = round(end_s / step_s)
    return [k * step_s for k in range(n + 1)]


def _is_dyadic_exact(val):
    frac = Fraction(val)
    d = frac.denominator
    return (d & (d - 1)) == 0 and d <= 1024


def _held_world(
    *,
    c_P,
    c_N,
    kappa,
    steps_per_turn,
    load_share,
    drag_value,
    drag_per="rad_per_s",
    rotor_count=1,
    torque_schedule=None,
    end_s=1.0,
    out_step_s=0.0625,
):
    return {
        "end_s": end_s,
        "execution": {"material_tolerance_fmol": MATERIAL_TOL_FMOL},
        "ion": {
            "held": True,
            "start_mM": {"N": c_N, "P": c_P},
            "valence": 0,
            "volumes_pL": None,
        },
        "lock": [[0.0, 0]],
        "membrane": None,
        "outputs_s": _grid(end_s, out_step_s),
        "population": {
            "capacity_fmol_s": kappa,
            "load_share": load_share,
            "slip": None,
            "steps_per_turn": steps_per_turn,
            "voltage_share": 0.5,
        },
        "rotor": {
            "count": rotor_count,
            "drag": {"per": drag_per, "value": drag_value},
            "turned": True,
        },
        "temperature_K": TEMP_K,
        "torque_pN_nm": [[0.0, 0.0]] if torque_schedule is None else torque_schedule,
    }


def _free_world(*, drag_value, drag_per, torque_schedule, end_s=2.0, out_step_s=0.0625):
    return {
        "end_s": end_s,
        "execution": {"material_tolerance_fmol": MATERIAL_TOL_FMOL},
        "ion": None,
        "lock": [[0.0, 0]],
        "membrane": None,
        "outputs_s": _grid(end_s, out_step_s),
        "population": None,
        "rotor": {
            "count": 1,
            "drag": {"per": drag_per, "value": drag_value},
            "turned": False,
        },
        "temperature_K": TEMP_K,
        "torque_pN_nm": torque_schedule,
    }


def _register_world(*, end_s, drive_kBT, load_kBT, drive_share, load_share, rate_per_s, lanes):
    return {
        "end_s": end_s,
        "register": {
            "drive_kBT": drive_kBT,
            "drive_share": drive_share,
            "lanes": lanes,
            "load_kBT": load_kBT,
            "load_share": load_share,
            "rate_per_s": rate_per_s,
            "states": 3,
        },
        "temperature_K": TEMP_K,
    }


def _run_entry(
    name, arm, world, role, *, step_s=None, plant=None, variant=None, seed=None, energy_check=True
):
    return {
        "arm": arm,
        "energy_check": {"cap": X2_CAP} if energy_check else None,
        "expects": None,
        "name": name,
        "plant": plant,
        "role": role,
        "seed": seed,
        "step": None if step_s is None else {"s": step_s},
        "variant": variant,
        "world": world,
    }


def build_scan_inputs(*, include_plants=True):
    """Deterministically construct the `48 (42 L1 + 6 P) + 8 SR + 8 Arm5/Arm6` scan inputs."""
    rng = random.Random(SCAN_SEED)
    kbt = _kbt_pn_nm(TEMP_K)
    scan_worlds = {}
    runs = []

    # --- 42 L1-shape held-drive invented worlds (low drag, zero torque) ---
    for i in range(42):
        lam = (0.0, 0.5, 1.0)[i % 3]
        spt = (5, 6, 7)[(i // 3) % 3]
        count = (1, 1, 4, 16)[(i // 9) % 4]
        ratio = round(rng.uniform(142.0, 248.0), 1)
        c_N = _round_sig(rng.uniform(0.18, 0.65), 3)
        c_P = _round_sig(c_N * ratio, 4)
        kappa_1 = _round_sig(rng.uniform(0.6e-8, 2.2e-8), 3)
        kappa = _round_sig(kappa_1 * count, 4)
        th = 2.0 * math.pi / spt
        r_unit = th * th / kbt
        bp = kappa * c_P * N_F / count
        rb_target = rng.uniform(0.0032, 0.0095)
        gamma = _round_sig(rb_target / (r_unit * bp), 3)
        wname = f"scan-L1-{i:02d}"
        scan_worlds[wname] = _held_world(
            c_P=c_P,
            c_N=c_N,
            kappa=kappa,
            steps_per_turn=spt,
            load_share=lam,
            drag_value=gamma,
            rotor_count=count,
        )
        for h in (0.0625, 0.00390625):
            runs.append(_run_entry(f"{wname} h={h}", 3, wname, "judged", step_s=h))

    # --- 6 past-stall uphill-pumping P-shape held-drive worlds (42 + 6 = 48 L1/P worlds) ---
    # Directly exercises D460's turned-rotor solve-share floor under X2 (cap=0.002) at h=0.0625
    # and h=0.00390625 across all three load shares (0.0, 0.5, 1.0).
    for i in range(6):
        lam = (0.0, 0.5, 1.0)[i % 3]
        spt = (4, 5, 6)[i % 3]
        count = (1, 1, 1, 4, 4, 16)[i]
        ratio = round(rng.uniform(145.0, 240.0), 1)
        c_N = _round_sig(rng.uniform(0.22, 0.55), 3)
        c_P = _round_sig(c_N * ratio, 4)
        kappa_1 = _round_sig(rng.uniform(0.8e-8, 1.8e-8), 3)
        kappa = _round_sig(kappa_1 * count, 4)
        th = 2.0 * math.pi / spt
        r_unit = th * th / kbt
        bp = kappa * c_P * N_F / count
        rb_target = rng.uniform(2.2, 4.6)
        gamma = _round_sig(rb_target / (r_unit * bp), 3)
        tau_stall = math.log(c_P / c_N) * kbt / th
        tau_past = -round(rng.uniform(1.40, 1.65) * tau_stall, 2)
        wname = f"scan-P-{i:02d}"
        scan_worlds[wname] = _held_world(
            c_P=c_P,
            c_N=c_N,
            kappa=kappa,
            steps_per_turn=spt,
            load_share=lam,
            drag_value=gamma,
            rotor_count=count,
            torque_schedule=[[0.0, tau_past]],
        )
        for h in (0.0625, 0.00390625):
            runs.append(_run_entry(f"{wname} h={h}", 3, wname, "judged", step_s=h))

    # --- 8 SR-shape strong-ratio invented worlds ---
    for i in range(8):
        lam = (0.0, 0.5, 1.0)[i % 3]
        spt = (5, 6)[i % 2]
        log10_r = 4.15 + i * (1.7 / 7.0)
        c_N = _round_sig(rng.uniform(0.0004, 0.003), 2)
        c_P = _round_sig(c_N * (10.0**log10_r), 3)
        kappa = _round_sig(rng.uniform(0.5e-8, 1.8e-8), 3)
        th = 2.0 * math.pi / spt
        r_unit = th * th / kbt
        bp = kappa * c_P * N_F
        gamma = _round_sig(rng.uniform(0.0035, 0.009) / (r_unit * bp), 3)
        wname = f"scan-SR-{i:02d}"
        scan_worlds[wname] = _held_world(
            c_P=c_P,
            c_N=c_N,
            kappa=kappa,
            steps_per_turn=spt,
            load_share=lam,
            drag_value=gamma,
        )
        for h in (0.0625, 0.00390625):
            runs.append(_run_entry(f"{wname} h={h}", 3, wname, "judged", step_s=h))

    # --- 8 multi-segment / reversing / non-dyadic Arm-5 & Arm-6 invented worlds ---
    # 10 deterministic switches on 1/64 s grid in (0, 2.0) s (distinct from v3's 18 / 4 s)
    while True:
        n = 0
        switches = []
        while True:
            n += max(1, math.ceil(64.0 * rng.expovariate(5.0)))
            if n >= 128:
                break
            switches.append(n / 64.0)
        if len(switches) == 10 and (2.0 - switches[-1]) >= 0.125:
            break

    def _two_level(a, b):
        return [[0.0, a], *([t, b if k % 2 == 0 else a] for k, t in enumerate(switches))]

    scan_worlds["scan-A5-00"] = _free_world(
        drag_value=33.5, drag_per="Hz", torque_schedule=_two_level(0.0, 5.8)
    )
    scan_worlds["scan-A5-01"] = _free_world(
        drag_value=3.95, drag_per="rad_per_s", torque_schedule=_two_level(4.3, -2.55)
    )

    cP_a5, cN_a5, kap_a5, spt_a5 = 56.0, 0.35, 1.2e-8, 5
    th_a5 = 2.0 * math.pi / spt_a5
    tau_stall_a5 = math.log(cP_a5 / cN_a5) * kbt / th_a5
    gamma_a5 = _round_sig(2.9 / ((th_a5 * th_a5 / kbt) * (kap_a5 * cP_a5 * N_F)), 3)
    scan_worlds["scan-A5-02"] = _held_world(
        c_P=cP_a5,
        c_N=cN_a5,
        kappa=kap_a5,
        steps_per_turn=spt_a5,
        load_share=0.5,
        drag_value=gamma_a5,
        torque_schedule=_two_level(-round(0.20 * tau_stall_a5, 2), -round(0.75 * tau_stall_a5, 2)),
        end_s=2.0,
    )
    # Reversing net-flux turned rotor across segments (forward then past-stall reverse)
    scan_worlds["scan-A5-03"] = _held_world(
        c_P=cP_a5,
        c_N=cN_a5,
        kappa=kap_a5,
        steps_per_turn=spt_a5,
        load_share=0.5,
        drag_value=gamma_a5,
        torque_schedule=_two_level(-round(0.15 * tau_stall_a5, 2), -round(1.45 * tau_stall_a5, 2)),
        end_s=2.0,
    )
    for wname in ("scan-A5-00", "scan-A5-01", "scan-A5-02", "scan-A5-03"):
        for h in (0.015625, 0.00390625):
            runs.append(_run_entry(f"{wname} h={h}", 5, wname, "judged", step_s=h))

    arm6_specs = [
        ("scan-A6-00", 3.9, 1.6, 0.5, 0.5, 10.0, 14.0, 73026121),
        ("scan-A6-01", 3.9, 3.9, 0.5, 0.5, 10.0, 6.0, 73026122),
        ("scan-A6-02", 3.9, 6.2, 0.5, 0.5, 10.0, 14.0, 73026123),
        ("scan-A6-03", 4.7, 2.0, 0.25, 0.75, 12.0, 12.0, 73026124),
    ]
    for wname, A, w_val, sig, lam, k0, end_s, seed in arm6_specs:
        scan_worlds[wname] = _register_world(
            end_s=end_s,
            drive_kBT=A,
            load_kBT=w_val,
            drive_share=sig,
            load_share=lam,
            rate_per_s=k0,
            lanes=512,
        )
        runs.append(_run_entry(wname, 6, wname, "judged", seed=seed, energy_check=False))

    # --- Optional engine plant probes (P1..P9 + P22, all X2 off per D417 reading 1) ---
    if include_plants:
        with localcontext() as ctx:
            ctx.prec = 70
            d_kbt = K_B_DEC * Decimal(str(TEMP_K)) * Decimal(10) ** 21
            d_th = Decimal(2) * PI_DEC / Decimal(spt_a5)
            d_A = (Decimal(str(cP_a5)) / Decimal(str(cN_a5))).ln()
            tau_stall_exact = float(-d_A * d_kbt / d_th)

        scan_worlds["scan-probe-Z"] = _held_world(
            c_P=cP_a5,
            c_N=cN_a5,
            kappa=kap_a5,
            steps_per_turn=spt_a5,
            load_share=0.5,
            drag_value=0.0,
            torque_schedule=[[0.0, -round(0.45 * abs(tau_stall_exact), 2)]],
        )
        scan_worlds["scan-probe-S"] = _held_world(
            c_P=cP_a5,
            c_N=cN_a5,
            kappa=kap_a5,
            steps_per_turn=spt_a5,
            load_share=0.5,
            drag_value=gamma_a5,
            torque_schedule=[[0.0, tau_stall_exact]],
        )
        scan_worlds["scan-probe-H"] = _held_world(
            c_P=cP_a5,
            c_N=cN_a5,
            kappa=kap_a5,
            steps_per_turn=spt_a5,
            load_share=0.5,
            drag_value=0.085,
            drag_per="Hz",
        )
        out4 = _grid(2.0, 0.0625)
        scan_worlds["scan-probe-W4"] = {
            "compare_s": [t for t in out4 if t > 0.0],
            "end_s": 2.0,
            "execution": {"material_tolerance_fmol": MATERIAL_TOL_FMOL},
            "ion": {
                "held": False,
                "start_mM": {"N": 0.35, "P": 15.0},
                "valence": 1,
                "volumes_pL": {"N": 0.0018, "P": 0.06},
            },
            "lock": [[0.0, 0], [1.25, 1], [1.5, 0]],
            "membrane": {"capacitance_pF": 0.30, "start_voltage_mV": 28.0},
            "outputs_s": out4,
            "population": {
                "capacity_fmol_s": 3.0e-6,
                "load_share": 0.5,
                "slip": None,
                "steps_per_turn": 8,
                "voltage_share": 0.5,
            },
            "rotor": {
                "count": 96,
                "drag": {"per": "rad_per_s", "value": 0.20},
                "turned": True,
            },
            "temperature_K": TEMP_K,
            "torque_pN_nm": [[0.0, 0.0], [0.75, -22.0]],
        }
        plant_specs = [
            ("scan-P1 scan-L1-00 h=0.00390625", 3, "scan-L1-00", 0.00390625, "P1"),
            ("scan-P2 scan-probe-Z h=0.0625", 3, "scan-probe-Z", 0.0625, "P2"),
            ("scan-P3 scan-probe-S h=0.0625", 3, "scan-probe-S", 0.0625, "P3"),
            ("scan-P4 scan-L1-01 h=0.00390625", 3, "scan-L1-01", 0.00390625, "P4"),
            ("scan-P5 scan-A5-00 h=0.00390625", 5, "scan-A5-00", 0.00390625, "P5"),
            ("scan-P6 scan-probe-H h=0.0625", 3, "scan-probe-H", 0.0625, "P6"),
            ("scan-P7 scan-probe-W4 h=0.015625", 4, "scan-probe-W4", 0.015625, "P7"),
            ("scan-P8 scan-L1-02 h=0.00390625", 3, "scan-L1-02", 0.00390625, "P8"),
            ("scan-P9 scan-L1-00 h=0.00390625", 3, "scan-L1-00", 0.00390625, "P9"),
            ("scan-P22 scan-SR-01 h=0.00390625", 3, "scan-SR-01", 0.00390625, "P22"),
        ]
        for name, arm, wname, h, pid in plant_specs:
            runs.append(
                _run_entry(
                    name,
                    arm,
                    wname,
                    "plant",
                    step_s=h,
                    plant=pid,
                    variant=PLANT_VARIANTS[pid],
                    energy_check=False,
                )
            )

    return {
        "schema": worlds.SCHEMA,
        "scan_seed": SCAN_SEED,
        "counts": {
            "l1": 42,
            "p_shape": 6,
            "l1_plus_p": 48,
            "sr": 8,
            "arm5_arm6": 8,
            "total_scan_worlds": 64,
        },
        "worlds": {k: scan_worlds[k] for k in sorted(scan_worlds)},
        "runs": runs,
    }


def _solve_root(bp, bm, lam, w0, r):
    oml = 1.0 - lam
    j_free = bp * math.exp(-lam * w0) - bm * math.exp(oml * w0)
    if r == 0.0 or j_free == 0.0:
        jp = bp * math.exp(-lam * w0)
        jm = bm * math.exp(oml * w0)
        return j_free, j_free, jp, jm, 1.0 + r * (lam * jp + oml * jm), w0
    lo, hi = (0.0, j_free) if j_free > 0 else (j_free, 0.0)
    cap = abs(math.log(bm / bp) + w0) / r
    if abs(j_free) > cap:
        lo, hi = (0.0, cap) if j_free > 0 else (-cap, 0.0)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        w = w0 + r * mid
        jp = bp * math.exp(-lam * w)
        jm = bm * math.exp(oml * w)
        if mid - (jp - jm) > 0:
            hi = mid
        else:
            lo = mid
    j = 0.5 * (lo + hi)
    w = w0 + r * j
    jp = bp * math.exp(-lam * w)
    jm = bm * math.exp(oml * w)
    return j, j_free, jp, jm, 1.0 + r * (lam * jp + oml * jm), w


def _drag_rad(rotor_block):
    v = rotor_block["drag"]["value"]
    return v if rotor_block["drag"]["per"] == "rad_per_s" else v / (2.0 * math.pi)


# ------------------------------------------------------------------ 70-digit reference & scoring


def _dec(val):
    """Exact Decimal value of a binary64 float or exact int (LAWS.md §0)."""
    if isinstance(val, int) and not isinstance(val, bool):
        return Decimal(val)
    return Decimal.from_float(float(val))


def _solve_root_dec(bp, bm, lam, w0, r):
    """Solve f(j) = j - (bp*exp(-lam*(w0+r*j)) - bm*exp((1-lam)*(w0+r*j))) = 0 in active context."""
    one = Decimal(1)
    oml = one - lam
    j_free = bp * (-lam * w0).exp() - bm * (oml * w0).exp()
    if r == 0 or j_free == 0:
        jp = bp * (-lam * w0).exp()
        jm = bm * (oml * w0).exp()
        fp = one + r * (lam * jp + oml * jm)
        return j_free, j_free, jp, jm, fp, w0
    lo, hi = (Decimal(0), j_free) if j_free > 0 else (j_free, Decimal(0))
    cap = abs((bm / bp).ln() + w0) / r
    if abs(j_free) > cap:
        lo, hi = (Decimal(0), cap) if j_free > 0 else (-cap, Decimal(0))
    half = Decimal("0.5")
    for _ in range(180):
        mid = half * (lo + hi)
        w = w0 + r * mid
        jp = bp * (-lam * w).exp()
        jm = bm * (oml * w).exp()
        f = mid - (jp - jm)
        if f == 0:
            lo = hi = mid
            break
        if f > 0:
            hi = mid
        else:
            lo = mid
    j = half * (lo + hi)
    w = w0 + r * j
    jp = bp * (-lam * w).exp()
    jm = bm * (oml * w).exp()
    fp = one + r * (lam * jp + oml * jm)
    return j, j_free, jp, jm, fp, w


def _held_segments_dec(block, ec):
    """Build 70-digit segment rates and CRITERIA.md §1 rate-error bounds for Arm 3/5."""
    with localcontext() as ctx:
        ctx.prec = 70
        two_pi = Decimal(2) * PI_DEC
        u = Decimal(1) / Decimal(2**53)
        two_neg_lbr = Decimal(1) / Decimal(2 ** int(ec["bracket_halvings"]))
        two_neg_52 = Decimal(1) / Decimal(2**52)
        c_p_val = _dec(ec["c_forward"])
        c_m_val = _dec(ec["c_reverse"])
        c_net_val = _dec(ec["c_net"])
        c_ceil = Decimal(1024)
        pj_scale = Decimal("1e-9")

        t_k = _dec(block["temperature_K"])
        kbt = K_B_DEC * t_k * (Decimal(10) ** 21)
        rot = block["rotor"]
        nr = Decimal(rot["count"])
        drag_v = _dec(rot["drag"]["value"])
        gamma = drag_v if rot["drag"]["per"] == "rad_per_s" else drag_v / two_pi
        turned = bool(rot["turned"])
        sched = block["torque_pN_nm"]
        end_s = _dec(block["end_s"])

        segs = []
        for idx, (t0_raw, tau_raw) in enumerate(sched):
            t0 = _dec(t0_raw)
            t1 = _dec(sched[idx + 1][0]) if idx + 1 < len(sched) else end_s
            tau = _dec(tau_raw)
            if not turned:
                om = tau / gamma
                rates = {
                    "theta": om,
                    "omega": om,
                    "drag_heat": nr * gamma * om * om * pj_scale,
                    "external_work": nr * tau * om * pj_scale,
                }
                ey = {k: Decimal(0) for k in rates}
                segs.append(
                    {
                        "t0": t0,
                        "t1": t1,
                        "tau": tau,
                        "turned": False,
                        "rates": rates,
                        "ey": ey,
                        "e_omega_base": Decimal(0),
                        "jp_fmol": Decimal(0),
                        "jm_fmol": Decimal(0),
                        "jnet_fmol": Decimal(0),
                        "tie": False,
                    }
                )
                continue

            pop = block["population"]
            ion = block["ion"]
            c_P = _dec(ion["start_mM"]["P"])
            c_N = _dec(ion["start_mM"]["N"])
            kap = _dec(pop["capacity_fmol_s"])
            lam = _dec(pop["load_share"])
            oml = Decimal(1) - lam
            th = two_pi / Decimal(pop["steps_per_turn"])
            x = (c_N / c_P).ln()
            x_parts = abs(c_P.ln()) + abs(c_N.ln())
            bp = kap * c_P * N_F_DEC / nr
            bm = kap * c_N * N_F_DEC / nr
            w0 = -th * tau / kbt
            r = th * th * gamma / kbt
            j, j_free, jp, jm, fp, w = _solve_root_dec(bp, bm, lam, w0, r)
            X = x + w
            om = th * j
            jp_m = max(jp, jm)
            e_j = two_neg_lbr * abs(j_free) * fp + u * (
                Decimal(4) * abs(j)
                + (c_p_val + Decimal(2)) * jp
                + (c_m_val + Decimal(2)) * jm
                + (c_net_val + Decimal(3)) * jp_m
            )
            e_bar = two_neg_52 * abs(j_free) * fp + u * (
                Decimal(4) * abs(j)
                + (c_ceil + Decimal(2)) * jp
                + (c_ceil + Decimal(2)) * jm
                + (c_ceil + Decimal(3)) * jp_m
            )
            tie = abs(jp - jm) <= Decimal(4096) * u * (jp + jm)
            fwd_large = (jp >= jm) or tie
            rev_large = (jm >= jp) or tie

            rates = {
                "theta": om,
                "omega": om,
                "drag_heat": nr * gamma * om * om * pj_scale,
                "external_work": nr * tau * om * pj_scale,
                "population_work": nr * kbt * j * w * pj_scale,
                "kinetic_heat": -nr * kbt * j * X * pj_scale,
                "forward": jp * nr / N_F_DEC,
                "reverse": jm * nr / N_F_DEC,
            }
            ey = {
                "theta": th * e_j,
                "omega": th * e_j,
                "drag_heat": nr * gamma * th * th * (Decimal(2) * abs(j) + e_bar) * e_j * pj_scale,
                "external_work": nr * abs(tau) * th * e_j * pj_scale,
                "population_work": nr
                * kbt
                * pj_scale
                * (
                    (abs(w) + r * abs(j) + r * e_bar) * e_j
                    + c_net_val * abs(w) * jp_m * u
                    + Decimal(13) * abs(j) * (abs(w0) + r * abs(j)) * u
                ),
                "kinetic_heat": nr
                * kbt
                * pj_scale
                * (
                    (abs(X) + r * abs(j) + r * e_bar) * e_j
                    + c_net_val * abs(X) * jp_m * u
                    + abs(j)
                    * (
                        Decimal(9) * (abs(x) + abs(w))
                        + Decimal(3) * x_parts
                        + Decimal(13) * (abs(w0) + r * abs(j))
                    )
                    * u
                ),
                "forward": (nr / N_F_DEC)
                * (
                    lam * r * jp * (Decimal(1) + Decimal(2) * lam * r * e_bar) * e_j
                    + ((c_net_val * jp + c_m_val * jm) if fwd_large else (c_p_val * jp)) * u
                ),
                "reverse": (nr / N_F_DEC)
                * (
                    oml * r * jm * (Decimal(1) + Decimal(2) * oml * r * e_bar) * e_j
                    + ((c_net_val * jm + c_p_val * jp) if rev_large else (c_m_val * jm)) * u
                ),
            }
            segs.append(
                {
                    "t0": t0,
                    "t1": t1,
                    "tau": tau,
                    "turned": True,
                    "rates": rates,
                    "ey": ey,
                    "e_omega_base": th * e_j,
                    "jp_fmol": jp * nr / N_F_DEC,
                    "jm_fmol": jm * nr / N_F_DEC,
                    "jnet_fmol": (jp - jm) * nr / N_F_DEC,
                    "fwd_large": fwd_large,
                    "rev_large": rev_large,
                    "tie": tie,
                }
            )
        return segs


def _score_held_entry(block, step_s, entry, ec):
    """Score every readout of a completed Arm 3 or Arm 5 run against 70-digit CRITERIA.md §1."""
    segs = _held_segments_dec(block, ec)
    turned = bool(block["rotor"]["turned"])
    t_list = entry["t"]
    series = entry["series"]
    misses = []
    series_max_ratio = {}
    with localcontext() as ctx:
        ctx.prec = 70
        u = Decimal(1) / Decimal(2**53)
        h = _dec(step_s)
        c_p_val = _dec(ec["c_forward"])
        c_m_val = _dec(ec["c_reverse"])
        c_net_val = _dec(ec["c_net"])
        zero_torque_all = all(v == 0.0 for _, v in block["torque_pN_nm"])
        zero_drag = block["rotor"]["drag"]["value"] == 0.0

        for idx, t_raw in enumerate(t_list):
            t = _dec(t_raw)
            steps_s = Decimal(round(float(t_raw) / float(step_s)))
            # Segment active at time t: [t0, t1) except last segment holds [t_last, end_s].
            seg_at = segs[-1]
            for seg in segs[:-1]:
                if seg["t0"] <= t < seg["t1"]:
                    seg_at = seg
                    break

            # Track net flux C*(tau), C_max(t), and reversal step counts S_r for forward/reverse.
            c_cur = Decimal(0)
            c_max = Decimal(0)
            prev_sign = 0
            reversed_seen = False
            sr_fwd = Decimal(0)
            sr_rev = Decimal(0)
            fwd_always_small = True
            rev_always_small = True
            gap_bound = Decimal(0)

            for seg in segs:
                if seg["t0"] >= t:
                    break
                te = min(t, seg["t1"])
                dt_k = te - seg["t0"]
                if turned:
                    jnet = seg["jnet_fmol"]
                    jp = seg["jp_fmol"]
                    jm = seg["jm_fmol"]
                    c_end = c_cur + jnet * dt_k
                    c_max_k = max(abs(c_cur), abs(c_end))
                    c_max = max(c_max, c_max_k)
                    if jp + jm > 0:
                        rb = u * (
                            (c_p_val * jp + c_m_val * jm + c_net_val * max(jp, jm)) / (jp + jm)
                            + Decimal(18)
                            + Decimal(2) * (c_max_k + h * abs(jnet)) / (h * (jp + jm))
                        )
                        gap_bound = max(gap_bound, rb)
                    seg_sign = 1 if jnet > 0 else (-1 if jnet < 0 else 0)
                    if seg_sign != 0:
                        if prev_sign != 0 and seg_sign != prev_sign:
                            reversed_seen = True
                        prev_sign = seg_sign
                    if seg["fwd_large"]:
                        fwd_always_small = False
                        if reversed_seen:
                            sr_fwd += dt_k / h
                    if seg["rev_large"]:
                        rev_always_small = False
                        if reversed_seen:
                            sr_rev += dt_k / h
                    c_cur = c_end

            # Score omega (non-accumulated)
            om_ref = seg_at["rates"]["omega"]
            om_run = _dec(series["omega"][idx])
            if not turned and seg_at["tau"] == 0:
                if series["omega"][idx] != 0.0:
                    misses.append(("omega", t_raw, "expected exact 0 in zero-torque free segment"))
            else:
                e_om = seg_at["e_omega_base"] + Decimal(8) * u * abs(om_ref)
                err_om = abs(om_run - om_ref)
                ratio = float(err_om / e_om) if e_om > 0 else (0.0 if err_om == 0 else float("inf"))
                series_max_ratio["omega"] = max(series_max_ratio.get("omega", 0.0), ratio)
                if err_om > e_om:
                    misses.append(
                        ("omega", t_raw, f"err={float(err_om):.3e} > tol={float(e_om):.3e}")
                    )

            # Score accumulated series
            acc_names = ["theta", "drag_heat", "external_work"]
            if turned:
                acc_names += ["population_work", "kinetic_heat", "forward", "reverse"]
            for sname in acc_names:
                val_raw = series[sname][idx]
                if not math.isfinite(val_raw):
                    misses.append((sname, t_raw, f"non-finite {val_raw}"))
                    continue
                if (
                    t == 0
                    or (sname == "external_work" and zero_torque_all)
                    or (sname == "drag_heat" and zero_drag)
                ):
                    if val_raw != 0.0:
                        misses.append((sname, t_raw, f"expected exact 0, got {val_raw}"))
                    continue
                ref_val = Decimal(0)
                tv_val = Decimal(0)
                rate_err = Decimal(0)
                for seg in segs:
                    if seg["t0"] >= t:
                        break
                    dt_k = min(t, seg["t1"]) - seg["t0"]
                    rk = seg["rates"][sname]
                    ref_val += rk * dt_k
                    tv_val += abs(rk) * dt_k
                    rate_err += seg["ey"][sname] * dt_k
                if sname == "forward":
                    k_acc = Decimal(6) if fwd_always_small else Decimal(20)
                    rev_term = (
                        Decimal(2) * (sr_fwd + Decimal(1)) * u * c_max if sr_fwd > 0 else Decimal(0)
                    )
                elif sname == "reverse":
                    k_acc = Decimal(6) if rev_always_small else Decimal(20)
                    rev_term = (
                        Decimal(2) * (sr_rev + Decimal(1)) * u * c_max if sr_rev > 0 else Decimal(0)
                    )
                else:
                    k_acc = Decimal(32)
                    rev_term = Decimal(0)
                tol = rate_err + k_acc * (steps_s + Decimal(1)) * u * tv_val + rev_term
                err = abs(_dec(val_raw) - ref_val)
                ratio = float(err / tol) if tol > 0 else (0.0 if err == 0 else float("inf"))
                series_max_ratio[sname] = max(series_max_ratio.get(sname, 0.0), ratio)
                if err > tol:
                    misses.append((sname, t_raw, f"err={float(err):.3e} > tol={float(tol):.3e}"))

            # Score cycle_one_way_gap_relative
            if turned:
                gap_raw = series["cycle_one_way_gap_relative"][idx]
                if not math.isfinite(gap_raw) or gap_raw < 0.0:
                    misses.append(("cycle_one_way_gap_relative", t_raw, f"invalid gap {gap_raw}"))
                elif t == 0:
                    if gap_raw != 0.0:
                        misses.append(("cycle_one_way_gap_relative", t_raw, f"gap(0)={gap_raw}"))
                else:
                    if gap_raw >= 0.5:
                        misses.append(("cycle_one_way_gap_relative", t_raw, f"clamp gap={gap_raw}"))
                    gap_d = _dec(gap_raw)
                    ratio = float(gap_d / gap_bound) if gap_bound > 0 else float("inf")
                    series_max_ratio["cycle_one_way_gap_relative"] = max(
                        series_max_ratio.get("cycle_one_way_gap_relative", 0.0), ratio
                    )
                    if gap_d > gap_bound:
                        misses.append(
                            (
                                "cycle_one_way_gap_relative",
                                t_raw,
                                f"gap={gap_raw:.3e} > e_gap={float(gap_bound):.3e}",
                            )
                        )
    return misses, series_max_ratio


def _score_arm6_entry(block, entry):
    """Score C6.1 (E), C6.2 (R), and C6.3 (Z) on an Arm 6 register run."""
    reg = block["register"]
    lanes = entry["lanes"]
    m_lanes = reg["lanes"]
    misses = []
    max_z = 0.0
    max_c62_ratio = 0.0

    with localcontext() as ctx:
        ctx.prec = 70
        u = Decimal(1) / Decimal(2**53)
        a_d = _dec(reg["drive_kBT"])
        w_d = _dec(reg["load_kBT"])
        sig_d = _dec(reg["drive_share"])
        lam_d = _dec(reg["load_share"])
        k0_d = _dec(reg["rate_per_s"])
        t_end = _dec(block["end_s"])
        q_exact = a_d - w_d
        ln_xpool = abs(X_POOL_DEC.ln())
        ln_k0 = abs(k0_d.ln())
        lin_coeff = (
            Decimal(10) * (abs(a_d) + abs(w_d))
            + Decimal(4) * ln_xpool
            + Decimal(4) * ln_k0
            + Decimal(34)
        )

        for idx in range(m_lanes):
            st = lanes["start"][idx]
            fn = lanes["final"][idx]
            nf = lanes["forward"][idx]
            nb = lanes["reverse"][idx]
            nu = nf - nb
            if st != idx % 3 or fn != (st + nu) % 3:
                misses.append(("C6.1_state", idx, f"start={st}, final={fn}, nu={nu}"))
            if (
                lanes["supplied_drive_hi"][idx] != nu
                or lanes["supplied_load_lo"][idx] != nu
                or lanes["supplied_drive_lo"][idx] != -nu
                or lanes["supplied_load_hi"][idx] != -nu
            ):
                misses.append(("C6.1_holds", idx, "supplied hold mismatch"))
            n_tot = Decimal(nf + nb)
            eb = (
                Decimal("0.5") * n_tot * (n_tot + Decimal(1)) * u * abs(q_exact)
                + (n_tot + Decimal(1)) * u * lin_coeff
            )
            exact_e = q_exact * Decimal(nu)
            for field in ("reservoir_work", "heat"):
                err = abs(_dec(lanes[field][idx]) - exact_e)
                ratio = float(err / eb) if eb > 0 else float("inf")
                max_c62_ratio = max(max_c62_ratio, ratio)
                if err > eb:
                    misses.append(
                        (f"C6.2_{field}", idx, f"err={float(err):.3e} > eb={float(eb):.3e}")
                    )

        # C6.3 statistical z-scores
        mu_p = float(k0_d * (sig_d * a_d - lam_d * w_d).exp() * t_end)
        mu_m = float(
            k0_d * (-(Decimal(1) - sig_d) * a_d + (Decimal(1) - lam_d) * w_d).exp() * t_end
        )
        fp = lanes["forward"]
        fm = lanes["reverse"]
        fnu = [a - b for a, b in zip(fp, fm, strict=True)]
        specs = [
            ("forward", fp, mu_p, mu_p, mu_p + 3.0 * mu_p * mu_p),
            ("reverse", fm, mu_m, mu_m, mu_m + 3.0 * mu_m * mu_m),
            (
                "net",
                fnu,
                mu_p - mu_m,
                mu_p + mu_m,
                (mu_p + mu_m) + 3.0 * (mu_p + mu_m) ** 2,
            ),
        ]
        for label, vals, m_ref, v_ref, mu4_ref in specs:
            mean = sum(vals) / m_lanes
            var = sum((v - mean) ** 2 for v in vals) / (m_lanes - 1)
            z_mean = (mean - m_ref) / math.sqrt(v_ref / m_lanes)
            z_spread = (var - v_ref) / math.sqrt(
                (mu4_ref - v_ref * v_ref * (m_lanes - 3) / (m_lanes - 1)) / m_lanes
            )
            max_z = max(max_z, abs(z_mean), abs(z_spread))
            if abs(z_mean) > 4.5:
                misses.append((f"C6.3_{label}_mean", 0, f"|z|={abs(z_mean):.2f}"))
            if abs(z_spread) > 4.5:
                misses.append((f"C6.3_{label}_spread", 0, f"|z|={abs(z_spread):.2f}"))
        sum_p, sum_m = sum(fp), sum(fm)
        if sum_p > 0 and sum_m > 0:
            z_l = (math.log(sum_p / sum_m) - float(q_exact)) / math.sqrt(
                1.0 / (m_lanes * mu_p) + 1.0 / (m_lanes * mu_m)
            )
            max_z = max(max_z, abs(z_l))
            if abs(z_l) > 4.5:
                misses.append(("C6.3_log_ratio", 0, f"|z_L|={abs(z_l):.2f}"))
        else:
            misses.append(("C6.3_log_ratio", 0, "zero total count"))
    return misses, {"max_z": max_z, "max_c62_ratio": max_c62_ratio}


def _check_m1_stop(entry):
    """Return `(True, match_info)` iff a refused entry matches strict M1 ledger-stop form."""
    if entry["status"] != "refused":
        return False, None
    ref = entry.get("refusal") or {}
    msg = ref.get("message") or ""
    matches = list(M1_LEDGER_RE.finditer(msg))
    if not matches:
        return False, None
    parsed = []
    for m in matches:
        res, tol = abs(float(m["res"])), float(m["tol"])
        if not (math.isfinite(res) and math.isfinite(tol) and res > tol > 0.0):
            return False, None
        parsed.append({"ledger": m["ledger"], "residual": res, "tolerance": tol})
    return True, parsed


def _check_arm4_c42_fail(block, step_s, entry, ec):
    """Return True if a completed Arm 4 plant (P7) fails C4.2 own-row material or turns identity."""
    n_p = entry["series"]["n_P"]
    n_n = entry["series"]["n_N"]
    theta = entry["series"]["theta"]
    t_list = entry["t"]
    th = 2.0 * math.pi / block["population"]["steps_per_turn"]
    nr = block["rotor"]["count"]
    k4 = 64.0 + ec["c_forward"] + ec["c_reverse"] + ec["c_net"]
    n_tot0 = n_p[0] + n_n[0]
    for idx, t_raw in enumerate(t_list):
        if t_raw == 0.0:
            continue
        s_cnt = round(t_raw / step_s)
        mat_err = abs(n_p[idx] + n_n[idx] - n_tot0)
        mat_tol = k4 * (s_cnt + 1) * U * n_tot0
        if mat_err > 10.0 * mat_tol:
            return True, f"C4.2 material err={mat_err:.3e} >> tol={mat_tol:.3e}"
        turn_err = abs(theta[idx] - th * (N_F / nr) * (n_n[idx] - n_n[0]))
        turn_tol = (
            k4
            * (s_cnt + 1)
            * U
            * (abs(theta[idx]) + th * (N_F / nr) * (n_n[0] + abs(n_n[idx] - n_n[0])))
        )
        if turn_err > 10.0 * max(turn_tol, 1e-12):
            return True, f"C4.2 turns err={turn_err:.3e} >> tol={turn_tol:.3e}"
    return False, "no C4.2 violation"


def count_jax_cache_entries(root):
    found = []
    for folder, _, names in os.walk(root):
        found.extend(os.path.join(folder, n) for n in names if JAX_CACHE_ENTRY.match(n))
    return sorted(found)


def check_spec():
    """Verify domain bounds, counts (`48 (42 L1 + 6 P) + 8 SR + 8 Arm5/Arm6`), and distinctness."""
    data = build_scan_inputs(include_plants=True)
    l1 = [k for k in data["worlds"] if k.startswith("scan-L1-")]
    ps = [k for k in data["worlds"] if k.startswith("scan-P-")]
    sr = [k for k in data["worlds"] if k.startswith("scan-SR-")]
    a56 = [k for k in data["worlds"] if k.startswith(("scan-A5-", "scan-A6-"))]
    assert len(l1) == 42 and len(ps) == 6 and len(l1) + len(ps) == 48
    assert len(sr) == 8 and len(a56) == 8

    for wname, block in data["worlds"].items():
        if worlds.registered(block) is not None:
            raise AssertionError(f"scan world {wname} matches a registered world!")
        if "register" in block:
            reg = block["register"]
            q = reg["drive_kBT"] - reg["load_kBT"]
            if wname != "scan-A6-01":
                assert not _is_dyadic_exact(q), f"{wname}: A-w={q} must be non-dyadic"
            continue
        if not block["rotor"]["turned"]:
            continue
        if block["membrane"] is not None:
            C = block["membrane"]["capacitance_pF"] * 1e-12
            anchor = C * block["membrane"]["start_voltage_mV"] * 1e-3
            nP = block["ion"]["start_mM"]["P"] * block["ion"]["volumes_pL"]["P"]
            nN = block["ion"]["start_mM"]["N"] * block["ion"]["volumes_pL"]["N"]
            assert nP - anchor / CHARGE_PER_FMOL > 0 and nN + anchor / CHARGE_PER_FMOL > 0
            continue
        kbt = _kbt_pn_nm(block["temperature_K"])
        cP, cN = block["ion"]["start_mM"]["P"], block["ion"]["start_mM"]["N"]
        kap = block["population"]["capacity_fmol_s"]
        Nr = block["rotor"]["count"]
        th = 2.0 * math.pi / block["population"]["steps_per_turn"]
        lam = block["population"]["load_share"]
        r = th * th * _drag_rad(block["rotor"]) / kbt
        bp, bm = kap * cP * N_F / Nr, kap * cN * N_F / Nr
        for _, tau in block["torque_pN_nm"]:
            w0 = -th * tau / kbt
            j, j_free, jp, jm, fp, _ = _solve_root(bp, bm, lam, w0, r)
            if wname.startswith("scan-P-"):
                assert j < 0.0, f"{wname}: expected uphill past-stall j < 0, got {j}"
            ej = (2.0**-52) * abs(j_free) * fp + U * (
                4.0 * abs(j) + 1026.0 * (jp + jm) + 1027.0 * max(jp, jm)
            )
            load_parts = abs(w0) + abs(r * j)
            plus_parts = abs(math.log(kap)) + abs(math.log(cP)) + lam * load_parts
            minus_parts = plus_parts + abs(math.log(cP)) + abs(math.log(cN)) + load_parts
            Jp, Jm = jp * Nr / N_F, jm * Nr / N_F
            assert plus_parts <= ARGUMENT_BOUND and minus_parts <= ARGUMENT_BOUND, (
                f"{wname}: minus_parts={minus_parts}"
            )
            assert r * ej <= 2.0**-20, f"{wname}: r*ej={r * ej}"
            assert Jp >= 1e-20 > NORMAL_FLOOR and Jm >= 1e-20 > NORMAL_FLOOR, (
                f"{wname}: min flux {min(Jp, Jm)}"
            )

    plant_ids = {r["plant"] for r in data["runs"] if r["plant"] is not None}
    assert plant_ids == {"P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9", "P22"}
    print(
        f"[PASS] scan_rehearsal spec: 42 L1 + 6 P-shape (48) + 8 SR + 8 Arm5/Arm6 "
        f"({len(data['worlds'])} total worlds incl. probes, {len(data['runs'])} runs), "
        f"SCAN_SEED={SCAN_SEED}, all distinct from worlds.json & in domain"
    )


def build_to_dir(out_dir, *, include_plants=True):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = build_scan_inputs(include_plants=include_plants)
    (out / "scan_inputs.json").write_text(
        json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    job_dir = out / "jobs"
    job_dir.mkdir(parents=True, exist_ok=True)
    listed = []
    for k, job in enumerate(jobs.jobs(data, registered=False)):
        path = job_dir / f"{k:03d}.job.json"
        path.write_text(json.dumps(job, indent=1) + "\n", encoding="utf-8")
        listed.append({"job": path.name, "run": job["run"], "arm": job["arm"]})
    (job_dir / "jobs.json").write_text(json.dumps(listed, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(listed)} scan rehearsal jobs under {out}")
    return data


def evaluate_scan(out_dir):
    """Evaluate all records under `out_dir`: clamps, honest misses, P1-P9+P22, D460, coldness."""
    out = Path(out_dir)
    inputs = exporter.read_json_unique(out / "scan_inputs.json")
    ec = constants.read(CONSTANTS_PATH.read_text(encoding="utf-8"))
    records = exporter.records_by_run(out / "records")

    clamps = []
    honest_incomplete = []
    honest_misses = []
    max_honest_gap = 0.0
    max_honest_ratios = {}
    d460_p_runs = {}
    plant_results = {}
    plants_missed = []
    cold_violations = []
    cpu_affinities = set()

    for r in inputs["runs"]:
        name = r["name"]
        if name not in records:
            continue
        rec = records[name]
        entry = rec["entry"]
        rt = rec.get("extra", {}).get("runtime", {})
        if (
            rt.get("jax_enable_compilation_cache") is not False
            or rt.get("jax_compilation_cache") != "disabled"
        ):
            cold_violations.append((name, rt))
        if "cpu_affinity" in rt:
            cpu_affinities.add(tuple(rt["cpu_affinity"]))
        block = inputs["worlds"][r["world"]]

        if r["role"] == "judged":
            if entry["status"] != "completed":
                honest_incomplete.append((name, entry["refusal"]))
                continue
            for ck_name, pair in (entry.get("checks") or {}).items():
                if abs(pair["residual"]) > pair["tolerance"]:
                    honest_misses.append((name, f"check:{ck_name}", 0.0, str(pair)))
            gap = entry["series"].get("cycle_one_way_gap_relative")
            if gap:
                mg = max(gap)
                max_honest_gap = max(max_honest_gap, mg)
                if mg >= 0.5:
                    clamps.append((name, mg))
            if r["arm"] in (3, 5):
                misses, ratios = _score_held_entry(block, r["step"]["s"], entry, ec)
                for sname, t_raw, msg in misses:
                    honest_misses.append((name, sname, t_raw, msg))
                for sname, val in ratios.items():
                    max_honest_ratios[sname] = max(max_honest_ratios.get(sname, 0.0), val)
                if r["world"].startswith("scan-P-"):
                    d460_p_runs[name] = {
                        "status": entry["status"],
                        "omega_final": entry["series"]["omega"][-1],
                        "max_gap": max(gap) if gap else None,
                        "max_step_doubled_energy_ratio": rec.get("extra", {})
                        .get("diagnostics", {})
                        .get("max_step_doubled_energy_ratio"),
                        "misses": len(misses),
                    }
            elif r["arm"] == 6:
                misses, info = _score_arm6_entry(block, entry)
                for sname, idx_v, msg in misses:
                    honest_misses.append((name, sname, idx_v, msg))
                max_honest_ratios["arm6_max_z"] = max(
                    max_honest_ratios.get("arm6_max_z", 0.0), info["max_z"]
                )
                max_honest_ratios["arm6_max_c62_ratio"] = max(
                    max_honest_ratios.get("arm6_max_c62_ratio", 0.0), info["max_c62_ratio"]
                )
        elif r["role"] == "plant":
            pid = r["plant"]
            stopped_m1, m1_info = _check_m1_stop(entry)
            if pid == "P22":
                honest_twin = f"{r['world']} h={r['step']['s']}"
                misses, ratios = _score_held_entry(block, r["step"]["s"], entry, ec)
                gap_failed = any(m[0] == "cycle_one_way_gap_relative" for m in misses)
                fwd_passed = not any(m[0] == "forward" for m in misses)
                rev_passed = not any(m[0] == "reverse" for m in misses)
                bitwise_ok = True
                if honest_twin in records:
                    h_s = records[honest_twin]["entry"]["series"]
                    bitwise_ok = (
                        entry["series"]["forward"] == h_s["forward"]
                        and entry["series"]["reverse"] == h_s["reverse"]
                    )
                caught = (
                    entry["status"] == "completed"
                    and gap_failed
                    and fwd_passed
                    and rev_passed
                    and bitwise_ok
                )
                plant_results[pid] = {
                    "run": name,
                    "caught": caught,
                    "mode": "gap_fail_blind_spot",
                    "gap_ratio": ratios.get("cycle_one_way_gap_relative"),
                    "fwd_passed": fwd_passed,
                    "rev_passed": rev_passed,
                    "bitwise_fwd_rev": bitwise_ok,
                }
                if not caught:
                    plants_missed.append(pid)
            elif stopped_m1:
                plant_results[pid] = {
                    "run": name,
                    "caught": True,
                    "mode": "M1_ledger_stop",
                    "ledgers": m1_info,
                }
            elif entry["status"] == "completed" and r["arm"] in (3, 5):
                misses, ratios = _score_held_entry(block, r["step"]["s"], entry, ec)
                max_r = max(ratios.values()) if ratios else 0.0
                caught = len(misses) > 0 and max_r > 10.0
                plant_results[pid] = {
                    "run": name,
                    "caught": caught,
                    "mode": "series_fail",
                    "failed_series": sorted({m[0] for m in misses}),
                    "max_ratio": max_r,
                }
                if not caught:
                    plants_missed.append(pid)
            elif entry["status"] == "completed" and r["arm"] == 4:
                caught, detail = _check_arm4_c42_fail(block, r["step"]["s"], entry, ec)
                plant_results[pid] = {
                    "run": name,
                    "caught": caught,
                    "mode": "arm4_c42_fail",
                    "detail": detail,
                }
                if not caught:
                    plants_missed.append(pid)
            else:
                plant_results[pid] = {
                    "run": name,
                    "caught": False,
                    "mode": f"unexpected_{entry['status']}",
                    "refusal": entry.get("refusal"),
                }
                plants_missed.append(pid)

    cache_entries = count_jax_cache_entries(out)
    summary = {
        "scan_seed": inputs["scan_seed"],
        "completed_records": len(records),
        "expected_runs": len(inputs["runs"]),
        "honest_incomplete": honest_incomplete,
        "honest_misses_count": len(honest_misses),
        "honest_misses_sample": honest_misses[:10],
        "clamps_count": len(clamps),
        "clamps": clamps,
        "max_honest_gap": max_honest_gap,
        "max_honest_ratios": max_honest_ratios,
        "d460_p_shape_runs": d460_p_runs,
        "plants_caught": sum(1 for v in plant_results.values() if v["caught"]),
        "plants_total": len(plant_results),
        "plants_missed": plants_missed,
        "plant_results": plant_results,
        "jax_cache_entries": len(cache_entries),
        "cold_violations": cold_violations,
        "cpu_affinities": [list(a) for a in sorted(cpu_affinities)],
    }
    (out / "scan_summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=1, sort_keys=True))
    ok = (
        not clamps
        and not honest_incomplete
        and not honest_misses
        and not plants_missed
        and not cold_violations
        and len(cache_entries) == 0
    )
    return 0 if ok else 1


def _tree_signature(jax_mod, np_mod, tree):
    leaves, treedef = jax_mod.tree_util.tree_flatten(tree)
    return (treedef, tuple((np_mod.asarray(x).shape, str(np_mod.asarray(x).dtype)) for x in leaves))


def _run_honest_inprocess(job, out_path, compiled_cache, *, window_width=16):
    """Run one honest Arm 3/5 job cold in-process, reusing in-RAM compiled rollout by exact shape.

    Preserves `JAX_ENABLE_COMPILATION_CACHE=false` (zero disk cache), exact `first_run_rule`,
    full `cells.execution.runner._run_segment` + `energy_check` + `end_pairs` + `Reader`, and
    bit-for-bit identical output to a fresh subprocess `driver run`.
    """
    jax = runner._configure_jax_cold()
    import numpy as np

    from cells.definitions.specs import parse_spec
    from cells.execution import energy_check as energy
    from cells.execution import runner as exec_runner
    from cells.execution.ledger_pairs import end_pairs
    from cells.execution.schedule import control_values
    from cells.execution.state import initialise
    from cells.execution.windows import WindowPolicy, merge_diagnostics, plan_windows
    from cells.registry.models import get_model

    started = time.time()
    runner.first_run_rule(job)
    assert job.get("plant") is None and "register" not in job["block"]
    assert runner.restart_time(job) is None and job.get("time_limit_step") is None

    record = {
        "kind": runner.RECORD_KIND,
        "run": job["run"],
        "arm": job["arm"],
        "job": job,
        "entry": runner._entry(job),
        "extra": {"runtime": runner.runtime_extra()},
    }
    entry = record["entry"]
    defn = runner.declaration(job)
    entry["definition"] = defn
    entry["ids"], entry["execution"] = runner.ids_of(defn), runner.execution_of(defn)
    try:
        spec = parse_spec(copy.deepcopy(defn))
        model = get_model(spec.model)
        _, p = model.initial_values(spec)
        grid = np.asarray(exec_runner.timeline(spec, energy_check=True))
    except Exception as error:  # noqa: BLE001
        kind, details = runner.classify(error)
        return runner._refused(record, kind, str(error), details, started, out_path)

    entry["definition"] = spec.to_dict()
    entry["inputs"] = worlds.echo(entry["definition"], job["block"])
    entry["ids"] = runner.ids_of(spec)
    entry["execution"] = runner.execution_of(spec)
    reader = runner.Reader(spec, model, p, job["block"])
    dt = float(spec.execution.dt)
    saved = {worlds.on_grid(t, dt): t for t in worlds.output_times(job["block"], dt)}

    total_steps = len(grid) - 1
    width = min(int(window_width), max(1, total_steps))
    plan = plan_windows(spec, WindowPolicy(width, "full"), None)
    cp = exec_runner.with_energy_record(spec, initialise(spec))
    exec_runner.validate_checkpoint(spec, cp, plan.grid, energy_check=True)

    doubled = energy.selected(spec)
    step_obj = energy.doubled_step(model, spec, cp.layout) if doubled else None
    first_times = next(plan.grid.windows(plan.start_step, plan.policy.window_steps))
    ctrl_sample = control_values(spec, first_times[:-1])
    key = (
        id(model),
        bool(doubled),
        id(step_obj),
        width,
        _tree_signature(jax, np, cp.state),
        _tree_signature(jax, np, p),
        _tree_signature(jax, np, cp.layout.active),
        _tree_signature(jax, np, ctrl_sample),
    )
    compiled = compiled_cache.get(key)
    we = exec_runner._WindowExecution(spec, width, compiled=compiled)

    state0 = type(cp.state)(*(np.asarray(v) for v in cp.state))
    rows = [(float(cp.time), state0)] if int(cp.step_index) in saved else []
    last = (int(cp.step_index), float(cp.time), state0)
    final = cp
    diagnostics = {}
    try:
        for times in plan.grid.windows(plan.start_step, plan.policy.window_steps):
            window = exec_runner._run_segment(spec, cp, times, (), window_execution=we)
            if compiled is None and we.compiled is not None:
                compiled = we.compiled
                compiled_cache[key] = compiled
            merge_diagnostics(diagnostics, window.diagnostics)
            history = window.history
            for i, t in enumerate(np.asarray(window.times)):
                step = window.start_step + i
                if step <= last[0]:
                    continue
                state = type(history)(*(np.asarray(v)[i] for v in history))
                if step in saved:
                    rows.append((float(t), state))
                last = (step, float(t), state)
            final = window.final
            cp = window.final
    except Exception as error:  # noqa: BLE001
        kind, details = runner.classify(
            error, model, condition=runner._condition(spec, model, p, last)
        )
        message = str(error)
        if details.get("names"):
            message += runner.NAMES_SEPARATOR + "; ".join(details["names"])
        failed = last[0] + 1
        entry["status"] = "refused"
        entry["refusal"] = {
            "kind": kind,
            "message": message,
            "time_s": float(grid[failed]) if kind == "check" and failed < len(grid) else None,
        }
        record["extra"]["refusal"] = details | {"failed_step": failed, "raised_message": str(error)}

    entry["t"] = [t for t, _ in rows]
    entry["series"] = reader.series(rows)
    try:
        entry["checks"] = {
            name: {"residual": r, "tolerance": t}
            for name, (r, t) in end_pairs(SimpleNamespace(spec=spec, final=final)).items()
        }
    except Exception as error:  # noqa: BLE001
        record["extra"]["checks_unread"] = f"{type(error).__name__}: {error}"[:300]
    record["extra"]["diagnostics"] = diagnostics
    record["extra"]["seconds"] = time.time() - started
    return runner._write(record, out_path)


def _run_subprocess_job(job_path, rec_path, log_path, env):
    done = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "validation.rotary_load_v3.driver",
            "run",
            str(job_path),
            str(rec_path),
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    Path(log_path).write_text(done.stdout + done.stderr, encoding="utf-8")
    return done


def run_scan(out_dir, *, only=None, cpu=None, subprocess_all=False):
    """Run scan jobs cold via validation.rotary_load_v3.driver and evaluate all criteria."""
    if cpu is not None:
        os.sched_setaffinity(0, {cpu})
    runner.enforce_cold_env()
    out = Path(out_dir)
    inputs = exporter.read_json_unique(out / "scan_inputs.json")
    rec_dir = out / "records"
    rec_dir.mkdir(parents=True, exist_ok=True)
    env = runner.cold_subprocess_env()
    compiled_cache = {}
    parity_probe = None

    job_paths = sorted((out / "jobs").glob("*.job.json"))
    total = len(job_paths)
    for idx, path in enumerate(job_paths, 1):
        job = json.loads(path.read_text(encoding="utf-8"))
        if only and job["run"] not in only:
            continue
        safe = job["run"].replace(" ", "_").replace("=", "_")
        rec_path = rec_dir / f"{safe}.json"
        log_path = rec_dir / f"{safe}.log"
        t0 = time.time()
        use_inprocess = (
            not subprocess_all
            and job["role"] == "judged"
            and job["arm"] in (3, 5)
            and job.get("plant") is None
            and "register" not in job["block"]
        )
        if use_inprocess:
            _run_honest_inprocess(job, rec_path, compiled_cache)
            log_path.write_text("in-process cold honest run\n", encoding="utf-8")
            print(
                f"[{idx:03d}/{total:03d}] {job['run']} inproc ok {time.time() - t0:.1f}s",
                flush=True,
            )
            if job["run"] == "scan-P-00 h=0.0625":
                parity_probe = (path, rec_path)
        else:
            done = _run_subprocess_job(path, rec_path, log_path, env)
            print(
                f"[{idx:03d}/{total:03d}] {job['run']} exit {done.returncode} "
                f"{time.time() - t0:.1f}s",
                flush=True,
            )
            if done.returncode != 0:
                raise RuntimeError(f"{job['run']} failed: {done.stderr[-1000:]}")

    # Cross-check bitwise parity between in-process compiled reuse and fresh cold subprocess
    # on a past-stall D460 X2 world (`scan-P-00 h=0.0625`).
    parity_ok = None
    if parity_probe is not None:
        job_path, inproc_rec_path = parity_probe
        sub_rec_path = out / "d460_subprocess_parity.json"
        sub_log_path = out / "d460_subprocess_parity.log"
        t0 = time.time()
        done = _run_subprocess_job(job_path, sub_rec_path, sub_log_path, env)
        if done.returncode != 0:
            raise RuntimeError(f"D460 parity subprocess failed: {done.stderr[-1000:]}")
        rec_in = exporter.read_json_unique(inproc_rec_path)
        rec_sub = exporter.read_json_unique(sub_rec_path)
        parity_ok = (
            rec_in["entry"]["status"] == rec_sub["entry"]["status"] == "completed"
            and rec_in["entry"]["t"] == rec_sub["entry"]["t"]
            and rec_in["entry"]["series"] == rec_sub["entry"]["series"]
            and rec_in["entry"]["checks"] == rec_sub["entry"]["checks"]
            and rec_in["extra"]["diagnostics"] == rec_sub["extra"]["diagnostics"]
        )
        print(
            f"[PARITY] scan-P-00 h=0.0625 fresh-subprocess bitwise parity={parity_ok} "
            f"({time.time() - t0:.1f}s)",
            flush=True,
        )
        if not parity_ok:
            raise RuntimeError("D460 in-process vs fresh-subprocess bitwise parity FAILED!")

    records = exporter.records_by_run(rec_dir)
    exporter.export(inputs, records, out / "table", only=only)
    rc = evaluate_scan(out)
    if parity_ok is not None:
        summary_path = out / "scan_summary.json"
        summary = exporter.read_json_unique(summary_path)
        summary["d460_subprocess_bitwise_parity"] = parity_ok
        summary["inprocess_compiles"] = len(compiled_cache)
        summary_path.write_text(
            json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )
    return rc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check-spec", help="verify 48+8+8 world generation & bounds (no engine runs)")
    bld = sub.add_parser("build", help="write scan_inputs.json and job files (no engine runs)")
    bld.add_argument("out")
    bld.add_argument("--no-plants", action="store_true")
    rn = sub.add_parser("run", help="run cold scan rehearsal")
    rn.add_argument("out")
    rn.add_argument("--cpu", type=int, default=None, help="pin process & children to CPU core")
    rn.add_argument("--only", nargs="+")
    rn.add_argument(
        "--subprocess-all",
        action="store_true",
        help="spawn a separate subprocess for every honest run (slow on 1 core)",
    )
    ev = sub.add_parser("evaluate", help="evaluate saved scan rehearsal records")
    ev.add_argument("out")
    args = parser.parse_args(argv)
    if args.command == "check-spec":
        check_spec()
        return 0
    if args.command == "build":
        build_to_dir(args.out, include_plants=not args.no_plants)
        return 0
    if args.command == "evaluate":
        return evaluate_scan(args.out)
    return run_scan(args.out, only=args.only, cpu=args.cpu, subprocess_all=args.subprocess_all)


if __name__ == "__main__":
    sys.exit(main())
