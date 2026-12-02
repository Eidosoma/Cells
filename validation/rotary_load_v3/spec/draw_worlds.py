"""Deterministic world draw for rotary-load-v3 (post-D460, D453, D459, D460).

Generates validation/rotary_load_v3/spec/worlds.json from DRAW_SEED = 20261202 using
only the Python standard library. Bound BEFORE any reference outputs or engine runs
exist (D308, D453, D460). Never imports cells or executes any engine code.

Usage:
  python3 validation/rotary_load_v3/spec/draw_worlds.py --write
  python3 validation/rotary_load_v3/spec/draw_worlds.py --check
"""

import argparse
import hashlib
import json
import math
import random
import sys
from decimal import Decimal, localcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_PATH = HERE / "worlds.json"

DRAW_SEED = 20261202
SCHEMA = "rotary-load inputs, version 3"

# Exact SI defining constants (LAWS.md §0); all derived Decimal values are computed inside
# localcontext(prec=70) (never at module import time under Python's 28-digit default context).
N_A_DEC = Decimal("6.02214076e23")
K_B_DEC = Decimal("1.380649e-23")
E_CHG_DEC = Decimal("1.602176634e-19")
N_F_DEC = Decimal("602214076")
PI_DEC = Decimal("3.1415926535897932384626433832795028841971693993751058209749445923")

N_F = 602214076.0
K_B = 1.380649e-23
E_CHG = 1.602176634e-19
PI = math.pi
MATERIAL_TOL_FMOL = 1e-11
X2_CAP = 0.002

ARM6_SEEDS = {"G6a": 62062701, "G6b": 62062702, "G6c": 62062703}
ARM6_RETRY_SEEDS = {"G6a": 62062711, "G6b": 62062712, "G6c": 62062713}


def _round_sig(val, sig=3):
    return float(f"{val:.{sig}g}")


def _kbt_pn_nm(temperature_K):
    return 1.380649e-2 * temperature_K


def _grid(end_s, step_s):
    n = round(end_s / step_s)
    return [k * step_s for k in range(n + 1)]


def _arm3_world(
    *,
    temperature_K,
    c_P,
    c_N,
    kappa,
    steps_per_turn,
    load_share,
    drag_value,
    drag_per,
    rotor_count,
    torque,
):
    return {
        "end_s": 1.0,
        "execution": {"material_tolerance_fmol": MATERIAL_TOL_FMOL},
        "ion": {
            "held": True,
            "start_mM": {"N": c_N, "P": c_P},
            "valence": 0,
            "volumes_pL": None,
        },
        "lock": [[0.0, 0]],
        "membrane": None,
        "outputs_s": _grid(1.0, 1.0 / 16.0),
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
        "temperature_K": temperature_K,
        "torque_pN_nm": [[0.0, torque]],
    }


def _arm4_world(
    *,
    temperature_K,
    c_P,
    c_N,
    v_P,
    v_N,
    C_pF,
    V0_mV,
    kappa,
    steps_per_turn,
    load_share,
    voltage_share,
    rotor_count,
    drag_value,
    torque_schedule,
    lock_schedule,
):
    outputs = _grid(8.0, 1.0 / 32.0)
    return {
        "compare_s": [t for t in outputs if t > 0.0],
        "end_s": 8.0,
        "execution": {"material_tolerance_fmol": MATERIAL_TOL_FMOL},
        "ion": {
            "held": False,
            "start_mM": {"N": c_N, "P": c_P},
            "valence": 1,
            "volumes_pL": {"N": v_N, "P": v_P},
        },
        "lock": lock_schedule,
        "membrane": {"capacitance_pF": C_pF, "start_voltage_mV": V0_mV},
        "outputs_s": outputs,
        "population": {
            "capacity_fmol_s": kappa,
            "load_share": load_share,
            "slip": None,
            "steps_per_turn": steps_per_turn,
            "voltage_share": voltage_share,
        },
        "rotor": {
            "count": rotor_count,
            "drag": {"per": "rad_per_s", "value": drag_value},
            "turned": True,
        },
        "temperature_K": temperature_K,
        "torque_pN_nm": torque_schedule,
    }


def _arm5_free_world(*, temperature_K, drag_value, drag_per, torque_schedule):
    return {
        "end_s": 4.0,
        "execution": {"material_tolerance_fmol": MATERIAL_TOL_FMOL},
        "ion": None,
        "lock": [[0.0, 0]],
        "membrane": None,
        "outputs_s": _grid(4.0, 1.0 / 16.0),
        "population": None,
        "rotor": {
            "count": 1,
            "drag": {"per": drag_per, "value": drag_value},
            "turned": False,
        },
        "temperature_K": temperature_K,
        "torque_pN_nm": torque_schedule,
    }


def _arm5_turned_world(
    *,
    temperature_K,
    c_P,
    c_N,
    kappa,
    steps_per_turn,
    drag_value,
    torque_schedule,
):
    return {
        "end_s": 4.0,
        "execution": {"material_tolerance_fmol": MATERIAL_TOL_FMOL},
        "ion": {
            "held": True,
            "start_mM": {"N": c_N, "P": c_P},
            "valence": 0,
            "volumes_pL": None,
        },
        "lock": [[0.0, 0]],
        "membrane": None,
        "outputs_s": _grid(4.0, 1.0 / 16.0),
        "population": {
            "capacity_fmol_s": kappa,
            "load_share": 0.5,
            "slip": None,
            "steps_per_turn": steps_per_turn,
            "voltage_share": 0.5,
        },
        "rotor": {
            "count": 1,
            "drag": {"per": "rad_per_s", "value": drag_value},
            "turned": True,
        },
        "temperature_K": temperature_K,
        "torque_pN_nm": torque_schedule,
    }


def _arm6_world(*, temperature_K, end_s, drive_kBT, load_kBT, rate_per_s):
    return {
        "end_s": end_s,
        "register": {
            "drive_kBT": drive_kBT,
            "drive_share": 0.5,
            "lanes": 2048,
            "load_kBT": load_kBT,
            "load_share": 0.5,
            "rate_per_s": rate_per_s,
            "states": 3,
        },
        "temperature_K": temperature_K,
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


def build_inputs():
    """Deterministically draw all rotary-load-v3 worlds and runs from DRAW_SEED."""
    rng = random.Random(DRAW_SEED)
    temperature_K = 300.15
    kbt = _kbt_pn_nm(temperature_K)

    # --- Arm 3 base held drive (L1 failing shape c_P/c_N in [140, 250]) ---
    ratio_base = round(rng.uniform(155.0, 235.0), 1)
    c_N = round(rng.uniform(0.28, 0.48), 2)
    c_P = round(c_N * ratio_base, 2)
    steps_per_turn_3 = 4
    theta_3 = 2.0 * PI / steps_per_turn_3
    kappa_1 = _round_sig(round(rng.uniform(0.8, 1.4), 2) * 1e-8, 3)
    bp_base = kappa_1 * c_P * N_F
    r_unit = theta_3 * theta_3 / kbt

    # Drag ladder: L1 (r b+ in [0.003, 0.01]), L2 ([1.0, 2.2]), L3 ([15, 30])
    gamma_L1 = _round_sig(rng.uniform(0.004, 0.0085) / (r_unit * bp_base), 3)
    gamma_L2 = _round_sig(rng.uniform(1.0, 2.2) / (r_unit * bp_base), 3)
    gamma_L3 = _round_sig(rng.uniform(15.0, 30.0) / (r_unit * bp_base), 3)

    # Strong ratio SR-{0,h,1}: c_P/c_N in [10^4, 10^6], low drag r b+ in [0.003, 0.01]
    sr_log10 = rng.uniform(4.5, 5.7)
    c_N_sr = _round_sig(rng.uniform(0.0005, 0.002), 2)
    c_P_sr = _round_sig(c_N_sr * (10.0**sr_log10), 3)
    bp_sr = kappa_1 * c_P_sr * N_F
    gamma_SR = _round_sig(rng.uniform(0.004, 0.0085) / (r_unit * bp_sr), 3)

    # Moderate drag for T, S, P, R, T5c
    gamma_mod = _round_sig(rng.uniform(2.5, 4.5) / (r_unit * bp_base), 3)

    # Exact double nearest -ln(c_P / c_N) * k_BT / Theta for stall world S
    with localcontext() as ctx:
        ctx.prec = 70
        dec_kbt = K_B_DEC * Decimal(str(temperature_K)) * Decimal(10) ** 21
        dec_theta = Decimal(2) * PI_DEC / Decimal(steps_per_turn_3)
        dec_A = (Decimal(str(c_P)) / Decimal(str(c_N))).ln()
        tau_stall = float(-dec_A * dec_kbt / dec_theta)

    tau_oppose = -round(rng.uniform(0.42, 0.55) * abs(tau_stall), 2)
    tau_past = -round(rng.uniform(1.40, 1.65) * abs(tau_stall), 2)
    count_T = 640
    kappa_T = _round_sig(kappa_1 * count_T, 4)
    gamma_H_hz = round(rng.uniform(0.035, 0.095), 3)

    # --- Arm 5 switching times: 18 switches on 1/64 s grid in (0, 4) s ---
    outputs_5 = _grid(4.0, 1.0 / 16.0)
    while True:
        n = 0
        switches = []
        while True:
            x = rng.expovariate(4.0)
            n += max(1, math.ceil(64.0 * x))
            if n >= 256:
                break
            switches.append(n / 64.0)
        if len(switches) == 18:
            segs = (
                [(0.0, switches[0])]
                + [(switches[i], switches[i + 1]) for i in range(17)]
                + [(switches[17], 4.0)]
            )
            zero_segs_2plus = sum(
                1
                for idx in range(0, len(segs), 2)
                if sum(1 for t in outputs_5 if segs[idx][0] <= t <= segs[idx][1]) >= 2
            )
            if zero_segs_2plus >= 3 and (4.0 - switches[-1]) >= 0.125:
                break

    gamma_T5f_hz = round(rng.uniform(24.0, 52.0), 1)
    tau_T5f = round(rng.uniform(4.5, 8.5), 2)
    gamma_T5r = round(rng.uniform(2.5, 6.0), 2)
    tau_T5r_hi = round(rng.uniform(3.5, 5.5), 2)
    tau_T5r_lo = -round(rng.uniform(1.8, 2.8), 2)
    tau_T5c_1 = -round(rng.uniform(0.15, 0.25) * abs(tau_stall), 2)
    tau_T5c_2 = -round(rng.uniform(0.72, 0.84) * abs(tau_stall), 2)

    def _two_level_schedule(level_0, level_1):
        out = [[0.0, level_0]]
        for idx, t_sw in enumerate(switches):
            out.append([t_sw, level_1 if idx % 2 == 0 else level_0])
        return out

    # --- Arm 4 finite pools with capacitor ---
    steps_per_turn_4 = 10
    count_4 = 192
    C_pF = round(rng.uniform(0.16, 0.28), 2)
    V0_mV = round(rng.uniform(32.0, 52.0), 1)
    cP_4 = round(rng.uniform(16.0, 28.0), 1)
    cN_4 = round(rng.uniform(0.15, 0.30), 2)
    vP_4 = 0.08
    vN_4 = 0.0012
    kappa_4 = _round_sig(round(rng.uniform(5.5, 9.0), 1) * 1e-6, 3)
    gamma_4 = round(rng.uniform(0.08, 0.18), 3)
    theta_4 = 2.0 * PI / steps_per_turn_4
    psi_0 = E_CHG * (V0_mV * 1e-3) / (K_B * temperature_K)
    tau_stall_4_init = (math.log(cP_4 / cN_4) + psi_0) * kbt / theta_4
    tau_W4a = -round(rng.uniform(1.25, 1.45) * tau_stall_4_init, 1)

    # --- Arm 6 register: guaranteed non-dyadic A and A - w ---
    A_choices = [3.7, 3.8, 3.9, 4.1, 4.2, 4.3, 4.4, 4.6, 4.7, 4.8]
    A_6 = rng.choice(A_choices)
    delta_choices = [2.2, 2.3, 2.4, 2.6, 2.7, 2.8]
    dAw_6 = rng.choice(delta_choices)
    w_6a = round(A_6 - dAw_6, 1)
    w_6b = A_6
    w_6c = round(A_6 + dAw_6, 1)
    k0_6 = float(rng.choice([8.0, 12.0, 14.0, 16.0]))
    k_small_a = k0_6 * math.exp(-0.5 * dAw_6)
    end_6ac = float(round(105.0 / k_small_a))
    end_6b = float(round(105.0 / k0_6))

    # --- Assemble all 30 worlds ---
    worlds = {}
    for prefix, drag_v in (("L1", gamma_L1), ("L2", gamma_L2), ("L3", gamma_L3)):
        for sfx, lam in (("0", 0.0), ("h", 0.5), ("1", 1.0)):
            worlds[f"{prefix}-{sfx}"] = _arm3_world(
                temperature_K=temperature_K,
                c_P=c_P,
                c_N=c_N,
                kappa=kappa_1,
                steps_per_turn=steps_per_turn_3,
                load_share=lam,
                drag_value=drag_v,
                drag_per="rad_per_s",
                rotor_count=1,
                torque=0.0,
            )
    for sfx, lam in (("0", 0.0), ("h", 0.5), ("1", 1.0)):
        worlds[f"SR-{sfx}"] = _arm3_world(
            temperature_K=temperature_K,
            c_P=c_P_sr,
            c_N=c_N_sr,
            kappa=kappa_1,
            steps_per_turn=steps_per_turn_3,
            load_share=lam,
            drag_value=gamma_SR,
            drag_per="rad_per_s",
            rotor_count=1,
            torque=0.0,
        )
    for sfx, lam in (("0", 0.0), ("h", 0.5), ("1", 1.0)):
        worlds[f"T-{sfx}"] = _arm3_world(
            temperature_K=temperature_K,
            c_P=c_P,
            c_N=c_N,
            kappa=kappa_T,
            steps_per_turn=steps_per_turn_3,
            load_share=lam,
            drag_value=gamma_mod,
            drag_per="rad_per_s",
            rotor_count=count_T,
            torque=tau_oppose,
        )
    for sfx, lam in (("0", 0.0), ("h", 0.5), ("1", 1.0)):
        worlds[f"Z-{sfx}"] = _arm3_world(
            temperature_K=temperature_K,
            c_P=c_P,
            c_N=c_N,
            kappa=kappa_1,
            steps_per_turn=steps_per_turn_3,
            load_share=lam,
            drag_value=0.0,
            drag_per="rad_per_s",
            rotor_count=1,
            torque=tau_oppose,
        )
    worlds["S"] = _arm3_world(
        temperature_K=temperature_K,
        c_P=c_P,
        c_N=c_N,
        kappa=kappa_1,
        steps_per_turn=steps_per_turn_3,
        load_share=0.5,
        drag_value=gamma_mod,
        drag_per="rad_per_s",
        rotor_count=1,
        torque=tau_stall,
    )
    worlds["P"] = _arm3_world(
        temperature_K=temperature_K,
        c_P=c_P,
        c_N=c_N,
        kappa=kappa_1,
        steps_per_turn=steps_per_turn_3,
        load_share=0.5,
        drag_value=gamma_mod,
        drag_per="rad_per_s",
        rotor_count=1,
        torque=tau_past,
    )
    worlds["R"] = _arm3_world(
        temperature_K=temperature_K,
        c_P=c_N,
        c_N=c_P,
        kappa=kappa_1,
        steps_per_turn=steps_per_turn_3,
        load_share=0.5,
        drag_value=gamma_mod,
        drag_per="rad_per_s",
        rotor_count=1,
        torque=0.0,
    )
    worlds["H"] = _arm3_world(
        temperature_K=temperature_K,
        c_P=c_P,
        c_N=c_N,
        kappa=kappa_1,
        steps_per_turn=steps_per_turn_3,
        load_share=0.5,
        drag_value=gamma_H_hz,
        drag_per="Hz",
        rotor_count=1,
        torque=0.0,
    )

    worlds["W4a"] = _arm4_world(
        temperature_K=temperature_K,
        c_P=cP_4,
        c_N=cN_4,
        v_P=vP_4,
        v_N=vN_4,
        C_pF=C_pF,
        V0_mV=V0_mV,
        kappa=kappa_4,
        steps_per_turn=steps_per_turn_4,
        load_share=0.5,
        voltage_share=0.5,
        rotor_count=count_4,
        drag_value=gamma_4,
        torque_schedule=[[0.0, 0.0], [2.5, tau_W4a]],
        lock_schedule=[[0.0, 0], [4.5, 1], [5.5, 0]],
    )
    worlds["W4b"] = _arm4_world(
        temperature_K=temperature_K,
        c_P=cN_4,
        c_N=cP_4,
        v_P=vN_4,
        v_N=vP_4,
        C_pF=C_pF,
        V0_mV=-V0_mV,
        kappa=kappa_4,
        steps_per_turn=steps_per_turn_4,
        load_share=1.0,
        voltage_share=0.0,
        rotor_count=count_4,
        drag_value=gamma_4,
        torque_schedule=[[0.0, 0.0]],
        lock_schedule=[[0.0, 0]],
    )

    worlds["T5f"] = _arm5_free_world(
        temperature_K=temperature_K,
        drag_value=gamma_T5f_hz,
        drag_per="Hz",
        torque_schedule=_two_level_schedule(0.0, tau_T5f),
    )
    worlds["T5r"] = _arm5_free_world(
        temperature_K=temperature_K,
        drag_value=gamma_T5r,
        drag_per="rad_per_s",
        torque_schedule=_two_level_schedule(tau_T5r_hi, tau_T5r_lo),
    )
    worlds["T5c"] = _arm5_turned_world(
        temperature_K=temperature_K,
        c_P=c_P,
        c_N=c_N,
        kappa=kappa_1,
        steps_per_turn=steps_per_turn_3,
        drag_value=gamma_mod,
        torque_schedule=_two_level_schedule(tau_T5c_1, tau_T5c_2),
    )

    worlds["G6a"] = _arm6_world(
        temperature_K=temperature_K, end_s=end_6ac, drive_kBT=A_6, load_kBT=w_6a, rate_per_s=k0_6
    )
    worlds["G6b"] = _arm6_world(
        temperature_K=temperature_K, end_s=end_6b, drive_kBT=A_6, load_kBT=w_6b, rate_per_s=k0_6
    )
    worlds["G6c"] = _arm6_world(
        temperature_K=temperature_K, end_s=end_6ac, drive_kBT=A_6, load_kBT=w_6c, rate_per_s=k0_6
    )

    # --- Assemble all 62 registered runs ---
    runs = []
    # Arm 3 honest: L1, L2, L3, SR at h = 1/16, 1/256; T, Z, S, P, R, H at h = 1/16
    for prefix in ("L1", "L2", "L3", "SR"):
        for sfx in ("0", "h", "1"):
            wname = f"{prefix}-{sfx}"
            for h in (0.0625, 0.00390625):
                runs.append(_run_entry(f"{wname} h={h}", 3, wname, "judged", step_s=h))
    for wname in ("T-0", "T-h", "T-1", "Z-0", "Z-h", "Z-1", "S", "P", "R", "H"):
        runs.append(_run_entry(f"{wname} h=0.0625", 3, wname, "judged", step_s=0.0625))

    # Arm 4 honest + support restart
    for wname in ("W4a", "W4b"):
        for h in (0.03125, 0.015625, 0.0078125):
            runs.append(_run_entry(f"{wname} h={h}", 4, wname, "judged", step_s=h))
    runs.append(
        _run_entry(
            "W4a h=0.015625 restart",
            4,
            "W4a",
            "support",
            step_s=0.015625,
            variant="restart at 2.5 s",
        )
    )

    # Arm 5 honest
    for wname in ("T5f", "T5r", "T5c"):
        for h in (0.015625, 0.00390625):
            runs.append(_run_entry(f"{wname} h={h}", 5, wname, "judged", step_s=h))

    # Arm 6 honest (no X2)
    for wname in ("G6a", "G6b", "G6c"):
        runs.append(
            _run_entry(wname, 6, wname, "judged", seed=ARM6_SEEDS[wname], energy_check=False)
        )

    # Engine plants (no X2 per D417 reading 1): P1-P9 + P22 (12 runs total)
    engine_plants = [
        (
            "P1 L2-0 h=0.00390625",
            3,
            "L2-0",
            0.00390625,
            "P1",
            "the population's work on its rotor is not booked",
        ),
        (
            "P2 Z-h h=0.0625",
            3,
            "Z-h",
            0.0625,
            "P2",
            "the load's work enters the affinity with its sign reversed",
        ),
        (
            "P3 S h=0.0625",
            3,
            "S",
            0.0625,
            "P3",
            "a slip mode at a twentieth of the capacity, "
            "and the angle read from the population's ion transfer",
        ),
        ("P4 L2-h h=0.00390625", 3, "L2-h", 0.00390625, "P4", "no load in the reverse rate"),
        ("P6 H h=0.0625", 3, "H", 0.0625, "P6", "a drag declared per Hz taken as per rad/s"),
        (
            "P8 L3-1 h=0.00390625",
            3,
            "L3-1",
            0.00390625,
            "P8",
            "the angle advanced per fmol of cycles, not per rotor",
        ),
        ("P9 L2-0 h=0.00390625", 3, "L2-0", 0.00390625, "P9", "the drag torque lagged one step"),
        (
            "P22 SR-h h=0.00390625",
            3,
            "SR-h",
            0.00390625,
            "P22",
            "the one-way forward flux scaled by 1 + 2^-20 while the booked net is unchanged",
        ),
        ("P7 W4a h=0.0078125", 4, "W4a", 0.0078125, "P7", "the reverse step's ion not moved"),
        ("P4 T5c h=0.00390625", 5, "T5c", 0.00390625, "P4", "no load in the reverse rate"),
        (
            "P5 T5f h=0.00390625",
            5,
            "T5f",
            0.00390625,
            "P5",
            "the drag heat booked from the mean speed since t = 0",
        ),
        (
            "P6 T5f h=0.00390625",
            5,
            "T5f",
            0.00390625,
            "P6",
            "a drag declared per Hz taken as per rad/s",
        ),
    ]
    for name, arm, wname, h, pid, variant in engine_plants:
        runs.append(
            _run_entry(
                name, arm, wname, "plant", step_s=h, plant=pid, variant=variant, energy_check=False
            )
        )

    return {
        "draw_seed": DRAW_SEED,
        "retry": {
            "arm4_step_s": 0.00390625,
            "arm6_seeds": dict(ARM6_RETRY_SEEDS),
        },
        "runs": runs,
        "schedule_rule": (
            "deterministic draw from random.Random(20261202) in draw_worlds.py; "
            "arm 5 switches: n counts 64ths of a second from 0, "
            "repeat n += max(1, ceil(64 * expovariate(4.0))) while n < 256, "
            "keeping the first draw with 18 switches, "
            ">= 3 zero-torque segments holding >= 2 outputs on the 1/16 s grid, "
            "and final segment length >= 1/8 s"
        ),
        "schema": SCHEMA,
        "worlds": {k: worlds[k] for k in sorted(worlds)},
    }


def render_json(data):
    return json.dumps(data, indent=1, sort_keys=True) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true", help="write worlds.json")
    group.add_argument(
        "--check", action="store_true", help="verify worlds.json matches deterministic draw"
    )
    args = parser.parse_args(argv)

    text = render_json(build_inputs())
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if args.write:
        OUT_PATH.write_text(text, encoding="utf-8")
        print(f"wrote {OUT_PATH.name} ({len(text)} bytes, sha256={digest})")
        return 0
    if not OUT_PATH.is_file():
        print(f"missing {OUT_PATH}", file=sys.stderr)
        return 1
    current = OUT_PATH.read_text(encoding="utf-8")
    if current != text:
        print(
            f"{OUT_PATH.name} differs from deterministic draw (expected sha256={digest})",
            file=sys.stderr,
        )
        return 1
    print(f"ok: {OUT_PATH.name} matches deterministic draw (sha256={digest})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
