"""Deterministic generator for fresh invented worlds (`inputs_invented.json`).

Every invented world and run carries the `inv-` prefix, uses parameters distinct
from `spec/worlds.json`, differs from every registered world by >= 2x in at
least one dimensionless group or schedule structure (TABLE.md §7), covers all
Arms 3-6, all classes E/R/S/Z/D/M, all near-tight cases (SPEC.md §7), and
provides places for all 22 plants (P1-P22).
"""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Any

from .math_core import assert_no_cells_imports, d_float, make_constants, make_thermal

INV_DRAW_SEED = 20261299
INV_TEMPERATURE_K = 310.15

# Invented Arm 3 / T5c parameters (distinct from worlds.json:
# T=310.15 vs 300.15, steps_per_turn=9 vs 4 (2.25x Theta), count=3 vs 1/640,
# c_P=88.4/c_N=0.092 vs 57.26/0.34, cap=2.6e-8 vs 1.24e-8, end_s=0.75 vs 1.0)
INV_A3_CP = 88.4
INV_A3_CN = 0.092
INV_A3_CAP = 2.6e-8
INV_A3_SPT = 9
INV_A3_COUNT = 3
INV_A3_END_S = 0.75
INV_A3_STEP_COARSE = 0.0625
INV_A3_STEP_FINE = 0.0078125

# Invented SR forward-dominant world for P22
INV_SR_CP = 74.5
INV_SR_CN = 0.00035
INV_SR_DRAG = 4.5e-5

# Invented Arm 5 schedule: 12 switches (vs 18 in worlds.json), 13 segments,
# starts at level 0, ends at level 0 holding horizon 3.0 s, multiple switches
# landing directly on 1/16 s outputs (0.375, 0.9375, 1.25, 2.0, 2.5).
INV_A5_END_S = 3.0
INV_A5_SWITCHES = [
    0.0,
    0.375,
    0.65625,
    0.9375,
    1.078125,
    1.25,
    1.421875,
    1.71875,
    1.859375,
    2.0,
    2.171875,
    2.34375,
    2.5,
]


def _grid(end_s: float, step_s: float) -> list[float]:
    n = round(end_s / step_s)
    return [i * step_s for i in range(n + 1)]


def _compute_inv_stall_torque(prec: int = 80) -> float:
    consts = make_constants(prec)
    thermal = make_thermal(consts, INV_TEMPERATURE_K)
    with localcontext() as ctx:
        ctx.prec = prec
        c_p = d_float(INV_A3_CP)
        c_n = d_float(INV_A3_CN)
        theta_step = consts.TWO_PI / Decimal(INV_A3_SPT)
        x = (c_n / c_p).ln()
        tau_stall = x * thermal.kBT_pNnm / theta_step
        return float(tau_stall)


def _held_world(
    *,
    c_p: float,
    c_n: float,
    cap: float,
    load_share: float,
    drag_value: float,
    drag_per: str,
    torque_sched: list[list[float]],
    end_s: float,
    outputs_s: list[float],
    count: int = INV_A3_COUNT,
    spt: int = INV_A3_SPT,
) -> dict[str, Any]:
    return {
        "end_s": end_s,
        "execution": {"material_tolerance_fmol": 1e-11},
        "ion": {
            "held": True,
            "start_mM": {"N": c_n, "P": c_p},
            "valence": 0,
            "volumes_pL": None,
        },
        "lock": [[0.0, 0]],
        "membrane": None,
        "outputs_s": outputs_s,
        "population": {
            "capacity_fmol_s": cap,
            "load_share": load_share,
            "slip": None,
            "steps_per_turn": spt,
            "voltage_share": 0.5,
        },
        "rotor": {
            "count": count,
            "drag": {"per": drag_per, "value": drag_value},
            "turned": True,
        },
        "temperature_K": INV_TEMPERATURE_K,
        "torque_pN_nm": torque_sched,
    }


def _free_world(
    *,
    drag_value: float,
    drag_per: str,
    torque_sched: list[list[float]],
    end_s: float,
    outputs_s: list[float],
    count: int = 2,
) -> dict[str, Any]:
    return {
        "end_s": end_s,
        "execution": {"material_tolerance_fmol": 1e-11},
        "ion": None,
        "lock": [[0.0, 0]],
        "membrane": None,
        "outputs_s": outputs_s,
        "population": None,
        "rotor": {
            "count": count,
            "drag": {"per": drag_per, "value": drag_value},
            "turned": False,
        },
        "temperature_K": INV_TEMPERATURE_K,
        "torque_pN_nm": torque_sched,
    }


def _arm5_sched(level0: float, level1: float) -> list[list[float]]:
    return [[t, level0 if idx % 2 == 0 else level1] for idx, t in enumerate(INV_A5_SWITCHES)]


def _run_entry(
    *,
    name: str,
    arm: int,
    world: str,
    step_s: float | None,
    role: str,
    variant: str | None = None,
    plant: str | None = None,
    seed: int | None = None,
    x2_cap: float | None = 0.002,
) -> dict[str, Any]:
    return {
        "arm": arm,
        "energy_check": {"cap": x2_cap} if x2_cap is not None else None,
        "expects": None,
        "name": name,
        "plant": plant,
        "role": role,
        "seed": seed,
        "step": {"s": step_s} if step_s is not None else None,
        "variant": variant,
        "world": world,
    }


def build_invented_inputs(prec: int = 80) -> dict[str, Any]:
    """Construct the complete `inputs_invented.json` specification."""
    assert_no_cells_imports()
    a3_outs = _grid(INV_A3_END_S, 0.0625)
    a4_outs = _grid(6.0, 0.03125)
    a4_cmp = a4_outs[1:]
    a5_outs = _grid(INV_A5_END_S, 0.0625)
    tau_stall = _compute_inv_stall_torque(prec)

    worlds: dict[str, Any] = {
        # Arm 3 invented worlds
        "inv-L1-0": _held_world(
            c_p=INV_A3_CP,
            c_n=INV_A3_CN,
            cap=INV_A3_CAP,
            load_share=0.0,
            drag_value=3.2e-5,
            drag_per="rad_per_s",
            torque_sched=[[0.0, 0.0]],
            end_s=INV_A3_END_S,
            outputs_s=a3_outs,
        ),
        "inv-L2-0": _held_world(
            c_p=INV_A3_CP,
            c_n=INV_A3_CN,
            cap=INV_A3_CAP,
            load_share=0.0,
            drag_value=0.0145,
            drag_per="rad_per_s",
            torque_sched=[[0.0, 0.0]],
            end_s=INV_A3_END_S,
            outputs_s=a3_outs,
        ),
        "inv-L2-h": _held_world(
            c_p=INV_A3_CP,
            c_n=INV_A3_CN,
            cap=INV_A3_CAP,
            load_share=0.5,
            drag_value=0.0145,
            drag_per="rad_per_s",
            torque_sched=[[0.0, 0.0]],
            end_s=INV_A3_END_S,
            outputs_s=a3_outs,
        ),
        "inv-L3-1": _held_world(
            c_p=INV_A3_CP,
            c_n=INV_A3_CN,
            cap=INV_A3_CAP,
            load_share=1.0,
            drag_value=0.24,
            drag_per="rad_per_s",
            torque_sched=[[0.0, 0.0]],
            end_s=INV_A3_END_S,
            outputs_s=a3_outs,
        ),
        "inv-SR": _held_world(
            c_p=INV_SR_CP,
            c_n=INV_SR_CN,
            cap=INV_A3_CAP,
            load_share=0.5,
            drag_value=INV_SR_DRAG,
            drag_per="rad_per_s",
            torque_sched=[[0.0, 0.0]],
            end_s=INV_A3_END_S,
            outputs_s=a3_outs,
        ),
        "inv-Z-h": _held_world(
            c_p=INV_A3_CP,
            c_n=INV_A3_CN,
            cap=INV_A3_CAP,
            load_share=0.5,
            drag_value=0.0,
            drag_per="rad_per_s",
            torque_sched=[[0.0, -18.5]],
            end_s=INV_A3_END_S,
            outputs_s=a3_outs,
        ),
        "inv-S": _held_world(
            c_p=INV_A3_CP,
            c_n=INV_A3_CN,
            cap=INV_A3_CAP,
            load_share=0.5,
            drag_value=0.025,
            drag_per="rad_per_s",
            torque_sched=[[0.0, tau_stall]],
            end_s=INV_A3_END_S,
            outputs_s=a3_outs,
        ),
        "inv-P": _held_world(
            c_p=INV_A3_CP,
            c_n=INV_A3_CN,
            cap=INV_A3_CAP,
            load_share=0.5,
            drag_value=0.025,
            drag_per="rad_per_s",
            torque_sched=[[0.0, -58.0]],
            end_s=INV_A3_END_S,
            outputs_s=a3_outs,
        ),
        "inv-H": _held_world(
            c_p=INV_A3_CP,
            c_n=INV_A3_CN,
            cap=INV_A3_CAP,
            load_share=0.5,
            drag_value=0.088,
            drag_per="Hz",
            torque_sched=[[0.0, 0.0]],
            end_s=INV_A3_END_S,
            outputs_s=a3_outs,
        ),
        # Arm 4 invented worlds (cancellation factor ~ 37158 > W4a's 27747;
        # steps_per_turn=5 vs 10 (2x Theta); count=96 vs 192 (2x N_r))
        "inv-W4a": {
            "compare_s": a4_cmp,
            "end_s": 6.0,
            "execution": {"material_tolerance_fmol": 1e-11},
            "ion": {
                "held": False,
                "start_mM": {"N": 0.35, "P": 34.0},
                "valence": 1,
                "volumes_pL": {"N": 0.0018, "P": 0.14},
            },
            "lock": [[0.0, 0], [3.5, 1], [4.25, 0]],
            "membrane": {"capacitance_pF": 0.24, "start_voltage_mV": 51.5},
            "outputs_s": a4_outs,
            "population": {
                "capacity_fmol_s": 5.2e-6,
                "load_share": 0.5,
                "slip": None,
                "steps_per_turn": 5,
                "voltage_share": 0.5,
            },
            "rotor": {
                "count": 96,
                "drag": {"per": "rad_per_s", "value": 0.095},
                "turned": True,
            },
            "temperature_K": INV_TEMPERATURE_K,
            "torque_pN_nm": [[0.0, 0.0], [2.0, -34.0]],
        },
        "inv-W4b": {
            "compare_s": a4_cmp,
            "end_s": 6.0,
            "execution": {"material_tolerance_fmol": 1e-11},
            "ion": {
                "held": False,
                "start_mM": {"N": 34.0, "P": 0.35},
                "valence": 1,
                "volumes_pL": {"N": 0.14, "P": 0.0018},
            },
            "lock": [[0.0, 0]],
            "membrane": {"capacitance_pF": 0.24, "start_voltage_mV": -51.5},
            "outputs_s": a4_outs,
            "population": {
                "capacity_fmol_s": 5.2e-6,
                "load_share": 0.0,
                "slip": None,
                "steps_per_turn": 5,
                "voltage_share": 1.0,
            },
            "rotor": {
                "count": 96,
                "drag": {"per": "rad_per_s", "value": 0.095},
                "turned": True,
            },
            "temperature_K": INV_TEMPERATURE_K,
            "torque_pN_nm": [[0.0, 0.0]],
        },
        # Arm 5 invented worlds (12 switches vs 18; count=2/3; end_s=3.0 vs 4.0)
        "inv-T5f": _free_world(
            drag_value=27.5,
            drag_per="Hz",
            torque_sched=_arm5_sched(0.0, 11.5),
            end_s=INV_A5_END_S,
            outputs_s=a5_outs,
            count=2,
        ),
        "inv-T5r": _free_world(
            drag_value=3.85,
            drag_per="rad_per_s",
            torque_sched=_arm5_sched(6.4, -3.9),
            end_s=INV_A5_END_S,
            outputs_s=a5_outs,
            count=2,
        ),
        "inv-T5c": _held_world(
            c_p=INV_A3_CP,
            c_n=INV_A3_CN,
            cap=INV_A3_CAP,
            load_share=0.5,
            drag_value=0.025,
            drag_per="rad_per_s",
            torque_sched=_arm5_sched(-5.5, -21.0),
            end_s=INV_A5_END_S,
            outputs_s=a5_outs,
            count=INV_A3_COUNT,
            spt=INV_A3_SPT,
        ),
        # Arm 6 invented register worlds (lanes=1024 vs 2048 (2x), A-w=+-3.1 & 0)
        "inv-G6a": {
            "end_s": 60.0,
            "register": {
                "drive_kBT": 5.2,
                "drive_share": 0.5,
                "lanes": 1024,
                "load_kBT": 2.1,
                "load_share": 0.5,
                "rate_per_s": 8.0,
                "states": 3,
            },
            "temperature_K": INV_TEMPERATURE_K,
        },
        "inv-G6b": {
            "end_s": 13.0,
            "register": {
                "drive_kBT": 5.2,
                "drive_share": 0.5,
                "lanes": 1024,
                "load_kBT": 5.2,
                "load_share": 0.5,
                "rate_per_s": 8.0,
                "states": 3,
            },
            "temperature_K": INV_TEMPERATURE_K,
        },
        "inv-G6c": {
            "end_s": 60.0,
            "register": {
                "drive_kBT": 5.2,
                "drive_share": 0.5,
                "lanes": 1024,
                "load_kBT": 8.3,
                "load_share": 0.5,
                "rate_per_s": 8.0,
                "states": 3,
            },
            "temperature_K": INV_TEMPERATURE_K,
        },
    }

    runs: list[dict[str, Any]] = []
    # Arm 3 honest runs
    for wn in ("inv-L1-0", "inv-L2-0", "inv-L2-h", "inv-L3-1", "inv-SR"):
        for h in (INV_A3_STEP_COARSE, INV_A3_STEP_FINE):
            runs.append(_run_entry(name=f"{wn} h={h}", arm=3, world=wn, step_s=h, role="judged"))
    for wn in ("inv-Z-h", "inv-S", "inv-P", "inv-H"):
        h = INV_A3_STEP_COARSE
        runs.append(_run_entry(name=f"{wn} h={h}", arm=3, world=wn, step_s=h, role="judged"))

    # Arm 4 honest & support restart runs
    for wn in ("inv-W4a", "inv-W4b"):
        for h in (0.03125, 0.015625, 0.0078125):
            runs.append(_run_entry(name=f"{wn} h={h}", arm=4, world=wn, step_s=h, role="judged"))
    runs.append(
        _run_entry(
            name="inv-W4a h=0.015625 restart",
            arm=4,
            world="inv-W4a",
            step_s=0.015625,
            role="support",
            variant="restart at 2.0 s",
        )
    )

    # Arm 5 honest runs
    for wn in ("inv-T5f", "inv-T5r", "inv-T5c"):
        for h in (0.015625, 0.00390625):
            runs.append(_run_entry(name=f"{wn} h={h}", arm=5, world=wn, step_s=h, role="judged"))

    # Arm 6 honest runs
    for wn, seed in (("inv-G6a", 73073101), ("inv-G6b", 73073102), ("inv-G6c", 73073103)):
        runs.append(
            _run_entry(
                name=wn,
                arm=6,
                world=wn,
                step_s=None,
                role="judged",
                seed=seed,
                x2_cap=None,
            )
        )

    # Engine plant runs (P1-P9 + P22, 12 runs mirroring worlds.json)
    plant_runs_spec = [
        (
            3,
            "inv-P1 inv-L2-0 h=0.0078125",
            "inv-L2-0",
            INV_A3_STEP_FINE,
            "P1",
            "the population's work on its rotor is not booked",
        ),
        (
            3,
            "inv-P2 inv-Z-h h=0.0625",
            "inv-Z-h",
            INV_A3_STEP_COARSE,
            "P2",
            "the load's work enters the affinity with its sign reversed",
        ),
        (
            3,
            "inv-P3 inv-S h=0.0625",
            "inv-S",
            INV_A3_STEP_COARSE,
            "P3",
            (
                "a slip mode at a twentieth of the capacity, "
                "and the angle read from the population's ion transfer"
            ),
        ),
        (
            3,
            "inv-P4 inv-L2-h h=0.0078125",
            "inv-L2-h",
            INV_A3_STEP_FINE,
            "P4",
            "no load in the reverse rate",
        ),
        (
            3,
            "inv-P6 inv-H h=0.0625",
            "inv-H",
            INV_A3_STEP_COARSE,
            "P6",
            "a drag declared per Hz taken as per rad/s",
        ),
        (
            3,
            "inv-P8 inv-L3-1 h=0.0078125",
            "inv-L3-1",
            INV_A3_STEP_FINE,
            "P8",
            "the angle advanced per fmol of cycles, not per rotor",
        ),
        (
            3,
            "inv-P9 inv-L2-0 h=0.0078125",
            "inv-L2-0",
            INV_A3_STEP_FINE,
            "P9",
            "the drag torque lagged one step",
        ),
        (
            3,
            "inv-P22 inv-SR h=0.0078125",
            "inv-SR",
            INV_A3_STEP_FINE,
            "P22",
            "the one-way forward flux scaled by 1 + 2^-20 while the booked net is unchanged",
        ),
        (
            4,
            "inv-P7 inv-W4a h=0.0078125",
            "inv-W4a",
            0.0078125,
            "P7",
            "the reverse step's ion not moved",
        ),
        (
            5,
            "inv-P4 inv-T5c h=0.00390625",
            "inv-T5c",
            0.00390625,
            "P4",
            "no load in the reverse rate",
        ),
        (
            5,
            "inv-P5 inv-T5f h=0.00390625",
            "inv-T5f",
            0.00390625,
            "P5",
            "the drag heat booked from the mean speed since t = 0",
        ),
        (
            5,
            "inv-P6 inv-T5f h=0.00390625",
            "inv-T5f",
            0.00390625,
            "P6",
            "a drag declared per Hz taken as per rad/s",
        ),
    ]
    for arm, rname, wn, h, pid, var in plant_runs_spec:
        runs.append(
            _run_entry(
                name=rname,
                arm=arm,
                world=wn,
                step_s=h,
                role="plant",
                variant=var,
                plant=pid,
                x2_cap=None,
            )
        )

    return {
        "draw_seed": INV_DRAW_SEED,
        "retry": {
            "arm4_step_s": 0.00390625,
            "arm6_seeds": {
                "inv-G6a": 73073111,
                "inv-G6b": 73073112,
                "inv-G6c": 73073113,
            },
        },
        "runs": runs,
        "schedule_rule": (
            "invented deterministic worlds for rotary-load-v3 rehearsal; "
            "12 Arm 5 switches on 1/64 s grid holding horizon [2.5, 3.0] s "
            "with multiple switches landing on 1/16 s outputs"
        ),
        "schema": "rotary-load inputs, version 3",
        "worlds": worlds,
    }
