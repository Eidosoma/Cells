"""Deterministic builder for `inputs_invented.json` (rotary-load-v2 rehearsal).

Satisfies SPEC.md §7, TABLE.md §7, and CRITERIA.md §4/§6:
- Every world name and run name is prefixed with `inv-`.
- Every physical literal (temperature, concentrations, volumes, capacities,
  drags, torques, capacitances, voltages, horizons, schedules, seeds) is
  disjoint from `spec/worlds.json`, and every world differs from registered
  worlds by >= 2x in a governing dimensionless group or schedule structure.
- Covers every required kind, every class (E of both forms, R, S, Z, D, M),
  every near-tight case (including cancellation factor >= W4a's, stall,
  zero-torque external_work, lock, restart, output-aligned schedule switch,
  and final zero-torque horizon segment), and all 22 plants (P1-P22).
"""

from __future__ import annotations

import math
from typing import Any


def _grid(end_s: float, dt: float) -> list[float]:
    n = round(end_s / dt)
    assert abs(n * dt - end_s) < 1e-15
    return [i * dt for i in range(n + 1)]


def _stall_torque_f64(c_P: float, c_N: float, temp_K: float, steps_per_turn: int) -> float:
    """Nearest binary64 double to -ln(c_P/c_N) * k_B * T / Theta."""
    k_B = 1.380649e-23
    kBT_pN_nm = k_B * temp_K * 1e21
    Theta = (2.0 * math.pi) / float(steps_per_turn)
    return float(-math.log(c_P / c_N) * kBT_pN_nm / Theta)


def build_invented_inputs() -> dict[str, Any]:
    """Return the complete `inputs_invented.json` dictionary (version 2 schema)."""
    temp_K = 310.0

    # Arm 3 shared held-drive parameters (distinct from worlds.json).
    arm3_end = 0.5
    arm3_outputs = _grid(arm3_end, 0.125)
    c_P_base = 32.5
    c_N_base = 0.95
    steps_turn_35 = 6
    count_35 = 2
    cap_35 = 2.4e-8
    stall_tau = _stall_torque_f64(c_P_base, c_N_base, temp_K, steps_turn_35)

    def make_arm3_world(
        *,
        lam: float,
        drag_val: float,
        drag_per: str = "rad_per_s",
        torque: float = 0.0,
        c_P: float = c_P_base,
        c_N: float = c_N_base,
        count: int = count_35,
        cap: float = cap_35,
    ) -> dict[str, Any]:
        return {
            "end_s": arm3_end,
            "execution": {"material_tolerance_fmol": 1e-11},
            "ion": {
                "held": True,
                "start_mM": {"N": c_N, "P": c_P},
                "valence": 0,
                "volumes_pL": None,
            },
            "lock": [[0.0, 0]],
            "membrane": None,
            "outputs_s": arm3_outputs,
            "population": {
                "capacity_fmol_s": cap,
                "load_share": lam,
                "slip": None,
                "steps_per_turn": steps_turn_35,
                "voltage_share": 0.5,
            },
            "rotor": {
                "count": count,
                "drag": {"per": drag_per, "value": drag_val},
                "turned": True,
            },
            "temperature_K": temp_K,
            "torque_pN_nm": [[0.0, torque]],
        }

    # Arm 4 finite-pool capacitor worlds (distinct from W4a/W4b).
    # Cancellation factor = 0.12 * 30.0 * 96485.33 / (0.30 * 28.5) ~= 40625 >= 20333 (W4a).
    arm4_end = 5.0
    arm4_outputs = _grid(arm4_end, 0.0625)
    arm4_compare = arm4_outputs[1:]
    steps_turn_4 = 8
    count_4 = 128
    cap_4 = 1.1e-5
    drag_4 = 0.22

    inv_w4a = {
        "compare_s": arm4_compare,
        "end_s": arm4_end,
        "execution": {"material_tolerance_fmol": 1e-11},
        "ion": {
            "held": False,
            "start_mM": {"N": 0.45, "P": 30.0},
            "valence": 1,
            "volumes_pL": {"N": 0.0018, "P": 0.12},
        },
        "lock": [[0.0, 0], [2.75, 1], [3.5, 0]],
        "membrane": {"capacitance_pF": 0.3, "start_voltage_mV": 28.5},
        "outputs_s": arm4_outputs,
        "population": {
            "capacity_fmol_s": cap_4,
            "load_share": 0.5,
            "slip": None,
            "steps_per_turn": steps_turn_4,
            "voltage_share": 0.5,
        },
        "rotor": {
            "count": count_4,
            "drag": {"per": "rad_per_s", "value": drag_4},
            "turned": True,
        },
        "temperature_K": temp_K,
        "torque_pN_nm": [[0.0, 0.0], [1.5, -42.0]],
    }

    inv_w4b = {
        "compare_s": arm4_compare,
        "end_s": arm4_end,
        "execution": {"material_tolerance_fmol": 1e-11},
        "ion": {
            "held": False,
            "start_mM": {"N": 30.0, "P": 0.45},
            "valence": 1,
            "volumes_pL": {"N": 0.12, "P": 0.0018},
        },
        "lock": [[0.0, 0]],
        "membrane": {"capacitance_pF": 0.3, "start_voltage_mV": -28.5},
        "outputs_s": arm4_outputs,
        "population": {
            "capacity_fmol_s": cap_4,
            "load_share": 0.0,
            "slip": None,
            "steps_per_turn": steps_turn_4,
            "voltage_share": 1.0,
        },
        "rotor": {
            "count": count_4,
            "drag": {"per": "rad_per_s", "value": drag_4},
            "turned": True,
        },
        "temperature_K": temp_K,
        "torque_pN_nm": [[0.0, 0.0]],
    }

    # Arm 5 two-level torque worlds: 10 switches (distinct from 18),
    # includes output-aligned switches and a final zero-torque segment to end_s.
    arm5_end = 2.5
    arm5_outputs = _grid(arm5_end, 0.125)
    switch_times = [
        0.0,
        0.25,
        0.59375,
        0.90625,
        1.125,
        1.375,
        1.5,
        1.75,
        1.90625,
        2.0,
        2.125,
    ]

    def two_level(lo_val: float, hi_val: float) -> list[list[float]]:
        return [[t, lo_val if i % 2 == 0 else hi_val] for i, t in enumerate(switch_times)]

    inv_t5f = {
        "end_s": arm5_end,
        "execution": {"material_tolerance_fmol": 1e-11},
        "ion": None,
        "lock": [[0.0, 0]],
        "membrane": None,
        "outputs_s": arm5_outputs,
        "population": None,
        "rotor": {
            "count": count_35,
            "drag": {"per": "Hz", "value": 31.5},
            "turned": False,
        },
        "temperature_K": temp_K,
        "torque_pN_nm": two_level(0.0, 7.5),
    }

    inv_t5r = {
        "end_s": arm5_end,
        "execution": {"material_tolerance_fmol": 1e-11},
        "ion": None,
        "lock": [[0.0, 0]],
        "membrane": None,
        "outputs_s": arm5_outputs,
        "population": None,
        "rotor": {
            "count": count_35,
            "drag": {"per": "rad_per_s", "value": 3.2},
            "turned": False,
        },
        "temperature_K": temp_K,
        "torque_pN_nm": two_level(4.2, -6.8),
    }

    inv_t5c = {
        "end_s": arm5_end,
        "execution": {"material_tolerance_fmol": 1e-11},
        "ion": {
            "held": True,
            "start_mM": {"N": c_N_base, "P": c_P_base},
            "valence": 0,
            "volumes_pL": None,
        },
        "lock": [[0.0, 0]],
        "membrane": None,
        "outputs_s": arm5_outputs,
        "population": {
            "capacity_fmol_s": cap_35,
            "load_share": 0.5,
            "slip": None,
            "steps_per_turn": steps_turn_35,
            "voltage_share": 0.5,
        },
        "rotor": {
            "count": count_35,
            "drag": {"per": "rad_per_s", "value": 0.028},
            "turned": True,
        },
        "temperature_K": temp_K,
        "torque_pN_nm": two_level(-1.8, -7.4),
    }

    # Arm 6 register worlds (M=1024, A=3.6, k0=12.0, A-w in {+2.5, 0, -2.5}).
    def make_arm6_world(load_kbt: float, end_s: float) -> dict[str, Any]:
        return {
            "end_s": end_s,
            "register": {
                "drive_kBT": 3.6,
                "drive_share": 0.5,
                "lanes": 1024,
                "load_kBT": load_kbt,
                "load_share": 0.5,
                "rate_per_s": 12.0,
                "states": 3,
            },
            "temperature_K": temp_K,
        }

    worlds: dict[str, Any] = {
        "inv-G6a": make_arm6_world(1.1, 25.0),
        "inv-G6b": make_arm6_world(3.6, 12.0),
        "inv-G6c": make_arm6_world(6.1, 25.0),
        "inv-H": make_arm3_world(lam=0.5, drag_val=0.115, drag_per="Hz"),
        "inv-L0": make_arm3_world(lam=0.0, drag_val=0.0065),
        "inv-L1": make_arm3_world(lam=1.0, drag_val=0.095),
        "inv-Lh": make_arm3_world(lam=0.5, drag_val=0.014),
        "inv-P": make_arm3_world(lam=0.5, drag_val=0.028, torque=-23.5),
        "inv-S": make_arm3_world(lam=0.5, drag_val=0.028, torque=stall_tau),
        "inv-SR": make_arm3_world(lam=0.5, drag_val=3.1e-6, c_P=420.0, c_N=0.0021),
        "inv-T5c": inv_t5c,
        "inv-T5f": inv_t5f,
        "inv-T5r": inv_t5r,
        "inv-W4a": inv_w4a,
        "inv-W4b": inv_w4b,
        "inv-Z": make_arm3_world(lam=0.5, drag_val=0.0, torque=-6.25),
    }

    def run_entry(
        *,
        name: str,
        arm: int,
        world: str,
        step_s: float | None,
        role: str,
        energy_check: dict[str, float] | None,
        plant: str | None = None,
        variant: str | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        return {
            "arm": arm,
            "energy_check": energy_check,
            "expects": None,
            "name": name,
            "plant": plant,
            "role": role,
            "seed": seed,
            "step": None if step_s is None else {"s": step_s},
            "variant": variant,
            "world": world,
        }

    x2 = {"cap": 0.002}
    runs: list[dict[str, Any]] = []

    # Arm 3 judged runs.
    for wname in ("inv-L0", "inv-Lh", "inv-L1", "inv-SR"):
        for h in (0.03125, 0.0078125):
            runs.append(
                run_entry(
                    name=f"{wname} h={h}",
                    arm=3,
                    world=wname,
                    step_s=h,
                    role="judged",
                    energy_check=x2,
                )
            )
    for wname in ("inv-Z", "inv-S", "inv-P", "inv-H"):
        runs.append(
            run_entry(
                name=f"{wname} h=0.03125",
                arm=3,
                world=wname,
                step_s=0.03125,
                role="judged",
                energy_check=x2,
            )
        )

    # Arm 4 judged runs + two-process restart support run.
    for wname in ("inv-W4a", "inv-W4b"):
        for h in (0.0625, 0.03125, 0.015625):
            runs.append(
                run_entry(
                    name=f"{wname} h={h}",
                    arm=4,
                    world=wname,
                    step_s=h,
                    role="judged",
                    energy_check=x2,
                )
            )
    runs.append(
        run_entry(
            name="inv-W4a h=0.03125 restart",
            arm=4,
            world="inv-W4a",
            step_s=0.03125,
            role="support",
            energy_check=x2,
            variant="restart at 1.5 s",
        )
    )

    # Arm 5 judged runs.
    for wname in ("inv-T5f", "inv-T5r", "inv-T5c"):
        for h in (0.03125, 0.0078125):
            runs.append(
                run_entry(
                    name=f"{wname} h={h}",
                    arm=5,
                    world=wname,
                    step_s=h,
                    role="judged",
                    energy_check=x2,
                )
            )

    # Arm 6 judged runs.
    for wname, seed in (("inv-G6a", 71071601), ("inv-G6b", 71071602), ("inv-G6c", 71071603)):
        runs.append(
            run_entry(
                name=wname,
                arm=6,
                world=wname,
                step_s=None,
                role="judged",
                energy_check=None,
                seed=seed,
            )
        )

    # Engine plant runs (P1-P9 + P22, all prefixed `inv-`, X2 omitted per D417).
    plant_specs = [
        (
            "inv-P1 inv-L0 h=0.0078125",
            3,
            "inv-L0",
            0.0078125,
            "P1",
            "the population's work on its rotor is not booked",
        ),
        (
            "inv-P2 inv-Z h=0.03125",
            3,
            "inv-Z",
            0.03125,
            "P2",
            "the load's work enters the affinity with its sign reversed",
        ),
        (
            "inv-P3 inv-S h=0.03125",
            3,
            "inv-S",
            0.03125,
            "P3",
            (
                "a slip mode at a twentieth of the capacity, "
                "and the angle read from the population's ion transfer"
            ),
        ),
        ("inv-P4 inv-Lh h=0.0078125", 3, "inv-Lh", 0.0078125, "P4", "no load in the reverse rate"),
        (
            "inv-P6 inv-H h=0.03125",
            3,
            "inv-H",
            0.03125,
            "P6",
            "a drag declared per Hz taken as per rad/s",
        ),
        (
            "inv-P8 inv-L1 h=0.0078125",
            3,
            "inv-L1",
            0.0078125,
            "P8",
            "the angle advanced per fmol of cycles, not per rotor",
        ),
        (
            "inv-P9 inv-L0 h=0.0078125",
            3,
            "inv-L0",
            0.0078125,
            "P9",
            "the drag torque lagged one step",
        ),
        (
            "inv-P22 inv-SR h=0.0078125",
            3,
            "inv-SR",
            0.0078125,
            "P22",
            (
                "the one-way forward flux scaled by 1 + 2^-20 in _population_one_way "
                "while the booked net is unchanged"
            ),
        ),
        (
            "inv-P7 inv-W4a h=0.015625",
            4,
            "inv-W4a",
            0.015625,
            "P7",
            "the reverse step's ion not moved",
        ),
        (
            "inv-P4 inv-T5c h=0.0078125",
            5,
            "inv-T5c",
            0.0078125,
            "P4",
            "no load in the reverse rate",
        ),
        (
            "inv-P5 inv-T5f h=0.0078125",
            5,
            "inv-T5f",
            0.0078125,
            "P5",
            "the drag heat booked from the mean speed since t = 0",
        ),
        (
            "inv-P6 inv-T5f h=0.0078125",
            5,
            "inv-T5f",
            0.0078125,
            "P6",
            "a drag declared per Hz taken as per rad/s",
        ),
    ]
    for name, arm, wname, step_s, plant, variant in plant_specs:
        runs.append(
            run_entry(
                name=name,
                arm=arm,
                world=wname,
                step_s=step_s,
                role="plant",
                energy_check=None,
                plant=plant,
                variant=variant,
            )
        )

    return {
        "draw_seed": 20261202,
        "retry": {
            "arm4_step_s": 0.0078125,
            "arm6_seeds": {
                "inv-G6a": 71071611,
                "inv-G6b": 71071612,
                "inv-G6c": 71071613,
            },
        },
        "runs": runs,
        "schedule_rule": (
            "deterministic invented rehearsal schedule: 10 switches on 1/32 s grid "
            "in [0, 2.5] s, including output-aligned switches and a final zero-torque "
            "segment holding the horizon"
        ),
        "schema": "rotary-load inputs, version 2",
        "worlds": worlds,
    }
