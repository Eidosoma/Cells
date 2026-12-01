"""Stage 1 failing-shape scan rehearsal (`48 + 8 + 8`) for rotary-load-v2 (PROTOCOL.md §4 step 5).

Deterministically generates strictly invented worlds from fresh seed `SCAN_SEED = 20261202`:
- 48 L1-shape held-drive invented worlds (`scan-L1-00..47`): `c_P / c_N in [140, 250]`, low drag
  `r b+ in [0.003, 0.01]`, cycling `load_share in (0.0, 0.5, 1.0)`, `h = 1/16, 1/256` s;
- 8 SR-shape strong-ratio invented worlds (`scan-SR-00..07`): `c_P / c_N in [10^4, 10^6]`, low
  drag `r b+ in [0.003, 0.01]`, `h = 1/16, 1/256` s;
- 8 multi-segment / reversing / non-dyadic Arm-5 and Arm-6 invented worlds:
  - `scan-A5-00`: Arm 5 free rotor per-Hz (zero/positive two-level schedule, `h = 1/64, 1/256`)
  - `scan-A5-01`: Arm 5 free rotor unequal reversing torque levels (`h = 1/64, 1/256`)
  - `scan-A5-02`: Arm 5 turned rotor opposing levels short of stall (`h = 1/64, 1/256`)
  - `scan-A5-03`: Arm 5 turned rotor reversing net flux across segments (`h = 1/64, 1/256`)
  - `scan-A6-00..03`: 4 Arm 6 non-dyadic / stall / asymmetric-share register worlds
- Plus optional engine plant probe runs covering all 10 engine plants (`P1..P9` + `P22`) on
  strictly invented worlds (X2 off per D417 reading 1).

All honest ARS(2,2,2) runs carry X2 (`cap = 0.002`) and run cold
(`JAX_ENABLE_COMPILATION_CACHE=false`).
Every generated world is verified distinct from `spec/worlds.json` (first-run rule).

Usage:
  # Pure-Python domain & distinctness check (zero engine runs):
  python -B -m validation.rotary_load_v2.scan_rehearsal check-spec
  # Build inputs and job files (zero engine runs):
  python -B -m validation.rotary_load_v2.scan_rehearsal build OUT_DIR [--no-plants]
  # Execute cold scan rehearsal (run ONLY after judge tag per PROTOCOL.md §4 step 5):
  python -B -m validation.rotary_load_v2.scan_rehearsal run OUT_DIR [--only NAME ...]
"""

import argparse
import json
import math
import random
import subprocess
import sys
import time
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

from validation.rotary_load_v2.driver import exporter, jobs, runner, worlds

SCAN_SEED = 20261202
TEMP_K = 296.15  # Distinct from v1 (298.15 K) and v2 (300.15 K).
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

K_B_DEC = Decimal("1.380649e-23")
PI_DEC = Decimal("3.1415926535897932384626433832795028841971693993751058209749445923")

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
    "P22": (
        "the one-way forward flux scaled by 1 + 2^-20 in _population_one_way "
        "while the booked net is unchanged"
    ),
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
    """Deterministically construct the `48 + 8 + 8` failing-shape scan rehearsal inputs."""
    rng = random.Random(SCAN_SEED)
    kbt = _kbt_pn_nm(TEMP_K)
    scan_worlds = {}
    runs = []

    # --- 48 L1-shape held-drive invented worlds ---
    for i in range(48):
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
    # 10 deterministic switches on 1/64 s grid in (0, 2.0) s (distinct from v2's 18 / 4 s)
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
        drag_value=31.5, drag_per="Hz", torque_schedule=_two_level(0.0, 5.4)
    )
    scan_worlds["scan-A5-01"] = _free_world(
        drag_value=3.75, drag_per="rad_per_s", torque_schedule=_two_level(4.1, -2.35)
    )

    cP_a5, cN_a5, kap_a5, spt_a5 = 54.0, 0.36, 1.1e-8, 5
    th_a5 = 2.0 * math.pi / spt_a5
    tau_stall_a5 = math.log(cP_a5 / cN_a5) * kbt / th_a5
    gamma_a5 = _round_sig(2.8 / ((th_a5 * th_a5 / kbt) * (kap_a5 * cP_a5 * N_F)), 3)
    scan_worlds["scan-A5-02"] = _held_world(
        c_P=cP_a5,
        c_N=cN_a5,
        kappa=kap_a5,
        steps_per_turn=spt_a5,
        load_share=0.5,
        drag_value=gamma_a5,
        torque_schedule=_two_level(
            -round(0.20 * tau_stall_a5, 2), -round(0.75 * tau_stall_a5, 2)
        ),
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
        torque_schedule=_two_level(
            -round(0.15 * tau_stall_a5, 2), -round(1.45 * tau_stall_a5, 2)
        ),
        end_s=2.0,
    )
    for wname in ("scan-A5-00", "scan-A5-01", "scan-A5-02", "scan-A5-03"):
        for h in (0.015625, 0.00390625):
            runs.append(_run_entry(f"{wname} h={h}", 5, wname, "judged", step_s=h))

    arm6_specs = [
        ("scan-A6-00", 3.7, 1.6, 0.5, 0.5, 10.0, 14.0, 72026121),
        ("scan-A6-01", 3.7, 3.7, 0.5, 0.5, 10.0, 6.0, 72026122),
        ("scan-A6-02", 3.7, 5.8, 0.5, 0.5, 10.0, 14.0, 72026123),
        ("scan-A6-03", 4.9, 2.2, 0.25, 0.75, 12.0, 12.0, 72026124),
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

    # --- Optional engine plant probes (P1..P9 + P22, all X2 off) ---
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
        "counts": {"l1": 48, "sr": 8, "arm5_arm6": 8, "total_scan_worlds": 64},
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


def check_spec():
    """Verify domain bounds, counts (`48 + 8 + 8`), and strict distinctness from worlds.json."""
    data = build_scan_inputs(include_plants=True)
    l1 = [k for k in data["worlds"] if k.startswith("scan-L1-")]
    sr = [k for k in data["worlds"] if k.startswith("scan-SR-")]
    a56 = [k for k in data["worlds"] if k.startswith(("scan-A5-", "scan-A6-"))]
    assert len(l1) == 48 and len(sr) == 8 and len(a56) == 8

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
        f"[PASS] scan_rehearsal spec: 48 L1 + 8 SR + 8 Arm5/Arm6 ({len(data['worlds'])} total "
        f"worlds incl. probes, {len(data['runs'])} runs), all distinct from worlds.json & in domain"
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


def run_scan(out_dir, *, only=None):
    """Run scan jobs cold via validation.rotary_load_v2.driver and check clamps & plants."""
    runner.enforce_cold_env()
    out = Path(out_dir)
    inputs = exporter.read_json_unique(out / "scan_inputs.json")
    rec_dir = out / "records"
    rec_dir.mkdir(parents=True, exist_ok=True)
    env = runner.cold_subprocess_env()

    for path in sorted((out / "jobs").glob("*.job.json")):
        job = json.loads(path.read_text(encoding="utf-8"))
        if only and job["run"] not in only:
            continue
        safe = job["run"].replace(" ", "_").replace("=", "_")
        t0 = time.time()
        done = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "validation.rotary_load_v2.driver",
                "run",
                str(path),
                str(rec_dir / f"{safe}.json"),
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        (rec_dir / f"{safe}.log").write_text(done.stdout + done.stderr, encoding="utf-8")
        print(job["run"], "exit", done.returncode, f"{time.time() - t0:.1f}s", flush=True)
        if done.returncode != 0:
            raise RuntimeError(f"{job['run']} failed: {done.stderr[-1000:]}")

    records = exporter.records_by_run(rec_dir)
    exporter.export(inputs, records, out / "table", only=only)

    clamps = []
    honest_incomplete = []
    max_honest_gap = 0.0
    for r in inputs["runs"]:
        if r["name"] not in records:
            continue
        entry = records[r["name"]]["entry"]
        if r["role"] == "judged":
            if entry["status"] != "completed":
                honest_incomplete.append((r["name"], entry["refusal"]))
            gap = entry["series"].get("cycle_one_way_gap_relative")
            if gap:
                mg = max(gap)
                max_honest_gap = max(max_honest_gap, mg)
                if mg >= 0.5:
                    clamps.append((r["name"], mg))
    summary = {
        "completed_records": len(records),
        "honest_incomplete": honest_incomplete,
        "clamps": clamps,
        "max_honest_gap": max_honest_gap,
    }
    (out / "scan_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 1 if (clamps or honest_incomplete) else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check-spec", help="verify 48+8+8 world generation & bounds (no engine runs)")
    bld = sub.add_parser("build", help="write scan_inputs.json and job files (no engine runs)")
    bld.add_argument("out")
    bld.add_argument("--no-plants", action="store_true")
    rn = sub.add_parser("run", help="run cold scan rehearsal (run only after judge tag)")
    rn.add_argument("out")
    rn.add_argument("--only", nargs="+")
    args = parser.parse_args(argv)
    if args.command == "check-spec":
        check_spec()
        return 0
    if args.command == "build":
        build_to_dir(args.out, include_plants=not args.no_plants)
        return 0
    return run_scan(args.out, only=args.only)


if __name__ == "__main__":
    sys.exit(main())
