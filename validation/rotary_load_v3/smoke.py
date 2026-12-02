"""Quick cold end-to-end smoke check for rotary-load-v3 tooling on tiny invented worlds.

Verifies without running ANY registered world from `spec/worlds.json`:
1. `ENGINE-CONSTANTS-2026-12-02.json` passes BOTH `driver.constants.ast_departures()` (pure AST
   audit of `src/cells/`, confirming post-D460 X2 floor hooks) and `driver.constants.departures()`.
2. `plants/PATCH-SHA256SUMS` matches every patch file (`p1.py..p9.py`, `p22.py`) and every patch
   module exposes `ID`, `CHANGE` (matching `spec/worlds.json`), and callable `apply`.
3. Cold execution guard (`enforce_cold_env`) refuses `JAX_ENABLE_COMPILATION_CACHE=true`.
4. First-run guard (`first_run_rule`) refuses an unregistered job carrying a registered world,
   and refuses `energy_check` attached to a plant job (D417 reading 1).
5. Two tiny invented 4-step held-drive worlds (`inv-smoke-L1` low-drag and `inv-smoke-P` uphill
   past-stall reversal, NEITHER in `worlds.json`) run cold with X2 (`cap = 0.002`, exercising the
   post-D460 turned-rotor solve-share floor on `inv-smoke-P`), export a `version 3` table with
   `units["gap"] == "1"` and `cycle_one_way_gap_relative` (`gap[0] == 0`, `max(gap) < 0.5`), and
   pass `SHA256SUMS`, `record_sha256`, and `jax_cache_entries == 0` verification.
6. `inv-smoke-L1` runs cold under Plant P22 (`X2 = None`), confirming `host_patch` loading,
   bit-for-bit preservation of `forward` and `reverse` (D453 blind spot), and
   `cycle_one_way_gap_relative` jump to `~2^-20`.

Usage (pinned to CPU 13, cold):
  taskset -c 13 env JAX_ENABLE_COMPILATION_CACHE=false JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu \\
    PYTHONPATH=src:. /mnt/workspaces/Cells/venv-cpu/bin/python -B \\
    -m validation.rotary_load_v3.smoke --cpu 13
"""

import argparse
import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from validation.rotary_load_v3.driver import constants, exporter, runner, worlds
from validation.rotary_load_v3.plants import PATCH_MODULES

PACKAGE_ROOT = Path(__file__).resolve().parent
CONSTANTS_PATH = PACKAGE_ROOT / "ENGINE-CONSTANTS-2026-12-02.json"
PATCH_SUMS_PATH = PACKAGE_ROOT / "plants" / "PATCH-SHA256SUMS"
JAX_CACHE_ENTRY = re.compile(r"^.+-[0-9a-f]{64}-cache$")


def tiny_invented_world():
    """Return one tiny 4-step invented low-drag held-drive world absent from worlds.json."""
    return {
        "end_s": 0.25,
        "execution": {"material_tolerance_fmol": 1e-11},
        "ion": {
            "held": True,
            "start_mM": {"N": 0.25, "P": 37.5},
            "valence": 0,
            "volumes_pL": None,
        },
        "lock": [[0.0, 0]],
        "membrane": None,
        "outputs_s": [0.0, 0.0625, 0.125, 0.1875, 0.25],
        "population": {
            "capacity_fmol_s": 1.2e-8,
            "load_share": 0.5,
            "slip": None,
            "steps_per_turn": 5,
            "voltage_share": 0.5,
        },
        "rotor": {
            "count": 1,
            "drag": {"per": "rad_per_s", "value": 3.0e-5},
            "turned": True,
        },
        "temperature_K": 294.15,
        "torque_pN_nm": [[0.0, 0.0]],
    }


def tiny_past_stall_world():
    """Return one tiny 4-step invented past-stall uphill-pumping world (tests D460 X2 floor)."""
    return {
        "end_s": 0.25,
        "execution": {"material_tolerance_fmol": 1e-11},
        "ion": {
            "held": True,
            "start_mM": {"N": 0.25, "P": 37.5},
            "valence": 0,
            "volumes_pL": None,
        },
        "lock": [[0.0, 0]],
        "membrane": None,
        "outputs_s": [0.0, 0.0625, 0.125, 0.1875, 0.25],
        "population": {
            "capacity_fmol_s": 1.2e-8,
            "load_share": 0.5,
            "slip": None,
            "steps_per_turn": 5,
            "voltage_share": 0.5,
        },
        "rotor": {
            "count": 1,
            "drag": {"per": "rad_per_s", "value": 0.025},
            "turned": True,
        },
        "temperature_K": 294.15,
        "torque_pN_nm": [[0.0, -24.5]],  # Past stall (~1.5x |tau_stall|): pumps uphill (omega < 0).
    }


def count_jax_cache_entries(root):
    """Count any JAX persistent cache entry files under `root` (cold check D321 R2)."""
    found = []
    for folder, _, names in os.walk(root):
        found.extend(os.path.join(folder, n) for n in names if JAX_CACHE_ENTRY.match(n))
    return sorted(found)


def check_constants():
    data = constants.read(CONSTANTS_PATH.read_text(encoding="utf-8"))
    ast_found = constants.ast_departures(data)
    if ast_found:
        raise AssertionError(f"ENGINE-CONSTANTS AST departures: {ast_found}")
    rt_found = constants.departures(data)
    if rt_found:
        raise AssertionError(f"ENGINE-CONSTANTS runtime departures: {rt_found}")
    print(
        f"[PASS] constants (AST + runtime): {CONSTANTS_PATH.name} "
        f"({len(data)} keys, c_net={data['c_net']})"
    )


def check_patches():
    reg = worlds.registered_inputs()
    expected_variants = {
        r["plant"]: r["variant"] for r in reg["runs"] if r.get("plant") is not None
    }
    sums = {}
    for line in PATCH_SUMS_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, fname = line.split("  ", 1)
        sums[fname] = digest
    expected_files = {f"{m}.py" for m in PATCH_MODULES}
    if set(sums) != expected_files:
        raise AssertionError(f"PATCH-SHA256SUMS files {sorted(sums)} != {sorted(expected_files)}")
    for mod_name in PATCH_MODULES:
        fname = f"{mod_name}.py"
        path = PACKAGE_ROOT / "plants" / fname
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != sums[fname]:
            raise AssertionError(f"{fname}: sha256 {actual} != PATCH-SHA256SUMS {sums[fname]}")
        mod = importlib.import_module(f"validation.rotary_load_v3.plants.{mod_name}")
        if not callable(getattr(mod, "apply", None)):
            raise AssertionError(f"{mod_name}: missing apply()")
        if mod.ID not in expected_variants:
            raise AssertionError(f"{mod_name}: ID {mod.ID!r} not in spec/worlds.json plants")
        if mod.CHANGE != expected_variants[mod.ID]:
            raise AssertionError(
                f"{mod_name}: CHANGE {mod.CHANGE!r} != worlds.json {expected_variants[mod.ID]!r}"
            )
        if mod.ID == "P3" and not callable(getattr(mod, "echoed", None)):
            raise AssertionError("p3: missing echoed()")
    print(f"[PASS] patches: {len(PATCH_MODULES)} modules verified against PATCH-SHA256SUMS & spec")
    return sums


def check_guards():
    # 1. Cold execution guard refuses truthy JAX_ENABLE_COMPILATION_CACHE.
    try:
        runner.enforce_cold_env({"JAX_ENABLE_COMPILATION_CACHE": "true"})
    except runner.Refused:
        pass
    else:
        raise AssertionError("enforce_cold_env failed to refuse JAX_ENABLE_COMPILATION_CACHE=true")

    # 2. First-run rule refuses any registered world from worlds.json without stepping it.
    reg = worlds.registered_inputs()
    sample_world_name = next(iter(sorted(reg["worlds"])))
    fake_reg_job = {
        "kind": runner.JOB_KIND,
        "run": f"probe {sample_world_name}",
        "arm": 3,
        "world": sample_world_name,
        "block": reg["worlds"][sample_world_name],
        "step_s": 0.0625,
        "role": "judged",
        "variant": None,
        "plant": None,
        "energy_check": None,
        "seed": None,
        "registered": False,
    }
    try:
        runner.first_run_rule(fake_reg_job)
    except runner.Refused:
        pass
    else:
        raise AssertionError("first_run_rule failed to refuse registered world!")

    # 3. Plant X2 guard refuses energy_check on a plant job.
    fake_plant_x2 = {
        "kind": runner.JOB_KIND,
        "run": "inv-smoke-p22-x2",
        "arm": 3,
        "world": "inv-smoke-L1",
        "block": tiny_invented_world(),
        "step_s": 0.0625,
        "role": "plant",
        "variant": "x",
        "plant": "P22",
        "energy_check": {"cap": 0.002},
        "seed": None,
        "registered": False,
    }
    try:
        runner.first_run_rule(fake_plant_x2)
    except runner.Refused:
        pass
    else:
        raise AssertionError("first_run_rule failed to refuse X2 on a plant job!")
    print("[PASS] guards: cold env, first-run rule (0 registered worlds run), and plant X2 guard")


def run_smoke(work_dir, *, expected_cpu=None):
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    patch_sums = check_patches()
    check_constants()
    check_guards()

    block_l1 = tiny_invented_world()
    block_p = tiny_past_stall_world()
    for name, blk in (("inv-smoke-L1", block_l1), ("inv-smoke-P", block_p)):
        if worlds.registered(blk) is not None:
            raise AssertionError(f"{name} unexpectedly matched worlds.json!")

    p22_mod = importlib.import_module("validation.rotary_load_v3.plants.p22")
    honest_job = {
        "kind": runner.JOB_KIND,
        "run": "inv-smoke-L1 h=0.0625",
        "arm": 3,
        "world": "inv-smoke-L1",
        "block": block_l1,
        "step_s": 0.0625,
        "role": "judged",
        "variant": None,
        "plant": None,
        "energy_check": {"cap": 0.002},
        "seed": None,
        "registered": False,
    }
    past_stall_job = {
        "kind": runner.JOB_KIND,
        "run": "inv-smoke-P h=0.0625",
        "arm": 3,
        "world": "inv-smoke-P",
        "block": block_p,
        "step_s": 0.0625,
        "role": "judged",
        "variant": None,
        "plant": None,
        "energy_check": {"cap": 0.002},
        "seed": None,
        "registered": False,
    }
    p22_job = {
        "kind": runner.JOB_KIND,
        "run": "inv-P22 inv-smoke-L1 h=0.0625",
        "arm": 3,
        "world": "inv-smoke-L1",
        "block": block_l1,
        "step_s": 0.0625,
        "role": "plant",
        "variant": p22_mod.CHANGE,
        "plant": "P22",
        "energy_check": None,
        "seed": None,
        "registered": False,
    }
    env = runner.cold_subprocess_env()
    records_dir = work / "records"
    records_dir.mkdir(parents=True, exist_ok=True)

    for tag, job in (("honest", honest_job), ("past_stall", past_stall_job), ("p22", p22_job)):
        job_path = work / f"{tag}.job.json"
        rec_path = records_dir / f"{tag}.json"
        job_path.write_text(json.dumps(job, indent=1) + "\n", encoding="utf-8")
        t0 = time.time()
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
        elapsed = time.time() - t0
        if done.returncode != 0:
            raise RuntimeError(f"smoke {tag} failed (exit {done.returncode}):\n{done.stderr}")
        print(f"[PASS] driver ({tag}): completed in {elapsed:.1f}s (cold)")

    inputs = {
        "schema": worlds.SCHEMA,
        "worlds": {"inv-smoke-L1": block_l1, "inv-smoke-P": block_p},
        "runs": [
            {
                "arm": 3,
                "energy_check": j["energy_check"],
                "expects": None,
                "name": j["run"],
                "plant": j["plant"],
                "role": j["role"],
                "seed": None,
                "step": {"s": 0.0625},
                "variant": j["variant"],
                "world": j["world"],
            }
            for j in (honest_job, past_stall_job, p22_job)
        ],
    }
    recs = exporter.records_by_run(records_dir)
    table_dir = work / "table"
    sums = exporter.export(inputs, recs, table_dir)

    table = exporter.read_json_unique(table_dir / "table_arm3.json")
    assert table["kind"] == "rotary-load engine table, version 3"
    assert table["units"]["gap"] == "1"
    assert exporter.sha256(table_dir / "table_arm3.json") == sums["table_arm3.json"]

    e_h = table["runs"][honest_job["run"]]
    e_ps = table["runs"][past_stall_job["run"]]
    e_p = table["runs"][p22_job["run"]]
    assert e_h["status"] == "completed"
    assert e_ps["status"] == "completed", f"past-stall D460 X2 failed: {e_ps['refusal']}"
    assert e_p["status"] == "completed"
    assert e_ps["series"]["omega"][-1] < 0.0, "expected uphill past-stall reversal omega < 0"
    for e_honest in (e_h, e_ps):
        assert e_honest["execution"]["energy_check"] == {
            "id": worlds.X2,
            "cap": 0.002,
            "other": {},
        }
    assert e_p["execution"]["energy_check"] is None
    assert e_p["host_patch"]["id"] == "P22"
    assert e_p["host_patch"]["sha256"] == patch_sums["p22.py"]

    gap_h = e_h["series"]["cycle_one_way_gap_relative"]
    gap_ps = e_ps["series"]["cycle_one_way_gap_relative"]
    gap_p = e_p["series"]["cycle_one_way_gap_relative"]
    assert gap_h[0] == 0.0 and max(gap_h) < 1e-12 < 0.5, f"unexpected honest gap {gap_h}"
    assert gap_ps[0] == 0.0 and max(gap_ps) < 1e-12 < 0.5, f"unexpected P-shape gap {gap_ps}"
    assert gap_p[0] == 0.0 and 5e-7 < gap_p[-1] < 2e-6, f"unexpected P22 gap {gap_p}"
    assert e_h["series"]["forward"] == e_p["series"]["forward"], (
        "D453 blind spot expected bit-for-bit honest forward under P22"
    )
    assert e_h["series"]["reverse"] == e_p["series"]["reverse"], (
        "D453 blind spot expected bit-for-bit honest reverse under P22"
    )

    for entry in (e_h, e_ps, e_p):
        rec = exporter.read_json_unique(table_dir / entry["record"])
        assert rec["extra"]["runtime"]["jax_compilation_cache"] == "disabled"
        assert rec["extra"]["runtime"]["jax_enable_compilation_cache"] is False
        if expected_cpu is not None:
            assert rec["extra"]["runtime"]["cpu_affinity"] == [expected_cpu], (
                f"unexpected cpu_affinity {rec['extra']['runtime']['cpu_affinity']}"
            )
    ps_rec = exporter.read_json_unique(table_dir / e_ps["record"])
    ps_x2_ratio = ps_rec["extra"]["diagnostics"].get("max_step_doubled_energy_ratio")
    cache_entries = count_jax_cache_entries(work)
    assert len(cache_entries) == 0, f"unexpected JAX cache entries: {cache_entries}"
    print(
        f"[PASS] exporter (version 3), D460 past-stall X2 (ratio={ps_x2_ratio:.3e}), "
        f"& P22 blind spot: honest max_gap={max(gap_h):.3e}, P22 gap={gap_p[-1]:.3e}, "
        f"jax_cache_entries=0"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--keep", help="optional output directory to preserve smoke artifacts")
    parser.add_argument("--cpu", type=int, default=None, help="pin process & children to CPU core")
    args = parser.parse_args(argv)
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    runner.enforce_cold_env()
    if args.keep:
        run_smoke(args.keep, expected_cpu=args.cpu)
    else:
        with tempfile.TemporaryDirectory(prefix="rotary_load_v3_smoke_") as tmp:
            run_smoke(tmp, expected_cpu=args.cpu)
    print("ALL SMOKE CHECKS PASSED (0 registered worlds run)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
