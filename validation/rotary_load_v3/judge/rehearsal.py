"""Rehearsal fault planter for Stage 2 rehearsal (CRITERIA.md §4 faults & P10-P21)."""

from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path
from typing import Any

from .schema import sha256_file, strict_load_json
from .scoring import score_dataset


def _write_table_and_sums(folder: Path, filename: str, payload: dict[str, Any]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    tpath = folder / filename
    tpath.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    digest = sha256_file(tpath)
    (folder / "SHA256SUMS").write_text(f"{digest}  {filename}\n", encoding="utf-8")
    return tpath


def inject_fault_case(
    *,
    base_table: dict[str, Any],
    table_filename: str,
    target_run: str,
    fault_kind: str,
    inputs_path: Path,
    ref_paths_by_arm: dict[int, Path],
    strings_path: Path,
    constants_path: Path,
    rehearsal_mode: bool = True,
) -> dict[str, Any]:
    """Inject one named CRITERIA.md §4 fault into an isolated temp copy and score it."""
    with tempfile.TemporaryDirectory(prefix="rlv3_rehearsal_fault_") as tmp:
        tdir = Path(tmp) / "table"
        tdir.mkdir(parents=True, exist_ok=True)
        tbl = copy.deepcopy(base_table)
        fmt_hash_files: list[Path] = []
        s_path = strings_path
        c_path = constants_path

        entry = tbl["runs"][target_run]
        if fault_kind == "departing_echo":
            entry["inputs"]["temperature_K"] = float(entry["inputs"]["temperature_K"]) + 5.0
            _write_table_and_sums(tdir, table_filename, tbl)
        elif fault_kind == "checkout_dirty":
            entry["source"]["checkout_dirty"] = True
            _write_table_and_sums(tdir, table_filename, tbl)
        elif fault_kind == "bad_revision":
            entry["source"]["engine_revision"] = "0" * 40
            _write_table_and_sums(tdir, table_filename, tbl)
        elif fault_kind == "non_empty_snapshot_patch":
            entry["source"]["snapshot_patch_sha256"] = "1" * 64
            _write_table_and_sums(tdir, table_filename, tbl)
        elif fault_kind == "missing_record_sha256":
            entry["record_sha256"] = ""
            _write_table_and_sums(tdir, table_filename, tbl)
        elif fault_kind == "host_patch_on_honest":
            entry["host_patch"] = {"id": "P1", "change": "injected", "sha256": "a" * 64}
            _write_table_and_sums(tdir, table_filename, tbl)
        elif fault_kind == "type_only_echo":
            if "rotor" in entry["inputs"]:
                entry["inputs"]["rotor"]["turned"] = int(entry["inputs"]["rotor"]["turned"])
            else:
                entry["inputs"]["register"]["lanes"] = float(entry["inputs"]["register"]["lanes"])
            _write_table_and_sums(tdir, table_filename, tbl)
        elif fault_kind == "extra_energy_check_other":
            if entry["execution"].get("energy_check") is not None:
                entry["execution"]["energy_check"]["other"] = {"extra": 1}
            _write_table_and_sums(tdir, table_filename, tbl)
        elif fault_kind == "non_finite_leaf":
            if entry.get("series"):
                first_s = sorted(entry["series"].keys())[0]
                entry["series"][first_s][-1] = float("nan")
            elif entry.get("lanes"):
                entry["lanes"]["heat"][0] = float("nan")
            _write_table_and_sums(tdir, table_filename, tbl)
        elif fault_kind == "missing_leaf":
            if entry.get("series"):
                first_s = sorted(entry["series"].keys())[0]
                entry["series"][first_s] = entry["series"][first_s][:-1]
            _write_table_and_sums(tdir, table_filename, tbl)
        elif fault_kind == "unregistered_run":
            tbl["runs"]["unregistered-phantom-run"] = copy.deepcopy(entry)
            _write_table_and_sums(tdir, table_filename, tbl)
        elif fault_kind == "bad_sha256sums":
            _write_table_and_sums(tdir, table_filename, tbl)
            (tdir / "SHA256SUMS").write_text(f"{'f' * 64}  {table_filename}\n", encoding="utf-8")
        elif fault_kind == "duplicate_key":
            raw = json.dumps(tbl, indent=1, sort_keys=True)
            # Duplicate the top-level "missing" key cleanly
            idx = raw.rfind('"missing"')
            dup_raw = raw[:idx] + '"missing": [],\n ' + raw[idx:]
            tpath = tdir / table_filename
            tpath.write_text(dup_raw, encoding="utf-8")
            (tdir / "SHA256SUMS").write_text(
                f"{sha256_file(tpath)}  {table_filename}\n", encoding="utf-8"
            )
        elif fault_kind == "format_sample_table":
            tpath = _write_table_and_sums(tdir, table_filename, tbl)
            fnote = Path(tmp) / "FORMAT-SAMPLE-SHA256SUMS.txt"
            fnote.write_text(f"{sha256_file(tpath)}  table/{table_filename}\n", encoding="utf-8")
            fmt_hash_files = [fnote]
        elif fault_kind == "refused_constants":
            bad_c = strict_load_json(constants_path).data
            bad_c["c_net"] = 2048.0
            c_path = Path(tmp) / "ENGINE-CONSTANTS-bad.json"
            c_path.write_text(json.dumps(bad_c, indent=1) + "\n", encoding="utf-8")
            _write_table_and_sums(tdir, table_filename, tbl)
        else:
            raise ValueError(f"Unknown rehearsal fault kind: {fault_kind!r}")

        res = score_dataset(
            inputs_path=inputs_path,
            ref_paths_by_arm=ref_paths_by_arm,
            table_dir=tdir,
            strings_path=s_path,
            constants_path=c_path,
            format_sample_hash_files=fmt_hash_files,
            rehearsal_mode=rehearsal_mode,
        )
        return {
            "fault_kind": fault_kind,
            "target_run": target_run,
            "run_verdict": res["runs"].get(target_run, {}).get("verdict"),
            "entry_count": res["runs"].get(target_run, {}).get("entry_count"),
            "d_verdict": res["runs"].get(target_run, {}).get("d_verdict"),
            "provenance_faults": res["runs"].get(target_run, {}).get("provenance_faults"),
            "departing_echo": res["runs"].get(target_run, {}).get("departing_echo"),
            "arms": {k: v["verdict"] for k, v in res["arms"].items()},
            "constants_used_ceilings": res["constants_note"]["used_ceilings"],
            "flags": res["flags"],
        }


DEFAULT_REHEARSAL_FAULTS = (
    "departing_echo",
    "checkout_dirty",
    "bad_revision",
    "non_empty_snapshot_patch",
    "missing_record_sha256",
    "host_patch_on_honest",
    "type_only_echo",
    "extra_energy_check_other",
    "non_finite_leaf",
    "missing_leaf",
    "unregistered_run",
    "bad_sha256sums",
    "duplicate_key",
    "format_sample_table",
    "refused_constants",
)


def run_rehearsal_fault_planter(
    *,
    rehearsal_table_path: Path,
    inputs_path: Path,
    ref_path: Path,
    strings_path: Path,
    constants_path: Path,
    target_run: str | None = None,
) -> dict[str, Any]:
    """Run all default §4 rehearsal fault injections on a rehearsal table and check outcomes."""
    base_table = strict_load_json(rehearsal_table_path).data
    inputs_data = strict_load_json(inputs_path).data
    if target_run is None:
        # Pick the first honest judged Arm 3 run
        for r in inputs_data["runs"]:
            if r["role"] == "judged" and r["arm"] == 3 and r["name"] in base_table["runs"]:
                target_run = r["name"]
                break
    if target_run is None:
        raise ValueError("Could not select a target honest run in rehearsal table")

    checks: dict[str, dict[str, Any]] = {}
    all_ok = True
    for fk in DEFAULT_REHEARSAL_FAULTS:
        out = inject_fault_case(
            base_table=base_table,
            table_filename=rehearsal_table_path.name,
            target_run=target_run,
            fault_kind=fk,
            inputs_path=inputs_path,
            ref_paths_by_arm={0: ref_path},
            strings_path=strings_path,
            constants_path=constants_path,
            rehearsal_mode=True,
        )
        if fk in ("departing_echo", "format_sample_table"):
            ok = out["run_verdict"] == "INCONC" and out["entry_count"] == 0
        elif fk == "non_finite_leaf":
            ok = out["run_verdict"] == "FAIL"
        elif fk == "refused_constants":
            ok = out["constants_used_ceilings"] and out["arms"][3] == "INCONC"
        elif fk == "unregistered_run":
            ok = out["arms"][3] == "INCONC" and bool(out["flags"])
        elif fk == "missing_leaf":
            ok = out["run_verdict"] == "INCONC"
        else:
            ok = (
                out["run_verdict"] == "INCONC"
                and out["entry_count"] > 0
                and bool(out["provenance_faults"])
            )
        out["passed"] = ok
        checks[fk] = out
        if not ok:
            all_ok = False

    return {
        "target_run": target_run,
        "all_passed": all_ok,
        "fault_count": len(DEFAULT_REHEARSAL_FAULTS),
        "checks": checks,
    }
