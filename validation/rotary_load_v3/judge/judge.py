"""Command-line and programmatic entrypoint for the ``rotary-load-v3`` independent judge."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .c0 import verify_all_references
from .rehearsal import run_rehearsal_fault_planter
from .schema import check_format_sample_dir
from .scoring import score_dataset


def judge_tables(
    *,
    inputs_path: Path,
    ref_dir: Path,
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
    """Run strict 80-digit C0 and score registered (Arms 3-6) or rehearsal (Arm 0) tables."""
    if rehearsal_mode:
        ref_paths = {0: ref_dir / "reference_invented.json"} if ref_dir.is_dir() else {0: ref_dir}
    else:
        ref_paths = {arm: ref_dir / f"reference_arm{arm}.json" for arm in (3, 4, 5, 6)}

    return score_dataset(
        inputs_path=inputs_path,
        ref_paths_by_arm=ref_paths,
        table_dir=table_dir,
        strings_path=strings_path,
        constants_path=constants_path,
        retry_dir=retry_dir,
        format_sample_hash_files=format_sample_hash_files,
        invented_inputs_path=invented_inputs_path,
        invented_ref_path=invented_ref_path,
        write_retry_owed_path=write_retry_owed_path,
        rehearsal_mode=rehearsal_mode,
    )


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Independent version 3 judge for rotary-load-v3 (D308, D453, D459, D460)."
    )
    p.add_argument(
        "--check-format-sample",
        type=Path,
        default=None,
        help="Structure-only parse of format_sample/ (table/ + table-retry/).",
    )
    p.add_argument(
        "--c0-only",
        action="store_true",
        help="Run strict 80-digit C0 reference verification only (no tables opened).",
    )
    p.add_argument(
        "--rehearsal",
        action="store_true",
        help="Score Stage 2 rehearsal table (arm 0 invented worlds).",
    )
    p.add_argument(
        "--rehearsal-faults",
        action="store_true",
        help="Run CRITERIA.md §4 rehearsal fault planter on a Stage 2 rehearsal table.",
    )
    p.add_argument(
        "--inputs", type=Path, default=None, help="Path to worlds.json or inputs_invented.json."
    )
    p.add_argument(
        "--ref-dir",
        type=Path,
        default=None,
        help="Directory holding reference_arm*.json (or reference_invented.json).",
    )
    p.add_argument(
        "--invented-inputs", type=Path, default=None, help="Path to inputs_invented.json."
    )
    p.add_argument(
        "--invented-ref", type=Path, default=None, help="Path to reference_invented.json."
    )
    p.add_argument(
        "--table-dir",
        type=Path,
        default=None,
        help="Directory holding table_arm*.json and SHA256SUMS.",
    )
    p.add_argument("--retry-dir", type=Path, default=None, help="Optional table-retry/ directory.")
    p.add_argument("--strings", type=Path, default=None, help="Path to registered_strings.json.")
    p.add_argument(
        "--constants", type=Path, default=None, help="Path to ENGINE-CONSTANTS-<date>.json."
    )
    p.add_argument(
        "--format-sample-sums",
        type=Path,
        action="append",
        default=[],
        help="Path(s) to FORMAT-SAMPLE-SHA256SUMS note(s).",
    )
    p.add_argument(
        "--retry-owed-out", type=Path, default=None, help="Output path for retry_owed.json."
    )
    p.add_argument(
        "--out", type=Path, default=None, help="Optional JSON output file for the judge record."
    )
    return p


def _emit(payload: dict[str, Any], out_path: Path | None) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.check_format_sample is not None:
        res = check_format_sample_dir(args.check_format_sample, args.constants)
        _emit(res, args.out)
        return 0 if res["fault_count"] == 0 else 1

    if args.c0_only:
        if args.inputs is None or args.ref_dir is None:
            parser.error("--c0-only requires --inputs and --ref-dir")
        arms = (
            ()
            if (
                args.invented_ref is not None
                and not (args.ref_dir / "reference_arm3.json").is_file()
            )
            else (3, 4, 5, 6)
        )
        c0_map = verify_all_references(
            args.ref_dir,
            args.inputs,
            invented_inputs_path=args.invented_inputs,
            invented_ref_path=args.invented_ref,
            arms=arms,
        )
        payload = {
            "all_accepted": all(r.accepted for r in c0_map.values()),
            "results": {
                k: {
                    "path": v.path,
                    "arm": v.arm,
                    "accepted": v.accepted,
                    "refusal_reasons": v.refusal_reasons,
                }
                for k, v in c0_map.items()
            },
        }
        _emit(payload, args.out)
        return 0 if payload["all_accepted"] else 1

    if args.rehearsal_faults:
        if not (
            args.table_dir and args.inputs and args.ref_dir and args.strings and args.constants
        ):
            parser.error(
                "--rehearsal-faults requires --table-dir, --inputs, --ref-dir, "
                "--strings, and --constants"
            )
        tpath = args.table_dir / "table_arm0.json" if args.table_dir.is_dir() else args.table_dir
        rpath = args.ref_dir / "reference_invented.json" if args.ref_dir.is_dir() else args.ref_dir
        res = run_rehearsal_fault_planter(
            rehearsal_table_path=tpath,
            inputs_path=args.inputs,
            ref_path=rpath,
            strings_path=args.strings,
            constants_path=args.constants,
        )
        _emit(res, args.out)
        return 0 if res["all_passed"] else 1

    if args.inputs is None or args.ref_dir is None or args.table_dir is None:
        parser.error("Scoring mode requires --inputs, --ref-dir, and --table-dir")

    record = judge_tables(
        inputs_path=args.inputs,
        ref_dir=args.ref_dir,
        table_dir=args.table_dir,
        strings_path=args.strings,
        constants_path=args.constants,
        retry_dir=args.retry_dir,
        format_sample_hash_files=args.format_sample_sums,
        invented_inputs_path=args.invented_inputs,
        invented_ref_path=args.invented_ref,
        write_retry_owed_path=args.retry_owed_out,
        rehearsal_mode=args.rehearsal,
    )
    _emit(record, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
