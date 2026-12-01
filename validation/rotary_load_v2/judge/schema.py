"""Schema constants, unique-key JSON loading, echo checks, and format-sample validation."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from .math_v2 import (
    CEILING_A_MAX,
    CEILING_C_MINUS,
    CEILING_C_NET,
    CEILING_C_PLUS,
    CEILING_CONSTANTS,
    CEILING_L_BR,
    EngineConstants,
    float_bits_equal,
)

# Version 2 schema & kind literals (CRITERIA.md §4).
INPUTS_SCHEMA_V2 = "rotary-load inputs, version 2"
REFERENCE_KIND_V2 = "rotary-load reference, version 2"
TABLE_KIND_V2 = "rotary-load engine table, version 2"
REGISTERED_STRINGS_KIND_V2 = "rotary-load registered strings, version 2"
ENGINE_CONSTANTS_KIND = "rotary-load engine constants, version 2"
RETRY_OWED_KIND_V2 = "rotary-load retry owed, version 2"

EMPTY_FILE_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

EXPECTED_UNITS_V2: dict[str, str] = {
    "angle": "rad",
    "speed": "rad/s",
    "energy": "pJ",
    "amount": "fmol",
    "voltage": "mV",
    "time": "s",
    "register_energy": "kBT",
    "register_count": "1",
    "gap": "1",
}

FLOOR_LEDGERS: dict[str, str] = {
    "local": "fmol",
    "outside": "fmol",
    "total": "fmol",
    "charge": "C",
    "electrode": "C",
    "global_charge": "C",
    "energy": "pJ",
    "reservoir_work": "pJ",
    "electrode_work": "pJ",
    "metabolic_work": "pJ",
    "rotor_energy": "pJ",
    "rotor_turns": "rad",
    "dissipation": "pJ",
}

DEFAULT_ROLES: dict[str, str] = {
    "rotor_energy": "rotor_energy",
    "rotor_turns": "rotor_turns",
    "energy": "energy",
    "material": "local",
}

REQUIRED_TABLE_KEYS = frozenset({"kind", "arm", "runs", "missing", "units"})

REQUIRED_RUN_ENTRY_KEYS = frozenset(
    {
        "status",
        "world",
        "variant",
        "plant",
        "ids",
        "step_s",
        "steps",
        "seed",
        "execution",
        "t",
        "series",
        "lanes",
        "inputs",
        "definition",
        "checks",
        "restart",
        "host_patch",
        "refusal",
        "source",
        "record",
        "record_sha256",
    }
)

REQUIRED_SOURCE_KEYS = frozenset(
    {
        "engine_revision",
        "checkout_dirty",
        "snapshot",
        "snapshot_patch_sha256",
        "python",
        "numpy",
        "scipy",
        "jax",
        "blas_threads",
        "machine",
    }
)

REQUIRED_IDS_KEYS = frozenset({"model", "solver", "kinds", "laws", "operators"})
REQUIRED_EXECUTION_KEYS = frozenset({"energy_check", "material_tolerance_fmol"})
REQUIRED_ENERGY_CHECK_KEYS = frozenset({"id", "cap", "other"})
REQUIRED_REFUSAL_KEYS = frozenset({"kind", "message", "time_s"})
REQUIRED_RESTART_KEYS = frozenset({"time_s", "step_index", "through"})
REQUIRED_HOST_PATCH_KEYS = frozenset({"id", "change", "sha256"})
VALID_REFUSAL_KINDS = frozenset({"domain", "definition", "check", "harness"})

REQUIRED_CONSTANTS_KEYS = frozenset(
    {
        "kind",
        "build_revision",
        "bracket_halvings",
        "c_forward",
        "c_reverse",
        "c_net",
        "argument_bound",
    }
)

REQUIRED_STRINGS_TOP_KEYS = frozenset(
    {
        "kind",
        "revision",
        "ids",
        "runs",
        "ledgers",
        "roles",
        "constants_note",
        "constants_sha256",
    }
)

REQUIRED_STRINGS_IDS_KEYS = frozenset(
    {
        "model",
        "inner_model",
        "solver",
        "kind",
        "law",
        "x2",
        "register_model",
        "register_reaction",
    }
)

REQUIRED_LANE_INT_KEYS = frozenset(
    {
        "start",
        "final",
        "forward",
        "reverse",
        "supplied_drive_hi",
        "supplied_drive_lo",
        "supplied_load_lo",
        "supplied_load_hi",
    }
)
REQUIRED_LANE_REAL_KEYS = frozenset({"reservoir_work", "heat"})
REQUIRED_LANE_KEYS = REQUIRED_LANE_INT_KEYS | REQUIRED_LANE_REAL_KEYS

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256SUM_LINE_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")


def is_strict_bool(v: Any) -> bool:
    """True iff v is a JSON boolean."""
    return isinstance(v, bool)


def is_strict_int(v: Any) -> bool:
    """True iff v is a JSON integer (excluding booleans)."""
    return isinstance(v, int) and not isinstance(v, bool)


def is_strict_real(v: Any) -> bool:
    """True iff v is a JSON number (int or float, excluding booleans)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def is_finite_real(v: Any) -> bool:
    """True iff v is a finite JSON number (excluding booleans)."""
    return is_strict_real(v) and math.isfinite(float(v))


def is_hex64(v: Any) -> bool:
    """True iff v is a 64-character lowercase hex SHA-256 string."""
    return isinstance(v, str) and bool(HEX64_RE.match(v))


def is_hex40(v: Any) -> bool:
    """True iff v is a 40-character lowercase hex Git SHA string."""
    return isinstance(v, str) and bool(HEX40_RE.match(v))


def sha256_bytes(data: bytes) -> str:
    """Compute lowercase 64-hex SHA-256 of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute lowercase 64-hex SHA-256 of a file."""
    return sha256_bytes(path.read_bytes())


@dataclass
class ParsedJSON:
    """Result of strict unique-key JSON parsing."""

    data: Any
    duplicate_keys: list[str] = field(default_factory=list)
    occurrences_by_dict_id: dict[int, dict[str, list[Any]]] = field(default_factory=dict)

    @property
    def has_duplicates(self) -> bool:
        return bool(self.duplicate_keys)

    def all_values(self, mapping: dict[str, Any], key: str) -> list[Any]:
        """Return every occurrence of ``key`` in ``mapping`` (length > 1 if duplicated)."""
        occ = self.occurrences_by_dict_id.get(id(mapping))
        if occ is not None and key in occ:
            return occ[key]
        if key in mapping:
            return [mapping[key]]
        return []

    def iter_all_items(self, mapping: dict[str, Any]) -> list[tuple[str, Any]]:
        """Iterate every (key, value) pair including repeated occurrences."""
        occ = self.occurrences_by_dict_id.get(id(mapping))
        if occ is None:
            return list(mapping.items())
        items: list[tuple[str, Any]] = []
        for k, vals in occ.items():
            for v in vals:
                items.append((k, v))
        return items


def strict_loads_json(text: str) -> ParsedJSON:
    """Parse JSON while recording every duplicate key at any nesting level.

    Allows NaN and Infinity as TABLE.md §1 requires.
    """
    duplicates: list[str] = []
    occurrences_by_id: dict[int, dict[str, list[Any]]] = {}

    def pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        seen: dict[str, list[Any]] = {}
        has_dup = False
        for k, v in pairs:
            if k in seen:
                duplicates.append(k)
                seen[k].append(v)
                has_dup = True
            else:
                seen[k] = [v]
            obj[k] = v
        if has_dup:
            occurrences_by_id[id(obj)] = seen
        return obj

    data = json.loads(text, object_pairs_hook=pairs_hook)
    return ParsedJSON(
        data=data,
        duplicate_keys=duplicates,
        occurrences_by_dict_id=occurrences_by_id,
    )


def strict_load_json(path: Path) -> ParsedJSON:
    """Load and parse a UTF-8 JSON file with duplicate-key detection."""
    return strict_loads_json(path.read_text(encoding="utf-8"))


def parse_sha256sums(path: Path) -> tuple[dict[str, str], list[str]]:
    """Parse a SHA256SUMS file (`<64hex>  <name>`). Returns (name->hash, errors)."""
    if not path.is_file():
        return {}, [f"Missing SHA256SUMS at {path}"]
    mapping: dict[str, str] = {}
    errors: list[str] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        m = SHA256SUM_LINE_RE.match(raw)
        if not m:
            errors.append(f"{path}:{lineno}: malformed SHA256SUMS line")
            continue
        digest, name = m.group(1), m.group(2)
        if name in mapping:
            errors.append(f"{path}:{lineno}: duplicate entry for {name!r}")
        mapping[name] = digest
    return mapping, errors


def load_format_sample_hashes(paths: list[Path]) -> set[str]:
    """Read every 64-hex hash from FORMAT-SAMPLE-SHA256SUMS notes (TABLE.md §7)."""
    hashes: set[str] = set()
    for p in paths:
        if not p.is_file():
            continue
        for raw in p.read_text(encoding="utf-8").splitlines():
            m = SHA256SUM_LINE_RE.match(raw)
            if m:
                hashes.add(m.group(1))
    return hashes


@dataclass
class StringsNoteResult:
    """Parsed & validated registered_strings.json."""

    valid: bool
    data: dict[str, Any] | None
    errors: list[str] = field(default_factory=list)
    ledgers: dict[str, str] = field(default_factory=lambda: dict(FLOOR_LEDGERS))
    roles: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_ROLES))
    revision: str | None = None
    x2_id: str | None = None
    constants_note: str | None = None
    constants_sha256: str | None = None


def load_and_validate_strings_note(path: Path | None) -> StringsNoteResult:
    """Validate registered_strings.json per TABLE.md §6 and CRITERIA.md §4."""
    if path is None or not path.is_file():
        return StringsNoteResult(valid=False, data=None, errors=[f"Strings note missing: {path}"])
    try:
        parsed = strict_load_json(path)
    except (OSError, json.JSONDecodeError) as exc:
        return StringsNoteResult(
            valid=False, data=None, errors=[f"Strings note failed to parse: {exc}"]
        )

    errors: list[str] = []
    if parsed.has_duplicates:
        errors.append(f"Strings note has duplicate keys: {parsed.duplicate_keys}")

    data = parsed.data
    if not isinstance(data, dict):
        return StringsNoteResult(
            valid=False, data=None, errors=[*errors, "Strings note root is not an object"]
        )

    missing_top = REQUIRED_STRINGS_TOP_KEYS - set(data.keys())
    if missing_top:
        errors.append(f"Strings note missing top-level keys: {sorted(missing_top)}")

    if data.get("kind") != REGISTERED_STRINGS_KIND_V2:
        errors.append(f"Strings note kind {data.get('kind')!r} != {REGISTERED_STRINGS_KIND_V2!r}")

    rev = data.get("revision")
    if not is_hex40(rev):
        errors.append(f"Strings note revision invalid: {rev!r}")

    ids = data.get("ids")
    x2_id: str | None = None
    if not isinstance(ids, dict):
        errors.append("Strings note ids must be an object")
    else:
        missing_ids = REQUIRED_STRINGS_IDS_KEYS - set(ids.keys())
        if missing_ids:
            errors.append(f"Strings note ids missing keys: {sorted(missing_ids)}")
        for k in REQUIRED_STRINGS_IDS_KEYS:
            if k in ids and not isinstance(ids[k], str):
                errors.append(f"Strings note ids.{k} must be a string")
        if isinstance(ids.get("x2"), str):
            x2_id = ids["x2"]

    runs = data.get("runs")
    if not isinstance(runs, dict):
        errors.append("Strings note runs must be an object")
    else:
        for rname, rids in runs.items():
            if not isinstance(rids, dict) or set(rids.keys()) != REQUIRED_IDS_KEYS:
                errors.append(f"Strings note runs[{rname!r}] has invalid ids layout")
            else:
                if not isinstance(rids["model"], str) or not isinstance(rids["solver"], str):
                    errors.append(f"Strings note runs[{rname!r}] model/solver must be str")
                for lk in ("kinds", "laws", "operators"):
                    val = rids[lk]
                    if not isinstance(val, list) or not all(isinstance(s, str) for s in val):
                        errors.append(f"Strings note runs[{rname!r}].{lk} must be list[str]")

    ledgers_out = dict(FLOOR_LEDGERS)
    ledgers = data.get("ledgers")
    if not isinstance(ledgers, dict):
        errors.append("Strings note ledgers must be an object")
    else:
        for lname, lunit in FLOOR_LEDGERS.items():
            if lname not in ledgers:
                errors.append(f"Strings note ledgers missing required floor ledger {lname!r}")
            elif ledgers[lname] != lunit:
                errors.append(
                    f"Strings note ledgers[{lname!r}] unit {ledgers[lname]!r} != {lunit!r}"
                )
        for lname, lunit in ledgers.items():
            if isinstance(lname, str) and isinstance(lunit, str):
                ledgers_out[lname] = lunit
            else:
                errors.append(f"Strings note ledger entry {lname!r}: {lunit!r} must be str")

    roles_out = dict(DEFAULT_ROLES)
    roles = data.get("roles")
    if not isinstance(roles, dict):
        errors.append("Strings note roles must be an object")
    else:
        for rk in DEFAULT_ROLES:
            if rk not in roles or not isinstance(roles[rk], str):
                errors.append(f"Strings note roles missing or invalid key {rk!r}")
            elif isinstance(ledgers, dict) and roles[rk] not in ledgers:
                errors.append(f"Strings note roles[{rk!r}]={roles[rk]!r} not in ledgers")
            else:
                roles_out[rk] = roles[rk]

    cnote = data.get("constants_note")
    csha = data.get("constants_sha256")
    if not isinstance(cnote, str) or not cnote:
        errors.append(f"Strings note constants_note invalid: {cnote!r}")
    if not is_hex64(csha):
        errors.append(f"Strings note constants_sha256 invalid: {csha!r}")

    return StringsNoteResult(
        valid=not errors,
        data=data,
        errors=errors,
        ledgers=ledgers_out,
        roles=roles_out,
        revision=rev if isinstance(rev, str) else None,
        x2_id=x2_id,
        constants_note=cnote if isinstance(cnote, str) else None,
        constants_sha256=csha if isinstance(csha, str) else None,
    )


@dataclass
class ConstantsNoteResult:
    """Parsed & validated ENGINE-CONSTANTS-<date>.json."""

    valid: bool
    constants: EngineConstants
    sha256: str | None = None
    data: dict[str, Any] | None = None
    errors: list[str] = field(default_factory=list)


def load_and_validate_constants_note(
    path: Path | None,
    expected_sha256: str | None = None,
) -> ConstantsNoteResult:
    """Validate ENGINE-CONSTANTS-<date>.json per CRITERIA.md §1, §4, §6, v1 §11.

    On any refusal, falls back to CEILING_CONSTANTS so every entry can still be judged.
    """
    if path is None or not path.is_file():
        return ConstantsNoteResult(
            valid=False,
            constants=CEILING_CONSTANTS,
            errors=[f"Engine constants note missing: {path}"],
        )

    actual_sha = sha256_file(path)
    errors: list[str] = []
    if expected_sha256 is not None and actual_sha != expected_sha256:
        errors.append(f"Engine constants sha256 {actual_sha} != expected {expected_sha256}")

    try:
        parsed = strict_load_json(path)
    except (OSError, json.JSONDecodeError) as exc:
        return ConstantsNoteResult(
            valid=False,
            constants=CEILING_CONSTANTS,
            sha256=actual_sha,
            errors=[*errors, f"Engine constants note failed to parse: {exc}"],
        )

    if parsed.has_duplicates:
        errors.append(f"Engine constants note has duplicate keys: {parsed.duplicate_keys}")

    data = parsed.data
    if not isinstance(data, dict):
        return ConstantsNoteResult(
            valid=False,
            constants=CEILING_CONSTANTS,
            sha256=actual_sha,
            errors=[*errors, "Engine constants note root must be an object"],
        )

    keys = set(data.keys())
    if keys != REQUIRED_CONSTANTS_KEYS:
        missing = sorted(REQUIRED_CONSTANTS_KEYS - keys)
        extra = sorted(keys - REQUIRED_CONSTANTS_KEYS)
        errors.append(f"Engine constants note keys mismatch: missing={missing}, extra={extra}")

    if data.get("kind") != ENGINE_CONSTANTS_KIND:
        errors.append(f"Engine constants kind {data.get('kind')!r} != {ENGINE_CONSTANTS_KIND!r}")

    if not is_hex40(data.get("build_revision")):
        errors.append(f"Engine constants build_revision invalid: {data.get('build_revision')!r}")

    l_br = data.get("bracket_halvings")
    if not is_strict_int(l_br) or l_br < CEILING_L_BR:
        errors.append(f"bracket_halvings={l_br!r} must be integer >= {CEILING_L_BR}")

    c_vals: dict[str, Decimal] = {}
    for k, ceiling in (
        ("c_forward", CEILING_C_PLUS),
        ("c_reverse", CEILING_C_MINUS),
        ("c_net", CEILING_C_NET),
    ):
        v = data.get(k)
        if not is_finite_real(v):
            errors.append(f"{k}={v!r} must be finite real")
        else:
            dv = Decimal(str(v))
            if dv < 0 or dv > ceiling:
                errors.append(f"{k}={v!r} outside [0, {ceiling}]")
            c_vals[k] = dv

    a_max = data.get("argument_bound")
    if not is_finite_real(a_max):
        errors.append(f"argument_bound={a_max!r} must be finite real")
    else:
        da = Decimal(str(a_max))
        if da <= 0 or da > CEILING_A_MAX:
            errors.append(f"argument_bound={a_max!r} outside (0, {CEILING_A_MAX}]")
        c_vals["argument_bound"] = da

    if errors:
        return ConstantsNoteResult(
            valid=False,
            constants=CEILING_CONSTANTS,
            sha256=actual_sha,
            data=data,
            errors=errors,
        )

    return ConstantsNoteResult(
        valid=True,
        constants=EngineConstants(
            bracket_halvings=int(l_br),
            c_forward=c_vals["c_forward"],
            c_reverse=c_vals["c_reverse"],
            c_net=c_vals["c_net"],
            argument_bound=c_vals["argument_bound"],
        ),
        sha256=actual_sha,
        data=data,
        errors=[],
    )


def _compare_real(
    actual: Any, expected: float | int, *, abs_tol: float | None = None
) -> tuple[bool, bool]:
    """Compare a real-valued echo field.

    Returns ``(ok, type_only_fault)``.
    """
    exp_f = float(expected)
    if is_strict_bool(actual):
        # TABLE.md §4 & T13: boolean with equal numeric value is type-only provenance fault.
        act_f = float(int(actual))
        if abs_tol is not None:
            same = abs(act_f - exp_f) <= abs_tol
        elif exp_f == 0.0:
            same = act_f == 0.0
        else:
            same = abs(act_f - exp_f) <= 1e-12 * abs(exp_f)
        return (False, True) if same else (False, False)

    if not is_finite_real(actual):
        return False, False
    act_f = float(actual)
    if abs_tol is not None:
        return (abs(act_f - exp_f) <= abs_tol), False
    if exp_f == 0.0:
        return (act_f == 0.0), False
    return (abs(act_f - exp_f) <= 1e-12 * abs(exp_f)), False


def _compare_int_typed(actual: Any, expected: int) -> tuple[bool, bool]:
    """Compare an integer-typed echo field (TABLE.md §4).

    Returns ``(ok, type_only_fault)``.
    """
    if is_strict_int(actual):
        return (actual == expected), False
    if is_strict_bool(actual):
        return (False, True) if int(actual) == expected else (False, False)
    if isinstance(actual, float) and math.isfinite(actual) and actual == float(expected):
        return False, True
    return False, False


def _compare_bool_typed(actual: Any, expected: bool) -> tuple[bool, bool]:
    """Compare a boolean-typed echo field (TABLE.md §4).

    Returns ``(ok, type_only_fault)``.
    """
    if is_strict_bool(actual):
        return (actual is expected), False
    if is_strict_int(actual) and actual in (0, 1) and bool(actual) is expected:
        return False, True
    if (
        isinstance(actual, float)
        and math.isfinite(actual)
        and actual in (0.0, 1.0)
        and bool(int(actual)) is expected
    ):
        return False, True
    return False, False


def expected_echo_block(world_block: dict[str, Any], step_s: float | None) -> dict[str, Any]:
    """Build the expected echo dictionary from a worlds.json world block (TABLE.md §4)."""
    echo = {
        k: v for k, v in world_block.items() if k not in ("outputs_s", "compare_s", "execution")
    }
    echo["step_s"] = step_s
    return echo


def check_echo(
    actual_inputs: Any,
    world_block: dict[str, Any],
    plant_id: str | None,
    expected_step_s: float | None,
) -> tuple[list[str], list[str]]:
    """Compare run entry's ``inputs`` echo against ``world_block`` per TABLE.md §4.

    Returns ``(departing_echo_faults, type_only_provenance_faults)``.
    Note: ``step_s`` value/type departure is classified as a provenance fault per
    CRITERIA.md §4 ("The echo's step_s follows the entry's step_s (the next row)").
    """
    departing: list[str] = []
    type_only: list[str] = []

    if not isinstance(actual_inputs, dict):
        return ["inputs echo is not an object"], []

    expected = expected_echo_block(world_block, expected_step_s)

    def walk(act: Any, exp: Any, path: str) -> None:
        # Special key: step_s at top level follows entry step_s (provenance fault if wrong).
        if path == "step_s":
            if exp is None:
                if act is not None:
                    type_only.append(f"inputs.step_s={act!r} != null")
            else:
                if not is_finite_real(act) or not float_bits_equal(float(act), float(exp)):
                    type_only.append(f"inputs.step_s={act!r} != {exp!r}")
            return

        # Plant-allowed echo overrides (TABLE.md §4):
        if plant_id == "P3" and path == "population.slip":
            if not isinstance(act, dict) or set(act.keys()) != {"capacity_fmol_s"}:
                departing.append(f"P3 inputs.population.slip={act!r} invalid")
                return
            exp_slip = float(world_block["population"]["capacity_fmol_s"]) / 20.0
            ok, tonly = _compare_real(act["capacity_fmol_s"], exp_slip)
            if not ok:
                if tonly:
                    type_only.append("inputs.population.slip.capacity_fmol_s type mismatch")
                else:
                    departing.append(
                        f"P3 inputs.population.slip.capacity_fmol_s="
                        f"{act['capacity_fmol_s']!r} != {exp_slip!r}"
                    )
            return

        if plant_id == "P6" and path == "rotor.drag":
            if not isinstance(act, dict) or set(act.keys()) != {"value", "per"}:
                departing.append(f"P6 inputs.rotor.drag={act!r} invalid")
                return
            if act["per"] not in ("Hz", "rad_per_s"):
                departing.append(f"P6 inputs.rotor.drag.per={act['per']!r} invalid")
            ok, tonly = _compare_real(act["value"], exp["value"])
            if not ok:
                if tonly:
                    type_only.append("inputs.rotor.drag.value type mismatch")
                else:
                    departing.append(
                        f"P6 inputs.rotor.drag.value={act['value']!r} != declared {exp['value']!r}"
                    )
            return

        if exp is None:
            if act is not None:
                departing.append(f"inputs.{path}={act!r} != null")
            return

        if isinstance(exp, dict):
            if not isinstance(act, dict):
                departing.append(f"inputs.{path} expected object, got {type(act).__name__}")
                return
            act_keys = set(act.keys())
            exp_keys = set(exp.keys())
            if act_keys != exp_keys:
                missing = sorted(exp_keys - act_keys)
                extra = sorted(act_keys - exp_keys)
                departing.append(f"inputs.{path} keys mismatch: missing={missing}, extra={extra}")
                return
            for k in sorted(exp_keys):
                child_path = f"{path}.{k}" if path else k
                walk(act[k], exp[k], child_path)
            return

        if isinstance(exp, list):
            if not isinstance(act, list):
                departing.append(f"inputs.{path} expected list, got {type(act).__name__}")
                return
            if len(act) != len(exp):
                departing.append(f"inputs.{path} list length {len(act)} != {len(exp)}")
                return
            for i, (ae, ee) in enumerate(zip(act, exp, strict=True)):
                walk(ae, ee, f"{path}[{i}]")
            return

        if isinstance(exp, bool):
            ok, tonly = _compare_bool_typed(act, exp)
            if not ok:
                if tonly:
                    type_only.append(f"inputs.{path} type-only mismatch: {act!r} vs {exp!r}")
                else:
                    departing.append(f"inputs.{path}={act!r} != {exp!r}")
            return

        if isinstance(exp, str):
            if not isinstance(act, str) or act != exp:
                departing.append(f"inputs.{path}={act!r} != {exp!r}")
            return

        # Integer-typed keys (TABLE.md §4):
        int_typed_paths = {
            "rotor.count",
            "population.steps_per_turn",
            "register.lanes",
            "register.states",
        }
        is_lock_val = bool(re.match(r"^lock\[\d+\]\[1\]$", path))
        if path in int_typed_paths or is_lock_val:
            ok, tonly = _compare_int_typed(act, int(exp))
            if not ok:
                if tonly:
                    type_only.append(f"inputs.{path} type-only mismatch: {act!r} vs {exp!r}")
                else:
                    departing.append(f"inputs.{path}={act!r} != {exp!r}")
            return

        # Real-valued keys (including ion.valence, membrane.start_voltage_mV, schedules):
        abs_tol = 1e-6 if path == "membrane.start_voltage_mV" else None
        ok, tonly = _compare_real(act, exp, abs_tol=abs_tol)
        if not ok:
            if tonly:
                type_only.append(f"inputs.{path} type-only mismatch: {act!r} vs {exp!r}")
            else:
                departing.append(f"inputs.{path}={act!r} != {exp!r}")

    walk(actual_inputs, expected, "")
    return departing, type_only


def _validate_structure_inputs_echo(inp: Any, prefix: str, faults: list[str]) -> None:
    """Structure-only validator for ``entry.inputs`` (no numeric value assertions)."""
    if not isinstance(inp, dict):
        faults.append(f"{prefix}.inputs must be an object")
        return

    if "register" in inp:
        expected_top = {"end_s", "temperature_K", "step_s", "register"}
        if set(inp.keys()) != expected_top:
            faults.append(f"{prefix}.inputs register keys mismatch: {sorted(inp.keys())}")
            return
        if not is_finite_real(inp["end_s"]) or not is_finite_real(inp["temperature_K"]):
            faults.append(f"{prefix}.inputs end_s/temperature_K must be real")
        if inp["step_s"] is not None:
            faults.append(f"{prefix}.inputs.step_s must be null for register")
        reg = inp["register"]
        req_reg = {
            "drive_kBT",
            "drive_share",
            "lanes",
            "load_kBT",
            "load_share",
            "rate_per_s",
            "states",
        }
        if not isinstance(reg, dict) or set(reg.keys()) != req_reg:
            faults.append(f"{prefix}.inputs.register keys mismatch")
            return
        for k in ("lanes", "states"):
            if not is_strict_int(reg[k]):
                faults.append(f"{prefix}.inputs.register.{k} must be integer")
        for k in ("drive_kBT", "drive_share", "load_kBT", "load_share", "rate_per_s"):
            if not is_finite_real(reg[k]):
                faults.append(f"{prefix}.inputs.register.{k} must be real")
        return

    expected_rotor_top = {
        "end_s",
        "ion",
        "lock",
        "membrane",
        "population",
        "rotor",
        "step_s",
        "temperature_K",
        "torque_pN_nm",
    }
    if set(inp.keys()) != expected_rotor_top:
        faults.append(f"{prefix}.inputs keys mismatch: got {sorted(inp.keys())}")
        return

    if not is_finite_real(inp["end_s"]) or not is_finite_real(inp["temperature_K"]):
        faults.append(f"{prefix}.inputs end_s/temperature_K must be real")
    if inp["step_s"] is not None and not is_finite_real(inp["step_s"]):
        faults.append(f"{prefix}.inputs.step_s must be real or null")

    # rotor
    rot = inp["rotor"]
    if not isinstance(rot, dict) or set(rot.keys()) != {"count", "drag", "turned"}:
        faults.append(f"{prefix}.inputs.rotor layout invalid")
    else:
        if not is_strict_int(rot["count"]):
            faults.append(f"{prefix}.inputs.rotor.count must be integer")
        if not is_strict_bool(rot["turned"]):
            faults.append(f"{prefix}.inputs.rotor.turned must be boolean")
        drag = rot["drag"]
        if (
            not isinstance(drag, dict)
            or set(drag.keys()) != {"per", "value"}
            or not isinstance(drag["per"], str)
            or not is_finite_real(drag["value"])
        ):
            faults.append(f"{prefix}.inputs.rotor.drag layout invalid")

    # lock schedule
    lock = inp["lock"]
    if not isinstance(lock, list):
        faults.append(f"{prefix}.inputs.lock must be a list")
    else:
        for i, item in enumerate(lock):
            if (
                not isinstance(item, list)
                or len(item) != 2
                or not is_finite_real(item[0])
                or not is_strict_int(item[1])
            ):
                faults.append(f"{prefix}.inputs.lock[{i}] must be [real, int]")

    # torque schedule
    tq = inp["torque_pN_nm"]
    if not isinstance(tq, list):
        faults.append(f"{prefix}.inputs.torque_pN_nm must be a list")
    else:
        for i, item in enumerate(tq):
            if (
                not isinstance(item, list)
                or len(item) != 2
                or not is_finite_real(item[0])
                or not is_finite_real(item[1])
            ):
                faults.append(f"{prefix}.inputs.torque_pN_nm[{i}] must be [real, real]")

    # ion
    ion = inp["ion"]
    if ion is not None:
        if not isinstance(ion, dict) or set(ion.keys()) != {
            "held",
            "start_mM",
            "valence",
            "volumes_pL",
        }:
            faults.append(f"{prefix}.inputs.ion layout invalid")
        else:
            if not is_strict_bool(ion["held"]):
                faults.append(f"{prefix}.inputs.ion.held must be boolean")
            if not is_finite_real(ion["valence"]):
                faults.append(f"{prefix}.inputs.ion.valence must be real")
            sm = ion["start_mM"]
            if (
                not isinstance(sm, dict)
                or set(sm.keys()) != {"P", "N"}
                or not is_finite_real(sm["P"])
                or not is_finite_real(sm["N"])
            ):
                faults.append(f"{prefix}.inputs.ion.start_mM invalid")
            vp = ion["volumes_pL"]
            if vp is not None and (
                not isinstance(vp, dict)
                or set(vp.keys()) != {"P", "N"}
                or not is_finite_real(vp["P"])
                or not is_finite_real(vp["N"])
            ):
                faults.append(f"{prefix}.inputs.ion.volumes_pL invalid")

    # membrane
    mem = inp["membrane"]
    if mem is not None:
        if (
            not isinstance(mem, dict)
            or set(mem.keys()) != {"capacitance_pF", "start_voltage_mV"}
            or not is_finite_real(mem["capacitance_pF"])
            or not is_finite_real(mem["start_voltage_mV"])
        ):
            faults.append(f"{prefix}.inputs.membrane invalid")

    # population
    pop = inp["population"]
    if pop is not None:
        if not isinstance(pop, dict) or set(pop.keys()) != {
            "capacity_fmol_s",
            "load_share",
            "slip",
            "steps_per_turn",
            "voltage_share",
        }:
            faults.append(f"{prefix}.inputs.population layout invalid")
        else:
            if not is_strict_int(pop["steps_per_turn"]):
                faults.append(f"{prefix}.inputs.population.steps_per_turn must be integer")
            for k in ("capacity_fmol_s", "load_share", "voltage_share"):
                if not is_finite_real(pop[k]):
                    faults.append(f"{prefix}.inputs.population.{k} must be real")
            slip = pop["slip"]
            if slip is not None and (
                not isinstance(slip, dict)
                or set(slip.keys()) != {"capacity_fmol_s"}
                or not is_finite_real(slip["capacity_fmol_s"])
            ):
                faults.append(f"{prefix}.inputs.population.slip invalid")


def check_format_sample_dir(
    sample_dir: Path,
    constants_path: Path | None = None,
) -> dict[str, Any]:
    """Structure-only parser for ``format_sample/`` (TABLE.md §7, CRITERIA.md §4).

    Never reads or depends on any numeric value, list length, or ordering.
    Verifies all 6 version-2 tables (``table/table_arm3..6.json`` and
    ``table-retry/table_arm4,6.json``), ``units.gap == "1"``, ``SHA256SUMS``,
    every ``record`` + ``record_sha256``, and coverage of all 5 ``(status, refusal.kind)`` pairs.
    """
    faults: list[str] = []
    tables_checked: list[str] = []
    status_kind_pairs: set[tuple[str, str | None]] = set()
    features: dict[str, bool] = {
        "turned_rotor_with_gap": False,
        "free_rotor": False,
        "arm4_finite_pools": False,
        "restart": False,
        "host_patch": False,
        "register_lanes": False,
        "retry_arm4": False,
        "retry_arm6": False,
    }
    run_count = 0

    expected_folders: list[tuple[str, list[str]]] = [
        ("table", ["table_arm3.json", "table_arm4.json", "table_arm5.json", "table_arm6.json"]),
        ("table-retry", ["table_arm4.json", "table_arm6.json"]),
    ]

    for rel_dir, table_names in expected_folders:
        folder = sample_dir / rel_dir
        if not folder.is_dir():
            faults.append(f"Missing folder: {rel_dir}")
            continue
        sums, sum_errs = parse_sha256sums(folder / "SHA256SUMS")
        faults.extend(sum_errs)

        for tname in table_names:
            tpath = folder / tname
            rel_t = f"{rel_dir}/{tname}"
            if not tpath.is_file():
                faults.append(f"Missing table: {rel_t}")
                continue
            actual_sha = sha256_file(tpath)
            if tname not in sums:
                faults.append(f"{rel_t}: absent from {rel_dir}/SHA256SUMS")
            elif sums[tname] != actual_sha:
                faults.append(f"{rel_t}: SHA256SUMS mismatch ({actual_sha} != {sums[tname]})")

            try:
                parsed = strict_load_json(tpath)
            except (OSError, json.JSONDecodeError) as exc:
                faults.append(f"{rel_t}: JSON parse failed: {exc}")
                continue

            if parsed.has_duplicates:
                faults.append(f"{rel_t}: duplicate JSON keys: {parsed.duplicate_keys}")

            tbl = parsed.data
            if not isinstance(tbl, dict):
                faults.append(f"{rel_t}: top-level must be an object")
                continue

            missing_top = REQUIRED_TABLE_KEYS - set(tbl.keys())
            if missing_top:
                faults.append(f"{rel_t}: missing top-level keys {sorted(missing_top)}")
                continue

            if tbl["kind"] != TABLE_KIND_V2:
                faults.append(f"{rel_t}: kind={tbl['kind']!r} != {TABLE_KIND_V2!r}")
            if not is_strict_int(tbl["arm"]):
                faults.append(f"{rel_t}: arm must be strict int")
            if not isinstance(tbl["missing"], list) or not all(
                isinstance(x, str) for x in tbl["missing"]
            ):
                faults.append(f"{rel_t}: missing must be list[str]")
            if tbl["units"] != EXPECTED_UNITS_V2:
                faults.append(
                    f"{rel_t}: units mismatch: got {tbl['units']!r}, expected {EXPECTED_UNITS_V2!r}"
                )

            runs = tbl["runs"]
            if not isinstance(runs, dict) or not runs:
                faults.append(f"{rel_t}: runs must be a non-empty object")
                continue

            tables_checked.append(rel_t)
            if rel_dir == "table-retry" and tname == "table_arm4.json":
                features["retry_arm4"] = True
            if rel_dir == "table-retry" and tname == "table_arm6.json":
                features["retry_arm6"] = True

            for rname, entry in runs.items():
                run_count += 1
                pfx = f"{rel_t}::runs[{rname!r}]"
                if not isinstance(entry, dict):
                    faults.append(f"{pfx}: entry must be an object")
                    continue
                missing_keys = REQUIRED_RUN_ENTRY_KEYS - set(entry.keys())
                if missing_keys:
                    faults.append(f"{pfx}: missing required keys {sorted(missing_keys)}")
                    continue

                status = entry["status"]
                if status not in ("completed", "refused"):
                    faults.append(f"{pfx}: invalid status {status!r}")
                if not isinstance(entry["world"], str):
                    faults.append(f"{pfx}: world must be str")
                if entry["variant"] is not None and not isinstance(entry["variant"], str):
                    faults.append(f"{pfx}: variant must be str or null")
                if entry["plant"] is not None and not isinstance(entry["plant"], str):
                    faults.append(f"{pfx}: plant must be str or null")

                # ids
                ids = entry["ids"]
                if not isinstance(ids, dict) or set(ids.keys()) != REQUIRED_IDS_KEYS:
                    faults.append(f"{pfx}: ids keys invalid")
                else:
                    if not isinstance(ids["model"], str) or not isinstance(ids["solver"], str):
                        faults.append(f"{pfx}: ids.model/solver must be str")
                    for lk in ("kinds", "laws", "operators"):
                        if not isinstance(ids[lk], list) or not all(
                            isinstance(x, str) for x in ids[lk]
                        ):
                            faults.append(f"{pfx}: ids.{lk} must be list[str]")

                # step_s, steps, seed
                if entry["step_s"] is not None and not is_finite_real(entry["step_s"]):
                    faults.append(f"{pfx}: step_s must be real or null")
                if entry["steps"] is not None and not is_strict_int(entry["steps"]):
                    faults.append(f"{pfx}: steps must be int or null")
                if entry["seed"] is not None and not is_strict_int(entry["seed"]):
                    faults.append(f"{pfx}: seed must be int or null")

                # execution
                ex = entry["execution"]
                if not isinstance(ex, dict) or set(ex.keys()) != REQUIRED_EXECUTION_KEYS:
                    faults.append(f"{pfx}: execution keys invalid")
                else:
                    mtol = ex["material_tolerance_fmol"]
                    if mtol is not None and not is_finite_real(mtol):
                        faults.append(f"{pfx}: execution.material_tolerance_fmol invalid")
                    ec = ex["energy_check"]
                    if ec is not None:
                        if not isinstance(ec, dict) or set(ec.keys()) != REQUIRED_ENERGY_CHECK_KEYS:
                            faults.append(f"{pfx}: execution.energy_check keys invalid")
                        else:
                            if not isinstance(ec["id"], str):
                                faults.append(f"{pfx}: execution.energy_check.id must be str")
                            if not is_finite_real(ec["cap"]):
                                faults.append(f"{pfx}: execution.energy_check.cap must be real")
                            if not isinstance(ec["other"], dict) or ec["other"] != {}:
                                faults.append(f"{pfx}: execution.energy_check.other must be {{}}")

                # t, series, lanes
                t_arr = entry["t"]
                if not isinstance(t_arr, list) or not all(is_strict_real(x) for x in t_arr):
                    faults.append(f"{pfx}: t must be list of numbers")
                series = entry["series"]
                if not isinstance(series, dict):
                    faults.append(f"{pfx}: series must be object")
                else:
                    for sname, svals in series.items():
                        if not isinstance(svals, list) or not all(is_strict_real(x) for x in svals):
                            faults.append(f"{pfx}: series.{sname} must be list of numbers")
                        elif isinstance(t_arr, list) and len(svals) != len(t_arr):
                            faults.append(
                                f"{pfx}: series.{sname} len {len(svals)} != len(t) {len(t_arr)}"
                            )

                lanes = entry["lanes"]
                if not isinstance(lanes, dict):
                    faults.append(f"{pfx}: lanes must be object")
                elif lanes:
                    features["register_lanes"] = True
                    missing_lk = REQUIRED_LANE_KEYS - set(lanes.keys())
                    if missing_lk:
                        faults.append(f"{pfx}: lanes missing keys {sorted(missing_lk)}")
                    lengths: set[int] = set()
                    for lk, lvals in lanes.items():
                        if not isinstance(lvals, list):
                            faults.append(f"{pfx}: lanes.{lk} must be list")
                            continue
                        lengths.add(len(lvals))
                        if lk in REQUIRED_LANE_INT_KEYS:
                            if not all(is_strict_int(x) for x in lvals):
                                faults.append(f"{pfx}: lanes.{lk} elements must be int")
                        elif lk in REQUIRED_LANE_REAL_KEYS:
                            if not all(is_strict_real(x) for x in lvals):
                                faults.append(f"{pfx}: lanes.{lk} elements must be real")
                    if len(lengths) > 1:
                        faults.append(f"{pfx}: lanes arrays have mismatched lengths {lengths}")

                # Check required series for completed rotor runs + feature flags
                inp = entry["inputs"]
                _validate_structure_inputs_echo(inp, pfx, faults)
                if status == "completed" and isinstance(inp, dict) and "rotor" in inp:
                    turned = bool(inp["rotor"].get("turned"))
                    if turned:
                        req_s = {
                            "theta",
                            "omega",
                            "drag_heat",
                            "external_work",
                            "population_work",
                            "kinetic_heat",
                            "forward",
                            "reverse",
                            "cycle_one_way_gap_relative",
                        }
                        if isinstance(inp.get("ion"), dict) and inp["ion"].get("held") is False:
                            req_s |= {"n_P", "n_N", "V_PN"}
                            features["arm4_finite_pools"] = True
                        if isinstance(series, dict):
                            miss_s = req_s - set(series.keys())
                            if miss_s:
                                faults.append(
                                    f"{pfx}: completed turned run missing series {sorted(miss_s)}"
                                )
                            else:
                                features["turned_rotor_with_gap"] = True
                    else:
                        features["free_rotor"] = True
                        req_s = {"theta", "omega", "drag_heat", "external_work"}
                        if isinstance(series, dict):
                            miss_s = req_s - set(series.keys())
                            if miss_s:
                                faults.append(
                                    f"{pfx}: completed free run missing series {sorted(miss_s)}"
                                )

                # definition
                if not isinstance(entry["definition"], dict):
                    faults.append(f"{pfx}: definition must be object")

                # checks
                checks = entry["checks"]
                if not isinstance(checks, dict):
                    faults.append(f"{pfx}: checks must be object")
                else:
                    for ck, cv in checks.items():
                        if (
                            not isinstance(cv, dict)
                            or set(cv.keys()) != {"residual", "tolerance"}
                            or not is_strict_real(cv["residual"])
                            or not is_strict_real(cv["tolerance"])
                        ):
                            faults.append(f"{pfx}: checks.{ck} must be {{residual, tolerance}}")

                # restart
                rst = entry["restart"]
                if rst is not None:
                    features["restart"] = True
                    if (
                        not isinstance(rst, dict)
                        or set(rst.keys()) != REQUIRED_RESTART_KEYS
                        or not is_finite_real(rst["time_s"])
                        or not is_strict_int(rst["step_index"])
                        or not isinstance(rst["through"], str)
                        or not rst["through"]
                    ):
                        faults.append(f"{pfx}: restart object invalid")

                # host_patch
                hp = entry["host_patch"]
                if hp is not None:
                    features["host_patch"] = True
                    if (
                        not isinstance(hp, dict)
                        or set(hp.keys()) != REQUIRED_HOST_PATCH_KEYS
                        or not isinstance(hp["id"], str)
                        or not isinstance(hp["change"], str)
                        or not is_hex64(hp["sha256"])
                    ):
                        faults.append(f"{pfx}: host_patch object invalid")

                # refusal & status pairing
                ref = entry["refusal"]
                if status == "completed":
                    if ref is not None:
                        faults.append(f"{pfx}: completed run must have refusal=null")
                    status_kind_pairs.add(("completed", None))
                elif status == "refused":
                    if not isinstance(ref, dict) or set(ref.keys()) != REQUIRED_REFUSAL_KEYS:
                        faults.append(f"{pfx}: refused run refusal object invalid")
                    else:
                        rkind = ref["kind"]
                        if rkind not in VALID_REFUSAL_KINDS:
                            faults.append(f"{pfx}: invalid refusal.kind {rkind!r}")
                        if not isinstance(ref["message"], str):
                            faults.append(f"{pfx}: refusal.message must be str")
                        if rkind == "check":
                            if not is_finite_real(ref["time_s"]):
                                faults.append(f"{pfx}: check refusal must have numeric time_s")
                        else:
                            if ref["time_s"] is not None:
                                faults.append(f"{pfx}: {rkind} refusal must have time_s=null")
                        status_kind_pairs.add(
                            ("refused", rkind if isinstance(rkind, str) else None)
                        )

                # source
                src = entry["source"]
                if not isinstance(src, dict) or not REQUIRED_SOURCE_KEYS.issubset(src.keys()):
                    faults.append(f"{pfx}: source incomplete")
                else:
                    if not is_strict_bool(src["checkout_dirty"]):
                        faults.append(f"{pfx}: source.checkout_dirty must be bool")
                    if not is_strict_int(src["blas_threads"]):
                        faults.append(f"{pfx}: source.blas_threads must be int")
                    for sk in (
                        "engine_revision",
                        "snapshot",
                        "snapshot_patch_sha256",
                        "python",
                        "numpy",
                        "scipy",
                        "jax",
                        "machine",
                    ):
                        if not isinstance(src[sk], str) or not src[sk]:
                            faults.append(f"{pfx}: source.{sk} must be non-empty str")

                # record and record_sha256
                rec_rel = entry["record"]
                rec_sha = entry["record_sha256"]
                if not isinstance(rec_rel, str) or not rec_rel:
                    faults.append(f"{pfx}: record must be non-empty str")
                elif not is_hex64(rec_sha):
                    faults.append(f"{pfx}: record_sha256 must be 64 lowercase hex")
                else:
                    rec_path = folder / rec_rel
                    if not rec_path.is_file():
                        faults.append(f"{pfx}: record file missing at {rel_dir}/{rec_rel}")
                    else:
                        actual_rec_sha = sha256_file(rec_path)
                        if actual_rec_sha != rec_sha:
                            faults.append(
                                f"{pfx}: record_sha256 mismatch ({actual_rec_sha} != {rec_sha})"
                            )
                        try:
                            rec_parsed = strict_load_json(rec_path)
                            if rec_parsed.has_duplicates:
                                faults.append(
                                    f"{pfx}: record JSON has duplicate keys "
                                    f"{rec_parsed.duplicate_keys}"
                                )
                        except (OSError, json.JSONDecodeError) as exc:
                            faults.append(f"{pfx}: record JSON parse failed: {exc}")

    expected_pairs = {
        ("completed", None),
        ("refused", "check"),
        ("refused", "definition"),
        ("refused", "domain"),
        ("refused", "harness"),
    }
    missing_pairs = sorted((s, k or "None") for s, k in (expected_pairs - status_kind_pairs))
    if missing_pairs:
        faults.append(f"Format sample missing (status, refusal.kind) pairs: {missing_pairs}")

    for feat, ok in features.items():
        if not ok:
            faults.append(f"Format sample missing required coverage feature: {feat}")

    constants_summary: dict[str, Any] | None = None
    if constants_path is not None:
        cres = load_and_validate_constants_note(constants_path)
        constants_summary = {
            "path": str(constants_path),
            "valid": cres.valid,
            "sha256": cres.sha256,
            "errors": cres.errors,
        }
        if not cres.valid:
            faults.extend(f"constants: {e}" for e in cres.errors)

    return {
        "sample_dir": str(sample_dir),
        "tables_checked": tables_checked,
        "table_count": len(tables_checked),
        "run_count": run_count,
        "status_kind_pairs": sorted((s, k) for s, k in status_kind_pairs),
        "features": features,
        "constants": constants_summary,
        "fault_count": len(faults),
        "faults": faults,
    }
