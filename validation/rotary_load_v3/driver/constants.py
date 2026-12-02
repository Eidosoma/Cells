"""The rotary-load-v3 engine constants note (spec/CRITERIA.md §4 & §6, spec/LAWS.md §9.0, §9.6).

Forms and verifies `ENGINE-CONSTANTS-<yyyy-mm-dd>.json` with exact version-3 kind and the 7
required keys: `kind`, `build_revision`, `bracket_halvings`, `c_forward`, `c_reverse`, `c_net`,
and `argument_bound`.

Derived directly from post-D460 `src/cells/` (`cb1a5c4d4`):
- `bracket_halvings` = `overdamped_rotor.BISECTIONS` (52; ceiling >= 52)
- `argument_bound`   = `overdamped_rotor.ARGUMENT_BOUND` (60.0)
- `c_forward`        = `overdamped_rotor.FORWARD_BOUND` (15 * 60 + 4 + 2 = 906.0; ceiling <= 1024)
- `c_reverse`        = `overdamped_rotor.REVERSE_BOUND` (16 * 60 + 4 + 2 = 966.0; ceiling <= 1024)
- `c_net`            = `REVERSE_ROUNDINGS * ARGUMENT_BOUND + 2 * EXPONENTIAL_ULPS
                       + 2 * EXPM1_ULPS + 1`
                       (16 * 60 + 4 + 8 + 1 = 973.0; ceiling <= 1024; `EXPM1_ULPS = 4.0` per
                       `tests/unit/test_cycle_kind.py:3418`, `sign_exact_flux` in
                       `src/cells/laws/cycles/forms.py:1607-1612`)

Supports BOTH pure-Python AST source verification (`check-ast` / `check --ast`, zero `jax` import,
also confirming post-D460 X2 turned-rotor solve-share floor hooks in `energy_check.py`) and
runtime import verification (`check`).

Usage (PYTHONPATH at snapshot or checkout):
  python -B -m validation.rotary_load_v3.driver.constants write OUT_JSON --revision REV [--ast]
  python -B -m validation.rotary_load_v3.driver.constants check NOTE_JSON [--ast] [--root ROOT]
  python -B -m validation.rotary_load_v3.driver.constants check-ast NOTE_JSON [--root ROOT]
"""

import argparse
import ast
import json
import operator
import re
import sys
from pathlib import Path

KIND = "rotary-load engine constants, version 3"
KEYS = (
    "kind",
    "build_revision",
    "bracket_halvings",
    "c_forward",
    "c_reverse",
    "c_net",
    "argument_bound",
)
EXPM1_ULPS = 4.0  # M2["expm1"] in tests/unit/test_cycle_kind.py:3418.
SIGN_EXACT_FINAL_PRODUCT = 1.0  # magnitude * departure in forms.sign_exact_flux:1612.
HEX40 = re.compile(r"^[0-9a-f]{40}$")
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class NoteError(ValueError):
    """A note that is not valid unique-key JSON."""


def _unique(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise NoteError(f"the note repeats the key {key!r}")
        out[key] = value
    return out


def read(text):
    """Parse JSON refusing any repeated key at any object depth."""
    return json.loads(text, object_pairs_hook=_unique)


def _eval_ast_expr(node, env):
    """Evaluate a pure literal/arithmetic/max AST expression using already-bound names."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, str, bool)) or node.value is None:
            return node.value
        raise ValueError(f"unsupported constant {node.value!r}")
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise KeyError(node.id)
        return env[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](
            _eval_ast_expr(node.left, env), _eval_ast_expr(node.right, env)
        )
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_ast_expr(node.operand, env))
    if isinstance(node, ast.Dict):
        return {
            _eval_ast_expr(k, env): _eval_ast_expr(v, env)
            for k, v in zip(node.keys, node.values, strict=True)
        }
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("max", "min", "float", "int")
        and not node.keywords
    ):
        fn = {"max": max, "min": min, "float": float, "int": int}[node.func.id]
        return fn(*(_eval_ast_expr(a, env) for a in node.args))
    raise ValueError(f"unsupported AST expression {ast.dump(node)}")


def _module_ast_bindings(path):
    """Return `(assignments, function_names)` parsed from top-level statements of `path`."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))
    env = {}
    funcs = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            funcs.add(stmt.name)
        elif (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            name = stmt.targets[0].id
            try:
                env[name] = _eval_ast_expr(stmt.value, env)
            except (KeyError, ValueError, TypeError):
                continue
    return env, funcs


def ast_extract(repo_root=None):
    """Extract post-D460 engine constants purely via Python AST from `src/cells/` (no JAX import).

    Verifies:
    - `src/cells/laws/mechanics/overdamped_rotor.py`: `BISECTIONS`, `ARGUMENT_BOUND`,
      `FORWARD_ROUNDINGS`, `REVERSE_ROUNDINGS`, `EXPONENTIAL_ULPS`, `SCALE_ROUNDINGS`,
      `FORWARD_BOUND`, `REVERSE_BOUND`, `EVALUATION_BOUND`, `LOAD_BOUND`, `SOLVE_SAFETY`.
    - `src/cells/laws/cycles/forms.py`: `sign_exact_flux` definition present.
    - `src/cells/execution/energy_check.py`: post-D460 `ROTOR_FLOOR_FIELD`
      (`"rotor_energy_scale_pJ"`) and functions `rotor_solve_floor`, `rotor_solve_floor_at`.
    - `tests/unit/test_cycle_kind.py` (when present): `M2["expm1"] == 4.0`.
    """
    root = DEFAULT_REPO_ROOT if repo_root is None else Path(repo_root)
    rotor_path = root / "src" / "cells" / "laws" / "mechanics" / "overdamped_rotor.py"
    forms_path = root / "src" / "cells" / "laws" / "cycles" / "forms.py"
    energy_path = root / "src" / "cells" / "execution" / "energy_check.py"
    test_path = root / "tests" / "unit" / "test_cycle_kind.py"

    for required in (rotor_path, forms_path, energy_path):
        if not required.is_file():
            raise FileNotFoundError(f"missing engine source file for AST audit: {required}")

    rotor_env, _ = _module_ast_bindings(rotor_path)
    required_rotor = (
        "BISECTIONS",
        "ARGUMENT_BOUND",
        "FORWARD_ROUNDINGS",
        "REVERSE_ROUNDINGS",
        "EXPONENTIAL_ULPS",
        "SCALE_ROUNDINGS",
        "FORWARD_BOUND",
        "REVERSE_BOUND",
        "EVALUATION_BOUND",
        "LOAD_BOUND",
        "SOLVE_SAFETY",
    )
    missing_rotor = [k for k in required_rotor if k not in rotor_env]
    if missing_rotor:
        raise RuntimeError(f"overdamped_rotor.py AST missing constants: {missing_rotor}")

    _, forms_funcs = _module_ast_bindings(forms_path)
    if "sign_exact_flux" not in forms_funcs:
        raise RuntimeError("src/cells/laws/cycles/forms.py AST missing def sign_exact_flux")

    energy_env, energy_funcs = _module_ast_bindings(energy_path)
    if energy_env.get("ROTOR_FLOOR_FIELD") != "rotor_energy_scale_pJ":
        raise RuntimeError(
            "src/cells/execution/energy_check.py AST missing post-D460 "
            "ROTOR_FLOOR_FIELD = 'rotor_energy_scale_pJ'"
        )
    for fn in ("rotor_solve_floor", "rotor_solve_floor_at"):
        if fn not in energy_funcs:
            raise RuntimeError(
                f"src/cells/execution/energy_check.py AST missing post-D460 def {fn}"
            )

    expm1_ulps = EXPM1_ULPS
    if test_path.is_file():
        test_env, _ = _module_ast_bindings(test_path)
        m2 = test_env.get("M2")
        if not isinstance(m2, dict) or "expm1" not in m2 or "exp" not in m2:
            raise RuntimeError("tests/unit/test_cycle_kind.py AST missing M2 transcendental bounds")
        if float(m2["exp"]) != float(rotor_env["EXPONENTIAL_ULPS"]):
            raise RuntimeError(
                f"M2['exp']={m2['exp']!r} != overdamped_rotor.EXPONENTIAL_ULPS="
                f"{rotor_env['EXPONENTIAL_ULPS']!r}"
            )
        expm1_ulps = float(m2["expm1"])
        if expm1_ulps != EXPM1_ULPS:
            raise RuntimeError(f"M2['expm1']={expm1_ulps!r} != expected {EXPM1_ULPS!r}")

    c_net = float(
        rotor_env["REVERSE_ROUNDINGS"] * rotor_env["ARGUMENT_BOUND"]
        + 2 * rotor_env["EXPONENTIAL_ULPS"]
        + 2 * expm1_ulps
        + SIGN_EXACT_FINAL_PRODUCT
    )
    return {
        "bracket_halvings": int(rotor_env["BISECTIONS"]),
        "c_forward": float(rotor_env["FORWARD_BOUND"]),
        "c_reverse": float(rotor_env["REVERSE_BOUND"]),
        "c_net": c_net,
        "argument_bound": float(rotor_env["ARGUMENT_BOUND"]),
        "evaluation_bound": float(rotor_env["EVALUATION_BOUND"]),
        "load_bound": float(rotor_env["LOAD_BOUND"]),
        "solve_safety": float(rotor_env["SOLVE_SAFETY"]),
        "rotor_floor_field": energy_env["ROTOR_FLOOR_FIELD"],
    }


def ast_note(revision, repo_root=None):
    """Build the 7-key version-3 constants note purely via AST inspection of `src/cells/`."""
    extracted = ast_extract(repo_root)
    return {
        "kind": KIND,
        "build_revision": revision,
        "bracket_halvings": extracted["bracket_halvings"],
        "c_forward": extracted["c_forward"],
        "c_reverse": extracted["c_reverse"],
        "c_net": extracted["c_net"],
        "argument_bound": extracted["argument_bound"],
    }


def derived_c_net():
    """Derive c_net from overdamped_rotor constants, M2 expm1 bound, and forms.sign_exact_flux."""
    from cells.laws.cycles import forms
    from cells.laws.mechanics import overdamped_rotor as rotor

    if not callable(getattr(forms, "sign_exact_flux", None)):
        raise RuntimeError("cells.laws.cycles.forms.sign_exact_flux is missing")
    return float(
        rotor.REVERSE_ROUNDINGS * rotor.ARGUMENT_BOUND
        + 2 * rotor.EXPONENTIAL_ULPS
        + 2 * EXPM1_ULPS
        + SIGN_EXACT_FINAL_PRODUCT
    )


def note(revision):
    from cells.laws.mechanics import overdamped_rotor as rotor

    return {
        "kind": KIND,
        "build_revision": revision,
        "bracket_halvings": int(rotor.BISECTIONS),
        "c_forward": float(rotor.FORWARD_BOUND),
        "c_reverse": float(rotor.REVERSE_BOUND),
        "c_net": derived_c_net(),
        "argument_bound": float(rotor.ARGUMENT_BOUND),
    }


def _check_against_code(given, code):
    out = []
    if not isinstance(given, dict) or sorted(given) != sorted(KEYS):
        return [f"the note must hold exactly the 7 keys {list(KEYS)}"]
    if given["kind"] != KIND:
        out.append(f"kind must be {KIND!r}, got {given['kind']!r}")
    rev = given["build_revision"]
    if not isinstance(rev, str) or HEX40.fullmatch(rev) is None:
        out.append(f"build_revision must be 40 lowercase hex digits, got {rev!r}")
    for key in KEYS[2:]:
        if type(given[key]) is not type(code[key]) or given[key] != code[key]:
            out.append(f"{key} is the code's {code[key]!r}, not {given[key]!r}")
    if isinstance(given["bracket_halvings"], int) and not isinstance(
        given["bracket_halvings"], bool
    ):
        if given["bracket_halvings"] < 52:
            out.append("bracket_halvings must be at least 52")
    for key in ("c_forward", "c_reverse", "c_net"):
        val = given[key]
        if isinstance(val, (int, float)) and not isinstance(val, bool) and not (0 <= val <= 1024):
            out.append(f"{key} must lie in [0, 1024]")
    return out


def ast_departures(given, repo_root=None):
    """Return departures from AST-extracted `src/cells/` constants, types, or ceilings."""
    if not isinstance(given, dict) or sorted(given) != sorted(KEYS):
        return [f"the note must hold exactly the 7 keys {list(KEYS)}"]
    code = ast_note(given["build_revision"], repo_root=repo_root)
    return _check_against_code(given, code)


def departures(given):
    """Return a list of departures from runtime code constants, types, or ceilings."""
    if not isinstance(given, dict) or sorted(given) != sorted(KEYS):
        return [f"the note must hold exactly the 7 keys {list(KEYS)}"]
    code = note(given["build_revision"])
    return _check_against_code(given, code)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    wrote = sub.add_parser("write")
    wrote.add_argument("out")
    wrote.add_argument("--revision", required=True)
    wrote.add_argument("--ast", action="store_true", help="extract constants via AST (no JAX)")
    wrote.add_argument("--root", default=None, help="source root for --ast")
    checked = sub.add_parser("check")
    checked.add_argument("note")
    checked.add_argument("--ast", action="store_true", help="check via AST only (no JAX import)")
    checked.add_argument("--root", default=None, help="source root for AST check")
    checked_ast = sub.add_parser("check-ast")
    checked_ast.add_argument("note")
    checked_ast.add_argument("--root", default=None, help="source root for AST check")
    args = parser.parse_args(argv)
    if args.command == "write":
        data = ast_note(args.revision, repo_root=args.root) if args.ast else note(args.revision)
        Path(args.out).write_text(
            json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(data, sort_keys=True))
        return 0
    try:
        parsed = read(Path(args.note).read_text(encoding="utf-8"))
        if args.command == "check-ast" or args.ast:
            found = ast_departures(parsed, repo_root=args.root)
            mode = "AST"
        else:
            found = departures(parsed)
            root = DEFAULT_REPO_ROOT if args.root is None else Path(args.root)
            if (root / "src" / "cells" / "laws" / "mechanics" / "overdamped_rotor.py").is_file():
                found += [d for d in ast_departures(parsed, repo_root=root) if d not in found]
            mode = "runtime+AST"
    except (NoteError, json.JSONDecodeError, FileNotFoundError, RuntimeError) as error:
        found = [str(error)]
        mode = "error"
    print(
        "\n".join(found)
        if found
        else (
            f"ok ({mode}): the note holds the post-D460 code's 7 version-3 "
            "constants within ceilings"
        )
    )
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
