"""The rotary-load-v2 engine constants note (spec/CRITERIA.md §4 & §6, spec/LAWS.md §9.0).

Forms and verifies `ENGINE-CONSTANTS-<yyyy-mm-dd>.json` with exact version-2 kind and the 7
required keys: `kind`, `build_revision`, `bracket_halvings`, `c_forward`, `c_reverse`, `c_net`,
and `argument_bound`.

Derived directly from post-D453 `src/cells/`:
- `bracket_halvings` = `overdamped_rotor.BISECTIONS` (52; ceiling >= 52)
- `argument_bound`   = `overdamped_rotor.ARGUMENT_BOUND` (60.0)
- `c_forward`        = `overdamped_rotor.FORWARD_BOUND` (15 * 60 + 4 + 2 = 906.0; ceiling <= 1024)
- `c_reverse`        = `overdamped_rotor.REVERSE_BOUND` (16 * 60 + 4 + 2 = 966.0; ceiling <= 1024)
- `c_net`            = `REVERSE_ROUNDINGS * ARGUMENT_BOUND + 2 * EXPONENTIAL_ULPS
                       + 2 * EXPM1_ULPS + 1`
                       (16 * 60 + 4 + 8 + 1 = 973.0; ceiling <= 1024; `EXPM1_ULPS = 4.0` per
                       `tests/unit/test_cycle_kind.py:3418`, `sign_exact_flux` in
                       `src/cells/laws/cycles/forms.py:1607-1612`)

Usage (PYTHONPATH at snapshot or checkout):
  python -B -m validation.rotary_load_v2.driver.constants write OUT_JSON --revision REV
  python -B -m validation.rotary_load_v2.driver.constants check NOTE_JSON
"""

import argparse
import json
import re
import sys
from pathlib import Path

KIND = "rotary-load engine constants, version 2"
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


def departures(given):
    """Return a list of departures from code constants, types, or ceilings ([] when valid)."""
    out = []
    if not isinstance(given, dict) or sorted(given) != sorted(KEYS):
        return [f"the note must hold exactly the 7 keys {list(KEYS)}"]
    if given["kind"] != KIND:
        out.append(f"kind must be {KIND!r}, got {given['kind']!r}")
    rev = given["build_revision"]
    if not isinstance(rev, str) or HEX40.fullmatch(rev) is None:
        out.append(f"build_revision must be 40 lowercase hex digits, got {rev!r}")
    code = note(rev)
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    wrote = sub.add_parser("write")
    wrote.add_argument("out")
    wrote.add_argument("--revision", required=True)
    checked = sub.add_parser("check")
    checked.add_argument("note")
    args = parser.parse_args(argv)
    if args.command == "write":
        data = note(args.revision)
        Path(args.out).write_text(
            json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps(data, sort_keys=True))
        return 0
    try:
        found = departures(read(Path(args.note).read_text(encoding="utf-8")))
    except (NoteError, json.JSONDecodeError) as error:
        found = [str(error)]
    print(
        "\n".join(found)
        if found
        else "ok: the note holds the post-D453 code's 7 version-2 constants within ceilings"
    )
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
