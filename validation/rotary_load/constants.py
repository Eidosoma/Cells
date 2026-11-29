"""The rotary-load engine constants note (its spec folder's CRITERIA.md §11), formed from the engine's own constants.

The values are the code's: L_br is cells.laws.mechanics.overdamped_rotor.BISECTIONS, c₊ and c₋ its FORWARD_BOUND and
REVERSE_BOUND, and a_max its ARGUMENT_BOUND, each derived in that module's docstring (the derivation the author files
beside the note). `write` forms the note at a revision; `check` holds a note to the code it runs beside and to the
ceilings (L_br ≥ 52, 0 ≤ c± ≤ 1024), for the registration's check, and exits 1 on a departure. It reads the note with
every object's keys unique (`read`): a repeated key is refused by name (NoteError), never resolved to its last value,
as CRITERIA §11 refuses such a note.

Usage (PYTHONPATH at the snapshot or checkout):
  python -B -m validation.rotary_load.constants write OUT_JSON --revision REV
  python -B -m validation.rotary_load.constants check NOTE_JSON
"""

import argparse
import json
import sys
from pathlib import Path

KIND = "rotary-load engine constants, version 1"
KEYS = ("kind", "build_revision", "bracket_halvings", "c_forward", "c_reverse", "argument_bound")


class NoteError(ValueError):
    """A note that is not JSON whose every object holds each key once."""


def _unique(pairs):
    """json's object_pairs_hook: the object, or NoteError naming the first key it repeats."""
    out = {}
    for key, value in pairs:
        if key in out:
            raise NoteError(f"the note repeats the key {key!r}")
        out[key] = value
    return out


def read(text):
    """The note's JSON, each object's keys unique (the module docstring)."""
    return json.loads(text, object_pairs_hook=_unique)


def note(revision):
    from cells.laws.mechanics import overdamped_rotor as rotor

    return dict(kind=KIND, build_revision=revision, bracket_halvings=int(rotor.BISECTIONS),
                c_forward=float(rotor.FORWARD_BOUND), c_reverse=float(rotor.REVERSE_BOUND),
                argument_bound=float(rotor.ARGUMENT_BOUND))  # fmt: skip


def departures(given):
    """Why a note departs from the code here or from the ceilings; [] where it holds."""
    out = []
    if not isinstance(given, dict) or sorted(given) != sorted(KEYS):
        return [f"the note holds exactly the keys {list(KEYS)}"]
    if given["kind"] != KIND:
        out.append(f"its kind is {KIND!r}")
    code = note(given["build_revision"])
    for key in KEYS[2:]:
        if type(given[key]) is not type(code[key]) or given[key] != code[key]:
            out.append(f"{key} is the code's {code[key]!r}, not {given[key]!r}")
    if not given["bracket_halvings"] >= 52:
        out.append("bracket_halvings is at least 52")
    for key in ("c_forward", "c_reverse"):
        if not 0 <= given[key] <= 1024:
            out.append(f"{key} lies in [0, 1024]")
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
        Path(args.out).write_text(json.dumps(note(args.revision), indent=1) + "\n", encoding="utf-8")
        print(json.dumps(note(args.revision)))
        return 0
    try:
        found = departures(read(Path(args.note).read_text(encoding="utf-8")))
    except NoteError as error:
        found = [str(error)]
    print("\n".join(found) if found else "the note holds the code's constants, within the ceilings")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
