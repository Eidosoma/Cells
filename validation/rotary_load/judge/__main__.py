"""The judge's command line.

    python -m judge c0 [--detail]                      C0 on reference_invented.json, then on the four files
    python -m judge judge --tables ROOT --out DIR       the first pass: entries, plants, verdicts, retry_owed.json
    python -m judge judge --tables ROOT --out DIR --final   the final pass, after the retry (reads retry_owed.json)
    python -m judge judge --rehearsal --tables ROOT --out DIR   the rehearsal (CRITERIA.md section 10)
    python -m judge structure --sample DIR              the format sample, structure-only (TABLE.md section 7)
    python -m judge strings-layout --note FILE          a sample of the strings note's layout, structure-only

Run from validation/rotary_load/ (so that `judge` is the package), or with that folder on sys.path. Paths
default to the repository's: the spec folder, references/out/, and the strings note beside the spec folder.
"""

import argparse
import json
import os
import re
import sys

from . import jsonio
from . import notes
from . import reference
from . import tables as T
from .dec import use_context
from .registry import Registry
from .verdict import Judgement, read_retry_owed, retry_owed_bytes

HERE = os.path.dirname(os.path.abspath(__file__))
ROTARY = os.path.dirname(HERE)


def _paths(args):
    spec = args.spec or os.path.join(ROTARY, "spec")
    refs = args.references or os.path.join(ROTARY, "references", "out")
    inputs = args.inputs or os.path.join(spec, "inputs.json")
    inv_inputs = args.invented_inputs or os.path.join(refs, "inputs_invented.json")
    strings = args.strings or os.path.join(
        ROTARY, "registered_strings_rehearsal.json" if getattr(args, "rehearsal", False) else
        "registered_strings.json")
    return spec, refs, inputs, inv_inputs, strings


def load_references(refs_dir, inputs, inv_inputs, rehearsal):
    """C0, before any table is opened: reference_invented.json first, then each reference file (registered
    mode). Returns (registry, {world: Reference}, [Reference], stop) with stop True where the invented file is
    refused at judgement (CRITERIA.md section 4)."""
    inv_reg = Registry(inv_inputs) if os.path.exists(inv_inputs) else None
    order = []
    inv = None
    if inv_reg is not None:
        inv = reference.run_c0(os.path.join(refs_dir, "reference_invented.json"), 0, inv_reg, "invented",
                               invented=True)
        order.append(inv)
    if rehearsal:
        refs = {w: inv for w in inv_reg.worlds} if inv_reg is not None else {}
        return inv_reg, refs, order, inv is None or not inv.ok
    reg = Registry(inputs)
    refs = {}
    for arm in (3, 4, 5, 6):
        ref = reference.run_c0(os.path.join(refs_dir, "reference_arm%d.json" % arm), arm, reg, "registered")
        order.append(ref)
        for w in reg.worlds_of_arm(arm):
            refs[w.name] = ref
    return reg, refs, order, inv is None or not inv.ok


_NAME_PATTERNS = (
    re.compile(r"^(\S+) (\S+) t="), re.compile(r"cases\[([^\]]+)\]"), re.compile(r"worlds\[([^\]]+)\]"),
    re.compile(r"register\[([^\]]+)\]"), re.compile(r"plant row (P\d+) (\S+) (\S+)"),
    re.compile(r"lacks the plant row (P\d+) (\S+)"), re.compile(r"plants_reported (?:lacks )?(P\d+)"),
    re.compile(r"planted_series (?:lacks )?(P\d+) ([^|\s]+)"), re.compile(r"check (\d+(?: [A-Za-z][\w-]*)?)"),
    re.compile(r"constant (\w+)"), re.compile(r"lacks (?:top-level )?(\w+)$"),
)


def _names(detail):
    """The names a refusal's detail carries (worlds, series, plants, checks, keys), never a number of a value."""
    out = []
    for pat in _NAME_PATTERNS:
        m = pat.search(detail)
        if m:
            out.extend(g.rstrip(":") for g in m.groups() if g)
    return out


def cmd_c0(args):
    spec, refs_dir, inputs, inv_inputs, _ = _paths(args)
    _, _, order, _ = load_references(refs_dir, inputs, inv_inputs, args.rehearsal)
    rc = 0
    for ref in order:
        print("%s: %s" % (os.path.basename(ref.path), "pass" if ref.ok else "fail"))
        if not ref.ok:
            rc = 1
            if args.detail:
                for code, det in ref.refusals:
                    print("    %s: %s" % (code, det))
            elif args.codes:
                # Names and rules only, never a value: each refusal code, its count and the names it touches.
                by = {}
                for code, det in ref.refusals:
                    by.setdefault(code, set()).update(_names(det))
                for code in sorted(by):
                    n = sum(1 for c, _ in ref.refusals if c == code)
                    print("    %s: %d%s" % (code, n, (" (" + ", ".join(sorted(by[code])) + ")") if by[code] else ""))
        if args.detail:
            for f in ref.flags:
                print("    flag: %s" % f)
        elif args.codes and ref.flags:
            print("    flags: %d" % len(ref.flags))
    return rc


def cmd_judge(args):
    spec, refs_dir, inputs, inv_inputs, strings_path = _paths(args)
    registry, refs, order, stop = load_references(refs_dir, inputs, inv_inputs, args.rehearsal)
    c0 = [{"file": os.path.basename(r.path), "ok": r.ok, "refusals": r.refusals, "flags": r.flags,
           "sha256": r.sha256} for r in order]
    os.makedirs(args.out, exist_ok=True)
    if stop:
        rec = {"kind": "rotary-load judge record, version 1", "stopped": "reference_invented.json is refused: "
               "the judge stops before any table is opened (CRITERIA.md section 4)", "c0": c0}
        with open(os.path.join(args.out, "judge_record.json"), "wb") as fh:
            fh.write(jsonio.dumps_record(rec))
        print("stopped: reference_invented.json is refused")
        return 2
    # The lead's format-sample notes, before any table is read: a line outside SHA256SUMS' text form stops the
    # judgement, naming the file and the line (the lead's strict guard).
    try:
        note_files, fs = notes.format_sample_notes(spec)
    except notes.NoteRefused as exc:
        rec = {"kind": "rotary-load judge record, version 1", "c0": c0,
               "stopped": "a format-sample note departs from SHA256SUMS' text form: the judge stops before any "
                          "table is read",
               "notes": [{"file": f, "line": n, "reason": r} for f, n, r in exc.problems]}
        with open(os.path.join(args.out, "judge_record.json"), "wb") as fh:
            fh.write(jsonio.dumps_record(rec))
        for f, n, r in exc.problems:
            print("stopped: %s line %d: %s" % (f, n, r))
        return 2
    strings = notes.read_strings_note(strings_path)
    constants = notes.read_constants_note(spec, strings)
    layout = T.Layout(args.tables, rehearsal=args.rehearsal)
    owed_path = args.retry_owed or os.path.join(args.tables, layout.retry, "retry_owed.json")
    owed = {}
    owed_sha = None
    if args.final:
        names, owed_sha = read_retry_owed(owed_path)
        allr = registry.all_retry_names()
        owed = {n: allr[n] for n in names if n in allr}
    else:
        layout.retry = "__no_retry_folder_in_the_first_pass__"
    ts = T.read_tables(layout, registry, strings, owed, fs)
    J = Judgement(registry, refs, constants, strings, ts, "rehearsal" if args.rehearsal else "registered",
                  owed=owed, retry_pass=args.final).score()
    extra = {"c0": c0, "retry_owed_sha256": owed_sha, "pass": "final" if args.final else "first",
             "format_sample_notes": [{"file": f, "lines": n} for f, n in note_files]}
    if args.final:
        # The registered retry names are retry_owed.json's; a file that disagrees with what the first tables owe
        # is flagged to the checker (CRITERIA.md section 7).
        first = J.retry_owed()
        if sorted(first) != sorted(owed):
            J.flags.append("retry_owed.json names %s; the first tables owe %s" % (sorted(owed), first))
    rec = J.record(extra)
    with open(os.path.join(args.out, "judge_record.json"), "wb") as fh:
        fh.write(jsonio.dumps_record(rec))
    if not args.final:
        owed_names = J.retry_owed()
        os.makedirs(os.path.dirname(owed_path), exist_ok=True)
        with open(owed_path, "wb") as fh:
            fh.write(retry_owed_bytes(owed_names))
        print("retry_owed.json: %s (%d owed)" % (owed_path, len(owed_names)))
    for req, v in rec["requests"].items():
        print("%s: %s" % (req, v["verdict"]))
    for a, v in rec["arms"].items():
        print("arm %s: %s" % (a, v["verdict"]))
    return 0


def cmd_structure(args):
    rep = T.structure_scan(args.sample)
    print(json.dumps(rep, indent=1, sort_keys=True))
    return 1 if rep["faults"] else 0


def cmd_strings_layout(args):
    note = notes.read_strings_note(args.note, structure_only=True)
    print(json.dumps({"refusals": note.refusals, "valid": note.valid}, indent=1))
    return 1 if note.refusals else 0


def main(argv=None):
    use_context()
    p = argparse.ArgumentParser(prog="judge")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("c0", "judge"):
        q = sub.add_parser(name)
        q.add_argument("--spec")
        q.add_argument("--references")
        q.add_argument("--inputs")
        q.add_argument("--invented-inputs")
        q.add_argument("--strings")
        q.add_argument("--rehearsal", action="store_true")
        if name == "c0":
            q.add_argument("--detail", action="store_true")
            q.add_argument("--codes", action="store_true", help="each refusal's rule and names, no value")
        else:
            q.add_argument("--tables", required=True)
            q.add_argument("--out", required=True)
            q.add_argument("--final", action="store_true")
            q.add_argument("--retry-owed")
    q = sub.add_parser("structure")
    q.add_argument("--sample", required=True)
    q = sub.add_parser("strings-layout")
    q.add_argument("--note", required=True)
    args = p.parse_args(argv)
    fn = {"c0": cmd_c0, "judge": cmd_judge, "structure": cmd_structure, "strings-layout": cmd_strings_layout}
    return fn[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
