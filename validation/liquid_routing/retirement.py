"""The wash's retirement: every washed world, the wash against its router form, bit for bit (D437;
the design note's §3.1; the plan's §3.3 and D350's renewal).

Before cells.operator.scheduled_compartment_wash@1 is deleted, each washed definition the checkout
builds is run twice at one revision, as written and as cells.operator.liquid_routing@1's portion
events (takeover.router_side: each wash a sample to one sink and a buffer from an inlet at its
fraction). The comparison is arm 7's (takeover.py's map), applied in process rather than to saved
arrays:
- the times, and every history field, observation and final-state field both sides declare;
- each of the map's mapped meanings (takeover.REQUIRED, the observer's copies of them and the
  magnitude's), wash field against router field;
- every ledger both declare, row by row, and the wash's ion ledger against the router's
  (ledger:wash_ions against ledger:routing_ions), and the diagnostics both declare, their largest
  ion-ledger errors among them;
- a stopped run's refusal: the same type and the same message head (cells.execution.errors);
- the one-sided arrays, each named in the map's wash_only or router_only with its reason.
A field is compared by dtype, shape and bytes. Nothing takes a tolerance.

The definitions come from the retirement's inventory (each JSON file one washed definition, read
through validation/id_table.py), so the tool reads no registered value of its own.

Usage (PYTHONPATH at a snapshot that holds both operators; JAX_ENABLE_X64=1, the CPUs assigned):
  python -B -m validation.liquid_routing.retirement run DEFS OUT [--only KEY ...]
  python -B -m validation.liquid_routing.retirement summary OUT
"""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

WASH = "cells.operator.scheduled_compartment_wash@1"


def routed(raw):
    """A washed definition re-declared on the router through the takeover (takeover.router_side),
    and any other as it is: how the tests on main read the pinned builders' worlds (FR-45's and
    FR-49's, which emit the wash's block as registered; D437)."""
    from validation.liquid_routing import takeover

    laws = [block.get("law") for block in raw["model"]["operators"]]
    return takeover.router_side(raw) if WASH in laws else raw


def bits(value):
    a = np.asarray(value)
    return str(a.dtype), a.shape, a.tobytes()


def _fields(record):
    if record is None:
        return {}
    if hasattr(record, "_fields"):
        return {name: getattr(record, name) for name in record._fields}
    return {name: value for name, value in vars(record).items() if not name.startswith("_")}


def _run(raw):
    """(spec, result, None) or (spec or None, None, refusal (type, head, message))."""
    from cells.definitions.specs import parse_spec
    from cells.execution.errors import message_head
    from cells.execution.runner import run

    spec = None
    try:
        spec = parse_spec(json.loads(json.dumps(raw)))
        return spec, run(spec), None
    except Exception as error:  # Recorded: a refusal must be the same on both sides.
        message = str(error)
        return spec, None, (type(error).__name__, message_head(message), message[:600])


def _ledgers(spec, result):
    """{ledger: [per-row bytes]} of every ledger the model declares, row by row."""
    from cells.registry.models import get_model

    model = get_model(spec.model)
    _, p = model.initial_values(spec)
    history = result.history
    out = {}
    for k in range(len(np.asarray(result.times))):
        row = type(history)(*(np.asarray(v)[k] for v in history))
        for name, value in model.balances(row, p).items():
            out.setdefault(name, []).append(bits(value))
    return out


def compare(raw):
    """One washed definition's row: its wash and router sides compared (module docstring)."""
    from validation import id_table
    from validation.liquid_routing import takeover

    wash_raw = id_table.translate(raw)
    router_raw = takeover.router_side(wash_raw)
    row = dict(faults=[], compared={})
    started = time.time()
    (ws, w, wr), (rs, r, rr) = _run(wash_raw), _run(router_raw)
    row["seconds"] = round(time.time() - started, 2)
    if wr or rr:
        row["refusals"] = dict(wash=wr, router=rr)
        if not (wr and rr and wr[:2] == rr[:2]):
            row["faults"].append("the two sides' refusals differ (type or head)")
        return row
    if bits(w.times) != bits(r.times):
        row["faults"].append("the times differ")
    mapped = {
        **{w_: r_ for w_, r_ in takeover.REQUIRED.values()},
        takeover.MAGNITUDE[0]: takeover.MAGNITUDE[1],
    }
    wash_only, router_only = set(takeover.WASH_ONLY), set(takeover.router_only())
    for part in ("history", "observations", "final_state"):
        if part == "final_state":
            a, b = _fields(w.final.state), _fields(r.final.state)
        else:
            a, b = _fields(getattr(w, part)), _fields(getattr(r, part))
        prefix = "observed_" if part == "observations" else ""
        shared = sorted(set(a) & set(b))
        differ = [n for n in shared if bits(a[n]) != bits(b[n])]
        pairs = {
            f"{prefix}{wn}" if prefix and not wn.startswith(prefix) else wn: rn
            for wn, rn in mapped.items()
        }
        if prefix:
            pairs = {f"observed_{wn}": f"observed_{rn}" for wn, rn in mapped.items()}
        meanings = [(wn, rn) for wn, rn in pairs.items() if wn in a and rn in b]
        meaning_differ = [wn for wn, rn in meanings if bits(a[wn]) != bits(b[rn])]
        one_wash = sorted(set(a) - set(b) - {wn for wn, _ in meanings})
        one_router = sorted(set(b) - set(a) - {rn for _, rn in meanings})
        unlisted = [
            n
            for n in one_wash
            if n.removeprefix("observed_") not in wash_only and n not in wash_only
        ]
        unlisted += [
            n
            for n in one_router
            if n.removeprefix("observed_") not in router_only and n not in router_only
        ]
        row["compared"][part] = dict(shared=len(shared), meanings=len(meanings), wash_only=one_wash,
                                     router_only=one_router)  # fmt: skip
        if differ:
            row["faults"].append(f"{part}: shared fields differ: {differ[:12]}")
        if meaning_differ:
            row["faults"].append(f"{part}: mapped meanings differ: {meaning_differ}")
        if part == "history" and unlisted:
            row["faults"].append(f"{part}: one-sided fields in no list: {unlisted[:12]}")
    lw, lr_ = _ledgers(ws, w), _ledgers(rs, r)
    shared = sorted(set(lw) & set(lr_))
    row["compared"]["ledgers"] = dict(shared=shared, wash_only=sorted(set(lw) - set(lr_)),
                                      router_only=sorted(set(lr_) - set(lw)))  # fmt: skip
    for name in shared:
        if lw[name] != lr_[name]:
            row["faults"].append(f"ledger {name} differs")
    if "wash_ions" in lw and "routing_ions" in lr_ and lw["wash_ions"] != lr_["routing_ions"]:
        row["faults"].append("the ion ledgers differ (wash_ions against routing_ions)")
    dw, dr = dict(w.diagnostics), dict(r.diagnostics)
    shared = sorted(set(dw) & set(dr))
    differ = [k for k in shared if dw[k] != dr[k]]
    if differ:
        row["faults"].append(f"diagnostics differ: {differ}")
    ions = ("max_wash_ions_error_fmol", "max_routing_ions_error_fmol")
    if ions[0] in dw and ions[1] in dr and dw[ions[0]] != dr[ions[1]]:
        row["faults"].append("the largest ion-ledger errors differ")
    row["compared"]["diagnostics"] = dict(shared=len(shared), wash_only=sorted(set(dw) - set(dr)),
                                          router_only=sorted(set(dr) - set(dw)))  # fmt: skip
    return row


def run_all(defs, out, only=None):
    out = Path(out)
    (out / "rows").mkdir(parents=True, exist_ok=True)
    paths = sorted(Path(defs).glob("*.json"))
    if only:
        paths = [p for p in paths if p.stem in set(only)]
    for path in paths:
        target = out / "rows" / f"{path.stem}.json"
        if target.exists():
            continue
        try:
            row = compare(json.loads(path.read_text()))
        except Exception as error:  # The harness's own failure, recorded by name.
            row = dict(faults=[f"harness: {type(error).__name__}: {error}"[:600]],
                       traceback=traceback.format_exc()[-2000:])  # fmt: skip
        target.write_text(json.dumps(row, indent=1, default=str))
        print(
            path.stem,
            "pass" if not row["faults"] else "FAULTS " + "; ".join(row["faults"])[:300],
            flush=True,
        )


def summary(out):
    rows = {p.stem: json.loads(p.read_text()) for p in sorted(Path(out, "rows").glob("*.json"))}
    faulty = {k: r["faults"] for k, r in rows.items() if r["faults"]}
    refused = sorted(k for k, r in rows.items() if "refusals" in r)
    doc = dict(
        definitions=len(rows), passed=len(rows) - len(faulty), refused_alike=refused, faults=faulty
    )
    Path(out, "summary.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps(dict(definitions=len(rows), passed=doc["passed"], refused_alike=len(refused),
                          faulty=sorted(faulty))))  # fmt: skip
    return 1 if faulty else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("defs")
    r.add_argument("out")
    r.add_argument("--only", nargs="+")
    s = sub.add_parser("summary")
    s.add_argument("out")
    args = parser.parse_args(argv)
    if args.command == "run":
        run_all(args.defs, args.out, args.only)
        return 0
    return summary(args.out)


if __name__ == "__main__":
    sys.exit(main())
