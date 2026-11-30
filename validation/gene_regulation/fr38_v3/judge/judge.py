"""FR-38 v3's judge (RULES.md).

    judge.py c0-references --spec DIR --references DIR [--out FILE]
    judge.py sample --spec DIR --sample DIR [--out FILE]
    judge.py execution-keys --spec DIR [--out FILE]
    judge.py judge --spec DIR --references DIR --tables DIR [--retry DIR] [--invented] [--out FILE]

`c0-references` parses the three invented files first, against `invented_inputs.json`, then the registered
references against `inputs.json` (CRITERIA.md section 3.0). `sample` parses the format sample structure-only
and recomputes its hashes against the lead's note (TABLE.md section 6). `judge` judges a table folder and its
retry (CRITERIA.md sections 3 to 6); with `--invented` it judges the rehearsal against the invented files.
"""

import argparse
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import notes  # noqa: E402
import plantdefs  # noqa: E402
import plants as plant_scoring  # noqa: E402
from evaluate import (FIRST_KEYS, PARTS, RETRY_KEYS, evaluate_judged, evaluate_support,  # noqa: E402
                      main_judged)
from model import ZERO_RATE_RUN, Family  # noqa: E402
from reference import read_reference  # noqa: E402
from rulings import RULINGS  # noqa: E402
from strictjson import load_path  # noqa: E402
from table import NoteStop, pre_tag_note, read_table_folder, sample_hashes, sample_notes  # noqa: E402

FAMILIES = ("A", "C", "D")
CONTROLS = {"a": "A", "c": "C", "d": "D"}


def load_inputs(path):
    data, raw = load_path(path)
    return data, raw


# ---------------------------------------------------------------------- C0 on the references
_NUMBER = re.compile(r"(?<![\w@/.\-])[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?(?![\w.])")
_RULE_CONSTANTS = {"1e-11", "1e-12", "0.0", "+0.0"}


def redact(message):
    """A C0 message with every number replaced by <v>, except output times (a number followed by " s") and
    the rules' own constants, so that a report carries no reference value."""
    def sub(m):
        token = m.group(0)
        after = message[m.end():m.end() + 2]
        before = message[max(0, m.start() - 12):m.start()]
        if token in _RULE_CONSTANTS or after == " s" or after.startswith(" s"):
            return token
        if before.endswith(("section ", "item ", "rule ", "reading ", "amendment ")):
            return token   # a citation of the spec
        return "<v>"
    return _NUMBER.sub(sub, message)


def c0_references(spec_dir, refs_dir, values=False):
    """C0 on the references: the invented files first, against invented_inputs.json, then the registered ones.
    The report names each fault and its rule; it carries no reference value unless `values` is set."""
    report = {"order": [], "files": {}}
    inv_path = os.path.join(refs_dir, "invented_inputs.json")
    reg_path = os.path.join(spec_dir, "inputs.json")
    plan = [(f"reference_invented_{f}.json", f, inv_path) for f in FAMILIES] + \
           [(f"reference_{f}.json", f, reg_path) for f in FAMILIES]
    for name, fam, inp_path in plan:
        report["order"].append(name)
        path = os.path.join(refs_dir, name)
        if not os.path.exists(inp_path):
            report["files"][name] = {"refused": True, "faults": [f"{os.path.basename(inp_path)} is missing"]}
            continue
        inputs, raw = load_inputs(inp_path)
        ref = read_reference(path, fam, inputs, raw)
        show = (lambda x: x) if values else redact
        report["files"][name] = {"verdict": "refused" if ref.refused else "passes",
                                 "faults": [show(f) for f in ref.faults[:500]], "n_faults": len(ref.faults),
                                 "held": [show(h) for h in sorted(set(ref.held))[:200]], "n_held": len(ref.held),
                                 "scale_departures_within_tolerance": sum(1 for d in ref.scale_departures
                                                                          if d[4] <= 1e-12)}
    return report


# ---------------------------------------------------------------------- the format sample
def sample_check(spec_dir, sample_dir):
    """TABLE.md section 6 and the lead's ruling on Q8: the latest FORMAT-SAMPLE-SHA256SUMS note in the spec
    folder lists every file of the sample (table/ and table-retry/ with their SHA256SUMS, and the README) by its
    path under the sample's root; each hash is recomputed; the tables are read structure-only."""
    import hashlib
    inputs, _ = load_inputs(os.path.join(spec_dir, "inputs.json"))
    try:
        note = pre_tag_note(spec_dir)
    except NoteStop as exc:
        return {"ok": False, "stopped": f"a sample note cannot be read: {exc}"}
    if note is None:
        return {"ok": False, "faults": ["the spec folder holds no FORMAT-SAMPLE-SHA256SUMS note"]}
    name, _, date, n, sums = note
    report = {"note": name, "faults": [], "folders": {}}
    files = []
    for root, _, fns in os.walk(sample_dir):
        for fn in fns:
            files.append(os.path.relpath(os.path.join(root, fn), sample_dir).replace(os.sep, "/"))
    for rel in sorted(files):
        with open(os.path.join(sample_dir, rel), "rb") as h:
            digest = hashlib.sha256(h.read()).hexdigest()
        if rel not in sums:
            report["faults"].append(f"{rel} is not listed in {name}")
        elif sums[rel] != digest:
            report["faults"].append(f"{rel}: its sha256 departs from {name}'s")
    for rel in sums:
        if rel not in files:
            report["faults"].append(f"{name} lists {rel}, which the sample does not hold")
    for folder in ("table", "table-retry"):
        d = os.path.join(sample_dir, folder)
        if not os.path.isdir(d):
            report["faults"].append(f"the sample has no {folder}/ folder")
            continue
        folder_out = read_table_folder(d, inputs, retry=(folder == "table-retry"), structure_only=True)
        kinds, names = {}, set()
        for (run, key), ent in folder_out.entries.items():
            names.add(run)
            st = ent.status
            k = f"{st}:{ent.refusal_kind}" if st == "refused" else st
            kinds[k] = kinds.get(k, 0) + 1
            for fault in ent.faults:
                report["faults"].append(f"{folder}/{run} {key}: {fault}")
        for fam, fault in folder_out.file_faults.items():
            report["faults"].append(f"{folder}/table_{fam}.json: {fault}")
        report["folders"][folder] = {"entry_kinds": kinds, "run_names": sorted(names),
                                     "ignored": folder_out.ignored}
    report["ok"] = not report["faults"]
    return report


# ---------------------------------------------------------------------- the execution keys note
def registered_execution_note(spec_dir):
    """The EXECUTION-KEYS note, with its two confirmations formed on the registered inputs.json in every mode: the
    note is filed for the registered definitions (amendment 1, item 1), so the invented worlds' horizons never
    enter them, at the rehearsal or elsewhere."""
    reg, _ = load_inputs(os.path.join(spec_dir, "inputs.json"))
    fams = {f: Family(f, reg) for f in FAMILIES}
    return notes.read_execution_keys(spec_dir, {f: (x.horizon, x.n_out) for f, x in fams.items()},
                                     {f: set(x.block["species"]) for f, x in fams.items()})


def execution_keys_check(spec_dir):
    """Amendment 1, item 1: the EXECUTION-KEYS note read with the judge's reader. Its schema, E1's fourteen keys
    and their types in each family, and the checker's two confirmations, recorded as flags."""
    import hashlib
    inputs, _ = load_inputs(os.path.join(spec_dir, "inputs.json"))
    fams = {f: Family(f, inputs) for f in FAMILIES}
    note = registered_execution_note(spec_dir)
    out = {"note": os.path.basename(note.path) if note.path else None, "faults": note.faults, "flags": note.flags,
           "verdict": "refused" if note.refused else "passes", "families": {}}
    if note.path:
        with open(note.path, "rb") as h:
            out["sha256"] = hashlib.sha256(h.read()).hexdigest()
    if not note.refused:
        for f, x in fams.items():
            ex, W = note.families[f]["execution"], note.families[f]["W"]
            S = math.ceil(x.horizon / 0.25)
            est = 8 * (W * (S + 1 + x.n_out) + 4 * (S + 1)) + 80 * (S + 1)
            out["families"][f] = {"keys": len(ex), "W": W, "max_steps": ex["max_steps"], "steps_at_0.25_s": S,
                                  "max_steps_covers_retry": ex["max_steps"] == S + 8,
                                  "max_trace_bytes": ex["max_trace_bytes"], "R06_estimate_at_0.25_s": est,
                                  "max_trace_bytes_covers": ex["max_trace_bytes"] >= est}
    return out


# ---------------------------------------------------------------------- judging
def _entries(folder, run, keys):
    return {k: folder.entries.get((run, k)) for k in keys}


def evaluate_family(fam, folder, ref, consts, keys=FIRST_KEYS, only=None):
    results = {}
    main = main_judged(fam)
    judged = [n for n, r in fam.runs.items() if r["role"] == "judged"]
    q18 = True   # amendment 1, item 10
    for run in [main] + [n for n in judged if n != main]:
        if only is not None and run not in only:
            continue
        j = _entries(folder, main, keys) if run == ZERO_RATE_RUN else None
        results[run] = evaluate_judged(fam, run, _entries(folder, run, keys), ref, consts, keys, q18=q18,
                                       judged_entries=j)
    for run, r in fam.runs.items():
        if r["role"] in ("twin", "reordered", "restart"):
            if only is not None and run not in only:
                continue
            k = PARTS if r["role"] == "restart" else keys
            results[run] = evaluate_support(fam, run, _entries(folder, run, k), _entries(folder, main, keys), ref,
                                            consts, keys, q18=q18)
    return results


def support_of(fam, run):
    """The runs the retry re-makes with a judged run (CRITERIA.md section 1)."""
    if run == ZERO_RATE_RUN:
        return [run]
    return [run] + [n for n, r in fam.runs.items() if r["role"] in ("twin", "reordered", "restart")]


def merge_retry(first, retry):
    """CRITERIA.md section 4.1: the retry's outcome replaces the first triple's for a run it re-makes, and the
    first triple's equalities at their own steps stay judged, a fail among them standing."""
    first_e = [x for x in first.fails if x[0] in ("E1", "E2", "E3", "E4")]
    retry.flags.append(f"first triple: {first.outcome()}")
    if first_e:
        retry.fails = first_e + retry.fails
    return retry


def subcontrol_of(fam, run, readout):
    """CRITERIA.md section 4.2's sub-controls of family D, for one readout of one run. Returns the set of
    sub-controls it counts for, and whether Q19 makes the mapping uncertain."""
    zl_row = next(iter(fam.zero_rate.values()))["row"] if fam.zero_rate else None
    two = [r for r, x in fam.base_routes.items() if x["row"] != zl_row]
    two_row = fam.base_routes[two[0]]["row"] if two else None
    monomers = {fam.base_routes[r]["monomer"] for r in two}
    cell = fam.cells[0]
    zl_cohort = next(c["name"] for c in fam.cohorts if c["row"] == zl_row)
    r_cohort = next(c for c in fam.cohorts if c["row"] == two_row)
    sets = set()
    if (readout in (f"n_{zl_row}@{cell}", f"int_D_row@{zl_row}@{cell}") or readout.startswith(f"label_{zl_row}@")
            or readout.startswith(f"survival/{zl_cohort}") or readout.startswith(f"route2/{zl_cohort}@")
            or any(readout in (f"int_D@{rid}", f"H_deg@{rid}") for rid in fam.zero_rate) or readout.startswith("E4")):
        sets.add("zero loss")
    two_set = ({f"n_{two_row}@{cell}", f"int_D_row@{two_row}@{cell}"} | {f"int_D@{r}" for r in two}
               | {f"n_{m}@{cell}" for m in monomers})
    if readout in two_set or readout.startswith(f"label_{two_row}@") or readout.startswith(f"route2/{r_cohort['name']}@"):
        sets.add("two loss routes")
    hold = f"H@{fam.release_of[r_cohort['chain']]}"
    if (readout in (f"n_{two_row}@{cell}", hold, f"label_{two_row}@{cell}/{r_cohort['label']}")
            or readout.startswith(f"survival/{r_cohort['name']}")):
        sets.add("constant stock")
    uncertain = False   # Q19 ruled (amendment 1, item 13): the lists cover D and D rate0 alike
    if not sets:
        sets = {"zero loss", "two loss routes", "constant stock"}
    return sets, uncertain


def verdict_of(run_outcomes, plant_outcomes):
    if "fail" in run_outcomes or "not caught" in plant_outcomes:
        return "fail"
    if all(o == "pass" for o in run_outcomes) and all(p == "caught" for p in plant_outcomes):
        return "pass"
    if "held" in run_outcomes or "held" in plant_outcomes:
        return "held"
    return "inconclusive"


def aggregate(verdicts, cap=False):
    """(d) from its sub-controls, or FR-38 v3 from (a), (c) and (d) (CRITERIA.md sections 4.2 and 4.3)."""
    v = "fail" if "fail" in verdicts else ("pass" if all(x == "pass" for x in verdicts) else
                                           ("held" if "held" in verdicts else "inconclusive"))
    if cap and v == "pass":
        v = "inconclusive"
    return v


def subcontrols(fam, runs, plant_outcomes):
    """Control (d)'s three sub-controls (CRITERIA.md section 4.2), each judged and reported apart."""
    subs = {"zero loss": {"plants": ["Pd1", "Pd2"]}, "two loss routes": {"plants": ["Pd3", "Pd4", "Pd5"]},
            "constant stock": {"plants": ["Pd6"]}}
    for s in subs.values():
        s.update({"fails": [], "inconclusive": [], "held": [], "refused": []})
    every = {"zero loss", "two loss routes", "constant stock"}
    for n, r in runs.items():
        for crit, readout, what in r.fails:
            sets, unc = subcontrol_of(fam, n, "E4" if crit == "E4" else readout)
            for s in sets:
                subs[s]["fails"].append(f"{n}: {crit} {readout}")
            if unc:
                for s in every - sets:
                    subs[s]["held"].append(f"Q19: {n} {readout}")
        for readout, q in r.inconclusive:
            for s in subcontrol_of(fam, n, readout)[0]:
                subs[s]["inconclusive"].append(f"{n}: {readout}")
        for q, what in r.held:
            for s in subs:
                subs[s]["held"].append(f"{q}: {n} {what}")
        if r.refusals:
            for s in subs:
                subs[s]["refused"].append(f"{n}: {r.refusals[0]}")
    for s in subs.values():
        po = [plant_outcomes[p] for p in s["plants"]]
        if s["fails"] or "not caught" in po:
            s["verdict"] = "fail"
        elif not s["inconclusive"] and not s["refused"] and not s["held"] and all(p == "caught" for p in po):
            s["verdict"] = "pass"
        elif s["held"] or "held" in po:
            s["verdict"] = "held"
        else:
            s["verdict"] = "inconclusive"
        s["plant_outcomes"] = dict(zip(s["plants"], po))
        for k in ("fails", "inconclusive", "held", "refused"):
            s[f"n_{k}"] = len(s[k])
            s[k] = s[k][:50]
    return subs


def control_verdict(fam, ctrl, runs, plant_outcomes, capped=False):
    """A control's verdict (CRITERIA.md section 4.2); `capped` where an unregistered run name caps its family."""
    if ctrl != "d":
        v = verdict_of([r.final() for r in runs.values()], list(plant_outcomes.values()))
        return {"verdict": "inconclusive" if (capped and v == "pass") else v}
    subs = subcontrols(fam, runs, plant_outcomes)
    return {"verdict": aggregate([s["verdict"] for s in subs.values()], capped), "sub_controls": subs}


def judge(spec_dir, refs_dir, tables_dir, retry_dir=None, invented=False):
    """The judgement of a table folder (or, with `invented`, the rehearsal against the invented references).
    The sample notes are read first: a faulty one stops the judgement before any table is read, and so does a
    missing one (amendment 1, item 5): the pre-tag note always, and the regenerated note at the registered
    judgement, since the lead files it at the registration tag, after the rehearsal."""
    try:
        refused_hashes = sample_hashes(spec_dir)   # read before any table
        found = sample_notes(spec_dir)
    except NoteStop as exc:
        return {"verdict": "stopped", "stopped": f"the judgement stops before any table is read: {exc}"}
    needed = [("FORMAT-SAMPLE-SHA256SUMS-<date>", False)] + ([] if invented else
                                                               [("FORMAT-SAMPLE-REGENERATED-SHA256SUMS-<date>", True)])
    for name, regenerated in needed:
        if not any(x[1] == regenerated for x in found):
            return {"verdict": "stopped", "stopped": f"the judgement stops before any table is read: the note "
                                                     f"{name} is missing from the spec folder"}
    inp_path = os.path.join(refs_dir, "invented_inputs.json") if invented else os.path.join(spec_dir, "inputs.json")
    inputs, raw = load_inputs(inp_path)
    consts_note = notes.read_constants(spec_dir)
    exec_note = registered_execution_note(spec_dir)   # its confirmations on the registered inputs, in both modes
    exec_keys = None if exec_note.refused else {f: exec_note.keys_for(f) for f in FAMILIES}
    record = {"inputs": os.path.basename(inp_path), "constants": {"note": consts_note.path,
                                                                 "faults": consts_note.faults},
              "execution_keys": {"note": exec_note.path, "faults": exec_note.faults, "flags": exec_note.flags},
              "families": {}, "plants": {}, "controls": {},
              "rulings": {q: f"{v[0]} ({v[1]})" for q, v in RULINGS.items()},
              "open_questions": {q: v[1] for q, v in RULINGS.items() if v[0] is None}}
    first = read_table_folder(tables_dir, inputs, refused_hashes=refused_hashes, exec_keys=exec_keys)
    record["table"] = {"notes": first.notes, "file_faults": first.file_faults, "missing": sorted(first.missing),
                       "ignored": first.ignored, "unregistered": first.unregistered}
    all_results, plant_results = {}, {}
    for f in FAMILIES:
        fam = Family(f, inputs)
        consts = consts_note.for_family(f, len(fam.labels))
        ref_name = f"reference_invented_{f}.json" if invented else f"reference_{f}.json"
        ref = read_reference(os.path.join(refs_dir, ref_name), f, inputs, raw)
        fam_rec = {"reference": {"refused": ref.refused, "faults": ref.faults[:50], "n_held": len(ref.held)},
                   "constants": {k: v for k, v in consts.items()}}
        if ref.refused:
            fam_rec["runs"] = {"*": "the reference is refused by C0: nothing of the family is compared"}
            record["families"][f] = fam_rec
            continue
        results = evaluate_family(fam, first, ref, consts)
        # The retry, for inconclusive judged runs only
        redo = [n for n, r in results.items() if fam.runs[n]["role"] == "judged" and r.outcome() == "inconclusive"]
        if redo and retry_dir:
            expect = {f: sorted({x for n in redo for x in support_of(fam, n)})}
            retry = read_table_folder(retry_dir, inputs, families=(f,), retry=True, expected_runs=expect,
                                      refused_hashes=refused_hashes, exec_keys=exec_keys)
            rres = evaluate_family(fam, retry, ref, consts, keys=RETRY_KEYS, only=set(expect[f]))
            for n, rr in rres.items():
                results[n] = merge_retry(results[n], rr)
        elif redo:
            for n in redo:
                results[n].flags.append("inconclusive; no retry folder was given")
        all_results[f] = results
        fam_rec["runs"] = {n: r.summary() for n, r in results.items()}
        fam_rec["readouts"] = {n: {k: _jsonable(v) for k, v in r.readouts.items()} for n, r in results.items()}
        # Plants, with the first triple's tolerances at h
        first_results = evaluate_family(fam, first, ref, consts) if redo else results
        for p, d in plantdefs.PLANTS.items():
            if d["family"] != f:
                continue
            pr = plant_scoring.score(p, fam, first, ref, consts, first_results)
            plant_results[p] = pr
            record["plants"][p] = pr.summary()
        record["families"][f] = fam_rec
    # Controls
    for ctrl, f in CONTROLS.items():
        if f not in all_results:
            record["controls"][ctrl] = {"verdict": "refused", "why": "its family was not judged"}
            continue
        fam = Family(f, inputs)
        po = {p: plant_results[p].outcome for p, d in plantdefs.PLANTS.items() if d["family"] == f}
        record["controls"][ctrl] = control_verdict(fam, ctrl, all_results[f], po, f in first.capped_families)
    # A missing or refused constants note, or no usable EXECUTION-KEYS note, leaves FR-38 v3 at best
    # inconclusive (CRITERIA.md section 7; amendment 1, item 1)
    record["verdict"] = aggregate([record["controls"][c]["verdict"] for c in CONTROLS],
                                  consts_note.refused or exec_note.refused)
    return record


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if hasattr(x, "item"):
        return x.item()
    return x


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("c0-references")
    a.add_argument("--spec", required=True)
    a.add_argument("--references", required=True)
    a.add_argument("--values", action="store_true", help="show reference values in the faults (judge only)")
    a.add_argument("--out")
    b = sub.add_parser("sample")
    b.add_argument("--spec", required=True)
    b.add_argument("--sample", required=True)
    b.add_argument("--out")
    x = sub.add_parser("execution-keys")
    x.add_argument("--spec", required=True)
    x.add_argument("--out")
    c = sub.add_parser("judge")
    c.add_argument("--spec", required=True)
    c.add_argument("--references", required=True)
    c.add_argument("--tables", required=True)
    c.add_argument("--retry")
    c.add_argument("--invented", action="store_true")
    c.add_argument("--out")
    args = ap.parse_args(argv)
    if args.cmd == "c0-references":
        out = c0_references(args.spec, args.references, values=args.values)
    elif args.cmd == "execution-keys":
        out = execution_keys_check(args.spec)
    elif args.cmd == "sample":
        out = sample_check(args.spec, args.sample)
    else:
        out = judge(args.spec, args.references, args.tables, args.retry, args.invented)
    text = json.dumps(_jsonable(out), indent=1, sort_keys=True)
    if args.out:
        with open(args.out, "w") as h:
            h.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
