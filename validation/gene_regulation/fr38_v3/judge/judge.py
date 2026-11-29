"""FR-38 v3's judge (RULES.md).

    judge.py c0-references --spec DIR --references DIR [--out FILE]
    judge.py sample --spec DIR --sample DIR --note FILE [--out FILE]
    judge.py judge --spec DIR --references DIR --tables DIR [--retry DIR] [--invented] [--out FILE]

`c0-references` parses the three invented files first, against `invented_inputs.json`, then the registered
references against `inputs.json` (CRITERIA.md section 3.0). `sample` parses the format sample structure-only
and recomputes its hashes against the lead's note (TABLE.md section 6). `judge` judges a table folder and its
retry (CRITERIA.md sections 3 to 6); with `--invented` it judges the rehearsal against the invented files.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import notes  # noqa: E402
import plantdefs  # noqa: E402
import plants as plant_scoring  # noqa: E402
from evaluate import (FIRST_KEYS, PARTS, RETRY_KEYS, evaluate_judged, evaluate_support,  # noqa: E402
                      main_judged)
from model import ZERO_RATE_RUN, Family  # noqa: E402
from reference import read_reference  # noqa: E402
from rulings import RULINGS, TO_CONFIRM, ruling  # noqa: E402
from strictjson import load_path  # noqa: E402
from table import read_sample_note, read_table_folder  # noqa: E402

FAMILIES = ("A", "C", "D")
CONTROLS = {"a": "A", "c": "C", "d": "D"}


def load_inputs(path):
    data, raw = load_path(path)
    return data, raw


# ---------------------------------------------------------------------- C0 on the references
def c0_references(spec_dir, refs_dir):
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
        ref = read_reference(path, fam, inputs, raw, q18=ruling("Q18"), scale_tolerance=ruling("Q6"))
        report["files"][name] = {"refused": ref.refused, "faults": ref.faults[:500], "n_faults": len(ref.faults),
                                 "held": sorted(set(ref.held))[:200], "n_held": len(ref.held),
                                 "scale_departures": len(ref.scale_departures),
                                 "largest_scale_departure": max((d[4] for d in ref.scale_departures), default=0.0)}
    return report


# ---------------------------------------------------------------------- the format sample
def sample_check(spec_dir, sample_dir, note_path):
    inputs, _ = load_inputs(os.path.join(spec_dir, "inputs.json"))
    sums, faults = read_sample_note(note_path)
    report = {"note": os.path.basename(note_path), "faults": list(faults), "folders": {}}
    import hashlib
    seen = set()
    for folder in ("table", "table-retry"):
        d = os.path.join(sample_dir, folder)
        if not os.path.isdir(d):
            report["faults"].append(f"the sample has no {folder}/ folder")
            continue
        for fn in sorted(os.listdir(d)):
            rel = f"{folder}/{fn}"
            with open(os.path.join(d, fn), "rb") as h:
                digest = hashlib.sha256(h.read()).hexdigest()
            match = [k for k in sums if k == rel or k == fn or k.endswith("/" + rel)]
            if not match:
                report["faults"].append(f"{rel} is not in the note")
            elif sums[match[0]] != digest:
                report["faults"].append(f"{rel}: its sha256 departs from the note's")
            seen.update(match)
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
    for k in sums:
        if k not in seen:
            report["faults"].append(f"the note lists {k}, which the sample does not hold")
    report["ok"] = not report["faults"]
    return report


# ---------------------------------------------------------------------- judging
def _entries(folder, run, keys):
    return {k: folder.entries.get((run, k)) for k in keys}


def evaluate_family(fam, folder, ref, consts, keys=FIRST_KEYS, only=None):
    results = {}
    main = main_judged(fam)
    judged = [n for n, r in fam.runs.items() if r["role"] == "judged"]
    q18 = ruling("Q18")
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
    uncertain = False
    if run == ZERO_RATE_RUN and sets and "zero loss" not in sets:
        uncertain = True  # Q19: D rate0's non-R_s readouts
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


def judge(spec_dir, refs_dir, tables_dir, retry_dir=None, invented=False, sample_notes=()):
    inp_path = os.path.join(refs_dir, "invented_inputs.json") if invented else os.path.join(spec_dir, "inputs.json")
    inputs, raw = load_inputs(inp_path)
    consts_note = notes.read_constants(spec_dir)
    refused_hashes = []
    for note in sample_notes:
        sums, _ = read_sample_note(note)
        refused_hashes += list(sums.values())
    record = {"inputs": os.path.basename(inp_path), "constants": {"note": consts_note.path,
                                                                 "faults": consts_note.faults},
              "families": {}, "plants": {}, "controls": {}, "open_questions": {
                  q: v[1] for q, v in RULINGS.items() if v[0] is None}, "to_confirm": TO_CONFIRM}
    first = read_table_folder(tables_dir, inputs, refused_hashes=refused_hashes)
    record["table"] = {"notes": first.notes, "file_faults": first.file_faults, "missing": sorted(first.missing),
                       "ignored": first.ignored, "unregistered": first.unregistered}
    all_results, plant_results = {}, {}
    for f in FAMILIES:
        fam = Family(f, inputs)
        consts = consts_note.for_family(f, len(fam.labels))
        ref_name = f"reference_invented_{f}.json" if invented else f"reference_{f}.json"
        ref = read_reference(os.path.join(refs_dir, ref_name), f, inputs, raw, q18=ruling("Q18"),
                             scale_tolerance=ruling("Q6"))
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
                                      refused_hashes=refused_hashes)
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
            pr = plant_scoring.score(p, fam, first, ref, consts, first_results, q18=ruling("Q18"))
            plant_results[p] = pr
            record["plants"][p] = pr.summary()
        record["families"][f] = fam_rec
    # Controls
    for ctrl, f in CONTROLS.items():
        if f not in all_results:
            record["controls"][ctrl] = {"verdict": "refused", "why": "its family was not judged"}
            continue
        fam = Family(f, inputs)
        runs = all_results[f]
        plants_f = [plant_results[p].outcome for p, d in plantdefs.PLANTS.items() if d["family"] == f]
        if ctrl != "d":
            v = verdict_of([r.final() for r in runs.values()], plants_f)
            if f in first.capped_families and v == "pass":
                v = "inconclusive"
            record["controls"][ctrl] = {"verdict": v}
            continue
        subs = {"zero loss": {"plants": ["Pd1", "Pd2"]}, "two loss routes": {"plants": ["Pd3", "Pd4", "Pd5"]},
                "constant stock": {"plants": ["Pd6"]}}
        for s in subs.values():
            s.update({"fails": [], "inconclusive": [], "held": [], "refused": []})
        for n, r in runs.items():
            for crit, readout, what in r.fails:
                tag = "E4" if crit == "E4" else readout
                sets, unc = subcontrol_of(fam, n, tag)
                for s in sets:
                    subs[s]["fails"].append(f"{n}: {crit} {readout}")
                if unc:
                    for s in ({"zero loss", "two loss routes", "constant stock"} - sets):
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
        for name, s in subs.items():
            po = [plant_results[p].outcome for p in s["plants"]]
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
        vs = [s["verdict"] for s in subs.values()]
        v = "fail" if "fail" in vs else ("pass" if all(x == "pass" for x in vs) else
                                         ("held" if "held" in vs else "inconclusive"))
        if f in first.capped_families and v == "pass":
            v = "inconclusive"
        record["controls"]["d"] = {"verdict": v, "sub_controls": subs}
    vs = [record["controls"][c]["verdict"] for c in CONTROLS]
    v = "fail" if "fail" in vs else ("pass" if all(x == "pass" for x in vs) else
                                     ("held" if "held" in vs else "inconclusive"))
    if consts_note.refused and v == "pass":
        v = "inconclusive"
    record["verdict"] = v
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
    a.add_argument("--out")
    b = sub.add_parser("sample")
    b.add_argument("--spec", required=True)
    b.add_argument("--sample", required=True)
    b.add_argument("--note", required=True)
    b.add_argument("--out")
    c = sub.add_parser("judge")
    c.add_argument("--spec", required=True)
    c.add_argument("--references", required=True)
    c.add_argument("--tables", required=True)
    c.add_argument("--retry")
    c.add_argument("--invented", action="store_true")
    c.add_argument("--sample-note", action="append", default=[])
    c.add_argument("--out")
    args = ap.parse_args(argv)
    if args.cmd == "c0-references":
        out = c0_references(args.spec, args.references)
    elif args.cmd == "sample":
        out = sample_check(args.spec, args.sample, args.note)
    else:
        out = judge(args.spec, args.references, args.tables, args.retry, args.invented, args.sample_note)
    text = json.dumps(_jsonable(out), indent=1, sort_keys=True)
    if args.out:
        with open(args.out, "w") as h:
            h.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
