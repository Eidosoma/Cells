"""D453's round for the closing rule of one-way amounts ("larger, clamped",
numerics/one_way_split.close_one_way): the glue, and the pass rule for changed worlds, written into
this script before the round runs (D453).

**The worlds,** each written once as JSON at the head (`defs`), one folder per world, read by both
revisions:
- `kinds/`: the 13 kinds' worlds (validation/rotary_load/d148_round.builders);
- `labels/`: the 17 label worlds (validation/labels/d148_round.builders);
- `fr38v3/`: FR-38 v3's nine invented definitions (FR38_DEFS, the carry-over check's: per family
  the honest run, its unlabelled twin and one plant), copied as they are, with their BUILT.json.

**The trace** (`trace DEFS SET NAME OUT`, one world in a process of its own, PYTHONPATH at a
revision's snapshot): validation/fr43_part3/pair_check.trace into OUT/SET/NAME. That is the four
programs with their eliminated texts and constants, the bindings, and every state field at every
step of a full-recording window. A patch plant of FR-38 v3 has its patch installed first, in that
process only (validation/gene_regulation/fr38_v3/plants.apply), as the carry-over check did.

**The judgement** (`judge BASE HEAD OUT_JSON`), per world:
- **identical:** every program's eliminated text and constants, every binding, and every state
  field at every step, bit for bit (pair_check's identity);
- **changed in its programs only:** the fields are bit for bit and the bindings equal, but a
  program differs. It passes where it keeps records or labels, since the closure's program changed
  while its values did not; a world with neither fails (D148's identity covers its programs);
- **changed in its fields:** it passes only if it keeps one-way records (RECORDS) or a label owner
  (the `label_*` fields), its bindings are equal, and D453's rule holds at every row:
  1. every state field other than the records and the `label_*` fields is bit for bit, and so are
     the gap fields (GAPS);
  2. forward - reverse meets the net as today: FR-50's closure (registration §1),
     |F - B - (net - net0)| <= 2.5 eps n (F + B + |net| + |net0|), n the steps so far, at every
     row of the head, on every pair that records;
  3. each record lies within the recorded gap of its base value:
     |x_head - x_base| <= (r + 4 n u)(F_base + B_base) at every row, with r the pair's gap field
     there. r is the running maximum of |g| / max(F_t + B_t, |g|), so the steps' |g| sum to at
     most r times the uncorrected amounts' sum, which F_base + B_base bounds. The two rules differ
     by at most |g| a step, and 4 n u allows their different roundings over n steps;
  4. label closure and the partition hold at every row of the head:
     - `label_closure_relative` is at most max(64 eps, the base's value at that row);
     - every share in `label_share` and `label_outside_share` is finite and in [0, 1] wherever the
       base's is;
     - each node's sum is within SHARE_ULPS eps of 1 wherever the base's is.

  A changed world with neither records nor labels fails: D148's identity applies to it. A world
  with @3's own records (one_way_forward_fmol) and changed fields fails closed, since this script
  does not map those pairs to their nets.

The verdict is a pass when every world passes and no world is missing on either side.

Usage (JAX_ENABLE_X64=1, JAX_PLATFORMS=cpu):
  python -B -m validation.fr50.d453_round defs DEFS                         (PYTHONPATH at the head)
  python -B HEAD_SNAP/validation/fr50/d453_round.py trace DEFS SET NAME OUT (PYTHONPATH at a snapshot; by path so base works)
  python -B -m validation.fr50.d453_round judge BASE HEAD OUT_JSON
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

FR38_DEFS = Path("/mnt/workspaces/Cells/fr38-v3-build-20261129/carry/defs")
SETS = ("kinds", "labels", "fr38v3")
EPS = 2.0**-52
U = 2.0**-53
SHARE_ULPS = 128  # numerics/label_shares.SHARE_ULPS, the domain's allowance on a row's sum.
CLOSURE_FLOOR = 64 * EPS  # The label tests' rounding bound on label_closure_relative.
# (forward, backward, gap, net field, the net's reduction to the record's shape, the layout's mask).
RECORDS = (
    ("passive_inward_fmol", "passive_outward_fmol", "passive_one_way_gap_relative",
     "passive_transferred", "species_sum", "passive_one_way"),
    ("transporter_forward_fmol", "transporter_backward_fmol", "transporter_one_way_gap_relative",
     "transporter_cycles", None, "transporter_one_way"),
    ("cycle_forward_fmol", "cycle_backward_fmol", "cycle_one_way_gap_relative", "cycle_count", None,
     "cycle_one_way"),
)  # fmt: skip
OWN = ("one_way_forward_fmol", "one_way_backward_fmol", "one_way_gap_relative")
GAPS = tuple(r[2] for r in RECORDS) + (OWN[2],)
RECORD_FIELDS = tuple(f for r in RECORDS for f in r[:2]) + OWN[:2]
KINDS = ("checked_step", "rhs", "device_checks", "device_checks_margins")


# ------------------------------------------------------------------ the worlds


def defs(out):
    """Write every world as DEFS/SET/NAME/NAME.json and DEFS/worlds.json (the names written, each
    world's steps, and every builder that failed, reported by name); exit 1 when any failed."""
    from cells.definitions.specs import parse_spec
    from validation.labels import d148_round as labels_round
    from validation.rotary_load import d148_round as kinds_round

    out = Path(out)
    report = {s: dict(steps={}, failed={}) for s in SETS}
    for set_name, builders in (
        ("kinds", kinds_round.builders()),
        ("labels", labels_round.builders()),
    ):
        for name, build in builders.items():
            try:
                raw = build()
                text = json.dumps(raw, sort_keys=True)
                parse_spec(json.loads(text))
            except Exception as error:  # Reported by name, never dropped silently.
                report[set_name]["failed"][name] = f"{type(error).__name__}: {error}"[:400]
                continue
            folder = out / set_name / name
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{name}.json").write_text(text)
            report[set_name]["steps"][name] = round(
                raw["experiment"]["end_time"] / raw["execution"]["dt"]
            )
    built = json.loads((FR38_DEFS / "BUILT.json").read_text())
    (out / "fr38v3").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(FR38_DEFS / "BUILT.json", out / "fr38v3" / "BUILT.json")
    for world in built["worlds"]:
        slug = world.replace(" ", "-")
        source = FR38_DEFS / slug / f"{slug}.json"
        try:
            raw = json.loads(source.read_text())
            parse_spec(raw)
        except Exception as error:
            report["fr38v3"]["failed"][slug] = f"{type(error).__name__}: {error}"[:400]
            continue
        (out / "fr38v3" / slug).mkdir(exist_ok=True)
        shutil.copyfile(source, out / "fr38v3" / slug / f"{slug}.json")
        report["fr38v3"]["steps"][slug] = round(
            raw["experiment"]["end_time"] / raw["execution"]["dt"]
        )
    (out / "worlds.json").write_text(json.dumps(report, indent=1))
    for set_name, r in report.items():
        print(set_name, len(r["steps"]), "worlds:", " ".join(sorted(r["steps"])))
        for name, why in r["failed"].items():
            print("FAILED", set_name, name, why)
    return 1 if any(r["failed"] for r in report.values()) else 0


def trace(defs_dir, set_name, name, out):
    """One world, traced by pair_check into OUT/SET/NAME (an FR-38 v3 patch plant patched first)."""
    from validation.fr43_part3 import pair_check

    folder = Path(defs_dir) / set_name / name
    if set_name == "fr38v3":
        from cells.definitions.specs import parse_spec
        from validation.gene_regulation.fr38_v3 import plants, worlds

        built = json.loads((Path(defs_dir) / "fr38v3" / "BUILT.json").read_text())
        world = {w.replace(" ", "-"): w for w in built["worlds"]}[name]
        if world in plants.CHANGES:  # A patch plant: its patch first, in this process only.
            raw = json.loads((folder / f"{name}.json").read_text())
            inputs, _, _ = worlds.load(built["inputs"])
            change = worlds.run_of(inputs, world)["change"]["change"]
            print("patched:", plants.apply(world, None, parse_spec(raw), change), flush=True)
    pair_check.trace(folder, Path(out) / set_name / name, [])
    return 0


# ------------------------------------------------------------------ the judgement


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _programs(base, head, name):
    """[program file that differs]: each program's eliminated text, constants and full text."""
    out = []
    for kind in KINDS:
        for suffix in ("dce.txt", "consts.json", "txt"):
            if (base / f"{name}.{kind}.{suffix}").read_bytes() != (
                head / f"{name}.{kind}.{suffix}"
            ).read_bytes():
                out.append(f"{kind}.{suffix}")
    return out


def _bindings(base, head, name):
    """[binding that differs or is on one side only], and the head's bindings (with the masks)."""
    b, h = np.load(base / f"{name}.bindings.npz"), np.load(head / f"{name}.bindings.npz")
    keys = sorted(set(b.files) | set(h.files))
    return [k for k in keys if k not in b.files or k not in h.files or not _same(b[k], h[k])], h


def _steps(rows):
    """n, the steps so far at each row, shaped to broadcast against a field's [row, ...] array."""
    return np.arange(rows[rows.files[0]].shape[0], dtype=np.float64)


def _broadcast(n, like):
    return n.reshape((-1,) + (1,) * (like.ndim - 1))


def _records(br, hr, bindings, why, measured):
    """Rules 2 and 3 on every kinds' record pair present."""
    for forward, backward, gap, net_name, reduce, mask_name in RECORDS:
        if forward not in hr.files:
            continue
        fh, bh, fb, bb, r = hr[forward], hr[backward], br[forward], br[backward], br[gap]
        net = hr[net_name].sum(axis=1) if reduce == "species_sum" else hr[net_name]
        if net.shape != fh.shape:
            why.append(f"{forward}: its net {net_name} has shape {net.shape}, not {fh.shape}")
            continue
        key = f"layout.{mask_name}"
        if key in bindings.files:
            mask = np.asarray(bindings[key], dtype=bool)
            mask = np.broadcast_to(
                mask if mask.ndim == fh.ndim - 1 else mask[None, :], fh.shape[1:]
            )
        else:  # A record that never moves keeps zeros, whatever the net (fails closed otherwise).
            mask = np.any(fh != 0, axis=0) | np.any(bh != 0, axis=0)
        n = _broadcast(_steps(hr), fh)
        net0 = net[:1]
        residual = np.abs(fh - bh - (net - net0))
        bound = 2.5 * EPS * n * (fh + bh + np.abs(net) + np.abs(net0))
        over = (residual > bound) & mask[None]
        ratio = np.where(mask[None] & (bound > 0), residual / np.where(bound > 0, bound, 1.0), 0.0)
        measured[f"{forward}: FR-50 closure, worst residual / bound"] = float(
            ratio.max(initial=0.0)
        )
        if over.any():
            count = int(over.sum())
            why.append(f"{forward}/{backward}: forward - reverse misses the net at {count} entries")
        allowed = (r + 4 * n * U) * (fb + bb)
        for name, h, b in ((forward, fh, fb), (backward, bh, bb)):
            moved = np.abs(h - b)
            margin = np.where(
                allowed > 0,
                moved / np.where(allowed > 0, allowed, 1.0),
                np.where(moved > 0, np.inf, 0.0),
            )
            measured[f"{name}: worst |head - base| / ((r + 4 n u)(F + B))"] = float(
                margin.max(initial=0.0)
            )
            measured[f"{name}: worst |head - base| / |base|"] = float(
                np.max(
                    np.where(np.abs(b) > 0, moved / np.where(np.abs(b) > 0, np.abs(b), 1.0), 0.0),
                    initial=0.0,
                )
            )
            if (moved > allowed).any():
                count = int((moved > allowed).sum())
                why.append(f"{name}: outside the recorded gap of its base at {count} entries")


def _labels(br, hr, why, measured):
    """Rule 4: the label closure and the partition, at every row of the head."""
    if "label_closure_relative" in hr.files:
        h, b = hr["label_closure_relative"], br["label_closure_relative"]
        worst = float(np.max(h, initial=0.0))
        measured["label_closure_relative: head's worst / 64 eps"] = worst / CLOSURE_FLOOR
        if (h > np.maximum(CLOSURE_FLOOR, b)).any():
            why.append("label_closure_relative above max(64 eps, the base's)")
    for name in ("label_share", "label_outside_share"):
        if name not in hr.files or hr[name].size == 0:
            continue
        h, b = hr[name], br[name]
        sound_b = np.isfinite(b) & (b >= 0) & (b <= 1)
        sound_h = np.isfinite(h) & (h >= 0) & (h <= 1)
        if (sound_b & ~sound_h).any():
            why.append(f"{name}: a share outside [0, 1] or not finite where the base's is sound")
        tol = SHARE_ULPS * EPS
        sum_b, sum_h = np.abs(b.sum(axis=2) - 1.0), np.abs(h.sum(axis=2) - 1.0)
        measured[f"{name}: worst |sum - 1| / eps (head)"] = float(np.max(sum_h, initial=0.0)) / EPS
        if ((sum_b <= tol) & (sum_h > tol)).any():
            why.append(f"{name}: a node's shares sum away from 1 where the base's do not")


def _world(base, head, name):
    """One world's class and verdict (the module docstring)."""
    programs = _programs(base, head, name)
    bindings, head_bindings = _bindings(base, head, name)
    br, hr = np.load(base / f"{name}.rows.npz"), np.load(head / f"{name}.rows.npz")
    fields = sorted(set(br.files) | set(hr.files))
    moved = [f for f in fields if f not in br.files or f not in hr.files or not _same(br[f], hr[f])]
    out = dict(steps=int(hr[hr.files[0]].shape[0]), programs_differ=programs,
               bindings_differ=bindings, fields_moved=moved)  # fmt: skip
    why, measured = [], {}
    if bindings:
        why.append(f"bindings differ: {bindings}")
    has_records = any(f in hr.files for f in RECORD_FIELDS)
    has_labels = any(f.startswith("label_") for f in hr.files)
    if not moved:
        out["class"] = "identical" if not programs else "changed: programs only"
        if programs and not (has_records or has_labels):
            why.append(
                "its programs changed, and it keeps neither records nor labels (D148's identity)"
            )
    else:
        out["class"] = "changed: fields"
        if not (has_records or has_labels):
            why.append(
                "its fields moved, and it keeps neither records nor labels (D148's identity)"
            )
        allowed = set(RECORD_FIELDS) | {f for f in fields if f.startswith("label_")}
        others = [f for f in moved if f not in allowed]
        if others:
            why.append(f"rule 1: fields other than the records and labels moved: {others}")
        if any(f in moved for f in OWN):
            why.append(
                "@3's own records moved: this script does not map their pairs (fails closed)"
            )
        _records(br, hr, head_bindings, why, measured)
        _labels(br, hr, why, measured)
        for f in moved:
            if (
                f in br.files
                and f in hr.files
                and br[f].shape == hr[f].shape
                and br[f].dtype.kind == "f"
            ):
                d = np.abs(hr[f] - br[f])
                measured[f"{f}: max |head - base|"] = float(np.max(d, initial=0.0))
    out.update(measured=measured, why=why, passed=not why)
    return out


def judge(base, head, out_json):
    """Every world's class and verdict, and the round's verdict (the module docstring)."""
    base, head = Path(base), Path(head)
    found = {}
    for root, side in ((base, "base"), (head, "head")):
        for trace in root.glob("*/*/trace.json"):
            found.setdefault((trace.parent.parent.name, trace.parent.name), set()).add(side)
    per, faults = {}, []
    for set_name, name in sorted(found):
        key = f"{set_name}/{name}"
        if found[(set_name, name)] != {"base", "head"}:
            per[key] = dict(cls="missing", passed=False)
            faults.append(f"{key}: traced on one side only")
            continue
        r = _world(base / set_name / name, head / set_name / name, name)
        per[key] = r
        if not r["passed"]:
            faults.append(f"{key}: {'; '.join(r['why'])}")
    classes = {}
    for key, r in per.items():
        classes.setdefault(r.get("class", r.get("cls")), []).append(key)
    verdict = dict(worlds=len(per), verdict="pass" if not faults else "FAIL", faults=faults,
                   classes={k: sorted(v) for k, v in classes.items()}, per_world=per)  # fmt: skip
    Path(out_json).write_text(json.dumps(verdict, indent=1))
    print(
        verdict["verdict"], len(per), "worlds;", {k: len(v) for k, v in verdict["classes"].items()}
    )
    for fault in faults:
        print("FAULT", fault)
    return 0 if not faults else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("defs").add_argument("out")
    t = sub.add_parser("trace")
    for arg in ("defs", "set_name", "name", "out"):
        t.add_argument(arg)
    j = sub.add_parser("judge")
    for arg in ("base", "head", "out_json"):
        j.add_argument(arg)
    args = parser.parse_args(argv)
    if args.command == "defs":
        return defs(args.out)
    if args.command == "trace":
        return trace(args.defs, args.set_name, args.name, args.out)
    return judge(args.base, args.head, args.out_json)


if __name__ == "__main__":
    sys.exit(main())
