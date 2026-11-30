"""FR-38 v3's format sample (TABLE.md §6; amendment 1, item 5): the builder's own table code, run
on invented worlds (CRITERIA.md §9), with every number replaced by a meaningless one of the same
type, and a README listing every key and type to the leaf.

**What it covers** (TABLE.md §6):
- a completed entry of each family, labelled (`A`, `C`, `D` at every rung);
- a twin of each family; `A reordered`; the restart's two parts;
- a plant of each kind: world data (`Pa1`, `Pd1`) and patch (the other eight);
- a refused entry of each kind: `definition`, `domain`, `check` and `harness`;
- the retry's folder.

**Its own worlds and runs, so that it regenerates from the code alone** (TABLE.md §6: the lead
regenerates it at the registration's head):
- `short_inputs` writes the sample's inputs from the builder's invented file. They keep every shape,
  with each family's timing scaled to a 1200 s horizon and 60 s outputs. A's windows are 120–360 s
  and 720–960 s, its event 600 s and its checkpoint 960 s; C's and D's windows are scaled in step.
- JOBS runs every entry above, one process each, in two queues (QUEUES), a restart's part 2 after
  its part 1.
- The four refused entries are each made by one change in their own process:
  - `definition`: an unknown key in the polymerisation's first chain, refused at parse;
  - `domain`: family D's M2 start at cell_0 raised to 0.1 mM, so that `deg_R_b`'s affinity y lies
    above −1, which the engine's stepper refuses;
  - `check`: the polymerisation's own ledgers at a zero bound, which the engine's ledger check
    stops at the first row whose residual is not exactly zero;
  - `harness`: the exporter raising after the run.

  Their names are registered runs' at keys the sample does not otherwise fill: `D unlabelled` at
  2 and 1 s, and `C unlabelled` at 2 and 1 s.

**The scrub** (FR-38 v2's method): every number of the tables is replaced, in walk order, by a
fresh one of its own type, counting up from 10¹² (integers) or 2 × 10¹² + 0.5 (floats). Each value
is one that no source holds: no number of the records, of any registered definition at any step,
or of the spec folder's literals. Each table is written with its keys sorted. Each refusal's
message has its numbers replaced by `<number>`, and each `record` path is cut to its part under
the sample's work folder. A written table that still holds a source's number is refused.

python -m validation.gene_regulation.fr38_v3.format_sample short-inputs --invented FILE --out FILE
python -m validation.gene_regulation.fr38_v3.format_sample run-job --inputs FILE --job N --work DIR
python -m validation.gene_regulation.fr38_v3.format_sample assemble --inputs FILE --registered FILE
    --work DIR --out DIR --spec DIR
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

from validation.gene_regulation.fr38_v3 import campaign, worlds

H, RETRY = "0.5", "0.25"
JOBS = (  # (run, key, retry, fault): the sample's own runs (module docstring), in queue order.
    *(("A", key, False, None) for key in ("2.0", "1.0", "0.5")),
    ("A reordered", H, False, None),
    ("A unlabelled", H, False, None),
    ("A restart", "part 1", False, None),
    ("A restart", "part 2", False, None),
    *((name, H, False, None) for name in ("Pa1", "Pa2", "Pa3", "Pa4")),
    ("Pa5", "part 1", False, None),
    ("Pa5", "part 2", False, None),
    ("A", RETRY, True, None),
    ("A restart", "part 1", True, None),
    ("A restart", "part 2", True, None),
    *(("C", key, False, None) for key in ("2.0", "1.0", "0.5")),
    ("C unlabelled", H, False, None),
    *((name, H, False, None) for name in ("Pc1", "Pc2", "Pc4")),
    *(("D", key, False, None) for key in ("2.0", "1.0", "0.5")),
    ("D rate0", H, False, None),
    ("D unlabelled", H, False, None),
    *((name, H, False, None) for name in ("Pd1", "Pd5")),
    ("D unlabelled", "2.0", False, "definition"),
    ("D unlabelled", "1.0", False, "domain"),
    ("C unlabelled", "2.0", False, "check"),
    ("C unlabelled", "1.0", False, "harness"),
    ("C", RETRY, True, None),
    ("D", RETRY, True, None),
)
FIRST_OF_SECOND_QUEUE = 16  # Family A's jobs in one queue, C's and D's in the other.
QUEUES = (tuple(range(FIRST_OF_SECOND_QUEUE)), tuple(range(FIRST_OF_SECOND_QUEUE, len(JOBS))))
SHORT = dict(horizon_s=1200.0, output_every_s=60.0, event_s=600.0, checkpoint_s=960.0)
A_WINDOWS = {"w1": (120.0, 360.0), "w2": (720.0, 960.0)}
DOMAIN_M2_MM = 0.1  # D's M2 at cell_0: deg_R_b's y about +1.4, above the domain's −1.
INT_BASE = 10**12
FLOAT_BASE = 2.0e12 + 0.5
LITERAL = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![\w.])")
NUMBER_IN_TEXT = re.compile(r"(?<![\w.@])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![\w.])")


# ------------------------------------------------------------------ the sample's own runs


def _fault(fault):
    """Install one job's change in this process (module docstring)."""
    if fault is None:
        return
    if fault == "harness":
        from validation.gene_regulation import world_readouts

        def readouts(*args, **kwargs):
            raise RuntimeError("the format sample's harness refusal: the exporter raised")

        world_readouts.readouts = readouts
        return
    original = worlds.definition

    def definition(inputs, name, step, part=None):
        raw = original(inputs, name, step, part)
        poly = next(o for o in raw["model"]["operators"] if o["law"] == worlds.POLY)
        if fault == "definition":
            poly["chains"][0]["fr38_v3_sample_unknown_key"] = 1
        elif fault == "domain":
            cell = next(c for c in raw["model"]["cells"] if c["id"] == "cell_0")
            cell["initial_amount_fmol"]["M2"] = DOMAIN_M2_MM * float(cell["volume_pL"])
        elif fault == "check":
            pass  # The check's change is the operator's ledger bound, installed below.
        else:
            raise ValueError(f"no fault {fault!r}")
        return raw

    worlds.definition = definition
    if fault == "check":  # The polymerisation's own ledgers at a zero bound: the engine stops the
        # first row whose residual is not exactly zero, by its own ledger check.
        from cells.operators import OPERATORS

        kind = type(OPERATORS[worlds.POLY])
        kind.own_bounds = lambda self, magnitudes, steps: tuple(0.0 * m for m in magnitudes)


def short_inputs(invented, out):
    """The sample's inputs (module docstring) from the builder's invented file."""
    inputs, _, _ = worlds.load(invented)
    for family, b in inputs["families"].items():
        scale = SHORT["horizon_s"] / b["grid"]["horizon_s"]
        b["grid"].update(
            horizon_s=SHORT["horizon_s"],
            output_every_s=SHORT["output_every_s"],
            outputs=int(SHORT["horizon_s"] / SHORT["output_every_s"]) + 1,
        )
        for name, w in b["windows"].items():
            bounds = (
                A_WINDOWS[name]
                if family == "A"
                else tuple(120.0 * round(x * scale / 120.0) for x in (w["from_s"], w["to_s"]))
            )
            w["from_s"], w["to_s"] = bounds
        for r in b["replacements"]:
            r["time_s"] = SHORT["event_s"]
        if b.get("restart"):
            b["restart"]["checkpoint_s"] = SHORT["checkpoint_s"]
    for run in inputs["runs"]:
        if run["name"] == "Pa1":
            (w1, w2) = (A_WINDOWS["w1"], A_WINDOWS["w2"])
            label = "cell_0-g0-tx_a"
            run["change"]["schedule"] = [
                dict(label=label, time=0.0),
                dict(label=f"{label}-w1", time=w1[0]),
                dict(label=label, time=w1[1]),
                dict(label=f"{label}-w2", time=w2[0]),
                dict(label=label, time=w2[1]),
            ]
    inputs["governs"] = (
        "the format sample's worlds (format_sample.short_inputs): never a registered world"
    )
    Path(out).write_text(json.dumps(inputs, indent=1) + "\n")
    return out


def record_folder(work, retry):
    return Path(work) / ("records-retry" if retry else "records")


def run_job(inputs, job, work):
    name, key, retry, fault = JOBS[job]
    _fault(fault)
    return campaign.run(inputs, name, key, record_folder(work, retry), retry=retry)


# ------------------------------------------------------------------ the tables


def found(inputs_path, work):
    """The (retry, run, key) whose record the sample's own runs wrote."""
    inputs, _, _ = worlds.load(inputs_path)
    out = []
    for retry in (False, True):
        for run in inputs["runs"]:
            for key in worlds.keys(inputs, run["name"], retry):
                path = campaign.record_dir(record_folder(work, retry), run["name"], key)
                if (path / "record.json").exists():
                    out.append((retry, run["name"], key))
    return out


def _numbers(x):
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return
    if isinstance(x, (int, float)):
        yield x
    elif isinstance(x, list):
        for v in x:
            yield from _numbers(v)
    elif isinstance(x, dict):
        for v in x.values():
            yield from _numbers(v)


def forbidden_numbers(work, inputs_path, registered_path, spec):
    """Every number the sample must not show, as floats (module docstring)."""
    found = set()
    for path in sorted(Path(work).rglob("*.json")):
        found.update(float(v) for v in _numbers(json.loads(path.read_text())))
    for path in (inputs_path, registered_path):
        inputs, _, _ = worlds.load(path)
        found.update(float(v) for v in _numbers(inputs))
        for retry in (False, True):
            for run in inputs["runs"]:
                for key in worlds.keys(inputs, run["name"], retry):
                    part = key if key in campaign.PARTS else None
                    step = campaign._step(inputs, run, key, retry)
                    raw = worlds.definition(inputs, run["name"], step, part)
                    found.update(float(v) for v in _numbers(raw))
    for path in sorted(Path(spec).glob("*")):
        if path.suffix in (".md", ".json"):
            for match in LITERAL.finditer(path.read_text().replace("−", "-")):
                found.add(float(match.group()))
    return found


class Scrub:
    """Every number replaced by a fresh one of its own type, in walk order (module docstring)."""

    def __init__(self, forbidden):
        self.forbidden, self.k = forbidden, 0

    def _fresh(self, original, base, kind):
        while True:
            self.k += 1
            value = kind(base + self.k)
            if float(value) not in self.forbidden and float(value) != float(original):
                return value

    def __call__(self, x):
        if isinstance(x, bool) or x is None or isinstance(x, str):
            return x
        if isinstance(x, int):
            return self._fresh(x, INT_BASE, int)
        if isinstance(x, float):
            return self._fresh(x, FLOAT_BASE, float)
        if isinstance(x, list):
            return [self(v) for v in x]
        if isinstance(x, dict):
            return {key: self(x[key]) for key in sorted(x)}
        raise TypeError(type(x))


def _cut_strings(x, work):
    """Each `record` path cut to its part under WORK, and each refusal's message with its numbers
    replaced (module docstring)."""
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            if k == "record" and isinstance(v, str):
                out[k] = str(Path(v).relative_to(work))
            elif k == "message" and isinstance(v, str):
                out[k] = NUMBER_IN_TEXT.sub("<number>", v)
            else:
                out[k] = _cut_strings(v, work)
        return out
    if isinstance(x, list):
        return [_cut_strings(v, work) for v in x]
    return x


def scrub(work, out, forbidden):
    """WORK's tables scrubbed into OUT/table and OUT/table-retry, each with its SHA256SUMS."""
    sums = {}
    for folder in ("table", "table-retry"):
        (out / folder).mkdir(parents=True, exist_ok=True)
        lines = []
        for source in sorted((Path(work) / folder).glob("table_*.json")):
            doc = _cut_strings(json.loads(source.read_text()), Path(work))
            text = json.dumps(Scrub(forbidden)(doc), sort_keys=True, indent=1) + "\n"
            left = [v for v in _numbers(json.loads(text)) if float(v) in forbidden]
            if left:
                raise RuntimeError(f"{source.name}: {len(left)} scrubbed numbers are a source's")
            target = out / folder / source.name
            target.write_text(text)
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            lines.append(f"{digest}  {source.name}")
            sums[f"{folder}/{source.name}"] = digest
        (out / folder / "SHA256SUMS").write_text("\n".join(lines) + "\n")
        sums[f"{folder}/SHA256SUMS"] = hashlib.sha256(
            (out / folder / "SHA256SUMS").read_bytes()
        ).hexdigest()
    return sums


# ------------------------------------------------------------------ the README


def _type(x):
    if x is None:
        return "null"
    if isinstance(x, bool):
        return "boolean"
    if isinstance(x, int):
        return "integer"
    if isinstance(x, float):
        return "number (a float)"
    if isinstance(x, str):
        return "string"
    if isinstance(x, list):
        return "list"
    return "object"


def _walk(x, path, paths):
    """Every path to the leaf, with the JSON types seen there: object keys by name, list elements
    as `[]`."""
    kinds = paths.setdefault(path, set())
    kinds.add(_type(x))
    if isinstance(x, dict):
        for k, v in x.items():
            _walk(v, f"{path}.{k}" if path else k, paths)
    elif isinstance(x, list):
        for v in x:
            _walk(v, f"{path}[]", paths)


def _structure(entries):
    paths = {}
    for e in entries:
        _walk(e, "", paths)
    return paths


def _block(paths, skip=()):
    lines = []
    for path in sorted(
        p
        for p in paths
        if p and not any(p == s or p.startswith(s + ".") or p.startswith(s + "[") for s in skip)
    ):
        lines.append(f"- `{path}`: {' or '.join(sorted(paths[path]))}")
    return lines


HEAD = """# FR-38 v3's format sample

The builder's own table code (`validation/gene_regulation/fr38_v3/campaign.py`, through
`validation/gene_regulation/world_readouts.py`), run on the sample's own invented worlds (the
builder's invented file, `fr38_v3/invented.py`, with every family's timing scaled to a 1200 s
horizon; CRITERIA.md §9), with every number replaced by a meaningless one of the same type
(`fr38_v3/format_sample.py`). Nothing here is a value of any world, and no number, list
length, order of keys or entries, or equality between numbers may be taken from it (TABLE.md §6).

**Made at:** its records ran at `{records}`, from a clean git worktree, not a frozen snapshot:
`source.checkout_dirty` is false in every entry, and `source.snapshot` is empty by design. TABLE.md
§6 asks no snapshot of the sample; the registered runs come from a frozen snapshot, and the lead
regenerates the sample from one at the registration tag. {cache} It was assembled at `{head}`.

## Files
"""
HOLDS = """
The lead's dated note lists each file's sha256 in `sha256sum`'s form (amendment 1, item 5).

## What each table holds

The (run, key) entries present; every other registered (run, key) is in its table's `missing`,
by TABLE.md §2:
"""
NOTES = """
The refused entries, one of each kind (TABLE.md §5), each made by one change in its own process
(the module docstring of `format_sample.py`):

- `D unlabelled` at `2.0`: `definition` (an unknown key in the polymerisation's first chain,
  refused at parse; its form is reading 4's, below);
- `D unlabelled` at `1.0`: `domain` (a loss route's affinity above −1, refused by the engine's
  domain);
- `C unlabelled` at `2.0`: `check` (the polymerisation's own ledger check, its bound set to zero);
- `C unlabelled` at `1.0`: `harness` (the exporter raised after the run).

## Notes for the reader

- **`inputs.grid.step_s`** holds the run's step (TABLE.md §3.1; amendment 1, item 13, Q3).
- **Two echo readings,** each read back from the parsed definition:
  - `inputs.exports.<id>.chain` is the one chain in the export's cell whose product is the
    exported row (the engine's export names no chain);
  - `inputs.patches.<id>.permeability` is the patch's one common value over its species'
    permeabilities (a patch whose values differ is refused by the exporter).
- **`execution`** is the parsed definition's `execution` block less `dt` and `energy_check`
  (amendment 1, item 1); null where no definition was parsed.
- **`checks`** is `{energy_check, own_ledgers}`: X2's run-level record at the end, by its ten
  named fields (never its `rows`), or null without X2; and each own-ledger operator's ledgers at
  the final state (amendment 1, item 2).
- **A refused entry has no rows:** `t` [] and `series` {} (E3; amendment 1, item 9).
- **An entry refused at parse** (reading 4): `definition` holds the declaration as submitted to the
  engine (here, its world's declaration with the one unknown key); `inputs`, `execution`,
  `energy_check` and a part 2's `restart` are null; `events` is []; `refusal.time_s` is null.
- **`restart`** on a restart's part 2: the checkpoint's `time_s` and `step_index`, and `through`,
  a string naming how it was saved and loaded.
- **`host_patch`** on a patch plant: `id`, `target` (the module attribute it replaces) and
  `change` (the run's registered change, in the inputs file's words).

## Every key and type, to the leaf

Paths join object keys with `.`; `[]` is a list's element; `<run>`, `<key>` and `<name>` stand for
the names they hold. Each family's series names are listed after its entries.
"""


CACHE = {
    True: "Its runs used the development compilation cache (`scripts/run_detached.sh --jax-cache`),"
    " which changes no result.",
    False: "Its runs were cold, with no compilation cache.",
}


def readme(out, sums, found, n_forbidden, head, records, cache=False):
    """README.md beside the tables (module docstring; TABLE.md §6)."""
    lines = HEAD.format(head=head, records=records, cache=CACHE[bool(cache)]).split("\n")
    lines += [f"- `{k}` (sha256 `{v}`)" for k, v in sorted(sums.items())]
    lines += HOLDS.split("\n")
    for retry in (False, True):
        folder = "table-retry" if retry else "table"
        mine = [(n, k) for r, n, k in found if r == retry]
        lines.append(f"- `{folder}/`: " + "; ".join(f"`{n}` at `{k}`" for n, k in mine) + ".")
    lines += NOTES.split("\n")
    tables = {p: json.loads(p.read_text()) for p in sorted(out.glob("table*/table_*.json"))}
    lines += ["### A table file's top level", ""]
    lines += _block(
        _structure([{k: v for k, v in t.items() if k != "runs"} for t in tables.values()])
    )
    entries = [e for t in tables.values() for keyed in t["runs"].values() for e in keyed.values()]
    for status in ("completed", "refused"):
        mine = [e for e in entries if e["status"] == status]
        lines += ["", f"### `runs.<run>.<key>`, a {status} entry ({len(mine)} in the sample)", ""]
        lines += _block(_structure(mine), skip=("series", "definition", "inputs"))
        lines += [f"- `series`: {'object' if mine else ''} (its names below)"]
    lines += ["", "### `runs.<run>.<key>.inputs` (TABLE.md §3.1)", ""]
    lines += _block(_structure([e["inputs"] for e in entries if e["inputs"]]))
    lines += ["", "### `runs.<run>.<key>.definition`, the engine's declaration as run", ""]
    lines += _block(_structure([e["definition"] for e in entries if e["definition"]]))
    lines += ["", "### The series, by family", ""]
    for path, t in tables.items():
        names = sorted(
            {n for keyed in t["runs"].values() for e in keyed.values() for n in e["series"]}
        )
        kinds = sorted(
            {
                _type(v)
                for keyed in t["runs"].values()
                for e in keyed.values()
                for s in e["series"].values()
                for v in s
            }
        )
        lines += [
            f"- `{path.parent.name}/{path.name}`: {len(names)} names, each a list of "
            f"{' or '.join(kinds)}:"
        ]
        lines += [f"  `{n}`" for n in names]
    lines += ["", f"The scrub kept {n_forbidden} source numbers out of the sample."]
    (out / "README.md").write_text("\n".join(lines) + "\n")
    return hashlib.sha256((out / "README.md").read_bytes()).hexdigest()


def _revisions(work):
    """The records' engine revisions, and whether every record's checkout was clean."""
    revisions, clean = set(), True
    for path in sorted(Path(work).glob("records*/**/record.json")):
        source = json.loads(path.read_text())["source"] or {}
        revisions.add(source.get("engine_revision"))
        clean &= source.get("checkout_dirty") is False
    return sorted(str(r) for r in revisions), clean


def assemble(inputs_path, registered, work, out, spec, cache=False):
    """The sample into OUT from WORK's records. It deletes nothing: WORK's tables and OUT must
    not exist yet. A written file that holds a home-folder path is refused."""
    work, out = Path(work), Path(out)
    for folder in (work / "table", work / "table-retry", out):
        if folder.exists():
            raise ValueError(f"{folder} exists: give the sample fresh folders (it deletes nothing)")
    revisions, clean = _revisions(work)
    if len(revisions) != 1 or not clean:
        raise ValueError(f"the records ran at {revisions}, clean {clean}: one clean revision only")
    present = found(inputs_path, work)
    campaign.table(inputs_path, record_folder(work, False), work / "table")
    campaign.table(inputs_path, record_folder(work, True), work / "table-retry", retry=True)
    forbidden = forbidden_numbers(work, inputs_path, registered, spec)
    out.mkdir(parents=True)
    sums = scrub(work, out, forbidden)
    import subprocess

    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=worlds.ROOT, check=True
    ).stdout.strip()
    sums["README.md"] = readme(out, sums, present, len(forbidden), head, revisions[0], cache)
    home = str(Path.home())
    held = [
        str(p.relative_to(out))
        for p in sorted(out.rglob("*"))
        if p.is_file() and home in p.read_text()
    ]
    if held:
        raise RuntimeError(f"{held} hold a home-folder path ({home})")
    listing = "".join(f"{v}  {k}\n" for k, v in sorted(sums.items()))
    (work / "SAMPLE-SHA256SUMS").write_text(listing)
    return sums


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    short = sub.add_parser("short-inputs")
    short.add_argument("--invented", required=True)
    short.add_argument("--out", required=True)
    job = sub.add_parser("run-job")
    job.add_argument("--inputs", required=True)
    job.add_argument("--job", type=int, required=True)
    job.add_argument("--work", required=True)
    asm = sub.add_parser("assemble")
    for name in ("inputs", "registered", "work", "out", "spec"):
        asm.add_argument(f"--{name}", required=True)
    asm.add_argument("--cache", action="store_true", help="the runs used the compilation cache")
    args = parser.parse_args(argv)
    if args.command == "short-inputs":
        print(short_inputs(args.invented, args.out))
    elif args.command == "run-job":
        print(run_job(args.inputs, args.job, args.work))
    else:
        print(
            json.dumps(
                assemble(args.inputs, args.registered, args.work, args.out, args.spec, args.cache),
                indent=1,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
