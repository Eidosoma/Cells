"""FR-38's second registered comparison on today's engine: its frozen builder, campaign and judge
read by translation (D371 Q7; D414).

The comparison (D381) was registered before the ID move (D345). Its builder, campaign and judge are
frozen (scripts/moves/id-rename-frozen.tsv) and keep the IDs they were written with. The shared
helper they call (validation/gene_regulation/worlds.py) and the engine's frozen_definition now
write today's IDs, so the frozen builder's definitions mix two spellings (D414). Today's engine
refuses the old spelling, and the frozen judge looks its laws up by it. This driver changes no
frozen file and keeps the engine strict.

**Two forms of every job** of the frozen campaign's plan (campaign.plan(): every run at its three
rungs, the restart's world and the plants):
- `engine(job)`: the frozen builder's definition through the committed ID table
  (validation/id_table.py), which today's engine parses;
- `registered(job)`: the same definition in the spelling it was registered with, which the
  registered records hold and the frozen judge reads.

So id_table.translate(registered(job)) == engine(job).

**The registered spelling.** The committed table gives two old spellings for each moved ID, the bare
name and the name with a `cells.` prefix, so it cannot be inverted as it stands. The comparison was
registered on 25 November 2026, before the move, when no ID had a dotted prefix. So the registered
spelling of a moved ID is its one old spelling with no dot before its `@` (registered_spelling).
An ID with none or several is refused (id_table.Ambiguous), so a later table that breaks the rule
fails closed. The driver holds no old spelling of its own.

**The runs.** `python -m validation.gene_regulation.fr38_v2_live plan | run | restart | launch |
table ...` is the frozen campaign's own command line (campaign.main), run in this process with five
names replaced for this process only (seams):
- the campaign parses engine forms (campaign.parse_spec, and the builder's own worlds._parse that
  its parse-only mode calls);
- the builder's world and plant give registered forms, so every record holds the registered
  definition;
- the launcher starts each job as this module (relaunched: the frozen launcher's one constant
  that names its own module is replaced, and nothing else changes).

P9's host patch (campaign.v0_patch) replaces the gene unit's half-step with a function of the
signature it was registered against; p9_signatures returns both signatures.

**The check** (check, parse only: no world is compiled or stepped). For every job:
- the engine form parses, with its model's initial values built;
- the registered form's digest (sha256 of its canonical JSON) is the registered campaign's
  (DIGESTS, written once by freeze from D381's records, each record's `definition` alone);
- the frozen judge's own C0 echo of SPEC.md's inputs finds no fault: check_definition, or
  plant_change_faults for a plant, on its own transcription of SPEC.md, never a reference file;
- the round trip holds.

tests/unit/test_fr38_v2_build.py runs it. `python -m validation.gene_regulation.fr38_v2_live check`
prints it, and `... freeze --records DIR` writes DIGESTS from a campaign folder.

**What it does not cover.** A record's readouts are exported by today's engine_run.py and
cohort.py, so a rerun reproduces D381's numbers only while those export the same (D414's runs
without X2 did, at 4fd3d042). smoke.py and format_sample.py, whose inputs are invented, are not
wrapped.
"""

import argparse
import hashlib
import inspect
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import FunctionType

from validation import id_table
from validation.gene_regulation.fr38_v2 import campaign, worlds

MODULE = "validation.gene_regulation.fr38_v2_live"
DIGESTS = Path(__file__).with_name("fr38_v2_live_definitions.json")
DIGESTS_KIND = "cells.fr38_v2_live.definition_digests@1"
_WORLD, _PLANT = worlds.world, worlds.plant  # The frozen builder's own, whatever the seams hold.


# ------------------------------------------------------------------ the two forms


def jobs():
    """The frozen campaign's plan: every run at its rungs, the restart and the plants."""
    return campaign.plan()


def name(job):
    """A job's name: its record's path under a campaign's records/, without the suffix."""
    path = campaign.job_path(Path(), job).relative_to("records")
    return path.with_suffix("").as_posix()


def mixed(job):
    """The frozen builder's own definition of a job, in its mixed spelling (D414)."""
    if "plant" in job:
        return _PLANT(job["plant"])
    return _WORLD(job["family"], job["run"], dt=job["dt"])


def _tokens(value, found):
    """Every ID-shaped token in JSON-like data, keys included (id_table's rule)."""
    if isinstance(value, str):
        found.update(m[1] for m in id_table.TOKEN.finditer(value))
    elif isinstance(value, dict):
        for key, item in value.items():
            _tokens(key, found)
            _tokens(item, found)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _tokens(item, found)
    return found


def registered_spelling(raw, table=None):
    """{today's ID: its registered spelling} for the moved IDs in `raw`: the one old spelling of
    `table` (the committed one by default) that maps to it with no dot before its '@' (module
    docstring). Refused (id_table.Ambiguous) where a moved ID has none or several."""
    table = id_table.renamed() if table is None else table
    olds = {}
    for old, new in table.items():
        olds.setdefault(new, []).append(old)
    out, faults = {}, []
    for new in sorted(_tokens(raw, set()) & set(olds)):
        bare = sorted(old for old in olds[new] if "." not in old.split("@")[0])
        if len(bare) == 1:
            out[new] = bare[0]
        else:
            faults.append(f"{new} has {len(bare)} old spellings with no prefix ({bare})")
    if faults:
        raise id_table.Ambiguous(f"no one registered spelling: {'; '.join(faults)}")
    return out


def registered_form(raw, table=None):
    """A frozen definition in the registered spelling (registered_spelling); the input is never
    changed."""
    return id_table.translate(raw, registered_spelling(raw, table))


def engine_form(raw):
    """A frozen definition in today's spelling, by the committed table."""
    return id_table.translate(raw)


def registered(job):
    return registered_form(mixed(job))


def engine(job):
    return engine_form(mixed(job))


def digest(definition):
    """sha256 of a definition's canonical JSON: sorted keys, fixed separators and floats by repr,
    so that an integer and a float differ. NumPy scalars are written as floats, as the campaign
    writes its records."""
    text = json.dumps(definition, sort_keys=True, separators=(",", ":"), default=float)
    return hashlib.sha256(text.encode()).hexdigest()


def digests():
    """{job name: the registered definition's digest} (DIGESTS)."""
    doc = json.loads(DIGESTS.read_text())
    if doc.get("kind") != DIGESTS_KIND:
        raise ValueError(f"{DIGESTS}: not {DIGESTS_KIND}")
    return doc["digests"]


def freeze(records, out=DIGESTS):
    """Write DIGESTS from a campaign folder (one holding records/, as D381's does): each job's
    digest of its record's `definition`, the only key read. Returns the number of rows."""
    rows = {}
    for job in jobs():
        record = json.loads(campaign.job_path(records, job).read_text())
        rows[name(job)] = digest(record["definition"])
    doc = dict(
        kind=DIGESTS_KIND,
        source=dict(campaign=str(records), decision="D381", key="definition"),
        form="sha256 of the canonical JSON: sorted keys, separators ',' and ':', floats by repr",
        digests=rows,
    )
    Path(out).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return len(rows)


# ------------------------------------------------------------------ the check (parse only)


def parse(definition):
    """Parse a definition and build its model's initial values; nothing is compiled or run."""
    from cells.definitions.specs import parse_spec
    from cells.registry.models import get_model

    spec = parse_spec(definition)
    get_model(spec.model).initial_values(spec)
    return spec


def c0_faults(job, form):
    """The frozen judge's C0 echo of SPEC.md's inputs on a job's registered form, from its own
    transcription of SPEC.md (spec.spec_inputs): [] or its faults. A plant's form is held to its
    honest run's form, which may differ only by the plant's registered change."""
    from validation.gene_regulation.fr38_v2.judge import definitions, shapes, spec

    if "plant" in job:
        family, run, judged_as, _ = worlds.PLANTS[job["plant"]]
        honest = judged_as if judged_as in worlds.runs(family) else run
        against = registered(dict(family=family, run=honest, dt=worlds.H))
        plant = shapes.PLANT_OF.get(job["plant"], job["plant"])
        return definitions.plant_change_faults(plant, against, form, spec.spec_inputs(family))
    family, run = job["family"], job["run"]
    _, machine, blank, labelled = worlds._parse_run(run)
    role = "blank" if blank else "honest" if labelled else "twin"
    named = "blank" if blank else run.removesuffix(worlds.UNLABELLED)
    return definitions.check_definition(form, spec.spec_inputs(family),
                                        spec.FAMILY_PROFILE[family], named, role, machine,
                                        job["dt"])  # fmt: skip


def check(expected=None):
    """{job name: [fault, ...]} over every job of the plan (module docstring); every list is
    empty when all hold. `expected` replaces DIGESTS's rows."""
    expected = digests() if expected is None else expected
    out = {}
    for job in jobs():
        raw, faults = mixed(job), []
        form, translated = registered_form(raw), engine_form(raw)
        if id_table.translate(form) != translated:
            faults.append("the registered form does not translate to the engine form")
        got, want = digest(form), expected.get(name(job))
        if got != want:
            faults.append(f"the registered form's digest {got[:12]} is not the registered {want}")
        faults += [f"C0: {fault}" for fault in c0_faults(job, form)]
        try:
            parse(translated)
        except Exception as exc:  # A refusal is a fault of the check, named.
            faults.append(f"the engine form is refused: {type(exc).__name__}: {exc}")
        out[name(job)] = faults
    unknown = sorted(set(expected) - set(out))
    if unknown:
        out["digests"] = [f"{len(unknown)} digests name no job of the plan: {unknown[:3]}"]
    return out


def p9_signatures():
    """(the half-step P9's patch puts in place, the gene unit's own), as inspect signatures.
    P9 runs as registered only while they are equal. The patch is entered and left at once; it
    clears JAX's caches, as it does around P9's run."""
    from cells.operators.templated_polymerisation import TemplatedPolymerisation as op

    with campaign.v0_patch():
        planted = inspect.signature(op.half_step)
    return planted, inspect.signature(op.half_step)


# ------------------------------------------------------------------ the runs


def _swapped(value, old, new, found):
    if isinstance(value, str) and value == old:
        found.append(value)
        return new
    if type(value) in (tuple, frozenset):
        return type(value)(_swapped(item, old, new, found) for item in value)
    return value


def relaunched(frozen=campaign.launch):
    """The frozen launcher, starting each job as this module instead of the frozen one: the one
    constant of its code that names the frozen module is replaced, and nothing else changes (its
    logs, progress file, environment and pinning are the registered ones). Refused unless that
    constant occurs exactly once."""
    code, found = frozen.__code__, []
    constants = tuple(_swapped(c, campaign.__name__, MODULE, found) for c in code.co_consts)
    if len(found) != 1:
        raise ValueError(f"the frozen launcher names its module {len(found)} times, not once")
    return FunctionType(code.replace(co_consts=constants), frozen.__globals__, frozen.__name__,
                        frozen.__defaults__, frozen.__closure__)  # fmt: skip


@contextmanager
def seams():
    """For this process only: the frozen campaign parses engine forms, the frozen builder gives
    registered forms, and the launcher starts this module (module docstring)."""
    saved = (campaign.parse_spec, campaign.launch, worlds._parse, worlds.world, worlds.plant)
    parse_spec, frozen_parse = campaign.parse_spec, worlds._parse
    campaign.parse_spec = lambda raw: parse_spec(engine_form(raw))
    campaign.launch = relaunched(saved[1])
    worlds._parse = lambda raw: frozen_parse(engine_form(raw))
    worlds.world = lambda *a, **k: registered_form(_WORLD(*a, **k))
    worlds.plant = lambda *a, **k: registered_form(_PLANT(*a, **k))
    try:
        yield
    finally:
        campaign.parse_spec, campaign.launch, worlds._parse, worlds.world, worlds.plant = saved


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["check"]:
        faults = check()
        bad = {job: found for job, found in faults.items() if found}
        print(json.dumps(dict(jobs=len(faults), with_faults=len(bad), faults=bad), indent=1))
        return 1 if bad else 0
    if argv[:1] == ["freeze"]:
        parser = argparse.ArgumentParser(prog=f"{MODULE} freeze")
        parser.add_argument("--records", required=True, help="a campaign folder holding records/")
        parser.add_argument("--out", default=str(DIGESTS))
        args = parser.parse_args(argv[1:])
        print(f"{freeze(Path(args.records), Path(args.out))} digests written to {args.out}")
        return 0
    with seams():
        return campaign.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
