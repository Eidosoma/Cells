"""D148's round for a change to the label owner, cells.operator.neutral_arrival_labels@1: the
glue only.

Every label world is written once as JSON, one folder per world (DEFS/NAME/NAME.json), so that each
is traced in a process of its own. The checkout's existing tool reads those definitions at each
revision's snapshot: validation/fr43_part3/pair_check.py `trace` and `compare`, the four traced
programs after dead-code elimination, their constants, the bindings, and every state field at
every step of a full-recording window. A change that adds a leaf to every label world's state
names it with --new and its leaf check (zero-size, for a record of something the world does not
declare). crossrev's sets and G1's worlds hold no label world, so the gates' own steps cover them.

FR-58's L1 (groups; /mnt/workspaces/Cells/fr58-plan-20261129/PLAN.md §6.1) adds no state leaf
and six layout leaves, zero-size without groups (species_labels.GROUP_LAYOUT_FIELDS), named with
--new-layout and checked zero-size. Its stage-1 world is the labels test's, widened with FR-58's
four species and exchange, through the builder's variant with no groups, so the base parses it.

Its first use is liquid routing's first probe (FR-57; the build plan's §5.1 step 2,
/mnt/workspaces/Cells/liquid-routing-plan-20261127/PLAN.md): the contract's half-step report kind
and the owner's label_collected_fmol, zero-size without a collector, against the revision before
them. Later rounds that change the label owner reuse it.

The worlds: every world the label owner's fixtures run in the default registries, at the
fixtures' own steps and horizons, one per path the owner reads:
- fr42_*: the labels test's (tests/unit/test_neutral_arrival_labels.py): the reporters' half-steps
  and pools (stage 1), a replacing event (erratum E), a replacement beside a wash in either order,
  and stage 3's exchange and passive route;
- fr42_kinds_*, fr42_transport_*: the inner step's transfers (stage 2): the declared kinds' hook,
  a face, and the routes (tests/unit/test_neutral_labels_kinds.py and
  test_neutral_labels_transport.py);
- fr44_*: FR-44's (tests/unit/test_neutral_labels_events.py): a replacing event, the labelled wash
  twins with and without the made species, and FR-38's chase with its derived producer; and its
  step 3's sites twin (tests/unit/test_neutral_labels_sites.py);
- fr49_*: FR-49's registered labelled worlds at their registered steps (validation/fr49/worlds.py,
  worlds_bc.py and worlds_c4.py, from the registration's declared inputs): World L, C1 and C4's.
A builder that fails, or whose world declares no label owner, is reported by name, never dropped
silently. Since the wash's retirement (D437) each washed world is its router form, re-declared
through the takeover (validation/liquid_routing/retirement.py's routed): the wash's own form parses
only at a revision before it.

Usage (PYTHONPATH at a snapshot, JAX_ENABLE_X64=1, the CPUs the lead assigns):
  python -B -m validation.labels.d148_round defs DEFS   (DEFS/NAME/NAME.json and DEFS/worlds.json)
"""

import argparse
import json
import sys
from pathlib import Path

LABELS = "cells.operator.neutral_arrival_labels@1"


def _fr42():
    from tests.unit import test_neutral_arrival_labels as nal

    return {
        # Without FR-58's groups, which the base refuses: the head's world, its groups dropped.
        "fr42_stage1_reporters": lambda: nal.labelled(nal.world(), groups=False),
        "fr42_replaced": nal.replaced_world,
        "fr42_replaced_then_washed": lambda: nal.replaced_and_washed(False),
        "fr42_washed_then_replaced": lambda: nal.replaced_and_washed(True),
        "fr42_stage3_exchange": lambda: nal.stage_three_world("exchange"),
        "fr42_stage3_passive": lambda: nal.stage_three_world("passive"),
    }


def _inner():
    from tests.unit import test_neutral_labels_kinds as kinds
    from tests.unit import test_neutral_labels_transport as transport

    return {  # The kinds test's routes_world is its unlabelled host side, so it is not here.
        "fr42_kinds_world": kinds.kinds_world,
        "fr42_kinds_face": kinds.face_world,
        "fr42_transport_routes": transport.routes_world,
    }


def _fr44():
    from tests.unit import test_neutral_labels_events as events
    from tests.unit import test_neutral_labels_sites as sites
    from validation.liquid_routing.retirement import routed

    return {
        "fr44_replaced": events.replaced_world,
        "fr44_washed_made": lambda: routed(events.washed_world(True, made=True)),
        "fr44_washed": lambda: routed(events.washed_world(True, made=False)),
        "fr44_chase_derived": lambda: events.chase("derived"),
        "fr44_sites": lambda: routed(sites.sited_world(True)),
    }


def _fr49():
    from validation import id_table
    from validation.fr49 import worlds, worlds_bc, worlds_c4
    from validation.liquid_routing.retirement import routed

    return {  # World L's tagged builder keeps the old IDs, translated at the parse (D371 Q7).
        "fr49_world_l": lambda: id_table.translate(worlds.world_l(labelled=True)),
        "fr49_c1": lambda: routed(worlds_bc.world_c1()),
        "fr49_c4": lambda: routed(worlds_c4.world_c4()),
    }


def builders():
    """{name: a builder of its raw definition}, every family's (the module docstring)."""
    return {**_fr42(), **_inner(), **_fr44(), **_fr49()}


def defs(out):
    """Write each world's definition as DEFS/NAME/NAME.json (sorted keys) and DEFS/worlds.json, the
    names written and every builder that failed with its error; exit 1 when any failed."""
    from cells.definitions.specs import parse_spec

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    written, failed = {}, {}
    for name, build in builders().items():
        try:
            raw = build()
            text = json.dumps(raw, sort_keys=True)
            parse_spec(json.loads(text))  # The definition as the trace reads it parses.
            laws = [block["law"] for block in raw["model"].get("operators", [])]
            if LABELS not in laws:
                raise ValueError("not a label world: it declares no label owner")
        except Exception as error:  # Reported by name, never dropped silently.
            failed[name] = f"{type(error).__name__}: {error}"[:400]
            continue
        folder = out / name
        folder.mkdir(exist_ok=True)
        (folder / f"{name}.json").write_text(text)
        written[name] = round(raw["experiment"]["end_time"] / raw["execution"]["dt"])
    (out / "worlds.json").write_text(json.dumps(dict(steps=written, failed=failed), indent=1))
    print(len(written), "worlds:", " ".join(sorted(written)))
    for name, why in failed.items():
        print("FAILED", name, why)
    return 1 if failed else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("defs").add_argument("out")
    args = parser.parse_args(argv)
    return defs(args.out)


if __name__ == "__main__":
    sys.exit(main())
