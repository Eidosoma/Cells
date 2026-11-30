"""Bright amounts per region, from a run's saved columns (FR-66, D430 Q1 (b);
docs/FLUORESCENCE_READER_DESIGN.md §4.2).

**The selection** is one labelled species and one or more of its labels, each named once. At each
node and observed row, the bright amount is the sum over those labels of the species' amount there
times the label's share (FR-42's neutral labels: the label owner carries each label's share across
every mover it admits). A region's bright amount is the sum over its nodes, never its total times
a mean share. Each region's sum is math.fsum of its products over its nodes and labels. For a
region of one node and one label, that is the product itself, which equals FR-33's `label_nodes`
bit for bit. `label_nodes` stays in validation/ as the independent check.

**What it reads.** The run's saved columns, named as the shared output paths save them
(records/io.write_run), for instance np.load of a run's trajectory.npz:
- `observation_times`;
- `observed_amount` [row, species, cell slot] and `observed_extracellular_amount` [row, species,
  outside slot], in fmol;
- `observed_label_share` [row, labelled species, label, cell slot] and
  `observed_label_outside_share` [..., outside slot].

The definition (the run's parsed resolved_config.json) states every axis. It gives the species,
the cells and the outside nodes, and the slots' counts. The label owner's own declaration of its
axes (its view sets, which the run view reads) gives the labelled species, and each one's labels
in order, the base first. The owner is found by its flag (LABEL_OWNER) and each pool reporter by
its own (LABEL_POOLS), through the contract, so no law is named here.

**The base label** may be named, and the source then says so. The base holds the initial material
not declared otherwise, every arrival outside a window, and a wash's buffer (FR-44), so an
unlabelled buffer would read as bright.

**Refused,** with nothing returned:
- a definition with no label owner, a species it does not label, and an unknown label or one named
  twice. A plain species row used as a label, or bright material in a second species, is given to
  RegionalAmounts as arrays, and its source says what they count;
- a species that a pool reporter holds off its nodes (its label_pools; today the gene unit's
  release hold), since its pools are no region's nodes;
- an unknown node, a held bath, a node named twice or in two regions, and a region with no node.
  A held bath's amount is its held composition times a nominal volume, not an inventory;
- a missing column, and every column whose axes are not the definition's. A recording subset that
  cut a set (its elements) would make a position name another entity, so it is refused, never read
  by position.

Not read: cumulative records (label_removed_fmol, label_outside_removed_fmol, and FR-33's losses and
transfers), which are not signals. The row saved at an event's time holds the state before it.

Host only: nothing is compiled or run, and no input is written.
"""

import math
from collections import Counter
from collections.abc import Mapping

import numpy as np

from cells.assays.regional_amounts import RegionalAmounts
from cells.definitions import pump_composite_spec as composite_spec

TIMES = "observation_times"
AMOUNTS = ("observed_amount", "observed_extracellular_amount")  # Cells, then outside nodes.
SHARES = ("observed_label_share", "observed_label_outside_share")
OWNER_SHARES = ("label_share", "label_outside_share")  # The owner's fields of those columns.
BASE = (
    "it names the base label {label!r}, which holds the initial material not declared otherwise, "
    "every arrival outside a window and a wash's buffer (FR-44)"
)


def _entries(spec):
    """(operator, declaration, schedule) of a composition's operators; none for another model."""
    if not hasattr(spec.model, "operators"):
        return ()
    return composite_spec.entries(spec)


def _label_lists(owner, spec, declaration):
    """(labelled species, {species: its labels, the base first}, label slots) from the owner's
    declaration of its own axes: the sets of its share fields' first two axes."""
    sets = owner.view_sets(spec, declaration)
    species_axis, label_axis = owner.STATE_AXES[OWNER_SHARES[0]][:2]
    if any(tuple(owner.STATE_AXES[k][:2]) != (species_axis, label_axis) for k in OWNER_SHARES):
        raise ValueError("The label owner's share fields do not share their first two axes")
    labels = sets[label_axis]
    return tuple(sets[species_axis]["ids"]), dict(labels["labels"]), len(labels["ids"])


def _species_shares(share, labelled, species):
    """[row, label, slot] the species' own shares: the share column at its labelled index."""
    return share[:, labelled.index(species)]


def _region_bright(amounts, shares):
    """[row] a region's bright amount: math.fsum over its terms (each node and label) of the
    amount times the share, [row, term] each."""
    return np.array([math.fsum(row) for row in amounts * shares])


def _regions(regions, cells, outside, held):
    """((region ID, nodes), ...) in order, each node a declared cell or finite outside node, named
    once in all."""
    if isinstance(regions, (str, Mapping)):
        raise ValueError(
            "The regions are an ordered sequence of (region ID, nodes) pairs, not "
            f"{type(regions).__name__}"
        )
    out = []
    for entry in regions:
        try:
            region, nodes = entry
        except (TypeError, ValueError):
            raise ValueError(f"Each region is a (region ID, nodes) pair, not {entry!r}") from None
        if isinstance(nodes, (str, Mapping)):
            raise ValueError(
                f"Region {region!r}: its nodes are a sequence of node IDs, not {nodes!r}"
            )
        nodes = tuple(nodes)
        if not nodes:
            raise ValueError(f"Region {region!r} names no node")
        for node in nodes:
            if not isinstance(node, str):
                raise ValueError(f"Region {region!r}: a node ID is a string, not {node!r}")
        out.append((region, nodes))
    named = Counter(node for _, nodes in out for node in nodes)
    unknown = [n for n in named if n not in cells and n not in outside]
    if unknown:
        raise ValueError(
            f"Unknown nodes {unknown}: a region's nodes are the definition's cells {cells} and "
            f"outside nodes {outside}"
        )
    baths = [n for n in named if n in held]
    if baths:
        raise ValueError(
            f"Held baths {baths}: a held bath's amount is its held composition times a nominal "
            "volume, not an inventory"
        )
    twice = [n for n, count in named.items() if count > 1]
    if twice:
        raise ValueError(f"Nodes {twice} are named twice, in one region or in two")
    return tuple(out)


def _column(columns, name, shape):
    value = np.asarray(columns[name])
    if value.shape != shape:
        raise ValueError(
            f"The column {name} has the axes {value.shape}, not the definition's {shape}: a "
            "recording subset that cut a set, or another definition's run, is refused rather than "
            "read by position"
        )
    return value


def bright_amounts(spec, columns, species, labels, regions):
    """RegionalAmounts of `species`' bright amounts (the sum over `labels` of its amount times
    each label's share at every node, summed over each region's nodes) at a run's observed rows.

    spec: the run's parsed definition; columns: its saved columns, by their saved names (module
    docstring); labels: one or more of the species' labels, each named once; regions: an ordered
    sequence of (region ID, its nodes)."""
    entries = _entries(spec)
    owners = [(op, declaration) for op, declaration, _ in entries if op.LABEL_OWNER]
    if not owners:
        raise ValueError("The definition declares no label owner, so no species carries labels")
    ((owner, declaration),) = owners  # The composite's parser refuses a second owner.
    labelled, lists, width = _label_lists(owner, spec, declaration)
    m = spec.model
    if species not in m.species_ids:
        raise ValueError(f"Unknown species {species!r} (the definition's: {list(m.species_ids)})")
    if species not in labelled:
        raise ValueError(
            f"{species} is not labelled (the label owner labels {list(labelled)}). A plain row, "
            "or bright material in a second species, is given to RegionalAmounts as arrays, its "
            "source saying what they count"
        )
    if isinstance(labels, (str, Mapping)):
        raise ValueError(f"The labels are a sequence of label IDs, not {labels!r}")
    labels, own = tuple(labels), list(lists[species])
    if not labels:
        raise ValueError(f"No label of {species} is selected")
    unknown = [label for label in labels if label not in own]
    if unknown:
        raise ValueError(f"{species} has no labels {unknown} (its labels: {own})")
    repeated = [label for label, count in Counter(labels).items() if count > 1]
    if repeated:
        raise ValueError(f"The labels {repeated} are named more than once")
    pooled = [f"{op.LAW_ID}'s {pool}" for op, d, _ in entries if op.LABEL_POOLS
              for pool, name, _ in op.label_pools(d) if name == species]  # fmt: skip
    if pooled:
        raise ValueError(
            f"{species} is held off its nodes, in {pooled}: those pools are no region's, so the "
            "regions would miss that material"
        )
    cells = [c.id for c in m.cells]
    outside = [o.id for o in m.extracellular]
    held = {o.id for o in m.extracellular if o.reservoir}
    regions = _regions(regions, cells, outside, held)
    missing = [k for k in (TIMES, *AMOUNTS, *SHARES) if k not in columns]
    if missing:
        raise ValueError(
            f"The run's columns lack {missing} (a run that saved no observed rows, or a recording "
            "subset that dropped them)"
        )
    times = np.asarray(columns[TIMES])
    if times.ndim != 1:
        raise ValueError(f"The column {TIMES} is one time per row, not {times.shape}")
    x, rows, count = spec.execution, len(times), len(m.species_ids)
    slots = (x.capacity, x.extracellular_capacity)
    amount = [_column(columns, k, (rows, count, n)) for k, n in zip(AMOUNTS, slots, strict=True)]
    share = [_column(columns, k, (rows, len(labelled), width, n))
             for k, n in zip(SHARES, slots, strict=True)]  # fmt: skip
    s, positions = list(m.species_ids).index(species), [own.index(label) for label in labels]
    share = [_species_shares(column, labelled, species) for column in share]
    values = np.empty((rows, len(regions)))
    for r, (_, nodes) in enumerate(regions):
        a, f = [], []
        for node in nodes:
            side, k = (0, cells.index(node)) if node in cells else (1, outside.index(node))
            for p in positions:
                a.append(amount[side][:, s, k])
                f.append(share[side][:, p, k])
        values[:, r] = _region_bright(np.stack(a, axis=1), np.stack(f, axis=1))
    source = (
        f"bright amounts of {species}, labels {list(labels)}: the amount times the label's share "
        f"at each node, summed over each region's nodes, from a run's saved columns "
        f"({', '.join(AMOUNTS + SHARES)}) of the definition {spec.fingerprint}"
    )
    if own[0] in labels:
        source = f"{source}; {BASE.format(label=own[0])}"
    return RegionalAmounts(tuple(region for region, _ in regions), times, values, source)
