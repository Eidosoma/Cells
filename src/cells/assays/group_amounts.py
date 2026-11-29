"""FR-58's readout: each group's expected labelled copies on each carrier, at a run's saved rows.

docs/EXCHANGEABLE_LABEL_DESIGN.md §9. A group (cells.operator.neutral_arrival_labels@1's `groups`)
is labelled on each of its carriers as one more row of the label owner's axis (its group rows, named
<group>/<carrier id>). At each saved row, node and label, a carrier holds

    copies x amount x share

fmol of the group's copies with that label: its copies per molecule, the carrier species' amount at
the node (fmol of molecules) and the group row's share there. The totals add these over a group's
carriers and over the cells and finite outside nodes. A held bath keeps its base and records nothing
by label (today's limit), so it is in no total.

**Read:** the saved columns `observation_times`, `observed_amount` and
`observed_extracellular_amount` (cells, then outside nodes), and `observed_label_share` and
`observed_label_outside_share` [row, labelled row, label, slot], by their saved names, each checked
against the definition's axes, so a recording subset that cut a set is refused rather than read by
position. The owner's own view sets give the rows' order and labels.

Host only: nothing is compiled or run, and no input is written.
"""

import numpy as np

from cells.definitions import pump_composite_spec as composite_spec

TIMES = "observation_times"
AMOUNTS = ("observed_amount", "observed_extracellular_amount")
SHARES = ("observed_label_share", "observed_label_outside_share")


def _column(columns, name, shape):
    if name not in columns:
        raise ValueError(f"The run's columns lack {name} (a run that saved no observed rows, or a "
                         "recording subset that dropped it)")
    value = np.asarray(columns[name])
    if value.shape != shape:
        raise ValueError(
            f"The column {name} has the axes {value.shape}, not the definition's {shape}: a "
            "recording subset that cut a set, or another definition's run, is refused rather than "
            "read by position"
        )
    return value


def group_amounts(spec, columns):
    """{"times": [row], "groups": {group: {"carriers": {carrier: {"species", "copies", "row",
    "cells": {cell: {label: [row]}}, "outside": {node: {label: [row]}}}}, "totals": {label:
    [row]}}}}, each value in fmol of the group's copies (module docstring). spec: the run's parsed
    definition; columns: its saved columns by their saved names."""
    from cells.operators import species_labels

    entries = composite_spec.entries(spec)
    owners = [declaration for op, declaration, _ in entries if op.LABEL_OWNER]
    if not owners or not owners[0].groups:
        raise ValueError(
            "The definition declares no group (cells.operator.neutral_arrival_labels@1's groups)"
        )
    (declaration,) = owners  # The composite's parser refuses a second owner.
    declaration = species_labels.derived(spec, declaration)[0]
    rows = species_labels.labelled_rows(declaration)
    width = species_labels.width_of(declaration)
    m, x = spec.model, spec.execution
    species = list(m.species_ids)
    cells = [c.id for c in m.cells]
    outside = [o.id for o in m.extracellular]
    finite = [o.id for o in m.extracellular if not o.reservoir]
    times = np.asarray(columns[TIMES]) if TIMES in columns else None
    if times is None or times.ndim != 1:
        raise ValueError(f"The column {TIMES} is one time per row")
    n = len(times)
    amount = [
        _column(columns, AMOUNTS[0], (n, len(species), x.capacity)),
        _column(columns, AMOUNTS[1], (n, len(species), x.extracellular_capacity)),
    ]
    share = [
        _column(columns, SHARES[0], (n, len(rows), width, x.capacity)),
        _column(columns, SHARES[1], (n, len(rows), width, x.extracellular_capacity)),
    ]
    out = {"times": times.tolist(), "groups": {}}
    for g in declaration.groups:
        carriers, totals = {}, {label: np.zeros(n) for label in g.labels}
        for c in g.carriers:
            row_id = species_labels.GROUP_ROW.format(group=g.id, carrier=c.id)
            j = [r.id for r in rows].index(row_id)
            s = species.index(c.species)
            entry = dict(species=c.species, copies=c.copies, row=row_id, cells={}, outside={})
            for side, names, key in ((0, cells, "cells"), (1, outside, "outside")):
                for k, node in enumerate(names):
                    values = {}
                    for i, label in enumerate(g.labels):
                        v = c.copies * amount[side][:, s, k] * share[side][:, j, i, k]
                        values[label] = v.tolist()
                        if side == 0 or node in finite:
                            totals[label] = totals[label] + v
                    entry[key][node] = values
            carriers[c.id] = entry
        out["groups"][g.id] = dict(
            carriers=carriers, totals={label: v.tolist() for label, v in totals.items()}
        )
    return out
