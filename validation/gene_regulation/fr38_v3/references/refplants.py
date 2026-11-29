"""FR-38 v3 code-blind references: the plants' predicted effects (SPEC.md §10) and their sizing
(CRITERIA.md §6.4), from the references' own model.

A label plant (Pa1, Pa2, Pc1, Pc2, Pc4) changes labels only, so its classes are integrated as an
extra set beside the honest one, on the same physical solution. Pd1 and Pd5 change the laws, so
each is its own world. Pa3, Pa4, Pd4 and Pd6 are formed from the honest solution, and Pc3 and Pd3
from route 2's host form on the references' own counters (reading 1, item 2, for the layout).
"""

from __future__ import annotations

import numpy as np

import refread

EPS = 2.0 ** -52
CEILING = dict(kappa_A=64, kappa_L=64, kappa_R=64)
EXPECT = dict(amount=1e-8, label=1e-7, ratio=1e-6)
PD1_RATE = 2.0 ** -40


def schedule_from_list(entries):
    pts = sorted((float(e["time"]), e["label"]) for e in entries)

    def label_at(t):
        cur = None
        for tt, lbl in pts:
            if t >= tt:
                cur = lbl
        return cur

    return label_at


def label_groups(family, runs, honest):
    """Extra label sets integrated beside the honest one, by family."""
    groups = []
    if family == "A":
        pa1 = [r for r in runs if r["name"] == "Pa1"][0]["change"]
        groups.append(dict(name="Pa1", schedules={"tx_a": schedule_from_list(pa1["schedule"])},
                           transfer="one_way", node_resyn_label=None))
        groups.append(dict(name="Pa2", schedules={"tx_a": lambda t: honest.derived_label("tx_b", t),
                                                  "tx_b": lambda t: honest.derived_label("tx_a", t)},
                           transfer="one_way", node_resyn_label=None))
    elif family == "C":
        win_label = honest.derived_label("tx", honest.windows["win"][0])
        groups.append(dict(name="Pc1", schedules={}, transfer="net_at_cell_shares", node_resyn_label=None))
        groups.append(dict(name="Pc2", schedules={}, transfer="return_at_resyn", node_resyn_label=None))
        groups.append(dict(name="Pc4", schedules={}, transfer="one_way", node_resyn_label=win_label))
    return groups


def kind_of(name):
    """The sizing expectation's kind (CRITERIA.md §6.4) for a series name."""
    if name.startswith(("label_", "removed_")):
        return "label"
    return "amount"


def _entry(plant, run, quantity, times, honest, planted, scale, kind, S_h, mask=None):
    """One plant entry: its largest planted distance, at its time.

    For a quantity that a C2 check names, the distance is taken over its stepped entries only
    (`mask`, SPEC.md §8's classes; the lead's ruling on the judge's Q13). A quantity with none is
    listed with distance 0, marked "no stepped entry". Pd1's C1 quantities and Pa2's E3 labels
    are taken over every output (mask None).
    """
    honest = np.asarray(honest)
    planted = np.asarray(planted)
    d = np.abs(planted - honest)
    expected = EXPECT[kind]
    rounding = CEILING["kappa_A" if kind == "amount" else "kappa_L"] * EPS * S_h
    threshold = max(expected, rounding)
    over = "every output"
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        over = "stepped entries"
        if not mask.any():
            return dict(plant=plant, run=run, quantity=quantity, time_s=None, honest=None, planted=None,
                        relative_distance=0.0, scale=scale, distance_over="no stepped entry",
                        _margin=0.0, _threshold=threshold, _kind=kind)
        d = np.where(mask, d, -np.ones_like(d))
    i = int(np.argmax(d))
    dist = float(d[i])
    # a structural zero has scale 0: its relative distance is undefined, written null (the
    # lead's ruling on Pd1's int_D@deg_R_s, a C1 catch that needs no sizing)
    rel = dist / scale if scale > 0 else None
    return dict(plant=plant, run=run, quantity=quantity, time_s=float(times[i]),
                honest=float(np.float64(honest[i])), planted=float(np.float64(planted[i])),
                relative_distance=rel, scale=scale, distance_over=over,
                _margin=None if rel is None else rel / threshold, _threshold=threshold, _kind=kind)


def entries_from_series(plant, run, names, times, hon, pla, scales, S_h, struct=None):
    """Entries for series plants; `struct` (a refclass.Structure for the run) masks C2 entries."""
    out = []
    for nm in names:
        mask = None if struct is None else [not struct.constant(nm, t) for t in times]
        out.append(_entry(plant, run, nm, times, hon[nm], pla[nm], scales[nm], kind_of(nm), S_h, mask))
    return out


def summarize(entries, plant, rule, named=None):
    """A plant's margin over the quantities its named check reads (`named`, a predicate)."""
    es = [e for e in entries if e["plant"] == plant and e["_margin"] is not None
          and (named is None or named(e["quantity"]))]
    best = max(es, key=lambda e: e["_margin"])
    largest = max(es, key=lambda e: e["relative_distance"] or 0.0)
    return dict(plant=plant, rule=rule, entries=len(es), best_margin=best["_margin"],
                best_quantity=best["quantity"], best_time_s=best["time_s"],
                largest_distance_margin=largest["_margin"], largest_quantity=largest["quantity"],
                largest_relative_distance=largest["relative_distance"])
