"""cells.operator.neutral_arrival_labels@1 (FR-42, D289): neutral arrival-time labels as shares of a physical row
(operators/species_labels.py, numerics/label_shares.py).

The share update alone, in NumPy (no world; about 2 s):
- exact for a constant per-molecule rate with arrivals, and the shares kept bit for bit without
  arrivals;
- its domain on random and extreme inputs: zero shares, tiny amounts, a large survival exponent and
  16 labels;
- its order when the rates vary within an application: the split between old and new material is
  off by (a' k - a k') h^3 / 12, halving by 8 with h;
- carried material arriving with its source's shares (stage 2's transfers), at second order;
- a reporter's pools and sources (D296); at an event (erratum E), a replaced cell's rows taking
  the newcomer label and an emptied pool the base, what left recorded by label;
- FR-44's liquid exchange (label_shares.exchange): each label diluted exactly, on six rows, and
  each of two plants failing.

Host rows on parsed worlds (no compile; a few seconds): exchange's export and a passive reaction
route report the material they move (stage 3), a replaced slot takes the newcomer label, a
wash and a replacement in the composite's event stage (NumPy) commute, with the buffer joining
the base, and turnover's clearance at a washed node keeps the shares the wash diluted (FR-44).
Each washed world is the retired wash's as declared, re-declared on the router through the
takeover (D437; validation/liquid_routing/takeover.py, router_side).

One compiled world, run labelled and unlabelled (two compiles, about 80 s on a light CPU; FR-42's
own checks as engine rows, so a regression in the composite's hook or a reporter shows here).
Every physical field, observation and diagnostic of the labelled run is the unlabelled run's bit for
bit. It holds:
- the reference case dN/dt = -N^2 (2A -> B mass action, cells.operator.local_species_reactions@1) in five
  independent pools: one label, the reference's two (older and new, 2:1), several unequal with an
  empty one, and two near the edges of the range (dt L = 0.9 under the stage condition, and the
  trace). With no arrivals the shares are kept bit for bit: the new cohort is 1/4 of 3/4 at t = 1
  (blank subtraction would give 1/12);
- S, with a window of arrivals and older material present (FR-42's check 2): production and
  clearance in a cell (turnover, exact) and a reaction source and sink at an outside node. The
  cell's cohort matches the analytic solution at rounding, at the window's two boundaries too
  (arrivals in the step that starts at its start join it; in the step that starts at its end they
  do not), with its label reused for a second window;
- C, a second population with its own loss, unlabelled (check 3).
Its resume through a snapshot is in tests/unit/test_neutral_labels_resume.py, and the routes' rows
(stage 2) in tests/unit/test_neutral_labels_transport.py.

Beside a replacing event, a pool reporter whose event reports nothing is refused (erratum E), and
each event's report kind agrees with its declarations (FR-44; planted declarations, no world).

Definitions refused (parses only): what the kinds' hook (D303 item 6) refuses, a transporter's
finite or held fuel (changed at one end only), a rectifier's row, a net-flow population's row,
unequal counts at a crossing's two ends, a kind with a rates hook and no label_refusals
(fail-closed) and a closure's held row; a bath schedule, a retired label family (D300), a second
owner, an arrival off the grid, an undeclared label, shares that do not sum to one and a held bath
node. What the hook admits is in tests/unit/test_neutral_labels_kinds.py.
"""

import contextlib
import copy
import math
import re
from fractions import Fraction

import numpy as np
import pytest

from cells.definitions.specs import ConfigError, parse_spec
from cells.execution.runner import run
from cells.numerics import label_shares as ls
from cells.registry.inventory_species import add_inventory_species
from validation.liquid_routing import takeover
from validation.liquid_routing.retirement import routed as _routed
from validation.tissue import bath_schedule_fixtures as bfx
from validation.tissue import secreted_species_fixtures as fx
from validation.tissue import species_reactions_fixtures as rfx
from validation.tissue import wash_schedule_fixtures as wfx

LAW = "cells.operator.neutral_arrival_labels@1"
EPS = math.ulp(1.0)


def bits(value):
    return np.asarray(value).tobytes()


def with_labels(raw, species, arrivals=()):
    """species: (id, labels, {node: {label: share}}); arrivals: (species, [(time, label), ...])."""
    out = copy.deepcopy(raw)
    out["model"]["operators"].append(
        dict(
            law=LAW,
            species=[
                dict(
                    id=name,
                    labels=list(labels),
                    initial=[dict(node=n, shares=dict(s)) for n, s in initial.items()],
                )
                for name, labels, initial in species
            ],
        )
    )
    out["experiment"]["label_arrivals"] = [
        dict(species=name, schedule=[dict(time=t, label=label) for t, label in changes])
        for name, changes in arrivals
    ]
    return out


def same_physics(labelled, plain):
    """Every field, observation and diagnostic of the unlabelled run, bit for bit, in the labelled
    one; the labelled run adds only the label owner's fields."""
    for name in type(plain.history)._fields:
        assert bits(getattr(labelled.history, name)) == bits(getattr(plain.history, name)), name
    for name, value in vars(plain.observations).items():
        assert bits(getattr(labelled.observations, name)) == bits(value), name
    assert labelled.diagnostics == plain.diagnostics
    extra = set(type(labelled.history)._fields) - set(type(plain.history)._fields)
    assert extra == {
        "label_share",
        "label_outside_share",
        "label_closure_relative",
        "label_pool_share",
        "label_removed_fmol",  # Erratum E's records: zero-size without a replacing event.
        "label_pool_removed_fmol",
        "label_outside_removed_fmol",  # FR-44's: zero-size without an exchanging event.
        "label_collected_fmol",  # FR-57's: zero-size without a collector of routed liquid.
    }


# ------------------------------------------------------------------ the share update alone


@pytest.mark.parametrize(
    "n0, kh, arrived, older",
    [
        (1.0, 0.5, 0.2, 0.6),  # A typical half-step.
        (3.0, 1e-7, 1e-4, 1.0),  # A slow loss: phi's series.
        (1e-9, 3.0, 1e-9, 0.3),  # A trace pool.
        (1.0, 1e3, 5.0, 0.5),  # Stiff clearance: the pool replaced within the step.
        (2.0, 0.0, 0.1, 0.7),  # No loss: arrivals add.
    ],
)
def test_the_update_is_exact_for_a_constant_rate(n0, kh, arrived, older):
    """With a constant per-molecule rate k and arrival rate over the application, the old material
    is n0 s e^(-kh) and the new I (1 - e^(-kh)) / (kh); the update recovers both from n0, n1 and I
    alone. Without arrivals the shares are the start's, bit for bit, whatever n1."""
    phi = 1.0 if kh == 0 else -math.expm1(-kh) / kh
    n1 = n0 * math.exp(-kh) + arrived * phi
    shares = np.array([[[older], [1 - older], [0.0]]])
    present = np.ones((1, 3), dtype=bool)
    into = np.array([[[0.0], [0.0], [arrived]]])
    new = ls.advance(shares, np.array([[n0]]), np.array([[n1]]), into, present, xp=np)
    expected = np.array([older, 1 - older, 0.0]) * n0 * math.exp(-kh) + [0.0, 0.0, arrived * phi]
    assert np.allclose(new[0, :, 0], expected / expected.sum(), rtol=1e-13, atol=0)
    kept = ls.advance(shares, np.array([[n0]]), np.array([[0.3 * n0]]), 0 * into, present, xp=np)
    assert bits(kept) == bits(shares)


def test_the_domain_holds_on_random_and_extreme_inputs():
    """Shares in [0, 1] summing to 1 within the domain's ulps, an undeclared label 0 and a zero
    share kept zero where its label received nothing: amounts from 1e-15 to 1e3 fmol, survival
    exponents to 1e6, 16 labels, arrivals at one label or spread."""
    rng = np.random.default_rng(42)
    m, labels, nodes = 3, 16, 400
    present = np.ones((m, labels), dtype=bool)
    present[2, 9:] = False
    shares = rng.dirichlet(np.full(labels, 0.3), size=(m, nodes)).transpose(0, 2, 1)
    shares[rng.random(shares.shape) < 0.3] = 0.0
    shares = np.where(present[:, :, None], shares, 0.0)
    shares[:, 0, :] += 1.0 - shares.sum(axis=1)  # The base takes the rest: sums of exactly 1.
    shares = np.maximum(shares, 0.0)
    shares /= shares.sum(axis=1, keepdims=True)
    n0 = 10.0 ** rng.uniform(-15, 3, size=(m, nodes))
    u = np.where(rng.random((m, nodes)) < 0.1, 0.0, 10.0 ** rng.uniform(-8, 6, size=(m, nodes)))
    arrived = np.where(
        rng.random((m, nodes)) < 0.2, 0.0, n0 * 10.0 ** rng.uniform(-6, 4, (m, nodes))
    )
    spread = rng.random((m, labels, nodes)) * present[:, :, None]
    one = np.zeros_like(spread)
    one[:, 1, :] = 1.0
    weights = np.where(rng.random((m, 1, nodes)) < 0.5, one, spread)
    weights /= weights.sum(axis=1, keepdims=True)
    into = arrived[:, None, :] * weights
    n1 = n0 * np.exp(-u) + arrived * ls.phi(u, xp=np)
    assert ls.domain_valid(shares, present, xp=np)
    new = ls.advance(shares, n0, n1, into, present, xp=np)
    assert ls.domain_valid(new, present, xp=np)
    untouched = (shares == 0) & (into == 0)
    assert np.all(new[untouched] == 0)
    quiet = arrived == 0
    for j in range(m):
        assert bits(new[j][:, quiet[j]]) == bits(shares[j][:, quiet[j]])


def test_the_split_is_second_order_when_the_rates_vary():
    """Over one application of length h with k(t) = k0 + k1 t and arrivals a(t) = a0 + a1 t, the
    update's new material exceeds the exact by (a0 k1 - a1 k0) h^3 / 12 + O(h^4) (the module
    docstring): the error falls 8-fold per halving (7.7 to 7.9 here) and is within 2% of that
    coefficient at the smallest h (0.8%)."""
    k0, k1, a0, a1, n0 = 0.8, 3.0, 0.5, -2.0, 1.0
    nodes, weights = np.polynomial.legendre.leggauss(40)

    def exact(h):
        big_k = lambda t: k0 * t + k1 * t * t / 2  # noqa: E731
        t = 0.5 * h * (nodes + 1)
        new = 0.5 * h * np.sum(weights * (a0 + a1 * t) * np.exp(-(big_k(h) - big_k(t))))
        return n0 * math.exp(-big_k(h)), new

    errors = []
    for h in (0.1, 0.05, 0.025, 0.0125):
        old, new = exact(h)
        arrived = a0 * h + a1 * h * h / 2
        shares = np.array([[[1.0], [0.0]]])
        into = np.array([[[0.0], [arrived]]])
        n1 = old + new
        present = np.ones((1, 2), dtype=bool)
        out = ls.advance(shares, np.array([[n0]]), np.array([[n1]]), into, present, xp=np)
        errors.append(float(out[0, 1, 0]) * n1 - new)
    errors = np.asarray(errors)
    assert np.allclose(errors[:-1] / errors[1:], 8.0, rtol=0.05)
    leading = (a0 * k1 - a1 * k0) * 0.0125**3 / 12
    assert abs(errors[-1] / leading - 1) < 0.02


def test_transport_carries_the_sources_shares_at_second_order():
    """FR-42's stage 2 kernel (label_shares.advance_transfers), against the exact linear exchange
    of three nodes in a chain with a loss at the last (the matrix exponential): each step's one-way
    amounts are the exact integrals, and node 0's initial material is followed as a label. The
    error falls 4-fold per halving (3.9 to 4.0 here); shares sum to 1; equal shares everywhere are
    kept at rounding."""
    from scipy.linalg import expm

    rates = np.array([[0.0, 2.0, 0.0], [0.7, 0.0, 1.3], [0.0, 0.4, 0.0]])  # [source, destination].
    generator = rates.T - np.diag(rates.sum(axis=1) + [0.0, 0.0, 0.5])
    n0 = np.array([1.0, 0.3, 0.6])
    nodes, weights = np.polynomial.legendre.leggauss(30)
    edges = [(a, b) for a in range(3) for b in range(3) if rates[a, b]]

    def run_to(end, h, shares):
        n = n0
        for _ in range(int(round(end / h))):
            t = 0.5 * h * (nodes + 1)
            held = (
                0.5
                * h
                * sum(w * (expm(generator * ti) @ n) for w, ti in zip(weights, t, strict=True))
            )
            transfers = tuple(
                (np.array([[rates[a, b] * held[a]]]), np.array([a]), np.array([b]))
                for a, b in edges
            )
            n1 = expm(generator * h) @ n
            shares = ls.advance_transfers(
                shares,
                n[None],
                n1[None],
                transfers,
                np.ones((1, 2), bool),
                np.zeros(3, bool),
                xp=np,
            )
            n = n1
        return shares, n

    exact = expm(generator * 2.0) @ (n0 * [1.0, 0.0, 0.0])
    errors = []
    for h in (0.2, 0.1, 0.05, 0.025):
        shares, n = run_to(2.0, h, np.array([[[0.0, 1.0, 1.0], [1.0, 0.0, 0.0]]]))
        assert np.all(np.abs(shares.sum(axis=1) - 1) <= 4 * EPS)
        errors.append(np.max(np.abs(shares[0, 1] * n - exact)))
    errors = np.asarray(errors)
    assert np.allclose(errors[:-1] / errors[1:], 4.0, rtol=0.05)
    same = np.array([[[0.25, 0.25, 0.25], [0.75, 0.75, 0.75]]])
    assert np.max(np.abs(run_to(0.4, 0.1, same)[0] - same)) <= 4 * EPS


# ------------------------------------------------------------------ pools and sources (D296)


POOL_STATE = (
    "amount_increment",
    "extracellular_amount_increment",
    "label_share",
    "label_outside_share",
    "label_closure_relative",
    "label_pool_share",
    "label_removed_fmol",
    "label_pool_removed_fmol",
)


def pool_half_step(made, released, degraded, *, pool0=0.5, pool_shares=(0.4, 0.6), events=False):
    """One labelled row R (base, cohort) at one cell and a reporter's one pool entry (a hold) of
    R in it: made enters the pool at the cohort label (a completion marked at completion), released
    is carried from the pool to the row, degraded leaves the row. (start, end, moves, layout).
    events: a replacing event is declared, so the records of what leaves are sized (erratum E)."""
    from collections import namedtuple
    from types import SimpleNamespace

    state = namedtuple("State", POOL_STATE)(
        np.array([[0.0]]),
        np.zeros((1, 0)),
        np.array([[[1.0], [0.0]]]),
        np.zeros((1, 2, 0)),
        np.zeros(1),
        np.array([[[pool_shares[0]], [pool_shares[1]]]]),
        np.zeros((1 if events else 0, 2, 1)),
        np.zeros((1 if events else 0, 2, 1)),
    )
    layout = SimpleNamespace(
        label_rows=np.array([0]),
        label_present=np.ones((1, 2), bool),
        amount_reference=np.array([[1.0]]),
        extracellular_amount_reference=np.zeros((1, 0)),
        active=np.array([True]),
        outside_active=np.zeros(0, bool),
        reservoir=np.zeros(0, bool),
        label_pool_rows=np.array([[0]]),
        label_pool_present=np.ones((1, 2, 1), bool),
    )
    end = state._replace(amount_increment=np.array([[released - degraded]]))
    pools = (
        np.array([pool0]),
        np.array([pool0 + made - released]),
        np.array([[0.0, made]]),
        np.zeros(1),
        (np.array([released]), np.array([1]), np.array([0])),  # Pool site M N + 0 = 1 to row 0.
    )
    moves = (np.array([[degraded]]), np.zeros((1, 2, 1)), (), pools)
    return state, end, moves, layout


def test_a_pool_carries_its_shares_and_takes_its_new_material_by_label():
    """D296's owner update, in NumPy (no world): a release carries the hold's shares into the
    row; a completion enters the hold at its label; the rows and the pool close at rounding. With
    no release the row keeps its shares bit for bit; with no completion and no loss the row's new
    shares are its old material and the hold's, mixed (u = 0: exact)."""
    from cells.operators import species_labels as labels

    start, end, moves, layout = pool_half_step(made=0.2, released=0.0, degraded=0.1)
    new = labels.advance(start, end, moves, layout, xp=np, pool=0)
    assert bits(new.label_share) == bits(start.label_share)
    expected = np.array([0.5 * 0.4, 0.5 * 0.6 + 0.2]) / 0.7  # The pool lost nothing: u = 0.
    assert np.allclose(new.label_pool_share[0, :, 0], expected, rtol=1e-15, atol=0)
    start, end, moves, layout = pool_half_step(made=0.0, released=0.3, degraded=0.0)
    new = labels.advance(start, end, moves, layout, xp=np, pool=0)
    expected = np.array([1.0 + 0.3 * 0.4, 0.3 * 0.6]) / 1.3  # The pool's shares are unchanged.
    assert np.allclose(new.label_share[0, :, 0], expected, rtol=1e-15, atol=0)
    assert bits(new.label_pool_share) == bits(start.label_pool_share)  # Nothing arrived there.
    start, end, moves, layout = pool_half_step(made=0.2, released=0.3, degraded=0.1)
    new = labels.advance(start, end, moves, layout, xp=np, pool=0)
    for shares in (new.label_share, new.label_pool_share):
        assert np.all(shares >= 0) and np.abs(shares.sum(axis=1) - 1).max() <= 4 * EPS
    assert new.label_closure_relative[0] <= 4 * EPS


def test_an_event_records_what_leaves_and_relabels_what_it_replaced():
    """D296 and erratum E (TEMPLATED_POLYMERISATION_LAWS §9.18), in NumPy: each event reports only
    its own material. replacement@1's report (the replaced slots): every labelled row there leaves
    whole, recorded by label as its amount before the event times its shares just before it, and
    its shares become the label in force, the newcomer's; the pools are not touched. A pool
    reporter's report (the amounts its event emptied): each emptied entry's amount times its shares
    is recorded and the entry takes the base label. Nothing else changes, bit for bit; without a
    replacing event the records are zero-size and the relabelling alone runs."""
    from types import SimpleNamespace

    from cells.operators import species_labels as labels

    start, _, _, layout = pool_half_step(
        made=0.0, released=0.0, degraded=0.0, pool_shares=(0.25, 0.75), events=True
    )
    start = start._replace(label_share=np.array([[[0.4], [0.6]]]))  # R: 0.4 base, 0.6 cohort.
    before = start._replace(amount_increment=np.array([[0.5]]))  # R's 1.5 fmol at the event.
    after = start._replace(amount_increment=np.array([[1.0]]))  # The template's, after the swap.
    arrival = SimpleNamespace(label_arrival=np.array([[0.0, 1.0]]))  # "cohort" is in force.
    replaced = dict(kind="replaced", xp=np)
    emptied = dict(kind="emptied", xp=np, pool=0)
    kept = labels.advance_event(before, after, np.array([False]), arrival, layout, **replaced)
    assert all(bits(a) == bits(b) for a, b in zip(kept, after, strict=True))
    rows = labels.advance_event(before, after, np.array([True]), arrival, layout, **replaced)
    assert rows.label_share[0, :, 0].tolist() == [0.0, 1.0]  # The newcomer's label.
    assert rows.label_removed_fmol[0, :, 0].tolist() == [1.5 * 0.4, 1.5 * 0.6]
    assert bits(rows.label_pool_share) == bits(after.label_pool_share)  # Its pools: not its own.
    assert bits(rows.label_pool_removed_fmol) == bits(after.label_pool_removed_fmol)
    held = labels.advance_event(before, after, np.array([0.0]), arrival, layout, **emptied)
    assert all(bits(a) == bits(b) for a, b in zip(held, after, strict=True))  # It emptied none.
    pools = labels.advance_event(before, after, np.array([0.3]), arrival, layout, **emptied)
    assert pools.label_pool_share[0, :, 0].tolist() == [1.0, 0.0]  # Emptied: the base label.
    assert pools.label_pool_removed_fmol[0, :, 0].tolist() == [0.3 * 0.25, 0.3 * 0.75]
    assert bits(pools.label_share) == bits(after.label_share)  # Its rows: not its own.
    assert bits(pools.label_removed_fmol) == bits(after.label_removed_fmol)
    again = labels.advance_event(before, pools, np.array([0.3]), arrival, layout, **emptied)
    twice = [0.3 * 0.25 + 0.3 * 0.25, 0.3 * 0.75 + 0.3 * 0.75]  # Cumulative.
    assert again.label_pool_removed_fmol[0, :, 0].tolist() == twice
    bare = [s._replace(label_removed_fmol=np.zeros((0, 2, 1)), label_pool_removed_fmol=np.zeros(
        (0, 2, 1))) for s in (before, after)]  # fmt: skip
    plain = labels.advance_event(*bare, np.array([True]), arrival, layout, **replaced)
    assert plain.label_share[0, :, 0].tolist() == [0.0, 1.0] and plain.label_removed_fmol.size == 0
    plain = labels.advance_event(*bare, np.array([0.3]), arrival, layout, **emptied)
    assert plain.label_pool_share[0, :, 0].tolist() == [1.0, 0.0]


# ------------------------------------------------------------------ FR-44: liquid exchanges

# A labelled row's exchange: its amount n0 (fmol), the fraction f, the buffer's amount a (fmol;
# None for an ion's, its own sample f n0) and the shares before.
EXCHANGES = {
    "half the liquid, a rich buffer": (60.0, 0.5, 5.0, (2 / 3, 1 / 3)),
    "three sevenths, four labels, one empty": (60.0, 3 / 7, 5.0, (0.1, 0.0, 0.6, 0.3)),
    "the whole liquid": (60.0, 1.0, 5.0, (2 / 3, 1 / 3)),
    "a base-only trace row": (1e-6, 0.5, 5e-7, (1.0, 0.0)),
    "a labelled ion, its amount kept": (100.0, 0.5, None, (0.5, 0.5)),
    "nothing exchanged": (60.0, 0.0, 0.0, (2 / 3, 1 / 3)),
}


def continuous(shares, n0, removed, supplied, present, *, xp):
    """Plant 1: the wash as a reporter's moves, through the continuous kernel (option 5)."""
    into = np.zeros_like(shares)
    into[:, 0, :] = supplied
    return ls.advance(shares, n0, n0 - removed + supplied, into, present, xp=xp)


def uncredited(shares, n0, removed, supplied, present, *, xp):
    """Plant 2: the buffer not credited to the base."""
    return ls.exchange(shares, n0, removed, 0.0 * supplied, present, xp=xp)


@pytest.mark.parametrize(
    "row, plant",
    [(row, None) for row in sorted(EXCHANGES)]
    + [
        ("half the liquid, a rich buffer", continuous),
        ("the whole liquid", continuous),
        ("half the liquid, a rich buffer", uncredited),
    ],
)
def test_an_exchange_dilutes_each_label_exactly(row, plant):
    """FR-44's map (label_shares.exchange; D327), in NumPy. The sample takes f n0 away with the
    row's shares, and the buffer's a joins the base:
    - n' s_k' = (1 - f) n0 s_k for every other label, and n' s_0' = (1 - f) n0 s_0 + a, each within
      4 ulps of the new amount n' (exact arithmetic on the given doubles);
    - a zero share stays exactly 0, and a base-only row exactly (1, 0);
    - the whole liquid leaves every other label exactly 0;
    - an ion's amount is kept while its shares dilute, (1 - f) s + f at the base;
    - nothing exchanged keeps the bits.
    Each plant fails: option 5's continuous kernel (plant 1; 7e-3 of n0 with this buffer, and
    nonzero at f = 1), and the buffer not credited to the base (plant 2)."""
    n, f, buffer, values = EXCHANGES[row]
    shares = np.array(values)[None, :, None]
    present = np.ones((1, len(values)), dtype=bool)
    n0 = np.array([[n]])
    removed = f * n0
    supplied = removed if buffer is None else np.array([[buffer]])
    new = (ls.exchange if plant is None else plant)(shares, n0, removed, supplied, present, xp=np)
    after = float(n0[0, 0] - removed[0, 0] + supplied[0, 0])  # The engine's new amount.
    a = Fraction(float(supplied[0, 0]))
    exact = [(1 - Fraction(f)) * Fraction(n) * Fraction(s) + (a if k == 0 else 0)
             for k, s in enumerate(values)]  # fmt: skip
    material = [Fraction(after) * Fraction(float(x)) for x in new[0, :, 0]]
    bound = 4 * Fraction(float(np.spacing(after)))
    holds = all(abs(m - e) <= bound for m, e in zip(material, exact, strict=True))
    holds &= all(new[0, k, 0] == 0.0 for k, s in enumerate(values) if s == 0.0 or (f == 1 and k))
    if not (f or buffer):  # Nothing exchanged: the start's bits.
        holds &= bits(new) == bits(shares)
    assert holds == (plant is None)


def test_routed_liquid_keeps_each_portions_shares_exactly():
    """FR-57's exact map (label_shares.routed_exchange; docs/
    LIQUID_ROUTING_DESIGN.md §3.5), in NumPy: node 0 (60 fmol at 2/3 and 1/3) sends 10 to node 1
    and loses 5 to a collector; node 1 (30 fmol, base only) keeps its own, takes node 0's 10 at
    node 0's shares and 4 from an inlet at the base. Each label's material is kept s_k + carried
    s_source,k + supplied [k = 0], within 4 ulps of the new amount; a node nothing reaches keeps its
    bits."""
    shares = np.array([[[2 / 3, 1.0, 0.5], [1 / 3, 0.0, 0.5]]])
    n0 = np.array([[60.0, 30.0, 8.0]])
    present = np.ones((1, 2), dtype=bool)
    transfers = ((np.array([[10.0]]), np.array([0]), np.array([1])),)
    lost = np.array([[5.0, 0.0, 0.0]])
    supplied = np.array([[0.0, 4.0, 0.0]])
    new = ls.routed_exchange(shares, n0, 0.0 * n0, supplied, present, transfers, lost, xp=np)
    after = (45.0, 44.0)  # The engine's new amounts: 60 - 10 - 5, and 30 + 10 + 4.
    exact = (
        (45 * Fraction(2, 3), 45 * Fraction(1, 3)),
        (30 + 10 * Fraction(2, 3) + 4, 10 * Fraction(1, 3)),
    )
    for node, (amount, want) in enumerate(zip(after, exact, strict=True)):
        material = [Fraction(amount) * Fraction(float(x)) for x in new[0, :, node]]
        bound = 4 * Fraction(float(np.spacing(amount)))
        assert all(abs(m - e) <= bound for m, e in zip(material, want, strict=True)), node
    assert bits(new[:, :, 2]) == bits(shares[:, :, 2])  # Nothing reached node 2.


def replaced_and_washed(wash_first):
    """The wash fixtures' well without sites (sites are refused beside labels): the specimen
    replaced by a fresh template and half the well washed for a rich buffer (S at 1e-5 mM, 5 fmol
    against the well's 60), both at 0.02 s, with the two events declared in either order. S is
    labelled base and cohort, 2/3 and 1/3 at the well and 1/4 and 3/4 in the specimen, with the
    cohort's window open from t = 0. Cl, an ion, is labelled 1/2 and 1/2 at the well."""
    raw = wfx.well(sites=False, dt=0.01, end=0.1)
    template = fx.template(raw, "specimen", "fresh", s_mM=2e-6)
    replaced = fx.with_replacement(copy.deepcopy(raw), [template], [(0.02, "specimen", "fresh",
                                                                     "carrier_1")])  # fmt: skip
    washed = wfx.with_wash(raw, ["well"], [(0.02, "well", 0.5, {wfx.TRACER: 1e-5})])
    out = copy.deepcopy(replaced)
    replacement, wash = out["model"]["operators"].pop(), washed["model"]["operators"][-1]
    out["model"]["operators"] += [wash, replacement] if wash_first else [replacement, wash]
    out["experiment"]["compartment_wash_events"] = washed["experiment"]["compartment_wash_events"]
    return with_labels(
        takeover.router_side(out),  # The router in the wash's place (D437), in either order.
        [
            (wfx.TRACER, ("base", "cohort"), {"well": {"base": 2 / 3, "cohort": 1 / 3},
                                              "specimen": {"base": 0.25, "cohort": 0.75}}),
            ("Cl", ("base", "cohort"), {"well": {"base": 0.5, "cohort": 0.5}}),
        ],
        arrivals=[(wfx.TRACER, [(0.0, "cohort")])],
    )  # fmt: skip


def event_stage(model, state, control, p):
    """The composite's event stage alone, as split_step's first loop runs it, in NumPy: each event
    in declared order, with a labels-taking one's report read by its kind. No operator of these
    worlds retires slots."""
    current, valid = state, True
    for op in model.events:
        assert not op.RETIRES
        keywords = model._inner_keyword(op)
        if model._passes_view(op):
            keywords["view"] = model._view_for(op, p, xp=np)
        before = current
        if op in model.label_events:
            current, ok, report = op.event(
                current, control, p, xp=np, labels=model.label_owner.rows(p), **keywords
            )
            current = model.label_owner.advance_event(
                before, current, report, control, p, kind=model.label_event_kinds[op], xp=np,
                pool=model.label_pools.get(op),
            )  # fmt: skip
        else:
            current, ok = op.event(current, control, p, xp=np, **keywords)
        valid &= ok is None or bool(ok)
    return current, valid


def test_a_wash_and_a_replacement_in_one_step_commute_and_the_buffer_joins_the_base():
    """FR-44 (D327), the composite's event stage in NumPy at 0.02 s, where both events are due
    (parses and NumPy only; a few seconds):
    - in either declaration order every field is the same, bit for bit, since each event reports
      only its own material;
    - at the well, what left is 30 x (2/3, 1/3) fmol by label, and the buffer's 5 fmol join the
      base though the cohort's window is open: (20 + 5, 10) / 35, within 4 ulps;
    - a replaced slot takes the label in force instead: the specimen's S is all cohort;
    - Cl keeps its amount at the well bit for bit, while its shares dilute to 3/4 and 1/4;
    - the wall's cell and the held bath keep their shares bit for bit."""
    from cells.definitions import pump_composite_spec as cs
    from cells.registry.models import get_model

    steps = {}
    for wash_first in (False, True):
        spec = parse_spec(replaced_and_washed(wash_first))
        model = get_model(spec.model)
        state, p = model.initial_values(spec)
        control = model.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec, [0.02])))
        new, ok = event_stage(model, state, control, p)
        assert ok
        steps[wash_first] = (new, state, p, spec)
    (a, state, p, spec), (b, *_) = steps[False], steps[True]
    assert set(type(a)._fields) == set(type(b)._fields)
    for name in type(a)._fields:
        assert bits(getattr(a, name)) == bits(getattr(b, name)), name
    ids, outside = list(spec.model.species_ids), [c.id for c in spec.model.extracellular]
    cells = [c.id for c in spec.model.cells]
    w, bath = outside.index("well"), outside.index("bath")
    s, cl = 0, 1  # The labelled species' positions, as declared.
    assert bits(a.label_outside_removed_fmol[s, :, w]) == bits(30.0 * np.array([2 / 3, 1 / 3]))
    after = float(p.extracellular_amount_reference[ids.index(wfx.TRACER), w]
                  + a.extracellular_amount_increment[ids.index(wfx.TRACER), w])  # fmt: skip
    expected = (30.0 * (2 / 3) + 5.0, 30.0 * (1 / 3))
    for k, value in enumerate(expected):
        assert abs(after * a.label_outside_share[s, k, w] - value) <= 4 * np.spacing(after), k
    assert a.label_share[s, :, cells.index("specimen")].tolist() == [0.0, 1.0]
    row = ids.index("Cl")
    assert bits(a.extracellular_amount_increment[row, w]) == bits(
        state.extracellular_amount_increment[row, w]
    )
    assert np.allclose(a.label_outside_share[cl, :, w], [0.75, 0.25], rtol=0, atol=4 * EPS)
    assert bits(a.label_share[:, :, cells.index("wall_surface")]) == bits(
        state.label_share[:, :, cells.index("wall_surface")]
    )
    assert bits(a.label_outside_share[:, :, bath]) == bits(state.label_outside_share[:, :, bath])


def test_clearance_at_a_washed_node_keeps_the_shares_the_wash_diluted():
    """FR-44 (D327): the labels, the wash and turnover at the washed node, a triple FR-44 newly
    admits, in NumPy (a parse and two calls; about a second).
    - **The composite's event stage at 0.02 s** half washes the well for a rich buffer (the
      router's wash-form event, the wash's world re-declared through the takeover, D437). It
      dilutes S's shares exactly: label_shares.exchange on the bound amounts and the router's own
      records.
    - **Turnover's half-step** then clears S at the well at 1 /s. That is a reported loss with no
      arrivals, so it keeps those shares bit for bit while S's amount there falls."""
    from cells.definitions import pump_composite_spec as cs
    from cells.registry.models import get_model

    raw = wfx.well(sites=False, dt=0.01, end=0.1)
    raw = fx.with_turnover(raw, [("clear", "well", "clearance")], [("clear", None, [(0.0, 1.0)])])
    raw = takeover.router_side(  # The router in the wash's place (D437).
        wfx.with_wash(raw, ["well"], [(0.02, "well", 0.5, {wfx.TRACER: 1e-5})])
    )
    spec = parse_spec(
        with_labels(raw, [(wfx.TRACER, ("base", "cohort"), {"well": {"base": 2 / 3,
                                                                     "cohort": 1 / 3}})])
    )  # fmt: skip
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    control = model.CONTROL_TYPE(*(v[0] for v in cs.control_values(spec, [0.02])))
    washed, ok = event_stage(model, state, control, p)
    assert ok
    w = [c.id for c in spec.model.extracellular].index("well")
    rows = p.label_rows
    at = np.arange(p.outside_active.shape[0]) == w
    n0 = (p.extracellular_amount_reference + state.extracellular_amount_increment)[rows]
    removed = np.where(at, washed.routing_last_removed_fmol[rows], 0.0)
    supplied = np.where(at, washed.routing_last_supplied_fmol[rows], 0.0)
    expected = ls.exchange(state.label_outside_share, n0, removed, supplied, p.label_present, xp=np)
    assert bits(washed.label_outside_share) == bits(expected)
    assert washed.label_outside_share[0, 1, w] < 1 / 3  # Diluted: the buffer joined the base.
    turnover = next(
        op for op in model.splits if op.LAW_ID == "cells.operator.scheduled_species_turnover@1"
    )
    cleared, ok = model._half_step(turnover, washed, 0.5 * spec.execution.dt, control, p, xp=np)
    assert ok is None or bool(ok)
    assert bits(cleared.label_outside_share) == bits(washed.label_outside_share)
    s = list(spec.model.species_ids).index(wfx.TRACER)
    assert (
        cleared.extracellular_amount_increment[s, w] < washed.extracellular_amount_increment[s, w]
    )


def test_each_source_takes_its_own_schedule_or_its_species(monkeypatch):
    """D296's per-source arrivals (species_labels.source_controls): a source with a schedule of
    its own takes it, by step index; another takes its species' window; a source of an unlabelled
    species, and padding, take none."""
    from types import SimpleNamespace

    from cells.operators import species_labels as labels

    reporter = SimpleNamespace(
        label_sources=lambda d: (
            ("chain_a", "R", "cell_0"),
            ("chain_b", "R", "cell_0"),
            ("q", "Q", None),
        )
    )
    monkeypatch.setattr(labels, "reporters", lambda spec, flag: ((reporter, None),))
    declaration = labels.Labels(LAW, (labels.Labelled("R", ("base", "w", "chain_a:w"), ()),))
    schedule = (
        (("R", ""), ((0.0, "base"), (0.2, "w"))),
        (("R", "chain_a"), ((0.0, "base"), (0.2, "chain_a:w"))),
    )
    times = np.arange(5) * 0.1
    out = labels.source_controls(None, declaration, schedule, times)
    assert out.shape == (5, 1, 3, 3)
    assert out[:, 0, 0].argmax(axis=1).tolist() == [0, 0, 2, 2, 2]  # Its own: from 0.2 on.
    assert out[:, 0, 1].argmax(axis=1).tolist() == [0, 0, 1, 1, 1]  # Its species' window.
    assert not out[:, 0, 2].any()  # Q is not labelled.


def replaced_world():
    """One cell whose occupant a template replaces at 2 ms, S labelled, its arrivals joining
    "newcomer" from that step."""
    raw = fx.world(faces=(), concentrations_mM={"cell_0": 1.0}, end=0.004, dt=1e-3)
    template = fx.template(raw, "cell_0", "fresh", s_mM=2.0)
    raw = fx.with_replacement(raw, [template], [(0.002, "cell_0", "fresh", "carrier_1")])
    return labelled_s(raw, labels=("base", "newcomer"), arrivals=[("S", [(0.002, "newcomer")])])


def stage_three_world(kind):
    """S labelled in the face-free world: secreted by exchange (first-order export into ecs_0), or
    relaxing with P through a passive route in the cell (P labelled too)."""
    raw = face_free()
    if kind == "exchange":
        raw = fx.with_exchange(
            raw,
            [("secrete", "contact_0", "export", "first_order")],
            [("secrete", "cell_0", [(0.0, 5.0)])],
        )
        return labelled_s(raw, initial={"cell_0": {"base": 0.25, "new": 0.75}})
    raw = add_inventory_species(
        raw, "P", trace_mM=1e-3, diffusivity_m2_per_s=fx.D_S, floor_fmol=fx.FLOOR_FMOL
    )
    raw = rfx.with_reactions(
        raw,
        [rfx.species("S", moieties={"X": 1}), rfx.species("P", moieties={"X": 1}, mu=-1.0)],
        [rfx.passive("relax", {"cells": ["cell_0"]}, {"S": 1}, {"P": 1}, 50.0)],
        rfx.always(["relax"]),
    )
    return with_labels(
        raw,
        [("S", ["base", "new"], {"cell_0": {"base": 0.25, "new": 0.75}}), ("P", ["base"], {})],
    )


@pytest.mark.parametrize("kind", ["exchange", "passive"])
def test_stage_three_reports_follow_the_material(kind):
    """FR-42's stage 3 (the lead's leaves for exchange's and the reactions' files; NumPy, no world
    compiled): with labels each half-step's state and validity are bit for bit the unlabelled
    call's; the owner's update closes at rounding and keeps the shares a partition. Exchange's
    export carries the cell's shares to the node; the passive route's reverse flux makes new S
    at S's arrival label (the base), which dilutes the labelled share, and its forward flux makes
    new P at P's."""
    from cells.definitions import pump_composite_spec as cs
    from cells.registry.models import get_model

    spec = parse_spec(stage_three_world(kind))
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    control = model.CONTROL_TYPE(*(np.asarray(v)[0] for v in cs.control_values(spec, [0.0])))
    (op,) = [o for o in model.operators if o in model.label_reporters]
    labels = model.label_owner.labels(control, p)
    for _ in range(20):
        plain, ok = op.half_step(state, 5e-4, control, p, xp=np)
        new, ok2, moves = op.half_step(state, 5e-4, control, p, xp=np, labels=labels)
        assert bool(ok) and bool(ok2)
        assert all(bits(a) == bits(b) for a, b in zip(plain, new, strict=True))
        state = model.label_owner.advance(state, new, moves, p, xp=np)
    assert np.asarray(state.label_closure_relative).max() <= 64 * EPS
    for shares in (np.asarray(state.label_share), np.asarray(state.label_outside_share)):
        assert np.all(shares >= 0) and np.abs(shares.sum(axis=1) - 1).max() <= 64 * EPS
    if kind == "exchange":
        node = np.asarray(state.label_outside_share)[0, :, 1]  # ecs_0, after the bath.
        assert node[1] > 0.5  # The cell's 3/4 arrived over the node's own unlabelled trace.
        assert np.asarray(state.label_share)[0, :, 0].tolist() == [0.25, 0.75]  # Kept exactly.
    else:
        shares = np.asarray(state.label_share)[:, :, 0]
        assert 0.5 < shares[0, 1] < 0.75  # S: diluted by its base material made from P.
        assert shares[1].tolist() == [1.0, 0.0]  # P: its own arrival label, the base.


def test_a_replaced_slot_takes_the_newcomer_label():
    """D296 (the lead's leave for replacement@1's event, in NumPy, no world compiled): with labels
    the event's state and validity are bit for bit the unlabelled call's, it reports the slot it
    replaced, and the owner gives that slot's S the label in force at the event, the newcomer's,
    recording what left by label (erratum E); the records are zero-size without a replacement."""
    from cells.definitions import pump_composite_spec as cs
    from cells.registry.models import get_model

    spec = parse_spec(replaced_world())
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    controls = cs.control_values(spec, [0.002])
    control = model.CONTROL_TYPE(*(np.asarray(v)[0] for v in controls))
    op = model.operators[0]
    plain, ok = op.event(state, control, p, xp=np)
    new, ok2, replaced = op.event(state, control, p, xp=np, labels=p.label_rows)
    assert bool(ok) and bool(ok2) and replaced.tolist() == [True]
    assert all(bits(a) == bits(b) for a, b in zip(plain, new, strict=True))
    owner = model.label_owner
    assert np.asarray(state.label_share)[0, :, 0].tolist() == [1.0, 0.0]
    after = owner.advance_event(state, new, replaced, control, p, kind="replaced", xp=np)
    assert np.asarray(after.label_share)[0, :, 0].tolist() == [0.0, 1.0]
    s = list(spec.model.species_ids).index("S")  # What left (erratum E): S's 1 fmol, all base.
    leaving = float(p.amount_reference[s, 0] + state.amount_increment[s, 0])
    assert np.asarray(after.label_removed_fmol)[0, :, 0].tolist() == [leaving, 0.0]
    assert np.asarray(state.label_pool_removed_fmol).shape[0] == 0  # No pool reporter.
    unreplaced = get_model(parse_spec(labelled_s(face_free())).model).initial_values(
        parse_spec(labelled_s(face_free()))
    )[0]
    assert np.asarray(unreplaced.label_removed_fmol).shape[0] == 0  # Zero-size: no event.


# ------------------------------------------------------------------ one compiled world

H = 1 / 64  # dt, exact in binary, so every time below is a grid point exactly.
TS, TE, END = 16 * H, 32 * H, 64 * H  # S's window [0.25, 0.5) and the end, 1.0 s.
TR = 48 * H  # The cohort's label reused from 0.75 s to the end: its older material survives.
WINDOWS = ((TS, TE), (TR, END))
OBSERVE = [0.0, TS, TS + H, TE, TE + H, TR, END]
# The -N^2 reference in five independent pools: 2A -> B at k = 0.5 /(mM s) in the 1 pL cell, so
# dN/dt = -N^2 in fmol and s, each A's per-molecule loss rate its concentration in mM per s:
# (mM, labels, the cell's initial shares).
POOLS = {
    "A1": (3.0, ["all"], {"all": 1.0}),
    "A2": (3.0, ["older", "new"], {"older": 2 / 3, "new": 1 / 3}),
    "A3": (3.0, ["base", "x", "y", "empty"], {"base": 0.5, "x": 0.3, "y": 0.2}),
    "A4": (57.6, ["older", "new"], {"older": 0.9, "new": 0.1}),  # dt L = 0.9: the stage edge.
    "A5": (1e-6, ["older", "new", "empty"], {"older": 0.25, "new": 0.75}),  # Near the trace.
}
P, K = 0.4, 0.5  # S in the cell: production (fmol/s) and clearance (1/s), turnover, exact.
SOURCE, SINK = 0.2, 0.3  # S at the outside node: a source (mM/s in 1 pL) and a sink (1/s).
C_SINK = 2.0  # C, the second population, unlabelled: its own first-order loss (1/s).
# FR-58's compiled world (docs/EXCHANGEABLE_LABEL_DESIGN.md §10): G-X + H <-> G + H-X, passive at
# k_f = 1 /s and equal potentials, in the 1 pL cell (1 fmol each: FR-58's example) and at the 1 pL
# outside node (G-X and G 1 fmol, H and H-X 3), so every amount stays at its start. X is on G-X and
# H-X; Y, G's own body, on G-X and G. All of each label starts on G-X (mM in the cell, at ecs_0).
GROUP_SPECIES = {"GX": (1.0, 1.0), "H": (1.0, 3.0), "G": (1.0, 1.0), "HX": (1.0, 3.0)}
# Their own moieties (the pools hold X already): Xg is group X, and Gb, G's body, is group Y.
GROUP_MOIETIES = {
    "GX": {"Gb": 1, "Xg": 1},
    "H": {"Hb": 1},
    "G": {"Gb": 1},
    "HX": {"Hb": 1, "Xg": 1},
}
# §10's frozen values at 1 s (fmol): the scheme's own, SSPRK(3,3) at 128 half-steps of 1/128 s
# (reference.py, 60-digit), and the analytic exchange curve beside them.
GROUP_FROZEN = {
    ("X", "HX", "cell_0"): (0.43233238016329959, 0.43233235838169365),
    ("Y", "G", "cell_0"): (0.43233238016329959, 0.43233235838169365),
    ("X", "HX", "ecs_0"): (0.73626334247154521, 0.73626327083344936),
    ("Y", "G", "ecs_0"): (0.49876065704460395, 0.49876062391166682),
}


def world():
    """The face-free world: S (turnover in the cell, reactions at ecs_0), C and the pools."""
    raw = fx.world(
        faces=(),
        concentrations_mM={"cell_0": 1.0, "ecs_0": 0.5},
        end=END,
        dt=H,
        observation_times=OBSERVE,
    )
    extra = {"C": 2.0, **{name: mM for name, (mM, _, _) in POOLS.items()}, "B": None}
    for name, mM in extra.items():
        raw = add_inventory_species(
            raw,
            name,
            trace_mM=fx.TRACE_mM,
            diffusivity_m2_per_s=fx.D_S,
            floor_fmol=fx.FLOOR_FMOL,
            concentrations_mM=None if mM is None else {"cell_0": mM},
        )
    for name, (cell_mM, node_mM) in GROUP_SPECIES.items():  # FR-58's four.
        raw = add_inventory_species(
            raw,
            name,
            trace_mM=fx.TRACE_mM,
            diffusivity_m2_per_s=fx.D_S,
            floor_fmol=fx.FLOOR_FMOL,
            concentrations_mM={"cell_0": cell_mM, "ecs_0": node_mM},
        )
    raw = fx.with_turnover(
        raw,
        [("make", "cell_0", "production"), ("clear", "cell_0", "clearance")],
        [("make", "cell_0", [(0.0, P)]), ("clear", "cell_0", [(0.0, K)])],
    )
    node, cell = {"outside": ["ecs_0"]}, {"cells": ["cell_0"]}
    reactions = [
        rfx.mass_action("source", node, {}, {"S": 1}, SOURCE),
        rfx.mass_action("sink", node, {"S": 1}, {}, SINK),
        rfx.mass_action("sink_c", cell, {"C": 1}, {}, C_SINK),
        *(rfx.mass_action(f"decay_{n}", cell, {n: 2}, {"B": 1}, 0.5) for n in POOLS),
        rfx.passive(
            "swap", {"cells": ["cell_0"], "outside": ["ecs_0"]}, {"GX": 1, "H": 1},
            {"G": 1, "HX": 1}, 1.0,
        ),  # fmt: skip
    ]
    species = [rfx.species("S", moieties={"Y": 1}), rfx.species("C", moieties={"Z": 1})]
    species += [rfx.species(name, moieties={"X": 1}) for name in POOLS]
    species.append(rfx.species("B", moieties={"X": 2}))
    species += [rfx.species(name, moieties=GROUP_MOIETIES[name]) for name in GROUP_SPECIES]
    return rfx.with_reactions(raw, species, reactions, rfx.always([r["id"] for r in reactions]))


def with_groups(raw):
    """FR-58's groups on the compiled world: X on G-X and H-X, and Y (G's own body) on G-X and G,
    each with every label starting on G-X, at both nodes."""
    out = copy.deepcopy(raw)
    (owner,) = [o for o in out["model"]["operators"] if o["law"] == LAW]
    start = [dict(node=n, shares={"tracer": 1.0}) for n in ("cell_0", "ecs_0")]
    owner["groups"] = [
        dict(
            id=group,
            moiety=moiety,
            labels=["unlabelled", "tracer"],
            carriers=[
                dict(species="GX", copies=1, initial=copy.deepcopy(start)),
                dict(species=other, copies=1, initial=[]),
            ],
        )
        for group, moiety, other in (("X", "Xg", "HX"), ("Y", "Gb", "G"))
    ]
    return out


def labelled(raw, groups=True):
    """The pools as declared (no arrivals), and S with a window of arrivals into its cohort; and
    FR-58's groups, unless groups is False (the D148 round's world, which the base must parse)."""
    pools = [(n, labels, {"cell_0": s}) for n, (_, labels, s) in POOLS.items()]
    out = with_labels(
        raw,
        [*pools, ("S", ["base", "cohort", "empty"], {"ecs_0": {"base": 0.25, "cohort": 0.75}})],
        [("S", [(0.0, "base"), (TS, "cohort"), (TE, "base"), (TR, "cohort")])],
    )
    return with_groups(out) if groups else out


@pytest.fixture(scope="module")
def runs():
    raw = world()
    spec = parse_spec(labelled(raw))
    return spec, run(spec), run(parse_spec(raw))


def test_labels_leave_every_record_of_the_unlabelled_run(runs):
    """Every field, observation and diagnostic, bit for bit (FR-42's check 1 and check 3: C, the
    unlabelled population, keeps its own trajectory; so does each labelled one)."""
    from cells.records import run_view
    from cells.registry.models import get_model

    spec, labelled_run, plain = runs
    same_physics(labelled_run, plain)
    assert np.all(np.asarray(labelled_run.observations.label_closure_relative) <= 64 * EPS)
    # The run view takes the owner's two axes' sets and its label switches as events.
    run_view.prepare(spec, layout=get_model(spec.model).initial_values(spec)[1])


def test_minus_n_squared_keeps_the_shares_and_the_cohort_is_a_quarter(runs):
    """No arrivals: every pool's shares are kept bit for bit, as declared, so the reference's new
    cohort is 1/3 of N(1) = 3/4 (blank subtraction would give 1/12); SSPRK(3,3) at dt = 1/64 puts
    N(1) within 4e-7 of 3/4."""
    spec, labelled_run, _ = runs
    share = np.asarray(labelled_run.observations.label_share)  # [time, species, label, cell]
    for i in range(share.shape[0]):
        assert bits(share[i, : len(POOLS)]) == bits(share[0, : len(POOLS)])
    width = share.shape[2]
    for j, (_, labels, given) in enumerate(POOLS.values()):
        declared = [given.get(label, 0.0) for label in labels] + [0.0] * (width - len(labels))
        assert bits(share[0, j, :, 0]) == bits(np.asarray(declared))
    n = np.asarray(labelled_run.observations.amount)[:, list(spec.model.species_ids).index("A2"), 0]
    assert abs(n[-1] - 0.75) < 1e-6
    assert abs(n[-1] * share[-1, 1, 1, 0] - 0.25) < 1e-6


def arrived(t, rate, loss):
    """What a constant arrival rate into each of WINDOWS (the arrivals of the steps that start in
    it) leaves at t under a first-order loss: each window's own, carried to t."""
    return sum(
        (rate / loss)
        * -math.expm1(-loss * min(max(t - a, 0.0), b - a))
        * math.exp(-loss * max(t - b, 0.0))
        for a, b in WINDOWS
    )


def cell_cohort(t):
    """The windows' production in the cell, cleared at K."""
    return arrived(t, P, K)


def node_cohort(t):
    """The node's initial 3/4 and the windows' source, each lost at SINK."""
    return 0.75 * 0.5 * math.exp(-SINK * t) + arrived(t, SOURCE, SINK)


def test_a_window_follows_its_cohort_exactly_at_both_boundaries(runs):
    """FR-42's check 2, with older material present, and the label reused for a second window, so
    its first window's survivors count with the second's arrivals: in the cell, where turnover's
    half-steps and the update are both exact, at rounding of the analytic solution; at the node,
    at SSPRK(3,3)'s accuracy."""
    spec, labelled_run, _ = runs
    s, j = list(spec.model.species_ids).index("S"), len(POOLS)
    obs = labelled_run.observations
    cell = np.asarray(obs.amount)[:, s, 0] * np.asarray(obs.label_share)[:, j, 1, 0]
    node = (
        np.asarray(obs.extracellular_amount)[:, s, 1]
        * np.asarray(obs.label_outside_share)[:, j, 1, 1]
    )
    for i, t in enumerate(OBSERVE):
        assert cell[i] == pytest.approx(cell_cohort(t), rel=1e-13, abs=0), t
        assert node[i] == pytest.approx(node_cohort(t), rel=1e-9), t
    assert cell[1] == 0.0  # At the window's start nothing has arrived yet.
    assert cell[2] == pytest.approx((P / K) * -math.expm1(-K * H), rel=1e-13)  # Its first step.
    assert cell[4] == pytest.approx(cell[3] * math.exp(-K * H), rel=1e-13)  # The end's step: none.
    assert cell[5] == pytest.approx(cell[3] * math.exp(-K * (TR - TE)), rel=1e-13)  # Survivors.
    shares = np.asarray(obs.label_share)[:, j, :, 0]
    assert np.all(shares[:, 2:] == 0.0)  # The empty label and the padding.
    assert np.all(np.abs(shares.sum(axis=1) - 1) <= 64 * EPS)  # All of S's material.


def test_groups_carry_the_label_through_the_exchange(runs):
    """FR-58 (docs/EXCHANGEABLE_LABEL_DESIGN.md §10; K1): at 1 s, each group's label on each
    carrier is §10's frozen scheme value at rounding, at both nodes, and within its stated size of
    the analytic exchange curve. Each label's total stays 1 fmol within the rounding class, 32 (S
    + 8) u times the copies (S the half-steps), the exchange's net extent is exactly 0, and its
    amounts, heat and work are the unlabelled run's bit for bit (the first test's twin). The
    readout, group_amounts, gives the same copies from the saved columns."""
    from cells.assays.group_amounts import group_amounts
    from cells.definitions import pump_composite_spec as cs
    from cells.operators import species_labels

    spec, labelled_run, _ = runs
    obs = labelled_run.observations
    entries = cs.entries(spec)
    (owner,) = [d for o, d, _ in entries if o.LABEL_OWNER]
    reactions = "cells.operator.local_species_reactions@1"
    (network,) = [d for o, d, _ in entries if o.LAW_ID == reactions]
    rows = [r.id for r in species_labels.labelled_rows(owner)]
    ids = list(spec.model.species_ids)
    nodes = {
        "cell_0": ("amount", "label_share", 0),
        "ecs_0": ("extracellular_amount", "label_outside_share", 1),
    }
    readout = group_amounts(
        spec,
        dict(
            observation_times=np.asarray(spec.experiment.observation_times),
            observed_amount=np.asarray(obs.amount),
            observed_extracellular_amount=np.asarray(obs.extracellular_amount),
            observed_label_share=np.asarray(obs.label_share),
            observed_label_outside_share=np.asarray(obs.label_outside_share),
        ),
    )
    for (group, carrier, node), (scheme, analytic) in GROUP_FROZEN.items():
        amount, share, k = nodes[node]
        j = rows.index(f"{group}/{carrier}")
        n = np.asarray(getattr(obs, amount))[-1, ids.index(carrier), k]
        value = n * np.asarray(getattr(obs, share))[-1, j, 1, k]
        assert value == pytest.approx(scheme, rel=1e-12, abs=1e-15), (group, carrier, node)
        assert abs(value - analytic) < 1e-7, (group, carrier, node)  # Third order at 1/64 s.
        side = "cells" if node == "cell_0" else "outside"
        assert readout["groups"][group]["carriers"][carrier][side][node]["tracer"][-1] == value
    u, steps = 2.0**-53, 128
    for group, others in (("X", ("GX", "HX")), ("Y", ("GX", "G"))):
        for amount, share, k in nodes.values():
            total = sum(
                np.asarray(getattr(obs, amount))[:, ids.index(c), k]
                * np.asarray(getattr(obs, share))[:, rows.index(f"{group}/{c}"), 1, k]
                for c in others
            )
            assert np.all(np.abs(total - 1.0) <= 32 * (steps + 8) * u), (group, k)
    routes = [f"{r.reaction}:{r.node}" for r in network.routes]
    extent = np.asarray(obs.reaction_extent_fmol)[-1]
    assert all(extent[k] == 0.0 for k, r in enumerate(routes) if r.startswith("swap:"))
    assert np.all(np.asarray(obs.label_closure_relative) <= 64 * EPS)


# ------------------------------------------------------------------ refused definitions


def face_free():
    return fx.world(faces=(), concentrations_mM={"cell_0": 1.0}, end=0.004, dt=1e-3)


def labelled_s(raw, labels=("base", "new"), initial=None, arrivals=()):
    return with_labels(raw, [("S", list(labels), initial or {})], arrivals)


def mover(kind, *, finite=True):
    """A transporter kind's moved role Y, or its fuel's ATP, labelled (tests/unit/
    test_transporter_kind.py's held world; finite fuel takes the population axis): the kinds'
    hook (D303 item 6) admits the role, which crosses, and refuses the fuel, which its law changes
    at one end only."""
    from cells.definitions import pump_composite_spec as cs
    from cells.kinds import transporter
    from tests.unit import test_transporter_kind as tk

    fuel = dict(tk.population()["fuel"], kind=transporter.FINITE if finite else transporter.HELD)
    raw = cs.frozen_definition(tk.held_world(tk.population(fuel=fuel)))
    return with_labels(raw, [("Y" if kind == "role" else "ATP", ["base"], {})])


def kinds_case(case):
    """(a labelled definition, the registry scope it parses in) refused by the kinds' hook (D303
    item 6): a kind's own label_refusals, the fail-closed rule or the central closure rule."""
    import dataclasses

    from cells.definitions import pump_composite_spec as cs
    from cells.kinds import passive_routes
    from cells.registry import kind_registry
    from tests.unit import test_cycle_kind as ck
    from tests.unit import test_neutral_labels_kinds as nk
    from validation.compartment_ph_engine import definitions as fr

    if case == "rectifier":
        raw = nk.kinds_world(labelled=False)
        raw["model"][passive_routes.MODEL_KEY].append(nk.RECTIFIER_NA)
        return with_labels(raw, [("Na", ["base"], {})]), contextlib.nullcontext()
    if case in ("net flow", "unequal"):
        entry = (
            ck.exchanger(law="seamtest.cycle.net_exchange@1") if case == "net flow" else nk.UNEQUAL
        )
        raw = cs.frozen_definition(ck.exchange_world(entry))
        return with_labels(raw, [("W", ["base"], {})]), nk.cycle_scope()
    if case == "fail-closed":
        kinds = kind_registry.KindRegistry()
        kinds.register(
            dataclasses.replace(
                passive_routes.PASSIVE_ROUTES, label_refusals=None, label_transfers=None
            )
        )
        return nk.face_world(), kind_registry.scope(kinds)
    if case == "closure":  # FR-4's world without FR-1's compartment operator, as a composite.
        raw = cs.frozen_definition(fr.development_world(fr.fr4_world()))
        return with_labels(raw, [("H", ["base"], {})]), contextlib.nullcontext()
    raise ValueError(case)


def producer_case(case):
    """FR-38's step-5 world with its producer derived (amendment G), changed to be refused."""
    from tests.unit.test_neutral_labels_events import chase

    raw = chase("derived")
    owner = next(o for o in raw["model"]["operators"] if o["law"] == LAW)
    producer = owner["species"][0]["producers"][0]
    if case == "hand-written":
        raw["experiment"]["label_arrivals"].append(
            dict(species="R", source="tx", schedule=[dict(time=0.0, label="base")])
        )
    elif case == "unknown":
        for entry in owner["species"]:
            entry["producers"][0]["source"] = "nope"
    else:
        producer["windows"].append({"label": "late", "from": 600.0, "to": 1800.0})
    return raw


REFUSED = {
    "a producer source's schedule written by hand (amendment G: one authority)": (
        lambda: producer_case("hand-written"),
        r"label_arrivals gives source tx's schedule by hand, and tx is a producer source",
    ),
    "a producer that is no source reporter's chain (amendment G)": (
        lambda: producer_case("unknown"),
        r"R's producer nope is no source reporter's chain at a cell",
    ),
    "a producer's windows overlapping (amendment G)": (
        lambda: producer_case("overlap"),
        r"producer tx's windows are distinct, inside the horizon, increasing and disjoint",
    ),
    "a transporter changes its finite fuel at one end only (the kinds' hook)": (
        lambda: mover("fuel"),
        r"cells.kind.transporter@1: transporter_0's mode cycle changes the labelled ATP at its N "
        r"end "
        r"only \(chemistry there, not a crossing\)",
    ),
    "a transporter changes its held fuel (the kinds' hook)": (
        lambda: mover("fuel", finite=False),
        r"cells.kind.transporter@1: transporter_0's law changes the labelled ATP at its N end, a "
        r"held "
        r"row \(its maintenance's new material is not reported\)",
    ),
    "an inward rectifier moves its row (the kinds' hook)": (
        lambda: kinds_case("rectifier"),
        r"cells.kind.passive_routes@1: rectifier_Na runs "
        r"cells.route.inward_rectifier_linear_driving_force@1, "
        r"whose flux has no one-way form",
    ),
    "a net-flow population changes its row (the kinds' hook)": (
        lambda: kinds_case("net flow"),
        r"exchanger_0 runs seamtest.cycle.net_exchange@1, a net-flow form with no one-way cycle "
        r"rates, "
        "and changes the labelled W",
    ),
    "a crossing's counts differ at its two ends (the kinds' hook)": (
        lambda: kinds_case("unequal"),
        r"p_unequal's mode cyc changes the labelled W by -2 at N and 1 at P, unequal counts",
    ),
    "a kind with a rates hook and no label_refusals (the kinds' hook, fail-closed)": (
        lambda: kinds_case("fail-closed"),
        r"cells.kind.passive_routes@1 has a rates hook and no label_refusals, so it is refused "
        r"while "
        r"any row is labelled \(fail-closed\)",
    ),
    "a closure holds the labelled row (the kinds' hook)": (
        lambda: kinds_case("closure"),
        r"H is held by cells.kind.rapid_proton_buffer@1's closure at cell_0, lumen",
    ),
    "a bath schedule changes amounts": (
        lambda: labelled_s(
            bfx.with_bath_schedule(
                fx.world(faces=(), concentrations_mM={"bath": 1e-5}, end=0.004, dt=1e-3),
                ["bath"],
                bfx.CARGO,
                [(2e-3, ["bath"], {"cargo": 5e-4})],  # Inside the dose's measured region.
            )
        ),
        r"its view changes species amounts \(no FR-42 stage plans it yet\)",
    ),
    "a retired label family (D300)": (
        lambda: dict(
            face_free(), model=dict(face_free()["model"], label_families=[{"id": "f", "rows": []}])
        ),
        r"unknown=\['label_families'\]",
    ),
    "a second label owner": (
        lambda: labelled_s(labelled_s(face_free())),
        r"Two operators declare the same experiment key",
    ),
    "a switch off the grid": (
        lambda: labelled_s(face_free(), arrivals=[("S", [(0.0, "base"), (1.5e-3, "new")])]),
        r"a label switch must be on the clock's grid \(within 4 ulps of k \* dt\) \(S at 0.0015\)",
    ),
    "a switch to an undeclared label": (
        lambda: labelled_s(face_free(), arrivals=[("S", [(0.0, "other")])]),
        r"S has no label 'other'",
    ),
    "shares that do not sum to 1": (
        lambda: labelled_s(face_free(), initial={"cell_0": {"base": 0.5, "new": 0.4}}),
        r"shares at cell_0 sum to 1",
    ),
    "shares at a held bath": (
        lambda: labelled_s(face_free(), initial={"bath": {"base": 1.0}}),
        r"a held bath",
    ),
}


def _part(law, **over):
    """A planted operator declaration (no class): the attributes operator_errors reads."""
    from types import SimpleNamespace

    base = dict(
        LAW_ID=law, LABEL_OWNER=False, LABEL_POOLS=False, EVENT=False, SPLIT=False,
        RETIRES=False, CLOSES=False, EVENT_REPLACES={}, STATE_RESETS=(), ENTITY_WRITES=(),
        VIEW_FIELDS=(), LABEL_EVENT=None, LABEL_HALF_STEP=None,
        event=lambda state, control, p, *, xp: None,
    )  # fmt: skip
    return SimpleNamespace(**(base | over))


def _labelled_event(state, control, p, *, xp, labels=None):
    return None


def test_a_pool_reporter_whose_event_reports_nothing_is_refused_beside_a_replacement(monkeypatch):
    """Erratum E, fail-closed (the owner's operator check on planted declarations, no world):
    beside a replacing event (one that swaps slots' amounts and reports them), a pool reporter
    whose event takes no labels could empty its pools unreported, so it is refused; one whose
    event takes labels= reports them, and without a replacing event neither is refused."""
    from cells.operators import species_labels as labels

    swap = _part("tests.operator.swap@1", EVENT=True, EVENT_REPLACES={"amount_increment": ()},
                 event=_labelled_event)  # fmt: skip
    pools = _part("tests.operator.pools@1", LABEL_POOLS=True, EVENT=True)
    message = "tests.operator.pools@1 beside cells.operator.neutral_arrival_labels@1 and a replacing event"
    for declared, refused in (
        ((swap, pools), True),
        (
            (
                swap,
                _part(
                    "tests.operator.pools@1", LABEL_POOLS=True, EVENT=True, event=_labelled_event
                ),
            ),
            False,
        ),
        ((pools,), False),
    ):
        entries = tuple((op, None, None) for op in declared)
        monkeypatch.setattr(labels.composite_spec, "entries", lambda spec, e=entries: e)
        assert any(message in e for e in labels.operator_errors(None)) == refused, declared


WRITES = {"extracellular_amount_increment": ("tests_out_fmol", "tests_in_fmol")}
KINDS = {  # FR-44: a planted event and the refusal it meets (None: admitted).
    "an exchanging event": (
        dict(EVENT=True, ENTITY_WRITES=WRITES, LABEL_EVENT="exchanged", event=_labelled_event),
        None,
    ),
    "an event writing amounts that takes no labels": (
        dict(EVENT=True, ENTITY_WRITES=WRITES),
        "report neither replaced slots nor a liquid exchange",
    ),
    "a labels-taking event with no report kind": (
        dict(EVENT=True, ENTITY_WRITES=WRITES, event=_labelled_event),
        "has no report kind",
    ),
    "an exchanging event that also replaces slots": (
        dict(
            EVENT=True,
            ENTITY_WRITES=WRITES,
            EVENT_REPLACES={"amount_increment": ()},
            LABEL_EVENT="exchanged",
            event=_labelled_event,
        ),
        "an exchanged report is an event's that writes amounts",
    ),  # fmt: skip
    "a report kind on an event that takes no labels": (
        dict(EVENT=True, ENTITY_WRITES=WRITES, LABEL_EVENT="exchanged"),
        "which only an event taking labels= has",
    ),
}


@pytest.mark.parametrize("case", sorted(KINDS))
def test_each_events_report_kind_agrees_with_its_declarations(case, monkeypatch):
    """FR-44, fail closed (the owner's operator check on planted declarations, no world). The
    composite passes each labels-taking event's report kind to the owner, which reads the report by
    it, so the kind must agree with the event's declarations (contract.label_event_error).
    - Admitted: an exchanging event.
    - Refused by name: an event that writes amounts and reports nothing, a labels-taking event
      with no kind, and a kind that its declarations contradict.
    The registered classes pass the same check when they register (check_declarations)."""
    from cells.operators import species_labels as labels

    over, message = KINDS[case]
    entries = ((_part("tests.operator.event@1", **over), None, None),)
    monkeypatch.setattr(labels.composite_spec, "entries", lambda spec: entries)
    found = labels.operator_errors(None)
    if message is None:
        assert found == []
    else:
        where = "tests.operator.event@1 beside cells.operator.neutral_arrival_labels@1"
        assert any(where in e and message in e for e in found), found


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_a_labelled_definition_is_refused_where_labels_cannot_follow_it(case):
    make, message = REFUSED[case]
    made = make()  # A definition, or (a definition, the registry scope it parses in).
    raw, scope = made if isinstance(made, tuple) else (made, contextlib.nullcontext())
    with scope, pytest.raises(ConfigError, match=message):
        parse_spec(raw)


# ------------------------------------------------------------------ admission by species (FR-44)
#
# D327 and D424 (operators/species_labels.py, "Admission by species"). Host only: planted
# declarations, parses and layouts, nothing compiled. The compiled twins of the site operator beside
# the owner and its four partners are tests/unit/test_neutral_labels_sites.py's.

SITES = "cells.operator.site_occupancy@1"
WASH = "cells.operator.scheduled_compartment_wash@1"  # The pinned builders' law (C4's subsets).
ROUTER = "cells.operator.liquid_routing@1"  # The wash's place in the qualified sets (D437).
COMPARTMENTS = "cells.operator.cell_owned_compartments@1"
EXPRESSION = "cells.operator.templated_polymerisation@1"
TURNOVER = "cells.operator.scheduled_species_turnover@1"
REACTIONS = "cells.operator.local_species_reactions@1"
NOT_TOGETHER = "operators not admitted together beside labels and a writer admitted by species"
PARTNER_VARIANT = "a partner's variant not admitted beside labels and a writer admitted by species"
CHANNEL = (
    "a channel population not admitted beside labels, its qualified set and a writer admitted by "
    "species"
)
CL_HALF = {"well": {"base": 0.5, "cohort": 0.5}}


def _writer(law, written, moves="conversion", populations=()):
    """A planted split writer of amounts that reports nothing, with its written rows, and its
    declaration (the populations the site operator's variants read)."""
    from types import SimpleNamespace

    op = _part(
        law,
        SPLIT=True,
        ROW_MOVES=moves,
        ENTITY_WRITES={"amount_increment": ("tests_fmol",)},
        half_step=lambda state, h, control, p, *, xp: None,
        written_rows=lambda spec, declaration: tuple(written),
    )
    return op, SimpleNamespace(populations=tuple(populations))


def _owner(*species):
    from types import SimpleNamespace

    declaration = SimpleNamespace(
        species=tuple(SimpleNamespace(id=s) for s in species), groups=()  # FR-58: none.
    )
    return _part(LAW, LABEL_OWNER=True), declaration


def _internalising_population():
    from types import SimpleNamespace

    return SimpleNamespace(
        id="r_int", internalisation_rate=0.1, owner_kind="patch", facing="outside"
    )


def _cell_facing_population():
    from types import SimpleNamespace

    return SimpleNamespace(id="k0", internalisation_rate=None, owner_kind="contact", facing="first")


def _exporting_expression():
    """A planted expression with an export and an outside degradation (amendment T's routes)."""
    from types import SimpleNamespace

    declaration = SimpleNamespace(
        exports=(SimpleNamespace(id="export_R"),),
        outside_degradations=(SimpleNamespace(id="deg_R_space_0"),),
    )
    return _part(EXPRESSION), declaration


BY_SPECIES_CASES = {  # (the planted entries besides the owner of S, the refusal's words or None)
    "a listed writer of unlabelled rows": ([_writer(SITES, [("L", "n")])], None),
    "a listed writer of a labelled row": (
        [_writer(SITES, [("S", "n"), ("L", "n")])],
        "it writes the labelled S: a writer admitted by species writes a labelled row",
    ),
    "a listed writer that declares no ROW_MOVES (today's words)": (
        [_writer(SITES, [("L", "n")], moves=None)],
        "it writes species amounts without reporting its one-way moves (no FR-42 stage plans it "
        "yet)",
    ),
    "a declared writer not on the list (today's words)": (
        [_writer("tests.operator.writer@1", [("L", "n")])],
        "tests.operator.writer@1 beside cells.operator.neutral_arrival_labels@1: it writes species "
        "amounts without reporting its one-way moves (no FR-42 stage plans it yet)",
    ),
    "a partner beside a listed writer": (
        [
            _writer(SITES, [("L", "n")]),
            (_part("cells.operator.scheduled_species_turnover@1"), None),
        ],
        None,
    ),
    "a non-partner beside a listed writer": (
        [_writer(SITES, [("L", "n")]), (_part("tests.operator.other@1"), None)],
        "tests.operator.other@1 beside cells.operator.neutral_arrival_labels@1 and "
        "cells.operator.site_occupancy@1 admitted by species: an operator not admitted beside "
        "labels and a writer admitted by species",
    ),
    "the compartments beside a listed writer (C4's set, anchored)": (
        [_writer(SITES, [("L", "n")]), (_part(COMPARTMENTS), None)],
        None,
    ),
    "C4's whole set beside a listed writer": (
        [_writer(SITES, [("L", "n")])]
        + [(_part(law), None) for law in (COMPARTMENTS, EXPRESSION, TURNOVER, ROUTER)],
        None,
    ),
    "expression beside a listed writer, no compartment declared (C4's anchor)": (
        [_writer(SITES, [("L", "n")]), (_part(EXPRESSION), None)],
        f"cells.operator.templated_polymerisation@1 beside {LAW} and {SITES} admitted by species: "
        f"{NOT_TOGETHER}",
    ),
    "the compartments with the reactions (in no one set together)": (
        [_writer(SITES, [("L", "n")]), (_part(COMPARTMENTS), None), (_part(REACTIONS), None)],
        f"{COMPARTMENTS}, {REACTIONS} beside {LAW} and {SITES} admitted by species: {NOT_TOGETHER}",
    ),
    "the compartments with expression that exports (a partner's variant)": (
        [_writer(SITES, [("L", "n")]), (_part(COMPARTMENTS), None), _exporting_expression()],
        f"{EXPRESSION} beside {LAW} and {SITES} admitted by species: {PARTNER_VARIANT}: an export "
        "or an outside degradation (export_R, deg_R_space_0)",
    ),
    "a listed writer's internalising population": (
        [_writer(SITES, [("L", "n")], populations=[_internalising_population()])],
        "a variant not admitted beside labels: an internalising population (r_int)",
    ),
    "a listed writer's population facing a cell": (
        [_writer(SITES, [("L", "n")], populations=[_cell_facing_population()])],
        "a variant not admitted beside labels: a population facing a cell (an inward patch face or "
        "a contact) (k0)",
    ),
}


@pytest.mark.parametrize("case", sorted(BY_SPECIES_CASES))
def test_a_split_writer_is_admitted_by_species_only_beside_its_partners(case, monkeypatch):
    """FR-44 step 3 (D327, D424; planted declarations, no world). A split writer that writes
    amounts and reports nothing is admitted beside the owner only on BY_SPECIES, with ROW_MOVES
    declared and no labelled species among its written rows (FR-43 part 3's written_rows). An
    undeclared writer and one off the list keep today's words. Beside an admitted writer the other
    operator laws must lie in one qualified set (FR-44 step 3's, or FR-49's C4, anchored on the
    compartments): a law in no set is refused by today's words, laws in no one set together by
    NOT_TOGETHER, and expression's exports by PARTNER_VARIANT; so are its internalising populations
    and those facing a cell."""
    from types import SimpleNamespace

    from cells.operators import species_labels as labels

    planted, words = BY_SPECIES_CASES[case]
    entries = tuple((op, declaration, None) for op, declaration in [_owner("S"), *planted])
    monkeypatch.setattr(labels.composite_spec, "entries", lambda spec: entries)
    spec = SimpleNamespace(model=SimpleNamespace(), execution=SimpleNamespace(field_solver=None))
    found = labels.operator_errors(spec)
    if words is None:
        assert found == [], found
    else:
        assert any(words in e for e in found), found


def _labelled_well(*species, **well):
    """The wash fixtures' well with its two site populations (their ligand S), the named species
    labelled base and cohort, Cl half and half at the well."""
    initial = {"Cl": CL_HALF}
    return with_labels(
        wfx.well(**well), [(name, ["base", "cohort"], initial.get(name, {})) for name in species]
    )


def _replaced_with_w():
    """FR-26's replaced-slot world: cell_1 replaced at 5 ms, a population on its contact patch reset
    by W (cells.operator.site_occupant_replacement@1), with Cl labelled."""
    from validation.tissue import site_occupancy_fixtures as sfx

    raw = sfx.replaced_sites([sfx.population("r1", patch="contact_1")], {"r1": (0.5, 1.0, None)})
    return with_labels(raw, [("Cl", ["base", "cohort"], {})])


def _labelled_sets():
    """FR-45's development world, two ligands on one shared set, with S labelled (no ligand)."""
    from validation.tissue import site_occupancy_fixtures as sfx

    raw = sfx.set_world(
        [sfx.member("p1", ligand="Q1"), sfx.member("p2", ligand="Q2")],
        [sfx.site_set()],
        node_mM={"Q1": 1e-3, "Q2": 1e-3},
    )
    return with_labels(raw, [("S", ["base", "cohort"], {})])


def _internalising_sites():
    """D150's face-free cell with one outward population on its contact that internalises into
    cell_0 (no labels)."""
    from validation.tissue import site_occupancy_fixtures as sfx

    return sfx.face_free_sites([sfx.population("r_int", k_int=0.1)])


def _inward_sites():
    """D150's face-free cell with one population on its contact patch's inward face, binding from
    cell_0 (no labels)."""
    from validation.tissue import site_occupancy_fixtures as sfx

    return sfx.face_free_sites([sfx.population("r_in", face="inside")])


def _sparse_labelled_well():
    raw = _labelled_well("Cl")
    raw["execution"]["field_solver"] = (
        "cells.solver.sparse_capacitive_reduction_gauged_damped_newton@1"
    )
    return raw


BY_SPECIES_REFUSED = {
    "a labelled site ligand": (
        lambda: _labelled_well(wfx.TRACER, "Cl"),
        "it writes the labelled S: a writer admitted by species writes a labelled row",
    ),
    "an internalising population (D424)": (
        lambda: with_labels(_internalising_sites(), [("Cl", ["base", "cohort"], {})]),
        "a variant not admitted beside labels: an internalising population (r_int)",
    ),
    "two contact populations, each facing a cell": (
        lambda: with_labels(_contact_world(), [("Cl", ["base", "cohort"], {})]),
        "a population facing a cell (an inward patch face or a contact) (k0, k1)",
    ),
    "an inward population, facing its patch's cell": (
        lambda: with_labels(_inward_sites(), [("Cl", ["base", "cohort"], {})]),
        "a population facing a cell (an inward patch face or a contact) (r_in)",
    ),
    "the replacement and its occupant reset, non-partners": (
        _replaced_with_w,
        "cells.operator.scheduled_cell_replacement@1, cells.operator.site_occupant_replacement@1 "
        "beside cells.operator.neutral_arrival_labels@1 and cells.operator.site_occupancy@1 "
        "admitted by species: an operator not admitted beside labels",
    ),
    "the sparse field solver, an inner-model option": (
        _sparse_labelled_well,
        "the field solver cells.solver.sparse_capacitive_reduction_gauged_damped_newton@1 beside "
        "cells.operator.neutral_arrival_labels@1 and cells.operator.site_occupancy@1 admitted by "
        "species: an inner-model option not admitted",
    ),
    "labels beside site sets (FR-45's partner rule, unchanged)": (
        _labelled_sets,
        "an operator not admitted beside site sets: cells.operator.neutral_arrival_labels@1",
    ),
}


@pytest.mark.parametrize("case", sorted(BY_SPECIES_REFUSED))
def test_beside_labels_a_writer_admitted_by_species_is_refused_by_name_where_unqualified(case):
    """FR-44 step 3 (D327, D424; parses only). The site operator stays refused beside the owner
    where it writes a labelled species, and beside an admitted one these are refused by name: an
    internalising population, a population facing a cell (a contact's, or an inward patch face's),
    every operator law but the four partners
    (cells.operator.scheduled_cell_replacement@1 and cells.operator.site_occupant_replacement@1
    here), and the inner model's later options (the sparse field solver here; the others are
    test_the_inner_models_later_options_are_refused_by_name). Labels beside shared site sets stay
    FR-45's refusal."""
    make, words = BY_SPECIES_REFUSED[case]
    with pytest.raises(ConfigError, match=re.escape(words)):
        parse_spec(make())


def test_the_site_operator_beside_labels_parses_where_its_ligand_is_unlabelled():
    """FR-44 step 3 (parses only): the wash fixtures' well with its sites and Cl labelled, its two
    populations on patches and, with the wall's sites owned by the well (FR-28), one on a node."""
    parse_spec(_labelled_well("Cl"))
    parse_spec(_labelled_well("Cl", wall="node"))


def _with_kind(raw, entry):
    from cells.kinds import passive_routes

    out = copy.deepcopy(raw)
    out["model"].setdefault(passive_routes.MODEL_KEY, []).append(entry)
    return out


KIND_ROWS = {  # A declared kind's route beside the labels and the site operator (D424's call 3).
    "on an unlabelled species (S, the ligand), admitted": (
        dict(id="s_route", patch="specimen_face", law="cells.route.passive_neutral_permeation@1",
             species=wfx.TRACER, permeability_m_per_s=1e-12),
        ("Cl",),
    ),
    "on a labelled species (Na), refused as today": (
        dict(id="rectifier_Na", patch="wall_specimen",
             law="cells.route.inward_rectifier_linear_driving_force@1", species="Na",
             g_ref_S_per_m2=1.0, k_ref_mM=5.0, v_half_V=0.01, slope_V=0.01),
        ("Na",),
    ),
}  # fmt: skip


@pytest.mark.parametrize("case", sorted(KIND_ROWS))
def test_a_declared_kind_beside_labels_and_sites_is_read_as_today(case):
    """FR-44 step 3 (D424's call 3; parses only): declared kinds stay admitted beside the owner and
    a writer admitted by species, under the owner's existing per-species checks
    (species_labels.in_step_errors). The well with its sites and a declared kind's route parses
    where the route moves an unlabelled species. Where it moves a labelled one the refusal is
    today's: the same message as the same world without the sites (an inward rectifier, whose flux
    has no one-way form)."""
    entry, species = KIND_ROWS[case]
    labelled = [(name, ["base", "cohort"], CL_HALF if name == "Cl" else {}) for name in species]
    raw = with_labels(_with_kind(wfx.well(), entry), labelled)
    if species == ("Cl",):
        parse_spec(raw)
        return
    with pytest.raises(ConfigError) as beside_sites:
        parse_spec(raw)
    with pytest.raises(ConfigError) as today:
        parse_spec(with_labels(_with_kind(wfx.well(sites=False), entry), labelled))
    assert str(beside_sites.value) == str(today.value)
    assert "rectifier_Na runs cells.route.inward_rectifier_linear_driving_force@1" in str(
        today.value
    )


@pytest.mark.parametrize(
    "option", ["one_way_records", "a blocked channel", "a shifted channel", "energy_check"]
)
def test_the_inner_models_later_options_are_refused_by_name(option):
    """FR-44 step 3 (D424): beside the owner and a writer admitted by species, the inner model's
    later options are refused by name, FR-45's list beside site sets (the sparse field solver is a
    parse row above). One-way records, a blocked channel and a declared voltage shift are set on
    the parsed well's model, so the fields read must be the model's own (replace refuses a field it
    lacks). X2 is attached after the definition's checks have run, so the world parses and its
    binding refuses it before any step."""
    from dataclasses import replace
    from types import SimpleNamespace

    from cells.definitions.energy_check_spec import CHECK_ID
    from cells.operators import species_labels as labels
    from cells.registry.models import get_model

    raw = _labelled_well("Cl")
    if option == "energy_check":
        raw["execution"]["energy_check"] = {"check": CHECK_ID, "integration_error_cap": 3e-3}
        spec = parse_spec(raw)
        with pytest.raises(
            ConfigError, match=re.escape("execution.energy_check (X2, D224) beside")
        ):
            get_model(spec.model).initial_values(spec)
        return
    spec = parse_spec(raw)
    m = spec.model
    if option == "one_way_records":
        changed, words = replace(m, one_way_records=(SimpleNamespace(),)), "own one_way records"
    elif option == "a blocked channel":
        blocked = SimpleNamespace(id="blocked", block=SimpleNamespace())
        changed, words = replace(m, channels=(*m.channels, blocked)), "a blocked channel population"
    else:
        shifted = SimpleNamespace(id="shifted", block=None, voltage_shift=SimpleNamespace())
        changed, words = replace(m, channels=(*m.channels, shifted)), "a declared voltage shift"
    found = labels.by_species_errors(replace(spec, model=changed))
    assert any(words in e and labels.OPTION in e for e in found), found


def _four_way(wash, monkeypatch):
    """C4's forms on an invented compartment world (validation/tissue/compartment_fixtures.py's
    loaded compartment: cell_0 loads S into lys_0 at ecs_0 through contact_0), with FR-49's two
    list entries patched into the compartments' admitted list: an outward population on the
    bounding patch binding S, unlabelled, with Cl labelled, and with `wash` a second finite node
    joined to cell_0 and washed (the four-way form) or none (the three-way form)."""
    from cells.operators import compartments
    from validation.tissue import compartment_fixtures as cfx
    from validation.tissue import site_occupancy_fixtures as sfx

    monkeypatch.setattr(compartments, "ADMITTED", (*compartments.ADMITTED, SITES, ROUTER))
    raw = cfx.loaded_compartment()
    if wash:
        m, e, x = raw["model"], raw["experiment"], raw["execution"]
        node = copy.deepcopy(next(n for n in m["extracellular"] if n["id"] == cfx.NODE))
        node["id"] = "well"
        m["extracellular"].append(node)
        x["extracellular_capacity"] = len(m["extracellular"])
        patch = copy.deepcopy(next(p for p in m["membranes"] if p["id"] == cfx.PATCH))
        patch.update(id="patch_cell_0_well", outside="well")
        m["membranes"].append(patch)
        x["membrane_capacity"] = len(m["membranes"])
        for c in [c for c in e["membrane_controls"] if c["membrane_id"] == cfx.PATCH]:
            e["membrane_controls"].append(dict(copy.deepcopy(c), membrane_id=patch["id"]))
        raw = takeover.router_side(  # The router in the wash's place (D437).
            wfx.with_wash(raw, ["well"], [(0.01, "well", 0.5, {wfx.TRACER: 1e-9})])
        )
    raw = sfx.with_site_occupancy(raw, [sfx.population("lumen_sites", patch=cfx.PATCH)])
    return with_labels(raw, [("Cl", ["base", "cohort"], {})])


@pytest.mark.parametrize("wash", [True, False], ids=["the four-way form", "without a wash"])
def test_fr44s_invented_world_loading_the_compartment_by_exchange_is_not_together(
    wash, monkeypatch
):
    """D424 and amendment 2: C4's one home is the partner rule, which admits the compartments
    beside the owner and the sites only within C4's qualified set. FR-44's invented compartment
    world loads its compartment by exchange, which lies in FR-44 step 3's set and not in C4's, so
    its four-way form and its three-way form without a wash stay refused, by NOT_TOGETHER, naming
    both laws. Parses only."""
    with pytest.raises(ConfigError) as refused:
        parse_spec(_four_way(wash, monkeypatch))
    message = str(refused.value)
    assert NOT_TOGETHER in message and COMPARTMENTS in message, message
    assert "cells.operator.scheduled_species_exchange@1" in message.split(NOT_TOGETHER)[0], message


def _c4_world(name):
    """FR-49's C4 worlds (validation/fr49/worlds_c4.py, pinned with the wash) and their variants,
    for the D327 rows, each on the router (_routed)."""
    return _routed(_c4_builder(name))


def _c4_builder(name):
    from validation.fr49 import worlds as fw
    from validation.fr49 import worlds_bc as wb
    from validation.fr49 import worlds_c4 as w4

    if name.startswith("subset:"):
        kept = [law for law in name.split(":")[1].split("+") if law]
        return w4.subset_world([*kept, COMPARTMENTS])
    owner = dict(patch=None, face=None)
    worlds_c4 = {
        "C4": lambda: w4.world_c4(),
        "C4's twin (no wash event)": lambda: w4.world_c4(event=False),
        "C4's unlabelled twin": lambda: w4.world_c4(labelled=False),
        "C4's unbound twin": lambda: w4.world_c4(bound=False),
        "C4's population owned by C's node (FR-28)": lambda: w4.world_c4(
            placement=dict(owner, node=fw.NODE)
        ),
        "C4's population at the washed well (FR-44's shape F)": lambda: w4.world_c4(
            placement=dict(patch=wb.W_PATCH)
        ),
        "C4's population inward on the bounding patch": lambda: w4.world_c4(
            placement=dict(face="inside")
        ),
        "expression, labels and the sites with no compartment declared": lambda: w4.without(
            w4.world_c4(), COMPARTMENTS
        ),
        "C4 with a gate-free K leak on the owner's wall": lambda: __import__(
            "validation.fr49.d327_probe", fromlist=["with_leak"]
        ).with_leak(w4.world_c4()),
    }
    return worlds_c4[name]()


C4_SUBSETS = [  # C4's qualified set's seven proper subsets that hold the compartments (A2.7).
    "subset:" + "+".join(kept)
    for size in (2, 1, 0)
    for kept in __import__("itertools").combinations((EXPRESSION, TURNOVER, WASH), size)
]
C4_ROWS = {  # world -> the refusal's words, or None where it parses.
    **dict.fromkeys(
        ["C4", "C4's twin (no wash event)", "C4's unlabelled twin", "C4's unbound twin"], None
    ),
    **dict.fromkeys(C4_SUBSETS, None),
    "C4's population owned by C's node (FR-28)": None,
    "C4's population at the washed well (FR-44's shape F)": None,
    "C4's population inward on the bounding patch": "a population facing a cell",
    "expression, labels and the sites with no compartment declared": NOT_TOGETHER,
    "C4 with a gate-free K leak on the owner's wall": CHANNEL,
}


@pytest.mark.parametrize("name", list(C4_ROWS))
def test_fr49s_c4_worlds_parse_or_are_refused_by_name(name):
    """Amendment 2 (D327): C4's four registered runs' worlds parse, the unlabelled twin's
    composition among them (it parsed before the lift, with no listed check: C4's unlabelled twin
    is its run). Each of C4's qualified set's seven proper subsets that hold the compartments
    parses, from C4's world with the other laws removed (A2.7's host rows). A population owned by
    C's node, or at the washed well, parses; one inward on the bounding patch, expression with no
    compartment declared, and C4 with a gate-free K leak (the lead's ruling: no registered world
    declares a channel beside C4's composition) are refused by name. Parses only."""
    words = C4_ROWS[name]
    if words is None:
        parse_spec(_c4_world(name))
    else:
        with pytest.raises(ConfigError, match=re.escape(words)):
            parse_spec(_c4_world(name))


def _contact_world():
    """Two cells joined by the gated junction j0, a population on each side of it (each faces its
    side's cell), and ecs_0 joined to cell_0."""
    from validation.tissue import site_occupancy_fixtures as sfx

    raw = fx.world(
        cells=(("cell_0", 1.0), ("cell_1", 1.0)),
        nodes=(("ecs_0", 1.0),),
        contacts=(("contact_0", "cell_0", "ecs_0"),),
        faces=(),
        junctions=(("j0", "cell_0", "cell_1"),),
        end=0.01,
        trace_mM=sfx.TRACE_mM,
        concentrations_mM=dict(cell_0=1e-3, cell_1=1e-3, ecs_0=1e-3),
    )
    pops = [
        sfx.population("k0", contact="j0", side="first"),
        sfx.population("k1", contact="j0", side="second"),
    ]
    return sfx.with_site_occupancy(raw, pops)


def _pools_and_rows(raw):
    """The site operator's pools on the host-bound layout, as (species, node) rows, against its
    written_rows (FR-43 part 3)."""
    from cells.definitions import pump_composite_spec as cs
    from cells.operators import site_occupancy as so
    from cells.registry.models import get_model

    spec = parse_spec(raw)
    _, p = get_model(spec.model).initial_values(spec)
    ids = list(spec.model.species_ids)
    cells = [c.id for c in spec.model.cells]
    outside = [c.id for c in spec.model.extracellular]
    pools = {
        (ids[r], (cells if k == so.CELL else outside)[n])
        for k, r, n in zip(
            np.asarray(p.site_pool_kind).tolist(),
            np.asarray(p.site_pool_row).tolist(),
            np.asarray(p.site_pool_node).tolist(),
            strict=True,
        )
    }
    ((op, declaration, _),) = [e for e in cs.entries(spec) if e[0].LAW_ID == SITES]
    return pools, set(op.written_rows(spec, declaration))


COMPLETENESS = {
    "two patch populations (the well)": lambda: wfx.well(),
    "a node-owned population (the well's wall, FR-28)": lambda: wfx.well(wall="node"),
    "two contact populations": _contact_world,
    "an internalising population": _internalising_sites,
}


@pytest.mark.parametrize("world", sorted(COMPLETENESS))
def test_the_site_operators_pools_are_its_written_rows(world):
    """FR-44 step 3's admission reads the site operator's written_rows, so they must be every row
    its half-steps write. Its half-steps write amounts only at its pools (site_pool_row and
    site_pool_node; every other entry is kept bit for bit by their select), so on the host-bound
    layout the pools equal the written rows: patch, node-owned, contact and internalising
    populations (no labels: the site operator alone)."""
    pools, written = _pools_and_rows(COMPLETENESS[world]())
    assert pools == written, (sorted(pools), sorted(written))


def test_a_written_rows_that_misses_a_pool_is_caught(monkeypatch):
    """The comparison's plant: written_rows without an internalising population's receiving cell
    must differ from the pools."""
    from cells.operators import site_occupancy as so

    def facing_only(self, spec, declaration):
        m = spec.model
        return tuple(
            dict.fromkeys((p.ligand, so.facing_node(m, p)[1]) for p in declaration.populations)
        )

    monkeypatch.setattr(so.SiteOccupancy, "written_rows", facing_only)
    pools, written = _pools_and_rows(_internalising_sites())
    assert pools - written == {("S", "cell_0")}, (sorted(pools), sorted(written))


def _site_layout(raw):
    """The site operator's layout arrays of a definition, bound on the host (no step)."""
    from cells.registry.models import get_model

    spec = parse_spec(raw)
    layout = get_model(spec.model).initial_values(spec)[1]
    return {
        f: np.asarray(getattr(layout, f)) for f in type(layout)._fields if f.startswith("site_")
    }


def test_fr49s_c4_node_owned_population_binds_as_c4s_own_layout():
    """Amendment 2's D327 listing (host only, bound, no step). A population owned by C's node binds
    to the site layout of C4's patch population facing C, array for array, bit for bit: FR-28's
    layout identity in C4's world, World B's B6 form."""
    from validation.fr49 import worlds as fw
    from validation.fr49 import worlds_c4 as w4

    facing = _site_layout(_routed(w4.world_c4()))
    other = _site_layout(_routed(w4.world_c4(placement=dict(patch=None, face=None, node=fw.NODE))))
    assert len(facing) > 10 and facing.keys() == other.keys()
    same = {
        f: facing[f].dtype == other[f].dtype
        and facing[f].shape == other[f].shape
        and facing[f].tobytes() == other[f].tobytes()
        for f in facing
    }
    differ = [f for f, equal in same.items() if not equal]
    assert differ == [], differ
