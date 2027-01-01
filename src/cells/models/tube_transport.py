"""Two-layer upwind transport over a tube network, with a mixed-volume option.

All amounts in amol, concentrations in micromolar, liquid in pL and time in s.
A step reads one common old state. Mobile and stationary species share a ledger.
All inputs stay untouched on rejection. No reconstruction or clipping.
"""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import fsum, isfinite, ulp
from numbers import Integral
from types import MappingProxyType
from typing import Callable, Iterable, Mapping

from cells.models.tube_network import Network, _exact, _finite

LAYERS = (("core", 0.75), ("rim", 0.25))


@dataclass(frozen=True)
class Pool:
    node: int
    location: str  # core, rim, mixed or a declared stationary compartment
    species: str


@dataclass(frozen=True)
class Transfer:
    """Signed local 1:1 conversion or exchange. Use two entries for opposing gross rates."""

    donor: Pool
    receiver: Pool
    amol_s: float


Reaction = Callable[[Mapping[Pool, float], Mapping[Pool, float]], Iterable[Transfer]]


@dataclass(frozen=True)
class Transport:
    volume: tuple[float, ...]
    amount: dict[Pool, float | Fraction]
    concentration: dict[Pool, float]
    supplied: dict[Pool, float]
    removed: dict[Pool, float]
    converted: dict[Pool, float]
    faces: dict[tuple[int, str, str], float]  # (edge index, layer, species), signed amol
    radial: dict[Pool, float]  # keyed by core, positive to rim
    max_debit: float


def _fsum(values):
    try:
        total = fsum(values)
    except OverflowError as exc:
        raise ValueError("unresolved transport total") from exc
    if not isfinite(total):
        raise ValueError("unresolved transport total")
    return total


def _pool(p, n=None):
    if (
        not isinstance(p, Pool)
        or type(p.node) is not int
        or p.node < 0
        or (n is not None and p.node >= n)
        or not isinstance(p.location, str)
        or not p.location
        or not isinstance(p.species, str)
        or not p.species
    ):
        raise ValueError("invalid pool")


def _packet(x, y):
    """One binary64 transfer. Refuse a vanished nonzero product."""
    fx, fy = float(x), float(y)
    value = fx * fy
    if (not value and fx and fy) or not isfinite(value):
        raise ValueError("unresolved transfer packet")
    return value


def _concentration(amount, volume, exact_settlement=False):
    fv = float(volume)
    if fv <= 0:
        raise ValueError("unresolved layer volume")
    num, den = (amount, _exact(fv)) if exact_settlement else (float(amount), fv)
    try:
        value = float(num / den)
    except OverflowError as exc:
        raise ValueError("unresolved concentration") from exc
    if (num and not value) or not isfinite(value):
        raise ValueError("unresolved concentration")
    return value


def _exact_debit(total, stock, cap, reason):
    if total > _exact(cap) * stock:
        raise ValueError(reason)
    return float(total / stock) if total else 0.0


def _debit(packets, stock, cap, reason):
    """Check the unrounded gross sum against cap * old stock.

    Packets are the binary64 amounts actually handed between owners.
    Near the boundary, resolve even a subnormal excess with dyadic ratios.
    The rounded fraction returned here is only a diagnostic.
    """
    total = _fsum(packets)
    if total == 0:
        return 0.0
    stock_f = float(stock)
    limit = float(cap) * stock_f
    if not isfinite(limit) or abs(total - limit) <= 2 * max(ulp(total), ulp(limit)):
        return _exact_debit(sum(map(_exact, packets)), _exact(stock), cap, reason)
    if total > limit:
        raise ValueError(reason)
    return total / stock_f


class _Book:
    def __init__(self, amount, exact_settlement):
        if type(exact_settlement) is not bool:
            raise ValueError("expected boolean exact_settlement")
        self.exact_settlement = exact_settlement
        self.amount = dict(amount)
        _finite(*self.amount.values())
        for p, x in self.amount.items():
            _pool(p)
            if exact_settlement or isinstance(x, Fraction):
                # A NumPy integer stock may exceed the binary64 integer grid.
                self.amount[p] = _exact(int(x) if isinstance(x, Integral) else x)
                if x and not self.amount[p]:
                    raise ValueError("unresolved transport amount")
        if not self.amount or min(self.amount.values()) < 0:
            raise ValueError("invalid amounts")
        self.sent = defaultdict(list)
        self.received = defaultdict(list)
        self.converted = defaultdict(list)

    def move(self, a, b, x):
        _finite(x)
        if x < 0:
            a, b, x = b, a, -x
        self.sent[a].append(x)
        self.received[b].append(x)

    def reactions(self, h, transfers):
        for t in transfers:
            a, b = t.donor, t.receiver
            _pool(a)
            _pool(b)
            _finite(t.amol_s)
            if a == b or a.node != b.node or a not in self.amount or b not in self.amount:
                raise ValueError("expected two distinct declared local pools")
            x = _packet(h, t.amol_s)
            self.move(a, b, x)
            self.converted[a].append(-x)
            self.converted[b].append(x)

    def settle(self, cap):
        new = {}
        peak = 0.0
        for k, x in self.amount.items():
            out = self.sent[k]
            reason = "gross debit exceeds reserve"
            if self.exact_settlement:
                gross = sum(map(_exact, out))
                debit = _exact_debit(gross, x, cap, reason)
                new[k] = x - gross + sum(map(_exact, self.received[k]))
            else:
                debit = _debit(out, x, cap, reason)
                # Retain small remainders. Even fsum(out) can round to x.
                new[k] = _fsum((x, *(-d for d in out), *self.received[k]))
            peak = max(peak, debit)
            _finite(new[k])
            if new[k] < 0:
                raise ValueError("negative endpoint")
        return new, peak


def redistribute(
    amount: Mapping[Pool, float | Fraction],
    transfers: Iterable[Transfer],
    h: float,
    *,
    exact_settlement: bool = False,
):
    """Separate local stage, e.g. instantaneous partition. No borrowing from its credits."""
    _finite(h)
    if h <= 0:
        raise ValueError("nonpositive step")
    book = _Book(amount, exact_settlement)
    book.reactions(h, transfers)
    return book.settle(1.0)[0]


def carry(
    net: Network,
    h: float,
    *,
    volume,
    layered,
    species,
    amount: Mapping[Pool, float | Fraction],
    discharge,
    source,
    inlet=None,
    stationary=None,
    axial=None,
    radial=None,
    reaction: Reaction | None = None,
    replace_local: bool = False,
    cap: float = 0.90,
    exact_settlement: bool = False,
):
    """Advance a single explicit stage, including external port and reaction accounts.

    source is signed inflow. inlet maps (node, species) to incoming concentration.
    stationary maps each stationary pool to a fixed volume. axial gives total
    conductance per edge, split equally. radial gives conductance per layered node.
    Both are in pL/s. replace_local exchanges advected packets with external
    reservoirs at their respective local concentrations, disabling axial carriage.

    With exact_settlement=True the returned amounts are Fractions. Pass these
    unchanged and keep the flag on at each carry or redistribute stage. This
    preserves every accepted binary64 packet across steps. Liquid volumes,
    transfers, hook inputs and concentration readouts remain binary64.
    """
    n = net.size
    if isinstance(species, (str, bytes)):
        raise ValueError("invalid species list")
    species = tuple(species)
    inlet = {} if inlet is None else inlet
    stationary = {} if stationary is None else stationary
    axial = (0.0,) * len(net.edges) if axial is None else axial
    radial = (0.0,) * n if radial is None else radial
    if len(volume) != n or len(layered) != n or len(radial) != n or len(axial) != len(net.edges):
        raise ValueError("transport shape")
    _finite(h, cap, *volume, *axial, *radial, *inlet.values(), *stationary.values())
    if (
        h <= 0
        or not 0 < cap <= 1
        or min(volume) <= 0
        or min(*radial, *axial, 0.0) < 0
        or any(v <= 0 for v in stationary.values())
        or any(c < 0 for c in inlet.values())
    ):
        raise ValueError("invalid transport coefficients")
    if not all(type(x) is bool for x in (*layered, replace_local)):
        raise ValueError("expected boolean layer and control flags")
    if any(not layered[i] and radial[i] for i in range(n)):
        raise ValueError("radial exchange requires layers")
    if (
        not species
        or len(set(species)) != len(species)
        or any(not isinstance(s, str) or not s for s in species)
    ):
        raise ValueError("invalid species list")
    rate = net.balance(discharge, source)
    if any(
        not isinstance(k, tuple)
        or len(k) != 2
        or type(k[0]) is not int
        or not isinstance(k[1], str)
        for k in inlet
    ) or set(inlet) != {(i, s) for i, q in enumerate(source) if q > 0 for s in species}:
        raise ValueError("supply inlet concentrations on precisely the incoming ports")
    end = tuple(float(v) + float(h) * u for v, u in zip(volume, rate, strict=True))
    _finite(*end)
    if min(end) <= 0:
        raise ValueError("depleted volume")
    pools = dict(stationary)
    for p in stationary:
        _pool(p, n)
        if p.location in ("core", "rim", "mixed"):
            raise ValueError("invalid stationary pool")
    for i in range(n):
        for s in species:
            if layered[i]:
                pools[Pool(i, "core", s)] = pools[Pool(i, "rim", s)] = float(volume[i]) / 2
            else:
                pools[Pool(i, "mixed", s)] = float(volume[i])
    book = _Book(amount, exact_settlement)
    if book.amount.keys() != pools.keys():
        raise ValueError("pool ownership mismatch")
    c = {p: _concentration(book.amount[p], v, exact_settlement) for p, v in pools.items()}
    incoming = defaultdict(list)
    outgoing = defaultdict(list)
    capacity = defaultdict(list)
    faces = {}
    cross = {}

    def mobile(i, layer, s):
        return Pool(i, layer if layered[i] else "mixed", s)

    def packet(a, b, vol, replace=False):
        """Withdrawal and delivery at a common stage. Return the donor packet."""
        capacity[a].append(vol)
        x = _packet(vol, c[a])
        if replace:
            outgoing[a].append(x)
            incoming[b].append(_packet(vol, c[b]))
        else:
            book.move(a, b, x)
        return x

    for j, e in enumerate(net.edges):
        q = float(discharge[j])
        d = _packet(_packet(h, axial[j]), 0.5)
        for layer, f in LAYERS:
            vol = _packet(_packet(h, f), abs(q))
            for s in species:
                a, b = mobile(e.tail, layer, s), mobile(e.head, layer, s)
                x = (
                    packet(a, b, vol, replace_local)
                    if q >= 0
                    else -packet(b, a, vol, replace_local)
                )
                faces[j, layer, s] = _fsum((x, packet(a, b, d), -packet(b, a, d)))
    for i, supply in enumerate(map(float, source)):
        for s in species:
            for layer, f in LAYERS:
                p = mobile(i, layer, s)
                if supply > 0:
                    v = _packet(_packet(h, f), supply)
                    incoming[p].append(_packet(v, inlet[i, s]))
                elif supply < 0:
                    v = _packet(_packet(h, f), -supply)
                    outgoing[p].append(_packet(v, c[p]))
                    capacity[p].append(v)
            if layered[i]:
                a, b = Pool(i, "core", s), Pool(i, "rim", s)
                adv = _packet(h, _packet(rate[i], 0.25))
                mix = _packet(h, radial[i])
                drift = packet(a, b, adv) if adv >= 0 else -packet(b, a, -adv)
                cross[a] = _fsum((drift, packet(a, b, mix), -packet(b, a, mix)))
    for k, terms in incoming.items():
        book.received[k].extend(terms)
    for k, terms in outgoing.items():
        book.sent[k].extend(terms)
    if reaction is not None:
        old = book.amount
        if exact_settlement:
            old = {p: float(x) for p, x in book.amount.items()}
            if any(x and not old[p] for p, x in book.amount.items()):
                raise ValueError("unresolved reaction amount")
        book.reactions(h, reaction(MappingProxyType(old), MappingProxyType(c)))
    max_volume = max(
        (
            _debit(terms, pools[p], cap, "outgoing liquid and exchange exceed reserve")
            for p, terms in capacity.items()
        ),
        default=0.0,
    )
    new, peak = book.settle(cap)
    credit = {p: _fsum(incoming[p]) for p in new}
    loss = {p: _fsum(outgoing[p]) for p in new}
    converted = {p: _fsum(book.converted[p]) for p in new}
    conc = {
        p: _concentration(
            new[p],
            stationary[p] if p in stationary else end[p.node] / (2 if layered[p.node] else 1),
            exact_settlement,
        )
        for p in new
    }
    _finite(*conc.values(), *faces.values(), *cross.values())
    for s in {p.species for p in new}:
        keys = [p for p in new if p.species == s]
        if exact_settlement:
            # Compare the individual packets before rounding port and reaction totals.
            if sum(
                new[p]
                - book.amount[p]
                - sum(map(_exact, incoming[p]))
                + sum(map(_exact, outgoing[p]))
                - sum(map(_exact, book.converted[p]))
                for p in keys
            ):
                raise ValueError("unbalanced species packets")
        residual = _fsum(
            v
            for p in keys
            for v in (new[p], -float(book.amount[p]), -credit[p], loss[p], -converted[p])
        )
        if abs(residual) > 1e-12 * max(
            1.0, _fsum(v for p in keys for v in (book.amount[p], new[p]))
        ):
            raise ValueError("unresolved species balance")
    return Transport(
        end,
        new,
        conc,
        credit,
        loss,
        converted,
        faces,
        cross,
        max(peak, max_volume),
    )
