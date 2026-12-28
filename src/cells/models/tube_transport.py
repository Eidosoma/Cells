"""Two-layer upwind transport over a tube network, with a mixed-volume option.

All amounts in amol, concentrations in micromolar, liquid in pL and time in s.
A step reads one common old state. Mobile and stationary species share a ledger.
All inputs stay untouched on rejection. No reconstruction or clipping.
"""

from collections import defaultdict
from dataclasses import dataclass
from math import fsum
from types import MappingProxyType
from typing import Callable, Iterable, Mapping

from cells.models.tube_network import Network, _finite, _index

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
    amount: dict[Pool, float]
    concentration: dict[Pool, float]
    supplied: dict[Pool, float]
    removed: dict[Pool, float]
    converted: dict[Pool, float]
    faces: dict[tuple[int, str, str], float]  # (edge index, layer, species), signed amol
    radial: dict[Pool, float]  # keyed by core, positive to rim
    max_debit: float


class _Book:
    def __init__(self, amount):
        self.amount = dict(amount)
        _finite(*self.amount.values())
        if not self.amount or min(self.amount.values()) < 0:
            raise ValueError("invalid amounts")
        self.sent = defaultdict(float)
        self.received = defaultdict(float)
        self.converted = defaultdict(float)

    def move(self, a, b, x):
        _finite(x)
        if x < 0:
            a, b, x = b, a, -x
        self.sent[a] += x
        self.received[b] += x

    def reactions(self, h, transfers):
        for t in transfers:
            a, b = t.donor, t.receiver
            if a == b or a.node != b.node or a not in self.amount or b not in self.amount:
                raise ValueError("expected two distinct declared local pools")
            x = h * t.amol_s
            self.move(a, b, x)
            self.converted[a] -= x
            self.converted[b] += x

    def settle(self, cap):
        new = {}
        peak = 0.0
        for k, x in self.amount.items():
            debit = self.sent[k]
            if debit > cap * x:
                raise ValueError(f"gross debit exceeds reserve at {k}")
            if x:
                peak = max(peak, debit / x)
            new[k] = fsum((x, -debit, self.received[k]))
            _finite(new[k])
            if new[k] < 0:
                raise ValueError("negative endpoint")
        return new, peak


def redistribute(amount: Mapping[Pool, float], transfers: Iterable[Transfer], h: float):
    """Separate local stage, e.g. instantaneous partition. No borrowing from its credits."""
    _finite(h)
    if h <= 0:
        raise ValueError("nonpositive step")
    book = _Book(amount)
    book.reactions(h, transfers)
    return book.settle(1.0)[0]


def carry(
    net: Network,
    h: float,
    *,
    volume,
    layered,
    species,
    amount: Mapping[Pool, float],
    discharge,
    source,
    inlet=None,
    stationary=None,
    axial=None,
    radial=None,
    reaction: Reaction | None = None,
    replace_local: bool = False,
    cap: float = 0.90,
):
    """Advance a single explicit stage, including external port and reaction accounts.

    source is signed inflow. inlet maps (node, species) to incoming concentration.
    stationary maps each stationary pool to a fixed volume. axial gives total
    conductance per edge, split equally. radial gives conductance per layered node.
    Both are in pL/s. replace_local exchanges advected packets with external
    reservoirs at their respective local concentrations, disabling axial carriage.
    """
    n = net.size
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
    if set(inlet) != {(i, s) for i, q in enumerate(source) if q > 0 for s in species}:
        raise ValueError("supply inlet concentrations on precisely the incoming ports")
    end = tuple(v + h * u for v, u in zip(volume, rate, strict=True))
    _finite(*end)
    if min(end) <= 0:
        raise ValueError("depleted volume")
    pools = dict(stationary)
    for p in stationary:
        _index(p.node, n)
        if p.location in ("core", "rim", "mixed") or not p.location or not p.species:
            raise ValueError("invalid stationary pool")
    for i in range(n):
        for s in species:
            if layered[i]:
                pools[Pool(i, "core", s)] = pools[Pool(i, "rim", s)] = volume[i] / 2
            else:
                pools[Pool(i, "mixed", s)] = volume[i]
    book = _Book(amount)
    if book.amount.keys() != pools.keys():
        raise ValueError("pool ownership mismatch")
    c = {p: book.amount[p] / v for p, v in pools.items()}
    _finite(*c.values())
    credit = defaultdict(float)
    loss = defaultdict(float)
    capacity = defaultdict(float)
    faces = {}
    cross = {}

    def mobile(i, layer, s):
        return Pool(i, layer if layered[i] else "mixed", s)

    def packet(a, b, vol, replace=False):
        """Withdrawal and delivery at a common stage. Return the donor packet."""
        capacity[a] += vol
        x = vol * c[a]
        if replace:
            loss[a] += x
            credit[b] += vol * c[b]
        else:
            book.move(a, b, x)
        return x

    for j, e in enumerate(net.edges):
        q = discharge[j]
        for layer, f in LAYERS:
            for s in species:
                a, b = mobile(e.tail, layer, s), mobile(e.head, layer, s)
                x = (
                    packet(a, b, h * f * q, replace_local)
                    if q >= 0
                    else -packet(b, a, -h * f * q, replace_local)
                )
                d = h * axial[j] / 2
                x += packet(a, b, d) - packet(b, a, d)
                faces[j, layer, s] = x
    for i in range(n):
        for s in species:
            for layer, f in LAYERS:
                p = mobile(i, layer, s)
                if source[i] > 0:
                    credit[p] += h * f * source[i] * inlet[i, s]
                elif source[i] < 0:
                    v = -h * f * source[i]
                    loss[p] += v * c[p]
                    capacity[p] += v
            if layered[i]:
                a, b = Pool(i, "core", s), Pool(i, "rim", s)
                adv = rate[i] / 4
                cross[a] = packet(a, b, h * (radial[i] + max(adv, 0.0))) - packet(
                    b, a, h * (radial[i] + max(-adv, 0.0))
                )
    for k, dx in credit.items():
        book.received[k] += dx
    for k, dx in loss.items():
        book.sent[k] += dx
    if reaction is not None:
        book.reactions(h, reaction(MappingProxyType(book.amount), MappingProxyType(c)))
    max_volume = max((v / pools[p] for p, v in capacity.items()), default=0.0)
    if max_volume > cap:
        raise ValueError("outgoing liquid and exchange exceed reserve")
    new, peak = book.settle(cap)
    conc = {
        p: new[p]
        / (stationary[p] if p in stationary else end[p.node] / (2 if layered[p.node] else 1))
        for p in new
    }
    _finite(*conc.values(), *faces.values(), *cross.values())
    for s in {p.species for p in new}:
        keys = [p for p in new if p.species == s]
        residual = fsum(
            v
            for p in keys
            for v in (new[p], -book.amount[p], -credit[p], loss[p], -book.converted[p])
        )
        if abs(residual) > 1e-12 * max(1.0, fsum(book.amount[p] + new[p] for p in keys)):
            raise ValueError("unresolved species balance")
    return Transport(
        end,
        new,
        conc,
        dict(credit),
        dict(loss),
        dict(book.converted),
        faces,
        cross,
        max(peak, max_volume),
    )
