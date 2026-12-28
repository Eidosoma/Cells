"""Pressure and midpoint storage on an oriented network (FR-67, host candidate).

Units: s, Pa, pL, fJ. Positive flow leaves the tail. A prescribed pressure
exchanges liquid with a reservoir, while a zero gauge exchanges nothing.
Nodes without walls have zero net storage. Coefficients are fixed per step.
See docs/TUBE_NETWORK.md for the signs, units and domain of the model.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import fsum, isfinite, pi
from typing import Mapping

import numpy as np

from cells.numerics import sparse_cholesky as sc


def _finite(*values):
    if not all(map(isfinite, values)):
        raise ValueError("nonfinite tube quantity")


def _index(i, n):
    if type(i) is not int or not 0 <= i < n:
        raise ValueError("invalid node index")


@dataclass(frozen=True)
class Edge:
    tail: int
    head: int
    conductance: float  # pL/(Pa s)

    @classmethod
    def tube(cls, tail, head, *, radius_m, length_m, viscosity_pa_s):
        """Fully developed, Newtonian laminar flow, circular cross section."""
        _finite(radius_m, length_m, viscosity_pa_s)
        if min(radius_m, length_m, viscosity_pa_s) <= 0:
            raise ValueError("positive tube dimensions and viscosity required")
        return cls(tail, head, 1e15 * pi * radius_m**4 / (8 * viscosity_pa_s * length_m))


@dataclass(frozen=True)
class Wall:
    """One compliant owner. For continuity, carry volume and rest_end into the next step."""

    volume: float
    rest: float
    compliance: float  # pL/Pa
    drag: float = 0.0  # Pa s/pL, acts on liquid volume rate
    exterior: float = 0.0
    active: float = 0.0
    rest_end: float | None = None

    @property
    def target(self):
        return self.rest if self.rest_end is None else self.rest_end

    def reduction(self, h):
        _finite(
            self.volume,
            self.rest,
            self.target,
            self.compliance,
            self.drag,
            self.exterior,
            self.active,
        )
        if min(self.volume, self.rest, self.target, self.compliance) <= 0 or self.drag < 0:
            raise ValueError("invalid wall")
        base = (
            self.active
            + self.exterior
            + (self.volume - (self.rest + self.target) / 2) / self.compliance
        )
        return base, 1 / (self.drag + h / (2 * self.compliance))


@dataclass(frozen=True)
class Flow:
    pressure: tuple[float, ...]
    discharge: tuple[float, ...]
    source: tuple[float, ...]  # positive into node, including pressure ports
    rate: tuple[float, ...]  # net volume increase
    heat_rate: float  # edges alone
    gauges: tuple[int, ...]


@dataclass(frozen=True)
class Step:
    flow: Flow
    volume: dict[int, float]
    boundary_work: float
    exterior_work: float
    active_work: float
    rest_work: float
    stored_start: float
    stored_end: float
    liquid_heat: float
    wall_heat: float

    @property
    def residual(self):
        return fsum(
            (
                self.boundary_work,
                self.exterior_work,
                self.active_work,
                self.rest_work,
                self.stored_start,
                -self.stored_end,
                -self.liquid_heat,
                -self.wall_heat,
            )
        )


@lru_cache(maxsize=32)
def _pattern(n, pairs):
    """Keep the symbolic graph even for eliminated (fixed pressure) rows."""
    sym = sc.bind(n, [i for i, j in pairs], [j for i, j in pairs])
    adjacency = [set() for _ in range(n)]
    for i, j in pairs:
        adjacency[i].add(j)
        adjacency[j].add(i)
    components = []
    remaining = set(range(n))
    while remaining:
        stack = [min(remaining)]
        group = []
        while stack:
            i = stack.pop()
            if i in remaining:
                remaining.remove(i)
                group.append(i)
                stack.extend(adjacency[i])
        components.append(tuple(sorted(group)))
    return (sym, sc.factor_plan(sym), sc.solve_plan(sym), tuple(components))


@dataclass(frozen=True)
class Network:
    size: int
    edges: tuple[Edge, ...]

    def __post_init__(self):
        if type(self.size) is not int or self.size <= 0 or not isinstance(self.edges, tuple):
            raise ValueError("expected positive size and a tuple of edges")
        for e in self.edges:
            _index(e.tail, self.size)
            _index(e.head, self.size)
            _finite(e.conductance)
            if e.head == e.tail or e.conductance <= 0:
                raise ValueError("invalid edge")

    def balance(self, discharge, source):
        """Volume rates from signed port and face flows, one per node."""
        if len(source) != self.size or len(discharge) != len(self.edges):
            raise ValueError("flow shape")
        _finite(*source, *discharge)
        terms = [[s] for s in source]
        for e, q in zip(self.edges, discharge, strict=True):
            terms[e.tail].append(-q)
            terms[e.head].append(q)
        return tuple(map(fsum, terms))

    def _solve(self, pressure, injection, walls):
        pins = dict(pressure or {})
        s = list((0.0,) * self.size if injection is None else injection)
        if len(s) != self.size:
            raise ValueError("injection shape")
        _finite(*s, *pins.values())
        for i in (*pins, *walls):
            _index(i, self.size)
        if any(i in walls or s[i] != 0 for i in pins):
            raise ValueError("a pressure port cannot prescribe storage or injection")
        sym, fp, sp, groups = _pattern(self.size, tuple((e.tail, e.head) for e in self.edges))
        gauges = []
        shift = np.zeros(self.size)
        for group in groups:
            anchors = [i for i in group if i in pins or i in walls]
            if not anchors:
                if fsum(s[i] for i in group) != 0:
                    raise ValueError("unbalanced floating component")
                gauges.append(group[0])
                pins[group[0]] = 0.0
            # Prefer a zero (or small) port over a large offset that could
            # erase a low-pressure boundary. Certify against original loads.
            ports = [i for i in group if i in pins]
            offset = min((pins[i] for i in ports), key=abs) if ports else walls[anchors[0]][0]
            shift[list(group)] = offset
        rhs = np.array(s, dtype=float)
        diag = np.zeros(self.size)
        values = np.zeros(len(sym.row))
        for i, (base, g) in walls.items():
            diag[i] += g
            rhs[i] += g * (base - shift[i])
        for i, p in pins.items():
            diag[i] = 1.0
            rhs[i] = p - shift[i]
        for e in self.edges:
            i, j, g = e.tail, e.head, e.conductance
            for a, b in ((i, j), (j, i)):
                if a not in pins:
                    diag[a] += g
                    if b in pins:
                        rhs[a] += g * rhs[b]
            if i not in pins and j not in pins:
                r, t = int(sym.rank[i]), int(sym.rank[j])
                values[sym.position[max(r, t), min(r, t)]] -= g
        values[sym.row == sym.column] = diag[sym.row[sym.row == sym.column]]
        _finite(*values, *rhs)
        factor = sc.factor(values, fp, xp=np)
        if not sc.finite(factor, xp=np):
            raise ValueError("invalid pressure factor")
        relative = sc.solve(factor, rhs, sp, xp=np)
        p = tuple(map(float, relative + shift))
        if any(p[i] != value for i, value in pins.items()):
            raise ValueError("unresolved pressure boundary")
        q = tuple(float(e.conductance * (relative[e.tail] - relative[e.head])) for e in self.edges)
        zero = (0.0,) * self.size
        internal = self.balance(q, zero)
        for i in pressure or ():
            s[i] = -internal[i]
        u = self.balance(q, s)
        heat = fsum(x * x / e.conductance for e, x in zip(self.edges, q, strict=True))
        _finite(*p, *q, *u, heat)
        for e, x in zip(self.edges, q, strict=True):
            head = x / e.conductance
            drop = p[e.tail] - p[e.head]
            if abs(drop - head) > 1e-10 * max(1.0, abs(head)) or abs(
                drop * e.conductance - x
            ) > 1e-10 * max(1.0, abs(x)):
                raise ValueError("unresolved pressure difference")
        for i, v in enumerate(u):
            target = (relative[i] - (walls[i][0] - shift[i])) * walls[i][1] if i in walls else 0.0
            if not isfinite(target) or abs(v - target) > 1e-10 * max(1.0, abs(v), abs(s[i])):
                raise ValueError("unresolved node balance")
        power = fsum(x * (a - b) for x, a, b in zip(p, s, u, strict=True))
        if abs(power - heat) > 1e-10 * max(1.0, heat):
            raise ValueError("unresolved pressure power")
        return Flow(p, q, tuple(s), u, heat, tuple(gauges))

    def _certify_storage(self, h, flow, walls, ports):
        """Enclose exact wall rates using the unshifted nodal residuals.

        On free nodes (L + diag(w)) e = r for pressure error e. Sum
        over e > 0. Interior edges cancel and cut flows are nonnegative,
        so each positive w_i*e_i is at most the sum of positive residuals.
        Apply the same argument to -e. Use the original binary64 loads,
        including rest changes, without rounding the eliminated base.
        """
        if not walls:
            return
        dt = Fraction(h)
        p = tuple(map(Fraction, flow.pressure))
        residual = list(map(Fraction, flow.source))
        for edge in self.edges:
            q = Fraction(edge.conductance) * (p[edge.tail] - p[edge.head])
            residual[edge.tail] -= q
            residual[edge.head] += q
        rate = {}
        for i, wall in walls.items():
            c = Fraction(wall.compliance)
            elastic = (
                Fraction(wall.volume) - (Fraction(wall.rest) + Fraction(wall.target)) / 2
            ) / c
            drive = p[i] - Fraction(wall.active) - Fraction(wall.exterior) - elastic
            rate[i] = drive / (Fraction(wall.drag) + dt / (2 * c))
            residual[i] -= rate[i]
        groups = _pattern(self.size, tuple((e.tail, e.head) for e in self.edges))[3]
        for group in groups:
            # A pressure pin fixes the error at zero and has no free equation.
            lower = sum(min(0, residual[i]) for i in group if i not in ports)
            upper = sum(max(0, residual[i]) for i in group if i not in ports)
            for i in group:
                if i not in walls:
                    continue
                lo, hi = rate[i] + lower, rate[i] + upper
                start = Fraction(walls[i].volume)
                if start + dt * hi <= 0:
                    raise ValueError("depleted volume")
                if start + dt * lo <= 0:
                    raise ValueError("unresolved wall volume")
                u = Fraction(flow.rate[i])
                if max(abs(lo - u), abs(hi - u)) > 1e-10 * max(1.0, abs(flow.rate[i])):
                    raise ValueError("unresolved wall pressure balance")

    def steady(self, *, pressure: Mapping[int, float] | None = None, injection=None):
        """Kirchhoff solve. Floating components take zero pressure at their lowest index."""
        return self._solve(pressure, injection, {})

    def step(self, h: float, walls: Mapping[int, Wall], *, pressure=None, injection=None):
        """Implicit midpoint. Wall coefficients and pressure loads held fixed on this step."""
        _finite(h)
        if h <= 0:
            raise ValueError("nonpositive step")
        flow = self._solve(pressure, injection, {i: w.reduction(h) for i, w in walls.items()})
        self._certify_storage(h, flow, walls, pressure or {})
        v = {}
        exterior = active = rest = before = after = drag = 0.0
        for i, w in walls.items():
            u = flow.rate[i]
            v[i] = w.volume + h * u
            if v[i] <= 0:
                raise ValueError("depleted volume")
            start = w.volume - w.rest
            end = v[i] - w.target
            elastic = (start + end) / (2 * w.compliance)
            before += start**2 / (2 * w.compliance)
            after += end**2 / (2 * w.compliance)
            exterior -= h * w.exterior * u
            active -= h * w.active * u
            rest -= elastic * (w.target - w.rest)
            drag += h * w.drag * u * u
        port = h * fsum(p * s for p, s in zip(flow.pressure, flow.source, strict=True))
        terms = (port, exterior, active, rest, before, after, h * flow.heat_rate, drag)
        _finite(*v.values(), *terms)
        result = Step(flow, v, *terms)
        if abs(result.residual) > 1e-10 * max(1.0, fsum(map(abs, terms))):
            raise ValueError("mechanical ledger mismatch")
        return result
