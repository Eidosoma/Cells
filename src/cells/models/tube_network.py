"""Pressure and midpoint storage on an oriented network (FR-67).

Units: s, Pa, pL, fJ. Positive flow leaves the tail. A prescribed pressure
exchanges liquid with a reservoir, while a zero gauge exchanges nothing.
Nodes without walls have zero net storage. Coefficients are fixed per step.
See docs/TUBE_NETWORK.md for the signs, units and domain of the model.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import fsum, isfinite, pi
from sys import float_info
from typing import Mapping

import numpy as np

from cells.numerics import sparse_cholesky as sc


def _finite(*values):
    for v in values:
        if isinstance(v, (bool, np.bool_)):
            raise ValueError("nonfinite tube quantity")
        try:
            ok = isfinite(v)
        except OverflowError as exc:
            raise ValueError("nonfinite tube quantity") from exc
        if not ok:
            raise ValueError("nonfinite tube quantity")


def _fsum(values):
    try:
        total = fsum(values)
    except OverflowError as exc:
        raise ValueError("nonfinite tube quantity") from exc
    if not isfinite(total):
        raise ValueError("nonfinite tube quantity")
    return total


def _exact(x):
    # Fraction(x) can retain NumPy integer components of an existing
    # fraction. Cross products can then wrap even at a small physical scale.
    if isinstance(x, Fraction):
        return Fraction(int(x.numerator), int(x.denominator))
    return Fraction(x) if isinstance(x, (int, float)) else Fraction(float(x))


def _square_over(x, divisor):
    """Keep the usual rounding unless squaring loses the scale of the result."""
    square = x * x
    if x and (square < float_info.min or not isfinite(square)):
        try:
            return float(_exact(x) ** 2 / _exact(divisor))
        except OverflowError as exc:
            raise ValueError("unresolved quadratic term") from exc
    return square / divisor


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
        r, length, mu = float(radius_m), float(length_m), float(viscosity_pa_s)
        if min(r, length, mu) <= 0:
            raise ValueError("positive tube dimensions and viscosity required")
        try:
            g = 1e15 * pi * r**4 / (8 * mu * length)
        except (OverflowError, ZeroDivisionError) as exc:
            raise ValueError("unresolved tube conductance") from exc
        if not isfinite(g) or g <= 0:
            raise ValueError("unresolved tube conductance")
        return cls(tail, head, g)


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
            h,
            self.volume,
            self.rest,
            self.target,
            self.compliance,
            self.drag,
            self.exterior,
            self.active,
        )
        h = float(h)
        v, r, target = float(self.volume), float(self.rest), float(self.target)
        c, drag = float(self.compliance), float(self.drag)
        exterior, active = float(self.exterior), float(self.active)
        if h <= 0 or min(v, r, target, c) <= 0 or drag < 0 or not isfinite(2 * c):
            raise ValueError("invalid wall")
        try:
            base = active + exterior + (v - (r + target) / 2) / c
            denom = drag + h / (2 * c)
            if not isfinite(base) or not isfinite(denom) or denom <= 0:
                raise ValueError("invalid wall")
            g = 1 / denom
        except (OverflowError, ZeroDivisionError) as exc:
            raise ValueError("invalid wall") from exc
        if not isfinite(g) or g <= 0:
            raise ValueError("invalid wall")
        return base, g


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
        return _fsum(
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
        # Promote before applying a sign. NumPy unsigned values and the
        # smallest signed integer wrap on negation in their native dtype.
        terms = [[float(s)] for s in source]
        for e, q in zip(self.edges, map(float, discharge), strict=True):
            terms[e.tail].append(-q)
            terms[e.head].append(q)
        return tuple(map(_fsum, terms))

    def _solve(self, pressure, injection, walls):
        pins = dict(pressure or {})
        s = list((0.0,) * self.size if injection is None else injection)
        if len(s) != self.size:
            raise ValueError("injection shape")
        _finite(*s, *pins.values())
        for i in (*pins, *walls):
            _index(i, self.size)
        s = [float(x) for x in s]
        pins = {i: float(v) for i, v in pins.items()}
        if any(i in walls or s[i] != 0 for i in pins):
            raise ValueError("a pressure port cannot prescribe storage or injection")
        sym, fp, sp, groups = _pattern(self.size, tuple((e.tail, e.head) for e in self.edges))
        gauges = []
        shift = np.zeros(self.size)
        for group in groups:
            anchors = [i for i in group if i in pins or i in walls]
            if not anchors:
                if _fsum(s[i] for i in group) != 0:
                    raise ValueError("unbalanced floating component")
                gauges.append(group[0])
                pins[group[0]] = 0.0
            # Prefer a zero (or small) port over a large offset that could
            # erase a low-pressure boundary. Certify against original loads.
            ports = [i for i in group if i in pins]
            offset = (
                min((pins[i] for i in ports), key=lambda x: (abs(x), x))
                if ports
                else min((walls[i][0] for i in anchors), key=lambda x: (abs(x), x))
            )
            shift[list(group)] = offset
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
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
                i, j, g = e.tail, e.head, float(e.conductance)
                for a, b in ((i, j), (j, i)):
                    if a not in pins:
                        diag[a] += g
                        if b in pins:
                            rhs[a] += g * rhs[b]
                if i not in pins and j not in pins:
                    r, t = int(sym.rank[i]), int(sym.rank[j])
                    values[sym.position[max(r, t), min(r, t)]] -= g
            diag_mask = sym.row == sym.column
            values[diag_mask] = diag[sym.row[diag_mask]]
            _finite(*values, *rhs)
            factor = sc.factor(values, fp, xp=np)
            if not sc.finite(factor, xp=np) or np.any(factor[diag_mask] <= 0.0):
                raise ValueError("invalid pressure factor")
            relative = sc.solve(factor, rhs, sp, xp=np)
            _finite(*relative)
            p = tuple(map(float, relative + shift))
            rel = tuple(map(float, relative))
            sh = tuple(map(float, shift))
        if any(p[i] != value for i, value in pins.items()):
            raise ValueError("unresolved pressure boundary")
        q = tuple(float(e.conductance) * (rel[e.tail] - rel[e.head]) for e in self.edges)
        zero = (0.0,) * self.size
        internal = self.balance(q, zero)
        for i in pressure or ():
            s[i] = -internal[i]
        u = self.balance(q, s)
        heat = _fsum(
            _square_over(x, float(e.conductance)) for e, x in zip(self.edges, q, strict=True)
        )
        _finite(*p, *q, *u, heat)
        for e, x in zip(self.edges, q, strict=True):
            g = float(e.conductance)
            head = x / g
            drop = p[e.tail] - p[e.head]
            flow_x = drop * g
            if (
                not isfinite(head)
                or not isfinite(drop)
                or not isfinite(flow_x)
                or abs(drop - head) > 1e-10 * max(1.0, abs(head))
                or abs(flow_x - x) > 1e-10 * max(1.0, abs(x))
            ):
                raise ValueError("unresolved pressure difference")
        for i, v in enumerate(u):
            target = (rel[i] - (walls[i][0] - sh[i])) * walls[i][1] if i in walls else 0.0
            if not isfinite(target) or abs(v - target) > 1e-10 * max(1.0, abs(v), abs(s[i])):
                raise ValueError("unresolved node balance")
        power = _fsum(x * (a - b) for x, a, b in zip(p, s, u, strict=True))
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
        dt = _exact(h)
        p = tuple(map(_exact, flow.pressure))
        residual = list(map(_exact, flow.source))
        for edge in self.edges:
            q = _exact(edge.conductance) * (p[edge.tail] - p[edge.head])
            residual[edge.tail] -= q
            residual[edge.head] += q
        rate = {}
        load = {}
        for i, wall in walls.items():
            c = _exact(wall.compliance)
            elastic = (_exact(wall.volume) - (_exact(wall.rest) + _exact(wall.target)) / 2) / c
            load[i] = _exact(wall.active) + _exact(wall.exterior) + elastic
            drive = p[i] - load[i]
            rate[i] = drive / (_exact(wall.drag) + dt / (2 * c))
            residual[i] -= rate[i]
        groups = _pattern(self.size, tuple((e.tail, e.head) for e in self.edges))[3]
        for group in groups:
            # A pressure pin fixes the error at zero and has no free equation.
            lower = sum(min(0, residual[i]) for i in group if i not in ports)
            upper = sum(max(0, residual[i]) for i in group if i not in ports)
            sites = [i for i in group if i in walls]
            for i in sites:
                # With one wall, no port and no injection the unique solution
                # is a constant pressure and zero flow. A rounded pressure
                # alone can give a loose rate interval on a very soft wall.
                if (
                    len(sites) == 1
                    and all(j not in ports and flow.source[j] == 0 for j in group)
                    and flow.pressure[i] == float(load[i])
                    and all(p[j] == p[i] and flow.rate[j] == 0 for j in group)
                ):
                    lo = hi = Fraction(0)
                else:
                    lo, hi = rate[i] + lower, rate[i] + upper
                start = _exact(walls[i].volume)
                if start + dt * hi <= 0:
                    raise ValueError("depleted volume")
                if start + dt * lo <= 0:
                    raise ValueError("unresolved wall volume")
                u = _exact(flow.rate[i])
                if max(abs(lo - u), abs(hi - u)) > 1e-10 * max(1.0, abs(flow.rate[i])):
                    raise ValueError("unresolved wall pressure balance")

    def steady(self, *, pressure: Mapping[int, float] | None = None, injection=None):
        """Kirchhoff solve. Floating components take zero pressure at their lowest index."""
        return self._solve(pressure, injection, {})

    def step(self, h: float, walls: Mapping[int, Wall], *, pressure=None, injection=None):
        """Implicit midpoint. Wall coefficients and pressure loads held fixed on this step."""
        _finite(h)
        h = float(h)
        if h <= 0:
            raise ValueError("nonpositive step")
        flow = self._solve(pressure, injection, {i: w.reduction(h) for i, w in walls.items()})
        self._certify_storage(h, flow, walls, pressure or {})
        v = {}
        exterior, active, rest, before, after, drag = [], [], [], [], [], []
        for i, w in walls.items():
            u = flow.rate[i]
            v[i] = float(w.volume) + h * u
            if not isfinite(v[i]):
                raise ValueError("nonfinite tube quantity")
            if v[i] <= 0:
                raise ValueError("depleted volume")
            start = float(w.volume) - float(w.rest)
            end = v[i] - float(w.target)
            c2 = 2 * float(w.compliance)
            elastic = (start + end) / c2
            before.append(_square_over(start, c2))
            after.append(_square_over(end, c2))
            exterior.append(-h * float(w.exterior) * u)
            active.append(-h * float(w.active) * u)
            rest.append(-elastic * (float(w.target) - float(w.rest)))
            drag.append(h * float(w.drag) * u * u)
        port = h * _fsum(p * s for p, s in zip(flow.pressure, flow.source, strict=True))
        terms = (
            port,
            _fsum(exterior),
            _fsum(active),
            _fsum(rest),
            _fsum(before),
            _fsum(after),
            h * flow.heat_rate,
            _fsum(drag),
        )
        _finite(*v.values(), *terms)
        result = Step(flow, v, *terms)
        if abs(result.residual) > 1e-10 * max(1.0, _fsum(map(abs, terms))):
            raise ValueError("mechanical ledger mismatch")
        return result
