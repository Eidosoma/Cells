"""FR-38 v3 code-blind references: the two integrators and the segment driver.

Primary: Gragg-Bulirsch-Stoer extrapolation (explicit). The modified midpoint rule with Gragg's
smoothing step on the step-number sequence 2, 4, ..., 2k, extrapolated to h -> 0 in h^2 by
Aitken-Neville; fixed macro-step H; order 2k. Its refinement is the same method at H/2. The k
levels are independent within a macro-step, so their sub-steps are evaluated as one batch.

Second: Gauss-Legendre collocation (implicit), s stages, order 2s, fixed step h. Its stage
equations are solved by fixed-point iteration to the working precision, all stages as one batch,
starting from the previous step's collocation polynomial extrapolated. Its coefficients are
computed in the standard library's decimal arithmetic at 60 digits.

Both run in the world's dtype and restart at every output time (every window bound and event is
an output time here). Each integrates the deviation from its segment's start; the stored state
is the deviation from the run's start (SPEC.md §7's deviation form).
"""

from __future__ import annotations

from decimal import Decimal, localcontext

import numpy as np

GL_DIGITS = 60
GRADED_LEVELS = 24          # the first macro-step's finest piece is 2^-24 of it


def to_dtype(d: Decimal, dtype):
    """Round a Decimal to dtype through two doubles (exact to about 2^-106 before the rounding)."""
    hi = float(d)
    lo = float(d - Decimal(hi))
    return dtype(hi) + dtype(lo)


def gauss_legendre(s: int, dtype, digits: int = GL_DIGITS):
    """The s-stage Gauss-Legendre tableau (c, A, b) on [0, 1], computed at `digits` digits."""
    with localcontext() as ctx:
        ctx.prec = digits

        def legendre(n, x):
            p0, p1 = Decimal(1), x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1)
            return p1, dp

        pi = Decimal("3.14159265358979323846264338327950288419716939937510582097494459230781640629")
        roots = []
        for i in range(1, s + 1):
            th = pi * (Decimal(i) - Decimal("0.25")) / (Decimal(s) + Decimal("0.5"))
            term, x, k = Decimal(1), Decimal(1), 0           # cos(th) by its series
            while True:
                k += 2
                term = -term * th * th / (k * (k - 1))
                if abs(term) < Decimal(10) ** (-digits):
                    break
                x += term
            for _ in range(200):                              # Newton on P_s
                p, dp = legendre(s, x)
                dx = p / dp
                x -= dx
                if abs(dx) < Decimal(10) ** (-(digits - 5)):
                    break
            roots.append(x)
        c = sorted((1 + x) / 2 for x in roots)

        def poly_mul(a, b):
            out = [Decimal(0)] * (len(a) + len(b) - 1)
            for i, ai in enumerate(a):
                for j, bj in enumerate(b):
                    out[i + j] += ai * bj
            return out

        A = [[Decimal(0)] * s for _ in range(s)]
        b = [Decimal(0)] * s
        for j in range(s):
            poly = [Decimal(1)]
            for m in range(s):
                if m != j:
                    den = c[j] - c[m]
                    poly = poly_mul(poly, [-c[m] / den, 1 / den])
            for i in range(s):
                A[i][j] = sum(coef * c[i] ** (k + 1) / (k + 1) for k, coef in enumerate(poly))
            b[j] = sum(coef / (k + 1) for k, coef in enumerate(poly))
        return (np.array([to_dtype(x, dtype) for x in c], dtype=dtype),
                np.array([[to_dtype(x, dtype) for x in row] for row in A], dtype=dtype),
                np.array([to_dtype(x, dtype) for x in b], dtype=dtype))


class GBS:
    """Gragg-Bulirsch-Stoer extrapolation with a fixed macro-step and k levels."""

    name = "Gragg-Bulirsch-Stoer extrapolation (explicit)"

    def __init__(self, k: int, dtype):
        self.k = k
        self.dt = dtype
        self.n = [2 * (j + 1) for j in range(k)]
        self.fac = {}
        for j in range(k):
            for i in range(1, j + 1):
                r = dtype(self.n[j]) / dtype(self.n[j - i])
                self.fac[(j, i)] = dtype(1) / (r * r - dtype(1))
        self.calls = 0

    def step(self, f, y0, H):
        """One macro-step of length H from y0 (1-D); f maps a batch (B, N) to (B, N)."""
        dt = self.dt
        k = self.k
        f0 = f(y0[None, :])[0]
        self.calls += 1
        hs = np.array([H / dt(nj) for nj in self.n], dtype=dt)
        hs2 = dt(2) * hs[:, None]
        zp = np.tile(y0, (k, 1))
        z = y0[None, :] + hs[:, None] * f0[None, :]
        result = [None] * k
        for m in range(1, 2 * k + 1):
            j0 = (m - 1) // 2                             # levels j >= j0 have n_j = 2j + 2 >= m
            F = f(z[j0:])
            self.calls += 1
            if m % 2 == 0:                                # level j0 ends: Gragg's smoothing step
                result[j0] = (zp[j0] + z[j0] + hs[j0] * F[0]) / dt(2)
                cs, Fc = slice(j0 + 1, k), F[1:]
            else:
                cs, Fc = slice(j0, k), F
            zn = zp[cs] + hs2[cs] * Fc
            zp[cs] = z[cs]
            z[cs] = zn
        prev = None
        for j in range(k):
            row = [result[j]]
            for i in range(1, j + 1):
                row.append(row[i - 1] + (row[i - 1] - prev[i - 1]) * self.fac[(j, i)])
            prev = row
        return prev[-1]


class GaussLegendre:
    """Gauss-Legendre collocation, s stages, its stage equations by fixed-point iteration."""

    name = "Gauss-Legendre collocation (implicit)"

    def __init__(self, s: int, dtype, max_iter: int = 100):
        self.s = s
        self.dt = dtype
        self.c, self.A, self.b = gauss_legendre(s, dtype)
        self.max_iter = max_iter
        self.max_used = 0
        self.iters = 0
        self.steps = 0
        self.calls = 0
        self.tol = dtype(8) * dtype(np.finfo(dtype).eps)
        self.stall = 1e6          # a stall is accepted only below 1e6 tol, about 1e-12 relative
        self.stalls = 0
        self.worst_stall = 0.0
        W = np.zeros((s, s), dtype=dtype)   # the last step's stage values, extrapolated
        for i in range(s):
            x = dtype(1) + self.c[i]
            for j in range(s):
                w = dtype(1)
                for m in range(s):
                    if m != j:
                        w *= (x - self.c[m]) / (self.c[j] - self.c[m])
                W[i, j] = w
        self.extrap = W

    def step(self, f, y0, h, K0, scale):
        """One step of length h from deviation y0 (1-D); `scale` is |the full state|.

        The iteration stops when every stage value's last change is within tol of its
        component's scale: its state, or its own increment where that is larger.
        """
        if K0 is None:
            K = np.tile(f(y0[None, :])[0], (self.s, 1))
            self.calls += 1
        else:
            K = K0
        hA = h * self.A
        hist = []
        for it in range(1, self.max_iter + 1):
            Knew = f(y0[None, :] + hA @ K)
            self.calls += 1
            dY = np.abs(hA @ (Knew - K))
            ref = scale[None, :] + np.abs(hA @ Knew)
            K = Knew
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(dY > 0, dY / (self.tol * ref), 0)
            r = float(np.max(ratio))
            hist.append(r)
            if r <= 1:
                break
            # stagnation at round-off: a stage value whose own size is far below the terms
            # that form it (a stage complex filling from zero) carries their round-off
            if it >= 4 and r < self.stall and hist[-1] > 0.5 * min(hist[-4:-1]):
                self.stalls += 1
                self.worst_stall = max(self.worst_stall, r)
                break
        else:
            raise RuntimeError("Gauss-Legendre stage iteration did not converge")
        self.max_used = max(self.max_used, it)
        self.iters += it
        self.steps += 1
        return y0 + h * (self.b @ K), self.extrap @ K


def output_times(block):
    g = block["grid"]
    horizon, every = float(g["horizon_s"]), float(g["output_every_s"])
    n = int(round(horizon / every))
    if n * every != horizon or n + 1 != int(g["outputs"]):
        raise ValueError("the grid")
    return [i * every for i in range(n + 1)]


def run(world, method, step, observer=None):
    """Solve a world over its output grid with `method` at `step` seconds.

    Returns the deviation states at every output (at an event's time, the state before the
    event), the records at every output, and the method's call count.
    """
    dt = world.dt
    times = output_times(world.block)
    y00 = world.initial_state()
    D = np.zeros_like(y00)
    rec = world.new_records()
    states = [D.copy()]
    recs = [snapshot(rec)]
    events = {float(e["time_s"]): e for e in world.events}
    for i in range(len(times) - 1):
        t0, t1 = times[i], times[i + 1]
        par = world.segment(t0)
        base = y00 + D

        def f(delta, base=base, par=par):
            return world.rhs(base[None, :] + delta, par)

        nsub = int(round((t1 - t0) / step))
        if nsub * step != t1 - t0:
            raise ValueError("the step must divide every output interval")
        h = (dt(t1) - dt(t0)) / dt(nsub)
        hs = [h] * nsub
        if i == 0 and GRADED_LEVELS:
            # the first macro-step is graded geometrically towards t = 0: a row that starts at
            # the trace and fills in milliseconds (a node's R) puts a near-logarithmic
            # singularity just before t = 0 into every integrand that reads its potential
            hs = [h / dt(2 ** GRADED_LEVELS)] + [h / dt(2 ** k) for k in range(GRADED_LEVELS, 0, -1)] + hs[1:]
        delta = np.zeros_like(D)
        if isinstance(method, GaussLegendre):
            K = None
            for hh in hs:
                if K is not None and hh != hprev:
                    K = None                      # the stage extrapolation needs equal steps
                delta, K = method.step(f, delta, hh, K, np.abs(base + delta))
                hprev = hh
        else:
            for hh in hs:
                if observer is not None:
                    observer(base + delta, par)
                delta = method.step(f, delta, hh)
        D = D + delta
        states.append(D.copy())
        recs.append(snapshot(rec))
        if observer is not None:
            observer(y00 + D, par)
        if t1 in events:
            y = y00 + D
            world.apply_event(y, events[t1], rec)
            D = y - y00
    return dict(times=times, y00=y00, states=states, recs=recs, calls=method.calls)


def snapshot(rec):
    out = {}
    for k, v in rec.items():
        if isinstance(v, dict):
            out[k] = {kk: (vv.copy() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()}
        elif isinstance(v, list):
            out[k] = [dict(x) for x in v]
        else:
            out[k] = v
    return out
