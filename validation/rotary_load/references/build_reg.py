"""Arm 6: the register's expectations (LAWS.md 8), check 6, and the plants P18 to P21."""
from decimal import Decimal as D, localcontext
from fractions import Fraction

from rl_core import U, s40, dbl
from build_held import chk, plant_row

ONE = D(1)


class RegWorld:
    def __init__(self, name, block):
        self.name = name
        reg = block["register"]
        self.A = dbl(reg["drive_kBT"])
        self.w = dbl(reg["load_kBT"])
        self.sig = dbl(reg["drive_share"])
        self.lam = dbl(reg["load_share"])
        self.k0 = dbl(reg["rate_per_s"])
        self.M = D(reg["lanes"])
        self.states = reg["states"]
        self.T = dbl(block["end_s"])
        self.kp = self.k0 * (self.sig * self.A - self.lam * self.w).exp()
        self.km = self.k0 * (-(1 - self.sig) * self.A + (1 - self.lam) * self.w).exp()
        self.mup = self.kp * self.T
        self.mum = self.km * self.T
        self.aff = self.A - self.w
        self.se = (1 / (self.M * self.mup) + 1 / (self.M * self.mum)).sqrt()

    def moments(self):
        mp, mm = self.mup, self.mum
        return {"forward": (mp, mp, mp + 3 * mp * mp), "reverse": (mm, mm, mm + 3 * mm * mm),
                "net": (mp - mm, mp + mm, (mp + mm) + 3 * (mp + mm) ** 2)}

    def doc(self):
        mo = self.moments()
        out = {"mu_plus": s40(self.mup), "mu_minus": s40(self.mum), "affinity": s40(self.aff),
               "ratio_se": s40(self.se)}
        for key, (m, v, m4) in mo.items():
            out[key] = {"mean": s40(m), "var": s40(v), "mu4": s40(m4)}
        return out


def poisson_moments_direct(mu):
    """Mean, variance and fourth central moment by summing the pmf (independent of the closed forms)."""
    with localcontext() as ctx:
        ctx.prec = 110
        mu = +mu
        nmax = int(mu + 60 * mu.sqrt() + 200)
        p = (-mu).exp()
        s0 = s1 = s2 = s3 = s4 = D(0)
        for n in range(0, nmax + 1):
            if n > 0:
                p = p * mu / n
            dn = D(n)
            s0 += p
            s1 += p * dn
        mean = s1 / s0
        p = (-mu).exp()
        c2 = c4 = c3 = D(0)
        for n in range(0, nmax + 1):
            if n > 0:
                p = p * mu / n
            d = D(n) - mean
            d2 = d * d
            c2 += p * d2
            c3 += p * d2 * d
            c4 += p * d2 * d2
        return mean, c2 / s0, c3 / s0, c4 / s0


def check6(g):
    worst = D(0)
    e = g.aff.exp()
    worst = max(worst, abs(g.kp / g.km - e) / e / D('1e-45'))
    mo = g.moments()
    mp, vp, tp, fp = poisson_moments_direct(g.mup)
    mm, vm, tm, fm = poisson_moments_direct(g.mum)
    direct = {"forward": (mp, vp, fp), "reverse": (mm, vm, fm),
              "net": (mp - mm, vp + vm, fp + 6 * vp * vm + fm)}   # independent counts, centred moments
    mags = {"forward": (mp, vp, fp), "reverse": (mm, vm, fm),
            "net": (g.mup + g.mum, vp + vm, fp + 6 * vp * vm + fm)}   # the terms' magnitudes (the net mean at stall is 0)
    for key in mo:
        for a, b, mag in zip(mo[key], direct[key], mags[key]):
            worst = max(worst, abs(a - b) / abs(mag) / D('1e-40'))
    return chk("6 " + g.name, worst, ONE)


def poisson_mod3(mu):
    """P(n mod 3 = r) for n ~ Poisson(mu), r = 0, 1, 2, by summing the pmf."""
    with localcontext() as ctx:
        ctx.prec = 110
        mu = +mu
        nmax = int(mu + 60 * mu.sqrt() + 200)
        p = (-mu).exp()
        acc = [D(0), D(0), D(0)]
        for n in range(nmax + 1):
            if n > 0:
                p = p * mu / n
            acc[n % 3] += p
        return acc


def plants_arm6(gs, order, places_e):
    """gs: {name: RegWorld}; order: the worlds in P21's cycle; places_e: the world of P18, P19, P20."""
    rows = []
    g = gs[places_e]
    M = g.M
    # P18: the holds counted from forward events alone; per lane the hold departs by n- (expected mu-)
    p_any = 1 - (-g.mum).exp()
    for y in ("supplied_drive_hi", "supplied_drive_lo", "supplied_load_lo", "supplied_load_hi"):
        sign = 1 if y in ("supplied_drive_hi", "supplied_load_lo") else -1
        rows.append(plant_row("P18", "C6.1", y, "E", g.name, None, None, sign * (g.mup - g.mum), sign * g.mup,
                              g.mum, None, expected_count=M * p_any))
    # P19: the final state from forward events alone: it departs where n- mod 3 is not 0
    pr = poisson_mod3(g.mum)
    p_diff = 1 - pr[0]
    rows.append(plant_row("P19", "C6.1", "final", "E", g.name, None, None, D(0), p_diff, p_diff, None,
                          expected_count=M * p_diff))
    # P20: the load pair's work not booked: books A nu in place of (A - w) nu; per lane |w nu|
    nu = g.mup - g.mum
    nsum = g.mup + g.mum
    e_b = 16 * (nsum + 1) * U * (abs(g.A) + abs(g.w))
    for y in ("reservoir_work", "heat"):
        rows.append(plant_row("P20", "C6.2", y, "R", g.name, None, None, g.aff * nu, g.A * nu, abs(g.w * nu), e_b))
    # P21: each world's lanes read against the next world's reference: z_L at the expected ratio
    for i, a in enumerate(order):
        b = order[(i + 1) % len(order)]
        ga, gb = gs[a], gs[b]
        z = (ga.aff - gb.aff) / gb.se
        rows.append(plant_row("P21", "C6.3", "ratio", "Z", a, None, None, gb.aff, ga.aff, abs(z), D(6)))
    return rows
