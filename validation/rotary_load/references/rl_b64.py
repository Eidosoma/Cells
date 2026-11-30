"""SPEC.md 8, check 10: a binary64 emulation of the references' own (the root by bisection, the explicit pair
of LAWS.md 10, the bookings), used only to test the rounding counts. It never sets a bound."""
import math
from fractions import Fraction

from rl_core import segments_of, segment_index_at

NF = 602214076.0
KB = 1.380649e-23
QE = 1.602176634e-19
NA = 6.02214076e23
GA = 1.0 - 1.0 / math.sqrt(2.0)
DELTA = 1.0 - 1.0 / (2.0 * GA)
L_BR = 52


def _drag(rot):
    v = float(rot["drag"]["value"])
    return v if rot["drag"]["per"] == "rad_per_s" else v / (2.0 * math.pi)


def bisect_root(bp, bm, w0, r, lam):
    """The root by bisection of [0, j_free] to 2^-52 |j_free|, in binary64."""
    jfree = bp * math.exp(-lam * w0) - bm * math.exp((1.0 - lam) * w0)
    if r == 0.0 or jfree == 0.0:
        return jfree, jfree
    lo, hi = (0.0, jfree) if jfree > 0 else (jfree, 0.0)
    for _ in range(L_BR):
        mid = 0.5 * (lo + hi)
        u = w0 + r * mid
        f = mid - bp * math.exp(-lam * u) + bm * math.exp((1.0 - lam) * u)
        if f > 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi), jfree


def held_rows(block, h, outputs):
    """Arms 3 and 5: the rows at the outputs of a run at step h (Fraction), in binary64."""
    T = float(block["temperature_K"])
    kBT = KB * T * 1e21
    rot = block["rotor"]
    Nr = float(rot["count"])
    gamma = _drag(rot)
    turned = rot["turned"]
    segs = segments_of(block)
    seg_rates = []
    for (t0, t1, tau, lk) in segs:
        tau = float(tau)
        if not turned:
            om = tau / gamma
            seg_rates.append({"omega": om, "theta": om, "drag_heat": Nr * gamma * om * om * 1e-9,
                              "external_work": Nr * tau * om * 1e-9})
            continue
        ion = block["ion"]
        pop = block["population"]
        cP = float(ion["start_mM"]["P"])
        cN = float(ion["start_mM"]["N"])
        kappa = float(pop["capacity_fmol_s"])
        lam = float(pop["load_share"])
        c = int(pop["steps_per_turn"])
        Theta = 2.0 * math.pi / c
        r = Theta * Theta * gamma / kBT
        x = math.log(cN / cP)
        bp = kappa * cP * NF / Nr
        bm = kappa * cN * NF / Nr
        w0 = -Theta * tau / kBT
        j, _ = bisect_root(bp, bm, w0, r, lam)
        u = w0 + r * j
        jp = bp * math.exp(-lam * u)
        jm = bm * math.exp((1.0 - lam) * u)
        om = Theta * j
        X = x + u
        seg_rates.append({"omega": om, "theta": om, "drag_heat": Nr * gamma * om * om * 1e-9,
                          "external_work": Nr * tau * om * 1e-9,
                          "population_work": Nr * kBT * j * u * 1e-9,
                          "kinetic_heat": -Nr * kBT * j * X * 1e-9,
                          "forward": Nr / NF * jp, "reverse": Nr / NF * jm})
    names = [k for k in seg_rates[0] if k != "omega"]
    acc = {k: 0.0 for k in names}
    hf = float(h)
    end = Fraction(block["end_s"])
    nsteps = end / h
    assert nsteps.denominator == 1
    outs = set(outputs)
    rows = {}

    def record(t):
        k = segment_index_at(segs, t)
        row = dict(acc)
        row["omega"] = seg_rates[k]["omega"]
        rows[t] = row
    record(Fraction(0))
    for n in range(nsteps.numerator):
        t = n * h
        g = seg_rates[segment_index_at(segs, t)]
        for k in names:
            g1 = g[k]
            g2 = g[k]          # both stages read the segment's root
            acc[k] = acc[k] + hf * (DELTA * g1 + (1.0 - DELTA) * g2)
        tn = (n + 1) * h
        if tn in outs:
            record(tn)
    return rows


def pool_rows(block, h, outputs):
    """Arm 4: the explicit pair at step h in binary64, with the ion's rows, the charge and the books apart."""
    T = float(block["temperature_K"])
    kBT = KB * T * 1e21
    RT = kBT * 1e-9 * NF
    F = NA * QE
    ion = block["ion"]
    z = float(ion["valence"])
    VP = float(ion["volumes_pL"]["P"])
    VN = float(ion["volumes_pL"]["N"])
    nP0 = VP * float(ion["start_mM"]["P"])
    nN0 = VN * float(ion["start_mM"]["N"])
    C = float(block["membrane"]["capacitance_pF"])
    V0 = float(block["membrane"]["start_voltage_mV"])
    pop = block["population"]
    kappa = float(pop["capacity_fmol_s"])
    lam = float(pop["load_share"])
    zeta = float(pop["voltage_share"])
    c = int(pop["steps_per_turn"])
    rot = block["rotor"]
    Nr = float(rot["count"])
    gamma = _drag(rot)
    Theta = 2.0 * math.pi / c
    r = Theta * Theta * gamma / kBT
    kn = kappa * NF / Nr
    psi_mV = QE * 1e-3 / (KB * T)
    zFC = z * F / C
    segs = segments_of(block)
    ctl = [(float(tau), lk == 1) for (_, _, tau, lk) in segs]

    def stage(nP, nN, m, k):
        tau, locked = ctl[k]
        if locked:
            return None
        cP = nP / VP
        cN = nN / VN
        V = V0 - zFC * m
        psi = psi_mV * V
        bp = kn * cP * math.exp(zeta * z * psi)
        bm = kn * cN * math.exp(-(1.0 - zeta) * z * psi)
        w0 = -Theta * tau / kBT
        j, _ = bisect_root(bp, bm, w0, r, lam)
        u = w0 + r * j
        jp = bp * math.exp(-lam * u)
        jm = bm * math.exp((1.0 - lam) * u)
        x = math.log(cN / cP) - z * psi
        om = Theta * j
        Jion = Nr / NF * (jp - jm)            # the rows move by the population's flux at the solved load
        return {"J": Jion, "theta": om, "drag_heat": Nr * gamma * om * om * 1e-9,
                "external_work": Nr * tau * om * 1e-9, "population_work": Nr * kBT * j * u * 1e-9,
                "kinetic_heat": -Nr * kBT * j * (x + u) * 1e-9, "forward": Nr / NF * jp,
                "reverse": Nr / NF * jm, "omega": om}
    books = ["theta", "drag_heat", "external_work", "population_work", "kinetic_heat", "forward", "reverse"]
    st = {"nP": nP0, "nN": nN0, "m": 0.0}
    for b in books:
        st[b] = 0.0
    hf = float(h)
    end = Fraction(block["end_s"])
    nsteps = (end / h).numerator
    outs = set(outputs)
    rows = {}

    def record(t):
        k = segment_index_at(segs, t)
        s = stage(st["nP"], st["nN"], st["m"], k)
        row = dict(st)
        row["omega"] = 0.0 if s is None else s["omega"]
        rows[t] = row
    record(Fraction(0))
    for n in range(nsteps):
        t = n * h
        k = segment_index_at(segs, t)
        g1 = stage(st["nP"], st["nN"], st["m"], k)
        if g1 is not None:
            d1 = GA * hf * g1["J"]
            g2 = stage(st["nP"] - d1, st["nN"] + d1, st["m"] + d1, k)
            dJ = hf * (DELTA * g1["J"] + (1.0 - DELTA) * g2["J"])
            st["nP"] = st["nP"] - dJ
            st["nN"] = st["nN"] + dJ
            st["m"] = st["m"] + dJ
            for b in books:
                st[b] = st[b] + hf * (DELTA * g1[b] + (1.0 - DELTA) * g2[b])
        tn = (n + 1) * h
        if tn in outs:
            record(tn)
    return rows, {"nP0": nP0, "nN0": nN0, "V0": V0, "Theta": Theta, "Nr": Nr}
