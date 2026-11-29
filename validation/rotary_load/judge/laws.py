"""LAWS.md's formulas, in decimal: the constants, the root, e_j, the rate-error bounds, the rates.

Every function takes the world's declared numbers as their doubles' exact values (LAWS.md section 0) and the
reference's root quantities as decimals. Nothing here is engine code.
"""

from decimal import Decimal

from .dec import D, TWO, U, ZERO, ONE

# LAWS.md section 0: the constants, read as their literal decimals.
CONSTANT_LITERALS = {"N_A": "6.02214076e23", "k_B": "1.380649e-23", "e": "1.602176634e-19", "n_f": "602214076"}
N_A = Decimal(CONSTANT_LITERALS["N_A"])
K_B = Decimal(CONSTANT_LITERALS["k_B"])
E_CHARGE = Decimal(CONSTANT_LITERALS["e"])
N_F = Decimal(CONSTANT_LITERALS["n_f"])
FARADAY = N_A * E_CHARGE
NANO = Decimal("1e-9")


def kBT_of(T):
    """k_BT = k_B T x 10**21, in pN nm."""
    return K_B * T * Decimal(10) ** 21


def RT_of(T):
    """RT = k_BT x 10**-9 x n_f, in pJ/fmol."""
    return kBT_of(T) * NANO * N_F


class Constants:
    """The engine constants of the root's solve (LAWS.md section 9.4; CRITERIA.md section 11)."""

    def __init__(self, L_br, c_plus, c_minus, a_max=None, filed=False, note=None):
        self.L_br = int(L_br)
        self.c_plus = D(c_plus)
        self.c_minus = D(c_minus)
        self.a_max = a_max
        self.filed = filed
        self.note = note

    @property
    def K4(self):
        """K4 = 64 + c+ + c- (LAWS.md section 9.3)."""
        return Decimal(64) + self.c_plus + self.c_minus

    def describe(self):
        return {"bracket_halvings": self.L_br, "c_forward": str(self.c_plus), "c_reverse": str(self.c_minus),
                "filed": self.filed, "note": self.note}


# The ceilings, fixed by CRITERIA.md section 11: L_br >= 52, c+ and c- <= 1024. A refused note forms every
# entry with these in place of the constants.
CEILING_L_BR = 52
CEILING_C = 1024
CEILINGS = Constants(CEILING_L_BR, CEILING_C, CEILING_C, filed=False, note="ceilings")


def e_j(consts, jfree_fprime, jstar_abs, jplus, jminus):
    """LAWS.md section 9.1: 2**-L_br |j_free| f' + u (4 |j*| + (2 c+ + 4) j+ + (2 c- + 4) j-)."""
    return (TWO ** (-consts.L_br) * jfree_fprime
            + U * (4 * jstar_abs + (2 * consts.c_plus + 4) * jplus + (2 * consts.c_minus + 4) * jminus))


def e_bar(jfree_fprime, jstar_abs, jplus, jminus):
    """e_j at the ceilings (LAWS.md section 9.1)."""
    return e_j(CEILINGS, jfree_fprime, jstar_abs, jplus, jminus)


def solve_root(bp, bm, lam, w0, r):
    """The root of f(j) = j - b+ e^(-lam (w0 + r j)) + b- e^((1 - lam)(w0 + r j)) (LAWS.md section 3), by a
    Newton iteration kept inside its bracket [0, j_free], to the judge's precision."""
    lam = D(lam)
    oml = ONE - lam

    def parts(j):
        w = w0 + r * j
        return w, bp * (-lam * w).exp(), bm * (oml * w).exp()

    jfree = bp * (-lam * w0).exp() - bm * (oml * w0).exp()
    j = jfree
    if r != 0 and jfree != 0:
        lo, hi = (ZERO, jfree) if jfree > 0 else (jfree, ZERO)
        for _ in range(2000):
            w, jp, jm = parts(j)
            f = j - jp + jm
            if f == 0:
                break
            if f > 0:
                hi = min(hi, j)
            else:
                lo = max(lo, j)
            fp = ONE + r * (lam * jp + oml * jm)
            jn = j - f / fp
            if not (lo <= jn <= hi):
                jn = (lo + hi) / 2
            if abs(jn - j) <= abs(jn) * Decimal("1e-86") or jn == j:
                j = jn
                break
            j = jn
    w, jp, jm = parts(j)
    fp = ONE + r * (lam * jp + oml * jm)
    return {"j_star": j, "j_free": jfree, "j_plus": jp, "j_minus": jm, "f_prime": fp, "w": w}


def root_held(world, tau):
    """The root of a held, neutral drive (arms 3 and 5) at the torque tau (LAWS.md sections 3 and 5)."""
    x = (world.cN0 / world.cP0).ln()
    bp = world.kappa * world.cP0 * N_F / world.N_r
    bm = world.kappa * world.cN0 * N_F / world.N_r
    w0 = -world.Theta * D(tau) / world.kBT
    r = world.Theta * world.Theta * world.gamma / world.kBT
    res = solve_root(bp, bm, world.lam, w0, r)
    res.update(x=x, w0=w0, r=r, bp=bp, bm=bm, X=x + res["w"], omega=world.Theta * res["j_star"])
    return res


def pool_state(world, m):
    """Arm 4's state m (fmol moved P to N): amounts, concentrations, voltage and psi (LAWS.md section 6)."""
    nP = world.nP0 - m
    nN = world.nN0 + m
    cP = nP / world.VP
    cN = nN / world.VN
    V = world.V0 - world.z * FARADAY * m / world.C
    psi = E_CHARGE * V * Decimal("1e-3") / (K_B * world.T)
    return {"n_P": nP, "n_N": nN, "c_P": cP, "c_N": cN, "V_PN": V, "psi": psi}


def root_pools(world, m, tau):
    """The root at arm 4's state m under the torque tau (LAWS.md sections 2, 3 and 6)."""
    st = pool_state(world, m)
    z = world.z
    zeta = world.zeta
    x = (st["c_N"] / st["c_P"]).ln() - z * st["psi"]
    bp = world.kappa * st["c_P"] * (zeta * z * st["psi"]).exp() * N_F / world.N_r
    bm = world.kappa * st["c_N"] * (-(ONE - zeta) * z * st["psi"]).exp() * N_F / world.N_r
    w0 = -world.Theta * D(tau) / world.kBT
    r = world.Theta * world.Theta * world.gamma / world.kBT
    res = solve_root(bp, bm, world.lam, w0, r)
    res.update(x=x, w0=w0, r=r, bp=bp, bm=bm, X=x + res["w"], omega=world.Theta * res["j_star"], state=st)
    return res


def root_terms_with_magnitudes(res, lam):
    """The five root terms of arm 4's `max` and `start` (SPEC.md section 6) as {term: (value, magnitude)},
    the magnitude being what each formula's terms add to (CRITERIA.md section 4: each sum inside an absolute
    value taken as the sum of its terms' magnitudes): j_free_fprime, j_star, j_plus, j_minus and w."""
    lam = D(lam)
    oml = ONE - lam
    fwd0 = res["bp"] * (-lam * res["w0"]).exp()
    rev0 = res["bm"] * (oml * res["w0"]).exp()
    fp = res["f_prime"]
    return {
        "j_free_fprime": (abs(res["j_free"]) * fp, (fwd0 + rev0) * fp),
        "j_star": (abs(res["j_star"]), res["j_plus"] + res["j_minus"]),
        "j_plus": (res["j_plus"], res["j_plus"]),
        "j_minus": (res["j_minus"], res["j_minus"]),
        "w": (abs(res["w"]), abs(res["w0"]) + abs(res["r"] * res["j_star"])),
    }


def rate_error_coefficients(series, world, q, tau, ebar):
    """LAWS.md section 9.2's E_y = alpha e_j + (beta+ c+ + beta- c-) u, from a segment's root quantities q
    (j_star, j_plus, j_minus) and the world's inputs; with ebar in alpha where the table puts it. Returns
    ((alpha, beta_plus, beta_minus), (M_alpha, M_beta_plus, M_beta_minus)), M the magnitude each formula's
    terms add to (CRITERIA.md section 4)."""
    Nr = D(world.N_r)
    Th = world.Theta
    g = world.gamma
    kBT = world.kBT
    lam = world.lam
    r = Th * Th * g / kBT
    tau = D(tau)
    w0 = -Th * tau / kBT
    x = world.x_held if world.held else None
    j = q["j_star"]
    jp = q["j_plus"]
    jm = q["j_minus"]
    z = ZERO
    if series in ("theta", "omega"):
        return (Th, z, z), (Th, z, z)
    if series == "drag_heat":
        a = Nr * g * Th * Th * (2 * abs(j) + ebar) * NANO
        return (a, z, z), (a, z, z)
    if series == "external_work":
        a = Nr * abs(tau) * Th * NANO
        return (a, z, z), (a, z, z)
    if series == "population_work":
        a = Nr * kBT * (abs(w0 + 2 * r * j) + r * ebar) * NANO
        m = Nr * kBT * (abs(w0) + 2 * r * abs(j) + r * ebar) * NANO
        return (a, z, z), (m, z, z)
    if series == "kinetic_heat":
        a = Nr * kBT * (abs(x + w0 + 2 * r * j) + r * ebar) * NANO
        m = Nr * kBT * (abs(x) + abs(w0) + 2 * r * abs(j) + r * ebar) * NANO
        return (a, z, z), (m, z, z)
    if series == "forward":
        a = (Nr / N_F) * lam * r * jp * (ONE + 2 * lam * r * ebar)
        b = (Nr / N_F) * jp
        return (a, b, z), (a, b, z)
    if series == "reverse":
        oml = ONE - lam
        a = (Nr / N_F) * oml * r * jm * (ONE + 2 * oml * r * ebar)
        b = (Nr / N_F) * jm
        return (a, z, b), (a, z, b)
    raise KeyError(series)


def E_y(coeffs, ej, consts):
    a, bp, bm = coeffs
    return a * ej + (bp * consts.c_plus + bm * consts.c_minus) * U


def segment_rates(world, q, tau):
    """Each accumulated readout's rate on a held segment (LAWS.md section 4), from the case's values: omega,
    and for a turned rotor j_star, w, X, j_plus and j_minus."""
    Nr = D(world.N_r)
    g = world.gamma
    om = q["omega"]
    tau = D(tau)
    rates = {"theta": om, "drag_heat": Nr * g * om * om * NANO, "external_work": Nr * tau * om * NANO}
    if world.turned:
        j = q["j_star"]
        rates["population_work"] = Nr * world.kBT * j * q["w"] * NANO
        rates["kinetic_heat"] = -Nr * world.kBT * j * q["X"] * NANO
        rates["forward"] = q["j_plus"] * Nr / N_F
        rates["reverse"] = q["j_minus"] * Nr / N_F
    return rates
