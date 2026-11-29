"""Arms 3 and 5: a turned rotor at a held drive (LAWS.md 3, 5, 7) and a free rotor (LAWS.md 1, 7)."""
from decimal import Decimal as D, localcontext
from fractions import Fraction

from rl_core import (N_F, K_B, U, dbl, frac, pi, solve_root, closed_form_root, e_j_bar, segments_of,
                     segment_index_at, overlap, dec_frac, K_ACC, K_OMEGA, C_PLUS, C_MINUS, f_of)

SERIES_TURNED = ["theta", "omega", "drag_heat", "external_work", "population_work", "kinetic_heat",
                 "forward", "reverse"]
SERIES_FREE = ["theta", "omega", "drag_heat", "external_work"]
ACCUMULATED = {"theta", "drag_heat", "external_work", "population_work", "kinetic_heat", "forward", "reverse"}
E9 = D('1e-9')


def drag_of(rotor):
    v = dbl(rotor["drag"]["value"])
    per = rotor["drag"]["per"]
    if per == "rad_per_s":
        return v
    if per == "Hz":
        return v / (2 * pi())
    raise ValueError(per)


class HeldWorld:
    """A world of arm 3 or 5 (turned at a held neutral drive, or a free rotor)."""

    def __init__(self, name, block, overrides=None):
        ov = overrides or {}
        self.name = name
        self.block = block
        T = dbl(block["temperature_K"])
        self.kBT = K_B * T * D(10) ** 21                      # pN nm
        self.RT = self.kBT * E9 * N_F                         # pJ / fmol
        rot = block["rotor"]
        self.Nr = D(rot["count"])
        self.turned = bool(rot["turned"])
        self.gamma = ov.get("gamma", drag_of(rot))
        self.segs = segments_of(block)
        self.end = frac(block["end_s"])
        self.outputs = [frac(t) for t in block["outputs_s"]]
        self.outputs_f = list(block["outputs_s"])
        if self.turned:
            ion = block["ion"]
            if not ion["held"] or dbl(ion["valence"]) != 0:
                raise ValueError("arms 3 and 5 hold a neutral drive")
            pop = block["population"]
            self.cP = dbl(ion["start_mM"]["P"])
            self.cN = dbl(ion["start_mM"]["N"])
            self.kappa = dbl(pop["capacity_fmol_s"])
            self.lam = dbl(pop["load_share"])
            self.zeta = dbl(pop["voltage_share"])
            self.c = D(pop["steps_per_turn"])
            self.Theta = 2 * pi() / self.c
            self.x = (self.cN / self.cP).ln()                 # z = 0: x = ln(cN/cP)
            self.bp = self.kappa * self.cP * N_F / self.Nr     # e^(zeta z psi) = 1
            self.bm = self.kappa * self.cN * N_F / self.Nr
            self.r = self.Theta ** 2 * self.gamma / self.kBT
        self.cases = [self._segment_case(k) for k in range(len(self.segs))]

    # ---------------------------------------------------------------- per segment
    def _segment_case(self, k):
        t0, t1, tau, lk = self.segs[k]
        tau = dbl(tau)
        locked = (lk == 1)
        c = {"t0": t0, "t1": t1, "tau": tau, "locked": locked}
        if locked:
            raise ValueError("no lock in arms 3 and 5")
        if not self.turned:
            om = tau / self.gamma
            c["omega"] = om
            c["rates"] = {"theta": om, "omega": om,
                          "drag_heat": self.Nr * self.gamma * om * om * E9,
                          "external_work": self.Nr * tau * om * E9}
            c["can_turn"] = (tau != 0)
            return c
        Th, r, lam = self.Theta, self.r, self.lam
        w0 = -Th * tau / self.kBT
        root = solve_root(self.bp, self.bm, w0, r, lam)
        j = root.j
        jp, jm = root.jp, root.jm
        w = w0 + r * j
        X = self.x + w
        om = Th * j
        jfree = root.jfree
        ebar = e_j_bar(abs(jfree) * root.fprime, abs(j), jp, jm)
        c.update({"w0": w0, "root": root, "j": j, "jfree": jfree, "jp": jp, "jm": jm, "fprime": root.fprime,
                  "w": w, "X": X, "omega": om, "ebar": ebar, "can_turn": True})
        Nr, kBT = self.Nr, self.kBT
        c["rates"] = {"theta": om, "omega": om,
                      "drag_heat": Nr * self.gamma * om * om * E9,
                      "external_work": Nr * tau * om * E9,
                      "population_work": Nr * kBT * j * w * E9,
                      "kinetic_heat": -Nr * kBT * j * X * E9,
                      "forward": Nr / N_F * jp,
                      "reverse": Nr / N_F * jm}
        c["drawn_rate"] = -self.RT * (Nr / N_F * j) * self.x     # -RT J x
        c["closed"] = closed_form_root(self.bp, self.bm, w0, r, lam)
        return c

    def series_names(self):
        return SERIES_TURNED if self.turned else SERIES_FREE

    # ---------------------------------------------------------------- rate-error coefficients
    def rate_error(self, k):
        """LAWS.md 9.2 as E_y = alpha e_j + (beta_plus c_plus + beta_minus c_minus) u (SPEC.md 6)."""
        c = self.cases[k]
        z0 = D(0)
        if not self.turned:
            return {y: (z0, z0, z0) for y in SERIES_FREE}
        Th, Nr, r, lam, kBT = self.Theta, self.Nr, self.r, self.lam, self.kBT
        j, eb, jp, jm, w0 = c["j"], c["ebar"], c["jp"], c["jm"], c["w0"]
        out = {}
        out["theta"] = (Th, z0, z0)
        out["omega"] = (Th, z0, z0)
        out["drag_heat"] = (Nr * self.gamma * Th * Th * (2 * abs(j) + eb) * E9, z0, z0)
        out["external_work"] = (Nr * abs(c["tau"]) * Th * E9, z0, z0)
        out["population_work"] = (Nr * kBT * (abs(w0 + 2 * r * j) + r * eb) * E9, z0, z0)
        out["kinetic_heat"] = (Nr * kBT * (abs(self.x + w0 + 2 * r * j) + r * eb) * E9, z0, z0)
        out["forward"] = (Nr / N_F * lam * r * jp * (1 + 2 * lam * r * eb), Nr / N_F * jp, z0)
        out["reverse"] = (Nr / N_F * (1 - lam) * r * jm * (1 + 2 * (1 - lam) * r * eb), z0, Nr / N_F * jm)
        return out

    def E_y(self, k, y, e_j=None):
        """E_y on segment k at e_j (default: e-bar, the ceilings)."""
        a, bp, bm = self.rate_error(k)[y]
        if not self.turned:
            return D(0)
        if e_j is None:
            e_j = self.cases[k]["ebar"]
        return a * e_j + (bp * C_PLUS + bm * C_MINUS) * U

    # ---------------------------------------------------------------- series
    def value(self, y, t):
        """A readout's reference value at time t (a Fraction)."""
        if y == "omega":
            return self.cases[segment_index_at(self.segs, t)]["omega"]
        tot = D(0)
        for c in self.cases:
            dt = overlap(c["t0"], c["t1"], t)
            if dt:
                tot += c["rates"][y] * dec_frac(dt)
        return tot

    def scale(self, y, t):
        if y == "omega":
            return abs(self.cases[segment_index_at(self.segs, t)]["omega"])
        tot = D(0)
        for c in self.cases:
            dt = overlap(c["t0"], c["t1"], t)
            if dt:
                tot += abs(c["rates"][y]) * dec_frac(dt)
        return tot

    def drawn(self, t):
        tot = D(0)
        for c in self.cases:
            dt = overlap(c["t0"], c["t1"], t)
            if dt:
                tot += c["drawn_rate"] * dec_frac(dt)
        return tot

    def drawn_scale(self, t):
        tot = D(0)
        for c in self.cases:
            dt = overlap(c["t0"], c["t1"], t)
            if dt:
                tot += abs(c["drawn_rate"]) * dec_frac(dt)
        return tot

    # ---------------------------------------------------------------- classes, SPEC.md 4
    def first_nonzero_torque_time(self):
        for t, v in self.block["torque_pN_nm"]:
            if v != 0:
                return frac(t)
        return None

    def klass(self, y, t):
        """SPEC.md 4, with reading 1's item 2: an entry whose exact value is 0 by the world's structure is E."""
        if t == 0 and y in ACCUMULATED:
            return "E"
        tnz = self.first_nonzero_torque_time()
        if y == "external_work":
            if tnz is None or t <= tnz:
                return "E"
        if not self.turned and y in ("theta", "drag_heat") and (tnz is None or t <= tnz):
            return "E"          # a free rotor inside a leading zero-torque segment has not moved
        if y == "drag_heat" and self.gamma == 0:
            return "E"
        if y == "omega":
            c = self.cases[segment_index_at(self.segs, t)]
            if not c["can_turn"]:
                return "E"
        return "R"

    # ---------------------------------------------------------------- tolerances at the ceilings
    def tolerance(self, y, t, h, acc):
        """CRITERIA.md 1's e_y(t) (or e_omega) at the ceilings, with S = t/h."""
        S = Fraction(t) / Fraction(h)
        if S.denominator != 1:
            raise ValueError("h does not divide t")
        S = D(S.numerator)
        if y == "omega":
            k = segment_index_at(self.segs, t)
            c = self.cases[k]
            th = self.Theta * c["ebar"] if self.turned else D(0)
            return th + K_OMEGA * U * abs(c["omega"]) + acc
        tot = D(0)
        for k, c in enumerate(self.cases):
            dt = overlap(c["t0"], c["t1"], t)
            if dt:
                tot += dec_frac(dt) * self.E_y(k, y)
        return tot + K_ACC * (S + 1) * U * self.scale(y, t) + acc

    def accuracy(self, y, t):
        """The reference's own bound for a closed-form value: its 40-digit rounding, plus 5e-39 of the larger of
        its scale and |value| (a floor that covers any recomputation from the 40-digit strings, whose rounding is
        at most 5e-40 of each value; the computation's own error, about 1e-90, lies far inside it)."""
        from rl_core import pub_accuracy, ACC_FLOOR
        v = self.value(y, t)
        s = self.scale(y, t)
        return pub_accuracy(v, ACC_FLOOR * max(s, abs(v)))
