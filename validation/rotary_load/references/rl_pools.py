"""Arm 4: finite pools with the capacitor (LAWS.md 2, 3, 6, 10, 11), in decimal.

The state is m (fmol), the net ions moved from P to N. On each segment of the merged torque and lock
schedules dm/dt = g(m) is autonomous. Two methods of different kinds:
  A: the quadrature t - t_k = int dm'/g(m') inverted for m(t) by Newton (Gauss-Legendre in m), each
     readout by y(t) - y(t_k) = int ydot(m')/g(m') dm';
  B: Gragg-Bulirsch-Stoer extrapolation of the modified midpoint rule in t, on the augmented state.
"""
from decimal import Decimal as D, localcontext, getcontext
from fractions import Fraction

from rl_core import (N_F, K_B, E_CH, F_FARADAY, U, dbl, frac, pi, solve_root, e_j_bar, segments_of,
                     segment_index_at, dec_frac, gauss_legendre, POOL_PREC, K_4)
from rl_held import drag_of

E9 = D('1e-9')
# component order of the augmented state
COMP = ["m", "theta", "drag_heat", "external_work", "population_work", "kinetic_heat", "forward", "reverse"]
SERIES_POOL = ["theta", "omega", "drag_heat", "external_work", "population_work", "kinetic_heat",
               "forward", "reverse", "n_P", "n_N", "V_PN"]
ACCUMULATED = {"theta", "drag_heat", "external_work", "population_work", "kinetic_heat", "forward", "reverse"}


class PoolWorld:
    def __init__(self, name, block):
        self.name = name
        self.block = block
        T = dbl(block["temperature_K"])
        self.T = T
        self.kBT = K_B * T * D(10) ** 21
        self.RT = self.kBT * E9 * N_F
        ion = block["ion"]
        assert not ion["held"]
        self.z = dbl(ion["valence"])
        with localcontext() as ctx:
            ctx.prec = 200
            self.VP = dbl(ion["volumes_pL"]["P"])
            self.VN = dbl(ion["volumes_pL"]["N"])
            self.cP0 = dbl(ion["start_mM"]["P"])
            self.cN0 = dbl(ion["start_mM"]["N"])
            self.nP0 = self.VP * self.cP0          # exact from the doubles
            self.nN0 = self.VN * self.cN0
        mem = block["membrane"]
        self.C = dbl(mem["capacitance_pF"])
        self.V0 = dbl(mem["start_voltage_mV"])
        pop = block["population"]
        self.kappa = dbl(pop["capacity_fmol_s"])
        self.lam = dbl(pop["load_share"])
        self.zeta = dbl(pop["voltage_share"])
        self.c = D(pop["steps_per_turn"])
        rot = block["rotor"]
        assert rot["turned"]
        self.Nr = D(rot["count"])
        self.gamma = drag_of(rot)
        self.Theta = 2 * pi() / self.c
        self.r = self.Theta ** 2 * self.gamma / self.kBT
        self.kn = self.kappa * N_F / self.Nr                  # per-rotor factor of b+-
        self.psi_per_mV = E_CH * D('1e-3') / (K_B * T)
        self.zF_C = self.z * F_FARADAY / self.C               # mV per fmol
        self.J_per_j = self.Nr / N_F                          # fmol/s per (cycles/s per rotor)
        self.segs = segments_of(block)
        self.seg_ctrl = []
        for (t0, t1, tau, lk) in self.segs:
            tau = dbl(tau)
            self.seg_ctrl.append({"tau": tau, "locked": lk == 1, "w0": -self.Theta * tau / self.kBT})
        self.end = frac(block["end_s"])
        self.outputs = [frac(t) for t in block["outputs_s"]]
        self._guess = None
        self.n_eval = 0

    # ---------------------------------------------------------------- the state's root and rates
    def state(self, m, k):
        """The root and every stage value at state m under segment k's controls (unlocked)."""
        ctl = self.seg_ctrl[k]
        nP = self.nP0 - m
        nN = self.nN0 + m
        cP = nP / self.VP
        cN = nN / self.VN
        V = self.V0 - self.zF_C * m
        psi = self.psi_per_mV * V
        x = (cN / cP).ln() - self.z * psi
        zpsi = self.z * psi
        if self.zeta + self.zeta == 1:
            e_half = (zpsi / 2).exp()
            ep_v, em_v = e_half, 1 / e_half
        elif self.zeta == 1:
            ep_v, em_v = zpsi.exp(), D(1)
        elif self.zeta == 0:
            ep_v, em_v = D(1), (-zpsi).exp()
        else:
            ep_v, em_v = (self.zeta * zpsi).exp(), (-(1 - self.zeta) * zpsi).exp()
        bp = self.kn * cP * ep_v
        bm = self.kn * cN * em_v
        root = solve_root(bp, bm, ctl["w0"], self.r, self.lam, guess=self._guess)
        self._guess = root.j
        self.n_eval += 1
        return {"m": m, "nP": nP, "nN": nN, "V": V, "psi": psi, "x": x, "bp": bp, "bm": bm, "root": root,
                "j": root.j, "jp": root.jp, "jm": root.jm, "w": root.w, "X": x + root.w,
                "tau": ctl["tau"], "w0": ctl["w0"]}

    def rates(self, m, k, mode="honest"):
        """The augmented state's rates; mode 'P7' moves the ion rows by J+ (LAWS.md 11)."""
        ctl = self.seg_ctrl[k]
        n = len(COMP) + (2 if mode == "P7" else 0)
        if ctl["locked"]:
            return [D(0)] * n, None
        s = self.state(m, k)
        j, jp, jm, w, X = s["j"], s["jp"], s["jm"], s["w"], s["X"]
        Nr, Th = self.Nr, self.Theta
        om = Th * j
        J = self.J_per_j * j
        Jp = self.J_per_j * jp
        Jm = self.J_per_j * jm
        out = [J if mode == "honest" else Jp,
               om,
               Nr * self.gamma * om * om * E9,
               Nr * ctl["tau"] * om * E9,
               Nr * self.kBT * j * w * E9,
               -Nr * self.kBT * j * X * E9,
               Jp,
               Jm]
        if mode == "P7":
            out.append(self.RT * s["x"] * Jm)        # R7e's rate, RT x J-
            out.append(J)                            # the booked transfer
        return out, s

    def free_energy(self, m):
        nP = self.nP0 - m
        nN = self.nN0 + m
        V = self.V0 - self.zF_C * m
        Fp = self.RT * (nP * ((nP / self.VP).ln() - 1) + nN * ((nN / self.VN).ln() - 1))
        Fc = self.C * V * V / 2 * D('1e-6')
        return Fp + Fc

    def x_of(self, m):
        nP = self.nP0 - m
        nN = self.nN0 + m
        V = self.V0 - self.zF_C * m
        return ((nN / self.VN) / (nP / self.VP)).ln() - self.z * self.psi_per_mV * V

    def omega_at(self, m, t):
        k = segment_index_at(self.segs, t)
        if self.seg_ctrl[k]["locked"]:
            return D(0), None, k
        s = self.state(m, k)
        return self.Theta * s["j"], s, k

    # ---------------------------------------------------------------- node grids
    def nodes_with(self, times):
        """A sorted grid holding the given times and every segment boundary."""
        pts = set(times)
        top = max(times)
        for (t0, t1, _, _) in self.segs:
            pts.add(t0)
            pts.add(t1)
        return sorted(p for p in pts if 0 <= p <= top)

    def seg_of_interval(self, a, b):
        k = segment_index_at(self.segs, a)
        t0, t1, _, _ = self.segs[k]
        if not (t0 <= a and b <= t1):
            raise ValueError("an interval crosses a segment boundary")
        return k

    # ---------------------------------------------------------------- method A
    def traj_quadrature(self, times, mode="honest", N=24, prec=POOL_PREC):
        """Method A at the given times (Fractions, 0 first). Returns {t: [components]}."""
        with localcontext() as ctx:
            ctx.prec = prec
            grid = self.nodes_with(times)
            nodes, weights = gauss_legendre(N, prec)
            ncomp = len(COMP) + (2 if mode == "P7" else 0)
            Y = [D(0)] * ncomp
            out = {grid[0]: list(Y)}
            eps = D(10) ** (-(prec - 10))
            for a, b in zip(grid[:-1], grid[1:]):
                k = self.seg_of_interval(a, b)
                H = dec_frac(b - a)
                if self.seg_ctrl[k]["locked"]:
                    out[b] = list(Y)
                    continue
                m0 = Y[0]

                def g(mm):
                    return self.rates(mm, k, mode)[0][0]
                # predictor: RK4, four substeps
                h4 = H / 4
                m = m0
                for _ in range(4):
                    k1 = g(m)
                    k2 = g(m + h4 / 2 * k1)
                    k3 = g(m + h4 / 2 * k2)
                    k4 = g(m + h4 * k3)
                    m = m + h4 / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                for it in range(60):
                    half = (m - m0) / 2
                    mid = (m + m0) / 2
                    I = D(0)
                    for xi, wi in zip(nodes, weights):
                        I += wi / g(mid + half * xi)
                    I *= half
                    gm = g(m)
                    dm = (I - H) * gm
                    m = m - dm
                    if abs(dm) <= eps * (abs(m0) + abs(m - m0)):
                        break
                else:
                    raise ArithmeticError("method A's inversion did not converge")
                half = (m - m0) / 2
                mid = (m + m0) / 2
                acc = [D(0)] * ncomp
                for xi, wi in zip(nodes, weights):
                    rt, _ = self.rates(mid + half * xi, k, mode)
                    inv = wi / rt[0]
                    for i in range(1, ncomp):
                        acc[i] += rt[i] * inv
                Y = [m] + [Y[i] + acc[i] * half for i in range(1, ncomp)]
                out[b] = list(Y)
            return out

    # ---------------------------------------------------------------- method B
    def _gbs(self, Y0, H, k, mode, K):
        def F(Y):
            return self.rates(Y[0], k, mode)[0]
        f0 = F(Y0)
        rows = []
        for jj in range(1, K + 1):
            n = 2 * jj
            h = H / n
            z0 = list(Y0)
            z1 = [a + h * b for a, b in zip(Y0, f0)]
            for _ in range(1, n):
                fz = F(z1)
                z2 = [a + 2 * h * b for a, b in zip(z0, fz)]
                z0, z1 = z1, z2
            fz = F(z1)
            res = [(a + b + h * c) / 2 for a, b, c in zip(z1, z0, fz)]
            row = [res]
            for kk in range(1, jj):
                ratio = (D(n) / D(2 * (jj - kk))) ** 2 - 1
                cur = row[kk - 1]
                prev = rows[-1][kk - 1]
                row.append([c + (c - p) / ratio for c, p in zip(cur, prev)])
            rows.append(row)
        best = rows[-1][-1]
        err = [abs(a - b) for a, b in zip(rows[-1][-1], rows[-1][-2])]
        return best, err

    def traj_gbs(self, times, mode="honest", K=8, prec=POOL_PREC):
        """Method B at the given times. Returns ({t: [components]}, max relative error estimate)."""
        with localcontext() as ctx:
            ctx.prec = prec
            grid = self.nodes_with(times)
            ncomp = len(COMP) + (2 if mode == "P7" else 0)
            Y = [D(0)] * ncomp
            out = {grid[0]: list(Y)}
            worst = D(0)
            for a, b in zip(grid[:-1], grid[1:]):
                k = self.seg_of_interval(a, b)
                if self.seg_ctrl[k]["locked"]:
                    out[b] = list(Y)
                    continue
                Yn, err = self._gbs(Y, dec_frac(b - a), k, mode, K)
                for i in range(ncomp):
                    sc = abs(Yn[i] - Y[i]) + abs(Yn[i])
                    if sc > 0:
                        worst = max(worst, err[i] / sc)
                Y = Yn
                out[b] = list(Y)
            return out, worst

    # ---------------------------------------------------------------- LAWS.md 10's model and Euler
    def stepped(self, h, scheme, mode="honest", prec=POOL_PREC, save=None):
        """The explicit pair of ARS(2,2,2) ('pair') or explicit Euler ('euler') at step h (Fraction),
        in decimal. Returns {t: [components]} at the saved times (default: every step time)."""
        with localcontext() as ctx:
            ctx.prec = prec
            ga = 1 - 1 / D(2).sqrt()
            delta = 1 - 1 / (2 * ga)
            nsteps = self.end / h
            assert nsteps.denominator == 1
            nsteps = nsteps.numerator
            ncomp = len(COMP) + (2 if mode == "P7" else 0)
            Y = [D(0)] * ncomp
            hd = dec_frac(h)
            out = {Fraction(0): list(Y)}
            for n in range(nsteps):
                t = n * h
                k = segment_index_at(self.segs, t)
                g1 = self.rates(Y[0], k, mode)[0]
                if scheme == "pair":
                    Y2 = [a + ga * hd * b for a, b in zip(Y, g1)]
                    g2 = self.rates(Y2[0], k, mode)[0]
                    Y = [a + hd * (delta * b + (1 - delta) * c) for a, b, c in zip(Y, g1, g2)]
                elif scheme == "euler":
                    Y = [a + hd * b for a, b in zip(Y, g1)]
                else:
                    raise ValueError(scheme)
                tn = (n + 1) * h
                if save is None or tn in save:
                    out[tn] = list(Y)
            return out

    # ---------------------------------------------------------------- RK4 at low precision (check 12)
    def rk4_m(self, m, k, H, nsub, prec=40):
        with localcontext() as ctx:
            ctx.prec = prec
            if self.seg_ctrl[k]["locked"]:
                return m
            h = H / nsub

            def g(mm):
                return self.rates(mm, k)[0][0]
            for _ in range(nsub):
                k1 = g(m)
                k2 = g(m + h / 2 * k1)
                k3 = g(m + h / 2 * k2)
                k4 = g(m + h * k3)
                m = m + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            return m
