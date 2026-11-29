"""Arm 4: the reference trajectory by two methods, its series, classes and scales, cases (max, max_state, start),
SPEC.md 8's checks 4, 9, 10 and 12, the step-error model's tolerances, and the plants P7, P11 to P16."""
from decimal import Decimal as D, localcontext
from fractions import Fraction

from rl_core import (U, N_F, s40, acc3, dec_frac, segment_index_at, e_j_bar, round40, K_4, K_OMEGA, POOL_PREC,
                     ACC_FLOOR)
from rl_pools import PoolWorld, SERIES_POOL, ACCUMULATED, COMP
from build_held import chk, chk_ge, plant_row, divides
import rl_b64

ONE = D(1)
GA_F = None
IDX = {c: i for i, c in enumerate(COMP)}


class PoolRef:
    """The reference of one arm 4 world."""

    def __init__(self, w, steps, retry_step, log=print):
        self.w = w
        self.steps = steps                    # registered steps, coarse to fine
        self.retry_step = retry_step
        self.log = log
        outs = w.outputs
        self.A = w.traj_quadrature(outs, N=20)
        self.B, self.errB = w.traj_gbs(outs, K=12)
        self.vals_A = {t: self.series_at(self.A[t], t) for t in outs}
        self.vals_B = {t: self.series_at(self.B[t], t) for t in outs}
        self.diffAB = D(0)
        self._scales()
        self._accuracies()
        self._cases()

    # ---------------------------------------------------------------- the series from a state
    def series_at(self, Y, t):
        w = self.w
        m = Y[0]
        om, s, k = w.omega_at(m, t)
        out = {"theta": Y[IDX["theta"]], "omega": om, "drag_heat": Y[IDX["drag_heat"]],
               "external_work": Y[IDX["external_work"]], "population_work": Y[IDX["population_work"]],
               "kinetic_heat": Y[IDX["kinetic_heat"]], "forward": Y[IDX["forward"]], "reverse": Y[IDX["reverse"]],
               "n_P": w.nP0 - m, "n_N": w.nN0 + m, "V_PN": w.V0 - w.zF_C * m, "_m": m, "_state": s, "_k": k}
        return out

    # ---------------------------------------------------------------- classes, SPEC.md 4
    def first_nonzero_torque_time(self):
        for t, v in self.w.block["torque_pN_nm"]:
            if v != 0:
                return Fraction(t)
        return None

    def klass(self, y, t):
        if t == 0:
            return "E" if y in ACCUMULATED else "R"
        if y == "external_work":
            tnz = self.first_nonzero_torque_time()
            if tnz is None or t <= tnz:
                return "E"
        if y == "drag_heat" and self.w.gamma == 0:
            return "E"
        if y == "omega":
            k = segment_index_at(self.w.segs, t)
            if self.w.seg_ctrl[k]["locked"]:
                return "E"
        return "S"

    # ---------------------------------------------------------------- scales
    def _scales(self):
        w = self.w
        outs = w.outputs
        segs = w.segs
        self.scale = {}
        bounds = [s[0] for s in segs] + [segs[-1][1]]
        for y in SERIES_POOL:
            sc = {}
            run_max = D(0)
            for t in outs:
                v = self.vals_A[t]
                if t == 0:
                    sc[t] = abs(v[y])
                    run_max = abs(v[y])
                    continue
                if y == "omega":
                    sc[t] = abs(v["omega"])
                elif y in ("n_P", "n_N"):
                    run_max = max(run_max, abs(v[y]))
                    sc[t] = run_max
                else:
                    tot = D(0)
                    for (t0, t1, _, _) in segs:
                        if t0 >= t:
                            break
                        tot += abs(self.vals_A[min(t, t1)][y] - self.vals_A[t0][y])
                    sc[t] = tot
            self.scale[y] = sc
        # the identities' extra scales
        self.F = {t: w.free_energy(self.vals_A[t]["_m"]) for t in outs}
        sF = {}
        for t in outs:
            tot = D(0)
            for (t0, t1, _, _) in segs:
                if t0 >= t:
                    break
                tot += abs(self.F[min(t, t1)] - self.F[t0])
            sF[t] = tot
        self.scale_F = sF
        sm = {}
        for t in outs:
            tot = D(0)
            for (t0, t1, _, _) in segs:
                if t0 >= t:
                    break
                tot += abs(self.vals_A[min(t, t1)]["_m"] - self.vals_A[t0]["_m"])
            sm[t] = tot
        self.scale_m = sm
        self.m_variation = sm[outs[-1]]

    def _accuracies(self):
        self.acc = {}
        worst = D(0)
        for y in SERIES_POOL:
            a = {}
            for t in self.w.outputs:
                vA = self.vals_A[t][y]
                vB = self.vals_B[t][y]
                d = abs(vA - vB)
                sc = self.scale[y][t]
                if sc > 0:
                    worst = max(worst, d / sc)
                elif d != 0:
                    worst = max(worst, D(10) ** 10)
                if self.klass(y, t) == "E":
                    a[t] = D(0)
                    continue
                a[t] = abs(round40(vA) - vA) + 10 * d + ACC_FLOOR * max(sc, abs(vA))
            self.acc[y] = a
        self.diffAB = worst

    # ---------------------------------------------------------------- cases
    @staticmethod
    def terms(s):
        r = s["root"]
        return {"j_free_fprime": abs(r.jfree) * r.fprime, "j_star": abs(s["j"]), "j_plus": s["jp"],
                "j_minus": s["jm"], "w": abs(s["w"])}

    def _cases(self):
        w = self.w
        with localcontext() as ctx:
            ctx.prec = POOL_PREC
            s0 = w.state(D(0), 0)
            self.start = self.terms(s0)
            self.start_state = s0
            best = {}
            for k, (t0, t1, _, _) in enumerate(w.segs):
                if w.seg_ctrl[k]["locked"]:
                    continue
                ma = self.vals_A[t0]["_m"]
                mb = self.vals_A[t1]["_m"]
                lo, hi = (ma, mb) if ma <= mb else (mb, ma)
                n = 64
                grid = [lo + (hi - lo) * i / n for i in range(n + 1)]
                grid[0], grid[-1] = lo, hi
                tv = [self.terms(w.state(m, k)) for m in grid]
                for key in ("j_free_fprime", "j_star", "j_plus", "j_minus", "w"):
                    vals = [d[key] for d in tv]
                    i = max(range(n + 1), key=lambda q: (vals[q], -q))
                    if 0 < i < n:
                        m_best, v_best = self._golden(k, key, grid[i - 1], grid[i + 1])
                        if vals[i] > v_best:
                            m_best, v_best = grid[i], vals[i]
                    else:
                        m_best, v_best = grid[i], vals[i]
                    cur = best.get(key)
                    if cur is None or v_best > cur[0] * (1 + D('1e-50')):
                        best[key] = (v_best, m_best, k)
            self.max = best
            self.ej_max = e_j_bar(best["j_free_fprime"][0], best["j_star"][0], best["j_plus"][0], best["j_minus"][0])
            self.w_max = best["w"][0]
            self.ej_start = e_j_bar(self.start["j_free_fprime"], self.start["j_star"], self.start["j_plus"],
                                    self.start["j_minus"])

    def _golden(self, k, key, a, b):
        w = self.w
        gr = (D(5).sqrt() - 1) / 2

        def fv(m):
            return self.terms(w.state(m, k))[key]
        c = b - gr * (b - a)
        d = a + gr * (b - a)
        fc, fd = fv(c), fv(d)
        for _ in range(160):
            if fc > fd:
                b, d, fd = d, c, fc
                c = b - gr * (b - a)
                fc = fv(c)
            else:
                a, c, fc = c, d, fd
                d = a + gr * (b - a)
                fd = fv(d)
            if abs(b - a) <= D('1e-45') * (abs(a) + abs(b)):
                break
        m = (a + b) / 2
        return m, fv(m)

    def cases_doc(self):
        mx = {key: s40(v[0]) for key, v in self.max.items()}
        mx["m_variation"] = s40(self.m_variation)
        ms = {key: {"m": s40(v[1]), "segment": v[2]} for key, v in self.max.items()}
        st = {key: s40(self.start[key]) for key in ("j_free_fprime", "j_star", "j_plus", "j_minus")}
        return {"segments": None, "max": mx, "max_state": ms, "start": st}

    # ---------------------------------------------------------------- the world document
    def world_doc(self):
        series = {}
        for y in SERIES_POOL:
            cl, va, ac, sc = [], [], [], []
            for t in self.w.outputs:
                k = self.klass(y, t)
                v = self.vals_A[t][y]
                if k == "E":
                    if v != 0:
                        raise ValueError("an E entry that is not zero: %s %s %s" % (self.w.name, y, t))
                    cl.append("E"); va.append("0"); ac.append("0"); sc.append("0")
                    continue
                s = self.scale[y][t]
                if s == 0:
                    raise ValueError("a non-E entry of zero scale: %s %s %s" % (self.w.name, y, t))
                if v == 0:
                    raise ValueError("an exact zero outside class E (reading 1, item 2): %s %s %s" % (self.w.name, y, t))
                cl.append(k); va.append(s40(v)); ac.append(acc3(self.acc[y][t])); sc.append(s40(s))
            series[y] = {"class": cl, "value": va, "accuracy": ac, "scale": sc}
        return {"times_s": [float(t) for t in self.w.outputs], "series": series}

    # ---------------------------------------------------------------- C4.2's bounds at the ceilings
    def bound_material(self, t, h):
        S = Fraction(t) / h
        assert S.denominator == 1
        return K_4 * (D(S.numerator) + 1) * U * (self.w.nP0 + self.w.nN0)

    def bound_turns(self, t, h):
        S = Fraction(t) / h
        w = self.w
        return (K_4 * (D(S.numerator) + 1) * U * (self.scale["theta"][t] + w.Theta * (N_F / w.Nr) *
                                                  (w.nN0 + self.m_variation))
                + 2 * w.Theta * self.ej_max * dec_frac(Fraction(t)))

    def bound_energy(self, t, h):
        S = Fraction(t) / h
        w = self.w
        return (K_4 * (D(S.numerator) + 1) * U * (self.scale["population_work"][t] + self.scale["external_work"][t]
                                                  + self.scale["drag_heat"][t])
                + 2 * w.Nr * w.kBT * self.w_max * self.ej_max * dec_frac(Fraction(t)) * D('1e-9'))

    def e_omega_start(self):
        return self.w.Theta * self.ej_start + K_OMEGA * U * abs(self.vals_A[Fraction(0)]["omega"]) + \
            self.acc["omega"][Fraction(0)]

    # ---------------------------------------------------------------- checks
    def check4(self):
        w = self.w
        worst = self.diffAB / D('1e-30')
        for t in w.outputs:
            if t == 0:
                continue
            v = self.vals_A[t]
            lhs = self.F[Fraction(0)] - self.F[t] + v["external_work"]
            rhs = v["kinetic_heat"] + v["drag_heat"]
            sc = self.scale_F[t] + self.scale["external_work"][t] + self.scale["kinetic_heat"][t] + \
                self.scale["drag_heat"][t]
            worst = max(worst, abs(lhs - rhs) / sc / D('1e-30'))
            th = v["theta"]
            tm = w.Theta * (N_F / w.Nr) * v["_m"]
            sc2 = self.scale["theta"][t] + w.Theta * (N_F / w.Nr) * self.scale_m[t]
            worst = max(worst, abs(th - tm) / sc2 / D('1e-30'))
            if not (-w.nN0 < v["_m"] < w.nP0):
                worst = max(worst, D(2))
        # each segment moves monotonically toward its equilibrium: g keeps one sign at every state the
        # segment visits (its outputs, and a 64-point grid of its m-range), and m moves in that sense
        for k, (t0, t1, _, _) in enumerate(w.segs):
            if w.seg_ctrl[k]["locked"]:
                continue
            ts = [t for t in w.outputs if t0 <= t <= t1]
            ms = [self.vals_A[t]["_m"] for t in ts]
            g0 = w.rates(ms[0], k)[0][0]
            sign = 1 if g0 > 0 else -1
            lo, hi = min(ms), max(ms)
            for i in range(65):
                g = w.rates(lo + (hi - lo) * i / 64, k)[0][0]
                if g * sign <= 0:
                    worst = max(worst, D(2))
            for a, b in zip(ms[:-1], ms[1:]):
                if (b - a) * sign <= 0:
                    worst = max(worst, D(2))
        return chk("4 " + w.name, worst, ONE)

    def check9(self):
        return chk("9 " + self.w.name, self.w.r * self.ej_max, D(2) ** -20)

    def check10(self):
        w = self.w
        steps = list(self.steps) + ([self.retry_step] if self.retry_step else [])
        worst = D(0)
        per = {}
        for h in steps:
            outs = [t for t in w.outputs if divides(h, t)]
            rows, cst = rl_b64.pool_rows(w.block, h, outs)
            ws = D(0)
            r0 = rows[Fraction(0)]
            for t in outs:
                row = rows[t]
                if t == 0:
                    ws = max(ws, abs(D(row["nP"]) - w.nP0) / (4 * U * w.nP0))
                    ws = max(ws, abs(D(row["nN"]) - w.nN0) / (4 * U * w.nN0))
                    ws = max(ws, abs(D(cst["V0"]) - w.V0) / D('1e-6'))
                    ws = max(ws, abs(D(row["omega"]) - self.vals_A[t]["omega"]) / self.e_omega_start())
                    continue
                mat = abs(D(row["nP"]) + D(row["nN"]) - D(r0["nP"]) - D(r0["nN"]))
                ws = max(ws, mat / self.bound_material(t, h))
                turns = abs(D(row["theta"]) - D(cst["Theta"]) * (N_F / w.Nr) * (D(row["nN"]) - D(r0["nN"])))
                ws = max(ws, turns / self.bound_turns(t, h))
                en = abs(D(row["population_work"]) + D(row["external_work"]) - D(row["drag_heat"]))
                ws = max(ws, en / self.bound_energy(t, h))
            per[h] = ws
            worst = max(worst, ws)
        return chk("10 " + w.name, worst, ONE), per

    def check10_parts(self):
        """Reported only: check 10's largest fraction of the identities and of the starts, apart."""
        w = self.w
        steps = list(self.steps) + ([self.retry_step] if self.retry_step else [])
        ident = D(0)
        starts = D(0)
        for h in steps:
            outs = [t for t in w.outputs if divides(h, t)]
            rows, cst = rl_b64.pool_rows(w.block, h, outs)
            r0 = rows[Fraction(0)]
            starts = max(starts, abs(D(r0["nP"]) - w.nP0) / (4 * U * w.nP0),
                         abs(D(r0["nN"]) - w.nN0) / (4 * U * w.nN0),
                         abs(D(r0["omega"]) - self.vals_A[Fraction(0)]["omega"]) / self.e_omega_start())
            for t in outs:
                if t == 0:
                    continue
                row = rows[t]
                ident = max(ident,
                            abs(D(row["nP"]) + D(row["nN"]) - D(r0["nP"]) - D(r0["nN"])) / self.bound_material(t, h),
                            abs(D(row["theta"]) - D(cst["Theta"]) * (N_F / w.Nr) * (D(row["nN"]) - D(r0["nN"])))
                            / self.bound_turns(t, h),
                            abs(D(row["population_work"]) + D(row["external_work"]) - D(row["drag_heat"]))
                            / self.bound_energy(t, h))
        return ident, starts

    def check12(self, steps):
        """No heat's rate falls by half within a step, along the reference trajectory."""
        w = self.w
        ga = 1 - 1 / D(2).sqrt()
        fine = min(steps)
        smallest = None
        outs = w.outputs
        with localcontext() as ctx:
            ctx.prec = 40
            for a, b in zip(outs[:-1], outs[1:]):
                k = segment_index_at(w.segs, a)
                if w.seg_ctrl[k]["locked"]:
                    continue
                m = +self.vals_A[a]["_m"]
                n_fine = (b - a) / fine
                assert n_fine.denominator == 1
                t = a
                for _ in range(n_fine.numerator):
                    _, s0 = w.rates(m, k)
                    rD0, rQ0 = self._heat_rates(s0, k)
                    for h in steps:
                        if not divides(h, t):
                            continue
                        m2 = w.rk4_m(m, k, ga * dec_frac(h), 2)
                        _, s2 = w.rates(m2, k)
                        rD2, rQ2 = self._heat_rates(s2, k)
                        for r0, r2 in ((rD0, rD2), (rQ0, rQ2)):
                            if r0 == 0:
                                continue
                            ratio = r2 / r0          # a stage rate at or below zero gives a ratio <= 0, a fail
                            smallest = ratio if smallest is None else min(smallest, ratio)
                    m = w.rk4_m(m, k, dec_frac(fine), 2)
                    t = t + fine
        return chk_ge("12 " + w.name, smallest, D(1) / 2), smallest

    def _heat_rates(self, s, k):
        w = self.w
        om = w.Theta * s["j"]
        return (w.Nr * w.gamma * om * om * D('1e-9'), -w.Nr * w.kBT * s["j"] * s["X"] * D('1e-9'))

    # ---------------------------------------------------------------- the step-error model (LAWS.md 10)
    def model_tolerances(self, steps):
        """tau_expected = 3 est + a_min + e_round per series, from the explicit pair at the three steps."""
        w = self.w
        h1, h2, h3 = steps
        outs = w.outputs
        cmp_t = [t for t in outs if t > 0]
        runs = {}
        for h in (h1, h2, h3):
            Y = w.stepped(h, "pair", save=set(outs))
            runs[h] = {t: self.series_at(Y[t], t) for t in outs}
        self.model_runs = runs
        tau = {}
        orders = {}
        for y in SERIES_POOL:
            d2 = max(abs(runs[h2][t][y] - runs[h1][t][y]) for t in cmp_t)
            d1 = max(abs(runs[h3][t][y] - runs[h2][t][y]) for t in cmp_t)
            est = max(d1 / 3, d2 / 12)
            S3 = (outs[-1] / h3)
            e_round = K_4 * (D(S3.numerator) + 1) * U * self.scale[y][outs[-1]]
            accs = [self.acc[y][t] for t in cmp_t if self.klass(y, t) != "E"]
            a_min = min(accs) if accs else D(0)
            tau[y] = 3 * est + a_min + e_round
            orders[y] = (d2 / d1).ln() / D(2).ln() if d1 > 0 and d2 > 0 else None
        self.tau_exp = tau
        self.model_orders = orders
        return tau

    def s_rows_max(self, planted_vals, y):
        """max over the compared times of |y_p - y_ref| (class S, one step), with its time."""
        best = None
        for t in self.w.outputs:
            if t == 0:
                continue
            d = abs(planted_vals[t][y] - self.vals_A[t][y])
            if best is None or d > best[0]:
                best = (d, t)
        return best


# ------------------------------------------------------------------------------------------- the plants

def plants_arm4(R, steps, restart, p7_run, log=print):
    """P7, P11 to P16 at their places (CRITERIA.md 6.1), sized at the ceilings (6.2).
    steps: the world's three registered steps; restart: (step, time) of the support run."""
    w = R.w
    h1, h2, h3 = steps
    tau = R.tau_exp
    outs = w.outputs
    rows, reported, planted = [], [], {}
    Th_nf = w.Theta * (N_F / w.Nr)
    name = w.name

    def S_row(plant, y, pv, step_s):
        d, t = R.s_rows_max(pv, y)
        return plant_row(plant, "C4.1", y, "S", name, step_s, float(t), R.vals_A[t][y], pv[t][y], d, tau[y])

    def R_row(plant, ident, resid_fn, h, step_s):
        best = None
        for t in outs:
            if t == 0 or not divides(h, t):
                continue
            r = resid_fn(t)
            b = {"material": R.bound_material, "turns": R.bound_turns, "rotor_energy": R.bound_energy}[ident](t, h)
            ratio = abs(r) / b
            if best is None or ratio > best[0]:
                best = (ratio, t, r, b)
        _, t, r, b = best
        return plant_row(plant, "C4.2", ident, "R", name, step_s, float(t), D(0), r, abs(r), b)

    # ---- P7: the reverse step's ion not moved (an engine plant at h3)
    nst = (w.end / h3).numerator
    st_times = [h3 * i for i in range(nst + 1)]
    G, errG = w.traj_gbs(st_times, mode="P7", K=8)
    A7 = w.traj_quadrature(outs, mode="P7", N=20)
    worst = D(0)
    for t in outs:
        for i in range(len(G[t])):
            sc = abs(G[t][i]) + abs(G[Fraction(0)][i])
            if sc > 0:
                worst = max(worst, abs(G[t][i] - A7[t][i]) / sc)
    R.p7_diff = worst
    pv7 = {t: R.series_at(G[t], t) for t in outs}
    for y in ("n_P", "n_N", "V_PN"):
        rows.append(S_row("P7", y, pv7, float(h3)))
    rows.append(R_row("P7", "turns", lambda t: pv7[t]["theta"] - Th_nf * (pv7[t]["n_N"] - w.nN0), h3, float(h3)))
    planted["P7"] = {"%s|%r" % (name, float(h3)): {
        y: {"times_s": [float(t) for t in outs], "value": [s40(pv7[t][y]) for t in outs]} for y in SERIES_POOL}}
    # its row names the identity `turns`; reading 1, item 6 asks every named series, so the planted run's turns
    # residual, theta - Theta (n_f/N_r)(n_N - n_N(0)), is published beside the series it is formed from
    planted["P7"]["%s|%r" % (name, float(h3))]["turns"] = {
        "times_s": [float(t) for t in outs],
        "value": [s40(pv7[t]["theta"] - Th_nf * (pv7[t]["n_N"] - w.nN0)) for t in outs]}
    # its residuals at every step time, with s_R and tau_R
    model = w.stepped(h3, "pair", mode="P7")
    iR7e = len(COMP)
    iJb = len(COMP) + 1
    mat_res, mat_sc, mat_tr = ["0"], ["0"], ["0"]          # t = 0, every step time present (reading 1)
    en_res, en_sc, en_tr = ["0"], ["0"], ["0"]
    tv_mat = D(0)
    tv_en = D(0)
    prev = G[Fraction(0)]
    F_prev = w.free_energy(prev[0])
    for t in st_times[1:]:
        Y = G[t]
        F_now = w.free_energy(Y[0])
        tv_mat += abs(Y[0] - prev[0]) + abs(Y[iJb] - prev[iJb])
        tv_en += (abs(F_now - F_prev) + abs(Y[IDX["external_work"]] - prev[IDX["external_work"]]) +
                  abs(Y[IDX["kinetic_heat"]] - prev[IDX["kinetic_heat"]]) +
                  abs(Y[IDX["drag_heat"]] - prev[IDX["drag_heat"]]))
        r7m = Y[IDX["reverse"]]
        r7e = Y[iR7e]
        mat_res.append(s40(r7m))
        mat_sc.append(s40(tv_mat))
        mat_tr.append(s40(3 * abs(model[t][IDX["reverse"]] - r7m)))
        en_res.append(s40(r7e))
        en_sc.append(s40(tv_en))
        en_tr.append(s40(3 * abs(model[t][iR7e] - r7e)))
        prev = Y
        F_prev = F_now
    ts_f = [float(t) for t in st_times]
    reported.append({"plant": "P7", "run": p7_run, "ledger": "material", "times_s": ts_f,
                     "residual": mat_res, "scale": mat_sc, "truncation": mat_tr})
    reported.append({"plant": "P7", "run": p7_run, "ledger": "energy", "times_s": ts_f,
                     "residual": en_res, "scale": en_sc, "truncation": en_tr})

    honest = R.vals_A
    # ---- P11: the source pool never debited
    nP_0 = honest[Fraction(0)]["n_P"]
    pv11 = {t: dict(honest[t], n_P=nP_0) for t in outs}
    rows.append(R_row("P11", "material", lambda t: pv11[t]["n_P"] + honest[t]["n_N"] - nP_0 -
                      honest[Fraction(0)]["n_N"], h3, float(h3)))
    rows.append(S_row("P11", "n_P", pv11, float(h3)))
    # ---- P12: the angle from the forward record alone
    pv12 = {t: dict(honest[t], theta=Th_nf * honest[t]["forward"]) for t in outs}
    rows.append(R_row("P12", "turns", lambda t: pv12[t]["theta"] - Th_nf * (honest[t]["n_N"] -
                                                                             honest[Fraction(0)]["n_N"]),
                      h3, float(h3)))
    rows.append(S_row("P12", "theta", pv12, float(h3)))
    # ---- P13: the drag heat at half
    pv13 = {t: dict(honest[t], drag_heat=honest[t]["drag_heat"] / 2) for t in outs}
    rows.append(R_row("P13", "rotor_energy", lambda t: honest[t]["population_work"] + honest[t]["external_work"] -
                      pv13[t]["drag_heat"], h3, float(h3)))
    rows.append(S_row("P13", "drag_heat", pv13, float(h3)))
    # ---- P14: explicit Euler at the three steps (the references' series)
    eul = {}
    for h in (h1, h2, h3):
        Y = w.stepped(h, "euler", save=set(outs))
        eul[h] = {t: R.series_at(Y[t], t) for t in outs}
    planted["P14"] = {"%s|%r" % (name, float(h)): {
        y: {"times_s": [float(t) for t in outs], "value": [s40(eul[h][t][y]) for t in outs]} for y in SERIES_POOL}
        for h in (h1, h2, h3)}
    cmp_t = [t for t in outs if t > 0]
    R.p14_orders = {}
    for y in ("n_N", "V_PN", "theta"):
        d2 = max(abs(eul[h2][t][y] - eul[h1][t][y]) for t in cmp_t)
        d1 = max(abs(eul[h3][t][y] - eul[h2][t][y]) for t in cmp_t)
        q = (d2 / d1).ln() / D(2).ln()
        R.p14_orders[y] = q
        d, t = R.s_rows_max(eul[h3], y)
        rows.append(plant_row("P14", "C4.1", y, "S", name, float(h3), float(t), honest[t][y], eul[h3][t][y], d,
                              tau[y], planted_order=q))
    # ---- P15: the rotor creeps inside the lock
    for k, (t0, t1, _, _) in enumerate(w.segs):
        if not w.seg_ctrl[k]["locked"]:
            continue
        inside = [t for t in outs if t0 < t <= t1 and divides(h3, t)]
        creep = (D(2) ** -20) * w.Theta * dec_frac(t1 - t0)
        rows.append(plant_row("P15", "C4.3", "theta", "E", name, float(h3), float(t1), honest[t1]["theta"],
                              honest[t0]["theta"] + creep, creep, None, expected_count=len(inside)))
    # ---- P16: the restart read one output late
    hr, tr = restart
    rs = [t for t in outs if t >= tr and divides(hr, t)]
    count = 0
    best = None
    for a, b in zip(rs[:-1], rs[1:]):
        d = abs(honest[b]["theta"] - honest[a]["theta"])
        if d != 0:
            count += 1
            if best is None or d > best[0]:
                best = (d, a)
    d, a = best
    nxt = rs[rs.index(a) + 1]
    rows.append(plant_row("P16", "C4.3", "theta", "E", name, float(hr), float(a), honest[a]["theta"],
                          honest[nxt]["theta"], d, None, expected_count=count))
    return rows, reported, planted
