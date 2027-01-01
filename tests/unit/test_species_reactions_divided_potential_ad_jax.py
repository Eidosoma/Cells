"""D586/R1/R2/D587 divided_potential 1st/2nd-order 4-var Hessian and monotonicity JAX AD
tests split from test_species_reactions_against_references.py."""

import math
from collections import namedtuple
from decimal import Decimal, localcontext

import jax
import jax.numpy as jnp
import numpy as np

from cells.operators import species_reactions as sr


def test_divided_potential_4var_hessian_and_monotonicity_ad():
    """Merged vmapped 4-var Hessian JIT across DAZ/FTZ slopes, 4-mode curvatures,
    near-empty Sterbenz withdrawal, extreme/subnormal inputs, and D587 monotonicity."""
    t_min = math.ldexp(1.0, -1022)
    DpNet = namedtuple("DpNet", ("volume", "RT", "standard_pJ"))
    r_si_dec = Decimal("6.02214076e23") * Decimal("1.380649e-23")
    rt_dec = Decimal("1e-3") * r_si_dec * Decimal("310")
    dp_rt = float(rt_dec)
    dp_dn_edge = math.ldexp(dp_rt, 1022)

    def _dp_scalar(n_v, dn_v, vol_v, rt_v, std_v):
        return sr.divided_potential(
            jnp.array([[n_v]]),
            jnp.array([[dn_v]]),
            DpNet(jnp.array([vol_v]), rt_v, jnp.array([std_v])),
            xp=jnp,
            subnormal_safe=True,
        )[0, 0]

    def _dp_4v(x4, std_v):
        return _dp_scalar(x4[0], x4[1], x4[2], x4[3], std_v)

    # Single vmapped 4-var Hessian JIT covering D586 (10), R1 (4), R2-A/B (7), and D587 (10).
    dp_rows = [
        # D586 fixed-increment slopes, 4-mode curvatures, and near-empty Sterbenz withdrawal:
        ("large_control", 1.0, 5e307, 1.0, dp_rt, 10.0),
        ("last_normal_factor", 1.0, dp_dn_edge, 1.0, dp_rt, 10.0),
        ("next_increment", 1.0, math.nextafter(dp_dn_edge, math.inf), 1.0, dp_rt, 10.0),
        ("large_increment", 1.0, math.ldexp(1.5, 1023), 1.0, dp_rt, 10.0),
        ("overflowing_ratio", 0.5, math.ldexp(1.5, 1023), 1.0, dp_rt, 10.0),
        ("small_start", math.ldexp(1.0, -1000), math.ldexp(1.5, 1023), 1.0, dp_rt, 10.0),
        (
            "same_conc_1018",
            math.ldexp(1.0, 1018),
            math.ldexp(1.5, 1023),
            math.ldexp(1.0, 1022),
            dp_rt,
            0.0,
        ),
        ("near_empty", 1.5, -1.5 + math.ldexp(1.0, -52), 1.0, dp_rt, 0.0),
        ("boundary_neg_half", 1.5, -0.75, 1.0, dp_rt, 0.0),
        ("huge_ratio_finite_hnn", math.ldexp(1.0, -400), math.ldexp(1.0, 300), 1.0, dp_rt, 10.0),
        # R1 Blocker 2 symmetric mixed partials H[rt, n/dn/vol] on large dn/vol & rt==0:
        ("dn_1e290", 1.0, 1e290, 1.0, dp_rt, 10.0),
        ("vol_1e290", 1.0, 1.0, 1e290, dp_rt, 10.0),
        ("vol_4e307", 1.0, 1.0, 4e307, dp_rt, 10.0),
        ("rt_zero", 1.0, 0.5, 1.0, 0.0, 10.0),
        # R2-A / R2-B low_both, extreme/subnormal rt, vol=1e-300/rt=5e305, subnormal vol=2^-1050:
        ("low_both_2m1000", math.ldexp(1.0, -1000), math.ldexp(1.0, -1000), 2.0, dp_rt, 0.0),
        ("rt_5e305", 1.0, 0.5, 2.0, 5e305, 0.0),
        ("rt_2m1022", 1.0, 0.5, 2.0, t_min, 0.0),
        ("rt_2m1050_sub", 1.0, 0.5, 2.0, math.ldexp(1.0, -1050), 0.0),
        ("vol_1e_300_rt_5e305", 1.0, 0.5, 1e-300, 5e305, 0.0),
        ("m899_rt_5e305", math.ldexp(1.0, -899), math.ldexp(1.0, -899), 1.0, 5e305, 0.0),
        ("vol_2m1050_sub", 1.0, 0.5, math.ldexp(1.0, -1050), dp_rt, 0.0),
        # D595 Finding #5 secondary: rt==0 with tiny/subnormal n/vol & near-empty 2^-1014->2^-1050:
        ("rt_zero_n_2m700", math.ldexp(1.0, -700), 0.0, 1.0, 0.0, 0.0),
        ("rt_zero_vol_2m700", 1.0, 0.0, math.ldexp(1.0, -700), 0.0, 0.0),
        ("rt_zero_sub_nv", math.ldexp(1.0, -1050), 0.0, math.ldexp(1.0, -1050), 0.0, 0.0),
        (
            "near_empty_2m1014_sub",
            math.ldexp(1.0, -1014),
            -math.ldexp(1.0, -1014) + math.ldexp(1.0, -1050),
            1.0,
            math.ldexp(1.0, -1050),
            0.0,
        ),
    ]
    inc_dns = (
        -0.125000000001,
        -0.125,
        -0.010000000004,
        -0.01,
        -1e-6,
        0.0,
        1e-6,
        0.01,
        0.010000000004,
        0.125,
        0.125000000001,
    )
    inc_start = len(dp_rows)
    for k_inc, dnv in enumerate(inc_dns):
        dp_rows.append((f"inc_{k_inc}", 1.0, dnv, 1.0, dp_rt, 0.0))

    _dp_4v_batch = jax.jit(
        jax.vmap(
            lambda x4, sv: (
                _dp_4v(x4, sv),
                jax.jacfwd(_dp_4v, 0)(x4, sv),
                jax.jacrev(_dp_4v, 0)(x4, sv),
                jax.jacfwd(jax.jacfwd(_dp_4v, 0), 0)(x4, sv),
                jax.jacfwd(jax.jacrev(_dp_4v, 0), 0)(x4, sv),
                jax.jacrev(jax.jacfwd(_dp_4v, 0), 0)(x4, sv),
                jax.jacrev(jax.jacrev(_dp_4v, 0), 0)(x4, sv),
            )
        )
    )
    vals_b, g4f_b, g4r_b, h4_ff, h4_fr, h4_rf, h4_rr = [
        np.asarray(arr)
        for arr in _dp_4v_batch(
            jnp.array([[r[1], r[2], r[3], r[4]] for r in dp_rows], dtype=jnp.float64),
            jnp.array([r[5] for r in dp_rows], dtype=jnp.float64),
        )
    ]

    def _dec_f64(val_d):
        if val_d == 0:
            return 0.0
        try:
            return float(val_d)
        except OverflowError:
            return math.copysign(math.inf, val_d)

    def _check_dp_entry(got, expected, rtol, tag):
        assert math.isnan(got) == math.isnan(expected), (tag, got, expected)
        if math.isinf(expected) or math.isinf(got):
            assert got == expected, (tag, got, expected)
        elif expected == 0.0:
            assert got == 0.0, (tag, got, expected)
        elif abs(expected) < t_min:
            assert got == 0.0 or math.isclose(got, expected, rel_tol=rtol, abs_tol=0.0), (
                tag,
                got,
                expected,
            )
        else:
            assert math.isclose(got, expected, rel_tol=rtol, abs_tol=0.0), (tag, got, expected)

    with localcontext() as ctx:
        ctx.prec = 1200
        for idx, (label, nv, dnv, vv, rtv, sv) in enumerate(dp_rows):
            nd, dnd, vd, rtd, sd = map(Decimal.from_float, (nv, dnv, vv, rtv, sv))
            if dnd == 0:
                mean_ndn = nd.ln()
                sn_d = Decimal(1) / nd
                sdn_d = Decimal(1) / (Decimal(2) * nd)
                hnn_d = -Decimal(1) / (nd * nd)
                hndn_d = -Decimal(1) / (Decimal(2) * nd * nd)
                hdndn_d = -Decimal(1) / (Decimal(3) * nd * nd)
            else:
                n1 = nd + dnd
                lx = n1.ln() - nd.ln()
                mean_ndn = (n1 * n1.ln() - nd * nd.ln()) / dnd - Decimal(1)
                sn_d = lx / dnd
                sdn_d = (Decimal(1) - nd * lx / dnd) / dnd
                hnn_d = -Decimal(1) / (nd * n1)
                hndn_d = (dnd / n1 - lx) / (dnd * dnd)
                hdndn_d = (-Decimal(1) - nd / n1 + Decimal(2) * nd * lx / dnd) / (dnd * dnd)
            mean_d = mean_ndn - vd.ln()
            exp_val = _dec_f64(rtd * mean_d + sd)
            if math.isfinite(exp_val):
                assert math.isclose(float(vals_b[idx]), exp_val, rel_tol=1e-12, abs_tol=2e-12), (
                    label
                )
            else:
                assert float(vals_b[idx]) == exp_val, label
            g_ref = [
                _dec_f64(rtd * sn_d),
                _dec_f64(rtd * sdn_d),
                _dec_f64(-rtd / vd),
                _dec_f64(mean_d),
            ]
            for j in range(4):
                if j == 3:
                    assert math.isclose(
                        float(g4f_b[idx, j]), g_ref[j], rel_tol=1e-12, abs_tol=1e-12
                    ), (label, "jf", j)
                    assert math.isclose(
                        float(g4r_b[idx, j]), g_ref[j], rel_tol=1e-12, abs_tol=1e-12
                    ), (label, "jr", j)
                else:
                    _check_dp_entry(float(g4f_b[idx, j]), g_ref[j], 1e-13, (label, "jf", j))
                    _check_dp_entry(float(g4r_b[idx, j]), g_ref[j], 1e-13, (label, "jr", j))
            h_ref = [
                [_dec_f64(rtd * hnn_d), _dec_f64(rtd * hndn_d), 0.0, _dec_f64(sn_d)],
                [_dec_f64(rtd * hndn_d), _dec_f64(rtd * hdndn_d), 0.0, _dec_f64(sdn_d)],
                [0.0, 0.0, _dec_f64(rtd / (vd * vd)), _dec_f64(-Decimal(1) / vd)],
                [_dec_f64(sn_d), _dec_f64(sdn_d), _dec_f64(-Decimal(1) / vd), 0.0],
            ]
            for m_tag, h_arr in (("ff", h4_ff), ("fr", h4_fr), ("rf", h4_rf), ("rr", h4_rr)):
                for i_r in range(4):
                    for j_c in range(4):
                        _check_dp_entry(
                            float(h_arr[idx, i_r, j_c]),
                            h_ref[i_r][j_c],
                            1e-12,
                            (label, m_tag, i_r, j_c),
                        )

    # D587 strict monotonicity across adjacent dn increments (including +-1e-6, +-0.01, +-0.125):
    for k_inc in range(len(inc_dns) - 1):
        i0, i1 = inc_start + k_inc, inc_start + k_inc + 1
        assert float(g4f_b[i0, 1]) > float(g4f_b[i1, 1]) > 0.0
        assert float(g4r_b[i0, 1]) > float(g4r_b[i1, 1]) > 0.0
        for h_arr in (h4_ff, h4_fr, h4_rf, h4_rr):
            assert float(h_arr[i0, 1, 1]) < float(h_arr[i1, 1, 1]) < 0.0

    # NumPy parity on near-empty Sterbenz withdrawal & subnormal vol=2^-1050:
    ne_np = float(
        sr.divided_potential(
            np.array([[1.5]]),
            np.array([[-1.5 + math.ldexp(1.0, -52)]]),
            DpNet(np.array([1.0]), dp_rt, np.array([0.0])),
            xp=np,
            subnormal_safe=True,
        )[0, 0]
    )
    assert math.isclose(ne_np, float(vals_b[7]), rel_tol=0.0, abs_tol=2e-12)
    subvol_np = float(
        sr.divided_potential(
            np.array([[1.0]]),
            np.array([[0.5]]),
            DpNet(np.array([math.ldexp(1.0, -1050)]), dp_rt, np.array([0.0])),
            xp=np,
            subnormal_safe=True,
        )[0, 0]
    )
    assert math.isclose(subvol_np, float(vals_b[20]), rel_tol=1e-13, abs_tol=2e-12)
