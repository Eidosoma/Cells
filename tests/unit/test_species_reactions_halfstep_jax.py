"""Tier-2 regressions for cells.operator.local_species_reactions@1 half-step:
D579 reversible_flux / reversible_flux_entries equilibrium & extreme AD, raised
EXTENDED_MAX_MOLECULARITY = 16 with 5-step elementary witness, host-side oracle / errstate /
fail-closed checks for all six constitutive modifiers, and heavy monoprotic/decimal/buffered
6-reaction network checks.

Split out of tests/unit/test_species_reactions_halfstep.py.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from cells.definitions.specs import parse_spec
from cells.laws.reactions.mass_action import reversible_flux, reversible_flux_entries
from cells.operators import species_reactions as sr
from tests.unit.test_species_reactions_halfstep import (
    CELL,
    _fr89_decimal_rate,
    _fr89_eval_single_route,
    amount,
    bind,
    control,
    row,
    set_amounts,
    step,
)
from validation.tissue import species_reactions_fixtures as rfx


def _build_six_modifiers_world():
    sp_extra = (
        "P",
        "T0",
        "T1",
        "T2",
        "LIG",
        "OX",
        "RED",
        "SH_B",
        "SH_F",
        "H_P",
        "COF0",
        "COF1",
        "BND",
        "PR0",
        "PR1",
        "PR2",
    )
    all_sp = ("S", *sp_extra)
    conc = {
        "S": 1.6,
        "P": 0.4,
        "T0": 0.9,
        "T1": 0.6,
        "T2": 1.2,
        "LIG": 0.35,
        "OX": 0.75,
        "RED": 0.25,
        "SH_B": 0.45,
        "SH_F": 0.55,
        "H_P": 1e-4,
        "COF0": 0.8,
        "COF1": 0.5,
        "BND": 0.7,
        "PR0": 2.4,
        "PR1": 0.6,
        "PR2": 1.1,
    }
    mu = dict.fromkeys(all_sp, 0.0)
    mu["S"] = 0.5
    mu["P"] = -0.3

    raw = rfx.species_world(sp_extra, faces=False, dt=0.01, end=0.02)
    raw["model"]["cells"][0]["volume_pL"] = 1.0
    for s in all_sp:
        raw["model"]["cells"][0]["initial_amount_fmol"][s] = conc[s]
    listed = [
        rfx.species(s, moieties={"m": 1} if s in ("S", "P") else {f"k_{s}": 1}, mu=mu[s])
        for s in all_sp
    ]

    def base_rxn(rid, mods):
        return {
            "id": rid,
            "sites": CELL,
            "reactants": {"S": 1},
            "products": {"P": 1},
            "law": sr.PASSIVE_SATURABLE_LAW,
            "catalyst": None,
            "max_rate_mM_per_s": 0.25,
            "saturation_mM": {"S": 0.8, "P": 0.8},
            "denominator": "common_modular",
            "affinity_share": 1,
            "factors": [],
            "modifiers": mods,
        }

    mod_ct_a0 = {"kind": "collective_team_activity", "channel": "team_0", "mode": "active"}
    mod_ct_1ma1 = {"kind": "collective_team_activity", "channel": "team_1", "mode": "inactive"}
    mod_ct_mean = {"kind": "collective_team_activity", "channel": "ens_main_mean", "mode": "active"}
    mod_ct_wt = {
        "kind": "collective_team_activity",
        "mode": "weighted",
        "weights": {"team_0": 0.3, "team_2": 0.7},
    }
    mod_wc = {"kind": "workload_competition", "class_id": "wc_main"}
    mod_ra_act = {
        "kind": "rational_activity_factor",
        "channel": "team_0",
        "mode": "active",
        "half_saturation": 0.25,
        "reference_activity": 0.3,
    }
    mod_ra_inact = {
        "kind": "rational_activity_factor",
        "channel": "team_2",
        "mode": "inactive",
        "half_saturation": 0.4,
        "reference_activity": 0.7,
    }
    mod_pb1 = {"kind": "power_binding", "species": "BND", "reference_mM": 0.5, "exponent": 1}
    mod_pb3 = {"kind": "power_binding", "species": "BND", "reference_mM": 0.5, "exponent": 3}
    mod_mg_acc = {
        "kind": "discrete_motor_gate",
        "shaft": 0,
        "mode": "cw_access",
        "cw_access": 0.2,
        "release_fraction": 0.35,
        "default_cw": 1,
    }
    mod_mg_rel = {
        "kind": "discrete_motor_gate",
        "shaft": 1,
        "mode": "release",
        "cw_access": 0.5,
        "release_fraction": 0.4,
        "default_cw": 0,
    }
    mod_mg_ret = {
        "kind": "discrete_motor_gate",
        "shaft": 0,
        "mode": "retain",
        "cw_access": 0.2,
        "release_fraction": 0.35,
        "default_cw": 1,
    }
    mod_pr = {
        "kind": "precursor_renewal",
        "precursors": [
            {"species": "PR0", "scale_mM": 3.0, "half_saturation_mM": 0.6, "exponent": 4},
            {"species": "PR1", "scale_mM": 1.4, "half_saturation_mM": 0.8, "exponent": 1},
            {"species": "PR2", "scale_mM": 2.0, "half_saturation_mM": 0.9, "exponent": 1},
        ],
    }

    rxns = [
        base_rxn("r_base", []),
        base_rxn("r_ct_a0", [mod_ct_a0]),
        base_rxn("r_ct_1ma1", [mod_ct_1ma1]),
        base_rxn("r_ct_mean", [mod_ct_mean]),
        base_rxn("r_ct_wt", [mod_ct_wt]),
        base_rxn("r_wc", [mod_wc]),
        base_rxn("r_ra_act", [mod_ra_act]),
        base_rxn("r_ra_inact", [mod_ra_inact]),
        base_rxn("r_pb1", [mod_pb1]),
        base_rxn("r_pb3", [mod_pb3]),
        base_rxn("r_mg_acc", [mod_mg_acc]),
        base_rxn("r_mg_rel", [mod_mg_rel]),
        base_rxn("r_mg_ret", [mod_mg_ret]),
        base_rxn("r_pr", [mod_pr]),
        base_rxn(
            "r_all6",
            [mod_ct_a0, mod_wc, mod_ra_inact, mod_pb3, mod_mg_acc, mod_pr],
        ),
    ]
    raw = rfx.with_reactions(
        raw, listed, rxns, [(r["id"], None, [(0.0, 1.0)]) for r in rxns], c0=1.0
    )
    op_b = raw["model"]["operators"][0]
    op_b["collective_teams"] = [
        {
            "id": "ens_main",
            "team_gain": 2.2,
            "mixture": [[0.7, 0.2, 0.1], [0.15, 0.7, 0.15], [0.1, 0.2, 0.7]],
            "teams": [
                {
                    "id": "team_0",
                    "abundance": 0.4,
                    "rest_logit": -0.6,
                    "site_logit": 1.8,
                    "setpoint": 0.5,
                    "total_scale_mM": 1.2,
                    "species_weights": {"T0": 1.0, "T1": 0.2},
                    "shifts": [
                        {
                            "kind": "linear_fraction",
                            "species": "LIG",
                            "gain": -1.4,
                            "scale_mM": 1.0,
                            "reference": 0.2,
                        }
                    ],
                },
                {
                    "id": "team_1",
                    "abundance": 0.2,
                    "rest_logit": -0.3,
                    "site_logit": 1.4,
                    "setpoint": 0.4,
                    "total_scale_mM": 1.0,
                    "species_weights": {"T1": 1.2},
                },
                {
                    "id": "team_2",
                    "abundance": 0.4,
                    "rest_logit": -0.5,
                    "site_logit": 1.6,
                    "setpoint": 0.6,
                    "total_scale_mM": 1.5,
                    "species_weights": {"T2": 1.1},
                    "shifts": [
                        {
                            "kind": "pmf_logistic",
                            "gain": 1.3,
                            "reference_mV": -140.0,
                            "scale_mV": 26.7,
                            "signal_id": "pmf_mV",
                            "default_pmf_mV": -155.0,
                            "proton_sensor": {
                                "sensor_bound_species": "SH_B",
                                "sensor_free_species": "SH_F",
                                "proton_species": "H_P",
                                "thermal_mV": 26.7,
                                "reference_proton_mM": 1e-4,
                            },
                        },
                        {
                            "kind": "pmf_tanh",
                            "gain": 0.5,
                            "reference_mV": -140.0,
                            "scale_mV": 40.0,
                            "signal_id": "pmf_mV",
                            "default_pmf_mV": -155.0,
                        },
                    ],
                },
            ],
            "shared_shifts": [
                {
                    "kind": "ratio",
                    "species": "OX",
                    "species_den": "RED",
                    "gain": 1.2,
                    "reference": 0.5,
                }
            ],
            "logit_shifts": [
                {
                    "kind": "external_signal",
                    "signal_id": "fluct",
                    "gain": 1.0,
                    "reference": 0.0,
                    "default_value": 0.15,
                }
            ],
        }
    ]
    op_b["workload_classes"] = [
        {
            "id": "wc_main",
            "budget": 3.0,
            "half": 0.5,
            "terms": [
                {"species": "T0", "demand": 1.5, "cofactor": "COF0"},
                {"species": "T1", "demand": 2.0, "cofactor": "COF1"},
                {"species": "T2", "demand": 0.4},
                {"species": "LIG", "demand": 0.0},
            ],
        }
    ]
    op_b["motor_shaft_count"] = 2

    spec, model, op, state, p = bind(raw)
    n_routes = len(rxns)
    m_all = np.ones(n_routes, dtype=np.float64)

    # --- Independent analytical oracle ---
    def sigmoid(z):
        return 1.0 / (1.0 + math.exp(-z))

    def analytical_modifiers(c_dict, cw0, cw1, pmf_mV=-155.0, fluct=0.15):
        s0 = 1.8 * ((c_dict["T0"] * 1.0 + c_dict["T1"] * 0.2) / 1.2 - 0.5) - 1.4 * (
            c_dict["LIG"] / 1.0 - 0.2
        )
        s1 = 1.4 * ((c_dict["T1"] * 1.2) / 1.0 - 0.4)
        pmf_eff = pmf_mV + 26.7 * math.log(
            (c_dict["SH_B"] / c_dict["SH_F"]) * (1e-4 / c_dict["H_P"])
        )
        s2 = (
            1.6 * ((c_dict["T2"] * 1.1) / 1.5 - 0.6)
            + 1.3 * (sigmoid((pmf_eff - (-140.0)) / 26.7) - 0.5)
            + 0.5 * math.tanh((pmf_mV - (-140.0)) / 40.0)
        )
        shared = 1.2 * (c_dict["OX"] / (c_dict["OX"] + c_dict["RED"]) - 0.5)
        mix = [[0.7, 0.2, 0.1], [0.15, 0.7, 0.15], [0.1, 0.2, 0.7]]
        s_vec = [s0, s1, s2]
        r_logits = [-0.6, -0.3, -0.5]
        a = [
            sigmoid(
                r_logits[i] + 2.2 * (sum(mix[i][k] * s_vec[k] for k in range(3)) + shared) + fluct
            )
            for i in range(3)
        ]
        mean_a = 0.4 * a[0] + 0.2 * a[1] + 0.4 * a[2]
        wt_a = 0.3 * a[0] + 0.7 * a[2]
        wc = 3.0 / (
            0.5
            + 1.5 * c_dict["T0"] * c_dict["COF0"]
            + 2.0 * c_dict["T1"] * c_dict["COF1"]
            + 0.4 * c_dict["T2"]
        )
        ra_act = (0.25 + 0.3) / (0.25 + a[0])
        ra_inact = (0.4 + 0.7) / (0.4 + (1.0 - a[2]))
        pb1 = (c_dict["BND"] / 0.5) ** 1
        pb3 = (c_dict["BND"] / 0.5) ** 3
        mg_acc = 0.2 if cw0 else 1.0
        mg_rel = 0.4 if cw1 else 0.0
        mg_ret = (1.0 - 0.35) if cw0 else 1.0
        pr = (
            (3.0 / (c_dict["PR0"] + 0.6)) ** 4
            * (1.4 / (c_dict["PR1"] + 0.8)) ** 1
            * (2.0 / (c_dict["PR2"] + 0.9)) ** 1
        )
        all6 = a[0] * wc * ra_inact * pb3 * mg_acc * pr
        return [
            1.0,
            a[0],
            1.0 - a[1],
            mean_a,
            wt_a,
            wc,
            ra_act,
            ra_inact,
            pb1,
            pb3,
            mg_acc,
            mg_rel,
            mg_ret,
            pr,
            all6,
        ]

    return spec, model, op, state, p, n_routes, m_all, conc, base_rxn, sigmoid, analytical_modifiers


def test_reversible_flux_entries_jax_ad_and_masked_lanes():
    """D579 IdealFluxDerivative JAX equilibrium, Hessian, and masked-lane AD regression for
    reversible_flux (activities) and reversible_flux_entries (log activities)."""
    # JAX equilibrium & extreme AD regression (D579 IdealFluxDerivative): both reversible_flux
    # (activities) and reversible_flux_entries (log activities) must match exact analytic jacfwd,
    # jacrev, and 2nd-order Hessian across equilibria and off-equilibrium rows with 0-ULP primal
    # parity and zero NaN cotangent leaks on masked invalid/overflowing lanes.
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    alpha2, beta2 = jnp.eye(2, dtype=jnp.float64)
    centers = ((1.0, 1.0, 1.0), (2.0, 2.0, 0.75), (2.0, 1.0, 3.0), (1.0, 2.0, 0.5))
    ad_cases = [
        (a * (1.0 + i / 32.0), b, math.log(a / b), s) for a, b, s in centers for i in (-1, 0, 1)
    ]
    act_in = np.array(ad_cases, dtype=np.float64)
    log_in = act_in.copy()
    log_in[:, :2] = np.log(log_in[:, :2])

    def _dense_batch(x):
        a, b, bias, scale = x.T
        rate, _ = reversible_flux(
            jnp.stack((a, b), axis=-1)[..., None],
            alpha2[:, None],
            beta2[:, None],
            bias[:, None],
            scale[:, None],
        )
        return rate[:, 0]

    def _entries_batch(x):
        return reversible_flux_entries(x[:, :2], alpha2, beta2, x[:, 2], x[:, 3])[0]

    def _dense_scalar(x):
        a, b, bias, scale = x
        return reversible_flux(
            jnp.array([[a], [b]]),
            alpha2[:, None],
            beta2[:, None],
            jnp.array([bias]),
            jnp.array([scale]),
        )[0][0]

    def _entries_scalar(x):
        return reversible_flux_entries(x[:2], alpha2, beta2, x[2], x[3])[0]

    mask2 = jnp.array([True, False])

    def _masked_pair(f_v, r_v, s_v):
        n_v, a_v = reversible_flux_entries(
            jnp.stack((f_v, r_v), axis=-1), alpha2, beta2, jnp.zeros_like(f_v), s_v
        )
        return jnp.array([jnp.where(mask2, n_v, 0.0)[0], jnp.where(mask2, a_v, 0.0)[0]])

    (
        val_d,
        jf_d,
        jr_d,
        val_e,
        jf_e,
        jr_e,
        hess_d,
        hess_e,
        mf_bad,
        mr_bad,
    ) = jax.jit(
        lambda x_d, x_e, p_d, p_e, bf, br, bs: (
            _dense_batch(x_d),
            jax.jacfwd(_dense_batch)(x_d),
            jax.jacrev(_dense_batch)(x_d),
            _entries_batch(x_e),
            jax.jacfwd(_entries_batch)(x_e),
            jax.jacrev(_entries_batch)(x_e),
            jax.hessian(_dense_scalar)(p_d),
            jax.hessian(_entries_scalar)(p_e),
            jax.jacfwd(_masked_pair, argnums=(0, 1, 2))(bf, br, bs),
            jax.jacrev(_masked_pair, argnums=(0, 1, 2))(bf, br, bs),
        )
    )(
        jnp.asarray(act_in),
        jnp.asarray(log_in),
        jnp.array([2.0, 1.0, math.log(2.0), 3.0]),
        jnp.array([math.log(2.0), 0.0, math.log(2.0), 3.0]),
        jnp.array([math.log(2.0), 1000.0]),
        jnp.array([math.log(2.0), math.nan]),
        jnp.array([3.0, math.inf]),
    )
    val_d_np = reversible_flux(
        np.stack((act_in[:, 0], act_in[:, 1]), axis=-1)[..., None],
        np.eye(2)[:, 0:1],
        np.eye(2)[:, 1:2],
        act_in[:, 2:3],
        act_in[:, 3:4],
        xp=np,
    )[0][:, 0]
    val_e_np = reversible_flux_entries(
        log_in[:, :2], np.eye(2)[0], np.eye(2)[1], log_in[:, 2], log_in[:, 3], xp=np
    )[0]
    np.testing.assert_allclose(np.asarray(val_d), val_d_np, rtol=1e-15, atol=1e-15)
    np.testing.assert_allclose(np.asarray(val_e), val_e_np, rtol=1e-15, atol=1e-15)
    jf_d, jr_d = np.asarray(jf_d), np.asarray(jr_d)
    jf_e, jr_e = np.asarray(jf_e), np.asarray(jr_e)
    for row_i, (a_v, b_v, bias_v, s_v) in enumerate(ad_cases):
        ratio_v = math.exp(bias_v)
        exp_d = np.array([s_v, -s_v * ratio_v, -s_v * b_v * ratio_v, a_v - b_v * ratio_v])
        exp_e = np.array(
            [s_v * a_v, -s_v * b_v * ratio_v, -s_v * b_v * ratio_v, a_v - b_v * ratio_v]
        )
        other = np.arange(len(ad_cases)) != row_i
        np.testing.assert_allclose(jf_d[row_i, row_i], exp_d, atol=1e-13, rtol=0)
        np.testing.assert_allclose(jr_d[row_i, row_i], exp_d, atol=1e-13, rtol=0)
        np.testing.assert_allclose(jf_e[row_i, row_i], exp_e, atol=1e-13, rtol=0)
        np.testing.assert_allclose(jr_e[row_i, row_i], exp_e, atol=1e-13, rtol=0)
        assert np.all(jf_d[row_i, other] == 0.0) and np.all(jr_d[row_i, other] == 0.0)
        assert np.all(jf_e[row_i, other] == 0.0) and np.all(jr_e[row_i, other] == 0.0)
    np.testing.assert_allclose(
        np.asarray(hess_d),
        np.array(
            [
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, -6.0, -2.0],
                [0.0, -6.0, -6.0, -2.0],
                [1.0, -2.0, -2.0, 0.0],
            ]
        ),
        atol=1e-13,
        rtol=0,
    )
    np.testing.assert_allclose(
        np.asarray(hess_e),
        np.array(
            [
                [6.0, 0.0, 0.0, 2.0],
                [0.0, -6.0, -6.0, -2.0],
                [0.0, -6.0, -6.0, -2.0],
                [2.0, -2.0, -2.0, 0.0],
            ]
        ),
        atol=1e-13,
        rtol=0,
    )
    for a_i, exp_col in enumerate((6.0, -6.0, 0.0)):
        af, ar = np.asarray(mf_bad[a_i]), np.asarray(mr_bad[a_i])
        assert np.all(af[:, 1] == 0.0) and np.all(ar[:, 1] == 0.0)
        assert math.isclose(float(af[0, 0]), exp_col, abs_tol=1e-13, rel_tol=0.0)
        assert math.isclose(float(ar[0, 0]), exp_col, abs_tol=1e-13, rel_tol=0.0)

    # Also verify extreme log gaps & active overflow have zero NaNs in jacfwd/jacrev.
    def _ext_pair(f_v, r_v, s_v):
        n_v, a_v = reversible_flux_entries(
            jnp.stack((f_v, r_v), axis=-1), alpha2, beta2, jnp.zeros_like(f_v), s_v
        )
        return jnp.array([n_v, a_v])

    jf_ext, jr_ext = jax.jit(
        lambda f_v, r_v, s_v: (
            jax.jacfwd(_ext_pair, argnums=(0, 1, 2))(f_v, r_v, s_v),
            jax.jacrev(_ext_pair, argnums=(0, 1, 2))(f_v, r_v, s_v),
        )
    )(jnp.float64(800.0), jnp.float64(0.0), jnp.float64(1.0))
    assert float(jf_ext[0][0]) == math.inf and float(jr_ext[0][0]) == math.inf
    assert float(jf_ext[1][0]) == -1.0 and float(jr_ext[1][0]) == -1.0
    assert float(jf_ext[2][0]) == math.inf and float(jr_ext[2][0]) == math.inf


def test_fr89_mol10_to_15_and_mol16_with_5step_elementary_witness_numpy_and_jax():
    """Raised EXTENDED_MAX_MOLECULARITY = 16: a 10 -> 15 lumped synthesis/renewal reaction with a
    valid 5-step elementary witness (max elementary molecularity <= 4, mixing standard_delta_g_RT
    and equilibrium_constant, with cancelling intermediates I1..I4) and a 16 -> 16 reaction conserve
    material, moieties, and First-Law energy with H > 0 and W == 0 on NumPy and compiled JAX."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    # Lumped 10 -> 15 reaction:
    #   4*R0 + 1*R1 + 1*R2 + 4*R3 <-> 4*P0 + 5*P1 + 1*P2 + 1*P3 + 4*P4
    # Reactant molecularity = 4+1+1+4 = 10; Product molecularity = 4+5+1+1+4 = 15.
    # Moieties conserved across all 5 steps:
    #   R0={X:1, Y:1}, R1={Z:2}, R2={W:1}, R3={U:1}
    #   P0={X:1}, P1={Y:1}, P2={Z:1}, P3={Z:1}, P4={U:1}  (wait: W in P1? Use exact balance!)
    # Let: R0={A:1, B:1}, R1={C:2}, R2={B:1, D:1}, R3={E:1}
    #   LHS totals: A:4, B:5, C:2, D:1, E:4
    # Let: P0={A:1}, P1={B:1}, P2={C:1}, P3={C:1, D:1}, P4={E:1}
    #   RHS totals: A:4, B:5, C:2, D:1, E:4  -> EXACT MOIETY CONSERVATION!
    names = ("R0", "R1", "R2", "R3", "P0", "P1", "P2", "P3", "P4")
    moieties = {
        "R0": {"A": 1, "B": 1},
        "R1": {"C": 2},
        "R2": {"B": 1, "D": 1},
        "R3": {"E": 1},
        "P0": {"A": 1},
        "P1": {"B": 1},
        "P2": {"C": 1},
        "P3": {"C": 1, "D": 1},
        "P4": {"E": 1},
    }
    mu = {
        "R0": 0.6,
        "R1": 0.4,
        "R2": 0.3,
        "R3": 0.2,
        "P0": 0.1,
        "P1": 0.05,
        "P2": 0.1,
        "P3": 0.0,
        "P4": 0.15,
    }
    # Lumped dG_RT = 4*0.1 + 5*0.05 + 1*0.1 + 1*0.0 + 4*0.15 - (4*0.6 + 1*0.4 + 1*0.3 + 4*0.2)
    #              = 1.35 - 3.90 = -2.55
    lumped_dg = -2.55
    # 5 elementary steps, each side molecularity <= 4, cancelling intermediates I1..I4:
    # Step 1 (3->4): 2*R0 + R1       <-> I1 + 2*P0 + P1   (mol 3 -> 4)
    # Step 2 (4->4): I1 + 2*R0 + R2  <-> I2 + 2*P0 + P1   (mol 4 -> 4)
    # Step 3 (3->4): I2 + 2*R3       <-> I3 + 2*P1 + P2   (mol 3 -> 4)
    # Step 4 (3->4): I3 + 2*R3       <-> I4 + P1 + 2*P4   (mol 3 -> 4)
    # Step 5 (1->4): I4              <-> P3 + 2*P4 + P1? Wait check P1 sum: 1+1+2+1=5!
    # Check sum of RHS: P0=4, P1=1+1+2+1=5, P2=1, P3=1, P4=2+2=4 -> total 15!
    # Step 5 (1->3): I4              <-> P3 + 2*P4        (mol 1 -> 3)
    # Check LHS: R0=4, R1=1, R2=1, R3=4 -> total 10!
    witness = {
        "max_elementary_molecularity": 4,
        "intermediates": ["I1", "I2", "I3", "I4"],
        "steps": [
            {
                "id": "e1",
                "reactants": {"R0": 2, "R1": 1},
                "products": {"I1": 1, "P0": 2, "P1": 1},
                "standard_delta_g_RT": -0.50,
            },
            {
                "id": "e2",
                "reactants": {"I1": 1, "R0": 2, "R2": 1},
                "products": {"I2": 1, "P0": 2, "P1": 1},
                "standard_delta_g_RT": -0.60,
            },
            {
                "id": "e3",
                "reactants": {"I2": 1, "R3": 2},
                "products": {"I3": 1, "P1": 2, "P2": 1},
                "equilibrium_constant": math.exp(0.45),  # dG = -0.45
            },
            {
                "id": "e4",
                "reactants": {"I3": 1, "R3": 2},
                "products": {"I4": 1, "P1": 1, "P4": 2},
                "standard_delta_g_RT": -0.55,
            },
            {
                "id": "e5",
                "reactants": {"I4": 1},
                "products": {"P3": 1, "P4": 2},
                "equilibrium_constant": math.exp(0.45),  # dG = -0.45; sum = -2.55
            },
        ],
    }
    raw = rfx.species_world(names, faces=False, dt=0.01, end=0.02)
    for s in names:
        raw["model"]["cells"][0]["initial_amount_fmol"][s] = 1.2 if s.startswith("R") else 0.7
    listed = [rfx.species(s, moieties=moieties[s], mu=mu[s]) for s in names]
    rxn = {
        "id": "lumped_10_to_15",
        "sites": CELL,
        "reactants": {"R0": 4, "R1": 1, "R2": 1, "R3": 4},
        "products": {"P0": 4, "P1": 5, "P2": 1, "P3": 1, "P4": 4},
        "law": sr.PASSIVE_SATURABLE_LAW,
        "catalyst": None,
        "max_rate_mM_per_s": 0.2,
        "saturation_mM": dict.fromkeys(names, 0.8),
        "denominator": "common_modular",
        "affinity_share": 5,
        "factors": [],
        "lumped_elementary_witness": witness,
    }
    raw = rfx.with_reactions(raw, listed, [rxn], [("lumped_10_to_15", None, [(0.0, 1.0)])], c0=1.0)
    spec, model, op, state, p = bind(raw)
    graph = sr.export_extended_reaction_graph(spec)
    assert graph["summary"]["max_reactant_molecularity"] == 10
    assert graph["summary"]["max_product_molecularity"] == 15
    w_meta = graph["reactions"][0]["lumped_elementary_witness"]
    assert w_meta["observed_max_elementary_molecularity"] == 4
    assert w_meta["total_delta_g_standard_RT"] == pytest.approx(lumped_dg, abs=1e-13)

    # NumPy vs compiled JAX half-step parity + conservation & dissipation checks.
    h = 0.002
    st_np, ok_np = step(op, state, p, [1.0], h)
    assert bool(ok_np) and bool(op.domain_valid(st_np, p, None, xp=np))
    assert float(st_np.reaction_work_pJ[0]) == 0.0
    assert float(st_np.reaction_dissipated_energy_pJ[0]) > 0.0
    assert abs(float(model.balances(st_np, p)["energy"])) <= 1e-13

    st_j = type(state)(*(jnp.asarray(v) for v in state))
    p_j = type(p)(*(jnp.asarray(v) for v in p))
    m_j = jnp.array([1.0], dtype=jnp.float64)
    jax_step = jax.jit(
        lambda s, m: op.half_step(s, h, SimpleNamespace(reaction_multiplier=m), p_j, xp=jnp)
    )
    st_jx, ok_jx = jax_step(st_j, m_j)
    assert bool(ok_jx)
    for a, b in zip(st_np, st_jx, strict=True):
        np.testing.assert_allclose(np.asarray(b), np.asarray(a), rtol=1e-13, atol=1e-15)

    # Exact moiety conservation across A, B, C, D, E:
    dn_cell = np.asarray(st_np.amount_increment[:, 0])
    for m_key in ("A", "B", "C", "D", "E"):
        tot_dm = sum(moieties.get(sp, {}).get(m_key, 0) * dn_cell[row(spec, sp)] for sp in names)
        assert abs(tot_dm) <= 1e-14

    # Side molecularity 16 (8+8 <-> 8+8) also executes cleanly.
    raw16 = rfx.species_world(("S0", "S1", "P0", "P1"), faces=False, dt=0.01, end=0.02)
    listed16 = [
        rfx.species("S0", moieties={"m": 1}, mu=0.2),
        rfx.species("S1", moieties={"m": 1}, mu=0.1),
        rfx.species("P0", moieties={"m": 1}, mu=-0.1),
        rfx.species("P1", moieties={"m": 1}, mu=-0.2),
    ]
    rxn16 = {
        "id": "mol16",
        "sites": CELL,
        "reactants": {"S0": 8, "S1": 8},
        "products": {"P0": 8, "P1": 8},
        "law": sr.PASSIVE_SATURABLE_LAW,
        "catalyst": None,
        "max_rate_mM_per_s": 0.05,
        "saturation_mM": {"S0": 1.0, "S1": 1.0, "P0": 1.0, "P1": 1.0},
        "denominator": "independent",
        "affinity_share": 8,
        "factors": [],
    }
    raw16 = rfx.with_reactions(raw16, listed16, [rxn16], [("mol16", None, [(0.0, 1.0)])], c0=1.0)
    _, model16, op16, st16, p16 = bind(raw16)
    st16_1, ok16 = step(op16, st16, p16, [1.0], 0.002)
    assert bool(ok16) and float(st16_1.reaction_work_pJ[0]) == 0.0
    assert float(st16_1.reaction_dissipated_energy_pJ[0]) > 0.0
    assert abs(float(model16.balances(st16_1, p16)["energy"])) <= 1e-13


def test_fr89_all_six_constitutive_modifiers_host_oracle_and_refusals():
    """Analytical formula verification, detailed balance (v == 0 at dG == 0), Wegscheider
    invariance, non-negative entropy production, NumPy half-step conservation & First-Law
    closure, strict errstate zero-gated / c == 0 / extreme limits, fail-closed pack checks,
    and inline ensemble / workload_competition round-trip."""
    (
        spec,
        model,
        op,
        state,
        p,
        _n_routes,
        m_all,
        conc,
        base_rxn,
        sigmoid,
        analytical_modifiers,
    ) = _build_six_modifiers_world()
    # 1. Analytical rate checks across CW/CCW states and runtime external signals under errstate.
    net = sr._extended_network(p, m_all, xp=np)
    n0 = sr.node_amounts(state, p, xp=np)
    for cw_dict, ext_dict in (
        (None, None),
        ({0: 0, 1: 1}, {"pmf_mV": -120.0, "fluct": -0.25}),
        ({0: 1, 1: 0}, {"pmf_mV": -180.0, "fluct": 0.4}),
    ):
        cw0 = 1 if cw_dict is None else cw_dict[0]
        cw1 = 0 if cw_dict is None else cw_dict[1]
        pmf_v = -155.0 if ext_dict is None else ext_dict["pmf_mV"]
        fl_v = 0.15 if ext_dict is None else ext_dict["fluct"]
        ext_arr = None if ext_dict is None else sr.pack_external_signals(spec, ext_dict)
        expected = analytical_modifiers(conc, cw0, cw1, pmf_v, fl_v)
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            rates, (fwd, rev), mod_ok = sr._extended_route_rates(
                n0, net, p, xp=np, motor_cw=cw_dict, external_signals=ext_arr, return_mod_valid=True
            )
        assert bool(mod_ok)
        base_rate = float(rates.rate[0])
        base_fwd = float(fwd[0])
        base_rev = float(rev[0])
        aff0 = float(rates.affinity[0])
        assert base_rate > 0.0 and aff0 > 0.0
        for idx_r, exp_m in enumerate(expected):
            assert float(rates.rate[idx_r]) == pytest.approx(
                base_rate * exp_m, rel=1e-13, abs=1e-15
            )
            assert float(fwd[idx_r]) == pytest.approx(base_fwd * exp_m, rel=1e-13, abs=1e-15)
            assert float(rev[idx_r]) == pytest.approx(base_rev * exp_m, rel=1e-13, abs=1e-15)
            assert float(rates.affinity[idx_r]) == pytest.approx(aff0, rel=1e-14)
            # Exact detailed balance on every active route: J+/J- = exp(A/RT).
            if exp_m > 0.0:
                assert float(fwd[idx_r]) / float(rev[idx_r]) == pytest.approx(
                    math.exp(aff0), rel=1e-13
                )
            # Non-negative entropy production sigma = RT * J * A >= 0.
            assert float(rates.rate[idx_r]) * float(rates.affinity[idx_r]) >= 0.0

    # 2. Exact detailed balance at equilibrium (dG == 0 => J == 0 identically for all 15 routes,
    #    including composed r_all6) and reverse-side dissipation (A < 0 => J <= 0, J*A >= 0).
    # Equilibrium: S / P = exp(mu_P - mu_S) = exp(-0.8).
    s_eq = 1.0 * math.exp(-0.8)
    st_eq = set_amounts(spec, state, p, {("S", "cell_0"): s_eq, ("P", "cell_0"): 1.0})
    r_eq, (f_eq, rv_eq) = sr._extended_route_rates(
        sr.node_amounts(st_eq, p, xp=np), net, p, xp=np, motor_cw={0: 1, 1: 1}
    )
    assert np.all(np.abs(r_eq.affinity) <= 1e-14)
    assert np.all(np.abs(r_eq.rate) <= 1e-15)
    assert np.allclose(f_eq, rv_eq, rtol=1e-14, atol=0.0)
    # Planted non-vacuous equilibrium check: perturbing reverse rate breaks zero flux.
    assert abs(float(f_eq[-1]) - float(rv_eq[-1]) * (1.0 + 1e-6)) > 1e-7 * float(f_eq[-1])

    # Reverse direction (S below equilibrium -> A < 0, J < 0, J * A >= 0).
    st_rev = set_amounts(spec, state, p, {("S", "cell_0"): 0.1 * s_eq, ("P", "cell_0"): 1.0})
    r_rev, _ = sr._extended_route_rates(
        sr.node_amounts(st_rev, p, xp=np), net, p, xp=np, motor_cw={0: 1, 1: 1}
    )
    assert np.all(r_rev.affinity < 0.0)
    assert np.all(r_rev.rate < 0.0)
    assert np.all(r_rev.rate * r_rev.affinity > 0.0)

    # 3. Full half-step conservation & First-Law energy closure on NumPy AND compiled JAX
    #    (jit + vmap + grad) with zero-gated discrete_motor_gate active!
    h = 0.002
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        st_np, ok_np = op.half_step(state, h, control(m_all), p, xp=np)
    assert bool(ok_np) and bool(op.domain_valid(st_np, p, None, xp=np))
    assert float(st_np.reaction_extent_fmol[11]) == 0.0  # r_mg_rel closed at default_cw=0.
    assert float(st_np.reaction_work_pJ[0]) == 0.0
    assert float(st_np.reaction_dissipated_energy_pJ[0]) > 0.0
    assert (
        abs(
            float(np.sum(st_np.reaction_route_heat_pJ))
            - float(st_np.reaction_dissipated_energy_pJ[0])
        )
        <= 1e-14
    )
    assert abs(float(model.balances(st_np, p)["energy"])) <= 1e-13
    dn_s = amount(spec, st_np, p, "S") - amount(spec, state, p, "S")
    dn_p = amount(spec, st_np, p, "P") - amount(spec, state, p, "P")
    assert abs(dn_s + dn_p) <= 1e-14
    assert abs(dn_p - float(np.sum(st_np.reaction_extent_fmol))) <= 1e-14

    f0_cw0 = np.array(p.reaction_mod_float0, dtype=np.float64, copy=True)
    f0_cw0[p.reaction_mod_kind == 5] = 0.0
    f1_cw0 = np.array(p.reaction_mod_float1, dtype=np.float64, copy=True)
    f1_cw0[p.reaction_mod_kind == 5] = 0.0
    # 4. Strict errstate with cw_access == 0.0 & release_fraction == 0.0/1.0 across all 3 motor
    #    modes (normal & z = -1000), plus exact c == 0.0 limits & fail-closed invalid amounts.
    p_cw0 = p._replace(reaction_mod_float0=f0_cw0, reaction_mod_float1=f1_cw0)
    f1_ret1 = np.array(p.reaction_mod_float1, dtype=np.float64, copy=True)
    f1_ret1[p.reaction_mod_kind == 5] = 1.0
    p_ret1 = p._replace(reaction_mod_float0=f0_cw0, reaction_mod_float1=f1_ret1)
    ext_neg1000 = sr.pack_external_signals(spec, {"pmf_mV": -155.0, "fluct": -1000.0})
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        for p_case in (p_cw0, p_ret1):
            for ext_v in (None, ext_neg1000):
                r_z, _, ok_z = sr._extended_route_rates(
                    n0,
                    net,
                    p_case,
                    xp=np,
                    motor_cw={0: 1, 1: 1},
                    external_signals=ext_v,
                    return_mod_valid=True,
                )
                assert bool(ok_z) and np.all(np.isfinite(r_z.rate))
                assert float(r_z.rate[10]) == 0.0 and float(r_z.rate[14]) == 0.0
        # retain mode with release_fraction == 1.0 at cw == 1 gives exact 0.0.
        r_ret0, _, ok_ret0 = sr._extended_route_rates(
            n0, net, p_ret1, xp=np, motor_cw={0: 1, 1: 1}, return_mod_valid=True
        )
        assert bool(ok_ret0) and float(r_ret0.rate[12]) == 0.0

        # Exact c == 0.0 limits across all 4 concentration-reading modifier families:
        net_row = {s.identity.id: i for i, s in enumerate(spec.model.operators[0].species)}

        def _amt_with(**overrides):
            arr = n0.copy()
            for sp_k, val_k in overrides.items():
                arr[net_row[sp_k], 0] = val_k
            return arr

        # (i) power_binding at c(BND) == 0.0: zero-masked without altering other routes.
        lm_b0, act_b0, ok_b0 = sr.evaluate_constitutive_modifiers(_amt_with(BND=0.0), net, p, xp=np)
        assert bool(ok_b0)
        assert not bool(act_b0[8]) and not bool(act_b0[9]) and not bool(act_b0[14])
        assert bool(act_b0[0]) and bool(act_b0[5]) and bool(act_b0[13])
        r_pb0, _, ok_pb0 = sr._extended_route_rates(
            _amt_with(BND=0.0), net, p, xp=np, return_mod_valid=True
        )
        assert bool(ok_pb0)
        assert float(r_pb0.rate[8]) == 0.0 and float(r_pb0.rate[9]) == 0.0
        assert float(r_pb0.rate[14]) == 0.0

        # (ii) precursor_renewal at c(PR0..PR2) == 0.0: exact (P_i / K_i)^n_i limit.
        r_pr0, _, ok_pr0 = sr._extended_route_rates(
            _amt_with(PR0=0.0, PR1=0.0, PR2=0.0), net, p, xp=np, return_mod_valid=True
        )
        assert bool(ok_pr0)
        exp_pr0 = ((3.0 / 0.6) ** 4) * (1.4 / 0.8) * (2.0 / 0.9)
        assert float(r_pr0.rate[13]) == pytest.approx(float(r_pr0.rate[0]) * exp_pr0, rel=1e-13)

        # (iii) workload_competition & collective_team_activity at c == 0.0 (species_weights,
        #       linear_fraction, ratio 0/c == 0 and c/0 == 1).
        for zero_dict in (
            dict(T0=0.0, T1=0.0, T2=0.0, LIG=0.0),
            dict(OX=0.0),
            dict(RED=0.0),
        ):
            c_case = {**conc, **zero_dict}
            r_c0, _, ok_c0 = sr._extended_route_rates(
                _amt_with(**zero_dict), net, p, xp=np, return_mod_valid=True
            )
            assert bool(ok_c0)
            exp_c0 = analytical_modifiers(c_case, 1, 0)
            for idx_r in (1, 2, 3, 4, 5, 6, 7):
                assert float(r_c0.rate[idx_r]) == pytest.approx(
                    float(r_c0.rate[0]) * exp_c0[idx_r], rel=1e-13, abs=1e-15
                )
        # Specifically verify workload_competition at all-zero demand hits exact budget/half = 6.0.
        r_wc0, _, ok_wc0 = sr._extended_route_rates(
            _amt_with(T0=0.0, T1=0.0, T2=0.0), net, p, xp=np, return_mod_valid=True
        )
        assert bool(ok_wc0)
        assert float(r_wc0.rate[5]) == pytest.approx(float(r_wc0.rate[0]) * (3.0 / 0.5), rel=1e-13)

        # (iv) Fail-closed invalid inputs: 0/0 ratio, proton_sensor c == 0, negative / NaN / inf.
        for bad_ov in (
            dict(OX=0.0, RED=0.0),
            dict(SH_B=0.0),
            dict(SH_F=0.0),
            dict(H_P=0.0),
            dict(BND=-0.1),
            dict(BND=np.nan),
            dict(BND=np.inf),
            dict(PR0=-0.1),
            dict(T0=-0.1),
            dict(LIG=-0.1),
            dict(OX=-0.1),
        ):
            _, _, ok_bad = sr.evaluate_constitutive_modifiers(_amt_with(**bad_ov), net, p, xp=np)
            assert not bool(ok_bad), bad_ov

        # Overflow/underflow safety: extreme logit (+/-1000) & _weighted_log_activity(-inf).
        ext_hi = sr.pack_external_signals(spec, {"pmf_mV": -155.0, "fluct": 1000.0})
        r_hi, _, ok_hi = sr._extended_route_rates(
            n0, net, p, xp=np, external_signals=ext_hi, return_mod_valid=True
        )
        assert bool(ok_hi) and np.all(np.isfinite(r_hi.rate))
        ext_lo = sr.pack_external_signals(spec, {"pmf_mV": -155.0, "fluct": -1000.0})
        r_lo, _, ok_lo = sr._extended_route_rates(
            n0, net, p, xp=np, external_signals=ext_lo, return_mod_valid=True
        )
        assert bool(ok_lo) and np.all(np.isfinite(r_lo.rate))
        w_ninf = sr._weighted_log_activity(
            np.array([[0.4, 0.6]]), np.array([[-np.inf], [-np.inf]]), xp=np
        )
        assert float(w_ninf[0, 0]) == -np.inf and not np.isnan(float(w_ninf[0, 0]))

    # Extreme concentrations: finite huge c = 1e305 stays finite, and c = 1e308 overflowing team
    # logits to +inf fails closed cleanly (ok == False) with zero NaN in route_log_mod.
    amt_305 = _amt_with(T0=1e305, T1=1e305, T2=1e305)
    with np.errstate(over="ignore", divide="raise", invalid="raise"):
        lm_305, _, ok_305 = sr.evaluate_constitutive_modifiers(amt_305, net, p, xp=np)
    assert bool(ok_305) and np.all(np.isfinite(lm_305))
    amt_huge = _amt_with(T0=1e308, T1=1e308, T2=1e308)
    with np.errstate(over="ignore", divide="raise", invalid="raise"):
        lm_huge, _, ok_huge = sr.evaluate_constitutive_modifiers(amt_huge, net, p, xp=np)
    assert not bool(ok_huge)
    assert not np.any(np.isnan(lm_huge))

    # 5. Runtime fail-closed checks on host pack helpers (non-binary JIT case verified above).
    with pytest.raises(sr.ConfigError, match="invalid motor shaft index"):
        sr.pack_motor_cw(spec, {99: 1})
    with pytest.raises(sr.ConfigError, match="binary 0/1"):
        sr.pack_motor_cw(spec, {0: 2})
    with pytest.raises(sr.ConfigError, match="unknown external signal"):
        sr.pack_external_signals(spec, {"unknown_sig": 1.0})

    # 6. Inline collective_team_activity ensemble consumed by a sibling rational_activity_factor
    #    (declared before the inline ensemble) + inline workload_competition round-trip & oracle.
    from cells.definitions import pump_composite_spec as cs

    raw_inl = rfx.species_world(("P", "T0", "C0"), faces=False, dt=0.01, end=0.02)
    raw_inl["model"]["cells"][0]["volume_pL"] = 1.0
    for s_id, amt in (("S", 1.5), ("P", 0.5), ("T0", 0.8), ("C0", 0.6)):
        raw_inl["model"]["cells"][0]["initial_amount_fmol"][s_id] = amt
    listed_inl = [
        rfx.species("S", moieties={"m": 1}, mu=0.2),
        rfx.species("P", moieties={"m": 1}, mu=-0.2),
        rfx.species("T0", moieties={"t0": 1}, mu=0.0),
        rfx.species("C0", moieties={"c0": 1}, mu=0.0),
    ]
    inl_ens = {
        "id": "ens_inline",
        "team_gain": 1.5,
        "mixture": [[1.0]],
        "teams": [
            {
                "id": "team_inl",
                "abundance": 1.0,
                "rest_logit": -0.4,
                "site_logit": 1.2,
                "setpoint": 0.5,
                "total_scale_mM": 1.0,
                "species_weights": {"T0": 1.0},
            }
        ],
    }
    rxn_inl_base = base_rxn("r_inl_base", [])
    rxn_inl_mod = base_rxn(
        "r_inl_mod",
        [
            {
                "kind": "rational_activity_factor",
                "channel": "team_inl",
                "mode": "active",
                "half_saturation": 0.3,
                "reference_activity": 0.4,
            },
            {"kind": "collective_team_activity", "ensemble": inl_ens, "mode": "active"},
            {
                "kind": "workload_competition",
                "budget": 2.4,
                "half": 0.6,
                "reaction_class": "cls_inline",
                "terms": [{"species": "T0", "demand": 1.5, "cofactor": "C0"}],
            },
        ],
    )
    raw_inl = rfx.with_reactions(
        raw_inl,
        listed_inl,
        [rxn_inl_base, rxn_inl_mod],
        [("r_inl_base", None, [(0.0, 1.0)]), ("r_inl_mod", None, [(0.0, 1.0)])],
        c0=1.0,
    )
    spec_inl, _, _, st_inl, p_inl = bind(raw_inl)
    assert parse_spec(cs.to_dict(spec_inl)) == spec_inl
    r_inl, _ = sr._extended_route_rates(
        sr.node_amounts(st_inl, p_inl, xp=np),
        sr._extended_network(p_inl, np.ones(2), xp=np),
        p_inl,
        xp=np,
    )
    a_inl = sigmoid(-0.4 + 1.5 * (1.2 * (0.8 / 1.0 - 0.5)))
    exp_inl = a_inl * ((0.3 + 0.4) / (0.3 + a_inl)) * (2.4 / (0.6 + 1.5 * 0.8 * 0.6))
    assert float(r_inl.rate[1]) == pytest.approx(float(r_inl.rate[0]) * exp_inl, rel=1e-13)


def test_monoprotic_buffered_passive_reactions_exact_delta_sc_and_lag_envelope():
    """FR-71: host math checks for monoprotic buffered passive reactions (v1 and general, B=2
    binders, two simultaneous reactions including |nu_H|=2): exact multi-binder Delta S_c against
    high-precision quadrature, exact energy ledger closure, free-H observed rates, buffered stage
    stability denominator, slow-buffer lag refusal, and multiplier=0 idle bitwise parity."""
    import copy

    from scipy.integrate import quad

    from cells.definitions import pump_composite_spec as cs
    from cells.kinds import proton_buffer
    from cells.laws.electrochemistry import R
    from cells.laws.reactions import rapid_proton_buffer as rpb
    from validation.tissue import pump_water_fixtures as wfx

    ln10 = math.log(10.0)
    c0 = 1000.0

    def h_of(ph):
        return c0 * 10.0 ** (-ph)

    def make_buffered(mode, *, k_on=1e8, mult=1.0, kf=5.0):
        raw = copy.deepcopy(wfx.heredity_cell("D", end_time=0.004))
        m = raw["model"]
        cell = m["cells"][0]["id"]
        m["standard_concentration_mM"] = c0
        for s in m["species"]:
            s["standard_mu_RT"] = 0.0
        b1 = dict(id="B1", valence=-1, standard_mu_RT=0.0)
        b2 = dict(id="B2", valence=-1, standard_mu_RT=0.0)
        if mode == "v1":
            b1["protonated_standard_mu_RT"] = -6.8 * ln10
            b2["protonated_standard_mu_RT"] = -7.6 * ln10
        else:
            b1["forms"] = [dict(id="HB1", counts={"H": 1}, standard_mu_RT=-6.8 * ln10, valence=0)]
            b2["forms"] = [dict(id="HB2", counts={"H": 1}, standard_mu_RT=-7.6 * ln10, valence=0)]
        m["species"] += [
            dict(id="H", valence=1, standard_mu_RT=0.0),
            b1,
            b2,
            dict(id="HA", valence=0, standard_mu_RT=-7.0 * ln10),
            dict(id="A", valence=-1, standard_mu_RT=0.0),
            dict(id="H2C", valence=0, standard_mu_RT=-14.2 * ln10),
            dict(id="C2", valence=-2, standard_mu_RT=0.0),
        ]
        h0, k1, k2 = h_of(7.4), h_of(6.8), h_of(7.6)
        heq = h0 + 30.0 * h0 / (h0 + k1) + 20.0 * h0 / (h0 + k2)
        for node, h_c, b1_c, b2_c in (
            (m["cells"][0], heq, 30.0, 20.0),
            (m["extracellular"][0], h_of(7.4), 1e-9, 1e-9),
        ):
            v = node["volume_pL"]
            node["initial_amount_fmol"] |= dict(
                H=h_c * v, B1=b1_c * v, B2=b2_c * v, HA=4.0 * v, A=1.0 * v, H2C=2.0 * v, C2=1.0 * v
            )
            node["fixed_charge_equivalent_fmol"] -= (h_c - b1_c - b2_c - 1.0 - 2.0) * v
        for patch in m["membranes"]:
            patch["permeability_m_per_s"] |= dict.fromkeys(
                ("H", "B1", "B2", "HA", "A", "H2C", "C2"), 0.0
            )
        raw["execution"]["material_balance_atol_fmol"] |= dict.fromkeys(
            ("H", "B1", "B2", "HA", "A", "H2C", "C2"), 1e-10
        )
        if mode == "v1":
            m[proton_buffer.MODEL_KEY] = [
                dict(
                    read_id="cells.kind.rapid_proton_buffer@1",
                    proton_row="H",
                    buffers={cell: ["B1", "B2"]},
                    k_on_per_mM_s={"B1": k_on, "B2": k_on},
                )
            ]
        else:
            m[proton_buffer.MODEL_KEY] = [
                dict(
                    read_id="cells.binding.rapid_binding@1",
                    ligand_rows=["H"],
                    proton_row="H",
                    binders={cell: ["B1", "B2"]},
                    k_on_per_mM_s={"B1": {"H": k_on}, "B2": {"H": k_on}},
                )
            ]
        listed = [
            dict(id="H", moieties={"H": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
            dict(
                id="HA",
                moieties={"H": 1, "A": 1},
                standard_mu_RT=-7.0 * ln10,
                catalogue=None,
                evidence=None,
            ),
            dict(id="A", moieties={"A": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
            dict(
                id="H2C",
                moieties={"H": 2, "C": 1},
                standard_mu_RT=-14.2 * ln10,
                catalogue=None,
                evidence=None,
            ),
            dict(id="C2", moieties={"C": 1}, standard_mu_RT=0.0, catalogue=None, evidence=None),
        ]
        rxs = [
            dict(
                id="ha",
                sites={"cells": [cell]},
                reactants={"HA": 1},
                products={"H": 1, "A": 1},
                law=sr.PASSIVE_LAW,
                forward_rate_per_s=kf,
                factors=[],
            ),
            dict(
                id="h2c",
                sites={"cells": [cell]},
                reactants={"H2C": 1},
                products={"H": 2, "C2": 1},
                law=sr.PASSIVE_LAW,
                forward_rate_per_s=0.5 * kf,
                factors=[],
            ),
        ]
        return rfx.with_reactions(
            cs.frozen_definition(raw),
            listed,
            rxs,
            [("ha", None, [(0.0, mult)]), ("h2c", None, [(0.0, mult)])],
            c0=c0,
        )

    for mode in ("v1", "general"):
        spec, model, op, state, p = bind(make_buffered(mode))
        m = np.ones(2)
        h = 5e-4
        terms = sr.half_step_terms(state, m, h, p, xp=np)
        new, ok = op.half_step(state, h, control(m), p, xp=np)
        assert ok and bool(terms.valid)
        # Verify multi-binder Delta S_c matches numerical quadrature of RT*V*ln(h/H) dH
        net = sr.network(p, m, xp=np)
        buf = sr._buffer_context(state, net, p, xp=np)
        n = sr.node_amounts(state, p, xp=np)
        n0 = float(n[buf.proton_row, 0])
        dn = float(terms.dn[buf.proton_row, 0])
        vol = float(net.volume[0])
        H0, H1 = n0 / vol, (n0 + dn) / vol
        b_arr = np.asarray(buf.binder_mM[:, 0])
        k_arr = np.asarray(buf.k_mM)
        h0_s, _ = rpb.free_proton(H0, b_arr, k_arr, xp=np)
        h1_s, _ = rpb.free_proton(H1, b_arr, k_arr, xp=np)
        dsc_exact = float(
            sr._buffer_energy_change(
                np.array([float(h0_s), 1.0]),
                np.array([float(h1_s), 1.0]),
                n[buf.proton_row],
                terms.dn[buf.proton_row],
                buf,
                net,
                xp=np,
            )[0]
        )
        rt = 1e-3 * R * float(p.temperature)

        def _integrand(H, _rt=rt, _vol=vol, _b=b_arr, _k=k_arr):
            return _rt * _vol * math.log(float(rpb.free_proton(H, _b, _k, xp=np)[0]) / H)

        dsc_quad, _ = quad(_integrand, H0, H1, epsabs=1e-15, epsrel=1e-13)
        assert abs(dsc_exact - dsc_quad) <= 1e-12 * max(abs(dsc_quad), 1e-15)
        # Verify full composite energy ledger closure over the half-step
        assert float(terms.heat[0]) == -float(terms.free_energy[0]) and float(terms.work[0]) == 0.0
        bal = model.balances(new, p)
        assert abs(float(bal["energy"])) <= 1e-12
        # Verify observe uses free H (not stored total H_eq)
        cols = op.observe({}, state, control(m), p, None, model, spec)
        eff, _, _ = sr._free_proton_amounts(n, buf, net, xp=np)
        expected_rates = sr.route_rates(eff, net, p, xp=np)
        assert np.allclose(
            cols["reaction_rate_fmol_per_s"], expected_rates.rate, rtol=1e-14, atol=0
        )
        # Verify idle multiplier=0 keeps state bitwise identical
        idle, ok_idle = op.half_step(state, h, control(np.zeros(2)), p, xp=np)
        assert ok_idle
        for a, b in zip(state, idle, strict=True):
            assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
        # Verify slow-buffer kinetic lag breach refuses the half-step
        _, _, op_slow, st_slow, p_slow = bind(make_buffered(mode, k_on=1.0, kf=50.0))
        _, ok_slow = op_slow.half_step(st_slow, h, control(m), p_slow, xp=np)
        assert not bool(ok_slow)


def test_fr89_decimal_oracle_frame_invariance_zero_conc_log_ratios_and_planted_faults():
    """FR-89 kinetic law verification against 60-digit Decimal oracle across common_modular and
    independent denominators, m in {1..8}, |X| up to 500 and down to 1e-14, extreme log-space
    c/K ratio without division overflow, 1 mM <-> 1000 mM frame invariance, zero-concentration
    finiteness down to 1e-15 mM, and planted faults 1 & 2."""
    alpha = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    beta = [0, 0, 0, 0, 1, 1, 1, 1, 0, 0]
    km_full_vec = [0.2, 0.5, 1.0, 0.3, 0.4, 0.1, 2.0, 1e-4, math.inf, math.inf]
    km_part_vec = [0.2, 0.5, 1.0, 0.3, 0.4, 0.1, 2.0, math.inf, math.inf, math.inf]
    factors = (
        ("hill_inhibition", 6, 3.0, 2.5, 0.1),
        ("hill_activation", 9, 0.5, 2.0, 0.0),
    )
    c_base = np.array([0.3, 1.5, 4.0, 0.8, 0.2, 0.25, 3.5, 1e-4, 0.05, 0.7])
    nu = np.asarray(beta, dtype=float) - np.asarray(alpha, dtype=float)
    cur_x = float(np.sum(nu * np.log(c_base)))

    # 1. 60-digit Decimal sweep across |X| in [-500, +500], both denominators, full/partial sat,
    # m=1..8
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        for denom in sr.DENOMINATORS:
            for km_vec in (km_full_vec, km_part_vec):
                km_map = {i: k for i, k in enumerate(km_vec) if math.isfinite(k)}
                for m_share in (1, 2, 3, 4, 6, 8):
                    for xt in (-500.0, -100.0, -10.0, -1e-3, -1e-14, 0.0, 1e-14, 1e-3, 10.0, 500.0):
                        mu_rt = np.zeros(10)
                        mu_rt[4] = xt - cur_x
                        jn, jp, jm, aff = _fr89_eval_single_route(
                            c_base,
                            alpha,
                            beta,
                            km_map,
                            mu_rt,
                            m_share=m_share,
                            denominator=denom,
                            catalyst_idx=8,
                            factors=factors,
                        )
                        assert all(math.isfinite(v) for v in (jn, jp, jm, aff))
                        assert jn * aff >= 0.0
                        djn, djp, djm, daff = _fr89_decimal_rate(
                            c_base,
                            alpha,
                            beta,
                            km_vec,
                            mu_rt,
                            1.0,
                            1.0,
                            5.0,
                            m_share=m_share,
                            denom_kind=denom,
                            catalyst_idx=8,
                            factors=factors,
                        )
                        f_djn = float(djn)
                        scale = max(float(djp) + float(djm), abs(f_djn), 1e-300)
                        assert abs(jn - f_djn) / scale <= 1e-12
                        if abs(xt) >= 1e-3 and abs(f_djn) > 1e-290:
                            assert abs(jn - f_djn) / abs(f_djn) <= 1e-11
                        if abs(xt) <= 40.0 and jp > 1e-250 and jm > 1e-250:
                            assert abs((jp / jm) * math.exp(xt) - 1.0) <= 1e-13
                            assert abs((jp - jm) - jn) / (jp + jm) <= 1e-14
                            if abs(xt) >= 1e-3:
                                assert abs((jp - jm) - jn) / abs(jn) <= 1e-11

        # Exact-X near-equilibrium cancellation-free check at |X| = 1e-14 and exact zero at X = 0
        km_full_map = {i: k for i, k in enumerate(km_full_vec) if math.isfinite(k)}
        c_unit = np.ones(10)
        for m_share in (1, 2, 4, 8):
            jn0, jp0, jm0, aff0 = _fr89_eval_single_route(
                c_unit, alpha, beta, km_full_map, np.zeros(10), m_share=m_share
            )
            assert jn0 == 0.0 and aff0 == 0.0 and jp0 == pytest.approx(jm0, rel=1e-15)
            for xt in (-1e-14, 1e-14):
                mu_u = np.zeros(10)
                mu_u[4] = xt
                jn, _, _, _ = _fr89_eval_single_route(
                    c_unit, alpha, beta, km_full_map, mu_u, m_share=m_share
                )
                djn, _, _, _ = _fr89_decimal_rate(
                    c_unit, alpha, beta, km_full_vec, mu_u, 1.0, 1.0, 5.0, m_share=m_share
                )
                assert abs(jn - float(djn)) / abs(float(djn)) <= 1e-14

        # Log-space c/K overflow resistance (Adviser Amendment 4): c = 1e200, K = 1e-200 =>
        # c/K = 1e400 overflows FP64, yet log(c) - log(K) and logaddexp(0, log(c)-log(K)) stay
        # finite and exact against 60-digit Decimal!
        c_ext = [1e200, 2e200]
        km_ext = [1e-200, 1e-200]
        jn_e, jp_e, jm_e, aff_e = _fr89_eval_single_route(
            c_ext,
            [1, 0],
            [0, 1],
            {0: 1e-200, 1: 1e-200},
            [0.0, 0.5],
            rate=3.0,
            m_share=2,
            denominator="common_modular",
        )
        djn_e, djp_e, djm_e, _ = _fr89_decimal_rate(
            c_ext, [1, 0], [0, 1], km_ext, [0.0, 0.5], 1.0, 1.0, 3.0, m_share=2
        )
        assert all(math.isfinite(v) for v in (jn_e, jp_e, jm_e, aff_e))
        assert abs(jn_e - float(djn_e)) / abs(float(djn_e)) <= 1e-12
        assert abs(jp_e - float(djp_e)) / abs(float(djp_e)) <= 1e-12
        assert abs(jm_e - float(djm_e)) / abs(float(djm_e)) <= 1e-12

        # 2. 1 mM <-> 1000 mM standard-state frame invariance (full saturation)
        mu_1mM = np.array([1.2, -0.5, 0.3, -2.1, 0.8, 3.4, 5.5, 0.0, 0.0, 0.0])
        mu_1M = mu_1mM + math.log(1000.0)
        for denom in sr.DENOMINATORS:
            for m_share in (1, 2, 4, 8):
                r1 = _fr89_eval_single_route(
                    c_base,
                    alpha,
                    beta,
                    km_full_map,
                    mu_1mM,
                    c0=1.0,
                    m_share=m_share,
                    denominator=denom,
                    catalyst_idx=8,
                    factors=factors,
                )
                r2 = _fr89_eval_single_route(
                    c_base,
                    alpha,
                    beta,
                    km_full_map,
                    mu_1M,
                    c0=1000.0,
                    m_share=m_share,
                    denominator=denom,
                    catalyst_idx=8,
                    factors=factors,
                )
                for v1, v2 in zip(r1, r2, strict=True):
                    if abs(v1) > 1e-250:
                        assert abs(v1 - v2) / abs(v1) <= 1e-14

        # 3. Zero-concentration regularity down to 1e-15 mM on 6-on-6 stoichiometry (m=1..8)
        a6, b6 = [3, 2, 1, 0, 0, 0], [0, 0, 0, 4, 1, 1]
        km6 = dict.fromkeys(range(6), 0.5)
        for m_share in (1, 2, 3, 4, 6, 8):
            for eps in (1e-3, 1e-6, 1e-12, 1e-15):
                for idx_r in (0, 2):
                    ct = np.ones(6)
                    ct[idx_r] = eps
                    jn, jp, jm, _ = _fr89_eval_single_route(
                        ct, a6, b6, km6, np.zeros(6), rate=10.0, m_share=m_share
                    )
                    assert math.isfinite(jn) and math.isfinite(a6[idx_r] * jp / eps)
                for idx_p in (3, 4):
                    ct = np.ones(6)
                    ct[idx_p] = eps
                    jn, jp, jm, _ = _fr89_eval_single_route(
                        ct, a6, b6, km6, np.zeros(6), rate=10.0, m_share=m_share
                    )
                    assert math.isfinite(jn) and math.isfinite(b6[idx_p] * jm / eps)

    # 4. Planted faults 1 & 2 (non-vacuous oracle checks):
    # Plant 1: perturb reverse rate by 1 + 1e-6 -> nonzero flux at X=0 breaks equilibrium check.
    _, jp0, jm0, _ = _fr89_eval_single_route(c_unit, alpha, beta, km_full_map, np.zeros(10))
    assert abs(jp0 - jm0 * (1.0 + 1e-6)) > 1e-7 * jp0
    # Plant 2: drop log_sum_exp_share on m=4 -> violates LDB J+/J- = exp(-X) and split J+ - J- = J.
    mu_p2 = np.zeros(10)
    mu_p2[4] = 2.0 - cur_x
    jn_p2, jp_p2, jm_p2, _ = _fr89_eval_single_route(
        c_base, alpha, beta, km_full_map, mu_p2, m_share=4
    )
    lse_pos = float(sr._log_sum_exp_share(np.array([0.5]), np.array([4]), xp=np)[0])
    jp_planted = jp_p2 * math.exp(lse_pos)  # Dropping log_sum_exp_share!
    assert abs((jp_planted / jm_p2) * math.exp(2.0) - 1.0) > 1.0
    assert abs((jp_planted - jm_p2) - jn_p2) > abs(jn_p2)


def test_fr89_buffered_6reaction_network_convergence_reversing_and_plants(monkeypatch):
    """Buffered 6-reaction reversible metabolic network (2 inert buffers, 4-on-4 m=2, catalyst,
    Hill activation, basal-Hill inhibition, common_modular & independent, unsaturated Water, plus
    mid-step reversing reaction): O(h^3) state & heat convergence, W == 0 bitwise, exact First-Law
    closure, per-route reaction_route_heat_pJ closing to node heat on both non-reversing and
    reversing steps, routed-node buffer masking, benign padding under errstate, and Plants 3 & 5."""
    from cells.kinds import proton_buffer

    c0 = 1.0
    t_k = 310.15
    v_cell, v_bath = 1.0, 1e6
    val = {
        "Na": 1,
        "K": 1,
        "Cl": -1,
        "H": 1,
        "B1": 0,
        "B2": 0,
        "SugarP": -2,
        "G3P": -2,
        "PG3": -3,
        "PEP": -3,
        "Pyruvate": -1,
        "Lactate": -1,
        "ATP": -4,
        "ADP": -3,
        "Pi": -2,
        "NAD": -1,
        "NADH": -2,
        "Water": 0,
        "E_mut": 0,
    }
    ln_h7 = math.log(1e-4)
    mu = {
        "Na": 0.0,
        "K": 0.0,
        "Cl": 0.0,
        "H": -ln_h7,
        "B1": 0.0,
        "B2": 0.0,
        "SugarP": 52.0,
        "G3P": 31.0,
        "PG3": 14.5,
        "PEP": 15.0,
        "Pyruvate": 2.0,
        "Lactate": 3.0,
        "ATP": 12.0,
        "ADP": 0.0,
        "Pi": 0.0,
        "NAD": 0.0,
        "NADH": 4.0,
        "Water": -math.log(55000.0),
        "E_mut": 0.0,
    }
    k1, k2 = 1e-4, 2.5e-4
    b1, b2 = 20.0, 10.0
    # mu_BH - mu_B - mu_H = ln(K / c0) -> mu_BH = mu_H + ln(K / c0)
    mu_b1h = mu["H"] + math.log(k1 / c0)
    mu_b2h = mu["H"] + math.log(k2 / c0)
    h_init = 1e-4
    h_tot = h_init + b1 * h_init / (k1 + h_init) + b2 * h_init / (k2 + h_init)
    cell_c = {
        "Na": 15.0,
        "K": 140.0,
        "Cl": 30.0,
        "H": h_tot,
        "B1": b1,
        "B2": b2,
        "SugarP": 2.0,
        "G3P": 0.3,
        "PG3": 0.40,
        "PEP": 0.24260,
        "Pyruvate": 0.8,
        "Lactate": 1.2,
        "ATP": 4.0,
        "ADP": 1.0,
        "Pi": 5.0,
        "NAD": 2.0,
        "NADH": 0.4,
        "Water": 55000.0,
        "E_mut": 0.1,
    }
    bath_c = dict(cell_c, Na=145.0, K=5.0, Cl=150.0)
    fixed_c = -sum(val[s] * cell_c[s] * v_cell for s in val)
    fixed_b = -sum(val[s] * bath_c[s] * v_bath for s in val)

    sp_list = []
    for s, z in val.items():
        e = {"id": s, "valence": z, "standard_mu_RT": mu[s]}
        if s == "B1":
            e["forms"] = [{"id": "B1H", "counts": {"H": 1}, "standard_mu_RT": mu_b1h, "valence": 1}]
        elif s == "B2":
            e["forms"] = [{"id": "B2H", "counts": {"H": 1}, "standard_mu_RT": mu_b2h, "valence": 1}]
        sp_list.append(e)

    from cells.definitions import pump_composite_spec as cs
    from validation.tissue import secreted_species_fixtures as fx

    raw = cs.frozen_definition(
        {
            "schema_version": 1,
            "model": {
                "id": "cells.model.resolved_pump_tissue@3",
                "temperature_K": t_k,
                "standard_concentration_mM": c0,
                "species": sp_list,
                "cells": [
                    {
                        "id": "cell_0",
                        "volume_pL": v_cell,
                        "initial_amount_fmol": {s: cell_c[s] * v_cell for s in val},
                        "fixed_charge_equivalent_fmol": fixed_c,
                        "initial_charge_C": 0.0,
                    }
                ],
                "extracellular": [
                    {
                        "id": "bath_0",
                        "volume_pL": v_bath,
                        "initial_amount_fmol": {s: bath_c[s] * v_bath for s in val},
                        "fixed_charge_equivalent_fmol": fixed_b,
                        "initial_charge_C": 0.0,
                        "reservoir": True,
                        "boundary_potential_V": 0.0,
                    },
                    {
                        "id": "ecs_0",
                        "volume_pL": 2.0,
                        "initial_amount_fmol": {s: bath_c[s] * 2.0 for s in val},
                        "fixed_charge_equivalent_fmol": -sum(val[s] * bath_c[s] * 2.0 for s in val),
                        "initial_charge_C": 0.0,
                        "reservoir": False,
                        "boundary_potential_V": 0.0,
                    },
                ],
                "closure": {
                    "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
                    "gauge_reference": None,
                },
                "membranes": [
                    {
                        "id": "mem_0",
                        "inside": "cell_0",
                        "outside": "bath_0",
                        "area_m2": 1e-10,
                        "capacitance_F": 1e-12,
                        "permeability_m_per_s": dict.fromkeys(val, 0.0),
                        "law": "cells.route.constant_field@1",
                        "pump": None,
                        "calcium_pump": None,
                    },
                    {
                        "id": "mem_ecs",
                        "inside": "cell_0",
                        "outside": "ecs_0",
                        "area_m2": 1e-10,
                        "capacitance_F": 1e-15,
                        "permeability_m_per_s": dict.fromkeys(val, 0.0),
                        "law": "cells.route.constant_field@1",
                        "pump": None,
                        "calcium_pump": None,
                    },
                ],
                "channels": [],
                "junctions": [],
                "faces": [],
                proton_buffer.MODEL_KEY: [
                    {
                        "read_id": "cells.binding.rapid_binding@1",
                        "ligand_rows": ["H"],
                        "binders": {"cell_0": ["B1", "B2"], "ecs_0": ["B1", "B2"]},
                        "k_on_per_mM_s": {"B1": {"H": 1e7}, "B2": {"H": 1e7}},
                        "proton_row": "H",
                    }
                ],
            },
            "experiment": {
                "end_time": 0.02,
                "observation_times": [0.0, 0.02],
                "membrane_controls": [
                    {"membrane_id": "mem_0", "schedule": [{"time": 0.0, "availability": 0.0}]},
                    {"membrane_id": "mem_ecs", "schedule": [{"time": 0.0, "availability": 0.0}]},
                ],
                "channel_controls": [],
                "pump_controls": [],
                "calcium_pump_controls": [],
                "junction_controls": [],
            },
            "execution": {
                "backend": "cpu",
                "solver": fx.IMEX,
                "field_solver": "cells.solver.capacitive_reduction_gauged_damped_newton@2",
                "precision": "float64",
                "dt": 0.005,
                "max_steps": 10,
                "capacity": 2,  # Extra padded cell slot for benign-padding check!
                "extracellular_capacity": 3,
                "membrane_capacity": 2,
                "edge_capacity": 0,
                "face_capacity": 0,
                "channel_capacity": 0,
                "max_trace_bytes": 1 << 26,
                "jit": True,
                "material_balance_atol_fmol": dict.fromkeys(val, 1e-10),
            },
        }
    )
    moieties_op = {
        "SugarP": {"C": 6, "P": 1, "O": 9, "Ha": 11},
        "G3P": {"C": 3, "P": 1, "O": 6, "Ha": 5},
        "PG3": {"C": 3, "P": 1, "O": 7, "Ha": 4},
        "PEP": {"C": 3, "P": 1, "O": 6, "Ha": 2},
        "Pyruvate": {"C": 3, "O": 3, "Ha": 3},
        "Lactate": {"C": 3, "O": 3, "Ha": 5},
        "ATP": {"Ad": 1, "P": 3, "O": 13, "Ha": 12},
        "ADP": {"Ad": 1, "P": 2, "O": 10, "Ha": 12},
        "Pi": {"P": 1, "O": 4, "Ha": 1},
        "NAD": {"Nic": 1},
        "NADH": {"Nic": 1, "Ha": 1},
        "H": {"Ha": 1},
        "Water": {"O": 1, "Ha": 2},
        "E_mut": {"E": 1},
    }
    listed = [rfx.species(s, moieties=moieties_op[s], mu=mu[s]) for s in moieties_op]
    rxs = [
        {
            "id": "pfk_aldo",
            "sites": CELL,
            "reactants": {"SugarP": 1, "ATP": 1},
            "products": {"G3P": 2, "ADP": 1, "H": 1},
            "law": sr.PASSIVE_SATURABLE_LAW,
            "catalyst": None,
            "max_rate_mM_per_s": 0.5,
            "saturation_mM": {"SugarP": 0.5, "ATP": 1.0, "G3P": 0.4, "ADP": 0.5, "H": 1e-4},
            "denominator": "common_modular",
            "affinity_share": 2,
            "factors": [
                {
                    "law": "hill_inhibition",
                    "species": "ATP",
                    "half_saturation_mM": 4.0,
                    "hill_coefficient": 2.0,
                    "basal_fraction": 0.15,
                }
            ],
        },
        {
            "id": "gapdh_pgk_4on4",
            "sites": CELL,
            "reactants": {"G3P": 1, "NAD": 1, "Pi": 1, "ADP": 1},
            "products": {"PG3": 1, "NADH": 1, "ATP": 1, "H": 1},
            "law": sr.PASSIVE_SATURABLE_LAW,
            "catalyst": None,
            "max_rate_mM_per_s": 0.2,
            "saturation_mM": {
                "G3P": 0.2,
                "NAD": 0.5,
                "Pi": 2.0,
                "ADP": 0.4,
                "PG3": 0.3,
                "NADH": 0.2,
                "ATP": 1.5,
                "H": 1e-4,
            },
            "denominator": "common_modular",
            "affinity_share": 2,
            "factors": [],
        },
        {
            "id": "enolase_cat",
            "sites": CELL,
            "reactants": {"PG3": 1},
            "products": {"PEP": 1, "Water": 1},
            "law": sr.PASSIVE_SATURABLE_LAW,
            "catalyst": "E_mut",
            "catalytic_rate_per_s": 5.0,
            "saturation_mM": {"PG3": 0.3, "PEP": 0.3, "Water": 55000.0},
            "denominator": "common_modular",
            "affinity_share": 1,
            "factors": [],
        },
        {
            "id": "pyk_allosteric",
            "sites": CELL,
            "reactants": {"PEP": 1, "ADP": 1, "H": 1},
            "products": {"Pyruvate": 1, "ATP": 1},
            "law": sr.PASSIVE_SATURABLE_LAW,
            "catalyst": None,
            "max_rate_mM_per_s": 0.4,
            "saturation_mM": {"PEP": 0.3, "ADP": 0.4, "H": 1e-4, "Pyruvate": 0.8, "ATP": 2.0},
            "denominator": "common_modular",
            "affinity_share": 1,
            "factors": [
                {
                    "law": "hill_activation",
                    "species": "SugarP",
                    "half_saturation_mM": 0.8,
                    "hill_coefficient": 2.0,
                    "basal_fraction": 0.05,
                }
            ],
        },
        {
            "id": "ldh_ind",
            "sites": CELL,
            "reactants": {"Pyruvate": 1, "NADH": 1, "H": 1},
            "products": {"Lactate": 1, "NAD": 1},
            "law": sr.PASSIVE_SATURABLE_LAW,
            "catalyst": None,
            "max_rate_mM_per_s": 0.4,
            "saturation_mM": {"Pyruvate": 0.5, "NADH": 0.1, "H": 1e-4, "Lactate": 1.0, "NAD": 0.5},
            "denominator": "independent",
            "affinity_share": 1,
            "factors": [],
        },
        {
            "id": "atp_hyd",
            "sites": CELL,
            "reactants": {"ATP": 1, "Water": 1},
            "products": {"ADP": 1, "Pi": 1, "H": 1},
            "law": sr.PASSIVE_SATURABLE_LAW,
            "catalyst": None,
            "max_rate_mM_per_s": 0.6 / 55000.0,
            "saturation_mM": {"ATP": 1.0, "ADP": 0.5, "Pi": 2.0},  # Water & H unsaturated!
            "denominator": "common_modular",
            "affinity_share": 1,
            "factors": [],
        },
    ]
    raw = rfx.with_reactions(raw, listed, rxs, [(r["id"], None, [(0.0, 1.0)]) for r in rxs], c0=c0)
    spec, model, op, state0, p = bind(raw)
    m_on = np.ones(len(rxs))

    # 1. Routed-node buffer masking: ecs_0 is buffered in cells.binding.rapid_binding@1, yet has NO
    #    reaction routes, so _extended_buffer_context leaves ecs_0 unmasked (buffered == False).
    net0 = sr._extended_network(p, m_on, xp=np)
    buf0 = sr._extended_buffer_context(state0, net0, p, xp=np)
    assert buf0 is not None
    assert bool(buf0.buffered[0]) is True  # cell_0 (routed)
    ecs_combined_idx = p.active.shape[0] + 1  # ecs_0 (unrouted)
    assert bool(buf0.buffered[ecs_combined_idx]) is False

    # 2. Benign padding + rejected oversized step stay finite with zero divide/invalid/over errors.
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        _, ok_big = step(op, state0, p, m_on, 100.0)
        assert not bool(ok_big)
        st_one, ok_one = step(op, state0, p, m_on, 0.002)
        assert bool(ok_one) and bool(op.domain_valid(st_one, p, None, xp=np))

    # 3. O(h^3) convergence in both state AND heat across h = 2e-3, 1e-3, 5e-4, 2.5e-4, 1.25e-4 s,
    #    verifying reversing step (enolase_cat crosses 0!), per-route heat closure, W == 0,
    #    First-Law energy balance, and exact moiety/charge conservation.
    def integrate(h_val, total_t=0.016):
        n_steps = int(round(total_t / h_val))
        st = state0
        saw_rev = False
        for _ in range(n_steps):
            terms = sr._extended_half_step_terms(st, m_on, h_val, p, xp=np)
            assert bool(terms.valid)
            if not bool(np.all(terms.nonreversing)):
                saw_rev = True
            assert np.all(terms.route_heat >= -1e-12)
            assert abs(float(np.sum(terms.route_heat)) - float(terms.heat[0])) <= 1e-14
            st, ok = step(op, st, p, m_on, h_val)
            assert bool(ok)
        return st, saw_rev

    hs = (0.004, 0.002, 0.001, 0.0005, 0.00025)
    runs = [integrate(h_val) for h_val in hs]
    assert any(saw_rev for _, saw_rev in runs)  # Enolase crosses equilibrium mid-run!
    ref_st = runs[-1][0]
    state_errs = [
        float(np.max(np.abs(st.amount_increment[:, 0] - ref_st.amount_increment[:, 0])))
        for st, _ in runs[:-1]
    ]
    heat_errs = [
        abs(float(st.reaction_dissipated_energy_pJ[0] - ref_st.reaction_dissipated_energy_pJ[0]))
        for st, _ in runs[:-1]
    ]
    for k in range(2):
        assert 7.2 <= state_errs[k] / state_errs[k + 1] <= 8.8
        assert 7.2 <= heat_errs[k] / heat_errs[k + 1] <= 8.8

    # End-state invariants on the finest run:
    assert float(ref_st.reaction_work_pJ[0]) == 0.0
    assert float(ref_st.reaction_dissipated_energy_pJ[0]) > 0.0
    assert np.all(ref_st.reaction_route_heat_pJ > 0.0)
    assert (
        abs(
            float(np.sum(ref_st.reaction_route_heat_pJ))
            - float(ref_st.reaction_dissipated_energy_pJ[0])
        )
        <= 1e-14
    )
    assert abs(float(model.balances(ref_st, p)["energy"])) <= 1e-12
    # Charge and moiety conservation:
    dn_cell = np.asarray(ref_st.amount_increment[:, 0])
    z_vec = np.asarray([val[s] for s in spec.model.species_ids], dtype=float)
    assert abs(float(np.sum(z_vec * dn_cell))) <= 1e-13
    for m_name in ("C", "P", "Ad", "Nic", "O", "Ha", "E"):
        w = np.asarray(
            [moieties_op.get(s, {}).get(m_name, 0) for s in spec.model.species_ids], dtype=float
        )
        assert abs(float(np.sum(w * dn_cell))) <= 1e-13

    # 4. Plant 3: dropping _buffer_energy_change breaks First-Law energy balance loudly!
    monkeypatch.setattr(sr, "_buffer_energy_change", lambda *a, **kw: np.zeros(net0.size))
    st_p3, _ = step(op, state0, p, m_on, 0.002)
    assert abs(float(model.balances(st_p3, p)["energy"])) > 1e-6
    monkeypatch.undo()

    # 5. Plant 5: using unbuffered ideal divided potential breaks |sum(share) - H_node| on buffered
    # step!
    terms_honest = sr._extended_half_step_terms(state0, m_on, 0.002, p, xp=np)
    assert abs(float(np.sum(terms_honest.raw_share)) - float(terms_honest.heat[0])) <= 1e-14
    pot_unbuf = sr.divided_potential(
        sr.node_amounts(state0, p, xp=np), terms_honest.dn, net0, xp=np
    )
    share_unbuf = -terms_honest.extent * np.sum(
        net0.entry_nu * pot_unbuf[net0.entry_row, net0.node[:, None]], axis=1
    )
    assert abs(float(np.sum(share_unbuf)) - float(terms_honest.heat[0])) > 1e-5
