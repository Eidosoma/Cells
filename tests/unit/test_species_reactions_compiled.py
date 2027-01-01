"""Tier-2 compiled CPU JAX regressions for cells.operator.local_species_reactions@1.

Split out of tests/unit/test_species_reactions.py so the pure-host contract suite stays
Tier 1 (< 15 s cold solo) while compiled overflow, masked-exponential, equilibrium AD, and
extreme power-binding checks run in Tier 2.
"""

import itertools
import math
import warnings
from decimal import Decimal
from types import SimpleNamespace

import numpy as np
import pytest

from cells.definitions.specs import ConfigError, parse_spec
from cells.execution.errors import NumericalError
from cells.operators import species_reactions
from cells.registry.models import get_model
from tests.unit.test_species_reactions import _fr89_ab_world, bits, control, row
from validation.tissue import species_reactions_fixtures as rfx


@pytest.fixture(scope="module")
def bound():
    spec = parse_spec(rfx.enzyme_network(c0=0.5))
    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    return spec, model, model.operators[0], state, p

def test_fr89_ps_net_float64_overflow_and_equilibrium_zero():
    """Lean Bug 1 regression: unsaturated A <-> B with capacity=1e308, affinity_share=2, A=4 mM,
    B in {3.96, 4.00, 4.04} mM has finite float64 one-way and net rates (2e308 overflows exp
    before -expm1(ps_y) without the log-space guard, giving +Inf, NaN, -Inf). Verified in NumPy
    and compiled CPU JAX against 50-digit Decimal, halving-capacity control, exact JAX autodiff
    equilibrium slopes dJ/dB = -1/m for m=1..8, and extreme ps_y signs."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    @jax.jit
    def val_and_grad_j(amounts, mult, pj):
        net = species_reactions._extended_network(pj, mult, xp=jnp)

        def net_with_aux(amt):
            rates, (fwd, rev) = species_reactions._extended_route_rates(amt, net, pj, xp=jnp)
            return rates.rate[0], (fwd[0], rev[0])

        (rate0, (fwd0, rev0)), grad = jax.value_and_grad(net_with_aux, has_aux=True)(amounts)
        return rate0, fwd0, rev0, grad

    # Reuse one pytree NamedTuple class across identical-shape A<->B specs so jax.jit compiles once.
    base_spec = parse_spec(_fr89_ab_world(4.0, 4.0, 1e308, affinity_share=2))
    base_st, base_p = get_model(base_spec.model).initial_values(base_spec)
    st_cls, p_cls = type(base_st), type(base_p)
    row_a, row_b = row(base_spec, "A"), row(base_spec, "B")
    m_np = np.array([1.0])
    m_j = jnp.array([1.0], dtype=jnp.float64)

    def eval_bound(state, p):
        net_np = species_reactions._extended_network(p, m_np, xp=np)
        n_np = species_reactions.node_amounts(state, p, xp=np)
        rates_np, (fwd_np, rev_np) = species_reactions._extended_route_rates(
            n_np, net_np, p, xp=np
        )
        st_j = st_cls(*(jnp.asarray(v) for v in state))
        p_j = p_cls(*(jnp.asarray(v) for v in p))
        n_j = species_reactions.node_amounts(st_j, p_j, xp=jnp)
        r_j, f_j, rv_j, g_j = val_and_grad_j(n_j, m_j, p_j)
        return (
            (float(rates_np.rate[0]), float(fwd_np[0]), float(rev_np[0])),
            (float(r_j), float(f_j), float(rv_j)),
            np.asarray(g_j),
        )

    def with_params(a_mM, b_mM, capacity, *, affinity_share=2, mu_b=0.0):
        amt = np.array(base_p.amount_reference, copy=True)
        amt[row_a, 0] = float(a_mM)
        amt[row_b, 0] = float(b_mM)
        mu_arr = np.array([0.0, float(mu_b)], dtype=np.float64)
        p_mod = base_p._replace(
            amount_reference=amt,
            reaction_rate_constant=np.array([float(capacity)], dtype=np.float64),
            reaction_route_affinity_share=np.array([int(affinity_share)], dtype=np.int64),
            reaction_standard_mu_RT=mu_arr,
            reaction_route_gamma0=np.array([float(mu_b) / float(affinity_share)], dtype=np.float64),
        )
        return base_st, p_mod

    with np.errstate(divide="raise", invalid="raise", over="raise"):
        saved = {}
        for cap_str, cap in (("1e308", 1e308), ("5e307", 5e307)):
            d_cap = Decimal(cap_str)
            d_a = Decimal("4")
            for b_str, b_val in (("3.96", 3.96), ("4.00", 4.00), ("4.04", 4.04)):
                d_b = Decimal(b_str)
                exact_net = float(d_cap * (d_a.sqrt() - d_b.sqrt()))
                exact_fwd = float(d_cap * d_a.sqrt() / (Decimal(1) + (d_b / d_a).sqrt()))
                exact_rev = float(d_cap * d_b.sqrt() / (Decimal(1) + (d_a / d_b).sqrt()))
                if cap == 1e308:
                    spec = parse_spec(_fr89_ab_world(4.0, b_val, cap, affinity_share=2))
                    state, p = get_model(spec.model).initial_values(spec)
                else:
                    state, p = with_params(4.0, b_val, cap, affinity_share=2)
                np_out, jax_out, g_b = eval_bound(state, p)
                saved[(cap, b_val)] = np_out
                for net_v, fwd_v, rev_v in (np_out, jax_out):
                    assert all(math.isfinite(v) for v in (net_v, fwd_v, rev_v))
                    assert fwd_v == pytest.approx(exact_fwd, rel=1e-12)
                    assert rev_v == pytest.approx(exact_rev, rel=1e-12)
                    if b_val == 4.00:
                        assert net_v == 0.0
                    else:
                        assert net_v == pytest.approx(exact_net, rel=1e-12)
                assert np.all(np.isfinite(g_b))
                assert float(g_b[0, 0]) == pytest.approx(+cap / (2.0 * math.sqrt(4.0)), rel=1e-12)
                assert float(g_b[1, 0]) == pytest.approx(-cap / (2.0 * math.sqrt(b_val)), rel=1e-12)

        # Halving-capacity linearity control at B = 3.96 and B = 4.04:
        for b_val in (3.96, 4.04):
            r_full, f_full, rv_full = saved[(1e308, b_val)]
            r_half, f_half, rv_half = saved[(5e307, b_val)]
            assert r_full == pytest.approx(2.0 * r_half, rel=1e-12)
            assert f_full == pytest.approx(2.0 * f_half, rel=1e-12)
            assert rv_full == pytest.approx(2.0 * rv_half, rel=1e-12)

        # Exact JAX autodiff equilibrium slope dJ/dB = -1/m, dJ/dA = +1/m for every share m=1..8:
        for m_share in range(1, species_reactions.MAX_AFFINITY_SHARE + 1):
            _, _, g_m = eval_bound(*with_params(1.0, 1.0, 1.0, affinity_share=m_share))
            assert float(g_m[0, 0]) == pytest.approx(+1.0 / m_share, rel=1e-14)
            assert float(g_m[1, 0]) == pytest.approx(-1.0 / m_share, rel=1e-14)

        # Extreme ps_y signs with log_scale > 700: tiny |ps_y| = 0.5e-300 and large |ps_y| = 1000.
        for mu_b, expected in ((-1e-300, 1e8), (1e-300, -1e8)):
            np_out, jax_out, _ = eval_bound(*with_params(4.0, 4.0, 1e308, mu_b=mu_b))
            assert np_out[0] == pytest.approx(expected, rel=1e-12)
            assert jax_out[0] == pytest.approx(expected, rel=1e-12)
        for mu_b, cap, expected in (
            (-2000.0, 1e306, 1e306),
            (2000.0, math.exp(703.0 - 1000.0), -math.exp(703.0)),
        ):
            np_out, jax_out, _ = eval_bound(*with_params(1.0, 1.0, cap, mu_b=mu_b))
            assert np_out[0] == pytest.approx(expected, rel=1e-12)
            assert jax_out[0] == pytest.approx(expected, rel=1e-12)

        # Sibling guards: (E1) MM V_max=1e200, c_S=1e200, K_M=1 -> 1e200 (not +Inf);
        # (E2/E3) disabled ideal_passive & driven at c=1e200, alpha=2 -> rate=0, finite affinity.
        raw_sib = rfx.species_world(("A", "B"), faces=False, dt=1e-2, end=1e-2)
        raw_sib["model"]["cells"][0]["volume_pL"] = 1.0
        raw_sib["model"]["cells"][0]["initial_amount_fmol"]["A"] = 1e200
        raw_sib["model"]["cells"][0]["initial_amount_fmol"]["B"] = 2e200
        listed_sib = [
            rfx.species("A", moieties={"m": 1}, mu=0.0),
            rfx.species("B", moieties={"m": 1}, mu=0.0),
        ]
        rxns_sib = [
            {
                "id": "ps_ref",
                "sites": {"cells": ["cell_0"]},
                "reactants": {"A": 1},
                "products": {"B": 1},
                "law": species_reactions.PASSIVE_SATURABLE_LAW,
                "catalyst": None,
                "max_rate_mM_per_s": 1.0,
                "saturation_mM": {"A": 1.0, "B": 1.0},
                "denominator": "common_modular",
                "affinity_share": 1,
                "factors": [],
            },
            {
                "id": "mm_big",
                "sites": {"cells": ["cell_0"]},
                "reactants": {"A": 1},
                "products": {"B": 1},
                "law": species_reactions.MICHAELIS_MENTEN,
                "catalyst": None,
                "max_rate_mM_per_s": 1e200,
                "saturation_mM": 1.0,
                "factors": [],
            },
            {
                "id": "ideal_hi",
                "sites": {"cells": ["cell_0"]},
                "reactants": {"A": 2},
                "products": {"B": 2},
                "law": species_reactions.PASSIVE_LAW,
                "forward_rate_per_s": 1.0,
                "factors": [],
            },
            {
                "id": "driven_hi",
                "sites": {"cells": ["cell_0"]},
                "reactants": {"A": 2},
                "products": {"B": 2},
                "law": species_reactions.MASS_ACTION,
                "rate_constant": 1.0,
                "factors": [],
            },
        ]
        spec_sib = parse_spec(
            rfx.with_reactions(
                raw_sib,
                listed_sib,
                rxns_sib,
                [(r["id"], None, [(0.0, 1.0)]) for r in rxns_sib],
                c0=1.0,
            )
        )
        st_sib, p_sib = get_model(spec_sib.model).initial_values(spec_sib)
        n_sib = species_reactions.node_amounts(st_sib, p_sib, xp=np)
        net_on = species_reactions._extended_network(p_sib, np.array([1.0, 1.0, 0.0, 0.0]), xp=np)
        r_sib, (f_sib, rv_sib) = species_reactions._extended_route_rates(
            n_sib, net_on, p_sib, xp=np, include_consumption=False
        )
        assert float(r_sib.rate[1]) == pytest.approx(1e200, rel=1e-12)
        assert float(r_sib.rate[2]) == 0.0 and float(r_sib.rate[3]) == 0.0
        assert float(f_sib[2]) == 0.0 and float(rv_sib[2]) == 0.0 and float(f_sib[3]) == 0.0
        assert float(r_sib.affinity[2]) == pytest.approx(-2.0 * math.log(2.0), rel=1e-12)

def test_driven_only_large_delta_mu_masks_passive_exponentials(bound):
    """Driven routes (mass_action, michaelis_menten at +/-1400 RT) and switched-off passive routes
    (multiplier == 0 at +1400 RT or extreme log(a), both idle and co-located with an active driven
    route) must mask passive exponentials so observe, half_step, stage_report, and compiled CPU
    JAX (+ grad) emit zero RuntimeWarnings, keep finite readouts/affinities, preserve passive
    m == 0 affinities bit-for-bit, and match an identical delta_mu_RT == 0 control bitwise on
    conserved stocks and extents."""
    import jax
    import jax.numpy as jnp

    from cells.laws.reactions.mass_action import reversible_flux_entries

    jax.config.update("jax_enable_x64", True)

    def make_network(
        reactions, controls, *, mu_p=1400.0, c0=1.0, extra=("P",), species=None, profile=None
    ):
        sp = (
            [
                rfx.species("S", moieties={"m": 1}, mu=0.0),
                rfx.species("P", moieties={"m": 1}, mu=float(mu_p)),
            ]
            if species is None
            else species
        )
        prof = dict(S=dict(cell_0=1.0), P=dict(cell_0=1.0)) if profile is None else profile
        raw = rfx.face_free_network(
            extra,
            sp,
            reactions,
            controls,
            profile=prof,
            end=0.01,
            dt=0.001,
            c0=c0,
        )
        spec = parse_spec(raw)
        model = get_model(spec.model)
        state, p = model.initial_values(spec)
        return spec, model, model.operators[0], state, p

    def make_driven(mu_p):
        return make_network(
            [rfx.mass_action("drive", {"cells": ["cell_0"]}, {"S": 1}, {"P": 1}, 1.0)],
            rfx.always(["drive"]),
            mu_p=mu_p,
        )

    spec_hi, model, op, state, p_hi = make_driven(1400.0)
    spec_lo, _, _, _, p_lo = make_driven(-1400.0)
    spec_0, _, _, _, p_0 = make_driven(0.0)
    p_hi_k0 = p_hi._replace(reaction_rate_constant=np.array([0.0], dtype=np.float64))
    p_lo_k0 = p_lo._replace(reaction_rate_constant=np.array([0.0], dtype=np.float64))
    h = 0.0005
    ctrl_on = control(p_hi, [1.0])
    ctrl_off = control(p_hi, [0.0])

    # Co-located switched-off passive + active driven network (also backs the single JAX compile).
    spec_mix, model_mix, op_mix, st_mix, p_mix = make_network(
        [
            rfx.passive("rev_off", {"cells": ["cell_0"]}, {"S": 1}, {"P": 1}, 1.0),
            rfx.mass_action("drive_on", {"cells": ["cell_0"]}, {"S": 1}, {"P": 1}, 1.0),
        ],
        [("rev_off", None, [(0.0, 0.0)]), ("drive_on", None, [(0.0, 1.0)])],
        mu_p=1400.0,
    )
    st_mix_j = type(st_mix)(*(jnp.asarray(v) for v in st_mix))
    p_mix_j = type(p_mix)(*(jnp.asarray(v) for v in p_mix))

    @jax.jit
    def eval_jax(mu_rt, rate_k, mult_j, law):
        pj = p_mix_j._replace(
            reaction_standard_mu_RT=mu_rt,
            reaction_rate_constant=rate_k,
            reaction_route_law=law,
        )
        net_j = species_reactions.network(pj, mult_j, xp=jnp)
        n_j = species_reactions.node_amounts(st_mix_j, pj, xp=jnp)

        def rate_and_aff(amt):
            r = species_reactions.route_rates(amt, net_j, pj, xp=jnp)
            return jnp.sum(r.rate), (r.rate, r.affinity)

        (_, (rates_j, affs_j)), grad_n = jax.value_and_grad(rate_and_aff, has_aux=True)(n_j)
        st_next, ok = op_mix.half_step(
            st_mix_j, h, SimpleNamespace(reaction_multiplier=mult_j), pj, xp=jnp
        )
        return (
            st_next.amount_increment,
            st_next.reaction_extent_fmol,
            st_next.reaction_standard_energy_pJ,
            st_next.reaction_work_pJ,
            ok,
            rates_j,
            affs_j,
            grad_n,
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # 1. Host NumPy: driven-only mass_action at delta_mu_RT = +1400 and -1400 vs 0 control.
        obs_0 = op.observe({}, state, ctrl_on, p_0, None, model, spec_0)
        st_0, ok_0 = op.half_step(state, h, ctrl_on, p_0, xp=np)
        assert bool(ok_0)
        for spec_c, p_c, p_k0 in ((spec_hi, p_hi, p_hi_k0), (spec_lo, p_lo, p_lo_k0)):
            obs_c = op.observe({}, state, ctrl_on, p_c, None, model, spec_c)
            assert np.all(np.isfinite(obs_c["reaction_rate_fmol_per_s"]))
            assert np.all(np.isfinite(obs_c["reaction_affinity_RT"]))
            assert float(obs_c["reaction_affinity_RT"][0]) == 0.0
            assert bits(obs_c["reaction_rate_fmol_per_s"]) == bits(
                obs_0["reaction_rate_fmol_per_s"]
            )
            assert bits(obs_c["reaction_affinity_RT"]) == bits(obs_0["reaction_affinity_RT"])

            st_c, ok_c = op.half_step(state, h, ctrl_on, p_c, xp=np)
            assert bool(ok_c)
            for field in (
                "amount_increment",
                "reaction_extent_fmol",
                "reaction_produced_fmol",
                "reaction_consumed_fmol",
            ):
                assert bits(getattr(st_c, field)) == bits(getattr(st_0, field)), field
            assert math.isfinite(float(st_c.reaction_standard_energy_pJ[0]))
            assert math.isfinite(float(st_c.reaction_work_pJ[0]))
            bal = model.balances(st_c, p_c)
            for ledger in ("local", "outside", "total"):
                assert float(np.max(np.abs(bal[ledger]))) == 0.0, ledger
            model.check_values(st_c, spec_c, steps=[1])

            rep_c = species_reactions.stage_report(state, ctrl_on, p_c, 2 * h)
            assert rep_c["admitted"] and rep_c["valid"]

            # Zero-rate and zero-multiplier driven routes (0 * inf = NaN without guard).
            for p_case, ctrl_case in ((p_k0, ctrl_on), (p_c, ctrl_off)):
                obs_z = op.observe({}, state, ctrl_case, p_case, None, model, spec_c)
                assert float(obs_z["reaction_rate_fmol_per_s"][0]) == 0.0
                assert float(obs_z["reaction_affinity_RT"][0]) == 0.0
                st_z, ok_z = op.half_step(state, h, ctrl_case, p_case, xp=np)
                assert bool(ok_z)
                assert float(st_z.reaction_extent_fmol[0]) == 0.0
                assert bits(st_z.amount_increment) == bits(state.amount_increment)

        # 2. Host NumPy: driven-only michaelis_menten at +/-1400 RT vs 0 control (zero extra JIT).
        def make_mm(mu_p):
            return make_network(
                [
                    rfx.michaelis_menten(
                        "mm_plain", {"cells": ["cell_0"]}, "S", {"P": 1}, 1.0, 0.5, catalyst=None
                    ),
                    rfx.michaelis_menten(
                        "mm_cat", {"outside": ["ecs_0"]}, "S", {"P": 1}, 1.2, 0.5, catalyst="E"
                    ),
                ],
                rfx.always(["mm_plain", "mm_cat"]),
                extra=("P", "E"),
                species=[
                    rfx.species("S", moieties={"m": 1}, mu=0.0),
                    rfx.species("P", moieties={"m": 1}, mu=float(mu_p)),
                    rfx.species("E", moieties={"e": 1}, mu=0.0),
                ],
                profile=dict(
                    S=dict(cell_0=1.0, ecs_0=0.8),
                    P=dict(cell_0=1.0, ecs_0=0.7),
                    E=dict(cell_0=0.5, ecs_0=0.5),
                ),
            )

        spec_mm0, model_mm, op_mm, st_mm, p_mm0 = make_mm(0.0)
        ctrl_mm = control(p_mm0, [1.0, 1.0])
        obs_mm0 = op_mm.observe({}, st_mm, ctrl_mm, p_mm0, None, model_mm, spec_mm0)
        st_mm0, ok_mm0 = op_mm.half_step(st_mm, h, ctrl_mm, p_mm0, xp=np)
        assert bool(ok_mm0)
        for mu_mm in (1400.0, -1400.0):
            spec_mm, _, _, _, p_mm = make_mm(mu_mm)
            obs_mm = op_mm.observe({}, st_mm, ctrl_mm, p_mm, None, model_mm, spec_mm)
            assert np.all(np.isfinite(obs_mm["reaction_rate_fmol_per_s"]))
            assert np.all(obs_mm["reaction_affinity_RT"] == 0.0)
            assert bits(obs_mm["reaction_rate_fmol_per_s"]) == bits(
                obs_mm0["reaction_rate_fmol_per_s"]
            )
            st_mm_next, ok_mm = op_mm.half_step(st_mm, h, ctrl_mm, p_mm, xp=np)
            assert bool(ok_mm)
            for field in (
                "amount_increment",
                "extracellular_amount_increment",
                "reaction_extent_fmol",
            ):
                assert bits(getattr(st_mm_next, field)) == bits(getattr(st_mm0, field)), field
            bal_mm = model_mm.balances(st_mm_next, p_mm)
            for ledger in ("local", "outside", "total"):
                assert float(np.max(np.abs(bal_mm[ledger]))) == 0.0, ledger
            model_mm.check_values(st_mm_next, spec_mm, steps=[1])
            rep_mm = species_reactions.stage_report(st_mm, ctrl_mm, p_mm, 2 * h)
            assert rep_mm["admitted"] and rep_mm["valid"]

        # 3. Host NumPy: switched-off passive (m == 0) at +1400 RT and extreme log(a), idle and
        #    co-located with an active driven route.
        for mu_p, c0, stoich, expected_aff in (
            (1400.0, 1.0, 1, -1400.0),
            (0.0, 1e-120, 3, 0.0),
        ):
            spec_poff, model_poff, op_poff, st_poff, p_poff = make_network(
                [rfx.passive("rev_off", {"cells": ["cell_0"]}, {"S": stoich}, {"P": stoich}, 1.0)],
                [("rev_off", None, [(0.0, 0.0)])],
                mu_p=mu_p,
                c0=c0,
            )
            ctrl_poff = control(p_poff, [0.0])
            obs_poff = op_poff.observe({}, st_poff, ctrl_poff, p_poff, None, model_poff, spec_poff)
            assert float(obs_poff["reaction_rate_fmol_per_s"][0]) == 0.0
            assert float(obs_poff["reaction_affinity_RT"][0]) == expected_aff
            # D136 bitwise idleness (planted -0.0 kept).
            planted_inc = st_poff.amount_increment.copy()
            planted_inc[row(spec_poff, "S"), 0] = -0.0
            planted_work = st_poff.reaction_work_pJ.copy()
            planted_work[0] = -0.0
            st_planted = st_poff._replace(
                amount_increment=planted_inc, reaction_work_pJ=planted_work
            )
            st_poff_next, ok_poff = op_poff.half_step(st_planted, h, ctrl_poff, p_poff, xp=np)
            assert bool(ok_poff)
            for a, b in zip(st_poff_next, st_planted, strict=True):
                assert bits(a) == bits(b)
            rep_poff = species_reactions.stage_report(st_poff, ctrl_poff, p_poff, 2 * h)
            assert rep_poff["admitted"] and rep_poff["valid"] and rep_poff["max_hL"] == 0.0

        # Co-located switched-off passive (m == 0, dmu = +1400) + active driven route (m == 1).
        ctrl_mix = control(p_mix, [0.0, 1.0])
        obs_mix = op_mix.observe({}, st_mix, ctrl_mix, p_mix, None, model_mix, spec_mix)
        assert float(obs_mix["reaction_rate_fmol_per_s"][0]) == 0.0
        assert float(obs_mix["reaction_affinity_RT"][0]) == -1400.0
        assert bits(obs_mix["reaction_rate_fmol_per_s"][1]) == bits(
            obs_0["reaction_rate_fmol_per_s"][0]
        )
        assert float(obs_mix["reaction_affinity_RT"][1]) == 0.0
        st_mix_next, ok_mix = op_mix.half_step(st_mix, h, ctrl_mix, p_mix, xp=np)
        assert bool(ok_mix)
        assert float(st_mix_next.reaction_extent_fmol[0]) == 0.0
        assert bits(st_mix_next.reaction_extent_fmol[1]) == bits(st_0.reaction_extent_fmol[0])
        assert bits(st_mix_next.amount_increment) == bits(st_0.amount_increment)
        assert math.isfinite(float(st_mix_next.reaction_standard_energy_pJ[0]))
        assert math.isfinite(float(st_mix_next.reaction_work_pJ[0]))
        bal_mix = model_mix.balances(st_mix_next, p_mix)
        for ledger in ("local", "outside", "total"):
            assert float(np.max(np.abs(bal_mix[ledger]))) == 0.0, ledger
        model_mix.check_values(st_mix_next, spec_mix, steps=[1])
        rep_mix = species_reactions.stage_report(st_mix, ctrl_mix, p_mix, 2 * h)
        assert rep_mix["admitted"] and rep_mix["valid"]

        # 4. Compiled CPU JAX (single compile, dynamic law/mu/k/m): driven-only (+/-1400, k=0, m=0),
        #    idle switched-off passive (+1400), and co-located switched-off passive + active driven.
        mu_hi_j = jnp.array([0.0, 1400.0], dtype=jnp.float64)
        mu_lo_j = jnp.array([0.0, -1400.0], dtype=jnp.float64)
        mu_0_j = jnp.array([0.0, 0.0], dtype=jnp.float64)
        k11_j = jnp.array([1.0, 1.0], dtype=jnp.float64)
        k00_j = jnp.array([0.0, 0.0], dtype=jnp.float64)
        m10_j = jnp.array([1.0, 0.0], dtype=jnp.float64)
        m01_j = jnp.array([0.0, 1.0], dtype=jnp.float64)
        m00_j = jnp.array([0.0, 0.0], dtype=jnp.float64)
        law_dd_j = jnp.array(
            [species_reactions.DRIVEN_MASS_ACTION, species_reactions.DRIVEN_MASS_ACTION],
            dtype=jnp.int64,
        )
        law_pd_j = jnp.array(
            [species_reactions.PASSIVE, species_reactions.DRIVEN_MASS_ACTION], dtype=jnp.int64
        )

        # Driven-only +1400 and -1400 vs 0 control.
        inc_0, ext_0, _, _, ok_j0, r_j0, a_j0, g_j0 = eval_jax(mu_0_j, k11_j, m10_j, law_dd_j)
        assert bool(ok_j0)
        for mu_j in (mu_hi_j, mu_lo_j):
            inc_d, ext_d, std_d, wrk_d, ok_jd, r_jd, a_jd, g_jd = eval_jax(
                mu_j, k11_j, m10_j, law_dd_j
            )
            assert bool(ok_jd)
            assert np.all(np.isfinite(np.asarray(r_jd))) and np.all(np.asarray(a_jd) == 0.0)
            assert math.isfinite(float(std_d[0])) and math.isfinite(float(wrk_d[0]))
            assert bits(r_jd) == bits(r_j0) and bits(a_jd) == bits(a_j0)
            assert bits(inc_d) == bits(inc_0) and bits(ext_d) == bits(ext_0)
            assert np.all(np.isfinite(np.asarray(g_jd))) and bits(g_jd) == bits(g_j0)

        # Driven-only zero-rate and zero-multiplier at +1400 RT.
        for k_case, m_case in ((k00_j, m10_j), (k11_j, m00_j)):
            inc_z, ext_z, _, _, ok_jz, r_jz, a_jz, g_jz = eval_jax(
                mu_hi_j, k_case, m_case, law_dd_j
            )
            assert bool(ok_jz)
            assert np.all(np.asarray(r_jz) == 0.0) and np.all(np.asarray(a_jz) == 0.0)
            assert np.all(np.asarray(ext_z) == 0.0) and bits(inc_z) == bits(st_mix.amount_increment)
            assert np.all(np.isfinite(np.asarray(g_jz))) and np.all(np.asarray(g_jz) == 0.0)

        # Switched-off passive idle at +1400 RT (m == [0, 0]).
        inc_pi, ext_pi, std_pi, wrk_pi, ok_pi, r_pi, a_pi, g_pi = eval_jax(
            mu_hi_j, k11_j, m00_j, law_pd_j
        )
        assert bool(ok_pi)
        assert np.all(np.asarray(r_pi) == 0.0) and bool(np.signbit(float(r_pi[0])))
        assert float(a_pi[0]) == -1400.0 and float(a_pi[1]) == 0.0
        assert np.all(np.asarray(ext_pi) == 0.0) and bits(inc_pi) == bits(st_mix.amount_increment)
        assert float(std_pi[0]) == 0.0 and float(wrk_pi[0]) == 0.0
        assert np.all(np.isfinite(np.asarray(g_pi))) and np.all(np.asarray(g_pi) == 0.0)

        # Explicit k_passive == 0.0 with m == 1.0 at +1400 RT (host + compiled JAX, -0.0 parity).
        p_mix_k0 = p_mix._replace(reaction_rate_constant=np.array([0.0, 1.0], dtype=np.float64))
        n_mix_np = species_reactions.node_amounts(st_mix, p_mix_k0, xp=np)
        r_pk0_np = species_reactions.route_rates(
            n_mix_np,
            species_reactions.network(p_mix_k0, np.array([1.0, 0.0]), xp=np),
            p_mix_k0,
            xp=np,
        )
        assert float(r_pk0_np.rate[0]) == 0.0 and bool(np.signbit(float(r_pk0_np.rate[0])))
        assert float(r_pk0_np.affinity[0]) == -1400.0
        st_pk0, ok_pk0 = op_mix.half_step(st_mix, h, control(p_mix_k0, [1.0, 0.0]), p_mix_k0, xp=np)
        assert bool(ok_pk0) and float(st_pk0.reaction_extent_fmol[0]) == 0.0
        _, ext_pk0_j, _, _, ok_pk0_j, r_pk0_j, a_pk0_j, g_pk0_j = eval_jax(
            mu_hi_j, jnp.array([0.0, 1.0], dtype=jnp.float64), m10_j, law_pd_j
        )
        assert bool(ok_pk0_j) and float(ext_pk0_j[0]) == 0.0
        assert float(r_pk0_j[0]) == 0.0 and bool(np.signbit(float(r_pk0_j[0])))
        assert float(a_pk0_j[0]) == -1400.0
        assert np.all(np.isfinite(np.asarray(g_pk0_j))) and np.all(np.asarray(g_pk0_j) == 0.0)

        # Active passive whose k_passive * multiplier underflows float64 (1e-200 * 1e-200 == 0.0)
        # while dmu0 = 400 * ln(10) gives representable reverse flux -1.0 fmol/s (log-space), and
        # unrepresentable overflow at dmu0 = 2000 fails closed cleanly with 0 warnings (host + JAX).
        dmu_400 = 400.0 * math.log(10.0)
        p_uf = p_mix._replace(
            reaction_standard_mu_RT=np.array([0.0, dmu_400], dtype=np.float64),
            reaction_rate_constant=np.array([1e-200, 1.0], dtype=np.float64),
        )
        m_uf = np.array([1e-200, 0.0], dtype=np.float64)
        net_uf = species_reactions.network(p_uf, m_uf, xp=np)
        assert float(net_uf.passive_scale[0]) == 0.0  # Float64 product underflow.
        r_uf, (f_uf, rv_uf) = species_reactions.route_rates(
            n_mix_np, net_uf, p_uf, xp=np, one_way=True
        )
        assert float(r_uf.rate[0]) == pytest.approx(-1.0, rel=1e-12)
        assert float(f_uf[0]) == 0.0 and float(rv_uf[0]) == pytest.approx(1.0, rel=1e-12)
        st_uf, ok_uf = op_mix.half_step(st_mix, h, control(p_uf, m_uf), p_uf, xp=np)
        assert bool(ok_uf)
        expected_ext_uf = -h * (1.0 - 0.5 * h + h * h / 6.0)
        assert float(st_uf.reaction_extent_fmol[0]) == pytest.approx(expected_ext_uf, rel=1e-12)
        bal_uf = model_mix.balances(st_uf, p_uf)
        for ledger in ("local", "outside", "total"):
            assert float(np.max(np.abs(bal_uf[ledger]))) == 0.0, ledger
        assert abs(float(bal_uf["energy"])) <= 1e-12
        _, ext_uf_j, _, _, ok_uf_j, r_uf_j, _, g_uf_j = eval_jax(
            jnp.array([0.0, dmu_400], dtype=jnp.float64),
            jnp.array([1e-200, 1.0], dtype=jnp.float64),
            jnp.array([1e-200, 0.0], dtype=jnp.float64),
            law_pd_j,
        )
        assert bool(ok_uf_j)
        assert float(r_uf_j[0]) == pytest.approx(-1.0, rel=1e-12)
        assert float(ext_uf_j[0]) == pytest.approx(expected_ext_uf, rel=1e-12)
        assert np.all(np.isfinite(np.asarray(g_uf_j)))

        p_ov = p_uf._replace(reaction_standard_mu_RT=np.array([0.0, 2000.0], dtype=np.float64))
        _, ok_ov = op_mix.half_step(st_mix, h, control(p_ov, m_uf), p_ov, xp=np)
        assert not bool(ok_ov)
        _, _, _, _, ok_ov_j, _, _, _ = eval_jax(
            jnp.array([0.0, 2000.0], dtype=jnp.float64),
            jnp.array([1e-200, 1.0], dtype=jnp.float64),
            jnp.array([1e-200, 0.0], dtype=jnp.float64),
            law_pd_j,
        )
        assert not bool(ok_ov_j)

        # ExtendedLocalSpeciesReactions shares the same log-space underflow & overflow handling
        # (including dmu0 = 200*ln(10) where |rev_log| <= 700 yet passive_scale == 0.0).
        _, _, _, st_uf_e, p_uf_e = make_network(
            [
                rfx.passive("rev_id", {"cells": ["cell_0"]}, {"S": 1}, {"P": 1}, 1e-200),
                {
                    "id": "rev_ps",
                    "sites": {"cells": ["cell_0"]},
                    "reactants": {"S": 1},
                    "products": {"P": 1},
                    "law": species_reactions.PASSIVE_SATURABLE_LAW,
                    "catalyst": None,
                    "max_rate_mM_per_s": 1e-200,
                    "saturation_mM": {},
                    "denominator": "common_modular",
                    "affinity_share": 1,
                    "factors": [],
                },
            ],
            [("rev_id", None, [(0.0, 1e-200)]), ("rev_ps", None, [(0.0, 1e-200)])],
            mu_p=dmu_400,
        )
        n_uf_e = species_reactions.node_amounts(st_uf_e, p_uf_e, xp=np)
        m_uf_e = np.array([1e-200, 1e-200], dtype=np.float64)
        for dmu_e, expected_r in ((dmu_400, -1.0), (200.0 * math.log(10.0), -1e-200)):
            pe = p_uf_e._replace(
                reaction_standard_mu_RT=np.array([0.0, dmu_e], dtype=np.float64),
                reaction_route_gamma0=np.array([0.0, dmu_e], dtype=np.float64),
            )
            re_out, _ = species_reactions._extended_route_rates(
                n_uf_e, species_reactions._extended_network(pe, m_uf_e, xp=np), pe, xp=np
            )
            assert float(re_out.rate[0]) == pytest.approx(expected_r, rel=1e-12)
            assert float(re_out.rate[1]) == pytest.approx(expected_r, rel=1e-12)

        # Switched-off passive (+1400 RT, m == 0) co-located with active driven route (m == 1).
        inc_m0, ext_m0, _, _, ok_m0, r_m0, a_m0, g_m0 = eval_jax(mu_0_j, k11_j, m01_j, law_pd_j)
        inc_mh, ext_mh, std_mh, wrk_mh, ok_mh, r_mh, a_mh, g_mh = eval_jax(
            mu_hi_j, k11_j, m01_j, law_pd_j
        )
        assert bool(ok_m0) and bool(ok_mh)
        assert float(r_mh[0]) == 0.0 and float(a_mh[0]) == -1400.0 and float(a_mh[1]) == 0.0
        assert float(ext_mh[0]) == 0.0
        assert bits(r_mh[1]) == bits(r_m0[1]) and bits(ext_mh[1]) == bits(ext_m0[1])
        assert bits(inc_mh) == bits(inc_m0)
        assert math.isfinite(float(std_mh[0])) and math.isfinite(float(wrk_mh[0]))
        assert np.all(np.isfinite(np.asarray(g_mh))) and bits(g_mh) == bits(g_m0)

        # 5. Passive route with multiplier == 0 keeps reaction_affinity_RT intact in observe.
        spec_b, model_b, op_b, st_b, p_b = bound
        obs_b_on = op_b.observe({}, st_b, control(p_b, np.ones(5)), p_b, None, model_b, spec_b)
        obs_b_off = op_b.observe({}, st_b, control(p_b, np.zeros(5)), p_b, None, model_b, spec_b)
        assert float(obs_b_off["reaction_rate_fmol_per_s"][0]) == 0.0
        assert float(obs_b_off["reaction_affinity_RT"][0]) != 0.0
        assert bits(obs_b_off["reaction_affinity_RT"][0]) == bits(
            obs_b_on["reaction_affinity_RT"][0]
        )

    # 6. Non-vacuous planted unmasked check: calling reversible_flux_entries unmasked overflows exp.
    net_hi = species_reactions.network(p_hi, np.array([1.0]), xp=np)
    n_hi = species_reactions.node_amounts(state, p_hi, xp=np)
    unmasked_log_a = np.log(
        n_hi[net_hi.entry_row, net_hi.node[:, None]]
        / (net_hi.route_volume * p_hi.reaction_standard_concentration_mM)[:, None]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(RuntimeWarning, match="overflow encountered in exp"):
            reversible_flux_entries(
                unmasked_log_a,
                net_hi.entry_alpha,
                net_hi.entry_beta,
                net_hi.delta_mu_RT,
                net_hi.passive_scale,
                xp=np,
            )

def test_passive_mixed_heat_sign_and_equilibrium_autodiff():
    """Regressions for Findings 4, 10, 11 (extreme edge blockers) & 12 on classic and FR-89
    reactions:
    (1) On the 4-species mixed passive+driven counterexample where nonreversing == True yet raw
        endpoint share < 0, the FIRST half-step books non-negative stage quadrature (never negative
        share), checked directly on route_heat independently of full-step energy closure;
    (2) On S <-> P with unit amounts and rates (h = 0.05 s), jax.grad of the half-step extent wrt
        initial S matches centered finite differences and the exact 3rd-order SSPRK(3,3) tangent
        h * (1 - h + 2/3 h^2) = 0.04758333333 at exact equilibrium (S == P, flux == 0.0) and on
        both sides (S < P, S > P);
    (3) Under warnings.simplefilter("error"): Finding 10 intermediate subnormal underflow in
        _safe_scale_product (m = 1e-200, k = 1e200, c0 = 3e-124 mM and all 24 factor permutations +
        signed/overflow recovery) matches exact rate 1.0 and half-step extent 0.047583333333 on
        NumPy and compiled CPU JAX (finite exact jax.grad wrt (S, P, k, m)) across classic and
        FR-89 (common_modular & independent); plus compiled CPU JAX value_and_grad on log-space
        2S <-> P equilibrium (S = 1e200, P = 1, k = m = 1e-200, dmu0 = 400*ln(10) -> (2e-200, -1)),
        FR-89 half_step/stage_report at dmu0 = 2000 / -400*ln(10), both-inf fluxes for all three
        affinity signs (+ scale-product overflow), classic passive masking of driven exp/multiply
        (V = 1e-200, S = k = 1e200), and divided_potential extreme-activity steps (S = 1e-200,
        P = 1e200)."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    cell = {"cells": ["cell_0"]}

    # --- Finding 4: classic LocalSpeciesReactions 4-species mixed passive+driven counterexample ---
    names = ("A", "B", "C", "D")
    n0 = [0.2040836628907579, 0.2641417585238525, 0.0599052425476627, 18.3039462501608]
    q_mat = [
        [-0.0877650964586264, 0.1382447307581076, 0.20802501486099645, 0.04865943922441259],
        [0.018003132974609475, -0.3414044407634149, 0.25968913819404515, 0.08282119448951432],
        [0.04260440815372779, 0.11073818621476413, -0.4835422910634544, 0.15958591271082495],
        [0.02715755533028914, 0.0924215237905432, 0.01582813800841282, -0.2910665464247518],
    ]
    raw4 = rfx.species_world(names, faces=False, dt=2.0, end=2.0)
    raw4["model"]["cells"][0]["volume_pL"] = 1.0
    for s_name, amt in zip(names, n0, strict=True):
        raw4["model"]["cells"][0]["initial_amount_fmol"][s_name] = amt
    listed4 = [
        rfx.species("A", moieties={"u": 1}, mu=0.0),
        rfx.species("B", moieties={"u": 1}, mu=0.0),
        rfx.species("C", moieties={"u": 1}, mu=-3.15),
        rfx.species("D", moieties={"u": 1}, mu=0.0),
    ]
    rxns4 = [rfx.passive("passive_abcd", cell, {"A": 1, "B": 1}, {"C": 1, "D": 1}, 0.001)]
    for i in range(4):
        for j in range(4):
            if i != j:
                rxns4.append(
                    rfx.mass_action(
                        f"q_{j}_to_{i}", cell, {names[j]: 1}, {names[i]: 1}, q_mat[i][j]
                    )
                )
    raw4 = rfx.with_reactions(
        raw4, listed4, rxns4, [(r["id"], None, [(0.0, 1.0)]) for r in rxns4], c0=1.0
    )
    spec4 = parse_spec(raw4)
    model4 = get_model(spec4.model)
    assert type(model4.operators[0]) is species_reactions.LocalSpeciesReactions
    st4, p4 = model4.initial_values(spec4)
    m4 = np.ones(len(rxns4), dtype=np.float64)
    h4 = 1.0
    step4 = species_reactions.half_step_terms(st4, m4, h4, p4, xp=np)
    rt = float(1e-3 * species_reactions.R * p4.temperature)
    net4 = species_reactions.network(p4, m4, xp=np)
    n4 = species_reactions.node_amounts(st4, p4, xp=np)
    pot4 = species_reactions.divided_potential(n4, step4.dn, net4, xp=np)
    raw_share = float(
        -step4.extent[0] * np.sum(net4.entry_nu[0] * pot4[net4.entry_row[0], net4.node[0]])
    )
    quad4 = float(
        h4
        * rt
        * (
            step4.rates[0][0] * step4.affinities[0][0]
            + step4.rates[1][0] * step4.affinities[1][0]
            + 4.0 * step4.rates[2][0] * step4.affinities[2][0]
        )
        / 6.0
    )
    assert raw_share / rt == pytest.approx(-6.083023969e-6, rel=1e-6)
    assert quad4 / rt == pytest.approx(+8.276835388e-6, rel=1e-6)
    assert bool(step4.valid) and bool(step4.mixed[0]) and bool(step4.nonreversing[0])
    assert float(step4.route_heat[0]) >= 0.0
    assert float(step4.route_heat[0]) == pytest.approx(quad4, rel=1e-12)
    assert float(step4.heat[0]) == pytest.approx(quad4, rel=1e-12)
    assert float(step4.work[0] - step4.heat[0] - step4.free_energy[0]) == pytest.approx(
        0.0, abs=1e-14
    )

    # --- Finding 12: JAX autodiff of 1-route S <-> P half-step extent at equilibrium & sides ---
    raw12 = rfx.face_free_network(
        ("P",),
        [rfx.species("S", moieties={"m": 1}, mu=0.0), rfx.species("P", moieties={"m": 1}, mu=0.0)],
        [rfx.passive("eq", cell, {"S": 1}, {"P": 1}, 1.0)],
        [("eq", None, [(0.0, 1.0)])],
        profile=dict(S=dict(cell_0=1.0), P=dict(cell_0=1.0)),
        end=0.1,
        dt=0.1,
        c0=1.0,
    )
    spec12 = parse_spec(raw12)
    model12 = get_model(spec12.model)
    op12 = model12.operators[0]
    st12, p12 = model12.initial_values(spec12)
    st12_j = type(st12)(*(jnp.asarray(v) for v in st12))
    p12_j = type(p12)(*(jnp.asarray(v) for v in p12))
    s_row, p_row = row(spec12, "S"), row(spec12, "P")
    h12 = 0.05
    exact_tangent = h12 * (1.0 - h12 + (2.0 / 3.0) * h12 * h12)

    @jax.jit
    def eval_classic_jax(s0, p0, k0, m0, c0_val, s2, p2):
        def ext_and_rate(sv, pv, kv, mv):
            pj = p12_j._replace(
                amount_reference=p12_j.amount_reference.at[s_row, 0].set(sv).at[p_row, 0].set(pv),
                reaction_rate_constant=jnp.array([kv], dtype=jnp.float64),
                reaction_standard_concentration_mM=jnp.asarray(c0_val, dtype=jnp.float64),
            )
            mj = jnp.array([mv], dtype=jnp.float64)
            step = species_reactions.half_step_terms(st12_j, mj, h12, pj, xp=jnp)
            return step.extent[0], (step.rates[0][0], step.valid)

        def rate_2sp(sv, pv):
            pj = p_2j._replace(
                amount_reference=p_2j.amount_reference.at[s2_row, 0].set(sv).at[p2_row, 0].set(pv)
            )
            n = species_reactions.node_amounts(st_2j, pj, xp=jnp)
            net = species_reactions.network(pj, jnp.array([1e-200], dtype=jnp.float64), xp=jnp)
            return species_reactions.route_rates(n, net, pj, xp=jnp).rate[0]

        return (
            jax.value_and_grad(ext_and_rate, argnums=(0, 1, 2, 3), has_aux=True)(s0, p0, k0, m0),
            jax.value_and_grad(rate_2sp, argnums=(0, 1))(s2, p2),
        )

    @jax.jit
    def eval_safe_prod_jax(a, b, c, d):
        return jax.value_and_grad(
            lambda x0, x1, x2, x3: species_reactions._safe_scale_product(
                x0, x1, x2, x3, xp=jnp
            )[0],
            argnums=(0, 1, 2, 3),
        )(a, b, c, d)

    @jax.jit
    def eval_safe_prod2_jax(a, b):
        return jax.value_and_grad(
            lambda x0, x1: species_reactions._safe_scale_product(x0, x1, xp=jnp)[0],
            argnums=(0, 1),
        )(a, b)

    dmu_400 = 400.0 * math.log(10.0)
    raw_2sp = rfx.face_free_network(
        ("P",),
        [
            rfx.species("S", moieties={"m": 1}, mu=0.0),
            rfx.species("P", moieties={"m": 2}, mu=dmu_400),
        ],
        [rfx.passive("dim", cell, {"S": 2}, {"P": 1}, 1e-200)],
        [("dim", None, [(0.0, 1e-200)])],
        profile=dict(S=dict(cell_0=1e200), P=dict(cell_0=1.0)),
        end=0.1,
        dt=0.1,
        c0=1.0,
    )
    spec_2sp = parse_spec(raw_2sp)
    model_2sp = get_model(spec_2sp.model)
    op_2sp = model_2sp.operators[0]
    st_2sp, p_2sp = model_2sp.initial_values(spec_2sp)
    s2_row, p2_row = row(spec_2sp, "S"), row(spec_2sp, "P")
    st_2j = type(st_2sp)(*(jnp.asarray(v) for v in st_2sp))
    p_2j = type(p_2sp)(*(jnp.asarray(v) for v in p_2sp))

    eq_rate = species_reactions.route_rates(
        species_reactions.node_amounts(st12, p12, xp=np),
        species_reactions.network(p12, np.array([1.0]), xp=np),
        p12,
        xp=np,
    ).rate[0]
    assert float(eq_rate) == 0.0
    eps = 1e-6
    s2_eq, p2_eq = jnp.float64(1e200), jnp.float64(1.0)
    one_j = jnp.float64(1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for s_val in (0.8, 1.0, 1.2):
            ((ext_val, _), grads_12), (val_2sp, (gs_2sp, gp_2sp)) = eval_classic_jax(
                jnp.float64(s_val), one_j, one_j, one_j, one_j, s2_eq, p2_eq
            )
            ((ext_p, _), _), _ = eval_classic_jax(
                jnp.float64(s_val + eps), one_j, one_j, one_j, one_j, s2_eq, p2_eq
            )
            ((ext_m, _), _), _ = eval_classic_jax(
                jnp.float64(s_val - eps), one_j, one_j, one_j, one_j, s2_eq, p2_eq
            )
            fd = (float(ext_p) - float(ext_m)) / (2.0 * eps)
            grad_val = grads_12[0]
            if s_val == 1.0:
                assert float(ext_val) == 0.0
                # Blocker 3: log-space 2S <-> P equilibrium JAX AD (no driven-branch NaN poisoning).
                assert float(val_2sp) == 0.0
                assert float(gs_2sp) == pytest.approx(2e-200, rel=1e-12)
                assert float(gp_2sp) == pytest.approx(-1.0, rel=1e-12)
            assert abs(float(grad_val) - exact_tangent) < 1e-10
            assert abs(float(grad_val) - fd) < 1e-10

        # Finding 10: intermediate subnormal underflow in _safe_scale_product (m=1e-200, k=1e200,
        # c0=3e-124 mM) on NumPy + compiled CPU JAX (+ exact finite jax.grad wrt (S, P, k, m)),
        # all 24 permuted factor orders (forward + reverse-AD suffix guards), reverse-overflow
        # tuples, signed/ordinary zero preservation, and subnormal DAZ/FTZ NaN-free AD + parity.
        tiny_normal = species_reactions.TINY_NORMAL
        d_ext_d_alpha = h12 - 2.0 * h12 * h12 + 2.0 * h12 * h12 * h12
        for s_f10, exp_r10, exp_e10, exp_gk, exp_gm in (
            (2.0, 1.0, exact_tangent, d_ext_d_alpha * 1e-200, d_ext_d_alpha * 1e200),
            (1.0, 0.0, 0.0, 0.0, 0.0),
        ):
            ((ext_f10, (rate_f10, ok_f10)), g_f10), _ = eval_classic_jax(
                jnp.float64(s_f10),
                one_j,
                jnp.float64(1e200),
                jnp.float64(1e-200),
                jnp.float64(3e-124),
                s2_eq,
                p2_eq,
            )
            assert bool(ok_f10)
            assert float(rate_f10) == pytest.approx(exp_r10, rel=1e-12, abs=1e-15)
            assert float(ext_f10) == pytest.approx(exp_e10, rel=1e-12, abs=1e-15)
            assert all(math.isfinite(float(g)) for g in g_f10)
            assert float(g_f10[0]) == pytest.approx(+exact_tangent, rel=1e-10)
            assert float(g_f10[1]) == pytest.approx(-exact_tangent, rel=1e-10)
            if exp_gk == 0.0:
                assert float(g_f10[2]) == 0.0
                assert float(g_f10[3]) == 0.0
            else:
                assert float(g_f10[2]) == pytest.approx(exp_gk, rel=1e-10)
                assert float(g_f10[3]) == pytest.approx(exp_gm, rel=1e-10)

        # Classic half_step_terms subnormal m/k inputs: zero NaN grads on compiled CPU JAX.
        sub_below_tiny = math.nextafter(tiny_normal, 0.0)
        for k_sub, m_sub in (
            (1e200, 1e-308),
            (1e-308, 1e200),
            (1e200, 1e-315),
            (1.0, sub_below_tiny),
        ):
            ((ext_sub, (rate_sub, ok_sub)), g_sub), _ = eval_classic_jax(
                jnp.float64(2.0),
                one_j,
                jnp.float64(k_sub),
                jnp.float64(m_sub),
                one_j,
                s2_eq,
                p2_eq,
            )
            assert bool(ok_sub)
            assert float(rate_sub) == 0.0
            assert float(ext_sub) == 0.0
            assert all(math.isfinite(float(g)) and float(g) == 0.0 for g in g_sub)

        for perm in itertools.permutations((1e-200, 1.0, 3e-124, 1e200)):
            np_p = float(
                species_reactions._safe_scale_product(*(np.array([x]) for x in perm), xp=np)[0]
            )
            j_p, j_pg = eval_safe_prod_jax(*(jnp.array([x], dtype=jnp.float64) for x in perm))
            assert np_p == pytest.approx(3e-124, rel=1e-12)
            assert float(j_p) == pytest.approx(3e-124, rel=1e-12)
            for x_i, g_i in zip(perm, j_pg, strict=True):
                gf = float(g_i[0])
                assert math.isfinite(gf)
                exp_g = 3e-124 / x_i
                if exp_g >= tiny_normal:
                    assert gf == pytest.approx(exp_g, rel=1e-12)

        # Forward-safe / reverse-overflow tuples, signed/ordinary zeros, and sign recovery.
        for tup, exp_p, exp_grads in (
            ((-1e-200, 1.0, 3e-124, 1e200), -3e-124, (+3e76, -3e-124, -1.0, 0.0)),
            ((1e200, 1e200, 1e-200, 1e-200), 1.0, (1e-200, 1e-200, 1e200, 1e200)),
            ((1e-200, 1e-100, 1e200, 1e200), 1e100, (1e300, 1e200, 1e-100, 1e-100)),
            ((1.0, 1e-200, 1e200, 1e200), 1e200, (1e200, math.inf, 1.0, 1.0)),
            ((0.0, 2.0, 3.0, 4.0), 0.0, (24.0, 0.0, 0.0, 0.0)),
            ((0.0, 1e-200, 3e-124, 1e200), 0.0, (0.0, 0.0, 0.0, 0.0)),
            ((1e-308, 1e308, 1e-308, 1e308), 0.0, (0.0, 0.0, 0.0, 0.0)),
        ):
            np_p = float(
                species_reactions._safe_scale_product(*(np.array([x]) for x in tup), xp=np)[0]
            )
            j_p, j_pg = eval_safe_prod_jax(*(jnp.array([x], dtype=jnp.float64) for x in tup))
            assert np_p == pytest.approx(exp_p, rel=1e-12, abs=0.0)
            assert float(j_p) == pytest.approx(exp_p, rel=1e-12, abs=0.0)
            for gf_arr, eg in zip(j_pg, exp_grads, strict=True):
                gf = float(gf_arr[0])
                if math.isinf(eg):
                    assert math.isinf(gf) and math.copysign(1.0, gf) == math.copysign(1.0, eg)
                elif eg == 0.0:
                    assert gf == 0.0
                else:
                    assert gf == pytest.approx(eg, rel=1e-12)

        # Subnormal inputs & exact TINY_NORMAL / signed -0.0 boundaries: NP == JAX parity & no NaNs.
        for tup2, exp2, exp_g2, check_sign in (
            ((1e-308, 1e200), 0.0, (0.0, 0.0), False),
            ((1e-315, 1e200), 0.0, (0.0, 0.0), False),
            ((sub_below_tiny, 1.0), 0.0, (0.0, 0.0), False),
            ((1e-308, math.inf), math.nan, (0.0, 0.0), False),
            ((tiny_normal, 1.0), tiny_normal, (1.0, tiny_normal), False),
            ((-0.0, 2.0), -0.0, (2.0, 0.0), True),
        ):
            np_2 = float(
                species_reactions._safe_scale_product(*(np.array([x]) for x in tup2), xp=np)[0]
            )
            j_2, j_2g = eval_safe_prod2_jax(*(jnp.array([x], dtype=jnp.float64) for x in tup2))
            j_2f = float(j_2)
            if math.isnan(exp2):
                assert math.isnan(np_2) and math.isnan(j_2f)
            else:
                assert np_2 == pytest.approx(exp2, rel=1e-12, abs=0.0)
                assert j_2f == pytest.approx(exp2, rel=1e-12, abs=0.0)
                if check_sign:
                    assert math.copysign(1.0, np_2) == math.copysign(1.0, exp2)
                    assert math.copysign(1.0, j_2f) == math.copysign(1.0, exp2)
            for gf_arr, eg in zip(j_2g, exp_g2, strict=True):
                gf = float(gf_arr[0])
                assert math.isfinite(gf)
                if eg == 0.0:
                    assert gf == 0.0
                else:
                    assert gf == pytest.approx(eg, rel=1e-12)

        # Eager JAX under jax.debug_nans + jax.debug_infs: finite inputs never create eager inf/nan.
        with jax.debug_nans(True), jax.debug_infs(True):
            for dbg_tup, dbg_exp in (
                ((1.0, 2.0, 3.0), 6.0),
                ((-0.0, 2.0), -0.0),
                ((1e-200, 1.0, 3e-124, 1e200), 3e-124),
                ((-1e-200, 1.0, 3e-124, 1e200), -3e-124),
                ((1e-308, 1e200), 0.0),
            ):
                dbg_out = float(
                    species_reactions._safe_scale_product(
                        *(jnp.array([x], dtype=jnp.float64) for x in dbg_tup), xp=jnp
                    )[0]
                )
                assert dbg_out == pytest.approx(dbg_exp, rel=1e-12, abs=0.0)

    # --- Extreme edge regressions (Blockers 1-4 + scale overflow) under strict warnings ---
    def _ctrl(vals):
        return SimpleNamespace(reaction_multiplier=np.asarray(vals, dtype=np.float64))

    def _p12(s_amt, p_amt, k_val, dmu=0.0, vol=1.0, c0_val=1.0):
        amt_ref = p12.amount_reference.copy()
        amt_ref[s_row, 0] = s_amt
        amt_ref[p_row, 0] = p_amt
        return p12._replace(
            amount_reference=amt_ref,
            volume=np.array([vol], dtype=np.float64),
            reaction_rate_constant=np.array([k_val], dtype=np.float64),
            reaction_standard_mu_RT=np.array([0.0, dmu], dtype=np.float64),
            reaction_standard_concentration_mM=np.asarray(c0_val, dtype=np.float64),
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # Finding 10 (classic host NumPy): observe, half_step, stage_report, and ledgers at
        # m = 1e-200, k = 1e200, c0 = 3e-124 mM match compiled CPU JAX identically.
        p_f10 = _p12(2.0, 1.0, 1e200, c0_val=3e-124)
        ctrl_f10 = _ctrl([1e-200])
        obs_f10 = op12.observe({}, st12, ctrl_f10, p_f10, None, model12, spec12)
        assert float(obs_f10["reaction_rate_fmol_per_s"][0]) == pytest.approx(1.0, rel=1e-12)
        st_f10, ok_f10 = op12.half_step(st12, h12, ctrl_f10, p_f10, xp=np)
        assert bool(ok_f10)
        assert float(st_f10.reaction_extent_fmol[0]) == pytest.approx(exact_tangent, rel=1e-12)
        rep_f10 = species_reactions.stage_report(st12, ctrl_f10, p_f10, 2.0 * h12)
        assert rep_f10["admitted"] and rep_f10["valid"]
        bal_f10 = model12.balances(st_f10, p_f10)
        for ledger in ("local", "outside", "total"):
            assert float(np.max(np.abs(bal_f10[ledger]))) == 0.0, ledger
        assert abs(float(bal_f10["energy"])) <= 1e-12

        # Blocker 4 (classic): divided_potential x*x overflow guard on extreme activity step.
        p_ext_act = _p12(1e-200, 1e200, 1e-200)
        st_ea, ok_ea = op12.half_step(st12, h12, _ctrl([1.0]), p_ext_act, xp=np)
        assert bool(ok_ea)
        assert float(st_ea.amount_increment[s_row, 0]) == pytest.approx(0.05, rel=1e-12)
        assert float(st_ea.amount_increment[p_row, 0]) == pytest.approx(-0.05, rel=1e-12)

        # Blocker 2 (classic) + scale-product overflow guard: both_inf across all 3 affinity signs.
        for k_bi, m_bi in ((1e150, 1e100), (1e200, 1e200)):
            for s_bi, p_bi, exp_sign in (
                (2e200, 1e200, 1.0),
                (1e200, 2e200, -1.0),
                (1e200, 1e200, 0.0),
            ):
                p_bi_c = _p12(s_bi, p_bi, k_bi)
                net_bi = species_reactions.network(p_bi_c, np.array([m_bi]), xp=np)
                r_bi = species_reactions.route_rates(
                    species_reactions.node_amounts(st12, p_bi_c, xp=np), net_bi, p_bi_c, xp=np
                )
                _, ok_bi = op12.half_step(st12, h12, _ctrl([m_bi]), p_bi_c, xp=np)
                assert not bool(ok_bi)
                if exp_sign == 0.0:
                    assert float(r_bi.rate[0]) == 0.0
                else:
                    assert (
                        math.isinf(float(r_bi.rate[0])) and np.sign(float(r_bi.rate[0])) == exp_sign
                    )

        # Blocker 3 (classic host): mask driven catalysis_log/scale on passive routes.
        p_ov_cat = _p12(1e200, 1.0, 1e200)
        r_ovc = species_reactions.route_rates(
            species_reactions.node_amounts(st12, p_ov_cat, xp=np),
            species_reactions.network(p_ov_cat, np.array([1.0]), xp=np),
            p_ov_cat,
            xp=np,
        )
        assert math.isinf(float(r_ovc.rate[0])) and float(r_ovc.rate[0]) > 0.0
        _, ok_ovc = op12.half_step(st12, h12, _ctrl([1.0]), p_ov_cat, xp=np)
        assert not bool(ok_ovc)

        # V = 1e-200, 2S <-> P passive (S=1, P=1, k=1e-200, m=1): unmasked exp(2*log(1e200))
        # overflows.
        amt_v = p_2sp.amount_reference.copy()
        amt_v[s2_row, 0] = 1.0
        amt_v[p2_row, 0] = 1.0
        p_2sp_v = p_2sp._replace(
            amount_reference=amt_v,
            volume=np.array([1e-200], dtype=np.float64),
            reaction_standard_mu_RT=np.array([0.0, 0.0], dtype=np.float64),
        )
        r_2v = species_reactions.route_rates(
            species_reactions.node_amounts(st_2sp, p_2sp_v, xp=np),
            species_reactions.network(p_2sp_v, np.array([1.0]), xp=np),
            p_2sp_v,
            xp=np,
        )
        assert float(r_2v.rate[0]) == pytest.approx(1.0, rel=1e-12)
        _, ok_2v = op_2sp.half_step(st_2sp, h12, _ctrl([1.0]), p_2sp_v, xp=np)
        assert bool(ok_2v)

        # Blockers 1, 2, 4 (FR-89 ExtendedLocalSpeciesReactions, common_modular & independent).
        raw_ext = rfx.face_free_network(
            ("P",),
            [
                rfx.species("S", moieties={"m": 1}, mu=0.0),
                rfx.species("P", moieties={"m": 1}, mu=0.0),
            ],
            [
                rfx.passive("rev_id", cell, {"S": 1}, {"P": 1}, 1e-200),
                {
                    "id": "rev_ps",
                    "sites": cell,
                    "reactants": {"S": 1},
                    "products": {"P": 1},
                    "law": species_reactions.PASSIVE_SATURABLE_LAW,
                    "catalyst": None,
                    "max_rate_mM_per_s": 1e-200,
                    "saturation_mM": {},
                    "denominator": "common_modular",
                    "affinity_share": 1,
                    "factors": [],
                },
            ],
            [("rev_id", None, [(0.0, 1e-200)]), ("rev_ps", None, [(0.0, 1e-200)])],
            profile=dict(S=dict(cell_0=1.0), P=dict(cell_0=1.0)),
            end=0.1,
            dt=0.1,
            c0=1.0,
        )
        spec_ext = parse_spec(raw_ext)
        model_ext = get_model(spec_ext.model)
        op_ext = model_ext.operators[0]
        assert type(op_ext) is species_reactions.ExtendedLocalSpeciesReactions
        st_ext, p_ext = model_ext.initial_values(spec_ext)
        se_row, pe_row = row(spec_ext, "S"), row(spec_ext, "P")

        for denom_ind in (False, True):
            # Blocker 1: dmu0 = 2000 (inf/inf fail-closed) and dmu0 = -400*ln(10) (valid underflow).
            for dmu_e, exp_ok in ((2000.0, False), (-dmu_400, True)):
                pe = p_ext._replace(
                    reaction_rate_constant=np.array([1e-200, 1e-200], dtype=np.float64),
                    reaction_standard_mu_RT=np.array([0.0, dmu_e], dtype=np.float64),
                    reaction_route_gamma0=np.array([0.0, dmu_e], dtype=np.float64),
                    reaction_route_denom_independent=np.array([False, denom_ind], dtype=bool),
                )
                m_e = np.array([1e-200, 1e-200], dtype=np.float64)
                _, ok_e = op_ext.half_step(st_ext, h12, _ctrl(m_e), pe, xp=np)
                rep_e = species_reactions.stage_report(st_ext, _ctrl(m_e), pe, 2.0 * h12)
                assert bool(ok_e) is exp_ok and bool(rep_e["valid"]) is exp_ok
                assert bool(rep_e["admitted"]) is exp_ok

            # Blocker 2 (extended): both_inf on PASSIVE_LAW + PASSIVE_SATURABLE_LAW (all 3 signs).
            for s_bi, p_bi, exp_sign in (
                (2e200, 1e200, 1.0),
                (1e200, 2e200, -1.0),
                (1e200, 1e200, 0.0),
            ):
                amt_e = p_ext.amount_reference.copy()
                amt_e[se_row, 0] = s_bi
                amt_e[pe_row, 0] = p_bi
                pe_bi = p_ext._replace(
                    amount_reference=amt_e,
                    reaction_rate_constant=np.array([1e150, 1e150], dtype=np.float64),
                    reaction_route_denom_independent=np.array([False, denom_ind], dtype=bool),
                )
                m_bi_e = np.array([1e100, 1e100], dtype=np.float64)
                r_ebi, _ = species_reactions._extended_route_rates(
                    species_reactions.node_amounts(st_ext, pe_bi, xp=np),
                    species_reactions._extended_network(pe_bi, m_bi_e, xp=np),
                    pe_bi,
                    xp=np,
                )
                _, ok_ebi = op_ext.half_step(st_ext, h12, _ctrl(m_bi_e), pe_bi, xp=np)
                assert not bool(ok_ebi)
                if exp_sign == 0.0:
                    assert np.all(r_ebi.rate == 0.0)
                else:
                    assert np.all(np.isinf(r_ebi.rate)) and np.all(np.sign(r_ebi.rate) == exp_sign)

            # Finding 10 (extended host NumPy): m = 1e-200, k = 1e200, c0 = 3e-124 mM across both
            # PASSIVE_LAW and PASSIVE_SATURABLE_LAW (common_modular & independent).
            amt_f10 = p_ext.amount_reference.copy()
            amt_f10[se_row, 0] = 2.0
            amt_f10[pe_row, 0] = 1.0
            pe_f10 = p_ext._replace(
                amount_reference=amt_f10,
                reaction_rate_constant=np.array([1e200, 3e76], dtype=np.float64),
                reaction_standard_concentration_mM=np.asarray(3e-124, dtype=np.float64),
                reaction_route_denom_independent=np.array([False, denom_ind], dtype=bool),
            )
            for idx_r, m_pair in ((0, [1e-200, 0.0]), (1, [0.0, 1e-200])):
                obs_ef10 = op_ext.observe(
                    {}, st_ext, _ctrl(m_pair), pe_f10, None, model_ext, spec_ext
                )
                assert float(obs_ef10["reaction_rate_fmol_per_s"][idx_r]) == pytest.approx(
                    1.0, rel=1e-12
                )
                st_ef10, ok_ef10 = op_ext.half_step(st_ext, h12, _ctrl(m_pair), pe_f10, xp=np)
                assert bool(ok_ef10)
                assert float(st_ef10.reaction_extent_fmol[idx_r]) == pytest.approx(
                    exact_tangent, rel=1e-12
                )

            # Blocker 4 (extended): divided_potential x*x overflow guard on extreme activity.
            amt_ea = p_ext.amount_reference.copy()
            amt_ea[se_row, 0] = 1e-200
            amt_ea[pe_row, 0] = 1e200
            pe_ea = p_ext._replace(
                amount_reference=amt_ea,
                reaction_rate_constant=np.array([1e-200, 1e-200], dtype=np.float64),
                reaction_route_denom_independent=np.array([False, denom_ind], dtype=bool),
            )
            op_ext.half_step(st_ext, h12, _ctrl([1.0, 1.0]), pe_ea, xp=np)

        # FR-89 subnormal m/k JAX AD across PASSIVE, PASSIVE_SATURABLE, and DRIVEN_MASS_ACTION:
        # zero NaN poisoning (including on PASSIVE_SATURABLE routes whose passive/driven scales
        # are unused).
        amt_esub = p_ext.amount_reference.copy()
        amt_esub[se_row, 0] = 2.0
        amt_esub[pe_row, 0] = 1.0
        st_ext_j = type(st_ext)(*(jnp.asarray(v) for v in st_ext))
        p_ext_j = type(p_ext)(
            *(jnp.asarray(v) for v in p_ext._replace(amount_reference=amt_esub))
        )

        @jax.jit
        def eval_ext_sub_jax(kv, mv, law_vec):
            def fn(k_, m_):
                pe_j = p_ext_j._replace(
                    reaction_rate_constant=k_,
                    reaction_route_law=law_vec,
                )
                step = species_reactions._extended_half_step_terms(
                    st_ext_j, m_, h12, pe_j, xp=jnp
                )
                return jnp.sum(step.extent), step.valid

            return jax.value_and_grad(fn, argnums=(0, 1), has_aux=True)(kv, mv)

        laws_passive = jnp.array(
            [species_reactions.PASSIVE, species_reactions.PASSIVE_SATURABLE], dtype=jnp.int64
        )
        laws_driven = jnp.array(
            [species_reactions.DRIVEN_MASS_ACTION, species_reactions.PASSIVE_SATURABLE],
            dtype=jnp.int64,
        )
        for kvec, mvec, law_vec in (
            ([1e200, 1.0], [1e-308, 0.0], laws_passive),
            ([1e-308, 1.0], [1e200, 0.0], laws_passive),
            ([1.0, 1e200], [0.0, 1e-308], laws_passive),
            ([1.0, sub_below_tiny], [0.0, 1.0], laws_passive),
            ([1e200, 1.0], [1e-308, 0.0], laws_driven),
            ([1e-308, 1.0], [1e200, 0.0], laws_driven),
        ):
            (ext_es, ok_es), (gk_es, gm_es) = eval_ext_sub_jax(
                jnp.array(kvec, dtype=jnp.float64),
                jnp.array(mvec, dtype=jnp.float64),
                law_vec,
            )
            assert bool(ok_es)
            assert float(ext_es) == 0.0
            assert np.all(np.isfinite(np.asarray(gk_es))) and np.all(np.asarray(gk_es) == 0.0)
            assert np.all(np.isfinite(np.asarray(gm_es))) and np.all(np.asarray(gm_es) == 0.0)

def test_fr89_extreme_power_binding_refuses_nonfinite_in_observe_and_step():
    """Other #6 regression: extreme allowed power_binding modifiers whose power, modified rate,
    or instantaneous dissipation overflows float64 must be flagged/refused cleanly on BOTH the
    step path (NumPy & JAX) and direct observation paths (op.observe & model.observe_history)
    rather than returning inf."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    def make_pb_world(
        *,
        r_mM=100.0,
        ref_mM=1e-3,
        exponent=100,
        max_rate=0.5,
        mu_s=0.5,
        mu_p=-0.5,
        sat=None,
        with_zero_gate=False,
    ):
        raw = rfx.species_world(("P", "R"), faces=False, dt=0.01, end=0.02)
        raw["model"]["cells"][0]["volume_pL"] = 1.0
        raw["model"]["cells"][0]["initial_amount_fmol"]["S"] = 1.5
        raw["model"]["cells"][0]["initial_amount_fmol"]["P"] = 0.5
        raw["model"]["cells"][0]["initial_amount_fmol"]["R"] = float(r_mM)
        listed = [
            rfx.species("S", moieties={"m": 1}, mu=float(mu_s)),
            rfx.species("P", moieties={"m": 1}, mu=float(mu_p)),
            rfx.species("R", moieties={"r": 1}, mu=0.0),
        ]
        mods = [
            {
                "kind": "power_binding",
                "species": "R",
                "reference_mM": float(ref_mM),
                "exponent": exponent,
            }
        ]
        if with_zero_gate:
            mods.append(
                {
                    "kind": "discrete_motor_gate",
                    "shaft": 0,
                    "mode": "release",
                    "release_fraction": 0.5,
                    "default_cw": 0,
                }
            )
        rxn = {
            "id": "r_pb",
            "sites": {"cells": ["cell_0"]},
            "reactants": {"S": 1},
            "products": {"P": 1},
            "law": species_reactions.PASSIVE_SATURABLE_LAW,
            "catalyst": None,
            "max_rate_mM_per_s": float(max_rate),
            "saturation_mM": {"S": 0.5, "P": 0.5} if sat is None else sat,
            "denominator": "common_modular",
            "affinity_share": 1,
            "factors": [],
            "modifiers": mods,
        }
        return rfx.with_reactions(raw, listed, [rxn], [("r_pb", None, [(0.0, 1.0)])], c0=1.0)

    ctrl = SimpleNamespace(reaction_multiplier=np.array([1.0]))

    with np.errstate(divide="raise", invalid="raise", over="raise"):
        # 1. Power exponentiation overflow: (100 / 1e-3)^100 = 1e500 -> +inf.
        #    Refused on evaluate_constitutive_modifiers (NumPy & JAX), half_step (NumPy & JAX),
        #    stage_report, op.observe, and model.observe_history (even with tiny k or 0-gate).
        for max_r, zgate in ((0.5, False), (1e-250, False), (0.5, True)):
            spec = parse_spec(
                make_pb_world(
                    r_mM=100.0, ref_mM=1e-3, exponent=100, max_rate=max_r, with_zero_gate=zgate
                )
            )
            model = get_model(spec.model)
            op = model.operators[0]
            st, p = model.initial_values(spec)
            net_np = species_reactions._extended_network(p, np.array([1.0]), xp=np)
            n_np = species_reactions.node_amounts(st, p, xp=np)
            _, _, mod_ok_np = species_reactions.evaluate_constitutive_modifiers(
                n_np, net_np, p, xp=np
            )
            assert not bool(mod_ok_np)
            _, ok_step_np = op.half_step(st, 0.005, ctrl, p, xp=np)
            assert not bool(ok_step_np)
            rep = species_reactions.stage_report(st, ctrl, p, 0.01)
            assert not rep["valid"]
            with pytest.raises(ConfigError, match="non-finite modifier evaluation in observe"):
                op.observe({}, st, ctrl, p, None, model, spec)
            if not zgate and max_r == 0.5:
                # Also verify public model.observe_history and JAX evaluate_constitutive_modifiers
                # + half_step refuse identically.
                hist = type(st)(*(np.asarray(v)[None] for v in st))
                with pytest.raises(ConfigError, match="non-finite modifier evaluation in observe"):
                    model.observe_history(np.array([0.0]), hist, p, np.array([0.0]), spec)
                st_j = type(st)(*(jnp.asarray(v) for v in st))
                p_j = type(p)(*(jnp.asarray(v) for v in p))
                m_j = jnp.array([1.0], dtype=jnp.float64)

                @jax.jit
                def check_pb_jax(s_in, p_in, m_in, _op=op):
                    net_j = species_reactions._extended_network(p_in, m_in, xp=jnp)
                    n_j = species_reactions.node_amounts(s_in, p_in, xp=jnp)
                    _, _, mod_ok_j = species_reactions.evaluate_constitutive_modifiers(
                        n_j, net_j, p_in, xp=jnp
                    )
                    _, ok_step_j = _op.half_step(
                        s_in, 0.005, SimpleNamespace(reaction_multiplier=m_in), p_in, xp=jnp
                    )
                    return mod_ok_j, ok_step_j

                mod_ok_j, ok_step_j = check_pb_jax(st_j, p_j, m_j)
                assert not bool(mod_ok_j)
                assert not bool(ok_step_j)

        # 2. Finite power_binding (1e250) combined with huge max_rate (1e100) -> rate overflows
        #    float64 to +inf: refused cleanly on both half_step and observe (NumericalError).
        spec_rate_ov = parse_spec(
            make_pb_world(r_mM=100.0, ref_mM=1e-3, exponent=50, max_rate=1e100)
        )
        m_ro = get_model(spec_rate_ov.model)
        op_ro = m_ro.operators[0]
        st_ro, p_ro = m_ro.initial_values(spec_rate_ov)
        _, ok_ro = op_ro.half_step(st_ro, 0.005, ctrl, p_ro, xp=np)
        assert not bool(ok_ro)
        assert not species_reactions.stage_report(st_ro, ctrl, p_ro, 0.01)["valid"]
        with pytest.raises(NumericalError, match="non-finite reaction rate"):
            op_ro.observe({}, st_ro, ctrl, p_ro, None, m_ro, spec_rate_ov)

        # 3. Finite power_binding (1e300) + finite rate (~1.5e308), but instantaneous dissipation
        #    RT * rate * affinity overflows float64 to +inf: refused cleanly in observe.
        spec_diss_ov = parse_spec(
            make_pb_world(
                r_mM=100.0,
                ref_mM=1e-3,
                exponent=60,
                max_rate=1e8,
                mu_s=10.0,
                mu_p=-10.0,
                sat={},
            )
        )
        m_do = get_model(spec_diss_ov.model)
        op_do = m_do.operators[0]
        st_do, p_do = m_do.initial_values(spec_diss_ov)
        _, ok_do = op_do.half_step(st_do, 0.005, ctrl, p_do, xp=np)
        assert not bool(ok_do)
        with pytest.raises(NumericalError, match="non-finite reaction dissipation rate in observe"):
            op_do.observe({}, st_do, ctrl, p_do, None, m_do, spec_diss_ov)

        # 4. Underflow control: (1e-3 / 100)^100 = 1e-500 -> exact finite 0.0 (admitted!).
        spec_uf = parse_spec(make_pb_world(r_mM=1e-3, ref_mM=100.0, exponent=100))
        m_uf = get_model(spec_uf.model)
        op_uf = m_uf.operators[0]
        st_uf, p_uf = m_uf.initial_values(spec_uf)
        _, ok_uf = op_uf.half_step(st_uf, 0.005, ctrl, p_uf, xp=np)
        assert bool(ok_uf)
        obs_uf = op_uf.observe({}, st_uf, ctrl, p_uf, None, m_uf, spec_uf)
        assert float(obs_uf["reaction_rate_fmol_per_s"][0]) == 0.0
        assert float(obs_uf["reaction_dissipation_rate_pJ_per_s"][0]) == 0.0

    # 5. Exponent exceeding int64 range is refused cleanly at parse time with ConfigError.
    with pytest.raises(ConfigError, match="exceeds int64 range"):
        parse_spec(make_pb_world(exponent=1 << 63))
