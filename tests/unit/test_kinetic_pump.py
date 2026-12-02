"""Local-law tests; no historical artifacts, native BETSE or model registry edits."""

import math
from decimal import Decimal, localcontext

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cells.laws.electrochemistry import F, R
from cells.laws.pumps import kinetic_pump as pump

BASE = pump.Parameters(0.1, 1.5, 0.1, 0.1, 12.0, 0.2, 0.5, -37000.0)
TEMPERATURE = 298.15


def potentials(voltage=-0.08):
    return (
        R * TEMPERATURE * math.log(12.0 / 140.0) + F * voltage,
        R * TEMPERATURE * math.log(140.0 / 4.0) + F * voltage,
    )


def oracle(na, k, mu_na, mu_k, temperature, p, availability):
    with localcontext() as context:
        context.prec = 80
        d = Decimal
        p = pump.Parameters(*(d(v) for v in p))
        rt = d(R) * d(temperature)
        drive = p.delta_g0_J_mol + rt * (p.adp_mM * p.pi_mM / (1000 * p.atp_mM)).ln()
        energy = drive - 3 * d(mu_na) + 2 * d(mu_k)
        saturation = (
            d(na) ** 3
            / (p.km_na_mM**3 + d(na) ** 3)
            * d(k) ** 2
            / (p.km_k_mM**2 + d(k) ** 2)
            * p.atp_mM
            / (p.km_atp_mM + p.atp_mM)
        )
        cycles = p.capacity_fmol_s * d(availability) * saturation * (1 - (energy / rt).exp())
        return np.array([float(v) for v in (cycles, energy, drive)])


@pytest.mark.parametrize("voltage", [-0.4, -0.35, -0.12, -0.08, 0.0, 0.06])
def test_forward_reverse_scalar_law_and_second_law(voltage):
    mu = potentials(voltage)
    assert pump.domain_valid(12.0, 4.0, *mu, TEMPERATURE, BASE, 1.0, xp=np)
    actual = pump.kinetics(12.0, 4.0, *mu, TEMPERATURE, BASE, 1.0, xp=np)
    np.testing.assert_allclose(
        actual, oracle(12.0, 4.0, *mu, TEMPERATURE, BASE, 1.0), atol=2e-11, rtol=2e-13
    )
    assert -actual.cycles_fmol_s * actual.cycle_free_energy_J_mol >= 0


@pytest.mark.parametrize("engine", ["numpy", "eager", "jit"])
def test_broadcast_worlds_and_membranes(engine):
    xp = np if engine == "numpy" else jnp
    p = pump.Parameters(*(xp.asarray(value) for value in BASE))
    p = p._replace(capacity_fmol_s=xp.asarray([[0.1], [0.2]]))
    na = xp.asarray([[6.0, 12.0, 24.0]])
    availability = xp.asarray([[1.0, 0.5, 0.0]])
    args = (na, 4.0, *potentials(), TEMPERATURE, p, availability)

    def evaluate(*args):
        return pump.kinetics(*args, xp=xp)

    def domain(*args):
        return pump.domain_valid(*args, xp=xp)

    actual = jax.jit(evaluate)(*args) if engine == "jit" else evaluate(*args)
    valid = jax.jit(domain)(*args) if engine == "jit" else domain(*args)
    assert np.asarray(valid).shape == (2, 3) and np.asarray(valid).all()
    assert actual.cycles_fmol_s.shape == (2, 3)
    np.testing.assert_allclose(actual.cycles_fmol_s[1], 2 * actual.cycles_fmol_s[0], rtol=1e-13)
    assert np.array_equal(np.asarray(actual.cycles_fmol_s[:, 2]), [0.0, 0.0])
    for world in range(2):
        for lane in range(3):
            expected = oracle(
                float(na[0, lane]),
                4.0,
                *potentials(),
                TEMPERATURE,
                BASE._replace(capacity_fmol_s=0.1 * (world + 1)),
                float(availability[0, lane]),
            )[0]
            assert actual.cycles_fmol_s[world, lane] == pytest.approx(
                expected, rel=2e-13, abs=1e-15
            )


@pytest.mark.parametrize(
    "change,value",
    [
        ("na", 0.0),
        ("na", -1.0),
        ("na", math.nan),
        ("k", 0.0),
        ("mu_na", math.inf),
        ("mu_na", 1e308),
        ("temperature", 199.0),
        ("temperature", 401.0),
        ("temperature", 1e308),
        ("temperature", math.nan),
        ("atp_mM", 0.0),
        ("adp_mM", math.nan),
        ("pi_mM", math.inf),
        ("km_na_mM", -1.0),
        ("delta_g0_J_mol", 1e308),
        ("capacity_fmol_s", -1.0),
        ("availability", 1.1),
        ("availability", math.nan),
    ],
)
def test_invalid_domain_rejected_even_with_blocked_pump(change, value):
    fields = dict(
        na=12.0,
        k=4.0,
        mu_na=potentials()[0],
        mu_k=potentials()[1],
        temperature=TEMPERATURE,
        availability=0.0,
    )
    p = BASE
    if change in fields:
        fields[change] = value
    else:
        p = p._replace(**{change: value})
    args = (
        *(fields[name] for name in ("na", "k", "mu_na", "mu_k", "temperature")),
        p,
        fields["availability"],
    )
    with np.errstate(all="raise"):
        assert not pump.domain_valid(*args, xp=np)


def test_neutral_inactive_lane_has_no_effect_or_nan():
    p = pump.Parameters(
        *(
            np.asarray([v, neutral])
            for v, neutral in zip(BASE, (0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0), strict=True)
        )
    )
    args = (
        np.array([12.0, 1.0]),
        np.array([4.0, 1.0]),
        np.array([potentials()[0], 0.0]),
        np.array([potentials()[1], 0.0]),
        TEMPERATURE,
        p,
        np.ones(2),
    )
    assert pump.domain_valid(*args, xp=np).all()
    values = pump.kinetics(*args, xp=np)
    assert np.isfinite(values).all() and values.cycles_fmol_s[1] == 0
    assert values.cycles_fmol_s[0] == pytest.approx(
        pump.kinetics(12.0, 4.0, *potentials(), TEMPERATURE, BASE, 1.0, xp=np).cycles_fmol_s
    )


def test_stall_and_positive_interior_gradient():
    # Exact zero-drive arithmetic fixture. Two large potentials equal to the
    # drive cancel in real arithmetic, but need not cancel exactly in float64.
    p = BASE._replace(atp_mM=1.0, adp_mM=1.0, pi_mM=1000.0, delta_g0_J_mol=0.0)
    mu_na, mu_k = 0.0, 0.0
    args = (12.0, 4.0, mu_na, mu_k, TEMPERATURE, p, 1.0)
    assert pump.kinetics(*args, xp=np).cycles_fmol_s == 0
    derivative = jax.jit(
        jax.grad(
            lambda sodium_mu: (
                pump.kinetics(12.0, 4.0, sodium_mu, mu_k, TEMPERATURE, p, 1.0).cycles_fmol_s
            )
        )
    )(mu_na)
    saturation = 0.5 / (1 + (0.2 / 4.0) ** 2) / (1 + 0.5 / p.atp_mM)
    assert float(derivative) == pytest.approx(3 * 0.1 * saturation / (R * TEMPERATURE), rel=1e-12)


def test_log_rate_recovers_representable_tiny_saturation_large_capacity():
    p = BASE._replace(capacity_fmol_s=1e300, km_na_mM=1.0)
    args = (1e-120, 4.0, 0.0, 0.0, TEMPERATURE, p, 1.0)
    actual = pump.kinetics(*args, xp=np)
    assert pump.domain_valid(*args, xp=np)
    assert actual.cycles_fmol_s > 0
    np.testing.assert_allclose(actual, oracle(*args), rtol=3e-13, atol=0)


def test_stoichiometry_does_not_add_a_second_charge_source():
    rate = pump.kinetics(12.0, 4.0, *potentials(), TEMPERATURE, BASE, 1.0, xp=np)
    ions = np.asarray([pump.SODIUM_PER_CYCLE, pump.POTASSIUM_PER_CYCLE, 0]) * rate.cycles_fmol_s
    assert ions.sum() == pytest.approx(-rate.cycles_fmol_s)
    assert -0.001 * rate.cycles_fmol_s * rate.cycle_free_energy_J_mol >= 0
    assert -0.001 * rate.cycles_fmol_s * rate.chemical_drive_J_mol > 0


def test_jax_vmap_keeps_parameters_as_dynamic_numeric_leaves():
    p = pump.Parameters(*(jnp.asarray([v, v]) for v in BASE))
    apply = jax.jit(
        jax.vmap(
            lambda parameters: pump.kinetics(12.0, 4.0, *potentials(), TEMPERATURE, parameters, 1.0)
        )
    )
    first = apply(p)
    second = apply(p._replace(capacity_fmol_s=2 * p.capacity_fmol_s))
    np.testing.assert_allclose(second.cycles_fmol_s, 2 * first.cycles_fmol_s, rtol=1e-13)


# ------------------------------------------------------------------ FR-59 landing 2: closed-domain Na/K law


def _nonneg_oracle(na_in, na_out, k_in, k_out, voltage_V, temperature_K, p, availability):
    """Independent 70-digit Decimal reference for nak_atp_mass_action_nonnegative@1."""
    with localcontext() as ctx:
        ctx.prec = 70
        d = Decimal
        rt = d(R) * d(temperature_K)
        drive = d(p.delta_g0_J_mol) + rt * (d(p.adp_mM) * d(p.pi_mM) / (d(1000) * d(p.atp_mM))).ln()
        ln_lam = (drive - d(F) * d(voltage_V)) / rt
        lam = ln_lam.exp()
        sat_atp = d(p.atp_mM) / (d(p.km_atp_mM) + d(p.atp_mM))
        dna = d(p.km_na_mM) ** 3 + d(na_in) ** 3
        dk = d(p.km_k_mM) ** 2 + d(k_out) ** 2
        j_plus = (
            d(p.capacity_fmol_s) * d(availability) * sat_atp * (d(na_in) ** 3 / dna) * (d(k_out) ** 2 / dk)
        )
        j_minus = (
            d(p.capacity_fmol_s)
            * d(availability)
            * sat_atp
            * lam
            * (d(na_out) ** 3 / dna)
            * (d(k_in) ** 2 / dk)
        )
        return float(j_plus), float(j_minus), float(j_plus - j_minus), float(ln_lam)


@pytest.mark.parametrize(
    "na_in,na_out,k_in,k_out,voltage_V",
    [
        (12.0, 145.0, 140.0, 0.0, -0.050),  # Arm 1: K_o = 0.
        (0.0, 145.0, 140.0, 4.0, -0.050),  # Na_i = 0.
        (12.0, 0.0, 140.0, 4.0, -0.050),  # Na_o = 0.
        (12.0, 145.0, 0.0, 4.0, -0.050),  # K_i = 0.
        (12.0, 145.0, 0.0, 0.0, -0.050),  # Both K rows 0.
        (0.0, 0.0, 140.0, 4.0, -0.050),  # Both Na rows 0.
        (12.0, 145.0, 140.0, 1e-300, -0.050),  # Beyond |a| = 80 cap: still valid and finite.
    ],
)
def test_nonnegative_nak_law_matches_decimal_one_sided_limit_at_empty_rows(
    na_in, na_out, k_in, k_out, voltage_V
):
    from cells.laws.pumps import nak_atp_mass_action_nonnegative as nonneg

    t_k = 310.15
    u = float(np.finfo(float).eps) / 2.0
    args = (na_in, na_out, k_in, k_out, voltage_V, t_k, BASE, 1.0)
    assert bool(nonneg.domain_valid(*args, xp=np))
    ow = nonneg.one_way_rates(*args, xp=np)
    rates = nonneg.kinetics(*args, xp=np)
    jp_ref, jm_ref, j_ref, ln_lam = _nonneg_oracle(*args)
    bound = (abs(ln_lam) + 16.0) * u
    for got, ref in ((ow.forward_fmol_s, jp_ref), (ow.backward_fmol_s, jm_ref), (rates.cycles_fmol_s, j_ref)):
        if ref == 0.0:
            assert float(got) == 0.0
        else:
            assert abs(float(got) - ref) / abs(ref) <= bound
    any_zero = min(na_in, na_out, k_in, k_out) == 0.0
    assert math.isnan(float(rates.cycle_free_energy_J_mol)) is any_zero
    # Planted controls on the K_o = 0 row: missing K_K^2 misses by 96%; dropped 1 M by 1000x.
    if k_out == 0.0 and k_in > 0.0:
        planted_no_kmk2 = j_ref * (BASE.km_k_mM**2)  # Dividing by 1 instead of K_K^2 = 0.04.
        assert abs(planted_no_kmk2 - j_ref) / abs(j_ref) == pytest.approx(1.0 - BASE.km_k_mM**2, rel=1e-12)
        planted_no_1M = j_ref * 1000.0
        assert abs(planted_no_1M - j_ref) / abs(j_ref) == pytest.approx(999.0, rel=1e-12)


def test_nonnegative_nak_law_equals_parity_law_on_positive_interior_and_slopes_match_fd():
    from cells.laws.pumps import nak_atp_mass_action_nonnegative as nonneg

    rng = np.random.default_rng(42)
    eps = float(np.finfo(float).eps)
    for _ in range(40):
        na_i = float(10.0 ** rng.uniform(-2.0, 2.5))
        na_o = float(10.0 ** rng.uniform(-2.0, 2.5))
        k_i = float(10.0 ** rng.uniform(-2.0, 2.5))
        k_o = float(10.0 ** rng.uniform(-2.0, 2.5))
        v = float(rng.uniform(-0.15, 0.08))
        t_k = float(rng.uniform(280.0, 320.0))
        mu_na = R * t_k * math.log(na_i / na_o) + F * v
        mu_k = R * t_k * math.log(k_i / k_o) + F * v
        if not bool(pump.domain_valid(na_i, k_o, mu_na, mu_k, t_k, BASE, 1.0, xp=np)):
            continue
        parity = pump.kinetics(na_i, k_o, mu_na, mu_k, t_k, BASE, 1.0, xp=np)
        closed = nonneg.kinetics(na_i, na_o, k_i, k_o, v, t_k, BASE, 1.0, xp=np)
        ow = nonneg.one_way_rates(na_i, na_o, k_i, k_o, v, t_k, BASE, 1.0, xp=np)
        assert bool(nonneg.domain_valid(na_i, na_o, k_i, k_o, v, t_k, BASE, 1.0, xp=np))
        scale = float(ow.forward_fmol_s + ow.backward_fmol_s)
        assert abs(float(parity.cycles_fmol_s) - float(closed.cycles_fmol_s)) <= 169.0 * eps * scale + 1e-30
        assert -float(closed.cycles_fmol_s) * float(closed.cycle_free_energy_J_mol) >= -1e-24
    # Material slopes against finite differences at positive and empty rows.
    for state in ((12.0, 145.0, 140.0, 5.0), (12.0, 145.0, 140.0, 0.0), (0.0, 145.0, 140.0, 4.0)):
        na_i, na_o, k_i, k_o = state
        sl = nonneg.material_slopes(na_i, na_o, k_i, k_o, -0.050, 310.15, BASE, 1.0, xp=np)
        h = 1e-7
        def rate(a, b, c, d):
            return float(nonneg.kinetics(a, b, c, d, -0.050, 310.15, BASE, 1.0, xp=np).cycles_fmol_s)
        expected = [
            3.0 * abs(rate(na_i + h, na_o, k_i, k_o) - rate(max(na_i - h, 0.0), na_o, k_i, k_o)) / (na_i + h - max(na_i - h, 0.0)),
            3.0 * abs(rate(na_i, na_o + h, k_i, k_o) - rate(na_i, max(na_o - h, 0.0), k_i, k_o)) / (na_o + h - max(na_o - h, 0.0)),
            2.0 * abs(rate(na_i, na_o, k_i + h, k_o) - rate(na_i, na_o, max(k_i - h, 0.0), k_o)) / (k_i + h - max(k_i - h, 0.0)),
            2.0 * abs(rate(na_i, na_o, k_i, k_o + h) - rate(na_i, na_o, k_i, max(k_o - h, 0.0))) / (k_o + h - max(k_o - h, 0.0)),
        ]
        for got, ref in zip(sl, expected, strict=True):
            assert float(got) == pytest.approx(ref, rel=1e-5, abs=1e-5)


def test_static_cycle_admission_rule_for_empty_rows():
    import dataclasses

    from cells.laws.cycles.forms import CycleForm, Parameter, Saturation
    from cells.laws.pumps import (
        ca_atp_mass_action_positive,
        nak_atp_mass_action_nonnegative,
        nak_atp_mass_action_positive,
    )
    from cells.models import inner_laws

    # Admitted at all four ion rows of nak_atp_mass_action_nonnegative@1.
    for role in ("sodium", "potassium"):
        for end in ("N", "P"):
            assert inner_laws.cycle_empty_row_reason(nak_atp_mass_action_nonnegative.LAW, role, end) is None
    # Parity positive-domain laws refused by name.
    assert "positive-domain" in inner_laws.cycle_empty_row_reason(
        nak_atp_mass_action_positive.LAW, "potassium", "P"
    )
    assert "positive-domain" in inner_laws.cycle_empty_row_reason(
        ca_atp_mass_action_positive.LAW, "calcium", "N"
    )
    # Planted factored CycleForm with H_r + nu_r < 0 (Hill 1 vs nu = -2 on potassium@P) refused.
    bad_form = CycleForm(
        kinetics="factored",
        roles=(("sodium", 1), ("potassium", 1)),
        rows=(("sodium", "N"), ("sodium", "P"), ("potassium", "N"), ("potassium", "P")),
        modes=(("cycle", (-3, 3, 2, -2)),),
        parameters=(Parameter("km_na_mM", "mM", positive=True), Parameter("km_k_mM", "mM", positive=True)),
        saturation=((Saturation(("sodium", "N"), "km_na_mM", 3), Saturation(("potassium", "P"), "km_k_mM", 1)),),
    )
    bad_law = dataclasses.replace(nak_atp_mass_action_nonnegative.LAW, cycle=bad_form)
    reason = inner_laws.cycle_empty_row_reason(bad_law, "potassium", "P")
    assert reason is not None and "H_r + nu_r" in reason
    # Negative or invalid ion concentration rejected by domain_valid even when blocked.
    assert not bool(
        nak_atp_mass_action_nonnegative.domain_valid(12.0, 145.0, 140.0, -1e-12, -0.050, 310.15, BASE, 0.0, xp=np)
    )
    assert not bool(
        nak_atp_mass_action_nonnegative.domain_valid(12.0, 145.0, 140.0, math.nan, -0.050, 310.15, BASE, 0.0, xp=np)
    )
