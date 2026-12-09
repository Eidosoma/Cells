"""Check Hill products against independent algebra and two measured open-probability grids."""

import json
import math
from decimal import Decimal, localcontext
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from cells.kinds import species_condition
from cells.laws.reactions import hill_factors
from cells.laws.reactions import hill_product_factor as law
from tests.unit import test_species_condition_kind as fixture

DATA = Path(__file__).resolve().parents[1] / "data/hill_product_interaction.json"
ACT, INH = hill_factors.ACTIVATION, hill_factors.INHIBITION


def reference(x, half, power, form):
    # Independent power-form reference; evaluate small complementary probabilities directly.
    product = Decimal(1)
    slopes = []
    with localcontext() as ctx:
        ctx.prec = 90
        for xj, kj, nj, kind in zip(x, half, power, form, strict=True):
            ratio = (Decimal(str(xj)) / Decimal(str(kj))) ** Decimal(str(nj))
            denominator = 1 + ratio
            h, slope = Decimal(1), Decimal(0)
            if kind == ACT:
                h, slope = ratio / denominator, Decimal(str(nj)) / denominator
            elif kind == INH:
                h, slope = 1 / denominator, -Decimal(str(nj)) * ratio / denominator
            product *= h
            slopes.append(float(slope))
        return float(product.ln()), float(product), np.array(slopes)


@jax.jit
def compiled(log_x, half, power, form):
    args = (log_x, half, power, form)
    return (law.log_factor(*args, xp=jnp), law.factor(*args, xp=jnp), law.log_slopes(*args, xp=jnp))


def kernels():
    half, power, form = (
        np.array([0.003, 0.001, 0.5]),
        np.array([1.5, 2.25, 3.0]),
        np.array([ACT, INH, 0]),
    )
    rows = (
        (0.003, 0.001, 1.0),
        (0.001, 0.004, 0.01),
        (0.02, 0.0005, 0.0),
        (0.0, 0.01, 1.0),
        (0.01, 0.0, 1.0),
        (1e-280, 0.01, 1.0),
        (1e80, 1e-80, 0.5),
    )
    derivative = jax.jit(jax.grad(lambda log_x: law.log_factor(log_x, half, power, form, xp=jnp)))
    largest = 0.0
    for row in rows:
        x = np.array(row)
        logs = np.array([math.log(v) if v > 0 else -math.inf for v in x])
        ref_log, ref_value, ref_slopes = reference(x, half, power, form)
        log_value, value, slopes = compiled(logs, half, power, form)
        np.testing.assert_allclose(log_value, ref_log, rtol=2e-14, atol=2e-15)
        np.testing.assert_allclose(value, ref_value, rtol=3e-14, atol=0)
        np.testing.assert_allclose(slopes, ref_slopes, rtol=2e-13, atol=0)
        assert 0 <= value <= 1 and 0 <= slopes[0] <= power[0] and -power[1] <= slopes[1] <= 0
        assert slopes[2] == 0
        if np.all(x > 0):
            np.testing.assert_allclose(derivative(logs), slopes, rtol=3e-13, atol=1e-14)
        largest = max(largest, float(abs(value - ref_value)))
    zero_factors = {}
    for name, code, expected in (
        ("activation", ACT, 0.0),
        ("inhibition", INH, 1.0),
        ("padding", 0, 1.0),
    ):
        _, result, _ = compiled(
            np.array([-np.inf]), np.array([0.5]), np.array([1.5]), np.array([code])
        )
        assert result == expected
        zero_factors[name] = float(result)
    return {
        "rows": len(rows),
        "max_absolute_factor_error": largest,
        "zero_concentration_single_read": zero_factors,
    }


def host_replay():
    # The normal tissue host supplies current amounts and volumes to two independent reads.
    reads = [
        fixture.reading("L", "hill_activation", 0.003, 1.5),
        fixture.reading("Ca", "hill_inhibition", 0.001, 2.25),
    ]
    spec, _, state, p, _ = fixture.host(
        fixture.tissue(conditions=(fixture.condition("pair", reads),))
    )
    ids = jnp.array([list(spec.model.species_ids).index(k) for k in ("L", "Ca")])
    state, p = jax.tree.map(jnp.asarray, (state, p))

    @jax.jit
    def value(state, p, ip3_mM, ca_mM):
        amounts = jnp.stack((ip3_mM, ca_mM)) * p.volume[0]
        inc = state.amount_increment.at[ids, 0].set(amounts - p.amount_reference[ids, 0])
        return species_condition.factors(state._replace(amount_increment=inc), p, xp=jnp)[0]

    records = []
    for study in json.loads(DATA.read_text())["studies"]:
        measured = np.array(study["p_open"])
        native = np.empty((2, 2))
        for i, ca in enumerate(study["calcium_uM"]):
            for j, ip3 in enumerate(study["ip3_uM"]):
                # The scale constants were fixed independently of either open-probability grid.
                native[i, j] = value(state, p, ip3 / 1000.0, ca / 1000.0)
                _, expected, _ = reference(
                    (ip3 / 1000.0, ca / 1000.0), (0.003, 0.001), (1.5, 2.25), (ACT, INH)
                )
                np.testing.assert_allclose(native[i, j], expected, rtol=2e-14, atol=0)
        factor_gain = native[:, 1] / native[:, 0]
        np.testing.assert_allclose(factor_gain[0], factor_gain[1], rtol=2e-14, atol=0)
        # For ANY fixed separable model (and fixed background), three positive
        # observations determine the fourth. This is retrospective, with no fitted Hill parameters.
        observed_gain = measured[:, 1] / measured[:, 0]
        prediction = measured[1, 0] * observed_gain[0]
        records.append(
            {
                "study": study["id"],
                "native_gain_ratio": float(factor_gain[1] / factor_gain[0]),
                "measured_ip3_gains": observed_gain.tolist(),
                "measured_gain_ratio": float(observed_gain[1] / observed_gain[0]),
                "separable_fourth_probability": prediction,
                "observed_fourth_probability": measured[1, 1],
            }
        )
    return records


if __name__ == "__main__":
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    print(
        json.dumps(
            {"kernels": kernels(), "measured_grids": host_replay()}, indent=2, allow_nan=False
        )
    )
