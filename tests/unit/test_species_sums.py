"""The species-sum helper (cells/numerics/species_sums.py; operators/summation/SPEC.md §2, §5).

SPEC §5's guard, with micro.py's M2 as the template: NumPy against the jit-compiled helper,
bitwise, at 8, 16, 17, 50, 150, 256 and 1,024 species and 1, 254 and 1151 columns. The cases are
materialized terms, z x n formed inside the compiled function (|z| in {1, 2}, and z = ±3), and
mu x dn formed inside. Above 16 terms the device fold is a lax.scan (the fold's gate, FR-43 /
D315), so 17, 50, 150, 256 and 1,024 check it against the host's loop; the gate itself is checked
on the program: no scan at 16 terms, one at 17.

The guard is not vacuous: without the barrier, at least one 8-species inexact case differs
between host and device, as test_species_cap asserts `differs > 0`.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cells.numerics.compensated_sum import (
    TOTAL_PAIR_KEY,
    add_total_term,
    add_total_vector,
    compensated_axis_sum,
    compensated_total_pair,
    finalize_total,
)
from cells.numerics.species_sums import UNROLLED_TERMS, entity_sum, species_sum

SEED = 20261115  # micro.py's.
COUNTS = (8, 16, 17, 50, 150, 256, 1024)
COLUMNS = (1, 254, 1151)


def terms(s, columns, rng):
    z_exact = np.array([(1, -1, 2, -2)[k % 4] for k in range(s)], dtype=np.float64)[:, None]
    z_three = np.array([(3, -1, -3, 1)[k % 4] for k in range(s)], dtype=np.float64)[:, None]
    n = rng.standard_normal((s, columns)) * 10.0 ** rng.uniform(-3, 0, size=(s, columns))
    mu = 1e3 * rng.uniform(-60, 60, size=(s, columns))
    return z_exact, z_three, n, mu


def same(host, device):
    device = np.asarray(device)
    return host.shape == device.shape and host.tobytes() == device.tobytes()


@pytest.mark.parametrize("s", COUNTS)
def test_host_equals_device_bitwise(s):
    rng = np.random.default_rng(SEED + s)
    fused = jax.jit(lambda a, b: species_sum(a * b, xp=jnp))
    for columns in COLUMNS:
        z_exact, z_three, n, mu = terms(s, columns, rng)
        materialized = mu * n
        assert same(species_sum(materialized, xp=np), jax.jit(lambda a: species_sum(a, xp=jnp))(materialized))
        assert same(species_sum(z_exact * n, xp=np), fused(z_exact, n)), (s, columns, "z exact")
        assert same(species_sum(z_three * n, xp=np), fused(z_three, n)), (s, columns, "z = ±3")
        assert same(species_sum(mu * n, xp=np), fused(mu, n)), (s, columns, "mu x dn")


def test_without_the_barrier_an_eight_species_inexact_case_differs():
    """Non-vacuous: the fold without its barrier differs on the device in at least one case."""
    rng = np.random.default_rng(SEED + 8)
    bare = jax.jit(lambda a, b: species_sum(a * b, xp=jnp, barrier=False))
    differs = 0
    for columns in COLUMNS:
        _, z_three, n, mu = terms(8, columns, rng)
        differs += int(not same(species_sum(z_three * n, xp=np), bare(z_three, n)))
        differs += int(not same(species_sum(mu * n, xp=np), bare(mu, n)))
    assert differs > 0, "the fold without the barrier never differed: the guard reaches nothing"


def test_the_fold_unrolls_through_16_terms_and_scans_above():
    """The gate is static on the fold's length: every world at 16 species or fewer keeps its
    program (its folds have at most 16 terms), and a longer fold's program holds one scan."""
    assert UNROLLED_TERMS == 16
    for s, scans in ((16, False), (17, True)):
        program = str(jax.make_jaxpr(lambda v: species_sum(v, xp=jnp))(np.zeros((s, 3))))
        assert ("scan" in program) == scans, (s, program)


def test_the_fold_is_serial_in_declared_order():
    values = np.array([1e16, 1.0, -1e16, 1.0])
    assert species_sum(values, xp=np) == ((1e16 + 1.0) + -1e16) + 1.0
    assert entity_sum(np.arange(6.0).reshape(2, 3), axis=1, xp=np).tolist() == [3.0, 12.0]
    with pytest.raises(ValueError):
        species_sum(np.zeros((0, 3)), xp=np)


def test_compensated_tree_sum_matches_fsum_and_is_bitwise_host_vs_device():
    """Fixed binary TwoSum tree agrees bitwise across NumPy host, jitted device, and vmapped
    device, cancels catastrophically cancelling sums accurately against math.fsum, chains
    opposite-sign net arrays via _total_pair, and preserves non-finite inputs."""
    rng = np.random.default_rng(SEED)
    for n in (0, 1, 2, 3, 5, 7, 17, 625, 825):
        a = rng.standard_normal((4, n))
        if n >= 4:
            # Plant large cancelling magnitudes so uncompensated sum loses accuracy.
            a[0, :4] = [1e16, 1.0, -1e16, 1.0]
        host = compensated_axis_sum(a, axis=1, xp=np)
        dev = jax.jit(lambda x: compensated_axis_sum(x, axis=1, xp=jnp))(a)
        assert same(host, dev), n
        expected = np.array([math.fsum(a[s]) for s in range(a.shape[0])], dtype=np.float64)
        np.testing.assert_allclose(host, expected, rtol=0.0, atol=1e-15 * max(1, n))
        if n >= 4:
            assert host[0] == expected[0]
            assert np.sum(a[0, :4]) != expected[0]  # Non-vacuous: naive sum loses the +2.0.
    # Batched vmap matches host bit for bit, and negative/non-last axis works.
    batch = rng.standard_normal((3, 4, 33))
    dev_vmap = jax.jit(jax.vmap(lambda x: compensated_axis_sum(x, axis=1, xp=jnp)))(batch)
    host_vmap = np.stack([compensated_axis_sum(batch[i], axis=1, xp=np) for i in range(3)])
    assert same(host_vmap, dev_vmap)
    assert same(
        compensated_axis_sum(batch[0].T, axis=0, xp=np),
        compensated_axis_sum(batch[0], axis=-1, xp=np),
    )
    # Chained _total_pair keeps precision across two arrays whose individual sums cancel 1e16 -> 1.
    big_pos = np.array([[1e16, 0.25, 0.25], [1e8, 1e-12, 0.0]], dtype=np.float64)
    big_neg = np.array([[-1e16, 0.25, 0.25], [-1e8, 0.0, 2e-12]], dtype=np.float64)
    pair = compensated_total_pair((big_pos,), xp=np)
    res = {"total": pair[0] + pair[1], TOTAL_PAIR_KEY: pair}
    add_total_term(res, big_neg, xp=np)
    add_total_vector(res, np.array([0.0, 1e-12]), xp=np, sign=-1)
    finalize_total(res)
    assert TOTAL_PAIR_KEY not in res
    assert res["total"][0] == 1.0 and abs(res["total"][1] - 2e-12) <= 1e-26
    # Standalone fallback without _total_pair still folds cleanly.
    plain = {"total": np.zeros(2, dtype=np.float64)}
    add_total_term(plain, np.array([[1.0, 2.0], [3.0, 4.0]]), xp=np, sign=-1)
    assert plain["total"].tolist() == [-3.0, -7.0]
    # Non-finite values stay non-finite (never masked into finite values) and bad axes raise.
    for bad in (np.nan, np.inf, -np.inf):
        arr = np.array([[1.0, bad, -1.0]], dtype=np.float64)
        assert not np.isfinite(compensated_axis_sum(arr, axis=1, xp=np)[0])
        assert not np.isfinite(
            np.asarray(jax.jit(lambda x: compensated_axis_sum(x, axis=1, xp=jnp))(arr))[0]
        )
    with pytest.raises(ValueError):
        compensated_axis_sum(np.zeros((2, 3)), axis=2, xp=np)
