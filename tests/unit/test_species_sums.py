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
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cells.numerics.compensated_sum import (
    OUTSIDE_PAIR_KEY,
    TOTAL_PAIR_KEY,
    add_outside_pair,
    add_outside_term,
    add_total_pair,
    add_total_term,
    add_total_vector,
    compensated_axis_pair,
    compensated_axis_sum,
    compensated_total_pair,
    finalize_outside,
    finalize_total,
    host_errstate_ignored,
    pair_add,
    two_sum,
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
    # Chained add_total_pair cancels finite-fuel transporter production to exact 0.0 even when
    # collapsed binary64 vector addition would leak base_c (non-vacuous B1 regression guard).
    nodes = np.array([[1e16, 0.25, 0.25, 0.0], rng.uniform(-0.5, -0.49, 4)], dtype=np.float64)
    base_pair = compensated_total_pair((nodes,), xp=np)
    prod_pair = compensated_axis_pair(nodes, axis=1, xp=np)
    res_pair = {"total": base_pair[0] + base_pair[1], TOTAL_PAIR_KEY: base_pair}
    add_total_pair(res_pair, prod_pair, xp=np, sign=-1)
    assert np.all(res_pair["total"] == 0.0)
    res_vec = {"total": base_pair[0] + base_pair[1], TOTAL_PAIR_KEY: base_pair}
    add_total_vector(res_vec, prod_pair[0], xp=np, sign=-1)
    assert res_vec["total"][0] != 0.0  # Non-vacuous: collapsed vector leaks the low word (0.5).
    dev_pair = jax.jit(
        lambda x: add_total_pair(
            {
                "total": compensated_total_pair((x,), xp=jnp)[0],
                TOTAL_PAIR_KEY: compensated_total_pair((x,), xp=jnp),
            },
            compensated_axis_pair(x, axis=1, xp=jnp),
            xp=jnp,
            sign=-1,
        )
    )(nodes)
    assert same(res_pair["total"], dev_pair)
    # Standalone N=1 preserves -0.0 signbit identically on host and device.
    neg_zero = np.array([[-0.0]], dtype=np.float64)
    assert same(
        compensated_axis_sum(neg_zero, axis=1, xp=np),
        jax.jit(lambda x: compensated_axis_sum(x, axis=1, xp=jnp))(neg_zero),
    )
    # Standalone fallback without _total_pair works on list inputs too; invalid sign raises.
    plain = {"total": np.zeros(2, dtype=np.float64)}
    add_total_term(plain, [[1.0, 2.0], [3.0, 4.0]], xp=np, sign=-1)
    assert plain["total"].tolist() == [-3.0, -7.0]
    for bad_sign in (0, 2, -2):
        with pytest.raises(ValueError, match="sign must be 1 or -1"):
            add_total_term(plain, [[1.0]], xp=np, sign=bad_sign)
        with pytest.raises(ValueError, match="sign must be 1 or -1"):
            add_total_pair(plain, (np.zeros(2), np.zeros(2)), xp=np, sign=bad_sign)
    # Non-finite values stay non-finite (never masked into finite values) and bad axes raise.
    for bad in (np.nan, np.inf, -np.inf):
        arr = np.array([[1.0, bad, -1.0]], dtype=np.float64)
        assert not np.isfinite(compensated_axis_sum(arr, axis=1, xp=np)[0])
        assert not np.isfinite(
            np.asarray(jax.jit(lambda x: compensated_axis_sum(x, axis=1, xp=jnp))(arr))[0]
        )
    with pytest.raises(ValueError):
        compensated_axis_sum(np.zeros((2, 3)), axis=2, xp=np)


def test_host_errstate_ignored_preserves_nonfinite_bitwise_with_zero_warnings():
    """Host compensated reductions emit zero RuntimeWarnings and keep exact IEEE-754 bytes
    both outside and inside host_errstate_ignored(), including nested/exception reset."""
    cases = [
        np.array([[1e16, 1.0, -1e16, 1.0, 0.25]], dtype=np.float64),
        np.array([[1.0, np.inf, -np.inf, 0.0]], dtype=np.float64),
        np.array([[1e308, 1e308, -1e308, 1.0]], dtype=np.float64),
        np.array([[1.0, np.nan, -1.0, 2.0]], dtype=np.float64),
    ]

    def run_all():
        out = []
        for arr in cases:
            s, c = compensated_axis_pair(arr, axis=1, xp=np)
            ts = two_sum(arr[:, 0], arr[:, 1], xp=np)
            pa = pair_add((arr[:, 0], np.zeros(1)), (arr[:, 1], np.zeros(1)), xp=np)
            tp = compensated_total_pair((arr, -arr), xp=np)
            acc = {"total": tp[0] + tp[1], TOTAL_PAIR_KEY: tp}
            add_total_pair(acc, (s, c), xp=np, sign=-1)
            out.append((s, c, ts[0], ts[1], pa[0], pa[1], tp[0], tp[1], acc["total"]))
        return out

    with warnings.catch_warnings(record=True) as w_outer:
        warnings.simplefilter("always", RuntimeWarning)
        outside = run_all()
    assert not w_outer

    with warnings.catch_warnings(record=True) as w_inner:
        warnings.simplefilter("always", RuntimeWarning)
        with host_errstate_ignored():
            with host_errstate_ignored():
                inside = run_all()
    assert not w_inner
    for a_row, b_row in zip(outside, inside, strict=True):
        for a, b in zip(a_row, b_row, strict=True):
            assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()

    with pytest.raises(RuntimeError, match="boom"):
        with host_errstate_ignored():
            raise RuntimeError("boom")
    # Flag cleanly reset after exception: standalone non-finite call still emits no warning.
    with warnings.catch_warnings(record=True) as w_after:
        warnings.simplefilter("always", RuntimeWarning)
        two_sum(np.array([np.inf]), np.array([-np.inf]), xp=np)
    assert not w_after


def test_compensated_outside_pair_helpers_host_device_and_errstate():
    """Elementwise [S, O] outside pair helpers preserve full double-double precision across
    catastrophic cancellation, match bitwise across host/device and host_errstate_ignored(),
    support standalone fallback, and validate signs."""
    big = np.array([[-27500.0, 0.0], [1e8, -55000.0]], dtype=np.float64)
    tiny = np.array([[1.234567890123e-5, -2.5e-6], [3.3e-12, 7.7e-6]], dtype=np.float64)
    # Accumulate big + tiny as a compensated pair, then fold (-big, 0) via add_outside_term:
    hi, lo = two_sum(big, tiny, xp=np)
    assert np.any(lo != 0.0)  # Non-vacuous: single float64 loses the low bits of tiny.
    res = {"outside": hi + lo, OUTSIDE_PAIR_KEY: (hi, lo)}
    add_outside_term(res, big, xp=np, sign=-1)
    assert np.all(res["outside"] == tiny)
    # Folding (-tiny, 0) closes to exact 0.0; finalize_outside removes the internal key.
    add_outside_pair(res, (tiny, np.zeros_like(tiny)), xp=np, sign=-1)
    assert np.all(res["outside"] == 0.0)
    assert finalize_outside(res) is res and OUTSIDE_PAIR_KEY not in res

    # Bitwise parity between NumPy host and jax.jit device:
    def _dev_chain(a, b):
        p = two_sum(a, b, xp=jnp)
        d = {"outside": p[0] + p[1], OUTSIDE_PAIR_KEY: p}
        add_outside_term(d, a, xp=jnp, sign=-1)
        add_outside_pair(d, (b, jnp.zeros_like(b)), xp=jnp, sign=-1)
        finalize_outside(d)
        return d["outside"]

    dev_out = jax.jit(_dev_chain)(jnp.asarray(big), jnp.asarray(tiny))
    assert same(res["outside"], dev_out)

    # Standalone fallback without OUTSIDE_PAIR_KEY and invalid sign checks:
    plain = {"outside": np.array([[1.0, 2.0]], dtype=np.float64)}
    add_outside_term(plain, [[0.5, -1.5]], xp=np, sign=-1)
    assert plain["outside"].tolist() == [[0.5, 3.5]]
    assert OUTSIDE_PAIR_KEY not in plain
    for bad_sign in (0, 2, -2):
        with pytest.raises(ValueError, match="sign must be 1 or -1"):
            add_outside_term(plain, [[1.0, 1.0]], xp=np, sign=bad_sign)
        with pytest.raises(ValueError, match="sign must be 1 or -1"):
            add_outside_pair(plain, (np.zeros((1, 2)), np.zeros((1, 2))), xp=np, sign=bad_sign)

    # host_errstate_ignored() bitwise parity with zero RuntimeWarnings on non-finite arrays:
    bad_pair = (
        np.array([[np.inf, np.nan, 1e308]], dtype=np.float64),
        np.array([[-np.inf, 0.0, 1e308]], dtype=np.float64),
    )

    def _run_bad():
        z = np.zeros((1, 3), dtype=np.float64)
        d = {"outside": z.copy(), OUTSIDE_PAIR_KEY: (z.copy(), z.copy())}
        add_outside_pair(d, bad_pair, xp=np)
        add_outside_term(d, np.array([[1.0, 2.0, -1e308]]), xp=np)
        return d["outside"], d[OUTSIDE_PAIR_KEY][0], d[OUTSIDE_PAIR_KEY][1]

    with warnings.catch_warnings(record=True) as w_out:
        warnings.simplefilter("always", RuntimeWarning)
        out_a = _run_bad()
    with warnings.catch_warnings(record=True) as w_in:
        warnings.simplefilter("always", RuntimeWarning)
        with host_errstate_ignored():
            out_b = _run_bad()
    assert not w_out and not w_in
    for a, b in zip(out_a, out_b, strict=True):
        assert a.tobytes() == b.tobytes()
    assert not np.isfinite(out_a[0][0, 0]) and not np.isfinite(out_a[0][0, 1])
