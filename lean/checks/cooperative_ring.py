"""D580 cooperative ring jumps. Count, free-energy and rate checks on the CPU reference."""

import json
import math
from decimal import Decimal as D
from decimal import localcontext
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np
from discrete_jump import site_fixture

from cells.execution.cuda_fused import hooks
from tests.unit.test_cuda_fused_backend import _make_coop_ring_jump_ir

# Vacant, unbound, bound. Pair 2 keeps the subunit, pair 3 releases it.
EDGES = ((0, 1), (1, 2), (2, 1), (2, 0))
# Portion of the potential difference assigned to each forward log rate.
SHARE = (0.5, 1.0, 0.0, 0.0)
TOL = 2e-12  # Absolute log ratio or heat divided by k_B T.
OFFSET = 2.0**40


def fixture():
    # Only the engine fixture supplies the topology, material constants and state.
    ir = _make_coop_ring_jump_ir(
        site_fixture(),
        ring_weight_offset=OFFSET,
        local_support_limit=0.5,
        reverse_support_limit=750.0,
    )
    audit = ir.verify()
    assert audit.ok, audit.errors
    start = ir.signal_roles.exchange_first
    idx = np.arange(start, start + 4 * ir.n_shafts, dtype=np.int32).reshape(-1, 4)
    assert ir.discrete_jumps.n_ring_jump_channels == 40
    ctx = hooks.CooperativeRingJumpCpuContext(
        switch_rings=ir.switch_rings,
        ring_states=np.zeros(ir.n_shafts, dtype=np.int32),
        cw=np.zeros(ir.n_shafts),
        policy=4,
        ring_first=ir.signal_roles.ring_first,
        ring_kfwd=np.array([[ir.reactions[i].k_fwd for i in row] for row in idx]),
        ring_krev=np.array([[ir.reactions[i].k_rev for i in row] for row in idx]),
        ring_rxn_id=idx,
        cw_exchange_gate_enabled=ir.motor.cw_exchange_gate_enabled,
        cw_access=ir.motor.cw_access,
        release_fraction=ir.motor.release_fraction,
        kb_t_pJ=ir.capacitor.kb_pJ,
        thinning_tracker=hooks.ThinningTrackerCpu(),
        thinned_log_out=[],
        max_thinned_log=4096,
    )
    ports = 1000 * np.where(
        ir.port_external, ir.outside[ir.port_map], ir.free_kinetic0[ir.port_map]
    )
    return ir, ctx, ports


@cache
def smooth(x):
    return x * (x.ln() - 1)


@cache
def discrete(n, q):
    return n * q.ln() + D(math.factorial(n)).ln()


def reference(ir, ctx, ports):
    """Read the stored tables. Use absolute endpoint energies at 60 decimal digits."""
    sw, spec = ctx.switch_rings, ir.discrete_jumps
    q = D(spec.molecule_quantum_uM)
    cap = sw.max_ring_sites
    mu = [D(float(v)) for v in ir.signal_mu]
    ni = ir.n_internal

    @cache
    def potential(j, state, cw, n, k):
        w, slope = sw.ring_weight_table[j, n, state]
        mark = sw.switch_log_table[j, n, state, cw]
        return D(float(w)) + k * D(float(slope)) + D(float(mark))

    @cache
    def cofactor(i, value, sign):
        # The two state values differ by exactly one quantum in real arithmetic.
        old = D(value)
        if i < ni:
            change = (smooth(old + sign * q) - smooth(old)) / q
            return -sign * mu[i] - change, float((sign * change).exp())
        return -sign * (mu[i] + old.ln()), value

    def step(x, j, m, counts):
        pair, rev = divmod(m, 2)
        source, dest = EDGES[pair][:: 1 - 2 * rev]
        s, d = int(ctx.ring_states[j]), int(ctx.cw[j])
        first = ctx.ring_first + 3 * j
        y = x.copy()
        aft = list(counts)
        aft[source] -= 1
        aft[dest] += 1
        assert min(aft) >= 0 and sum(aft) == cap
        y[first : first + 3] = np.array(aft) * float(q)
        n, k = cap - counts[0], counts[2]
        nn, kk = cap - aft[0], aft[2]
        old, new = potential(j, s, d, n, k), potential(j, s, d, nn, kk)
        delta = float(new - old)
        # All three factorials use the same q and the change is normalized by s*q.
        internal = sum(
            discrete(c, q) - discrete(e, q) + (c - e) * mu[first + i]
            for i, (c, e) in enumerate(zip(counts, aft, strict=True))
        )
        boundary, external = D(0), D(0)
        changes = np.zeros_like(ports)
        rid = ctx.ring_rxn_id[j, pair]
        reaction = ir.reactions[rid]
        terms = (reaction.reactants, reaction.products)[:: 1 - 2 * rev]
        factors = []
        for sign, side, site in zip((-1, 1), terms, (source, dest), strict=True):
            assert first + site in side
            reservoir = {}
            for i in side:
                if i == first + site:
                    continue
                val = x[i] if i < ni else ports[i - ni]
                heat, reservoir[i] = cofactor(i, float(val), sign)
                if i < ni:
                    internal += heat
                    y[i] += sign * float(q)
                else:
                    boundary += heat
                    if ir.port_external[i - ni]:
                        external += heat
                    changes[i - ni] = sign * (0.001 * float(q))
            factors.append(reservoir)
        # Same access gate on both sides. The reverse uses the new destination count.
        attach = ctx.cw_access if d and ctx.cw_exchange_gate_enabled else 1.0
        released = d * ctx.release_fraction
        gate = (attach, 1.0, 1.0 - released, released)[pair]
        kf = reaction.k_rev if rev else reaction.k_fwd
        theta = 1.0 - SHARE[pair] if rev else SHARE[pair]
        effective = (
            gate * kf * counts[source] * math.prod(factors[0].values()) * math.exp(theta * delta)
        )

        def acceptance(channel, reservoir):
            if channel == 2:
                return math.prod(reservoir.values()) / sw.local_support_limit
            if channel in (5, 7):
                # The free subunit already enters the release proposal.
                return (
                    math.prod(
                        v
                        for i, v in reservoir.items()
                        if i != spec.ring_binding_jumps.free_subunit_idx
                    )
                    / sw.reverse_support_limit
                )
            return 1.0

        heat = np.array(
            [
                float(internal),
                float(boundary),
                float(external),
                delta,
                -delta,
                float(internal + boundary + (new - old)),
            ]
        )
        return (
            y,
            changes,
            heat,
            effective,
            acceptance(m, factors[0]),
            acceptance(m ^ 1, factors[1]),
            float(new) - float(old) - delta,
        )

    return step


def scan(ir, ctx, ports, step):
    """Visit all site triples, both conformations and both directions on each shaft."""
    spec, cap = ir.discrete_jumps, ctx.switch_rings.max_ring_sites
    q = spec.molecule_quantum_uM
    tested = disabled = edges = naive_losses = raw_losses = wrong_state_losses = 0
    peak = {"log_rate": 0.0, "log_ratio_minus_heat": 0.0, "delta": 0.0}
    x = ir.signal0.copy()
    for j, state, cw in product(range(ir.n_shafts), range(2), range(2)):
        ctx.cw[j], ctx.ring_states[j] = cw, state
        for n in range(cap + 1):
            for k in range(n + 1):
                counts = (cap - n, n - k, k)
                first = ctx.ring_first + 3 * j
                x[first : first + 3] = np.array(counts) * q
                for m in range(8):
                    idx = j * 8 + m
                    rate = hooks.eval_ring_jump_propensity_cpu(spec, idx, x, ports, ctx)
                    tested += 1
                    src, dst = EDGES[m // 2][:: 1 - 2 * (m % 2)]
                    blocked = (
                        counts[src] == 0
                        or (cw and (n == 0 or (n == 1 and dst == 0)))
                        or (not cw and m in (6, 7))
                    )
                    if blocked:
                        assert rate == 0, (idx, counts, state, cw, rate)
                        disabled += 1
                        continue
                    assert rate > 0
                    if m % 2:
                        continue  # The reverse of each enabled edge is checked below.
                    y, _, heat, expected, pf, pr, naive = step(x, j, m, counts)
                    back = hooks.eval_ring_jump_propensity_cpu(spec, idx + 1, y, ports, ctx)
                    assert 0 < pf <= 1 and 0 < pr <= 1 and back > 0
                    nn = n + int(src == 0) - int(dst == 0)
                    kk = k + int(dst == 2) - int(src == 2)
                    delta = hooks.ring_delta_ell_cpu(ctx.switch_rings, j, n, k, nn, kk, state, cw)
                    peak["delta"] = max(peak["delta"], abs(delta - heat[3]))
                    peak["log_rate"] = max(peak["log_rate"], abs(math.log(rate * pf / expected)))
                    err = abs(math.log((rate * pf) / (back * pr)) - heat[-1])
                    peak["log_ratio_minus_heat"] = max(peak["log_ratio_minus_heat"], err)
                    # Three planted mistakes. Raw proposals omit thinning. At the
                    # old state the reverse may even be forbidden by a zero count.
                    raw_losses += int(abs(math.log(rate / back) - heat[-1]) > TOL)
                    stale = hooks.eval_ring_jump_propensity_cpu(spec, idx + 1, x, ports, ctx)
                    wrong_state_losses += int(
                        stale == 0 or abs(math.log((rate * pf) / (stale * pr)) - heat[-1]) > TOL
                    )
                    naive_losses += int(abs(naive) > TOL)
                    edges += 1
    assert tested == (cap + 1) * (cap + 2) // 2 * 4 * spec.n_ring_jump_channels
    assert tested == disabled + 2 * edges
    assert min(raw_losses, wrong_state_losses, naive_losses) > 0
    return dict(
        proposals=tested,
        disabled=disabled,
        reversible_edges=edges,
        planted_misses=dict(
            uncentered=naive_losses,
            raw_proposals=raw_losses,
            stale_reverse_proposal=wrong_state_losses,
        ),
        max_abs_error=peak,
    )


def events(ir, ctx, ports, step):
    """Accepted winners, rejected offers and two paths with the same net conversion."""
    spec = ir.discrete_jumps
    q, t = spec.molecule_quantum_uM, ctx.kb_t_pJ
    scale = 0.001 * ir.capacitor.gibbs_scale
    assert abs(scale * q / t - 1) < 2e-15
    n = spec.total_jump_channels
    haz, order = np.ones(n), np.zeros(n, dtype=np.uint32)
    accepted, rejected = set(), set()
    peak = 0.0

    def fire(x, j, m, accept=True):
        nonlocal peak
        r = 8 * j + m
        index = spec.n_jump_channels + r
        first = ctx.ring_first + 3 * j
        counts = tuple(round(float(x[i]) / q) for i in range(first, first + 3))
        y, port, expected, _, ratio, _, _ = step(x, j, m, counts)
        assert hooks.eval_ring_jump_propensity_cpu(spec, r, x, ports, ctx) > 0
        ext = np.zeros(len(ir.reactions))
        changes = np.zeros_like(ports)
        before = x.copy()
        thinned = m in (2, 5, 7)
        log_count = len(ctx.thinned_log_out)
        # Pick draws on each side of the independently computed threshold.
        # No empirical claim about the distribution of the PRNG is made.
        offset = spec.ring_binding_jumps.resolved_prng_channel_offset(
            spec.prng_channel_offset, spec.n_jump_channels
        )
        seed = next(
            key
            for key in range(256)
            if not thinned
            or (
                hooks.splitmix64_u01(
                    key, offset + 2 * r + 1, int(order[index]), spec.prng_seed_salt
                )
                < ratio
            )
            == accept
        )
        old_ord, old_haz = order.copy(), haz.copy()
        ok, *heat = hooks.fire_ring_jump_cpu(
            spec,
            index,
            0.0,
            x,
            ports,
            haz,
            order,
            changes,
            ir.signal_mu,
            ir.port_external,
            scale,
            seed,
            ctx,
            ext,
        )
        assert ok == accept
        old_ord[index] += 1
        np.testing.assert_array_equal(order, old_ord)
        assert math.isfinite(haz[index]) and 0 < haz[index] != old_haz[index]
        old_haz[index] = haz[index]
        np.testing.assert_array_equal(haz, old_haz)
        assert len(ctx.thinned_log_out) == log_count + int(thinned)
        if thinned:
            tp, channel, p = ctx.thinned_log_out[-1]
            assert (tp, channel) == (0.0, index) and abs(p - ratio) < TOL
        expected_ext = np.zeros_like(ext)
        if ok:
            accepted.add(r)
            expected_ext[ctx.ring_rxn_id[j, m // 2]] = -q if m % 2 else q
        else:
            rejected.add(r)
            assert heat == [0.0] * 6
        np.testing.assert_array_equal(ext, expected_ext)
        np.testing.assert_array_equal(x, y if ok else before)
        np.testing.assert_array_equal(changes, port if ok else np.zeros_like(port))
        norm = np.asarray(heat) / t
        assert np.all(np.isfinite(norm))
        if ok:
            peak = max(peak, float(np.max(np.abs(norm - expected))))
        return norm, changes

    ctx.cw.fill(1)
    for state, j, m in product(range(2), range(ir.n_shafts), range(8)):
        ctx.ring_states[j] = state
        x = ir.signal0.copy()
        if m in (2, 5, 7):
            fire(x, j, m, False)
        heat, p = fire(x, j, m)
        rev, pp = fire(x, j, m ^ 1)
        np.testing.assert_array_equal(p, -pp)
        np.testing.assert_allclose(x, ir.signal0, rtol=3e-16, atol=0)
        assert np.max(np.abs(heat + rev)) < TOL

    loops = []
    for path in ((2, 4), (2, 6, 0)):
        x = ir.signal0.copy()
        terms = [fire(x, 0, m) for m in path]
        net = sum(h for h, _ in terms)
        ports_net = sum(dp for _, dp in terms)
        rb = spec.ring_binding_jumps
        expected = ir.signal0.copy()
        expected[rb.local_ligand_indices[0]] -= q
        expected[rb.free_ligand_idx] += q
        np.testing.assert_allclose(x, expected, rtol=3e-16, atol=0)
        expected_ports = np.zeros_like(ports)
        for i, sign in ((rb.water_port_idx, -1), (rb.pi_port_idx, 1), (rb.proton_port_idx, 1)):
            expected_ports[i - ir.n_internal] = sign * (0.001 * q)
        np.testing.assert_array_equal(ports_net, expected_ports)
        assert abs(net[3]) < TOL and abs(net[-1]) > 1e-3
        loops.append(dict(channels=path, cooperative_kBT=net[3], total_kBT=net[-1]))
    assert abs(loops[0]["total_kBT"] - loops[1]["total_kBT"]) < TOL
    assert len(accepted) == 40 and len(rejected) == 15
    return dict(
        channels_accepted=len(accepted),
        channels_rejected=len(rejected),
        attempted=int(order.sum()),
        max_heat_error_kBT=peak,
        loops=loops,
    )


def boundaries(ir, ctx, ports):
    """Hold all other inputs fixed while testing three distinct refusal paths."""
    spec = ir.discrete_jumps
    q, rb = spec.molecule_quantum_uM, spec.ring_binding_jumps
    ctx.cw.fill(1)
    refused = 0
    for j in range(ir.n_shafts):
        base = j * 8
        x = ir.signal0.copy()
        # Unlike a zero count, exchanging half a copy between sites is invalid.
        i = ctx.ring_first + 3 * j
        x[i : i + 2] += np.array([0.5, -0.5]) * q
        try:
            hooks.eval_ring_jump_propensity_cpu(spec, base, x, ports, ctx)
        except ValueError as error:
            assert "invalid ring quantization" in str(error)
            refused += 1
        else:
            raise AssertionError("fractional site accepted")
        # Continuous reservoirs must stay strictly positive after a debit.
        x = ir.signal0.copy()
        x[rb.free_subunit_idx] = q
        for m in (0, 7):
            assert hooks.eval_ring_jump_propensity_cpu(spec, base + m, x, ports, ctx) == 0
        # Binding still generates proposals at and above the reservoir limits.
        # At one quantum every proposal loses. Above the ceiling the rate is invalid.
        for excess in (False, True):
            x = ir.signal0.copy()
            x[rb.local_ligand_indices[j]] = (
                ctx.switch_rings.local_support_limit + 2 * q if excess else q
            )
            assert hooks.eval_ring_jump_propensity_cpu(spec, base + 2, x, ports, ctx) > 0
            n, index = spec.total_jump_channels, spec.n_jump_channels + base + 2
            old = x.copy()
            hz, ordinals = np.ones(n), np.zeros(n, dtype=np.uint32)
            port, ext = np.zeros_like(ports), np.zeros(len(ir.reactions))
            try:
                ok, *heat = hooks.fire_ring_jump_cpu(
                    spec,
                    index,
                    0.0,
                    x,
                    ports,
                    hz,
                    ordinals,
                    port,
                    ir.signal_mu,
                    ir.port_external,
                    0.001 * ir.capacitor.gibbs_scale,
                    1,
                    ctx,
                    ext,
                )
            except ValueError as error:
                assert excess and "ERR_SUPPORT_BOUND_VIOLATION" in str(error)
                assert ordinals.sum() == 0 and np.all(hz == 1)
            else:
                assert not excess and not ok and heat == [0.0] * 6
                assert ordinals[index] == 1 and ctx.thinned_log_out[-1][-1] == 0.0
            np.testing.assert_array_equal(x, old)
            assert not port.any() and not ext.any()
    return dict(
        fractional_refusals=refused,
        depletion_locks=2 * ir.n_shafts,
        zero_acceptances=ir.n_shafts,
        support_violations=ir.n_shafts,
    )


def optical_context(capacity):
    """Scale checks only. No individual site's trajectory, rates or heat are inferred."""
    source = Path(__file__).with_name("data") / "cooperative_ring.json"
    studies = {d["id"]: d for d in json.loads(source.read_text())["datasets"]}
    counts = {key: d["ccw_mean"] / d["cw_mean"] for key, d in studies.items() if "ccw_mean" in d}
    # The two brightness standards differ. Never combine them into one dose curve.
    tao = studies["tao2023_cw_chey@1"]
    k = tao["cw_bound_high_bias_approx"]
    return dict(
        ccw_over_cw_group_means=counts,
        fixture_capacity=capacity,
        high_CW_estimate=k,
        excess_if_one_site_per_reporter=max(0, k - capacity),
    )


def run():
    ir, ctx, ports = fixture()
    step = reference(ir, ctx, ports)
    rates = scan(ir, ctx, ports, step)
    jumps = events(ir, ctx, ports, step)
    limits = boundaries(ir, ctx, ports)
    passed = max(*rates["max_abs_error"].values(), jumps["max_heat_error_kBT"]) <= TOL
    print(
        json.dumps(
            dict(
                tolerance=TOL,
                offset=OFFSET,
                rates=rates,
                events=jumps,
                limits=limits,
                passed=passed,
                optical_context_unscored=optical_context(ir.switch_rings.max_ring_sites),
            ),
            indent=2,
            allow_nan=False,
        )
    )
    return int(not passed)


if __name__ == "__main__":
    with localcontext() as context:
        context.prec = 60
        raise SystemExit(run())
