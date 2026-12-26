"""D562 Hook D. Controlled CPU marks, Gibbs refreshes, site transfers and verifier limits."""

import argparse
import json
import math
from decimal import Decimal as D
from decimal import localcontext
from itertools import product

import numpy as np

from cells.execution.cuda_fused import hooks
from cells.execution.cuda_fused.graph_ir import ReactionSpec

N = 34
KBT = 4.1e-9  # pJ
Q = 0.125  # µM per site, exactly representable


def ring(pairs, *, mode="audit_only", coupled=False, zero=False, offset=0.0):
    rates = np.zeros((1, len(pairs), 2, 2))
    logs = np.zeros_like(rates)
    for n, (f, r) in enumerate(pairs):
        rates[0, n, 0, 0], rates[0, n, 1, 1] = f, r
        if min(f, r) > 0:
            gap = float(D(r).ln() - D(f).ln()) + offset
            logs[0, n, 0, 0], logs[0, n, 1, 1] = gap, -gap
    weights = np.ones_like(rates)
    if mode == "boltzmann_ring_flip":
        weights[:] = [[0.5, -0.125], [-0.25, 0.125]]
        # Inactive mark entries are independent fields for the conditional redraw.
        # Deliberately distinguish bit 0 and bit 1.
        logs[:, :, 1, 0] = 0.25
        logs[:, :, 0, 1] = 0.5
    return hooks.SwitchRingSpec.create(
        n_shafts=1,
        max_ring_sites=len(pairs) - 1,
        refresh_streams_per_shaft=2,
        refresh_rates_s=[4.0],
        ring_weight_table=weights,
        switch_rate_table=rates,
        switch_log_table=logs,
        entry_bound_rate_s=max(8.0, float(rates.max())),
        exit_bound_rate_s=max(8.0, float(rates.max())),
        refresh_transition_mode=mode,
        ring_occupancy_mode="complement_empty",
        refresh_step_deltas=(1, -1),
        refresh_couple_direction_log=coupled,
        continuous_ring_exchange_disabled=True,
        allow_zero_ring_species=zero,
    )


def marks():
    pairs = [(1.0, 4.0), (2.0, 2.0), (4.0, 1.0), (0.0, 0.0)]
    spec = ring(pairs)
    assert not spec.verify(1)
    cases = 0
    heats = {}
    for n, state, sign in product(range(4), (0, 1), (-1, 1)):
        rate = pairs[n][state] if sign == 1 - 2 * state else 0.0
        for draw in (0.0, 0.125, 0.25, 0.5, 1.0, math.nextafter(rate / 8, 0.0) if rate else 0.75):
            hit = D(draw) < D(rate) / 8
            nxt = 1 - state if hit else state
            ok, switched, new, token, heat, err = hooks.eval_reversible_mark_switch_cpu(
                spec, 0, n, state, sign, draw, kb_t_pJ=KBT
            )
            assert (ok, switched, new, token, err) == (True, hit, nxt, sign if hit else 0, 0)
            if hit:
                f, r = pairs[n]
                expected = D(KBT) * sign * (D(f) / D(r)).ln()
                assert abs(D(heat) - expected) <= D("2e-24")
                heats[n, sign] = heat
            else:
                assert heat == 0
            replay = hooks.eval_imposed_direction_tape_cpu(
                [token],
                0,
                spec,
                0,
                n,
                state,
                kb_t_pJ=KBT,
                event_time_s=0.01,
                mark_token=sign,
                expected_schedule=np.array([[0.01, 0, sign]]),
            )
            assert replay == (True, hit, nxt, heat, 0)
            cases += 1
    for n in range(3):
        assert heats[n, 1] + heats[n, -1] == 0
    cycle = (heats[0, 1] + heats[2, -1]) / KBT
    assert abs(D(cycle) + D(16).ln()) < D("1e-15")
    # Exact midpoint quadrature for integer rates against an 8/s proposal clock.
    # Recover the stationary weight independently from accepted proposal counts.
    for n, (f, r) in enumerate(pairs[:3]):
        counts = [
            sum(
                hooks.eval_reversible_mark_switch_cpu(spec, 0, n, st, 1 - 2 * st, (i + 0.5) / 8)[1]
                for i in range(8)
            )
            for st in (0, 1)
        ]
        assert counts == [f, r]
        assert counts[0] / sum(counts) == [0.2, 0.5, 0.8][n]
        # Mix the engine acceptance fractions over Poisson proposal counts.
        # The 70-digit sum truncates after 127. No random generator or fitting.
        for hits, rate in zip(counts, (f, r), strict=True):
            for dt in (D("0.1"), D("0.5"), D(1)):
                mean = 8 * dt
                terms = ((mean * (1 - D(hits) / 8)) ** i / math.factorial(i) for i in range(128))
                assert abs((-mean).exp() * sum(terms) - (-D(rate) * dt).exp()) < D("1e-60")
    return {
        "dwell_survivals": 18,
        "marks_and_replays": cases,
        "bias_grid_proposals": 48,
        "fixed_cycles": 3,
        "changed_cycle_kBT": cycle,
    }


def refreshes():
    checked = 0
    for coupled in (False, True):
        spec = ring([(4.0, 1.0)] * (N + 1), mode="boltzmann_ring_flip", coupled=coupled)
        assert not spec.verify(1)
        for k, bit in product((0, 1, 3, 6, 10, 20, 30), (0, 1)):
            x = Q * np.array([2, N - k - 2, k])
            # log weight difference for the fixture, including the direction table.
            gap = (D(k) - 3) / 4
            if coupled:
                gap += D(4).ln() + (D("0.25") if bit == 0 else D("-0.5"))
            p = gap.exp() / (1 + gap.exp())
            trk = hooks.ThinningTrackerCpu()
            for state in (0, 1):
                # Bracket the exact threshold without assuming correctly rounded exp.
                for draw in (float(p) - 1e-12, float(p) + 1e-12):
                    out = hooks.apply_refresh_transition_cpu(
                        spec,
                        trk,
                        checked + 1.0,
                        0,
                        draw,
                        x,
                        state,
                        ring_first=0,
                        unit_to_uM=Q,
                        native_dir_bit=bit,
                        kb_t_pJ=KBT,
                    )
                    nxt = int(D(draw) < p)
                    assert out.ok and out.new_ring_state == nxt
                    assert out.did_transition == out.accepted == (state != nxt)
                    assert out.delta_G_pJ == -out.transition_heat_pJ
                    assert abs(D(out.transition_heat_pJ) - D(KBT) * gap * (nxt - state)) < D(
                        "1e-23"
                    )
                    checked += 1
    return {"conditional_redraws": checked}


def sites():
    # Compute ideal endpoint free energies directly. The third species never moves.
    def g(i, mu):
        c = D(Q) * i
        return c * (mu + c.ln() - 1) if i else D(0)

    def energy(e, u):
        return (g(e, 1) + g(u, -1)) / 1000

    moved = refused = 0
    worst = 0.0
    for allow_zero in (False, True):
        spec = ring([(1.0, 1.0)] * (N + 1), mode="occupancy_step", zero=allow_zero)
        assert not spec.verify(1)
        lo = 0 if allow_zero else 1
        for e in range(lo, N + 1):
            for u in range(lo, N - e + 1):
                k = N - e - u
                if k < lo:
                    continue
                for sid, step in enumerate((1, -1)):
                    start = Q * np.array([e, u, k])
                    x = start.copy()
                    out = hooks.apply_refresh_transition_cpu(
                        spec,
                        hooks.ThinningTrackerCpu(),
                        0.01,
                        sid,
                        0.0,
                        x,
                        0,
                        ring_first=0,
                        unit_to_uM=Q,
                        gibbs_scale=1.0,
                        signal_mu=[1.0, -1.0, 0.0],
                    )
                    if min(e - step, u + step) < lo:
                        assert not out.ok and out.err_code == hooks.ERR_SUPPORT_BOUND_VIOLATION
                        assert np.array_equal(x, start)
                        refused += 1
                        continue
                    assert out.ok and out.did_transition and out.applied_delta_n == step
                    assert np.array_equal(x, Q * np.array([e - step, u + step, k]))
                    n = hooks.compute_ring_occupancy_cpu(
                        x,
                        0,
                        ring_first=0,
                        max_ring_sites=N,
                        unit_to_uM=Q,
                        ring_occupancy_mode="complement_empty",
                    )
                    assert n == u + k + step and x.sum() == N * Q
                    assert out.transition_heat_pJ == -out.delta_G_pJ
                    error = abs(
                        D(out.transition_heat_pJ) - energy(e, u) + energy(e - step, u + step)
                    )
                    assert error <= D("2e-18")
                    worst = max(worst, float(error))
                    moved += 1
    return {"moves": moved, "refused_unchanged": refused, "max_heat_error_pJ": worst}


def jump_errors(f, r, offset):
    # Same reversible pair on Hook C, with q = 1 and matching parent and site potentials.
    jump = hooks.DiscreteJumpSpec.create(
        molecule_quantum_uM=1.0,
        species_indices=[0, 1],
        initial_copies=[1, 1],
        src_species=[0, 1],
        dst_species=[1, 0],
        cofactor_in=[-1, -1],
        cofactor_out=[-1, -1],
        parent_rxn_id=[0, 0],
        parent_rxn_sign=[1, -1],
        team_class=[0, 0],
        direction=[0, 0],
        is_reverse=[0, 1],
        rate_const=[f, r],
        n_activity_groups=1,
        channel_group=[0, 0],
        group_team_class=[0],
        group_shift_delta=[[0.0]],
        remainder_mode="evolving",
        chemistry_integrator="midpoint",
    )
    parent = ReactionSpec(0, "site", (0,), (1,), f, r)
    mu = float(D(f).ln() - D(r).ln()) + offset
    return jump.verify(
        2, 2, 1, 1, [parent], np.array([1.75, 1.25]), 1000.0, signal_mu=np.array([mu, 0.0])
    )


def limits():
    rows = []
    # Every input rate is a finite normal power of two. Shift both logs in opposite
    # directions for the bad switch table, preserving zero cycle heat on purpose.
    for a, b in ((0, 0), (2, 0), (-1022, 3), (3, -1022), (-540, 540), (540, -540)):
        f, r = 2.0**a, 2.0**b
        for name, offset in product(("mark", "jump"), (0.0, 0.25)):
            try:
                errors = (
                    ring([(f, r)] * 2, offset=offset).verify(1)
                    if name == "mark"
                    else jump_errors(f, r, offset)
                )
                result = "refused" if errors else "accepted"
            except ValueError as exc:
                result = str(exc)
            expected = "refused" if offset else "accepted"
            rows.append(
                dict(
                    pair=name,
                    exponents=[a, b],
                    offset=offset,
                    expected=expected,
                    actual=result,
                    passed=result == expected,
                )
            )
    return {"cases": len(rows), "failed": sum(not row["passed"] for row in rows), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limits", action="store_true", help="Audit both rate-ratio verifiers")
    args = parser.parse_args()
    with localcontext() as ctx:
        ctx.prec = 70
        result = limits() if args.limits else {**marks(), **refreshes(), **sites()}
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(int(bool(result.get("failed"))))
