"""D562 Hook C. Independent site energy and integer inventories on the CPU implementation."""

import argparse
import itertools
import json
import math
from dataclasses import replace
from decimal import Decimal as D
from decimal import localcontext

import numpy as np

from cells.execution.cuda_fused import hooks
from cells.execution.cuda_fused.graph_ir import ReactionSpec

MU = np.array([math.log(2), 0.0])
SCALE = 2.5
DT = 1 / 512


def energy(x, z, q):
    """Two site energies in pJ, using integer factorials and unrounded remainders."""
    discrete, smooth = D(0), D(0)
    for amount, count, mu in zip(x, z, MU, strict=True):
        m = int(count)
        y = D(float(amount)) - m * D(q)
        assert y > 0
        discrete += D(q) * (m * (D(float(mu)) + D(q).ln()) + D(math.factorial(m)).ln())
        smooth += y * (D(float(mu)) + y.ln() - 1)
    return tuple(v * D(SCALE) / 1000 for v in (discrete, smooth))


def trajectory(q, counts, method, smooth, channel):
    # One reversible site pair, without cofactors, boundary ports or applied work.
    z = np.array(counts, dtype=np.int32)
    x = z * q + np.array([0.75, 0.25])
    spec = hooks.DiscreteJumpSpec.create(
        molecule_quantum_uM=q,
        species_indices=[0, 1],
        initial_copies=z,
        src_species=[0, 1],
        dst_species=[1, 0],
        cofactor_in=[-1, -1],
        cofactor_out=[-1, -1],
        parent_rxn_id=[0, 0],
        parent_rxn_sign=[1, -1],
        team_class=[0, 0],
        direction=[0, 0],
        is_reverse=[0, 1],
        rate_const=[2 / q, 1 / q],
        n_activity_groups=1,
        channel_group=[0, 0],
        group_team_class=[0],
        group_shift_delta=[[0.0]],
        remainder_mode="evolving",
        chemistry_integrator=method,
    )
    parent = ReactionSpec(0, "site", (0,), (1,), 2.0, 1.0)
    errors = spec.verify(2, 2, 1, 1, [parent], x, 1000 / q, signal_mu=MU)
    assert not errors, errors

    def rhs(a, _, copies):
        u, v = a - copies * q
        f = (2 * u - v) if smooth else 0.0
        return np.array([-f, f])

    # Prescribed integrated hazard thresholds select neither, one or both directions.
    thresholds = np.full(2, 10.0)
    if channel in ("forward", "both"):
        thresholds[0] = 1e-5
    if channel in ("reverse", "both"):
        thresholds[1] = 2e-4
    out = hooks.step_hybrid_discrete_jump_cpu(
        spec,
        h_chem=DT,
        x=x,
        p_mid=np.array([]),
        copies=z,
        remaining=thresholds,
        fired=np.zeros(2, np.uint32),
        prng_key=1234,
        signal_mu=MU,
        port_external=np.array([], np.int32),
        gibbs_scale=SCALE,
        eval_cont_rhs=rhs,
        eval_group_modifiers=lambda *_: (np.array([0.5]), None, 1.0),
        max_jump_log=32,
    )
    # The independent ledger follows the reported event order, including any renewals.
    assert not out.jump_log_overflow and len(out.jump_log) == out.total_jumps
    if channel == "neither":
        assert out.total_jumps == 0
    elif channel in ("forward", "reverse"):
        src0 = int(channel == "reverse")
        if counts[src0]:
            assert out.jump_log and out.jump_log[0][1] == src0
        else:
            assert out.total_jumps == 0
    replay = z.copy()
    expected_jump = D(0)
    for _, src in out.jump_log:
        dst = 1 - src
        assert replay[src] > 0
        expected_jump += (
            D(SCALE)
            * D(q)
            / 1000
            * (
                D(float(MU[src]))
                - D(float(MU[dst]))
                + (D(int(replay[src])) / D(int(replay[dst] + 1))).ln()
            )
        )
        replay[src] -= 1
        replay[dst] += 1
    assert np.array_equal(replay, out.copies) and int(out.copies.sum()) == sum(counts)
    np.testing.assert_array_equal(out.fired, np.bincount([e for _, e in out.jump_log], minlength=2))
    assert abs(float(out.x.sum() - x.sum())) < 2e-15
    # Analytic y_0(t) for the linear system tests smooth evolution independently.
    target = 1 / 3 + (0.75 - 1 / 3) * math.exp(-3 * DT) if smooth else 0.75
    dy = float(np.max(np.abs(out.rem_conc - np.array([target, 1 - target]))))
    smooth_tol = 2e-8 if method == "midpoint" else 3e-11
    assert dy < (smooth_tol if smooth else 2e-15)
    np.testing.assert_allclose(out.x - out.copies * q, out.rem_conc, rtol=0, atol=2e-15)
    ledger = D(0)
    for a, cp, sign in ((x, z, -1), (out.x, out.copies, 1)):
        reference = energy(a, cp, q)
        ledger += sign * sum(reference)
        actual = hooks.separable_free_energy_pJ(spec, a, cp, MU, SCALE)
        np.testing.assert_allclose(actual, [float(t) for t in reference], atol=2e-17, rtol=0)
    residual = float(abs(ledger + D(float(out.disc_signal_pJ))))
    jump_error = float(abs(expected_jump - D(float(out.jump_heat_total_pJ))))
    assert residual < 2e-17 and jump_error < 2e-17
    return dict(
        q=q,
        copies=counts,
        method=method,
        smooth=smooth,
        trigger=channel,
        events=out.total_jumps,
        remainder_error_uM=dy,
        residual_pJ=residual,
        jump_error_pJ=jump_error,
    )


def paths():
    with localcontext() as ctx:
        ctx.prec = 70
        rows = [
            trajectory(*args)
            for args in itertools.product(
                (0.125, 1000 / 602214.076),
                ((1, 0), (0, 1), (3, 5), (12, 2)),
                ("midpoint", "rk3_simpson"),
                (False, True),
                ("neither", "forward", "reverse", "both"),
            )
        ]
    assert {0, 1, 2} <= {r["events"] for r in rows}
    return dict(passed=len(rows), rows=rows)


def study():
    """Keep all concentration, extent and heat records fixed. Change only final copies."""
    from tests.unit.test_cuda_fused_backend import (
        VIEW_ROW,
        _make_hook_c_ir,
        build_minimal_swimmer_ir,
    )

    base = _make_hook_c_ir(build_minimal_swimmer_ir(include_site_classes=True))
    dj = replace(
        base.discrete_jumps,
        replaces_continuous_site_pairs=False,
        remainder_mode="evolving",
        chemistry_integrator="rk3_simpson",
    )
    q = dj.molecule_quantum_uM
    # Verify the two disconnected site groups used for the exchange control.
    groups = (slice(0, 4), slice(4, 8))
    assert dj.n_jump_species == 8
    assert {tuple(sorted(edge)) for edge in zip(dj.src_species, dj.dst_species, strict=True)} == {
        (0, 1),
        (1, 2),
        (2, 3),
        (4, 5),
        (5, 6),
        (6, 7),
    }
    rows = []

    def score(name, initial, final, alpha=None):
        x, species = base.signal0.copy(), list(base.species)
        if alpha is not None:
            sp = int(dj.species_indices[0])
            x[sp] = q * (1 + alpha)
            species[sp] = replace(species[sp], initial=float(x[sp]))
        ir = replace(
            base,
            signal0=x,
            species=tuple(species),
            discrete_jumps=replace(dj, initial_copies=initial),
        )._rehash()
        assert ir.verify().ok, ir.verify().errors
        seed = ir.start_delta
        view = np.zeros((1, len(VIEW_ROW)))
        view[0, VIEW_ROW["voltage_mV"]] = ir.capacitor.v0 * 1000
        view[0, VIEW_ROW["minimum_energy_ratio"]] = 5.0
        view[0, VIEW_ROW["minimum_biochemical_uM"]] = min(
            hooks.continuous_remainder_concentrations(ir.discrete_jumps, x, initial)
        )
        before = [int(initial[g].sum()) for g in groups]
        after = None if final is None else [int(final[g].sum()) for g in groups]
        result = ir.audit_batch(
            x,
            seed,
            view,
            seed[None, :],
            x[None, :],
            np.zeros((1, ir.n_reactions)),
            final_cycles=np.zeros((1, ir.n_cycles)),
            mode="study",
            view_row=VIEW_ROW,
            final_jump_copies=None if final is None else final[None, :],
        )
        expected = before == after
        rows.append(
            dict(
                name=name,
                alpha=alpha,
                before=before,
                after=after,
                expected_accept=expected,
                accepted=bool(result.passed),
                residual_pJ=(result.max_world_pJ if math.isfinite(result.max_world_pJ) else None),
                unmeasured=list(result.unmeasured_checks),
                passed=bool(result.passed) == expected,
            )
        )

    z = dj.initial_copies.copy()
    z[0] -= 1
    score("unchanged", z, z)
    score("missing_record", z, None)
    moved = z.copy()
    moved[[0, 4]] = z[[4, 0]]
    score("disconnected_swap", z, moved)
    # At this positive remainder ratio the 1- and 0-copy free energies coincide.
    lo, hi = 0.0, 1.0
    for _ in range(60):
        a = (lo + hi) / 2
        if (a + 1) * math.log1p(a) - a * math.log(a) < 1:
            lo = a
        else:
            hi = a
    z[0] = 1
    lost = z.copy()
    lost[0] = 0
    score("one_copy_unchanged", z, z, a)
    score("one_copy_loss", z, lost, a)
    score("loss_off_root", z, lost, 0.125)
    return dict(passed=sum(r["passed"] for r in rows), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit", action="store_true", help="Test rejection of invalid final copies"
    )
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    report = study() if parser.parse_args().audit else paths()
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(int(report["passed"] != len(report["rows"])))
