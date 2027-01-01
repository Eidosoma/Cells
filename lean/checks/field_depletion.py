"""Stress the FR-84 return from positive endpoints, with and without a passive history.

The target is the sum of the supplied endpoints, rounded once. The old sorted
one-word debit sum remains a diagnostic. --trajectory N uses the public runner with N moving
nearest ports. No checkpoint edits are made. A deep residual is a numerical probe,
not a molecular concentration claim. --recovery tests the existing compensated
addition primitive with synthetic shares, independently of either runner.
--debits requires exact final stock for eight ports.
--compensated applies the existing two-word primitive directly to those postings.
--pairing distinguishes regrouping from changing the order of equal postings.
--split keeps the error of each subtraction and posts withdrawals before credits.
"""

import argparse
import copy
import json
import math
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import accumulate, permutations

import jax
import jax.numpy as jnp
import numpy as np
from buffered_field_mixing import buffered_host

from cells.definitions.pump_composite_spec import control_values
from cells.definitions.specs import parse_spec
from cells.execution.errors import NumericalError
from cells.execution.windows import WindowPolicy, iter_windows
from cells.kinds import passive_routes
from cells.numerics import continuum_grid as grid
from cells.numerics.surface_imex import ARS222_ID
from cells.operators import continuum_field_exchange as field
from cells.registry.models import get_model
from tests.unit.test_species_exchange import _fr84_raw

# Amounts in ticks of 2^-56 fmol, on a 1 fmol voxel. Two and four equal shares
# are exact. The two tied quarter-shares round their individual debits up.
TICK = 2.0**-56
CASES = {
    "two_exact": (4, 4),
    "four_exact": (2, 2, 2, 2),
    "four_mixed": (1, 1, 2, 4),
    "four_ties": (1, 1, 1, 1),
    "ordinary": (2**50,) * 4,
}


def ledger(ends):
    """Round once per specified addition. Keep the physical target separate."""
    origin = Fraction(1, len(ends))
    stocks = [Fraction(float(x)) for x in ends]
    assert all(0 < x <= origin for x in stocks)
    debits = [float(origin - x) for x in stocks]
    total, sequential = 0.0, 1.0
    for debit in sorted(debits):
        total = float(Fraction(total) + Fraction(debit))
        sequential = float(Fraction(sequential) - Fraction(debit))
    return {
        "endpoints_fmol": list(map(float, ends)),
        "exact_sum_fmol": str(sum(stocks)),
        "target_fmol": float(sum(stocks)),
        "slot_debits_hex": [x.hex() for x in debits],
        "zero_buffer_fmol": float(1 - Fraction(total)),
        "stock_first_fmol": sequential,
    }


def matches(record, expected):
    if expected <= 0:
        return not record["accepted"] and record["restored"]
    return record["accepted"] and record["stored_fmol"] == expected


def kernel_cases(cases=CASES, *, reverse=True):
    """One active voxel. Buffered cases transfer H with no change to total binder."""
    bp = buffered_host()
    jbp = bp._replace(**{k: jnp.asarray(getattr(bp, k)) for k in bp._fields if k != "is_general"})
    for storage, chemistry, kernel in [
        ("total", "neutral", grid.unstage_ports_overlapping),
        ("total", "buffered", grid.unstage_ports_buffered),
        ("increment", "neutral", grid.unstage_ports_overlapping_increment),
        ("increment", "buffered", grid.unstage_ports_buffered_increment),
    ]:
        buffered = chemistry == "buffered"
        inc = storage == "increment"

        # Capture only the closure constants, mirroring the native buffered reader.
        def evaluate(*args, xp, kernel=kernel, buffered=buffered):
            closure = ((bp if xp is np else jbp),) if buffered else ()
            return kernel(*args, 1.0, 310.0, *closure, xp=xp)

        compiled = jax.jit(lambda *args, fn=evaluate: fn(*args, xp=jnp))
        for name, ticks in cases.items():
            n = len(ticks)
            orderings = [list(range(n))]
            if reverse:
                orderings.append(list(reversed(range(n))))
            for order in orderings:
                ends = np.array(ticks)[order] * TICK
                ref = ledger(ends)
                final = ends[None, :]
                if buffered:
                    final = np.vstack((final, np.full(n, 1 / n)))
                starts = np.full_like(final, 1 / n)
                stock = np.ones((len(starts), 1, 1, n + 1))
                base = (np.zeros(len(starts)),) if inc else ()
                indices = np.ones((n, 1), dtype=np.int64)
                change = starts - final
                args = (
                    stock,
                    *base,
                    indices,
                    np.ones((n, 1)),
                    np.full(n, 1 / n),
                    starts,
                    change if inc else final,
                )
                # With a debit-only input a vanished individual stage endpoint
                # is already outside the kernel domain before any scatter.
                eligible = not inc or bool(np.all(starts - change > 0))
                if inc and eligible:
                    # Only compare with the original endpoint if it survives
                    # conversion to the increment kernel's debit-only input.
                    assert all(
                        Fraction(1, n) - Fraction(float(delta)) == Fraction(float(end))
                        for delta, end in zip(change[0], ends, strict=True)
                    )
                expected = ref["target_fmol"] if eligible else 0.0
                historical = ref["zero_buffer_fmol"] if eligible else 0.0
                for backend, values in (
                    ("numpy", evaluate(*args, xp=np)),
                    ("jax_cpu", compiled(*args)),
                ):
                    out, heat, _, _, debit, ok = map(np.asarray, values)
                    stored = float(out.ravel()[1])
                    fixed = stock.copy()
                    fixed.ravel()[1] = stored
                    assert np.array_equal(out, fixed)
                    if ok:
                        assert np.array_equal(debit[:, :, 0], change)
                        assert np.isfinite(heat).all() and np.all(heat >= 0)
                    result = {
                        "accepted": bool(ok),
                        "stored_fmol": stored,
                        "restored": None
                        if ok
                        else bool(np.array_equal(out, stock) and not debit.any()),
                    }
                    yield {
                        "case": name,
                        "order": order,
                        "storage": storage,
                        "chemistry": chemistry,
                        "backend": backend,
                        "individual_stages_positive": eligible,
                        **ref,
                        **result,
                        "matches_endpoint_or_rollback": matches(result, expected),
                        "matches_zero_buffer": matches(result, historical),
                    }


# A second membrane connects each 1 pL receiver to a fixed bath. None of
# these settings is fitted to an experimental observation.
DT, BLOCK, RAMP = 2.0**-8, 1024, 128
LOW = 2.0**-8
TRAJECTORIES = {
    1: [(0.105,)],
    2: [(0.068,) * 2],
    4: [(0.050, 0.050, 0.048, 0.0475), (0.048,) * 4],
}


def world(rates, bath):
    """Two field intervals. Rest in separate voxels, then share voxel 1."""
    n = len(rates)
    width = max(4, n + 1)
    spacing = [1e-4, 1e-5, 1e-6]

    def position(i):
        return [(i + 0.5) * spacing[0], spacing[1] / 2, spacing[2] / 2]

    def motion(i):
        return [
            {"time": 0.0, "position_m": position(i)},
            {"time": BLOCK * DT, "position_m": position(1)},
        ]

    raw = _fr84_raw(
        c_cell=LOW,
        grid_shape=(width, 1, 1),
        spacing_m=spacing,
        bc_x="neumann",
        bc_y="neumann",
        bc_z="neumann",
        diffusivity=0.0,
        footprint="nearest",
        k_exch=BLOCK,
        dt=DT,
        end=2 * BLOCK * DT,
        init_pos=position(0),
        waypoints=motion(0),
        solver=ARS222_ID,
        c_grid_init={
            "form": "explicit_array",
            "concentration_mM": [LOW, 1.0] + [LOW] * (width - 2),
        },
        extra_ports=[
            {
                "id": f"p{i}",
                "outside_node": f"port_{i}",
                "footprint": {"law": "nearest"},
                "exchange_interval_steps": BLOCK,
                "initial_position_m": position(i + 1),
                "waypoints": motion(i + 1),
            }
            for i in range(1, n)
        ],
    )
    model = raw["model"]
    if n > 1:
        model["operators"][0]["overlap_mode"] = field.OVERLAP_PARTITIONED
    model["closure"]["gauge_reference"] = None
    external = copy.deepcopy(model["extracellular"][0])
    external.update(id="drain", reservoir=True)
    external["initial_amount_fmol"]["S"] = bath
    model["extracellular"].append(external)
    raw["execution"].update(capacity=n, extracellular_capacity=n + 1, membrane_capacity=2 * n)
    routes = model[passive_routes.MODEL_KEY]
    template = routes.pop()
    membranes = model["membranes"]
    for i in range(1, n):
        cell = copy.deepcopy(model["cells"][0])
        cell["id"] = f"cell_{i}"
        model["cells"].append(cell)
        membranes[i]["inside"] = cell["id"]
    for i in range(n):
        other = copy.deepcopy(membranes[i])
        other.update(id=f"bath_{i}", outside="drain")
        membranes.append(other)
    controls = []
    for j, mem in enumerate(membranes):
        assert mem["area_m2"] == 1e-10
        # r = P A dt / (1 pL), with P in m/s.
        routes.append(
            dict(
                template,
                id=f"route_{j}",
                patch=mem["id"],
                permeability_m_per_s=rates[j % n] / 1e5 / DT,
            )
        )
        schedule = [{"time": 0.0, "availability": 0.0}] + [
            {"time": (BLOCK + i) * DT, "availability": (i + 1) / RAMP} for i in range(RAMP)
        ]
        controls.append({"membrane_id": mem["id"], "schedule": schedule})
    raw["experiment"]["membrane_controls"] = controls
    return parse_spec(raw)


def passive_reference(n, rate, bath):
    """Independent affine ARS polynomial via the two-Euler average in FieldDepletion."""
    with localcontext() as ctx:
        ctx.prec = 72
        b = Decimal(bath)
        x, y = Decimal(1), Decimal(LOW)
        for j in range(BLOCK):
            a = Decimal(rate) * min(j + 1, RAMP) / RAMP
            assert 0 <= n * a <= 1 and 2 * a <= 1
            u, v = x, y
            for _ in range(2):
                u, v = u + a * n * (v - u), v + a * (u + b - 2 * v)
            x, y = (x + u) / 2, (y + v) / 2
            assert x >= b and y >= b
        return float(x / n)


def port_stocks(state, p):
    row = int(p.field_species_rows[0])
    ids = p.field_port_outside_slots
    stocks = (
        p.extracellular_amount_reference[row, ids] + state.extracellular_amount_increment[row, ids]
    )
    return np.asarray(stocks).tolist()


def last_input(spec, checkpoint):
    """Reconstruct the last public half-step input from a checked prefix, in NumPy."""
    model = get_model(spec.model)
    (op,) = model.operators
    p, before = jax.tree.map(np.asarray, (checkpoint.layout, checkpoint.state))
    controls = control_values(spec, [checkpoint.time])
    control = type(controls)(*(a[0] for a in controls))
    current, event_ok = op.event(before, control, p, xp=np)
    first, first_ok = model._half_step(op, current, DT / 2, control, p, xp=np)
    inner, inner_ok = model.inner.imex_step(
        model.inner.inner_state(first),
        DT,
        model.control_view(control, first, p, xp=np),
        model.view(p, first, xp=np),
        xp=np,
    )
    assert event_ok and first_ok and inner_ok
    return op, first._replace(**inner._asdict()), control, p


def boundary_record(before, result, p, ref):
    after, ok = result
    restored = None
    if ok:
        np.testing.assert_array_equal(port_stocks(after, p), ref["endpoints_fmol"])
        recorded = np.asarray(after.field_last_interval_uptake_fmol).ravel()
        assert [float(x).hex() for x in recorded] == ref["slot_debits_hex"]
    else:
        restored = all(
            np.asarray(x).tobytes() == np.asarray(y).tobytes()
            for x, y in zip(jax.tree.leaves(before), jax.tree.leaves(after), strict=True)
        )
    return {
        "accepted": bool(ok),
        "stored_fmol": float(np.asarray(after.field_amount_fmol).ravel()[1]),
        "restored": restored,
    }


def trajectory(rates, bath, compiled):
    n = len(rates)
    spec = world(rates, bath)
    windows = iter_windows(spec, WindowPolicy(window_steps=2 * BLOCK - 1))
    cp = next(windows).final
    assert cp.step_index == 2 * BLOCK - 1 and cp.time == (2 * BLOCK - 1) * DT
    op, last, ctrl, p = last_input(spec, cp)
    assert p.field_voxel_volume_pL == 1 and np.all(last.field_anchored_voxels == 1)
    assert (
        np.all(last.field_stage_in_amount_fmol == 1 / n) and last.field_amount_fmol.ravel()[1] == 1
    )
    ends = port_stocks(last, p)
    ref = ledger(ends)
    predicted = [passive_reference(n, r, bath) for r in rates]
    # Never use the reference trajectory to compute the actual boundary debit.
    # Score the two backends with exactly the same post-transport inputs.
    inputs = (last, ctrl, p)
    host = boundary_record(last, op.half_step(last, DT / 2, ctrl, p, xp=np), p, ref)
    device = boundary_record(last, compiled(op, *jax.tree.map(jnp.asarray, inputs)), p, ref)
    try:
        final = next(windows).final
    except NumericalError as exc:
        msg = str(exc)
        if f"domain failure on [{cp.time}, {2 * BLOCK * DT}]" not in msg:
            raise
        public = {"accepted": False, "error": msg}
    else:
        assert final.step_index == 2 * BLOCK and final.time == 2 * BLOCK * DT
        assert next(windows, None) is None
        public = {
            "accepted": True,
            "stored_fmol": float(final.state.field_amount_fmol.ravel()[1]),
            "endpoints_fmol": port_stocks(final.state, final.layout),
        }
    same = public["accepted"] == device["accepted"] and (
        not public["accepted"]
        or (public["stored_fmol"] == device["stored_fmol"] and public["endpoints_fmol"] == ends)
    )

    def both_match(expected):
        return same and matches(host, expected) and matches(device, expected)

    return {
        "rate_dt": rates,
        "bath_mM": bath,
        "prefix_steps": cp.step_index,
        "reference_port_fmol": predicted,
        **ref,
        "numpy": host,
        "jax_cpu": device,
        "checked_run": public,
        "run_agrees_with_boundary": same,
        "matches_endpoint_or_rollback": both_match(ref["target_fmol"]),
        "matches_zero_buffer": both_match(ref["zero_buffer_fmol"]),
    }


def histories(n):
    compiled = jax.jit(lambda op, s, c, p: op.half_step(s, DT / 2, c, p, xp=jnp), static_argnums=0)
    yield trajectory((2**-6,) * n, 2**-10, compiled)
    if n < 4:
        yield trajectory(TRAJECTORIES[n][0], 2**-54, compiled)
    for rates in TRAJECTORIES[n]:
        yield trajectory(rates, 2**-64, compiled)


# Integers count ticks. Staged and returned shares are single binary64 words.
# The reserve and aggregate stocks may need both words. One row deliberately
# reaches a midpoint above the prefix budget (PortReturns.paired_tick_loss).
RECOVERY = {
    "zero": (-56, 0, [(1, 0)]),
    "three_ticks": (-56, 0, [(2**55, 1), (2**55, 2)]),
    "unchanged": (-56, 7, [(0, 0), (2**55, 2**55), (1, 1)]),
    "mixed": (-56, 9, [(2**54, 1), (8, 2**54), (11, 7), (0, 1)]),
    "four_ties": (-56, 0, [(2**54, 1)] * 4),
    "last_in_budget": (
        -105,
        2**53 - 1,
        [(2**105, 1), (2**104, 2), (2**103, 3), (2**102, 4), (2**102 - 2**53, 5)],
    ),
    "at_boundary": (-105, 0, [(1, 2**105), (2**105, 1)]),
    "crossing": (-105, 1, [(1, 2**105 + 2**53), (2**105, 1)]),
}


def recovery_orders(ports):
    """All paired permutations and the full Cartesian product of the two passes."""
    orders = list(permutations(range(len(ports))))
    for order in orders:
        yield "paired", order, order, [x for i in order for x in (-ports[i][0], ports[i][1])]
    for a in orders:
        for b in orders:
            yield "separated", a, b, [-ports[i][0] for i in a] + [ports[i][1] for i in b]


def words(ticks):
    high = float(ticks)
    low = ticks - int(high)
    assert int(float(low)) == low
    return high, float(low)


def recovery_inputs():
    for name, (exponent, reserve, ports) in RECOVERY.items():
        start = reserve + sum(a for a, _ in ports)
        target = reserve + sum(b for _, b in ports)
        peak = reserve + sum(max(pair) for pair in ports)
        assert 0 <= max(start, target) < 2**106
        assert all(v >= 0 and int(float(v)) == v for p in ports for v in p)
        seen = 0
        for kind, a, b, updates in recovery_orders(ports):
            exact = list(accumulate(updates, initial=start))
            assert min(exact) >= 0 and exact[-1] == target
            seen = max(seen, *exact)
            limit = peak if kind == "paired" else max(start, target)
            assert max(exact) <= limit
            # The first credit in the increasing-first order rounds the low
            # word 2^53+1 down to 2^53. Propagate that lost tick to the end.
            loss = name == "crossing" and kind == "paired" and a[0] == 0
            expected = [words(t - int(loss and i >= 2)) for i, t in enumerate(exact)]
            yield name, kind, a, b, exponent, updates, expected, max(exact), loss
        assert seen == peak


def pair_trace(start, moves, xp):
    from cells.numerics.compensated_sum import pair_add

    current = (start[0], start[1])
    history = []
    for word in moves:
        current = pair_add(current, (word, xp.zeros_like(word)), xp=xp)
        history.append(xp.stack(current))
    return xp.stack(history)


def pair_traces(initial, updates):
    native = jax.jit(lambda start, moves: pair_trace(start, moves, jnp))
    return {
        "numpy": pair_trace(initial, updates, np),
        "jax_cpu": np.asarray(native(initial, updates)),
    }


def recovery():
    """Exercise the existing compensated primitive separately from the field scatter."""
    plans = list(recovery_inputs())
    width = max(len(p[5]) for p in plans)
    updates = np.zeros((width, len(plans)))
    reference = np.zeros((width + 1, 2, len(plans)))
    for i, (_, _, _, _, exponent, moves, pairs, _, _) in enumerate(plans):
        updates[: len(moves), i] = np.ldexp(np.asarray(moves, dtype=float), exponent)
        reference[: len(pairs), :, i] = np.ldexp(np.asarray(pairs), exponent)
        reference[len(pairs) :, :, i] = reference[len(pairs) - 1, :, i]

    outputs = pair_traces(reference[0], updates)
    rows = []
    for backend, output in outputs.items():
        # Exact high and low words at every posting, ignoring the sign of zero.
        agree = (output == reference[1:]).all(axis=(0, 1))
        for name, (exponent, reserve, ports) in RECOVERY.items():
            for kind in ("paired", "separated"):
                indices = [i for i, p in enumerate(plans) if p[:2] == (name, kind)]
                bad = [i for i in indices if not agree[i]]
                rows.append(
                    dict(
                        backend=backend,
                        case=name,
                        order=kind,
                        exponent=exponent,
                        reserve_ticks=str(reserve),
                        ports_ticks=[[str(x), str(y)] for x, y in ports],
                        count=len(indices),
                        matched=len(indices) - len(bad),
                        in_budget=sum(plans[i][7] < 2**106 for i in indices),
                        peak_ticks=str(max(plans[i][7] for i in indices)),
                        predicted_one_tick_losses=sum(plans[i][8] for i in indices),
                        examples=[
                            dict(
                                debits=plans[i][2],
                                credits=plans[i][3],
                                actual=[[float(v).hex() for v in pair] for pair in output[:, :, i]],
                                expected=[[v.hex() for v in pair] for pair in reference[1:, :, i]],
                            )
                            for i in bad[:2]
                        ],
                    )
                )
    return dict(
        test="compensated_sum.pair_add on staged shares, isolated from the FR-84 scatter",
        tick_unit="2^exponent fmol",
        rows=rows,
        passed=all(r["matched"] == r["count"] for r in rows),
    )


# In this grid each share is 2^53 ticks. Even the smallest endpoint
# survives subtraction in both storage modes. Every debit is exact.
EIGHTHS = {
    "aligned": (32, 24, 16, 8, 8, 8, 8, 8),
    "outside_budget_exact": (25, 1, 1, 1, 1, 1, 1, 1),
    "gap_unreachable": (2, 1, 1, 1, 1, 1, 1, 1),
    "loss_without_tie": (11, 5, 5, 5, 3, 1, 1, 1),
    "excess_without_tie": (9, 5, 5, 5, 5, 5, 5, 1),
}


def round_ticks(x):
    """Nearest-even rounding of a nonnegative integer using integer operations."""
    assert x >= 0
    step = 1 << max(x.bit_length() - 53, 0)
    base, rest = divmod(x, step)
    tie = 2 * rest == step
    return (base + int(2 * rest > step or (tie and base % 2))) * step, tie


def prefix_record(ticks):
    stock = 2**56
    assert len(ticks) == 8 and all(0 < x < 2**53 for x in ticks)
    debits = sorted(2**53 - x for x in ticks)
    target = sum(ticks)
    assert target < stock // 2 and all(round_ticks(x)[0] == x for x in debits)
    assert round_ticks(target)[0] == target
    quantum = math.gcd(stock, *debits)
    budget = sum(debits) // quantum <= 2**53
    reachable = round_ticks(stock - target)[0] == stock - target
    running, ties, prefixes = 0, 0, []
    for i, debit in enumerate(debits, 1):
        running, tie = round_ticks(running + debit)
        ties += tie
        prefixes.append(i * 2**53 - running)
    assert running >= stock // 2 and round_ticks(stock - running)[0] == stock - running
    assert not budget or prefixes[-1] == target
    assert reachable or prefixes[-1] != target
    return dict(
        target_ticks=target,
        debit_quantum_ticks=quantum,
        within_budget=budget,
        reachable=reachable,
        ties=ties,
        remaining_prefix_ticks=prefixes,
    )


def debit_report():
    """Judge physical closure separately from agreement with the summation rule."""
    refs = {key: prefix_record(ticks) for key, ticks in EIGHTHS.items()}
    for key, target, recorded in (("loss_without_tie", 32, 24), ("excess_without_tie", 40, 48)):
        ref = refs[key]
        assert ref["reachable"] and ref["ties"] == 0
        assert (ref["target_ticks"], ref["remaining_prefix_ticks"][-1]) == (target, recorded)
    return measured_debits(EIGHTHS, refs, pairing=False)


# Equal rows remove ordering as an explanation. The last row tests whether
# a fixed balanced tree always suffices when the exact net debit fits.
PAIRING = {
    "equal_three": (3,) * 8,
    "equal_five": (5,) * 8,
    "fixed_tree": (8, 4, 4, 3, 2, 1, 1, 1),
}


MIXED = (2**53 + 16, 2**53 + 8, 11, 5, 5, 5, 3, 3)


def exact_pairs(debits):
    """Record one exact grouping of signed integer words, when it exists."""
    terms = sorted(debits)
    assert terms and all(round_ticks(abs(x))[0] == abs(x) for x in terms)
    total = sum(terms)
    if round_ticks(abs(total))[0] != abs(total):
        return None

    plan = []

    def join(xs):
        if len(xs) == 1:
            return xs[0]
        # Divide out a common power of two conceptually. Two odd words
        # sum exactly. With only one odd word, finish the rest first.
        a, b, *rest = sorted(xs, key=lambda x: x & -x)
        if a and (a & -a) != (b & -b):
            b = join([b, *rest])
            rest = []
        assert round_ticks(abs(a + b))[0] == abs(a + b)
        plan.append([str(a), str(b)])
        return join([a + b, *rest])

    result = join(terms)
    assert result == total and len(plan) == len(terms) - 1
    return plan


def pairing_record(ticks):
    """Compare binary addition plans on integer ticks, outside the engine."""
    ref = prefix_record(ticks)
    terms = sorted(2**53 - t for t in ticks)
    level = terms
    ties = 0
    while len(level) > 1:
        pairs = zip(level[::2], level[1::2], strict=True)
        rounded = [round_ticks(a + b) for a, b in pairs]
        level = [x for x, _ in rounded]
        ties += sum(tie for _, tie in rounded)

    plan = exact_pairs(terms)
    assert (plan is not None) == ref["reachable"]
    return dict(
        **ref,
        balanced_ticks=2**56 - level[0],
        balanced_ties=ties,
        exact_pairs_ticks=plan,
    )


def pairing_report():
    """Keep the fixed-tree control separate from the stored voxel amount."""
    plans = {key: pairing_record(ticks) for key, ticks in {**EIGHTHS, **PAIRING}.items()}
    for name, target, observed in (("equal_three", 24, 16), ("equal_five", 40, 48)):
        plan = plans[name]
        assert plan["target_ticks"] == plan["balanced_ticks"] == target
        assert plan["ties"] == plan["balanced_ties"] == 0
        assert plan["remaining_prefix_ticks"][-1] == observed
    fixed = plans["fixed_tree"]
    assert fixed["remaining_prefix_ticks"][-1] == fixed["target_ticks"] == 24
    assert fixed["balanced_ticks"] == 32 and fixed["balanced_ties"] > 0
    assert plans["gap_unreachable"]["exact_pairs_ticks"] is None
    # Pure integer controls, separate from the 24 kernel comparisons.
    # A lone tick added to either large term first would disappear.
    cancel = (1, 2**54, -(2**54))
    assert all(round_ticks(abs(1 + x))[0] != abs(1 + x) for x in cancel[1:])
    mixed = tuple(2**53 - t for t in MIXED)
    assert 0 < 2**56 - sum(mixed) < 2**55 and min(mixed) < 0 < max(mixed)
    report = measured_debits(PAIRING, plans, pairing=True)
    report["signed_controls"] = {
        key: dict(debits_ticks=list(map(str, terms)), exact_pairs_ticks=exact_pairs(terms))
        for key, terms in (("cancellation", cancel), ("mixed", mixed))
    }
    assert all(row["exact_pairs_ticks"] for row in report["signed_controls"].values())
    return report


def measured_debits(cases, refs, *, pairing):
    rows = []
    for row in kernel_cases(cases, reverse=not pairing):
        ref = refs[row["case"]]
        assert row["individual_stages_positive"]
        assert row["zero_buffer_fmol"] == ref["remaining_prefix_ticks"][-1] * TICK
        stored = row["stored_fmol"] / TICK if row["accepted"] else None
        rows.append(
            dict(
                **row,
                **({} if pairing else ref),
                stored_ticks=stored,
                recovered=stored == ref["target_ticks"],
            )
        )
    assert len(rows) == (8 if pairing else 16) * len(cases)
    return dict(
        operator=field.LAW_ID,
        test="one_word_pairing" if pairing else "eight_exact_debits",
        **({"references": refs} if pairing else {}),
        tick_fmol=TICK,
        count=len(rows),
        rounded_matches=sum(row["matches_zero_buffer"] for row in rows),
        exact_matches=sum(row["recovered"] for row in rows),
        rows=rows,
        passed=all(row["matches_endpoint_or_rollback"] and row["recovered"] for row in rows),
    )


def compensated_report():
    """Control with one exact signed posting per port and no net-debit collapse."""
    stock = 2**56
    # Exercise both signs. Add one negative control where the four
    # one-tick endpoints disappear on forming quarter-share debits.
    cases = {
        **EIGHTHS,
        "mixed": MIXED,
        "input_loss": (1, 1, 1, 1),
    }
    orders, groups = [], {}
    for key, ends in cases.items():
        ideal = tuple(x - stock // len(ends) for x in ends)
        moves = tuple((1 if x >= 0 else -1) * round_ticks(abs(x))[0] for x in ideal)
        assert (moves == ideal) == (key != "input_loss")
        assert stock + sum(min(x, 0) for x in moves) >= 0
        assert stock + sum(max(x, 0) for x in moves) < 2**106
        start = len(orders)
        unique = sorted(set(permutations(moves)))
        orders.extend([p + (0,) * (8 - len(p)) for p in unique])
        groups[key] = slice(start, len(orders))

    # Compare both words at every prefix to the exact integer sum.
    ticks = np.array(orders, dtype=np.int64).T
    expected = stock + np.cumsum(ticks, axis=0, dtype=np.int64)
    assert expected.min() >= 0 and expected.max() < 2**57
    high = expected.astype(float)
    low = expected - high.astype(np.int64)
    reference = np.stack((high, low), axis=1) * TICK
    initial = np.zeros((2, len(orders)))
    initial[0] = 1.0
    rows = []
    for backend, out in pair_traces(initial, ticks * TICK).items():
        ok = (out == reference).all(axis=(0, 1))
        for key, part in groups.items():
            count = part.stop - part.start
            target = sum(cases[key])
            assert int(float(target)) == target
            recovered = (out[-1, 0, part] == target * TICK) & (out[-1, 1, part] == 0)
            matched = int(ok[part].sum())
            restored = int(recovered.sum())
            rows.append(
                dict(
                    backend=backend,
                    case=key,
                    count=count,
                    matched=matched,
                    exact_returns=restored,
                    requested_ticks=str(target),
                    posted_target_ticks=str(expected[-1, part.start]),
                    passed=matched == count and restored == (0 if key == "input_loss" else count),
                )
            )
    return dict(
        test="pair_add on the stock with signed slot changes, outside the field kernels",
        tick_fmol=TICK,
        orders_per_backend=len(orders),
        rows=rows,
        passed=all(row["passed"] for row in rows),
    )


def split_inputs():
    """Existing single-voxel endpoints plus the crossing with no reserve."""
    yield from RECOVERY.items()
    yield "crossing_without_reserve", (-105, 0, [(1, 2**105 + 2**53), (2**105, 1)])
    for name, ticks in {**CASES, **EIGHTHS, **PAIRING, "mixed_slots": MIXED}.items():
        share = 2**56 // len(ticks)
        case = (-56, 0, [(share, x) for x in ticks])
        if case not in RECOVERY.values():
            yield name, case


def split_traces(start, before, after, *, xp):
    """Keep TwoSum and each subsequent pair_add in the same compiled calculation."""
    from cells.numerics.compensated_sum import two_sum

    def fold(moves):
        return pair_trace(start, moves, xp)

    high, low = two_sum(after, -before, xp=xp)
    moves = xp.sort(xp.concatenate((high, low), axis=0), axis=0)
    return high, low, fold(moves), fold(moves[::-1]), fold(xp.sort(high, axis=0))


def split_case(name, case, output):
    exponent, reserve, ports = case
    initial = reserve + sum(a for a, _ in ports)
    target = reserve + sum(b for _, b in ports)

    def ticks(word):
        value = Fraction(float(word)) / Fraction(2) ** exponent
        assert value.denominator == 1
        return int(value)

    high, low, ascending, descending, dropped = output
    hi, lo = list(map(ticks, high)), list(map(ticks, low))
    for (a, b), x, y in zip(ports, hi, lo, strict=True):
        assert x == int(float(b - a)) and x + y == b - a
        assert max(-x, 0) + max(-y, 0) <= a and max(x, 0) + max(y, 0) <= b

    def check(moves, trace):
        exact = initial
        peak = floor = initial
        mismatches = 0
        for change, (first, second) in zip(moves, trace, strict=True):
            exact += change
            peak, floor = max(peak, exact), min(floor, exact)
            actual = ticks(first) + ticks(second)
            mismatches += actual != exact
        return dict(
            peak_ticks=str(peak),
            minimum_ticks=str(floor),
            prefix_misses=mismatches,
            error_ticks=str(actual - target),
        )

    ordered = sorted(hi + lo)
    debit_first = check(ordered, ascending)
    assert 0 <= int(debit_first["minimum_ticks"]) <= int(debit_first["peak_ticks"]) < 2**106
    return dict(
        case=name,
        tick_exponent=exponent,
        initial_ticks=str(initial),
        target_ticks=str(target),
        nonzero_low_ticks=[str(v) for v in lo if v],
        debit_first=debit_first,
        credit_first=check(ordered[::-1], descending),
        omit_errors=check(sorted(hi), dropped),
    )


def split_report():
    """Compare each posted prefix to the exact tick sum, including all low words."""
    if not __debug__:
        raise RuntimeError("the reference requires Python assertions")
    cases = list(split_inputs())
    assert len(cases) == len({(e, r, tuple(ports)) for _, (e, r, ports) in cases}) == 22
    width = max(len(ports) for _, (_, _, ports) in cases)
    inputs, padded = [], []
    for name, (exponent, reserve, ports) in cases:
        initial = reserve + sum(a for a, _ in ports)
        target = reserve + sum(b for _, b in ports)
        assert max(initial, target) < 2**106
        assert all(0 <= t and int(float(t)) == t for p in ports for t in p)
        slots = ports + [(0, 0)] * (width - len(ports))
        before, after = zip(*slots, strict=True)
        inputs.append(np.array([*words(initial), *before, *after], dtype=float) * 2.0**exponent)
        padded.append((name, (exponent, reserve, slots)))
    data = np.stack(inputs, axis=1)
    args = data[:2], data[2 : 2 + width], data[2 + width :]

    def device(*arrays):
        return split_traces(*arrays, xp=jnp)

    runs = {
        "numpy": split_traces(*args, xp=np),
        "jax_cpu": jax.jit(device)(*args),
        "jax_cpu_captured": jax.jit(lambda: device(*args))(),
    }
    results = {}
    for backend, parts in runs.items():
        arrays = [np.asarray(x) for x in parts]
        rows = [
            split_case(name, case, [x[..., i] for x in arrays])
            for i, (name, case) in enumerate(padded)
        ]
        paths = ("debit_first", "credit_first", "omit_errors")
        hits = {key: sum(r[key]["error_ticks"] == "0" for r in rows) for key in paths}
        # Credit-first can go outside the proof budget. Report its outcomes
        # without requiring a future implementation to lose a particular tick.
        results[backend] = dict(
            exact_returns=hits,
            rows=rows,
            passed=hits["debit_first"] == len(rows)
            and all(not r["debit_first"]["prefix_misses"] for r in rows)
            and hits["omit_errors"] < len(rows),
        )
    return dict(
        test="TwoSum of one-voxel endpoints followed by pair_add on each word",
        distinct_cases=len(cases),
        prefixes_per_case=2 * width,
        results=results,
        passed=all(r["passed"] for r in results.values()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--split", action="store_true", help="retain the subtraction errors")
    modes.add_argument("--compensated", action="store_true", help="retain both stock words")
    modes.add_argument("--pairing", action="store_true", help="compare sequential and paired sums")
    modes.add_argument("--debits", action="store_true", help="test eight exact debits")
    modes.add_argument("--recovery", action="store_true", help="check both posting orders")
    modes.add_argument(
        "--trajectory",
        type=int,
        choices=(1, 2, 4),
        help="Run the passive history for this number of ports.",
    )
    args = parser.parse_args()
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    if args.recovery or args.debits or args.compensated or args.pairing or args.split:
        if args.split:
            report = split_report()
        elif args.pairing:
            report = pairing_report()
        elif args.compensated:
            report = compensated_report()
        else:
            report = recovery() if args.recovery else debit_report()
        print(json.dumps(report, indent=2, allow_nan=False))
        return int(not report["passed"])
    n = args.trajectory
    rows = list(histories(n) if n else kernel_cases())
    matched = sum(row["matches_endpoint_or_rollback"] for row in rows)
    print(
        json.dumps(
            {
                "operator": field.LAW_ID,
                "test": "trajectory" if n else "kernels",
                "ports": n,
                "count": len(rows),
                "matched": matched,
                "rounded_matches": sum(row["matches_zero_buffer"] for row in rows),
                "rows": rows,
            },
            indent=2,
            allow_nan=False,
        )
    )
    return int(matched != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
