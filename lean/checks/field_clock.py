"""D540 field dates and signed inventories under prescribed inner transfers.

Reuse the two-port operator fixture. The real motor and disk restart are covered
separately by the published compiled live-session test. Run as a script.
"""

import json
import math
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
from moving_port_inventory import fixture

from cells.definitions.pump_composite_spec import control_values
from cells.definitions.specs import ConfigError, parse_spec
from cells.execution.grid import EventGrid
from cells.operators.continuum_field_exchange import TRAJECTORIES_KEY
from cells.registry.models import get_model

DT = 0.01
TINY = 2.0**-56
INTERIOR = (1 - 2e-6) * DT


def clock_controls():
    """The scheduler must keep distinct interior events outside the end band."""

    def schedule(t):
        raw = fixture().to_dict()
        changes = raw["experiment"]["membrane_controls"][0]["schedule"]
        changes.append({"time": t, "availability": 0.5})
        return EventGrid(parse_spec(raw))

    close = math.nextafter(DT, 0)
    assert schedule(close).snapped == ((close, DT),)
    near = (1 - 5e-10) * DT
    try:
        schedule(near)
    except ConfigError as exc:
        assert "near miss" in str(exc)
    else:
        raise AssertionError("a distinct event was admitted inside the tick end band")
    grid = schedule(INTERIOR)
    assert (grid[1], grid[2]) == (INTERIOR, DT)
    return dict(snapped_s=close, refused_s=near, split_s=INTERIOR)


def setup(mode, xp):
    raw = fixture().to_dict()
    raw["model"]["operators"][0]["grid"]["storage_mode"] = mode
    for path in raw["experiment"][TRAJECTORIES_KEY].values():
        path.extend([{**path[1], "time": 0.06}, {**path[2], "time": 0.08}])
    spec = parse_spec(raw)
    model = get_model(spec.model)
    op = model.operators[0]
    state, params = model.initial_values(spec)
    assert params.field_dt_s == DT and params.field_exchange_interval_steps == 2
    assert params.field_port_outside_slots.tolist() == [0, 1]

    def sync(row, layout, *, xp):
        return op.own_ledgers(row, layout, xp=xp)["field_debit_sync"][0]

    event, half = op.event, op.half_step
    if xp is jnp:
        state, params = jax.tree.map(jnp.asarray, (state, params))
        event, half, sync = (jax.jit(f, static_argnames=("xp",)) for f in (event, half, sync))
    return spec, state, params, event, half, sync


def exact(row):
    """Interpret stored binary64 words as rationals, without summing them in float."""
    return np.array([Fraction(float(x)) for x in np.asarray(row).ravel()], dtype=object)


def transfer(state, sp, delta, xp):
    exterior = np.array(state.extracellular_amount_increment)
    cells = np.array(state.amount_increment)
    exterior[sp, :2] -= delta
    cells[sp, :2] += delta
    return state._replace(
        extracellular_amount_increment=xp.asarray(exterior), amount_increment=xp.asarray(cells)
    )


def replay(bundle, xp, *, split, trace=False, erase=False):
    spec, state, params, event, half, sync = bundle
    sp = int(params.field_species_rows[0])
    increment = hasattr(state, "field_amount_increment_fmol")
    controls = control_values(spec, [k * DT for k in range(10)])
    stock = exact([2, 2, 2, 2])
    pending = exact([0, 0])
    paid = exact([0, 0])
    booked = exact([0, 0])
    lost = exact([0, 0])
    boundaries = []
    last_debit = exact([0, 0])
    max_low = 0.0
    checks = 0

    def slot(row):
        return exact(row.extracellular_amount_increment[sp, :2])

    for k in range(10):
        ctrl = type(controls)(*(xp.asarray(value[k]) for value in controls))
        span = (k + 1) * DT - k * DT
        shared = k % 4 >= 2
        positions = [1, 1] if shared else [0, 2]
        # The substeps reverse twice. Their prescribed sum equals one unsplit step.
        net = np.array([1.0, -0.5]) * (1 if k % 3 else -1) / 64
        if trace:
            net = np.array([TINY, -TINY]) if k in (0, 4) else np.zeros(2)
        pieces = ((0.25, 2), (0.25, -3), (0.50, 2)) if split else ((1.0, 1),)
        elapsed = 0.0
        for part, (fraction, factor) in enumerate(pieces):
            before = slot(state)
            state, ok = event(state, ctrl, params, xp=xp)
            assert ok
            if part == 0 and k % 2 == 0:
                booked += slot(state) - before
                assert np.array_equal(slot(state) + 2, stock[positions] / (2 if shared else 1))
            else:
                assert np.array_equal(slot(state), before)

            assert np.array_equal(state.field_anchored_voxels[:, 0], positions)
            assert np.all(np.asarray(state.field_interval_sample_time_s) == (k - k % 2) * DT)

            if erase and k == 2 and part == 1:
                # Corrupt just the compensation on a copy of the mid-contact state.
                lost = exact(state.field_restage_delta_comp_fmol)
                assert np.array_equal(lost, exact([TINY, -TINY]))
                state = state._replace(
                    field_restage_delta_comp_fmol=xp.zeros_like(state.field_restage_delta_comp_fmol)
                )

            h = 0.5 * span * fraction
            state, ok = half(state, h, ctrl, params, xp=xp)
            assert ok and int(state.field_half_phase[0]) == 1
            delta = factor * net
            state = transfer(state, sp, delta, xp)
            state, ok = half(state, h, ctrl, params, xp=xp)
            assert ok and int(state.field_half_phase[0]) == 0
            end = part == len(pieces) - 1
            elapsed += 2 * h
            assert int(state.field_step_count[0]) == k + end
            assert float(state.field_substep_elapsed_s[0]) == (0.0 if end else elapsed)

            pending += exact(delta)
            if end and k % 2 == 1:
                np.add.at(stock, positions, -pending)
                last_debit = pending.copy()
                paid += pending
                pending.fill(Fraction(0))
            assert np.array_equal(exact(state.field_last_interval_uptake_fmol), last_debit)
            grid = (
                (2 + exact(state.field_amount_increment_fmol))
                if increment
                else exact(state.field_amount_fmol)
            )
            assert np.array_equal(grid, stock)
            assert np.array_equal(exact(state.field_interval_uptake_fmol), pending)
            assert np.array_equal(exact(state.field_debited_fmol), paid)
            assert np.array_equal(exact(state.amount_increment[sp, :2]), paid + pending)
            hi = exact(state.field_restage_delta_fmol)
            lo = exact(state.field_restage_delta_comp_fmol)
            max_low = max(max_low, float(max(abs(lo))))
            assert np.array_equal(hi + lo, booked - lost)
            assert np.array_equal(booked - slot(state), paid + pending)
            residual = exact(sync(state, params, xp=xp))
            assert np.array_equal(residual, lost)
            checks += 1
        # Preserve the trace at the voxel scale even when adding the baseline would round it away.
        boundaries.append(
            dict(
                grid_change_fmol=list(map(float, grid - 2)),
                paid_fmol=np.asarray(state.field_debited_fmol)[0].tolist(),
                pending_fmol=np.asarray(state.field_interval_uptake_fmol)[0].tolist(),
                slot_change_fmol=list(map(float, slot(state))),
            )
        )

    return dict(
        substeps=checks,
        ticks=boundaries,
        max_low_fmol=max_low,
        final_sync_fmol=list(map(float, residual)),
    )


def check(mode, xp):
    bundle = setup(mode, xp)
    spec, state, params, event, half, _ = bundle
    controls = control_values(spec, [0.0])
    ctrl = type(controls)(*(xp.asarray(value[0]) for value in controls))
    staged, ok = event(state, ctrl, params, xp=xp)
    assert ok
    for duration in (0.0, DT * (1 + 2e-9)):
        refused, ok = half(staged, duration / 2, ctrl, params, xp=xp)
        assert not ok and all(np.array_equal(x, y) for x, y in zip(refused, staged, strict=True))

    # The distinct near-boundary mark above must leave a real step for the tail.
    for duration, count, elapsed in [(INTERIOR, 0, INTERIOR), (DT - INTERIOR, 1, 0.0)]:
        for _ in range(2):
            staged, ok = half(staged, duration / 2, ctrl, params, xp=xp)
            assert ok
        assert int(staged.field_step_count[0]) == count
        assert float(staged.field_substep_elapsed_s[0]) == elapsed

    def compare(trace):
        whole = replay(bundle, xp, split=False, trace=trace)
        split = replay(bundle, xp, split=True, trace=trace)
        assert whole["ticks"] == split["ticks"]
        return dict(unsplit_steps=whole["substeps"], **split)

    result = {"signed": compare(False), "unchanged_refusals": 2}
    if mode == "increment":
        small = compare(True)
        assert small["max_low_fmol"] == 2 * TINY
        fault = replay(bundle, xp, split=True, trace=True, erase=True)
        assert fault["ticks"] == small["ticks"]
        assert fault["final_sync_fmol"] == [TINY, -TINY]
        result.update(trace=small, erased=fault)
    return result


def main():
    assert jax.config.x64_enabled and jax.default_backend() == "cpu"
    results = {"scheduler": clock_controls()}
    for mode in ("total", "increment"):
        host = check(mode, np)
        compiled = check(mode, jnp)
        assert host == compiled
        results[mode] = dict(host_equals_cpu_jax=True, **host)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
