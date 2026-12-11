"""Moving-port inventory in the neutral FR-84 operator, with prescribed inner transfers.

A separate static kernel control changes the set of ports between invocations.
No division or membrane kinetics are simulated by this driver.
"""

import copy
import json

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions.pump_composite_spec import control_values
from cells.definitions.specs import parse_spec
from cells.numerics import continuum_grid as grid
from cells.operators import continuum_field_exchange as exchange
from cells.registry.models import get_model
from tests.unit.test_species_exchange import _fr84_raw


def zero_transfer(stocks, indices, *, xp):
    weights = xp.ones_like(indices, dtype=xp.float64)
    scales, _ = grid.compute_overlap_partitions(indices, weights, 2, xp=xp)
    start = grid.sample_ports_partitioned(stocks, indices, weights, scales, xp=xp)
    end, heat, _, _, debit, ok = grid.unstage_ports_overlapping(
        stocks, indices, weights, scales, start, start, 1.0, 310.0, xp=xp
    )
    return start, end, heat, debit, ok


def copy_controls(xp):
    run = zero_transfer if xp is np else jax.jit(zero_transfer, static_argnames=("xp",))
    stocks = xp.array([[[[2.0, 2.0]]]])
    records = []
    for indices, expected in (([[0]], [2.0]), ([[0], [1]], [2.0, 2.0]), ([[0], [0]], [1.0, 1.0])):
        stage, final, heat, debit, ok = run(stocks, xp.asarray(indices), xp=xp)
        assert ok and np.array_equal(final, stocks)
        assert np.array_equal(stage[0], expected)
        assert np.all(np.asarray(debit) == 0) and np.all(np.asarray(heat) == 0)
        physical = float(np.sum(np.asarray(final)))
        records.append(
            dict(
                voxels=indices,
                grid_fmol=physical,
                grid_plus_slots_fmol=physical + float(stage.sum()),
            )
        )
    assert [r["grid_plus_slots_fmol"] for r in records] == [6, 8, 6]
    return records


def fixture():
    # One pL per voxel. Two disjoint footprints meet in voxel 1, then separate.
    spacing = (1e-4, 1e-5, 1e-6)
    positions = [[(i + 0.5) * spacing[0], spacing[1] / 2, spacing[2] / 2] for i in range(3)]
    raw = _fr84_raw(
        grid_shape=(4, 1, 1),
        spacing_m=spacing,
        bc_x="neumann",
        bc_y="neumann",
        bc_z="neumann",
        diffusivity=0.0,
        permeability=0.0,
        footprint="nearest",
        k_exch=2,
        init_pos=positions[0],
        extra_ports=[{"id": "p1", "outside_node": "port_1", "initial_position_m": positions[2]}],
    )
    model = raw["model"]
    other = copy.deepcopy(model["cells"][0])
    other["id"] = "cell_1"
    model["cells"].append(other)
    model["membranes"][1]["inside"] = "cell_1"
    model["closure"].update(gauge_reference=None, gauge_references=["port_0", "port_1"])
    raw["execution"]["capacity"] = 2
    model["operators"][0]["overlap_mode"] = exchange.OVERLAP_PARTITIONED
    raw["experiment"][exchange.TRAJECTORIES_KEY] = {
        port: [
            {"time": t, "position_m": positions[v]}
            for t, v in ((0.0, home), (0.02, 1), (0.04, home))
        ]
        for port, home in (("p0", 0), ("p1", 2))
    }
    return parse_spec(raw)


def ledger(spec, xp):
    model = get_model(spec.model)
    op = model.operators[0]
    state, params = model.initial_values(spec)
    species = int(params.field_species_rows[0])
    slots = np.asarray(params.field_port_outside_slots)
    assert params.field_voxel_volume_pL == 1 and slots.tolist() == [0, 1]
    # Exact dyadic inputs allow zero-tolerance checks, including a net secretion step.
    changes = [(0, 0), (0, 0), (0.25, -0.125), (0.125, 0), (-0.125, 0.0625), (0.0625, 0)]
    controls = control_values(spec, [i * 0.01 for i in range(len(changes))])
    event, half = op.event, op.half_step
    if xp is jnp:
        event = jax.jit(event, static_argnames=("xp",))
        half = jax.jit(half, static_argnames=("xp",))
        state, params = jax.tree.map(jnp.asarray, (state, params))

    initial = np.asarray(state.field_amount_fmol).copy()
    assert initial.size == 4 and np.all(initial == 2.0)
    expected = initial.flatten()
    debited = np.zeros(2)
    pending = np.zeros(2)
    records = []
    for i, delta in enumerate(changes):
        control = type(controls)(*(xp.asarray(value[i]) for value in controls))
        state, ok = event(state, control, params, xp=xp)
        assert ok and np.array_equal(np.asarray(state.field_amount_fmol).ravel(), expected)
        positions = [1, 1] if i in (2, 3) else [0, 2]
        assert np.array_equal(state.field_anchored_voxels[:, 0], positions)
        if i % 2 == 0:
            scale = 0.5 if i == 2 else 1.0
            assert np.array_equal(state.field_stage_in_amount_fmol[0], expected[positions] * scale)

        state, ok = half(state, 0.005, control, params, xp=xp)
        assert ok
        # Balanced inputs in place of an inner transport solve. Only the operator is scored.
        exterior = np.array(state.extracellular_amount_increment)
        cells = np.array(state.amount_increment)
        exterior[species, slots] -= delta
        cells[species, :2] += delta
        state = state._replace(
            extracellular_amount_increment=xp.asarray(exterior), amount_increment=xp.asarray(cells)
        )
        state, ok = half(state, 0.005, control, params, xp=xp)
        assert ok
        pending += delta
        if i % 2:
            np.add.at(expected, positions, -pending)
            debited += pending
            pending.fill(0)
        live = np.asarray(state.field_interval_uptake_fmol)[0]
        done = np.asarray(state.field_debited_fmol)[0]
        voxel = np.asarray(state.field_amount_fmol).ravel()
        assert np.array_equal(voxel, expected)
        assert np.array_equal(live, pending) and np.array_equal(done, debited)
        inc = np.asarray(state.extracellular_amount_increment)[species, slots]
        booked = np.asarray(state.field_restage_delta_fmol)[0]
        assert np.array_equal(booked - inc, done + live)
        gain = np.asarray(state.amount_increment)[species].sum()
        raw = gain + voxel.sum() - initial.sum()
        assert raw - live.sum() == 0
        records.append(
            dict(
                step=i + 1,
                cell_change_fmol=float(gain),
                grid_fmol=voxel.tolist(),
                pending_uptake_fmol=live.tolist(),
                debited_fmol=done.tolist(),
                wrong_sign_error_fmol=float(raw + live.sum()),
            )
        )
    assert [row["wrong_sign_error_fmol"] for row in records] == [0, 0, 0.25, 0, -0.125, 0]
    return records


def main():
    assert jax.config.x64_enabled and jax.default_backend() == "cpu"
    spec = fixture()
    results = {
        name: dict(copies=copy_controls(xp), ledger=ledger(spec, xp))
        for name, xp in (("numpy", np), ("jax_cpu", jnp))
    }
    assert results["numpy"] == results["jax_cpu"]
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
