"""Compare exact shared-voxel returns, port-order invariance and public rollback (FR-84)."""

import argparse
import copy
import json
import math
from fractions import Fraction
from itertools import permutations

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions.pump_composite_spec import control_values
from cells.definitions.specs import parse_spec
from cells.numerics import continuum_grid
from cells.operators import continuum_field_exchange
from cells.registry.models import get_model
from tests.unit.test_species_exchange import _fr84_raw

# All prescribed stages reconstruct exactly from the public reference-plus-increment row.
ENDPOINTS = {
    "mixed_exchange": (0.60, 0.35),
    "deep_depletion": (2.0**-55, 2.0**-54),
    "nearby_depletion": (2.0**-53, 2.0**-53),
}


def exact_return(stock, rows, ends):
    """Partition whole voxel volumes and mix the returned stocks using rational arithmetic."""
    stock = list(map(Fraction, stock))
    rows = [list(map(Fraction, row)) for row in rows]
    ends = list(map(Fraction, ends))
    assert all(sum(row) == 1 and min(row) >= 0 for row in rows)
    loads = [sum(column) for column in zip(*rows, strict=True)]
    divisors = [
        max([1] + [load for w, load in zip(row, loads, strict=True) if w > 0]) for row in rows
    ]
    shares = [[w / d for w in row] for row, d in zip(rows, divisors, strict=True)]
    starts = [sum(u * x for u, x in zip(row, stock, strict=True)) for row in shares]
    assert min(stock) > 0 and min(starts) > 0 and min(ends) > 0
    final = []
    for v, x in enumerate(stock):
        used = sum(row[v] for row in shares)
        assert 0 <= used <= min(1, loads[v])
        total = (1 - used) * x
        for row, d, start, end in zip(shares, divisors, starts, ends, strict=True):
            returned = x * end / start if end <= start else x + (end - start) * d
            total += row[v] * returned
        final.append(total)
    assert min(final) > 0 and sum(final) - sum(stock) == sum(ends) - sum(starts)
    return final, divisors


def reference_controls():
    cases = [
        ("disjoint", (1, 2), ((1, 0), (0, 1)), (0.75, 3), [1, 1]),
        (
            "partial_overlap",
            (1, 2, 4),
            ((0.75, 0.25, 0), (0.5, 0.5, 0), (0, 0.25, 0.75)),
            (0.5, 1.5, 3.5),
            [1.25, 1.25, 1],
        ),
        ("no_transfer", (2, 2), ((0.5, 0.5), (0.5, 0.5)), (2, 2), [1, 1]),
        *((name, (1,), ((1,), (1,)), ends, [2, 2]) for name, ends in ENDPOINTS.items()),
    ]
    records = []
    for name, stock, rows, ends, expected_divisors in cases:
        final, divisors = exact_return(stock, rows, ends)
        assert divisors == expected_divisors
        if name == "no_transfer":
            assert final == list(stock)
        if name in ENDPOINTS:
            assert final == [sum(map(Fraction, ends))]
        orders = list(permutations(range(len(rows))))
        for order in orders:
            other, other_divisors = exact_return(
                stock, [rows[p] for p in order], [ends[p] for p in order]
            )
            assert other == final and other_divisors == [divisors[p] for p in order]
        record = {"case": name, "orders": len(orders), "voxel_fmol": list(map(str, final))}
        if name in ENDPOINTS:
            # Independently round each signed transfer, their sum, then the addition to 1 fmol.
            deltas = [Fraction(float(Fraction(end) - Fraction(1, 2))) for end in ends]
            delta_total = Fraction(float(sum(deltas)))
            record["rounded_total_then_add_fmol"] = float(1 + delta_total)
        records.append(record)
    return records


@jax.jit
def compiled_partitions(indices, weights):
    return continuum_grid.compute_overlap_partitions(indices, weights, 2, xp=jnp)


def allocation_replay():
    # The small contributions together make one ULP at 1. All three rows sum to one.
    half_ulp = 2.0**-53
    rows = [(1, 0), (half_ulp, 1 - half_ulp), (half_ulp, 1 - half_ulp)]
    indices = np.tile([0, 1], (3, 1))
    exact_loads = [float(sum(map(Fraction, column))) for column in zip(*rows, strict=True)]
    _, divisors = exact_return((1, 1), rows, (1, 1, 1))
    exact_scales = [float(1 / Fraction(d)) for d in divisors]
    results = []
    for backend in ("numpy", "jax_cpu"):
        observations = []
        for order in permutations(range(3)):
            weights = np.array([rows[p] for p in order], dtype=np.float64)
            if backend == "numpy":
                scales, loads = continuum_grid.compute_overlap_partitions(
                    indices, weights, 2, xp=np
                )
            else:
                scales, loads = compiled_partitions(indices, weights)
            named_scales = np.asarray(scales)[np.argsort(order)].tolist()
            observations.append(
                {"order": order, "loads": np.asarray(loads).tolist(), "named_scales": named_scales}
            )
        distinct = {(tuple(o["loads"]), tuple(o["named_scales"])) for o in observations}
        results.append(
            {
                "backend": backend,
                "orders": observations,
                "order_identical": len(distinct) == 1,
                "rounded_allocation_matches": all(
                    o["loads"] == exact_loads and o["named_scales"] == exact_scales
                    for o in observations
                ),
            }
        )
    return results


def shared_boundary(reverse):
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
        k_exch=1,
        init_pos=positions[0],
        c_grid_init={"form": "explicit_array", "concentration_mM": [0.25, 1, 0.25, 1]},
        extra_ports=[
            {
                "id": "p1",
                "outside_node": "port_1",
                "footprint": {"law": "nearest"},
                "exchange_interval_steps": 1,
                "initial_position_m": positions[2],
            }
        ],
    )
    model_spec = raw["model"]
    cell = copy.deepcopy(model_spec["cells"][0])
    cell["id"] = "cell_1"
    model_spec["cells"].append(cell)
    model_spec["membranes"][1]["inside"] = "cell_1"
    model_spec["closure"].update(gauge_reference=None, gauge_references=["port_0", "port_1"])
    raw["execution"]["capacity"] = 2
    exchange = model_spec["operators"][0]
    exchange["overlap_mode"] = continuum_field_exchange.OVERLAP_PARTITIONED
    if reverse:
        exchange["ports"].reverse()
    raw["experiment"][continuum_field_exchange.TRAJECTORIES_KEY] = {
        port: [
            {"time": 0.0, "position_m": positions[start]},
            {"time": 0.01, "position_m": positions[1]},
        ]
        for port, start in (("p0", 0), ("p1", 2))
    }
    spec = parse_spec(raw)
    model = get_model(spec.model)
    state, params = model.initial_values(spec)
    op = model.operators[0]
    controls = control_values(spec, [0.0, 0.01])
    for step in range(2):
        control = type(controls)(*(value[step] for value in controls))
        state, ok = op.event(state, control, params, xp=np)
        assert ok
        for _ in range(2 - step):
            state, ok = op.half_step(state, 0.005, control, params, xp=np)
            assert ok
    assert params.field_voxel_volume_pL == 1 and np.all(state.field_anchored_voxels == 1)
    assert np.all(state.field_stage_in_amount_fmol == 0.5) and np.all(
        state.field_stage_volume_scale == 0.5
    )
    inner = getattr(spec.model, "inner", spec.model)
    node_ids = [node.id for node in inner.extracellular]
    return op, state, control, params, node_ids


@jax.jit
def compiled_boundary(state, control, params):
    return continuum_field_exchange.OVERLAP_OPERATOR.half_step(
        state, 0.005, control, params, xp=jnp
    )


def public_replay():
    records = []
    for reverse in (False, True):
        op, state, control, params, nodes = shared_boundary(reverse)
        row = int(params.field_species_rows[0])
        port_order = [nodes[k] for k in params.field_port_outside_slots]
        assert port_order == (["port_1", "port_0"] if reverse else ["port_0", "port_1"])
        for case, ends in ENDPOINTS.items():
            ext = state.extracellular_amount_increment.copy()
            cells = state.amount_increment.copy()
            for i, end in enumerate(ends):
                slot = nodes.index(f"port_{i}")
                reference = params.extracellular_amount_reference[row, slot]
                assert reference == 0.25
                ext[row, slot] = end - reference
                cells[row, i] += 0.5 - end
                assert reference + ext[row, slot] == end
            boundary = state._replace(extracellular_amount_increment=ext, amount_increment=cells)
            exact = exact_return((1,), ((1,), (1,)), ends)[0][0]
            for backend in ("numpy", "jax_cpu"):
                if backend == "numpy":
                    after, ok = op.half_step(boundary, 0.005, control, params, xp=np)
                else:
                    after, ok = compiled_boundary(
                        *jax.tree.map(jnp.asarray, (boundary, control, params))
                    )
                voxel = float(np.asarray(after.field_amount_fmol).ravel()[1])
                rollback = (
                    None
                    if ok
                    else all(
                        np.asarray(a).tobytes() == np.asarray(b).tobytes()
                        for a, b in zip(
                            jax.tree.leaves(after), jax.tree.leaves(boundary), strict=True
                        )
                    )
                )
                # Hex strings also distinguish negative zero. Align port slots by physical name.
                debits = np.asarray(after.field_last_interval_slot_debit_fmol)[0]
                named_debits = [
                    list(map(float.hex, debits[port_order.index(name)].tolist()))
                    for name in ("port_0", "port_1")
                ]
                records.append(
                    {
                        "case": case,
                        "backend": backend,
                        "order": port_order,
                        "endpoints_fmol": ends,
                        "exact_fmol": str(exact),
                        "rounded_exact_fmol": float(exact),
                        "grid_fmol": voxel,
                        "grid_hex": voxel.hex(),
                        "admitted": bool(ok),
                        "rollback_bitwise": rollback,
                        "named_slot_debit_hex": named_debits,
                        "endpoint_matches": bool(ok) and voxel == float(exact),
                    }
                )
    return records


def score(records):
    pairs = []
    for backend in ("numpy", "jax_cpu"):
        for case in ENDPOINTS:
            a, b = [r for r in records if r["case"] == case and r["backend"] == backend]
            same = all(a[k] == b[k] for k in ("admitted", "grid_hex", "named_slot_debit_hex"))
            # Refusal is permitted for the deep order test only, with complete rollback.
            if case == "deep_depletion":
                controls_ok = all(
                    math.isfinite(r["grid_fmol"]) and r["grid_fmol"] > 0
                    if r["admitted"]
                    else r["rollback_bitwise"]
                    for r in (a, b)
                )
            else:
                controls_ok = all(
                    r["admitted"]
                    and math.isclose(
                        r["grid_fmol"],
                        r["rounded_exact_fmol"],
                        rel_tol=0,
                        abs_tol=math.ulp(r["rounded_exact_fmol"]),
                    )
                    for r in (a, b)
                )
            pairs.append(
                {
                    "backend": backend,
                    "case": case,
                    "order_identical": same,
                    "admission_control": controls_ok,
                    "both_endpoints_match": a["endpoint_matches"] and b["endpoint_matches"],
                }
            )
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--reference-only", action="store_true", help="Run the exact rational controls."
    )
    modes.add_argument(
        "--port-order", action="store_true", help="Judge declaration order and rollback."
    )
    args = parser.parse_args()
    result = {"reference": reference_controls(), "engine_status": "not_run"}
    if args.reference_only:
        print(json.dumps(result, indent=2))
        return 0
    if not hasattr(continuum_grid, "unstage_ports_overlapping"):
        result["engine_status"] = "overlap operator unavailable at this revision"
        print(json.dumps(result, indent=2))
        return 2
    assert jax.default_backend() == "cpu" and jax.config.x64_enabled
    records = public_replay()
    pairs = score(records)
    allocation = allocation_replay()
    ordered = all(row["order_identical"] and row["admission_control"] for row in pairs) and all(
        row["order_identical"] for row in allocation
    )
    allocation_matches = all(row["rounded_allocation_matches"] for row in allocation)
    exact = all(row["both_endpoints_match"] for row in pairs)
    result.update(
        engine_status="ran",
        port_order_passed=ordered,
        exact_endpoints_passed=exact,
        rounded_allocation_passed=allocation_matches,
        allocation=allocation,
        comparisons=pairs,
        observations=records,
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if ordered and (args.port_order or (exact and allocation_matches)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
