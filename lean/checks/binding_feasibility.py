"""Check cells.binding.rapid_binding@1 feasibility against independent binder inventories."""

import argparse
import json
import math
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import partial
from itertools import permutations, product

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import linprog

from cells.definitions.specs import ConfigError, parse_spec
from cells.laws.reactions import rapid_binding as kernel
from tests.unit import test_rapid_binding_kernel as fixture
from tests.unit.test_rapid_binding_world import reference_cell

MARGINS = {
    "numpy": partial(kernel.joint_margin, xp=np),
    "jax_jit_cpu": jax.jit(partial(kernel.joint_margin, xp=jnp)),
}
SOLVERS = {
    "numpy": partial(kernel.free_ligands, xp=np),
    "jax_jit_cpu": jax.jit(partial(kernel.free_ligands, xp=jnp)),
}


def registry_counts(ligands, binders):
    return [
        np.array(
            [
                [form.get("counts", {}).get(ligand, 0) for ligand in ligands]
                for form in fixture.REGISTRY["binders"][b]["forms"]
            ]
        )
        for b in binders
    ]


def primal_margin(forms, held, target, binders):
    """Maximize a common free remainder t over nonnegative form amounts, in mM."""
    # One column per present form, followed by the unrestricted common remainder.
    rows = np.concatenate(forms)[:, held].T
    owner = np.repeat(np.arange(len(forms)), [len(b) for b in forms])
    inventory = (owner == np.arange(len(forms))[:, None]).astype(float)
    answer = linprog(
        np.r_[np.zeros(len(owner)), -1.0],
        A_ub=np.column_stack((rows, np.ones(len(rows)))),
        b_ub=target[held],
        A_eq=np.column_stack((inventory, np.zeros(len(forms)))),
        b_eq=binders,
        bounds=[(0, None)] * len(owner) + [(None, None)],
        method="highs",
    )
    assert answer.success, answer.message
    return float(answer.x[-1])


def compare_margins(net, tl, tb, held, references):
    args = tl, tb, net["counts"], net["present"], net["margin_vertices"], held
    bounds = fixture.margin_bound(tl, tb, net)
    errors = {}
    for name, run in MARGINS.items():
        margin = np.asarray(run(*args))
        if references is None:
            assert np.all(np.isposinf(margin)), name
            continue
        discrepancy = np.abs(margin - references)
        assert np.all(discrepancy <= bounds), (name, margin, references, bounds)
        resolved = np.abs(references) > bounds
        np.testing.assert_array_equal(margin[resolved] > 0, references[resolved] > 0)
        errors[name] = float(np.max(discrepancy))
    return errors


def registered(name):
    ligands, binders, volume, net = fixture.system(name)
    tl, tb = fixture.totals(name, ligands, binders)
    forms = registry_counts(ligands, binders)
    frozen = np.array(
        [
            float(Fraction(row["t_star_exact"]) / Fraction(volume))
            for row in fixture.VALUES["validity"]["systems"][name]
        ]
    )
    result = {}
    for bits in product((False, True), repeat=len(ligands)):
        pick = np.array(bits)
        held = np.broadcast_to(pick[:, None], tl.shape)
        ref = None
        if any(bits):
            ref = np.array(
                [primal_margin(forms, pick, t, b) for t, b in zip(tl.T, tb.T, strict=True)]
            )
            if all(bits):
                assert np.all(np.abs(ref - frozen) <= fixture.margin_bound(tl, tb, net))
                assert np.all(frozen > 0)
        result["".join(str(int(bit)) for bit in bits)] = compare_margins(net, tl, tb, held, ref)
    return {"states": tl.shape[1], "max_absolute_error_mM_by_held_mask": result}


def solver_verdicts(net, tl, tb, held, comp_l, comp_b, *, compare_residual_only=False):
    args = tl, tb, net["log_beta"], net["counts"], net["present"], held, comp_l, comp_b
    results = {}
    with np.errstate(all="ignore"):
        for name, solve in SOLVERS.items():
            u, ok = solve(*args, vertices=net["margin_vertices"])
            results[name] = {"valid": bool(ok[0])}
            if compare_residual_only:
                _, residual_ok = solve(*args)
                results[name]["residual_only_valid"] = bool(residual_ok[0])
                value = float(np.asarray(u)[0, 0])
                results[name]["log_free_H"] = value if np.isfinite(value) else None
    return results


def planted(name, state):
    ligands, volume, net, tl, tb, held, cl, cb = fixture.planted_system(state)
    forms = registry_counts(ligands, fixture.INPUTS["systems"][state["system"]]["binders"])
    primal = primal_margin(forms, held[:, 0], tl[:, 0], tb[:, 0])
    frozen = fixture.VALUES["validity"]["planted"][name]
    exact = Fraction(frozen["t_star_exact"]) / Fraction(volume)
    assert abs(primal - float(exact)) <= fixture.margin_bound(tl, tb, net)[0]
    errors = compare_margins(net, tl, tb, held, np.array([primal]))
    verdicts = solver_verdicts(net, tl, tb, held, cl, cb)
    assert all(result["valid"] == (exact > 0) for result in verdicts.values())
    return {
        "exact_margin_mM": str(exact),
        "primal_margin_mM": primal,
        "verdicts": verdicts,
        "absolute_error_mM": errors,
    }


def release_network(size):
    """Independent copies of the registered base/H-release pair, with unique form identifiers."""
    source = fixture.binder_spec("rel1", ("H",))
    binders = []
    for index in range(size):
        binder_id = f"rel_{index}"
        forms = tuple(
            (f"{binder_id}_{form_id}", counts, beta) for form_id, counts, beta in source[1]
        )
        binders.append((binder_id, forms, *source[2:]))
    return kernel.network(("H",), tuple(binders))


RELEASE_CASES = (
    ("feasible_control", -1.0, (0.5, 0.6, 0.6)),
    ("infeasible_control", -2.0, (0.5, 0.6, 0.6)),
    ("exact_boundary", -1.7, (0.5, 0.6, 0.6)),
    ("representable_interior", -0.8999999999999999, (0.3, 0.3, 0.3)),
    ("below_floor", -3.8000000000000003, (0.3, 0.3, 1.0, 1.1, 1.1)),
)


def release_ticks(total, amounts):
    """One common binary unit, with no rounded binder subtotal or tolerance at zero."""
    pairs = [x.as_integer_ratio() for x in (total, *amounts)]
    denominator = max(d for _, d in pairs)
    ticks = sum(n * (denominator // d) for n, d in pairs)
    exact = Fraction.from_float(total) + sum(map(Fraction.from_float, amounts))
    assert Fraction(ticks, denominator) == exact
    return ticks, denominator


def positive_bracket(net, total, ticks, denominator):
    """K M/(K+B) <= x <= K M/(K-H) for the copies with common K and H <= 0."""
    assert total <= 0 and np.all(net["present"])
    assert np.all(net["counts"][:, :, 0] == (0, -1))
    w = float(net["log_beta"][0, 1])
    assert np.all(net["log_beta"] == (0.0, w))
    if ticks <= 0:
        return None
    with localcontext() as ctx:
        ctx.prec = 70
        k = Decimal.from_float(w).exp()
        h = Decimal.from_float(total)
        margin = Decimal(ticks) / denominator
        b = margin - h
        lo, hi = k * margin / (k + b), k * margin / (k - h)
        # Cross-check against the stable positive root of x²+(K-H)x-KM=0.
        root = 2 * k * margin / (k - h + ((k - h) ** 2 + 4 * k * margin).sqrt())
        assert 0 < lo <= root <= hi
        return {
            "log_K_mM": w,
            "lower_mM": str(lo),
            "upper_mM": str(hi),
            "positive_root_mM": float(root),
        }


def release_orders():
    """Every distinct rel1 order at the three boundaries and neighboring stored H values.

    Each call keeps the same one-column shape. A different batch layout can select
    a different reduction. The two ordinary controls stay at their original H.
    """
    records, counts = [], {}
    for case, h, binders in RELEASE_CASES:
        net = release_network(len(binders))
        held, cl, cb = fixture.masks(net, 1)
        points = {0: h}
        if not case.endswith("_control"):
            points.update({side: math.nextafter(h, side * math.inf) for side in (-1, 1)})
        for step, total in sorted(points.items()):
            ticks, denominator = release_ticks(total, binders)
            feasible = ticks > 0
            bracket = positive_bracket(net, total, ticks, denominator)
            tl = np.array([[total]])
            backends = {name: [] for name in MARGINS}
            for order in sorted(set(permutations(binders))):
                assert release_ticks(total, order) == (ticks, denominator)
                tb = np.array(order)[:, None]
                args = tl, tb, net["counts"], net["present"], net["margin_vertices"], held
                verdicts = solver_verdicts(net, tl, tb, held, cl, cb, compare_residual_only=True)
                for name, run in MARGINS.items():
                    value = float(np.asarray(run(*args))[0])
                    assert math.isfinite(value)
                    # Report the trial log returned by the call with the margin guard.
                    # Invalid trials are excluded from the concentration comparison.
                    result = verdicts[name]
                    row = dict(order=order, margin_mM=value, **result)
                    if result["valid"] and bracket:
                        row["free_H_over_root"] = (
                            math.exp(result["log_free_H"]) / bracket["positive_root_mM"]
                        )
                    backends[name].append(row)
            for name, rows in backends.items():
                tally = counts.setdefault(
                    name,
                    dict(
                        orders=0,
                        margin_misses=0,
                        false_admits=0,
                        false_refusals=0,
                        order_sensitive_groups=0,
                    ),
                )
                tally["orders"] += len(rows)
                tally["margin_misses"] += sum((r["margin_mM"] > 0) != feasible for r in rows)
                tally["false_admits"] += sum(r["valid"] and not feasible for r in rows)
                tally["false_refusals"] += sum(not r["valid"] and feasible for r in rows)
                tally["order_sensitive_groups"] += len({r["valid"] for r in rows}) > 1
            records.append(
                dict(
                    case=case,
                    steps_in_H=step,
                    total_H_mM=total,
                    ticks=ticks,
                    denominator=denominator,
                    feasible=feasible,
                    reference=bracket,
                    backends=backends,
                )
            )
    print(json.dumps({"counts": counts, "groups": records}, indent=2, allow_nan=False))
    return int(
        any(c["margin_misses"] or c["false_admits"] or c["false_refusals"] for c in counts.values())
    )


def release_boundary():
    """At least one positive free solution exists exactly when total H + sum(T_B) is positive."""
    result, failures = {}, []
    for case, total, amounts in RELEASE_CASES:
        net = release_network(len(amounts))
        held, cl, cb = fixture.masks(net, 1)
        tl = np.array([[total]])
        tb = np.array(amounts)[:, None]
        exact = Fraction.from_float(total) + sum(map(Fraction.from_float, amounts))
        verdicts = solver_verdicts(net, tl, tb, held, cl, cb, compare_residual_only=True)
        args = tl, tb, net["counts"], net["present"], net["margin_vertices"], held
        for name, run in MARGINS.items():
            margin = float(np.asarray(run(*args))[0])
            verdict = verdicts[name]
            verdict["margin_mM"] = margin
            if (margin > 0) != (exact > 0) or verdict["valid"] != (exact > 0):
                failures.append(
                    {
                        "case": case,
                        "backend": name,
                        "expected_valid": exact > 0,
                        "margin_positive": margin > 0,
                        "valid": verdict["valid"],
                    }
                )
        result[case] = {
            "total_H_mM": total,
            "binder_totals_mM": amounts,
            "exact_margin_of_stored_inputs_mM": str(exact),
            "backends": verdicts,
        }
    return result, failures


def host_domain():
    """Exercise the current tissue parser on positive, zero and negative initial H inventories."""
    raw, _ = reference_cell("S7", 1)
    parse_spec(raw)
    verdicts = {"registered_positive_control": "admitted"}
    node = raw["model"]["cells"][0]
    for target in (0.0, -1.7):
        # Keep the fixed charge balanced while changing the H inventory.
        amount = target * node["volume_pL"]
        node["fixed_charge_equivalent_fmol"] -= amount - node["initial_amount_fmol"]["H"]
        node["initial_amount_fmol"]["H"] = amount
        try:
            parse_spec(raw)
        except ConfigError as exc:
            verdicts[str(target)] = str(exc)
        else:
            verdicts[str(target)] = "admitted"
    return verdicts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--orders", action="store_true", help="signed one-ligand boundary permutations"
    )
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    with jax.default_device(jax.devices("cpu")[0]):
        if args.orders:
            raise SystemExit(release_orders())
        systems = {name: registered(name) for name in fixture.INPUTS["systems"]}
        plants = {
            name: planted(name, state)
            for name, state in fixture.INPUTS["validity"]["planted"].items()
        }
        edges, failures = release_boundary()
    print(
        json.dumps(
            {
                "registered": systems,
                "planted": plants,
                "release_boundary": edges,
                "tissue_initial_H_mM": host_domain(),
                "classification_failures": failures,
            },
            indent=2,
            allow_nan=False,
        )
    )
    raise SystemExit(int(bool(failures)))
