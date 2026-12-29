"""Check the rapid-binding response against standard potentials and the differentiated residual."""

import argparse
import json
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from cells.laws.reactions import rapid_binding as kernel
from tests.unit import test_rapid_binding_kernel as fixture

# The raw second moment minus the product of means can cancel near saturation.
# Scale each entry by its own uncentered absolute terms in mM.
TERM_TOLERANCE = 128 * np.finfo(float).eps
compiled = jax.jit(lambda *args: kernel._hessian(*args, xp=jnp))


def residual_at(u, tb, beta, counts, present, held):
    return kernel.residual(u, jnp.zeros_like(u), tb, beta, counts, present, held, xp=jnp)[0]


jacobian = jax.jit(jax.vmap(jax.jacfwd(residual_at), in_axes=(1, 1, None, None, None, 1)))


def decimal_response(ligands, binders, free, totals):
    """Centered covariance with independent form weights, including every signed exponent."""
    with localcontext() as ctx:
        ctx.prec = 80
        reg = fixture.REGISTRY
        c0 = Decimal(reg["standard_concentration_mM"])
        x = [Decimal(v) for v in free]
        activity = [
            x[j] / c0 * Decimal(reg["species"][name]["mu0_RT"]).exp()
            for j, name in enumerate(ligands)
        ]
        size = len(x)
        response = [[x[j] if j == k else Decimal(0) for k in range(size)] for j in range(size)]
        scale = [row.copy() for row in response]
        for binder, total in zip(binders, totals, strict=True):
            forms = reg["binders"][binder]["forms"]
            counts = [[f.get("counts", {}).get(ligand, 0) for ligand in ligands] for f in forms]
            weights = []
            for form, row in zip(forms, counts, strict=True):
                weight = (-Decimal(form["mu0_RT"])).exp()  # Common base weight cancels.
                for a, n in zip(activity, row, strict=True):
                    weight *= a**n
                weights.append(weight)
            z = sum(weights)
            probs = [w / z for w in weights]
            mean = [sum(p * n[j] for p, n in zip(probs, counts, strict=True)) for j in range(size)]
            absolute = [
                sum(p * abs(n[j]) for p, n in zip(probs, counts, strict=True)) for j in range(size)
            ]
            for j in range(size):
                for k in range(size):
                    cov = sum(
                        p * (n[j] - mean[j]) * (n[k] - mean[k])
                        for p, n in zip(probs, counts, strict=True)
                    )
                    moment = sum(p * abs(n[j] * n[k]) for p, n in zip(probs, counts, strict=True))
                    response[j][k] += Decimal(total) * cov
                    scale[j][k] += Decimal(total) * (moment + absolute[j] * absolute[k])
        return np.asarray(response, dtype=float), np.asarray(scale, dtype=float)


def masked(matrix, held):
    identity = np.eye(len(held))[:, :, None]
    return np.where(held[:, None] & held[None, :], matrix, identity)


def errors(actual, reference, scale):
    difference = np.abs(actual - reference)
    np.testing.assert_array_equal(actual[scale == 0], reference[scale == 0])
    scaled = np.divide(difference, scale, out=np.zeros_like(scale), where=scale > 0)
    assert np.all(scaled <= TERM_TOLERANCE), float(np.max(scaled))
    return {"max_abs_mM": float(np.max(difference)), "max_fraction_of_terms": float(np.max(scaled))}


def response_matrices(args):
    return {
        "numpy": kernel._hessian(*args, xp=np),
        "jax_jit_cpu": np.asarray(compiled(*args)),
        "residual_jacobian": np.moveaxis(np.asarray(jacobian(*args)), 0, -1),
    }


def common_reference(logs, copies, total):
    """The last two alternatives shift the tested direction by -1. All others give zero."""
    with localcontext() as ctx:
        ctx.prec = 80
        terms = [(-Decimal(u) * k).exp() for u, k in zip(logs, copies, strict=True)]
        on = sum(terms[-2:])
        off = 1 + sum(terms[:-2])
        free = sum(Decimal(u).exp() / (k * k) for u, k in zip(logs[-2:], copies[-2:], strict=True))
        reference = free + Decimal(total) * on * off / (on + off) ** 2
        # The original entry test uses the sum of absolute moment terms.
        # Keep that scale visible alongside the exact directional sign.
        prob = [w / (on + off) for w in terms]
        values = np.zeros((len(logs), len(logs)))
        scale = np.zeros_like(values)
        for i, k in enumerate(copies):
            diagonal = Decimal(logs[i]).exp() + Decimal(total) * k**2 * prob[i]
            for j, n in enumerate(copies):
                pos = diagonal if i == j else Decimal(0)
                neg = Decimal(total) * k * n * prob[i] * prob[j]
                values[i, j] = float(pos - neg)
                scale[i, j] = float(pos + neg)
        return reference, values, scale


def curvature_rows(copies, inputs):
    ligands = tuple("XYZ"[: len(copies)])
    forms = (("base", (), 0.0),) + tuple(
        (f"release{s}", ((s, -k),), 0.0) for s, k in zip(ligands, copies, strict=True)
    )
    net = kernel.network(ligands, (("choice", forms, 1.0, tuple((s, 1.0) for s in ligands)),))
    beta, counts, present = (net[k] for k in ("log_beta", "counts", "present"))
    expected = np.vstack((np.zeros(len(copies)), -np.diag(copies)))[None]
    np.testing.assert_array_equal(counts, expected)
    assert not beta.any() and present.all()
    u = np.array([logs for logs, _ in inputs], dtype=float).T.copy()
    tb = np.array([[total for _, total in inputs]], dtype=float)
    held = np.ones_like(u, dtype=bool)
    matrices = response_matrices((u, tb, beta, counts, present, held))
    # Separate form calls diagnose loss of normalization. They do not
    # observe the Hessian compiler's intermediate values.
    forms_args = (u, beta, counts, present)
    jax_forms = jax.jit(lambda *a: kernel._forms(*a, xp=jnp)[2])
    weights = {
        "numpy": kernel._forms(*forms_args, xp=np)[2],
        "jax_jit_cpu": np.asarray(jax_forms(*forms_args)),
    }
    # Preserve exact directions even when 1/k is not a binary64 number.
    v = [Fraction(0)] * (len(copies) - 2) + [Fraction(1, k) for k in copies[-2:]]
    for col, (logs, total) in enumerate(inputs):
        ref, values, scale = common_reference(logs, copies, total)
        assert ref > 0
        for name, stack in matrices.items():
            mat = stack[..., col]
            assert np.isfinite(mat).all()
            # Each stored binary64 entry is a dyadic. No floating eigenvalue
            # or dot product enters the necessary strict sign test.
            q = sum(
                a * b * Fraction(float(mat[i, j])) for i, a in enumerate(v) for j, b in enumerate(v)
            )
            error = np.abs(values - mat)
            entry_ok = np.all(error <= TERM_TOLERANCE * scale)
            excess = None
            if name in weights:
                last_two = weights[name][0, -2:, col]
                excess = str(sum(Fraction(float(w)) for w in last_two) - 1)
            yield dict(
                release_counts=copies,
                log_free_over_1mM=logs,
                binder_mM=total,
                backend=name,
                direction=list(map(str, v)),
                reference_mM=str(ref),
                matrix_mM=mat.tolist(),
                quadratic_mM=str(q),
                entries_within_tolerance=bool(entry_ok),
                separate_form_excess=excess,
                positive=q > 0,
            )


def curvature():
    """Test fixed log concentrations directly, without a Newton solve or signed targets."""
    pairs = [
        ((-2.0, -3.0), 1.0),
        ((-34.0, -35.0), 1.0),
        ((-36.0, -37.0), 1.0),
        ((-40.0, -41.0), 1.0),
        ((-40.0, -40.0), 1.0),
        ((-40.0, -41.0), 0.0),
    ]
    # A state observed during a signed three-ligand solve. Here all three
    # are held regardless of the zero in the first direction component.
    triple = [((-41.10934415174217, -36.84594798216156, -30.647473966933717), 1.0)]
    rows = list(curvature_rows((1, 1), pairs)) + list(curvature_rows((7, 9, 11), triple))
    assert len(rows) == 21
    return dict(rows=rows, term_tolerance=TERM_TOLERANCE, passed=all(r["positive"] for r in rows))


def compare_system(name):
    ligands, binders, _, net = fixture.system(name)
    states = fixture.VALUES["systems"][name]["states"]
    free = np.array([[s["x_mM"][label] for s in states] for label in ligands])
    u = np.log(free)
    _, tb = fixture.totals(name, ligands, binders)
    refs = [decimal_response(ligands, binders, x, t) for x, t in zip(free.T, tb.T, strict=True)]
    reference, scale = (np.stack(group, axis=-1) for group in zip(*refs, strict=True))
    beta, counts, present = (net[k] for k in ("log_beta", "counts", "present"))
    held = np.ones_like(u, dtype=bool)
    args = u, tb, beta, counts, present, held
    matrices = response_matrices(args)
    metrics = {}
    for backend, values in matrices.items():
        metric = errors(values, reference, scale)
        errors(values.swapaxes(0, 1), values, scale)
        smallest = float(np.min(np.linalg.eigvalsh(np.moveaxis(values, -1, 0))))
        assert smallest > 0, (name, backend, smallest)
        metrics[backend] = dict(metric, min_eigenvalue_mM=smallest)

    # Cycle the missing coordinate across states; also exercise the all-unheld identity.
    partial = held.copy()
    partial[np.arange(len(states)) % len(ligands), np.arange(len(states))] = False
    partial[:, 0] = False
    empty = np.zeros_like(tb)
    free_diagonal = free[:, None] * np.eye(len(ligands))[:, :, None]
    for evaluate in (lambda *xs: kernel._hessian(*xs, xp=np), compiled):
        errors(
            np.asarray(evaluate(*args[:-1], partial)),
            masked(reference, partial),
            masked(scale, partial),
        )
        errors(np.asarray(evaluate(u, empty, *args[2:])), free_diagonal, free_diagonal)
    # Each chemistry would catch a solver that dropped the entire binder response.
    assert np.any(np.abs(free_diagonal - reference) > TERM_TOLERANCE * scale)
    result = {
        "states": len(states),
        "matrix_entries": int(reference.size),
        "errors": metrics,
        "masked_and_empty_controls": True,
        "missing_covariance_detected": True,
    }
    if name == "S7":
        h, mg = ligands.index("H"), ligands.index("Mg")
        assert np.all(reference[h, mg] < 0) and np.all(reference[mg, mg] > 0)
        for matrix in matrices.values():
            assert np.all(matrix[h, mg] < 0) and np.all(matrix[mg, mg] > 0)
        result["negative_H_Mg_responses"] = int(np.count_nonzero(reference[h, mg] < 0))
    return result


def titration():
    record = json.loads(
        (Path(__file__).parent / "data" / "ward1998_mgatp_titration.json").read_text()
    )
    low, high = record["figure_1_markers"]
    dx, dr = (
        record["reading_precision"]["free_Mg_uM"],
        record["reading_precision"]["bound_to_unbound"],
    )

    def fraction(ratio):
        return ratio / (1 + ratio)

    assert low["free_Mg_uM"] + dx < high["free_Mg_uM"] - dx
    fractions = [fraction(point["bound_to_unbound"]) for point in (low, high)]
    min_increase = fraction(high["bound_to_unbound"] - dr) - fraction(low["bound_to_unbound"] + dr)
    assert min_increase > 0
    # The existing cross-preparation check supplies an external affinity. Neither marker is fitted.
    data = Path(__file__).parent / "data"
    affinity = json.loads((data / "mgatp_binding.json").read_text())["zhang1997"]
    kd = affinity["apparent_kd_uM_by_pH"][str(record["pH"])]["mean"] * 1e-3
    c0 = fixture.C0
    forms = (("apo", (), 0.0), ("MgATP", (("Mg", 1),), np.log(c0 / kd)))
    net = kernel.network(("Mg",), (("ATP", forms, c0, (("Mg", 1.0),)),))
    free = np.array([[p["free_Mg_uM"] * 1e-3 for p in (low, high)]])
    tb = np.full_like(free, record["ATP_mM"])
    _, amounts = kernel.speciation(
        np.log(free), tb, net["log_beta"], net["counts"], net["present"], xp=np
    )
    predicted = amounts[0, 1] / tb[0]
    assert predicted[1] > predicted[0]
    return {
        "observed_fractions": fractions,
        "increase": fractions[1] - fractions[0],
        "minimum_increase_within_graph_reading_precision": min_increase,
        "external_kd_mM": kd,
        "predicted_fractions": predicted.tolist(),
        "predicted_increase": float(predicted[1] - predicted[0]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curvature", action="store_true", help="check fixed binding directions")
    options = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    with jax.default_device(jax.devices("cpu")[0]):
        if options.curvature:
            verdict = curvature()
            print(json.dumps(verdict, indent=2, allow_nan=False))
            raise SystemExit(0 if verdict["passed"] else 1)
        systems = {name: compare_system(name) for name in fixture.INPUTS["systems"]}
        print(
            json.dumps(
                {
                    "systems": systems,
                    "term_tolerance": TERM_TOLERANCE,
                    "states": sum(s["states"] for s in systems.values()),
                    "entries_per_backend": sum(s["matrix_entries"] for s in systems.values()),
                    "ward1998": titration(),
                },
                indent=2,
                allow_nan=False,
            )
        )
