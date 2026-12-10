"""Compare the Cells audit with the exact common interval for repeated reaction references."""

import json

from cells.definitions.specs import parse_spec
from cells.registry.thermodynamic_consistency import audit_spec
from validation.tissue.species_reactions_fixtures import species_world


def compare(centers):
    # Each source independently estimates the same neutral S → IsoB free energy.
    band = 1.0
    raw = species_world(extra=("IsoB",), faces=False)
    raw["model"]["standard_concentration_mM"] = 1000.0
    raw["model"]["thermodynamic_references"] = {
        "reactions": [
            {
                "id": name,
                "stoichiometry": {"S": -1, "IsoB": 1},
                "dG_RT": center,
                "tolerance_RT": band,
                "independent": True,
                "source": f"Synthetic reference centered at {center} RT",
            }
            for name, center in centers.items()
        ]
    }
    audit = audit_spec(parse_spec(raw))
    lower = max(centers.values()) - band
    upper = min(centers.values()) + band
    codes = [finding["code"] for finding in audit["findings"]]
    feasible = lower <= upper
    # In this one-reaction fixture a closed combination has coefficients summing to zero.
    # Recalculate each rejecting witness from the input bands and stoichiometry.
    witnesses = []
    for loop in audit["loops"]:
        if not loop["ok"]:
            coeff = {k.removeprefix("cited:"): v for k, v in loop["coefficients"].items()}
            residual = sum(v * centers[k] for k, v in coeff.items())
            allowance = band * sum(abs(v) for v in coeff.values())
            witnesses.append(sum(coeff.values()) == 0 and abs(residual) > allowance)
    return {
        "centers_RT": centers,
        "band_RT": band,
        "common_interval_RT": [lower, upper] if lower <= upper else None,
        "audit_ok": audit["ok"],
        "tested_loops": audit["loops"],
        "findings": codes,
        "verified_rejecting_witnesses": witnesses,
        "agrees": audit["ok"] == feasible and (
            not codes and not witnesses if feasible
            else "loop_closure_violation" in codes and bool(witnesses) and all(witnesses)
        ),
    }


if __name__ == "__main__":
    cases = {
        "center_first": {"a": 0.0, "b": 1.5, "c": -1.5},
        "high_first": {"a": 1.5, "b": 0.0, "c": -1.5},
        "extremes_alone": {"b": 1.5, "c": -1.5},
        "touching_intervals": {"a": 0.0, "b": 1.0, "c": -1.0},
        "overlapping_intervals": {"a": 0.0, "b": 0.5, "c": 1.25},
    }
    results = {name: compare(centers) for name, centers in cases.items()}
    print(json.dumps(results, indent=2, allow_nan=False))
    raise SystemExit(0 if all(case["agrees"] for case in results.values()) else 1)
