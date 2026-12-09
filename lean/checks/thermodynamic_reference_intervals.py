"""Compare the Cells basis-cycle audit with a common interval for one reaction."""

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
    return {
        "centers_RT": centers,
        "band_RT": band,
        "common_interval_RT": [lower, upper] if lower <= upper else None,
        "audit_ok": audit["ok"],
        "tested_loops": audit["loops"],
        "findings": [finding["code"] for finding in audit["findings"]],
    }


if __name__ == "__main__":
    cases = {
        "center_first": {"a": 0.0, "b": 1.5, "c": -1.5},
        "high_first": {"a": 1.5, "b": 0.0, "c": -1.5},
        "extremes_alone": {"b": 1.5, "c": -1.5},
        "touching_intervals": {"a": 0.0, "b": 1.0, "c": -1.0},
    }
    print(json.dumps({name: compare(centers) for name, centers in cases.items()}, indent=2))
