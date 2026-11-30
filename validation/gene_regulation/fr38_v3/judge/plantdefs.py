"""The fifteen plants as registered (CRITERIA.md section 6.1; SPEC.md section 10; reading 1, item 2).

Each plant names its must-catch run, its kind, its named checks and its negative control. The quantities that
the references size (SPEC.md section 10) are formed from the family model, with the IDs that CRITERIA.md
section 6.1 names.
"""

# name -> definition
PLANTS = {
    "Pa1": {"family": "A", "kind": "world data", "must": "A", "checks": [("C2", "labels")], "negative": "physical"},
    "Pa2": {"family": "A", "kind": "patch", "must": "A reordered", "checks": [("E3", "labels")], "negative": "physical"},
    "Pa3": {"family": "A", "kind": "patch", "must": "A", "checks": [("C2", "removed_rows")], "negative": "physical"},
    "Pa4": {"family": "A", "kind": "patch", "must": "A", "checks": [("C2", "g1_counters")],
            "negative": "physical_less_generations"},
    "Pa5": {"family": "A", "kind": "patch", "must": "A restart", "checks": [("E2", "part 2")], "negative": "part 1"},
    "Pc1": {"family": "C", "kind": "patch", "must": "C", "checks": [("C2", "labels")], "negative": "physical"},
    "Pc2": {"family": "C", "kind": "patch", "must": "C", "checks": [("C2", "labels")], "negative": "physical"},
    "Pc3": {"family": "C", "kind": "host form", "must": "C", "checks": [("C2", "route2")], "negative": None},
    "Pc4": {"family": "C", "kind": "patch", "must": "C", "checks": [("C2", "node_labels")], "negative": "physical"},
    "Pd1": {"family": "D", "kind": "world data", "must": "D rate0", "checks": [("C1", "zero_route")], "negative": None},
    "Pd2": {"family": "D", "kind": "record", "must": "D", "checks": [("C0", "missing_series")], "negative": None},
    "Pd3": {"family": "D", "kind": "host form", "must": "D", "checks": [("C2", "route2_one_route")], "negative": None},
    "Pd4": {"family": "D", "kind": "record", "must": "D", "checks": [("C2", "summed_loss"), ("C4", "summed_loss")],
            "negative": None},
    "Pd5": {"family": "D", "kind": "patch", "must": "D", "checks": [("C2", "two_routes")], "negative": None},
    "Pd6": {"family": "D", "kind": "host form", "must": "D", "checks": [("C2", "survival_ratio")], "negative": None},
}

# The IDs that CRITERIA.md section 6.1 and inputs.json's judge_plants name
PD2_SERIES = "int_D_row@R_s@cell_0"
PD3_COHORT = "tx/g0/win/durable"
PD3_ROUTE = "deg_R_a"
PD4_SERIES = "int_D_row@R@cell_0"
PD4_REPLACEMENT = "int_D@deg_R_a"
PD5_SERIES = ["n_R@cell_0", "n_M2@cell_0", "int_D@deg_R_b"]
PD6_COHORT = "tx/g0/win/durable"
PC4_PLACE = "space_0"
SIZED = ["Pa1", "Pa2", "Pa3", "Pa4", "Pc1", "Pc2", "Pc3", "Pc4", "Pd1", "Pd3", "Pd4", "Pd5", "Pd6"]


def route2_quantity(cohort, place):
    return f"route2/{cohort}@{place}"


def survival_quantity(cohort):
    return f"survival_ratio/{cohort}"


def named_readouts(fam, plant, run):
    """The readouts a plant's named check compares (its catch set), as series names or reading 1's names."""
    pub = fam.published(fam.reference_run(run))
    if plant in ("Pa1", "Pa2", "Pc1", "Pc2"):
        return [n for n, s in pub.items() if s.kind == "label"]
    if plant == "Pa3":
        return [n for n, s in pub.items() if s.kind == "removed"]
    if plant == "Pa4":
        return [n for n, s in pub.items() if s.attrs.get("generation") and s.attrs["k"] >= 1]
    if plant == "Pc4":
        return [n for n, s in pub.items() if s.kind == "label" and s.attrs["place"] == PC4_PLACE]
    if plant == "Pc3":
        return [route2_quantity(c["name"], q) for c in fam.cohorts for q in list(c["places"]) + ["total"]]
    if plant == "Pd1":
        out = []
        for rid, r in fam.zero_rate.items():
            out += [f"int_D@{rid}", f"H_deg@{rid}", f"label_{r['row']}@{r['place']}/{fam.base_label}"]
        return out
    if plant == "Pd3":
        c = next(c for c in fam.cohorts if c["name"] == PD3_COHORT)
        return [route2_quantity(c["name"], q) for q in list(c["places"]) + ["total"]]
    if plant == "Pd4":
        return [PD4_SERIES]
    if plant == "Pd5":
        return PD5_SERIES + [n for n, s in pub.items() if s.kind == "label" and s.attrs["row"] == "R"]
    if plant == "Pd6":
        return [survival_quantity(PD6_COHORT)]
    return []


def sized_quantities(fam, plant):
    """SPEC.md section 10: every quantity the references size for a plant (reading 1: each is listed)."""
    run = PLANTS[plant]["must"]
    ref_run = fam.reference_run(run)
    pub = fam.published(ref_run)
    if plant in ("Pa1", "Pa2"):
        return [n for n, s in pub.items() if s.kind == "label"]
    if plant == "Pa3":
        return [n for n, s in pub.items() if s.kind in ("removed", "removed_H")]
    if plant == "Pa4":
        return [n for n, s in pub.items() if s.attrs.get("generation") and s.attrs["k"] >= 1]
    if plant in ("Pc1", "Pc2"):
        return [n for n, s in pub.items() if s.kind == "label"]
    if plant == "Pc4":
        return [n for n, s in pub.items() if s.kind == "label" and s.attrs["place"] == PC4_PLACE]
    if plant in ("Pc3", "Pd3", "Pd6"):
        return named_readouts(fam, plant, run)
    if plant == "Pd1":
        out = []
        for rid, r in fam.zero_rate.items():
            out += [f"int_D@{rid}", f"H_deg@{rid}", f"n_{r['row']}@{r['place']}",
                    f"label_{r['row']}@{r['place']}/{fam.base_label}"]
        return out
    if plant == "Pd4":
        return [PD4_SERIES]
    if plant == "Pd5":
        rows = ["n_R@cell_0", "n_M@cell_0", "n_M2@cell_0"]
        counters = [f"int_D@{rid}" for rid, r in fam.base_routes.items() if r["row"] == "R"]
        return rows + counters + [n for n, s in pub.items() if s.kind == "label" and s.attrs["row"] == "R"]
    return []
