"""cells.cycle.pep_sugar_phosphotransferase@1: general reversible PEP-dependent group-translocation
sugar phosphotransferase in Frame B (FR-82;
docs/STOICHIOMETRIC_BIOENERGETIC_CYCLES_DESIGN.md §2.4).

Per forward cycle, one neutral sugar enters from P and is phosphorylated at N using one
phosphoenolpyruvate (PEP3-) to yield phosphorylated sugar (SugarP2-) and pyruvate (Pyruvate-):

    Sugar(P) + PEP3-(N) <-> SugarP2-(N) + Pyruvate-(N),   q = 0

All standard chemical potentials come exclusively from the species registry:

    x = dG / RT = g0 + ln(([SugarP]_N [Pyruvate]_N) / ([Sugar]_P [PEP]_N)).

Its reversible saturable monomial prefactor (c° = 1 mM) is

    S = (1 + K_Sugar / [Sugar]_P)^-1 (1 + K_PEP / [PEP]_N)^-1,

so J+ = k a S, J- = J+ exp(x), J = J+ - J-, and local detailed balance J+/J- = exp(-x) holds
identically. Because only neutral sugar crosses P -> N, the cycle is electroneutral (q = 0,
dJ/dpsi = 0).

Not claimed: explicit EI/HPr/EII phosphorelay intermediate pools, catabolite-repression regulation,
or sugar-specific kinetic parameters; all standard potentials come from species_registry and all
kinetic constants are declared by each population.
"""

from cells.laws.cycles.forms import (
    CycleForm,
    MonomialFactor,
    MonomialForm,
    MonomialRate,
    MonomialTerm,
    Parameter,
    Reference,
)
from cells.modules import Citation, CitedWork, CycleLaw, qualified

LAW_ID = "cells.cycle.pep_sugar_phosphotransferase@1"
DECLARED_ID = qualified(LAW_ID)  # As definitions write it; a module-level name, for the manifest.
CYCLE = CycleForm(
    kinetics="monomial",
    roles=(("Sugar", 0), ("PEP", -3), ("SugarP", -2), ("Pyruvate", -1)),
    rows=(("Sugar", "P"), ("PEP", "N"), ("SugarP", "N"), ("Pyruvate", "N")),
    modes=(("import", (-1, -1, 1, 1)),),
    parameters=(
        Parameter("K_Sugar_mM", "mM", positive=True),
        Parameter("K_PEP_mM", "mM", positive=True),
    ),
    monomial=MonomialForm(
        (
            MonomialRate(
                factors=(
                    # [Sugar]_P / ([Sugar]_P + K_Sugar) = (1 + K_Sugar / [Sugar]_P)^-1.
                    MonomialFactor(
                        1.0, (MonomialTerm("K_Sugar_mM", ((Reference("Sugar", "P"), -1.0),)),)
                    ),
                    # [PEP]_N / ([PEP]_N + K_PEP) = (1 + K_PEP / [PEP]_N)^-1.
                    MonomialFactor(
                        1.0, (MonomialTerm("K_PEP_mM", ((Reference("PEP", "N"), -1.0),)),)
                    ),
                ),
            ),
        ),
        standard_state_mM=1.0,
    ),
)
LAW = CycleLaw(
    DECLARED_ID,
    reads=("cells.binding.rapid_binding@1",),
    forms="base",  # Frame B: every move in base forms, zero scalar protons.
    material_term="material_term",
    electroneutral=True,
    cycle=CYCLE,
    host="cells.kind.transporter@1",
    provenance="cited",
    source=Citation(
        "general reversible PEP-dependent group-translocation sugar phosphotransferase "
        "stoichiometry in Frame B with local detailed balance and saturable substrate kinetics",
        "docs/STOICHIOMETRIC_BIOENERGETIC_CYCLES_DESIGN.md §2.4; local detailed balance as in "
        "Seifert (2012) §9.4.5",
        "no biochemical number is taken: K_Sugar_mM, K_PEP_mM and capacity are declared by the "
        "population, and all standard potentials come from species_registry",
        (
            "lumps the PEP-to-sugar phosphorelay (EI/HPr/EII) into one reversible group-"
            "translocation cycle with a synthetic Michaelis-Menten prefactor",
            "strictly electroneutral (q = 0); charged sugar substrates are separate laws",
        ),
        (
            CitedWork(
                ("Seifert U",),
                2012,
                "Stochastic thermodynamics, fluctuation theorems and molecular machines",
                doi="10.1088/0034-4885/75/12/126001",
            ),
        ),
    ),
    test="tests/unit/test_cycle_kind.py"
    "::test_four_bioenergetic_cycle_laws_meet_thermodynamics_and_each_plant_misses",
)
