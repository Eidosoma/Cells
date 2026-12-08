"""cells.cycle.nadh_quinone_oxidoreductase_nonpumping@1: general reversible non-proton-pumping
type-II NADH:quinone oxidoreductase in Frame B (FR-82;
docs/STOICHIOMETRIC_BIOENERGETIC_CYCLES_DESIGN.md §2.2).

Per forward cycle, one NADH is oxidized by one membrane quinone on the N side with one scalar
proton consumed from N and zero protons translocated across the membrane:

    NADH2-(N) + Q(N) + H+(N) <-> NAD-(N) + QH2(N),   q = 0

All standard chemical potentials come exclusively from the species registry:

    x = dG / RT = g0 + ln(([NAD]_N [QH2]_N) / ([NADH]_N [Q]_N [H]_N)).

Its reversible saturable monomial prefactor (c° = 1 mM) is

    S = (1 + K_NADH / [NADH]_N)^-1 (1 + K_Q / [Q]_N)^-1,

so J+ = k a S, J- = J+ exp(x), J = J+ - J-, and local detailed balance J+/J- = exp(-x) holds
identically. The law declares itself electroneutral (q = 0, dJ/dpsi = 0).

Not claimed: any specific quinone headgroup or enzyme kinetic constants; all standard potentials
come from species_registry and all kinetic constants are declared by each population.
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

LAW_ID = "cells.cycle.nadh_quinone_oxidoreductase_nonpumping@1"
DECLARED_ID = qualified(LAW_ID)  # As definitions write it; a module-level name, for the manifest.
CYCLE = CycleForm(
    kinetics="monomial",
    roles=(("NADH", -2), ("Q", 0), ("NAD", -1), ("QH2", 0), ("H", 1)),
    rows=(("NADH", "N"), ("Q", "N"), ("NAD", "N"), ("QH2", "N"), ("H", "N")),
    modes=(("oxidation", (-1, -1, 1, 1, -1)),),
    parameters=(
        Parameter("K_NADH_mM", "mM", positive=True),
        Parameter("K_Q_mM", "mM", positive=True),
    ),
    monomial=MonomialForm(
        (
            MonomialRate(
                factors=(
                    # [NADH]_N / ([NADH]_N + K_NADH) = (1 + K_NADH / [NADH]_N)^-1.
                    MonomialFactor(
                        1.0, (MonomialTerm("K_NADH_mM", ((Reference("NADH", "N"), -1.0),)),)
                    ),
                    # [Q]_N / ([Q]_N + K_Q) = (1 + K_Q / [Q]_N)^-1.
                    MonomialFactor(1.0, (MonomialTerm("K_Q_mM", ((Reference("Q", "N"), -1.0),)),)),
                ),
            ),
        ),
        standard_state_mM=1.0,
    ),
)
LAW = CycleLaw(
    DECLARED_ID,
    reads=("cells.binding.rapid_binding@1",),
    forms="base",  # Frame B: every move in base forms, every proton counted.
    material_term="material_term",
    electroneutral=True,
    cycle=CYCLE,
    host="cells.kind.transporter@1",
    provenance="cited",
    source=Citation(
        "general reversible non-proton-pumping type-II NADH:quinone oxidoreductase stoichiometry "
        "in Frame B with local detailed balance and saturable substrate kinetics",
        "docs/STOICHIOMETRIC_BIOENERGETIC_CYCLES_DESIGN.md §2.2; local detailed balance as in "
        "Seifert (2012) §9.4.5",
        "no biochemical number is taken: K_NADH_mM, K_Q_mM and capacity are declared by the "
        "population, and all standard potentials come from species_registry",
        (
            "the two-substrate Michaelis-Menten prefactor is a synthetic detailed-balance form, "
            "not a measured ping-pong kinetic mechanism",
            "strictly non-electrogenic (q = 0); proton-pumping NADH dehydrogenases are separate "
            "laws",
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
