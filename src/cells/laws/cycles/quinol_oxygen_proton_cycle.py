"""cells.cycle.quinol_oxygen_proton_cycle@1: general reversible n_H-proton-translocating
quinol:O2 terminal oxidase in Frame B (FR-82;
docs/STOICHIOMETRIC_BIOENERGETIC_CYCLES_DESIGN.md §2.3).

Per forward cycle (per O2 reduced, four electrons transferred), two quinols are oxidized at N while
n_H protons are translocated from N to P:

    2 QH2(N) + O2(N) + n_H H+(N) <-> 2 Q(N) + n_H H+(P) (+ 2 H2O),   q = +n_H

where n_H is an integer population parameter in [0, 12]:
- n_H = 0: uncoupled quinol oxidase (alternative oxidase, q = 0);
- n_H = 4: non-pumping Q-loop oxidase (1 H+/e-, q = +4);
- n_H = 8: proton-pumping heme-copper terminal oxidase (2 H+/e-, q = +8).

All standard chemical potentials come exclusively from the species registry:

    x = dG / RT = g0 + 2 ln([Q]_N / [QH2]_N) - ln[O2]_N + n_H ln([H]_P / [H]_N) - n_H psi,

with psi = F (phi_N - phi_P) / RT. Because O2 reduction is strongly exergonic (x << -80 at low
PMF), the monomial form's one-sided domain (x <= 80) admits all respiratory states. Its prefactor
(c° = 1000 mM = 1 M, matching k_O2 in M) uses affinity share 4 (four single-electron steps per O2):

    S_0 = (1 + k_O2 / [O2]_N)^-1 (1 + [Q]_N / [QH2]_N)^-2,
    S = S_0 / (1 + e^(x/4) + e^(x/2) + e^(3x/4)),

so J+ = k a S, J- = J+ exp(x), J = J+ - J- = k a S_0 (1 - e^(x/4)), and local detailed balance
J+/J- = exp(-x) holds identically for every n_H in [0, 12].

Not claimed: any specific heme-copper or cytochrome-bd enzyme parameters, peroxide intermediates,
or reactive oxygen side reactions; all kinetic parameters are declared by each population.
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

LAW_ID = "cells.cycle.quinol_oxygen_proton_cycle@1"
DECLARED_ID = qualified(LAW_ID)  # As definitions write it; a module-level name, for the manifest.
STOICHIOMETRY_RANGE = (0, 12)  # Integer protons translocated N -> P per O2 reduced (4 e-).
CYCLE = CycleForm(
    kinetics="monomial",
    roles=(("QH2", 0), ("O2", 0), ("Q", 0), ("H", 1)),
    rows=(("QH2", "N"), ("O2", "N"), ("Q", "N"), ("H", "N"), ("H", "P")),
    modes=(("reduction", (-2, -1, 2, "-n_H", "n_H")),),
    parameters=(
        Parameter(
            "n_H",
            "1",
            low=STOICHIOMETRY_RANGE[0],
            high=STOICHIOMETRY_RANGE[1],
            integer=True,
        ),
        Parameter("k_O2", "M", positive=True),
    ),
    monomial=MonomialForm(
        (
            MonomialRate(
                factors=(
                    # [O2]_N / ([O2]_N + k_O2) = (1 + k_O2 / [O2]_N)^-1 (activities in M).
                    MonomialFactor(1.0, (MonomialTerm("k_O2", ((Reference("O2", "N"), -1.0),)),)),
                    # ([QH2]_N / ([QH2]_N + [Q]_N))^2 = (1 + [Q]_N / [QH2]_N)^-2.
                    MonomialFactor(
                        2.0,
                        (
                            MonomialTerm(
                                1.0,
                                ((Reference("Q", "N"), 1.0), (Reference("QH2", "N"), -1.0)),
                            ),
                        ),
                    ),
                ),
                share=4,  # 4 single-electron steps per O2: J = k a S_0 (1 - e^(x/4)).
            ),
        ),
        standard_state_mM=1000.0,
    ),
)
LAW = CycleLaw(
    DECLARED_ID,
    reads=("cells.binding.rapid_binding@1",),
    forms="base",  # Frame B: every move in base forms, every proton counted.
    stage_term="stage_term",
    material_term="material_term",
    cycle=CYCLE,
    host="cells.kind.transporter@1",
    provenance="cited",
    source=Citation(
        "general reversible n_H-proton-translocating quinol:O2 terminal oxidase stoichiometry in "
        "Frame B with local detailed balance, O2 saturation and four-electron affinity sharing",
        "docs/STOICHIOMETRIC_BIOENERGETIC_CYCLES_DESIGN.md §2.3; local detailed balance as in "
        "Seifert (2012) §9.4.5",
        "no biochemical number is taken: n_H, k_O2 and capacity are declared by the population, "
        "and all standard potentials come from species_registry",
        (
            "the O2 saturation and quinol-fraction prefactor with affinity share 4 is a synthetic "
            "detailed-balance form, not a measured catalytic cycle of a specific terminal oxidase",
            "tight coupling of n_H protons per O2 (0..12); slip and partial-reduction side "
            "reactions are not modelled",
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
