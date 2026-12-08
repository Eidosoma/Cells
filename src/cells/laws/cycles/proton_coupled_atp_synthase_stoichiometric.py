"""cells.cycle.proton_coupled_atp_synthase_stoichiometric@1: general reversible n_H-proton-coupled
F1F0 ATP synthase in Frame B (FR-82; docs/STOICHIOMETRIC_BIOENERGETIC_CYCLES_DESIGN.md §2.1).

Per forward cycle, one ATP is synthesized at the N end while n_H protons enter from P and
(n_H - 1) protons are released at N (one scalar proton is consumed into water):

    ADP3-(N) + HPO4 2-(N) + n_H H+(P) <-> ATP4-(N) + (n_H - 1) H+(N) (+ H2O),   q = -n_H

where n_H is an integer population parameter in [1, 8], expressed in the cycle form via
Affine("n_H", 1, -1) for H@N and "-n_H" for H@P. This single law covers mitochondrial (n_H = 3),
bacterial/chloroplast (n_H = 4), and arbitrary integer proton-to-ATP stoichiometries.

All standard chemical potentials come exclusively from the species registry:

    x = dG / RT = g0 + ln([ATP]_N / ([ADP]_N [Pi]_N)) + (n_H - 1) ln[H]_N - n_H ln[H]_P + n_H psi,

with psi = F (phi_N - phi_P) / RT. Its reversible saturable monomial prefactor (c° = 1 mM) is

    S = (1 + K_ADP/[ADP]_N)^-1 (1 + K_Pi/[Pi]_N)^-1 (1 + [ATP]_N/K_ATP)^-1
        * (1 + (([H]_N / [H]_P) exp(psi))^(n_H / 2))^-1,

so J+ = k a S, J- = J+ exp(x), J = J+ - J-, and local detailed balance J+/J- = exp(-x) holds
identically for every n_H, every positive concentration, and every membrane voltage. Both J+ and J-
remain nonsingular as any non-proton substrate or product ([ADP]_N, [Pi]_N, or [ATP]_N) vanishes;
positive aqueous [H+] > 0 is guarded by the monomial positivity and x <= 80 domain checks.

Not claimed: any specific organism's rotor gear or kinetic constants, Mg2+ speciation factors beyond
what a declared cells.binding.rapid_binding@1 closure provides on base forms, or uncoupled proton slip.
"""

from cells.laws.cycles.forms import (
    Affine,
    CycleForm,
    MonomialFactor,
    MonomialForm,
    MonomialRate,
    MonomialTerm,
    Parameter,
    Reference,
    Scaled,
)
from cells.modules import Citation, CitedWork, CycleLaw, qualified

LAW_ID = "cells.cycle.proton_coupled_atp_synthase_stoichiometric@1"
DECLARED_ID = qualified(LAW_ID)  # As definitions write it; a module-level name, for the manifest.
STOICHIOMETRY_RANGE = (1, 8)  # Integer protons translocated from P to N per ATP synthesized.
CYCLE = CycleForm(
    kinetics="monomial",
    roles=(("ADP", -3), ("Pi", -2), ("ATP", -4), ("H", 1)),
    rows=(("ADP", "N"), ("Pi", "N"), ("ATP", "N"), ("H", "N"), ("H", "P")),
    modes=(("synthesis", (-1, -1, 1, Affine("n_H", 1, -1), "-n_H")),),
    parameters=(
        Parameter(
            "n_H",
            "1",
            low=STOICHIOMETRY_RANGE[0],
            high=STOICHIOMETRY_RANGE[1],
            integer=True,
            positive=True,
        ),
        Parameter("K_ADP_mM", "mM", positive=True),
        Parameter("K_Pi_mM", "mM", positive=True),
        Parameter("K_ATP_mM", "mM", positive=True),
    ),
    monomial=MonomialForm(
        (
            MonomialRate(
                factors=(
                    # [ADP]_N / ([ADP]_N + K_ADP) = (1 + K_ADP / [ADP]_N)^-1.
                    MonomialFactor(
                        1.0, (MonomialTerm("K_ADP_mM", ((Reference("ADP", "N"), -1.0),)),)
                    ),
                    # [Pi]_N / ([Pi]_N + K_Pi) = (1 + K_Pi / [Pi]_N)^-1.
                    MonomialFactor(
                        1.0, (MonomialTerm("K_Pi_mM", ((Reference("Pi", "N"), -1.0),)),)
                    ),
                    # K_ATP / (K_ATP + [ATP]_N) = (1 + [ATP]_N / K_ATP)^-1.
                    MonomialFactor(
                        1.0,
                        (
                            MonomialTerm(
                                Scaled("K_ATP_mM", 1.0, -1), ((Reference("ATP", "N"), 1.0),)
                            ),
                        ),
                    ),
                    # Symmetric PMF translocation barrier: (1 + (([H]_N/[H]_P) e^psi)^(n_H/2))^-1.
                    MonomialFactor(
                        1.0,
                        (
                            MonomialTerm(
                                1.0,
                                (
                                    (Reference("H", "N"), Affine("n_H", 0.5, 0.0)),
                                    (Reference("H", "P"), Affine("n_H", -0.5, 0.0)),
                                ),
                                Affine("n_H", 0.5, 0.0),
                            ),
                        ),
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
    forms="base",  # Frame B: every move in base forms, every proton counted.
    stage_term="stage_term",
    material_term="material_term",
    cycle=CYCLE,
    host="cells.kind.transporter@1",
    provenance="cited",
    source=Citation(
        "general reversible n_H-proton-coupled F1F0 ATP synthase stoichiometry in Frame B with "
        "local detailed balance and saturable synthetic kinetics",
        "docs/STOICHIOMETRIC_BIOENERGETIC_CYCLES_DESIGN.md §2.1; local detailed balance as in "
        "Seifert (2012) §9.4.5",
        "no biochemical number is taken: n_H, K_ADP_mM, K_Pi_mM, K_ATP_mM and capacity are "
        "declared by the population, and all standard potentials come from species_registry",
        (
            "the saturable nucleotide, phosphate and symmetric PMF barrier prefactor is a synthetic "
            "detailed-balance form, not a measured single-enzyme kinetic scheme",
            "tight coupling of n_H protons per ATP; uncoupled proton slip is another law's mode",
            "reads free base-form concentrations directly, relying on cells.binding.rapid_binding@1 where "
            "speciation is declared",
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
