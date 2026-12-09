"""cells.cycle.proton_coupled_multi_atp_synthase@1: general reversible multi-ATP
proton-coupled rotary membrane ATP synthase in Frame B with explicit stoichiometric water and
parameterized Horiuti-Boreskov affinity-share kinetics (FR-86; docs/MULTI_ATP_SYNTHASE_DESIGN.md).

Per forward full-turn cycle extent, n_ATP ATP molecules are synthesized at the N end while n_H
protons enter from P, (n_H - n_ATP) protons are released at N, and n_ATP neutral water
equivalents are exported at P:

    n_ATP ADP3-(N) + n_ATP HPO4 2-(N) + n_H H+(P)
        <-> n_ATP ATP4-(N) + (n_H - n_ATP) H+(N) + n_ATP H2O(P),    q = -n_H

where n_H in [1, 24], n_ATP in [1, 6], and affinity_share m in [1, MAX_SHARE] are positive
integer population parameters, expressed via Linear((("n_H", 1), ("n_ATP", -1))) on H@N. This
single general law represents arbitrary irreducible integer-ratio rotary c-ring and catalytic
stoichiometries (for example 8:3, 10:3, 11:3, 14:3, 3:3, or 4:1) with exact charge conservation
and explicit atom accounting.

All standard chemical potentials come exclusively from the species registry at the model's
declared standard_concentration_mM (c_0):

    x = dG / RT = g0 + n_ATP ln(([ATP]_N [Water]_P) / ([ADP]_N [Pi]_N))
                  + (n_H - n_ATP) ln[H]_N - n_H ln[H]_P + n_H psi,

with psi = F (phi_N - phi_P) / RT and g0 = sum_s Delta_s (mu_s^0(c_0)/RT - ln c_0). With
standard state c^0 = 1 mM, its reversible substrate-saturable Horiuti-Boreskov affinity-share
prefactor is

    S_0 = (1 + K_ADP / [ADP]_N)^-1 (1 + K_Pi / [Pi]_N)^-1,
    S = S_0 / sum_{i=0}^{m-1} exp(i x / m),

yielding J+ = k a S, J- = J+ exp(x), J = J+ - J- = k a S_0 (1 - exp(x / m)), exact local
detailed balance J+/J- = exp(-x), exact zero flux at x = 0, and non-negative dissipation
-RT J x >= 0 across every (n_H, n_ATP, m), every positive concentration, and every voltage.

Not claimed: any specific enzyme's measured kinetic constants, uncoupled proton slip, explicit
rotor shaft inertia, or Mg2+ speciation beyond a declared cells.binding.rapid_binding@1 closure.
"""

from cells.laws.cycles.forms import (
    MAX_SHARE,
    CycleForm,
    Linear,
    MonomialFactor,
    MonomialForm,
    MonomialRate,
    MonomialTerm,
    Parameter,
    Reference,
)
from cells.modules import Citation, CitedWork, CycleLaw, qualified

LAW_ID = "cells.cycle.proton_coupled_multi_atp_synthase@1"
DECLARED_ID = qualified(LAW_ID)  # As definitions write it; a module-level name, for the manifest.
H_RANGE = (1, 24)  # Integer protons translocated from P to N per full cycle extent.
ATP_RANGE = (1, 6)  # Integer ATP synthesized (and Water exported at P) per full cycle extent.
SHARE_RANGE = (1, MAX_SHARE)  # Integer Horiuti-Boreskov stoichiometric number m.
CYCLE = CycleForm(
    kinetics="monomial",
    roles=(("ADP", -3), ("Pi", -2), ("ATP", -4), ("H", 1), ("Water", 0)),
    rows=(("ADP", "N"), ("Pi", "N"), ("ATP", "N"), ("H", "N"), ("H", "P"), ("Water", "P")),
    modes=(
        (
            "synthesis",
            ("-n_ATP", "-n_ATP", "n_ATP", Linear((("n_H", 1), ("n_ATP", -1))), "-n_H", "n_ATP"),
        ),
    ),
    parameters=(
        Parameter(
            "n_H",
            "1",
            low=H_RANGE[0],
            high=H_RANGE[1],
            integer=True,
            positive=True,
        ),
        Parameter(
            "n_ATP",
            "1",
            low=ATP_RANGE[0],
            high=ATP_RANGE[1],
            integer=True,
            positive=True,
        ),
        Parameter(
            "affinity_share",
            "1",
            low=SHARE_RANGE[0],
            high=SHARE_RANGE[1],
            integer=True,
            positive=True,
        ),
        Parameter("K_ADP_mM", "mM", positive=True),
        Parameter("K_Pi_mM", "mM", positive=True),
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
                ),
                share="affinity_share",
            ),
        ),
        standard_state_mM=1.0,
    ),
)
LAW = CycleLaw(
    DECLARED_ID,
    reads=("cells.binding.rapid_binding@1",),
    forms="base",  # Frame B: every move in base forms, every proton and water counted.
    stage_term="stage_term",
    material_term="material_term",
    cycle=CYCLE,
    host="cells.kind.transporter@1",
    provenance="cited",
    source=Citation(
        "general reversible multi-ATP proton-coupled rotary synthase stoichiometry in Frame B with "
        "explicit water, local detailed balance, and Horiuti-Boreskov affinity-share kinetics",
        "docs/MULTI_ATP_SYNTHASE_DESIGN.md §3; stoichiometric number in Horiuti (1957) pp. "
        "339-342 and Boreskov (1945); local detailed balance as in Seifert (2012) §9.4.5",
        "no biochemical number is taken: n_H, n_ATP, affinity_share, K_ADP_mM, K_Pi_mM and "
        "capacity are declared by the population, and all standard potentials come from "
        "species_registry",
        (
            "the ADP and Pi Michaelis saturation prefactor with integer Horiuti-Boreskov "
            "stoichiometric number m is a general detailed-balance kinetic form, not a measured "
            "elementary sub-step scheme of a specific enzyme",
            "tight integer coupling of n_H protons per n_ATP ATP; uncoupled proton slip is "
            "another law's mode",
            "reads free base-form concentrations directly, relying on cells.binding.rapid_binding@1 "
            "where speciation is declared",
        ),
        (
            CitedWork(
                ("Horiuti J",),
                1957,
                "A theorem on the relation between rate constants and equilibrium constant",
                doi="10.1016/S0360-0564(08)60183-2",
            ),
            CitedWork(
                ("Seifert U",),
                2012,
                "Stochastic thermodynamics, fluctuation theorems and molecular machines",
                doi="10.1088/0034-4885/75/12/126001",
            ),
        ),
    ),
    test="tests/unit/test_cycle_kind.py"
    "::test_multi_atp_synthase_thermodynamics_invariance_and_plants",
)
