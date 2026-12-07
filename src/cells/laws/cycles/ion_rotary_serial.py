"""cells.cycle.ion_rotary_serial@1: two-step serial reversible loaded ion-coupled rotary motor (FR-78).

docs/COUPLED_ROTARY_LOAD_DESIGN.md §3. Per forward cycle one ion of the population's bound
species moves from its P end to its N end, and the rotor the population turns (the cycle kind's
rotor axis) advances by one step, Θ = 2π / c, with c the steps per turn:

    ion(P) -> ion(N),   one step of the rotor.

**Its rates** (fmol cycles/s), with k the attempt capacity, a the availability, c_N and c_P the
free ion concentrations at ends N and P, d = -x = ln(c_P / c_N) + q ψ the electrochemical drive
in k_BT (ψ = F(φ_N − φ_P)/RT, q = -valence), w the load's work per forward step in k_BT,
E the intermediate-state free energy (intermediate_energy_kT), and K_I the N-side non-competitive
inhibitory dissociation constant (inhibition_k_mM):

    k_eff = k a / (1 + c_N / K_I),
    u = exp((d - E) / 2),   r = exp(w - E),   D = u + 1/u + 1 + r,
    J+ = k_eff u / D,   J- = J+ exp(x + w),   J = J+ - J-.

Strict local detailed balance J+/J- = exp(-(x + w)) holds identically for every (d, w, E, K_I).
Effective load share lambda_eff = r / D in (0, 1) and effective drive share
zeta_eff = 0.5 - (u - 1/u) / (2 D) in (0, 1) vary continuously with drive and load, giving exact
derivatives for both scalar and coupled viscous-load solves.

It declares base forms and reads `cells.binding.rapid_binding@1`, so a proton-coupled motor may
move a buffered proton row under `cells.kind.rapid_proton_buffer@1` or `cells.binding.rapid_binding@1`
and compose with passive leaks, passive shared-inventory reactions (FR-71), non-negative trapezoid
heat (FR-72), one-way cycle records (FR-50), and coupled SPD viscous resistance matrices (FR-78).

**Not claimed:** any organism's step count, attempt rate, intermediate energy, or inhibition
constant; all parameters are declared by each population.
"""

from cells.laws.cycles.forms import (
    CycleForm,
    Parameter,
    Rotation,
    SerialLoadedForm,
)
from cells.modules import Citation, CitedWork, CycleLaw, qualified

LAW_ID = "cells.cycle.ion_rotary_serial@1"
DECLARED_ID = qualified(LAW_ID)
CYCLE = CycleForm(
    kinetics="serial_loaded",
    roles=(("ion", None),),
    rows=(("ion", "P"), ("ion", "N")),
    modes=(("step", (-1, 1)),),
    parameters=(
        Parameter("steps_per_turn", "1", low=1, integer=True, positive=True),
        Parameter("intermediate_energy_kT", "1"),
        Parameter("inhibition_k_mM", "mM", positive=True),
    ),
    rotation=Rotation(
        steps=(1,),
        steps_per_turn="steps_per_turn",
        load_share=(None,),
        voltage_share=(None,),
    ),
    serial_loaded=SerialLoadedForm(
        intermediate_energy_kT="intermediate_energy_kT",
        drive_split=0.5,
        inhibition_role=("ion", "N"),
        inhibition_k_mM="inhibition_k_mM",
        standard_state_mM=1.0,
    ),
)
LAW = CycleLaw(
    DECLARED_ID,
    stage_term="stage_term",
    material_term="material_term",
    cycle=CYCLE,
    reads=("cells.binding.rapid_binding@1",),
    forms="base",
    host="cells.kind.transporter@1",
    provenance="cited",
    source=Citation(
        "local detailed balance for a two-step serial reversible molecular motor under mechanical "
        "load, combining an ion-transit transition with a load-bearing mechanical step through an "
        "intermediate state of free energy E and non-competitive N-side inhibitory binding",
        "§9.4.2 (eqs. 234, 235) and §9.4.5 (eq. 244), read in arXiv 1205.4176v1",
        "no number is taken: every parameter (steps_per_turn, intermediate_energy_kT, "
        "inhibition_k_mM, capacity) is declared by the population",
        (
            "the rates are a population's mean one-way fluxes, not single-motor stochastic jumps",
            "tight coupling of one ion per mechanical step; slip is another law's mode",
            "mechanical work per forward step is supplied by the rotor axis (scalar or coupled SPD "
            "viscous resistance matrix and scheduled external torque)",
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
    "::test_coupled_rotors_and_serial_loaded_motor_match_reference_and_close_ledgers",
)
