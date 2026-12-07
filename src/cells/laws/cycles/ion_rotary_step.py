"""cells.cycle.ion_rotary_step@1: one ion's transfer coupled to one step of a rotor (FR-62).

docs/ROTARY_LOAD_DESIGN.md §3.2, §13 and §14. Per forward cycle one ion of the population's bound
species moves from its P end to its N end, and the rotor the population turns (the cycle kind's
rotor axis) advances by one step, Θ = 2π / c, with c the steps per turn:

    ion(P) -> ion(N),   one step of the rotor.

**Its rates** (fmol cycles/s), with k the capacity, a the availability, c° = 1 mM, ψ = F(φ_N −
φ_P)/RT, q the charge the cycle moves from N to P (minus the ion's valence), w the load's work per
forward cycle in k_BT (the rotor axis's, from its drag and external torque), λ the load share and ζ
the voltage share:

    J+ = k a (c_P / c°) e^(ζ q ψ) e^(−λ w),   J− = J+ e^X,   J = J+ − J−,
    X = x + w,   x = ln(c_N / c_P) − q ψ.

So J+/J− = e^(−X) for every λ and ζ: local detailed balance with the load's work, the cited source's
eq. (244). λ and ζ are kinetics, which detailed balance does not fix, so a population declares both,
with no default.

**What the rotor axis computes.** The kind owns x (from the species registry; the ion's standard
part cancels), the load and the loop: with drag, the rotor's speed and the cycle's rate are one
equation, solved at every stage (laws/mechanics/overdamped_rotor.py). A population of this law turns
exactly one rotor, and the kind refuses one that turns none.

**Its step terms** are the kind's: its charge slope (stage_term) and its material rate
(material_term), the sum over its two rows on each of them, at the loaded and solved evaluation,
each slope of the turning mode divided by the loop's f′ ≥ 1. It declares base forms and reads
`cells.binding.rapid_binding@1`, so a proton-coupled rotor may move a buffered proton row under
either `cells.kind.rapid_proton_buffer@1` or `cells.binding.rapid_binding@1` while its material
term reads the closure's free-concentration sensitivity.

**Not claimed:** any machine's step size, rates, load share, voltage share or stoichiometry; slip,
which is another law's mode with zero steps; a non-integer ion-to-step ratio; thermal motion of the
rotor; a torque that depends on the angle.
"""

from cells.laws.cycles.forms import (
    CycleForm,
    MonomialForm,
    MonomialRate,
    Parameter,
    Reference,
    Rotation,
)
from cells.modules import Citation, CitedWork, CycleLaw, qualified

LAW_ID = "cells.cycle.ion_rotary_step@1"
DECLARED_ID = qualified(LAW_ID)  # As definitions write it; a module-level name, for the manifest.
CYCLE = CycleForm(
    kinetics="monomial",
    roles=(("ion", None),),
    rows=(("ion", "P"), ("ion", "N")),
    modes=(("step", (-1, 1)),),
    parameters=(
        Parameter("steps_per_turn", "1", low=1, integer=True, positive=True),
        Parameter("load_share", "1", low=0.0, high=1.0),
        Parameter("voltage_share", "1", low=0.0, high=1.0),
    ),
    monomial=MonomialForm(
        (MonomialRate(orders=((Reference("ion", "P"), 1.0),)),),
        standard_state_mM=1.0,
    ),
    rotation=Rotation(
        steps=(1,),
        steps_per_turn="steps_per_turn",
        load_share=("load_share",),
        voltage_share=("voltage_share",),
    ),
)
LAW = CycleLaw(
    DECLARED_ID,
    stage_term="stage_term",  # The kind's: its charge slope at both ends.
    material_term="material_term",  # The kind's: its rate over the rows it moves.
    cycle=CYCLE,
    reads=("cells.binding.rapid_binding@1",),
    forms="base",
    host="cells.kind.transporter@1",
    provenance="cited",
    source=Citation(
        "local detailed balance for a molecular motor's transition under a load: the ratio of its "
        "forward and backward rates is the exponential of minus its free energy change less the "
        "mechanical work done on it, and the ratio alone is fixed, leaving one kinetic parameter "
        "per transition",
        "§9.4.2 (eqs. 234, 235: the mechanical work f d and the first law of a motor's step) and "
        "§9.4.5 (eq. 244, and the remark after eq. 242 on the free parameter), read in arXiv "
        "1205.4176v1",
        "no number is taken: the law's only constants are the population's declared values",
        (
            "the rates are a population's mean one-way fluxes, not a single motor's stochastic "
            "transitions",
            "one ion per step and tight coupling, as FR-62 asks; slip is another law's mode",
            "the mechanical work is the rotary step's, Θ (γω − τ_x), from the rotor's drag and "
            "external torque, in place of the review's f d",
            "the free kinetic parameter is split into the load share λ and the voltage share ζ, "
            "each declared by a population",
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
    "::test_the_rotary_step_holds_detailed_balance_under_its_load_and_each_plant_misses_it",
)
