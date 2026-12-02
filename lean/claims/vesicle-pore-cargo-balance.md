<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# An open pore carries solute with the liquid and down its concentration gradient

Net volume gain is transmembrane water inflow minus pore outflow. Lumen cargo lost by well-mixed convection and signed diffusion appears in the corresponding outward books. Pure convective loss cancels from the concentration slope because it removes liquid and solute together.

## Assumptions

- The vesicle is open with positive volume, radius and membrane thickness. Diffusivity is nonnegative. The lumen is well mixed and has no other production or consumption of the tracked solute over the interval.
- Convective pore flow is outward and carries the lumen concentration. Diffusive cargo flux is positive outward when the lumen is more concentrated. Closure and rupture have separate event bookings.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.VesicleMechanics.diffusion_down_gradient](../CellsProofs/Chemistry/VesicleMechanics.lean#L54)
- [CellsProofs.Chemistry.VesicleMechanics.inventory_rates](../CellsProofs/Chemistry/VesicleMechanics.lean#L60)
- [CellsProofs.Chemistry.VesicleMechanics.cargo_concentration_rate](../CellsProofs/Chemistry/VesicleMechanics.lean#L68)

Direct proof subject `cells.assembly_mechanics.pore_episode@1`

Proof sources [Mathlib positivity of π, imported for the pore conductance](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Trigonometric/Basic.lean#L151) · [Mathlib square sign, specialized to the concentration difference](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Ring/Unbundled/Basic.lean#L685)

Uses [Vesicle water flow dissipates the net osmotic and Laplace pressure drive](vesicle-water-dissipation.md)

## Numerical comparison

**Checked.** The compiled episode passed its independent solve for peak pore radius and resealing, and its separate convective and diffusive cargo totals for both lumen species.

**Engine** `cells.model.assembly_lineages@2`, `cells.assembly_mechanics.area_elasticity@1`, `cells.assembly_mechanics.permeating_lumen@1`, `cells.assembly_mechanics.pore_episode@1`

[Pore conductance and cargo flux](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/src/cells/models/assembly_lineages_v2/pore_episode.py#L159) · [Convective and diffusive cargo rates](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/src/cells/models/assembly_lineages_v2/rate_equations.py#L1102) · [Compiled episode and independent trajectory](https://github.com/Eidosoma/Cells/blob/2578756de181936b9d66f886feb79509523bef39/tests/unit/test_assembly_lineages_v2_pore_episode.py#L228) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9c54a0b133de337a2f71c2422050b770b8e46dbb/tests/unit/test_assembly_lineages_v2_pore_episode.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9c54a0b133de337a2f71c2422050b770b8e46dbb/lean/PROGRESS.md#fr39-vesicle-mechanics)

[Tested engine 2578756de181](https://github.com/Eidosoma/Cells/commit/2578756de181936b9d66f886feb79509523bef39) · [Evidence checkpoint 9c54a0b133de](https://github.com/Eidosoma/Cells/commit/9c54a0b133de337a2f71c2422050b770b8e46dbb)

## Biological evidence

**Not assessable.** Synchronized pore opening or radius, vesicle volume and calibrated total dissolved cargo during the same osmotic episode.

- [The open-pore cargo balance predicts the amount of dissolved cargo lost during a single osmotic episode.](../WET_LAB_EVIDENCE.md#pair-vesicle-pore-dissolved-cargo) · Comparison unresolved

Two independently obtained observations show dissolved dye leaving during a visible pore event. The reported readouts support timing. The matched quantitative osmotic trajectory remains open.

**Unit** s, m, m³ and molecules

### chabanon2017_osmotic_episode@1

A single giant vesicle under hypotonic stress contained a fluorescent glucose analogue. Fig. 4C–D and Movie S7 show the pore and dye plume. The normalized lumen signal in Fig. 4B is from Movie S5. [Chabanon et al. (2017), Fig. 4C–D and Movie S7](https://doi.org/10.1016/j.bpj.2017.03.018)

- **Evidence role** descriptive

At 12 frames/s, successive frames are about 83 ms apart. Absolute dissolved cargo and uncertainty on its loss are unavailable.

The vesicle appears closed at 5.50 s, open with a dye plume at 5.58 s, and closed at 5.67 s. The co-imaging supports the timing of solute escape. [Dataset manifest](../checks/data/vesicle_pore_cargo.json) · [Comparison verdict](../PROGRESS.md#fr39-vesicle-mechanics)

### kirchhofer2021_vesosome_episode@1

An independent nested-vesicle preparation had an unstable outer membrane under osmotically balanced conditions. Fig. 5.5a plots lumen calcein intensity and 5.5b shows the corresponding membrane images, printed page 87. [Kirchhofer (2021), doctoral thesis, Fig. 5.5](https://doi.org/10.25932/publishup-52842)

- **Evidence role** descriptive

One roughly 95 s trace. The source gives no per-point error or calibration to a total amount.

At 24.7 s a pore becomes visible. Fluorescence was already falling, fell faster during the opening and continued to fall after resealing. [Dataset manifest](../checks/data/vesicle_pore_cargo.json) · [Comparison verdict](../PROGRESS.md#fr39-vesicle-mechanics)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
