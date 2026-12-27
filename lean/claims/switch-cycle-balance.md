<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Heat around the four-state motor switch

At fixed occupancy, a joint potential exists for all four edges exactly when their signed cycle heat is zero. For a direction table with reversible diagonal marks this requires L₁₀ + L₀₁ = 0. For a conformational table with uncoupled redraws it requires equal directional rate ratios. A common error in the two forward redraw gaps cancels around a cycle.

## Assumptions

- The two bits specify conformation and direction. Occupancy and bound count stay fixed around the loop. All four direction rates are strictly positive.
- Each direction gap equals its log rate ratio. The redraw uses a shared two-state logistic law. If the discrepancy in each row is bounded by ε, the two mark edges together introduce at most 2ε of cycle error in exact arithmetic.
- Heat is measured in units of kBT. External driving, hidden transitions and time-dependent loads require additional accounting.
- For direction tables write L in row order (a,b,c,d). Marks book −a and −d in units of kBT. With coupled redraws, the exact booked cycle is (c+b) − 2(a+d). If both this heat and c+b have magnitude at most ε, the exact redraw probabilities differ by at most ε/4.

## Lean proof

**Proved**

- [CellsProofs.Transport.SwitchSquare.redraw](../CellsProofs/Transport/SwitchSquare.lean#L17)
- [CellsProofs.Transport.SwitchSquare.mark](../CellsProofs/Transport/SwitchSquare.lean#L23)
- [CellsProofs.Transport.SwitchSquare.centered](../CellsProofs/Transport/SwitchSquare.lean#L32)
- [CellsProofs.Transport.SwitchSquare.shift_invariant](../CellsProofs/Transport/SwitchSquare.lean#L38)
- [CellsProofs.Transport.SwitchSquare.potential_iff](../CellsProofs/Transport/SwitchSquare.lean#L44)
- [CellsProofs.Transport.SwitchSquare.coupled_cycle](../CellsProofs/Transport/SwitchSquare.lean#L60)
- [CellsProofs.Transport.SwitchSquare.uncoupled_cycle](../CellsProofs/Transport/SwitchSquare.lean#L65)
- [CellsProofs.Transport.SwitchSquare.uncoupled_iff](../CellsProofs/Transport/SwitchSquare.lean#L72)
- [CellsProofs.Transport.SwitchSquare.odds_interaction](../CellsProofs/Transport/SwitchSquare.lean#L80)
- [CellsProofs.Transport.SwitchSquare.kinetic_error](../CellsProofs/Transport/SwitchSquare.lean#L89)
- [CellsProofs.Transport.DirectionSwitch.heat_identity](../CellsProofs/Transport/DirectionSwitch.lean#L25)
- [CellsProofs.Transport.DirectionSwitch.potential_iff](../CellsProofs/Transport/DirectionSwitch.lean#L32)
- [CellsProofs.Transport.DirectionSwitch.same_draw](../CellsProofs/Transport/DirectionSwitch.lean#L41)
- [CellsProofs.Transport.DirectionSwitch.kinetic_identity](../CellsProofs/Transport/DirectionSwitch.lean#L47)
- [CellsProofs.Transport.DirectionSwitch.gap_bound](../CellsProofs/Transport/DirectionSwitch.lean#L55)
- [CellsProofs.Transport.DirectionSwitch.probability_bound](../CellsProofs/Transport/DirectionSwitch.lean#L85)
- [CellsProofs.Transport.DirectionSwitch.shared_error](../CellsProofs/Transport/DirectionSwitch.lean#L92)

Proof sources [Imported Mathlib Real.exp_log for positive odds](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L54) · [Imported Mathlib Real.exp_sub for the joint cross ratio](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Exponential.lean#L231) · [Local four-state cycle with a conditional redraw](https://github.com/Eidosoma/Cells/blob/6ebfde09d1e5cde925f4a9f893aa207958bc256a/lean/CellsProofs/Transport/SwitchSquare.lean#L55) · [Specializes the local SwitchSquare.potential_iff to direction tables](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/lean/CellsProofs/Transport/SwitchSquare.lean#L44) · [Local direction heat and kinetic cycle, proved over the reals](https://github.com/Eidosoma/Cells/blob/1dd794c768a9606e3c7792f5172233f66ce813cb/lean/CellsProofs/Transport/DirectionSwitch.lean#L21)

Uses [Motor switch bias and heat at fixed occupancy](switch-mark-balance.md) · [Conditional switch redraw and signed heat](switch-refresh.md) · [Reversible rate checks across the binary64 range](switch-rate-logarithm.md)

## Numerical comparison

**Checked.** D575 closed 112 ordinary and 112 direction-mode cycles on CPU. The verifier accepted both signs at the 10⁻¹⁰ cutoff and one binary64 step inside, then rejected both signs one step outside. It rejected the old coupled fixture and an independent table with a full-loop error despite two small pair sums. The 20 precision checks all matched.

**Engine**

[Host table checks](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L4807) · [Mixed cycle closure](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L5400) · [Reversible marks](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L6744) · [Imposed direction replay](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L6827) · [Conditional redraw](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L7075) · [State differences](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L7275) · [Direction cycle residuals](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L5548) · [Off-diagonal guard](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L5574) · [Four-state identities](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Transport/SwitchSquare.lean) · [Mark fixtures](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/checks/switch_ring.py) · [Direction identities and probability bounds](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Transport/DirectionSwitch.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/checks/switch_square.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/PROGRESS.md#d575-switch)

[Tested engine 289d7bbbd21f](https://github.com/Eidosoma/Cells/commit/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61) · [Evidence checkpoint f8fa3a403a52](https://github.com/Eidosoma/Cells/commit/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f)

**Engine**

[Host table checks](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/src/cells/execution/cuda_fused/hooks.py#L4758) · [Mixed cycle closure](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/src/cells/execution/cuda_fused/hooks.py#L5055) · [Reversible marks](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/src/cells/execution/cuda_fused/hooks.py#L6060) · [Imposed direction replay](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/src/cells/execution/cuda_fused/hooks.py#L6143) · [Conditional redraw](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/src/cells/execution/cuda_fused/hooks.py#L6391) · [State differences](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/src/cells/execution/cuda_fused/hooks.py#L6591) · [Four-state identities](https://github.com/Eidosoma/Cells/blob/1dd794c768a9606e3c7792f5172233f66ce813cb/lean/CellsProofs/Transport/SwitchSquare.lean) · [Mark fixtures](https://github.com/Eidosoma/Cells/blob/1dd794c768a9606e3c7792f5172233f66ce813cb/lean/checks/switch_ring.py) · [Direction identities and probability bounds](https://github.com/Eidosoma/Cells/blob/1dd794c768a9606e3c7792f5172233f66ce813cb/lean/CellsProofs/Transport/DirectionSwitch.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/1dd794c768a9606e3c7792f5172233f66ce813cb/lean/checks/switch_square.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/1dd794c768a9606e3c7792f5172233f66ce813cb/lean/PROGRESS.md#d573-redraw)

[Tested engine 8664dff1a06f](https://github.com/Eidosoma/Cells/commit/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a) · [Evidence checkpoint 1dd794c768a9](https://github.com/Eidosoma/Cells/commit/1dd794c768a9606e3c7792f5172233f66ce813cb)

**Engine**

[Host table checks](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L4758) · [Mixed cycle closure](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L5055) · [Reversible marks](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L6060) · [Imposed direction replay](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L6143) · [Conditional redraw](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L6391) · [State differences](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L6591) · [Four-state identities](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/CellsProofs/Transport/SwitchSquare.lean) · [Mark fixtures](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/checks/switch_ring.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/checks/switch_square.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/PROGRESS.md#d567-switch)

[Tested engine 9d6c5218c483](https://github.com/Eidosoma/Cells/commit/9d6c5218c4832e9a337a624956c17bdf9bfe871a) · [Evidence checkpoint 6ed1c6299b0f](https://github.com/Eidosoma/Cells/commit/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b)

## Biological evidence

**Open.** Simultaneous direction and independent ring conformation over repeated switches in one motor, with fixed occupancy and resolved counts and dwell times on each edge.

- [The torque-bearing part of FliG has different orientations in clockwise and counterclockwise motor structures.](../WET_LAB_EVIDENCE.md#pair-switch-ring-orientation) · Supported by both studies
- [One motor has a separately detectable switch-ring conformation during each change of direction.](../WET_LAB_EVIDENCE.md#pair-switch-ring-joint-trace) · Comparison unresolved

Two independent structures show a direction-associated change of FliG orientation. The live measurements lack either a joint trajectory or an independent conformation readout. Four-state cycle closure remains open.

**Unit** state, s and transitions per second

### johnson2024_switch_endpoints@1

The C-terminal domain of FliG turns by about half a turn in the clockwise (CW) structure compared with the counterclockwise (CCW) structure. Figs. 1 and 2e. PDB 8UMD and 8UMX. [Johnson et al. (2024)](https://doi.org/10.1038/s41564-024-01630-z)

- **Evidence role** descriptive

The CCW and CW subunit maps have resolutions of 3.6 and 4.0 Å, respectively. The paper gives no interval for the angle.

Direction is assigned from different preparations. The overlay compares structures and supplies no within-motor transition rates. [Dataset manifest](../checks/data/switch_conformations.json) · [Comparison verdict](../PROGRESS.md#d565-switch-endpoints)

### tan2024_switch_endpoints@1

The distal torque-bearing part of FliG changes orientation by roughly half a turn in the two direction assignments. Figs. 5g–h and 6a. PDB 8XP0 and 8XP1. [Tan et al. (2024)](https://doi.org/10.1038/s41422-024-01017-z)

- **Evidence role** descriptive

The protomer maps have resolutions of 4.0 and 4.4 Å. The overlay gives no angle confidence interval.

The deposited CW structure is 8XP1. Ligand binding distinguishes the preparations. No motor trajectory links them. [Dataset manifest](../checks/data/switch_conformations.json) · [Comparison verdict](../PROGRESS.md#d565-switch-endpoints)

### hosu2018_flin_anisotropy@1

Mean fluorescence anisotropy of tagged FliN was 0.205 in the CW group and 0.234 in the CCW group. The FliM readout showed no resolved difference in anisotropy. Fig. 3 and Table 1, 50 µs exposure. [Hosu and Berg (2018)](https://doi.org/10.1016/j.bpj.2017.12.001)

- **Evidence role** descriptive

At 50 µs the CW and CCW groups have SE 0.005 and 0.006 with n = 94 and 93, respectively.

The difference is sensitive to fluorophore spacing and orientation. Separate motor groups cannot establish the ordering of individual switch events. [Dataset manifest](../checks/data/switch_conformations.json) · [Comparison verdict](../PROGRESS.md#d565-switch-endpoints)

### tao2023_flim_frame_ratio@1

The bleach-corrected ratio of total FliM brightness in adjacent CCW and CW frames peaked near one. Supplementary Fig. S3, adjacent frames. [Tao et al. (2023)](https://doi.org/10.1128/mbio.00189-23)

- **Evidence role** descriptive

The caption reports 1.02 ± 0.06 from a Gaussian fit. It supplies no independent interval for a conformational transition rate.

The brightness control pairs direction with total tag signal. It does not identify FliN anisotropy or an independent conformational state. [Dataset manifest](../checks/data/switch_conformations.json) · [Comparison verdict](../PROGRESS.md#d565-switch-endpoints)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
