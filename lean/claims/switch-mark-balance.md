<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Motor switch bias and heat at fixed occupancy

At positive rates f into state 1 and r out, balance fixes its probability at f/(f+r). Bias rises exactly when f/r rises. Entry heat is kBT ln(f/r). A return at different inputs cancels it exactly when the rate ratio is unchanged.

## Assumptions

- Use a two-state mark process with a fixed ring input for each rate pair and positive thermal energy. Compare state 1 to clockwise rotation by convention.
- A proposal ceiling b is positive and bounds the eligible rate. Uniform marks accept strictly below rate/b. A forced tape checks event bookkeeping only.
- Recovering the rates from reversal frequency and bias in the same trace reproduces that bias algebraically. A change in occupancy may involve work outside the two marks.

## Lean proof

**Proved**

- [CellsProofs.Transport.SwitchRing.thinned_rate](../CellsProofs/Transport/SwitchRing.lean#L17)
- [CellsProofs.Transport.SwitchRing.balance_iff](../CellsProofs/Transport/SwitchRing.lean#L48)
- [CellsProofs.Transport.SwitchRing.bias_increases](../CellsProofs/Transport/SwitchRing.lean#L53)
- [CellsProofs.Transport.SwitchRing.reconstructed_bias](../CellsProofs/Transport/SwitchRing.lean#L60)
- [CellsProofs.Transport.SwitchRing.heat_odds](../CellsProofs/Transport/SwitchRing.lean#L87)
- [CellsProofs.Transport.SwitchRing.cycle_iff](../CellsProofs/Transport/SwitchRing.lean#L99)

Proof sources [Imported Mathlib Real.log_div for positive rates](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L129)

## Numerical comparison

**Checked.** All 96 CPU mark and tape cases passed. Across 48 midpoint proposals, rates (1,4), (2,2) and (4,1) per second gave biases 0.2, 0.5 and 0.8. Three fixed-input round trips cancelled. Entering at (1,4) and exiting at (4,1) gave −ln(16) kBT.

**Engine**

[Switch verifier](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L4807) · [Thinning proposals](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L6671) · [Reversible marks](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L6744) · [Imposed direction replay](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L6827) · [Ring occupancy](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L6927) · [Conditional and site updates](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L7075) · [Direction cycle residuals](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L5548) · [Off-diagonal guard](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L5574) · [Mark, redraw and site identities](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Transport/SwitchRing.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/checks/switch_ring.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/PROGRESS.md#d575-switch)

[Tested engine 289d7bbbd21f](https://github.com/Eidosoma/Cells/commit/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61) · [Evidence checkpoint f8fa3a403a52](https://github.com/Eidosoma/Cells/commit/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f)

**Engine**

[Switch verifier](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L4758) · [Thinning proposals](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L5987) · [Reversible marks](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L6060) · [Imposed direction replay](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L6143) · [Ring occupancy](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L6243) · [Conditional and site updates](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L6391) · [Mark, redraw and site identities](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/CellsProofs/Transport/SwitchRing.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/checks/switch_ring.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/PROGRESS.md#d567-switch)

[Tested engine 9d6c5218c483](https://github.com/Eidosoma/Cells/commit/9d6c5218c4832e9a337a624956c17bdf9bfe871a) · [Evidence checkpoint 6ed1c6299b0f](https://github.com/Eidosoma/Cells/commit/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b)

**Engine**

[Switch specification and host checks](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L4678) · [Reversible marks](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L5849) · [Imposed direction replay](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L5909) · [Ring occupancy](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L5987) · [Conditional redraw](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L6135) · [Occupancy step](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L6412) · [Corresponding device source, read only](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/kernels/poisson_stream.cuh#L1074) · [Mark, redraw and site identities](https://github.com/Eidosoma/Cells/blob/9693e68fb05d36e4fd1a76568948b5e9fad9ad83/lean/CellsProofs/Transport/SwitchRing.lean) · [Reported motor signals and intervals](https://github.com/Eidosoma/Cells/blob/9693e68fb05d36e4fd1a76568948b5e9fad9ad83/lean/checks/data/motor_switch_swimming.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9693e68fb05d36e4fd1a76568948b5e9fad9ad83/lean/checks/switch_ring.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9693e68fb05d36e4fd1a76568948b5e9fad9ad83/lean/PROGRESS.md#d564-switch)

[Tested engine 9881b89442b5](https://github.com/Eidosoma/Cells/commit/9881b89442b57a2d3e61225b4411cabbe251ac23) · [Evidence checkpoint 9693e68fb05d](https://github.com/Eidosoma/Cells/commit/9693e68fb05d36e4fd1a76568948b5e9fad9ad83)

## Biological evidence

**Open.** Measure clockwise bias against a separate active signal assay at controlled load, with simultaneous ring occupancy and heat for a quantitative test.

- [A stronger active CheY signal increases the fraction of time the motor turns clockwise.](../WET_LAB_EVIDENCE.md#pair-motor-signal-bias) · Supported by both studies

Two studies support a rising clockwise fraction. Their signal scales cannot supply a shared molecular sensitivity.

**Unit** clockwise fraction, µM and pJ per switch

### scharf1998_motor_bias@1

Clockwise bias rises with active CheY variant expression. The midpoint is near 14 µM total variant, estimated for each culture by immunoblot and volume conversion. Figs. 2 and 3A–C. [Scharf et al. (1998)](https://doi.org/10.1073/pnas.95.1.201)

- **Evidence role** descriptive

At least 30 tethered cells per induction level for circle means and SE. Concentration uncertainties describe spread across blot means.

The circles in Fig. 3C infer rates from the same bias and reversal counts. The crosses reuse eligible traces for dwell fits. Total variant differs from free or motor-bound CheY-P. [Dataset manifest](../checks/data/motor_switch_swimming.json) · [Comparison verdict](../PROGRESS.md#d564-motor-data)

### yamakoshi2026_before_serine@1

Clockwise bias rose with CheY-P estimated from a four-state FRET model. The fitted midpoint was 2.6 µM and the Hill coefficient was 9.8. Figs. 6D and 7A–B, before serine. [Yamakoshi et al. (2026)](https://doi.org/10.1126/sciadv.aea7305)

- **Evidence role** descriptive

56 cells, 6 s averages. Fit SE was 0.097 µM on the midpoint and 2.4 on the Hill coefficient.

An optical channel provided the input. Sustained counterclockwise rotation after serine helped justify the low-FRET zero anchor. The assay leaves ring occupancy and subsecond hazards unresolved. [Dataset manifest](../checks/data/motor_switch_swimming.json) · [Comparison verdict](../PROGRESS.md#d564-motor-data)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
