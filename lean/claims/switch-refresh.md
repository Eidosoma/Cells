<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Conditional switch redraw and signed heat

At fixed log weights a and b, the stable sigmoid of b−a draws state 1 with probability exp(b)/(exp(a)+exp(b)). The redraw balances these weights and a change from 0 to 1 books kBT(b−a). A log-gap error bounded by ε changes this probability by at most ε/4. A draw farther from the ideal threshold keeps its decision.

## Assumptions

- Hold bound sites, direction and any direction coupling fixed during a redraw. Include all three contributions in the two log weights.
- Use a uniform draw on [0,1). A repeat of the current state carries zero heat. Local balance here gives no joint stationary law for other input changes.
- At k bound sites write the exact log gap as a + kb + c. Up to K sites the error bound adds the base error, K times the slope error, the direction offset error and a bound on arithmetic error over the same range.
- Use exact reals in the proof. At offset 2⁵⁴ the nearest-value comparison assumes the next larger representable number is four units away. Neither this spacing nor the operation rounding errors are inferred from the engine.

## Lean proof

**Proved**

- [CellsProofs.Transport.SwitchRing.refresh_bias](../CellsProofs/Transport/SwitchRing.lean#L112)
- [CellsProofs.Transport.SwitchRing.refresh_balance](../CellsProofs/Transport/SwitchRing.lean#L118)
- [CellsProofs.Transport.SwitchRing.refresh_heat](../CellsProofs/Transport/SwitchRing.lean#L124)
- [CellsProofs.Transport.DirectionSwitch.refresh_lipschitz](../CellsProofs/Transport/DirectionSwitch.lean#L62)
- [CellsProofs.Transport.DirectionSwitch.move_offset](../CellsProofs/Transport/DirectionSwitch.lean#L97)
- [CellsProofs.Transport.DirectionSwitch.nearest_offset](../CellsProofs/Transport/DirectionSwitch.lean#L104)
- [CellsProofs.Transport.DirectionSwitch.lost_gap](../CellsProofs/Transport/DirectionSwitch.lean#L118)
- [CellsProofs.Transport.DirectionSwitch.small_gap_choices](../CellsProofs/Transport/DirectionSwitch.lean#L129)
- [CellsProofs.Transport.DirectionSwitch.uniform_gap_bound](../CellsProofs/Transport/DirectionSwitch.lean#L152)
- [CellsProofs.Transport.DirectionSwitch.draw_stable](../CellsProofs/Transport/DirectionSwitch.lean#L165)

Proof sources [Specializes the local IonChannels.stable_sigmoid for log weights](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/lean/CellsProofs/Transport/IonChannels.lean#L29) · [Imported Mathlib Real.log_exp for the odds](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L70) · [Local conditional probability specialized to Gibbs weights](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/lean/CellsProofs/Transport/SwitchRing.lean#L112) · [Imported Mathlib derivative of the real exponential](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/ExpDeriv.lean#L248) · [Imported Mathlib derivative of a reciprocal](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Inv.lean#L104) · [Specializes the Mathlib convex mean value bound to the logistic response](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/MeanValue.lean#L689) · [Imported Mathlib bound on log 2](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L242) · [Imported Mathlib Real.add_one_le_exp for strict draw thresholds](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Exponential.lean#L641)

## Numerical comparison

**Checked.** D575 matched all 20 interior precision decisions, up from 14 on D573. At 57 occupied and 32 bound sites, all 24 capacity and sign cases matched, including 12 refusals. The coupled direction fixture now uses complementary off-diagonals. Four redraws at an allowed small skew distinguish the direction bits.

**Engine**

[Host table checks](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L4807) · [Mixed cycle closure](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L5400) · [Reversible marks](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L6744) · [Imposed direction replay](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L6827) · [Conditional redraw](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L7075) · [State differences](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L7275) · [Direction cycle residuals](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L5548) · [Off-diagonal guard](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L5574) · [Four-state identities](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Transport/SwitchSquare.lean) · [Mark fixtures](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/checks/switch_ring.py) · [Direction identities and probability bounds](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Transport/DirectionSwitch.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/checks/switch_square.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/PROGRESS.md#d575-switch)

[Tested engine 289d7bbbd21f](https://github.com/Eidosoma/Cells/commit/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61) · [Evidence checkpoint f8fa3a403a52](https://github.com/Eidosoma/Cells/commit/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f)

**Engine**

[Switch verifier](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L4807) · [Thinning proposals](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L6671) · [Reversible marks](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L6744) · [Imposed direction replay](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L6827) · [Ring occupancy](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L6927) · [Conditional and site updates](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L7075) · [Direction cycle residuals](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L5548) · [Off-diagonal guard](https://github.com/Eidosoma/Cells/blob/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61/src/cells/execution/cuda_fused/hooks.py#L5574) · [Mark, redraw and site identities](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/CellsProofs/Transport/SwitchRing.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/checks/switch_ring.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f/lean/PROGRESS.md#d575-switch)

[Tested engine 289d7bbbd21f](https://github.com/Eidosoma/Cells/commit/289d7bbbd21fcfa6f688c1a7d971b9a23121cb61) · [Evidence checkpoint f8fa3a403a52](https://github.com/Eidosoma/Cells/commit/f8fa3a403a52d06b7e658966ce0eddd69fa41a4f)

**Engine**

[Host table checks](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/src/cells/execution/cuda_fused/hooks.py#L4758) · [Mixed cycle closure](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/src/cells/execution/cuda_fused/hooks.py#L5055) · [Reversible marks](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/src/cells/execution/cuda_fused/hooks.py#L6060) · [Imposed direction replay](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/src/cells/execution/cuda_fused/hooks.py#L6143) · [Conditional redraw](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/src/cells/execution/cuda_fused/hooks.py#L6391) · [State differences](https://github.com/Eidosoma/Cells/blob/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a/src/cells/execution/cuda_fused/hooks.py#L6591) · [Four-state identities](https://github.com/Eidosoma/Cells/blob/1dd794c768a9606e3c7792f5172233f66ce813cb/lean/CellsProofs/Transport/SwitchSquare.lean) · [Mark fixtures](https://github.com/Eidosoma/Cells/blob/1dd794c768a9606e3c7792f5172233f66ce813cb/lean/checks/switch_ring.py) · [Direction identities and probability bounds](https://github.com/Eidosoma/Cells/blob/1dd794c768a9606e3c7792f5172233f66ce813cb/lean/CellsProofs/Transport/DirectionSwitch.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/1dd794c768a9606e3c7792f5172233f66ce813cb/lean/checks/switch_square.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/1dd794c768a9606e3c7792f5172233f66ce813cb/lean/PROGRESS.md#d573-redraw)

[Tested engine 8664dff1a06f](https://github.com/Eidosoma/Cells/commit/8664dff1a06fc4bff16e85f06eae08b7c40a9b9a) · [Evidence checkpoint 1dd794c768a9](https://github.com/Eidosoma/Cells/commit/1dd794c768a9606e3c7792f5172233f66ce813cb)

**Engine**

[Switch verifier](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L4758) · [Thinning proposals](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L5987) · [Reversible marks](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L6060) · [Imposed direction replay](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L6143) · [Ring occupancy](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L6243) · [Conditional and site updates](https://github.com/Eidosoma/Cells/blob/9d6c5218c4832e9a337a624956c17bdf9bfe871a/src/cells/execution/cuda_fused/hooks.py#L6391) · [Mark, redraw and site identities](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/CellsProofs/Transport/SwitchRing.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/checks/switch_ring.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b/lean/PROGRESS.md#d567-switch)

[Tested engine 9d6c5218c483](https://github.com/Eidosoma/Cells/commit/9d6c5218c4832e9a337a624956c17bdf9bfe871a) · [Evidence checkpoint 6ed1c6299b0f](https://github.com/Eidosoma/Cells/commit/6ed1c6299b0f90c2da7f7a771cfc96967e63c75b)

**Engine**

[Switch specification and host checks](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L4678) · [Reversible marks](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L5849) · [Imposed direction replay](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L5909) · [Ring occupancy](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L5987) · [Conditional redraw](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L6135) · [Occupancy step](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/hooks.py#L6412) · [Corresponding device source, read only](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/src/cells/execution/cuda_fused/kernels/poisson_stream.cuh#L1074) · [Mark, redraw and site identities](https://github.com/Eidosoma/Cells/blob/9693e68fb05d36e4fd1a76568948b5e9fad9ad83/lean/CellsProofs/Transport/SwitchRing.lean) · [Reported motor signals and intervals](https://github.com/Eidosoma/Cells/blob/9693e68fb05d36e4fd1a76568948b5e9fad9ad83/lean/checks/data/motor_switch_swimming.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9693e68fb05d36e4fd1a76568948b5e9fad9ad83/lean/checks/switch_ring.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9693e68fb05d36e4fd1a76568948b5e9fad9ad83/lean/PROGRESS.md#d564-switch)

[Tested engine 9881b89442b5](https://github.com/Eidosoma/Cells/commit/9881b89442b57a2d3e61225b4411cabbe251ac23) · [Evidence checkpoint 9693e68fb05d](https://github.com/Eidosoma/Cells/commit/9693e68fb05d36e4fd1a76568948b5e9fad9ad83)

## Biological evidence

**Open.** Measure conformation probabilities and signed event energy at fixed bound count and direction.

**Unit** fraction and pJ per event

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
