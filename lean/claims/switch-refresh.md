<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Conditional switch redraw and signed heat

At fixed log weights a and b, the stable sigmoid of b−a draws state 1 with probability exp(b)/(exp(a)+exp(b)). The redraw balances these weights and a change from 0 to 1 books kBT(b−a).

## Assumptions

- Hold bound sites, direction and any direction coupling fixed during a redraw. Include all three contributions in the two log weights.
- Use a uniform draw on [0,1). A repeat of the current state carries zero heat. Local balance here gives no joint stationary law for other input changes.

## Lean proof

**Proved**

- [CellsProofs.Transport.SwitchRing.refresh_bias](../CellsProofs/Transport/SwitchRing.lean#L112)
- [CellsProofs.Transport.SwitchRing.refresh_balance](../CellsProofs/Transport/SwitchRing.lean#L118)
- [CellsProofs.Transport.SwitchRing.refresh_heat](../CellsProofs/Transport/SwitchRing.lean#L124)

Proof sources [Specializes the local IonChannels.stable_sigmoid for log weights](https://github.com/Eidosoma/Cells/blob/9881b89442b57a2d3e61225b4411cabbe251ac23/lean/CellsProofs/Transport/IonChannels.lean#L29) · [Imported Mathlib Real.log_exp for the odds](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L70)

## Numerical comparison

**Checked.** 112 CPU redraws passed on both sides of the probability threshold at seven bound counts, both direction bits and initial states, with and without coupling. The draws differed from the reference threshold by 10⁻¹².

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
