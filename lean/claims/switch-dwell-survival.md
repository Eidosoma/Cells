<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Waiting time for a single fixed motor exit

Independent uniform acceptance at a fixed rate r on a Poisson clock gives survival exp(−rt). Successive equal-width bins of the uncensored dwell distribution cannot increase in probability.

## Assumptions

- For nonnegative time, let the only available exit have a constant rate between zero and the positive Poisson proposal rate. Each mark is independent of all preceding draws and proposal times.
- Keep the input fixed throughout the dwell. A redraw stream, changed ligand occupancy, missed switches or a second motor state can change the observed distribution.

## Lean proof

**Proved**

- [CellsProofs.Transport.SwitchRing.dwell_survival](../CellsProofs/Transport/SwitchRing.lean#L24)
- [CellsProofs.Transport.SwitchRing.dwell_bins](../CellsProofs/Transport/SwitchRing.lean#L39)

Proof sources [Imported Mathlib NormedSpace.expSeries_div_hasSum_exp to sum the Poisson terms](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Normed/Algebra/Exponential.lean#L565) · [Imported Mathlib Real.exp_eq_exp_ℝ for real survival](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Exponential.lean#L212)

Uses [Motor switch bias and heat at fixed occupancy](switch-mark-balance.md)

## Numerical comparison

**Checked.** All 18 survival sums using CPU acceptance counts matched exp(−rt) within 10⁻⁶⁰ at 0.1, 0.5 and 1 s. The reference used 70 digits and proposal counts through 127. It checks thinning under a specified Poisson law without testing the random stream.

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

**Open.** Record both directional dwell distributions with fixed active signal, load, switching thresholds and missed-event calibration.

- [An exponential law describes the observed intervals in each direction near equal clockwise and counterclockwise bias.](../WET_LAB_EVIDENCE.md#pair-motor-dwell-shape) · Different experimental results

Peaked and nearly exponential dwell distributions occur in different preparations. Bias matching leaves the exit hazard undetermined.

**Unit** seconds and probability per bin

### korobkova2006_motor_intervals@1

Near half clockwise bias, the two observed dwell histograms overlap and peak away from zero. Cells expressed an active CheY variant. Figs. 1–3, central clockwise bias group. [Korobkova et al. (2006)](https://doi.org/10.1103/PhysRevLett.96.058105)

- **Evidence role** descriptive

Ten cells in the central bin, about 15 minutes each. Effective resolution and bin width about 0.1 s. The bias range 0.45–0.55 is a selection bin.

The peak challenges a direct stationary exponential description of the recorded intervals. Short-event losses, filament mechanics and latent motor states limit the inference. [Dataset manifest](../checks/data/motor_switch_swimming.json) · [Comparison verdict](../PROGRESS.md#d564-motor-data)

### bai2010_complete_switches@1

Near half clockwise bias the intervals between complete switches were consistent with exponential distributions over the measured range up to about 10 s. Fig. 4B, measured intervals between complete switches. [Bai et al. (2010)](https://doi.org/10.1126/science.1182105)

- **Evidence role** descriptive

Approximately 1 ms resolution and short records. The motor count for this bin is unclear. The 521 switch events in Fig. 4A belong to a different selection.

Thresholds exclude incomplete switches. Use the measured series, separate from simulation and fitted curves. Bias grouping does not fix CheY-P or torque. [Dataset manifest](../checks/data/motor_switch_swimming.json) · [Comparison verdict](../PROGRESS.md#d564-motor-data)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
