<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# CaV1.2 gates and peak test current after conditioning

The activation target rises through one half at −20 mV and the inactivation target falls through one half at −70 mV. The gate step keeps m²h in [0,1]. At the same test voltage with fixed calcium drive and population scale, the ratio of peak inward currents equals the ratio of peak openings.

## Assumptions

- Voltage is inside minus outside. The gates read voltage minus 10 mV. The host runs within −120 to +60 mV with a nonnegative elapsed time and initial gates in [0,1].
- The time constants belong to a voltage-only model. Calcium has valence +2. Both tests have the same inward drive and population scale, and the reference peak is positive. The fixed-voltage current identity is applied at the two peak times.
- The biological readout is the peak during the test pulse following conditioning. Calcium handling, ancillary subunits and a barium-specific current are outside the replay.

## Lean proof

**Proved**

- [CellsProofs.Transport.IonChannels.cav_midpoints](../CellsProofs/Transport/IonChannels.lean#L171)
- [CellsProofs.Transport.IonChannels.cav_target_order](../CellsProofs/Transport/IonChannels.lean#L175)
- [CellsProofs.Transport.IonChannels.cav_times](../CellsProofs/Transport/IonChannels.lean#L184)
- [CellsProofs.Transport.IonChannels.cav_open_calcium](../CellsProofs/Transport/IonChannels.lean#L192)
- [CellsProofs.Transport.IonChannels.stage_opening_bounded](../CellsProofs/Transport/IonChannels.lean#L152)
- [CellsProofs.Transport.IonChannels.clamp_ratio_from_openings](../CellsProofs/Transport/IonChannels.lean#L335)

Direct proof subject `cells.channel.cav1p2_m2h@1`

Proof sources [Mathlib Real.exp_lt_exp, imported for the two voltage orderings](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Exponential.lean#L304) · [Cells gate-stage interval proof specialized to the two calcium gates](../CellsProofs/Transport/ChannelStep.lean)

Uses [Voltage-gated channel openings stay between zero and one](channel-gate-bounds.md)

## Numerical comparison

**Checked.** Compiled gate targets and time constants matched the independent 80-digit equations at 181 voltages. Each pulse uses the tissue current and 4,001 samples. Normalized peaks agreed with a separate continuous pulse maximum to relative tolerance 8 × 10⁻⁶ and absolute tolerance 2 × 10⁻¹⁴.

**Engine** `cells.model.resolved_pump_tissue@3`, `cells.channel.cav1p2_m2h@1`

[Calcium gates, opening and charge](https://github.com/Eidosoma/Cells/blob/f8d84c32ea94dfa1e3b969fc342a221cb7998c3a/src/cells/laws/channels/cav1p2_m2h.py#L42) · [Tissue channel dispatch](https://github.com/Eidosoma/Cells/blob/f8d84c32ea94dfa1e3b969fc342a221cb7998c3a/src/cells/models/surface_pump_v3.py#L897) · [Clamped population current](https://github.com/Eidosoma/Cells/blob/f8d84c32ea94dfa1e3b969fc342a221cb7998c3a/src/cells/models/surface_pump_v3.py#L1394) · [Exponential gate advance](https://github.com/Eidosoma/Cells/blob/f8d84c32ea94dfa1e3b969fc342a221cb7998c3a/src/cells/numerics/exponential_gates.py#L44) · [Independent kinetics in millivolts](https://github.com/Eidosoma/Cells/blob/f8d84c32ea94dfa1e3b969fc342a221cb7998c3a/validation/tissue/cav_reference.py) · [Finite tissue host fixture](https://github.com/Eidosoma/Cells/blob/f8d84c32ea94dfa1e3b969fc342a221cb7998c3a/tests/unit/test_kv1_channel_laws.py#L318) · [Gate and current proofs](https://github.com/Eidosoma/Cells/blob/f4024db9f204c852fce946d48ebac8f3f5502b8f/lean/CellsProofs/Transport/IonChannels.lean) · [Three peak-current experiments](https://github.com/Eidosoma/Cells/blob/f4024db9f204c852fce946d48ebac8f3f5502b8f/lean/checks/data/cav12_availability.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/f4024db9f204c852fce946d48ebac8f3f5502b8f/lean/checks/cav12_availability.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/f4024db9f204c852fce946d48ebac8f3f5502b8f/lean/PROGRESS.md#cav12-test-current)

[Tested engine f8d84c32ea94](https://github.com/Eidosoma/Cells/commit/f8d84c32ea94dfa1e3b969fc342a221cb7998c3a) · [Evidence checkpoint f4024db9f204](https://github.com/Eidosoma/Cells/commit/f4024db9f204c852fce946d48ebac8f3f5502b8f)

## Biological evidence

**Mixed.** Peak test current following −20 mV conditioning divided by the peak following −40 mV conditioning in the same preparation.

- [Conditioning at −20 mV reduces the next peak calcium test current compared with conditioning at −40 mV.](../WET_LAB_EVIDENCE.md#pair-cav12-calcium-conditioned-peak) · Supported by both studies
- [Conditioning at −20 mV reduces the next peak barium test current through CaV1.2 compared with conditioning at −40 mV.](../WET_LAB_EVIDENCE.md#pair-cav12-barium-conditioned-peak) · Supported by both studies

All three groups observed a lower test current after stronger conditioning. The two calcium arms gave about 0.63 and 0.75. In the experiment with a specified recovery interval Cells gives 0.992–0.993. The other two laboratories leave the recovery interval unspecified. Their voltage-only predictions are sensitive to this interval.

**Unit** Dimensionless peak-current ratio

### li2010_cav12_availability

Expressed CaV1.2 with β2a and modified calmodulin. Same-sweep post/pre peak at 0 mV for 50 ms after 10 s conditioning, 10 mM carrier. Fig. 5D, filled barium and open calcium markers [Li et al. (2010)](https://doi.org/10.1007/s00232-009-9221-1)

- **Evidence role** descriptive
- **Observed** 0.6307692307692307 Dimensionless peak-current ratio
- **Predicted** 0.0551699066793927 Dimensionless peak-current ratio

Approximate figure markers. The fitted midpoint errors are SEM across six calcium and seven barium cells. The covariance of the marker ratio and recovery timing are unavailable.

Measured −20/−40 ratios are about 0.63 for calcium and 0.39 for barium. Cells gives 0.055 for an immediate test. A 5 or 20 ms recovery gives 1.018–1.046 across the tested holds. [Dataset manifest](../checks/data/cav12_availability.json) · [Comparison verdict](../PROGRESS.md#cav12-test-current)

### shin2021_cav12_availability

WT neuronal CaV1.2 with β3 and α2δ1, 10 mM barium. A 100 ms test at +10 mV follows 10 s of conditioning. The −60 mV condition sets the scale. Fig. 2B WT open circles, Table 1 and supplement [Shin et al. (2021)](https://doi.org/10.1007/s10571-021-01095-2)

- **Evidence role** descriptive
- **Observed** 0.7346938775510204 Dimensionless peak-current ratio
- **Predicted** 0.052702552541258586 Dimensionless peak-current ratio

Approximate markers from ten cells. The timing between conditioning and test and the uncertainty on the marker ratio are unavailable.

The measured ratio is about 0.73. The immediate-test calcium proxy gives 0.053. With a 5 or 20 ms recovery it gives 0.996–1.036 across the tested holds. [Dataset manifest](../checks/data/cav12_availability.json) · [Comparison verdict](../PROGRESS.md#cav12-test-current)

### lacinova2005_cav12_availability

Expressed rabbit CaV1.2-b with β2a and α2δ1, 20 mM calcium, buffered intracellular calcium. After 5 s of conditioning the voltage returned to −80 mV for 5 ms before the 40 ms I–V peak test. Figs. 1A and 5A, filled circles, and Table 3 [Lacinová and Hofmann (2005)](https://doi.org/10.1016/j.abb.2005.02.025)

- **Evidence role** descriptive
- **Observed** 0.75 Dimensionless peak-current ratio
- **Predicted** 0.992626333768762 Dimensionless peak-current ratio

Eleven cells. The −20 mV marker is about 0.70–0.71 with a visible bar of about ±0.05. The −40 mV bar is obscured. The group I–V peak spans roughly +20 to +30 mV. Cell-specific test commands and marker covariance are unavailable.

The measured ratio is about 0.75. Cells gives 0.993 at +20 mV and 0.992 at +30 mV. The fixed voltage-only kinetics account for little of the observed decline. [Dataset manifest](../checks/data/cav12_availability.json) · [Comparison verdict](../PROGRESS.md#cav12-test-current)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
