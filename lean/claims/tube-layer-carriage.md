<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Transport in equal-volume core and rim layers

A parabolic axial velocity profile sends ¾ of the signed flow through the inner half of the area and ¼ through the outer half. At net inflow u, the unique signed core-to-rim rate compatible with equal storage is u/4. A uniform concentration stays uniform as both layer volumes change.

## Assumptions

- Area fraction is squared radial distance divided by squared tube radius. The speed profile is linear in this fraction and vanishes at the wall.
- Each layer occupies half the volume. A signed packet uses the upstream concentration. Diffusive withdrawals act in both directions on the same old state.
- The concentration result requires a common initial and inlet concentration, no reaction, and a positive final volume.

## Lean proof

**Proved**

- [CellsProofs.Tissue.TubeTransport.layer_discharge](../CellsProofs/Tissue/TubeTransport.lean#L55)
- [CellsProofs.Tissue.TubeTransport.packet_reverse](../CellsProofs/Tissue/TubeTransport.lean#L65)
- [CellsProofs.Tissue.TubeTransport.uniform_packet](../CellsProofs/Tissue/TubeTransport.lean#L68)
- [CellsProofs.Tissue.TubeTransport.cross_rate](../CellsProofs/Tissue/TubeTransport.lean#L77)
- [CellsProofs.Tissue.TubeTransport.uniform_layers](../CellsProofs/Tissue/TubeTransport.lean#L87)

Proof sources [Local core and rim integrals and transport](https://github.com/Eidosoma/Cells/blob/01fa72152ac68ed3e4cb1cef4c7e5faed5f2bc09/lean/CellsProofs/Tissue/TubeTransport.lean#L55) · [Imported Mathlib interval integral of a derivative](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/MeasureTheory/Integral/IntervalIntegral/FundThmCalculus.lean#L1134)

Uses [Unique edge flows and pressure power in a liquid network](tube-pressure-flow.md)

## Numerical comparison

**Open.** The [carriage section](../checks/tube_network.py) checks a mixed reservoir and two changing layers at zero and positive concentration, with flow in both directions and at rest. A published engine replay is pending.

## Biological evidence

**Open.** Radial velocity, separate core and rim discharges, layer amounts and volume changes in the same tube.

- [The central velocity profile in steady laminar round-tube flow is approximately parabolic.](../WET_LAB_EVIDENCE.md#pair-tube-central-profile) · Supported by both studies

Two velocity profiles support the assumed shape in the central region. Both measurements depend on optical sampling. Neither study resolved the layer inventories or the signed radial transfer.

**Unit** mm/s for speed, pL/s for flow and amol for solute

### kloosterman2011_capillary@1

At 5 µL/min in a 148 µm capillary, the measured peak speed was 99% of the predicted 9.7 mm/s with 10× inverted optics. A separate one-hour collection checked pump throughput to within 1%. Figs. 8–11, especially Fig. 8 with 10× inverted optics. [Kloosterman et al. (2011)](https://doi.org/10.1007/s00348-010-1015-9)

- **Evidence role** descriptive

The 1% throughput check is separate from imaging error. Estimated peak speeds depend on depth of correlation and magnification.

The observed radial profile supports the parabolic approximation in this optical setup. Other optics in the paper underestimate the peak. The study did not collect two separate layer discharges. [Dataset manifest](../checks/data/tube_observations.json) · [Comparison verdict](../PROGRESS.md#fr67-layers)

### park2018_circular_piv@1

At a pump setting of 0.75 mL/min the center-plane speed peaked at 14.15 mm/s. The central region followed the parabolic profile. Projected velocities were lower. §§2–3, Figs. 4–5, circular pipe. [Park et al. (2018)](https://doi.org/10.1107/S1600577517017398)

- **Evidence role** descriptive

The average uses 400 consecutive velocity fields. The authors report increasing near-wall error in the optical profile. The frames are temporally related.

The flow inferred from the peak reuses the profile assumption. No separate core and rim fluxes were measured. This comparison excludes the stenosis. [Dataset manifest](../checks/data/tube_observations.json) · [Comparison verdict](../PROGRESS.md#fr67-layers)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
