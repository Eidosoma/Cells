<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Overlapping ports preserve positive stocks and share at most one voxel volume

At one neutral exchange boundary, each port draws the same fraction of its sampled stock and volume. All ports together draw at most the available fraction of each voxel. After simultaneous uptake and secretion the voxel stocks stay positive, their summed change equals the total stage change, and renaming ports leaves the exact result unchanged.

## Assumptions

- A finite nonempty grid has equal positive voxel volumes. Each port’s nonnegative geometric weights sum to one over distinct voxels. The weights stay fixed over the exchange.
- The volume divisor of a port is the largest total weight at any voxel it touches, with a lower bound of one. Its staged input is the corresponding share of the original stock. Initial voxel stocks and stage endpoints are positive.
- A port taking up solute scales its drawn stock in proportion to its endpoint. A secreting port adds a uniform concentration increment to its allocated volume. The identities use exact real arithmetic.

## Lean proof

**Proved**

- [CellsProofs.Tissue.OverlappingFieldExchange.one_le_divisor](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L29)
- [CellsProofs.Tissue.OverlappingFieldExchange.share_nonneg](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L45)
- [CellsProofs.Tissue.OverlappingFieldExchange.allocated_le](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L49)
- [CellsProofs.Tissue.OverlappingFieldExchange.divisor_eq_one_of_no_overload](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L65)
- [CellsProofs.Tissue.OverlappingFieldExchange.sample_concentration](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L73)
- [CellsProofs.Tissue.OverlappingFieldExchange.share_reindex](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L84)
- [CellsProofs.Tissue.OverlappingFieldExchange.returned_pos](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L95)
- [CellsProofs.Tissue.OverlappingFieldExchange.shared_voxel_pos](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L105)
- [CellsProofs.Tissue.OverlappingFieldExchange.return_change](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L110)
- [CellsProofs.Tissue.OverlappingFieldExchange.return_reindex](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L116)
- [CellsProofs.Tissue.OverlappingFieldExchange.material_balance](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L122)
- [CellsProofs.Tissue.OverlappingFieldExchange.uptake_endpoint](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L134)
- [CellsProofs.Tissue.OverlappingFieldExchange.secretion_endpoint](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L139)
- [CellsProofs.Tissue.OverlappingFieldExchange.endpointStock_pos](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L153)
- [CellsProofs.Tissue.OverlappingFieldExchange.exchange_conserves](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L160)
- [CellsProofs.Tissue.OverlappingFieldExchange.nearest_two_shares](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L174)
- [CellsProofs.Tissue.OverlappingFieldExchange.shared_two_endpoints](../CellsProofs/Tissue/OverlappingFieldExchange.lean#L181)

Direct proof subject `cells.operator.continuum_field_exchange@1`

Proof sources [Mathlib finite supremum bounds imported to bound every port allocation](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Finset/Lattice/Fold.lean#L721) · [Mathlib Equiv.sum_comp imported to reindex finite port sums](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Defs.lean#L658) · [Local port balance and proportional-uptake specialization](../CellsProofs/Tissue/ContinuumFieldExchange.lean)

Uses [Finite field exchange conserves stock and releases the ideal mixing heat](continuum-field-exchange.md)

## Numerical comparison

**Open.** Six exact-rational controls pass across 16 orderings. The initial Phase 2a candidate gave two different three-port allocations. In the two-port return it preserved 2⁻⁵⁴ fmol in one order and refused the same positive endpoints in the other. The compiled tests score port order and recovery of the exact 3 × 2⁻⁵⁵ fmol independently. The published engine at the recorded baseline exposes the single-port mode. A corrected multi-port engine replay remains open.

**Reference calculation**

[Exact partition, material balance and positivity](https://github.com/Eidosoma/Cells/blob/611dbc848828ac93f05691c6bfcfefd08f5a3796/lean/CellsProofs/Tissue/OverlappingFieldExchange.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/611dbc848828ac93f05691c6bfcfefd08f5a3796/lean/checks/overlapping_field_exchange.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/611dbc848828ac93f05691c6bfcfefd08f5a3796/lean/PROGRESS.md#fr84-overlapping-partition)

[Evidence checkpoint 611dbc848828](https://github.com/Eidosoma/Cells/commit/611dbc848828ac93f05691c6bfcfefd08f5a3796)

## Biological evidence

**Not assessable.** Separately measured changes of each donor’s stock and the independently measured gain integrated over the common field in the same interval.

- [The sum of two donors’ stock changes can be recovered from an independent measurement of the same shared field over one interval, after accounting for other sources and sinks.](../WET_LAB_EVIDENCE.md#pair-overlapping-donors-field-budget) · Comparison unresolved

Overlapping roots yield a directly measured oxygen field, and a separate droplet experiment tracks the sizes of two donors. The measured quantities do not determine their individual contributions to a complete common field.

**Unit** Amount per donor and over the receiving volume, in consistent molar units

### koop_jakobsen2021_root_oxygen_overlap@1

Oxygen released by roots of Elymus athericus enters waterlogged sediment. Fig. 2 identifies overlapping oxygenated zones. Fig. 4 follows the aggregate response to light and dark. [Koop-Jakobsen, Meier and Mueller (2021), Fig. 2, LM2 and LM3](https://doi.org/10.3389/fpls.2021.669751)

- **Evidence role** descriptive

Two of four low-marsh preparations are identified as overlapping. Planar images resolve about five pixels per millimetre. There are no separate donor flux estimates for the overlap.

A calibrated spatial map detects the common oxygen field. Each contributing root’s inventory change and the full field gain remain unresolved. [Dataset manifest](../checks/data/overlapping_field_exchange.json) · [Comparison verdict](../PROGRESS.md#fr84-overlapping-partition)

### paul_dhar2022_evaporating_pair@1

A 6 µL pendant and a 4 µL sessile water droplet evaporate simultaneously in air. Paul’s thesis chapter 5, Figs. 5.2 and 5.4 and Table 5.2, details the paper’s optical records and inferred humidity. [Paul and Dhar (2022), paired evaporation series](https://doi.org/10.1115/1.4055674)

- **Evidence role** descriptive

Three runs per condition. The authors report deviations within 5% of the mean. The change in liquid volume depends on the geometry inferred from images.

Both donor histories were observed. Local vapor humidity came from the evaporation-rate model, leaving the receiving field without an independent inventory. [Dataset manifest](../checks/data/overlapping_field_exchange.json) · [Comparison verdict](../PROGRESS.md#fr84-overlapping-partition)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
