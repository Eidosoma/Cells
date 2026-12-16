<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Local chemistry at symmetric division

Halving every amount and the volume preserves concentrations, passive stall and the sum of the two local reaction rates. Over any finite tree of symmetric divisions, the living cells’ stocks and the signed reaction extents across all generations sum to those of the undivided cell.

## Assumptions

- Positive volume in pL and amounts in fmol. The exact split sends half of each amount and half of the volume to each daughter. No mismatch carriers, asymmetric membranes or bridge closure enter this comparison.
- Every species derivative has the form V F(n/V) at fixed volume. Both daughters and the continued parent use the same F, step duration, standard state, factors and controls throughout the accepted reaction step. Other exchanges are held fixed.
- For one nonzero rate, matching the average of the two multipliers to the parent multiplier preserves its instantaneous sum. With unequal multipliers this does not imply identical later concentrations.
- Each path takes the same number of SSPRK(3,3) half-steps. The two branches may split at different step boundaries. Count live stocks only. Retired slots retain their extents once and each new slot starts at zero. The proof assumes accepted splits and exact arithmetic.
- The inventory and extent proof leaves [passive heat allocation](ideal-mixed-heat.md) as a separate check.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.ReactionDivision.conc_scale](../CellsProofs/Chemistry/ReactionDivision.lean#L20)
- [CellsProofs.Chemistry.ReactionDivision.total_rate](../CellsProofs/Chemistry/ReactionDivision.lean#L26)
- [CellsProofs.Chemistry.ReactionDivision.passive_stall](../CellsProofs/Chemistry/ReactionDivision.lean#L35)
- [CellsProofs.Chemistry.ReactionDivision.multiplier_condition](../CellsProofs/Chemistry/ReactionDivision.lean#L45)
- [CellsProofs.Chemistry.ReactionDivision.slope_scale](../CellsProofs/Chemistry/ReactionDivision.lean#L55)
- [CellsProofs.Chemistry.ReactionDivision.step_scale](../CellsProofs/Chemistry/ReactionDivision.lean#L97)
- [CellsProofs.Chemistry.ReactionDivision.daughters_step](../CellsProofs/Chemistry/ReactionDivision.lean#L105)
- [CellsProofs.Chemistry.ReactionDivision.extent_scale](../CellsProofs/Chemistry/ReactionDivision.lean#L73)
- [CellsProofs.Chemistry.ReactionDivision.lineage_totals](../CellsProofs/Chemistry/ReactionDivision.lean#L142)

Direct proof subject `cells.operator.isopotential_partition@1`, `cells.operator.local_species_reactions@1`

Proof sources [Imported Mathlib mul_div_mul_left](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/GroupWithZero/Units/Basic.lean#L419) · [Imported Mathlib mul_right_cancel₀](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/GroupWithZero/Defs.lean#L65) · [Imported Cells direction and stall with ΔG/RT equal to minus affinity](https://github.com/Eidosoma/Cells/blob/ab4b3e59a84fd97b29ffb099a7f23c6e35d39615/lean/CellsProofs/Chemistry/RateEquations.lean#L24) · [Local proof by induction on the split and reaction schedule, using the scaling identities above](https://github.com/Eidosoma/Cells/blob/f1b36ed0ba3326da73f2bef40286f16451bc299d/lean/CellsProofs/Chemistry/ReactionDivision.lean#L142)

Uses [Charge carriers reconcile daughter volume and membrane shares at division](isopotential-division.md) · [Deterministic reactions stall at equilibrium and dissipate free energy](rate-equation-flux.md) · [Passive equilibrium constants multiply to one around a closed reaction cycle](passive-reaction-cycles.md)

## Numerical comparison

**Checked.** D512 repeated all 16 two-generation cases with exact agreement on living stocks and a maximum signed extent discrepancy of 2.17 × 10⁻¹⁸ fmol. On D508 a single split reproduced the [D505 comparison](../PROGRESS.md#d505-division). Omitting retired cells loses at least 0.00178 fmol per route in the two-generation runs.

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.ideal_detailed_balance_mass_action@1`

**Operators** `cells.operator.local_species_reactions@1`, `cells.operator.isopotential_partition@1`

[Admitted reactions at equal partition](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/species_reactions.py#L1226) · [Partition map](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/partition.py#L885) · [Partition event](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/partition.py#L1274) · [Live routes](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/species_reactions.py#L1425) · [Amounts from stock increments](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/species_reactions.py#L1466) · [Instantaneous and one-way rates](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/species_reactions.py#L1559) · [Historical extent on retired slots](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/species_reactions.py#L2242) · [Reaction half-step with live view](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/species_reactions.py#L2772) · [Observable masks](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/species_reactions.py#L2858) · [Division fixture](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/tests/partition_fixtures.py#L192) · [Passive route fixture](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/validation/tissue/species_reactions_fixtures.py#L105) · [Driven route fixture](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/validation/tissue/species_reactions_fixtures.py#L77) · [Pending, living and retired slots](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/partition.py#L817) · [Three-stage signed extent](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/species_reactions.py#L1948) · [Two-generation schedule](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/tests/partition_fixtures.py#L84) · [Equal-volume reaction scaling](https://github.com/Eidosoma/Cells/blob/d6a07bf7e9980688cfb0db2647d152ee702efd49/lean/CellsProofs/Chemistry/ReactionDivision.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/d6a07bf7e9980688cfb0db2647d152ee702efd49/lean/checks/reaction_division.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/d6a07bf7e9980688cfb0db2647d152ee702efd49/lean/PROGRESS.md#d512-replay)

[Tested engine 8bc40cf37d14](https://github.com/Eidosoma/Cells/commit/8bc40cf37d14250e267512d30b68fb3299327dff) · [Evidence checkpoint d6a07bf7e998](https://github.com/Eidosoma/Cells/commit/d6a07bf7e9980688cfb0db2647d152ee702efd49)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.ideal_detailed_balance_mass_action@1`

**Operators** `cells.operator.local_species_reactions@1`, `cells.operator.isopotential_partition@1`

[Admitted reactions at equal partition](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/species_reactions.py#L1212) · [Partition map](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/partition.py#L885) · [Partition event](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/partition.py#L1274) · [Live routes](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/species_reactions.py#L1384) · [Amounts from stock increments](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/species_reactions.py#L1423) · [Instantaneous and one-way rates](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/species_reactions.py#L1444) · [Historical extent on retired slots](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/species_reactions.py#L2046) · [Reaction half-step with live view](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/species_reactions.py#L2568) · [Observable masks](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/species_reactions.py#L2654) · [Division fixture](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/tests/partition_fixtures.py#L192) · [Passive route fixture](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/validation/tissue/species_reactions_fixtures.py#L105) · [Driven route fixture](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/validation/tissue/species_reactions_fixtures.py#L77) · [Pending, living and retired slots](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/partition.py#L817) · [Three-stage signed extent](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/species_reactions.py#L1798) · [Two-generation schedule](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/tests/partition_fixtures.py#L84) · [Equal-volume reaction scaling](https://github.com/Eidosoma/Cells/blob/1642ac12c36c594d0a30224a5af5c422a225df34/lean/CellsProofs/Chemistry/ReactionDivision.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/1642ac12c36c594d0a30224a5af5c422a225df34/lean/checks/reaction_division.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/1642ac12c36c594d0a30224a5af5c422a225df34/lean/PROGRESS.md#d508-lineage)

[Tested engine 22af73fcef1e](https://github.com/Eidosoma/Cells/commit/22af73fcef1e754d98f67995a91d497ce642df77) · [Evidence checkpoint 1642ac12c36c](https://github.com/Eidosoma/Cells/commit/1642ac12c36c594d0a30224a5af5c422a225df34)

## Biological evidence

**Open.** Measure volume, soluble species amounts and local reaction rates in the same mother and both daughters across a symmetric split.

- [Soluble reporter amounts divide in exact proportion to volume at symmetric division.](../WET_LAB_EVIDENCE.md#pair-division-concentration-inheritance) · Comparison unresolved

Sibling shares and pole-dependent fluorescence constrain proportional inheritance. Neither measurement supplies calibrated concentrations and reaction rates before and after the same division.

**Unit** Ratios of fluorescence or sibling shares, dimensionless

### kaiser2018_siblings@1

E. coli in glucose after LacZ–GFP production stopped. Birth sizes use fitted length trajectories. Birth fluorescence is estimated with a decay correction. Fig. 9b and Methods on partitioning at birth. [Kaiser et al. (2018)](https://doi.org/10.1038/s41467-017-02505-0)

- **Evidence role** descriptive

357 pairs. No confidence interval for this correlation in the reported comparison.

The Pearson correlation between the sisters’ relative size and fluorescence shares was 0.44. Normalization by the sibling totals leaves mother-to-daughter recovery untested. [Dataset manifest](../checks/data/division_and_wash.json) · [Comparison verdict](../PROGRESS.md#division-and-wash)

### shi2020_pole_pairs@1

E. coli expressing soluble GFP. The comparison separates mothers by inherited pole age. Fig. 3b, new-pole to old-pole daughter fluorescence ratio by mother class. [Shi et al. (2020)](https://doi.org/10.1098/rspb.2020.0569)

- **Evidence role** descriptive

Mean ± SEM in 177 and 178 pairs from new and old mothers respectively.

The ratio was 1.04 ± 0.008 for new mothers and 1.12 ± 0.009 for old mothers. Fluorescence asymmetry limits the use of exact proportional inheritance for a reporter. [Dataset manifest](../checks/data/division_and_wash.json) · [Comparison verdict](../PROGRESS.md#division-and-wash)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
