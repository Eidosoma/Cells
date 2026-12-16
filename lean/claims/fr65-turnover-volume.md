<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Solute amount and water volume determine concentration during swelling

The concentration ratio equals the retained solute fraction divided by the water fraction. The concentration change separates into amount and volume terms. Along a differentiable trajectory its slope depends on gross production minus gross loss and the rate of volume change.

## Assumptions

- Amount and water volume refer to the same compartment, and each volume is positive. The unit conversion between amount per volume and reported concentration is fixed.
- For the rate identity, the amount and volume are differentiable at the observation time. The amount rate includes all routes of gain and loss for that pool.
- To interpret the two gross rates separately requires another observation, such as a measured release or cohort tracer. Each comparison identifies which material and preparation the experiment followed.
- Relative readouts require a positive starting amount. The water-balance calculation also assumes two ideal isosmotic endpoints in the same bath, zero pressure difference and a complete change in the number of osmotically active particles.
- The [saved concentration](growth-replay-concentration.md) in a finalized package is checked separately from this turnover readout.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.TurnoverVolume.endpoint_change](../CellsProofs/Chemistry/TurnoverVolume.lean#L40)
- [CellsProofs.Chemistry.TurnoverVolume.concentration_rate](../CellsProofs/Chemistry/TurnoverVolume.lean#L46)
- [CellsProofs.Chemistry.TurnoverVolume.relative_concentration](../CellsProofs/Chemistry/TurnoverVolume.lean#L12)
- [CellsProofs.Chemistry.TurnoverVolume.falls_iff](../CellsProofs/Chemistry/TurnoverVolume.lean#L18)
- [CellsProofs.Chemistry.TurnoverVolume.loss_with_water_gain](../CellsProofs/Chemistry/TurnoverVolume.lean#L24)
- [CellsProofs.Chemistry.TurnoverVolume.isosmotic_change](../CellsProofs/Chemistry/TurnoverVolume.lean#L32)

Proof sources [Mathlib quotient derivative, imported and specialized to amount over water volume](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Inv.lean#L143-L146) · [Mathlib div_div_div_comm, imported for relative concentration](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Group/Basic.lean#L602) · [Mathlib div_lt_div_iff₀, specialized to positive pools](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L1366) · [Mathlib div_eq_iff, used in the local isosmotic balance](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/GroupWithZero/Units/Basic.lean#L299)

Uses [Production and first-order clearance preserve a positive pool and account for gross turnover](scheduled-species-turnover.md) · [Two processes spending and replenishing one finite pool](fr43-shared-writers.md)

## Numerical comparison

**Checked.** The D508 and D512 compiled runs matched all six synthetic amount and gross turnover samples to 10⁻¹⁴ fmol. The concentration change closed within 6.94 × 10⁻¹⁷ mM. Holding volume or amount fixed failed at every later sample. Applying the host observer to the two studies checks the readout conditional on their inputs. A prediction of biological clearance remains open.

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.scheduled_species_turnover@1`, `cells.operator.ideal_osmosis_linear_compliance_water@1`

[Scheduled production and loss](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/species_turnover.py#L292) · [Turnover half-step](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/species_turnover.py#L335) · [Changing water volume](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/osmotic_water.py#L364) · [Water half-step](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/osmotic_water.py#L1054) · [Concentration readout](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/operators/osmotic_water.py#L1132) · [Composite observations](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/models/pump_composite.py#L3332) · [Water-flow zero](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/numerics/osmotic_water.py#L223) · [Coupled fixture](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/validation/tissue/shared_inventory_fixtures.py#L219) · [Tracer schedules](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/validation/tissue/secreted_species_fixtures.py#L234) · [Trajectory runner](https://github.com/Eidosoma/Cells/blob/8bc40cf37d14250e267512d30b68fb3299327dff/src/cells/execution/runner.py#L487) · [Amount and volume identities](https://github.com/Eidosoma/Cells/blob/d6a07bf7e9980688cfb0db2647d152ee702efd49/lean/CellsProofs/Chemistry/TurnoverVolume.lean) · [Water equilibrium solver](https://github.com/Eidosoma/Cells/blob/d6a07bf7e9980688cfb0db2647d152ee702efd49/lean/checks/osmometry.py) · [Flounder measurements](https://github.com/Eidosoma/Cells/blob/d6a07bf7e9980688cfb0db2647d152ee702efd49/lean/checks/data/fugelli1986_flounder_taurine.json) · [Trout measurements](https://github.com/Eidosoma/Cells/blob/d6a07bf7e9980688cfb0db2647d152ee702efd49/lean/checks/data/guizouarn2000_water_solutes.json) · [Additional baseline readings](https://github.com/Eidosoma/Cells/blob/d6a07bf7e9980688cfb0db2647d152ee702efd49/lean/checks/data/fish_volume_replay.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/d6a07bf7e9980688cfb0db2647d152ee702efd49/lean/checks/turnover_volume.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/d6a07bf7e9980688cfb0db2647d152ee702efd49/lean/PROGRESS.md#d512-replay)

[Tested engine 8bc40cf37d14](https://github.com/Eidosoma/Cells/commit/8bc40cf37d14250e267512d30b68fb3299327dff) · [Evidence checkpoint d6a07bf7e998](https://github.com/Eidosoma/Cells/commit/d6a07bf7e9980688cfb0db2647d152ee702efd49)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.scheduled_species_turnover@1`, `cells.operator.ideal_osmosis_linear_compliance_water@1`

[Scheduled production and loss](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/species_turnover.py#L292) · [Turnover half-step](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/species_turnover.py#L335) · [Changing water volume](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/osmotic_water.py#L364) · [Water half-step](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/osmotic_water.py#L1054) · [Concentration readout](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/operators/osmotic_water.py#L1132) · [Composite observations](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/models/pump_composite.py#L3231) · [Water-flow zero](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/numerics/osmotic_water.py#L223) · [Coupled fixture](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/validation/tissue/shared_inventory_fixtures.py#L219) · [Tracer schedules](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/validation/tissue/secreted_species_fixtures.py#L234) · [Trajectory runner](https://github.com/Eidosoma/Cells/blob/22af73fcef1e754d98f67995a91d497ce642df77/src/cells/execution/runner.py#L469) · [Amount and volume identities](https://github.com/Eidosoma/Cells/blob/1642ac12c36c594d0a30224a5af5c422a225df34/lean/CellsProofs/Chemistry/TurnoverVolume.lean) · [Water equilibrium solver](https://github.com/Eidosoma/Cells/blob/1642ac12c36c594d0a30224a5af5c422a225df34/lean/checks/osmometry.py) · [Flounder measurements](https://github.com/Eidosoma/Cells/blob/1642ac12c36c594d0a30224a5af5c422a225df34/lean/checks/data/fugelli1986_flounder_taurine.json) · [Trout measurements](https://github.com/Eidosoma/Cells/blob/1642ac12c36c594d0a30224a5af5c422a225df34/lean/checks/data/guizouarn2000_water_solutes.json) · [Additional baseline readings](https://github.com/Eidosoma/Cells/blob/1642ac12c36c594d0a30224a5af5c422a225df34/lean/checks/data/fish_volume_replay.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/1642ac12c36c594d0a30224a5af5c422a225df34/lean/checks/turnover_volume.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/1642ac12c36c594d0a30224a5af5c422a225df34/lean/PROGRESS.md#d508-turnover)

[Tested engine 22af73fcef1e](https://github.com/Eidosoma/Cells/commit/22af73fcef1e754d98f67995a91d497ce642df77) · [Evidence checkpoint 1642ac12c36c](https://github.com/Eidosoma/Cells/commit/1642ac12c36c594d0a30224a5af5c422a225df34)

## Biological evidence

**Open.** Amount and cell water in swelling preparations, and independently measured protein breakdown under lower osmolarity.

- [Hypo-osmotic swelling suppresses protein breakdown in rat liver preparations across amino-acid conditions.](../WET_LAB_EVIDENCE.md#pair-liver-swelling-proteolysis) · Different experimental results
- [Swelling changes the gross production and loss rates of the measured intracellular solute.](../WET_LAB_EVIDENCE.md#pair-swelling-solute-gross-turnover) · Comparison unresolved
- [During recovery from hypotonic swelling in sodium media, flounder and trout red cells lose taurine per g dry cells.](../WET_LAB_EVIDENCE.md#pair-fish-taurine-recovery) · Supported by both studies

**Unit** solute amount or released amino acid per g dry cells, water per g dry cells, or fractional change against each experiment’s baseline

### meijer1993-hepatocyte-swelling

Isolated hepatocytes from fasted rats at 37 °C, with and without a physiological amino-acid mixture. Fig. 3E reports ATP amount. Fig. 3F calculates concentration from that amount and Fig. 1 cell water. Table 2 and Fig. 2B report valine production at 70 and 120 mM NaCl. [Meijer et al. (1993), Figs. 1–3 and Table 2](https://doi.org/10.1111/j.1432-1033.1993.tb18053.x)

- **Evidence role** descriptive

Cell water was measured at 45 min. The ATP difference is approximate. Table 2 reports mean ± SEM from 4 and 8 preparations at 70 and 120 mM NaCl.

Without added amino acids ATP amount rose slightly with swelling and calculated ATP concentration fell by up to about 10%. Both 90-minute valine means were 15.5 µmol/g dry cells. Adding amino acids inhibited proteolysis by about 40% versus 15% of the respective controls. [Dataset manifest](../checks/data/liver_swelling_turnover.json) · [Comparison verdict](../PROGRESS.md#fr65-swelling-turnover)

### guizouarn2000_trout_water_solutes@1

Rainbow-trout red cells transferred to 215 mOsm/kg with ouabain. Water and taurine were normalized to dry cell solids. Table 1 gives the net changes from initial swelling to 60 min in the hypotonic bath. Fig. 1 gives the volume relative to the pre-shock value. [Guizouarn et al. (2000), Fig. 1 and Table 1](https://doi.org/10.1111/j.1469-7793.2000.t01-1-00147.x)

- **Evidence role** descriptive

Means ± SEM from 21 experiments in the sodium bath and 3 in the potassium bath. No separate gross taurine production or loss was measured.

During recovery in the sodium bath, cells lost 42.97 ± 1.87 µmol taurine/g and 0.37 ± 0.02 g water/g. In the potassium bath they lost 37.30 ± 0.92 µmol taurine/g while gaining 0.06 ± 0.02 g water/g. This reuses the osmotic-water dataset. [Dataset manifest](../checks/data/guizouarn2000_water_solutes.json) · [Comparison verdict](../PROGRESS.md#fr65-swelling-turnover)

### haussinger1991-perfused-liver-swelling

Perfused livers from fed rats at 37 °C. The perfusate contained 0.1 mM unlabelled leucine. The authors followed leucine released from prelabelled liver proteins. Fig. 1 and Methods, hypotonic perfusion at 185–275 mOsm/L against a 305 mOsm/L control. [Häussinger et al. (1991), Fig. 1](https://pubmed.ncbi.nlm.nih.gov/1645299/)

- **Evidence role** descriptive

Water space and labelled leucine release were measured in separate liver series under matched protocols. Fig. 1 gives SEM with 3–15 experiments per point across conditions and includes some earlier same-group values.

Lowering perfusate osmolarity increased intracellular water and reduced labelled leucine release relative to baseline. The observable is protein breakdown in this preparation. [Dataset manifest](../checks/data/liver_swelling_turnover.json) · [Comparison verdict](../PROGRESS.md#fr65-swelling-turnover)

### fugelli1986_flounder_taurine@1

Flounder erythrocytes in a sodium medium after a decrease from 330 to 255 mOsm. Both media contained 113 mM sodium. Fig. 1, p. 248. Squares show water relative to the normal medium. Circles show taurine per g dry cells. Filled markers denote controls. The abstract gives the net loss. [Fugelli and Thoroed (1986), Fig. 1 and abstract](https://doi.org/10.1113/jphysiol.1986.sp016077)

- **Evidence role** descriptive

Three fish, means with SD. The endpoint values and SDs are approximate figure readings. No error for the reported net loss or covariance between the two readouts is supplied in Fig. 1.

The cells lost 33 µmol taurine per g dry cells. At 240 min the graph shows about 34 µmol/g remaining and water near 106% of control. The decline in amount rules out dilution alone. Gross transport rates are unresolved. [Dataset manifest](../checks/data/fugelli1986_flounder_taurine.json) · [Comparison verdict](../PROGRESS.md#fish-taurine-loss)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
