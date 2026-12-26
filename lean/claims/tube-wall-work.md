<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Pressure work with a moving rest volume

At a compliant node, midpoint pressure work plus exterior, active and rest-volume work equals the elastic energy change plus wall heat. Summing over nodes adds the liquid heat. A fixed linear compliance makes the static pressure–volume relation affine. For a wall between two prescribed pressures, the original loads determine the trial storage rate and can rule out a step by depletion.

## Assumptions

- One step lasts h > 0 and takes volume V to V + hu at storage rate u. Compliance C > 0, drag η ≥ 0 and pressure loads are fixed during the step. An accepted step must keep the volume positive. The two-port test checks this condition before acceptance.
- Elastic energy is (V − R)²/(2C). Rest-volume work is minus the mean elastic pressure times the change in R. The wall pressure increases with u with slope η + h/(2C).
- Rigid nodes have zero storage rate and zero wall terms. The ledger covers mechanical energy. Chemical work and changes in compliance require separate accounting.

## Lean proof

**Proved**

- [CellsProofs.Tissue.TubeNetwork.wall_monotone](../CellsProofs/Tissue/TubeNetwork.lean#L90)
- [CellsProofs.Tissue.TubeNetwork.static_increments](../CellsProofs/Tissue/TubeNetwork.lean#L101)
- [CellsProofs.Tissue.TubeNetwork.wall_work](../CellsProofs/Tissue/TubeNetwork.lean#L109)
- [CellsProofs.Tissue.TubeNetwork.wall_dissipation](../CellsProofs/Tissue/TubeNetwork.lean#L119)
- [CellsProofs.Tissue.TubeNetwork.step_work](../CellsProofs/Tissue/TubeNetwork.lean#L124)
- [CellsProofs.Tissue.TubeNetwork.two_port_rate](../CellsProofs/Tissue/TubeNetwork.lean#L139)
- [CellsProofs.Tissue.TubeNetwork.depleted_wall](../CellsProofs/Tissue/TubeNetwork.lean#L150)

Proof sources [Local wall identity and network sum](https://github.com/Eidosoma/Cells/blob/01fa72152ac68ed3e4cb1cef4c7e5faed5f2bc09/lean/CellsProofs/Tissue/TubeNetwork.lean#L109) · [Local two-port rate and depletion example](https://github.com/Eidosoma/Cells/blob/11710d39cc0226357f6ea2c254c2168b27554ba9/lean/CellsProofs/Tissue/TubeNetwork.lean#L139) · [Imported Mathlib sum_add_distrib via to_additive](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Basic.lean#L268)

Uses [Unique edge flows and pressure power in a liquid network](tube-pressure-flow.md)

## Numerical comparison

**Open.** The [pressure section](../checks/tube_network.py) checks each signed work, energy and heat term for rates −1, 0 and +1 pL/s in both edge orientations. The [walls section](../PROGRESS.md#fr67-wall-trial) also checks the original load, storage rate and depletion decision across six node orders. A published engine replay is pending.

## Biological evidence

**Open.** Liquid volume, pressure, rest volume, applied load and heat over one common interval.

- [Increasing transmural pressure increases stored liquid volume over a low-pressure interval.](../WET_LAB_EVIDENCE.md#pair-tube-static-compliance) · Supported by both studies

Two static experiments support positive local compliance. The labels for the latex tube give different slopes at different pressures. A common compliance across a wide range and the dynamic energy balance remain open.

**Unit** Pa, pL and fJ in the model. Bench values retain the reported units.

### rubio2026_latex@1

The photographed latex tube is labeled 42.7, 58.7 and 69.7 mL at 0, 14 and 20 kPa. Initial volume comes from geometry. A syringe supplies volume increments and a manometer measures pressure. Table 1, Fig. 5 and the inflation experiment. [Rubio et al. (2026)](https://doi.org/10.1038/s41598-026-57450-0)

- **Evidence role** descriptive

The stated uncertainties are 0.5 kPa and 1 mL. The labels refer to the experimental conditions with simulated contours superimposed. They do not provide per-cycle covariance.

The central slopes are 1.14 then 1.83 mL/kPa. The paper reports near-linearity below about 15 kPa in latex. These static points provide no relaxation time or heat measurement. [Dataset manifest](../checks/data/tube_observations.json) · [Comparison verdict](../PROGRESS.md#fr67-wall)

### kitawaki2006_silicone@1

A 30-minute piston sweep paired volume with pressure. Local area slopes at 2.5, 5, 7.5 and 10 kPa baseline were 0.1883, 0.1790, 0.1856 and 0.1957 mm²/kPa. Fig. 3, static silicone tube calibration. [Kitawaki and Shimizu (2006)](https://doi.org/10.1299/jbse.1.183)

- **Evidence role** descriptive

The local slopes are linear fits over pressure windows. The first window is 2.5–4.3 kPa. No errors for these fitted slopes were reported in Fig. 3.

All slopes are positive. Converting an area slope to volume compliance requires the deforming length. The fitted slopes served as inputs to the subsequent pulse model. [Dataset manifest](../checks/data/tube_observations.json) · [Comparison verdict](../PROGRESS.md#fr67-wall)

### overvelde2015_bare_latex@1

The team measured pressure against supplied volume for 22, 26 and 30 mm tubes. The 22 mm photos correspond to 0, 20 and 40 mL supplied. The pressure coordinates are plotted only. Supplement Fig. S3, solid traces for individual latex tubes. [Overvelde et al. (2015)](https://doi.org/10.1073/pnas.1504947112)

- **Evidence role** descriptive

The general methods specify a 0–100 kPa transducer with ±2.5% accuracy. Fig. S3 supplies no pointwise errors.

Use the bare tube traces separately from the braided actuator experiments. Supplied volume is an increment. The photographs alone do not determine compliance. [Dataset manifest](../checks/data/tube_observations.json) · [Comparison verdict](../PROGRESS.md#fr67-wall)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
