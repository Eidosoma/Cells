<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Pressure work with a moving rest volume

At a compliant node, midpoint pressure work plus exterior, active and rest-volume work equals the elastic energy change plus wall heat. Summing over nodes adds the liquid heat. A fixed linear compliance makes the static pressure–volume relation affine. For a wall between two prescribed pressures, the original loads determine the trial storage rate and can rule out a step by depletion. With fixed loading, the midpoint step contracts displacement from equilibrium by a factor (2τ − h)/(2τ + h). A step longer than 2τ crosses the equilibrium from either side. For one pressure port and one wall, the original pressures and rest volumes give a direct test of strict positivity before rounding the rate.

## Assumptions

- One step lasts h > 0 and takes volume V to V + hu at storage rate u. Compliance C > 0, drag η ≥ 0 and pressure loads are fixed during the step. An accepted step must keep the volume positive. The two-port test checks this condition before acceptance.
- Elastic energy is (V − R)²/(2C). Rest-volume work is minus the mean elastic pressure times the change in R. The wall pressure increases with u with slope η + h/(2C).
- Rigid nodes have zero storage rate and zero wall terms. The ledger covers mechanical energy. Chemical work and changes in compliance require separate accounting.
- For relaxation alone, fix rest volume, load and effective port pressure. One wall sees a conductance g > 0 with τ = C(1/g + η). The comparison with a continuous exponential is a numerical diagnostic.
- The one-port sign test has a single edge with positive conductance and no other injection. It permits different rest volumes at the start and end of the step.

## Lean proof

**Proved**

- [CellsProofs.Tissue.TubeNetwork.wall_monotone](../CellsProofs/Tissue/TubeNetwork.lean#L90)
- [CellsProofs.Tissue.TubeNetwork.static_increments](../CellsProofs/Tissue/TubeNetwork.lean#L101)
- [CellsProofs.Tissue.TubeNetwork.wall_work](../CellsProofs/Tissue/TubeNetwork.lean#L109)
- [CellsProofs.Tissue.TubeNetwork.wall_dissipation](../CellsProofs/Tissue/TubeNetwork.lean#L119)
- [CellsProofs.Tissue.TubeNetwork.step_work](../CellsProofs/Tissue/TubeNetwork.lean#L124)
- [CellsProofs.Tissue.TubeNetwork.two_port_rate](../CellsProofs/Tissue/TubeNetwork.lean#L139)
- [CellsProofs.Tissue.TubeNetwork.depleted_wall](../CellsProofs/Tissue/TubeNetwork.lean#L150)
- [CellsProofs.Tissue.TubeNetwork.wall_relaxation](../CellsProofs/Tissue/TubeNetwork.lean#L169)
- [CellsProofs.Tissue.TubeNetwork.midpoint_multiplier](../CellsProofs/Tissue/TubeNetwork.lean#L185)
- [CellsProofs.Tissue.TubeNetwork.wall_positive_iff](../CellsProofs/Tissue/TubeNetwork.lean#L208)

Proof sources [Local wall identity and network sum](https://github.com/Eidosoma/Cells/blob/01fa72152ac68ed3e4cb1cef4c7e5faed5f2bc09/lean/CellsProofs/Tissue/TubeNetwork.lean#L109) · [Local two-port rate and depletion example](https://github.com/Eidosoma/Cells/blob/11710d39cc0226357f6ea2c254c2168b27554ba9/lean/CellsProofs/Tissue/TubeNetwork.lean#L139) · [Imported Mathlib sum_add_distrib via to_additive](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Basic.lean#L268) · [Local constant-load relaxation and crossing threshold](https://github.com/Eidosoma/Cells/blob/8230853dd7ce37ddb0844e523bc04caae826e90f/lean/CellsProofs/Tissue/TubeNetwork.lean#L169) · [Imported Mathlib mul_div_cancel_left₀](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/GroupWithZero/Defs.lean#L186) · [Imported Mathlib lt_div_iff₀ and div_lt_iff₀](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L1076) · [Local one-port depletion test with changing rest volume](https://github.com/Eidosoma/Cells/blob/a7f5e73173a20f9d0d75d0a0cd2d73bab773140f/lean/CellsProofs/Tissue/TubeNetwork.lean#L208) · [Imported Mathlib mul_pos_iff_of_pos_left](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L43)

Uses [Pressure solvability, unique edge flows and liquid power](tube-pressure-flow.md)

## Numerical comparison

**Open.** The [pressure section](../checks/tube_network.py) checks each signed work, energy and heat term for rates −1, 0 and +1 pL/s in both edge orientations. The [bridge section](../PROGRESS.md#fr67-bridge) checks the discrete volume, rate and heat after one or more steps against the closed form with and without wall drag. The [walls section](../PROGRESS.md#fr67-wall-trial) also checks the original load, storage rate and depletion decision across six node orders. The [endpoint section](../PROGRESS.md#fr67-wall-endpoints) checks exact depletion, common pressure offsets and cancellation of elastic and active loads. A published engine replay is pending.

## Biological evidence

**Open.** Liquid volume, pressure, rest volume, applied load and heat over one common interval.

- [Increasing transmural pressure increases stored liquid volume over a low-pressure interval.](../WET_LAB_EVIDENCE.md#pair-tube-static-compliance) · Supported by both studies
- [With negligible wall drag, independently measured hydraulic resistance and static compliance predict the decay time after pumping stops.](../WET_LAB_EVIDENCE.md#pair-tube-pressure-decay) · Comparison unresolved

Two static studies support positive local compliance. One dynamic study found a discrepancy between resistance measurements at 64 mm. A second inferred resistance from the decay time. A single compliance over a wide range, an independently predicted decay time across labs and the full energy balance remain open.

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

### coughlin2026_capillary_decay@1

Steady pressure and collected mass give resistance independently of the optical pressure decay. At 64 mm total length, the graph gives about 9.6 × 10³ Pa s/µL by steady flow and 6.8 × 10³ by decay time divided by static compliance. Journal Figs. 7 and 11(a–c) and Discussion. The preprint shows the same capillary experiment in Fig. 10. [Coughlin et al. (2026)](https://doi.org/10.1115/1.4071497)

- **Evidence role** descriptive

Fig. 11(b) gives means and SD for n = 5. At 64 mm the SDs read about 1.6 and 2.2 × 10³ Pa s/µL, respectively. Approximate reading precision is 0.2 × 10³. The 14-pump calibration averages are separate.

The optical estimate is about 29% lower for the two capillaries in series. It is closer to the authors’ smooth-tube prediction. The discrepancy alone cannot identify which measurement or assumption accounts for the difference. [Dataset manifest](../checks/data/tube_observations.json) · [Comparison verdict](../PROGRESS.md#fr67-dynamic)

### gong2012_parallel_membranes@1

For one, three and six parallel pumps the fitted times are 22, 62 and 121 s. Two of three collected volumes at 0.5, 1 and 2 min determined the time constant. The third checked it. The pressure gauge added compliance, so the direct pressure readings were unreliable. Methods around Fig. 4 and Eqs. 7–9, Fig. 8(a–b), deionized water. [Gong et al. (2012)](https://doi.org/10.1063/1.4762851)

- **Evidence role** descriptive

Fig. 8 gives no replicate counts or uncertainties for the individual time constants. Compliance comes from the membrane properties and geometry.

At fixed resistance and identical compliance per pump, scaling the single-pump time gives 66 and 132 s. The reported resistance uses the fitted time, so multiplying it back by compliance would reuse the measurement. [Dataset manifest](../checks/data/tube_observations.json) · [Comparison verdict](../PROGRESS.md#fr67-dynamic)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
