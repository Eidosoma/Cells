<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Pressure work with a moving rest volume

At a compliant node, midpoint pressure work plus exterior, active and rest-volume work equals the elastic energy change plus wall heat. Summing over nodes adds the liquid heat. A fixed linear compliance makes the static pressure–volume relation affine. For a wall between two prescribed pressures, the original loads determine the trial storage rate and can rule out a step by depletion.

With fixed loading, the midpoint step contracts displacement from equilibrium by a factor (2τ − h)/(2τ + h). A step longer than 2τ crosses the equilibrium from either side. For one pressure port and one wall, the original pressures and rest volumes give a direct test of strict positivity before rounding the rate.

Over a closed storage cycle the elastic increments cancel. For a single wall with fixed compliance C and drag η, τ = C(R + η) implies τ/C ≥ R. A second distinct resistance determines C from the change in τ. The signed ratio of final to initial departures from equilibrium determines the time constant of a midpoint step, even after crossing equilibrium. Two loads predict a third. With identical chambers discharging equally into one outlet, the time constant is affine in the chamber count.

For a single exponential, the time to reach a fixed fraction of the peak is independent of peak height. If some injected volume has already drained, dividing the full injection by the elastic pressure rise overestimates compliance.

During continuous discharge, time to a fixed fraction f equals −log(f) times an intermediate relaxation time. Nonnegative added drag cannot shorten the time below −log(f) RC. Under constant coefficients the time is affine in outlet length, or in standpipe area when only storage varies. Observation intervals bound how closely one line can describe a series. For n equal midpoint steps the apparent exponential decay rate is high. Its relative excess lies strictly between x²/3 and x²/(3(1−x²)) for x = h/(2τ) in (0, 1).

For two compliant chambers connected by conductance k, let U and V be their signed inflows at zero wall rates. If the other conductances to fixed ports sum to g and d and wall impedances are z and w, the rate determinant is D = (1 + gz)(1 + dw) + kz(1 + dw) + kw(1 + gz) > 0. The first rate is ((1 + (d + k)w)U + kwV)/D. Exchanging the two chambers gives the second.

## Assumptions

- One step lasts h > 0 and takes volume V to V + hu at storage rate u. Compliance C > 0, drag η ≥ 0 and pressure loads are fixed during the step. An accepted step must keep the volume positive. The two-port test checks this condition before acceptance.
- Elastic energy is (V − R)²/(2C). Rest-volume work is minus the mean elastic pressure times the change in R. The wall pressure increases with u with slope η + h/(2C).
- Rigid nodes have zero storage rate and zero wall terms. The ledger covers mechanical energy. Chemical work and changes in compliance require separate accounting.
- For relaxation alone, fix rest volume, load and effective port pressure. One wall sees a conductance g > 0 with τ = C(1/g + η). The comparison with a continuous exponential is a numerical diagnostic.
- The one-port sign test has a single edge with positive conductance and no other injection. It permits different rest volumes at the start and end of the step.
- The two loads share the same positive compliance and nonnegative wall drag. The closed work sum requires the same initial and final elastic energy and a work balance for every step.
- Each load starts away from equilibrium. The step length is positive. Parallel chambers have the same pressure, share outlet flow equally and retain the same compliance and local drag.
- For the capillary comparison assume a common resistance per unit length, a common wall and a single exponential decay of excess pressure after pumping stops. The fraction f of the initial peak is positive (0.37 for a 63% drop). A common added resistance can be included with the drag. For the storage estimate assume a constant compliance, an initially relaxed chamber, a positive elastic pressure rise and positive outflow during filling.
- Allow continuous positive excess pressure, differentiable inside the observed interval with p′ = −p/τ and τ > 0. The endpoint ratio f lies strictly between 0 and 1. The lower bound assumes τ = C(R + η) with C and R fixed positive and η nonnegative at every time.
- For an affine series, one factor in RC is fixed and the other is a positive slope times the geometry variable plus a nonnegative offset. Use length or squared standpipe diameter and the same pressure fraction throughout a series. Treat each printed interval separately, widening both time limits by the same allowance. No probability model is imposed.
- The [decay estimate](../docs/EXAMPLES.md#tube-certificate) uses constant positive τ, a fixed equilibrium and a ratio of two nonzero endpoint displacements over n ≥ 1 equal steps. The endpoints follow the exact discrete rule.
- Both storage coefficients are positive. The two wall pressure increments are z times the first rate and w times the second, with z and w strictly positive. External conductances and the link conductance are nonnegative. Port pressures and loads are fixed for one step.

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
- [CellsProofs.Tissue.TubeCycle.closed_work](../CellsProofs/Tissue/TubeCycle.lean#L88)
- [CellsProofs.Tissue.TubeCycle.drag_floor](../CellsProofs/Tissue/TubeCycle.lean#L116)
- [CellsProofs.Tissue.TubeCycle.two_loads](../CellsProofs/Tissue/TubeCycle.lean#L124)
- [CellsProofs.Tissue.TubeCycle.recover_time](../CellsProofs/Tissue/TubeCycle.lean#L179)
- [CellsProofs.Tissue.TubeCycle.three_loads](../CellsProofs/Tissue/TubeCycle.lean#L192)
- [CellsProofs.Tissue.TubeCycle.parallel_time](../CellsProofs/Tissue/TubeCycle.lean#L201)
- [CellsProofs.Tissue.TubeCycle.parallel_residual](../CellsProofs/Tissue/TubeCycle.lean#L209)
- [CellsProofs.Tissue.TubeCycle.time_interval](../CellsProofs/Tissue/TubeCycle.lean#L219)
- [CellsProofs.Tissue.TubeCycle.length_residual](../CellsProofs/Tissue/TubeCycle.lean#L238)
- [CellsProofs.Tissue.TubeCycle.pressure_fraction](../CellsProofs/Tissue/TubeCycle.lean#L248)
- [CellsProofs.Tissue.TubeCycle.pulse_storage](../CellsProofs/Tissue/TubeCycle.lean#L264)
- [CellsProofs.Tissue.TubeReadout.crossing](../CellsProofs/Tissue/TubeReadout.lean#L26)
- [CellsProofs.Tissue.TubeReadout.crossing_floor](../CellsProofs/Tissue/TubeReadout.lean#L49)
- [CellsProofs.Tissue.TubeReadout.affine_crossing](../CellsProofs/Tissue/TubeReadout.lean#L66)
- [CellsProofs.Tissue.TubeReadout.meets_iff](../CellsProofs/Tissue/TubeReadout.lean#L97)
- [CellsProofs.Tissue.TubeReadout.chord_allowance](../CellsProofs/Tissue/TubeReadout.lean#L120)
- [CellsProofs.Tissue.TubeReadout.ratio_allowance](../CellsProofs/Tissue/TubeReadout.lean#L133)
- [CellsProofs.Tissue.TubeDecay.remainder](../CellsProofs/Tissue/TubeDecay.lean#L21)
- [CellsProofs.Tissue.TubeDecay.rate_bias](../CellsProofs/Tissue/TubeDecay.lean#L57)
- [CellsProofs.Tissue.TubeDecay.endpoint_rate](../CellsProofs/Tissue/TubeDecay.lean#L74)
- [CellsProofs.Tissue.TubeNetwork.paired_rates](../CellsProofs/Tissue/TubeNetwork.lean#L228)
- [CellsProofs.Tissue.TubeNetwork.paired_bridge](../CellsProofs/Tissue/TubeNetwork.lean#L244)

Proof sources [Local wall identity and network sum](https://github.com/Eidosoma/Cells/blob/01fa72152ac68ed3e4cb1cef4c7e5faed5f2bc09/lean/CellsProofs/Tissue/TubeNetwork.lean#L109) · [Local two-port rate and depletion example](https://github.com/Eidosoma/Cells/blob/11710d39cc0226357f6ea2c254c2168b27554ba9/lean/CellsProofs/Tissue/TubeNetwork.lean#L139) · [Imported Mathlib sum_add_distrib via to_additive](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Basic.lean#L268) · [Local constant-load relaxation and crossing threshold](https://github.com/Eidosoma/Cells/blob/8230853dd7ce37ddb0844e523bc04caae826e90f/lean/CellsProofs/Tissue/TubeNetwork.lean#L169) · [Imported Mathlib mul_div_cancel_left₀](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/GroupWithZero/Defs.lean#L186) · [Imported Mathlib lt_div_iff₀ and div_lt_iff₀](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L1076) · [Local one-port depletion test with changing rest volume](https://github.com/Eidosoma/Cells/blob/a7f5e73173a20f9d0d75d0a0cd2d73bab773140f/lean/CellsProofs/Tissue/TubeNetwork.lean#L208) · [Imported Mathlib mul_pos_iff_of_pos_left](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L43) · [Local proof of closed work and two-load relaxation](https://github.com/Eidosoma/Cells/blob/3c465b0cffc4684d7f770d09139bd2ce213b094e/lean/CellsProofs/Tissue/TubeCycle.lean#L87) · [Imported Mathlib Finset.sum_range_sub for the energy increments](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Basic.lean#L863) · [Local proof of time recovery and extrapolation across loads and chamber counts](https://github.com/Eidosoma/Cells/blob/c29b1515b3644dd5ae8dd67e413910bd7f338dba/lean/CellsProofs/Tissue/TubeCycle.lean#L178) · [Local inversion of the midpoint multiplier already proved for a single wall](https://github.com/Eidosoma/Cells/blob/c29b1515b3644dd5ae8dd67e413910bd7f338dba/lean/CellsProofs/Tissue/TubeNetwork.lean#L185) · [Imported Mathlib div_eq_iff for nonzero denominators](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/GroupWithZero/Units/Basic.lean#L299) · [Local error bound for the 1:2:4 length comparison](https://github.com/Eidosoma/Cells/blob/4c5f801a3b3e58825c4fc7b51380fe8a6c85b22e/lean/CellsProofs/Tissue/TubeCycle.lean#L237) · [Imported Mathlib Real.log_exp for the time at a fixed pressure fraction](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L70) · [Imported Mathlib Real.exp_log for positive fractions](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L54) · [Local proof of the pressure readout and the storage correction](https://github.com/Eidosoma/Cells/blob/47b6b4ccbfcf756069c7a15ad608b75c524724f5/lean/CellsProofs/Tissue/TubeCycle.lean#L248) · [Local discharge, interval and minimum timing allowance proofs](https://github.com/Eidosoma/Cells/blob/e20a60a42fe5e454fc6e455527e9cd1bad4af86c/lean/CellsProofs/Tissue/TubeReadout.lean#L26) · [Imported Mathlib exists_hasDerivAt_eq_slope for the log-pressure crossing](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/MeanValue.lean#L118) · [Imported Mathlib HasDerivAt.log for positive pressure](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Deriv.lean#L106) · [Imported Mathlib Real.log_mul to remove the starting pressure](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L125) · [Imported Mathlib Real.log_neg for a fraction below one](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L180) · [Imported Mathlib intermediate_value_Icc for a line crossing an observation interval](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Topology/Order/IntermediateValue.lean#L472) · [Imported Mathlib mul_le_mul_of_nonneg_left for the timing bounds](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Defs.lean#L196) · [Mathlib Cauchy mean value theorem, specialized to the log decrement remainder and the cubic](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/MeanValue.lean#L79-L90) · [Mathlib Real.log_pow, imported to compare pressure endpoints across repeated equal steps](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L270) · [Local finite-step decay bounds](https://github.com/Eidosoma/Cells/blob/fb470247080822db03ad8a0eac927acaad89e33e/lean/CellsProofs/Tissue/TubeDecay.lean#L21-L86) · [Local elimination of the two midpoint wall equations and the five-edge example](https://github.com/Eidosoma/Cells/blob/ba41b57aff7fed6fe81bb7e399345b2888d49c74/lean/CellsProofs/Tissue/TubeNetwork.lean#L223-L250) · [Mathlib Matrix.det_fin_two, the same two-row determinant proved locally here by elimination](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/LinearAlgebra/Matrix/Determinant/Basic.lean#L807-L815)

Uses [Pressure solvability, unique edge flows and liquid power](tube-pressure-flow.md)

## Numerical comparison

**Checked.** The [v1 CPU replay](../PROGRESS.md#fr67-host) passed 166/166 wall, endpoint and load cases, including [depletion](../PROGRESS.md#fr67-wall-endpoints) and [three-load predictions](../PROGRESS.md#fr67-cycle). With two moving rest volumes, the [bridge](../PROGRESS.md#fr67-paired) gave −0.5 and +1.75 pL/s in all 48 layouts. The checks score each signed work and heat term separately. The [bench controls](../docs/CPU_REPLAYS.md#tube-bench) include a static wall and eight simulated decays with independently computed discrete endpoints. Experimental wall heat remains unmeasured.

**Engine**

[Quadratic terms](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L47-L55) · [Circular conductance and midpoint loads](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L63-L128) · [Pressure references, discharges and power](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L194-L315) · [Wall bounds and work](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L317-L418) · [Sparse factor and solve](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/numerics/sparse_cholesky.py#L782-L849) · [Typed pools, transfers and gross debits](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_transport.py#L17-L169) · [Layer fluxes, local reaction and settlement](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_transport.py#L172-L352) · [Pressure solvability](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubePressure.lean) · [Flow and wall laws](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeNetwork.lean) · [Volume certificate](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeCertificate.lean) · [Sealed component](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeSealed.lean) · [Cycle work and storage](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeCycle.lean) · [Layers and donor reserves](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeTransport.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/checks/tube_network.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/PROGRESS.md#fr67-host)

[Tested engine d4864f5df8b9](https://github.com/Eidosoma/Cells/commit/d4864f5df8b96d951b44bfe92ceb71ae05906585) · [Evidence checkpoint c949f6eaf5a2](https://github.com/Eidosoma/Cells/commit/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de)

**Engine**

[Quadratic terms](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L47-L55) · [Circular conductance and midpoint loads](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L63-L128) · [Pressure references, discharges and power](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L194-L315) · [Wall bounds and work](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L317-L418) · [Sparse factor and solve](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/numerics/sparse_cholesky.py#L782-L849) · [Typed pools, transfers and gross debits](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_transport.py#L17-L169) · [Layer fluxes, local reaction and settlement](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_transport.py#L172-L352) · [Published scales](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/checks/data/tube_observations.json) · [Reference arithmetic](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/checks/tube_network.py#L1218-L1336) · [Rate interval](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeCertificate.lean) · [Static solution](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeSealed.lean) · [Decay rate](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeDecay.lean) · [Opposing transfers](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeObserved.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/checks/tube_bench.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/PROGRESS.md#fr67-host)

[Tested engine d4864f5df8b9](https://github.com/Eidosoma/Cells/commit/d4864f5df8b96d951b44bfe92ceb71ae05906585) · [Evidence checkpoint c949f6eaf5a2](https://github.com/Eidosoma/Cells/commit/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de)

## Biological evidence

**Open.** Liquid volume, pressure, rest volume, applied load and heat over one common interval. The drainage series measure time to a fixed fraction of initial pressure or head.

- [Increasing transmural pressure increases stored liquid volume over a low-pressure interval.](../WET_LAB_EVIDENCE.md#pair-tube-static-compliance) · Supported by both studies
- [With negligible wall drag, independently measured hydraulic resistance and static compliance predict the decay time after pumping stops.](../WET_LAB_EVIDENCE.md#pair-tube-pressure-decay) · Comparison unresolved
- [At fixed bore and storage within each apparatus, a longer outlet increases the time to the same fractional pressure drop.](../WET_LAB_EVIDENCE.md#pair-tube-outlet-length) · Supported by both studies

Static measurements support positive local compliance. Within the individual series, two outlet lengths predict 7.6 s at 200 mm (observed about 7.7 s), and two pump counts predict 122 s for six pumps (observed 121 s). Standpipe drainage also slows with outlet length, but one line needs an extra 10.45 s on each side of the printed intervals. Resistance estimates disagree at 64 mm in a separate experiment. A second independent resistance and compliance calibration followed by free decay, and full work and heat closure, remain open.

**Unit** Pa, pL and fJ in the model. Bench times in s or min at the stated geometry.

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

### sherwood2019_vinyl@1

Five to seven pressure steps per length gave 1.06 nL/(mmHg·mm) of compliance per unit length by flow integration and 1.03 by fitting the pressure response. Fig. 2A–D and §§3.1–3.2, in vitro model eye. [Sherwood et al. (2019)](https://doi.org/10.3389/fbioe.2019.00276)

- **Evidence role** descriptive

The regression slopes have 95% intervals [1.04, 1.07] and [1.01, 1.04]. The two methods share the driven steps.

The volume calculation subtracts modeled outflow. These slopes compare methods on common data. They cannot independently predict a free discharge. [Dataset manifest](../checks/data/tube_observations.json) · [Comparison verdict](../PROGRESS.md#fr67-cycle-evidence)

### beyer2014_capillary_lengths@1

The apparatus uses 10 mm of flexible silicone tubing. For each capillary length, four normalized pressure curves nearly coincide. The marked times for a 63% drop are about 1.9, 3.8 and 7.7 s. Figure 3 and the Results label the bursts in nL. One Methods sentence gives µL. The length comparison uses only the normalized times and capillary lengths. System characterization and Fig. 3, marked 63% pressure drops. [Beyer et al. (2014)](https://doi.org/10.1177/1932296813516957)

- **Evidence role** descriptive

Each curve is the median of three repeats. The paper supplies no uncertainty for the three vertical markers. An allowance of 0.2 s is about two pixels on the 0–60 s figure, a reading sensitivity only.

Assuming resistance varies affinely with length at common bore, viscosity, compliance and drag, the first two times predict 7.6 s at 200 mm. This retrospective comparison cannot separate common resistance from wall drag or test an independently calibrated absolute time. [Dataset manifest](../checks/data/tube_observations.json) · [Comparison verdict](../PROGRESS.md#fr67-cycle-evidence)

### francesio1993_standpipe@1

At about 23 °C the head half-time rose from 3.24 to 18.83 min across six outlet lengths. A second series at about 24 °C varied standpipe diameter with a 120 cm outlet. Both tables list 18.83 min at their common nominal geometry. Treat them as two series from one study. Tables 2 and 3, pp. 195 and 197, Figs. 4–7. The early pages and archive give 1993. Later running headers say 1992. [Francesio (1993)](https://www.aifmantova.it/biblioteca/pubblicazioni/1993-4-Francesio-M-Svuotamento-serbatoio-acqua.pdf#page=7)

- **Evidence role** descriptive

The calculation varies the printed ± values independently. No coverage probability, repeat count or covariance for these intervals is assumed. The 18.84 min time constant in §3 is a different quantity for an 80 cm outlet.

A line with nonnegative slope and intercept requires widening each printed time interval on both sides. The minimum common allowance is about 10.45 s for length and 5.81 s for squared diameter. These are retrospective sensitivity calculations. No independent steady resistance or wall heat was measured. [Dataset manifest](../checks/data/tube_observations.json) · [Comparison verdict](../PROGRESS.md#fr67-readouts)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
