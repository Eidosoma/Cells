<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Pressure solvability, unique edge flows and liquid power

For linear midpoint walls a pressure solution exists exactly when each component with no pressure port or compliant wall has zero net injection. Pressures are unique exactly when every component has a port or a wall. Otherwise only the pressure origin of each floating component is free. Edge discharges, wall rates and pressure-port flows remain unique.

Total storage rate equals net port inflow. Pressure power left after storage equals the nonnegative sum of Q²/g over edges. In the five-edge bridge it splits into steady through-flow and a term proportional to the square of the storage rate.

With fixed relative conductances, a cycle that restores storage has zero integrated flow on every edge under the stated boundary conditions. Changing the conductance split between two equal-pressure ports can move liquid over a cycle.

For a standpipe of area S feeding a linear conductor of area A, length L and hydraulic conductivity K, the product RC equals (S/A)(L/K). The sum of positive wall rate corrections is bounded by the positive residual sum on the component. Negation gives the lower bound. With one wall and no pressure port the exact rate is the total prescribed injection. With zero injection at every node of that component, the wall stays at its original volume, its pressure equals its load and every internal discharge vanishes.

In a component with no imposed injections, every pressure lies between the lowest and highest local port, gauge and reduced wall pressures. Given an enclosure [lo, hi] for the true wall rate, a positive lower endpoint volume guarantees a positive final volume. For reported rate r and step h the error in volume before storage is at most h max(|lo − r|, |hi − r|). Add the final rounding allowance to bound the stored error.

## Assumptions

- The finite graph may contain parallel edges and isolated nodes. Each edge has conductance g > 0 and carries Q = g times the tail-to-head pressure drop. The positive quadratic form concerns pressure changes with all pressure ports held fixed.
- Each free node has a fixed injection. A rigid node has zero storage. A wall stores at rate k times pressure above a fixed load, with k = 1/(η + h/(2C)) for positive step h and compliance C and nonnegative drag η. Solvability of the linear equations leaves positive final volumes and floating-point resolution to separate checks.
- The more general edge-flow uniqueness proof compares two existing solutions with the same imposed pressure or the same injected flow at each node. Each pressure difference times the corresponding storage-rate difference is nonnegative.
- Only the circular-tube specialization assumes fully developed, Newtonian laminar flow with a parabolic profile. Integrating speed over area gives g = 10¹⁵πr⁴/(8μL) pL/(Pa s) with SI radius, viscosity and length. For positive mean speed the Darcy friction factor times Reynolds number is 64.
- The bridge has conductances 2, 3, 1, 1 and 4 pL/(Pa s) on AB, AC, CB, BD and CD. A and D are pressure ports. B stores liquid and C is rigid. Neither interior node has a separate injection.
- All edges share one time-dependent factor multiplying fixed positive conductances. At each node the integrated injection vanishes or the factor-weighted pressure integral equals a common reference. Each node returns to its initial storage.
- For the standpipe only, use a fixed outlet reference, positive water head H and weight per volume w. Excess pressure is wH, storage per unit pressure is S/w, and steady discharge is KAH/L. All dimensions and K are positive.
- For the [rate enclosure](../docs/EXAMPLES.md#tube-certificate), the approximate pressure honors every pin. Recompute residuals at the original loads over a closed set of nodes, taking the pin residual as zero. For the exact sum, only the distinguished wall may have a nonzero storage coefficient. The isolated wall witness has zero injection and zero drag.
- The one-wall static result requires a closed component with no pressure port, one strictly positive storage coefficient and zero injection at every node. Other components can be driven. A zero sum of nonzero injections alone permits internal flow.
- For the [pressure limits](../docs/EXAMPLES.md#tube-bounds), include every edge incident to the component. Fix a gauge in each floating component. Conductances are positive, wall weights are nonnegative and the free nodes in the component have zero applied injection. Other components may be driven.
- For the volume bound, start at V pL, use h > 0 seconds and express rates in pL/s with a positive sign for filling. Require V + h lo > 0. To certify a relative tolerance, compare the propagated error to that tolerance times max(V, V + hr). Bound rounding of the stored result separately.

## Lean proof

**Proved**

- [CellsProofs.Tissue.TubeNetwork.volume_rate](../CellsProofs/Tissue/TubeNetwork.lean#L28)
- [CellsProofs.Tissue.TubeNetwork.pressure_power](../CellsProofs/Tissue/TubeNetwork.lean#L35)
- [CellsProofs.Tissue.TubeNetwork.liquid_dissipation](../CellsProofs/Tissue/TubeNetwork.lean#L44)
- [CellsProofs.Tissue.TubeNetwork.discharge_unique](../CellsProofs/Tissue/TubeNetwork.lean#L52)
- [CellsProofs.Tissue.TubeNetwork.shift_invariant](../CellsProofs/Tissue/TubeNetwork.lean#L86)
- [CellsProofs.Tissue.TubeTransport.profile_integral](../CellsProofs/Tissue/TubeTransport.lean#L20)
- [CellsProofs.Tissue.TubeTransport.tube_discharge](../CellsProofs/Tissue/TubeTransport.lean#L31)
- [CellsProofs.Tissue.TubeTransport.darcy_reynolds](../CellsProofs/Tissue/TubeTransport.lean#L44)
- [CellsProofs.Tissue.TubeNetwork.bridge_reduction](../CellsProofs/Tissue/TubeNetwork.lean#L160)
- [CellsProofs.Tissue.TubeNetwork.bridge_heat](../CellsProofs/Tissue/TubeNetwork.lean#L196)
- [CellsProofs.Tissue.TubePressure.system_apply](../CellsProofs/Tissue/TubePressure.lean#L71)
- [CellsProofs.Tissue.TubePressure.closed_outflow](../CellsProofs/Tissue/TubePressure.lean#L85)
- [CellsProofs.Tissue.TubePressure.pressure_form](../CellsProofs/Tissue/TubePressure.lean#L95)
- [CellsProofs.Tissue.TubePressure.kernel_iff](../CellsProofs/Tissue/TubePressure.lean#L127)
- [CellsProofs.Tissue.TubePressure.injective_iff_anchored](../CellsProofs/Tissue/TubePressure.lean#L147)
- [CellsProofs.Tissue.TubePressure.linear_equations](../CellsProofs/Tissue/TubePressure.lean#L191)
- [CellsProofs.Tissue.TubePressure.restore_gauge](../CellsProofs/Tissue/TubePressure.lean#L204)
- [CellsProofs.Tissue.TubePressure.pressure_exists_iff](../CellsProofs/Tissue/TubePressure.lean#L229)
- [CellsProofs.Tissue.TubePressure.anchored_form_pos](../CellsProofs/Tissue/TubePressure.lean#L257)
- [CellsProofs.Tissue.TubePressure.unique_pressure_iff](../CellsProofs/Tissue/TubePressure.lean#L268)
- [CellsProofs.Tissue.TubePressure.flow_independent](../CellsProofs/Tissue/TubePressure.lean#L285)
- [CellsProofs.Tissue.TubePressure.node_balance](../CellsProofs/Tissue/TubePressure.lean#L310)
- [CellsProofs.Tissue.TubePressure.wall_reduction](../CellsProofs/Tissue/TubePressure.lean#L327)
- [CellsProofs.Tissue.TubeCycle.total_balance](../CellsProofs/Tissue/TubeCycle.lean#L31)
- [CellsProofs.Tissue.TubeCycle.total_flow](../CellsProofs/Tissue/TubeCycle.lean#L45)
- [CellsProofs.Tissue.TubeCycle.no_net_liquid](../CellsProofs/Tissue/TubeCycle.lean#L58)
- [CellsProofs.Tissue.TubeCycle.liquid_floor](../CellsProofs/Tissue/TubeCycle.lean#L77)
- [CellsProofs.Tissue.TubeCycle.port_split](../CellsProofs/Tissue/TubeCycle.lean#L98)
- [CellsProofs.Tissue.TubeCycle.switched_volume](../CellsProofs/Tissue/TubeCycle.lean#L109)
- [CellsProofs.Tissue.TubeReadout.standpipe](../CellsProofs/Tissue/TubeReadout.lean#L85)
- [CellsProofs.Tissue.TubeCertificate.cut](../CellsProofs/Tissue/TubeCertificate.lean#L22)
- [CellsProofs.Tissue.TubeCertificate.positive](../CellsProofs/Tissue/TubeCertificate.lean#L38)
- [CellsProofs.Tissue.TubeCertificate.enclosure](../CellsProofs/Tissue/TubeCertificate.lean#L64)
- [CellsProofs.Tissue.TubeCertificate.sole_wall](../CellsProofs/Tissue/TubeCertificate.lean#L103)
- [CellsProofs.Tissue.TubeCertificate.sealed_test](../CellsProofs/Tissue/TubeCertificate.lean#L119)
- [CellsProofs.Tissue.TubeCertificate.sealed_witness](../CellsProofs/Tissue/TubeCertificate.lean#L136)
- [CellsProofs.Tissue.TubeSealed.anchor](../CellsProofs/Tissue/TubeSealed.lean#L20)
- [CellsProofs.Tissue.TubeSealed.no_circulation](../CellsProofs/Tissue/TubeSealed.lean#L33)
- [CellsProofs.Tissue.TubeSealed.quiescent](../CellsProofs/Tissue/TubeSealed.lean#L59)
- [CellsProofs.Tissue.TubeBounds.ceiling](../CellsProofs/Tissue/TubeBounds.lean#L27)
- [CellsProofs.Tissue.TubeBounds.passive_range](../CellsProofs/Tissue/TubeBounds.lean#L87)
- [CellsProofs.Tissue.TubeBounds.end_bound](../CellsProofs/Tissue/TubeBounds.lean#L130)
- [CellsProofs.Tissue.TubeBounds.stored_bound](../CellsProofs/Tissue/TubeBounds.lean#L148)
- [CellsProofs.Tissue.TubeBounds.long_step_volume](../CellsProofs/Tissue/TubeBounds.lean#L170)
- [CellsProofs.Tissue.TubeBounds.long_step_decision](../CellsProofs/Tissue/TubeBounds.lean#L189)

Proof sources [Cells face power specialized to hydraulic ports](https://github.com/Eidosoma/Cells/blob/01fa72152ac68ed3e4cb1cef4c7e5faed5f2bc09/lean/CellsProofs/Tissue/ReservoirFaceBalance.lean#L91) · [Imported Mathlib sum_eq_zero_iff_of_nonneg via to_additive](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Group/Finset.lean#L145) · [Imported Mathlib fundamental theorem for the radial profile](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/MeasureTheory/Integral/IntervalIntegral/FundThmCalculus.lean#L1134) · [Local hydraulic balance and uniqueness proof](https://github.com/Eidosoma/Cells/blob/01fa72152ac68ed3e4cb1cef4c7e5faed5f2bc09/lean/CellsProofs/Tissue/TubeNetwork.lean#L28) · [Local two-loop reduction and heat split](https://github.com/Eidosoma/Cells/blob/8230853dd7ce37ddb0844e523bc04caae826e90f/lean/CellsProofs/Tissue/TubeNetwork.lean#L160) · [Imported Mathlib LinearMap.surjective_of_injective for the anchored finite-dimensional system](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/LinearAlgebra/FiniteDimensional/Basic.lean#L276) · [Imported Mathlib Finset.strongInductionOn for successively fixing references](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Finset/Card.lean#L746) · [Imported Mathlib Finset.erase_ssubset to decrease the number of free nodes](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Finset/Basic.lean#L173) · [Local component compatibility proof using the signed face-power identity](https://github.com/Eidosoma/Cells/blob/b98c7a26b686da99a5a6c6472ab0aa8ecb80c40a/lean/CellsProofs/Tissue/TubePressure.lean#L229) · [Local proof of gauge-independent flows and storage](https://github.com/Eidosoma/Cells/blob/b98c7a26b686da99a5a6c6472ab0aa8ecb80c40a/lean/CellsProofs/Tissue/TubePressure.lean#L285) · [Local proof of integrated node balances, flow and switched ports](https://github.com/Eidosoma/Cells/blob/3c465b0cffc4684d7f770d09139bd2ce213b094e/lean/CellsProofs/Tissue/TubeCycle.lean#L30) · [Imported Mathlib Finset.sum_comm for time and node sums](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Sigma.lean#L117) · [Imported Mathlib Finset.mul_sum for integrated conductance](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Ring/Finset.lean#L51) · [Imported Mathlib Finset.sq_sum_div_le_sum_sq_div for dissipation](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Ring/Finset.lean#L218) · [Local cancellation of initial head and water weight in the standpipe time constant](https://github.com/Eidosoma/Cells/blob/e20a60a42fe5e454fc6e455527e9cd1bad4af86c/lean/CellsProofs/Tissue/TubeReadout.lean#L85) · [Local specialization of face_power to the positive pressure error set and the sole-wall identity](https://github.com/Eidosoma/Cells/blob/fb470247080822db03ad8a0eac927acaad89e33e/lean/CellsProofs/Tissue/TubeCertificate.lean#L22-L115) · [Mathlib Finset.single_le_sum, imported to bound one correction by the sum of positive parts](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Group/Finset.lean#L161-L163) · [Mathlib Finset.sum_eq_single_of_mem, imported with only one storage term](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Basic.lean#L302-L305) · [Local proof of the anchor pressure, zero circulation and static volume](https://github.com/Eidosoma/Cells/blob/ba41b57aff7fed6fe81bb7e399345b2888d49c74/lean/CellsProofs/Tissue/TubeSealed.lean#L20-L73) · [Mathlib Finset.sum_eq_zero_iff_of_nonneg, imported for each nonnegative edge power](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Group/Finset.lean#L145-L151) · [Mathlib Finset.sum_eq_zero_iff_of_nonpos, imported to show every excess node has zero net outflow](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Group/Finset.lean#L156-L159) · [Local proof of the pressure limits and volume bound from the rate enclosure](https://github.com/Eidosoma/Cells/blob/58537a1e49b563e07e14ac5cefc92201a8e30c56/lean/CellsProofs/Tissue/TubeBounds.lean#L27-L165) · [Midpoint wall relaxation identity imported from the local network proof](https://github.com/Eidosoma/Cells/blob/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa/lean/CellsProofs/Tissue/TubeNetwork.lean#L169-L181) · [Local specialization to a long step with a small pressure difference](https://github.com/Eidosoma/Cells/blob/58537a1e49b563e07e14ac5cefc92201a8e30c56/lean/CellsProofs/Tissue/TubeBounds.lean#L170-L197)

Uses [Signed face transfers close each voxel and finite reservoirs dissipate energy](reservoir-face-balance.md)

## Numerical comparison

**Failed.** The [D614 wall check](../PROGRESS.md#d614-wall) passed 20/24 CPU cases. All 12 pressure tests and eight long-step controls passed. In four synthetic cases a pressure difference of ±2⁻⁴⁴ Pa vanished at a 1024 Pa offset. A zero rate met the absolute tolerance but missed the final volume by about 0.00379 pL after 10¹² s. The energy residual was zero.

The [v1 CPU replay](../PROGRESS.md#fr67-host) passed 106/106 checks of conductance, reference pressures, work and flow. These include the [disconnected network](../PROGRESS.md#fr67-pressure-existence), [five-edge bridge](../PROGRESS.md#fr67-bridge) and both edge orientations. The [sealed check](../PROGRESS.md#fr67-sealed) went from 8/12 on the submitted solver to 12/12. At 58.7 mL, rounding the pressure gave a loose bound on the rate. The host now uses the exact zero rate only after checking the static conditions. A pressure port, second wall, applied injection and exact depletion remain separate controls.

**Engine**

[Wall load and midpoint storage coefficient](https://github.com/Eidosoma/Cells/blob/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa/src/cells/models/tube_network.py#L90-L132) · [Component pressures and signed flows](https://github.com/Eidosoma/Cells/blob/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa/src/cells/models/tube_network.py#L225-L319) · [Positivity and rate certification at the original loads](https://github.com/Eidosoma/Cells/blob/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa/src/cells/models/tube_network.py#L321-L374) · [Stored volume and work](https://github.com/Eidosoma/Cells/blob/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa/src/cells/models/tube_network.py#L380-L422) · [Passive pressure limits, endpoint propagation and long-step example](https://github.com/Eidosoma/Cells/blob/c78d68134a6661e78ad58fd8a38abea339b438f0/lean/CellsProofs/Tissue/TubeBounds.lean) · [Residual bounds on the exact rate](https://github.com/Eidosoma/Cells/blob/c78d68134a6661e78ad58fd8a38abea339b438f0/lean/CellsProofs/Tissue/TubeCertificate.lean#L64-L99) · [D614 CPU command and refusal rule](https://github.com/Eidosoma/Cells/blob/c78d68134a6661e78ad58fd8a38abea339b438f0/lean/docs/CPU_REPLAYS.md#d614-wall) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/c78d68134a6661e78ad58fd8a38abea339b438f0/lean/checks/tube_network.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/c78d68134a6661e78ad58fd8a38abea339b438f0/lean/PROGRESS.md#d614-wall)

[Tested engine d040b9ea7e9e](https://github.com/Eidosoma/Cells/commit/d040b9ea7e9ebaf9fcc5efc6faf9c044f05e0daa) · [Evidence checkpoint c78d68134a66](https://github.com/Eidosoma/Cells/commit/c78d68134a6661e78ad58fd8a38abea339b438f0)

**Engine**

[Quadratic terms](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L47-L55) · [Circular conductance and midpoint loads](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L63-L128) · [Pressure references, discharges and power](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L194-L315) · [Wall bounds and work](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L317-L418) · [Sparse factor and solve](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/numerics/sparse_cholesky.py#L782-L849) · [Typed pools, transfers and gross debits](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_transport.py#L17-L169) · [Layer fluxes, local reaction and settlement](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_transport.py#L172-L352) · [Pressure solvability](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubePressure.lean) · [Flow and wall laws](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeNetwork.lean) · [Volume certificate](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeCertificate.lean) · [Sealed component](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeSealed.lean) · [Cycle work and storage](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeCycle.lean) · [Layers and donor reserves](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeTransport.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/checks/tube_network.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/PROGRESS.md#fr67-host)

[Tested engine d4864f5df8b9](https://github.com/Eidosoma/Cells/commit/d4864f5df8b96d951b44bfe92ceb71ae05906585) · [Evidence checkpoint c949f6eaf5a2](https://github.com/Eidosoma/Cells/commit/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de)

**Engine**

[Quadratic terms](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L47-L55) · [Circular conductance and midpoint loads](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L63-L128) · [Pressure references, discharges and power](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L194-L315) · [Wall bounds and work](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_network.py#L317-L418) · [Sparse factor and solve](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/numerics/sparse_cholesky.py#L782-L849) · [Typed pools, transfers and gross debits](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_transport.py#L17-L169) · [Layer fluxes, local reaction and settlement](https://github.com/Eidosoma/Cells/blob/d4864f5df8b96d951b44bfe92ceb71ae05906585/src/cells/models/tube_transport.py#L172-L352) · [Published scales](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/checks/data/tube_observations.json) · [Reference arithmetic](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/checks/tube_network.py#L1218-L1336) · [Rate interval](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeCertificate.lean) · [Static solution](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeSealed.lean) · [Decay rate](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeDecay.lean) · [Opposing transfers](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/CellsProofs/Tissue/TubeObserved.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/checks/tube_bench.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de/lean/PROGRESS.md#fr67-host)

[Tested engine d4864f5df8b9](https://github.com/Eidosoma/Cells/commit/d4864f5df8b96d951b44bfe92ceb71ae05906585) · [Evidence checkpoint c949f6eaf5a2](https://github.com/Eidosoma/Cells/commit/c949f6eaf5a2c3ee6331bf327a8e1ed7f50517de)

## Biological evidence

**Mixed.** Pressure drop and volumetric flow in rigid circular tubes with measured diameter and fluid properties. The packed column has separate constant-head and falling-head conductivity estimates.

- [Laminar water flow in smooth round glass tubes approximately follows Poiseuille resistance.](../WET_LAB_EVIDENCE.md#pair-tube-glass-resistance) · Supported by both studies
- [Poiseuille resistance approximates both water series in bores near 50 µm.](../WET_LAB_EVIDENCE.md#pair-tube-small-bore-resistance) · Different experimental results

Two glass-tube studies support the ideal resistance approximation. Tap water in a 52.81 µm silica bore gave 27.3% higher resistance. In three pump configurations collection agreed with pressure-based mean flow to within 1%. No direct power measurement was available. The separate packed-column conductivities imply equivalent times of 74.5 and 93.0 s.

**Unit** Resistance relative to Poiseuille prediction, dimensionless Darcy f × Re, or cm/min for conductivity and s for equivalent time

### neuhaus2023_soda_glass@1

For water in soda glass, CT gave a bore of 126.9 ± 1.0 µm. The measured pressure–flow slope expressed as a hydraulic diameter gave 126.7 ± 0.3 µm. Figs. 3, 4 and 6, Table 6, §§3.1.1 and 3.1.3. [Neuhaus et al. (2023)](https://doi.org/10.3390/app13105984)

- **Evidence role** descriptive

The diameter uncertainties have coverage factor 2. CT sampled nine positions along the tube. These are spatial samples.

The ratio of observed to predicted resistance is (126.9/126.7)⁴ ≈ 1.006. Use the CT bore as input. The hydraulic diameter already uses Poiseuille’s equation. [Dataset manifest](../checks/data/tube_observations.json) · [Comparison verdict](../PROGRESS.md#fr67-rigid)

### tang2007_glass_water@1

In four glass tubes with bores from 50.55 to 530.3 µm, the laminar points follow the Darcy f × Re = 64 line approximately. The team measured pressure, flow and inlet and outlet temperatures. §2, Figs. 1–3, glass tubes D1–D4. [Tang et al. (2007)](https://doi.org/10.1088/0960-1317/17/3/017)

- **Evidence role** descriptive

The paper gives mean uncertainties of 4.6% for Reynolds number and 6.3% for friction factor. The two estimates share inputs. No pointwise error for their product is inferred.

The comparison uses the smooth glass series. Transition and the rough steel tubes have different flow conditions. [Dataset manifest](../checks/data/tube_observations.json) · [Comparison verdict](../PROGRESS.md#fr67-rigid)

### brutin2003_silica_tap@1

The measured pressure losses and collected water mass imply Darcy f × Re of 81.5 in the 52.81 µm bore and 66.7 in the 539.69 µm bore. The four intermediate values also exceed 64. Tables III–V and Figs. 3–4, tap water. [Brutin and Tadrist (2003)](https://doi.org/10.1063/1.1538612)

- **Evidence role** descriptive

The reported relative uncertainties at those endpoints are 3.56% and 2.29%. They do not include the full absolute uncertainty of the bore measurement.

The smallest bore gives 27.3% more resistance than the ideal law predicts. Diameter errors enter to fourth order. The tap-water series cannot isolate the cause of the difference. [Dataset manifest](../checks/data/tube_observations.json) · [Comparison verdict](../PROGRESS.md#fr67-rigid)

### kim2006_waveform@1

The authors calibrated the series resistance under steady flow. For a changing pressure waveform they integrated the flow implied by the pressure drop across that resistor. They weighed one minute of outlet water. With the second glass tube they predicted 6.834 and measured 6.77 mL/min. With compliant device C the values were 6.621 and 6.675 mL/min. Table 2, Fig. 1, Methods pp. 640–641, Results p. 641. [Kim, Chesler and Beebe (2006)](https://doi.org/10.1039/B517054K)

- **Evidence role** descriptive

Table 2 gives no replicate counts or uncertainties. The three configurations share one calibration.

The three differences are under 1% of collected flow. These are time averages. Neither the instantaneous flow nor the heat was measured by the collection. [Dataset manifest](../checks/data/tube_observations.json) · [Comparison verdict](../PROGRESS.md#fr67-cycle-evidence)

### wietsma2008_packed_column@1

A 20 cm constant head and collected outflow gave 16.1 cm/min hydraulic conductivity. Falling head in the same apparatus gave 12.9 cm/min. The standpipe and column both have diameter 5.08 cm. The two methods use separate transducers. Hydrology Days 2008, Eqs. 1–2, Figs. 1, 4–5 and the Results table labeled Table 1 on p. 7, 20/30 mesh. [Wietsma et al. (2008)](https://api.mountainscholar.org/server/api/core/bitstreams/1693a7a8-18df-476f-8055-9bddbac133c6/content#page=7)

- **Evidence role** descriptive

The table averages three packings and three repeats and gives no spread. The equivalent times use the two group means. Fig. 4 is an example, with no pairing to an individual constant-head run.

With a fixed outlet reference and equal areas the two conductivities imply 74.5 and 93.0 s respectively. The authors mention possible extra apparatus resistance in the falling-head measurement. This porous outlet is a hydraulic comparison outside the smooth capillary series. [Dataset manifest](../checks/data/tube_observations.json) · [Comparison verdict](../PROGRESS.md#fr67-readouts)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
