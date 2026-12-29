<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Cooperative heat and the reverse rate after a ring jump

For an enabled pair, kBT times the log ratio of accepted forward to post-event reverse rates equals the signed jump heat. The cooperative contribution is a potential difference. With unchanged reservoirs, hydrolysis with subunit retention and hydrolysis followed by reattachment give the same heat.

## Assumptions

- Use a fixed positive quantum q in µM per copy, a positive energy scale s in pJ per µM and s q = kBT. The site energy uses log factorials and each site has zero continuous remainder.
- Parent forward and reverse constants satisfy the standard chemical potential identity in one concentration frame. Reservoir factors use finite-pool secants or fixed port values. Both directions share a positive access multiplier.
- Thin a proposal by the actual reservoir factor divided by a positive upper bound. Use the accepted intensities, with the reverse evaluated after updating the counts and cofactors. No log ratio is taken at a disabled edge.
- Each row stores an offset, a slope per bound ligand and an optional direction log. The path sum includes every row change. Closure of the cooperative term requires matching endpoint potentials.
- Reattachment uses the opposite subunit secant. No other event changes that pool or the water, product, phosphate and proton inputs between the two steps.

## Lean proof

**Proved**

- [CellsProofs.Transport.CooperativeRing.endpoint](../CellsProofs/Transport/CooperativeRing.lean#L118)
- [CellsProofs.Transport.CooperativeRing.fixed_row](../CellsProofs/Transport/CooperativeRing.lean#L123)
- [CellsProofs.Transport.CooperativeRing.common_offset](../CellsProofs/Transport/CooperativeRing.lean#L126)
- [CellsProofs.Transport.CooperativeRing.diagonal](../CellsProofs/Transport/CooperativeRing.lean#L130)
- [CellsProofs.Transport.CooperativeRing.path_heat](../CellsProofs/Transport/CooperativeRing.lean#L138)
- [CellsProofs.Transport.CooperativeRing.site_energy](../CellsProofs/Transport/CooperativeRing.lean#L146)
- [CellsProofs.Transport.CooperativeRing.release_reattach](../CellsProofs/Transport/CooperativeRing.lean#L159)
- [CellsProofs.Transport.CooperativeRing.accepted_rate](../CellsProofs/Transport/CooperativeRing.lean#L170)
- [CellsProofs.Transport.CooperativeRing.local_balance](../CellsProofs/Transport/CooperativeRing.lean#L187)

Proof sources [Imported Mathlib log of a product and quotient, specialized to accepted rates](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L125-L130) · [Imported Mathlib telescoping sum via the additive form of Finset.prod_range_div](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Basic.lean#L862-L866) · [Specializes the Cells one-copy factorial identity](https://github.com/Eidosoma/Cells/blob/0815fdf1be98d3fd8181507137f39f4a3a282dde/lean/CellsProofs/Chemistry/DiscreteJump.lean#L43-L51) · [Specializes the Cells thinning identity to a reservoir activity](https://github.com/Eidosoma/Cells/blob/0815fdf1be98d3fd8181507137f39f4a3a282dde/lean/CellsProofs/Transport/SwitchRing.lean#L17-L20)

Uses [Ring inventory across binding, release and reattachment](cooperative-ring-inventory.md) · [Energy of a discrete site transfer beside a continuous pool](jump-site-energy.md) · [Waiting time for a single fixed motor exit](switch-dwell-survival.md)

## Numerical comparison

**Checked.** [D585 on CPU](../PROGRESS.md#d585-ring) reproduced the complete D582 output byte for byte, including the 41,630 reversible pairs, 195 offers and three planted error counts.

The [D582 CPU reference](../PROGRESS.md#d582-ring) matched all 41,630 enabled forward and reverse pairs to within 8.89 × 10⁻¹⁶ in log units. Across 195 offers the largest absolute heat error was about 6.66 × 10⁻¹⁵ kBT. Both paths had zero cooperative heat and 2.3711331 kBT total. The comparison used a 2⁴⁰ table offset and detected all three types of planted error.

**Engine**

[Four reversible ring pairs](https://github.com/Eidosoma/Cells/blob/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8/src/cells/execution/cuda_fused/hooks.py#L2791-L2808) · [Secant reservoir](https://github.com/Eidosoma/Cells/blob/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8/src/cells/execution/cuda_fused/hooks.py#L2738-L2761) · [Cooperative log difference](https://github.com/Eidosoma/Cells/blob/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8/src/cells/execution/cuda_fused/hooks.py#L4683-L4711) · [Site quantization](https://github.com/Eidosoma/Cells/blob/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8/src/cells/execution/cuda_fused/hooks.py#L4714-L4751) · [Proposal rates and occupancy guards](https://github.com/Eidosoma/Cells/blob/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8/src/cells/execution/cuda_fused/hooks.py#L4784-L4872) · [Site, cofactor and port updates](https://github.com/Eidosoma/Cells/blob/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8/src/cells/execution/cuda_fused/hooks.py#L4875-L5148) · [Five-shaft test fixture](https://github.com/Eidosoma/Cells/blob/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8/tests/unit/test_cuda_fused_backend.py#L2508) · [Cooperative ring identities](https://github.com/Eidosoma/Cells/blob/e6bf53fe0135af40d3cb2256de8cc063f2420e9d/lean/CellsProofs/Transport/CooperativeRing.lean) · [Factorial site energy](https://github.com/Eidosoma/Cells/blob/e6bf53fe0135af40d3cb2256de8cc063f2420e9d/lean/CellsProofs/Chemistry/DiscreteJump.lean) · [Acceptance probability](https://github.com/Eidosoma/Cells/blob/e6bf53fe0135af40d3cb2256de8cc063f2420e9d/lean/CellsProofs/Transport/SwitchRing.lean) · [Base fixture](https://github.com/Eidosoma/Cells/blob/e6bf53fe0135af40d3cb2256de8cc063f2420e9d/lean/checks/discrete_jump.py#L164) · [Motor fluorescence observations](https://github.com/Eidosoma/Cells/blob/e6bf53fe0135af40d3cb2256de8cc063f2420e9d/lean/checks/data/cooperative_ring.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/e6bf53fe0135af40d3cb2256de8cc063f2420e9d/lean/checks/cooperative_ring.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/e6bf53fe0135af40d3cb2256de8cc063f2420e9d/lean/PROGRESS.md#d585-ring)

[Tested engine 3c8e93528dd3](https://github.com/Eidosoma/Cells/commit/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8) · [Evidence checkpoint e6bf53fe0135](https://github.com/Eidosoma/Cells/commit/e6bf53fe0135af40d3cb2256de8cc063f2420e9d)

**Engine**

[Four reversible ring pairs](https://github.com/Eidosoma/Cells/blob/0815fdf1be98d3fd8181507137f39f4a3a282dde/src/cells/execution/cuda_fused/hooks.py#L2791-L2808) · [Secant reservoir](https://github.com/Eidosoma/Cells/blob/0815fdf1be98d3fd8181507137f39f4a3a282dde/src/cells/execution/cuda_fused/hooks.py#L2738-L2761) · [Cooperative log difference](https://github.com/Eidosoma/Cells/blob/0815fdf1be98d3fd8181507137f39f4a3a282dde/src/cells/execution/cuda_fused/hooks.py#L4683-L4711) · [Site quantization](https://github.com/Eidosoma/Cells/blob/0815fdf1be98d3fd8181507137f39f4a3a282dde/src/cells/execution/cuda_fused/hooks.py#L4714-L4751) · [Proposal rates and occupancy guards](https://github.com/Eidosoma/Cells/blob/0815fdf1be98d3fd8181507137f39f4a3a282dde/src/cells/execution/cuda_fused/hooks.py#L4784-L4872) · [Site, cofactor and port updates](https://github.com/Eidosoma/Cells/blob/0815fdf1be98d3fd8181507137f39f4a3a282dde/src/cells/execution/cuda_fused/hooks.py#L4875-L5148) · [Five-shaft test fixture](https://github.com/Eidosoma/Cells/blob/0815fdf1be98d3fd8181507137f39f4a3a282dde/tests/unit/test_cuda_fused_backend.py#L2508) · [Cooperative ring identities](https://github.com/Eidosoma/Cells/blob/df807b6656545446adad638bfcd318d0472910fb/lean/CellsProofs/Transport/CooperativeRing.lean) · [Factorial site energy](https://github.com/Eidosoma/Cells/blob/df807b6656545446adad638bfcd318d0472910fb/lean/CellsProofs/Chemistry/DiscreteJump.lean) · [Acceptance probability](https://github.com/Eidosoma/Cells/blob/df807b6656545446adad638bfcd318d0472910fb/lean/CellsProofs/Transport/SwitchRing.lean) · [Base fixture](https://github.com/Eidosoma/Cells/blob/df807b6656545446adad638bfcd318d0472910fb/lean/checks/discrete_jump.py#L164) · [Motor fluorescence observations](https://github.com/Eidosoma/Cells/blob/df807b6656545446adad638bfcd318d0472910fb/lean/checks/data/cooperative_ring.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/df807b6656545446adad638bfcd318d0472910fb/lean/checks/cooperative_ring.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/df807b6656545446adad638bfcd318d0472910fb/lean/PROGRESS.md#d582-ring)

[Tested engine 0815fdf1be98](https://github.com/Eidosoma/Cells/commit/0815fdf1be98d3fd8181507137f39f4a3a282dde) · [Evidence checkpoint df807b665654](https://github.com/Eidosoma/Cells/commit/df807b6656545446adad638bfcd318d0472910fb)

## Biological evidence

**Open.** Measure accepted forward and reverse rates at their corresponding occupancies, the input and output cofactor activities and the heat of the same conversion.

**Unit** s⁻¹ and pJ per event

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
