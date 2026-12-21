<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Finite surface heat for a large relative gain

For a positive starting amount n and a positive final amount n + Δn, log(1 + Δn/n) equals log(n + Δn) − log n. The surface heat calculation can use the endpoint logs even when the relative gain exceeds the float64 range.

## Assumptions

- Use exact real amounts in the same units. A truly empty initial patch takes a separate branch. For small relative changes log1p avoids cancellation in the endpoint difference.

## Lean proof

**Proved**

- [CellsProofs.Tissue.VolumeSurfaceExchange.increment_log](../CellsProofs/Tissue/VolumeSurfaceExchange.lean#L75)

Direct proof subject `cells.operator.volume_surface_exchange@1`

Proof sources [Local specialization of Mathlib Real.log_div to the two endpoint amounts](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L129)

Uses [Conservation, positivity and heat in the exchange half-step](volume-surface-step.md)

## Numerical comparison

**Checked.** On D534 all 24 NumPy and compiled CPU JAX half-steps matched the rational amounts and 60-digit endpoint heat. At x = 480 and y = 6 × 10⁻³⁰⁸, both backends accepted binding and lateral transport with heat of 1,205.996266 and 598.419867 pJ respectively. On D530 all four steps refused and restored the state.

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.volume_surface_exchange@1`

[Increment logarithm](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L1473) · [Endpoint fallback](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L1482) · [Heat and acceptance](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L1522) · [Binding power](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L2228) · [Empty receiver](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L2237) · [Lateral power](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L2299) · [Model fixture](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/validation/membrane/fr69_volume_surface_benchmarks.py#L193) · [Lean identities](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/CellsProofs/Tissue/VolumeSurfaceExchange.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/checks/membrane_surface.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/PROGRESS.md#d534-membrane)

[Tested engine 0abc6e761e5c](https://github.com/Eidosoma/Cells/commit/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3) · [Evidence checkpoint 2b3a0ce249c3](https://github.com/Eidosoma/Cells/commit/2b3a0ce249c35421b915c8aea27009c24814f766)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.volume_surface_exchange@1`

[Positive-to-positive free energy](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L973) · [Step bound](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L1023) · [Heat guard](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L1113) · [State restoration](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L1218) · [Power from binding](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L1634) · [Power from diffusion](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L1651) · [Model fixture](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/validation/membrane/fr69_volume_surface_benchmarks.py#L193) · [Lean identities](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/CellsProofs/Tissue/VolumeSurfaceExchange.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/checks/membrane_surface.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/PROGRESS.md#fr69-limits)

[Tested engine b5b0aed5f0ee](https://github.com/Eidosoma/Cells/commit/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18) · [Evidence checkpoint 2b3a0ce249c3](https://github.com/Eidosoma/Cells/commit/2b3a0ce249c35421b915c8aea27009c24814f766)

## Biological evidence

**Open.** Free-energy change inferred from independently measured chemical potentials and solute inventories over a finite loading interval.

**Unit** pJ

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
