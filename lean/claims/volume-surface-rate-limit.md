<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Instantaneous exchange power near an empty patch

For positive one-way factors x and y, (x − y) log(x/y) is nonnegative and equals (x − y)(log x − log y). With x fixed and positive, this quantity tends to positive infinity as y approaches zero from above.

## Assumptions

- The factors are in common units. Use k_on c and k_off σ for binding, or the two surface densities for lateral exchange. Multiply by RT and the positive shared rate and geometry factor for physical power.
- The theorem gives a one-sided limit. It assigns no real logarithm to an empty receiver. Disabled edges have zero transfer and are outside the limit.

## Lean proof

**Proved**

- [CellsProofs.Tissue.VolumeSurfaceExchange.edge_dissipation](../CellsProofs/Tissue/VolumeSurfaceExchange.lean#L52)
- [CellsProofs.Tissue.VolumeSurfaceExchange.empty_receiver](../CellsProofs/Tissue/VolumeSurfaceExchange.lean#L64)

Direct proof subject `cells.operator.volume_surface_exchange@1`

Proof sources [Mathlib Real.log_div specialized to positive factors](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L129) · [Imported Mathlib Real.tendsto_log_nhdsGT_zero and specialized the limit to an active edge](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L325)

Uses [Binding equilibrium and lateral diffusion on unequal patches](volume-surface-equilibrium.md)

## Numerical comparison

**Checked.** On D534 all eight finite host powers matched RT times the flux times the log difference. At y = 6 × 10⁻³⁰⁸ the two routes gave 21,978.18 or 441,416.66 pJ/s depending on the donor. All four empty receivers with positive incoming flux gave positive infinity. The same check caught four overflows and four zero boundary readings on D530.

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.volume_surface_exchange@1`

[Increment logarithm](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L1473) · [Endpoint fallback](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L1482) · [Heat and acceptance](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L1522) · [Binding power](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L2228) · [Empty receiver](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L2237) · [Lateral power](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L2299) · [Model fixture](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/validation/membrane/fr69_volume_surface_benchmarks.py#L193) · [Lean identities](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/CellsProofs/Tissue/VolumeSurfaceExchange.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/checks/membrane_surface.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/PROGRESS.md#d534-membrane)

[Tested engine 0abc6e761e5c](https://github.com/Eidosoma/Cells/commit/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3) · [Evidence checkpoint 2b3a0ce249c3](https://github.com/Eidosoma/Cells/commit/2b3a0ce249c35421b915c8aea27009c24814f766)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.volume_surface_exchange@1`

[Positive-to-positive free energy](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L973) · [Step bound](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L1023) · [Heat guard](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L1113) · [State restoration](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L1218) · [Power from binding](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L1634) · [Power from diffusion](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L1651) · [Model fixture](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/validation/membrane/fr69_volume_surface_benchmarks.py#L193) · [Lean identities](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/CellsProofs/Tissue/VolumeSurfaceExchange.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/checks/membrane_surface.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/PROGRESS.md#fr69-limits)

[Tested engine b5b0aed5f0ee](https://github.com/Eidosoma/Cells/commit/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18) · [Evidence checkpoint 2b3a0ce249c3](https://github.com/Eidosoma/Cells/commit/2b3a0ce249c35421b915c8aea27009c24814f766)

## Biological evidence

**Open.** Time-resolved chemical driving force and transfer rate during initial loading of a nearly empty surface.

**Unit** pJ/s

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
