<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Conservation, positivity and heat in the exchange half-step

The three-stage update conserves the species total, leaves at least half the starting amount at every node and cannot increase ideal free energy. The 1, 1, 4 weighted flux sum divided by six equals the convex combination of Euler stages. A strictly positive bulk stays positive, and an empty patch can fill.

## Assumptions

- On a finite graph write amount as Cᵢ xᵢ, with fixed Cᵢ > 0 and xᵢ ≥ 0. Each nonnegative pᵢⱼ is the half-step duration times the one-way exit rate. Require Cᵢ pᵢⱼ = Cⱼ pⱼᵢ and each row sum at most one half.
- Exact real arithmetic and positive RT. The weighted sum of x log x + 1 − x equals G/(RT) up to a fixed constant. The zero endpoint uses the continuous extension. Heat is the free-energy drop for this isolated operator.

## Lean proof

**Proved**

- [CellsProofs.Tissue.VolumeSurfaceExchange.euler_flux](../CellsProofs/Tissue/VolumeSurfaceExchange.lean#L97)
- [CellsProofs.Tissue.VolumeSurfaceExchange.euler_mass](../CellsProofs/Tissue/VolumeSurfaceExchange.lean#L107)
- [CellsProofs.Tissue.VolumeSurfaceExchange.euler_lower](../CellsProofs/Tissue/VolumeSurfaceExchange.lean#L114)
- [CellsProofs.Tissue.VolumeSurfaceExchange.euler_energy](../CellsProofs/Tissue/VolumeSurfaceExchange.lean#L122)
- [CellsProofs.Tissue.VolumeSurfaceExchange.integrated_flux](../CellsProofs/Tissue/VolumeSurfaceExchange.lean#L141)
- [CellsProofs.Tissue.VolumeSurfaceExchange.step_mass](../CellsProofs/Tissue/VolumeSurfaceExchange.lean#L153)
- [CellsProofs.Tissue.VolumeSurfaceExchange.step_bounds](../CellsProofs/Tissue/VolumeSurfaceExchange.lean#L167)

Direct proof subject `cells.operator.volume_surface_exchange@1`

Proof sources [Mathlib ConvexOn.map_add_sum_le specialized to one Euler row including its stay probability](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Convex/Jensen.lean#L75) · [Imported Mathlib convexOn_klFun for nonnegative arguments, applied locally to the three stages](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/InformationTheory/KullbackLeibler/KLFun.lean#L63)

Uses [Binding equilibrium and lateral diffusion on unequal patches](volume-surface-equilibrium.md)

## Numerical comparison

**Checked.** On D534, all 40 NumPy and compiled CPU JAX cases matched the reference. Thirty accepted steps met the amount bound with nonnegative heat. The other ten, one float above the allowed duration, refused and restored the full state. Amount and heat errors stayed below 8.89 × 10⁻¹⁶ fmol and 8.89 × 10⁻¹⁵ pJ.

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.volume_surface_exchange@1`

[Step duration check](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L723) · [Scaled stage weights](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L959) · [Exit fractions](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L1189) · [Binding and lateral transfers](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L1334) · [Surface energy](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L1443) · [Three integration stages](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L1522) · [Commit or restore](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L1676) · [Model fixture](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/validation/membrane/fr69_volume_surface_benchmarks.py#L193) · [Lean identities](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/CellsProofs/Tissue/VolumeSurfaceExchange.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/checks/membrane_surface.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/PROGRESS.md#d534-membrane)

[Tested engine 0abc6e761e5c](https://github.com/Eidosoma/Cells/commit/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3) · [Evidence checkpoint 2b3a0ce249c3](https://github.com/Eidosoma/Cells/commit/2b3a0ce249c35421b915c8aea27009c24814f766)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.volume_surface_exchange@1`

[Maximum exit rate](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L866) · [Binding and lateral flux](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L905) · [Surface energy](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L948) · [Three integration stages](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L1006) · [Commit or restore](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L1127) · [Model fixture](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/validation/membrane/fr69_volume_surface_benchmarks.py#L193) · [Lean identities](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/CellsProofs/Tissue/VolumeSurfaceExchange.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/checks/membrane_surface.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/PROGRESS.md#fr69-exchange)

[Tested engine b5b0aed5f0ee](https://github.com/Eidosoma/Cells/commit/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18) · [Evidence checkpoint 2b3a0ce249c3](https://github.com/Eidosoma/Cells/commit/2b3a0ce249c35421b915c8aea27009c24814f766)

## Biological evidence

**Open.** Synchronized free and bound inventories and independently constrained chemical potentials through a closed redistribution.

**Unit** fmol and pJ

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
