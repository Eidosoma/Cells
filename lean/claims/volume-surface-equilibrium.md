<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Binding equilibrium and lateral diffusion on unequal patches

An enabled binding edge stalls exactly at surface density σ = k_on c / k_off. A shared multiplier on both rates preserves this ratio. With amounts expressed relative to equilibrium at 1 mM, binding and lateral edges have equal weighted rates in both directions. Uniform relative activity gives zero net transfer even on patches of different areas.

## Assumptions

- One neutral species, fixed positive bulk volumes and patch areas. Use c in fmol/µm³, so 1 mM = 0.001 fmol/µm³. The equilibrium amount at unit activity is V in fmol for V in pL, and A k_on / (1000 k_off) in fmol for area A in µm².
- Binding uses positive k_on and k_off and a positive scale on an enabled patch. With both rates zero, only lateral transport remains and the reference surface density can be one. The two directions on a lateral edge share the same conductance.

## Lean proof

**Proved**

- [CellsProofs.Tissue.VolumeSurfaceExchange.binding_balance](../CellsProofs/Tissue/VolumeSurfaceExchange.lean#L20)
- [CellsProofs.Tissue.VolumeSurfaceExchange.lateral_balance](../CellsProofs/Tissue/VolumeSurfaceExchange.lean#L32)
- [CellsProofs.Tissue.VolumeSurfaceExchange.binding_stall](../CellsProofs/Tissue/VolumeSurfaceExchange.lean#L37)
- [CellsProofs.Tissue.VolumeSurfaceExchange.equilibrium](../CellsProofs/Tissue/VolumeSurfaceExchange.lean#L102)
- [CellsProofs.Tissue.VolumeSurfaceExchange.surface_energy](../CellsProofs/Tissue/VolumeSurfaceExchange.lean#L43)

Direct proof subject `cells.operator.volume_surface_exchange@1`

Proof sources [Local rate identities and surface energy using Mathlib Real.log_mul](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L125) · [Mathlib klFun_apply specialized locally to the ideal surface density, including zero](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/InformationTheory/KullbackLeibler/KLFun.lean#L51)

## Numerical comparison

**Checked.** On D534, the two equilibria preserved every state field on NumPy and compiled CPU JAX at all three admissible durations. With 1 and 3 µm² patches, 2 and 6 fmol are stationary. A 4 fmol bulk in 2 µm³ balances the binding case. The lateral-only control disconnects the bulk.

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.volume_surface_exchange@1`

[Step duration check](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L723) · [Scaled stage weights](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L959) · [Exit fractions](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L1189) · [Binding and lateral transfers](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L1334) · [Surface energy](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L1443) · [Three integration stages](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L1522) · [Commit or restore](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/src/cells/operators/volume_surface_exchange.py#L1676) · [Model fixture](https://github.com/Eidosoma/Cells/blob/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3/validation/membrane/fr69_volume_surface_benchmarks.py#L193) · [Lean identities](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/CellsProofs/Tissue/VolumeSurfaceExchange.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/checks/membrane_surface.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/PROGRESS.md#d534-membrane)

[Tested engine 0abc6e761e5c](https://github.com/Eidosoma/Cells/commit/0abc6e761e5c5a24054e8b60740b8eab1ac22fc3) · [Evidence checkpoint 2b3a0ce249c3](https://github.com/Eidosoma/Cells/commit/2b3a0ce249c35421b915c8aea27009c24814f766)

**Engine** `cells.model.resolved_pump_composite@1`

**Operators** `cells.operator.volume_surface_exchange@1`

[Maximum exit rate](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L866) · [Binding and lateral flux](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L905) · [Surface energy](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L948) · [Three integration stages](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L1006) · [Commit or restore](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/src/cells/operators/volume_surface_exchange.py#L1127) · [Model fixture](https://github.com/Eidosoma/Cells/blob/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18/validation/membrane/fr69_volume_surface_benchmarks.py#L193) · [Lean identities](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/CellsProofs/Tissue/VolumeSurfaceExchange.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/checks/membrane_surface.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2b3a0ce249c35421b915c8aea27009c24814f766/lean/PROGRESS.md#fr69-exchange)

[Tested engine b5b0aed5f0ee](https://github.com/Eidosoma/Cells/commit/b5b0aed5f0ee890d22d69886aef8f7ab5af8dc18) · [Evidence checkpoint 2b3a0ce249c3](https://github.com/Eidosoma/Cells/commit/2b3a0ce249c35421b915c8aea27009c24814f766)

## Biological evidence

**Open.** Matched free concentration, absolute membrane density and lateral mobility at equilibrium in the same preparation.

In a supported DOPC membrane, [Park et al., Fig. 3](https://doi.org/10.1038/s42003-023-04729-x) inferred a probe diffusivity of 3.21 ± 0.45 µm²/s across spatial bins. Fig. 4 resolves faster and slower regions within one DOPC/DPPC membrane. A single diffusivity needs a sufficiently uniform surface. Detection counts alone cannot identify the equilibrium density. [Knight and Falke, Tables 2–3](https://pmc.ncbi.nlm.nih.gov/articles/PMC2716689/) report 3.0 ± 0.3 µm²/s for a different probe on PC/PIP₃ and separate binding measurements. Their site-specific association rate has different units from the surface velocity in this law.

**Unit** mM, fmol/µm² and µm²/s

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
