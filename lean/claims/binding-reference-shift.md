<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Changing the reference form leaves the binding equilibrium unchanged

Subtract the same count vector kᵦ and log weight cᵦ from every form of binder b. Subtract Σᵦ Tᵦ kᵦ from the held targets as well. Form fractions, residuals, the free equilibrium, the response matrix and every directional margin stay fixed. The potential changes by −Σᵦ Tᵦ cᵦ, so the same trial and required change give the same descent decision.

## Assumptions

- Each binder has a finite nonempty set of present forms. Counts are integers relative to a reference. Tᵦ and the held targets are concentrations in mM.
- All shifts are fixed across trial points. Fixed activities are included in the log weights. A single form need not attain all coordinate minima.
- The identities use real arithmetic. A residual tolerance scaled by the numerical target can change when that target shifts.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.BindingReference.log_partition_anchor](../CellsProofs/Chemistry/BindingReference.lean#L22)
- [CellsProofs.Chemistry.BindingReference.positive_tail](../CellsProofs/Chemistry/BindingReference.lean#L37)
- [CellsProofs.Chemistry.BindingReference.mean_shift](../CellsProofs/Chemistry/BindingReference.lean#L44)
- [CellsProofs.Chemistry.BindingReference.covariance_shift](../CellsProofs/Chemistry/BindingReference.lean#L54)
- [CellsProofs.Chemistry.BindingReference.relative_weight](../CellsProofs/Chemistry/BindingReference.lean#L80)
- [CellsProofs.Chemistry.BindingReference.same_fraction](../CellsProofs/Chemistry/BindingReference.lean#L88)
- [CellsProofs.Chemistry.BindingReference.same_residual](../CellsProofs/Chemistry/BindingReference.lean#L98)
- [CellsProofs.Chemistry.BindingReference.same_equilibrium](../CellsProofs/Chemistry/BindingReference.lean#L111)
- [CellsProofs.Chemistry.BindingReference.same_response](../CellsProofs/Chemistry/BindingReference.lean#L119)
- [CellsProofs.Chemistry.BindingReference.potential_shift](../CellsProofs/Chemistry/BindingReference.lean#L147)
- [CellsProofs.Chemistry.BindingReference.same_armijo](../CellsProofs/Chemistry/BindingReference.lean#L159)
- [CellsProofs.Chemistry.BindingReference.translated_floor](../CellsProofs/Chemistry/BindingReference.lean#L168)
- [CellsProofs.Chemistry.BindingReference.same_margin](../CellsProofs/Chemistry/BindingReference.lean#L185)

Direct proof subject `cells.binding.rapid_binding@1`

Proof sources [Mathlib log of a quotient, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Basic.lean#L129) · [Mathlib finite sum split at one form, imported as Finset.add_sum_erase](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Basic.lean#L724-L727) · [Mathlib attainment of a finite infimum, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Finset/Lattice/Fold.lean#L1085) · [Cells reference changes and objective identity, proved locally](../CellsProofs/Chemistry/BindingReference.lean#L66-L192)

Uses [Total ligand increases with its own free concentration](binding-ligand-response.md) · [Which ligand totals admit a positive binding equilibrium?](binding-equilibrium-feasibility.md)

## Numerical comparison

**Failed.** The [D589 replay](../PROGRESS.md#d589-weighted-release) reproduced the 5/11 signed and 8/16 tissue results. The unequal-count cases in the same report test feasibility in a single reference.

[D583 CPU](../PROGRESS.md#d583-binding) passed 5/11 signed cases in both coordinates on both backends. The translated totals were exactly representable. Eight ordinary positive tissue controls passed and eight trace cases failed at initialization. At twice the trace root, the NumPy line search accepted 2/80 downhill trials and rejected 2/8 uphill controls.

**Engine** `cells.model.resolved_pump_tissue@3`, `cells.binding.rapid_binding@1`

[Form fractions and moments](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/reactions/rapid_binding.py#L100-L121) · [Held residual and response](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/reactions/rapid_binding.py#L122-L144) · [Potential and Newton search](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/reactions/rapid_binding.py#L171-L229) · [Free root and joint margin](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/reactions/rapid_binding.py#L230-L274) · [One-buffer comparison](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/reactions/rapid_proton_buffer.py#L80) · [Tissue stage read](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/kinds/proton_buffer.py#L383) · [Bound tissue state](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/tests/unit/test_proton_buffer_kind.py#L92) · [Tissue domain](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/kinds/proton_buffer.py#L91-L104) · [Release forms](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/validation/core_seams/references/reference_inputs.json#L14584-L14600) · [Binding reference fixtures](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/tests/unit/test_rapid_binding_kernel.py#L53-L77) · [Tissue fixture](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/tests/unit/test_rapid_binding_world.py#L232-L279) · [Change of reference](https://github.com/Eidosoma/Cells/blob/4ecebd562517092ef377561e433989c8c86ab321/lean/CellsProofs/Chemistry/BindingReference.lean) · [Signed balance and scalar bracket](https://github.com/Eidosoma/Cells/blob/4ecebd562517092ef377561e433989c8c86ab321/lean/CellsProofs/Chemistry/BindingFeasibility.lean) · [Signed test cases and scalar roots](https://github.com/Eidosoma/Cells/blob/4ecebd562517092ef377561e433989c8c86ab321/lean/checks/binding_feasibility.py#L138-L195) · [Three-ligand control module](https://github.com/Eidosoma/Cells/blob/4ecebd562517092ef377561e433989c8c86ab321/lean/checks/binding_vertices.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/4ecebd562517092ef377561e433989c8c86ab321/lean/checks/binding_reference.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/4ecebd562517092ef377561e433989c8c86ab321/lean/PROGRESS.md#d589-weighted-release)

[Tested engine 5be84c2a9b3f](https://github.com/Eidosoma/Cells/commit/5be84c2a9b3f6055d79599f62f6f25fb72609867) · [Evidence checkpoint 4ecebd562517](https://github.com/Eidosoma/Cells/commit/4ecebd562517092ef377561e433989c8c86ab321)

**Engine** `cells.model.resolved_pump_tissue@3`, `cells.binding.rapid_binding@1`

[Form fractions and moments](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/rapid_binding.py#L100-L121) · [Held residual and response](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/rapid_binding.py#L122-L144) · [Potential and Newton search](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/rapid_binding.py#L171-L229) · [Free root and joint margin](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/rapid_binding.py#L230-L274) · [One-buffer comparison](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/rapid_proton_buffer.py#L80) · [Tissue stage read](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/kinds/proton_buffer.py#L383) · [Bound tissue state](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/tests/unit/test_proton_buffer_kind.py#L92) · [Tissue domain](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/kinds/proton_buffer.py#L91-L104) · [Release forms](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/validation/core_seams/references/reference_inputs.json#L14584-L14600) · [Binding reference fixtures](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/tests/unit/test_rapid_binding_kernel.py#L53-L77) · [Tissue fixture](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/tests/unit/test_rapid_binding_world.py#L232-L279) · [Change of reference](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/CellsProofs/Chemistry/BindingReference.lean) · [Signed balance and scalar bracket](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/CellsProofs/Chemistry/BindingFeasibility.lean) · [Signed test cases and scalar roots](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/checks/binding_feasibility.py#L138-L195) · [Three-ligand control module](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/checks/binding_vertices.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/checks/binding_reference.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/PROGRESS.md#d583-binding)

[Tested engine 97eba0c05b73](https://github.com/Eidosoma/Cells/commit/97eba0c05b73d5310ef1cc21900c5250c90bead6) · [Evidence checkpoint e1cece09fc23](https://github.com/Eidosoma/Cells/commit/e1cece09fc2359bb2acf174f8dc08d053aa2ee48)

## Biological evidence

**Open.** Changing bookkeeping describes the same preparation. The associated measurements are free and bound concentrations at fixed physical inventories. A numerical line search has no biological counterpart.

**Unit** mM

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
