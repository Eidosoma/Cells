<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Several ligands compete for one release budget

Suppose each binder has a base form and one form that releases one unit of ligand j for each j. For positive total binder B, a unique positive equilibrium exists exactly when B + Σⱼ min(Hⱼ, 0) > 0. At equilibrium B + Σⱼ Hⱼ equals total free ligand plus the base-form concentrations. Multiplying a test direction by a positive common denominator preserves the strict margin test.

## Assumptions

- The held ligand set is finite and nonempty. Hⱼ are signed targets. Binder totals are nonnegative and the release alternatives are mutually exclusive.
- With a single binder, base concentration C and equal log weights, xⱼ(xⱼ − Hⱼ) = C for numerical concentrations in mM. The standard concentration is 1 mM. The proof also covers unequal weights.
- Rescaling each direction can change the value and location of the minimum. Only positivity is compared for the integer directions.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.BindingDirections.scale_margin](../CellsProofs/Chemistry/BindingDirections.lean#L29)
- [CellsProofs.Chemistry.BindingDirections.integer_direction](../CellsProofs/Chemistry/BindingDirections.lean#L36)
- [CellsProofs.Chemistry.BindingDirections.exclusive_margin](../CellsProofs/Chemistry/BindingDirections.lean#L63)
- [CellsProofs.Chemistry.BindingDirections.exclusive_iff](../CellsProofs/Chemistry/BindingDirections.lean#L71)
- [CellsProofs.Chemistry.BindingDirections.remaining_inventory](../CellsProofs/Chemistry/BindingDirections.lean#L134)
- [CellsProofs.Chemistry.BindingDirections.one_binder_balance](../CellsProofs/Chemistry/BindingDirections.lean#L146)
- [CellsProofs.Chemistry.BindingDirections.third_margin](../CellsProofs/Chemistry/BindingDirections.lean#L168)

Direct proof subject `cells.binding.rapid_binding@1`

Proof sources [Mathlib mapping a finite infimum, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Finset/Lattice/Fold.lean#L893-L895) · [Mathlib multiplication of a minimum by a nonnegative factor, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Ring/Unbundled/Basic.lean#L529) · [Mathlib sum over an optional index, imported as Fintype.sum_option](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Fintype/BigOperators.lean#L98) · [Cells joint equilibrium criterion, specialized locally](../CellsProofs/Chemistry/BindingFeasibility.lean#L264) · [Exclusive forms and free inventory, proved locally](../CellsProofs/Chemistry/BindingDirections.lean#L63-L164)

Uses [Changing the reference form leaves the binding equilibrium unchanged](binding-reference-shift.md) · [Finite vertex tests for binding equilibria](binding-margin-vertices.md)

## Numerical comparison

**Failed.** [D583 direct kernel](../PROGRESS.md#d583-joint) passed 14/22 complete cases on synthetic signed inputs. The positive-margin test agreed with the exact test in 17/22 cases and the solver verdict in 17/22. The errors need not coincide. An accepted NumPy free concentration exceeded the entire available inventory. Integer directions alone gave 18/22 correct signs.

**Engine** `cells.binding.rapid_binding@1`

[Solver and strict sign test](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/rapid_binding.py#L230-L260) · [Joint margin](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/rapid_binding.py#L261-L277) · [Direction enumeration](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/rapid_binding.py#L279-L339) · [Binder layout](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/rapid_binding.py#L546) · [Held-coordinate masks](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/tests/unit/test_rapid_binding_kernel.py#L53-L77) · [Shared release budget and integer directions](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/CellsProofs/Chemistry/BindingDirections.lean) · [Existence criterion](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/CellsProofs/Chemistry/BindingFeasibility.lean) · [Direction and margin reference](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/checks/binding_vertices.py) · [CPU solver harness](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/checks/binding_feasibility.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/checks/binding_reference.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/PROGRESS.md#d583-joint)

[Tested engine 97eba0c05b73](https://github.com/Eidosoma/Cells/commit/97eba0c05b73d5310ef1cc21900c5250c90bead6) · [Evidence checkpoint e1cece09fc23](https://github.com/Eidosoma/Cells/commit/e1cece09fc2359bb2acf174f8dc08d053aa2ee48)

## Biological evidence

**Open.** Measure the free ligands and the base and occupied forms of the same binder at fixed inventories. The signed direct-kernel cases exercise a numerical boundary outside the tissue parser.

**Unit** mM

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
