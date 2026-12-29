<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Several ligands compete for one release budget

Suppose each binder has a base form and one form that releases one unit of ligand j for each j. For positive total binder B, a unique positive equilibrium exists exactly when B + Σⱼ min(Hⱼ, 0) > 0. At equilibrium B + Σⱼ Hⱼ equals total free ligand plus the base-form concentrations. Multiplying a test direction by a positive common denominator preserves the strict margin test. For one binder, a shared inventory bound can be tightened using only the targets and release coefficients.

Given a trial vector, the exact base concentration lies between the smallest and largest estimates obtained from the remaining stock and the individual release equations. A narrow positive interval certifies each excess. For negative targets, a relative tolerance on all free concentrations also constrains the reconstructed inventory and the spread of the individual base estimates.

## Assumptions

- The held ligand set is finite and nonempty. Hⱼ are signed targets. Binder totals are nonnegative and the release alternatives are mutually exclusive.
- With a single binder, base concentration C and equal log weights, xⱼ(xⱼ − Hⱼ) = C for numerical concentrations in mM. The standard concentration is 1 mM. The proof also covers unequal weights.
- Rescaling each direction can change the value and location of the minimum. Only positivity is compared for the integer directions.
- The [interval calculation](../docs/EXAMPLES.md#binding-release-bounds) starts at zero excess over max(Hⱼ, 0). It requires nonzero targets and positive release coefficients. The existence test itself allows zero targets.
- The [projected balance](../docs/EXAMPLES.md#projected-binding-balance) also holds for arbitrary finite form sets. Where the directional margin is positive, a relative error allowance on that balance implies a necessary upper bound on projected free concentration.
- The [saved-output test](../docs/EXAMPLES.md#binding-trial-check) uses one binder, positive release coefficients, strictly negative targets and positive concentrations. Free concentration then equals excess. The numerical example uses 1 mM of binder, three unit coefficients and relative tolerance 10⁻¹¹. A wide interval alone leaves the result unresolved.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.BindingDirections.scale_margin](../CellsProofs/Chemistry/BindingDirections.lean#L29)
- [CellsProofs.Chemistry.BindingDirections.integer_direction](../CellsProofs/Chemistry/BindingDirections.lean#L36)
- [CellsProofs.Chemistry.BindingDirections.exclusive_margin](../CellsProofs/Chemistry/BindingDirections.lean#L63)
- [CellsProofs.Chemistry.BindingDirections.exclusive_iff](../CellsProofs/Chemistry/BindingDirections.lean#L71)
- [CellsProofs.Chemistry.BindingDirections.remaining_inventory](../CellsProofs/Chemistry/BindingDirections.lean#L134)
- [CellsProofs.Chemistry.BindingDirections.one_binder_balance](../CellsProofs/Chemistry/BindingDirections.lean#L146)
- [CellsProofs.Chemistry.BindingDirections.third_margin](../CellsProofs/Chemistry/BindingDirections.lean#L168)
- [CellsProofs.Chemistry.BindingReleaseBounds.pool_bound](../CellsProofs/Chemistry/BindingReleaseBounds.lean#L30)
- [CellsProofs.Chemistry.BindingReleaseBounds.refine_bounds](../CellsProofs/Chemistry/BindingReleaseBounds.lean#L46)
- [CellsProofs.Chemistry.BindingReleaseBounds.twice](../CellsProofs/Chemistry/BindingReleaseBounds.lean#L81)
- [CellsProofs.Chemistry.BindingReleaseBounds.of_equilibrium](../CellsProofs/Chemistry/BindingReleaseBounds.lean#L112)
- [CellsProofs.Chemistry.BindingReleaseBounds.fixture_unique](../CellsProofs/Chemistry/BindingReleaseBounds.lean#L156)
- [CellsProofs.Chemistry.BindingReleaseBounds.fixture_interval](../CellsProofs/Chemistry/BindingReleaseBounds.lean#L165)
- [CellsProofs.Chemistry.BindingReleaseBounds.slack_nonneg](../CellsProofs/Chemistry/BindingReleaseBounds.lean#L189)
- [CellsProofs.Chemistry.BindingReleaseBounds.projected_balance](../CellsProofs/Chemistry/BindingReleaseBounds.lean#L211)
- [CellsProofs.Chemistry.BindingReleaseBounds.projected_limit](../CellsProofs/Chemistry/BindingReleaseBounds.lean#L225)
- [CellsProofs.Chemistry.BindingReleaseBounds.trial_base_interval](../CellsProofs/Chemistry/BindingReleaseBounds.lean#L255)
- [CellsProofs.Chemistry.BindingReleaseBounds.trial_relative_error](../CellsProofs/Chemistry/BindingReleaseBounds.lean#L287)
- [CellsProofs.Chemistry.BindingReleaseBounds.trial_form_bounds](../CellsProofs/Chemistry/BindingReleaseBounds.lean#L310)
- [CellsProofs.Chemistry.BindingReleaseBounds.trial_inventory](../CellsProofs/Chemistry/BindingReleaseBounds.lean#L355)

Direct proof subject `cells.binding.rapid_binding@1`

Proof sources [Mathlib mapping a finite infimum, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Finset/Lattice/Fold.lean#L893-L895) · [Mathlib multiplication of a minimum by a nonnegative factor, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Ring/Unbundled/Basic.lean#L529) · [Mathlib sum over an optional index, imported as Fintype.sum_option](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Fintype/BigOperators.lean#L98) · [Cells joint equilibrium criterion, specialized locally](../CellsProofs/Chemistry/BindingFeasibility.lean#L264) · [Exclusive forms and free inventory, proved locally](../CellsProofs/Chemistry/BindingDirections.lean#L63-L164) · [Mathlib ordered finite sums, imported as Finset.sum_le_sum](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Group/Finset.lean#L104-L106) · [Mathlib one term of a nonnegative sum, imported as Finset.single_le_sum](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Group/Finset.lean#L161-L164) · [Mathlib comparison of positive denominators, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L1201-L1205) · [Mathlib expansion of a finite sum, imported as Fin.sum_univ_succ](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Fin.lean#L70-L74) · [Cells interval refinement and exact three-ligand example, proved locally](../CellsProofs/Chemistry/BindingReleaseBounds.lean#L46-L177) · [Mathlib finite infimum below each term, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Finset/Lattice/Fold.lean#L867) · [Cells projected balance and necessary limit, proved locally](../CellsProofs/Chemistry/BindingReleaseBounds.lean#L186-L233) · [Local base interval and sufficient relative error bound](https://github.com/Eidosoma/Cells/blob/02b68b7915b70c7a444fd9aede0cdfa576cbbd22/lean/CellsProofs/Chemistry/BindingReleaseBounds.lean#L255) · [Local necessary bounds on release forms and total inventory](https://github.com/Eidosoma/Cells/blob/02b68b7915b70c7a444fd9aede0cdfa576cbbd22/lean/CellsProofs/Chemistry/BindingReleaseBounds.lean#L310) · [Mathlib strict multiplication by a positive factor, imported as mul_lt_mul_of_pos_right](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Defs.lean#L208) · [Mathlib cancellation of positive factors, imported as le_of_mul_le_mul_left and le_of_mul_le_mul_right](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Defs.lean#L217-L220) · [Mathlib comparison of positive-denominator ratios, imported as div_le_div_iff₀](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L1333)

Uses [Changing the reference form leaves the binding equilibrium unchanged](binding-reference-shift.md) · [Finite vertex tests for binding equilibria](binding-margin-vertices.md)

## Numerical comparison

**Failed.** [D583 direct kernel](../PROGRESS.md#d583-joint) passed 14/22 complete cases on synthetic signed inputs. The positive-margin test agreed with the exact test in 17/22 cases and the solver verdict in 17/22. The errors need not coincide. An accepted NumPy free concentration exceeded the entire available inventory. Integer directions alone gave 18/22 correct signs.

For the positive neighbor of (−1/16, −1/16, −7/8) mM, the [exact interval](../PROGRESS.md#binding-root-interval) selects the same nearest binary64 value as the independent bisection for the first free ligand. The theorem constrains the exact solution. It does not certify the engine’s Newton iterations.

[D585](../PROGRESS.md#d585-binding-budget) reproduced the same 22 records. Using the saved concentrations alone, [the additional check](../checks/binding_budget.py) certified two roots and contradicted one. The latter required 29.15 times the available inventory. Both backends refused all seven infeasible inputs. Together they also refused five feasible rows. This assessment leaves the original margin check separate.

**Engine** `cells.binding.rapid_binding@1`

[Solver and strict sign test](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/rapid_binding.py#L230-L260) · [Joint margin](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/rapid_binding.py#L261-L277) · [Direction enumeration](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/rapid_binding.py#L279-L339) · [Binder layout](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/rapid_binding.py#L546) · [Held-coordinate masks](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/tests/unit/test_rapid_binding_kernel.py#L53-L77) · [Shared release budget and integer directions](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/CellsProofs/Chemistry/BindingDirections.lean) · [Existence criterion](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/CellsProofs/Chemistry/BindingFeasibility.lean) · [Direction and margin reference](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/checks/binding_vertices.py) · [CPU solver harness](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/checks/binding_feasibility.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/checks/binding_reference.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/PROGRESS.md#d583-joint)

[Tested engine 97eba0c05b73](https://github.com/Eidosoma/Cells/commit/97eba0c05b73d5310ef1cc21900c5250c90bead6) · [Evidence checkpoint e1cece09fc23](https://github.com/Eidosoma/Cells/commit/e1cece09fc2359bb2acf174f8dc08d053aa2ee48)

**Engine** `cells.binding.rapid_binding@1`

[Solver and strict sign test](https://github.com/Eidosoma/Cells/blob/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8/src/cells/laws/reactions/rapid_binding.py#L230-L260) · [Joint margin](https://github.com/Eidosoma/Cells/blob/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8/src/cells/laws/reactions/rapid_binding.py#L261-L277) · [Direction enumeration](https://github.com/Eidosoma/Cells/blob/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8/src/cells/laws/reactions/rapid_binding.py#L279-L339) · [Binder layout](https://github.com/Eidosoma/Cells/blob/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8/src/cells/laws/reactions/rapid_binding.py#L546) · [Held-coordinate masks](https://github.com/Eidosoma/Cells/blob/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8/tests/unit/test_rapid_binding_kernel.py#L53-L77) · [Shared release budget and integer directions](https://github.com/Eidosoma/Cells/blob/444b781a0600889f3b9f83ecc2c9ba246cbf6df6/lean/CellsProofs/Chemistry/BindingDirections.lean) · [Existence criterion](https://github.com/Eidosoma/Cells/blob/444b781a0600889f3b9f83ecc2c9ba246cbf6df6/lean/CellsProofs/Chemistry/BindingFeasibility.lean) · [Direction and margin reference](https://github.com/Eidosoma/Cells/blob/444b781a0600889f3b9f83ecc2c9ba246cbf6df6/lean/checks/binding_vertices.py) · [CPU solver harness](https://github.com/Eidosoma/Cells/blob/444b781a0600889f3b9f83ecc2c9ba246cbf6df6/lean/checks/binding_feasibility.py) · [Independent check of the saved concentrations](https://github.com/Eidosoma/Cells/blob/444b781a0600889f3b9f83ecc2c9ba246cbf6df6/lean/checks/binding_budget.py#L19) · [Proofs of the certification and exclusion criteria](https://github.com/Eidosoma/Cells/blob/444b781a0600889f3b9f83ecc2c9ba246cbf6df6/lean/CellsProofs/Chemistry/BindingReleaseBounds.lean#L255-L381) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/444b781a0600889f3b9f83ecc2c9ba246cbf6df6/lean/checks/binding_reference.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/444b781a0600889f3b9f83ecc2c9ba246cbf6df6/lean/PROGRESS.md#d585-binding-budget)

[Tested engine 3c8e93528dd3](https://github.com/Eidosoma/Cells/commit/3c8e93528dd3332cd253f05f4fd1df4c9acfe6c8) · [Evidence checkpoint 444b781a0600](https://github.com/Eidosoma/Cells/commit/444b781a0600889f3b9f83ecc2c9ba246cbf6df6)

## Biological evidence

**Open.** Measure the free ligands and the base and occupied forms of the same binder at fixed inventories. The signed direct-kernel cases exercise a numerical boundary outside the tissue parser.

**Unit** mM

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
