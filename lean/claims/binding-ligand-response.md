<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Total ligand increases with its own free concentration

At fixed binder totals and other free ligand concentrations, increasing one free ligand strictly increases its total. The matrix of derivatives of totals with respect to free log concentrations is symmetric positive definite. Filling unheld coordinates with the engine’s identity block preserves this property. With the same binder totals and other free ligands fixed, the increase in total ligand is at least the increase between any two positive free concentrations.

Every nonzero direction v must give vᵀHv > 0. For a 1 mM binder with a base form and two alternatives that each release one ligand, the response along (1, 1) in mM is x + y + s(1 − s), where x and y are free concentrations in mM and s is the sum of the two release probabilities. When both logs are at most −40 in this unit-weight example, any four binary64 entries with magnitudes above 1/8 mM give at least 100% relative error in their exact sum. At (−40, −40) and (−40, −41) individually nearest entries sum to zero. Replacing column j of the identity by a fixed nonzero direction w maximizes the transformed determinant divided by the product of its diagonal entries precisely when wⱼ²Hⱼⱼ is maximal. For exclusive releases, two share bounds give an interval for the quadratic response in every direction and a relative error bound from scaled entry errors.

## Assumptions

- Each binder has finitely many present equilibrium forms with normalized weights. Temperature and standard potentials are fixed. Ligand counts relative to the base form may be signed.
- Free concentrations are positive and binder totals are nonnegative. The derivative varies one free log concentration while holding the other free concentrations fixed. The formula uses exact real arithmetic.
- The [normalization identity](../docs/EXAMPLES.md#binding-curvature) also allows weights whose sum differs from one. If m = Σ pᵢgᵢ for projected counts g, then Σ pᵢgᵢ² − m² = Σ pᵢ(gᵢ − m)² + (1 − Σ pᵢ)m². The stored matrix example treats the four binary64 entries as exact fractions. The proof makes no assumption about intermediate rounding.
- The [storage limit](../docs/EXAMPLES.md#binding-resolution) uses weights 1, 1/x and 1/y for free concentrations relative to 1 mM. The signed 53-bit word model allows any integer exponent. The result concerns the exact sum after storing four entries. A direct calculation along the chosen direction can retain more information.
- The [coordinate comparison](../docs/EXAMPLES.md#binding-pivot) uses BᵀHB for a positive definite response H and an invertible basis B. It orders normalized determinants in exact arithmetic. The separate interval test requires symmetry, three coordinates and strict pairwise inequalities.
- For the [all-direction error bound](../docs/EXAMPLES.md#binding-scale), one binder has a base and one release per ligand. The products kᵢwᵢ equal M > 0. For 0 < γ < 1 the replaced ligand needs release probability at least γ and free share at least γ(2 − γ). Entry errors squared must be at most ε² times the product of their two scale coefficients. Then nε/γ bounds the relative error for every nonzero direction in n dimensions at this state.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.BindingResponse.logWeight_perturb](../CellsProofs/Chemistry/BindingResponse.lean#L100)
- [CellsProofs.Chemistry.BindingResponse.covariance_eq_centered](../CellsProofs/Chemistry/BindingResponse.lean#L34)
- [CellsProofs.Chemistry.BindingResponse.hasDerivAt_mean](../CellsProofs/Chemistry/BindingResponse.lean#L47)
- [CellsProofs.Chemistry.BindingResponse.response_entry_hasDerivAt](../CellsProofs/Chemistry/BindingResponse.lean#L132)
- [CellsProofs.Chemistry.BindingResponse.totalAlong_strictMono](../CellsProofs/Chemistry/BindingResponse.lean#L74)
- [CellsProofs.Chemistry.BindingResponse.total_strictMonoOn_free](../CellsProofs/Chemistry/BindingResponse.lean#L92)
- [CellsProofs.Chemistry.BindingResponse.response_posDef](../CellsProofs/Chemistry/BindingResponse.lean#L147)
- [CellsProofs.Chemistry.BindingResponse.masked_response_posDef](../CellsProofs/Chemistry/BindingResponse.lean#L161)
- [CellsProofs.Chemistry.BindingResponse.free_increment_le_total_increment](../CellsProofs/Chemistry/BindingResponse.lean#L178)
- [CellsProofs.Chemistry.BindingCurvature.defect](../CellsProofs/Chemistry/BindingCurvature.lean#L19)
- [CellsProofs.Chemistry.BindingCurvature.raw_nonneg](../CellsProofs/Chemistry/BindingCurvature.lean#L31)
- [CellsProofs.Chemistry.BindingCurvature.positive](../CellsProofs/Chemistry/BindingCurvature.lean#L41)
- [CellsProofs.Chemistry.BindingCurvature.common_entries](../CellsProofs/Chemistry/BindingCurvature.lean#L58)
- [CellsProofs.Chemistry.BindingCurvature.two_releases](../CellsProofs/Chemistry/BindingCurvature.lean#L64)
- [CellsProofs.Chemistry.BindingCurvature.excess](../CellsProofs/Chemistry/BindingCurvature.lean#L72)
- [CellsProofs.Chemistry.BindingCurvature.stored](../CellsProofs/Chemistry/BindingCurvature.lean#L79)
- [CellsProofs.Chemistry.BindingResolution.grouped](../CellsProofs/Chemistry/BindingResolution.lean#L22)
- [CellsProofs.Chemistry.BindingResolution.bounds](../CellsProofs/Chemistry/BindingResolution.lean#L29)
- [CellsProofs.Chemistry.BindingResolution.sub_tick](../CellsProofs/Chemistry/BindingResolution.lean#L49)
- [CellsProofs.Chemistry.BindingResolution.grid](../CellsProofs/Chemistry/BindingResolution.lean#L60)
- [CellsProofs.Chemistry.BindingResolution.matrix_grid](../CellsProofs/Chemistry/BindingResolution.lean#L80)
- [CellsProofs.Chemistry.BindingResolution.resolution](../CellsProofs/Chemistry/BindingResolution.lean#L95)
- [CellsProofs.Chemistry.BindingResolution.pattern_zero](../CellsProofs/Chemistry/BindingResolution.lean#L148)
- [CellsProofs.Chemistry.BindingResolution.equal_nearest](../CellsProofs/Chemistry/BindingResolution.lean#L222)
- [CellsProofs.Chemistry.BindingResolution.unequal_nearest](../CellsProofs/Chemistry/BindingResolution.lean#L230)
- [CellsProofs.Chemistry.BindingPivot.det_basis](../CellsProofs/Chemistry/BindingPivot.lean#L27)
- [CellsProofs.Chemistry.BindingPivot.det_inBasis](../CellsProofs/Chemistry/BindingPivot.lean#L31)
- [CellsProofs.Chemistry.BindingPivot.negative](../CellsProofs/Chemistry/BindingPivot.lean#L38)
- [CellsProofs.Chemistry.BindingPivot.replaced](../CellsProofs/Chemistry/BindingPivot.lean#L43)
- [CellsProofs.Chemistry.BindingPivot.retained](../CellsProofs/Chemistry/BindingPivot.lean#L48)
- [CellsProofs.Chemistry.BindingPivot.ratio_inBasis](../CellsProofs/Chemistry/BindingPivot.lean#L58)
- [CellsProofs.Chemistry.BindingPivot.compare](../CellsProofs/Chemistry/BindingPivot.lean#L75)
- [CellsProofs.Chemistry.BindingPivot.binding](../CellsProofs/Chemistry/BindingPivot.lean#L84)
- [CellsProofs.Chemistry.BindingPivot.interval_posDef](../CellsProofs/Chemistry/BindingPivot.lean#L115)
- [CellsProofs.Chemistry.BindingScale.free_lower](../CellsProofs/Chemistry/BindingScale.lean#L33)
- [CellsProofs.Chemistry.BindingScale.free_upper](../CellsProofs/Chemistry/BindingScale.lean#L48)
- [CellsProofs.Chemistry.BindingScale.variance_lower](../CellsProofs/Chemistry/BindingScale.lean#L63)
- [CellsProofs.Chemistry.BindingScale.project](../CellsProofs/Chemistry/BindingScale.lean#L91)
- [CellsProofs.Chemistry.BindingScale.diagonal](../CellsProofs/Chemistry/BindingScale.lean#L128)
- [CellsProofs.Chemistry.BindingScale.exclusive](../CellsProofs/Chemistry/BindingScale.lean#L152)
- [CellsProofs.Chemistry.BindingScale.bounds](../CellsProofs/Chemistry/BindingScale.lean#L185)
- [CellsProofs.Chemistry.BindingScale.move](../CellsProofs/Chemistry/BindingScale.lean#L225)
- [CellsProofs.Chemistry.BindingScale.scale_pos](../CellsProofs/Chemistry/BindingScale.lean#L236)
- [CellsProofs.Chemistry.BindingScale.inBasis](../CellsProofs/Chemistry/BindingScale.lean#L258)
- [CellsProofs.Chemistry.BindingScale.scale_eq](../CellsProofs/Chemistry/BindingScale.lean#L277)
- [CellsProofs.Chemistry.BindingScale.entry_error](../CellsProofs/Chemistry/BindingScale.lean#L302)
- [CellsProofs.Chemistry.BindingScale.relative_error](../CellsProofs/Chemistry/BindingScale.lean#L331)
- [CellsProofs.Chemistry.BindingScale.common_response](../CellsProofs/Chemistry/BindingScale.lean#L362)

Direct proof subject `cells.binding.rapid_binding@1`

Proof sources [Mathlib positive definite diagonal, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/LinearAlgebra/Matrix/PosDef.lean#L362-L370) · [Mathlib weighted positive semidefinite matrix product, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/LinearAlgebra/Matrix/PosDef.lean#L69-L76) · [Mathlib sum of a positive definite and a positive semidefinite matrix, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/LinearAlgebra/Matrix/PosDef.lean#L420-L426) · [Mathlib strict monotonicity from a positive derivative, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/MeanValue.lean#L382-L385) · [Mathlib monotonicity from a nonnegative derivative, imported for the finite concentration increment](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/MeanValue.lean#L413-L416) · [Mathlib Matrix.PosDef, imported and specialized to a nonzero direction](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/LinearAlgebra/Matrix/PosDef.lean#L330-L334) · [Mathlib Finset.sum_mul, imported to prove the normalization identity locally](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Ring/Finset.lean#L48-L49) · [Mathlib Finset.sum_nonneg, imported for centered squares of projected counts](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Group/Finset.lean#L115-L117) · [Mathlib sq_nonneg, imported to bound the effect of excess probability](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/Ring/Unbundled/Basic.lean#L685-L693) · [Mathlib Real.exp_one_near_20, imported to isolate nearest entries at unequal concentrations](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/ExponentialBounds.lean#L25-L30) · [Mathlib Real.exp_neg_one_lt_d9, imported for the small concentration bound](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/ExponentialBounds.lean#L44-L46) · [Mathlib Real.exp_nat_mul, imported for integer log concentrations](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Exponential.lean#L221-L222) · [Mathlib Real.exp_monotone, imported for both concentration bounds](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Complex/Exponential.lean#L297-L301) · [Mathlib div_le_div₀, imported for the bounds on each cross entry. The matrix spacing result is local](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L1212-L1215) · [Mathlib Matrix.cramer_apply, imported for a single column replacement](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/LinearAlgebra/Matrix/Adjugate.lean#L93) · [Mathlib Matrix.cramer_one, imported for the identity basis](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/LinearAlgebra/Matrix/Adjugate.lean#L117-L123) · [Mathlib Matrix.det_mul, imported for the change of basis](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/LinearAlgebra/Matrix/Determinant/Basic.lean#L134-L137) · [Mathlib Matrix.det_transpose, imported for the transposed basis](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/LinearAlgebra/Matrix/Determinant/Basic.lean#L200) · [Mathlib Matrix.PosDef.det_pos, imported to compare the normalized determinants](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/LinearAlgebra/Matrix/PosDef.lean#L478-L481) · [Mathlib Finset.mul_prod_erase, imported to separate the replaced diagonal](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Basic.lean#L724-L726) · [Mathlib Fin.sum_univ_three, imported to expand the quadratic form. The interval test is local](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Fin.lean#L126-L128) · [Mathlib Finset.single_le_sum, imported to retain the chosen free and released contributions](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Group/Finset.lean#L161-L165) · [Mathlib Fintype.sum_option, imported to separate the base form](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Fintype/BigOperators.lean#L97-L99) · [Mathlib Matrix.updateCol_apply, imported to relate the new coordinate to its column](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Matrix/RowCol.lean#L267-L271) · [Mathlib Matrix.dotProduct_mulVec, imported to project onto the new basis](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Matrix/Mul.lean#L662-L665) · [Mathlib sq_le_sq₀, imported for the scaled error of an entry](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/GroupWithZero/Unbundled/Basic.lean#L669) · [Mathlib Finset.abs_sum_le_sum_abs, imported to combine entry bounds. The two share tests and their response bound are local](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Group/Finset.lean#L234-L237)

Uses [Finite binding forms have normalized Boltzmann weights](binding-form-ensemble.md)

## Numerical comparison

**Failed.** [D589](../PROGRESS.md#d589-binding-curvature) gave 13 positive responses across 21 tests of vᵀHv. NumPy and compiled CPU JAX each gave three negative results. The differentiated residual gave two exact zeros. All 18 two-ligand matrices met the entry tolerance, including six that failed the sign test. All three matrices for the three-ligand case also missed the entry tolerance. At log concentrations (−36, −37), the four Hessian entries on each CPU path summed to −15/2⁵³ mM against a positive reference of about 3.80 × 10⁻¹⁶ mM. The [nearest-entry check](../PROGRESS.md#d589-binding-resolution) gave +14/2⁵⁵ mM at (−36, −37). At (−40, −40) and (−40, −41) all six matrices met the hypotheses of the storage limit. This includes the two positive Hessian sums at (−40, −40). A positive result alone cannot certify accuracy. At the three-ligand input both stored Hessians had negative determinant. In a [separate reference calculation](../PROGRESS.md#d589-binding-pivot) with w = (99, 77, 63), replacing columns 1, 2 and 3 before rounding gave 405, 729 and 729 positive definite matrices out of 729 symmetric choices each. The interval proof covered all intermediate values for columns 2 and 3. The [scaled error check](../PROGRESS.md#d589-binding-scale) bounds the relative error by 1.42 × 10⁻¹⁵ in every direction throughout the reference interval for column 3. Both stored engine Hessians gave negative responses along w. This fixed input leaves solver convergence open.

The standard controls still passed. NumPy, compiled JAX CPU and the differentiated conservation residual each matched all 303 entries of an 80-digit centered covariance across 80 S1–S7 states. The largest absolute error was 2.45 × 10⁻¹⁴ mM. All nine proton-release states had a negative H–Mg entry and a positive Mg diagonal. Checks included empty binders, unheld coordinates and a missing-covariance control. For free ligand of 0.25–4 mM and a single site with Kd = 1 mM, four finite total/free increment ratios matched the analytical values on compiled CPU. The empty buffer gave equality at each step. With 2 mM binder the ratios ranged from 2.067 to 1.133.

**Engine** `cells.binding.rapid_binding@1`

[Form fractions and raw covariance](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/reactions/rapid_binding.py#L100-L119) · [Residual and held response matrix](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/reactions/rapid_binding.py#L122-L142) · [Binder layout](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/reactions/rapid_binding.py#L546) · [Existing response controls](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/tests/unit/test_rapid_binding_kernel.py#L53-L98) · [Standard potentials and form counts](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/validation/core_seams/references/reference_inputs.json) · [Existing reference states](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/validation/core_seams/references/designs/core_seams_reference_values.json) · [Directional response and probability sum](https://github.com/Eidosoma/Cells/blob/985a42992c81d54c4aa8db26e90fbb9be1152508/lean/CellsProofs/Chemistry/BindingCurvature.lean#L19-L84) · [Exact positive definite response](https://github.com/Eidosoma/Cells/blob/985a42992c81d54c4aa8db26e90fbb9be1152508/lean/CellsProofs/Chemistry/BindingResponse.lean#L147-L158) · [Existing magnesium titration](https://github.com/Eidosoma/Cells/blob/985a42992c81d54c4aa8db26e90fbb9be1152508/lean/checks/data/ward1998_mgatp_titration.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/985a42992c81d54c4aa8db26e90fbb9be1152508/lean/checks/binding_response.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/985a42992c81d54c4aa8db26e90fbb9be1152508/lean/PROGRESS.md#d589-binding-curvature)

[Tested engine 5be84c2a9b3f](https://github.com/Eidosoma/Cells/commit/5be84c2a9b3f6055d79599f62f6f25fb72609867) · [Evidence checkpoint 985a42992c81](https://github.com/Eidosoma/Cells/commit/985a42992c81d54c4aa8db26e90fbb9be1152508)

**Engine** `cells.binding.rapid_binding@1`

[Form fractions and raw covariance](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/reactions/rapid_binding.py#L100-L119) · [Residual and held response matrix](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/reactions/rapid_binding.py#L122-L142) · [Binder layout](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/reactions/rapid_binding.py#L546) · [Stored matrices and directions](https://github.com/Eidosoma/Cells/blob/edd2b53d3aaecf0b96ce6efc38930362cbd3cbfd/lean/checks/binding_response.py) · [Two competing releases](https://github.com/Eidosoma/Cells/blob/edd2b53d3aaecf0b96ce6efc38930362cbd3cbfd/lean/CellsProofs/Chemistry/BindingCurvature.lean#L49-L68) · [Integer word model](https://github.com/Eidosoma/Cells/blob/edd2b53d3aaecf0b96ce6efc38930362cbd3cbfd/lean/CellsProofs/Chemistry/GardCache.lean#L17) · [Response spacing and nearest entries](https://github.com/Eidosoma/Cells/blob/edd2b53d3aaecf0b96ce6efc38930362cbd3cbfd/lean/CellsProofs/Chemistry/BindingResolution.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/edd2b53d3aaecf0b96ce6efc38930362cbd3cbfd/lean/checks/binding_resolution.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/edd2b53d3aaecf0b96ce6efc38930362cbd3cbfd/lean/PROGRESS.md#d589-binding-resolution)

[Tested engine 5be84c2a9b3f](https://github.com/Eidosoma/Cells/commit/5be84c2a9b3f6055d79599f62f6f25fb72609867) · [Evidence checkpoint edd2b53d3aae](https://github.com/Eidosoma/Cells/commit/edd2b53d3aaecf0b96ce6efc38930362cbd3cbfd)

**Engine** `cells.binding.rapid_binding@1`

[Form fractions and raw covariance](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/reactions/rapid_binding.py#L100-L119) · [Residual and held response matrix](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/reactions/rapid_binding.py#L122-L142) · [Binder layout](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/reactions/rapid_binding.py#L546) · [Stored three-ligand matrices](https://github.com/Eidosoma/Cells/blob/9a715238cf75566c8682c52f9672c2bce716651a/lean/checks/binding_response.py) · [Nearest entry test](https://github.com/Eidosoma/Cells/blob/9a715238cf75566c8682c52f9672c2bce716651a/lean/checks/binding_resolution.py) · [Positive definite response](https://github.com/Eidosoma/Cells/blob/9a715238cf75566c8682c52f9672c2bce716651a/lean/CellsProofs/Chemistry/BindingResponse.lean#L147-L158) · [Coordinate choice and interval test](https://github.com/Eidosoma/Cells/blob/9a715238cf75566c8682c52f9672c2bce716651a/lean/CellsProofs/Chemistry/BindingPivot.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/9a715238cf75566c8682c52f9672c2bce716651a/lean/checks/binding_pivot.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/9a715238cf75566c8682c52f9672c2bce716651a/lean/PROGRESS.md#d589-binding-pivot)

[Tested engine 5be84c2a9b3f](https://github.com/Eidosoma/Cells/commit/5be84c2a9b3f6055d79599f62f6f25fb72609867) · [Evidence checkpoint 9a715238cf75](https://github.com/Eidosoma/Cells/commit/9a715238cf75566c8682c52f9672c2bce716651a)

**Engine** `cells.binding.rapid_binding@1`

[Form fractions and raw covariance](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/reactions/rapid_binding.py#L100-L119) · [Residual and held response matrix](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/reactions/rapid_binding.py#L122-L142) · [Binder layout](https://github.com/Eidosoma/Cells/blob/5be84c2a9b3f6055d79599f62f6f25fb72609867/src/cells/laws/reactions/rapid_binding.py#L546) · [Stored three-ligand matrices](https://github.com/Eidosoma/Cells/blob/b4104e390f940fc8b9e89d26a912b25ccc07f7a6/lean/checks/binding_response.py) · [Nearest entry test](https://github.com/Eidosoma/Cells/blob/b4104e390f940fc8b9e89d26a912b25ccc07f7a6/lean/checks/binding_resolution.py) · [Positive definite response](https://github.com/Eidosoma/Cells/blob/b4104e390f940fc8b9e89d26a912b25ccc07f7a6/lean/CellsProofs/Chemistry/BindingResponse.lean#L147-L158) · [Coordinate choice and interval test](https://github.com/Eidosoma/Cells/blob/b4104e390f940fc8b9e89d26a912b25ccc07f7a6/lean/CellsProofs/Chemistry/BindingPivot.lean) · [Reference intervals and bases](https://github.com/Eidosoma/Cells/blob/b4104e390f940fc8b9e89d26a912b25ccc07f7a6/lean/checks/binding_pivot.py) · [Exclusive form counts](https://github.com/Eidosoma/Cells/blob/b4104e390f940fc8b9e89d26a912b25ccc07f7a6/lean/CellsProofs/Chemistry/BindingMultiplicity.lean#L36-L40) · [Covariance under a common shift](https://github.com/Eidosoma/Cells/blob/b4104e390f940fc8b9e89d26a912b25ccc07f7a6/lean/CellsProofs/Chemistry/BindingReference.lean#L54-L59) · [Diagonal scaling and error bound](https://github.com/Eidosoma/Cells/blob/b4104e390f940fc8b9e89d26a912b25ccc07f7a6/lean/CellsProofs/Chemistry/BindingScale.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/b4104e390f940fc8b9e89d26a912b25ccc07f7a6/lean/checks/binding_scale.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/b4104e390f940fc8b9e89d26a912b25ccc07f7a6/lean/PROGRESS.md#d589-binding-scale)

[Tested engine 5be84c2a9b3f](https://github.com/Eidosoma/Cells/commit/5be84c2a9b3f6055d79599f62f6f25fb72609867) · [Evidence checkpoint b4104e390f94](https://github.com/Eidosoma/Cells/commit/b4104e390f940fc8b9e89d26a912b25ccc07f7a6)

**Engine** `resolved_pump_tissue@3`, `rapid_binding@1`

[Form moments, conservation residual and Hessian](https://github.com/Eidosoma/Cells/blob/68ab12e7f57552fa551b103df1393a1e095cd001/src/cells/laws/reactions/rapid_binding.py#L100-L142) · [Inverse sensitivity of the closure](https://github.com/Eidosoma/Cells/blob/68ab12e7f57552fa551b103df1393a1e095cd001/src/cells/laws/reactions/rapid_binding.py#L450) · [Registered standard potentials and manufactured totals](https://github.com/Eidosoma/Cells/blob/68ab12e7f57552fa551b103df1393a1e095cd001/validation/core_seams/references/reference_inputs.json) · [Reference free concentrations](https://github.com/Eidosoma/Cells/blob/68ab12e7f57552fa551b103df1393a1e095cd001/validation/core_seams/references/designs/core_seams_reference_values.json) · [S1–S7 inverse sensitivity and central differences](https://github.com/Eidosoma/Cells/blob/68ab12e7f57552fa551b103df1393a1e095cd001/tests/unit/test_rapid_binding_kernel.py#L476) · [H/Mg tissue run](https://github.com/Eidosoma/Cells/blob/68ab12e7f57552fa551b103df1393a1e095cd001/tests/unit/test_rapid_binding_world_two_ligands.py#L31) · [Exact response proof](https://github.com/Eidosoma/Cells/blob/e9510ee6724149a27cfdb035bc03be59fae8bf36/lean/CellsProofs/Chemistry/BindingResponse.lean) · [Normalized form weights](https://github.com/Eidosoma/Cells/blob/e9510ee6724149a27cfdb035bc03be59fae8bf36/lean/CellsProofs/Chemistry/BindingEnsemble.lean) · [ATP titration markers](https://github.com/Eidosoma/Cells/blob/e9510ee6724149a27cfdb035bc03be59fae8bf36/lean/checks/data/ward1998_mgatp_titration.json) · [Independent Mg–ATP affinity](https://github.com/Eidosoma/Cells/blob/e9510ee6724149a27cfdb035bc03be59fae8bf36/lean/checks/data/mgatp_binding.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/e9510ee6724149a27cfdb035bc03be59fae8bf36/lean/checks/binding_response.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/e9510ee6724149a27cfdb035bc03be59fae8bf36/lean/PROGRESS.md#binding-ligand-response)

[Tested engine 68ab12e7f575](https://github.com/Eidosoma/Cells/commit/68ab12e7f57552fa551b103df1393a1e095cd001) · [Evidence checkpoint e9510ee67241](https://github.com/Eidosoma/Cells/commit/e9510ee6724149a27cfdb035bc03be59fae8bf36)

**Engine** `cells.rapid_binding@1`

[Conservation residual from the equilibrium form weights](https://github.com/Eidosoma/Cells/blob/1e40fc16ade2244aa45a3f18f3055dd60819a2e7/src/cells/laws/reactions/rapid_binding.py#L124) · [Construction of the single-site test network](https://github.com/Eidosoma/Cells/blob/1e40fc16ade2244aa45a3f18f3055dd60819a2e7/src/cells/laws/reactions/rapid_binding.py#L546) · [Finite total-ligand bound](https://github.com/Eidosoma/Cells/blob/22587f8d5e38ae18d775b7a65c91fb10e9277991/lean/CellsProofs/Chemistry/BindingResponse.lean) · [Observed ionized and total calcium in two albumin experiments](https://github.com/Eidosoma/Cells/blob/22587f8d5e38ae18d775b7a65c91fb10e9277991/lean/checks/data/paired_calibration_measurements.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/22587f8d5e38ae18d775b7a65c91fb10e9277991/lean/checks/binding_buffer_capacity.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/22587f8d5e38ae18d775b7a65c91fb10e9277991/lean/PROGRESS.md#paired-calibration-and-leaflet-packing)

[Tested engine 1e40fc16ade2](https://github.com/Eidosoma/Cells/commit/1e40fc16ade2244aa45a3f18f3055dd60819a2e7) · [Evidence checkpoint 22587f8d5e38](https://github.com/Eidosoma/Cells/commit/22587f8d5e38ae18d775b7a65c91fb10e9277991)

## Biological evidence

**Open.** ATP Mg occupancy and proton release during Mg titration, and the paired change in measured total and ionized calcium at fixed bovine albumin concentration.

- [At fixed albumin concentration near neutral pH, increasing measured free calcium by a finite amount requires at least as large an increase in total calcium.](../WET_LAB_EVIDENCE.md#pair-albumin-calcium-buffering) · Supported by both studies

Independent albumin experiments show total calcium rising by at least the free-calcium increment. The total-Mg slope and fixed-pH proton response in the separate ATP system remain open.

**Unit** change in fraction of ATP carrying Mg

### ward1998_mgatp_direction

Fixed 3 mM ATP at pH 7.2, 37 °C and ionic strength 0.15 M. Matched aliquots at each level supplied free Mg by fluorescence and aggregate occupancy by phosphorus NMR. The engine’s two-form comparison uses an independent apparent affinity from a muscle-like solution. [Zhang et al.](https://doi.org/10.1006/abio.1997.2238) Distinct squares at approximately 130 and 230 µM free Mg have bound/unbound ATP ratios of 4.2 and 8.7. These give Mg occupancies of 0.808 and 0.897. [Ward et al. (1998), Fig. 1](https://cds.ismrm.org/ismrm-1998/PDF6/p1693.pdf)

- **Evidence role** held out from fitting
- **Fit** Zhang et al. apparent Mg–ATP Kd of 87.4 µM at 37 °C and pH 7.2
- **Evaluation** Change in ATP Mg occupancy between the two Figure 1 samples
- **Excluded** Ward’s fitted line and all other markers
- **Observed** 0.089 change in fraction of ATP carrying Mg
- **Predicted** 0.127 change in fraction of ATP carrying Mg

Reading precision is about ±5 µM and ±0.1 in bound/unbound ratio. The figure pools seven runs and gives no pointwise sampling errors, run identities or measured total Mg.

The model gives the observed direction and overpredicts the increase by 3.7 percentage points. Solution compositions differ. The H–Mg cross-response remains open. [Dataset manifest](../checks/data/ward1998_mgatp_titration.json) · [Comparison verdict](../PROGRESS.md#binding-ligand-response)

### spicer1952_atp_acidification

The controlled variable was added magnesium salt. Bulk pH could change during the titration. The ATP curve and accompanying text record a pH decrease as magnesium salt was added to a 2.5 mM ATP solution. [Spicer (1952), Fig. 2, p. 304](https://doi.org/10.1016/S0021-9258(18)44837-5)

- **Evidence role** descriptive

Figure 2 gives no free-Mg measurement or proton-equivalent count. A temperature specific to the titration could not be verified.

The acidification supports the direction of proton release in this ATP preparation. A fixed-pH measurement is still needed to quantify the cross-response. [Dataset manifest](../checks/data/binding_equilibrium_measurements.json) · [Comparison verdict](../PROGRESS.md#binding-proton-release-observation)

### besarab1981_bsa_calcium@1

Bovine albumin 4.97 g/dL in retentate at 37 °C. Paired ion-selective electrode and atomic-absorption determinations. Table 1, retentate after filtration, ionized and total calcium columns [Besarab, DeGuzman and Swanson (1981), Table 1](https://doi.org/10.1136/jcp.34.12.1361)

- **Evidence role** descriptive

Duplicate ionized readings, other entries based on at least four measurements. Reported assay CVs 2.6% for ionized and 2.1% for total calcium. Pointwise errors and free Mg are unavailable.

At five dose levels total Ca increased from 1.03 to 3.23 mM and ionized Ca from 0.45 to 1.56 mM. Each of the four successive increases in total exceeded the corresponding free increment. [Dataset manifest](../checks/data/paired_calibration_measurements.json) · [Comparison verdict](../PROGRESS.md#paired-calibration-and-leaflet-packing)

### gunther1998_bsa_calcium@1

40 g/L bovine albumin with 2.7 mM palmitate at 37 °C. Ion-selective electrode and atomic absorption. Table 1, rows C and D, second page of the paper, Magnesium-Bulletin 20 (1998) [Günther and Ising (1998), Table 1, rows C and D](https://www.magnesium-ges.de/download/binding-of-mg2-and-ca2-to-serum-albumin-no-effect-of-free-fatty-acids/?wpdmdl=505#page=2)

- **Evidence role** descriptive

Nine measurements per condition pooled across a magnesium-addition series (0.2–4.15 mM). Values for free calcium are means ± SEM. No sampling error for total calcium is given.

At pH 7.324 and 7.323, free Ca rose from 0.416 ± 0.008 to 1.934 ± 0.023 mM and total Ca from 0.523 to 2.605 mM. The endpoint ratio was 1.37. Pooling across Mg additions limits a fixed-free-Mg interpretation. [Dataset manifest](../checks/data/paired_calibration_measurements.json) · [Comparison verdict](../PROGRESS.md#paired-calibration-and-leaflet-packing)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
