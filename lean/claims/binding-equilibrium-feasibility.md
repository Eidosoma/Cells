<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# Which ligand totals admit a positive binding equilibrium?

A finite binding ensemble has exactly one positive equilibrium if and only if every normalized nonnegative weighting of the held ligands leaves strictly positive room above the lowest projected binder inventories. Fixing the unheld activities gives the same criterion on the held rows. Positive held totals guarantee feasibility whenever each binder has a zero-count base form.

## Assumptions

- The model uses ideal activities, finite standard log weights, nonnegative binder totals and a finite nonempty set of chemically present forms per binder. Relative ligand counts are signed integers.
- Free concentrations are exponentials of finite real log concentrations in a common mM frame. Each unheld free concentration is fixed and positive.
- The existence proof uses every nonnegative direction in the unit simplex. The finite vertex claim proves the reduction for one and two ligands and for common lowest forms in any dimension. Engine enumeration and the finite Newton budget receive separate implementation checks.
- For the signed release example each binder has a zero-count form and a −1 form. The strict test uses exact integer ticks of one common unit. The concentration bracket also assumes a common release weight K and a nonpositive total H.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.BindingFeasibility.equilibrium_has_margin](../CellsProofs/Chemistry/BindingFeasibility.lean#L55)
- [CellsProofs.Chemistry.BindingFeasibility.equilibrium_of_margin](../CellsProofs/Chemistry/BindingFeasibility.lean#L216)
- [CellsProofs.Chemistry.BindingFeasibility.existsUnique_equilibrium_iff](../CellsProofs/Chemistry/BindingFeasibility.lean#L264)
- [CellsProofs.Chemistry.BindingFeasibility.existsUnique_held_equilibrium_iff](../CellsProofs/Chemistry/BindingFeasibility.lean#L306)
- [CellsProofs.Chemistry.BindingFeasibility.positive_totals_admit_equilibrium](../CellsProofs/Chemistry/BindingFeasibility.lean#L324)
- [CellsProofs.Chemistry.BindingFeasibility.release_iff](../CellsProofs/Chemistry/BindingFeasibility.lean#L349)
- [CellsProofs.Chemistry.BindingFeasibility.release_ticks_iff](../CellsProofs/Chemistry/BindingFeasibility.lean#L371)
- [CellsProofs.Chemistry.BindingFeasibility.release_total](../CellsProofs/Chemistry/BindingFeasibility.lean#L382)
- [CellsProofs.Chemistry.BindingFeasibility.release_bracket](../CellsProofs/Chemistry/BindingFeasibility.lean#L399)

Direct proof subject `cells.binding.rapid_binding@1`

Proof sources [Mathlib compactness of the ligand simplex, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Convex/Topology.lean#L74-L79) · [Mathlib extreme value theorem for a continuous potential, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Topology/Order/Compact.lean#L268-L276) · [Mathlib derivative at a local minimum, imported](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/LocalExtr/Basic.lean#L253-L255) · [Cells equilibrium total and uniqueness](../CellsProofs/Chemistry/BindingEquilibrium.lean) · [Imported Mathlib Equiv.sum_comp for reordered binder totals](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/BigOperators/Group/Finset/Defs.lean#L658-L660) · [Imported Mathlib two-term sum, the additive form of Fintype.prod_bool](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Data/Fintype/BigOperators.lean#L38-L40) · [Local specialization of the strict simplex criterion to one signed release step](https://github.com/Eidosoma/Cells/blob/0815fdf1be98d3fd8181507137f39f4a3a282dde/lean/CellsProofs/Chemistry/BindingFeasibility.lean#L264-L268)

Uses [Prescribed totals admit at most one binding equilibrium](binding-equilibrium-unique.md)

## Numerical comparison

**Failed.** [D583](../PROGRESS.md#d583-binding) still distinguishes equivalent binding references. Eight strictly positive H trace inputs were refused at tissue initialization. For three competing forms [the positive-margin test](../PROGRESS.md#d583-joint) agreed with rational arithmetic in 17/22 direct-kernel cases. The signed inputs do not pass the tissue parser.

[D582](../PROGRESS.md#d582-release) reproduced all five earlier direct-kernel discrepancies. Among 108 targeted permutations and neighboring inputs per backend, NumPy made 21 wrong decisions and compiled CPU JAX made 16. At exactly zero margin each admitted two of three orders. On 45 correctly admitted trials one step above the boundary examples, free H was about 11–42 times the positive root at a scale of 10⁻²² mM. This is a separate concentration diagnostic. The tissue parser refuses these signed starting inputs.

Earlier comparison. Across the 80 registered states, both CPU backends agreed with independent binder allocations on all 236 nonempty held-coordinate projections and all four C4 challenge cases. At float64 resolution both kernels admitted an exact zero margin and refused a positive margin of 2⁻⁵⁴ mM. NumPy also admitted a negative margin of −2⁻⁵³ mM which compiled JAX CPU refused. The current tissue parser rejects nonpositive H inventories.

**Engine** `cells.model.resolved_pump_tissue@3`, `cells.binding.rapid_binding@1`

[Form fractions and moments](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/rapid_binding.py#L100-L121) · [Held residual and response](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/rapid_binding.py#L122-L144) · [Potential and Newton search](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/rapid_binding.py#L171-L229) · [Free root and joint margin](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/rapid_binding.py#L230-L274) · [One-buffer comparison](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/rapid_proton_buffer.py#L80) · [Tissue stage read](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/kinds/proton_buffer.py#L383) · [Bound tissue state](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/tests/unit/test_proton_buffer_kind.py#L92) · [Tissue domain](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/kinds/proton_buffer.py#L91-L104) · [Release forms](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/validation/core_seams/references/reference_inputs.json#L14584-L14600) · [Binding reference fixtures](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/tests/unit/test_rapid_binding_kernel.py#L53-L77) · [Tissue fixture](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/tests/unit/test_rapid_binding_world.py#L232-L279) · [Change of reference](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/CellsProofs/Chemistry/BindingReference.lean) · [Signed balance and scalar bracket](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/CellsProofs/Chemistry/BindingFeasibility.lean) · [Signed test cases and scalar roots](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/checks/binding_feasibility.py#L138-L195) · [Three-ligand control module](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/checks/binding_vertices.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/checks/binding_reference.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/PROGRESS.md#d583-binding)

[Tested engine 97eba0c05b73](https://github.com/Eidosoma/Cells/commit/97eba0c05b73d5310ef1cc21900c5250c90bead6) · [Evidence checkpoint e1cece09fc23](https://github.com/Eidosoma/Cells/commit/e1cece09fc2359bb2acf174f8dc08d053aa2ee48)

**Engine** `cells.binding.rapid_binding@1`

[Solver and strict sign test](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/rapid_binding.py#L230-L260) · [Joint margin](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/rapid_binding.py#L261-L277) · [Direction enumeration](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/rapid_binding.py#L279-L339) · [Binder layout](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/src/cells/laws/reactions/rapid_binding.py#L546) · [Held-coordinate masks](https://github.com/Eidosoma/Cells/blob/97eba0c05b73d5310ef1cc21900c5250c90bead6/tests/unit/test_rapid_binding_kernel.py#L53-L77) · [Shared release budget and integer directions](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/CellsProofs/Chemistry/BindingDirections.lean) · [Existence criterion](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/CellsProofs/Chemistry/BindingFeasibility.lean) · [Direction and margin reference](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/checks/binding_vertices.py) · [CPU solver harness](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/checks/binding_feasibility.py) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/checks/binding_reference.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/e1cece09fc2359bb2acf174f8dc08d053aa2ee48/lean/PROGRESS.md#d583-joint)

[Tested engine 97eba0c05b73](https://github.com/Eidosoma/Cells/commit/97eba0c05b73d5310ef1cc21900c5250c90bead6) · [Evidence checkpoint e1cece09fc23](https://github.com/Eidosoma/Cells/commit/e1cece09fc2359bb2acf174f8dc08d053aa2ee48)

**Engine** `cells.model.resolved_pump_tissue@3`, `cells.binding.rapid_binding@1`

[Binding residual and scale](https://github.com/Eidosoma/Cells/blob/0815fdf1be98d3fd8181507137f39f4a3a282dde/src/cells/laws/reactions/rapid_binding.py#L122-L132) · [Newton iterations](https://github.com/Eidosoma/Cells/blob/0815fdf1be98d3fd8181507137f39f4a3a282dde/src/cells/laws/reactions/rapid_binding.py#L190-L229) · [Verdict and summation](https://github.com/Eidosoma/Cells/blob/0815fdf1be98d3fd8181507137f39f4a3a282dde/src/cells/laws/reactions/rapid_binding.py#L230-L274) · [Tissue domain](https://github.com/Eidosoma/Cells/blob/0815fdf1be98d3fd8181507137f39f4a3a282dde/src/cells/kinds/proton_buffer.py#L91-L104) · [Release forms](https://github.com/Eidosoma/Cells/blob/0815fdf1be98d3fd8181507137f39f4a3a282dde/validation/core_seams/references/reference_inputs.json#L14584-L14600) · [Binding reference fixtures](https://github.com/Eidosoma/Cells/blob/0815fdf1be98d3fd8181507137f39f4a3a282dde/tests/unit/test_rapid_binding_kernel.py#L53-L77) · [Tissue fixture](https://github.com/Eidosoma/Cells/blob/0815fdf1be98d3fd8181507137f39f4a3a282dde/tests/unit/test_rapid_binding_world.py#L232-L279) · [Feasibility and small-root bounds](https://github.com/Eidosoma/Cells/blob/df807b6656545446adad638bfcd318d0472910fb/lean/CellsProofs/Chemistry/BindingFeasibility.lean) · [Held-total equation](https://github.com/Eidosoma/Cells/blob/df807b6656545446adad638bfcd318d0472910fb/lean/CellsProofs/Chemistry/BindingEquilibrium.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/df807b6656545446adad638bfcd318d0472910fb/lean/checks/binding_feasibility.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/df807b6656545446adad638bfcd318d0472910fb/lean/PROGRESS.md#d582-release)

[Tested engine 0815fdf1be98](https://github.com/Eidosoma/Cells/commit/0815fdf1be98d3fd8181507137f39f4a3a282dde) · [Evidence checkpoint df807b665654](https://github.com/Eidosoma/Cells/commit/df807b6656545446adad638bfcd318d0472910fb)

**Engine** `resolved_pump_tissue@3`, `rapid_binding@1`

[Form weights, residual and convex potential](https://github.com/Eidosoma/Cells/blob/0310d9f0cfc758181c0ef145bb09d513f1ef69ec/src/cells/laws/reactions/rapid_binding.py#L12-L39) · [Numerical margin and verdict](https://github.com/Eidosoma/Cells/blob/0310d9f0cfc758181c0ef145bb09d513f1ef69ec/src/cells/laws/reactions/rapid_binding.py#L233-L277) · [Finite vertex enumeration](https://github.com/Eidosoma/Cells/blob/0310d9f0cfc758181c0ef145bb09d513f1ef69ec/src/cells/laws/reactions/rapid_binding.py#L284-L339) · [Tissue host domain for signed totals](https://github.com/Eidosoma/Cells/blob/0310d9f0cfc758181c0ef145bb09d513f1ef69ec/src/cells/kinds/proton_buffer.py#L83-L88) · [Registered counts and inventories](https://github.com/Eidosoma/Cells/blob/0310d9f0cfc758181c0ef145bb09d513f1ef69ec/validation/core_seams/references/reference_inputs.json) · [Independent frozen C4 reference margins](https://github.com/Eidosoma/Cells/blob/0310d9f0cfc758181c0ef145bb09d513f1ef69ec/validation/core_seams/references/designs/core_seams_reference_values.json) · [C4 kernel cases](https://github.com/Eidosoma/Cells/blob/0310d9f0cfc758181c0ef145bb09d513f1ef69ec/tests/unit/test_rapid_binding_kernel.py#L189-L273) · [Tissue fixtures and release-step scope](https://github.com/Eidosoma/Cells/blob/0310d9f0cfc758181c0ef145bb09d513f1ef69ec/tests/unit/test_rapid_binding_world.py#L231-L279) · [Exact feasibility proof](https://github.com/Eidosoma/Cells/blob/1d9fe4e10ac7a4a0a9d9e0edf9a3c0e0cb0a914a/lean/CellsProofs/Chemistry/BindingFeasibility.lean) · [Uniqueness of the held inventory solution](https://github.com/Eidosoma/Cells/blob/1d9fe4e10ac7a4a0a9d9e0edf9a3c0e0cb0a914a/lean/CellsProofs/Chemistry/BindingEquilibrium.lean) · [Measured optical saturation and calibration](https://github.com/Eidosoma/Cells/blob/1d9fe4e10ac7a4a0a9d9e0edf9a3c0e0cb0a914a/lean/checks/data/binding_feasibility_measurements.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/1d9fe4e10ac7a4a0a9d9e0edf9a3c0e0cb0a914a/lean/checks/binding_feasibility.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/1d9fe4e10ac7a4a0a9d9e0edf9a3c0e0cb0a914a/lean/PROGRESS.md#binding-equilibrium-feasibility)

[Tested engine 0310d9f0cfc7](https://github.com/Eidosoma/Cells/commit/0310d9f0cfc758181c0ef145bb09d513f1ef69ec) · [Evidence checkpoint 1d9fe4e10ac7](https://github.com/Eidosoma/Cells/commit/1d9fe4e10ac7a4a0a9d9e0edf9a3c0e0cb0a914a)

## Biological evidence

**Open.** Saturation of a measured bound-complex signal as metal is added to a known ligand inventory. Testing the strict equilibrium margin would require independent free ligand measurements.

An Fe–Par titration shows optical saturation. The same breakpoint was used to calibrate the ligand stock, and free iron was unmeasured.

**Unit** absorbance at 705 nm

### cortes2017_par_capacity

The authors added Fe(II) to 40 µM Par in 50 mM Na–MOPS and 100 mM NaCl. The two ratios correspond to about 20 and 32 µM added Fe(II). At pH 7.1 the trace reads about 0.39 at Fe:Par ratios of approximately 0.5 and 0.8. [Cortes et al. (2017), supporting Fig. S3b and p. S-4](https://s3-eu-west-1.amazonaws.com/pstorage-acs-6854636/8172722/ic7b00372_si_001.pdf#page=14)

- **Evidence role** descriptive
- **Evaluation** Shape of the bound-complex signal during titration
- **Excluded** An independently measured binding stoichiometry, free iron concentration, or threshold for strictly positive free ligand

Approximate graph readings. The panel reports no endpoint uncertainty, replicate count or measurement temperature.

The optical plateau is consistent with finite ligand capacity. Assigning one Fe per two ligands also set the working ligand concentration, so the endpoint cannot independently establish the stoichiometric boundary. [Dataset manifest](../checks/data/binding_feasibility_measurements.json) · [Comparison verdict](../PROGRESS.md#binding-equilibrium-feasibility)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
