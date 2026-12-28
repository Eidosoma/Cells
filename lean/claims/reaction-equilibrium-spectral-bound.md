<!-- Generated from lean/claims.json by scripts/generate_claims.py. -->

# A sparse bound on passive reaction relaxation at equilibrium

Passive equilibrium modes have nonnegative relaxation rates bounded by the smaller of the trace and maximum row estimates. For ideal reactions the derivative of the full three-stage SSPRK(3,3) map preserves conserved pools. Under the scaled bound it contracts the stock-weighted norm of any relative perturbation that changes an active log activity ratio to first order, and fixes every other perturbation. For a linear pair with equal coefficients, the forward turnover minus the reverse turnover equals the signed extent. This is positive on the stated interval when A > B.

If all active reaction vectors are proportional, every nonzero rate equals the trace. For a fixed affine signal of the continuous linearization, three consecutive equally spaced differences x, y, z obey xz = y². With absolute reading error at most ε, the measured |xz − y²| is at most 2ε(|x| + 2|y| + |z|) + 8ε².

## Assumptions

- Equilibrium amounts are positive. The one-way rates are nonnegative. The spectral statement applies to a real mode with nonzero perturbation.
- The step derivative uses fixed volume, positive reference amounts, ideal log activities, fixed coefficients and standard biases, and detailed balance for every included reaction. Disabled reactions may be omitted.
- For contraction there is at least one species, the step h is positive and h times the smaller sparse bound is at most one. The norm uses equilibrium amounts as weights. This gives a local result about derivatives.
- The four readings are equally spaced in time under one continuous linearized flow with a fixed readout. Each reading error is bounded in absolute value. The test is necessary only. A second mode may be invisible.
- The explicit extent uses a single A ⇌ B reaction with equal first-order coefficients. Strict positivity requires A > B and 0 < 2c ≤ 1, where c is the half-step times the coefficient.

## Lean proof

**Proved**

- [CellsProofs.Chemistry.ReactionSpectralBound.trace_energy_bound](../CellsProofs/Chemistry/ReactionSpectralBound.lean#L42)
- [CellsProofs.Chemistry.ReactionSpectralBound.row_energy_bound](../CellsProofs/Chemistry/ReactionSpectralBound.lean#L51)
- [CellsProofs.Chemistry.ReactionSpectralBound.mode_energy](../CellsProofs/Chemistry/ReactionSpectralBound.lean#L72)
- [CellsProofs.Chemistry.ReactionSpectralBound.rho_bound](../CellsProofs/Chemistry/ReactionSpectralBound.lean#L93)
- [CellsProofs.Chemistry.ReactionSpectralBound.ssprk_gain](../CellsProofs/Chemistry/ReactionSpectralBound.lean#L115)
- [CellsProofs.Chemistry.ReactionSpectralBound.linear_pair_extent](../CellsProofs/Chemistry/ReactionSpectralBound.lean#L131)
- [CellsProofs.Chemistry.ReactionSpectralBound.linear_pair_extent_pos](../CellsProofs/Chemistry/ReactionSpectralBound.lean#L147)
- [CellsProofs.Chemistry.ReactionRelaxation.log_tangent](../CellsProofs/Chemistry/ReactionRelaxation.lean#L27)
- [CellsProofs.Chemistry.ReactionRelaxation.route_tangent](../CellsProofs/Chemistry/ReactionRelaxation.lean#L37)
- [CellsProofs.Chemistry.ReactionRelaxation.stock_tangent](../CellsProofs/Chemistry/ReactionRelaxation.lean#L53)
- [CellsProofs.Chemistry.ReactionRelaxation.response_pairing](../CellsProofs/Chemistry/ReactionRelaxation.lean#L68)
- [CellsProofs.Chemistry.ReactionRelaxation.response_power](../CellsProofs/Chemistry/ReactionRelaxation.lean#L81)
- [CellsProofs.Chemistry.ReactionRelaxation.power_zero_iff](../CellsProofs/Chemistry/ReactionRelaxation.lean#L86)
- [CellsProofs.Chemistry.ReactionRelaxation.relax_zero_iff](../CellsProofs/Chemistry/ReactionRelaxation.lean#L94)
- [CellsProofs.Chemistry.ReactionRelaxation.sparse_step_bound](../CellsProofs/Chemistry/ReactionRelaxation.lean#L116)
- [CellsProofs.Chemistry.ReactionRelaxation.response_bound](../CellsProofs/Chemistry/ReactionRelaxation.lean#L135)
- [CellsProofs.Chemistry.ReactionRelaxation.euler_loss](../CellsProofs/Chemistry/ReactionRelaxation.lean#L164)
- [CellsProofs.Chemistry.ReactionRelaxation.stage_loss](../CellsProofs/Chemistry/ReactionRelaxation.lean#L198)
- [CellsProofs.Chemistry.ReactionRelaxation.increment_form](../CellsProofs/Chemistry/ReactionRelaxation.lean#L217)
- [CellsProofs.Chemistry.ReactionRelaxation.conserved](../CellsProofs/Chemistry/ReactionRelaxation.lean#L235)
- [CellsProofs.Chemistry.ReactionRelaxation.neutral](../CellsProofs/Chemistry/ReactionRelaxation.lean#L265)
- [CellsProofs.Chemistry.ReactionRelaxation.strict_loss_iff](../CellsProofs/Chemistry/ReactionRelaxation.lean#L278)
- [CellsProofs.Chemistry.ReactionRelaxation.ideal_step_tangent](../CellsProofs/Chemistry/ReactionRelaxation.lean#L331)
- [CellsProofs.Chemistry.ReactionRelaxation.collinear_square](../CellsProofs/Chemistry/ReactionRelaxation.lean#L373)
- [CellsProofs.Chemistry.ReactionRelaxation.collinear_rate](../CellsProofs/Chemistry/ReactionRelaxation.lean#L416)
- [CellsProofs.Chemistry.RelaxationReadout.scalar_contrast](../CellsProofs/Chemistry/RelaxationReadout.lean#L31)
- [CellsProofs.Chemistry.RelaxationReadout.collinear_contrast](../CellsProofs/Chemistry/RelaxationReadout.lean#L84)
- [CellsProofs.Chemistry.RelaxationReadout.two_components](../CellsProofs/Chemistry/RelaxationReadout.lean#L108)
- [CellsProofs.Chemistry.RelaxationReadout.error_bound](../CellsProofs/Chemistry/RelaxationReadout.lean#L138)
- [CellsProofs.Chemistry.RelaxationReadout.four_readings](../CellsProofs/Chemistry/RelaxationReadout.lean#L159)

Direct proof subject `cells.operator.local_species_reactions@1`, `cells.species_reaction.ideal_detailed_balance_mass_action@1`

Proof sources [Imported Mathlib finite Cauchy–Schwarz inequality, specialized to the stock and absolute stoichiometric weights](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Ring/Finset.lean#L182) · [Cells specializes the local SSPRK gain and proves the two-species extent by polynomial arithmetic](../CellsProofs/Chemistry/ReactionSpectralBound.lean#L115) · [Imported derivative of a finite sum, used for reaction and stock rates](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Add.lean#L188) · [Imported derivative of the log, specialized to relative stock changes](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/Log/Deriv.lean#L106) · [Imported criterion for a sum of nonnegative terms to vanish, applied to active reactions](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Algebra/Order/BigOperators/Group/Finset.lean#L145) · [Cells differentiates the three stages locally](../CellsProofs/Chemistry/ReactionRelaxation.lean#L331) · [Imported mean value bound, used for a constant on a finite interval](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/MeanValue.lean#L689) · [Imported exponential derivative for the integrating factor](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/SpecialFunctions/ExpDeriv.lean#L284) · [Imported derivative under a time shift](https://github.com/leanprover-community/mathlib4/blob/c44e0c8ee63ca166450922a373c7409c5d26b00b/Mathlib/Analysis/Calculus/Deriv/Shift.lean#L25) · [Cells derives the four-reading condition and the error bound locally](../CellsProofs/Chemistry/RelaxationReadout.lean#L84)

Uses [A saturable passive reaction keeps its Haldane equilibrium and flux direction](saturable-reaction-balance.md) · [Instantaneous ideal flux slope at equilibrium](ideal-flux-sensitivity.md)

## Numerical comparison

**Checked.** The [D580 network replay](../PROGRESS.md#d580-flux) matched the D577 output byte for byte in all eight cases. The [standalone gradients](ideal-flux-sensitivity.md) also passed on D580.

D577 passed all eight coupled operator checks in compiled CPU JAX. With both reactions active the positive rates were 2.68127 and 4.56873 s⁻¹. Activating one at a time gave 4.5 or 2.75 s⁻¹. Both disabled gave a fixed state. All 512 derivative entries matched within 5.56 × 10⁻¹⁷.

The D563 spectrum and rate output matched D556 exactly. On D556 the equilibrium spectrum and admission at hρ = 0.2 matched the D552 baseline. The five-mode range check remains pinned to D552.

On D552 the dense Jacobian, step-scaled spectrum and all seven admission and six transfer cases passed. The range driver covered five CPU execution modes. The complete composite runs below were last checked on D499.

The five-route Jacobian matched the dense reference. After D499 both CPU backends admitted the previously refused hρ = 0.2 step. All five execution modes matched seven admission and six transfer cases, including refusal at hρ = 4 and a positive 5 × 10⁻¹⁹ fmol transfer. Five complete one-tick runs gave the expected decisions and amounts.

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.ideal_detailed_balance_mass_action@1`

**Operators** `cells.operator.local_species_reactions@1`

[Passive ideal flux](https://github.com/Eidosoma/Cells/blob/b0607255524db8cc1eebab439e24ccd5964debba/src/cells/operators/species_reactions.py#L4438) · [Net and one-way rates](https://github.com/Eidosoma/Cells/blob/b0607255524db8cc1eebab439e24ccd5964debba/src/cells/operators/species_reactions.py#L4509) · [Gross consumption check](https://github.com/Eidosoma/Cells/blob/b0607255524db8cc1eebab439e24ccd5964debba/src/cells/operators/species_reactions.py#L4788) · [Three stages and extents](https://github.com/Eidosoma/Cells/blob/b0607255524db8cc1eebab439e24ccd5964debba/src/cells/operators/species_reactions.py#L4874) · [Local operator](https://github.com/Eidosoma/Cells/blob/b0607255524db8cc1eebab439e24ccd5964debba/src/cells/operators/species_reactions.py#L5868) · [Species fixture](https://github.com/Eidosoma/Cells/blob/b0607255524db8cc1eebab439e24ccd5964debba/validation/tissue/species_reactions_fixtures.py#L50) · [Closed passive control](https://github.com/Eidosoma/Cells/blob/b0607255524db8cc1eebab439e24ccd5964debba/tests/unit/test_species_reactions_halfstep.py#L479) · [Ideal flux derivative](https://github.com/Eidosoma/Cells/blob/6e9a8ae773136a6ec30895ac61d26ecbdb78e671/lean/CellsProofs/Chemistry/IdealFluxDerivative.lean) · [Sparse estimates](https://github.com/Eidosoma/Cells/blob/6e9a8ae773136a6ec30895ac61d26ecbdb78e671/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Coupled step derivative](https://github.com/Eidosoma/Cells/blob/6e9a8ae773136a6ec30895ac61d26ecbdb78e671/lean/CellsProofs/Chemistry/ReactionRelaxation.lean) · [Continuous signal test](https://github.com/Eidosoma/Cells/blob/6e9a8ae773136a6ec30895ac61d26ecbdb78e671/lean/CellsProofs/Chemistry/RelaxationReadout.lean) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/6e9a8ae773136a6ec30895ac61d26ecbdb78e671/lean/checks/ideal_reaction_limits.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/6e9a8ae773136a6ec30895ac61d26ecbdb78e671/lean/PROGRESS.md#d580-flux)

[Tested engine b0607255524d](https://github.com/Eidosoma/Cells/commit/b0607255524db8cc1eebab439e24ccd5964debba) · [Evidence checkpoint 6e9a8ae77313](https://github.com/Eidosoma/Cells/commit/6e9a8ae773136a6ec30895ac61d26ecbdb78e671)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.ideal_detailed_balance_mass_action@1`

**Operators** `cells.operator.local_species_reactions@1`

[Passive ideal flux](https://github.com/Eidosoma/Cells/blob/27b06af1d3a1de72676627854c20a89ebbd14e42/src/cells/operators/species_reactions.py#L4438) · [Net and one-way rates](https://github.com/Eidosoma/Cells/blob/27b06af1d3a1de72676627854c20a89ebbd14e42/src/cells/operators/species_reactions.py#L4509) · [Gross consumption check](https://github.com/Eidosoma/Cells/blob/27b06af1d3a1de72676627854c20a89ebbd14e42/src/cells/operators/species_reactions.py#L4788) · [Three stages and extents](https://github.com/Eidosoma/Cells/blob/27b06af1d3a1de72676627854c20a89ebbd14e42/src/cells/operators/species_reactions.py#L4874) · [Local operator](https://github.com/Eidosoma/Cells/blob/27b06af1d3a1de72676627854c20a89ebbd14e42/src/cells/operators/species_reactions.py#L5868) · [Species fixture](https://github.com/Eidosoma/Cells/blob/27b06af1d3a1de72676627854c20a89ebbd14e42/validation/tissue/species_reactions_fixtures.py#L50) · [Closed passive control](https://github.com/Eidosoma/Cells/blob/27b06af1d3a1de72676627854c20a89ebbd14e42/tests/unit/test_species_reactions_halfstep.py#L316) · [Ideal flux derivative](https://github.com/Eidosoma/Cells/blob/826018ab3664c5b2069c739d3c054ef9db5aa305/lean/CellsProofs/Chemistry/IdealFluxDerivative.lean) · [Sparse estimates](https://github.com/Eidosoma/Cells/blob/826018ab3664c5b2069c739d3c054ef9db5aa305/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Coupled step derivative](https://github.com/Eidosoma/Cells/blob/826018ab3664c5b2069c739d3c054ef9db5aa305/lean/CellsProofs/Chemistry/ReactionRelaxation.lean) · [Continuous signal test](https://github.com/Eidosoma/Cells/blob/826018ab3664c5b2069c739d3c054ef9db5aa305/lean/CellsProofs/Chemistry/RelaxationReadout.lean) · [Published relaxation times](https://github.com/Eidosoma/Cells/blob/826018ab3664c5b2069c739d3c054ef9db5aa305/lean/checks/data/reaction_relaxation.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/826018ab3664c5b2069c739d3c054ef9db5aa305/lean/checks/ideal_reaction_limits.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/826018ab3664c5b2069c739d3c054ef9db5aa305/lean/PROGRESS.md#d577-relaxation)

[Tested engine 27b06af1d3a1](https://github.com/Eidosoma/Cells/commit/27b06af1d3a1de72676627854c20a89ebbd14e42) · [Evidence checkpoint 826018ab3664](https://github.com/Eidosoma/Cells/commit/826018ab3664c5b2069c739d3c054ef9db5aa305)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Rates](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/operators/species_reactions.py#L5637) · [Spectral bound](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/operators/species_reactions.py#L5957) · [Stage heat](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/src/cells/operators/species_reactions.py#L6104) · [Reaction fixture](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/validation/tissue/species_reactions_fixtures.py#L50) · [Reaction layout](https://github.com/Eidosoma/Cells/blob/9be158d9a20d77ca1844c8819982e96870e8973b/tests/unit/test_species_reactions_halfstep.py#L60) · [Haldane and mixed heat proofs](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/CellsProofs/Chemistry/SaturableReaction.lean) · [Equilibrium spectrum proof](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Cases and publications](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/checks/saturable_reaction.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010/lean/PROGRESS.md#d563-replay)

[Tested engine 9be158d9a20d](https://github.com/Eidosoma/Cells/commit/9be158d9a20d77ca1844c8819982e96870e8973b) · [Evidence checkpoint 2cc22c6b9f5c](https://github.com/Eidosoma/Cells/commit/2cc22c6b9f5c2104ec7a7ed7b5cb413c77161010)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Signed net from complete turnovers](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/operators/species_reactions.py#L5671) · [Step-scaled spectrum](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/operators/species_reactions.py#L5833) · [Mixed-node share and stage fallback](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/src/cells/operators/species_reactions.py#L6196) · [Four-species counterexample](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/tests/unit/test_species_reactions_halfstep.py#L1466) · [Reaction layout](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/tests/unit/test_species_reactions_halfstep.py#L60) · [Species world](https://github.com/Eidosoma/Cells/blob/14952fb602e7e59139ac38e10836a6ed0965f6f5/validation/tissue/species_reactions_fixtures.py#L50) · [Haldane and mixed heat proofs](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Chemistry/SaturableReaction.lean) · [Equilibrium spectrum proof](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Cases and publications](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/saturable_reaction.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/PROGRESS.md#d556-pressure)

[Tested engine 14952fb602e7](https://github.com/Eidosoma/Cells/commit/14952fb602e7e59139ac38e10836a6ed0965f6f5) · [Evidence checkpoint 3c31973640da](https://github.com/Eidosoma/Cells/commit/3c31973640dae56484174f1e5ad42d8a2721885a)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Signed net from complete turnovers](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/species_reactions.py#L5637) · [Step-scaled spectrum](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/species_reactions.py#L5799) · [Mixed-node share and stage fallback](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/species_reactions.py#L6154) · [Four-species counterexample](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/tests/unit/test_species_reactions_halfstep.py#L1466) · [Reaction layout](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/tests/unit/test_species_reactions_halfstep.py#L60) · [Species world](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/validation/tissue/species_reactions_fixtures.py#L50) · [Haldane and mixed heat proofs](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Chemistry/SaturableReaction.lean) · [Equilibrium spectrum proof](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Cases and publications](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/saturable_reaction.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/PROGRESS.md#d552-replay)

[Tested engine a50fe008606d](https://github.com/Eidosoma/Cells/commit/a50fe008606de940dd27d6e7720cee2426a789fb) · [Evidence checkpoint 3c31973640da](https://github.com/Eidosoma/Cells/commit/3c31973640dae56484174f1e5ad42d8a2721885a)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[One-way rates](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/species_reactions.py#L5623) · [Step-scaled rate per stock](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/species_reactions.py#L5731) · [Admission](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/species_reactions.py#L5828) · [Integrated extent and heat](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/species_reactions.py#L5944) · [Gross amounts](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/src/cells/operators/species_reactions.py#L6418) · [Reaction layout](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/tests/unit/test_species_reactions_halfstep.py#L60) · [Species world](https://github.com/Eidosoma/Cells/blob/a50fe008606de940dd27d6e7720cee2426a789fb/validation/tissue/species_reactions_fixtures.py#L50) · [Equilibrium bound and signed extent](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Rate and layout helpers](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/saturable_reaction.py) · [Rate cases](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/checks/saturable_reaction_range.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/3c31973640dae56484174f1e5ad42d8a2721885a/lean/PROGRESS.md#d552-replay)

[Tested engine a50fe008606d](https://github.com/Eidosoma/Cells/commit/a50fe008606de940dd27d6e7720cee2426a789fb) · [Evidence checkpoint 3c31973640da](https://github.com/Eidosoma/Cells/commit/3c31973640dae56484174f1e5ad42d8a2721885a)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Public law and reacting world](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/docs/library/cells/operators/operator.local_species_reactions%401.md#L127) · [Signed net from the complete turnovers](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/operators/species_reactions.py#L2867) · [Step-scaled spectral bound](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/operators/species_reactions.py#L3031) · [Mixed-node heat choice](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/operators/species_reactions.py#L3324) · [Net rate and equilibrium derivative controls](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/tests/unit/test_species_reactions.py#L816) · [Four-species mixed control](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/tests/unit/test_species_reactions_halfstep.py#L1466) · [Species world fixture](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/validation/tissue/species_reactions_fixtures.py#L50) · [Haldane and mixed heat proofs](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/CellsProofs/Chemistry/SaturableReaction.lean) · [Equilibrium spectrum proof](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Cases and publications](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/checks/saturable_reaction.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/PROGRESS.md#fr89-landed-replay)

[Tested engine 7813b80b97ba](https://github.com/Eidosoma/Cells/commit/7813b80b97baaff8c53555ad4c112ceb907eb836) · [Evidence checkpoint 80f78261289c](https://github.com/Eidosoma/Cells/commit/80f78261289cf7a8b7d5ae956b24448ba0034ad8)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Step-scaled rate over stock](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/operators/species_reactions.py#L2963) · [Compiled stage admission](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/operators/species_reactions.py#L3060) · [Signed extent and stage heat](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/operators/species_reactions.py#L3144) · [One-way amounts](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/operators/species_reactions.py#L3517) · [Composite runner](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/src/cells/execution/runner.py#L469) · [Host overflow controls](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/tests/unit/test_species_reactions.py#L1007) · [Compiled regression controls](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/tests/unit/test_species_reactions_composition.py#L1223) · [Reaction layout fixture](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/tests/unit/test_species_reactions_halfstep.py#L60) · [Species world fixture](https://github.com/Eidosoma/Cells/blob/7813b80b97baaff8c53555ad4c112ceb907eb836/validation/tissue/species_reactions_fixtures.py#L50) · [Equilibrium bound and signed extent](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Rate and layout helpers](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/checks/saturable_reaction.py) · [Rate cases](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/checks/saturable_reaction_range.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/80f78261289cf7a8b7d5ae956b24448ba0034ad8/lean/PROGRESS.md#fr89-landed-replay)

[Tested engine 7813b80b97ba](https://github.com/Eidosoma/Cells/commit/7813b80b97baaff8c53555ad4c112ceb907eb836) · [Evidence checkpoint 80f78261289c](https://github.com/Eidosoma/Cells/commit/80f78261289cf7a8b7d5ae956b24448ba0034ad8)

**Engine** `cells.model.resolved_pump_composite@1`, `cells.species_reaction.reversible_saturable_detailed_balance@1`

**Operators** `cells.operator.local_species_reactions@1`

[Public law and reacting world](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/docs/library/cells/operators/operator.local_species_reactions%401.md#L127) · [Compiled reversible rate and complete turnovers](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/src/cells/operators/species_reactions.py#L2724) · [Sparse equilibrium bound and stage admission](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/src/cells/operators/species_reactions.py#L2885) · [Mixed-node heat choice](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/src/cells/operators/species_reactions.py#L3110) · [Four-species mixed control](https://github.com/Eidosoma/Cells/blob/37c5629f47ce04d0a34b66af953d795856e17212/tests/unit/test_species_reactions_halfstep.py#L1466) · [Haldane and mixed heat proofs](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/CellsProofs/Chemistry/SaturableReaction.lean) · [Equilibrium spectrum proof](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/CellsProofs/Chemistry/ReactionSpectralBound.lean) · [Cases and publications](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/checks/data/saturable_reaction.json) · [Comparison driver](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/checks/saturable_reaction.py) · [Recorded result](https://github.com/Eidosoma/Cells/blob/921981eb828cfa9cc9ba28ad19b74f5bc9254010/lean/PROGRESS.md#fr89-saturable-kinetics)

[Tested engine 37c5629f47ce](https://github.com/Eidosoma/Cells/commit/37c5629f47ce04d0a34b66af953d795856e17212) · [Evidence checkpoint 921981eb828c](https://github.com/Eidosoma/Cells/commit/921981eb828cfa9cc9ba28ad19b74f5bc9254010)

## Biological evidence

**Open.** Time scales in a binding signal after a temperature jump. A quantitative prediction needs the equilibrium composition, reaction directions, independent one-way rates and the detector response.

- [A binding mixture can show two distinct relaxation times after a temperature jump.](../WET_LAB_EVIDENCE.md#pair-binding-two-relaxation-times) · Supported by both studies

Ciatto et al. (1999) and Thomas et al. (1980) each resolved fast and slow binding responses. Neither study provides an independent rate prediction or a per-reading error bound for the four-sample test.

**Unit** ms

### ciatto1999_poly_a_proflavine@1

Proflavine binding to double-stranded poly(A) gave two relaxation times of 0.41 and 4.2 ms at 430 nm. With the polarizer at 55° the times were 0.38 and 4.6 ms. Fig. 4B, traces d and e, p. 2721. Table 1, p. 2720. [Ciatto et al. (1999)](https://doi.org/10.1016/S0006-3495(99)77105-5)

- **Evidence role** descriptive

Fig. 4B gives no replicate count or uncertainty for these times. The 55° trace controls for orientation in the same experiment.

Both time scales survive the optical control. Table 1 includes an independent equilibrium titration. The authors estimated microscopic rates from the relaxation series itself. [Dataset manifest](../checks/data/reaction_relaxation.json) · [Comparison verdict](../PROGRESS.md#d577-relaxation)

### thomas1980_ni_3_amp@1

For nickel(II) and 3′-AMP the authors resolved a fast response around 0.2 ms and a slower one around 3 ms in the same solutions. These are approximate time scales across pH and concentration settings. Results, p. 506, Fig. 3 and Table II. Equilibrium titrations in Table I. [Thomas, Frey and Stuehr (1980)](https://doi.org/10.1021/ic50204a045)

- **Evidence role** descriptive

The authors estimate ±20% for the fast time and less than 10% for the slow time. They give no standard error for this summary.

The titrations constrain equilibrium constants. The pH indicator couples to proton transfer, and kinetic parameters come from the relaxation experiments. Assigning the two signals to particular reaction steps requires a model. [Dataset manifest](../checks/data/reaction_relaxation.json) · [Comparison verdict](../PROGRESS.md#d577-relaxation)

[Claim index](../README.md#proof-index) · [Editable register](../claims.json)
