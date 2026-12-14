import Mathlib.Data.Matrix.Mul
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-! # Equilibrium constants around passive reaction cycles

At one site, `cells.operator.local_species_reactions@1` uses products minus reactants for
each column and one standard potential μ°/(RT) per species. Activities use
the same standard concentration throughout. -/

namespace CellsProofs.Chemistry.ReactionCycles

open Matrix

/-- At zero affinity the product-to-reactant activity quotient is exp(−ΔG°/RT).
The two log sums are the logarithms of the activity monomials in the passive rate. -/
theorem zero_affinity_iff_quotient (logReactants logProducts delta : ℝ) :
    logReactants - (logProducts + delta) = 0 ↔
      Real.exp logProducts / Real.exp logReactants = Real.exp (-delta) := by
  rw [← Real.exp_sub, Real.exp_eq_exp, sub_eq_zero, sub_eq_iff_eq_add, neg_add_eq_sub,
    eq_sub_iff_add_eq, eq_comm]

variable {Species Reaction : Type*} [Fintype Species] [Fintype Reaction]

/-- Dimensionless standard reaction energies, one per stoichiometric column. -/
noncomputable def standardEnergy (net : Matrix Species Reaction ℤ) (mu : Species → ℝ) :
    Reaction → ℝ :=
  mu ᵥ* net.map (Int.castRingHom ℝ)

/-- When all species return to their starting amounts, the signed extents
weight the standard reaction energies to zero, for any shared species potentials. -/
theorem cycle_energy_sum (net : Matrix Species Reaction ℤ) (mu : Species → ℝ)
    (extent : Reaction → ℝ) (closed : net.map (Int.castRingHom ℝ) *ᵥ extent = 0) :
    ∑ r, standardEnergy net mu r * extent r = 0 := by
  change (mu ᵥ* net.map (Int.castRingHom ℝ)) ⬝ᵥ extent = 0
  rw [← Matrix.dotProduct_mulVec, closed, dotProduct_zero]

/-- Wegscheider's product for signed integer traversals of the passive routes.
A negative count takes the reciprocal of that route's equilibrium constant. -/
theorem wegscheider_product (net : Matrix Species Reaction ℤ) (mu : Species → ℝ)
    (turns : Reaction → ℤ) (closed : net *ᵥ turns = 0) :
    (∏ r, Real.exp (-standardEnergy net mu r) ^ turns r) = 1 := by
  let cast := Int.castRingHom ℝ
  have realClosed : net.map cast *ᵥ (cast ∘ turns) = 0 := by
    funext s
    rw [← cast.map_mulVec, closed]
    exact cast.map_zero
  have energy : ∑ r, standardEnergy net mu r * (turns r : ℝ) = 0 :=
    cycle_energy_sum net mu (cast ∘ turns) realClosed
  calc
    _ = Real.exp (∑ r, -(standardEnergy net mu r * (turns r : ℝ))) := by
      rw [Real.exp_sum]
      simp only [← neg_mul, Real.exp_mul, Real.rpow_intCast]
    _ = 1 := by rw [Finset.sum_neg_distrib, energy, neg_zero, Real.exp_zero]

/-- Adding an independent energy offset to one route leaves its signed extent
times the offset as the residual around an otherwise closed cycle. -/
theorem cycle_energy_one_offset [DecidableEq Reaction] (net : Matrix Species Reaction ℤ)
    (mu : Species → ℝ) (extent : Reaction → ℝ) (closed : net.map (Int.castRingHom ℝ) *ᵥ extent = 0)
    (route : Reaction) (offset : ℝ) :
    (∑ r, (standardEnergy net mu r + if r = route then offset else 0) * extent r) =
      offset * extent route := by
  simp [add_mul, Finset.sum_add_distrib, cycle_energy_sum net mu extent closed, ite_mul]

/-- Propagate independent bounds on the extracted log quotients to the
signed log product. Bounds on each extraction are hypotheses. -/
theorem log_cycle_bound (net : Matrix Species Reaction ℤ) (mu : Species → ℝ)
    (extent : Reaction → ℝ) (closed : net.map (Int.castRingHom ℝ) *ᵥ extent = 0)
    (q tol : Reaction → ℝ) (h : ∀ r, |q r + standardEnergy net mu r| ≤ tol r) :
    |∑ r, q r * extent r| ≤ ∑ r, tol r * |extent r| := by
  have same : (∑ r, (q r + standardEnergy net mu r) * extent r) =
      ∑ r, q r * extent r := by
    simp only [add_mul, Finset.sum_add_distrib, cycle_energy_sum net mu extent closed, add_zero]
  rw [← same]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum ?_)
  intro r _
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_right (h r) (abs_nonneg _)

/-- Repeated estimates for the same reaction admit one energy exactly when every
lower endpoint is below or equal to every upper endpoint. Touching bands are allowed. -/
theorem common_reference_iff {ι : Type*} (refs : Finset ι) (hn : refs.Nonempty)
    (lower upper : ι → ℝ) :
    (∃ μ : ℝ, ∀ i ∈ refs, lower i ≤ μ ∧ μ ≤ upper i) ↔
      ∀ i ∈ refs, ∀ j ∈ refs, lower i ≤ upper j := by
  constructor
  · rintro ⟨μ, h⟩ i hi j hj
    exact (h i hi).1.trans (h j hj).2
  · intro h
    obtain ⟨i, hi, maximal⟩ := refs.exists_max_image lower hn
    exact ⟨lower i, fun j hj => ⟨maximal j hj, h i hi j hj⟩⟩

end CellsProofs.Chemistry.ReactionCycles
