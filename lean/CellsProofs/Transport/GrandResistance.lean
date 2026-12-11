import Mathlib.LinearAlgebra.Matrix.SchurComplement

/-! # Force-free propulsion with a positive-definite grand resistance
Body and shaft coordinates and their conjugate forces use consistent SI units.
The implementation solves the body block in equilibrated coordinates.
-/

namespace CellsProofs.Transport.GrandResistance

open Matrix
open scoped Matrix

variable {I G : Type*} [Fintype I] [DecidableEq I] [Fintype G]
variable {A : Matrix I I ℝ} {B : Matrix I G ℝ} {D : Matrix G G ℝ}

noncomputable section

def velocity (A : Matrix I I ℝ) (B : Matrix I G ℝ) (ω : G → ℝ) :=
  -((A⁻¹ * B) *ᵥ ω)

def effective (A : Matrix I I ℝ) (B : Matrix I G ℝ) (D : Matrix G G ℝ) :=
  D - Bᴴ * A⁻¹ * B

omit [DecidableEq I] in
theorem body_posDef (h : (fromBlocks A B Bᴴ D).PosDef) : A.PosDef := by
  refine ⟨(isHermitian_fromBlocks_iff.mp h.1).1, fun v hv => ?_⟩
  have hn : Sum.elim v (0 : G → ℝ) ≠ 0 := by
    intro he
    apply hv
    exact funext (fun i => congrFun he (Sum.inl i))
  simpa [Function.star_sumElim, fromBlocks_mulVec, sumElim_dotProduct_sumElim] using h.2 _ hn

theorem zero_body_force (h : (fromBlocks A B Bᴴ D).PosDef) (ω : G → ℝ) :
    A *ᵥ velocity A B ω + B *ᵥ ω = 0 := by
  letI := (body_posDef h).isUnit.invertible
  simp [velocity, mulVec_neg, mulVec_mulVec, ← Matrix.mul_assoc, mul_nonsing_inv]

theorem force_free_power (h : (fromBlocks A B Bᴴ D).PosDef) (ω : G → ℝ) :
    let speed := Sum.elim (velocity A B ω) ω
    dotProduct (star speed) ((fromBlocks A B Bᴴ D) *ᵥ speed) =
      dotProduct (star ω) (effective A B D *ᵥ ω) := by
  letI := (body_posDef h).isUnit.invertible
  dsimp only
  simp only [dotProduct_mulVec, schur_complement_eq₁₁ B D _ _ (body_posDef h).1,
    velocity, neg_add_cancel, dotProduct_zero, zero_add, effective]

theorem effective_posDef (h : (fromBlocks A B Bᴴ D).PosDef) : (effective A B D).PosDef := by
  refine ⟨(IsHermitian.fromBlocks₁₁ B D (body_posDef h).1).mp h.1, fun ω hω => ?_⟩
  have hn : Sum.elim (velocity A B ω) ω ≠ 0 := by
    intro he
    apply hω
    exact funext (fun s => congrFun he (Sum.inr s))
  rw [← force_free_power h ω]
  exact h.2 _ hn

end
end CellsProofs.Transport.GrandResistance
