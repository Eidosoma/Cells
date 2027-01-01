import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith

/-! # A conservative separating plane for two moving segments (D606)

All spatial quantities have the same length unit. The two arc parameters
are independent. The time parameter is common to the two segments. The
projection floor must hold in exact arithmetic after deducting any
overestimate in the computed corner projections.
-/

namespace CellsProofs.Transport.SweptClearance

open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def point (A : E × E) (s : ℝ) : E := (1-s) • A.1 + s • A.2

noncomputable def sweep (A₀ A₁ : E × E) (s t : ℝ) : E :=
  point (point A₀ s, point A₁ s) t

/-- The four endpoint differences at one time face. -/
def corners (A B : E × E) (d : E) (b : ℝ) : Prop :=
  b ≤ ⟪d, A.1 - B.1⟫ ∧ b ≤ ⟪d, A.1 - B.2⟫ ∧
  b ≤ ⟪d, A.2 - B.1⟫ ∧ b ≤ ⟪d, A.2 - B.2⟫

private theorem blend {x y b t : ℝ} (ht : t ∈ Set.Icc (0:ℝ) 1)
    (a : b ≤ x) (c : b ≤ y) : b ≤ (1-t)*x + t*y := by
  have h := add_le_add (mul_le_mul_of_nonneg_left a (sub_nonneg.mpr ht.2))
    (mul_le_mul_of_nonneg_left c ht.1)
  linarith

/-- A single direction bounds the whole product of the two segments. -/
theorem face {A B : E × E} {d : E} {b s u : ℝ} (h : corners A B d b)
    (hs : s ∈ Set.Icc (0:ℝ) 1) (hu : u ∈ Set.Icc (0:ℝ) 1) :
    b ≤ ⟪d, point A s - point B u⟫ := by
  rcases h with ⟨h₀₀, h₀₁, h₁₀, h₁₁⟩
  have p := blend hs (blend hu h₀₀ h₀₁) (blend hu h₁₀ h₁₁)
  simp only [point, inner_sub_right, inner_add_right, real_inner_smul_right] at p ⊢
  linarith only [p]

/-- Interpolate the two faces at the same time. The proof needs neither
a closest-point solver nor completeness of the search over directions. -/
theorem projected {A₀ A₁ B₀ B₁ : E × E} {d : E} {b s u t : ℝ}
    (h₀ : corners A₀ B₀ d b) (h₁ : corners A₁ B₁ d b)
    (hs : s ∈ Set.Icc (0:ℝ) 1) (hu : u ∈ Set.Icc (0:ℝ) 1)
    (ht : t ∈ Set.Icc (0:ℝ) 1) :
    b ≤ ⟪d, sweep A₀ A₁ s t - sweep B₀ B₁ u t⟫ := by
  have p := blend ht (face h₀ hs hu) (face h₁ hs hu)
  simp only [sweep, point, inner_sub_right, inner_add_right, real_inner_smul_right] at p ⊢
  linarith only [p]

/-- Any direction of norm at most one supplies a distance lower bound. -/
theorem eight_corners {A₀ A₁ B₀ B₁ : E × E} {d : E} {b s u t : ℝ}
    (hd : ‖d‖ ≤ 1) (h₀ : corners A₀ B₀ d b) (h₁ : corners A₁ B₁ d b)
    (hs : s ∈ Set.Icc (0:ℝ) 1) (hu : u ∈ Set.Icc (0:ℝ) 1)
    (ht : t ∈ Set.Icc (0:ℝ) 1) :
    b ≤ ‖sweep A₀ A₁ s t - sweep B₀ B₁ u t‖ :=
  (projected h₀ h₁ hs hu ht).trans ((real_inner_le_norm d _).trans
    (mul_le_of_le_one_left (norm_nonneg _) hd))

/-- An attainable difference w whose projection on every corner is
at least its squared norm certifies the exact minimum. All comparisons
in the premise use unnormalized products, including when w = 0. -/
theorem witness {A₀ A₁ B₀ B₁ : E × E} {w : E} {s u t : ℝ}
    (h₀ : corners A₀ B₀ w (‖w‖^2)) (h₁ : corners A₁ B₁ w (‖w‖^2))
    (hs : s ∈ Set.Icc (0:ℝ) 1) (hu : u ∈ Set.Icc (0:ℝ) 1)
    (ht : t ∈ Set.Icc (0:ℝ) 1) :
    ‖w‖ ≤ ‖sweep A₀ A₁ s t - sweep B₀ B₁ u t‖ := by
  by_cases h : w = 0
  · rw [h, norm_zero]
    exact norm_nonneg _
  have bound := (projected h₀ h₁ hs hu ht).trans (real_inner_le_norm w _)
  rw [sq] at bound
  exact (mul_le_mul_iff_of_pos_left (norm_pos_iff.mpr h)).mp bound

omit [InnerProductSpace ℝ E] in
/-- Retry and centroid candidates each need their own additive projection
allowance. Subtract the full clearance cost (diameter and padding) and
the bound on the difference between the true curve and its chord. -/
theorem retry {chord actual : E} {base alt δ ε gap cost : ℝ}
    (centroid : base - δ ≤ ‖chord‖) (plane : alt - ε ≤ ‖chord‖)
    (approximation : ‖chord - actual‖ ≤ gap) :
    max (base - δ) (max 0 (alt - ε)) - gap - cost ≤ ‖actual‖ - cost := by
  have both := max_le centroid (max_le (norm_nonneg chord) plane)
  linarith only [both, norm_sub_norm_le chord actual, approximation]

/-- Three rounded products and two rounded additions. Even when the
projection is zero, the absolute product terms need not be small. -/
theorem dot_error {x y z a b c p q e₁ e₂ e₃ e₄ e₅ : ℝ}
    (ha : |a - x| ≤ e₁) (hb : |b - y| ≤ e₂) (hc : |c - z| ≤ e₃)
    (hp : |p - (a+b)| ≤ e₄) (hq : |q - (p+c)| ≤ e₅) :
    |q - (x+y+z)| ≤ e₁ + e₂ + e₃ + e₄ + e₅ := by
  rw [abs_le] at *
  constructor <;> linarith

end CellsProofs.Transport.SweptClearance
