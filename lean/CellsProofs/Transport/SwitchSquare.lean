import CellsProofs.Transport.SwitchRing

/-! # Conformation and direction at one fixed occupancy

Write the vertices in order 00, 10, 11, 01 (conformation, direction).
Edge increments are signed heat in units of k_B T. Trapped pairs can
lack an edge, so statements about rate ratios require positive rates.
-/

namespace CellsProofs.Transport.SwitchSquare

open CellsProofs.Transport.SwitchRing

noncomputable section

/-- A fixed column of the redraw table balances the two conformation weights. -/
theorem redraw (u v : ℝ) :
    Real.exp u * refresh (v - u) = Real.exp v * (1 - refresh (v - u)) :=
  refresh_balance u v

/-- The mark ratio and the redraw use the same *joint* weight when the
direction potential is included. The reference weight w can depend on k. -/
theorem mark {f r : ℝ} (hf : 0 < f) (hr : 0 < r) (w a b : ℝ)
    (gap : b - a = Real.log (f / r)) :
    Real.exp (w + a) * f = Real.exp (w + b) * r := by
  have step : w + b = (w + a) + Real.log (f / r) := by linarith
  rw [step, Real.exp_add (w+a) _, Real.exp_log (div_pos hf hr)]
  field_simp

/-- Evaluate the redraw gap from differences before combining its
pieces. A common baseline b cancels at every bound count k. -/
theorem centered (b u v p q k x y : ℝ) :
    ((b + v) + q * k + y) - ((b + u) + p * k + x) =
      (v - u) + (q - p) * k + (y - x) := by ring

/-- Invariance holds for each draw, including a draw exactly on
the strict decision threshold. -/
theorem shift_invariant (b u v draw : ℝ) :
    draw < refresh ((b + v) - (b + u)) ↔ draw < refresh (v - u) := by
  rw [show (b + v) - (b + u) = v - u by ring]

/-- The one square is the only independent cycle. Fix the additive
constant of a candidate potential at vertex 00. -/
theorem potential_iff (x y z t : ℝ) :
    (∃ a b c : ℝ, a = x ∧ b - a = y ∧ c - b = z ∧ -c = t) ↔
    x + y + z + t = 0 := by
  constructor
  · rintro ⟨a, b, c, ha, hb, hc, hd⟩
    linarith
  · intro h
    exact ⟨x, x + y, x + y + z, rfl, by ring, by ring, by linarith⟩

/-- a,b,c,d are the entries L00,L01,L10,L11. u,v include the
bound-copy slopes but have no direction dependence. -/
def cycle (coupled : Bool) (u v a b c d : ℝ) : ℝ :=
  let p := if coupled then v + c - (u + a) else v - u
  let q := if coupled then u + b - (v + d) else u - v
  p + (d - c) + q + (a - b)

theorem coupled_cycle (u v a b c d : ℝ) :
    cycle true u v a b c d = 0 := by
  simp only [cycle, if_true]
  ring

theorem uncoupled_cycle (u v a b c d : ℝ) :
    cycle false u v a b c d = (d - c) - (b - a) := by
  simp [cycle]
  ring

/-- In particular, turning off the direction terms in the redraw is
compatible with equilibrium exactly when the two mark odds agree. -/
theorem uncoupled_iff {f r g s : ℝ} (hf : 0 < f) (hr : 0 < r) (hg : 0 < g) (hs : 0 < s)
    (u v a b c d : ℝ) (gap₀ : b - a = Real.log (f / r)) (gap₁ : d - c = Real.log (g / s)) :
    cycle false u v a b c d = 0 ↔ f * s = g * r := by
  rw [uncoupled_cycle, sub_eq_zero, eq_comm, gap₀, gap₁, log_ratio hf hr, log_ratio hg hs]
  exact equal_ratios hf hr hg hs

/-- Independent of both row offsets, the joint cross ratio is the
interaction distinguishing the two directional odds. -/
theorem odds_interaction (u v a b c d : ℝ) :
    (Real.exp (u+a) * Real.exp (v+d)) / (Real.exp (u+b) * Real.exp (v+c)) =
      Real.exp (cycle false u v a b c d) := by
  rw [uncoupled_cycle, ← Real.exp_add, ← Real.exp_add, ← Real.exp_sub]
  congr 1
  ring

/-- Separately checking two row tolerances certifies the sum of their
budgets for the mixed kinetic cycle in real arithmetic. -/
theorem kinetic_error {a b c d e₀ e₁ ε : ℝ} (u v : ℝ)
    (h₀ : |e₀ - (b-a)| ≤ ε) (h₁ : |e₁ - (d-c)| ≤ ε) :
    |(v+c-(u+a)) + e₁ + (u+b-(v+d)) - e₀| ≤ 2 * ε := by
  rw [abs_le] at h₀ h₁ ⊢
  constructor <;> linarith

/-- Nearest rounding of two thirds of the least positive quantum goes up
to one quantum. Any grid point at or above two quanta is still farther. -/
theorem subnormal_nearest {q : ℝ} (hq : 0 < q) :
    |2*q/3 - q| < |2*q/3 - 0| ∧
    ∀ y : ℝ, 2*q ≤ y → |2*q/3 - q| < |2*q/3 - y| := by
  rw [abs_of_neg (show 2*q/3 - q < 0 by linarith)]
  constructor
  · rw [abs_of_pos (by linarith : 0 < 2*q/3 - 0)]
    linarith
  · intro y hy
    rw [abs_of_neg (by linarith : 2*q/3 - y < 0)]
    linarith

/-- Taking the log of that rounded quotient has a fixed error even
though both input rates may be normal. -/
theorem subnormal_gap {q : ℝ} (hq : 0 < q) :
    Real.log q - Real.log (2*q/3) = Real.log (3/2) := by
  rw [← Real.log_div hq.ne' (by positivity)]
  congr 1
  field_simp
  ring

end
end CellsProofs.Transport.SwitchSquare
