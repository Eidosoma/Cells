import CellsProofs.Chemistry.ReactionRelaxation

/-! # Four samples of a linear relaxation

Use a fixed affine readout of the continuous equilibrium linearization on a
finite interval. For a single stoichiometric direction, consecutive changes
at equal spacing have a common multiplier. This condition needs neither
a calibrated offset nor division by a measured difference.
-/

namespace CellsProofs.Chemistry.RelaxationReadout

open ReactionRelaxation ReactionSpectralBound
open scoped BigOperators

noncomputable section

/-- The determinant of three successive differences, in squared signal units. -/
def contrast (a b c d : ℝ) := (b - a) * (d - c) - (c - b)^2

private theorem constant {f : ℝ → ℝ} {l r : ℝ}
    (df : ∀ x ∈ Set.Icc l r, HasDerivAt f 0 x) {x y : ℝ}
    (hx : x ∈ Set.Icc l r) (hy : y ∈ Set.Icc l r) : f y = f x := by
  have b := (convex_Icc l r).norm_image_sub_le_of_norm_hasDerivWithin_le
    (f' := fun _ => (0 : ℝ)) (C := 0)
    (fun z hz => (df z hz).hasDerivWithinAt) (by simp) hx hy
  simpa [sub_eq_zero] using b

/-- A signal with exponentially relaxing derivative has zero contrast.
The rate may vanish and the observed signal may be constant. -/
theorem scalar_contrast {f g : ℝ → ℝ} {a h k : ℝ} (hh : 0 < h)
    (df : ∀ t ∈ Set.Icc a (a + 3 * h), HasDerivAt f (g t) t)
    (dg : ∀ t ∈ Set.Icc a (a + 3 * h), HasDerivAt g (-(k * g t)) t) :
    contrast (f a) (f (a + h)) (f (a + 2 * h)) (f (a + 3 * h)) = 0 := by
  have factor (t : ℝ) (ht : t ∈ Set.Icc a (a + 3 * h)) :
      HasDerivAt (fun u => Real.exp (k * u) * g u) 0 t := by
    convert (((hasDerivAt_id' t).const_mul k).exp.mul (dg t ht)) using 1
    ring
  let q := Real.exp (-(k * h))
  have diff (t : ℝ) (ht : t ∈ Set.Icc a (a + 2 * h)) :
      HasDerivAt (fun u => f (u + h) - q * f u) 0 t := by
    have h₀ : t ∈ Set.Icc a (a + 3 * h) := ⟨ht.1, by linarith [ht.2]⟩
    have h₁ : t + h ∈ Set.Icc a (a + 3 * h) := ⟨by linarith [ht.1], by linarith [ht.2]⟩
    have decay : g (t + h) = q * g t := by
      apply mul_left_cancel₀ (Real.exp_pos (k * (t + h))).ne'
      rw [constant factor h₀ h₁, ← mul_assoc]
      unfold q
      rw [← Real.exp_add, show k * (t + h) + -(k * h) = k * t by ring]
    have d := ((df (t + h) h₁).comp_add_const t h).sub ((df t h₀).const_mul q)
    rwa [decay, sub_self] at d
  have h₀ : a ∈ Set.Icc a (a + 2 * h) := ⟨le_rfl, by linarith⟩
  have h₁ : a + h ∈ Set.Icc a (a + 2 * h) := ⟨by linarith, by linarith⟩
  have h₂ : a + 2 * h ∈ Set.Icc a (a + 2 * h) := ⟨by linarith, le_rfl⟩
  have e := constant diff h₀ h₁
  have d := constant diff h₁ h₂
  rw [show a + h + h = a + 2 * h by ring] at e d
  rw [show a + 2 * h + h = a + 3 * h by ring] at d
  have step₁ : f (a + 2 * h) - f (a + h) = q * (f (a + h) - f a) := by linarith
  have step₂ : f (a + 3 * h) - f (a + 2 * h) = q * (f (a + 2 * h) - f (a + h)) := by linarith
  unfold contrast
  rw [step₂, step₁]
  ring

variable {S R : Type*} [Fintype S] [Fintype R]
variable (ν : R → S → ℝ) (j : R → ℝ) (n : S → ℝ)

private theorem rate_deriv {v : ℝ → S → ℝ} {t : ℝ} {u : S → ℝ}
    (dv : ∀ i, HasDerivAt (fun x => v x i) (-(u i)) t) (s : S) :
    HasDerivAt (fun x => relax ν j n (v x) s) (-(relax ν j n u s)) t := by
  unfold relax affinity
  rw [← neg_div, ← Finset.sum_neg_distrib]
  apply HasDerivAt.div_const
  apply HasDerivAt.sum
  intro r _
  rw [← mul_neg, ← Finset.sum_neg_distrib]
  apply HasDerivAt.const_mul
  apply HasDerivAt.sum
  intro i _
  rw [← mul_neg]
  exact (dv i).const_mul _

/-- A fixed affine measurement of a solution of v' = −L v has zero
four-sample contrast when the active stoichiometries are proportional. -/
theorem collinear_contrast (w : S → ℝ) (c : R → ℝ)
    (same : ∀ r, j r ≠ 0 → ∀ s, ν r s = c r * w s)
    (offset : ℝ) (coeff : S → ℝ) {v : ℝ → S → ℝ} {a h : ℝ} (hh : 0 < h)
    (flow : ∀ t ∈ Set.Icc a (a + 3 * h), ∀ i,
      HasDerivAt (fun x => v x i) (-(relax ν j n (v t) i)) t) :
    let f := fun t => offset + ∑ i, coeff i * v t i
    contrast (f a) (f (a + h)) (f (a + 2 * h)) (f (a + 3 * h)) = 0 := by
  intro f
  let g := fun t => ∑ i, coeff i * (-(relax ν j n (v t) i))
  apply scalar_contrast (g := g) (k := traceBound ν j n) hh
  · intro t ht
    exact (HasDerivAt.sum (u := Finset.univ)
      fun i _ => (flow t ht i).const_mul (coeff i)).const_add offset
  · intro t ht
    unfold g
    rw [Finset.mul_sum, ← Finset.sum_neg_distrib]
    apply HasDerivAt.sum
    intro i _
    have d := ((rate_deriv ν j n (flow t ht) i).neg).const_mul (coeff i)
    rw [collinear_square ν j n w c same] at d
    convert d using 1
    ring

/-- Two geometric decays. The amplitudes may have opposite signs. -/
theorem two_components (b A B p q : ℝ) :
    contrast (b + A + B) (b + A * p + B * q) (b + A * p^2 + B * q^2) (b + A * p^3 + B * q^3) =
      A * B * (p - 1) * (q - 1) * (p - q)^2 := by
  unfold contrast
  ring

private theorem gap_error {x y u v e : ℝ} (hx : |x - u| ≤ e) (hy : |y - v| ≤ e) :
    |(y - x) - (v - u)| ≤ 2 * e := by
  rw [show (y - x) - (v - u) = (y - v) + -(x - u) by ring]
  exact (abs_add_le _ _).trans (by rw [abs_neg]; linarith)

private theorem product_error {x z u w e : ℝ} (hx : |x - u| ≤ e) (hz : |z - w| ≤ e) :
    |x * z - u * w| ≤ e * (|x| + |z| + e) := by
  have he : 0 ≤ e := (abs_nonneg _).trans hz
  have hw : |w| ≤ |z| + e := by
    calc
      _ = |z + -(z - w)| := by ring_nf
      _ ≤ _ := (abs_add_le _ _).trans (by rw [abs_neg]; linarith)
  calc
    _ = |x * (z - w) + (x - u) * w| := by ring_nf
    _ ≤ |x * (z - w)| + |(x - u) * w| := abs_add_le _ _
    _ ≤ |x| * e + e * (|z| + e) := by
      rw [abs_mul, abs_mul]
      exact add_le_add (mul_le_mul_of_nonneg_left hz (abs_nonneg _))
        (mul_le_mul hx hw (abs_nonneg _) he)
    _ = _ := by ring

/-- A necessary test in the instrument's own units. The right side uses only
the four measured samples and a uniform absolute error allowance. It needs
no independence assumption and remains valid when one difference is zero. -/
theorem error_bound {a b c d A B C D e : ℝ} (null : contrast a b c d = 0)
    (ha : |A - a| ≤ e) (hb : |B - b| ≤ e) (hc : |C - c| ≤ e) (hd : |D - d| ≤ e) :
    |contrast A B C D| ≤ 2 * e * (|B - A| + 2 * |C - B| + |D - C|) + 8 * e^2 := by
  let x := B - A
  let y := C - B
  let z := D - C
  have h₁ := product_error (gap_error ha hb) (gap_error hc hd)
  have h₂ := product_error (gap_error hb hc) (gap_error hb hc)
  have eq : contrast A B C D =
      (x * z - (b - a) * (d - c)) + -(y * y - (c - b) * (c - b)) := by
    unfold contrast at *
    dsimp [x, y, z]
    linarith
  rw [eq]
  apply (abs_add_le _ _).trans
  rw [abs_neg]
  refine (add_le_add h₁ h₂).trans ?_
  exact le_of_eq (by ring)

/-- Worked example in arbitrary signal units. Even allowing a quarter-unit
error in each reading, no exact sequence with zero contrast is compatible. -/
theorem four_readings {a b c d : ℝ}
    (ha : |384 - a| ≤ 1 / 4) (hb : |272 - b| ≤ 1 / 4)
    (hc : |228 - c| ≤ 1 / 4) (hd : |209 - d| ≤ 1 / 4) :
    contrast a b c d ≠ 0 := by
  intro null
  have bound := error_bound null ha hb hc hd
  norm_num [contrast, abs_of_neg, abs_of_pos] at bound

end
end CellsProofs.Chemistry.RelaxationReadout
