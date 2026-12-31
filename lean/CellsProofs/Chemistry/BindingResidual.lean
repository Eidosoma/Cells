import CellsProofs.Chemistry.BindingFreePool
import Mathlib.Algebra.Order.Monovary
import Mathlib.Analysis.Calculus.Deriv.Inv

/-! # Test free ligand concentrations at a single empty-binder trial

Each binder has one site and each occupied form carries one ligand.
All concentrations use mM. For trial t > 0 scale the signed balance
error by t times the slope of the balance at t. Two monotonicities of
the secant give bounds on the true empty concentration without a
second solve, even if the trial is far from equilibrium. -/

namespace CellsProofs.Chemistry.BindingResidual

open BindingFreePool Real
noncomputable section

variable {L : Type*} [Fintype L]
variable {T K K₀ K₁ : L → ℝ} {B b t l h : ℝ}

/-- Positive when the trial is below equilibrium. -/
def score (B : ℝ) (T K : L → ℝ) (t : ℝ) : ℝ :=
  (available B T K t - t) / (t * factor T K K t t)

/-- The denominator is the trial concentration times the derivative
of the required minus available binder. -/
theorem derivative (hK : ∀ j, 0 ≤ K j) (ht : 0 < t) :
    HasDerivAt (fun y => y - available B T K y) (factor T K K t t) t := by
  have one (j : L) : HasDerivAt (fun y => free T K y j)
      (-(K j * free T K t j / (1 + K j*t))) t := by
    have hk := hK j
    have den : 1 + K j*t ≠ 0 := by positivity
    have d := (((hasDerivAt_id' t).const_mul (K j)).const_add 1)
    convert (hasDerivAt_const t (T j)).div d den using 1
    unfold free
    field_simp
    ring
  have sum := (HasDerivAt.sum (u := Finset.univ) fun j _ => one j).const_add (B - ∑ j, T j)
  simpa only [available, factor, Finset.sum_neg_distrib, sub_neg_eq_add] using
    (hasDerivAt_id' t).sub sum

private theorem positive (hT : ∀ j, 0 < T j) (hK : ∀ j, 0 ≤ K j) (ht : 0 < t) :
    0 < factor T K K t t := by
  apply add_pos_of_pos_of_nonneg zero_lt_one
  apply Finset.sum_nonneg
  intro j _
  have := hT j
  have := hK j
  unfold free
  positivity

/-- For trial t fixed, the secant slope D(z) decreases with z,
while z D(z) increases. The latter controls a relative error even
when the empty-binder concentrations have very different sizes. -/
theorem slopes (hT : ∀ j, 0 < T j) (hK : ∀ j, 0 ≤ K j) (ht : 0 < t) :
    AntitoneOn (factor T K K t) (Set.Ici 0) ∧
    MonotoneOn (fun z => z * factor T K K t z) (Set.Ici 0) := by
  constructor
  · intro x hx y _ hxy
    apply add_le_add le_rfl
    apply Finset.sum_le_sum
    intro j _
    have hk := hK j
    have hu := hT j
    have h : 0 ≤ x := hx
    unfold free
    exact div_le_div_of_nonneg_left (by positivity) (by positivity)
      (add_le_add le_rfl (mul_le_mul_of_nonneg_left hxy hk))
  · intro x hx y hy hxy
    simp only [factor, mul_add, mul_one, Finset.mul_sum]
    apply add_le_add hxy
    apply Finset.sum_le_sum
    intro j _
    have hk := hK j
    have hu := hT j
    have h : 0 ≤ x := hx
    have g : 0 ≤ y := hy
    have hf : 0 ≤ K j * free T K t j := by unfold free; positivity
    rw [← mul_div_assoc, ← mul_div_assoc, div_le_div_iff₀ (by positivity) (by positivity)]
    linear_combination K j * free T K t j * hxy

/-- The signed error divided by the true and the trial amounts
bounds the score from below and above, respectively. -/
theorem signed (hT : ∀ j, 0 < T j) (hK : ∀ j, 0 ≤ K j) (ht : 0 < t)
    (hb : 0 < b) (root : available B T K b = b) :
    (b-t)/b ≤ score B T K t ∧ score B T K t ≤ (b-t)/t := by
  obtain ⟨down, up⟩ := slopes hT hK ht
  have mono : MonotoneOn (fun y : ℝ => y) (Set.Ici 0) := monotone_id.monotoneOn _
  have d := positive hT hK ht
  unfold score
  rw [secant hK hb.le root ht.le, div_le_div_iff₀ hb (by positivity),
    div_le_div_iff₀ (by positivity) ht]
  constructor
  · have h := (mono.monovaryOn up).sub_mul_sub_nonneg
      (Set.mem_Ici.mpr hb.le) (Set.mem_Ici.mpr ht.le)
    linear_combination h
  · have h := (mono.antivaryOn down).sub_mul_sub_nonpos
      (Set.mem_Ici.mpr hb.le) (Set.mem_Ici.mpr ht.le)
    linear_combination t * h

/-- Bound the signed score with interval-valued association coefficients.
Checking each endpoint of the positive denominator works for both
signs of the numerator. -/
theorem round_out (hT : ∀ j, 0 < T j) (hk : ∀ j, 0 ≤ K₀ j)
    (kl : ∀ j, K₀ j ≤ K j) (kh : ∀ j, K j ≤ K₁ j) (ht : 0 < t)
    (low : ∀ d ∈ ({t * factor T K₀ K₁ t t, t * factor T K₁ K₀ t t} : Set ℝ),
      l * d ≤ available B T K₁ t - t)
    (high : ∀ d ∈ ({t * factor T K₀ K₁ t t, t * factor T K₁ K₀ t t} : Set ℝ),
      available B T K₀ t - t ≤ h * d) :
    l ≤ score B T K t ∧ score B T K t ≤ h := by
  have hk' (j : L) := (hk j).trans (kl j)
  have left := available_order (B := B) hT hk' kh ht.le le_rfl
  have right := available_order (B := B) hT hk kl ht.le le_rfl
  have ordered {N M C D : L → ℝ} (n : ∀ j, 0 ≤ N j) (c : ∀ j, 0 ≤ C j)
      (nm : ∀ j, N j ≤ M j) (cd : ∀ j, C j ≤ D j) :
      t * factor T N D t t ≤ t * factor T M C t t := by
    apply mul_le_mul_of_nonneg_left _ ht.le
    apply add_le_add le_rfl
    apply Finset.sum_le_sum
    intro j _
    have hc := c j
    have hn := n j
    have hm := hn.trans (nm j)
    have hd := hc.trans (cd j)
    have hTj := hT j
    have hf := free_order hT c cd ht.le le_rfl j
    apply div_le_div₀ (by unfold free; positivity) _ (by positivity)
      (add_le_add le_rfl (mul_le_mul_of_nonneg_right (cd j) ht.le))
    exact mul_le_mul (nm j) hf (by unfold free; positivity) hm
  have small := ordered hk hk' kl kh
  have big := ordered hk' hk kh kl
  have pos := mul_pos ht (positive hT hk' ht)
  unfold score
  rw [le_div_iff₀ pos, div_le_iff₀ pos]
  constructor
  · apply le_trans _ (sub_le_sub left le_rfl)
    rcases le_total 0 l with hl | hl
    · exact (mul_le_mul_of_nonneg_left big hl).trans (low _ (by simp))
    · exact (mul_le_mul_of_nonpos_left small hl).trans (low _ (by simp))
  · apply (sub_le_sub right le_rfl).trans
    rcases le_total 0 h with hh | hh
    · exact (high _ (by simp)).trans (mul_le_mul_of_nonneg_left small hh)
    · exact (high _ (by simp)).trans (mul_le_mul_of_nonpos_left big hh)

/-- Intersect with the physical range. A score of one or more
still gives a lower endpoint, but has no finite reciprocal bound. -/
theorem window (hT : ∀ j, 0 < T j) (hK : ∀ j, 0 ≤ K j) (ht : 0 < t)
    (hb : 0 < b) (root : available B T K b = b)
    (lo : l ≤ score B T K t) (hi : score B T K t ≤ h) :
    max 0 (t*(1+l)) ≤ b ∧ b ≤ if h < 1 then min B (t/(1-h)) else B := by
  have cap : b ≤ B := by
    have le : ∑ j, free T K b j ≤ ∑ j, T j := by
      apply Finset.sum_le_sum
      intro j _
      have hk := hK j
      have hu := hT j
      unfold free
      rw [div_le_iff₀ (by positivity)]
      nlinarith [mul_nonneg hu.le (mul_nonneg hk hb.le)]
    unfold available at root
    linarith
  obtain ⟨left, right⟩ := signed hT hK ht hb root
  have m := (le_div_iff₀ ht).mp (lo.trans right)
  refine ⟨max_le hb.le (by linarith), ?_⟩
  split
  · rename_i hh
    have n := (div_le_iff₀ hb).mp (left.trans hi)
    exact le_min cap ((le_div_iff₀ (sub_pos.mpr hh)).mpr (by linarith))
  · exact cap

/-- Before clipping to [0,B], the width is quadratic in a small
exact score. -/
theorem width {r : ℝ} (hr : r < 1) :
    t/(1-r) - t*(1+r) = t*r^2/(1-r) := by
  field_simp [show 1-r ≠ 0 from (sub_pos.mpr hr).ne']
  ring

/-- The log-weight equilibrium, including a nonzero base log weight,
obeys the component bounds computed with outward coefficients. -/
theorem at_equilibrium [DecidableEq L] (a : Option L → ℝ) (hB : 0 < B)
    (hT : ∀ j, 0 < T j) (hk : ∀ j, 0 ≤ K₀ j)
    (kl : ∀ j, K₀ j ≤ affinity a j) (kh : ∀ j, affinity a j ≤ K₁ j)
    (ht : 0 < t) (lo : l ≤ score B T (affinity a) t)
    (hi : score B T (affinity a) t ≤ h)
    {u : L → ℝ} (data : inventory B a u = T) (j : L) :
    let left := max 0 (t*(1+l))
    let right := if h < 1 then min B (t/(1-h)) else B
    free T K₁ right j ≤ exp (u j) ∧ exp (u j) ≤ free T K₀ left j := by
  obtain ⟨hb, spec, root⟩ := reduction hB a data
  have box := window hT (fun j => (hk j).trans (kl j)) ht hb root lo hi
  dsimp only
  rw [spec]
  exact component hT hk kl kh (le_max_left _ _) box j

/-- A Newton step on the empty-binder balance gives a lower bound.
The error as a fraction of the true pool is at most the square of the
original relative error. A poor initial trial can give a negative bound. -/
theorem step_error (hT : ∀ j, 0 < T j) (hK : ∀ j, 0 ≤ K j) (ht : 0 < t)
    (hb : 0 < b) (root : available B T K b = b) :
    let n := t * (1 + score B T K t)
    0 ≤ (b - n) / b ∧ (b - n) / b ≤ ((b - t) / b)^2 := by
  obtain ⟨low, high⟩ := signed hT hK ht hb root
  dsimp only
  constructor
  · apply div_nonneg _ hb.le
    linarith only [(le_div_iff₀ ht).mp high]
  · rw [div_pow, sq b, ← div_div, div_le_div_iff_of_pos_right hb, le_div_iff₀ hb]
    have hl := (div_le_iff₀ hb).mp low
    linear_combination t * hl

/-- Starting below the root is sufficient for a safe update. The lower
endpoint of an outward score bracket also works when it is nonnegative. -/
theorem safe_lower (hT : ∀ j, 0 < T j) (hK : ∀ j, 0 ≤ K j) (ht : 0 < t)
    (hb : 0 < b) (root : available B T K b = b)
    (hs : 0 ≤ l) (hl : l ≤ score B T K t) :
    t ≤ t * (1 + l) ∧ t * (1 + l) ≤ b := by
  have upper := hl.trans (signed hT hK ht hb root).2
  constructor
  · linarith only [mul_nonneg ht.le hs]
  · linarith only [(le_div_iff₀ ht).mp upper]

end
end CellsProofs.Chemistry.BindingResidual
