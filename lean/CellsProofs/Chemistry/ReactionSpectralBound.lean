import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-! # Equilibrium spectral bound for a network of local passive reactions
The coordinates v are chemical-potential perturbations. Each route has
stoichiometric vector ν and equilibrium one-way rate j. Positive n are the
effective amounts in the diagonal metric. The two bounds use only route entries.
-/

namespace CellsProofs.Chemistry.ReactionSpectralBound

open scoped BigOperators

variable {S R : Type*} [Fintype S] [Fintype R]

noncomputable section

def affinity (ν : R → S → ℝ) (v : S → ℝ) (r : R) := ∑ s, ν r s * v s
def mass (n v : S → ℝ) := ∑ s, n s * (v s)^2
def power (ν : R → S → ℝ) (j : R → ℝ) (v : S → ℝ) := ∑ r, j r * (affinity ν v r)^2
def traceBound (ν : R → S → ℝ) (j : R → ℝ) (n : S → ℝ) :=
  ∑ r, j r * ∑ s, (ν r s)^2 / n s
def sigma (ν : R → S → ℝ) (r : R) := ∑ s, |ν r s|
def rowBound (ν : R → S → ℝ) (j : R → ℝ) (n : S → ℝ) (s : S) :=
  (∑ r, j r * sigma ν r * |ν r s|) / n s

private theorem trace_route (u n v : S → ℝ) (hn : ∀ s, 0 < n s) :
    (∑ s, u s * v s)^2 ≤ (∑ s, (u s)^2 / n s) * mass n v :=
  Finset.sum_sq_le_sum_mul_sum_of_sq_eq_mul Finset.univ
    (fun s _ => div_nonneg (sq_nonneg _) (hn s).le)
    (fun s _ => mul_nonneg (hn s).le (sq_nonneg (v s)))
    (fun s _ => by field_simp [(hn s).ne']; ring)

private theorem absolute_route (u v : S → ℝ) :
    (∑ s, u s * v s)^2 ≤ (∑ s, |u s|) * ∑ s, |u s| * (v s)^2 :=
  Finset.sum_sq_le_sum_mul_sum_of_sq_eq_mul Finset.univ
    (fun s _ => abs_nonneg (u s)) (fun s _ => mul_nonneg (abs_nonneg _) (sq_nonneg (v s)))
    (fun s _ => by rw [mul_pow, ← mul_assoc, ← sq, sq_abs])

theorem trace_energy_bound (ν : R → S → ℝ) (j : R → ℝ) (n v : S → ℝ)
    (hj : ∀ r, 0 ≤ j r) (hn : ∀ s, 0 < n s) :
    power ν j v ≤ traceBound ν j n * mass n v := by
  unfold power traceBound
  rw [Finset.sum_mul]
  exact Finset.sum_le_sum fun r _ => by
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left (trace_route (ν r) n v hn) (hj r)

theorem row_energy_bound (ν : R → S → ℝ) (j : R → ℝ) (n v : S → ℝ) (g : ℝ)
    (hj : ∀ r, 0 ≤ j r) (hn : ∀ s, 0 < n s) (hg : ∀ s, rowBound ν j n s ≤ g) :
    power ν j v ≤ g * mass n v := by
  calc
    _ ≤ ∑ r, (j r * sigma ν r) * ∑ s, |ν r s| * (v s)^2 := by
      apply Finset.sum_le_sum
      intro r _
      rw [mul_assoc]
      exact mul_le_mul_of_nonneg_left (absolute_route (ν r) v) (hj r)
    _ = ∑ s, (∑ r, j r * sigma ν r * |ν r s|) * (v s)^2 := by
      simp_rw [Finset.mul_sum, ← mul_assoc, Finset.sum_mul]
      rw [Finset.sum_comm]
    _ ≤ g * mass n v := by
      unfold mass
      rw [Finset.mul_sum]
      apply Finset.sum_le_sum
      intro s _
      rw [← mul_assoc]
      exact mul_le_mul_of_nonneg_right ((div_le_iff₀ (hn s)).mp (hg s)) (sq_nonneg _)

/-- Multiply the equilibrium eigen-equations by the corresponding perturbations and sum. -/
theorem mode_energy (ν : R → S → ℝ) (j : R → ℝ) (n v : S → ℝ) (rate : ℝ)
    (mode : ∀ s, ∑ r, j r * ν r s * affinity ν v r = rate * n s * v s) :
    power ν j v = rate * mass n v := by
  calc
    _ = ∑ r, ∑ s, j r * ν r s * affinity ν v r * v s := by
      apply Finset.sum_congr rfl
      intro r _
      calc
        _ = (j r * affinity ν v r) * ∑ s, ν r s * v s := by unfold affinity; ring
        _ = _ := by rw [Finset.mul_sum]; apply Finset.sum_congr rfl; intros; ring
    _ = _ := by
      rw [Finset.sum_comm]
      simp_rw [← Finset.sum_mul, mode]
      unfold mass
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intros
      ring

/-- The eigenvalue of the relaxation operator is bounded by the smaller of the trace
and the largest species row bound. Its negative is the generator eigenvalue. -/
theorem rho_bound [Nonempty S] (ν : R → S → ℝ) (j : R → ℝ) (n v : S → ℝ) (rate : ℝ)
    (hj : ∀ r, 0 ≤ j r) (hn : ∀ s, 0 < n s) (hv : ∃ s, v s ≠ 0)
    (mode : ∀ s, ∑ r, j r * ν r s * affinity ν v r = rate * n s * v s) :
    0 ≤ rate ∧ rate ≤ min (traceBound ν j n) (Finset.univ.sup' Finset.univ_nonempty (rowBound ν j n)) := by
  have hm : 0 < mass n v := by
    obtain ⟨s, hs⟩ := hv
    exact Finset.sum_pos' (fun k _ => mul_nonneg (hn k).le (sq_nonneg (v k)))
      ⟨s, Finset.mem_univ _, mul_pos (hn s) (sq_pos_of_ne_zero hs)⟩
  have h := mode_energy ν j n v rate mode
  have hp : 0 ≤ power ν j v := Finset.sum_nonneg (fun r _ => mul_nonneg (hj r) (sq_nonneg _))
  have hrow := row_energy_bound ν j n v (Finset.univ.sup' Finset.univ_nonempty (rowBound ν j n)) hj hn
    (fun s => Finset.le_sup' (rowBound ν j n) (Finset.mem_univ s))
  rw [h] at hp hrow
  constructor
  · exact nonneg_of_mul_nonneg_left hp hm
  · apply le_min
    · apply (mul_le_mul_right hm).mp
      rw [← h]
      exact trace_energy_bound ν j n v hj hn
    · exact (mul_le_mul_right hm).mp hrow

/-- The neutral mode has amplification one. Positive modes with hλ ≤ 1 contract. -/
theorem ssprk_gain {z : ℝ} (hz : 0 ≤ z) (hu : z ≤ 1) :
    1/3 ≤ 1 - z + z^2/2 - z^3/6 ∧
      (1 - z + z^2/2 - z^3/6 < 1 ↔ 0 < z) := by
  constructor
  · nlinarith [mul_nonneg (sub_nonneg.mpr hu) (sq_nonneg (z - 1))]
  · constructor
    · intro h
      by_contra! h'
      have := le_antisymm h' hz
      substs z
      norm_num at h
    · intro h
      nlinarith [mul_nonneg hz (sub_nonneg.mpr hu), mul_nonneg hz (sq_nonneg z)]

/-- For A ⇌ B with equal first-order rate coefficients, c is the step times that
coefficient. The difference of the SSPRK one-way amounts gives the booked extent. -/
theorem linear_pair_extent (a b c : ℝ) :
    let d₁ := c * (a - b)
    let a₂ := a - d₁
    let b₂ := b + d₁
    let offset := (d₁ + c * (a₂ - b₂)) / 4
    let a₃ := a - offset
    let b₃ := b + offset
    let forward := c * (a + a₂ + 4 * a₃) / 6
    let reverse := c * (b + b₂ + 4 * b₃) / 6
    let extent := c * ((a - b) + (a₂ - b₂) + 4 * (a₃ - b₃)) / 6
    forward - reverse = extent ∧ extent = (a - b) * c * (1 - c + 2 * c^2 / 3) := by
  dsimp only
  constructor <;> ring

/-- A positive initial A − B gap gives a strictly positive extent at an admitted
positive step. The relaxing concentration difference has scaled eigenvalue 2c. -/
theorem linear_pair_extent_pos {a b c : ℝ} (hab : b < a) (hc : 0 < c) (hu : 2 * c ≤ 1) :
    0 < (a - b) * c * (1 - c + 2 * c^2 / 3) := by
  have hg := (ssprk_gain (by positivity : 0 ≤ 2 * c) hu).2.mpr (by positivity)
  calc
    0 < (a - b) * (1 - (1 - 2*c + (2*c)^2/2 - (2*c)^3/6)) / 2 :=
      div_pos (mul_pos (sub_pos.mpr hab) (sub_pos.mpr hg)) (by norm_num)
    _ = _ := by ring

/-- Apply linear_pair_extent on both sides of an idle transport interval.
The second half starts from the amounts left by the first half. -/
theorem two_half_transfer (a b c : ℝ) :
    let u := c * (1 - c + 2*c^2/3)
    let d := (a-b) * u
    d + ((a-d)-(b+d)) * u = 2*(a-b)*u*(1-u) := by
  intro u d
  unfold d
  ring

/-- With A = 1, B = 1/2, denominator 5/2 and two 1/16 s halves,
the exact SSPRK transfer strictly orders any two distinct sensor logits. -/
theorem sensor_transfer_strict :
    StrictMono (fun z : ℝ =>
      let c := (1 / (1 + Real.exp (-z))) / 40
      let u := c * (1 - c + 2*c^2/3)
      u * (1-u)) := by
  intro x y h
  let c := (1 / (1 + Real.exp (-x))) / 40
  let d := (1 / (1 + Real.exp (-y))) / 40
  let u := fun t : ℝ => t * (1 - t + 2*t^2/3)
  change u c * (1-u c) < u d * (1-u d)
  have hc : 0 < c := by unfold c; positivity
  have hcd : c < d := by
    apply div_lt_div_of_pos_right _ (by norm_num : (0:ℝ) < 40)
    exact one_div_lt_one_div_of_lt (by positivity)
      (add_lt_add_left (Real.exp_lt_exp.mpr (neg_lt_neg h)) 1)
  have hd : d < 1/2 := by
    have he := one_div_lt_one_div_of_lt (by norm_num : (0:ℝ) < 1)
      (show 1 < 1 + Real.exp (-y) by linarith [Real.exp_pos (-y)])
    unfold d
    linarith
  have hd0 := hc.trans hcd
  have hu : u c < u d := by
    have h₁ : 0 < 1 - d - c := by linarith
    have h₂ : 0 < 1 - d - c + 2*(d^2+d*c+c^2)/3 := by positivity
    unfold u
    linarith only [mul_pos (sub_pos.mpr hcd) h₂]
  have bound : u d ≤ d := by
    apply mul_le_of_le_one_right hd0.le
    nlinarith
  linarith only [mul_pos (sub_pos.mpr hu) (show 0 < 1-u d-u c by linarith)]

end
end CellsProofs.Chemistry.ReactionSpectralBound
