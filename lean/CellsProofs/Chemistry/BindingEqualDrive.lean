import CellsProofs.Chemistry.BindingInverse
import Mathlib.Analysis.Calculus.Deriv.Mul

/-! # Lag when the two competing ligands rise together

The free concentrations coincide at x, the two bound concentrations
at p, and b is free binder. All use mM. A drive t mM/s enters each free
ligand, leaving total binder fixed. Each binding step has the same
positive one-way flux J in mM/s. Nothing here assumes that the two
lag values coincide. That follows from the linear system. -/

namespace CellsProofs.Chemistry.BindingEqualDrive

open Real BindingInverse
noncomputable section

/-- Fraction of either total drive entering its bound form at equilibrium. -/
def share (x b p : ℝ) : ℝ := p*b / ((x+p)*b + 2*x*p)

/-- Differentiate p = K x b along an equilibrium path with K fixed.
Writing the result without K keeps the two conservation laws explicit. -/
theorem binding_step {X B : ℝ → ℝ} {s K dx db dp : ℝ}
    (hx : HasDerivAt X dx s) (hb : HasDerivAt B db s)
    (hp : HasDerivAt (fun r => K * (X r * B r)) dp s) :
    X s * B s * dp = K * (X s * B s) * (B s * dx + X s * db) := by
  rw [hp.unique ((hx.mul hb).const_mul K)]
  ring

variable {x b p J : ℝ}

private theorem pair (hx : 0 < x) (hb : 0 < b) (hp : 0 < p) (t u v : ℝ)
    (first : (x+p)*b*u + x*p*(u+v) = p*b*t)
    (second : (x+p)*b*v + x*p*(u+v) = p*b*t) :
    u = share x b p * t ∧ v = share x b p * t := by
  have eq : u = v := by
    apply mul_left_cancel₀ (show (x+p)*b ≠ 0 by positivity)
    linear_combination first - second
  subst v
  have sol : u = share x b p * t := by
    unfold share
    rw [div_mul_eq_mul_div, eq_div_iff (by positivity)]
    linear_combination first
  exact ⟨sol, sol⟩

/-- The first three equations are the derivatives of the conserved
totals. The last two apply `binding_step` at the symmetric state. -/
theorem drift (hx : 0 < x) (hb : 0 < b) (hp : 0 < p) (t dx dy db dp dq : ℝ)
    (left : dx + dp = t) (right : dy + dq = t) (base : db + dp + dq = 0)
    (first : x*b*dp = p*(b*dx + x*db)) (second : x*b*dq = p*(b*dy + x*db)) :
    dp = share x b p * t ∧ dq = share x b p * t := by
  apply pair hx hb hp
  · linear_combination first + p*b*left + x*p*base
  · linear_combination second + p*b*right + x*p*base

/-- Free log lags u,v, base log lag z, and bound log lags w,r.
Conservation and the two flux balances determine all five components.
The right side of each flux balance is the drive left after subtracting
the free equilibrium drift. -/
theorem lag (hx : 0 < x) (hb : 0 < b) (hp : 0 < p) (hj : 0 < J) (t u v z w r : ℝ) :
    let d := share x b p * t
    let y := share x b p ^ 2 * t / J
    (x*u + p*w = 0 ∧ x*v + p*r = 0 ∧ b*z + p*w + p*r = 0 ∧
      J*(u+z-w) = d ∧ J*(v+z-r) = d) ↔
      (u = y ∧ v = y ∧ z = 2*x*y/b ∧ w = -x*y/p ∧ r = -x*y/p) := by
  intro d y
  constructor
  · rintro ⟨left, right, base, first, second⟩
    have h := pair hx hb hp d (J*u) (J*v)
      (by linear_combination p*b*first + J*b*left + J*p*(left+right-base))
      (by linear_combination p*b*second + J*b*right + J*p*(left+right-base))
    have solve (a : ℝ) (ha : J*a = share x b p * d) : a = y := by
      unfold y
      rw [eq_div_iff hj.ne']
      unfold d at ha
      linear_combination ha
    obtain rfl : u = y := solve _ h.1
    obtain rfl : v = y := solve _ h.2
    refine ⟨rfl, rfl, ?_, ?_, ?_⟩
    · rw [eq_div_iff hb.ne']
      linear_combination base - left - right
    · rw [eq_div_iff hp.ne']
      linear_combination left
    · rw [eq_div_iff hp.ne']
      linear_combination right
  · rintro ⟨rfl, rfl, rfl, rfl, rfl⟩
    have h : J*(y + 2*x*y/b - -x*y/p) = d := by
      unfold y d share
      have den : 0 < (x+p)*b + 2*x*p := by positivity
      field_simp
      ring
    exact ⟨by field_simp; ring, by field_simp; ring, by field_simp; ring, h, h⟩

/-- One 1 pL voxel, binder total 1 fmol, each ligand total 1/2 fmol,
unit on-rate. The positive-drive pX lag uses base-ten logarithms. -/
def pX (x t : ℝ) : ℝ := (1/2-x)^2*t / (2*x^2*(1-x)^2*log 10)

theorem at_balance {K : ℝ} (hk : 0 < K) (t : ℝ) :
    let x := free K
    let b := 2*x
    let p := 1/2-x
    share x b p ^ 2 * t / (x*b) / log 10 = pX x t := by
  dsimp only
  obtain ⟨hx, hi, _⟩ := balance hk
  have h : 0 < 1-free K := by linarith
  have he : share (free K) (2*free K) (1/2-free K) = (1/2-free K)/(1-free K) := by
    unfold share
    have hp : 0 < 1/2-free K := by linarith
    rw [div_eq_div_iff (by positivity) h.ne']
    ring
  rw [he]
  unfold pX
  rw [div_pow, div_mul_eq_mul_div, div_div, div_div]
  congr 1
  ring

private theorem log_bounds : 2 < log 10 ∧ log 10 < 5/2 := by
  constructor
  · rw [← exp_lt_exp, exp_log (by norm_num), show exp 2 = exp 1 ^ 2 by simp [← exp_nat_mul]]
    calc
      _ ≤ (3:ℝ)^2 := by gcongr; linarith [exp_one_lt_d9]
      _ < _ := by norm_num
  · have h : 2 * log 10 < 5 := by
      rw [← exp_lt_exp, show exp 5 = exp 1 ^ 5 by simp [← exp_nat_mul],
        show exp (2 * log 10) = 10 ^ 2 by rw [two_mul, exp_add, exp_log (by norm_num), sq]]
      calc
        (10:ℝ)^2 < (27/10:ℝ)^5 := by norm_num
        _ ≤ _ := by gcongr; linarith [exp_one_gt_d9]
    linarith

/-- Exact decisions at the two drives, independently of any floating
reference solver or switch near the 0.001 pX limit. -/
theorem decisions :
    let x := free (exp 80)
    pX x (1/2^124) < 1/1000 ∧ 1/1000 < pX x (1/2^123) := by
  dsimp only
  obtain ⟨lo, hi⟩ := free_bounds
  obtain ⟨hx, hs, _⟩ := balance (exp_pos 80)
  obtain ⟨ll, lh⟩ := log_bounds
  have pos : 0 < log 10 := by linarith
  have h : 0 < 1-free (exp 80) := by linarith
  have half : 0 < 1/2-free (exp 80) := by linarith
  unfold pX
  rw [div_lt_iff₀ (by positivity), lt_div_iff₀ (by positivity)]
  constructor
  · calc
      _ ≤ ((1/2:ℝ)-2124177127645794492/10^36)^2 * (1/2^124) := by gcongr
      _ < (1/1000:ℝ) * (2*(2124177127645794492/10^36)^2 *
          (1-2124177127645794494/10^36)^2 * 2) := by norm_num
      _ ≤ _ := by gcongr
  · calc
      _ ≤ (1/1000:ℝ) * (2*(2124177127645794494/10^36)^2 *
          (1-2124177127645794492/10^36)^2 * (5/2)) := by gcongr
      _ < ((1/2:ℝ)-2124177127645794494/10^36)^2 * (1/2^123) := by norm_num
      _ ≤ _ := by gcongr

/-- Recompute the lag at a trial free concentration a. These are
the equilibrium concentrations for a nearby pair of totals. -/
def trialPX (K a t : ℝ) : ℝ :=
  let b := 1 / (1 + 2*K*a)
  let p := K*a / (1 + 2*K*a)
  share a b p ^ 2 * t / (a*b) / log 10

private theorem trial_share {a K : ℝ} (ha : 0 < a) (hk : 0 < K) :
    share a (1/(1+2*K*a)) (K*a/(1+2*K*a)) = K/(K+(1+2*K*a)^2) := by
  unfold share
  rw [div_eq_div_iff (by positivity) (by positivity)]
  field_simp
  ring

private theorem coefficient :
    554 * 10^32 < exp 80 ∧ exp 80 < 555 * 10^32 := by
  rw [show exp 80 = exp 1 ^ 80 by simp [← exp_nat_mul]]
  exact ⟨lt_of_lt_of_le (by norm_num)
          (pow_le_pow_left₀ (by norm_num) exp_one_gt_d9.le 80),
    lt_of_le_of_lt (pow_le_pow_left₀ (exp_pos _).le exp_one_lt_d9.le 80) (by norm_num)⟩

/-- Every trial in this band meets the relative ligand-total limit.
The low end overstates the smaller lag and the high end understates
the larger lag. Both reverse the exact decision in real arithmetic. -/
theorem total_tolerance {a : ℝ} (lo : 1/10^18 ≤ a) (hi : a ≤ 5/10^17) :
    let K := exp 80
    |a + K*a/(1+2*K*a) - 1/2| < (1/2)/10^13 ∧
    (a ≤ 14/10^19 → 1/1000 < trialPX K a (1/2^124)) ∧
    (4/10^17 ≤ a → trialPX K a (1/2^123) < 1/10^7) := by
  intro K
  have kl : 554 * 10^32 < K := coefficient.1
  have kh : K < 555 * 10^32 := coefficient.2
  have hk : 0 < K := exp_pos _
  have ha : 0 < a := lt_of_lt_of_le (by norm_num) lo
  let d := 1+2*K*a
  have hd : 0 < d := by unfold d; positivity
  have ka : 10^16 < K*a := by
    calc
      _ < ((554:ℝ)*10^32)*(1/10^18) := by norm_num
      _ ≤ _ := by gcongr
  have hb : 1/d < 1/10^16 := by
    rw [div_lt_div_iff₀ hd (by positivity)]
    unfold d
    linarith
  have sum : 1/d + 2*(K*a/d) = 1 := by
    rw [← mul_div_assoc, ← add_div, ← mul_assoc]
    exact div_self hd.ne'
  have j := show 0 < a*(1/d) by positivity
  have l : 0 < log 10 := log_pos (by norm_num)
  have term : 0 < K+d^2 := by positivity
  refine ⟨?_, ?_, ?_⟩
  · change |a + K*a/d - 1/2| < _
    have b : 0 < 1/d := by positivity
    rw [abs_lt]
    constructor <;> linarith
  · intro low
    have size : d^2 < 11/25*K := by
      calc
        _ ≤ (1+2*((555:ℝ)*10^32)*(14/10^19))^2 := by unfold d; gcongr
        _ < 11/25*(554*10^32) := by norm_num
        _ ≤ _ := by gcongr
    have f : 25/36 < K/(K+d^2) := by rw [lt_div_iff₀ term]; linarith
    have flux : a*(1/d) ≤ 1/(2*(554*10^32)) := by
      rw [← mul_div_assoc, div_le_div_iff₀ hd (by positivity)]
      have t := mul_le_mul_of_nonneg_right kl.le ha.le
      unfold d
      linarith
    simp only [trialPX, trial_share ha hk]
    rw [lt_div_iff₀ l, lt_div_iff₀ j]
    calc
      _ ≤ (1/1000:ℝ)*(5/2)*(1/(2*(554*10^32))) := by
        have := log_bounds.2
        gcongr
      _ < (25/36)^2*(1/2^124) := by norm_num
      _ ≤ _ := by gcongr
  · intro high
    have size : 299*K < d^2 := by
      calc
        _ ≤ (299:ℝ)*(555*10^32) := by gcongr
        _ < (1+2*(554*10^32)*(4/10^17))^2 := by norm_num
        _ ≤ _ := by unfold d; gcongr
    have f : K/(K+d^2) < 1/300 := by
      rw [div_lt_div_iff₀ term (by norm_num)]
      linarith only [size]
    have flux : 1/(3*(555*10^32)) ≤ a*(1/d) := by
      rw [← mul_div_assoc, div_le_div_iff₀ (by positivity) hd]
      have t := mul_le_mul_of_nonneg_right kh.le ha.le
      unfold d
      linarith
    simp only [trialPX, trial_share ha hk]
    rw [div_lt_iff₀ l, div_lt_iff₀ j]
    calc
      _ ≤ (1/300:ℝ)^2*(1/2^123) := by gcongr
      _ < 1/10^7 * 2 * (1/(3*(555*10^32))) := by norm_num
      _ ≤ _ := by
        have := log_bounds.1
        gcongr

/-- Evaluate the response with independent endpoints for the association
coefficient, free concentration, share denominator and base-ten conversion.
All numerical concentrations use mM and the on-rate is one. -/
def gainPX (k a d t c : ℝ) : ℝ := (k/d)^2 * (1/a + 2*k) * t / c

theorem trial_value {K a : ℝ} (hk : 0 < K) (ha : 0 < a) (t : ℝ) :
    trialPX K a t = gainPX K a (K + (1+2*K*a)^2) t (log 10) := by
  simp only [trialPX, trial_share ha hk, gainPX]
  congr 1
  field_simp
  ring

/-- The same formula applies at the exact root of the stated totals. -/
theorem trial_at_root {K : ℝ} (hk : 0 < K) (t : ℝ) :
    trialPX K (free K) t = pX (free K) t := by
  obtain ⟨_, _, _, hp, hb⟩ := balance hk
  simp only [trialPX, hp, hb]
  exact at_balance hk t

/-- At fixed K a larger free trial lowers the predicted lag. Varying K
needs independent bounds on the numerator and denominator of the share. -/
theorem trial_bounds {k K m a x z t c d : ℝ}
    (hk : 0 < k) (kl : k ≤ K) (kh : K ≤ m)
    (ha : 0 < a) (xl : a ≤ x) (xh : x ≤ z) (ht : 0 ≤ t)
    (hc : 0 < c) (cl : c ≤ log 10) (ch : log 10 ≤ d) :
    gainPX k z (m + (1+2*m*z)^2) t d ≤ trialPX K x t ∧
    trialPX K x t ≤ gainPX m a (k + (1+2*k*a)^2) t c := by
  have hk' := hk.trans_le kl
  have hm := hk'.trans_le kh
  have hx := ha.trans_le xl
  have hz := hx.trans_le xh
  have hl := hc.trans_le cl
  rw [trial_value hk' hx]
  unfold gainPX
  constructor <;> gcongr

end
end CellsProofs.Chemistry.BindingEqualDrive
