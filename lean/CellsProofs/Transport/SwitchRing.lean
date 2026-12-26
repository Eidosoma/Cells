import Mathlib.Analysis.SpecialFunctions.Exponential
import CellsProofs.Chemistry.DiscreteJump
import CellsProofs.Transport.IonChannels

/-! # Reversible motor switching at fixed ring inputs (D562, Hook D)

Rates are in s⁻¹. Heat is signed in pJ and t denotes k_B T in pJ.
Marks use the forward and reverse rates. A refresh instead redraws the
conformation from two log weights. A direction tape can prescribe an event
but carries no claim about the probability of observing it.
-/

namespace CellsProofs.Transport.SwitchRing
noncomputable section

/-- For a uniform draw on [0,1), the accepted fraction is rate / ceiling. -/
theorem thinned_rate {b r : ℝ} (hb : 0 < b) (hr : 0 ≤ r) (h : r ≤ b) :
    r / b ∈ Set.Icc (0 : ℝ) 1 ∧ b * (r / b) = r :=
  ⟨⟨div_nonneg hr hb.le, (div_le_one hb).mpr h⟩, mul_div_cancel₀ r hb.ne'⟩

/-- Condition on n Poisson proposals by time t. Under independent uniform
marks and a fixed rate r in [0,b], each proposal is rejected with probability
1-r/b. Summing their contributions gives the survival of this one exit clock. -/
theorem dwell_survival {b : ℝ} (hb : 0 < b) (r t : ℝ) :
    HasSum (fun n : ℕ => Real.exp (-b*t) * (b*t)^n / (n.factorial : ℝ) *
      (1 - r/b)^n) (Real.exp (-r*t)) := by
  have H := (NormedSpace.expSeries_div_hasSum_exp ℝ ((b*t)*(1-r/b))).mul_left
    (Real.exp (-b*t))
  rw [← Real.exp_eq_exp_ℝ, ← Real.exp_add, show -b*t + b*t*(1-r/b) = -r*t by
    field_simp [hb.ne']
    ring] at H
  convert H using 1
  funext n
  rw [mul_pow (b*t)]
  ring

/-- A stationary exponential exit time has no later peak in equal-width
uncensored bins. The difference of consecutive bin masses is a square. -/
theorem dwell_bins (r t h : ℝ) :
    Real.exp (-r*(t+h)) - Real.exp (-r*(t+h+h)) ≤
      Real.exp (-r*t) - Real.exp (-r*(t+h)) := by
  rw [mul_add, Real.exp_add, mul_add, Real.exp_add, mul_add, Real.exp_add]
  linarith only [mul_nonneg (Real.exp_pos (-r*t)).le (sq_nonneg (1 - Real.exp (-r*h)))]

def bias (f r : ℝ) := f / (f + r)

/-- At fixed occupancy, equality of the two one-way fluxes has a unique bias. -/
theorem balance_iff {f r : ℝ} (hf : 0 < f) (hr : 0 < r) (p : ℝ) :
    (1 - p) * f = p * r ↔ p = bias f r := by
  rw [bias, eq_div_iff (add_pos hf hr).ne']
  constructor <;> intro h <;> linarith

theorem bias_increases {f g r s : ℝ} (hf : 0 < f) (hg : 0 < g) (hr : 0 < r) (hs : 0 < s) :
    bias f r < bias g s ↔ f / r < g / s := by
  rw [bias, bias, div_lt_div_iff₀ (add_pos hf hr) (add_pos hg hs), div_lt_div_iff₀ hr hs]
  constructor <;> intro h <;> linarith

/-- Computing both rates from the same nonzero reversal frequency and bias
recovers that bias identically. This is not an independent experimental check. -/
theorem reconstructed_bias {p a : ℝ} (hp : 0 < p) (hp' : p < 1) (ha : 0 < a) :
    bias (a / (2 * (1-p))) (a / (2*p)) = p := by
  have h := sub_pos.mpr hp'
  symm
  apply (balance_iff (by positivity) (by positivity) _).mp
  field_simp
  ring

/-- Both jump pairs (Hook C) and switch marks (Hook D) use this identity.
Only the logarithms need to be representable for the right-hand expression. -/
theorem log_ratio {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    Real.log (a / b) = Real.log a - Real.log b :=
  Real.log_div ha.ne' hb.ne'

theorem equal_ratios {a b c d : ℝ} (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) (hd : 0 < d) :
    Real.log a - Real.log b = Real.log c - Real.log d ↔ a * d = c * b := by
  rw [← log_ratio ha hb, ← log_ratio hc hd, ← div_eq_div_iff hb.ne' hd.ne']
  constructor
  · intro h
    simpa only [Real.exp_log (div_pos ha hb), Real.exp_log (div_pos hc hd)]
      using congrArg Real.exp h
  · exact congrArg Real.log

def markHeat (t f r : ℝ) := -t * Real.log (r / f)

/-- Entry heat is k_B T times the stationary log odds, even if both rates
have been multiplied by a common positive scale. -/
theorem heat_odds {f r : ℝ} (hf : 0 < f) (hr : 0 < r) (t : ℝ) :
    markHeat t f r = t * Real.log (bias f r / (1 - bias f r)) := by
  have h : bias f r / (1 - bias f r) = f / r := by
    unfold bias
    rw [show 1 - f / (f + r) = r / (f + r) from by
      field_simp [(add_pos hf hr).ne']]
    exact div_div_div_cancel_right₀ (add_pos hf hr).ne' f r
  rw [h, markHeat, log_ratio hf hr, log_ratio hr hf]
  ring

/-- An exit at another occupancy uses the second rate pair (g,s).
Cancellation requires equal rate ratios, even if the ring state returns. -/
theorem cycle_iff {t f r g s : ℝ} (ht : 0 < t) (hf : 0 < f) (hr : 0 < r)
    (hg : 0 < g) (hs : 0 < s) :
    markHeat t f r + markHeat t s g = 0 ↔ f * s = g * r := by
  rw [← equal_ratios hf hr hg hs, markHeat, markHeat, log_ratio hr hf, log_ratio hg hs]
  rw [show -t * (Real.log r - Real.log f) + -t * (Real.log g - Real.log s) =
    t * ((Real.log f - Real.log r) - (Real.log g - Real.log s)) by ring]
  exact (mul_eq_zero.trans (or_iff_right ht.ne')).trans sub_eq_zero

/-- Sign-split implementation of a Gibbs redraw. The two weights already
include the bound-copy term and any optional direction-dependent log. -/
def refresh (z : ℝ) :=
  if 0 ≤ z then 1 / (1 + Real.exp (-|z|)) else Real.exp (-|z|) / (1 + Real.exp (-|z|))

theorem refresh_bias (a b : ℝ) : refresh (b-a) = bias (Real.exp b) (Real.exp a) := by
  rw [refresh, IonChannels.stable_sigmoid, neg_sub, Real.exp_sub, bias]
  have hb := Real.exp_pos b
  field_simp

/-- P(0→1) = p and P(1→0) = 1-p satisfy balance for the frozen weights. -/
theorem refresh_balance (a b : ℝ) :
    Real.exp a * refresh (b-a) = Real.exp b * (1 - refresh (b-a)) := by
  rw [refresh_bias]
  have h := (balance_iff (Real.exp_pos b) (Real.exp_pos a) _).mpr rfl
  linarith

theorem refresh_heat (a b t : ℝ) :
    t * (b-a) = t * Real.log (refresh (b-a) / (1 - refresh (b-a))) := by
  rw [refresh_bias, ← heat_odds (Real.exp_pos b) (Real.exp_pos a), markHeat,
    log_ratio (Real.exp_pos a) (Real.exp_pos b), Real.log_exp, Real.log_exp]
  ring

/-- Empty, occupied-unbound and bound counts are nonnegative integers.
Reversing this equality describes the other accepted step. -/
theorem transfer (e u k n : ℕ) (slots : e+1 + u + k = n) :
    e + (u+1) + k = n ∧ n - (e+1) = u+k ∧ n - e = (u+k)+1 := by
  omega

open CellsProofs.Chemistry.DiscreteJump in
/-- Hook D exchanges a concentration quantum between two smooth species.
Use the ideal energy secant, including zero endpoints by continuity.
This energy has no discrete factorial term. -/
theorem step_energy (s q μ ν x y : ℝ) :
    smooth s μ (x-q) + smooth s ν (y+q)
      - s * q * ((ν + meanLog y (y+q)) - (μ + meanLog x (x-q))) =
    smooth s μ x + smooth s ν y := by
  have h₁ := smooth_balance s 1 μ x (x-q) 0
  have h₂ := smooth_balance s 1 ν y (y+q) 0
  simp only [site, rem, Nat.cast_zero, zero_mul, sub_zero] at h₁ h₂
  linarith only [h₁, h₂]

end
end CellsProofs.Transport.SwitchRing
