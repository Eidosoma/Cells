import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-! # Pressure decay and the precision of a hydraulic comparison (FR-67)

Use excess pressure above a fixed outlet. A continuous passive discharge
may have a time-dependent relaxation time. At a fixed fraction of the
starting pressure the crossing time samples one of those time constants.
This result is independent of the discrete midpoint update.

For constant resistance per unit length and fixed storage, the time is
affine in length. For a fixed outlet and a cylindrical standpipe it is
proportional to the standpipe diameter squared. A nonnegative fixed
storage adds a nonnegative intercept. Each series uses consistent units.
-/

namespace CellsProofs.Tissue.TubeReadout

open Set

/-- The mean value theorem applied to log pressure. The instantaneous
balance is p' = −p / τ. Neither constant τ nor a fitted exponential is
required. Times and τ have the same units. -/
theorem crossing {p τ : ℝ → ℝ} {t f : ℝ} (ht : 0 < t) (hf : 0 < f)
    (hp : ∀ x ∈ Icc 0 t, 0 < p x) (hc : ContinuousOn p (Icc 0 t))
    (htau : ∀ x ∈ Ioo 0 t, 0 < τ x)
    (balance : ∀ x ∈ Ioo 0 t, HasDerivAt p (-p x / τ x) x)
    (endpt : p t = p 0 * f) :
    ∃ x ∈ Ioo 0 t, t = (-Real.log f) * τ x := by
  have hlog := hc.log (fun x hx => (hp x hx).ne')
  have hd : ∀ x ∈ Ioo 0 t, HasDerivAt (fun y => Real.log (p y)) (-1 / τ x) x := by
    intro x hx
    have h := (hp x (Ioo_subset_Icc_self hx)).ne'
    convert (balance x hx).log h using 1
    field_simp [h, (htau x hx).ne']
    exact mul_comm _ _
  obtain ⟨x, hx, heq⟩ := exists_hasDerivAt_eq_slope _ _ ht hlog hd
  refine ⟨x, hx, ?_⟩
  have h0 := (hp 0 (left_mem_Icc.mpr ht.le)).ne'
  change -1 / τ x = (Real.log (p t) - Real.log (p 0)) / (t - 0) at heq
  rw [endpt, Real.log_mul h0 hf.ne', add_sub_cancel_left, sub_zero,
    div_eq_div_iff (htau x hx).ne' ht.ne'] at heq
  linarith

/-- Nonnegative extra drag at every time cannot shorten the discharge
below the independently calibrated product RC times the log factor. -/
theorem crossing_floor {p η : ℝ → ℝ} {t f C R : ℝ} (ht : 0 < t)
    (hf : f ∈ Ioo (0 : ℝ) 1) (hC : 0 < C) (hR : 0 < R)
    (hp : ∀ x ∈ Icc 0 t, 0 < p x) (hc : ContinuousOn p (Icc 0 t))
    (drag : ∀ x ∈ Ioo 0 t, 0 ≤ η x)
    (balance : ∀ x ∈ Ioo 0 t, HasDerivAt p (-p x / (C * (R + η x))) x)
    (endpt : p t = p 0 * f) :
    (-Real.log f) * (C * R) ≤ t := by
  obtain ⟨x, hx, eq⟩ := crossing (τ := fun x => C * (R + η x)) ht hf.1 hp hc
    (fun x h => mul_pos hC (add_pos_of_pos_of_nonneg hR (drag x h))) balance endpt
  rw [eq]
  exact mul_le_mul_of_nonneg_left
    (mul_le_mul_of_nonneg_left (le_add_of_nonneg_right (drag x hx)) hC.le)
    (neg_nonneg.mpr (Real.log_neg hf.1 hf.2).le)

/-- At fixed storage C the resistance per length r and fixed series
resistance η give an affine crossing time. Exchanging the roles of
storage and resistance gives the same form for variable storage. -/
theorem affine_crossing {p : ℝ → ℝ} {t f C r η L : ℝ}
    (ht : 0 < t) (hf : f ∈ Ioo (0 : ℝ) 1) (hC : 0 < C)
    (hr : 0 < r) (hd : 0 ≤ η) (hL : 0 < L)
    (hp : ∀ x ∈ Icc 0 t, 0 < p x) (hc : ContinuousOn p (Icc 0 t))
    (balance : ∀ x ∈ Ioo 0 t, HasDerivAt p (-p x / (C * (r*L + η))) x)
    (endpt : p t = p 0 * f) :
    let k := (-Real.log f) * C
    t = (k*r)*L + k*η ∧ 0 < k*r ∧ 0 ≤ k*η := by
  obtain ⟨_, _, eq⟩ := crossing (τ := fun _ => C * (r*L + η)) ht hf.1 hp hc
    (fun _ _ => mul_pos hC (add_pos_of_pos_of_nonneg (mul_pos hr hL) hd)) balance endpt
  have hk := mul_pos (neg_pos.mpr (Real.log_neg hf.1 hf.2)) hC
  refine ⟨?_, mul_pos hk hr, mul_nonneg hk.le hd⟩
  rw [eq]
  ring

/-- In a standpipe of area S, one unit of hydraulic head corresponds to
pressure w and storage S. A linear outlet of area A, length L and hydraulic
conductivity K discharges K A H / L at head H. The unknown weight per unit
volume and the initial head cancel from RC. For equal areas τ = L/K. -/
theorem standpipe {w H S A K L : ℝ} (hw : 0 < w) (hh : 0 < H)
    (hs : 0 < S) (ha : 0 < A) (hk : 0 < K) (hl : 0 < L) :
    (S / w) * ((w * H) / (K * A * H / L)) = S / A * (L / K) ∧
    0 < S / A * (L / K) := by
  constructor
  · field_simp
    ring
  · exact mul_pos (div_pos hs ha) (div_pos hl hk)

/-- A line of nonnegative slope meets one closed observation rectangle
exactly when the two opposite corners bracket it. Both the geometry and
the time may vary within their stated intervals. -/
theorem meets_iff {s b xl xu tl tu : ℝ} (hs : 0 ≤ s) (hx : xl ≤ xu) (ht : tl ≤ tu) :
    (∃ x ∈ Icc xl xu, s * x + b ∈ Icc tl tu) ↔
      tl ≤ s * xu + b ∧ s * xl + b ≤ tu := by
  constructor
  · rintro ⟨x, h, l, u⟩
    exact ⟨l.trans (add_le_add_right (mul_le_mul_of_nonneg_left h.2 hs) _),
      (add_le_add_right (mul_le_mul_of_nonneg_left h.1 hs) _).trans u⟩
  · rintro ⟨l, u⟩
    have hm := mul_le_mul_of_nonneg_left hx hs
    have h : max tl (s * xl + b) ∈ Icc (s * xl + b) (s * xu + b) :=
      ⟨le_max_right _ _, max_le l (by linarith)⟩
    obtain ⟨x, hxx, eq⟩ := intermediate_value_Icc hx
      (f := fun x => s * x + b)
      ((continuous_const.mul continuous_id).add continuous_const).continuousOn h
    refine ⟨x, hxx, ?_⟩
    change s * x + b = _ at eq
    rw [eq]
    exact ⟨le_max_left _ _, max_le ht u⟩

/-- Take the lower time at the right edge of a middle reading, and the
upper times at the left edges of two flanking readings. Their chord gives
a lower bound on any common extra timing allowance ε. The intercept
cancels even if its sign is unknown. -/
theorem chord_allowance {a m z u l v s b ε : ℝ}
    (ham : a < m) (hmz : m < z)
    (left : s*a + b ≤ u + ε) (middle : l - ε ≤ s*m + b)
    (right : s*z + b ≤ v + ε) :
    ((z-a)*l - (z-m)*u - (m-a)*v) / (2*(z-a)) ≤ ε := by
  apply (div_le_iff₀ (mul_pos (by norm_num) (sub_pos.mpr (ham.trans hmz)))).mpr
  linarith only [mul_le_mul_of_nonneg_left left (sub_nonneg.mpr hmz.le),
    mul_le_mul_of_nonneg_left middle (sub_nonneg.mpr (ham.trans hmz).le),
    mul_le_mul_of_nonneg_left right (sub_nonneg.mpr ham.le)]

/-- With nonnegative intercept, time divided by geometry cannot rise.
For a standpipe, use the smaller squared diameter of the first reading
and the larger squared diameter of the second. -/
theorem ratio_allowance {a z u l s b ε : ℝ} (ha : 0 < a) (haz : a < z)
    (hb : 0 ≤ b) (left : s*a + b ≤ u + ε) (right : l - ε ≤ s*z + b) :
    (a*l - z*u) / (a+z) ≤ ε := by
  apply (div_le_iff₀ (add_pos ha (ha.trans haz))).mpr
  linarith only [mul_le_mul_of_nonneg_left left (ha.trans haz).le,
    mul_le_mul_of_nonneg_left right ha.le, mul_nonneg hb (sub_nonneg.mpr haz.le)]

end CellsProofs.Tissue.TubeReadout
