import CellsProofs.Tissue.OverlappingFieldExchange
import CellsProofs.Tissue.ChargeAnchor

/-! # Sampling and pricing a field stored relative to a uniform baseline

Amounts are in fmol, volume in pL and ideal free energy in units of RT.
The exact identities apply to one species. The last three results model just the
nearest-grid rounding of a restage difference at fixed local spacing.
-/

namespace CellsProofs.Tissue.FieldIncrement

open CellsProofs.Tissue.ContinuumFieldExchange (mean relative relative_expand ideal)
open CellsProofs.Tissue.OverlappingFieldExchange
noncomputable section

/-- The voxel baseline and the port reference can differ. The target is the
new increment to store directly, even when the preceding partition was different. -/
def target (base ref scale sampled : ℝ) : ℝ :=
  (scale - 1) * base + (base - ref) + scale * sampled

theorem target_stock (base ref scale sampled : ℝ) :
    ref + target base ref scale sampled = scale * (base + sampled) := by
  unfold target
  ring

/-- Normalized geometric weights allow the baseline to pass through sampling. -/
theorem partitioned_sample {P V : Type*} [Fintype P] [Fintype V] [Nonempty V]
    (w : P → V → ℝ) (p : P) (inc : V → ℝ) (base ref : ℝ) (hw : ∑ v, w p v = 1) :
    ref + target base ref (1 / divisor w p) (mean (w p) inc) =
      mean (share w p) (fun v => base + inc v) := by
  rw [target_stock]
  have hs : mean (share w p) (fun v => base + inc v) =
      mean (w p) (fun v => base + inc v) / divisor w p := by
    unfold mean share
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun v _ => div_mul_eq_mul_div _ _ _
  rw [hs]
  simp only [mean, mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hw]
  ring

theorem unshared_target (base sampled : ℝ) : target base base 1 sampled = sampled := by
  simp [target]

/-- Positive pending uptake is the difference of increments with a common reference. -/
theorem pending_from_increments (ref latched current : ℝ) :
    (ref + latched) - (ref + current) = latched - current := by ring

/-- Subtract proportional uptake or distribute secretion over the allocated
volume. Both increment formulas return the same parcel as the total-stock law. -/
theorem parcel_return (base inc uptake : ℝ) {sample scale : ℝ}
    (hn : 0 < sample) (hs : 0 < scale) :
    base + (if 0 ≤ uptake then inc - uptake / sample * (base + inc)
            else inc + (-uptake) / scale) =
      endpointStock (base + inc) sample (sample - uptake) (1 / scale) := by
  simp only [endpointStock, sub_le_self_iff]
  split <;> field_simp <;> ring

/-- In the small-increment branch the second term is evaluated with log1p.
A zero baseline takes the full positive stock branch. -/
def logConcentration (base inc vol : ℝ) : ℝ :=
  if 0 < base ∧ |inc| ≤ base / 2 then
    Real.log (base / vol) + Real.log (1 + inc / base)
  else Real.log ((base + inc) / vol)

theorem guarded_log {base inc vol : ℝ} (hn : 0 < base + inc) (hv : 0 < vol) :
    logConcentration base inc vol = Real.log ((base + inc) / vol) := by
  unfold logConcentration
  split
  · rename_i h
    have hb := h.1
    have he : 1 + inc / base = (base + inc) / base := by
      rw [add_div, div_self hb.ne']
    rw [he, ← Real.log_mul (div_pos hb hv).ne' (div_pos hn hb).ne']
    congr 1
    field_simp
    ring
  · rfl

theorem zero_baseline (inc vol : ℝ) :
    logConcentration 0 inc vol = Real.log (inc / vol) := by
  simp [logConcentration]

/-- Near unit concentration a single log1p can avoid adding opposite rounded logs. -/
theorem centered_log {base inc vol : ℝ} (hn : 0 < base + inc) (hv : 0 < vol) :
    Real.log (1 + ((base - vol) + inc) / vol) = logConcentration base inc vol := by
  rw [guarded_log hn hv]
  congr 1
  field_simp
  ring

/-- Both the staged amount and its effective volume carry the same positive scale. -/
theorem stage_log {base inc vol scale : ℝ} (ref : ℝ) (hn : 0 < base + inc)
    (hv : 0 < vol) (hs : 0 < scale) :
    Real.log ((ref + target base ref scale inc) / (scale * vol)) =
      logConcentration base inc vol := by
  rw [target_stock, mul_div_mul_left _ _ hs.ne', guarded_log hn hv]

/-- Signed ideal free-energy change at a fixed stage volume. The linear term
uses the sampled concentration before partitioning. The relative entropy uses
the actual, partitioned stocks. -/
theorem stage_energy {base inc vol scale final : ℝ} (ref : ℝ)
    (hn : 0 < base + inc) (hv : 0 < vol) (hs : 0 < scale) (hf : 0 < final) :
    let initial := ref + target base ref scale inc
    let linear := -Real.log (scale * vol) - 1
    (final - initial) * logConcentration base inc vol + relative final initial =
      ideal linear final - ideal linear initial := by
  dsimp only
  have hi : 0 < ref + target base ref scale inc := by
    rw [target_stock]
    exact mul_pos hs hn
  rw [← stage_log ref hn hv hs, Real.log_div hi.ne' (mul_pos hs hv).ne',
    relative_expand (-Real.log (scale * vol) - 1) hf hi]
  unfold ideal
  ring

/-- With this ideal energy convention, starting at unit concentration makes
the first-order term zero. Every nonzero finite change then costs energy. -/
theorem unit_minimum {vol final : ℝ} (hv : 0 < vol) (hf : 0 < final) (hne : final ≠ vol) :
    ideal (-Real.log vol - 1) vol < ideal (-Real.log vol - 1) final := by
  have hq := div_nonneg hf.le hv.le
  have h : 0 < relative final vol := by
    refine mul_pos hv (lt_of_le_of_ne (InformationTheory.klFun_nonneg hq) ?_)
    exact Ne.symm fun hz =>
      hne ((div_eq_one_iff_eq hv.ne').mp ((InformationTheory.klFun_eq_zero_iff hq).mp hz))
  rw [relative_expand (-Real.log vol - 1) hf hv] at h
  unfold ideal at *
  linarith

/-- Keeping the target directly leaves a separate roundoff budget for the booked
difference. This bound covers one rounding, before any further accumulation. -/
theorem booked_error {prev next booked spacing : ℝ} (hs : 0 < spacing)
    (nearest : ∀ j : ℤ, |next - prev - booked| ≤ |next - prev - spacing * j|) :
    |next - (prev + booked)| ≤ spacing / 2 := by
  rw [← sub_sub]
  exact ChargeAnchor.nearest_grid_error hs nearest

/-- A previous increment aligned to a coarse grid can erase a much smaller
target if the difference is rounded first. The strict bound excludes ties. -/
theorem rounded_restage_loss {x spacing : ℝ} (n : ℤ) (hs : 0 < spacing)
    (hx : |x| < spacing / 2) :
    let prev := spacing * n
    prev + spacing * round ((x - prev) / spacing) = 0 := by
  dsimp only
  have hz : round (x / spacing) = 0 := by
    rw [round_eq_zero_iff, Set.mem_Ico]
    rw [abs_lt] at hx
    constructor
    · rw [le_div_iff₀ hs]
      linarith
    · rw [div_lt_iff₀ hs]
      linarith
  rw [sub_div, mul_div_cancel_left₀ _ hs.ne', round_sub_intCast, hz]
  push_cast
  ring

/-- At 27500 fmol the binary64 spacing is 2⁻³⁸ fmol. A 10⁻¹² fmol target
is strictly inside the rounding interval of the change back from half allocation. -/
theorem half_to_full_loss :
    let prev : ℝ := -27500
    let spacing : ℝ := 1 / 2 ^ 38
    let x : ℝ := 1 / 10 ^ 12
    prev + spacing * round ((x - prev) / spacing) = 0 ∧ target 55000 55000 1 x = x ∧ 0 < x := by
  dsimp only
  have h := rounded_restage_loss (x := 1 / 10 ^ 12) (spacing := 1 / 2 ^ 38)
    (-7559142440960000) (by norm_num) (by
      rw [abs_of_pos (by norm_num)]
      norm_num)
  refine ⟨?_, unshared_target _ _, by norm_num⟩
  convert h using 2 <;> norm_num

/-- Unit volume and unit initial amount. A log residual of minus the signed
change flips the sign no matter how small that change is. This implication
assumes the residual and does not model a particular logarithm implementation. -/
theorem unit_slope_error {d : ℝ} (hp : 0 < 1 + d) (hd : d ≠ 0) :
    0 < relative (1 + d) 1 ∧ d * (-d) + relative (1 + d) 1 < 0 := by
  have hn : 1 + d ≠ 1 := by simpa using hd
  have hl := mul_lt_mul_of_pos_left (Real.log_lt_sub_one_of_pos hp hn) hp
  have hm := unit_minimum zero_lt_one hp hn
  rw [relative_expand (-1) hp zero_lt_one]
  simp only [ideal, Real.log_one] at hm ⊢
  constructor <;> linarith

/-- Starting at exactly one, all decompositions with baseline between
half and twice the volume fit the broader centered-log test. -/
theorem centered_at_unit {base inc vol : ℝ} (hv : 0 < vol)
    (lo : vol / 2 ≤ base) (hi : base ≤ 2 * vol) (unit : base + inc = vol) :
    |inc| ≤ vol ∧ (base - vol) + inc = 0 ∧
      Real.log (1 + ((base - vol) + inc) / vol) = 0 := by
  have hz : (base - vol) + inc = 0 := by linarith
  refine ⟨abs_le.mpr ⟨by linarith, by linarith⟩, hz, ?_⟩
  simp [hz]

end

end CellsProofs.Tissue.FieldIncrement
