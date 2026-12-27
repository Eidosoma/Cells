import CellsProofs.Chemistry.QuadFold
import CellsProofs.Chemistry.ReactionSpectralBound

/-! # From stored sensor amounts to the D569 concentration input

A collective team consumes one binary64 concentration per species. Treat
the real values of those words as inputs, and distinguish a change of input
from arithmetic error in evaluating the team. The comparison to the exact
sum of reference and increment is stronger. The rounding residuals below
are real differences and need not themselves be representable in binary64.
-/

namespace CellsProofs.Chemistry.SensorPrecision

open CellsProofs.Chemistry.ReactionSpectralBound

noncomputable section

variable {I J : Type*} [Fintype I] [Fintype J]

/-- One output team. The row of mixing coefficients need not be positive
for the bound. Fixed setpoints, basal terms and fixed shifts contribute to
the intercept. Sensor-dependent shifts require their own error estimate. -/
structure Team (I J : Type*) where
  weight : J → I → ℝ
  mix : J → ℝ
  site : J → ℝ
  scale : J → ℝ
  gain : ℝ
  offset : ℝ
  scale_pos : ∀ j, 0 < scale j

def logit (t : Team I J) (c : I → ℝ) : ℝ :=
  t.gain * (∑ j, t.mix j * (t.site j * ((∑ i, t.weight j i * c i) / t.scale j))) +
    t.offset

/-- Combine the paths from the same species before taking magnitudes.
The concentration is shared by the teams at a node. -/
def sensitivity (t : Team I J) (i : I) : ℝ :=
  t.gain * ∑ j, t.mix j * (t.site j * (t.weight j i / t.scale j))

theorem logit_difference (t : Team I J) (x y : I → ℝ) :
    logit t x - logit t y = ∑ i, sensitivity t i * (x i - y i) := by
  unfold logit sensitivity
  rw [add_sub_add_right_eq_sub, ← mul_sub, ← Finset.sum_sub_distrib]
  simp_rw [← mul_sub, ← sub_div, ← Finset.sum_sub_distrib, ← mul_sub,
    div_eq_mul_inv, Finset.sum_mul, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  ring

/-- The two signed residuals can reinforce or cancel one another. Here
n, d and a are the reference, increment and reconstructed amount in fmol,
v is volume in pL and c is the concentration word in mM. -/
theorem concentration_residual {v : ℝ} (hv : 0 < v) (n d a c : ℝ) :
    (n+d)/v - c = ((n+d-a) + (a-v*c))/v := by
  field_simp

def inputRadius (t : Team I J) (n d a c : I → ℝ) (v : ℝ) : ℝ :=
  ∑ i, |sensitivity t i| * ((|n i + d i - a i| + |a i - v * c i|) / v)

/-- The signed correction retains cancellations between species and
between the two rounding operations. It vanishes exactly when the two
input conventions give the same exact logit. -/
theorem logit_residual (t : Team I J) (n d a c : I → ℝ) {v : ℝ} (hv : 0 < v) :
    logit t (fun i => (n i + d i)/v) - logit t c =
      ∑ i, sensitivity t i * (((n i + d i - a i) + (a i - v*c i))/v) := by
  rw [logit_difference]
  exact Finset.sum_congr rfl fun i _ =>
    congrArg (sensitivity t i * ·) (concentration_residual hv (n i) (d i) (a i) (c i))

/-- Error incurred before the first weighted product. This statement does
not assume correctly rounded arithmetic or certify the supplied words. -/
theorem logit_input_bound (t : Team I J) (n d a c : I → ℝ) {v : ℝ} (hv : 0 < v) :
    |logit t (fun i => (n i + d i)/v) - logit t c| ≤ inputRadius t n d a c v := by
  rw [logit_difference]
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  refine Finset.sum_le_sum fun i _ => ?_
  simpa only [sub_self, abs_zero, add_zero, ← mul_sub] using
    QuadFold.sensor_input_bound hv (n i) (d i) (a i) (c i) (sensitivity t i)
      (sensitivity t i * c i)

/-- Arithmetic error is assessed from the concentration words. Only a
comparison starting with the two stored amounts needs the additional term. -/
theorem stored_logit_bound (t : Team I J) (n d a c : I → ℝ) {v z err : ℝ}
    (hv : 0 < v) (arithmetic : |logit t c - z| ≤ err) :
    |logit t (fun i => (n i + d i)/v) - z| ≤ inputRadius t n d a c v + err :=
  (abs_sub_le _ (logit t c) _).trans
    (add_le_add (logit_input_bound t n d a c hv) arithmetic)

/-- Sufficient separation for two different samples. The conclusion is
about exact transfers in the scheduled reaction pair. -/
theorem separated_transfers {x y z w ε δ : ℝ}
    (hx : |x-z| ≤ ε) (hy : |y-w| ≤ δ) (separated : z + ε < w - δ) :
    sensorTransfer x < sensorTransfer y := by
  apply sensor_transfer_strict
  linarith only [(abs_le.mp hx).2, (abs_le.mp hy).1, separated]

private def coefficient (z : ℝ) : ℝ := (1 / (1 + Real.exp (-z))) / 40

private theorem coefficient_pos (z : ℝ) : 0 < coefficient z := by
  unfold coefficient
  positivity

private theorem transfer_sandwich (z : ℝ) :
    coefficient z * (39/40)^2 ≤ sensorTransfer z ∧ sensorTransfer z ≤ coefficient z := by
  let c := coefficient z
  let q := 1 - c + 2*c^2/3
  have hc : 0 < c := coefficient_pos z
  have hu : c < 1/40 := by
    unfold c coefficient
    apply div_lt_div_of_pos_right _ (by norm_num)
    exact (div_lt_one (by positivity)).mpr (by linarith [Real.exp_pos (-z)])
  have lo : 39/40 ≤ q := by unfold q; nlinarith
  have hi : q ≤ 1 := by unfold q; nlinarith
  have hp : 0 < c*q := mul_pos hc ((by norm_num : (0:ℝ) < 39/40).trans_le lo)
  have hq := mul_le_of_le_one_right hc.le hi
  change c * (39/40)^2 ≤ c*q*(1-c*q) ∧ c*q*(1-c*q) ≤ c
  rw [sq, ← mul_assoc]
  have htail : 39/40 ≤ 1 - c*q := (by norm_num : (39:ℝ)/40 ≤ 1 - 1/40).trans
    (sub_le_sub_left (hq.trans hu.le) 1)
  exact ⟨mul_le_mul (mul_le_mul_of_nonneg_left lo hc.le) htail
      (by norm_num) hp.le,
    (mul_le_of_le_one_right hp.le (sub_le_self 1 hp.le)).trans hq⟩

private theorem transfer_pos (z : ℝ) : 0 < sensorTransfer z :=
  (mul_pos (coefficient_pos z) (by norm_num : (0:ℝ) < (39/40)^2)).trans_le
    (transfer_sandwich z).1

/-- Stage and booking errors enter separately in fmol. The other two
terms are dimensionless logit bounds. -/
theorem stored_transfer_bound (t : Team I J) (n d a c : I → ℝ) {v z err b stage : ℝ}
    (hv : 0 < v) (arithmetic : |logit t c - z| ≤ err)
    (booking : |sensorTransfer z - b| ≤ stage) :
    let x := logit t (fun i => (n i + d i)/v)
    |sensorTransfer x - b| ≤ (inputRadius t n d a c v + err) *
      max (sensorTransfer x) (sensorTransfer z) + stage := by
  intro x
  apply (abs_sub_le _ (sensorTransfer z) _).trans
  refine add_le_add ((sensor_transfer_budget x z).trans ?_) booking
  apply mul_le_mul_of_nonneg_right (stored_logit_bound t n d a c hv arithmetic)
  exact (transfer_pos z).le.trans (le_max_right _ _)

/-- The two flanking inputs in the scheduled stress test have exact
transfers differing by more than a factor of two. No decimal fit to the
exponential is needed. -/
theorem flanking_transfers : 2 * sensorTransfer (-1) < sensorTransfer 1 := by
  have he : (9:ℝ)/4 ≤ Real.exp 1 := by
    rw [show (1:ℝ) = 1/2 + 1/2 by norm_num, Real.exp_add]
    have h := Real.add_one_le_exp (1/2)
    nlinarith
  have hr : coefficient 1 = Real.exp 1 * coefficient (-1) := by
    unfold coefficient
    rw [neg_neg, Real.exp_neg]
    field_simp
    exact add_comm _ _
  have h := mul_le_mul_of_nonneg_right he (coefficient_pos (-1)).le
  rw [← hr] at h
  linarith only [(transfer_sandwich (-1)).2, (transfer_sandwich 1).1,
    h, coefficient_pos (-1)]

/-- Matching a positive value to within a quarter on the symmetric
relative scale forces the estimate into a multiplicative interval. -/
private theorem quarter_interval {x b : ℝ} (hx : 0 < x)
    (h : |b - x| ≤ max |b| |x| / 4) : 3*x ≤ 4*b ∧ 3*b ≤ 4*x := by
  rw [abs_of_pos hx, abs_le] at h
  rcases le_total |b| x with hb | hb
  · rw [max_eq_right hb] at h
    constructor <;> linarith
  rw [max_eq_left hb] at h
  rcases le_total 0 b with hp | hn
  · rw [abs_of_nonneg hp] at h
    constructor <;> linarith
  rw [abs_of_nonpos hn] at h
  linarith

/-- No single transfer estimate can fit both stored
transfers to 25% symmetric relative error, even with exact downstream
arithmetic. This tests the stored pair. D569 uses rounded concentrations. -/
theorem collision_forces_error (b : ℝ) :
    max |b| |sensorTransfer (-1)| / 4 < |b - sensorTransfer (-1)| ∨
    max |b| |sensorTransfer 1| / 4 < |b - sensorTransfer 1| := by
  by_contra! h
  linarith only [(quarter_interval (transfer_pos (-1)) h.1).2,
    (quarter_interval (transfer_pos 1) h.2).1, flanking_transfers, transfer_pos (-1)]

/-- The two stored references differ by two ticks. After adding 1/8 fmol
the grid spacing is four ticks. Every downstream rule that sees only
the nearest concentration must miss at least one stored-pair transfer. -/
theorem rounded_sensor_limit (round readout : ℝ → ℝ) :
    let δ : ℝ := 1 / 2^57
    let q : ℝ := 5/32
    let input := fun z : ℝ => 1/32 + z*δ + 1/8
    (∀ z, |z| ≤ 1 → ∃ k : ℤ, round (input z) = q + (k : ℝ)*(4*δ)) →
    (∀ z, |z| ≤ 1 → |round (input z) - input z| ≤ |q - input z|) →
    ∃ z : ℝ, |z| = 1 ∧ (input z - q)/δ = z ∧ round (input z) = q ∧
      let b := readout (round (input z))
      max |b| |sensorTransfer z| / 4 < |b - sensorTransfer z| := by
  intro δ q input grid near
  have atTick (z : ℝ) (hz : |z| = 1) :
      round (input z) = q ∧ (input z - q)/δ = z :=
    let h := QuadFold.stored_increment_gap hz.le (grid z hz.le) (near z hz.le)
    ⟨h.1, h.2.1⟩
  rcases collision_forces_error (readout q) with lower | upper
  · have h := atTick (-1) (by norm_num)
    exact ⟨-1, by norm_num, h.2, h.1, by rw [h.1]; exact lower⟩
  · have h := atTick 1 (by norm_num)
    exact ⟨1, by norm_num, h.2, h.1, by rw [h.1]; exact upper⟩

/-- In the 1 pL source control the initial amount and the sensor scale
have the same numerical value s. The source rate is 4 k s fmol/s in
both 1/16 s halves. The two intermediate states, the booked extent of
one half and the final sensor input are separate quantities. -/
theorem scheduled_supply {s : ℝ} (hs : 0 < s) (k : ℝ) :
    let h := (1 : ℝ)/16
    let j := 4*k*s
    let d := h*(j + j + 4*j)/6
    (s + h*j)/s = 1 + k/4 ∧ (s + h*(j+j)/4)/s = 1 + k/8 ∧
      d/s = k/4 ∧ (s + d + d)/s = 1 + k/2 := by
  dsimp only
  refine ⟨?_, ?_, ?_, ?_⟩ <;> field_simp <;> ring

/-- Bound the response by replacing exp(-z) with rational endpoints.
The order reverses because sensorTransfer grows strictly with z. -/
private theorem exp_bracket {z a b : ℝ} (ha : 0 < a)
    (h : a < Real.exp (-z) ∧ Real.exp (-z) < b) :
    sensorTransfer (-Real.log b) < sensorTransfer z ∧
      sensorTransfer z < sensorTransfer (-Real.log a) := by
  have hb := (Real.exp_pos (-z)).trans h.2
  refine ⟨sensor_transfer_strict ?_, sensor_transfer_strict ?_⟩
  · linarith only [(Real.lt_log_iff_exp_lt hb).mpr h.2]
  · linarith only [(Real.log_lt_iff_lt_exp ha).mpr h.1]

/-- At k = 2 the exact source doubles the input. If both half-step
extents vanish, the exact subsequent transfer is between 83% and 84%
of the intended transfer. This is a conditional real-arithmetic result,
independent of how a particular processor handles small numbers. -/
theorem lost_supply_transfer :
    83/100 * sensorTransfer 2 < sensorTransfer 1 ∧
      sensorTransfer 1 < 84/100 * sensorTransfer 2 := by
  have h : 367/1000 < Real.exp (-1) ∧ Real.exp (-1) < 368/1000 := by
    have h₀ := abs_le.mp (Real.exp_bound (x := -1) (n := 8) (by norm_num) (by decide))
    norm_num [Finset.sum_range_succ, Nat.factorial] at h₀
    constructor <;> linarith
  have h' : 134/1000 < Real.exp (-2) ∧ Real.exp (-2) < 136/1000 := by
    rw [show (-2:ℝ) = -1 + -1 by norm_num, Real.exp_add]
    constructor <;> nlinarith [Real.exp_pos (-1)]
  obtain ⟨l₁, u₁⟩ := exp_bracket (by norm_num) h
  obtain ⟨l₂, u₂⟩ := exp_bracket (by norm_num) h'
  constructor
  · refine (mul_lt_mul_of_pos_left u₂ (by norm_num : (0:ℝ) < 83/100)).trans
      (lt_trans ?_ l₁)
    norm_num [sensorTransfer, Real.exp_log]
  · refine u₁.trans (lt_trans ?_ (mul_lt_mul_of_pos_left l₂ (by norm_num : (0:ℝ) < 84/100)))
    norm_num [sensorTransfer, Real.exp_log]

end
end CellsProofs.Chemistry.SensorPrecision
