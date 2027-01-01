import CellsProofs.Tissue.TubeDrain

/-! # Splitting a mixed withdrawal over several outlets (FR-67)

One passive stage. Each packet has a single receiving chamber. Several
packets may share a chamber, including the two layers of one edge. Use
pL for liquid, amol for stock and µM for concentration. All equalities
are over the reals. Rounded packets and endpoint errors are inputs.
-/

namespace CellsProofs.Tissue.TubeOutlets

variable {I J R : Type*} [Fintype I] [Fintype J] [Fintype R] [DecidableEq R]

/-- Add all packets going to the same receiver, including parallel edges. -/
noncomputable def credit (dest : I → R) (p : I → ℝ) (r : R) : ℝ :=
  ∑ i with dest i = r, p i

theorem total_credit (dest : I → R) (p : I → ℝ) :
    ∑ r, credit dest p r = ∑ i, p i :=
  Finset.sum_fiberwise Finset.univ dest p

/-- Keep a signed remainder at each endpoint. The same identity applies
to liquid or solute. A remainder is the exact settlement minus its high word. -/
theorem rounded_balance (dest : I → R) (p : I → ℝ)
    {old new tail : R → ℝ} {x y t : ℝ}
    (debit : y + t = x - ∑ i, p i)
    (receipt : ∀ r, new r + tail r = old r + credit dest p r) :
    (y + ∑ r, new r) + (t + ∑ r, tail r) = x + ∑ r, old r := by
  have h := Finset.sum_congr (s₁ := Finset.univ) rfl (fun r _ => receipt r)
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, total_credit] at h
  linarith only [debit, h]

/-- Uniformity at the receivers requires proportional delivery to each
one. Together those conditions also suffice for the donor. -/
theorem uniform_iff (dest : I → R) (q p : I → ℝ) (w : R → ℝ) (v c : ℝ)
    (donor : 0 < v - ∑ i, q i) (receivers : ∀ r, 0 < w r + credit dest q r) :
    ((c*v - ∑ i, p i) / (v - ∑ i, q i) = c ∧
      ∀ r, (c*w r + credit dest p r) / (w r + credit dest q r) = c) ↔
    ∀ r, credit dest p r = c * credit dest q r := by
  constructor
  · intro h r
    have hr := (div_eq_iff (receivers r).ne').mp (h.2 r)
    rw [mul_add] at hr
    exact add_left_cancel hr
  · intro h
    have ht : (∑ i, p i) = c * ∑ i, q i := by
      rw [← total_credit dest p, ← total_credit dest q, Finset.mul_sum]
      exact Finset.sum_congr rfl (fun r _ => h r)
    constructor
    · rw [div_eq_iff donor.ne', ht, mul_sub]
    · intro r
      rw [div_eq_iff (receivers r).ne', h, mul_add]

/-- A proportional withdrawal preserves a uniform solution, regardless
of how it is divided among receivers. -/
theorem proportional (dest : I → R) (q : I → ℝ) (w : R → ℝ) (v c : ℝ)
    (donor : 0 < v - ∑ i, q i) (receivers : ∀ r, 0 < w r + credit dest q r) :
    (c*v - ∑ i, c*q i) / (v - ∑ i, q i) = c ∧
    ∀ r, (c*w r + credit dest (fun i => c*q i) r) / (w r + credit dest q r) = c := by
  apply (uniform_iff dest q _ w v c donor receivers).mpr
  intro r
  exact (Finset.mul_sum _ q c).symm

/-- For equal total liquid, a difference in the signed solute errors
is amplified by the reciprocal remaining volume. The two allocations
may have different numbers of packets. Quotients precede rounding. -/
theorem partition_gap (q p : I → ℝ) (u a : J → ℝ) (x v c : ℝ)
    (same : ∑ i, q i = ∑ j, u j) :
    (x - ∑ i, p i) / (v - ∑ i, q i) - (x - ∑ j, a j) / (v - ∑ j, u j) =
    ((∑ j, (a j - c*u j)) - ∑ i, (p i - c*q i)) / (v - ∑ i, q i) := by
  rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
    same, ← sub_div]
  congr 1
  ring

omit [Fintype I] in
/-- Absolute per-packet error at most ε times the volume gives a bound
independent of the packet count. ε has units of concentration. -/
theorem packet_sum_bound (s : Finset I) (q p : I → ℝ) {c ε : ℝ}
    (packet : ∀ i, |p i - c*q i| ≤ ε*q i) :
    |(∑ i ∈ s, p i) - c * ∑ i ∈ s, q i| ≤ ε * ∑ i ∈ s, q i := by
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
  exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => packet i)

omit [Fintype R] in
/-- A receiver dilutes the packet error in its final volume. This bound
applies before rounding the final amount, volume and concentration. -/
theorem receiver_bound (dest : I → R) (q p : I → ℝ) (r : R) {c ε w : ℝ}
    (pos : 0 < w + credit dest q r) (packet : ∀ i, |p i - c*q i| ≤ ε*q i) :
    |(c*w + credit dest p r) / (w + credit dest q r) - c| ≤
      ε * credit dest q r / (w + credit dest q r) := by
  rw [TubeTransport.concentration_defect pos, mul_add, add_sub_add_left_eq_sub]
  exact div_le_div_of_nonneg_right (packet_sum_bound _ q p packet) pos.le

/-- A guard on individual rounded liquid packets u implies a bound on
the exact withdrawal. The sufficient test in the other direction needs
a margin as well. A tie at the exact rate can go either way. -/
theorem packet_guard (q u : I → ℝ) {η cap v : ℝ}
    (small : η < 1) (liquid : ∀ i, |u i - q i| ≤ η*q i) :
    ((∑ i, u i) ≤ cap*v → (∑ i, q i) ≤ (cap/(1-η))*v) ∧
    ((1+η)*(∑ i, q i) ≤ cap*v → (∑ i, u i) ≤ cap*v) := by
  have h := packet_sum_bound Finset.univ q u (c := 1) (ε := η)
    (fun i => by simpa using liquid i)
  rw [one_mul, abs_le] at h
  constructor
  · intro hu
    rw [div_mul_eq_mul_div, le_div_iff₀ (sub_pos.mpr small)]
    linarith only [h.1, hu]
  · intro hq
    linarith only [h.2, hq]

/-- Allow α amol on settlement, δ pL on volume (including the net rate
sum) and ρ µM on the final division. The cap bounds exact withdrawal. -/
theorem reserve_bound (q p : I → ℝ) {c v cap x w readout ε α δ ρ : ℝ}
    (hc : cap ≤ 1) (hv : 0 ≤ v) (limit : ∑ i, q i ≤ cap*v)
    (margin : δ < (1-cap)*v) (packet : ∀ i, |p i - c*q i| ≤ ε*q i)
    (stock : |x - (c*v - ∑ i, p i)| ≤ α) (vol : |w - (v - ∑ i, q i)| ≤ δ)
    (reported : |readout - x/w| ≤ ρ) :
    0 < w ∧ |readout - c| ≤ ρ + (α + ε * (∑ i, q i) + |c| * δ) / ((1-cap)*v-δ) := by
  have h := packet_sum_bound Finset.univ q p packet
  have mass : |x - c*(v - ∑ i, q i)| ≤ α + ε * ∑ i, q i := by
    rw [show x - c*(v - ∑ i, q i) =
        (x - (c*v - ∑ i, p i)) + (c*(∑ i, q i) - ∑ i, p i) by ring]
    exact (abs_add_le _ _).trans (add_le_add stock (by rw [abs_sub_comm]; exact h))
  exact TubeTransport.reserve_readout hc hv limit (le_refl 0) margin
    (by simpa using vol) (by simpa using mass) reported

/-- Unit roundoff for binary64 with rounding to nearest. -/
noncomputable def u : ℝ := 1 / 2^53

/-- Binary64 approximation to the default cap of 90%. -/
noncomputable def defaultCap : ℝ := 8106479329266893 / 2^53

/-- For any number of outlets the specified local rounding budgets imply
a relative donor error below the 2 × 10⁻¹³ replay tolerance. The liquid
guard acts on the rounded shares l. This is a conditional result about
real errors, not a verification of the implementation of floating point. -/
theorem default_readout (q l p : I → ℝ) {v c x w readout : ℝ}
    (hv : 0 < v) (hc : 0 ≤ c)
    (guard : ∑ i, l i ≤ defaultCap*v)
    (liquid : ∀ i, |l i - q i| ≤ 3*u*q i)
    (solute : ∀ i, |p i - c*q i| ≤ 5*u*c*q i)
    (stock : |x - (c*v - ∑ i, p i)| ≤ 2*u*c*v)
    (vol : |w - (v - ∑ i, q i)| ≤ 5*u*v)
    (reported : |readout - x/w| ≤ u * |x/w|) :
    0 < w ∧ |readout - c| ≤ 13/10^15*c := by
  let f := defaultCap / (1-3*u)
  let b : ℝ := 128/10^16
  have hu : 0 ≤ u := by norm_num [u]
  have limit : ∑ i, q i ≤ f*v :=
    (packet_guard q l (by norm_num [u] : 3*u < 1) liquid).1 guard
  have margin : 5*u*v < (1-f)*v :=
    mul_lt_mul_of_pos_right (by norm_num [f, defaultCap, u]) hv
  obtain ⟨pos, raw⟩ := reserve_bound q p (by norm_num [f, defaultCap, u] : f ≤ 1)
    hv.le limit margin solute stock vol (readout := x/w) (ρ := 0) (by simp)
  rw [zero_add, abs_of_nonneg hc] at raw
  have e : |x/w - c| ≤ b*c := by
    refine raw.trans ((div_le_iff₀ (sub_pos.mpr margin)).mpr ?_)
    calc
      _ ≤ 2*u*c*v + 5*u*c*(f*v) + c*(5*u*v) := by gcongr
      _ = (2*u + 5*u*f + 5*u)*c*v := by ring
      _ ≤ (b*((1-f)-5*u))*c*v := by
        gcongr
        norm_num [u, b, f, defaultCap]
      _ = b*c*((1-f)*v - 5*u*v) := by ring
  have size := abs_add_le (x/w - c) c
  rw [sub_add_cancel, abs_of_nonneg hc] at size
  refine ⟨pos, (abs_sub_le readout (x/w) c).trans ?_⟩
  calc
    _ ≤ u*(b*c + c) + b*c := add_le_add (reported.trans
      (mul_le_mul_of_nonneg_left (size.trans (add_le_add e le_rfl)) hu)) e
    _ = (u*(b+1) + b)*c := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_right (by norm_num [u, b]) hc

/-- Any finite number of receivers on the same amount grid has a total
increment on that grid. If 1 amol is m ticks and 2t pL remain, a donor
accurate to ε < 1/6 µM needs a nonzero signed amount balance. -/
theorem grid_balance (old new : I → ℝ) (k : I → ℤ) (m : ℤ)
    {x t ε : ℝ} (ht : 0 < t) (unit : 1 = m*t)
    (grid : ∀ i, new i - old i = k i*t)
    (small : ε < 1/6) (accurate : |x/(2*t) - 1/3| ≤ ε) :
    0 < (1/6-ε)*(2*t) ∧
    (1/6-ε)*(2*t) ≤ |(1 + ∑ i, old i) - (x + ∑ i, new i)| := by
  have total : (∑ i, new i) - (∑ i, old i) = ((∑ i, k i) : ℤ) * t := by
    rw [← Finset.sum_sub_distrib, Int.cast_sum, Finset.sum_mul]
    exact Finset.sum_congr rfl (fun i _ => grid i)
  have g : 1 + ((∑ i, new i) - ∑ i, old i) = 2 - (↑(m - ∑ i, k i) : ℝ)*t := by
    rw [Int.cast_sub, sub_mul, ← unit, total]
    ring
  have h := TubeDrain.minimum_balance ht _ g small accurate
  rwa [show (1 + ∑ i, old i) - (x + ∑ i, new i) =
    2 - (x + (1 + ((∑ i, new i) - ∑ i, old i))) by ring]

end CellsProofs.Tissue.TubeOutlets
