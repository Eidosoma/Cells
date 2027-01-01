import CellsProofs.Tissue.TubeTransport

/-! # Withdrawing almost all the liquid in a mixed chamber (FR-67)

One stage of passive withdrawal, without credits to the donor. Amounts are
in amol, volumes in pL and concentrations in µM. All arithmetic is real.
The two binary64 examples supply the rounded inputs or spacing explicitly.
-/

namespace CellsProofs.Tissue.TubeDrain

/-- Three errors survive division by the reported volume w. The old stock
x may differ from c*v, the amount debit p from c*q, and w from v-q. -/
theorem drain_defect {w : ℝ} (hw : 0 < w) (x c v q p : ℝ) :
    (x - p)/w - c = ((x - c*v) + (c*q - p) + c*((v-q)-w))/w := by
  field_simp
  ring

/-- Recovering the exact product of volume q and the stored concentration c
still leaves a proportional share of the old division residual to debit. -/
theorem share_correction {v : ℝ} (hv : 0 < v) (x c q : ℝ) :
    c*q + (x - c*v)*(q/v) = (x/v)*q ∧
    x - (c*q + (x - c*v)*(q/v)) = (x/v)*(v-q) := by
  constructor <;> field_simp <;> ring

/-- Exact withdrawals from one mixed pool can be checked in aggregate.
This equivalence needs positive stock. At zero stock the liquid cap still
applies independently. -/
theorem gross_shares {ι : Type*} (s : Finset ι) (q : ι → ℝ)
    {x v : ℝ} (hx : 0 < x) (hv : 0 < v) (cap : ℝ) :
    (∑ i ∈ s, (x/v)*q i) ≤ cap*x ↔ (∑ i ∈ s, q i) ≤ cap*v := by
  rw [← Finset.mul_sum, show cap*x = (x/v)*(cap*v) by field_simp; ring]
  exact mul_le_mul_iff_of_pos_left (div_pos hx hv)

/-- If errors scale with the *remaining* amount and volume, the bound no
longer depends on how little liquid t is left. The hypothesis on ρ covers
rounding in the final quotient. This specializes the absolute reserve bound
to the remaining stock, with no further withdrawal. -/
theorem relative_readout {t c x w readout ε δ ρ : ℝ}
    (ht : 0 < t) (hc : 0 ≤ c) (small : δ < 1)
    (volume : |w - t| ≤ δ*t) (mass : |x - c*t| ≤ ε*(c*t))
    (reported : |readout - x/w| ≤ ρ) :
    0 < w ∧ |readout - c| ≤ ρ + (ε + δ)*c/(1-δ) := by
  have margin : δ*t < (1-0)*t := by simpa using mul_lt_mul_of_pos_right small ht
  obtain ⟨hw, h⟩ := TubeTransport.reserve_readout (cap := 0) (debit := 0) (credit := 0)
    zero_le_one ht.le (by simp) le_rfl margin
    (by simpa using volume) (ε := ε*(c*t)) (c := c) (by simpa using mass) reported
  refine ⟨hw, h.trans_eq ?_⟩
  rw [abs_of_nonneg hc, show (1-0)*t - δ*t = (1-δ)*t by ring,
    show ε*(c*t) + c*(δ*t) = ((ε + δ)*c)*t by ring, mul_div_mul_right _ _ ht.ne']

/-- At 1 amol in 3 pL the supplied c is the binary64 value immediately
below 1/3. The exact product with that c leaves a 1/8 µM excess over c.
In the second example, using the exact mass at 1 µM but rounding the
withdrawal 3*(1-2⁻⁵³) to 3-2⁻⁵¹ leaves a 3/4 µM quotient. -/
theorem separate_roundings :
    let c : ℝ := 6004799503160661/2^54
    let q : ℝ := 3 - 1/2^51
    1 - 3*c = 1/2^54 ∧ (1 - c*q)/(3-q) = c + 1/8 ∧
    (3 - 3*(1 - 1/2^53))/(3-q) = 3/4 := by
  norm_num

/-- Suppose the initial total is 2 amol, and the donor retains 2t pL.
If the receiver lies on the grid 2-k*t and the two stored amounts sum
to exactly 2, the donor concentration is a multiple of 1/2. For binary64
in [1,2], take t = 2⁻⁵². No such pair can give the donor 1/3 µM. -/
theorem endpoint_spacing {t x y : ℝ} (ht : 0 < t) (k : ℤ)
    (grid : y = 2 - k*t) (balance : x+y = 2) :
    x/(2*t) = (k:ℝ)/2 ∧ 1/6 ≤ |x/(2*t) - 1/3| := by
  have multiple : x/(2*t) = (k:ℝ)/2 := by
    rw [show x = k*t by linarith, mul_div_mul_right _ _ ht.ne']
  refine ⟨multiple, ?_⟩
  rw [multiple]
  rcases le_or_gt k 0 with h | h
  · have a : (k:ℝ) ≤ 0 := by exact_mod_cast h
    exact le_trans (by linarith only [a]) (neg_le_abs _)
  · have a : (1:ℝ) ≤ k := by exact_mod_cast (show 1 ≤ k by omega)
    exact le_trans (by linarith only [a]) (le_abs_self _)

/-- The grid also forces a nonzero amount discrepancy if the donor is
closer than 1/6 µM to 1/3 µM. The ledger must retain at least this much
outside the two high words in order to balance the initial 2 amol. -/
theorem minimum_balance {t x y ε : ℝ} (ht : 0 < t) (k : ℤ)
    (grid : y = 2 - k*t) (small : ε < 1/6)
    (accurate : |x/(2*t) - 1/3| ≤ ε) :
    0 < (1/6-ε)*(2*t) ∧ (1/6-ε)*(2*t) ≤ |2 - (x+y)| := by
  have pos : 0 < 2*t := by positivity
  have gap := (endpoint_spacing (x := 2-y) ht k grid (by ring)).2
  have triangle := abs_sub_le ((2-y)/(2*t)) (x/(2*t)) (1/3)
  rw [← sub_div, show 2-y-x = 2-(x+y) by ring, abs_div, abs_of_pos pos] at triangle
  exact ⟨mul_pos (sub_pos.mpr small) pos,
    (le_div_iff₀ pos).mp (by linarith only [gap, triangle, accurate])⟩

end CellsProofs.Tissue.TubeDrain
