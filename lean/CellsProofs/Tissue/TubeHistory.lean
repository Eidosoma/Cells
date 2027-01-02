import CellsProofs.Tissue.TubeTransport

/-! # Passive transport across a history of donor changes (FR-67)

At each step w i p is the liquid weight in p from old pool i, in pL.
It includes retained stock, inflows and positive exchange weights. The
rest of the row comes from prescribed inlets. Compare two concentration
histories at the same weights. Any change in the weights, volume, packet
arithmetic or inlet values must be charged to the local residual.
-/

namespace CellsProofs.Tissue.TubeHistory

open Finset

variable {P : Type*} [Fintype P]

/-- The concentration error times the endpoint volume, less the inherited
error in the old pools, is a local residual in amol. A fresh fraction
1-r of the new liquid attenuates the inherited error. -/
theorem row_bound (w error : P → ℝ) {v r E δ next : ℝ} (hv : 0 < v)
    (hw : ∀ i, 0 ≤ w i) (row : ∑ i, w i ≤ r * v)
    (hE : 0 ≤ E) (old : ∀ i, |error i| ≤ E)
    (defect : |v * next - ∑ i, w i * error i| ≤ v * δ) :
    |next| ≤ r * E + δ := by
  have carried : |∑ i, w i * error i| ≤ r * v * E := by
    refine (abs_sum_le_sum_abs _ _).trans (le_trans ?_ (mul_le_mul_of_nonneg_right row hE))
    rw [sum_mul]
    refine sum_le_sum fun i _ => ?_
    rw [abs_mul, abs_of_nonneg (hw i)]
    exact mul_le_mul_of_nonneg_left (old i) (hw i)
  apply (mul_le_mul_iff_of_pos_left hv).mp
  rw [← show |v * next| = v * |next| by rw [abs_mul, abs_of_pos hv]]
  have h := (abs_sub_le (v * next) (∑ i, w i * error i) 0)
  rw [sub_zero, sub_zero] at h
  linarith only [h, carried, defect]

/-- Signed faces can change donor at any step. Each row may also receive
several inflows. The accumulated local tolerances bound the worst pool
at every prefix, including a prefix ending just before a flow reversal. -/
theorem prefix_bound (n : ℕ) (error : ℕ → P → ℝ) (w : ℕ → P → P → ℝ)
    (v : ℕ → P → ℝ) (δ : ℕ → ℝ) {E : ℝ}
    (hE : 0 ≤ E) (start : ∀ p, |error 0 p| ≤ E)
    (budget : ∀ t < n, 0 ≤ δ t)
    (positive : ∀ t < n, ∀ p, 0 < v t p)
    (weights : ∀ t < n, ∀ i p, 0 ≤ w t i p)
    (row : ∀ t < n, ∀ p, ∑ i, w t i p ≤ v t p)
    (defect : ∀ t < n, ∀ p, |v t p * error (t+1) p - ∑ i, w t i p * error t i| ≤
      v t p * δ t) :
    ∀ k ≤ n, ∀ p, |error k p| ≤ E + ∑ t ∈ range k, δ t := by
  intro k
  induction k with
  | zero => exact fun _ p => by simpa using start p
  | succ k ih =>
    intro hk p
    have h : k < n := hk
    have pos := add_nonneg hE (sum_nonneg (s := range k)
      (fun i hi => budget i (lt_trans (mem_range.mp hi) h)))
    have step := row_bound (fun i => w k i p) (error k) (r := 1) (positive k h p)
      (fun i => weights k h i p) (by simpa using row k h p)
      pos (ih h.le) (defect k h p)
    simpa only [one_mul, sum_range_succ, add_assoc] using step

/-- With replenishment, a uniform allowance can be invariant over time.
For pure withdrawal r = 1, the premise requires zero local error. -/
theorem refresh_bound (w error : P → ℝ) {v r E δ next : ℝ} (hv : 0 < v)
    (hw : ∀ i, 0 ≤ w i) (row : ∑ i, w i ≤ r * v)
    (hE : 0 ≤ E) (old : ∀ i, |error i| ≤ E)
    (defect : |v * next - ∑ i, w i * error i| ≤ v * δ)
    (allow : δ ≤ (1-r)*E) : |next| ≤ E := by
  exact (row_bound w error hv hw row hE old defect).trans (by linarith)

/-- Every internal transfer cancels at each stage. External ports and
signed settlement errors are separate. A final zero residual need not
imply zero residual at an earlier prefix. -/
theorem ledger [DecidableEq P] {F : Type*} [Fintype F] (n : ℕ)
    (a b : ℕ → F → P) (moved : ℕ → F → ℝ) (stock port residual : ℕ → P → ℝ)
    (settle : ∀ t < n, ∀ p, stock (t+1) p = stock t p + (port t p + residual t p) +
      Accounting.nodeChange (a t) (b t) (moved t) p) :
    (∑ p, stock n p) - (∑ p, stock 0 p) =
      (∑ t ∈ range n, ∑ p, port t p) + ∑ t ∈ range n, ∑ p, residual t p := by
  rw [← sum_range_sub (fun t => ∑ p, stock t p), ← sum_add_distrib]
  refine sum_congr rfl fun t ht => ?_
  simp only [settle t (mem_range.mp ht)]
  rw [TubeTransport.local_total, sum_add_distrib (f := port t)]
  ring

/-- Measure the packet in units of the smaller stock spacing. A donor
below one amol moves in single ticks. A receiver above one moves in
pairs. If the packet lies just above an odd tick, rounding each change
to its own nearest grid adds one tick to the total. -/
theorem unequal_grids (k sent received : ℤ) (packet : ℝ)
    (lower : 2*(k:ℝ) + 1 < packet) (upper : packet < 2*(k:ℝ) + 3/2)
    (donor : |(sent:ℝ) - packet| ≤ 1/2)
    (receiver : |2*(received:ℝ) - packet| ≤ 1) :
    sent = 2*k+1 ∧ received = k+1 ∧ 2*received-sent = 1 := by
  rw [abs_le] at donor receiver
  have a : (2*k : ℤ) < sent := by
    exact_mod_cast (by linarith : 2*(k:ℝ) < sent)
  have b : sent < 2*k+2 := by
    exact_mod_cast (by linarith : (sent:ℝ) < 2*k+2)
  have c : k < received := by
    exact_mod_cast (by linarith : (k:ℝ) < received)
  have d : received < k+2 := by
    exact_mod_cast (by linarith : (received:ℝ) < k+2)
  omega

/-- A net settlement error of one tick on each of n steps gives exactly
n ticks of stock drift, irrespective of the gross debit fraction. -/
theorem constant_drift (total : ℕ → ℝ) (n : ℕ) {tick : ℝ}
    (step : ∀ t < n, total (t+1) - total t = tick) :
    total n - total 0 = n * tick := by
  rw [← sum_range_sub total]
  calc
    _ = ∑ _t ∈ range n, tick := sum_congr rfl (fun t ht => step t (mem_range.mp ht))
    _ = _ := by simp

/-! ### Exact settlement of the rounded packets in the two-chamber check

The nearest binary64 value to 1/3 has spacing 2⁻⁵⁴ on both sides.
For a signed dyadic power-of-two liquid change d, the measured core
and rim packets at that reading are d/4 and d * binaryThird/4. The
following calculation assumes that packet law and exact liquid changes.
It does not assume that the sum of the packets is d/3.
-/

noncomputable def binaryThird : ℝ := 6004799503160661 / 18014398509481984

noncomputable def carriedAmount (x : ℝ) : ℝ := 1 + x * ((1 + binaryThird) / 4)

/-- After a net gain of x pL from an initial 3 pL and 1 amol, the
unrounded concentration remains strictly inside the same rounding cell
as long as more than one pL remains. No tie-breaking rule is needed. -/
theorem packet_interval {x : ℝ} (h : -2 < x) :
    |carriedAmount x / (3 + x) - binaryThird| < 1 / 2^55 := by
  have pos : 0 < 3 + x := by linarith
  rw [abs_lt, lt_sub_iff_add_lt, lt_div_iff₀ pos, sub_lt_iff_lt_add, div_lt_iff₀ pos]
  unfold carriedAmount binaryThird
  constructor <;> linarith

/-- The update is required only when *both* old readings are the same.
The induction closes that feedback loop, even if the donor changes at
every step. The signed cumulative transfer x is positive to the right. -/
theorem exact_history (readout : ℝ → ℝ) (n : ℕ) (x left right : ℕ → ℝ)
    (nearest : ∀ y, |y - binaryThird| < 1 / 2^55 → readout y = binaryThird)
    (range_ok : ∀ k ≤ n, |x k| < 2)
    (start : x 0 = 0) (l : left 0 = 1) (r : right 0 = 1)
    (settle : ∀ k < n, readout (left k / (3 - x k)) = binaryThird →
      readout (right k / (3 + x k)) = binaryThird →
      let d := x (k+1) - x k
      left (k+1) = left k - (d/4 + d*binaryThird/4) ∧
      right (k+1) = right k + (d/4 + d*binaryThird/4)) :
    ∀ k ≤ n, left k = carriedAmount (-x k) ∧ right k = carriedAmount (x k) ∧
      left k + right k = 2 ∧ readout (left k / (3 - x k)) = binaryThird ∧
      readout (right k / (3 + x k)) = binaryThird := by
  have reads : ∀ k ≤ n, left k = carriedAmount (-x k) → right k = carriedAmount (x k) →
      readout (left k / (3 - x k)) = binaryThird ∧
      readout (right k / (3 + x k)) = binaryThird := by
    intro k hk hl hr
    have b := abs_lt.mp (range_ok k hk)
    rw [hl, hr, sub_eq_add_neg]
    exact ⟨nearest _ (packet_interval (by linarith)), nearest _ (packet_interval b.1)⟩
  have amounts : ∀ k ≤ n, left k = carriedAmount (-x k) ∧ right k = carriedAmount (x k) := by
    intro k
    induction k with
    | zero => intro _; simp [l, r, start, carriedAmount]
    | succ k ih =>
      intro hk
      have h : k < n := hk
      obtain ⟨hl, hr⟩ := ih h.le
      obtain ⟨cl, cr⟩ := reads k h.le hl hr
      obtain ⟨sl, sr⟩ := settle k h cl cr
      rw [sl, sr, hl, hr]
      unfold carriedAmount
      constructor <;> ring
  intro k hk
  obtain ⟨hl, hr⟩ := amounts k hk
  refine ⟨hl, hr, ?_, reads k hk hl hr⟩
  rw [hl, hr]
  unfold carriedAmount
  ring

end CellsProofs.Tissue.TubeHistory
