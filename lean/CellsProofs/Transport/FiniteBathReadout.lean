import Mathlib.Data.Real.Basic
import Mathlib.Data.Finset.Max
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! # What two concentration records can say about recovery

The reported quantities are donor concentration loss d and receiving
concentration gain a from fixed starting values, both in mM. Each true
change may differ independently from its reading by at most ε mM.
The donor occupies fraction w of the total liquid volume. The test asks
only whether a single pair of fixed volumes can account for all solute.
It imposes no flux law, time course or statistical error distribution.
-/

namespace CellsProofs.Transport.FiniteBathReadout

/-- Exact balance in the two liquids requires a volume-weighted equality. -/
theorem volume_weight {u v : ℝ} (hu : 0 < u) (hv : 0 < v) (d a : ℝ) :
    u*d = v*a ↔ (d+a) * (u/(u+v)) - a = 0 := by
  have pos : 0 < u+v := add_pos hu hv
  rw [sub_eq_zero, ← mul_div_assoc, div_eq_iff pos.ne']
  constructor <;> intro h <;> linarith

/-- A pair of possible nonnegative changes within the observation allowance. -/
def Fits (w d a ε : ℝ) : Prop :=
  ∃ x y : ℝ, 0 ≤ x ∧ 0 ≤ y ∧ |x-d| ≤ ε ∧ |y-a| ≤ ε ∧ w*x = (1-w)*y

/-- The least uniform adjustment at a known volume fraction is the absolute
amount discrepancy divided by the total volume. The witness adjusts the two
readings by opposite amounts. -/
theorem fits_iff {w d a ε : ℝ} (hw : 0 < w) (hv : w < 1) (hd : 0 ≤ d) (ha : 0 ≤ a) :
    Fits w d a ε ↔ |(d+a)*w-a| ≤ ε := by
  constructor
  · rintro ⟨x, y, _, _, hx, hy, equal⟩
    rw [abs_le] at hx hy ⊢
    have pos := sub_pos.mpr hv
    constructor
    · linarith [mul_le_mul_of_nonneg_left hx.2 hw.le, mul_le_mul_of_nonneg_left hy.1 pos.le]
    · linarith [mul_le_mul_of_nonneg_left hx.1 hw.le, mul_le_mul_of_nonneg_left hy.2 pos.le]
  · intro h
    refine ⟨(1-w)*(d+a), w*(d+a), mul_nonneg (by linarith) (by linarith),
      mul_nonneg hw.le (by linarith), ?_, ?_, by ring⟩
    · rwa [show (1-w)*(d+a)-d = -((d+a)*w-a) by ring, abs_neg]
    · rwa [mul_comm w]

/-- Known volumes allow a direct check in amount units. The same numerical
concentrations in mM give pmol with nL and nmol with µL. -/
theorem known_volumes {u v d a ε : ℝ} (hu : 0 < u) (hv : 0 < v) (hd : 0 ≤ d) (ha : 0 ≤ a) :
    Fits (u/(u+v)) d a ε ↔ |u*d-v*a| ≤ ε*(u+v) := by
  have pos := add_pos hu hv
  have hw := div_pos hu pos
  have hw' : u/(u+v) < 1 := (div_lt_one pos).mpr (by linarith)
  rw [fits_iff hw hw' hd ha, ← div_le_iff₀ pos]
  have eq : (d+a)*(u/(u+v))-a = (u*d-v*a)/(u+v) := by
    rw [← mul_div_assoc, div_sub' pos.ne']
    congr 1
    ring
  rw [eq, abs_div, abs_of_pos pos]

private theorem interval {w d a ε : ℝ} (h : 0 < d+a) :
    |(d+a)*w-a| ≤ ε ↔ (a-ε)/(d+a) ≤ w ∧ w ≤ (a+ε)/(d+a) := by
  rw [abs_le, div_le_iff₀ h, le_div_iff₀ h]
  constructor <;> intro p <;> constructor <;> linarith

/-- Every two observations place a lower bound on the reading allowance,
independent of which positive volume ratio was used. -/
theorem pair_bound {w d a e b ε : ℝ} (hw : 0 < w) (hv : w < 1)
    (hd : 0 ≤ d) (ha : 0 ≤ a) (he : 0 ≤ e) (hb : 0 ≤ b)
    (p : Fits w d a ε) (q : Fits w e b ε) :
    |d*b-e*a| ≤ ε*((d+a)+(e+b)) := by
  have h := abs_le.mp ((fits_iff hw hv hd ha).mp p)
  have g := abs_le.mp ((fits_iff hw hv he hb).mp q)
  rw [abs_le]
  constructor
  · linarith only [mul_le_mul_of_nonneg_left h.1 (add_nonneg he hb),
      mul_le_mul_of_nonneg_left g.2 (add_nonneg hd ha)]
  · linarith only [mul_le_mul_of_nonneg_left h.2 (add_nonneg he hb),
      mul_le_mul_of_nonneg_left g.1 (add_nonneg hd ha)]

/-- The pairwise bounds are also sufficient for an arbitrary nonempty finite
record with positive changes. One donor fraction works at every time.
Only the concentration changes are enclosed. Clock alignment, constant
volumes, mixing and calibration must be justified separately. -/
theorem common_fraction_iff {ι : Type*} (s : Finset ι) (hs : s.Nonempty)
    (d a : ι → ℝ) (hd : ∀ i ∈ s, 0 < d i) (ha : ∀ i ∈ s, 0 < a i) (ε : ℝ) :
    (∃ w, 0 < w ∧ w < 1 ∧ ∀ i ∈ s, Fits w (d i) (a i) ε) ↔
      ∀ i ∈ s, ∀ j ∈ s, |d i*a j-d j*a i| ≤ ε*((d i+a i)+(d j+a j)) := by
  constructor
  · rintro ⟨w, hw, hv, f⟩ i hi j hj
    exact pair_bound hw hv (hd i hi).le (ha i hi).le (hd j hj).le (ha j hj).le (f i hi) (f j hj)
  · intro h
    let t := fun i => d i + a i
    have pos (i) (hi : i ∈ s) : 0 < t i := add_pos (hd i hi) (ha i hi)
    obtain ⟨i, hi, lo⟩ := s.exists_max_image (fun k => (a k-ε)/t k) hs
    obtain ⟨j, hj, up⟩ := s.exists_min_image (fun k => (a k+ε)/t k) hs
    have denom := add_pos (pos i hi) (pos j hj)
    let w := (a i+a j)/(t i+t j)
    have hw : 0 < w := div_pos (add_pos (ha i hi) (ha j hj)) denom
    have hv : w < 1 := by
      apply (div_lt_iff₀ denom).mpr
      dsimp only [t]
      linarith [hd i hi, hd j hj]
    refine ⟨w, hw, hv, ?_⟩
    intro k hk
    apply (fits_iff hw hv (hd k hk).le (ha k hk).le).mpr
    apply (interval (pos k hk)).mpr
    have order := (abs_le.mp (h i hi j hj)).1
    constructor
    · apply (lo k hk).trans
      apply (div_le_div_iff₀ (pos i hi) denom).mpr
      dsimp only [t]
      linarith
    · apply LE.le.trans _ (up k hk)
      apply (div_le_div_iff₀ denom (pos j hj)).mpr
      dsimp only [t]
      linarith

end CellsProofs.Transport.FiniteBathReadout
