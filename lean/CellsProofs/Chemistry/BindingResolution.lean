import CellsProofs.Chemistry.BindingCurvature
import CellsProofs.Chemistry.GardCache
import Mathlib.Data.Complex.ExponentialBounds

/-! # Resolution of the common binding response

In mM, the two exclusive release weights are 1/x and 1/y relative to
the base. Test the sum of the four response entries in exact arithmetic.
The signed word model admits every finite binary64 number. Ignoring
exponent limits only enlarges the set of candidate entries. -/

namespace CellsProofs.Chemistry.BindingResolution

open Real BindingCurvature
noncomputable section

/-- Multiplying the three weights by xy gives xy, y, x. -/
def exactMatrix (x y : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  exclusive x y (y / (x+y+x*y)) (x / (x+y+x*y))

/-- Evaluate the projected variance using the base probability directly. -/
theorem grouped {x y : ℝ} (hx : 0 < x) (hy : 0 < y) :
    common (exactMatrix x y) = x + y + (x+y)*x*y / (x+y+x*y)^2 := by
  rw [exactMatrix, two_releases]
  have : 0 < x+y+x*y := by positivity
  field_simp
  ring

theorem bounds {x y : ℝ} (hx : 0 < x) (hy : 0 < y) :
    x+y < common (exactMatrix x y) ∧ common (exactMatrix x y) ≤ 5*(x+y)/4 := by
  rw [grouped hx hy]
  refine ⟨lt_add_of_pos_right _ (by positivity), ?_⟩
  have h : 4*x*y ≤ (x+y+x*y)^2 := calc
    _ ≤ (x+y)^2 := by nlinarith [sq_nonneg (x-y)]
    _ ≤ _ := pow_le_pow_left₀ (by positivity) (le_add_of_nonneg_right (by positivity)) 2
  have u : (x+y)*x*y / (x+y+x*y)^2 ≤ (x+y)/4 := by
    rw [div_le_div_iff₀ (by positivity) (by norm_num)]
    linarith only [mul_le_mul_of_nonneg_left h (show 0 ≤ x+y by positivity)]
  linarith

private theorem small {u : ℝ} (hu : u ≤ -40) : exp u < 5/10^18 := by
  have eq : exp (-40) = exp (-1)^40 := by
    simpa using exp_nat_mul (-1) 40
  refine lt_of_le_of_lt (exp_monotone hu) ?_
  rw [eq]
  exact lt_of_le_of_lt (pow_le_pow_left₀ (exp_pos _).le exp_neg_one_lt_d9.le 40) (by norm_num)

/-- Both low-concentration tests have positive response below half a tick. -/
theorem sub_tick {u v : ℝ} (hu : u ≤ -40) (hv : v ≤ -40) :
    0 < common (exactMatrix (exp u) (exp v)) ∧
      common (exactMatrix (exp u) (exp v)) < 1/2^56 := by
  obtain ⟨lo, hi⟩ := bounds (exp_pos u) (exp_pos v)
  exact ⟨lt_trans (by positivity) lo, by linarith only [hi, small hu, small hv]⟩

/-- Allow each entry its own integer grid in units of 2^(-55-n) mM. -/
def single (a : ℝ) : Prop := ∃ (n : ℕ) (z : ℤ), GardCache.Word z ∧ a = z / 2^(55+n)

/-- In either sign, entries with magnitude above 1/8 mM lie on a
common grid even if they straddle 1/4 mM. -/
theorem grid {a : ℝ} (word : single a) (big : 1/8 < |a|) :
    ∃ i : ℤ, a = (i:ℝ) / 2^55 := by
  obtain ⟨n, _, ⟨m, e, hm, rfl⟩, rfl⟩ := word
  rcases le_or_gt n e with h | h
  · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le h
    refine ⟨m * 2^k, ?_⟩
    push_cast
    rw [pow_add, pow_add]
    field_simp
    ring
  · have bound : |m| * 2^e ≤ (2:ℤ)^52 * 2^n := calc
      _ ≤ (2:ℤ)^53 * 2^e := mul_le_mul_of_nonneg_right hm (by positivity)
      _ = (2:ℤ)^52 * 2^(e+1) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (by norm_num) h) (by positivity)
    have cast : |(m:ℝ)| * 2^e ≤ (2:ℝ)^52 * 2^n := by exact_mod_cast bound
    push_cast at big
    rw [abs_div, abs_mul, abs_of_pos (by positivity : (0:ℝ) < 2^e),
      abs_of_pos (by positivity : (0:ℝ) < 2^(55+n)), lt_div_iff₀ (by positivity), pow_add] at big
    linarith

theorem matrix_grid (H : Matrix (Fin 2) (Fin 2) ℝ)
    (words : ∀ i j, single (H i j) ∧ 1/8 < |H i j|) :
    ∃ k : ℤ, common H = (k:ℝ) / 2^55 := by
  have hg (i j) := grid (words i j).1 (words i j).2
  obtain ⟨a, ha⟩ := hg 0 0
  obtain ⟨b, hb⟩ := hg 0 1
  obtain ⟨c, hc⟩ := hg 1 0
  obtain ⟨d, hd⟩ := hg 1 1
  refine ⟨a+b+c+d, ?_⟩
  rw [common_entries, ha, hb, hc, hd]
  push_cast
  ring

/-- Even exact summation of the stored entries loses at least the full
signal. A positive sum overshoots by strictly more than the signal. -/
theorem resolution {u v : ℝ} (hu : u ≤ -40) (hv : v ≤ -40)
    (H : Matrix (Fin 2) (Fin 2) ℝ)
    (words : ∀ i j, single (H i j) ∧ 1/8 < |H i j|) :
    let q := common (exactMatrix (exp u) (exp v))
    q ≤ |common H - q| ∧ (0 < common H → 2*q < common H) := by
  dsimp only
  obtain ⟨lo, hi⟩ := sub_tick hu hv
  obtain ⟨k, hk⟩ := matrix_grid H words
  rw [hk]
  rcases le_or_gt k 0 with h | h
  · have nonpos : (k:ℝ) / 2^55 ≤ 0 := div_nonpos_of_nonpos_of_nonneg
      (by exact_mod_cast h) (by positivity)
    rw [abs_of_nonpos (by linarith)]
    exact ⟨by linarith, fun pos => ((not_lt.mpr nonpos) pos).elim⟩
  · have hk' : (1:ℝ) ≤ k := by exact_mod_cast (show 1 ≤ k by omega)
    rw [abs_of_pos (by linarith)]
    exact ⟨by linarith, fun _ => by linarith⟩

/-- Pick an individually nearest entry, with either convention for ties. -/
def nearest (a b : ℝ) : Prop :=
  single b ∧ ∀ c, single c → |a-b| ≤ |a-c|

/-- Within half a tick of a representable grid point, the closest word is unique.
The lower bound on the magnitude keeps all competitors on the same grid. -/
theorem unique_entry {k : ℤ} {a : ℝ} (hk : |k| ≤ 2^53)
    (large : 3/16 ≤ |(k:ℝ) / 2^55|)
    (close : |a - (k:ℝ)/2^55| < 1/2^56) (b : ℝ) :
    nearest a b ↔ b = (k:ℝ)/2^55 := by
  have alt : single ((k:ℝ)/2^55) := ⟨0, k, ⟨k, 0, hk, by simp⟩, by simp⟩
  have tight (c : ℝ) (ok : single c) (le : |a-c| ≤ |a - (k:ℝ)/2^55|) :
      c = (k:ℝ)/2^55 := by
    have dist : |c - (k:ℝ)/2^55| < 1/2^55 := by
      have h := abs_sub_le c a ((k:ℝ)/2^55)
      rw [abs_sub_comm c a] at h
      linarith only [h, close, le]
    have big : 1/8 < |c| := by
      have h := abs_sub_le ((k:ℝ)/2^55) c 0
      rw [sub_zero, sub_zero, abs_sub_comm _ c] at h
      linarith only [large, h, dist]
    obtain ⟨j, hj⟩ := grid ok big
    rw [hj, abs_lt] at dist
    have h : |(j:ℝ) - k| < 1 := by rw [abs_lt]; constructor <;> linarith only [dist.1,dist.2]
    have ij : |j-k| < 1 := by exact_mod_cast h
    rw [abs_lt] at ij
    rwa [show k = j by omega]
  refine ⟨fun pick => tight b pick.1 (pick.2 _ alt), ?_⟩
  rintro rfl
  refine ⟨alt, fun c ok => ?_⟩
  rcases le_total |a - (k:ℝ)/2^55| |a-c| with h | h
  · exact h
  · rw [tight c ok h]

def pattern (k : ℤ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![(k:ℝ)/2^55, -(k:ℝ)/2^55; -(k:ℝ)/2^55, (k:ℝ)/2^55]

theorem pattern_zero (k : ℤ) : common (pattern k) = 0 := by
  rw [common_entries]
  simp [pattern]
  ring

/-- Separate integer bounds for the common and the diagonal terms.
Each diagonal exceeds the cross-entry magnitude by at most its free
concentration plus the base probability. -/
private theorem nearest_case {x y r l h : ℝ} {k : ℤ}
    (hx : 0 < x) (hy : 0 < y) (xsmall : x < 5/10^18) (ysmall : y < 5/10^18)
    (tie : x = r*y) (hl : 1 ≤ l) (lower : l ≤ r) (upper : r ≤ h)
    (hk : |k| ≤ 2^53) (large : 3/16 ≤ |(k:ℝ)/2^55|)
    (lo : (k:ℝ)/2^55 - 1/2^56 < l/(1+h+5/10^18)^2)
    (hi : h/(1+l)^2 + 10/10^18 < (k:ℝ)/2^55 + 1/2^56)
    (H : Matrix (Fin 2) (Fin 2) ℝ) :
    (∀ i j, nearest (exactMatrix x y i j) (H i j)) ↔ H = pattern k := by
  let d := 1+r+x
  let p := 1/d
  let q := r/d
  have hr : 1 ≤ r := hl.trans lower
  have hd : 1 ≤ d := by unfold d; linarith
  have dp : 0 < d := zero_lt_one.trans_le hd
  have ep : y / (x+y+x*y) = p := by
    unfold p d
    field_simp
    linarith only [tie]
  have eq : x / (x+y+x*y) = q := by
    unfold q d
    rw [tie]
    field_simp
    ring
  have lp : 0 ≤ p := by unfold p; positivity
  have lq : 0 ≤ q := div_nonneg (by linarith) dp.le
  have base : 1-p-q = x/d := by unfold p q; field_simp; unfold d; ring
  have lb : 0 ≤ 1-p-q := by rw [base]; positivity
  have ub : 1-p-q ≤ x := by rw [base]; exact div_le_self hx.le hd
  have prod : p*q = r/d^2 := by unfold p q; rw [div_mul_div_comm, one_mul, pow_two]
  have pl : (k:ℝ)/2^55 - 1/2^56 < p*q := by
    rw [prod]
    refine lt_of_lt_of_le lo (div_le_div₀ (by linarith) lower (by positivity) ?_)
    exact pow_le_pow_left₀ dp.le (by unfold d; linarith) 2
  have pu : p*q ≤ h/(1+l)^2 := by
    rw [prod]
    refine div_le_div₀ (by linarith) upper (pow_pos (by linarith) 2) ?_
    exact pow_le_pow_left₀ (by linarith) (by unfold d; linarith) 2
  have near_diag (z t : ℝ) (hz : 0 < z) (sz : z < 5/10^18)
      (ht : 0 ≤ t) (ut : t ≤ 1) : |z + p*q + t*(1-p-q) - (k:ℝ)/2^55| < 1/2^56 := by
    have a := mul_nonneg ht lb
    have b := mul_le_of_le_one_left lb ut
    rw [abs_lt]
    constructor <;> linarith
  have near_cross : |-p*q - ((-k:ℤ):ℝ)/2^55| < 1/2^56 := by
    rw [abs_lt, Int.cast_neg, neg_mul]
    constructor <;> linarith
  have cross := unique_entry (k := -k) (by simpa only [abs_neg] using hk)
    (by rw [Int.cast_neg, neg_div, abs_neg]; exact large) near_cross
  have diag0 := unique_entry hk large (near_diag x p hx xsmall lp (by linarith))
  have diag1 := unique_entry hk large (near_diag y q hy ysmall lq (by linarith))
  rw [show x + p*q + p*(1-p-q) = x+p-p*p by ring] at diag0
  rw [show y + p*q + q*(1-p-q) = y+q-q*q by ring] at diag1
  rw [Int.cast_neg] at cross
  have entries (i j : Fin 2) :
      nearest (exactMatrix x y i j) (H i j) ↔ H i j = pattern k i j := by
    unfold exactMatrix
    rw [ep, eq]
    fin_cases i <;> fin_cases j <;> simp only [exclusive, pattern]
    · exact diag0 _
    · exact cross _
    · simpa only [neg_mul, mul_comm] using cross (H 1 0)
    · exact diag1 _
  exact ⟨fun hp => Matrix.ext fun i j => (entries i j).mp (hp i j),
    fun hH i j => (entries i j).mpr (by rw [hH])⟩

/-- The correctly rounded entries at (−40,−40) are ±1/4 mM. -/
theorem equal_nearest (H : Matrix (Fin 2) (Fin 2) ℝ) :
    (∀ i j, nearest (exactMatrix (exp (-40)) (exp (-40)) i j) (H i j)) ↔
    H = pattern (2^53) := by
  refine nearest_case (r := 1) (l := 1) (h := 1) (k := 2^53)
    (exp_pos _) (exp_pos _) (small le_rfl) (small le_rfl) ?_ le_rfl le_rfl le_rfl
    ?_ ?_ ?_ ?_ H <;> norm_num [abs_of_pos]

/-- At (−40,−41) all magnitudes round to 7083691434263444 / 2^55 mM. -/
theorem unequal_nearest (H : Matrix (Fin 2) (Fin 2) ℝ) :
    (∀ i j, nearest (exactMatrix (exp (-40)) (exp (-41)) i j) (H i j)) ↔
    H = pattern 7083691434263444 := by
  obtain ⟨lo,hi⟩ := abs_le.mp exp_one_near_20
  refine nearest_case (r := exp 1) (k := 7083691434263444)
    (l := 363916618873/133877442384 - 1/10^20)
    (h := 363916618873/133877442384 + 1/10^20)
    (exp_pos _) (exp_pos _) (small le_rfl) (small (by norm_num))
    ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ H
  · rw [← exp_add]; norm_num
  · norm_num
  · linarith
  · linarith
  all_goals norm_num [abs_of_pos]

end
end CellsProofs.Chemistry.BindingResolution
