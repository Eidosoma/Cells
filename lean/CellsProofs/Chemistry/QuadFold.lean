import CellsProofs.Chemistry.GardCache
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-! # Accounting for the four-word compensated fold

This is a real-arithmetic model of the error-free TwoSum interface, with
an arbitrary high-word rounding function r. Each low word must carry the
exact residual. This excludes overflow and a lost subnormal. The bound
on dropped words presumes exact or outward accumulation of their magnitudes.
Multiplication and the final two-word conversion need separate budgets.
-/

namespace CellsProofs.Chemistry.QuadFold
noncomputable section

/-- On insertion, emit the rounded sum and pass the residual to the next
word. On the upward sweep, emit the residual and carry the rounded sum. -/
def sweep (r : ℝ → ℝ) (up : Bool) : List ℝ → ℝ → List ℝ
  | [], x => [x]
  | a :: al, x =>
    let s := r (a+x)
    let e := a+x-s
    if up then e :: sweep r up al s else s :: sweep r up al e

theorem sweep_sum (r : ℝ → ℝ) (up : Bool) (l : List ℝ) (x : ℝ) :
    (sweep r up l x).sum = l.sum + x := by
  induction l generalizing x with
  | nil => simp [sweep]
  | cons a al ih =>
    cases up <;> simp [sweep, ih] <;> ring

theorem sweep_length (r : ℝ → ℝ) (up : Bool) (l : List ℝ) (x : ℝ) :
    (sweep r up l x).length = l.length + 1 := by
  induction l generalizing x with
  | nil => rfl
  | cons a al ih => cases up <;> simp [sweep, ih]

/-- Compaction retains a high word only when its residual is nonzero.
Trailing padding is immaterial to the sum. -/
def compact (r : ℝ → ℝ) : List ℝ → ℝ → List ℝ
  | [], x => [x]
  | a :: al, x =>
    let s := r (x+a)
    let e := x+a-s
    if e = 0 then compact r al s else s :: compact r al e

theorem compact_spec (r : ℝ → ℝ) (l : List ℝ) (x : ℝ) :
    (compact r l x).sum = l.sum + x ∧ (compact r l x).length ≤ l.length + 1 := by
  induction l generalizing x with
  | nil => simp [compact]
  | cons a al ih =>
    simp only [compact, List.sum_cons, List.length_cons]
    split
    · have h := ih (r (x+a))
      exact ⟨by linarith [h.1], by omega⟩
    · have h := ih (x+a-r (x+a))
      rw [List.sum_cons, List.length_cons]
      exact ⟨by linarith [h.1], by omega⟩

def pass (f : List ℝ → ℝ → List ℝ) : List ℝ → List ℝ
  | [] => []
  | x :: xs => f xs x

private theorem pass_spec (f : List ℝ → ℝ → List ℝ) (l : List ℝ)
    (h : ∀ xs x, (f xs x).sum = xs.sum + x ∧ (f xs x).length ≤ xs.length + 1) :
    (pass f l).sum = l.sum ∧ (pass f l).length ≤ l.length := by
  cases l with
  | nil => exact ⟨rfl, le_rfl⟩
  | cons x xs => simpa only [pass, List.sum_cons, List.length_cons, add_comm x] using h xs x

/-- The cascade, reverse accumulation and forward compaction precede truncation. -/
def words (r : ℝ → ℝ) (l : List ℝ) (x : ℝ) : List ℝ :=
  pass (compact r) (pass (sweep r true) (sweep r false l x).reverse).reverse

theorem renorm (r : ℝ → ℝ) {l : List ℝ} (hl : l.length ≤ 4) (x : ℝ) :
    (words r l x).sum = l.sum + x ∧ ((words r l x).drop 4).length ≤ 1 := by
  have up := pass_spec (sweep r true) (sweep r false l x).reverse
    (fun xs a => ⟨sweep_sum r true xs a, (sweep_length r true xs a).le⟩)
  have down := pass_spec (compact r)
    (pass (sweep r true) (sweep r false l x).reverse).reverse (compact_spec r)
  simp only [List.sum_reverse, List.length_reverse, sweep_sum, sweep_length] at up down
  unfold words
  rw [List.length_drop]
  exact ⟨down.1.trans up.1, by omega⟩

def step (r : ℝ → ℝ) (a : List ℝ × ℝ) (x : ℝ) : List ℝ × ℝ :=
  let w := words r a.1 x
  (w.take 4, a.2 + |(w.drop 4).sum|)

/-- Summing magnitudes covers even repeated losses with opposite signs.
The unsigned budget is for the four retained words, before conversion. -/
theorem fold_bound (r : ℝ → ℝ) (xs : List ℝ) (a : List ℝ × ℝ) (ha : a.1.length ≤ 4) :
    let b := xs.foldl (step r) a
    |a.1.sum + xs.sum - b.1.sum| ≤ b.2 - a.2 := by
  induction xs generalizing a with
  | nil => simp
  | cons x xs ih =>
    have hl : (step r a x).1.length ≤ 4 := by simp [step]
    have hstep : a.1.sum + x = (step r a x).1.sum + ((words r a.1 x).drop 4).sum := by
      rw [← (renorm r ha x).1]
      simp only [step, ← List.sum_append, List.take_append_drop]
    have hrest := ih (step r a x) hl
    dsimp only at hrest ⊢
    rw [List.foldl_cons, List.sum_cons, ← add_assoc, hstep]
    rw [show ∀ a b c d : ℝ, a+b+c-d = (a+c-d)+b from by intros; ring]
    apply (abs_add_le _ _).trans
    apply (add_le_add_right hrest _).trans
    simp only [step]
    linarith

/-- The collapse tail has two ordinary additions. Their errors remain
even if the last TwoSum returning hi and lo is error-free. -/
theorem pair_bound {total w x y z t u hi lo budget : ℝ}
    (h : |total - (w+x+y+z)| ≤ budget) (pair : hi + lo = w + u) :
    |total - (hi + lo)| ≤ budget + |y+z-t| + |x+t-u| := by
  rw [pair, show total - (w + u) =
    (total - (w+x+y+z) + (y+z-t)) + (x+t-u) by ring]
  exact (abs_add_le _ _).trans
    (add_le_add_right ((abs_add_le _ _).trans (add_le_add_right h _)) _)

theorem propagate {a b e : ℝ} (h : |a-b| ≤ e) (m c : ℝ) :
    |(m*a+c) - (m*b+c)| ≤ |m| * e := by
  rw [add_sub_add_right_eq_sub, ← mul_sub, abs_mul]
  exact mul_le_mul_of_nonneg_left h (abs_nonneg m)

/-- If both propagated bounds round outwards, a cutoff check covers the
scaled loss plus a separate allowance for the final logit arithmetic. -/
theorem budget_sound {a b e s g c u v z r t : ℝ}
    (loss : |a-b| ≤ e) (hs : 0 < s)
    (divide : e / s ≤ u) (gain : |g| * u ≤ v)
    (other : |(g*(b/s)+c)-z| ≤ r) (accept : v+r ≤ t) :
    |(g*(a/s)+c)-z| ≤ t := by
  have scaled : |a/s-b/s| ≤ u := by
    rw [← sub_div, abs_div, abs_of_pos hs]
    exact (div_le_div_of_nonneg_right loss hs.le).trans divide
  exact (abs_sub_le _ (g*(b/s)+c) _).trans
    ((add_le_add ((propagate scaled g c).trans gain) other).trans accept)

/-- On a uniform grid around a representable cutoff t, the nearest
word can conceal a strict overshoot. No choice of tie rule helps. -/
theorem nearest_hides_excess {t y δ a : ℝ} (hδ : 0 < δ)
    (over : t < y) (small : y < t + δ/2)
    (grid : ∃ k : ℤ, a = t + (k : ℝ)*δ) (near : |a-y| ≤ |t-y|) :
    a = t := by
  obtain ⟨k, rfl⟩ := grid
  rw [abs_of_neg (sub_neg.mpr over), abs_le] at near
  have lo : (0 : ℝ) ≤ k := by
    by_contra! h
    linarith [mul_neg_of_neg_of_pos h hδ, near.1]
  have hi : (k : ℝ) < 1 := by
    by_contra! h
    linarith [mul_le_mul_of_nonneg_right h hδ.le, near.2]
  have h0 : (0 : ℤ) ≤ k := by exact_mod_cast lo
  have h1 : k < 1 := by exact_mod_cast hi
  simp [show k = 0 by omega]

/-- The binary64 cutoff, its rounded ninth and its rounded sevenfold
multiple are given as exact significands and powers of two. Both
propagated losses lie strictly below the next midpoint (spacing 2⁻⁹⁶). -/
theorem budget_witnesses :
    let t : ℝ := 7922816251426434 / 2^96
    let d₉ : ℝ := 7042503334601275 / 2^99
    let d₇ : ℝ := 6932464219998130 / 2^93
    let δ : ℝ := 1 / 2^96
    9*d₉-t = 3/2^99 ∧ d₇/7-t = 1/(7*2^95) ∧
    (t < 9*d₉ ∧ 9*d₉ < t+δ/2) ∧ (t < d₇/7 ∧ d₇/7 < t+δ/2) := by
  norm_num

/-- Let xs be the exact sensor products and p their rounding rule. The
fold's discarded words do not cover errors made before the first insertion. -/
theorem product_bound (r p : ℝ → ℝ) (xs : List ℝ) :
    let b := (xs.map p).foldl (step r) ([], 0)
    |xs.sum - b.1.sum| ≤ (xs.map (fun x => |x - p x|)).sum + b.2 := by
  have lost := fold_bound r (xs.map p) ([], 0) (by simp)
  simp only [List.sum_nil, zero_add, sub_zero] at lost
  have h : xs.sum - (xs.map p).sum = (xs.map (fun x => x - p x)).sum := by
    rw [sub_eq_iff_eq_add, ← List.sum_map_add]
    simp
  have input := Multiset.abs_sum_le_sum_abs
    (s := (xs.map (fun x => x - p x) : Multiset ℝ))
  apply (abs_sub_le _ (xs.map p).sum _).trans
  refine add_le_add ?_ lost
  rw [h]
  simpa [Function.comp_def] using input

open CellsProofs.Chemistry.GardCache in
/-- Measure the sensor products in ticks of 2⁻⁵⁴. The nearest word to
(1+2⁻²⁷)² cancels the second contribution, although the exact dot product
is one tick. Dividing by one tick converts this into a whole unit of logit. -/
theorem product_gap (op : Arithmetic) :
    let a : ℤ := 2^27 + 1
    let b : ℤ := 2^54 + 2^28
    a*a - b = 1 ∧ op.round (a*a) - b = 0 := by
  intro a b
  have he : a*a - b = 1 := by norm_num [a, b]
  have hb : Word b := ⟨2^26 + 1, 28, by norm_num, by norm_num [b]⟩
  have h := op.nearest (a*a) b hb
  rw [he, abs_one, abs_le] at h
  obtain ⟨m, e, hm, hr⟩ := op.represented (a*a)
  rw [abs_le] at hm
  refine ⟨he, ?_⟩
  unfold b at *
  rcases e with _|_|e
  · rw [pow_zero, mul_one] at hr
    omega
  · rw [pow_one] at hr
    omega
  · rw [pow_succ (2 : ℤ) (e+1), pow_succ (2 : ℤ) e, ← mul_assoc, ← mul_assoc] at hr
    omega

open CellsProofs.Chemistry.GardCache in
/-- After lossless storage of (2^110, 2^55, 1, 0), collapsing the
tail rounds 2^55+1 to 2^55. Subtracting the two larger powers exposes
the lost unit. No tie rule is needed. -/
theorem lost_unit (op : Arithmetic) :
    op.round (2^55 + 1) = 2^55 ∧
    (2^110 + op.round (2^55 + 1)) - 2^110 - 2^55 = 0 ∧
    (2^110 + (2^55 + 1) : ℤ) - 2^110 - 2^55 = 1 := by
  have h := op.nearest (2^55+1) (2^55) ⟨1,55,by norm_num,by ring⟩
  obtain ⟨m, e, hm, he⟩ := op.represented (2^55+1)
  rw [show |(2:ℤ)^55 + 1 - 2^55| = 1 by norm_num, abs_le] at h
  rw [abs_le] at hm
  have hfix : op.round (2^55+1) = 2^55 := by
    rcases e with _|_|e
    · simp only [pow_zero, pow_one, mul_one] at he
      omega
    · simp only [pow_zero, pow_one, mul_one] at he
      omega
    · rw [pow_succ (2:ℤ) (e+1), pow_succ (2:ℤ) e, ← mul_assoc, ← mul_assoc] at he
      omega
  exact ⟨hfix, by rw [hfix]; ring, by ring⟩

/-- Before insertion the engine reconstructs an amount a from a reference n
and increment d, divides by volume v to get c, then forms a product p.
Keep all three residuals even if a subsequent sum is exact. -/
theorem sensor_input_bound {v : ℝ} (hv : 0 < v) (n d a c w p : ℝ) :
    |w * ((n+d)/v) - p| ≤ |w| * ((|n+d-a| + |a-v*c|)/v) + |w*c-p| := by
  have h : |(n+d)/v - c| ≤ (|n+d-a| + |a-v*c|)/v := by
    calc
      _ = |(n+d-v*c)/v| := by rw [sub_div, mul_div_cancel_left₀ _ hv.ne']
      _ ≤ _ := by
        rw [abs_div, abs_of_pos hv]
        exact div_le_div_of_nonneg_right (abs_sub_le _ _ _) hv.le
  apply (abs_sub_le _ (w*c) _).trans
  rw [← mul_sub, abs_mul]
  exact add_le_add (mul_le_mul_of_nonneg_left h (abs_nonneg w)) le_rfl

/-- A 1 fmol sensor in 3 pL rounds down on the binary64 grid near 1/3.
Subtract the representable q via a second sensor at 1 mM. With scale
one grid spacing, the exact and pre-rounded scores differ by 1/3. -/
theorem third_gap {a : ℝ} :
    let δ : ℝ := 1 / 2^54
    let q := 6004799503160661 * δ
    (∃ k : ℤ, a = q + (k : ℝ)*δ) → |a - 1/3| ≤ |q - 1/3| →
    a = q ∧ (1/3 - q)/δ = 1/3 ∧ (a - q)/δ = 0 := by
  intro δ q grid near
  have h := nearest_hides_excess (t := q) (δ := δ) (y := 1/3)
    (by norm_num [δ]) (by norm_num [q, δ]) (by norm_num [q, δ]) grid near
  exact ⟨h, by norm_num [q, δ], by rw [h, sub_self, zero_div]⟩

/-- At the smallest positive normal t, the lower spacing is t / 2^52.
Rounding the midpoint up to t erases a unit of scaled signal. The same
midpoint occurs in (2 − 2⁻⁵²) × (t/2) and ((2 − 2⁻⁵²) × t) / 2. -/
theorem normal_midpoint {t : ℝ} (ht : 0 < t) :
    let δ := t / 2^52
    let y := (2 - 1 / 2^52) * (t/2)
    y - (t - δ) = δ/2 ∧ t - y = δ/2 ∧ 2^53 * ((y - t)/t) = -1 := by
  dsimp only
  refine ⟨by ring, by ring, ?_⟩
  rw [← mul_div_assoc, div_eq_iff ht.ne']
  ring

/-- A constant source adds 1/8 fmol to a stored reference near 1/32 fmol.
At the new total the grid spacing is four times the sensor scale δ. For
|z| ≤ 1 every nearest word gives zero after subtraction, even though
both amount words and their exact scaled difference remain available. -/
theorem stored_increment_gap {a z : ℝ} (hz : |z| ≤ 1) :
    let δ : ℝ := 1 / 2^57
    let n := 1/32 + z*δ
    let q : ℝ := 5/32
    (∃ k : ℤ, a = q + (k : ℝ)*(4*δ)) →
    |a-(n+1/8)| ≤ |q-(n+1/8)| →
    a = q ∧ (n+1/8-q)/δ = z ∧ (a-q)/δ = 0 := by
  intro δ n q grid nearest
  have pos : 0 < δ := by norm_num [δ]
  have diff : n+1/8-q = z*δ := by unfold n q; ring
  have small : |n+1/8-q| ≤ δ := by
    rw [diff, abs_mul, abs_of_pos pos]
    exact mul_le_of_le_one_left pos.le hz
  rw [abs_sub_comm q] at nearest
  have close := (abs_sub_le a (n+1/8) q).trans (add_le_add (nearest.trans small) small)
  have h : a = q := by
    obtain ⟨k, hk⟩ := grid
    rw [hk, add_sub_cancel_left, abs_mul, abs_of_pos (show 0 < 4*δ by positivity)] at close
    have hi : |(k : ℝ)| < 1 := (mul_lt_mul_iff_of_pos_right
      (show 0 < 4*δ by positivity)).mp (by linarith)
    have : |k| < 1 := by exact_mod_cast hi
    obtain ⟨_, _⟩ := abs_lt.mp this
    rw [show k = 0 by omega] at hk
    simpa using hk
  exact ⟨h, by rw [diff, mul_div_cancel_right₀ _ pos.ne'], by rw [h, sub_self, zero_div]⟩

end
end CellsProofs.Chemistry.QuadFold
