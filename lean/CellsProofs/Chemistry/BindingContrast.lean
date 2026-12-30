import CellsProofs.Chemistry.BindingResolution

/-! # A binding response lost before normalization

Two neighboring log inputs for the (7,9,11) release fixture round to
the same absolute form score. Their exact off-diagonal responses have
disjoint accuracy intervals. No subsequent function of those rounded
scores alone can recover both. The exponent limits of binary64 play
no role here. -/

namespace CellsProofs.Chemistry.BindingContrast

open Real BindingEnsemble BindingResponse BindingResolution
noncomputable section

/-- One binary64 spacing at magnitude 50. -/
def tick : ℝ := 1/2^47

/-- With x = −41 and y = −62 the four scores (base, X, Y, Z)
are 0, 287, 558, and −11z. Z alone changes between inputs. -/
def scores (z : ℝ) : Fin 4 → ℝ := ![0, 287, 558, -11*z]

/-- One mM of binder. Only form Y releases Y and only form Z
releases Z. Free ligand contributes only to diagonal entries. -/
def mixed (z : ℝ) : ℝ :=
  let y : Fin 4 → ℝ := ![0, 0, -9, 0]
  let t : Fin 4 → ℝ := ![0, 0, 0, -11]
  mean (scores z) (fun i => y i * t i) - mean (scores z) y * mean (scores z) t

theorem product (z : ℝ) :
    mixed z = -99 * fraction (scores z) 2 * fraction (scores z) 3 := by
  simp [mixed, mean, Fin.sum_univ_succ]
  ring

/-- Subtract Y's score *before* rounding. -/
theorem shifted (z : ℝ) :
    mixed z = -(99 * exp (-11*z-558) / (1 + exp (-558) + exp (-271) + exp (-11*z-558))^2) := by
  rw [product, ← fraction_shift _ 2 558, ← fraction_shift _ 3 558]
  have sum : (∑ i, exp (scores z i - 558)) =
      1 + exp (-558) + exp (-271) + exp (-11*z-558) := by
    norm_num [scores, Fin.sum_univ_succ]
    ring
  rw [fraction, fraction, sum, show scores z 2 = 558 from rfl,
    show scores z 3 = -11*z from rfl, sub_self, exp_zero, sq]
  rw [mul_assoc, div_mul_div_comm]
  ring

/-- Scale scores by 4096 to reuse the unbounded-exponent signed word grid. -/
def rounds (a b : ℝ) : Prop := nearest (a/4096) (b/4096)

private theorem close {a b : ℝ} (word : single (b/4096))
    (tight : |a/4096 - b/4096| ≤ |a/4096 - (550+1/2^43)/4096|)
    (small : |a - (550+1/2^43)| < 1/2^44) : b = 550+1/2^43 := by
  rw [← sub_div, ← sub_div, abs_div, abs_div] at tight
  have bound : |a - b| < 1/2^44 := by
    norm_num at tight
    linarith only [tight, small]
  rw [abs_lt] at bound small
  have large : 1/8 < |b/4096| :=
    lt_of_lt_of_le (by linarith only [bound.2, small.1]) (le_abs_self _)
  obtain ⟨k, hk⟩ := grid word large
  have left : (4837851162214400 : ℝ) < k := by linarith only [bound.2, small.1, hk]
  have right : (k : ℝ) < 4837851162214402 := by linarith only [bound.1, small.2, hk]
  have lo : 4837851162214400 < k := by exact_mod_cast left
  have hi : k < 4837851162214402 := by exact_mod_cast right
  rw [show k = 4837851162214401 by omega] at hk
  norm_num at hk
  linarith only [hk]

private theorem selected {a : ℝ} (small : |a - (550+1/2^43)| < 1/2^44) (b : ℝ) :
    rounds a b ↔ b = 550+1/2^43 := by
  have good : single ((550+1/2^43)/4096) := by
    refine ⟨0, 4837851162214401, ⟨4837851162214401, 0, by norm_num, by norm_num⟩, ?_⟩
    norm_num
  refine ⟨fun h => close h.1 (h.2 _ good) small, ?_⟩
  rintro rfl
  refine ⟨good, fun c hc => ?_⟩
  by_contra! lt
  have eq := close (a := a) (b := 4096*c) (by simpa using hc)
    (by simpa using lt.le) small
  rw [← eq] at lt
  simp at lt

/-- Both inputs round strictly inside the same cell. Ties are irrelevant. -/
theorem collision (a b : ℝ) :
    rounds (-11 * (-50 - tick)) a ∧ rounds (-11 * (-50 - 2*tick)) b ↔
    a = 550+1/2^43 ∧ b = 550+1/2^43 := by
  exact and_congr (selected (by rw [abs_lt]; norm_num [tick]) a)
    (selected (by rw [abs_lt]; norm_num [tick]) b)

private theorem bounds : 1 + 11*tick ≤ exp (11*tick) ∧ exp (11*tick) ≤ 1 + 22*tick := by
  constructor
  · rw [add_comm]; exact add_one_le_exp _
  have h := add_one_le_exp (-(11*tick))
  rw [exp_neg, ← one_div, le_div_iff₀ (exp_pos _)] at h
  unfold tick at h ⊢
  linarith only [h]

private theorem light : exp (-8 + 11*tick) ≤ 1/32 := by
  have eq : exp (-7) = exp (-1)^7 := by simpa using exp_nat_mul (-1) 7
  apply (exp_monotone (show -8 + 11*tick ≤ -7 by norm_num [tick])).trans
  rw [eq]
  exact (pow_le_pow_left₀ (exp_pos _).le exp_neg_one_lt_d9.le 7).trans (by norm_num)

/-- The pZ numerator grows faster than the squared partition sum.
This bound allows arbitrary unchanged positive weights in addition to Y. -/
private theorem separate {s p : ℝ} (hs : 1 ≤ s) (hp : 0 < p) (small : p ≤ 1/32) :
    (1 + 33/2^50) * (99*p / (s+p)^2) <
      (1 - 33/2^50) * (99*(p*exp (11*tick)) / (s+p*exp (11*tick))^2) := by
  let r := exp (11*tick)
  have hr : 0 < r := exp_pos _
  have ps : 0 < s := zero_lt_one.trans_le hs
  have t : 0 < tick := by norm_num [tick]
  have den : s + p*r ≤ (1+tick)*(s+p) := by
    have add := mul_le_mul_of_nonneg_right bounds.2 hp.le
    change r * p ≤ _ at add
    linarith only [add, mul_le_mul_of_nonneg_right small t.le,
      mul_le_mul_of_nonneg_right hs t.le, mul_nonneg hp.le t.le, t]
  have gap : (1 + 33/2^50) * (1+tick)^2 < (1 - 33/2^50) * r := by
    have h : 1 + 11*tick ≤ r := bounds.1
    unfold tick at h ⊢
    linarith only [h]
  rw [← mul_div_assoc, ← mul_div_assoc, div_lt_div_iff₀ (by positivity) (by positivity)]
  calc
    _ ≤ (1 + 33/2^50) * (99*p) * ((1+tick)*(s+p))^2 :=
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) den 2) (by positivity)
    _ = ((1 + 33/2^50) * (1+tick)^2) * (99*p*(s+p)^2) := by ring
    _ < ((1 - 33/2^50) * r) * (99*p*(s+p)^2) := mul_lt_mul_of_pos_right gap (by positivity)
    _ = _ := by unfold r; ring

/-- The two magnitudes stay separated even at 132 binary64 epsilons.
The extra four leave room for rounding the reference. -/
theorem disjoint :
    (1 + 33/2^50) * |mixed (-50 - tick)| <
      (1 - 33/2^50) * |mixed (-50 - 2*tick)| := by
  rw [shifted, shifted, abs_neg, abs_neg, abs_of_pos (by positivity), abs_of_pos (by positivity),
    show -11 * (-50 - tick) - 558 = -8 + 11*tick by ring,
    show -11 * (-50 - 2*tick) - 558 = (-8 + 11*tick) + 11*tick by ring,
    exp_add (-8 + 11*tick)]
  exact separate (by linarith only [exp_pos (-558), exp_pos (-271)]) (exp_pos _) light

/-- No common output, even real-valued, can satisfy both accuracy tests
if it depends only on the rounded score and the other fixed inputs. -/
theorem obstruction (read : ℝ → ℝ) {a b : ℝ}
    (ha : rounds (-11 * (-50 - tick)) a) (hb : rounds (-11 * (-50 - 2*tick)) b) :
    (33/2^50) * |mixed (-50 - tick)| < |read a - mixed (-50 - tick)| ∨
    (33/2^50) * |mixed (-50 - 2*tick)| < |read b - mixed (-50 - 2*tick)| := by
  have eq := (collision a b).mp ⟨ha, hb⟩
  rw [eq.1.trans eq.2.symm]
  by_contra! both
  have first := abs_sub_abs_le_abs_sub (read b) (mixed (-50 - tick))
  have second := abs_sub_abs_le_abs_sub (mixed (-50 - 2*tick)) (read b)
  rw [abs_sub_comm (mixed _) (read b)] at second
  linarith only [first, second, both.1, both.2, disjoint]

/-- A pass against a rounded reference implies an error below 132
binary64 epsilons against the real value. The reference may be off
by one epsilon and its magnitude scales the original 128-epsilon test. -/
private theorem extend {x y c : ℝ} (reference : |y - x| ≤ |x| / 2^52)
    (pass : |c - y| ≤ |y| / 2^45) : |c - x| ≤ (33/2^50)*|x| := by
  have hy := abs_sub_abs_le_abs_sub y x
  linarith only [hy, reference, pass, abs_sub_le c y x, abs_nonneg x]

/-- With the same stored Z score, any common readout also fails at
least one test against references rounded within a binary64 epsilon.
The other three absolute scores are identical in the two inputs. -/
theorem rounded_obstruction (read : ℝ → ℝ) {a b x y : ℝ}
    (ha : rounds (-11 * (-50 - tick)) a) (hb : rounds (-11 * (-50 - 2*tick)) b)
    (hx : |x - mixed (-50 - tick)| ≤ |mixed (-50 - tick)| / 2^52)
    (hy : |y - mixed (-50 - 2*tick)| ≤ |mixed (-50 - 2*tick)| / 2^52) :
    |x| / 2^45 < |read a - x| ∨ |y| / 2^45 < |read b - y| := by
  by_contra! both
  rcases obstruction read ha hb with h | h
  · exact not_le_of_gt h (extend hx both.1)
  · exact not_le_of_gt h (extend hy both.2)

end
end CellsProofs.Chemistry.BindingContrast
