import CellsProofs.Tissue.FieldDepletion
import Mathlib.Algebra.BigOperators.Group.List.Basic

/-! # What a single accumulated field debit can return

Amounts are integer counts on a common binary grid, with finite nearest
rounding and preserved low bits. A debit is positive for uptake. In the
zero-initialized scatter the corresponding entry is negative. We separate
what is possible with one final word from what sequential sums deliver.
The results concern stock arithmetic before any additional safety checks. -/

namespace CellsProofs.Tissue.RoundedReturns
open CellsProofs.Chemistry.GardCache (Arithmetic Word round_word Admissible InBudget fold_exact cache add)

private theorem small {x : ℤ} (h : |x| ≤ 2^53) : Word x := ⟨x, 0, h, by simp⟩

private theorem opposite {x : ℤ} (h : Word x) : Word (-x) := by
  obtain ⟨m,e,hm,rfl⟩ := h
  exact ⟨-m,e,by simpa using hm,by ring⟩

/-- Sterbenz subtraction on the common grid. Factor out the smaller
power of two. The difference fits the significand at that scale. -/
theorem exact_gap {s y : ℤ} (hs : Word s) (hy : Word y)
    (hlo : y ≤ s) (hhi : s ≤ 2*y) : Word (s-y) := by
  obtain ⟨a,i,ha,rfl⟩ := hs
  obtain ⟨b,j,hb,rfl⟩ := hy
  rcases le_total i j with h | h
  · obtain ⟨k,rfl⟩ := Nat.exists_eq_add_of_le h
    rw [show b * 2^(i+k) = b * 2^k * 2^i by ring] at *
    have e : a * 2^i ≤ 2*(b*2^k) * 2^i := by linarith
    have p : (0:ℤ) < 2^i := by positivity
    have := le_of_mul_le_mul_right hlo p
    have := le_of_mul_le_mul_right e p
    exact ⟨a-b*2^k, i, abs_le.mpr (by rw [abs_le] at ha; omega), by ring⟩
  · obtain ⟨k,rfl⟩ := Nat.exists_eq_add_of_le h
    rw [show a * 2^(j+k) = a * 2^k * 2^j by ring] at *
    have e : a*2^k * 2^j ≤ (2*b) * 2^j := by linarith
    have p : (0:ℤ) < 2^j := by positivity
    have := le_of_mul_le_mul_right hlo p
    have := le_of_mul_le_mul_right e p
    exact ⟨a*2^k-b, j, abs_le.mpr (by rw [abs_le] at hb; omega), by ring⟩

/-- Below half stock, reaching a positive target with a single debit
forces that debit to have the exact mathematical value. -/
theorem unique_debit (op : Arithmetic) {s h r y : ℤ} (hs : Word s)
    (hh : Word h) (half : s = 2*h) (hr : 0 < r) (hlt : r < h) (hy : Word y) :
    op.round (s-y) = r ↔ y = s-r := by
  have exact (h₁ : y ≤ s) (h₂ : s ≤ 2*y) := round_word op (exact_gap hs hy h₁ h₂)
  constructor
  · intro hit
    have lo := op.nearest (s-y) h hh
    have hi := op.nearest (s-y) 0 (small (by norm_num))
    rw [hit, abs_eq_max_neg, abs_eq_max_neg] at lo hi
    have := exact (by omega) (by omega)
    omega
  · intro hy'
    rw [exact (by omega) (by omega)]
    omega

/-- Which positive targets below halfway are reachable at all? On this
interval a representable gap already implies a representable endpoint. -/
theorem reachable (op : Arithmetic) {s h r : ℤ} (hs : Word s)
    (hh : Word h) (half : s = 2*h) (hr : 0 < r) (hlt : r < h) :
    (∃ y, Word y ∧ op.round (s-y) = r) ↔ Word (s-r) := by
  constructor
  · rintro ⟨y,hy,hit⟩
    exact (unique_debit op hs hh half hr hlt hy |>.mp hit) ▸ hy
  · intro hw
    exact ⟨_, hw, (unique_debit op hs hh half hr hlt hw).mpr rfl⟩

/-- For a single rounded uptake followed by one subtraction the gap test
is necessary and sufficient on the whole closed interval. -/
theorem round_trip (op : Arithmetic) {s h r : ℤ} (hs : Word s)
    (hh : Word h) (half : s = 2*h) (hr : Word r) (hlo : 0 ≤ r) (hhi : r ≤ s) :
    op.round (s-op.round (s-r)) = r ↔ Word (s-r) := by
  constructor
  · intro hit
    by_cases h₀ : r = 0
    · simpa [h₀] using hs
    rcases lt_or_ge r h with hlt | hge
    · exact (reachable op hs hh half (by omega) hlt).mp ⟨_,op.represented _,hit⟩
    · exact exact_gap hs hr hhi (by omega)
  · intro gap
    rw [round_word op gap, sub_sub_cancel, round_word op hr]

/-- Total positive and total negative postings, counted separately. -/
def gain (xs : List ℤ) := (xs.map fun x => max x 0).sum
def loss (xs : List ℤ) := (xs.map fun x => max (-x) 0).sum

private theorem nonneg (xs : List ℤ) : 0 ≤ gain xs ∧ 0 ≤ loss xs := by
  induction xs with
  | nil => simp [gain,loss]
  | cons x xs ih =>
    simp only [gain,loss,List.map_cons,List.sum_cons] at *
    omega

/-- Round each signed posting once, then round each running total from zero. -/
def reduce (op : Arithmetic) (xs : List ℤ) (a : ℤ) :=
  xs.foldl (fun z x => op.round (z + op.round x)) a

private theorem running (op : Arithmetic) (xs : List ℤ) {a : ℤ}
    (low : -(2^53) ≤ a - loss xs) (high : a + gain xs ≤ 2^53)
    (up : gain xs ≤ 2^53) (down : loss xs ≤ 2^53) :
    reduce op xs a = a + xs.sum := by
  induction xs generalizing a with
  | nil => simp [reduce]
  | cons x xs ih =>
    have nn := nonneg xs
    simp only [gain,loss,List.map_cons,List.sum_cons] at *
    have hx : Word x := small (abs_le.mpr (by omega))
    have hadd : Word (a+x) := small (abs_le.mpr (by omega))
    change reduce op xs (op.round (a+op.round x)) = _
    rw [round_word op hx, round_word op hadd, ih (by omega) (by omega) (by omega) (by omega)]
    ring

/-- A sufficient signed budget for any sequential order. An exactly
representable target may be much larger than the 53-bit tick budget. -/
theorem any_order (op : Arithmetic) {xs ys : List ℤ} {s : ℤ}
    (up : gain xs ≤ 2^53) (down : loss xs ≤ 2^53)
    (target : Word (s + xs.sum)) (perm : ys.Perm xs) :
    reduce op ys 0 = xs.sum ∧ op.round (s + reduce op ys 0) = s + xs.sum := by
  have gy : gain ys = gain xs := (perm.map _).sum_eq
  have ly : loss ys = loss xs := (perm.map _).sum_eq
  rw [running op ys (by omega) (by omega) (by omega) (by omega), zero_add, perm.sum_eq]
  exact ⟨rfl, round_word op target⟩

/-- Below half stock, exact recovery by this accumulator is equivalent
to its computing the exact signed sum. The final rounding cannot hide a
wrong sum, even if the target happens to fit. -/
theorem reduction_iff (op : Arithmetic) {s h : ℤ} (hs : Word s) (hh : Word h)
    (half : s = 2*h) (xs : List ℤ) (hr : 0 < s + xs.sum) (hlt : s + xs.sum < h) :
    op.round (s + reduce op xs 0) = s + xs.sum ↔ reduce op xs 0 = xs.sum := by
  have word : Word (reduce op xs 0) := by
    have fold (ys : List ℤ) (a : ℤ) (ha : Word a) : Word (reduce op ys a) := by
      induction ys generalizing a with
      | nil => exact ha
      | cons x ys ih => exact ih (op.round (a+op.round x)) (op.represented _)
    exact fold xs 0 (small (by norm_num))
  simpa using unique_debit op hs hh half hr hlt (opposite word)

/-- A sufficient test for a particular rounding of a negative posting.
The strict inequality excludes every tie. -/
private theorem close (op : Arithmetic) (m : ℤ) (k : ℕ) {x y : ℤ}
    (hm : 2^52 < m) (hi : m ≤ 2^53) (hy : y = -(m*2^k)) (near : 2*|x-y| < 2^k) :
    op.round x = y := by
  subst y
  have rep := opposite (op.represented x)
  have c := FieldDepletion.consecutive k hm rep
  have d := FieldDepletion.consecutive k (show 2^52 < m+1 by omega) rep
  have cmp := op.nearest x (-(m*2^k)) (opposite ⟨m,k,abs_le.mpr (by omega),rfl⟩)
  rw [sub_mul,one_mul] at c
  rw [add_sub_cancel_right,add_mul,one_mul] at d
  simp only [abs_eq_max_neg] at cmp near
  omega

/-- One fmol in ticks of 2⁻⁵⁶, split eight ways. All endpoints and all
debits fit. The entries are in increasing order of absolute debit. -/
def eighths : List ℤ := [11,5,5,5,3,1,1,1].map (fun x => x-2^53)

/-- The exact signed sum fits as a word. Left-to-right rounding from zero
still leaves only 24 of the 32 ticks. No choice of tie rule can repair it. -/
theorem eight_shares (op : Arithmetic) :
    (∀ x ∈ eighths, Word x) ∧ Word eighths.sum ∧
    (2:ℤ)^56 + eighths.sum = 32 ∧ op.round (2^56 + reduce op eighths 0) = 24 := by
  have hw : ∀ x ∈ eighths, Word x := by
    intro x hx
    apply small
    simp only [eighths,List.mem_map] at hx
    obtain ⟨y,hy,rfl⟩ := hx
    simp only [List.mem_cons,List.not_mem_nil,or_false] at hy
    rw [abs_le]
    omega
  have net : Word eighths.sum := ⟨4-2^53,3,by norm_num,by norm_num [eighths]⟩
  refine ⟨hw,net,by norm_num [eighths],?_⟩
  have a := round_word op (hw (11-2^53) (by simp [eighths]))
  have b := round_word op (hw (5-2^53) (by simp [eighths]))
  have c := round_word op (hw (3-2^53) (by simp [eighths]))
  have d := round_word op (hw (1-2^53) (by simp [eighths]))
  have h1 : op.round (0 + (11 - 2^53)) =
      11 - 1*2^53 := by
    apply close op (1*2^53 - 11) 0 <;> norm_num
  have h2 : op.round ((11 - 1*2^53) + (5 - 2^53)) =
      16 - 2*2^53 := by
    apply close op (2*2^52 - 8) 1 <;> norm_num
  have h3 : op.round ((16 - 2*2^53) + (5 - 2^53)) =
      20 - 3*2^53 := by
    apply close op (3*2^51 - 5) 2 <;> norm_num
  have h4 : op.round ((20 - 3*2^53) + (5 - 2^53)) =
      24 - 4*2^53 := by
    apply close op (4*2^51 - 6) 2 <;> norm_num
  have h5 : op.round ((24 - 4*2^53) + (3 - 2^53)) =
      24 - 5*2^53 := by
    apply close op (5*2^50 - 3) 3 <;> norm_num
  have h6 : op.round ((24 - 5*2^53) + (1 - 2^53)) =
      24 - 6*2^53 := by
    apply close op (6*2^50 - 3) 3 <;> norm_num
  have h7 : op.round ((24 - 6*2^53) + (1 - 2^53)) =
      24 - 7*2^53 := by
    apply close op (7*2^50 - 3) 3 <;> norm_num
  have h8 : op.round ((24 - 7*2^53) + (1 - 2^53)) =
      24 - 8*2^53 := by
    apply close op (8*2^50 - 3) 3 <;> norm_num
  simp only [reduce,eighths,List.map_cons,List.map_nil,List.foldl_cons,List.foldl_nil,
    a,b,c,d,h1,h2,h3,h4,h5,h6,h7,h8]
  rw [round_word op (small (by norm_num))]
  norm_num

private theorem safe_prefixes {s : ℤ} {xs : List ℤ} (letters : ∀ x ∈ xs, Word x)
    (floor : loss xs ≤ s) (ceiling : s + gain xs < 2^106) : Admissible s xs := by
  induction xs generalizing s with
  | nil => exact .nil s (by simpa [InBudget,loss,gain] using And.intro floor ceiling)
  | cons x xs ih =>
    have nn := nonneg xs
    simp only [gain,loss,List.map_cons,List.sum_cons] at nn floor ceiling
    exact .cons (by unfold InBudget; omega) (letters x List.mem_cons_self)
      (ih (fun y hy => letters y (List.mem_cons_of_mem x hy)) (by unfold loss; omega)
        (by unfold gain; omega))

/-- Control using the existing two-word primitive directly on the stock.
The positive and negative posting budgets cover every intermediate stock.
Each posting must already be exact. There is no single net debit here. -/
theorem compensated (op : Arithmetic) {s : ℤ} {xs ys : List ℤ}
    (letters : ∀ x ∈ xs, Word x) (floor : loss xs ≤ s) (ceiling : s + gain xs < 2^106)
    (perm : ys.Perm xs) :
    ys.foldl (add op) (cache op s) = cache op (s + xs.sum) := by
  have gy : gain ys = gain xs := (perm.map _).sum_eq
  have ly : loss ys = loss xs := (perm.map _).sum_eq
  have ok : Admissible s ys :=
    safe_prefixes (fun x hx => letters x (perm.mem_iff.mp hx)) (by omega) (by omega)
  rw [fold_exact op ok, perm.sum_eq]

/-- Keeping the extra word through the last addition suffices to return
the 32 ticks in any posting order. -/
theorem eight_recovered (op : Arithmetic) {ys : List ℤ} (perm : ys.Perm eighths) :
    ys.foldl (add op) (cache op (2^56)) = (32,0) := by
  obtain ⟨letters,_,target,_⟩ := eight_shares op
  rw [compensated op letters (by norm_num [eighths,loss,max_def])
    (by norm_num [eighths,gain,max_def]) perm, target, cache, round_word op (small (by norm_num))]
  simp

end CellsProofs.Tissue.RoundedReturns
