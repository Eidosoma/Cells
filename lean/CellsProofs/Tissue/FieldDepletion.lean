import CellsProofs.Chemistry.GardCache
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination

/-! # FR-84. A positive endpoint can be smaller than one debit spacing

In the debit lemmas all amounts are integers in a common binary unit of fmol. The unit may be
chosen separately for each example. We use the existing 53-bit word model,
assuming finite operations with preserved low bits. The physical stock is
positive. A zero here is the candidate before the operator's refusal and rollback.
-/

namespace CellsProofs.Tissue.FieldDepletion

open CellsProofs.Chemistry.GardCache (Arithmetic Word round_word)

/-- Consecutive words in the spacing just *below* the starting stock.
The upper endpoint may be a power of two. -/
theorem consecutive {m y : ℤ} (k : ℕ) (hm : 2^52 < m) (hy : Word y) :
    y ≤ (m - 1) * 2^k ∨ m * 2^k ≤ y := by
  obtain ⟨a, e, ha, rfl⟩ := hy
  rcases le_or_gt k e with h | h
  · obtain ⟨i, rfl⟩ := Nat.exists_eq_add_of_le h
    rw [show a * 2^(k+i) = a * 2^i * 2^k by ring]
    rcases le_or_gt m (a * 2^i) with hlo | hlo
    · exact Or.inr (mul_le_mul_of_nonneg_right hlo (by positivity))
    · exact Or.inl (mul_le_mul_of_nonneg_right (by omega) (by positivity))
  · left
    calc
      a * 2^e ≤ (2:ℤ)^53 * 2^e := mul_le_mul_of_nonneg_right (abs_le.mp ha).2 (by positivity)
      _ = (2:ℤ)^52 * 2^(e+1) := by ring
      _ ≤ (m - 1) * 2^k :=
        mul_le_mul (by omega) (pow_le_pow_right₀ (by norm_num) h)
          (by positivity) (by omega)

/-- No choice of a single representable debit can leave such a remainder,
even allowing either tie rule in the final subtraction. -/
theorem single_debit_obstruction (op : Arithmetic) {m d r : ℤ} {k : ℕ}
    (hm : 2^52 < m) (hd : Word d) (hr : 0 < r) (hs : r < 2^k) :
    op.round (m * 2^k - d) ≠ r := by
  intro h
  rcases consecutive k hm hd with small | large
  · have near := op.nearest (m * 2^k - d) (2^k) ⟨1, k, by norm_num, by simp⟩
    rw [h, abs_of_nonneg (show 0 ≤ m * 2^k - d - r by linarith),
      abs_of_nonneg (show 0 ≤ m * 2^k - d - 2^k by linarith)] at near
    linarith
  · have near := op.nearest (m * 2^k - d) 0 ⟨0, 0, by norm_num, by simp⟩
    rw [h, abs_of_nonpos (show m * 2^k - d - r ≤ 0 by linarith),
      abs_of_nonpos (show m * 2^k - d - 0 ≤ 0 by linarith)] at near
    linarith

/-- Debit for an endpoint r in the last spacing. At a midpoint take the even
significand. Mathlib's integer round instead takes ties toward positive infinity. -/
def debit (m : ℤ) (k : ℕ) (r : ℤ) : ℤ :=
  if 2 * r < 2^k ∨ (2 * r = 2^k ∧ m % 2 = 0) then m * 2^k else (m - 1) * 2^k

/-- This local choice really is nearest among all representable words. -/
theorem debit_nearest {m r : ℤ} {k : ℕ} (hm : 2^52 < m) (hmax : m ≤ 2^53)
    (hr : 0 ≤ r) (hs : r ≤ 2^k) :
    Word (debit m k r) ∧
      ∀ d, Word d → |m * 2^k - r - debit m k r| ≤ |m * 2^k - r - d| := by
  have gap : (m - 1) * 2^k = m * 2^k - 2^k := by ring
  unfold debit
  split
  · constructor
    · exact ⟨m, k, abs_le.mpr (by omega), rfl⟩
    intro d hd
    rw [abs_eq_max_neg, abs_eq_max_neg]
    rcases consecutive k hm hd with h | h <;> omega
  · constructor
    · exact ⟨m - 1, k, abs_le.mpr (by omega), rfl⟩
    intro d hd
    rw [abs_eq_max_neg, abs_eq_max_neg]
    rcases consecutive k hm hd with h | h <;> omega

/-- Away from a tie the entire interval maps to just two possible stocks. -/
theorem off_midpoint (op : Arithmetic) {m r : ℤ} {k : ℕ} (h : 2 * r ≠ 2^k) :
    op.round (m * 2^k - debit m k r) = if 2 * r < 2^k then 0 else 2^k := by
  simp only [debit, h, false_and, or_false]
  split
  · rw [sub_self, round_word op ⟨0, 0, by norm_num, by simp⟩]
  · rw [show m * 2^k - (m - 1) * 2^k = 2^k by ring,
        round_word op ⟨1, k, by norm_num, by simp⟩]

/-- A tie reaches double the requested positive endpoint for an odd
significand, and zero for an even one. The difference is itself a word. -/
theorem midpoint (op : Arithmetic) {m r : ℤ} {k : ℕ} (ht : 2 * r = 2^k) :
    op.round (m * 2^k - debit m k r) = if m % 2 = 0 then 0 else 2 * r := by
  simp only [debit, ht, lt_self_iff_false, true_and, false_or]
  split
  · rw [sub_self, round_word op ⟨0, 0, by norm_num, by simp⟩]
  · rw [show m * 2^k - (m - 1) * 2^k = 2^k by ring,
        round_word op ⟨1, k, by norm_num, by simp⟩]

/-- At a stock of one fmol, a tick of 2⁻⁵⁵ fmol puts the two shared
ports at half-stock each. Debits for endpoints of one and two ticks
lose one tick locally. Adding those words loses two more at a tie. -/
theorem shared_three_ticks :
    let a := debit (2^53) 1 1
    let b := debit (2^53) 1 2
    a + b = 2^55 - 2 ∧
    2^55 - debit (2^53) 2 (2^55 - (a + b)) = 0 ∧
    2^55 - debit (2^53) 2 3 = 4 := by decide

/-- The three ticks cannot be recovered by changing the order or the
tie convention if the result still comes from one rounded total debit. -/
theorem shared_impossible (op : Arithmetic) {d : ℤ} (hd : Word d) :
    op.round (2^55 - d) ≠ 3 := by
  rw [show (2:ℤ)^55 = 2^53 * 2^2 by norm_num]
  exact single_debit_obstruction op (by norm_num) hd (by norm_num) (by norm_num)

/-- Two half-shares each end at one tick of 2⁻⁵⁴ fmol. Each debit and
their sum are representable. Posting the first debit to the stock instead
lands at the midpoint just above half stock. This statement compares
two arithmetic expressions, independently of any compiler. -/
theorem two_scatter_orders :
    let d : ℤ := 2^53 - 1
    let first := debit (2^52 + 1) 1 1
    2^54 - d = (2^52 + 1) * 2 - 1 ∧ 2^54 - (d + d) = 2 ∧ first - d = 1 := by
  decide

/-- Four quarter-shares end at 1,1,2,4 ticks of 2⁻⁵⁶ fmol. Both paths
process the same sorted debit words. Starting at zero rounds the first
two debits’ total to 2⁵⁵−8. Starting at the stock loses four ticks,
then two, leaving zero. All remaining sums are exactly representable. -/
theorem four_scatter_orders :
    let q : ℤ := 2^54
    let a := debit (2^53 - 2) 1 0
    let b := debit (2^53) 1 2
    let c := debit (2^53) 1 1
    let ab := debit (2^53 - 1) 2 2
    let afterA := debit (3 * 2^51 + 1) 3 4
    let afterB := debit (2^52 + 1) 3 6
    a = q - 4 ∧ b = q - 2 ∧ c = q ∧
    a + b = 2^55 - 6 ∧ 2^56 - (ab + c + c) = 8 ∧
    2^56 - a = (3 * 2^51 + 1) * 8 - 4 ∧ afterA - b = (2^52 + 1) * 8 - 6 ∧
    afterB - c - c = 0 := by
  decide

open CellsProofs.Chemistry.GardCache (InBudget Admissible cache add fold_exact)

/-- A sufficient alternative for two complete shares of one voxel. Preserve
the staged and final amounts separately through a signed two-word fold. All
partial stocks fit the 106-bit tick budget since each share only decreases.
No claim that the field kernel currently implements this alternative. -/
theorem pair_recovery (op : Arithmetic) {a b x y : ℤ}
    (ha : Word (-a)) (hb : Word (-b)) (hx : Word x) (hy : Word y)
    (hxa : 0 ≤ x ∧ x ≤ a) (hyb : 0 ≤ y ∧ y ≤ b) (h : a + b < 2^106) :
    [-a, x, -b, y].foldl (add op) (cache op (a + b)) = cache op (x + y) := by
  have ok : Admissible (a + b) [-a, x, -b, y] :=
    .cons (by unfold InBudget; omega) ha (.cons (by unfold InBudget; omega) hx
      (.cons (by unfold InBudget; omega) hb (.cons (by unfold InBudget; omega) hy
        (.nil _ (by unfold InBudget; omega)))))
  rw [fold_exact op ok]
  congr 1
  simp only [List.sum_cons, List.sum_nil]
  ring

/-- Both words are specified here. The partial-sum budget is checked on
the same inputs as the three-tick obstruction above. -/
theorem three_ticks_recovered (op : Arithmetic) :
    [-(2^54), 1, -(2^54), 2].foldl (add op) (cache op (2^55)) = (3, 0) := by
  have h : Word (-(2^54)) := ⟨-1, 54, by norm_num, by ring⟩
  have recovered := pair_recovery (x := 1) (y := 2) op h h
    ⟨1, 0, by norm_num, by norm_num⟩ ⟨2, 0, by norm_num, by norm_num⟩
    (by norm_num) (by norm_num) (by norm_num)
  rw [show (2:ℤ)^55 = 2^54 + 2^54 by norm_num, recovered]
  unfold cache
  rw [round_word op (show Word (1 + 2) from ⟨3, 0, by norm_num, by norm_num⟩)]
  norm_num

noncomputable section

/- In the passive test each cell has volume 1 pL and its slot has volume
1/n pL. x, y, b are the slot, cell and fixed bath concentrations in mM.
a is the step duration times the available permeability-area product
divided by cell volume. Both membranes of this cell have the same a. -/
def euler (n a b x y : ℝ) : ℝ × ℝ :=
  (x + n * a * (y - x), y + a * (x + b - 2 * y))

/-- Explicit ARS(2,2,2) on these neutral affine fluxes with constant
coefficients within each time step. There is no implicit solute flux. -/
def ars (γ δ n a b x y : ℝ) : ℝ × ℝ :=
  let s := euler n (γ * a) b x y
  (x + n * a * (δ * (y - x) + (1 - δ) * (s.2 - s.1)),
    y + a * (δ * (x + b - 2 * y) + (1 - δ) * (s.1 + b - 2 * s.2)))

theorem ars_average {γ δ : ℝ} (h : (1 - δ) * γ = 1 / 2) (n a b x y : ℝ) :
    let u := euler n a b x y
    let v := euler n a b u.1 u.2
    ars γ δ n a b x y = ((x + v.1) / 2, (y + v.2) / 2) := by
  dsimp only [ars, euler]
  apply Prod.ext
  · dsimp
    linear_combination n * a^2 * (x + b - 2*y - n*(y-x)) * h
  · dsimp
    linear_combination a^2 * (n*(y-x) - 2*(x+b-2*y)) * h

private theorem euler_floor {n a b x y : ℝ} (ha : 0 ≤ a) (hn : 0 ≤ n)
    (hp : n * a ≤ 1) (hc : 2 * a ≤ 1) (hx : b ≤ x) (hy : b ≤ y) :
    b ≤ (euler n a b x y).1 ∧ b ≤ (euler n a b x y).2 := by
  dsimp only [euler]
  constructor
  · linarith only [mul_nonneg (sub_nonneg.mpr hp) (sub_nonneg.mpr hx),
      mul_nonneg (mul_nonneg hn ha) (sub_nonneg.mpr hy)]
  · linarith only [mul_nonneg (sub_nonneg.mpr hc) (sub_nonneg.mpr hy),
      mul_nonneg ha (sub_nonneg.mpr hx)]

/-- Arbitrary ramps, including a closed initial interval, preserve the
bath floor in the ideal discrete dynamics. -/
theorem passive_floor {γ δ n b : ℝ} (order : (1 - δ) * γ = 1 / 2)
    (hn : 0 ≤ n) (a : ℕ → ℝ) (z : ℕ → ℝ × ℝ) (h0 : b ≤ (z 0).1 ∧ b ≤ (z 0).2)
    (k : ℕ) (hr : ∀ i < k, 0 ≤ a i ∧ n * a i ≤ 1 ∧ 2 * a i ≤ 1)
    (hs : ∀ i < k, z (i + 1) = ars γ δ n (a i) b (z i).1 (z i).2) :
    b ≤ (z k).1 ∧ b ≤ (z k).2 := by
  induction k with
  | zero => exact h0
  | succ k ih =>
    obtain ⟨hx, hy⟩ := ih (fun i h => hr i (by omega)) (fun i h => hs i (by omega))
    obtain ⟨ha, hp, hc⟩ := hr k (by omega)
    have u := euler_floor ha hn hp hc hx hy
    have v := euler_floor ha hn hp hc u.1 u.2
    rw [hs k (by omega), ars_average order]
    exact ⟨by dsimp only; linarith only [hx, v.1], by dsimp only; linarith only [hy, v.2]⟩

end

end CellsProofs.Tissue.FieldDepletion
