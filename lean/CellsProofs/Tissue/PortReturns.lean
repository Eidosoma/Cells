import CellsProofs.Tissue.FieldDepletion
import Mathlib.Algebra.BigOperators.Group.List.Basic

/-! # Returning arbitrarily many staged shares to one voxel

All amounts count ticks on one binary grid. Each staged share is removed
and its endpoint credited separately. The untouched portion may be nonzero.
The two-word model assumes finite operations, nearest rounding and exact
TwoSum errors. Its 106-bit nonnegative budget is sufficient for exact
recovery. It does not describe the current single-word scatter.
-/

namespace CellsProofs.Tissue.PortReturns
open CellsProofs.Chemistry.GardCache (Arithmetic Word InBudget Admissible cache add
  fold_exact add_exact round_word)

/-- One port's shares of this voxel before and after exchange, in common ticks.
The signs below refer to the entries posted to the stock. -/
structure Port where
  staged : ℤ
  final : ℤ
  staged_nonneg : 0 ≤ staged
  final_nonneg : 0 ≤ final
  debit : Word (-staged)
  credit : Word final

def initial (ps : List Port) : ℤ := (ps.map Port.staged).sum
def returned (ps : List Port) : ℤ := (ps.map Port.final).sum
def peak (ps : List Port) : ℤ := (ps.map (fun p => max p.staged p.final)).sum

/-- Remove a share immediately before returning its endpoint. -/
def paired (ps : List Port) : List ℤ := ps.flatMap fun p => [-p.staged, p.final]

/-- Remove every staged share first, then credit each endpoint. -/
def separated (ps : List Port) : List ℤ :=
  ps.map (fun p => -p.staged) ++ ps.map Port.final

private theorem bounds (ps : List Port) : 0 ≤ initial ps ∧ 0 ≤ returned ps ∧
    initial ps ≤ peak ps ∧ returned ps ≤ peak ps := by
  induction ps with
  | nil => simp [initial, returned, peak]
  | cons p ps ih =>
    simp only [initial, returned, peak, List.map_cons, List.sum_cons] at *
    have := p.staged_nonneg
    have := p.final_nonneg
    omega

private theorem paired_sum (ps : List Port) :
    (paired ps).sum = returned ps - initial ps := by
  induction ps with
  | nil => simp [paired, initial, returned]
  | cons p ps ih =>
    change (-p.staged :: p.final :: paired ps).sum = _
    simp only [List.sum_cons, ih, initial, returned, List.map_cons]
    ring

/-- The sum of the larger endpoint on each port bounds every intermediate
stock in this paired order, including the temporary removal of a whole share. -/
theorem paired_admissible {r : ℤ} (hr : 0 ≤ r) (ps : List Port) (h : r + peak ps < 2^106) :
    Admissible (r + initial ps) (paired ps) := by
  induction ps generalizing r with
  | nil => exact .nil _ (by simp [InBudget, initial, peak] at *; omega)
  | cons p ps ih =>
    have hb := bounds ps
    have ha := p.staged_nonneg
    have hf := p.final_nonneg
    rw [show peak (p::ps) = max p.staged p.final + peak ps by simp [peak]] at h
    rw [show initial (p::ps) = p.staged + initial ps by simp [initial]]
    change Admissible _ (-p.staged :: p.final :: paired ps)
    refine .cons (by unfold InBudget; omega) p.debit (.cons (by unfold InBudget; omega) p.credit ?_)
    rw [show r + (p.staged + initial ps) + -p.staged + p.final =
      r + p.final + initial ps by ring]
    exact ih (by omega) (by omega)

/-- The output includes both words, independent of the order of the ports. -/
theorem paired_recovery (op : Arithmetic) {r : ℤ} (hr : 0 ≤ r) {ps qs : List Port}
    (h : r + peak ps < 2^106) (order : qs.Perm ps) :
    (paired qs).foldl (add op) (cache op (r + initial ps)) = cache op (r + returned ps) := by
  have pi : initial qs = initial ps := (order.map Port.staged).sum_eq
  have pf : returned qs = returned ps := (order.map Port.final).sum_eq
  have pp : peak qs = peak ps := (order.map _).sum_eq
  rw [← pi, fold_exact op (paired_admissible hr qs (by omega)), paired_sum, pf]
  congr 1
  ring

private theorem split_budget {bs cs : List ℤ} {x : ℤ} (h : Admissible x (bs ++ cs)) :
    InBudget (x + bs.sum) := by
  induction bs generalizing x with
  | nil =>
    simp only [List.nil_append] at h
    rw [List.sum_nil, add_zero]
    cases h <;> assumption
  | cons b bs ih =>
    rw [List.cons_append] at h
    cases h with
    | cons _ _ rest =>
      rw [List.sum_cons, ← add_assoc]
      exact ih rest

private theorem peak_split (ps : List Port) :
    let inc := fun p : Port => decide (p.staged ≤ p.final)
    peak ps = returned (ps.filter inc) + initial (ps.filter fun p => !inc p) := by
  induction ps with
  | nil => simp [peak, initial, returned]
  | cons p ps ih =>
    dsimp only at ih ⊢
    have h : peak (p::ps) = max p.staged p.final + peak ps := by simp [peak]
    rw [h, ih]
    by_cases hp : p.staged ≤ p.final
    · simp [hp, max_eq_right hp, returned, add_assoc]
    · simp [hp, max_eq_left (le_of_not_ge hp), initial]
      ring

/-- Sharp criterion for the *budget guarantee* in every paired ordering.
Returning the increasing ports first attains the sum of the larger endpoints.
Exceeding this budget does not itself establish a floating-point error. -/
theorem all_orders_iff {r : ℤ} (hr : 0 ≤ r) (ps : List Port) :
    (∀ qs : List Port, qs.Perm ps → Admissible (r + initial ps) (paired qs)) ↔
      r + peak ps < 2^106 := by
  constructor
  · intro hall
    let inc := fun p : Port => decide (p.staged ≤ p.final)
    let up := ps.filter inc
    let down := ps.filter fun p => !inc p
    have perm : (up ++ down).Perm ps := List.filter_append_perm inc ps
    have h := hall _ perm
    rw [show paired (up ++ down) = paired up ++ paired down by simp [paired]] at h
    have bound := (split_budget h).2
    have total : initial up + initial down = initial ps := by
      simpa only [initial, List.map_append, List.sum_append] using (perm.map Port.staged).sum_eq
    have high : peak ps = returned up + initial down := peak_split ps
    rw [paired_sum] at bound
    omega
  · intro h qs perm
    have pi : initial qs = initial ps := (perm.map Port.staged).sum_eq
    have pp : peak qs = peak ps := (perm.map _).sum_eq
    rw [← pi]
    exact paired_admissible hr qs (by omega)

/-- Depletion on every port only needs the initial budget. The unallocated
remainder r and all unchanged or empty shares are allowed. -/
theorem depletion_recovery (op : Arithmetic) {r : ℤ} (hr : 0 ≤ r) {ps qs : List Port}
    (h : r + initial ps < 2^106) (drain : ∀ p ∈ ps, p.final ≤ p.staged)
    (order : qs.Perm ps) :
    (paired qs).foldl (add op) (cache op (r + initial ps)) = cache op (r + returned ps) := by
  have peak_eq : peak ps = initial ps := by
    unfold peak initial
    congr 1
    exact List.map_congr_left fun p hp => max_eq_left (drain p hp)
  exact paired_recovery op hr (peak_eq ▸ h) order

private theorem take_back (op : Arithmetic) {r : ℤ} (hr : 0 ≤ r) (ps : List Port)
    (h : r + initial ps < 2^106) :
    (ps.map fun p => -p.staged).foldl (add op) (cache op (r + initial ps)) = cache op r := by
  induction ps with
  | nil => simp [initial]
  | cons p ps ih =>
    have ha := p.staged_nonneg
    have hb := (bounds ps).1
    rw [show initial (p::ps) = p.staged + initial ps by simp [initial]] at h ⊢
    rw [List.map_cons, List.foldl_cons,
      add_exact op (by unfold InBudget; omega) p.debit (by unfold InBudget; omega)]
    rw [show r + (p.staged + initial ps) + -p.staged = r + initial ps by ring]
    exact ih (by omega)

private theorem give_back (op : Arithmetic) {r : ℤ} (hr : 0 ≤ r) (ps : List Port)
    (h : r + returned ps < 2^106) :
    (ps.map Port.final).foldl (add op) (cache op r) = cache op (r + returned ps) := by
  induction ps generalizing r with
  | nil => simp [returned]
  | cons p ps ih =>
    have ha := p.final_nonneg
    have hb := (bounds ps).2.1
    rw [show returned (p::ps) = p.final + returned ps by simp [returned]] at h ⊢
    rw [List.map_cons, List.foldl_cons,
      add_exact op (by unfold InBudget; omega) p.credit (by unfold InBudget; omega),
      ih (by omega) (by omega), add_assoc]

/-- The two passes may visit the same multiset of ports in different orders.
Mixed uptake and secretion need only the two endpoint budgets. -/
theorem independent_orders (op : Arithmetic) {r : ℤ} (hr : 0 ≤ r) {ps qs ts : List Port}
    (hi : r + initial ps < 2^106) (hf : r + returned ps < 2^106)
    (debits : qs.Perm ps) (credits : ts.Perm ps) :
    ((qs.map (fun p => -p.staged)) ++ ts.map Port.final).foldl (add op)
      (cache op (r + initial ps)) = cache op (r + returned ps) := by
  have pi : initial qs = initial ps := (debits.map Port.staged).sum_eq
  have pf : returned ts = returned ps := (credits.map Port.final).sum_eq
  rw [List.foldl_append, ← pi, take_back op hr qs (by omega),
    give_back op hr ts (by omega), pf]

/-- Specialization to two passes in the same port order. -/
theorem separated_recovery (op : Arithmetic) {r : ℤ} (hr : 0 ≤ r) {ps qs : List Port}
    (hi : r + initial ps < 2^106) (hf : r + returned ps < 2^106) (order : qs.Perm ps) :
    (separated qs).foldl (add op) (cache op (r + initial ps)) = cache op (r + returned ps) :=
  independent_orders op hr hi hf order order

/-- After recovery the two words sum to the physical target. Even one positive
tick forces a strictly positive high word, for either tie rule. -/
theorem recovered_stock (op : Arithmetic) {r : ℤ} (hr : 0 ≤ r) (ps : List Port)
    {out : ℤ × ℤ} (h : out = cache op (r + returned ps)) :
    out.1 + out.2 = r + returned ps ∧
    (0 < out.1 ↔ 0 < r + returned ps) ∧
    (Word (r + returned ps) → out = (r + returned ps, 0)) := by
  subst out
  let y := r + returned ps
  have hy : 0 ≤ y := add_nonneg hr (bounds ps).2.1
  have one : Word 1 := ⟨1, 0, by norm_num, by norm_num⟩
  have zero : Word 0 := ⟨0, 0, by norm_num, by norm_num⟩
  change op.round y + (y - op.round y) = y ∧ (0 < op.round y ↔ 0 < y) ∧
    (Word y → (op.round y, y - op.round y) = (y, 0))
  refine ⟨by omega, ⟨?_, ?_⟩, ?_⟩
  · intro pos
    by_contra h
    rw [show y = 0 by omega, round_word op zero] at pos
    omega
  · intro pos
    have near := op.nearest y 1 one
    rw [abs_of_nonneg (show 0 ≤ y - 1 by omega), abs_le] at near
    omega
  · intro w
    rw [round_word op w, sub_self]

/-- Two ports trade the large and small shares. The unallocated reserve is a
single tick. All endpoints are positive and individually representable. -/
def crossing : List Port :=
  [⟨1, 2^105+2^53, by norm_num, by norm_num, ⟨-1, 0, by norm_num, by norm_num⟩,
      ⟨2^52+1, 53, by norm_num, by norm_num⟩⟩,
   ⟨2^105, 1, by norm_num, by norm_num, ⟨-1, 105, by norm_num, by norm_num⟩,
      ⟨1, 0, by norm_num, by norm_num⟩⟩]

/-- Both endpoints fit but the paired updates can hit a forbidden peak.
The separated passes give the exact target in every order. -/
theorem crossing_budget (op : Arithmetic) :
    1 + initial crossing = 2^105+2 ∧ 1 + returned crossing = 2^105+2^53+2 ∧
    1 + peak crossing = 2^106+2^53+1 ∧
    (∀ qs : List Port, qs.Perm crossing →
      (separated qs).foldl (add op) (cache op (2^105+2)) = cache op (2^105+2^53+2)) := by
  have i : 1 + initial crossing = 2^105+2 := by norm_num [initial, crossing]
  have f : 1 + returned crossing = 2^105+2^53+2 := by norm_num [returned, crossing]
  refine ⟨i, f, by norm_num [peak, crossing, max_def], ?_⟩
  intro qs perm
  rw [← i, ← f]
  exact separated_recovery op (by norm_num) (by rw [i]; norm_num) (by rw [f]; norm_num) perm

private theorem step_words (op : Arithmetic) {a b : ℤ} (l : ℤ) (ha : Word a) (hb : Word b) :
    add op (a,l) b = cache op (op.round (a+b) + op.round (a+b-op.round (a+b)+l)) := by
  simp only [add, CellsProofs.Chemistry.GardCache.parts, op.twoSum_spec a b ha hb,
    op.twoSum_spec _ _ (op.represented _) (op.represented _), cache]

/-- The two indicated roundings of midpoints are both the ties-to-even
choice. Under them the increasing port first loses one tick. This gives a
real failure beyond the sufficient budget despite exact final storage. -/
theorem paired_tick_loss (op : Arithmetic)
    (bigTie : op.round (2^106+2^53) = 2^106) (smallTie : op.round (2^53+1) = 2^53) :
    (paired crossing).foldl (add op) (cache op (2^105+2)) = cache op (2^105+2^53+1) ∧
    cache op (2^105+2^53+1) ≠ cache op (2^105+2^53+2) := by
  have a : Word (2^105) := ⟨1, 105, by norm_num, by norm_num⟩
  have b : Word (2^105+2^53) := ⟨2^52+1, 53, by norm_num, by norm_num⟩
  have c : Word (2^106) := ⟨1, 106, by norm_num, by norm_num⟩
  have e : Word (2^53) := ⟨1, 53, by norm_num, by norm_num⟩
  have small : op.round (2^105+1) = 2^105 := by
    have near := op.nearest (2^105+1) _ a
    have gap := FieldDepletion.consecutive (m := 2^52+1) 53 (by norm_num)
      (op.represented (2^105+1))
    rw [abs_le] at near
    norm_num at near gap ⊢
    omega
  have first : add op (cache op (2^105+2)) (-1) = cache op (2^105+1) := by
    rw [add_exact op (by norm_num [InBudget]) ⟨-1, 0, by norm_num, by norm_num⟩
      (by norm_num [InBudget])]
    norm_num
  have up : add op (cache op (2^105+1)) (2^105+2^53) = cache op (2^106+2^53) := by
    rw [show cache op (2^105+1) = (2^105,1) by rw [cache, small]; norm_num, step_words op _ a b,
      show (2:ℤ)^105+(2^105+2^53) = 2^106+2^53 by norm_num, bigTie,
      show (2:ℤ)^106+2^53-2^106+1 = 2^53+1 by norm_num, smallTie]
  have down : add op (cache op (2^106+2^53)) (-(2^105)) = cache op (2^105+2^53) := by
    rw [show cache op (2^106+2^53) = (2^106,2^53) by rw [cache, bigTie]; norm_num,
      step_words op _ c ⟨-1, 105, by norm_num, by norm_num⟩,
      show (2:ℤ)^106 + -(2^105) = 2^105 by norm_num, round_word op a, sub_self, zero_add,
      round_word op e]
  constructor
  · change add op (add op (add op (add op _ (-1)) (2^105+2^53)) (-(2^105))) 1 = _
    rw [first, up, down]
    exact add_exact op (by norm_num [InBudget]) ⟨1, 0, by norm_num, by norm_num⟩
      (by norm_num [InBudget])
  · intro eq
    have h := congrArg (fun p : ℤ × ℤ => p.1+p.2) eq
    simp only [cache] at h
    omega

end CellsProofs.Tissue.PortReturns
