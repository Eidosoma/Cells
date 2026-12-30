import CellsProofs.Tissue.PortReturns
import CellsProofs.Tissue.RoundedReturns

/-! # Subtracting port endpoints without losing the small return

All words lie on the same integer grid. Each port has one staged share
and one endpoint in the same voxel. Form the change with TwoSum, then
post its two words separately to a two-word running stock. -/

namespace CellsProofs.Tissue.SplitReturns

open CellsProofs.Chemistry.GardCache (Arithmetic Word cache add high_error)
open PortReturns (Port initial returned)
open RoundedReturns (gain loss compensated)

def split (op : Arithmetic) (p : Port) : List ℤ :=
  let z := op.twoSum p.final (-p.staged)
  [z.1,z.2]

def changes (op : Arithmetic) (ps : List Port) : List ℤ :=
  ps.flatMap (split op)

/-- The high word lies between removing the entire staged amount and
adding the entire endpoint. The error can have either sign. -/
theorem split_balance (op : Arithmetic) (p : Port) :
    (split op p).sum = p.final - p.staged ∧
    loss (split op p) ≤ p.staged ∧ gain (split op p) ≤ p.final := by
  have lo := op.nearest (p.final + -p.staged) (-p.staged) p.debit
  have hi := op.nearest (p.final + -p.staged) p.final p.credit
  have := p.staged_nonneg
  have := p.final_nonneg
  simp only [split, op.twoSum_spec _ _ p.credit p.debit, gain, loss, List.map_cons,
    List.map_nil, List.sum_cons, List.sum_nil]
  rw [abs_eq_max_neg, abs_eq_max_neg] at hi lo
  omega

private theorem opposite {x : ℤ} (h : Word x) : Word (-x) := by
  obtain ⟨m,e,hm,rfl⟩ := h
  exact ⟨-m,e,by simpa using hm,by ring⟩

/-- Apply the unsigned error bound to a negative change by comparison
with a representable candidate. Ties need no symmetry assumption. -/
private theorem error_word (op : Arithmetic) {x : ℤ} (l : -(2^106) < x)
    (u : x < 2^106) : Word (x - op.round x) := by
  have h : |x - op.round x| ≤ 2^52 := by
    by_cases hx : 0 ≤ x
    · exact high_error op (by omega) (by omega)
    · have b := high_error op (x := -x) (by omega) (by omega)
      refine (op.nearest x _ (opposite (op.represented (-x)))).trans ?_
      rw [abs_eq_max_neg] at b ⊢
      omega
  exact ⟨x - op.round x,0,by omega,by simp⟩

theorem split_words (op : Arithmetic) (p : Port)
    (a : p.staged < 2^106) (b : p.final < 2^106) :
    ∀ x ∈ split op p, Word x := by
  have := p.staged_nonneg
  have := p.final_nonneg
  simp only [split, op.twoSum_spec _ _ p.credit p.debit, List.mem_cons,
    List.not_mem_nil, or_false]
  rintro x (rfl|rfl)
  · exact op.represented _
  · exact error_word op (by omega) (by omega)

theorem balance (op : Arithmetic) (ps : List Port) :
    (changes op ps).sum = returned ps - initial ps ∧
    loss (changes op ps) ≤ initial ps ∧ gain (changes op ps) ≤ returned ps := by
  induction ps with
  | nil => simp [changes, returned, initial, loss, gain]
  | cons p ps ih =>
    have h := split_balance op p
    simp only [changes, List.flatMap_cons, gain, loss, List.map_append,
      List.sum_append, returned, initial, List.map_cons, List.sum_cons] at *
    omega

theorem words (op : Arithmetic) (ps : List Port) (hi : initial ps < 2^106)
    (hf : returned ps < 2^106) : ∀ x ∈ changes op ps, Word x := by
  intro x hx
  obtain ⟨p,hp,hx⟩ := List.mem_flatMap.mp hx
  have le (f : Port → ℤ) (pos : ∀ a, 0 ≤ f a) : f p ≤ (ps.map f).sum := by
    refine List.single_le_sum ?_ _ (List.mem_map_of_mem hp)
    intro y hy
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp hy
    exact pos i
  exact split_words op p ((le Port.staged Port.staged_nonneg).trans_lt hi)
    ((le Port.final Port.final_nonneg).trans_lt hf) x hx

private theorem decreasing {xs : List ℤ} (h : ∀ x ∈ xs, x ≤ 0) :
    gain xs = 0 ∧ loss xs = -xs.sum := by
  induction xs with
  | nil => simp [gain, loss]
  | cons x xs ih =>
    have := h x List.mem_cons_self
    have tail := ih (fun y hy => h y (List.mem_cons_of_mem x hy))
    simp only [gain, loss, List.map_cons, List.sum_cons] at *
    omega

private theorem increasing {xs : List ℤ} (h : ∀ x ∈ xs, 0 ≤ x) :
    loss xs = 0 ∧ gain xs = xs.sum := by
  induction xs with
  | nil => simp [gain, loss]
  | cons x xs ih =>
    have := h x List.mem_cons_self
    have tail := ih (fun y hy => h y (List.mem_cons_of_mem x hy))
    simp only [gain, loss, List.map_cons, List.sum_cons] at *
    omega

/-- If the initial stock plus all positive parts fits, signs may interleave. -/
theorem any_order (op : Arithmetic) (ps : List Port) {r : ℤ} (hr : 0 ≤ r)
    (hi : r + initial ps < 2^106) (hf : r + returned ps < 2^106)
    (peak : r + initial ps + gain (changes op ps) < 2^106)
    {xs : List ℤ} (perm : xs.Perm (changes op ps)) :
    xs.foldl (add op) (cache op (r + initial ps)) = cache op (r + returned ps) := by
  have h := balance op ps
  rw [compensated op (words op ps (by omega) (by omega)) (by omega) peak perm]
  congr 1
  omega

/-- Posting all nonpositive words first needs only the two endpoint
budgets. Each pass permits any order, with no common tie convention. -/
theorem recovery (op : Arithmetic) (ps : List Port) {r : ℤ} (hr : 0 ≤ r)
    (hi : r + initial ps < 2^106) (hf : r + returned ps < 2^106)
    {xs ys : List ℤ} (perm : (xs ++ ys).Perm (changes op ps))
    (take : ∀ x ∈ xs, x ≤ 0) (give : ∀ y ∈ ys, 0 ≤ y) :
    (xs ++ ys).foldl (add op) (cache op (r + initial ps)) =
      cache op (r + returned ps) := by
  have h := balance op ps
  have down := decreasing take
  have up := increasing give
  have sum := perm.sum_eq
  rw [List.sum_append] at sum
  have la : loss xs + loss ys = loss (changes op ps) := by
    simpa only [loss,List.map_append,List.sum_append] using
      (perm.map (fun x => max (-x) 0)).sum_eq
  have w : ∀ x ∈ xs ++ ys, Word x := fun x hx =>
    words op ps (by omega) (by omega) x (perm.mem_iff.mp hx)
  have wx : ∀ x ∈ xs, Word x := fun x hx => w x (List.mem_append.mpr (.inl hx))
  have wy : ∀ y ∈ ys, Word y := fun y hy => w y (List.mem_append.mpr (.inr hy))
  rw [List.foldl_append,
    compensated op (s := r + initial ps) wx (by omega) (by omega) (List.Perm.refl xs),
    compensated op (s := r + initial ps + xs.sum) wy (by omega) (by omega) (List.Perm.refl ys)]
  congr 1
  omega

end CellsProofs.Tissue.SplitReturns
