import CellsProofs.Tissue.RoundedReturns

/-! # When can regrouping the debits recover a voxel exactly?

Use integer ticks on a common binary grid. Each debit is a signed word, positive
for uptake. The scatter adds its negative. A pairing may choose
any two current terms at a time. We construct one whose every subtotal is
representable whenever the total debit is representable. This is an existence
result. A specified order or a fixed balanced tree need not do this.
Interpretation on a device assumes finite operations and preserved low bits. -/

namespace CellsProofs.Tissue.DebitPairing

open Multiset
open CellsProofs.Chemistry.GardCache (Arithmetic Word round_word)

private theorem small {x : ℤ} (h : |x| ≤ 2^53) : Word x := ⟨x, 0, h, by simp⟩

private theorem opposite {x : ℤ} (h : Word x) : Word (-x) := by
  obtain ⟨m,e,hm,rfl⟩ := h
  exact ⟨-m,e,by simpa using hm,by ring⟩

private theorem double_word {x : ℤ} (h : Word x) : Word (2*x) := by
  obtain ⟨m,e,hm,rfl⟩ := h
  exact ⟨m,e+1,hm,by ring⟩

private theorem half_word {x : ℤ} (h : Word x) : Word (x/2) := by
  obtain ⟨m, _|e, hm, rfl⟩ := h
  · simp only [pow_zero, mul_one]
    exact small (abs_le.mpr (by rw [abs_le] at hm; omega))
  · exact ⟨m,e,hm,Int.ediv_eq_of_eq_mul_right (by decide) (by ring)⟩

private theorem odd_small {x : ℤ} (h : Word x) (odd : ¬ 2 ∣ x) : |x| ≤ 2^53 := by
  obtain ⟨m, _|e, hm, rfl⟩ := h
  · simpa using hm
  · exact (odd ⟨m*2^e, by ring⟩).elim

-- A zero can be combined with any other word. Otherwise pick a member
-- to witness strict descent when all terms are divisible by two.
private theorem choose_pair (xs : Multiset ℤ) (count : 2 ≤ xs.card)
    (ok : ∀ x ∈ xs, Word x) (total : Word xs.sum) (z : ℤ) (hz : z ∈ xs) :
    ∃ a b rest, xs = a ::ₘ b ::ₘ rest ∧ Word (a+b) := by
  by_cases zero : z = 0
  · subst z
    obtain ⟨tail,rfl⟩ := exists_cons_of_mem hz
    rw [card_cons] at count
    obtain ⟨b,hb⟩ := card_pos_iff_exists_mem.mp (show 0 < tail.card by omega)
    obtain ⟨rest,rfl⟩ := exists_cons_of_mem hb
    exact ⟨0,b,rest,rfl,by rw [zero_add]; exact ok b (by simp)⟩
  by_cases allEven : ∀ x ∈ xs, 2 ∣ x
  · let ys := xs.map (fun x => x/2)
    have recover : ys.map (fun x => 2*x) = xs := by
      unfold ys
      rw [map_map]
      refine (map_congr (g := id) rfl ?_).trans (map_id xs)
      intro x hx
      change 2*(x/2) = x
      have := allEven x hx
      omega
    have balance : xs.sum = 2 * ys.sum := by
      calc
        xs.sum = (ys.map (fun x => 2*x)).sum := congrArg sum recover.symm
        _ = 2 * ys.sum := by simpa using (sum_map_mul_left (s := ys) (f := id) (a := (2:ℤ)))
    have hys : ∀ y ∈ ys, Word y := by
      intro y hy
      obtain ⟨x,hx,rfl⟩ := mem_map.mp hy
      exact half_word (ok x hx)
    have hsum : Word ys.sum := by
      have h := half_word total
      rwa [balance, Int.mul_ediv_cancel_left _ (by decide : (2:ℤ) ≠ 0)] at h
    have half : z/2 ∈ ys := mem_map.mpr ⟨z,hz,rfl⟩
    have dz := allEven z hz
    obtain ⟨a,b,rest,hrest,h⟩ := choose_pair ys (by simpa [ys] using count) hys hsum (z/2) half
    rw [hrest,map_cons,map_cons] at recover
    exact ⟨2*a,2*b,_,recover.symm,by rw [← mul_add]; exact double_word h⟩
  push_neg at allEven
  obtain ⟨a,ha,oa⟩ := allEven
  have wa := abs_le.mp (odd_small (ok a ha) oa)
  obtain ⟨tail,rfl⟩ := exists_cons_of_mem ha
  by_cases restEven : ∀ b ∈ tail, 2 ∣ b
  · -- A lone odd input and the odd total each have at most 53 bits.
    -- Their difference (the sum of all other terms) is even, hence fits.
    have even := dvd_sum restEven
    rw [sum_cons] at total
    have wt := abs_le.mp (odd_small total (by omega))
    have remaining : Word tail.sum :=
      ⟨tail.sum/2,1,abs_le.mpr (by omega),by rw [pow_one]; omega⟩
    rw [card_cons] at count
    obtain ⟨x,hx⟩ := card_pos_iff_exists_mem.mp (show 0 < tail.card by omega)
    by_cases last : tail.card = 1
    · obtain ⟨b,rfl⟩ := card_eq_one.mp last
      exact ⟨a,b,0,rfl,by simpa using total⟩
    obtain ⟨b,c,rest,hr,h⟩ :=
      choose_pair tail (by omega) (fun y hy => ok y (by simp [hy])) remaining x hx
    refine ⟨b,c,a ::ₘ rest,?_,h⟩
    rw [hr,cons_swap a b,cons_swap a c]
  · -- Two odd words have an even sum, with at most one extra bit.
    push_neg at restEven
    obtain ⟨b,hb,ob⟩ := restEven
    have wb := abs_le.mp (odd_small (ok b (by simp [hb])) ob)
    obtain ⟨rest,rfl⟩ := exists_cons_of_mem hb
    exact ⟨a,b,rest,rfl,(a+b)/2,1,abs_le.mpr (by omega),by rw [pow_one]; omega⟩
termination_by (xs.card,z.natAbs)
decreasing_by
  · rw [card_map]
    apply Prod.Lex.right
    omega
  · apply Prod.Lex.left
    simp_all only [card_cons]
    omega

/-- Two terms can be combined exactly whenever every signed term and the
total are representable, provided there are at least two terms. -/
theorem pair_exists (xs : Multiset ℤ) (count : 2 ≤ xs.card)
    (ok : ∀ x ∈ xs, Word x) (total : Word xs.sum) :
    ∃ a b rest, xs = a ::ₘ b ::ₘ rest ∧ Word (a+b) := by
  obtain ⟨a,ha⟩ := card_pos_iff_exists_mem.mp (show 0 < xs.card by omega)
  exact choose_pair xs count ok total a ha

/-- Choose the next two debits freely. Every input and every intermediate
sum in this plan must be one word on the original tick grid. -/
inductive Exact : Multiset ℤ → Prop
  | empty : Exact 0
  | single {x} (hx : Word x) : Exact {x}
  | join {a b rest} (ha : Word a) (hb : Word b) (pair : Word (a+b))
      (tail : Exact ((a+b) ::ₘ rest)) : Exact (a ::ₘ b ::ₘ rest)

/-- A representable total suffices for a tree of exact binary additions.
The multiset retains repeated debits, including equal shares. -/
theorem plan (xs : Multiset ℤ) (ok : ∀ x ∈ xs, Word x)
    (total : Word xs.sum) : Exact xs := by
  by_cases zero : xs.card = 0
  · rw [card_eq_zero.mp zero]
    exact .empty
  by_cases one : xs.card = 1
  · obtain ⟨a,rfl⟩ := card_eq_one.mp one
    exact .single (ok a (by simp))
  obtain ⟨a,b,rest,rfl,h⟩ := pair_exists xs (by omega) ok total
  have ha := ok a (by simp)
  have hb := ok b (by simp)
  refine .join ha hb h (plan ((a+b) ::ₘ rest) ?_ ?_)
  · intro y hy
    rcases mem_cons.mp hy with rfl | hm
    · exact h
    · exact ok y (by simp [hm])
  · simpa only [sum_cons,add_assoc] using total
termination_by xs.card
decreasing_by
  simp_all only [card_cons]
  omega

/-- The reduction actually posts signed changes. Any two can be selected
at each step, with rounding after each addition. -/
inductive Accumulates (op : Arithmetic) : Multiset ℤ → ℤ → Prop
  | empty : Accumulates op 0 0
  | single {x} (hx : Word x) : Accumulates op {x} x
  | join {x y rest v} (hx : Word x) (hy : Word y)
      (tail : Accumulates op (op.round (x+y) ::ₘ rest) v) :
      Accumulates op (x ::ₘ y ::ₘ rest) v

private theorem output_word {op : Arithmetic} {xs : Multiset ℤ} {v : ℤ}
    (run : Accumulates op xs v) : Word v := by
  induction run with
  | empty => exact small (by norm_num)
  | single hx => exact hx
  | join _ _ _ ih => exact ih

/-- An exact plan works on the negated postings, for every nearest
rounding rule. No assumption about how it breaks ties is needed. -/
theorem post (op : Arithmetic) {xs : Multiset ℤ} (h : Exact xs) :
    Accumulates op (xs.map fun x => -x) (-xs.sum) := by
  induction h with
  | empty => simpa using Accumulates.empty (op := op)
  | single hx => simpa using Accumulates.single (op := op) (opposite hx)
  | join ha hb pair _ ih =>
    rw [map_cons,map_cons,sum_cons,sum_cons,← add_assoc]
    apply Accumulates.join (opposite ha) (opposite hb)
    rw [← neg_add,round_word op (opposite pair)]
    rwa [map_cons,sum_cons] at ih

/-- With exact signed debits and a target strictly between zero and
half stock, some one-word pairing can recover the target if and only if
the total debit is representable. -/
theorem return_iff (op : Arithmetic) {s h : ℤ} (hs : Word s) (hh : Word h)
    (half : s = 2*h) (xs : Multiset ℤ) (ok : ∀ x ∈ xs, Word x)
    (pos : 0 < s - xs.sum) (low : s - xs.sum < h) :
    (∃ v, Accumulates op (xs.map fun x => -x) v ∧ op.round (s+v) = s-xs.sum) ↔
      Word xs.sum := by
  constructor
  · rintro ⟨v,run,hit⟩
    have hw := opposite (output_word run)
    have must := RoundedReturns.unique_debit op hs hh half pos low hw
    rw [sub_neg_eq_add,sub_sub_cancel] at must
    exact (must.mp hit) ▸ hw
  · intro total
    refine ⟨_,post op (plan xs ok total),?_⟩
    have must := RoundedReturns.unique_debit op hs hh half pos low total
    rw [← sub_eq_add_neg]
    exact must.mpr (sub_sub_cancel s xs.sum).symm

end CellsProofs.Tissue.DebitPairing
