import CellsProofs.Tissue.RoundedReturns

/-! # When can regrouping the debits recover a voxel exactly?

Use integer ticks on a common binary grid. Each input is a nonnegative
representable debit, and the scatter adds its negative. A pairing may choose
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

/-- For an exact large total either all ticks can be halved, or two odd
terms can be paired. Their sum is even and uses at most one extra bit. -/
theorem pair_exists (xs : Multiset ℤ) (card : 2 ≤ xs.card)
    (ok : ∀ x ∈ xs, 0 ≤ x ∧ Word x) (total : Word xs.sum) :
    ∃ a b rest, xs = a ::ₘ b ::ₘ rest ∧ Word (a+b) := by
  by_cases short : xs.sum ≤ 2^53
  · obtain ⟨a,ha⟩ := card_pos_iff_exists_mem.mp (show 0 < xs.card by omega)
    obtain ⟨tail,rfl⟩ := exists_cons_of_mem ha
    rw [card_cons] at card
    obtain ⟨b,hb⟩ := card_pos_iff_exists_mem.mp (show 0 < tail.card by omega)
    obtain ⟨rest,rfl⟩ := exists_cons_of_mem hb
    have ha' := (ok a (by simp)).1
    have hb' := (ok b (by simp)).1
    have hr : 0 ≤ rest.sum := sum_nonneg fun x hx => (ok x (by simp [hx])).1
    rw [sum_cons,sum_cons] at short
    exact ⟨a,b,rest,rfl,small (abs_le.mpr (by omega))⟩
  have even : 2 ∣ xs.sum := by
    by_contra h
    have := abs_le.mp (odd_small total h)
    omega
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
    have hys : ∀ y ∈ ys, 0 ≤ y ∧ Word y := by
      intro y hy
      obtain ⟨x,hx,rfl⟩ := mem_map.mp hy
      obtain ⟨hn,hw⟩ := ok x hx
      exact ⟨by omega, half_word hw⟩
    have hsum : Word ys.sum := by
      have h := half_word total
      rwa [balance, Int.mul_ediv_cancel_left _ (by decide : (2:ℤ) ≠ 0)] at h
    obtain ⟨a,b,rest,hrest,h⟩ := pair_exists ys (by simpa [ys] using card) hys hsum
    rw [hrest,map_cons,map_cons] at recover
    exact ⟨2*a,2*b,_,recover.symm,by rw [← mul_add]; exact double_word h⟩
  · push_neg at allEven
    obtain ⟨a,ha,oa⟩ := allEven
    have wa := odd_small (ok a ha).2 oa
    obtain ⟨tail,rfl⟩ := exists_cons_of_mem ha
    rw [sum_cons] at even
    have oddTail : ¬ ∀ b ∈ tail, 2 ∣ b := fun all => by
      have := dvd_sum all
      omega
    push_neg at oddTail
    obtain ⟨b,hb,ob⟩ := oddTail
    have wb := odd_small (ok b (by simp [hb])).2 ob
    obtain ⟨rest,rfl⟩ := exists_cons_of_mem hb
    refine ⟨a,b,rest,rfl,(a+b)/2,1,?_,?_⟩
    · rw [abs_le] at wa wb ⊢
      omega
    · rw [pow_one]
      omega
termination_by xs.sum.toNat
decreasing_by
  change ys.sum.toNat < xs.sum.toNat
  omega

/-- Choose the next two debits freely. Every input and every intermediate
sum in this plan must be one word on the original tick grid. -/
inductive Exact : Multiset ℤ → Prop
  | empty : Exact 0
  | single {x} (hx : Word x) : Exact {x}
  | join {a b rest} (ha : Word a) (hb : Word b) (pair : Word (a+b))
      (tail : Exact ((a+b) ::ₘ rest)) : Exact (a ::ₘ b ::ₘ rest)

/-- A representable total suffices for a tree of exact binary additions.
The multiset retains repeated debits, including equal shares. -/
theorem plan (xs : Multiset ℤ) (ok : ∀ x ∈ xs, 0 ≤ x ∧ Word x)
    (total : Word xs.sum) : Exact xs := by
  by_cases zero : xs.card = 0
  · rw [card_eq_zero.mp zero]
    exact .empty
  by_cases one : xs.card = 1
  · obtain ⟨a,rfl⟩ := card_eq_one.mp one
    exact .single (ok a (by simp)).2
  obtain ⟨a,b,rest,rfl,h⟩ := pair_exists xs (by omega) ok total
  have ha := ok a (by simp)
  have hb := ok b (by simp)
  refine .join ha.2 hb.2 h (plan ((a+b) ::ₘ rest) ?_ ?_)
  · intro y hy
    rcases mem_cons.mp hy with rfl | hm
    · exact ⟨add_nonneg ha.1 hb.1,h⟩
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

/-- An exact plan works on the actual negative postings, for every nearest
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

/-- With exact nonnegative debits and a target strictly between zero and
half stock, some one-word pairing can recover the target if and only if
the total debit is representable. -/
theorem return_iff (op : Arithmetic) {s h : ℤ} (hs : Word s) (hh : Word h)
    (half : s = 2*h) (xs : Multiset ℤ) (ok : ∀ x ∈ xs, 0 ≤ x ∧ Word x)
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
