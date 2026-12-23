import CellsProofs.Tissue.MovingPortInventory
import CellsProofs.Chemistry.GardCache

/-! # Field dates and compensated restaging (D540)

A field tick has span fl((k + 1)dt) − fl(k dt), supplied as a positive real.
The clock below consumes a full substep (twice the half-step duration).
It records completed ticks, elapsed time and the number of deposits. Validity
of the rest of the solver is a separate condition. -/

namespace CellsProofs.Tissue.FieldClock

noncomputable section

structure Clock where
  count : ℕ
  elapsed : ℝ
  deposits : ℕ

/-- One accepted time update or a refused duration. K is the exchange stride. -/
def advance (span tol : ℝ) (K : ℕ) (c : Clock) (d : ℝ) : Option Clock :=
  if 0 < K ∧ 0 < d ∧ 0 ≤ c.elapsed ∧ c.elapsed < span ∧ c.elapsed + d ≤ span + tol then
    if span - tol ≤ c.elapsed + d then
      some ⟨c.count + 1, 0, c.deposits + (if (c.count + 1) % K = 0 then 1 else 0)⟩
    else some ⟨c.count, c.elapsed + d, c.deposits⟩
  else none

def run (span tol : ℝ) (K k b : ℕ) (d : ℕ → ℝ) : ℕ → Option Clock
  | 0 => some ⟨k, 0, b⟩
  | n + 1 => (run span tol K k b d n).bind fun c => advance span tol K c (d n)

def elapsed (d : ℕ → ℝ) (n : ℕ) : ℝ := ∑ i ∈ Finset.range n, d i

/-- A legitimate interior event must lie outside the field end band.
The scheduler's exclusion band must dominate the field tolerance. -/
theorem event_margin {span guard tol t : ℝ} (h : tol ≤ guard) (ht : t < span)
    (admitted : ¬ |t - span| ≤ guard) : t < span - tol := by
  rw [abs_of_neg (sub_neg.mpr ht)] at admitted
  linarith

variable {span tol : ℝ} {K k b n : ℕ} {d : ℕ → ℝ}

/-- No exchange or tick count change on any strictly interior prefix, even on the
last tick of a stride. Positive elapsed time also prevents another latch. -/
theorem interior (hK : 0 < K) (ht : 0 ≤ tol)
    (hp : ∀ i < n, 0 < d i ∧ elapsed d (i + 1) < span - tol) :
    run span tol K k b d n = some ⟨k, elapsed d n, b⟩ := by
  induction n with
  | zero => simp [run, elapsed]
  | succ n ih =>
    have h := hp n (Nat.lt_succ_self n)
    have he : 0 ≤ elapsed d n :=
      Finset.sum_nonneg fun i hi => (hp i (Nat.lt_succ_of_lt (Finset.mem_range.mp hi))).1.le
    have hs : elapsed d (n + 1) = elapsed d n + d n := Finset.sum_range_succ d n
    rw [run, ih (fun i hi => hp i (Nat.lt_succ_of_lt hi)), hs]
    simp only [Option.bind, advance]
    have ok : 0 < K ∧ 0 < d n ∧ 0 ≤ elapsed d n ∧ elapsed d n < span ∧
        elapsed d n + d n ≤ span + tol := ⟨hK, h.1, he, by linarith, by linarith⟩
    have mid : elapsed d n + d n < span - tol := hs ▸ h.2
    rw [if_pos ok, if_neg (not_le.mpr mid)]

/-- A reversal at an interior split cannot re-sample the port, including
on a tick whose index alone would allow a fresh sample. -/
theorem no_relatch (hK : 0 < K) (ht : 0 ≤ tol)
    (hp : ∀ i < n + 1, 0 < d i ∧ elapsed d (i + 1) < span - tol)
    (c : Clock) (hc : run span tol K k b d (n + 1) = some c) :
    ¬ (c.elapsed = 0 ∧ c.count % K = 0) := by
  rw [interior hK ht hp] at hc
  cases hc
  have he : 0 ≤ elapsed d n :=
    Finset.sum_nonneg fun i hi => (hp i (Nat.lt_succ_of_lt (Finset.mem_range.mp hi))).1.le
  have hpos : 0 < elapsed d (n + 1) := by
    rw [elapsed, Finset.sum_range_succ]
    exact add_pos_of_nonneg_of_pos he (hp n (Nat.lt_succ_self n)).1
  exact fun h => hpos.ne' h.1

/-- A split tick crosses the date once. Depositing depends only on the
original count and stride, regardless of the number of interior reversals. -/
theorem complete (ht : 0 ≤ tol) (hs : 0 < span) (hK : 0 < K)
    (hp : ∀ i < n, 0 < d i ∧ elapsed d (i + 1) < span - tol)
    (hd : 0 < d n) (hf : |elapsed d (n + 1) - span| ≤ tol) :
    run span tol K k b d (n + 1) =
      some ⟨k + 1, 0, b + (if (k + 1) % K = 0 then 1 else 0)⟩ := by
  have he : 0 ≤ elapsed d n := Finset.sum_nonneg fun i hi => (hp i (Finset.mem_range.mp hi)).1.le
  have hi : elapsed d n < span := by
    cases n with
    | zero => simpa [elapsed] using hs
    | succ n => exact lt_of_lt_of_le (hp n (Nat.lt_succ_self n)).2 (sub_le_self _ ht)
  have hsum : elapsed d (n + 1) = elapsed d n + d n := Finset.sum_range_succ d n
  rw [hsum, abs_le] at hf
  rw [run, interior hK ht hp]
  simp only [Option.bind, advance]
  have ok : 0 < K ∧ 0 < d n ∧ 0 ≤ elapsed d n ∧ elapsed d n < span ∧
      elapsed d n + d n ≤ span + tol := ⟨hK, hd, he, hi, by linarith⟩
  have last : span - tol ≤ elapsed d n + d n := by linarith
  rw [if_pos ok, if_pos last]

/-- Signed transfers over the substeps telescope. Replacing the interval
debit by the sum of successive *cumulative* pending readings is invalid. -/
theorem split_inventory {P V : Type*} [Fintype P] [Fintype V] (bulk : ℝ)
    (grid : V → ℝ) (live : ℕ → P → ℝ) (n : ℕ) :
    MovingPortInventory.inventory
      (bulk + ∑ p, ∑ i ∈ Finset.range n, (live i p - live (i + 1) p))
      grid (live 0) (live n) = MovingPortInventory.inventory bulk grid (live 0) (live 0) := by
  have h (p : P) : (∑ i ∈ Finset.range n, (live i p - live (i + 1) p)) =
      live 0 p - live n p := Finset.sum_range_sub' (fun i => live i p) n
  simp_rw [h]
  simpa only [sub_sub_cancel] using MovingPortInventory.pending_balance bulk grid (live 0)
    (fun p => live 0 p - live n p)

end

/- Each stored slot increment and both ledger words are expressed in units
of a common binary quantum. Reuse the finite TwoSum contract. Its exponent
and low-word preservation assumptions must be checked on the backend. -/
open CellsProofs.Chemistry.GardCache (Arithmetic Word round_word)

def value (a : ℤ × ℤ) : ℤ := a.1 + a.2

/-- The two rounded additions inside compensated_sum.pair_add. -/
def combine (op : Arithmetic) (a b : ℤ × ℤ) : ℤ × ℤ :=
  let se := op.twoSum a.1 b.1
  op.twoSum se.1 (op.round (op.round (a.2 + b.2) + se.2))

def carryError (op : Arithmetic) (a b : ℤ × ℤ) : ℤ :=
  let low := a.2 + b.2
  let e := (op.twoSum a.1 b.1).2
  (op.round low - low) + (op.round (op.round low + e) - (op.round low + e))

theorem combine_error (op : Arithmetic) (a b : ℤ × ℤ) (ha : Word a.1) (hb : Word b.1) :
    value (combine op a b) = value a + value b + carryError op a b := by
  simp only [combine, carryError, value, op.twoSum_spec _ _ ha hb,
    op.twoSum_spec _ _ (op.represented _) (op.represented _)]
  ring

theorem exact_carry (op : Arithmetic) (a b : ℤ × ℤ) (hl : Word (a.2 + b.2))
    (he : Word (a.2 + b.2 + (op.twoSum a.1 b.1).2)) :
    carryError op a b = 0 := by
  simp only [carryError, round_word op hl, round_word op he, sub_self, add_zero]

/-- For each interval use the actual stored slot values before restaging,
immediately after it and just before the next restage. The last interval
may still be pending. Only rounding of the low-word additions remains. -/
theorem debit_error (op : Arithmetic) (slot latched : ℕ → ℤ) (ledger : ℕ → ℤ × ℤ) (n : ℕ)
    (hw : ∀ i < n, Word (ledger i).1 ∧ Word (latched i) ∧ Word (-slot i))
    (hr : ∀ i < n, ledger (i + 1) = combine op (ledger i) (op.twoSum (latched i) (-slot i))) :
    value (ledger n) - value (ledger 0) - (slot n - slot 0) -
      (∑ i ∈ Finset.range n, (latched i - slot (i + 1))) =
      ∑ i ∈ Finset.range n, carryError op (ledger i) (op.twoSum (latched i) (-slot i)) := by
  rw [← Finset.sum_range_sub (fun i => value (ledger i)) n, ← Finset.sum_range_sub slot n,
    ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i hi => ?_
  have hin := Finset.mem_range.mp hi
  obtain ⟨ha, hl, hs⟩ := hw i hin
  have ht := op.twoSum_spec _ _ hl hs
  have hb : Word (op.twoSum (latched i) (-slot i)).1 := by
    rw [ht]
    exact op.represented _
  rw [hr i hin, combine_error op _ _ ha hb, ht]
  simp only [value]
  ring

/-- The absolute error of the recovered debit is bounded by the total
absolute carry error, even when successive restages have opposite signs. -/
theorem debit_bound (op : Arithmetic) (slot latched : ℕ → ℤ) (ledger : ℕ → ℤ × ℤ) (n : ℕ)
    (hw : ∀ i < n, Word (ledger i).1 ∧ Word (latched i) ∧ Word (-slot i))
    (hr : ∀ i < n, ledger (i + 1) = combine op (ledger i) (op.twoSum (latched i) (-slot i))) :
    |value (ledger n) - value (ledger 0) - (slot n - slot 0) -
      (∑ i ∈ Finset.range n, (latched i - slot (i + 1)))| ≤
      ∑ i ∈ Finset.range n, |carryError op (ledger i) (op.twoSum (latched i) (-slot i))| := by
  rw [debit_error op slot latched ledger n hw hr]
  exact Finset.abs_sum_le_sum_abs _ _

/-- Losing only the compensation at a restart changes the recovered debit
by its negative, even if the rounded high word did not change. -/
theorem lost_word (a : ℤ × ℤ) (slotChange : ℤ) :
    (value (a.1, 0) - slotChange) - (value a - slotChange) = -a.2 := by
  simp only [value]
  ring

end CellsProofs.Tissue.FieldClock
