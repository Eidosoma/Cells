import CellsProofs.Tissue.PeriodicContact

/-! # Certifying a strict offer at a periodic contact

Use a short-lag debit in µM, after converting all earlier contributions
to concentration. The caller supplies an enclosure of that debit.
The comparison is strict. A zero offer goes with the refusals.

The last results specialize to the stationary unit box. Bounds on the
integral and the particular binary64 kernel values are separate numerical
inputs. We make no convergence assumption about quadrature order alone.
-/

namespace CellsProofs.Tissue.PeriodicOffer
open CellsProofs.Tissue.PeriodicContact Filter
open scoped Topology
noncomputable section

/-- The offer before the short lags equals the debit at the sign boundary.
Here c already excludes the old local history. I includes p once. -/
theorem subtract_short (V c I p s : ℝ) :
    peerOffer V (c - s) I p = peerOffer V c I p - s := by
  unfold peerOffer
  ring

/-- The production comparison can use a volume-scaled numerator. -/
theorem debit_below_cut {V : ℝ} (hV : 0 < V) (c I p s : ℝ) :
    s < peerOffer V c I p ↔ 2 * I + p < 2 * (c - s) * V := by
  rw [← sub_pos, ← subtract_short, peer_offer_pos hV]

/-- For a debit between lo and hi, return a verdict only if the whole
interval gives that verdict. The precondition lo ≤ hi is explicit below. -/
def classify (cut lo hi : ℝ) : Option Bool :=
  if hi < cut then some true else if cut ≤ lo then some false else none

/-- The upper endpoint is the worst possible debit for acceptance. -/
theorem accept_iff {cut lo hi : ℝ} (ordered : lo ≤ hi) :
    classify cut lo hi = some true ↔ ∀ s ∈ Set.Icc lo hi, 0 < cut - s := by
  constructor
  · intro h s hs
    by_cases hhi : hi < cut
    · exact sub_pos.mpr (hs.2.trans_lt hhi)
    · simp [classify, hhi] at h
  · intro h
    exact if_pos (sub_pos.mp (h hi ⟨ordered, le_rfl⟩))

/-- A debit exactly at the cutoff already suffices for refusal. -/
theorem refuse_iff {cut lo hi : ℝ} (ordered : lo ≤ hi) :
    classify cut lo hi = some false ↔ ∀ s ∈ Set.Icc lo hi, cut - s ≤ 0 := by
  constructor
  · intro h s hs
    have hc : cut ≤ lo := by
      by_contra h'
      simp [classify, h'] at h
    exact sub_nonpos.mpr (hc.trans hs.1)
  · intro h
    have hc := sub_nonpos.mp (h lo ⟨le_rfl, ordered⟩)
    simp [classify, not_lt.mpr (hc.trans ordered), hc]

/-- These endpoints give opposite decisions. A decision based on the
enclosure alone cannot be correct for both possible debits. -/
theorem refine_iff (cut lo hi : ℝ) :
    classify cut lo hi = none ↔ 0 < cut - lo ∧ cut - hi ≤ 0 := by
  simp only [classify, sub_pos, sub_nonpos]
  split_ifs <;> simp_all [not_lt, not_le]

/-- A nested, nonempty enclosure cannot change a certified verdict. -/
theorem consistent {cut lo hi lo' hi' : ℝ} (l : lo ≤ lo') (r : hi' ≤ hi)
    (ne : lo' ≤ hi') {b : Bool} (h : classify cut lo hi = some b) :
    classify cut lo' hi' = some b := by
  have sub : Set.Icc lo' hi' ⊆ Set.Icc lo hi := Set.Icc_subset_Icc l r
  have old := l.trans (ne.trans r)
  cases b
  · exact (refuse_iff ne).mpr fun s hs => (refuse_iff old).mp h s (sub hs)
  · exact (accept_iff ne).mpr fun s hs => (accept_iff old).mp h s (sub hs)

/-- An absolute error bound supplies an enclosure without treating a
difference between successive approximations as an error estimate. -/
theorem debit_interval {debit estimate ε : ℝ} (h : |debit - estimate| ≤ ε) :
    debit ∈ Set.Icc (estimate - ε) (estimate + ε) := by
  obtain ⟨l, u⟩ := abs_le.mp h
  constructor <;> linarith

/-- With symmetric absolute error ε > 0, an estimate at +ε still needs
refinement, whereas one at −ε certifies a nonpositive offer. At ε = 0
the interval is a singleton and the exact verdict is always returned. -/
theorem margin (cut estimate ε : ℝ) :
    classify cut (estimate - ε) (estimate + ε) =
      if ε < cut - estimate then some true
      else if cut - estimate ≤ -ε then some false else none := by
  have a : estimate + ε < cut ↔ ε < cut - estimate := by constructor <;> intro <;> linarith
  have b : cut ≤ estimate - ε ↔ cut - estimate ≤ -ε := by constructor <;> intro <;> linarith
  simp only [classify, a, b]

/-- If a computed residual also rounds, include that error. The two
input bounds are in concentration units and need no independence. -/
theorem residual_bound {cut s q y ε η : ℝ} (lag : |s - q| ≤ ε)
    (arithmetic : |y - (cut - q)| ≤ η) : |(cut - s) - y| ≤ ε + η := by
  obtain ⟨l, u⟩ := abs_le.mp lag
  obtain ⟨a, b⟩ := abs_le.mp arithmetic
  exact abs_le.mpr (by constructor <;> linarith)

/-- Refinement eventually decides either strict side if both endpoints
converge to the true debit. At equality a straddling sequence may never
certify a refusal. -/
theorem eventual_verdict {lo hi : ℕ → ℝ} {cut s : ℝ}
    (cl : Tendsto lo atTop (𝓝 s)) (ch : Tendsto hi atTop (𝓝 s))
    (ordered : ∀ n, lo n ≤ hi n) (away : cut ≠ s) :
    ∀ᶠ n in atTop, classify cut (lo n) (hi n) =
      some (if s < cut then true else false) := by
  rcases lt_or_gt_of_ne away with h | h
  · filter_upwards [(tendsto_order.mp cl).1 cut h] with n hn
    simp [classify, not_lt.mpr (hn.le.trans (ordered n)), hn.le, not_lt.mpr h.le]
  · filter_upwards [(tendsto_order.mp ch).2 cut h] with n hn
    simp [classify, h, hn]

/-- A stored value y can be used directly when its entire uncertainty
interval is on one side of zero. The lower test is strict. -/
theorem certified_sign {cut s q y ε η : ℝ} (lag : |s - q| ≤ ε)
    (arithmetic : |y - (cut - q)| ≤ η) :
    (ε + η < y → 0 < cut - s) ∧ (y ≤ -(ε + η) → cut - s ≤ 0) := by
  obtain ⟨l, u⟩ := abs_le.mp (residual_bound lag arithmetic)
  constructor <;> intro <;> linarith

/-- Every integer comparison has the same truth value throughout the
half-open interval (m,m+1]. Equality at the upper end refuses m+1. -/
theorem integer_cut {r : ℝ} {m : ℕ} (lower : (m : ℝ) < r) (upper : r ≤ m + 1)
    (j : ℕ) : (j : ℝ) < r ↔ j ≤ m := by
  constructor
  · intro hj
    have hn : (j : ℝ) < ((m + 1 : ℕ) : ℝ) := by
      push_cast
      exact hj.trans_le upper
    exact Nat.lt_succ_iff.mp (Nat.cast_lt.mp hn)
  · intro hj
    exact (Nat.cast_le.mpr hj).trans_lt lower

/-- One tick is 2⁻⁵⁶ zmol. In a unit box this contributes 2⁻⁵⁶ µM.
One downward background step is eight ticks. The old local withdrawal
is 1/8 − 2⁻⁵⁵ zmol. The peer has no uptake in the last interval. -/
def unitOffer (s : ℝ) (n k : ℕ) : ℝ :=
  peerOffer 1 (2427774404183945 / 2^52 - n / 2^53 - (1/8 - 1/2^55) - s)
    (k / 2^56) 0

theorem unit_ticks (s : ℝ) (n k : ℕ) :
    0 < unitOffer s n k ↔ ((8 * n + k : ℕ) : ℝ) < 29837191212202130 - 2^56*s := by
  unfold unitOffer peerOffer
  push_cast
  constructor <;> intro <;> linarith

/-- Both high-resolution rational enclosures fit within this decimal bracket.
This theorem is conditional on that input, including for the two cases
where all three measured quadrature orders refused a positive offer. -/
theorem stationary_cut {s : ℝ}
    (hs : s ∈ Set.Icc 0.414074208424125354 0.414074208424125355) (n k : ℕ) :
    0 < unitOffer s n k ↔ 8*n + k ≤ 145 := by
  rw [unit_ticks]
  apply integer_cut
  · norm_num
    linarith only [hs.2]
  · norm_num
    linarith only [hs.1]

/-- This particular rounded debit leaves exactly 146 ticks. The equality
case refuses. This agreement depends on the integer grid. -/
theorem rounded_cut (n k : ℕ) :
    0 < unitOffer (29837191212201984 / 2^56) n k ↔ 8*n + k ≤ 145 := by
  rw [unit_ticks]
  apply integer_cut <;> norm_num

/-- The smallest of the three observed debit words leaves 142 ticks.
All three orders therefore refuse at n=18, k=0 or 1 even though the
enclosed offer is positive. -/
theorem common_refusal {s q : ℝ}
    (hs : s ∈ Set.Icc 0.414074208424125354 0.414074208424125355)
    (hq : 29837191212201988 / 2^56 ≤ q) {k : ℕ} (hk : k ≤ 1) :
    0 < unitOffer s 18 k ∧ unitOffer q 18 k ≤ 0 := by
  constructor
  · rw [stationary_cut hs]
    exact Nat.add_le_add_left hk 144
  · rw [← not_lt, unit_ticks]
    push_cast
    linarith only [hq, Nat.cast_nonneg (α := ℝ) k]

/-- At the observed scale [1/4,1/2), adjacent binary64 words are four
ticks apart. The interval is strictly within half a spacing of one
specified lattice point, ruling out a rounding tie. -/
theorem nearest_word {s : ℝ}
    (hs : s ∈ Set.Icc 0.414074208424125354 0.414074208424125355) (j : ℕ) :
    |s - 4*(j : ℝ)/2^56| ≤ 2 / 2^56 ↔ j = 7459297803050496 := by
  constructor
  · intro h
    obtain ⟨l, u⟩ := abs_le.mp h
    have a : (7459297803050495 : ℝ) < j := by linarith only [hs.1, u]
    have b : (j : ℝ) < 7459297803050497 := by linarith only [hs.2, l]
    norm_cast at a b
    exact le_antisymm (Nat.le_of_lt_succ b) a
  · rintro rfl
    norm_num
    rw [abs_le]
    constructor <;> linarith only [hs.1, hs.2]

/-- Rounding only the debit to that nearest word preserves the strict
decision for all integral background and peer shifts on this grid. -/
theorem nearest_sign {s : ℝ}
    (hs : s ∈ Set.Icc 0.414074208424125354 0.414074208424125355) {j : ℕ}
    (close : |s - 4*(j : ℝ)/2^56| ≤ 2 / 2^56) (n k : ℕ) :
    0 < unitOffer (4*(j : ℝ)/2^56) n k ↔ 0 < unitOffer s n k := by
  rw [(nearest_word hs j).mp close, stationary_cut hs]
  convert rounded_cut n k using 2
  norm_num

/-- Express a debit s ≥ 0 in tick units. Two neighboring cutoffs suffice
to test all natural-number cutoffs for a fixed estimate q. At the lower
one the offer must be refused. At the upper it must be accepted. -/
theorem adjacent_tests {s : ℝ} (hs : 0 ≤ s) (q : ℝ) :
    (∀ n : ℕ, (s < n ↔ q < n)) ↔
      (⌊s⌋₊ : ℝ) ≤ q ∧ q < ((⌊s⌋₊ + 1 : ℕ) : ℝ) := by
  constructor
  · intro h
    exact ⟨le_of_not_gt (fun a => (not_lt.mpr (Nat.floor_le hs)) ((h _).mpr a)),
      (h _).mp ((Nat.floor_lt hs).mp (Nat.lt_succ_self _))⟩
  · rintro ⟨lo, hi⟩ n
    rw [← Nat.floor_lt hs]
    constructor
    · intro hn
      exact hi.trans_le (Nat.cast_le.mpr hn)
    · intro hq
      exact Nat.cast_lt.mp (lo.trans_lt hq)

/-- A rounded debit can change a decision even under exact subtraction.
The relevant condition on a nonnegative estimate is its floor on the
cutoff grid. Proximity alone does not imply this condition. -/
theorem same_floor {s q : ℝ} (hs : 0 ≤ s) (hq : 0 ≤ q) :
    (∀ n : ℕ, (s < n ↔ q < n)) ↔ ⌊s⌋₊ = ⌊q⌋₊ := by
  rw [adjacent_tests hs, ← Nat.le_floor_iff hq, ← Nat.floor_lt hq,
    Nat.lt_succ_iff, le_antisymm_iff]

/-- For a coarser grid of debit words, a word compatible with both
decisions exists exactly when its spacing divides the floor of the
true debit. In the interval [1/4,1/2) µM, binary64 spacing is four
of the 2⁻⁵⁶ µM ticks used in the replay. -/
theorem coarse_word {s : ℝ} (hs : 0 ≤ s) (spacing : ℕ) :
    (∃ j : ℕ, ∀ n : ℕ, (s < n ↔ ((spacing * j : ℕ) : ℝ) < n)) ↔ spacing ∣ ⌊s⌋₊ := by
  simp_rw [same_floor hs (Nat.cast_nonneg _), Nat.floor_natCast]
  rfl

/-- The 16 ms test has a common background. Old peer totals differing
by one tick give cutoffs m and m+1. The observed 80/24 word (m-1)
is within half a word of every debit in the independent interval, but
admits both offers. No other multiple of four settles both correctly. -/
theorem sixteen_ms {s : ℝ}
    (hs : s ∈ Set.Icc 0.419932783689512164075866 0.419932783689512164076338) :
    let m : ℕ := 30259346050315873
    let q : ℝ := 30259346050315872
    let d : ℝ := 2^56*s
    let cutoff (k : ℕ) : ℝ := 2^56 * peerOffer 1
      (1227079540783027/2^51 - (1/8 - 8/2^56)) (k / 2^56) 0
    cutoff 7 = m ∧ cutoff 6 = ((m+1 : ℕ) : ℝ) ∧
    q < cutoff 7 ∧ cutoff 7 < d ∧ d < cutoff 6 ∧ |d - q| < 2 ∧
    ¬ ∃ j : ℕ, cutoff 7 ≤ 4 * (j : ℝ) ∧ 4 * (j : ℝ) < cutoff 6 := by
  dsimp only [peerOffer]
  refine ⟨by norm_num, by norm_num, by norm_num, ?_, ?_, ?_, ?_⟩
  · norm_num
    linarith only [hs.1]
  · norm_num
    linarith only [hs.2]
  · rw [abs_lt]
    constructor <;> linarith only [hs.1, hs.2]
  · rintro ⟨j, a, b⟩
    have l : (7564836512578968 : ℝ) < j := by norm_num at a; linarith only [a]
    have r : (j : ℝ) < 7564836512578969 := by norm_num at b; linarith only [b]
    norm_cast at l r
    exact (not_lt_of_ge (Nat.succ_le_of_lt l)) r

/-- The independent image estimate at 16 ms, split into its high word
and the residual rounded separately. In ticks, comparing the low word
against the remaining cutoff preserves every decision for this input.
The subtraction in this statement is exact. -/
theorem sixteen_split {s : ℝ}
    (hs : s ∈ Set.Icc 0.419932783689512164075866 0.419932783689512164076338)
    (n : ℕ) :
    2^56*s < n ↔ (2974949119668827 / 2^107 : ℝ) * 2^56 < (n : ℝ) - 30259346050315872 := by
  have hp : 0 ≤ 2^56*s := by linarith only [hs.1]
  have hm : ⌊2^56*s⌋₊ = 30259346050315873 := by
    rw [Nat.floor_eq_iff hp]
    norm_num
    constructor <;> linarith only [hs.1, hs.2]
  rw [lt_sub_iff_add_lt]
  apply (adjacent_tests hp _).mpr _ n
  rw [hm]
  norm_num

/-- Work in 2⁻⁵⁶ µM ticks. The argument of rnd is an exact difference
in these units and the result is a rounded word in the same units.
Background is 8b, the high debit word is 4j, old history is 2^53−8
and k is the peer uptake. The last subtraction is a comparison with
the stored remainder, so that the two debit words are never added. -/
def remaining (rnd : ℝ → ℝ) (b j : ℤ) (k : ℕ) : ℝ :=
  rnd (rnd (rnd (8*(b : ℝ) - 4*(j : ℝ)) - (2^53-8)) - k)

/-- No rounding error is incurred in these three subtractions if rnd
fixes exactly representable integer multiples of one and four ticks.
The bound permits both neighboring cutoffs and the wider controls. -/
theorem remaining_exact (rnd : ℝ → ℝ)
    (fixed : ∀ i : ℤ, |i| ≤ 2^53 → rnd i = i ∧ rnd (4*i) = 4*i)
    (b j : ℤ) (k n : ℕ) (hk : k ≤ 7)
    (bg : 8*b = 2^53-8 + (n : ℤ) + k) (small : |(n : ℤ) - 4*j| ≤ 2^37) :
    remaining rnd b j k = (n : ℝ) - 4*j := by
  have hb : |2*b-j| ≤ 2^53 := by
    rw [abs_le] at small ⊢
    norm_num at bg small ⊢
    omega
  have hp : |(n : ℤ) - 4*j + k| ≤ 2^53 := by
    rw [abs_le] at small ⊢
    norm_num at small ⊢
    omega
  have hf : |(n : ℤ) - 4*j| ≤ 2^53 := small.trans (by norm_num)
  have one := (fixed _ hb).2
  have two := (fixed _ hp).1
  have three := (fixed _ hf).1
  push_cast at one two three
  have base : 8*(b : ℝ) = 2^53-8 + (n : ℝ) + k := by exact_mod_cast bg
  unfold remaining
  rw [show 8*(b : ℝ) - 4*j = 4*(2*b-j) by ring, one,
    show 4*(2*(b : ℝ)-j) - (2^53-8) = (n : ℝ)-4*j+k by linarith only [base],
    two, add_sub_cancel_right, three]

/-- The ordinary comparison with the second word gives the mathematical
decision at this cutoff if the two-word debit lies in the certified bin.
The premises do not assume that a particular quadrature achieves this. -/
theorem split_decision (rnd : ℝ → ℝ)
    (fixed : ∀ i : ℤ, |i| ≤ 2^53 → rnd i = i ∧ rnd (4*i) = 4*i)
    (b j : ℤ) (k n : ℕ) (hk : k ≤ 7)
    (bg : 8*b = 2^53-8 + (n : ℤ) + k) (small : |(n : ℤ) - 4*j| ≤ 2^37)
    {s low : ℝ} (hs : 0 ≤ s)
    (bin : (⌊s⌋₊ : ℝ) ≤ low + 4*j ∧ low + 4*j < ((⌊s⌋₊ + 1 : ℕ) : ℝ)) :
    s < n ↔ low < remaining rnd b j k := by
  rw [remaining_exact rnd fixed b j k n hk bg small, lt_sub_iff_add_lt]
  exact (adjacent_tests hs _).mpr bin n

end
end CellsProofs.Tissue.PeriodicOffer
