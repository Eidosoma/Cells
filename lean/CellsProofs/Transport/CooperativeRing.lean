import CellsProofs.Transport.SwitchRing

/-! # Cooperative ring binding (D580)

A shaft has a fixed number of sites. An occupied site may carry a ligand.
An event changes one site and exchanges cofactors with internal pools or
ports. Counts are in quanta. A port tally represents transfers, even when
its bath concentration is held fixed. Heat is signed, in pJ.
-/

namespace CellsProofs.Transport.CooperativeRing
open CellsProofs.Chemistry.DiscreteJump
noncomputable section

/-- Net forward extents of the four reversible pairs on one shaft. -/
structure Extent where
  attach : ℤ
  bind : ℤ
  retain : ℤ
  release : ℤ

/-- Signed inventories for exact accounting. Enabling and finite-pool
guards apply before an event. No nonnegative state is inferred here. -/
@[ext] structure Inventory where
  vacant : ℤ
  unbound : ℤ
  bound : ℤ
  subunit : ℤ
  ligand : ℤ
  product : ℤ
  water : ℤ
  phosphate : ℤ
  proton : ℤ

/-- The two hydrolysis paths produce the same free ligand, phosphate
and proton. Only the release path returns a subunit to the free pool. -/
def move (x : Inventory) (m : Extent) : Inventory :=
  ⟨x.vacant - m.attach + m.release, x.unbound + m.attach - m.bind + m.retain,
   x.bound + m.bind - m.retain - m.release, x.subunit - m.attach + m.release,
   x.ligand - m.bind, x.product + m.retain + m.release,
   x.water - m.retain - m.release, x.phosphate + m.retain + m.release,
   x.proton + m.retain + m.release⟩

def combine (u v : Extent) : Extent :=
  ⟨u.attach + v.attach, u.bind + v.bind, u.retain + v.retain, u.release + v.release⟩

theorem successive (x : Inventory) (u v : Extent) :
    move (move x u) v = move x (combine u v) := by
  ext <;> simp only [move, combine] <;> ring

theorem undo (x : Inventory) (m : Extent) :
    move (move x m) ⟨-m.attach, -m.bind, -m.retain, -m.release⟩ = x := by
  ext <;> simp only [move] <;> ring

/-- Site, subunit, ligand, phosphate and port balances, including reverse events. -/
theorem conserved (x : Inventory) (m : Extent) :
    let y := move x m
    y.vacant + y.unbound + y.bound = x.vacant + x.unbound + x.bound ∧
    y.subunit + y.unbound + y.bound = x.subunit + x.unbound + x.bound ∧
    y.ligand + y.bound + y.product = x.ligand + x.bound + x.product ∧
    y.ligand + y.bound + y.phosphate = x.ligand + x.bound + x.phosphate ∧
    y.water + y.phosphate = x.water + x.phosphate ∧
    y.proton - y.phosphate = x.proton - x.phosphate := by
  simp only [move]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> ring

def returns (x : Inventory) (m : Extent) : Prop :=
  let y := move x m
  y.vacant = x.vacant ∧ y.unbound = x.unbound ∧ y.bound = x.bound

/-- A closed ring can still turn over fuel. The local ligand debit need
not vanish when all three site counts return to their starting values. -/
theorem returns_iff (x : Inventory) (m : Extent) :
    returns x m ↔ m.attach = m.release ∧ m.bind = m.retain + m.release := by
  simp only [returns, move]
  omega

theorem net_conversion {x : Inventory} {m : Extent} (h : returns x m) :
    let y := move x m
    y.subunit = x.subunit ∧ y.ligand = x.ligand - m.bind ∧
    y.water = x.water - m.bind ∧ y.product = x.product + m.bind ∧
    y.phosphate = x.phosphate + m.bind ∧ y.proton = x.proton + m.bind := by
  obtain ⟨ha, hb⟩ := (returns_iff x m).mp h
  simp [move, ha, hb, add_assoc, sub_add_eq_sub_sub]

/-- A calibrated bound count k and a subunit count n must refer to the
same ring at the same time to use this integer feasibility criterion. -/
theorem fits_iff (capacity n k : ℕ) :
    (∃ vacant unbound : ℕ, vacant + unbound + k = capacity ∧ unbound + k = n) ↔
      k ≤ n ∧ n ≤ capacity := by
  constructor
  · rintro ⟨v, u, hv, hu⟩
    omega
  · intro h
    exact ⟨capacity - n, n - k, by omega, by omega⟩

/-- When a coupled clockwise ring is empty all exchange is blocked.
When it has one subunit the reverse move back to empty is blocked too. -/
theorem occupancy_gate (locked : Prop) (n : ℕ) :
    (¬ locked ∨ n ≠ 0) ↔ (¬ locked ∨ 1 < n + 1) := by
  have e : n ≠ 0 ↔ 1 < n + 1 := by omega
  rw [e]

/-- At a given occupancy, conformation and direction read the two weight
coefficients and the optional direction log, set to zero when uncoupled. -/
structure Row where
  offset : ℝ
  slope : ℝ
  mark : ℝ

def potential (w : Row) (k : ℝ) : ℝ := w.offset + k * w.slope + w.mark

/-- Change the table row at the old bound count, then change the count
at the new slope. This also covers a move changing both counts at once. -/
def delta (u v : Row) (a b : ℝ) : ℝ :=
  (v.offset - u.offset) + (v.slope - u.slope) * a + (v.mark - u.mark) + (b-a) * v.slope

theorem endpoint (u v : Row) (a b : ℝ) :
    delta u v a b = potential v b - potential u a := by
  unfold delta potential
  ring

theorem fixed_row (u : Row) (a b : ℝ) :
    delta u u a b = (b-a) * u.slope := by simp [delta]

theorem common_offset (u v : Row) (a b c : ℝ) :
    delta { u with offset := u.offset + c } { v with offset := v.offset + c } a b =
      delta u v a b := by simp [delta]

theorem diagonal (u v w : Row) (a b c : ℝ) :
    delta u w a c = delta u v a b + delta v w b c := by
  simp only [endpoint]
  ring

/-- The total cooperative heat depends on the endpoints. For a closed
path this requires the same final table row, including the mark term.
Cofactor heat is deliberately outside this sum. -/
theorem path_heat (t : ℝ) (w : ℕ → Row) (k : ℕ → ℝ) (n : ℕ) :
    (∑ i ∈ Finset.range n, t * delta (w i) (w (i+1)) (k i) (k (i+1))) =
      t * (potential (w n) (k n) - potential (w 0) (k 0)) := by
  simp only [endpoint, ← Finset.mul_sum]
  exact congrArg (t * ·) (Finset.sum_range_sub (fun i => potential (w i) (k i)) n)

/-- Factorial site energy plus the cooperative free energy −t ℓ before
and after an accepted copy transfer. Ring counts have no remainder. -/
theorem site_energy (s t μ ν : ℝ) {q : ℝ} (hq : 0 < q) (n k : ℕ)
    (u v : Row) (a b : ℝ) :
    discrete s q μ n + discrete s q ν (k+1) - t * potential v b +
      (jumpHeat s q μ ν n k + t * delta u v a b) =
      discrete s q μ (n+1) + discrete s q ν k - t * potential u a := by
  rw [endpoint, jumpHeat, mul_sub (s*q), ← one_copy s μ hq n, ← one_copy s ν hq k]
  ring

/-- Releasing a bound subunit and reattaching a free one gives the
same signed heat as retaining it during hydrolysis. The intermediate
vacancy count is e+1. The released subunit has secant contribution c
and the returning subunit has −c for an unchanged reservoir. The common
hydrolysis contribution r remains on both paths. -/
theorem release_reattach (s q t μb μe μu c r : ℝ) (k e u : ℕ)
    (before mid after : Row) :
    (jumpHeat s q μb μe k e + r + c + t * delta before mid (k+1) k) +
      (jumpHeat s q μe μu e u - c + t * delta mid after k k) =
    jumpHeat s q μb μu k u + r + t * delta before after (k+1) k := by
  rw [diagonal before mid after (k+1) k k]
  unfold jumpHeat
  ring

/-- A support bound is part of the proposal clock. It cancels after
acceptance for binding and the two reverse hydrolysis channels. -/
theorem accepted_rate (factor : ℝ) {limit actual : ℝ} (h : 0 < limit)
    (ha : 0 ≤ actual) (hb : actual ≤ limit) :
    factor * limit * (actual / limit) = factor * actual := by
  rw [mul_assoc, (SwitchRing.thinned_rate h ha hb).2]

/-- λ = 1/2 for attachment, 1 for binding and 0 for either hydrolysis
path. f and r are the parent constants, g the shared access factor.
l and p are products of the consumed and produced reservoir activities.
The source has n+1 copies before the move and the destination k+1 after.
The two rates have units s⁻¹. -/
def rate (g f l : ℝ) (n : ℕ) (z : ℝ) : ℝ :=
  g * f * l * (n + 1 : ℝ) * Real.exp z

/-- Local detailed balance uses the reverse at the *new* state and the
accepted rates. c is the standard cofactor log difference. With s q = k_B T,
a parent satisfying the stated standard-state identity gives the signed
heat of the whole jump. No logarithmic comparison is made at a disabled edge. -/
theorem local_balance {g f r l p q : ℝ} (hg : 0 < g) (hf : 0 < f) (hr : 0 < r)
    (hl : 0 < l) (hp : 0 < p) (hq : 0 < q) (n k : ℕ) (s μ ν c θ d : ℝ)
    (parent : Real.log f - Real.log r = μ - ν + c) :
    s*q * Real.log (rate g f l n (θ*d) / rate g r p k ((θ-1)*d)) =
      jumpHeat s q μ ν n k + s*q * (c + Real.log l - Real.log p) + s*q*d := by
  unfold rate jumpHeat
  rw [SwitchRing.log_ratio (by positivity) (by positivity)]
  repeat' rw [Real.log_mul (by positivity) (by positivity)]
  simp only [Real.log_exp]
  linear_combination (s*q) * parent

end
end CellsProofs.Transport.CooperativeRing
