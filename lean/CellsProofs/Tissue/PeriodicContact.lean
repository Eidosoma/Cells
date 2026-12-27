import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! # Periodic cube contact

Exact identities for a finite real Fourier basis and the delayed and
recent mode recurrence. Distances are in µm, withdrawals in zmol and
concentrations in µM. These identities are independent of the lag-zero
and lag-one quadrature, the number of retained modes and machine rounding.
-/

namespace CellsProofs.Tissue.PeriodicContact
noncomputable section

/-- One matched cosine and sine pair on an axis. The factor a includes
the common cube sinc and the normalization for a nonzero frequency. -/
def pair (a x y : ℝ) :=
  (a * Real.cos x) * (a * Real.cos y) + (a * Real.sin x) * (a * Real.sin y)

theorem difference (a x y : ℝ) : pair a x y = a^2 * Real.cos (x-y) := by
  rw [pair, Real.cos_sub]
  ring

theorem translate (a x y t : ℝ) (n : ℤ) :
    pair a (x+t+n*(2*Real.pi)) (y+t) = pair a x y := by
  rw [difference, difference, show x+t+n*(2*Real.pi) - (y+t) =
    x-y+n*(2*Real.pi) by ring, Real.cos_add_int_mul_two_pi]

/-- A zero frequency uses phase zero and scale 1/√L. Each triple
denotes a whole group of sine and cosine components sharing a decay. -/
def kernel {ι : Type} (s : Finset ι) (w : ι → ℝ)
    (a x y : ι → Fin 3 → ℝ) : ℝ :=
  ∑ i ∈ s, w i * ∏ j, pair (a i j) (x i j) (y i j)

theorem symmetric {ι : Type} (s : Finset ι) (w : ι → ℝ) (a x y : ι → Fin 3 → ℝ) :
    kernel s w a x y = kernel s w a y x := by
  unfold kernel
  refine Finset.sum_congr rfl fun i _ => congrArg (w i * ·) ?_
  refine Finset.prod_congr rfl fun j _ => ?_
  unfold pair
  ring

theorem shift_kernel {ι : Type} (s : Finset ι) (w : ι → ℝ)
    (a x y t : ι → Fin 3 → ℝ) (n : ι → Fin 3 → ℤ) :
    kernel s w a (fun i j => x i j + t i j + n i j * (2*Real.pi))
      (fun i j => y i j + t i j) = kernel s w a x y := by
  unfold kernel
  refine Finset.sum_congr rfl fun i _ => congrArg (w i * ·) ?_
  exact Finset.prod_congr rfl fun j _ => translate _ _ _ _ _

/-- x = 4π² D Δt |f|². Carry is the time-averaged exponential factor. -/
def carry (x : ℝ) : ℝ := if x = 0 then 1 else (1 - Real.exp (-x)) / x

theorem weights {x : ℝ} (h : 0 ≤ x) :
    0 < Real.exp (-x) ∧ Real.exp (-x) ≤ 1 ∧ 0 < carry x ∧ carry x ≤ 1 := by
  refine ⟨Real.exp_pos _, Real.exp_le_one_iff.mpr (by linarith), ?_⟩
  rcases h.eq_or_lt with h0 | hx
  · simp [← h0, carry]
  rw [carry, if_neg hx.ne']
  refine ⟨div_pos (sub_pos.mpr (Real.exp_lt_one_iff.mpr (by linarith))) hx, ?_⟩
  apply (div_le_iff₀ hx).mpr
  linarith [Real.add_one_le_exp (-x)]

/-- At lag one the impulse is still in recent, so its spectral
contribution to the offer must vanish. The short-lag term is separate. -/
def step (x q : ℝ) (s : ℝ × ℝ) : ℝ × ℝ :=
  (Real.exp (-x) * (s.1 + s.2), carry x * q)

def pulse (x q : ℝ) : ℕ → ℝ × ℝ
  | 0 => step x q (0, 0)
  | n+1 => step x 0 (pulse x q n)

theorem recent_only (x q : ℝ) : pulse x q 0 = (0, carry x * q) := by
  simp [pulse, step]

theorem delay (x q : ℝ) (n : ℕ) :
    pulse x q (n+1) = (Real.exp (-x)^(n+1) * (carry x * q), 0) := by
  induction n with
  | zero => simp [pulse, step]
  | succ n ih =>
    rw [pulse, ih, step, pow_succ _ (n+1)]
    simp only [add_zero, mul_zero, Prod.mk.injEq, and_true]
    ring

/-- At lag n+2, projection and readout each supply one carry factor. -/
theorem readout (x q : ℝ) (n : ℕ) :
    carry x * (pulse x q (n+1)).1 = carry x^2 * Real.exp (-x)^(n+1) * q := by
  rw [delay]
  dsimp
  ring

/-- r = √V. Each entry is one interval's total, either shared by the
chamber or local to a single focal spectrum. -/
def deposit (r : ℝ) (s : ℝ × ℝ) (q : ℝ) := step 0 (q/r) s

theorem zero_sum (r : ℝ) (s : ℝ × ℝ) (q : List ℝ) :
    let u := q.foldl (deposit r) s
    u.1 + u.2 = s.1 + s.2 + q.sum/r := by
  induction q generalizing s with
  | nil => simp
  | cons a q ih =>
    rw [List.foldl_cons]
    dsimp only
    rw [ih]
    simp only [deposit, step, carry, ite_true, neg_zero, Real.exp_zero, one_mul,
      List.sum_cons, add_div]
    ring

theorem mean_balance {r : ℝ} (hr : 0 < r) (s : ℝ × ℝ) (q : List ℝ) :
    let u := q.foldl (deposit r) s
    (u.1+u.2)/r = (s.1+s.2)/r + q.sum/r^2 := by
  dsimp only
  rw [zero_sum]
  field_simp
  ring

/-- For a sequence of (own, reference) withdrawals, adding each
peer difference and subtracting the totals give the same exact amount. -/
theorem peer_sum (q : List (ℝ × ℝ)) :
    (q.map (fun t => t.2 - t.1)).sum = (q.map Prod.snd).sum - (q.map Prod.fst).sum := by
  induction q with
  | nil => simp
  | cons a q ih =>
    simp only [List.map_cons, List.sum_cons, ih]
    ring

/-- A possibly signed peer amount Qref − q is added exactly once.
It changes the homogeneous mode and leaves all higher modes untouched. -/
theorem matched_mean {r : ℝ} (hr : 0 < r) (s : ℝ × ℝ) (q ref : List ℝ) :
    let u := q.foldl (deposit r) s
    (u.1 + u.2 + (ref.sum - q.sum)/r)/r = (s.1+s.2)/r + ref.sum/r^2 := by
  dsimp only
  rw [zero_sum]
  field_simp
  ring

/-- Once q and the previous peer difference vanish, a relaxation
step leaves only delayed modes. In exact arithmetic the peer shift can
be folded into the uniform mode before the following step. -/
theorem relax (x : ℝ) (s : ℝ × ℝ) : step x 0 s = (Real.exp (-x)*(s.1+s.2), 0) := by
  simp [step]

theorem fold_peer (r a b q p : ℝ) :
    (a + q/r) + (b+p)/r = (a+b/r) + q/r + p/r := by
  rw [add_div]
  ring

/-- The normalization step turns coefficient error into mean error.
Here r = √V and q is the true cumulative withdrawal. -/
theorem export_error {r : ℝ} (hr : 0 < r) (q u : ℝ) :
    |u / r - q / r^2| = |u - q/r| / r := by
  rw [show u / r - q / r^2 = (u - q/r)/r by field_simp; ring,
      abs_div, abs_of_pos hr]

/-- A binary64 word between 256 and 512 lies on the lattice of
multiples of 2⁻⁴⁴. Allow every real number outside that range as well.
For a box of volume 5/4 and a single withdrawal of 300 zmol, even
exact decoding of one such word misses the exact mean of 240 µM by
more than 10⁻¹⁴ µM. This obstruction is independent of the accumulator. -/
theorem export_spacing {r u : ℝ} (hr : 0 < r) (hv : r^2 = 5/4)
    (grid : 256 ≤ u → u < 512 → ∃ k : ℤ, u = (k : ℝ) / 2^44) :
    1 / 10^14 < |u / r - 240| := by
  have h₁ : (4720478864176477 : ℝ) / 2^44 < (240 - 1 / 10^14) * r := by
    apply (sq_lt_sq₀ (by norm_num) (mul_nonneg (by norm_num) hr.le)).mp
    rw [mul_pow, hv]
    norm_num
  have h₂ : (240 + 1 / 10^14) * r < (4720478864176478 : ℝ) / 2^44 := by
    apply (sq_lt_sq₀ (by positivity) (by norm_num)).mp
    rw [mul_pow, hv]
    norm_num
  by_contra! h
  rw [abs_le] at h
  have low := (le_div_iff₀ hr).mp (show 240 - 1 / 10^14 ≤ u / r by linarith [h.1])
  have high := (div_le_iff₀ hr).mp (show u / r ≤ 240 + 1 / 10^14 by linarith [h.2])
  obtain ⟨k, rfl⟩ := grid (by linarith) (by linarith)
  have lk : (4720478864176477 : ℝ) < k := by linarith
  have uk : (k : ℝ) < 4720478864176478 := by linarith
  norm_cast at lk uk
  omega

/-- At unit volume, an initial uniform deficit of 512 cancels a
withdrawal of -512. A further withdrawal x can exceed the audit tolerance
yet be lost if the history is rounded before adding that initial inventory.
In this interval the rounding is strict, so no tie convention is needed. -/
theorem initial_cancellation {x y : ℝ}
    (htol : 1 / 10^14 < x) (hsmall : x < 1 / 2^45)
    (grid : -512 ≤ y → y < -256 → ∃ k : ℤ, y = (k : ℝ) / 2^44)
    (nearest : |y - (-512 + x)| ≤ |-512 - (-512 + x)|) :
    512 + y = 0 ∧ 1 / 10^14 < |(512 + (-512 + x)) - (512 + y)| := by
  have hx : 0 < x := lt_trans (by norm_num) htol
  rw [show -512 - (-512 + x) = -x by ring, abs_neg, abs_of_pos hx, abs_le] at nearest
  have h : 512 + y = 0 := by
    obtain ⟨k, rfl⟩ := grid (by linarith [nearest.1]) (by linarith [nearest.2])
    have lo : -(2^53 : ℝ) ≤ k := by linarith [nearest.1]
    have hi : (k : ℝ) < -(2^53 : ℝ) + 1 := by linarith [nearest.2]
    norm_cast at lo hi
    have hk : k = -(2^53 : ℤ) := by omega
    rw [hk]
    norm_num
  refine ⟨h, ?_⟩
  rw [h, sub_zero, show 512 + (-512 + x) = x by ring, abs_of_pos hx]
  exact htol

/-- With a box volume of 9/8 and withdrawal of 300, the exact mean
is 800/3. Even if the running inventory has no error, a single-word
meter lies at least one third of a local spacing from that mean. -/
theorem meter_spacing {m : ℝ}
    (grid : 256 ≤ m → m < 512 → ∃ k : ℤ, m = (k : ℝ) / 2^44) :
    1 / 10^14 < (1 : ℝ) / (3 * 2^44) ∧
    1 / (3 * 2^44) ≤ |m - 300 / (9/8)| := by
  refine ⟨by norm_num, ?_⟩
  by_contra! h
  rw [abs_lt] at h
  obtain ⟨k, rfl⟩ := grid (by linarith [h.1]) (by linarith [h.2])
  have lo : (800 : ℝ) * 2^44 < 3 * k + 1 := by linarith [h.1]
  have hi : 3 * (k : ℝ) < 800 * 2^44 + 1 := by linarith [h.2]
  norm_cast at lo hi
  norm_num at lo hi
  omega

/-- The internal mean z is within e of the exact mean x. A reported
word m at least as close to z as the reference word r can miss x by
at most the reference error plus 2e. This implication also covers ties.
It gives a necessary check, not an upper bound on the hidden error. -/
theorem meter_rounding_bound {x z m r e : ℝ}
    (acc : |x - z| ≤ e) (nearest : |z - m| ≤ |z - r|) :
    |x - m| - |x - r| ≤ 2 * e := by
  have hm := dist_triangle x z m
  have hr := dist_triangle z x r
  rw [dist_comm z x] at hr
  simp only [Real.dist_eq] at hm hr
  linarith

/-- For withdrawals 544 and 32 + 9·2⁻⁴⁷ in a box of volume 9/8 the
mean is exactly halfway between two meter words. With unit volume,
withdrawals 512, 2⁻⁴⁴ and t shift the mean t above that midpoint.
Reporting the lower word costs exactly 2t in excess absolute error,
although the distance between the words exceeds the audit tolerance.
The bound above is tight if the accumulator loses t and rounds down. -/
theorem meter_midpoint {t : ℝ} (ht : 0 ≤ t) (hs : t ≤ 1 / 2^44) :
    let mid : ℝ := 512 + 1 / 2^44
    let upper : ℝ := 512 + 1 / 2^43
    (544 + (32 + 9 / 2^47)) / (9/8) = mid ∧
    |mid - 512| = |mid - upper| ∧
    |(mid + t) - 512| - |(mid + t) - upper| = 2 * t ∧
    1 / 10^14 < upper - 512 := by
  dsimp only
  refine ⟨by norm_num, by norm_num, ?_, by norm_num⟩
  rw [abs_of_nonneg (by linarith : 0 ≤ 512 + (1:ℝ) / 2^44 + t - 512),
      abs_of_nonpos (by linarith : 512 + (1:ℝ) / 2^44 + t - (512 + 1 / 2^43) ≤ 0)]
  ring

/-- A quarter spacing above 512 rounds to 512. No reconstruction
from that word alone can place both possible means within the physical
tolerance. The withdrawal history or an extra observation is essential. -/
theorem meter_alias {m : ℝ}
    (grid : 512 ≤ m → m < 1024 → ∃ k : ℤ, m = (k : ℝ) / 2^43)
    (near : |m - (512 + 1/2^45)| ≤ |512 - (512 + 1/2^45)|) :
    m = 512 ∧ ∀ recover : ℝ → ℝ, |recover 512 - 512| ≤ 1/10^14 →
      1/10^14 < |recover m - (512 + 1/2^45)| := by
  have hm : m = 512 := by
    rw [show (512:ℝ) - (512 + 1/2^45) = -(1/2^45) by ring,
      abs_neg, abs_of_pos (by norm_num : (0:ℝ) < 1/2^45), abs_le] at near
    obtain ⟨k, rfl⟩ := grid (by linarith [near.1]) (by linarith [near.2])
    have lo : (2:ℝ)^52 ≤ k := by linarith [near.1]
    have hi : (k:ℝ) < 2^52+1 := by linarith [near.2]
    norm_cast at lo hi
    rw [show k = 2^52 by omega]
    norm_num
  refine ⟨hm, ?_⟩
  intro recover h
  rw [hm]
  apply lt_abs.mpr
  right
  linarith [(abs_le.mp h).2]

/-- The two necessary lattice conditions for an unscaled binary64
word used below. Larger magnitudes need only lie on these coarse grids.
No assumption on the signs or ordering of the two words is required. -/
def inventoryGrid (x : ℝ) : Prop :=
  (256 ≤ |x| → ∃ k : ℤ, x = (k : ℝ) / 2^44) ∧
  (2^62 ≤ x → ∃ k : ℤ, x = (k : ℝ) * 1024)

/-- For the unit cube, even the best pair of words misses the absolute
tolerance on this extreme positive history. If either word has magnitude
below 256, the other would have to lie strictly between adjacent words
above 2^62. Otherwise their sum lies on the 2⁻⁴⁴ grid. -/
theorem inventory_pair_floor {a b : ℝ} (ha : inventoryGrid a) (hb : inventoryGrid b) :
    let target : ℝ := 2^62 + 256 + 1/2^45
    1/10^14 < (1:ℝ)/2^45 ∧ (1:ℝ)/2^45 ≤ |a+b-target| ∧
      |(2^62+256)-target| = (1:ℝ)/2^45 := by
  intro target
  refine ⟨by norm_num, ?_, by norm_num [target]⟩
  by_contra! h
  unfold target at h
  obtain ⟨lo, hi⟩ := abs_lt.mp h
  have large (x y : ℝ) (sum : x+y = a+b) (gx : inventoryGrid x) : 256 ≤ |y| := by
    by_contra! small
    obtain ⟨yl, yh⟩ := abs_lt.mp small
    obtain ⟨k, hk⟩ := gx.2 (by linarith)
    have kl : (2:ℝ)^52 < k := by linarith
    have kh : (k:ℝ) < 2^52 + 1 := by linarith
    norm_cast at kl kh
    omega
  obtain ⟨i, hi'⟩ := ha.1 (large b a (add_comm _ _) hb)
  obtain ⟨j, hj'⟩ := hb.1 (large a b rfl ha)
  have kl : ((2:ℝ)^62+256)*2^44 < i+j := by linarith
  have kh : (i:ℝ)+j < (2^62+256)*2^44+1 := by linarith
  norm_cast at kl kh
  norm_num at kl kh
  omega

/-- At the binary midpoint M = 512 + 2⁻⁴⁴ the 70-significant-digit
decimal grid has spacing 10⁻⁶⁷, and M itself is on the grid. A positive
excess up to 2⁻²²⁴ rounds to zero in units relative to M, even though
the upper binary64 neighbor is strictly closer to the exact mean.
The 2⁻²²³ control lies above the decimal half-spacing. -/
theorem meter_decimal_limit {t : ℝ} (ht : 0 < t) (hs : t ≤ 1 / 2^224) :
    let mid : ℝ := 512 + 1/2^44
    let upper : ℝ := 512 + 1/2^43
    (∃ i : ℤ, mid = (i : ℝ) / 10^67) ∧
    t < 1 / (2 * 10^67) ∧ (1:ℝ) / (2 * 10^67) < 1 / 2^223 ∧
    (∀ k : ℤ, |t - (k : ℝ) / 10^67| ≤ 1 / (2 * 10^67) → k = 0) ∧
    |mid + t - upper| < |mid + t - 512| := by
  dsimp only
  have h := lt_of_le_of_lt hs (by norm_num : (1:ℝ) / 2^224 < 1 / (2 * 10^67))
  refine ⟨⟨512 * 10^67 + 5^44 * 10^23, by norm_num⟩, h, by norm_num, ?_, ?_⟩
  · intro k hk
    rw [abs_le] at hk
    have lo : (-1:ℝ) < k := by linarith [hk.2]
    have hi : (k:ℝ) < 1 := by linarith [hk.1]
    norm_cast at lo hi
    omega
  · have gap := (meter_midpoint ht.le (by linarith)).2.2.1
    linarith

/-- Compare an exact chamber mean with a proposed rounding boundary b.
Here r = √V, a is the initial zero-mode coefficient and q the signed
sum of withdrawals. Both comparisons use only rational operations when
the inputs V, a, q, b are rational. Checking both detects an exact tie.
The signed squares preserve order even when the initial deficit or net
withdrawal is negative. -/
theorem meter_cut {r V : ℝ} (hr : 0 < r) (hv : r^2 = V) (a q b : ℝ) :
    let d := b * V - q
    let mean := (a * r + q) / V
    (mean ≤ b ↔ a * |a| * V ≤ d * |d|) ∧
    (b ≤ mean ↔ d * |d| ≤ a * |a| * V) := by
  have mono : StrictMono (fun x : ℝ => x * |x|) := by
    intro x y h
    dsimp only
    rcases le_or_gt 0 x with hx | hx
    · rw [abs_of_nonneg hx, abs_of_pos (lt_of_le_of_lt hx h)]
      exact mul_self_lt_mul_self hx h
    rcases le_or_gt y 0 with hy | hy
    · rw [abs_of_neg hx, abs_of_nonpos hy, mul_neg, mul_neg, neg_lt_neg_iff]
      simpa using mul_self_lt_mul_self (neg_nonneg.mpr hy) (neg_lt_neg h)
    exact lt_trans (mul_neg_of_neg_of_pos hx (abs_pos.mpr hx.ne))
      (mul_pos hy (abs_pos.mpr hy.ne'))
  have pos : 0 < V := hv ▸ sq_pos_of_pos hr
  have eq : a * r * |a * r| = a * |a| * V := by
    rw [abs_mul, abs_of_pos hr, ← hv]
    ring
  dsimp only
  rw [div_le_iff₀ pos, le_div_iff₀ pos, ← le_sub_iff_add_le, ← sub_le_iff_le_add, ← eq]
  exact ⟨mono.le_iff_le.symm, mono.le_iff_le.symm⟩

/-- Decide which of two meter readings is closer by testing the total
at their midpoint. Equality of the signed squares is precisely the tie
where the reader needs the parity of the adjacent words. -/
theorem meter_neighbors {r V lo hi : ℝ} (hr : 0 < r) (hv : r^2 = V)
    (h : lo < hi) (a q : ℝ) :
    let d := (lo + hi) / 2 * V - q
    let mean := (a * r + q) / V
    (|mean - lo| ≤ |mean - hi| ↔ a * |a| * V ≤ d * |d|) ∧
    (|mean - hi| ≤ |mean - lo| ↔ d * |d| ≤ a * |a| * V) := by
  have cut := meter_cut hr hv a q ((lo + hi) / 2)
  have pos : 0 < 2 * (hi - lo) := mul_pos two_pos (sub_pos.mpr h)
  have scale (x y : ℝ) : x ≤ y ↔ 2 * (hi - lo) * x ≤ 2 * (hi - lo) * y :=
    (mul_le_mul_iff_of_pos_left pos).symm
  intro d mean
  change (mean ≤ _ ↔ _ ≤ d * |d|) ∧ (_ ≤ mean ↔ d * |d| ≤ _) at cut
  rw [← cut.1, ← cut.2, ← sq_le_sq, ← sq_le_sq,
    scale mean ((lo + hi) / 2), scale ((lo + hi) / 2) mean]
  constructor <;> constructor <;> intro h' <;> linarith

/-- In matched mode I is the sum of completed peer amounts and p is
the last peer amount in zmol. The predictor adds p/2 once. Here c is
the concentration remaining after the local response, in µM. -/
def peerOffer (V c I p : ℝ) : ℝ := c - (I + p/2) / V

/-- An exact positivity test without first rounding a concentration. -/
theorem peer_offer_pos {V : ℝ} (hV : 0 < V) (c I p : ℝ) :
    0 < peerOffer V c I p ↔ 2*I + p < 2*c*V := by
  rw [peerOffer, sub_pos, div_lt_iff₀ hV]
  constructor <;> intro h <;> linarith

/-- Keep the local response fixed. Extra withdrawals a in the earlier
history and b in the last interval contribute once to the inventory.
The last interval also contributes b/2 through the predictor. -/
theorem peer_debit (V c I p a b : ℝ) :
    peerOffer V c (I + a + b) (p + b) = peerOffer V c I p - (a + 3*b/2) / V := by
  unfold peerOffer
  ring

/-- Monotonicity needs no evaluation of the local response. This also
holds at the boundary with exactly zero peer withdrawal. -/
theorem peer_order {V : ℝ} (hV : 0 < V) (c I p : ℝ) {a b : ℝ}
    (ha : 0 ≤ a) (hb : 0 ≤ b) :
    peerOffer V c (I + a + b) (p + b) ≤ peerOffer V c I p := by
  rw [peer_debit]
  exact sub_le_self _ (div_nonneg (by linarith) hV.le)

/-- With a strictly positive volume and a fixed pair of local terms,
acceptance at any nonnegative additional peer debit implies acceptance
with no peer debit. This tests the sign without calibrating the lag kernel. -/
theorem zero_peer_accepts {V : ℝ} (hV : 0 < V) (c : ℝ) {a b : ℝ}
    (ha : 0 ≤ a) (hb : 0 ≤ b) (ok : 0 < peerOffer V c (a + b) b) :
    0 < peerOffer V c 0 0 := by
  have h := peer_order hV c 0 0 ha hb
  rw [zero_add, zero_add] at h
  exact ok.trans_le h

/-- Put δ = 2⁻⁵⁶. A short contribution plus 1/8 equals the chosen
background. The first withdrawal is 1/8 − 2δ in the unit cube.
All exact comparisons are conditional on the same local contribution. -/
theorem zero_peer_example (short h : ℝ) :
    let δ : ℝ := 1 / 2^56
    peerOffer 1 ((short + 1/8) - (1/8 - 2*δ) - short) h 0 = 2*δ - h := by
  dsimp only [peerOffer]
  ring

/-- Two explicit peer totals with no local uptake in a 3/2 µm³ box.
Use the actual binary64 background nearest 5/12. Substituting 5/12
itself would move the zero. -/
theorem peer_offer_boundary (k : ℝ) :
    let δ : ℝ := 1/2^55
    let c : ℝ := 7505999378950827 / 2^54
    let a := 1/4 - k*δ
    let b := 1/4 + 2*δ
    a + b = 1/2 + (2-k)*δ ∧
    peerOffer (3/2) c (a+b) b = (2*k-4)*δ/3 ∧
    (0 < peerOffer (3/2) c (a+b) b ↔ 2 < k) := by
  dsimp only [peerOffer]
  refine ⟨by ring, by ring, ?_⟩
  constructor <;> intro h <;> linarith

/-- The two adjacent midpoint ties round to the even word 1/2.
For k = 0 and k = 3 the peer histories then have the same leading
word and last withdrawal but require opposite decisions. This rules
out every predicate of those two inputs at the fixed c and V. -/
theorem peer_head_alias (head : ℝ → ℝ)
    (below : head (1/2 - 1/2^55) = 1/2)
    (above : head (1/2 + 1/2^54) = 1/2) (accept : ℝ → ℝ → Prop) :
    let δ : ℝ := 1/2^55
    let c : ℝ := 7505999378950827 / 2^54
    let b := 1/4 + 2*δ
    ¬ ∀ k : ℕ, k ≤ 3 →
      let I := 1/4 - k*δ + b
      (accept (head I) b ↔ 0 < peerOffer (3/2) c I b) := by
  intro δ c b ok
  have h0 := ok 0 (by decide)
  have h3 := ok 3 (by decide)
  dsimp only at h0 h3
  rw [show 1/4 - (0 : ℕ)*δ + b = 1/2 + 1/2^54 by norm_num [b, δ], above] at h0
  rw [show 1/4 - (3 : ℕ)*δ + b = 1/2 - 1/2^55 by norm_num [b, δ], below] at h3
  have h := h0.mp (h3.mpr (by norm_num [peerOffer, b, c, δ]))
  norm_num [peerOffer, b, c, δ] at h

/-- After a zero-withdrawal interval, suppose a pair of uniform
coefficient words carries the entire positive prefix in the unit box.
Return 2^62 and 256. Even allowing a further error of 2⁻⁴⁷ in the
return and export, the final coefficient u cannot meet the absolute
plus relative audit budget for the remaining 2⁻⁴⁵. -/
theorem inventory_return_floor {a b u : ℝ} (ha : inventoryGrid a) (hb : inventoryGrid b)
    (hr : |a + b - (2^62 + 256) - u| ≤ 1/2^47) :
    let δ : ℝ := 1/2^45
    1/10^14 + 1/2^51 * max |δ| |u| < |u - δ| := by
  intro δ
  have floor : δ ≤ |a + b - (2^62 + 256) - δ| := by
    rw [← sub_add_eq_sub_sub]
    exact (inventory_pair_floor ha hb).2.1
  have h := dist_triangle (a + b - (2^62 + 256)) u δ
  have hu := dist_triangle u δ 0
  simp only [Real.dist_eq, sub_zero] at h hu
  have bound : max |δ| |u| ≤ |u - δ| + |δ| :=
    max_le (le_add_of_nonneg_left (abs_nonneg _)) hu
  rw [abs_of_pos (by norm_num [δ] : 0 < δ)] at bound ⊢
  dsimp only [δ] at floor h bound ⊢
  linarith only [floor, hr, h, bound]

end
end CellsProofs.Tissue.PeriodicContact
