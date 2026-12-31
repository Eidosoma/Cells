import CellsProofs.Accounting.Transfer
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-! # Equal-area layers and gross donor reserves (FR-67)

For a circular tube, s = (radial distance / radius)² is the enclosed
area fraction. A fully developed parabolic profile is linear in s. The
profile itself is a physical assumption. All rates use one old state.
-/

namespace CellsProofs.Tissue.TubeTransport

open scoped BigOperators

/-- Integrate the signed flux density per unit area fraction. -/
theorem profile_integral (k a b : ℝ) :
    (∫ s in a..b, k * (1 - s)) = k * (b - b*b/2) - k * (a - a*a/2) := by
  apply intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun x => k * (x - x*x/2))
  · intro x _
    have hd := hasDerivAt_id' x
    convert (hd.sub ((hd.mul hd).div_const 2)).const_mul k using 1
    ring
  · exact (continuous_const.mul (continuous_const.sub continuous_id)).intervalIntegrable _ _

/-- Multiply the assumed axial speed by the cross-sectional area, then
convert m³/s to pL/s. The signed pressure drop is tail minus head. -/
theorem tube_discharge {r μ L : ℝ} (hr : 0 < r) (hμ : 0 < μ) (hL : 0 < L)
    (drop : ℝ) :
    10^15 * (∫ s in (0:ℝ)..1, (Real.pi * r^2 * (drop * r^2 / (4*μ*L))) * (1 - s)) =
      (10^15 * Real.pi * r^4 / (8*μ*L)) * drop ∧
    0 < 10^15 * Real.pi * r^4 / (8*μ*L) := by
  constructor
  · rw [profile_integral]
    field_simp [hμ.ne', hL.ne']
    ring
  · positivity

/-- On the positive-flow branch the Darcy friction factor times Reynolds
number is 64. The speed is the cross-sectional mean in SI units. -/
theorem darcy_reynolds {r μ L ρ speed drop : ℝ}
    (hr : 0 < r) (hμ : 0 < μ) (hL : 0 < L) (hρ : 0 < ρ) (hv : 0 < speed)
    (meanFlow : speed = drop * r^2 / (8 * μ * L)) :
    (2 * drop * (2*r) / (L * ρ * speed^2)) * (ρ * speed * (2*r) / μ) = 64 := by
  have h := (eq_div_iff (by positivity : (8:ℝ) * μ * L ≠ 0)).mp meanFlow
  rw [(eq_div_iff (pow_ne_zero 2 hr.ne')).mpr h.symm]
  field_simp
  ring

/-- Half the area transports three quarters of the flow. The fractions
apply to reverse flow too. -/
theorem layer_discharge (q : ℝ) :
    (∫ s in (0:ℝ)..(1/2), 2*q * (1-s)) = 3*q/4 ∧
    (∫ s in (1/2:ℝ)..1, 2*q * (1-s)) = q/4 := by
  rw [profile_integral, profile_integral]
  constructor <;> ring

/-- The sign of q selects the donor. Both diffusive withdrawals use the old state. -/
noncomputable def packet (q d a b : ℝ) : ℝ :=
  (d + max q 0) * a - (d + max (-q) 0) * b

theorem packet_reverse (q d a b : ℝ) : packet (-q) d b a = -packet q d a b := by
  simp [packet]

theorem uniform_packet (q d c : ℝ) : packet q d c c = q * c := by
  unfold packet
  rcases le_total 0 q with h | h
  · rw [max_eq_left h, max_eq_right (neg_nonpos.mpr h)]
    ring
  · rw [max_eq_right h, max_eq_left (neg_nonneg.mpr h)]
    ring

/-- The signed core-to-rim rate is forced by equal-volume storage. -/
theorem cross_rate (u cross : ℝ) :
    (3*u/4 - cross = u/2 ∧ u/4 + cross = u/2) ↔ cross = u/4 := by
  constructor
  · rintro ⟨h, _⟩
    linarith
  · rintro rfl
    constructor <;> ring

/-- u is the net port and edge inflow. At a common concentration, both
layers end at that concentration for any radial exchange conductance. -/
theorem uniform_layers (v h u d c : ℝ) (hv : 0 < v + h*u) :
    (c*v/2 + h * (3*u*c/4 - packet (u/4) d c c)) / ((v + h*u)/2) = c ∧
    (c*v/2 + h * (u*c/4 + packet (u/4) d c c)) / ((v + h*u)/2) = c := by
  rw [uniform_packet]
  constructor <;> apply (div_eq_iff (half_pos hv).ne').mpr <;> ring

/-- Exact gross withdrawal depends on the multiset of packets. Incoming
credits do not enter this test. The same comparison works for pL and amol. -/
theorem reserve_order {a b : List ℝ} (perm : a.Perm b) (cap old : ℝ) :
    a.sum ≤ cap * old ↔ b.sum ≤ cap * old := by rw [perm.sum_eq]

/-- Withdrawal from the old stock alone leaves the promised fraction
before any nonnegative credit. A cap of one allows exact depletion. -/
theorem reserve_floor {cap old debit credit : ℝ} (hc : cap ≤ 1) (ho : 0 ≤ old)
    (hd : debit ≤ cap * old) (hi : 0 ≤ credit) :
    0 ≤ (1-cap)*old ∧ (1-cap)*old ≤ old - debit + credit := by
  exact ⟨mul_nonneg (sub_nonneg.mpr hc) ho, by linarith⟩

/-- Each local transfer removes and adds the same amount. Count both
species in a conversion and account separately for external receipts. -/
theorem local_total {P T : Type*} [Fintype P] [DecidableEq P] [Fintype T]
    (fromPool toPool : T → P) (moved : T → ℝ) (old external : P → ℝ) :
    (∑ p, (old p + external p + Accounting.nodeChange fromPool toPool moved p)) =
      ∑ p, old p + ∑ p, external p := by
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Accounting.total_balance, add_zero]

/-- Orient every incident face out of the layer. Subtract gross departures
at the layer's old concentration and add each incoming donor separately. -/
theorem passive_split {I : Type*} [Fintype I] (q d c : I → ℝ) (v h own : ℝ) :
    v * own - h * (∑ i, packet (q i) (d i) own (c i)) =
      (v - ∑ i, h * (d i + max (q i) 0)) * own +
        ∑ i, h * (d i + max (-q i) 0) * c i := by
  simp only [packet, Finset.sum_sub_distrib, mul_sub, Finset.mul_sum, sub_mul,
    Finset.sum_mul, mul_assoc]
  ring

/-- Discrete maximum principle for one passive step, including both axial
and radial faces. The denominator is the new volume. A reservoir can be
an incident face, but a chemical reaction need not preserve this interval. -/
theorem passive_bounds {I : Type*} [Fintype I] (q d c : I → ℝ) {v h own lo hi : ℝ}
    (time : 0 ≤ h) (diff : ∀ i, 0 ≤ d i)
    (reserve : (∑ i, h * (d i + max (q i) 0)) ≤ v)
    (volume : 0 < v - h * (∑ i, q i))
    (localRange : own ∈ Set.Icc lo hi) (donors : ∀ i, c i ∈ Set.Icc lo hi) :
    (v * own - h * (∑ i, packet (q i) (d i) own (c i))) /
      (v - h * (∑ i, q i)) ∈ Set.Icc lo hi := by
  have weights := passive_split q d (fun _ => 1) v h 1
  simp only [uniform_packet, mul_one] at weights
  have incoming (i : I) : 0 ≤ h * (d i + max (-q i) 0) :=
    mul_nonneg time (add_nonneg (diff i) (le_max_right _ _))
  rw [passive_split]
  constructor
  · apply (le_div_iff₀ volume).mpr
    rw [weights, mul_comm lo, add_mul, Finset.sum_mul]
    exact add_le_add (mul_le_mul_of_nonneg_left localRange.1 (sub_nonneg.mpr reserve))
      (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (donors i).1 (incoming i))
  · apply (div_le_iff₀ volume).mpr
    rw [weights, mul_comm hi, add_mul, Finset.sum_mul]
    exact add_le_add (mul_le_mul_of_nonneg_left localRange.2 (sub_nonneg.mpr reserve))
      (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (donors i).2 (incoming i))

/-- Read a weighted observable after a signed displacement d of the
fraction p of each donor. Coordinates are unwrapped along the stroke. -/
noncomputable def donor (p d : ℝ) (f : ℝ → ℝ) (x : ℝ) : ℝ :=
  (1 - p) * f x + p * f (x + d)

/-- Reindex the received term of the upwind step by its donor. This
identity on the ring needs no assumption about the coordinate seam. -/
theorem upwind_observable {I : Type*} [Fintype I] (next : Equiv.Perm I)
    (mass f : I → ℝ) (p : ℝ) :
    (∑ i, ((1-p) * mass i + p * mass (next.symm i)) * f i) =
      ∑ i, mass i * ((1-p) * f i + p * f (next i)) := by
  simp only [add_mul, mul_add, Finset.sum_add_distrib]
  apply congrArg₂ (· + ·)
  · apply Finset.sum_congr rfl
    intro i _
    ring
  · apply Fintype.sum_equiv next.symm
    intro i
    rw [next.apply_symm_apply]
    ring

/-- A quadratic observable carries mass, first moment and second moment
as three choices of its coefficients. Each step adds p(1-p)d² variance. -/
theorem stroke_moments (p d : ℝ) (m : ℕ) (a b c offset : ℝ) :
    (donor p d)^[m] (fun x => a * (x + offset)^2 + b * (x + offset) + c) =
      fun x => a * (x + (offset + m*p*d))^2 + b * (x + (offset + m*p*d)) +
        (c + a*m*p*(1-p)*d^2) := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [Function.iterate_succ_apply', ih]
    funext x
    simp only [donor, Nat.cast_succ]
    ring

/-- Equal and opposite strokes preserve both mass and centroid while
adding numerical spread even when the physical diffusivity is zero. -/
theorem return_moments (p d : ℝ) (m : ℕ) (a b c offset x : ℝ) :
    (donor p d)^[m] ((donor p (-d))^[m]
      (fun y => a * (y + offset)^2 + b * (y + offset) + c)) x =
      a * (x + offset)^2 + b * (x + offset) + c + 2*a*m*p*(1-p)*d^2 := by
  rw [stroke_moments, stroke_moments]
  ring

/-- Complementary fractions give the same complete return distribution,
even for a non-polynomial readout. A measurement during the outward
stroke is needed to distinguish the assigned core and rim fractions. -/
theorem return_complement (p d : ℝ) (m : ℕ) :
    (donor p d)^[m] ∘ (donor p (-d))^[m] =
      (donor (1-p) d)^[m] ∘ (donor (1-p) (-d))^[m] := by
  have commute (r : ℝ) : Function.Commute (donor r d) (donor r (-d)) := by
    intro f
    funext x
    simp only [donor, add_assoc, add_neg_cancel, neg_add_cancel, add_zero]
    ring
  have pair : donor p d ∘ donor p (-d) = donor (1-p) d ∘ donor (1-p) (-d) := by
    funext f x
    simp only [Function.comp_apply, donor, add_assoc, add_neg_cancel, add_zero]
    ring
  rw [← (commute p).comp_iterate, ← (commute (1-p)).comp_iterate, pair]

/-! ### Exact comparison and settlement

Represent each old stock, rate, timestep and cap as an integer divided
by the same positive d. For finite binary64 inputs one may take d = 2^1074.
The integer products below are unbounded. The physical inputs are the
represented rates, with direction resolved before summing. -/

noncomputable def charge (d h : ℤ) (rates : List ℤ) : ℝ :=
  (rates.map fun r : ℤ => (h : ℝ) / d * ((r : ℝ) / d)).sum

/-- Exact rate products require the square of the input denominator. -/
theorem charge_scaled (d h : ℤ) (rates : List ℤ) :
    charge d h rates = ((h * rates.sum : ℤ) : ℝ) / (d : ℝ)^2 := by
  unfold charge
  simp only [div_eq_mul_inv, inv_pow]
  rw [List.sum_map_mul_left, List.sum_map_mul_right, Int.cast_mul, Int.cast_list_sum]
  ring

/-- Compare the two integer numerators before admitting any incoming
credit. Equality passes, including the case of zero stock and zero debit. -/
theorem charge_guard {d : ℤ} (hd : 0 < d) (h cap stock : ℤ) (outgoing : List ℤ) :
    charge d h outgoing ≤ (cap : ℝ) / d * ((stock : ℝ) / d) ↔
      h * outgoing.sum ≤ cap * stock := by
  have hd' : (0 : ℝ) < d := by exact_mod_cast hd
  rw [charge_scaled, div_mul_div_comm, ← sq, div_le_div_iff_of_pos_right (sq_pos_of_pos hd')]
  exact_mod_cast Iff.rfl

/-- Settle from the unrounded numerator, even when the rounded gross
amount would coincide with the old stock. Only the final quotient needs
conversion to the output type. -/
theorem charge_settle {d : ℤ} (hd : 0 < d) (h stock : ℤ) (outgoing incoming : List ℤ) :
    (stock : ℝ) / d - charge d h outgoing + charge d h incoming =
      ((d * stock - h * outgoing.sum + h * incoming.sum : ℤ) : ℝ) / (d : ℝ)^2 := by
  have hd' : (0 : ℝ) < d := by exact_mod_cast hd
  rw [charge_scaled, charge_scaled]
  push_cast
  field_simp
  ring

/-- Neither side of the ledger depends on the order of the packets. -/
theorem charge_order (d h stock cap : ℤ) {a b u v : List ℤ}
    (sent : a.Perm b) (received : u.Perm v) :
    (h * a.sum ≤ cap * stock ↔ h * b.sum ≤ cap * stock) ∧
    d * stock - h * a.sum + h * u.sum = d * stock - h * b.sum + h * v.sum := by
  rw [sent.sum_eq, received.sum_eq]
  exact ⟨Iff.rfl, rfl⟩

/-- If three distinct gross amounts have the same stored value, no
decision and settlement based on that value alone can distinguish them.
With cap one, a shortfall t and exact depletion both pass but leave
different balances. The overdraft is forbidden even with a credit. -/
theorem rounded_gross_collision (round : ℝ → ℝ) {x t : ℝ} (ht : 0 < t)
    (below : round (x - t) = round x) (above : round (x + t) = round x)
    (credit : ℝ) :
    (¬ ∃ accept : ℝ → Prop, accept (round x) ∧ ¬accept (round (x + t))) ∧
    (¬ ∃ settle : ℝ → ℝ, settle (round (x - t)) = t + credit ∧
      settle (round x) = credit) := by
  rw [below, above]
  constructor
  · rintro ⟨_, h, h'⟩
    exact h' h
  · rintro ⟨_, h, h'⟩
    linarith

/-- The three exact packets in the host probe use a tick equal to
2⁻⁵⁴ times the old stock. This also covers a subnormal remainder
when the stock equals 2⁻¹⁰²⁰. The third packet is zero, t or 2t. -/
theorem last_tick {x : ℝ} (hx : 0 < x) (credit : ℝ) :
    let t := x / 2^54
    let debited (p : ℝ) := x/2 + (x/2-t) + p
    debited 0 < x ∧ debited t = x ∧ x < debited (2*t) ∧
      x - debited 0 + credit = t + credit ∧ x - debited t + credit = credit := by
  dsimp only
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> linarith

/-- Independent of amplitude and probe orientation, two positions in an
instantaneous parabolic profile cannot have strictly opposite velocities.
The arguments are enclosed area fractions. -/
theorem profile_sign (peak : ℝ) {s t : ℝ} (hs : s ≤ 1) (ht : t ≤ 1) :
    0 ≤ (peak * (1-s)) * (peak * (1-t)) := by
  rw [mul_mul_mul_comm, ← sq]
  exact mul_nonneg (sq_nonneg _) (mul_nonneg (sub_nonneg.mpr hs) (sub_nonneg.mpr ht))

/-- Conditional readout on a band in enclosed area s = (r/R)². The
neighboring sample range must cover the entire interval up to ε. If the
band boundary cuts an interval, keep both original range limits on each
piece. This assumption does not follow from the sample values. -/
theorem band_bounds {m : ℕ} {x lo hi : ℕ → ℝ} {c : ℝ → ℝ} {ε : ℝ}
    (hc : Continuous c) (hx : ∀ i < m, x i ≤ x (i+1))
    (cover : ∀ i < m, ∀ s ∈ Set.Icc (x i) (x (i+1)),
      lo i - ε ≤ c s ∧ c s ≤ hi i + ε) :
    (∑ i ∈ Finset.range m, lo i * (x (i+1) - x i)) - ε * (x m - x 0) ≤
        (∫ s in (x 0)..(x m), c s) ∧
      (∫ s in (x 0)..(x m), c s) ≤
        (∑ i ∈ Finset.range m, hi i * (x (i+1) - x i)) + ε * (x m - x 0) := by
  have split : (∑ i ∈ Finset.range m, ∫ s in (x i)..(x (i+1)), c s) =
      (∫ s in (x 0)..(x m), c s) :=
    intervalIntegral.sum_integral_adjacent_intervals fun _ _ => hc.intervalIntegrable _ _
  rw [← split, ← Finset.sum_range_sub x m, Finset.mul_sum, ← Finset.sum_sub_distrib,
      ← Finset.sum_add_distrib]
  constructor
  · refine Finset.sum_le_sum fun i hi' => ?_
    have k := Finset.mem_range.mp hi'
    have low := intervalIntegral.integral_mono_on (μ := MeasureTheory.volume) (hx i k)
      (intervalIntegrable_const (c := lo i - ε)) (hc.intervalIntegrable _ _)
      fun s hs => (cover i k s hs).1
    rw [intervalIntegral.integral_const, smul_eq_mul, mul_comm, sub_mul] at low
    exact low
  · refine Finset.sum_le_sum fun i hi' => ?_
    have k := Finset.mem_range.mp hi'
    have high := intervalIntegral.integral_mono_on (μ := MeasureTheory.volume) (hx i k)
      (hc.intervalIntegrable _ _) (intervalIntegrable_const (c := hi i + ε))
      fun s hs => (cover i k s hs).2
    rw [intervalIntegral.integral_const, smul_eq_mul, mul_comm, add_mul] at high
    exact high

/-- A negative rim bound and a separate lower bound on total discharge
would certify the sign of the core and a minimum opposing rate. -/
theorem rim_and_total {core rim u error : ℝ} (h : rim ≤ -u)
    (net : -error ≤ core + rim) (he : 0 ≤ error) (hu : error < u) :
    0 < core ∧ rim < 0 ∧ u - error ≤ min core (-rim) := by
  refine ⟨by linarith, by linarith, le_min ?_ ?_⟩ <;> linarith

/-- Between consecutive cut crossings a band bound is affine in 1/R².
A common upper bound at both ends of any such interval suffices throughout.
Apply the same result to the negative for a lower bound. -/
theorem radius_extremum {s t z a b cap : ℝ} (hs : s ≤ z) (ht : z ≤ t)
    (lo : a*s + b ≤ cap) (hi : a*t + b ≤ cap) : a*z + b ≤ cap := by
  rcases le_total 0 a with ha | ha
  · exact (add_le_add_right (mul_le_mul_of_nonneg_left ht ha) b).trans hi
  · exact (add_le_add_right (mul_le_mul_of_nonpos_left hs ha) b).trans lo

/-- Allow simultaneous axial flows u and v in opposite directions. The
signed net rate alone omits min(u,v) from each end's gross debit. The
quantities can be volumes per step or rates in the same units. -/
theorem gross_from_net (u v : ℝ) :
    min u v + max (u-v) 0 = u ∧ min u v + max (-(u-v)) 0 = v := by
  rcases le_total u v with h | h
  · rw [min_eq_left h, max_eq_right (sub_nonpos.mpr h),
      max_eq_left (neg_nonneg.mpr (sub_nonpos.mpr h))]
    constructor <;> ring
  · rw [min_eq_right h, max_eq_left (sub_nonneg.mpr h),
      max_eq_right (neg_nonpos.mpr (sub_nonneg.mpr h))]
    constructor <;> ring

/-- For one old concentration at each end, counterflow has the same
tracer packet as net flow with a symmetric exchange of min(u,v).
This is an accounting identity, with no molecular diffusion assumed. -/
theorem counterflow_packet {u v : ℝ} (hu : 0 ≤ u) (hv : 0 ≤ v) (a b : ℝ) :
    packet u 0 a b + packet (-v) 0 a b = packet (u-v) (min u v) a b := by
  obtain ⟨l, r⟩ := gross_from_net u v
  unfold packet
  rw [l, r, max_eq_left hu, max_eq_right (neg_nonpos.mpr hu),
    max_eq_right (neg_nonpos.mpr hv), neg_neg, max_eq_left hv]
  ring

/-- Even with fixed stock and cap, a decision based only on net volume
cannot check the outgoing reserve for arbitrary counterflows. Both
witnesses return the same volume and differ in the outward withdrawal. -/
theorem reserve_not_from_net {stock cap : ℝ} (hs : 0 < stock) (hc : 0 ≤ cap) :
    ¬ ∃ accepts : ℝ → Prop, ∀ u v : ℝ, 0 ≤ u → 0 ≤ v →
      (accepts (u-v) ↔ u ≤ cap * stock) := by
  rintro ⟨accepts, rule⟩
  have ha : 0 ≤ cap * stock := mul_nonneg hc hs.le
  have yes := (rule 0 0 le_rfl le_rfl).mpr ha
  have h := (add_pos_of_nonneg_of_pos ha hs).le
  have no := rule _ _ h h
  rw [sub_self] at yes no
  exact (not_le.mpr (lt_add_of_pos_right _ hs)) (no.mp yes)

/-- Sum a signed transfer ledger over selected pools. For one species,
carrier edges stay in the group or entirely outside it, leaving only
conversion across the group boundary. For one node, exchange the roles
of the two edge sets: local reactions cancel and only transport remains.
External port receipts and removals stay on the left in either case. -/
theorem group_balance {P A R : Type*} [DecidableEq P] [Fintype A] [Fintype R]
    (group : Finset P) (a b : A → P) (f : A → ℝ) (d e : R → P) (x : R → ℝ)
    (old new supply loss : P → ℝ) (internal : ∀ i, a i ∈ group ↔ b i ∈ group)
    (settle : ∀ p, new p = old p + supply p - loss p +
      Accounting.nodeChange a b f p + Accounting.nodeChange d e x p) :
    ∑ p ∈ group, (new p - old p - supply p + loss p) =
      ∑ r, ((if e r ∈ group then x r else 0) - (if d r ∈ group then x r else 0)) := by
  have inside : ∑ p ∈ group, Accounting.nodeChange a b f p = 0 := by
    rw [Accounting.region_balance]
    exact Finset.sum_eq_zero fun i _ => by simp [internal i]
  rw [← Accounting.region_balance, ← zero_add (∑ p ∈ group, Accounting.nodeChange d e x p),
    ← inside, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [settle]
  ring

/-- The stationary Y pool in the coupled check sends 3 amol and receives
1/2 amol. A cap just below 3/8 refuses that stage even though its final
balance exceeds 5 amol. Both outgoing packets count before credits. -/
theorem hook_debit (cap : ℝ) :
    ((3:ℝ)/2 + 3/2 ≤ cap * 8 ↔ 3/8 ≤ cap) ∧
    (8:ℝ) - 3/2 - 3/2 + 1/2 = 11/2 ∧ ((3:ℝ) - 1/2) / 8 < 3/8 := by
  refine ⟨by constructor <;> intro h <;> linarith, ?_⟩
  norm_num

/-- Dividing the amount defect by the actual remaining volume gives the
concentration error before a final rounding of the quotient. -/
theorem concentration_defect {w : ℝ} (hw : 0 < w) (x c : ℝ) :
    |x / w - c| = |x - c * w| / w := by
  have e : x / w - c = (x - c*w) / w := by field_simp; ring
  rw [e, abs_div, abs_of_pos hw]

/-- A positive withdrawal reserve bounds amplification of supplied absolute
errors. The reference endpoint has volume v - debit + credit and concentration
c. Volume and debit are in pL, x in amol and readout in micromolar. The
readout allowance includes any final rounding of the quotient. -/
theorem reserve_readout {cap v debit credit x c w readout ε δ ρ : ℝ}
    (hc : cap ≤ 1) (hv : 0 ≤ v) (hd : debit ≤ cap * v) (hi : 0 ≤ credit)
    (margin : δ < (1-cap)*v)
    (volume : |w - (v - debit + credit)| ≤ δ)
    (mass : |x - c * (v - debit + credit)| ≤ ε)
    (reported : |readout - x / w| ≤ ρ) :
    0 < w ∧ |readout - c| ≤ ρ + (ε + |c| * δ) / ((1-cap)*v - δ) := by
  have floor := (reserve_floor hc hv hd hi).2
  have lower : (1-cap)*v - δ ≤ w := by linarith only [floor, (abs_le.mp volume).1]
  have pos := sub_pos.mpr margin
  have hw := pos.trans_le lower
  have defect : |x - c*w| ≤ ε + |c| * δ := by
    rw [show x - c*w = (x - c*(v - debit + credit)) - c*(w - (v - debit + credit)) by ring]
    apply (abs_sub _ _).trans
    rw [abs_mul]
    exact add_le_add mass (mul_le_mul_of_nonneg_left volume (abs_nonneg _))
  refine ⟨hw, (abs_sub_le readout (x/w) c).trans (add_le_add reported ?_)⟩
  rw [concentration_defect hw]
  exact div_le_div₀ ((abs_nonneg _).trans defect) defect pos lower

/-- With a full withdrawal cap, an arbitrarily small absolute amount
defect t can leave a fixed concentration error. Start with one pL and
one amol. The exact remaining volume is 4t and the reported amount 5t. -/
theorem near_dry {t : ℝ} (ht : 0 < t) (small : 5*t ≤ 1) :
    1 - 4*t ∈ Set.Icc (0 : ℝ) 1 ∧ 1 - 5*t ∈ Set.Icc (0 : ℝ) 1 ∧
    |5*t - 4*t| = t ∧ 5*t / (4*t) - 1 = 1/4 := by
  refine ⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩, ?_, ?_⟩
  · rw [show 5*t - 4*t = t by ring, abs_of_pos ht]
  · field_simp
    ring

/-- Take the unit to be one binary64 tick in [1/2,1). For a withdrawal
of 1 - n ticks and a 3:1 split, the exact core share (when in this binade)
fits that grid exactly when 4 divides n. The rim fits a finer grid. -/
theorem core_ticks (n : ℤ) :
    (∃ k : ℤ, 4*k = 3*(2^53 - n)) ↔ 4 ∣ n := by
  constructor
  · rintro ⟨k, hk⟩
    omega
  · rintro ⟨k, rfl⟩
    exact ⟨3*(2^51 - k), by ring⟩

/-- A mixed donor loses a volume q, and both chambers start at c.
Using the same amount p at both ends conserves mass exactly, but the
donor and receiver concentration errors have opposite signs and different
denominators. In particular, uniformity requires p = c*q. -/
theorem mixed_split {v w q : ℝ} (hv : 0 < v - q) (hw : 0 < w + q) (c p : ℝ) :
    (c*v - p) + (c*w + p) = c*(v+w) ∧
    (c*v - p)/(v-q) - c = (c*q - p)/(v-q) ∧
    (c*w + p)/(w+q) - c = -(c*q - p)/(w+q) ∧
    ((c*v - p)/(v-q) = c ↔ p = c*q) := by
  refine ⟨by ring, ?_, ?_, ?_⟩
  · field_simp
    ring
  · field_simp
    ring
  · rw [div_eq_iff hv.ne']
    constructor <;> intro h <;> linarith

/-- Recover the intended amount across two layers from the rounded
volumes u, v and rounded amounts x, y. Carry both product residuals
and the omitted volume at concentration c. No floating point exactness
assumption is implicit in this real identity. -/
theorem split_correction (q c u v x y : ℝ) :
    x + y + (c*u - x) + (c*v - y) + c*(3*q/4 - u) + c*(q/4 - v) = c*q := by
  ring

/-- At c = 3/2, q = 1 - 2⁻⁵³, even a single product rounded to
3/2 - 2⁻⁵² leaves 2 µM instead of 1.5. Retaining its low part at
both ends gives uniform concentrations in exact arithmetic. -/
theorem single_product_drain :
    let q : ℝ := 1 - 1/2^53
    let p : ℝ := 3/2 - 1/2^52
    let r := 3/2*q - p
    (3/2 - p)/(1-q) = 2 ∧ r = 1/2^54 ∧
    (3/2 - (p+r))/(1-q) = 3/2 ∧ (3/2 + (p+r))/(1+q) = 3/2 := by
  norm_num

end CellsProofs.Tissue.TubeTransport
