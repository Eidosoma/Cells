import CellsProofs.Tissue.TubeNetwork
import CellsProofs.Tissue.TubeTransport

/-! # Returning liquid volume, pressure work and tracer transport (FR-67)

Integrate signed flow over a finite sequence of steps. For fixed relative
conductances, the integrated flows obey the same network equations. With
no net storage and no imposed difference in pressure integrated with
the common conductance factor as weight, each edge carries zero net
liquid. Individual strokes can still dissipate
energy and exchange tracer. Changing relative conductances between
strokes can give net transport at equal port pressures.

Time is in seconds, volume in pL, pressure in Pa, work in fJ and tracer
in amol. The energy cost of changing a conductance is outside the model.
-/

namespace CellsProofs.Tissue.TubeCycle
open CellsProofs.Tissue.TubeNetwork
noncomputable section

variable {T N E : Type*} [Fintype T] [Fintype E] [DecidableEq N]

/-- Time integral of a sequence of rates held fixed within each step. -/
def total {α : Type*} (h : T → ℝ) (x : T → α → ℝ) (i : α) : ℝ :=
  ∑ t, h t * x t i

variable {tail head : E → N} {s u p : T → N → ℝ} {q : T → E → ℝ} {g : E → ℝ}

/-- The entire sequence can be balanced as a single volume transfer. -/
theorem total_balance (h : T → ℝ) (step : ∀ t, Balance tail head (s t) (u t) (q t)) :
    Balance tail head (total h s) (total h u) (total h q) := by
  intro i
  unfold total
  rw [← Finset.sum_sub_distrib]
  simp_rw [← mul_sub, fun t => step t i, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun e _ => ?_
  split_ifs <;> simp_all only [ite_true, ite_false, mul_sub, mul_zero,
    Finset.sum_sub_distrib, Finset.sum_const_zero]

omit [Fintype E] [DecidableEq N] in
/-- Even a time-dependent common conductance factor a can be absorbed
into the pressure integral. Relative conductances must stay fixed. -/
theorem total_flow (h a : T → ℝ)
    (flow : ∀ t e, q t e = a t * g e * (p t (tail e) - p t (head e))) (e : E) :
    total h q e = g e *
      (total (fun t => h t * a t) p (tail e) - total (fun t => h t * a t) p (head e)) := by
  unfold total
  rw [← Finset.sum_sub_distrib, Finset.mul_sum]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [flow t e]
  ring

/-- No pumping by storage alone. At each node either the net injection
is zero or the weighted pressure integral equals the common reference.
The individual port flows and stored volumes may vary during the cycle. -/
theorem no_net_liquid [Fintype N] (h a : T → ℝ) (ref : ℝ)
    (step : ∀ t, Balance tail head (s t) (u t) (q t)) (hg : ∀ e, 0 < g e)
    (flow : ∀ t e, q t e = a t * g e * (p t (tail e) - p t (head e)))
    (returned : ∀ i, total h u i = 0)
    (boundary : ∀ i, total (fun t => h t * a t) p i = ref ∨ total h s i = 0) :
    (∀ e, total h q e = 0) ∧ (∀ i, total h s i = 0) := by
  have bal := total_balance h step
  have zero : Balance tail head (fun _ => 0) (fun _ => 0) (fun _ => 0) := by
    intro i
    simp
  have net := discharge_unique bal zero hg (total_flow h a flow)
    (p' := fun _ => ref) (fun _ => by simp) boundary (fun i => by simp [returned i])
  refine ⟨congrFun net, fun i => ?_⟩
  simpa [net, returned i] using bal i

omit [Fintype E] [DecidableEq N] in
/-- Integrated flow and conductance bound liquid dissipation from
below on a single edge. Pulsations can dissipate energy even when the
flow measurement integrates to zero. This bound also allows varying g. -/
theorem liquid_floor {h g : T → ℝ} (q : T → ℝ)
    (ht : ∀ t, 0 < h t) (hg : ∀ t, 0 < g t) :
    (∑ t, h t * q t)^2 / (∑ t, h t * g t) ≤ ∑ t, h t * (q t)^2 / g t := by
  refine (Finset.sq_sum_div_le_sum_sq_div Finset.univ (fun t => h t * q t)
    (g := fun t => h t * g t) (fun t _ => mul_pos (ht t) (hg t))).trans_eq ?_
  refine Finset.sum_congr rfl fun t _ => ?_
  field_simp [(ht t).ne', (hg t).ne']
  ring

/-- Over a complete cycle the elastic increments telescope. Include
all work terms, including the work of moving the rest volume. -/
theorem closed_work (n : ℕ) (energyAt work liquid wall : ℕ → ℝ)
    (step : ∀ i < n, work i = energyAt (i+1) - energyAt i + liquid i + wall i)
    (closed : energyAt n = energyAt 0) :
    (∑ i ∈ Finset.range n, work i) =
      (∑ i ∈ Finset.range n, liquid i) + ∑ i ∈ Finset.range n, wall i := by
  rw [Finset.sum_congr rfl (fun i hi => step i (Finset.mem_range.mp hi)),
    Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_range_sub, closed, sub_self, zero_add]

/-- Between equal zero-pressure ports, orient both edges from left to
right. Positive storage draws liquid from both sides. -/
theorem port_split {a b p left right u : ℝ} (ha : 0 < a) (hb : 0 < b)
    (l : left = a * (0 - p)) (r : right = b * (p - 0)) (bal : u = left - right) :
    left = a / (a+b) * u ∧ right = -(b / (a+b)) * u ∧
    left^2 / a + right^2 / b = u^2 / (a+b) := by
  rw [bal, l, r]
  have hs := add_pos ha hb
  refine ⟨?_, ?_, ?_⟩ <;> field_simp <;> ring

/-- Move x pL in and back out. At equal pressures the net volume
through either edge is determined by the change in the left share.
The shares are conductance fractions from port_split. -/
theorem switched_volume (x fill drain : ℝ) :
    fill*x + drain*(-x) = (fill-drain)*x ∧
    -(1-fill)*x + -(1-drain)*(-x) = (fill-drain)*x := by
  constructor <;> ring

/-- For a single wall, fitting a positive drag cannot reduce a
relaxation time below that implied by the hydraulic resistance alone. -/
theorem drag_floor {τ C R η : ℝ} (hc : 0 < C) (hd : 0 ≤ η)
    (relation : τ = C * (R + η)) :
    R ≤ τ / C ∧ (τ / C = R ↔ η = 0) := by
  rw [relation, mul_div_cancel_left₀ _ hc.ne']
  exact ⟨le_add_of_nonneg_right hd, add_eq_left⟩

/-- With two resistances and the same wall, the extra pressure-decay
time determines compliance independently of the common drag. -/
theorem two_loads {τ₁ τ₂ C R₁ R₂ η : ℝ} (different : R₁ ≠ R₂)
    (a : τ₁ = C * (R₁ + η)) (b : τ₂ = C * (R₂ + η)) :
    (τ₂ - τ₁) / (R₂ - R₁) = C := by
  rw [a, b, div_eq_iff (sub_ne_zero.mpr different.symm)]
  ring

/-- In the assumed instantaneous parabola the center value and the
inward slope at the rim (area coordinate s) have the same multiplier.
A lag between these signals lies outside this profile assumption. -/
theorem synchronous_profile (q : ℝ) :
    (2*q * (1-(0:ℝ))) = 2*q ∧ HasDerivAt (fun s : ℝ => 2*q * (1-s)) (-(2*q)) 1 := by
  refine ⟨by ring, ?_⟩
  simpa using (((hasDerivAt_id' (1:ℝ)).const_sub 1).const_mul (2*q))

/-- Start with equal layer concentrations c, fill with x pL of tracer-free
liquid, then drain x pL using the post-fill concentrations. During fill the radial
transfer is x/4 from core to rim. During drainage it stays internal.
No interlayer mixing between strokes and no diffusive or chemical transfers.
The donor reserve on each stroke must be checked separately. -/
theorem layer_wash {V x c : ℝ} (hv : 0 < V) (hx : 0 < x) (hc : 0 < c) :
    let cross := TubeTransport.packet (x/4) 0 c c
    let core := (c*V/2 - cross) / ((V+x)/2)
    let rim := (c*V/2 + cross) / ((V+x)/2)
    let washed := 3*x/4 * core + x/4 * rim
    let mixed := x * (c*V / (V+x))
    washed = c*x*(V-x/4)/(V+x) ∧ mixed - washed = c*x^2/(4*(V+x)) ∧
      washed < mixed := by
  rw [TubeTransport.uniform_packet]
  dsimp only
  have hp : 0 < V+x := add_pos hv hx
  refine ⟨?_, ?_⟩
  · field_simp
    ring
  have diff :
      x * (c*V / (V+x)) -
        (3*x/4 * ((c*V/2 - x/4*c) / ((V+x)/2)) + x/4 * ((c*V/2 + x/4*c) / ((V+x)/2)))
        = c*x^2/(4*(V+x)) := by field_simp; ring
  exact ⟨diff, sub_pos.mp (diff.symm ▸ (by positivity : 0 < c*x^2/(4*(V+x))))⟩

/-- The ratio and product guards are equivalent over the reals.
For binary64 inputs the exact product can lie between adjacent words. -/
theorem cap_forms {stock : ℝ} (hs : 0 < stock) (debit cap : ℝ) :
    debit / stock ≤ cap ↔ debit ≤ cap * stock := div_le_iff₀ hs

/-- The binary64 input called 2.7 exceeds three times the binary64
input called 0.9 by exactly 2⁻⁵³. A single transfer suffices. -/
theorem cap_witness :
    let debit : ℝ := 3039929748475085 / 1125899906842624
    let cap : ℝ := 8106479329266893 / 9007199254740992
    debit - cap * 3 = 1 / 2^53 ∧ ¬ (debit / 3 ≤ cap) := by
  norm_num

/-- Invert the actual midpoint step. The observed value is the
ratio of final to initial departure from equilibrium. It can be
negative for a long step, so a logarithmic decay fit is unsuitable. -/
theorem recover_time {τ h z : ℝ} (ht : 0 < τ) (hh : 0 < h)
    (step : z = (2*τ-h)/(2*τ+h)) :
    h * (1+z) / (2*(1-z)) = τ := by
  have hz := (abs_lt.mp (midpoint_multiplier ht hh).1).2
  rw [← step] at hz
  have hp : 0 < 2*(1-z) := by linarith
  rw [div_eq_iff hp.ne']
  have hd : 0 < 2*τ+h := by positivity
  rw [eq_div_iff hd.ne'] at step
  linarith only [step]

/-- Two distinct hydraulic loads predict a third decay time without
fitting either the compliance or the wall drag to that third record. -/
theorem three_loads {τ₁ τ₂ τ₃ C R₁ R₂ R₃ η : ℝ} (different : R₁ ≠ R₂)
    (a : τ₁ = C * (R₁ + η)) (b : τ₂ = C * (R₂ + η)) (c : τ₃ = C * (R₃ + η)) :
    τ₁ + (τ₂ - τ₁) / (R₂ - R₁) * (R₃ - R₁) = τ₃ := by
  rw [two_loads different a b, a, c]
  ring

/-- With n identical parallel chambers at equal pressure and sharing
the flow equally, compliance adds and each local drag sees 1/n of
the outlet flow. The outlet itself carries the entire flow. -/
theorem parallel_time {n : ℝ} (hn : 0 < n) (C R η : ℝ) :
    (n*C) * (R + η/n) = C * (n*R + η) := by
  field_simp
  ring

/-- The signed discrepancy for one, three and six parallel chambers
is insensitive to a common offset in the time constants. An absolute
per-value error allowance ε gives an absolute allowance 5ε. -/
theorem parallel_residual {t₁ t₃ t₆ C R η ε : ℝ}
    (a : |t₁ - C*(R+η)| ≤ ε) (b : |t₃ - C*(3*R+η)| ≤ ε)
    (c : |t₆ - C*(6*R+η)| ≤ ε) :
    |t₆ - (t₁ + (t₃ - t₁)/2 * 5)| ≤ 5*ε := by
  rw [abs_le] at *
  constructor <;> linarith only [a.1, a.2, b.1, b.2, c.1, c.2]

/-- A recovered time can be very sensitive to rounding of the volume
when the midpoint multiplier is near 1. This identity also proves
monotonicity for the error interval used by the driver. -/
theorem time_interval {h x y : ℝ} (hh : 0 < h) (order : x ≤ y) (hy : y < 1) :
    let t := fun z : ℝ => h * (1+z) / (2*(1-z))
    t y - t x = h * (y-x) / ((1-x)*(1-y)) ∧ t x ≤ t y := by
  have hx := order.trans_lt hy
  have hp := sub_pos.mpr hx
  have hq := sub_pos.mpr hy
  intro t
  have d : t y - t x = h * (y-x) / ((1-x)*(1-y)) := by
    dsimp [t]
    field_simp
    ring
  refine ⟨d, sub_nonneg.mp ?_⟩
  rw [d]
  exact div_nonneg (mul_nonneg hh.le (sub_nonneg.mpr order)) (mul_pos hp hq).le

/-- Equal bores with lengths in the ratio 1:2:4 have outlet
resistances r, 2r and 4r. The same k converts a time constant
to the time for a specified fractional pressure drop at each load.
Any fixed extra resistance can be absorbed into η. -/
theorem length_residual {t₁ t₂ t₄ k C r η ε : ℝ}
    (a : |t₁ - k*C*(r+η)| ≤ ε) (b : |t₂ - k*C*(2*r+η)| ≤ ε)
    (c : |t₄ - k*C*(4*r+η)| ≤ ε) :
    |t₄ - (t₁ + 3*(t₂ - t₁))| ≤ 6*ε := by
  rw [abs_le] at *
  constructor <;> linarith only [a.1, a.2, b.1, b.2, c.1, c.2]

/-- The pulse has ended. For an exponential pressure drop above the
outlet, the crossing time at fraction f uses no peak calibration.
Here τ is the continuous decay time in seconds. -/
theorem pressure_fraction {peak τ f : ℝ}
    (hp : 0 < peak) (ht : 0 < τ) (hf : 0 < f) (t : ℝ) :
    peak * Real.exp (-t / τ) = peak * f ↔ t = (-Real.log f) * τ := by
  rw [mul_right_inj' hp.ne']
  constructor
  · intro h
    have hl := congrArg Real.log h
    rw [Real.log_exp, div_eq_iff ht.ne'] at hl
    rw [neg_mul, ← hl, neg_neg]
  · rintro rfl
    rw [neg_mul, neg_neg, mul_div_cancel_right₀ _ ht.ne', Real.exp_log hf]

/-- For an initially relaxed constant-compliance chamber, the injected
volume equals the stored increment plus any volume that has already left.
Using the injection as the stored volume overestimates C if outflow is
positive. The pressure must be the elastic pressure increment. -/
theorem pulse_storage {pulse escaped peak C : ℝ}
    (hp : 0 < peak) (he : 0 < escaped) (mass : pulse = C*peak + escaped) :
    pulse / peak - C = escaped / peak ∧ C < pulse / peak := by
  rw [mass, add_div, mul_div_cancel_right₀ _ hp.ne']
  exact ⟨by ring, lt_add_of_pos_right _ (div_pos he hp)⟩

end
end CellsProofs.Tissue.TubeCycle
