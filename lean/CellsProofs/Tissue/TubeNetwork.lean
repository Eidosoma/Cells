import CellsProofs.Tissue.ReservoirFaceBalance
import Mathlib.Tactic.FieldSimp

/-! # Hydraulic power and changing wall rest volume (FR-67)

Pressure times volume is in fJ for Pa and pL. A port supplies positive flow.
Edge flow is signed from tail to head. The graph may have parallel edges
and multiple components. A flow solution is assumed, with no numerical
linear-solver or conditioning assumption hidden in the balance law.
-/

namespace CellsProofs.Tissue.TubeNetwork

open scoped BigOperators
open CellsProofs.Tissue.ReservoirFaceBalance (face_power)

noncomputable section

variable {N E : Type*} [DecidableEq N] [Fintype E]

/-- Liquid not stored at a node leaves through its oriented incident edges. -/
def Balance (tail head : E → N) (s u : N → ℝ) (q : E → ℝ) : Prop :=
  ∀ i, s i - u i = ∑ e, ((if i = tail e then q e else 0) -
    (if i = head e then q e else 0))

variable [Fintype N] {tail head : E → N} {s u p : N → ℝ} {q g : E → ℝ}

theorem volume_rate (balance : Balance tail head s u q) :
    ∑ i, u i = ∑ i, s i := by
  have h := face_power (fun _ => 1) (fun i => s i - u i) tail head q balance
  simpa [Finset.sum_sub_distrib, sub_eq_zero, eq_comm] using h

/-- The potential-drop identity for a reservoir face also works for a
hydraulic link. The division by conductance does not use a flow sign. -/
theorem pressure_power (balance : Balance tail head s u q)
    (hg : ∀ e, 0 < g e) (flow : ∀ e, q e = g e * (p (tail e) - p (head e))) :
    ∑ i, p i * (s i - u i) = ∑ e, q e ^ 2 / g e := by
  rw [face_power p (fun i => s i - u i) tail head q balance]
  refine Finset.sum_congr rfl fun e _ => ?_
  rw [flow e]
  field_simp [(hg e).ne']
  ring

theorem liquid_dissipation (q : E → ℝ) (hg : ∀ e, 0 < g e) :
    0 ≤ ∑ e, q e ^ 2 / g e :=
  Finset.sum_nonneg fun e _ => div_nonneg (sq_nonneg _) (hg e).le

/-- Subtract two solutions with the same data. Either the pressure or
the injection is fixed at each node. A wall's pressure difference is a
positive multiple of its storage-rate difference. Rigid nodes have zero
storage rate. Hence each edge flow is unique even with floating gauges. -/
theorem discharge_unique {s' u' p' : N → ℝ} {q' : E → ℝ}
    (balance : Balance tail head s u q) (other : Balance tail head s' u' q')
    (hg : ∀ e, 0 < g e) (flow : ∀ e, q e = g e * (p (tail e) - p (head e)))
    (flow' : ∀ e, q' e = g e * (p' (tail e) - p' (head e)))
    (boundary : ∀ i, p i = p' i ∨ s i = s' i)
    (wall : ∀ i, 0 ≤ (p i - p' i) * (u i - u' i)) :
    q = q' := by
  have db : Balance tail head (s - s') (u - u') (q - q') := by
    intro i
    simp only [Pi.sub_apply]
    rw [sub_sub_sub_comm, balance i, other i, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun e _ => ?_
    split_ifs <;> ring
  have df : ∀ e, (q - q') e = g e * ((p - p') (tail e) - (p - p') (head e)) := by
    intro e
    simp only [Pi.sub_apply, flow e, flow' e]
    ring
  have hzero : (∑ e, (q - q') e ^ 2 / g e) = 0 := by
    apply le_antisymm _ (liquid_dissipation _ hg)
    rw [← pressure_power db hg df]
    apply Finset.sum_nonpos
    intro i _
    simp only [Pi.sub_apply]
    rcases boundary i with h | h
    · simp [h]
    · rw [h, sub_self, zero_sub, mul_neg]
      exact neg_nonpos.mpr (wall i)
  have hz := (Finset.sum_eq_zero_iff_of_nonneg
    (fun e _ => div_nonneg (sq_nonneg ((q - q') e)) (hg e).le)).mp hzero
  funext e
  simpa [(hg e).ne', sub_eq_zero] using hz e (Finset.mem_univ e)

/-- A common pressure offset cancels before multiplication by conductance.
The inputs to this identity are the imposed pressures. -/
theorem shift_invariant (g a b offset : ℝ) :
    g * ((a - offset) - (b - offset)) = g * (a - b) := by ring

/-- A fixed wall law supplies the monotonicity used for uniqueness. -/
theorem wall_monotone {h c η : ℝ} (hh : 0 < h) (hc : 0 < c) (hd : 0 ≤ η)
    (base u v : ℝ) :
    0 ≤ ((base + (η + h / (2*c)) * u) - (base + (η + h / (2*c)) * v)) * (u - v) := by
  have hz : 0 ≤ η + h / (2*c) := by positivity
  convert mul_nonneg hz (sq_nonneg (u - v)) using 1
  ring

def energy (v r c : ℝ) : ℝ := (v - r) ^ 2 / (2*c)

/-- At rest and with fixed loads, a single constant compliance makes
successive volume changes proportional to their pressure increments. -/
theorem static_increments {c : ℝ} (hc : 0 < c) (base v₀ v₁ v₂ : ℝ) :
    (v₁ - v₀) * ((base + v₂/c) - (base + v₁/c)) =
    (v₂ - v₁) * ((base + v₁/c) - (base + v₀/c)) := by
  field_simp [hc.ne']
  ring

/-- The wall work due to a change of rest volume uses the mean elastic
pressure. The pressure load and the work of the active wall are signed. -/
theorem wall_work (h v r r' u exterior active η : ℝ) {c : ℝ} (hc : 0 < c)
    {p : ℝ} (hp : p = active + exterior + (v - (r+r')/2)/c + (η + h/(2*c))*u) :
    h * (p * u) + (-h * exterior * u - h * active * u -
        ((v-r) + (v+h*u-r')) / (2*c) * (r'-r)) =
      (energy (v+h*u) r' c - energy v r c) + h * η * u^2 := by
  rw [hp]
  unfold energy
  field_simp [hc.ne']
  ring

theorem wall_dissipation {h η : ℝ} (hh : 0 ≤ h) (hd : 0 ≤ η) (u : ℝ) :
    0 ≤ h * η * u^2 := mul_nonneg (mul_nonneg hh hd) (sq_nonneg _)

/-- Apply `wall_work` at each compliant node. For a node without a wall,
`u`, extra work, energy change and wall heat are all zero. -/
theorem step_work (h : ℝ) (extraWork storedChange wallHeat : N → ℝ)
    (balance : Balance tail head s u q)
    (hg : ∀ e, 0 < g e) (flow : ∀ e, q e = g e * (p (tail e) - p (head e)))
    (localWork : ∀ i, h * (p i * u i) + extraWork i = storedChange i + wallHeat i) :
    h * (∑ i, p i * s i) + ∑ i, extraWork i =
      (∑ i, storedChange i) + h * (∑ e, q e ^ 2 / g e) + ∑ i, wallHeat i := by
  rw [← pressure_power balance hg flow]
  have hw := Finset.sum_congr (rfl : (Finset.univ : Finset N) = Finset.univ)
    (fun i _ => localWork i)
  simp only [Finset.sum_add_distrib, ← Finset.mul_sum] at hw
  simp only [mul_sub, Finset.sum_sub_distrib]
  linarith only [hw]

/-- An independently checkable wall between two pressure ports. Eliminate
the pressure using the original load and resistance before testing volume. -/
theorem two_port_rate {left right z load s a b p u : ℝ}
    (hl : 0 < left) (hr : 0 < right) (hz : 0 < z)
    (wall : p = load + z * u) (flow : u = s + left * (a-p) + right * (b-p)) :
    u = (s + left * (a-load) + right * (b-load)) / (1 + (left+right)*z) := by
  apply (eq_div_iff (by positivity : 1 + (left+right)*z ≠ 0)).mpr
  rw [wall] at flow
  linarith only [flow]

/-- Both imposed pressures can be represented exactly while a lost wall
load changes the depletion decision. Time and initial volume are 1 s
and 1/2 pL. The exact trial must be rejected. -/
theorem depleted_wall {p u : ℝ}
    (wall : p = 1/2^44 + (1/2^45)*u)
    (flow : u = -1 + (1/2^10)*(1024-p) + 2^45*(0-p)) :
    1/2 + u < 0 := by
  rw [two_port_rate (by norm_num) (by norm_num) (by norm_num) wall flow]
  norm_num

/-- Two loops sharing the edge C→B. The port pressures are a and d, C
has no storage and B stores at rate u. Eliminating C reduces five edges
to a single conductance 31/8 and pressure (19a+12d)/31 as seen from B. -/
theorem bridge_reduction {a b c d u : ℝ}
    (rigid : 3*(a-c) = (c-b) + 4*(c-d))
    (store : u = 2*(a-b) + (c-b) - (b-d)) :
    c = (3*a+b+4*d)/8 ∧ u = (31/8) * ((19*a+12*d)/31 - b) := by
  constructor <;> linarith

/-- At fixed rest, load and port pressure the time constant is compliance
times the sum of hydraulic resistance and wall drag. The multiplier acts
on displacement from the pressure-dependent equilibrium. -/
theorem wall_relaxation {g c η h pin load rest v u p : ℝ}
    (hg : 0 < g) (hc : 0 < c) (hd : 0 ≤ η) (hh : 0 < h)
    (flow : u = g * (pin - p))
    (wall : p = load + (v-rest)/c + (η + h/(2*c))*u) :
    v + h*u - (rest + c*(pin-load)) =
      (2*c*(1/g+η) - h) / (2*c*(1/g+η) + h) * (v - (rest + c*(pin-load))) := by
  have hp : pin = p + u/g := by
    rw [flow, mul_div_cancel_left₀ _ hg.ne']
    ring
  have denom : 0 < 2*c*(1/g+η) + h := by positivity
  rw [div_mul_eq_mul_div, eq_div_iff denom.ne', hp, wall]
  field_simp
  ring

/-- Strict contraction at any positive step still permits crossing the
equilibrium. The exact crossing threshold is twice the time constant. -/
theorem midpoint_multiplier {τ h : ℝ} (ht : 0 < τ) (hh : 0 < h) :
    |(2*τ-h)/(2*τ+h)| < 1 ∧ ((2*τ-h)/(2*τ+h) < 0 ↔ 2*τ < h) := by
  have hd : 0 < 2*τ+h := by positivity
  rw [abs_lt, lt_div_iff₀ hd, div_lt_iff₀ hd, div_lt_iff₀ hd]
  constructor
  · constructor <;> linarith
  · constructor <;> intro h₁ <;> linarith

/-- The pressure ports keep driving the bridge after B stops moving.
Eliminating the interior pressures isolates this steady heat from the
extra hydraulic dissipation due to storage. -/
theorem bridge_heat {a b c d u : ℝ}
    (rigid : 3*(a-c) = (c-b) + 4*(c-d))
    (store : u = 2*(a-b) + (c-b) - (b-d)) :
    2*(a-b)^2 + 3*(a-c)^2 + (c-b)^2 + (b-d)^2 + 4*(c-d)^2 =
      (75/31)*(a-d)^2 + (8/31)*u^2 := by
  obtain ⟨hc, hu⟩ := bridge_reduction rigid store
  rw [hc, hu]
  ring

/-- A pressure port feeding one wall, with no other supply. Clear the
positive denominator before testing the endpoint. The sign test uses
the original pressures and both rest volumes, even during activation. -/
theorem wall_positive_iff {g c η h pin exterior active r r' v u p : ℝ}
    (hg : 0 < g) (hc : 0 < c) (hd : 0 ≤ η) (hh : 0 < h)
    (flow : u = g * (pin - p))
    (wall : p = active + exterior + (v - (r+r')/2)/c + (η + h/(2*c))*u) :
    0 < v + h*u ↔
      0 < (2*c + g*(2*c*η-h))*v + h*g*(r+r' + 2*c*(pin-exterior-active)) := by
  have hp : 0 < 2*c + g*(2*c*η+h) := by positivity
  rw [wall] at flow
  field_simp at flow
  rw [← mul_pos_iff_of_pos_left hp]
  have eq : (2*c + g*(2*c*η+h))*(v + h*u) =
      (2*c + g*(2*c*η-h))*v + h*g*(r+r' + 2*c*(pin-exterior-active)) := by
    linear_combination h * flow
  rw [eq]

/-- Two compliant chambers linked by conductance k. The other incident
conductances to fixed ports sum to g and d. U and V are the net inflows
at zero wall rates, including the link at the two unloaded pressures.
The midpoint pressure increments z*u and w*v change both rows.
The determinant stays positive even with no ports. -/
theorem paired_rates {g d k z w U V u v : ℝ}
    (hg : 0 ≤ g) (hd : 0 ≤ d) (hk : 0 ≤ k) (hz : 0 < z) (hw : 0 < w)
    (a : u = U - (g+k)*z*u + k*w*v) (b : v = V - (d+k)*w*v + k*z*u) :
    let D := (1 + g*z)*(1 + d*w) + k*z*(1 + d*w) + k*w*(1 + g*z)
    0 < D ∧ u = ((1 + (d+k)*w)*U + k*w*V)/D ∧
      v = ((1 + (g+k)*z)*V + k*z*U)/D := by
  intro D
  have h : 0 < D := by unfold D; positivity
  refine ⟨h, (eq_div_iff h.ne').mpr ?_, (eq_div_iff h.ne').mpr ?_⟩
  · unfold D
    linear_combination (1+(d+k)*w)*a + k*w*b
  · unfold D
    linear_combination (1+(g+k)*z)*b + k*z*a

/-- In the two-loop example the total rises while the first wall drains.
Both pressure loads include a change of rest volume during the step. -/
theorem paired_bridge {p q u v : ℝ}
    (first : p = 25/8 + u/4) (second : q = 25/16 + v/4)
    (a : u = (4-p) - (p-1)/4 - (p-q))
    (b : v = (4-q)/2 - (q-1)/4 + (p-q)) :
    p = 3 ∧ q = 2 ∧ u = -1/2 ∧ v = 7/4 ∧
      16 + u/2 = 63/4 ∧ 12 + v/2 = 103/8 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> linarith

end
end CellsProofs.Tissue.TubeNetwork
