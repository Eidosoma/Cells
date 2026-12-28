import CellsProofs.Chemistry.IdealFluxDerivative
import CellsProofs.Chemistry.ReactionSpectralBound
import Mathlib.Analysis.SpecialFunctions.Log.Deriv

/-! # Passive relaxation for arbitrary perturbations

At a positive equilibrium with fixed volume, write the stock perturbation
as n v. Thus v is a perturbation of log activity. The stock rate has
derivative −n L v. The norm used below is squared and weighted by n.
The step result concerns the linearization, with no eigenbasis hypothesis.
-/

namespace CellsProofs.Chemistry.ReactionRelaxation

open ReactionSpectralBound
open scoped BigOperators

noncomputable section
variable {S R : Type*} [Fintype S] [Fintype R]

/-- L is the positive relaxation operator in log coordinates, in 1/s. -/
def relax (ν : R → S → ℝ) (j : R → ℝ) (n v : S → ℝ) (s : S) : ℝ :=
  (∑ r, j r * ν r s * affinity ν v r) / n s

/-- A stock path with tangent n v at fixed positive reference stock has
log-activity tangent v. -/
theorem log_tangent {a : ℝ → ℝ} {x v ref : ℝ}
    (ha : HasDerivAt a (a x * v) x) (hp : 0 < a x) (hr : 0 < ref) :
    HasDerivAt (fun t => Real.log (a t / ref)) v x := by
  have h := (ha.div_const ref).log (div_pos hp hr).ne'
  convert h using 1
  field_simp [hp.ne', hr.ne']

/-- The derivative of an ideal route at a tie is minus its one-way
turnover times the change in products-minus-reactants log activity.
The standard bias is fixed. The common scale may vary. -/
theorem route_tangent (α β : S → ℝ) (δ : ℝ) {u : S → ℝ → ℝ}
    {scale : ℝ → ℝ} {x ds : ℝ} {v : S → ℝ}
    (hu : ∀ s, HasDerivAt (u s) (v s) x) (hs : HasDerivAt scale ds x)
    (tie : ∑ s, α s * u s x = (∑ s, β s * u s x) + δ) :
    HasDerivAt (fun t => IdealFluxDerivative.signed (∑ s, α s * u s t)
      ((∑ s, β s * u s t) + δ) (scale t))
      (-(scale x * Real.exp (∑ s, α s * u s x)) * ∑ s, (β s - α s) * v s) x := by
  have f := HasDerivAt.sum (u := Finset.univ) fun s _ => (hu s).const_mul (α s)
  have b := HasDerivAt.sum (u := Finset.univ) fun s _ => (hu s).const_mul (β s)
  have h := IdealFluxDerivative.log_columns f b (hasDerivAt_const x δ) hs tie
  convert h using 1
  simp only [sub_mul, Finset.sum_sub_distrib]
  ring

/-- Sum the signed route derivatives into the stock rows. This is the
negative of the relaxation operator multiplied by the equilibrium stock. -/
theorem stock_tangent (ν : R → S → ℝ) (j : R → ℝ) (n v : S → ℝ)
    (hn : ∀ s, 0 < n s) {J : R → ℝ → ℝ} {x : ℝ}
    (dJ : ∀ r, HasDerivAt (J r) (-j r * affinity ν v r) x) (s : S) :
    HasDerivAt (fun t => ∑ r, ν r s * J r t) (-(n s * relax ν j n v s)) x := by
  unfold relax
  rw [mul_div_cancel₀ _ (hn s).ne', ← Finset.sum_neg_distrib]
  apply HasDerivAt.sum
  intro r _
  convert (dJ r).const_mul (ν r s) using 1
  ring

variable (ν : R → S → ℝ) (j : R → ℝ) (n : S → ℝ)

/-- Pairing the linear response to v with u gives a symmetric form,
including when an arbitrary subset of routes is disabled. -/
theorem response_pairing (hn : ∀ s, 0 < n s) (u v : S → ℝ) :
    ∑ s, n s * relax ν j n v s * u s =
      ∑ r, j r * affinity ν u r * affinity ν v r := by
  unfold relax
  simp_rw [fun s (x : ℝ) => mul_div_cancel₀ x (hn s).ne', Finset.sum_mul]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro r _
  rw [show affinity ν u r = ∑ s, ν r s * u s from rfl, Finset.mul_sum, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro s _
  ring

theorem response_power (hn : ∀ s, 0 < n s) (v : S → ℝ) :
    ∑ s, n s * relax ν j n v s * v s = power ν j v := by
  rw [response_pairing ν j n hn]
  simp only [power, sq, mul_assoc]

theorem power_zero_iff (hj : ∀ r, 0 ≤ j r) (v : S → ℝ) :
    power ν j v = 0 ↔ ∀ r, j r = 0 ∨ affinity ν v r = 0 := by
  unfold power
  rw [Finset.sum_eq_zero_iff_of_nonneg (fun r _ => mul_nonneg (hj r) (sq_nonneg _))]
  simp only [Finset.mem_univ, forall_const, mul_eq_zero, sq_eq_zero_iff]

/-- The neutral directions are exactly those that preserve the affinities
of every active reaction to first order. -/
theorem relax_zero_iff (hj : ∀ r, 0 ≤ j r) (hn : ∀ s, 0 < n s) (v : S → ℝ) :
    relax ν j n v = 0 ↔ ∀ r, j r = 0 ∨ affinity ν v r = 0 := by
  constructor
  · intro h
    rw [← power_zero_iff ν j hj, ← response_power ν j n hn, h]
    simp
  · intro h
    funext s
    have hz : ∑ r, j r * ν r s * affinity ν v r = 0 := by
      apply Finset.sum_eq_zero
      intro r _
      rcases h r with q | q <;> simp [q]
    simp only [relax, hz, zero_div, Pi.zero_apply]

private theorem power_nonneg (hj : ∀ r, 0 ≤ j r) (v : S → ℝ) : 0 ≤ power ν j v :=
  Finset.sum_nonneg fun r _ => mul_nonneg (hj r) (sq_nonneg _)

private theorem mass_nonneg (hn : ∀ s, 0 < n s) (v : S → ℝ) : 0 ≤ mass n v :=
  Finset.sum_nonneg fun s _ => mul_nonneg (hn s).le (sq_nonneg _)

/-- The sparse step restriction controls the quadratic form for every
perturbation, with the tighter of the trace and maximum-row estimates. -/
theorem sparse_step_bound [Nonempty S] (hj : ∀ r, 0 ≤ j r) (hn : ∀ s, 0 < n s)
    {h : ℝ} (hh : 0 ≤ h)
    (step : h * min (traceBound ν j n)
      (Finset.univ.sup' Finset.univ_nonempty (rowBound ν j n)) ≤ 1) (v : S → ℝ) :
    h * power ν j v ≤ mass n v := by
  let g := Finset.univ.sup' Finset.univ_nonempty (rowBound ν j n)
  have bound : power ν j v ≤ min (traceBound ν j n) g * mass n v := by
    rcases min_choice (traceBound ν j n) g with e | e
    · rw [e]
      exact trace_energy_bound ν j n v hj hn
    · rw [e]
      exact row_energy_bound ν j n v g hj hn
        (fun s => Finset.le_sup' (rowBound ν j n) (Finset.mem_univ s))
  calc
    _ ≤ _ := mul_le_mul_of_nonneg_left bound hh
    _ ≤ _ := by rw [← mul_assoc]; exact mul_le_of_le_one_left (mass_nonneg n hn v) step

/-- Cauchy–Schwarz in route space bounds the size of the whole response.
This also covers kernels of arbitrary dimension, including all routes off. -/
theorem response_bound (hj : ∀ r, 0 ≤ j r) (hn : ∀ s, 0 < n s)
    {h : ℝ} (hh : 0 ≤ h) (small : ∀ u, h * power ν j u ≤ mass n u) (v : S → ℝ) :
    h * mass n (relax ν j n v) ≤ power ν j v := by
  let w := relax ν j n v
  have hjv := power_nonneg ν j hj v
  have eq : mass n w = ∑ r, j r * affinity ν w r * affinity ν v r := by
    rw [← response_pairing ν j n hn]
    simp only [mass, w, sq, mul_assoc]
  have cs : mass n w ^ 2 ≤ power ν j w * power ν j v := by
    rw [eq]
    exact Finset.sum_sq_le_sum_mul_sum_of_sq_eq_mul Finset.univ
      (fun r _ => mul_nonneg (hj r) (sq_nonneg (affinity ν w r)))
      (fun r _ => mul_nonneg (hj r) (sq_nonneg (affinity ν v r)))
      (fun _ _ => by ring)
  rcases (mass_nonneg n hn w).eq_or_lt with hz | hp
  · change h * mass n w ≤ _
    rw [← hz, mul_zero]
    exact hjv
  · apply (mul_le_mul_right hp).mp
    calc
      _ = h * mass n w ^ 2 := by rw [mul_assoc, sq]
      _ ≤ h * (power ν j w * power ν j v) := mul_le_mul_of_nonneg_left cs hh
      _ ≤ _ := by
        rw [← mul_assoc, mul_comm (power ν j v)]
        exact mul_le_mul_of_nonneg_right (small w) hjv

def euler (h : ℝ) (v : S → ℝ) (s : S) := v s - h * relax ν j n v s

/-- One forward Euler stage loses at least h times the initial power. -/
theorem euler_loss (hj : ∀ r, 0 ≤ j r) (hn : ∀ s, 0 < n s)
    {h : ℝ} (hh : 0 ≤ h) (small : ∀ u, h * power ν j u ≤ mass n u) (v : S → ℝ) :
    mass n (euler ν j n h v) + h * power ν j v ≤ mass n v := by
  have exact_change : mass n (euler ν j n h v) =
      mass n v - 2 * h * power ν j v + h^2 * mass n (relax ν j n v) := by
    rw [← response_power ν j n hn]
    unfold mass euler
    simp only [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro s _
    ring
  rw [exact_change]
  linarith only [mul_le_mul_of_nonneg_left (response_bound ν j n hj hn hh small v) hh]

def mix (t : ℝ) (u v : S → ℝ) (s : S) := (1 - t) * u s + t * v s

private theorem mix_bound (hn : ∀ s, 0 < n s) (u v : S → ℝ) {t : ℝ}
    (ht : 0 ≤ t) (ht' : t ≤ 1) :
    mass n (mix t u v) ≤ (1 - t) * mass n u + t * mass n v := by
  unfold mass mix
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_le_sum
  intro s _
  have h := mul_nonneg (hn s).le
    (mul_nonneg (mul_nonneg ht (sub_nonneg.mpr ht')) (sq_nonneg (u s - v s)))
  linarith only [h]

/-- The linearized SSPRK(3,3) map in convex-combination form. -/
def advance (h : ℝ) (v : S → ℝ) :=
  let t := euler ν j n h
  mix (2/3) v (t (mix (1/4) v (t (t v))))

/-- A lower bound on the squared-norm decrease for any input. The
three stage powers carry the same 1, 1, 4 weights as the signed extent. -/
theorem stage_loss (hj : ∀ r, 0 ≤ j r) (hn : ∀ s, 0 < n s)
    {h : ℝ} (hh : 0 ≤ h) (small : ∀ u, h * power ν j u ≤ mass n u) (v : S → ℝ) :
    let t := euler ν j n h
    let y := t v
    let z := mix (1/4) v (t y)
    mass n (advance ν j n h v) +
      h / 6 * (power ν j v + power ν j y + 4 * power ν j z) ≤ mass n v := by
  intro t y z
  change mass n (mix (2/3) v (t z)) + _ ≤ _
  have loss (u : S → ℝ) : mass n (t u) + h * power ν j u ≤ mass n u :=
    euler_loss ν j n hj hn hh small u
  have h₂ : mass n z ≤ (1 - 1/4) * mass n v + 1/4 * mass n (t y) :=
    mix_bound n hn v (t y) (by norm_num) (by norm_num)
  have h₃ := mix_bound n hn v (t z) (t := 2/3) (by norm_num) (by norm_num)
  have h₁ : mass n y + h * power ν j v ≤ mass n v := loss v
  linarith only [h₁, loss y, loss z, h₂, h₃]

/-- This is also the increment form used for the signed extent, evaluated
on the three linearized stages. -/
theorem increment_form (h : ℝ) (v : S → ℝ) (s : S) :
    let L := relax ν j n
    let y := euler ν j n h v
    let z := fun i => v i - h/4 * (L v i + L y i)
    advance ν j n h v s = v s - h/6 * (L v s + L y s + 4 * L z s) := by
  intro L y z
  have he : mix (1/4) v (euler ν j n h y) = z := by
    funext i
    change (1 - 1/4) * v i + 1/4 * ((v i - h * L v i) - h * L y i) =
      v i - h/4 * (L v i + L y i)
    ring
  change mix (2/3) v (euler ν j n h (mix (1/4) v (euler ν j n h y))) s = _
  rw [he]
  change (1 - 2/3) * v s + 2/3 * ((v s - h/4 * (L v s + L y s)) - h * L z s) = _
  ring

/-- Every conserved species combination remains unchanged through a
step, even before imposing the upper bound on h. -/
theorem conserved (hn : ∀ s, 0 < n s) (c : S → ℝ) (hc : ∀ r, affinity ν c r = 0)
    (h : ℝ) (v : S → ℝ) :
    ∑ s, n s * advance ν j n h v s * c s = ∑ s, n s * v s * c s := by
  have zero (u : S → ℝ) : ∑ s, n s * relax ν j n u s * c s = 0 := by
    rw [response_pairing ν j n hn]
    simp [hc]
  let t := euler ν j n h
  have stage (u : S → ℝ) :
      ∑ s, n s * t u s * c s = ∑ s, n s * u s * c s := by
    calc
      _ = (∑ s, n s * u s * c s) - h * ∑ s, n s * relax ν j n u s * c s := by
        rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
        apply Finset.sum_congr rfl
        intro s _
        unfold t euler
        ring
      _ = _ := by rw [zero, mul_zero, sub_zero]
  have blend (a : ℝ) (u : S → ℝ) :
      ∑ s, n s * mix a v u s * c s =
      (1 - a) * (∑ s, n s * v s * c s) + a * ∑ s, n s * u s * c s := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro s _
    unfold mix
    ring
  unfold advance
  rw [blend, stage, blend, stage, stage]
  ring

/-- Every direction that leaves active affinities unchanged is fixed. -/
theorem neutral (hj : ∀ r, 0 ≤ j r) (hn : ∀ s, 0 < n s) (v : S → ℝ)
    (hv : ∀ r, j r = 0 ∨ affinity ν v r = 0) (h : ℝ) :
    advance ν j n h v = v := by
  have e : euler ν j n h v = v := by
    funext s
    simp [euler, (relax_zero_iff ν j n hj hn v).mpr hv]
  have m (a : ℝ) : mix a v v = v := by funext s; unfold mix; ring
  unfold advance
  dsimp only
  rw [e, e, m, e, m]

/-- At a positive step satisfying the sparse bound, strict decrease
occurs exactly for perturbations that change an active affinity. -/
theorem strict_loss_iff [Nonempty S] (hj : ∀ r, 0 ≤ j r) (hn : ∀ s, 0 < n s)
    {h : ℝ} (hh : 0 < h)
    (step : h * min (traceBound ν j n)
      (Finset.univ.sup' Finset.univ_nonempty (rowBound ν j n)) ≤ 1) (v : S → ℝ) :
    mass n (advance ν j n h v) < mass n v ↔ ∃ r, 0 < j r ∧ affinity ν v r ≠ 0 := by
  constructor
  · intro loss
    by_contra! none
    have hv (r : R) : j r = 0 ∨ affinity ν v r = 0 :=
      (hj r).eq_or_lt.imp Eq.symm (none r)
    rw [neutral ν j n hj hn v hv] at loss
    exact (lt_irrefl _) loss
  · rintro ⟨r, hr, hv⟩
    have hp : 0 < power ν j v := lt_of_le_of_ne (power_nonneg ν j hj v) fun e =>
      ((power_zero_iff ν j hj v).mp e.symm r).elim hr.ne' hv
    have loss := stage_loss ν j n hj hn hh.le (sparse_step_bound ν j n hj hn hh.le step) v
    dsimp only at loss
    apply lt_of_lt_of_le _ loss
    exact lt_add_of_pos_right _ (mul_pos (by positivity)
      (add_pos_of_pos_of_nonneg (add_pos_of_pos_of_nonneg hp (power_nonneg ν j hj _))
        (mul_nonneg (by norm_num) (power_nonneg ν j hj _))))

/-- A stock path through equilibrium whose tangent is the componentwise
product of the equilibrium stocks and v. -/
def atStock (v : S → ℝ) (x : ℝ) (z : ℝ → S → ℝ) : Prop :=
  z x = n ∧ ∀ s, HasDerivAt (fun t => z t s) (n s * v s) x

omit [Fintype S] in
private theorem mix_path {u v : S → ℝ} {x : ℝ} {z w : ℝ → S → ℝ}
    (hz : atStock n u x z) (hw : atStock n v x w) (a : ℝ) :
    atStock n (mix a u v) x (fun t => mix a (z t) (w t)) := by
  constructor
  · funext s
    dsimp only [mix]
    rw [hz.1, hw.1]
    ring
  · intro s
    convert ((hz.2 s).const_mul (1 - a)).add ((hw.2 s).const_mul a) using 1
    unfold mix
    ring

/-- One forward Euler stage with the nonlinear ideal rate law, before
any admission or rounding decisions. The vector ref carries the fixed
stock scale for dimensionless activities. -/
def idealEuler (α β : R → S → ℝ) (δ k : R → ℝ) (ref : S → ℝ) (h : ℝ)
    (z : S → ℝ) (s : S) : ℝ :=
  z s + h * ∑ r, (β r s - α r s) * IdealFluxDerivative.signed
    (∑ i, α r i * Real.log (z i / ref i))
    ((∑ i, β r i * Real.log (z i / ref i)) + δ r) (k r)

/-- The derivative of the nonlinear, unbuffered ideal SSPRK(3,3) step
is the linear map studied above. This includes the derivatives of both
intermediate states. Disabled routes can be omitted from the sums. -/
theorem ideal_step_tangent (α β : R → S → ℝ) (δ k : R → ℝ) (ref : S → ℝ)
    (hn : ∀ s, 0 < n s) (href : ∀ s, 0 < ref s)
    (stoich : ∀ r s, ν r s = β r s - α r s)
    (eqm : ∀ r, ∑ s, α r s * Real.log (n s / ref s) =
      (∑ s, β r s * Real.log (n s / ref s)) + δ r)
    (gross : ∀ r, j r = k r * Real.exp (∑ s, α r s * Real.log (n s / ref s)))
    (h : ℝ) {x : ℝ} {v : S → ℝ} {z : ℝ → S → ℝ} (hz : atStock n v x z) :
    let step := idealEuler α β δ k ref h
    atStock n (advance ν j n h v) x
      (fun t => mix (2/3) (z t) (step (mix (1/4) (z t) (step (step (z t)))))) := by
  intro step
  have stage {w : ℝ → S → ℝ} {u : S → ℝ} (hw : atStock n u x w) :
      atStock n (euler ν j n h u) x (fun t => step (w t)) := by
    constructor
    · funext s
      dsimp only [step, idealEuler]
      rw [hw.1]
      simp only [IdealFluxDerivative.signed_eq, eqm, sub_self, mul_zero,
        Finset.sum_const_zero, add_zero]
    · let a (s : S) (t : ℝ) := Real.log (w t s / ref s)
      have hu (s : S) : HasDerivAt (a s) (u s) x := by
        have hw' := hw.2 s
        have val : w x s = n s := by rw [hw.1]
        rw [← val] at hw'
        exact log_tangent hw' (val.symm ▸ hn s) (href s)
      let J (r : R) (t : ℝ) := IdealFluxDerivative.signed (∑ s, α r s * a s t)
        ((∑ s, β r s * a s t) + δ r) (k r)
      have dJ (r : R) : HasDerivAt (J r) (-j r * affinity ν u r) x := by
        have tie : ∑ s, α r s * a s x = (∑ s, β r s * a s x) + δ r := by
          simpa only [a, hw.1] using eqm r
        have rate := route_tangent (α r) (β r) (δ r) hu (hasDerivAt_const x (k r)) tie
        simpa only [J, a, hw.1, gross, affinity, stoich] using rate
      intro s
      have add := (hw.2 s).add ((stock_tangent ν j n u hn dJ s).const_mul h)
      simp only [stoich] at add
      convert add using 1
      simp only [euler, relax, stoich]
      ring
  exact mix_path n hz (stage (mix_path n hz (stage (stage hz)) (1/4))) (2/3)

/-- With proportional active stoichiometries L² = tr(L) L, even for a
perturbation with a conserved component. No eigenbasis is needed. -/
theorem collinear_square (w : S → ℝ) (c : R → ℝ)
    (same : ∀ r, j r ≠ 0 → ∀ s, ν r s = c r * w s)
    (v : S → ℝ) (s : S) :
    relax ν j n (relax ν j n v) s = traceBound ν j n * relax ν j n v s := by
  let d := fun s => w s / n s
  let amp (u : S → ℝ) := ∑ r, j r * c r * affinity ν u r
  have smul (a : ℝ) (u : S → ℝ) : a * amp u = amp (fun s => a * u s) := by
    unfold amp
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro r _
    unfold affinity
    simp only [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro s _
    ring
  have along (u : S → ℝ) (i : S) : relax ν j n u i = amp u * d i := by
    unfold relax amp d
    rw [div_eq_mul_inv, Finset.sum_mul, Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro r _
    by_cases e : j r = 0
    · simp [e]
    · rw [same r e i]
      ring
  have trace : traceBound ν j n = amp d := by
    unfold traceBound amp
    apply Finset.sum_congr rfl
    intro r _
    by_cases e : j r = 0
    · simp [e]
    · unfold affinity d
      rw [Finset.mul_sum, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro s _
      rw [same r e s]
      ring
  rw [along, funext (along v), ← smul, trace]
  ring

/-- If all enabled reactions have proportional stoichiometric vectors,
every nonzero relaxation rate equals the trace. A second distinct positive
rate then requires another direction of reaction in this model. -/
theorem collinear_rate (w : S → ℝ) (c : R → ℝ)
    (same : ∀ r, j r ≠ 0 → ∀ s, ν r s = c r * w s)
    {v : S → ℝ} {rate : ℝ} (hv : ∃ s, v s ≠ 0) (hr : rate ≠ 0)
    (mode : ∀ s, relax ν j n v s = rate * v s) :
    rate = traceBound ν j n := by
  obtain ⟨s, h⟩ := hv
  have scale : relax ν j n (fun i => rate * v i) s = rate * relax ν j n v s := by
    unfold relax affinity
    rw [← mul_div_assoc, Finset.mul_sum]
    apply congrArg (· / n s)
    apply Finset.sum_congr rfl
    intro r _
    rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    ring
  have sq := collinear_square ν j n w c same v s
  rw [funext mode, scale, mode s] at sq
  exact mul_right_cancel₀ (mul_ne_zero hr h) sq

end
end CellsProofs.Chemistry.ReactionRelaxation
