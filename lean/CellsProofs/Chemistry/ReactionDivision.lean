import CellsProofs.Chemistry.RateEquations
import Mathlib.Tactic.Ring

/-! # Local reactions across symmetric division

Amounts are in fmol, volume in pL. The rate per volume may depend on every
concentration. For the comparison all three cells use the same function,
including kinetic constants, standard state and control multipliers. -/

namespace CellsProofs.Chemistry.ReactionDivision

noncomputable section

variable {I : Type*}

def scale (a : ℝ) (n : I → ℝ) : I → ℝ := fun i => a * n i

def conc (v : ℝ) (n : I → ℝ) : I → ℝ := fun i => n i / v

theorem conc_scale {a : ℝ} (ha : a ≠ 0) (v : ℝ) (n : I → ℝ) :
    conc (a*v) (scale a n) = conc v n := by
  funext i
  exact mul_div_mul_left (n i) v ha

/-- The same statement applies separately to forward and reverse fluxes. -/
theorem total_rate (density : (I → ℝ) → ℝ) (v : ℝ) (n : I → ℝ) :
    let d := conc ((1/2)*v) (scale (1/2) n)
    ((1/2)*v) * density d + ((1/2)*v) * density d = v * density (conc v n) := by
  dsimp only
  rw [conc_scale (by norm_num)]
  ring

/-- The affinity A/RT is positive for forward flux. The existing flux lemma
takes the opposite sign, ΔG/RT. Both daughter and parent stall at A = 0. -/
theorem passive_stall {v k : ℝ} (hv : 0 < v) (hk : 0 < k)
    (affinity : (I → ℝ) → ℝ) (n : I → ℝ) :
    RateEquations.flux true (((1/2)*v)*k)
      (-affinity (conc ((1/2)*v) (scale (1/2) n))) = 0 ↔ affinity (conc v n) = 0 := by
  rw [conc_scale (by norm_num),
    (RateEquations.direction_and_stall (by positivity : 0 < ((1/2)*v)*k) _).2.2,
    neg_eq_zero]

/-- A common multiplier is sufficient. For a nonzero density, preserving the
instantaneous total requires the two multipliers to average to the parent's. -/
theorem multiplier_condition {rate : ℝ} (h : rate ≠ 0) (p l r : ℝ) :
    l * (rate/2) + r * (rate/2) = p * rate ↔ (l + r)/2 = p := by
  rw [show l * (rate/2) + r * (rate/2) = ((l+r)/2) * rate by ring]
  exact ⟨mul_right_cancel₀ h, fun he => by rw [he]⟩

/-- The stoichiometric sum of local rates per volume is F. Volume stays
fixed throughout this half-step. -/
def slope (F : (I → ℝ) → I → ℝ) (v : ℝ) (y : I → ℝ) : I → ℝ :=
  scale v (F (conc v y))

theorem slope_scale (F : (I → ℝ) → I → ℝ) {a : ℝ} (ha : a ≠ 0)
    (v : ℝ) (y : I → ℝ) :
    slope F (a*v) (scale a y) = scale a (slope F v y) := by
  unfold slope
  rw [conc_scale ha]
  funext i
  exact mul_assoc _ _ _

/-- Signed extent of a single route of rate density g, evaluated at the
three SSPRK(3,3) stages of the whole network F. -/
def extent (F : (I → ℝ) → I → ℝ) (g : (I → ℝ) → ℝ)
    (v h : ℝ) (y : I → ℝ) : ℝ :=
  let s := slope F v y
  let z := fun i => y i + h * s i
  let t := slope F v z
  let w := fun i => y i + h * (s i + t i)/4
  h * (v * g (conc v y) + v * g (conc v z) + 4 * (v * g (conc v w)))/6

theorem extent_scale (F : (I → ℝ) → I → ℝ) (g : (I → ℝ) → ℝ)
    {a : ℝ} (ha : a ≠ 0) (v h : ℝ) (y : I → ℝ) :
    extent F g (a*v) h (scale a y) = a * extent F g v h y := by
  let s := slope F v y
  let t := slope F v (fun i => y i + h * s i)
  have e₂ : (fun i => scale a y i + h * scale a s i) =
      scale a (fun i => y i + h * s i) := by
    funext i
    unfold scale
    ring
  have e₃ : (fun i => scale a y i + h * (scale a s i + scale a t i)/4) =
      scale a (fun i => y i + h * (s i + t i)/4) := by
    funext i
    unfold scale
    ring
  dsimp only [extent]
  rw [slope_scale F ha, e₂, slope_scale F ha, e₃, conc_scale ha,
      conc_scale ha, conc_scale ha]
  ring

/-- Using a species' net density instead of a route gives its stock increment. -/
def step (F : (I → ℝ) → I → ℝ) (v h : ℝ) (y : I → ℝ) : I → ℝ :=
  fun i => y i + extent F (fun x => F x i) v h y

theorem step_scale (F : (I → ℝ) → I → ℝ) {a : ℝ} (ha : a ≠ 0)
    (v h : ℝ) (y : I → ℝ) :
    step F (a*v) h (scale a y) = scale a (step F v h y) := by
  funext i
  simp only [step, extent_scale F _ ha, scale, mul_add]

/-- For each species, two independent daughter steps add up to one continued
parent step. Only live cells contribute to either side. -/
theorem daughters_step (F : (I → ℝ) → I → ℝ) (v h : ℝ) (y : I → ℝ) (i : I) :
    let daughter := step F ((1/2)*v) h (scale (1/2) y)
    daughter i + daughter i = step F v h y i := by
  dsimp only
  rw [step_scale F (by norm_num)]
  unfold scale
  ring

/-- Paths may divide at different times. The index fixes the common number
of chemical half-steps left on every path. Division consumes no time. -/
inductive Lineage : ℕ → Type
  | stop : Lineage 0
  | advance {k} (next : Lineage k) : Lineage (k+1)
  | split {k} (left right : Lineage k) : Lineage k

variable (F : (I → ℝ) → I → ℝ) (g : (I → ℝ) → ℝ) (i : I) (h : ℝ)

/-- End stock and accumulated extent if the original cell never divides. -/
def continued : ℕ → ℝ → (I → ℝ) → ℝ × ℝ
  | 0, _, y => (y i, 0)
  | k+1, v, y =>
    let rest := continued k v (step F v h y)
    (rest.1, extent F g v h y + rest.2)

/-- Only live stocks count. The retired slot keeps its history once and
the two new slots start with zero extent. -/
def tally : {k : ℕ} → Lineage k → ℝ → (I → ℝ) → ℝ → ℝ × ℝ
  | _, .stop, _, y, past => (y i, past)
  | _, .advance next, v, y, past =>
    tally next v (step F v h y) (past + extent F g v h y)
  | _, .split left right, v, y, past =>
    let l := tally left ((1/2)*v) (scale (1/2) y) 0
    let r := tally right ((1/2)*v) (scale (1/2) y) 0
    (l.1 + r.1, past + (l.2 + r.2))

/-- Simultaneous and staggered trees have the same totals as the
undivided cell. The existing history is not rescaled. -/
theorem lineage_totals {k : ℕ} (tree : Lineage k) (v : ℝ) (y : I → ℝ)
    (past : ℝ) {a : ℝ} (ha : a ≠ 0) :
    tally F g i h tree (a*v) (scale a y) past =
      (a * (continued F g i h k v y).1, past + a * (continued F g i h k v y).2) := by
  induction tree generalizing y past a with
  | stop => simp [tally, continued, scale]
  | advance next ih =>
    rw [tally, step_scale F ha, extent_scale F g ha, ih _ _ ha, continued]
    simp only [mul_add, add_assoc]
  | split left right il ir =>
    have hp : (1/2 : ℝ) * a ≠ 0 := mul_ne_zero (by norm_num) ha
    have sc : scale (1/2) (scale a y) = scale ((1/2)*a) y := by
      funext j
      exact (mul_assoc _ _ _).symm
    rw [tally, sc, ← mul_assoc, il _ _ hp, ir _ _ hp]
    apply Prod.ext <;> dsimp only <;> ring

end
end CellsProofs.Chemistry.ReactionDivision
