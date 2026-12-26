import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.LinearCombination

/-! # Force-free reduction, pivot power and constant-twist travel (D562, Hook B)

Each axial or transverse identity uses one real component. Sum the components
in a consistent frame. Mechanical rates use k_B T per second before scaling.
The kernel takes a reduced resistance and a velocity map as separate inputs.
-/

namespace CellsProofs.Transport.StokesPivot
noncomputable section

/-- One body coordinate with drag d and shaft forcing b. A velocity
table derived by this elimination supplies the force-free velocity. -/
theorem force_free {d : ℝ} (hd : 0 < d) (b c v : ℝ) :
    d * (-b / d) + b = 0 ∧
    d * v^2 + 2 * b * v + c = c - b^2 / d + d * (v - (-b / d))^2 := by
  constructor <;> field_simp [hd.ne'] <;> ring

/-- Direct coupling. The rest of the shaft torque goes into a linear
spring and a dashpot. The storage rate can have either sign. -/
theorem direct_power (d γ k a h s b : ℝ) (body : b = d * a)
    (hinge : b = k * s + γ * h) :
    b * (a + h) = d * a^2 + γ * h^2 + k * s * h := by
  linear_combination a * body + h * hinge

theorem viscous_nonneg {d γ : ℝ} (hd : 0 ≤ d) (hg : 0 ≤ γ) (a h : ℝ) :
    0 ≤ d * a^2 + γ * h^2 := by positivity

/-- Exact direct-mode travel at a fixed target. r is the time step over τ. -/
theorem direct_travel (s target : ℝ) {k r : ℝ} (hk : 0 ≤ k) (hr : 0 ≤ r) :
    let δ := (1 - Real.exp (-r)) * (target - s)
    let q := k / 2 * (target - s)^2 * (1 - Real.exp (-2 * r))
    0 ≤ q ∧ k / 2 * ((s+δ)^2 - s^2) + q = k * target * δ := by
  dsimp only
  constructor
  · have h : 0 ≤ 1 - Real.exp (-2 * r) :=
      sub_nonneg.mpr (Real.exp_le_one_iff.mpr (by linarith))
    positivity
  · rw [show -2 * r = -r + -r by ring, Real.exp_add]
    ring

/-- Active shaft moments are w = sum of weights, p = weighted speed,
v = weighted square speed. a is the hub speed, h the shear rate.
The last assumption is the midpoint hinge equation times h, also
satisfied by the rigid case h = 0. Scale by transverse drag. -/
theorem averaged_power (w p v a h k s dt : ℝ)
    (hub : (1 + w) * a - h/2 = p)
    (hinge : h * (h - a/2 + k * (s + dt*h/2)) = 0) :
    v - a * p =
      (a^2 + (a-h)^2 + h^2)/2 + (v - 2*a*p + w*a^2) +
      k * (s + dt*h/2) * h := by
  linear_combination -a * hub - hinge

/-- Expand each term separately to identify the weighted shaft slip above. -/
theorem slip (w u a : ℝ) : w * (u-a)^2 = w*u^2 - 2*a*(w*u) + w*a^2 := by ring

theorem averaged_nonneg {w : ℝ} (hw : 0 ≤ w) (u a h : ℝ) :
    0 ≤ (a^2 + (a-h)^2 + h^2)/2 ∧ 0 ≤ w * (u-a)^2 := by
  constructor <;> positivity

theorem midpoint_storage (k s h dt : ℝ) :
    dt * (k * (s + dt*h/2) * h) = k/2 * ((s + dt*h)^2 - s^2) := by ring

/-- Coordinates in an orthonormal basis with the third axis along the
rotation vector. The in-plane dot product is unchanged for any two vectors. -/
theorem rotate_dot (θ x y z u v w : ℝ) :
    (x * Real.cos θ - y * Real.sin θ) * (u * Real.cos θ - v * Real.sin θ) +
    (x * Real.sin θ + y * Real.cos θ) * (u * Real.sin θ + v * Real.cos θ) + z*w =
    x*u + y*v + z*w := by
  linear_combination (x*u + y*v) * Real.sin_sq_add_cos_sq θ

/-- Rodrigues in the perpendicular plane: the first cross is θ Jv and
the double cross is -θ² v. These are the two coefficients on v and Jv. -/
theorem rodrigues {θ : ℝ} (ht : θ ≠ 0) :
    1 - θ^2 * ((1 - Real.cos θ) / θ^2) = Real.cos θ ∧
    θ * (Real.sin θ / θ) = Real.sin θ := by
  constructor <;> field_simp

/-- The displacement uses the mean of the rotating heading. -/
theorem mean_heading {θ : ℝ} (ht : θ ≠ 0) :
    1 - θ^2 * ((θ - Real.sin θ) / θ^3) = Real.sin θ / θ ∧
    θ * ((1 - Real.cos θ) / θ^2) = (1 - Real.cos θ) / θ := by
  constructor <;> field_simp <;> ring

/-- At unit angular speed the two numerators start at zero and their
derivatives are exactly the rotated basis vector. -/
theorem displacement (θ : ℝ) :
    Real.sin 0 = 0 ∧ 1 - Real.cos 0 = 0 ∧
    HasDerivAt Real.sin (Real.cos θ) θ ∧
    HasDerivAt (fun t => 1 - Real.cos t) (Real.sin θ) θ := by
  refine ⟨Real.sin_zero, by simp, Real.hasDerivAt_sin θ, ?_⟩
  simpa using (Real.hasDerivAt_cos θ).const_sub 1

/-- The half-angle form avoids subtracting a value close to one. -/
theorem half_angle (θ : ℝ) : 1 - Real.cos θ = 2 * Real.sin (θ/2)^2 := by
  have hc := Real.cos_two_mul' (θ / 2)
  rw [show 2 * (θ/2) = θ by ring] at hc
  linarith only [hc, Real.sin_sq_add_cos_sq (θ/2)]

end
end CellsProofs.Transport.StokesPivot
