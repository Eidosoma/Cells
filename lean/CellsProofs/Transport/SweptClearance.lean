import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.Normed.Module.Convex
import Mathlib.Tactic.Linarith

/-! # A conservative separating plane for two moving segments (D606)

All spatial quantities have the same length unit. The two arc parameters
are independent. The time parameter is common to the two segments. The
projection floor must hold in exact arithmetic after deducting any
overestimate in the computed corner projections.
-/

namespace CellsProofs.Transport.SweptClearance

open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def point (A : E × E) (s : ℝ) : E := (1-s) • A.1 + s • A.2

noncomputable def sweep (A₀ A₁ : E × E) (s t : ℝ) : E :=
  point (point A₀ s, point A₁ s) t

/-- The four endpoint differences at one time face. -/
def corners (A B : E × E) (d : E) (b : ℝ) : Prop :=
  b ≤ ⟪d, A.1 - B.1⟫ ∧ b ≤ ⟪d, A.1 - B.2⟫ ∧
  b ≤ ⟪d, A.2 - B.1⟫ ∧ b ≤ ⟪d, A.2 - B.2⟫

private theorem blend {x y b t : ℝ} (ht : t ∈ Set.Icc (0:ℝ) 1)
    (a : b ≤ x) (c : b ≤ y) : b ≤ (1-t)*x + t*y := by
  have h := add_le_add (mul_le_mul_of_nonneg_left a (sub_nonneg.mpr ht.2))
    (mul_le_mul_of_nonneg_left c ht.1)
  linarith

/-- A single direction bounds the whole product of the two segments. -/
theorem face {A B : E × E} {d : E} {b s u : ℝ} (h : corners A B d b)
    (hs : s ∈ Set.Icc (0:ℝ) 1) (hu : u ∈ Set.Icc (0:ℝ) 1) :
    b ≤ ⟪d, point A s - point B u⟫ := by
  rcases h with ⟨h₀₀, h₀₁, h₁₀, h₁₁⟩
  have p := blend hs (blend hu h₀₀ h₀₁) (blend hu h₁₀ h₁₁)
  simp only [point, inner_sub_right, inner_add_right, real_inner_smul_right] at p ⊢
  linarith only [p]

/-- Interpolate the two faces at the same time. The proof needs neither
a closest-point solver nor completeness of the search over directions. -/
theorem projected {A₀ A₁ B₀ B₁ : E × E} {d : E} {b s u t : ℝ}
    (h₀ : corners A₀ B₀ d b) (h₁ : corners A₁ B₁ d b)
    (hs : s ∈ Set.Icc (0:ℝ) 1) (hu : u ∈ Set.Icc (0:ℝ) 1)
    (ht : t ∈ Set.Icc (0:ℝ) 1) :
    b ≤ ⟪d, sweep A₀ A₁ s t - sweep B₀ B₁ u t⟫ := by
  have p := blend ht (face h₀ hs hu) (face h₁ hs hu)
  simp only [sweep, point, inner_sub_right, inner_add_right, real_inner_smul_right] at p ⊢
  linarith only [p]

/-- Any direction of norm at most one supplies a distance lower bound. -/
theorem eight_corners {A₀ A₁ B₀ B₁ : E × E} {d : E} {b s u t : ℝ}
    (hd : ‖d‖ ≤ 1) (h₀ : corners A₀ B₀ d b) (h₁ : corners A₁ B₁ d b)
    (hs : s ∈ Set.Icc (0:ℝ) 1) (hu : u ∈ Set.Icc (0:ℝ) 1)
    (ht : t ∈ Set.Icc (0:ℝ) 1) :
    b ≤ ‖sweep A₀ A₁ s t - sweep B₀ B₁ u t‖ :=
  (projected h₀ h₁ hs hu ht).trans ((real_inner_le_norm d _).trans
    (mul_le_of_le_one_left (norm_nonneg _) hd))

/-- An attainable difference w whose projection on every corner is
at least its squared norm certifies the exact minimum. All comparisons
in the premise use unnormalized products, including when w = 0. -/
theorem witness {A₀ A₁ B₀ B₁ : E × E} {w : E} {s u t : ℝ}
    (h₀ : corners A₀ B₀ w (‖w‖^2)) (h₁ : corners A₁ B₁ w (‖w‖^2))
    (hs : s ∈ Set.Icc (0:ℝ) 1) (hu : u ∈ Set.Icc (0:ℝ) 1)
    (ht : t ∈ Set.Icc (0:ℝ) 1) :
    ‖w‖ ≤ ‖sweep A₀ A₁ s t - sweep B₀ B₁ u t‖ := by
  by_cases h : w = 0
  · rw [h, norm_zero]
    exact norm_nonneg _
  have bound := (projected h₀ h₁ hs hu ht).trans (real_inner_le_norm w _)
  rw [sq] at bound
  exact (mul_le_mul_iff_of_pos_left (norm_pos_iff.mpr h)).mp bound

omit [InnerProductSpace ℝ E] in
/-- Retry and centroid candidates each need their own additive projection
allowance. Subtract the full clearance cost (diameter and padding) and
the bound on the difference between the true curve and its chord. -/
theorem retry {chord actual : E} {base alt δ ε gap cost : ℝ}
    (centroid : base - δ ≤ ‖chord‖) (plane : alt - ε ≤ ‖chord‖)
    (approximation : ‖chord - actual‖ ≤ gap) :
    max (base - δ) (max 0 (alt - ε)) - gap - cost ≤ ‖actual‖ - cost := by
  have both := max_le centroid (max_le (norm_nonneg chord) plane)
  linarith only [both, norm_sub_norm_le chord actual, approximation]

/-- Three rounded products and two rounded additions. Even when the
projection is zero, the absolute product terms need not be small. -/
theorem dot_error {x y z a b c p q e₁ e₂ e₃ e₄ e₅ : ℝ}
    (ha : |a - x| ≤ e₁) (hb : |b - y| ≤ e₂) (hc : |c - z| ≤ e₃)
    (hp : |p - (a+b)| ≤ e₄) (hq : |q - (p+c)| ≤ e₅) :
    |q - (x+y+z)| ≤ e₁ + e₂ + e₃ + e₄ + e₅ := by
  rw [abs_le] at *
  constructor <;> linarith

/-- A physical gap uses the diameter once. The witness in the projection
certificate must itself come from the two segments at a common time. -/
theorem minimum_gap {A₀ A₁ B₀ B₁ : E × E} {w : E} {s u t : ℝ} (diam : ℝ)
    (hs : s ∈ Set.Icc (0:ℝ) 1) (hu : u ∈ Set.Icc (0:ℝ) 1)
    (ht : t ∈ Set.Icc (0:ℝ) 1)
    (attained : w = sweep A₀ A₁ s t - sweep B₀ B₁ u t)
    (h₀ : corners A₀ B₀ w (‖w‖^2)) (h₁ : corners A₁ B₁ w (‖w‖^2)) :
    IsLeast {g : ℝ | ∃ i ∈ Set.Icc (0:ℝ) 1, ∃ j ∈ Set.Icc (0:ℝ) 1,
      ∃ k ∈ Set.Icc (0:ℝ) 1, g = ‖sweep A₀ A₁ i k - sweep B₀ B₁ j k‖ - diam}
      (‖w‖ - diam) := by
  refine ⟨⟨s, hs, u, hu, t, ht, by rw [attained]⟩, ?_⟩
  rintro _ ⟨i, hi, j, hj, k, hk, rfl⟩
  exact sub_le_sub_right (witness h₀ h₁ hi hj hk) diam

omit [InnerProductSpace ℝ E] in
/-- The lower test may charge extra padding. A negative upper radius
cannot be rescued by squaring it. The tests avoid rounding a square root. -/
theorem bound_tests (w : E) (lo hi diam pad : ℝ) :
    (lo ≤ ‖w‖ - (diam + 2*pad) ∧ ‖w‖ - diam ≤ hi) ↔
    ((lo + (diam + 2*pad) ≤ 0 ∨ (lo + (diam + 2*pad))^2 ≤ ‖w‖^2) ∧
      0 ≤ hi + diam ∧ ‖w‖^2 ≤ (hi + diam)^2) := by
  rw [le_sub_iff_add_le, sub_le_iff_le_add]
  have hn := norm_nonneg w
  constructor
  · rintro ⟨a, b⟩
    refine ⟨?_, hn.trans b, (sq_le_sq₀ hn (hn.trans b)).mpr b⟩
    rcases le_total (lo + (diam + 2*pad)) 0 with h | h
    · exact Or.inl h
    · exact Or.inr ((sq_le_sq₀ h hn).mpr a)
  · rintro ⟨a, h, b⟩
    exact ⟨a.elim (fun x => x.trans hn) (fun x => le_of_sq_le_sq x hn),
      le_of_sq_le_sq b h⟩

omit [InnerProductSpace ℝ E] in
/-- A corner norm rounded upward only covers the represented difference.
Include endpoint subtraction, the norm and the final subtraction separately. -/
theorem corner_upper {truth represented : E} {n hi diam δ ε η : ℝ}
    (difference : ‖truth - represented‖ ≤ δ) (length : ‖represented‖ ≤ n + ε)
    (subtract : n - diam ≤ hi + η) :
    ‖truth‖ - diam ≤ hi + (δ + ε + η) := by
  linarith only [norm_sub_norm_le truth represented, difference, length, subtract]

/-! ### Pair selection and relative motion

All radii below are measured about the centers actually used to discard
pairs. A nominal half-length about the exact midpoint does not supply
the endpoint hypotheses after the midpoint has been rounded.
-/

private theorem point_ball {A : E × E} {c : E} {r t : ℝ}
    (ht : t ∈ Set.Icc (0:ℝ) 1)
    (ha : dist A.1 c ≤ r) (hb : dist A.2 c ≤ r) :
    dist (point A t) c ≤ r :=
  Metric.mem_closedBall.mp ((convex_closedBall c r)
    (Metric.mem_closedBall.mpr ha) (Metric.mem_closedBall.mpr hb)
    (sub_nonneg.mpr ht.2) ht.1 (sub_add_cancel _ _))

/-- A bound at the four endpoints encloses a whole swept cell. -/
theorem sweep_ball {A₀ A₁ : E × E} {c : E} {r s t : ℝ}
    (hs : s ∈ Set.Icc (0:ℝ) 1) (ht : t ∈ Set.Icc (0:ℝ) 1)
    (a : dist A₀.1 c ≤ r) (b : dist A₀.2 c ≤ r)
    (e : dist A₁.1 c ≤ r) (f : dist A₁.2 c ≤ r) :
    dist (sweep A₀ A₁ s t) c ≤ r :=
  point_ball (A := (point A₀ s, point A₁ s)) ht
    (point_ball (A := A₀) hs a b) (point_ball (A := A₁) hs e f)

omit [InnerProductSpace ℝ E] in
/-- Every close pair of covered points passes a center-distance test
with an allowance for any overestimate of that distance. -/
theorem keep_pair {a b ca cb : E} {ra rb cutoff estimate ε : ℝ}
    (ha : dist a ca ≤ ra) (hb : dist b cb ≤ rb) (near : dist a b ≤ cutoff)
    (error : estimate ≤ dist ca cb + ε) :
    estimate ≤ ra + rb + cutoff + ε := by
  rw [dist_comm] at ha hb
  exact error.trans (add_le_add_right
    ((dist_triangle4_right ca cb a b).trans (add_le_add (add_le_add ha hb) near)) _)

/-- A block containing the stored sphere must also pass each directed
axis test. Apply once per axis and exchange the two blocks for the
opposite direction. Include any overestimate of the box gap. -/
theorem keep_axis {a b ca cb d : E} {ra rb cutoff lo hi gap ε : ℝ}
    (ha : dist a ca ≤ ra) (hb : dist b cb ≤ rb) (near : dist a b ≤ cutoff)
    (axis : ‖d‖ ≤ 1)
    (left : lo ≤ ⟪d, ca⟫ - ra) (right : ⟪d, cb⟫ + rb ≤ hi)
    (error : gap ≤ lo - hi + ε) :
    gap ≤ cutoff + ε := by
  have h : ⟪d, ca - cb⟫ ≤ dist ca cb := by
    rw [dist_eq_norm]
    exact (real_inner_le_norm _ _).trans (mul_le_of_le_one_left (norm_nonneg _) axis)
  have centers := keep_pair ha hb near (estimate := dist ca cb) (ε := 0) (by simp)
  rw [inner_sub_right] at h
  linarith only [h, centers, left, right, error]

omit [InnerProductSpace ℝ E] in
/-- Each difference may already have lost information before its norm
is computed. Use this for either pair of relative positions or pair
of endpoint travels over a unit interval. -/
theorem motion_allowance {a b a' b' : E} {δ₁ δ₂ bound η : ℝ}
    (first : dist a a' ≤ δ₁) (second : dist b b' ≤ δ₂)
    (rounded : dist a' b' ≤ bound + η) :
    dist a b ≤ bound + (δ₁ + δ₂ + η) := by
  linarith only [dist_triangle4_right a b a' b', first, second, rounded]

private theorem sub_point (a b : E × E) (s : ℝ) :
    point a s - point b s = point (a.1 - b.1, a.2 - b.2) s := by
  simp only [point, smul_sub]
  abel

/-- For motion linear in time, a speed ceiling at the four pairs of
vertices bounds every synchronous relative displacement per unit time.
The premise concerns differences of the true endpoint displacements. -/
theorem relative_motion {A₀ A₁ B₀ B₁ : E × E} {s u v : ℝ}
    (hs : s ∈ Set.Icc (0:ℝ) 1) (hu : u ∈ Set.Icc (0:ℝ) 1)
    (a : dist (A₁.1 - A₀.1) (B₁.1 - B₀.1) ≤ v)
    (b : dist (A₁.2 - A₀.2) (B₁.1 - B₀.1) ≤ v)
    (c : dist (A₁.1 - A₀.1) (B₁.2 - B₀.2) ≤ v)
    (d : dist (A₁.2 - A₀.2) (B₁.2 - B₀.2) ≤ v) :
    ‖(point A₁ s - point B₁ u) - (point A₀ s - point B₀ u)‖ ≤ v := by
  have h₁ := point_ball (A := (A₁.1 - A₀.1, A₁.2 - A₀.2)) hs a b
  have h₂ := point_ball (A := (A₁.1 - A₀.1, A₁.2 - A₀.2)) hs c d
  rw [dist_comm] at h₁ h₂
  have r := point_ball (A := (B₁.1 - B₀.1, B₁.2 - B₀.2)) hu h₁ h₂
  rw [dist_comm, ← sub_point, ← sub_point, dist_eq_norm] at r
  convert r using 2
  abel

end CellsProofs.Transport.SweptClearance
