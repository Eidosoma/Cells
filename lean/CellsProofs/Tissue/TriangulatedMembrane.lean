import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! # Fixed triangulations in D526

All sums run over active indices. Inputs are exact triangle data, with the Gram determinant
identity and the Euclidean angle sum stated explicitly. No smooth-surface limit is assumed.
-/

namespace CellsProofs.Tissue.TriangulatedMembrane
noncomputable section
open Real

/-- Squared incident edge lengths a,b, dot product d, positive double area t. -/
theorem voronoi_partition (a b d t : ℝ) (ht : 0 < t) (gram : t^2 = a*b - d^2) :
    let c := a + b - 2*d
    let cot₀ := d / t
    let cot₁ := (a-d) / t
    let cot₂ := (b-d) / t
    (a*cot₂ + b*cot₁)/8 + (c*cot₀ + a*cot₂)/8 + (b*cot₁ + c*cot₀)/8 = t/2 := by
  dsimp only
  field_simp [ht.ne']
  nlinarith

def weight (s t u : ℝ) : ℝ := 1 - (1-s)*(1-t)*(1-u)
def share (s t u : ℝ) : ℝ := s * (1 - (t+u)/2 + t*u/3)
def mixed (A v s t u : ℝ) : ℝ :=
  (1 - weight s t u) * v + A / 4 * (weight s t u + share s t u)

/-- The actual three overlapping smoothstep factors can take any values for this identity. -/
theorem mixed_partition (A a b c s t u : ℝ) (h : a+b+c = A) :
    mixed A a s t u + mixed A b t u s + mixed A c u s t = A := by
  rw [← h]
  unfold mixed weight share
  ring

variable {V F : Type*} [Fintype V] [Fintype F]

section Scatter
variable [DecidableEq V]

def scatter (corner : F → V) (x : F → ℝ) (i : V) : ℝ :=
  ∑ f, if corner f = i then x f else 0

theorem scatter_total (corner : F → V) (x : F → ℝ) : ∑ i, scatter corner x i = ∑ f, x f := by
  unfold scatter
  rw [Finset.sum_comm]
  simp

def gather (a b c : F → V) (x y z : F → ℝ) (i : V) : ℝ :=
  scatter a x i + scatter b y i + scatter c z i

theorem area_total (a b c : F → V) (x y z A : F → ℝ) (h : ∀ f, x f + y f + z f = A f) :
    ∑ i, gather a b c x y z i = ∑ f, A f := by
  simp only [gather, Finset.sum_add_distrib, scatter_total]
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun f _ => h f

/-- Closed triangles or periodic identifications, with two faces per edge. -/
theorem gauss_bonnet (a b c : F → V) (α β γ : F → ℝ) (edges : ℕ)
    (angles : ∀ f, α f + β f + γ f = π) (incidence : 3 * Fintype.card F = 2 * edges) :
    ∑ i, (2*π - gather a b c α β γ i) =
      2*π * ((Fintype.card V : ℝ) - edges + Fintype.card F) := by
  have h : 3 * (Fintype.card F : ℝ) = 2 * edges := by exact_mod_cast incidence
  rw [Finset.sum_sub_distrib, area_total a b c α β γ (fun _ => π) angles]
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  linarith [congrArg (fun r : ℝ => r * π) h]

end Scatter

def bend (κ A H C₀ : ℝ) : ℝ := κ / 2 * (H - C₀)^2 * A

theorem bend_nonneg {κ A : ℝ} (hk : 0 ≤ κ) (ha : 0 ≤ A) (H C₀ : ℝ) :
    0 ≤ bend κ A H C₀ := by unfold bend; positivity

/-- Zero spontaneous curvature, twice-mean curvature scaled inversely with length. -/
theorem bend_dilation (κ A H : ℝ) {r : ℝ} (hr : 0 < r) :
    bend κ (r^2*A) (H/r) 0 = bend κ A H 0 := by
  unfold bend
  field_simp [hr.ne']
  ring

abbrev Point := Fin 3 → ℝ

def center (p : V → Point) (k : Fin 3) : ℝ := (∑ i, p i k) / Fintype.card V

def triple (a b c : Point) : ℝ :=
  a 0 * (b 1 * c 2 - b 2 * c 1) + a 1 * (b 2 * c 0 - b 0 * c 2) +
  a 2 * (b 0 * c 1 - b 1 * c 0)

def volume (a b c : F → V) (p : V → Point) : ℝ :=
  (∑ f, triple (p (a f) - center p) (p (b f) - center p) (p (c f) - center p)) / 6

theorem centered [Nonempty V] (p : V → Point) (r : ℝ) (d : Point) (i : V) :
    (fun k => r * p i k + d k) - center (fun j k => r * p j k + d k) =
      fun k => r * (p i k - center p k) := by
  funext k
  simp only [Pi.sub_apply, center, Finset.sum_add_distrib, Finset.sum_const,
    Finset.card_univ, nsmul_eq_mul, ← Finset.mul_sum]
  have hv : (Fintype.card V : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  field_simp [hv]
  ring

/-- Includes translation (r = 1) and orientation reversal (r < 0). -/
theorem volume_similarity [Nonempty V] (a b c : F → V) (p : V → Point) (r : ℝ) (d : Point) :
    volume a b c (fun j k => r * p j k + d k) = r^3 * volume a b c p := by
  unfold volume
  rw [← mul_div_assoc, Finset.mul_sum]
  congr 1
  refine Finset.sum_congr rfl fun f _ => ?_
  rw [centered, centered, centered]
  simp only [triple, Pi.sub_apply]
  ring

end
end CellsProofs.Tissue.TriangulatedMembrane
