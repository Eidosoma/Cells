import Mathlib.Analysis.Convex.Jensen
import Mathlib.InformationTheory.KullbackLeibler.KLFun
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! # FR-69 exchange on a finite graph

For one species let C be the equilibrium amounts at unit bulk activity (1 mM).
Write nᵢ = Cᵢ xᵢ. An edge transfers Cᵢ pᵢⱼ (xᵢ - xⱼ) in one Euler step.
Here pᵢⱼ is the time step times the one-way exit rate. All equalities are over ℝ.
-/

namespace CellsProofs.Tissue.VolumeSurfaceExchange

open InformationTheory
noncomputable section

/-- V is in pL. A is in µm². The bulk rate uses V converted to µm³. -/
theorem binding_balance (h m A : ℝ) {V kon koff : ℝ} (hv : 0 < V) (hk : 0 < koff)
    (kon_pos : 0 < kon) (b s : ℝ) :
    let C := A * kon / (1000 * koff)
    V * (h * m * A * kon / (1000 * V)) = C * (h * m * koff) ∧
    h * A * m * (kon * (V * b / (1000 * V)) - koff * (kon / (1000 * koff) * s)) =
      C * (h * m * koff) * (b - s) ∧
    0 < kon / (1000 * koff) := by
  dsimp only
  refine ⟨?_, ?_, div_pos kon_pos (by positivity)⟩
  all_goals field_simp [hv.ne', hk.ne']; ring

/-- Common surface density at unit activity is K. K = 1 also covers lateral-only species. -/
theorem lateral_balance {A B : ℝ} (ha : 0 < A) (hb : 0 < B) (K h D w x y : ℝ) :
    A * K * (h * D * w / A) = B * K * (h * D * w / B) ∧
    h * D * w * (A * K * x / A - B * K * y / B) = (A * K) * (h * D * w / A) * (x - y) := by
  constructor <;> field_simp [ha.ne', hb.ne'] <;> ring

theorem binding_stall {m kon koff : ℝ} (hm : 0 < m) (hk : 0 < koff) (c σ : ℝ) :
    m * (kon * c - koff * σ) = 0 ↔ σ = kon * c / koff := by
  rw [mul_eq_zero, or_iff_right hm.ne', sub_eq_zero, eq_div_iff hk.ne', mul_comm σ]
  exact eq_comm

/-- G/RT per patch including the standard potential −log K. At zero both sides vanish. -/
theorem surface_energy {K : ℝ} (hk : 0 < K) (A : ℝ) {x : ℝ} (hx : 0 ≤ x) :
    A * K * x * (Real.log (K * x) - 1 - Real.log K) =
      A * K * (klFun x - 1) := by
  rcases hx.eq_or_lt with h | h
  · simp [← h, klFun_apply]
  rw [Real.log_mul hk.ne' h.ne', klFun_apply]
  ring

/-- Positive one-way factors only. Splitting the log avoids forming an extreme ratio. -/
theorem edge_dissipation {x y : ℝ} (hx : 0 < x) (hy : 0 < y) :
    (x - y) * Real.log (x / y) = (x - y) * (Real.log x - Real.log y) ∧
    0 ≤ (x - y) * Real.log (x / y) := by
  rw [Real.log_div hx.ne' hy.ne']
  refine ⟨rfl, ?_⟩
  rcases le_total x y with h | h
  · exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr h)
      (sub_nonpos.mpr (Real.log_le_log hx h))
  · exact mul_nonneg (sub_nonneg.mpr h) (sub_nonneg.mpr (Real.log_le_log hy h))

open Filter Topology in
/-- The one-sided rate diverges at an empty receiver even though the step heat is finite. -/
theorem empty_receiver {x : ℝ} (hx : 0 < x) :
    Tendsto (fun y => (x-y) * (Real.log x - Real.log y)) (𝓝[>] 0) atTop := by
  have diff : Tendsto (fun y => x-y) (𝓝[>] (0 : ℝ)) (𝓝 x) := by
    have to_zero : Tendsto (fun y => y) (𝓝[>] (0 : ℝ)) (𝓝 0) :=
      tendsto_id.mono_left nhdsWithin_le_nhds
    simpa only [sub_zero] using (tendsto_const_nhds (x := x)).sub to_zero
  apply diff.pos_mul_atTop hx
  simp only [sub_eq_add_neg]
  exact tendsto_atTop_add_const_left _ _ (tendsto_neg_atTop_iff.mpr Real.tendsto_log_nhdsGT_zero)

/-- The large positive increment branch can use endpoint logs with the same exact result. -/
theorem increment_log {n dn : ℝ} (h : 0 < n) (h' : 0 < n + dn) :
    Real.log (1 + dn/n) = Real.log (n+dn) - Real.log n := by
  rw [← Real.log_div h'.ne' h.ne', add_div, div_self h.ne']

variable {ι : Type*} [Fintype ι]

def amount (C x : ι → ℝ) : ℝ := ∑ i, C i * x i

/-- G/RT up to the state-independent sum of the capacities. -/
def energy (C x : ι → ℝ) : ℝ := amount C (fun i => klFun (x i))

def euler (p : ι → ι → ℝ) (x : ι → ℝ) (i : ι) : ℝ :=
  (1 - ∑ j, p i j) * x i + ∑ j, p i j * x j

structure Step (C : ι → ℝ) (p : ι → ι → ℝ) : Prop where
  capacity : ∀ i, 0 < C i
  rate : ∀ i j, 0 ≤ p i j
  bound : ∀ i, ∑ j, p i j ≤ 1 / 2
  balance : ∀ i j, C i * p i j = C j * p j i

variable {C : ι → ℝ} {p : ι → ι → ℝ}

theorem euler_flux (p : ι → ι → ℝ) (x : ι → ℝ) (i : ι) :
    euler p x i = x i + ∑ j, p i j * (x j - x i) := by
  simp only [euler, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
  ring

theorem equilibrium (p : ι → ι → ℝ) (a : ℝ) :
    euler p (fun _ => a) = fun _ => a := by
  funext i
  simp [euler_flux]

theorem euler_mass (g : Step C p) (x : ι → ℝ) : amount C (euler p x) = amount C x := by
  have h : ∑ i, ∑ j, C i * p i j * x j = ∑ i, ∑ j, C i * p i j * x i := by
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by rw [g.balance j i]
  simp only [amount, euler_flux, Finset.mul_sum, mul_add, mul_sub, ← mul_assoc,
    Finset.sum_add_distrib, Finset.sum_sub_distrib, h, sub_self, add_zero]

theorem euler_lower (g : Step C p) {x : ι → ℝ} (hx : ∀ i, 0 ≤ x i) (i : ι) :
    x i / 2 ≤ euler p x i := by
  have a := mul_le_mul_of_nonneg_right (g.bound i) (hx i)
  have b : 0 ≤ ∑ j, p i j * x j :=
    Finset.sum_nonneg fun j _ => mul_nonneg (g.rate i j) (hx j)
  unfold euler
  linarith

theorem euler_energy (g : Step C p) {x : ι → ℝ} (hx : ∀ i, 0 ≤ x i) :
    energy C (euler p x) ≤ energy C x := by
  unfold energy
  rw [← euler_mass g (fun i => klFun (x i))]
  refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (g.capacity i).le
  have bound : 0 ≤ 1 - ∑ j, p i j := by linarith [g.bound i]
  simpa only [smul_eq_mul] using convexOn_klFun.map_add_sum_le
    (t := Finset.univ) (w := p i) (p := x) (q := x i)
    (fun j _ => g.rate i j) (sub_add_cancel 1 _) (fun j _ => hx j) bound (hx i)

def blend (a : ℝ) (x y : ι → ℝ) (i : ι) : ℝ := (1-a) * x i + a * y i

def stage (p : ι → ι → ℝ) (x : ι → ℝ) : ι → ℝ :=
  blend (1/4) x (euler p (euler p x))

def step (p : ι → ι → ℝ) (x : ι → ℝ) : ι → ℝ :=
  blend (2/3) x (euler p (stage p x))

/-- Increments from the three calls to the rate kernel, in the engine's 1:1:4 order. -/
theorem integrated_flux (p : ι → ι → ℝ) (x : ι → ℝ) (i : ι) :
    step p x i = x i + ((euler p x i - x i) +
      (euler p (euler p x) i - euler p x i) +
      4 * (euler p (stage p x) i - stage p x i)) / 6 := by
  unfold step stage blend
  ring

private theorem blend_mass (a : ℝ) (C x y : ι → ℝ) :
    amount C (blend a x y) = (1-a) * amount C x + a * amount C y := by
  simp only [amount, blend, mul_add, Finset.sum_add_distrib, Finset.mul_sum]
  congr 1 <;> exact Finset.sum_congr rfl fun i _ => by ring

theorem step_mass (g : Step C p) (x : ι → ℝ) : amount C (step p x) = amount C x := by
  rw [step, blend_mass, euler_mass g, stage, blend_mass, euler_mass g, euler_mass g]
  ring

private theorem blend_energy (g : Step C p) {x y : ι → ℝ} (hx : ∀ i, 0 ≤ x i)
    (hy : ∀ i, 0 ≤ y i) {a : ℝ} (ha : 0 ≤ a) (hb : a ≤ 1) :
    energy C (blend a x y) ≤ (1-a) * energy C x + a * energy C y := by
  unfold energy
  rw [← blend_mass]
  refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (g.capacity i).le
  simpa only [smul_eq_mul] using convexOn_klFun.2
    (Set.mem_Ici.mpr (hx i)) (Set.mem_Ici.mpr (hy i)) (sub_nonneg.mpr hb) ha (sub_add_cancel 1 a)

/-- Includes zero initial surface amounts. A positive bulk amount stays strictly positive. -/
theorem step_bounds (g : Step C p) {x : ι → ℝ} (hx : ∀ i, 0 ≤ x i) :
    (∀ i, x i / 2 ≤ step p x i) ∧ 0 ≤ energy C x - energy C (step p x) := by
  have pos {y : ι → ℝ} (h : ∀ i, 0 ≤ y i) (i : ι) : 0 ≤ euler p y i :=
    le_trans (div_nonneg (h i) (by norm_num)) (euler_lower g h i)
  have h₁ := pos hx
  have h₂ := pos h₁
  have h₃ (i : ι) : 0 ≤ stage p x i := by
    unfold stage blend
    linarith [hx i, h₂ i]
  constructor
  · intro i
    have h := euler_lower g h₃ i
    unfold step stage blend at *
    linarith [hx i, h₂ i]
  · have a : energy C (stage p x) ≤ energy C x := by
      have h := blend_energy g hx h₂ (a := 1/4) (by norm_num) (by norm_num)
      unfold stage
      linarith [euler_energy g hx, euler_energy g h₁]
    have b := blend_energy g hx (pos h₃) (a := 2/3) (by norm_num) (by norm_num)
    unfold step
    linarith [euler_energy g h₃]

end
end CellsProofs.Tissue.VolumeSurfaceExchange
