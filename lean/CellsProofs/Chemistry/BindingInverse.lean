import CellsProofs.Chemistry.BindingResolution

/-! # When a binding inverse loses a ligand response

Two ligands compete for a single 1 mM binder. The three statistical weights
are 1, K x₁ and K x₂ in mM units. At equal ligand totals of 1/2 mM the free
concentrations coincide. In a 1 pL node the concentration and amount
derivatives have the same numerical values in mM and fmol units. -/

namespace CellsProofs.Chemistry.BindingInverse

open Real BindingCurvature BindingResolution
open scoped Matrix

noncomputable section

def free (K : ℝ) := 1 / (1 + √(1 + 4*K))

/-- The positive symmetric root gives bound fraction 1/2 - x per ligand.
The free binder fraction is 2x. -/
theorem balance {K : ℝ} (hk : 0 < K) :
    let x := free K
    0 < x ∧ x < 1/2 ∧ 4*K*x^2 + 2*x = 1 ∧
      K*x / (1 + 2*K*x) = 1/2 - x ∧ 1 / (1 + 2*K*x) = 2*x := by
  dsimp only
  have hx : 0 < free K := by unfold free; positivity
  have eq : 4*K*(free K)^2 + 2*free K = 1 := by
    unfold free
    have hd : 0 < 1 + √(1 + 4*K) := by positivity
    field_simp
    nlinarith only [sq_sqrt (show 0 ≤ 1 + 4*K by positivity)]
  refine ⟨hx, ?_, eq, ?_, ?_⟩
  · linarith only [eq, show 0 < 4*K*(free K)^2 by positivity]
  · field_simp
    linarith only [eq]
  · field_simp
    linarith only [eq]

/-- Equal total concentrations imply equal free concentrations. The
positive symmetric solution is unique. -/
theorem unique {K x y : ℝ} (hk : 0 < K) (hx : 0 < x) (hy : 0 < y)
    (tx : x + K*x/(1 + K*x + K*y) = 1/2)
    (ty : y + K*y/(1 + K*x + K*y) = 1/2) :
    x = free K ∧ y = free K := by
  have d : 0 < 1 + K*x + K*y := by positivity
  have eq : (x-y)*(1 + K/(1+K*x+K*y)) = 0 := by
    rw [mul_add, mul_one, ← mul_div_assoc, sub_mul, sub_div, mul_comm x K, mul_comm y K]
    linarith only [tx, ty]
  have same := sub_eq_zero.mp ((mul_eq_zero.mp eq).resolve_right (by positivity))
  subst y
  obtain ⟨hf, _, hf', _⟩ := balance hk
  have poly : 4*K*x^2 + 2*x = 1 := by
    field_simp at tx
    linarith only [tx]
  have factor : (x-free K)*(4*K*(x+free K)+2) = 0 := by linarith only [poly, hf']
  have h := sub_eq_zero.mp ((mul_eq_zero.mp factor).resolve_right (by positivity))
  exact ⟨h, h⟩

def response (x : ℝ) := exclusive x x (1/2 - x) (1/2 - x)

/-- Half the reciprocal of the common eigenvalue. -/
def center (x : ℝ) := 1 / (4*x*(1-x))

def block (x : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![center x + 1, center x - 1; center x - 1, center x + 1]

/-- The ligand block is the exact inverse of the covariance response. -/
theorem inverse {x : ℝ} (hx : 0 < x) (hs : x < 1/2) :
    (response x)⁻¹ = block x := by
  have h : 0 < 1-x := by linarith
  apply Matrix.inv_eq_right_inv
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [response, exclusive, block, center, Matrix.mul_apply, Fin.sum_univ_two] <;>
    field_simp <;> ring

/-- Opposite drives of equal size leave the common mode out of the solve. -/
theorem opposite {x : ℝ} (hx : 0 < x) (hs : x < 1/2) (t : ℝ) :
    response x *ᵥ ![2*t, -(2*t)] = ![t, -t] ∧
    (response x)⁻¹ *ᵥ ![t, -t] = ![2*t, -(2*t)] := by
  rw [inverse hx hs]
  constructor <;> ext i <;> fin_cases i <;>
    simp [response, exclusive, block, Matrix.mulVec, dotProduct, Fin.sum_univ_two] <;> ring

private theorem strength :
    5540622384393510050 * 10^16 < exp 80 ∧ exp 80 < 5540622384393510054 * 10^16 := by
  obtain ⟨lo, hi⟩ := abs_le.mp exp_one_near_20
  have a : 363916618873/133877442384 - 1/10^20 ≤ exp 1 := by linarith
  have b : exp 1 ≤ 363916618873/133877442384 + 1/10^20 := by linarith
  rw [show exp 80 = exp 1 ^ 80 by simp [← exp_nat_mul]]
  exact ⟨lt_of_lt_of_le (by norm_num) (pow_le_pow_left₀ (by norm_num) a 80),
    lt_of_le_of_lt (pow_le_pow_left₀ (exp_pos _).le b 80) (by norm_num)⟩

/-- Rational endpoints straddle the mass balance even at the extremes of
the imported enclosure of exp 1. -/
theorem free_bounds :
    2124177127645794492/10^36 < free (exp 80) ∧
      free (exp 80) < 2124177127645794494/10^36 := by
  obtain ⟨hx, _, eq, _⟩ := balance (exp_pos 80)
  obtain ⟨lo, hi⟩ := strength
  constructor
  · by_contra! h
    have : 4 * exp 80 * free (exp 80)^2 + 2*free (exp 80) < 1 := calc
      _ ≤ (4:ℝ) * (5540622384393510054 * 10^16) * (2124177127645794492/10^36)^2 +
          2*(2124177127645794492/10^36) := by gcongr
      _ < 1 := by norm_num
    exact (ne_of_lt this) eq
  · by_contra! h
    have : 1 < 4 * exp 80 * free (exp 80)^2 + 2*free (exp 80) := calc
      _ < (4:ℝ) * (5540622384393510050 * 10^16) * (2124177127645794494/10^36)^2 +
          2*(2124177127645794494/10^36) := by norm_num
      _ ≤ _ := by gcongr
    exact (ne_of_gt this) eq

def stored : ℝ := 117692633418510000

theorem center_bounds :
    stored - 7 < center (free (exp 80)) ∧ center (free (exp 80)) < stored - 6 := by
  obtain ⟨lo, hi⟩ := free_bounds
  obtain ⟨hx, hs, _⟩ := balance (exp_pos 80)
  have pos : 0 < 1 - free (exp 80) := by linarith
  unfold center
  rw [lt_div_iff₀ (by positivity), div_lt_iff₀ (by positivity)]
  unfold stored
  constructor
  · calc
      _ ≤ ((117692633418510000:ℝ) - 7) *
          (4 * (2124177127645794494/10^36) * (1-2124177127645794492/10^36)) := by gcongr
      _ < 1 := by norm_num
  · calc
      _ < ((117692633418510000:ℝ) - 6) *
          (4 * (2124177127645794492/10^36) * (1-2124177127645794494/10^36)) := by norm_num
      _ ≤ _ := by gcongr

/-- Change units by an exact power of two. The signed-word model does
not impose finite exponent limits. -/
private theorem rescale (k : ℕ) (a : ℝ) : single (a/2^k) ↔ single a := by
  constructor
  · rintro ⟨n, z, ⟨m, e, hm, rfl⟩, h⟩
    refine ⟨n, m * 2^(e+k), ⟨m, e+k, hm, rfl⟩, ?_⟩
    push_cast at h ⊢
    rw [pow_add (2:ℝ) e]
    field_simp at h ⊢
    linarith only [h]
  · rintro ⟨n, z, hz, rfl⟩
    refine ⟨n+k, z, hz, ?_⟩
    rw [← Nat.add_assoc, pow_add (2:ℝ) (55+n)]
    field_simp

private theorem scale_nearest (k : ℕ) (a b : ℝ) :
    nearest a b ↔ nearest (a/2^k) (b/2^k) := by
  have norm (c : ℝ) : |a/2^k - c/2^k| = |a-c|/2^k := by
    rw [← sub_div, abs_div, abs_of_pos (by positivity : (0:ℝ) < 2^k)]
  constructor
  · intro h
    refine ⟨(rescale k b).mpr h.1, fun c hc => ?_⟩
    have eq : c * 2^k / 2^k = c := by field_simp
    have ok : single (c * 2^k) := (rescale k _).mp (eq.symm ▸ hc : single (c * 2^k / 2^k))
    have le := div_le_div_of_nonneg_right (h.2 _ ok) (show (0:ℝ) ≤ 2^k by positivity)
    rwa [← norm, ← norm, eq] at le
  · intro h
    refine ⟨(rescale k b).mp h.1, fun c hc => ?_⟩
    have le := h.2 _ ((rescale k c).mpr hc)
    rwa [norm, norm, div_le_div_iff_of_pos_right (by positivity)] at le

/-- Around the center of the inverse, the spacing of a single word is 16.
Scaling by 2⁻⁵⁹ brings the entries into the existing 2⁻⁵⁵ grid lemma. -/
private theorem round_here {a : ℝ} (close : |a - stored| < 8) (b : ℝ) :
    nearest a b ↔ b = stored := by
  have norm (c : ℝ) : |a/2^59 - c/2^59| = |a-c|/2^59 := by
    rw [← sub_div, abs_div, abs_of_pos (by positivity : (0:ℝ) < 2^59)]
  have tick : stored/2^59 = ((7355789588656875:ℤ):ℝ)/2^55 := by norm_num [stored]
  have near : |a/2^59 - ((7355789588656875:ℤ):ℝ)/2^55| < 1/2^56 := by
    rw [← tick, norm]
    linarith only [close]
  rw [scale_nearest 59, unique_entry (by norm_num) (by rw [abs_of_pos (by positivity)]; norm_num) near, ← tick,
      div_left_inj' (by positivity)]

/-- Even rounding each exact entry to a nearest word erases the response
to opposite drives. No matrix factorization or iteration is assumed. -/
theorem stored_opposite (D : Matrix (Fin 2) (Fin 2) ℝ) :
    (∀ i j, nearest ((response (free (exp 80)))⁻¹ i j) (D i j)) ↔
      (∀ i j, D i j = stored) ∧ D *ᵥ ![1,-1] = 0 := by
  obtain ⟨hx, hs, _⟩ := balance (exp_pos 80)
  obtain ⟨lo, hi⟩ := center_bounds
  rw [inverse hx hs]
  have one (i j : Fin 2) : nearest (block (free (exp 80)) i j) (D i j) ↔ D i j = stored := by
    apply round_here
    fin_cases i <;> fin_cases j <;> simp [block, abs_lt] <;> constructor <;> linarith
  simp_rw [one]
  refine ⟨fun h => ⟨h, ?_⟩, And.left⟩
  ext i
  simp [Matrix.mulVec, dotProduct, Fin.sum_univ_two, h]

/-- More generally any two words of magnitude above 2⁵⁶ are at least 16 apart
or coincide. Even biased rounding cannot get within 2 of a difference of 2. -/
theorem contrast_floor {a b : ℝ} (wa : single a) (wb : single b)
    (ha : 2^56 < |a|) (hb : 2^56 < |b|) : 2 ≤ |(a-b)-2| := by
  have lattice (c : ℝ) (wc : single c) (hc : 2^56 < |c|) : ∃ z : ℤ, c = 16*z := by
    have big : 1/8 < |c / 2^59| := by
      rw [abs_div, abs_of_pos (by positivity : (0:ℝ) < 2^59)]
      linarith
    obtain ⟨z, hz⟩ := grid ((rescale 59 _).mpr wc) big
    exact ⟨z, by linarith⟩
  obtain ⟨i, rfl⟩ := lattice a wa ha
  obtain ⟨j, rfl⟩ := lattice b wb hb
  have h : 2 ≤ |(16*i-16*j)-2| := by
    by_contra! h
    rw [abs_lt] at h
    omega
  exact_mod_cast h

/-- Conservation rows for ligand 1, ligand 2 and binder, in species order
free 1, free 2, base, bound 1 and bound 2. -/
def totals : Matrix (Fin 3) (Fin 5) ℝ := !![1,0,0,1,0; 0,1,0,0,1; 0,0,1,1,1]

def gram (x b p : ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  !![x+p,0,p; 0,x+p,p; p,p,b+2*p]

/-- The second solve in the lag calculation has positive determinant for
positive free concentrations and nonnegative paired bound concentrations. -/
theorem conservation {x b p : ℝ} (hx : 0 < x) (hb : 0 < b) (hp : 0 ≤ p) :
    totals * Matrix.diagonal ![x,x,b,p,p] * totalsᵀ = gram x b p ∧
      0 < (gram x b p).det := by
  constructor
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [totals, gram, Matrix.mul_apply, Matrix.vecMul_diagonal, Fin.sum_univ_succ]
    ring
  · have eq : (gram x b p).det = (x+p)*(x*b + b*p + 2*x*p) := by
      simp [Matrix.det_fin_three, gram]
      ring
    rw [eq]
    positivity

private theorem half_near {a : ℝ} (h : |a - 1/2| < 1/2^55) (b : ℝ) :
    nearest a b ↔ b = 1/2 := by
  have tick : (1/2:ℝ)/2^1 = ((2^53:ℤ):ℝ)/2^55 := by norm_num
  have near : |a/2^1 - ((2^53:ℤ):ℝ)/2^55| < 1/2^56 := by
    rw [← tick, ← sub_div, abs_div, abs_of_pos (by positivity : (0:ℝ) < 2^1)]
    linarith
  rw [scale_nearest 1, unique_entry (by norm_num)
      (by rw [abs_of_pos (by positivity)]; norm_num) near, ← tick,
      div_left_inj' (by positivity)]

/-- The exact mass balances fix the diagonal at (1/2, 1/2, 1). Rounding
each entry separately makes the last row the sum of the first two. -/
theorem gram_loss (G : Matrix (Fin 3) (Fin 3) ℝ) :
    let x := free (exp 80)
    (∀ i j, nearest (gram x (2*x) (1/2-x) i j) (G i j)) ↔
      G = gram 0 0 (1/2) ∧ G *ᵥ ![1,1,-1] = 0 := by
  dsimp only
  let x := free (exp 80)
  have hx : 0 < x := (balance (exp_pos 80)).1
  have hi : x < 2124177127645794494/10^36 := free_bounds.2
  have h (b : ℝ) : nearest (1/2-x) b ↔ b = 1/2 :=
    half_near (by rw [abs_lt]; constructor <;> linarith) b
  have self (c b : ℝ) (hc : single c) : nearest c b ↔ b = c := by
    constructor
    · intro k
      have sq := k.2 _ hc
      simpa [abs_nonpos_iff, sub_eq_zero, eq_comm] using sq
    · rintro rfl
      exact ⟨hc, by simp⟩
  have zero : single 0 := ⟨0, 0, ⟨0, 0, by norm_num, by norm_num⟩, by norm_num⟩
  have one : single 1 := ⟨0, 2^55, ⟨1, 55, by norm_num, by norm_num⟩, by norm_num⟩
  have eq (i j : Fin 3) : nearest (gram x (2*x) (1/2-x) i j) (G i j) ↔
      G i j = gram 0 0 (1/2) i j := by
    fin_cases i <;> fin_cases j <;>
      simp [gram, -one_div, show 2 * (1/2:ℝ) = 1 by norm_num, show x + (1/2-x) = 1/2 by ring, show 2*x+2*(1/2-x) = 1 by ring,
        h, half_near (a := 1/2) (by norm_num), fun b => self 0 b zero, fun b => self 1 b one]
  change (∀ i j, nearest (gram x (2*x) (1/2-x) i j) (G i j)) ↔ _
  simp_rw [eq]
  refine ⟨fun e => ⟨Matrix.ext e, ?_⟩, fun e i j => by rw [e.1]⟩
  rw [Matrix.ext e]
  ext i
  fin_cases i <;> norm_num [gram, Matrix.mulVec, dotProduct, Fin.sum_univ_succ]

/-- For opposite drives the two free lags are y and -y, the base
lag vanishes and the bound lags are w and -w. The first equation
conserves ligand. The second applies the positive one-way flux J
to the lag difference after removing the equilibrium drift. -/
theorem lag_response {x p J : ℝ} (hx : 0 < x) (hp : 0 < p) (hj : 0 < J)
    (t y w : ℝ) :
    (x*y + p*w = 0 ∧ J*(y-w) = t - x*(t/(x+p))) ↔
    (y = p^2*t / ((x+p)^2*J) ∧ w = -x*p*t / ((x+p)^2*J)) := by
  have h : 0 < x+p := by positivity
  constructor
  · rintro ⟨mass, flux⟩
    field_simp at flux
    constructor <;> field_simp
    · linear_combination (x+p)*J*mass + p*flux
    · linear_combination (x+p)*J*mass - x*flux
  · rintro ⟨rfl, rfl⟩
    constructor <;> field_simp <;> ring

/-- Replace the binder total by the sum of ligand totals minus binder.
The third transformed row annihilates both bound species. -/
def change : Matrix (Fin 3) (Fin 3) ℝ := !![1,0,1; 0,1,1; 0,0,-1]

/-- Transform the counts before forming products. In the resulting
matrix even the smallest diagonal is a sum of positive free terms.
The last pivot also has a subtraction-free expression. -/
theorem free_pivot {x b p : ℝ} (hx : 0 < x) (hb : 0 < b) (hp : 0 ≤ p) :
    change * change = 1 ∧
    changeᵀ * totals = !![(1:ℝ),0,0,1,0; 0,1,0,0,1; 1,1,-1,0,0] ∧
    changeᵀ * gram x b p * change = !![x+p,0,x; 0,x+p,x; x,x,2*x+b] ∧
    2*x+b - 2*x^2/(x+p) = b + 2*x*p/(x+p) ∧ 0 < b + 2*x*p/(x+p) := by
  have h : 0 < x+p := by positivity
  refine ⟨?_, ?_, ?_, ?_, by positivity⟩
  · ext i j
    fin_cases i <;> fin_cases j <;> norm_num [change, Matrix.mul_apply, Fin.sum_univ_succ]
  · ext i j
    fin_cases i <;> fin_cases j <;> norm_num [change, totals, Matrix.mul_apply, Fin.sum_univ_succ]
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [change, gram, Matrix.mul_apply, Matrix.vecMul, dotProduct, Fin.sum_univ_succ]
    ring
  · field_simp
    ring

/-- A small residual in the total does not bound the free ligand to
similar relative accuracy. Even at twenty times the true free value,
the per-ligand residual is below 10⁻¹³ of the free-plus-bound scale,
while the excess relative to the two free pools exceeds 90%. -/
theorem residual_scale :
    let K := exp 80
    let a := 20 * free K
    let b := 1 / (1 + 2*K*a)
    let p := K*a / (1 + 2*K*a)
    0 < a+p-1/2 ∧ a+p-1/2 < (a+p)/10^13 ∧ 9/10 < (2*a-b)/(2*a+b) := by
  let K := exp 80
  let x := free K
  let a := 20*x
  let b := 1/(1+2*K*a)
  let p := K*a/(1+2*K*a)
  have hk : 0 < K := exp_pos 80
  have hx : 0 < x := (balance hk).1
  have hi : x < 2124177127645794494/10^36 := free_bounds.2
  have ha : 0 < a := by unfold a; positivity
  have hb : 0 < b := by unfold b; positivity
  have small : b ≤ 2*x := calc
    _ ≤ 1 / (1 + 2*K*x) := by
      unfold b
      have : x ≤ a := by unfold a; linarith
      gcongr
    _ = _ := (balance hk).2.2.2.2
  have eq : 2*p + b = 1 := by unfold p b; field_simp; ring
  change 0 < a+p-1/2 ∧ a+p-1/2 < (a+p)/10^13 ∧ 9/10 < (2*a-b)/(2*a+b)
  rw [lt_div_iff₀ (show 0 < 2*a+b by positivity)]
  have : a = 20*x := rfl
  exact ⟨by linarith, by linarith, by linarith⟩

end
end CellsProofs.Chemistry.BindingInverse
