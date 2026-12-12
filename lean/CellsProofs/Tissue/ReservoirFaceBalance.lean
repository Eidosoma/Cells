import CellsProofs.Tissue.ContinuumFieldExchange
import CellsProofs.Transport.GrandResistance
import Mathlib.Data.Real.StarOrdered

/-! # Oriented face readout and closed finite reservoirs (FR-84 Phase 2c)
Face transfers are positive along each axis, including at the low boundary.
Slot debits are positive out of the voxel. Finite reservoirs are inside the
energy and material accounting boundary.
-/
namespace CellsProofs.Tissue.ReservoirFaceBalance

open CellsProofs.Tissue.ContinuumFieldExchange (ideal relative relative_nonneg weighted_relative)
open scoped BigOperators

noncomputable section

/-- Sum the three outward-minus-inward face pairs at voxel (x,y,z). -/
def divergence (fx fy fz : ℕ → ℕ → ℕ → ℝ) (x y z : ℕ) : ℝ :=
  fx (x+1) y z - fx x y z + (fy x (y+1) z - fy x y z) + (fz x y (z+1) - fz x y z)

/-- A step can comprise arbitrarily many directional sweeps and simultaneous port transfers. -/
theorem voxel_balance (n x y z : ℕ) (stock debit : ℕ → ℝ)
    (fx fy fz : ℕ → ℕ → ℕ → ℕ → ℝ)
    (sweep : ∀ t < n, stock (t+1) = stock t - debit t - divergence (fx t) (fy t) (fz t) x y z) :
    stock n - stock 0 +
      divergence (fun i j k => ∑ t ∈ Finset.range n, fx t i j k)
        (fun i j k => ∑ t ∈ Finset.range n, fy t i j k)
        (fun i j k => ∑ t ∈ Finset.range n, fz t i j k) x y z +
      (∑ t ∈ Finset.range n, debit t) = 0 := by
  have h : ∑ t ∈ Finset.range n, ((stock (t+1) - stock t) + divergence (fx t) (fy t) (fz t) x y z + debit t) = 0 :=
    Finset.sum_eq_zero fun t ht => by rw [sweep t (Finset.mem_range.mp ht)]; ring
  unfold divergence at *
  simp only [Finset.sum_add_distrib] at h
  rw [Finset.sum_range_sub stock] at h
  simpa only [Finset.sum_sub_distrib] using h

theorem slab_boundary (f : ℕ → ℝ) (n : ℕ) :
    ∑ i ∈ Finset.range n, (f (i+1) - f i) = f n - f 0 := Finset.sum_range_sub f n

variable {I : Type*} [Fintype I]

/-- A constant reference stock cancels between old and new reservoir inventories. -/
theorem closed_inventory (anchor inc : ℝ) (transfer change : I → ℝ)
    (cellBalance : ∑ i, change i = ∑ i, transfer i) :
    (anchor + (inc - ∑ i, transfer i)) + ∑ i, change i = anchor + inc := by rw [cellBalance]; ring

/-- Explicit mixing replaces fractions of reservoir volume; its heat is the ideal
free energy before minus after, measured at the arithmetic mean concentration. -/
theorem explicit_heat (w c : I → ℝ) {mean volumeRT : ℝ} (hw : ∀ i, 0 ≤ w i)
    (hs : ∑ i, w i = 1) (hm : ∑ i, w i * c i = mean)
    (hc : ∀ i, 0 < c i) (hy : 0 < mean) (hv : 0 ≤ volumeRT) :
    volumeRT * (∑ i, w i * ideal (-1) (c i) - ideal (-1) mean) =
      volumeRT * ∑ i, w i * relative (c i) mean ∧
    0 ≤ volumeRT * ∑ i, w i * relative (c i) mean := by
  constructor
  · rw [weighted_relative (-1) w c hs hm hc hy]
  · exact mul_nonneg hv (Finset.sum_nonneg fun i _ => mul_nonneg (hw i) (relative_nonneg (hc i) hy))

/-- Sum the explicit mixing losses over every voxel and finite reservoir. The column
condition returns each source volume in full. The summed inventory is conserved. -/
theorem explicit_closed (vol old new : I → ℝ) (w : I → I → ℝ)
    (hv : ∀ i, 0 ≤ vol i) (ho : ∀ i, 0 < old i) (hn : ∀ i, 0 < new i)
    (hw : ∀ i j, 0 ≤ w i j) (rows : ∀ i, ∑ j, w i j = 1)
    (columns : ∀ j, ∑ i, vol i * w i j = vol j)
    (mix : ∀ i, ∑ j, w i j * old j = new i) :
    (∑ i, vol i * new i) = ∑ i, vol i * old i ∧
    (∑ i, vol i * ideal (-1) (old i)) - (∑ i, vol i * ideal (-1) (new i)) =
      ∑ i, vol i * ∑ j, w i j * relative (old j) (new i) ∧
    0 ≤ ∑ i, vol i * ∑ j, w i j * relative (old j) (new i) := by
  have conserve (f : I → ℝ) :
      (∑ i, vol i * ∑ j, w i j * f j) = ∑ j, vol j * f j := by
    simp_rw [Finset.mul_sum, ← mul_assoc]
    rw [Finset.sum_comm]
    simp_rw [← Finset.sum_mul, columns]
  have localHeat (i : I) := explicit_heat (w i) old (hw i) (rows i) (mix i) ho (hn i) (hv i)
  refine ⟨?_, ?_, Finset.sum_nonneg fun i _ => (localHeat i).2⟩
  · simpa only [mix] using conserve old
  · rw [← conserve (fun i => ideal (-1) (old i)), ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by simpa only [mul_sub] using (localHeat i).1

/-- At an implicit diffusive interface the chemical current times its potential drop is nonnegative. -/
theorem interface_heat {a b k : ℝ} (ha : 0 < a) (hb : 0 < b) (hk : 0 ≤ k) :
    0 ≤ k * ((a-b) * (Real.log a - Real.log b)) := by
  apply mul_nonneg hk
  rcases le_total a b with h | h
  · exact mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr h)
      (sub_nonpos.mpr (Real.strictMonoOn_log.monotoneOn ha hb h))
  · exact mul_nonneg (sub_nonneg.mpr h) (sub_nonneg.mpr (Real.strictMonoOn_log.monotoneOn hb ha h))

/-- The power at the endpoints of an internal face is its flux times a potential difference. -/
theorem face_power {E : Type*} [Fintype E] [DecidableEq I] (potential stockLoss : I → ℝ)
    (left right : E → I) (flux : E → ℝ)
    (balance : ∀ i, stockLoss i = ∑ e,
      ((if i = left e then flux e else 0) - (if i = right e then flux e else 0))) :
    ∑ i, potential i * stockLoss i = ∑ e, flux e * (potential (left e) - potential (right e)) := by
  simp_rw [balance, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro e _
  simp [mul_sub, mul_ite, Finset.sum_sub_distrib, mul_comm]

/-- Implicit heat includes the change of state of the reservoir itself. For a closed
grid the net chemical work across the outer boundary is zero. -/
theorem implicit_heat {E : Type*} [Fintype E] [DecidableEq I] (vol old new : I → ℝ)
    (left right : E → I) (k : E → ℝ) (hv : ∀ i, 0 ≤ vol i) (ho : ∀ i, 0 < old i)
    (hn : ∀ i, 0 < new i) (hk : ∀ e, 0 ≤ k e)
    (balance : ∀ i, vol i * (old i - new i) = ∑ e,
      ((if i = left e then k e * (new (left e) - new (right e)) else 0) -
       (if i = right e then k e * (new (left e) - new (right e)) else 0))) :
    let drop := ∑ i, vol i * (ideal (-1) (old i) - ideal (-1) (new i))
    let heat := (∑ i, vol i * relative (old i) (new i)) +
      ∑ e, k e * ((new (left e) - new (right e)) * (Real.log (new (left e)) - Real.log (new (right e))))
    drop = heat ∧ 0 ≤ heat ∧ -drop + heat = 0 := by
  dsimp only
  have powerBalance : ∑ i, Real.log (new i) * (vol i * (old i - new i)) =
      ∑ e, k e * ((new (left e) - new (right e)) *
        (Real.log (new (left e)) - Real.log (new (right e)))) := by
    simpa only [mul_assoc] using face_power (fun i => Real.log (new i))
      (fun i => vol i * (old i - new i)) left right (fun e => k e * (new (left e) - new (right e))) balance
  have eqn (i : I) : vol i * (ideal (-1) (old i) - ideal (-1) (new i)) =
      vol i * relative (old i) (new i) + Real.log (new i) * (vol i * (old i - new i)) := by
    rw [CellsProofs.Tissue.ContinuumFieldExchange.relative_expand (-1) (ho i) (hn i)]
    unfold ideal
    ring
  simp_rw [eqn]
  rw [Finset.sum_add_distrib, powerBalance]
  exact ⟨rfl, add_nonneg (Finset.sum_nonneg fun i _ => mul_nonneg (hv i) (relative_nonneg (ho i) (hn i)))
    (Finset.sum_nonneg fun e _ => interface_heat (hn _) (hn _) (hk e)), neg_add_cancel _⟩

/-- Eliminate the two finite boundary concentrations in the implicit half-sweep. -/
theorem reservoir_schur (a b c d l r : ℝ) (hd : a*d-b*c ≠ 0) :
    let lo := (d*l-b*r)/(a*d-b*c)
    let hi := (a*r-c*l)/(a*d-b*c)
    a*lo+b*hi = l ∧ c*lo+d*hi = r := by
  dsimp only
  constructor <;> field_simp [hd] <;> ring

section Diffusion

open Matrix
open scoped Matrix

variable {N E : Type*} [Fintype E] [DecidableEq E]

/-- Backward Euler in concentration coordinates. A row of the face incidence matrix
subtracts the concentrations at its endpoints. The step scales each face conductance. -/
def diffusionMatrix [DecidableEq N] (volume : N → ℝ) (g : E → ℝ)
    (step : ℝ) (incidence : Matrix E N ℝ) : Matrix N N ℝ :=
  diagonal volume + incidenceᴴ * diagonal (fun e => step * g e) * incidence

theorem diffusion_posDef [Fintype N] [DecidableEq N] {volume : N → ℝ} {g : E → ℝ}
    {step : ℝ} (incidence : Matrix E N ℝ) (hv : ∀ i, 0 < volume i)
    (hg : ∀ e, 0 ≤ g e) (ht : 0 ≤ step) :
    (diffusionMatrix volume g step incidence).PosDef := by
  exact (PosDef.diagonal hv).add_posSemidef
    ((posSemidef_diagonal_iff.mpr (fun e => mul_nonneg ht (hg e))).conjTranspose_mul_mul_same incidence)

variable [DecidableEq I]

/-- Eliminate all voxel concentrations, retaining the low and high reservoir faces. -/
def reservoirSchur (M : Matrix (I ⊕ Fin 2) (I ⊕ Fin 2) ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  M.toBlocks₂₂ - M.toBlocks₂₁ * M.toBlocks₁₁⁻¹ * M.toBlocks₁₂

/-- Strictly positive storage at every voxel and reservoir makes the reduced
two-face determinant positive, including when faces have zero conductance. -/
theorem reservoir_det_pos {volume : I ⊕ Fin 2 → ℝ} {g : E → ℝ} {step : ℝ}
    (incidence : Matrix E (I ⊕ Fin 2) ℝ) (hv : ∀ i, 0 < volume i)
    (hg : ∀ e, 0 ≤ g e) (ht : 0 ≤ step) :
    0 < (reservoirSchur (diffusionMatrix volume g step incidence)).det := by
  let M := diffusionMatrix volume g step incidence
  have hm : M.PosDef := diffusion_posDef incidence hv hg ht
  have off : M.toBlocks₁₂ᴴ = M.toBlocks₂₁ := by
    ext i j
    exact congrFun (congrFun hm.1 (Sum.inr i)) (Sum.inl j)
  have blocks : (fromBlocks M.toBlocks₁₁ M.toBlocks₁₂ M.toBlocks₁₂ᴴ M.toBlocks₂₂).PosDef := by
    rwa [off, fromBlocks_toBlocks]
  change 0 < (M.toBlocks₂₂ - M.toBlocks₂₁ * M.toBlocks₁₁⁻¹ * M.toBlocks₁₂).det
  rw [← off]
  exact (CellsProofs.Transport.GrandResistance.effective_posDef blocks).det_pos

/-- The public two-face formula solves both reservoir equations for any right-hand side. -/
theorem reservoir_schur_solve {volume : I ⊕ Fin 2 → ℝ} {g : E → ℝ} {step : ℝ}
    (incidence : Matrix E (I ⊕ Fin 2) ℝ) (hv : ∀ i, 0 < volume i)
    (hg : ∀ e, 0 ≤ g e) (ht : 0 ≤ step) (l r : ℝ) :
    let S := reservoirSchur (diffusionMatrix volume g step incidence)
    let lo := (S 1 1 * l - S 0 1 * r) / S.det
    let hi := (S 0 0 * r - S 1 0 * l) / S.det
    S 0 0 * lo + S 0 1 * hi = l ∧ S 1 0 * lo + S 1 1 * hi = r := by
  let S := reservoirSchur (diffusionMatrix volume g step incidence)
  have hd : 0 < S.det := reservoir_det_pos incidence hv hg ht
  rw [det_fin_two] at hd
  simpa only [det_fin_two] using reservoir_schur (S 0 0) (S 0 1) (S 1 0) (S 1 1) l r hd.ne'

end Diffusion

end
end CellsProofs.Tissue.ReservoirFaceBalance
