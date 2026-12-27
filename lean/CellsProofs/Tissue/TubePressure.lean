import CellsProofs.Tissue.TubeNetwork
import Mathlib.LinearAlgebra.FiniteDimensional.Basic

/-! # Existence of the FR-67 pressure solve

The pressure equations decouple across connected components. We use
closed sets of nodes (unions of components) to avoid choosing a root or
excluding isolated nodes and parallel edges. A pressure port fixes a
pressure. A reference chosen on a floating component supplies no liquid.

This is an exact linear solve before the positive-volume check. It makes
no claim about factorization in floating point or acceptance of the step.
-/

namespace CellsProofs.Tissue.TubePressure

open CellsProofs.Tissue.ReservoirFaceBalance (face_power)

noncomputable section

/-- Orientation sets the sign of the reported flow only. -/
structure Network (N E : Type*) where
  tail : E → N
  head : E → N
  g : E → ℝ
  positive : ∀ e, 0 < g e

variable {N E : Type*} [DecidableEq N] [Fintype E] (G : Network N E)

def discharge (p : N → ℝ) (e : E) : ℝ :=
  G.g e * (p (G.tail e) - p (G.head e))

def outflow (p : N → ℝ) (i : N) : ℝ :=
  ∑ e, ((if i = G.tail e then discharge G p e else 0) -
    (if i = G.head e then discharge G p e else 0))

/-- Outside free, pressure is prescribed. On free nodes the storage
rate is k times the pressure difference from a fixed load, with k = 0 at rigid nodes.
The load belongs on the right hand side. -/
def system (free : Finset N) (k : N → ℝ) : (N → ℝ) →ₗ[ℝ] (N → ℝ) where
  toFun p i := if i ∈ free then outflow G p i + k i * p i else p i
  map_add' x y := by
    funext i
    simp only [Pi.add_apply]
    by_cases hi : i ∈ free
    · simp only [if_pos hi, mul_add]
      have h : outflow G (x+y) i = outflow G x i + outflow G y i := by
        unfold outflow
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun e _ => ?_
        simp only [discharge, Pi.add_apply]
        split_ifs <;> ring
      rw [h]
      ring
    · simp [hi]
  map_smul' a x := by
    funext i
    simp only [Pi.smul_apply, RingHom.id_apply, smul_eq_mul]
    by_cases hi : i ∈ free
    · simp only [if_pos hi]
      have h : outflow G (a • x) i = a * outflow G x i := by
        unfold outflow
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun e _ => ?_
        simp only [discharge, Pi.smul_apply, smul_eq_mul]
        split_ifs <;> ring
      rw [h]
      ring
    · simp [hi]

theorem system_apply (free : Finset N) (k p : N → ℝ) (i : N) :
    system G free k p i = if i ∈ free then outflow G p i + k i * p i else p i := rfl

/-- A closed region without a pressure port or a compliant wall. -/
def Floating (free : Finset N) (k : N → ℝ) (S : Finset N) : Prop :=
  S ⊆ free ∧ (∀ i ∈ S, k i = 0) ∧ ∀ e, G.tail e ∈ S ↔ G.head e ∈ S

def Anchored (free : Finset N) (k : N → ℝ) : Prop :=
  ∀ S, Floating G free k S → S = ∅

variable [Fintype N] {free S : Finset N} {k p : N → ℝ}

/-- Weight the port identity by a region's indicator. Every edge
contributes zero, even if it carries nonzero flow inside this region. -/
theorem closed_outflow (p : N → ℝ) (closed : ∀ e, G.tail e ∈ S ↔ G.head e ∈ S) :
    ∑ i ∈ S, outflow G p i = 0 := by
  have h := face_power (fun i => if i ∈ S then 1 else 0) (outflow G p)
    G.tail G.head (discharge G p) (fun _ => rfl)
  simp only [ite_mul, one_mul, zero_mul, Finset.sum_ite_mem, Finset.univ_inter] at h
  rw [h]
  exact Finset.sum_eq_zero fun e _ => by simp [closed e]

/-- Quadratic form for perturbations of free pressures with ports held
fixed. Both edge and wall terms have pressure times volume per time units. -/
theorem pressure_form (k : N → ℝ) (pins : ∀ i ∉ free, p i = 0) :
    ∑ i, p i * system G free k p i =
      (∑ e, G.g e * (p (G.tail e) - p (G.head e))^2) + ∑ i, k i * p i^2 := by
  have h := face_power p (outflow G p) G.tail G.head (discharge G p) (fun _ => rfl)
  simp only [discharge, mul_assoc, ← sq] at h
  rw [← h, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [system_apply]
  by_cases hi : i ∈ free
  · rw [if_pos hi]
    ring
  · simp [pins i hi]

private theorem zero_form (hk : ∀ i, 0 ≤ k i) (pins : ∀ i ∉ free, p i = 0)
    (h : ∑ i, p i * system G free k p i ≤ 0) :
    (∀ i, k i = 0 ∨ p i = 0) ∧ ∀ e, p (G.tail e) = p (G.head e) := by
  rw [pressure_form G k pins] at h
  have edges (e : E) (_ : e ∈ Finset.univ) :
      0 ≤ G.g e * (p (G.tail e) - p (G.head e))^2 :=
    mul_nonneg (G.positive e).le (sq_nonneg _)
  have walls (i : N) (_ : i ∈ Finset.univ) : 0 ≤ k i * p i^2 :=
    mul_nonneg (hk i) (sq_nonneg _)
  have ez := (Finset.sum_eq_zero_iff_of_nonneg edges).mp
    (le_antisymm (by linarith only [h, Finset.sum_nonneg walls]) (Finset.sum_nonneg edges))
  have wz := (Finset.sum_eq_zero_iff_of_nonneg walls).mp
    (le_antisymm (by linarith only [h, Finset.sum_nonneg edges]) (Finset.sum_nonneg walls))
  refine ⟨fun i => ?_, fun e => ?_⟩
  · simpa using wz i (Finset.mem_univ i)
  · simpa [(G.positive e).ne', sub_eq_zero] using ez e (Finset.mem_univ e)

/-- The only free pressure changes are constants on components with
neither wall nor pressure port. -/
theorem kernel_iff (hk : ∀ i, 0 ≤ k i) :
    system G free k p = 0 ↔
      (∀ i ∉ free, p i = 0) ∧ (∀ i, k i = 0 ∨ p i = 0) ∧
      ∀ e, p (G.tail e) = p (G.head e) := by
  constructor
  · intro h
    have pins : ∀ i ∉ free, p i = 0 := by
      intro i hi
      simpa only [system_apply, if_neg hi, Pi.zero_apply] using congrFun h i
    exact ⟨pins, zero_form G hk pins (by simp [h])⟩
  · rintro ⟨pins, walls, equal⟩
    funext i
    have hw := mul_eq_zero.mpr (walls i)
    have noFlow : ∀ e, discharge G p e = 0 := fun e => by simp [discharge, equal e]
    by_cases hi : i ∈ free
    · simp [system_apply, hi, outflow, noFlow, hw]
    · simp [system_apply, hi, pins i hi]

/-- The nonzero support of a null vector is a floating region. Conversely
the indicator of any floating region is a null vector. -/
theorem injective_iff_anchored (free : Finset N) (hk : ∀ i, 0 ≤ k i) :
    Function.Injective (system G free k) ↔ Anchored G free k := by
  rw [injective_iff_map_eq_zero]
  constructor
  · intro injective S hS
    let x := fun i => if i ∈ S then (1:ℝ) else 0
    have hz : system G free k x = 0 := by
      apply (kernel_iff G hk).mpr
      refine ⟨fun i hi => if_neg (fun h => hi (hS.1 h)), fun i => ?_, fun e => ?_⟩
      · by_cases hi : i ∈ S
        · exact Or.inl (hS.2.1 i hi)
        · exact Or.inr (if_neg hi)
      · simp [x, hS.2.2 e]
    apply Finset.eq_empty_of_forall_not_mem
    intro i hi
    simpa [x, hi] using congrFun (injective x hz) i
  · intro anchored x hx
    obtain ⟨pins, walls, along⟩ := (kernel_iff G hk).mp hx
    classical
    let S := Finset.univ.filter (fun i => x i ≠ 0)
    have mem (i : N) : i ∈ S ↔ x i ≠ 0 := by simp [S]
    have hS : Floating G free k S := by
      refine ⟨?_, ?_, ?_⟩
      · intro i hi
        exact Classical.byContradiction fun h => (mem i).mp hi (pins i h)
      · intro i hi
        exact (walls i).resolve_right ((mem i).mp hi)
      · intro e
        rw [mem, mem, along e]
    funext i
    have h := mem i
    rw [anchored S hS] at h
    simpa using h

/-- Prescribed-pressure nodes exchange whatever volume the other nodes
require. For free nodes the injection is specified instead. -/
def Solves (free : Finset N) (k source base pin p : N → ℝ) : Prop :=
  ∀ i, if i ∈ free then outflow G p i + k i * (p i - base i) = source i
    else p i = pin i

def rhs (free : Finset N) (k source base pin : N → ℝ) : N → ℝ :=
  fun i => if i ∈ free then source i + k i * base i else pin i

omit [Fintype N] in
theorem linear_equations {source base pin : N → ℝ} :
    Solves G free k source base pin p ↔ system G free k p = rhs free k source base pin := by
  rw [Solves, funext_iff]
  refine forall_congr' fun i => ?_
  rw [system_apply, rhs]
  by_cases hi : i ∈ free
  · simp only [if_pos hi, mul_sub]
    constructor <;> intro h <;> linarith only [h]
  · simp [hi]

/-- A pin on a floating component sets the pressure origin. If the
specified injections sum to zero there, dropping that node's equation
to set the gauge creates no port. Its balance follows from the others. -/
theorem restore_gauge {source base pin : N → ℝ} {i : N}
    (hS : Floating G free k S) (hi : i ∈ S)
    (balanced : ∑ j ∈ S, source j = 0)
    (gauged : Solves G (free.erase i) k source base pin p) :
    Solves G free k source base pin p := by
  have other (j : N) (hj : j ≠ i) :
      if j ∈ free then outflow G p j + k j * (p j - base j) = source j else p j = pin j := by
    have h : j ∈ free.erase i ↔ j ∈ free := by simp [hj]
    simpa only [h] using gauged j
  have h : ∑ j ∈ S, (outflow G p j - source j) = 0 := by
    rw [Finset.sum_sub_distrib, closed_outflow G p hS.2.2, balanced, sub_zero]
  rw [Finset.sum_eq_single_of_mem i hi] at h
  · intro j
    by_cases hj : j = i
    · subst j
      simpa only [if_pos (hS.1 hi), hS.2.1 i hi, zero_mul, add_zero] using sub_eq_zero.mp h
    · exact other j hj
  · intro j hj ne
    apply sub_eq_zero.mpr
    simpa only [if_pos (hS.1 hj), hS.2.1 j hj, zero_mul, add_zero] using other j ne

/-- Existence is equivalent to zero net injection in every unanchored
component. It is equivalent to test all closed unions of such components.
For sufficiency, pin one free node at a time until the system is injective.
Surjectivity then follows in finite dimension. -/
theorem pressure_exists_iff (free : Finset N) (hk : ∀ i, 0 ≤ k i)
    (source base pin : N → ℝ) :
    (∃ p, Solves G free k source base pin p) ↔
      ∀ S, Floating G free k S → ∑ i ∈ S, source i = 0 := by
  constructor
  · rintro ⟨p, hp⟩ S hS
    rw [← closed_outflow G p hS.2.2]
    refine Finset.sum_congr rfl fun i hi => ?_
    symm
    simpa only [if_pos (hS.1 hi), hS.2.1 i hi, zero_mul, add_zero] using hp i
  · induction free using Finset.strongInductionOn with
    | _ free ih =>
      intro compatible
      by_cases ha : Anchored G free k
      · have inj := (injective_iff_anchored G free hk).mpr ha
        obtain ⟨p, hp⟩ := LinearMap.surjective_of_injective inj (rhs free k source base pin)
        exact ⟨p, (linear_equations G).mpr hp⟩
      · unfold Anchored at ha
        push_neg at ha
        obtain ⟨S, hS, hne⟩ := ha
        obtain ⟨i, hi⟩ := Finset.nonempty_iff_ne_empty.mpr hne
        have sub := Finset.erase_subset i free
        obtain ⟨p, hp⟩ := ih (free.erase i) (Finset.erase_ssubset (hS.1 hi))
          (fun T hT => compatible T ⟨hT.1.trans sub, hT.2⟩)
        exact ⟨p, restore_gauge G hS hi (compatible S hS) hp⟩

/-- Positive definiteness on the unknown pressures after fixing the
ports. This does not require a numerical lower bound on the eigenvalues. -/
theorem anchored_form_pos (hk : ∀ i, 0 ≤ k i) (ha : Anchored G free k)
    (pins : ∀ i ∉ free, p i = 0) (hp : p ≠ 0) :
    0 < ∑ i, p i * system G free k p i := by
  by_contra! bad
  apply hp
  apply (injective_iff_anchored G free hk).mpr ha
  rw [map_zero]
  exact (kernel_iff G hk).mpr ⟨pins, zero_form G hk pins bad⟩

/-- A particular load has a unique pressure solution exactly when
every connected component has a pressure port or storage. -/
theorem unique_pressure_iff (free : Finset N) (hk : ∀ i, 0 ≤ k i)
    (source base pin : N → ℝ) :
    (∃! p, Solves G free k source base pin p) ↔ Anchored G free k := by
  rw [← injective_iff_anchored G free hk]
  constructor
  · rintro ⟨p, hp, unique⟩
    refine (injective_iff_map_eq_zero _).mpr fun x hx => ?_
    have eq := unique (p + x) ((linear_equations G).mpr (by
      rw [map_add, hx, add_zero, (linear_equations G).mp hp]))
    exact add_left_cancel (eq.trans (add_zero p).symm)
  · intro inj
    obtain ⟨p, hp⟩ := LinearMap.surjective_of_injective inj (rhs free k source base pin)
    refine ⟨p, (linear_equations G).mpr hp, fun x hx => ?_⟩
    exact inj (((linear_equations G).mp hx).trans hp.symm)

/-- Freedom in the pressure origin cannot affect a discharge, a wall
rate or the flow needed at a prescribed-pressure port. -/
theorem flow_independent {source base pin p' : N → ℝ} (hk : ∀ i, 0 ≤ k i)
    (hp : Solves G free k source base pin p) (hp' : Solves G free k source base pin p') :
    discharge G p = discharge G p' ∧
    (∀ i, k i * (p i - base i) = k i * (p' i - base i)) ∧
    outflow G p = outflow G p' := by
  have null : system G free k (p - p') = 0 := by
    rw [map_sub, (linear_equations G).mp hp, (linear_equations G).mp hp', sub_self]
  obtain ⟨_, walls, edges⟩ := (kernel_iff G hk).mp null
  have same : discharge G p = discharge G p' := by
    funext e
    have he := edges e
    simp only [Pi.sub_apply] at he
    unfold discharge
    rw [show p (G.tail e) - p (G.head e) = p' (G.tail e) - p' (G.head e) by
      linarith only [he]]
  refine ⟨same, fun i => ?_, ?_⟩
  · rcases walls i with h | h
    · simp [h]
    · rw [sub_eq_zero.mp (show p i - p' i = 0 from h)]
  · funext i
    simp only [outflow, same]

omit [Fintype N] in
/-- The unknown port flow is reconstructed from incident edges. This
supplies the balance used in the volume and work theorems. -/
theorem node_balance {source base pin : N → ℝ}
    (sol : Solves G free k source base pin p) :
    TubeNetwork.Balance G.tail G.head
      (fun i => if i ∈ free then source i else outflow G p i)
      (fun i => if i ∈ free then k i * (p i - base i) else 0)
      (discharge G p) := by
  intro i
  change _ = outflow G p i
  by_cases hi : i ∈ free
  · have h := sol i
    simp only [if_pos hi] at h ⊢
    exact sub_eq_iff_eq_add.mpr h.symm
  · simp only [if_neg hi, sub_zero]

/-- In the midpoint wall rule positive compliance and time suffice
even without drag. The base contains the fixed active and exterior
pressures and the elastic load at the mean rest volume. -/
theorem wall_reduction {h c η : ℝ} (hh : 0 < h) (hc : 0 < c) (hd : 0 ≤ η)
    (base pressure u : ℝ) :
    let k := 1 / (η + h / (2*c))
    0 < k ∧ (pressure = base + (η + h / (2*c))*u ↔ u = k * (pressure - base)) := by
  have hz : 0 < η + h / (2*c) := by positivity
  dsimp only
  refine ⟨by positivity, ?_⟩
  rw [one_div, ← div_eq_inv_mul, eq_div_iff hz.ne']
  constructor <;> intro h' <;> linarith only [h']

end
end CellsProofs.Tissue.TubePressure
