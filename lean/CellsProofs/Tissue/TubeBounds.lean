import CellsProofs.Tissue.TubeCertificate

/-! # Pressure limits and wall volume for FR-67

Pressures use Pa, rates pL/s, volumes pL and time s. For exact pressures,
a zero-injection component stays within the range of its pressure ports
and wall loads. On a floating component choose a gauge first.

For an approximate solve, propagate the original-load rate enclosure to
volume. The rate, the step length and the final storage error all matter.
-/

namespace CellsProofs.Tissue.TubeBounds

open TubePressure TubeCertificate
open ReservoirFaceBalance (face_power)
noncomputable section

section Pressure
variable {N E : Type*} [DecidableEq N] [Fintype E] [Fintype N]
variable (G : Network N E) {free S : Finset N} {k p : N → ℝ}

/-- Sum outflow over the nodes above the cap. Each crossing edge
would carry strictly positive flow out of that set. If the sum is
nonpositive, the set is closed and can contain no positive wall weight.
Anchoring then forces it to be empty. -/
theorem ceiling {m : ℝ} (ha : Anchored G free k) (hk : ∀ i, 0 ≤ k i)
    (closed : ∀ e, G.tail e ∈ S ↔ G.head e ∈ S)
    (pins : ∀ i ∈ S, i ∉ free → p i ≤ m)
    (row : ∀ i ∈ S, i ∈ free → outflow G p i + k i * (p i - m) ≤ 0) :
    ∀ i ∈ S, p i ≤ m := by
  classical
  let T := S.filter (fun i => m < p i)
  have mem (i : N) : i ∈ T ↔ i ∈ S ∧ m < p i := Finset.mem_filter
  have sub : T ⊆ free := by
    intro i hi
    obtain ⟨hs,hp⟩ := (mem i).mp hi
    by_contra h
    exact not_le_of_gt hp (pins i hs h)
  have neg (i : N) (hi : i ∈ T) : outflow G p i ≤ 0 := by
    obtain ⟨hs,hp⟩ := (mem i).mp hi
    exact (le_add_of_nonneg_right (mul_nonneg (hk i) (sub_nonneg.mpr hp.le))).trans
      (row i hs (sub hi))
  let w (i : N) : ℝ := if i ∈ T then 1 else 0
  let f (e : E) := discharge G p e * (w (G.tail e) - w (G.head e))
  have eqn : ∑ i ∈ T, outflow G p i = ∑ e, f e := by
    have h := face_power w (outflow G p) G.tail G.head (discharge G p) (fun _ => rfl)
    simpa only [w, f, ite_mul, one_mul, zero_mul, Finset.sum_ite_mem, Finset.univ_inter] using h
  have cut (e : E) : 0 ≤ f e ∧ (f e = 0 → (G.tail e ∈ T ↔ G.head e ∈ T)) := by
    by_cases ht : G.tail e ∈ T <;> by_cases hh : G.head e ∈ T
    · simp [f,w,ht,hh]
    · obtain ⟨hs,hp⟩ := (mem _).mp ht
      have hq : p (G.head e) ≤ m :=
        le_of_not_gt fun h => hh ((mem _).mpr ⟨(closed e).mp hs,h⟩)
      have pos : 0 < f e := by
        simpa [f,w,ht,hh,discharge] using
          mul_pos (G.positive e) (sub_pos.mpr (hq.trans_lt hp))
      exact ⟨pos.le, fun h => (pos.ne' h).elim⟩
    · obtain ⟨hs,hp⟩ := (mem _).mp hh
      have hq : p (G.tail e) ≤ m :=
        le_of_not_gt fun h => ht ((mem _).mpr ⟨(closed e).mpr hs,h⟩)
      have pos : 0 < f e := by
        simpa [f,w,ht,hh,discharge] using
          mul_neg_of_pos_of_neg (G.positive e) (sub_neg.mpr (hq.trans_lt hp))
      exact ⟨pos.le, fun h => (pos.ne' h).elim⟩
    · simp [f,w,ht,hh]
  have nn : ∀ e ∈ Finset.univ, 0 ≤ f e := fun e _ => (cut e).1
  have zero : ∑ i ∈ T, outflow G p i = 0 :=
    le_antisymm (Finset.sum_nonpos neg) (eqn.symm ▸ Finset.sum_nonneg nn)
  have zv := (Finset.sum_eq_zero_iff_of_nonpos neg).mp zero
  have ze := (Finset.sum_eq_zero_iff_of_nonneg nn).mp (eqn.symm.trans zero)
  have empty : T = ∅ := by
    apply ha
    refine ⟨sub, fun i hi => ?_, fun e => (cut e).2 (ze e (Finset.mem_univ e))⟩
    obtain ⟨hs,hp⟩ := (mem i).mp hi
    have h := row i hs (sub hi)
    rw [zv i hi, zero_add] at h
    exact le_antisymm (nonpos_of_mul_nonpos_left h (sub_pos.mpr hp)) (hk i)
  intro i hi
  apply le_of_not_gt
  intro h
  have hiT := (mem i).mpr ⟨hi,h⟩
  simp [empty] at hiT

/-- A bound on a closed set uses only its own pressure conditions.
Elsewhere in the network the prescribed injections may be nonzero. -/
theorem passive_range {source base pin : N → ℝ} {lo hi : ℝ}
    (ha : Anchored G free k) (hk : ∀ i, 0 ≤ k i)
    (closed : ∀ e, G.tail e ∈ S ↔ G.head e ∈ S)
    (sol : Solves G free k source base pin p)
    (passive : ∀ i ∈ S, i ∈ free → source i = 0)
    (pins : ∀ i ∈ S, i ∉ free → lo ≤ pin i ∧ pin i ≤ hi)
    (wall : ∀ i ∈ S, i ∈ free → 0 < k i → lo ≤ base i ∧ base i ≤ hi) :
    ∀ i ∈ S, lo ≤ p i ∧ p i ≤ hi := by
  have free_row (i) (hs : i ∈ S) (hf : i ∈ free) :
      outflow G p i + k i * (p i - base i) = 0 := by
    simpa only [if_pos hf, passive i hs hf] using sol i
  have fixed (i) (hs : i ∈ S) (hf : i ∉ free) : lo ≤ p i ∧ p i ≤ hi := by
    have he := sol i
    rw [if_neg hf] at he
    rw [he]
    exact pins i hs hf
  have upper : ∀ i ∈ S, p i ≤ hi := by
    refine ceiling G ha hk closed (fun i hs hf => (fixed i hs hf).2) ?_
    intro i hs hf
    have h := free_row i hs hf
    rcases (hk i).eq_or_lt with hz | hp
    · rw [← hz] at h ⊢
      simpa using h.le
    · exact (add_le_add_left (mul_le_mul_of_nonneg_left
        (sub_le_sub_left (wall i hs hf hp).2 _) hp.le) _).trans_eq h
  have lower : ∀ i ∈ S, (-p) i ≤ -lo := by
    refine ceiling G ha hk closed (fun i hs hf => neg_le_neg (fixed i hs hf).1) ?_
    intro i hs hf
    have h := free_row i hs hf
    have hn := congrFun (map_neg (system G free (fun _ => 0)) p) i
    simp only [system_apply, if_pos hf, zero_mul, add_zero, Pi.neg_apply] at hn
    rw [hn, Pi.neg_apply]
    rcases (hk i).eq_or_lt with hz | hp
    · rw [← hz] at h ⊢
      linarith only [h]
    · linarith only [h, mul_le_mul_of_nonneg_left (wall i hs hf hp).1 hp.le]
  exact fun i hs => ⟨neg_le_neg_iff.mp (lower i hs), upper i hs⟩

end Pressure

/-- Test a whole rate interval against the reported rate u. The lower
endpoint certifies positive volume. The worse endpoint error bounds the
volume difference before rounding the final storage. -/
theorem end_bound {lo hi trueRate u v h tol : ℝ} (hh : 0 < h)
    (within : lo ≤ trueRate ∧ trueRate ≤ hi)
    (wet : 0 < v + h*lo)
    (cert : h * max |lo - u| |hi - u| ≤ tol * max v (v + h*u)) :
    0 < v + h*trueRate ∧
    |(v + h*trueRate) - (v + h*u)| ≤ tol * max v (v + h*u) := by
  refine ⟨wet.trans_le (add_le_add_left (mul_le_mul_of_nonneg_left within.1 hh.le) _), ?_⟩
  rw [add_sub_add_left_eq_sub, ← mul_sub, abs_mul, abs_of_pos hh]
  apply le_trans _ cert
  apply mul_le_mul_of_nonneg_left _ hh.le
  exact abs_sub_le_iff.mpr
    ⟨(sub_le_sub_right within.2 _).trans
      ((le_abs_self _).trans (le_max_right _ _)),
     (sub_le_sub_left within.1 _).trans
      ((le_abs_self _).trans (by rw [abs_sub_comm]; exact le_max_left _ _))⟩

/-- Apply the existing graph residual theorem first. A separate final-storage
allowance is necessary to say anything about the rounded volume field. -/
theorem stored_bound {N E : Type*} [DecidableEq N] [Fintype E] [Fintype N]
    (G : Network N E) {free S : Finset N} {j : N} (hj : j ∈ S)
    (closed : ∀ e, G.tail e ∈ S ↔ G.head e ∈ S)
    {source base pin k p a : N → ℝ} (hk : ∀ i, 0 ≤ k i)
    (sol : Solves G free k source base pin p) (pins : ∀ i ∉ free, a i = pin i)
    {v h u stored δ tol : ℝ} (hh : 0 < h) (rounding : |(v + h*u) - stored| ≤ δ) :
    let r := residual G free k source base a
    let t := k j * (a j - base j)
    let lo := t - ∑ i ∈ S, max (-r i) 0
    let hi := t + ∑ i ∈ S, max (r i) 0
    0 < v + h*lo →
    h * max |lo - u| |hi - u| ≤ tol * max v (v + h*u) →
    0 < v + h * (k j * (p j - base j)) ∧
      |(v + h * (k j * (p j - base j))) - stored| ≤ tol * max v (v + h*u) + δ := by
  intro r t lo hi wet cert
  obtain ⟨pos, bound⟩ := end_bound hh (enclosure G closed hk sol pins hj) wet cert
  exact ⟨pos, (abs_sub_le _ (v + h*u) _).trans (add_le_add bound rounding)⟩

/-- One wall under a constant pressure port. The reported zero rate
would pass the absolute rate test while missing the endpoint by over
0.003 pL.
The decimal conductance 0.1 enters at its represented binary64 value. -/
theorem long_step_volume {p u : ℝ}
    (flow : u = (3602879701896397 / 36028797018963968 : ℝ) * (1024 - p))
    (wall : p = 1024 + 1 / 2^44 + (1 - 1) / 10^11 + (0 + 10^12 / (2 * 10^11)) * u) :
    0.99621043 < 1 + 10^12 * u ∧ 1 + 10^12 * u < 0.99621044 ∧
    |u| < 1 / 10^10 ∧ 1 / 10^10 < |(1 + 10^12 * u) - 1| := by
  have h := TubeNetwork.wall_relaxation (v := 1) (rest := 1) (c := 10^11)
    (η := 0) (h := 10^12) (load := 1024 + 1 / 2^44)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) flow wall
  norm_num at h
  refine ⟨by linarith only [h], by linarith only [h], abs_lt.mpr ⟨?_, ?_⟩, ?_⟩
  · linarith only [h]
  · linarith only [h]
  · exact lt_of_lt_of_le (by linarith only [h]) (neg_le_abs _)

/-- At the rounded trial pressure of 1024 Pa the edge flow vanishes.
The wall rate t uses the exact load, so the free residual is -t.
The positive endpoint test and the rate tolerance both pass. The
volume test rejects the zero-rate step. Use the binary64 value of
the input tolerance 1e-10. -/
theorem long_step_decision :
    let h : ℝ := 10^12
    let tol : ℝ := 7737125245533627 / 77371252455336267181195264
    let t : ℝ := (1024 - (1024 + 1/2^44)) / (h/(2*10^11))
    let lo := t - max t 0
    let hi := t + max (-t) 0
    let err := max |lo - 0| |hi - 0|
    0 < 1 + h*lo ∧ err ≤ tol ∧ tol < h * err := by
  norm_num [max_def, abs_eq_max_neg]

end
end CellsProofs.Tissue.TubeBounds
