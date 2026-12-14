import CellsProofs.Tissue.CompartmentWash
import CellsProofs.Chemistry.SiteOccupancy

/-! # Equal-volume replacement with outward binding and internalisation

Amounts are in fmol. The sink and inlet record cumulative removed and
supplied amounts. The intracellular pool includes the initial free cargo.
An event samples only the well. The surface and cell stay in place. -/

namespace CellsProofs.Tissue.WashUptake

open CompartmentWash (afterWash inventory)
open CellsProofs.Chemistry.SiteOccupancy (Guard ssprk_bounds)

noncomputable section

structure Pools where
  well : ℝ
  bound : ℝ
  cell : ℝ
  sink : ℝ
  inlet : ℝ

def total (s : Pools) := s.well + s.bound + s.cell + s.sink - s.inlet

/-- b is the amount the incoming solution would contain in a full well. -/
def replace (s : Pools) (f b : ℝ) : Pools :=
  { s with well := afterWash f s.well b, sink := s.sink + f*s.well, inlet := s.inlet + f*b }

/-- x is net binding (binding less release), u is inward cargo transfer
from the occupied sites. Net release is allowed. -/
def sites (s : Pools) (x u : ℝ) : Pools :=
  { s with well := s.well - x, bound := s.bound + x - u, cell := s.cell + u }

theorem replace_total (s : Pools) (f b : ℝ) : total (replace s f b) = total s := by
  simp only [total, replace]
  linarith [inventory f s.well b s.bound]

theorem sites_total (s : Pools) (x u : ℝ) : total (sites s x u) = total s := by
  simp only [total, sites]
  ring

/-- One event followed by a site interval. A zero fraction also represents
an interval with no event. -/
structure Interval where
  fraction : ℝ
  buffer : ℝ
  binding : ℝ
  uptake : ℝ

def advance (s : Pools) (i : Interval) : Pools :=
  sites (replace s i.fraction i.buffer) i.binding i.uptake

theorem history_total (schedule : List Interval) (s : Pools) :
    total (schedule.foldl advance s) = total s := by
  induction schedule generalizing s with
  | nil => rfl
  | cons head tail ih =>
    rw [List.foldl_cons, ih, advance, sites_total, replace_total]

theorem whole_replacement (s : Pools) (b : ℝ) :
    let t := replace s 1 b
    t.well = b ∧ t.bound = s.bound ∧ t.cell = s.cell := by
  simp [replace, CompartmentWash.whole]

/-- Moving the same binding increment before sampling changes the free
stock by f*x. This diagnostic holds x fixed to isolate event ordering. -/
theorem order_difference (s : Pools) (f b x u : ℝ) :
    (replace (sites s x u) f b).well - (sites (replace s f b) x u).well = f*x := by
  simp only [replace, sites, afterWash]
  ring

/-- A full second replacement erases free ligand history but still leaves
the protected pools intact. For a partial replacement retain (1-g) of the
earlier net binding correction. -/
theorem two_washes (s : Pools) (f b g c x u y w : ℝ) :
    (sites (replace (sites (replace s f b) x u) g c) y w).well =
      afterWash g (afterWash f s.well b) c - (1-g)*x - y := by
  simp only [replace, sites, afterWash]
  ring

/-- Removing more free ligand cannot erase material already on sites or
in the cell. Counting the uptake counter as an extra pool would double count it. -/
theorem protected_gain (s : Pools) (f b x u : ℝ) :
    let t := sites (replace s f b) x u
    t.bound + t.cell - (s.bound + s.cell) = x := by
  simp only [sites, replace]
  ring

/-- The event and the first guarded site half-step keep the free pool positive.
The three increments are net gains of free ligand. -/
theorem positive_after_step {f n b d₁ d₂ d₃ : ℝ}
    (hf : 0 < f) (hfull : f ≤ 1) (hn : 0 < n) (hb : 0 < b)
    (h₁ : Guard (afterWash f n b) d₁)
    (h₂ : Guard (afterWash f n b + d₁) d₂)
    (h₃ : Guard (afterWash f n b + (d₁ + d₂)/4) d₃) :
    0 < afterWash f n b + (d₁ + d₂ + 4*d₃)/6 := by
  have hm := CompartmentWash.positive hf hfull hn hb
  exact lt_of_lt_of_le (by positivity) (ssprk_bounds hm.le h₁ h₂ h₃).2.2

end
end CellsProofs.Tissue.WashUptake
