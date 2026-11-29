# The engine's output format for a scheduled change of a state's energy (`cells.model.assembly_lineages@2`; FR-60)

FR-60 (D365, D430; `docs/STATE_ENERGY_WORK_DESIGN.md`). This page adds to `FORMAT.md` and `FORMAT_OL2.md` what a run
writes when its experiment declares a potential change (`cells.operator.potential_change@1`). A run that declares none
writes exactly what those pages describe: no key, row, column or record below appears in it.

## The declaration

One schedule of the kind, in `experiment.schedules`:

```json
{"index": 0, "kind": "potential_change", "times_s": [10.0, 20.0],
 "external_kT": [{"B@pool": 1.0986122886681098}, {}]}
```

- **`external_kT`** holds one set per time. Each set is `{place: u}`, an external potential u in k_BT per molecule
  at the world's temperature, at finite places. It is the same number as μ/RT per mole, and `kT_J` gives joules.
- **Each set is absolute.** It is the whole set in force from its time on. A place it does not list is at 0, as
  every place is at the start, so `{}` restores the start's arrays bit for bit.
- **u is added to the place's standard potential** where the family forms it (`model.place_arrays`). Every copy is
  made by that one builder: `log_ratio`, `entry_mu0` and `tables.mu0`. A segment's arrays are therefore, leaf by
  leaf, those of a world declared at that level.
- **The change acts at its declared time**, on the state held then: after every event at or before it, before any
  later one.
  - The draw that crosses the time is discarded and counted, as at every stop, and nothing else is drawn.
  - Every count, key, slot and reservoir supply is kept.
  - The segment's rates are rebuilt from its arrays.
- **The work** at a change is W = Σ_p n_p (u′_p − u_p) over the two sets' places, at the held counts. It is formed
  per place from an integer count and a declared difference and summed by `math.fsum`, with +0.0 at an empty place.
  It is the schedule's work, paid by `source:potential_change/<index>`.
  - F holds u, F(n; u) = F(n; 0) + Σ_p n_p u_p, so F after less F before is W, its check.
  - No heat is booked at the change. Each later event books its heat from the new rates.

## Version 1's refusals, each by name

- **At the parse:**
  - a held or unknown place;
  - a value that is not a finite number;
  - a number of sets other than the number of times;
  - a step whose Σ ν u leaves ±80 k_BT at any set (the event domain, §2.1);
  - times not positive, not strictly increasing, or beyond the horizon;
  - a second schedule of the kind;
  - a time another stop shares (the table of kinds' `alone`).
- **Beside it:** a bilayer geometry, a hazard, a tension hold, shear or size division, or a serial transfer. Lysis,
  division and the pore clock read F.
- **In `cells.assembly_representation.rate_equations@1`.**
- **Admitted:** a world without a geometry, a prescribed shell, a single lineage or a population, a wash at another
  time, `trace`, `uniforms`, `diagnostic`, a change at the horizon, and a change of size zero (+0.0, a paired
  control).
- **Restart:** a population's restart derives the set in force from the definition and the applied stops; it is never
  stored. A single lineage's restart stays refused (rung S).

## The records

- **records.npz:**
  - `external_potential_kT` [row, place] is the set in force at each row, 0 where unlisted. An observation at a
    change's time sees the state after it.
  - `schedule_work_kT` [row, schedule] is cumulative. A population writes it for every declared schedule, as before.
    A single lineage writes it with the one column of its change schedule.
- **`row_kind`**: a row of kind `potential_change` after each change. Its code is 4 in a single lineage's legend (as
  shear's and division's are in theirs) and 10 in a population's. The legend entry is written only where declared.
- **run.json's `potential_changes`**:
  - `schedule` and `payer`;
  - `check`: the pair rule (`balance.world_report`) at every declared non-empty set, keyed by the set;
  - `changes`: one record per change, each with `change` (its number), `kind`, `time_s`, `schedule`, `event` (the
    events before it), `before_kT` and `after_kT` (the two sets), `counts` at the sets' places, `work_by_place_kT`,
    `work_kT`, `free_energy_before_kT`, `free_energy_after_kT` and `payer`. A population's records add `id`
    (`event:potential_change/<n>`), `pool_work_kT` and `work_by_slot_kT`.
- **run.json's `ssa.draw`** in a single lineage is the scheduled draw's text: the draw that crossed a stop is
  discarded and counted.
- **cells.relations@2** (a population): an event `event:potential_change/<n>` of kind `potential_change`, by the
  operator, paid by its schedule's source `source:potential_change/<index>`, an energy source.
- **The schedule check** (`validation/assembly_lineages_v2/potential_changes.py`) reads a saved bundle's definition
  and `potential_changes`, and finds by name any change missing, extra, out of order, relabelled, at another time or
  of another set.
