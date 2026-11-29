# rotary-load-v1: the builder's tooling

The worlds, the driver and the exporter of the registered comparison `rotary-load-v1` (docs/ROTARY_LOAD_PROTOCOL.md),
written from its spec folder's TABLE.md alone, with the format sample, the step smoke, the plants' patches, the engine
constants' note and the engine probes. Nothing here holds physics the engine lacks.

| File | What it does |
| --- | --- |
| `worlds.py` | A world's block of `inputs.json` as the engine's definition at a step, the echo read back from the definition the engine ran (TABLE §4), and the first-run rule's recognition by value |
| `jobs.py` | One job per run of an inputs file |
| `driver.py` | One run in its own process, written as one record (TABLE §3): the rows, series, lanes, checks, restart, plant and refusal |
| `exporter.py` | The records as the tables (`table_arm<k>.json`, `records/`, `SHA256SUMS`) |
| `sample.py`, `format_sample/` | The format sample (TABLE §7) |
| `smoke.py` | Invented worlds at every registered step, X2 on (the protocol's §8) |
| `constants.py` | The engine constants' note, formed from the code and checked against it (CRITERIA §11) |
| `plants/` | The engine plants' patches, P1 to P9, each applied in the run's own process (`plants/__init__.py` lists what each replaces) |
| `d327_probe.py`, `d148_round.py` | The build's probes (the design note's §15) |

## How each engine quantity maps to each name (TABLE §3)

**Series, arms 3 to 5** (READOUTS.md §1), at each row, from the engine's own fields of the row's saved state, or its
readout there; no conversion but V_PN's:

| Name | Engine quantity | Conversion |
| --- | --- | --- |
| `theta` | `rotor_angle_rad`, the rotor entity's | none (rad) |
| `omega` | the readout `rotor_speed_rad_s` at the row (observe_history: the root at the row's state, the torque and lock in force at its time) | none (rad/s) |
| `drag_heat` | `rotor_dissipated_energy_pJ` | none (pJ) |
| `external_work` | `rotor_external_work_pJ` | none (pJ) |
| `population_work` | `rotor_population_energy_pJ` | none (pJ) |
| `kinetic_heat` | `cycle_dissipated_energy_pJ`, the turning population's | none (pJ) |
| `forward`, `reverse` | `cycle_forward_fmol`, `cycle_backward_fmol`, the turning mode's | none (fmol) |
| `n_P`, `n_N` | the ion's physical amount in the cell (P) and in the outside node (N) | none (fmol) |
| `V_PN` | `membrane_voltage_V` of the patch (φ_a − φ_b, the cell being end a and P) | × 1000 (mV) |

**Lanes, arm 6** (READOUTS.md §2), from each lane's final state of `cells.model.assembly_lineages@2`: `start` (the lane
mod 3), `final` (the state whose species holds the molecule), `forward` and `reverse` (the three steps' forward and
reverse firings, summed), `supplied_drive_hi`, `supplied_drive_lo`, `supplied_load_lo`, `supplied_load_hi` (each held
species' supply, molecules), `reservoir_work` (the engine's `work`, k_BT) and `heat` (its `heat`, k_BT).

**The other keys:**
- `ids`: `model` and `solver` as the engine ran them (`solver` is "" in arm 6: the exact-event family declares no solver
  ID, exact events being its default representation); `kinds` the declared kinds; `laws` the cycle laws of the declared
  populations (arms 3 to 5) and the reaction laws of the register's steps (arm 6); `operators` the composite's
  operators (none). All sorted.
- `execution`: X2's block read back as `{"id", "cap", "other"}`, `other` every key beside its two, so exactly `{}`;
  `material_tolerance_fmol` the one material tolerance every species is declared with (null in arm 6).
- `inputs`: worlds.echo, TABLE §4's projections included; a run refused before it parses echoes its world's block as
  registered with `step_s`, whatever it submitted, and the exporter refuses an arm 3 to 5 entry with no row that
  departs from it.
- `definition`: the engine's `spec.to_dict()` (arm 6: lane 0's, and how the lanes differ); the declaration submitted
  where the parse refused it, with the job's `submitted` edits (the format sample's refusals) made to it alone.
- `checks`: cells.execution.ledger_pairs.end_pairs at the last row (X2's pair for the energy ledger under X2); `{}` in
  arm 6, whose books (each lane's closure) are recorded under the record's `extra`.
- `restart`: `{"time_s", "step_index", "through"}`, `through` naming the registered path: the checkpoint and X2's record
  written by cells.records.io.write_snapshot at the restart's time and loaded by load_snapshot in a second process. The
  restart run's `t` starts at its restart time, whose row it holds (reading 2, P16).
- `host_patch`: `{"id", "change", "sha256"}`, the patch file's sha256.
- `source`: the snapshot's SNAPSHOT.json (or the checkout's Git state) and the runtime's versions.

## The refusal kinds (TABLE §5)

| Kind | What the driver maps to it |
| --- | --- |
| `definition` | A refusal at parse or binding (ConfigError) that names no value outside a declared domain |
| `domain` | At parse or binding, a refusal by a domain's name (driver.DOMAIN_REFUSALS: a population's parameter outside its range, a number below its bound, a lock that is not the integer 0 or 1, a free rotor without drag); at admission, the step's explicit-rate bounds; at run time, a stage the engine's validity refuses where its conditions, run on the refused step's start state, name it: the rotor axis's `turning_refusals` ("the argument bound", "the root's check") and the populations' stage domain. Every name found follows ` \|\| names: ` in the message, in the order run |
| `check` | The engine's own ledger check, its dissipation check or X2 stopped the run at a completed row; `time_s` is that row's time |
| `harness` | Anything the engine did not raise (the driver, memory, a crash, the driver's time limit), and a run-time refusal that no condition names |

## The first-run rule (the protocol's §8)

A registered world is recognised by value: its block equals one of the registered `inputs.json`'s (the spec folder's,
or `ROTARY_LOAD_INPUTS`'s path), whatever the run's name. The driver steps it only for a job marked `registered`
(`jobs.py --registered`) whose strings note (`ROTARY_LOAD_STRINGS`) names as its `revision` the code that runs, the
registration tag's frozen snapshot. Every other job of a registered world is refused before any step, and the rule
fails closed where no registered inputs are found. The smoke, the sample and the rehearsal run invented worlds only.
