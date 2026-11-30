# The readouts: names, units, definitions, scales and classes

Both sides use these names. The references publish the true values; the exporter writes the engine's (TABLE.md). Each
world of arms 3 to 5 has one rotor entity and at most one population, so the names carry no suffix.

## 1. The series of arms 3, 4 and 5

| Name | Unit | Definition | Worlds |
| --- | --- | --- | --- |
| `theta` | rad | The rotor's unwrapped angle, each rotor's (LAWS.md §1), from 0 at t = 0 | all |
| `omega` | rad/s | The rotor's speed at the row's state, with the torque and lock in force there: the root of LAWS.md §3 at that state (turned), or τ_x/γ (free), or 0 (locked) | all |
| `drag_heat` | pJ | The entity's cumulative drag heat, N_r ∫ γ ω² dt | all |
| `external_work` | pJ | The entity's cumulative work by the torque's agent, N_r ∫ τ_x ω dt, signed | all |
| `population_work` | pJ | The population's cumulative work on its rotor, ∫ RT J w dt | turned |
| `kinetic_heat` | pJ | The turning population's cumulative heat, −∫ RT J X dt, at the loaded X | turned |
| `forward`, `reverse` | fmol | The turning mode's cumulative one-way records, ∫ J⁺ dt and ∫ J⁻ dt | turned |
| `n_P`, `n_N` | fmol | The moving ion's amounts on sides P and N | arm 4 |
| `V_PN` | mV | φ_P − φ_N across the population's membrane | arm 4 |

- **Recorded, never judged:** anything else a run carries, among them the engine's own ledger residuals in its series
  and the population's torque, and everything under `definition`. **`checks`** (the engine's own ledgers at the end) is
  read by one rule only: a completed honest run whose `checks` hold a ledger with |residual| above its tolerance fails
  (CRITERIA.md §3.7). Every row of a completed run has passed its checks, so the rule can catch only an exporter's
  fault.
- **A free rotor** carries `theta`, `omega`, `drag_heat` and `external_work`. Its other series, if present, are recorded.
- **`omega` is judged at every output,** t = 0 and a schedule's times among them. At a schedule's time the new value is
  in force (LAWS.md §0), so the speed there is the root at the row's state with the new torque or lock: a schedule's
  time is the start of its segment. TABLE.md §3 says how the exporter forms it.

## 2. The register's lane arrays (arm 6)

Each is a list with one entry per lane, in lane order ℓ = 0 … M − 1.

| Name | Unit | Definition |
| --- | --- | --- |
| `start`, `final` | state, 0 to 2 | The lane's state at t = 0 and at the horizon |
| `forward`, `reverse` | events | The lane's forward and reverse steps |
| `supplied_drive_hi`, `supplied_drive_lo`, `supplied_load_lo`, `supplied_load_hi` | molecules | What each hold added to keep its species, negative where it removed |
| `reservoir_work` | k_BT | The held pairs' work on the lane: the drive pair's less the load pair's |
| `heat` | k_BT | The lane's booked heat |

The net ν = `forward` − `reverse` and the angle (2π/3) ν are formed by the judge. The angle is reported, never judged.

## 3. The class of each compared entry, by arm

| Arm | R (rounding) | S (step-halving) | E (equal) | Other |
| --- | --- | --- | --- | --- |
| 3 | every series of §1, at every output, at every step that runs (the ladder's two, the other worlds' one) | – | zero at t = 0: `theta` and every accumulated series; `external_work` at every output of a world with no torque; `drag_heat` at every output of a world with zero drag | D |
| 4 | the run's own identities (CRITERIA.md §3.2): material, turns, the rotor's energy, at every output; the starts at t = 0 (`n_P`, `n_N`, `V_PN`, `omega`) | every series of §1 at every output after t = 0 (the world's `compare_s`) | zero at t = 0, as arm 3; `external_work` up to a world's first non-zero torque (all of `W4b`, and `W4a` to 2 s); `omega` from the lock's start to before its end; inside the lock, every row equal to the lock's first row; the restart equal to its twin | D |
| 5 | every series of the world, at every output, at both steps | – | zero at t = 0; in a free rotor's zero-torque segment, every row equal to the segment's first, and `omega` zero from the segment's start to before its end, or to the horizon, included, in the last segment (SPEC.md §0) | D |
| 6 | each lane's `reservoir_work` and `heat` against (A − w) ν | – | each lane's `start`, `final` and four holds | Z: the counts' means and spreads, and the ratio; D |

The classes:
- **E, equal.** Two forms: *equal to zero, of either sign* (a structural zero, whose sign depends on an order of
  operations that this folder does not fix); and *equal bit for bit, the sign of zero included* (a twin, a restart, a
  row held by a lock or a zero torque, a lane's integers).
- **R, rounded:** within a derived rounding bound and the reference's accuracy (CRITERIA.md §1, LAWS.md §9).
- **S, stepped:** step-halving with an order window, never held to rounding.
- **Z, spread:** an ensemble statistic's z against the reference's mean and moments.
- **D, completes;** **M,** a stop's message, on the plants whose named path is a stop.
- There is no class of published entries that is not judged: every entry a reference publishes is E, R, S or, in arm 6's
  `register` block, Z.

## 4. Scales

| Quantity | Scale |
| --- | --- |
| An accumulated series | s_y(t), the total variation of the reference's y from 0 to t (LAWS.md §9.3) |
| `omega` | |ω*| at the row |
| `n_P`, `n_N` | each its own largest |n| of the reference from 0 to t (a stored amount rounds relative to itself) |
| A start of arm 4 at t = 0 (`n_P`, `n_N`, `V_PN`, `omega`) | its own |value| |
| `V_PN` | the total variation of the reference's V_PN from 0 to t |
| A lane's books | (n⁺ + n⁻ + 1)(|A| + |w|) |
| A planted residual R_p | s_R(t), LAWS.md §11 |

The rounding term is K (S + 1) u s, with K from LAWS.md §9.3, S = t/h from the registered grid (never from a table)
and u = 2⁻⁵³. The reference's own error is its `accuracy`.
