# The worlds, and what the references compute

Read `README.md`'s rules first. `inputs.json` governs the numbers: if this file and it differ, stop and ask.

## 0. Units, names and times

- **Units** are LAWS.md §0's. Every declared real is a decimal literal, and both sides use its nearest double: read each
  as the exact value of that double.
- **Names.** Sides `P` and `N`; in arms 3 to 5 one rotor entity and at most one population per world.
- **Every schedule time, restart time and output time is a multiple of the coarsest step of its world's runs,** the
  retry's included. A row at a schedule's time is the state at that time, and the new value is in force from it.
- **Segments.** A schedule's segment k runs from its time t_k up to the next time t_(k+1), which starts the next segment
  and is not its own; **the last segment runs to the horizon, `end_s`, and includes it.** Every rule of this folder that
  reads a segment's times reads them so.

## 1. The worlds

Each world is a single embedding of LAWS.md's equations. **Anything else in the engine's world is inert:** other
species are impermeant and keep constant amounts (in arm 4, set so that each pool's inventory agrees with its declared
charge anchor), no other route moves the ion, and nothing else turns the rotor. The engine side confirms that, and the
references never see it.

**Arm 3, the loop at a held drive.** Nineteen worlds share a held neutral ion, c_P = 50 mM and c_N = 0.25 mM
(A = ln 200), three steps per turn, and κ = 10⁻⁸ fmol/s for one rotor, so that κ c_P n_f is about 3 × 10² per s.
`held` means that both levels are constant in time, so x is constant. The population declares both of the law's ion
rows held: rows that every stage reads and none writes, so that their amounts are exactly constant (a held row must be
neutral, as these are). The free energy drawn is then booked as the held rows' work.

| Worlds | Drag | Torque | λ | Rotors | Why |
| --- | --- | --- | --- | --- | --- |
| `L1-0`, `L1-h`, `L1-1` | 2⁻¹⁶ pN·nm·s/rad | none | 0, ½, 1 | 1 | r b⁺ near 0.005: the drag takes a small share of the drive |
| `L2-0`, `L2-h`, `L2-1` | 2⁻⁸ | none | 0, ½, 1 | 1 | r b⁺ near 1.3: a large share |
| `L3-0`, `L3-h`, `L3-1` | 2⁻⁴ | none | 0, ½, 1 | 1 | r b⁺ near 20: most of the drive |
| `T-0`, `T-h`, `T-1` | 2⁻⁷ | −5 pN·nm | 0, ½, 1 | 1000, κ = 10⁻⁵ | an opposing torque in the loop, about half the stall torque; a count other than one, at the same per-rotor rates |
| `Z-0`, `Z-h`, `Z-1` | 0 | −5 | 0, ½, 1 | 1 | the declared-torque limit: a closed form at every λ |
| `S` | 2⁻⁷ | the stall torque | ½ | 1 | no turning, and J⁺ = J⁻ ≠ 0: a stall is not a lock |
| `P` | 2⁻⁷ | −15 | ½ | 1 | past stall: the load drives the ions back, and the rotor turns backward |
| `R` | 2⁻⁷ | none | ½ | 1 | the levels swapped (c_P = 0.25, c_N = 50): a reversed drive |
| `H` | 0.05 pN·nm per Hz | none | ½ | 1 | the per-Hz convention, in the loop |

- **The stall torque** is −10.413517506741934 pN·nm, the double nearest −ln(200) k_BT/Θ with T's double, so that
  |X*| is at rounding and j* is near zero.
- **Steps:** the nine ladder worlds (`L`) at 1/16 and 1/256 s; the other ten at 1/16 s alone. A held drive's rows do not
  depend on the step, so a second step there would add an X2 run and no check (the lead's ruling of 29 November); the
  ladder keeps two. Horizon 1 s; outputs every 1/16 s. Every rate is constant, so every step is exact to rounding.

**Arm 4, finite pools with the capacitor.** An ion of valence +1 between two finite pools across a membrane of 0.2 pF,
moved by 256 rotors of twelve steps per turn, κ = 8 × 10⁻⁶ fmol/s, with a drag of 2⁻³ pN·nm·s/rad.

| World | Pools | V₀ | λ, ζ | Torque | Lock | Why |
| --- | --- | --- | --- | --- | --- | --- |
| `W4a` | P: 0.1 pL at 20 mM; N: 0.001 pL at 0.2 mM | +40 mV | ½, ½ | 0, then −28 pN·nm from 2 s | from 4 s to 5 s | it relaxes forward, the torque then pushes it past stall so that the flow reverses, and the lock holds it. The restart is at the torque's breakpoint |
| `W4b` | P: 0.001 pL at 0.2 mM; N: 0.1 pL at 20 mM | −40 mV | 0, 1 | none | none | it relaxes the other way, with the other shares: both signs of the drive, and both ends of each share, where the voltage moves |

- **Both pools and the capacitor change** within the horizon: the small pool's level and the voltage are both part of
  the drive.
- **The layout:** one cell and one finite outside node, a pool each, across the membrane, with no held bath. The
  definition names the outside node as the gauge (`closure.gauge_reference`), without which the engine refuses a closed
  world at parse. The gauge fixes the potentials' reference alone and is not echoed (TABLE.md §4).
- **The start voltage is declared through the anchors.** Each node's charge anchor (`initial_charge_C`) is declared as
  ±C V₀, signed so that V_PN(0) = V₀. At t = 0 the engine's field solve reads the declared anchors alone (the builder's
  answer B15), so V(0) is that solve of ±C V₀, never a sum of the pools' cancelling charges. **After t = 0** each
  node's potential is the field solve of its declared anchor plus z F times its stored increments (B15), so the
  counter-ion's inventories enter no voltage, and an inventory's distance from its anchor moves no potential; LAWS.md
  §9.3's count of the voltage from the charge, in K₄, stands on this. The impermeant counter-ion's amounts are set so
  that each node's inventory charge equals its anchor, and are written at full precision, each as the decimal that
  round-trips its double, so that the two agree to rounding (the strict side, at no cost). The anchors and the amounts
  are recorded under `definition` and not echoed; the checker confirms them there.
- **Steps** 1/32, 1/64 and 1/128 s (the retry 1/256); horizon 8 s; outputs every 1/32 s; compared at every output
  after t = 0 (`compare_s`), so that no registered row of arm 4 goes unjudged.

**Arm 5, a two-level torque.** The torque switches between two levels at 18 times, the same in the three worlds,
starting from the first level at t = 0.

| World | Rotor | Drag | Levels | Why |
| --- | --- | --- | --- | --- |
| `T5f` | free | 40 pN·nm per Hz | 0 and 6 pN·nm | drag × ω² over residences shorter and longer than an output interval, so that a mean-speed shortcut misses; zero-torque residences |
| `T5r` | free | 4 pN·nm·s/rad | +3 and −3 | a reversing torque: the displacement reverses and the heat still grows |
| `T5c` | turned, at arm 3's held drive, λ = ½ | 2⁻⁷ | −2 and −7 | a chemical rotor whose root changes at every switch, both levels short of stall |

- **The switching times** are `inputs.json`'s. Their rule, for provenance: n counts 64ths of a second from 0; repeat
  n ← n + max(1, ⌈64 x⌉), with x the next draw of Python's `random.Random(20261129).expovariate(4.0)`, while n < 256;
  each n/64 s is a switch. They are exponential residences of mean 1/4 s, as a register's dwell times are at a constant
  rate, moved up to the grid.
- **Steps** 1/64 and 1/256 s; horizon 4 s; outputs every 1/16 s.

**Arm 6, the register.** Three worlds at A = 4 k_BT, σ = λ = ½, k₀ = 10 per s and M = 2048 lanes.

| World | w | A − w | Horizon | Why |
| --- | --- | --- | --- | --- |
| `G6a` | 2 k_BT | +2 | 27 s | forward |
| `G6b` | 4 | 0 | 10 s | stall: both one-way counts at zero mean current |
| `G6c` | 6 | −2 | 27 s | reversed |

- The smaller one-way count's mean is near 100 in each world, so a load error of 0.05 k_BT stands about 16 standard
  errors out in the ratio at `G6b` and about 21 at `G6a` and `G6c` (the ratio's standard error, LAWS.md §8, at the
  registered means). P21 reads the ratio, whose expected value differs by 2 or 4 between the worlds it maps.
- **Seeds** are the runs' (`inputs.json`'s `runs[].seed`), and the retry's are `inputs.json`'s `retry.arm6_seeds`.

## 2. The runs

`inputs.json` lists every registered run: its name, arm, world, step, role, variant, plant, `expects`, `energy_check`
and seed.
- **Roles:** `judged` runs are compared; the `support` run is the restart, by its registered path (a checkpoint
  loaded in a second process, TABLE.md §3); `plant` runs carry a declared change.
- **`expects`** is null throughout: no registered run is meant to be refused or to stop.
- **`energy_check`** is X2's cap on every honest run of arms 3 to 5, and null on plant runs and arm 6 (CRITERIA.md §12).
- **The material tolerance** of every world of arms 3 to 5, `execution.material_tolerance_fmol` = 10⁻¹¹ fmol, is one
  hundredth of one ion's amount (1/n_f fmol, about 1.66 × 10⁻⁹), rounded down to its decade: a single ion lost in a step
  stands a hundred times above it. Arm 6 registers none (its echo is null).
- **Retry runs** are registered by CRITERIA.md §7 when owed: `<world> h=0.00390625 retry` in arm 4, `<world> retry` in
  arm 6.
- A run's outputs are its world's `outputs_s` that its step divides, and t = 0.

## 3. What to compute

1. **Arms 3 and 5,** for every turned world and torque segment: the root j* (by both methods at γ = 0, λ = 0 and λ = 1),
   j_free, j⁺*, j⁻*, f′*, ω*, w*, X*, ē_j; for a free rotor, ω on each segment. Then every series at every output, its
   scale s_y(t) (LAWS.md §9.3), and for each series the coefficients of its rate-error bound (§6).
2. **Arm 4:** m(t) by two methods of different kinds (LAWS.md §6); every series at every output, with its scale
   (READOUTS.md §4); the maxima over the trajectory outside the lock of |j_free| f′*, |j*|, j⁺*, j⁻* and |w*|, with the
   state and segment at which each is attained; the first four of these at t = 0, for the start's e_j; and m's total
   variation over the run.
3. **Arm 6:** μ⁺ and μ⁻, A − w, each count's mean, variance and fourth central moment (LAWS.md §8), and the ratio's
   standard error.
4. **The plants:** §5.

**Accuracy.** A closed form or root is correct to 40 significant digits, and its `accuracy` is at most 10⁻³⁸ of its
scale. Arm 4's trajectories and integrals are correct to 10⁻³⁰ of their scales, by two methods that agree to it. Every
value carries `accuracy`, its absolute bound, to three digits, rounded up.

## 4. The classes, from the model's structure

Every (world, series, time) entry carries a class, fixed before any engine run:
- **E** (zero, of either sign), each an entry whose rate bound, scale and accuracy are all zero:
  - at t = 0, `theta` and every accumulated series, in arms 3 to 5;
  - `external_work` at every output up to a world's first non-zero torque: every output of a world whose torque
    schedule holds only 0.0 (the `L` worlds, `R`, `H`, `W4b`), and `W4a`'s to 2 s;
  - `drag_heat` at every output of a world with zero drag (the `Z` worlds);
  - `omega` at every output of a segment in which the rotor cannot turn (§0: from t_k up to t_(k+1), and the last
    segment to the horizon, included): a lock (`W4a`, 4 s ≤ t < 5 s) or a free rotor's zero-torque segment (`T5f`'s
    from t = 0 and from 3.0625 s among them, and its last, to the horizon at 4 s). A schedule's value is in force from
    its own time, so a segment's first time is inside it and its end is the next segment's.
- **R:** every other entry of arms 3 and 5; and arm 4's starts at t = 0, `n_P`, `n_N`, `V_PN` and `omega` (CRITERIA.md
  §3.2), each with its own |value| as its scale. **S:** every other entry of arm 4, at every output after t = 0.
- **No published entry is unjudged.** C0 refuses a reference whose classes depart from this rule, and a non-E entry
  whose scale is zero (CRITERIA.md §4).
- **Arm 6's** `register` block carries expectations, not classes: the lanes' counts and holds are judged E by C6.1,
  the books R by C6.2, and the statistics Z by C6.3, all from the criteria's text.

The own-row criteria (arm 4's identities, the lock, the restart, arm 5's zero-torque segments) compare a run with
itself and need no reference value. No ruling assigns a class, and none changes after a run.

## 5. The plants and their sizes

For each plant of CRITERIA.md §6.1, at each of its places, at its named check's best entry: the honest reference, the
planted value, the distance, the expected honest tolerance at the ceilings (CRITERIA.md §6.2), and their ratio, the
margin.
- **E plants** state the expected number of entries that differ, at least one, in `expected_count`; P21 its planted
  |z| on the ratio, at each place.
- **P14** also states its planted order at the registered steps, in `planted_order`.
- **A row on an identity** of CRITERIA.md §3.2 names it in `series`: `material`, `turns` or `rotor_energy`.
- **The engine plants with a stop path** (P1, P2, P3, P5, P7, P8, P9) also have each planted residual R_p of their named
  ledgers (LAWS.md §11), with its scale s_R and its truncation term τ_R, at every step time of their run, in
  `plants_reported`. For P7, τ_R is three times the distance between R_p and the same residual by LAWS.md §10's model at
  its step.
- The planted series of P2, P4, P6, P7 and P9 at their runs' outputs, and P14's at W4a's three steps, go in
  `planted_series`.

## 6. The file

One JSON file per arm, `reference_arm3.json` to `reference_arm6.json`, its bytes fixed by its values (sorted keys,
fixed separators, no timestamps):

```json
{"kind": "rotary-load reference, version 1", "arm": 3, "inputs_sha256": "...",
 "constants": {"N_A": "6.02214076e23", "k_B": "1.380649e-23", "e": "1.602176634e-19", "n_f": "602214076"},
 "worlds": {"L2-h": {"times_s": [0.0, 0.0625],
   "series": {"theta": {"class": ["E", "R"], "value": ["0", "..."], "accuracy": ["0", "..."], "scale": ["0", "..."]}}}},
 "cases": {"L2-h": {"segments": [{"from_s": 0.0, "to_s": 1.0, "j_star": "...", "j_free": "...", "j_plus": "...",
   "j_minus": "...", "f_prime": "...", "e_bar": "...", "omega": "...", "w": "...", "X": "...",
   "rate_error": {"theta": {"alpha": "...", "beta_plus": "0", "beta_minus": "0"}}}], "max": null,
   "max_state": null, "start": null}},
 "register": {},
 "plants": [{"plant": "P4", "check": "C3.1", "series": "omega", "class": "R", "world": "L2-h", "step_s": 0.00390625,
   "time_s": 0.0625, "honest": "...", "planted": "...", "distance": "...", "expected_tolerance": "...",
   "margin": "...", "no_margin": false}],
 "plants_reported": [{"plant": "P1", "run": "P1 L2-0 h=0.00390625", "ledger": "rotor_energy",
   "times_s": [0.00390625], "residual": ["..."], "scale": ["..."], "truncation": ["0"]}],
 "planted_series": {"P4": {"L2-h|0.00390625": {"omega": {"times_s": [0.0625], "value": ["..."]}}}},
 "checks": [{"name": "...", "residual": "...", "bound": "...", "passes": true}],
 "reported": [],
 "provenance": {"revision": "...", "sha256_of_this_file_excluded": true}}
```

- Every number shown is a placeholder of the right type, not a value. **Values are decimal strings** of 40 significant
  digits; times and steps are JSON numbers, the registered doubles.
- **Every file holds every top-level key,** empty where it has none. `inputs_sha256` is the sha256 of `inputs.json` as
  read (`reference_invented.json`'s is `inputs_invented.json`'s).
- **`worlds`:** class, value, accuracy and scale are parallel lists. An E entry's value, accuracy and scale are `"0"`.
- **`cases`:** for each turned world of arms 3 and 5, one segment for each torque segment, with the root's quantities
  and, for each series y, the coefficients of E_y = α e_j + (β⁺ c₊ + β⁻ c₋) u (LAWS.md §9.2, with ē_j in α where the
  table puts it). A free rotor's segments hold `omega` and nulls for the root's keys. **Arm 4's** `cases` hold `max`:
  `{"j_free_fprime", "j_star", "j_plus", "j_minus", "w", "m_variation"}`, the maxima of |j_free| f′*, |j*|, j⁺*, j⁻*
  and |w*| over the trajectory outside the lock (inside it the turning mode is off, no root is solved, and every rate is
  zero), and the total variation of m over the run; `max_state`: for each of the five root terms,
  `{"m": "...", "segment": k}`, the state m (fmol) at which its maximum is attained and the index k of the segment whose
  controls hold there (arm 4's segments are its torque and lock schedules' together, §0, numbered from 0; a maximum
  reached at a segment's end is that segment's limit, under its own controls); `start`:
  `{"j_free_fprime", "j_star", "j_plus", "j_minus"}`, the same four magnitudes at t = 0, from which the judge forms the
  start's e_j (CRITERIA.md §1); and `segments` null. C0 recomputes `start`, and each root term of `max` at its
  `max_state` (CRITERIA.md §4). Arms 3 and 5 hold `"max": null`, `"max_state": null` and `"start": null`.
- **`register`** (arm 6): `{"<world>": {"mu_plus", "mu_minus", "affinity", "forward": {"mean", "var", "mu4"},
  "reverse": {...}, "net": {...}, "ratio_se"}}`, each a decimal string.
- **`plants`:** one row for each place that CRITERIA.md §6.1 names, by plant, world and step, at its best entry, and one
  row for each series a row names. Every row holds `expected_count` and `planted_order`, null where they do not apply.
  An E row holds `"expected_tolerance": "0"`, `"margin": null`, `"no_margin": true`, a non-zero `distance` and its
  `expected_count`. A Z row holds the planted |z| in `distance` and 6 in `expected_tolerance`. P14's rows hold their
  `planted_order`.
- **`plants_reported`:** one entry for each engine plant's run and each ledger its row names, with `times_s` at every
  step time of the run, and `residual`, `scale` (s_R) and `truncation` (τ_R, CRITERIA.md §3.6: zero in arms 3 and 5) at
  each.
- **`checks`** are §8's, every one passing and every one present: each entry is named `"<n> <world>"`, with n the
  check's number, or `"<n>"` for a check of the whole file, and §8 says which apply to each arm. **`reported`** holds
  values that a check asks for and no check reads.
- The judge requires the registered keys, ignores keys it does not know, and treats a missing one as a fault.

## 7. The invented files

`reference_invented.json` (with `"arm": 0`) and **`inputs_invented.json`** (in `inputs.json`'s schema): a small world of
each kind, with your own drags, torques, rates, pools, schedules, times and seeds, none of this folder's, and each
differing from every registered world by TABLE.md §7's rule. Every invented world with a start voltage declares its
anchors, and writes its counter-ion's amounts, as §1 does for arm 4. Every world and run name takes the prefix `inv-`.
- **Kinds:** a held-drive turned rotor with drag at each λ; a zero-drag rung; a stall; a past stall; a per-Hz rung; a
  finite-pool world with a torque, a lock and a restart; a second finite-pool world with the other shares and drive; a
  free rotor with a zero level, a free rotor with a reversing torque, and a turned rotor, each on a two-level schedule;
  a register world at each sign of A − w and at zero.
- **Every class is exercised** (E of both forms, R, S, Z, D, M), and **every plant P1 to P21 has one place**, with its
  row, its planted series and, for the stop paths, its R_p.
- **Near-tight cases,** where a bound has little slack: a stall world, whose angle, speed and works rest on e_j alone;
  a world with no torque, for `external_work`; the lock; arm 4's identities with a large pool, as `W4b` has; an arm 4
  start whose cancellation factor is at least `W4a`'s, its anchors declared as §1's are, for the starts of `V_PN` and
  `omega`; the register at stall; a schedule time that falls on an output, for `omega` there; and a free rotor's
  zero-torque segment that holds the horizon.
- **A start's cancellation factor** is the larger of the two pools' charges of the moving ion over the charge that the
  start voltage needs, max over X of |z| F V_X c_X0 / (C |V₀|), each in coulombs, from the inputs alone: the factor by
  which each pool's inventory charge cancels to its anchor.
- The builder runs exactly these worlds through the registered exporter for the rehearsal (CRITERIA.md §10).

## 8. The checks to pass before the tag

Every one is computed in decimal, and its residual and bound are recorded in `checks`, one entry for each check and
world it applies to: checks 1, 2, 3, 9 and 10 for every world of arm 3, and 7 for `S`; 4, 9, 10 and 12 for every world
of arm 4; 1, 2, 3 and 9 for `T5c`, 5 for `T5f` and `T5r`, and 10 for all three of arm 5; 6 for every world of arm 6;
and 8 and 11 once in every file. All must pass:
1. **Two methods for the root.** At γ = 0, λ = 0 and λ = 1 the closed form and the bracketed root agree to 10⁻⁴⁵
   relative; at λ = ½, |f(j*)| ≤ 10⁻⁵⁰ (|j*| + j⁺* + j⁻*), and j* lies between 0 and j_free.
2. **Detailed balance.** j⁺*/j⁻* = e^(−X*) to 10⁻⁴⁵ relative at every root.
3. **The identities** of LAWS.md §4 on every published series of arms 3 and 5: W_p + W_x = D, and
   −RT J x t + W_x = Q_k + D, to 10⁻⁴⁰ of their scale.
4. **Arm 4's two methods** agree to 10⁻³⁰ of each series' scale at every output; F(0) − F(t) + W_x(t) = Q_k(t) + D(t)
   and θ = Θ (n_f/N_r) m to 10⁻³⁰ of their scales; m stays inside (−n_N0, n_P0); and each segment moves monotonically
   toward its equilibrium.
5. **Arm 5:** the free rotors' θ and D equal LAWS.md §7's sums, and the mean-speed shortcut is at most D at every
   output after t = 0 (at t = 0 both are zero).
6. **The register:** κ⁺/κ⁻ = e^(A − w), and each moment equals its cumulant form.
7. **The stall:** |X*| ≤ 10⁻¹⁴ in `S`.
8. **Schedules:** every published time is on its world's grid (SPEC.md §0), checked in exact arithmetic.
9. **LAWS.md §9.2's premise:** r ē_j ≤ 2⁻²⁰ in every turned world.
10. **Rounding counts.** A binary64 emulation of your own (the root by bisection, the two-stage pair of LAWS.md §10, the
    bookings) stays inside the R bounds of arms 3 and 5 and the identities' bounds of arm 4 at the ceilings, with the
    largest fraction recorded. A fraction above 1 stops the work and goes to the lead. It is never used to set a bound.
11. **Power.** Every plant's margin is at least 10 at every place (CRITERIA.md §6.2), and P14's planted order is at most
    1.25.
12. **No heat's rate falls by half within a step** (arm 4). At every registered step h of `W4a` and `W4b` (and the
    retry's), and at every step start t_n, each of the drag heat's and the kinetic heat's rates at t_n + γ_a h, along the
    reference trajectory, is at least half its rate at t_n wherever that is not zero, with γ_a = 1 − 1/√2. Why: the
    explicit pair of LAWS.md §10 weights a step's two rates by δ ≈ −0.707 and 1 − δ, so a non-negative rate that falls
    below −δ/(1 − δ) ≈ 0.41 of its start value within a step books a negative increment of heat. Record the smallest ratio
    found. A ratio below one half stops the work and goes to the lead, and a dated change moves the step or the world.
