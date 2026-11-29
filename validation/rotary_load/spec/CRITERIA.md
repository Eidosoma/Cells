# Criteria, classes, tolerances, plants and verdicts

**Fixed before any reference or engine run exists.** Every number is a constant of a formula stated here or in
LAWS.md §9. None comes from a reference or a run. The engine constants that a formula names enter by the dated route
of §11, under ceilings fixed here, and every plant's power is stated at those ceilings. Every criterion and sub-rule
has a plant, or a judge self-test on a fabricated set, that can fail it (§6.4).
- "The reference" is the references agent's files (SPEC.md §6). "The run" is an engine run, read from its table
  (TABLE.md). The run names are `inputs.json`'s, or the retry's by §7.
- **Three kinds of tolerance, never mixed** (D370): a **rounding** bound from an operation count (classes R and the
  identities); a **truncation** tolerance from step-halving (class S); and a **statistical** band (class Z).
- **Where a rule was open, it is read on the strict side,** the side on which a defect cannot pass, and its reason is
  stated with it.

## 1. Symbols

- **u = 2⁻⁵³.** **S = t/h,** the steps to time t: h divides t where t/h is an integer in exact arithmetic on the
  registered literals (`inputs.json`'s, read as decimals; a retry's step as §7 gives it), and S is that integer. No
  tolerance enters, and S is never read from a table.
- **The reference's quantities** of each world and torque segment (`cases`, SPEC.md §6): j*, j_free, j⁺*, j⁻*, f′*,
  ē_j, ω*, w*, X*, and each series' value, accuracy a_y(t) and scale s_y(t).
- **e_j** is LAWS.md §9.1's, with the engine constants L_br, c₊ and c₋ of §11. **E_y** is LAWS.md §9.2's rate-error
  bound, **formed by the judge from the root's quantities;** the coefficients a reference publishes are C0's to check
  (§4), never the judge's input. **K** is LAWS.md §9.3's count.
- **The tolerance of an R entry** of arms 3 and 5, for an accumulated series y at an output t, with segments k of the
  torque schedule and Δt_k each one's overlap with [0, t]:

      e_y(t) = Σ_k Δt_k E_y,k + 32 (S + 1) u s_y(t) + a_y(t)

  and for `omega` at a row, with k the segment in force there (a schedule's time starts its segment, and the last
  segment holds the horizon, SPEC.md §0): e_ω = Θ e_j,k + 8 u |ω*| + a_ω (Θ e_j is 0 for a free rotor). In arm 4, whose
  one R entry of `omega` is its start, e_j,k is e_j at t = 0, formed by LAWS.md §9.1 from the reference's magnitudes
  there (`cases`, `start`).

## 2. Steps, and the retry

- **Arm 3:** the nine ladder worlds at two steps, and the other ten at one (1/16 s), an R entry at each step that runs.
- **Arm 5:** every world at two steps.
- **Arm 4:** every world at three steps, each half the last, and, where §7 owes it, a fourth once.
- **Arm 6:** every world once at its registered seed, and, where §7 owes it, once more at its retry seed.
- A retry run is registered only when owed (§7). A refused or stopped run takes none.

## 3. The criteria, by arm

### 3.1 Arm 3: the loop at a held drive

- **C3.1 (R).** Every series of READOUTS.md §1 that the world carries, at every output, t = 0 included for `omega`, at
  every step that runs: |y_run(t) − y_ref(t)| ≤ e_y(t). An entry whose reference class is E is C3.2's.
- **C3.2 (E, zero).** At t = 0, `theta` and every accumulated series are zero, of either sign. In a world whose torque
  schedule holds only 0.0, `external_work` is zero at every output, and in a world with zero drag, `drag_heat` is.
- **C3.3 (D).** Every judged run completes (§3.7).

### 3.2 Arm 4: finite pools with the capacitor

- **C4.1 (S, p = 2).** Every series of READOUTS.md §1, at every time of the world's `compare_s` (every output after
  t = 0), by §3.3. An entry whose reference class is E is C4.3's.
- **C4.2 (R, the run's own rows).** At every output of every judged arm 4 run, with S that output's steps, n_P(0) and
  n_N(0) the run's own row at t = 0, and the scales the reference's at that output:
  - **material:** |n_P + n_N − n_P(0) − n_N(0)| ≤ K₄ (S + 1) u (n_P0 + n_N0);
  - **turns:** |θ − Θ (n_f/N_r)(n_N − n_N(0))| ≤ K₄ (S + 1) u (s_θ + Θ (n_f/N_r)(n_N0 + s_m)) + 2 Θ e_j,max t;
  - **the rotor's energy:** |W_p + W_x − D| ≤ K₄ (S + 1) u (s_Wp + s_Wx + s_D) + 2 N_r k_BT w_max e_j,max t × 10⁻⁹;
  - **the starts,** at t = 0, against the reference's values: |n_P − V_P c_P0| ≤ 4 u V_P c_P0 and
    |n_N − V_N c_N0| ≤ 4 u V_N c_N0 (the product of a volume and a concentration, 1; a conversion between an amount and a
    concentration, where the engine holds one and is declared the other, 2; the store, 1); |V_PN − V₀| ≤ 10⁻⁶ mV
    (TABLE.md §4's bound: V(0) is the field solve of the declared anchors, ±C V₀, SPEC.md §1, and lies far within it);
    and |ω − ω*(0)| ≤ e_ω (§1, with e_j at t = 0), with no voltage term, since V(0) is formed from the anchors alone;

  with K₄ = 64 + c₊ + c₋; s_θ, s_Wp, s_Wx and s_D the published scales at that output; s_m the total variation of the
  reference's m over the run (`cases`, `max`, `m_variation`); and e_j,max formed by LAWS.md §9.1 from the reference's
  maxima over the trajectory outside the lock (`cases`, `max`; inside it no root is solved and every rate is zero): of
  |j_free| f′*, |j*|, j⁺* and j⁻*; w_max = max |w*|. **The factor 2** in the turns' and the energy's last terms: each
  identity's two sides may use two evaluations of a stage's rate (the solved j on one side, J⁺ − J⁻ at the solved state
  on the other), each within e_j of the root.
- **C4.3 (E).**
  - **Zero, of either sign:** at t = 0, as C3.2; `external_work` at every output up to a world's first non-zero torque
    (all of `W4b`, and `W4a` to 2 s); and `omega` at every output t with t_lock ≤ t < t_unlock (the lock is in force from
    its own time).
  - **The lock.** At every output t with t_lock < t ≤ t_unlock (the lock schedule's 1 and the 0 after it), every
    series but `omega` equals its value at t_lock bit for bit.
  - **The restart.** `W4a h=0.015625 restart` against `W4a h=0.015625`: every series at every registered output after
    the restart's time, and at that time if the restart run holds that row, bit for bit, the sign of zero included.
    The restart's time is its variant's (`restart at 2.0 s`). A registered output missing on either side is a refused
    readout.
- **C4.4 (D).** Every honest run completes (§3.7).

### 3.3 Class S

For a series y of a world with steps h₁ > h₂ > h₃, each half the last, over the compared times:

    d₂ = max_t |y_h₂ − y_h₁|,        d₁ = max_t |y_h₃ − y_h₂|
    est = max(d₁/3, d₂/12)           τ = 3 est + a_min + e_round

- **a_min** is the smallest of the reference's accuracies over the compared times. **e_round** =
  K₄ (S₃ + 1) u s_y(t_last), with S₃ the finest run's steps at the last compared time and s_y READOUTS.md §4's scale.
- **Pass:** max_t |y_h₃ − y_ref| ≤ τ.
- **Order.** The entry is **resolved** where d₁ and d₂ both exceed 10 e_round: then q = log₂(d₂/d₁) must lie in
  **[1.5, 2.5]** (the scheme's order 2, with D271's half), and one outside it makes the entry **inconclusive by order**,
  owed the retry. Where both are at most 10 e_round the order is **unresolved**: reported, and the entry passes or
  fails by τ alone. Where exactly one is at most 10 e_round, an entry at most τ is inconclusive by order, and one above
  τ fails.
- **Above τ** an entry fails where its order is inside the window, unresolved, or one-sided; a resolved order outside
  the window means the estimate is not trusted, so the entry is inconclusive by order and owed the retry.
- **After the retry** the same rule is applied to the finer triple (h₂, h₃, h₄), with its τ′. An entry still
  inconclusive stays so, never a pass.
- **The coarse run that a retry drops** is still judged: at every compared time, |y_h₁ − y_ref| ≤ (h₁/h₄)^(5/2) τ′, or
  the entry fails. Why: at any order in the window the error at h₁ is at most (h₁/h₄)^q times the error at h₄, and
  q ≤ 2.5, so an error above that bound is one that no admitted order allows, and is evidence of a defect at a
  registered step. Below it, a coarse step before its asymptotic range cannot be told apart from a defect, so its claim
  is dropped, never passed: the verdict states the steps that the pass covers (h₂ to h₄).
- **The factor.** The judge reports 3 est over the actual error at h₃.
- **The finest run of a triple owns** its S entries.

### 3.4 Arm 5: a two-level torque

- **C5.1 (R).** Every series that the world carries, at every output, t = 0 and the schedule's times included for
  `omega`, at both steps, with e_y(t) of §1 summed over the torque segments. An entry whose reference class is E is
  C5.2's.
- **C5.2 (E).** Zero at t = 0, as C3.2. **In a zero-torque segment** of a free rotor (a segment whose level is 0.0,
  in force from t_k to t_(k+1), the last segment's t_(k+1) being the horizon, SPEC.md §0): at every output t with
  t_k ≤ t ≤ t_(k+1), `theta`, `drag_heat` and `external_work` equal their values at the segment's first such output bit
  for bit (the rotor does not move from t_k to t_(k+1)); and `omega` is zero, of either sign, at every output of the
  segment (t_k ≤ t < t_(k+1), and in the last segment t_k ≤ t ≤ the horizon). An equality needs two outputs in the
  segment.
- **C5.3 (D).** Every judged run completes (§3.7).

### 3.5 Arm 6: the register

With ν = `forward` − `reverse` in each lane, M = `lanes`, A = `drive_kBT`, w = `load_kBT`, and μ± the reference's:
- **C6.1 (E).** In every lane ℓ (each lane array holds M entries, or it is a refused readout, TABLE.md §3): `start` =
  ℓ mod 3; `final` = (`start` + ν) mod 3; `supplied_drive_hi` = `supplied_load_lo` = ν; `supplied_drive_lo` =
  `supplied_load_hi` = −ν. One wrong lane fails.
- **C6.2 (R).** In every lane: |`reservoir_work` − (A − w) ν| ≤ e_b and |`heat` − (A − w) ν| ≤ e_b, with
  e_b = 16 (n⁺ + n⁻ + 1) u (|A| + |w|), from the run's own counts (LAWS.md §9.3 itemizes the 16). A − w is exact in
  decimal from the doubles.
- **C6.3 (Z).** For y in (`forward`, `reverse`, ν), with the reference's mean m_y, variance v_y and fourth central
  moment μ₄,y (LAWS.md §8):
  - z_mean = (ȳ − m_y)/√(v_y/M) and z_spread = (s_y² − v_y)/√((μ₄,y − v_y² (M − 3)/(M − 1))/M), with s_y² the sample
    variance with M − 1 in its denominator;
  - **the ratio:** z_L = (ln(N⁺/N⁻) − (A − w))/√(1/(M μ⁺) + 1/(M μ⁻)), with N± the lane sums;
  - **each |z| ≤ 4.5 passes, any |z| > 6 fails, and between them it is inconclusive** and owed the retry (§7). This is
    `validation/assembly_lineages_v2/agreement.py`'s spread rule, with its bands.
- **C6.4 (D).** Every judged run completes (§3.7).
- **Implied, not judged:** the heat's ensemble mean, FR-62's identity on average, follows from C6.2 lane by lane and
  C6.3 on ν. The angle, (2π/3) ν, is reported.

### 3.6 M: a stop's message, on a plant whose named path is a stop

- **M1's form.** An occurrence is `<ledger> ledger: residual <num> <unit>, tolerance <num> <unit>`, with one space at
  each place shown. `<ledger>` is a name in the strings note's `ledgers` (TABLE.md §6) and is not preceded by a letter,
  a digit or an underscore, so that `energy` is not read inside `rotor_energy`, nor `charge` inside `global_charge`;
  both `<unit>`s are the note's unit for it; `<num>` is an optional sign, digits with an optional point and fraction, and
  an optional exponent with `e` or `E`. **A message meets M1's form** where it holds an occurrence, of any ledger of the
  note, whose numbers are both finite with |residual| > tolerance > 0. That decides an honest run's stop (§3.7, and
  the last rule of this section), whatever its kind.
- **Clauses.** A **clause** is a `<ledger> ledger:` with a name of the note, not preceded by a letter, a digit or an
  underscore (the guard of an occurrence holds for every clause), complete or not, and what follows it; a message
  **names** each ledger it has a clause for. The builder's reading of the engine: a stop's message carries one
  clause for each ledger failing on its row (TABLE.md §5), so every clause names a failing ledger. A clause whose ledger
  the plant's row names by role (TABLE.md §6) is a **row clause**; the other clauses are recorded and decide nothing
  more.
- **M1, on a plant's stop path,** holds where the message has at least one row clause, and every row clause is a
  complete occurrence whose numbers are both finite with |residual| > tolerance > 0.
- **M2, on every stop path,** holds on every row clause, each on its own: | |residual| − |R_p(t_stop)| | ≤
  tolerance + half a unit in the residual's last printed digit + 32 (S_stop + 1) u s_R(t_stop) + τ_R(t_stop), with R_p
  the references' planted residual for the clause's ledger (LAWS.md §11, published at every step time of the plant's
  run), t_stop the refusal's `time_s`, S_stop = t_stop/h, s_R LAWS.md §11's scale, and τ_R the truncation term. A t_stop
  that is not a step time of the run leaves M2 unformed, and the plant unscorable. **The last printed digit's unit** is
  10^(E − f), with f the digits printed after the point (0 where there is no point) and E the printed exponent (0 where
  there is none): M2 compares at the precision that the message prints.
- **τ_R** is zero where every rate is constant on each step (arms 3 and 5, where the engine's discrete residual equals
  the continuous one to rounding). In arm 4 (P7) it is three times the distance, at the stop row's time, between R_p and
  the same residual formed by LAWS.md §10's step-error model at the plant's step: the engine integrates R_p by steps, and
  that distance bounds its truncation as a scheme of the same order does. The references publish it beside R_p
  (`truncation`).
- **The message decides a stop, not the exporter's kind.** A refusal of any kind whose message meets M1's form is a
  stop (§3.7). Why: the kind is the exporter's mapping, which the judge cannot see, and a real stop exported as
  `harness` or `domain` would otherwise be refused, not failed.

### 3.7 D: a stopped honest run

- **A stop** is a run refused with kind `check` (TABLE.md §5): the engine's own energy, material, charge or rotor ledger,
  its dissipation check, or X2's per-row cap or whole-run conditions, failed a completed row or the whole run; or a run
  whose refusal's message meets M1's form (§3.6).
- **An honest run** (every role but `plant`: judged, support, retry) **that stops fails.** The check's residual above its
  tolerance is the evidence the comparison would have formed, and every entry formed from its rows before the stop is
  judged. A stopped support run fails the judged run that owns its entries (§8).
- **A completed honest run whose own `checks`** hold a ledger with |residual| above its tolerance fails, as a stop would:
  the engine's own evidence is the same. Every row of a completed run has already passed its checks, so this rule can
  catch only an exporter's fault (a pair formed or copied wrongly), not the engine's; it is kept for that.
- **A refusal of the step at admission** (the engine's step terms, or X2's step group, refusing a registered step), or
  of a stage by the root's guard (a non-finite root, or an exponential argument outside the declared domain, LAWS.md
  §9.4), is kind `domain` (or `harness`, where the naming pass finds no name, TABLE.md §5): refused, not failed, and its
  arm at best inconclusive. The step smoke (the protocol's §8) exists to find a refused step or stage before the
  judge's tag.
- **A root defect has no stop of its own,** since the engine reports a stage's validity only as yes or no. **One that
  the guard catches is inconclusive: never a pass, and not a fail.** Its run is refused and its arm at best
  inconclusive, and the run's kept rows are still judged (§4). **One that the guard admits** is seen only through the
  judged entries (C3.1 and C5.1 at rounding, C4.1 at the scheme's order) and through the rotor's two ledgers at their
  bounds, which carry the solve's share (LAWS.md §4); below those bounds it is not seen. A stop for a named stage
  residual needs a core change to the engine, logged as a follow-up outside version 1.
- A run refused with kind `domain`, `definition` or `harness` is refused, not failed (§4), but for §3.6's last rule.

## 4. Faults and refusals

**Nothing hides a fail.** Every entry that can be formed is judged. If any judged entry fails, its run fails, whatever
else of that run or of its support is refused, stopped or missing. **Nothing passes empty:** a run, an arm or a
request's line with no judged entry formed is inconclusive, never a pass; a twin compared at no output is a refused
readout.

| Fault | What follows |
| --- | --- |
| **A departing echo of `inputs`:** a value departs (key for key at every level, the world's block without `outputs_s`, `compare_s` and `execution`; numbers to 10⁻¹² relative, `start_voltage_mV` to 10⁻⁶ mV absolute, exact zeros, strings and the integer-typed keys of TABLE.md §4 exact, lists in their length and order), or a key the block lacks or holds. A plant differs only by its declared change (TABLE.md §4). The echo's `step_s` follows the entry's `step_s` (the next row) | The run is another world's physics. It is **refused, and nothing of it is judged** |
| **A provenance fault:** `source` incomplete; `checkout_dirty` true; a missing `record_sha256` or snapshot; an `engine_revision` other than the registration tag's (the rehearsal's: its strings note's `revision`); a `snapshot_patch_sha256` other than an empty file's; two runs of the tables with one `record_sha256`; a `host_patch` present outside role `plant` (one absent on a plant run is §6.3's); `world`, `variant`, `plant`, `steps` (the registered grid's count) or `restart` departing from the registered run; `ids` departing from the strings note's, `step_s` other than the registered step bit for bit, or another `seed` (each leaves the run's physics the registered one, or names it wrongly, so its readouts are still evidence, and a strings note's typo hides no fail); an echo departing in type alone, with an equal value (an integer for a boolean, a boolean for an integer or for a real-valued key, a real for an integer-typed key, TABLE.md §4); a missing key of TABLE.md §3; a `t` that does not strictly increase; a completed run with a `refusal` or a refused one without; one run name in two places of the tables; a retry run outside `table-retry/`; a table's `kind`, `arm` or `units` departing; an absent strings note, or one that holds no entry for the run; and **an honest run's `execution` departing** from the registered one (§12) | The run is **refused, but its readouts are judged** and a fail stands |
| A judged leaf missing or mistyped, or a series shorter than `t` | That readout is **refused**; the rest of the run is judged |
| **A non-finite judged leaf** | In a completed honest run, **its entry fails**: a non-finite value where a finite one is registered is a wrong value. In a refused run's kept rows, a refused readout. In a plant run, its plant is unscorable at that entry |
| A recorded-only leaf missing, mistyped or non-finite | Flagged to the checker. Refuses nothing |
| A `refused` entry of kind `domain`, `definition` or `harness` | **Refused**, but a stop where its message meets M1's form (§3.6) |
| A `refused` entry of a kind outside the four | **Refused,** and flagged to the checker (strict: it cannot pass, and the checker finds its cause) |
| A `refused` entry of kind `check` | **A stop** (§3.7) |
| A run in `missing`, or in neither list | **Refused** |
| **An entry under a name** that neither `inputs.json` nor §7 registers | **Refused** and recorded; nothing of it is judged, and every arm of its table is at best inconclusive (a misspelled run leaves its registered run missing, too) |
| A table whose sha256 is missing from or departs from its folder's `SHA256SUMS`; a folder with no `SHA256SUMS`; or a table that holds a duplicate key | Every run in it is **refused**, and every entry that can be formed is judged, a fail standing; an entry that a repeated key reaches is formed from every occurrence |
| A table that does not parse | Every run in it is refused, and none can be formed; they count as missing |
| A table whose sha256 is a line of a format-sample note (TABLE.md §7) | Every run in it is refused, and **nothing of it is judged**: its numbers are no run's |
| The strings note with a duplicate key, a key repeated at any level, departing from its layout, or lacking one of TABLE.md §6's thirteen ledgers | The note is refused, as a duplicate key refuses a table: every run it binds is refused, and their readouts are judged, a fail standing |
| The engine constants note missing, with a duplicate key, outside a ceiling, departing from its layout, or with a sha256 other than the strings note's `constants_sha256` | §11: every entry is formed at the ceilings, a fail stands, and arms 3, 4 and 5 are at best inconclusive |

- **A refused run cannot pass.** With no failing entry it is at best inconclusive, and so is its arm.
- **A refused or missing support run** leaves its judged run, and so its arm, at best inconclusive.
- **A row matches a registered output** within 10⁻¹² s of it. Each registered output is matched once; extra rows are
  allowed and recorded; a duplicated output is a refused readout.
- **Non-finite values** are read as JSON allows them (NaN and Infinity), and are a fault where they stand, never a gap.
- **The places a fail can go unseen,** each leaving its arm at best inconclusive, and each seen by the checker: a
  departing echo of `inputs` (another world's physics, against which this folder's references are no evidence); a
  format-sample table (no run's numbers); and an entry under an unregistered name (no registered run).
- **C0, before any table is opened** (the lead records the tables' hashes first): the judge reads
  `reference_invented.json`, then each reference file, recomputes in decimal arithmetic at 50 significant digits (never
  in binary64), and refuses a file that:
  - lacks a key of SPEC.md §6, holds a duplicate key, or carries another `inputs_sha256`;
  - carries an entry's class other than SPEC.md §4's rule gives it, a class outside E, R, S and Z, or a non-E entry
    whose scale is zero (the judge forms every class from SPEC.md §4, never from the file);
  - carries a scale other than LAWS.md §9.3's formula gives, beyond the values' accuracies: in arms 3 and 5 from the
    `cases`' rates and the inputs' schedule (the switching times are not all outputs); in arm 4 from the file's own
    values at the segments' ends, which are outputs; for a pool's amount, its largest magnitude; for a start, its own
    |value|; or a `rate_error` coefficient other than LAWS.md §9.2's formula gives from the file's root quantities, by
    more than 10⁻³⁰ of the magnitude its formula's terms add to (each sum inside an absolute value taken as the sum of
    its terms' magnitudes, so that a coefficient that cancels, such as |x + w₀ + 2 r j*| near stall, is held to its
    terms' precision and not to its own; a formula whose terms are all zero must give zero). Why 10⁻³⁰: the root
    quantities are correct to 40 significant digits, with accuracies at most 10⁻³⁸ of their scales (SPEC.md §3), so a
    correct coefficient, a short formula of them, lies many orders within it, while a wrong formula departs by order
    one of the coefficient;
  - in arm 4, carries a `start` other than the root of LAWS.md §3 gives at the declared start state (from the inputs
    alone: the pools' declared amounts and volumes, V₀, and the controls in force at t = 0), beyond the coefficients'
    tolerance; a root term of `max` other than the root gives at its `max_state` (its state m, under its segment's
    controls), beyond the same tolerance; a `max_state` that names a segment inside the lock, or whose m lies outside its
    segment's range, between m's values at the segment's two end outputs (from `n_P`, ends included, within their
    accuracies); a term of `max` below any value of it that the file gives outside the lock: `start`'s, and, at every
    output outside the lock, |j*| = |ω*|/Θ and |w*| = Θ |γ ω* − τ_x|/k_BT from `omega` and the torque in force (a
    lock's outputs, where ω is zero, are not formed), beyond the values' accuracies; or an `m_variation` other than Σ
    over the segments of |n_P(t_(k+1)) − n_P(t_k)|, from `n_P` at the segments' ends, beyond the values' accuracies.
    A `cases` value carries no accuracy of its own: in these checks its accuracy is one unit in its 40th significant
    digit, its string's rounding (SPEC.md §3). **Why this suffices:** arm 4's state is the single number m (LAWS.md
    §6), monotone on each segment (SPEC.md §8, check 4), so an m inside a segment's range is a state the trajectory
    visits, and a term recomputed there cannot exceed its true maximum. An inflated `max` is therefore refused, and one
    understated above every value that C0 can form narrows a bound, never widens one;
  - lacks a check that SPEC.md §8 asks of its arm and worlds, or holds one whose `passes` disagrees with its own
    residual and bound, or that fails;
  - lacks a plant place (§6.1), or holds a plant row whose margin, recomputed from its distance and expected
    tolerance, is below 10, or an E row with a zero distance;
  - carries an `accuracy` above its bound (10⁻³⁸ of its scale for a closed form or a root, 10⁻³⁰ for arm 4's
    trajectories and integrals), or constants other than LAWS.md §0's literals by exact decimal value.
- **A refused reference** leaves judged every entry that needs none of its values, a fail standing: the twins and the
  restart, the lock's and the residences' rows, the zeros, C4.2's material identity and its starts but `omega`'s, arm
  6's counts and books, D, and M1. Only the entries that need it are not judged (every comparison with a reference
  value, `omega`'s start among them, which needs ω*(0) and the start's magnitudes; C4.2's turns and the rotor's energy,
  which need its scales and maxima; and M2, which needs R_p and s_R), and its arm and request lines are then at best
  inconclusive.
- **A refused `reference_invented.json`** at judgement stops the judge before any table is opened; the lead remedies it
  by a dated change before judging (the C0 dry run, the protocol's §5, finds it early).

## 5. What is judged where

READOUTS.md §3 lists it. Every judged entry is compared at every step that ran and every time its criterion names. A
time is compared only where it is an output of every run it needs.

## 6. The plants

### 6.1 The table

Each plant changes one thing. **Engine** plants are in-process patches of the build, applied by the driver at run time
on the registered clean snapshot, with no energy check (§12); each is reviewed by a reviewer who is not the builder
before the judge's tag. **Record** plants replace a series by LAWS.md §11's planted one, formed by the judge from the
honest run they read (P14's series are the references'); **mapping** plants read one honest run's rows as another's.
Each row's places are its runs (engine) or the honest runs it reads (record and mapping). A ledger is named by its role
in the strings note (TABLE.md §6).

| Plant | What | Kind and place | Must fail (its named checks) | Request |
| --- | --- | --- | --- | --- |
| P1 | The population's work on its rotor not booked | engine, `P1 L2-0 h=0.00390625` | a stop by `rotor_energy` with M1 and M2 (R₁); if it completes, C3.1 on `population_work` | FR-62 |
| P2 | The load's work enters the affinity with its sign reversed | engine, `P2 Z-h h=0.0625` | C3.1 on `omega`, `theta`, `forward`, `reverse`, `external_work`, `population_work`, `kinetic_heat`; or a stop by the energy ledger with M1 and M2 (R₂) | FR-62 |
| P3 | A slip mode, and the angle read from the population's ion transfer | engine, `P3 S h=0.0625` | a stop by `rotor_turns` with M1 and M2 (R₃); if it completes, C3.1 on `theta` | FR-62 |
| P4 | No load in the reverse rate | engine, `P4 L2-h h=0.00390625` and `P4 T5c h=0.00390625` | C3.1 and C5.1 on `omega`, `theta`, `drag_heat`, `population_work`, `kinetic_heat`, `forward`, `reverse`, and at T5c `external_work` | FR-62 |
| P5 | The drag heat booked from the mean speed since t = 0 | engine, `P5 T5f h=0.00390625` | a stop by `rotor_energy` with M1 and M2 (R₅); if it completes, C5.1 on `drag_heat` | FR-61 |
| P6 | A drag declared per Hz taken as per rad/s | engine, `P6 H h=0.0625` and `P6 T5f h=0.00390625` | at H, C3.1 on `omega`, `theta`, `drag_heat`, `population_work`, `kinetic_heat`, `forward`, `reverse`; at T5f, C5.1 on `omega`, `theta`, `drag_heat`, `external_work` | FR-61 |
| P7 | The reverse step's ion not moved | engine, `P7 W4a h=0.0078125` | C4.1 on `n_P`, `n_N`, `V_PN`, and C4.2's turns; or a stop by the material ledger (R₇m; the strings note's `local`) or the energy ledger (R₇e), with M1 and M2. No charge ledger sees P7: it moves the ion at both ends alike | FR-62 |
| P8 | The angle advanced per fmol of cycles, not per rotor | engine, `P8 L3-1 h=0.00390625` | a stop by `rotor_turns` with M1 and M2 (R₈); if it completes, C3.1 on `theta` | FR-61 |
| P9 | The drag torque lagged one step | engine, `P9 L2-0 h=0.00390625` | a stop by `rotor_energy` with M1 and M2 (R₉); if it completes, C3.1 on `theta` (its lag decays within a few steps, so the speed at the first output is already honest, and the angle keeps the offset) | FR-61 |
| P10 | The rows read one output late | mapping, `L1-0 h=0.00390625` | C3.2 on `theta` and `drag_heat` | FR-62 |
| P11 | The source pool never debited | record, `W4a h=0.0078125` | C4.2's material; C4.1 on `n_P` | FR-62 |
| P12 | The angle from the forward record alone | record, `W4a h=0.0078125` | C4.2's turns; C4.1 on `theta` | FR-62 |
| P13 | The drag heat at half | record, `W4a h=0.0078125` | C4.2's rotor energy; C4.1 on `drag_heat` | FR-61 |
| P14 | A first-order map (explicit Euler) | record, W4a's three registered steps | C4.1 on `n_N`, `V_PN` and `theta`, by its error at h₃ and by its order | FR-62 |
| P15 | The rotor creeps inside the lock | record, `W4a h=0.0078125` | C4.3's lock on `theta` | FR-61 |
| P16 | The restart read one output late | mapping, `W4a h=0.015625 restart` and its twin | C4.3's restart on `theta` | FR-61 |
| P17 | The free rotor moves inside a zero-torque segment | record, `T5f h=0.00390625` | C5.2 on `theta` | FR-61 |
| P18 | The holds counted from forward events alone (P7's register form) | record, `G6a` | C6.1 on the four holds | FR-62 |
| P19 | The final state from forward events alone | record, `G6a` | C6.1 on `final` | FR-62 |
| P20 | The load pair's work not booked | record, `G6a` | C6.2 on `reservoir_work` and `heat` | FR-62 |
| P21 | Each register world read against the next world's reference | mapping, `G6a`, `G6b` and `G6c` | C6.3 on the ratio's z_L | FR-62 |

- **P1 to P9 are the design note's nine,** each re-aimed at an arm this folder registers. P7 runs in @3 (arm 4); its
  register form is P18, a record plant, since the register's family is not new code. P10 to P21 are added so that every
  criterion has a plant (§6.4).
- **"Or" in a row** names the checks that may catch an engine plant: a stop by a named ledger, with M1 and M2, or, if
  the run completes, the named series. No stop catches a plant on M1 alone.
- **P21 reads the ratio** at every place: A − w differs by 2 or 4 between the worlds it maps, while a one-way count's
  mean can be near equal between two of them (`G6b`'s and `G6c`'s forward means both lie near 100 by design).
- Where a row names several series, each is sized and scored on its own.

### 6.2 Power, stated before any run (D366)

- **The rule:** a plant's margin is its distance from the honest reference at its best entry of the named check, over
  the expected honest tolerance there. It must be at least **10**, at every place.
- **The expected tolerance** is formed at the engine constants' ceilings (L_br = 52, c₊ = c₋ = 1024), so that no margin
  depends on the filed constants: R and the identities by §1 and §3.2; S by three times the step-error model of LAWS.md
  §10 plus e_round; Z by 6 (a planted |z| at least 60); E by the distance itself, which must be non-zero (the references
  state the expected number of differing lanes or rows, `expected_count`).
- **An engine plant with a stop path** is sized on its judged path, the one formed if the run completes; a stop by a
  named ledger shows its residual above its tolerance by M1 itself, and its size by M2. R₁, R₂, R₃, R₅, R₇m, R₇e,
  R₈ and R₉ are reported, with no margin.
- **P14** also has its planted order, computed at the registered steps, at most 1.25: below the window's low edge by a
  quarter.
- **The references compute every margin.** A plant below 10 is enlarged or replaced by a dated change to this folder
  before the registration tag, never after a run.

### 6.3 Scoring after the runs

- **A plant reads the honest judged run** of its world and step (for P14, W4a's three; for P16 and P21, the runs its row
  names). It is scored with that run's honest tolerance at the place, never with the planted series' own. A retry's step
  is no plant place.
- **Caught,** at every place its row names: every series it names fails its named check at some entry; or, for an
  engine plant with a stop path, the run is stopped, M1 holds, and M2 holds on every row clause (§3.6).
- **Not caught:** an engine plant that completes with a named series passing at every entry of a place; one stopped
  whose message names a ledger of its row, where M1 fails or M2 fails on any row clause; one refused with kind `check`
  whose message names no ledger of the note (it fails M1: a stop that no ledger accounts for); a record or mapping plant
  with a named series passing at every entry; **a Z plant whose |z| is at most 6** (strict: the margin rule sets its
  planted |z| at 60 or more, ten times the fail band's edge). A plant not caught fails its request.
- **A plant on a class-S check at one step** (P7, P11, P12 and P13, at `W4a h=0.0078125`) fails that check where
  max over the compared times of |y_p − y_ref| exceeds the honest τ of the same series at h₃: the retry's τ′ where that
  series' entry owed the retry, and the first triple's otherwise. No order is formed for it. **P14,** at three steps,
  fails where its error at h₃ exceeds the honest τ and its own order, formed by §3.3 from its three series, lies outside
  [1.5, 2.5].
- **Unscorable:** a plant whose honest run is refused by any route, stopped or missing; an engine plant run that is
  missing, refused for another reason (kind `domain`, `definition` or `harness`, with a message that does not meet M1's
  form), stopped by a check its row does not name (its message names ledgers of the note, none of them the row's,
  §3.6), or has a departing echo, a null
  `host_patch`, an energy check, another material tolerance, or a non-finite named entry; one whose named entries are
  not formed. It is neither caught nor "not caught", and leaves its request at best inconclusive.
- **A plant run with a provenance fault** is scored as it ran: a "not caught" stands, and a catch is unscorable.

### 6.4 Every criterion and sub-rule has a plant or a judge self-test

Where no engine or record plant can reach a rule, a **judge self-test** shows it can fail: a fabricated set, built by
the judge before its tag, which its scoring must fail, refuse or flag as the rule says (D430). The self-tests T1 to T18
are listed after the table, and each must give its stated outcome before the judge's tag.

| Criterion or sub-rule | Its plants, or its self-tests |
| --- | --- |
| C3.1 | P2, P4, P6, and P1, P3, P8, P9 on their completing paths; `omega` at t = 0: T1 |
| C3.2, at t = 0 | P10 |
| C3.2, `external_work` with no torque and `drag_heat` with zero drag | T2 |
| C3.3, C4.4, C5.3, C6.4 (D) | T3 |
| C4.1, error | P7, P11, P12, P13, P14 |
| C4.1, the order window | P14 (the low side); T4 (the high side); T5 (one difference at rounding) |
| C4.1, the retry and the dropped coarse run | T6 |
| C4.2, material; turns; the rotor's energy; the starts, `omega`'s among them | P11; P7, P12; P13; T7 |
| C4.3, zeros; the lock's series; the lock's `omega`; the restart | T2; P15; T8; P16 |
| C5.1 | P4, P6, and P5 on its completing path; `omega` at a switch time: T1 |
| C5.2, the segment's equality; its `omega`, at a segment's start and at the horizon; the zeros at t = 0 | P17; T8, T1; T2 |
| C6.1, holds; `final`; `start` | P18; P19; T9 |
| C6.2 | P20 |
| C6.3, z_L; every z_mean and z_spread | P21; T10 |
| M1, M2, and a stop decided by its message | T11, T12; the engine plants whose path is a stop |
| §4's faults and refusals | T13 |
| §11, the engine constants note | T14 |
| E bit for bit | T15 |
| C0's refusals of a reference | T16 |
| C6.3's band and its retry over 2M lanes | T17 |
| §6.3's scoring of the plants | T18 |

The self-tests, each on a fabricated set of the registered forms:
- **T1:** `omega` written wrongly where a value comes into force: at t = 0 as zero, in a world whose speed there is not
  zero (C3.1 and C5.1 fail it); at a switch time of a turned world of arm 5, as the old segment's speed (C5.1 fails it);
  at `T5f`'s 3.0625 s, where a zero-torque segment starts, as the old segment's speed (C5.2 fails it); and at `T5f`'s
  horizon, inside its last segment, as a non-zero speed (C5.2 fails it).
- **T2:** one structural-zero entry set to the smallest subnormal: C3.2, C4.3 and C5.2 fail it.
- **T3:** an honest run refused with kind `check`: it fails; one refused `domain`: refused, not failed; one refused
  `harness` whose message meets M1's form: a stop, and it fails; a completed honest run whose `checks` hold a residual
  above its tolerance: it fails; a register run refused `check`: C6.4 fails.
- **T4:** a triple whose differences give q = 3: inconclusive by order, and the retry owed.
- **T5:** a triple with exactly one difference at 10 e_round or below, at τ and above it: inconclusive, and failed.
- **T6:** an owed entry writes `retry_owed.json` with the right run; a fabricated retry table forms the finer triple;
  a dropped coarse run whose error is above (h₁/h₄)^(5/2) τ′ fails its entry.
- **T7:** a start off by 8 u of itself, a voltage off by 2 × 10⁻⁶ mV at t = 0, and an `omega` at t = 0 off by twice its
  e_ω, formed with the start's magnitudes: C4.2's starts fail each.
- **T8:** an `omega` of 2⁻¹⁰⁷⁴ inside a lock and inside a zero-torque segment: C4.3 and C5.2 fail.
- **T9:** one lane's `start` shifted by one state: C6.1 fails.
- **T10:** lanes drawn by the judge from the exact Poisson laws of a registered world's reference (LAWS.md §8): the
  honest draws pass; each count shifted by seven of its standard errors fails its z_mean; lanes replaced by their means,
  with no spread, fail every z_spread; forward and reverse exchanged fail z_L (at `G6a` and `G6c`); and at `G6b`, where
  that exchange leaves z_L unchanged, lanes drawn with the forward law's mean raised by the factor e^(16 s_L), with
  s_L = √(1/(M μ⁺) + 1/(M μ⁻)) the ratio's standard error at the reference's means, fail z_L (its expected value is near
  16, ten standard deviations above the fail band's edge; the other statistics' outcomes are not this test's).
- **T11:** a stop's message with its digits removed; one naming only another ledger of the note; one with |residual| at
  or below its tolerance; one, refused `check`, naming no ledger of the note; and, for P2, whose row names the energy
  ledger, one whose only clause is `rotor_energy`'s: M1 fails each, and scored, the first, third and fourth are not
  caught, and the second and fifth are unscorable (the fifth shows that `energy` is not read inside `rotor_energy`).
- **T12:** a stop whose residual lies ten of its tolerances from R_p: M2 fails; a message with two row clauses, one
  within M2 and one ten tolerances from its R_p, beside a clause of a ledger the row does not name: not caught; and the
  digits rule, on messages that print each number with three digits after the point and an exponent (as `1.234e-11`,
  whose unit in the last digit is 10⁻¹⁴): a residual whose distance from R_p exceeds M2's other terms by 0.4 of that unit
  holds M2, and one that exceeds them by 0.6 of it fails M2.
- **T13:** one fabricated entry for each row of §4's table, scored as the row says, and within the provenance fault's
  row one entry for each fault it lists, since each is its own check in the reader and one entry shows only its own:
  an incomplete `source`; `checkout_dirty` true; a missing `record_sha256`; a missing snapshot; another
  `engine_revision`; a `snapshot_patch_sha256` other than an empty file's; two runs sharing one `record_sha256`; a
  `host_patch` on an honest run; a departing `world`, `variant`, `plant`, `steps` and `restart`, one each; departing
  `ids`, `step_s` and `seed`, one each; each type-only departure (an integer for a boolean, a boolean for an integer, a
  boolean for a real-valued key such as `ion.valence: true`, and a real for an integer-typed key such as a lock value);
  a missing key of TABLE.md §3; a `t` that does not strictly increase; a completed run with a `refusal`, and a refused
  one without; one run name in two places; a retry run outside `table-retry/`; a departing `kind`, `arm` and `units`,
  one each; an absent strings note, and one with no entry for the run; and an honest run's `execution` departing,
  among them an `energy_check.other` that holds one key. Among the other rows: an `ion.valence` of 1.0 (no fault: a
  real-valued key); a strings note with a key repeated, and one that lacks one of the thirteen ledgers (each note
  refused, every run it binds refused, their readouts judged); and a P6 echo holding the converted value with
  `"per": "rad_per_s"`, a third form (a departing echo).
- **T14:** a constants note above a ceiling, and one whose sha256 departs from the strings note's: refused, and the
  entries formed at the ceilings.
- **T15:** one value of one E series moved by one unit in the last place, and a swapped twin: each fails.
- **T16:** one reference file for each of C0's refusals: one entry's class changed; a class outside E, R, S and Z; a
  non-E entry of zero scale; one scale and one `rate_error` coefficient multiplied by two; a coefficient that cancels,
  published off its formula by 10⁻²⁰ of its terms' magnitude (refused) and by 10⁻⁴⁰ of it (accepted); a key
  of SPEC.md §6 removed; a duplicate key; another `inputs_sha256`; one check removed; one `passes` set true over a
  failing residual; one check that fails, its `passes` false; a plant place removed; one margin restated above 10 over a
  smaller ratio; an E plant row with a zero distance; an `accuracy` above its bound; a constant other than LAWS.md §0's
  literal; and, in arm 4, a `start` value raised by 10⁻²⁰ of its terms' magnitude, a root term of `max` raised by
  10⁻²⁰ of its terms' magnitude against its recomputation at `max_state`, a `max_state` naming a segment inside the
  lock, one whose m lies outside its segment's range, a `max.w` below the |w*| formed at an unlocked output, an
  `m_variation` raised by a tenth, (accepted) a `max.w` below the |w| that a lock output would give, and (accepted) a
  maximum attained on an output and published one unit in its 40th digit below the value formed there, as two
  independent roundings may leave it: C0 refuses each but the three stated as accepted.
- **T17:** a world's lanes drawn with one count's z_mean placed in (4.5, 6]: inconclusive, the retry owed; a second set
  of lanes drawn honestly: every Z entry formed again over the 2M lanes, and passed.
- **T18:** §6.3's scoring, one fabricated plant for each of its outcomes: caught by a named series; caught by a stop
  with M1 and M2; not caught, completing with every named entry passing; not caught, a Z plant at |z| ≤ 6; a one-step S
  plant whose distance lies strictly between the retry's τ′ and the first triple's τ, scored once where its entry owed
  the retry (with τ′) and once where it did not (with τ), so that the two scorings differ: caught by the smaller of the
  two, and not caught by the larger; P14 failing
  by its error and by its order outside [1.5, 2.5]; unscorable, its honest run refused; unscorable, its run refused
  `harness` with no clause; and a plant run with a provenance fault, its "not caught" standing and its catch
  unscorable. Each is scored as §6.3 says, and a plant not caught fails its request.

## 7. The retry

- **Arm 4.** An S entry inconclusive by order owes its world the run `<world> h=0.00390625 retry` (the finest step
  halved), role `judged`, with its world's block at that step and X2 on. One retry run serves every inconclusive entry of
  its world. Its own R, E and D entries are judged, and a fail there counts. The owed S entries are formed again on the
  triple (h₂, h₃, h₄), and the dropped coarse run is judged by §3.3's bound. A retry may be owed by an honest world whose
  differences lie near 10 e_round, and one retry resolves it.
- **Arm 6.** A Z entry in the band owes its world the run `<world> retry`, at the world's retry seed
  (`inputs.json`'s `retry`). Its E, R and D entries are judged on their own. Every Z entry of the world is formed again
  over the 2M lanes of both runs, by §3.5; one still in the band stays inconclusive.
- **`retry_owed.json`,** the judge's (`{"kind": "rotary-load retry owed, version 1", "runs": ["<name>"]}`, names
  sorted), is written by its first pass whether or not a retry is owed; the lead records its sha256 before any retry
  runs, and the builder runs exactly those, in `table-retry/`. A retry run present and not owed is recorded, flagged and
  not judged.
- **Not owed:** an entry any of whose runs is refused, by any route, or stopped. It stays as formed.
- No tolerance, window, band or class changes in a retry.

## 8. Verdicts

- **A run** fails if any judged entry fails, or by §3.7. Otherwise it is inconclusive if any judged entry is, or if it
  or any of its readouts is refused. Otherwise it passes.
- **Ownership.** A twin's or restart's entry belongs to its judged run (the restart's to `W4a h=0.015625`). An S entry
  belongs to the finest run of its triple, and a Z entry to its world's judged run.
- **An arm,** after the retry, fails if any judged run fails; otherwise it is inconclusive if any judged or support run
  is inconclusive, refused, stopped or missing, if its table holds an entry under an unregistered name, or if no judged
  entry of it was formed; otherwise it passes.
- **FR-61** reads arms 3, 4 and 5, on three lines (the loop, the pools and schedules, the fluctuating torque), and plants
  P5, P6, P8, P9, P13, P15, P16 and P17. **FR-62** reads arms 3, 4, 5 and 6, on four lines (the loop, the finite pools,
  the fluctuating torque, the register), and plants P1, P2, P3, P4, P7, P10, P11, P12, P14, P18, P19, P20 and P21.
  - A request passes if every one of its lines passes and every one of its plants is caught.
  - It fails if any line fails or any of its plants is not caught.
  - Otherwise it is inconclusive; a line with no judged entry formed is inconclusive.
- **This verdict covers the registered part of each request only,** and the steps each S pass covers (§3.3). Arm 1
  (FR-61's free rotor) and arm 2 (FR-62's detailed-balance table) go to an independent acceptance (D430), whose result
  the lead records beside this verdict.
- **The record** lists, for every entry: run, readout, class, statistic, tolerance and their ratio, q and the factor
  for S, z for Z, and the verdict; every refusal, stop and flag with its cause; every plant's margin and score; and
  every self-test's outcome.

## 9. What a miss means, stated before any run

- **C3.1** (a held drive, where every rate is constant and every step exact): the loop's root, a booking, or a unit is
  wrong at rounding: a sign, the 2π, the per-rotor unit, the load share, or the drag in the loop.
- **C3.2, C4.3, C5.2:** an exact property (a structural zero, a lock, a zero torque, a restart) is not exact.
- **C4.1:** the pools, the capacitor, the schedules or the books do not converge at the scheme's order to the
  reference; a dropped coarse run above §3.3's bound has an error that no admitted order allows. **C4.2:** the run's own
  books disagree at rounding: an ion lost, an angle not tied to the ions moved, energy not booked, or a start not the
  declared one.
- **C5.1:** the schedule's levels, or the drag heat over the residences, are wrong.
- **C6.1 to C6.3:** the register's counts, books or statistics are wrong. That is evidence against the register as the
  discrete check, and against the family it runs on.
- **A stop** inside the registered domain fails its run. It is followed by a labelled, non-blind diagnosis by someone
  other than the author, the judge and the checker.
- A miss is never dropped, rescaled or re-run at another step.

## 10. The rehearsal, and correcting a bound

**The rehearsal** (the protocol's §5) is the judge's whole scoring path, run on **invented** worlds through the
registered exporter, before the registration tag: the judge scores the builder's table of `inputs_invented.json`'s
worlds against `reference_invented.json`, every class exercised, honest and planted (the engine plants with their
patches), with the faults of §4 planted too. Its worlds include a stall, whose angle, speed and works rest on e_j alone,
so that filed constants too small for the engine are found there, and a start whose cancellation factor (SPEC.md §7)
is at least `W4a`'s, so that the starts of `V_PN` and `omega` meet their bounds where the cancellation is strongest. It
must pass every honest entry, catch every plant, take every stop and refusal as expected, and flag every fault as §4
says. Its restart takes the registered path, a checkpoint written and loaded in a second process (TABLE.md §3).

- **No final fail can rest on a rounding bound that the rehearsal has not met,** since LAWS.md §9's counts are derived
  without the engine's arithmetic. A bound that an honest invented run misses is a defect (of the exporter, the judge,
  the engine or the references, found and fixed) or a bound to correct, as below.
- A rehearsal is evidence for the harness and the bounds. It is none for or against either request.

**A route to correct a bound.** Before the registration tag, and only when an honest invented run at the rehearsal
misses it, a count or a bound is corrected by a dated change to this folder that:
- **re-derives** it from a stated reason (a path of operations the count left out, or a case it did not cover), and
  shows the derivation;
- never fits it to a run, never sets it to an observed value times a margin, and changes no class, window or band;
- is disclosed with the run that showed it, and re-tags the criteria, the references where their checks or margins
  depend on it, and the judge, which re-parses its sample.

After a registered run no bound is corrected for any reason. A bound that cannot be re-derived stays, and the
rehearsal's miss is recorded.

## 11. The engine constants: the dated route

LAWS.md §9.1 names three constants of the engine's solve, which the judge's rules hold as symbols because the judge is
written before the code (D308).
- **The note** is `ENGINE-CONSTANTS-<yyyy-mm-dd>.json` in this folder, with its derivation
  `ENGINE-CONSTANTS-<yyyy-mm-dd>.md` beside it:

  ```json
  {"kind": "rotary-load engine constants, version 1", "build_revision": "<40 hex>",
   "bracket_halvings": 60, "c_forward": 0.0, "c_reverse": 0.0, "argument_bound": 0.0}
  ```

  (the numbers shown are placeholders of the right type). `bracket_halvings` is L_br, an integer; `c_forward` and
  `c_reverse` are c₊ and c₋; `argument_bound` is a_max, the declared domain's bound on the absolute sum of each
  exponential argument's parts (LAWS.md §9.4).
- **The ceilings,** fixed here: L_br ≥ 52, 0 ≤ c₊ ≤ 1024 and 0 ≤ c₋ ≤ 1024. A value outside a ceiling changes the
  build, not this folder.
- **Who and when.** The builder derives the values from its code: L_br from the iteration's update rule; c± from the
  exponential's ulps, as the kind's own accuracy check measures them, plus each argument's operation count times a_max
  (the absolute sum of its parts is at most a_max inside the declared domain), plus one rounding for the per-rotor
  conversion; and a_max as the build's own stage refusal declares it, small enough that c± stay within their ceilings.
  Never from a registered world, and never by a fit. **The filed value is the derivation's,** never raised toward a
  ceiling: a filed value that departs from its derivation is reported by the plant reviewer and re-filed. The lead
  relays the values, and the author files the note by a dated commit before the judge's tag. The plant reviewer
  confirms each value against `src/` at the build's head, and the checker confirms that the registered snapshot holds
  the same code.
- **Which note the judge reads:** the one that the strings note names, with its sha256 (`constants_note`,
  `constants_sha256`, TABLE.md §6).
- **A note that is missing, holds a duplicate key, departs from the layout, has a value outside a ceiling, or whose
  sha256 departs from the strings note's** is refused: every entry is then formed with the ceilings in place of the
  constants, a fail stands, and arms 3, 4 and 5 are at best inconclusive.
- **A change before the registration tag** is a new dated note, re-derived and disclosed, with the criteria and the judge
  re-tagged (the judge re-parses). A change that the rehearsal shows to be needed follows §10.
- **After a registered run** no constant changes, for any reason.
- **Every plant margin is formed at the ceilings** (§6.2), so no margin depends on the note.

## 12. X2 on the honest runs

- **Every honest run of arms 3, 4 and 5** (judged, support and retry runs) carries X2,
  `cells.execution.step_doubled_energy@1`, with the cap **2 × 10⁻³**: `inputs.json`'s `energy_check`. D412 requires it,
  since these arms judge heats, works and an energy identity on ARS(2,2,2) worlds.
- **The cap's reason.** D224 requires a cap per registration, with no default. 2 × 10⁻³ is FR-8's, the cap of D414's
  confirmation and of D424's fallback. It is fixed here before any run and is read from no residual.
- **The comparison:** `execution.energy_check.id` equals the strings note's `ids.x2` exactly, and its `cap` equals the
  double of 2 × 10⁻³ bit for bit. X2's block has exactly two keys, `check` and `integration_error_cap`, with no
  defaults, which the exporter maps to `id` and `cap`. **`other` is exactly {}:** X2 has no configuration beyond its two
  keys, so any key in `other` is an honest run's `execution` departing from the registered one (§4). X2's module
  constants are code, which the registered snapshot pins and the checker confirms against `src/`; the exporter may
  record them in the run's record file, never in `execution`.
- **Plant runs carry no energy check** (D417, reading 1). No plant here is aimed at X2, so each is caught by its named
  check. **Arm 6 carries none:** X2 runs on ARS(2,2,2) alone, and the register is exact events.
- **The judge checks both sides** (D417, reading 3). `energy_check` is the one allowed difference between a plant run's
  execution and its honest run's.
  - **An honest run whose `execution` departs** (X2 missing or at another cap in arms 3 to 5, any energy check in arm 6,
    another material tolerance) has a provenance fault (§4): it is refused, its readouts are judged, and a fail stands.
    It is still the registered world: D414 found every honest value bit-identical with X2 on and off.
  - **A plant run that carries an energy check,** or another material tolerance, is unscorable (§6.3), so that no
    plant escapes by a difference of execution.
- **An honest run that X2 stops or refuses,** by its per-row cap or its whole-run conditions, fails (§3.7), as any
  engine energy check's stop does; the entries formed from its rows are judged. **A refusal of a step at admission** by
  X2's step group is kind `domain` (§3.7). On an exact-step world (arms 3 and 5) X2 counts no step, and its per-row
  check binds with its floor alone (the builder's reading of the code); the step smoke shows it at every registered
  step.
