# rotary-load-v1: the references

The code-blind references of the registered comparison `rotary-load-v1` (FR-61 and FR-62), written from
`validation/rotary_load/spec/` alone, at the criteria tag `rotary-load-criteria-2026-11-29` (0d9cbbf2). Nothing else
of the repository was read: no engine code, test, other validation folder, design note, decision text or build
branch. The spec folder's README asks the references agent not to read the protocol, so it was not read, although
the lead's brief allowed it. The later texts read are the spec folder's dated readings `READING-1-2026-11-29.md`
(at 132d194f) and `READING-2-2026-11-29.md` (at b5c602a9), each by `git show` at the lead's direction; the judge's
notes that reading 1's item 10 names were not read. Nothing was fetched from the web. No engine was run and no engine output was read.

**These files hold the values the engine is judged against. Keep them from anyone who builds or judges** until the
protocol releases them. `out/inputs_invented.json` holds inputs only (no reference value); it is the builder's file
for the rehearsal.

## Files

| File | What it holds |
| --- | --- |
| `out/reference_arm3.json` … `out/reference_arm6.json` | The registered worlds' references, SPEC.md 6's layout |
| `out/inputs_invented.json`, `out/reference_invented.json` | SPEC.md 7's invented worlds and their reference (`"arm": 0`), written first |
| `out/provenance.json`, `out/SHA256SUMS` | The writer's revision, the PYTHONHASHSEED values, platform and library versions; every file's sha256 |
| `RUN_TIMES.json` | Run times (outside `out/`, which is byte-deterministic) |
| `rl_core.py` | Decimal numerics: constants, pi, Lambert W, the bracketed root, formatting, Gauss–Legendre, schedules |
| `rl_held.py`, `build_held.py` | Arms 3 and 5: a turned rotor at a held drive and a free rotor; checks 1, 2, 3, 5, 7, 9, 10; P1–P6, P8–P10, P17 |
| `rl_pools.py`, `build_pool.py` | Arm 4: the state's root and rates, two trajectory methods, the step-error model, Euler; checks 4, 9, 10, 12; P7, P11–P16 |
| `build_reg.py` | Arm 6: the register's expectations, check 6, P18–P21 |
| `rl_b64.py` | Check 10's binary64 emulation (the root by bisection, the explicit pair, the bookings) |
| `write_references.py` | The writer; checks 8 and 11 |
| `make_invented_inputs.py` | Writes `inputs_invented.json` |
| `self_check.py` | The self-check: C0 as this author reads it, plus an independent recomputation |
| `regen_check.py` | Regeneration under three PYTHONHASHSEED values, then `provenance.json` and `SHA256SUMS` |

## Regenerating

From a clean checkout of the writer's revision (recorded in every file's `provenance.revision`), with the standard
library alone (Python 3.13, `decimal` with libmpdec):

    python regen_check.py --revision <writer revision> --out out --scratch <dir> --seeds 20261129,0,4242 --times RUN_TIMES.json
    python self_check.py --out out

`regen_check.py` writes the invented inputs, then runs the writer under each seed, requires byte-identical files and
installs the first seed's. The writer stops with a non-zero exit if any check of SPEC.md 8 fails. The binary64
emulation of check 10 uses the platform's `math.exp` and `math.log`, so its recorded fractions (never a value or a
bound) can differ in their last digits on another C library; every other byte is platform-independent.

## Method

**Arithmetic.** Python's `decimal`: 100 significant digits for arms 3, 5 and 6 and every root and closed form; 70 for
arm 4's trajectories; 60 in the self-check. Every declared number is read as the exact value of its double
(`Decimal(float)`); the constants N_A, k_B, e and n_f as their literal decimals; k_BT, RT and F by LAWS.md 0's
formulas. Pi is the Python documentation's series at 170 digits (the self-check uses Machin's formula). Each value
is published as a decimal string of 40 significant digits (round half even); `accuracy` is rounded up to three
digits.

**Arms 3 and 5** (LAWS.md 3, 5, 7). On each torque segment the root of f(j) = 0 is found by a safeguarded Newton
iteration inside the bracket [0, j_free] (f is increasing, f' ≥ 1), run until two of its steps have fallen below 10⁻⁹⁴
of |j| + j⁺ + j⁻. The closed forms (γ = 0, λ = 0, λ = 1) use Lambert W by Halley's iteration. Every rate is constant
on a segment, so each series at t is the sum over segments of its rate times the segment's overlap with [0, t], and
its scale is the same sum of |rate| (LAWS.md 9.3). A value's `accuracy` is its 40-digit rounding error plus
5 × 10⁻³⁹ of the larger of its scale and |value|. That floor lies inside SPEC.md 3's bound (10⁻³⁸ of the scale) and
covers any recomputation from the 40-digit strings (a scale from the `cases`' rates, an identity from the series),
whose own rounding is up to 5 × 10⁻⁴⁰ of each string; the computation's own error, about 10⁻⁹⁰, lies far inside it.

**Arm 4** (LAWS.md 6). The state m obeys dm/dt = g(m) on each segment of the merged torque and lock schedules (the
lock's segments hold every rate at zero). Two methods of different kinds:
- **A, the quadrature inverted:** on each output interval, t − t_k = ∫ dm/g(m) by 20-point Gauss–Legendre in m,
  solved for m by Newton's method from an RK4 predictor; each readout's increment is ∫ ẏ(m)/g(m) dm on the same
  nodes. On `W4a`'s first output intervals A at 16 and at 32 nodes agreed with A at 20 to 10⁻⁶⁹.
- **B, extrapolation in t:** Gragg–Bulirsch–Stoer (the modified midpoint rule with n = 2, 4, …, 24, extrapolated in
  h²) on the augmented state (m and every accumulated readout), over each output interval.

Every root inside both is solved to working precision at each state. The published values are A's; B agrees with A to
the recorded `4 <world> methods A and B` value in `reported` (10⁻⁵⁰ of each series' scale or closer). A value's
`accuracy` is its 40-digit rounding error, plus ten times |A − B|, plus the same floor, 5 × 10⁻³⁹ of the larger of
its scale and |value|, far inside SPEC.md 3's 10⁻³⁰ of the scale.
Scales are LAWS.md 9.3's and READOUTS.md 4's, formed from A's values at the segments' ends.

**Arm 4's cases.** `start` is the root at the declared start state. For `max`, each root term (|j_free| f′, |j|, j⁺,
j⁻, |w|) is evaluated on 65 evenly spaced states across each unlocked segment's range of m (its two ends included,
the end being that segment's limit under its own controls), and a maximum inside the range is refined by golden
section. `max_state` names the state and segment, the first segment winning a tie; `m_variation` is Σ over the
segments of |m(t_(k+1)) − m(t_k)|.

**Arm 6** (LAWS.md 8). μ± = κ± T and the Poisson and Skellam moments in closed form; the ratio's standard error.

## SPEC.md 8's checks: what each residual and bound is

By reading 1's item 1, checks 11 and 12 record a statistic that passes where it is at least its bound; every other
check passes where |residual| ≤ bound. Where one of the others has several parts, the residual is the largest part
over its own bound and the bound is 1 (a part that is a condition contributes 0 when it holds and 2 when it fails).

| Check | Residual | Bound |
| --- | --- | --- |
| 1 | max over segments of: closed form against the bracketed root, relative, over 10⁻⁴⁵ (γ = 0, λ = 0, λ = 1); \|f(j*)\|/(\|j*\| + j⁺ + j⁻) over 10⁻⁵⁰ (every world, at every λ); j* outside [0, j_free] | 1 |
| 2 | max over segments of \|j⁺/j⁻ − e^(−X*)\|/e^(−X*) | 10⁻⁴⁵ |
| 3 | max over outputs t > 0 of \|W_p + W_x − D\|/(s_Wp + s_Wx + s_D) and \|−RT J x t + W_x − Q_k − D\|/(s_drawn + s_Wx + s_Qk + s_D) | 10⁻⁴⁰ |
| 4 | max of: A against B over each series' scale, over 10⁻³⁰; F(0) − F(t) + W_x − Q_k − D over the sum of the four terms' scales, over 10⁻³⁰; θ − Θ (n_f/N_r) m over s_θ + Θ (n_f/N_r) s_m, over 10⁻³⁰; m outside (−n_N0, n_P0); a segment on which g changes sign (on a 65-state grid of its range) or m does not move monotonically | 1 |
| 5 | max over outputs t > 0 of: θ and D against LAWS.md 7's sums formed apart (Σ τ_k Δt_k/γ; N_r Σ τ_k² Δt_k/γ × 10⁻⁹), over their scales, over 10⁻⁴⁰; the shortcut above D | 1 |
| 6 | max of: \|κ⁺/κ⁻ − e^(A−w)\|/e^(A−w) over 10⁻⁴⁵; each moment against the same moment summed directly from the Poisson pmf (the net's from the two counts' central moments), over the terms' magnitude, over 10⁻⁴⁰ | 1 |
| 7 | \|X*\| in the stall world; in the invented file also the register at stall, `inv-Gb`, as \|A − w\| (reading 1, item 7: every world a stall by its structure) | 10⁻¹⁴ |
| 8 | the number of published times off their grid: outputs, segment ends and plant times on the world's coarsest step, step times and planted series on their run's step, all in [0, end_s], in exact rational arithmetic | 0 |
| 9 | max over segments of r ē_j (arm 4: r times e_j at the `max` magnitudes) | 2⁻²⁰ |
| 10 | the binary64 emulation's largest \|emulated − reference\| over its bound at the ceilings: every R entry of arms 3 and 5 at every registered step; arm 4's three identities at every output and its four starts, at the three steps and the retry's | 1 |
| 11 | the smallest margin over the file's non-E plant rows, passing at or above its bound; beside it the writer stops on a P14 planted order above 1.25 or an E row of zero distance or count, and `reported` records each P14 order | 10 |
| 12 | the smallest ratio rate(t_n + γ_a h)/rate(t_n) over steps h (the three and the retry's), step starts t_n outside the lock and both heats, along the reference trajectory (RK4 at 40 digits from A's outputs), passing at or above its bound | ½ |

`reported` holds what the checks ask to record and read nothing from: check 10's largest fraction per world and
step, check 12's smallest ratio, A against B, P7's planted trajectory by both methods, the step-error model's orders
and expected tolerances, and check 3's identities on the 40-digit strings over their accuracies.

## The plants: how they are sized

Each row is one plant, place and series, at the named check's best entry: the entry with the largest distance over
the expected honest tolerance at the ceilings (L_br = 52, c± = 1024). R rows use CRITERIA.md 1's e_y(t) (or e_ω)
with S = t/h of the plant's run and the reference's own accuracy; the identity rows (`material`, `turns`,
`rotor_energy`) use CRITERIA.md 3.2's bounds with the reference's scales, s_m = `m_variation` and e_j,max from `max`;
S rows use τ = 3 est + a_min + e_round from LAWS.md 10's explicit pair at the world's three steps, with the distance
the largest |y_p − y_ref| over the compared times; Z rows hold the planted |z| and "6"; E rows hold their distance
and expected count. Engine plants are sized on their completing path; their residuals R_p go in `plants_reported` at
every step time n·h of their run, n = 0 to N (reading 1, item 6; R_p(0) = 0).

## Readings where the spec leaves a choice (reading 2 ruled items 2, 5, 6, 7, 9, 11 and 13 as below)

1. **Check 3 at 10⁻⁴⁰ is run on the unrounded values.** Each published string carries up to 5 × 10⁻⁴⁰ of its own
   value in rounding, so on the strings the identities hold to their accuracies (recorded in `reported`, at most 1),
   not to 10⁻⁴⁰ of their scale.
2. **R₇e's sign.** LAWS.md 11's formula reads R₇e = ∫ RT x J⁻ dt, while its words (free energy drawn, plus external
   work, less the heats, R₂'s convention) give −∫ RT x J⁻ dt. Reading 2, item 5 rules the latter, which is published.
   M2 compares magnitudes, so no verdict depends on the sign.
3. **The booked transfer** of P7's material ledger is the net cycles, ∫ J dt, along the planted trajectory. P7's
   planted series hold exactly `n_P`, `n_N` and `V_PN` (reading 2, item 10); its `turns` row is scored on the plant
   run's own rows (C4.2).
4. **s_R "as the planted run books them"** is the sum over the run's steps of each booked term's |increment| over the
   step (so P5's booked shortcut, which is not monotone, counts every step's change).
5. **P15's count** is the outputs with t_lock < t ≤ t_unlock (C4.3's range; reading 2, item 1): the creep has run
   for a whole lock at t_unlock.
6. **P16's count** takes the restart's rows from its own restart time (TABLE.md 3: its `t` starts there; reading 2,
   item 2): each row read against the twin's next output, the lock's equal pairs not counted.
7. **P17's count** takes a residence's planted rows over C5.2's range, t_k ≤ t ≤ t_(k+1), its end row included
   (reading 2, item 3): at `T5f` the row at 1.3125 s is planted.
8. **P9's planted series** are at every step time t₀ … t_N (θ_p(t_n), ω_p(t_n) = Θ j_n), t₀ = 0 included with the
   law's j₀ = 0 (so ω_p(0) = 0, which no row of P9 names: its row is C3.1 on `theta`).
9. **Arm 6's E rows** (P18, P19) are expectations per lane: `distance` is μ⁻ for each hold, and the probability that
   a lane's final state departs (n⁻ mod 3 ≠ 0) for `final`; `expected_count` is M times the probability that a lane
   departs. P20's row is at the expected counts. P21's |z| is at the ratio's expected value, A − w of the lanes' own
   world, against the next world's reference.
10. **A free rotor's segments** hold `rate_error` with every coefficient 0 (E_y = 0, LAWS.md 9.2), and nulls for the
    root's keys.
11. **`expected_count`** is a decimal string: an integer where it is exact, 40 digits where it is an expectation.
12. **The invented file's record and mapping places** are the kinds' counterparts of CRITERIA.md 6.1's places
    (`write_references.py`, `INVENTED_PLACES`); each plant P1 to P21 has one place, P21 its cycle of three.
13. **Structural zeros (readings 1, item 2, and 2, item 4).** E covers the structure's identities: θ and every
    accumulated series at t = 0, `external_work` while no non-zero torque has been in force, `drag_heat` at zero drag,
    `omega` inside a lock or a free rotor's zero-torque segment, and a free rotor's `theta` and `drag_heat` inside a
    leading zero-torque segment (no output of these worlds falls there but t = 0). A zero at particular values keeps
    its class and scale. None occurs here: `inv-Tr`'s reversing levels are unequal (+1.75 and −1.3 pN·nm), where
    equal levels would have put its angle on 0 at 0.46875 s.
14. **The invented arm 4 anchors.** `inputs.json`'s schema has no key for the charge anchors or the counter-ion's
    amounts (TABLE.md 4: recorded under `definition`, not echoed), so `inputs_invented.json` states none; the builder
    declares them by SPEC.md 1's rule, ±C V₀, as for `W4a`.

## The invented worlds (SPEC.md 7)

All at 310.15 K, with dyadic steps and times (multiples of 3/512 s) so that every grid relation is exact in binary.

| Kind | Worlds | Differs from every registered world by |
| --- | --- | --- |
| held drive, drag at each λ | `inv-La-0`, `inv-La-h`, `inv-La-1` | Θ = 2π/7 (against 2π/3: 2.3) and N_r = 5 (against 1 and 1000; 256 in arm 4) |
| zero drag; stall; past stall; per Hz | `inv-Z`, `inv-S`, `inv-P`, `inv-H` | the same |
| finite pools, torque, lock, restart | `inv-Fa` | Θ = 2π/24 (against 2π/12: 2) and N_r = 64 (against 256: 4) |
| finite pools, the other shares and drive | `inv-Fb` | the same |
| two-level torque: free with a zero level, free reversing, turned | `inv-Tf`, `inv-Tr`, `inv-Tc` | 8 switches (against 18) |
| register at A − w > 0, = 0, < 0 | `inv-Ga`, `inv-Gb`, `inv-Gc` | M = 512 (against 2048: 4) |

The near-tight cases are there: the stall `inv-S`; no torque in `inv-La-*` and `inv-H`; the lock and the restart in
`inv-Fa`; the large pool of `inv-Fb` (5 fmol on N); `inv-Fa`'s start cancellation factor, F n_P0/(C |V₀|) ≈ 6.4 × 10⁴,
above `W4a`'s ≈ 2.4 × 10⁴; the register at stall, `inv-Gb`; switches on outputs (n = 12, 40 and 104 in
`inv-Tf`'s schedule); and `inv-Tf`'s zero-torque segment holding the horizon. A scan of every invented quantity
against `inputs.json`, kind by kind (steps, horizons, schedule, lock and restart times, drags, torques, capacities,
volumes, concentrations, C, V₀, T, counts, steps per turn, the register's values, seeds), finds none shared but 0
(a schedule's start, the zero-drag rung, the zero torque level). The output times are points of the registered
output grids, as any dyadic grid's must be. `inv-Fa`'s torque (−70 pN·nm) pushes it
past stall at 1.5 s, so its flow reverses as `W4a`'s does.
