# FR-38 v3: the code-blind references

The reference solutions for families A, C and D of FR-38's third registered comparison, written
afresh. They follow the spec folder at the criteria tag `fr38-v3-criteria-2026-11-29` (f272df69), with
the lead's reading 1 (`spec/READING-1-2026-11-29.md`, 7dc49559), amendment 1
(`spec/AMENDMENT-1-2026-11-29.md`, 40bdb4f7, tagged `fr38-v3-criteria-amendment-1-2026-11-29`) and
reading 2 (`spec/READING-2-2026-11-29.md`, 4bb0ae30), all on `fr38-v3-protocol`, and the lead's ruling on
route 2's plants (their honest value is the honest host form). This branch, cut from the criteria tag,
does not carry those three files; they are cited here by commit. Nothing here imports, runs or reads the
engine.

## What was read

- **Read:** the spec folder at the tag; the sheet sections that `LAWS.md` names, at the same tag (the
  sheet is unchanged since erratum J at 65aec194); reading 1, amendment 1, reading 2 (which reaches only
  the judge's code) and the spec folder's README and CHANGES as amendment 1 left them; and the lead's
  written answers.
- **Read past the named ranges (disclosed):** §9.12 readings 1 to 4 and 8, §9.16 item 10, §9.20's preamble
  and its option (b). Nothing in them is used.
- **Not read:** the protocol document, `src/`, `tests/`, any other Python under `validation/`, FR-38's
  earlier references and judges, any run output, `lean/`. The work tree is a sparse checkout holding only
  `validation/gene_regulation/fr38_v3/`.
- **Libraries:** standard library, NumPy and SciPy's version string. mpmath is installed nowhere here and
  is not used: the 50-digit closed forms and the Gauss–Legendre coefficients use the standard library's
  `decimal` (reading 1, item 4).

## Files

| File | What it holds |
| --- | --- |
| `refmodel.py` | Each world's laws as one ODE (LAWS.md §1 to §5): rows, chains, holds, machines, counters, heats, the current generation's own counters, and every membership class at every place; the replacement's event part |
| `refsolve.py` | The two integrators and the segment driver |
| `refclass.py` | SPEC.md §8's entry classes, from the inputs block alone |
| `refread.py` | Every published series, G − G(0), survival, route 2's targets, SPEC.md §9's checks, and route 2's host form (LAWS.md §9, for sizing only) |
| `refplants.py` | The plants' label sets and sizing (SPEC.md §10, CRITERIA.md §6.4) |
| `write_references.py` | The writer: `reference_A.json`, `reference_C.json`, `reference_D.json` |
| `invented.py`, `test_writer.py` | The invented worlds, and the writer's own test, which writes `invented_inputs.json` and the three `reference_invented_*.json` |
| `regenerate.sh`, `regen_check.py` | One seed's regeneration, and the bitwise check that then writes `provenance.json` and `SHA256SUMS` |
| `out/` | The writer's files; `sizing.json` and `sizing_invented.json` (the plants' margins); `run_times.json` (the sidecar the bitwise check excludes) |

## The method

**The state.** It holds:
- every row that a route moves, at its place;
- each chain's eight stage complexes, its hold and its pool's free machines;
- every cumulative counter of LAWS.md §6, and every heat class of §7;
- for the replaced slot, the current generation's own copy of each counter (zero at the founder's birth,
  recorded and restarted at the event);
- every membership class of R and R_s at every place it lives.

The classes follow LAWS.md §4: a class leaves a place at the summed gross loss rate K_q, crosses an
export at the forward rate k_E φ_E per cell molecule and returns at J⁻/n_o per node molecule. Each class
is integrated by its own law, never formed as a difference.

The event (LAWS.md §5) acts after the output at t_e:
- it records the rows, the chains, residues and hold removed, and G^out, G^in and G_rem;
- it records every class at cell_0 by label, then empties them and puts the supplied rows in `resyn`;
- it sets F = M;
- it records the departing generation's totals and restarts its counters at zero;
- from t_e the newcomer's rates apply.

**Precision.** NumPy's long double: x87 extended, 64-bit significand, ε = 1.08 × 10⁻¹⁹. Declared reals are
carried as their exact doubles. Copies convert as fl(copies × COPY_FMOL), and μ°_res = fl(μ°_R / L).

**Deviation form and restarts.**
- The stored state is the deviation from the run's start.
- Each solve restarts at every output time; every window bound and the event are output times. Within a
  segment the solver integrates the deviation from the segment's start.
- G − G(0) is formed row by row as Δ(μ° + ln c − 1) + n₀ log1p(Δ/n₀).

**The three solves.**

| Solve | Method | Order | Step |
| --- | --- | --- | --- |
| Primary | Gragg–Bulirsch–Stoer extrapolation (explicit): modified midpoint with Gragg's smoothing, step numbers 2, 4, …, 20, Aitken–Neville in h² | 20 | macro-step 5 s |
| Refined | The primary | 20 | 2.5 s |
| Second | Gauss–Legendre collocation (implicit), 8 stages, stage equations by fixed-point iteration | 16 | 5 s |

The Gauss–Legendre iteration runs to 8 ε of each component's scale. An iteration that stalls at
round-off, below 10⁶ times that, is accepted and counted in `method.counts`.

**The graded first step.** Each solve's first macro-step is graded geometrically down to 2⁻²⁴ of itself.
The node's R starts at the trace and fills within milliseconds, which puts a near-logarithmic
singularity just before t = 0 into every integrand that reads its potential. Without the grading,
G's identity closed only to about n₀·RT, about 10⁻¹² pJ, and that error depended on the step. With it,
the identity closes to round-off.

**Accuracy, per entry** (SPEC.md §7; reading 1, item 7).
- accuracy = 4 × max(|primary − refined|, |primary − second|) + |fl64(value) − value|. The safety
  factor is 4.
- Each solve is carried from its own state: from t = 0, from t_e for the generations' own counters, and
  from the pre-event state for the removal records.
- The float64 accuracy is rounded up.
- A survival ratio's accuracy is (acc_ts + r · acc_t2)/(alive_t2 − acc_t2), plus its own rounding.
- A count, a route-2 total or a summed loss is formed in each solve, and its accuracy is taken from
  those.

**Scales** (READOUTS.md §4) are formed from the published float64 values. For a generation's own counter,
the scale is the cumulative counter's (reading 1, item 6: `int_E@exp_a` for `int_E@exp_a/g<k>`).

## The readings

**The lead's rulings** (reading 1; amendment 1, items 8 and 10; the ruling on route 2's plants):
- `D rate0` publishes its route's two series, with empty `survival` and `route2` and its own checks
  (`deg_R_s` in `largest_y`).
- Route 2's plant entries are one per cohort and place (or total), named `route2/<cohort>@<place>`, at
  the ts of the largest planted distance, with g(ts) there under `grid_error`. The survival-ratio plant
  is `survival_ratio/<cohort>`. Every quantity SPEC.md §10 names is listed, zero distances included.
- The invented inputs are `out/invented_inputs.json`, and each invented file's `inputs_sha256` is that
  file's.
- `provenance.mpmath` is `"not used: stdlib decimal, 50 digits"`.
- Z and Zp at A's cell_0 are in G, G_out and G_in. K and Y declare no potential and are in none.
- The scale of `int_E@exp_a/g<k>` is that of `int_E@exp_a`.
- An entry's accuracy is the global error at the entry, as above.
- **Amendment 1, item 8 (Q13):** a C2-named quantity's planted distance, and its `time_s`, are taken over
  its stepped entries only. A quantity with none is listed with distance 0 and null `time_s`, `honest`,
  `planted` (and `grid_error`). Pd1's C1 quantities and Pa2's E3 labels keep their distance over every
  output. Each entry says which basis it uses in `distance_over`: `"stepped entries"`, `"every output"` or
  `"no stepped entry"`. Pd1's `int_D@deg_R_s`, a zero scale, has `scale` 0.0 and `relative_distance` null.
- **Amendment 1, item 10 (Q18):** SPEC.md §8's rule 10 includes every summed loss `int_D_row`, constant at
  t = 0, exactly zero there by structure.
- **Route 2's plants (Pc3, Pd3):** the honest value is the honest host form on the references' own
  counters, beside the plant's form on the same counters, so that the distance measures the plant's
  effect alone.

**The references' own readings** (the lead confirmed the first four):
- `rem_C`, `rem_W` and `rem_H` exist only for the replaced chain and release (LAWS.md §6).
- Pa3 moves the rows' records only; the hold's record stays at `resyn` (SPEC.md §10, "each row's").
- Every check's residual is absolute, in its own unit (fmol, pJ or moiety-fmol), except
  `membership_sum`'s, which is relative to the row (SPEC.md §9). The closed forms are absolute fmol.
- `largest_x_E` and `largest_y` are taken on the primary solve at every macro-step start and every
  output.

**The class check.** At every published entry of every run, real and invented:
- every `constant` entry that SPEC.md §8's rules give is exactly +0.0 in all three solves;
- every `stepped` entry is nonzero in the model;
- the writer stops with a finding on any exception.

## The plants (SPEC.md §10)

- **Label plants (Pa1, Pa2, Pc1, Pc2, Pc4).** Each changes labels only, so its classes are a second set
  integrated beside the honest one, on the same physical solution:
  - Pa1: `tx_a`'s hand-written schedule from `inputs.json`;
  - Pa2: each producer's derived schedule swapped with the other's, `tx_b`'s releases taking cell_0's
    names (switching at t_e);
  - Pc1: one net transfer J_E at the cell's shares;
  - Pc2: the backward part entering the cell at `resyn` (the node still loses it at its own shares);
  - Pc4: the node's re-synthesis entering `cell_0-g0-tx-win`.
- **World plants (Pd1, Pd5).** Each changes the laws, so each is its own world:
  - Pd1: `D rate0` with `deg_R_s` at 2⁻⁴⁰ s⁻¹;
  - Pd5: `deg_R_b`'s re-synthesis at `deg_R_a`'s affinity, its net move returning M2.
- **Plants formed from the honest solution (Pa3, Pa4, Pd4, Pd6):**
  - Pa3: every row's pre-event amount recorded at `cell_0-g1-tx_a`;
  - Pa4: g1's counters read cumulative from t = 0;
  - Pd4: `int_D@deg_R_a` in place of the summed loss;
  - Pd6: n_R(ts)/n_R(t2).
- **Route-2 plants (Pc3, Pd3).** Route 2's host form on the references' own counters, with β = 0 or with
  K = k_a. The honest value is the honest form on the same counters, and g(ts) is its grid error,
  |form on every output − form on the even ones|.

**Sizing** (CRITERIA.md §6.4, at §7's ceilings), on the distances above (stepped entries for C2):
- margin = relative distance / max(the expectation, κ ε S_h);
- the expectation is 10⁻⁸ for amounts and counters, 10⁻⁷ for labels and removal records by label, and
  10⁻⁶ for the ratio;
- Pa2's threshold is ρ_R = κ_R ε S_h;
- route 2's threshold is 3 g(ts)/s_y + κ_A ε S_h + 64 ε N_out, reported both as the best entry ratio and
  at the largest-distance entry;
- Pd1 is a C1 catch and is not sized.

The margins are in `out/sizing.json`; 10 passes.

## The writer's own test

`test_writer.py` writes `out/invented_inputs.json` and the three invented files. Then it checks:
- every class, list length, constant entry and judged accuracy;
- that every series kind, each of SPEC.md §8's rules 1 to 13 at a named entry, a structurally zero
  cohort with its undefined ratio, a constant ratio, and an entry of every plant are exercised;
- that the largest x_E and y lie below −1.5;
- that route 2's host form on the references' own counters meets the class targets (route 1) within its
  grid error, at every cohort, place and sample;
- that at one place with no export the form is the known-rate form.

**The invented worlds** keep each family's shape and replace every volume, rate, dwell, fraction, start,
window, event time, sample time and horizon. Each grid holds 61 outputs. Each world differs from its
registered family by a factor of at least 2 in at least one group of CRITERIA.md §9:

| World | Groups that differ by 2× or more |
| --- | --- |
| A | V_o/V_c (×3.0); k_I c_T M_pol τ (×2.85) |
| C | V_o/V_c (×2.2); \|a\| of the weak coupling (×2.2); k_I c_T M_pol τ (×7.1) |
| D | k_I c_T M_pol τ (×4.4) |

## Regeneration

```
regenerate.sh 11   out                           <python>   # own seed
regenerate.sh 29   <work folder>/regen/seed_29   <python>
regenerate.sh 1129 <work folder>/regen/seed_1129 <python>
python regen_check.py --canonical out --seed 11 --other <...>/seed_29:29 --other <...>/seed_1129:1129
```

- The script pins every BLAS to one thread.
- Each run records `sys.flags.hash_randomization` and a string's hash in `run_times.json`, to show that
  its seed took.
- Python must not be run with `-I` or `-E`, which ignore `PYTHONHASHSEED`.
- The files record the last commit that touched this folder outside `out/`, so committing `out/` does not
  change them.
- `SHA256SUMS` lists every file of `out/`. `run_times.json` and `provenance.json` are outside the bitwise
  check by design (run times, and the check's own record), so they differ on any fresh regeneration.
