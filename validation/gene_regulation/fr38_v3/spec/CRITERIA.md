# FR-38's third comparison: criteria, bands, plants and verdicts

**Fixed on 29 November 2026, before any reference exists** (D354; the lead's rulings on the plan's
questions). Every number here is a formula's constant fixed now, or a ceiling for an engine constant that
§7's dated note files before the judge's tag. None comes from a reference or from an engine run of these
worlds.
- "The reference" is the references agent's files (SPEC.md §11).
- "The engine" is `cells.operator.templated_polymerisation@1` with §9's release, amendment S's event part
  and amendment T's exports, beside `cells.operator.neutral_arrival_labels@1` and
  `cells.operator.scheduled_cell_replacement@1`, under `cells.model.resolved_pump_composite@1`, through the
  builder's exporter (TABLE.md), at the registration's frozen revision.
- The pair rule for constants is `validation/assembly_lineages_v2/agreement.py` (FR-47's, D323).

## 1. Runs and rungs

**The rungs.** Every judged and support run is made at 2, 1 and 0.5 s (4h, 2h and h, h = 0.5 s) and judged
at h. **The retry,** once, for inconclusive runs only: 1, 0.5 and 0.25 s with their support runs, judged at
0.25 s. S is the registered horizon over the rung's step.

| Family | Judged runs | Support runs | Plant runs (at h) |
| --- | --- | --- | --- |
| A | `A` | `A reordered`, `A unlabelled` (three rungs each); `A restart` (h) | `Pa1`, `Pa2`, `Pa3`, `Pa4`, `Pa5` |
| C | `C` | `C unlabelled` | `Pc1`, `Pc2`, `Pc4` |
| D | `D`, `D rate0` | `D unlabelled` | `Pd1`, `Pd5` |

- **Honest** means every run that is not a plant run (D417, reading 2): the judged runs, the support runs
  and any retry.
- **X2** (`cells.execution.step_doubled_energy@1`) is on every honest run at the cap 2 × 10⁻³, FR-8's and
  D414's value. **Plant runs carry no energy check** (D417, reading 1). `energy_check` is the one allowed
  difference between a plant's execution and its honest run's, and the judge checks both sides
  (D417, reading 3).
- **The restart.** Part 1 runs `A` at h from 0 to 9600 s and writes the checkpoint through snapshot files,
  with X2's run-level record. Part 2 loads it in a second process, on the same machine and snapshot with
  one thread, and runs to 12,000 s.
- **The retry re-makes a judged run with its support runs:** for `A`, `A reordered` and `A unlabelled` at
  1, 0.5 and 0.25 s, and `A restart` at 0.25 s, part 1 to 9600 s and part 2 from it, where E2 then compares
  against `A` at 0.25 s; for C and D, their twins at the three retry steps. The first triple's equalities
  at their own steps stay judged.
- Every run is registered by name in `inputs.json`. A run under any other name is refused.

## 2. The entry classes

| Class | What | Judged by |
| --- | --- | --- |
| `constant` | The reference's `constant` entries (SPEC.md §8) | C1 |
| `equal` | The engine-only equalities E1 to E4 (§3.5) | C1 bit for bit, and E3's labels within ρ_R |
| `derived` | The engine-only identities (§3.4) | C4 |
| `stepped` | Every other judged entry, against the reference | C2 and C3 |
| `spread` | None | A `spread` entry is refused |

No entry is excluded after a run, and no class changes after it. No ruling assigns a class: the judge
forms each class from SPEC.md §8's rules, never from the file, and refuses a file whose classes differ.

## 3. The criteria

### 3.0 C0, the first read

Before any engine run, and again at judgement:
- **The references.** The reader parses the three invented files first, then each reference file, by
  SPEC.md §11. It checks every unit; every class against SPEC.md §8's rules; the `inputs` block against
  `inputs.json`'s family block, value for value, and `inputs_sha256` against the sha256 of the bytes of
  `inputs.json` at the registration's revision; each scale against READOUTS.md §4's formula; every judged
  entry's accuracy ≤ 10⁻¹¹ s_y; and every check of SPEC.md §9, present by its name of SPEC.md §11.
  - **Why 10⁻¹¹:** the smallest honest relative tolerance this registration expects is 10⁻⁸ (§6.4), and
    e_ref must stay three decades below it, so that the reference never sets a band.
- **The table** (TABLE.md). Every pinned key with its type; each run's `inputs` against its role's echo of
  `inputs.json` (TABLE.md §3.1): reals to 10⁻¹² relative, integers, strings and booleans exactly, a declared
  zero as exactly zero; `events` against the registered replacements (family A: exactly one, cell_0 at
  6000 s from `T_a`, generation 1; none elsewhere), since the engine binds a second event on one slot
  (the builder's B17); `energy_check` (§1); `source` (TABLE.md §3); the output times; every readout that
  TABLE.md §4.1 lists for the run's role; and every number finite.
  - **Why 10⁻¹²:** a declared double read back through the engine's unit conversions (mM × V, copies ×
    COPY_FMOL) moves by at most a few units in the last place, near 10⁻¹⁵, and 10⁻¹² is a thousand times
    that. No registered plant changes a nonzero declared real at all: `Pd1` changes a declared zero, which
    the echo compares exactly.
- **It refuses on any fault, naming it,** and a refusal is never read as a gap. §4.1 says what a refusal can
  and cannot hide.

### 3.1 C1, constants

`agreement.judge_constant`, bit for bit, the sign of zero included, at every rung that runs. One wrong value
fails. C1 covers every `constant` entry, in judged and reported series alike.

### 3.2 C2, stepped entries against the reference

For readout r of run w, over its compared times (every output of a series; each sample time of `survival`
and `route2`):
- **The step differences:** d₁ = max_t |y_2h − y_h| and d₂ = max_t |y_4h − y_2h|.
- **The step estimate,** the larger of the two pairs: est = max( d₁ / (2^p − 1), d₂ / (2^p (2^p − 1)) ).
- **The rounding,** from the engine constants of §7: e_round = κ ε S_h s_y, with ε = 2⁻⁵², S_h the steps at
  h, s_y the readout's scale on the engine's own series (READOUTS.md §4), and κ = κ_A for amounts, books and
  counters, κ_L for labels, removal records by label and survival counts.
- **The tolerance:** τ_r = 3 est + e_ref + e_round, with 3 Roache's factor and e_ref the reference's stated
  accuracy (its largest over the compared times).
- **Pass:** max over the compared times of |y_h − y_ref| ≤ τ_r.

**The declared orders p:**

| Readouts | p | Why |
| --- | --- | --- |
| Amounts at every place, the holds, the occupancies (the engaged and free machines), every cumulative counter (the initiations, stage exits, completions, releases, each route's net loss, the summed losses and the exports' net transfers among them), their generations' own counters, the removal counters and the replacement records | 3 | The gene unit's own variables, at every place it writes (the node included), with no other writer: its three-stage update, as in FR-38 v2's arm A |
| The exports' one-way counters `int_E_fwd`, `int_E_bwd` | 3, by §7's note; 2 if the note is missing or refused | The builder's B8: each half-step's extents h (J₁ + J₂ + 4 J₃)/6 of every route's flux, the one-way parts among them, the same three-stage combination as the state (observed q from 2.99 to 3.06 on invented worlds). Where no note settles it, p falls back to 2 (the lead's ruling on F10) |
| Labels, removal records by label, survival counts | 2 | The share update's split (erratum C) |
| A survival ratio, through its counts | 2 | – |

**A survival readout.** The two counts form one C2 readout over t2 and the later samples, per cohort, with
tolerance τ. The ratio's tolerance is τ (1 + ratio_ref) / alive_t2, from the reference's ratio and its count
at t2: FR-38 v2's ratio_ref × (τ / alive_t2 + τ / alive_ts), written so that it stays defined where the count
at ts is zero. Where SPEC.md §8, rule 13, makes a count constant, C1 applies:
- **a count constant at t2:** both counts are +0.0 bit for bit, and the ratio is reported as undefined; a
  ratio of 0, NaN or infinity there fails;
- **a count constant at ts only:** that count is +0.0 bit for bit, and the ratio is +0.0 bit for bit.

Anywhere else a ratio reported as undefined fails.

**Route 2,** per cohort, place and total, at each sample time (LAWS.md §9):

    τ = 3 g(ts) + 3 est + e_ref + e_round,r2,    e_round,r2 = (κ_A ε S_h + 64 ε N_out) s_y

- g(ts) is the form's grid error, which the judge forms itself from the engine's records at h.
- est is the step estimate of the form computed on each rung's records, at the lowest p among the counters
  it reads.
- N_out is the number of outputs. **Why 64 ε N_out:** each interval's update forms a matrix exponential
  of at most three places with its inflow (scaling and squaring), and one product with the state. It
  rounds its result by at most 64 ε of s_y (an itemized count: 16 for the exponential's entries, 3 × 8 for
  the product and the inflow's sum, and 24 for the trapezoids and the rates' quotients), and the intervals'
  roundings add.
- C3 is reported for route 2, not judged.
- Where g(ts) cannot be formed, because the window holds no output to drop, the entry is refused
  (insufficient resolution), never passed. The registered grids hold 40 (A, w1 and w2), 60 (C) and 60 (D)
  outputs in each window, so this cannot occur there.

### 3.3 C3, the order

- Where d₁ and d₂ both exceed 10 e_round, the readout is resolved. Its observed order q = log₂(d₂ / d₁)
  must lie in [p − 0.5, 3.5], D271's window. Otherwise the run is inconclusive and takes the retry.
- **Why 10 e_round:** a difference within ten times the rounding term can be rounding alone, and the ratio
  of two such differences says nothing about the order (D271; FR-38 v2's C3).
- Where either difference is at most 10 e_round, q is reported, not judged.
- **The order is reported, not judged, for the sums over a chain's stages,** the engaged machines
  `E@<chain>`, the free machines `F@<pool>`, the stage exits `int_S@<chain>` and the initiations
  `int_J_I@<chain>` with their generations' counters, as it is for route 2 (the lead's ruling on F13, the
  narrower fix). Their C2 stays judged. **Why:** a sum over the stages can cancel its stages' errors, so its
  observed order can leave the window although each part converges, while its C2, formed from its own step
  differences, keeps its band. **This softens a fail:** an order outside the window in those four leaves no
  run inconclusive.

### 3.4 C4, the engine-only identities

Each at every output of every rung that runs (C4 closes at rounding at any step), with S that rung's steps,
FLOOR and κ_I from §7, and max|terms| the largest magnitude among the identity's terms at that output:
**|residual| ≤ FLOOR + κ_I ε S max|terms|,** except where a row says otherwise.

| Identity | Where |
| --- | --- |
| **The membership sum:** \|Σ_labels `label_<row>@q/<label>` − `n_<row>@q`\| ≤ (κ_M + N_ℓ + 1) ε `n_<row>@q` | every labelled row at every published place |
| **The removal records' sums:** \|Σ_labels `removed_<row>@cell_0/<label>` − `replaced_removed_<row>@cell_0`\| ≤ (κ_M + N_ℓ + 1) ε `replaced_removed_<row>@cell_0`, and the same for `removed_H@rel_a` against `rem_H@rel_a` | A |
| **The hold:** H(0) + `int_Q@<chain>` = H + Σ_f `int_Q@<release>/<f>` + `rem_H@<release>` | every release |
| **Each fate row at its cell:** n(t) = n(0) + `int_Q@<release>/<f>` − `int_D_row` − Σ_e `int_E@<e>` + Σ_events (supplied − removed) | R and R_s at every cell |
| **The node:** `n_R@<node>`(t) = `n_R@<node>`(0) + Σ_e (`int_E_fwd@<e>` − `int_E_bwd@<e>`) − `int_D@<node's route>` | A, C |
| **The export's parts**, an exporter self-check, not evidence: `int_E@<e>` = `int_E_fwd@<e>` − `int_E_bwd@<e>`. It holds by construction, since the exporter forms the net as that difference (TABLE.md §4), so it can test only the subtraction. It is checked and recorded, and counts in no verdict; the judge forms every net export it reads from the two one-way parts itself (the lead's ruling on R09) | every export |
| **The summed loss:** `int_D_row@<row>@<place>` = Σ_(r at place) `int_D@<r>` | every published row |
| **Per producer and generation** (§9.16 item 4, §9.17.3): H(t_b⁺) + A_g = H_g,end + Σ_f [n_f(t_end) − n_f(t_b⁺)] + Σ_f D_g,f + E_g. For a living generation t_end = t and H_g,end = H(t); for g0 of cell_0, t_end = t_e and H_g,end = `rem_H@rel_a`. A, D and E are the generation's own completions, net losses and net export: `<counter>/g<k>` in family A's cell_0, and the cumulative counters for a chain with one generation (`tx_b`, and families C and D). n_f(t_b⁺) is the start (t_b = 0) or the supplied amount (t_b = t_e), and H(t_e⁺) = 0 | every producer; A's g0 and g1 |
| **The machines:** `F@<pool>` + `E@<chain>` − M_pool = 0 | every pool |
| **The residues:** r `int_S@<chain>` = `W@<chain>` + L `int_Q@<chain>` + `rem_W@<chain>` | every chain |
| **The moieties:** each moiety's total over every row at every place, the transit and the holds changes only by Σ_rows weight × (supplied − removed) − residue weight × (`rem_W` + L `rem_H`) | every family |

**The two sums' bound, derived.** N_ℓ is the row's number of labels (eleven in A, four in C and D).
- **κ_M = 128 is a code fact:** the engine's declared share domain, `SHARE_ULPS`, the share-sum check
  |fl(Σ_ℓ s_ℓ) − 1| ≤ 128 ε that the engine applies at every step (the builder's B11; the lead's ruling on
  F07, which replaces N_ℓ/2). A bound below that domain could fail a run the engine itself accepts.
- The check reads the shares' sum as the engine rounds it, and that rounding adds at most (N_ℓ − 1) ε/2
  (the audit's fourth round, item 6): the true sum can depart from 1 by up to (κ_M + (N_ℓ − 1)/2) ε.
- Each label in the table is fl(n s_ℓ), one rounding of at most ε/2 of n s_ℓ: at most ε/2 of n in all.
- The judge sums the N_ℓ labels in binary64, left to right, in the order SPEC.md lists them (`resyn`,
  `pool0`, then each producer's labels in SPEC.md's order), which adds at most (N_ℓ − 1) ε/2 of n.
- So the worst residual is about (κ_M + N_ℓ − 1/2) ε n, to first order in ε, and the bound
  (κ_M + N_ℓ + 1) ε n holds it with 1.5 ε n of room: (129 + N_ℓ) ε n, 140 ε n in A and 133 ε n in C and D.
- **This bound is wider** than the registered κ_M ε n it replaced (the audit's F07), by the check's, the
  products' and the judge's sum's roundings and by the engine's whole declared domain, so that no state the
  engine accepts fails it.
- **Reported beside the verdict, not judged:** each residual against the derivation's expected bound,
  ((N_ℓ + 1)/2 + N_ℓ + 1) ε n, 18 ε n in A and 7.5 ε n in C and D, from the share update's arithmetic:
  (N_ℓ + 1) u per update with the reciprocal (§7's note keeps (N_ℓ + 1)/2 as that expectation; the lead's
  ruling on N02). A residual between this and the judged bound is reported, and fails nothing.

### 3.5 E1 to E4, the engine-only equalities

Each is bit for bit unless a row says otherwise, at every rung that both runs have, over the named series
only (and `checks` where a row names it). A difference in any other key of the table is flagged to the
checker and reported beside the verdict, and fails nothing by itself.

| Equality | Over |
| --- | --- |
| **E1, a labelled run and its unlabelled twin** (`A`, `C`, `D` with their twins) | **The physical series:** every series of the table but the labels and the removal records by label, that is rows at every place (the unpublished ones included), books, counters, generations' counters, removal counters, replacement records, heats, G and its event terms. And `checks`, the twin's being a bit-equal subset of its run's: both carry X2 |
| **E2, the restart** (`A restart` against `A` at h) | Every series its role carries (TABLE.md §4.1), the labels, removal records by label and generations' counters included: part 1's at every output to 9600 s, and part 2's from 9600 s to 12,000 s. And `checks` at the end, which rests on the checkpoint carrying X2's run-level record (the protocol's B18) |
| **E3, the reorder** (`A reordered` against `A`, by ID) | E1's physical series bit for bit. **This holds because family A has two exporters into `space_0`:** the node's R gains the exports' nets as a two-term sum, which commutes, and its loss is subtracted after it (the builder's B19). With three or more exporters into one node the sum's association would follow the declaration, and the node's rows would be equal only to rounding; no world here has three. Every label and removal record by label within ρ_R = κ_R ε S_h s_y, at each output, with s_y the label's scale: the compiled share update's arithmetic on reordered operands moves shares by rounding (the builder's round.json and B11). Not `checks`, whose ledgers sum over cells in declaration order |
| **E4, the zero-loss forms** (`D rate0` against `D`) | Every series of `D`, the labels included. The rate-0 route's own series are C1 entries (SPEC.md §8). Not `checks` |

### 3.6 Reported, not judged

- Per readout: the observed order; the effective factor 3 (2^q − 1)/(2^p − 1); the engine's error against the
  reference at 2h and at h, and their ratio; a saturation flag where that ratio is below 1.5 while the error
  at h exceeds 10 (e_ref + e_round).
- Route 1 (the labels) against route 2, within 3 g + erratum C's split bound.
- The stage complexes and the residues in transit, and every energy readout, with their gaps, tolerances
  as C2 would form them, and orders. **The energy identities** (LAWS.md §7: G's, and in family A the
  account across the event), with each residual over the bound 8 ε S (E + Σ the moving rows' G terms), E
  the bookings' magnitude: FR-38 v2's form, reported only, so its constant decides nothing.

### 3.7 Engine stops and refusals

TABLE.md §5 gives the kinds.
- **An honest run that the engine's own energy, material or charge check stops fails** (kind `check`),
  whatever it would have shown: the check's residual above its tolerance is the evidence. This includes
  X2's per-row cap and its whole-run conditions.
- **A domain refusal** (kind `domain`: x_E or a loss's y above −1, c above 1 M, a non-positive amount, or
  X2's refusal of a step at admission) leaves the run refused, and its control at best inconclusive.
  LAWS.md §10's bounds make one impossible; if one occurs, the diagnosis starts from that bound.
- **A definition or harness refusal** leaves the run refused.
- **A departing execution:** an honest run without X2, with another cap, or with an execution key that
  differs from its family's honest runs is refused, its readouts still judged and a fail standing, since it
  is still the registered world (D414: X2 changes no honest value).
- **The execution keys the builder sets** before the registration tag, among them the trace-storage cap
  `max_trace_bytes` or the windows path, are one per family: every execution key but the step is the same
  across a family's honest runs and its plants (whose one allowed difference is `energy_check`), and
  recorded in `definition` (the builder's reading in B13, confirmed here).
- **The trace cap covers the whole grid from the start** (the lead's ruling on R06, as corrected in the
  fourth round). The engine checks it once, at admission, against its estimate for the whole grid from
  t = 0: 8·[W·(S + 1 + N_out) + 4(S + 1)] + 80(S + 1) bytes, with W the definition's working size, S the
  step count and N_out the output count. So a family's one `max_trace_bytes` is at least that estimate at
  the retry's 0.25 s, **computed on the final registered definition before the registration tag, and
  recorded with its W.** A restart's part 2, A's reordered run and every retry need the family's full
  figure, and one key per family covers them all. A cap set for h alone would make the retry's runs
  departing executions, refused.
  - **Illustrative figures only,** from the builder's invented worlds at the registered timing, which hold
    for a registered definition only where its W is the same: A 5,589,095,792 bytes (W = 14,480, its bath
    layout; 6 GiB, 6,442,450,944 bytes, covers A in either bath layout); C 948,565,680 (W = 2,708, a gauge
    layout) or 1,111,661,808 (W = 3,176, B12's bath layout, the kind SPEC.md §3 registers); D 636,243,952
    (W = 2,040).
- **Family A's runs, the retry's included, run in a memory scope of at least 8 GB** (the lead's ruling on
  R06). The admission estimate is the engine's check of the trace cap, not a bound on a process's memory:
  on the builder's invented A world, the peak at h, 2,857,062,400 bytes (2.66 GiB), was above its estimate
  of 2,806,247,792, and the peak at 0.25 s, 3,212,124,160 (2.99 GiB), was 57 % of its estimate. The scope
  rests on those measured peaks: that world, at A's registered timing, under the covering cap with X2 on,
  completed inside `MemoryMax=8G` at both steps.
- No refused run is repeated at another step, and a refused run takes no retry.

## 4. Verdicts

### 4.1 A run

1. **Every entry that can be formed is judged.** An entry can be formed when the runs, rungs and
   quantities it reads are present and not refused. A stepped entry needs its three rungs; C1, C4 and E
   entries are judged at the rungs that ran.
2. **If any judged entry fails, the run fails** (a C1, C4 or E entry; a C2 entry whose readout's order is
   inside its window or unresolved), whatever else of it, or of its support runs, is refused or missing. A
   stop by an engine check fails it (§3.7).
3. **With no failing entry, a run any of whose rungs is refused or missing is refused.** A C0 refusal of a
   rung's entry is a refusal of that rung, and that entry's numbers are not read, so it forms no judged
   entry at that rung. That is the one place a fail can sit unseen behind a refusal; the checker sees the
   refusal and its cause (FR-38 v2's amendment 6, §1). "Its numbers are not read" applies to C0 refusals
   alone. **A table refused for its `SHA256SUMS`** (TABLE.md §1) is not a C0 refusal: its entries are judged
   and reported, a fail among them stands, and the refusal caps the verdict (the lead's ruling on R07).
   Every other refusal leaves the run's formed entries judged, and a fail among them stands.
4. **Otherwise it is inconclusive** if any readout whose order C3 judges (§3.3) is resolved outside its
   window. Its estimate is then not trusted, and it takes the retry.
5. **Otherwise it passes.**

- **A support run's verdict** (`A reordered`, `A unlabelled`, `A restart`, `C unlabelled`, `D unlabelled`)
  is decided by its own entries: its equality with its judged run (E1, E2 or E3), its C4 identities, and
  the C1 entries of SPEC.md §8 that its series carry. It is never compared with the reference. It passes
  when they all pass, fails when one fails, and is refused when its rungs are, by item 3. It cannot be
  inconclusive: it carries no order.
- **A support run** that is refused or missing leaves its control at best inconclusive, and an equality
  with it is formed only when both runs are present. It does not refuse the judged run.
- **`D rate0` is a judged run:** every series it shares with `D` is compared with the reference's `D` run,
  by name, and its rate-0 route's own two series with the reference's `D rate0` entry (SPEC.md §5).
- **The retry** replaces the first triple's outcome for each run it re-makes: a fail there fails, and an
  inconclusive retry leaves the run inconclusive.

### 4.2 The three controls

| Control | Its runs | Its plants |
| --- | --- | --- |
| (a), producers reordered and replaced | `A`, `A reordered`, `A unlabelled`, `A restart` | `Pa1` to `Pa5` |
| (c), the same molecule leaving and returning | `C`, `C unlabelled` | `Pc1` to `Pc4` |
| (d), zero loss, two routes, a constant stock | `D`, `D rate0`, `D unlabelled` | `Pd1` to `Pd6` |

- **Controls (a) and (c)** each pass when every one of their runs passes and every one of their plants is
  caught; fail when any run fails or any scorable plant is not caught; and are inconclusive otherwise.
- **Control (d)** carries three sub-controls (the lead's ruling Q7 (a)), each judged and reported apart:

| Sub-control | Its readouts | Its plants |
| --- | --- | --- |
| Zero loss | R_s: its row, classes, summed loss, survival and route 2, in `D` and `D rate0`; the rate-0 route's series; E4 | `Pd1`, `Pd2` |
| Two loss routes | R: its row, both routes' counters, its summed loss, its classes and its cohort's route 2; M and M2 | `Pd3`, `Pd4`, `Pd5` |
| A constant stock | R and `H@rel` as amounts; R's window class and its survival | `Pd6` |

  - Every other judged entry of family D (N, Pi, the machines, the chain's and the release's counters, the
    C1 entries of its reported series, C4's identities, and E1) counts for all three. A readout listed under
    two counts for both.
  - A sub-control passes when every judged entry it counts passes and its plants are caught; fails when one
    fails or a scorable plant is not caught; and is inconclusive otherwise.
  - (d) passes when all three pass, fails when any fails, and is inconclusive otherwise.

### 4.3 FR-38 v3

**One verdict** (the lead's ruling Q8 (a)), with each control's verdict reported beside it:
- **passes** when (a), (c) and (d) pass;
- **fails** when any of them fails;
- **is inconclusive** otherwise.

It is recorded beside D381's verdict, never in its place.

## 5. What a miss in a synthetic world means, stated before any run

Families C and D declare residue potentials outside the sheet's §3.3 range (−10.9 and −11.4), and C a weakly
driven export. They exist for numerical discrimination and claim no biology: only there are the loss
routes' re-synthesis and the export's return large enough to show the defects their plants name.
- **A fail in C or D fails FR-38 v3 as registered,** exactly as a fail in A would. Neither is exempt, and
  neither is dropped, rescaled or re-potentialed after a run.
- **What a fail would mean:** the engine's treatment departs from the sheet's laws where re-synthesis is
  about a tenth of the gross loss, or where the export's backward part is about a tenth of its forward
  part, or the reference's treatment does. That covers the one-way parts, the label owner's following of
  them across places, the share update with large returning and base-labelled arrivals, and several routes'
  affinities. The code path is the same at every potential: at the sheet's own state such a defect would be
  scaled by e^(y) or e^(x_E), invisible there, not absent.
- **What it would not mean:** anything about biology, or a failure at the sheet's own potentials, which A
  judges on its own.
- **What follows a fail:** a labelled, non-blind diagnosis, by someone other than this registration's
  author, the judge and the checker. It states which side the miss lies on, and the miss's size scaled to the
  sheet's own state, before the user decides anything about FR-38's use. The verdict stands as scored.
- **An inconclusive C or D** leaves FR-38 v3 inconclusive after the retry.

## 6. The plants

### 6.1 The plants and their named checks

| Plant | Mechanism | Kind | Must be caught in | By |
| --- | --- | --- | --- | --- |
| `Pa1` | **The producer label never switches at the replacement:** `tx_a` is declared without `producer`; R and R_s list by hand the eight labels not derived for `tx_b` (`resyn`, `pool0`, the six `cell_0-g*-tx_a*`), the label owner derives `tx_b`'s three, and `tx_a`'s source schedule, hand-written on R, names g0's labels throughout (its own, then `-w1` in w1, `-w2` in w2) and never g1's. The same eleven names, in the honest run's order (the builder's B6). That schedule labels the chain's releases into R and R_s alike: a release takes its chain's own source label, declared on the durable row R, whose labels the short-lived row shares; the label in force applies only to re-synthesis and supplied rows (the builder's R02) | world data | `A` | C2 on the labels of R and R_s |
| `Pa2` | **Generations keyed by position, not by ID:** the label owner pairs each producer's derived schedule with the chains in declaration order, so in the reordered run each chain's releases take the other cell's labels | in-process patch, on `A reordered` | `A reordered` | E3 on the labels |
| `Pa3` | **The removal booked to the newcomer:** the label owner records each departing row's whole pre-event amount at `cell_0-g1-tx_a` | in-process patch | `A` | C2 on `removed_<row>@cell_0/<label>` |
| `Pa4` | **The newcomer's birth values ignored:** the operator's event part leaves each counter's birth value at the founder's, so g1's own counters read cumulative from t = 0 | in-process patch | `A` | C2 on `<counter>/g1` |
| `Pa5` | **The restart drops the applied-replacement state:** on loading the checkpoint, the record of replacements applied per slot and the counters' birth values are reset to their values before any event | in-process patch, at its part 2's load | `A restart`'s form, part 2 | E2 on part 2's series, from 9600 s |
| `Pc1` | **The export reported as one net transfer with the cell's shares** (erratum H, item 3 (b), as first tagged) | in-process patch | `C` | C2 on the labels at both places |
| `Pc2` | **The return booked as new:** the backward part enters the cell at the species' label in force, `resyn`, its node shares dropped | in-process patch | `C` | C2 on the labels at both places |
| `Pc3` | **Route 2 without the return:** LAWS.md §9's form with every β = 0 | host form, the judge's | `C` | C2 on `route2` |
| `Pc4` | **The node's re-synthesis at the window's label:** the outside degradation's re-synthesis enters at `cell_0-g0-tx-win`, not `resyn` | in-process patch | `C` | C2 on the labels at space_0 |
| `Pd1` | **A tiny leak on the zero-loss row:** `D rate0` with `deg_R_s` at 2⁻⁴⁰ s⁻¹. **Why 2⁻⁴⁰:** an exact double, so the planted rate carries no rounding. Its catch stands on C1, its named check, which any nonzero rate breaks at the structural zeros, so it needs no sizing. Its size, about 10⁻⁸ of R_s over the horizon (2⁻⁴⁰ × 9600 s), follows FR-38 v2's P2 (p = 1 − 2⁻³⁰): a leak meant to show only where an exact zero is registered | world data | `D rate0` | C1 on `int_D@deg_R_s`, `H_deg@deg_R_s` and `label_R_s@cell_0/resyn` |
| `Pd2` | **The exporter omits the zero-loss row's loss series:** a copy of `D`'s honest entry at h without `int_D_row@R_s@cell_0` | record, the judge's | `D` | C0: the missing series is named |
| `Pd3` | **Route 2 at one route's rate:** the form for `tx/g0/win/durable` with K = k_a | host form | `D` | C2 on `route2` |
| `Pd4` | **The exporter sums one route:** a copy of `D`'s entry at h with `int_D_row@R@cell_0` replaced by `int_D@deg_R_a` | record | `D` | C2 on `int_D_row@R@cell_0`, and C4's summed loss |
| `Pd5` | **The second route's re-synthesis at the first route's affinity:** `deg_R_b`'s backward part k_b n e^(y_a), its net move returning M2 | in-process patch | `D` | C2 on `n_R@cell_0`, `n_M2@cell_0`, R's labels and `int_D@deg_R_b` |
| `Pd6` | **Survival read from the stock:** n_R(ts) / n_R(t2) for `tx/g0/win/durable` | host form | `D` | C2 on the survival ratio |

**Negative controls.** `Pa1`, `Pa2`, `Pa3`, `Pa4`, `Pc1`, `Pc2` and `Pc4` act on labels or counters only, so
each one's physical series (E1's series, less the generations' counters for `Pa4`) must equal its honest
run's bit for bit. **`Pa5`'s part 1,** which runs before its patch acts, must equal `A`'s every series at
every output to 9600 s bit for bit: a departure there is no catch, and makes `Pa5` unscorable. Not `checks`: a plant run carries no X2 and its honest run does, so their energy ledgers
differ by design (D414 measured that X2 changes no honest value). A plant whose negative control fails is
unscorable: its patch did more than its registered change.

### 6.2 How they run

- **World-data plants and in-process patches** run in their own process, from the registration's snapshot,
  at h only, with no energy check.
- **`Pa5` runs its own two parts,** neither with an energy check: its part 1 is `A restart`'s part 1 with no
  X2, and writes a checkpoint that so carries no X2 record; its part 2 loads that checkpoint with the patch
  and runs to 12,000 s. It never loads the honest checkpoint, which carries X2's record (the builder's
  B18), so no question of loading that record without X2 arises. Its part 1 is its negative control
  (§6.1), and its catch is E2 on part 2's series alone, from 9600 s, against `A` at h, never `checks`: a
  plant run carries no X2 and `A` does (the lead's ruling on F02).
- **Patches** live under `validation/gene_regulation/fr38_v3/plants/`, never in `src/`, each named in its
  run's `host_patch` with its target and its change. The non-builder reviewer checks each against `src/`
  before the registration tag.
- **Host-form and record plants** are formed by the judge from the honest records at h, by this folder's
  definitions. A table entry under one of their names (`Pc3`, `Pd2`, `Pd3`, `Pd4`, `Pd6`, `inputs.json`'s
  `judge_plants`) is ignored and recorded, and refuses nothing; an entry under any other name that
  `inputs.json` does not register is refused (TABLE.md §2).
- **A plant's definition** equals its honest run's except its registered change (`inputs.json`'s runs);
  otherwise C0 refuses it, and it is unscorable.

### 6.3 Scoring

- **A plant is caught only by its named check:** when that criterion fails at a compared entry of its
  must-catch run.
  - **A C2 catch, with one step:** the plant's value at h against y_ref, |y_plant,h − y_ref| > τ_h, with
    τ_h the honest run's tolerance for that readout at h. It counts only at an entry where the honest
    run's own entry at h passes, |y_h − y_ref| ≤ τ_h (the lead's ruling on R01), and only where τ_h is at
    most the reference's planted distance for that run and quantity (SPEC.md §10). Without the first
    condition, a plant that changes nothing would be caught wherever its honest entry is itself
    inconclusive.
  - **An E3 catch (`Pa2`):** a label of the planted reordered run departs from `A`'s by more than ρ_R at
    some output. Its sizing is the references' planted distance for that label against ρ_R at §7's
    ceiling.
  - **C1, C0 and E2 catches** need no sizing: any departure catches.
- **The honest tolerance** is the honest run's first triple's at h, the plant's own step, never the
  retry's, even where the honest entry owed one. With R01's condition, a plant that changes nothing is
  never caught: it is caught only where its honest entry passes at that same τ_h. **This makes a catch
  harder** than the retry's τ would (the audit's F05): a plant is scored at its own step's band.
- **A plant whose honest run is refused** is unscorable.
- **A plant with no scorable entry is unscorable** (the lead's ruling on N01): where none of its named
  readouts has an entry at which its honest run passes at h, R01 leaves it no entry that can catch it. It
  is then neither caught nor "not caught", and its control is at best inconclusive: the cause is the honest
  first triple's inconclusive estimate, not the plant. **This softens a fail:** such a plant no longer
  fails its control as "not caught".
  - **N01 governs FR-47's rule** (the lead's ruling in the fourth round): where a plant has no
    honest-passing entry and also an honest τ_h above its planted distance, it is unscorable, since that
    τ_h comes from an untrusted estimate. **This softens a fail** in that case, against a reading that
    applied FR-47's rule first.
  - **A known limit:** the trigger is all or nothing. A plant whose effect lies only at honest-inconclusive
    entries, while other entries of its named readouts pass, stays "not caught": for example `Pa1`, whose
    effect starts at t_e, if the honest first triple is inconclusive only after the event; a must-catch
    plant's control then fails. Closing the limit exactly would need per-entry planted distances, which
    SPEC.md §10 does not publish (the audit's fourth round).
- **A plant run that the engine refuses,** by its books, its checks or its domain, is **unscorable:**
  neither caught nor "not caught", and FR-38 v3 is then at best inconclusive. It never counts as caught by
  the refusal (the third lesson the lead carried over; D414). The plant smoke (§9) exists to prevent it.
- **A plant run with an energy check** is unscorable.
- **If an honest tolerance exceeds a must-catch plant's distance** after the runs, that plant is not caught,
  and its control fails (FR-47's rule), unless N01 above makes it unscorable.
- An unscorable plant leaves its control at best inconclusive, and never fails it by itself.

### 6.4 Sizing, before the registration tag

- **The references size every plant of SPEC.md §10** from their own model.
- **The rule:** a must-catch plant's relative distance, |planted − honest| / s_y at its largest, must be at
  least 10 times the honest relative tolerance expected for the readout that catches it, and at least 10
  times its rounding term at §7's ceilings.
- **The expectations** (stated now, for sizing only), each with its reason:
  - amounts, holds, counters, generations' counters and removal counters 10⁻⁸, and labels, removal records
    by label and survival counts 10⁻⁷: ten times FR-38 v2's arm-A probe at the same h (10⁻⁹ and 2 × 10⁻⁸,
    its protocol's disclosures), for the new shapes;
  - **route 2:** 3 g(ts) at each entry, the form's grid error on the references' own counters (SPEC.md §10),
    plus the rounding at §7's ceilings: its band's largest term, taken from the form itself (the lead's
    ruling on F08);
  - a survival ratio 10⁻⁶: the counts' 10⁻⁷ through τ (1 + ratio)/alive_t2, with alive_t2 above a tenth
    of its scale.
- **A plant below its 10×** is enlarged or replaced by a dated amendment before the registration tag, with
  the reason, never after a run.

## 7. The engine constants: a dated route

The bands' engine parts name constants that only the engine's code fixes. The judge holds them as
symbols, because it is written before the code.

| Symbol | What it bounds | Ceiling, fixed now |
| --- | --- | --- |
| κ_A | the roundings an amount, a book or a counter takes per step | 64 |
| κ_L | the same for a label (a share times an amount) and a removal record by label | 64 |
| κ_M | the shares' declared domain, the share-sum check \|fl(Σ s) − 1\| ≤ κ_M ε the engine applies at every step | 256 |
| κ_I, FLOOR | the identities: the operator's ledger floor and its roundings per step | 64; 10⁻²⁰ fmol |
| κ_R | a label's departure under reordering, per step | 64 |
| p of `int_E_fwd`, `int_E_bwd` | the scheme that books the one-way export counters (§3.2) | –; 2 where no note settles it |

**The filed values** are in `spec/ENGINE-CONSTANTS-2026-11-29.json`, from the builder's derivation of 29
November on main 95e1f4c2 (B11): κ_A 4, κ_L 5, κ_M 128 (`SHARE_ULPS`, the code's declared domain; the
lead's ruling on F07), κ_I 8, FLOOR 10⁻²² fmol (`FLOOR_FMOL`), κ_R 7, and p = 3 for the one-way counters.
Each lies within its ceiling. The note keeps the share update's arithmetic, (N_ℓ + 1)/2, as κ_M's expected
value for §3.4's report. The non-builder reviewer confirms them against `src/` before the judge's tag,
`SHARE_ULPS` = 128 among them; a value that review changes is a new dated note.

**The ceilings' reasons,** fixed now from the laws' structure, not from the code:
- **64 per step** (κ_A, κ_L, κ_I, κ_R): a step takes two half-steps of the gene unit's three-stage update.
  A fate row receives at most six routes' increments per stage here (its release, two losses, the export's
  two parts and an event), so at most 2 × 3 × 6 = 36 additions; the share update adds at most 4 roundings
  per half-step, 8 in all; 44, rounded up to the next power of two. FR-38 v2's 8 carried no derivation.
- **κ_M ≤ 256:** twice FR-38 v2's shares' domain of 128 ε.
- **FLOOR ≤ 10⁻²⁰ fmol:** a hundred times FR-38 v2's ledger floor of 10⁻²² fmol, and still below 10⁻¹¹ of
  one copy (1.66 × 10⁻⁹ fmol), the smallest amount any identity here books.

- **The builder derives each value from its code,** never from a registered world and never by a fit, with
  the scheme each counts. A filed value that an honest run can exceed is not allowed (the lead's ruling on
  F07): κ_M is the domain the engine declares and checks, never a tighter value. The author files them in a
  dated note, `spec/ENGINE-CONSTANTS-<date>.json`, with the derivation, before the judge's tag. The
  non-builder reviewer confirms them against `src/`, and the checker against the registered snapshot.
- **The derivation reads the registered inputs' declared rates** (each readout's half-step move g at h),
  besides the code, and never steps a world (the lead's ruling on N03). A changed input forces a
  re-derivation, filed as a new dated note.
- **The filed value is the derivation's,** never raised toward a ceiling. A value above its ceiling stops
  the registration until a dated amendment re-derives the band, before the tag.
- **Every plant margin is formed at the ceilings,** so no margin rests on the filed values.
- **A note missing or refused** leaves every entry formed at the ceilings, a fail standing, and FR-38 v3 at
  best inconclusive.
- **After a registered run nothing changes.**

## 8. The judge's self-tests

Each criterion and sub-rule has a self-test with its stated outcome, written before the judge's tag:
1. **C0:** a wrong unit; a class against SPEC.md §8; a stated scale that departs from READOUTS.md §4's
   formula; an echo off by 10⁻¹¹ relative; an integer echoed as a real at an integer-typed key (TABLE.md
   §3.1); a missing output, run, readout or check; a readout its role does not carry, absent, and not
   refused (an unlabelled twin without labels); a non-finite value; an accuracy above its requirement;
   `source` lacking a key, of another type at one, or with `checkout_dirty` true; a table whose hash departs
   from `SHA256SUMS`, and an absent `SHA256SUMS`; a format sample's table; an unregistered run name: each
   refused and named. An entry under a judge plant's name is ignored and recorded, not refused.
2. **C1:** +0.0 written −0.0 fails; one unit in the last place fails.
3. **C2:** an entry at τ passes and at 1.01 τ fails, with est from either pair.
4. **C3:** orders of p − 0.6 and 3.6 are inconclusive, p − 0.4 and 3.4 pass, and a difference at 10 e_round
   leaves the order unresolved and reported; an order of 3.6 in `F@<pool>` or `int_S@<chain>` is reported
   and leaves the run conclusive, while their C2 is still judged.
5. **The retry:** an inconclusive run that passes, fails or stays inconclusive at the retry.
6. **Survival:** an undefined ratio at an active cohort fails; 0, NaN or infinity where the count at t2 is
   constant fails, and undefined there passes; where only the count at ts is constant, +0.0 passes and any
   other ratio fails; the ratio's tolerance stays finite at a zero count at ts.
7. **Route 2:** at K = 0 it is the window's release sum; at one place without export it equals the
   known-rate form; a zero cohort (increments all 0) is +0.0 by rule; the coarse grid keeps every even-index
   output; a readout at ts = t_e reads the state before the removal; an entry at its τ passes and at 1.01 τ
   fails; a window with no output to drop is refused for insufficient resolution.
8. **C4:** each identity with a residual at twice its bound fails, at half passes; the export's parts
   identity, which counts in no verdict (R09), is recorded at twice its bound and fails nothing.
9. **E1 to E4:** one unit in the last place in a named physical series fails; a twin's `checks` one unit
   off fails E1, and a resumed run's fails E2; an E3 or E4 `checks` difference, and a difference in a
   recorded-only key, are flagged and fail nothing; an E3 label at ρ_R passes and at 2 ρ_R fails.
10. **Refusals:** a failing entry beside a refused rung fails the run; a refused support run leaves its
    control inconclusive; an honest run stopped by a check fails; a domain refusal refuses; a departing
    execution is refused with its fail standing.
11. **Plants:** a plant run with an energy check, a definition differing beyond its change, a refused plant
    run, a refused honest run and a failed negative control are each unscorable; a planted distance below
    the honest tolerance, at a plant with an honest-passing entry, is not caught; a C0-named missing series catches `Pd2`; a plant whose honest entry
    owed a retry is scored with the first triple's τ at h; **a plant identical to its honest run is not
    caught, also at an entry where the honest entry is itself over τ_h with its order outside the window
    (R01)**; `Pa2`'s E3 catch fires on one label beyond ρ_R; `Pa5` with equal series and differing `checks`
    is not caught, and `Pa5` whose part 1 departs is unscorable.
12. **Verdicts:** each sub-control of (d), each control, and FR-38 v3's aggregation.
13. **The audit's second round:** C0 refuses an entry whose `events` hold a second event, a moved time or
    none in family A, or any event elsewhere; a series value written as a JSON integer is a format fault,
    and −0.0 written `-0.0` reads back as −0.0; a reference whose `inputs_sha256` departs is refused; each
    role's designed echo difference passes (a twin with `labels` null and no `windows`, `D` without
    `deg_R_s`, `D rate0` with it, the restart's part 1 ending at 9600 s, `Pa1`'s and `Pd1`'s changes), and
    the same difference
    elsewhere is refused; a real-typed echo key holding a JSON integer passes; `D rate0`'s shared series
    are scored against the reference's `D` by name and its route's two against its own; a table refused
    for its `SHA256SUMS` keeps its entries judged and caps the verdict.
14. **The audit's third round:** a membership residual between the reported and the judged bounds is
    reported and fails nothing; a label series written at a held bath is recorded only (R05); an
    unregistered run name caps its family at "at best inconclusive" (R08); and a plant whose every named
    readout is honest-inconclusive at h is unscorable, its control at best inconclusive, never "not caught"
    (N01).
15. **The audit's fourth round, N01's boundary:** a plant with exactly one honest-passing entry, not caught
    there, is "not caught", whatever it does at its honest-inconclusive entries, and a must-catch plant's
    control then fails; and a plant with no honest-passing entry whose honest τ_h exceeds its planted
    distance is unscorable, N01 governing FR-47's rule.

## 9. The first-run rule, the smokes and the rehearsal

- **A registered world first runs in the registered run itself** (FR-45's rule, D406). No role steps a
  registered world on the engine before it. A parse of a registered declaration, with no step taken, is not
  a run.
- **Invented worlds** (development, the smokes, the format sample and the rehearsal) differ from each
  registered world by a factor of at least 2 in at least one of these groups: k_E / k_f, k_o / k_f,
  V_o / V_c, τ k_f, |a| of a weak coupling, (t2 − t1) k_f, t_e k_f and k_I c_T M_pol τ.
- **The step smoke.** Before the judge's tag, the builder runs invented worlds of each family's shape at
  every registered step (2, 1, 0.5 and 0.25 s), each at its family's registered horizon, with X2 on at the
  cap and the family's execution keys, so that no step, stage or X2 admission is refused at registration.
  A refusal found is changed by a dated commit before the tag. **Stricter** than the builder's first smoke,
  which ran at shorter horizons (B13).
- **The plant smoke.** Before the registration tag, every plant run (world data and patch), `Pa5`'s part 1
  among them, on an invented world of its family's shape, with no energy check. It must complete, refused by
  nothing, and its named check must see a difference beyond the invented honest tolerance (for C1 and E2
  catches, any difference).
  A plant that fails its smoke is enlarged or replaced by a dated amendment before the tag.
- **The rehearsal.** The builder runs the references' invented worlds through the exporter, and the judge
  scores the tables end to end against the invented references: every class, honest and planted. An honest
  miss is a defect to fix before the tag, or a band to correct by a dated amendment, re-derived and
  disclosed.
