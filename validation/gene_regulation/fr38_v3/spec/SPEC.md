# FR-38's third comparison: the worlds, and what the references compute

Read `README.md`'s rules first. `inputs.json` governs every number; the tables below repeat them for
reading. No result appears in this folder.

## 0. Units, constants and conventions

| Quantity | Unit |
| --- | --- |
| An amount (`starts.<place>.<row>.fmol`), a counter, a class, a record | fmol. Copies never appear in your output |
| A count in copies (pools, template copies, the hold's start, the copies a start was formed from) | copies: 1 copy = COPY_FMOL fmol, the double `1.6605390671738468e-09` (fl(10¹⁵ / fl(N_A))) |
| A concentration | mM. In a 1 pL place, 1 mM is 1 fmol |
| A volume | pL |
| A time, the dwell τ | s |
| A first-order rate, k_E | s⁻¹ |
| Initiation k_I | mM⁻¹ s⁻¹ |
| A potential (`standard_mu_RT`) | μ°/RT at c° = 1000 mM |
| An energy | pJ, with 1 kJ/mol × 1 fmol = 1 pJ |

**Constants.** N_A = 6.02214076 × 10²³ mol⁻¹ and k_B = 1.380649 × 10⁻²³ J K⁻¹, exact (SI 2019);
R = fl(N_A k_B); T = 310.15 K; RT = fl(R T)/1000 kJ/mol, the double in `inputs.json`.

**Declared reals.**
- Each is a decimal literal or a stated expression such as 1/5000. `inputs.json` gives each rate's
  double as `value` and its expression as `stated`.
- Both sides use the nearest double. The engine receives exactly that double, so you may carry its exact
  value.
- **Every start is declared in fmol,** as `inputs.json`'s literal. Its source (copies or mM) is given
  beside it; the literal governs. A hold's start, a pool's machines and a template's copies are declared
  in copies, and convert as copies × COPY_FMOL in doubles. You may carry exact decimals there: the
  engine's double path differs by at most a few units in the last place, far below every requirement.
- **The trace** is 1.0 × 10⁻¹² mM: the start of every row at every place that `inputs.json` gives no
  other value. No start is zero.

**Names.** Places are cells `cell_0`, `cell_1`, the finite node `space_0`, and in every family the held
bath `bath_0`. A place-qualified quantity is written `<name>@<place>` (READOUTS.md).

**The grid rule.** Every window bound, event, restart, sample and output time is a multiple of the
coarsest step of every rung, the retry's included (2 s). Every t1, t2, t_e and ts is an output of even
index.

## 1. Common to every world

**The background.** K (+1) and Y (−1) at 150 mM at every place. Nothing is charged or moved electrically:
every other row is neutral, and every patch has area 2.0 × 10⁻¹⁰ m² and every permeability 0, so no
solute crosses a membrane. Volumes are fixed.

**The neutral rows,** with their potentials and moieties:

| Row | μ°/RT at 1 M | Moieties |
| --- | --- | --- |
| N (the NTP lump) | 23.8 | phosphorus 3, nucleoside 1 |
| M (the NMP lump) | 0.0 | phosphorus 1, nucleoside 1 |
| Pi | 0.0 | phosphorus 1 |
| R (the durable fate), R_s (the short-lived fate) | L × μ°_res, by family (below) | phosphorus L, nucleoside L |
| Z, Zp (the weak coupling's rows; families A and C) | Z 0.0; Zp by family | zeta 1 |
| M2 (family D's second monomer) | −0.8 | phosphorus 1, nucleoside 1 |

- **The residue potential** μ°_res, by family: A 7.6 (inside the sheet's §3.3 range: it reads as
  E_pd = −7.6 RT); C −10.9 and D −11.4, declared synthetic values outside that range. The fate rows'
  potentials are the exact decimals L × μ°_res: 8208.0 (A), −11772.0 (C) and −12312.0 (D).
- **μ°_N = 23.8** reads as E_rc/RT + 2 μ°_ATP within the sheet's ranges. No ATP, ADP or translation row
  is present.

**The chain constants,** in every chain: L = 1080 residues, m = 8 stages (r = 135), speed v = 45 nt/s;
each stage exit draws N (one per residue) and releases Pi (two per residue); N's saturation constant
0.03 mM; product R; a §9 release with fates durable R and short-lived R_s, marked at release.

**The labels,** on R and R_s in every labelled run:
- declared labels `resyn` (the base, and the species' label in force from t = 0 throughout) and
  `pool0`;
- initial shares `pool0` 1.0 at every cell and finite node, and none at a held bath, where the engine
  refuses them (the builder's B5);
- each chain is a derived producer (§9.20.1, option (a)) with the family's windows. The label owner
  derives `<cell>-g<g>-<chain>` and `<cell>-g<g>-<chain>-<w>` for every generation g and window w.

## 2. Family A: two producers, one replaced, one shared node (control (a))

**Places.** `cell_0` (1.25 pL), `cell_1` (0.75 pL), the finite node `space_0` (2.5 pL), and the held bath
`bath_0` (2.0 pL). `patch_0` joins cell_0 to space_0, and `patch_1` joins cell_1 to space_0: the exports'
patches. `patch_b0` and `patch_b1` join cell_0 and cell_1 to bath_0, at zero permeability like every patch,
because the field's closure needs a held node in the replaced cell's capacitor component (the builder's
B12). No route reaches the bath; its rows are K and Y at 150 mM and every other row at the trace.

**Starts** (every other row at every place is at the trace):

| Row | cell_0 | cell_1 | space_0 |
| --- | --- | --- | --- |
| N, M, Pi | 1.6, 0.08, 4.0 mM | 1.6, 0.08, 4.0 mM | trace |
| R, R_s | 25, 12 copies | 40, 18 copies | trace |
| Z, Zp | trace | 1.0, 1.0 mM | trace |

**Potentials.** μ°_res = 7.6; Zp −10.0 (so cell_1's weak coupling has a = −10.0 at its start).

**The producers:**

| | `tx_a`, in cell_0 | `tx_b`, in cell_1 |
| --- | --- | --- |
| Pool | `pol_a`, 8000 copies | `pol_b`, 12,000 copies |
| Template | 1 copy | 2 copies |
| k_I | 2600 (newcomer 3900) | 900 |
| Release | `rel_a`: τ 2000 s, machine `held`, p = 0.62, H(0) 90 copies | `rel_b`: τ 3000 s, machine `returned`, p = 0.4, H(0) 60 copies |
| Loss of R | `deg_R_a`, 1/5000 (newcomer 1/3500), to M | `deg_R_b`, 1/6000, to M |
| Loss of R_s | `deg_R_s_a`, 1/1500 (newcomer 1/1200), to M | `deg_R_s_b`, 1/1000, to M |
| Export of R | `exp_a`, across patch_0 into space_0: the NTP coupling {N −1, M +1, Pi +2}, K_N 0.05 mM, k_E 1/2500 (newcomer 1/1800) | `exp_b`, across patch_1 into space_0: the weak coupling {Z −1, Zp +1}, K_Z 0.4 mM, k_E 1/2000 |

**The node's loss.** `deg_R_o`: R at space_0, k_o = 1/3000, returning M at space_0.

**The replacement.** cell_0's occupant is replaced at **t_e = 6000 s** by a newcomer from template `T_a`
(generation 1). The template's rows are N 1.6, M 0.08, Pi 4.0 mM, R 6 copies, R_s 3 copies, K and Y
150 mM, Z and Zp at the trace; its rates are the newcomer's above. LAWS.md §5 states the event.

**Windows,** for both producers: `w1` = [1200, 3600) s and `w2` = [7200, 9600) s.
- So cell_0's founder releases in w1 only, and its newcomer in w2 only. cell_1's producer releases in
  both.
- Labels per row: `resyn`, `pool0`; `cell_0-g0-tx_a`, `cell_0-g0-tx_a-w1`, `cell_0-g0-tx_a-w2`,
  `cell_0-g1-tx_a`, `cell_0-g1-tx_a-w1`, `cell_0-g1-tx_a-w2`; `cell_1-g0-tx_b`, `cell_1-g0-tx_b-w1`,
  `cell_1-g0-tx_b-w2`. Eleven in all.

**The grid.** Horizon 12,000 s; outputs every 60 s (201 outputs).

**The cohorts.** For each producer generation, window and fate: `tx_a/g0/w1`, `tx_a/g0/w2`, `tx_a/g1/w1`,
`tx_a/g1/w2`, `tx_b/g0/w1`, `tx_b/g0/w2`, each `/durable` (R) and `/short_lived` (R_s). Twelve in all, four of
them structurally zero (§5).
- w1's: t2 = 3600 s; ts = 4800, 6000, 8400 and 10,800 s.
- w2's: t2 = 9600 s; ts = 10,800 and 12,000 s.

**The restart** (an engine-only check): a checkpoint at 9600 s, w2's end, after the replacement.

## 3. Family C: the same molecule leaving and returning (control (c))

**A declared numerical-discrimination world.** Its residue potential lies outside the sheet's range, so
that the loss routes' re-synthesis is material at both places, and its export is weakly driven, so that
the export's backward part is material while x_E stays at or below −1.51 throughout (LAWS.md §10). It
claims no biology.

**Places.** `cell_0` (1.4 pL), the finite node `space_0` (0.7 pL), joined by `patch_0`, the export's patch,
and the held bath `bath_0` (1.0 pL), joined to cell_0 by `patch_b0` at zero permeability, as family A's
closure is (the builder's B12). No route reaches the bath; its rows are K and Y at 150 mM and every other
row at the trace.

**Starts:**

| Row | cell_0 | space_0 |
| --- | --- | --- |
| N, Pi | 1.6, 4.0 mM | trace |
| M | 2.5 × 10⁻³ mM | 1.5 × 10⁻³ mM |
| R, R_s | 30, 10 copies | trace |
| Z, Zp | 1.2, 1.2 mM | trace |

**Potentials.** μ°_res = −10.9; Zp −1.2 (so a = −1.2 at the start).

**The producer** `tx` in cell_0: pool `pol`, 9000 copies; 1 template copy; k_I 3000; release `rel`: τ
1600 s, `returned`, p = 0.8, H(0) 70 copies.
- `deg_R`: R at cell_0, 1/4000, to M. `deg_R_s`: R_s at cell_0, 1/1200, to M.
- `exp`: R across patch_0 into space_0, the weak coupling {Z −1, Zp +1}, K_Z 0.3 mM, k_E 1/2000.
- `deg_R_o`: R at space_0, k_o = 1/400, returning M at space_0.

**The window** `win` = [1800, 3600) s. Labels per row: `resyn`, `pool0`, `cell_0-g0-tx`, `cell_0-g0-tx-win`.

**The grid.** Horizon 10,800 s; outputs every 30 s (361 outputs).

**The cohorts** `tx/g0/win/durable` and `tx/g0/win/short_lived`: t2 = 3600 s; ts = 5400, 7200, 9000 and
10,800 s.

## 4. Family D: zero loss, two loss routes on one row, a near-constant stock (control (d))

**A declared numerical-discrimination world,** as C, so that both of R's routes re-synthesise materially
and at different affinities. It claims no biology.

**Places.** `cell_0` (1.1 pL), and the held bath `bath_0` (1.1 pL, K and Y at 150 mM, every other row at
the trace), joined by `patch_0`.

**Starts at cell_0:** N 1.6, M 1.5 × 10⁻³, M2 1.2 × 10⁻³, Pi 4.0 mM; R 59.6 copies; R_s 15 copies.

**Potentials.** μ°_res = −11.4; M2 −0.8.

**The producer** `tx` in cell_0: pool `pol`, 10,000 copies; 1 template copy; k_I 2800; release `rel`: τ
2200 s, `returned`, p = 0.65, H(0) 93 copies.

**R's two loss routes:** `deg_R_a`, 1/6000, to M; and `deg_R_b`, 1/3000, to M2.

**R_s has no loss route** (run `D`). In run `D rate0` it has one, `deg_R_s`, at rate 0, to M.

**The near-constant stock.** H(0) and R(0) are LAWS.md §8's steady values, rounded as stated (93 and
59.6 copies). They are inputs. The stock moves a little; compute its exact trajectory.

**The window** `win` = [2400, 4200) s. Labels per row: `resyn`, `pool0`, `cell_0-g0-tx`, `cell_0-g0-tx-win`.

**The grid.** Horizon 9600 s; outputs every 30 s (321 outputs).

**The cohorts** `tx/g0/win/durable` and `tx/g0/win/short_lived`: t2 = 4200 s; ts = 6000, 7800 and 9600 s.

## 5. Your runs

| File | Runs you publish | Why |
| --- | --- | --- |
| `reference_A.json` | `A` | One physical solution serves `A`, `A reordered`, `A unlabelled`, `A restart` and A's plants' honest base. The reordered run, the twin and the restart are the engine's own checks (CRITERIA.md §3.5), not yours |
| `reference_C.json` | `C` | It serves `C` and `C unlabelled` |
| `reference_D.json` | `D` and `D rate0` | `D` serves `D` and `D unlabelled`. `D rate0` is physically `D`: publish under it only the two series of its rate-0 route (§8) |

## 6. What to compute

For each run, every quantity READOUTS.md lists for its family, judged and reported, at every output of its
grid. In particular:

1. **The physical state and books:** every row at every place that a route moves; the holds; the stage
   complexes, the engaged and free machines, the residues in transit; every cumulative counter of
   LAWS.md §6, the one-way export counters and each loss route's net loss among them; in family A, the
   removal counters, the replacement's removed and supplied records, and the generations' own counters.
2. **Every membership class at every place** (LAWS.md §4), for R and R_s. Integrate their laws beside the
   physical state. Never form one as a difference of others.
3. **Family A's removal records by label** at the event: each row's pre-event amount times its share,
   per label, and the hold's at the base label.
4. **The survival readout** of each cohort (erratum J, item 6): its count, summed over its places, at t2
   and at each later ts, and their ratio (undefined at a zero count).
5. **Route 2's targets:** each cohort's class at each of its places and its total, at each ts. They
   are the same values as the class series there, with the same accuracies.
6. **The energy books, reported:** every heat class, G − G(0) (LAWS.md §7), and in family A the event's
   G^out and G^in.
7. **Your own checks** (§9).

## 7. How to integrate, and the accuracy required

- **The full ODE** of each world: every state of §6, the classes, the counters and the generations'
  counters.
- **Deviation form.** Each state is a deviation from its start, so a large row's small change keeps its
  digits. G − G(0) is formed the same way.
- **Restarts.** Restart the solve at every output time and at every switch and event: each window bound,
  t_e and, in family A, the newcomer's rates from t_e. No output is interpolated.
- **Two methods.** A primary method you state, and a second of a different kind as the check (for
  example an explicit Runge–Kutta pair at tight tolerance and an implicit one). Report the largest
  difference between them, per quantity.
- **Accuracy, measured as compared.** Every published non-constant value carries `accuracy`, its absolute
  error bound, for that value as the comparison reads it:
  - at each output, from the larger of your primary solve's change at tolerances 100 times tighter (or a
    refined step) and its difference from the second method, times a stated safety factor of at least 2;
  - within the segment the comparison reads: from the last restart before the entry, never as a drift
    estimate over the horizon, and never as the state's relative tolerance;
  - **a generation's own counter** from its birth, with the solve restarted at t_e;
  - **a removal record** at t_e, from the pre-event state;
  - **a small class beside a large row** (a cross-cell return, a class at a node early on) as an absolute
    error, not relative to the class;
  - **a survival ratio** as a ratio, propagated from its two counts;
  - **route 2's target** at the cohort's own scale (READOUTS.md §4);
  - **the stock** in family D as a deviation from its start.
- **The requirement** for every quantity READOUTS.md marks as judged: accuracy ≤ 10⁻¹¹ × the quantity's
  scale (READOUTS.md §4). Where float64 cannot reach it, use extended precision (long double, mpmath) for
  that world. Reported quantities carry their accuracy with no requirement.
- **Publication.** Each value is the nearest float64 of your result, written with `repr`. That final
  rounding is part of its stated accuracy.

## 8. Entry classes, from your model's structure

Each (run, quantity, time) entry carries a class, fixed by your model before any engine run exists
(`agreement.py`'s rule at zero uncertainty).

**`constant`, value `+0.0` exactly, with null accuracy,** where your model is exactly zero by its
structure. The rules below are closed: an enumeration of every published (run, series, output) of
`inputs.json`, by structure alone (which sources have acted and which one-way parts reach each place, by
each output), gives exactly these entries and no others.

*Labels* (`label_<row>@<place>/<label>`), at every place they are published:
1. **At t = 0,** every class but `pool0`.
2. **Before a generation's birth:** every class of that generation at every output t ≤ its birth (family
   A's `cell_0-g1-*` at t ≤ t_e).
3. **A window that never receives a release:** a window's class whose window opens at or after its
   generation's death, or closes at or before its birth, at every output (family A's `cell_0-g0-tx_a-w2`
   and `cell_0-g1-tx_a-w1`).
4. **Before a window opens:** a window's class at every output t ≤ its window's start.
5. **A row that no export moves** (R_s): a producer's label at any cell but its producer's, at every
   output (family A's `cell_1-g0-tx_b*` at cell_0, and `cell_0-g*-tx_a*` at cell_1).
6. **That row at a replaced cell after the event:** every class but `resyn` and the newcomer's own, at
   every output t > t_e (family A's R_s at cell_0: `pool0` and the founder's labels).
7. **A row with no loss route in use and no supply:** its `resyn` class at every output (family D's R_s, in
   `D` and `D rate0`).

*Removal records by label* (family A):
8. Every `removed_<row>@cell_0/<label>` at every output t ≤ t_e, and after t_e at every label whose class
   at cell_0 is constant at t_e by rules 1 to 7: for R `cell_0-g0-tx_a-w2`, the three `cell_0-g1-tx_a*` and
   `cell_1-g0-tx_b-w2`; for R_s those and `cell_1-g0-tx_b`, `cell_1-g0-tx_b-w1`.
9. Every `removed_H@rel_a/<label>` but `resyn`, at every output; `removed_H@rel_a/resyn` at t ≤ t_e.

*Books, counters and records:*
10. **At t = 0:** every cumulative counter of LAWS.md §6 (the generations' own included), every heat,
    `G_minus_G0`, every stage complex, `W@<chain>`, and `E@<chain>` where the machine is `returned`.
11. **Before the event:** every removal counter, replacement record (removed and supplied), `G_out`, `G_in`
    and `G_rem@<chain>` at every output t ≤ t_e; and every generation's own counter at every output t ≤ its
    birth.
12. **An idle route or a row with none:** family D's `int_D_row@R_s@cell_0` at every output; in `D rate0`,
    `int_D@deg_R_s` and `H_deg@deg_R_s` at every output.

*Survival and route 2:*
13. **A cohort's count, or a route-2 target,** at a sample where its class is constant at every one of its
    places by rules 1 to 7. Where the count at t2 is so, the ratio is undefined (`null`); where only the
    count at ts is so, the ratio is `constant` +0.0. Family A's `tx_a/g0/w2/*` and `tx_a/g1/w1/*` are zero
    at every sample; `tx_a/g0/w1/short_lived` is zero at 8400 and 10,800 s, after the replacement, since
    R_s does not leave cell_0 and returns to it from nowhere.

**`stepped`** for every other entry, with `value`, `accuracy` and `scale`. That includes every amount
that is merely small: a cross-cell return of R, a founder's label of R in cell_0 after t_e (it can return
from the node), and the survival ratio of 1 at a zero-loss row.

**Never `spread`.** Every world is deterministic.

## 9. Your own checks

Report each check's largest residual, per run, under its name in `checks`:

| Name | The check | Families |
| --- | --- | --- |
| `membership_sum` | the classes' sum against the row, at every place, relative to the row | A, C, D |
| `hold_identity` | §9.7's hold, with the removed hold | A, C, D |
| `per_producer_identity` | per producer and per generation, with the exports (§9.16 item 4, §9.17.3) | A, C, D |
| `fate_row_identity` | each fate row at each cell | A, C, D |
| `node_identity` | the node's balance, n_o = n_o(0) + Σ ∫(E⁺ − E⁻) − ∫D_o | A, C |
| `machines_identity`, `residues_identity` | §4.8's machines and residues, with the removal counters | A, C, D |
| `moieties_identity` | each moiety's total, changing only at the event by what it supplies less what it removes | A, C, D |
| `removal_records_sum` | the removal records by label against the removed amounts | A |
| `G_identity` | LAWS.md §7's identity; in family A, across the event | A, C, D |
| `closed_form_pool0_R_s` | in 50-digit decimal: R_s's `pool0` class at each cell, P(0) e^(−k t), and 0 at cell_0 after t_e (A); constant (D) | A, D |
| `closed_form_pool0_R`, `closed_form_window_R` | in 50-digit decimal: R's `pool0` class, P(0) e^(−(k_a + k_b) t), and its window class after t2, C(t2) e^(−(k_a + k_b)(t − t2)) | D |
| `largest_x_E` | an object: the largest x_E of each export, by ID, each below −1 (LAWS.md §10) | A, C |
| `largest_y` | an object: the largest y of each loss route, by ID, each below −1 | A, C, D |

## 10. The plants' predicted effects, before any run

For each plant of CRITERIA.md §6 that the references size, compute its effect from your model alone: the
quantity its named check compares, as the plant would change it.

| Plant | What you compute |
| --- | --- |
| Pa1 | `A` with `tx_a`'s labels never switching at t_e: g1's releases enter g0's labels (`cell_0-g1-tx_a-<w>` into `cell_0-g0-tx_a-<w>`, and its own label into g0's), and every g1 label stays 0, in R and R_s alike, since a release takes its chain's own source label into either fate row. Every label series of R and R_s at every place |
| Pa2 | `A`, reordered, with each producer's derived schedule paired with the chains in declaration order: `tx_b`'s releases take `tx_a`'s labels (cell_0's names, switching at t_e) and `tx_a`'s take `tx_b`'s (cell_1's). Every label series |
| Pa3 | `A` with the removal booked to the newcomer: each row's whole pre-event amount recorded at `cell_0-g1-tx_a`. Every removal record |
| Pa4 | `A` with the newcomer's birth values ignored: g1's own counters read cumulative from t = 0. Every g1 counter |
| Pc1 | `C` with the export reported as one net transfer J_E from the cell to the node at the cell's shares. Every label series at both places |
| Pc2 | `C` with the backward part entering the cell at `resyn`, its node shares dropped. Every label series at both places |
| Pc3 | `C`'s route 2 without the return (β = 0), on your own counters. Every route-2 readout |
| Pc4 | `C` with the node's re-synthesis entering at `cell_0-g0-tx-win`. Every label series at space_0 |
| Pd1 | `D rate0` with `deg_R_s` at 2⁻⁴⁰ s⁻¹: its net loss and heat, R_s, and R_s's `resyn` class |
| Pd3 | `D`'s route 2 for `tx/g0/win/durable` at `deg_R_a`'s rate alone, on your own counters |
| Pd4 | `D` with R's summed loss taken as `deg_R_a`'s counter alone: `int_D_row@R@cell_0` |
| Pd5 | `D` with `deg_R_b`'s re-synthesis at `deg_R_a`'s affinity (its backward part k_b n e^(y_a), its net move returning M2): R, M, M2, both routes' counters and every class of R |
| Pd6 | `D`'s survival of `tx/g0/win/durable` read from the stock, n_R(ts)/n_R(t2), against the honest ratio |

For each entry report the honest and planted values at the quantity's largest distance, that distance
relative to the quantity's scale, and the scale. For `Pc3` and `Pd3`, also report route 2's grid error
g(ts) on your own counters at each entry (LAWS.md §9), which sizes them (CRITERIA.md §6.4). Pa5 and Pd2
are not yours to size: one is an engine-only restart check, the other a judge's record check.

## 11. The writer and its file

**One JSON file per family:** `reference_A.json`, `reference_C.json`, `reference_D.json`. Its layout
(`"..."` stands for values or entries of the same form):

```json
{
 "kind": "cells.fr38_v3.reference@1",
 "family": "A",
 "inputs": {"...": "the family's block of inputs.json, as read"},
 "inputs_sha256": "...",
 "units": {"amount": "fmol", "energy": "pJ", "time": "s", "volume": "pL", "copy_fmol": 1.6605390671738468e-09},
 "times_s": [0.0, 60.0, "..."],
 "runs": {
  "A": {
   "series": {
    "n_R@cell_0": {"class": ["stepped", "..."], "value": [0.0, "..."], "accuracy": [0.0, "..."],
                   "scale": 0.0, "status": "judged"},
    "label_R@space_0/cell_0-g1-tx_a-w2": {"class": ["constant", "...", "stepped", "..."],
                                          "value": [0.0, "..."], "accuracy": [null, "...", 0.0, "..."],
                                          "scale": 0.0, "status": "judged"},
    "...": "every READOUTS.md series of this family"
   },
   "survival": [{"cohort": "tx_a/g0/w1/durable", "t2_s": 3600.0, "ts_s": 4800.0,
                 "alive_t2": {"class": "stepped", "value": 0.0, "accuracy": 0.0},
                 "alive_ts": {"class": "stepped", "value": 0.0, "accuracy": 0.0},
                 "ratio": {"class": "stepped", "value": 0.0, "accuracy": 0.0}, "scale": 0.0}],
   "route2": [{"cohort": "tx_a/g0/w1/durable", "ts_s": 4800.0, "place": "space_0", "class": "stepped",
               "value": 0.0, "accuracy": 0.0, "scale": 0.0}],
   "checks": {"membership_sum": 0.0, "largest_x_E": {"exp_a": 0.0, "exp_b": 0.0}, "...": "every check of §9"}
  }
 },
 "plants": [{"plant": "Pa1", "run": "A", "quantity": "label_R@cell_0/cell_0-g0-tx_a-w2", "time_s": 9600.0,
             "honest": 0.0, "planted": 0.0, "relative_distance": 0.0, "scale": 0.0}],
 "method": {"primary": "...", "second": "...", "tolerances": "...", "safety_factor": 2.0,
            "largest_difference_between_methods": {"...": "..."}, "run_time_s": "out/run_times.json"},
 "provenance": {"revision": "...", "dirty_paths": [], "writer_version": "...", "python": "...",
                "numpy": "...", "scipy": "...", "mpmath": "...", "sha256_of_this_file_excluded": true}
}
```

Every number in the sample is a placeholder, 0.0, of the right type, not a value.

**Rules for the file:**
- Each series has one entry per output, in order. `class`, `value` and `accuracy` are parallel lists. A
  `constant` entry's accuracy is null. `status` is READOUTS.md's `judged` or `reported`.
- `scale` is per series (READOUTS.md §4), and per survival or route-2 entry.
- **Survival where a count is constant** (§8, rule 13): a constant count is `{"class": "constant",
  "value": 0.0, "accuracy": null}`. Where the count at t2 is constant, `"ratio": null` stands for
  undefined; where only the count at ts is, the ratio is a constant entry, +0.0. Elsewhere the ratio is a
  stepped entry.
- **Route 2:** one entry per cohort, sample time and place, and one with `"place": "total"` for the sum.
- `checks` holds every check of §9 that applies to the family, by its name, each its largest residual:
  `membership_sum`, `hold_identity`, `per_producer_identity`, `fate_row_identity`, `node_identity` (A, C),
  `machines_identity`, `residues_identity`, `moieties_identity`, `removal_records_sum` (A), `G_identity`,
  `closed_form_pool0_R_s` (A, D), `closed_form_pool0_R` and `closed_form_window_R` (D), `largest_x_E`
  (A, C) and `largest_y`, the last two as objects by route ID.
- **Floats** are written with `repr`, which round-trips exactly (−0.0 as `-0.0`); times are the inputs'
  doubles. `inputs_sha256` is the sha256 of the bytes of `inputs.json` as you read it.
- Keys are sorted, with fixed separators, so the bytes depend only on the values.
- Extra keys are allowed, and the judge ignores them; a missing registered key is a fault.

## 12. The invented-input file

- Your writer's own test writes `reference_invented_A.json`, `reference_invented_C.json` and
  `reference_invented_D.json`, in this layout, each for a world of your own invention whose `inputs`
  block has `inputs.json`'s schema, so that the builder's rehearsal can run it.
- **Invented:** other volumes, rates, dwell, fractions, starts, windows, event time, sample times and
  horizon, none of them this folder's, each differing from its family's registered value by a factor of
  at least 2 in at least one group of CRITERIA.md §9's first-run rule; a grid of at most 61 outputs.
- **They must exercise:** every series kind of READOUTS.md; a replacement with a newcomer's rates and
  supplied rows; a shared node fed by two exports, one weak; a weak export's return; two loss routes on
  one row and a row with no route; every `constant` rule of §8; a structurally zero cohort with its
  undefined ratio; and one plant entry of each kind you size.
- They are committed with your references. The judge's reader parses them first, before any engine run.
