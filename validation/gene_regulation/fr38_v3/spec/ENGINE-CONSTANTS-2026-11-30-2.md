# FR-38 v3's engine constants, third note (30 November 2026, `-2`): their derivation

This is the derivation filed beside `ENGINE-CONSTANTS-2026-11-30-2.json` (CRITERIA.md §7). That note supersedes
`ENGINE-CONSTANTS-2026-11-30.json`, and with it the 29 November note, before the registration tag. It is meant to be
the last.
- **Whose it is.** The builder derived the values from the code (question B11). The non-builder reviewer has since
  found three terms the derivation left out:
  - D1, the export's backward part;
  - D2, a label's inheritance of its row's error;
  - D3, the free machines' stored rounding.

  At the lead's request it then swept the whole class: every path by which rounding is inherited from a stored state
  that feeds another row's flux, in families A, C and D, across all seven constants (`REVIEW.md` §7).
- **The independent check.** A fresh agent, not the reviewer, checked the sweep's premise and figures. It confirms
  κ_A 7 and κ_L 8 on its own count, and corrected four points of the text: the premise, the forcing, κ_A's lag term
  and the path list (§2 to §5 below).
  - Its record is `/mnt/workspaces/Cells/fr38-v3-premise-check-20261130/scripts/*.out`.
  - The lead ruled on the values, and the author files them.
- **This file as first filed.** It was first filed at 542a2d54 with κ_A 6, and replaced at 911e6390 before any
  confirmation, tag or push. Nothing relied on it.
- **Confirmed.** The checker and the reviewer both confirmed the note at 911e6390: κ_A 7, κ_L 8 and corrections (a) to
  (d). Their small text points are folded in the commit after reading 9 (e71a9f93), and no value moves.
- **Why a new note.** CRITERIA.md §7 says that "a value that review changes is a new dated note" (:462–463).
- **Its name.** A second note on the same date takes the suffix `-2`, as the format-sample notes do. The judge's
  reader, at `fr38-v3-judge` dc7090f5, takes the latest note by date, then by suffix, with no suffix counting as 1.
  - **That holds only for a judge at dc7090f5 or later.** Neither judge tag holds that commit:
    `fr38-v3-judge-2026-11-30` is at d55d0dc8 and `fr38-v3-judge-fix-1-2026-11-30` at 928a506e.
  - Their note pattern does not match a suffixed name (`REVIEW.md` §7.5), so a judge at either tag would read the 30
    November note.
  - Reading 9 names `fr38-v3-judge-fix-2-2026-11-30` as the tag for the reader at dc7090f5, and only that tag judges
    this registration. At this commit no tag holds dc7090f5 yet.
- **What it rests on.**
  - The code at main 4d40170f, the reviewer's checked tree.
  - FR-58's landed revision has since been checked at dac491a2: every cited range is unchanged or inert.
  - The registration's declared inputs, with some quasi-steady desk values in the forcing.
  - No world was stepped, nothing was fitted, and no output of a registered world is used.

| Symbol | Key | 29 November | 30 November | 30 November, `-2` | Ceiling (CRITERIA.md §7) |
| --- | --- | --- | --- | --- | --- |
| κ_A | `kappa_A` | 4 | 4 | **7** | 64 |
| κ_L | `kappa_L` | 5 | 6 | **8** | 64 |
| κ_M | `kappa_M` | 128 | 128 | 128 | 256 |
| κ_I | `kappa_I` | 8 | 8 | 8 | 64 |
| FLOOR | `FLOOR_fmol` | 10⁻²² fmol | 10⁻²² fmol | 10⁻²² fmol | 10⁻²⁰ fmol |
| κ_R | `kappa_R` | 7 | 7 | 7 | 64 |
| p of `int_E_fwd`, `int_E_bwd` | `p_int_E_fwd`, `p_int_E_bwd` | 3, 3 | 3, 3 | 3, 3 | – |
| κ_M's expected value | `kappa_M_expected` | 6, 2.5, 2.5 | 6, 2.5, 2.5 | 6, 2.5, 2.5 | – |

The JSON keeps the schema, the key order, the ceilings and `kappa_M_expected`. Against the 30 November note it differs
in these keys only:
- `values.kappa_A` and `values.kappa_L`;
- `filed_by`, `engine_revision`, `status` and `model`;
- the derivations: κ_A's and κ_L's in full, and κ_M's, κ_I's, FLOOR's, κ_R's and `p_int_E_fwd`'s, each by the sweep's
  one-line reason.

## 1. The model of arithmetic

It is the earlier notes', with the premise now stated as the independent check found it.
- **The earlier text:** the filed notes said "errors add at most linearly over steps". The first `-2` filing added
  that every propagator is non-expansive. **That is false on the re-synthesis paths** (correction (a)).
- **Restated:**
  - **The first-order paths:** every first-order propagator is non-expansive in the max-relative norm.
    - The check found the linear first-order part's step to have norm 1 at every rung.
    - h max L is 0.327 at 2 s, 0.164 at 1 s, 0.082 at 0.5 s and 0.041 at 0.25 s, where SSPRK(3,3)'s coefficients are
      non-negative.
    - So each stock's relative error relaxes toward a convex combination of its inflows', and one bound covers every
      first-order path at once.
  - **Three kinds of path are not convex.**
    - **The re-synthesis paths:** M, M2 and the node's M feed back through the re-synthesis inflow, k n e^y.
      - Its elasticities are 1 − 1/L on the polymer and 1 on the monomer, summing to 2 − 1/L. y's own are −1/L and 1.
      - Each half-step expands the norm by h k e^y (1 − 1/L).
      - But their loop gains are small: 0.024 at C's node, 0.015 at R_s and 0.005 at R.
      - So their effect is a bounded offset, carried as a forcing (§2).
    - **N's draw** through saturation, with a negligible gain.
    - **The coupling rows** into the export, with negligible gains.
  - **The start-up transients add only one-offs:**
    - the chain's fill comes to about 208 ε in all, about 0.01 ε per step over S_h;
    - a node from the trace adds 23 ε or less.
- **Argued, not counted:**
  - the linear accumulation;
  - the share update's common-mode decay;
  - the identities' cancellation of the extents' errors;
  - the forcing's bound.

## 2. The forcing (correction (b))

The forcing is re-synthesis through the monomer rows: the share of a monomer's content that its route made, times the
bound.
- **At C's node** it is 0.064 to 0.141 ε per step at the desk rates, and 0.31 to 0.42 with every input at LAWS.md
  §10's bounds. The first `-2` filing had at most 0.05.
  - **0.111** is the like-for-like form, frac × F_max.
  - **0.141** is the crude form, frac × (F_max + 1).
- **The corrected inputs.**
  - **The fractions.** The review's hand-entered ones match C's cell R at its start of 30 copies, the checker infers.
    R_c's quasi-steady value is 44.37 copies, and its mean over the run 44.45. On those:
    - the node's made fraction is 0.224, not 0.16;
    - the cell's is 0.050, or 0.083 with R_s's, not 0.036.
  - **e^y_o at the run's end,** 0.107 against 0.083, raises the node's forcing from 0.064 to 0.083.
- **At D** the forcing is 0.050, confirmed.

## 3. The paths (`REVIEW.md` §7.1, with the check's additions (d))

Each path runs from a stored state, through a flux it feeds, to the rows and readouts downstream:
- **gain** is the flux's relative sensitivity to the stored state;
- **fresh** is the stored state's own rounding per step on the filed count, in ε at h = 0.5 s.

Lines are in `templated_polymerisation.py` unless named.

| Stored state | Flux it feeds | Gain | Fresh | Reaches |
| --- | --- | --- | --- | --- |
| Free machines F | initiation (2257–2259) | 1 | 1.0 (**D3**) | the stage complexes, H, every counter of the chain and release, R, R_s, a node's R, their labels |
| Stage complex C_j | its exit (2252–2253) | 1 | **3.78**, the largest (2.39 at 0.25 s) | C_(j+1); from C₈ the completions, H (or F when `returned`), `int_S`, `int_Q` |
| N, the drawn row | saturation (2249) | 0.018 | below 10⁻³ | every stage exit |
| N and Pi | the chain's affinity (2250–2251) | 10⁻⁹ in A, 0 in C and D | small | every stage exit |
| The hold H | the release (2172–2186) | 1 | 1.0 | R, R_s, `int_Q@rel/<fate>`; F when `held` |
| R at a cell | its losses and the export's forward part (2262–2269, 2207–2208) | 1 | 1.0; 1.16 at C's cell (D1's return) | R, its monomers, `int_D`, the node's R, `int_E_fwd` |
| **R_s at C's cell** (added) | its loss, and its re-synthesis forcing | – | its forcing, 0.056 at the desk rates | R_s at C's cell |
| The monomers M, M2 | their routes' y (2262–2268) | 4 × 10⁻⁸ in A; 0.16 in C; 0.16 and 0.05 in D | made fraction: 0.083 at C's cell (with R_s's); 0.09 and 0.24 in D, kept as conservative | R's loss, as a forcing |
| **The loss counters on the monomer** (added) | the counter's own gain on y | e^y/(1 − e^y) | – | `int_D` (`int_D@deg_R_o` at most 5.76 in all) |
| R at the node | the backward part and the outside degradation (2204–2206, 2209, 2211–2220) | 1 | 2.01 at C's node, with **D1**'s 0.99 | the cell's R, the node's monomers, `int_E_bwd`, `int_D@deg_R_o` |
| The node's M | y_o (2213–2216) | 0.09 in C; tiny in A | made fraction: 0.224 | the node's R, as a forcing |
| **The cell's forcing, carried into the node** (added) | – | – | 0.019 | the node's R |
| The coupling rows | the export's φ_E and e^a (2203, 2206) | φ_E up to 0.29; e^a ±1 | negligible (\|inc\|/n about 10⁻⁷) | the export's two parts |
| A site's shares | the next share update; carried to another site | convex: a weighted mean | 3.19, the filed share path | the site's labels, the destination's shares (**D2**'s share part) |
| A row's amount n | its labels, fl(n s) | s ≤ 1 | the row's bound | every label of that row (**D2**) |
| A's replacement event | births copied, rows and chains reset (2007–2092) | exact copies | – | g1's counters, where the copied rounding cancels |
| **The replacement's row writer** (added; `cell_replacement.py`:283–288) | the rows it writes in A's cell after t_e | – | \|inc\|/n up to 3.835 at R, raised for about 1000 s and above F_max at h for about 210 s; 3.534 at R_s, below it | A's cell_0 rows and their readouts |

- **D1 in detail.** backward = forward · exp(x), where x is a difference of two potentials, each rounded at the
  magnitude of R's `poly_mu_RT` (8208 in A, 11772 in C).
  - So the backward part's relative error is up to 2¹³ u in A and 2¹⁴ u in C; it was measured at 8224 u and 16280 u on
    invented potentials.
  - **Added to the tally:** D1 on A's backward counters, 0.171 ε per step. They then need 4.95.
- **The row writer, in detail.** Its write in A's cell after t_e is not a one-off.
  - There R's stored increment against the row, |inc|/n, reaches 3.835 ε per step at h. That is the increment's size
    against the row, not R's per-step move, and it is 0.565 against s_y.
  - It stays raised for about 1000 s, and above F_max at h for about 210 s.
  - Over the run, the effective F_max at 0.25 s is 2.481, against 3.78 at 0.5 s. So h still binds.

## 4. κ_A = 7 (correction (c))

**The premise's bound.** Summing the paths per readout cannot be completed: the complexes' 3.78 passes on with gain 1
through the eight-stage chain, and A's node would reach about 67, above the ceiling. It also counts each error twice.
So every first-order path is bounded at once by the premise:
- every stock's relative error is at most S F_max plus its forcing;
- counters add their own accumulation, 1.0;
- the export's net adds its parts' difference, (fwd + bwd)/net = (1 + e^x)/(1 − e^x), and the node's lag behind the
  cell.

**Why the value is taken at the domain bound** (the lead's ruling under F07).
- At the declared rates' desk e^x = 0.095, C's `int_E@exp` needs 5.27 at K = 17 with the earlier lag, 5.48 to 5.50
  with the corrected lag, and 5.13 to 5.24 on the balance route. That e^x is the node's quasi-steady
  β / (β + k_o (1 − e^(y_o))), from the protocol's §4.
- But the declared-rate e^x is not guaranteed over a run. The registration's domain bound, e^x ≤ e^−1.51, is.
- So the value is taken at the bound, as κ_M is the declared domain (CRITERIA.md:475–476).

**The needs at the bound,** at the filed K = 17:

| Route | Need at C's `int_E@exp`, in ε per step |
| --- | --- |
| With the lag the premise supports, from its own worst rate | 6.64 to 6.91 |
| By the node's material balance (the κ_I identity) | 5.49 to 6.18 |

- **So 7 holds at K = 17 on both routes.**
- **The one crossing,** 7.05 to 7.11, needs K = 18 and every input at its bound at once. The balance route gives at most
  6.37 there. The checker's own count of K, a hand count from the code, argued rather than computed, is 15 to 16.
- **A plain two-part sum,** which adds the parts' errors without the node's balance, gives 7.62 to 7.69 at K = 17 at
  the bound; the 7.69 uses the forcing at the y_o bound only. It is looser than either route, and the need is at most
  the smallest valid bound.
- **Elsewhere,** with every input at its bound:
  - `int_E_bwd@exp` needs at most 5.75;
  - `int_D@deg_R_o` at most 5.76;
  - A's backward counters 4.95;
  - A's `int_E@exp_b` 5.19.
- **Recorded, not relied on:**
  - at the declared rate: 5.27 with the earlier lag, 5.48 to 5.50 with the corrected lag, and 5.13 to 5.24 on the
    balance route;
  - 6.09 at the bound with the earlier note's lag, which the premise does not give;
  - a decay-aware count, which gives rows about 1.4.

## 5. κ_L = 8

- **The share path** is the filed one: 3.19 ε per step.
- **The label's row** adds s_l times its row's rounding error, s_l δn (D2), the row's bound on κ_A's count with every
  inherited path.
- **The needs:**
  - C's and D's R labels need 7.02 ε per step on the review's inputs (6.85 to 7.18 over K = 16 to 18);
  - they need 7.08 on the check's corrected inputs at K = 17, and at most 7.56 at K = 18 with every input at its bound;
  - A's labels need 6.97.
- **The two other readouts κ_L bounds** (CRITERIA.md:90–92):
  - the removal records by label need about 3.48, one product at A's replacement event;
  - the survival counts need at most 7.75, at K = 18 with every input at its bound.
- **This count cannot hold 7.** Restating the share term's arrivals bound at its stated 6 × 10⁻⁴ would choose a term
  after seeing the result.
- **The lead's ruling: κ_L = 8,** the filed count's value with every inherited path, the same rule as D2's.
- **A tighter count, not relied on:** the projection count gives labels about 5.33.

**Why the filed count, and not a tighter one** (the lead's ruling): the values are the filed counting method's once the
omitted terms are in. Switching to a tighter count now, where it would keep smaller values, would read as fitting.

## 6. The values unchanged, and why the class does not reach them (`REVIEW.md` §7.1, §7.3)

- **κ_M = 128,** the code's declared domain. Σ_ℓ fl(n s_ℓ) − n = n (Σ s − 1) plus the products' roundings, so the row's
  inherited error cancels.
- **κ_I = 8.** Each identity holds for any extents, since each move is applied from one extent. An inherited error moves
  both sides alike.
- **κ_R = 7.** E3's physical series are bit for bit, so every inherited physical error is the same double in both runs.
  The share paths give 2 × 3.19 = 6.38.
- **FLOOR and p** are not propagated rounding.

## 7. The hold's order at the rehearsal's retry (`REVIEW.md` §6.5)

On the rehearsal's invented D world, the retry resolved `H@rel`, `int_Q@tx` and `E@tx` below the window.
- At each fixed output the hold converges at third order.
- The deficit is the C3 measure's max norm pairing two different outputs during the chain's start-up. It is not a
  property of the engine's integration, and no constant rests on it.

## 8. The code check (`REVIEW.md` §7.4)

- **At main 4d40170f** every range that the review cites is the same text.
- **FR-58's L1** leaves the gene unit's share path the same text.
- **The landed FR-58 revision** was checked at dac491a2: every cited range is unchanged or inert.

## 9. What the change does, in both directions (against the 30 November note)

**The units.**
- κ_A rises by three units of ε S_h s_y. It enters e_round for amounts, books and counters (CRITERIA.md:90–92),
  route 2's rounding term (:118) and every reported readout (reading 2, item 2).
- κ_L rises by two units. It enters e_round for labels, removal records by label and survival counts.
- C3's resolution threshold, 10 e_round, rises from 40 to 70 units at amounts and from 60 to 80 at labels.

**The judge's re-score of both rehearsal tables,** on invented worlds, at κ_A 7 and κ_L 8:
- **No verdict moves.**
- **12 of 710 readouts become unresolved:** three reported, and nine judged.
  - **The nine** are the six that 6 and 8 had already made unresolved, plus C's `n_R_s@cell_0`, and D's and
    `D rate0`'s `n_R@cell_0` at the retry.
  - **The six** are C's `int_D@deg_R_o`, `int_D_row@R@space_0` and `int_E_bwd@exp`, and, at the retry, A's
    `survival/tx_b/g0/w2/short_lived`, A's `label_R_s@cell_1/cell_1-g0-tx_b-w2` and C's `n_R@cell_0`.

**Effects on honest runs:**
- **Softer:** a C2 error within the added units now passes, and those nine orders are no longer judged.
- **Stricter:** an unresolved readout whose C2 fails fails the run by §4.1 item 2 (:256–257), instead of taking the
  retry.

**Effects on plants:**
- **Sizing: none.** Every plant margin is formed at the ceilings (:484, §6.4).
- **Scoring:** τ_h is formed with the filed constants (amendment 1, item 13). So it is wider by three units at the
  plants whose named check reads κ_A, and by two at those that read κ_L, and their catches are harder by those units.
  - **Read κ_A:** `Pa4`, `Pc3`, `Pd3`, `Pd4`'s C2, and `Pd5`'s amounts and `int_D@deg_R_b`.
  - **Read κ_L:** `Pa1`, `Pa3`, `Pc1`, `Pc2`, `Pc4`, `Pd5`'s labels, and `Pd6` through its counts.
- **How small that is:** the sizing puts each plant's largest planted distance at 640 units or more, so three units are
  at most 1/213 of it.

## 10. What the author read and ran

- **Read, as text:**
  - the lead's relays;
  - `REVIEW.md`'s §6 header, §6.5 and §7, and not §6.2 to §6.4, whose per-step figures are withdrawn;
  - the independent checker's four outputs, `ssprk_norm.out` and `check_constants.out`, `_2.out` and `_3.out`. Not its
    scripts.
  - the lead's reading 9, and the text points that the checker and the reviewer raised, as the lead relayed them.
- **Opened no source.**
- **A search of a builder's file:** in the first `-2` filing, one search for the phrase "non-expansive" in the builder's
  draft constants note of 29 November matched nothing, so none of its content was seen.
- **Git metadata:** the judge's tags and the commits that touch its `notes.py`, names and times only.
- **Ran,** on CPU 6 in a 4 GB scope:
  - the generator that writes this note from the 30 November one;
  - the check that parses the notes with the judge's `strictjson.load_path` (unchanged between d55d0dc8 and dc7090f5,
    sha256 d8f873a6…), which also refuses a planted duplicate key and a planted NaN, and diffs them leaf by leaf;
  - the cross-reference pass.
- **Unpinned:** a one-line test of the relayed note pattern on the three names.
