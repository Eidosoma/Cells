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
  that feeds another row's flux, in families A, C and D, across all seven constants (`REVIEW.md` §7). The lead ruled
  on the result, and the author files it.
- **Why a new note.** CRITERIA.md §7 says that "a value that review changes is a new dated note" (:462–463).
- **Its name.** A second note on the same date takes the suffix `-2`, as the format-sample notes do. The judge's
  reader, at `fr38-v3-judge` dc7090f5, takes the latest note by date, then by suffix, with no suffix counting as 1.
  So this note is the one it reads.
  - **That holds only for a judge at dc7090f5 or later.** Neither judge tag holds that commit:
    `fr38-v3-judge-2026-11-30` is at d55d0dc8 and `fr38-v3-judge-fix-1-2026-11-30` at 928a506e.
  - Their note pattern does not match a suffixed name (`REVIEW.md` §7.5). A judge at either tag would read the 30
    November note.
- **What it rests on.** The code at main 4d40170f, the reviewer's checked tree, and the registration's declared
  inputs.
  - Some inputs of the sweep's forcing are hand-entered quasi-steady values (`REVIEW.md` §7.2).
  - No world was stepped, nothing was fitted, and no output of a registered world is used.
  - FR-58's landed revision is checked next.
- **The model of arithmetic** is the earlier notes', with one premise now stated in the norm the sweep reads it in.
  Neither earlier note's `model` contained the word "non-expansive", so that wording is new in this note.
  - **The filed text** said that "errors add at most linearly over steps".
  - **This note** adds that every propagator is non-expansive in the max-relative norm. That holds under the gene
    unit's stage condition, h max L ≤ 1/2, where SSPRK(3,3)'s coefficients are non-negative.
  - **So:** each stock's relative error relaxes toward a convex combination of its inflows', and one bound covers
    every inherited path at once. This is argued, not counted, and so are two further steps: that the start-up
    transients add only one-offs, and the re-synthesis forcing.

| Symbol | Key | 29 November | 30 November | 30 November, `-2` | Ceiling (CRITERIA.md §7) |
| --- | --- | --- | --- | --- | --- |
| κ_A | `kappa_A` | 4 | 4 | **6** | 64 |
| κ_L | `kappa_L` | 5 | 6 | **8** | 64 |
| κ_M | `kappa_M` | 128 | 128 | 128 | 256 |
| κ_I | `kappa_I` | 8 | 8 | 8 | 64 |
| FLOOR | `FLOOR_fmol` | 10⁻²² fmol | 10⁻²² fmol | 10⁻²² fmol | 10⁻²⁰ fmol |
| κ_R | `kappa_R` | 7 | 7 | 7 | 64 |
| p of `int_E_fwd`, `int_E_bwd` | `p_int_E_fwd`, `p_int_E_bwd` | 3, 3 | 3, 3 | 3, 3 | – |
| κ_M's expected value | `kappa_M_expected` | 6, 2.5, 2.5 | 6, 2.5, 2.5 | 6, 2.5, 2.5 | – |

The JSON keeps the schema, the key order, the ceilings and `kappa_M_expected`. It differs from the 30 November note in
these keys only:
- `values.kappa_A` and `values.kappa_L`;
- `filed_by`, `engine_revision`, `status` and `model`;
- the derivations: κ_A's and κ_L's in full, and κ_M's, κ_I's, FLOOR's, κ_R's and `p_int_E_fwd`'s, each by the sweep's
  one-line reason.

## 1. The paths (`REVIEW.md` §7.1)

Each path runs from a stored state, through a flux it feeds, to the rows and readouts downstream:
- **gain** is the flux's relative sensitivity to the stored state;
- **fresh** is the stored state's own rounding per step on the filed count, in ε at h = 0.5 s.

Lines are in `templated_polymerisation.py`.

| Stored state | Flux it feeds | Gain | Fresh | Reaches |
| --- | --- | --- | --- | --- |
| Free machines F | initiation (2257–2259) | 1 | 1.0 (**D3**) | the stage complexes, H, every counter of the chain and release, R, R_s, a node's R, their labels |
| Stage complex C_j | its exit (2252–2253) | 1 | **3.78**, the largest (2.39 at 0.25 s) | C_(j+1); from C₈ the completions, H (or F when `returned`), `int_S`, `int_Q` |
| N, the drawn row | saturation (2249) | 0.018 | below 10⁻³ | every stage exit |
| N and Pi | the chain's affinity (2250–2251) | 10⁻⁹ in A, 0 in C and D | small | every stage exit |
| The hold H | the release (2172–2186) | 1 | 1.0 | R, R_s, `int_Q@rel/<fate>`; F when `held` |
| R at a cell | its losses and the export's forward part (2262–2269, 2207–2208) | 1 | 1.0; 1.16 at C's cell (D1's return) | R, its monomers, `int_D`, the node's R, `int_E_fwd` |
| The monomers M, M2 | their routes' y (2262–2268) | 4 × 10⁻⁸ in A; 0.16 in C; 0.16 and 0.05 in D | \|inc\|/n: 0.04 (C); 0.09 and 0.24 (D) | R's loss, as a forcing term |
| R at the node | the backward part and the outside degradation (2204–2206, 2209, 2211–2220) | 1 | 2.01 at C's node, with **D1**'s 0.99 | the cell's R, the node's monomers, `int_E_bwd`, `int_D@deg_R_o` |
| The node's M | y_o (2213–2216) | 0.09 in C; tiny in A | \|inc\|/n: 0.16 | the node's R, as a forcing term |
| The coupling rows | the export's φ_E and e^a (2203, 2206) | φ_E up to 0.29; e^a ±1 | negligible (\|inc\|/n about 10⁻⁷) | the export's two parts |
| A site's shares | the next share update; carried to another site | convex: a weighted mean | 3.19, the filed share path | the site's labels, the destination's shares (**D2**'s share part) |
| A row's amount n | its labels, fl(n s) | s ≤ 1 | the row's bound | every label of that row (**D2**) |
| A's replacement event | births copied, rows and chains reset (2007–2092) | exact copies | – | g1's counters, where the copied rounding cancels |

**D1 in detail.** backward = forward · exp(x), where x is a difference of two potentials, each rounded at the magnitude
of R's `poly_mu_RT` (8208 in A, 11772 in C). So the backward part's relative error is up to 2¹³ u in A and 2¹⁴ u in C;
it was measured at 8224 u and 16280 u on invented potentials.

## 2. How the paths are bounded (`REVIEW.md` §7.2)

- **Summing the paths does not work.** Adding each path's inherited rate to a readout's own count, the rule D3 first
  used, cannot be completed.
  - Through the eight-stage chain each complex's 3.78 passes on with gain 1. A's node would reach about 67, above the
    ceiling of 64.
  - It also counts each error twice, since an error that flows downstream does not also stay where it was.
- **The model's premise, in the max-relative norm, bounds every path at once:**
  - **Stocks:** every stock's relative error is at most S F_max plus its forcing.
    - F_max = 3.78 ε per step at h, the stage complexes' fresh rounding and the largest of any stock. D1's 2.01 and
      D3's 1.0 lie below it.
    - The forcing is re-synthesis through the monomer rows, at most 0.05. It is argued, and its inputs are
      hand-entered.
  - **Counters** add their own accumulation, 1.0.
  - **The export's net** adds its parts' difference: (fwd + bwd)/net = 1.21 in C, at the declared rates' desk
  e^x = 0.095.
  - That figure is the node's quasi-steady β / (β + k_o (1 − e^(y_o))), a desk value from the inputs (the protocol's
    §4).
  - The review's script takes it as a hand-entered input.
  - **Labels** add the share path, whose errors combine convexly across sites.

## 3. κ_A = 6

**The needs on the filed count**, at h = 0.5 s:

| Readout | Need, in ε per step |
| --- | --- |
| C's `int_E@exp` (net) | 5.27 (5.10 to 5.43 for K = 16 to 18) |
| C's `int_E_bwd@exp` | 5.21 |
| every other counter | 4.78 to 4.83 |
| the stocks | 3.78 to 3.83 |

Every need is lower at 0.25 s, so h binds.

- **The lead's ruling: κ_A = 6.** It is the filed count's value with every inherited path, at the declared rates'
  e^x, which the derivation takes as it takes β and g.
- **At the registration's domain bound**, e^x ≤ e^−1.51, the net would need 6.09 (5.92 to 6.25). On the same filed
  count, that is above the filed 6.
  - CRITERIA.md §7 allows no filed value that an honest run can exceed (the ruling on F07, :475–476).
  - The lead's ruling takes the declared rates' desk e^x, as the derivation takes β and g, and records the bound's
    figure. The auditor may weigh the two.
- **A decay-aware count** gives rows about 1.4. It is tighter, and not relied on.

## 4. κ_L = 8

- **The share path** is the filed one: 3.19 ε per step.
- **The label's row** adds s_l times its row's rounding error, s_l δn (D2). That is the row's bound on κ_A's count with
  every inherited path: 3.83 at C's and D's R.
- **So** C's and D's R labels need 3.19 + 3.83 = 7.02 ε per step (6.85 to 7.18 over K = 16 to 18), and A's labels 6.97.
  This count cannot hold 7 at its own precision.
- **Why not restate the arrivals' bound.** Taking the share term's arrivals bound, 0.19 u, at its stated 6 × 10⁻⁴ would
  land at 6.84. That would choose a term after seeing the result.
- **The lead's ruling: κ_L = 8.** It is the filed count's value with every inherited path, the same rule as D2's.
- **A tighter count, not relied on:** the projection count gives labels about 5.33.

**Why the filed count, and not a tighter one** (the lead's ruling): κ_A 6 and κ_L 8 are the filed counting method's
values once the omitted terms are in. Switching to a tighter count now, where it would keep smaller values, would read
as fitting.

## 5. The values unchanged, and why the class does not reach them (`REVIEW.md` §7.1, §7.3)

- **κ_M = 128,** the code's declared domain. Σ_ℓ fl(n s_ℓ) − n = n (Σ s − 1) plus the products' roundings, so the row's
  inherited error cancels.
- **κ_I = 8.** Each identity holds for any extents, since each move is applied from one extent. An inherited error moves
  both sides alike.
- **κ_R = 7.** E3's physical series are bit for bit, so every inherited physical error is the same double in both runs.
  The share paths give 2 × 3.19 = 6.38.
- **FLOOR and p** are not propagated rounding.

## 6. The hold's order at the rehearsal's retry (`REVIEW.md` §6.5)

On the rehearsal's invented D world, the retry resolved `H@rel`, `int_Q@tx` and `E@tx` below the window.
- **At each fixed output** the hold converges at third order.
- **The deficit** is the C3 measure's max norm pairing two different outputs during the chain's start-up: the coarser
  difference falls at one output and the finer at another.
- **So** it is not a property of the engine's integration, and no constant rests on it.

## 7. The code check (`REVIEW.md` §7.4)

- **At main 4d40170f** every range that the review cites is the same text.
- **FR-58's L1** (`fr58-l1` at febcbd15) leaves the gene unit's share path the same text, and its other changes are
  inert in these worlds, which declare no label groups.
- **The landed FR-58 revision** is checked next.

## 8. What the change does, in both directions

**The units.**
- κ_A enters e_round for amounts, books and counters (CRITERIA.md:90–92), route 2's rounding term (:118) and every
  reported readout (reading 2, item 2).
- κ_L enters e_round for labels, removal records by label and survival counts.
- Against the 30 November note, each rises by two units of ε S_h s_y.
- C3's resolution threshold, 10 e_round, rises from 40 to 60 units at amounts and from 60 to 80 at labels.

**The judge's re-score of both rehearsal tables**, on invented worlds, at κ_A 6 and κ_L 8:
- **No verdict moves.**
- **9 of 710 readouts become unresolved:** three reported, and six judged:
  - C's `int_D@deg_R_o`, `int_D_row@R@space_0` and `int_E_bwd@exp`;
  - at the retry, A's `survival/tx_b/g0/w2/short_lived`, A's `label_R_s@cell_1/cell_1-g0-tx_b-w2` and C's `n_R@cell_0`.

**Effects on honest runs:**
- **Softer:** a C2 error within the added two units now passes, and an unresolved readout's order is no longer judged.
  That is the case for those six orders.
- **Stricter:** an unresolved readout whose C2 fails fails the run by §4.1 item 2 (:256–257), instead of taking the
  retry.

**Effects on plants:**
- **Sizing: none.** Every plant margin is formed at the ceilings (:484, §6.4).
- **Scoring:** τ_h is formed with the filed constants (amendment 1, item 13), so it is two units wider at the plants
  whose named check reads κ_A or κ_L. That makes their catches harder by those units.
  - **Read κ_A:** `Pa4`, `Pc3`, `Pd3`, `Pd4`'s C2, and `Pd5`'s amounts and `int_D@deg_R_b`.
  - **Read κ_L:** `Pa1`, `Pa3`, `Pc1`, `Pc2`, `Pc4`, `Pd5`'s labels, and `Pd6` through its counts.
- **How small that is:** the sizing puts each plant's largest planted distance at 640 units or more, so two units are at
  most 1/320 of it.

## 9. What the author read and ran

- **Read, as text:**
  - the lead's relays;
  - `REVIEW.md` §6.5 and §7, with §6's header, and not §6.2 to §6.4, whose per-step figures are withdrawn.
- **Opened no source.**
- **A search of a builder's file:** one search for the phrase "non-expansive" in the builder's draft constants note of
  29 November matched nothing, so none of its content was seen.
- **Ran,** on CPU 6 in a 4 GB scope:
  - the generator that writes this note from the 30 November one;
  - the check that parses both notes with the judge's `strictjson.load_path` (unchanged between d55d0dc8 and
    dc7090f5, sha256 d8f873a6…), which also refuses a planted duplicate key and a planted NaN, and diffs them leaf by
    leaf.
- **Git metadata:** the judge's tags and the commits that touch its `notes.py` (names and times, no content), to place
  the `-2` name against the tags.
- **Unpinned:** a one-line test of the relayed note pattern on the three names.
