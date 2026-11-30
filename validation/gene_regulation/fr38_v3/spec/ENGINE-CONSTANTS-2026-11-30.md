# FR-38 v3's engine constants, second note (30 November 2026): their derivation

This is the derivation filed beside `ENGINE-CONSTANTS-2026-11-30.json` (CRITERIA.md §7). That note supersedes
`ENGINE-CONSTANTS-2026-11-29.json` before the registration tag.
- **Whose it is.** The builder derived the values from the code (question B11), and the author filed them on
  29 November. The non-builder reviewer then traced them again from `src/` at main 3cb45223, whose `src/` equals
  main's tip at the time of the review. It found:
  - **every value** of the 29 November note agrees with the code;
  - **two departures** in the derivations' text, D1 and D2. D2 changes a value, on the lead's ruling.

  The author files the result.
- **Why a new note.** CRITERIA.md §7 says that "a value that review changes is a new dated note" (:462–463). The
  judge reads the latest `ENGINE-CONSTANTS-<date>.json` (the lead), so its tag stands.
- **What it rests on.** The code and the registration's declared inputs (the lead's ruling on N03). No world was
  stepped and nothing was fitted. No output of a registered world is used or quoted.
- **The model of arithmetic** is the 29 November note's, unchanged:
  - u = 2⁻⁵³ and ε = 2⁻⁵²;
  - one rounded operation errs by at most u of its result;
  - errors add at most linearly over steps;
  - a half-step's gross move g is taken from the declared inputs at h = 0.5 s.

| Symbol | Key | 29 November | 30 November | Ceiling (CRITERIA.md §7) |
| --- | --- | --- | --- | --- |
| κ_A | `kappa_A` | 4 | 4, with D1's term in its derivation | 64 |
| κ_L | `kappa_L` | 5 | **6** (D2, the lead's ruling) | 64 |
| κ_M | `kappa_M` | 128 | 128 | 256 |
| κ_I | `kappa_I` | 8 | 8 | 64 |
| FLOOR | `FLOOR_fmol` | 10⁻²² fmol | 10⁻²² fmol | 10⁻²⁰ fmol |
| κ_R | `kappa_R` | 7 | 7 | 64 |
| p of `int_E_fwd`, `int_E_bwd` | `p_int_E_fwd`, `p_int_E_bwd` | 3, 3 | 3, 3 | – |
| κ_M's expected value | `kappa_M_expected` | 6, 2.5, 2.5 | 6, 2.5, 2.5 | – |

Only `kappa_L`, the two derivations of κ_A and κ_L, and `date`, `filed_by`, `engine_revision` and `status` differ
from the 29 November note. Every other key and string is carried over byte for byte, in the same order and form.

## 1. κ_A = 4, with the export's backward part (D1)

**The term the derivation left out.** The 29 November text gave "at most 1.03 eps for rows". That figure leaves out
the export's backward part.
- **How the code forms it:** backward = forward · exp(x) (`templated_polymerisation.py`:2209). x (2204–2206) is the
  difference of two potentials, each formed at the magnitude of R's `poly_mu_RT`, L μ°_res: 8208 in A and 11772 in C
  (2201, 2244–2245).
- **Its error:** each potential is rounded at that magnitude, and their difference is exact. So x carries an absolute
  error of up to one ulp of the potential, which exp turns into a relative error of the backward part:
  - up to 2¹³ u in A and 2¹⁴ u in C, not about 17 u;
  - measured at 8224 u and 16280 u on invented potentials in those binades.
- **Its size, in the note's linear model:**
  - bwd = β n_o, with β = 2.41 × 10⁻⁴ s⁻¹ in C from the declared inputs. So ∫ bwd dt ≤ β T max n_o = 2.6 max n_o.
  - At C's node row this adds 2¹⁴ u × 2.6 s_y over S_h = 21,600 steps: 0.99 ε per step.
  - So C's export rows need, per step: `n_R@space_0` about 2.0 ε; `n_R@cell_0` about 1.2 (the return arriving there);
    `int_E_bwd@exp` 1.38 (its increments sum to its own scale); and `int_E@exp` about 1.25.
  - The term is a total over the horizon, so per step it halves at the retry's 0.25 s, and h binds.
  - In A, β is at most 4.9 × 10⁻⁹ s⁻¹, so the term is below 10⁻³ ε per step. D has no export.
- **The other rows** need about 1.0 ε per step (at most 1.04): 17 g stays below 0.03 once g is counted both in and out
  at a node, as the review points out.
- **The value stands.** The largest need is still the engaged machines', 3.8 ε per step through the stage complexes
  at g = 0.17 (the reviewer's own count gives 3.78 at g = 0.1636). So κ_A = 4.

## 2. κ_L = 6 (D2; the lead's ruling)

**The filed count, corrected by D1.**
- The share path gives 3.2 ε per step: three per-label roundings per share update and at most 0.19 u for the
  arrivals' own error, over two updates per step.
- The label's own row then adds s_l times its row's rounding error, s_l δn, which is κ_A's row figure at that place:
  - about 1.0 at most places;
  - 1.2 at C's `cell_0`;
  - about 2.0 at C's `space_0`, where the backward part leaves the node with the node's shares (D1).
- So C's `space_0` labels need 3.2 + 2.0 = 5.2 ε per step, above the filed 5.
- **The lead's ruling is κ_L = 6.** It is the corrected count's value, not a raise toward the ceiling.
  - CRITERIA.md §7 allows no filed value that an honest run can exceed (the lead's ruling on F07).
  - A registered bound that left out a path has failed an honest engine before (D442). A value established by
    both counts below avoids that risk.

**The arrivals' bound, reworded** (the review's smaller point).
- The 0.19 u is bounded with the arrivals' move taken against the label's scale s_y, which e_round uses. That move is
  about 6 × 10⁻⁴ per half-step.
- Against the node's current amount the move is not small at t = 0, when the node is at the trace: about 4 in A and 9
  in C. So the bound is stated against s_y.
- Nothing changes with this wording.

**A tighter count, on which the value does not rely** (the reviewer's own derivation).
- **The projection:** the normalization projects each update's per-label rounding vector onto zero-sum vectors at the
  next update. Zero-sum errors are then carried with a factor of at most 1, convexly across sites through the
  transfers.
- **The bound:** a label's carried error per update is then at most 6 u s_l (1 − s_l) ≤ 1.5 u of its row. That is
  1.5 ε per step from the normalization.
- **At C's node** this gives about 3.5 ε per step with the row's own.
- So κ_L = 6 holds under both counts: the filed count's 5.2 and the projection count's 3.5.

## 3. The values unchanged

The reviewer confirmed each against `src/` at 3cb45223:
- **κ_M = 128,** a code fact: `SHARE_ULPS` (`label_shares.py`:66), the share-sum check applied at every step's end
  (:221–229).
  - **The expected value (N_ℓ + 1)/2** is confirmed from the compiled program, which forms the division as one
    reciprocal and a product.
- **κ_I = 8.**
  - **The count:** the largest is still the per-producer identity's, 8 accumulators.
  - **Why D1 does not enter it:** the backward part's error is the same double in the rows and in the counters, since
    the extents feed both, so it cancels in every identity.
- **FLOOR = 10⁻²² fmol:** `FLOOR_FMOL` (`templated_polymerisation.py`:326).
- **κ_R = 7.**
  - **Why D1 does not enter it:** E3's physical series are bit for bit, so the backward part's error is the same
    double in both runs.
  - **The count:** a label can differ only through the two runs' share paths, 2 × 3.2 = 6.4 ε per step.
  - **The projection count** gives 2 × 1.5 = 3.0 ε per step; the value does not rely on it.
- **p = 3 for `int_E_fwd` and `int_E_bwd`:** the counters accumulate the same SSPRK(3,3) extents as the state.

Their derivation strings are the 29 November note's, unchanged.

## 4. What the change does

κ_L enters the rounding term e_round = κ_L ε S_h s_y of every label, removal record by label and survival count
(CRITERIA.md:90–92). The change is **looser by one unit,** ε S_h s_y, at those readouts:
- their C2 tolerance τ is wider by that unit, and so is a survival ratio's tolerance, which is formed from its counts'
  τ;
- C3's resolution threshold, 10 e_round (:135–139), rises from 50 to 60 units there. A readout is resolved only where
  both step differences exceed it, so one whose smaller difference lies above 50 units and at most 60 is now
  unresolved, and its order is reported, not judged.

Reported readouts take κ_A (reading 2, item 2), so the change does not reach them.

**An honest verdict can depend on it,** mostly in the softer direction:
- **Softer:** a label, removal record by label or survival count whose error at h lies within the added unit now
  passes.
- **The C3 band, both ways.** A readout whose smaller step difference lies above 50 units and at most 60 is now
  unresolved:
  - where its C2 passes, its order no longer makes the run inconclusive (softer);
  - where its C2 fails, the run now fails by §4.1 item 2 (:256–257), where before it took the retry (stricter).

**The plants:**
- **Their sizing does not move.** Every plant margin is formed at the ceilings (CRITERIA.md:484, §6.4), so no plant's
  sizing depends on the filed values, and none is enlarged or replaced.
- **Their scoring does read the filed constants.** A plant's τ_h is formed with them (amendment 1, item 13, Q21). So at
  the plants whose named check reads κ_L, τ_h is wider by the same unit, and a C2 catch is harder by it. Those plants
  are `Pa1`, `Pa3`, `Pc1`, `Pc2`, `Pc4`, `Pd5` at R's labels, and `Pd6` through its counts.
- **Where a plant's score can move:** only where, at one of its entries, one of these lies within that one unit of
  τ_h:
  - the planted distance from the reference;
  - the honest distance (R01's condition);
  - the reported planted distance (the sizing guard).
- **How small the unit is:** the sizing puts each such plant's largest planted distance at 10 × 64 = 640 units or more
  (§6.4, at κ_L's ceiling of 64), so one unit is at most 1/640 of it.

## 5. What the author read and ran

- **Read, as text:**
  - the lead's relay of the review;
  - the review's record (`REVIEW.md`), its header and its Duty 1 only.
- **For form only:**
  - the rotor's constants `.md` on main;
  - the judge's strict reader, `strictjson.py`, alone, from `fr38-v3-judge` at d55d0dc8 (sha256 d8f873a6…).
- **Opened no source,** and none of the builder's files.
- **Ran,** on CPU 6 in a 4 GB scope:
  - the generator that writes this note from the 29 November one;
  - a check that parses both with `strictjson.load_path`, which also refuses a planted duplicate key and a planted
    NaN, and diffs the two notes leaf by leaf with their types;
  - the sums above.
