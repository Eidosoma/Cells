# The readouts: names, units, definitions and scales

These names are the engine table's (TABLE.md) and your file's. The engine side writes the engine's
readouts (§1 to §2); the judge forms the host-side quantities (§3) itself from the table. You publish the
true value of every quantity.

## 1. Names

A quantity at a place is written `<name>@<place>`. A route, pool, chain, release or export is named by its
ID in `inputs.json`. A label is written after a `/`.

| Name | Unit | Definition |
| --- | --- | --- |
| `n_<row>@<place>` | fmol | The row's amount at the place |
| `H@<release>` | fmol | The hold |
| `C@<chain>/<j>`, j = 1 … 8 | fmol | The chain's stage complexes |
| `E@<chain>` | fmol | The engaged machines: Σ_j C_j, plus H where the machine is `held` |
| `F@<pool>` | fmol | The free machines |
| `W@<chain>` | fmol of residues | The residues in transit, r Σ_j (j − 1) C_j |
| `int_J_I@<chain>`, `int_S@<chain>`, `int_Q@<chain>` | fmol | Cumulative initiations, stage exits and completions (into the hold), from t = 0 |
| `int_Q@<release>/durable`, `int_Q@<release>/short_lived` | fmol | Cumulative releases into R and into R_s |
| `int_D@<route>` | fmol | A loss route's cumulative **net** loss, ∫ J_r (LAWS.md §2) |
| `int_D_row@<row>@<place>` | fmol | The row's summed net loss at the place, over its routes: exactly +0.0 at a row with none |
| `int_E@<export>` | fmol | The export's cumulative net transfer, ∫ J_E: the forward part's counter less the backward part's, formed within the row (TABLE.md §4) |
| `int_E_fwd@<export>`, `int_E_bwd@<export>` | fmol | Its cumulative forward and backward one-way parts, ∫ J⁺ and ∫ J⁻ |
| `rem_C@<chain>`, `rem_W@<chain>`, `rem_H@<release>` | fmol (rem_W: of residues) | The chains, residues and hold removed at replacements, cumulative from t = 0 |
| `replaced_removed_<row>@<cell>`, `replaced_supplied_<row>@<cell>` | fmol | The replacement's removed and supplied amounts of each row of the replaced cell, cumulative |
| `<counter>/g<k>` | fmol | Generation k's own counter (LAWS.md §6) for each of `int_J_I@tx_a`, `int_S@tx_a`, `int_Q@tx_a`, `int_Q@rel_a/durable`, `int_Q@rel_a/short_lived`, `int_D@deg_R_a`, `int_D@deg_R_s_a`, `int_E_fwd@exp_a` and `int_E_bwd@exp_a`, the counters the operator holds birth values for (the builder's B7); and `int_E@exp_a/g<k>`, formed within the row from the last two |
| `removed_<row>@<cell>/<label>` | fmol | The departing material recorded by label at replacements: each row's pre-event amount times its share, cumulative |
| `removed_H@<release>/<label>` | fmol | The emptied hold, recorded by label (at the base label, erratum E), cumulative |
| `label_<row>@<place>/<label>` | fmol | The membership class of that label at that place (LAWS.md §4) |
| `H_tx@<chain>` | pJ | Transcription's heat class, with no release term |
| `H_rel@<release>/durable`, `H_rel@<release>/short_lived` | pJ | Each fate's release heat |
| `H_deg@<route>` | pJ | A loss route's heat |
| `H_exp@<export>` | pJ | An export's heat |
| `G_minus_G0` | pJ | G(t) − G(0), LAWS.md §7 |
| `G_out`, `G_in`, `G_rem@<chain>` | pJ | Family A: the replacement's G^out and G^in, cumulative over events, and the operator's removed free energy, μ°_res RT (W + L H) at removal |

## 2. What each family publishes

**Family A** (places cell_0, cell_1, space_0):
- **Rows:** N, M, Pi, R and R_s at cell_0 and cell_1; Z and Zp at cell_1; R and M at space_0.
- **The books:** `H@rel_a`, `H@rel_b`; `F@pol_a`, `F@pol_b`, `E@tx_a`, `E@tx_b`; `C@tx_a/1` … `/8`,
  `C@tx_b/1` … `/8`, `W@tx_a`, `W@tx_b`; every counter of §1 for `tx_a`, `tx_b`, `rel_a`, `rel_b`, `deg_R_a`,
  `deg_R_s_a`, `deg_R_b`, `deg_R_s_b`, `deg_R_o`, `exp_a` and `exp_b`; `int_D_row` for R and R_s at each cell
  and R at space_0.
- **The replacement:** `rem_C@tx_a`, `rem_W@tx_a`, `rem_H@rel_a`; `replaced_removed_<row>@cell_0` and
  `replaced_supplied_<row>@cell_0` for N, M, Pi, R, R_s, Z, Zp, K and Y; every `<counter>/g0` and
  `<counter>/g1`; `removed_R@cell_0/<label>` and `removed_R_s@cell_0/<label>` for each of the eleven labels;
  `removed_H@rel_a/<label>` for each label.
- **Labels:** R's eleven at cell_0, cell_1 and space_0; R_s's eleven at cell_0 and cell_1.
- **Energy (reported):** every heat class, `G_minus_G0`, `G_out`, `G_in`, `G_rem@tx_a`.

**Family C** (places cell_0, space_0):
- **Rows:** N, M, Pi, R, R_s, Z and Zp at cell_0; R and M at space_0.
- **The books:** `H@rel`, `F@pol`, `E@tx`, `C@tx/1` … `/8`, `W@tx`; every counter of §1 for `tx`, `rel`,
  `deg_R`, `deg_R_s`, `deg_R_o` and `exp`; `int_D_row` for R and R_s at cell_0 and R at space_0.
- **Labels:** R's four at cell_0 and space_0; R_s's four at cell_0.
- **Energy (reported):** every heat class and `G_minus_G0`.

**Family D** (place cell_0):
- **Rows:** N, M, M2, Pi, R and R_s at cell_0.
- **The books:** `H@rel`, `F@pol`, `E@tx`, `C@tx/1` … `/8`, `W@tx`; every counter of §1 for `tx`, `rel`,
  `deg_R_a` and `deg_R_b`; `int_D_row@R@cell_0` and `int_D_row@R_s@cell_0`. In `D rate0` also
  `int_D@deg_R_s`.
- **Labels:** R's four and R_s's four at cell_0.
- **Energy (reported):** every heat class (in `D rate0` with `H_deg@deg_R_s`) and `G_minus_G0`.

**Not published, and not compared:** rows that no route of the family moves (K and Y everywhere; N, Pi,
Z, Zp and R_s at a node; Z and Zp at family A's cell_0; the bath), and their labels. They enter only the
engine-only equalities, in the engine's own table.

## 3. The host-side quantities, formed by the judge

| Name | Unit | Definition | The reference's value |
| --- | --- | --- | --- |
| `survival` of a cohort, at (t2, ts) | fmol, fmol and 1 | Its count Σ_q `label_<row>@q/<cohort's label>` over its places, at t2 and at ts, and their ratio; undefined at a zero count at t2 (erratum J, item 6) | The class summed over places at those times, and the ratio |
| `route2` of a cohort, at ts, per place and total | fmol | LAWS.md §9's host form on the engine's counters and rows | The class at that place at ts, and its sum over places |

A cohort's label is `<cell>-g<g>-<chain>-<w>`, and its places are LAWS.md §9's.

## 4. Scales

**The scale s_y of a quantity** is the magnitude of the terms it is formed from:
- the reference's accuracy requirement is ≤ 10⁻¹¹ s_y, on the reference's own solution;
- the judge's rounding term is formed from s_y on the engine's own series (CRITERIA.md §3.2).

| Quantity | s_y |
| --- | --- |
| An amount, the hold, an occupancy, a counter, a removal counter, a replacement record | max over the outputs of \|y\| |
| A generation's own counter `<counter>/g<k>` | max over the outputs of \|X\|, the cumulative counter it is formed from (with its birth value, the terms of LAWS.md §6) |
| A label, or a removal record by label, at a place | max over the outputs of its row's amount at that place (for `removed_H`, of the hold) |
| A survival count | max over the outputs of its row's amount summed over the cohort's places |
| `route2` of a cohort, per place and total | max over the outputs of the generation's own release counter into the cohort's fate |
| A survival ratio | 1 |
| A heat (reported) | max over the outputs of Σ_c \|H_c\|, over the run's heat classes |
| `G_minus_G0` (reported) | the heat scale, plus max over the outputs of Σ_rows n RT (\|μ°\| + \|ln(n/(V c°))\| + 1) over the rows whose term moves, plus max over the outputs of RT Σ_chains \|μ°_res\| (W + L H) |
| `G_out`, `G_in`, `G_rem@<chain>` (reported) | max over the outputs of \|y\| |

A row's term moves when a route in use in that run moves it, decided from the world, not from the numbers.

## 5. Judged, reported, not compared

**Judged,** in every family: every published row, the holds, every counter but those reported below
(each loss route's net loss, the summed losses, the completions, the releases and the exports' counters
among them), family A's removal counters, replacement records, generations' counters and removal records
by label, every label, `survival` and `route2`.

**Reported,** with their gaps, tolerances as CRITERIA.md §3 would form them, and observed orders:
- the stage complexes `C@<chain>/<j>` and the residues in transit `W@<chain>`: their resolved orders have
  left D271's window at these steps before (D334), and no control reads them;
- **the sums over a chain's stages:** the engaged machines `E@<chain>`, the free machines `F@<pool>`, the
  stage exits `int_S@<chain>` and the initiations `int_J_I@<chain>` (λ F integrated), with their
  generations' counters. Each sums the stage complexes' errors, whose signs differ by stage, so its
  observed order can leave the window as theirs can, and no reason keeps it inside. The machines identity
  (CRITERIA.md §3.4), which closes at rounding, still judges them, and C1 judges their `constant` entries;
- every heat class, `G_minus_G0`, `G_out`, `G_in`, `G_rem@<chain>`, and the energy identities (CRITERIA.md
  §3.6): no energy readout is judged (the lead's ruling on the plan's Q6).

**Why the rest stays judged** (the spec audit's F13): FR-38 v2 judged the same readouts (the completions
`int_Q@<chain>`, the holds, the releases, the fate rows, the losses and the labels) at the same judged
step, h = 0.5 s, and the same stage rate, v/r = 1/3 s⁻¹, and none of its runs was inconclusive (D381). The
exports' counters take the same three-stage update as those amounts (the builder's B8). The four sums
above are reported because a sum can also cancel its stages' errors, which v2's judged set did not
include.

**A reported series' `constant` entries are still judged bit for bit** (CRITERIA.md §3.1): "reported"
exempts a series from §3.2 and §3.3 only.

**Not compared, recorded only:** the rows of §2's last paragraph; the engine's `checks` and its own
ledgers at the end; and every other key of the table (TABLE.md).
