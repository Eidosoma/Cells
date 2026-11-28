# A passive fluorescence reader over regional amounts (FR-66): design note

**Status: a design, written 25 November 2026 at main 0767867f on branch `fr66-design`, answered by the user on
28 November 2026 (D430; §11), and built on branch `fr66-build`.** Integration grants no acceptance (D143). The design
is this note's proposal; **S** marks its readings of the request. Its IDs are respelled after the ID move (D345, D346);
its paths are unchanged.

**The request:** FR-66 in [FEATURE_REQUESTS.md](FEATURE_REQUESTS.md), medium priority (the user; logged in D372).

**Engine models:** the reader runs none, so under AGENTS.md the milestone is tooling, which needs the user's approval
(Q2; given in D430). It reads amounts that a run saved. Its real-export row (§7, G) reads the run that
`tests/unit/test_region_readouts.py` already makes: `cells.model.resolved_pump_composite@1` over
`cells.model.resolved_pump_tissue@3`, with `cells.operator.cell_owned_compartments@1`,
`cells.operator.scheduled_species_exchange@1` and `cells.operator.scheduled_species_turnover@1`. Row F parses, and does
not run, FR-33's first-test world, with `cells.operator.neutral_arrival_labels@1`.

**The numbers** come from four host-only probes, on CPU 4 under the timed lock. No program was compiled and no world
run. Scripts and logs: `/mnt/workspaces/Cells/fr66-design-20261125/` (A `probe_exports`, B `probe_numbers`,
C `probe_builder`, D `probe_observed`).

## 0. Summary

| | |
| --- | --- |
| **The reader** | Two host modules in `src/cells/assays`: regional amounts as typed values, and masks that read them against a prebleach state. With Q1 (b), a third that forms bright amounts from a saved run. No engine state, no ID, no registration (§2) |
| **The reading** | Per mask and row: the signal Σ_r w_r a_r, its prebleach Σ_r w_r p_r, and their ratio (§3) |
| **Region order** | The region IDs travel with the masks, the amounts and the prebleach state. A keyed export is read by ID, in its own list's order. The reader compares the three sequences and never reorders (§3) |
| **Amounts** | fmol as saved. Concentrations become fmol in one constructor, once, each row at its own volume (§4.1) |
| **Bright** | A species and its named labels: amount × share at each node, then summed over the region's nodes (§4.2) |
| **Prebleach** | A required argument, with its own region IDs and a declared source (§4.3) |
| **Tests** | Rows in `test_region_readouts.py`: about 4 s, no world compiled. Mask [1, 1, 1] sees none of the region plants and almost none of the weight plants, so they are judged on [1, 0.5, 0] (§7) |
| **Registered comparison** | None (§8) |
| **Price** | 1.05–1.2 agent-days as recommended (§9). Five questions (§10) |

## 1. What exists, and what the design has to meet

**FR-33's exports are validation code.** `validation/regions/readouts.py` has `region_rows` (a species row) and
`label_nodes` (one label: amount × share).
- Both return dictionaries in fmol, keyed by node ID. There is no file format, and no concentration.
- Both take a list of in-memory states, one per accepted step, not a saved run.
- Nothing in `src` imports `validation`, and the installed package ships `src` only. So a reader in `src` cannot call
  them, but it can read their dictionaries by key (§3).

**A saved run already holds the inputs,** at its observed rows: `observed_amount` [row, species, cell] and
`observed_extracellular_amount` [row, species, node] in fmol, with `observed_label_share` and
`observed_label_outside_share`. Bright amounts formed from these columns equal `label_nodes`'s bit for bit (D, with the
composite's host observer on synthetic states).

**Concentrations,** in the composite family, are readouts of the volume changers only: water's `cell_concentration_mM`
and `extracellular_concentration_mM`, and the lumens' `lumen_concentration_mM`. Each stands beside its volume column.

**Found by the probes:**
1. **A dictionary's order is not the export's.** JSON written with sorted keys keeps the `nodes` list and reorders
   `node_fmol` (A).
2. **`label_nodes` lists held baths.** FR-33's first test gives `bath` 2e-9 fmol: a held composition times a nominal
   1 pL, not an inventory (A).
3. **The label FR-33's first test reads is its base label** (C). So the base may be bright, though it also takes every
   arrival outside a window, and a wash's buffer (FR-44).
4. **An empty region need not be exactly zero.** That test's receiver starts at 1e-9 fmol of label, the trace (A). A
   receiver-only mask passes the zero check, and at the recorded end value, 0.1648 fmol (7d70d63b), it would read about
   1.6e8 (Q3).
5. **Every FR-33 example region is 1 pL,** where a missing or repeated conversion changes nothing (B).

## 2. Where it lives

- **`src/cells/assays`,** whose docstring says "Passive task readouts, separate from physical simulation and
  accounting", beside FR-38's reader (D284) and `VoltageReadout`.
- **Why `src`:** it computes a consequence of a run for users, and it ships with the package. `validation/` holds
  drivers and independent checks. D371 split FR-52 the same way: the feature in `src`, the independent reader in
  `validation/`.
- **The modules (D142):**
  - `regional_amounts.py`: `RegionalAmounts`, `RegionalState` and the conversion;
  - `fluorescence.py`: `CollectionMasks` and its `read`;
  - `bright_amounts.py`, with Q1 (b): the bright selection.
- **What they import.** The package imports only the standard library, NumPy and SciPy today, and the first two modules
  add only `clock_instants`, which loads no JAX. The third reads the definition, the label owner and the contract, so it
  brings in the operator layer. It stands alone, and nothing in the first two loads it.
- **Passive by construction.** Nothing else in `src` imports `cells.assays` (checked at 0767867f). The reader writes to
  no input, and no definition, checkpoint or run file names it. Like any `src` landing, it changes the source identity
  that checkpoints record. It changes no program and no saved number.
- **No ID.** None of the readers in `cells.assays` has one, and no registry would hold it. The rename's closed family
  list has no readout family, and a new word goes to the user (D371). So the rename's table gains no row.
  `bright_amounts` finds the label owner by its `LABEL_OWNER` flag, so it names no ID either.
- **Nothing is retired.** FR-33's exports keep their form and their place.
- **Extending it:** an optic that is linear in the regional amounts is another set of fractions. A background, a
  nonlinear detector or a mask that moves is another reader over the same `RegionalAmounts`.

## 3. The interface

```python
amounts = RegionalAmounts.from_export(ids, times_s, amounts_by_id, source)  # FR-33's: its ID list and its dictionary
amounts = RegionalAmounts(region_ids, times_s, amounts_fmol, source)  # an array, [row, region]
amounts = RegionalAmounts.from_concentrations(region_ids, times_s, concentrations_mM, volumes_pL, source)
before = RegionalState(region_ids, amounts_fmol, source)  # [region]; also from_export and from_concentrations
before = amounts.state(time_s)  # a named row (Q4)
masks = CollectionMasks(region_ids, {mask_id: fractions})  # one fraction in [0, 1] per region
reading = masks.read(amounts, prebleach=before)
# Q1 (b): from a run's observed columns; regions is an ordered sequence of (region ID, its nodes).
amounts = bright_amounts(spec, columns, species, labels, regions)
```

- **Values** are frozen and keep read-only float64 copies. `read` takes only these types, so an array without its IDs is
  refused.
- **The record** gives the region IDs, the times, both sources and `not_modelled` (§6). For each mask it gives the
  fractions, `weighted_bright_fmol` [row], `weighted_prebleach_fmol` and `ratio` [row] (0.625, not 62.5). It holds
  plain floats, strings and tuples, as FR-38's records do.
- **Arithmetic.** Each sum is `math.fsum` of the products, so region order cannot change it. No term is negative, so
  nothing cancels: the ratio is within 5 u of exact (u = 2⁻⁵³; 3.2 u was the largest of 20,000 random cases, B).
- **The order check.** The three `region_ids` must be equal as sequences. A refusal names the input, the first position
  that differs and both IDs. Equal sets in another order are refused too, as FR-66 asks.
- **What ties an ID to its numbers:**
  - `from_export` reads the dictionary by key, in the order of the export's own list (`nodes`, `cell_nodes`), and
    refuses keys that are not that list. So FR-33's `label_nodes` and `region_rows` feed the reader directly. A node
    outside the measurement is a region at fraction 0.
  - Q1 (b) resolves each region's nodes in the definition, in the order of `regions`.
  - An array's IDs are the caller's word. There the reader can only compare the declared sequences.
- **Units:** fmol, pL, mM and s. 1 mM × 1 pL = 1 fmol, so the conversion has no factor to get wrong, only a volume to
  miss or repeat.
- **`state(t)`** takes the row at the same instant (`clock_instants.same_instant`), with no interpolation.

## 4. A region's amount

### 4.1 Amounts or concentrations, and the volume at that row

| The export holds | What happens |
| --- | --- |
| Amounts (fmol) | Read as they are. No volume enters, so a region that swells keeps its signal |
| Concentrations (mM) | `from_concentrations` multiplies each by its region's volume at the same row, once, when the value is made, and `source` says so. `read` never converts, so nothing is converted twice |

- **When the volume changes,** each row takes its own. The volumes must have the concentrations' shape, [row, region].
  One volume per region is refused, never broadcast. A caller with a fixed volume writes it out per row. The reader
  cannot tell a fixed volume from a stale one, so this makes the choice visible but does not check it.
- **The row's volume** is in the same saved row: water's `cell_volume_pL` and `extracellular_volume_pL`, the lumens'
  `lumen_volume_pL`, or the run view's `view_volume` and `view_extracellular_volume`. Without a volume changer it is the
  definition's `volume_pL`.
- **The prebleach state** has its own concentrations and volumes.
- **A region of several nodes** is converted at each node, never as a mean concentration times a summed volume. Its
  nodes can be given as regions at one fraction, since subdividing a region keeps its signal (row B).
- **For a Cells run,** use the amounts, which are native. c = n/V read back as c × V is within 2 u of n (B).
- **At an event,** the row saved at the event's time holds the state before it.

### 4.2 The bright label

- **The selection** is a species and one or more of its labels, each named once. At each node and row the bright amount
  is the sum, over those labels, of the species' amount times the label's share (FR-42). A region's is the sum over its
  nodes, never its total times a mean share. `label_nodes` gives one label at every node. `bright_amounts` (Q1 b) adds
  the labels and the nodes, and what follows says what it refuses.
- **The base label** may be named, and `source` then says so. It holds the initial material not declared otherwise,
  every arrival outside a window, and a wash's buffer (FR-44). With a bright base, an unlabelled buffer would be read as
  bright.
- **After a wash** the bright amount is the row's amount times its diluted share, as FR-44 leaves it. After a
  replacement the region holds the newcomer's material, at its label.
- **Cumulative records are not signals:** `label_removed_fmol`, `label_outside_removed_fmol`, and FR-33's loss and
  transfer columns. Only levels are read.
- **Material off the nodes.** Beside the label owner, only a pool reporter's pools hold a labelled species off its
  nodes (today, the gene unit's release hold). `bright_amounts` refuses such a species, through the contract's
  `label_pools`, and takes labelled species only, for this reason. The owner already refuses operators that close or
  retire slots.
- **One species per selection.** A plain species row used as a label, or bright material in a second species, is given
  as arrays, and `source` says what they count.

### 4.3 The prebleach state

- **Required,** keyword-only, with no default. Its `source` is a nonblank string that the record repeats.
- **Why row 0 cannot serve.** The engine has no bleach event
  ([LABELLED_PROTEIN_READOUTS.md](LABELLED_PROTEIN_READOUTS.md)). A trajectory that starts at light-off starts from
  shares the caller declares, already bleached. (S: "light-off" is when the bleaching light is switched off.)
- **The light-off case** supplies one of these:
  1. a row of another run of the same regions, before the bleach: `other.state(t)`;
  2. the whole species at the light-off row, with every label selected. This assumes that all of it was bright, and that
     nothing moved or turned over during the bleach. It is a row of the same trajectory, so it depends on Q4;
  3. declared or measured amounts.
- **A named row says that it is one.** `state(t)` writes the source itself, "the row at t of" the amounts' source. So
  the record calls it a reference row, whichever run it came from, and never a prebleach measurement.

## 5. What it refuses

| Refused | Where, and what the message names |
| --- | --- |
| **The masks' or the prebleach state's region order differs from the amounts'** (FR-66) | `read`: the input, the first position, both IDs |
| **A fraction outside [0, 1] or not finite** (FR-66), or a boolean | `CollectionMasks`: the mask, the region, the value |
| **A zero selected prebleach signal** (FR-66) | `read`, before any row is read: every such mask (Q3, Q5). An all-zero mask is one |
| A keyed export whose keys are not its ID list | `from_export`: the missing and the extra IDs |
| No prebleach state, or one that is not a `RegionalState` | `read` |
| Repeated or blank region or mask IDs; no region or mask; a wrong number of fractions | The constructors |
| Amounts negative or not finite, or not [row, region]; times not finite and strictly increasing; a blank source | The constructors |
| Concentrations and volumes of different shapes; a volume not finite and positive; a negative concentration | `from_concentrations` |
| A time that no row, or two rows, hold | `state` |
| An unknown species, label or node; a repeated label; a node in two regions; a held bath; a species with a pool; columns cut by a recording subset (their last axis is not the definition's) | The bright selection, Q1 (b) |

**Not refused:** a ratio above 1, since bright material can flow in or be made.

## 6. What it does not model, and what is not claimed

- **Not modelled:** bleaching, during or before the trajectory; point spread; background; detector gain, noise or
  saturation; quenching, maturation or spectral overlap; exposure time (each row is an instant). Every bright molecule
  is equally bright, and the fractions are fixed in time.
- **A fixed focal volume** reads a concentration, not an amount. It is another reader.
- **Not claimed:** agreement with any measured trace, a scale from fmol to counts, or that a fraction or a prebleach
  state is right. Those are the caller's inputs.

## 7. Tests (D224)

**The file:** `tests/unit/test_region_readouts.py` (tier 2, 38.76 s of the 90 s cap). It already holds FR-33's exports
and a host-only section. The rows add about 4 s, 2.7 s of it one parse and bind (C), and compile nothing. A `src`
landing runs tiers 1 and 2, so tier 2 loses no coverage there. The lead may instead put rows A to E beside FR-38's
reader (`test_transcription_sites.py`, tier 1, 0.87 s), since they load no JAX.

| Row | What it checks |
| --- | --- |
| A. Acceptance | FR-66's table as a light-off trajectory: row 0 is the request's later state, and row 1, [0.50, 1.25, 0.75], moves 0.25 fmol from region 2 to region 1. [1, 1, 1]: 2.50 / 4.00 = 0.625 at both. [1, 0.5, 0]: 1.00 / 2.00 = 0.5, then 1.125 / 2.00 = 0.5625. Signals, prebleach and ratios, exactly, from arrays and from keyed exports read back from sorted JSON, with IDs whose sorted order swaps regions 2 and 3 |
| B. Invariance | Half the prebleach everywhere reads 0.5 through both masks. Region 2 split (0.25 + 1.25, prebleach 0.5 + 1.5) gives the same signals exactly; a split that is not dyadic, within 5 u |
| C. Concentrations | Volumes [0.5, 4, 2] pL, then [1, 5, 0.5]: A's values, exactly |
| D. Refusals | Each of §5's, by its message |
| E. Unchanged | Every input array's bytes, before and after two reads through both masks; the two readings are equal. An on/off twin would be vacuous for a pure reader (FR-52's first reading) |
| F. Bright (Q1 b) | Against `label_nodes`, bit for bit, on FR-33's first-test world, parsed and not run, with synthetic states. Two labels; the base named in `source`; a held bath, a shared node and a planted pool refused |
| G. Real export | `region_rows` on the module's own run, through `from_export` and two masks, against the sums of its own rows. Every state's bytes are unchanged |

**The plants** (B; row A's times 0 and 1; true values 62.5 and 62.5% through [1, 1, 1], 50 and 56.25% through
[1, 0.5, 0]):

| Plant | [1, 1, 1] reads, % | [1, 0.5, 0] reads, % |
| --- | --- | --- |
| Weights squared | 62.5, 62.5 (blind) | 41.67, 54.17 |
| Prebleach left unweighted | 62.5, 62.5 (blind) | 25, 28.125 |
| Weights divided by their sum | 62.5, 62.5 | 50, 56.25: only the amounts catch it (0.667 and 1.333 for 1 and 2 fmol) |
| The mean of regional ratios | 58.33, 62.5 | 41.67, 54.17 |
| Regions 2 and 3 swapped in the amounts (a dictionary's order, or the IDs ignored) | 62.5, 62.5 (blind) | 31.25, 43.75 |
| The same, in the prebleach too | 62.5, 62.5 (blind) | 41.67, 58.33 |
| Prebleach taken from row 0 | 100, 100 | 100, 112.5 |
| Converted twice, both states | 72.62, 67.86 | 69.44, 80.56 |
| Converted twice, the amounts only | 190.6, 178.1 | 156.25, 181.25 |
| Never converted | 41.67, 75 | 30.56, 27.78 |
| Row 0's volumes at every row | 62.5, 106.25 | 50, 37.5 |
| Converted in place | Row E: the caller's array changes, and the second read differs | |

So the rows are judged on [1, 0.5, 0], and they assert the amounts as well as the ratio. The volumes are not 1 pL. The
dimming check is weak alone: it reads 50% through both masks with squared or normalised weights, a mean of regional
ratios, regions swapped in both states, or both states converted twice or never (D).

## 8. Registered comparison: none needed

The reader is a weighted sum and a ratio over declared inputs. It has no law, no physics and no fitted value, and its
closed form is FR-66's own table. An independent reference could only repeat that sum. A study that later scores a
measured trace through it names the reader, the masks and the prebleach source in its own registration (D308: a
registration names a reader that exists at its tag).

## 9. Cost and order (S)

| | Agent-days |
| --- | --- |
| The typed values, the masks and the refusals | 0.3 |
| The bright selection, Q1 (b) only | 0.25–0.3 |
| Rows and plants (Q1 (a): 0.2–0.25) | 0.25–0.3 |
| Documents: the FR index, PROGRESS, a pointer in LABELLED_PROTEIN_READOUTS.md | 0.05 |
| Gate and landing | 0.2–0.25 |
| **In all** | **1.05–1.2; Q1 (a): 0.75–0.85** |

FR-38's observation layer, a larger reader, was priced at 1–1.25. The landing takes the full gate, since `src` changes
(D229), and may ride in a stack. It comes after the rename: the code holds no ID, but the test file does, and the rename
rewrites it.

## 10. Questions for the user

Q1 and Q2 decide the scope and whether the build may start. Q3 to Q5 settle details.

**Q1. Are the bright amounts formed in `src` too?**
- (a) No. FR-33's `label_nodes` forms them, and `from_export` reads its dictionary. 0.75–0.85 agent-days. The modules
  import no engine code. `label_nodes` needs every accepted state in memory, so a saved run or an installed package has
  no maintained path. The caller adds several labels, and keeps held baths and pools out.
- (b) Yes, as well: `bright_amounts`, for labelled species, over a run's saved columns. 1.05–1.2 agent-days. It is the
  first module in `cells.assays` to read the definition and the operator layer. `label_nodes` stays in `validation/` as
  its independent check, as FR-52's trace reader does.
- (c) Move FR-33's exports into `src`. The Lean lane's claims cite their lines, and the limit on saved runs stays.
- **Recommended: (b).** FR-66's path from a saved run to a reading is then whole, and held baths, pools and unknown
  nodes are refused in code.

**Q2. Approval as tooling** (AGENTS.md: a milestone that runs no engine model).
- (a) Approve it. Its real-export row reads a run that already exists.
- (b) Give it a compiled world of its own, at about half a minute of tier 2 (one such file takes 27.9 s).
- **Recommended: (a).**

**Q3. A floor for the prebleach signal?**
- (a) Refuse exactly zero, as FR-66 says.
- (b) Also refuse a signal at or below a floor the caller declares, 0 by default. An empty region may hold a trace
  (§1, 4).
- **Recommended: (b).** The default is FR-66's rule.

**Q4. May a named row of the same trajectory be the reference?**
- (a) Yes, when the caller names its time, and the record calls it a reference row. It has two uses: the whole species
  at the light-off row (§4.3, 2), and a trajectory with no bleach, read against its own first row (a decay, say).
- (b) Never. The reference is another run's row or declared amounts, and §4.3's 2 goes.
- **Recommended: (a).** FR-66 excludes it "by default", and (b) can be got round by copying the numbers.

**Q5. What does a zero prebleach signal refuse?**
- (a) The whole call, naming every such mask.
- (b) That mask only, with its reason, as FR-38's reader withholds an incomplete sample (832bb821).
- **Recommended: (a).** The masks and the prebleach state are declared, so this is a declaration error, not missing
  data.

## 11. Answers (28 November 2026, D430)

The user answered on 28 November 2026: **1b 2a 3b 4a 5a**, each as recommended (D430, item 2). FR-66 is one of the three
small builds that go first, in one stack with FR-56 and FR-60, ahead of FR-61/62 and the high items.

| | Answer | What it fixes in the build |
| --- | --- | --- |
| **Q1** | **(b)** | `bright_amounts.py` forms the bright amounts in `src`, from a run's saved columns. FR-33's `label_nodes` stays in `validation/` as its independent check (row F) |
| **Q2** | **(a)** | Approved as tooling: the user's explicit approval under AGENTS.md, given in D430. The reader runs no engine model; row G reads the run the test file already makes |
| **Q3** | **(b)** | `read` takes a floor for the prebleach signal, declared by the caller, 0 fmol by default. A mask whose weighted prebleach is at or below the floor is refused, and the record states the floor. With the default this is FR-66's own rule |
| **Q4** | **(a)** | A named row of the same run may be the reference. `state(t)` marks the state it returns, and the record calls it a reference row from that mark, never from its source string. A state made from numbers is a supplied one |
| **Q5** | **(a)** | A prebleach signal at or below the floor refuses the whole call, before any row is read, and the refusal names every such mask |

**D430's general rule.** A claim that is an identity or a closed form needs no registered comparison, provided an agent
who is not the builder evaluates it as an independent acceptance, and a plant shows that the check can fail. So §8
stands, and the lead starts the acceptance. Each identity row of §7 (A, B, C, E, F and G) ships with its plants:
- each plant breaks the reader's own code through a seam that the test patches;
- the check that the honest row passes must then fail;
- every check sees at least one plant, and checks assert the signals and the prebleach as well as the ratio, since
  [1, 1, 1] and the dimming check are blind to most plants (§7).

The refusals (row D) are checked by their messages.

**Read again at main a4005274** (the deltas since 0767867f):
- **The ID move** (D345, D346) has landed. This note's IDs are respelled, and the code holds none.
- **FR-44's step 3** (D327, D424) admits `cells.operator.site_occupancy@1` beside the label owner only where it writes no
  labelled species. A site's pools therefore still hold no labelled material, and the pool reporters (`label_pools`)
  remain the only holders of a labelled species off its nodes (§4.2).
- **Nothing else this note reads has changed.** `src/cells/assays`, `validation/regions` and the test file changed only
  in the ID move. Nothing in `src` imports `cells.assays`, and neither `cells` nor `clock_instants` loads JAX.

## 12. As built (28 November 2026, branch `fr66-build`)

**The modules** in `src/cells/assays`. The package's `__init__` stays import-free, and the first two modules load no
JAX (checked in a fresh process).

| Module | What it holds |
| --- | --- |
| `regional_amounts.py` | `RegionalAmounts(region_ids, times_s, amounts_fmol, source)`, with `from_export(ids, times_s, amounts_by_id, source)`, `from_concentrations(region_ids, times_s, concentrations_mM, volumes_pL, source)` and `state(time_s)`. `RegionalState(region_ids, amounts_fmol, source)`, with `from_export(ids, amounts_by_id, source)` and `from_concentrations(region_ids, concentrations_mM, volumes_pL, source)`; its `reference_row_s` is set only by `state(time_s)`. It imports NumPy and `clock_instants` only |
| `fluorescence.py` | `CollectionMasks(region_ids, {mask: fractions})` and `read(amounts, *, prebleach, floor_fmol=0.0)`, with `NOT_MODELLED` |
| `bright_amounts.py` | `bright_amounts(spec, columns, species, labels, regions)`, over the saved columns that `records/io.write_run` names (for instance, `np.load` of a run's `trajectory.npz`) |

**The record** holds `region_ids`, `times_s`, `amounts_source`, `prebleach_source`, `prebleach_kind` ("reference row"
or "supplied state"), `prebleach_row_s`, `prebleach_floor_fmol`, `not_modelled` and `masks`. Each mask gives its
`fractions`, `weighted_bright_fmol` [row], `weighted_prebleach_fmol` and `ratio` [row].

**Choices the sketch of §3 left open:**
- **Region and mask IDs** are nonblank strings, since the definitions' node IDs and JSON's keys are strings.
- **Regions for `bright_amounts`** are (ID, nodes) pairs. A mapping, or a string where a sequence is due, is refused,
  since a string would be read as its characters.
- **The label positions** come from the owner's own declaration of its axes: the sets of its share fields' first two
  axes (`view_sets`, through its `STATE_AXES`), which the run view reads too. They hold the derived lists, so
  amendment G's producer labels are included.
- **Every indexed axis is checked** against the definition: the rows, the species, the labelled species, the label
  slots, the cell slots and the outside slots. A recording subset can cut any set.
- **A state's mark.** Only `state(t)` sets `reference_row_s`, since the record's kind is a claim about where the
  numbers came from. The constructor refuses the mark by name, given by keyword or by position, and so does
  `dataclasses.replace` of a reference row, which passes the mark back to the constructor. A state made from the same
  numbers is a supplied one, whatever its source says.
- **Finite readings only.** A reading that is not finite (a signal, a prebleach signal or a ratio) refuses the whole
  call, naming each such mask and what of it is not finite. A subnormal prebleach signal passes the default floor of
  0 and makes the ratio inf. A sum beyond the float range is inf, which `math.fsum` would raise instead.

**The tests,** in `tests/unit/test_region_readouts.py`, add 37 tests and compile nothing. The file now holds 46.
- At 2da2465c, with 40 tests, the file measured 38.50 s cold (`test_tiers.py measure`, CPU 2). The record has
  38.76 s for 9. On a quiet CPU 2, main's file ran in 37.4 s.
- FR-66's own tests take about 0.5 to 1.1 s in all (pytest's durations). Rows F and H each parse and bind a first-test
  world, about 0.2 s each.
- Each identity check is one function (`CHECKS`). Each plant replaces one seam of the reader with a wrong form, and must
  fail a check that the honest code passes (`PLANTS`, one test ID per pair). The refusals are checked by message.

| Plant (its seam) | Checks it fails |
| --- | --- |
| Weights squared (`fluorescence._weighted`) | A, B, G |
| Weights divided by their sum (`_weighted`) | A, B, G: through the amounts |
| Prebleach left unweighted (`fluorescence._mask_reading`) | A, B (the dimming) |
| The mean of regional ratios (`_mask_reading`) | A, B (the split) |
| Prebleach taken from row 0 (`_mask_reading`) | A, B (the dimming) |
| A keyed export read in its dictionary's order (`regional_amounts._by_id`) | A: both states keyed, and the amounts alone |
| Converted twice; twice, the amounts only; never; row 0's volumes at every row (`regional_amounts._fmol`) | C |
| Converted in place (`_fmol`) | E |
| The label lists reversed (`bright_amounts._label_lists`) | F |
| A region read as its total times its mean share (`bright_amounts._region_bright`) | F |
| The first labelled species' shares read for any species (`bright_amounts._species_shares`) | H: 4 of its 6 pairs differ (the donor's label at the donor, 0.08 against 0.56 fmol). F, with one labelled species, is blind |
| The mark admitted by the constructor (`regional_amounts._refuse_mark`) | I |
| A reading that is not finite recorded (`fluorescence._non_finite`) | J |

G's node IDs (`cell_0`, `ecs_0`, `ecs_1`) sort in their list's order, so the dictionary-order plant is blind there; G
meets the weight plants on an unequal mask instead.

**The acceptance** (D430's rule; 28 November). An agent who is not the builder accepted FR-66 at 7dabfb9f. It
computed every identity in exact rationals, found the code equal bit for bit, and found that every plant fails its
check. It also found three small things, none blocking, and each now has its row (H, I, J) and its plant:
1. **Row F's world labels one species,** so reading the shares at the wrong labelled-species index went unseen. Row H
   labels P_U before P (the reviewer's `two_labelled.py`).
2. **A caller could set the reference-row mark** through the constructor, so supplied numbers read as a reference row.
   Row I refuses it.
3. **A positive subnormal prebleach** (5e-324 fmol) passed the default floor, and the record carried a ratio of inf.
   Row J refuses a reading that is not finite.

**Left:** the reviewer's recheck of the fixes. Then the landing, in one stack with FR-56 and FR-60. PROGRESS, the
feature index and the tier record are the lead's at landing. The builder's cold measurement for the fold is reported
with the head that lands.
