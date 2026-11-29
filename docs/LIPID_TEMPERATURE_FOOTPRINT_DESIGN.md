# A temperature-dependent molecular footprint (FR-56): design note

**Status: a design, written 25 November 2026 at main 76a498ae on branch `fr56-design`; answered 28 November 2026 (D430,
§12) and built on branch `fr56-build`.** Integration would grant no acceptance (D143). **S** marks this note's own
reading or derivation. IDs are today's; the recommended form mints none, and the geometry's own ID becomes
`cells.assembly_geometry.bilayer_geometry@1` with the rename's script (D345, D346, D371).

**The request** (FR-56 in [FEATURE_REQUESTS.md](FEATURE_REQUESTS.md); normal priority, the user, D344, D351): an opt-in
footprint law for a lipid, a(T) = a(T_ref)(1 + α(T − T_ref)) or a sourced form, with α declared and sourced per lipid.
It is statically absent unless declared.

**Engine models it would run:** `cells.assembly_lineages@2`, in exact events and in `cells.rate_equations@1`, with
`cells.bilayer_geometry@1`, `cells.osmotic_lumen@1`, `cells.phase_exchange@1`, `cells.membrane_permeation@1`,
`cells.pore_nucleation@1` and `cells.shear_fission@1`.

**The evidence** is cited by Lean's row at main and never copied: `lean/WET_LAB_EVIDENCE.md`,
`pair-popc-temperature-footprint`, with D340 and D351. The papers are Kučerka, Nieh and Katsaras 2011
(doi:10.1016/j.bbamem.2011.07.022) and Leftin et al. 2014 (doi:10.1016/j.bpj.2014.07.044). What was read, what was not,
and what ran are in §11.

## 0. Summary

| | |
| --- | --- |
| **Diagnosis** | A missing input, not a wrong law. `bilayer_geometry@1` has no temperature, so a footprint left unchanged gives a warm/cold area of 1.000 (Lean's replay). With the warm footprint declared, the increase comes back |
| **Confirmed** | POPC expands on warming, in the direction of the central estimates (D351). Not the size, nor the form |
| **Today** | A world has one temperature. Moving it changes k_BT, which only the tension reads, and the pore law's own terms. Footprint, area, volume and F do not move (§2) |
| **Recommended** | Rows of one preparation, (temperature, area), beside a species' sourced area. The area at the world's temperature is linear between the rows that bracket it; the parser turns it into the integer k(T) the engine already uses. Nothing downstream changes (§4) |
| **Temperature** | One constant per run. A change inside a run is refused: it needs enthalpies a world does not declare (§5) |
| **Ledgers** | No new entry. A warmed world's arrays are, leaf by leaf, those of a world declared at that area |
| **Acceptance** | On exact quanta: POPC 643 → 673 (scattering) and 604 → 705 (NMR). These are identities, not predictions (§7) |
| **Cost** | Host rows, about 2 s (an estimate), and no compiled world. No registered comparison. 1 agent-day. Five questions (§10) |

## 1. What is confirmed, and what is not

| | Scattering (Kučerka 2011) | ¹³C NMR (Leftin 2014) |
| --- | --- | --- |
| What is measured | An area inferred from a joint neutron and X-ray fit | An area inferred from chain order by a mean-torque model, with a methylene volume that rises with temperature (fetch summary) |
| Sample | Not read: the text is closed to this note | Multilamellar dispersions in 50 wt% D₂O, temperature held to ±1 °C (fetch summary) |
| POPC, °C | 30 and 50 (the rows on main) | 28 and 48, the only two |
| Area, Å² | 64.3 ± 1.3 → 67.3 ± 1.3 (+4.7%) | 60.4 ± 3.6 → 70.5 ± 4.2 (+16.7%) |
| What ± is | The authors' value at both temperatures (Lean's record) | SDs of the coupling measurements. No model error |
| A coefficient reported? | Not known here. The independent acceptance (D430) found that Pan et al. 2012 (BBA 1818:2135) attribute 0.14 Å²/K for POPC to this paper: secondary evidence, not read here, which changes no answer | No (fetch summary) |
| α, from the two rows (S) | 2.33 × 10⁻³ per K | 8.36 × 10⁻³ per K |

- **Confirmed:** the direction, by two labs, two methods, one lipid and a like range (D351).
- **Not confirmed:**
  - **The size.** Each rise is 1.63 and 1.83 combined errors, if the endpoint errors are independent, which neither
    record says (D351's records).
  - **A common or a separate coefficient.** The central sizes differ 3.6-fold, but by only 1.3 combined errors on the
    same reading (S). At 37 °C the two lines give 65.4 and 64.9 Å² (S).
  - **The form.** Each preparation has two temperatures, so any line fits it.
  - **Any temperature outside the rows, other lipids, mixtures, and the two leaflets separately.**
- **So a coefficient is a declaration, per preparation, never averaged (D344, D351).** Neither α above is a number a
  source reports: both are this note's, from two tabulated points. Part of the NMR rise is its own volume input (S; its
  size was not read).
- **Context only.** Large lecithin vesicles expand by 2.4 × 10⁻³ per °C in a pipette measurement (Kwok and Evans 1981,
  abstract; not POPC). D351's definition keeps it out of POPC's evidence, and it picks no number here.
- **What would confirm the size:** a second preparation's several temperatures. Any further rows of either paper stay
  unread here, for that (§8).

## 2. What today's engine does when a membrane is warmed

**One temperature per world,** `units.temperature_K`. No schedule can move it. A resume may change the horizon, the
event guard and the recording only (`checkpoints.MAY_DIFFER`).

| Quantity | Moves with the temperature? |
| --- | --- |
| Footprint k_i, A = qW/2, R, V_sph, V_osm, the floor in quanta | No. Each is declared or formed from counts, and c_ext is in mM |
| Tension σ = Δp R/2, so the lysis test σ > σ_max | Yes, by k_BT alone, where the vesicle is tense; 0 while floppy |
| The pore law's rate, σ_β, damping and its σ ≤ σ_β/4 test | Yes, by its own declared terms |
| μ°/RT, χ, ΔΔG‡, the closure cost, c_ext; rates k_ins, D, P_s, k_f; σ_max | No. They are declared at the world's temperature, in RT units or in absolute units |
| F (k_BT) and its closure | No |
| Streams and the compiled program | No. No stream keys on the world's ID |

Checked on the host (probe A): a 64-lipid osmotic world at 303.15 and 323.15 K has equal structure and equal tables. One
leaf of its layout differs, k_BT. A floppy state has the same area and volume at both. A tense one has its tension
raised by 1.0660 and no change of shape.

**Why Cells misses the finding.** A world compared across temperatures keeps its k_i unless its author edits them.
D340's rule (declare the footprint measured at each temperature) is the only guard. Nothing on main would declare rows
today: no file of src, tests, validation, examples or configs names POPC, and a search found no driver that runs one
lineage world at two temperatures. Their worlds have 296.15 to 310 K, one each.

## 3. Options

| | Where a(T) lives | For | Against |
| --- | --- | --- | --- |
| 0 | Nothing: D340's rule | Free and exact | The failure it guards against is the confirmed one: an edit forgotten, and the expansion is gone |
| **1** | **The preparation's own rows, beside the sourced area in the geometry's per-species entry (recommended)** | One source per entry; the domain is the rows; no derived number is typed. Two rows are FR-56's formula, with α = (a₂/a₁ − 1)/(T₂ − T₁) | Constant temperature per run |
| 2 | A typed α with its reference and range (FR-56's words) | Compact. Fits a source that reports α | Neither source is known to report one. Three typed numbers can come from two preparations, a swapped one is not refused (§7), and a *derived* α looks like a *reported* one |
| 3 | One factor on the area quantum q | W, the floor and every integer decision unchanged, and no rounding | One factor for the whole membrane. A reader that forms A from the declared q is then wrong. The floor stops being a fixed area (§0.2c rule 5) |
| 4 | The user declares k(T); the rows only check it | Nothing derived | A check, not a law: one edit per temperature still |
| 5 | A fitted function | None now | Two temperatures per preparation select nothing |
| 6 | An elastic membrane, whose rest area is a(T) and tension K_A(A/A₀ − 1) | Warming and cooling a tense vesicle | Replaces the hard cap: its own request. It would take a(T) from this one |
| 7 | A temperature schedule in the run | The experiment itself | §5 |

**The coefficient's source** is the rows' source, one string per entry, so the area and its slope name one preparation.
That is a rule of the declaration: the engine compares no text. A source that reports only α is declared as two rows,
with the provenance saying so.

## 4. The recommended form

```json
"POPC": {"quanta": 643, "provenance": "sourced", "sourced_m2": 6.43e-19, "source": "<DOI, table, rows>",
         "thermal_rows": [[303.15, 6.43e-19], [323.15, 6.73e-19]]}
```

- **Each row** is [temperature in K, area per molecule per leaflet in m²], rising in temperature, all from `source`. The
  first row is the reference: `sourced_m2` is its area, and `quanta` its integer, checked as today.
- **At the world's temperature** a(T) is linear between the rows on either side of it, and exactly a row's at that row's
  temperature.
- **k(T)** is the integer nearest a(T)/q, in decimal arithmetic on the declared doubles (50 digits, as
  `delta_constants`), ties to even. Where a(T) equals the first row's area (at its temperature, or along a flat table),
  k(T) is the declared `quanta` itself. Today's "either at a tie" holds for a declared integer only.
- **Authority.** The declared `quanta` is the authority at the reference; k(T) follows the rows elsewhere. k(T) replaces
  `quanta` in the parsed data, so `place_quanta`, and through it every reader (the extents, the floor, the lumen's
  V_sph, the divisions, the rows), sees it. W stays an exact integer, so the kernel and Lean's theorems
  for `@1` hold per world. The writer returns the declaration.
- **The record.** `derived.geometry.footprints` gives, for each membrane species, T, k(T), a(T) and the α between the
  bracketing rows, only where some species declares rows. A species without rows keeps its fixed footprint and is listed
  as such, so a silent zero is visible.
- **The floor** stays in quanta, so it stays a fixed area (§0.2c rule 5) and does not follow the lipid.
- **Why not on the species record.** It holds identity and potentials. The area belongs to a species in a bilayer, and
  `area_per_leaflet` is its one authority (§0.2c rule 4).
- **One helper** (S, about 40 lines), a table in temperature: parse, `at(T)`, refuse outside. It has one reader here.
- **No ID and no new law.** The geometry already has optional forms of this kind (the closure cost, σ_max), and D148's
  case 2 covers it. No parity law is touched.

## 5. What is kept, and what a changing temperature would need

| Quantity | At constant temperature |
| --- | --- |
| Molecules | Every count is unchanged. Area, radius and volume are functions of the counts and T (R4) and are not stored |
| Area | Not conserved, and nothing is booked. A bilayer's area is q·W/2 at its T |
| Volume and the lumen | V = min(V_osm, V_sph(A)). V_osm has no temperature. V_sph follows the area, so the cap widens; water is implicit, at equilibrium. No lumen solute moves |
| Tension and lysis | σ from k_BT and the area at T. σ_max stays as declared |
| Energy | F, the pair rule and the closure are those of a world declared at k(T): the extents on the common state use one integer, so both directions agree bit for bit. No heat and no work are booked |

**A change inside a run is refused:** there is no key for it, and a resumed world keeps its temperature. The reason is
the ledger's, not the kernel's.
- **F is in k_BT at one T,** and μ°/RT, the rates and the thresholds are declared at it. No enthalpy is. A step at fixed
  counts would change k_BT·F by terms that are neither heat nor a controller's work, and the world could not split them.
- **The area's part alone** (S): k_BT ∂F/∂T through the area is −σ α A, and 0 while floppy. On the host, for the tense
  state of §2 between 64.3 and 67.3 Å², it is −2.43 k_BT (−2.50 to first order).
- **What it would take:** μ°, the rates, σ_max and the hazard at both temperatures; a rule for what F does at the step;
  σ and the lysis test re-evaluated there; and the pore's H integral by pieces. This is the "temperature later" of
  ORIGIN_OF_LIFE_ENGINE_DESIGN §3.1, a request of its own. Its segment builder (FR-60's design) would call §4's helper
  at each segment's T, so nothing here is thrown away. Until then a warmed membrane is a second world.

## 6. How it composes

Ratios for the two rows over 20 K: A, area-limited rates and the pore hazard ×1.0467 (scattering) and ×1.1672 (NMR); R
and diffusion-limited rates ×1.0231 and ×1.0804; V_sph ×1.0708 and ×1.2610.

- **Lysis.** In the probe's tense state σ is 10.90 mN/m at 30 °C. At 50 °C it is 11.62 with the footprint fixed and
  10.98 with the rows: k_BT raises it and the area lowers it. A floppy vesicle's σ stays 0. A founder is checked at
  parse with its own T and k(T). The hard cap has no elastic room: the 30 °C twin of a vesicle exactly full at 50 °C,
  with 100 mM outside and the same counts, is past 8 mN/m above a radius of 0.9 µm (S), so it can be refused at parse.
  That is the cap, not POPC, and the row about the cap is itself challenged (`pair-vesicle-resting-radius-cap`).
- **The pore law** (FR-31) is per membrane area, so its hazard scales with A(T) at a held tension. Its registered sheet
  takes A as the same at every temperature within a preparation (VESICLE_PORES_LAWS §5). A world that declares rows and
  a pore law therefore departs from that sentence. Nothing registered declares rows, so its verdict does not move.
  **The lead's ruling (D430): rows beside the pore law, or beside a tension hold (which only the pore law reads), are
  refused by name in version 1, until a qualification covers them.** D327 asks for a check or a refusal by name, and a
  development label is neither. The pore law's registered qualification (FR-31's Phase A) ran with no
  temperature-dependent area, and no registered world needs the pair. FR-39's Phase B, when it comes, can lift the
  refusal with its own check.
- **Growth, division, exchange.** `insertion_area`, `permeation_area` and `diffusion_radius` read W(m), so the extents
  scale, with declared rate constants unchanged. Shear fission's cuts and floor read W. Size-threshold division counts
  molecules and refuses a geometry. The floor's test uses k(T).
- **A step that keeps W.** With k_C = k_A + k_B at the reference, the rounded k(T) can lose it by one quantum: 25% of
  random additive pairs (probe B). So a step that keeps W at the first row and not at T is refused by name. The remedy
  is declaring the integers at T.
- **Not touched.** Prescribed shells have no footprint. The composite's membranes have declared areas and no lipid
  counts, so FR-32's record reads nothing here; FR-41's deflation is a floppy state, where V = V_osm and no area enters.
  A site or complex in a bilayer has its own entry and its own rows, or none.
- **Other laws that read area later** (an elastic membrane, domains) take a(T) from this entry.

## 7. Refusals, readouts, rows and plants

**Refusals,** each by name at the parse:

| Refused | Why |
| --- | --- |
| `thermal_rows` without `sourced_m2` and `source`; fewer than two rows; rows not rising in T; an area that is not positive; a first row that differs from `sourced_m2` | A coefficient belongs to one source and one area |
| A world temperature outside the rows' range, or any temperature outside 200 to 400 K | Nothing is measured there. 200 to 400 K is the calcium law's bound, and it catches degrees Celsius typed as kelvin |
| Half a quantum above 2% of the change between the rows that bracket T, where they differ | The rounding would misstate the expansion. With two rows it does not depend on T. The 0.1 Å² quantum passes by 0.05 against 0.06 Å², a small margin. At q = 10⁻¹⁹ m² POPC's 4.7% reads as 6 → 7 quanta, 16.7%. The build decides it exactly, in rational arithmetic on the declared doubles (q/2 > Δa/50): at q = 2⁻⁷⁰, Δa = 25q is admitted and 24q refused |
| k(T) outside 1 to 2²⁰; a step that keeps W at the reference and not at T | Bounds already declared; §6 |
| `thermal_rows` on a shell; an unknown key | Not a footprint |
| Rows beside the pore law, or beside a tension hold | Until a qualification covers them (the lead's ruling, §6) |

**Equal areas are admitted.** The zero coefficient is the paired control, and its provenance says what it means. Its
arrays and draws equal the undeclared world's, and its world id, fingerprint and run qualifier differ.

**Readouts:**

| Class | Readouts | Rule |
| --- | --- | --- |
| Exact, by bits | Counts, streams, W, every leaf of a world's layout, tables and structure, against a world declared at k(T); undeclared, zero and reference twins | Equal |
| Rounding | a(T) against its closed form; A against N·a(T)/2 | Exact decimal to one rounding; within N·q/4, the half-quantum |
| Derived | A, R, V_sph, σ from the kernel's own expressions at k(T) | As today |
| Order, spread | None: nothing is stepped or drawn | — |

**Rows** (host only; A1–A4 in `test_assembly_lineages_v2_spec.py`, tier 1; A5 in the lumen file, tier 2):

| Row | Checks |
| --- | --- |
| A1 | The parse, the round trip, and each refusal above |
| A2 | Twins, leaf by leaf over layout, tables and structure: no rows; equal areas; T at the first row; rows at T against a world that declares k(T) directly, in a membrane of two species with different rows and one without |
| A3 | Each source's two rows at its own temperatures: 643 → 673 and 604 → 705 quanta at q = 0.1 Å², and 658 and 665 at 40 °C. The deviation from the source's value is recorded beside its ±, which never judges |
| A4 | Two preparations at one temperature: the scattering rows give 670 at 48 °C against the NMR's own 705, and the NMR rows 614 at 30 °C against the scattering's own 643. A control that they are different declarations |
| A5 | A, R and V_sph at k(T) against the closed form of a(T); σ with the temperature moved and the area moved, one at a time; F at the reference k against k(T) for one tense and one floppy state, 2.43 k_BT and 0 (the lumen file, host arithmetic) |
| A6 | A resumed world at another temperature, which `MAY_DIFFER` refuses: a row in the checkpoint file's refusal test, which reuses its fixture (no new world) |

**A3 is an identity.** A line through two points reproduces both, so it tests the code and the declaration, not the
physics.

**Plants:**

| Plant | Kind | Ledger | Caught by |
| --- | --- | --- | --- |
| Another species' rows in an entry; rows or a world in °C; rows that do not rise; one row; no sourced area; a quantum of 10⁻¹⁹ m² | Declaration | — | A1, each refused by name |
| A whole entry of another lipid, consistent in itself | Declaration | Silent | Nothing in the engine. Only A3's expected integers would move: the `source` string is its one identity (§9) |
| Rows applied to the wrong species, or one species' rows to all | Code | Silent | A2's fourth twin, on integers |
| The slope's sign, in the interpolation | Code | Silent | A3: 628 for 658 at 40 °C. The build takes a row's own area at its temperature, so the plant shows only between rows |
| T in °C in the interpolation, after the range check | Code | Silent | A3: 248 for 658 at 40 °C. With rows and world both in °C the line is unchanged, so only the 200 to 400 K bound sees it |
| One reader left on the reference k: in `place_quanta`, the lumen term or `step_quanta` | Code | Silent: the extents cancel in the pair rule, and F's copy is the ledger's own | A2's fourth twin |
| k moved in mid-run, at fixed counts | Code | 2.43 k_BT in a tense state; nothing in a floppy one | No key exists; a resume refuses (A6); A5's F rows put the ledger's blind spot on record |

**Under a typed α (Q2 (b)) a swapped coefficient is not refused.** The scattering α on the NMR's anchor gives 632
against 705, and the NMR's on the scattering's 751 against 673. The first is 1.7 of its source's errors away and would
pass a 2σ band. So the plants are judged on integers, and no band is an acceptance.

## 8. Cost (D224) and a registered comparison

- About 2 s of host rows (an estimate; 22 parses and layouts took 0.54 s on an idle CPU): A1–A4 in a tier-1 file (2.3 s
  now; its fast cap is 20 s) and A5 in the lumen file (42 s now). Reason: the claims are about arrays and refusals, and
  equal leaves imply equal runs. No world is compiled.
- **A registered comparison is not recommended.** A2 is an identity of arrays and A3 one of arithmetic, so a
  registration would recompute them. Nor does it settle the form: both preparations have two rows on main.
- **The one real test is a third temperature of one preparation.** Under "refuse outside the rows" it must be an
  interior one, so the outer rows are the anchors, or Q4 (b) is chosen. Whether Lean's lane has read other POPC rows of
  either table is not known here: ask through the user. A sealed test is another author's (0.5 to 0.75 agent-day).

## 9. Not claimed

- The size of POPC's expansion, or that it is linear; that the preparations agree; any other lipid, mixture, leaflet,
  pressure or solution. The areas of a mixture are added, which is untested with temperature.
- That a row belongs to the species: the engine reads an area, and no identity is compared. A phase transition, or
  anything outside the rows; the membrane's thickness or volume.
- σ_max, the line tension, bending moduli, rates or potentials at another temperature: each is declared there.
- An elastic response or a heat of expansion. Kwok and Evans relate them, (∂σ/∂T)_A = −K_A α (abstract), but the model
  has no K_A.

## 10. Questions for the user

1. **Build it?**
   - (a) The rows at the parse, as §4. 1 agent-day.
   - (b) No code: D340's rule and its docstring line.
   - (c) Wait, and design it with a temperature schedule. 3 to 5 agent-days more (S), and nothing is reproduced until
     then.
   - **Recommended: (a).** D351's records say FR-56 matters once an assembly world runs a temperature schedule, and (b)
     answers D344's test. But (a) is the one that stops the silent failure, for the worlds that declare rows. A world
     without them still gives 1.000 and is carried by D340's rule, with nothing in its record. It costs little.
2. **What is declared?** (a) the preparation's rows (recommended); (b) a typed α with its reference and range, marked
   `reported` or `derived` (FR-56's words); (c) both.
3. **Where does it live?** (a) an optional key in `bilayer_geometry@1`'s entry (recommended: no ID); (b) a registered
   footprint law with its own interface, +0.3 agent-day, whose family word is the user's (D371; `assembly_footprint`,
   say);
   (c) a second geometry law, about seven sites that test for the bilayer's ID.
4. **Outside the rows?** (a) refuse (recommended, as the calcium law does); (b) extrapolate and flag it, as the pore
   sheet does.
5. **A registered comparison?** (a) none (recommended); (b) §8's third-temperature test, when a sealed row exists.

The lead may rule on the wording of the refusals and on the 2% rule. No default rows for POPC ship with the engine: each
world declares one preparation.

**Price** (S): rows helper, parse, records 0.35; refusals, format page, library page 0.15; rows and plants 0.25; gate
and landing 0.25. **In all: 1 agent-day.** It lands after the rename, which also edits `geometry.py`.

## 11. Evidence and disclosures

- **Read:** FR-56, D340, D344, D345, D346, D351, D371, Lean's row and data at main, D351's records
  (`/mnt/workspaces/Cells/wetlab-gap-diagnosis-20261124/`), and the engine at 76a498ae.
- **Kučerka 2011 was not read.** The DOI gave a redirect to the publisher's link hub, which was not followed. Its values
  are Lean's manifest's.
- **Leftin 2014** was read through a fetch tool's summaries of the open copy (PMC4241443), asked for the two known areas
  and for methods only. Kwok and Evans 1981 was read as an abstract by the same tool. Searches and the ORNL and OSTI
  records gave bibliographic and abstract facts only.
- **No further temperature of either paper was opened.** The POPC areas were on main before this note. The methods facts
  and Kwok and Evans's number were read during it.
- **Probes,** in `/mnt/workspaces/Cells/fr56-design-20261125/` (scripts and logs), host only, on CPU 23 when it was
  idle, from this worktree at 76a498ae. No program was compiled and no world run.
  - `probe_host`: A, two temperatures on main (structure, layout, tables). B, a typed-α form patched into the parser,
    with the additive pairs. C, §1's arithmetic. D, the typed-α plants and the mid-run change. Its coarse-quantum line
    prints the label "lost"; its numbers, 6 → 7, are what §7 uses.
  - `probe_rows`: §4's rows form patched into the parser. The four twins compare structure, layout and tables leaf by
    leaf (all equal), in two-row tables and a one-lipid membrane only, and the refusals, the round trip and the cross
    rows follow. `probe_extra` adds the closed-form numbers of §6.
- **Locks:** one `flock -n` test of the timed lock during orientation held it for an instant; none was taken otherwise.

## 12. Answers (28 November 2026, D430)

The user answered 1a 2a 3a 4a 5a (D430, item 2). The lead kept the 2% rule. The lead ruled on one refusal's wording
(§6): rows beside the pore law, or beside a tension hold, are refused by name until a qualification covers them. §7's
other refusals stand.

1. **Build it: (a).** The rows are read at the parse into the integer k(T), as §4 describes. This guards only the worlds
   that declare rows. A world without them is carried by D340's rule, and FR-68's design covers the rest (D430).
2. **What is declared: (a),** the preparation's own rows, (temperature, area), beside its sourced area. No α is typed.
3. **Where it lives: (a),** an optional key, `thermal_rows`, in a species' entry of
   `cells.assembly_geometry.bilayer_geometry@1`'s `area_per_leaflet`. No ID is minted.
4. **Outside the rows: (a),** refused, as the calcium law refuses.
5. **A registered comparison: (a),** none. D430's general rule takes its place. An agent who is not the builder
   evaluates the identities of §7 (A2's twins, A3's and A4's integers) as an independent acceptance, and each check has
   a plant that shows it can fail.
