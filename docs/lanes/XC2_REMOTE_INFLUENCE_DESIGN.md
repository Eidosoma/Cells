# XC2: the remote influence of a perturbed region on oncogene-induced tumour incidence (design note)

*30 November 2026, written for the lead and the user. **A design note only:** no engine code, no tests, no
run. Nothing here is built, registered or priced as committed work. The user decides.*

**S** marks this note's own reading, derivation or desk arithmetic (plain Python, no engine import, CPU 7). Everything
else is read from the lane's records, the engine's design notes or the cited papers. One study is an indication
throughout; no sentence says a paper is wrong.

**Sources.**
- The 2014 remote-influence paper: Chernet and Levin, PMC4102810 (CC BY).
- The 2014 gap-junction paper: Chernet, Fields and Levin, PMC4298169 (CC BY).
- Bare numbers only are quoted. No text, figure or table is reproduced or committed.
- The lane's records: [XC1_2013_SCORABILITY_NOTE.md](XC1_2013_SCORABILITY_NOTE.md), D438 and D440 in
  [../DECISIONS.md](../DECISIONS.md), and the review in [LEVIN_CANCER_XENOPUS.md](LEVIN_CANCER_XENOPUS.md).
- The lane's working folder (not in the repository): `/mnt/workspaces/Cells/xenopus-xc1-plan-20261129/`
  (ledger, engine audit, XC2 data ranking, the adviser's record, the engine-gaps plan).

**No new literature was fetched for this note.** The two CC BY full texts were already in the lane folder
(`lit_new/`, fetched earlier through Europe PMC). No text was blocked. Items held, not obtained, are in section 7.

## 0. Conclusions

1. **Sign of the manipulations.** The 2014 papers hyperpolarise the remote region (Kv1.5, CLIC1 with 70 mM Cl-) and see suppression; the depolarising-direction results are the dominant-negative arms (CLIC1, HDAC1, junction block), which raise or restore incidence. The engine can apply either sign.
2. **The 2014 papers publish incidence counts with n and no voltage, no flux and no concentration.** XC2's
   published numbers are therefore all biological-response numbers. Every transport-level quantity the model needs
   (remote perturbation size, junction coupling, signal) is unmeasured.
3. **XC2 cannot fail as a replication of the incidence numbers.** In each family of arms the scored numbers do not
   exceed the free parameters. The information-weighted count is worse than the raw count, because the four
   remote-hyperpolarisation magnitudes (ratios 0.56 to 0.71) are statistically one number (section 3).
   D226's wording applies: **qualified physics plus conditional projections**.
4. **What XC2 can honestly be is a mechanism test.** The engine can say which carrier of a remote influence is
   physically excluded by independent input ranges, and which survive with stated required properties.
   - **On assumed inputs (S), passive voltage spread through junctions or through the medium falls short by orders of magnitude** at the
     published separation (about 4 mm, about 300 cells). S: attenuation over 300 cells is 1e-5 at a length constant of
     30 cells and 5e-2 at 100 cells; the extracellular field of a point source is micro-volts.
   - **A diffusible chemical** survives only with an effective diffusivity of at least about 1e-10 m^2/s and a loss
     rate below about 6e-6 per second (half-life above about 30 h). S.
   - **The butyrate-uptake story has the wrong sign for the remote arms** unless the supply is shared and limited
     (section 2, M3).
   - These exclusions are **conditional on independent input ranges**, which must be sourced (section 4). They are
     the failable part, and none of it needs the response layer.
5. **The remote effect is as large as the local one, and the data say so with n.** The Kv1.5 remote arm with Xrel3 is
   a ratio of 0.651 (S, from the text's 34.9 %), against 0.649 for the 2013 local Kir4.1 arm on the same oncogene.
   The Kv1.5 remote arms exclude 1 at about 3 to 3.5 sigma (S). Assumptions: a baseline incidence of 0.35 (the 2015 paper's KRAS value; the 2014 baselines are not printed), and the reference N taken equal to the treated N where the paper does not print it. A cell-autonomous or passive
   model predicts about 1, so it misses all four remote arms. That is a clean negative for that model class, and it
   is not a test of the paper.
6. **The paper's own data complicate the butyrate-at-the-oncogene picture.** A dominant-negative HDAC1 injected away
   from the oncogene removes the suppression, and raises incidence on its own (+35.6 %). HDAC1 in the remote cells is
   on the path. The signal therefore has a relay: remote voltage, remote HDAC1, then an unnamed second signal that
   reaches the oncogene site. The data do not identify that second signal.
7. **Recommendation:** first a data and input-range search that uses only independent sources (about 1 to 2
   agent-days, no CPU), then the mechanism-exclusion study (option A, about 4.5 to 6 agent-days). It needs no new
   engine feature. The mosaic embryo with a fitted observer (option B) only on the user's go. Prices in section 5.

## 1. What is published, and in what role

Percent changes in the 2014 text are read as relative changes of the fraction of embryos with an induced tumour-like
structure (ITLS) against the oncogene-only reference, which is what the figures' fold-change axes say. The ratio
column is treated over reference (S: 1 minus the relative decrease). In the 2015 paper, the same word "%" means
percentage points of incidence (35 % baseline; 6.6, 5.8 and 15.8 points), so the two papers' units differ
(ambiguity U1). N is per treatment as printed; the reference group's N is printed only for some arms.

| # | Arm (family) | Published | N | Ratio (S) | 95 % interval (S) |
|---|---|---|---|---|---|
| R1 | Kv1.5 in a distant blastomere, Xrel3 | -34.9 % in the text, -39.4 % in the caption | 225 | 0.651, or 0.606 | 0.46 to 0.85 |
| R2 | Kv1.5 distant, Gli1 | -29.4 % | 292 | 0.706 | 0.53 to 0.89 |
| R3 | 70 mM Cl- bath, KRAS (three counts in one paper) | -37.5 %, about -31 %, -31.5 % | 349; 164 vs 162; 372 vs 341 | 0.625, 0.69, 0.685 | 0.47 to 0.85 |
| R4 | CLIC1 wild type in a distant blastomere, 70 mM Cl-, KRAS | -44.3 % | 364 | 0.557 | 0.42 to 0.70 |
| R5 | CLIC1 dominant negative distant, 70 mM Cl- | suppression blocked (direction only) | 336 | about 1 | none printed |
| R6 | IAA with 70 mM Cl- | restores incidence to reference (direction only); ACA and NPPB do not | 186 | about 1 | none printed |
| T1 | Dominant-negative HDAC1 distant, no hyperpolarisation, KRAS | +35.6 % | 164 to 251 | 1.36 | 1.03 to 1.68 |
| T2 | Dominant-negative HDAC1 with CLIC1 hyperpolarisation | returns to reference (direction only) | 164 to 251 | about 1 | none printed |
| T3 | Fluoxetine (SERT), cadmium (VGCC), H7 (junction block) in the same screen | HDAC1 named most significant; junctions "possible role"; no number in the text | 164 to 251 | none | none |
| B1 | Novobiocin; antibiotic cocktail; nalidixic acid, KRAS | +32.1 %; +26.8 %; +8.2 % (not significant) | 431; 117; 318 (reference 537) | 1.32, 1.27, 1.08 | not computed |
| G1 | 2015: H7 same side, opposite side, both sides, KRAS | -6.6, -15.8, -5.8 points from 35 % | not extracted | | |
| G2 | 2015: Cx26 distant or host-wide | +6.4 to +11.4 points | not extracted | | |
| G3 | 2015: H7 and KRAS across dorsoventral vs left-right axes | 32.4 % vs 20.5 % absolute incidence | not extracted | | |

Interval arithmetic (S): delta method, reference incidence 0.35 (the 2015 paper's KRAS value; the 2014 baselines are
not printed), the reference group's N taken equal to the treated N. The intervals are an estimate of the precision
the printed N allows, not the paper's own.

Other published geometry and inputs (inputs, not scored):
- injection at the 16-cell stage, channel and oncogene in separate blastomeres, scoring at stage 34 to 35;
- the ~4 mm, ~300 cell-diameter separation (13.3 um cells) is one example embryo's estimate;
- media: 0.1x MMR, pH 7.8, 14 to 18 C; baths of 70 mM Cl-;
- doses: 0.5 ng dominant-negative HDAC1, 10 uM fluoxetine, 0.1 mM cadmium; the 2015 paper's KRAS 40 pg, H7 70 pg,
  Cx26 500 pg.

**What the 2014 arms do not contain.**
- No voltage in any arm, so the remote perturbation (how much Kv1.5 or CLIC1 hyperpolarises) is a free number.
- The high-Cl- arms are bath-wide, so the oncogene cells are bathed in it too. Their cell-autonomous prediction is
  not about 1: it rests on the unmeasured intracellular chloride of the 2013 chloride question.
  **Only R1 and R2 isolate the remote effect cleanly** (normal bath, channel only in other blastomeres).
- No arm with a non-hyperpolarising control channel is printed in the text read. A systemic, non-specific effect of
  expressing a foreign channel in the head and gut (the paper says expression was strong there) cannot be excluded
  from these numbers. It is a baseline hypothesis, B0 in section 4.

## 2. The biology in Cells' terms

**What a remote influence must carry.** Between the perturbed region and the oncogene site, a signal must:
- exist at the site at a magnitude the response map (voltage or exposure to histone acetylation to incidence)
  can read;
- arrive within the exposure window (the 16-cell stage to stage 34, about two days at 14 to 18 C);
- have the sign observed (hyperpolarisation or CLIC1 gives suppression; dominant-negative HDAC1 gives more tumours);
- depend on the remote cell's HDAC1, per T1.

Distance is about 4 mm and the 2013 local effect on the same oncogene is the same size (conclusion 5 above), so **the
signal does not fall with distance** over the range sampled, if the single-study comparison is taken at face value.
The data do not say whether it falls at all, because there is one distance.

The candidate carriers, each judged against what the engine has today:

| | M1. Voltage spread through gap junctions | M2. Tissue-level field in the medium | M3. A diffusible chemical (butyrate, serotonin, or a second messenger) | M4. A relayed or oscillating signal (the 2015 model; calcium or voltage waves) | M5. Bacteria (the 2014 paper's own proposal) | M6. A systemic, non-specific effect |
|---|---|---|---|---|---|---|
| **Physics (S)** | Passive cable: attenuation exp(-x/lambda), lambda = sqrt(g_j/g_m) cells. 300 cells: 5e-2 at lambda 100, 5e-5 at 30, 1e-13 at 10 | A current I in a medium of 10 ohm-m gives a point-source potential I rho / (4 pi r): 0.2 uV for 1 nA at 4 mm, 20 uV for 100 nA | Diffusion time L^2/2D over 4 mm: 2 h at D 1e-9, 22 h at 1e-10, 220 h at 1e-11 m^2/s. Steady profile needs loss k below D/L^2: 6e-6 /s at D 1e-10 | Regenerative or oscillating coupling; no attenuation if excitable or self-sustained | A population that moves and secretes; the paper's reading is electrostatic repulsion or attraction | Developmental timing, growth or stress that changes ITLS scoring |
| **What the data say** | On assumed inputs (S) it falls short as a carrier of a mV change at the site (an exclusion needs the sourced ranges of option C); compatible only as the medium of M3 or M4 | Same | Compatible with D_eff at least 1e-10 and slow loss | The 2015 model reads data; it is fitted (chi-square p 0.97 on its own arms), with an oscillation the data do not show | No measurement of bacterial position or butyrate (paper's own limit) | Not excluded by any printed arm |
| **Engine today** | Junction laws (passive, selective, gated, voltage relaxation); tissue worlds up to 2048 nodes; Kv1.5 gated law exists | Outside nodes with face conductances and a capacitor solve; no extracellular volume continuum | Neutral species through faces, qualified for secreted species; charged species through junctions (landed 23 Nov); reactions and loss terms; carriers for SLC5A8-like and Kir parse (XC1) | Calcium and voltage-gated channels exist; no wave or relay case qualified; the 2015 oscillation is not in the engine | None: no population, motile or secreting agent | Not a model; handled as a baseline |
| **Missing** | A sourced g_j and g_m for embryo cells (data, not engine); a 300-node chain is within scope | A volume-conductor or mesh generator ("anatomy as data", roadmap item 7, no FR, no owner) | A long-time reduction for slow diffusion plus voltage (XC1's R1, open); a production term at the oncogene or remote site that is general; sourced D_eff and loss; regulation-to-behaviour path (G-O2, FR-7 family) for HDAC to incidence | A qualified excitable or oscillating medium law; the left-right synchronisation | A general population or agent species with transport, secretion and surface binding | Nothing engine-side |
| **General feature, with uses beyond XC2?** | Yes, but exists | Yes: any multi-cell, organoid or tissue experiment (anatomy as data) | Yes: long-time reduction (every slow world), regulation to behaviour (FR-7 family, every regulated phenotype) | Yes if qualified generally (calcium waves, the origin-of-life and organoid work); never as the 2015 model's fit | Only if a general population species is wanted elsewhere; otherwise no | No |

**Reading of the table.**
- **M1 and M2 are passive and fail by physics.** Attenuation over 300 cells is at least a thousand-fold at any
  published-order junction coupling, and the point-source field is micro-volts against the millivolts that move
  channel opening. They are the engine's strongest, cheapest and most failable predictions, because they need no
  response layer and little data. They remain conditional on the sourced g_j, g_m and medium resistivity.
- **M3 butyrate-uptake sign test (S, response-layer free).** In the 2013 mechanism a hyperpolarised cell takes up more
  butyrate through a voltage-dependent carrier. If the remote hyperpolarised cells compete for a shared, limited
  butyrate pool, they lower it at the oncogene site, which predicts **more** tumours, the opposite of R1 to R4. If
  supply is not limiting, remote uptake changes nothing and the prediction is about 1. In neither case does the
  simple uptake mechanism produce a suppression. So the remote effect, if real, requires the T1 relay (remote HDAC1
  then a second signal) or a different source. This is a prediction the engine can make and the data can contradict.
- **Serotonin (M3 variant).** The 2014 text names it as a candidate and tested fluoxetine; the printed text does not
  name SERT as required. It is therefore the weakest of the diffusible candidates by the paper's own screen, and a
  SERT carrier law would be unsourced. It is not recommended as a build target.
- **M4 is where the 2015 model lives.** It fits the arms it reports, and its quantity (an oscillation between
  polarised and depolarised states) is not measured. It cannot be a held-out test because its own numbers were used
  to make it. As a hypothesis it is a general feature (an oscillating, synchronising tissue) only if it is built as
  one and qualified on its own physics.
- **M5 is the paper's explanation and sits entirely outside the engine** (no population species). Building it is a
  new general feature with no sourced parameter; it is listed, priced in option E, and not recommended.
- **M6 is the null that every model must beat.** Without a non-hyperpolarising control channel arm in the printed
  text, the data cannot reject it.

**General features the lane would add (project rule: only general, reusable, qualified models).**

| Feature | Needed by XC2 for | Other uses | State |
|---|---|---|---|
| Long-time reduction for coupled diffusion plus voltage | M3 over hours to days | every slow world (XC1's R1, origin of life, development) | open, tier modes opt-in and unqualified |
| Anatomy as data | a mosaic embryo at a few thousand nodes, left-right and dorsoventral structure | organoids, any tissue | roadmap item 7, no FR |
| Regulation to behaviour (G-O2) | HDAC state to incidence | every regulated phenotype | beyond D218's door; needs the user |
| A qualified excitable or relayed medium law | M4 | calcium waves, development | not started |
| A general population species | M5 | microbiome, biofilm, origin of life | not started; not recommended for XC2 |
| Charged ligand in site occupancy (G-L8) | HDAC binding | gene regulation | planned (XC1 landing L5), needs the user |

Features that would be built **only** for XC2 (a bacterial source, the left-right oscillation as a hard-coded
rule, an incidence function in the engine) are not admitted.

## 3. The role count for XC2

The adviser's rule (29 November): every published number is an input (IN), a calibration number (CAL) or a scored,
withheld number (SC). The free parameters of the response layer (exposure, HDAC, incidence) are counted against the
scored numbers. If scored is at most free, XC2 cannot fail as a replication, and "qualified physics plus
conditional projections" applies.

**Free parameters, by family** (every one has no published value):

| Family | Free parameters | Count |
|---|---|---|
| F1 remote hyperpolarisation (R1 to R6) | Kv1.5 effective conductance; CLIC1 effective conductance; bath-Cl- hyperpolarisation of the oncogene cells (unmeasured chloride); remote-to-site transfer (junction coupling, relay gain or diffusive source strength); response slope; response offset per oncogene (three baselines are measured from the reference arms and are data) | 6 (7 with a delay or distance term) |
| F2 transduction (T1 to T3) | dominant-negative HDAC1 efficacy; HDAC state dissociation constant and Hill coefficient; the second-signal gain at the remote cell | 4 |
| F3 bacteria and butyrate source (B1) | bacterial butyrate source strength; kill fraction of novobiocin; of nalidixic acid; source-to-site transfer | 4 |
| F4 junction block and enhancement, geometry (G1 to G3) | junction conductance baseline; H7 block fraction; Cx26 gain; synchronisation and oscillation parameters (the paper's model states about 6 assumptions) | about 7 |

**Scored numbers.** The tally counts arms that share a figure, a reference and a construct once.

| Family | Raw numbers | Of which magnitudes with an interval | Information-weighted independent magnitudes (S) | Scored at most free? |
|---|---|---|---|---|
| F1 | 6 (R3 counted once) | 4 (R1, R2, R3, R4) | **about 1 to 2**: R1, R2, R3 (0.65, 0.71, 0.63 to 0.69) differ by less than one standard error of a difference (about 0.13); R4 (0.56) differs from R3 by about 0.13, one sigma | Yes: 6 numbers (about 1 to 2 informative) against 6 to 7 free |
| F2 | 5 (T1 to T3) | 1 (T1) plus 2 directions | 1 | Yes: against 4 free |
| F3 | 3 | 3 (nalidixic acid not significant) | 2 | Yes: against 4 free |
| F4 | about 12 | about 9 (points), N not extracted | not computed; the paper's model already fits them (chi-square p 0.97 for H7, 0.26 for Cx26), so **they are not blind** | Possibly more numbers than free, but not blind, and geometry needs anatomy as data |

**Pooled across families,** the numbers (about 26 raw, about 17 magnitudes) and the free parameters (about 17 to
20, less 3 for the shared response layer) are roughly equal in count, and the per-number information is low.
**The honest summary:**
- There is no counting under which the scored numbers clearly exceed the free parameters.
- The only family where they might is F4, and its numbers are not blind.
- XC2 cannot fail as a replication of the incidence numbers.

**Role assignment (proposed, for any option that builds).**

| Role | Numbers |
|---|---|
| IN | injection stage and sites, doses, baths, scoring stage, the separation (one example embryo), every N, the reference incidences |
| CAL (the builder may see) | R3 pooled (the best-measured: N about 885 across three counts) as the response scale and the bath-Cl- hyperpolarisation, at an unmeasured chloride (so carried as a declared range) |
| SC (withheld from the builder) | R1 and R2 (the clean remote arms), R4 (ordering against R3), R5, R6, T1 and T2 (the sign and the dependence on HDAC1), B1's three arms as projections |
| Projections, not scored | all F4 arms; magnitudes inside overlapping intervals; the Kv1.5-Xrel3 against Gli1 difference |
| Never scored | fluoxetine, cadmium and H7 arms of T3 (no printed numbers) |

**Claim class.** (a) A **mechanism test**: which carriers are excluded by the sourced physical inputs, which survive,
and what properties a surviving carrier needs. (b) **Conditional projections** of incidence from a declared response
observer, labelled an observation model. It is not a replication, and it does not support the sentence "the model
reproduces the 2014 papers".

## 4. What could make XC2 failable on permitted public data

Rules: nothing is requested from authors (D440); only published and independent sources; one study is an indication
(D421 to D423, FR-63's countability gate). The three levers the user named:

**Lever 1: a physics test that does not use the response layer.** This is the one failable part, because it asks
the model for a number that independent measurements or closed forms can contradict.
- **P1, junction and medium spread (M1, M2).** The engine's chain or sheet of at least 300 coupled cells, with a
  gated Kv1.5 population, is compared against the closed-form cable solution and the volume-conductor point-source
  solution, with g_j, g_m, the cell geometry and the medium resistivity as declared ranges from independent sources.
  *Fails* if the engine's attenuation, input resistance or field differs from the closed form beyond tolerance
  (a qualification failure), and *yields an exclusion* if the closed form itself, across the sourced ranges,
  cannot deliver a millivolt-scale change at 4 mm.
- **P2, diffusion and loss (M3).** The engine's face diffusion with a first-order loss, compared against the
  closed-form steady profile and the time to reach it; yields the required D_eff and loss range for any diffusive
  carrier. Needs the long-time reduction, or a sheet small enough to reach steady state in minutes of model time
  with a rescaled D (a declared reduction, labelled).
- **P3, the uptake sign (M3).** With XC1's carrier and a shared limited pool, the model's sign of the remote effect
  against the observed sign. *Fails* the uptake-only mechanism if the model predicts at best about 1 or the wrong
  sign while four arms observe suppression. Conditional on the carrier's sourced law (XC1's oocyte qualification).
- **Honest limit.** Each exclusion is conditional on its input ranges. If the ranges are wide enough to admit the
  carrier, the exclusion fails and the lane learns the carrier is not excluded, which is also a result.

**Lever 2: two-study agreement.** What would count: an independent laboratory's remote or mosaic measurement in
embryos, or a second, independent report of remote suppression by a different route. The lane's literature
search found only the same laboratory's follow-ups (the 2015 and 2016 papers, Lobikin 2012). None is
independent. A search with Europe PMC's REST API or NCBI E-utilities (an honest tool name in the request header, polite pacing) for
independent remote or mosaic perturbation data in amphibian or fish embryos is part of option C. If two
independent studies agree on direction and approximate size, a model can be scored against both without being
fitted to either. Today there is one source, so every incidence number stays an indication.

**Lever 3: a better-measured dataset, or predictions compared with published numbers.**
- Counts with n exist, which makes intervals possible (section 1). They are about plus or minus 0.09 on a ratio near
  0.65. That is enough to reject "about 1" and not enough to rank mechanisms.
- Predictions can be compared with the published numbers only as projections: a declared observer, parameters set
  by the one calibration arm, the others reported with their intervals and their misses. This is the F6 outcome of
  the XC1 plan (a direct-voltage baseline ties) in its XC2 form: **any mechanism that gives a response near 0.65
  at the site fits.** The model must also beat B0, the systemic-effect baseline, to be informative.
- A better-measured dataset would have a voltage record or an uptake measurement in the remote or the site cells,
  with n. None is in the papers read. The independent oocyte and embryo electrophysiology (D440 item 1) can supply
  the input ranges for Lever 1; it cannot supply a remote-effect dataset.

**What would make an arm failable that is not today:** a second independent study of the remote effect; a
published voltage record from a remote-perturbation embryo; an N for the 2015 arms; a non-hyperpolarising control
channel arm. None can be obtained from the authors.

## 5. Options for the user

Prices are agent-days (ad), including gates, and CPU-hours on one core (S, the lead-side estimate pattern of the XC1
plan). All options need L0, the XC0 builder requalified to the D345 IDs, which landed on main (5092faa1).

| Option | What it builds | What it could show | Agent-days | CPU-hours |
|---|---|---|---|---|
| **0. Hold** | Nothing beyond this note | No new science; the XC1 carrier work proceeds on its own plan | 0 | 0 |
| **C. Data and input-range search** | A Europe PMC and E-utilities search (official APIs, an honest tool name in the request header, pacing, blocked texts listed as held) for independent remote or mosaic data, embryo junction coupling and input resistance (Slack and Warner 1973 and others), medium conductivity, effective small-molecule diffusivity in embryonic tissue; a countability table per D421 to D423 | Whether a second independent study exists; the input ranges for Lever 1; whether P1 to P3 are decidable at all | 1 to 2 | 0 |
| **A. Mechanism-exclusion study** (recommended after C) | Worlds for P1 (a chain and a sheet), P2 (diffusion with loss) and P3 (the uptake sign); a fresh code-blind references agent writes the closed forms (cable, point-source field, diffusion-reaction); a runner and a judge read a frozen rule; no new engine feature | Which of M1 to M3 are excluded or admitted by sourced input ranges, the required D_eff and loss, and that passive spread cannot carry a mV-scale change over 300 cells. The engine's qualification against the closed forms is itself a failable comparison | 4.5 to 6 (builder 2 to 3, references 1.5 to 2, runner and judge 1) | 8 to 30 (P2's long times dominate; a reduction or a rescaled-D world is declared) |
| **B. A plus a fitted observer on an embryo mosaic** | A, plus an anatomy-as-data layout generator (a general feature; needs the user's go and a design note first), an embryo-shaped mosaic of one to two thousand nodes with left-right and dorsoventral structure, a response observer on the validation side, identifiability report | Conditional projections for R1 to R6, T1, T2 and the F4 geometry; F8-type identifiability result; a test of M4 only as a labelled hypothesis | A plus 7 to 10 (anatomy 3 to 5; driver and observer 3 to 4; references 1) giving 11.5 to 16 | A plus 40 to 120, giving 50 to 150 |
| **D. A plus regulation to behaviour in the engine** | B plus G-O2 and the charged-ligand occupancy read (XC1 landings L5, L6) | HDAC state to incidence inside the engine, worth it only with two independent datasets (the two-studies rule) | B plus 12 to 25, giving 24 to 40 | B plus 50 to 200 |
| **E. A bacterial population species** | A general population or agent species with motility, secretion and surface binding | M5 only | 8 to 15 for the feature, plus qualification | 50 to 200 |
| **F. Stop** | Nothing; redirect the slot to XC3 or XC4 | Nothing new on remote influence | 0 | 0 |

**Recommendation.** Option C now; option A when C returns the input ranges. Together they cost about 5.5 to 8
agent-days and 8 to 30 CPU-hours, need no new engine feature, produce one result that can fail (the engine against
closed forms, and an exclusion conditional on sourced ranges) and say plainly what the incidence numbers cannot
test. Option B only if the user wants the embryo mosaic and its general feature for other reasons; option D only
after a second independent dataset; option E is not recommended.

## 6. Risks and ambiguities

- **U1** (units). The 2014 percentages are relative changes in a fold-change figure; the 2015 percentages are points
  of incidence. The note treats them so (section 1). A misreading changes ratios by up to a factor of two.
- **U2.** The Kv1.5 Xrel3 effect is 34.9 % in the text and 39.4 % in the caption of the same figure (ratios 0.651 and
  0.606). Both are carried, the interval covers both.
- **U3.** The three high-Cl- KRAS counts (37.5, about 31, 31.5 %) come from three figures of one paper. They are
  replicates of one study, not three studies.
- **U4.** The reference group's N is printed only for R3 and B1; the intervals use the treated N for both (S).
- **U5.** Xrel3 and Gli1 have different reference groups. They are never pooled with KRAS (the XC1 rule, F7).
- **U6.** The 4 mm, 300-cell separation is one example embryo's estimate, not a protocol value.
- **R1 (duration).** The exposure is days, not seconds. The long-time reduction is XC1's open item R1 too.
- **R2.** The sourced input ranges (g_j, g_m, medium resistivity, effective D) may be wide enough to admit a
  carrier. Then option A's exclusions do not bind and it says so.
- **R3.** The adviser's constraint stands: the lane's agents have read every XC2 number. Anything re-run on
  them is analysis, labelled as such, never a registered blind test; withheld roles in section 3 are for
  any future builder, who must not be an agent that has read the scored numbers (the plan agent's rule).
- **R4.** The 2013 carrier-qualification dependencies of XC1 (charged-row material term, charge on every diagram
  edge, the oocyte comparison) matter to XC2 only for P3. P1 and P2 need none of them.

## 7. Items held, not obtained

- The 2014 paper's Supp. Fig. 1 and Fig. 5B bar values for fluoxetine, cadmium and H7 (text names no numbers).
- The 2015 paper's N per arm (not extracted for this note; its figures give percentages).
- Slack and Warner 1973 (Xenopus embryo intracellular and intercellular potentials, PMID 4737870): not open access;
  held. Its use for junction coupling is a candidate task for option C, from the abstract record only unless open.
- Lobikin et al. 2012 and the 2013 review: not open access; same laboratory in any case.
- Nothing was requested from any author (D440). No paper's PDF or full text is committed.

## 8. What was run

Only desk arithmetic in plain Python (delta-method intervals, a cable attenuation table, a diffusion-time table, a
point-source field) on CPU 7 in a 4G scope, importing nothing of the engine. No engine call, no compile, no
step, no test. The arithmetic's inputs are in sections 1 and 2; the baseline incidence of 0.35 and the reference N
equal to the treated N are the S assumptions that matter.

## 9. Option C's first results (30 November 2026)

Europe PMC REST only, abstract-level, nothing countable yet (the full texts are not read). Details are in the lane
folder, `xc2-search/C_FINDINGS_20261130.md`.
- **No independent remote or mosaic dataset was found.** Independent neighbours: an open Xenopus paper on mechanical
  strain from kRasV12 clusters on neighbouring host cells (Moruzzi et al. 2021, CC BY; a mechanical carrier, M7, not
  bioelectric), and an open zebrafish paper on a millisecond long-range depolarisation after injury (Liu et al. 2026,
  CC BY-NC, analysis only).
- **Junction coupling in embryos:** every classic source is closed and held; none concerns ectoderm at tailbud stages.
  P1 must sweep the coupling.
- **Medium resistivity** follows from the bath composition (about 10 ohm-m, S). **Butyrate loss in embryo tissue:** no
  source. **Effective diffusivities:** only protein morphogens in zebrafish are open.
- **Correction to section 2's M2 reading.** The thermal-noise limit for a direct cellular response to a field is about
  1e-3 V/cm broadband and about 1e-6 V/cm narrow band (Weaver and Astumian 1990, abstract only). On assumed inputs (S) a
  point current reaches the broadband limit at about 2 uA and the narrow-band limit at about 2 nA at 4 mm. So a field
  falls short at the broadband limit for currents below about 2 uA, and is **not** excluded at the narrow-band limit.
- **The threshold at the oncogene site** can come only from the incidence data in what was found. Option A is therefore
  a test only for statements with a physics floor, and a projection for anything stated against the pathway's threshold.
