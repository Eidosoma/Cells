# A label on an exchangeable group, through reversible conversions (FR-58): design note

**Status: a design, written 25 November 2026 at main 0767867f on branch `fr58-design`. Nothing is built.**
- **Answered on 25 and 28 November 2026** (D385, D430), and recorded on 29 November at main b96cab59, on the same
  branch (§15). Where §15 differs from §1 to §14, it holds.

Integration grants no acceptance (D143). **S** marks this note's own reading or derivation. Paths and IDs in §1 to §14
are those before the rename (D345, D346); §15 gives today's where they differ.

**The request:** FR-58 in [FEATURE_REQUESTS.md](FEATURE_REQUESTS.md), normal priority (the user, D365).

**Engine models it would run:** `resolved_pump_composite@1` over `resolved_pump_tissue@3`, with
`neutral_arrival_labels@1` (the label owner) and `local_species_reactions@1` (its passive law,
`ideal_detailed_balance_mass_action@1`, and its driven laws `mass_action` and `michaelis_menten`).

**The numbers** come from six probes (A to F) and one 60-digit decimal script, on CPU 4 under the timed lock. A and D
ran main's own operators in NumPy. B, C and E ran prototypes of the update beside main's kernel. No program was compiled
and no world was run. `/mnt/workspaces/Cells/fr58-design-20261125/probe/` holds scripts and outputs.

**Words.**
- A *group* is a part of a molecule, such as X in A−X, that a conversion moves whole from one species to another.
- A *carrier* is one place the group sits: a species, and how many equivalent *copies* one molecule of it holds.
- *Exchangeable* is chemical here. FR-52's exchangeable units are a statistical statement.

## 0. Summary

| | |
| --- | --- |
| **Today** | The reactions already compute both one-way extents of every route. The pairing of donor and product is lost before the label owner sees them: products join their species' arrival label. FR-58's example reads 0.36788 fmol of label on A−X and 0 on B−X at 1 s, so 63% of the label has gone to the base (A) |
| **Representation** | An optional `groups` key on the label owner. Each (group, carrier) pair is one more labelled row, so transport, washes, replacement, windows and restart come with it. No new state field and no new ID (§4, §5) |
| **The map** | Conservation decides it where it can, and the definition declares it where two pairings are legal (FR-52's rule, D376). The owner holds it. The reactions' declaration does not change (§5) |
| **The update** | The label amounts take the reactions' own three stages. It conserves each label, cannot go negative in an accepted half-step, and equals explicit label rows at rounding (§6) |
| **Exact, and not** | Exact to rounding, within a node: each label's total, the end split, one-way conversions, and the scheme's own closed form. The analytic exchange curve is met at third order: 2.2e-8 fmol at dt = 1/64 s (§6.3). Beside transport the label is second order, as today |
| **Refused by name** | Laws without one-way rates, cycle laws that change a carrier at one end only, closures, the gene unit's rows, an unbalanced or ambiguous map (§3, §8) |
| **Tests** | Rows in existing files. No new file and no new compile. About 15 to 19 s, estimated (§10) |
| **Registered comparison** | None. Values frozen here, and an independent acceptance (§11) |
| **Price** | 4 to 4.75 agent-days, after the rename (§13). Four questions (§14) |

## 1. What FR-58 asks, in the engine's terms

A closed reaction at a node has two one-way extents in each half-step, forward and reverse. Both are ≥ 0, and their
difference is the booked extent. Carrier i holds c_i copies on each of its n_i fmol of molecules, at label shares s_i.

- **Each direction carries its donor's fraction.** A forward extent moves m_ij copies from carrier i to carrier j at
  i's shares. A reverse extent moves them back at j's.
- **Expected, and closed on its own (S).** Molecules of one species at a node are well mixed and react at rates that
  read no label. So the expected labelled copies moved are the one-way amount times the donor's share. Each group's
  shares then obey a linear system of their own, with no joint distribution over groups.
- **The example** is a 1 pL cell with 1 mM of each species, c0 = 1 mM, equal μ° and k_f = 1 /s. Main's operator gives
  1 fmol/s each way, with a net extent, heat and work of exactly 0 (A).
- **The closed form (S).** Two carriers holding a and b fmol of the group and exchanging R fmol/s each way relax at
  λ = R (1/a + 1/b). The label on the second is L b/(a + b) (1 − e^(−λt)). (McKay's exchange law, 1938, from memory and
  not read.) At a = b = R = 1 this is FR-58's (1 − e⁻²)/2. The label first arrives at R = 1 fmol/s, and at 0.98454
  fmol/s on average over the first 1/64 s.
- **Uses (D144):** a transferred phosphoryl or amino group, a ligand through an explicit complex, an isomerisation, a
  group passed round a driven cycle.

## 2. What today's label machinery covers

| Piece | Covered? | Why |
| --- | --- | --- |
| Both one-way extents of a route | **Yes** | `route_rates(one_way=True)` at each stage: a passive route's two unidirectional fluxes, a driven route's own rate and 0. Forward less reverse is the booked extent at rounding |
| Which product takes the consumed group | **No** | `one_way_moves` sums the routes onto species rows and returns no transfer. Products join their arrival label ([labels note](NEUTRAL_LABELS_DESIGN.md) §9). That is right for an arrival-time label and stays |
| Material keeping its label between two species' rows | Kernel only | D296's pool reporters carry between sites of different rows (`advance_transfers`; the gene unit uses it). The reactions report no such carry, and the kernel does not conserve a label between unequal pools (§6.5) |
| Two labels that move apart on one species | **No** | One share vector per species |
| A zero start, windows, the domain, checkpoints, held baths | **Yes** | Per labelled row |
| A carrier moved whole: faces, routes, kinds' crossings, exchange, turnover, replacement@1, washes | **Yes** | Reports are per row, and a species given twice is reported twice. D checked exchange, reactions and turnover. The faces, routes, kinds and the wash were read |
| The gene unit's rows | **No** | It sums over labelled rows. A row given twice doubles what its hold carries and misaddresses it (D) |

## 3. Which laws give one-way rates

| Law form | One-way rates | Version 1 |
| --- | --- | --- |
| `ideal_detailed_balance_mass_action@1` | k_f Π a^α and k_f e^Δμ° Π a^β. D152 declares each direction an elementary step | Carried both ways |
| `mass_action`, `michaelis_menten` (driven) | One-way by declaration: the rate and 0 | Carried forward |
| Source and sink reactions, turnover | One-way | New copies join the group's arrival label. Lost copies leave at the carrier's shares |
| Faces, constant-field routes, flux-force crossings | Two linear terms; J₊ and J₊e^x | The whole molecule moves, as today |
| Cycle laws (factored, monomial, diagram) that change a carrier at one end: ATP to ADP and Pi, ATP synthesis, adenylate kinase, the held reductant supply | Rates of **complete cycles** only. A group may also exchange through partial steps that the law does not resolve (S) | Refused (Q2) |
| `net_flow`, the inward rectifier | None | Refused |
| `rapid_binding@1`, the proton buffers | None: instantaneous closures | Refused |
| The gene unit's chains, degradation and lumped recharging (two elementary steps) | One-way parts of whole conversions. Nothing holds a residue's label inside a chain | Refused |
| `site_occupancy@1`; the unit operators | k_on c R and k_off B; events | Refused today: they report no moves |

- **"A law that gives only a net rate" is refused by predicates that exist.** The owner passes the carriers' species
  where it passes labelled species now: `label_refusals` (net-flow, rectifier, chemistry at one end, held rows),
  `closure_errors`, `in_step_errors` and `operator_errors`. FR-58 adds to the one-ended message that the group needs a
  separate kinetic basis.
- **D152 holds no net-rate reversible law.** Its version 1 leaves out reversible Michaelis–Menten. A mechanism whose
  partial steps matter is declared as its elementary steps, and the group follows each step.
- **FR-50's step rule is not needed.** A split part's one-way extents come from its own stages, with no gap to close.

## 4. Options for the representation

| Option | For | Against |
| --- | --- | --- |
| **A. A share per (group, carrier) row, in the label owner (recommended)** | One owner of shares. Every mover's report, the wash, replacement and restart apply as they are. The physics' definition does not change | The owner's declaration grows |
| B. An extra species row per labelled isotopomer | No new code | Each row has its own potential. By the time its label is even, FR-58's example would have booked 2 ln 2 RT·fmol = 3.573 pJ of mixing heat at 310 K, where the physical run books 0. A label starts at the trace. Rows and reactions multiply. D300 retired this form |
| C. A mapped reaction: the map and the shares in the reactions | The map sits beside its chemistry | An observation enters the physics' declaration, fingerprint and batch signature. Each later law would carry its own share code |
| D. A host reading of saved one-way extents | No traced change | Needs those extents saved every step (FR-50's priced door), and misses transport |
| E. A second owner beside the labels | The labels untouched | Two authorities for shares, and a second hook on every reporter |

**The entities (D142).** A group owns its labels. A carrier row owns its shares at each node. A conversion, one reaction
at one site, belongs to the reactions. The map belongs to the owner.

## 5. The declaration and the map

```json
"groups": [{"id": "X", "moiety": "X", "labels": ["unlabelled", "tracer"],
            "carriers": [{"species": "AX", "copies": 1,
                          "initial": [{"node": "cell_0", "shares": {"tracer": 1.0}}]},
                         {"species": "BX", "copies": 1, "initial": []}]}]
```

- **`groups` is optional.** Omission is the only spelling of none, and an empty list is refused (D371). The first label
  is the base.
- **A carrier** may add an `id` (default: its species), so a species with two inequivalent positions is listed twice.
  Its copies are equivalent: one that leaves is drawn uniformly from them (S).
- **`moiety`** names the network's moiety that the group is, or is null. With one, the copies on each listed species
  must equal its declared count. Then no species that holds the group is missed, and D152's integer check already
  conserves it.
- **New copies** take the label of a `label_arrivals` entry `{group, carrier, schedule}`, or the base.

**The map, per closed reaction and group.** Let R_i = α_i c_i be the copies consumed from carrier i and P_j = β_j c_j
those made on carrier j. The table m_ij of whole numbers has these as its sums, and ΣR = ΣP or the reaction is refused.
- **One legal table resolves by rule,** and declaring it is refused ("resolved by rule; omit it"; D376). The table is
  unique exactly where one side has a single carrier (S; F agrees by brute force on all 1,912 reactions with up to
  four carriers a side and one to three copies each).
- **Two or more legal tables need an entry,** `"conversions": [{"reaction": id, "pairs": [[from, to, count], ...]}]`
  on the group. Undeclared, the reaction is refused as ambiguous.
- **A carrier on both sides of a reaction** is refused, as FR-52's Q3 was.

The engine checks counts, never chemistry: which atoms move is the definition's statement.

## 6. How a conversion moves the group

### 6.1 The report

- **A reporter that converts species** declares `LABEL_CONVERSIONS` (static, by class). Host side,
  `label_conversions(declaration)` gives each conversion's ID, node, reactants and products, and whether it is closed, a
  source or a sink.
- **Where the owner declares groups** (static, by its layout's shapes), the labelled half-step also returns
  `ConversionStages`: the labelled rows' amounts at the three stages [3, m, node], and each conversion's forward and
  reverse amounts [3, conversion], h times its stage's one-way rates, each ≥ 0.
- **The reactions compute all of these now.** They read no share and know no group. Without groups the call and its
  return are today's. The composite passes the request along: one line.
- **The contract's other parts are unchanged.** The owner reads the new part by the reporter's flag, never by its shape
  (FR-44's rule).
- **`site_occupancy@1` and `templated_polymerisation@1`** step by SSPRK(3,3) too, so this report fits them later.

### 6.2 The update

With x = c n s, and D_s the copies that stage s moves by label (each arrival at its source's x_s/(c y_s), each departure
at the carrier's own, y_s the stage's amounts), `label_shares.advance_conversions` is the reactions' scheme:

    x_2 = x + D_1,   x_3 = x + (D_1 + D_2)/4,   x' = x + (D_1 + D_2 + 4 D_3)/6,   s' = x' / Σ_labels x'

- **A group row takes every reaction move from the stages:** conversions, sources and sinks. The reactions' own `out`
  and `into`, at the arrival label, are not applied to it. They still advance the species' own labelled rows, as today.
- **A carrier where nothing arrives** keeps its shares bit for bit.
- **`label_closure_relative`** reads, for a group row, |Σ_labels x' − c n'| over the amounts involved: rounding.

Measured in C, on random networks near the stage edge (6,000 half-steps, about a third of the pools at 1e-12 fmol) and
on the cases named:

| Property | Why | Measured |
| --- | --- | --- |
| Each label's total is conserved | A carry leaves one carrier and enters another once | 4.0e-16 relative |
| The labels sum to the row's amount | The labelled carries sum to the one-way amounts | 6.7e-16 |
| Never negative in an accepted half-step | Below | None negative |
| A zero share stays exactly 0 until its donor holds it | Every carry is a product | Exact |
| Equal to explicit label rows under the same scheme | It is that scheme on those rows | 1.1e-15 (net conversion, 128 half-steps) |
| Third order | As the physics | Ratios 8.4 and 8.2 per halving |

**Non-negative (S).** Let θ_s = h L_s ≤ 1/2 be the reactions' own stage condition, with L_s a species' unidirectional
loss per amount, and G_s ≥ 0 the gains. Then x_2 = (1 − θ_1) x + hG_1, x_3 = ¾ x + ¼ [(1 − θ_2) x_2 + hG_2] and
x' = ⅓ x + ⅔ [(1 − θ_3) x_3 + hG_3]: every term is ≥ 0. So a group's shares lie in [0, 1] whenever the physics
accepts the half-step.

### 6.3 Steady state, reversal and mixing: what is exact

| | Exact to rounding | At third order |
| --- | --- | --- |
| **Steady state** (net zero, or a driven cycle) | Each label's total. Equal shares stay equal. The scheme's closed form, (1 − R(z)^S) b/(a + b) after S half-steps, with R(z) = 1 − z + z²/2 − z³/6 and z = λh (C: 2.2e-16) | The analytic curve. R(z) stands for e^(−z), so the share difference is off by λt z³/24 relative. In one half-step at the stage edge (z = 1) it is off by 3.5% of its starting value, 9.4% of its end value. FR-58's example: 1.4e-6 fmol at dt = 1/16 s, 2.2e-8 at 1/64 s |
| **Reversal** | The sign of the net is never read. In a one-way conversion the donor keeps its shares, and the receiver gains share times the amount moved. Running it back does not unmix (E: 3e-16) | Label amounts while both directions run and the net is not zero |
| **Mixing with an unlabelled pool** | The total and the end split, whatever the pool's size. Copies from a source, or a washed buffer, join the base | The curve |

Where an analytic curve exact to rounding matters more than these, Q1 gives the alternative and what it costs.

### 6.4 How exchange with a pool is booked

- **Another carrier is the pool:** a carry each way. Nothing enters or leaves the group's books.
- **A source or a sink:** arrivals at the arrival label, losses at the carrier's shares.
- **A washed node (FR-44):** x = (n − r) s + a at the base, exactly. `label_outside_removed_fmol` counts molecules of
  the carrier, and the readout multiplies by its copies.
- **A held bath** keeps its base. What enters it is not recorded by label: today's limit, unchanged.

### 6.5 The updates considered

| Update | Steady state, pools 1:3, 1.5 fmol/s, dt 1/64 s | Net conversion, dt 1/64 s | Domain |
| --- | --- | --- | --- |
| **K1. The reactions' stages (recommended)** | Curve 3.3e-8 fmol; total at rounding | 4.2e-8, third order | Shown above |
| K2. Today's predictor–corrector between row sites | Curve 4.9e-6; **total +6.6e-6**, and four times that at twice the step | 7.0e-6, second order; total −9.9e-6 | Any step |
| K3. The exact linear solve, by the uniformised series `population_unit_turnover@1` uses, each carry at its donor's mean share | At rounding | 6.8e-7, second order; total at rounding | **Fails at a start from traces:** −5.2e-5 fmol and a share of 1.00007 (C). It mixes the engine's stage flows with a model that disagrees with them there |

- **The request's own numbers cannot tell these apart.** At equal pools K2 also gives 0.43233 at rounding and keeps the
  total. So the rows are judged on unequal pools, three carriers and a net conversion.
- **K1 covers conversions only,** so it supersedes nothing and nothing is retired. Transport between nodes, and the gene
  unit's holds, keep today's update, whose label totals hold to second order ([labels note](NEUTRAL_LABELS_DESIGN.md)
  §8).

## 7. Passive, restart, washes and composition

### 7.1 Passive on the physical rows

- **Nothing reads a share:** no law, ledger, heat, random draw or validity check of the physics. The report reads the
  stages the physics has already computed.
- **Shown by compiled twins, not argued.** A compiler can fuse a sum differently once it has another reader (D148). The
  twins compare every field, observation and diagnostic, bit for bit (`same_physics`). If one moves, the stages pass
  through `optimization_barrier`, and the twins are rerun.
- **No step is refused that the physics accepts.** The owner's share domain can refuse a step today, and FR-50's records
  never do. FR-58 keeps the owner's check. §6.2 shows that a conversion cannot make it fire, and the updates for
  transport, turnover and washes are non-negative for any step.
- **Worlds without groups (D148):** the layout gains zero-size arrays, as the state did for FR-44. Crossrev's sets hold
  no labelled world, so the landing also compares the label tests' worlds and World L's saved fields before and after,
  bit for bit.
- **Cost when declared (S):** no extra rate evaluation, and three passes over conversions × labels per half-step. Each
  saved row grows by the group rows' labels × nodes. **Undeclared: nothing.** `to_dict` omits `groups`, so today's
  labelled definitions keep their fingerprints.
- **Arrival labels do not change,** so FR-38 v2's and FR-49's numbers do not move. The state's field names are today's,
  so FR-49's `LABELS_ONLY` needs no erratum. The alternative, fields of the groups' own, would need one, as D364's does.

### 7.2 Restart, washes and the neighbours

| With | What happens |
| --- | --- |
| Restart | `label_share` and `label_outside_share` carry the group rows. The map is layout. A cut at any step needs nothing more |
| A wash (FR-44), and later the router (D362) | Per row, by FR-44's exact map. A routed portion carries its source's shares |
| Transport, kinds, exchange, turnover, replacement@1 | Per row, as a labelled species. A newcomer's copies take the arrival label |
| FR-42's species labels | Independent rows. One species may have both |
| FR-45's sites | `site_occupancy@1` reports no moves, so a label owner beside it stays refused (D327's step 3 will admit unlabelled rows only). Sites as reporters (1.25 to 1.75 days, the FR-44 and FR-45 note §18) would make bound pools carriers. FR-45's protocol is untouched |
| FR-49's compartments | Labels and reactions are admitted there, and a conversion is local to a node. A row checks it. World B, C1 and C2 are unchanged |
| FR-38's transcription labels | Unchanged. A tracer on a monomer is not carried into a chain, as today |
| FR-50 | Phase 2 is not needed. The reactions' one-way extents become recordable from the same report (Q4) |
| Batches | The map is part of the batch signature |

## 8. Refusals and domain

Nothing that parses today changes, since `groups` is an unknown key today. Groups newly parse beside every operator the
labels are admitted beside, and the builder lists those from the composition matrix (D327). Each of these is refused by
name, with a row:
1. **A malformed group:** an unknown species, node or label; shares that do not sum to 1, or at a held bath; a copy
   count that is not a positive integer; a repeated ID; an empty list; a species the network does not list.
2. **A group no closed reaction carries between two carriers:** "declare it under `species`".
3. **A closed reaction that does not balance the group:** both counts, and "declare the missing carrier".
4. **A moiety** some listed species' copies do not cover.
5. **The map:** ambiguous and undeclared; unique and declared; an entry with other sums, an unknown pair or a repeat; a
   carrier on both sides.
6. **A mover without one-way parts** (§3), and **a carrier the gene unit lists,** since a row given twice breaks its
   report (D).

**Domain:** the reactions' own stage condition, dt L ≤ 1. Nothing further.

## 9. Readouts and their classes

A host readout, `group_amounts`, gives for each group, carrier, label and node the expected labelled copies in fmol,
copies × amount × share at each saved row, and their totals. It reads saved columns and adds none.

| Readout | Class |
| --- | --- |
| Every physical field, observation and diagnostic, with and without groups. A restart. A world without groups. Zero and base-only shares, and a donor's shares where nothing arrives | Bitwise |
| Partition, each label's total, explicit label rows, one-way identities, the wash, the scheme's closed form | Rounding: 32 (S + 8) u × the group's copies at the node, u = 2⁻⁵³, S half-steps (S; the build re-derives the constant from its operation count) |
| The analytic curve; a net conversion | Order window 7 to 9 per halving, and a size |
| The same beside transport | Second order (today's transport update), window 3.6 to 4.4 |

## 10. Acceptance, controls and plants

**Values frozen here, before any build** (`reference.py`: 60-digit matrix exponentials, standard library only, no
engine code). In the compiled world, G−X + H ⇌ G + H−X at k_f = 1 /s, in the 1 pL cell (1 fmol of each: FR-58's
example) and at the 1 pL outside node (G−X and G 1 fmol, H and H−X 3). X is on G−X and H−X. Y, the second group, is G's
own body, on G−X and G. All label starts on G−X, 1 fmol of X and 1 of Y at each node. Values at 1 s, in fmol:

| Node | Label | Analytic | The scheme, dt = 1/64 s |
| --- | --- | --- | --- |
| Cell | X on H−X; Y on G | 0.43233235838169365 | 0.43233238016329959 |
| Outside | X on H−X | 0.73626327083344936 | 0.73626334247154521 |
| Outside | Y on G | 0.49876062391166682 | 0.49876065704460395 |

**FR-58's targets, and the rows that hold them:**

| Target | Row |
| --- | --- |
| Label first arrives in B−X at 1 fmol/s | N10: after one step of 1/64 s, 0.01538338276182796 fmol (scheme 0.01538338519923046), a mean of 0.98454 fmol/s. The net-rate reader and today's rule both read 0 |
| 0.43233 fmol on B−X at 1 s | The compiled world's cell |
| Total label 1 fmol, net extent 0 | The same: the total within the rounding bound, `reaction_extent_fmol` exactly 0 |
| The observation off: amounts, heat and work unchanged | The compiled twins, bit for bit |

Host rows, on the reactions' own half-step in NumPy:

| Row | Case | Value at 1 s, or check |
| --- | --- | --- |
| N1 | Net conversion: A−X 2, B 1, A 0.5, B−X 0.5 fmol, k_f = 1 /s | 0.75 (1 − e^(−1.5t)) + 0.35 (e^(−1.5t) − e^(−4t)) = 0.65433746232957111 on B−X. Error 4.2e-8 at 1/64 s, order window |
| N2 | Driven cycle A → B → C → A, pools 1, 2, 4, 1 fmol/s round | 0.37847838745075194, 0.48004348530073158, 0.14147812724851648 (scheme 0.37847838072252778, 0.48004349909425589, 0.14147812018321633) |
| N3 | Example pools, B−X made unlabelled and lost at 0.6 fmol/s | 0.53249626446811114 on A−X, 0.32481112510554135 on B−X (scheme 0.53249624361783004, 0.32481115304006911) |
| N4 | PP ⇌ 2 P, copies 2 and 1, 1 and 1 fmol, 1 fmol/s of PP each way, all of PP labelled | 0.63347528775475737 on P (scheme 0.63347534218183401) |
| N5 | One way, then back (two driven routes, scheduled) | Donor's shares bit for bit; the receiver's identity at rounding |
| N6 | Explicit label rows through the engine's own network | Equal at rounding |
| N7 | Random networks at dt L = 1, from traces | Domain, partition, totals |
| N8 | A carrier's row twice in the wash's report, FR-44's 12 fmol example | 25% to 18.75%; the other rows unchanged |
| N9 | Two carriers on each side | Both legal tables, each against its own expm |
| N10 | FR-58's example after one step | Above, at rounding of the scheme's value |

**Controls:** the groups removed (the twin: amounts, heat, work and the net extent); every multiplier 0 (shares bit for
bit); label already even (stays); all base; the two sides swapped; a world without groups unchanged.

**Plants,** at dt = 1/64 s:

| Plant | Cell: label on H−X (truth 0.43233) | Outside (truth 0.73626) |
| --- | --- | --- |
| A net-rate reader | 0 | 0 |
| Today's arrival-label rule | 0; G−X keeps 0.36788 | 0; G−X keeps 0.04979 |
| Both directions halved (closure cannot see it) | 0.31606 | 0.64850 |
| The receiver's share used for the donor's | −3.19 | −40.2 |
| The reverse dropped | 0.62926, total 1.629 | 1.87921, total 2.879 |
| K2 in place of K1 | 0.43233: **blind** | total 3.0e-5 too large |
| Y given X's map | 0.43233 on H−X, where Y is 0: label in the wrong place | 0.73626, likewise |
| Copies read as 1 (N4) | | P 0.43233, not 0.63348 |
| The cycle's map transposed (N2) | | 0.07074 and 0.55078 on B and C |
| Group rows reset at a resume | | Shares not those saved |

**Cost (D224).** Seconds are estimates.

| File | Rows | Seconds |
| --- | --- | --- |
| `test_neutral_arrival_labels.py` (tier 2, 59.93 s of the 90 s cap) | The compiled world gains four species, the reaction at two sites and the groups; no new compile and no new observation time. N1 to N7, N9, N10, the refusals and the plants | +10 to 12 |
| `test_neutral_labels_resume.py` (tier 2, 59.83 s) | It reuses that world, so the resume carries the groups; one assertion | +4 to 6 |
| `test_wash_schedule.py` (9.7 s), `test_cell_owned_compartments.py` (10.9 s), `test_pump_composite_contract.py` (14.55 s), tier 1 | N8, the compartment row, the hook's declarations | +0.6 |

## 11. Registered comparison: not needed

The feature adds no physics. Its targets are closed forms of a declared law, and it fits and scores nothing measured.
The risk is a misread map or direction, which the plants and the frozen values cover.
- **Independent acceptance instead:** a fresh agent, reading FR-58 and §10's inputs but no code and no builder's test,
  recomputes the references and judges the landing head, as D306 did for FR-42's kinds.
- **Independent references:** `reference.py`'s matrix exponentials, N1's closed form, and N6's explicit rows, whose path
  through the engine is different.
- **If a study later scores measured isotope exchange,** its own registration names `group_amounts` (D308).

## 12. What is not claimed

- **No isotope effect:** a label changes no rate and no equilibrium.
- **Expected amounts only.** No joint distribution over groups, copies or positions, so no isotopomer or mass
  distribution, and no count noise.
- **The one-way rates are the declared law's.** An enzyme's partial steps can exchange a group faster than its lumped
  conversion, and different substrate pairs at different rates (S). A lumped law shows neither.
- **The map's chemistry,** and that the copies are equivalent.
- **Agreement with any measured exchange,** and any claim on an enzyme.
- **A held bath's label inventory.**

## 13. IDs, price and order

**IDs.** None is minted, and each major stays: `cells.operator.neutral_arrival_labels@1`,
`cells.operator.local_species_reactions@1`, `cells.model.resolved_pump_composite@1` and
`cells.model.resolved_pump_tissue@3`, as in the rename's candidate table at 0767867f. The passive law's ID,
`ideal_detailed_balance_mass_action@1`, has no row there: `SUMMARY.txt` classes it as legacy's alone, though
`species_reactions.PASSIVE_LAW` is live and definitions spell it. The lead rules before the move.

| Piece | Agent-days (S) |
| --- | --- |
| The owner: `groups`, the map's rule and checks, refusals, binding, view sets, summary, batch signature | 1 |
| The contract and its checks, the reactions' report, the composite's line | 0.5–0.75 |
| `advance_conversions` | 0.25–0.5 |
| `group_amounts` | 0.25 |
| Rows and plants | 0.75–1 |
| Documents: the labels note, two library pages, the composition matrix, the FR index, PROGRESS | 0.25 |
| Independent acceptance (Q3 (a)) | 0.5 |
| Gate and landing | 0.5 |
| **In all** | **4–4.75** |

- **Order:** after the rename, which rewrites these files. The router edits the same owner and contract, so the two land
  serially.
- **Doors, priced (S):** sites 1.25–1.75; cycle laws, Q2; residues through the gene unit's chains 3–4; the gene unit's
  holds and exports on K1 0.5–0.75, after FR-38 v2's judged run, since it would move their label numbers.

**For the lead's ruling, as recommended above:** the names (`groups`, `LABEL_CONVERSIONS`, `ConversionStages`,
`advance_conversions`, `group_amounts`); copies and positions in version 1, since they are data; `moiety` optional.

## 14. Questions for the user

**Q1. Must the steady-state exchange curve be exact, or is third order enough?**
- (a) Third order, K1. Totals, end states and one-way moves are exact to rounding. The example is within 2.2e-8 fmol at
  dt = 1/64 s.
- (b) Exact at steady state: K3, with its rates iterated until they agree with the reported amounts (S, not run: C ran
  K3 without the iteration). +0.75 to 1 day, about a hundred carries per half-step instead of three, and second order
  in a net conversion. Its domain would be argued, not proved.
- (c) Today's kernel, K2. −0.25 day. Label totals drift at second order between unequal pools.
- **Recommended: (a).** It conserves each label and never leaves its domain, so the observation cannot stop a run, and
  its error is the reactions' own scheme's. Neither of the others has all three.

**Q2. Cycle laws that change a carrier at one end (pump fuel, ATP synthesis, adenylate kinase)?** FR-58's second reason
names this refusal.
- (a) Refuse by name. A group there needs a separate kinetic basis.
- (b) Admit a flux-force law where the definition states that the group moves only in complete cycles, carried at J₊ and
  J₊e^x. +1.5 to 2 days, and the statement is recorded with the run.
- (c) Carry the label on the enzyme's states, for diagram laws. +3 to 4 days.
- **Recommended: (a) now,** with (b) when a study needs it. In (b) the label is a lower bound wherever partial steps
  exchange.

**Q3. Qualification.**
- (a) The frozen values, the builder's rows and an independent acceptance. 0.5 day, in the price.
- (b) A registered comparison with code-blind references. +0.75 to 1 day.
- (c) The builder's rows alone. −0.5 day.
- **Recommended: (a).**

**Q4. Record the reactions' cumulative one-way extents too** (FR-50's priced door, 1 to 1.5 days on its own)?
- (a) Not now. FR-58 does not ask for them.
- (b) With this build, opt-in per route. +0.5 to 0.75 day, since the report carries them.
- **Recommended: (a).** A label cannot show a one-way extent where the shares are equal, so (b) is worth taking if that
  reading is wanted.

## 15. Answers (25 and 28 November 2026, D385 and D430)

The user delegated the four questions to the lead, who ruled with the adviser: Q2 on 25 November (D385), and Q1, Q3
and Q4 on 28 November (D430, item 3): "FR-58 1a 3a 4a, with no row fuel now and a fresh price at its plan step". D430's
general rule (item 2) applies as well. Recorded on 29 November 2026 at main b96cab59, before the build's plan.

1. **Q1, the exchange curve: (a), third order, by K1.** The label amounts take the reactions' own three stages (§6.2).
   - Within a node, each label's total, the end split and one-way moves are exact to rounding.
   - The analytic curve is met at third order (§6.3).
2. **Q2, cycle laws that change a carrier at one end: (b)** (D385).
   - A flux-force law carries the group in complete cycles, forward at J₊ and back at J₊e^x, where the definition
     states that the group moves only in complete cycles. The statement is recorded with the run.
   - The claim is limited. Wherever partial steps of a cycle exchange the group, the label is a lower bound, and any
     comparison with a measured incorporation is one-sided.
   - The state-resolved form, (c), would be a new law with sourced step rates: a separate request (D385).
   - Net-flow forms, closures and the gene unit's rows stay refused (§3, §8).
   - **No row fuel now** (D430). D385 noted that the live Na/K pump takes its fuel from maintained reservoirs, not
     species rows, so a label on its ATP needs row fuel for that pump, a candidate request. D385's order was FR-59,
     row fuel, then FR-58 with (b). D430 builds no row fuel now.
   - **S, not a ruling:** without row fuel, (b) can reach only populations whose carriers are moved species rows,
     since held fuel keeps today's refusal (its maintenance's new material is not reported). The build's plan reports
     what that leaves.
3. **Q3, qualification: (a).** The frozen values (§10), the builder's rows and an independent acceptance.
   - **D430's general rule.** A claim that is an identity or a closed form needs no registered comparison, provided
     two things hold: an agent who is not the builder evaluates it as an independent acceptance, and a plant shows
     that each check can fail.
   - **Where the energy ledger itself becomes an identity, an outside reference is still needed.** That is not this
     note's case. FR-58 books no energy and changes no ledger (§7.1), so §11 stands: no registered comparison.
   - The build's plan names each claim's independent acceptance and its plants.
4. **Q4, the reactions' cumulative one-way extents: (a), not now.** FR-50's priced door stays as it is.
5. **A fresh price at the plan step.** §13 gives 4 to 4.75 agent-days, and Q2 (b) adds 1.5 to 2. Both are priced again
   at main, in agent-days and CPU-hours, with the reasons for any gap.
6. **The points for the lead in §13** were not among D430's rulings: the names (`groups`, `LABEL_CONVERSIONS`,
   `ConversionStages`, `advance_conversions`, `group_amounts`), copies and positions in version 1, and `moiety`
   optional. They stay open, for the lead at the plan step.
7. **Today's IDs and files.** §13's open ID now has its row: the passive law is
   `cells.species_reaction.ideal_detailed_balance_mass_action@1`. The other four IDs are as §13 gives them. The owner,
   the reactions and the shares are in `src/cells/operators/species_labels.py`,
   `src/cells/operators/species_reactions.py` and `src/cells/numerics/label_shares.py`.
8. **The order.** The rename landed with the legacy cleanup (D390), and liquid routing's engine has landed (D433), so
   §13's order is met. The build follows liquid routing (D430) and starts on the lead's word after the plan.
9. **D385's reading of §2.** §2's row on the gene unit says what a row given twice would do there. It is not a fault
   today, since a species listed twice is refused at parse (D385). §8's item 6 refuses it for the rows FR-58 adds.
