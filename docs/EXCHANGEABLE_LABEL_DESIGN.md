# A label on an exchangeable group, through reversible conversions (FR-58): design note

**Status: a design, written 25 November 2026 at main 0767867f on branch `fr58-design`. Nothing is built.**
- **Answered on 25 and 28 November 2026** (D385, D430), and recorded on 29 November at main b96cab59, on the same
  branch (§15). Where §15 differs from §1 to §14, it holds.
- **Addendum, 29 November 2026** (D437, landing L2a), at main 96e9e318 on branch `fr58-l2a`: option (b)'s kernel K4,
  its frozen values and its plants, before any (b) code (§16). Where §16 differs from §1 to §15 for (b), it holds.
- **L1 as built, 29 November 2026** (D437), on branch `fr58-l1` from main 55cc9d76 (§17). Where §17 differs from §1 to
  §16 for L1, it holds.
- **L2 as built, 30 November 2026** (D437 and the lead's rulings of that day), on branch `fr58-l2` from main dac491a2
  (§18). Where §18 differs from §1 to §17 for option (b), it holds.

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
  the carrier. `group_amounts` reads no removed or collected record, so for a group row those records stay in molecules
  of the carrier, and a reader multiplies by the row's copies itself.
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
- **A known cost, for a later fix (not built in L1).** With groups, the stages path first runs today's update over
  every row, group rows included (`species_labels.py:1735`), then overwrites the group rows by K1 (`advance_groups`).
  - The discarded update costs time.
  - Its closure residual enters the group rows' diagnostic, which keeps the running maximum, at rounding.
  - L1's independent acceptance found it (30 November 2026).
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
| Every physical field, observation and diagnostic, with and without groups. A restart. A world without groups. Zero shares, base-only shares on the host or where nothing arrives, and a donor's shares where nothing arrives | Bitwise |
| Base-only shares where something arrives, compiled. `x / total` (`label_shares.py:302`, and the same form at :132, :193 and :221) may compile as x · (1/total), so a base share can read 1 − 2⁻⁵³. L1's independent acceptance saw it in its availability@1 world | Rounding, one ulp |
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

## 16. L2a: Q2 (b)'s kernel, frozen values and plants (29 November 2026, D437)

**Status: an addendum, docs only, written at main 96e9e318 on branch `fr58-l2a`, before any (b) code** (D437, the
plan's §2). Where §16 differs from §1 to §15 for option (b), it holds. **S** marks this section's own derivation. It is
written to be read on its own, without code, by (b)'s independent acceptance.

**The probe** is in `/mnt/workspaces/Cells/fr58-plan-20261129/l2a/`, kept as the note's probes A to F were:
- `reference_b.py`: the frozen values, in 60-digit decimals. Standard library only; it reads no engine code.
- `k4.py` and `probe_k4.py`: K4, K2 and the plants in NumPy, on an emulated engine step. They call the engine's own
  `label_shares` and `one_way_split` at 96e9e318, read only.
- Each `.out` is its script's printout, and `probe_k4.json` is the probe's record.
- It ran on CPU 15, shared, in a 4G scope. Nothing was compiled, and no world was parsed or stepped.

### 16.1 Where (b)'s update runs, and why K1 does not

- **A cycle mode runs inside @3's IMEX step.** Over a step, the step gives each mode's forward and backward cycles,
  F and B ≥ 0. They are the trapezoid of J₊ and J₋ at the step's two ends, closed to the booked net
  (`one_way_split`). The step also gives each row's amounts at its start and its end.
- **There are no stages to read.** K1 (§6.2) is the reactions' SSPRK(3,3) stages, so it does not apply here.
- **The sites and edges.** A group row at a node is a *site*. Over the step, every one-way move is an *edge*
  A_e ≥ 0 from a site to a site:
  - a crossing moves one row's copies between two nodes;
  - a conversion moves copies between two rows, at one node, or across a mode's two ends (complex III's QH2 at N and
    cytochrome c at P).
- **Sources and sinks inside the step** are routes to a held bath, which run both ways. The bath's inflow arrives at
  the base label, from outside the graph. What reaches the bath leaves the books, at the carrier's shares. The
  reactions' and turnover's sources and sinks are split parts, carried by K1 and today's update.
- **Today's site kernel is K2** (`advance_transfers` on sites, as `advance_pools` runs it). Its label totals drift at
  second order between unequal pools (§6.5, and §16.3 below).

### 16.2 The kernel, K4 (S)

**Per step, on the sites of the group rows that (b) reaches.** N are copies, and each site's amounts are the engine's
own.
1. **The survival exponent.** u_i ≥ 0 solves N1_i = N0_i e^−u + I_i φ(u), with φ(u) = (1 − e^−u)/u and φ(0) = 1.
   - I_i is the site's arrivals over the step: its in-edges, plus its copies from outside the graph.
   - Where 0 < N1_i < N0_i + I_i, the root is unique. Elsewhere u_i = 0, since nothing is lost.
   - This is `advance`'s own equation, `survival_exponent`. As built, K4 solves it in its losses' form, from the
     step's reported losses (§18.2 item 5).
2. **The routing.** B[j][i] = (1 − φ(u_j)) A(i→j)/O_i. O_i is the site's one-way losses, its sinks included.
3. **The start's departures.** a_il = X_il (1 − e^−u_i) + F_il (1 − φ(u_i)). X = N0 s is the start's copies by label,
   and F the copies that arrive from outside the graph, by label.
4. **The departures by label.** D = (I − B)⁻¹ a, by Gaussian elimination without pivoting. One factorization serves
   every label.
5. **The arrivals by label.** in_jl = Σ_{e: i→j} A_e D_il / O_i.
6. **The new shares.** x_jl = X_jl e^−u_j + (in_jl + F_jl) φ(u_j), and s' = x / Σ_l x where anything arrived.
   Elsewhere s' = s, bit for bit: `advance`'s guard.

**Each label's total is exact.**
- In exact arithmetic, Σ_j x_jl = Σ_j X_jl + F_l − (the sinks' share of D_l), since every departure is either routed
  to a site or taken by a sink.
- **In floating point,** the defect is the sum of the solve's residuals, Σ_j [(I − B) D − a]_j, plus each site's own
  roundings. It is not the solve's forward error, so the matrix's conditioning does not enter.
  - Elimination on a column-diagonally dominant M-matrix has residuals at rounding of |I − B| D.
- **The stated bound,** per step and label:
  |defect| ≤ (2S + 16) ε Σ_i (N0_i + I_i + O_i) + Σ_i |N1_i − (N0_i + I_i − O_i)|.
  - S is the number of sites in the solve, and ε = 2⁻⁵².
  - I_i is the site's arrivals, those from outside the graph included, and O_i its losses, its sinks included.
  - The second term is the engine's closure, which is at rounding where every mover of the rows reports.

**It is non-negative.**
- a ≥ 0, and B ≥ 0, with column sums at most max_j (1 − φ(u_j)) < 1. So I − B is a column-diagonally dominant
  M-matrix, and (I − B)⁻¹ = Σ Bᵏ ≥ 0.
- **The computed D is ≥ 0 too.** In elimination without pivoting, every operation adds terms of one sign: the
  multipliers are ≤ 0, the off-diagonals stay ≤ 0, and the right-hand sides stay ≥ 0. Partial pivoting would take
  the same pivots, since each diagonal dominates its column.
- Each x is then a sum of non-negative terms.
- **The condition.** The proof needs every pivot positive, which in float64 needs each column's margin, about 1/u,
  above the rounding of its routing sum. That holds while every u stays below about 10¹⁴. The probe tested u up to
  2.2 × 10¹², and nothing is claimed beyond the condition.

**The partition holds.** By the closure, Σ_l D_il = O_i. So the arrivals by label sum to the engine's own I_i, and
Σ_l x_il = N1_i, by step 1's equation.

**It is second order, not exact.**
- Locally, K4 matches the exact solution through h². That is derived by series for two pools (S). Its error is
  third order per step, so second order over a run.
- It is not exact even at constant rates, since a donor's share changes within the step. The build's plan
  (`/mnt/workspaces/Cells/fr58-plan-20261129/PLAN.md`, §3.2.3) said "exact for constant per-molecule rates", which is
  wrong. This section corrects it.
- Its error falls by 4.000 per halving at steady state (§16.3), which is the inner step's own order.

**What K4 does not change:**
- It runs only on the group rows that a cycle mode converts, and it takes their crossings in the same solve. Species
  rows keep today's update bit for bit, and so do group rows that only cross.
- It is static, so no existing world's label numbers move (D148's criterion 2).
- A held site keeps its shares, as today: what leaves it carries its base, and what enters it leaves the books.

### 16.3 The probe: K4 confirmed, with K2 beside it

**Part A: the five steady cases of §16.5.**
- The emulated engine holds their amounts steady. Values are at t = 1 s, with dt from 1/16 to 1/256 s.
- Float64 K4 matches its own 60-digit values, the scheme's closed form, to at most 2.9e-14 relative.

| Case | \|K4 − analytic\| at 1/64 | K4's ratios per halving | K4's total change | K2's total change at 1/64 |
| --- | --- | --- | --- | --- |
| (i) 1:3 exchange | 6.195e-6 | 4.002, 4.001, 4.000, 4.000 | at most 3.1e-14 | +2.64e-5 |
| (ii) Closed driven cycle | 8.586e-6 | 4.001, 4.000, 4.000, 4.000 | at most 2.1e-14 | +5.25e-5 |
| (iii) Cross-node map and crossing | 5.368e-6 | 4.002, 4.000, 4.000, 4.000 | at most 8.4e-15 | +1.00e-5 |
| (iv) Copies | 8.104e-6 | 4.004, 4.001, 4.000, 4.000 | at most 1.2e-14 | −3.87e-5 |
| (v) Held-bath route | 7.432e-6 | 4.002, 4.001, 4.000, 4.000 | −6.704e-2 to the bath, accounted at rounding | −6.701e-2 |

- Each step's total defect is at most 0.052 of the stated bound.
- Every value stays positive.
- K2's error against the analytic value is 1.0 to 3.3 times K4's.

**Part B: three time-varying cases on the emulated engine.**
- The amounts take Heun's second-order step. The one-way amounts are the trapezoid at the step's two ends, closed to
  the booked net by the engine's own `close_one_way`.
- The reference is DOP853 at rtol 1e-13. Its own spread against rtol 1e-12 is at most 4.5e-14.
- Values are at t = 1 s, with dt from 1/8 to 1/256 s.
- B2's constant inflow of base copies and first-order loss are the kernel's outside terms. Inside the step they come
  from held-bath routes, as in (v).

| Case | K4's observed order, halving by halving | \|K4 − ref\| at 1/64 | \|K2 − ref\| at 1/64 | K4's total − ref | K2's total − ref at 1/64 |
| --- | --- | --- | --- | --- | --- |
| B1: a net conversion with a crossing, unequal pools | 2.13, 2.07, 2.04, 2.02, 2.01 | 6.00e-5 | 9.28e-5 | at most 6.7e-15 | −9.59e-5 |
| B2: a driven cycle off its steady state, with outside arrivals and losses | 2.17, 2.08, 2.04, 2.02, 2.01 | 4.96e-5 | 8.81e-5 | −2.06e-6 (see below) | −1.13e-4 |
| B3: two copies off equilibrium | 2.58, 2.25, 2.12, 2.06, 2.03 | 1.45e-5 | 4.35e-5 | at most 4.7e-15 | −7.20e-5 |

B2's K4 total differs from the reference by the label its losses take, which is computed at second order. Its
accounted defect is at rounding: 0.039 of the bound.

**Parts C, E and F: random site graphs, one step each.** Each graph has three labels and 2 to 8 sites, and its
closure is exact by construction.

| | C: from traces, at and past the step's edge | E: stiff | F: extreme |
| --- | --- | --- | --- |
| Graphs tested (of drawn) | 2,423 (of 4,000) | 1,879 (of 2,000) | 379 (of 400) |
| What they hold | 1e-12 to 10 fmol, half with a trace beside large pools; each donor loses up to 50 times its amount over the step | Nearly balanced pairs, exchanging 10 to 1,000 times the smaller pool over the step | The same, at 1e5 to 1e12 times |
| Largest u | 1,779 | 2,956 | 2.2 × 10¹² |
| K4: any share or departure below 0 | none | none | none |
| K4: worst defect over the bound | 0.073 | 0.070 | 0.028 |
| K4: worst \|Σ shares − 1\| (the allowance is 2.8e-14) | 2.2e-16 | 2.2e-16 | 3.3e-16 |
| K4's matrix: worst cond₁; worst relative residual | 7.3; 3.2e-16 | 1,603; 2.9e-16 | 4.9 × 10¹¹; 2.8e-16 |
| K2: any share below 0 | none | none | none |
| K2: worst one-step drift of a label's total, over the graph's copies | 0.021 at u ≤ 1; 0.20 at 1 < u ≤ 10; 0.36 above | 0.80 | 0.46 at u ≤ 10⁸; 0.81 above |
| The explicit carry (plant P7): graphs with a negative amount | 291, down to −0.35 | 1,864, down to −2,339 | 374, down to −4.6 × 10¹¹ |

- The skipped graphs drew no pair, or a row that would not stay positive.
- The defect does not grow with the conditioning, which reaches 4.9 × 10¹¹. §16.2 derives this: the defect is the
  residuals' sum, not the forward error.

**The verdict on D437's three conditions: K4 is confirmed.**
1. **Exact totals.** Each label's total is exact to rounding within the stated bound. The worst defect is 0.073 of it,
   with no trend in u or the conditioning.
2. **Non-negative.** No share or departure fell below 0, in any case or graph, for u up to 2.2 × 10¹².
3. **Second order.** The observed order is 2.01 to 2.03 at the finest halvings, and 4.000 per halving at steady state.

**K2 beside it drifts:** 2.6e-5 on (i) at 1/64 s, and up to 0.81 of a graph's copies in one step at large u.

### 16.4 The declaration for (b)

- **The statement.** `"cycles": "complete"` on a group says that the group moves only in complete cycles. It is
  required wherever a cycle mode changes one of the group's carriers at one end. It is recorded in the summary and
  with the run. Undeclared, such a carrier keeps today's refusal by name, with "a separate kinetic basis" added.
- **The map per (population, mode):**
  - R_i is the copies a forward cycle consumes from carrier i, and P_j the copies it makes on carrier j. Each is the
    mode's count at that row's end times the carrier's copies.
  - ΣR = ΣP, or the mode is refused.
  - The table is unique by rule where one side has a single carrier, and declaring it is then refused ("resolved by
    rule; omit it"). Otherwise a `conversions` entry, `{population, mode, pairs: [[from, to, count], ...]}`, gives it.
  - Each carrier's site is its row at the end (N or P) that the mode names, so a map may cross the population's two
    nodes.
- **A carrier that a crossing moves** has its crossings in the same solve. A route to a held bath is its in-step
  source and sink, both ways (§16.1).
- **A held drive is admitted beside moved carriers.** Today's held-row refusal reaches a group only where its carrier
  is the held row. A mode driven by a held fuel row of another species carries the group, as case (ii)'s modes do.
- **Refused by name:**
  - no statement;
  - a net-flow form (no J₊ and J₋);
  - a carrier on a held row (held fuel: there is no row fuel now);
  - a turning population's row (FR-61/62);
  - a closure's row;
  - unequal crossing counts of a species' own row (today's);
  - version 1's layout, which runs held fuel only.

### 16.5 The frozen values (`reference_b.py`, 60 digits; 20 shown)

- **The setting.** Copies are in fmol, at constant amounts (a steady state), with the label all on the first site at
  t = 0. Values are at t = 1 s.
- *Analytic* is expm(G t) X(0). For every one-way process from site i to site j at rate r, G[j][i] = r/N_i. Each
  G[i][i] is minus the site's one-way losses, its sinks included, over N_i.
- **K4's closed form at steady state.** Every site has N1 = N0 = N, and its arrivals equal its losses. So step 1's
  equation gives u = I/N exactly. One step is then the constant matrix
  M = diag(e^−u) + diag(φ(u)) R (I − B)⁻¹ diag(1 − e^−u), with R[j][i] = A(i→j)/O_i, and *K4* is M^S X(0) after S
  steps of dt. A held bath's inflow is all base, so the tracer's map has no affine part.
- **Every case also runs at dt 1/16, 1/32 and 1/256 s** in `reference_b.out`. K4's error falls by 4.000 per halving
  in each.

**(i) Equilibrium exchange, pools 1:3.** PX 1 and QX 3 fmol, 1.5 fmol/s each way. The closed form is QX =
(3/4)(1 − e⁻²).

| | PX | QX | \|K4 − analytic\| |
| --- | --- | --- | --- |
| Analytic | 0.35150146242745951892 | 0.64849853757254048108 | |
| K4, dt = 1/64 s | 0.35149526694841646365 | 0.64850473305158353635 | 6.195e-6 |
| K4, dt = 1/128 s | 0.35149991361796673516 | 0.64850008638203326484 | 1.549e-6 |

**(ii) A closed driven cycle.**
- Pools: A 1, B 2 and C 4 fmol.
- A→B, B→C and C→A each run at J₊ 1.25 and J₋ 0.25, a net of 1 fmol/s round, with every amount steady.
- The drive is a held fuel row of another species on the modes (§16.4), which the label graph does not see.

| | A | B | C |
| --- | --- | --- | --- |
| Analytic | 0.27532478855874926014 | 0.44433935771091626330 | 0.28033585373033447656 |
| K4, 1/64 | 0.27532167010292977747 | 0.44434794360267119910 | 0.28033038629439902343 |
| K4, 1/128 | 0.27532400894818395980 | 0.44434150414581345605 | 0.28033448690600258416 |

|K4 − analytic| is 8.586e-6 at 1/64 and 2.146e-6 at 1/128. The total stays 1 exactly.

**(iii) A cross-node map and a crossing.**
- Pools: R@N 1, S@P 2 and S@N 1 fmol.
- The conversion R@N ⇌ S@P runs at 1 fmol/s each way (complex III's carriers sit at the two ends). The crossing
  S@P ⇌ S@N runs at 0.5 fmol/s each way.

| | R@N | S@P | S@N |
| --- | --- | --- | --- |
| Analytic | 0.47354728503433814869 | 0.46404087694468101169 | 0.06241183802098083962 |
| K4, 1/64 | 0.47354361202339398910 | 0.46404624514225395896 | 0.06241014283435205194 |
| K4, 1/128 | 0.47354636681155216419 | 0.46404221895349806425 | 0.06241141423494977156 |

|K4 − analytic| is 5.368e-6 and 1.342e-6.

**(iv) Copies.** PP ⇌ 2 P.
- PP is 1 fmol at 2 copies a molecule (2 fmol of copies). P is 1 fmol at 1 copy.
- 1 fmol/s of cycles each way moves 2 fmol/s of copies each way.
- All of PP's copies are labelled: 2 fmol.

| | PP | P |
| --- | --- | --- |
| Analytic | 1.36652471224524262865 | 0.63347528775475737135 |
| K4, 1/64 | 1.36651660825470968743 | 0.63348339174529031257 |
| K4, 1/128 | 1.36652268636508860133 | 0.63347731363491139867 |

|K4 − analytic| is 8.104e-6 and 2.026e-6.

**(v) A held-bath route as the in-step source and sink.**
- P 1 and Q 3 fmol exchange through complete cycles at 1.5 fmol/s each way, as in (i).
- Q crosses to a held bath by a route at 0.5 fmol/s each way. The bath's copies arrive at the base, and Q's copies
  that reach the bath leave at Q's shares.

| | P | Q | Total |
| --- | --- | --- | --- |
| Analytic | 0.34341644215605273320 | 0.58954026948052846241 | 0.93295671163658119561 |
| K4, 1/64 | 0.34341101997413108840 | 0.58954770171874920668 | |
| K4, 1/128 | 0.34341508667243058292 | 0.58954212747378381939 | |

|K4 − analytic| is 7.432e-6 and 1.858e-6.

**What the builder's compiled world must hold.**
- A planted flux-force law with one-end chemistry on unheld neutral rows, for (i) to (iv). (ii)'s modes take their
  drive from a held fuel row that carries no group.
- A route from Q to a held bath, for (v).
- Each is set so that its amounts and one-way rates are those of (i) to (v) at the steady state.
- The inner step's dt is 1/64 s, with 1/128 s for the order window.

### 16.6 The plants, each with the check that catches it

**Fifteen plants.** P1 to P10 ran in the probe at dt = 1/64 s over 64 steps, against K4's frozen values (Part D). The
honest K4 departs from them by at most 1.1e-14 relative. P11 to P15 are engine-level rows.

| Plant | Case | The check that catches it | In the probe |
| --- | --- | --- | --- |
| P1. A net-rate reader | (i) | (i)'s values against K4's frozen ones (rel 1e-12, abs 1e-15 fmol) | QX 0: relative departure 1.0 |
| P2. J₊ and J₋ both halved: **the absolute one-way-rate plant** | (i) | The same. The net, the closure and the total all pass | QX 0.47409 for 0.64850: 0.27 |
| P3. J₋ dropped | (i) | The same | The label stays on PX: 1.0 |
| P4. J₊ and J₋ swapped (for a one-pair mode, the map transposed) | (ii) | (ii)'s values. **It is blind at (i),** where J₊ = J₋, which is why (ii) is judged | 0.61 |
| P5. Arrivals at the receiver's shares, not the donor's departures | (ii) | (ii)'s values | 1.6 |
| P6. K2 in place of K4 | (i) | (i)'s total against the stated bound, and its values | Total +2.6e-5 at 1/64; values 2.1e-5 |
| P7. The explicit donor-start carry | Random graphs (C, E and F) | The domain row: no share or departure below 0 | Negative in 291, 1,864 and 374 graphs |
| P8. Copies read as 1 | (iv) | (iv)'s values | 0.58 |
| P9. The cross-node destination read at the donor's node | (iii) | (iii)'s values | 0.74 |
| P10. The held bath's inflow given the tracer's label | (v) | (v)'s values and total | 0.67; the total gains 0.40 |
| P11. A carrier on a held row admitted | A refusal row | The fixture parses where it must be refused | Engine level |
| P12. The statement missing, and admitted | A refusal row | The same | Engine level |
| P13. A net-flow form, a turning population, a closure's row or unequal crossing counts admitted | A refusal row each | The same | Engine level |
| P14. Group rows reset at a resume | The restart row | Shares not those saved | Engine level |
| P15. One ulp written into a carrier's amount | The twin | `same_physics` fails | Engine level |

The builder writes each plant as a row (§4 of the plan). The acceptance may add one where a check has none, and a
check that no plant can fail is a rejection (D432).

### 16.7 Readouts and their classes, for (b)

| Readout | Class |
| --- | --- |
| Every physical field, observation and diagnostic, with and without (b)'s groups. Species rows' shares. A site where nothing arrives. Zero and base-only shares | Bitwise |
| Each label's total, step by step, against §16.2's bound (summed over the steps), and the partition | Rounding: the stated bound. The build re-derives its constant from its own operation count, and no bound is set below the engine's share domain (D436, `SHARE_ULPS` = 128) |
| K4's values at steady state against §16.5's frozen K4 rows | Rounding: rel 1e-12 with abs 1e-15 fmol, at 64 or 128 steps. The probe's float64 K4 held 2.9e-14 relative at 256 steps |
| The analytic curve at steady state | Its order window, 3.6 to 4.4 per halving from 1/64 to 1/128 s (the probe: 4.000), and its size as §16.5 gives it. Both follow from the row above |
| The domain | A proved bound (D437, Q10), under §16.2's condition on u: no share or departure below 0, each in [0, 1], and each row's shares summing to 1 within `SHARE_ULPS` |
| The time-varying cases (B1 to B3) | Development evidence only: the observed order against the acceptance's own integration. Not frozen, since no closed form exists |

### 16.8 What is not claimed for (b)

- **A lower bound.** The label follows complete cycles only. Wherever partial steps of a cycle exchange the group, the
  label is a lower bound, and any comparison with a measured incorporation is one-sided (D385).
- **The map's chemistry.** The engine checks counts, never chemistry. Which atoms move is the definition's statement,
  and so is complete cycling.
- **No phosphoryl carrier is reachable now.** Without row fuel, no world in the checkout holds an unheld fuel row: the
  one world with the one-end laws holds ATP, ADP and Pi in its closure.
- **What it reaches, as built** (§18, from L2's bind check, `fr58-l2-build-20261130/probe/host_p_labels.out`): three
  groups close there, the NAD, Q and cytochrome c bodies. O2 and AMP do not, though D437 recorded them:
  - O2 has no partner carrier;
  - AMP's partners, ADP and ATP, are held by the closure;
  - a reducing equivalent is not a closed group either: the held supply makes NADH's from its own pair, and complex IV
    sends cytochrome c's to water.
- **Nothing beyond §16.2's condition on u,** and no isotope effect, with expected amounts only, as §12 states for K1.

## 17. As built: L1 (29 November 2026, D437)

**Built on branch `fr58-l1`,** from main 55cc9d76, by the plan's §3.1 (`/mnt/workspaces/Cells/fr58-plan-20261129/PLAN.md`)
and D437's rulings. Integration grants no acceptance (D143). L1's independent acceptance comes before it lands (D437).
Where §17 differs from §1 to §16 for L1, it holds.

### 17.1 What is built

- **The declaration** (`operators/species_labels.py`). An optional `groups` list, each `{id, moiety, labels, carriers[,
  conversions]}`, as §5 gives it. Each carrier is `{species, copies, initial[, id]}`, and a declared map is
  `{reaction, pairs: [[from, to, count], ...]}`. A group row's own arrival schedule is a `label_arrivals` entry
  `{group, carrier, schedule}`.
- **The rows.** Each carrier is one more row of the labelled axis, after the species' own rows, named
  `<group>/<carrier id>`. An identifier cannot hold `/`, so a group row's ID is never a species ID.
- **The map** (`group_conversions`, at the definition): §5's rule and §8's refusals, each by name. It is bound as six
  layout fields, zero-size without groups (`GROUP_LAYOUT_FIELDS`).
- **K1.**
  - The contract gains the typed `ConversionStages`, the flag `LABEL_CONVERSIONS` and two host hooks,
    `label_conversions` and `label_moieties`.
  - The reactions' labelled half-step returns its stages where the composite passes `stages=True`, which it does only
    where the owner declares groups.
  - The owner's group rows take them through `label_shares.advance_conversions`. Every other reporter moves a group
    row as any labelled row.
- **The one accessor.** Every check of what is labelled reads `labelled_rows` or `species_names`, so a carrier counts
  as labelled.
- **Beside groups:**
  - only `GROUP_PARTNERS`, nine laws, are admitted, and every other operator law is refused by name in one message
    (`partner_errors`);
  - X2, the projective mode, fine windows, batch execution and vector windows are refused by name. X2 and batches meet
    groups' own refusal; the projective mode and fine windows meet their own admission rules first (§17.2 item 3).
- **The readout:** `cells/assays/group_amounts.py`.

### 17.2 Departures from the note and the plan

1. **`species` may be omitted** where `groups` is declared: the groups alone are labelled. An empty `species` list is
   still refused (D371).
2. **A second host hook, `label_moieties`,** beside `label_conversions`. §5's moiety rule needs the network's moiety
   counts.
3. **Fine windows and the projective mode never reach groups' refusal from a definition.** Their own admission rules
   refuse first:
   - fine windows admit only `ADMITTED_OPERATORS` (`fine_window_spec.py:54`), which leaves out the label owner;
   - the projective mode admits only `SUPPORTED_MODELS` (`projective_spec.py`, its parse at :154), none of them a
     composite.

   Groups' own branch for them (`species_labels.py:2283`) is unreachable from a definition. It is kept, failing
   closed, and tested through the owner's own call. From a definition:
   - X2 parses and meets groups' own refusal at binding (`initial_values`), by name, before any step;
   - a batch is refused at `parse_batch`, by the owner's batch signature.
4. **The compiled rows have their own tier-2 file,** `tests/unit/test_exchangeable_labels_runs.py`. D437's ruling 5
   applied: the widened neutral-arrival file re-measured at 115.75 s on CPU 7, past 80 s. That file and the D148
   round's stage-1 world keep main's form.
5. **The partner rows in the host file parse and bind each partner's world,** and one row runs the seams of
   turnover, exchange and replacement@1. The composite steps of all nine partners belong to the D327 probe
   (`validation/labels/d327_groups.py`): four steps a world, each valid, with the host's checks, the closure diagnostic
   within 1e-12 and the shares a partition. Four host steps cost about 30 s a world. The probe also steps a carrier on
   an uncharged face, which `in_step_errors` follows.
6. **A compiled resume with groups is not added.** The restart carries `label_share`, whose group rows are more rows of
   the same field. The host file resumes from a written and loaded snapshot and equals the uninterrupted run bit for
   bit, with a planted reset. The compiled resume of labels is `tests/unit/test_neutral_labels_resume.py`'s.
7. **The plants** are §10's, with three forms fixed in the build:
   - copies read as 1 is planted in the layout, since its declaration is refused as unbalanced;
   - the receiver's share is planted from the kernel's own source, with its one line changed;
   - N7's domain plant runs the stages at ten times the stage condition, past which R(z) is negative.

### 17.3 Tests (D224), and the round

- **`tests/unit/test_exchangeable_labels.py`** (new, tier 2, host only), 26.31 s measured quiet and cold on one core at
  63906cf8, then 45 rows. It holds:
  - N1 to N10 with their plants, and the refusals;
  - the allow-list with its nine partner rows, the attached options, and the completeness row and its plant;
  - the readout and the IDs.
- **Added since, at the lead's D224 ask** (30 November), each row stating its seconds and the claim only it checks:
  - the resume (about 5 s);
  - a group's arrival schedule (about 1 s);
  - one species at two positions (about 3 s);
  - the round trip (0.2 s);
  - the seams of turnover, exchange and replacement@1, each with the closure within 1e-12, the partition and its
    plant (about 1 s for the three), restored at the lead's word so that a later change at a seam is caught by a
    tier test, not only by the probe at landing.
- **`tests/unit/test_exchangeable_labels_runs.py`** (new, tier 2): 52.81 s measured quiet and cold at 63906cf8, in two
  compiles of about 0.64 and 0.36 of it:
  - the labelled run, the only compiled run of K1;
  - its twin, the only compiled check that groups leave the physics bit for bit.
- **Re-measured:** `tests/unit/test_neutral_arrival_labels.py` 64.98 s, and `tests/unit/test_cell_owned_compartments.py`
  13.6 s, which holds three new cases for the contract's names.
- **Tier 2 rises by about 79 s** (26.31 + 52.81), against the plan's 20 to 31 s. The widened compiled world cost far
  more than §11 priced.
- **D148's round** ran from clean snapshots of head 08b6c3bc and base 55cc9d76, under lane A's lock
  (`/mnt/workspaces/Cells/fr58-l1-build-20261129/round/SUMMARY.md`), and passed:
  - the label worlds, 17 of 17;
  - the derivative programs, 261 identical;
  - the tier-3 readers, 6 of 6 unchanged;
  - FR's bitwise set.
- **After the round:**
  - The readers search on the final diff found one more tier-3 reader, `tests/unit/test_shared_inventory_volume.py`.
  - The 17 label definitions keep their fingerprints.
  - The D327 probe was re-run with its face world (`fr58-l1-build-20261129/after/`).

## 18. As built: L2 (30 November 2026, D437 and the lead's rulings)

**Built on branch `fr58-l2`,** from main dac491a2 (L1 landed, FR-59's landing 1 before it, D437 ruling 9), by the plan
`/mnt/workspaces/Cells/fr58-l2-build-20261130/PLAN.md` and the lead's rulings on it. Integration grants no acceptance
(D143). L2's independent acceptance comes before it lands (ruling 8). Where §18 differs from §1 to §17 for option
(b), it holds.

### 18.1 What is built

- **The statement** (`operators/species_labels.py`). A group may state `"cycles": "complete"` (§16.4). It may then
  declare a mode's map, `{population, mode, pairs}`, beside K1's `{reaction, pairs}`. Both are written by `to_dict`
  only where declared, so every other definition keeps its fingerprint.
- **The kinds' contract** (`registry/kind_registry.py`). Two hooks are declared together, only beside `label_transfers`:
  - `label_conversions(declaration)`, host side: each population's modes that change a row at one end, with each
    change's end, node and count per forward cycle, and the mode's place (m, j);
  - `label_cycles(start, end, p, dt, *, weight, xp)`, traced only where asked: `CycleConversions(forward, backward)`
    [mode, population], the step's cycles by `label_transfers`' own ends, weight and closing rule (`_closed_cycles`).
  - `label_refusal_errors` passes `carriers`, the names that are only a complete-cycle group's carriers, so a kind may
    admit a change at one end for them. The transporter does, on the population axis.
- **The map** (`group_cycle_conversions`, at the definition) follows §16.4's rule. Its refusals by name are:
  - an unbalanced mode, two legal maps undeclared, a declared map resolved by rule, a carrier on both sides;
  - **a cross-node map** (the lead's ruling 3 (c): no registered definition reaches one, so version 1 refuses it);
  - a conversion at a held node, a declared map naming an unlisted mode, a carrier nothing converts;
  - two converting kinds.
- **The limit.** K4's sites are capped at 64 (`K4_MAX_SITES`, the lead's ruling 2). Eleven layout fields carry the map
  and K4's rows and sites, zero-size without (b) (`CYCLE_LAYOUT_FIELDS`).
- **The report and K4.**
  - @3's labelled tail returns each kind's cycles beside the transfers where the owner asks (`cycles=True`, static),
    in both branches. The composite's `_cycled_inner` passes them to `advance_inner`.
  - There, every other row keeps today's update on its own rows, bit for bit, with nothing computed and discarded.
    The group rows that a cycle converts take K4 (`label_shares.advance_sites_k4`), with their crossings, sources and
    sinks in the same solve.
- **What it reaches:** §16.8's three bodies.

### 18.2 Departures from §16 and the plan

1. **The kernel's evidence is split** (the lead's ruling 3; no planted law, in `validation/` or in `src/`):
   - §16.5's five cases are checked at array level, through `advance_sites_k4` with nothing registered, against their
     frozen values;
   - the engine path uses registered laws only: `host_p_world`'s three bodies (`validation/labels/cycle_fixtures.py`);
   - what no registered definition reaches, such as case (iii)'s cross-node map, is refused by name.
2. **The compiled check runs in `host_p_world`,** because the one-end laws need its closure:
   - c3 reads Pi's total, which only a closure gives;
   - without the closure the stored rows are not a valid state, and even c1 and c4 alone fail @3's first step.

   So its compile, about 50 s, sets the cost. The twin is a tier-3 file of its own (ruling (C')).
3. **Capacities are test inputs** (ruling (C')): c1, c3, c4 and dh run at 3e-12 fmol/s.
   - 6.2e-11 fmol/s is the parse-time limit, where the initial domain check refuses the world; the first step already
     fails @3's domain at 3e-11.
   - 3e-12 holds every one of 64 steps and moves the bodies' labels 1.6e-6 to 1.4e-4 of their pools.
   - The arbitrary state is far from equilibrium, so the compiled check mostly tests forward carries. Equal exchange,
     J₊ = J₋, is case (i)'s, at array level.
4. **`label_transfers` reports crossings alone where cycles are asked.**
   - Before, it read every row a mode changes at N as crossing to P, which was right only while one-end rows were
     refused.
   - It now takes a static `conversions=True`, which the tail passes only with cycles, so every other call and program
     is today's.
5. **K4's survival exponent comes from the step's reported losses** (L2's independent acceptance, F1 and F9), not from
   its stored end amounts. u_i solves O_i = N0_i (1 − e^−u) + I_i (1 − φ(u)), which is step 1's equation by the closure.
   - **Why.** Solving it from N1 lost about ε/u of a slow carry. A tracer of a slow exchange came out −45 % in the
     acceptance's engine run. The slow row of K4's frozen-value test, at u = 1.6e-14 a step, came out −1.2 % at 64
     steps and −1.9 % at 128.
   - **No cancellation.** 1 − e^−u is −expm1(−u), and 1 − φ(u) is a series to u¹⁰ below 0.1. Against 60 digits the
     latter is within 1.5e-15 on the host and 6.1e-15 jitted. The slow row now holds at rel 1e-12, element by element.
     The acceptance's own probe of the moved label is within 5.8e-16 for u from 0.1 to 1e-16, and §16.5's cases hold
     to 7.9e-16.
   - **The partition, the other way round.** Σ_l D_il = O_i now follows from step 1's equation itself, and
     Σ_l x_il = N0_i + I_i − O_i, which the closure makes N1_i.
   - **A site that every copy leaves** (O_i ≥ N0_i + I_i) takes u = 10³⁰⁰, so all its copies pass on. Before, u was 0
     there, and an emptied donor's labels vanished.
     - Such a site adds no margin to the columns that send to it, so the domain condition above is on the other
       sites' u.
     - Only a closed set of such sites with no sink would make the solve singular. Its copies would all be zero, and
       no valid step reports it.
6. **No host row of the transporter's report in `test_neutral_labels_kinds.py`.** A host step of `host_p_world` takes
   about 28 s. The report is checked end to end by the compiled file, against FR-50's own one-way records, and by the
   seam rows.

### 18.3 Tests (D224), and the round

- **`tests/unit/test_exchangeable_labels.py`** (tier 2, 46.22 s quiet for 85 rows, against 33.77 s), the rows added:
  - §16.5's five cases, a slow carry (L2's acceptance, F1) and the kernel-seam plants P1 to P10;
  - the domain on random graphs, and a donor that every copy leaves (F9);
  - the owner's `advance_inner` with hand-built `CycleConversions`, and its two layout plants;
  - fourteen refusals by name, among them two converting kinds across groups (F5) and H's unequal counts on a species
    row (F2), and the cap.
- **`tests/unit/test_exchangeable_labels_cycles.py`** (new, tier 2, 54.68 s quiet): the compiled bodies, with every step
  valid, the closure, the partition, each body's tracer against FR-50's records, each total, and the readout.
- **`tests/unit/test_exchangeable_labels_cycles_twin.py`** (new, tier 3, 105.44 s quiet in two compiles): every physical
  field bit for bit with the label owner removed (claim 1).
- **D148's round and the gate:** recorded with the landing.

