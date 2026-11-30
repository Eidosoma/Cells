# Liquid routing (FR-54, FR-57): the builder's registered tooling

The registered comparison is `liquid-routing-v1`, in [docs/LIQUID_ROUTING_PROTOCOL.md](../../docs/LIQUID_ROUTING_PROTOCOL.md).
Its spec folder is [spec/](spec/). The engine table's contract is [spec/TABLE.md](spec/TABLE.md), with the amendments
that govern it. Section numbers below are TABLE's unless another file is named.

**Who writes what.** These files are the Builder's tooling (the protocol's §3; D427's split): the worlds, the
driver, the exporter, the format sample, the takeover map and the pairs file. The operator,
`cells.operator.liquid_routing@1`, and its lift branch are the other builder's. The judge, `judge/`, reads none of
this code, and this code reads none of the judge's or of `references/out/`. The exporter was written from TABLE and
the spec folder alone.

**Status (28 November 2026).** What has run is every part that needs no router: the two-well worlds of arms 1 and
2 (no exchange), restarts, the arm 7 wash sides, tables, digests and the no-router smokes. The router's parts are
written against builder A's forms, `/mnt/workspaces/Cells/liquid-routing-build-20261128/A-FORMS-2026-11-28.md`, and
wait for `lr-engine`'s c2 and c3 to run: its declaration and echo, series, events and refusal names, the takeover's
router side, and P8's patches. Still to write, once the router runs: the map's router-side array lists, the
format sample's run list, and the smokes of arms 3 to 6.

## Files

| File | What it does |
| --- | --- |
| `worlds.py` | Builds a run's engine definition from its world block (the spec's `inputs.json` schema), step, heat and variant: the held host, the faces and their heat booking, and the operators the block declares. `echo` reads the block's form back from a definition (§3 `inputs`) |
| `driver.py` | One run in its own process, written as one JSON record holding the run's entry. Runs step in windows of one step; arm 7's sides run through the runner. Also restarts (two processes), plants, parse-only passes and the first-run rule |
| `exporter.py` | Writes `table_arm<k>.json`, `records/` and `SHA256SUMS` from the records alone. It forms nothing |
| `takeover.py` | Arm 7: the pairs' wash sides from their fixtures, and the router side of each. Also L1's canonical form and pointers, and the digest of a saved array. `python -B -m validation.liquid_routing.takeover pairs OUT` writes `takeover_pairs.json`; `check FILE` regenerates and compares |
| `takeover_pairs.json` | `{"<pair>": <definition>}` (V5): the six registered pairs (amendment 7, item 12) and the rehearsal's (`inv-two-node wash`), from the fixtures by `takeover.py` |
| `takeover_map.json`, `takeover_map_rehearsal.json` | L1's map, version 2, for the six pairs and for the rehearsal's (`python -B -m validation.liquid_routing.takeover map takeover_pairs.json OUT [--rehearsal]`). The meanings are the eight that V5 requires, `label_removals` in a labelled pair, and the builder's added meanings: the ion ledger's error and the observer's copy of each record (amendment 7, item 14; G24). Only the magnitude stands `true` in `wash_only`. The router's one-sided arrays follow its declarations, each with its reason. `takeover.verify` checks a map against a pair's two runs |
| `jobs.py` | Job files for the registered runs (judged, for the lead's launch), for the rehearsal (from `inputs_invented.json`) and for the retry (from `retry_owed.json`). A launcher runs them, one process each, cold, pinned one CPU per lane, then exports their tables |
| `smoke.py` | Invented worlds at every registered step and heat (the protocol's §5, step 6; amendment 7, item 15), and a summary of the outcomes with no value. Arm 6's run from the lift branch (`jobs.py run --src LIFT/src`) |
| `sample.py` | The format sample (TABLE §4): its runs, their tables scrambled, an L1 sample and its README to the leaf, at `format_sample/` (amendment 7, item 9) |
| `plants/` | P8's host patches on builder A's seams (A6): `p8_event` zeroes `liquid_routing.event_heat`, `p8_flow` zeroes `liquid_routing.flow_heat`. A reviewer who is not the builder checks them before the rehearsal |

Usage (PYTHONPATH=src:., JAX_ENABLE_X64=1, JAX_PLATFORMS=cpu, venv-cpu's Python):

```
python -B -m validation.liquid_routing.jobs registered validation/liquid_routing/spec/inputs.json OUT --phase 1   # arms 1-5, 7
python -B -m validation.liquid_routing.jobs registered validation/liquid_routing/spec/inputs.json OUT --phase 2   # arm 6
python -B -m validation.liquid_routing.jobs registered validation/liquid_routing/spec/inputs.json OUT --phase 1 --retry-owed table-retry/retry_owed.json
python -B -m validation.liquid_routing.jobs rehearsal INPUTS_INVENTED OUT
python -B -m validation.liquid_routing.jobs run OUT --cpus C1,C2 [--skip-arms 6]           # arm 6: --arms 6 --src LIFT/src
python -B -m validation.liquid_routing.jobs export OUT TABLE_FOLDER [--rehearsal]          # --rehearsal: one table_arm0.json
python -B -m validation.liquid_routing.jobs parse validation/liquid_routing/spec/inputs.json OUT --cpus C1,C2 [--arms 6 --src LIFT/src]
python -B -m validation.liquid_routing.takeover static takeover_map.json GATE_OUT/parsed   # the map against each pair's parse records
python -B -m validation.liquid_routing.takeover regenerate takeover_pairs.json takeover_map.json [--rehearsal]
python -B -m validation.liquid_routing.driver run JOB RECORD      # one run
python -B -m validation.liquid_routing.driver parse JOB OUT       # a parse-only pass, no step
```

**The parse gate** (the lead's ruling, 28 November 2026) parses every registered run, every retry run the rule can
register, and both sides of every pair, with no step:
- each must parse with its echo exact (amendment 7, item 5), or be refused exactly as its `expects` says;
- the named exceptions are reported as excepted;
- it prints names only, never a value.

Arm 6 parses on the lift branch (`--arms 6 --src`). After each merge of `lr-engine`, run the gate, `takeover check` and
`takeover regenerate`.

**The first-run rule.** The driver refuses to step a registered world unless its job is judged. A world is
registered when its block equals one of `inputs.json`'s, or its definition one of the registered pairs' sides. The
test is by value, whatever the run is named. Parse-only passes are allowed and print pass or refuse only.

## The table's readings, where TABLE is silent

These were the builder's readings (28 November 2026). They are now governed by amendment 7
(`spec/AMENDMENT-7-2026-11-28.md`, tag `liquid-routing-amendment-7-2026-11-28`) and the lead's reading note
(`spec/READINGS-2026-11-28.md`). The code follows both:
- the echo is key for key, and a run refused at parse echoes its registered block (item 5);
- arm 7's entries follow item 13;
- the sample's root and paths follow item 9;
- the ledger errors are mapped (item 14);
- the smokes' worlds are invented (item 15);
- refusals are named at run time (item 16).

Where a line below and those texts differ, the texts govern.

- **Records (G1, G2).**
  - Each run's record is one JSON file, the driver's, copied to `records/<run>.json` beside its table. `record`
    is that path relative to the table's folder.
  - `SHA256SUMS` lists the table files only.
  - An arm 7 record holds every saved array exactly: dtype, shape and C-order bytes in base64.
- **Retry tables (G3).** A retry table is written only for an arm that owes runs.
- **`operators` (G4).** The sorted laws of the composite's declared operators. The composite's and the inner
  model's IDs are not among them, so a world with no operator has `[]`.
- **The compositions (the lead's working proposal, until the strings note).**
  - No operator in arm 1, the two expected stops and `N-none`.
  - The router where a block declares a link, an inlet, a collector or an event.
  - `cells.operator.neutral_arrival_labels@1` where it declares labels, and `cells.operator.site_occupancy@1`
    where it declares sites.
  - A "no router" run leaves the router out.
- **`heat` (G5).** `"default"` where a face takes the default booking; `"exact"` otherwise, so also in every world
  with no face.
- **`heat_id` (G6, R6(3)).** The definition's `heat_bookings.faces`, `"cells.heat.exact_free_energy_heat@1"`, or
  `""` where none is declared.
- **Rows (G7).** t = 0 and each registered output the step divides (SPEC §2); every step in arm 7. A resumed run
  starts at its checkpoint's time.
- **Series (G8).**
  - **Amounts:** `n_<x>_<i>` for every species, at every node of `volumes_pL` and at K.
  - **The face:** `H_face` is `face_dissipated_energy_pJ`, and `transfer_<x>` is `face_transferred` from sender to
    receiver.
  - **Labels (G8):** at a node, `label_<x>_<label>_<node>` is the node's amount times its share
    (`label_outside_share`). At a collector, `label_<x>_<label>_<K>` is `label_collected_fmol`: what reached the
    collector, by label, by origin (LAWS §7: "what reached it, by label"). It is never a share of the collector's
    amount.
  - **The router's series:** from its fields.
  - **No `H_tot`:** the judge forms it.
- **`events` (G9, G10).**
  - `[]` in arm 7 and in worlds with no event.
  - An exchange's `before` is the event row's own double (R9). Its `sample`, `supplied` and `heat` come from the
    router's latest-event records on the next row.
- **`inputs` (G11; amendment 7, item 5).** Read back from the parsed definition, key for key:
  - only the block's own nodes and neutral species, the held host left out;
  - PA as D·A/L·10¹⁵ pL/s (one ulp from the declared value is the engine's own conversion);
  - a run refused at parse echoes its world's block as registered, with its `step_s` and `end_s` a number, and never the
    engine's raw definition; its `definition` is the declaration submitted (V2);
  - arm 7's is `{}` (amendment 4 item 1).
- **`definition` (G12).** `spec.to_dict()`, or in arm 7 the declaration as given (V5), or, on a refusal at parse,
  the definition submitted (V2).
- **`checks` (G13).** Recorded only: the composite's check list, the run's maximum diagnostics, and the failing
  check with its message.
- **`digests` (G14).**
  - **What is digested:** every array `cells.records.io.write_run` saves (the history's fields, the layout, the
    observations, `observation_times`, `accepted_times`), read back from its own `trajectory.npz`.
  - **Also:** `ledger:<name>`, each of the composite's own `balances` on every saved row; `diagnostic:<key>`, each
    of the run's diagnostics; and `mapped:<meaning>` for each meaning of the map.
  - **The digest:** see `takeover.py`.
- **`host_patch` (G15).** `{"id": "P8", "change": ...}` on a plant's run.
- **`largest_ion_change_fmol` (G16).** The largest |n − n(0)| over every accepted row, ion, cell and outside node.
- **`source` (G18).** From the snapshot's `SNAPSHOT.json`, or from a checkout's git state, where `checkout_dirty`
  counts untracked files under `src/` and `validation/`. Arm 6's rehearsal and sample runs carry the lift branch's
  commit as `engine_revision`. No `lift_revision` key: TABLE has none, and L3 puts it in the strings note.
- **Arm 7's `variant` (G19).** null on both sides.
- **Non-finite values (G20).** Written as the engine gives them (D5, C16), never as null.

## The refusal kinds (§3: this README lists the mapping, and the checker confirms it)

The driver sets `refusal.kind` from what the engine raised:

| Kind | What the driver saw |
| --- | --- |
| `check` | A `NumericalError` whose message begins with the composite's failure message for one of its ledgers, the inner model's or an operator's own (`device_failure_message`), or for its dissipation check (the lead's ruling on G17, 28 November 2026). The head is matched with a delimiter, so that `electrode_work` is never read as `electrode`. `time_s` is the failing row's time on the grid |
| `domain` | At parse or binding, a refusal the router or the site operator names among its `DOMAIN_REFUSALS` (`liquid_routing.refusal_name`; the router's are "a throughput above 1", "a flow at a faced node", "a default-heat exchange outside its domain" and "a propagator outside its rounding bound"). At run time, a step that the engine's host-side refusal conditions name on the refused step's start state (amendment 7, item 16, below), or else the composite's inventory domain check |
| `definition` | Any other `cells.definitions.specs.ConfigError`, at parse or at binding |
| `harness` | Anything the engine did not raise: the driver's own errors, memory, a crash, the driver's time limit (`time_limit_step`, the sample's harness case). Also an engine `NumericalError` that no check, no operator name and no `refusal_condition` names, recorded with `named` false, so that it can never meet an expected `domain` refusal (the lead, 28 November 2026, on G26, until amendment 7) |

`time_s` is a number for `check` only (§3). A refusal at parse has no rows.

**Naming at run time (amendment 7, item 16).** A run-time refusal surfaces as the runner's `NumericalError`, which names
no operator. The driver runs every condition that applies on the refused step's start state, whatever an earlier one
found. It records every name found, in this order, router's first: in the refusal's `message`, as the raised text,
then the fixed separator ` || names: `, then the names joined by `; ` (item 16's words, the lead's reading of 28
November 2026; the separator is not M1's ` | `, so the message's head is the raised one), and in `checks.failed.names`
and the record's `extra.refusal.names`. The kind is `domain` where any names the step:
1. `cells.operators.liquid_routing.refusal_condition(state, control, p, dt)`, in a world with the router. Its names
   (builder A's A4): "a default-heat exchange outside its domain" (chi above 0.25 just after an exchange at a faced node,
   under the default heat), "a routed amount out of its domain", "a heat below its rounding floor", "a stale event
   count", "ions differing across a node-to-node link" and "a step other than the bound one". A throughput above 1 has
   no run-time case in version 1: every Q is declared and checked at parse, and again as binding computes its
   propagator ("a propagator outside its rounding bound").
2. `cells.operators.site_occupancy.refusal_condition(state, control, p, dt)`, in a world with sites. Its name is
   "stage condition".

A step that no condition names stays `harness` (above), with the raised message alone.
