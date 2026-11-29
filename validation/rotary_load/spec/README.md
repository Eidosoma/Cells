# FR-61 and FR-62, a rotor in a viscous load and an ion step that turns it: the references' spec folder

**How this folder changes.** Before the criteria tag it is edited in place, and each round's changes are listed in a
dated `CHANGES-<yyyy-mm-dd>.md`, the rounds of one date in one file. From the criteria tag on, a change is a dated
amendment, which governs over the earlier text (Files, below).

This folder is for the code-blind references agent of the registered comparison `rotary-load-v1`. That agent writes the
references **from this folder alone**. The registration is `docs/ROTARY_LOAD_PROTOCOL.md`, which the references agent
does not read. The judge, the builder, the spec auditor, the plant reviewer and the checker read this folder too (the
protocol's roles).

**The two requests, as the references need them:**
- **FR-61:** a rigid rotor in the overdamped regime, with a positive drag and a signed applied torque: its angle, signed
  speed, the work of the torque's source, and the viscous dissipation; a torque from a chemical source, and torques that
  change in time.
- **FR-62:** a reusable rotary step: one transition books a signed ion transfer, the angular displacement, the work
  exchanged with the load, and the free energy drawn from the reservoirs; a three-state register on existing reactions as
  the discrete check.

The registration covers four arms: the loop at a held drive (3), finite pools with the capacitor (4), a two-level
torque (5) and the register (6). Arms 1 and 2 are not here.

## Rules for the references agent

- **Code-blind.** Do not read engine code, tests, any Python file under `validation/` outside your own folder, the
  protocol, any design note, or any decision text. Read this folder only.
- **Value-silent.** This folder states every input and no result. Compute every result yourself.
- **Never** run the engine, read an engine output, fit anything, or report a value this folder does not ask for.
- **Decimal.** Compute in the standard library's `decimal` at 60 digits or more (no other library is needed). Publish
  each value as a decimal string of 40 significant digits.
- **Deterministic regeneration.** Your writer's files are byte-identical under at least two `PYTHONHASHSEED` values
  besides your own. Show this before you report a head. Record the seeds, the platform and the library versions in
  `out/provenance.json`, and each file's sha256 in `out/SHA256SUMS`. Run times go in a separate file.
- **Invented inputs first.** Write `inputs_invented.json` and `reference_invented.json` (SPEC.md §7) in the registered
  layouts before the real files. The judge reads them first, and the builder runs the invented worlds for the rehearsal.
- **Questions** go to the lead in writing. An answer that changes an input or a definition becomes a dated change to this
  folder, never a silent one.

## Files

| File | What it holds |
| --- | --- |
| `inputs.json` | Every world's inputs and the list of registered runs, as numbers. It governs. If SPEC.md and it differ, stop and ask |
| `SPEC.md` | The worlds and why each value was chosen, what to compute, the classes, the plants' sizes, the file layout, the invented files, the checks to pass before the tag |
| `LAWS.md` | The rotor, the rotary step, the loop's root and its closed forms, the bookings, the pools, the two-level torque, the register, the rounding counts, the step-error model, the planted laws |
| `READOUTS.md` | Every compared series: its name, unit, definition, scale and class |
| `CRITERIA.md` | Classes, tolerances, faults and refusals, plants and their power, the retry, verdicts, the rehearsal, the engine constants' dated route, X2 |
| `TABLE.md` | The engine table's contract, for the builder's exporter and the judge's reader |
| `CHANGES-2026-11-29.md` | Every change of 29 November since the first draft, 609af8ef: part 1, the lead's answers and the design note's §13 and §14; part 2, the dated round after the builder's answers and the spec auditor's findings; part 3, the follow-up round on the builder's answers to B1 to B14; part 4, the auditor's second round, with the builder's answer B15; part 5, the auditor's third round; part 6, one clause from its fourth |
| `ENGINE-CONSTANTS-<date>.json`, `.md` | The engine constants of the root's solve and their derivation, filed after the build and before the judge's tag (CRITERIA.md §11). Not present at the criteria tag |
| `FORMAT-SAMPLE-SHA256SUMS-<date>`, `FORMAT-SAMPLE-REGENERATED-SHA256SUMS-<date>` | The lead's notes of the format sample's sha256s, before the judge's tag and at the registration tag (TABLE.md §7) |

**Files outside this folder that the registration uses:** `validation/rotary_load/registered_strings.json` and its
rehearsal counterpart (the lead's, TABLE.md §6); `validation/rotary_load/format_sample/` (the builder's); the builder's
worlds, exporter and plant patches under `validation/rotary_load/`; `retry_owed.json` in `table-retry/` (the judge's,
CRITERIA.md §7); and `validation/assembly_lineages_v2/agreement.py`, whose spread rule CRITERIA.md §3.5 states in full.

**What this folder does not test** is listed in the protocol's §10, with its reasons. For the references, two points:
the finite-reservoir register with a capacitor at each event, and a torque that depends on the angle, are not modelled
here at all.

Your work goes in `validation/rotary_load/references/`: code, a README with your method and readings, your self-check,
and `out/`.
