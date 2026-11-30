# Shared validation harness design (`validation/harness/`)

Status: **proposed design (2026-11-30, [D454](DECISIONS.md) A4).** Implementation is tooling (runs no engine model on its own) and awaits explicit user approval or bundling with its first consumer (e.g. `rotary-load-v2` or FR-59 Landing 2).

## 1. Problem and goal

`validation/` currently holds 356+ experiment drivers and supporting modules across 75+ subdirectories. Recent registered comparisons (`validation/fr45/`, `validation/liquid_routing/`, `validation/rotary_load/`, FR-38 v3) each re-implement 200–600 lines of structurally identical scaffolding:

- JSON record formatting, strict key-set validation, duplicate-key rejection, and explicit `NaN`/`Infinity` policy;
- per-arm table export (`table_arm<k>.json`, `records/<run>.json`, `record_sha256`, `missing`, `SHA256SUMS`);
- provenance capture (`engine_revision`, `checkout_dirty`, `snapshot`, `snapshot_patch_sha256`, runtime versions, BLAS threads, host metadata);
- refusal classification (`definition`, `domain`, `check`, `harness`), two-process checkpoint restarts, host-patch plant injection, first-run registration locks, and D412/D417 X2 honest-vs-plant wiring;
- D148 / D453 round orchestration around `validation/fr43_part3/pair_check.py`.

**Goal:** factor this shared plumbing into a thin, typed `validation/harness/` package so new validations declare only their worlds, readouts, domain refusal patterns, plants, and criteria — while **strictly preserving** independent reference calculations, code-blind separation, and durable evidence artifacts under `/mnt/workspaces/Cells`.

## 2. Non-negotiable scientific boundaries

1. **Zero physics or tolerances in `validation/harness/` (AGENTS.md):** the harness carries no physical laws, no solver defaults, no rounding constants, and no acceptance tolerances.
2. **Hard import fence between engine execution and independent verification:** `validation/harness/` splits into two subpackages enforced by an AST and runtime `sys.modules` fence test (mirroring `tests/unit/test_engine_betse_boundary.py`):
   - `validation/harness/core/` — **Python standard library only** (`json`, `hashlib`, `pathlib`, `dataclasses`, `platform`, `subprocess`). Must never import `cells`, `jax`, `numpy`, `scipy`, or `validation.harness.engine`. Safe for judges, independent checkers, and reference packaging.
   - `validation/harness/engine/` — imports `cells`, `validation.source_snapshot`, and `validation.executed_sources`. Used only by engine drivers, D148 round wrappers, and plant runners.
3. **Independent reference calculations stay strictly separate:**
   - Reference generators live in their own isolated module and process (`references/`), consume only frozen input specifications, never import `src/cells` or `validation/harness/engine/`, and regenerate deterministically from declared seeds.
   - Judges and independent checkers read only frozen reference outputs, exported engine tables, and `validation/harness/core/` utilities.
4. **Durable, fail-closed evidence under `/mnt/workspaces/Cells`:**
   - Output directories use exclusive creation (`exist_ok=False`) and refuse overwriting existing captures, tables, or verdicts.
   - Every registered or accepted campaign runs from an immutable frozen snapshot (`validation/source_snapshot.py`) and retains failed or refused runs (`FAILURE.json`, partial rows, refusal envelope) untouched.
   - Finalized tables and `SHA256SUMS` are written atomically (temp-then-rename) and sealed read-only before any judge reads them.

```text
  Frozen spec + inputs.json (tagged before any registered engine step)
        │
        ├──────────────────────────────┐
        ▼                              ▼
  [Reference process]            [Engine driver process]
  imports: stdlib/mpmath/scipy   imports: cells + harness.engine
  (NO cells, NO harness.engine)        │
        │                              ▼
        ▼                        records/<run>.json  (durable, fail-closed)
  references/out/* + SHA256SUMS        │
        │                        [harness.core.exporter] (zero cross-run math)
        │                              │
        │                              ▼
        │                        table_arm<k>.json + SHA256SUMS (sealed r/o)
        └──────────────┬───────────────┘
                       ▼
              [Judge & Independent Checker]
              imports: stdlib + harness.core ONLY (NO cells, NO harness.engine)
                       │
                       ▼
              verdict.json + checker_record.json (under /mnt/workspaces/Cells)
```

## 3. Package layout and primitives

```text
validation/harness/
  core/
    schemas.py          # Typed envelopes: SourceProvenance, RefusalRecord, HostPatchRecord,
                        # RestartRecord, RunEntry, EngineTable, VerdictEnvelope
    manifests.py        # Canonical JSON dump, duplicate-key parser, atomic write, SHA256SUMS,
                        # exclusive mkdir and read-only sealing for /mnt/workspaces/Cells
    exporter.py         # Generic TABLE.md §1–§4 exporter (single-pass validation before write)
    audit.py            # Engine-free provenance checks: snapshot vs git tag, SHA256SUMS match,
                        # definition/input echo check, honest-vs-plant twin diff check
  engine/
    provenance.py       # Collects SourceProvenance via source_snapshot + executed_sources
    runner.py           # Windowed run wrapper, two-process restart helper, refusal classifier,
                        # first-run registration lock (registered inputs vs strings-note rev)
    plants.py           # Plant patch loader (ID, CHANGE, host_patch sha256) and D412/D417 X2
                        # policy helper (X2 on honest runs; plant rule on plant runs)
    d148.py             # Shared D148 / D453 pair_check driver wrapper (trace + compare + report)
```

### 3.1 `core/schemas.py` and `core/manifests.py`

- **Typed JSON envelopes:** every run record conforms to one envelope schema plus a protocol-declared `payload` (e.g. `series`, `events`, `lanes`):
  - `SourceProvenance`: `engine_revision`, `checkout_dirty`, `snapshot`, `snapshot_patch_sha256`, `python`, `numpy`, `scipy`, `jax`, `blas_threads`, `machine`.
  - `RefusalRecord`: `kind` (`definition` | `domain` | `check` | `harness`), `stage`, `time_s`, `message`, `names` (ordered condition names where applicable).
  - `HostPatchRecord`: `plant_id`, `change`, `module_path`, `sha256` (null on honest runs).
  - `RunEntry`: `status`, `world`, `variant`, `plant`, `step_s`, `steps`, `execution`, `inputs`, `definition`, `checks`, `restart`, `host_patch`, `refusal`, `source`, plus protocol-specific readout keys.
- **Numeric honesty and strict parsing:** `allow_nan` is declared explicitly per protocol (`True` where engine `NaN`/`Infinity` must surface verbatim as in `rotary_load`, `False` where non-finite outputs fail export as in `fr45`); `object_pairs_hook` refuses duplicate JSON keys on read.
- **Manifest automation:** `write_sha256sums(folder, files)` writes `64-lowercase-hex  filename\n` sorted by name via atomic temp-then-rename; `verify_sha256sums(folder)` fails closed on any digest mismatch or missing/unexpected target.

### 3.2 `core/exporter.py` and `core/audit.py`

- **Pure single-record export:** `export_tables(spec, records_dir, out_dir)` enforces `TABLE.md §1`: it computes no cross-run quantities, checks every record (world match, pre-step refusal echo, required key set, source schema) before writing any file (`ExportError`), copies each record to `records/<run>.json`, binds `record` + `record_sha256`, lists absent runs in `missing`, and emits `SHA256SUMS`.
- **Reusable checker primitives:** `audit.py` automates the repetitive provenance duties seen in D441 and D446 (snapshot-vs-tag file equality, table SHA-256 vs pre-judgement hash note, `host_patch` digest verification, execution-key conformance, and D417 plant-vs-honest `execution.energy_check` verification). Criteria scoring stays protocol-specific and independently authored.

### 3.3 `engine/runner.py`, `engine/plants.py`, and `engine/d148.py`

- **Windowed execution & refusal taxonomy:** runs each world in its own process through `iter_windows` (retaining every completed row prior to a stop), attaches `SourceProvenance`, handles two-process restarts (`cells.records.io.write_snapshot` / `load_snapshot`), and classifies failures deterministically:

| Refusal kind | Trigger | Required preserved state |
| --- | --- | --- |
| `definition` | Parse or binding error outside declared domain patterns | Registered input echo (`TABLE.md §4`), submitted `definition`, `checks: null` |
| `domain` | Parse/binding domain pattern, admission rate bound, or step-stage validity check | Completed rows before refused step, condition `names`, exact `time_s` |
| `check` | Ledger, dissipation, or X2 stop at a completed row | Completed rows through stopped row, end-of-run `checks` pairs, exact `time_s` |
| `harness` | Driver error, memory/time limit, crash, or unnamed runtime refusal | Partial rows/logs, exit metadata, `FAILURE.json` |

- **First-run registration lock:** refuses to step any world matching a registered `inputs.json` block unless `registered=True` and the strings-note revision equals the frozen snapshot's `engine_revision`, failing closed if the registered inputs file is unreadable.
- **Plant controls & X2 (D412, D417):** loads `plants/<id>.py` in the worker process, verifies `ID` and `CHANGE`, records `host_patch` path and SHA-256, and attaches `cells.execution.step_doubled_energy@1` to honest runs (baselines and convergence runs included) when X2 is required while keeping plant runs on the registration's own plant rule.
- **D148 / D453 rounds:** `engine/d148.py` wraps `validation/fr43_part3/pair_check.py` `trace` and `compare` over declared world builders and writes one machine-readable summary classifying identical vs expected-delta worlds, derivative programs, and zero-size new leaves.

## 4. Alignment with D430 / D454 risk-based acceptance

| Acceptance class | Scope (D430, D454 A4) | Harness primitives used | Independence guarantee |
| --- | --- | --- | --- |
| **Independent acceptance** | Algebraic identities & closed forms (excluding cases where the energy ledger itself is an identity, e.g. FR-59) | `core.manifests`, `engine.runner`, `engine.plants`, `engine.d148` | Non-builder reviewer runs own worlds + independent closed-form/high-precision check + planted failures; durable evidence under `/mnt/workspaces/Cells` |
| **Registered comparison** | New dynamics, numerical behaviour, or identity energy ledgers | Full `core.*` (`schemas`, `manifests`, `exporter`, `audit`) + `engine.*` | Code-blind separate-process reference (`references/`), pre-tagged judge (D308), first-run lock, independent checker |

## 5. Adoption and qualification

- **Incremental adoption only:** do not rewrite passed or frozen suites (`fr45`, `liquid_routing`, `fr38`, `rotary-load-v1`). Historical tags and frozen evidence stay byte-identical.
- **First consumers:** `rotary-load-v2` (B1) and FR-59 Landing 2 (B2) once approved; subsequent suites import `validation.harness` directly instead of duplicating `exporter.py`, `driver.py`, and `d148_round.py`.
- **Self-tests (Tier 1, <2 s total):** planted tests verifying (a) `core/` AST and `sys.modules` import fence against `cells`, `jax`, `numpy`, `scipy`, and `engine/`; (b) duplicate-key, unknown-key, non-finite, overwrite, and `SHA256SUMS` tamper refusals; (c) first-run lock fail-closed refusal; and (d) D417 honest-vs-plant X2 selection.

## 6. Concrete boilerplate removed on recent suites

| Repeated component | Current pattern (`fr45`, `liquid_routing`, `rotary_load`) | With `validation/harness/` |
| --- | --- | --- |
| Table exporter (`exporter.py`) | 60–120 lines per suite duplicating record copy, `record_sha256`, `missing`, and `SHA256SUMS` | ~15-line declaration calling `harness.core.exporter.export_tables` |
| Driver plumbing (`driver.py`) | 200–400 lines per suite duplicating provenance, windowed execution, restart legs, refusal mapping, first-run lock, and plant patching | ~60–100 lines declaring worlds, readout extraction, and protocol domain patterns over `harness.engine.runner` + `plants` |
| D148 / D453 round glue (`d148_round.py`) | 80–140 lines per suite wrapping `pair_check.py` | ~25 lines declaring world builders over `harness.engine.d148` |
| Checker provenance boilerplate | Repeated snapshot, `SHA256SUMS`, `host_patch`, and X2 twin checks across checkers | Single `harness.core.audit` call before independent criteria scoring |

Independent reference scripts (`references/`), domain criteria, and protocol-specific readouts remain outside the harness so no scientific judgement is ever coupled to shared driver code.

