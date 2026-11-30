# Source code and outputs

Keep production source, reusable validation tools and tests in this Git checkout
under `src/`, `validation/`, `scripts/` and `tests/` as appropriate. Use
`/mnt/workspaces/Cells` for run outputs, logs, frozen evidence and execution
snapshots; it must not be the only location of an active implementation.
Preserve frozen snapshots when integrating their source into the repository.
The checkout is the single editable source of truth. Generate execution
snapshots from it in one direction, recording the Git revision and any dirty or
untracked source changes in the run inputs. Treat those snapshots as immutable:
make fixes in the checkout and generate a new snapshot for a later run. Do not
develop a parallel implementation under `/mnt/workspaces` that later needs to
be copied back or manually reconciled with Git. Reuse the existing snapshot and
source-binding tools; preserve exact run-source identification.
Code awaiting qualification belongs in the checkout with its existing guards
and validation status intact; integration alone grants no scientific acceptance.
Coordinate file ownership in this shared checkout and do not overwrite another
developer's changes.
Several agents commit to main in this one checkout (user direction, 19 November 2026, D227).
Commit only your own paths, and name them: `git add <paths>`, then
`git commit -m "..." -- <paths>`, so that another agent's staged changes are never swept into
your commit. Never use `git add -A`, `git add .`, `git commit -a`, or a commit without paths
while anything else is staged. Check `git diff --cached --name-only` before committing. If git
reports a merge in progress, another agent is landing: wait, and do not commit, reset, stash or
check out over it. Never rebase, amend a pushed commit or force-push main.

# BETSE's role

BETSE v1.5.0 is an external reference for the Cells bioelectric layer. It is not
part of the engine.

- Run BETSE unmodified, out of process, in its own environment
  (`/mnt/workspaces/Cells/venv-betse`). Only `validation/betse/` may import it.
- Nothing in `src/cells` imports, executes, re-hosts or copies BETSE code, or
  carries BETSE-specific conventions or names (user direction, 8 November 2026).
  Cells implementations of physical laws that BETSE also uses are fine under
  neutral names; cite the source. BETSE-specific logic, including the BETSE-order
  emulator in `validation/betse/emulator/`, lives only in `validation/betse/`.
- Compare Cells against saved, extracted BETSE outputs, never against live BETSE
  objects inside a Cells process.
- The re-hosted and transcribed BETSE code (`betse_native_*`, `betse_normal_*`
  and their BETSE-only tools and tests) was removed on 8 November 2026 at the
  user's direction. It remains recoverable from the tag
  `native-betse-frozen-2026-11-08`; do not reintroduce it.

# Reference simulators and new physics

The same rule applies to every external simulator used for verification, such
as BETSE, BITSEY, tyssue, Chaste, Morpheus, CompuCell3D, PhysiCell and cellGPU.

- They are references only: run them out of process and compare against their
  saved outputs. Never import them into `src/cells` or copy their code; several
  are copyleft.
- Physics that an experiment needs, for example mechanics, topology changes,
  growth or new transport, is added to `src/cells` as Cells models. Those
  models use neutral names, keep conserved accounting, and come with tests and
  the tier gate.
- `validation/` holds experiment drivers, analysis, independent reference
  solutions and reference runners. It must not hold physics the engine lacks.
  When a driver finds an engine gap, report it and add the feature to the
  engine.

# Milestones, provenance and gates

- Every milestone names the Cells engine models it runs. A milestone that runs
  none is tooling and needs the user's explicit approval.
- Run provenance is the Git revision, the dirty diff and the frozen snapshot. Do
  not add per-call or bytecode attestation layers, and do not embed SHA-256
  hashes of other source files as literals in new code.
- A module installed from outside the checkout (D185) adds one item. Development
  runs record the module's identity, computed at run time. Registered and judged
  runs also freeze the module's files beside the snapshot.
- If a check needs more than 30 minutes to reach the code under test, build a
  faster harness first.
- **Landing gates (`scripts/gates/gate.sh`, `scripts/gates/stack.sh`):** gates are
  sized to the change (D223, D229, D358), and queued heads may be gated together
  as a stack (`stack.sh`). A non-`src/` landing uses `strace`-verified scope
  selection (`scripts/gates/scope.py`) over recorded imports and file reads plus
  the always-run guard set; the scope map is refreshed after engine landings, and
  cold full tiers 1+2 run nightly (`02:30 UTC`) as the backstop. Under D454 (A3),
  allowlisted leaf-`src/` selection is evaluated in a bounded shadow-mode pilot
  against full gates before any activation; shared numerical, execution, registry,
  contract and accounting changes and uncertain dependencies always retain full
  coverage.
- **Test tiers (`scripts/test_tiers.py`, `tests/test_tiers.json`):** cold on four
  cores, tier 1 takes about 8 minutes (318 files) and tier 2 about 42.5 minutes
  (204 files). Add tier 2 before landing engine changes; tier 3 (96 files) runs
  weekly (Sundays `04:00 UTC`, D396) and deliberately when a change needs it. A
  gate passes when outcomes match the recorded baseline (`0 changed`). Nightly
  owns quiet cold tier timings (D454); avoid ad-hoc manual re-measure churn.
- **CPU compilation cache (D321, D454 A2):** `test_tiers.py measure`, the cold
  nightly tiers 1+2 control, and registered/judged runs always keep the JAX
  compilation cache disabled. Development runs may opt in on CPU
  (`scripts/run_detached.sh --jax-cache` or `scripts/with_jax_cache.sh`). Ordinary
  gates adopt qualified CPU caching only after the D321 Step 2 two-lane/two-tree
  concurrent replay passes.
- **GPU execution (D181, D336, D380, D430, D454):** judged runs and reported GPU
  timings require qualified deterministic GPU settings (such as XLA's
  deterministic flag where qualified). Retain existing refusals for unqualified
  GPU paths (including composite device row checks).

# Daily governance and acceptance

- **In-place fixes to shared qualified code (D148):** changes to shared qualified
  code may land in place without a new ID only when a D148 round verifies that
  physical fields and verdicts are bitwise identical across qualified worlds and
  derivative programs (ledger diagnostics moving at most within rounding and
  listed) and crossrev is renewed; otherwise mint a new ID or fix an advance pass
  rule for changed records (as in D453).
- **Judge before code / pre-registration (D308):** never tag a comparison
  protocol before its reader and judge exist and conform to the specification.
- **Privacy scan (D376):** run the privacy scan before pushing or merging
  commits (including `lean/` merges via `lean-ready.sh`), checking merged lines,
  unpublished commits and commit messages.
- **Step-doubled energy check X2 (D412, D417):** required only on registrations
  whose criteria judge energy readouts on `ARS(2,2,2)` worlds (optional
  elsewhere). Where required, X2 applies to **honest runs** (including baselines
  and convergence runs); **plant runs** follow the registration's own plant rule
  unless it explicitly opts in.
- **Risk-based acceptance (D430, D454 A4):** algebraic identities and closed-form
  claims use independent acceptance (a non-builder reviewer plus planted failures)
  without a full registered comparison, except where the energy ledger itself
  becomes an identity (e.g. FR-59), which still requires outside references. New
  dynamics or numerical behaviour still require appropriate independent
  references and advance acceptance criteria. Reduce redundant role count and
  repeated paperwork while strictly preserving scientific independence (builder,
  independent reference, and reviewer separation).
- **Decision entries (D454):** date entries in `docs/DECISIONS.md` by UTC date
  only; do not write manual `written-at` minute timestamps (Git commit metadata
  records commit time).

# Running jobs

For runs expected to finish in under 10 minutes, an attached watcher may monitor
completion while keeping the user updated. For runs expected to take 10 minutes
or more, including acceptance, benchmark or regression jobs, launch detached
(`scripts/run_detached.sh`) with durable logs and result/failure artifacts, then
return control to the user. Do not automatically wait or poll repeatedly for
detached jobs; rely on completion notifications or user-requested status checks.
Do not interrupt an active computation merely to stop assistant polling. A running
test gate whose head a newer head of the same change has replaced may be stopped
as a whole unit, since its result is no longer needed (D224). Science runs, and
any run whose result is still needed, are never interrupted.

From 8 November 2026 a single lead agent coordinates this checkout, with at most
seven subagents working on disjoint files (D155, D171). Within a plan agreed with
the user, the lead may launch planned follow-up runs on completion notifications
without waiting for a status check; unplanned audits, scope changes, or new
regression campaigns outside the agreed plan wait for the user's instruction.

# Lean scientific workflow

Keep reproducible evidence and thorough logs, with documentation proportional to
the scientific and engineering risk.

- Use `PROGRESS.md` for current status and concise per-run summaries linking to
  machine-readable inputs, results, checks and failures; archive older logs under
  `docs/history/` instead of growing monolithic files, and avoid duplicating
  current status across multiple documents.
- Reuse established runners, checks and shared validation harness primitives
  (`docs/VALIDATION_HARNESS_DESIGN.md`). Routine fixes do not each need a new
  design document, handoff, numbered stage or separate sign-off.
- Add a protocol or independent review when it resolves a concrete risk or
  supports a new scientific claim; explain that purpose briefly. Batch related
  low-risk work and validation where practical.
- Keep the test suite's cost down (D224): a bug fix adds a row to an existing
  parametrized test, or nothing, and never a new test file for a small bug. A new
  test that compiles or runs a world states its seconds and its reason at
  landing. Tests no longer needed are removed in batches with a removal list.
- Preserve failed evidence, reproducibility, conservation/domain checks and
  numerical tolerances. Simplify the process, not the scientific standards;
  leave frozen evidence and active jobs untouched.
