# The declarations manifest's format (`cells.declarations@3`)

The declarations manifest lists every piece the engine has registered, every law, kind and
operator, and every active model, as one JSON file. It is the engine's own record of what it
declares: the [library's pages](README.md) and the viewer's Laws library are made from it, and
neither reads the engine's source to learn what a piece is.

```bash
PYTHONPATH=src JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu python -m cells declarations --out FILE [--standing-out STANDING_FILE] [--machines-out MACHINES_FILE]
```

- **The contract is this page and the file's `kind`,** not any Python module.
  `src/cells/registry/declarations.py` writes the file; its docstring is a summary of this page.
- **The same tree gives the same bytes.** The file holds no time stamp. Its keys are sorted, its
  pieces are in (piece, `id`) order, and its models are in the order of the static model table
  (`src/cells/registry/model_table.py`). The registries load every home of that table before they
  are read, so the bytes do not depend on what a process happened to import first.
- **The writer checks the file before it writes it.** It refuses a file that breaks this format,
  or that misses a registered piece or an active model.
- **The tables below are held to the code.** `tests/unit/test_library_pages.py` (claim C5)
  compares each key table of this page with the writer's key set, in both directions.

## The file

### Top-level keys

| Key | What it holds |
| --- | --- |
| `kind` | `cells.declarations@3`. A reader checks it first and refuses another major |
| `revision` | The Git revision of the checkout or source snapshot the file was written from, or null where neither is found |
| `dirty` | Whether that tree had changes beyond its revision, or null |
| `origin` | Where the revision was read: a Git checkout or a source snapshot, or null |
| `pieces` | Every registered law, kind and operator, one object each (below) |
| `models` | Every active model of the static model table, in its order (below) |
| `not_extracted` | The (interface, key) pairs whose contract has no field for the key yet (below) |

## The ID rule

- **`id` is namespaced:** `namespace.name@major`, such as `cells.channel.kv1p5_mh@1`. It is the key a
  reader joins on.
- **`declared_id` is the spelling the piece's own declaration uses,** and so the one
  definitions and `view.json` write. A bare ID is in the `cells` namespace (D185), so
  `cells.channel.kv1p5_mh@1` and `cells.channel.kv1p5_mh@1` name one piece.
- **`host` is namespaced, and `declared_host` is its declared spelling.** The declared spelling
  is the host's own: a model's ID as the model table keys it, a kind's `kind_id`, an operator's
  `LAW_ID`. So `cells.model.resolved_pump_tissue@3` hosts Kv1.5, and definitions write
  `cells.model.resolved_pump_tissue@3`.
- **The two spellings join byte for byte.** A definition's IDs, and a `view.json`'s, equal the
  manifest's `declared_id` of a piece or a model, its `declared_host`, or a model row's
  `declared_id`, with no rule applied. A reader that holds only the namespaced spelling applies
  D185's rule once.
- **`models` and `laws` are namespaced.** A model's `declared_id` in the models section gives its
  declared spelling.
- **`requires` keeps the operator's own spellings,** as its `REQUIRES` and `REQUIRES_KINDS`
  declare them, since a definition's operator list is compared with them as written: the
  composite's operator IDs are bare, and kind IDs namespaced.

## Pieces

Each piece is an object with exactly these keys. "Laws" means every law; "cells laws" the laws of
the five `cells` law interfaces; "operators" the composite's operators (`cells.operator@1`); and
"family operators" a model family's own (`FamilyOperator`).

### Piece keys

| Key | What it holds | Which pieces |
| --- | --- | --- |
| `id` | Its namespaced ID (the ID rule) | All |
| `declared_id` | Its ID as its declaration spells it | All |
| `namespace` | The ID's namespace | All |
| `name` | The ID's name | All |
| `version` | The ID's major, an integer | All |
| `piece` | `law`, `kind` or `operator` | All |
| `interface` | Its interface's ID with its major: a law type's own, `cells.kind@1`, `cells.operator@1`, or a family operator type's own | All |
| `host` | The namespaced ID of what runs it: a kind or a model. Kinds run in the inner model, and operators in the composite | All |
| `declared_host` | The host's declared spelling (the ID rule). Null where the host is no registered model, kind or operator: not stated | All |
| `family` | The model whose registries hold it: the inner model for its own laws, its kinds and its kinds' laws; the composite for its operators; a family's model for that family's pieces | All |
| `models` | The models whose definitions can declare it: its family, and, for the inner model's pieces, the composite. Empty where its family is no active model | All |
| `module` | Its declaring module, dotted: for a law or a family operator, the module that registered it; for a kind, the module of its hooks; for an operator, its class's | All |
| `module_path` | That module's file in this repository, `src/cells/...`. Null for a module outside the `cells` package, such as an outside package's or a test's | All |
| `line` | The first line of its declaration in that file: the call that builds a law's, a kind's or a family operator's declaration, or an operator's class statement. Null with `module_path` | All |
| `doc` | Its page, `docs/library/<namespace>/<section>/<name>@<major>.md`. Null until every page is written (below), and for a piece outside the `cells` package | All |
| `kernels` | Its functions by field, each a kernel object (below) | Laws, family operators |
| `provenance` | What it rests on: a provenance object (below) | Laws, family operators; not extracted for kinds and operators |
| `test` | The ID of the test that checks it against its reference with a planted error (D187). Null: no test is declared | Laws, family operators; not extracted for kinds and operators |
| `reads` | What it reads, each a read object with its mode (below) | Cells laws (their stage reads), operators |
| `changes` | The rows a law moves: a channel law's permeant ions, as `species`, `valence` and `relative_permeability`; a cycle law's moves, as `role` and `per_cycle`, with each row's `mode` where its general form gives them. An empty list: the law declares none | Cells laws |
| `owns` | Its own state fields, each with its axes | Kinds, operators |
| `writes` | Its writes into the inner model's fields, each with the accumulators of its own that book them | Operators |
| `provides` | The view fields and readout columns it provides: a kind's readout columns; an operator's view fields, then its readout columns | Kinds, operators |
| `controls` | Its control fields: a kind's; an operator's control fields, then the fields it multiplies | Kinds, operators |
| `ledgers` | Its own ledgers | Operators; not extracted for kinds |
| `energy` | Its heat and work fields, as `heat` and `work` | Operators; not extracted for laws, kinds and family operators |
| `units` | The unit of every field it names in a role, and of every field of its own with a unit (below). Null: not stated | All |
| `signs` | Its declared sign conventions, by field: a law type's, a kind's orientation, an operator's | All |
| `requires` | What an operator needs: `laws`, the operators that must come before it in the list, and `kinds`, the inner kinds it reads or writes, each as the operator spells it (the ID rule) | Operators |
| `laws` | The laws a kind hosts, namespaced and sorted | Kinds |
| `fields` | The rest of its declaration, as declared (each interface's own fields, below) | All |
| `status` | A controlled standing level copied from [`docs/library/standing.json`](standing.json) (`cells.standing@1`), or null: not stated. A level is never inferred, and readers must display it with its `scope` and `status_source` | All |
| `status_source` | Repo-relative path (plus optional `#anchor`) to the record `status` was copied from; required with a level | All |

### The three meanings of null

A key that is null means one of three things, and a reader can tell which:
1. **Not applicable.** The key does not apply to that kind of piece, as "Which pieces" says.
   A kind has no `kernels`, and a law has no `owns`.
2. **Not extracted.** The pair (the piece's `interface`, the key) is in `not_extracted`, because
   that interface's contract has no field for it yet. The manifest says nothing about the piece
   there; its page says "not yet extracted".
3. **Not stated.** Otherwise: the key applies and can be declared, and the declaration does not
   state it. A law's `test` of null means that no test is declared.

An empty list or object is never null: it says that the declaration lists none.

### Units

Each field a piece names in a role (`reads`, `owns`, `writes` and their accumulators, `provides`,
`controls`), and each of its own fields with a unit, has its unit in `units`, resolved as the run
view resolves it ([the run view's design](../RUN_VIEW_DESIGN.md), "What models and operators
declare"):
1. the unit its owner declares (a law type's `UNITS`, a kind's view, an operator's `UNITS`);
2. else, for a view field of the inner model, the run view's table (`run_view.VIEW_FIELD_AXES`):
   `volume` is in pL and `membrane_area` in m2;
3. else the run view's suffix rule (`run_view.SUFFIX_UNITS`): a name ending in `_pL_s` is in pL/s,
   in `_mM` in mM, in `_V` in V, and so on;
4. else null: not stated. Many of these are fractions with no unit, such as availabilities, but
   the declaration does not say so.

### Reads and their modes

A read says which value of a field the piece takes, in the words of the operator contract's door
S (`src/cells/operators/contract.py`).
- **`current`:** the value as the step has made it so far.
- **`fixed`:** the declared value, taken as the physical one; no operator may provide it.
- **`reference`:** the bound value as data, an anchor.

An operator's reads are its view reads, which are current, and the fields it reads as declared,
which are fixed, as `SCOPED_READS` may refine them. A cells law's reads are stage reads, taken
at each stage of the inner step: current, at the inner stage.

### Read keys

| Key | What it holds |
| --- | --- |
| `name` | The field read, or for a law the read it takes (such as `cells.kind.rapid_proton_buffer@1`) |
| `mode` | `current`, `fixed` or `reference` |
| `stage` | The point of the step whose value it reads: `event`, `split`, `inner`, `end` or `observe` |
| `scoped` | Whether it covers only the slots the piece names, rather than every slot |

### Kernels

A kernel object names one of a piece's functions, such as a channel law's `kinetics`.

### Kernel keys

| Key | What it holds |
| --- | --- |
| `function` | The function, as `module.qualname` |
| `module_path` | Its file, `src/cells/...`, or null outside the `cells` package or for a callable with no code of its own |
| `line` | The first line of its definition, or null with `module_path` |

A page links the file and never the line, so an edit above a declaration leaves no page stale.

### Provenance keys

| Key | What it holds |
| --- | --- |
| `tag` | `parity` (moved from an older family; moving is not calibrating), `cited` or `calibrated` |
| `citation` | A cited source, as a citation object, or null |
| `source` | Any other record the piece rests on (a calibrated piece's data and method), or null |

### Citation keys

| Key | What it holds |
| --- | --- |
| `source` | The work or works, in a few words |
| `place` | Where in them |
| `licence` | The licence of any numbers taken from them (D186, D201) |
| `departures` | How the piece departs from them, each in a few words |
| `works` | The works it names, as data, each a work object. Empty for a citation of Cells' own documents, and for a citation that names its works only in words |

### Work keys

| Key | What it holds |
| --- | --- |
| `authors` | The authors, as the work gives them |
| `year` | The year, an integer |
| `title` | The title |
| `doi` | The DOI, without `https://doi.org/`, or null |
| `url` | A URL, or null. A work has a DOI or a URL at least |

Whether a work was read, and how (full text, abstract, an equation image), changes as people read
it, so that mark lives on the piece's page, never in the declaration.

## Each interface's own fields

A piece's `fields` holds the rest of its declaration. Pages link to these sections rather than
repeat them.

### Channel laws

`cells.channel_law@1`: a channel population's law on the inner model.
- `code`: its registry code in the inner model, which no other law takes;
- `gates`: the names of its gates, whose open fractions the host keeps as state;
- `permeant`: each permeant ion as (species, valence, relative permeability), also given as
  `changes`. A model's species must have the valence that its law gives;
- `voltage_domain_V`: the voltages (V) where it is valid; a step outside is refused;
- `rk4_step_s`: the reference RK4 step bound (s), or null for a law with no gate and for a gated law
  that runs on no RK4 grid;
- `stage_term`: its term in the step's stage rule; `material_term`, its material slope per stage, the
  name of the kernel that supplies it, or null;
- its kernels: `kinetics` (voltage to each gate's target and time constant) and `opening` (the
  gates to the open fraction).

### Cycle laws

`cells.cycle_law@1`: a membrane cycle, such as a pump.
- `moves`: the rows moved per forward cycle, by role, inward-positive, also given as `changes`. A
  count is an integer, the name of the population's parameter that holds it (negated by a leading
  `-`), an integer affine expression `{parameter, scale, offset}` (FR-82), or an exact multi-parameter
  integer linear combination `{terms, offset}` (`forms.Linear`, FR-86);
- `fuel_kinds`: the fuel kinds it can run on;
- `stage_term`, its charge slope in the step's stage rule; `material_term`, its material slope
  per stage; `charge_bound` and `material_bound`, its definition-time bounds on a charged and on
  a neutral row. Each names the kernel that supplies it, or is null where the law has none;
- `forms`: `"base"` where its moves are written in base forms with every ligand out, so a rapid
  binding closure's totals stay exact (CORE_SEAMS §5.2), or null;
- `cycle`: its general form (seam A's cycle form), or null. Where it is set, the form carries the
  law: the form's own checks apply, `moves` may be empty and the kernels null, and `changes` holds
  the form's rows, one for each row a mode changes, with that `mode` (a mode count may be an
  integer, a parameter name, `{parameter, scale, offset}`, or `{terms, offset}`, and a
  `MonomialRate`'s affinity `share` may be an exact integer in `[1, MAX_SHARE]` or the name of a
  declared bounded integer parameter, FR-86). The form's `rotation` is null
  but on a law whose modes turn a rotor (FR-62, 29 November 2026; laws/cycles/forms.Rotation): its
  steps per mode, and the names of the parameters that hold the steps per turn and each turning
  mode's load and voltage shares, which the cycle kind's rotor axis reads;
- `electroneutral`: true where a cycle moves no charge from one end to the other whatever species a
  population binds, as for a law whose rate has no voltage term. Its host refuses by name a
  population that moves charge. Only a law with a general form can declare it;
- its kernels: `kinetics` and `domain_valid`. Its stage reads are its `reads`.

### Route laws

`cells.route_law@1`: a passive route.
- `hosts`: the entities its routes sit on, such as membranes and junctions;
- `basis`: what it is, in its sources' words.
- `stage_term`, `material_term`, `charge_bound` and `material_bound`: its step terms, as for cycle
  laws, each a kernel's name or null;
- `forms`: as for cycle laws.

A route law declares nothing it changes: a definition chooses the species of most routes.

### Binding laws

`cells.binding_law@1`: a rapid binding closure.
- `ligands`: the ligands it binds, by role;
- `forms`: `"registry"` where its binders' forms are the species registry's, or null;
- its kernels: `closure` (free forms from totals) and, optionally, `domain_valid`. A general
  closure (CORE_SEAMS §19) also declares `free_energy` (its free-energy term G*), `envelope` (the
  first-order lag envelope of its binding network) and `free_amounts` (the free forms from the
  totals, which P1's predictor reads); a version-1 closure declares none of the three.

### Junction laws

`cells.junction_law@1`: a junction's conductance law.
- `gated`: whether it carries a gate state;
- `max_abs_voltage_V`: the largest voltage across a junction (V) where it is valid;
- `gate_count`: its gates in series, 1 for a one-gate law (FR-30);
- its kernels: `kinetics`, `rhs` and `domain_valid`, and `conductance` (the junction's relative
  conductance from its gates) where it has several gates; a one-gate law's `conductance` is null.

### Kinds

`cells.kind@1`: machinery of the inner model that hosts laws and keeps their state and books.
- `model_key`: the definition key under which a definition declares it;
- `layout_fields`: its layout fields, which hold a definition's values;
- `experiment_keys`: its keys in a definition's experiment, for its schedules;
- `hooks`: the hooks it gives the inner model, by name;
- `record_kinds` and `record_layers`: each record's kind (level, amount, cumulative or rate) and
  its layer in the run view.

### Operators

`cells.operator@1`: a part of the composite's step, with its own state and books.
- `parts`: where it acts in the step: an `event` map, a `split` part or an in-step `process`;
- `declaration_only`: true for a declaration with no part of the step;
- `step_method`: the numerical method of its split part, or null;
- `closes` and `retires`: the activity masks it may close, and whether its events retire slots;
- `experiment_keys`: its keys in a definition's experiment;
- `record_kinds` and `record_layers`, as for kinds; `class_name`, its class.

Where an operator dispatches static subclass variants under one `LAW_ID` (keeping runtime state
minimal when optional features are absent), its manifest entry merges the declared state fields,
reads, writes, views, readouts, controls, units, signs and record kinds across its registered class
and its declared `MANIFEST_VARIANTS`.

### Family interfaces

A model family's own interface, declared in its row of the static model table. A law of one is a
type built on the law template (`Law`), and an operator of one a type built on the operator
template (`FamilyOperator`). The manifest does not interpret their fields: every field of its own
is under `fields`, its functions under `kernels`, and the role keys are null.

One is declared in the row of the model it serves, since its laws' host has no row:
`cells.assembly_observable@1`, a readout of a pool's assembly, is in the inner model's row, whose
channel controls its levels set. Its laws list no model, because no model's definitions name them.

## Models

`models` lists every active model of the static model table, in its order. Its pieces are the
model's rows.
- **`type`** is `inner` (the inner model, which hosts its own laws and its kinds), `composite` (an
  inner model and any ordered list of operators), `composition` (the composite with a fixed
  operator list, as `frozen_definition` rewrites it) or `family` (a model family of its own).
- **A family with no rows** is an older family whose laws are tables inside it. It gets no page.

### Model keys

| Key | What it holds |
| --- | --- |
| `id` | Its namespaced ID |
| `declared_id` | Its ID as definitions write it |
| `type` | `inner`, `composite`, `composition` or `family` |
| `module` | The module whose `parse` reads its definitions |
| `module_path` | That module's file, `src/cells/...` |
| `doc` | Its page, null until every page is written; always null for a family with no rows |
| `rows` | The pieces it declares or requires, each a row object (below) |
| `next_code` | The inner model's next free channel code, which a new channel law takes; null for other models |

### Row keys

| Key | What it holds |
| --- | --- |
| `role` | What the row is to the model (below) |
| `id` | The row's namespaced ID |
| `declared_id` | Its ID as definitions write it |
| `piece` | Where the row has its own entry: `law`, `kind`, `operator` or `model`; null where it has none, as for a fuel kind |
| `slot` | Where the model has slots: `code` for a channel law, `key` for a kind (its definition key), `position` for a composition's operator; else null |

**Roles:**
- the inner model: `channel law`, by code; `junction law`; `cycle law`; `route law`; `binding law`;
  `law` for a law of another interface; `fuel kind`, the fuel kinds its cycle laws run on; and
  `kind`, by definition key;
- the composite: `operator`, in ID order; any ordered list of them is a definition's composition;
- a composition: its `inner model`, then each `operator` by position;
- a family: its `law`s and its `operator`s.

## Not extracted

`not_extracted` lists, for the interfaces the pieces use, the keys their contracts have no field
for yet. Each such key is null on every piece of that interface. Today:
- every law interface lacks `energy`, the law template's energy role ([the core-seams
  design](../CORE_SEAMS_DESIGN.md) §8.1);
- `cells.kind@1` lacks `energy`, `ledgers`, `provenance` and `test`;
- `cells.operator@1` lacks `provenance` and `test`;
- every family operator interface lacks `energy`.

### Not-extracted keys

| Key | What it holds |
| --- | --- |
| `interface` | An interface the pieces use |
| `key` | A piece key its contract has no field for yet |

## Pages: `doc`

Every piece declared in the `cells` package, and every model with declared structure, gets one
page at `docs/library/<namespace>/<section>/<name>@<major>.md`, where the section is `laws`,
`kinds`, `operators` or `models`. The path follows the ID alone, so a page never moves when code
does ([the design](../LAW_DOCUMENTATION_DESIGN.md) §1.2). While the pages are written in batches,
`doc` is null on every piece and model. The commit that writes the last page sets it, so a `doc`
that is not null always names a file.

## Standing record (`docs/library/standing.json`, `cells.standing@1`)

Standing lives in one machine-readable JSON file outside `src/cells/`,
[`docs/library/standing.json`](standing.json), so status updates never change checkpoint
`source_hashes()` and travel through fast non-`src/` gates. When present in the checkout,
`declarations.manifest()` populates each stated piece's `status` and `status_source` slots in
`cells.declarations@3` (degrading cleanly to null/null when absent, such as in minimal snapshots).
Passing `--standing-out FILE` to `python -m cells declarations` publishes the companion
`cells.standing_manifest@1` file in the same step, carrying every stated piece's mandatory `scope`,
optional multi-protocol `records`, model standing (`models`), controlled `status_vocabulary`, and
the same pinned `revision`, `dirty`, and `origin`.

- **Controlled statuses:** `qualified` (passed a pre-registered, independently checked comparison
  protocol), `established` (passed independent non-builder acceptance or a blind benchmark),
  `landed` (landed on `main` with independent non-builder review and full gate coverage),
  `judged_negative` (failed a registered comparison or benchmark, kept permanently on record),
  `paused` (explicitly paused or parked by user decision), and `development` (implemented for
  development or held development-only for its stated scope).
- **Mandatory scope & resolvable source:** every stated piece or model carries a non-empty
  plain-language `scope` sentence stating its exact conditions and limits, plus a repo-relative
  `status_source` path (and optional Markdown heading `#anchor`) verified to resolve in the
  checkout. Readers (including `scripts/library_pages.py` piece pages and `docs/library/README.md`)
  must never display a bare status badge without its `scope` and `status_source`.
- **O(1) test-ID contract scaling:** one pure-host O(N) contract check validates all entries in
  `docs/library/standing.json` against `declarations.manifest()`, rejecting unknown IDs, broken
  file/anchor citations, missing `scope` text, and newly registered pieces missing from `pieces`
  (`legacy_unstated_pieces` holds existing unstated pieces during gradual backfill). Adding future
  standing rows adds zero new test IDs.

### Standing top-level keys

| Key | What it holds |
| --- | --- |
| `format` | `cells.standing@1` |
| `status_vocabulary` | Controlled status tokens mapped to their plain-language definitions |
| `legacy_unstated_pieces` | Sorted list of existing registered piece IDs not yet given a row in `pieces`; disjoint from `pieces` |
| `pieces` | Object keyed by canonical piece ID (`cells.<family>.<name>@<major>`), each a standing entry |
| `models` | Object keyed by canonical model ID (`cells.model.<name>@<major>`), each a standing entry |

A `cells.standing@1` file may also include an optional `machines` object keyed by canonical
machine ID (`cells.machine.<name>@<major>`), each holding a standing entry (`status`,
`status_source`, `scope`, and optional `records`). When registered machines exist in
`cells.registry.machines.active()`, every registered machine must have an entry under `machines`.

### Standing entry keys

| Key | What it holds |
| --- | --- |
| `status` | Controlled standing token from `status_vocabulary` |
| `status_source` | Repo-relative path and optional `#anchor` to the cited decision or record |
| `scope` | Concise plain-language sentence stating exact qualification/acceptance conditions and limits |

An entry in `pieces` or `models` may also include an optional non-empty `records` list of
`{status, status_source, scope}` objects when multiple protocols or arms exist (for example, a
passed registration alongside a permanently recorded earlier failure or a development-only arm).

### Standing manifest keys

Written by `--standing-out FILE` (`declarations.standing_manifest()`), with deterministic sorted
JSON keys and no timestamp:

| Key | What it holds |
| --- | --- |
| `format` | `cells.standing_manifest@1` |
| `revision` | Git revision of the checkout or source snapshot (same as `cells.declarations@3`), pinning `status_source` links |
| `dirty` | Whether the tree had changes beyond `revision`, or null |
| `origin` | Where `revision` was read, or null |
| `status_vocabulary` | Controlled status vocabulary copied from `cells.standing@1` |
| `pieces` | Object of stated pieces keyed by canonical piece ID, each holding `status`, `status_source`, `scope`, and optional `records` |
| `models` | Object of stated models keyed by canonical model ID, with the same entry structure |

## Machines manifest (`cells.machines_manifest@1`)

Written by `--machines-out FILE` (`declarations.machines_manifest()`) in the same publication step
as `cells.declarations@3` (leaving both `cells.declarations@3` and `cells.standing_manifest@1`
unchanged), with deterministic sorted JSON keys and no timestamp. Every declared machine must be
runnable (`build_transporter` and `build_world_definition` callables) and state explicitly what it
models and what it omits.

### Machines manifest keys

| Key | What it holds |
| --- | --- |
| `format` | `cells.machines_manifest@1` |
| `revision` | Git revision of the checkout or source snapshot (same as `cells.declarations@3`) |
| `dirty` | Whether the tree had changes beyond `revision`, or null |
| `origin` | Where `revision` was read, or null |
| `status_vocabulary` | Controlled status vocabulary copied from `cells.standing@1` (or empty object when absent) |
| `machines` | List of registered runnable molecular machines, sorted by `id` |

### Machine entry keys

| Key | What it holds |
| --- | --- |
| `id` | Canonical namespaced machine ID (`namespace.machine.name@major`) |
| `declared_id` | Machine ID as declared in its module |
| `namespace` | The ID's namespace |
| `name` | The ID's name |
| `version` | The ID's major version, an integer |
| `module` | Dotted Python module that declares the machine |
| `module_path` | Repository path (`src/cells/...`) of the declaring module, or null outside `cells` |
| `line` | First line of the `MachineDeclaration(...)` call in its module, or null |
| `doc` | Its library page path (`docs/library/<namespace>/machines/machine.<name>@<major>.md`), or null until complete |
| `representation` | Declared machine representation identifier (for example `aggregate_cycle`) |
| `runnable` | Always `true`; illustration-only declarations without runnable engine builders are refused |
| `models` | Non-empty list of active model IDs from `model_table.MODELS` that execute the machine |
| `host` | Host placement object (`kind`, `location`, `ends`) |
| `bound_pieces` | Non-empty list of bound engine piece objects (`id`, `piece`, `role`, `required`, `summary`) |
| `models_explicitly` | Non-empty list of physical/accounting aspects modeled explicitly |
| `omits` | Non-empty list of aspects explicitly omitted by this machine declaration |
| `identity` | Biological identity object (`canonical_name`, `complex_class`, `ec_number`, `go_complex_id`, `subunit_architecture`, `preparations`) |
| `kernels` | Runnable builder kernel records (`build_transporter` and `build_world_definition`), each a kernel object |
| `provenance` | Provenance object (`tag`, `citation`, `source`) |
| `test` | Test path or test ID checking the machine, or null |
| `standing` | Standing entry (`status`, `status_source`, `scope`, optional `records`) copied from `standing.json["machines"]`, or null when absent |

### Machine host keys

| Key | What it holds |
| --- | --- |
| `kind` | Registered host kind ID (must also appear in `bound_pieces`) |
| `location` | Spatial/topological host location identifier (for example `membrane_patch`) |
| `ends` | Mapping of host end labels (for example `N`, `P`) to biological compartment descriptions |

### Machine bound-piece keys

| Key | What it holds |
| --- | --- |
| `id` | Registered piece ID (`law`, `kind`, or `operator`) |
| `piece` | Registry section of the bound piece (`law`, `kind`, or `operator`) |
| `role` | Role this piece plays in the machine |
| `required` | Whether this piece is required (`true`) or optional (`false`) |
| `summary` | Concise summary of how the machine uses this piece |

### Machine identity keys

| Key | What it holds |
| --- | --- |
| `canonical_name` | Standard biochemical name of the molecular complex |
| `complex_class` | Lowercase complex family identifier |
| `ec_number` | Enzyme Commission number (or applicable classifier) |
| `go_complex_id` | Gene Ontology cellular-component complex identifier |
| `subunit_architecture` | Mapping of structural sectors to subunit composition descriptions |
| `preparations` | List of cited biological reference preparation objects |

### Machine preparation keys

| Key | What it holds |
| --- | --- |
| `preparation_id` | Lowercase identifier for the reference preparation |
| `organism` | Organism name |
| `taxon_id` | Positive NCBI Taxonomy integer ID |
| `compartment` | Membrane or compartment where the preparation operates |
| `c_ring_subunits` | Positive integer count of rotor/c-ring subunits, or null for non-rotary machines |
| `stoichiometry` | Non-empty mapping of stoichiometric count names to positive exact integers |
| `parameter_status` | Honesty stamp: `stoichiometry_only` or `calibrated_kinetics` |
| `citation` | Literature citation string |
| `doi` | Digital Object Identifier (without `https://doi.org/`) |
| `notes` | Additional experimental/structural context notes |

## The version rule

Any change to the keys, or to what a key means, takes a new major of `kind`. A reader checks
`kind` and refuses a major it does not know.
- `cells.declarations@3` (25 November 2026) has every key of `@2` but `legacy`, a list of model IDs
  that the static model table did not hold. It covers the ID move too (D345, D371): the move
  amends how the ID rule spells an ID, and no key changes its meaning. So a reader compares whole
  IDs, by the ID rule, and takes neither an ID's number of parts nor its spelling as fixed.
- `cells.declarations@2` (17 November 2026) added `doc`, `module_path`, `line`, `declared_host`,
  `models` and `not_extracted`. `cells.declarations@1` (seam F, the same day) gave each read as a
  bare name, each kernel as a bare `module.qualname`, and citations without `works`.
