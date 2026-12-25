# Declared Runnable Molecular Machines (O2): Design Note

Date: 2026-12-25 (UTC)
Status: **Landed on main (O2 infra & `cells.machine.atp_synthase@1`: D538 `a4d36358a`, Lean review fixes D539 `032b84836`, Lean proofs D541 `4679e4c79`, Viz head 23 `64fe36755`; 2nd declared machine `cells.machine.bacterial_flagellar_motor@1`, ATP synthase default pH unification, hardened manifest validation & atomic publish: D547 `f3d118f22`, Viz head 26 `a8b5d6087`; deterministic GPU FP64 admission of bound rotary/buffered pieces under `--xla_gpu_deterministic_ops=true`: D550 `8e56b0419`; 3rd declared machine `cells.machine.quinol_oxidase@1` implemented on CPU with zero O2 infra edits); no pre-registered biological comparison yet**
Engine models exercised: `cells.model.resolved_pump_tissue@3` and `cells.model.resolved_pump_composite@1` (default vesicle builders emit `backend="cpu"` FP64; bound rotary/buffered pieces of `cells.machine.bacterial_flagellar_motor@1` also admit `backend="gpu"` FP64 under unambiguous `XLA_FLAGS="--xla_gpu_deterministic_ops=true"` per D550; zero traced JAX kernel edits in O2).

---

## 1. Purpose and Scope

`docs/MOLECULAR_MACHINES_DESIGN.md` (§4–5) established that engine laws name general physical
mechanisms rather than proteins, so a biological molecular machine is a declared entity that binds
registered laws, kinds, and models while stating explicitly what it includes and omits.

O2 delivers the general machine declaration infrastructure and the first declared runnable
molecular machine, `cells.machine.atp_synthase@1`, so a single real machine can be traced
end-to-end across:
1. conserved runnable Cells engine simulations (`cells.model.resolved_pump_tissue@3` and
   `cells.model.resolved_pump_composite@1` via `cells.kind.transporter@1` and
   `cells.cycle.proton_coupled_multi_atp_synthase@1` /
   `cells.cycle.proton_coupled_atp_synthase_stoichiometric@1`);
2. its neutral registry declaration (`src/cells/registry/machines.py`,
   `src/cells/machines/atp_synthase.py`);
3. its biological identity and cited reference preparations (`stoichiometry_only`);
4. its single-source standing record (`docs/library/standing.json`), companion manifest
   (`cells.machines_manifest@1`), and human-readable library page
   (`docs/library/cells/machines/machine.atp_synthase@1.md`);
5. Lean claims through its bound piece IDs (`cells.cycle.proton_coupled_multi_atp_synthase@1`,
   `cells.cycle.proton_coupled_atp_synthase_stoichiometric@1`,
   `cells.cycle.proton_coupled_atp_synthesis_cycle@1`).

Zero traced JAX kernels are modified, so existing `crossrev` and `G1` runs remain bitwise identical.

---

## 2. Architecture and Contracts

### 2.1 ID Grammar and Static Homes

- `src/cells/registry/ids.py` adds `"machine"` to `FIXED_FAMILIES`, making
  `cells.machine.<name>@<major>` a first-class reserved-namespace piece family under D345/D371.
- `src/cells/registry/model_table.py` declares static
  `MACHINE_HOMES = ("cells.machines.atp_synthase", "cells.machines.bacterial_flagellar_motor", "cells.machines.quinol_oxidase")`.
- `tests/unit/test_model_table.py` enforces that every module under `src/cells/` declaring an
  inert `MACHINE = MachineDeclaration(...)` or registering on `machines.BUILTIN` appears in
  `MACHINE_HOMES`, guaranteeing import-order-independent manifest output.

### 2.2 General Machine Registry (`src/cells/registry/machines.py`)

`src/cells/registry/machines.py` is completely neutral (zero ATP-synthase names or constants) and
defines five core constructs:
- `BoundPiece(id, role, required, summary)`: references a live registered law, kind, or operator.
- `BiologicalPreparation(...)`: records organism, NCBI taxon ID, compartment, optional structural
  c-ring subunit count (`int | None = None`, leaving non-rotary machines unconstrained), positive
  integer stoichiometry mapping, `parameter_status`, citation, DOI, and notes. `parameter_status`
  is restricted strictly to `("stoichiometry_only", "calibrated_kinetics")`.
- `BiologicalIdentity(...)`: minimal biological identity record (canonical name, complex class,
  EC number, GO complex ID, subunit architecture, and preparations) with zero viewer coupling.
- `MachineDeclaration(...)`: binds `machine_id`, `representation`, `models`, `host_kind`,
  `host_location`, `host_ends`, `bound_pieces`, `models_explicitly`, `omits`, `identity`,
  `build_transporter`, `build_world_definition`, `provenance`, `source`, and `test`.
- `MachineRegistry`: `BUILTIN`, `active()`, `scope()`, `extended()`, `register()`, `lookup()`,
  `get()`, `machines()`, lazily loading `law_registry.active()`, `kind_registry.active()`, and
  `operator_registry.active()` before importing `model_table.MACHINE_HOMES`.

**Fail-closed structural refusals:**
- **No illustration-only machines:** both `build_transporter` and `build_world_definition` must be
  callable. Declarations without live runnable builders are refused at registration.
- **Mandatory explicit omissions:** `omits` must be a non-empty tuple of distinct non-empty strings.
- **Closed live references:** every bound piece ID must exist in active law, kind, or operator
  registries; `host_kind` must exist in `kind_registry` and appear among `bound_pieces`; every
  model ID must exist in `model_table.MODELS`.

### 2.3 Companion Manifest (`cells.machines_manifest@1`) and Zero Schema Breakage

Both existing emitted manifests keep 100% identical top-level keys and formats:
- `cells.declarations@3` (`declarations.manifest()`): unchanged (`TOP_KEYS`, `PIECE_KEYS`,
  `MODEL_KEYS`, `law`/`kind`/`operator` pieces only).
- `cells.standing_manifest@1` (`declarations.standing_manifest()`): unchanged
  (`STANDING_MANIFEST_TOP_KEYS`, `pieces` and `models` only), so `visualizer/tools/extract_laws.py`
  emits zero warnings or failures.

`python -m cells declarations --out FILE [--standing-out STANDING] [--machines-out MACHINES]`
publishes the companion `cells.machines_manifest@1` atomically in the same step, sharing exact
`revision`, `dirty`, and `origin`. Every key table is documented in
`docs/library/DECLARATIONS_FORMAT.md` and enforced in both directions by
`scripts/library_pages.py` C5.

### 2.4 Biological Identity Honesty Boundaries

All four reference preparations attached to `cells.machine.atp_synthase@1` (`yeast_mito_c10`,
`bacillus_ps3_c10`, `bovine_mito_c8`, `spinach_chloroplast_c14`) carry
`parameter_status="stoichiometry_only"`. Only the structural integer `(n_H, n_ATP)` coupling gear
is taken from the cited structural/experimental studies (Petersen et al. 2012, Soga et al. 2017,
Watt et al. 2010, Steigmiller et al. 2008). Kinetic prefactors (`affinity_share`, `K_ADP_mM`,
`K_Pi_mM`, `rate_constant`, `abundance`) are explicit model/user parameters, and all standard
chemical potentials come exclusively from `cells.registry.species_registry`.

---

## 3. Scaling Cost Accounting

| Deliverable | Files touched / added | Line volume (approx.) | Registry, manifest, or page-tool code edits |
| --- | --- | --- | --- |
| **O2 infrastructure (one-time)** | 6 files (`ids.py`, `machines.py`, `declarations.py`, `library_pages.py`, `DECLARATIONS_FORMAT.md`, `O2_DECLARED_MACHINES_DESIGN.md`) | ~1,300 lines (neutral registry, companion manifest, C5 format tables, machine page renderer, design note) | One-time setup |
| **1st machine (`cells.machine.atp_synthase@1`)** | 7 files (`model_table.py`, `machines/__init__.py`, `machines/atp_synthase.py`, `standing.json`, `machine.atp_synthase@1.md`, `README.md`, `GLOSSARY.md`) + 4 test files (`test_atp_synthase_machine.py`, `test_declarations.py`, `test_library_pages.py`, `test_model_table.py`) | ~1,180 lines machine + docs, ~760 lines tests (17 files total across O2 + 1st machine) | **0** extra infrastructure changes beyond O2 |
| **2nd machine (`cells.machine.bacterial_flagellar_motor@1`, empirically verified)** | **4 hand-edited machine/docs files:** (1) `src/cells/machines/bacterial_flagellar_motor.py`, (2) 1 line in `model_table.MACHINE_HOMES`, (3) 1 standing row in `docs/library/standing.json`, (4) `docs/library/cells/machines/machine.bacterial_flagellar_motor@1.md` (+ `--write` auto-refreshed `README.md`/`GLOSSARY.md` & 1 unit/compiled test `tests/unit/test_bacterial_flagellar_motor_machine.py`) | 1,283 lines machine + 201 lines page + 688 lines tests (2,172 lines total) | **0 edits** to `ids.py`, `machines.py`, `declarations.py`, `library_pages.py`, or `DECLARATIONS_FORMAT.md`, and **0 schema bumps** to `cells.declarations@3`, `cells.standing_manifest@1`, or `cells.machines_manifest@1` |
| **3rd machine (`cells.machine.quinol_oxidase@1`, empirically verified)** | **4 hand-edited machine/docs files:** (1) `src/cells/machines/quinol_oxidase.py`, (2) 1 line in `model_table.MACHINE_HOMES`, (3) 1 standing row in `docs/library/standing.json`, (4) `docs/library/cells/machines/machine.quinol_oxidase@1.md` (+ `--write` auto-refreshed `README.md`/`GLOSSARY.md` & 1 unit/compiled test `tests/unit/test_quinol_oxidase_machine.py`) | 1,340 lines machine + 209 lines page + 688 lines tests (2,237 lines total) | **0 edits** to `ids.py`, `machines.py`, `declarations.py`, `library_pages.py`, or `DECLARATIONS_FORMAT.md`, **0 edits** to engine laws/kinds/models/numerics, and **0 schema bumps** |

---

## Standing record

Single-source standing for declared molecular machines lives in `docs/library/standing.json`
(`cells.standing@1`, optional top-level key `"machines"`), validated against active registered
machines (`declarations.validate_standing`), copied into `cells.machines_manifest@1`, and rendered
verbatim into machine library pages and `docs/library/README.md`.

### `cells.machine.atp_synthase@1`

- **Status:** `landed` (within stated scope; no pre-registered biological comparison yet).
- **Bound qualified/landed engine pieces:**
  - `cells.cycle.proton_coupled_multi_atp_synthase@1` (`primary_catalytic_cycle`, required; D493)
  - `cells.cycle.proton_coupled_atp_synthase_stoichiometric@1` (`single_atp_catalytic_cycle`, optional; D488)
  - `cells.cycle.proton_coupled_atp_synthesis_cycle@1` (`paused_mito_aggregate_cycle`, optional; D268 paused)
  - `cells.binding.rapid_binding@1` (`proton_and_ligand_speciation_read`, optional)
  - `cells.kind.transporter@1` (`membrane_cycle_host`, required)
  - `cells.kind.rapid_proton_buffer@1` (`proton_buffer_composition`, optional)
- **Verified capabilities on CPU:** runnable conserved single-vesicle worlds on both
  `cells.model.resolved_pump_tissue@3` and `cells.model.resolved_pump_composite@1` (with optional
  `cells.kind.rapid_proton_buffer@1`, held unit-activity water or finite water, `row_checks="device"`,
  FR-50 one-way records, checkpoint restart parity, exact `1 M <-> 1 mM` standard-state invariance,
  and exact analytical `thermodynamic_stall_potential_V` / `thermodynamic_stall_delta_ph` zeros and
  Petersen 2012 / Soga 2017 gear stall shifts).
- **Explicit omissions:** rotor shaft inertia, uncoupled proton slip, explicit mechanical
  torque/angle state, subunit assembly from polypeptides, enzyme-specific elementary kinetics, and
  3D spatial placement within the membrane.

### `cells.machine.bacterial_flagellar_motor@1`

- **Status:** `landed` (within stated scope; no pre-registered biological comparison yet).
- **Bound qualified/landed engine pieces (all 5 runnable through the machine's builders; 0 refused):**
  - `cells.cycle.ion_rotary_step@1` (`primary_rotary_step_law`, required; qualified under `rotary-load-v3`, D463)
  - `cells.cycle.ion_rotary_serial@1` (`serial_rotary_motor_law`, optional; landed D481)
  - `cells.kind.transporter@1` (`membrane_cycle_host`, required)
  - `cells.binding.rapid_binding@1` (`proton_and_ligand_speciation_read`, optional)
  - `cells.kind.rapid_proton_buffer@1` (`proton_buffer_composition`, optional)
- **Verified capabilities on CPU & deterministic GPU (D547, D550):** runnable conserved
  single-vesicle worlds on both `cells.model.resolved_pump_tissue@3` and
  `cells.model.resolved_pump_composite@1` across both `H+` (unbuffered and buffered via
  `rapid_binding@1` / `rapid_proton_buffer@1`) and `Na+` driving, 4 `stoichiometry_only` biological
  reference preparations (*Salmonella enterica* C34 `H+`, *Campylobacter jejuni* C38 `H+`,
  *Vibrio alginolyticus* C34 `Na+`, *Escherichia coli* single-stator 26-step `Na+` chimera),
  scheduled rotational sense (`direction` in `{+1, -1}`), exact analytical
  `thermodynamic_stall_torque_pN_nm` and `thermodynamic_stall_potential_V` inverses, forward
  driving, exact stall (`J = 0`, `omega = 0`, `tau_u = -tau_ext`), mechanical-work-driven reverse
  ion pumping against the gradient, FR-50 one-way records, FR-72 trapezoid heat,
  `row_checks="device"`, and bitwise checkpoint restart parity on CPU (D547; the convenience
  builder `build_motor_vesicle_definition` emits `"backend": "cpu"` by default). Under D550
  (`8e56b0419`), its bound rotary laws (`ion_rotary_step@1`, `ion_rotary_serial@1`),
  `transporter@1` rotor extensions (coupled rotors, scheduled direction/drag/resistance controls,
  `serial_loaded`, and buffered proton rows), and rapid proton buffer closures also admit
  `backend="gpu"` FP64 strictly when `XLA_FLAGS` unambiguously sets
  `--xla_gpu_deterministic_ops=true` (refused without the flag and beside `execution.projective`;
  verified `< 1e-12` vs CPU FP64 on live NVIDIA L4 GPU).
- **Explicit omissions:** rotor inertia, uncoupled ion slip, stochastic single-stator stepping,
  angle-dependent torque ripple, load-dependent stator recruitment/remodeling, chemotaxis CheY-P
  switching kinetics, 3D flagellar filament hydrodynamics, and subunit assembly from polypeptides.

### `cells.machine.quinol_oxidase@1`

- **Status:** `landed` (within stated scope; no pre-registered biological comparison yet).
- **Bound landed engine pieces (all 4 runnable through the machine's builders; 0 refused):**
  - `cells.cycle.quinol_oxygen_proton_cycle@1` (`primary_respiratory_cycle`, required; landed D488)
  - `cells.kind.transporter@1` (`membrane_cycle_host`, required)
  - `cells.binding.rapid_binding@1` (`proton_and_ligand_speciation_read`, optional)
  - `cells.kind.rapid_proton_buffer@1` (`proton_buffer_composition`, optional)
- **Verified capabilities on CPU:** runnable conserved single-vesicle worlds on both
  `cells.model.resolved_pump_tissue@3` and `cells.model.resolved_pump_composite@1` across all 4
  `stoichiometry_only` biological reference preparations (*Escherichia coli* cytochrome $bo_3$
  `n_H=8`, *Escherichia coli* cytochrome $bd$-I `n_H=4`, *Mycobacterium tuberculosis* cytochrome
  $bd$ `n_H=4`, *Trypanosoma brucei* alternative oxidase `n_H=0`) and custom integer `n_H` in
  `0..12`, conserved quinone moiety (`Q + QH2 = const`), default `BEARD_2005` ubiquinol/$\text{O}_2$
  potentials with explicit `potentials` override (e.g. menaquinol), exact `1 M <-> 1 mM`
  standard-state invariance, exact zero-parameter `thermodynamic_stall_potential_V`,
  `thermodynamic_stall_delta_ph` (failing closed on electroneutral `n_H=0`), and
  `thermodynamic_stall_quinone_ratio` (valid for all `n_H` including `n_H=0` AOX), forward
  respiration (`bo3`/`bd` hyperpolarizing, `AOX` strictly electroneutral $\Delta\psi = 0$), exact
  stall, reverse regime, optional rapid proton buffering (`cells.binding.rapid_binding@1` for all
  `n_H` and `cells.kind.rapid_proton_buffer@1` for `n_H=0`), optional held $\text{O}_2$, FR-50
  one-way records, FR-72
  trapezoid heat, `row_checks="device"`, and bitwise checkpoint restart parity on CPU (default
  vesicle builder emits `"backend": "cpu"`).
- **Explicit omissions:** single-electron semiquinone and heme catalytic intermediates, reactive
  oxygen and peroxide side reactions, uncoupled proton slip, intramembrane $\text{O}_2$ channel
  diffusion limitation, menaquinol-specific standard potentials in the default `BEARD_2005` set,
  enzyme-specific calibrated kinetics, subunit assembly from polypeptides, and 3D spatial placement
  within the membrane.
