# Roadmap

Last updated: **2026-12-16 (post-D520)** (direction reviewed **2026-10-28**; active order adopted **2026-11-30**, [D454](DECISIONS.md)). This document defines priorities and completion
criteria. [Progress](../PROGRESS.md) owns current status, active runs and results;
[Current plan](CURRENT_PLAN.md) owns the active execution order; [Feature requests](FEATURE_REQUESTS.md) tracks per-feature status; and
[BETSE coverage](BETSE_CAPABILITY_ROADMAP.md) records the mechanism-level gaps.
The [earlier roadmap](history/ROADMAP_BEFORE_2026-10-11.md) retains the original
build sequence and its historical status statements.

On the molecular side, Cells skips protein folding itself. It aims to simulate
gene regulation beneath folding, and above it the assembly of proteins into
complexes and machines (from protein cages toward structures such as the
proteasome and larger) and their use in physiology ([D140](history/DECISIONS_D001_D400.md)).
Cells' wider target is integrated cell physiology, molecular assembly, tissues
and organs for testing the Plastic Heredity and *How Patterns Return* ideas. The
[calibration plan](SCIENTIFIC_BASIS.md#calibration-across-the-cells-stack) combines
model references with measured molecular, cellular, anatomical and functional
evidence. Source-model comparisons support that programme one layer at a time.

Within that scope, **feature parity with the scientific simulation capabilities
of both BETSE and BITSEY** is a verification target, assessed against pinned
source versions. BITSEY is a
[simplified BETSE-derived simulator](SCIENTIFIC_BASIS.md#betse-and-bitsey-as-complementary-references)
with its own implementation; agreement with one does not establish agreement
with the other. Track their coverage separately, including coupled behaviour,
preparation, interventions, numerical clocks and complete state. Each supported
Cells model needs its own CPU/GPU evidence before GPU parity is claimed.

## Current development priorities

**Current order, adopted 30 November 2026 (D454):** [CURRENT_PLAN.md](CURRENT_PLAN.md) (superseding the 12 November D145 gate sequence, archived in [CURRENT_PLAN_BEFORE_2026-11-30.md](history/CURRENT_PLAN_BEFORE_2026-11-30.md)). Active science (**B1–B3**) and engineering/hygiene (**A1–A4**) proceed in parallel. The longer-term priorities below keep their content.

**Platform baseline snapshot (2026-12-16, post-D520):**
- **Parallel tracks & scaling (`A1–A4`, `B1–B3`, D454–D482):** engineering tracks `A1–A4`, `B1` (`rotary-load-v3` FR-61/FR-62 passed, D463; failed `v1`/`v2` preserved), `B2` (FR-59 Q2(a) Landing 2, D457), profiling-led scaling Ranks #1–#3 (FR-43 sparse reactions `a940280c8` D466, `vector_windows` preflight `545797142` D467 & `SharedLeaf` `b9484bc7e` D469, FR-17 sparse Cholesky `int32` + `<= 3`-band slimming `606aae27b` D476), binary `TwoSum` tree compensated `total` ledger (`fc2b5d7b9` D478), executable Static LoD pair `cells.operator_representation.site_uptake_saturable_sink@1` (`7253576e5`/`e88d96a29`, D462/D464), and NVIDIA L4 GPU device row checks & composite `vector_windows` (`1e475e0b2`, D482 — strictly when `XLA_FLAGS` sets `--xla_gpu_deterministic_ops=true`; unqualified GPU paths stay refused) are on `main`.
- **Wave 2 bioenergetics, 3D continuum exchange, live motor/field control & growth/division composition (`FR-65`, `FR-68`, `FR-71–FR-91`, D472–D518):** FR-68 thermodynamic provenance & exact rational Farkas simplex joint-feasibility (`e730ade68` D488, `2fb72899c` D493), FR-71–FR-83 & **FR-86** (`ed8c46b46` D493) bioenergetic cycles, buffered held-bath thermodynamics & coupled rotors, **FR-85** scheduled rotor direction/drag/coupled SPD resistance (`c2ebd3258` D490), **FR-84 Phases 1, 2a, 2b, 2c & 2d** conservative moving-cell ↔ 3D continuum field exchange (`cells.operator.continuum_field_exchange@1`: `2730fb2f3` D491 / hardened `d8d1a717b` D493, `d3339c177` D494, `20f074ad2` D496, `f0ad458b4` D497, **Phase 2d increment-form 3D grid storage** `851c4feb9` D502 lifting the `55,000 mM Water` 1-ULP ceiling, and D509/D517 hardening `434ed804d`/`479560c5a`; buffered `finite_reservoir`, multi-port buffered cells, divergence-free advection & Phase C remain deferred), **FR-87** & **FR-88** compile-once live motor & closed-loop moving-port/propulsion control (`cells.execution.live_session.LiveMotorSession`: `405f0a28e` D495, `0e8d3a4eb` D497, hardened in D510 `cc39c7353` & D517 `7568d918b`), **FR-89** reversible saturable/allosteric/affinity-share passive intracellular metabolic networks (`e4b1ed8a3` D497 + D499 float64 overflow/XLA FTZ repair `2fa76c45e` + D504 Bug #1 unused passive-exponential guard `036747b85` + D512 nonnegative mixed heat/underflow/equilibrium AD `588d11c36` + D518 subnormal-safe suffix-guarded log-space `_safe_scale_product` `3532e7b21`), **FR-65 / FR-73 Phases A0 & A2** (`e0366122e` D502: grounded-finite & $O(N)$ diagonal multi-gauge field refresh, arbitrary-$\sigma > 0$ `src/cells/numerics/buffered_volume_gauge.py`, dynamic `view.membrane_area` & `buffered_osmolarity` on `cells.operator.ideal_osmosis_linear_compliance_water@1`), **Phase A1 `cells.operator.cell_growth@1`** (`065a51bc6` D503 + D505 1-ULP voxel-cap fix `468b1915d` + D509 standalone runtime dilute-volume cap & Lean shared-voxel `order` invariance `434ed804d` + D510 Tirado/Stokes drag & realized-schedule checks `cc39c7353`), **Phase B1 `cells.operator.moving_slot_division@1`** (`91414880c` D509 + empty-population guard `46ea58787` D513 + D517 canonical inheritance/template/rod-floor hardening `a3e7f1623`), **Phase B2 `LiveMotorSession` online moving-slot division & `cells.relations@2` live lineage** (`b95005ded` D513 + D517 chronological propulsion/per-division work invariance `7568d918b`), **FR-90** (`0e567014f` D505 + D512 `588d11c36`: `cells.operator.local_species_reactions@1` + equal-volume symmetric `cells.operator.isopotential_partition@1`), and **FR-91** (`3874113c8` D502: events-only equal-volume `cells.operator.liquid_routing@1` replacement beside outward-patch neutral-ligand `cells.operator.site_occupancy@1` internalisation) are all on `main` — closing **18/18** 15 Dec external review findings (D509–D512) and **10/10** 16 Dec follow-up review findings (D517–D519).
- **Item 5 strictly 0-ULP CPU overhead speedups & host/gate hygiene (`3e065a73f`, `15075d163` D498; `846d84d1a` D507; `5309880ae` D508; `6c6c381ca` D510; `709a7b681` D515; `479560c5a` D517):** Phase 1 (`#1, #2, #4, #5, #6, #7`) and Phase 2 (`#3, #8, #9, #10`) cut warm host/bookkeeping overhead (warm G1 `270 s → 160 s`, deferred host history `617–1,045×`, vectorized `EventGrid` `31–38×`, warm window prep `10–20×`) at strict `0-ULP` parity, hardened with `_STRUCTURE_CACHE` monkeypatch guard (`846d84d1a`), `EventGrid` departing-occupant lookup, `max_bytes` / gather-first $O(\text{window})$ schedule & chunked buffered bath closure memory (`6c6c381ca`, `479560c5a`), frozen host transporter arrays & $O(1)$ `dl_iterate_phdr` OpenBLAS detection (`6c6c381ca`), and `strace`-aware nightly `CAP=600`/`300` + Tier-3 balancing (`5309880ae`, `709a7b681`).
- **Spatial Replay v2 revision `2.0`, 3D continuum exporter, Engine O1 standing & `visualizer` heads 2–9 (`da7a19d4f` D499, `1088dbab1`/`cbc5b97e5` D500, `ce46d7fde` D501, `d87680e85` D503, `500012722` D506, `434ed804d` D509, `383585ebf` D511, `46ea58787` D513, `4493a4fe4` D514, `479560c5a` D517, `381c0cbcd`/`00120e7ec` D519):** `@3`, `schema_version 3.0.0`, recorder `0.4.0` (refusing `@2` packages), comparisons, 3D rule & grid fields up to `4 GiB`, populations, exchanges, body models, modelled parts, opening presentation hints, `ID_LIMIT = 256` & hostile-input bounds, Milestone 0 frozen-snapshot recording (`ec30e32a2`), pure-host zero-JAX 3D continuum replay exporter (`src/cells/records/continuum_replay.py` + `validation/spatial_replay/wave2_coupled_swimmers.py`, `cbc5b97e5` D500, increment-mode parity `851c4feb9` D502, live growth volumes `434ed804d` D509, canonical `lifetimes@1` & dormant buffered-port masking `479560c5a` D517, `RLIMIT_CPU` bound `46ea58787` D513), public frozen-snapshot Demo A package `visualizer/tests/engine-packages/coupled-bioenergetic-swimmers/` (`d87680e85` D503), `visualizer` heads 2–9 (`1088dbab1`, `ce46d7fde`, `500012722`, `383585ebf` D511 [Findings 16–18, cached Eaten scales, self-contained view links], `4493a4fe4` D514 [Engine map refreshed at `33a36e88a`: `355/355` files, `120` pieces incl. `cells.operator.moving_slot_division@1`, `171` Lean claims, `buffered_volume_gauge.py` numerics part], `381c0cbcd` D519 [Engine map refreshed at `80b91d5ee`, Finding 9 Eaten over-budget fix]; public site live at tag `viewer-v61` on `80b91d5ee`), **Engine O1 single standing record & manifest** (`00120e7ec` D519: `docs/library/standing.json` `cells.standing@1` outside `src/cells/` with `15` seeded pieces + `2` core models + `105` legacy unstated = `120/120`, `cells.declarations@3` `status`/`status_source`, `--standing-out` `cells.standing_manifest@1`, and scoped `scripts/library_pages.py` rendering across `25` pages, `0` findings), and automated `60/60` cross-language Node parity in `gate.sh` (D492/D499).
- **Lean 4.19 formal coverage (`67780b509` D501, `1be032002` D506, `aaf0f2a97` D516, `4cf9106d2` D520):** **`183`** verified claims (`177` numerical checked / `6` failed; `66/183` paired with wet-lab evidence across `97` comparisons; **`75/75` standalone laws & `39/39` operators — 100% coverage**, covering D508–D513 replays, `cells.operator.moving_slot_division@1` charge/work `16/16`, and MT-1b G5 mitochondrial charge balances), plus Lean O1 clean registry revision provenance (`revision`/`dirty` in `lean/registry.json`) and content-based inventory comparison (`4cf9106d2` D520).

**BETSE parity first, then JUPITER (from 8 November 2026).** The immediate goal
is BETSE parity of the Cells engine, tested on CPU and the local L4: Cells-engine
runs compared against output from plain, unmodified BETSE. Parity starts with
BETSE's default world and extends one mechanism family at a time, with
deliberate physics differences and excluded mechanisms stated. Each family that
passes is also run on the L4. The JUPITER allocation is 10,000 GH200 GPU-hours
over about three months; its production design is deferred until parity is
established. BETSE is a reference only (see `AGENTS.md`). The re-hosted native
BETSE demonstration (30 October to 8 November) is superseded. Status is in
[Progress](../PROGRESS.md).

The longer-term user priority is **BETSE scientific compatibility before moving
Cells production runs to Jupiter**, with CPU development and validation first.
The milestone below is an evidence gate; an allocation start date does not
make unfinished mechanisms compatible.

1. Extend the verified simulation stack: compose membrane transport, junctions,
   spatial fields, compartments and chemistry with explicit ownership and
   independent references. Complete shared configuration, checkpoint and ensemble
   support for each new component before treating it as a usable model family.
2. Use BETSE to calibrate and verify the bioelectric layer within the larger
   Cells simulations. Broaden comparisons of named mechanisms and their
   combinations within declared physical and numerical regimes; retain
   source-specific clock semantics separately from physical-time models.
3. Use BITSEY as the regulatory/ionic reference and reproduce the cellular
   state-writing, transmission, revision and replacement experiments in
   *How Patterns Return*. Start with the corrected-clock lineage
   assays below, alongside continuing BETSE work.
4. Develop assembly coupling as an explicit model hypothesis. Keep finite protein
   material and ionic inventories distinct; use intervention and conservation
   checks before adding feedback from calcium, energy or neighbouring cells.
5. Build features with short CPU checks first, retaining independent references,
   conservation checks and failed evidence. Batch later GPU qualification across
   compatible features and pack independent worlds within each device. Use
   measured runtimes to balance arms across the four-GPU Jupiter node and later
   up to sixteen GPUs, preserving each case's identity and tolerances. Track both
   GPU-busy and SM-active, with useful work and allocation cost as the objective.
   New GPU rounds are deferred while the next mechanisms are implemented;
   CPU implementation and GPU qualification remain separate coverage claims.
   Validation duration follows the claimed behavior: component-stage checks do
   not establish coupled relaxation or long-time stability. Retain sufficient
   settling time, intervention/recovery intervals, independent references and
   refinement; launch longer necessary checks detached rather than shortening
   their scientific scope to meet a runtime target.
6. **Defer further two-task/channel-compensation research until more of the
   simulator is built and verified.** Preserve the existing experiments and
   the [Hazan and Levin review](PAPER_REVIEW_CHANNEL_COMPENSATION.md) for a later
   [bounded functional-recovery experiment](EXPERIMENTS.md#functional-recovery-through-channel-compensation):
   hold an impaired mechanism fixed, search other permitted controls, and test
   recovery across held-out challenges and parameter uncertainty. A reference
   must first demonstrate the function being restored. The review's GPU
   benchmarking, intervention and licensing caveats remain implementation inputs.
   Revisit its scope after additional platform capabilities are verified;
   do not automatically extend the search or launch confirmation runs.
7. **Cell division (high priority, D141; prescribed S2–S5a, FR-73 `09a34f2e1`, FR-65/FR-73 Phases A0/A2 `e0366122e`, A1 `cells.operator.cell_growth@1` `065a51bc6`/`468b1915d`, B1 `cells.operator.moving_slot_division@1` `91414880c`, B2 online division `b95005ded`, FR-90 `0e567014f`, and D517 hardening landed; Xenopus lane paused per D452).** Division as an engine operation
   (partition with closed ledgers, new membrane and contacts, lineage), then Xenopus
   early cleavage and the C. elegans early embryo, adding the physiology each needs.
   See the [cell-division plan](CELL_DIVISION_PLAN.md) and
   [growth and division beside moving fields](GROWTH_DIVISION_MOVING_FIELD_DESIGN.md).
   FR-65/FR-73 **Phases A0 & A2** (`e0366122e` D502: grounded-finite & $O(N)$ diagonal
   field refresh, `src/cells/numerics/buffered_volume_gauge.py`, dynamic `view.membrane_area` &
   `buffered_osmolarity` water), **Phase A1 `cells.operator.cell_growth@1`**
   (`065a51bc6` D503 + 1-ULP voxel-cap fix `468b1915d` D505 + standalone runtime dilute-volume
   cap & Lean shared-voxel `order` invariance `434ed804d` D509, with `LiveMotorSession`
   online growth & Tirado/Stokes `spherocylinder_grand_resistance` drag scaling hardened in
   `cc39c7353` D510), **FR-90** (`0e567014f` D505 + D512 `588d11c36`:
   `cells.operator.local_species_reactions@1` beside equal-volume symmetric
   `cells.operator.isopotential_partition@1`), **Phase B1 `cells.operator.moving_slot_division@1`**
   (`91414880c` D509 + empty-population guard `46ea58787` D513: static-shape Option-2 monotonic
   dormant-slot awakening conserving volume, membrane, solutes, two-plate charge `Q_c + Q_o = 0`,
   and rotors across `"total"` & `"increment"` 3D continuum fields, Lean `16/16` charge/work
   verified at `aaf0f2a97` D516), **Phase B2 `LiveMotorSession` online division &
   `cells.relations@2` live lineage** (`b95005ded` D513: compile-once `divide_cell` /
   `evaluate_division_triggers` / `advance_to(..., auto_trigger=True)`, CoM-preserving daughter
   port displacement, dynamic `GrandResistanceCoupling` expansion, `slots_exhausted` handling,
   and 0-ULP replay/snapshot parity), and **D517 follow-up review hardening** (`a3e7f1623`,
   `7568d918b`, `479560c5a`: canonical patch/entity inheritance correspondence, strict
   dormant-slot template validation, `4*eps`-aligned rod sphere-minimum floor across
   static/NumPy/JAX/live guards, chronological multi-interval propulsion integration,
   bit-for-bit per-division work invariance across call stops/restarts, and canonical
   `lifetimes@1` / dormant buffered-port masking in `src/cells/records/continuum_replay.py`)
   have all landed on `main` ([CURRENT_PLAN.md](CURRENT_PLAN.md); standing recorded as
   `status: "landed"` in `docs/library/standing.json`, D519).
   These landed operators provide **prescribed continuous growth and single-event (scheduled
   or size-triggered) conserved division over fixed pre-allocated slots** (without cell death,
   intercellular junctions on dormant slots, mechanical septum contraction, or a pre-registered
   comparison yet); they remain explicitly separate from a **full endogenous cell-cycle and
   mitosis lifecycle** (checkpoints, DNA replication, chromosomes, spindle, kinetochores, and
   endogenous regulatory entry into division), which is in scope down the road under the
   endogenous lifecycle (user, 13 November 2026) with nothing built for it now.
8. **Protein identity and atlas data (path started).** A small curated catalogue gives
   each modelled channel, pump, transporter and junction channel a stable identity linked to
   UniProt, the Human Protein Atlas, PDB and Reactome, with assembly stoichiometry and
   parameter provenance. It is metadata and does not change the physics. See the
   [protein catalogue plan](PROTEIN_CATALOGUE_PLAN.md).
9. **Golgi apparatus and membrane trafficking (full ER–Golgi–vesicle pathway planned, not started; prescribed surface retrieval/recycling v1 landed as FR-2 `cells.operator.scheduled_membrane_trafficking@1`, D217).** Proteins
   made at the endoplasmic reticulum pass through the Golgi, where they are
   modified, sorted and packaged for the membrane or for secretion. In Cells this
   is the link between gene regulation and the membrane. The plan is a conserved
   trafficking pathway (ER, Golgi and vesicle pools with transit delays and
   sorting fractions) that delivers channels, pumps and connexins to the membrane
   and secretes signalling molecules such as morphogens. With it:
   - membrane abundances can change over time, which the bioelectric layer reads;
   - the junction-formation law used in cell replacement can draw on a real
     supply of connexins;
   - morphogen sources can come from secretion rather than being prescribed.

   Glycosylation chemistry and the Golgi's own structure are out of scope; the
   transport, sorting and timing are in scope. Per the engine-feature rule
   (D136), the literature step (transit times, sorting fractions, connexin
   assembly along the pathway) comes first, and the model would be an opt-in,
   versioned extension with conserved accounting.

The first [water/volume component](TISSUE_RETURN_CURRENT.md#osmotic-water-and-compliant-volumes)
couples conservative solvent transfer to passive ions in compliant compartments.
Its qualification is tracked in Progress. The version on the pump-and-channel
tissue, `cells.model.resolved_pump_water@1` and its volume-regulation extension `cells.model.resolved_pump_water@2`, was
qualified on 11 November 2026. Integration with calcium and assembly comes
before evolving geometry and fluid fields. Broader
biophysical mechanics, spatial redistribution and mitochondrial energy dynamics
still require additional laws and references; existing components provide
prerequisites rather than complete coverage.
Biological calibration needs measured inputs, uncertainty and independent
experimental evaluation in addition to numerical or source agreement.

For broader BETSE coverage, the engineering order and relative difficulty are:

| Remaining work | Relative difficulty | What makes it difficult |
| --- | --- | --- |
| Complete ordinary execution for new coupled components, then extend duration and timestep comparisons | Moderate | Preserve full state, native update order, intervention timing and conservation through every execution path |
| Additional channel, ligand, pump and transporter families | Moderate to high | Each law needs explicit units, parameter provenance and coupled reference cases; one representative channel does not cover a family |
| Varied tissue geometries, barriers, regional profiles, cutting and changing contacts | High | Boundaries and ownership change both field solutions and material accounting; spatial convergence needs independent evidence |
| Surface redistribution of channels and pumps | High | Move membrane-bound quantities conservatively while their distributions alter local transport and fields |
| Water, osmotic pressure, volume and flow | Very high | Water movement changes concentrations and geometry, which feed back into electrical and chemical dynamics |
| Deformation and electromechanics | Very high | Evolving geometry changes forces, capacitance and contacts together; stable integration and force/material balance must agree |
| Long-time behaviour of the complete coupled system | Very high | Individually checked components can produce new stiffness and feedback; both numerical convergence and suitable biological measurements are needed |

These are engineering judgments, not runtime or delivery estimates. The
[capability inventory](BETSE_CAPABILITY_ROADMAP.md) defines the remaining scope.
Mitochondrial energetics and assembly feedback also serve the wider Cells research
programme; their proposed scope should not be confused with a fully audited list
of mechanisms exercised by the pinned BETSE runtime. Jupiter execution remains a
separate qualification track.

## BETSE compatibility before Jupiter

Compatibility concerns the pinned BETSE v1.5.0 scientific runtime, not its GUI,
YAML syntax or serialized files. Use the [capability inventory](BETSE_CAPABILITY_ROADMAP.md)
to map each supported native mechanism and option to a Cells implementation,
source comparison and a coupled numerical test. Explicitly record unsupported
mechanisms and source defects; they cannot silently count as passing coverage.

The completion requirements are:

1. Finish the source inventory, including channel variants, ligand/network
   regulation, transporters, organelle branches and interventions. A complete
   subset such as Kv1 is not a complete simulator catalog.
2. Implement the missing reachable scientific mechanisms and compose them with
   the shared material, charge, energy and geometry owners. Fixed-geometry
   injury/resealing does not satisfy native cell removal and contact rebuilding.
3. Compare aligned native laws and representative coupled histories, retaining
   native initialization/update clocks and boundary conventions explicitly.
   Where Cells deliberately uses different physics, document that distinction
   and validate it independently rather than claiming source equivalence.
4. Demonstrate relevant intervention/recovery times, timestep and spatial
   convergence, conservation, complete observations/checkpoints and rejected
   invalid states. Short rate checks alone do not close a coupled capability.
5. Resolve or explicitly delimit source defects and loader-disabled features.
   Any narrower compatibility claim must state the excluded capabilities;
   full scientific feature parity remains the target.

When GPU work resumes, local batches can qualify completed feature groups
while broader source coverage continues. Jupiter qualification follows the
compatibility milestone and establishes execution equivalence, memory limits
and balanced independent-world throughput. Offline 1/4/16-GPU plans are
preparation, not evidence of a completed remote run.
Experimental biological validation remains a separate requirement.

## Injury and repair

Start with **localized membrane injury and prescribed resealing on a fixed
tissue geometry**. This adds a reusable physiological component before tackling
cell removal, regrowth or adaptive recovery. Existing channel/junction schedules
support reversible block/release, and complete checkpoints preserve their
histories. Explicit membrane damage is the component described below; tissue
cutting and growth remain later work. Ordinary checkpoint branches deliberately
reject a changed model/topology.

> **Legacy cleanup (25 November 2026, D386).** `resolved_repair@1` to `@4` left the engine; the tag
> `pre-cleanup-2026-11-25` keeps them. Injury and resealing on the live line is `cells.kind.patch_damage@1`.
> Cutting cells out is lost until it is asked for.

The first component, `resolved_repair@1`, gives each membrane patch an explicit
damage fraction between zero and one. A timed injury hazard opens the intact
fraction; a declared first-order closure law lets damage decay. Damage controls
additional Na/K permeability through the existing GHK transport and free-ion
ownership machinery. Its [equations and boundaries](TISSUE_RETURN_CURRENT.md#fixed-geometry-injury-and-prescribed-resealing)
are specified; current validation status stays in [Progress](../PROGRESS.md).
The initial law is a **phenomenological closure model**, with explicit units and
parameters, not an experimentally fitted repair mechanism. Structural repair
costs and finite metabolic support remain to be modelled. No concentration,
voltage, calcium store or intrinsic channel gate is reset to manufacture recovery.

The assembly-integrated runner also supports scheduled interventions alongside
cell-owned assembly events, with exact internal boundaries and complete damage
and transfer records. This connects the existing assembly and injury components;
assembly-driven closure, metabolic repair support and feedback into protein
pools still require explicit laws and references. Current validation status
belongs in [Progress](../PROGRESS.md).

Use the analytic damage-decay solution and independently integrated coupled
ion/field equations as references. Require uninjured, sham, held-injury
(closure disabled) and resealing controls; event-boundary restart, complete
ledgers, timestep convergence and CPU/L4 agreement. Recovery means returning
to a declared functional range for a specified hold time, after a reference has
demonstrated that function. Retain failures and separate passive relaxation,
prescribed resealing and any later autonomous adaptation. The parked channel-
compensation search is a separate research branch.

Keep patch/world identities and damage arrays explicit, with masked device
updates and complete checkpoint state. Independent worlds can use the existing
GPU execution path; moving a single interacting tissue across devices requires
the additional topology/communication work in the
[multiscale architecture](MULTISCALE_EXECUTION_ARCHITECTURE.md).

| Reference or later capability | What it contributes | Boundary of the first component |
| --- | --- | --- |
| Pinned BETSE [cutting configuration](https://github.com/betsee/betse/blob/5269a714aa2593ed2a6708c4516289977d8ae1a2/betse/data/yaml/sim_config.yaml) and [tissue handler](https://github.com/betsee/betse/blob/5269a714aa2593ed2a6708c4516289977d8ae1a2/betse/science/tissue/tishandler.py) | Removal of selected cells, rebuilt contacts/profiles and changed wound-boundary permeability | A separate topology-changing extension; fixed-geometry resealing does not establish cutting parity |
| Pinned BETSE [wound-channel file](https://github.com/betsee/betse/blob/5269a714aa2593ed2a6708c4516289977d8ae1a2/betse/science/channels/wound_channel.py) | A decaying wound factor and proposed Na/K route | Source inspection finds mismatched base/subclass method signatures and commented-out transport. It needs a runnable capture before any native correspondence claim; the proposed Cells closure law is independently specified |
| Actual tissue cutting and replacement | Changed material ownership, exterior geometry, capacitance, contacts and field components | Requires explicit accounting for removed material/charge/energy, stable entity IDs and conservative state remapping |
| Regrowth and autonomous repair | New tissue and sustained restoration | Requires growth/mechanics, water/volume, regulatory feedback and energetic/material supply, followed by suitable experimental calibration |

Source inspection and implementation evidence are recorded separately in
[Progress](../PROGRESS.md); neither establishes biological regeneration.

## Membrane redistribution

> **Legacy cleanup (25 November 2026, D386).** `resolved_redistribution@1` to `@3` and the mobile compositions
> below left the engine; the tag `pre-cleanup-2026-11-25` keeps them. Nothing replaces lateral redistribution; the
> nearest live pieces are `cells.operator.membrane_entity_state@1` and the trafficking operator.

Use the [conservative surface-transport component](TISSUE_RETURN_CURRENT.md#lateral-membrane-redistribution)
for explicitly owned membrane-bound populations. The first ordinary composition,
`resolved_redistribution@1`, couples neutral always-open populations to patch
permeability while preserving each cell's total. Its fixed/mobile controls,
independent coupled references and full restart now pass on CPU/L4 in the
documented synthetic regime. The `resolved_redistribution@2` extension adds
conserved neutral Na/K ATPase populations whose current abundance sets capacity,
with separate pump cycles, dissipation and maintained ATP-reservoir work. The
[`resolved_redistribution@3` extension](TISSUE_RETURN_CURRENT.md#mobile-channels-carrying-joint-gating-states)
transports four joint Kv1.5 gate conformations without discarding their
correlations. Its declared rate-bias work is phenomenological accounting,
not a measurement of gating energetics. The
[`resolved_repair@2` composition](TISSUE_RETURN_CURRENT.md#mobile-kv15-with-owned-calcium-and-prescribed-repair)
connects mobile Kv1.5 to owned calcium/ER and prescribed injury/resealing,
retaining distinct protein and conducted-ion ledgers. The
[`resolved_repair@3` extension](TISSUE_RETURN_CURRENT.md#mobile-pumps-with-owned-calcium-and-prescribed-repair)
adds mobile Na/K ATPases with separate protein, ion and maintained-ATP work
ledgers; its qualification status belongs in Progress. The
[assembly integration](TISSUE_RETURN_CURRENT.md#assembly-with-mobile-channels-and-prescribed-repair)
applies each cell's existing assembly availability to fixed and mobile conduction
while preserving complete inventories and event clocks; its qualification status
is recorded in Progress. The [mobile-pump assembly extension](TISSUE_RETURN_CURRENT.md#assembly-with-mobile-pumps-channels-and-prescribed-repair)
retains independent pump controls and all 53 ionic fields, with separate protein,
ion-transfer and signed reservoir-work reports and its own qualification.
Broader mobile channel families and protein exchange
between assembly and membrane pools remain extensions. Charged cargo still needs
bound-charge and field-work accounting. Active trafficking, fluid motion, assembly
exchange and changing surface geometry remain separate extensions. Implementation
and qualification evidence belong in [Progress](../PROGRESS.md).

## BITSEY replication

> **Legacy cleanup (25 November 2026, D386).** A reader of *How Patterns Return* finds this section's
> starting components at the tag `pre-cleanup-2026-11-25`: the isolated regulation (`emt_mirna@1`),
> the coupled two-cell model (`emt_mirna_pair@1`, whose going the user approved that day, which ends
> D149's exception) and the independent graph references, which go with the cleanup's optional batch
> (the user approved it the same day). After the cleanup none of the three is on `main`. The EMT switch
> itself runs on the live engine, as `cells.operator.local_species_reactions@1` reactions, in the
> [gap-junction replication](GAP_JUNCTION_CANCER_REPLICATION.md). What is not live is the pair written
> the source's way and the full lineage replication.

The first target is the *How Patterns Return* programme's corrected-clock BITSEY experiments,
with [source versions and provenance](SCIENTIFIC_BASIS.md#betse-and-bitsey-as-complementary-references)
kept explicit. The isolated regulation, the coupled two-cell model and the independent graph
references of that tag are starting components; full lineage reproduction
remains to be implemented and verified. This work can proceed alongside BETSE
coverage without waiting for every bioelectric mechanism to be complete.

Full BITSEY parity also requires an inventory of the pinned core and model
families beyond the selected miRNA/EMT circuit, including general regulatory
gates, reaction-diffusion and their coupled use. Map each capability to a Cells
implementation, a reference comparison or an explicit remaining gap. The Forms
lineage assays are the first replication priority, not the complete BITSEY
feature list; that broader inventory remains to be completed.

1. **Establish the coupled reference and clocks.** Pin BITSEY and the selected
   assay protocol; map the complete 17-entry native packet into primary state,
   fixed context and derived quantities. Account for all mechanisms needed by
   the assay, including state-dependent K expression omitted by the current
   pair. Reuse the graph references and implement the P10R boundary/observation
   clock contract, with waiting cells continuing to evolve. Check native and
   independent CPU trajectories, numerical refinement, accounting and restart
   before extending duration. Source time remains nominal model units.
2. **Reproduce the editable lineage (P11).** Rebuild the 13-by-13 preparation at
   each numerical resolution, write M into three E targets, remove cues and test
   isolated retention. Follow three complete M handovers, rewrite the actual
   current carriers to E, then follow three E handovers into fresh M recipients.
   Preserve full state and identity; remove every old teacher at each boundary.
   Require both isolated retention holds and the registered RNA-blocked,
   boundary-cut, sham, no-cue and ordinary-founder controls. Judge trajectories,
   clocks and retention criteria as well as endpoint labels.
3. **Qualify GPU execution and extend the assays.** Compare CPU and L4 state,
   outcomes, numerical refinement and complete checkpoint/replay behaviour for
   the new model. Use independent ensembles for later Jupiter runs across
   4–16 GPUs, recording GPU busy, measured SM-active and arm finish imbalance.
   Then extend to perturbation, tissue context, turnover and communication-pause
   experiments using their own pinned protocols and numerical checks.

The later P31/P32 pause studies are separate source campaigns; P32's completion
on 12 October postdates Forms v0.17. Preserve the original P10/P27/P30 numerical
failures when selecting their corrected successors. These are externally
scheduled cellular assays with supplied fresh cells, not autonomous division.
Agreement with BITSEY equations, reproduction of the *How Patterns Return* extensions and
biological validation are separate completion claims; the original cancer
paper's table/geometry correspondence also remains a separate question.

## Milestones

| Milestone | Deliverable | Completion evidence | Status (2026-12-16, post-D520) |
| --- | --- | --- | --- |
| M0: project foundation | Scientific basis, architecture, experiment plan, decisions, and tracker | Documents are consistent, linked, and explicit about implemented versus planned work | **Complete & maintained:** `cells.declarations@3` with `MANIFEST_VARIANTS` (D498) & **Engine O1** single standing record (`docs/library/standing.json`, `cells.standing_manifest@1`, `00120e7ec` D519), **`25` plain-language library pages (`0` findings**, incl. `operator.cell_growth@1.md` D503 & `operator.moving_slot_division@1.md` D509, rendered with `status` + `scope` + `status_source` D519), and **`183` verified Lean 4.19 claims** (`177` numerical checked / `6` failed; `66/183` wet-lab across `97` comparisons; **`75/75` laws & `39/39` operators — 100%**, `aaf0f2a97` D516; Lean O1 clean registry provenance & content-based inventory comparison `4cf9106d2` D520) |
| M1: executable CPU foundation | M1a one-cell engine; M1b source-backed regulation; M1c two-cell contact | Analytic fixture and replay tests first; E01/E02 source checks subsequently; pinned numerical settings | **Complete:** unified `cells.model.resolved_pump_tissue@3` & `cells.model.resolved_pump_composite@1`; BETSE parity on `@1`–`@3` (CPU & L4); binary `TwoSum` tree compensated `total` ledger (`fc2b5d7b9` D478); Item 5 strictly 0-ULP CPU overhead speedups (`3e065a73f`, `15075d163`, D498) & D507–D517 host/execution hardening (`846d84d1a`, `6c6c381ca`, `479560c5a`) |
| M2: memory and relay assays | Checkpoints, branching, cue schedules, observers, stable identities | Restart comparison; selected E03-E06 positive/negative references; full-state and endpoint agreement | **Infrastructure landed:** checkpoints/branching, FR-42/44/52/58 labels & cohorts, FR-68 thermodynamic provenance & exact rational Farkas simplex audit (`e730ade68`, `2fb72899c`), compile-once `LiveMotorSession` (FR-87 `405f0a28e`, FR-88 `0e8d3a4eb`, Phase A1 growth/drag `065a51bc6`, Phase B2 online division & `cells.relations@2` lineage `b95005ded` D513, hardened in D510 `cc39c7353` & D517 `7568d918b`), FR-89 reversible saturable metabolic networks (`e4b1ed8a3` + `2fa76c45e` D499 + `036747b85` D504 + `588d11c36` D512 + `3532e7b21` D518), FR-91 liquid replacement beside site internalisation (`3874113c8` D502); E07-v1 judged negative (kept on record), E07-v2 proposed |
| M3: fixed 2D tissue | Graph geometry, selective boundaries, E07, and separate viewer | Reproducible cue/removal/boundary/replacement demonstration; viewer does not affect dynamics | **Landed:** 2D tissue + FR-17 sparse solver & Rank #3 `int32`/`<= 3`-band slimming (`606aae27b` D476); **Spatial Replay v2 rev `2.0`** (`@3`, `schema_version 3.0.0`, recorder `0.4.0`, `da7a19d4f`, tag `spatial-replay-v2-rev20-landed-2026-12-11`, D499, `60/60` automated Node parity in `gate.sh`, `RLIMIT_CPU` bound `46ea58787` D513), pure-host 3D continuum exporter (`cbc5b97e5` D500, live growth volumes `434ed804d` D509, canonical `lifetimes@1` & dormant-port masking `479560c5a` D517), public frozen-snapshot Demo A package (`d87680e85` D503), and `visualizer` heads 2–9 (`1088dbab1`/`ce46d7fde`/`500012722`/`383585ebf`/`4493a4fe4`/`381c0cbcd` D500–D519; public site live on tag `viewer-v61` at `80b91d5ee`) |
| M4: GPU execution | Qualified one-GPU execution, then multi-GPU ensembles and coupled spatial partitions; multi-host operation later | Accuracy/precision and partition-interface checks, collective-safe failure/restart, strong/weak scaling and complete memory/communication/output measurements | **Single-GPU L4 qualified within scope:** NVIDIA L4 device row checks & composite `vector_windows` (`SharedLeaf` `b9484bc7e` D469) landed (`1e475e0b2` D482) strictly under `--xla_gpu_deterministic_ops=true` (unqualified GPU paths stay refused); JUPITER GH200 multi-GPU & distributed tissue partitioning remain future |
| M5: growth and turnover | Cell-centre mechanics, resource/volume accounting, division, death, changing contacts | Accounting and ancestry checks; capacity/event handling; E08 comparison with scripted renewal | **Core growth & moving-slot division layers landed (endogenous cell cycle, death & E08 open):** 2D vertex mechanics (MG1), osmotic water (`cells.model.resolved_pump_water@1` / `cells.model.resolved_pump_water@2` + Phase A2 dynamic area/`buffered_osmolarity` `e0366122e` D502), FR-65 turnover/coupling beside changing volume & Phase A1 continuous growth `cells.operator.cell_growth@1` (`065a51bc6` D503 + `468b1915d` D505 + `434ed804d` D509 + `cc39c7353` D510), prescribed division (S2–S5a), FR-73 shared-pool both-daughters size-threshold division (`09a34f2e1` D473), FR-90 `cells.operator.local_species_reactions@1` + equal-volume `cells.operator.isopotential_partition@1` (`0e567014f` D505 + `588d11c36` D512), **Phase B1 `cells.operator.moving_slot_division@1`** (`91414880c` D509 + `46ea58787` D513 + `a3e7f1623` D517), **Phase B2 `LiveMotorSession` online division & `cells.relations@2` live lineage** (`b95005ded` D513 + `7568d918b` D517), FR-61/62/78/81/85 rotary mechanics; XC paused (D452); cell death, dormant-slot junctions, endogenous cell-cycle/mitosis lifecycle & E08 remain open |
| M6: multiscale tissue unit | Detailed regions coupled to fields/compartments or validated reduced models | Interface accounting, multirate/refinement tests, E12 held-out challenge agreement, cost/accuracy profile | **Core building blocks landed:** executable Static LoD `cells.operator_representation.site_uptake_saturable_sink@1` (`7253576e5`/`e88d96a29`, D462/D464), Wave 2 bioenergetics (`FR-80/82/83/86/89`, hardened `588d11c36`/`3532e7b21` D512/D518) & **FR-84 Phases 1–2d** 3D continuum exchange (`cells.operator.continuum_field_exchange@1`: `2730fb2f3`/`d8d1a717b`/`d3339c177`/`20f074ad2`/`f0ad458b4` + Phase 2d increment-form 3D grid storage `851c4feb9` D502 + D509/D517 hardening `434ed804d`/`479560c5a`, public Demo A package `d87680e85` D503; buffered `finite_reservoir`, multi-port buffered cells, advection & Phase C deferred); E12 open |
| M7: first whole-organ preset | Simplest useful organ/function selected and expressed as a data definition | Declared extent and omitted physiology; organ-level validation within scope; repeatable configuration-driven run | **Not started** (awaits M5/M6 prerequisites and organ selection) |
| M8: coupled organ presets | Two or more organ instances linked through explicit transport/signalling models | Disconnected controls, exchange/delay/accounting tests, coupled functional validation, reproducible world checkpoint | **Not started** (follows M7) |

## Sequence and dependencies

The milestone IDs below remain stable for historical reports. They are goal
families, not a current task board or a requirement to finish all of one family
before starting another. Existing spatial, chemistry, assembly and GPU work
crosses those boundaries; consult Progress for its tested scope.

New physics first needs declared units, state ownership, equations and controls,
then independent numerical comparisons and complete replay/accounting checks.
Integrated models need additional tests of their interfaces. An isolated law
comparison does not certify a coupled tissue or a new parameter regime.

## M1 implementation slices

The original one-cell, pair and shared-runner slices are preserved in the
[historical roadmap](history/ROADMAP_BEFORE_2026-10-11.md#m1-implementation-slices)
and [development history](DEVELOPMENT_HISTORY.md). New development builds on the
versioned models rather than treating those completed slices as future work.

## M2 and M3 implementation slice

The [experiment programme](EXPERIMENTS.md) defines proposed memory, relay and
cue/removal/replacement assays. Existing electrical tissue and checkpoint
capabilities supply parts of their infrastructure; they do not establish the
assays' biological outcomes. Select a bounded assay with positive and negative
controls, explicit preparation and read-only observations before claiming memory,
transmission or renewal.

The [first two-task readout assay](TWO_TASK_READOUT_ASSAY.md) applies the
verified CPU/L4 dynamic-junction runtime to this question, following the
[polycomputing design](MULTISCALE_EXECUTION_ARCHITECTURE.md#polycomputing-several-functions-in-the-same-evolving-substrate).
Test whether one tissue trajectory supports both cue-location and temporal-pattern
readouts. Fix the readout complexity and calibration split, hold out complete
input combinations, and compare single-task and joint-task inputs with input-only,
disconnected and shuffled controls. Keep passive readouts separate from physical
consumers. Causal use, ablation/rescue and feedback coupling follow only when their
mechanisms and accounting are explicit; successful decoding alone does not
establish biological polycomputing. This bounded assay can precede organ models
and larger GPU runs.

## M4 and M5 implementation slice

CPU and local L4 execution are implemented for selected model families; on 7 December 2026,
local NVIDIA L4 GPU device row checks and composite `vector_windows` (with Rank #2b selective
`SharedLeaf`, `b9484bc7e` D469, and Rank #3 FR-17 sparse Cholesky `int32`/`<= 3`-band slimming,
`606aae27b` D476) were qualified and landed (`1e475e0b2`, D482) for `cells.model.resolved_pump_tissue@1`,
`cells.model.resolved_pump_tissue@2`, `cells.model.resolved_pump_tissue@3`, and
`cells.model.resolved_pump_composite@1` under dense `cells.solver.capacitive_reduction_gauged_damped_newton@2`
and FR-17 sparse `cells.solver.sparse_capacitive_reduction_gauged_damped_newton@1` strictly when
`XLA_FLAGS` sets `--xla_gpu_deterministic_ops=true`, retaining fail-closed refusals for unqualified
GPU paths (including D336's preserved failure record). The
[GPU guide](GPU_ENSEMBLES.md) describes the independent-world worker queue and
offline planning for up to sixteen GPUs. Qualification on Jupiter should proceed
from one four-GPU node to two and then four nodes, with per-device correctness,
restart, resource and allocation-cost checks at each step. Planning is not a
measurement of remote execution or scaling.

A single interacting tissue split across GPUs requires additional partitioned
state, once-owned transfers, same-stage communication and a distributed field
solve. It is a separate engineering task from independent ensemble scheduling.
Record GPU-busy time, measured SM-active, coverage, throughput and arm finish
imbalance. Do not treat the earlier advisory 70% utilization target as a physics
acceptance criterion or invent a warmed interval for mixed correctness suites.

Growth and turnover require explicit resource, volume, division, death, contact
and partition laws. A scripted event, complete checkpoint or assembly fragment
is not autonomous cell division. Preserve material and lineage accounting and
qualify mechanics and event coupling before testing biological renewal.

## M6 to M8: tissue units, organs, and coupled organs

First make one explicit fine/coarse interface work (the first executable Static LoD pair,
`cells.operator_representation.site_uptake_saturable_sink@1`, landed at `7253576e5`/`e88d96a29`,
D462/D464, alongside Wave 2 bioenergetics and conservative moving-cell ↔ 3D continuum exchange
`cells.operator.continuum_field_exchange@1` Phases 1–2d, FR-84–FR-89, D490–D518; Phase 2d
increment-form 3D grid storage landed at `851c4feb9` D502 and was hardened at `434ed804d` D509 /
`479560c5a` D517, while buffered `finite_reservoir`, multi-port buffered cells, divergence-free
advection and Phase C remain deferred). Add spatial fields, 3D
geometry, and process-specific rates as required by the chosen tissue question;
test each addition against a smaller detailed/reference case. A reduced state
must preserve relevant history and future responses, not only a current label.

Select the first organ using simplicity, available evidence, external dependency
count, and one measurable function. Its definition specifies species, geometry,
cell/process families, resolution, parameters, ports, and omitted physiology.
Implement any missing reusable mechanism as a model module; keep organ selection
and assembly in data. Do not relabel a tissue patch as a whole organ.

Select the calibration data alongside that function: published model repositories
for candidate laws, molecular/cell atlases for composition and placement, and
matched physiological and mechanical experiments for dynamics. Qualify one cell
or small functional tissue unit first; then test the assembled organ under held-out
conditions. Preserve the distinction between anatomical agreement and functional
validation, and between model-reproduction inputs and independent measurements.

Add a second independently initialised organ instance and explicit couplers only
after generic multi-compartment exchange tests pass. A coupled world checkpoint
includes transport compartments, pending exchanges, delays, and each component's
numerical state. Independent ensemble batching is not organ-to-organ coupling.

Computational multiscale and large-GPU execution are future requirements recorded
in [Multiscale design](MULTISCALE_DESIGN.md). Profile memory, numerical work,
coupling, output, and transfers before selecting spatial partitioning, different
regional fidelity, or multiple devices. GPU capacity alone does not establish
whole-organ feasibility. These extensions need their own scientific and execution qualifications.

## Other research options

Cell shape models, population evolution, inherited regulatory structure,
information-dynamic observers, differentiable inference, and validated coarse
models can be selected when they answer a concrete research question. E09-E11
memory-location, ecology, and embedded-control experiments can branch from the
appropriate milestones; all are not mandatory gates to an organ demonstration.
The strict-eight, ingressing/Ruliad, and AI design review is recorded as R002.
Unreviewed parts of the broader preprints collection remain later ideas sources.

## Updating this roadmap

Track daily execution and evidence in [Progress](../PROGRESS.md). Change a milestone
here when its scope or acceptance evidence changes. Record architectural changes
in [Decisions](DECISIONS.md), preserving the reasons for earlier choices. A valid
negative scientific result may complete a milestone; implementation success does
not require a favourable biological hypothesis.
