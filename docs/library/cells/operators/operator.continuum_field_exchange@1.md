# Conservative moving-cell exchange with a 3D diffusion field (`cells.operator.continuum_field_exchange@1`)

**In one sentence:** Moving or stationary cells exchange dissolved solutes with a three-dimensional diffusing grid through finite staging spaces, conserving matter and free energy across depletion, overlap, buffers, and boundary reservoirs.

## In plain words

Cells often move through, or sit inside, a continuous liquid where nutrients, signals, or acid
diffuse across space. This [operator](../../GLOSSARY.md#operator) tracks dissolved substances on a
uniform three-dimensional box of voxels and couples them to cells through live
[finite nodes](../../GLOSSARY.md#finite-node) acting as staging ports. At the start of each
exchange interval, each port samples nearby voxels over a compact footprint and loads its staging
node; during the interval, membrane transport depletes or feeds that finite node
self-consistently; at interval end, the net transfer returns to the voxels and three-dimensional
diffusion advances the field. Overlapping cells share voxel volume without double-counting,
[buffer](../../GLOSSARY.md#buffer) equilibria handle buffered and charged media under a uniform
exterior potential, and optional walls or flux readouts close the
[ledgers](../../GLOSSARY.md#ledger). Left out: spatially varying exterior voltage, fluid flow, and
cell volume change or division.

## Seen from each field

- **Biology:** nutrient uptake wakes, paracrine gradients, polarized multi-port transport, and
  buffered extracellular pH microenvironments around stationary or moving cells.
- **Chemistry:** ideal dilute and rapid-equilibrium buffered chemical free energy on a
  finite-volume grid, with electroneutral bulk re-staging via a monovalent counter-ion and exact
  speciation [heat](../../GLOSSARY.md#heat).
- **Physics:** coupled finite-volume reaction-diffusion with Strang-split 1D ADI Crank–Nicolson
  sweeps, manifestly non-negative Bregman and mixing dissipation, exact boundary
  [work](../../GLOSSARY.md#work), and two-plate membrane capacitance under a uniform exterior
  potential gauge ($\phi_o \equiv 0$).
- **Computing:** a composite operator with an event map and a split half-step dispatched across
  static variants (Phase 1 neutral disjoint, Phase 2a overlapping Law A\*, Phase 2b
  buffered/charged, and Phase 2c opt-in face readouts and finite end-reservoirs) so unused features
  add zero runtime state arrays.

## At a glance

<!-- generated: at-a-glance -->

| | |
| --- | --- |
| Piece | Operator, interface `cells.operator@1` ([its fields](../../DECLARATIONS_FORMAT.md#operators)) |
| ID | `cells.operator.continuum_field_exchange@1`; definitions write `cells.operator.continuum_field_exchange@1` |
| Runs in | `cells.model.resolved_pump_composite@1`, its host. Definitions of `cells.model.resolved_pump_composite@1` can declare it |
| Where it acts in the step | An event map and a split part, by `adi_cn_finite_staging_exchange@1`; scheduled by `continuum_field_trajectories` |
| Needs | No law or kind |
| Provenance | Not yet extracted: the composite's operator contract has no provenance field yet |

<!-- /generated -->

## What it reads and changes

<!-- generated: touches -->

| Field | Role | Axes | Unit | Which way is positive |
| --- | --- | --- | --- | --- |
| `extracellular_volume` | Reads (fixed, at the event stage) | | pL | |
| `extracellular_amount_reference` | Reads (fixed, at the event stage) | | fmol | |
| `outside_active` | Reads (fixed, at the event stage) | | 1 | |
| `outside_active` | Reads (current, at the event stage) | | 1 | |
| `outside_active` | Reads (current, at the split stage) | | 1 | |
| `outside_active` | Reads (reference, at the end stage) | | 1 | |
| `extracellular_amount_reference` | Reads (reference, at the event stage) | | fmol | |
| `field_amount_fmol` | Owns | field_species, field_z, field_y, field_x | fmol | Not stated |
| `field_bc_source_fmol` | Owns | field_species | fmol | Not stated |
| `field_bc_sink_fmol` | Owns | field_species | fmol | Not stated |
| `field_bc_work_pJ` | Owns; work | field_species | pJ | Not stated |
| `field_diff_dissipated_energy_pJ` | Owns; heat | field_species | pJ | Not stated |
| `field_stencil_dissipated_energy_pJ` | Owns; heat | field_port | pJ | Not stated |
| `field_restage_delta_fmol` | Owns | field_species, field_port | fmol | Not stated |
| `field_restage_delta_comp_fmol` | Owns | field_species, field_port | fmol | Not stated |
| `field_restage_free_energy_pJ` | Owns | field_port | pJ | Not stated |
| `field_stage_inner_energy_pJ` | Owns | field_port | pJ | Not stated |
| `field_stage_in_amount_fmol` | Owns | field_species, field_port | fmol | Not stated |
| `field_sampled_concentration_mM` | Owns | field_species, field_port | mM | Not stated |
| `field_post_exchange_concentration_mM` | Owns | field_species, field_port | mM | Not stated |
| `field_interval_uptake_fmol` | Owns | field_species, field_port | fmol | From staging to cell: "positive for pending mid-interval signed net solute uptake from the staging node into the cell (to be debited from the continuum field footprint at interval end)" |
| `field_last_interval_uptake_fmol` | Owns | field_species, field_port | fmol | From field to cell: "positive for signed net solute uptake from the staging node into the cell (and debited from the continuum field footprint) over the most recently completed exchange interval" |
| `field_debited_fmol` | Owns | field_species, field_port | fmol | From field to cell: "positive for cumulative signed net solute uptake from the staging node into the cell (and debited from the continuum field footprint)" |
| `field_interval_sample_time_s` | Owns | field_port | s | Not stated |
| `field_anchored_voxels` | Owns | field_port, field_stencil | 1 | Not stated |
| `field_anchored_weights` | Owns | field_port, field_stencil | 1 | Not stated |
| `field_energy_magnitude_pJ` | Owns | field_species | pJ | Not stated |
| `field_step_count` | Owns | field_clock | 1 | Not stated |
| `field_half_phase` | Owns | field_clock | 1 | Not stated |
| `field_substep_elapsed_s` | Owns | field_clock | s | Not stated |
| `field_stage_volume_scale` | Owns | field_port | 1 | Not stated |
| `field_volume_gauge_energy_pJ` | Owns | field_port | pJ | Not stated |
| `field_last_interval_slot_debit_fmol` | Owns | field_species, field_port, field_stencil | fmol | From field to cell: "positive for signed net solute debited from this stencil slot's voxel toward the cell over the most recently completed exchange interval (positive = from_field, summing over stencil slots to field_last_interval_uptake_fmol)" |
| `field_counter_ion_restage_delta_fmol` | Owns | field_port | fmol | Not stated |
| `field_counter_ion_restage_delta_comp_fmol` | Owns | field_port | fmol | Not stated |
| `field_max_lj_potential_V` | Owns | field_clock | V | Not stated |
| `field_last_interval_plane_transfer_x_fmol` | Owns | field_species, field_x_face | fmol | From low_side to high_side: "positive for signed net solute transfer across this x-normal face plane in the +x direction over the most recently completed exchange interval" |
| `field_last_interval_plane_transfer_y_fmol` | Owns | field_species, field_y_face | fmol | From low_side to high_side: "positive for signed net solute transfer across this y-normal face plane in the +y direction over the most recently completed exchange interval" |
| `field_last_interval_plane_transfer_z_fmol` | Owns | field_species, field_z_face | fmol | From low_side to high_side: "positive for signed net solute transfer across this z-normal face plane in the +z direction over the most recently completed exchange interval" |
| `field_last_interval_face_transfer_x_fmol` | Owns | field_species, field_z, field_y, field_x_face | fmol | Not stated |
| `field_last_interval_face_transfer_y_fmol` | Owns | field_species, field_z, field_y_face, field_x | fmol | Not stated |
| `field_last_interval_face_transfer_z_fmol` | Owns | field_species, field_z_face, field_y, field_x | fmol | Not stated |
| `field_reservoir_amount_fmol` | Owns | field_species, field_reservoir | fmol | Not stated |
| `field_reservoir_amount_increment_fmol` | Owns | field_species, field_reservoir | fmol | Not stated |
| `field_amount_increment_fmol` | Owns | field_species, field_z, field_y, field_x | fmol | Not stated |
| `field_stage_in_increment_fmol` | Owns | field_species, field_port | fmol | Not stated |
| `extracellular_volume` | Provides | | pL | Not stated |
| `field_port_anchor_time_s` | Controls | | s | |
| `field_port_anchor_position_m` | Controls | | m | |
| `field_port_velocity_m_per_s` | Controls | | m/s | |

Writes into other pieces' fields: `extracellular_amount_increment`, booked in `field_restage_delta_fmol`, `field_restage_delta_comp_fmol`, `field_counter_ion_restage_delta_fmol` and `field_counter_ion_restage_delta_comp_fmol`. Ledgers: `field_material`, `field_debit_sync` and `field_grid_energy`. Records: `field_amount_fmol` (amount), `field_bc_source_fmol` (cumulative), `field_bc_sink_fmol` (cumulative), `field_bc_work_pJ` (cumulative), `field_diff_dissipated_energy_pJ` (cumulative), `field_stencil_dissipated_energy_pJ` (cumulative), `field_restage_delta_fmol` (cumulative), `field_restage_delta_comp_fmol` (cumulative), `field_restage_free_energy_pJ` (cumulative), `field_stage_inner_energy_pJ` (cumulative), `field_stage_in_amount_fmol` (level), `field_sampled_concentration_mM` (level), `field_post_exchange_concentration_mM` (level), `field_interval_uptake_fmol` (amount), `field_last_interval_uptake_fmol` (level), `field_debited_fmol` (cumulative), `field_interval_sample_time_s` (level), `field_anchored_voxels` (level), `field_anchored_weights` (level), `field_energy_magnitude_pJ` (cumulative), `field_step_count` (cumulative), `field_half_phase` (level), `field_substep_elapsed_s` (level), `field_stage_volume_scale` (level), `field_volume_gauge_energy_pJ` (cumulative), `field_last_interval_slot_debit_fmol` (level), `field_counter_ion_restage_delta_fmol` (cumulative), `field_counter_ion_restage_delta_comp_fmol` (cumulative), `field_max_lj_potential_V` (level), `field_last_interval_plane_transfer_x_fmol` (level), `field_last_interval_plane_transfer_y_fmol` (level), `field_last_interval_plane_transfer_z_fmol` (level), `field_last_interval_face_transfer_x_fmol` (level), `field_last_interval_face_transfer_y_fmol` (level), `field_last_interval_face_transfer_z_fmol` (level), `field_reservoir_amount_fmol` (amount), `field_reservoir_amount_increment_fmol` (amount), `field_amount_increment_fmol` (amount) and `field_stage_in_increment_fmol` (level).

<!-- /generated -->

## The mathematics

<!-- generated: bounds -->

None declared.

<!-- /generated -->

**Grid geometry and ideal free energy.** A regular cell-centered box $\Omega$ of $N_x \times N_y \times N_z$
voxels has spacings $\Delta\mathbf{x} = (\Delta x, \Delta y, \Delta z)$ (m), voxel volume
$V_{\text{vox}} = 10^{15}\,\Delta x\,\Delta y\,\Delta z$ (pL), conserved voxel inventory
$N_{s,\mathbf{v}} > 0$ (fmol), and concentration $C_{s,\mathbf{v}} = N_{s,\mathbf{v}} / V_{\text{vox}}$
(mM) for each grid species $s$. At temperature $T$ (K) and gas constant
$R = 8.314462618$ J/(mol K), the ideal chemical free energy of neutral grid solutes is

$$F_{\text{grid}}(\mathbf{N}) = 10^{-3}\,R T \sum_{s,\mathbf{v}} N_{s,\mathbf{v}} \left(\ln\frac{N_{s,\mathbf{v}}}{V_{\text{vox}}} - 1\right)\ \text{pJ},$$

evaluated by cancellation-free anchor differences from initial amounts $N_{s,\mathbf{v}}^{(0)}$
(fmol).

**Coupled finite-extracellular-node staging.** Each continuum port $p$ binds 1-to-1 to a live
finite extracellular staging node $o_p$ (`reservoir = False`, declared volume $V_{\text{vox}}$ pL).
Over each exchange interval $[t_m, t_{m+1})$ of duration $\Delta t_{\text{exch}} = K_{\text{exch}}\,\Delta t$
(s), in `exchange_then_diffuse` order:

1. *Start-of-interval event:* at port position $\mathbf{x}_p(t_m)$ (m), evaluate compact normalized
   overlap weights $w_{p,k} \ge 0$ ($\sum_k w_{p,k} = 1$) for `nearest` ($K_{\text{st}} = 1$),
   `trilinear` ($2^d$), `gaussian_3x3x3` ($3^d$), or `box` (physical box contact footprint with
   double-double voxel-edge geometry, D540/D546/D547), compute
   $C_{s,p}^{\text{sample}} = V_{\text{vox}}^{-1} \sum_k w_{p,k}\,N_{s,\mathbf{v}_{p,k}}(t_m)$ (mM),
   stage $o_p$ via `extracellular_amount_increment`, book `field_restage_delta_fmol` (fmol) and
   `field_restage_free_energy_pJ` (pJ), and latch the six raw-voxel audit fields.
2. *Inner steps:* $o_p$ depletes or loads self-consistently inside the IMEX stages of
   `cells.model.resolved_pump_tissue@3`, eliminating holding-work discrepancy.
3. *End-of-interval second half-step:* unstage signed net transfer
   $\Delta S_{s,p} = n_{s,o_p}^{\text{in}} - n_{s,o_p}^{\text{out}}$ (fmol, positive from field
   into cell) onto the anchored stencil voxels with exact finite-amplitude stencil heat
   $Q_{\text{stencil},p} \ge 0$ (pJ), then advance 3D diffusion over $\Delta t_{\text{exch}}$. When
   $\Delta S_{s,p} = 0$, the update is gated to exact zero voxel change (zero-uptake translation
   invariance).

**Overlapping multi-cell footprints (Law A\*, `overlap_mode = "volume_partitioned"`).** From total
voxel overlap weight $W_{\mathbf{v}} = \sum_p w_{p,\mathbf{v}}$ (1), each port takes one scalar
volume-partition factor

$$\sigma_p = \frac{1}{\max_{k:\,w_{p,k} > 0}\max(1, W_{\mathbf{v}_{p,k}})} \in \left[\frac{1}{P},\, 1\right], \qquad \tilde w_{p,\mathbf{v}} = \sigma_p\,w_{p,\mathbf{v}}, \qquad \sum_p \tilde w_{p,\mathbf{v}} \le 1,$$

setting scoped `extracellular_volume` on $o_p$ to $V_{o_p}^{\text{eff}} = \sigma_p V_{\text{vox}}$
(pL) and $n_{s,o_p}^{\text{in}} = V_{o_p}^{\text{eff}} C_{s,p}^{\text{sample}}$ (fmol) without
distorting sampled concentrations. Unstaging commits pivot-reconciled per-slot debits
$d_{s,p,k}$ (`field_last_interval_slot_debit_fmol`, fmol), preserves unconditional voxel
positivity, attributes return mixing heat per port in $O(S_g(V + P K_{\text{st}}))$, and telescopes
effective-volume staging against declared-volume free energy via `field_volume_gauge_energy_pJ`
(pJ) at every mid-interval and boundary row.

**Buffered and charged exterior voxels (`electrolyte` declared).** Voxels hold conserved ligand and
binder totals resolved per voxel by `cells.kind.rapid_proton_buffer@1` or
`cells.binding.rapid_binding@1`, adding exact change-scale speciation free energy
$\Delta S_{c,\mathbf{v}}$ (pJ) to $F_{\text{grid}}$. Buffered unstaging uses exact
fractional-volume well-mixed return with manifestly non-negative speciation divergence
$\Phi_{\text{spec}} \ge 0$ (mM), preserving positivity and joint margin $t^* > 0$. Each finite
staging node $o_p$ carries opposite two-plate membrane capacitor charge $Q_{o_p} = -C_p V_m$ (C)
under uniform exterior gauge $\phi_o \equiv 0$ (V), re-staged electroneutrally with an unmoved
monovalent `counter_ion` $s_{\text{bg}}$ ($z_{\text{bg}} \in \{-1, +1\}$):

$$\delta n_{s_{\text{bg}},o_p}^{\text{restage}} = -\frac{1}{z_{\text{bg}}}\sum_{s \in \mathcal{S}_{\text{grid}}} z_s\,\delta n_{s,o_p}^{\text{restage}}\ \text{fmol}, \qquad |\Delta\phi_{\text{LJ}}| = \frac{RT}{F}\,\frac{\max_{\mathbf{v}}\left|\sum_s z_s\bigl(C_{s,\mathbf{v}} - C_{s,\mathbf{v}}^{(0)}\bigr)\right|}{I_{\text{bg}}} \le \Delta\phi_{\max}\ \text{V},$$

with Faraday constant $F$ (C/mol), background ionic strength $I_{\text{bg}}$ (mM), and envelope
bound $\Delta\phi_{\max}$ (V, default $10^{-4}$ V).

**3D Strang-split ADI Crank–Nicolson diffusion and boundaries.** Over $h = \Delta t_{\text{exch}}$
(s),

$$\Phi_h^{\text{ADI-CN}} = \mathcal{C}_x(h/2) \circ \mathcal{C}_y(h/2) \circ \mathcal{C}_z(h) \circ \mathcal{C}_y(h/2) \circ \mathcal{C}_x(h/2), \qquad \mathcal{C}_d(\tau) = \bigl[\text{BE}_d(\tau_{\text{sub}}/2) \circ \text{EE}_d(\tau_{\text{sub}}/2)\bigr]^{m_d},$$

with diffusivity $D_{s,d} \ge 0$ ($\text{m}^2/\text{s}$), 1D CFL substepping $m_d \le 32$,
host-precomputed Thomas / Sherman–Morrison solves (and 1D tridiagonal M-matrix Newton for
unequal-diffusivity facilitated buffered diffusion), single-expression face-flux reconstruction,
and manifestly non-negative `EE` convex-mixing plus `BE` rate-and-Bregman dissipation
($Q_{\text{diff}} \ge 0$, pJ). Box faces support `neumann`, `periodic`, `dirichlet` (half-cell
conductance $2\kappa_{s,d}$ pL/s and boundary work
$\Delta W_{\text{bc}} = 10^{-3}\,R T \sum_{s,b} \ln(c_{s,b})\,\Delta M_{s,b}^{\text{bc}}$ pJ), and,
on neutral grids, opt-in `finite_reservoir` chambers solved in increment form via `EE` convex
mixing and host-precomputed rank-2 Schur `BE` elimination with zero boundary work. Opt-in
`grid.face_flux_readout` exports signed `(x, y, z)` slab totals (`axis_totals`) or per-face
transfers (`full_faces`) closing discrete divergence identically.

**Refused, never repaired ([refusal](../../GLOSSARY.md#refusal)):** non-deterministic GPU backend
(GPU FP64 requires `XLA_FLAGS` to unambiguously set `--xla_gpu_deterministic_ops=true`, D550;
refused without the flag), RK4 solver,
`projective`, `fine_windows`, X2 (`energy_check`), volume-changing / slot-closing / retiring /
`cells.operator.liquid_routing@1` partners, cell-owned compartment ports, extracellular faces on
continuum ports, non-uniform `exchange_interval_steps`, out-of-box waypoints, stiff diffusion
needing $m_d > 32$, multi-cell or overlapping ports in `disjoint_only` mode, non-grid port movers
in `volume_partitioned` mode, charged or `stage_read` species without `electrolyte`, multiple
charged or buffered continuum ports on one cell, `finite_reservoir` on charged or buffered grids,
multi-ligand unequal-mobile-$D$ `cells.binding.rapid_binding@1`, voxel closure or kinetic-lag
failures, and $|\Delta\phi_{\text{LJ}}| > \Delta\phi_{\max}$.

**Assumptions and what it leaves out:** uniform Cartesian voxels, ideal dilute or rapid-binding
equilibrium thermodynamics, uniform exterior electrostatic gauge $\phi_o \equiv 0$, static cell
volume and topology, and no bulk fluid advection or spatially varying exterior potential
$\phi_o(\mathbf{x}, t)$ (full 3D Poisson–Nernst–Planck electrodiffusion).

## Sources

<!-- generated: provenance -->

Provenance: not yet extracted; the composite's operator contract has no provenance field yet.

<!-- /generated -->

| Work | What was taken | Mark |
| --- | --- | --- |
| Coupled finite-extracellular-node staging, Law A\* volume-partitioned overlap thermodynamics, buffered fractional-volume return with $\Phi_{\text{spec}}$, and exact `EE`/`BE` Bregman & rank-2 Schur finite-reservoir identities | All exchange, overlap, buffered-return, and discrete-dissipation equations | Der: derived for this piece in [the Phase 1 design note](../../../MOVING_FIELD_EXCHANGE_DESIGN.md) and [the Phase 2 design note](../../../MOVING_FIELD_EXCHANGE_PHASE2_DESIGN.md) |
| Ideal mixing divergence $\phi(u) = u\ln u - u + 1$ and rapid-binding equilibrium speciation envelope | Exact cancellation-free mixing and buffering free-energy terms | Relayed from Cells' ideal-mixing and buffered-held-bath design notes via [the Phase 1 design note](../../../MOVING_FIELD_EXCHANGE_DESIGN.md) and [the Phase 2 design note](../../../MOVING_FIELD_EXCHANGE_PHASE2_DESIGN.md) |
| Strang-split 1D ADI Crank–Nicolson factorization and Thomas / Sherman–Morrison elimination | Standard second-order linear finite-volume diffusion discretization | Standard forms; no external parameter values taken |

All physical parameters (grid dimensions, diffusivities, initial profiles, boundary conditions,
trajectories, and electrolyte constants) belong to each definition, not to this operator.

## How it is checked

<!-- generated: tests -->

Declared test: not yet extracted; the composite's operator contract has no test field yet.

<!-- /generated -->

- **Analytical and independent PDE references:** 3D periodic and Neumann cosine eigenmodes verify
  second-order temporal convergence ($4\times$ error drop per halving); steady 1D face-centered
  Dirichlet slabs verify profile, mass, and boundary-work closure; finite-amplitude uptake
  ($99.99\%$) and secretion ($5\times$) across $100\times$ 3D jumps verify exact stencil closure;
  independent SciPy BDF finite-volume references verify buffered equal-$D$, immobile-binder, and
  facilitated unequal-$D$ ($D_H = 16 D_B$) diffusion as well as neutral `finite_reservoir` end
  chambers.
- **Conservation, symmetry, and auditability:** mid-interval and boundary mass and free-energy
  ledgers close to machine rounding ($< 10^{-12}$ pJ through deep depletion down to
  $C/C_0 \sim 10^{-5}$); zero-uptake translation produces exact IEEE-754 zero change; reversed cell
  enumeration order preserves trajectories across two-cell and 32-cell overlapping swarms with
  coupled rotary motors, buffered cytosolic protons, and local reactions; two-plate capacitor
  charge closes $Q_c + Q_o = 0$ at $\phi_o \equiv 0$ with electroneutral counter-ion re-staging;
  `axis_totals` and `full_faces` readouts match exact discrete divergence; host and device windows
  agree bit for bit; checkpoints resume bit for bit at mid-interval and exchange boundaries; and an
  independent six-check raw-voxel auditor reconstructs port samples directly from saved voxel
  inventories.
- **Planted errors caught:** naive held-start pricing violating deep-depletion energy, unrescaled
  overlap failing positivity and the Second Law ($W_{\mathbf{v}} > 1$), naive $H$-proportional
  buffered debit yielding negative stencil heat, substituted maintained-bath traces caught by
  raw-voxel reconstruction, total-proton pricing shifting buffered proton-motive force, and every
  named definition-time, bind-time, and runtime refusal.
- **Static absence:** compiled graphs on non-field and lower-phase worlds match pre-landing
  baselines with zero diff.
- **Recorded evidence, with its scope:** Phase 1 through Phase 2d landings, moving-swimmer
  upgrades, box-contact geometry/memory hardening, and deterministic GPU FP64 admission (plus live
  NVIDIA L4 GPU `< 1e-12` parity vs CPU) are logged in [Progress](../../../../PROGRESS.md) (D491,
  D493, D494, D496, D497, D502, D540, D546, D547, D550). No qualification status level is claimed
  on this page.

## Status

<!-- generated: status -->

- **Status:** `landed`
- **Scope:** Landed on CPU and deterministic GPU FP64 (backend='gpu' strictly when XLA_FLAGS unambiguously sets --xla_gpu_deterministic_ops=true, D550; refused without flag) with independent non-builder reviews across FR-84 Phases 1 through 2d (D491-D502), moving-swimmer upgrades (D540), box-contact FMA/double-double geometry and linear-memory overlap hardening (D546, D547), and dynamic GPU analytical/grid exchange helpers (D550): conservative 3D ADI-CN diffusion, Law A* overlapping ports, buffered/charged voxels under uniform exterior potential phi_o = 0, face flux/finite-reservoir boundaries, increment storage, exact motor-event sub-stepping on a fixed field clock, Knuth (hi, lo) compensated restaging and outside balance across repeated contact, and physical 'box' contact across mesh sizes; cell_growth@1 and moving_slot_division@1 beside rotors stay CPU-only; leaves out spatially varying exterior potential, fluid advection, and buffered finite reservoirs; no pre-registered comparison yet.
- **Source:** [`docs/DECISIONS.md` (D550)](../../../DECISIONS.md#d550-native-gpu-swimmer-support-wave-1--deterministic-gpu-swimmer-gates-7d500b85f--8e56b0419-and-fr-89-detailed-balance-constitutive-modifiers-faa0f4fac--b527e9aa5-landed)
- **Scoped records:**
  - `landed` ([`docs/DECISIONS.md` (D491)](../../../DECISIONS.md#d491-visualizer-96e1ce174-ce2e02d62-and-fr-84-phase-1-2730fb2f3-tag-fr84-moving-field-phase1-landed-2026-12-09-landed-via-2-head-lane-a-full-src-stack-gate)): FR-84 Phase 1 disjoint neutral moving-cell 3D continuum field exchange landed on CPU.
  - `landed` ([`docs/DECISIONS.md` (D497)](../../../DECISIONS.md#d497-wave-2-landed-via-3-head-lane-a-full-src-stack-gate--fr-89-e4b1ed8a3-fr-88-0e8d3a4eb-and-fr-84-phase-2c-f0ad458b4)): FR-84 Phase 2c face-flux readouts and finite-reservoir boundary faces landed on CPU (following Phase 2a D494 and Phase 2b D496).
  - `landed` ([`docs/DECISIONS.md` (D502)](../../../DECISIONS.md#d502-engine-stack-1-landed--fr-84-phase-2d-increment-grid-851c4feb9-fr-65fr-73-phases-a0--a2-e0366122e-and-fr-91-liquid-replacement-beside-site-internalisation-3874113c8)): FR-84 Phase 2d increment-form 3D continuum grid storage landed with 2-round independent review.
  - `landed` ([`docs/DECISIONS.md` (D540)](../../../DECISIONS.md#d540-three-priority-moving-swimmer-upgrades--exact-motor-timing-4c3f536ce-compensated-restaging-accounting-eb075ed13-and-one-physical-box-contact-across-mesh-sizes-fe6bcd526-landed)): Exact motor-event sub-stepping on a fixed continuum field clock (field_substep_elapsed_s), Knuth (hi, lo) compensated restaging totals and static opt-in compensated outside balance (< 4.75e-20 fmol Water across repeated moving/stationary port contact), and physical 'box' contact footprint (FOOTPRINT_BOX = 3; 2 um cube across 2 um and 1 um meshes with 1D pre-merged unique overlaps and generalized Law A* competition) landed on CPU with independent non-builder reviews and full stack gate.
  - `landed` ([`docs/DECISIONS.md` (D547)](../../../DECISIONS.md#d547-23-dec-external-review-wave-a1-36fc5593a-f3d118f22--box-contact-geometrymemory-hardening-2nd-o2-machine-bacterial_flagellar_motor1-and-o2-validationatomic-publish-landed)): Compiled CPU JAX box-contact FMA sampling fix (D546), unified double-double box-contact geometry and translation hardening, and O(PK log(PK)) linear-memory footprints_overlap disjointness checks (D547) landed with independent non-builder audits and full Lane B stack gates.
  - `landed` ([`docs/DECISIONS.md` (D550)](../../../DECISIONS.md#d550-native-gpu-swimmer-support-wave-1--deterministic-gpu-swimmer-gates-7d500b85f--8e56b0419-and-fr-89-detailed-balance-constitutive-modifiers-faa0f4fac--b527e9aa5-landed)): Deterministic GPU FP64 admission (backend='gpu' strictly when XLA_FLAGS unambiguously sets --xla_gpu_deterministic_ops=true; refused without flag) plus dynamic GPU-compatible analytical (slope/band) and 3D grid sampling/uptake helpers landed with 3-round independent audit and live NVIDIA L4 GPU < 1e-12 parity vs CPU.

<!-- /generated -->

## Links

<!-- generated: links -->

- Declared in [`src/cells/operators/continuum_field_exchange.py`](../../../../src/cells/operators/continuum_field_exchange.py), class `ContinuumFieldExchange` (`cells.operators.continuum_field_exchange`).
- Runs in `cells.model.resolved_pump_composite@1`.
- Manifest entry: (operator, `cells.operator.continuum_field_exchange@1`), from `python -m cells declarations --out FILE` ([the format](../../DECLARATIONS_FORMAT.md)).
- In the Laws library: `select=laws:cells.operator.continuum_field_exchange@1`.

<!-- /generated -->

Further reading: [the Phase 1 design note](../../../MOVING_FIELD_EXCHANGE_DESIGN.md);
[the Phase 2 design note](../../../MOVING_FIELD_EXCHANGE_PHASE2_DESIGN.md);
[the composite](../../../PUMP_COMPOSITE.md).
