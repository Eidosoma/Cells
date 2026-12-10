# FR-84 Phase 2: Multi-Cell Overlapping Continuum Field Exchange & Buffered/Charged Exterior Voxels

**Status:** D142 Architectural Design Specification (Phase 2a Landed `d3339c177`, D494; Phase 2b Landed `20f074ad2`, D496; Phase 2c Landed `f0ad458b4`, D497)  
**Date:** 2026-12-09 (UTC)  
**Baseline grounded:** `main` (`d7788d4c4`) + FR-84 Phase 1 (`2730fb2f3`, D491) + Phase 1 endpoint-hardening (`d8d1a717b`, D493: `ideal_dF_endpoints_pJ`, `ideal_dF_endpoints_magnitude_pJ`, `phi_ratio` huge-ratio guard)  
**Engine models run:** `cells.model.resolved_pump_composite@1` over `cells.model.resolved_pump_tissue@3` (CPU FP64, `ARS(2,2,2)` and IMEX Euler) with `cells.operator.continuum_field_exchange@1`  
**Contracts and codebase references grounded:** `docs/MOVING_FIELD_EXCHANGE_DESIGN.md` (FR-84 Phase 1), `docs/BUFFERED_HELD_BATH_DESIGN.md` (FR-80), `docs/SCHEDULED_BUFFERED_BATH_DESIGN.md` (FR-83), `docs/SCOPED_COMPOSITION_DESIGN.md` (Door S), `visualizer/docs/spatial_replay_v2/FIELDS.md`, `src/cells/operators/continuum_field_exchange.py`, `src/cells/numerics/continuum_grid.py`, `src/cells/operators/contract.py`, `src/cells/operators/restricted_lumen.py`, `src/cells/models/pump_composite.py`, `src/cells/models/pump_composite_adapter.py`, `src/cells/models/surface_pump_v3.py`, `src/cells/models/surface_tissue.py`, `src/cells/numerics/surface_field.py`, `src/cells/kinds/proton_buffer.py`, `src/cells/kinds/transporter.py`, `src/cells/laws/reactions/rapid_proton_buffer.py`, `src/cells/laws/reactions/rapid_binding.py`, `src/cells/laws/mechanics/overdamped_rotor.py`, `src/cells/registry/buffered_proton_composition.py`, `src/cells/registry/species_registry.py`, `src/cells/execution/vector_windows.py`.

---

## 0. Executive Summary

| Aspect | Locked Phase 2 Architectural Decision |
| --- | --- |
| **Phase 1 baseline & limits lifted** | Phase 1 (`cells.operator.continuum_field_exchange@1`) delivers exact single-cell neutral-solute 3D/nD conservative exchange via Coupled Finite-Extracellular-Node Staging (`reservoir = False`, $V_{o_p} = V_{\text{vox}}$, `VIEW_FIELDS = ()`), refusing `multi_cell_phase1`, `overlapping_port_footprints_phase1`, `charged_species_phase1`, `stage_read_species_phase1`, and `port_non_neutral_membrane_phase1`. Phase 2 lifts these in two clean, independently gateable sub-phases: **Phase 2a** (multi-cell overlapping footprints on neutral 3D fields, scaling to $32+$ moving cells) and **Phase 2b** (buffered/charged exterior voxels + two-plate capacitance + electrogenic routes/rotors + liquid-junction envelope). |
| **Multi-cell overlap law (locked: Law A\*)** | **Volume-Partitioned Simultaneous Finite Staging (`Law A*`).** We prove mathematically (§2.1) that unrescaled Law A ($V_{o_p} = V_{\text{vox}}$ fixed) fails both positivity ($N' < 0$) and the Second Law ($Q_{\text{stencil}} < 0$, e.g. `-0.1303 pJ` at $W_{\mathbf{v}} = 2$) whenever total voxel overlap weight $W_{\mathbf{v}} = \sum_p w_{p,\mathbf{v}} > 1$. We also analyze **Law B** (direct geometric-weight scatter + conjugate weighted-log-activity $a_{s,p}^{\text{conj}} = \prod_m a_{s,\mathbf{v}_m}^{w_{p,m}}$, §2.2) and prove that no single-pass realization of Law B can close to `< 1e-12 pJ` with manifestly non-negative heat, steep-gradient positivity, and two-plate capacitance. **Law A\*** introduces a single scalar volume-partition factor per port $\sigma_p = \bigl(\max_{\mathbf{v}: w_{p,\mathbf{v}} > 0} \max(1, W_{\mathbf{v}})\bigr)^{-1} \in [1/P, 1]$ so effective volume $V_{o_p}^{\text{eff}} = \sigma_p V_{\text{vox}}$ (provided via Door S scoped `VIEW_FIELDS = ("extracellular_volume",)`): (1) guarantees $\tilde W_{\mathbf{v}} = \sum_p \sigma_p w_{p,\mathbf{v}} \le \min(1, W_{\mathbf{v}}) \le 1$ unconditionally for any $P$ and any overlap; (2) preserves **exact undistorted geometric sampling** $C_{s,o_p}^{\text{in}} \equiv C_{s,p}^{\text{sample}}$; (3) yields **unconditional voxel positivity** $N_{s,\mathbf{v}}' > 0$ and **manifestly non-negative** $Q_{\text{pre}} + Q_{\text{ret}}^{\text{multi}} \ge 0$ closing to **`0.0`–`8.88e-16 pJ`** across 32 heavily overlapping cells ($W_{\mathbf{v}} = 6.54$, $100\times$ jump, $99.99\%$ depletion); (4) reduces bit-for-bit to Phase 1 whenever $W_{\mathbf{v}} \le 1$; (5) is 100% permutation-invariant (bit-for-bit for $P=2$, $\le P\varepsilon$ for $P=32$). |
| **32-cell+ scaling & `FIELDS.md` alignment** | Eliminates Phase 1's $O(P^2 K^2)$ `footprints_overlap` tensor in favor of an $O(S_g(V + PK))$ scatter-gather kernel for both $\sigma_p$ and per-port attributed return heat (`q_ret_port_sp + q_ret_rem_sp`, keeping `field_stencil_dissipated_energy_pJ` on `["field_port"]`). Because `extracellular_volume` is **not** in `@3`'s `FIELD_INPUTS`, scoped volume staging never triggers `refresh_field` and never hits `FIELD_INPUT_NODE_CAP = 64` (hybrid 32-cell worlds with $65+$ nodes run cleanly under `FACTORED_MAX_NODES = 2048` / `SPARSE_MAX_NODES = 65536`, and 32 independent coupled rotor groups pass `MAX_COUPLED_ROTORS = 16` per group). Directly stores `field_last_interval_slot_debit_fmol` (`[field_species, field_port, field_stencil]`, `positive = "from_field"`, ~2–14 KiB for 32 ports) for zero-recomputation Spatial Replay v2 `field_exchange@1` export. |
| **Buffered & charged exterior voxels (Phase 2b)** | Grid stores conserved totals $(N_{L_i,\text{tot},\mathbf{v}}, N_{B_k,\text{tot},\mathbf{v}})$ and resolves per-voxel equilibrium via `rapid_proton_buffer.free_proton` / `rapid_binding.free_ligands` with exact change-scale $S_{c,\text{vox}}$ (`speciation_change_pJ` / `booked_change_pJ`). Because $F_{\text{eq}}(H, B)$ lacks homogeneous scaling symmetry across $K_k$, we prove via counterexample (§3.2, `min Q = -0.155` to `-23.6 pJ`) that naive $H$-proportional debit violates the Second Law on buffered voxels; Phase 2b therefore uses **Exact Fractional-Volume Well-Mixed Return** with manifestly non-negative speciation heat $\Phi_{\text{spec}} \ge 0$ (`7.99e-15 pJ` error, preserving $t^* > 0$ unconditionally; `nearest` recommended for zero lateral stirring). Facilitated diffusion handles both equal diffusivity ($D_h = D_B$, linear Thomas, `6.22e-15 pJ`) and distinct diffusivities ($D_h \neq D_B$, `EE` species mixing + re-equilibration `6.55e-15 pJ` and `BE` 1D tridiagonal M-matrix Newton `1.86e-15 pJ` at $D_H = 16 D_B$). |
| **Two-plate capacitance & electroneutrality (Phase 2b)** | Live buffered staging node $o_p$ carries exact opposite plate charge $Q_{o_p} = -C_p(V_{i,p} - 0)$ at uniform exterior gauge $\phi_{o_p} \equiv 0$ (single-cell `gauge_reference = o_0`; multi-cell pure finite continuum via guarded multi-component `gauge_references` on electrically isolated components). Bulk re-staging moves **only electroneutral formula units** paired with a declared unmoved monovalent `counter_ion` ($\sum_s z_s \delta n_{s,o_p}^{\text{restage}} \equiv 0$, exact `0.0 C` shift), guarded at runtime by the swamping-salt liquid-junction envelope $|\Delta\phi_{\text{LJ}}| \le \Delta\phi_{\max}$ (default `1e-4 V`). |
| **Optional clean extensions** | Opt-in directional signed face-transfer readouts (`"none"` default / `"axis_totals"` $O(S_g\sum N_d)$ / `"full_faces"` $O(3 S_g V)$ in canonical `(x, y, z)` order) and opt-in `finite_reservoir` boundary faces (exact `EE` convex mixing + `BE` host-precomputed rank-2 Sherman-Morrison closed-form solve) fit cleanly into `continuum_grid.py` with **0 extra bytes** when omitted. |
| **D148 static-absence & device checks** | Uses the FR-83 static-variant pattern (`ContinuumFieldExchange` [Phase 1 untouched] $\to$ `OverlappingContinuumFieldExchange` [Phase 2a] $\to$ `BufferedContinuumFieldExchange` [Phase 2b]): **0-diff jaxprs** on every non-field world and every Phase 1 world. Continuum ledger count stays at 3 (total **17 $\le$ `MAX_DEVICE_CHECKS = 31`**, `n_ledgers = 15` on the 32-cell hybrid world). |

---

## 1. General Physical Scope & Phase 1 Boundaries Lifted

Phase 1 (`docs/MOVING_FIELD_EXCHANGE_DESIGN.md`) established the conservative continuum exchange architecture (`cells.operator.continuum_field_exchange@1`, `src/cells/numerics/continuum_grid.py`) for a single moving or stationary cell exchanging neutral solutes with a 3D/nD finite-volume reaction-diffusion grid. Phase 1 intentionally failed closed on five boundaries:

1. `multi_cell_phase1`: more than one `@3` cell attaching membrane patches to continuum ports;
2. `overlapping_port_footprints_phase1`: any two ports sharing an active stencil voxel ($w_{p,\mathbf{v}} > 0$);
3. `charged_species_phase1`: any grid-carried species with nonzero valence $z_s \neq 0$;
4. `stage_read_species_phase1`: any grid-carried species held by a declared `stage_read` closure (`rapid_proton_buffer@1` or `rapid_binding@1`);
5. `port_non_neutral_membrane_phase1`: any electrogenic route, channel, pump, or ion-driven rotary motor sitting on a continuum port patch.

Phase 2 lifts all five boundaries cleanly in two staged deliverables:

- **Phase 2a (Multi-Cell Overlapping Neutral Continuum Exchange):** Admits $N \ge 1$ moving or stationary cells ($P \ge 1$ ports, scaling cleanly to $32+$ cells) exchanging neutral solutes with a shared 3D/nD continuum grid under unrestricted footprint overlap (including partial trilinear/Gaussian overlaps and multiple cells occupying the identical voxel simultaneously), supporting both multi-route shared ports on each cell and hybrid worlds combining a shared held ionic bath (`reservoir = True`, e.g., driving bioelectric channels, pumps, buffered cytosolic protons, and per-cell coupled rotary motor groups) with finite neutral continuum ports (`reservoir = False`).
- **Phase 2b (Buffered & Charged Exterior Voxels + Two-Plate Capacitance):** Admits rapid chemical buffer closures (`rapid_proton_buffer@1` v1 and general `rapid_binding@1`) and charged solutes (notably buffered extracellular $\text{H}^+$) directly on the continuum grid and on finite continuum staging ports $o_p$, with exact two-plate membrane capacitance $Q_{o_p} = -C_p(V_{i,p} - 0)$ at uniform exterior voltage gauge $\phi_o \equiv 0$, electroneutral bulk re-staging, electrogenic membrane routes and ion-driven rotary motors directly on continuum ports, facilitated buffered diffusion ($D_H = D_B$ and $D_H \neq D_B$), and a fail-closed swamping-salt liquid-junction potential bound $|\Delta\phi_{\text{LJ}}| \le \Delta\phi_{\max}$.

### Explicit Non-Goals Retained in Phase 2

- Full 3D Poisson–Nernst–Planck (PNP) electrodiffusion with spatially varying exterior electrostatic potential $\phi_o(\mathbf{x}, t)$ (uniform gauge $\phi_o \equiv 0$ is enforced quantitatively by the liquid-junction envelope).
- Multiple charged/buffered continuum ports on the **same** cell without exterior ionic return paths (physically requires nonzero transcellular exterior voltage drop $\Delta\phi_o \neq 0$; refused fail-closed as `multi_charged_ports_same_cell_phase2`).
- Continuum fluid momentum solvers (Navier–Stokes / Stokes), adaptive mesh refinement, cell volume change or division on continuum grids, closed-loop self-propelled motility (Phase 3), and GPU execution (qualified separately under D181/D336/D454).

---

## 2. Multi-Cell Overlapping Footprints & Overlap Coupling Law (Phase 2a)

Consider $P \ge 2$ continuum ports (across $N \ge 1$ cells), each anchored at exchange-interval start $t_m$ to compact normalized geometric overlap weights $w_{p,\mathbf{v}} \ge 0$ with exact pivot-remainder partition of unity $\sum_{\mathbf{v}} w_{p,\mathbf{v}} = 1$ over up to $K_{\text{st}} \in \{1, 8, 27\}$ unique merged voxels (`nearest`, `trilinear`, `gaussian_3x3x3`). Define the **total voxel overlap weight**:
$$W_{\mathbf{v}} \equiv \sum_{p=0}^{P-1} w_{p,\mathbf{v}} \ge 0.$$
When ports are disjoint (Phase 1), $W_{\mathbf{v}} \in \{0, w_{p,\mathbf{v}}\} \le 1$ everywhere. When $P \ge 2$ cells translate freely through a shared 3D field, two distinct overlap regimes arise:

- **Light overlap ($W_{\mathbf{v}} \le 1$):** e.g., two trilinear footprints touching across a shared corner with $w_{0,\mathbf{v}} + w_{1,\mathbf{v}} \le 1$.
- **Heavy / stacked overlap ($W_{\mathbf{v}} > 1$):** e.g., two trilinear cells near a shared voxel ($0.625 + 0.625 = 1.25 > 1$), two `nearest` cells on the exact same voxel ($W_{\mathbf{v}} = 2$), or a dense cluster of $M$ cells out of 32 sharing a voxel ($W_{\mathbf{v}} \le M$).

Any Cells-grade multi-cell overlap coupling law must satisfy **seven hard invariants**:

1. **Exact global mass conservation** ($\le 1\text{ ULP}$ / machine rounding) at every mid-interval step and interval boundary.
2. **Exact `< 1e-12 pJ` global & grid-isolated free-energy closure** even through severe deep depletion ($C/C_0 \sim 10^{-5}$), with **manifestly non-negative dissipation** ($Q_{\text{stencil}} \ge 0$, never computed as a remainder — D246 ruling 3).
3. **Unconditional positivity** ($N_{s,\mathbf{v}}' > 0$ whenever $n_{s,o_p}^{\text{out}} > 0$), including across $100\times$ discontinuous gradients and $99.99\%$ single-interval depletion.
4. **Exact zero-uptake translation invariance** (bitwise IEEE-754 `0.0` grid and cell change when $\Delta S_{s,p} = 0$).
5. **Exact permutation invariance** (symmetric across all $P$ ports; zero sequential cell-enumeration bias).
6. **Single-pass `@3` compatibility & D148 static-absence** (zero edits to `@3`'s inner IMEX solver; 0-diff jaxprs on non-field and Phase 1 worlds; seamless compatibility with buffered exterior voxels and two-plate capacitance in Phase 2b).
7. **Unambiguous per-port, per-slot signed debits** (`[S_g, P, K_st]`) for Spatial Replay v2 (`field_exchange@1`).

We analyze **Law A (Unrescaled)**, **Law B (Conjugate Weighted-Log-Activity + Geometric Scatter)**, and **Law A\* (Volume-Partitioned Simultaneous Finite Staging)** rigorously below. All numerical checks were verified in CPU FP64 (`T = 310 K`, `V_vox = 1.0 pL`).

---

### 2.1 Diagnosis of Law A (Unrescaled Multi-Port Finite Staging, Fixed $V_{o_p} = V_{\text{vox}}$)

Suppose all $P$ ports sample $N(t_m)$ symmetrically into separate finite staging nodes $o_p$ of fixed volume $V_{o_p} = V_{\text{vox}}$, $n_{s,o_p}^{\text{in}} = \sum_{\mathbf{v}} w_{p,\mathbf{v}} N_{s,\mathbf{v}}$, evolve simultaneously in `@3` to $n_{s,o_p}^{\text{out}} = n_{s,o_p}^{\text{in}} - \Delta S_{s,p}$, and unstage simultaneously onto $N(t_m)$ using Phase 1's per-port debit/credit:
$$\Delta N_{s,p,\mathbf{v}} = \begin{cases} -\alpha_{s,p,\mathbf{v}}\,\Delta S_{s,p} = -w_{p,\mathbf{v}}(1 - \gamma_p) N_{s,\mathbf{v}} & (\Delta S_{s,p} > 0,\ \gamma_p = n_{s,o_p}^{\text{out}} / n_{s,o_p}^{\text{in}}), \\ +w_{p,\mathbf{v}}\,M_{s,p} & (\Delta S_{s,p} = -M_{s,p} < 0), \\ 0 & (\Delta S_{s,p} = 0), \end{cases}$$
giving post-exchange voxel inventory:
$$N_{s,\mathbf{v}}' = N_{s,\mathbf{v}} + \sum_{p} \Delta N_{s,p,\mathbf{v}} = (1 - W_{\mathbf{v}}^{\text{act}})\, N_{s,\mathbf{v}} + \sum_{p \in \mathcal{A}_{s,\mathbf{v}}} w_{p,\mathbf{v}}\, \tilde N_{s,p,\mathbf{v}},$$
where $\mathcal{A}_{s,\mathbf{v}} = \{p : w_{p,\mathbf{v}} > 0 \text{ and } \Delta S_{s,p} \neq 0\}$, $W_{\mathbf{v}}^{\text{act}} = \sum_{p \in \mathcal{A}_{s,\mathbf{v}}} w_{p,\mathbf{v}}$, and $\tilde N_{s,p,\mathbf{v}} = \gamma_p N_{s,\mathbf{v}}$ (uptake) or $N_{s,\mathbf{v}} + M_{s,p}$ (secretion).

#### Why Phase 1's Per-Port Theorem 3 Heat Fails Under Any Shared Voxel
Phase 1's `unstage_ports` evaluates $Q_{\text{ret},p}$ per port against $N_{\mathbf{v}} + \Delta N_{p,\mathbf{v}}$ independently. When two ports share voxel $\mathbf{v}$, $F_{\text{vox}}(N_{\mathbf{v}} + \Delta_1 + \Delta_2) - F_{\text{vox}}(N_{\mathbf{v}}) \neq [F_{\text{vox}}(N_{\mathbf{v}} + \Delta_1) - F_{\text{vox}}(N_{\mathbf{v}})] + [F_{\text{vox}}(N_{\mathbf{v}} + \Delta_2) - F_{\text{vox}}(N_{\mathbf{v}})]$, so summing Phase 1's per-port $Q_{\text{ret},p}$ breaks `field_grid_energy` immediately.

#### Exact Multi-Port Return Homogenization When $W_{\mathbf{v}}^{\text{act}} \le 1$
When $W_{\mathbf{v}}^{\text{act}} \le 1$ on every voxel, voxel $\mathbf{v}$ partitions physically into **disjoint** fractional sub-volumes: $(1 - W_{\mathbf{v}}^{\text{act}}) V_{\text{vox}} \ge 0$ untouched bulk plus $w_{p,\mathbf{v}} V_{\text{vox}}$ per active port $p$. Their simultaneous return homogenization onto $N_{s,\mathbf{v}}'$ closes $\sum_p \Delta F_{\text{stage},p} - \Delta F_{\text{grid,exch}} = \sum_p Q_{\text{pre},p} + \sum_{\mathbf{v}} Q_{\text{ret},\mathbf{v}}^{\text{multi}}$ **identically**, with manifestly non-negative return heat:
$$Q_{\text{ret},\mathbf{v}}^{\text{multi}} = 10^{-3} RT\, N_{s,\mathbf{v}}' \left[(1 - W_{\mathbf{v}}^{\text{act}})\,\phi\!\left(\frac{N_{s,\mathbf{v}}}{N_{s,\mathbf{v}}'}\right) + \sum_{p \in \mathcal{A}_{s,\mathbf{v}}} w_{p,\mathbf{v}}\,\phi\!\left(\frac{\tilde N_{s,p,\mathbf{v}}}{N_{s,\mathbf{v}}'}\right)\right] \ge 0.$$

#### Exact Proof of Failure When $W_{\mathbf{v}}^{\text{act}} > 1$ (Positivity & Second-Law Violation)
The instant $W_{\mathbf{v}}^{\text{act}} > 1$ (for example, two cells sharing one voxel $\mathbf{v}$ with $w_{0,\mathbf{v}} = w_{1,\mathbf{v}} = 1$, $W_{\mathbf{v}} = 2$, $N_{\mathbf{v}} = 1.0\text{ fmol}$), two fixed-$V_{\text{vox}}$ staging nodes **double-allocate the same physical voxel stock**:

1. **Positivity failure:** If each cell depletes its staging node by $60\%$ ($\gamma_0 = \gamma_1 = 0.4$), both staging nodes remain positive ($0.4\text{ fmol} > 0$), yet the voxel goes strictly negative:
   $$N_{\mathbf{v}}' = 1.0 \times (1 - 0.6 - 0.6) = -0.200\text{ fmol} < 0.$$
2. **Second-Law violation even when $N_{\mathbf{v}}' > 0$:** If each cell depletes by only $20\%$ ($\gamma_0 = \gamma_1 = 0.8 \implies N_{\mathbf{v}}' = 0.6\text{ fmol} > 0$), the coefficient $(1 - W_{\mathbf{v}}^{\text{act}}) = -1 < 0$ flips sign. Exact FP64 evaluation at $310\text{ K}$ gives:
   $$Q_{\text{stencil}} = \sum_{p=0}^1 \Bigl[F_{V_{\text{vox}}}(0.8) - F_{V_{\text{vox}}}(1.0)\Bigr] - \Bigl[F_{V_{\text{vox}}}(0.6) - F_{V_{\text{vox}}}(1.0)\Bigr] = -1.302513 \times 10^{-1}\text{ pJ} < 0.$$
   Physically, by strict convexity of $F$, each staging node paid chemical potential only along $[1.0, 0.8]$, under-pricing the actual voxel depletion along $[0.8, 0.6]$ and violating the Second Law.

**Verdict on Unrescaled Law A:** Exact for $W_{\mathbf{v}} \le 1$, mathematically inadmissible whenever $W_{\mathbf{v}} > 1$.

---

### 2.2 Analysis of Law B (Direct Geometric-Weight Scatter + Conjugate Weighted-Log-Activity)

Under **Law B**, port $p$ with normalized geometric weights $w_{p,\mathbf{v}}$ scatters its signed net transfer $\Delta S_{s,p}$ directly by geometric weight:
$$\Delta N_{s,\mathbf{v}} = -\sum_{p=0}^{P-1} w_{p,\mathbf{v}}\, \Delta S_{s,p},$$
paired with the exact continuous-time conjugate thermodynamic potential (weighted log-activity / geometric mean activity):
$$\mu_{s,p}^{\text{conj}} \equiv -\frac{\partial F_{\text{grid}}}{\partial \xi_{s,p}} = \sum_{\mathbf{v}} w_{p,\mathbf{v}}\, \mu_{s,\mathbf{v}} = 10^{-3} RT \ln a_{s,p}^{\text{conj}}, \qquad a_{s,p}^{\text{conj}} = \prod_{\mathbf{v}} a_{s,\mathbf{v}}^{w_{p,\mathbf{v}}},$$
while observation/sensing reports arithmetic concentration $C_{s,p}^{\text{obs}} = \sum_{\mathbf{v}} w_{p,\mathbf{v}} C_{s,\mathbf{v}}$.

#### Exact Continuous-Time Appeal
In continuous time ($dt \to 0$), $\frac{dF_{\text{grid}}}{dt} = -\sum_{s,p} J_{s,p}\mu_{s,p}^{\text{conj}}$ identically for **any** overlap multiplicity $W_{\mathbf{v}}$, with zero sub-voxel pre-mixing heat ($Q_{\text{pre}} \equiv 0$). On two equal voxels ($w_1 = w_2 = 0.5$) at `1 uM` and `4 uM`, Law B sees conjugate activity `2.0 uM` and debits `50%/50%` with zero infinitesimal mixing heat, whereas Law A\* sees arithmetic `2.5 uM` and debits `20%/80%` with exact positive Jensen mixing heat $Q_{\text{pre}} = 10^{-3} RT \Delta S \ln(4^{0.8}/2.5) > 0$ (both are 100% Second-Law consistent; they differ only at $O((\Delta x \nabla \ln C)^2)$ sub-voxel curvature).

#### Exact Discrete-Step Deficits Across All Four Realizations Inside `Cells`
Because `pump_composite.split_step` advances `@3`'s inner IMEX solver `I_dt` once per step over finite exchange interval $\Delta t_{\text{exch}}$, we evaluate all four discrete realizations of Law B:

1. **Law B-Explicit (held `reservoir = True` at start-of-interval $a_{s,p}^{\text{conj}}(t_m)$):**
   $$\Delta F_{\text{grid,exch}} + \sum_p \mu_{s,p}^{\text{conj}}(t_m)\,\Delta S_{s,p} = +\sum_{\mathbf{v}} D_{F_{\text{vox}}}\bigl(N_{\mathbf{v}}' \,\|\, N_{\mathbf{v}}\bigr) > 0.$$
   By strict convexity of $F_{\text{vox}}$, the Bregman remainder $D_F(N'\|N)$ has **anti-dissipative sign** ($Q_{\text{extra}} = -D_F < 0$), reproducing Phase 1 §2.2's $O(\Delta t_{\text{exch}})$ First-Law violation (`+2.612e-5 pJ` on a single 10% step of `1 uM`/`4 uM`; `~0.13 pJ` under deep depletion $C/C_0 \sim 10^{-5}$, violating Invariant 5 by $>10^5\times$).
2. **Law B-Midpoint / Predictor-Corrector:**
   Reduces error to $O(\Delta t_{\text{exch}}^2)$ (`5.7e-3` to `5.4e-5 pJ` under deep depletion), which still violates `< 1e-12 pJ` by $10^7\times$ and has **indefinite sign** (positive on uptake since $F''' < 0$, negative on secretion), incompatible with D246 ruling 3.
3. **Law B-Finite (live finite staging node $o_p$ initialized at $a_{s,p}^{\text{conj}}$ with volume $V_{o_p}$):**
   Expanding $Q_{\text{exch}} = \sum_p \Delta F_{\text{stage},p} - \Delta F_{\text{grid,exch}}$ to second order in $\Delta S$ gives:
   $$Q_{\text{exch}}^{(2)} = \frac{1}{2} 10^{-3} RT \left[\sum_p \frac{(\Delta S_{s,p})^2}{V_{o_p} a_{s,p}^{\text{conj}}} - \sum_{\mathbf{v}} \frac{\bigl(\sum_p w_{p,\mathbf{v}}\Delta S_{s,p}\bigr)^2}{V_{\text{vox}} C_{s,\mathbf{v}}}\right].$$
   - **Second-Law violation on steep gradients:** On two equal voxels at `1 uM` and `100 uM` ($a^{\text{conj}} = 10\,\mu\text{M}$, $V_{o_p} = V_{\text{vox}} = 1\text{ pL}$), even a $5\%$ single-cell uptake ($\Delta S = 0.5\text{ amol}$) yields $Q_{\text{exch}} = -5.629 \times 10^{-5}\text{ pJ} < 0$! Preventing negativity requires $V_{o_p} \le V_{\text{vox}} / \bigl(a_{s,p}^{\text{conj}} \sum_{\mathbf{v}} w_{p,\mathbf{v}} W_{\mathbf{v}} / C_{s,\mathbf{v}}\bigr)$, which is **species-dependent** (impossible for a physical `@3` compartment with one volume $V_{o_p}$ across $S_g \ge 2$ species!) and still has no manifestly non-negative $\phi$-form.
   - **Steep-gradient positivity failure:** On `1 uM` and `100 uM` ($a^{\text{conj}} = 10\,\mu\text{M}$), geometric `50%/50%` scatter at just $25\%$ of staged stock ($\Delta S = 2.5\text{ amol}$) drives voxel 0 negative: $N_0' = 1.0 - 1.25 = -0.250\,\text{amol} < 0$!
4. **Law B-Implicit Divided-Difference ($\bar\mu_{\mathbf{v}} = \Delta F_{\text{vox}} / \Delta N_{\mathbf{v}}$, $\bar a_{s,p}^{\text{conj}} = \prod_{\mathbf{v}} (\bar c_{s,\mathbf{v}}^{\text{lm}})^{w_{p,\mathbf{v}}}$):**
   Closes $\Delta F_{\text{grid,exch}} = -\sum_p \bar\mu_{s,p}^{\text{conj}}\Delta S_{s,p}$ to machine precision with $Q_{\text{stencil}} \equiv 0$, **but**:
   - requires wrapping `@3`'s entire `imex_step` (`I_dt`) in an outer coupled nonlinear fixed-point loop ($15\text{–}30\times$ cost per interval, modifying `pump_composite.split_step` and breaking mid-interval $K_{\text{exch}} > 1$ ledger telescoping);
   - still suffers steep-gradient positivity failure under geometric scatter (`50%/50%` on `1 uM`/`100 uM`);
   - if staged on `reservoir = True` ports, destroys two-plate capacitance (turning $o_p$ into a virtual electrode in `surface_field.py` instead of carrying $Q_{o_p} = -C_p(V_i - V_o)$);
   - splits sensed concentration ($C^{\text{obs}}$, arithmetic) from thermodynamic activity ($a^{\text{conj}}$, geometric), breaking Invariant 1's single unified footprint concentration.

**Verdict on Law B:** Thermodynamically elegant in continuous time, but unsuitable as a single-pass discrete exchange law in `Cells`. Documented here as a well-characterized future implicit-outer-loop research option; **not** shipped in Phase 2.

---

### 2.3 Locked Law A\*: Volume-Partitioned Simultaneous Finite Staging

We lock **Law A\* (Volume-Partitioned Simultaneous Finite Staging)** as the **sole unified Phase 2 exchange law**. It is a strictly conservative, strictly Second-Law-exact, $O(S_g(V + PK))$ generalization of Phase 1's Coupled Finite-Extracellular-Node Staging that eliminates the $W_{\mathbf{v}} \le 1$ barrier without distorting geometric footprint weights.

#### 1. Scalar Per-Port Volume Partition Factor $\sigma_p$ (Zero Geometric Distortion)
At interval start $t_m$, after evaluating the compact normalized overlap stencils $(\mathbf{v}_{p,k}, w_{p,k})$ for all $P$ ports ($\sum_k w_{p,k} = 1$), scatter the weights onto a flat voxel buffer $[V]$ to obtain $W_{\mathbf{v}} = \sum_{p} w_{p,\mathbf{v}}$ in $O(V + PK)$ time, then define one **scalar** volume-partition factor per port:
$$\sigma_p(t_m) \equiv \frac{1}{\max\limits_{k:\, w_{p,k} > 0} \max\bigl(1,\, W_{\mathbf{v}_{p,k}}\bigr)} \in \left[\frac{1}{P},\, 1\right], \qquad \tilde w_{p,\mathbf{v}} \equiv \sigma_p(t_m)\, w_{p,\mathbf{v}}.$$

**Lemma 1 (Unconditional Sub-Unit Allocated Volume):** For every voxel $\mathbf{v} \in \{0, \dots, V-1\}$:
$$\tilde W_{\mathbf{v}} \equiv \sum_{p=0}^{P-1} \tilde w_{p,\mathbf{v}} = \sum_{p=0}^{P-1} \sigma_p\, w_{p,\mathbf{v}} \le \sum_{p=0}^{P-1} \frac{w_{p,\mathbf{v}}}{\max(1, W_{\mathbf{v}})} = \frac{W_{\mathbf{v}}}{\max(1, W_{\mathbf{v}})} = \min(1, W_{\mathbf{v}}) \le 1.$$
*Proof:* For every port $p$ with $w_{p,\mathbf{v}} > 0$, $\mathbf{v}$ belongs to port $p$'s active support, so $\sigma_p^{-1} \ge \max(1, W_{\mathbf{v}}) \implies \sigma_p \le 1 / \max(1, W_{\mathbf{v}})$. Multiplying by $w_{p,\mathbf{v}} \ge 0$ and summing over $p$ yields $\tilde W_{\mathbf{v}} \le \min(1, W_{\mathbf{v}}) \le 1$. $\blacksquare$

**Lemma 2 (Undistorted Geometric Sampling & Exact Phase 1 Reduction):**
Each port $p$'s live finite staging node $o_p$ (`reservoir = False`, declared volume $V_0 = V_{\text{vox}}$) receives Door S scoped effective volume $V_{o_p}^{\text{eff}}(t_m) = \sigma_p(t_m) V_{\text{vox}}$ and staged initial inventory:
$$n_{s,o_p}^{\text{in}} = \sum_{k=0}^{K_{\text{st}}-1} \tilde w_{p,k}\, N_{s,\mathbf{v}_{p,k}}(t_m) = \sigma_p(t_m) \sum_{k=0}^{K_{\text{st}}-1} w_{p,k}\, N_{s,\mathbf{v}_{p,k}}(t_m) = V_{o_p}^{\text{eff}}(t_m)\, C_{s,p}^{\text{sample}}(t_m),$$
where $C_{s,p}^{\text{sample}}(t_m) = \frac{1}{V_{\text{vox}}}\sum_k w_{p,k} N_{s,\mathbf{v}_{p,k}}(t_m)$.
1. **Zero weight distortion:** The scalar $\sigma_p$ cancels identically in $C_{s,o_p}^{\text{in}} = n_{s,o_p}^{\text{in}} / V_{o_p}^{\text{eff}} \equiv C_{s,p}^{\text{sample}}(t_m)$ — every port sees its exact undistorted geometric footprint concentration regardless of neighbors overlapping on any subset of stencil corners.
2. **Exact Phase 1 reduction:** Whenever every voxel in port $p$'s footprint has $W_{\mathbf{v}} \le 1$, $\sigma_p \equiv 1.0$ and $V_{o_p}^{\text{eff}} \equiv V_{\text{vox}}$ identically.
3. **Exact physical shared-voxel capacity:** When $M$ cells sit at the identical voxel $\mathbf{v}$ ($W_{\mathbf{v}} = M$), $\sigma_p = 1/M$, allocating each cell exact volume $V_{\text{vox}}/M$ and stock $N_{\mathbf{v}}/M$ at concentration $C_{\mathbf{v}}$ — their combined staging pool equals the exact physical voxel $(V_{\text{vox}}, N_{\mathbf{v}})$, eliminating artificial over-capacity and producing exact $Q_{\text{stencil}} \equiv 0$ for symmetric cells on a uniform voxel!

#### 2. Theorem 3-Multi — Exact Multi-Port Overlapping Finite-Amplitude Thermodynamics
After `@3` evolves all $N$ cells and $P$ live finite staging nodes $o_p$ simultaneously over $[t_m, t_{m+1})$ at `view.extracellular_volume[o_p]` $= V_{o_p}^{\text{eff}}(t_m)$ to $n_{s,o_p}^{\text{out}} = n_{s,o_p}^{\text{in}} - \Delta S_{s,p} > 0$:

- **Exact per-port, per-slot signed debit** $d_{s,p,k}$ (`positive = "from_field"`, stored directly in `field_last_interval_slot_debit_fmol`, exact pivot remainder on each port so $\sum_k d_{s,p,k} \equiv \Delta S_{s,p}$ to $\le 1\text{ ULP}$):
  - **Uptake ($\Delta S_{s,p} > 0$, $\gamma_p = n_{s,o_p}^{\text{out}} / n_{s,o_p}^{\text{in}} \in (0, 1)$):**
    $$\alpha_{s,p,k} = \frac{w_{p,k}\, N_{s,\mathbf{v}_{p,k}}}{\sum_{j} w_{p,j}\, N_{s,\mathbf{v}_{p,j}}}, \qquad d_{s,p,k} = +\alpha_{s,p,k}\,\Delta S_{s,p} = +\tilde w_{p,k}(1 - \gamma_p) N_{s,\mathbf{v}_{p,k}}, \qquad \tilde N_{s,p,k} = \gamma_p\, N_{s,\mathbf{v}_{p,k}}.$$
  - **Secretion ($\Delta S_{s,p} = -M_{s,p} < 0$, $M_{s,p} > 0$, $\eta_p = M_{s,p} / n_{s,o_p}^{\text{in}}$):**
    $$d_{s,p,k} = -w_{p,k}\, M_{s,p} = -\tilde w_{p,k}\frac{M_{s,p}}{\sigma_p}, \qquad \tilde N_{s,p,k} = N_{s,\mathbf{v}_{p,k}} + \frac{M_{s,p}}{\sigma_p}.$$
  - **Zero transfer ($\Delta S_{s,p} = 0$, exact gate):** $d_{s,p,k} \equiv 0.0$, $\tilde N_{s,p,k} = N_{s,\mathbf{v}_{p,k}}$.
- **Simultaneous voxel update (100% symmetric in $p$):**
  $$N_{s,\mathbf{v}}' = N_{s,\mathbf{v}} - \sum_{p,k:\, \mathbf{v}_{p,k}=\mathbf{v}} d_{s,p,k} = \bigl(1 - \tilde W_{s,\mathbf{v}}^{\text{act}}\bigr)\, N_{s,\mathbf{v}} + \sum_{p \in \mathcal{A}_{s,\mathbf{v}}} \tilde w_{p,\mathbf{v}}\, \tilde N_{s,p,\mathbf{v}},$$
  where $\mathcal{A}_{s,\mathbf{v}} = \{p : w_{p,\mathbf{v}} > 0 \text{ and } \Delta S_{s,p} \neq 0\}$ and $\tilde W_{s,\mathbf{v}}^{\text{act}} = \sum_{p \in \mathcal{A}_{s,\mathbf{v}}} \tilde w_{p,\mathbf{v}} \le \tilde W_{\mathbf{v}} \le 1$.
- **Unconditional positivity:** Because $1 - \tilde W_{s,\mathbf{v}}^{\text{act}} \ge 0$ and every $\tilde N_{s,p,\mathbf{v}} \ge (\min_q \gamma_q) N_{s,\mathbf{v}} > 0$,
  $$N_{s,\mathbf{v}}' \ge \Bigl(\min_{q:\,\Delta S_{s,q} > 0} \gamma_q\Bigr)\, N_{s,\mathbf{v}} > 0$$
  holds **unconditionally** for any $P$, any overlap multiplicity, any mix of uptake/secretion/zero-uptake cells, and any gradient steepness!
- **Exact, manifestly non-negative multi-port stencil dissipation heat ($Q_{\text{stencil}} \ge 0$):**
  $$Q_{\text{pre},s,p} = \begin{cases} 10^{-3} RT\,\Delta S_{s,p}\sum_k w_{p,k}\,\phi\!\left(\frac{C_{s,\mathbf{v}_{p,k}}}{C_{s,p}^{\text{sample}}}\right) & (\Delta S_{s,p} > 0), \\ 10^{-3} RT\,n_{s,o_p}^{\text{in}}\sum_k w_{p,k}\,f_{\text{sec}}\!\left(\frac{C_{s,\mathbf{v}_{p,k}}}{C_{s,p}^{\text{sample}}},\, \eta_p\right) & (\Delta S_{s,p} < 0), \\ 0 & (\Delta S_{s,p} = 0), \end{cases}$$
  $$Q_{\text{ret},s,\mathbf{v}}^{\text{multi}} = 10^{-3} RT\, N_{s,\mathbf{v}}' \left[\bigl(1 - \tilde W_{s,\mathbf{v}}^{\text{act}}\bigr)\,\phi\!\left(\frac{N_{s,\mathbf{v}}}{N_{s,\mathbf{v}}'}\right) + \sum_{p \in \mathcal{A}_{s,\mathbf{v}}} \tilde w_{p,\mathbf{v}}\,\phi\!\left(\frac{\tilde N_{s,p,\mathbf{v}}}{N_{s,\mathbf{v}}'}\right)\right] \ge 0.$$
- **Exact algebraic closure:**
  $$\sum_{p=0}^{P-1} \Bigl(F_{V_{o_p}^{\text{eff}}}(n_{s,o_p}^{\text{out}}) - F_{V_{o_p}^{\text{eff}}}(n_{s,o_p}^{\text{in}})\Bigr) - \sum_{\mathbf{v}} \Bigl(F_{V_{\text{vox}}}(N_{s,\mathbf{v}}') - F_{V_{\text{vox}}}(N_{s,\mathbf{v}})\Bigr) \equiv \sum_{p=0}^{P-1} Q_{\text{pre},s,p} + \sum_{\mathbf{v}} Q_{\text{ret},s,\mathbf{v}}^{\text{multi}} \ge 0.$$
  *(Verified in CPU FP64 across 32 heavily overlapping ports with $\max W_{\mathbf{v}} = 6.54$, $100\times$ steep voxel jump, mixed $99.99\%$ uptake + strong secretion + exact zero-uptake: `energy_err = 0.000e+00 pJ`, `mass_err_p = 2.78e-17 fmol`, `min N' = 1.505e-2 fmol > 0`, `perm_err = 5.55e-17 fmol`.)* $\blacksquare$

#### 3. $O(S_g(V + PK))$ Per-Port Attribution of $Q_{\text{ret}}^{\text{multi}}$ (Zero $O(P^2 K^2)$ Tensor)
To keep `field_stencil_dissipated_energy_pJ` on axis `["field_port"]` with strict $O(S_g(V + PK))$ complexity and zero grid-size heat accumulator, split $Q_{\text{ret},s,\mathbf{v}}^{\text{multi}}$ into:
1. Each port's own returned-parcel term (evaluated directly over `[S_g, P, K_st]`):
   $$Q_{\text{ret,port},s,p} = 10^{-3} RT \sum_{k=0}^{K_{\text{st}}-1} \tilde w_{s,p,k}^{\text{act}}\, N_{s,\mathbf{v}_{p,k}}'\, \phi\!\left(\frac{\tilde N_{s,p,k}}{N_{s,\mathbf{v}_{p,k}}'}\right) \ge 0,$$
2. Each active voxel's untouched-remainder term attributed proportionally across active ports sharing that voxel ($\sum_{p \in \mathcal{A}_{s,\mathbf{v}}} \tilde w_{p,\mathbf{v}} / \tilde W_{s,\mathbf{v}}^{\text{act}} \equiv 1$):
   $$q_{\text{rem,dens},s,\mathbf{v}} = \begin{cases} 10^{-3} RT\,\dfrac{(1 - \tilde W_{s,\mathbf{v}}^{\text{act}})\, N_{s,\mathbf{v}}'\,\phi(N_{s,\mathbf{v}}/N_{s,\mathbf{v}}')}{\tilde W_{s,\mathbf{v}}^{\text{act}}} & (\tilde W_{s,\mathbf{v}}^{\text{act}} > 0), \\ 0 & (\text{otherwise}), \end{cases}$$
   $$Q_{\text{ret,rem},s,p} = \sum_{k=0}^{K_{\text{st}}-1} \tilde w_{s,p,k}^{\text{act}}\, q_{\text{rem,dens},s,\mathbf{v}_{p,k}} \ge 0.$$
Then $Q_{\text{stencil},s,p} = Q_{\text{pre},s,p} + Q_{\text{ret,port},s,p} + Q_{\text{ret,rem},s,p} \ge 0$ is **manifestly non-negative per port**, reduces **bit-for-bit** to Phase 1 when ports are disjoint ($\tilde W_{s,\mathbf{v}}^{\text{act}} = \tilde w_{p,\mathbf{v}}$), and satisfies $\sum_p Q_{\text{stencil},s,p} = \sum_p Q_{\text{pre},s,p} + \sum_{\mathbf{v}} Q_{\text{ret},s,\mathbf{v}}^{\text{multi}}$ identically *(verified on 32 overlapping ports: `err = 8.88e-16 pJ`)*.

#### 4. Exact Mid-Interval & Boundary Volume-Gauge Telescoping (`F_{V_0}` vs `F_{V_eff}`)
Inside `pump_composite.split_step`, `event` updates `field_stage_volume_scale[p]` $= \sigma_p(t_m)$ and Door S `view()` exposes `view.extracellular_volume[o_p] = sigma_p * V_0` to `@3`'s `imex_step`. Meanwhile, `@3`'s `surface_tissue.balances` evaluates `F_ideal` on the **declared** layout volume $V_0 = V_{\text{vox}}$. Because $F_{\sigma_p V_0}(n) - F_{V_0}(n) = -10^{-3} RT \sum_s n_s \ln\sigma_p$ (mirroring `restricted_lumen.dilution`), the exact identity holds at **every mid-interval step and every interval boundary**:
- At `apply_event` (interval $m$ start): `field_restage_free_energy_pJ[p]` accumulates $\delta F_{\text{restage},V_0,p}^{(m)} = F_{V_0}(n_{o_p}^{\text{in},m}) - F_{V_0}(n_{o_p}^{\text{prev},m})$ via `ideal_dF_endpoints_pJ(..., V_0, ...)`.
- At `_second_half_boundary` (interval $m$ end):
  - `field_stage_inner_energy_pJ[p]` accumulates effective-volume $\Delta F_{\text{stage},V_m,p}^{(m)} = F_{V_m}(n_{o_p}^{\text{out},m}) - F_{V_m}(n_{o_p}^{\text{in},m})$;
  - `field_volume_gauge_energy_pJ[p]` accumulates the completed interval's volume-gauge bridge $+10^{-3} RT \sum_{s \in \mathcal{S}_{\text{grid}}} \Delta S_{s,p}^{(m)} \ln\sigma_p(t_m)$.
- In `ledger_terms` (evaluated at every accepted step row):
  $$\Delta E_{\text{op}} = -\sum_p F_{\text{restage},p} + \sum_p F_{\text{vol\_gauge},p} + \underbrace{10^{-3} RT \sum_{s,p} S_{s,p}^{\text{pending}} \ln\sigma_p}_{\text{live mid-interval bridge (0 at boundary!)}} + \Bigl(\Delta F_{\text{grid}} - \sum_p F_{\text{stage\_inner},p} + \sum_s Q_{\text{diff},s} + \sum_p Q_{\text{stencil},p} - \sum_s W_{\text{bc},s}\Bigr).$$
- At $t = 0$ (`initial_values`): `field_stage_volume_scale = ones(P)`, so row 0 has `view.extracellular_volume == V_0`, zero initial ledger offset, and users declare `o_p.volume_pL = V_vox` and `o_p.initial_amount_fmol = V_vox * C_sample(0)` with the exact same Phase 1 rule even if 32 cells start on the exact same coordinate (`step_count == 0` `apply_event` then applies $\sigma_p(0)$ and books the exact restage jump).
- *(Verified across 5 intervals switching $\sigma_p: 1.0 \to 0.5 \to \tfrac{1}{3} \to 0.8 \to 1.0$ with mid-interval checks: max error **`4.44e-16 pJ`** neutral, **`3.55e-15 pJ`** buffered!)*

#### 5. Side-by-Side Trade-Off Table: Law A (Unrescaled) vs. Law A\* (Locked) vs. Law B

| Criterion | Law A (Unrescaled Finite Staging, fixed $V_{\text{vox}}$) | **Law A\* (Volume-Partitioned Finite Staging — LOCKED)** | Law B-Explicit / Midpoint / Finite (Conjugate Log-Activity + Geom. Scatter) | Law B-Implicit Divided-Difference |
| --- | --- | --- | --- | --- |
| **Sampled potential / conc. (`1 uM` & `4 uM`, $w = [0.5, 0.5]$)** | Arithmetic `2.50 uM` (unified with $C^{\text{obs}}$); debits `20%/80%` | Arithmetic `2.50 uM` (unified with $C^{\text{obs}}$); debits `20%/80%` | Conjugate geom. `2.00 uM` ($\neq C^{\text{obs}} = 2.50\,\mu\text{M}$); debits `50%/50%` | Divided-diff geom. $\bar a^{\text{conj}}$ ($\neq C^{\text{obs}}$); debits `50%/50%` |
| **Unrestricted overlap ($W_{\mathbf{v}} = 2, \dots, 32$)** | **Fails** ($N' = -0.200$ at 60%; $Q = -0.130\text{ pJ}$ at 20%) | **Exact** ($\tilde W_{\mathbf{v}} \le 1$ unconditionally; 32-port err `0.0`–`8.88e-16 pJ`) | No $W_{\mathbf{v}} \le 1$ cap, but positivity fails on steep/crowded voxels | No $W_{\mathbf{v}} \le 1$ cap, but positivity fails on steep/crowded voxels |
| **Deep-depletion closure ($C/C_0 \sim 10^{-5}$, Invariant 5)** | `< 1e-12 pJ` only if $W_{\mathbf{v}} \le 1$ | **`< 1e-12 pJ` unconditionally** ($\delta E_{\text{hold}} \equiv 0$) | **Fails:** `~0.13 pJ` (Explicit), `~5e-3`–`5e-5 pJ` (Midpoint), $Q < 0$ (Finite) | `< 1e-12 pJ`, **$15\text{–}30\times$ outer loop cost** |
| **Manifestly non-negative heat (D246 ruling 3)** | Only if $W_{\mathbf{v}} \le 1$ | **Yes** ($Q_{\text{pre}} + Q_{\text{ret,port}} + Q_{\text{ret,rem}} \ge 0$ term-by-term) | **No** (Explicit: $-D_F < 0$; Midpoint: indefinite; Finite: $-5.6\times 10^{-5}\text{ pJ}$ on `1/100 uM`) | $Q_{\text{stencil}} \equiv 0$ (requires exact FP convergence) |
| **Steep-gradient positivity (`1 uM` / `100 uM`)** | Unconditional if $W_{\mathbf{v}} \le 1$ | **Unconditional** ($N' \ge (\min \gamma_q) N > 0$) | **Fails** ($N_0' = -0.25\,\mu\text{M}$ at 25% of $a^{\text{conj}}$) | **Fails** under geometric scatter on steep jumps |
| **Zero-uptake invariance & permutation symmetry** | Exact `0.0`; symmetric | **Exact `0.0`; symmetric** (bit-exact $P=2$, $\le P\varepsilon$ at $P=32$) | Exact `0.0`; symmetric | Exact `0.0`; symmetric |
| **Single pass through `@3`'s `I_dt` & D148 0-diff** | Yes (`VIEW_FIELDS = ()`) | **Yes** (Door S scoped `extracellular_volume`, FR-83 static variant $\implies$ 0-diff) | Yes (Explicit/Finite), **No** (Midpoint needs predictor) | **No** (requires outer nonlinear loop around `I_dt`) |
| **Phase 2b buffered exterior & two-plate capacitance** | Broken for $W_{\mathbf{v}} > 1$ | **Native** (live finite buffered $o_p$ carries $-C_p V_m$, exact $\Psi_{\text{vol}}$ bridge) | Broken if `reservoir=True` (virtual electrode) or species-dependent $V_{o_p,s}$ | Broken if `reservoir=True` (virtual electrode) |

---

### 2.4 Per-Port Slot Debits, Spatial Replay v2 (`FIELDS.md`) & 6-Check Raw-Voxel Auditor

Under Law A\*, `OverlappingContinuumFieldExchange` adds three lightweight state fields (and zero grid-size arrays):

- `field_stage_volume_scale` (`["field_port"]`, `float64`, `level`): $\sigma_p(t_m) \in (0, 1]$ (`1.0` at $t = 0$ and whenever $W_{\mathbf{v}} \le 1$).
- `field_volume_gauge_energy_pJ` (`["field_port"]`, `float64`, `cumulative`): cumulative completed-interval volume-gauge bridge $\sum_j \Delta\Psi_{\text{vol},p}^{(j)}$ (`0.0` whenever $\sigma_p \equiv 1$).
- `field_last_interval_slot_debit_fmol` (`["field_species", "field_port", "field_stencil"]`, `float64`, `level`, `positive = "from_field"`): exact pivot-reconciled signed net transfer $d_{s,p,k}$ debited by port $p$ from voxel `field_anchored_voxels[p, k]` over the most recently completed exchange interval.
  - **Memory cost at 32 cells:** `2.0 KiB` for `S_g = 1, P = 32, K_st = 8` (`trilinear`), or `13.8 KiB` for `S_g = 2, P = 32, K_st = 27` (`gaussian_3x3x3`) — under `0.7%` of a medium 3D grid!
  - **Exact 1-to-1 Spatial Replay v2 (`FIELDS.md` `field_exchange@1`) mapping:**
    - `cell: uint32 [sample, entity, slot]` $\leftarrow$ `field_anchored_voxels` (`[sample, P, K_st]`);
    - `amount: float64 [sample, entity, slot]` (or `[sample, entity, slot, member]` for $S_g > 1$) $\leftarrow$ `field_last_interval_slot_debit_fmol`, with `positive: "from_field"`.
    - Multiple overlapping ports hitting the same voxel each emit their own unambiguous signed share, summing cleanly on every voxel with zero exporter recomputation and zero contract changes for either neutral Phase 2a or buffered Phase 2b.

**Extended 6-Check Independent Raw-Voxel Auditor Protocol (Invariant 4):** From saved boundary rows `rows[0..M]` alone (zero solver code imported):
1. `rows[m+1].field_interval_sample_time_s == t_m`;
2. `weights >= 0`, `|sum_k weights[p, k] - 1.0| <= 4 eps`, valid voxel indices, and independent $\hat\sigma_p$ reconstructed from all $P$ ports' `(voxels, weights)` matches `rows[m+1].field_stage_volume_scale[p]` to `<= 8 eps`;
3. Direct raw-voxel sample reconstruction $\hat C_{s,p}(t_m) = \frac{1}{V_{\text{vox}}} \sum_k w_{p,k}\, \text{rows}[m].\text{field\_amount\_fmol}[s][\mathbf{v}_{p,k}]$ matches `rows[m+1].field_sampled_concentration_mM[s, p]` to `<= 8 eps` (catching substituted maintained-bath traces immediately);
4. Post-exchange consistency `|C_post - (C_hat - last_interval_uptake / (sigma_p * V_vox))| <= 8 eps * max(C_hat, C_post)`;
5. Slot-debit conservation `|sum_k slot_debit[s, p, k] - last_interval_uptake[s, p]| <= 8 eps * max(|last_interval_uptake|, sum_k |slot_debit|)` (and for $D = 0$, `rows[m+1].field_amount_fmol - rows[m].field_amount_fmol == -scatter_sum(slot_debit)` to `<= 8 eps`);
6. Cumulative transfer reconciliation `sum_m last_interval_uptake == rows[M].field_debited_fmol` to machine rounding.

---

### 2.5 32-Cell+ Scaling & `@3` Performance Audit

We audit every potential quadratic, memory, or solver cap for **32+ moving cells** sharing a 3D neutral continuum field (e.g., 32 cells $\times$ 1 continuum port = 32 ports, up to $K_{\text{st}} = 27$, optional per-cell rotors via a shared held ionic bath `o_bath` in a hybrid world):

| Subsystem | 32-Cell Workload | Limit / Behavior in Codebase | Phase 2a Action & Scaling Verdict |
| --- | --- | --- | --- |
| **Overlap detection & $\sigma_p$** | $P = 32$, $K = 27$ (or $P = 128$) | Phase 1 `footprints_overlap` allocates `[P, K, P, K]` ($O(P^2 K^2)$: `0.75 MiB` at $P=32$, `12 MiB` at $P=128$) | **Eliminated!** Replaced by $O(V + PK)$ scatter-gather (`w_vox`, `sigma_p`, `W_tilde_act_vox`). Even $P = 1000$ uses zero $O(P^2 K^2)$ memory. |
| **Per-port return heat $Q_{\text{ret}}$** | $S_g \le 3$, $P = 32$, $K = 27$ | Phase 1 per-port only | **Exact $O(S_g(V + PK))$** via `q_ret_port_sp + q_ret_rem_sp` (zero quadratic pairs). |
| **Door S scoped `extracellular_volume`** | 32 port slots `{o_0..o_31}` | `FIELD_INPUT_NODE_CAP = 64` (`pump_composite_adapter.py:163`) applies **only** to `FIELD_INPUTS = ("membrane_capacitance", "active", "outside_active", "membrane_active")` | **`extracellular_volume` $\notin$ `FIELD_INPUTS`!** Zero `refresh_field`, zero 64-node cap hit! |
| **`@3` electrostatic field solver** | 32 cells + 32 ports + 1 `o_bath` = **65 nodes** (64 patches) | `SOLVER_ID`: `MAX_NODES = 256`; `FACTORED_SOLVER_ID`/`FLOOR_SOLVER_ID`: `FACTORED_MAX_NODES = 2048`; `SPARSE_SOLVER_ID`: `SPARSE_MAX_NODES = 65536` (`surface_field.py:82–90`) | **Passes cleanly today!** `65 × 65` pre-factored Cholesky is `33 KiB` (~microseconds/step). Hybrid world forms 1 connected capacitor component via `o_bath` (zero `surface_field.py` edits needed!). |
| **Pure finite neutral multi-cell world (NO `o_bath`)** | 32 cells + 32 finite ports = **64 nodes**, 32 disconnected `{c_i, o_i}` components | Today `surface_field.bind` (`surface_field.py:275,333`) requires `gauge.sum() == 1` and `reached == set(groups)`, refusing disconnected components! | **Clean D148-safe extension (§3.4):** optional `gauge_references` (one finite outside gauge per electrically isolated component, zero cross-component junctions/faces) unblocks pure finite multi-cell worlds cleanly for both Phase 2a and Phase 2b! |
| **32 independent coupled rotor groups** | 32 cells $\times$ 2 coupled rotors = $W = 64$ rotors (32 disjoint $2\times 2$ SPD groups) | `MAX_COUPLED_ROTORS = 16` (`overdamped_rotor.py:121`) is **per group**, not total $W$! All 32 groups are **admitted today**! | **Tractable today at $W=64$** (`solve_coupled` runs 24 Newton iterations of dense `[W, W]` LU: $\sim 1.75\times 10^5$ FLOPs/iter $\approx 1.4\text{ ms}$/step on CPU). **Watch item for $W \ge 256$:** future block-diagonal grouped solve over disjoint coupling blocks of size $\le 16$ (not blocking Phase 2a). |
| **Device checks (`row_checks="device"`)** | 15 ledgers (`@3` + rotors + reactions + continuum 3) + domain + dissipation | `MAX_DEVICE_CHECKS = 31` (`vector_windows.py:100`) | **17 $\le$ 31** (`n_ledgers = 15`; zero new continuum ledgers added!). |

---

## 3. Buffered & Charged Exterior Voxels, Two-Plate Capacitance & Multi-Route Shared Ports (Phase 2b)

Phase 2b extends `cells.operator.continuum_field_exchange@1` to buffered and charged extracellular continua governed by `cells.kind.rapid_proton_buffer@1` (both version-1 monoprotic buffers and general multi-ligand/multi-binder `cells.binding.rapid_binding@1`, reusing FR-80 and FR-83 verbatim with zero duplicated binding-constant authority).

### 3.1 Per-Voxel Rapid-Binding State, Equilibrium Free Energy & Envelope Checks

1. **Conserved voxel inventory:** For every closure-held ligand $L_i$ (e.g., $\text{H}^+$) and every declared exterior buffer/binder $B_k$, the continuum grid `field_amount_fmol` stores the **conserved totals** $(N_{L_i,\text{tot},\mathbf{v}},\, N_{B_k,\text{tot},\mathbf{v}})$ in fmol per voxel (volume $V_{\text{vox}}$), with dissociation constants $K_k$ / $\ln\beta'_{k,f}$ sourced exclusively from `species_registry`.
   - **Buffer mobility modes:** Both **immobile** exterior buffers ($D_{B_k} = 0$, either spatially uniform $B_0$ or spatially varying $B_k(\mathbf{x})$) and **mobile diffusing** exterior buffers ($D_{B_k} > 0$, with common diffusivity $D_{HB_k} = D_{B_k^-} = D_{B_k}$ for all protonation/binding forms of binder $k$) are unified under the standard `diffusivity_m2_per_s >= 0` field!
2. **Per-voxel algebraic equilibrium solve (zero ODE stiffness):**
   - Version-1 monoprotic buffers invoke `rapid_proton_buffer.free_proton` (closed-form quadratic for 1 buffer, 80-step log-space bisection for $\ge 2$ buffers) vectorized across all $V$ voxels.
   - General `rapid_binding@1` invokes `rapid_binding.free_ligands` (fixed-length 48-step dual Newton + exact rational `margin_vertices` check $t^* > 0$) vectorized across all $V$ voxels.
   - **Fail-closed closure checks (`buffered_voxel_closure`):** Every voxel must satisfy $|g_L| \le 10^{-13} A_L$, positive held totals $N_{L_i,\text{tot},\mathbf{v}} > 0$, non-negative binder totals $N_{B_k,\text{tot},\mathbf{v}} \ge 0$, joint margin $t^*(\mathbf{N}_{\mathbf{v}}) > 0$, and first-order kinetic lag $\le 10^{-3}\text{ pX}$ (using the per-voxel net exchange + diffusion rate $d\mathbf{N}_{\mathbf{v}}/dt$ through `rapid_proton_buffer.lag_estimate_ph` / `rapid_binding.lag_first_order`).
3. **Exact change-scale buffered grid free energy:**
   By FR-80's envelope theorem (`docs/BUFFERED_HELD_BATH_DESIGN.md` §2), the equilibrium free energy of voxel $\mathbf{v}$ in `@3`'s $1\text{ mM}$ frame (omitting linear standard-potential baselines) is $F_{\text{eq}}(\mathbf{N}_{\mathbf{v}}, V_{\text{vox}}) = F_{\text{ideal}}(\mathbf{N}_{\mathbf{v}}, V_{\text{vox}}) + S_c(\mathbf{N}_{\mathbf{v}}, V_{\text{vox}})$, with exact partial derivatives $\partial F_{\text{eq}} / \partial N_{L_i,\text{tot}} = 10^{-3} RT \ln x_{i,\mathbf{v}}$ and $\partial F_{\text{eq}} / \partial N_{B_k,\text{tot}} = 10^{-3} RT \ln c_{B_k,\text{base},\mathbf{v}}$.
   Its cancellation-free change from initial grid state $\mathbf{N}_{\mathbf{v}}^{(0)}$ (and initial equilibrium $\mathbf{u}_{\mathbf{v}}^{(0)} = \ln\mathbf{x}_{\mathbf{v}}^{(0)}$, precomputed once on host in `layout`) is:
   $$\Delta F_{\text{grid}}^{\text{buf}} = \sum_{\mathbf{v}} \left[\sum_{s \in \mathcal{S}_{\text{grid}}} \Delta F_{\text{ideal}}\bigl(N_{s,\mathbf{v}}^{(0)} \to N_{s,\mathbf{v}}\bigr) + \Delta S_{c,\mathbf{v}}\bigl(\mathbf{N}_{\mathbf{v}}^{(0)} \to \mathbf{N}_{\mathbf{v}}\bigr)\right],$$
   calling `rapid_proton_buffer.speciation_change_pJ` (v1) or `rapid_binding.booked_change_pJ` (general) — identical to FR-83 and immune to $O(V B)$ cancellation!
4. **Sensing / audit readout:** `field_sampled_concentration_mM[s, p]` records the **equilibrium free concentration** ($x_{i,p}^{\text{in}}$ on ligand rows, $c_{B_k,\text{base},p}^{\text{in}}$ on binder rows, $C_{u,p}^{\text{sample}}$ on unheld neutral rows) so downstream R3 observers and logs see true free $\text{H}^+$ / pH rather than total equivalents $H_{\text{eq}}$.

---

### 3.2 Buffered Multi-Voxel Stencil Unstaging: Second-Law Counterexample & Exact Solution

#### Critical Finding: Naive Phase 1 $H$-Proportional / Volume-Weighted Debit Violates the Second Law on Buffered Voxels
In an unbuffered ideal solution, $F_{\text{ideal}}(\gamma N_m) = \gamma F_{\text{ideal}}(N_m) + RT \gamma N_m \ln \gamma$ has an exact multiplicative scaling symmetry that makes concentration-weighted uptake ($\alpha_m = w_m N_m / n_{\text{in}}$) and volume-weighted secretion ($w_m M$) exact. **A buffered equilibrium potential $F_{\text{eq}}(H, B)$ has NO such scaling symmetry** because $K_k$ is fixed: scaling $H_m \to \gamma H_m$ at fixed $B_m$ crosses the buffer equivalence point $H \approx B$ where $h(H, B)$ jumps by $4\text{–}6$ orders of magnitude.

A 5,000-trial FP64 sweep ($K = 10^{-4}\text{ mM}$, $\text{p}K_a = 7.0$, $T = 310\text{ K}$) confirmed **strictly negative $Q_{\text{stencil}} = \Delta F_{\text{stage}}^{\text{eq}} - \Delta F_{\text{grid}}^{\text{eq}}$** in all four naive buffered regimes:

| Naive Buffered Debit/Credit Rule (5,000 random trials) | Observed Minimum $Q_{\text{stencil}}$ (pJ) | Thermodynamic Verdict |
| --- | --- | --- |
| Uniform buffer $B_m \equiv B_0$, $H$-proportional uptake | **`-1.5536e-01 pJ`** | **Second-Law Violation!** |
| Uniform buffer $B_m \equiv B_0$, volume-weighted secretion | **`-5.6181e+00 pJ`** | **Second-Law Violation!** |
| Spatially varying buffer $B_m$, $H$-proportional uptake | **`-4.5801e+00 pJ`** | **Second-Law Violation!** |
| Spatially varying buffer $B_m$, volume-weighted secretion | **`-2.3619e+01 pJ`** | **Second-Law Violation!** |

#### Locked Phase 2b Solution: Exact Fractional-Volume Well-Mixed Return
Define the manifestly non-negative **equilibrium speciation divergence** between two equilibrated states $\mathbf{c}^{\text{src}} = (x_i^{\text{src}}, c_{k,f}^{\text{src}})$ and $\mathbf{c}^{\text{dst}} = (x_i^{\text{dst}}, c_{k,f}^{\text{dst}})$:
$$\Phi_{\text{spec}}\bigl(\mathbf{c}^{\text{src}} \,\|\, \mathbf{c}^{\text{dst}}\bigr) \equiv \sum_{i \in \text{lig}} x_i^{\text{dst}}\,\phi\!\left(\frac{x_i^{\text{src}}}{x_i^{\text{dst}}}\right) + \sum_{k \in \text{bind}} \sum_{f} c_{k,f}^{\text{dst}}\,\phi\!\left(\frac{c_{k,f}^{\text{src}}}{c_{k,f}^{\text{dst}}}\right) \ge 0.$$
*(For unheld neutral species $u$ on the same grid, neutral species continue to use Law A\* Theorem 3-Multi with continuous $O(\Delta S)$ limit; buffered closure species use Exact Fractional-Volume Well-Mixed Return below.)*

For each active port $p$ with volume-partition factor $\sigma_p$ ($\tilde w_{p,\mathbf{v}} = \sigma_p w_{p,\mathbf{v}}$, $\sum_p \tilde w_{p,\mathbf{v}} \le 1$) whose closure rows experienced nonzero net transfer ($\exists r \in \mathcal{S}_{\text{buf}}: \Delta S_{r,p} \neq 0$; gated identically to `0.0` when all $\Delta S_{r,p} = 0$):

1. **Stage & pre-mixing heat (exact, manifestly $\ge 0$):** Fractional volume $\tilde w_{p,\mathbf{v}} V_{\text{vox}}$ is drawn from each stencil voxel $\mathbf{v}$ and equilibrated inside $o_p$ (volume $V_{o_p}^{\text{eff}} = \sigma_p V_{\text{vox}}$) at conserved totals $n_{r,o_p}^{\text{in}} = \sum_{\mathbf{v}} \tilde w_{p,\mathbf{v}} N_{r,\mathbf{v}}$ (speciation $\mathbf{c}_{o_p}^{\text{in}}$):
   $$Q_{\text{pre},p}^{\text{buf}} = 10^{-3} RT\, V_{o_p}^{\text{eff}} \sum_{k=0}^{K_{\text{st}}-1} w_{p,k}\,\Phi_{\text{spec}}\bigl(\mathbf{c}_{\mathbf{v}_{p,k}} \,\|\, \mathbf{c}_{o_p}^{\text{in}}\bigr) \ge 0.$$
2. **Live coupled `@3` evolution:** `@3`'s own `stage_read` (`rapid_proton_buffer@1` / `rapid_binding@1`) runs directly on finite node $o_p$ at `view.extracellular_volume[o_p]` $= V_{o_p}^{\text{eff}}$, pricing every transmembrane proton/ligand mover at live depleting $\mu_{L_i,\text{free},o_p}(t)$ and evolving $n_{r,o_p}^{\text{in}} \to n_{r,o_p}^{\text{out}}$ (speciation $\mathbf{c}_{o_p}^{\text{out}}$) with exact $\Delta F_{\text{stage},p}^{\text{eq}} = F_{\text{eq}}(\mathbf{n}_{o_p}^{\text{out}}; V_{o_p}^{\text{eff}}) - F_{\text{eq}}(\mathbf{n}_{o_p}^{\text{in}}; V_{o_p}^{\text{eff}})$.
3. **Simultaneous fractional-volume return & exact non-negative homogenization heat:**
   Each active port $p \in \mathcal{A}_{\mathbf{v}}^{\text{buf}}$ returns its fractional parcel $\tilde w_{p,\mathbf{v}} V_{\text{vox}}$ at concentration $n_{r,o_p}^{\text{out}} / V_{o_p}^{\text{eff}} = (n_{r,o_p}^{\text{out}} / \sigma_p) / V_{\text{vox}}$, giving per-port slot debit $d_{r,p,k} = \tilde w_{p,k}\bigl(N_{r,\mathbf{v}_{p,k}} - n_{r,o_p}^{\text{out}} / \sigma_p\bigr)$ (summing over $k$ to exact $\Delta S_{r,p}$!) and post-exchange voxel inventory:
   $$N_{r,\mathbf{v}}' = \bigl(1 - \tilde W_{\mathbf{v}}^{\text{buf,act}}\bigr)\, N_{r,\mathbf{v}} + \sum_{p \in \mathcal{A}_{\mathbf{v}}^{\text{buf}}} \tilde w_{p,\mathbf{v}}\, \frac{n_{r,o_p}^{\text{out}}}{\sigma_p}.$$
   - **Unconditional positivity AND $t^* > 0$:** Because $\mathbf{N}_{\mathbf{v}}'$ is a convex combination of strictly admissible states ($\mathbf{N}_{\mathbf{v}}$ and $\mathbf{n}_{o_p}^{\text{out}}/\sigma_p$) and the joint-margin admissible cone $\{t^* > 0\}$ is convex, every post-exchange voxel is **unconditionally positive and strictly admissible ($t^*(\mathbf{N}_{\mathbf{v}}') > 0$)**!
   - **Exact return heat (attributed to ports in $O(V + PK)$ identically to §2.3):**
     $$Q_{\text{ret},\mathbf{v}}^{\text{buf}} = 10^{-3} RT\, V_{\text{vox}} \left[\bigl(1 - \tilde W_{\mathbf{v}}^{\text{buf,act}}\bigr)\,\Phi_{\text{spec}}\bigl(\mathbf{c}_{\mathbf{v}} \,\|\, \mathbf{c}_{\mathbf{v}}'\bigr) + \sum_{p \in \mathcal{A}_{\mathbf{v}}^{\text{buf}}} \tilde w_{p,\mathbf{v}}\,\Phi_{\text{spec}}\bigl(\mathbf{c}_{o_p}^{\text{out}} \,\|\, \mathbf{c}_{\mathbf{v}}'\bigr)\right] \ge 0.$$
   - **Exact closure:** $\sum_p \Delta F_{\text{stage},p}^{\text{eq}} - \Delta F_{\text{grid,exch}}^{\text{buf}} \equiv \sum_p Q_{\text{pre},p}^{\text{buf}} + \sum_{\mathbf{v}} Q_{\text{ret},\mathbf{v}}^{\text{buf}} \ge 0$ *(verified in FP64 across steep non-uniform $H$ and $B$ with $90\%$ proton depletion: `err = 7.994e-15 pJ`!)*.
4. **Volume-gauge ledger bridge for buffered overlapping nodes ($\sigma_p < 1$):**
   Because `proton_buffer.ledger_terms` in `@3` evaluates $S_c$ at declared $V_0 = V_{\text{vox}}$, `BufferedContinuumFieldExchange` uses the exact generalized bridge $\Psi_{\text{vol},p}(\mathbf{n}, \sigma_p) \equiv F_{\sigma_p V_0}^{\text{eq}}(\mathbf{n}) - F_{V_0}^{\text{eq}}(\mathbf{n})$ (via `speciation_change_pJ` / `booked_change_pJ` + linear $-10^{-3} RT \sum_r n_r \ln\sigma_p$), closing both mid-interval and boundary ledgers to **`3.55e-15 pJ`** (verified across 5 dynamic $\sigma_p$ switches) and vanishing identically whenever $\sigma_p = 1.0$.
5. **Physical transparency on lateral stirring:** For `nearest` ($K_{\text{st}} = 1$) or uniform stencils, buffered return introduces **exact `0.0` lateral stirring** ($Q_{\text{pre}}^{\text{buf}} = 0$). For multi-voxel footprints (`trilinear`, `gaussian_3x3x3`) on non-uniform buffered stencils when $\Delta S \neq 0$, returning the mixed parcel models physical boundary-layer homogenization across the footprint width $\Delta x$ (with exact positive mixing heat booked, and exact `0.0` when $\Delta S = 0$). Users wanting strictly zero footprint-scale stirring on steep buffered pH gradients select `footprint: {"law": "nearest"}`.

---

### 3.3 Buffered & Facilitated Continuum Diffusion (Exact Non-Negative Dissipation)

Strang-split 1D ADI Crank-Nicolson (`X(h/2) o Y(h/2) o Z(h) o Y(h/2) o X(h/2)`, each 1D substep factored as $\text{BE}_d(\sigma) \circ \text{EE}_d(\sigma)$) generalizes cleanly to buffered continua with **manifestly non-negative dissipation** in **both** equal-diffusivity and unequal-diffusivity (facilitated proton diffusion) regimes:

#### 1. Explicit Half-Sweep $\text{EE}_d(\sigma)$ (Unified for Arbitrary $D_h, D_{B_k} \ge 0$, Including Immobile Buffers $D_{B_k} = 0$)
1. **Species-level convex mixing:** Given start-of-substep equilibrium speciation $(x_i^{(0)}, c_{k,f}^{(0)})$ (v1: $h^{(0)}, a_k^{(0)}, b_k^{(0)}$), advance each free ligand with its own $r_i = \sigma D_i / \Delta x_d^2$ and each binder form with its binder's $r_{B_k} = \sigma D_{B_k} / \Delta x_d^2$ under CFL $\max(\gamma_{\text{bc}} r) \le 1$, producing strictly positive intermediate species $(x_i^{\text{mix}}, c_{k,f}^{\text{mix}}) > 0$ and exact species mixing heat $Q_{\text{mix}} \ge 0$ via `ideal_mixing.phi` (plus Dirichlet boundary mixing heat when active).
2. **Local rapid re-equilibration:** Re-sum conserved totals $H^{\star} = h^{\text{mix}} + \sum_k a_k^{\text{mix}}$ and $B_k^{\star} = a_k^{\text{mix}} + b_k^{\text{mix}}$ (general: $T_{L_i}^{\star} = x_i^{\text{mix}} + \sum_{k,f} \nu_{k,f,i} c_{k,f}^{\text{mix}}$, $T_{B_k}^{\star} = \sum_f c_{k,f}^{\text{mix}}$) and solve per-voxel equilibrium $\mathbf{c}^{\star}$. Because equilibrium minimizes $G_{\text{chem}}$ at fixed totals, the local re-equilibration heat is exact and manifestly non-negative:
   $$Q_{\text{reeq}} = 10^{-3} RT\, V_{\text{vox}} \sum_{\mathbf{v}} \Phi_{\text{spec}}\bigl(\mathbf{c}_{\mathbf{v}}^{\text{mix}} \,\|\, \mathbf{c}_{\mathbf{v}}^{\star}\bigr) \ge 0.$$
   *(Verified in FP64 for distinct $D_h \neq D_a \neq D_b$: $\Delta F_{\text{EE}} + Q_{\text{mix}} + Q_{\text{reeq}} = \mathbf{6.550\times 10^{-15}\text{ pJ}}$!)*

#### 2. Implicit Half-Sweep $\text{BE}_d(\sigma)$
- **Fast Path — Equal Diffusivity ($D_h = D_{B_k} = D$, e.g., matched proton/buffer or uniform immobile-$B$ check):**
  Conserved totals $(H^{(1)}, B_k^{(1)})$ diffuse linearly using **Phase 1's exact host-precomputed 1D Thomas / Sherman-Morrison solver**, followed by one equilibrium solve $\mathbf{c}^{(1)}$. Exact non-negative dissipation:
  $$Q_{\text{BE}}^{\text{eq}} = 10^{-3} RT\, V_{\text{vox}}\, r \sum_{e=(u,v)} \Bigl[\text{rate\_heat}(h_u^{(1)}, h_v^{(1)}) + \sum_k \bigl(\text{rate\_heat}(a_{k,u}^{(1)}, a_{k,v}^{(1)}) + \text{rate\_heat}(b_{k,u}^{(1)}, b_{k,v}^{(1)})\bigr)\Bigr] + 10^{-3} RT\, V_{\text{vox}} \sum_{\mathbf{v}} \Phi_{\text{spec}}\bigl(\mathbf{c}_{\mathbf{v}}^{\star} \,\|\, \mathbf{c}_{\mathbf{v}}^{(1)}\bigr) \ge 0.$$
  *(Verified in FP64: $\Delta F_{\text{BE}} + Q_{\text{BE}}^{\text{eq}} = \mathbf{6.217\times 10^{-15}\text{ pJ}}$!)*
- **General Path — Unequal Diffusivities / Facilitated Proton Diffusion ($D_h \neq D_{B_k}$, including $D_{B_k} = 0$ immobile buffer and realistic $D_{H^+} \approx 16 D_B$):**
  Assuming equal acid/base diffusivity $D_{HB_k} = D_{B_k^-} = D_{B_k} \ge 0$ for each monoprotic buffer $k$ (physically standard, since protonation changes molecular hydrodynamic radius negligibly):
  1. Each buffer total $B_k^{(1)}$ decouples and solves **exactly by 1D linear Thomas** $(I - r_{B_k} L_d) B_k^{(1)} = B_k^{\star} + r_{B_k} b_{B_k,\text{bc}}$ (identity when $D_{B_k} = 0$).
  2. Free proton $h^{(1)}$ along each 1D line solves the strictly monotone nonlinear tridiagonal system:
     $$(I - r_h L_d)\, h^{(1)} + \sum_k (I - r_{B_k} L_d)\,\frac{B_k^{(1)} h^{(1)}}{h^{(1)} + K_k} = H^{\star} + b_{H,\text{bc}}.$$
     Its 1D tridiagonal Jacobian $J(h) = (I - r_h L_d) + \sum_k (I - r_{B_k} L_d)\,\text{diag}\!\bigl(B_k^{(1)} K_k / (h + K_k)^2\bigr)$ is a strictly diagonally dominant M-matrix solved in $O(N_d)$ via 1D Thomas/Sherman-Morrison inside a fixed-length damped log-space Newton loop (converging to $< 10^{-14}$ in $\le 12$ iterations; fail-closed if residual exceeds tolerance).
  3. Face fluxes are reconstructed once from $(h^{(1)}, a_k^{(1)}, b_k^{(1)})$ (D266 single-expression conservation), and exact non-negative rate + Bregman heat is:
     $$Q_{\text{BE}}^{\text{fac}} = 10^{-3} RT\, V_{\text{vox}} \sum_{e=(u,v)} \Bigl[r_h\,\text{rate\_heat}(h_u^{(1)}, h_v^{(1)}) + \sum_k r_{B_k}\bigl(\text{rate\_heat}(a_{k,u}^{(1)}, a_{k,v}^{(1)}) + \text{rate\_heat}(b_{k,u}^{(1)}, b_{k,v}^{(1)})\bigr)\Bigr] + 10^{-3} RT\, V_{\text{vox}} \sum_{\mathbf{v}} \Phi_{\text{spec}}\bigl(\mathbf{c}_{\mathbf{v}}^{\star} \,\|\, \mathbf{c}_{\mathbf{v}}^{(1)}\bigr) \ge 0.$$
     *(Verified in FP64 at $D_H = 16 D_B$: $\Delta F_{\text{BE}} + Q_{\text{BE}}^{\text{fac}} = \mathbf{1.860\times 10^{-15}\text{ pJ}}$! General multi-ligand unequal-$D$ `BE` follows the same block-tridiagonal structure; Phase 2b admits general `rapid_binding@1` with equal-$D$ or immobile-binder facilitated diffusion first, refusing multi-ligand unequal-mobile-$D$ fail-closed until explicitly qualified.)*

---

### 3.4 Two-Plate Capacitance, Uniform Gauge $\phi_o = 0$, Electroneutral Bulk Re-Staging & Liquid-Junction Bound

#### 1. Exact Two-Plate Capacitor Closure & Zero Virtual Electrode
- **Single-cell buffered continuum (`gauge_reference = o_0`, `reservoir = False`):** Works **today with zero edits to `surface_field.py`**. `{cell_0, o_0}` forms one capacitor component fixed at $\phi_{o_0} \equiv 0$; `surface_field.solve` enforces $Q_{c_0} = +C_m(V_i - 0)$ and literally stores the opposite plate charge $Q_{o_0} = -C_m(V_i - 0)$ in `@3`'s `charge` ledger ($Q_{c_0} + Q_{o_0} \equiv 0$, capacitor energy $\frac{1}{2} C_m V_m^2$, zero electrode charge/work).
- **Multi-cell ($N \ge 2$) pure finite continuum (NO held bath):** As identified in §2.5, `surface_field.bind` (`surface_field.py:275,333`) currently permits only one `gauge_reference` node, refusing $N \ge 2$ electrically disconnected `{cell_g, o_g}` components. To support pure finite multi-cell worlds cleanly (both Phase 2a neutral-only without dummy baths and Phase 2b multi-cell buffered continuum with literal two-plate capacitance on every cell), we introduce an optional, statically guarded model field `gauge_references: list[str]` (mutually exclusive with `gauge_reference`):
  - **Fail-closed admission (`multi_gauge_coupled_components`):** Admitted **only** when every grounded component is completely disconnected from every other component in membranes, junctions, and extracellular faces (zero cross-component current paths), with exactly one finite outside gauge node per component.
  - **Exact physics & D148 0-diff:** Each grounded component $g$ keeps `offset_free = False`, $\phi_{o_g} \equiv 0$, and exact per-component charge conservation $Q_{c_g} + Q_{o_g} \equiv 0$ (zero virtual electrode!). Because `surface_field.solve` and `surface_pump_v3.imex_step` already accept a boolean `gauge_mask` of arbitrary popcount, **only** `surface_field.bind` (host-only binding) and `surface_tissue.py` (host-only `gauge_mask` setup) change — **exact 0-diff jaxprs** on every existing single-`gauge_reference` and reservoir world!
- **Multi-route shared exterior ports on one cell:** A cell may place any combination of compatible membrane routes — e.g., `proton_constant_field_leak@1`/`@2`, `ion_rotary_step@1`, `ion_rotary_serial@1`, proton pumps/synthases, and passive neutral permeation — on the **same** membrane patch facing one finite buffered staging node $o_p$. `@3` sums all route fluxes into $o_p$'s single inventory and single capacitor plate charge, prices every proton route at the single live equilibrium free $h_{o_p}(t)$, and the grid is debited **once** by net $\Delta S_{H,p}$.
- **Single continuum port per cell in buffered/charged mode (`multi_charged_ports_same_cell_phase2`):** Declaring more than one continuum port on the same cell in buffered/charged (`electrolyte`) mode is refused fail-closed in `_check_phase2b_definition` because transcellular current between multiple continuum ports physically generates a nonzero exterior voltage difference $\Delta\phi_o \neq 0$ outside the uniform-$\phi_o = 0$ gauge, and every declared port must be an isolated `0 V` gauge reference (`unsupported_composition` if floating or coupled to a `reservoir=True` bath or another grounded node).

#### 2. Electroneutral Bulk Re-Staging via Declared Unmoved Monovalent Counter-Ion
When `apply_event` re-stages a charged/buffered port $o_p$ from $(n_{s,o_p}^{\text{prev}})$ to $(n_{s,o_p}^{\text{in}})$, changing only charged grid species would shift $Q_{o_p}$ by $\delta Q = F\sum_{s \in \mathcal{S}_{\text{grid}}} z_s \delta n_{s,o_p}^{\text{restage}} \neq 0$, breaking $Q_c + Q_{o_p} = 0$ and failing `@3`'s `charge` ledger!

Phase 2b requires declaring one unbuffered monovalent background `counter_ion` species $s_{\text{bg}}$ ($z_{\text{bg}} \in \{-1, +1\}$, e.g. `Cl-` or `Na+`, NOT in $\mathcal{S}_{\text{grid}}$, NOT held by any `stage_read`, and **not moved by any membrane route on $o_p$**, enforced fail-closed at `check_definition`!). At every `apply_event`:
$$\delta n_{s_{\text{bg}},o_p}^{\text{restage}} \equiv -\frac{1}{z_{\text{bg}}} \sum_{s \in \mathcal{S}_{\text{grid}}} z_s\,\delta n_{s,o_p}^{\text{restage}} \quad \Longrightarrow \quad \sum_{s} z_s\,\delta n_{s,o_p}^{\text{restage}} \equiv 0 \quad \text{(exact } 0.0\text{ C net charge shift!)}.$$
- **Exact capacitor plate preservation:** As a cell charges its membrane to $V_m = -100\text{ mV}$ ($C_m = 1\text{ pF}$), re-staging replenishes bulk $\text{H}^+$ from the voxel while accumulating $|\Delta n_{\text{bg}}| = C_m |V_m| / F \approx 1.04 \times 10^{-3}\text{ fmol}$ (`7 ppm` of a `150 mM` swamping salt in $1\text{ pL}$) of counter-ion on $o_p$ — the literal physical Debye-layer counter-charge of the exterior capacitor plate!
- **Exact ledger closure:** Because $s_{\text{bg}}$ is unmoved by membranes on $o_p$, $n_{s_{\text{bg}},o_p}^{\text{out}} \equiv n_{s_{\text{bg}},o_p}^{\text{in}}$ identically during `@3` ($\Delta F_{\text{stage},s_{\text{bg}}} \equiv 0$). `field_restage_delta_fmol` and `field_restage_free_energy_pJ` include the $s_{\text{bg}}$ row (written via `ENTITY_WRITES`), canceling its outside/total material shift and ideal free-energy shift bit-for-bit in `@3`'s ledgers while keeping `field_amount_fmol` and `field_grid_energy` strictly on $\mathcal{S}_{\text{grid}}$!

#### 3. Swamping-Salt Liquid-Junction Potential Envelope (Fail-Closed Guard)
Because Phases 1–2 assume a uniform exterior electrostatic gauge $\phi_o \equiv 0$, Phase 2b requires declaring `electrolyte.background_ionic_strength_mM` ($I_{\text{bg}} > 0$) and optional `electrolyte.max_liquid_junction_V` ($\Delta\phi_{\max} > 0$, default `1e-4 V = 0.1 mV`). At every accepted interval boundary (checked inside `own_valid` and step validity):
$$|\Delta\phi_{\text{LJ}}| \equiv \frac{RT}{F}\,\frac{\max_{\mathbf{v}} \left|\sum_{s \in \mathcal{S}_{\text{grid}}} z_s\bigl(C_{s,\mathbf{v}} - C_{s,\mathbf{v}}^{(0)}\bigr)\right|}{I_{\text{bg}}} \le \Delta\phi_{\max}.$$
Any step breaching $|\Delta\phi_{\text{LJ}}| > \Delta\phi_{\max}$ (or driving $n_{s_{\text{bg}},o_p} \le 0$) returns `valid = False` and refuses the step cleanly (`liquid_junction_envelope`).

---

## 4. Optional Clean Extensions: Directional Signed Face-Transfer Readouts & Finite End-Reservoirs

Both extensions fit cleanly into `src/cells/numerics/continuum_grid.py` as **opt-in static configurations** incurring **zero extra memory and 0-diff jaxprs** when omitted.

### 4.1 Opt-In Directional Signed Face-Transfer Readouts (`grid.face_flux_readout`)

`_diffusion_1d_cn_substep` already computes exact single-expression face transfers `m_int_ee + m_int_be`, `m_wrap_ee + m_wrap_be`, `m_low_tot`, and `m_high_tot` (positive in the $+d$ axis direction) during every 1D sweep of the Strang palindrome `X(h/2) -> Y(h/2) -> Z(h) -> Y(h/2) -> X(h/2)`:

| `grid.face_flux_readout` | Extra State Arrays (Canonical `x`, then `y`, then `z` Order) | Extra Memory ($128\times 128\times 64$, $S_g=1$) | Exact Conservation Identity |
| --- | --- | --- | --- |
| `"none"` **(default)** | None | **0 B** | Unchanged Phase 1/2a layout (0-diff). |
| `"axis_totals"` | `field_last_interval_plane_transfer_x_fmol` (`[S_g, Nx+1]`), `_y_` (`[S_g, Ny+1]`), `_z_` (`[S_g, Nz+1]`) | **2.6 KiB** | Exact slab divergence $\Delta M_{d,j} - \Delta M_{d,j+1} = \Delta N_{\text{slab},d,j}^{\text{diff}}$ (accumulating both $X(h/2)$ and $Y(h/2)$ half-sweeps and all substeps). |
| `"full_faces"` | `field_last_interval_face_transfer_x_fmol` (`[S_g, Nz, Ny, Nx+1]`), `_y_` (`[S_g, Nz, Ny+1, Nx]`), `_z_` (`[S_g, Nz+1, Ny, Nx]`) | **24.4 MiB** (accounted in `working_size`, bounded by `max_working_bytes`) | Exact voxel-by-voxel 3D divergence $N_{\mathbf{v}}^{\text{after\_diff}} - N_{\mathbf{v}}^{\text{after\_exch}} = -\nabla \cdot \Delta\mathbf{M}_{\mathbf{v}}$ to machine precision. |

### 4.2 Opt-In Finite End-Reservoirs (`kind: "finite_reservoir"` on Box Faces)

Any non-periodic box face $b \in \{x^-, x^+, y^-, y^+, z^-, z^+\}$ may declare:
```json
{"kind": "finite_reservoir", "volume_pL": V_b, "initial_concentration_mM": {"S": 2.0, "...": "..."}}
```
coupling a well-mixed finite chamber of conserved inventory $N_{s,b}(t) = N_{s,b}^{(0)} + \Delta N_{s,b}(t) > 0$ (`field_reservoir_amount_increment_fmol` authoritative conserved increment over `field_reservoir_initial_amount_fmol` via `RECORD_REFERENCES`, mirroring `@3`'s `extracellular_amount_increment` to eliminate $O(V_b \varepsilon)$ bulk cancellation for macroscopic $V_b \ge 10^3$–$10^{15}\text{ pL}$, with `field_reservoir_amount_fmol = N_{s,b}^{(0)} + \Delta N_{s,b}` kept in sync on `["field_species", "field_reservoir"]` in canonical `FACE_KEYS` order; concentration $C_{s,b} = N_{s,b} / V_b$) to all $M_b = \prod_{d' \neq d} N_{d'}$ boundary voxels on face $b$ via half-cell conductance $\kappa_{s,d}^{\text{bc}} = 2\kappa_{s,d}$:

- **Explicit half-sweep `EE(sigma)`:** Combined CFL enforces both voxel stability and reservoir convexity $r_{\text{res},b} = \frac{M_b V_{\text{vox}}}{V_b}(2 r_d) \le 1$, stepping $\Delta N_{s,b}^{\star} = \Delta N_{s,b}^{(0)} - \sum m_{\text{EE}}$ directly and booking exact manifestly non-negative reservoir mixing heat $\Delta Q_{\text{EE,res},b} = 10^{-3} RT V_b C_{s,b}^{\star}\bigl[(1 - r_{\text{res},b})\phi(C_{s,b}^{(0)}/C_{s,b}^{\star}) + \frac{2 r_d V_{\text{vox}}}{V_b}\sum_{j,k}\phi(C_{s,\mathbf{v}_b}^{(0)}/C_{s,b}^{\star})\bigr] \ge 0$ (implemented cancellation-free and overflow-free via `_n_dst_phi_delta` / `_n_dst_phi_ratio`).
- **Implicit half-sweep `BE(sigma)` (Exact Host-Precomputed Rank-2 Schur / Sherman-Morrison Solve):**
  Because $A_d = I - \sigma L_d$ is constant along every 1D line, precompute dimensionless $\tilde z_l = A_d^{-1}(2 r_d \mathbf{e}_0)$, $\tilde z_h = A_d^{-1}(2 r_d \mathbf{e}_{n-1})$, and the exact overflow-free $2 \times 2$ Schur complement inverse $S^{-1}$ **once on host**. At runtime, solve all lines with `thomas_solve_last_axis` once to obtain $y$, evaluate the closed-form $O(1)$ linear system for $(u_l^{(1)}, u_h^{(1)}) = (V_{\text{vox}} C_l^{(1)}, V_{\text{vox}} C_h^{(1)})$, form $N^{(1)} = y + u_l^{(1)} \tilde z_l + u_h^{(1)} \tilde z_h$, reconstruct face fluxes via D266 single-expression conservation, and update $\Delta N_{s,b}^{(1)} = \Delta N_{s,b}^{\star} - \sum m_{\text{BE}}$ — **exact implicit solve in $O(S_g V)$ with zero iteration**, closing mass with zero boundary work ($W_{\text{bc}} \equiv 0$ on `finite_reservoir` faces, $\Delta N_{s,b}$ included in `field_material`, $F_{V_b}(N_{s,b}^{(0)} + \Delta N_{s,b}) - F_{V_b}(N_{s,b}^{(0)})$ included in `field_grid_energy` via cancellation-free `ideal_dF_anchor_change_pJ`) and manifestly non-negative rate + voxel/reservoir Bregman heat (`_n_dst_phi_delta`)!

#### Phase 2c Supported Combinations Matrix (Fail-Closed)

| Grid / Exchange Mode | `grid.face_flux_readout` (`"none"` / `"axis_totals"` / `"full_faces"`) | `finite_reservoir` Box Faces (Single, Opposing 2-Face, Multi-Axis, or Mixed w/ Neumann/Dirichlet) |
| --- | --- | --- |
| **Phase 1 neutral (`disjoint_only`)** | **Supported** (0-diff when `"none"`) | **Supported** (refused if paired with `"periodic"` on same axis or CFL `substeps > 32`) |
| **Phase 2a neutral (`volume_partitioned`, multi-cell, hybrid rotors/reactions)** | **Supported** (0-diff when `"none"`) | **Supported** (full Law A\* + `row_checks="device"` + `LiveMotorSession` + checkpoint restart) |
| **Phase 2b charged / buffered (`electrolyte` declared, equal-$D$, immobile-$B$, facilitated)** | **Supported** (exact buffered slab & 3D divergence; 0-diff when `"none"`) | **Refused fail-closed** at definition time (`unsupported_finite_reservoir_buffered_phase2c`) |

**Scheduling placement:** Phase 2c ships **only** these two orthogonal opt-in features (`grid.face_flux_readout` and neutral `finite_reservoir` box faces), dispatched statically via `phase2c_variant_key` / `phase2c_operator` so every non-field, Phase 1, Phase 2a, and Phase 2b world retains exact 0-diff jaxprs and 0 extra bytes. Prescribed advection velocity fields remain explicitly deferred outside Phase 2c.

---

## 5. Operator Contract, Static-Variant D148 Architecture, Composition Matrix & Fail-Closed Refusals

### 5.1 Static-Variant D148 Architecture (Mirroring FR-83 `BufferedScheduledBathComposition`)

To guarantee **exact 0-diff jaxprs** (D148) on every non-field world and every Phase 1 world:

1. **`ContinuumFieldExchange` (`OPERATORS[LAW_ID]`, Phase 1 untouched):** Retains `VIEW_FIELDS = ()`, exact Phase 1 `STATE_AXES`, `LAYOUT_FIELDS`, and step kernels when `overlap_mode == "disjoint_only"` (default when omitted on single-cell / disjoint neutral worlds) and no grid species is buffered/charged.
2. **`OverlappingContinuumFieldExchange(ContinuumFieldExchange)` (`OVERLAP_OPERATOR`, same `LAW_ID`, Phase 2a):** Selected statically in `pump_composite.model_for` when `continuum_field_exchange.uses_overlapping_staging(spec_model)` is `True` (declared `overlap_mode: "volume_partitioned"`; multi-cell worlds in the default `"disjoint_only"` mode are refused fail-closed).
   - Adds Door S scoped `VIEW_FIELDS = ("extracellular_volume",)`, `VIEW_CHANGES = {"extracellular_volume": Change("replace", stage="event", scoped=True)}`, `changed_slots` / `view_slots` restricted strictly to `{o_p}`, and removes `"extracellular_volume"` from `CONFLICTS_VIEW`.
   - Adds 3 lightweight state fields: `field_stage_volume_scale` (`["field_port"]`), `field_volume_gauge_energy_pJ` (`["field_port"]`), `field_last_interval_slot_debit_fmol` (`["field_species", "field_port", "field_stencil"]`), plus `field_port_outside_mask` (`[O]` bool) in `LAYOUT_FIELDS`.
   - Still **3 own ledgers** (`field_material`, `field_debit_sync`, `field_grid_energy`) $\implies$ total device checks remain **17 $\le 31$** (`n_ledgers = 15`).
3. **`BufferedContinuumFieldExchange(OverlappingContinuumFieldExchange)` (`BUFFERED_OPERATOR`, same `LAW_ID`, Phase 2b):** Selected statically when any grid species is charged or held by `rapid_proton_buffer@1` / `rapid_binding@1`.
   - Adds host-precomputed initial voxel equilibrium $\mathbf{u}^{(0)}$ (`field_initial_free_u` or `field_initial_free_h`) and counter-ion/electrolyte parameters to `LAYOUT_FIELDS`, plus `field_counter_ion_restage_delta_fmol` (`["field_port"]`) and `field_max_lj_potential_V` (`["field_clock"]`) to `STATE_AXES`.

### 5.2 Minimal Narrow Seams Outside `continuum_field_exchange.py`

| File | Phase | Narrow Guarded Change | D148 Impact on Non-Field & Phase 1 Worlds |
| --- | --- | --- | --- |
| `src/cells/definitions/pump_composite_spec.py` & `src/cells/models/pump_composite.py` | 2a & 2b | Static variant dispatch in `operator_for` / `model_for` / `implementation` (parallel to `buffered_bath_schedule`); widen `rotor_errors` predicate `continuum_field_exchange.admitted_beside_rotors` for multi-cell neutral (2a) and buffered continuum (2b). | **0-diff jaxprs** (boolean flag `False` when unused). |
| `src/cells/registry/buffered_proton_composition.py` | 2a | In `_volume_changing_operator(spec)`, recognize Door S scoped `extracellular_volume` on `continuum_field_exchange@1` ports strictly disjoint from reaction/buffered nodes (so 32-cell hybrid worlds with buffered cytosolic $\text{H}^+$ + `local_species_reactions@1` + rotors + overlapping neutral continuum pass!). | **0-diff jaxprs** (definition-time check only). |
| `src/cells/numerics/surface_field.py`, `src/cells/models/surface_tissue.py`, `src/cells/models/surface_pump.py`, `src/cells/definitions/surface_pump_v3_spec.py` | 2a / 2b | Optional `gauge_references` (list of finite outside gauge nodes, one per electrically isolated component, strictly gated by `len(gauge_references) > 1`, host-only `bind`, `floating_nodes`, & `initial_values`). | **0-diff jaxprs** (`surface_field.solve` and `imex_step` untouched!). |
| `src/cells/registry/species_registry.py` | 2b | In `check_stage_read_rows`, add guarded admission (parallel to `buffered_reactions_refusal`) when `continuum_field_exchange@1` names a `rapid_proton_buffer@1` / `rapid_binding@1` species under Phase 2b buffered mode. | **0-diff jaxprs** (definition-time check only). |

### 5.3 Concrete Phase 2 Declaration Schema Extensions (Backwards-Compatible)

```json
{
  "law": "cells.operator.continuum_field_exchange@1",
  "overlap_mode": "volume_partitioned",
  "grid": {
    "shape": [32, 32, 16],
    "low_m": [-1.6e-4, -1.6e-4, -8.0e-5],
    "spacing_m": [1.0e-5, 1.0e-5, 1.0e-5],
    "boundaries": { "...": "neumann | periodic | dirichlet [| finite_reservoir in 2c]" },
    "face_flux_readout": "none"
  },
  "electrolyte": {
    "counter_ion": "Cl",
    "background_ionic_strength_mM": 150.0,
    "max_liquid_junction_V": 1.0e-4
  },
  "species": [ "..." ],
  "ports": [ "..." ]
}
```
- `overlap_mode` (optional, Phase 2a): `"disjoint_only"` (Phase 1 default when omitted on single-cell/disjoint worlds) or `"volume_partitioned"` (Law A\*, enabling multi-cell overlapping exchange).
- `electrolyte` (optional, Phase 2b): required if and only if any grid species has `valence != 0` or is held by a `stage_read` closure; refused if declared on a purely neutral Phase 1/2a world.

### 5.4 Exhaustive Named Fail-Closed Refusals (Additions to Phase 1 §4.2)

All carry canonical prefix `"cells.operator.continuum_field_exchange@1: <name>: "`:

**Phase 2a Additions (`ConfigError` / runtime `valid = False`):**
1. `port_nongrid_mover_on_overlapping_port` (def-time): Under `overlap_mode = "volume_partitioned"`, any membrane route attached to continuum port `o_p` moves a species not in $\mathcal{S}_{\text{grid}}$ (would experience foreign volume scaling when neighbor cells overlap).
2. `invalid_overlap_mode` (def-time): Unknown `overlap_mode`, or multi-cell ports declared with `overlap_mode = "disjoint_only"`.
3. `multi_gauge_coupled_components` (def-time, `surface_field`/`specs`): `gauge_references` names two components coupled by any membrane, junction, or extracellular face, or names a reservoir/inactive/duplicate node.
4. `volume_partition_invariant` (runtime): Any voxel exhibits $\tilde W_{s,\mathbf{v}}^{\text{act}} > 1 + 16\varepsilon$ or non-finite $\sigma_p \notin (0, 1]$.

**Phase 2b Additions (`ConfigError` / runtime `valid = False`):**
5. `missing_electrolyte_spec` (def-time): Charged or `stage_read` grid species declared without `electrolyte` block (`counter_ion`, `background_ionic_strength_mM`).
6. `invalid_counter_ion` (def-time): Declared `counter_ion` unknown, $|z_{\text{bg}}| \neq 1$, listed in $\mathcal{S}_{\text{grid}}$, held by a `stage_read`, or moved by any membrane route on a continuum port patch.
7. `buffered_port_closure_mismatch` (def-time): A grid species is held by `rapid_proton_buffer@1` / `rapid_binding@1`, yet some continuum port `o_p` is not declared in that `stage_read` closure (or declares a different binder set than the grid).
8. `multi_charged_ports_same_cell_phase2` (def-time): One cell attaches membrane patches to more than one continuum port in buffered/charged (`electrolyte`) mode (requires nonzero exterior $\Delta\phi_o$).
9. `unsupported_composition` (def-time, grounding/topology guard): Any charged/buffered continuum port is not a declared `0 V` gauge reference or shares an electrically coupled component with a `reservoir=True` bath or another grounded node.
10. `unsupported_buffered_diffusivity_phase2` (def-time): General multi-ligand `rapid_binding@1` with unequal mobile binder diffusivities not yet qualified in Phase 2b.
11. `buffered_voxel_closure` (bind-time & runtime): Any voxel or initial sampled port fails $|g_L| \le 10^{-13} A_L$, $N_{L,\mathbf{v}} > 0$, $t^* > 0$, kinetic lag $\le 10^{-3}\text{ pX}$, or facilitated `BE` Newton residual tolerance.
12. `liquid_junction_envelope` (runtime): $|\Delta\phi_{\text{LJ}}| > \Delta\phi_{\max}$ or post-restage counter-ion $n_{s_{\text{bg}},o_p} \le 0$.

**Phase 2c Additions (`ConfigError`):**
13. `unsupported_finite_reservoir_buffered_phase2c` (def-time): Any `finite_reservoir` box face declared on a charged/buffered (`electrolyte`) continuum grid.
14. `invalid_grid` (def-time): Unknown `grid.face_flux_readout` value; `finite_reservoir` paired with `"periodic"` on the opposite face of the same axis; non-positive/non-finite `volume_pL`; missing/unknown species or non-positive/non-finite `initial_concentration_mM`.
15. `stiff_diffusion_substeps` (bind-time): Combined voxel + `finite_reservoir` convexity CFL requires `substeps > MAX_DIFFUSION_SUBSTEPS = 32`.

---

## 6. Staged Delivery Plan & Quantitative Independent Acceptance Criteria

### Phase 2a: Multi-Cell Overlapping Footprints on Neutral 3D Fields (32+ Moving Cells Target)

**Scope & Files Touched:**
- `src/cells/numerics/continuum_grid.py`: Add $O(S_g(V + PK))$ `compute_overlap_partitions` ($\sigma_p$), `sample_ports_partitioned`, and `unstage_ports_overlapping` (Law A\* Theorem 3-Multi with $O(S_g(V + PK))$ per-port attributed $Q_{\text{ret}}$ and exact pivot-reconciled `slot_debit_fmol` `[S_g, P, K_st]`); retain Phase 1 `unstage_ports` untouched for disjoint mode.
- `src/cells/operators/continuum_field_exchange.py`: Add `OverlappingContinuumFieldExchange(ContinuumFieldExchange)` (`OVERLAP_OPERATOR`) with scoped `VIEW_FIELDS = ("extracellular_volume",)`, `field_stage_volume_scale`, `field_volume_gauge_energy_pJ`, `field_last_interval_slot_debit_fmol`, exact mid-interval & boundary volume-gauge telescoping, and multi-cell/shared-route neutral admission.
- `src/cells/definitions/pump_composite_spec.py` & `src/cells/models/pump_composite.py`: Static `OVERLAP_OPERATOR` selection + widened `admitted_beside_rotors` for multi-cell neutral continuum.
- `src/cells/registry/buffered_proton_composition.py`: Scoped `_volume_changing_operator` admission for `continuum_field_exchange@1` ports disjoint from reaction/buffered nodes.
- `src/cells/numerics/surface_field.py`, `src/cells/models/surface_tissue.py`, `src/cells/models/surface_pump.py`, `src/cells/definitions/surface_pump_v3_spec.py`: Optional host-only multi-component `gauge_references` (for pure finite multi-cell worlds without a dummy bath, strictly D148 0-diff).
- Parametrized tests in `tests/unit/test_species_exchange.py` (Tier 1) and `tests/unit/test_secreted_species_runs.py` / `tests/unit/test_species_reactions_composition.py` (Tier 3, relocated from Tier 2 for nightly `strace` headroom; zero new test files under D224, with explicit cold 1-core runtime reporting).

**Quantitative Independent Acceptance Criteria (Phase 2a):**
1. **Two-Cell Overlapping Energy, Mass & Permutation Invariance:**
   - Two moving cells crossing identical coordinates ($W_{\mathbf{v}} = 2.0$, plus partial overlap $W_{\mathbf{v}} = 1.25$ and $W_{\mathbf{v}} = 0.6$) across a steep 3D gradient with mixed uptake, secretion, and deep depletion down to $C/C_0 \sim 10^{-5}$ (`nearest`, `trilinear`, `gaussian_3x3x3`, $K_{\text{exch}} \in \{1, 5\}$):
     - Total cell + grid mass closes to `<= 1e-13 fmol` and energy closes to **`< 1e-12 pJ`** at **every** mid-interval step and interval boundary;
     - Reversing cell enumeration order `(cell_0, cell_1) -> (cell_1, cell_0)` produces **bitwise identical (`0.0` diff)** grid, cell, and ledger trajectories;
     - Planted unrescaled Law A ($V_{o_p} = V_{\text{vox}}$ fixed at $W_{\mathbf{v}} = 2$) fails energy / positivity cleanly.
2. **32-Cell Overlapping Swarm + Hybrid Bioelectric/Rotor Scaling Benchmark:**
   - 32 moving cells on a 3D grid (e.g., $16\times 16\times 16$ or $32\times 32\times 16$, $S_g = 1\text{–}2$, `trilinear` and `gaussian_3x3x3`) with trajectories colliding heavily ($\max W_{\mathbf{v}} \ge 6$), each cell carrying buffered cytosolic $\text{H}^+$ + shared held FR-80 ionic bath `o_bath` + 2 coupled rotary motors (`32` independent $2\times 2$ SPD groups, $W = 64$ rotors) + `local_species_reactions@1` + 1 overlapping neutral continuum port:
     - All 17 host and device checks (`n_ledgers = 15`, `<= MAX_DEVICE_CHECKS = 31`) pass (`row_checks="device"` bitwise parity);
     - Reversing all 32 cells' declaration order matches grid and cell totals to `<= 1e-13` relative;
     - Bitwise checkpoint save/restart passes both mid-interval and at interval boundaries.
3. **Multi-Route Shared Exterior Port:**
   - Cell carrying two neutral routes (e.g., passive permeation + saturable uptake / reaction sink) facing one shared continuum port $o_p$ while overlapping a neighbor cell: `field_debit_sync <= 1e-14 fmol`, single footprint debit, exact closure.
4. **Extended 6-Check Raw-Voxel Audit & Spatial Replay v2 `field_exchange@1` Identity:**
   - Independent auditor (importing zero solver code) verifies all 6 checks (`<= 8 eps`), confirms `sum_k field_last_interval_slot_debit_fmol == field_last_interval_uptake_fmol` and exact voxel sum for $D = 0$, and catches a planted maintained-bath trace substitution immediately.
5. **D148 Static-Absence:**
   - `jax.make_jaxpr` diff against `d7788d4c4` on non-field `@3`, FR-80/FR-83 buffered-bath, rotor composite, and Phase 1 single-cell continuum worlds: **exact `0` diff**.

---

### Phase 2b: Buffered & Charged Exterior Voxels + Two-Plate Capacitance + Rotors on Buffered Continuum

**Scope & Files Touched:**
- `src/cells/numerics/continuum_grid.py`: Add vectorized buffered voxel equilibrium wrapper (`rapid_proton_buffer` / `rapid_binding`), buffered fractional-volume unstaging (`unstage_ports_buffered` with $\Phi_{\text{spec}}$ heat), buffered `EE`/`BE` facilitated diffusion (equal-$D$ Thomas + unequal-$D$ 1D tridiagonal M-matrix Newton), and liquid-junction diagnostic $|\Delta\phi_{\text{LJ}}|$.
- `src/cells/operators/continuum_field_exchange.py`: Add `BufferedContinuumFieldExchange(OverlappingContinuumFieldExchange)` (`BUFFERED_OPERATOR`) with electroneutral counter-ion re-staging, exact buffered $\Psi_{\text{vol}}$ volume-gauge bridge, $\Delta S_{c,\text{vox}}$ in `field_grid_energy`, and all Phase 2b fail-closed checks.
- `src/cells/registry/species_registry.py` & `src/cells/models/pump_composite.py`: Guarded admission in `check_stage_read_rows` and `rotor_errors` for Phase 2b buffered continuum worlds.
- Parametrized tests + SciPy BDF / analytical verification inside existing unit files (`tests/unit/test_species_exchange.py` [Tier 1], `tests/unit/test_proton_buffer_kind.py` [Tier 3], and `tests/unit/test_rotary_load_restart.py` [Tier 3]; zero new test files under D224).

**Quantitative Independent Acceptance Criteria (Phase 2b):**
1. **Buffered Exterior Equivalence & Deep Depletion (Invariant 3):**
   - Uniform buffered exterior continuum voxel at $h = 10^{-4}\text{ mM}$ ($\text{pH } 7.0$, $1.0\text{ mM}$ buffer at $\text{p}K_a = 7.0$, $H_{\text{eq}} = 0.5001\text{ mM}$) coupled to passive proton leak + `ion_rotary_serial@1` + `trapezoid_nonnegative@1` matches an unbuffered free-$\text{H}^+$ reference at $10^{-4}\text{ mM}$ in initial flux, PMF, rotor angular velocity, and work to **`<= 1e-11`** relative, closes energy to **`< 1e-12 pJ`** through $h/h_0 \sim 10^{-5}$, and catches planted total-$H_{\text{eq}}$ pricing ($\sim 227\text{ mV}$ shift).
2. **Two-Plate Capacitor Charge Consistency & Moving Electroneutral Re-Staging:**
   - Single-cell (`gauge_reference = o_0`) and two-cell (`gauge_references = [o_0, o_1]`) moving electrogenic proton uptake across a buffered gradient closes `@3`'s `charge`, `outside`, `total`, and `energy` ledgers to machine precision with $Q_{c_g} + Q_{o_g} = 0.0\text{ C}$, $|Q_{o_g} - (-C_g V_{m,g})| \le 10^{-25}\text{ C}$ at $\phi_{o_g} \equiv 0$, zero electrode charge/work, and exact `0.0 C` restage shift.
3. **Facilitated Buffered Diffusion Independent PDE Reference:**
   - 1D/3D buffered diffusion with (a) equal diffusivity $D_H = D_B$, (b) immobile buffer $D_B = 0$, and (c) facilitated mobile buffer $D_H = 16 D_B$ matches an independent SciPy `BDF` finite-volume reference to $O(\Delta x^2 + \Delta t^2)$ (2nd-order convergence ratios `3.9–4.1×`), closing `field_grid_energy` to **`< 1e-12 pJ`** with strictly monotone $Q_{\text{diff}} \ge 0$.
4. **Multi-Cell Overlapping Buffered Exchange & Multi-Route Shared Port:**
   - Two overlapping cells sharing buffered continuum voxels (both `nearest` zero-stirring and `trilinear`), one carrying passive proton leak + proton pump + `ion_rotary_serial@1` on its shared exterior port: exact `< 1e-12 pJ` closure, $t^* > 0$, bitwise `row_checks="device"` parity, bitwise checkpoint restart, and reversed-enumeration invariance.
5. **Planted Faults & D148 Static-Absence:**
   - Planted faults (omitted `counter_ion` breaking electroneutrality, $|\Delta\phi_{\text{LJ}}| > \Delta\phi_{\max}$, lag $> 10^{-3}\text{ pX}$, second charged port on same cell, naive $H$-proportional buffered debit yielding $Q < 0$, multi-gauge on gap-junction-coupled cells) all fail closed with their named errors.
   - `jax.make_jaxpr` diff on non-field, Phase 1, and Phase 2a neutral worlds: **exact `0` diff**.

---

### Phase 2c: Opt-In Face-Flux Readouts & Finite End-Reservoirs (Approved Scope)
- Opt-in `grid.face_flux_readout` (`"none"` default / `"axis_totals"` / `"full_faces"`) in canonical `(x, y, z)` order across neutral Phase 1/2a and buffered Phase 2b diffusion (§4.1), bounded by `max_working_bytes`;
- Opt-in `finite_reservoir` box boundary faces on neutral Phase 1/2a grids with exact host-precomputed Rank-2 Schur / Sherman-Morrison `BE` solve, combined voxel + reservoir `EE` convexity CFL, `W_bc == 0.0`, `< 1e-12 pJ` closure, and fail-closed `unsupported_finite_reservoir_buffered_phase2c` on charged/buffered grids (§4.2);
- Exact D148 static-absence (`0`-diff jaxprs vs Phase 2b) whenever `face_flux_readout == "none"` and no `finite_reservoir` face is declared.
- *(Explicitly deferred outside Phase 2c: prescribed divergence-free advection velocity fields $\nabla \cdot \mathbf{u} = 0$.)*
