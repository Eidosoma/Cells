# FR-84: Conservative Moving-Cell ↔ 3D Reaction-Diffusion Continuum Field Exchange

**Status:** Phase 1 landed (D491, hardened D493), Phase 2a landed (D494), Phase 2b landed (D496), and Phase 2c landed (D497; see [MOVING_FIELD_EXCHANGE_PHASE2_DESIGN.md](MOVING_FIELD_EXCHANGE_PHASE2_DESIGN.md))  
**Date:** 2026-12-08 (UTC); updated 2026-12-10 (UTC)  
**Repository path:** `docs/MOVING_FIELD_EXCHANGE_DESIGN.md`  
**Engine models run:** `cells.model.resolved_pump_composite@1` over `cells.model.resolved_pump_tissue@3` (CPU FP64 in Phase 1; `ARS(2,2,2)` and IMEX Euler) with new composite operator `cells.operator.continuum_field_exchange@1`  
**Contracts and references grounded:** `src/cells/operators/contract.py`, `src/cells/operators/liquid_routing.py`, `src/cells/operators/bath_schedule.py`, `src/cells/operators/species_reactions.py`, `src/cells/kinds/proton_buffer.py`, `docs/BUFFERED_HELD_BATH_DESIGN.md` (FR-80), `src/cells/models/pump_composite.py`, `src/cells/models/pump_composite_adapter.py`, `src/cells/models/surface_pump_v3.py`, `src/cells/models/surface_tissue.py`, `src/cells/models/surface_pump.py`, `src/cells/models/surface_pump_checks.py`, `src/cells/numerics/surface_field.py`, `src/cells/numerics/ideal_mixing.py`, `src/cells/laws/routes/passive_permeation.py`, `src/cells/laws/reactions/rapid_proton_buffer.py`, `src/cells/laws/reactions/rapid_binding.py`, `src/cells/registry/species_registry.py`, `src/cells/registry/buffered_proton_composition.py`, `src/cells/execution/vector_windows.py`, `src/cells/records/spatial_replay_contract.py`, `visualizer/docs/spatial_replay_v2/FIELDS.md`.

---

## 0. Executive Summary

| Aspect | Locked Architectural Decision |
| --- | --- |
| **Today** | `resolved_pump_tissue@3` models fixed unstructured extracellular nodes and faces (explicit neutral faces, static sparse Cholesky graph capped at `SPARSE_MAX_NODES = 65536`, `FIELD_INPUT_NODE_CAP = 64`), and `liquid_routing@1` routes fixed well-mixed nodes. Neither supports translating cells exchanging conservatively with a 3D/nD continuum field. |
| **Architecture (Option A, locked)** | New composite operator `cells.operator.continuum_field_exchange@1` (`src/cells/operators/continuum_field_exchange.py`) backed by pure array kernels in `src/cells/numerics/continuum_grid.py`. Owns a uniform 3D/nD cell-centered finite-volume grid and couples to `@3` via **Coupled Finite-Extracellular-Node Staging** (`ENTITY_WRITES` on `extracellular_amount_increment`, `ROW_MOVES = "conversion"`, `VIEW_FIELDS = ()`). **Zero edits to `@3`** and **0-diff jaxprs** on all non-field worlds (D148). |
| **Deep-depletion thermodynamic closure (critical upgrade)** | Rather than holding a `reservoir = True` port fixed at start-of-interval $c_{\text{old}}$ (which incurs an $O(\Delta t_{\text{exch}})$ holding-work error $\sim \frac{1}{2} RT(\Delta n)^2/n_{\text{old}}$ blowing up to $> 10^{-1}\text{ pJ}$ under deep depletion $C/C_0 \sim 10^{-5}$), each continuum port $p$ binds to a **live finite `@3` extracellular staging node** $o_p$ (`reservoir = False`, $V_{o_p} = V_{\text{vox}}$). During each exchange interval, $o_p$ depletes self-consistently inside `@3`'s IMEX stages ($\delta E_{\text{hold}} \equiv 0$ identically), then unstages onto the anchored footprint voxels with exact finite-amplitude non-negative stencil heat $Q_{\text{stencil}} \ge 0$ for both uptake and secretion. Verified on CPU FP64 to close total cell + grid free energy to **`< 1e-12 pJ`** (measured **`9.95e-14`–`3.13e-13 pJ`** down to $C/C_0 = 8.14 \times 10^{-6}$, and **`8.88e-16 pJ`** at $99.99\%$ single-interval depletion across a $100\times$ 3D jump). |
| **Grid transport & dissipation** | Uniform 3D Cartesian grid (`periodic` / `neumann` defaults; optional `dirichlet` walls) integrated by Strang-split 1D ADI Crank-Nicolson ($\mathcal{C}_d(\tau) = \text{BE}_d(\tau_{\text{sub}}/2)\circ\text{EE}_d(\tau_{\text{sub}}/2)$) with host-precomputed Thomas / Sherman-Morrison tridiagonal factors, D266 single-expression flux-form reconstruction, 2nd-order space/time accuracy, and **manifestly non-negative** `ideal_mixing.phi` + Bregman dissipation ($Q_{\text{grid,diff}} \ge 0$), closing $\Delta F_{\text{grid,diff}} + Q_{\text{grid,diff}} - W_{\text{grid,bc}} = 0$ to machine precision. |
| **Moving-footprint conservation & auditability** | Conservative physical overlap stencils (`nearest`, `trilinear` default, `gaussian_3x3x3`) with exact pivot-remainder partition of unity ($\sum_m w_{p,m} = 1$). Zero-uptake translation produces **exact IEEE-754 `0.0`** voxel and cell change. Every exchange interval samples directly from raw saved voxel inventories $N(t_m)$ and records `(sample_time, anchored_voxels, anchored_weights, sampled_concentration_mM, post_exchange_concentration_mM, last_interval_uptake_fmol)`, enabling independent raw-voxel reconstruction to **`<= 8 eps`** (`3.61e-16` measured) and immediate detection of substituted maintained-bath traces (`64.0%` mismatch detected). |
| **Five locked invariants** | (1) Single shared footprint sample per port/interval debited once; (2) Shared-stock multi-port debiting vs distinct physical reservoirs preserving opposing-port dissipation heat; (3) Buffered finite continuum exterior (`rapid_proton_buffer@1`/`rapid_binding@1`) + two-plate capacitance $-C(V_i - V_o)$ at $\phi_o = 0$; (4) Independent voxel-level sample reconstruction & auditability; (5) Exact `< 1e-12 pJ` finite-debit energy closure through severe depletion ($C/C_0 \sim 10^{-5}$). |
| **Staged delivery** | **Phase 1 (landed D491/D493):** Single moving/stationary cell (1 shared port or $P \ge 2$ disjoint ports on that cell), neutral 3D/nD diffusion (`periodic` / `neumann` / optional `dirichlet`), Coupled Finite-Extracellular-Node Staging, exact audit trail, CPU FP64 with `row_checks="device"` parity, rotor/reaction/hybrid buffered-bath composition. **Phase 2 (landed D494/D496/D497):** Multi-cell overlapping footprints (Phase 2a), buffered exterior voxels (FR-80 envelope theorem) + two-plate capacitor + electroneutral bulk re-staging (Phase 2b), and opt-in `face_flux_readout` & `finite_reservoir` box boundary faces (Phase 2c; divergence-free advection deferred to Phase 2d per [MOVING_FIELD_EXCHANGE_PHASE2_DESIGN.md](MOVING_FIELD_EXCHANGE_PHASE2_DESIGN.md) and [CURRENT_PLAN.md](CURRENT_PLAN.md)). **Phase 3:** Closed-loop self-propelled motility from rotary actuators (FR-88 landed D497) + Spatial Replay v2 `FIELDS.md` exporter. |

---

## 1. Motivation & General Physical Scope

Many biophysical and bioenergetic systems involve motile, translating, or spatially extended cells exchanging dissolved chemical species with a continuous three-dimensional (or 1D/2D slab) extracellular medium:

- **Nutrient uptake, deep local depletion, and wake formation:** Translating or stationary cells consuming neutral substrates or dissolved gases from a diffusive medium, potentially depleting the local concentration boundary layer by five or more orders of magnitude ($C/C_0 \sim 10^{-5}$) and leaving a trailing wake that relaxes by diffusion.
- **Metabolic secretion and paracrine gradients:** Cells secreting neutral products or signaling solutes into a finite continuum box with Neumann (no-flux closed chamber), Periodic, or Dirichlet (perfused boundary) conditions.
- **Spatially extended / polarized multi-port transport:** Cells whose distinct surface patches sample different locations in a spatial gradient ($c_{\text{high}} \neq c_{\text{low}}$), generating steady transcellular fluxes with zero net cellular inventory change ($J_{\text{net}} = 0$) but strictly positive thermodynamic dissipation and work transfer ($\dot Q = -\dot F_{\text{grid}} > 0$).
- **Sensory-regulatory coupling and chemotactic motility:** Cells whose internal regulatory networks or rotary actuators read the local extracellular concentration along their trajectory while simultaneously consuming or metabolizing the same or coupled solutes.
- **Buffered exterior ion / proton microenvironments (Phase 2):** Cells carrying electrogenic proton leaks, pumps, or proton-driven rotary motors in a finite buffered continuum electrolyte where extracellular buffer equilibration controls free $\text{H}^+$ chemical potential $\mu_H^{\text{free}}$ while the exterior carries the opposite two-plate transmembrane capacitor charge $-C(V_i - V_o)$ at zero reference voltage gauge ($\phi_o = 0$).

### Why Existing Cells Mechanisms Are Insufficient

1. **`resolved_pump_tissue@3` unstructured extracellular faces (`surface_tissue.py`, `surface_field.py`):** Membrane-to-outside links (`membrane_outside`) are static layout indices hashed into `batch_signature`. Extracellular nodes carry every species of the model and enter the electrostatic capacitor/Laplacian solver (`SPARSE_MAX_NODES = 65536`; dynamic mask/capacitance refresh is hard-capped at `FIELD_INPUT_NODE_CAP = 64`). Neutral face diffusion runs only in explicit ARS(2,2,2) stages with no advection and no fractional multi-voxel footprints.
2. **`cells.operator.liquid_routing@1` (`liquid_routing.py`):** Routes well-mixed liquid portions and piecewise-constant flows between a small number of fixed finite nodes (`propagators.MAX_NODES`), and refuses membrane crossings across routed nodes (`surface_crossings`).
3. **`cells.operator.scheduled_bath_composition@1` (`bath_schedule.py`):** Imposes prescribed time-varying concentrations on held baths (`reservoir = True`) without finite extracellular depletion, spatial diffusion, or conservative wake feedback.

### Explicit Scope Boundaries (Non-Goals in v1)

The following physics are explicitly out of scope for FR-84 Phases 1–3 and remain fail-closed unless designed and qualified separately:

- Full 3D Poisson–Nernst–Planck (PNP) electrodiffusion with spatially varying exterior electrostatic potential $\phi_o(\mathbf{x}, t)$ (Phases 1–2 assume the uniform exterior gauge $\phi_o \equiv 0$, enforced in Phase 2 by a quantitative swamping-salt / liquid-junction potential bound).
- Continuum momentum / Stokes / Navier–Stokes fluid flow solvers (Phase 2 admits prescribed divergence-free velocity fields $\nabla \cdot \mathbf{u} = 0$; Phase 3 uses linear low-Reynolds mobility tensors $\mathbf{v}_c = \mathbf{M}_{v\omega}\boldsymbol{\omega}$).
- Adaptive mesh refinement, unstructured finite-element meshes, or cell volume change / division on continuum grids.
- GPU execution in Phase 1 (qualified on CPU FP64 first; deterministic GPU qualification follows D181/D336/D454 governance).

---

## 2. Mathematical Formulation & Conservation Laws

### 2.1 Finite-Volume 3D/nD Regular Grid, Boundary Conditions & Discrete Entropy Production

#### Geometry and State

Consider a regular cell-centered Cartesian domain $\Omega = [x_{\text{low}}, x_{\text{high}}] \times [y_{\text{low}}, y_{\text{high}}] \times [z_{\text{low}}, z_{\text{high}}]$ partitioned into $N_x \times N_y \times N_z$ uniform voxels (1D and 2D domains are exact special cases with $N_y = N_z = 1$ or $N_z = 1$, unifying 1D/2D/3D with one static array layout).

- **Voxel indices:** $\mathbf{v} = (i, j, k)$ with $0 \le i < N_x$, $0 \le j < N_y$, $0 \le k < N_z$.
- **Grid spacings (m):** $\Delta \mathbf{x} = (\Delta x, \Delta y, \Delta z) > \mathbf{0}$, with voxel centers
  $$\mathbf{x}_{\mathbf{v}} = \mathbf{x}_{\text{low}} + \bigl(i + \tfrac{1}{2},\, j + \tfrac{1}{2},\, k + \tfrac{1}{2}\bigr) \odot \Delta \mathbf{x}.$$
- **Voxel volume (pL):** $V_{\text{vox}} = 10^{15}\,\Delta x\,\Delta y\,\Delta z$ ($1\text{ m}^3 = 10^{15}\text{ pL}$).
- **Conserved voxel inventory (fmol):** $N_{s,\mathbf{v}} \ge 0$ for each grid-carried species $s \in \mathcal{S}_{\text{grid}}$, stored in array order `[field_species, field_z, field_y, field_x]` (`x` last and contiguous, matching `visualizer/docs/spatial_replay_v2/FIELDS.md` linear index `idx = i + Nx * (j + Ny * k)`).
- **Voxel concentration (mM = fmol/pL):** $C_{s,\mathbf{v}} = N_{s,\mathbf{v}} / V_{\text{vox}}$.

In `@3`'s $1\text{ mM}$ chemical-potential frame (`surface_tissue.balances`, `liquid_routing.free_energy`), the ideal chemical free energy of the continuum grid (Phase 1 neutral solutes) is:
$$F_{\text{grid}}(\mathbf{N}) = 10^{-3} RT \sum_{s \in \mathcal{S}_{\text{grid}}} \sum_{\mathbf{v}} N_{s,\mathbf{v}} \left(\ln\frac{N_{s,\mathbf{v}}}{V_{\text{vox}}} - 1\right) \quad (\text{pJ}),$$
with $0 \ln 0 \equiv 0$, $R = 8.314462618\text{ J mol}^{-1}\text{ K}^{-1}$, and temperature $T$ taken from `@3`'s `p.temperature`. Its cancellation-free change from initial reference amounts $N_{s,\mathbf{v}}^{(0)}$ uses the exact form of `surface_tissue.balances`:
$$\Delta F_{\text{grid}} = 10^{-3} RT \sum_{s,\mathbf{v}} \left[\Delta N_{s,\mathbf{v}}\left(\ln\frac{N_{s,\mathbf{v}}^{(0)}}{V_{\text{vox}}} - 1\right) + \bigl(N_{s,\mathbf{v}}^{(0)} + \Delta N_{s,\mathbf{v}}\bigr)\ln\!\left(1 + \frac{\Delta N_{s,\mathbf{v}}}{N_{s,\mathbf{v}}^{(0)}}\right)\right],$$
where $\Delta N_{s,\mathbf{v}} = N_{s,\mathbf{v}} - N_{s,\mathbf{v}}^{(0)}$. (In Phase 2 with buffered exterior voxels, $F_{\text{grid}}$ adds $S_{c,\text{vox}}$ via `rapid_binding.booked_change_pJ`; see §2.4.)

#### Flux-Form Diffusion & Boundary Conditions

For species $s$ with constant isotropic (or diagonal anisotropic $D_{s,d} \ge 0$) diffusivity $D_s \ge 0$ ($\text{m}^2/\text{s}$), each interior face $e = (\mathbf{u}, \mathbf{v})$ normal to axis $d \in \{x, y, z\}$ has face area $A_d = \prod_{d' \neq d}\Delta x_{d'}$, center-to-center distance $\Delta x_d$, conductance $\kappa_{s,d} = 10^{15} D_s A_d / \Delta x_d$ ($\text{pL/s}$), and rate constant:
$$\alpha_{s,d} = \frac{\kappa_{s,d}}{V_{\text{vox}}} = \frac{D_s}{\Delta x_d^2} \quad (\text{s}^{-1}).$$
The diffusive molar flux from $\mathbf{u}$ to $\mathbf{v}$ is $J_{s,e}^{\text{diff}} = \kappa_{s,d}(C_{s,\mathbf{u}} - C_{s,\mathbf{v}}) = \alpha_{s,d}(N_{s,\mathbf{u}} - N_{s,\mathbf{v}})$ ($\text{fmol/s}$).

Each of the six box faces $(d, \pm) \in \{x^-, x^+, y^-, y^+, z^-, z^+\}$ declares one boundary condition (with `periodic` required on both ends of an axis when selected):

1. **`neumann` (no-flux / reflecting wall; Phase 1 default for closed domains):** $J_{s,b}^{\text{bc}} \equiv 0$. Zero boundary transfer, zero boundary work.
2. **`periodic` (Phase 1 default for unbounded/periodic domains):** Connects index $N_d - 1$ to index $0$ as an interior face with conductance $\kappa_{s,d}$. Exact mass conservation, zero boundary work.
3. **`dirichlet` (optional held boundary reservoir concentration $c_{s,b} > 0$ at the physical domain boundary face, distance $L_{\text{bc}} = \Delta x_d / 2$ from the boundary voxel center):**
   $$\kappa_{s,d}^{\text{bc}} = 2\,\kappa_{s,d}, \qquad \alpha_{s,d}^{\text{bc}} = 2\,\alpha_{s,d}, \qquad J_{s,b}^{\text{bc}} = \kappa_{s,d}^{\text{bc}}\bigl(c_{s,b} - C_{s,\mathbf{v}_b}\bigr) \quad (\text{fmol/s, positive into grid}).$$
   Half-cell boundary distance $L_{\text{bc}} = \Delta x_d / 2$ provides exact 2nd-order spatial accuracy for cell-centered finite volumes. Over any step transferring $\Delta M_{s,b}^{\text{bc}}$ (fmol, positive into grid), the operator books:
   - $\Delta N_{s,\text{bc\_source}} = \max(\Delta M_{s,b}^{\text{bc}}, 0)$ and $\Delta N_{s,\text{bc\_sink}} = \max(-\Delta M_{s,b}^{\text{bc}}, 0)$, and
   - exact Dirichlet boundary reservoir work:
     $$\Delta W_{\text{grid,bc}} = 10^{-3} RT \sum_{s,b} \ln(c_{s,b})\,\Delta M_{s,b}^{\text{bc}} \quad (\text{pJ}).$$

#### Time Integration: Strang-Split 1D ADI Crank-Nicolson with Exact Non-Negative Dissipation

Over any continuum diffusion step of duration $h$, the 3D diffusion operator advances via a time-symmetric 1D ADI palindrome:
$$\Phi_h^{\text{ADI-CN}} = \mathcal{C}_x(h/2) \circ \mathcal{C}_y(h/2) \circ \mathcal{C}_z(h) \circ \mathcal{C}_y(h/2) \circ \mathcal{C}_x(h/2),$$
where axes with $N_d = 1$ (and non-Dirichlet BCs) are statically skipped at trace time, and each 1D Crank-Nicolson sweep $\mathcal{C}_d(\tau)$ is factored into $m_d \ge 1$ identical sub-steps of size $\tau_{\text{sub}} = \tau / m_d$, each written as the **exact composition of a half-step Explicit Euler followed by a half-step Backward Euler**:
$$\mathcal{C}_d(\tau) = \Bigl[\,\text{BE}_d(\tau_{\text{sub}}/2) \circ \text{EE}_d(\tau_{\text{sub}}/2)\,\Bigr]^{m_d}.$$

**Exact properties of $\text{BE}_d(\sigma) \circ \text{EE}_d(\sigma)$ ($\sigma = \tau_{\text{sub}}/2$):**

1. **Second-order accuracy in space and time:** $(I - \sigma L_d)^{-1}(I + \sigma L_d)$ is algebraically identical to 1D Crank-Nicolson ($O(\tau_{\text{sub}}^2)$), and the outer $X(h/2)Y(h/2)Z(h)Y(h/2)X(h/2)$ palindrome is time-symmetric ($O(h^2)$ globally).
2. **Strict positivity & 1D CFL substepping bound:** $\text{EE}_d(\sigma)$ writes every voxel's intermediate concentration $C_j^{\star}$ as a convex combination of $C_j^{(0)}$ and its two 1D neighbors (or Dirichlet face), guaranteeing strict positivity unconditionally whenever:
   $$r_{\max,d} \equiv \gamma_{\text{bc},d}\,\alpha_{s,d}\,\frac{\tau}{2 m_d} \le 1, \qquad \gamma_{\text{bc},d} = \begin{cases} 4 & \text{if } N_d = 1 \text{ with two Dirichlet faces}, \\ 3 & \text{if } N_d \ge 2 \text{ with at least one Dirichlet face}, \\ 2 & \text{if Neumann or periodic}. \end{cases}$$
   At bind time, the host computes static integer $m_d = \max\!\bigl(1, \lceil \max_s(\gamma_{\text{bc},d}\alpha_{s,d}\tau/2)\rceil\bigr)$ per active axis and refuses fail-closed if $m_d > \text{MAX\_DIFFUSION\_SUBSTEPS} = 32$. Because $I - \sigma L_d$ is a strictly diagonally dominant symmetric M-matrix, $\text{BE}_d(\sigma)$ preserves strict positivity unconditionally for any $\sigma > 0$.
3. **Exact, manifestly non-negative discrete dissipation (D246 ruling 3 — never a remainder):**
   - **Explicit half-sweep $\text{EE}_d(\sigma)$:** Using `src/cells/numerics/ideal_mixing.py`'s cancellation-free $\phi(u) = u\ln u - u + 1 \ge 0$:
     $$\Delta Q_{\text{EE},d} = 10^{-3} RT V_{\text{vox}} \sum_{s,j} C_{s,j}^{\star} \Bigl[ (1 - r_{j-\frac{1}{2}} - r_{j+\frac{1}{2}})\phi\!\left(\frac{C_{s,j}^{(0)}}{C_{s,j}^{\star}}\right) + r_{j-\frac{1}{2}}\phi\!\left(\frac{C_{s,j-1}^{(0)}}{C_{s,j}^{\star}}\right) + r_{j+\frac{1}{2}}\phi\!\left(\frac{C_{s,j+1}^{(0)}}{C_{s,j}^{\star}}\right) \Bigr] + 10^{-3} RT V_{\text{vox}} \sum_{s,b} r_{s,b}^{\text{bc}}\, c_{s,b}\, \phi\!\left(\frac{C_{s,\mathbf{v}_b}^{(0)}}{c_{s,b}}\right) \ge 0,$$
     closing $\Delta F_{\text{EE},d} + \Delta Q_{\text{EE},d} - \Delta W_{\text{EE,bc}} \equiv 0$ identically.
   - **Implicit half-sweep $\text{BE}_d(\sigma)$:** Solving $(I - \sigma L_d)N^{(1)} = N^{\star} + \sigma b_{\text{bc}}$ by a host-precomputed $O(N_d)$ tridiagonal Thomas solve (with Sherman-Morrison for periodic BCs), then reconstructing every face transfer $\Delta M_{s,e} = \sigma \kappa_{s,e}(C_{\mathbf{u}}^{(1)} - C_{\mathbf{v}}^{(1)})$ and boundary transfer $\Delta M_{s,b}^{\text{bc}} = \sigma\kappa_{s,b}^{\text{bc}}(c_{s,b} - C_{\mathbf{v}_b}^{(1)})$ **once** and updating $N^{\text{new}} = N^{\star} - \nabla \cdot \Delta M + \Delta M^{\text{bc}}$ (D266 single-expression conservation; verified reconstruction error `6.66e-16 fmol`), the exact Backward-Euler Bregman identity yields:
     $$\Delta Q_{\text{BE},d} = \underbrace{10^{-3} RT\,\sigma \sum_{s,e=(\mathbf{u},\mathbf{v})} \kappa_{s,e}\bigl(C_{\mathbf{u}}^{(1)} - C_{\mathbf{v}}^{(1)}\bigr)\ln\frac{C_{\mathbf{u}}^{(1)}}{C_{\mathbf{v}}^{(1)}}}_{\ge 0 \text{ (interior diffusive rate heat)}} + \underbrace{10^{-3} RT\,\sigma \sum_{s,b} \kappa_{s,b}^{\text{bc}}\bigl(c_{s,b} - C_{\mathbf{v}_b}^{(1)}\bigr)\ln\frac{c_{s,b}}{C_{\mathbf{v}_b}^{(1)}}}_{\ge 0 \text{ (Dirichlet boundary rate heat)}} + \underbrace{10^{-3} RT\,V_{\text{vox}} \sum_{s,\mathbf{v}} C_{s,\mathbf{v}}^{(1)}\,\phi\!\left(\frac{C_{s,\mathbf{v}}^{\star}}{C_{s,\mathbf{v}}^{(1)}}\right)}_{\ge 0 \text{ (exact Bregman excess } D_g(N^{\star}\|N^{(1)}) \text{)}} \ge 0,$$
     closing $\Delta F_{\text{BE},d} + \Delta Q_{\text{BE},d} - \Delta W_{\text{BE,bc}} \equiv 0$ to machine precision.

---

### 2.2 Critical Thermodynamic Upgrade: Exact Finite-Debit Chemical-Potential Pricing Under Deep Depletion

#### Why Naive Held-Port Start-of-Interval Pricing Fails Under Deep Depletion

Consider a cell exchanging $\Delta n_s > 0$ over an exchange interval $\Delta t_{\text{exch}}$ with a finite voxel initially holding $n_{\text{old}} = V_{\text{vox}} c_{\text{old}}$. Under a naive held-port (`reservoir = True`) coupling fixed at start-of-interval concentration $c_{\text{old}}$:

- The cell prices its uptake at $\mu_s(c_{\text{old}})\,\Delta n_s$, while the finite voxel's actual free-energy change is $\Delta F_{\text{vox}} = F_{\text{vox}}(n_{\text{old}} - \Delta n_s) - F_{\text{vox}}(n_{\text{old}}) = -\bar\mu_s\,\Delta n_s$, where $\bar\mu_s = \frac{F_{\text{vox}}(n_{\text{old}}) - F_{\text{vox}}(n_{\text{new}})}{\Delta n_s} < \mu_s(c_{\text{old}})$ is the exact divided-difference (logarithmic-mean) potential.
- The per-interval energy discrepancy is:
  $$\delta E_{\text{hold}} = \Delta F_{\text{vox}} + \mu_s(c_{\text{old}})\,\Delta n_s = 10^{-3} RT\, n_{\text{old}}\,\phi\!\left(\frac{n_{\text{new}}}{n_{\text{old}}}\right) = \frac{1}{2}\cdot 10^{-3} RT\,\frac{(\Delta n_s)^2}{n_{\text{old}}} + O\!\left(\frac{(\Delta n_s)^3}{n_{\text{old}}^2}\right) > 0.$$
- Because $\Delta n_s = O(\Delta t_{\text{exch}})$, each interval incurs $O(\Delta t_{\text{exch}}^2)$ error, summing over $T / \Delta t_{\text{exch}}$ intervals to a **first-order $O(\Delta t_{\text{exch}})$ cumulative First-Law violation**. Under deep solute depletion ($C(t)/C_0 \to 10^{-5}$ with exponential time constant $\tau = V_{\text{vox}}/\kappa$), every interval removes a fixed fraction $\Delta n_s / n_{\text{old}} \approx \Delta t_{\text{exch}} / \tau$, so:
  $$\sum_{m} \delta E_{\text{hold},m} \approx \frac{1}{2}\cdot 10^{-3} RT\, N_0\,\frac{\Delta t_{\text{exch}}}{\tau} = O(\Delta t_{\text{exch}}),$$
  which exceeds `1e-2 pJ` even at $\Delta t_{\text{exch}} = 1\text{ ms}$ (while mass conservation holds to `1e-15 fmol`), biases the final concentration by $> 35\%$, and can over-draw the voxel negative ($n_{\text{new}} < 0$) if $\Delta t_{\text{exch}} \ge \tau$.

#### Head-to-Head Comparison of Four Pricing Formulations (Verified on CPU FP64)

We evaluate four candidate exchange formulations across a severe closed-world depletion benchmark ($V_{\text{vox}} = 1.0\text{ pL}$, $C_0 = 1.0\text{ mM}$, $\kappa = 10.0\text{ pL/s}$, $\tau = 0.1\text{ s}$, $T = 1.2\text{ s}$, depleting to $C/C_0 = 8.144 \times 10^{-6}$, $20$ inner substeps per exchange interval; standalone script `verify_depletion_pricing.py`, CPU FP64):

| Formulation | $\Delta t_{\text{exch}} = 10\text{ ms}$ Energy Err (pJ) | $\Delta t_{\text{exch}} = 5\text{ ms}$ Energy Err (pJ) | $\Delta t_{\text{exch}} = 2.5\text{ ms}$ Energy Err (pJ) | $\Delta t_{\text{exch}} = 1\text{ ms}$ Energy Err (pJ) | Final $C/C_0$ at $10\text{ ms}$ (Exact: $8.1441\times 10^{-6}$) | Fits Single-Pass `split_step` & D246? |
| --- | --- | --- | --- | --- | --- | --- |
| **(1) Naive held-start** (`reservoir=True`, $c_{\text{old}}$) | **`0.133395`** | **`0.065537`** ($2.04\times$, $O(\Delta t_{\text{exch}})$) | **`0.032489`** ($2.02\times$) | **`0.012930`** (mass err `3.95e-14`) | $5.229\times 10^{-6}$ ($-35.8\%$ error!) | Fails energy by $> 10^4\times$ above `1e-6 pJ`; risks $N < 0$. |
| **(2a) Predictor-midpoint held port** ($\hat c_{\text{mid}}$) | `5.705e-03` | `1.383e-03` ($4.12\times$, $O(\Delta t_{\text{exch}}^2)$) | `3.407e-04` ($4.06\times$) | `5.402e-05` | $8.278\times 10^{-6}$ ($+1.6\%$) | Still $> 10^{-5}\text{ pJ}$, predictor fails for nonlinear transporters, risks $N < 0$. |
| **(2b) Implicit log-mean held port** ($\bar c_{\text{FP}} = e^{\bar\mu/RT}$) | `2.203e-13` (30 FP iters) | `3.766e-13` (30 FP iters) | `2.082e-12` (30 FP iters) | `2.458e-12` (30 FP iters) | $8.113\times 10^{-6}$ ($-0.39\%$) | **No:** requires outer nonlinear fixed-point loop around `@3`'s `I_dt` (up to $30\times$ cost); retroactive ex-post re-pricing without iteration violates the 2nd Law (counterexample below). |
| **(3a) Coupled Finite-Extracellular-Node Staging (exact passive booking)** — **LOCKED** | **`1.421e-13`** (`0.0 fmol` mass err) | **`9.948e-14`** (`3.77e-15 fmol`) | **`1.990e-13`** (`4.00e-15 fmol`) | **`3.126e-13`** (`1.35e-14 fmol`) | **`8.144124e-06`** (exact to 11+ digits!) | **Yes!** Single pass, zero `@3` edits, unconditional $N' > 0$, $\delta E_{\text{hold}} \equiv 0$, native buffered exterior & two-plate capacitance! |
| **(3b) Coupled Finite-Extracellular-Node Staging (`ARS(2,2,2)` trapezoid heat)** | `8.493e-05` | `2.123e-05` ($4.00\times$) | `5.308e-06` ($4.00\times$) | `8.493e-07` ($O(\Delta t_{\text{inner}}^2)$) | **`8.144124e-06`** (exact!) | **Yes!** Error depends **only** on inner `@3` step $\Delta t$, **independent of $\Delta t_{\text{exch}}$**, with $\delta E_{\text{hold}} \equiv 0$. |

**Why ex-post logarithmic-mean re-pricing on a held-start port is thermodynamically invalid:** If a cell runs at held $c_{\text{old}}$ and the operator retroactively adjusts booked dissipation by $(\bar\mu_{\text{vox}} - \mu(c_{\text{old}}))\Delta n < 0$, the adjusted heat can become **strictly negative** whenever $c_{\text{cell}} \in (c_{\text{new}}, c_{\text{old}})$ near equilibrium. In `verify_depletion_pricing.py` (voxel $1.0\text{ mM} \to 0.90\text{ mM}$ feeding a cell at $0.96\text{ mM}$), held-start dissipation is $+1.039 \times 10^{-2}\text{ pJ}$, while ex-post log-mean adjustment produces **`-2.952e-3 pJ < 0`**, violating both the Second Law and D246 ruling 3.

#### Locked Design: Coupled Finite-Extracellular-Node Staging

**Architectural principle:** Rather than presenting a fictitious infinite reservoir (`reservoir = True`) to `@3`, each continuum-coupled exterior port $p \in \{0, \dots, P-1\}$ binds 1-to-1 to a **live finite `@3` extracellular staging node** $o_p$ declared with **`reservoir = False`** and volume **$V_{o_p} = V_{\text{vox}}$**!

- **Pure finite-exterior topology** (e.g., single cell with finite continuum exterior `o_0` at `gauge_reference = o_0`, or polarized cell with finite neutral ports `o_0, o_1`): per `src/cells/numerics/surface_field.py:240–336`, `membrane_active` joins the cell and its finite port(s) into one capacitor component, `o_0` is fixed at $\phi_{o_0} \equiv 0$, and `o_0` literally carries the opposite two-plate capacitor charge $Q_{o_0} = -C(V_i - V_o)$ in `@3`'s `charge` ledger (`Q_c + Q_{o_0} = 0` identically, with zero virtual electrode).
- **Hybrid bioelectric + neutral-continuum topology (Phase 1 composition with held ionic baths & rotors):** A cell may face BOTH a held ionic bath `o_bath` (`reservoir = True`, `boundary_potential_V = 0.0`, e.g., an FR-80 buffered static bath driving electrogenic channels, pumps, and `ion_rotary_serial@1`) AND one or more finite neutral continuum ports `o_p` (`reservoir = False`, $V_{o_p} = V_{\text{vox}}$) carrying ONLY neutral grid solutes ($z_s = 0$). By `surface_field.py:292–336`:
  1. `{cell, o_bath, o_p}` form a single capacitor component anchored by `o_bath`, so `reached == set(groups)` passes `surface_field.bind` with **zero extra outside faces and zero edits to `surface_field.py`**.
  2. Because zero net charge crosses the neutral-only patch $m_p$, $Q_{o_p}(t) \equiv 0$, so `surface_field.solve` sets $\phi_{o_p} \equiv \phi_c$, giving $\frac{1}{2}C_p(\phi_c - \phi_{o_p})^2 \equiv 0$ and $Q_c = C_{\text{bath}}(\phi_c - \phi_{o_{\text{bath}}})$ — **zero capacitive distortion of $V_m$ or membrane energy**!
- **Exact staging and unstaging over each exchange interval $[t_m, t_{m+1})$ ($\Delta t_{\text{exch}} = K_{\text{exch}}\Delta t$):**
  1. **Stage at $t_m$:** From raw voxel inventory $N(t_m)$ and compact normalized footprint stencil $(\mathbf{v}_{p,m}, w_{p,m})$ at $\mathbf{x}_p(t_m)$, sample the exact footprint stock:
     $$C_{s,p}^{\text{sample}}(t_m) = \frac{1}{V_{\text{vox}}}\sum_{m=0}^{K_{\text{st}}-1} w_{p,m}\, N_{s,\mathbf{v}_{p,m}}(t_m), \qquad n_{s,o_p}^{\text{in}} = V_{\text{vox}}\, C_{s,p}^{\text{sample}}(t_m).$$
     Shift `@3`'s finite node $o_p$ from its previous inventory $n_{s,o_p}^{\text{prev}}$ to $n_{s,o_p}^{\text{in}}$ via `ENTITY_WRITES` (`extracellular_amount_increment[s, o_p] += delta_n_restage`), recording $\delta n_{s,p}^{\text{restage}} = n_{s,o_p}^{\text{in}} - n_{s,o_p}^{\text{prev}}$ in `field_restage_delta_fmol` and its exact free-energy shift $F_o(n^{\text{in}}) - F_o(n^{\text{prev}})$ in `field_restage_free_energy_pJ`.
  2. **Coupled inner `@3` evolution over $K_{\text{exch}}$ steps:** Inside `@3`, $o_p$ is an ordinary finite compartment (`reservoir = False`, volume $V_{\text{vox}}$). Every membrane route (passive permeation, transporters, saturable pumps, etc.) depletes or loads $o_p$ self-consistently inside every IMEX stage, preventing negative concentration overshoots and closing `@3`'s inner energy ledger with **$\delta E_{\text{hold}} \equiv 0$**.
  3. **Unstage at $t_{m+1}$ (end of $K_{\text{exch}}$-th step):** Read final staged amount $n_{s,o_p}^{\text{out}} > 0$ from `@3`, compute signed net transfer $\Delta S_{s,p} = n_{s,o_p}^{\text{in}} - n_{s,o_p}^{\text{out}}$ (positive = uptake from field into cell; negative = secretion into field) and inner staging free-energy change $\Delta F_{\text{stage},s,p} = F_o(n_{s,o_p}^{\text{out}}) - F_o(n_{s,o_p}^{\text{in}})$, commit $\Delta S_{s,p}$ onto the anchored stencil voxels of $N(t_m)$ using Theorem 3 below (booking exact $Q_{\text{stencil}} \ge 0$), and then advance 3D ADI-CN diffusion over $\Delta t_{\text{exch}}$ to produce $N(t_{m+1})$.

#### Compact Normalized Physical Overlap Footprints (Static Shape $K_{\text{st}}$)

Every footprint maps $\mathbf{x}_p \in \Omega$ to a fixed-size tuple of $K_{\text{st}}$ valid voxel indices $\{\mathbf{v}_{p,m}\}_{m=0}^{K_{\text{st}}-1}$ and non-negative normalized weights $\{w_{p,m}\}_{m=0}^{K_{\text{st}}-1}$ with exact pivot-remainder partition of unity $\sum_{m=0}^{K_{\text{st}}-1} w_{p,m} = 1$:

| Footprint law | Static $K_{\text{st}}$ (3D) | Definition | Boundary policy |
| --- | --- | --- | --- |
| `nearest` | $1$ | $\mathbf{v}^* = \lfloor (\mathbf{x}_p - \mathbf{x}_{\text{low}}) / \Delta\mathbf{x} \rfloor$, $w_0 = 1$ | Admitted on $[\mathbf{x}_{\text{low}}, \mathbf{x}_{\text{high}}]$ (right boundary clamped to $N_d - 1$; strict out-of-box refused). |
| `trilinear` **(Phase 1 default)** | $2^3 = 8$ ($2^d$ in $d$D) | $\boldsymbol{\xi} = (\mathbf{x}_p - \mathbf{x}_{\text{low}})/\Delta\mathbf{x} - \tfrac{1}{2}$, $\mathbf{v}_0 = \lfloor\boldsymbol{\xi}\rfloor$, $\boldsymbol{\theta} = \boldsymbol{\xi} - \mathbf{v}_0 \in [0,1)^3$, $w_{\boldsymbol{\delta}} = \prod_d (1-\theta_d)^{1-\delta_d}\theta_d^{\delta_d}$ | Interior uses exact 8-voxel physical overlap / trilinear weights; on `periodic` axes indices wrap modulo $N_d$; on non-periodic border strips out-of-box offsets clamp onto valid boundary voxels and duplicate indices merge before renormalization. Strict out-of-box refused. |
| `gaussian_3x3x3` | $3^3 = 27$ ($3^d$ in $d$D) | Centered on nearest voxel $\mathbf{v}^*$ with bandwidth $\sigma \in [0.25\Delta x_{\min}, 2\Delta x_{\max}]$; $\tilde w_{\boldsymbol{\delta}} = \mathbb{1}_{\text{in}}(\mathbf{v}^*+\boldsymbol{\delta})\exp(-\|\mathbf{x}_p - \mathbf{x}_{\mathbf{v}^*+\boldsymbol{\delta}}\|^2/(2\sigma^2))$, $w = \tilde w / \sum \tilde w$ | Periodic axes wrap; out-of-domain neighbors carry weight `0.0` and in-domain weights renormalize to `1.0`. |

When duplicate voxel indices occur (e.g., clamped non-periodic border voxels or thin $N_d = 1$ slabs), weights on identical indices are merged prior to applying Theorem 3, and the largest weight $m^* = \arg\max_m w_m$ absorbs `1.0 - sum(other weights)` to guarantee exact partition of unity.

#### Theorem 1 — Exact Zero-Uptake Translation Invariance

> **Claim:** If cell(s) translate along any admissible trajectory $\mathbf{x}_p(t) \in \Omega$ with zero net cellular exchange across port $o_p$ ($\Delta S_{s,p} = n_{s,o_p}^{\text{in}} - n_{s,o_p}^{\text{out}} = 0$ for all $s \in \mathcal{S}_{\text{grid}}$), then cell motion creates or destroys **exact IEEE-754 `0.0`** solute on every grid voxel and cell, and introduces **exact `0.0`** artificial fluid mixing across voxels.

*Proof:*
1. At interval start $t_m$, staging updates only the finite staging slot $o_p$ (booked into `field_restage_delta_fmol` and `field_restage_free_energy_pJ`); the continuum grid `field_amount_fmol` is strictly read-only during staging.
2. With zero transmembrane flux on port $o_p$, `@3` preserves $n_{s,o_p}^{\text{out}} \equiv n_{s,o_p}^{\text{in}}$ bit-for-bit, so $\Delta S_{s,p} \equiv 0.0$ and $\Delta F_{\text{stage},s,p} \equiv 0.0$.
3. At unstaging, the gated debit kernel explicitly checks `delta_S == 0.0`, producing $\Delta N_{s,p,m} \equiv 0.0$ and $Q_{\text{stencil}} \equiv 0.0$ identically. Every voxel $N_{s,\mathbf{v}}$ remains bit-for-bit identical to a cell-free continuum run, and every cell amount $n_{s,c}$ is bit-for-bit unchanged. *(Verified in `verify_depletion_pricing.py` Benchmark 2A: `zero_uptake_max_voxel_diff_fmol = 0.0` across 40 diagonal multi-voxel trilinear steps.)* $\blacksquare$

#### Theorem 2 — Exact Single-Debit Global Mass Conservation (Mid-Interval & Boundary)

> **Claim:** For every grid-carried species $s \in \mathcal{S}_{\text{grid}}$, every mole debited from the moving footprint enters cellular inventory **once**, satisfying both:
> - **At every exchange-interval boundary $t_m$:**
>   $$\sum_{c \in \text{cells}} \Delta n_{s,c} + \sum_{o \notin \mathcal{P},\,\text{finite}} \Delta n_{s,o} + \sum_{\mathbf{v}} \Delta N_{s,\mathbf{v}} + N_{s,\text{bc\_sink}} - N_{s,\text{bc\_source}} - \sum_{b\,\text{reservoir}} S_{s,b} = 0,$$
> - **At every mid-interval inner step $r \in \{0, \dots, K_{\text{exch}}-2\}$:** the same identity holds with $+\sum_{p \in \mathcal{P}} (n_{s,o_p}(t) - n_{s,o_p}^{\text{in}})$ (the live staging inventory change $-\sum_p S_{s,p}^{\text{pending}}$) included automatically by `@3`'s `total` ledger minus `field_restage_delta_fmol`, closing to machine precision at **every** inner step.

*Proof:*
1. Inside `@3`, `outside` and `total` track $(n_{s,o_p} - n_{s,o_p}^{(0)})$. Subtracting `field_restage_delta_fmol` ($\sum \delta n_{s,o_p}^{\text{restage}}$) from `result["outside"]` and `result["total"]` leaves exact cumulative membrane turnover $-S_{s,p}^{\text{mem}} \equiv (n_{s,o_p} - n_{s,o_p}^{(0)}) - \text{field\_restage\_delta\_fmol}[s, p]$.
2. At unstaging, $\Delta S_{s,p} = n_{s,o_p}^{\text{in}} - n_{s,o_p}^{\text{out}}$ is transferred verbatim into `field_debited_fmol` ($S_{s,p}^{\text{debited}}$) and distributed across the unique stencil voxels by the exact pivot-remainder rule ($\Delta N_{s,p,m^*} = -\Delta S_{s,p} - \sum_{m \neq m^*}\Delta N_{s,p,m}$), guaranteeing $\sum_m \Delta N_{s,p,m} = -\Delta S_{s,p}$ to $\le 1\text{ ULP}$.
3. `field_debit_sync` enforces $S_{s,p}^{\text{debited}} + S_{s,p}^{\text{pending}} - S_{s,p}^{\text{mem}} = 0$ identically (with $S_{s,p}^{\text{pending}} = n_{s,o_p}^{\text{in}} - n_{s,o_p}$ mid-interval and `0.0` at every interval boundary).
4. In every ADI-CN diffusion step, interior face transfers cancel identically so $\sum_{\mathbf{v}} \Delta N_{s,\mathbf{v}}^{\text{diff}} = N_{s,\text{bc\_source}} - N_{s,\text{bc\_sink}}$.
5. Summing `@3.total`, `field_material`, and `field_debit_sync` eliminates $S_{s,p}^{\text{mem}}$ and $S_{s,p}^{\text{debited}}$ identically. *(Verified in Benchmark 2B: `max_mid_interval_mass_err_fmol = 3.55e-15`, end-of-run `uptake_mass_err_fmol = 1.14e-13` = 1 ULP of `563.2 fmol`, `secretion_mass_err_fmol = 0.0`.)* $\blacksquare$

#### Theorem 3 — Exact Finite-Amplitude Multi-Voxel Stencil Thermodynamics (Uptake & Secretion)

Let the unique merged stencil voxels of port $p$ have normalized positive weights $\{w_m\}$ ($\sum_m w_m = 1$) and pre-exchange amounts $N_m > 0$ (concentrations $C_m = N_m / V_{\text{vox}}$), so the staged node began at $n_{\text{in}} = \sum_m w_m N_m = V_{\text{vox}} C^{\text{in}}$ and ended after coupled `@3` exchange at $n_{\text{out}} = n_{\text{in}} - \Delta S > 0$.

Physical interpretation of the exact coupled finite-node staging split:
1. **Pre-mixing:** A fractional volume $w_m V_{\text{vox}}$ is drawn from each stencil voxel $m$ at its own concentration $C_m$ and well-mixed into the single live staging volume $V_{\text{vox}}$ at concentration $C^{\text{in}} = \sum_m w_m C_m$.
2. **Coupled exchange:** `@3` runs exact coupled cell $\leftrightarrow$ staging-node thermodynamics from $n_{\text{in}}$ to $n_{\text{out}}$ ($\Delta F_{\text{stage}} = F_o(n_{\text{out}}) - F_o(n_{\text{in}})$).
3. **Return homogenization:** The exchanged fraction returns to each stencil voxel $m$ and homogenizes with the untouched $(1 - w_m) V_{\text{vox}}$ remainder of voxel $m$.

This yields **exact, closed-form, manifestly non-negative** finite-amplitude stencil dissipation identities for **both** uptake ($\Delta S > 0$) and secretion ($\Delta S < 0$):

1. **Uptake ($\Delta S > 0$, $\gamma \equiv n_{\text{out}} / n_{\text{in}} \in (0, 1)$):**
   - **Concentration-weighted debit:** $\alpha_m \equiv w_m N_m / n_{\text{in}}$ ($\sum_m \alpha_m = 1$), $\Delta N_m = -\alpha_m \Delta S$ (with pivot remainder on $\arg\max_m \alpha_m$), giving post-uptake voxel inventory:
     $$N_m' = N_m - \alpha_m \Delta S = N_m\bigl(1 - w_m(1 - \gamma)\bigr) > 0.$$
     **Unconditional positivity (exact arithmetic):** Because $w_m \in [0, 1]$ and $\gamma \in (0, 1)$, $1 - w_m(1 - \gamma) \ge \gamma > 0$ holds **unconditionally for every voxel** regardless of gradient steepness or how deeply the staged node depleted (even at $99.99\%$ single-interval depletion across a $100\times$ jump; see item 3 below for the IEEE-754 float64 single-voxel debit refusal boundary below $\tfrac{1}{2}\operatorname{ulp}_-(n_{\text{in}})$, and ties-to-even at exact equality)!
   - **Exact finite-amplitude stencil heat ($Q_{\text{stencil}}^{\text{up}} \ge 0$):**
     $$Q_{\text{stencil}}^{\text{up}} = \underbrace{10^{-3} RT\,\Delta S \sum_m w_m\,\phi\!\left(\frac{C_m}{C^{\text{in}}}\right)}_{\ge 0 \text{ (pre-mixing heat } Q_{\text{pre}} \text{)}} + \underbrace{10^{-3} RT\, V_{\text{vox}} \sum_m C_m'\left[(1 - w_m)\,\phi\!\left(\frac{C_m}{C_m'}\right) + w_m\,\phi\!\left(\frac{\gamma C_m}{C_m'}\right)\right]}_{\ge 0 \text{ (voxel return homogenization heat } Q_{\text{ret}} \text{)}} \ge 0.$$
   - **Exact algebraic identity:**
     $$\Delta F_{\text{stage}} - \Delta F_{\text{grid,exch}} = \Bigl(F_o(n_{\text{out}}) - F_o(n_{\text{in}})\Bigr) - \sum_m \Bigl(F_{\text{vox}}(N_m') - F_{\text{vox}}(N_m)\Bigr) \equiv Q_{\text{stencil}}^{\text{up}} \ge 0.$$
     *Proof:* Expand $Q_{\text{pre}} + Q_{\text{ret}}$ using $\phi(r) = r\ln r - r + 1$ and $N_m' = (1 - w_m)N_m + w_m \gamma N_m$: every linear term cancels identically ($\sum_m w_m C_m = C^{\text{in}}$), the $N_m \ln N_m$ terms gather to $(1 - w_m + w_m \gamma + w_m(1-\gamma))N_m \ln N_m = N_m \ln N_m$, the $\gamma N_m \ln \gamma$ terms gather to $\gamma n_{\text{in}}\ln\gamma = n_{\text{out}}\ln(n_{\text{out}}/n_{\text{in}})$, and the remaining terms equal $F_o(n_{\text{out}}) - F_o(n_{\text{in}}) - \sum_m (F_{\text{vox}}(N_m') - F_{\text{vox}}(N_m))$ identically!

2. **Secretion ($\Delta S = -M < 0$, $M > 0$, $\eta \equiv M / n_{\text{in}} > 0$):**
   - **Volume-weighted credit:** $\Delta N_m = +w_m M$ (with pivot remainder on $\arg\max_m w_m$), giving post-secretion voxel inventory $N_m' = N_m + w_m M > N_m > 0$.
   - **Exact finite-amplitude stencil heat ($Q_{\text{stencil}}^{\text{sec}} \ge 0$):**
     $$Q_{\text{stencil}}^{\text{sec}} = \underbrace{10^{-3} RT\, n_{\text{in}} \sum_m w_m\, f_{\text{sec}}\!\left(\frac{N_m}{n_{\text{in}}},\, \eta\right)}_{\ge 0 \text{ (finite-amplitude Jensen dilution heat } Q_{\text{pre}} \text{)}} + \underbrace{10^{-3} RT\, V_{\text{vox}} \sum_m C_m'\left[(1 - w_m)\,\phi\!\left(\frac{C_m}{C_m'}\right) + w_m\,\phi\!\left(\frac{N_m + M}{N_m'}\right)\right]}_{\ge 0 \text{ (voxel return homogenization heat } Q_{\text{ret}} \text{)}} \ge 0,$$
     where $f_{\text{sec}}(u, \eta)$ is the exact non-negative finite-amplitude Jensen function:
     $$f_{\text{sec}}(u, \eta) \equiv \phi(u) - (1 + \eta)\,\phi\!\left(\frac{u + \eta}{1 + \eta}\right) = \int_0^{\eta} \psi\!\left(\frac{u + t}{1 + t}\right) dt \ge 0, \qquad \psi(r) = r - 1 - \ln r \ge 0.$$
     **Cancellation-free evaluation:**
     - For $|u - 1| < 10^{-4}$ (near-uniform field, $e = u - 1$): exact analytical integral series
       $$f_{\text{sec}}(1 + e, \eta) = e^2\left(\frac{1}{2} I_2(\eta) - \frac{e}{3} I_3(\eta) + \frac{e^2}{4} I_4(\eta) - \frac{e^3}{5} I_5(\eta)\right), \qquad I_k(\eta) = \int_0^\eta \frac{dt}{(1+t)^k} = \frac{1 - (1+\eta)^{-(k-1)}}{k - 1};$$
     - For $\eta < 10^{-3}\min(1, u)$ (small secretion step): 3-point Gauss-Legendre quadrature of $\int_0^\eta \psi((u+t)/(1+t))\,dt$ (exact to $O(\eta^7) < 10^{-21}$);
     - Otherwise: direct $\phi(u) - (1+\eta)\phi((u+\eta)/(1+\eta))$.
   - **Exact algebraic identity:** $\Delta F_{\text{stage}} - \Delta F_{\text{grid,exch}} \equiv Q_{\text{stencil}}^{\text{sec}} \ge 0$.

3. **Exact degenerate limits (both signs):**
   - **(i) Single-voxel stencil** ($w_{m^*} = 1$, all other $w_m = 0$, e.g., `nearest` $K_{\text{st}} = 1$, so $N_{m^*} = n_{\text{in}}$ and $N_{m^*}' = n_{\text{out}}$) or **(iii) zero net transfer** ($\Delta S = 0$): **both** $Q_{\text{pre}} \equiv 0$ and $Q_{\text{ret}} \equiv 0$ identically.
   - **(ii) Uniform local stencil** ($C_m \equiv C^{\text{in}}$): eliminates **pre-mixing heat** ($Q_{\text{pre}} \equiv 0$ identically for both uptake and secretion), **not** return homogenization heat $Q_{\text{ret}}$. Whenever $\Delta S \neq 0$ and any voxel has fractional weight $0 < w_m < 1$, returning the exchanged fractional volume $w_m V_{\text{vox}}$ to homogenize with the untouched $(1 - w_m) V_{\text{vox}}$ remainder releases strictly positive $Q_{\text{ret}} > 0$ (equal identically to the Jensen convexity gap $\Delta F_{\text{stage}} - \Delta F_{\text{grid,exch}}$). For example, with two equal voxels ($w = [0.5, 0.5]$, $N_0 = 1\text{ fmol}$, $V_{\text{vox}} = 1\text{ pL}$, $T = 310\text{ K}$) and $\Delta S = \pm 0.5\text{ fmol}$, $Q_{\text{pre}} = 0$ and $Q_{\text{ret}} = 0.218956\text{ pJ}$ (uptake) / $0.129747\text{ pJ}$ (secretion).
   - **FP64 single-voxel debit refusal boundary:** In IEEE-754 float64 additive unstaging ($N_m' = N_m - \text{debit}_m$), when a single-voxel stencil ($w_{m^*} = 1$) depletes strictly below half the spacing to the preceding float ($n_{\text{out}} < \tfrac{1}{2}\operatorname{ulp}_-(n_{\text{in}})$), $\Delta S = n_{\text{in}} - n_{\text{out}}$ unconditionally rounds to $n_{\text{in}}$ so $N_{m^*} - \text{debit}_{m^*}$ rounds to $0.0$ and the operator refuses fail-closed (`non_positive_inventory`, §4.2), preserving the original voxel unchanged. At exact equality $n_{\text{out}} = \tfrac{1}{2}\operatorname{ulp}_-(n_{\text{in}})$, IEEE-754 round-to-nearest-even decides the outcome: if $n_{\text{in}}$ has an even least-significant bit (e.g., $n_{\text{in}} = 1\text{ fmol}$, $n_{\text{out}} = 2^{-54}\text{ fmol}$), $\Delta S$ rounds up to $n_{\text{in}}$ and the step refuses; if $n_{\text{in}}$ has an odd least-significant bit (e.g., $n_{\text{in}} = 1 + 2^{-52}\text{ fmol}$, $n_{\text{out}} = 2^{-53}\text{ fmol}$), $\Delta S$ rounds down to $n_{\text{in}} - \operatorname{ulp}_-(n_{\text{in}})$ and the step accepts with post-uptake voxel $N_{m^*}' = \operatorname{ulp}_-(n_{\text{in}})$ (e.g., $2^{-52}\text{ fmol}$). Meanwhile endpoint free-energy changes $\Delta F(n_{\text{start}}, n_{\text{end}})$ remain finite via the cancellation-free both-tail branch outside $[2^{-40}, 2^{40}]$ (and multi-voxel stencils with fractional weights $0 < w_m < 1$ remain strictly positive and exact down to $n_{\text{out}} = 2^{-54} n_{\text{in}}$ and beyond).

   *(Verified in Benchmark 2D: even at $99.99\%$ single-interval uptake across a $100\times$ discontinuous jump on 8 trilinear voxels, $|\Delta F_{\text{grid,exch}} - \Delta F_{\text{stage}} + Q_{\text{stencil}}| = 8.88 \times 10^{-16}\text{ pJ}$, $Q_{\text{stencil}} = 3.869\text{ pJ} > 0$, $\min N' = 0.0146\text{ fmol} > 0$.)* $\blacksquare$

#### Theorem 4 — Exact Mid-Interval and Boundary Energy Telescoping (Zero Double-Counting)

Let `ledger_terms` add to `@3`'s combined `result["energy"]` ledger:
$$\Delta E_{\text{op}} = -\sum_{p \in \mathcal{P}} F_{\text{restage},p} + \left(\Delta F_{\text{grid}} - \sum_{p \in \mathcal{P}} F_{\text{stage\_inner},p}\right) + \sum_{s \in \mathcal{S}_{\text{grid}}} Q_{\text{grid,diff},s} + \sum_{p \in \mathcal{P}} Q_{\text{stencil},p} - \sum_{s \in \mathcal{S}_{\text{grid}}} W_{\text{grid,bc},s}.$$

- **Exact cancellation of restage jumps:** Every staging jump $n_{o_p}^{\text{prev}} \to n_{o_p}^{\text{in}}$ changes `@3`'s $\Delta F_{\text{outside}}$ by $+(F_o(n^{\text{in}}) - F_o(n^{\text{prev}}))$ and increments $F_{\text{restage},p}$ by the identical amount; $-\sum F_{\text{restage},p}$ cancels it bit-for-bit.
- **Exact mid-interval closure ($r < K_{\text{exch}} - 1$):** Before unstaging, `@3`'s $\Delta F_{\text{outside}} - F_{\text{restage},p}$ equals $F_{\text{stage\_inner},p}^{\text{prev}} + \bigl(F_o(n_{o_p}(t)) - F_o(n_{o_p}^{\text{in}})\bigr)$. The $-F_{\text{stage\_inner},p}^{\text{prev}}$ cancels committed intervals, leaving the **live** staging-node free-energy change $F_o(n_{o_p}(t)) - F_o(n_{o_p}^{\text{in}})$ balancing the cell's inner dissipation at **every intermediate inner step**! *(Verified in Benchmark 2B with $K_{\text{exch}} = 5$: `max_mid_interval_energy_err_pJ = 9.15e-14 pJ`.)*
- **Exact interval-boundary closure ($r = K_{\text{exch}} - 1$):** At unstaging, $F_{\text{stage\_inner},p}$ absorbs $\Delta F_{\text{stage},p}$, $\Delta F_{\text{grid}}$ absorbs $\Delta F_{\text{grid,exch}}$, and $Q_{\text{stencil},p}$ absorbs $\Delta F_{\text{stage},p} - \Delta F_{\text{grid,exch}} \ge 0$, so their sum changes by exact `0.0`. Immediately afterward, ADI-CN diffusion changes $\Delta F_{\text{grid}} + Q_{\text{grid,diff}} - W_{\text{grid,bc}}$ by exact `0.0`. *(Verified in Benchmark 2B/2C: `uptake_energy_err_pJ = 4.62e-14 pJ`, `secretion_energy_err_pJ = 2.13e-13 pJ`.)*
- **Grid-isolated ledger (`field_grid_energy`):** Independently checks
  $$\Delta F_{\text{grid}} - \sum_{p} F_{\text{stage\_inner},p} + \sum_{s} Q_{\text{grid,diff},s} + \sum_{p} Q_{\text{stencil},p} - \sum_{s} W_{\text{grid,bc},s} = 0$$
  to machine rounding (`3e-12 + 2.5 * eps * steps * mag_grid_energy`), catching any continuum-side bug even in mixed ionic worlds where `@3`'s `ENERGY_RTOL * flows` is dominated by ionic currents.

---

### 2.3 Shared-Stock vs. Distinct Multi-Port Heat and Work Accounting (Invariant 2)

A central thermodynamic invariant of spatially coupled cell models is distinguishing **multiple routes sharing one exterior pool** from **distinct physical ports contacting different concentrations**.

#### Case A — Shared Field Port (One Exterior Staging Slot $o_p$)

When multiple cellular membrane routes $r = 1, \dots, R$ (e.g., passive neutral permeation + active symporter + saturable uptake) act at the **same** physical location $\mathbf{x}_p$, they bind to **one** shared `@3` finite staging node $o_p$ with one live concentration $c_{s,o_p}(t)$ and one common potential $\mu_{s,o_p}(t) = RT\ln c_{s,o_p}(t)$:

- `@3` sums all routes' inward/outward fluxes into $o_p$'s single inventory: $dn_{s,o_p}/dt = -\sum_{r=1}^R J_{s,r}^{\text{in}}$.
- Both routes price their transfers at the single shared field potential $\mu_{s,o_p}(t)$, and their signed sum $\Delta S_{s,p} = n_{s,o_p}^{\text{in}} - n_{s,o_p}^{\text{out}}$ debits the shared continuum footprint **once**.
- If route 1 is an uphill active transporter ($J_1 > 0$) and route 2 is a downhill passive leak ($J_2 = -J_1$) at steady state, net footprint debit is $\Delta S_{s,p} = 0$ ($\Delta N_{\mathbf{v}} = 0$, $Q_{\text{stencil}} = 0$), while internal metabolic work balances the summed route dissipations $\dot Q_1 + \dot Q_2 > 0$.

#### Case B — Distinct Physical Ports (Separate Exterior Slots $o_1 \neq o_2$ at $\mathbf{x}_1 \neq \mathbf{x}_2$)

Consider a spatially extended or polarized cell with two physically distinct exterior ports $o_1, o_2$ at $\mathbf{x}_1 \neq \mathbf{x}_2$ sampling distinct concentrations $c_1 = c_{\text{high}} > c_2 = c_{\text{low}}$ ($\mu_1 = RT\ln c_{\text{high}} > \mu_2 = RT\ln c_{\text{low}}$), each with passive neutral conductance $\kappa = 10^{15} P A$ (pL/s):

- Inward fluxes into the cell (concentration $c_c$) are $J_1 = \kappa(c_{\text{high}} - c_c)$ and $J_2 = \kappa(c_{\text{low}} - c_c)$.
- At steady cellular inventory ($dn_c/dt = J_1 + J_2 = 0$), the cell equilibrates at $c_c^* = \frac{1}{2}(c_{\text{high}} + c_{\text{low}})$ with **equal-and-opposite fluxes**:
  $$J_1 = -J_2 = J \equiv \frac{\kappa}{2}(c_{\text{high}} - c_{\text{low}}) > 0, \qquad J_{\text{net}} = J_1 + J_2 = 0.$$
- **True summed membrane dissipation:**
  $$\dot Q_{\text{true}} = 10^{-3}\Bigl[J_1(\mu_1 - \mu_c^*) + J_2(\mu_2 - \mu_c^*)\Bigr] = 10^{-3} J(\mu_1 - \mu_2) = 10^{-3}\frac{\kappa RT}{2}(c_{\text{high}} - c_{\text{low}})\ln\frac{c_{\text{high}}}{c_{\text{low}}} > 0.$$
- **True continuum free-energy release across the two distinct ports:**
  $$-\dot F_{\text{grid}} = 10^{-3}\bigl(J_1 \mu_1 + J_2 \mu_2\bigr) = 10^{-3} J(\mu_1 - \mu_2) = \dot Q_{\text{true}} > 0.$$

#### Proof: Why Collapsing Distinct Ports to Their Mean Destroys Dissipation and Work Closure

1. **Full collapse to $\bar c = \frac{1}{2}(c_{\text{high}} + c_{\text{low}})$:** Both ports see $\bar c = c_c^*$, giving $J_1^{\text{coll}} = J_2^{\text{coll}} = 0$, $\dot Q^{\text{coll}} = 0$, and $-\dot F_{\text{grid}}^{\text{coll}} = 0$ — destroying both the transcellular solute shunt $J > 0$ and 100% of the entropy production.
2. **Pricing-only collapse (retaining $J_1 = -J_2 = J$ but pricing net exchange at $\bar\mu = RT\ln\bar c$):** Net exterior work becomes $10^{-3}(J_1 + J_2)\bar\mu = 0$, while true membrane dissipation remains $\dot Q_{\text{true}} > 0$, injecting a permanent First-Law violation $R_{\text{energy}} = +\dot Q_{\text{true}} > 0$.

*Verified numerical benchmark (`verify_depletion_pricing.py` Benchmark 3, $T = 310\text{ K}$, $c_{\text{high}} = 10\text{ mM}$, $c_{\text{low}} = 1\text{ mM}$, $\kappa = 10^{-3}\text{ pL/s}$):* $c_c^* = 5.5\text{ mM}$, $J_{\text{net}} = 0.0\text{ fmol/s}$, $\dot Q_{\text{true}} = \dot W_{\text{ext,true}} = 2.67069 \times 10^{-2}\text{ pJ/s}$ (closure error **`3.47e-18 pJ/s`**), whereas collapsing to the mean yields **`0.0 pJ/s`** dissipation and a **`2.671e-2 pJ/s`** energy violation.

---

### 2.4 Buffered Finite Continuum Exterior & Two-Plate Capacitance (Invariant 3, Phase 2)

When the exterior continuum carries a rapid chemical buffer (`rapid_proton_buffer@1` / `rapid_binding@1`, with dissociation constants $K_k$ / $\ln\beta'_{k,f}$ sourced exclusively from `species_registry`), the grid stores conserved **total** ligand equivalents $N_{L_i,\text{tot},\mathbf{v}}$ and conserved **total** binder stocks $N_{B_k,\text{tot},\mathbf{v}}$ per voxel, re-equilibrates after every mixing/exchange operation, and exposes equilibrium **free** ligand activity at the footprint.

#### Envelope-Theorem Free-Ligand Pricing (FR-80 Reuse) & Live Buffered Staging Node

By the envelope theorem of chemical equilibrium proved in `docs/BUFFERED_HELD_BATH_DESIGN.md` §2:
$$dG^*_{\text{vox}}(\mathbf{N}_{\mathbf{v}}, V_{\text{vox}}, T) = \sum_u \mu_u\, dN_{u,\mathbf{v}} + \sum_i \mu_{L_i,\text{free},\mathbf{v}}\, dN_{L_i,\text{tot},\mathbf{v}} + \sum_k \mu_{B_k,\text{base},\mathbf{v}}\, dN_{B_k,\text{tot},\mathbf{v}},$$
where $G^*_{\text{vox}} = G_{\text{ideal}}(\mathbf{N}_{\mathbf{v}}) + S_{c,\text{vox}}(\mathbf{N}_{\mathbf{v}})$ removes the matching linear standard-potential baseline $\sum_r \mu_r^{\circ\prime} N_r$ in `@3`'s $1\text{ mM}$ frame (`rapid_binding.booked_change_pJ`).

Because Coupled Finite-Extracellular-Node Staging uses a **live finite `@3` node** $o_p$ (`reservoir = False`, $V_{o_p} = V_{\text{vox}}$), Phase 2 achieves buffered exterior coupling with **zero duplicated inner-step solver code**:

1. The finite staging node $o_p$ itself carries `@3`'s declared `rapid_proton_buffer@1` / `rapid_binding@1` `stage_read`.
2. At interval start $t_m$, the operator stages $o_p$'s conserved totals $(n_{H,\text{tot},o_p}^{\text{in}}, n_{B_k,\text{tot},o_p}^{\text{in}})$ from the footprint voxels (and records the equilibrium **free** concentration $c_{L_i,\text{free},p}(t_m)$ in `field_sampled_concentration_mM` for R3 observers and audit logs), booking `field_restage_free_energy_pJ` via `rapid_binding.booked_change_pJ`.
3. During the $K_{\text{exch}}$ inner `@3` steps, `@3`'s own `stage_read` solves rapid-binding equilibrium on $o_p$ at every IMEX stage, pricing every transmembrane proton route (`proton_constant_field_leak@1`, `ion_rotary_step@1`, `ion_rotary_serial@1`, `transporter@1`) at the live depleting free potential $\mu_{L_i,\text{free},o_p}(t)$ while debiting conserved totals $n_{L_i,\text{tot},o_p}$ automatically (and keeping inert buffer totals $n_{B_k,\text{tot},o_p}$ conserved across membranes).
4. At unstaging, $\Delta S_{L_i,p} = n_{L_i,\text{tot},o_p}^{\text{in}} - n_{L_i,\text{tot},o_p}^{\text{out}}$ is committed onto the conserved voxel totals $N_{L_i,\text{tot},\mathbf{v}}$, voxels re-equilibrate via `rapid_proton_buffer` / `rapid_binding`, and stencil mixing heat is evaluated in the equilibrium free-energy frame $G^*_{\text{vox}}$ (non-negative by convexity of $G^*(\mathbf{N})$).

#### Two-Plate Capacitor Charge Consistency, Zero Gauge ($\phi_o = 0$) & Electroneutral Bulk Re-Staging

With `gauge_reference = o_0` (`reservoir = False`), `surface_field.bind` (`surface_field.py:240–336`) fixes $\phi_{o_0} \equiv 0$ without any virtual electrode:

- **Exact two-plate capacitor:** For cell $c$ with interior net charge $Q_c = Q_{c,0} + F\sum_s z_s \Delta n_{s,c}$, `surface_field.solve` enforces $Q_c = +C_m(V_i - V_o)$ and **literally stores the opposite plate charge on the exterior node**:
  $$Q_{o_0} = -C_m(V_i - V_o), \qquad Q_c + Q_{o_0} \equiv 0, \qquad \phi_{o_0} \equiv 0,$$
  with exact capacitor energy $G_{\text{elec}} = \frac{1}{2} C_m (V_i - V_o)^2$.
- **Electroneutral bulk re-staging:** When a moving cell re-stages `o_0` to a new voxel's bulk ionic composition at interval start $t_m$, the restage shift changes **only electroneutral formula units** ($\sum_s z_s \delta n_{s,o_0}^{\text{restage}} \equiv 0$, pairing any bulk $\delta n_{H,\text{tot}}$ or buffer shift with a declared background `counter_ion` species). Consequently, re-staging shifts **exact `0.0 C`** of net charge on $o_0$, preserving $Q_{o_0} = -C_m(V_i - V_o)$ and $Q_c + Q_{o_0} = 0$ identically across cell motion!
- **Facilitated proton diffusion & swamping-salt envelope:** Between adjacent buffered voxels, free ligands and buffer forms diffuse down their own concentration gradients ($J_{H,\text{tot},e} = \kappa_H(h_{\mathbf{u}} - h_{\mathbf{v}}) + \sum_k \kappa_{B_k}(a_{k,\mathbf{u}} - a_{k,\mathbf{v}})$), enforcing rapid-binding convergence ($|g| \le 10^{-13} A$), $t^* > 0$, kinetic lag $\le 10^{-3}\text{ pX}$, and the swamping-salt liquid-junction bound:
  $$|\Delta \phi_{\text{LJ}}| \equiv \frac{RT}{F} \frac{\max_{\mathbf{v}} \bigl|\sum_{s \in \mathcal{S}_{\text{grid}}} z_s (C_{s,\mathbf{v}} - C_{s,\mathbf{v}}^{(0)})\bigr|}{I_{\text{bg}}} \le \Delta\phi_{\max} \quad (\text{default } 10^{-4}\text{ V}).$$

*Verified numerical benchmark (`verify_depletion_pricing.py` Benchmark 4, $V_{\text{vox}} = V_{\text{cell}} = 1.0\text{ pL}$, $B = 1.0\text{ mM}$ at $\text{p}K_a = 7.0$, $C_m = 1.0\text{ pF}$, $\phi_{\text{ext}} = 0.0\text{ V}$):* Envelope-theorem derivative error **`1.15e-11`**, electrogenic charging to **`V_m = -96.485 mV`** followed by deep buffered depletion down to **`h_end / h0 = 9.999e-06`**, total energy closure **`7.11e-15 pJ`**, two-plate charge sum $Q_{\text{cell}} + Q_{\text{ext}} =$ **`0.0 C`**, exterior plate match $|Q_{\text{ext}} - (-C_m(V_i - V_o))| =$ **`0.0 C`**.

---

### 2.5 Exchange-Interval Clock, Sensing Separation & Independent Voxel-Level Auditability (Invariants 1 & 4)

#### Single Shared Footprint Sample & Clean Sensing vs. Uptake Separation (Invariant 1)

At the start of every exchange interval $m$ ($t_m = m\Delta t_{\text{exch}}$, $\Delta t_{\text{exch}} = K_{\text{exch}}\,\Delta t$, aligned to `@3`'s integration grid per D283):

1. **One local footprint sample per port:** The operator evaluates the footprint stencil $(\mathbf{v}_p(t_m), w_p(t_m))$ at $\mathbf{x}_p(t_m)$ directly on the raw voxel inventory $N(t_m)$ and computes the single shared sample concentration $C_{s,p}^{\text{sample}}(t_m) = \frac{1}{V_{\text{vox}}}\sum_k w_{p,k}(t_m)\, N_{s,\mathbf{v}_{p,k}}(t_m)$ (free equilibrium concentration $c_{L_i,\text{free},p}(t_m)$ in Phase 2 buffered worlds).
2. **Simultaneous feed to transport and observers:**
   - **Membrane uptake/transport:** Staging node $o_p$ initializes at $n_{s,o_p}^{\text{in}} = V_{\text{vox}} C_{s,p}^{\text{sample}}(t_m)$ and evolves live-coupled to all cellular membrane routes facing $o_p$ over $[t_m, t_{m+1})$, so the footprint is debited **once** at $t_{m+1}$ by the signed net cellular transfer $\Delta S_{s,p} = n_{s,o_p}^{\text{in}} - n_{s,o_p}^{\text{out}}$.
   - **Sensory / regulatory observers:** `field_sampled_concentration_mM[s, p]` holds $C_{s,p}^{\text{sample}}(t_m)$ over $[t_m, t_{m+1})$ and is exposed via contract R3 `QUANTITIES = {"port_concentration_mM": ("field_port_species", "mM")}` so downstream R3 readers (with reader-side `QUANTITY_READS` wiring in `species_regulated_availability@2` landing in Phase 3, §5) can read the exact interval footprint sample without conflating it with uptake turnover (`field_last_interval_uptake_fmol`, `field_debited_fmol`).

#### Exact Step-Loop Ordering (`exchange_then_diffuse`, Phase 1 Default)

Inside `pump_composite.split_step` (`E` $\to$ `P_1(dt/2)` $\to$ `view()` $\to$ `I_dt` $\to$ `P_2(dt/2)`), two `int64` clock fields (`field_step_count` and `field_half_phase`, with `field_half_phase == 0` at every accepted step boundary) coordinate the exact exchange-interval lifecycle:

1. **Initialization (`initial_values` at $t_0 = 0$):** Computes stencil at $\mathbf{x}_p(0)$ directly on initial raw voxels $N(0)$, verifies $n_{s,o_p}^{(0)} = V_{\text{vox}} C_{s,p}^{\text{sample}}(0)$ (fail-closed `initial_stage_mismatch` if declared $o_p$ differs from the grid sample at $t_0$, ensuring zero phantom initial jump), and sets `field_interval_sample_time_s = 0.0`, `field_sampled_concentration_mM = C_sample(0)`, `field_post_exchange_concentration_mM = C_sample(0)`, `field_last_interval_uptake_fmol = 0.0`, `field_anchored_voxels`, `field_anchored_weights`.
2. **`event(state, control, p)` (start of step $k$ at time $t_k$):**
   - Validates `field_half_phase == 0` and port coordinates $\mathbf{x}_p(t_k) \in \Omega$.
   - When `field_step_count % K_exch == 0` (start of interval $m$ at $t_m = t_k$):
     - Computes stencil $(\mathbf{v}_p(t_m), w_p(t_m))$ directly from saved raw voxels `field_amount_fmol` $= N(t_m)$ (enforcing disjoint stencils when $P > 1$ in Phase 1).
     - Samples $C_{s,p}^{\text{sample}}(t_m)$ and sets `n_stage_in = V_vox * C_sample(t_m)`.
     - Computes $\delta n = n_{s,o_p}^{\text{in}} - n_{s,o_p}^{\text{prev}}$, writes `extracellular_amount_increment[s, o_p] += delta_n`, increments `field_restage_delta_fmol` and `field_restage_free_energy_pJ`, and latches `field_interval_sample_time_s = t_m`, `field_anchored_voxels`, `field_anchored_weights`, `field_stage_in_amount_fmol`, and `field_sampled_concentration_mM`.
3. **First `half_step(state, dt/2, control, p)` (`field_half_phase == 0`):**
   - Sets `field_half_phase = 1`. (In default `exchange_then_diffuse` mode, grid stays anchored at $N(t_m)$ during $[t_m, t_{m+1})$ so Theorem 3's exact finite-amplitude unstaging identity holds against the exact $N(t_m)$ from which $o_p$ was staged, and saved $N(t_m)$ matches the audit sample with zero diffusion solver dependency.)
4. **Inner step `I_dt` (`@3` unmodified):** Advances cells, membranes, channels, pumps, buffers, rotors, and live finite staging node $o_p$ over $[t_k, t_k + \Delta t]$.
5. **Second `half_step(state, dt/2, control, p)` (`field_half_phase == 1`):**
   - Updates live `field_interval_uptake_fmol = field_stage_in_amount_fmol - n_o_p` ($S_{s,p}^{\text{pending}}$).
   - When `(field_step_count + 1) % K_exch == 0` (final step of interval $m$, reaching $t_{m+1}$):
     - Computes signed net transfer $\Delta S_{s,p} = n_{s,o_p}^{\text{in}} - n_{s,o_p}^{\text{out}}$ and post-exchange concentration $C_{s,p}^{\text{post}} = n_{s,o_p}^{\text{out}} / V_{\text{vox}}$.
     - Unstages $\Delta S_{s,p}$ onto anchored stencil $(\mathbf{v}_p(t_m), w_p(t_m))$ of $N(t_m)$ using Theorem 3 (`apply_finite_stencil_exchange`), updating `field_amount_fmol` to $N^{\text{after\_exch}}$ and booking exact `field_stencil_dissipated_energy_pJ` and `field_stage_inner_energy_pJ`.
     - Advances 3D ADI Crank-Nicolson diffusion $\Phi_{\Delta t_{\text{exch}}}^{\text{ADI-CN}}(N^{\text{after\_exch}}) \to N(t_{m+1})$, booking `field_diff_dissipated_energy_pJ`, `field_bc_source_fmol`, `field_bc_sink_fmol`, and `field_bc_work_pJ`.
     - Records `field_post_exchange_concentration_mM = C_post`, `field_last_interval_uptake_fmol = dS`, adds `dS` to `field_debited_fmol`, and resets `field_interval_uptake_fmol = 0.0`.
   - Increments `field_step_count += 1` and resets `field_half_phase = 0`.

*(Note on splitting order: `exchange_then_diffuse` is exact to `< 1e-12 pJ` in energy and `< 1e-13 fmol` in mass for all $\Delta t_{\text{exch}}$, 2nd-order $O(\Delta x^2 + \Delta t^2)$ in pure diffusion and in pure depletion, $O(\Delta t_{\text{exch}})$ in the diffusion-exchange commutator $[\mathcal{D}, \mathcal{E}]$, and uniquely guarantees direct raw-voxel sample auditability from saved $N(t_m)$ without trusting or re-running any diffusion kernel!)*

#### Independent Voxel-Level Sample Reconstruction & Tamper Detection Protocol (Invariant 4)

At every saved interval boundary `rows[0..M]` (times $t_0, t_1, \dots, t_M$), row `m` stores raw voxel inventory $N(t_m)$ and row `m + 1` stores the completed audit record of interval $m$. An independent auditor reading **only** the saved output arrays verifies all five checks without importing any solver code:

1. **Timestamp alignment:** `rows[m+1].field_interval_sample_time_s == t_m`.
2. **Partition of unity & domain bounds:** `rows[m+1].field_anchored_weights >= 0` and `|sum(weights) - 1.0| <= 4 * eps`, with all `field_anchored_voxels` in `[0, Nx*Ny*Nz)`.
3. **Direct raw-voxel sample reconstruction:**
   $$\hat C_{s,p}(t_m) = \frac{1}{V_{\text{vox}}} \sum_{k=0}^{K_{\text{st}}-1} w_{p,k}\, \text{rows}[m].\text{field\_amount\_fmol}[s].\text{ravel}()[\mathbf{v}_{p,k}], \qquad \frac{|\hat C_{s,p}(t_m) - \text{rows}[m+1].\text{field\_sampled\_concentration\_mM}[s,p]|}{\hat C_{s,p}(t_m)} \le 8\,\varepsilon.$$
   *(Verified in Benchmark 2B: `max_audit_reconstruction_rel_err = 3.61e-16 < 2 eps`; a planted maintained-bath substitution triggers a **`64.03%`** relative mismatch and fails immediately!)*
4. **Post-exchange inventory consistency:**
   $$\left|\text{rows}[m+1].\text{field\_post\_exchange\_concentration\_mM}[s,p] - \left(\hat C_{s,p}(t_m) - \frac{\text{rows}[m+1].\text{field\_last\_interval\_uptake\_fmol}[s,p]}{V_{\text{vox}}}\right)\right| \le 8\,\varepsilon\,\max(\hat C, C_{\text{post}}).$$
5. **Cumulative transfer reconciliation:** $\sum_{m=0}^{M-1} \text{rows}[m+1].\text{field\_last\_interval\_uptake\_fmol}[s,p] = \text{rows}[M].\text{field\_debited\_fmol}[s,p]$ to machine rounding.

---

### 2.6 Summary of the Five Locked General Field-Exchange Acceptance Invariants

| # | Acceptance Invariant | Governing Mechanism & State/Audit Fields | Verified FP64 Evidence (`verify_depletion_pricing.py`) |
| --- | --- | --- | --- |
| **1** | **Single shared footprint sample** | One stencil sample $C^{\text{sample}}(t_m)$ initializes live staging node $o_p$ (feeding all membrane routes) and sets `field_sampled_concentration_mM` (feeding R3 `QUANTITIES` observers); footprint debited once by signed net $\Delta S_{s,p}$. | `zero_uptake_max_voxel_diff = 0.0`; `field_debit_sync` exact; `uptake_mass_err = 1.14e-13 fmol` (1 ULP of `563.2 fmol`). |
| **2** | **Shared-stock multi-port vs distinct physical reservoirs** | Routes on one port share slot $o_p$ and single debit; distinct physical ports bind distinct slots $o_1 \neq o_2$ keeping separate potentials for work and summed dissipation heat (never collapsed to mean). | Distinct ports ($10\text{ mM}$ / $1\text{ mM}$): $J_{\text{net}} = 0.0$, $\dot Q_{\text{true}} = \dot W_{\text{ext}} = 2.671\times 10^{-2}\text{ pJ/s}$ (err `3.47e-18`); mean collapse gives `0.0` heat & `2.671e-2 pJ/s` First-Law violation. |
| **3** | **Buffered finite continuum exterior & two-plate capacitance** | Grid stores conserved ligand & binder totals, equilibrates via `rapid_proton_buffer@1`/`rapid_binding@1`, exposes equilibrium free ligand activity at footprint; `gauge_reference = o_0` carries exact $-C(V_i - V_o)$ at $\phi_{o_0} = 0$ with electroneutral bulk re-staging. | Envelope derivative rel err `1.15e-11`; $h_{\text{end}}/h_0 = 9.999\times 10^{-6}$ at $V_m = -96.49\text{ mV}$; energy err `7.11e-15 pJ`; $Q_c + Q_{\text{ext}} = 0.0\text{ C}$; plate match err `0.0 C`. |
| **4** | **Independent voxel-level sample reconstruction & auditability** | `exchange_then_diffuse` records `field_interval_sample_time_s`, `field_anchored_voxels`, `field_anchored_weights`, `field_sampled_concentration_mM`, `field_post_exchange_concentration_mM`, `field_last_interval_uptake_fmol` at every interval directly from raw saved $N(t_m)$. | Direct raw-voxel reconstruction rel err `3.61e-16` (`< 2 eps`); planted maintained-bath trace caught at `64.03%` mismatch. |
| **5** | **Exact finite-debit energy closure through severe depletion** | Coupled Finite-Extracellular-Node Staging (`reservoir = False`, $V_{o_p} = V_{\text{vox}}$) + exact finite-amplitude Theorem 3 uptake/secretion stencil heat + ADI-CN $\phi$/Bregman heat ($\delta E_{\text{hold}} \equiv 0$). | Deep depletion to $C/C_0 = 8.14\times 10^{-6}$: `9.95e-14`–`3.13e-13 pJ` (`< 1e-12 pJ`) across $\Delta t_{\text{exch}} \in [1, 10]\text{ ms}$ (vs `0.013`–`0.133 pJ` for naive held-start!); 3D moving uptake `4.62e-14 pJ`, mid-interval `9.15e-14 pJ`, secretion `2.13e-13 pJ`, $99.99\%$ trilinear jump `8.88e-16 pJ`. |

---

## 3. Architecture & Fit into `Cells` (Zero Parallel Physics Stack)

### 3.1 Option A vs. Option B Comparison

| Evaluation Dimension | Option A: Composite Operator `cells.operator.continuum_field_exchange@1` **(Locked)** | Option B: Extend `@3`'s Sparse Extracellular Face Graph with Dynamic Edges |
| --- | --- | --- |
| **D148 Static-Absence** | **Exact 0-diff** on all existing `@3` and composite worlds. Zero edits to `surface_pump_v3.py`, `surface_tissue.py`, `surface_field.py`, or `pump_composite_adapter.py`; only a guarded rotor-admission clause in `pump_composite.rotor_errors`. | Modifies `@3`'s core types, field solver, `membrane_outside` mutability, and adapter across shared qualified code — triggers full-repo D148 bitwise-identity & crossrev renewal round. |
| **JAX Static-Shape JIT (`lax.scan`, `vmap`)** | **100% static shapes:** grid `[S_g, Nz, Ny, Nx]`, stencil `[P, K_st]`, Thomas factors `[S_g, Nd]`. Pure slice/scan/scatter ops; zero dynamic graph changes; `SharedLeaf` deduplicates static Thomas factors across `vmap` cohorts in `vector_windows.py`. | `membrane_outside` is a static int index not in `VIEW_FIELDS`. Switching `membrane_active`/`face_active` hits `FIELD_INPUTS`, triggering dense $O(N^3)$ `refresh_field` every step and hard-refusing above `FIELD_INPUT_NODE_CAP = 64` (`pump_composite_adapter.py:163`). |
| **Node Count & Memory Footprint** | Stores **only** grid-carried species $S_g$ (e.g., $1\text{–}3$). For $64\times 64\times 32 = 131{,}072$ voxels, $S_g = 2$ FP64: **2.0 MiB** state, **7.5 KiB** layout (1D Thomas factors). Scales cleanly to $128\times 128\times 64 = 1{,}048{,}576$ voxels (**8.0 MiB**/species). | Hard-capped at `SPARSE_MAX_NODES = 65536` (`surface_field.py:84`). Every voxel allocates all $S_{\text{total}}$ model species + 6 electrode/work/reference arrays + 3D sparse Cholesky factor ($O(N^{4/3})$ fill). |
| **Deep Depletion & Multi-Voxel Footprints** | Native live finite staging node $o_p$ (`reservoir = False`, $V_{o_p} = V_{\text{vox}}$) + exact Theorem 3 $K_{\text{st}} \in \{1, 8, 27\}$ finite-amplitude stencil heat $\implies$ `< 1e-12 pJ` closure through $C/C_0 \sim 10^{-5}$ with zero capacitance/gate splitting and exact `0.0` zero-uptake translation. | Cannot express weighted $K_{\text{st}} \in \{8, 27\}$ footprints without splitting membrane capacitance, channel gates, and rotors across dynamically rewired patches — breaks `channel_gate` and `rotor_angle_rad` continuity. |
| **Door S & Co-Writer Composition** | `VIEW_FIELDS = ()`, `ENTITY_WRITES = {"extracellular_amount_increment": ("field_restage_delta_fmol",)}`, `ROW_MOVES = "conversion"`, `sole_rows` scoped strictly to `(s_grid, o_p)`. Zero Door S conflict with `local_species_reactions@1` or disjoint `scheduled_bath_composition@1`. | Requires mutating `@3`'s global extracellular layout on every step. |
| **Reuse of `@3` Physics** | **100% reuse** of `@3` membranes, channels, pumps, `passive_routes@1`, `proton_buffer@1`, `transporter@1`/rotors, `trapezoid_nonnegative@1`, `local_species_reactions@1`. Zero parallel cellular physics stack. | Forces every neutral continuum voxel into `@3`'s electrostatic solver. |
| **Spatial Replay v2 (`FIELDS.md`) Alignment** | **1-to-1 exact isomorphism:** `[sample, z, y, x]` grid array, `values_at: "cell"`, linear index `i + Nx*(j + Ny*k)`, `field_exchange@1` `[entity, slot]`, `sampled_from`. | Unstructured node/face arrays require lossy spatial reconstruction. |

#### Memory Budget Sizing (Windowed vs. Unwindowed Execution)

`working_size(spec)` accounts for grid state arrays per saved row ($8 \cdot S_g \cdot N_x N_y N_z$ bytes per `field_amount_fmol` row plus small port/ledger arrays), while static Thomas factors live in `fixed_working_size(spec)` (per FR-43 / D315):

| Grid Case (matching `FIELDS.md`) | Voxels $N_x \times N_y \times N_z$ | Resident FP64 Grid ($S_g = 1$) | 1D Thomas Layout ($S_g = 1$) | 100 Saved Obs. Frames (Windowed) |
| --- | --- | --- | --- | --- |
| Small ($32\times 32\times 16$) | $16{,}384$ | $128\text{ KiB}$ | $1.9\text{ KiB}$ | $12.5\text{ MiB}$ |
| Medium ($64\times 64\times 32$) | $131{,}072$ | $1.0\text{ MiB}$ | $3.8\text{ KiB}$ | $100\text{ MiB}$ |
| Large ($128\times 128\times 64$) | $1{,}048{,}576$ | $8.0\text{ MiB}$ | $7.5\text{ KiB}$ | $800\text{ MiB}$ |

Unwindowed runs asking for thousands of saved rows on large grids are caught cleanly at admission by `max_working_bytes` (`MemoryRefusal`).

---

### 3.2 Operator Contract Specification (`cells.operator.continuum_field_exchange@1`)

#### Module Placement (Zero Edit to `src/cells/operators/__init__.py`)

- `src/cells/numerics/continuum_grid.py`: Pure array (`xp = np | jnp`) finite-volume 3D/nD grid kernels: host Thomas / Sherman-Morrison precomputation, 1D $\text{EE}_d$/$\text{BE}_d$ sweeps with $\phi$-form & Bregman dissipation, compact stencil weights (`nearest`, `trilinear`, `gaussian_3x3x3`), exact pivot-remainder unstaging for both uptake and secretion, and cancellation-free `secretion_jensen_f` + `phi` stencil heat.
- `src/cells/operators/continuum_field_exchange.py`: Subclass `ContinuumFieldExchange(Operator)` implementing `src/cells/operators/contract.py`, auto-registered by `register_package` in `src/cells/operators/__init__.py`.

#### Operator Declarations (`contract.py`)

```python
LAW_ID = "cells.operator.continuum_field_exchange@1"
STEP_ID = "adi_cn_finite_staging_exchange@1"
EVENT = True
SPLIT = True
PROCESS = False
RK4 = "split"          # Refused in Phase 1 at check_definition; split contract preserved.
ROW_MOVES = "conversion"  # FR-43 part 3: claims (s_grid, o_p) via sole_rows (mirroring liquid_routing.py:2218).
IDENTITY_ROLE = "user"
VIEW_FIELDS = ()       # Zero Door S view providers! Staging writes finite node o_p via ENTITY_WRITES.
CONFLICTS_VIEW = ("extracellular_volume", "extracellular_amount_reference", "outside_active")
SCOPED_READS = {name: Read("fixed", "event", scoped=True) for name in CONFLICTS_VIEW}
ENTITY_WRITES = {
    "extracellular_amount_increment": ("field_restage_delta_fmol",),
}
EXPERIMENT_KEYS = ("continuum_field_trajectories",)
QUANTITIES = {
    "port_concentration_mM": ("field_port_species", "mM"),
}
```

- `read_slots(spec, declaration)` returns `dict.fromkeys(CONFLICTS_VIEW, port_outside_indices)` — scoped strictly to the continuum port slots `{o_p}`.
- `written_rows(spec, declaration)` returns `((species_id, outside_node_id), ...)` for each grid species at each continuum port `o_p`.
- `sole_rows(spec, declaration)` claims each `(species_id, outside_node_id)` alone with reason `"staged from the continuum field grid"`, so `species_registry.check_row_writers` refuses any second operator writing `o_p`'s grid species while automatically admitting `local_species_reactions@1` on all cell interior nodes and non-port outside nodes.

#### Owned State (`STATE_AXES`), Energy Roles & Audit Fields

All energy-unit names strictly obey `contract.py:1304` (`_work_pJ` exclusively on `WORK_FIELDS`, `_dissipated_energy_pJ` exclusively on `HEAT_FIELDS`, internal free-energy records named `*_free_energy_pJ` / `*_inner_energy_pJ`):

| Field Name | Axes | Dtype | Kind / Energy Role | Purpose |
| --- | --- | --- | --- | --- |
| `field_amount_fmol` | `["field_species", "field_z", "field_y", "field_x"]` | `float64` | `amount` | Conserved solute inventory $N_{s,\mathbf{v}}$ per voxel (fmol). |
| `field_bc_source_fmol` | `["field_species"]` | `float64` | `cumulative` | Cumulative Dirichlet inflow into grid (fmol). |
| `field_bc_sink_fmol` | `["field_species"]` | `float64` | `cumulative` | Cumulative Dirichlet outflow from grid (fmol). |
| `field_bc_work_pJ` | `["field_species"]` | `float64` | `cumulative`, `EnergyRole("work", False)` | Cumulative Dirichlet boundary reservoir work $W_{\text{grid,bc}}$ (`WORK_FIELDS`). |
| `field_diff_dissipated_energy_pJ` | `["field_species"]` | `float64` | `cumulative`, `EnergyRole("heat", True)` | Monotone ADI diffusion dissipation $Q_{\text{grid,diff}} \ge 0$ (`HEAT_FIELDS`). |
| `field_stencil_dissipated_energy_pJ` | `["field_port"]` | `float64` | `cumulative`, `EnergyRole("heat", True)` | Monotone exact finite-amplitude stencil mixing/dilution heat $Q_{\text{stencil}} \ge 0$ (`HEAT_FIELDS`). |
| `field_restage_delta_fmol` | `["field_species", "field_port"]` | `float64` | `cumulative` | Cumulative staging shifts applied to `@3` `extracellular_amount_increment[:, o_p]` (`ENTITY_WRITES`). |
| `field_restage_free_energy_pJ` | `["field_port"]` | `float64` | `cumulative` | Cumulative staging free-energy jump $\sum (F_o(n^{\text{in}}) - F_o(n^{\text{prev}}))$ (cancels restage jump in `@3.energy`). |
| `field_stage_inner_energy_pJ` | `["field_port"]` | `float64` | `cumulative` | Cumulative committed inner staging free-energy change $\sum (F_o(n^{\text{out}}) - F_o(n^{\text{in}}))$. |
| `field_stage_in_amount_fmol` | `["field_species", "field_port"]` | `float64` | `level` | Start-of-interval staged stock $n_{s,o_p}^{\text{in}} = V_{\text{vox}} C_{s,p}^{\text{sample}}(t_m)$ (fmol). |
| `field_sampled_concentration_mM` | `["field_species", "field_port"]` | `float64` | `level` | **Audit & R3 sensing:** sampled interval-start footprint concentration $C_{s,p}^{\text{sample}}(t_m)$ (mM). |
| `field_post_exchange_concentration_mM` | `["field_species", "field_port"]` | `float64` | `level` | **Audit:** post-exchange staged concentration $C_{s,p}^{\text{post}} = n_{s,o_p}^{\text{out}} / V_{\text{vox}}$ before diffusion (mM). |
| `field_interval_uptake_fmol` | `["field_species", "field_port"]` | `float64` | `amount` | Running mid-interval uptake $S_{s,p}^{\text{pending}} = n_{s,o_p}^{\text{in}} - n_{s,o_p}$ (`0.0` at every interval boundary). |
| `field_last_interval_uptake_fmol` | `["field_species", "field_port"]` | `float64` | `level` | **Audit:** signed net transfer $\Delta S_{s,p}$ committed over the most recently completed exchange interval (fmol). |
| `field_debited_fmol` | `["field_species", "field_port"]` | `float64` | `cumulative` | Cumulative signed transfer debited from continuum footprints $S_{s,p}^{\text{debited}}$ (fmol). |
| `field_interval_sample_time_s` | `["field_port"]` | `float64` | `level` | **Audit:** simulation timestamp $t_m$ at which the current/completed interval stencil was sampled (s). |
| `field_anchored_voxels` | `["field_port", "field_stencil"]` | `int64` | `level` | **Audit & debit:** linear voxel indices `i + Nx*(j + Ny*k)` anchored at $t_m$. |
| `field_anchored_weights` | `["field_port", "field_stencil"]` | `float64` | `level` | **Audit & debit:** normalized overlap weights anchored at $t_m$. |
| `field_energy_magnitude_pJ` | `["field_species"]` | `float64` | `cumulative` | Running absolute magnitude scale for `field_grid_energy` rounding bound. |
| `field_step_count` | `["field_clock"]` | `int64` | `cumulative` | Accepted inner steps completed (exact $K_{\text{exch}}$ modulus). |
| `field_half_phase` | `["field_clock"]` | `int64` | `level` | `0` at every accepted step boundary; `1` transiently between `P_1` and `P_2`. |

**Own Ledgers (`LEDGERS`, `LEDGER_DIAGNOSTICS`, `own_bounds`):**
1. `field_material` (`field_material_error_fmol`, `[field_species]`):
   $$\sum_{\mathbf{v}}(N_{s,\mathbf{v}} - N_{s,\mathbf{v}}^{(0)}) + \sum_p S_{s,p}^{\text{debited}} + N_{s,\text{bc\_sink}} - N_{s,\text{bc\_source}},$$
   bound `1e-12 + 2.5 * eps * steps * mag_material`.
2. `field_debit_sync` (`field_debit_sync_error_fmol`, `[field_species, field_port]`):
   $$S_{s,p}^{\text{debited}} + S_{s,p}^{\text{pending}} - \Bigl(n_{s,o_p}^{(0)} + \text{field\_restage\_delta\_fmol}[s, p] - n_{s,o_p}\Bigr),$$
   bound `1e-12 + 2.5 * eps * steps * mag_sync`.
3. `field_grid_energy` (`field_grid_energy_error_pJ`, scalar):
   $$\Delta F_{\text{grid}} - \sum_p F_{\text{stage\_inner},p} + \sum_s Q_{\text{grid,diff},s} + \sum_p Q_{\text{stencil},p} - \sum_s W_{\text{grid,bc},s},$$
   bound `3e-12 + 2.5 * eps * steps * mag_grid_energy`.

**Inner Ledger Terms (`ledger_terms`, `magnitude_terms`, mirroring `liquid_routing.py:2555–2586`):**
- Let `out` be the `[S_total, O]` array placing `-row.field_restage_delta_fmol[s_g, p]` at `(species_idx[s_g], port_outside_idx[p])`:
  - `result["outside"] = result["outside"] + out`
  - `add_total_term(result, out, xp=xp)`
  - Add `|out|` to `magnitudes[1]` (`outside`) and `entity_sum(|out|, axis=1)` to `magnitudes[2]` (`total`).
- `result["energy"] = result["energy"] + (-sum(F_restage) + (dF_grid - sum(F_stage_inner)) + sum(Q_grid_diff) + sum(Q_stencil) - sum(W_grid_bc))`
  - Add grid + restage energy magnitude scale to `magnitudes[6]` (`energy`).
- Zero edits to `result["reservoir_work"]` (no `reservoir = True` ports are mutated!).

#### Concrete Phase 1 Declaration & Schedule Schema

```json
{
  "law": "cells.operator.continuum_field_exchange@1",
  "grid": {
    "shape": [32, 32, 16],
    "low_m": [-1.6e-4, -1.6e-4, -8.0e-5],
    "spacing_m": [1.0e-5, 1.0e-5, 1.0e-5],
    "boundaries": {
      "x_low": {"kind": "periodic"},
      "x_high": {"kind": "periodic"},
      "y_low": {"kind": "periodic"},
      "y_high": {"kind": "periodic"},
      "z_low": {"kind": "neumann"},
      "z_high": {"kind": "neumann"}
    }
  },
  "species": [
    {
      "id": "G",
      "diffusivity_m2_per_s": 6.0e-10,
      "initial": {"form": "uniform", "concentration_mM": 5.0},
      "catalogue": "...",
      "evidence": "..."
    }
  ],
  "ports": [
    {
      "id": "port_0",
      "outside_node": "ext_port_0",
      "footprint": {"law": "trilinear"},
      "exchange_interval_steps": 1
    }
  ]
}
```

Initial condition forms supported deterministically at bind time: `"uniform"`, `"linear_gradient"` (matching `FIELDS.md`'s left-associated scalar arithmetic), `"gaussian_pulse"` (sum of analytical Gaussians on positive baseline), or `"explicit_array"` (flat `[Nz, Ny, Nx]` array). Prescribed trajectories live in `experiment["continuum_field_trajectories"]` as per-port piecewise-linear waypoints `[{time, position_m: [x, y, z]}]` (evaluated via anchor controls `control.field_port_anchor_time_s`, `control.field_port_anchor_position_m`, and `control.field_port_velocity_m_s` $[P, 3]$ at interval start/end; omitted for stationary ports whose `initial_position_m` is fixed).

---

### 3.3 Alignment with Spatial Replay v2 (`FIELDS.md`)

| FR-84 Engine Field / Concept | Spatial Replay v2 (`visualizer/docs/spatial_replay_v2/FIELDS.md`) | Exact Mapping |
| --- | --- | --- |
| Grid geometry (`shape: [Nx, Ny, Nz]`, `low_m`, `spacing_m`) | `fields[].epochs[].grid` (`shape`, `low`, `spacing`, `values_at: "cell"`) | Direct length-unit conversion (`m` $\to$ package length unit); capability `field_grid@1`. |
| `field_amount_fmol / V_vox` (`[sample, S_g, Nz, Ny, Nx]`) | `track` of kind `field`, `arrays.value`: `[sample, z, y, x]` (single species) or `[sample, z, y, x, member]` (multi-species, `quantity_members@1`) | Exact `[z, y, x]` memory order (`x` last and fastest) — zero transpose per species. Chunks carry `value_min`/`value_max` (`chunk.range`); packager handles `bricks` (`array_bricks@1`) and coarser `levels`. |
| `field_anchored_voxels` (`i + Nx*(j + Ny*k)`) & per-interval voxel debits (`[sample, P, K_st]`) | `track` of kind `exchange` (`field_exchange@1`): `cell: uint32 [sample, entity, slot]`, `amount: float64 [sample, entity, slot]` (`FIELDS.md` on `main`; trailing `member` axis `[sample, entity, slot, member]` with `cell` staying `[sample, entity, slot]` agreed for revision 2.0 `spatial-replay-20`), `positive: "from_field"` | Exact 1-to-1 match for single-species tracks (`FIELDS.md` sections *"An epoch given on a grid"* for the cell linear index and *"An exchange between bodies and a field (`field_exchange@1`)"* for `cell`/`amount` shapes and multiple nonzero slots summing cleanly on display). |
| `field_sampled_concentration_mM` (`[sample, S_g, P]`) | Entity `quantity` with `sampled_from: {"field_id": ...}` | Records the exact concentration the cell encountered along its trajectory without re-simulating wakes (`FIELDS.md` section *"The field as a body met it"*). |

---

## 4. Composition Rules & Fail-Closed Boundaries

### 4.1 Subsystem Composition Matrix

| Subsystem / Feature | Phase 1 Status | Phase 2/3 Status | Exact Mechanism & Enforcement Site |
| --- | --- | --- | --- |
| **`ROTOR_ADMITTED` (`pump_composite.py:266`)** | **Admitted (guarded)** | **Admitted (widened)** | Guarded predicate in `pump_composite.rotor_errors` (parallel to `admitted_reactions_beside_rotors`): Phase 1 admits neutral grid species (`z == 0`), CPU FP64, IMEX solver (e.g., hybrid world with held FR-80 ionic bath `o_bath` + neutral continuum staging port `o_p`); Phase 2 widens to buffered exterior proton continuum; Phase 3 connects `rotor_speed_rad_s` to propulsion. |
| **`rapid_proton_buffer@1` / `rapid_binding@1`** | **Admitted on disjoint species** | **Admitted on exterior staging port & voxels** | Phase 1: `species_registry.check_stage_read_rows` automatically admits when $\mathcal{S}_{\text{grid}} \cap \mathcal{S}_{\text{stage\_read}} = \emptyset$ (e.g., buffered cell + FR-80 static bath `o_bath` + neutral continuum port `o_p`). Phase 2 adds guarded admission when exterior voxels and staging node `o_p` run the registry-backed rapid-binding closure. |
| **`local_species_reactions@1`** | **Admitted** | **Admitted** | `ROW_MOVES = "conversion"` + `sole_rows` claims `(s_grid, o_p)` only; `species_registry.check_row_writers` refuses reactions written directly on `o_p`'s grid species while automatically admitting reactions on all cell interior nodes and other outside nodes. Zero edits to `species_reactions.py`. |
| **`trapezoid_nonnegative@1` (FR-72)** | **Admitted** | **Admitted** | Runs wholly inside `@3`'s `imex_step` on finite node `o_p` / `o_bath`; zero changes required. |
| **`scheduled_bath_composition@1`** | **Admitted on disjoint held baths; refused on continuum port** | Same | `VIEW_FIELDS = ()` + scoped fixed read on `o_p` (`CONFLICTS_VIEW` / `SCOPED_READS`): disjoint held baths compose cleanly; colliding on `o_p` fails closed automatically. |
| **`liquid_routing@1`** | **Refused** | Refused until separately qualified | `liquid_routing.PARTNERS` (D327) refuses unpartnered operators by name. |
| **`species_regulated_availability@2`** | **R3 owner surface exposed** | **Admitted (Phase 3 chemotaxis)** | Phase 1 exposes contract R3 `QUANTITIES["port_concentration_mM"]` (`field_sampled_concentration_mM`) and `quantity_entities()`; reader-side `QUANTITY_READS` wiring in `species_regulated_availability.py` lands in Phase 3 (§5), with the continuum operator preceding regulated targets per `quantity_read_definition_errors`. |
| **`cell_owned_compartments@1`** | **Admitted (disjoint nodes)** | **Admitted** | Continuum port `o_p` is checked not to be a cell-owned compartment. |
| **`exact_free_energy_heat@1` on `@3` patches/channels/pumps** | **Refused** | Refused | `pump_composite.exact_patch_errors` (L3, D430) refuses all composite operators. |
| **Volume-changing operators (`osmotic_water@1`, `restricted_cleft_lumen@1/@2`, `cell_replacement@2`)** | **Refused** | Refused | Refused in `check_definition` + `CONFLICTS_VIEW` on `extracellular_volume`. |
| **Slot closers / retirers (`CLOSES`, `RETIRES`, `membrane_insertion@1/@2`, `partition@1`)** | **Refused** | Refused | `CONFLICTS_VIEW` on `outside_active` + `structure_errors`. |
| **Multi-cell continuum coupling** | **Refused (single cell in Phase 1)** | **Admitted in Phase 2** | Phase 1 admits 1 cell (with $P = 1$ shared port or $P \ge 2$ disjoint-footprint ports on that cell) and refuses multiple cells touching continuum ports (`multi_cell_phase1`) or overlapping multi-port stencils (`overlapping_port_footprints_phase1`). |
| **`row_checks="device"` & `vector_windows.py`** | **Admitted** | **Admitted** | Pure `xp` ledgers and `own_bounds`; device check count with `@3` (12) + rotors (2) + reactions (3) + continuum (3) = **20 $\le$ `MAX_DEVICE_CHECKS = 31`** (`vector_windows.py:100`). Large static layout arrays deduplicated by `SharedLeaf`. |
| **Checkpoint save & restart** | **Bitwise identical** | **Bitwise identical** | Complete grid, staging, audit, and clock state in `STATE_AXES`; `field_half_phase == 0` at every accepted row; static Thomas factors verified by `validate_checkpoint`. |
| **`rk4`, `execution.projective`, `execution.fine_windows`, GPU backend, X2 (`energy_check`)** | **Refused in Phase 1** | Qualified separately | Refused fail-closed in `check_definition` / `initial_values` (X2 admitted after dedicated step-doubling verification keeping physical $\Delta t_{\text{exch}}$ invariant). |

### 4.2 Named Fail-Closed Refusals

Every refusal carries the canonical prefix `"cells.operator.continuum_field_exchange@1: <name>: "` (following `liquid_routing.refusal` / `refusal_name`):

**Definition-time & binding-time refusals (`ConfigError`):**
1. `charged_species_phase1`: Any grid species with `valence != 0` declared in Phase 1.
2. `stage_read_species_phase1`: Any grid species held by a declared `stage_read` in Phase 1 (`species_registry.check_stage_read_rows`).
3. `port_must_be_finite`: Declared port `outside_node` unknown, duplicated, or declared `reservoir == True` (Coupled Finite-Extracellular-Node Staging requires `reservoir == False`).
4. `port_volume_mismatch`: Declared `outside_node` volume $V_{o_p}$ does not match grid voxel volume $V_{\text{vox}} = 10^{15}\Delta x\Delta y\Delta z$ within relative tolerance `1e-12`.
5. `port_non_neutral_membrane_phase1`: In a hybrid world (where a held bath also exists alongside `o_p`), any membrane patch attached to `o_p` carries an electrogenic/charged species route ($z_s \neq 0$) in Phase 1.
6. `multi_cell_phase1`: More than one `@3` cell attaches membrane patches to continuum ports in Phase 1 (multi-cell coupling lands in Phase 2).
7. `initial_stage_mismatch`: Declared initial amount $n_{s,o_p}^{(0)}$ at $t = 0$ deviates from $V_{\text{vox}} C_{s,p}^{\text{sample}}(0)$ beyond `1e-12` relative.
8. `invalid_grid`: Any $N_d < 1$, total voxels $> \text{MAX\_VOXELS}$ ($2^{24}$, strictly $< 2^{32}$), non-positive spacing, negative diffusivity, mismatched periodic BC pair, or non-positive/non-finite initial or Dirichlet concentration.
9. `trajectory_out_of_bounds`: Any prescribed trajectory waypoint outside $[\mathbf{x}_{\text{low}}, \mathbf{x}_{\text{high}}]$, non-finite, or off the $\Delta t$ grid (D283).
10. `invalid_exchange_interval`: `exchange_interval_steps` $< 1$ or non-integer, or different intervals across ports in Phase 1.
11. `stiff_diffusion_substeps`: Required 1D ADI substeps $m_d > \text{MAX\_DIFFUSION\_SUBSTEPS} = 32$ on any axis.
12. `unsupported_composition`: Volume-changing operator, slot closer/retirer, `liquid_routing@1`, `rk4`, `projective`, `fine_windows`, GPU backend (Phase 1), or `energy_check` (X2) in Phase 1.
13. `memory_limit`: `working_size` / `fixed_working_size` exceeding `max_working_bytes`.

**Run-time refusals (step returns start state, `valid = False`, never clips or repairs):**
1. `position_out_of_bounds`: Non-finite port position or $\mathbf{x}_p \notin [\mathbf{x}_{\text{low}}, \mathbf{x}_{\text{high}}]$.
2. `overlapping_port_footprints_phase1`: Two ports on a multi-port cell share a stencil voxel in Phase 1.
3. `non_positive_inventory`: Any post-exchange staging node $n_{s,o_p}^{\text{out}} \le 0$, post-restage staging node $n_{s,o_p}^{\text{ref}} + \Delta n_{s,o_p} \le 0$, or post-update voxel $N_{s,\mathbf{v}}' \le 0$ or non-finite (including the IEEE-754 float64 single-voxel debit refusal boundary on a $w_{m^*} = 1$ stencil: unconditional refusal for $n_{\text{out}} < \tfrac{1}{2}\operatorname{ulp}_-(n_{\text{in}})$, and round-to-nearest-even tie-breaking at exact equality $n_{\text{out}} = \tfrac{1}{2}\operatorname{ulp}_-(n_{\text{in}})$ — refusing on even-LSB $n_{\text{in}}$ such as $1 \to 2^{-54}\text{ fmol}$, accepting with $N_{m^*}' = \operatorname{ulp}_-(n_{\text{in}})$ on odd-LSB $n_{\text{in}}$ such as $1 + 2^{-52} \to 2^{-53}\text{ fmol}$ — preserving the original voxel unchanged whenever refused).
4. `step_size_mismatch`: $|\Delta t - \Delta t_{\text{bound}}| > 10^{-6}\Delta t_{\text{bound}}$ (precomputed Thomas factors are bound to $\Delta t_{\text{exch}} = K_{\text{exch}}\Delta t$).
5. `thomas_reconstruction_residual`: Flux-form reconstruction deviates from Thomas solve beyond $64\,\varepsilon\,\|N^{(1)}\|_\infty$.
6. `heat_domain`: Any diffusion or stencil heat negative below `-1e-12 pJ` or non-finite.
7. `clock_phase`: `field_half_phase != 0` at an accepted step boundary or non-monotone `field_step_count`.
8. *(Phase 2)* `buffered_voxel_closure` (`|g| > 1e-13 A`, $t^* \le 0$, or lag $> 10^{-3}\text{ pX}$) and `liquid_junction_envelope` ($|\Delta\phi_{\text{LJ}}| > \Delta\phi_{\max}$).

---

## 5. Staged Delivery Plan & Independent Acceptance Criteria

### Phase 1: Single Moving/Stationary Cell Neutral 3D/nD Continuum Exchange + Deep-Depletion Closure + Auditability

**Deliverables:**
- `src/cells/numerics/continuum_grid.py` (3D/nD ADI Crank-Nicolson, Thomas/Sherman-Morrison precomputation, $\phi$-form + Bregman dissipation, `nearest`/`trilinear`/`gaussian_3x3x3` stencils, exact finite-amplitude Theorem 3 uptake & secretion unstaging + cancellation-free `secretion_jensen_f`).
- `src/cells/operators/continuum_field_exchange.py` (`ContinuumFieldExchange(Operator)` implementing full contract, `ENTITY_WRITES`, `ROW_MOVES = "conversion"`, `sole_rows`, ledgers, audit fields, R3 `QUANTITIES`, host/device row checks, bitwise checkpoint restart).
- Narrow guarded admission in `src/cells/models/pump_composite.py` (`rotor_errors`) for Phase 1 neutral continuum beside rotors.
- Parametrized unit & integration test suite (`tests/unit/test_species_exchange.py` [Tier 1] and relocated compiled runs in `tests/unit/test_secreted_species_runs.py` / `tests/unit/test_species_reactions_composition.py` [Tier 3], reporting exact runtimes per D224) plus independent analytical verification audits archived under `/mnt/workspaces/Cells/fr84-review-20261208/` and `/mnt/workspaces/Cells/fr84-phase2a-review-20261209/`.

**Independent Acceptance Criteria (Phase 1):**
1. **3D Cosine Eigenmode, Steady Dirichlet Slab & Gaussian Green's Function (Independent Analytical References):**
   - Periodic/Neumann 3D box $C(\mathbf{x}, t) = C_0 + A\cos(k_x x)\cos(k_y y)\cos(k_z z)e^{-D(k_x^2+k_y^2+k_z^2)t}$: observed 2nd-order convergence in $\Delta x$ and $\Delta t$ (ratios $3.9\text{–}4.1\times$ on halving), `max_field_material_error_fmol <= 1e-13`, `max_field_grid_energy_error_pJ <= 1e-11`, monotone `field_diff_dissipated_energy_pJ`.
   - 1D/3D steady Dirichlet slab: matches analytical steady flux $J$, $\dot W_{\text{bc}}$, and $\dot Q_{\text{diff}} = \dot W_{\text{bc}}$ to $\le 10^{-12}$ relative.
   - 3D Gaussian point-source Green's function (pre-reflection window): $O(\Delta x^2 + \Delta t^2)$ accuracy with machine-precision total mass conservation.
2. **Severe Deep-Depletion Energy Closure (Invariant 5):**
   - Stationary and moving cells depleting local voxel concentration down to $C/C_0 \sim 10^{-5}$ (both `nearest` and `trilinear` footprints, including steep spatial gradients and secretion reversal): total cell + grid energy closes to **`< 1e-12 pJ`** under exact passive booking (and $O(\Delta t_{\text{inner}}^2)$ independent of $\Delta t_{\text{exch}}$ under general `ARS(2,2,2)` routes), with unconditional voxel positivity and zero holding discrepancy.
3. **Zero-Uptake Moving-Cell Translation Invariant (Invariant 1):**
   - Diagonal multi-voxel translation across steep 3D gradients with $P = 0$ for `nearest`, `trilinear`, and `gaussian_3x3x3`: bitwise exact `0.0` change in every grid voxel, cell inventory, and dissipation field.
4. **Shared-Port vs. Distinct Two-Port Opposing-Flux Heat Benchmark (Invariant 2):**
   - Distinct ports at $10\text{ mM}$ and $1\text{ mM}$ on one polarized cell: reproduces $J_{\text{net}} = 0$, $c_c^* = 5.5\text{ mM}$, $\dot Q_{\text{true}} = -\dot F_{\text{grid}} = 2.671 \times 10^{-2}\text{ pJ/s}$ to $\le 10^{-9}$ relative; planted mean-port collapse fails dissipation and energy closure by 100%.
   - Shared port with two routes (passive leak + active uptake / intracellular reaction sink): verifies single debit (`field_debit_sync <= 1e-14 fmol`) and exact closure.
5. **Held-Interval Mid-Step Telescoping, Sensing Separation & Raw-Voxel Auditability (Invariants 1 & 4):**
   - $K_{\text{exch}} = 5$–$10$ composed with `local_species_reactions@1` and `species_regulated_availability@2` (R3 `port_concentration_mM`): mid-interval and boundary ledgers both close to `< 1e-12 pJ`, host/device `row_checks="device"` parity holds on every row, bitwise checkpoint restart passes both mid-interval and at interval boundaries, independent auditor reconstructs every `field_sampled_concentration_mM` from raw `field_amount_fmol` to `<= 8 eps`, and a planted maintained-bath trace fails the audit check cleanly.
6. **Hybrid Bioelectric + Rotor + Buffered Cell + Neutral Continuum Composition:**
   - Buffered cytosolic $\text{H}^+$ (`rapid_proton_buffer@1`), FR-80 buffered static bath `o_bath` (`reservoir = True`) driving `ion_rotary_serial@1` + `trapezoid_nonnegative@1` (FR-72), and neutral nutrient continuum port `o_p` (`reservoir = False`, $V_{o_p} = V_{\text{vox}}$) on the same cell: all 20 host and device checks pass (`row_checks="device"` parity), zero capacitive distortion of $V_m$, bitwise checkpoint restart.
7. **Planted Faults & D148 Static-Absence:**
   - Planted faults (zeroed diffusion heat, zeroed stencil heat, unnormalized weights, dropped restage cancellation, `reservoir = True` port, $V_{o_p} \neq V_{\text{vox}}$, out-of-bounds trajectory, charged Phase 1 species, multi-cell Phase 1, overlapping multi-port footprints, substituted maintained-bath audit trace) all fail closed with named errors.
   - `jax.make_jaxpr` diff on existing non-field `@3`, buffered-bath, and rotor composite worlds: **0 diff**.

---

### Phase 2: Multi-Cell Overlapping Footprints + Buffered Exterior Voxels & Two-Plate Capacitance + Divergence-Free Advection

**Deliverables:**
- Multi-cell concurrent continuum exchange (overlapping footprints resolved deterministically with exact mass and second-law-compliant multi-cell stencil heat).
- Exterior voxel rapid-binding equilibration reusing `rapid_proton_buffer.py` and `rapid_binding.py`, with $S_{c,\text{vox}}$ via `rapid_binding.booked_change_pJ`, live buffered staging node `o_p` (`gauge_reference = o_0`, literal two-plate charge $Q_{o_0} = -C(V_i - V_o)$ at $\phi_{o_0} = 0$, electroneutral bulk re-staging), facilitated mobile-buffer diffusion, kinetic lag check, and swamping-salt liquid-junction guard ($|\Delta\phi_{\text{LJ}}| \le \Delta\phi_{\max}$).
- Narrow guarded admission in `species_registry.check_stage_read_rows` and `pump_composite.rotor_errors` for buffered exterior continuum beside buffered cells and proton-driven rotors.
- Prescribed divergence-free velocity field ($\nabla \cdot \mathbf{u} = 0$) with first-order upwind FVM inside $\text{EE}_d$, combined advection-diffusion CFL, and exact $\phi$-form mixing heat + upwind inflow/outflow work.

**Independent Acceptance Criteria (Phase 2):**
1. **Buffered Exterior Equivalence & Deep Depletion (Invariant 3):** Uniform buffered exterior continuum voxel at $h = 10^{-4}\text{ mM}$ ($\text{pH } 7.0$, $1\text{ mM}$ buffer at $\text{p}K_a = 7.0$) coupled to passive proton leak + `ion_rotary_serial@1` matches an unbuffered reference at $10^{-4}\text{ mM}$ in initial flux, PMF, rotor velocity, and work to $\le 10^{-11}$, closes energy to `< 1e-12 pJ` through $h/h_0 \sim 10^{-5}$, and catches planted total-$H_{\text{eq}}$ pricing ($\sim 227\text{ mV}$ error).
2. **Two-Plate Capacitor Charge Consistency & Electroneutral Re-Staging:** Moving cell performing electrogenic proton uptake closes `@3`'s `charge`, `outside`, `total`, and `energy` ledgers to machine precision with $Q_c + Q_{o_0} = 0$, $Q_{o_0} = -C(V_i - V_o)$ at $\phi_{o_0} = 0$, and enforces $|\Delta\phi_{\text{LJ}}| \le \Delta\phi_{\max}$.
3. **Facilitated Proton Diffusion & Advection-Diffusion References:** 1D buffered diffusion (immobile & mobile buffer) matches SciPy BDF PDE reference to $O(\Delta x^2 + \Delta t^2)$; 1D steady Péclet profiles ($\text{Pe} \in \{0.5, 2, 10\}$) and translating 3D Gaussian plume match analytical solutions with exact mass and $\phi$-form energy closure.
4. **Multi-Cell Overlapping Wake Exchange:** Two translating cells crossing intersecting trajectories conserve global mass and free energy to machine rounding with zero permutation-order bias beyond splitting tolerance.

---

### Phase 3: Coupled Self-Propelled Trajectory Feedback & Spatial Replay v2 (`FIELDS.md`) Export

*(Update 2026-12-10: online closed-loop moving-port updates, propulsion mobility readouts, and `GrandResistanceCoupling` landed via **FR-88** in `LiveMotorSession` [D497; see `docs/LIVE_MOVING_FIELD_SESSION_DESIGN.md`]. The Spatial Replay v2 3D continuum exporter tracks Spatial Replay v2 revision `2.0` [`@3`].)*

**Deliverables:**
- Closed-loop kinematic cell state (`field_cell_position_m`, `field_cell_orientation_xyzw`) advanced from `@3`'s rotary motor angular velocities $\boldsymbol{\omega}$ via a declared linear mobility propulsion tensor ($\mathbf{v}_c = \mathbf{M}_{v\omega}\boldsymbol{\omega}$, $\boldsymbol{\Omega}_c = \mathbf{M}_{\Omega\omega}\boldsymbol{\omega}$, reading `transporter@1`'s `rotor_speed_rad_s`; hydrodynamic work already booked in FR-78's resistance matrix $R$).
- Sensory-to-motor chemotactic loop via `species_regulated_availability@2` reading `QUANTITIES["port_concentration_mM"]`.
- Spatial Replay v2 exporter (`src/cells/records/continuum_replay.py`) emitting `fields[]`, `field` track (`field_grid@1`), `exchange` track (`field_exchange@1`), `sampled_from`, and chunk `value_min`/`value_max` (`chunk.range`) aligned with `visualizer/docs/spatial_replay_v2/FIELDS.md` revision 2.0.

**Independent Acceptance Criteria (Phase 3):**
1. **Closed-Loop Propulsion Kinematics & Zero-Uptake Invariance:** Free self-propelled cell driven by constant-speed rotary motor moves along exact analytical trajectory $\mathbf{x}(t) = \mathbf{x}_0 + \mathbf{v} t$ with exact `0.0` grid change at zero permeability, and conservative wake depletion when active.
2. **Spatial Replay v2 Validation:** Exported package passes `spatial_replay_validate` (`FIELDS.md` rules `field.field`, `field.grid`, `field.exchange`, `chunk.range`), and summed `exchange.amount` matches `field_debited_fmol` to $\le 10^{-14}$.

---

## 6. Locked Phase 1 Build Defaults & Implementation Checklist

All architectural choices for Phase 1 are **locked** below (implemented in D491):

| Parameter / Decision | Locked Phase 1 Default | Rationale |
| --- | --- | --- |
| **Architecture & module paths** | **Option A:** `src/cells/numerics/continuum_grid.py` + `src/cells/operators/continuum_field_exchange.py` (`cells.operator.continuum_field_exchange@1`) + narrow guarded predicate in `src/cells/models/pump_composite.py` (`rotor_errors`) | Exact D148 0-diff on all non-field worlds; auto-registered via `operators/__init__.py` without touching `@3`. |
| **Cell-field thermodynamic coupling** | **Coupled Finite-Extracellular-Node Staging** (`o_p` finite `reservoir = False`, $V_{o_p} = V_{\text{vox}}$, `ENTITY_WRITES` on `extracellular_amount_increment`, `ROW_MOVES = "conversion"`, `VIEW_FIELDS = ()`) | Eliminates $O(\Delta t_{\text{exch}})$ deep-depletion holding error ($\delta E_{\text{hold}} \equiv 0$, `< 1e-12 pJ` closure to $C/C_0 \sim 10^{-5}$), guarantees unconditional $N' > 0$, closes mid-interval & boundary ledgers, zero Door S conflicts. |
| **Grid geometry & BCs** | Uniform 3D Cartesian regular grid (`[field_species, field_z, field_y, field_x]`, 1D/2D via $N_y=1$ or $N_z=1$); `periodic` and `neumann` (no-flux) primary BCs + optional face-centered `dirichlet` ($L_{\text{bc}} = \Delta x_d/2$, $\kappa^{\text{bc}} = 2\kappa_d$). Provisional `MAX_VOXELS = 1 << 24` bounded by `working_size` / `max_working_bytes`. | Exact `FIELDS.md` layout isomorphism; 2nd-order spatial accuracy on cell-centered grids. |
| **Grid diffusion integrator** | Strang-split 1D ADI Crank-Nicolson ($\mathcal{C}_d = [\text{BE}_d \circ \text{EE}_d]^{m_d}$) with host-precomputed Thomas / Sherman-Morrison factors, static substep cap `MAX_DIFFUSION_SUBSTEPS = 32`, D266 single-expression flux reconstruction, and manifestly non-negative `ideal_mixing.phi` + Bregman heat. | 2nd-order space & time accuracy without prohibitive 3D explicit CFL limits; exact machine-precision grid energy closure. |
| **Footprint law & stencil heat** | Conservative physical overlap footprint: **`trilinear`** ($K_{\text{st}} = 8$) default, plus `nearest` ($K_{\text{st}} = 1$) and `gaussian_3x3x3` ($K_{\text{st}} = 27$), all with pivot-remainder partition of unity and exact finite-amplitude Theorem 3 uptake & secretion heat (`secretion_jensen_f` + `phi`). | Smooth continuous translation with exact `0.0` zero-uptake invariance, unconditional post-uptake positivity, and `< 1e-12 pJ` energy closure on steep 3D gradients. |
| **Interval ordering & audit trail** | **`exchange_then_diffuse`** (`K_exch >= 1`, default `K_exch = 1`): sample directly from raw saved $N(t_m)$ $\to$ $K_{\text{exch}}$ coupled `@3` inner steps $\to$ Theorem 3 unstaging $\to$ ADI-CN diffusion; records all 6 audit fields (`field_interval_sample_time_s`, `field_anchored_voxels`, `field_anchored_weights`, `field_sampled_concentration_mM`, `field_post_exchange_concentration_mM`, `field_last_interval_uptake_fmol`). | Guarantees direct raw-voxel sample reconstruction (`<= 8 eps`) by an independent auditor without solver dependence, catching substituted maintained-bath traces immediately. |
| **Cell multiplicity (Phase 1)** | **Single moving or stationary cell** exchanging with the grid ($P = 1$ shared port or $P \ge 2$ disjoint-footprint ports on that cell); multi-cell overlapping footprints deferred cleanly to Phase 2 (`multi_cell_phase1`, `overlapping_port_footprints_phase1`). | Keeps Phase 1 stencil thermodynamics exact and order-independent while delivering full single-cell moving uptake, secretion, sensing, and polarized two-port heat benchmarks. |
| **Compute target, checks & X2** | **CPU FP64 first** with full `row_checks="device"` parity (20 device checks $\le 31$) and bitwise checkpoint restart; GPU backend and `execution.energy_check` (X2) refused fail-closed in Phase 1 until their dedicated qualification rounds. | Preserves strict D181/D336/D412/D454 governance without delaying Phase 1 CPU delivery. |
