# FR-69: Conservative Exchange Between a Volume and a Connected Surface — Design Note

Design note (D142) for `cells.operator.volume_surface_exchange@1` (`src/cells/operators/volume_surface_exchange.py`) and its pure-host 3-D mesh bridge and Spatial Replay v2 exporter (`src/cells/records/volume_surface_replay.py`), hosted inside `cells.model.resolved_pump_composite@1` over `cells.model.resolved_pump_tissue@3`.

## 1. Scope and Physical Units

This operator adds conservative bulk-volume $\leftrightarrow$ connected-surface binding/unbinding and lateral surface diffusion over finite membrane patch graphs — including unequal-area face-to-rim joins and Delaunay 3-D triangulated cell surfaces derived from `cells.laws.mechanics.membrane_surface` — while keeping every existing qualified composition bit-for-bit untouched (D148 static-absence invariance: zero edits to `pump_composite.py`, `pump_composite_spec.py`, or `surface_pump_v3.py`).

- **Neutral operator ID:** `cells.operator.volume_surface_exchange@1`.
- **Execution scope (v1):** CPU FP64 only (`backend == "cpu"`, `precision == "float64"`, IMEX solvers and `rk4` via `RK4 = "split"`). Non-CPU backends (including GPU), `projective` mode, `fine_windows`, and `energy_check` (X2) fail closed with `ConfigError`.
- **Species scope (v1):** Neutral (`valence == 0`), `@3`-impermeant species (`species_common.parse_species`, `check_impermeant`, `check_species_cap <= 1024`, `check_identities`). Charged adsorption (surface electrostatics / Gouy–Chapman work) is explicitly deferred.
- **Geometry scope (v1):** Fixed bulk volumes and fixed patch areas/conductances (`CONFLICTS_VIEW = ("volume", "extracellular_volume", "active", "outside_active")`). Dynamic volume/area coupling (e.g., beside `cell_growth@1`, `ideal_osmosis_linear_compliance_water@1`, or deforming triangulated mechanics) is deferred.
- **Units (matching `resolved_pump_composite@1`):**
  - Bulk and surface inventories: $\text{fmol}$ ($10^{-15}\,\text{mol}$).
  - Bulk compartment volumes in `@3`: $V_{b,\text{pL}}$ ($\text{pL}$), converted exactly via $V_{b,\mu\text{m}^3} = 1000\,V_{b,\text{pL}}$ ($1\,\text{pL} = 10^{-15}\,\text{m}^3 = 10^3\,\mu\text{m}^3$).
  - Patch areas: $A_p > 0$ ($\mu\text{m}^2$).
  - Shared edge lengths and patch center distances: $L_{pq} > 0$, $d_{pq} > 0$ ($\mu\text{m}$), giving dimensionless geometric conductance $w_{pq} = L_{pq}/d_{pq} > 0$; or direct dimensionless nonnegative conductance $w_{pq} \ge 0$ (e.g. cotangent weights $w_{pq} = \frac{1}{2}(\cot\alpha_{pq} + \cot\beta_{pq}) \ge 0$ on Delaunay triangulated meshes).
  - Local bulk concentration: $c_{s,b} = n_{s,b} / V_{b,\mu\text{m}^3}$ ($1\,\text{fmol}/\mu\text{m}^3 = 1000\,\text{mM}$, so $c_{s,b,\text{mM}} = n_{s,b} / V_{b,\text{pL}} = 1000\,c_{s,b}$).
  - Surface areal density: $\sigma_{s,p} = n_{s,p} / A_p$ ($\text{fmol}/\mu\text{m}^2$).
  - Binding rate constants: $k_{\text{on},s} \ge 0$ ($\mu\text{m}/\text{s}$) and $k_{\text{off},s} \ge 0$ ($\text{s}^{-1}$), either both strictly positive (reversible passive binding) or both identically zero (pure lateral transport). Optional per-patch dimensionless kinetic scale $m_p \ge 0$ multiplies both $k_{\text{on},s}$ and $k_{\text{off},s}$ equally, preserving detailed balance $K_{\text{eq},s} = k_{\text{on},s}/k_{\text{off},s}$ across every connected surface cycle.
  - Lateral surface diffusivity: $D_{\text{lat},s} \ge 0$ ($\mu\text{m}^2/\text{s}$).
  - Free energies and dissipation: $\text{pJ}$, with $RT = 10^{-3} R_{\text{SI}} T$ ($\text{pJ}/\text{fmol}$).

## 2. Governing Equations

For each declared species $s \in \{0, \dots, S_{\text{vse}} - 1\}$, patch $p \in \{0, \dots, P - 1\}$ (with optional adjacent finite bulk node $b(p)$ — either an active cell slot or a finite non-reservoir extracellular node), and undirected surface edge $e = (p_e, q_e) \in \{0, \dots, E - 1\}$ with conductance $w_e \ge 0$:

### 2.1 Bulk $\leftrightarrow$ Surface Binding and Unbinding

The areal binding flux (amount per area per second, positive bulk $\to$ surface) is

$$J_{s,p} = m_p \left(k_{\text{on},s}\, c_{s,b(p)} - k_{\text{off},s}\, \sigma_{s,p}\right) = m_p \left(k_{\text{on},s} \frac{n_{s,b(p)}}{V_{b(p),\mu\text{m}^3}} - k_{\text{off},s} \frac{n_{s,p}}{A_p}\right),$$

transferring $R^{\text{bind}}_{s,p} = A_p J_{s,p}$ ($\text{fmol}/\text{s}$) from bulk node $b(p)$ to patch $p$ with equal-and-opposite increments (identically zero when patch $p$ declares `bulk_node: null`, $m_p = 0$, or $k_{\text{on},s} = k_{\text{off},s} = 0$).

### 2.2 Connected-Surface Lateral Diffusion

Across shared edge $e = (p_e, q_e)$ with conductance $w_e = L_e / d_e$ (or cotangent weight $w_e \ge 0$), the lateral transfer rate ($\text{fmol}/\text{s}$, positive $p_e \to q_e$) is

$$F_{s,e} = D_{\text{lat},s}\, w_e\, (\sigma_{s,p_e} - \sigma_{s,q_e}) = D_{\text{lat},s}\, w_e \left(\frac{n_{s,p_e}}{A_{p_e}} - \frac{n_{s,q_e}}{A_{q_e}}\right).$$

- **Uniform-density invariance:** When $\sigma_{s,p} \equiv \sigma_0$ across unequal-area face-to-rim patches ($A_{p_e} \neq A_{q_e}$), $\sigma_{s,p_e} - \sigma_{s,q_e} \equiv 0.0$ identically, giving zero lateral flux bit-for-bit.
- **Triangulated 3-D mesh correspondence:** On a Delaunay triangulated surface mesh with Meyer et al. (2003) dual areas $A_v$ ($\mu\text{m}^2$) and cotangent weights $w_{ij} = \frac{1}{2}(\cot\alpha_{ij} + \cot\beta_{ij}) \ge 0$, the dual Voronoi edge-to-primal-edge ratio is $L^*_{ij}/d_{ij} = w_{ij}$, so $\dot{\sigma}_v = A_v^{-1} \dot{n}_v = D_{\text{lat}}(\Delta_{\text{cot}}\sigma)_v$ reproduces the discrete Laplace–Beltrami operator while strictly conserving $\sum_v n_v$.

### 2.3 Coupled Conserved Dynamics

$$\frac{dn_{s,b}}{dt} = -\sum_{p:\, b(p)=b} R^{\text{bind}}_{s,p}, \qquad \frac{dn_{s,p}}{dt} = R^{\text{bind}}_{s,p} - \sum_{e:\, p_e=p} F_{s,e} + \sum_{e:\, q_e=p} F_{s,e}.$$

Summing over all bulk nodes $b$ and surface patches $p$ gives $\frac{d}{dt}\left(\sum_b n_{s,b} + \sum_p n_{s,p}\right) \equiv 0$, and for every declared moiety $m$ with positive integer stoichiometry $c_{m,s}$ (defaulting to $\{s: 1\}$), $\frac{d}{dt}\sum_s c_{m,s}\left(\sum_b n_{s,b} + \sum_p n_{s,p}\right) \equiv 0$.

## 3. Thermodynamics, Free Energy, and Nonnegative Dissipation

In `@3`'s $1\,\text{mM} = 1\,\text{fmol}/\text{pL}$ reference state, the bulk chemical free energy and chemical potential are

$$G^{\text{@3}}_{s,b}(n_{s,b}) = RT\, n_{s,b}\!\left(\ln\frac{n_{s,b}}{V_{b,\text{pL}}} - 1\right), \qquad \mu_{s,b} = RT \ln c_{s,b,\text{mM}} = RT \ln(1000\, c_{s,b}).$$

Assigning the Henry-surface chemical potential $\mu_{s,p} = \mu^{\circ,\text{surf}}_s + RT \ln \sigma_{s,p}$ with detailed-balance standard potential

$$\mu^{\circ,\text{surf}}_s = \begin{cases} RT \ln\!\left(\dfrac{1000\, k_{\text{off},s}}{k_{\text{on},s}}\right), & k_{\text{on},s} > 0 \text{ and } k_{\text{off},s} > 0, \\ 0, & k_{\text{on},s} = k_{\text{off},s} = 0, \end{cases}$$

yields the surface free energy $G^{\text{surf}}_{s,p}(n) = RT\,n\big(\ln(n/A_p) - 1\big) + \mu^{\circ,\text{surf}}_s n$ for $n > 0$ and $G^{\text{surf}}_{s,p}(0) = 0$ by continuity. Equilibrium $k_{\text{on},s} c_{s,b} = k_{\text{off},s} \sigma_{s,p}$ satisfies $\mu_{s,b} - \mu_{s,p} = 0$, and instantaneous dissipation rates satisfy

$$D^{\text{bind}}_{s,p} = (A_p J_{s,p})(\mu_{s,b(p)} - \mu_{s,p}) = A_p J_{s,p}\, RT \ln\!\left(\frac{k_{\text{on},s} c_{s,b(p)}}{k_{\text{off},s} \sigma_{s,p}}\right) \ge 0,$$
$$D^{\text{lat}}_{s,e} = F_{s,e}(\mu_{s,p_e} - \mu_{s,q_e}) = F_{s,e}\, RT \ln\!\left(\frac{\sigma_{s,p_e}}{\sigma_{s,q_e}}\right) \ge 0.$$

Because every species shares a uniform $\mu^{\circ,\text{surf}}_s$ across all patches (and $m_p$ scales $k_{\text{on}}$ and $k_{\text{off}}$ identically), Wegscheider loop closure holds identically on every cycle combining bulk exchange and lateral diffusion. Instantaneous dissipation rates evaluate near-equilibrium ratios via `log1p` and extreme positive ratios via differences of logarithms (never forming overflowing `a / b` ratios), and report $+\infty$ when an active route drives nonzero flux into an exactly empty receiver (matching the divergent one-sided continuous limit while finite-step $\Delta H$ remains finite). Free-energy increments over a finite step use the cancellation-free `log1p(dn / n0)` form on small relative changes ($|\Delta n| \le \frac{1}{2} n_0$), overflow-safe direct endpoint log differences $G(n_1) - G(n_0)$ on larger changes ($|\Delta n| > \frac{1}{2} n_0$), and exact closed-domain boundary branches ($n_0 = 0 \to n_1 > 0$ and $n_0 > 0 \to n_1 = 0$), so $\Delta G^{\text{surf}}$ and $\Delta G^{\text{bulk}}$ remain finite and accurate across the full IEEE-754 float64 range and telescope identically across zero initial surface inventories.

## 4. Numerical Integration, Stability Bound, and Conserved Ledgers

The operator acts as a Strang-split half-step (`SPLIT = True`, `RK4 = "split"`, $h = \Delta t / 2$) using three-stage strong-stability-preserving Runge–Kutta **SSPRK(3,3)** over the sparse patch/edge graph ($O(S_{\text{vse}}(P + E))$ work per half-step):

1. **Unidirectional diagonal exit-rate bound and exponent-scaled arithmetic:**
   $$L^{\text{bulk}}_{s,u} = \frac{1}{V_{b,\mu\text{m}^3}} \sum_{p:\, u(p)=u} m_p k_{\text{on},s} A_p, \qquad L^{\text{surf}}_{s,p} = m_p k_{\text{off},s} + \frac{D_{\text{lat},s}}{A_p} \sum_{e \ni p} w_e.$$
   Setting $L_{\max} = \max_{s,u,p}(L^{\text{bulk}}_{s,u}, L^{\text{surf}}_{s,p})$, the explicit step condition is $h L_{\max} \le \theta_{\text{SSP}} = 0.5$ ($\Delta t\, L_{\max} \le 1.0$), enforced both statically at `bind_check_steps` and dynamically in every `half_step` through the shared `_prepare_step_factors` routine (strict 0-ULP static-vs-dynamic boundary parity). Both the exit-rate bound and the step-scaled stage fluxes ($h R^{\text{bind}}_{s,p}$, $h F_{s,e}$, and host `observe()` rates) evaluate products, quotients, and differences in exact IEEE-754 `frexp`/`ldexp` exponent-scaled space, and all SSPRK(3,3) linear combinations, scatters, and material increment accumulations use exact power-of-2 prescaling against overflow and XLA:CPU FTZ/DAZ subnormal flushing, keeping bitwise `0.0` invariance at equilibrium and uniform surface density; inputs, stage/end/increment inventories, or significant active transfers that cannot be represented in normal float64 (`< 2^-1022` or `> DBL_MAX`) fail closed (`valid = False`) identically in NumPy and compiled CPU JAX.
2. **Exact discrete positivity and second law:** For fixed $(V_b, A_p)$, the ODE $\dot{\mathbf{y}} = \mathbf{L}\mathbf{y}$ is a linear reversible Metzler generator with stationary detailed-balance vector $\pi_b \propto V_{b,\mu\text{m}^3}$, $\pi_p \propto (k_{\text{on}}/k_{\text{off}}) A_p$ (or $\pi_p \propto A_p$ when lateral-only). Whenever $h L_{\max} \le 0.5$, $\mathbf{P} = \mathbf{I} + h\mathbf{L}$ is nonnegative column-stochastic with $\mathbf{P}\boldsymbol{\pi} = \boldsymbol{\pi}$ and diagonal $\ge 0.5$. Because every SSPRK(3,3) stage is a convex combination of forward-Euler steps $\mathbf{P}$, Jensen's inequality on the convex free energy $G(\mathbf{y}) = RT \sum_i \pi_i \phi(y_i/\pi_i) + \text{const}$ guarantees:
   - nonnegativity of all surface inventories ($n^{\text{surf}} \ge 0$),
   - strict positivity of all bulk inventories ($n^{\text{bulk}}_{\text{next}} \ge 0.5\, n^{\text{bulk}} > 0$),
   - exact discrete free-energy monotonicity $\Delta H_{s,\text{step}} = -\Delta G_{s,\text{step}} \ge 0$.
3. **Zero silent clamping:** Passive heat books $\Delta H_{s,\text{step}} = -\Delta G_{s,\text{step}}$ directly into `vse_dissipated_energy_pJ` (`HEAT_FIELDS`) with a fail-closed rounding guard $\Delta H_{s,\text{step}} \ge -10^{-12}\,\text{pJ}$ (`PASSIVE_HEAT_TOL_PJ`, matching `species_reactions.py`).
4. **Equal-and-opposite flux assembly and `TwoSum` ledgers:** Integrated half-step fluxes $\Delta Q^{\text{bind}}_{s,p}$ and $\Delta Q^{\text{lat}}_{s,e}$ are assembled once and scattered with opposite signs onto bulk and surface increments. Ledgers close on every accepted row:
   - `@3`'s `local` and `outside` ledgers close with `vse_bulk_to_surface_cell_fmol` and `vse_bulk_to_surface_outside_fmol`;
   - `@3`'s global `total` ledger folds `vse_surface_increment_fmol` via Knuth `TwoSum` (`add_total_term`);
   - `@3`'s `energy` ledger closes with $\Delta G^{\text{surf}}(t) + \sum_s H_s(t)$;
   - Own ledgers `volume_surface_material` (per species) and `volume_surface_moiety` (per declared moiety) verify $\sum_p \Delta n^{\text{surf}}_{s,p} - \sum_b \Delta n^{\text{bulk}\to\text{surf}}_{s,b} = 0$ via `TwoSum`.
5. **Idle preservation:** If all rates are zero ($L_{\max} == 0$) or no step increment is nonzero, the half-step selects the exact start state bit-for-bit.

## 5. Exports, Pure-Host 3-D Mesh Bridge, and Composition Boundaries

- **Readouts:** Every observation retains `vse_surface_amount_fmol`, `vse_surface_density_fmol_per_um2`, `vse_patch_area_um2`, `vse_patch_bulk_volume_um3`, `vse_binding_flux_fmol_per_um2_s`, `vse_lateral_flux_fmol_per_s`, `vse_binding_dissipation_rate_pJ_per_s`, `vse_lateral_dissipation_rate_pJ_per_s`, and combined bulk+surface `vse_moiety_total_fmol`.
- **Pure-host bridge (`src/cells/records/volume_surface_replay.py`):** Zero-JAX module converting 3-D triangulated meshes into FR-69 patch/edge graphs (smooth Meyer et al. 2003 dual areas $A_v$, enclosed signed volume $V$, and nonnegative cotangent weights $w_{ij} = \frac{1}{2}(\cot\alpha_{ij} + \cot\beta_{ij})$, failing closed on non-Delaunay negative edge weights, non-manifold/flipped edges, non-manifold pinched vertices via a single-cycle interior / single-fan boundary vertex-umbrella check in both `triangulated_mesh_patch_graph` and `mesh_graph_from_membrane_surface`, and unknown species keys in `to_operator_blocks(..., initial_amounts_fmol=...)`) and exporting checked Spatial Replay v2 `@3` packages using `sheet_geometry@1`, `surface_quantity@1`, and `entity_quantity@1` with zero contract bump, authentic `spatial_replay.engine_source()` provenance and UTC timestamps, and integer categorical track support (`uint8`/`int32`/`uint32`, `categories`, discrete `hold`/`sample_only` interpolation).
- **Fail-closed refusals:** Non-CPU backend (GPU), non-float64 precision, `projective` / `fine_windows` / `energy_check` (X2), negative or non-finite areas/volumes/rates/distances/conductances/initial amounts, subnormal (`< 2^-1022`) step inputs or unrepresentable subnormal/overflowing transfers, unknown or missing species keys in `initial_amounts_fmol`, one-sided nonzero $(k_{\text{on}}, k_{\text{off}})$, negative cotangent weights, non-manifold edges or pinched vertices, self-loop or duplicate edges, reservoir bulk nodes, charged or `@3`-permeant species, step sizes violating $\Delta t\, L_{\max} \le 1$, and incompatible composite partners (`scheduled_cell_replacement@1/@2`, `liquid_routing@1`, `continuum_field_exchange@1`, `neutral_arrival_labels@1`, and all volume/mask changers via `CONFLICTS_VIEW`, recorded in `validation/tissue/composition_matrix.py`).
- **D148 static-absence contract:** Omitting `cells.operator.volume_surface_exchange@1` leaves every existing `resolved_pump_composite@1` and `resolved_pump_tissue@3` JAXPR, layout, and numerical output strictly identical (0 ULP).

## Standing Record

`cells.operator.volume_surface_exchange@1` holds standing `landed` in `docs/library/standing.json` for its v1 CPU FP64 fixed-geometry neutral-species scope (completed 2-round independent non-builder reviews and full Lane B `src/` gates in D529 `c664e640c`, D532 `f96678d8d`, and D534 `b580f46fe` covering pinched-vertex manifold refusal, strict species-key validation, authentic replay provenance/categorical tracks, and `frexp`/`ldexp` FTZ-safe 0-ULP SSP extreme-scale hardening; leaves out GPU execution, charged electrostatics, dynamic volume/area coupling, non-Delaunay negative-conductance meshes, and pre-registered biological comparisons).
