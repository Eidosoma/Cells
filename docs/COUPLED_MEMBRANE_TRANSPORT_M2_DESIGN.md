# Coupled Moving Triangulated Membrane + Volume–Surface Exchange (M2): Design Note

Design note (D142) for `cells.model.coupled_membrane_transport@1`, its pure coupled mechanics/transport laws (`src/cells/laws/mechanics/coupled_membrane_surface.py`), and its pure-host Spatial Replay v2 exporter (`src/cells/records/coupled_membrane_replay.py`).

## 1. Scope and Purpose

This milestone delivers Cells' first variationally coupled moving 3-D triangulated membrane and conservative bulk–surface transport model family (`cells.model.coupled_membrane_transport@1`), unifying M1 triangulated Helfrich membrane mechanics (`cells.model.triangulated_membrane_mechanics@1`, D526/D534) and FR-69 conservative volume–surface exchange (`cells.operator.volume_surface_exchange@1`, D529/D532/D534) under a single exact total free energy and conserved energy/material/moiety/momentum ledger while preserving **0-ULP D148 invariance** on every existing qualified or landed model (zero edits to `triangulated_membrane.py`, `membrane_surface.py`, `volume_surface_exchange.py`, `surface_pump_v3.py`, or `pump_composite.py`).

- **Engine model:** `cells.model.coupled_membrane_transport@1` (standalone `family` in `src/cells/registry/model_table.py`).
- **Execution scope (M2):** CPU FP64 only (`backend == "cpu"`, `precision == "float64"`, `solver in ("rk4", "euler")` inside Strang-split SSPRK(3,3) transport half-steps). Requests for `backend == "gpu"` or attached modes (`energy_check`, `projective`, `fine_windows`) fail closed with `ConfigError`.
- **Unified physical units (zero unit ambiguity):**
  - Length: $\mu\text{m}$; Area: $\mu\text{m}^2$; Volume: $\mu\text{m}^3$; Time: $\text{s}$; Temperature: $T > 0\;\text{K}$.
  - Material amounts: $\text{fmol}$; Bulk concentration $c_s = n_{s,b}/V$ in $\text{fmol}/\mu\text{m}^3$ ($1\;\text{fmol}/\mu\text{m}^3 = 1000\;\text{mM}$); Areal surface density $\sigma_{s,v} = n_{s,v}/A_v(\mathbf{x})$ in $\text{fmol}/\mu\text{m}^2$.
  - Energy, work, and dissipation: $\text{pJ}$; Gas constant $R = 8.31446261815324 \times 10^{-3}\;\text{pJ}/(\text{fmol}\cdot\text{K})$ (matching `1e-3 * cells.laws.electrochemistry.R`), so $RT \approx 2.57748\;\text{pJ}/\text{fmol}$ at $310\;\text{K}$.
  - Mechanical moduli: $\kappa_v \ge 0$ and $\bar\kappa_v$ in $\text{pJ}$, $C_{0,v}$ in $\mu\text{m}^{-1}$, $K_A \ge 0$ in $\text{pJ}/\mu\text{m}^2$, $K_V \ge 0$ and $\Delta P$ in $\text{pJ}/\mu\text{m}^3$ ($1\;\text{pJ}/\mu\text{m}^3 = 1\;\text{MPa}$), vertex friction $\eta_v > 0$ in $\text{pJ}\cdot\text{s}/\mu\text{m}^2$.
  - Transport kinetics: $k_{\text{on},s} \ge 0$ in $\mu\text{m}/\text{s}$, $k_{\text{off},s} \ge 0$ in $\text{s}^{-1}$ (either both $> 0$ for reversible passive binding or both $= 0$ for lateral-only transport), dimensionless per-vertex kinetic scale $m_v \ge 0$ (uniform $K_{\text{eq},s} = k_{\text{on},s}/k_{\text{off},s}$ across all vertices for exact Wegscheider closure), lateral diffusivity $D_{\text{lat},s} \ge 0$ in $\mu\text{m}^2/\text{s}$.
- **Boundary modes (fixed orientable 2-manifold topology):**
  1. `"closed"`: closed, connected, outward-oriented 2-manifold whose dynamic enclosed volume $V(\mathbf{x}) > 0$ IS the finite bulk compartment (`bulk_volume_um3` must be `null`). Both 3-D van 't Hoff osmotic pressure and 2-D ideal surface pressure couple variationally to vertex positions.
  2. `"periodic_planar"`: periodic rectangular sheet with periods $(L_x, L_y)$ in $(x, y)$ and free $z$ ($\chi = 0$, $K_V = \Delta P = 0$, $V_0 = \text{null}$). Either declares a constant finite `bulk_volume_um3` $> 0$ (bulk exchange against a fixed slab + surface-pressure mechanics) or `bulk_volume_um3 = null` (pure surface-only lateral transport + surface-pressure mechanics; nonzero $k_{\text{on}}$, bulk amounts, or `binding_scale` are refused fail-closed).

## 2. Exact Variational Coupled Total Free Energy

With reference concentrations $c_0 = 1\;\text{fmol}/\mu\text{m}^3$ and $c_0^{\text{surf}} = 1\;\text{fmol}/\mu\text{m}^2$, the total free energy is:

$$\mathcal{F}(\mathbf{x}, \mathbf{n}; \theta) = E_{\text{mech}}(\mathbf{x}; \theta) + G_{\text{chem}}(\mathbf{n}, \mathbf{x}),$$

where $E_{\text{mech}}(\mathbf{x}; \theta)$ is evaluated read-only via `cells.laws.mechanics.membrane_surface.energy_terms_from_geometry` (smooth $C^2$ Meyer–Voronoi dual areas $A_v(\mathbf{x})$, cotangent mean curvature $2H_v$, exact Gauss–Bonnet angle deficits $\Theta_v$, global area stretch, and closed-manifold volume/pressure), and

$$G_{\text{chem}}(\mathbf{n}, \mathbf{x}) = RT \sum_{s=0}^{S-1} \left[ \mathbb{I}_{\text{has\_bulk}}\, n_{s,b}\!\left(\ln\frac{n_{s,b}}{V} - 1\right) + \sum_{v \in \text{active}} n_{s,v}\!\left(\frac{\mu_{s,\text{surf}}^\circ}{RT} + \ln\frac{n_{s,v}}{A_v(\mathbf{x})} - 1\right) \right],$$

with $0 \ln 0 \equiv 0$ and detailed-balance standard potential $\mu_{s,\text{surf}}^\circ / RT = \ln(k_{\text{off},s}/k_{\text{on},s})$ when $k_{\text{on},s} > 0$ (and $0$ when $k_{\text{on},s} = k_{\text{off},s} = 0$).

### 2.1 Smooth NaN-Free Variational Forces and Translation Invariance

Splitting $G_{\text{chem}}(\mathbf{n}, \mathbf{x}) = G_{\text{chem}}^{\text{const}}(\mathbf{n}) + G_{\text{chem}}^{\text{geom}}(\mathbf{n}, \mathbf{x})$ isolates the $\mathbf{x}$-dependent part:

$$G_{\text{chem}}^{\text{geom}}(\mathbf{n}, \mathbf{x}) = -\mathbb{I}_{\text{closed}}\,RT\,N_{\text{bulk}}\,\ln V(\mathbf{x}) - RT \sum_{v \in \text{active}} N_{\text{surf},v}\,\ln A_v(\mathbf{x}),$$

where $N_{\text{bulk}} = \sum_s n_{s,b}$ and $N_{\text{surf},v} = \sum_s n_{s,v}$. Reverse-mode differentiation (`jax.grad`) of $\mathcal{F}_{\text{pos}}(\mathbf{x}; \mathbf{n}, \theta) = E_{\text{mech}}(\mathbf{x}; \theta) + G_{\text{chem}}^{\text{geom}}(\mathbf{n}, \mathbf{x})$ is smooth and 100% NaN-free even at exact $n_{s,b} = 0$ or $n_{s,v} = 0$, producing the exact coupled forces:

$$\mathbf{F}_v = -\nabla_{\mathbf{x}_v}\mathcal{F}(\mathbf{x}, \mathbf{n}; \theta) = -\nabla_{\mathbf{x}_v} E_{\text{mech}}(\mathbf{x}; \theta) + \Pi_{\text{bulk}}\,\nabla_{\mathbf{x}_v} V(\mathbf{x}) + \sum_{w \in \text{active}} \pi_w\,\nabla_{\mathbf{x}_v} A_w(\mathbf{x}),$$

with exact 3-D van 't Hoff osmotic pressure $\Pi_{\text{bulk}} = \mathbb{I}_{\text{closed}}\,RT N_{\text{bulk}} / V(\mathbf{x})$ and 2-D ideal surface pressure $\pi_w = RT N_{\text{surf},w} / A_w(\mathbf{x})$. Because $E_{\text{mech}}$, $V(\mathbf{x})$, and every $A_w(\mathbf{x})$ are strictly translation-invariant in $\mathbb{R}^3$, $\sum_v \mathbf{F}_v = \mathbf{0}$ holds identically, conserving friction-weighted center of mass $\sum_v \eta_v \mathbf{x}_v = \text{const}$ to machine rounding.

## 3. Symmetric Strang-Split Integrator, Stiffness Bounds, and Exact Conservation

Each step $(\mathbf{x}_k, \mathbf{n}_k; \theta_{\text{old}}) \to (\mathbf{x}_{k+1}, \mathbf{n}_{k+1}; \theta_{\text{new}})$ over $\Delta t$ executes:

1. **Right-continuous mechanical control work:** $W_{\text{ctrl}} \mathrel{+}= E_{\text{mech}}(\mathbf{x}_k; \theta_{\text{new}}) - E_{\text{mech}}(\mathbf{x}_k; \theta_{\text{old}})$ when controls change at the start of step $[t_k, t_{k+1}]$. Continuation states and checkpoints at $t_k$ keep the pre-event parameters and work from the step ending at $t_k$ so resumption never double-counts a jump at $t_k$, while `observe_history` evaluates the right-continuous active control at every requested observation time (including $t_k = t_{\text{end}}$) with matching mechanical/total free energy, control work, and maximum force. Both `check_values` (at scheduled event rows) and `observe_history` fail closed with `NumericalError` on any non-finite recomputed energy, control work, force, residual, or observable readout.
2. **First transport half-step ($h = \Delta t / 2$ at fixed $\mathbf{x}_k$):** Conservative SSPRK(3,3) over $(V(\mathbf{x}_k), A_v(\mathbf{x}_k), w_e(\mathbf{x}_k))$ where $w_e = \frac{1}{2}(\cot\alpha_e + \cot\beta_e) \ge 0$ is gathered in $O(E)$ from precomputed opposing face corners. Enforces IEEE-754 normal-range `frexp`/`ldexp` arithmetic, power-of-2 prescaled sums, nonnegativity $\mathbf{n} \ge 0$, unidirectional SSP bound $h \cdot L_{\max}(\mathbf{x}_k) \le 0.5$, and exact cancellation-free passive dissipation $\Delta H_{\text{chem}}^{(1)} = -\Delta G_{\text{chem}}^{(1)} \ge -10^{-12}\;\text{pJ}$ (guaranteed $\ge 0$ in exact arithmetic by detailed balance and Jensen's inequality).
3. **Mechanical step ($\Delta t$ at fixed $\mathbf{n}_k^*$):** Overdamped RK4 or Euler integration $\eta_v \dot{\mathbf{x}}_v = \mathbf{F}_v$, $\dot{D}_v = \|\mathbf{F}_v\|^2/\eta_v$, verifying at every trial and end stage:
   - `membrane_surface.domain_valid_from_geometry` (edge floor, angle floor/obtuseness, `NORMAL_CONDITION_FLOOR = 1e-8`, positive areas/volume, discrete Gauss–Bonnet $\sum_v \Theta_v = 2\pi\chi$),
   - fail-closed Delaunay cotangent positivity $w_e(\mathbf{x}) \ge -10^{-12}$ on every active edge,
   - coupled Loewner explicit stiffness bound $\Delta t \cdot \rho_{\text{coupled}} \le B_{\text{solver}}$ ($B_{\text{euler}} = 1$, $B_{\text{rk4}} = 2$),
   - monotonic coupled position potential decrease via cancellation-free $\log(1 + \Delta A / A)$ ratios.
4. **Second transport half-step ($h = \Delta t / 2$ at fixed $\mathbf{x}_{k+1}$):** Reuses end geometry $(V(\mathbf{x}_{k+1}), A_v(\mathbf{x}_{k+1}), w_e(\mathbf{x}_{k+1}))$ and books exact passive dissipation $\Delta H_{\text{chem}}^{(2)} = -\Delta G_{\text{chem}}^{(2)} \ge -10^{-12}\;\text{pJ}$.

### 3.1 Sound Coupled Loewner Stiffness Bound ($\rho_{\text{coupled}}$)

Adding the exact Loewner bound on $\nabla^2_{\mathbf{x}} G_{\text{chem}}^{\text{geom}}$ to `membrane_surface.step_rate_bound_from_geometry` gives $\rho_{\text{coupled}} = \rho_{\text{mech}} + \rho_{\text{chem}}$, where $\rho_{\text{chem}}$ bounds all four chemical–geometric Hessian blocks before dividing by local vertex friction $\eta_v$:

- Bulk osmotic rank-1 stiffness: $\mathbb{I}_{\text{closed}}\,\frac{\Pi_{\text{bulk}}}{V}\sum_{v\in\text{active}}\|\nabla_{\mathbf{x}_v} V\|^2 / \eta_v$.
- Bulk osmotic volume Hessian: $\mathbb{I}_{\text{closed}}\,2\,\Pi_{\text{bulk}}\sum_{e\ni v} l_e$ (proven $\ge 4\times$ $|\nabla^2 V|$ on any closed triangulated manifold).
- Surface pressure rank-1 stiffness: $\sum_w \frac{\pi_w}{A_w}(dA_w)^2$ bounded via weighted Cauchy–Schwarz over exact closed-form Meyer–Voronoi and $C^2$ smooth-blend corner area-gradient norms $B_{f,k,m} \ge \|\nabla_{\mathbf{p}_m} A_{f,k}\|$, scattered onto face corners before dividing by $\eta_v$.
- Surface pressure dual-area Hessian: $-\sum_w \pi_w d^2 A_w$ bounded per face by $\max(\pi_{i_0}, \pi_{i_1}, \pi_{i_2})\,(\text{vor\_d2}_f + \text{band}_f)$ (verified $\sum_{k=0}^2 \|\nabla^2 A_{f,k}\|_2 \le 0.50\,(\text{vor\_d2}_f + \text{band}_f)$ across acute, blend-band, blend+obtuse, and obtuse triangles down to $10^{-4}\;\text{rad}$).

When $N_{\text{bulk}} = 0$ and $N_{\text{surf}} = \mathbf{0}$, $\rho_{\text{chem}} \equiv 0$ identically and $\rho_{\text{coupled}} = \rho_{\text{mech}}$ bit-for-bit.

### 3.2 Conserved Global Energy and Material Ledgers

Because the two transport half-steps telescope identically in $G_{\text{chem}}$, every accepted row and checkpoint satisfies:

$$\left|\mathcal{F}(\mathbf{x}_k, \mathbf{n}_k; \theta_k) + \sum_v D_{\text{mech},v,k} + \sum_s H_{\text{chem},s,k} - W_{\text{ctrl},k} - \mathcal{F}(\mathbf{x}_0, \mathbf{n}_0; \theta_0)\right| \le A_{\text{mech},k} + (512 + 2.5\,\text{steps})\,\varepsilon_{\text{mach}}\,S_k,$$

alongside Knuth `TwoSum` compensated species material closure $\Delta n_{s,b} + \sum_v \Delta n_{s,v} = 0$, moiety conservation $\sum_s C_{s,m}(\Delta n_{s,b} + \sum_v \Delta n_{s,v}) = 0$ (with canonically sorted moiety keys/columns so JSON serialization never permutes `moiety_matrix`), strict zero cumulative totals on disabled transport routes and exact bulk-binding / per-vertex surface-route divergence reconciliation (`bulk_increment + sum_v binding_net = 0` and `surface_increment = binding_net + div(lateral_net)`), friction-weighted momentum conservation $\sum_v \eta_v \mathbf{x}_v = \text{const}$, and discrete Gauss–Bonnet $\sum_v \Theta_v = 2\pi\chi$.

## 4. Pure-Host Spatial Replay v2 Exporter

`src/cells/records/coupled_membrane_replay.py` is strictly pure-host (zero direct or transitive JAX imports; imports only stdlib, `numpy`, and `cells.records.spatial_replay*`). It writes checked Spatial Replay v2 `@3` (`schema_version = "3.0.0"`) packages in native physical units (`um`, `s`, `fmol`, `pJ`) with moving/static `sheet_geometry@1` (including periodic seam unwrapping with a categorical `source_vertex_id` per-vertex mapping back to `0..N_phys-1`, `detail.rendering_representation` disclosure, and unique-vertex `total_surface_amount_*` entity totals labeled as physical surface totals rather than conserved totals so duplicated seam vertices are never double-counted and conservation language is reserved for combined bulk+surface totals), per-vertex `surface_quantity@1` tracks (surface densities, amounts, dual areas, mean curvature, surface pressure, mechanical dissipation, plus custom continuous or integer categorical `uint8`/`int32`/`uint32` tracks), scalar `entity_quantity@1` tracks (bulk concentrations, volume, free energies, dissipations, material residuals), authentic `spatial_replay.engine_source()` provenance with live Git revision/clean status, and real UTC timestamps.

## 5. Independent Benchmarks and Non-Goal / License Boundaries

Independent mathematical and SciPy references live in `validation/membrane/coupled_membrane_benchmarks.py` (zero shared mesh/model code, zero GPL/copyleft dependencies):
1. Closed-form spherical vesicle coupled equilibrium (`scipy.optimize.brentq` root of $F_R(R^*) = 0$ with $n_b/V = (k_{\text{off}}/k_{\text{on}})(n_s/A)$) verifying $O(h^2)$ mesh convergence, equilibrium concentrations, free energy, and dissipation closure.
2. Independent SciPy `solve_ivp` (`Radau`, `rtol=1e-12, atol=1e-14`) transient coupled spherical inflation/deflation + binding ODE trajectory vs Cells moving icosphere.
3. Periodic planar sheet coupled sinusoidal undulation relaxation + multi-species lateral diffusion + moiety conservation + $O(\Delta t^2)$ Strang-splitting step refinement.
4. Fail-closed guard verification (GPU, pinched vertex, initial & mid-step non-Delaunay negative cotangent edge, folded normal below `NORMAL_CONDITION_FLOOR`, unknown/misspelled species key, excessive $\Delta t \rho_{\text{coupled}}$, excessive $h L_{\max}$) and exact `jax.hessian` coupled stiffness audit with adversarial hill-climber (`0` under-bound breaches).

Explicit non-goals in M2: no GPU execution, no dynamic edge flips or topology changes (fission/fusion/pores), no charged species/double-layer electrostatics, no stochastic thermal undulations, no copyleft simulator code (`FreeDTS`/`Mosaic`/`TriMem`/`TS2CG`), and no pre-registered biological comparison yet.

## Standing Record

`cells.model.coupled_membrane_transport@1` holds standing `landed` in `docs/library/standing.json` for its M2 CPU FP64 fixed-topology neutral-solutes scope (completed 3-round independent non-builder audit `APPROVE`, analytical/SciPy benchmarks, and full Lane B `src/` gate in D549 `8c6d23ed5`, plus canonical sorted moiety/dict snapshot reload, right-continuous event-time pressure/work/force readouts in `observe_history`, disabled/enabled checkpoint route reconciliation, and periodic seam `source_vertex_id` + unique physical surface totals in pure-host `@3` replay after independent non-builder audit `APPROVE` and full Lane B `src/` gate in D554 `f8024f04c`; physical units `um`/`s`/`fmol`/`pJ`/`K`; leaves out GPU execution, dynamic edge flips, topology changes, charged electrostatics, stochastic undulations, and pre-registered biological comparisons).
