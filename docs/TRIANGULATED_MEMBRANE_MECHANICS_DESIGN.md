# Triangulated Membrane Mechanics (M1): Design Note

Design note (D142) for `cells.model.triangulated_membrane_mechanics@1`, its companion read-only morphometrics and discrepancy observer (`membrane_morphometrics@1`), and its pure-host Spatial Replay v2 exporter (`cells.records.membrane_replay`).

## 1. Scope and Purpose

This milestone adds Cells' first deterministic, conserved-ledger 3-D curved-membrane mechanics model family — the 3-D sibling of MG1's 2-D `cells.model.apical_vertex_mechanics@1` (`src/cells/laws/mechanics/vertex_mechanics.py`, `src/cells/models/apical_vertex.py`) — advancing MG5–MG6 (`docs/MORPHOGENESIS_PLAN.md`) and M6 3-D geometry (`docs/ROADMAP.md`) while keeping every existing qualified model (`cells.model.resolved_pump_tissue@3`, `cells.model.resolved_pump_composite@1`, `cells.model.assembly_lineages@2`, `cells.model.apical_vertex_mechanics@1`) strictly untouched (0-ULP D148 invariance).

- **Engine model:** `cells.model.triangulated_membrane_mechanics@1` (standalone `family` in `src/cells/registry/model_table.py`).
- **Execution scope (M1):** CPU FP64 only (`backend == "cpu"`, `precision == "float64"`, `solver in ("rk4", "euler")`). Requests for `backend == "gpu"` fail closed with `ConfigError`.
- **Units:** Reduced units (matching `cells.model.apical_vertex_mechanics@1`: lengths $L$, energies $E$, friction $\eta$ with time scale $\eta L^2 / E$). Physical-unit calibration and coupling to compartmental transport/bioelectricity are deferred to later milestones.
- **Topology:** Fixed triangulated surface topology (no edge flips, fission, fusion, or pore nucleation in M1). Two surface boundary modes are supported:
  1. `"closed"`: closed orientable triangulated 2-manifold (e.g., genus-0 spheres/vesicles with $\chi = 2$ or genus-1 tori with $\chi = 0$).
  2. `"periodic_planar"`: periodic rectangular planar sheet of periods $(L_x, L_y)$ in $x, y$ with free displacement in $z$ (topologically a flat 2-torus with $\chi = 0$).

## 2. Discrete Differential Geometry and Energy Functional

All geometry and energy kernels live in `src/cells/laws/mechanics/membrane_surface.py` as pure NumPy/JAX FP64 functions over padded static-shape topology arrays (`vertex_active [V]`, `faces [F, 3]`, `face_image [F, 3, 2]`, `face_active [F]`, `edges [E, 2]`, `edge_image [E, 2]`, `edge_active [E]`), so a single compiled kernel serves any mesh up to its declared capacities.

### 2.1 Unwrapped Triangles, Mixed Areas, and Curvatures (Meyer et al. 2003)

For each active triangle $f = (v_0, v_1, v_2)$ with integer periodic image offsets $\mathbf{m}_{f,k} \in \mathbb{Z}^2$ (identically zero for `"closed"` surfaces), the unwrapped corners are

$$\mathbf{p}_{f,k} = \mathbf{x}_{v_k} + (m_{f,k,0} L_x,\; m_{f,k,1} L_y,\; 0), \qquad k \in \{0, 1, 2\}.$$

With edge vectors $\mathbf{e}_{01} = \mathbf{p}_1 - \mathbf{p}_0$, $\mathbf{e}_{12} = \mathbf{p}_2 - \mathbf{p}_1$, $\mathbf{e}_{20} = \mathbf{p}_0 - \mathbf{p}_2$, face cross product $\mathbf{c}_f = \mathbf{e}_{01} \times (-\mathbf{e}_{20})$, face area $A_f = \frac{1}{2}\|\mathbf{c}_f\|$, and outward unit normal $\hat{\mathbf{n}}_f = \mathbf{c}_f / (2 A_f)$:

- **Interior angles and cotangents:** At corner $k$ with outgoing edge vectors $(\mathbf{u}_k, \mathbf{v}_k)$ and dot product $d_k = \mathbf{u}_k \cdot \mathbf{v}_k$:
  $$\theta_{f,k} = \operatorname{atan2}(2 A_f, d_k) \in (0, \pi), \qquad \cot\theta_{f,k} = \frac{d_k}{2 A_f}.$$
- **Smooth $C^2$ mixed Voronoi / barycentric dual vertex area (Meyer et al. 2003, smoothed across $90^\circ$):**
  - Let $\cos\theta_{f,k} = d_k / (l_{k,1} l_{k,2})$ and define the quintic $C^2$ smoothstep $s_k = \sigma\big((\delta - \cos\theta_{f,k}) / \delta\big)$ with $\sigma(u) = u^3(10 - 15 u + 6 u^2)$ clamped to $[0, 1]$ on the acute band $\cos\theta_{f,k} \in [0, \delta]$ ($\delta = 0.05$, corresponding to $\theta_{f,k} \in [87.13^\circ, 90^\circ]$).
  - Setting $w_{\text{obt}} = 1 - (1 - s_0)(1 - s_1)(1 - s_2)$ and the division-free symmetric partition $\tilde{s}_k = s_k\big(1 - \frac{1}{2}(s_{k+1} + s_{k+2}) + \frac{1}{3} s_{k+1} s_{k+2}\big)$ ($\sum_k \tilde{s}_k = w_{\text{obt}}$), each corner receives
    $$A_{f,k} = (1 - w_{\text{obt}})\,\text{vor}_{f,k} + \frac{A_f}{4}(w_{\text{obt}} + \tilde{s}_k),$$
    where $\text{vor}_{f,k} = \frac{1}{8}(l_a^2 \cot\theta_b + l_b^2 \cot\theta_a)$.
  - This is bitwise identical to exact Meyer Voronoi whenever $\cos\theta_{f,k} \ge \delta$ for all three corners, bitwise identical to exact Meyer obtuse areas $(A_f/2, A_f/4, A_f/4)$ for obtuse triangles outside the band, strictly positive for all non-degenerate triangles, preserves exact partition of unity $\sum_{v\text{ active}} A_v = \sum_{f\text{ active}} A_f = A_{\text{total}}$, and eliminates the $C^0$ force jump at $90^\circ$ so energy-balance closure holds cleanly under $\Delta t \to 0$.
  - Because $\text{vor}_{f,k} = A_f/2$ (or $A_f/4$) already at $\cos\theta_{f,k} = 0$, the transition second derivative scales as $O(1/\delta)$ and is included directly in the explicit step-rate bound $\rho$ whenever any face corner enters $\cos\theta_{f,k} \in (0, \delta)$. The exact same smooth formula is mirrored in `src/cells/analysis/membrane_morphometrics.py`.
- **Cotangent-Laplacian mean curvature vector and signed mean curvature:**
  $$\mathbf{K}_v = \frac{1}{2 A_v} \sum_{f\ni v} \Big[\cot\theta_{f,j}(\mathbf{p}_v - \mathbf{p}_k) + \cot\theta_{f,k}(\mathbf{p}_v - \mathbf{p}_j)\Big], \qquad 2 H_v = \mathbf{K}_v \cdot \hat{\mathbf{n}}_v,$$
  where $\hat{\mathbf{n}}_v = \mathbf{N}_v / \|\mathbf{N}_v\|$ is the normalized area-weighted outward vertex normal $\mathbf{N}_v = \sum_{f\ni v} A_f \hat{\mathbf{n}}_f$. Projecting onto $\hat{\mathbf{n}}_v$ gives signed curvature ($H = +1/R$ on an outward-oriented sphere of radius $R$), vanishes identically on any flat plane, and avoids any $\sqrt{0}$ gradient singularity when $H_v = 0$.
- **Exact angle-deficit Gaussian curvature (discrete Gauss–Bonnet):**
  $$\Theta_v = K_v A_v = 2\pi - \sum_{f\ni v} \theta_{f,v}, \qquad K_v = \frac{\Theta_v}{A_v}, \qquad \sum_{v\text{ active}} \Theta_v = 2\pi \chi.$$
- **Enclosed signed volume (`"closed"` only):** Subtracting the active-vertex centroid $\bar{\mathbf{x}}$ for floating-point translation invariance,
  $$V = \frac{1}{6}\sum_{f\text{ active}} (\mathbf{p}_{f,0}-\bar{\mathbf{x}})\cdot\big((\mathbf{p}_{f,1}-\bar{\mathbf{x}})\times(\mathbf{p}_{f,2}-\bar{\mathbf{x}})\big) > 0.$$

### 2.2 Total Energy

$$E(\mathbf{x}; \theta) = E_{\text{bend}} + E_{\text{area}} + E_{\text{vol}},$$

with:
- **Helfrich bending energy** (per-vertex $\kappa_v \ge 0$, $\bar\kappa_v \in \mathbb{R}$, $C_{0,v} \in \mathbb{R}$):
  $$E_{\text{bend}} = \sum_{v\text{ active}} \left[\frac{\kappa_v}{2}(2 H_v - C_{0,v})^2 A_v + \bar\kappa_v \Theta_v\right].$$
- **Global area-stretch elasticity** ($K_A \ge 0$, $A_0 > 0$):
  $$E_{\text{area}} = \frac{K_A}{2 A_0}(A - A_0)^2.$$
- **Global volume / pressure coupling** (`"closed"` only; refused if nonzero on `"periodic_planar"`):
  $$E_{\text{vol}} = -\Delta P\, V + \frac{K_V}{2 V_0}(V - V_0)^2, \qquad K_V \ge 0,\; V_0 > 0.$$

## 3. Overdamped Dynamics, Conserved Ledgers, and Domain Guards

Conservative forces $\mathbf{F}_v = -\nabla_{\mathbf{x}_v} E$ are computed by reverse-mode automatic differentiation (`jax.grad`), zeroed on inactive padded vertices. Each active vertex obeys overdamped relaxation with constant positive vertex friction $\eta_v > 0$:

$$\eta_v \frac{d\mathbf{x}_v}{dt} = \mathbf{F}_v, \qquad \frac{d D_v}{dt} = \frac{\|\mathbf{F}_v\|^2}{\eta_v} \ge 0.$$

### 3.1 Conserved Energy, Control-Work, and Momentum Ledgers

Scheduled `parameter_controls` are right-continuous overrides starting at $t = 0$. When a control changes at the start of a step, the exact control work $W_{\text{ctrl}} \mathrel{+}= E(\mathbf{x}; \theta_{\text{new}}) - E(\mathbf{x}; \theta_{\text{old}})$ is booked. Every accepted row and checkpoint satisfies:

1. **Energy–dissipation–work closure:**
   $$\big|E(\mathbf{x}; \theta) + \sum_v D_v - W_{\text{ctrl}} - E(\mathbf{x}_0; \theta_0)\big| \le A_{\text{step}} + (512 + 2.5\,\text{steps})\,\varepsilon_{\text{mach}}\,S,$$
   where $A_{\text{step}}$ accumulates $\Delta t\,\rho_{\max}\,\Delta D$ per step using the explicit step-rate bound $\rho$.
2. **Translation-invariance momentum conservation:** Because $E$ is translation-invariant in $\mathbb{R}^3$, $\sum_v \mathbf{F}_v = \mathbf{0}$ and $\sum_v \eta_v \mathbf{x}_v = \sum_v \eta_v \mathbf{x}_{v,0}$ holds to rounding across all three coordinates.
3. **Discrete Gauss–Bonnet conservation:** $\sum_{v\text{ active}} \Theta_v = 2\pi\chi$ holds at every accepted row.

### 3.2 Fail-Closed Domain Checks and Step Bound

Every trial and accepted state is validated without repair; violations refuse the step (returning the prior state and raising `NumericalError` in the runner):
- All state entries finite; inactive padding strictly zero.
- Every active edge length $l_e \ge l_{\text{floor}} > 0$.
- Every active triangle area $A_f > 0$, mixed vertex area $A_v > 0$, and interior corner angle $\theta_{f,k} \in [\theta_{\text{floor}}, \pi - \theta_{\text{floor}}]$ (bounding both degenerate slivers and extreme obtuseness).
- Every active vertex normal $\|\mathbf{N}_v\| > 0$ and satisfies the normal-conditioning floor $\|\mathbf{N}_v\| \ge 10^{-8} \sum_{f\ni v} A_f$ (`NORMAL_CONDITION_FLOOR = 1e-8`), failing closed before floating-point cancellation across folded opposing faces destroys the unit normal direction $\hat{\mathbf{n}}_v$.
- For `"closed"` manifolds: enclosed volume $V > 0$.
- Explicit step-rate bound $\Delta t \cdot \rho_{\max} \le B_{\text{solver}}$ ($B_{\text{euler}} = 1$, $B_{\text{rk4}} = 2$), where $\rho(\mathbf{x}, \theta)$ bounds the effective stiffness rate $\lambda_{\max}(\eta^{-1} H)$ by scattering:
  - the unified Term I Gauss–Newton bending square $\frac{\kappa_v}{4 A_v}(d\mathbf{k}_v\cdot\hat{\mathbf{n}}_v - 4 H_v\,dA_v + (\mathbf{k}_{\perp,v}\cdot d\mathbf{N}_v)/\|\mathbf{N}_v\|)^2$ via exact closed-form Meyer–Voronoi and $C^2$ blend area-gradient norms $\|\nabla_{\mathbf{p}_m} A_{f,k}\|$, exact 1-norm $\|d\mathbf{k}_v\|$, and exact 1-norm $\|d\mathbf{N}_v\| \le \sum_{e\ni v} l_e$;
  - exact Loewner-order Term II normal-derivative bending Hessians ($d\hat{\mathbf{n}}_v$ and $d^2\hat{\mathbf{n}}_v$, scaling up to $\|\mathbf{k}_v\| / \|\mathbf{N}_v\|^2$ and $1/\|\mathbf{N}_v\|$, vanishing smoothly when $\mathbf{k}_{\perp,v} = \mathbf{0}$ on flat sheets and bounding folded/creased vertices where $\|\mathbf{N}_v\|$ nearly cancels);
  - acute Meyer–Voronoi $O(\text{aspect}^2 / \sin\theta)$ and smooth-Meyer $O(1/\delta)$ band second derivatives in Term III plus obtuse $l_{\max}^3 / (2 A_f)^2$ curvature derivatives in Term IIc;
  - per-face $1/\sin\theta$ non-uniform Gaussian angle-deficit Hessians;
  - global area tension and closed-surface volume/pressure stiffness
  onto incident vertices before dividing by local $\eta_v$.
- Discrete energy monotonicity within rounding: $E(\mathbf{x}_{\text{next}}; \theta) \le E(\mathbf{x}; \theta) + 64\,\varepsilon_{\text{mach}}\,M$.

## 4. Pure-Host Read-Only Morphometrics Observer and Spatial Replay Exporter

- **`src/cells/analysis/membrane_morphometrics.py` (`membrane_morphometrics@1`):** Pure NumPy/SciPy (zero JAX imports), strictly read-only, never feeding forces into forward runs. Computes discrete $(H_v, K_v, \Theta_v, A_v)$, total area, enclosed/reduced volume, Euler characteristic, Gauss–Bonnet residual, low-order generalized Laplace–Beltrami eigenvalues ($L\phi = \lambda M\phi$), per-vertex $E_{\text{data}}/E_{\text{bend}}$ discrepancy localization with 1-ring coherence regularization and physical force-balance residual $\|\nabla_{\mathbf{x}_v} E_{\text{phys}}\|$, and a $(\kappa, \xi)$ identifiability/degeneracy scanner reporting corridor fraction and Jacobian condition number.
- **`src/cells/records/membrane_replay.py`:** Pure-host zero-JAX exporter writing checked Spatial Replay v2 `@3` (`schema_version = "3.0.0"`) packages using the existing `sheet_geometry@1`, `surface_quantity@1`, and `entity_quantity@1` capabilities with zero contract changes. Uses authentic engine source provenance (`spatial_replay.engine_source()` + real Git revision and clean/dirty state; never fabricates `engine: false` / `"m1"` / `clean: true`), real UTC creation timestamps (`datetime.now(timezone.utc)` by default), fail-closed unit calibration (requiring explicit positive `length_scale` and `time_scale_s` conversions to emit physical `length_unit` / `s` runs, or explicit opt-in `allow_uncalibrated_schematic=True` with `origin.kind = "illustrative"` and a `context_only: true` `detail.rendering_representation` entry), and preserves integer categorical tracks (`uint8`/`int32`/`uint32`, `categories`, `"hold"`/`"sample_only"` interpolation) without casting to float.

## 5. Verification Plan and Non-Goal / License Boundaries

- **Independent mathematical references (`validation/membrane/helfrich_benchmarks.py`, D308/D430/D454):**
  1. Closed-form sphere Helfrich energy $8\pi\kappa(1 - C_0 R/2)^2 + 4\pi\bar\kappa$ and Laplace pressure radius.
  2. Closed-form Clifford/Willmore torus Helfrich energy $E_{\text{bend}} = 2\kappa W = 4\pi^2\kappa$ (Willmore energy $W = \int H^2\,dA = 2\pi^2$) at $R/r = \sqrt{2}$ and relaxation from $R/r \neq \sqrt{2}$.
  3. Exact discrete Gauss–Bonnet $\sum \Theta_v = 2\pi\chi$ across sphere ($\chi=2$), torus ($\chi=0$), and periodic planar sheet ($\chi=0$).
  4. Periodic planar sheet small-amplitude relaxation dispersion $\omega(q) = \kappa q^4 / \eta_{\text{surf}}$.
  5. Independent SciPy axisymmetric variational/quadrature equilibrium reference for closed prolate and oblate/discoid Helfrich shapes (zero shared mesh code).
  6. Synthetic localized spontaneous-curvature inclusion benchmark verifying $E_{\text{data}}/E_{\text{bend}}$ and force-residual localization plus $(\kappa, \xi)$ degeneracy reporting.
- **Explicit non-goals & copyleft boundaries (`AGENTS.md`):**
  - No code or runtime dependency from `FreeDTS` (GPL-2.0), `Mosaic` (GPL-2.0), `TriMem` (GPL-3.0), or `TS2CG` (GPL-3.0) appears anywhere in `src/cells/` or M1.
  - Optional out-of-process FreeDTS v2.1+ cross-checks and empirical OpenOrganelle mitochondrial / Zenodo `10.5281/zenodo.22080411` mesh benchmarks are deferred to M2 under `validation/`.
  - No cryo-ET segmentation GUI, no Martini MD backmapping, no Metropolis Monte Carlo edge-flipping, and no unverified parameter inversion claims.

## 6. Standing Record

`cells.model.triangulated_membrane_mechanics@1` holds standing `landed` in `docs/library/standing.json` for its M1 CPU FP64 fixed-topology scope (completed 3-round independent non-builder review and full Lane B `src/` gate in D526 `2f11675cc`, plus folded-normal/Meyer–Voronoi exact Loewner stiffness bounds, `NORMAL_CONDITION_FLOOR = 1e-8`, authentic replay provenance/unit calibration, and categorical tracks after 2-round independent review and full Lane B `src/` gate in D534 `e67424344`; leaves out GPU execution, dynamic edge flips, topology changes, stochastic undulations, transport/bioelectric coupling, and pre-registered biological comparisons).
