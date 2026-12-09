# Joint Viscous Shaft Loads and Reversible Loaded Motor Kinetics (FR-78): Design Note

Date: 2026-12-07 (UTC)
Status: **Landed on `main` (`1fdcbf083`, D481; 2026-12-07)**
Models covered: `cells.model.resolved_pump_tissue@3` and `cells.model.resolved_pump_composite@1` with `cells.kind.transporter@1` (CPU execution).

---

## 1. Purpose and Generality (D144)

`FR-61` and `FR-62` (`docs/ROTARY_LOAD_DESIGN.md`, `rotary-load-v3`, D463) introduced overdamped rotors on the transporter kind's rotor axis, together with `cells.cycle.ion_rotary_step@1`. Version 1 carries two explicit boundaries:
1. **Independent scalar drag per rotor:** each rotor obeys $\gamma_m \omega_m = \tau_{u,m} + \tau_{x,m}$ independently. Forcing one shaft on a rigid multi-rotor assembly produces zero speed change on unforced neighbouring shafts, whereas hydrodynamic and rigid-body cross-coupling obeys a symmetric positive-definite (reciprocal) resistance matrix $R \boldsymbol{\omega} = \boldsymbol{\tau}_u + \boldsymbol{\tau}_x$.
2. **Single-term monomial motor kinetics:** `CycleForm.rotation` admits only `kinetics="monomial"` ($J^+ = k a S e^{-\lambda w}$), whose constant load share $\lambda$ and drive share $\zeta$ cannot capture saturable multi-step / serial reversible motor load–velocity curvature across varying drag, pH, membrane voltage, and back-driving external torque.

Both capabilities are general biophysical mechanics/kinetics mechanisms shared across multi-rotor flagellar assemblies, coupled molecular motors, and saturable rotary ion-driven enzymes. Neither hardcodes any organism, geometry, or parameter value in `src/cells`.

---

## 2. Part 1 — Joint Reciprocal Positive-Definite Viscous Load

### 2.1 Declaration Schema (Opt-In, D148 Static-Absent When Omitted)

Inside `model["transporters"]` (dict form), add an optional key `rotor_couplings`:

```json
{
  "populations": [...],
  "rotors": [...],
  "rotor_couplings": [
    {
      "id": "coupled_shafts",
      "rotors": ["rotor_0", "rotor_1", "rotor_2"],
      "resistance": {
        "per": "rad_per_s",
        "matrix": [
          [0.15, -0.005, -0.005],
          [-0.005, 0.15, -0.005],
          [-0.005, -0.005, 0.15]
        ]
      }
    }
  ]
}
```

- When `rotor_couplings` is omitted (or empty, serialized as omitted), `RotorDeclaration.couplings == ()`, `RotorEntry.coupled == False`, zero new layout fields are added, and every existing rotorless and uncoupled-rotor definition keeps its exact fingerprint, layout, state, and compiled jaxpr bit-for-bit (D148).

### 2.2 Fail-Closed Definition-Time Refusals

At parse / structure check, refuse with named reasons:
1. Empty `rotor_couplings` list (omit when unused) or malformed entry fields.
2. Group ID empty, duplicate, or colliding with any model/population/rotor ID.
3. Fewer than 2 rotors or more than `MAX_COUPLED_ROTORS = 16` rotors in a group; unknown or duplicate rotor ID; or a rotor belonging to more than one coupling group.
4. Coupled rotors with unequal `count` ($N_r$ must match across a coupled group so all shafts belong to the same ensemble of $N_r$ rigid coupled assemblies).
5. `resistance.per` not in `("rad_per_s", "Hz")` (`"Hz"` divides every entry by $2\pi$ once at parse via `overdamped_rotor.drag_per_rad`).
6. Non-square or wrong-sized matrix, non-finite entry, asymmetric matrix ($|R_{ij} - R_{ji}| > 10^{-12} \max(1, |R_{ii}|, |R_{jj}|)$), or non-positive-definite matrix (Cholesky factorization $R = L L^T$ fails or any pivot $L_{ii} \le 0$).
7. Diagonal mismatch: a coupled rotor's individual `drag` (in `rad_per_s`) differs from $R_{ii}$ by more than `1e-12` relative.
8. Non-CPU backend, `execution.projective`, or unsupported solvers (same CPU scope as FR-71/FR-72 rotors).

### 2.3 Exact Coupled Force Balance, Uniqueness, and Solver (`overdamped_rotor.solve_coupled`)

At each stage, let $R \in \mathbb{R}^{W \times W}$ be the block-diagonal symmetric positive-definite resistance matrix (each uncoupled rotor occupies a $1 \times 1$ diagonal block $\gamma_m$, and each coupled group occupies its $G \times G$ SPD block). Partition rotors dynamically into:
- **Locked / inactive** ($\mathcal{L}$): $\omega_m = 0$, $j_m = 0$.
- **Free unlocked** ($\mathcal{F}$): $\tau_{u,m} = 0 \implies (R \boldsymbol{\omega})_m = \tau_{x,m}$.
- **Turned unlocked** ($\mathcal{T}$): $\omega_m = \Theta_m j_m(w_m)$, with mechanical work per forward step (in $k_BT$)
  $$w_m = \frac{\Theta_m}{k_BT}\big((R \boldsymbol{\omega})_m - \tau_{x,m}\big).$$

Eliminating $\boldsymbol{\omega}_{\mathcal{F}}$ via the static-masked SPD Schur complement yields:
$$R_{\text{eff}} = R_{\mathcal{T}\mathcal{T}} - R_{\mathcal{T}\mathcal{F}} R_{\mathcal{F}\mathcal{F}}^{-1} R_{\mathcal{F}\mathcal{T}} \succ 0, \qquad \boldsymbol{\tau}_{x,\text{eff}} = \boldsymbol{\tau}_{x,\mathcal{T}} - R_{\mathcal{T}\mathcal{F}} R_{\mathcal{F}\mathcal{F}}^{-1} \boldsymbol{\tau}_{x,\mathcal{F}},$$
$$\tilde{R} = \frac{\operatorname{diag}(\Theta)\,R_{\text{eff}}\,\operatorname{diag}(\Theta)}{k_BT} \succ 0, \qquad \boldsymbol{w}_0 = -\frac{\Theta}{k_BT}\boldsymbol{\tau}_{x,\text{eff}}.$$

The coupled mechanical balance on $\mathcal{T}$ is:
$$\boldsymbol{F}(\boldsymbol{w}) \equiv \boldsymbol{w} - \boldsymbol{w}_0 - \tilde{R}\,\boldsymbol{j}(\boldsymbol{w}) = \mathbf{0}.$$

**Global uniqueness & convexity:** For every reversible motor kinetic law with $-\partial j_m / \partial w_m \equiv d_m(w_m) \ge 0$, the Jacobian is
$$J_F(\boldsymbol{w}) = I + \tilde{R}\,\operatorname{diag}(\boldsymbol{d}(\boldsymbol{w})),$$
which is similar to $I + \tilde{R}^{1/2} D \tilde{R}^{1/2} \succeq I$ (all eigenvalues real and $\ge 1$). Thus $\boldsymbol{F}(\boldsymbol{w}) = \mathbf{0}$ is the unique minimizer of the strictly convex potential $\Phi(\boldsymbol{w}) = \frac{1}{2}(\boldsymbol{w}-\boldsymbol{w}_0)^T \tilde{R}^{-1}(\boldsymbol{w}-\boldsymbol{w}_0) - \sum_m \int_0^{w_m} j_m(u)\,du$.

**Fixed-length JAX/NumPy solver:**
1. Initialize each active shaft $m$ at its independent 1D bracketed scalar root under diagonal drag $\tilde{R}_{mm}$ (always finite and inside the exponential domain).
2. Run `COUPLED_NEWTON_STEPS = 24` damped Newton iterations in `fori_loop`: solve $(I + \tilde{R} D)\Delta \boldsymbol{w} = -\boldsymbol{F}(\boldsymbol{w})$, cap $\max_m |\Delta w_m| \le 4.0$, and take the largest step $\alpha \in \{1, 1/2, 1/4, 1/8, 1/16\}$ reducing $\|\boldsymbol{F}\|_2$.
3. Fail closed (`coupled_root_admitted`): admit a stage only if all $\boldsymbol{w}, \boldsymbol{j}, \boldsymbol{j}^+, \boldsymbol{j}^-$ are finite, all exponential argument parts stay within `ARGUMENT_BOUND`, and for every active shaft $m$:
   $$|F_m(\boldsymbol{w})| \le u \cdot C_{\text{coupled}} \cdot \big(|w_m| + |w_{0,m}| + (\tilde{R}(|j| + j^+ + j^-))_m\big) + 10^{-12} \max(1, |w_m|)$$
   (tight machine-precision residual check; unconverged stages are refused via stage validity).

### 2.4 Coupled Implicit Derivatives (`stage_term` and `material_term`)

Differentiating $\boldsymbol{w} = \boldsymbol{w}_0 + \tilde{R}\,\boldsymbol{j}(\boldsymbol{w}, \psi, \ln \boldsymbol{c})$ gives:
$$(I + D\,\tilde{R})\,\frac{\partial \boldsymbol{j}}{\partial z} = \frac{\partial \boldsymbol{j}}{\partial z}\bigg|_{w}.$$
For any patch/species sensitivity $z$, solving $(I + D \tilde{R}) Y = B$ (with $B$ the unloaded partial derivatives, matching each shaft's host patch for $\psi$ and each moved row's node for $\ln c$) gives the exact coupled charge and material slopes for `ARS(2,2,2)`, `N2`, and buffered proton closures (`FR-71`). When $R$ is diagonal, $(I + D \tilde{R})^{-1} = \operatorname{diag}(1/f'_m)$ identically.

### 2.5 Strictly Nonnegative Viscous Dissipation and Group Energy Ledger

For a coupled SPD matrix $R = L L^T$ (lower-triangular Cholesky factor $L$ stored in layout):
- Per-rotor viscous torque: $\boldsymbol{\tau}_{\text{drag}} = R \boldsymbol{\omega}$.
- Per-rotor motor torque: $\tau_{u,m} = (R \boldsymbol{\omega})_m - \tau_{x,m}$ on turned unlocked rotors ($0$ on free/locked).
- Per-rotor external work rate: $P_{\text{ext}, m} = 10^{-9} N_r\,\tau_{x,m}\,\omega_m$ (external torque ONLY in external work).
- Per-rotor motor work rate: $P_{\text{pop}, m} = 10^{-3} R T\,J_m\,w_m = 10^{-9} N_r\,\tau_{u,m}\,\omega_m$.
- Per-rotor Cholesky-mode drag heat rate:
  $$\boldsymbol{z} = L^T \boldsymbol{\omega}, \qquad q_{\text{drag}, m} = 10^{-9} N_r\,z_m^2 \ge 0.$$

**Why Cholesky-mode dissipation:** With negative off-diagonal cross-coupling ($R_{ij} < 0$), a slowly rotating shaft dragged by fast neighbours can have $\omega_m (R\boldsymbol{\omega})_m < 0$ individually even though total fluid dissipation $\boldsymbol{\omega}^T R \boldsymbol{\omega} > 0$. Using $q_{\text{drag}, m} = 10^{-9} N_r (L^T \boldsymbol{\omega})_m^2$:
1. Every entry of `rotor_dissipated_energy_pJ` is strictly $\ge 0$ at every stage and under `cells.heat.trapezoid_nonnegative@1` (FR-72), requiring zero new `STATE_AXES`.
2. Over each coupled group $g$, $\sum_{m \in g} q_{\text{drag}, m} = 10^{-9} N_r \|L_g^T \boldsymbol{\omega}_g\|_2^2 = 10^{-9} N_r \boldsymbol{\omega}_g^T R_g \boldsymbol{\omega}_g = \sum_{m \in g} (P_{\text{pop}, m} + P_{\text{ext}, m})$ holds to machine precision (`~1e-16` relative).
3. For uncoupled rotors ($L = \operatorname{diag}(\sqrt{\gamma})$), $q_{\text{drag}, m} = 10^{-9} N_r \gamma_m \omega_m^2$ identically.
4. When `rotor_couplings` is declared, the `rotor_energy` ledger and its running scale aggregate over each coupled group $g$ (while singleton uncoupled rotors stay checked individually), and `rotor_turns` remains checked per rotor individually.

**Reporting and interpretation boundary (group-total viscous heat):** Because the lower-triangular Cholesky factorization $R_g = L_g L_g^T$ depends on rotor ordering (an algebraic triangular decomposition of the positive-definite quadratic form $\boldsymbol{\omega}_g^T R_g \boldsymbol{\omega}_g$, not a spatial fluid-volume partition), individual entries $q_{\text{drag}, m} = 10^{-9} N_r (L_g^T \boldsymbol{\omega}_g)_m^2$ inside a coupled group represent nonnegative Cholesky-mode allocations rather than uniquely localized viscous heat production at each shaft. Consumers and analyses of coupled rotor groups **must report group-total viscous dissipation** $\sum_{m \in g} Q_{\text{drag}, m}$ (which is ordering-invariant and equals $\int 10^{-9} N_r \boldsymbol{\omega}_g^T R_g \boldsymbol{\omega}_g\,dt$); per-shaft mechanical work ($W_{\text{pop}, m}$, $W_{\text{ext}, m}$) and angular velocity ($\omega_m$) remain individually defined per shaft.

---

## 3. Part 2 — Reversible Loaded Motor Kinetic Interface and `cells.cycle.ion_rotary_serial@1`

### 3.1 `SerialLoadedForm` in `src/cells/laws/cycles/forms.py`

Extend `CycleForm` with kinetic form `kinetics="serial_loaded"` and optional field `serial_loaded: SerialLoadedForm | None = None`:
- `intermediate_energy_kT: str` — population parameter name for intermediate-state energy $E$ (dimensionless $k_BT$, finite).
- `drive_split: float | str = 0.5` — fraction $\alpha \in [0, 1]$ splitting the electrochemical drive $d = -x = \ln(c_P / c_N) + q\psi$ across the chemical step ($\alpha = 0.5$ symmetric).
- `inhibition_role: tuple[str, str] | None = None` — optional `(role, end)` whose free concentration inhibits the attempt rate via $(1 + c_{\text{inh}} / K_I)^{-1}$.
- `inhibition_k_mM: str | None = None` — positive population parameter name for $K_I$ (mM) when `inhibition_role` is set.
- `Rotation` admits `kinetics in ("monomial", "serial_loaded")`; for `"serial_loaded"`, `load_share` and `voltage_share` entries are `None` (effective load/voltage shares emerge dynamically from the serial state occupancies).

### 3.2 Exact Equations, Log-Space Stability, and Analytic Derivatives

Let $d = -x = \ln(c_P / c_N) + q \psi$ (electrochemical drive in $k_BT$ from free concentrations), $w$ mechanical work per forward step (in $k_BT$), and $k_{\text{eff}} = k\,a / (1 + c_{\text{inh}} / K_I)$ (fmol cycles/s; per-rotor $k_{\text{rot}} = k_{\text{eff}} N_{\text{PER\_FMOL}} / N_r$). Define log-weights:
$$\ell_1 = \alpha(d - E), \quad \ell_2 = -(1-\alpha)(d - E), \quad \ell_3 = 0, \quad \ell_4 = w - E,$$
with $m = \max(\ell_1, \ell_2, \ell_3, \ell_4)$, $\ln D = m + \ln\sum_{a=1}^4 e^{\ell_a - m}$, and normalized occupancies $p_a = e^{\ell_a - \ln D} \in (0, 1)$, $\sum_a p_a = 1$. Then:
$$\ln j^+ = \ln k_{\text{rot}} + \ell_1 - \ln D, \qquad j^+ = e^{\ln j^+}, \qquad j^- = e^{\ln j^+ + x + w} = k_{\text{rot}} \frac{e^{\ell_2 + \ell_4}}{D},$$
$$j = \text{sign\_exact\_flux}(\ln j^+, x + w).$$

Exact properties:
1. **Strict local detailed balance:** $j^+ / j^- = e^{-(x + w)}$ identically for all $(d, w, E, \alpha, K_I)$.
2. **Exact effective load share & monotonicity:** $\lambda_{\text{eff}} = p_4 \in (0, 1)$, so
   $$-\frac{\partial j}{\partial w} = \lambda_{\text{eff}}\,j^+ + (1 - \lambda_{\text{eff}})\,j^- > 0.$$
3. **Exact drive & concentration derivatives:** $\zeta_{\text{eff}} = \alpha - (\alpha p_1 - (1-\alpha) p_2) \in (0, 1)$, so:
   $$\frac{\partial j}{\partial \psi}\bigg|_w = q (\zeta_{\text{eff}}\,j + j^-), \qquad \frac{\partial j}{\partial \ln c_P}\bigg|_w = \zeta_{\text{eff}}\,j + j^-, \qquad \frac{\partial j}{\partial \ln c_N}\bigg|_w = -(\zeta_{\text{eff}}\,j + j^-) - \frac{c_N / K_I}{1 + c_N / K_I}\,j.$$
4. **Argument-domain bound:** checks $|\ell_1|, |\ell_2|, |\ell_4|$ and $|\ln k_{\text{rot}}|, |x|, |w|$ stay bounded so exponentials never lose precision.

### 3.3 Registered Law: `cells.cycle.ion_rotary_serial@1`

- File: `src/cells/laws/cycles/ion_rotary_serial.py` (registered in `src/cells/registry/model_table.py`).
- Roles: `(("ion", None),)`, rows `(("ion", "P"), ("ion", "N"))`, modes `(("step", (-1, 1)),)`.
- Parameters: `steps_per_turn` (positive int), `intermediate_energy_kT` (finite), `inhibition_k_mM` (positive, mM; inhibitory binding at `("ion", "N")`).
- Declares `reads=("cells.binding.rapid_binding@1",)`, `forms="base"`, `stage_term="stage_term"`, `material_term="material_term"`, `host="cells.kind.transporter@1"`, `provenance="cited"` (Seifert 2012 local detailed balance + two-step serial reversible motor cycle; zero study constants).
- Composes with `FR-71` monoprotic rapid proton buffers, `FR-72` trapezoid heat, `FR-50` one-way cycle records, and `FR-78` joint SPD viscous loads.

---

## 4. Verification and Acceptance Criteria

1. **Standalone mechanical & kinetic unit benchmarks:**
   - **Coupled 5-shaft torque-edge test:** symmetric $5 \times 5$ SPD matrix ($R_{ii} = 0.151965111605$, $R_{i \ne j} = -0.005838638395$ pN·nm·s/rad), $\Theta = 2\pi/60$ rad, $T = 310.15$ K, $V = -109.916930$ mV, $c_{\text{in}} = 3.981069147 \times 10^{-5}$ mM, $c_{\text{out}} = 10^{-4}$ mM, $\tau_{x,0} = -308.734553$ pN·nm, $\tau_{x,1..4} = 0$: reproduces exact back-driven forced shaft velocity, neighbor slowing (`-30.14 rad/s` vs unforced cruise), forward/reverse rates (`J+ - J- == J`), and power closure (`|W_motor + W_ext - Q_fluid| / Q_fluid <= 1e-12`).
   - **Doubled drag & multi-condition operating points:** single-shaft serial motor matches cruise, doubled drag (`620.85 rad/s` vs monomial `631.56 rad/s`), signed back-driving under opposing torque, and multi-pH / multi-drive ratios to `<= 1e-9` absolute against independent SciPy root solve.
   - **Mixed coupled rotors:** coupled group with one locked shaft, one free shaft, and three turned shafts closes `rotor_energy` and `rotor_turns` to machine rounding.
2. **Full compiled engine integration (CPU FP64, cold):**
   - Coupled 5-shaft `ion_rotary_serial@1` on a finite buffered membrane (`FR-71`) with passive proton leak, passive reaction, and `cells.heat.trapezoid_nonnegative@1` (`FR-72`), verified across two step sizes (`dt` and `dt/2`), checkpoint restart bitwise identical, and external torque booked exclusively in `rotor_external_work_pJ`.
3. **Fail-closed refusals & planted faults:**
   - Asymmetric matrix, non-SPD matrix, diagonal drag mismatch, duplicate rotor in two groups, mismatched `count`, single-rotor coupling group, negative `inhibition_k_mM`, GPU/projective execution, and planted torque/dissipation/ledger corruption all caught.
4. **D148 static-absence:**
   - Existing uncoupled `ion_rotary_step@1` and rotorless worlds retain bit-for-bit identical layouts, jaxprs, and trajectories (`crossrev` `11/11` identical).
