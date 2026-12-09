# FR-80: Buffered Held-Bath Equilibrium Thermodynamics

**Status:** Design & implementation note (D142)  
**Scope:** General rapid-binding equilibrium thermodynamics on held baths (`node.reservoir == True`) in `cells.model.resolved_pump_tissue@3` for both `cells.kind.rapid_proton_buffer@1` (version 1 monoprotic buffers) and `cells.binding.rapid_binding@1` (general multi-ligand / multi-binder closures).

---

## 1. Motivation

Previously, `src/cells/kinds/proton_buffer.py` refused declaring a rapid-binding closure on any held bath (`node.reservoir == True`) because `@3` valued reservoir supply at each held bath's stored total concentration $c_{s,\text{tot}} = n_{s,\text{ref}} / V_b$, while every route at a buffered node reads and dissipates against the equilibrium free concentration $c_{s,\text{free}}$ provided by the stage read. When $c_{s,\text{tot}} \gg c_{s,\text{free}}$ (for example, $0.5001\text{ mM}$ total proton equivalents at $0.0001\text{ mM}$ free $\text{H}^+$, a factor of $5001$), pricing reservoir work at $RT \ln c_{s,\text{tot}}$ misstates the bath chemical potential by $RT \ln(c_{s,\text{tot}} / c_{s,\text{free}}) \approx 227\text{ mV}$ at $310\text{ K}$ and makes the energy ledger fail to close.

This note derives the exact thermodynamic work of a buffered held reservoir from the envelope theorem of chemical equilibrium, verifies exact cancellation of standard potentials and stored binding free energy $S_c$ across every `@3` mover class, documents the D148 static-absence construction, and enumerates every fail-closed boundary.

---

## 2. Envelope Theorem of Chemical Equilibrium

Consider a well-mixed held bath $b$ of fixed volume $V_b$, fixed temperature $T$, and fixed electrostatic potential $\phi_b$, containing:

- unheld species $u$ with stored totals $N_u$,
- held ligand species $L_i$ ($i = 1, \dots, L$) with stored total equivalents $N_{L_i,\text{tot}}$,
- held binder species $B_k$ ($k = 1, \dots, B$) with stored totals $N_{B_k,\text{tot}}$, each existing in a base form $f = 0$ ($\nu_{k,0,i} = 0$) and bound forms $f \ge 1$ carrying $\nu_{k,f,i}$ equivalents of ligand $L_i$.

In rapid binding equilibrium, the internal speciation $\{n_{L_i,\text{free}}, n_{k,f}\}$ minimizes the ideal-solution chemical Gibbs free energy $G_{\text{chem}}(n, V_b, T)$ subject to the conservation constraints:
$$
n_{L_i,\text{free}} + \sum_{k,f} \nu_{k,f,i}\, n_{k,f} = N_{L_i,\text{tot}}, \qquad
\sum_f n_{k,f} = N_{B_k,\text{tot}}.
$$

At the unique equilibrium point, the stationarity conditions for every bound form $C_{k,f}$ are:
$$
\mu_{C_{k,f}} = \mu_{B_k,\text{base}} + \sum_i \nu_{k,f,i}\, \mu_{L_i,\text{free}},
$$
where each ideal chemical potential is $\mu_\alpha = \mu_\alpha^{\circ\prime} + RT \ln c_\alpha$ (with $\mu_\alpha^{\circ\prime} = \mu_\alpha^\circ - RT \ln c_0$ in the engine's $1\text{ mM}$ frame).

Now differentiate the equilibrium minimum $G_{\text{chem}}^*(N_{\text{tot}}, V_b, T)$ with respect to the conserved totals $(N_{L,\text{tot}}, N_{B,\text{tot}}, N_u)$ at fixed $(V_b, T)$. Because $\partial G_{\text{chem}} / \partial \xi = 0$ along every internal binding coordinate $\xi$ at equilibrium (the **envelope theorem**), the response of the internal speciation drops out identically:
$$
dG_{\text{chem}}^* = \sum_u \mu_u\, dN_u + \sum_i \mu_{L_i,\text{free}}\, dN_{L_i,\text{tot}} + \sum_k \mu_{B_k,\text{base}}\, dN_{B_k,\text{tot}}.
$$

For electrostatic work, every bound form has charge $z_{k,f} = z_{B_k} + \sum_i \nu_{k,f,i} z_{L_i}$, so total bath charge depends only on the conserved totals:
$$
Q_b = F \sum_u z_u N_u + F \sum_i z_{L_i} N_{L_i,\text{tot}} + F \sum_k z_{B_k} N_{B_k,\text{tot}}.
$$
Therefore, the exact electrochemical potential of every conserved species row $r$ in a buffered held bath at fixed $(V_b, T, \phi_b)$ is:
$$
\tilde\mu_{r,b} = \mu_r^{\circ\prime} + RT \ln c_{r,\text{free},b} + z_r F \phi_b,
\qquad
c_{r,\text{free},b} =
\begin{cases}
c_{L_i,\text{free},b} & \text{if } r = L_i \text{ (held ligand)}, \\
c_{B_k,\text{base},b} & \text{if } r = B_k \text{ (held binder)}, \\
c_{r,\text{tot},b} & \text{if } r \text{ is unheld at bath } b.
\end{cases}
$$

When the tissue draws a total supply $S_{r,b}$ (fmol) from held bath $b$ (so the reservoir's external controller replaces $+S_{r,b}$ at constant bath composition), the thermodynamic work supplied by the reservoir to the tissue is:
$$
dW_{\text{res},b} = 10^{-3} \sum_r \tilde\mu_{r,b}\, dS_{r,b} \quad (\text{pJ}).
$$

### Specialization to the two closure forms

1. **Monoprotic rapid proton buffer (`cells.kind.rapid_proton_buffer@1`, v1):**
   The binder rows $B_k$ are strictly inert ($dS_{B_k,b} \equiv 0$, enforced by `species_registry.check_two_form_rows`). The proton row $H$ is priced at its equilibrium free proton concentration $h_b$:
   $$
   c_{H,\text{free},b} = h_b.
   $$
2. **General rapid binding (`cells.binding.rapid_binding@1`):**
   Every held ligand row $L_i$ is priced at its equilibrium free ligand concentration $x_{i,b}$, and every held binder row $B_k$ is priced at its equilibrium free base-form concentration $c_{B_k,\text{base},b} = T_{B_k,b} / Z_{k,b}$.

---

## 3. Standard-Potential and $S_c$ Cancellation Check

### 3.1 Convention in `@3` and `proton_buffer`

`@3`'s ideal chemical free energy omits the linear standard-potential baseline $\sum_r \mu_r^{\circ\prime} N_r$ on every stored species row, booking:
$$
G_{\text{ideal},r}(n_r) = RT\, n_r \bigl(\ln(n_r / V) - 1\bigr), \qquad
\tilde\mu_{r,b}^{@3} = RT \ln c_{r,\text{free},b} + z_r F \phi_b.
$$
Both closures remove the matching linear standard-potential baseline from their stored free-energy correction $S_c$:

- **v1 (`_declared_terms` in `proton_buffer.py`):** subtracts $10^{-3} RT H_{\text{eq}} (\mu_H^\circ/RT - \ln c_0)$ (and the inert buffer standard part is constant so cancels in $\Delta S_c$), giving $\partial (G_{\text{ideal}} + S_c) / \partial N_{H,\text{tot}} = RT \ln h$.
- **General (`rapid_binding.booked_terms_pJ` / `booked_change_pJ`):** defines $E_c = G^* - \sum_r \mu_r^{\circ\prime} N_r$ and $S_c = E_c - G_{\text{ideal}}$, giving $\partial (G_{\text{ideal}} + S_c) / \partial N_{L_i,\text{tot}} = RT \ln x_i$ and $\partial (G_{\text{ideal}} + S_c) / \partial N_{B_k,\text{tot}} = RT \ln c_{B_k,\text{base}}$.

### 3.2 Exact closure across mover classes

Consider a step moving $dN$ across a membrane patch or face between a cell/finite node $u$ and a buffered held bath $b$:

1. **Passive proton leak (`cells.route.proton_constant_field_leak@1`) and ion carriers / transporters / rotary motors (`cells.cycle.ion_rotary_step@1`, `cells.cycle.ion_rotary_serial@1`, `cells.heat.trapezoid_nonnegative@1`):**
   - Each mover reads $c_{H,\text{free},u}$ at node $u$ (equal to $h_u$ if $u$ is buffered, $c_{H,\text{tot},u}$ if $u$ is unbuffered) and $c_{H,\text{free},b} = h_b$ at bath $b$, driving flux against $\Delta\tilde\mu_H = RT\ln(c_{H,\text{free},u} / h_b) + z_H F(\phi_u - \phi_b)$.
   - Dissipation plus mechanical work equals $J_H \Delta\tilde\mu_H\,dt$.
   - The tissue free-energy change at $u$ is $\Delta G_{\text{ideal},u} + \Delta S_{c,u} + \Delta G_{\text{elec}}$, whose chemical derivative is $RT \ln c_{H,\text{free},u}\,dN_u$.
   - The reservoir work at $b$ is $dW_{\text{res},b} = (RT \ln h_b + z_H F \phi_b)\, dS_{H,b}$ with $dS_{H,b} = dN_u$.
   - Every $\mu_H^{\circ\prime}$ cancels identically, and $\Delta G_{\text{cell}} + \Delta S_c + \Delta G_{\text{elec}} + Q_{\text{diss}} - W_{\text{res}} - W_{\text{elec}} - W_{\text{mech}} = 0$ holds to the time-integrator's accuracy (and instantaneously to machine precision in `energy_balance_pJ_s`).
2. **Local closed reactions in finite nodes (`cells.operator.local_species_reactions@1`):**
   - `species_reactions._buffer_context` already masks out held baths (`net.mask = p.outside_active & ~p.reservoir`). Within each finite node $u$, reaction $\Delta G^\circ$ cancels against each species' $\mu^{\circ\prime}$ identically (FR-71), while transport between $u$ and buffered held bath $b$ closes as above.
3. **Bound-form electrodiffusion faces (`cells.route.logmean_electrodiffusion_forms@1`):**
   - A mover transferring $d\xi$ of bound form $C_{k,f}$ between finite node $u$ and buffered held bath $b$ sees $c_{k,f,u} / c_{k,f,b} = (c_{B_k,\text{base},u} / c_{B_k,\text{base},b}) \prod_i (x_{i,u} / x_{i,b})^{\nu_{k,f,i}}$, in which $\ln \beta'_{k,f}$ cancels identically.
   - Its bath-side chemical potential $RT\ln c_{B_k,\text{base},b} + \sum_i \nu_{k,f,i} RT\ln x_{i,b} + z_{k,f} F \phi_b$ matches the reservoir work of supplying $-d\xi$ of $B_k$ and $-\nu_{k,f,i}\,d\xi$ of each $L_i$ priced at $(c_{B_k,\text{base},b}, x_{i,b})$.

### 3.3 Zero internal $\Delta S_{c,b}$ and $\dot S_{c,b}$ on held baths

On a held bath $b$, `@3` pins `extracellular_amount_increment[:, b] == 0` and `outside_rate_fmol_s[:, b] == 0`, so both $\Delta S_{c,b} \equiv 0$ and $\dot S_{c,b} \equiv 0$.

However, in v1's `ledger_terms`, `_declared_terms(p, amounts, xp=jnp) - p.proton_buffer_initial_pJ` subtracts an XLA evaluation from a host NumPy initial value, each scaling with the bath's nominal volume $V_b$. When a held bath has a large nominal volume (e.g. $V_b = 10^9\text{ pL}$), a 1–4 ULP difference between NumPy and XLA evaluations of $O(V_b)$ can inject spurious $10^{-7}\text{ pJ}$ residual noise into `stored_pJ`.

To guarantee exact thermodynamic zero independent of nominal bath volume, both `proton_buffer.ledger_terms` (v1) and `proton_buffer._general_change` (`cells.binding.rapid_binding@1`) explicitly mask held-bath nodes to `0.0` whenever buffered held baths are declared (`_has_buffered_held_baths(p)`).

### 3.4 Precision and instantaneous power balance

- **Layout reservoir concentrations (`reservoir_free_concentration_mM`):** computed once at binding directly from the 53-bit host closure solve (`proton_buffer.held_bath_free_concentrations`), avoiding any `(ref + (free - ref))` cancellation. Used consistently in all four reservoir-pricing sites:
  1. `surface_pump_v3.imex_step` (step reservoir work accumulation),
  2. `surface_tissue.balances` (host ledger evaluation),
  3. `surface_pump_checks.tissue_balances` (device row-check ledger evaluation),
  4. `surface_pump.ledger_magnitudes` (ledger magnitude scaling; plus `surface_pump.imex_step` for uniformity).
  Because step integration and host/device ledgers read the exact same 53-bit array, the `reservoir_work` ledger closes to machine precision ($\sim 10^{-16}\text{ relative}$).
- **Instantaneous power balance (`surface_pump_v3.readouts`):** already computes `co_res = co` from `physical_amounts(read, p) / p.extracellular_volume`, where `read` comes from `stage_read`, so the bath-side `ln(co)` in `dissipation` and in `reservoir_work` cancel to $\sim 10^{-16}\text{ pJ/s}$ with zero change to `readouts`.
- **Stage-read increment precision:** as already documented in `proton_buffer.py`, `stage_read` communicates free amounts through `extracellular_amount_increment = free - reference`, so rates see $c_{r,\text{free},b}$ to $O(\varepsilon\, c_{r,\text{tot},b} / c_{r,\text{free},b})$ relative (about $10^{-12}$ at a $5000\times$ buffer ratio).

---

## 4. D148 Static-Absence Construction

To guarantee **0-diff identical jaxprs** for every existing qualified world (both unbuffered worlds and worlds with buffered cells / finite extracellular nodes only):

1. `InnerStructure` (`src/cells/models/inner_laws.py`) gains `buffered_held_baths: bool = False`, validated to be a `bool` and `False` when `not self.kinds`.
2. `surface_pump_v3.structure(model)` sets `buffered_held_baths = _buffered_held_baths(model)`, which is `True` if and only if some declared kind with `stage_read` and `stage_rows` names a node in `{o.id for o in model.extracellular if o.reservoir}`.
3. `BUFFERED_BATH_LAYOUT_FIELDS = ("reservoir_free_mask", "reservoir_free_concentration_mM")` is appended to `LAYOUT_TYPE`, `FLOOR_LAYOUT_TYPE`, and `SPARSE_LAYOUT_TYPE` in `_kind_types` / `_routed_kind_types` **only** when `buffered_held_baths` is `True`. No state fields, control fields, or observation columns are added.
4. Every runtime site uses a static guard (`buffered_held_baths_declared(structure)`, `hasattr(p, "reservoir_free_mask")`, or `_has_buffered_held_baths(p)`). When `buffered_held_baths` is `False`, none of the new ops are traced and no existing type, layout, or compiled program changes.
5. `proton_buffer.Declaration`, `GeneralDeclaration`, and `structure_entry` are unchanged.

---

## 5. Explicit Fail-Closed Boundaries

Every interaction outside the qualified equilibrium buffered-held-bath scope fails closed with `ConfigError`:

| Interaction | Behavior | Enforcement Site |
| --- | --- | --- |
| `cells.operator.scheduled_bath_composition@1` targeting any buffered held bath | **Refused (`ConfigError`) under FR-80 alone** (changing total composition on a buffered held bath shifts its equilibrium free concentrations and required dedicated buffered dose/mixing-work accounting); **subsequently lifted by FR-83 (`068dbebb5`, D489)** for CPU face-free `ARS(2,2,2)` worlds via `BufferedScheduledBathComposition`. | `species_registry.check_stage_read_rows` and `bath_schedule.check_definition` |
| `cells.operator.scheduled_bath_composition@1` targeting a *different* unbuffered held bath in a multi-bath world | **Admitted**: `reservoir_free_mask` is `False` on the unbuffered bath, so it reads the composite view's `extracellular_amount_reference` and reconciles its own `reservoir_work` normally while the buffered bath uses its constant equilibrium free concentration. | `reservoir_free_mask` per `(species, outside_slot)` |
| `cells.operator.scheduled_membrane_trafficking@1` carrying a stage-read held species | **Refused (`ConfigError`)**: carrier accounting reads stored totals. Carrying unheld ions beside a buffered bath remains unaffected. | `species_registry.check_stage_read_rows` |
| `cells.operator.ideal_osmosis_linear_compliance_water@1` | **Refused (`ConfigError`)**: osmolyte sum would double-count bound ligands. | `species_registry.check_stage_read_rows` (existing) |
| `cells.operator.restricted_cleft_lumen@1` / `cells.operator.restricted_cleft_lumen@2` | **Refused (`ConfigError`)** beside any outside-node stage read. | `species_registry.check_stage_read_rows` (existing) |
| Non-`cells.kind.rapid_proton_buffer@1` stage-read kind targeting a held bath | **Refused (`ConfigError`)**: only qualified closures compute held-bath free concentrations. | `surface_pump_v3.buffered_bath_initial_values` |
| Direct `@3` call with `structure=None` on a model with buffered held baths | **Refused (`ConfigError`)**: a structure-free path would price supply at stored totals. | `surface_pump_v3.initial_values` and `surface_pump_v3.check_definition` |
| `execution.projective` on a model with buffered held baths | **Refused (`ConfigError`)** in version 1. | `projective_spec.parse` and `surface_pump_v3.StepChecks` |
| `rk4`, `initially_empty`, `cells.heat.exact_free_energy_heat@1`, closers | **Refused (`ConfigError`)** by existing declared-kind and closure gates. | `_check_kinds_solver`, `_check_initially_empty`, `_check_exact_patches`, `pump_composite` |
| Invalid closure solve or non-positive / non-finite free concentration at binding | **Refused (`ConfigError`)**. | `proton_buffer.held_bath_free_concentrations` |

---

## 6. Verification & Independent Analytical Reference

1. **Analytical equivalence reference (v1):** A buffered held bath with $c_{H,\text{free}} = 10^{-4}\text{ mM}$ ($\text{pH } 7.0$), $1.0\text{ mM}$ monoprotic buffer at $\text{p}K_a = 7.0$, and stored total $H_{\text{eq}} = 0.5001\text{ mM}$ is thermodynamically identical at fixed bath state to an unbuffered held bath at $c_H = 10^{-4}\text{ mM}$ (with matching ionic strength / charge neutrality). Across:
   - buffered held bath + unbuffered cell + passive proton leak (`cells.route.proton_constant_field_leak@1`), and
   - buffered held bath + buffered cell + passive proton leak + `cells.cycle.ion_rotary_step@1` & `cells.cycle.ion_rotary_serial@1` + `cells.heat.trapezoid_nonnegative@1` + `cells.operator.local_species_reactions@1`,
   transmembrane PMF, proton flux, leak heat, rotor angular velocity, external work, and reservoir work must match the unbuffered-bath reference to $< 10^{-12}$, while pricing reservoir work at stored total ($0.5001\text{ mM}$) shifts the bath chemical potential by $RT/F \ln(5001) \approx 227\text{ mV}$ and fails energy closure by orders of magnitude (planted failure).
2. **General closure (`cells.binding.rapid_binding@1`):** Monoprotic and multi-ligand / multi-binder buffered held baths verified on both host and device row checks, including free-ligand and free-base-form pricing and large nominal bath volume ($10^9\text{ pL}$) yielding exact zero held-bath `stored_pJ`.
3. **Convergence, device parity, and restart:** `dt` vs `dt/2` 2nd-order ARS(2,2,2) convergence, bitwise parity between `row_checks="host"` and `row_checks="device"`, and bitwise checkpoint restart.
4. **D148 static-absence check:** Explicit `jax.make_jaxpr` diff against base revision `f40f8e729` on plain `@3`, v1 buffered-cell, and general `rapid_binding@1` buffered-cell worlds (`0` diff).
