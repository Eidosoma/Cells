# Static level-of-detail contract: site binding and saturable uptake (`site_occupancy@1` ↔ `scheduled_species_exchange@1`)

Status: **pre-code design note (2026-12-01, D142, D299 item 4, D301, [D454](DECISIONS.md) B3 item 2). Nothing is built.**

This note defines the first executable static level-of-detail (LoD) pair on
`cells.model.resolved_pump_composite@1`, binding the detailed binding-and-internalisation model
(`cells.operator.site_occupancy@1`) and its quasi-steady-state (QSS) saturable uptake reduction
(`cells.operator.scheduled_species_exchange@1`, `direction="import"`, `law="saturable"`) through
one physical interface, one definition-time opt-in contract, and one always-on conservation check.

Basis in the repository:
- Level-of-detail architecture rules: [ARCHITECTURE.md](ARCHITECTURE.md#levels-of-detail) (D175,
  D210, D214).
- Detailed site-binding physics and QSS limit: [SITE_OCCUPANCY_DESIGN.md](SITE_OCCUPANCY_DESIGN.md)
  (§2, §3.3, §4.3, §6.1, §8.3 Q1(b), Appendix A.5).
- First D175 `LEVEL_OF_DETAIL` law consumer (assembly lineages):
  `src/cells/registry/laws.py` (`Law.LEVEL_OF_DETAIL`) and
  `src/cells/models/assembly_lineages_v2/rate_equations.py`.
- Rulings: D299 item 4, D301 (choosing this pair as the first executable static LoD contract),
  D430, and [D454](DECISIONS.md) (B3 item 2).

---

## 1. Design rules

1. **Static, definition-time choice only.** Representation selection is declared in the world
   definition (`model.representations`) and resolved once at parse time. Runtime switching between
   fine and coarse models is never performed and is refused by schema.
2. **Real reduction, not a runtime branch (D175).** When all populations of `site_occupancy@1`
   are reduced, `site_occupancy@1` is statically lowered out of the compiled composition so zero
   `site_*` state or layout arrays are allocated and only `species_exchange.exchange_half_step` is
   traced. Static mixed-detail compositions (detailed on one patch, reduced on a disjoint patch)
   keep only the unreduced populations in `site_occupancy@1`.
3. **One representation per physical scope (conservation guard).** On **every** composite world
   (whether `model.representations` is present or omitted), `site_occupancy@1` (an outward patch
   population with `internalisation`) and `scheduled_species_exchange@1` (a `saturable` `import`
   route) may never both claim the same `("patch_saturable_uptake", (species, patch))` scope.
   Autocrine/paracrine `export` and `first_order` routes remain admitted beside binding on the same
   patch (`tests/unit/test_site_occupancy.py`).
4. **D148 static absence.** Worlds that omit `model.representations` execute with zero new state
   or layout leaves and bitwise-identical traced programs, constants, bindings, physical fields,
   and `to_dict()` outputs.

---

## 2. Single physical interface and exact parameter map

### 2.1 Scope and shared parameters

Both models describe saturable uptake of one neutral, impermeant inventory species $L$ (with
declared `SpeciesIdentity` and `trace_mM` $\le 10^{-6} K_d$) across one declared membrane patch
$p$ joining an `inside` cell $c$ (volume $V_c$ [pL]) and an `outside` finite non-reservoir node
$o$ (volume $V_o$ [pL], static patch area $A_p$ [$\text{m}^2$], neither a held bath nor a
`cell_owned_compartments@1` node).

Physical parameters are declared **once** on `cells.operator.site_occupancy@1` and `site_controls`:
- Accessible site capacity (SI 2019 exact $N_f = 602{,}214{,}076\ \text{sites/fmol}$):
  $$S = \frac{\alpha\,\nu\,N}{N_f}\ [\text{fmol}],$$
  from `copies` $N > 0$, `sites_per_copy` $\nu \in \mathbb{Z}_{\ge 1}$, and `accessible_fraction`
  $\alpha \in (0, 1]$.
- Kinetic rates: `association_rate_per_mM_per_s` $k_{\text{on}} > 0$,
  `dissociation_rate_per_s` $k_{\text{off}} > 0$ ($K_d = k_{\text{off}} / k_{\text{on}}$ [mM]),
  `internalisation.rate_per_s` $k_{\text{int}} > 0$ (`destination: "cell"`), and
  `initial_occupancy` $\theta_0 \in [0, 1]$.
- Piecewise-constant grid-aligned control multipliers $m_b(t) \ge 0$ (`binding`) and
  $m_i(t) \ge 0$ (`internalisation`) starting at $t = 0$.

### 2.2 Fine → coarse QSS map

Setting $dB/dt = m_b k_{\text{on}} c_o (S - B) - (m_b k_{\text{off}} + m_i k_{\text{int}}) B = 0$
(Segel & Slemrod 1989; `SITE_OCCUPANCY_DESIGN.md` Appendix A.5) over the union of `binding` and
`internalisation` schedule breakpoints $t_e$ yields the exact piecewise-constant saturable import
schedule for `cells.operator.scheduled_species_exchange@1`:
$$a_e = m_{i,e}\,k_{\text{int}}\,S = m_{i,e}\,k_{\text{int}}\,\frac{\alpha\nu N}{N_f}\ [\text{fmol/s}], \qquad V_{\max,e} = \frac{a_e}{A_p}\ [\text{fmol}\,\text{s}^{-1}\,\text{m}^{-2}],$$
$$K_{M,e} = \begin{cases}
\dfrac{m_{b,e} k_{\text{off}} + m_{i,e} k_{\text{int}}}{m_{b,e} k_{\text{on}}} = K_d + \dfrac{m_{i,e}}{m_{b,e}}\dfrac{k_{\text{int}}}{k_{\text{on}}} & \text{if } m_{b,e} > 0, \\[6pt]
\dfrac{k_{\text{off}} + k_{\text{int}}}{k_{\text{on}}} & \text{if } m_{b,e} = 0 \text{ and } m_{i,e} = 0 \text{ (idle epoch, } V_{\max,e} = 0\text{)}.
\end{cases}$$

The lowered route runs through `species_exchange.saturable_removed` unmodified (8-step Newton
solve of $b_e \ln(n_o/n_o') + (n_o - n_o') = a_e h$ with $b_e = K_{M,e} V_o$, $|H(u)| \le 10^{-12}\cdot\text{scale}$),
eliminating the fine SSPRK(3,3) fast-binding stiffness bound $dt \cdot L \le 1$.

Because `species_exchange.route_areas` reads dynamic `membrane_area` when a `membrane_area`
provider is composed (which would scale $A_{\text{cur}} V_{\max} \ne k_{\text{int}} S$), version 1
refuses any `membrane_area` provider beside a reduced site-uptake representation.

---

## 3. Definition-time validity envelope and error budgets

### 3.1 Validity envelope (evaluated at parse time on active epochs $m_{i,e} > 0$)

Every reduced population $k$ and every finite outside node $o$ faced by reduced populations on
ligand $L$ must satisfy all four physical conditions (with no step-size clause in the physical
envelope):

1. **E1 — Collective & per-population capacity-to-affinity bound (uniform in $c \ge 0$):**
   $$\varepsilon_{\text{node}, L, o, e} = \sum_{k \text{ reduced on } (L, o)} \frac{S_k / V_o}{K_{M,k,e}} \le \varepsilon_{\max} \le \text{QUALIFIED\_MAX\_EPSILON} = 0.05.$$
   Using $K_{M,k,e}$ (rather than $K_{M,k,e} + c_{0,o}$) bounds $\varepsilon(c(t))$ uniformly as
   $c(t) \to 0$ during depletion, and summing over $(L, o)$ prevents collective depletion by many
   small-$\varepsilon$ cells sharing one outside node. Both $\varepsilon_0$ and $\varepsilon_{\text{cap}}$
   are recorded in run summaries.
2. **E2 — Fast binding relaxation vs epoch duration:**
   With worst-case ($c \to 0$) relaxation rate $\Lambda_{\min,k,e} = m_{b,e} k_{\text{off},k} + m_{i,e} k_{\text{int},k}$,
   $$\Lambda_{\min,k,e}\,\Delta t_e \ge N_{\text{relax}} \ge \text{QUALIFIED\_MIN\_RELAXATIONS} = 10.0.$$
3. **E3 — Initial-state QSS consistency:**
   With $\theta_{\text{qss},k}(c_{0,o}) = c_{0,o} / (K_{M,k,0} + c_{0,o})$ (or $K_{d,k}$ if $m_{i,0} = 0, m_{b,0} > 0$),
   $$\frac{|B_{0,k} - B_{\text{qss},k}(c_{0,o})|}{n_{0,o}} = \frac{S_k\,|\theta_{0,k} - \theta_{\text{qss},k}(c_{0,o})|}{V_o\,c_{0,o}} \le \varepsilon_{\max}.$$
   Admits exact QSS start ($\theta_0 = \theta_{\text{qss}}$) and empty start ($\theta_0 = 0$) while
   refusing pre-loaded starts ($\theta_0 = 1$ at $c_0 \ll K_M$) that dump $B_0 \gg \varepsilon n_0$.
4. **E4 — Control activity and trace regime:**
   $m_{b,e} > 0$ on every epoch with $m_{i,e} > 0$, plus standard `site_occupancy@1` trace
   inequalities ($c_{\text{declared}} \ge \text{trace\_mM}(1 - 10^{-12})$ and
   $\text{trace\_mM} \le 10^{-6} K_d$).

### 3.2 Preserved quantities, error budgets, and omitted readouts (D175)

- **Preserved to machine rounding:** `@3` free-ligand conservation ($\Delta(n_o + n_c) = 0$ in a
  closed pair) and coarse energy ledger closure ($\Delta G_{\text{nodes}} - W_{\text{ex}} = 0$).
- **Reduction error budgets (inside envelope, $t \ge 5/\Lambda_0$ when $\theta_0 \ne \theta_{\text{qss}}$):**
  - Outside and cell free-ligand trajectories:
    $\max_t |n_o^{\text{coarse}} - n_o^{\text{fine}}| / n_o(0) \le 2.0\,\varepsilon_{\text{node}}$ and
    $\max_t |n_c^{\text{coarse}} - n_c^{\text{fine}}| / n_o(0) \le 2.0\,\varepsilon_{\text{node}}$.
  - Bound-in-transit gap: $|(n_o + n_c)^{\text{coarse}} - (n_o + n_c)^{\text{fine}}| = |B(t) - B(0)| \le 2.0\,\varepsilon_{\text{node}}\,n_o(0)$.
  - Empirical convergence order across $\varepsilon \in \{5\times 10^{-2}, 10^{-2}, 10^{-3}\}$:
    $\text{order} \in [0.85, 1.15]$.
- **Explicitly unsupported in coarse form:** site-internal pools $(R, B)$, occupancy $\theta$,
  binding flux $J$, site free energy $G_{\text{site}}$, binding heat $H$ (coarse books $H \equiv 0$,
  signed work $W_{\text{ex}} = \Delta G_{\text{nodes}}$), and R3 `site_population` coupling readers.
  Matching uptake within E1–E4 qualifies only the declared material/uptake readouts; it does not
  establish matching hidden occupancy or binding thermodynamics (any thermodynamic equivalence claim
  requires its own derivation).

---

## 4. Declaration schema and named refusals

Opt-in declaration under `model.representations` on `cells.model.resolved_pump_composite@1`:

```json
"representations": [
  {
    "law": "cells.operator_representation.site_uptake_saturable_sink@1",
    "populations": ["r0"],
    "envelope": {
      "max_epsilon": 0.05,
      "min_horizon_relaxations": 10.0,
      "provenance": "Segel-Slemrod QSS envelope (SITE_OCCUPANCY_DESIGN A.5)"
    }
  }
]
```

**Named parse/definition refusals (`REFUSALS` on `site_uptake_saturable_sink@1`):**
- Syntax & scope: empty `representations: []` (omission is the only spelling), unknown law ID,
  extra/missing keys, invalid bounds (`max_epsilon` outside `(0, 0.05]`, `min_horizon_relaxations < 10.0`,
  empty `provenance`), empty/duplicate `populations`, runtime switching keys.
- Entity & composition: `UNKNOWN_REDUCED_POPULATION`, `NON_PATCH_OUTWARD_OWNER`,
  `MISSING_INTERNALISATION`, `COMPARTMENT_FACING_REDUCED`, held-bath facing,
  `SHARED_SITE_SET_REDUCED` (FR-45 `site_sets`), `DYNAMIC_AREA_UNSUPPORTED` (`membrane_area`
  provider), `REPLACED_SLOT_UNSUPPORTED` (`site_occupant_replacement@1`), species identity or
  trace mismatches.
- Envelope: `ENVELOPE_EPSILON_EXCEEDED`, `ENVELOPE_RELAXATION_TOO_SLOW`,
  `ENVELOPE_INITIAL_MISMATCH`, `ENVELOPE_BINDING_OFF_WITH_UPTAKE`.
- Conservation (always on): `REPRESENTATION_CONFLICT` (coexisting `site_occupancy@1` internalising
  population and `scheduled_species_exchange@1` saturable import on the same `(species, patch)`).
- Readouts: `UNSUPPORTED_READOUT` (R3 `species_regulated_availability@2` `site_population` reader
  on a reduced population, or explicit request for site-internal columns on a reduced scope).

---

## 5. Planned implementation and verification

- **Engine modules (host-side / definition-time only; zero device kernel edits):**
  - New: `src/cells/registry/representations.py` (`OperatorRepresentation` with
    `LEVEL_OF_DETAIL = True`), `src/cells/laws/representations/site_uptake_saturable_sink.py`
    (`cells.operator_representation.site_uptake_saturable_sink@1`).
  - Updated: `src/cells/registry/{ids,model_table,declarations}.py`,
    `src/cells/operators/{contract,site_occupancy,species_exchange}.py` (`represented_scopes`),
    `src/cells/definitions/pump_composite_spec.py` (static lowering + lossless `to_dict` round-trip),
    `src/cells/models/pump_composite.py` (`representation_scope_errors`, `batch_signature`,
    `summarize`).
- **Independent acceptance (D430 / D454 A4):**
  - Outside-process code-blind reference (`validation/static_lod/references/`, SciPy Radau/DOP853
    `R-ode` + 50-digit Decimal `R-qss`, zero `cells` imports).
  - Inside-envelope $\varepsilon$-convergence ladder ($5\times 10^{-2}, 10^{-2}, 10^{-3}$),
    $\alpha/\nu$ scaling, $(m_b, m_i)$ schedule changes, shared-node collective check, static
    mixed-detail world, stiff coarse-`dt` relief, checkpoint restart, and outside-envelope failure
    demonstration.
  - Six planted failures (must all be caught): **P1** out-of-envelope / dropped collective sum,
    **P2** dual-writer double counting, **P3** $K_M \leftarrow K_d$ mapping error, **P4** dropped
    $\alpha/\nu/A_p$, **P5** unsupported readout leak, **P6** fake runtime flag leaving `site_*`
    state behind.
  - D148 static-absence round (`composite_crossrev.py`, `secreted_species_crossrev.py`,
    `pair_check.py`) verifying 0 new state/layout leaves and bitwise identity on every non-opt-in
    world.
- **Tests (D224):** extend `test_declarations.py`, `test_pump_composite_contract.py`, and
  `test_site_occupancy.py` for host checks (<2 s added), plus one compiled
  `tests/unit/test_static_lod_site_sink_runs.py` (~15–25 s CPU), gated with full Tiers 1+2.
