# Static level-of-detail contract: site binding and saturable uptake (`site_occupancy@1` ↔ `scheduled_species_exchange@1`)

Status: **implemented and qualified ([D462](DECISIONS.md), 2026-12-02; D142, D299 item 4, D301, D430, [D454](DECISIONS.md) B3 item 2), with collective E1 (passive-buffer + frozen-pool retention) and E3 (+ cumulative $K_M$-switching bolus) hardening.**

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

### 3.1 Validity envelope (evaluated at parse time)

Every reduced population $k$ and every finite outside node $o$ faced by reduced populations on
ligand $L$ must satisfy all four physical conditions (with no step-size clause in the physical
envelope):

1. **E1 — Collective & per-population capacity-to-affinity bound (uniform in $c \ge 0$, with frozen-pool retention):**
   Sweep chronologically over every epoch $e$ of the union breakpoint schedule for `(L, o)` across
   all reduced populations sharing `(L, o)` (even across multiple `model.representations` entries),
   tracking each population's held bound-pool capacity $\text{held\_eps}_{k,e}$ (initialized to $0$
   prior to $t = 0$):
   $$\text{held\_eps}_{k,e} = \begin{cases}
   \dfrac{S_k / V_o}{K_{M,k,e}} & \text{if } m_{b,k,e} > 0 \text{ and } m_{i,k,e} > 0 \text{ (uptake-active)}, \\[6pt]
   \max\!\left(\text{held\_eps}_{k,e-1},\,\dfrac{S_k / V_o}{K_{d,k}}\right) & \text{if } m_{b,k,e} > 0 \text{ and } m_{i,k,e} = 0 \text{ (passive buffer, } K_{M,k,e} = K_{d,k}\text{)}, \\[6pt]
   \text{held\_eps}_{k,e-1} & \text{if } m_{b,k,e} = m_{i,k,e} = 0 \text{ (idle: frozen bound pool retained)}.
   \end{cases}$$
   $$\varepsilon_{\text{node}, L, o, e} = \sum_{k \text{ reduced on } (L, o)} \text{held\_eps}_{k,e} \le \varepsilon_{\max} \le \text{QUALIFIED\_MAX\_EPSILON} = 0.05, \qquad \varepsilon_{\text{node}, L, o} = \max_e \varepsilon_{\text{node}, L, o, e}.$$
   Using $K_{M,k,e}$ (rather than $K_{M,k,e} + c_{0,o}$) bounds $\varepsilon(c(t))$ uniformly as
   $c(t) \to 0$ during depletion; summing over all binding-active reduced populations on `(L, o)`
   prevents collective depletion or passive-buffer sequestration by reduced partners sharing one
   outside node. Retaining $\text{held\_eps}_{k,e}$ across subsequent `active → idle` transitions
   accounts for the fact that $m_{b,k,e} = m_{i,k,e} = 0$ sets $dB_k/dt = 0$ in `site_occupancy@1`
   and freezes previously bound ligand rather than releasing it (preventing staggered
   active→idle populations from accumulating $O(K\,\varepsilon_{\text{node}})$ frozen bound ligand),
   while initially idle populations prior to their first binding-active epoch keep
   $\text{held\_eps}_{k,e} = 0$ and contribute $0$. An *unreduced* `site_occupancy@1` population on
   the same outside node keeps its own explicit bound state in both the fine and mixed-detail coarse
   worlds and is outside the reduced E1 sum. $\varepsilon_0$, $\varepsilon_{\text{cap}}$, and
   `initial_mismatch` (per node and per population) plus `switch_bolus` (per node) are recorded in
   run summaries.
2. **E2 — Fast binding relaxation vs epoch duration (uptake-active epochs $m_{i,e} > 0, \Delta t_e > 0$):**
   With worst-case ($c \to 0$) relaxation rate $\Lambda_{\min,k,e} = m_{b,e} k_{\text{off},k} + m_{i,e} k_{\text{int},k}$,
   $$\Lambda_{\min,k,e}\,\Delta t_e \ge N_{\text{relax}} \ge \text{QUALIFIED\_MIN\_RELAXATIONS} = 10.0.$$
3. **E3 — Collective initial-state QSS consistency and cumulative $K_M$-switching bolus tied to $\varepsilon_{\text{node}}$:**
   For each reduced population $k$ on `(L, o)`, the initial mismatch
   $\delta_{\text{init},k} = |B_{0,k} - B_{\text{qss},k}(c_{0,o})| / n_{0,o}$ is evaluated across
   three initial-regime branches:
   - *Binding-active at $t = 0$ ($m_{b,k,0} > 0, \Delta t_0 > 0$):*
     $\theta_{\text{qss},k}(c_{0,o}) = c_{0,o} / (K_{M,k,0} + c_{0,o})$ (where $K_{M,k,0} = K_{d,k}$
     on a passive-buffer start $m_{i,0} = 0$), and
     $\delta_{\text{init},k} = S_k\,|\theta_{0,k} - \theta_{\text{qss},k}(c_{0,o})| / n_{0,o}$.
   - *Idle across the entire horizon ($m_{b,k,e} = m_{i,k,e} = 0$ for all epochs with $\Delta t_e > 0$):*
     exact zero dynamics in both fine and coarse forms, so $\theta_{\text{qss},k} = \theta_{0,k}$
     and $\delta_{\text{init},k} = 0$.
   - *Idle at $t = 0$ ($m_{b,k,0} = 0$) and activating later ($m_{b,k,e} > 0$ for some $e \ge 1$):*
     $\theta_{\text{qss},k} = 0$ and $\delta_{\text{init},k} = B_{0,k} / n_{0,o} = S_k\,\theta_{0,k} / n_{0,o}$
     ($\infty$ if $n_{0,o} = 0$ and $B_{0,k} > 0$), so empty sites contribute $0$ at $t = 0$ while
     any pre-loaded bound pool that dumps upon activation is counted.

   If $n_{0,o} = 0$, any $|B_{0,k} - B_{\text{qss},k}(0)| > 0$ sets $\delta_{\text{init},k} = \infty$
   and refuses (`ENVELOPE_INITIAL_MISMATCH`).

   In addition, whenever a population $k$ enters an uptake-active epoch
   ($m_{b,k,e} > 0, m_{i,k,e} > 0$) with $(S_k / V_o) / K_{M,k,e} < \text{held\_eps}_{k,e-1}$
   (an upward jump in $K_M$, e.g. passive→active or $m_i / m_b$ increasing), the excess bound
   ligand released into internalisation is bounded uniformly in $c \ge 0$ by
   $\max(0,\, \text{held\_eps}_{k,e-1} - (S_k / V_o) / K_{M,k,e})\,n_{0,o}$. Summing both
   contributions over all reduced populations sharing `(L, o)` (even across multiple
   `model.representations` entries) and bounding against that node's actual peak
   $\varepsilon_{\text{node}, L, o} = \max_e \varepsilon_{\text{node}, L, o, e}$ (not the looser
   user ceiling $\varepsilon_{\max}$):
   $$\delta_{\text{init,node}, L, o} = \sum_{k \text{ reduced on } (L, o)} \delta_{\text{init},k}, \qquad \text{switch\_bolus}_{\text{node}, L, o} = \sum_{k \text{ reduced on } (L, o)} \sum_{\substack{e \ge 1 \\ m_{b,k,e} > 0,\, m_{i,k,e} > 0}} \max\!\left(0,\, \text{held\_eps}_{k,e-1} - \frac{S_k / V_o}{K_{M,k,e}}\right),$$
   $$\delta_{\text{init,node}, L, o} + \text{switch\_bolus}_{\text{node}, L, o} \le \varepsilon_{\text{node}, L, o}.$$
   Violations with $\delta_{\text{init,node}} > \varepsilon_{\text{node}}$ refuse with
   `ENVELOPE_INITIAL_MISMATCH`; violations where $\delta_{\text{init,node}} \le \varepsilon_{\text{node}}$
   but $\delta_{\text{init,node}} + \text{switch\_bolus}_{\text{node}} > \varepsilon_{\text{node}}$
   refuse with `ENVELOPE_EPSILON_EXCEEDED`. Constant-$K_M$ schedules (all single-epoch worlds and
   constant-$K_M$ `active → idle → active` cycles) have $\text{switch\_bolus}_{\text{node}} = 0$,
   so both exact QSS starts ($\delta_{\text{init,node}} = 0$) and empty starts ($\theta_{0,k} = 0$,
   where $\sum_k \frac{S_k / V_o}{K_{M,k,0} + c_{0,o}} < \sum_k \frac{S_k / V_o}{K_{M,k,0}} = \varepsilon_{\text{node},0} \le \varepsilon_{\text{node}}$)
   are always admitted, while pre-loaded starts or multi-cycle $K_M$-switching QSS ratchets whose
   combined bolus exceeds $\varepsilon_{\text{node}}\,n_{0,o}$ are refused at parse time so the
   advertised $2\,\varepsilon_{\text{node}}$ bound on $n_o$, $n_c$, and $n_o + n_c$ holds across the
   entire admitted envelope.
4. **E4 — Control activity and trace regime:**
   $m_{b,e} > 0$ on every epoch with $m_{i,e} > 0$, plus standard `site_occupancy@1` trace
   inequalities ($c_{\text{declared}} \ge \text{trace\_mM}(1 - 10^{-12})$ and
   $\text{trace\_mM} \le 10^{-6} K_d$).

### 3.2 Preserved quantities, error budgets, and omitted readouts (D175)

- **Preserved to machine rounding:** `@3` free-ligand conservation ($\Delta(n_o + n_c) = 0$ in a
  closed pair) and coarse energy ledger closure ($\Delta G_{\text{nodes}} - W_{\text{ex}} = 0$).
- **Reduction error budgets (inside envelope, closed-pair uptake without external sources raising
  $n_o(t) > n_o(0)$):**
  The $n_o(0)$ normalization below applies to closed-pair uptake where $n_o(t) \le n_o(0)$ (when
  coexisting `export` routes or other external sources raise $n_o(t) > n_o(0)$, the absolute error
  scales more generally with $\max_t n_o(t)$). Fast-binding transients of width $5/\Lambda_e$ apply
  only where the fine bound pool must relax to a new QSS: $t \ge 5/\Lambda_0$ when uptake-active at
  $t = 0$ with $\theta_0 \ne \theta_{\text{qss}}$; $t \ge t_{\text{first}} + 5/\Lambda_{\text{first}}$
  when idle at $t = 0$ ($\Lambda_0 = 0$, so relaxation begins at first activation $t_{\text{first}}$);
  and $5/\Lambda_e$ after any uptake-active epoch switch that changes $K_{M,e}$. On passive-buffer
  epochs ($m_b > 0, m_i = 0$), E2 does not enforce $\Lambda \Delta t_e \ge 10$ (so $5/\Lambda_0$ may
  exceed the horizon), and the $2.0\,\varepsilon_{\text{node}}$ bound holds at **all** $t \ge 0$
  directly from mass conservation. Outside these fast-binding transients:
  - Outside and cell free-ligand trajectories:
    $\max_t |n_o^{\text{coarse}} - n_o^{\text{fine}}| / n_o(0) \le 2.0\,\varepsilon_{\text{node}}$ and
    $\max_t |n_c^{\text{coarse}} - n_c^{\text{fine}}| / n_o(0) \le 2.0\,\varepsilon_{\text{node}}$.
  - Bound-in-transit gap (all $t \ge 0$):
    $|(n_o + n_c)^{\text{coarse}} - (n_o + n_c)^{\text{fine}}| = |B(t) - B(0)| \le 2.0\,\varepsilon_{\text{node}}\,n_o(0)$.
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

## 5. Implementation, acceptance, and test coverage ([D462](DECISIONS.md))

- **Engine modules (host-side / definition-time only; zero device kernel edits):**
  - Representation contract & law: `src/cells/registry/representations.py` (`OperatorRepresentation`
    with `LEVEL_OF_DETAIL = True`) and `src/cells/laws/representations/site_uptake_saturable_sink.py`
    (`cells.operator_representation.site_uptake_saturable_sink@1`).
  - Registry, operator scopes, and composite lowering: `src/cells/registry/{ids,model_table,declarations}.py`,
    `src/cells/operators/{contract,site_occupancy,species_exchange}.py` (`represented_scopes`),
    `src/cells/definitions/pump_composite_spec.py` (static lowering + lossless `to_dict` round-trip),
    and `src/cells/models/pump_composite.py` (`representation_scope_errors`, `batch_signature`,
    `summarize`).
- **Independent acceptance ([D462](DECISIONS.md), D430, D454 A4):**
  - Qualified by independent two-phase acceptance (`VERDICT: PASS`) against sealed outside-process
    references (60-digit `Decimal` `R-qss` and SciPy `Radau`/`DOP853` `R-ode`, zero `cells`
    imports): $\varepsilon$-convergence ladder ($5\times 10^{-2}, 10^{-2}, 10^{-3}$, empirical OLS
    orders `0.993`–`0.994` inside `[0.85, 1.15]`), $\alpha/\nu$ scaling invariance, multi-epoch
    $(m_b, m_i)$ schedule transitions, shared-node collective bounds, static mixed-detail world,
    stiff coarse-`dt` relief, lossless `to_dict()` / checkpoint restart, `21/21` §4 named refusal
    codes, `6/6` planted failures **P1–P6** caught, and cold D148 static-absence verification
    (zero new state/layout leaves, 100% bitwise identity when `model.representations` is omitted).
  - Post-D462 contract hardening tightens E1 to include passive-buffer reduced epochs
    ($m_b > 0, m_i = 0$) and retain frozen bound pools across `active → idle` transitions, and
    tightens E3 to collective per-node
    $\delta_{\text{init,node}} + \text{switch\_bolus}_{\text{node}} \le \varepsilon_{\text{node}}$.
- **Test coverage (D224):** host-side contract, registry, refusal, and E1–E4 regression tests in
  `tests/unit/test_declarations.py`, `tests/unit/test_pump_composite_contract.py`, and
  `tests/unit/test_site_occupancy.py`, plus two compiled tier-2 tests
  `tests/unit/test_static_lod_site_sink_runs.py` (full reduction, stiff coarse-`dt` relief,
  checkpoint restart) and `tests/unit/test_static_lod_site_sink_mixed.py` (mixed-detail agreement,
  conservation, D148 absence, `REPRESENTATION_CONFLICT`).
