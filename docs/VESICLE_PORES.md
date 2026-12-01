# Vesicle pores: tension-driven opening, resealing, and rupture (FR-31, FR-39)

Status: **consolidated as-built design note (2026-11-30, [D454](DECISIONS.md) B3 item 4).**
Unifies the already-landed engine physics of **FR-31** (tension-driven pore nucleation and
rupture under a held or free-energy-derived tension) and **FR-39** (permeating lumen, linear
area elasticity, and deterministic open-pore leak/reseal/burst episodes) inside
`cells.model.assembly_lineages@2`.

This document is the canonical technical reference for the landed pore stack. It does not replace
the immutable pre-registration laws sheets or pre-code desk note:
- Pre-code desk note: [VESICLE_PORES_DESIGN.md](VESICLE_PORES_DESIGN.md) (`64e9f8e7`, tag
  `vesicle-pores-design-2026-11-22`; D286, D287).
- FR-31 Phase A laws sheet (frozen): [VESICLE_PORES_LAWS.md](VESICLE_PORES_LAWS.md) (`c79e8ca4`,
  tag `pores-laws-sheet-registered-2026-11-22`).
- FR-39 Phase B laws sheet (frozen, with amendments 1–5):
  [VESICLE_PORES_PHASE_B_LAWS.md](VESICLE_PORES_PHASE_B_LAWS.md) (`ff25949a` through `30a057a8`,
  tags `fr39-phase-b-laws-2026-11-28` and `fr39-phase-b-laws-amendment-{1..5}-2026-11-29`).
- Output record contracts: `validation/assembly_lineages_v2/FORMAT_PORES.md` and
  `validation/assembly_lineages_v2/FORMAT_RATE_EQUATIONS.md`.

---

## 1. Unified physical mechanism

One thermally activated pore-nucleation mechanism governs both requests (D287):

1. **Tension builds** on a closed spherical bilayer vesicle of zero-tension reference area
   $A_{\text{ref}} = q W / 2$ (from `cells.assembly_geometry.bilayer_geometry@1`, footprint
   $W = \sum_i k_i n_i$ in area quanta $q$). The membrane tension $\sigma$ comes from exactly one
   declared source per world:
   - an applied boundary tension hold (`cells.operator.tension_hold@1`, FR-31),
   - an inextensible osmotic lumen (`cells.free_energy.osmotic_lumen@1`, OL6 S3/S4), or
   - a compliant elastic bilayer coupled to a permeating lumen volume coordinate
     (`cells.assembly_mechanics.permeating_lumen@1` +
     `cells.assembly_mechanics.area_elasticity@1`, FR-39 Landing 1).
2. **A pore opens stochastically** on a vesicle-specific hazard clock
   ($H(t) = \int k_v(\sigma, A, T)\,dt$ reaching $E_c = -\ln u$, drawn from Threefry stream
   domain `7`, `pore`) by overdamped Kramers escape over the cavitation barrier
   $E(r) = 2\pi r \Gamma - \pi r^2 \sigma$ (`cells.assembly_hazard.pore_nucleation@1`).
3. **Fate diverges by declared mechanics:**
   - **Immediate rupture (FR-31 Phase A, OL6 S3/S4, FR-39 Landing 1):** when
     `cells.assembly_mechanics.pore_episode@1` is not declared, an opening immediately executes
     vesicle lysis (cause `pore`) through the family's release from the open state.
   - **Leak-and-reseal episode with rupture as the limit (FR-39 Landing 2):** when
     `cells.assembly_mechanics.pore_episode@1` is declared (in
     `cells.assembly_representation.rate_equations@1` under `lumen_volume: permeating`), the pore
     starts just past the barrier at $r_0 = r_c + \delta r$ and evolves deterministically under
     one shared line tension $\Gamma$ and membrane viscosity $\eta_m(T)$. Opening relieves strain
     ($A_{\text{proj}} = 4\pi R^2 - \pi r^2$) and leaks lumen solution and solutes. If tension
     relaxes so $\sigma r < \Gamma$, the pore shrinks and **reseals** on the armed downward
     crossing of $r_{\min}$, re-arming the clock at counter $c \leftarrow c + 1$ for repeated
     swell–burst–reseal cycles. If tension fails to relax and $r$ reaches $r_{\text{term}} = R/2$,
     the vesicle **ruptures** (cause `pore`) from its open state.
   - **Ceiling lysis:** OL5's registered threshold lysis ($\sigma = \sigma_{\max}$, cause
     `threshold`) remains active in all tension-from-$F$ worlds; whichever crossing occurs first
     acts.

---

## 2. Landed engine architecture and registered IDs

All laws are hosted by `cells.model.assembly_lineages@2` (`src/cells/models/assembly_lineages_v2/`)
and registered in `src/cells/registry/model_table.py` and `src/cells/registry/ids.py`. Worlds that
declare none of these laws execute unchanged, bit for bit.

| Registered ID | Interface | Module (`src/cells/...`) | Role & energy role | Landed in |
| --- | --- | --- | --- | --- |
| `cells.assembly_hazard.pore_nucleation@1` | `cells.assembly_hazard@1` | `models/assembly_lineages_v2/pore_nucleation.py` | Area-scaled Kramers pore-opening hazard; `passive` | FR-31 Phase A (`a9a67d06`) |
| `cells.operator.tension_hold@1` | `cells.assembly_operator@1` | `models/assembly_lineages_v2/tension_hold.py` | Applied constant tension $\sigma$ over `[start_s, end_s)`; work source (`source:tension_hold/<index>`) | FR-31 Phase A (`a9a67d06`) |
| `cells.assembly_mechanics.permeating_lumen@1` | `cells.assembly_mechanics@1` (`role="lumen"`) | `models/assembly_lineages_v2/permeating_lumen.py` | Volume coordinate $V$, ideal osmotic $F_{\text{lumen}}$, transmembrane water flow $J_w$; `passive` | FR-39 Phase B L1 (`cccd3ccf`) |
| `cells.assembly_mechanics.area_elasticity@1` | `cells.assembly_mechanics@1` (`role="elasticity"`) | `models/assembly_lineages_v2/area_elasticity.py` | One-sided linear stretch $F_{\text{el}}$ and $\sigma = K\max(0,\alpha)$; `passive` | FR-39 Phase B L1 (`cccd3ccf`) |
| `cells.assembly_mechanics.pore_episode@1` | `cells.assembly_mechanics@1` (`role="episode"`) | `models/assembly_lineages_v2/pore_episode.py` | Open-pore radius $r$, edge $F_{\text{edge}}$, leak-out $Q$, solute convection & diffusion, reseal/burst; `passive` | FR-39 Phase B L2 (`777bc319`) |

**Shared supporting modules:**
- `models/assembly_lineages_v2/pore_clock.py` — host-side pore clock for constant holds, exact
  rational endpoint comparisons (`Fraction` in `reaches`), opening bookings (`opening`,
  `opening_from_f`), release helper, same-time tie refusal, checkpoint clock records.
- `models/assembly_lineages_v2/pore_device.py` — device-side JAX pore clock for exact events
  with $\sigma$ from `cells.free_energy.osmotic_lumen@1` (OL6 S4, `b1981136`).
- `models/assembly_lineages_v2/rate_equations.py` — `cells.assembly_representation.rate_equations@1`
  using `cells.solver.rosenbrock_rodas4_dense@1` (`numerics/rosenbrock_dense.py`); hosts the
  quadrature pore clock (OL6 S3 / D309), permeating lumen + area elasticity (L1), and pore
  episodes + Amendment 5 rounding books (L2).
- `numerics/osmotic_water.py` — single shared home for `hydraulic_flow(conductance, availability,
  drive)` and `hydraulic_heat(scale, flow, drive)`, shared by `permeating_lumen@1` and
  `cells.operator.ideal_osmosis_linear_compliance_water@1` (zero duplication; composite water
  programs unchanged bit for bit).
- `models/assembly_lineages_v2/balance.py` — `pore_deviation`, `pore_verdict` (240 generic probe
  states, seed `20261125`, tolerance `1e-9` ln), and `pore_world_report`.
- `models/assembly_lineages_v2/streams.py` — stream domain `7` (`pore`), carrier word = vesicle
  key, counter = pore draw index starting at `0` (incremented on reseal).
- `models/assembly_lineages_v2/conventions.py`, `world.py`, `spec.py` — `lumen_volume: permeating`
  convention token, founder count ceiling `2^53` under `permeating` (vs `2^31 - 1` elsewhere), and
  all parse/cross-check refusals.

**Reused family laws:** `cells.assembly_geometry.bilayer_geometry@1`,
`cells.free_energy.ideal_mixing@1`, `cells.free_energy.osmotic_lumen@1`,
`cells.population.shared_pool@1`, and `cells.operator.shear_fission@1`.

---

## 3. Equations and declared parameters

Exact SI 2019 constants: $k_B = 1.380649 \times 10^{-23}\,\text{J/K}$,
$N_A = 6.02214076 \times 10^{23}\,\text{mol}^{-1}$, $R_{\text{gas}} = N_A k_B$, reference
temperature $T_{\text{ref}} = 298.15\,\text{K}$. Every declared parameter is a positive finite
`{value, provenance}` record.

### 3.1 Pore nucleation (`cells.assembly_hazard.pore_nucleation@1`)

For a circular pore of radius $r$ at membrane tension $\sigma$ and world temperature $T$, the
cavitation energy is $E(r) = 2\pi r \Gamma - \pi r^2 \sigma$, with barrier at $r_c = \Gamma/\sigma$,
height $E_c = \pi \Gamma^2 / \sigma$, and thermal tension scale
$\sigma_\beta = \pi \Gamma^2 / (k_B T)$ (Evans & Smith 2011; Evans et al. 2003).

The per-vesicle opening hazard scales with the zero-tension bilayer area $A = A_{\text{ref}} = qW/2$
(D287; Freeman, Wang & Weaver 1994):
$$k_v(\sigma, A, T) = A\,\nu_A\,\sigma^{1/2}\,T^{-3/2}\,\exp\!\left(-\frac{E_A}{R_{\text{gas}} T}\right)\exp\!\left(-\frac{\pi\Gamma^2}{\sigma k_B T}\right) \quad (\sigma > 0,\; A > 0;\; 0 \text{ otherwise}).$$

Membrane surface-shear viscosity and overdamped friction follow the molecular-scale Saffman–Delbrück
relation with constant $\Gamma$ (Filippov et al. 2003; Fitzgerald et al. 2023):
$$\eta_m(T) = \eta_{298}\,\frac{T}{298.15\,\text{K}}\,\exp\!\left[\frac{E_A}{R_{\text{gas}}}\left(\frac{1}{T} - \frac{1}{298.15\,\text{K}}\right)\right], \qquad \zeta(T) = 4\pi \eta_m(T).$$

**Event-pair detailed balance (U2 / D199 / D287):** opening to $r_c$ is paired with critical-pore
collapse at reverse rate $P = (\sigma_\beta \sigma)^{1/2}/\zeta(T)$ and site density
$$n_s = \frac{4\pi\,\eta_{298}\,\nu_A\,\exp\!\left(-E_A/(R_{\text{gas}}\cdot 298.15\,\text{K})\right)}{\pi^{1/2}\,\Gamma\,k_B^{-1/2}\,(298.15\,\text{K})}.$$
Then $\ln(k_v/P) = \ln(A n_s) - \sigma_\beta/\sigma = -(\Delta F_{\text{open}} - w_{\text{open}})/(k_B T)$
identically:
- Under a **held tension** (`tension_hold@1`): $w_{\text{open}} = \sigma\pi r_c^2 / (k_B T) = \sigma_\beta/\sigma$ (in $k_B T$), $\Delta F_{\text{open}} = 2\sigma_\beta/\sigma - \ln(A n_s)$.
- With **$\sigma$ from $F$** (`osmotic` or `permeating`): $w_{\text{open}} = 0$, $\Delta F_{\text{open}} = \sigma_\beta/\sigma - \ln(A n_s)$ (area relief enters $\Delta F$ to leading order in $r_c/R$).

**World declaration (`world.hazard`):** `nu_A` ($\text{m}^{-2}\,\text{s}^{-1}\,(\text{N/m})^{-1/2}\,\text{K}^{3/2}$), `gamma_N` ($\Gamma$, N), `E_A_J_per_mol` ($E_A$, J/mol), `eta_298_Pa_s_m` ($\eta_{298}$, $\text{Pa}\cdot\text{s}\cdot\text{m}$).
**Domain:** $\sigma \le \sigma_\beta/4$ (enforced on `sigma_N_per_m` for holds, and as $\sigma_{\max} \le \sigma_\beta/4$ when $\sigma$ comes from $F$).

### 3.2 Tension hold (`cells.operator.tension_hold@1`)

**Experiment declaration (`experiment.tension_holds`):** single entry `[{index, sigma_N_per_m, start_s, end_s}]` with `sigma_N_per_m > 0`, `start_s >= 0`, `end_s > start_s`. Holds every living vesicle at constant $\sigma$ on `[start_s, end_s)` as a work source paid by `source:tension_hold/<index>` into `tension_hold_work_kT`.

### 3.3 Continuous free energy, area elasticity, and permeating lumen (FR-39 Landing 1)

Under `lumen_volume: permeating` (`rate_equations@1` only), each living vesicle carries lumen
volume $V$ (integrated as molecular-scale coordinate $x = \rho_0 V$, $\rho_0 = N_A c_0$ in
$\text{m}^{-3}$) and optional open-pore radius $r$ (integrated as $r / r_{\min}$, $0$ when closed):
$$R = \left(\frac{3V}{4\pi}\right)^{1/3}, \qquad A_{\text{proj}} = 4\pi R^2 - \pi r^2, \qquad A_{\text{ref}} = \frac{qW}{2}, \qquad \alpha = \frac{A_{\text{proj}}}{A_{\text{ref}}} - 1.$$

The continuous free energy (in $k_B T$) is:
$$F_{\text{cont}}(n, V, r) = F_{\text{ideal}}(n) + F_{\text{lumen}}(N_L, V) + F_{\text{el}}(\alpha; A_{\text{ref}}) + C_{\text{close}} + \mathbf{1}_{\text{open}}\,\frac{2\pi r \Gamma}{k_B T},$$
with:
- **Lumen osmotic term** (`permeating_lumen@1`, matching `osmotic_lumen@1` with $V$ promoted to a coordinate):
  $$F_{\text{lumen}} = -N_L \ln x + \frac{c_{\text{ext}}}{c_0}\,x, \qquad \Delta\pi = -\frac{\partial F_{\text{lumen}}}{\partial V}\,k_B T = k_B T\!\left(\frac{N_L}{V} - N_A c_{\text{ext}}\right).$$
- **One-sided linear area elasticity** (`area_elasticity@1`; Idiart & Levin 2004; Kwok & Evans 1981):
  $$F_{\text{el}} = \frac{1}{2}\frac{K A_{\text{ref}}}{k_B T}\,\max(0,\alpha)^2, \qquad \sigma = K\max(0,\alpha), \qquad \frac{\partial F_{\text{el}}}{\partial V}\,k_B T = \frac{2\sigma}{R}.$$
  Because $\partial\sigma/\partial\alpha$ jumps at $\alpha = 0$, every crossing of $\alpha = 0$ restarts the integrator.
- **Transmembrane water flow** (`permeating_lumen@1`, via `numerics/osmotic_water.py`):
  $$\frac{dV}{dt} = J_w - \mathbf{1}_{\text{open}} Q, \qquad J_w = A_{\text{proj}}\,L_p\,(\psi_{\text{bath}} - \psi_{\text{lumen}}) = A_{\text{proj}}\,L_p\!\left(\Delta\pi - \frac{2\sigma}{R}\right),$$
  with dissipation $\dot{q}_w = J_w(\Delta\pi - 2\sigma/R)/(k_B T) \ge 0$.
- **Double limit:** as $L_p \to \infty$ and $K \to \infty$, $(V, \sigma)$ recovers `cells.free_energy.osmotic_lumen@1` ($V = \min(V_{\text{osm}}, V_{\text{sph}}(A_{\text{ref}}))$, $\sigma = \Delta\pi R/2$).

**Declarations (`world.mechanics`, ordered):**
1. `cells.assembly_mechanics.permeating_lumen@1`: `outside_osmolarity_mM` ($c_{\text{ext}}$, mM), `hydraulic_permeability_m_per_Pa_s` ($L_p$, $\text{m}/(\text{Pa}\cdot\text{s})$), `founder_reduced_volume` ($v_0 = V_0 / V_{\text{sph}}(A_{\text{ref}})$, initializing $V_0 = v_0 A_{\text{ref}}^{3/2}/(6\sqrt{\pi})$).
2. `cells.assembly_mechanics.area_elasticity@1`: `area_modulus_N_per_m` ($K$, N/m; version 1 requires a measured value from a read source, e.g. egg PC $0.140\,\text{N/m}$, Kwok & Evans 1981).

**Domain stops (`status = "outside_domain"`):** $\alpha > \alpha_{\max} = 0.05$ (`strain`), $\sum_s c_{s,\text{in}} > 0.25\,\text{M}$ (`dilute`); trial steps with $V \le 0$ are retried at $h/4$.

### 3.4 Open-pore episode (`cells.assembly_mechanics.pore_episode@1`, FR-39 Landing 2)

Declared as the optional third entry in `world.mechanics`. It shares the pore hazard's single
composition line tension $\Gamma$ (`gamma_N`, user ruling 28 Nov 2026) and membrane viscosity
$\eta_m(T)$ (`eta_298_Pa_s_m`, `E_A_J_per_mol`). One pore is open per vesicle at a time; while
open, $H$ is frozen at $E_k$ exactly and no second opening is drawn.

- **Opening start (at located $H = E_k$):** evaluated at closed-state tension $\sigma_{\text{open}}$
  (Amendment 1 G13),
  $$r_c = \frac{\Gamma}{\sigma_{\text{open}}}, \qquad \delta r = \left(\frac{k_B T}{\pi \sigma_{\text{open}}}\right)^{1/2}, \qquad r_0 = r_c + \delta r.$$
  Books $q_{\text{open}} = -\Delta F_{\text{open}} = \ln(A_{\text{ref}} n_s) - \sigma_\beta/\sigma_{\text{open}}$ ($w = 0$) and settling heat $q_{\text{settle}} = -(F_{\text{cont}}(r_0) - [F_{\text{cont}}(\text{closed}) + \Delta F_{\text{open}}])$, evaluated in cancellation-free local form:
  $$q_{\text{settle}} = \frac{\pi \sigma_{\text{open}}(r_0 - r_c)^2}{k_B T} - \ln(A_{\text{ref}} n_s) - \frac{K\pi^2 r_0^4}{2 A_{\text{ref}} k_B T} \quad (\text{when } \alpha(r_0) \ge 0).$$
  At $r_0 = r_c + \delta r$, $\pi\sigma_{\text{open}}(r_0-r_c)^2/(k_B T) = 1$, giving closed-form check F6.
- **Pore radius dynamics (Ryham, Berezovik & Cohen 2011, Eq. 1):**
  $$(2\eta_m(T) + C\eta_s r)\,\frac{dr}{dt} = \sigma r - \Gamma = -\frac{k_B T}{2\pi}\frac{\partial F_{\text{cont}}}{\partial r}.$$
- **Hydrostatic leak-out & solute transport (Karatekin et al. 2003; Idiart & Levin 2004; Sahu & Zwolak 2019):**
  $$Q = \frac{r^3\,\Delta p_L}{3\eta_s}, \qquad \Delta p_L = \frac{2\sigma}{R},$$
  $$J_{s,\text{conv}} = Q\,c_{s,\text{in}}, \qquad J_{s,\text{diff}} = G_D(r)\,D_s\,(c_{s,\text{in}} - c_{s,\text{out}}), \qquad G_D(r) = \left(\frac{h_m}{\pi r^2} + \frac{1}{2r}\right)^{-1} = \frac{2\pi r^2}{2h_m + \pi r}.$$
  Every lumen species exits/enters against its held bath place ($c_{s,\text{out}} > 0$), booking reservoir work $w_r = -\mu_{\text{bath},s}$ per molecule transferred.
- **Channel-by-channel dissipation ($\ge 0$ individually, in $k_B T/\text{s}$):**
  - Friction: $\dot{q}_{\text{fric}} = 2\pi(\sigma r - \Gamma)^2 / [(2\eta_m + C\eta_s r)\,k_B T]$.
  - Convection (Amendment 2 §A2.3 general form, valid for $c_{\text{ext}} \ge \sum_s c_{s,\text{out}}$, superseding the pre-amendment §4.3 equality):
    $$\dot{q}_{\text{conv}} = \frac{Q}{k_B T}\left[\Delta p_L + R_{\text{gas}} T \sum_s\!\left(c_{s,\text{in}}\ln\frac{c_{s,\text{in}}}{c_{s,\text{out}}} - c_{s,\text{in}} + c_{s,\text{out}}\right) + R_{\text{gas}} T\!\left(c_{\text{ext}} - \sum_s c_{s,\text{out}}\right)\right].$$
  - Diffusion: $\dot{q}_{\text{diff}} = \sum_s J_{s,\text{diff}}\ln(c_{s,\text{in}}/c_{s,\text{out}})$ (with $J_{s,\text{diff}}$ in molecules/s).
- **Resealing, burst, open-pore $\sigma_{\max}$ lysis, and domain stops:**
  - **Reseal:** first strict downward crossing of $r_{\min}$ after the guard is armed (armed at start if $r_0 \ge r_{\min}$, otherwise on the upward crossing of $r_{\min}$; Amendment 1 §A1.6). Books cancellation-free $q_{\text{reseal}} = -(F_{\text{cont}}(\text{closed}) - F_{\text{cont}}(r))$, removes pore, increments counter $c \leftarrow c + 1$, draws $E_{c+1} = -\ln u(7, \text{key}, c + 1)$, resets $H \leftarrow 0$, and restarts integration.
  - **Turn-back before arming:** downward crossing of $r_0$ before arming stops `outside_domain` (`turnback`).
  - **Burst (rupture limit):** upward crossing of $r_{\text{term}} = R/2$ releases the vesicle from its open state (cause `pore`). Within $\alpha \le 0.05$, complete strain relief occurs at $r = 2R\alpha^{1/2} \le 0.447 R < R/2$, so $R/2$ is reached only when tension fails to relax.
  - **$\sigma_{\max}$ lysis while open (lead ruling, 29 Nov 2026):** releases the vesicle from its open state with edge energy included (cause `threshold`, `open: true`).
  - **Reynolds bound:** $\text{Re} = \rho Q / (\pi r \eta_s) > \text{Re}_{\max}$ stops `outside_domain` (`reynolds`).
  - **Refined extrema (Amendment 1 G20):** peak radius ($\sigma r/\Gamma - 1 = 0$), largest $\text{Re}$, and largest $r/R$ are root-located on dense output without stopping or restarting integration.

**Declaration (`world.mechanics[2]`):** `aqueous_friction_C` ($C$, e.g. `8.085`), `solvent_viscosity_Pa_s` ($\eta_s$, $\text{Pa}\cdot\text{s}$), `membrane_thickness_m` ($h_m$, m), `reseal_radius_m` ($r_{\min} < R_0/2$, m), `liquid_density_kg_per_m3` ($\rho$, $\text{kg/m}^3$), `reynolds_max` ($\text{Re}_{\max}$), and `diffusivity_m2_per_s` (`{species: {value, provenance}}` covering exactly the lumen species).

---

## 4. Clocks, representations, and compatibility matrix

| Tension source | Exact events (`runner.py` / `population.py`) | Deterministic (`rate_equations@1`) | Pore outcome | Checkpoints |
| --- | --- | --- | --- | --- |
| Held (`tension_hold@1`) | **Admitted:** host clock (`pore_clock.py`), exact rational endpoints (`reaches`), area-changing chemistry refused | **Admitted:** quadrature clock (`rate_equations.py`, D309 bound), area-changing chemistry refused (T2) | Immediate rupture (`pore`) | Exact-event population only (`pores` in host doc) |
| Osmotic (`osmotic_lumen@1`) | **Admitted (OL6 S4):** device clock (`pore_device.py`), $\sigma_{\max} \le \sigma_\beta/4$, area changes admitted | **Admitted (OL6 S3):** quadrature clock (D309 bound), $\sigma_{\max} \le \sigma_\beta/4$, area changes admitted | Immediate rupture (`pore`) or $\sigma_{\max}$ (`threshold`) | Exact-event population only (`pore_clocks` in host doc) |
| Elastic (`permeating_lumen@1` + `area_elasticity@1`) | **Refused by name** (D287: exact kernel has no volume coordinate) | **Admitted (FR-39 L1):** quadrature clock (D309 bound), $\sigma_{\max} \le \sigma_\beta/4$ | Immediate rupture (`pore`), $\sigma_{\max}$ (`threshold`), or `outside_domain` | **Unbuilt** |
| Elastic + `pore_episode@1` | **Refused by name** (D287) | **Admitted (FR-39 L2):** quadrature clock frozen at $E_k$ while open, re-armed on reseal | Reseal (cycles), burst at $R/2$ (`pore`), $\sigma_{\max}$ (`threshold`), `outside_domain`, or `open at horizon` | **Unbuilt** |

**Key clock & interaction invariants:**
- **Twin-step / twin-draw identity:** stream domain `7` is orthogonal to chemistry/schedule streams, and in `rate_equations@1` the clock $H$ stays out of step selection (`rosenbrock_dense.quadrature`). A pore world therefore shares every chemistry draw (exact events) or accepted step (`rate_equations@1`) bit for bit with its pore-free twin until the first opening.
- **Deterministic clock error guard (D309):** every accepted step enforces $|U^H| \le 10^{-10} + 2\times 10^{-3}|\Delta H|$ per closed living vesicle, or the run is refused. For fast-rising hazards (R1), this requires `rtol = 1e-13` (the floor of `RTOL_RANGE = (1e-13, 1e-3)`).
- **Same-time tie refusal (FR-20):** simultaneous pore crossings or a crossing coinciding with a scheduled stop is refused (exact float64 equality on host clock; `clock_instants.same_instant` 4-ulp band in `rate_equations@1`).
- **Shear fission (`shear_fission@1`):** under `permeating`, admission reads $v = V/V_{\text{sph}}(A_{\text{ref}}) \le k^{-1/2}$ and splits $V$ by the mean ($V/k$ per daughter, last takes complement); a shear arriving while a pore is open is refused with outcome `refused_open_pore`.
- **Refused combinations (by name in version 1):** `tension_holds` beside `osmotic` or `permeating`; multiple/overlapping holds; `permeating` beside `prescribed_shell@1`, serial `transfer`, `size_threshold_division@1`, `potential_change@1`, FR-47 washes/E2/inner-face sites, or FR-56 `thermal_rows`; `pore_nucleation@1` beside FR-56 `thermal_rows`; `pore_episode@1` without `pore_nucleation@1` or with a finite bath for any lumen species.

---

## 5. Conserved accounting and pre-run structural checks

Every run enforces four conservation/thermodynamic checks before returning:

1. **Energy closure:** $F_{\text{cont}}(t) - F_{\text{cont}}(0) = W(t) - Q(t) - S(t)$ at every row, where $W$ sums reservoir work (continuous + releases), `tension_hold_work_kT` (if held), shear work, and schedule work; $Q$ sums continuous dissipation (chemistry + water + friction + convection + diffusion) and event heats ($q_{\text{open}}, q_{\text{settle}}, q_{\text{reseal}}, q_{\text{release}}$); $S$ sums sinks. In `rate_equations@1`, residual $\le 100\,\text{rtol}\max(1, |Q_c|+|W_c|+B) + 64\varepsilon(|F(t)|+|F(0)|+B)$ ($\varepsilon = 2^{-52}$). On immediate rupture, $\Delta F_{\text{open}}$ cancels across $q_{\text{open}} + q_{\text{release}}$, so the ledger closes for any $\eta_{298}$.
2. **Second law per channel:** chemical steps, water flow, pore friction, pore convection, and pore diffusion each verify non-negative dissipation individually at every accepted state.
3. **Moiety conservation and volume book:**
   - Moieties: $T_m(t) = \sum_i a_{m,i} n_i(t) - \sum_i a_{m,i}\,\text{supplied}_i(t) + \text{out}_m(t)$.
   - Volume (`permeating`): $\sum_{\text{living}} V(t) + V_{\text{released}}(t) + \mathbf{1}_{\text{episode}}\int Q\,dt - \sum V(0) = \int J_w\,dt$.
   - Tolerance: fixed `1e-12` relative everywhere except `pore_episode@1` worlds, where Amendment 5 §A5.1 bounds each linear book by $\max(10^{-12}, \varepsilon(4N + 2n_c) S)$ ($N$ accepted steps, $n_c$ terms, $S$ maximum relative magnitude) to match six half-ulp RODAS4 stage roundings per step without masking genuine leaks (verified with $2\times$-bound planted defects).
4. **Pre-run structural checks (fail-closed `ConfigError`):**
   - `balance.pore_verdict()` + `balance.pore_world_report()`: $\ln k_v - \ln P + (\Delta F - w)/(k_B T) = 0$ to `1e-9` ln on 240 random states (`seed = 20261125`) and the world's own parameters.
   - Permeating world check (`rate_equations.py`): verifies water drive against $-k_B T\,\partial F_{\text{cont}}/\partial V$ by autodiff and finite difference across $\alpha = 0$, and $J_w\cdot\text{drive} \ge 0$.
   - Episode world check (`rate_equations.episode_check`): verifies the radius ODE against $-k_B T\,\partial F_{\text{cont}}/\partial r$ and ties $\dot{q}_{\text{fric}} + \dot{q}_{\text{conv}} + \dot{q}_{\text{diff}}$ to autodiff gradients of $F_{\text{cont}}$ (to `1e-9`), guarding the ideal-lumen assumption without barring membrane excess terms (`regular_mixing@1`).

---

## 6. Qualified regimes, tags, and acceptance verdicts

| Stage | Landed commit / tag | Verification / acceptance scope | Verdict & key disclosures |
| --- | --- | --- | --- |
| **FR-31 Blind test** | `6d718ae2` (`pores-predictions-registered-2026-11-22`), `a6acbc27` (`pores-blind-test-scored-2026-11-22`, D298) | Fitted on 6 Karal & Yamazaki 2015 Fig. 2a rows (`25, 32 °C × 7.0, 7.5, 8.0 mN/m`; $\Gamma = 10.971\,\text{pN}$, $\ln C = 29.030$, fixed $E_A = 27\,\text{kJ/mol}$). Blind Set 1 (other temperatures) & Set 2 (Shibly et al. 2016 osmotic holds) | **Passed (D298):** Set 1 two-sided **5/5** (3 in-range, 2 extrapolated; unscored 12 °C point $+0.287$ vs $\tau = 0.264$); Set 2 one-sided (weak) **5/5**. Disclosed: wide tolerance ($t_{0.975,2}=4.303$, $\tau \approx 0.25$ in $\ln k$), in-sample misfit at 7.5 mN/m ($\chi^2 = 98.58$, 4 dof), and premises (first rupture = first opening; equal sizes for Set 2). |
| **FR-31 Phase A engine** | `a9a67d06` (`pores-phase-a-landed-2026-11-22`), exact endpoints `0a1c1b0d` (`pores-endpoint-exact-landed-2026-11-22`) | Host clock, `pore_nucleation@1`, `tension_hold@1`, pair check, checkpoints, exact rational endpoint cutoffs | **Landed & gated:** OL invariance + `probes2` bitwise; crossrev 11/11, G1 113/113, tiers 1+2 0 changed. |
| **OL6 S3/S4 + D309 + Protocol D v2** | `8b2ad021` (`ol6-s2-s3-landed-2026-11-23`), `b1981136` (`ol6-s4-landed-2026-11-23`), `8d8c8260` (`ol6-clock-bound-landed-2026-11-23`), `ol6-protocol-d-v2-registered-2026-11-24` | Deterministic quadrature clock (`rate_equations@1`), exact-event device clock (`pore_device.py`), paired exact-vs-deterministic world D7 ($\sigma$ from `osmotic_lumen@1`) | **Passed (D368, development label lifted D393):** D7 384/384 paired openings (mean $z = -0.15$, RMS ratio $0.2385$, max clock bound fraction $0.389$, $n_{\min} = 98$), plants P-D1–P-D8 caught. |
| **FR-39 Phase B Landing 1** | `cccd3ccf` (`fr39-phase-b-landing-1-landed-2026-11-29`; test split `9a5f582c`, `fr39-l1-test-split-landed-2026-11-29`; D433, D434) | Independent non-builder acceptance **A1** against code-blind references on R1-swell (egg PC, $K=0.140\,\text{N/m}$, $\Gamma=14.2\,\text{pN}$, $384 \times 4$ founders, $N=1{,}536$, `rtol=1e-13`) | **Accepted (D434):** all 19 opening quantile counts inside $10^{-5}$ bands; every vesicle opening within D309's $\delta t_H + e_t$; founder swelling within bands; plants P1–P3 caught. Decade repeat not admitted at `rtol` floor (§A1.3); slot cap reduced $32 \to 4$ per §A1.1. |
| **FR-39 Phase B Landing 2** | `777bc319` (`fr39-phase-b-landing-2-landed-2026-11-30`; D436, D444) | Independent non-builder acceptance **A2** against code-blind references under Amendment 5 (`30a057a8`) on R1-episode (128 single-lineage 300 s runs, conditioned per opening, `rtol=1e-13`) | **Accepted (D444):** **128/128** honest runs pass (zero first-check failures); plants Q1–Q6 caught by named checks; Amendment 5 linear books & $2\times$-bound plants verified. Decade repeat not admitted at `rtol` floor (§A1.3). |

**Scope caveat on $\Gamma$:** pure DOPC kinetic rupture fits give $\Gamma \approx 11.0\text{–}11.5\,\text{pN}$
(FR-31 fit; Evans et al. 2003), whereas electroporation closure gives $27.7 \pm 2.5\,\text{pN}$
(Portet & Dimova 2010). Under the one-$\Gamma$-per-composition rule, a DOPC episode world using
the kinetic $\Gamma$ closes slower than electroporation measurements imply (`VESICLE_PORES_PHASE_B_LAWS.md` §5.4).

---

## 7. Unit test coverage

- `tests/unit/test_assembly_lineages_v2_pores.py` — Phase A closed forms, 6-point fit, refusals, host clock (single-lineage & population, idle/running), exact rational endpoints, pair check, rung-P checkpoints.
- `tests/unit/test_assembly_lineages_v2_pores_device.py` & `test_assembly_lineages_v2_pores_device_population.py` — exact-event device clock with $\sigma$ from `osmotic_lumen@1`, twin draw identity, population checkpoints.
- `tests/unit/test_assembly_lineages_v2_rate_equations_pores.py` — `rate_equations@1` held & osmotic pore clocks, twin step identity, daughter birth draws, D309 relative bound, D7 50 nm world.
- `tests/unit/test_assembly_lineages_v2_permeating_lumen.py` & `test_assembly_lineages_v2_permeating_lumen_worlds.py` — R1 swelling, twin step identity, 32-slot population, stiff double limit (`R1-limit`), floppy shear split, dilute/strain domain stops, composed chemistry world, mechanics self-check plants.
- `tests/unit/test_assembly_lineages_v2_pore_episode.py` & `test_assembly_lineages_v2_pore_episode_stops.py` — single-episode independent `solve_ivp` check (extrema, rows, channel heats/leaks, F6 `q_settle`, `q_reseal`, clock freeze & re-arm, `refused_open_pore` shear), ideal-lumen convective check plants, planted burst, planted Reynolds stop, Amendment 5 linear-book $2\times$-bound plants, turn-back stop, 2-slot population.
- `tests/unit/test_assembly_lineages_v2_spec.py` — parse round-trips and named refusals for `permeating_lumen@1`, `area_elasticity@1`, `pore_episode@1`, and `2^53` founder ceiling.
- `tests/unit/test_assembly_lineages_v2_registration.py` & `validation/assembly_lineages_v2/fr39_d327_probe.py` — registry declarations, U2 structural checks, and D327 composition-matrix parse coverage.

---

## 8. Remaining follow-on boundaries (unbuilt)

Everything below is **unbuilt** in `src/cells/` and must not be assumed available without a
separate scoped build and verification:

1. **FR-39 Phase B′ (experimental comparison):** registered comparison against Oglęcka et al. 2014
   (Fig. 5, ~1 s closures in phase-separating GUVs) and Chabanon et al. 2017 (Fig. 4, stepwise
   cargo loss). Neither paper was fetched or registered in version 1 (D430 item 5, D432).
2. **Two-regime area elasticity (thermal undulations + direct stretch):** unbuilt; awaits
   Rawicz et al. 2000 in full (`VESICLE_PORES_PHASE_B_LAWS.md` §3.6), which will also supply
   measured stretch moduli for individual diacyl PCs (beyond egg PC) and read `kappa_kT` from
   `bilayer_geometry@1`.
3. **FR-31 follow-ons (Phase B / extended tension protocols):**
   - multiple/stepped tension holds and tension ramps (`tension_hold.py` currently refuses >1 hold);
   - area-changing membrane chemistry under a held tension (currently refused because `tension_hold@1` books work only at opening, not on $\sigma\,dA$ per chemical step);
   - transient open pores under a held tension or pipette suction relaxation (Moroz & Nelson 1997; `tension_holds` currently refuses `lumen_volume: permeating`);
   - high-tension precursor regime ($\sigma > \sigma_\beta/4$, Evans & Smith Appendix B.3);
   - temperature-dependent line tension $\Gamma(T)$ and composition with FR-56 `thermal_rows`.
4. **Tighter deterministic pore clock control:** keeping $H$ out of step selection preserves the
   twin-step identity at the cost of forcing `rtol = 1e-13` (precluding finer decade repeats and
   capping A1 populations at 4 slots). Adding $H$ to step selection or a hazard-rise step cap is a
   logged follow-up (`VESICLE_PORES_PHASE_B_LAWS.md` §A1.3).
5. **Checkpoints/resume for `cells.assembly_representation.rate_equations@1`:** unbuilt for all
   deterministic runs, including permeating and episode worlds (`checkpoints.py` covers
   exact-event populations only).
6. **Non-ideal / finite-bath / multi-pore extensions:** concentrated lumens ($\sum c_{\text{in}} > 0.25\,\text{M}$, awaiting read osmotic coefficients), finite baths or serial transfers for pore-crossing species, $L_p(T)$ temperature dependence, concentration-dependent $\eta_s$, floppy-vesicle geometry ($\alpha \le 0$), and multiple simultaneous pores.
7. **Library pages (`docs/library/`):** plain-language pages for the five landed pore/mechanics
   laws have not yet been generated.
8. **Targeted unit-test hardening (logged follow-up):** open-pore $\sigma_{\max}$ lysis (`cause == "threshold"`, `open == True`), multi-cycle repeated reseal/re-opening (`counter >= 1`), `"open at horizon"` fate, immediate `r_0 >= r_min` arming, floppy-branch `settle_heat`/`reseal_heat` helpers, and cross-slot isolation in population episode tests.
