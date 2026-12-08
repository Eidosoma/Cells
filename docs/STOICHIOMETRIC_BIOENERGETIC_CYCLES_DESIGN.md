# General Affine-Stoichiometry `CycleForm` and Bioenergetic Membrane Cycle Laws (FR-82)

This design note (D142) specifies two related extensions to the membrane cycle subsystem
(`cells.kind.transporter@1` and `src/cells/laws/cycles/forms.py`):

1. **Integer-valued `Affine` counts in `CycleForm.modes`** so a single declarative cycle law can
   express parameterized stoichiometries of the form $\nu_k(p) = s \, p + b$ with exact integer
   $s \neq 0$, exact integer $b$, and an integer population parameter $p$, closing the declared limit
   of `cells.cycle.proton_coupled_atp_synthesis_cycle@1` (where $n_A = 3$ was fixed because
   $n_A - 1$ could not be written as a mode count).
2. **Four general, neutral-named, Frame-B reversible detailed-balance bioenergetic cycle laws**,
   taking all standard chemical potentials solely from `species_registry` and carrying zero hardcoded
   biochemical constants (D144):
   - `cells.cycle.proton_coupled_atp_synthase_stoichiometric@1`
   - `cells.cycle.nadh_quinone_oxidoreductase_nonpumping@1`
   - `cells.cycle.quinol_oxygen_proton_cycle@1`
   - `cells.cycle.pep_sugar_phosphotransferase@1`

---

## 1. Integer-Valued `Affine` Stoichiometry in `CycleForm`

### 1.1 Motivation

Previously, `CycleForm.modes` admitted only:
- exact integer literals (`int`, excluding `bool`), or
- bare / negated integer parameter names (`"p"` or `"-p"`),

while `Affine(parameter, scale, offset)` was restricted to real-valued exponents in `MonomialForm`.
This prevented any single declarative law from coupling a parameterized number of translocated ions
$n_H$ to a scalar chemical proton term on the same side — for example, base-form $\text{F}_1\text{F}_0$
ATP synthesis:
$$\text{ADP}^{3-}(N) + \text{HPO}_4^{2-}(N) + n_H\,\text{H}^+(P) \rightleftharpoons \text{ATP}^{4-}(N) + (n_H - 1)\,\text{H}^+(N) \quad (+\,\text{H}_2\text{O}),$$
whose proton counts are $\nu_{\text{H}@P} = -n_H$ and $\nu_{\text{H}@N} = +1\cdot n_H - 1 = \text{Affine}(\text{"n\_H"}, 1, -1)$.

### 1.2 Contract and Validation Rules

An entry $c$ in a mode's count tuple is admitted if and only if one of the following holds:

1. **Exact integer literal:** `isinstance(c, int) and not isinstance(c, bool)`.
2. **Bare or negated integer parameter:** `isinstance(c, str)`, stripping a single optional leading
   `"-"` yields the name of a declared `Parameter` with `integer=True`.
3. **Exact integer `Affine`:** `isinstance(c, Affine)` where:
   - `c.parameter` is the name of a declared `Parameter` with `integer=True`,
   - `c.scale` is a nonzero exact `int` (`isinstance(c.scale, int) and not isinstance(c.scale, bool) and c.scale != 0`), and
   - `c.offset` is an exact `int` (`isinstance(c.offset, int) and not isinstance(c.offset, bool)`).

Real-valued `Affine` instances (float `scale` or `offset`, or non-integer `parameter`) remain
admitted only as real exponents in `MonomialForm` and are refused in `modes` with the existing
count-validation failure message. Diagram forms (`kinetics="diagram"`) continue to require literal
integer counts because their edge orders are static integers checked structurally by Wegscheider's
condition at registration.

### 1.3 Exact Integer Resolution and Parse-Time Checks

At population parse and layout construction (`forms.resolve(form, values)`):

- Every named or `Affine` count checks that the bound parameter value is finite, non-boolean, and
  an exact integer (`float(v) == round(float(v))`), raising `ValueError` otherwise.
- An `Affine(p, s, b)` evaluates in exact integer arithmetic to
  $$\nu = s \cdot \mathrm{int}(\mathrm{round}(v_p)) + b \in \mathbb{Z}$$
  and enters `cycle_nu` as `np.int64` (cast to `float64` in the layout array exactly as before).
- In `transporter._check_population`:
  - Every resolved mode must change at least one row (`np.any(row_counts != 0)`), refusing degenerate
    all-zero modes at the declared parameters while permitting individual rows (such as $\text{H}^+@N$
    at $n_H = 1$ in ATP synthase or $\text{H}^+@N, \text{H}^+@P$ at $n_H = 0$ in uncoupled quinol
    oxidase) to resolve to zero.
  - Exact charge conservation across all rows is verified on the resolved integer counts:
    $$\sum_k z_{\text{role}(k)} \, \nu_{m,k} = 0.$$
  - Electroneutrality (`law.electroneutral`) is verified on the resolved P-side charge transfer:
    $$q_m = \sum_{k : \text{end}(k) = P} z_{\text{role}(k)} \, \nu_{m,k} = 0.$$

### 1.4 Cross-Cutting Consumers and Zero-Diff Guarantee (D148)

Every subsystem reading `cycle_changes(law)` handles `Affine` counts consistently without
introducing cross-layer imports:

- **`src/cells/registry/laws.py`:** Duck-types integer `Affine` counts (`_affine_count`) without
  importing `cells.laws.cycles.forms`; exposes `count_parameter(value)` and
  `resolve_count(value, parameters)`.
- **`src/cells/registry/kind_registry.py`:** `law_count_names(law)` extracts parameter names from
  both string and `Affine` counts so `kind_role_species` requires every count parameter to be bound.
- **`src/cells/kinds/transporter.py`:** `role_species` extracts parameter names from `forms.Affine`
  counts via `forms.count_parameter`. All other hooks (`_counts`, `_population_initial`,
  `_end_chemistry_rows`, `_rows`, `cycle_checks`, `standard_free_energies`, `label_conversions`,
  `label_refusals`, `view_sets`) already resolve through `forms.resolve`.
- **`src/cells/registry/species_registry.py`:** `entity_modes` resolves `Affine` counts via
  `law_registry.resolve_count`, so both `check_moieties` (exact `Fraction` conservation) and
  `_closure_mover_errors` (base-form `mode_errors` charge conservation at `cells.binding.rapid_binding@1`
  closures) evaluate the exact integer counts for every population.
- **`src/cells/registry/declarations.py` & `scripts/library_pages.py`:** `CycleForm.changes()`
  preserves `Affine` counts as data; `_json` serializes them to
  `{"offset": b, "parameter": p, "scale": s}`; `scripts/library_pages.py` renders them cleanly as
  algebraic expressions (e.g., `` `n_H - 1` ``).
- **D148 zero-jaxpr-diff invariance:** No traced kernel in `forms.py` or `transporter.py` changes.
  All existing fixed-count and bare-parameter-count cycle laws produce identical layout shapes,
  values, and compiled JAX programs (`0` jaxpr diff).

---

## 2. Thermodynamic Closure of the Four Bioenergetic Membrane Cycle Laws

All four laws run on `cells.kind.transporter@1` with:
- `kinetics="monomial"` (one-sided thermodynamic domain $x \le 80$, avoiding spurious refusals on
  strongly exergonic bioenergetic drives where $x \ll -80$ such as $\text{O}_2$ reduction),
- `reads=("cells.binding.rapid_binding@1",)` and `forms="base"` (Frame B: every move is written in
  explicit base forms and every proton is counted explicitly, preserving exact totals and speciation
  free energy $G^*$ under `cells.binding.rapid_binding@1`),
- `material_term="material_term"` on all four laws, plus `stage_term="stage_term"` on the two
  electrogenic proton-translocating laws and `electroneutral=True` on the two non-electrogenic laws,
- **zero hardcoded standard free energies** (`log_k=0.0`, no `CitedConstant` or `RateConstant`):
  every standard chemical potential $\mu_s^\circ / RT$ comes exclusively from `species_registry`.

For every mode, the cycle kind computes the dimensionless reaction-transport free energy
$$x = \frac{\Delta G}{RT} = g^\circ + \sum_k \nu_k \ln c_k - q \psi, \qquad
g^\circ = \sum_s \Delta_s \left(\frac{\mu_s^\circ}{RT} - \ln c_0\right), \qquad
\psi = \frac{F(\phi_N - \phi_P)}{RT},$$
where $\Delta_s = \sum_{k : \text{species}(k)=s} \nu_k$ is the net chemical stoichiometry of species
$s$ across both ends, $q = \sum_{k : \text{end}(k)=P} z_k \nu_k$ is the elementary charge moved from
$N$ to $P$ per forward cycle, and the proton-motive force (P less N) is
$$\Delta p = (\phi_P - \phi_N) + \frac{RT}{F} \ln \frac{[\text{H}^+]_P}{[\text{H}^+]_N}
= -\frac{RT}{F}\left(\psi + \ln \frac{[\text{H}^+]_N}{[\text{H}^+]_P}\right).$$

With capacity $k \ge 0$ (fmol cycles/s), scheduled availability $a \in [0, 1]$, and strictly positive
dimensionless kinetic prefactor $S > 0$, the cycle kind evaluates
$$J^+ = k \, a \, S, \qquad J^- = J^+ e^x, \qquad J = J^+ - J^- = J^+(1 - e^x).$$
Consequently, for all positive concentrations, all voltages $\psi$, and all declared parameters:
1. **Exact local detailed balance:** $J^+ / J^- = e^{-x}$ identically.
2. **Exact thermodynamic equilibrium:** $J = 0 \iff x = 0 \iff \Delta G = 0$.
3. **Non-negative entropy production:** $\dot{Q} = -RT \, J \, x \ge 0$ identically, with zero
   unexplained external work (no held rows are required, so metabolic work is zero unless a
   definition explicitly holds neutral boundary rows).
4. **Zero-concentration regularity (non-proton rows):** Every law's $S$ is constructed so that
   neither $J^+$ nor $J^- = J^+ e^x$ develops a $1/0$ singularity as any non-proton substrate or
   product vanishes. Positive aqueous $[\text{H}^+] > 0$ is guarded by the monomial positivity and
   $x \le 80$ domain checks (since $J^-$ scales as $[\text{H}^+]_P^{-n_H/2}$ on
   `cells.cycle.proton_coupled_atp_synthase_stoichiometric@1`, $[\text{H}^+]_N^{-1}$ on
   `cells.cycle.nadh_quinone_oxidoreductase_nonpumping@1`, and $[\text{H}^+]_N^{-n_H/4}$ on
   `cells.cycle.quinol_oxygen_proton_cycle@1` when $n_H > 0$).

---

### 2.1 `cells.cycle.proton_coupled_atp_synthase_stoichiometric@1`

- **Mechanism:** General reversible $n_H$-proton-coupled $\text{F}_1\text{F}_0$ ATP synthase.
- **Stoichiometry (Frame B, mode `"synthesis"`):**
  $$\text{ADP}^{3-}(N) + \text{HPO}_4^{2-}(N) + n_H\,\text{H}^+(P) \rightleftharpoons \text{ATP}^{4-}(N) + (n_H - 1)\,\text{H}^+(N) \quad (+\,\text{H}_2\text{O})$$
  - Roles: `ADP (-3)`, `Pi (-2)`, `ATP (-4)`, `H (+1)`.
  - Rows: `ADP@N`, `Pi@N`, `ATP@N`, `H@N`, `H@P`.
  - Counts: `(-1, -1, +1, Affine("n_H", 1, -1), "-n_H")`, with integer `n_H` in $[1, 8]$ (covering
    mitochondrial $n_H = 3$, bacterial/chloroplast $n_H = 4$, and arbitrary rotor gears $1 \dots 8$).
  - Charge balance: $(-3)(-1) + (-2)(-1) + (-4)(+1) + (+1)(n_H - 1) + (+1)(-n_H) = 0$.
  - Atom balance: $\text{C}_{10}\text{H}_{12}\text{N}_5\text{O}_{10}\text{P}_2^{3-} + \text{HPO}_4^{2-} + n_H\,\text{H}^+ \rightleftharpoons \text{C}_{10}\text{H}_{12}\text{N}_5\text{O}_{13}\text{P}_3^{4-} + (n_H - 1)\,\text{H}^+ + \text{H}_2\text{O}$
    conserves C (10), H ($13 + n_H$), N (5), O (14), and P (3).
  - Translocated charge: $q = -n_H$ ($n_H$ protons move from $P$ to $N$).
- **Free energy:**
  $$x = \frac{\Delta G_{\text{ATP,syn}}}{RT} - n_H \frac{F\,\Delta p}{RT}, \qquad
  \frac{\Delta G_{\text{ATP,syn}}}{RT} = g^\circ + \ln\frac{[\text{ATP}^{4-}]_N}{[\text{ADP}^{3-}]_N [\text{HPO}_4^{2-}]_N [\text{H}^+]_N}.$$
- **Kinetics** (`standard_state_mM = 1.0`, positive parameters `K_ADP_mM`, `K_Pi_mM`, `K_ATP_mM` in mM):
  $$S = \left(1 + \frac{K_{\text{ADP}}}{[\text{ADP}]_N}\right)^{-1}
        \left(1 + \frac{K_{\text{Pi}}}{[\text{Pi}]_N}\right)^{-1}
        \left(1 + \frac{[\text{ATP}]_N}{K_{\text{ATP}}}\right)^{-1}
        \left(1 + \left(\frac{[\text{H}^+]_N}{[\text{H}^+]_P} e^\psi\right)^{n_H/2}\right)^{-1}.$$
  Here $S \in (0, 1)$ everywhere; the nucleotide/phosphate factors cancel the $1/([\text{ADP}][\text{Pi}])$
  pole and multiply $[\text{ATP}]$ in $J^- = J^+ e^x$ so both synthesis ($x < 0$) and hydrolysis
  ($x > 0$) are saturable and nonsingular as any non-proton substrate or product ($[\text{ADP}]_N$,
  $[\text{Pi}]_N$, or $[\text{ATP}]_N$) vanishes (while positive aqueous $[\text{H}^+] > 0$ is
  guarded by the monomial positivity and $x \le 80$ domain checks, since
  $J^- \propto [\text{H}^+]_P^{-n_H/2}$); the PMF factor uses `Affine("n_H", ±0.5, 0.0)` to form a
  dimensionless symmetric translocation barrier that approaches $1$ at physiological forward PMF.
- **Step terms:** `stage_term="stage_term"`, `material_term="material_term"`.

---

### 2.2 `cells.cycle.nadh_quinone_oxidoreductase_nonpumping@1`

- **Mechanism:** General reversible non-proton-pumping type-II NADH:quinone oxidoreductase (NDH-2).
- **Stoichiometry (Frame B, mode `"oxidation"`):**
  $$\text{NADH}^{2-}(N) + \text{Q}(N) + \text{H}^+(N) \rightleftharpoons \text{NAD}^-(N) + \text{QH}_2(N)$$
  - Roles: `NADH (-2)`, `Q (0)`, `NAD (-1)`, `QH2 (0)`, `H (+1)`.
  - Rows: `NADH@N`, `Q@N`, `NAD@N`, `QH2@N`, `H@N` (all chemistry at $N$).
  - Counts: `(-1, -1, +1, +1, -1)`.
  - Charge balance: $(-2)(-1) + 0(-1) + (-1)(+1) + 0(+1) + (+1)(-1) = 0$.
  - Atom / electron balance: 2 electrons and 2 hydrogen atoms (1 hydride from NADH + 1 scalar
    $\text{H}^+$ from $N$) reduce $\text{Q}$ to $\text{QH}_2$; pyridine and quinone moieties are
    conserved.
  - Translocated charge: $q = 0$ (`electroneutral=True`).
- **Free energy:**
  $$x = g^\circ + \ln\frac{[\text{NAD}^-]_N [\text{QH}_2]_N}{[\text{NADH}^{2-}]_N [\text{Q}]_N [\text{H}^+]_N}.$$
- **Kinetics** (`standard_state_mM = 1.0`, positive parameters `K_NADH_mM`, `K_Q_mM` in mM):
  $$S = \left(1 + \frac{K_{\text{NADH}}}{[\text{NADH}]_N}\right)^{-1}
        \left(1 + \frac{K_{\text{Q}}}{[\text{Q}]_N}\right)^{-1} \in (0, 1).$$
  Both $J^+$ and $J^- = J^+ e^x$ are nonsingular as any non-proton reactant or product
  ($[\text{NADH}]_N$, $[\text{Q}]_N$, $[\text{NAD}]_N$, or $[\text{QH}_2]_N$) vanishes (while
  positive aqueous $[\text{H}^+]_N > 0$ is guarded by the monomial positivity and $x \le 80$ domain
  checks, since $J^- \propto [\text{H}^+]_N^{-1}$), and $\partial J / \partial \psi \equiv 0$.
- **Step terms:** `material_term="material_term"`, `electroneutral=True`.

---

### 2.3 `cells.cycle.quinol_oxygen_proton_cycle@1`

- **Mechanism:** General reversible $n_H$-proton-translocating quinol:$\text{O}_2$ terminal oxidase.
- **Stoichiometry (Frame B, mode `"reduction"`, per $\text{O}_2$):**
  $$2\,\text{QH}_2(N) + \text{O}_2(N) + n_H\,\text{H}^+(N) \rightleftharpoons 2\,\text{Q}(N) + n_H\,\text{H}^+(P) \quad (+\,2\,\text{H}_2\text{O})$$
  - Roles: `QH2 (0)`, `O2 (0)`, `Q (0)`, `H (+1)`.
  - Rows: `QH2@N`, `O2@N`, `Q@N`, `H@N`, `H@P`.
  - Counts: `(-2, -1, +2, "-n_H", "n_H")`, with integer `n_H` in $[0, 12]$:
    - $n_H = 0$: uncoupled quinol oxidase (alternative oxidase), $q = 0$;
    - $n_H = 4$: non-pumping Q-loop oxidase ($1\,\text{H}^+/e^-$), $q = +4$;
    - $n_H = 8$: proton-pumping heme-copper oxidase ($2\,\text{H}^+/e^-$), $q = +8$.
  - Charge balance: $0(-2) + 0(-1) + 0(+2) + (+1)(-n_H) + (+1)(+n_H) = 0$.
  - Atom balance: H atoms $2\cdot 2 + n_H = n_H + 2\cdot 2$ (in $2\,\text{H}_2\text{O}$); O atoms
    $2 = 2$ (in $2\,\text{H}_2\text{O}$); quinone core $-2 + 2 = 0$; zero scalar net protons.
  - Translocated charge: $q = +n_H$ ($n_H$ protons move from $N$ to $P$).
- **Free energy:**
  $$x = g^\circ + 2\ln\frac{[\text{Q}]_N}{[\text{QH}_2]_N} - \ln[\text{O}_2]_N + n_H\frac{F\,\Delta p}{RT}.$$
  Because $\text{O}_2$ reduction is strongly exergonic ($x \approx -110$ to $-140$ at zero PMF),
  the monomial one-sided domain $x \le 80$ admits all physiological respiratory states without
  refusal.
- **Kinetics** (`standard_state_mM = 1000.0` so activities $a = c / (1\,\text{M})$ match `k_O2` in
  `M`, positive parameter `k_O2` in `M`, affinity share $n = 4$ for 4 single-electron steps per
  $\text{O}_2$):
  $$S_0 = \left(1 + \frac{k_{\text{O}_2}}{[\text{O}_2]_N}\right)^{-1}
          \left(1 + \frac{[\text{Q}]_N}{[\text{QH}_2]_N}\right)^{-2}, \qquad
    S = \frac{S_0}{1 + e^{x/4} + e^{x/2} + e^{3x/4}}.$$
  Thus $J^+ = k a S$, $J^- = J^+ e^x$, $J^+/J^- = e^{-x}$ identically, and
  $J = J^+ - J^- = k a S_0 (1 - e^{x/4})$. Both $J^+$ and $J^-$ are free of zero-concentration
  singularities as $[\text{O}_2]_N$, $[\text{QH}_2]_N$, or $[\text{Q}]_N \to 0$. At $n_H = 0$, the
  proton rows have zero count, $q = 0$, and $\partial J / \partial \psi \equiv 0$.
- **Step terms:** `stage_term="stage_term"`, `material_term="material_term"`.

---

### 2.4 `cells.cycle.pep_sugar_phosphotransferase@1`

- **Mechanism:** General reversible PEP-dependent group-translocation sugar phosphotransferase (PTS).
- **Stoichiometry (Frame B, mode `"import"`):**
  $$\text{Sugar}(P) + \text{PEP}^{3-}(N) \rightleftharpoons \text{SugarP}^{2-}(N) + \text{Pyruvate}^-(N)$$
  - Roles: `Sugar (0)`, `PEP (-3)`, `SugarP (-2)`, `Pyruvate (-1)`.
  - Rows: `Sugar@P`, `PEP@N`, `SugarP@N`, `Pyruvate@N`.
  - Counts: `(-1, -1, +1, +1)`.
  - Charge balance: $0(-1) + (-3)(-1) + (-2)(+1) + (-1)(+1) = 0$.
  - Atom / moiety balance (for any neutral monosaccharide $\text{C}_n\text{H}_{2n}\text{O}_n$):
    conserves C ($n + 3$), H ($2n + 2$, zero scalar protons), O ($n + 6$), P (1), sugar moiety,
    $\text{C}_3$ moiety, and phosphoryl moiety.
  - Translocated charge: $q = 0$ (only neutral `Sugar` crosses $P \to N$; `electroneutral=True`).
- **Free energy:**
  $$x = g^\circ + \ln\frac{[\text{SugarP}^{2-}]_N [\text{Pyruvate}^-]_N}{[\text{Sugar}]_P [\text{PEP}^{3-}]_N}.$$
- **Kinetics** (`standard_state_mM = 1.0`, positive parameters `K_Sugar_mM`, `K_PEP_mM` in mM):
  $$S = \left(1 + \frac{K_{\text{Sugar}}}{[\text{Sugar}]_P}\right)^{-1}
        \left(1 + \frac{K_{\text{PEP}}}{[\text{PEP}]_N}\right)^{-1} \in (0, 1).$$
  Both $J^+$ and $J^- = J^+ e^x$ are nonsingular as any reactant or product vanishes (all four
  rows are non-proton species), and $\partial J / \partial \psi \equiv 0$.
- **Step terms:** `material_term="material_term"`, `electroneutral=True`.

---

## 3. Verification and Planted-Failure Plan

All tests reside in existing `tests/unit/test_cycle_kind.py` (D224: zero new test files):

1. **Affine-count contract and planted breaches:** Verify validation, manifest serialization,
   `law_count_names`, `entity_modes`, moiety checks, and closure admission for integer `Affine`
   counts; verify refusal of float scale/offset, zero scale, non-integer/unknown parameter,
   non-integer runtime value, diagram `Affine` count, degenerate all-zero mode, and planted
   charge-unbalanced `Affine` count (at both population parse and binding-closure admission).
2. **Independent 60-digit `Decimal` reference for all four laws:** Compare $x$, $S$, $J^+$, $J^-$,
   $J$, $\partial J/\partial\psi$, $\partial J/\partial\ln c$, $\dot{Q}$, and charge transfer across
   forward, exact equilibrium ($x = 0 \implies J = 0$), and reverse states, for $n_H \in \{1, 3, 4, 8\}$
   (ATP synthase) and $n_H \in \{0, 4, 8\}$ (quinol oxidase), including strongly exergonic $x < -100$
   respiratory states. Verify planted errors (corrupted $S$, unbalanced stoichiometry, out-of-range
   $n_H$, missing standard potential) fail their exact checks.
3. **End-to-end composed bioenergetic world:** Run all four new laws alongside
   `cells.cycle.ion_rotary_serial@1`, `cells.binding.rapid_binding@1` proton buffering,
   `cells.heat.trapezoid_nonnegative@1`, and `cells.solver.imex_ars222_face_electromigration@1` with
   declared carbon, phosphate, pyridine, quinone, and sugar moieties. Verify full ledger closure,
   zero unexplained external work, non-negative step heat, and `dt` vs `dt/2` convergence.
4. **D148 zero-jaxpr-diff check:** Verify identical layout fields and `jax.make_jaxpr` programs on
   existing fixed-count and bare-parameter-count cycle worlds.
