# Multi-Parameter Linear Stoichiometry, Parameterized Affinity Share, and Multi-ATP Proton-Coupled Synthase (FR-86): Design Note

Date: 2026-12-09 (UTC)
Status: **Design note (D142) — ready for build and independent verification**
Models covered: `cells.model.resolved_pump_tissue@3` and `cells.model.resolved_pump_composite@1` with `cells.kind.transporter@1` (CPU execution).

---

## 1. Purpose and Generality (D144)

`FR-82` ([STOICHIOMETRIC_BIOENERGETIC_CYCLES_DESIGN.md](STOICHIOMETRIC_BIOENERGETIC_CYCLES_DESIGN.md), `eaaa5be6e`, D488) added single-parameter integer `Affine` mode counts and `cells.cycle.proton_coupled_atp_synthase_stoichiometric@1`, which synthesizes strictly **1 ATP** per cycle with integer `n_H` in `[1, 8]`, implicit water, and a fixed `share = 1` kinetic prefactor with ATP product inhibition and a symmetric PMF translocation barrier.

Across biology, rotary $\text{F}_o\text{F}_1$ ATP synthases couple an $n_H$-subunit membrane $c$-ring to a $3$-site catalytic $\alpha_3\beta_3$ crown, yielding **irreducible integer-ratio multi-ATP full turns** such as $8\text{ H}^+ / 3\text{ ATP}$ (mammalian mitochondrial $c_8$), $10\text{ H}^+ / 3\text{ ATP}$ ($c_{10}$ rings), $11\text{ H}^+ / 3\text{ ATP}$ ($c_{11}$ rings), or $14\text{ H}^+ / 3\text{ ATP}$ (chloroplast $c_{14}$). A single-ATP integer law cannot represent non-integer ratios $n_H / n_{\text{ATP}}$ without altering the exact full-turn electrogenic stoichiometry. In addition, bioenergetic studies frequently require:
1. **Explicit stoichiometric water accounting** (`+n_ATP` neutral water equivalents exported per full synthesis extent, held at unit activity $c = c_0$ or finite, so all oxygen and hydrogen atoms balance explicitly in material ledgers).
2. **Parameterized Horiuti–Boreskov affinity-share reversible kinetics** $J = k\,a\,S_0\,(1 - e^{X/m})$ with declared positive integer stoichiometric number $m \in [1, \text{MAX\_SHARE}]$ (e.g., $m = 1, 2, 3, 4, 6$) and substrate Michaelis–Menten saturation, obeying exact local detailed balance $J^+/J^- = e^{-X}$ and full thermodynamic dissipation $\dot Q = -RT\,J\,X \ge 0$ without ATP inhibition or symmetric-barrier distortion.

All three capabilities are general reversible chemical-kinetic and bioenergetic primitives. Zero organism-specific names, study labels, or hardcoded biochemical constants appear anywhere in `src/cells`.

---

## 2. General `CycleForm` Extensions (`src/cells/laws/cycles/forms.py`)

Both extensions operate strictly at registration, parse, and host layout construction. **Zero traced JAX kernels change**, guaranteeing exact `0`-diff `jax.make_jaxpr` on all existing worlds (D148).

### 2.1 Multi-Parameter Exact Integer `Linear` Stoichiometric Count

Add `class Linear(NamedTuple)` beside `Affine` in `src/cells/laws/cycles/forms.py`:

```python
class Linear(NamedTuple):
    """An exact integer linear combination of declared integer population parameters:
    sum(scale * p for p, scale in terms) + offset (FR-86)."""

    terms: tuple  # ((parameter: str, scale: int), ...), non-empty, distinct names, nonzero int scales
    offset: int = 0
```

**Contract and validation rules:**
1. **Registration (`forms.CycleForm.errors`, `laws._count`):**
   - `terms` is a non-empty `tuple` of `(parameter, scale)` pairs.
   - Each `parameter` is a non-empty string naming a declared `Parameter` with `integer=True`; parameter names within `terms` are strictly distinct.
   - Each `scale` is a nonzero exact Python `int` (`isinstance(s, int) and not isinstance(s, bool) and s != 0`).
   - `offset` is an exact Python `int` (`isinstance(offset, int) and not isinstance(offset, bool)`).
   - `kinetics="diagram"` continues to require literal integer counts (same rule as `Affine`).
2. **Parameter extraction (`forms.count_parameters`, `laws.count_parameters`):**
   - Add `count_parameters(value) -> tuple[str, ...]` returning all parameter names referenced by a count:
     - `int` → `()`
     - `"p"` / `"-p"` → `("p",)`
     - `Affine(p, s, b)` → `(p,)`
     - `Linear(terms, b)` → `tuple(name for name, _ in terms)`
   - Retain existing `count_parameter(value)` untouched for single-parameter callers (raising `ValueError` or returning `None`? Keep existing behavior for `int`/`str`/`Affine`, and use `count_parameters` across `kind_registry.law_count_names` and `transporter.role_species`).
3. **Exact integer resolution (`forms.resolve`, `laws.resolve_count`):**
   - Evaluates $\nu = \sum_{(p, s) \in \text{terms}} s \cdot \text{exact\_int}(\text{values}[p]) + \text{offset} \in \mathbb{Z}$, refusing booleans, non-finite values, or fractional floats with `ValueError`.
   - Enters `cycle_nu` as `np.int64` (cast to `float64` in layout identically to existing counts).
   - Charge conservation ($\sum_k z_k \nu_k = 0$), P-side charge transfer ($q = \sum_{k \in P} z_k \nu_k$), non-degenerate mode check ($\exists k: \nu_k \ne 0$), moiety conservation (`species_registry.check_moieties`), and `rapid_binding@1` closure base-form charge checks all resolve through `forms.resolve` / `laws.resolve_count` automatically.
4. **Manifest serialization & library rendering:**
   - `declarations._json` serializes `Linear` via `_asdict()` as `{"offset": b, "terms": [[p1, s1], [p2, s2], ...]}`.
   - `scripts/library_pages.py` `_format_count` renders `Linear` cleanly as a readable algebraic expression (e.g., `` `n_H - n_ATP` ``).

### 2.2 Parameterizable Monomial Affinity Share (`MonomialRate.share`)

Extend `MonomialRate.share: int | str = 1` to admit EITHER:
- a literal exact integer `1 <= share <= MAX_SHARE` (`MAX_SHARE = 8`), **OR**
- the name of a declared `Parameter` `p` with `p.integer == True`, `p.positive == True`, `p.low is not None`, `p.high is not None`, and exact integer bounds `1 <= p.low <= p.high <= MAX_SHARE`.

**Resolution and fail-closed checks:**
1. **`forms.monomial_errors`:** Validates literal or named `share` per the rules above, refusing unknown parameter names, non-integer parameters, missing bounds, `low < 1`, `high > MAX_SHARE`, or `low > high`.
2. **`forms._resolved_monomial(form, values)`:** Resolves a named `rate.share` to its exact integer value `n` (refusing bool/non-integer/out-of-range values with `ValueError`).
3. **`forms._expand_monomial`:** Defensively refuses any unresolved or out-of-range `rate.share` (`not (_int(rate.share) and 1 <= rate.share <= MAX_SHARE)`).
4. **`forms.monomial_logs` & `transporter.py`:** Unchanged! `cycle_mono_share` is already a runtime `[M, P]` integer layout array (`transporter.py:3000`), evaluated in `forms.monomial_logs` as:
   $$\log S = \log S_0 - \log\!\sum_{i=0}^{m-1} e^{i x / m},$$
   which yields by the exact geometric-series identity:
   $$J^+ = k\,a\,S, \qquad J^- = J^+ e^x, \qquad \frac{J^+}{J^-} \equiv e^{-x}, \qquad J = J^+ - J^- = k\,a\,S_0\bigl(1 - e^{x / m}\bigr),$$
   together with exact analytical derivatives $\partial \log S / \partial x = -\sum_{i=0}^{m-1} w_i (i / m)$ wired into both `stage_term` and `material_term` (`transporter.py:3187–3188`).
5. **`Rotation` guard (`forms.py:1377`):** `rate.share != 1` continues refusing named `share` on rotary turning modes (`share == 1` required).

---

## 3. Registered Law: `cells.cycle.proton_coupled_multi_atp_synthase@1`

- **Module:** `src/cells/laws/cycles/proton_coupled_multi_atp_synthase.py` (registered in `src/cells/registry/model_table.py`).
- **Library page:** `docs/library/cells/laws/cycle.proton_coupled_multi_atp_synthase@1.md` (with generated sections synced via `scripts/library_pages.py --write`).
- **Host & contract:** `host="cells.kind.transporter@1"`, `reads=("cells.binding.rapid_binding@1",)`, `forms="base"` (Frame B), `stage_term="stage_term"`, `material_term="material_term"`, `provenance="cited"`.

### 3.1 Full Multi-ATP Stoichiometry with Explicit Water

Mode `"synthesis"`:
$$n_{\text{ATP}}\,\text{ADP}^{3-}(N) + n_{\text{ATP}}\,\text{HPO}_4^{2-}(N) + n_H\,\text{H}^+(P) \rightleftharpoons n_{\text{ATP}}\,\text{ATP}^{4-}(N) + (n_H - n_{\text{ATP}})\,\text{H}^+(N) + n_{\text{ATP}}\,\text{H}_2\text{O}(P)$$

| Row `(role, end)` | Required valence | Count per full extent | Example `(n_H=10, n_ATP=3)` |
| --- | --- | --- | --- |
| `("ADP", "N")` | `-3` | `"-n_ATP"` | `-3` |
| `("Pi", "N")` | `-2` | `"-n_ATP"` | `-3` |
| `("ATP", "N")` | `-4` | `"n_ATP"` | `+3` |
| `("H", "N")` | `+1` | `Linear((("n_H", 1), ("n_ATP", -1)))` | `+7` |
| `("H", "P")` | `+1` | `"-n_H"` | `-10` |
| `("Water", "P")` | `0` | `"n_ATP"` | `+3` |

- **Exact charge conservation:** $(-3)(-n_{\text{ATP}}) + (-2)(-n_{\text{ATP}}) + (-4)(n_{\text{ATP}}) + (+1)(n_H - n_{\text{ATP}}) + (+1)(-n_H) + 0(n_{\text{ATP}}) \equiv 0$.
- **Exact electrogenic charge transfer (`N -> P`):** $q = -n_H$ ($+n_H$ elementary charges moved inward `P -> N` per full extent).
- **Exact atom balance:** Conserves C ($10\,n_{\text{ATP}}$), H ($13\,n_{\text{ATP}} + n_H$), N ($5\,n_{\text{ATP}}$), O ($14\,n_{\text{ATP}}$), and P ($3\,n_{\text{ATP}}$) explicitly for every integer pair $(n_H, n_{\text{ATP}})$.

### 3.2 Parameters

| Parameter | Unit | Range / constraint | Meaning |
| --- | --- | --- | --- |
| `n_H` | `"1"` | integer in `[1, 24]`, positive | Protons translocated $P \to N$ per full cycle extent |
| `n_ATP` | `"1"` | integer in `[1, 6]`, positive | ATP synthesized (and $\text{H}_2\text{O}$ released at $P$) per full cycle extent |
| `affinity_share` | `"1"` | integer in `[1, 8]`, positive | Horiuti–Boreskov stoichiometric number $m$ in $1 - e^{X/m}$ |
| `K_ADP_mM` | `"mM"` | positive | Michaelis half-saturation constant for $[\text{ADP}^{3-}]_N$ |
| `K_Pi_mM` | `"mM"` | positive | Michaelis half-saturation constant for $[\text{HPO}_4^{2-}]_N$ |

### 3.3 Exact Thermodynamics, Standard-State Invariance, and Kinetics

1. **Free energy ($X = \Delta G / RT$):** Computed exclusively from `species_registry` at the model's declared `standard_concentration_mM` ($c_0$, supporting both $c_0 = 1.0\text{ mM}$ and $c_0 = 1000.0\text{ mM} = 1\text{ M}$ identically):
   $$X = \sum_s \Delta_s \frac{\mu_s^\circ(c_0)}{RT} + n_{\text{ATP}} \ln\frac{[\text{ATP}^{4-}]_N\,[\text{H}_2\text{O}]_P}{[\text{ADP}^{3-}]_N\,[\text{HPO}_4^{2-}]_N} + (n_H - n_{\text{ATP}})\ln[\text{H}^+]_N - n_H\ln[\text{H}^+]_P - \Bigl(\sum_s \Delta_s\Bigr)\ln c_0 + n_H\psi,$$
   where $\sum_s \Delta_s = n_{\text{ATP}} + n_{\text{ATP}} - n_{\text{ATP}} - n_{\text{ATP}} + (n_H - n_{\text{ATP}}) - n_H = -n_{\text{ATP}}$.
   - **Exact $1\text{ M} \leftrightarrow 1\text{ mM}$ frame invariance:** Transforming every species' standard chemical potential by $\mu_s^\circ(c_0') = \mu_s^\circ(c_0) + RT\ln(c_0'/c_0)$ leaves $X$, $J^+$, $J^-$, $J$, $\dot Q$, and every ledger invariant to machine precision.
   - **Unit-activity explicit water:** Declaring `Water@P` held at $c_{\text{Water}} = c_0$ (via `held_rows=[["Water", "P"]]` or on a `reservoir=True` outside node `P`) yields $\ln([\text{H}_2\text{O}]_P / c_0) = 0$ identically while booking exact stoichiometric water export $+n_{\text{ATP}} J$ and exact chemical boundary work ($-n_{\text{ATP}} J \mu^\circ_{\text{Water}}$ when held), and zero imposed reaction work when all species are unheld and finite.
2. **Reversible kinetics (`MonomialForm`, `standard_state_mM = 1.0`):**
   $$S_0 = \left(1 + \frac{K_{\text{ADP}}}{[\text{ADP}]_N}\right)^{-1} \left(1 + \frac{K_{\text{P}_i}}{[\text{P}_i]_N}\right)^{-1}, \qquad S = \frac{S_0}{\sum_{i=0}^{m-1} e^{i X / m}},$$
   $$J^+ = k\,a\,S, \qquad J^- = J^+ e^X, \qquad J = J^+ - J^- = k\,a\,S_0\bigl(1 - e^{X / m}\bigr).$$
   - Exact local detailed balance $J^+ / J^- = e^{-X}$ identically across all $(n_H, n_{\text{ATP}}, m)$.
   - Exact zero flux at thermodynamic equilibrium $X = 0$.
   - Both synthesis ($X < 0 \implies J > 0$) and hydrolysis ($X > 0 \implies J < 0$) obey $\dot Q = -RT\,J\,X \ge 0$ against the full chemical and electrical affinity.
   - One-sided monomial domain $X \le 80$ admits strongly exergonic synthesis drives ($X \ll -80$); note that for $n_{\text{ATP}} \le m$ (e.g., `(10, 3, 6)` where $1 - n_{\text{ATP}}/m = 1/2 > 0$), $J^-$ also vanishes smoothly as $[\text{ADP}]_N \to 0$ or $[\text{P}_i]_N \to 0$.

---

## 4. Verification and Independent Acceptance Criteria

1. **Unit & contract verification (`tests/unit/test_cycle_kind.py`, keeping whole file `< 140 s` cold 1-core):**
   - `Linear` count validation & refusals: distinct integer parameters, nonzero int scales, exact int offset, rejecting bools, floats, zero scale, duplicate parameter names, non-integer parameters, empty terms, and `kinetics="diagram"`.
   - Named `MonomialRate.share` validation & refusals: integer `Parameter` within `[1, MAX_SHARE]`, rejecting out-of-range bounds (`low < 1` or `high > MAX_SHARE`), non-integer parameters, bool/fractional runtime values, and rotation mode with named share.
   - `cells.cycle.proton_coupled_multi_atp_synthase@1` across multiple gears — including `(10, 3, share=6)`, `(8, 3, share=3)`, `(14, 3, share=6)`, `(3, 3, share=1)` (zero `H@N`), and `(4, 1, share=1)`:
     - Complete 6-row stoichiometry (`ADP@N`, `Pi@N`, `ATP@N`, `H@N`, `H@P`, `Water@P`), exact charge conservation (`0`), exact P-side charge transfer (`q = -n_H`), exact `cycle_changes` & `declarations` JSON serialization & `library_pages` rendering.
     - Exact rate identity $J = k a S_0 (1 - e^{X/m})$ and $J^+/J^- = e^{-X}$ to `< 1e-14` rel against independent analytical formula across independently varied voltage ($V_m$), $[\text{H}^+]_P/[\text{H}^+]_N$, and nucleotide/phosphate activities: forward synthesis ($X < 0$), exact equilibrium ($X = 0 \implies J = 0.0$), and reverse hydrolysis ($X > 0$).
     - Exact `1 M` (`standard_concentration_mM = 1000.0`) vs `1 mM` (`standard_concentration_mM = 1.0`) frame invariance (`|X_1M - X_1mM| <= 1e-13`, `|J_1M - J_1mM| / |J| <= 1e-13`) with unit-activity water ($c_{\text{Water}} = c_0$).
     - Exact finite-difference parity of analytical `stage_term` ($\partial J / \partial V$) and `material_term` ($\partial J / \partial \ln c_k$) across all 6 rows at $m = 6$.
     - Compiled end-to-end `@3` run on `(10, 3, share=6)` with held unit-activity `Water@P` (and finite unheld `Water@P`), verifying signed extent, charge, water material supply, heat, zero imposed reaction work (finite) / exact boundary chemical work (held), `FR-50` one-way records, and all 10+ ledgers closed (`row_checks="device"` & checkpoint restart).
     - Planted failures: wrong `n_H`, wrong `affinity_share`, wrong water row valence, fractional `n_H = 10/3`, `affinity_share = 9 > MAX_SHARE`, and broken standard-potential frame shift all caught.
2. **Hardcoded law-list & docs parity:**
   - Update `tests/unit/test_law_registry.py` and `tests/unit/test_cell_owned_compartments.py`.
   - Run `scripts/library_pages.py --check` (`0 findings`), `ruff` (`0`), D345 old-spelling guard, D148 static-absence (`0`-diff `jax.make_jaxpr` on existing FR-82 and rotorless worlds), and D376 privacy scan (`0/0/0/0`).
