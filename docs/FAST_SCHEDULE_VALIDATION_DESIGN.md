# FR-79: Fast Exact Initial-State Schedule Validation

## 1. Problem

During definition parsing (`parse_spec`), initial-state schedule validation checks every
schedule change record against the fixed initial `(state, p)` layout on the host (`xp=np`).
Before FR-79, every validation loop evaluated full host readouts and kind/operator hooks
independently for every change row:

- `surface_pump_v3.check_definition` ran `control_domain_valid` $N$ times, `_check_moved_rows`
  $2N$ times, `_check_unheld_cells` $2N$ times, and `_check_presence` $N$ times per presence
  kind — re-running `surface_field.solve` and `overdamped_rotor.solve` (52 Python bisection
  iterations plus Newton polish) thousands of times on the same initial `state` and `p`.
- `pump_composite.check_definition` ran `self.control_domain_valid` another $N$ times, repeating
  the entire inner `readouts` solve even when only an operator schedule changed.
- The inner parser chain (`surface_tissue`, `surface_kinetic`, `surface_pump_v2`) repeated
  `control_domain_valid` over every row of their projected change tables, and four spec
  `_held_availabilities`/`changes` properties rebuilt `[p.time for p in g]` inside the outer
  `for time in times:` loop ($O(N^2)$).

On a 1-cell composite world with one turned rotor, this cost ~41–56 ms per schedule row
(extrapolating to tens of minutes to hours at $N \sim 3\times 10^4$ change records).

## 2. Design and Exact Invariants

FR-79 is a **pure host-side optimization** of initial-state `check_definition` validation and
schedule change-table assembly. It preserves **100% mathematical and refusal equivalence** on
every schedule row and produces **zero compiled JAX program (`jaxpr`) changes (D148)**.

### 2.1 Step A: Exact IEEE-754 Byte-Signature Row Deduplication

`src/cells/execution/schedule.py` provides three pure-NumPy host primitives:

- `array_signature(value) -> (dtype.str, shape, bytes)` over `arr = np.asarray(value)` using
  `arr.tobytes(order="C")` (preserving 0-d `()` vs 1-d `(1,)` shapes and rejecting `dtype=object`
  with `TypeError` so raw pointer addresses are never serialized).
- `control_slice_signature(control, fields)` for an ordered tuple of field names.
- `unique_control_rows(controls, control_type)` deduplicating stacked `(N, ...)` schedule arrays
  in first-appearance order via `arr.tobytes(order="C")` (row `0` is always preserved at index `0`
  when $N > 0$, refusing `dtype=object`).

Because keying uses exact C-order IEEE-754 bytes together with dtype string and shape:

- Distinct finite floats never collide.
- 0-d scalars (`shape == ()`) and 1-d length-1 arrays (`shape == (1,)`) never collide.
- `-0.0` (`0x8000000000000000`) and `+0.0` (`0x0000000000000000`) are never collapsed.
- `NaN` bit patterns never collide with any finite float (distinct `NaN` payloads remain
  separate; identical `NaN` bit patterns collapse to one row that is still evaluated and
  refused).
- Zero-length trailing axes (e.g. shape `(N, 0)`) hash cleanly via `(dtype.str, shape[1:])`.

### 2.2 Step B: Hoisting and Component-Level Caching at Fixed `(state, p)`

Even when every row of a schedule carries distinct continuous floats (for example, 10,000
distinct channel, membrane, or operator control rows paired with 25 distinct rotor torque rows),
most sub-evaluations depend only on a narrow slice of the control tuple or on the solved
potential vector `potential_V`:

1. **Control-independent hoisting (evaluated once per `check_definition`):**
   - `domain_valid(state, p, p.active, xp=np, structure=structure)`
   - `_stage_read(state, p, kinds, xp=np)` and its derived `ci`, `co`, `log_ci`, `log_co`,
     `log_co_res`, `pumped`, `gated`, `layout`, `opening`, and `jparams`.
   - Routing-door source factors (`_HostRouter`): for fixed `(structure, kinds, read, p)`, each
     source kind's `factors(read, p, xp=np)` is independent of `control` and is evaluated once;
     per-field routing applies the exact declared left fold and caches by `(field_name, raw_sig)`.
   - Composite layout `view = self.view(p, state, xp=np)`, `inner_state`, and operator
     `control_factors(state, p, xp=np, ...)` (which take no `control` argument), deferred until
     after `op.control_valid` passes on a row and wrapped in `try ... except np.linalg.LinAlgError`
     identically to `control_domain_valid -> readouts`; factors are applied per inner field in
     exact declared left-fold order and cached as read-only arrays by `(field_name, raw_sig)`.

2. **Potential-keyed and component-sliced caching (`_HostInitialValidator` in `surface_pump_v3.py`):**
   - `_field_values(state, read, SurfaceControl(membrane, junction * state.junction_gate), p)` is
     cached by `(membrane_sig, junction_sig)` (catching `np.linalg.LinAlgError` as `False`).
   - Downstream quantities that depend on the field solve only through `potential_V` (at fixed
     `ci, co, p`) are keyed by `pot_key = array_signature(v.potential_V)`:
     - channel kinetics, voltage shifts (`reader_voltages`), channel blocks (`channel_block`),
       junction gate RHS / series junction rates, `forms_rates`, and outside chemical potentials `mu`;
     - junction gate domain validity keyed by `(pot_key, junction_sig)`;
     - channel fluxes and dissipation keyed by `(pot_key, channel_sig)`;
     - Na/K pump rates and domain keyed by `(pot_key, pump_sig)`;
     - calcium pump rates and domain keyed by `(pot_key, calcium_pump_sig)`;
     - optional composite `membrane_process` keyed by `(pot_key, process_key)`;
     - each mover kind's `kind.rates(read, potentials, routed, gated, xp=np)` keyed by
       `(kind.kind_id, pot_key, kind_slice_sig)`.
   - Each kind's `control_domain(routed, p, xp=np)` is cached by `(kind.kind_id, kind_slice_sig)`.
   - `_capacitor_solve(qdot, zeros, layout)` is cached by `array_signature(qdot)`.
   - Full post-routing rows are memoized by `(routed_full_sig, process_key)` so distinct raw rows
     that collapse after routing (e.g. via a zero routing factor) skip re-assembly.
   - Row 0's cached `potential_V` is reused directly by `empty_row_material_rates`,
     `_check_moved_rows`, `_check_unheld_cells`, and `_check_presence`. When `gated is p`,
     row 0's potential-matched `kind.rates` entries are also reused on the unperturbed pass of
     `_check_moved_rows`.

3. **Per-kind deduplication in `_check_moved_rows`, `_check_unheld_cells`, and `_check_presence`:**
   - Each guard builds a fresh `_HostRouter` for each `(read, layout)` state (`state`,
     `_perturbed(state, p)`, and each kind's `absent` layout) and deduplicates each kind's hook
     calls by the exact IEEE-754 bytes of that kind's routed control slice (on `shut` for
     `_check_unheld_cells`, hoisting `closed` once).

4. **Sound control-dependency rules (fail-closed fallback):**
   - For kinds (`_kind_control_fields`): verified against `kind_registry.BUILTIN` by **both**
     qualified `kind_id` **and** hook object identity across `rates`, `readouts`, `stage_term`,
     `material_term`, and `control_domain`:
     - `cells.kind.transporter@1`, `cells.kind.patch_damage@1`: own `kind.control_fields`;
     - `cells.kind.passive_routes@1`: `("membrane", "junction", *kind.control_fields)`;
     - `cells.kind.rapid_proton_buffer@1`, `cells.kind.ph_condition@1`,
       `cells.kind.species_condition@1`: `()`;
     - any custom, wrapped, monkeypatched, or unknown kind: full `all_fields`.
   - For composite operators (`pump_composite._check_initial_controls_host`): verified against
     `cells.operators.OPERATORS.get(op.LAW_ID) is op`:
     - registered built-in operators: own `op.CONTROL_FIELDS` (with monotone `rate_checks`
       evaluated at `valid=True` and cached by operator control slice);
     - custom or synthetic operators: full `all_fields` and `(sig, valid)` keying for
       `rate_checks`.
   - Inner composite adapter (`pump_composite_adapter._host_control_validator`): exposes
     `_HostInitialValidator` through the existing adapter boundary; any mock/foreign inner
     without `_host_control_validator` falls back to caching `inner.readouts(...).valid` by
     `(inner_control_sig, process_key)`.

5. **Inner parser chain and host-only rotor zero-drag short-circuit:**
   - `surface_tissue.check_definition`, `surface_kinetic.check_definition`, and
     `surface_pump_v2.check_definition` apply the same row deduplication, hoisting, and
     `(membrane, junction)` / `pot_key` component caching.
   - `overdamped_rotor.py` (`solve`, `solve_serial_scalar`, `solve_coupled`) adds a host-only
     (`if xp is np`) short-circuit when `not np.any(r > 0)` (or `not np.any(active_mask)`),
     skipping dead bisection/Newton loops whose output is overwritten by `j_free` or `0.0`
     (notably during `_check_presence` and locked-rotor rows).
   - `surface_kinetic_spec`, `surface_pump_v2_spec`, `surface_pump_water_spec`, and
     `surface_pump_water_v2_spec` hoist per-series clock lists outside the `for time in times:`
     comprehension in `changes` / `_held_availabilities`, eliminating $O(N^2)$ schedule expansion.

## 3. Edge Cases Verified

- **`NaN` and out-of-range controls:** Never collapsed with valid values; refused with the exact
  `ConfigError` regardless of row index (e.g. row `#999` of a 1,000-row mixed schedule).
- **`-0.0` vs `+0.0`:** Preserved as distinct byte keys at every cache boundary.
- **Routed controls:** Availability and `control_domain` checks run on the post-routing control
  in exact declared left-fold order, matching `readouts`.
- **Operator `control_valid` returning `None`:** Treated as `True` (nothing to check), matching
  `pump_composite._and`.
- **`empty_rows_declared` (FR-59 landing 2):** `log_ci`, `log_co`, `log_co_res`, nonnegative
  Na/K pump domain, finite pre-masked `energy`, and `empty_row_material_rates` match `readouts`
  line for line.
- **Singular linear solves (`LinAlgError`):** Caught around `self.view`, `op.control_factors`,
  `proc_op.process`, `_field_values`, `_capacitor_solve`, and operator hooks and mapped to `False`
  identically to `control_domain_valid` (after `op.control_valid` runs first).
- **Unkeyed `membrane_process` calls:** `_HostInitialValidator.check(..., membrane_process=fn)`
  with `process_key=None` bypasses `_row_cache` and `_proc_cache` cleanly so distinct callables
  never alias, while keyed calls tag `_row_cache` with `(has_process, process_key)` so they never
  collide with `membrane_process=None`.

## 4. Zero Impact on Compiled JAX Programs (D148)

- No compiled model function (`readouts`, `rhs`, `imex_step`, `checked_step`, `split_step`,
  `domain_valid`, `control_domain_valid`, `balances`, `device_balances`, `device_checks`) is
  changed.
- All new caching classes and helpers (`_HostRouter`, `_HostInitialValidator`,
  `_check_initial_controls_host`, `array_signature`, `control_slice_signature`,
  `unique_control_rows`) are called exclusively on the host (`xp=np`) from `check_definition`.
- In `overdamped_rotor.py`, the short-circuit condition `if xp is np and ...` is a static Python
  identity check that evaluates to `False` whenever `xp is jnp`, leaving every traced `jaxpr`
  bitwise identical to `f40f8e729`.
