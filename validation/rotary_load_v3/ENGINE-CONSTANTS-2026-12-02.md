# Filed Post-D460 Engine Constants for `rotary-load-v3` (2026-12-02)

Companion derivation and exact source-line citation record for
`validation/rotary_load_v3/ENGINE-CONSTANTS-2026-12-02.json`, matching `spec/LAWS.md §9` and
`spec/CRITERIA.md §1, §4, §6`.

- **Audited post-D460 `src/cells/` commit:** `cb1a5c4d497ea83b7bc0f0244e0d7e9311d931c8`
  (post-D453 `9bd987c41` / tag `d453-rotor-closure-landed-2026-12-01` and post-D460 `5f8ed90a9` /
  tag `x2-rotor-solve-floor-landed-2026-12-02`).
- **Provenance:** Zero registered worlds of `spec/worlds.json` were stepped. Every constant is
  derived directly from the engine's source code and M2 transcendental bounds; nothing is fitted.
- **JSON contract (`spec/CRITERIA.md §4, §6`):** `ENGINE-CONSTANTS-2026-12-02.json` holds
  **exactly 7 keys** (`kind`, `build_revision`, `bracket_halvings`, `c_forward`, `c_reverse`,
  `c_net`, `argument_bound`), with `"kind": "rotary-load engine constants, version 3"` and no
  duplicate keys.

## 1. Filed Constants in `ENGINE-CONSTANTS-2026-12-02.json`

| Symbol | JSON key | Filed value | Ceiling (`CRITERIA.md §1`) | Exact post-D460 citation (`cb1a5c4d4`) |
| --- | --- | --- | --- | --- |
| $L_{\text{br}}$ | `bracket_halvings` | `52` (int) | $\ge 52$ | `src/cells/laws/mechanics/overdamped_rotor.py:117` (`BISECTIONS = 52`; bisection loop L212-219) |
| $a_{\max}$ | `argument_bound` | `60.0` (real) | keeps $c_+, c_-, c_{\text{net}} \le 1024$ | `src/cells/laws/mechanics/overdamped_rotor.py:121` (`ARGUMENT_BOUND = 60.0`; enforced `src/cells/kinds/transporter.py:2687-2692`) |
| $c_+$ | `c_forward` | `906.0` (real) | $0 \le c_+ \le 1024$ | `src/cells/laws/mechanics/overdamped_rotor.py:126,128-130` (`FORWARD_ROUNDINGS * ARGUMENT_BOUND + 2 * EXPONENTIAL_ULPS + SCALE_ROUNDINGS = 15 * 60 + 4 + 2`) |
| $c_-$ | `c_reverse` | `966.0` (real) | $0 \le c_- \le 1024$ | `src/cells/laws/mechanics/overdamped_rotor.py:127-129,131` (`REVERSE_ROUNDINGS * ARGUMENT_BOUND + 2 * EXPONENTIAL_ULPS + SCALE_ROUNDINGS = 16 * 60 + 4 + 2`) |
| $c_{\text{net}}$ | `c_net` | `973.0` (real) | $0 \le c_{\text{net}} \le 1024$ | `src/cells/laws/cycles/forms.py:1607-1612` (`sign_exact_flux`), `src/cells/laws/mechanics/overdamped_rotor.py:121,127-128`, `tests/unit/test_cycle_kind.py:3418` (`M2["expm1"] = 4.0` ulps): $16 \times 60 + 2 \times 2 + 2 \times 4 + 1 = 973.0$ (per-rotor `one_way` L170 adds `SCALE_ROUNDINGS = 2` $\to 975.0$) |

## 2. Derived Accumulation & Closure Counts (`LAWS.md §9`, `CRITERIA.md §1`)

| Symbol | Value at filed constants | Value at ceilings | Source path (`cb1a5c4d4`) |
| --- | --- | --- | --- |
| $K_4$ | `2909` (`64 + 906 + 966 + 973`) | `3136` (`64 + 3 * 1024`) | `src/cells/models/surface_pump.py:259-270`, `src/cells/models/surface_pump_v3.py:3572-3613,3871-3897,4111-4125`, `src/cells/numerics/surface_field.py:47-48,506-512` |
| $K_{\text{small}}$ | `6` (`4` arithmetic + `2` export) | `6` | `src/cells/numerics/one_way_split.py:67-103` (`close_one_way` D453 `"larger, clamped"` preserves smaller trapezoid bit-for-bit when $r < 0.5$), `src/cells/models/surface_pump_v3.py:3600-3612` |
| $K_{\text{large}}$ | `20` (`17` dyadic + `1` non-dyadic `0.5 * dt` + `2` export) | `20` | `src/cells/numerics/one_way_split.py:67-103`, `src/cells/models/surface_pump.py:259-264`, `src/cells/models/surface_pump_v3.py:3572-3613` |
| $K_{\text{acc}}$ | `32` (held-drive factored per-Hz drag is `25 <= 32`) | `32` | `src/cells/kinds/transporter.py:2673-2817`, `src/cells/models/surface_pump.py:259-264` |
| $K_\omega$ | `8` | `8` | `src/cells/kinds/transporter.py:2741-2761,2830-2846` |

## 3. Post-D460 X2 Turned-Rotor Solve-Share Floor Constants (`LAWS.md §9.6`)

Landed in `5f8ed90a9` (`8fca87db8`, tag `x2-rotor-solve-floor-landed-2026-12-02`) to resolve
D459 finding 1 without altering non-rotor or free-rotor programs (static switch returning `None`,
D148):

| Constant / Hook | Value / Formula | Exact post-D460 citation (`cb1a5c4d4`) |
| --- | --- | --- |
| `EVALUATION_BOUND` | `966.0` (`max(FORWARD_BOUND, REVERSE_BOUND)`) | `src/cells/laws/mechanics/overdamped_rotor.py:132` |
| `LOAD_BOUND` | `60.0` (`ARGUMENT_BOUND`) | `src/cells/laws/mechanics/overdamped_rotor.py:133` |
| `SOLVE_SAFETY` | `8.0` | `src/cells/laws/mechanics/overdamped_rotor.py:255` |
| `SOLVE_SHARE` | `8.0 * (2.0 * 966.0 + 10.0 + 2.0 * 60.0) * 2^-53 = 16496 * 2^-53 ≈ 1.8314239014216582e-12` | `src/cells/laws/mechanics/overdamped_rotor.py:256` |
| `ROTOR_FLOOR_FIELD` | `"rotor_energy_scale_pJ"` (static switch marker) | `src/cells/execution/energy_check.py:93` |
| `rotor_energy` ledger floor | `1e-3 * R * T * LOAD_BOUND * SOLVE_SHARE * turnover` | `src/cells/kinds/transporter.py:3072-3087` (L3083-3085) |
| X2 turned-rotor floor hooks | `rotor_solve_floor(history, layout)` & `rotor_solve_floor_at(state, layout)` (`None` statically on non-rotor/free-rotor worlds); additive `extra_floor` in `check_segment` & `end_pair`, threaded by `runner._energy_segment` | `src/cells/execution/energy_check.py:33-40,587-644,646-700,785-802`, `src/cells/execution/runner.py:663-690` (L682, L688) |

## 4. Source Files Confirmed at `cb1a5c4d497ea83b7bc0f0244e0d7e9311d931c8`

- `src/cells/laws/mechanics/overdamped_rotor.py`: `BISECTIONS = 52` (L117), `ARGUMENT_BOUND = 60.0` (L121), `FORWARD_ROUNDINGS = 15` (L126), `REVERSE_ROUNDINGS = 16` (L127), `EXPONENTIAL_ULPS = 2` (L128), `SCALE_ROUNDINGS = 2` (L129), `FORWARD_BOUND = 906.0` (L130), `REVERSE_BOUND = 966.0` (L131), `EVALUATION_BOUND = 966.0` (L132), `LOAD_BOUND = 60.0` (L133), `one_way` (L163-171), `solve` (L197-235), `root_admitted` (L238-246), `SOLVE_SAFETY = 8.0` (L255), `SOLVE_SHARE` (L256).
- `src/cells/laws/cycles/forms.py`: `sign_exact_flux` (L1607-1612).
- `src/cells/numerics/one_way_split.py`: binary64 normal/FTZ domain docstring (L30-36), larger-kernel blind spot docstring (L38-40), `trapezoid` / `step_one_way_amounts` / `close_one_way` / `one_way_gap_relative` (L67-110).
- `src/cells/kinds/transporter.py`: `GENERAL_ONE_WAY_STATE_AXES` incl. `cycle_one_way_gap_relative` (L1301-1309), `_evaluate` logs/potentials/`x`/`psi` (L2446-2472), `_turning` (L2649-2698), `_rotor_values` (L2741-2761), `_population_rates` (L2769-2827), `_population_readouts` (L2830-2846), `ledger_bounds` (L3072-3087), `_population_one_way` (L3532-3539), `_closed_cycles` (L3550-3565), `record_fluxes` (L3650-3662).
- `src/cells/models/surface_pump_v3.py`: `one_way_records` & `_record_step` (L3572-3613), ARS stage loop & `node_charge` / `solve_operator` (L3871-3897, `node_charge` L3878), FR-50 step-end recording (L4111-4125).
- `src/cells/models/surface_pump.py`: `_combine` & `node_charge` (L259-270).
- `src/cells/numerics/surface_field.py`: `CHARGE_ATOL_C = 3e-25`, `CHARGE_RTOL = 2e-12` (L47-48), charge bound (L506-512).
- `src/cells/models/assembly_lineages_v2/kernel.py`: `log_parts` (L270-306), `rates` (L377-382), `heat = lane.heat + heat` (L536), `work = lane.work + work` (L538).
- `src/cells/models/assembly_lineages_v2/model.py`: `place_arrays` (L80-96), `layout` / `step_work` (L140-158).
- `src/cells/models/assembly_lineages_v2/mass_action.py`: `log_direction` (L116-141).
- `src/cells/execution/energy_check.py`: turned-rotor solve-share floor docstring (L33-40), `ROTOR_FLOOR_FIELD` (L93), `rotor_solve_floor` (L587-615), `rotor_solve_floor_at` (L618-643), `check_segment` (L646-733, additive `extra_floor` L685-696), `end_pair` (L785-802).
- `src/cells/execution/runner.py`: `_energy_segment` (L663-690, `extra_floor=energy.rotor_solve_floor(...)` L682, `energy.end_pair(...)` L688).
- `tests/unit/test_cycle_kind.py`: `M2 = {"log": 1.0, "exp": 2.0, "expm1": 4.0, "log1p": 2.0}` (L3418).
