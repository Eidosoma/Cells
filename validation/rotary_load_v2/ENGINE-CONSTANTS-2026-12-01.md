# Filed Post-D453 Engine Constants for `rotary-load-v2` (2026-12-01)

Companion derivation and exact source-line citation record for
`validation/rotary_load_v2/ENGINE-CONSTANTS-2026-12-01.json`, matching `spec/LAWS.md §9` and
`spec/CRITERIA.md §1, §4, §6`.

- **Audited post-D453 `src/cells/` commit:** `b1396d5d0bcd343567d04787ff878dce9f08810a`
  (post-D453 `9bd987c41` / tag `d453-rotor-closure-landed-2026-12-01`; empty `src/` and
  `tests/unit/test_cycle_kind.py` diff from `b1396d5d0` to `rotary-load-v2-criteria-2026-12-01`
  and `rotary-load-v2-build`).
- **Provenance:** Zero registered worlds of `spec/worlds.json` were stepped. Every constant is
  derived directly from the engine's source code and M2 transcendental bounds; nothing is fitted.
- **JSON contract (`spec/CRITERIA.md §4, §6`):** `ENGINE-CONSTANTS-2026-12-01.json` holds
  **exactly 7 keys** (`kind`, `build_revision`, `bracket_halvings`, `c_forward`, `c_reverse`,
  `c_net`, `argument_bound`), with no duplicate keys. Verified by
  `python -B -m validation.rotary_load_v2.driver.constants check validation/rotary_load_v2/ENGINE-CONSTANTS-2026-12-01.json`.

## 1. Filed Constants in `ENGINE-CONSTANTS-2026-12-01.json`

| Symbol | JSON key | Filed value | Ceiling (`CRITERIA.md §1`) | Exact post-D453 citation (`b1396d5d0`) |
| --- | --- | --- | --- | --- |
| $L_{\text{br}}$ | `bracket_halvings` | `52` (int) | $\ge 52$ | `src/cells/laws/mechanics/overdamped_rotor.py:117` (`BISECTIONS = 52`; bisection loop L212-219) |
| $a_{\max}$ | `argument_bound` | `60.0` (real) | keeps $c_+, c_-, c_{\text{net}} \le 1024$ | `src/cells/laws/mechanics/overdamped_rotor.py:121` (`ARGUMENT_BOUND = 60.0`; enforced `src/cells/kinds/transporter.py:2687-2692`) |
| $c_+$ | `c_forward` | `906.0` (real) | $0 \le c_+ \le 1024$ | `src/cells/laws/mechanics/overdamped_rotor.py:126,128-130` (`FORWARD_ROUNDINGS * ARGUMENT_BOUND + 2 * EXPONENTIAL_ULPS + SCALE_ROUNDINGS = 15 * 60 + 4 + 2`) |
| $c_-$ | `c_reverse` | `966.0` (real) | $0 \le c_- \le 1024$ | `src/cells/laws/mechanics/overdamped_rotor.py:127-129,131` (`REVERSE_ROUNDINGS * ARGUMENT_BOUND + 2 * EXPONENTIAL_ULPS + SCALE_ROUNDINGS = 16 * 60 + 4 + 2`) |
| $c_{\text{net}}$ | `c_net` | `973.0` (real) | $0 \le c_{\text{net}} \le 1024$ | `src/cells/laws/cycles/forms.py:1607-1612` (`sign_exact_flux`), `src/cells/laws/mechanics/overdamped_rotor.py:121,127-128`, `tests/unit/test_cycle_kind.py:3418` (`M2["expm1"] = 4.0` ulps): $16 \times 60 + 2 \times 2 + 2 \times 4 + 1 = 973.0$ (per-rotor `one_way` L170 adds `SCALE_ROUNDINGS = 2` $\to 975.0$) |

## 2. Derived Accumulation & Closure Counts (`LAWS.md §9`, `CRITERIA.md §1`)

| Symbol | Value at filed constants | Value at ceilings | Source path (`b1396d5d0`) |
| --- | --- | --- | --- |
| $K_4$ | `2909` (`64 + 906 + 966 + 973`) | `3136` (`64 + 3 * 1024`) | `src/cells/models/surface_pump.py:259-270`, `src/cells/models/surface_pump_v3.py:3423-3464,3717-3743`, `src/cells/numerics/surface_field.py:47-48,506-512` |
| $K_{\text{small}}$ | `6` (`4` arithmetic + `2` export) | `6` | `src/cells/numerics/one_way_split.py:67-103` (`close_one_way` D453 `"larger, clamped"` preserves smaller trapezoid bit-for-bit when $r < 0.5$), `src/cells/models/surface_pump_v3.py:3451-3463` |
| $K_{\text{large}}$ | `20` (`17` dyadic + `1` non-dyadic `0.5 * dt` + `2` export) | `20` | `src/cells/numerics/one_way_split.py:67-103`, `src/cells/models/surface_pump.py:259-264`, `src/cells/models/surface_pump_v3.py:3423-3464` |
| $K_{\text{acc}}$ | `32` (held-drive factored per-Hz drag is `25 <= 32`) | `32` | `src/cells/kinds/transporter.py:2673-2817`, `src/cells/models/surface_pump.py:259-264` |
| $K_\omega$ | `8` | `8` | `src/cells/kinds/transporter.py:2741-2761,2830-2846` |

## 3. Source Files Confirmed at `b1396d5d0`

- `src/cells/laws/mechanics/overdamped_rotor.py`: `BISECTIONS = 52` (L117), `ARGUMENT_BOUND = 60.0` (L121), `FORWARD_ROUNDINGS = 15` (L126), `REVERSE_ROUNDINGS = 16` (L127), `EXPONENTIAL_ULPS = 2` (L128), `SCALE_ROUNDINGS = 2` (L129), `FORWARD_BOUND = 906.0` (L130), `REVERSE_BOUND = 966.0` (L131), `one_way` (L163-171), `solve` (L197-235), `root_admitted` (L238-246).
- `src/cells/laws/cycles/forms.py`: `sign_exact_flux` (L1607-1612).
- `src/cells/numerics/one_way_split.py`: binary64 normal/FTZ domain docstring (L30-36), `trapezoid` / `step_one_way_amounts` / `close_one_way` / `one_way_gap_relative` (L67-110).
- `src/cells/kinds/transporter.py`: `GENERAL_ONE_WAY_STATE_AXES` incl. `cycle_one_way_gap_relative` (L1301-1309), `_turning` (L2649-2698), `_rotor_values` (L2741-2761), `_population_rates` (L2769-2827), `_population_readouts` (L2830-2846), `_population_one_way` (L3532-3539), `record_fluxes` (L3650-3661).
- `src/cells/models/surface_pump_v3.py`: `one_way_records` & `_record_step` (L3423-3463).
- `src/cells/models/surface_pump.py`: `_combine` & `node_charge` (L259-270).
- `tests/unit/test_cycle_kind.py`: `M2 = {"log": 1.0, "exp": 2.0, "expm1": 4.0, "log1p": 2.0}` (L3418).
