"""Host-patch engine plants for rotary-load-v2 (spec/LAWS.md §11, spec/CRITERIA.md §5).

One minimal module per engine plant (`p1.py` through `p9.py` plus new `p22.py`), each exposing:
- `ID`: the plant ID (`"P1"`..`"P9"`, `"P22"`)
- `CHANGE`: exact declared change matching `spec/worlds.json`'s `variant`
- `apply()`: in-process host patch applied before the world is built
- `echoed(echo, definition)` on `p3.py` only (declaring P3's slip capacity in the echo).

| Plant | Hook replaced (`cells.kinds.transporter` unless named) |
| --- | --- |
| P1 | `_rotor_values`: population work booked as 0 |
| P2 | `_turning` at `-torque` (zero drag: `-w0`) and `_rotor_values` population work at `+w0` |
| P3 | `_population_rates`: angle rate + `theta * j_s` (`kappa/20` slip); `echoed`: slip cap |
| P4 | `overdamped_rotor.one_way` and `_turning`: `J- = J+ exp(x)` (no load in reverse rate) |
| P5 | `TRANSPORTER.book`: drag heat booked as `N_r gamma theta^2 / t * 1e-9` |
| P6 | `overdamped_rotor.drag_per_rad`: per-Hz drag read as per-rad/s |
| P7 | `_population_rates`: turning-mode ion transfers moved by `J+` instead of `J` |
| P8 | `_population_rates`: angle rate `theta * J` (per fmol of cycles, not per rotor) |
| P9 | `TRANSPORTER.book`, `_evaluate`, `_population_readouts`: drag torque lagged one step |
| P22 | `_population_one_way`: `J+` scaled by `1 + 2^-20` while `J-` and booked net are unchanged |
"""

PATCH_MODULES = ("p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p22")
