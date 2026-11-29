"""The rotary-load plants' patches (the protocol's §3 and §5; its spec folder's CRITERIA.md §6 and TABLE.md §3's
`host_patch`): one module per engine plant, `p1.py` to `p9.py`, each with ID (the plant's), CHANGE (its declared
change, as inputs.json's variant states it, which the driver checks against the job's) and apply(), which the driver
calls in the run's own process (each leg's) before the world is built; P3's also has echoed(echo, definition), its
declared change of the echo (TABLE.md §4). Each changes exactly its declared thing, LAWS.md §11's planted law, in-process
on a clean snapshot, and the entry names it with the sha256 of its source file. The plant reviewer reviews each.

| Plant | What the patch replaces (cells.kinds.transporter unless named) |
| --- | --- |
| P1 | `_rotor_values`: the population's work on the rotor booked as 0 |
| P2 | `_turning` at the torque −τ_x (zero drag: the load −w₀), and `_rotor_values`' population work at +w₀ |
| P3 | `_population_rates`: the angle's rate plus Θ j_s, the slip at k a/20; `echoed`: the slip's capacity |
| P4 | overdamped_rotor.one_way and `_turning`: J⁻ = J⁺ e^x, at the root and at the stage |
| P5 | the kind's `book`: the drag heat N_r γ θ²/t at each step's end, t kept in the free rotor's angle scale |
| P6 | overdamped_rotor.drag_per_rad: a drag per Hz read as per rad/s |
| P7 | `_population_rates`: the rows' moves and crossing at J⁺ on the turning mode |
| P8 | `_population_rates`: the angle's rate Θ J, per fmol of cycles |
| P9 | the kind's `book` (the step's speed kept in the angle scale), `_evaluate` (the load at the speed kept, no root) and `_population_readouts` (the speed kept) |
"""
