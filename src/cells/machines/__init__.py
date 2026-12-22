"""Declared runnable molecular machines (`cells.machine.<name>@<major>`).

Modules in this package follow the inert-declaration pattern (mirroring `cells.laws.*`):
each module binds its `MACHINE = MachineDeclaration(...)` without mutating any registry at
import time, and is listed in `cells.registry.model_table.MACHINE_HOMES` so
`cells.registry.machines.active()` loads every built-in machine deterministically.
"""
