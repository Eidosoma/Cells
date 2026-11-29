"""P8's host patches (CRITERIA.md §6.1; amendment 5 R6): the plant "no heat booked", engine-run, applied by the
driver in the run's own process before the world is built, so the snapshot stays the registered clean one.

- `p8_event` (variant "event heat not booked", run `P8 event`, arm 2): the router's exchange books no mixing heat.
- `p8_flow` (variant "flow heat not booked", run `P8 flow`, arm 3): the router's flow books no mixing heat.

Each module holds ID ("P8"), CHANGE (what the patch does, naming the function it replaces; the entry's
`host_patch.change`) and apply(), which replaces the router's heat seam by one that books zero, and nothing else, so
the energy ledger is left to stop the run (CRITERIA §3.7, M1 and M2). The seams are builder A's, named in
/mnt/workspaces/Cells/liquid-routing-build-20261128/A-FORMS-2026-11-28.md; the modules follow it. A reviewer who is
not the builder checks them before the rehearsal (the lead, 28 November 2026).
"""
