"""The rotary-load plants' patches (the protocol's §3 and §5; its spec folder's CRITERIA.md §6 and TABLE.md §3's
`host_patch`): one module per plant, `p<k>.py`, each with ID (the plant's), CHANGE (its declared change, as
inputs.json's variant states it) and apply(), which the driver calls in the run's own process (each leg's) before the
world is built. Each changes exactly its declared thing, in-process, on a clean snapshot, and the entry names it with
the sha256 of its source file. The plant reviewer reviews each.
"""
