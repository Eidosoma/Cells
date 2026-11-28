"""The judge of the registered comparison ``liquid-routing-v1`` (FR-54 and FR-57).

Written from ``docs/LIQUID_ROUTING_PROTOCOL.md`` and ``validation/liquid_routing/spec/`` alone, at
``liquid-routing-amendment-6-2026-11-25`` (the protocol's §5, step 5). It imports the standard library only.

Run from the checkout's root:

    python3 -m validation.liquid_routing.judge c0 --inputs <inputs.json> --references <out/> [--names-only]
    python3 -m validation.liquid_routing.judge sample --folders <dir> ... [--sample-note <SHA256SUMS form>]
    python3 -m validation.liquid_routing.judge score --phase 1 --inputs ... --references ... --note ... \\
        --map ... --tables <table/> [<table-retry/> --retry-owed <retry_owed.json>] --out <verdict.json>
    python3 -m validation.liquid_routing.judge selftest
    python3 -m validation.liquid_routing.judge readings

The order is amendment 5's C15: the lead records the tables' hashes, the judge runs C0 on the references, and
only then opens the tables (``score`` runs C0 first and opens no table if it cannot read the inputs).
"""

VERSION = "liquid-routing judge, step 5 (untagged)"
