"""The judge of the registered comparison ``liquid-routing-v1`` (FR-54 and FR-57).

Written from ``docs/LIQUID_ROUTING_PROTOCOL.md`` and ``validation/liquid_routing/spec/`` alone, at
``liquid-routing-amendment-6-2026-11-25`` (the protocol's §5, step 5), and brought into line with amendment 7 and the
lead's reading note of 28 November 2026 (``liquid-routing-amendment-7-2026-11-28``), which rule every reading in
``readings.py``. It imports the standard library only.

Run from the checkout's root:

    python3 -m validation.liquid_routing.judge c0 --inputs <inputs.json> --invented-inputs <inputs_invented.json> \\
        --references <out/> [--names-only]
    python3 -m validation.liquid_routing.judge sample --root <format_sample/> [--sample-note <FORMAT-SAMPLE-...>]
    python3 -m validation.liquid_routing.judge score --phase 1 --inputs ... --references ... --note ... \\
        --map ... --tables <table/> [<table-retry/> --retry-owed <retry_owed.json>] \\
        [--sample-hashes <FORMAT-SAMPLE-SHA256SUMS-...> <FORMAT-SAMPLE-REGENERATED-SHA256SUMS-...>] --out <verdict.json>
    python3 -m validation.liquid_routing.judge score --phase 2 ... [--not-judged <phase2_not_judged.json> \\
        --rehearsal-record <the repeated rehearsal's record>] --phase1-verdict <phase 1's record> --out ...
    python3 -m validation.liquid_routing.judge selftest
    python3 -m validation.liquid_routing.judge readings

The order is amendment 5's C15: the lead records the tables' hashes, the judge runs C0 on the references, and
only then opens the tables (``score`` runs C0 first and opens no table if it cannot read the inputs).
"""

VERSION = "liquid-routing judge, step 7 (untagged): amendment 7 and the reading note of 28 November 2026"
