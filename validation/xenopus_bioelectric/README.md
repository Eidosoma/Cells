# Xenopus bioelectric lane

- `xc0_worlds.py`, `xc0_engine.py`, `xc0_compare.py`, `xc0_rule.json` and `xc0_rule_erratum_1.json` are
  XC0's frozen registered code. They are never edited and run only from the snapshots of their tags
  (`xc0-rule-registered-2026-11-23`, `xc0-rule-erratum-1-2026-11-23`). They spell IDs in the form
  from before the 25 November rename, so on today's main they are refused at parse.
- `worlds.py` is the lane's live builder, which later work extends. It began as `xc0_worlds.py` at its
  tag, requalified on 29 November 2026 (D438) by the rename's token rule.
  `tests/unit/test_xenopus_xc0_references.py` checks that each XC0 world it builds parses and equals the
  frozen builder's definition, mapped through that rule.
- `references/` holds the code-blind references.
