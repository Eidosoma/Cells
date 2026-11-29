# FR-45 addendum 1, the refusal mapping: erratum of 28 November 2026

Written by liquid routing's engine builder at the lead's direction (D424: "FR-45's driver will need a delimited
message head, not a prefix match, which is what misnamed `electrode_work`"), with FR-54's item 2. It changes
neither `refusal-mapping-2026-11-27.md` nor any hashed addendum, and FR-45's verdict stands at its revision
(D416): every FR-45 run was driven and judged before this change.

**What changed in the engine.** A stop's message keeps today's text as its **head** and adds, after the fixed
separator ` | `, one clause per ledger failing on the stop row, each in the registered form
`<ledger> ledger: residual <num> <unit>, tolerance <num> <unit>` followed by its ratio and element, the clauses
joined by `; `, and last the accepted step (FR-54, item 2; `cells.execution.errors`). No head holds the separator.

**What changes in the mapping.** Its first row reads: a `NumericalError` whose message's **head** (the text before
the first ` | `) is exactly the composite model's `device_failure_message(check)`, for a check of the run's list
other than `domain`. Every other row is unchanged. The match stays whole, never a prefix:
`cells.execution.errors.failed_check` compares the head with each check's message in full, so
`electrode_work`'s failure is never named `electrode`.

**What changes in the driver.** `validation/fr45/driver.py`'s `failed_check` calls that helper. On a message
without the separator (every run of FR-45's registration) it names the same check as before.
