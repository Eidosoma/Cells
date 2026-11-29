"""Numerical failures shared by models and the execution layer.

**A stop's message** (FR-54, item 2; docs/LIQUID_ROUTING_DESIGN.md §4.2). A failed ledger or
dissipation check raises its head, today's message kept exactly (for instance "Resolved pump
accounting failed: energy"), then HEAD_SEPARATOR and one clause for every ledger that fails on the
stop row, each in the registered form (the liquid-routing protocol's M1, amendment 5's V6):

    <ledger> ledger: residual <num> <unit>, tolerance <num> <unit>, ratio <num>, element <where>

the clauses joined by "; ", and last "accepted step <k>" where the step is known. message_head reads
the head back, and failed_check names the check whose failure a message reports, comparing heads
whole, never by prefix: a prefix would name electrode_work's failure electrode (D424). No head holds
HEAD_SEPARATOR (a row of tests/unit/test_liquid_routing.py holds every head to it).
"""

HEAD_SEPARATOR = " | "


class NumericalError(RuntimeError):
    """Evolution failed its declared invariants; no clipping or rescue."""


def message_head(message):
    """The head of an engine message: the text before the first HEAD_SEPARATOR, or the whole
    message where it holds none."""
    return str(message).split(HEAD_SEPARATOR, 1)[0]


def failed_check(message, checks, failure_message):
    """The check of `checks` whose failure message (failure_message(check), a model's
    device_failure_message) is `message`'s head, compared whole; None for any other message."""
    head = message_head(message)
    return next((c for c in checks if head == failure_message(c)), None)


def ledger_unit(diagnostic):
    """A ledger's unit, the last word of its diagnostic's name (balance_error_fmol: fmol)."""
    return diagnostic.rsplit("_", 1)[-1]


def ledger_clause(ledger, residual, tolerance, unit, *, ratio=None, element=None):
    """One failing ledger's clause in the registered form (module docstring)."""
    text = (
        f"{ledger} ledger: residual {float(residual)!r} {unit}, "
        f"tolerance {float(tolerance)!r} {unit}"
    )
    if ratio is not None:
        text += f", ratio {float(ratio)!r}"
    if element is not None:
        text += f", element {element}"
    return text


def stop_message(head, clauses, *, step=None):
    """A stop's message: its head, HEAD_SEPARATOR, its clauses and the accepted step."""
    tail = "; ".join(clauses)
    if step is not None:
        tail = f"{tail}; accepted step {int(step)}" if tail else f"accepted step {int(step)}"
    return f"{head}{HEAD_SEPARATOR}{tail}"
