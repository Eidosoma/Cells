"""Each ledger's (residual, tolerance) pair at a run's last row, from the engine's own functions.

A registered run's export records the engine's own checks at its end as these pairs (the rotary-load
protocol's `checks`, its TABLE.md §3; the builder's answer B13 and the lead's ruling of 29 November
2026). For cells.model.resolved_pump_tissue@3, and for the composite without an operator that owns
ledgers or retires slots: each ledger of the inner model, its balance (balances, the declared kinds'
own ledgers among them under their own names, rotor_energy and rotor_turns for instance) against its
limit (ledger_limits, the kinds' ledger_bounds among them) at the row's accepted step, read at the
element whose |residual| / tolerance is largest (a residual or a bound that is not finite first), as
surface_pump.failure_clause reads a failing ledger. A ledger with no element gives (0, 0).

Under the step-doubled energy check (X2, execution/energy_check.py) the energy ledger's pair is
X2's, its corrected residual C against its allowance (energy_check.end_pair), and the ordinary
energy pair, which X2's runs compute but do not enforce, is not given.

Every row a run completes has passed its checks already, so a pair here with |residual| above its
tolerance can only show a fault of whoever forms or copies the pairs.
"""

import numpy as np

from cells.definitions.specs import ConfigError
from cells.execution import energy_check as energy
from cells.registry.models import get_model


def end_pairs(result):
    """{ledger: (residual, tolerance)} at a run result's final row (module docstring)."""
    spec, checkpoint = result.spec, result.final
    model = get_model(spec.model)
    _, p = model.initial_values(spec)
    if hasattr(model, "inner_balances"):  # A composition: the inner's ledgers, operators' terms in.
        if model.own_ledger_operators or model._live_retiring(p):
            raise ConfigError(
                "ledger_pairs reads a composition's inner ledgers alone, so it refuses operators "
                "that own ledgers or retire slots"
            )
        balances, magnitudes, ledgers = model.inner_balances, model.inner_magnitudes, model.inner
    elif hasattr(model, "channel_magnitudes") and hasattr(model, "ledger_limits"):  # @3's.
        balances, magnitudes, ledgers = model.balances, model.channel_magnitudes, model
    else:
        raise ConfigError(f"ledger_pairs does not read the ledgers of {model!r}")
    row = checkpoint.state
    rtol = ledgers.ENERGY_RTOL[spec.execution.solver]
    tol = np.asarray(spec.execution.material_balance_atol_fmol)
    with np.errstate(all="ignore"):
        values = balances(row, p)
        _, limits = ledgers.ledger_limits(
            row, p, tol, rtol, steps=int(checkpoint.step_index),
            magnitudes=magnitudes(row, p, xp=np),
        )  # fmt: skip
        pairs = {
            name: _worst(value, bound)
            for (name, value), bound in zip(values.items(), limits, strict=True)
        }
    if energy.selected(spec):
        corrected, allowance = energy.end_pair(model, spec, checkpoint)
        pairs["energy"] = (float(corrected), float(allowance))
    return pairs


def _worst(value, bound):
    """(residual, tolerance) at the element with the largest |residual| / tolerance."""
    value = np.asarray(value, dtype=float)
    limit = np.broadcast_to(np.asarray(bound, dtype=float), value.shape)
    if value.size == 0:
        return 0.0, 0.0
    usable = np.isfinite(value) & np.isfinite(limit) & (limit > 0)
    ratio = np.where(
        usable,
        np.abs(value) / np.where(usable, limit, 1.0),
        np.where((value == 0) & (limit == 0), 0.0, np.inf),
    )
    index = np.unravel_index(int(np.argmax(ratio)), value.shape) if value.ndim else ()
    return float(value[index]), float(limit[index])
