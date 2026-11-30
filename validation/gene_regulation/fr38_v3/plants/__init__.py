"""FR-38 v3's in-process patch plants (CRITERIA.md §6.1, §6.2), never in src/.

Each plant replaces one engine function in its run's own process, before its first compile. The
replacement is a wrapper of the engine's own function that makes the registered change and nothing
else. apply(name, part, spec) installs it after the plant's definition is parsed and returns the
entry's `host_patch` {id, target, change}. The non-builder reviewer checks each against src/ before
the registration tag.

Each plant, its target (a module attribute) and its wrapper:
- Pa2, species_labels.source_controls: each producer's derived schedule paired with the chains in
  declaration order, by position, not by chain ID.
- Pa3, species_labels.advance_event: at a replacement, each departing row's whole pre-event amount
  recorded at cell_0-g1-tx_a; the hold's record left at its base.
- Pa4, templated_polymerisation.poly_event: each counter's birth value left at the founder's, the
  departed totals as the event records them.
- Pa5, cells.records.io.load_snapshot (part 2): the loaded state's replacements applied per slot
  and every birth value reset to their values before any event.
- Pc1, templated_polymerisation._export_moves: one net transfer from the cell to the node at the
  cell's shares, in place of the two one-way parts.
- Pc2, templated_polymerisation._export_moves: the backward part leaves the node by its shares and
  enters the cell at the species' label in force, the node's shares dropped.
- Pc4, templated_polymerisation.one_way_moves: the outside degradation's re-synthesis entering at
  cell_0-g0-tx-win, not at the species' label in force.
- Pd5, templated_polymerisation.fluxes: deg_R_b's net flux and backward part at deg_R_a's
  affinity, its stoichiometry (R to M2) kept.
"""

import dataclasses

import numpy as np

TP, SL = "cells.operators.templated_polymerisation", "cells.operators.species_labels"
CHANGES = {  # Each plant's registered target and change, as inputs.json's runs state them.
    "Pa2": (
        f"{SL}.source_controls",
        "each producer's derived schedule is paired with the chains in declaration order, "
        "not by chain ID",
    ),
    "Pa3": (
        f"{SL}.advance_event",
        "each departing row's whole pre-event amount is recorded at cell_0-g1-tx_a",
    ),
    "Pa4": (
        f"{TP}.poly_event",
        "each counter's birth value is left at the founder's, so the newcomer's own counters "
        "read cumulative from t = 0",
    ),
    "Pa5": (
        "cells.records.io.load_snapshot",
        "the replacements applied per slot and the counters' birth values are reset to their "
        "values before any event",
    ),
    "Pc1": (
        f"{TP}._export_moves",
        "one net transfer J_E from the cell to the node at the cell's shares, in place of the "
        "two one-way parts",
    ),
    "Pc2": (
        f"{TP}._export_moves",
        "the backward part enters the cell at the species' label in force (resyn), its node "
        "shares dropped",
    ),
    "Pc4": (
        f"{TP}.one_way_moves",
        "the outside degradation's re-synthesis enters at cell_0-g0-tx-win, not at the "
        "species' label in force",
    ),
    "Pd5": (
        f"{TP}.fluxes",
        "deg_R_b's backward part k_b n e^(y_a), at deg_R_a's affinity; its net move still "
        "returns M2",
    ),
}
BIRTHS = (
    "poly_rep_chain_birth_fmol",
    "poly_rep_release_birth_fmol",
    "poly_rep_degradation_birth_fmol",
    "poly_rep_transfer_birth_fmol",
    "poly_rep_export_birth_fmol",
)


def apply(name, part, spec, registered):
    """Install plant `name`'s patch (part: a restart's part, or None) and return its host_patch:
    the function it replaces, and `registered`, its change in the registered words (the run's
    `change.change` in the inputs file)."""
    if name not in CHANGES:
        raise ValueError(f"no in-process patch is registered for {name!r}")
    target, _ = CHANGES[name]
    if name != "Pa5" or part == "part 2":  # Pa5's part 1 runs unpatched, its negative control.
        globals()[f"_{name.lower()}"](spec)
    return dict(id=name, target=target, change=registered)


def _labels(spec):
    """{labelled species: its labels} of the definition's label owner (amendment G's included)."""
    from validation.gene_regulation import world_readouts

    _, owner = world_readouts.declarations(spec)
    from cells.operators import species_labels

    return {s.id: list(s.labels) for s in species_labels.derived(spec, owner[1])[0].species}


def _onehot(spec, label):
    """[labelled species, label slot] one-hot at `label` (zeros for a species without it)."""
    labels = _labels(spec)
    width = max(len(v) for v in labels.values())
    out = np.zeros((len(labels), width))
    for m, names in enumerate(labels.values()):
        if label in names:
            out[m, names.index(label)] = 1.0
    if not out.any():
        raise ValueError(f"no labelled species carries {label!r}")
    return out


def _pa2(spec):
    from cells.operators import species_labels as sl

    original = sl.source_controls

    def source_controls(spec_, declaration, schedule, times):
        chains = [
            source
            for op, d in sl.reporters(spec_, "LABEL_SOURCES")
            for source, _, _ in op.label_sources(d)
        ]
        keyed = [
            key
            for key, _ in schedule
            if isinstance(key, tuple) and len(key) == 2 and key[1] in chains
        ]
        remap = {}
        for name in dict.fromkeys(k[0] for k in keyed):
            mine = sorted(k for k in keyed if k[0] == name)  # The derived order: by chain ID.
            ordered = [c for c in chains if (name, c) in mine]  # The chains' declaration order.
            remap |= {key: (name, chain) for key, chain in zip(mine, ordered, strict=True)}
        return original(spec_, declaration, tuple((remap.get(k, k), c) for k, c in schedule), times)

    sl.source_controls = source_controls


def _pa3(spec):
    from cells.operators import species_labels as sl

    original = sl.advance_event
    onehot = _onehot(spec, "cell_0-g1-tx_a")

    def advance_event(before, end, report, control, p, *, kind, xp=None, pool=None):
        out = original(before, end, report, control, p, kind=kind, xp=xp, pool=pool)
        if pool is not None or kind == sl.EXCHANGED or not before.label_removed_fmol.shape[0]:
            return out
        rows = xp.where(report[None, :], sl.amounts(before, p, xp=xp)[0], 0.0)  # [m, cell]
        record = end.label_removed_fmol + rows[:, None, :] * xp.asarray(onehot)[:, :, None]
        return out._replace(label_removed_fmol=record)

    sl.advance_event = advance_event


def _pa4(spec):
    from cells.operators import templated_polymerisation as tp

    original = tp.poly_event

    def poly_event(state, control, p, *, xp=tp.jnp):
        new, valid, removed = original(state, control, p, xp=xp)
        if valid is None:
            return new, valid, removed
        return new._replace(**{k: getattr(state, k) for k in BIRTHS}), valid, removed

    tp.poly_event = poly_event


def _pa5(spec):
    from cells.records import io
    from cells.registry.models import get_model

    original = io.load_snapshot
    first = get_model(spec.model).initial_values(spec)[0]  # The values before any event.

    def load_snapshot(directory, **kwargs):  # The caller's own arguments, passed on unread.
        loaded = original(directory, **kwargs)
        state = loaded.checkpoint.state
        reset = {k: np.asarray(getattr(first, k)) for k in ("poly_rep_applied", *BIRTHS)}
        checkpoint = dataclasses.replace(loaded.checkpoint, state=state._replace(**reset))
        return dataclasses.replace(loaded, checkpoint=checkpoint)

    io.load_snapshot = load_snapshot


def _export_patch(net):
    from cells.operators import templated_polymerisation as tp

    original = tp._export_moves

    def _export_moves(out, window, extents, parts, pick, p, *, xp):
        out, window, (amount, origin, destination) = original(
            out, window, extents, parts, pick, p, xp=xp
        )
        n = amount.shape[0] // 2  # The forward parts, then the backward parts (one per export).
        if net:  # Pc1: one transfer, cell to node, at the cell's shares.
            return out, window, (amount[:n] - amount[n:], origin[:n], destination[:n])
        rows = (extents[-2][:, None] * p.poly_exp_row).T  # [k, export]: each backward part.
        at_cell = rows @ p.poly_exp_cell  # [k, cell]
        at_node = rows @ (p.poly_exp_node @ p.poly_out_slot_hot)  # [k, outside slot]
        out = out + xp.concatenate(
            (xp.zeros_like(at_cell), at_node), axis=1
        )  # By the node's shares.
        window = window + xp.concatenate(
            (at_cell, xp.zeros_like(at_node)), axis=1
        )  # At the label in force.
        return out, window, (amount[:n], origin[:n], destination[:n])

    tp._export_moves = _export_moves


def _pc1(spec):
    _export_patch(net=True)


def _pc2(spec):
    _export_patch(net=False)


def _pc4(spec):
    from cells.operators import templated_polymerisation as tp

    original = tp.one_way_moves
    win = _onehot(spec, "cell_0-g0-tx-win")

    def one_way_moves(extents, parts, labels, p, *, xp, holds=None):
        out, into, pools = original(extents, parts, labels, p, xp=xp, holds=holds)
        rows, arrival, _ = labels
        pick = xp.where(p.poly_rows[None, :] == xp.asarray(rows)[:, None], 1.0, 0.0)  # [m, k]
        back = (parts["odeg_backward"][:, None] * p.poly_odeg_polymer).T @ p.poly_odeg_node
        amount = pick @ (back @ p.poly_out_slot_hot)  # [m, outside slot]: the re-synthesis.
        move = (xp.asarray(win) - arrival)[:, :, None] * amount[:, None, :]
        pad = xp.zeros(into.shape[:-1] + (into.shape[-1] - amount.shape[-1],))
        return out, into + xp.concatenate((pad, move), axis=-1), pools

    tp.one_way_moves = one_way_moves


def _pd5(spec):
    from cells.operators import templated_polymerisation as tp
    from validation.gene_regulation import world_readouts

    (_, block), _ = world_readouts.declarations(spec)
    ids = [d.id for d in block.degradations]
    a, b = ids.index("deg_R_a"), ids.index("deg_R_b")
    original = tp.fluxes

    def fluxes(
        n,
        free,
        complexes,
        controls,
        p,
        volume,
        *,
        xp,
        hold=None,
        one_way=False,
        n_o=None,
        volume_o=None,
    ):
        routes, info = original(
            n, free, complexes, controls, p, volume, xp=xp, hold=hold, one_way=one_way, n_o=n_o,
            volume_o=volume_o,
        )  # fmt: skip
        deg_rate = controls[1]
        mu = p.poly_mu_RT[:, None] + xp.log(
            n / volume[None, :] / p.poly_c0_mM
        )  # As fluxes forms it.
        n_deg, mu_deg = p.poly_deg_cell @ n.T, p.poly_deg_cell @ mu.T
        polymer = tp.species_sum((p.poly_deg_polymer * n_deg).T, xp=xp)
        y = (
            p.poly_deg_length * tp.species_sum((p.poly_deg_monomers * mu_deg).T, xp=xp)
            - tp.species_sum((p.poly_deg_polymer * mu_deg).T, xp=xp)
        ) / p.poly_deg_length
        y = xp.where(xp.arange(y.shape[0]) == b, y[a], y)  # deg_R_b at deg_R_a's affinity.
        j_deg = deg_rate * polymer * -xp.expm1(y)
        info = dict(info)
        info["used"] = (
            info["used"] + (p.poly_deg_polymer * (j_deg - routes[2])[:, None]).T @ p.poly_deg_cell
        )
        if one_way:
            info["deg_backward"] = info["deg_forward"] * xp.exp(y)
        return (routes[0], routes[1], j_deg, *routes[3:]), info

    tp.fluxes = fluxes
