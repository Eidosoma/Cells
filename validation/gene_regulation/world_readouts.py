"""Every place's series of one composite run, keyed by ID: rows, the gene unit's books and counters,
generations' own counters, replacement records, labels, heats and free energy.

Shared, live tooling (FR-38 v3's exporter extensions, docs/FR38_THIRD_COMPARISON_PROTOCOL.md §6
item 1: the replacement records, the two-cell and node records, the generations' series and G's
event terms). It reads a run of `cells.model.resolved_pump_composite@1` with
`cells.operator.templated_polymerisation@1` through the plain path (cells.execution.runner.run),
from the result's observations at the requested outputs, and writes nothing. Development and
registration code alike call readouts(spec, result); a caller selects and names its own table.

**The names,** one grammar: `<quantity>@<entity>`, a part after `/`. Every place is read, the held
baths' rows included; nothing is restricted to one cell (engine_run.readouts' one-cell export stays
as it is).
- Rows: `n_<row>@<place>` for every species at every cell and extracellular slot.
- The books: `H@<release>` (the hold), `C@<chain>/<j>` (j = 1 … m), `E@<chain>` (Σ_j C_j, plus H
  where the release's machine is `held`), `F@<pool>`, `W@<chain>` (r Σ_j (j − 1) C_j).
- Counters, cumulative from t = 0: `int_J_I@`, `int_S@`, `int_Q@<chain>` (completions into the
  hold); `int_Q@<release>/<fate>` (durable, short_lived); `int_D@<route>`, each loss route's net
  loss (the cells' degradations and the nodes' outside degradations); `int_T@<transfer>`, a
  transfer's signed extent; `int_E_fwd@` and `int_E_bwd@<export>`, the export's one-way parts, and
  `int_E@<export>`, their difference within the row (the engine holds no net counter).
- `int_D_row@<row>@<place>`: the sum of the row's loss routes' net losses at that place, in the
  order given (the declaration's by default), for every chain product, release fate and route
  polymer at every cell and finite node; exactly +0.0 where the row has none there.
- Replacement records (amendment S and cells.operator.scheduled_cell_replacement@1), at each
  replaced cell: `rem_C@<chain>`, `rem_W@<chain>`, `rem_H@<release>` and `G_rem@<chain>` (pJ), the
  operator's; `replaced_removed_<row>@<cell>` and `replaced_supplied_<row>@<cell>` for every
  species, the replacement's.
- Generations' own counters, `<counter>/g<k>`, for every counter of a replaced chain, release,
  degradation, transfer and export that the operator holds birth values for, k = 0 … the last
  generation: +0.0 before the birth; during the life the cumulative counter less the operator's
  recorded birth value; after the death the operator's recorded departed total. Never formed from
  the cumulative counter's own value at an event. `int_E@<export>/g<k>` is formed within the row
  from the two parts' own counters. The operator keeps the last departed generation's total only,
  so an older generation's is refused.
- Labels (cells.operator.neutral_arrival_labels@1): `label_<row>@<place>/<label>`, fl(n × share),
  at every cell and finite node (a held bath's shares never move, so none is written there);
  `removed_<row>@<cell>/<label>` and `removed_H@<release>/<label>`, the owner's records at
  replacements.
- Heats (pJ): `H_tx@<chain>` (a gene-templated chain; `H_tl@` for a species-templated one),
  `H_rel@<release>/<fate>`, `H_deg@<route>` (cells' and nodes' loss routes), `H_exp@<export>`,
  `H_tr@<transfer>`.
- Free energy (pJ, the sheet's §3.4; FR-38 v3's LAWS.md §7): `G_minus_G0`, G(t) − G(0) over the
  rows the gene unit writes (its written_rows: its listed rows at its cells and at its exports'
  nodes) and each chain's μ°_res (W + L H), each place's G in 60-digit decimal
  (engine_run.free_energy), so a row that never moves adds exactly 0. Across replacement events
  `G_out`, the departing rows at the event (the replacement's removed amounts, at the cell's
  volume) plus the operator's removed free energy, and `G_in`, the supplied rows, each cumulative.

**Keyed by ID, never by position.** Each axis is read through its owner's IDs: the model's cells,
extracellular slots and species; the operator's view sets (pools, chains, releases, degradations,
transfers, exports, outside degradations); the bound layout's one-hot maps for the replaced
entities (poly_rep_*_hot); the label owner's derived species and labels and its pool reporters.

refusal_kind maps what a run raised to FR-38 v3's kinds (its TABLE.md §5), by the stage that
raised it and the engine's own check names; the caller's README states the mapping.
"""

import re

import numpy as np

from cells.definitions.pump_composite_spec import entries
from cells.definitions.specs import ConfigError
from cells.execution.errors import NumericalError, failed_check
from cells.operators import species_labels
from cells.operators import templated_polymerisation as polymerisation
from cells.registry.models import get_model
from validation.gene_regulation.engine_run import free_energy, sheet_c0

POLY = polymerisation.LAW_ID
COUNTERS = ("int_J_I", "int_S", "int_Q")  # polymerisation.CHAIN_COUNTERS' order.
PARTS = {"forward": "int_E_fwd", "backward": "int_E_bwd"}  # polymerisation.EXPORT_PARTS.
STAGES = ("definition", "admission", "run")


def declarations(spec):
    """(the polymerisation's (operator, declaration), the label owner's or None)."""
    poly = owner = None
    for op, declaration, _ in entries(spec):
        if op.LAW_ID == POLY:
            poly = (op, declaration)
        elif getattr(op, "LABEL_OWNER", False):
            owner = (op, declaration)
    if poly is None:
        raise ValueError(f"the definition declares no {POLY}")
    return poly, owner


def layout(spec):
    """The bound layout of the definition (its initial values' parameters)."""
    return get_model(spec.model).initial_values(spec)[1]


def _hot(p, name):
    """Each row's one entity index of a one-hot map [replaced entity, entity]."""
    rows = np.asarray(getattr(p, name))
    out = []
    for row in rows:
        (k,) = np.flatnonzero(row)
        out.append(int(k))
    return out


def _class(p, r):
    """The release's one class index (one class per release, D296)."""
    (k,) = np.flatnonzero(np.asarray(p.poly_rel_classes)[r])
    return int(k)


def _sum(terms):
    """Left to right in binary64, from the first term (never empty)."""
    total = terms[0]
    for x in terms[1:]:
        total = total + x
    return total


def _generations(name, x, birth, departed, g):
    """{name/g<k>: series} (module docstring): +0.0 before the birth, x − birth in the life, the
    departed total after it."""
    out = {}
    for k in range(int(np.max(g)) + 1):
        if np.any(g > k + 1):
            raise ValueError(f"{name}: generation {k}'s total is no longer held (the last only)")
        out[f"{name}/g{k}"] = np.where(g == k, x - birth, np.where(g == k + 1, departed, 0.0))
    return out


def readouts(spec, result, *, loss_order=None, origin=None):
    """{name: float64 array over the outputs} of one run (module docstring). loss_order: the route
    IDs in the order int_D_row sums them (the declaration's by default). origin: for a run resumed
    from a checkpoint, whose first output is later than t = 0, the run's t = 0 row as these series
    (origin_row): G_minus_G0's G(0) and the event records' start are read from it, so that a
    resumed part's G series are an uninterrupted run's, bit for bit."""
    o = result.observations
    model = spec.model
    (op, block), owner = declarations(spec)
    p = layout(spec)
    species = list(model.species_ids)
    cells = [c.id for c in model.cells]
    outside = [e.id for e in model.extracellular]
    held = {e.id for e in model.extracellular if e.reservoir}
    finite = [e for e in outside if e not in held]
    volume = {c.id: c.volume_pL for c in model.cells} | {
        e.id: e.volume_pL for e in model.extracellular
    }
    releases = polymerisation.releases_of(block)
    a = {name: np.asarray(getattr(o, name)) for name in model_fields(o)}
    out = {}

    # Rows, at every place.
    for i, row in enumerate(species):
        for c, cell in enumerate(cells):
            out[f"n_{row}@{cell}"] = a["amount"][:, i, c]
        for k, slot in enumerate(outside):
            out[f"n_{row}@{slot}"] = a["extracellular_amount"][:, i, k]

    # The books and counters.
    for k, pool in enumerate(block.pools):
        out[f"F@{pool.id}"] = a["poly_free_machines_fmol"][:, k]
    hold = {}
    for r, (_, release) in enumerate(releases):
        cls = _class(p, r)
        hold[release.id] = a["poly_hold_fmol"][:, r, cls]
        out[f"H@{release.id}"] = hold[release.id]
        for f, fate in enumerate(polymerisation.FATES):
            out[f"int_Q@{release.id}/{fate}"] = a["poly_hold_released_fmol"][:, r, cls, f]
            out[f"H_rel@{release.id}/{fate}"] = a["poly_release_heat_pJ"][:, r, cls, f]
    for k, chain in enumerate(block.chains):
        stages = a["poly_complexes_fmol"][:, k, : chain.stages]
        for j in range(chain.stages):
            out[f"C@{chain.id}/{j + 1}"] = stages[:, j]
        engaged = _sum([stages[:, j] for j in range(chain.stages)])
        for c, release in releases:
            if c.id == chain.id and release.machine == "held":
                engaged = engaged + hold[release.id]
        out[f"E@{chain.id}"] = engaged
        r_stage = chain.residues // chain.stages
        out[f"W@{chain.id}"] = r_stage * _sum(
            [(j * 1.0) * stages[:, j] for j in range(chain.stages)]
        )
        for counter, field in zip(COUNTERS, polymerisation.CHAIN_COUNTERS, strict=True):
            out[f"{counter}@{chain.id}"] = a[field][:, k]
        heat = "H_tx" if chain.template_copies is not None else "H_tl"
        out[f"{heat}@{chain.id}"] = a["poly_chain_heat_pJ"][:, k]
    for k, route in enumerate(block.degradations):
        out[f"int_D@{route.id}"] = a["poly_degraded_fmol"][:, k]
        out[f"H_deg@{route.id}"] = a["poly_degradation_heat_pJ"][:, k]
    for k, route in enumerate(block.outside_degradations):
        out[f"int_D@{route.id}"] = a["poly_outside_degraded_fmol"][:, k]
        out[f"H_deg@{route.id}"] = a["poly_outside_degradation_heat_pJ"][:, k]
    for k, transfer in enumerate(block.transfers):
        out[f"int_T@{transfer.id}"] = a["poly_transferred_fmol"][:, k]
        out[f"H_tr@{transfer.id}"] = a["poly_transfer_heat_pJ"][:, k]
    for k, export in enumerate(block.exports):
        fwd, bwd = a["poly_export_forward_fmol"][:, k], a["poly_export_backward_fmol"][:, k]
        out[f"int_E_fwd@{export.id}"], out[f"int_E_bwd@{export.id}"] = fwd, bwd
        out[f"int_E@{export.id}"] = fwd - bwd
        out[f"H_exp@{export.id}"] = a["poly_export_heat_pJ"][:, k]

    # The summed loss, per row and place.
    routes = {d.id: (d.polymer, d.cell) for d in block.degradations}
    routes |= {d.id: (d.polymer, d.node) for d in block.outside_degradations}
    order = list(routes) if loss_order is None else [r for r in loss_order if r in routes]
    if set(order) != set(routes):
        raise ValueError(f"loss_order {loss_order} does not name every route {sorted(routes)}")
    rows = list(
        dict.fromkeys(
            [c.product for c in block.chains]
            + [row for _, r in releases for row in r.rows()]
            + [polymer for polymer, _ in routes.values()]
        )
    )
    zero = np.zeros(len(a["amount"]))
    for row in rows:
        for where in (*cells, *finite):
            terms = [out[f"int_D@{rid}"] for rid in order if routes[rid] == (row, where)]
            out[f"int_D_row@{row}@{where}"] = _sum(terms) if terms else zero + 0.0

    # Replacement records and generations.
    replaced = [cells[c] for c in np.asarray(p.poly_rep_slot_cell).tolist()]
    if replaced:
        applied = a["poly_rep_applied"]
        slot_of = {}
        for kind, hot in (
            ("chain", "poly_rep_chain_slot_hot"),
            ("release", "poly_rep_release_slot_hot"),
            ("degradation", "poly_rep_degradation_slot_hot"),
            ("transfer", "poly_rep_transfer_slot_hot"),
            ("export", "poly_rep_export_slot_hot"),
        ):
            slot_of[kind] = _hot(p, hot)
        for rc, k in enumerate(_hot(p, "poly_rep_chain_hot")):
            chain = block.chains[k]
            g = applied[:, slot_of["chain"][rc]]
            out[f"rem_C@{chain.id}"] = a["poly_rep_chains_removed_fmol"][:, rc]
            out[f"rem_W@{chain.id}"] = a["poly_rep_residues_removed_fmol"][:, rc]
            out[f"G_rem@{chain.id}"] = a["poly_rep_removed_energy_pJ"][:, rc]
            for j, counter in enumerate(COUNTERS):
                name = f"{counter}@{chain.id}"
                out |= _generations(
                    name,
                    out[name],
                    a["poly_rep_chain_birth_fmol"][:, rc, j],
                    a["poly_rep_chain_departed_fmol"][:, rc, j],
                    g,
                )
        for rr, k in enumerate(_hot(p, "poly_rep_release_hot")):
            release = releases[k][1]
            cls = _class(p, k)
            g = applied[:, slot_of["release"][rr]]
            out[f"rem_H@{release.id}"] = a["poly_rep_hold_removed_fmol"][:, rr, cls]
            for f, fate in enumerate(polymerisation.FATES):
                name = f"int_Q@{release.id}/{fate}"
                out |= _generations(
                    name,
                    out[name],
                    a["poly_rep_release_birth_fmol"][:, rr, cls, f],
                    a["poly_rep_release_departed_fmol"][:, rr, cls, f],
                    g,
                )
        for rd, k in enumerate(_hot(p, "poly_rep_degradation_hot")):
            name = f"int_D@{block.degradations[k].id}"
            out |= _generations(
                name,
                out[name],
                a["poly_rep_degradation_birth_fmol"][:, rd],
                a["poly_rep_degradation_departed_fmol"][:, rd],
                applied[:, slot_of["degradation"][rd]],
            )
        for rt, k in enumerate(_hot(p, "poly_rep_transfer_hot")):
            name = f"int_T@{block.transfers[k].id}"
            out |= _generations(
                name,
                out[name],
                a["poly_rep_transfer_birth_fmol"][:, rt],
                a["poly_rep_transfer_departed_fmol"][:, rt],
                applied[:, slot_of["transfer"][rt]],
            )
        for re_, k in enumerate(_hot(p, "poly_rep_export_hot")):
            export = block.exports[k]
            g = applied[:, slot_of["export"][re_]]
            own = {}
            for j, part in enumerate(polymerisation.EXPORT_PARTS):
                name = f"{PARTS[part]}@{export.id}"
                own[part] = _generations(
                    name,
                    out[name],
                    a["poly_rep_export_birth_fmol"][:, re_, j],
                    a["poly_rep_export_departed_fmol"][:, re_, j],
                    g,
                )
                out |= own[part]
            for key in own["forward"]:
                gk = key.rsplit("/", 1)[1]
                out[f"int_E@{export.id}/{gk}"] = (
                    own["forward"][key] - own["backward"][f"int_E_bwd@{export.id}/{gk}"]
                )
        for cell in dict.fromkeys(replaced):
            c = cells.index(cell)
            for i, row in enumerate(species):
                out[f"replaced_removed_{row}@{cell}"] = a["replacement_removed_fmol"][:, i, c]
                out[f"replaced_supplied_{row}@{cell}"] = a["replacement_supplied_fmol"][:, i, c]

    # Labels.
    if owner is not None:
        labelled = [(s.id, s.labels) for s in species_labels.derived(spec, owner[1])[0].species]
        for m, (row, labels) in enumerate(labelled):
            i = species.index(row)
            for c, cell in enumerate(cells):
                for k, label in enumerate(labels):
                    out[f"label_{row}@{cell}/{label}"] = (
                        a["amount"][:, i, c] * a["label_share"][:, m, k, c]
                    )
            for where in finite:
                e = outside.index(where)
                for k, label in enumerate(labels):
                    out[f"label_{row}@{where}/{label}"] = (
                        a["extracellular_amount"][:, i, e] * a["label_outside_share"][:, m, k, e]
                    )
        if replaced and a["label_removed_fmol"].shape[1]:
            for m, (row, labels) in enumerate(labelled):
                for cell in dict.fromkeys(replaced):
                    c = cells.index(cell)
                    for k, label in enumerate(labels):
                        out[f"removed_{row}@{cell}/{label}"] = a["label_removed_fmol"][:, m, k, c]
            owners = [o_.LAW_ID for o_, _ in species_labels.reporters(spec, "LABEL_POOLS")]
            if POLY in owners and a["label_pool_removed_fmol"].shape[1]:
                q = owners.index(POLY)
                row_labels = dict(labelled)
                for pool, (rid, durable, _) in enumerate(op.label_pools(block)):
                    for k, label in enumerate(row_labels.get(durable, ())):
                        out[f"removed_H@{rid}/{label}"] = a["label_pool_removed_fmol"][
                            :, q, k, pool
                        ]

    # Free energy.
    out |= free_energy_series(spec, block, op, a, out, cells, outside, volume, replaced, origin)
    return out


def origin_row(spec):
    """The run's t = 0 row as readouts' series: the definition's initial state, observed by the
    model's own observe_history as a run observes its first accepted row (host side)."""
    from types import SimpleNamespace

    model = get_model(spec.model)
    state, p = model.initial_values(spec)
    history = type(state)(*(np.asarray(v)[None] for v in state))
    times = np.zeros(1)
    observations = model.observe_history(times, history, p, times, spec)
    return readouts(spec, SimpleNamespace(observations=observations))


def model_fields(o):
    from dataclasses import fields

    return [f.name for f in fields(o)]


def free_energy_series(spec, block, op, a, out, cells, outside, volume, replaced, origin=None):
    """G_minus_G0, and across events G_out and G_in (module docstring). origin: readouts'."""
    mu = dict(zip([s.id for s in block.species], block.mu_RT, strict=True))
    shift = float(np.log(block.c0_mM / sheet_c0()))
    residue_mu = {c.id: (mu[c.product] - shift) / c.residues for c in block.chains}
    written = {}
    for row, where in op.written_rows(spec, block):
        written.setdefault(where, []).append(row)
    transit_of = {cell: [] for cell in cells}
    for chain in block.chains:
        transit_of[chain.cell].append(chain)
    held_of = {
        c.id: [r for ch, r in polymerisation.releases_of(block) if ch.id == c.id]
        for c in block.chains
    }
    n = len(a["amount"])

    def g_at(series, t):
        g = 0
        for where, rows in written.items():
            amounts = {row: float(series[f"n_{row}@{where}"][t]) for row in rows}
            transit, res = {}, {}
            for chain in transit_of.get(where, ()):
                transit[chain.id], res[chain.id] = (
                    float(series[f"W@{chain.id}"][t]),
                    residue_mu[chain.id],
                )
                for r in held_of[chain.id]:
                    key = f"{chain.id}#{r.id}"
                    transit[key] = chain.residues * float(series[f"H@{r.id}"][t])
                    res[key] = residue_mu[chain.id]
            g += free_energy(amounts, transit, mu, res, volume[where], block.c0_mM)
        return g

    g0 = g_at(out if origin is None else origin, 0)  # G(0): the first output, or the run's t = 0.
    series = {"G_minus_G0": np.array([float(g_at(out, t) - g0) for t in range(n)])}
    if replaced:
        g_out, g_in = np.zeros(n), np.zeros(n)
        listed = [s.id for s in block.species]
        for cell in dict.fromkeys(replaced):
            rem = [chain.id for chain in transit_of[cell] if f"G_rem@{chain.id}" in out]
            run_out = run_in = 0
            # Each output against the row before it: the first output is t = 0 itself, unless
            # the run resumed, whose first output is read against the run's t = 0 (origin).
            for t in range(0 if origin is not None else 1, n):
                before, b = (origin, 0) if t == 0 else (out, t - 1)
                for record, total in (("removed", "out"), ("supplied", "in")):
                    step = {
                        row: float(out[f"replaced_{record}_{row}@{cell}"][t])
                        - float(before[f"replaced_{record}_{row}@{cell}"][b])
                        for row in listed
                    }
                    step = {row: x for row, x in step.items() if x != 0.0}
                    if step:
                        value = free_energy(step, {}, mu, {}, volume[cell], block.c0_mM)
                        if total == "out":
                            run_out += value
                        else:
                            run_in += value
                g_out[t] += float(run_out) + sum(float(out[f"G_rem@{c}"][t]) for c in rem)
                g_in[t] += float(run_in)
        series |= {"G_out": g_out, "G_in": g_in}
    return series


# ------------------------------------------------------------------ refusals
STEP = re.compile(r"accepted step (\d+)")
DOMAIN_STOP = re.compile(r"\bdomain failure\b")  # The runner's stepper refusals (runner.py).


def refusal_kind(error, stage, model=None):
    """FR-38 v3's kind (its TABLE.md §5) of what a run raised at `stage` (STAGES): `domain`,
    `definition`, `check` or `harness`.
    - definition (parse and bind): a ConfigError is `definition`;
    - admission (cells.execution.runner.timeline: the trace budget and the step checks, X2's
      among them): a ConfigError of the step checks is `domain` (a step outside a declared
      domain), the trace budget's `definition`;
    - run: a NumericalError that is a domain stop is `domain`, whichever form it takes: the
      stepper's refusal of a step outside the operators' domains (cells.execution.runner's
      "domain failure" messages: a loss's or the export's affinity above −1, a concentration
      above 1 M, a non-positive amount), or a row whose head is the model's `domain` check. Any
      other NumericalError (a ledger, the heat's monotonicity, X2's per-row cap and its whole-run
      conditions) is `check`;
    - anything else, at any stage, is `harness`."""
    if stage not in STAGES:
        raise ValueError(f"stage {stage!r} is not one of {STAGES}")
    if isinstance(error, ConfigError):
        if stage == "admission":
            return "definition" if "max_trace_bytes" in str(error) else "domain"
        return "definition"
    if isinstance(error, NumericalError) and stage == "run":
        if DOMAIN_STOP.search(str(error)):
            return "domain"
        if model is not None:
            check = failed_check(str(error), model.DEVICE_CHECKS, model.device_failure_message)
            if check == "domain":
                return "domain"
        return "check"
    return "harness"


def failed_step(error):
    """The accepted step a stop's message names (errors.stop_message), or None."""
    found = STEP.search(str(error))
    return None if found is None else int(found.group(1))
