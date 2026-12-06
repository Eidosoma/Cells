"""cells.operator.size_threshold_division@1: division when a join brings the membrane to a size (OL6 S7).

The design is the OL6 design note's §6.8 (G2; tag ol6-design-note-2026-11-22, D304), and its
interface contract is Protocol G's §3 (tag ol6-protocol-g-registered-2026-11-23), fixed before this
was written. It is @1's cells.operator.size_threshold_fission@1 (assembly_lineages/fission.py) with the same
draw layout, partition, continuation and keys, in version 2's worlds. Its first users are Protocol
G's scope 2 (the GARD limit through 50 fissions), OL9's ladder from the GARD limit, and Syn3A's
F14 (a state-triggered division with a stochastic partition).

**The world** declares
`division = {law: cells.operator.size_threshold_division@1, size, partition: {rule: exact_fraction,
fraction}, continuation: first}`, in a single lineage.

**The trigger.** A committed event that moves one molecule into the membrane and brings the
membrane's count N to `size`. Every step of such a world changes N by at most one molecule (the
parse refuses others), so the boundary is exact: there is no overshoot and nothing is trimmed. A
daughter is never born at the size, since floor(f N) < N, so no division waits at a birth.

**The draw.** Domain 2 (partition), keyed by the parent's carrier key, at counter 0 (a parent
divides once). The occupied places are listed by type in declared order, the membrane's places in
place order: places 0 .. n_0 − 1 hold the first membrane place's species, the next n_1 the
second's, and so on. Place k takes the k-th uniform, and only the first N are read
(streams.block). Under JAX's partitionable threefry, which every run of the family requires, they
are the first N of any longer draw at the same address, @1's draw of molecule_capacity uniforms
among them.

**The partition** (`exact_fraction`, fraction f). Rank the places by u ascending, ties by place.
The first floor(f N), computed in float64 as @1's take is, go to the first daughter, and the second
daughter is the parent less the first. So no molecule is made or lost.

**Continuation and keys** (`first`; keys.py's rule). Both daughters take keys from the parent's
counter, `s:c` and `s:c+1`, with the first daughter the lower, and the counter moves to `s:c+2`. The
first daughter is followed: it continues the counter and becomes the slot's occupant. Its event
stream (domain 1, its key) starts at counter 0, its age. The division takes no time: the next
event's wait is drawn from the daughter's stream, from the trigger's time. The second daughter
leaves for the sink (sink:discard).

**The booking.** The work w = F_m(first) + F_m(second) − F_m(parent) is from an unmodelled agent
(signed; source:unmodelled_agent), with F_m(x) the membrane's own part of F: F less F with the
membrane emptied, so the pool's part cancels. The sink takes F_m(second). So
F(after) − F(before) = w − F_m(second), and the books close.

**The device** (`program`). The kernel's event runs unchanged. Each lane carries its division flag
beside it, as OL6 S4's device clock is carried, so kernel.Lane, Structure and Layout are untouched.
- A trigger raises the flag.
- A lane whose flag is up passes through the rest of its chunk unchanged, its events not
  committed.
- The host divides each flagged lane after the chunk (runner.py), then lowers the flag.

A trigger that is also the event guard's last event divides, and the lineage then ends
`event_limit`.

**Version 1 refuses:**
- a geometry (D2, cells.operator.shear_fission@1, is the physical division);
- finite lumen places;
- a step that changes N by more than one molecule;
- a founder at or above the size;
- floor(f size) < 1;
- a size above the molecule capacity;
- population mode, schedules and the diagnostic record;
- the deterministic representation (cells.assembly_representation.rate_equations@1).
"""

import functools
import math
from dataclasses import dataclass
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions.specs import ConfigError, bounded_integer, finite_number
from cells.models.assembly_lineages_v2 import MODEL_ID, SIZE_THRESHOLD_DIVISION, kernel, streams
from cells.models.assembly_lineages_v2 import world as world_rules
from cells.models.assembly_lineages_v2.interfaces import AssemblyOperator
from cells.modules import Citation

# The registration call is the registry's own (the surface exports it in module stage 1).
from cells.registry import operators as operator_registry

RULES = {"exact_fraction": "fraction"}
CONTINUATIONS = ("first", "both")
KEYS = {"law", "size", "partition", "continuation"}
BOTH_KEYS = KEYS | {"slots"}
MAX_SIZE = 2**20  # @1's (fission.py)
DAUGHTERS = 2

CONTRACT = {  # Protocol G §3's interface contract, in the operator's words (a run record's).
    "trigger": "a committed event that moves one molecule into the membrane and brings its count "
    "N to `size` (exact: every step changes N by at most one molecule); a daughter is never born "
    "at the size (floor(f N) < N)",
    "places": "the occupied membrane places listed by type in declared order (the membrane's "
    "places in place order): places 0 .. n_0 - 1 hold the first membrane place's species, the next "
    "n_1 the second's, and so on; N places",
    "draw": "domain 2 (partition), keyed by the parent's carrier key, at counter 0; place k takes "
    "the k-th uniform; only the first N are read (under JAX's partitionable threefry, the first N "
    "of any longer draw at the same address, @1's draw of molecule_capacity uniforms among them)",
    "exact_fraction": "take = floor(f * N) in float64; rank the places by u ascending, ties by "
    "place; the first `take` go to the first daughter",
    "second_daughter": "the parent less the first daughter",
    "continuation": "first: the first daughter is followed and the second leaves for the sink; "
    "both: both daughters continue on one shared finite pool across `slots` membrane slots, "
    "retaining extinct descendants in the life table and reporting status 'incomplete' if slots "
    "run out",
    "keys": "the daughters take s:c and s:c+1 from the parent's counter, the first the lower; the "
    "first continues the parent's sub-lineage and occupies the parent's slot. Under 'first', the "
    "second leaves for the sink and the first's event stream (domain 1, its key) starts at counter "
    "0, its age (keys.py's rule, as @1's). Under 'both', the second daughter opens the next "
    "sub-lineage in the lowest free slot and both continue on the shared world stream (domain 5)",
    "clock": "the division takes no time: under 'first', the next event's wait is drawn from the "
    "daughter's stream from the trigger's time; under 'both', one world SSA stream (domain 5) "
    "advances the pool and all living slots",
    "booking": "work = F_m(first) + F_m(second) - F_m(parent), from an unmodelled agent, signed; "
    "under 'first' the sink takes F_m(second); under 'both' both daughters remain in the world "
    "(zero sink discard) and F_m(x) is F less F with the membrane emptied",
    "event_limit": "a trigger that is also the event guard's last event divides, and the lineage "
    "then ends event_limit (or incomplete under 'both' if no free slot exists)",
}

OPERATOR = operator_registry.BUILTIN.register(
    AssemblyOperator(
        "cells.operator.size_threshold_division@1",
        host=MODEL_ID,
        provenance="cited",
        source=Citation(
            "docs/OL6_DETERMINISTIC_REPRESENTATION_DESIGN.md §6.8 (G2); docs/OL6_PROTOCOL_G.md §3 "
            "(its interface contract); @1's cells.operator.size_threshold_fission@1 (Plastic "
            "Heredity "
            "preprint v5.0, Appendix F, contract T2-02; Zenodo 10.5281/zenodo.22143269)",
            "size-triggered division with an exact random partition, floor(f N) to the first "
            "daughter, in version 2's worlds",
            "no numbers taken",
            (
                "single-molecule membrane steps only (the trigger is exact)",
                "no geometry, no lumen and a single lineage in version 1",
            ),
        ),
        test="tests/unit/test_assembly_lineages_v2_size_division.py::"
        "test_each_division_keeps_protocol_g_s_contract",
        reads="the membrane's count N (current) and its counts",
        writes="the slot's composition: the followed (first) daughter replaces the parent",
        energy_role="work: the split's change in F, from an unmodelled agent (signed); the sink "
        "takes the second daughter's F_m",
        rules={"partition": sorted(RULES), "continuation": list(CONTINUATIONS)},
        stream="partition: domain 2 by the parent's carrier key, counter 0, one uniform per "
        "occupied membrane place (the first N)",
        contract=CONTRACT,
    )
)
DECLARATION = OPERATOR.record()  # As a run record states it (records.py).


# ------------------------------------------------------------------ the declaration (parse)


def membrane_changes(world):
    """{step id: the forward's change of the membrane's count}, from the declared sides."""
    phase = {p.name: p.phase for p in world.places}
    out = {}
    for step in world.steps:
        gained = sum(n for name, n in step.products if phase[name] == world_rules.MEMBRANE)
        lost = sum(n for name, n in step.reactants if phase[name] == world_rules.MEMBRANE)
        out[step.id] = gained - lost
    return out


def parse_data(raw, world):
    """The world's division block naming this law (spec.py dispatches on the law)."""
    where = f"world: division ({SIZE_THRESHOLD_DIVISION})"
    continuation = raw.get("continuation")
    if continuation not in CONTINUATIONS:
        if "continuation" not in raw:
            raise ConfigError(
                f"{where}: missing={sorted(KEYS - set(raw))}, unknown={sorted(set(raw) - KEYS)}"
            )
        raise ConfigError(f"{where}: continuation is first or both")
    expected_keys = BOTH_KEYS if continuation == "both" else KEYS
    if set(raw) != expected_keys:
        raise ConfigError(
            f"{where}: missing={sorted(expected_keys - set(raw))}, "
            f"unknown={sorted(set(raw) - expected_keys)}"
        )
    size = bounded_integer(raw["size"], f"{where}: size", minimum=2, maximum=MAX_SIZE)
    partition = raw["partition"]
    if not isinstance(partition, dict) or partition.get("rule") not in RULES:
        raise ConfigError(f"{where}: the partition rule is one of {sorted(RULES)}")
    if set(partition) != {"rule", "fraction"}:
        raise ConfigError(f"{where}: the exact_fraction partition is {{rule, fraction}}")
    fraction = finite_number(partition["fraction"], f"{where}: fraction", positive=True)
    if not fraction < 1:
        raise ConfigError(f"{where}: fraction lies strictly between 0 and 1")
    if world.geometry is not None:
        raise ConfigError(
            f"{where}: refused with a geometry ({world.geometry[0]}) in version 1: a vesicle's "
            "physical division is cells.operator.shear_fission@1's (D2; the OL6 design note's §6.8)"
        )
    lumen = [p.name for p in world.places if p.phase == world_rules.LUMEN and not p.held]
    if lumen:
        raise ConfigError(
            f"{where}: refused with lumen places ({', '.join(lumen)}) in version 1: the partition "
            "splits the membrane's molecules"
        )
    for step_id, moved in membrane_changes(world).items():
        if abs(moved) > 1:
            raise ConfigError(
                f"{where}: step {step_id} changes the membrane's count by {moved}: the trigger is "
                "exact only when every step moves at most one molecule into or out of the membrane"
            )
    membrane = sum(
        c for p, c in zip(world.places, world.founder, strict=True)
        if p.phase == world_rules.MEMBRANE
    )  # fmt: skip
    if membrane >= size:
        raise ConfigError(
            f"{where}: the founder's membrane holds {membrane}, at or above the size {size}: the "
            "trigger is a join that brings N to the size"
        )
    if math.floor(fraction * float(size)) < 1:
        raise ConfigError(
            f"{where}: floor(fraction * size) = 0: the first daughter, the followed one, holds no "
            "molecule"
        )
    out = {
        "size": size,
        "rule": "exact_fraction",
        "fraction": fraction,
        "continuation": continuation,
    }
    if continuation == "both":
        from cells.models.assembly_lineages_v2 import population as pop_rules

        if membrane < 1:
            raise ConfigError(
                f"{where}: continuation='both' requires at least 1 founder membrane molecule"
            )
        out["slots"] = bounded_integer(
            raw["slots"], f"{where}: slots", minimum=1, maximum=pop_rules.MAX_SLOTS
        )
    return out


def data_to_dict(data):
    out = {
        "law": SIZE_THRESHOLD_DIVISION,
        "size": data["size"],
        "partition": {"rule": data["rule"], RULES[data["rule"]]: data["fraction"]},
        "continuation": data["continuation"],
    }
    if data["continuation"] == "both":
        out["slots"] = data["slots"]
    return out


def cross_checks(world, experiment, execution):
    """The experiment's and the execution's refusals (spec.py, after both parse)."""
    where = f"world: division ({SIZE_THRESHOLD_DIVISION})"
    size = world.size_division["size"]
    if size > execution.molecule_capacity:
        raise ConfigError(
            f"{where}: the size {size} is above molecule_capacity {execution.molecule_capacity}: "
            "every count is at most the capacity, the log-factorial table's last index"
        )
    if world.size_division.get("continuation") == "both" and execution.backend != "cpu":
        raise ConfigError(
            f"{where}: continuation='both' is qualified on the cpu backend only"
        )
    if experiment.schedules:
        raise ConfigError(
            f"{where}: schedules are refused beside it in version 1 (a stop's operators and a "
            "division's are not ordered yet)"
        )
    if experiment.diagnostic:
        raise ConfigError(
            f"{where}: the diagnostic record is refused beside it in version 1 (trace and "
            "uniforms record its events and draws)"
        )
    if experiment.tension_holds:
        raise ConfigError(f"{where}: tension holds are refused beside it in version 1")


# ------------------------------------------------------------------ the split (host)


def take(fraction, n):
    """floor(f N) in float64, @1's expression (fission.split)."""
    return int(np.floor(np.float64(fraction) * np.float64(n)))


def split(counts, uniforms, fraction):
    """The first daughter's counts [G] (int64): counts [G], the parent's membrane places in place
    order; uniforms, the N = sum(counts) uniforms, place k's the k-th."""
    counts = np.asarray(counts, dtype=np.int64)
    n = int(counts.sum())
    u = np.asarray(uniforms, dtype=np.float64)
    if u.shape != (n,):
        raise ValueError(f"A split reads one uniform per occupied place: {n}, not {u.shape}")
    kind = np.repeat(np.arange(counts.size), counts)  # place k's type
    order = np.argsort(u, kind="stable")  # ascending, ties by place
    return np.bincount(kind[order[: take(fraction, n)]], minlength=counts.size).astype(np.int64)


def membrane_places(world):
    """The finite membrane places, in place order (the partition's list)."""
    return np.asarray(
        [i for i, p in enumerate(world.places) if p.phase == world_rules.MEMBRANE and not p.held],
        dtype=np.int64,
    )


def uniforms(base_key, parent, n):
    """The partition's N uniforms: domain 2, the parent's key, counter 0 (streams.block, the
    plain draw bit for bit)."""
    key = streams.stream_key_data(base_key, int(parent), "partition")
    return np.asarray(streams.block(key, 0, int(n)), dtype=np.float64)


@dataclass(frozen=True)
class Division:
    """One division of the single lineage (a row of its fission table)."""

    time: float
    event: int  # the trigger's index among the lineage's committed events, from 1
    parent: int  # carrier key
    generation: int  # the parent's
    size: int  # N
    parent_counts: np.ndarray  # [P]
    daughters: np.ndarray  # [2, P]: each daughter's membrane with the pool as it is
    keys: tuple  # (first, second)
    work: float  # k_BT
    sink: float  # k_BT, F_m(second)
    uniforms: np.ndarray  # [N]


def divide(world, base_key, counts, parent, generation, next_key, time, event, energy):
    """The division of the assembly with `counts` ([P]) at its trigger; energy(counts): F_m of the
    membrane in a [P] state (k_BT). Returns a Division; the followed daughter is the first."""
    data = world.size_division
    counts = np.array(counts, dtype=np.int64)  # a copy: the caller's lane row is overwritten next
    membrane = membrane_places(world)
    n = int(counts[membrane].sum())
    if n != data["size"]:
        raise AssertionError(f"A division at N = {n}, not the size {data['size']}: a fault")
    drawn = uniforms(base_key, parent, n)
    first = split(counts[membrane], drawn, data["fraction"])
    daughters = np.repeat(counts[None, :], DAUGHTERS, axis=0)
    daughters[0, membrane] = first
    daughters[1, membrane] = counts[membrane] - first
    f_first, f_second = energy(daughters[0]), energy(daughters[1])
    work = math.fsum((f_first, f_second, -energy(counts)))
    return Division(time=time, event=event, parent=parent, generation=generation, size=n,
                    parent_counts=counts, daughters=daughters,
                    keys=(next_key, next_key + 1), work=work, sink=f_second,
                    uniforms=drawn)  # fmt: skip


# ------------------------------------------------------------------ the device's flag


def _select(flag, new, old):
    return jax.tree_util.tree_map(lambda a, b: jnp.where(flag, a, b), new, old)


def event(lane, due, layout, size, structure):
    """One event of one single-lineage lane with its division flag: kernel.event, unchanged. A lane
    whose flag is up passes through as it is (its event not committed); a committed event that
    moves a molecule into the membrane and brings N to `size` raises the flag."""
    after, out = kernel.event(lane, layout, structure)
    code = out.channel
    step = jnp.clip(jnp.abs(code) - 1, 0, structure.steps - 1)
    moved = jnp.where(code > 0, layout.step_moves[step], -layout.step_moves[step])
    reached = after.totals[kernel.MEMBRANE] == size
    trigger = out.committed & (moved > 0) & reached & ~due
    lane_after = _select(due, lane, after)
    committed = out.committed & ~due
    out = out._replace(
        committed=committed,
        channel=jnp.where(committed, code, 0),
        time=lane_after.time,
        heat=lane_after.heat,
        heat_magnitude=lane_after.heat_magnitude,
        work=lane_after.work,
        work_magnitude=lane_after.work_magnitude,
    )
    return lane_after, due | trigger, out


@functools.cache
def program(structure):
    """`advance(lanes, due, layout, sizes)`: a chunk of events, as kernel.program's, carrying each
    lane's division flag beside it (sizes: each lane's declared size)."""

    def advance(lanes, due, layout, sizes):
        def body(carry, _):
            la, du = carry

            def one(a, d, lo, s):
                return event(a, d, lo, s, structure)

            la, du, out = jax.vmap(one)(la, du, layout, sizes)
            return (la, du), out

        (lanes, due), out = jax.lax.scan(body, (lanes, due), None, length=structure.chunk)
        return lanes, due, out

    return jax.jit(advance)


# ------------------------------------------------------------------ records (host)


def fission_arrays(divisions, places, size, with_uniforms):
    """The fission table: one row per division, in order (records.py declares the arrays)."""
    count = len(divisions)
    out = {
        "fission_time": np.asarray([d.time for d in divisions], dtype=np.float64),
        "fission_event": np.asarray([d.event for d in divisions], dtype=np.int64),
        "fission_parent": np.asarray([d.parent for d in divisions], dtype=np.int64),
        "fission_parent_generation": np.asarray([d.generation for d in divisions],
                                                dtype=np.int64),  # fmt: skip
        "fission_size": np.asarray([d.size for d in divisions], dtype=np.int64),
        "fission_parent_counts": np.asarray(
            [d.parent_counts[:places] for d in divisions], dtype=np.int64
        ).reshape(count, places),
        "fission_daughters": np.asarray([d.keys for d in divisions], dtype=np.int64).reshape(
            count, DAUGHTERS
        ),
        "fission_daughter_counts": np.asarray(
            [d.daughters[:, :places] for d in divisions], dtype=np.int64
        ).reshape(count, DAUGHTERS, places),
        "fission_followed": np.zeros(count, dtype=np.int64),
        "fission_work_kT": np.asarray([d.work for d in divisions], dtype=np.float64),
        "fission_discarded_kT": np.asarray([d.sink for d in divisions], dtype=np.float64),
    }
    if with_uniforms:
        out["partition_uniforms"] = np.asarray(
            [d.uniforms for d in divisions], dtype=np.float64
        ).reshape(count, size)
    return out


def lives(divisions, world, status, end_time):
    """The lives, as cells.relations@2's Life fields (one dict each, in birth order): the founder
    0:0, and at each division its parent's end (divided) and its two daughters (the first followed
    in the slot, the second not followed). The last occupant ends extinct, or censored at the run's
    end. share: a daughter's membrane molecules over its parent's."""
    from cells.models.assembly_lineages import keys

    membrane = membrane_places(world)
    founder = keys.carrier_id(0)
    current = {"id": founder, "key": 0, "lineage": 0, "birth_time": 0.0,
               "birth_kind": "founder", "generation": 0, "root": founder, "declared_by": MODEL_ID,
               "slot": "slot:0", "parent": "", "share": float("nan"), "donor": "",
               "predecessor": "", "birth_event": ""}  # fmt: skip
    out = []
    for r, d in enumerate(divisions):
        event = f"event:fission/{r}"
        out.append(current | {"end_time": d.time, "end_reason": "divided", "end_event": event})
        sizes = d.daughters[:, membrane].sum(axis=1)
        followed = None
        for j, key in enumerate(d.keys):
            life = {"id": keys.carrier_id(key), "key": int(key), "birth_time": d.time,
                    "birth_kind": "division", "generation": current["generation"] + 1,
                    "root": founder, "declared_by": SIZE_THRESHOLD_DIVISION,
                    "parent": current["id"], "share": float(sizes[j] / sizes.sum()), "donor": "",
                    "predecessor": "", "birth_event": event}  # fmt: skip
            if j == 0:
                followed = life | {"lineage": 0, "slot": "slot:0"}
            else:
                out.append(life | {"lineage": -1, "slot": "", "end_time": d.time,
                                   "end_reason": "not_followed", "end_event": event})  # fmt: skip
        current = followed
    reason = "extinct" if status == "extinct" else "censored"
    out.append(current | {"end_time": end_time, "end_reason": reason, "end_event": ""})
    return sorted(out, key=lambda life: (life["birth_time"], life["key"]))


# ------------------------------------------------------------------ both-daughters continuation


def population_event(lane, stopped, layout, size, structure, masks):
    """One world-level SSA event for continuation='both' on one shared finite pool.

    Passes through unchanged once `stopped` is raised; raises `stopped` on any committed in-slot
    event that brings a slot's membrane count to `size` (division) or to 0 under
    `last_molecule == "extinct"` (extinction) so the host executes the partition or extinction
    before the next draw, bit-for-bit invariant to `chunk_events`."""
    from cells.models.assembly_lineages_v2 import population

    after, out = population.event(lane, layout, structure, masks)
    in_slot = out.committed & (out.group > 0)
    code = out.channel
    step = jnp.clip(jnp.abs(code) - 1, 0, structure.steps - 1)
    moved = jnp.where(code > 0, layout.step_moves[step], -layout.step_moves[step])
    slot = jnp.maximum(out.group - 1, 0)
    membrane_after = jnp.sum(
        jnp.where(layout.place_phase == kernel.MEMBRANE, after.slots[slot], 0)
    )
    reached = in_slot & (moved > 0) & (membrane_after == size)
    extinct = (
        in_slot & (membrane_after == 0)
        if structure.last_molecule == "extinct"
        else jnp.asarray(False)
    )
    trigger = (reached | extinct) & ~stopped
    lane_after = _select(stopped, lane, after)
    committed = out.committed & ~stopped
    out = out._replace(
        committed=committed,
        group=jnp.where(committed, out.group, -1).astype(jnp.int32),
        channel=jnp.where(committed, out.channel, 0).astype(jnp.int32),
        time=lane_after.time,
        heat=lane_after.heat,
        heat_magnitude=lane_after.heat_magnitude,
        work=lane_after.work,
        work_magnitude=lane_after.work_magnitude,
        uniforms=jnp.where(stopped, jnp.nan, out.uniforms),
    )
    return lane_after, stopped | trigger, out


@functools.cache
def population_program(structure):
    """Compiled kernels for continuation='both': (advance_chunk, refresh_rates, extinction_heat)."""
    from cells.models.assembly_lineages_v2 import population

    def advance(lane, layout, size, masks):
        def body(carry, _):
            la, st = carry
            la, st, out = population_event(la, st, layout, size, structure, masks)
            return (la, st), out

        (lane, stopped), out = jax.lax.scan(
            body, (lane, jnp.asarray(False)), None, length=structure.chunk
        )
        return lane, stopped, out

    def refresh(lane, layout, masks):
        return population.all_rates(lane.pool, lane.slots, lane.alive, layout, structure, masks)

    def extinction_heat(counts, layout, step, direction, work):
        parent = kernel.initial(counts, layout, structure)
        delta = direction * (layout.entry_beta[step] - layout.entry_alpha[step])
        return kernel.boundary_heat(parent, layout, structure, step, delta, work)

    return jax.jit(advance), jax.jit(refresh), jax.jit(extinction_heat)


def run_both_daughters(spec):
    """Run a cells.model.assembly_lineages@2 size-division world with continuation='both' on one
    shared finite pool across `slots` membrane slots.

    Preserves exact material conservation, signed external split work, extinction heat under
    `last_molecule='extinct'`, and extinct descendants in the life table denominator. If all slots
    are occupied when a division triggers, halts cleanly and reports `status == 'incomplete'`."""
    from time import perf_counter

    from cells.models.assembly_lineages import keys as lineage_keys
    from cells.models.assembly_lineages_v2 import (
        balance,
        diagnostic,
        ledger,
        model,
        population,
        runner,
    )

    if not diagnostic.partitionable():
        raise ConfigError(
            "This family's block draws (a partition's uniforms, an event's two) give the same "
            "values at any block size only with JAX's partitionable threefry: "
            "jax_threefry_partitionable is off, so the run is refused (§0.2d item 9)"
        )
    if spec.execution.backend != "cpu":
        raise ConfigError(
            f"{SIZE_THRESHOLD_DIVISION}: continuation='both' is qualified on the cpu backend only"
        )
    if not jax.config.x64_enabled:
        raise ConfigError(f"{MODEL_ID} continuation='both' requires JAX float64")
    world = spec.model.world
    data = world.size_division
    if data is None or data.get("continuation") != "both":
        raise ConfigError(
            f"run_both_daughters requires {SIZE_THRESHOLD_DIVISION} continuation='both'"
        )
    slots = int(data["slots"])
    target_size = int(data["size"])

    structure, host = model.structure(spec), model.layout(spec)
    kernel.refuse_unknown(structure)
    verdict = balance.verdict()
    world_report = balance.world_report(spec)

    t0 = perf_counter()
    layout = jax.tree.map(jnp.asarray, host)
    masks = jax.tree.map(jnp.asarray, population.masks(world, structure.places, structure.steps))
    advance, refresh, extinction_heat = population_program(structure)
    delta, supply_delta = runner.changes(host, structure)
    world_energy = population._energy(spec, host)
    membrane_energy = runner._vesicle_energy(spec, host)
    membrane = membrane_places(world)
    places = len(world.places)
    R_declared = len(world.steps)
    declared_channels = np.r_[np.arange(R_declared), structure.steps + np.arange(R_declared)]

    founder = model.founder(spec)
    pool = founder.copy()
    pool[membrane] = 0
    residents = np.zeros((slots, structure.places), dtype=np.int64)
    residents[0] = founder - pool
    stream = streams.stream_key_data(host.base_key, streams.WORLD_CARRIER, "world")
    lane = population.Lane(
        pool=pool,
        slots=residents,
        alive=np.arange(slots) == 0,
        time=0.0,
        events=np.int64(0),
        counter=np.int64(0),
        supplied=np.zeros_like(pool),
        heat=0.0,
        heat_magnitude=0.0,
        work=0.0,
        work_magnitude=0.0,
        rates=np.zeros((slots + 1, 2 * structure.steps)),
        world_stream=stream,
        status=np.int32(kernel.RUNNING),
        lysed_slot=np.int32(-1),
    )
    lane = jax.tree.map(jnp.asarray, lane)
    lane = lane._replace(rates=refresh(lane, layout, masks))

    occupants = np.full(slots, -1, dtype=np.int64)
    slot_lineage = np.full(slots, -1, dtype=np.int64)
    occupants[0] = 0
    slot_lineage[0] = 0
    sub_count = {0: 0}
    next_sub = 1
    founder_id = lineage_keys.carrier_id(0)
    lives_out = []
    life_by_key = {}
    life_details = {}
    divisions = []
    fission_slots = []
    fission_daughter_slots = []
    splits = []
    trace_times = []
    trace_channels = []
    trace_groups = []
    trace_carriers = []
    uniform_draws = []

    def record_birth(
        key, lineage, parent_key, generation, at, counts, site, share, birth_kind, birth_event
    ):
        cid = lineage_keys.carrier_id(key)
        life_by_key[int(key)] = len(lives_out)
        lives_out.append(
            {
                "id": cid,
                "key": int(key),
                "lineage": int(lineage),
                "birth_time": float(at),
                "birth_kind": birth_kind,
                "generation": int(generation),
                "root": founder_id,
                "declared_by": MODEL_ID if parent_key is None else SIZE_THRESHOLD_DIVISION,
                "slot": f"slot:{site}",
                "parent": "" if parent_key is None else lineage_keys.carrier_id(parent_key),
                "share": float(share),
                "donor": "",
                "predecessor": "",
                "birth_event": birth_event,
            }
        )
        life_details[int(key)] = {
            "parent_key": None if parent_key is None else int(parent_key),
            "born_membrane": counts[membrane].tolist(),
            "end_membrane": None,
            "events": 0,
        }

    def record_end(key, at, reason, counts, end_event=""):
        lives_out[life_by_key[int(key)]].update(
            end_time=float(at),
            end_reason=reason,
            end_event=end_event,
        )
        life_details[int(key)]["end_membrane"] = counts[membrane].tolist()

    record_birth(0, 0, None, 0, 0.0, residents[0], 0, float("nan"), "founder", "")

    initial_f = float(world_energy(lane))
    expected = founder.copy()
    supplied_host = np.zeros_like(pool)
    fired = np.zeros(2 * structure.steps, dtype=np.int64)
    split_work = 0.0
    split_work_mag = 0.0
    max_residual = 0.0
    row_every = int(spec.experiment.row_every_events)
    obs_pending = list(spec.experiment.observation_times_s)

    row_records = []

    def snapshot_row(kind, n_ev, at, cur_pool, cur_slots, cur_alive, cur_sup, q, q_mag, w, w_mag,
                     sw, sw_mag, cur_f):
        row_records.append(
            (
                kind,
                int(n_ev),
                float(at),
                (cur_pool + cur_slots.sum(axis=0))[:places].copy(),
                cur_pool[:places].copy(),
                int(np.sum(cur_alive)),
                cur_sup[:places].copy(),
                fired[declared_channels].copy(),
                float(q),
                float(q_mag),
                float(w),
                float(w_mag),
                float(sw),
                float(sw_mag),
                float(cur_f),
            )
        )

    snapshot_row(
        runner.START, 0, 0.0, pool, residents, np.arange(slots) == 0, supplied_host,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, initial_f,
    )  # fmt: skip

    incomplete_reason = None
    status_override = None
    event_count = 0
    prev_pool = pool.copy()
    prev_slots = residents.copy()
    prev_alive = np.arange(slots) == 0
    prev_sup = supplied_host.copy()
    prev_heat = 0.0
    prev_heat_mag = 0.0
    prev_work = 0.0
    prev_work_mag = 0.0
    prev_f = initial_f

    while int(lane.status) == kernel.RUNNING:
        chunk_start_heat = float(lane.heat)
        chunk_start_heat_mag = float(lane.heat_magnitude)
        chunk_start_work = float(lane.work)
        lane, _, out = advance(lane, layout, np.int64(target_size), masks)
        committed_mask = np.asarray(out.committed, dtype=bool)
        if structure.uniforms and np.any(committed_mask):
            u_arr = np.asarray(out.uniforms, dtype=np.float64)
            uniform_draws.append(u_arr[committed_mask])
        committed_idx = np.flatnonzero(committed_mask)
        if not len(committed_idx):
            break

        groups = np.asarray(out.group, dtype=np.int64)
        codes = np.asarray(out.channel, dtype=np.int64)
        times = np.asarray(out.time, dtype=np.float64)
        heats = np.asarray(out.heat, dtype=np.float64)
        heat_mags = np.asarray(out.heat_magnitude, dtype=np.float64)
        works = np.asarray(out.work, dtype=np.float64)
        work_mags = np.asarray(out.work_magnitude, dtype=np.float64)

        cur_pool = prev_pool.copy()
        cur_slots = prev_slots.copy()
        cur_alive = prev_alive.copy()
        cur_sup = prev_sup.copy()
        last_idx = int(committed_idx[-1])

        for idx in committed_idx:
            at = float(times[idx])
            while obs_pending and obs_pending[0] < at:
                obs_t = obs_pending.pop(0)
                snapshot_row(
                    runner.OBSERVED, event_count, obs_t, cur_pool, cur_slots, cur_alive, cur_sup,
                    prev_heat, prev_heat_mag, prev_work, prev_work_mag, split_work, split_work_mag,
                    prev_f,
                )  # fmt: skip

            grp = int(groups[idx])
            code = int(codes[idx])
            ch = abs(code) - 1 + (structure.steps if code < 0 else 0)
            event_count += 1
            fired[ch] += 1
            d_vec = delta[ch]
            s_vec = supply_delta[ch]
            expected += d_vec
            supplied_host += s_vec
            cur_sup = cur_sup + s_vec
            pool_d = np.where(np.asarray(masks.place_vesicle), 0, d_vec)
            cur_pool = cur_pool + pool_d
            owner = int(occupants[grp - 1]) if grp > 0 else -1
            if grp > 0:
                slot = grp - 1
                cur_slots[slot] = cur_slots[slot] + (d_vec - pool_d)
                life_details[owner]["events"] += 1
            if spec.experiment.trace:
                trace_times.append(at)
                trace_channels.append(code)
                trace_groups.append(grp)
                trace_carriers.append(owner)

            before_h = chunk_start_heat if idx == 0 else float(heats[idx - 1])
            before_hm = chunk_start_heat_mag if idx == 0 else float(heat_mags[idx - 1])
            before_w = chunk_start_work if idx == 0 else float(works[idx - 1])
            cur_h = float(heats[idx])
            cur_hm = float(heat_mags[idx])
            cur_w = float(works[idx])
            cur_wm = float(work_mags[idx])

            did_divide = False
            if idx == last_idx and grp > 0:
                slot = grp - 1
                resident = np.asarray(lane.slots[slot], dtype=np.int64)
                size_now = int(resident[membrane].sum())
                if size_now == 0 and structure.last_molecule == "extinct":
                    before_vesicle = np.asarray(lane.pool, dtype=np.int64) + resident - d_vec
                    step_w = cur_w - before_w
                    ext_q = float(
                        extinction_heat(
                            jnp.asarray(before_vesicle),
                            layout,
                            abs(code) - 1,
                            1 if code > 0 else -1,
                            step_w,
                        )
                    )
                    cur_h = before_h + ext_q
                    cur_hm = before_hm + abs(ext_q)
                    lane = lane._replace(
                        alive=lane.alive.at[slot].set(False),
                        heat=jnp.asarray(cur_h),
                        heat_magnitude=jnp.asarray(cur_hm),
                    )
                    cur_alive[slot] = False
                    record_end(owner, at, "extinct", resident)
                    occupants[slot] = -1
                    slot_lineage[slot] = -1
                    lane = lane._replace(rates=refresh(lane, layout, masks))
                elif size_now == target_size:
                    free = np.flatnonzero(occupants < 0)
                    if not len(free):
                        incomplete_reason = "slots_exhausted"
                        status_override = "incomplete"
                    else:
                        other = int(free[0])
                        generation = lives_out[life_by_key[owner]]["generation"]
                        sub = int(slot_lineage[slot])
                        next_key = lineage_keys.key(sub, sub_count[sub] + 1)
                        pool_now = np.asarray(lane.pool, dtype=np.int64)
                        cut = divide(
                            world,
                            host.base_key,
                            pool_now + resident,
                            owner,
                            generation,
                            next_key,
                            at,
                            event_count,
                            membrane_energy,
                        )
                        sub_count[sub] += DAUGHTERS
                        daughters = cut.daughters - pool_now
                        if not np.array_equal(daughters.sum(axis=0), resident):
                            raise ArithmeticError("Partition changed the parent's inventory")
                        prev_world_f = float(world_energy(lane))
                        lane = lane._replace(
                            slots=lane.slots.at[slot]
                            .set(jnp.asarray(daughters[0]))
                            .at[other]
                            .set(jnp.asarray(daughters[1])),
                            alive=lane.alive.at[other].set(True),
                        )
                        lane = lane._replace(rates=refresh(lane, layout, masks))
                        cur_slots[slot] = daughters[0]
                        cur_slots[other] = daughters[1]
                        cur_alive[other] = True
                        ev_ref = f"event:fission/{len(divisions)}"
                        record_end(owner, at, "divided", resident, end_event=ev_ref)
                        parent_n = float(resident[membrane].sum())
                        daughter_lineages = (sub, next_sub)
                        sub_count[next_sub] = 0
                        next_sub += 1
                        for k_id, lin_id, site, counts_d in zip(
                            cut.keys, daughter_lineages, (slot, other), daughters, strict=True
                        ):
                            occupants[site] = k_id
                            slot_lineage[site] = lin_id
                            record_birth(
                                k_id,
                                lin_id,
                                owner,
                                generation + 1,
                                at,
                                counts_d,
                                site,
                                float(counts_d[membrane].sum()) / parent_n,
                                "division",
                                ev_ref,
                            )
                        after_world_f = float(world_energy(lane))
                        if not math.isclose(
                            after_world_f - prev_world_f, cut.work, abs_tol=1e-10, rel_tol=1e-10
                        ):
                            raise ArithmeticError(
                                "World free-energy jump disagrees with external split work"
                            )
                        split_work += cut.work
                        split_work_mag += abs(cut.work)
                        divisions.append(
                            Division(
                                time=cut.time,
                                event=cut.event,
                                parent=cut.parent,
                                generation=cut.generation,
                                size=cut.size,
                                parent_counts=cut.parent_counts,
                                daughters=cut.daughters,
                                keys=cut.keys,
                                work=cut.work,
                                sink=0.0,
                                uniforms=cut.uniforms,
                            )
                        )
                        fission_slots.append(slot)
                        fission_daughter_slots.append((slot, other))
                        splits.append(
                            {
                                "event": event_count,
                                "time_s": at,
                                "parent": owner,
                                "daughters": list(cut.keys),
                                "slots": [slot, other],
                                "work_kT": cut.work,
                                "pool": pool_now[:places].tolist(),
                            }
                        )
                        did_divide = True

            if idx == last_idx:
                lane_pool = np.asarray(lane.pool, dtype=np.int64)
                lane_slots = np.asarray(lane.slots, dtype=np.int64)
                lane_alive = np.asarray(lane.alive, dtype=bool)
                lane_sup = np.asarray(lane.supplied, dtype=np.int64)
                total_now = lane_pool + lane_slots.sum(axis=0)
                if not np.array_equal(expected, total_now) or not np.array_equal(
                    supplied_host, lane_sup
                ):
                    raise ArithmeticError("World and event material books disagree")
                cur_f = float(
                    world_energy(
                        SimpleNamespace(pool=lane_pool, slots=lane_slots, alive=lane_alive)
                    )
                )
            else:
                cur_f = float(
                    world_energy(SimpleNamespace(pool=cur_pool, slots=cur_slots, alive=cur_alive))
                )

            change_f = cur_f - initial_f
            res = abs(change_f + cur_h - cur_w - split_work)
            scale = max(
                1.0,
                abs(initial_f),
                abs(change_f),
                cur_hm,
                cur_wm,
                split_work_mag,
            )
            if not math.isfinite(res) or res > ledger.RTOL * scale:
                raise runner.LedgerRefused(
                    f"World free-energy residual {res:.3g} k_BT at event {event_count} "
                    f"exceeds tolerance {ledger.RTOL * scale:.3g}"
                )
            max_residual = max(max_residual, res)

            if did_divide:
                snapshot_row(
                    runner.DIVISION, event_count, at, cur_pool, cur_slots, cur_alive, cur_sup,
                    cur_h, cur_hm, cur_w, cur_wm, split_work, split_work_mag, cur_f,
                )  # fmt: skip
            elif row_every > 0 and event_count % row_every == 0:
                snapshot_row(
                    runner.PERIODIC, event_count, at, cur_pool, cur_slots, cur_alive, cur_sup,
                    cur_h, cur_hm, cur_w, cur_wm, split_work, split_work_mag, cur_f,
                )  # fmt: skip

            prev_heat, prev_heat_mag = cur_h, cur_hm
            prev_work, prev_work_mag = cur_w, cur_wm
            prev_f = cur_f

        prev_pool = np.asarray(lane.pool, dtype=np.int64)
        prev_slots = np.asarray(lane.slots, dtype=np.int64)
        prev_alive = np.asarray(lane.alive, dtype=bool)
        prev_sup = np.asarray(lane.supplied, dtype=np.int64)
        if status_override is not None:
            break

    status = status_override if status_override is not None else population.STATUS[int(lane.status)]
    end_time = (
        spec.experiment.time_horizon_s
        if status in runner.HELD_TO_HORIZON
        else float(lane.time)
    )
    if status in runner.HELD_TO_HORIZON:
        while obs_pending:
            obs_t = obs_pending.pop(0)
            snapshot_row(
                runner.OBSERVED, event_count, obs_t, prev_pool, prev_slots, prev_alive, prev_sup,
                prev_heat, prev_heat_mag, prev_work, prev_work_mag, split_work, split_work_mag,
                prev_f,
            )  # fmt: skip
    censored = len(obs_pending)
    snapshot_row(
        runner.END, event_count, end_time, prev_pool, prev_slots, prev_alive, prev_sup,
        prev_heat, prev_heat_mag, prev_work, prev_work_mag, split_work, split_work_mag, prev_f,
    )  # fmt: skip

    for site in np.flatnonzero(occupants >= 0):
        record_end(int(occupants[site]), end_time, "censored", prev_slots[site])

    f_arr = np.asarray([r[14] for r in row_records], dtype=np.float64)
    q_arr = np.asarray([r[8] for r in row_records], dtype=np.float64)
    qm_arr = np.asarray([r[9] for r in row_records], dtype=np.float64)
    w_arr = np.asarray([r[10] for r in row_records], dtype=np.float64)
    wm_arr = np.asarray([r[11] for r in row_records], dtype=np.float64)
    sw_arr = np.asarray([r[12] for r in row_records], dtype=np.float64)
    swm_arr = np.asarray([r[13] for r in row_records], dtype=np.float64)
    booked = w_arr + sw_arr
    booked_mag = wm_arr + swm_arr
    residual = ledger.residual(q_arr, booked, f_arr, f_arr[0])
    tolerance = ledger.closure_tolerance(qm_arr, booked_mag, f_arr, f_arr[0])
    closes = bool(np.all(np.abs(residual) <= tolerance))
    refused = None
    if not closes:
        worst = int(np.argmax(np.abs(residual) - tolerance))
        refused = (
            f"the ledger does not close: residual {residual[worst]:.3g} k_BT at row {worst} "
            f"exceeds its rounding bound {tolerance[worst]:.3g}"
        )
        status = "refused"
    max_residual = max(max_residual, float(np.max(np.abs(residual))))
    closure = {
        "checked": True,
        "holds": closes,
        "max_abs_residual_kT": max_residual,
        "tolerance_rtol": ledger.RTOL,
        "refused": refused,
        "reads": "every law of this family is passive: the residual is rounding, and a run whose "
        "books do not close is refused",
        "observations_censored": censored,
    }
    row_arrays = {
        "row_time": np.asarray([r[2] for r in row_records], dtype=np.float64),
        "row_event": np.asarray([r[1] for r in row_records], dtype=np.int64),
        "row_kind": np.asarray([r[0] for r in row_records], dtype=np.int8),
        "place_count": np.stack([r[3] for r in row_records]).astype(np.int64),
        "pool_count": np.stack([r[4] for r in row_records]).astype(np.int64),
        "living_slots": np.asarray([r[5] for r in row_records], dtype=np.int64),
        "reservoir_supplied": np.stack([r[6] for r in row_records]).astype(np.int64),
        "channel_fired": np.stack([r[7] for r in row_records]).astype(np.int64),
        "event_heat_kT": q_arr,
        "reservoir_work_kT": w_arr,
        "division_work_kT": sw_arr,
        "discarded_free_energy_kT": np.zeros(len(row_records), dtype=np.float64),
        "free_energy_kT": f_arr,
        "ledger_residual_kT": residual,
    }
    fissions = fission_arrays(divisions, places, target_size, spec.experiment.uniforms)
    fissions.pop("fission_followed", None)
    fissions["fission_slot"] = np.asarray(fission_slots, dtype=np.int64)
    fissions["fission_daughter_slots"] = np.asarray(
        fission_daughter_slots, dtype=np.int64
    ).reshape(len(divisions), DAUGHTERS)
    size_report = {
        "continuation": "both",
        "slots": slots,
        "incomplete_reason": incomplete_reason,
        "fissions": fissions,
        "lives": sorted(lives_out, key=lambda life: (life["birth_time"], life["key"])),
        "life_details": life_details,
        "splits": splits,
        "final_pool": prev_pool[:places].copy(),
        "final_slots": prev_slots[:, :places].copy(),
        "final_alive": prev_alive.copy(),
        "external_split_work_kT": float(split_work),
        "reservoir_work_kT": float(prev_work),
        "heat_kT": float(prev_heat),
        "max_energy_residual_kT": float(max_residual),
    }
    trace = {}
    if spec.experiment.trace:
        trace = {
            "event_time": np.asarray(trace_times, dtype=np.float64),
            "event_channel": np.asarray(trace_channels, dtype=np.int32),
            "event_group": np.asarray(trace_groups, dtype=np.int32),
            "event_carrier": np.asarray(trace_carriers, dtype=np.int64),
        }
    diagnostics = {}
    if structure.uniforms:
        diagnostics["event_uniforms"] = (
            np.concatenate(uniform_draws) if uniform_draws else np.zeros((0, 3))
        )
    final = {
        "pool": prev_pool.copy(),
        "slots": prev_slots.copy(),
        "alive": prev_alive.copy(),
        "counts": prev_pool + prev_slots.sum(axis=0),
        "supplied": prev_sup.copy(),
        "time": float(lane.time),
        "events": int(event_count),
        "heat": float(prev_heat),
        "heat_magnitude": float(prev_heat_mag),
        "work": float(prev_work),
        "work_magnitude": float(prev_work_mag),
        "external_split_work_kT": float(split_work),
        "status": status,
    }
    return runner.WorldRun(
        spec=spec,
        structure=structure,
        verdict=verdict,
        world_report=world_report,
        status=status,
        rows=row_arrays,
        trace=trace,
        diagnostics=diagnostics,
        closure=closure,
        qualifier=lineage_keys.qualifier(spec.fingerprint, "fresh", None),
        final=final,
        timings={"run_seconds": perf_counter() - t0},
        size_division=size_report,
    )
