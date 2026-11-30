"""FR-58's worlds: groups on the label owner (docs/EXCHANGEABLE_LABEL_DESIGN.md), for
tests/unit/test_exchangeable_labels.py and the D327 probe (validation/labels/d327_groups.py).

All values are synthetic, and each case is the note's (§10's N1 to N10, its frozen values from
/mnt/workspaces/Cells/fr58-design-20261125/probe/reference.py and reference_first_step.py). Every
world is secreted_species_fixtures' quiescent one: a 1 pL cell (cell_0), a 1 pL finite outside node
(ecs_0) and a held bath, with no face unless one is asked for (the D327 probe's carrier on a face),
so the reactions are the only movers of the groups' carriers.
With a standard concentration of 1 mM, an amount of n fmol is an activity of n, and a passive route
at k_f = 1 /s with equal potentials runs at the product of its sides' amounts each way.

host_run steps the reactions' half-step on the host (NumPy), with the owner's update after each one,
as the composite's split part does: with groups, the half-step's stages and the owner's K1. It reads
the engine's own operators and changes nothing.
"""

import copy

import numpy as np

from cells.registry.inventory_species import add_inventory_species
from validation.tissue import secreted_species_fixtures as fx
from validation.tissue import species_reactions_fixtures as rfx

LAW = "cells.operator.neutral_arrival_labels@1"
REACTIONS = "cells.operator.local_species_reactions@1"
LABELS = ["unlabelled", "tracer"]
H = 1 / 128  # The half-step of dt = 1/64 s.


def reactions_world(
    profile, moieties, reactions, *, mu=None, dt=1 / 64, end=1.0, controls=None, face=False
):
    """The quiescent world with the species of `profile` ({species: (cell mM, ecs_0 mM)}),
    `moieties` ({species: {moiety: count}}), standard potentials `mu` ({species: mu/RT}, 0
    otherwise) and `reactions` (rfx's dicts), each on from t = 0 unless `controls` gives them.
    face: the base fixture's own face (face_0, ecs_0 to the held bath, which every neutral
    species crosses) in place of none."""
    faces = {} if face else {"faces": ()}
    raw = fx.world(concentrations_mM={"cell_0": 1.0}, end=end, dt=dt, **faces)
    for name, (cell, node) in profile.items():
        raw = add_inventory_species(
            raw,
            name,
            trace_mM=fx.TRACE_mM,
            diffusivity_m2_per_s=fx.D_S,
            floor_fmol=fx.FLOOR_FMOL,
            concentrations_mM={"cell_0": float(cell), "ecs_0": float(node)},
        )
    species = [
        rfx.species(name, moieties=moieties.get(name), mu=(mu or {}).get(name, 0.0))
        for name in profile
    ]
    schedule = controls if controls is not None else rfx.always([r["id"] for r in reactions])
    return rfx.with_reactions(raw, species, reactions, schedule)


def carrier(species, copies=1, start=None, cid=None):
    """A carrier: its species, copies and starting shares ({node: {label: share}})."""
    out = dict(
        species=species,
        copies=copies,
        initial=[dict(node=node, shares=dict(shares)) for node, shares in (start or {}).items()],
    )
    if cid is not None:
        out["id"] = cid
    return out


def group(gid, moiety, carriers, *, labels=None, conversions=None):
    out = dict(id=gid, moiety=moiety, labels=list(labels or LABELS), carriers=list(carriers))
    if conversions:
        out["conversions"] = [
            dict(reaction=reaction, pairs=[list(pair) for pair in pairs])
            for reaction, pairs in conversions
        ]
    return out


def with_groups(raw, groups, *, species=(), arrivals=()):
    """The label owner with `groups`, and with labelled species rows `species` ((id, labels,
    {node: {label: share}}), ...) where given; arrivals are label_arrivals' entries as declared."""
    out = copy.deepcopy(raw)
    owner = dict(law=LAW, groups=copy.deepcopy(list(groups)))
    if species:
        owner["species"] = [
            dict(id=name, labels=list(labels),
                 initial=[dict(node=n, shares=dict(s)) for n, s in initial.items()])
            for name, labels, initial in species
        ]  # fmt: skip
    out["model"]["operators"].append(owner)
    out["experiment"]["label_arrivals"] = copy.deepcopy(list(arrivals))
    return out


TRACED = {"cell_0": {"tracer": 1.0}}
BOTH = {"cell_0": {"tracer": 1.0}, "ecs_0": {"tracer": 1.0}}


def example(*, nodes=TRACED, end=1.0, dt=1 / 64, face=False):
    """FR-58's example: G-X + H <-> G + H-X, 1 fmol of each in the cell, k_f = 1 /s; X on G-X and
    H-X, all labelled on G-X at t = 0. At ecs_0 (with nodes=BOTH): G-X and G 1 fmol, H and H-X 3.
    face: with the base fixture's face (reactions_world), so the carriers also cross it."""
    raw = reactions_world(
        {"GX": (1.0, 1.0), "H": (1.0, 3.0), "G": (1.0, 1.0), "HX": (1.0, 3.0)},
        {"GX": {"Gb": 1, "Xg": 1}, "H": {"Hb": 1}, "G": {"Gb": 1}, "HX": {"Hb": 1, "Xg": 1}},
        [rfx.passive("swap", {"cells": ["cell_0"], "outside": ["ecs_0"]}, {"GX": 1, "H": 1},
                     {"G": 1, "HX": 1}, 1.0)],
        end=end,
        dt=dt,
        face=face,
    )  # fmt: skip
    return raw, [
        group("X", "Xg", [carrier("GX", 1, nodes), carrier("HX", 1)]),
        group("Y", "Gb", [carrier("GX", 1, nodes), carrier("G", 1)]),
    ]


def n1():
    """N1, a net conversion: A-X 2, B 1, A 0.5, B-X 0.5 fmol, k_f = 1 /s, all of A-X's X labelled.
    The net rate is 1.75 - 4 xi, so the amounts relax at 4 /s."""
    raw = reactions_world(
        {"AX": (2.0, 1.0), "B": (1.0, 1.0), "A": (0.5, 1.0), "BX": (0.5, 1.0)},
        {"AX": {"Ab": 1, "Xg": 1}, "B": {"Bb": 1}, "A": {"Ab": 1}, "BX": {"Bb": 1, "Xg": 1}},
        [rfx.passive("swap", {"cells": ["cell_0"]}, {"AX": 1, "B": 1}, {"A": 1, "BX": 1}, 1.0)],
    )
    return raw, [group("X", "Xg", [carrier("AX", 1, TRACED), carrier("BX", 1)])]


def n2():
    """N2, a driven cycle A -> B -> C -> A, pools 1, 2 and 4 fmol, 1 fmol/s round (first-order mass
    action at 1, 1/2 and 1/4 /s), all of A labelled."""
    cell = {"cells": ["cell_0"]}
    raw = reactions_world(
        {"A": (1.0, 1.0), "B": (2.0, 1.0), "C": (4.0, 1.0)},
        {"A": {"Xg": 1}, "B": {"Xg": 1}, "C": {"Xg": 1}},
        [
            rfx.mass_action("ab", cell, {"A": 1}, {"B": 1}, 1.0),
            rfx.mass_action("bc", cell, {"B": 1}, {"C": 1}, 0.5),
            rfx.mass_action("ca", cell, {"C": 1}, {"A": 1}, 0.25),
        ],
    )
    return raw, [group("X", "Xg", [carrier("A", 1, TRACED), carrier("B", 1), carrier("C", 1)])]


def n3():
    """N3: FR-58's example pools (A-X, B, A and B-X 1 fmol, 1 fmol/s each way), with B-X made
    unlabelled by a source and lost by a sink, each at 0.6 fmol/s, so every amount stays."""
    cell = {"cells": ["cell_0"]}
    raw = reactions_world(
        {"AX": (1.0, 1.0), "B": (1.0, 1.0), "A": (1.0, 1.0), "BX": (1.0, 1.0)},
        {"AX": {"Ab": 1, "Xg": 1}, "B": {"Bb": 1}, "A": {"Ab": 1}, "BX": {"Bb": 1, "Xg": 1}},
        [
            rfx.passive("swap", cell, {"AX": 1, "B": 1}, {"A": 1, "BX": 1}, 1.0),
            rfx.mass_action("make", cell, {}, {"BX": 1}, 0.6),
            rfx.mass_action("lose", cell, {"BX": 1}, {}, 0.6),
        ],
    )
    return raw, [group("X", "Xg", [carrier("AX", 1, TRACED), carrier("BX", 1)])]


def n4(copies=2):
    """N4, copies: PP <-> 2 P, PP and P 1 fmol, 1 fmol/s of PP each way; the group sits twice on PP
    and once on P, and all of PP's copies are labelled."""
    raw = reactions_world(
        {"PP": (1.0, 1.0), "P": (1.0, 1.0)},
        {"PP": {"Pg": 2}, "P": {"Pg": 1}},
        [rfx.passive("split", {"cells": ["cell_0"]}, {"PP": 1}, {"P": 2}, 1.0)],
    )
    moiety = "Pg" if copies == 2 else None
    return raw, [group("Q", moiety, [carrier("PP", copies, TRACED), carrier("P", 1)])]


def n5():
    """N5, one way and back: A-X + B -> A + B-X driven for half a second, then its reverse, both
    mass action at 1 /(mM s), the label shared 0.7 : 0.3 on A-X and 0.2 : 0.8 on B-X at t = 0."""
    cell = {"cells": ["cell_0"]}
    raw = reactions_world(
        {"AX": (1.0, 1.0), "B": (1.0, 1.0), "A": (1.0, 1.0), "BX": (1.0, 1.0)},
        {"AX": {"Ab": 1, "Xg": 1}, "B": {"Bb": 1}, "A": {"Ab": 1}, "BX": {"Bb": 1, "Xg": 1}},
        [
            rfx.mass_action("there", cell, {"AX": 1, "B": 1}, {"A": 1, "BX": 1}, 1.0),
            rfx.mass_action("back", cell, {"A": 1, "BX": 1}, {"AX": 1, "B": 1}, 1.0),
        ],
        controls=[
            ("there", None, [(0.0, 1.0), (0.5, 0.0)]),
            ("back", None, [(0.0, 0.0), (0.5, 1.0)]),
        ],
    )
    start = {"cell_0": {"unlabelled": 0.3, "tracer": 0.7}}
    other = {"cell_0": {"unlabelled": 0.8, "tracer": 0.2}}
    return raw, [group("X", "Xg", [carrier("AX", 1, start), carrier("BX", 1, other)])]


def n6():
    """N6: the example's exchange, labelled two ways from shares 0.7 on G-X and 0.2 on H-X. As a
    group (the first world) and as explicit label rows (the second): each labelled form its own
    species, GXt and GXu, HXt and HXu, with the exchange written once for each."""
    profile = {"GX": (1.0, 1.0), "H": (1.0, 1.0), "G": (1.0, 1.0), "HX": (1.0, 1.0)}
    moieties = {"GX": {"Gb": 1, "Xg": 1}, "H": {"Hb": 1}, "G": {"Gb": 1}, "HX": {"Hb": 1, "Xg": 1}}
    cell = {"cells": ["cell_0"]}
    grouped = reactions_world(
        profile, moieties,
        [rfx.passive("swap", cell, {"GX": 1, "H": 1}, {"G": 1, "HX": 1}, 1.0)],
    )  # fmt: skip
    groups = [
        group("X", "Xg", [
            carrier("GX", 1, {"cell_0": {"unlabelled": 0.3, "tracer": 0.7}}),
            carrier("HX", 1, {"cell_0": {"unlabelled": 0.8, "tracer": 0.2}}),
        ])
    ]  # fmt: skip
    explicit = reactions_world(
        {"GXt": (0.7, 1.0), "GXu": (0.3, 1.0), "H": (1.0, 1.0), "G": (1.0, 1.0),
         "HXt": (0.2, 1.0), "HXu": (0.8, 1.0)},
        {"GXt": {"Gb": 1, "Xt": 1}, "GXu": {"Gb": 1, "Xu": 1}, "H": {"Hb": 1}, "G": {"Gb": 1},
         "HXt": {"Hb": 1, "Xt": 1}, "HXu": {"Hb": 1, "Xu": 1}},
        [rfx.passive("swap_t", cell, {"GXt": 1, "H": 1}, {"G": 1, "HXt": 1}, 1.0),
         rfx.passive("swap_u", cell, {"GXu": 1, "H": 1}, {"G": 1, "HXu": 1}, 1.0)],
    )  # fmt: skip
    return (grouped, groups), explicit


def n9(table):
    """N9: P + Q <-> R + U, every amount 1 fmol, 1 fmol/s each way, the group once on each, all of
    P's labelled; two legal tables, P to R and Q to U ("PR") or P to U and Q to R ("PU"),
    declared. (The fixture world declares S already.)"""
    raw = reactions_world(
        {"P": (1.0, 1.0), "Q": (1.0, 1.0), "R": (1.0, 1.0), "U": (1.0, 1.0)},
        {"P": {"Pa": 1, "Zg": 1}, "Q": {"Qb": 1, "Zg": 1}, "R": {"Pa": 1, "Zg": 1},
         "U": {"Qb": 1, "Zg": 1}},
        [rfx.passive("pair", {"cells": ["cell_0"]}, {"P": 1, "Q": 1}, {"R": 1, "U": 1}, 1.0)],
    )  # fmt: skip
    pairs = (("P", "R", 1), ("Q", "U", 1)) if table == "PR" else (("P", "U", 1), ("Q", "R", 1))
    carriers = [carrier("P", 1, TRACED), carrier("Q", 1), carrier("R", 1), carrier("U", 1)]
    return raw, [group("Z", "Zg", carriers, conversions=[("pair", pairs)])]


def host_run(
    raw,
    half_steps,
    h=H,
    *,
    groups=True,
    on_stages=None,
    on_layout=None,
    owner_advance=None,
    start=None,
    first=0,
):
    """(spec, model, p, state) after `half_steps` half-steps of the reactions at h on the host, each
    followed by the owner's update (with groups, from the half-step's stages: K1). on_stages(stages)
    may replace the stages, on_layout(p) the layout, and owner_advance(owner, start, new, moves, p,
    stages) the owner's update: the plants' seams. The controls are the definition's at each
    half-step's time (two half-steps a step). start: (state, layout) to continue from, a resume,
    its first half-step `first`."""
    from cells.definitions import pump_composite_spec as cs
    from cells.definitions.specs import parse_spec
    from cells.registry.models import get_model

    spec = parse_spec(copy.deepcopy(raw))
    model = get_model(spec.model)
    state, p = model.initial_values(spec) if start is None else start
    if on_layout is not None:
        p = on_layout(p)
    (op,) = [o for o in model.operators if o.LAW_ID == REACTIONS]
    owner = model.label_owner
    dt = spec.execution.dt
    for k in range(first, first + half_steps):
        values = cs.control_values(spec, [(k // 2) * dt])
        control = model.CONTROL_TYPE(*(np.asarray(v)[0] for v in values))
        labels = owner.labels(control, p)
        if groups and owner.has_groups(p):
            new, ok, moves, stages = op.half_step(
                state, h, control, p, xp=np, labels=labels, stages=True
            )
            if on_stages is not None:
                stages = on_stages(stages)
            report = (stages, labels[1])
        else:
            new, ok, moves = op.half_step(state, h, control, p, xp=np, labels=labels)
            report = None
        if not bool(ok):
            raise ValueError(f"half-step {k} refused its validity")
        if owner_advance is not None:
            state = owner_advance(owner, state, new, moves, p, report)
        else:
            state = owner.advance(state, new, moves, p, xp=np, stages=report)
    return spec, model, p, state


def copies_of(spec, p, state, row, node, label=1):
    """A labelled row's copies with a label at a node: copies x amount x share (cells, then
    outside nodes, as the owner's axis)."""
    from cells.operators import species_labels

    (owner,) = [d for o, d, _ in _entries(spec) if o.LABEL_OWNER]
    rows = species_labels.labelled_rows(owner)
    j = [r.id for r in rows].index(row)
    s = list(spec.model.species_ids).index(rows[j].species)
    cells = [c.id for c in spec.model.cells]
    if node in cells:
        k = cells.index(node)
        n = p.amount_reference[s, k] + state.amount_increment[s, k]
        share = np.asarray(state.label_share)[j, label, k]
    else:
        k = [o.id for o in spec.model.extracellular].index(node)
        n = p.extracellular_amount_reference[s, k] + state.extracellular_amount_increment[s, k]
        share = np.asarray(state.label_outside_share)[j, label, k]
    return float(rows[j].copies * n * share)


def _entries(spec):
    from cells.definitions import pump_composite_spec as cs

    return cs.entries(spec)


def scheme_pair(rate, a, b, h, steps):
    """The scheme's closed form for two carriers of a and b copies exchanging `rate` each way, all
    labelled on the first at t = 0: the second's labelled copies after `steps` half-steps of h,
    (1 - R(z)^S) b / (a + b), R(z) = 1 - z + z^2/2 - z^3/6, z = h rate (1/a + 1/b) (§6.3)."""
    z = h * rate * (1 / a + 1 / b)
    r = 1 - z + z * z / 2 - z**3 / 6
    return (1 - r**steps) * b / (a + b) * a


# ------------------------------------------------------------------ the partners (D327, D437)

TURNOVER = "cells.operator.scheduled_species_turnover@1"
EXCHANGE = "cells.operator.scheduled_species_exchange@1"


def _identity(name):
    return dict(id=name, catalogue=None, evidence=None)


def example_at(sites, *, nodes=BOTH, end=4 / 64):
    """The example with its exchange at `sites` (the reactions' sites) alone, so a partner may write
    a carrier at a node the reactions leave to it (one local-kinetics writer per row, D152 §1.1)."""
    raw, groups = example(nodes=nodes, end=end)
    (block,) = [o for o in raw["model"]["operators"] if o["law"] == REACTIONS]
    block["reactions"][0]["sites"] = copy.deepcopy(sites)
    return raw, groups


def partner_world(partner):
    """FR-58's example with groups beside one admitted partner (D327, D437), over four steps of
    1/64 s; each world as the partner's own fixtures declare it."""
    from validation.tissue import compartment_fixtures as cfx
    from validation.tissue import shared_inventory_fixtures as sfx

    if partner == "reactions":
        raw, groups = example(nodes=BOTH, end=4 / 64)
        return with_groups(raw, groups)
    if partner == "turnover":  # H-X made in the cell, a row the reactions (at ecs_0) leave to it.
        raw, groups = example_at({"outside": ["ecs_0"]})
        groups[0]["carriers"][1]["initial"] = [dict(node="cell_0", shares={"tracer": 0.5,
                                                                           "unlabelled": 0.5})]
        raw["model"]["operators"].append(
            dict(law=TURNOVER, species=[_identity("HX")], templates=[],
                 routes=[dict(id="make_hx", species="HX", node="cell_0", kind="production")])
        )  # fmt: skip
        raw["experiment"]["turnover_controls"] = [
            dict(route_id="make_hx", carrier_id="cell_0", schedule=[dict(time=0.0, rate=0.1)])
        ]
        return with_groups(raw, groups)
    if partner == "exchange":  # G-X exported from the cell into ecs_0 (the reactions at ecs_0).
        raw, groups = example_at({"outside": ["ecs_0"]})
        raw["model"]["operators"].append(
            dict(law=EXCHANGE, species=[_identity("GX")], templates=[],
                 routes=[dict(id="out_gx", species="GX", patch="contact_0", direction="export",
                              law="first_order")])
        )  # fmt: skip
        raw["experiment"]["exchange_controls"] = [
            dict(route_id="out_gx", carrier_id="cell_0", schedule=[dict(time=0.0, rate=0.5)])
        ]
        return with_groups(raw, groups)
    if partner == "replacement":  # The cell replaced at 2/64 s (the reactions at ecs_0 alone).
        raw, groups = example_at({"outside": ["ecs_0"]})
        template = fx.template(raw, "cell_0", "fresh")
        raw = fx.with_replacement(raw, [template], [(2 / 64, "cell_0", "fresh", "carrier_1")])
        return with_groups(raw, groups)
    if partner == "compartments":  # ecs_0 the cell's compartment, through its contact patch.
        raw, groups = example(nodes=BOTH, end=4 / 64)
        return with_groups(cfx.with_compartments(raw, [cfx.compartment()]), groups)
    if partner == "water":  # Water first, in a swelling cell: the stages at the view's volumes.
        raw, groups = example_at({"cells": ["cell_0"]})
        return sfx.with_water_first(with_groups(raw, groups))
    if partner in ("availability1", "availability2"):  # FR-65's door: water, turnover, the
        # coupling (version 1 on a channel; version 2 also on the binding reaction's multiplier).
        raw = sfx.water_door(version=1 if partner == "availability1" else 2, dt=1 / 64, end=4 / 64)
        groups = [group("A", "a", [carrier("A", 1, TRACED), carrier("C", 1)])]
        return with_groups(raw, groups)
    if partner == "router":  # A wash-form exchange of a quarter of ecs_0 at 2/64 s.
        from validation.liquid_routing import takeover
        from validation.tissue import wash_schedule_fixtures as wfx

        raw, groups = example(nodes=BOTH, end=4 / 64)
        return takeover.router_side(
            wfx.with_wash(with_groups(raw, groups), ["ecs_0"],
                          [(2 / 64, "ecs_0", 0.25, node_buffer(raw, "ecs_0"))])
        )  # fmt: skip
    raise ValueError(f"no partner world {partner!r}")


def node_buffer(raw, node):
    """{species: mM}: every neutral species at a node's own declared composition (a wash-form
    exchange's buffer that keeps every amount, as the router asks of an inlet)."""
    (entry,) = [n for n in raw["model"]["extracellular"] if n["id"] == node]
    neutral = [s["id"] for s in raw["model"]["species"] if s.get("valence", 0) == 0]
    return {s: entry["initial_amount_fmol"][s] / entry["volume_pL"] for s in neutral}


PARTNERS = ("reactions", "turnover", "exchange", "replacement", "compartments", "water",
            "availability1", "availability2", "router")  # fmt: skip
