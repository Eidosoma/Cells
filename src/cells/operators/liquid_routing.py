"""cells.operator.liquid_routing@1: well-mixed liquid routed between holders, by portion events and
by prescribed flows (FR-54, FR-57; docs/LIQUID_ROUTING_DESIGN.md, the note of record at 968bd182).

**The holders.** Finite outside nodes of @3 (``nodes``, well mixed, at their declared volumes), and
three kinds of its own: ``inlets``, declared liquids of every neutral species, unlimited, each
species' concentration piecewise constant on the step grid; ``sinks``, records of unpooled portions
(the wash's samples), reached by portion events only; and ``collectors``, one pooled liquid each, a
record that starts at zero volume and grows by what it receives. **Links** are directed: inlet to
node, node to node, node to sink, node to collector, and inlet to collector. Records only receive
and inlets only supply.

Declaration: {law, nodes, inlets, sinks, collectors, links: [{from, to}], ions}, ions
"same_as_compartment" (version 1). Experiment keys:
- ``liquid_routing_inlets``: [{inlet, species, schedule: [{time, concentration_mM}]}], every
  (inlet, neutral species) pair once, each starting at 0.0, values above 0;
- ``liquid_routing_flows``: [{from, to, schedule: [{time, rate_pL_per_s}]}], at most one per link,
  each starting at 0.0, rates at least 0; a link with no entry carries no flow;
- ``liquid_routing_events``: [{time, portions: [{from, to, fraction or volume_pL}]}], one event per
  instant, each portion on a declared link, used once in its event. A fraction is of the source
  node's volume, or for an inlet's portion of the receiving node's.
Every change and event time lies on the clock's grid (D283), events inside (0, end), and at every
node inflow equals outflow, per event and per flow segment, exactly in rational arithmetic of the
declared doubles (the volume rule).

**A portion event** acts at the start of the step that leaves its time (a saved row at that time is
the state before it). Every portion is drawn from the state just before the event and delivered at
once. A node whose only portions are one to a sink and one from an inlet at the same declared
fraction is a **wash-form exchange**: it is computed by wash_terms, the kernel of the retired
cells.operator.scheduled_compartment_wash@1 (D437), in that operator's order, so a wash re-declared
as portions books the wash's bits (the note's §3.1; arm 7 and the retirement's takeover harness,
validation/liquid_routing/retirement.py, checked it). Every other portion goes through the general
kernel (route), with each node's kept volume the exact remainder of its declared portions.

**A flow** runs by its network's exact step (numerics/liquid_propagator.py): each half-step applies
P(h/2) of the segment in force, P computed once per segment on the host at binding and held in the
layout, each step's control naming its segment. The step's moved amounts are each one expression
used at both of its ends (D266), the source's kept part is the remainder, and P's own diagonal is
never applied. A segment with every rate 0 returns its start state bit for bit.

**The books.** Ions are never moved (same_as_compartment): a wash-form exchange records an ion's
removed and supplied as one value, behind a barrier so that it is computed once (D266); nothing
else records ion rows. @3's
outside and total ledgers gain each node's removed + carried out - supplied - carried in (D150's
sign). @3's energy ledger gains, over the nodes, H - (F_supplied - F_removed), the wash's form, and
over the collectors H_c + F_c - F_delivered, with F_c the stored F(n, V) of the collector's liquid:
zero in real arithmetic, so the ledger checks every mixing heat, and with no heat booked its
residual is the whole router's missing heat. Mixing heats are computed in phi form (portion_heat),
never as a remainder (D246 ruling 3), and are records outside the IMEX flow bound, as the wash's.
Its own ledgers: routing_material (its booked node terms, records and inlets), routing_volume (its
records against its inlets) and routing_ions (each ion's removed against its supplied: zero).

**Refusals**, each by name (REFUSALS, DOMAIN_REFUSALS; messages hold
"cells.operator.liquid_routing@1: <name>: "): at parse, a throughput above 1 (Q11), an unbalanced
node, and the declaration's and schedules' forms; at the definition, a flow at a faced node, a face
at an exchanged node outside the lift's form, the default heat's exchange with kh above KH_MAX, a
path across a routed node's surface (surface_crossings, with the retired wash's classification,
SHOWN_LOCAL and REFUSED), unequal ions or a charged mover across a node-to-node link, a writer
beside a flow, a compartment's node among the routed nodes (FR-49's narrowing, taken over), an
operator on neither PARTNERS (the label owner, private site populations and the reactions) nor
EVENT_PARTNERS (the laws the wash composed with, beside events only), one of those, site sets or
the label owner beside a writer admitted by species beside a flow (EVENTS_ONLY), and options not
admitted (an inlet below a site ligand's trace is the site operator's refusal, its §4.3 rule
reading the inlets); at binding, X2, the projective mode and fine windows; before the run, a clock
step other than dt. At run time a step is refused (fails closed) and refusal_condition names why: an
exchange at a faced node under the default heat whose state after the event has chi above CHI_MAX
(Q7), an amount out of its domain, a heat below its floor, a stale event count, ions differing
across a node-to-node link, or a step other than the bound one.

**The lift (FR-54, item 3; the note's §4.3).** An event at a node that one face touches is admitted
where that face carries exactly one neutral species and no other row and no other path crosses the
node's surface: under cells.heat.exact_free_energy_heat@1 any event; under the default face heat
only where kh <= KH_MAX (checked at the definition) and the state just after the event has chi <=
CHI_MAX across the face (checked at run time), chi the lower well's relative change over a step,
and the face's far node touched by no other face (the study measured isolated pairs). A flow at a
faced node is admitted for the same form under the exact heat only (the lift of a flow at a faced
node, FR-57's arm 6): the flow runs as P(h/2), @3's step, P(h/2), second order in the step. Beside
the label owner it is refused by name (D327: no world qualifies the pair, and no registered world
declares labels and a face together).

**Site internalisation at an event-replaced node (FR-91).** Beside events-only instantaneous
equal-volume inlet-to-node / node-to-sink replacement (no flows, no touching faces, no collectors
or node-to-node links on the node, and no neutral arrival labels), a private outward-facing patch
population under cells.operator.site_occupancy@1 may internalise a neutral ligand into its patch's
cell (cells.site_internalisation.site_conserving_internalisation@1): each replacement event replaces
only free extracellular solute in the finite node while preserving bound sites and previously
internalised material bit for bit. Every other combination (flows, labels, faces, collectors,
node-to-node links, charged ligands, compartment nodes, and other surface crossings) stays refused.

P8's seams: event_heat and flow_heat, called by module attribute at trace time, return the booked
heat; a host patch replacing one with zeros removes that booking and nothing else.

**Labels** (FR-57; the note's §3.5): beside cells.operator.neutral_arrival_labels@1 its event and
its half-step take labels= and report what they move, a LiquidExchange of the kind "exchanged"
(removed into sinks, supplied from inlets, carried node to node and collected into collectors;
event_report, half_step_report), recomputed from barriered copies of the step's inputs, so the
state and validity are the unlabelled call's bit for bit; at a wash-form exchange the report is
the wash's own. The owner's exact map follows the liquid, and records what reached each collector
by label (label_collectors names them).
"""

import math
from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions.spec_values import identifier
from cells.definitions.specs import ConfigError, _fields
from cells.laws.electrochemistry import R
from cells.models import surface_pump as first
from cells.numerics import ideal_mixing
from cells.numerics import liquid_propagator as propagators
from cells.numerics.clock_instants import ON_THE_GRID, on_grid
from cells.numerics.compensated_sum import OUTSIDE_PAIR_KEY, add_outside_term, add_total_term
from cells.numerics.species_sums import entity_sum, species_sum
from cells.operators.contract import EXCHANGED, LiquidExchange, Operator, Read
from cells.operators.species_turnover import scatter_add

LAW_ID = "cells.operator.liquid_routing@1"
LABELS_LAW = "cells.operator.neutral_arrival_labels@1"
# The operators version 1 admits beside the router (D327, the lead's ruling of 28 November 2026;
# FR-44's partner rule in D424 is the precedent): what the registered comparison and the wash's
# takeover run, each with its check. The label owner (the label path, FR-57: the router reports
# what it moves, and the exact map follows it), private site populations (sites at a node no link
# touches beside a flow; binding at an event's node, its bound arrays untouched; site sets are the
# site operator's own refusal), and the reactions beside events (FR-44's twins make a species at a
# washed node; at a flow's nodes the rows are the router's alone). The laws the wash composed with
# are admitted beside events only (EVENT_PARTNERS), and every other law is refused by name.
PARTNERS = (
    "cells.operator.neutral_arrival_labels@1",
    "cells.operator.site_occupancy@1",
    "cells.operator.local_species_reactions@1",
)
# The wash's retirement (D437, the lead's ruling 1; D327): the laws the wash composed with, which
# the takeover map carries, admitted beside the router's events only and refused by name beside a
# flow (EVENTS_ONLY). Each is enabled by its takeover pair, wash against router at one revision, bit
# for bit (validation/liquid_routing/retirement.py). The same rule holds the router's events-only
# admissions elsewhere: beside site sets (site_occupancy.SET_PARTNERS), and beside the label owner
# with a writer admitted by species (species_labels.BY_SPECIES).
EVENT_PARTNERS = (
    "cells.operator.cell_owned_compartments@1",
    "cells.operator.templated_polymerisation@1",
    "cells.operator.scheduled_species_turnover@1",
    "cells.operator.scheduled_species_exchange@1",
    "cells.operator.scheduled_cell_replacement@1",
    "cells.operator.scheduled_bath_composition@1",
)
# A routed node's surface (D263 finding 2), the retired wash's classification taken over with
# its kernel (D437; surface_crossings).
EXCHANGE, SITES = "cells.operator.scheduled_species_exchange@1", "cells.operator.site_occupancy@1"
POLYMERISATION = "cells.operator.templated_polymerisation@1"
# The operator laws whose routes surface_crossings reads, route by route, rather than classing
# the law whole (SHOWN_LOCAL, REFUSED).
READ = (EXCHANGE, SITES, POLYMERISATION)
# The inner movers on a membrane patch, by the core's join (species_registry.NODE_KINDS): their
# entities are patch IDs. Faces' are face IDs and junctions' junction IDs (between cells); a
# kind's movers name the nodes they move between.
PATCH_MOVERS = ("membrane", "channel", "pump")
# Operator laws shown to move no species across a node's surface (D263 finding 2), each with why;
# READ's routes are read (surface_crossings), and every other law is refused.
SHOWN_LOCAL = {
    "cells.operator.scheduled_species_turnover@1": (
        "makes and clears species at its own cells and nodes"
    ),
    "cells.operator.local_species_reactions@1": "converts species at its own sites",
    "cells.operator.scheduled_bath_composition@1": "sets held baths' compositions",
    "cells.operator.membrane_entity_state@1": (
        "provides channel abundances, membrane areas and capacitances"
    ),
    "cells.operator.species_regulated_availability@1": (
        "scales other laws' availabilities; its state is its own"
    ),
    "cells.operator.species_regulated_availability@2": (
        "scales other laws' availabilities and rates"
    ),
    "cells.operator.cell_owned_compartments@1": "declares which cell owns each compartment",
    "cells.operator.scheduled_cell_replacement@1": "swaps a replaced cell's own pools",
    "cells.operator.scheduled_cell_replacement@2": "swaps a replaced cell's own pools",
    "cells.operator.site_occupant_replacement@1": "resets site pools at replacement events",
    "cells.operator.electrode_current_injection@1": (
        "moves charged carriers between an electrode and a cell"
    ),
    "cells.operator.isopotential_partition@1": (
        "splits a dividing cell's contents between its daughters"
    ),
    "cells.operator.cytoplasmic_bridge_closure@1": (
        "sets a bridge junction's availability, between two cells"
    ),
    "cells.operator.population_unit_turnover@1": "consumes precursors into units in cells",
    "cells.operator.ideal_osmosis_linear_compliance_water@1": "changes volumes, never amounts",
    "cells.operator.k_anion_symport_mass_action@1": (
        "moves its charged potassium and anion in-step (read below)"
    ),
    # cells.operator.templated_polymerisation@1 left this list for READ (D327, the fail-open fix):
    # it was entered here as writing only amount_increment (gene regulation's option A, G4), and
    # amendment T then gave it exports into finite nodes and outside degradations there.
    # FR-44 (D327): the label owner moves no amount and follows each portion by the router's report.
    "cells.operator.neutral_arrival_labels@1": (
        "moves no amount; it follows each portion by the router's report"
    ),
    LAW_ID: "is this law",
}
REFUSED = {
    "cells.operator.scheduled_membrane_trafficking@1": (
        "moves membrane, and the charges on it, between nodes"
    ),
    "cells.operator.scheduled_membrane_insertion@1": (
        "opens onset nodes with their declared contents"
    ),
    "cells.operator.scheduled_membrane_insertion@2": "opens and retires nodes and patches",
    "cells.operator.restricted_cleft_lumen@1": "fills a lumen node with bath fluid as it grows",
    "cells.operator.restricted_cleft_lumen@2": "fills a lumen node with bath fluid as it grows",
    "cells.operator.integer_unit_population@1": (
        "moves species across its sites' patches, between cells and outside nodes, by transfers "
        "the router does not read"
    ),
    "cells.operator.continuum_field_exchange@1": (
        "stages finite extracellular port nodes from a 3D continuum grid; refused beside liquid "
        "routing in Phase 1"
    ),
    "cells.operator.cell_growth@1": (
        "expands cell volume, membrane area and capacitance; refused beside liquid routing in "
        "FR-65 Phase A1"
    ),
    "cells.operator.moving_slot_division@1": (
        "awakens dormant cell and outside slots and splits contents conservatively; refused "
        "beside liquid routing in FR-65/FR-73 Phase B1"
    ),
    "cells.operator.volume_surface_exchange@1": (
        "exchanges neutral species between finite bulk volumes and connected membrane patches; "
        "refused beside liquid routing in version 1"
    ),
}
INLETS_KEY = "liquid_routing_inlets"
FLOWS_KEY = "liquid_routing_flows"
EVENTS_KEY = "liquid_routing_events"
IONS_SAME = "same_as_compartment"
EXACT_HEAT = "cells.heat.exact_free_energy_heat@1"
EULER = "cells.solver.imex_euler_face_electromigration@1"
FACES = "faces"  # models/inner_laws.FACES, the mover class of heat_bookings.
ADMITTED_LINKS = frozenset(
    {
        ("inlet", "node"),
        ("node", "node"),
        ("node", "sink"),
        ("node", "collector"),
        ("inlet", "collector"),
    }
)

# Q7 (the coordinator, 25 November 2026; the note's §4.3): two placement constants for an exchange
# at a faced node under the default face heat, taken from the dt study's placement rule after its
# grid was seen; they are not its W edge. The study:
# /mnt/workspaces/Cells/fr54-57-dt-study-20261125/ (DT_STUDY.md §12, ERRATUM-1.txt,
# addendum-rho1/ and addendum-q7/, each with its SHA256SUMS.txt).
CHI_MAX = 0.25  # The lower well's relative change over a step, in the state after the event.
KH_MAX = 0.2  # k h across the face, k = PA (1/V1 + 1/V2).
# A clock step is the bound one where it lies within this fraction of dt: a lattice step i dt -
# (i - 1) dt differs from dt by rounding, and an event that splits a step leaves pieces further
# from it than cells.execution.grid.NEAR_MISS of the step (the near-miss band), which is this value.
STEP_RTOL = 1e-6
ION_ULPS = 8  # Two nodes' ion concentrations are equal within this many ulps of the larger.
FLOOR_FMOL = 1e-12  # The own material ledgers' floor.
FLOOR_PL = 1e-12  # The own volume ledger's floor.
PL_PER_M3 = 1e15

# The refusals' names (each message holds "cells.operator.liquid_routing@1: <name>: ").
THROUGHPUT = "a throughput above 1"
FACED_FLOW = "a flow at a faced node"
EVENT_DOMAIN = "a default-heat exchange outside its domain"
PROPAGATOR = "a propagator outside its rounding bound"
UNBALANCED = "an unbalanced node"
NODE = "a node the router cannot route"
LINK = "a link the router cannot route"
SINK_FLOW = "a flow into a sink"
IONS = "ions other than same_as_compartment"
LINKED_IONS = "unequal ions across a node-to-node link"
CHARGED_MOVER = "a charged mover at a node-to-node link's node"
INLET = "an inlet composition the router cannot use"
SURFACE = "a path across a routed node's surface"
FACE_FORM = "a face at an exchanged node outside the lift's form"
LABELLED_FACED_FLOW = "labels beside a flow at a faced node"  # The lift's (lr-lift; D327).
FLOW_WRITER = "a writer beside a flow"
OPTION = "an option not admitted beside the router"
PARTNER = "an operator not admitted beside the router"
EVENTS_ONLY = "an operator admitted beside the router's events only"
COMPARTMENT_NODE = "a compartment's node among the routed nodes"
CLOCK = "a clock step other than dt"
SCHEDULE = "a schedule the router cannot read"
DOMAIN_REFUSALS = (THROUGHPUT, FACED_FLOW, EVENT_DOMAIN, PROPAGATOR)
REFUSALS = (
    UNBALANCED,
    NODE,
    LINK,
    SINK_FLOW,
    IONS,
    LINKED_IONS,
    CHARGED_MOVER,
    INLET,
    SURFACE,
    FACE_FORM,
    LABELLED_FACED_FLOW,
    FLOW_WRITER,
    OPTION,
    PARTNER,
    EVENTS_ONLY,
    COMPARTMENT_NODE,
    CLOCK,
    SCHEDULE,
)
# Run time: the step is refused; refusal_condition names it (EVENT_DOMAIN with chi and kh too).
AMOUNT = "a routed amount out of its domain"
HEAT_FLOOR = "a heat below its rounding floor"
STALE = "a stale event count"
ION_DRIFT = "ions differing across a node-to-node link"
STEP = "a step other than the bound one"
RUN_TIME = (EVENT_DOMAIN, AMOUNT, HEAT_FLOOR, STALE, ION_DRIFT, STEP)

NODE_RECORDS = (
    "routing_removed_fmol",
    "routing_supplied_fmol",
    "routing_carried_out_fmol",
    "routing_carried_in_fmol",
    "routing_last_removed_fmol",
    "routing_last_supplied_fmol",
)
STATE_AXES = {
    # Each node's records (the wash's meanings by the router's names; the note's §3.1).
    "routing_removed_fmol": ["species", "extracellular_slot"],  # Into records, by origin.
    "routing_supplied_fmol": ["species", "extracellular_slot"],  # From inlets.
    "routing_carried_out_fmol": ["species", "extracellular_slot"],  # To another node.
    "routing_carried_in_fmol": ["species", "extracellular_slot"],  # From another node.
    "routing_mixing_heat_pJ": ["extracellular_slot"],  # H at each node (a record).
    "routing_removed_free_energy_pJ": ["extracellular_slot"],  # F of what it sent into records.
    "routing_supplied_free_energy_pJ": ["extracellular_slot"],  # F of the inlet liquid it took.
    "routing_energy_magnitude_pJ": ["extracellular_slot"],  # Magnitudes of the bookings.
    "routing_last_removed_fmol": ["species", "extracellular_slot"],  # The latest event's (level).
    "routing_last_supplied_fmol": ["species", "extracellular_slot"],
    "routing_last_mixing_heat_pJ": ["extracellular_slot"],
    # Each collector: a record from zero volume, its fields fixed for its later opening (§3.2).
    "routing_collector_fmol": ["species", "routing_collector"],  # Plain binary64 levels.
    "routing_collector_volume_pL": ["routing_collector"],
    "routing_collector_free_energy_pJ": ["routing_collector"],  # F(n, V), a stored level.
    "routing_collector_mixing_heat_pJ": ["routing_collector"],  # The pooling heat (a record).
    "routing_collector_delivered_free_energy_pJ": ["routing_collector"],
    "routing_collector_energy_magnitude_pJ": ["routing_collector"],
    "routing_collector_last_fmol": ["species", "routing_collector"],  # The latest event delivery.
    "routing_collector_last_volume_pL": ["routing_collector"],
    "routing_collector_last_loss_pJ": ["routing_collector"],
    "routing_collector_last_resident_pJ": ["routing_collector"],
    "routing_collector_last_arriving_pJ": ["routing_collector"],
    # Each sink and inlet: what it took or supplied.
    "routing_sink_fmol": ["species", "routing_sink"],
    "routing_sink_volume_pL": ["routing_sink"],
    "routing_sink_free_energy_pJ": ["routing_sink"],
    "routing_inlet_supplied_fmol": ["species", "routing_inlet"],
    "routing_inlet_volume_pL": ["routing_inlet"],
    "routing_inlet_free_energy_pJ": ["routing_inlet"],
    "routing_events_applied": ["routing_schedule"],  # int64: the events applied (one counter).
}
INTEGER_FIELDS = ("routing_events_applied",)
LEVELS = (
    "routing_last_removed_fmol",
    "routing_last_supplied_fmol",
    "routing_last_mixing_heat_pJ",
    "routing_collector_fmol",
    "routing_collector_volume_pL",
    "routing_collector_free_energy_pJ",
    "routing_collector_last_fmol",
    "routing_collector_last_volume_pL",
    "routing_collector_last_loss_pJ",
    "routing_collector_last_resident_pJ",
    "routing_collector_last_arriving_pJ",
)
LAYOUT_FIELDS = (
    "routing_node",  # [outside] bool: the routed nodes.
    "routing_node_slot",  # [node] int64: each routed node's outside slot.
    "routing_ion",  # [species] bool: a charged species, never moved.
    "routing_half_step_s",  # []: dt / 2, the half-step the propagators are bound for.
    "routing_segment_nodes",  # [segment, destination, node]: P(dt/2)'s node columns.
    "routing_segment_inlets",  # [segment, destination, inlet]: inlet liquid (pL) in dt/2.
    "routing_segment_flowing",  # [segment] bool: a rate above 0 in the segment.
    "routing_event_nodes",  # [event, destination, node]: general portions' fractions.
    "routing_event_inlets",  # [event, destination, inlet]: general portions' volumes (pL).
    "routing_event_kept_pL",  # [event, node]: each node's kept volume, the exact remainder.
    "routing_event_general",  # [event] bool, or [0] where no event has a general portion.
    "routing_event_wash",  # [event, outside] bool, or [0, outside]: wash-form exchanges.
    "routing_event_wash_fraction",  # [event, outside]: the exchange's fraction (1 elsewhere).
    "routing_event_wash_inlet",  # [event, outside] int64: the inlet that refills.
    "routing_event_wash_sink",  # [event, outside] int64: the sink that takes the sample.
    "routing_event_touch",  # [event, outside] bool: the nodes each event touches.
    "routing_pairs",  # [pair, 2] int64: the slots of each node-to-node link's ends.
    "routing_chi_slot",  # [faced] int64: the exchanged faced nodes (the default heat only).
    "routing_chi_far",  # [faced] int64: the face's far node.
    "routing_chi_row",  # [faced] int64: the species the face carries.
    "routing_chi_z",  # [faced]: k dt across the face.
    "routing_chi_poly",  # [faced]: the transfer's factor, 1 - z/2 (ARS(2,2,2)) or 1 (Euler).
)
CONTROL_FIELDS = (
    "routing_events_due",  # [1] the events due by now.
    "routing_segment",  # [1] the flow segment in force.
    "routing_inlet_mM",  # [species, inlet] the inlets' concentrations in force (1 for ions).
)
LEDGERS = ("routing_material", "routing_volume", "routing_ions")
LEDGER_DIAGNOSTICS = (
    "routing_material_error_fmol",
    "routing_volume_error_pL",
    "routing_ions_error_fmol",
)
LEDGER_MESSAGE = "Liquid routing accounting failed: "


def refusal(name, details):
    """The router's ConfigError for a refusal by name (module docstring)."""
    return ConfigError(f"{LAW_ID}: {name}: {details}")


def refusal_name(message):
    """The name of the router's refusal that `message` holds (REFUSALS, DOMAIN_REFUSALS or
    RUN_TIME), read whole between "cells.operator.liquid_routing@1: " and the next ": ", or None."""
    head = f"{LAW_ID}: "
    start = message.find(head)
    if start < 0:
        return None
    rest = message[start + len(head) :]
    name = rest.split(": ", 1)[0]
    return name if name in (*REFUSALS, *DOMAIN_REFUSALS, *RUN_TIME) else None


# ------------------------------------------------------------------ the declaration


@dataclass(frozen=True)
class Link:
    source: str
    destination: str


@dataclass(frozen=True)
class Declaration:
    law: str
    nodes: tuple  # Routed finite outside nodes, in declared order.
    inlets: tuple
    sinks: tuple
    collectors: tuple
    links: tuple  # Link, in declared order.
    ions: str  # IONS_SAME in version 1.


@dataclass(frozen=True)
class Portion:
    source: str
    destination: str
    fraction: float | None
    volume_pL: float | None


@dataclass(frozen=True)
class Event:
    time: float
    portions: tuple


@dataclass(frozen=True)
class Program:
    inlets: tuple  # ((inlet, species, ((time, mM), ...)), ...), as declared.
    flows: tuple  # ((source, destination, ((time, pL/s), ...)), ...), as declared.
    events: tuple  # Event, as declared.


def holder_kinds(declaration):
    """{holder: "node", "inlet", "sink" or "collector"}."""
    d = declaration
    return {
        **dict.fromkeys(d.nodes, "node"),
        **dict.fromkeys(d.inlets, "inlet"),
        **dict.fromkeys(d.sinks, "sink"),
        **dict.fromkeys(d.collectors, "collector"),
    }


def _finite(value, what, name=SCHEDULE):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise refusal(name, f"{what} is a finite number")
    return float(value)


def parse_declaration(raw, base):
    _fields(
        raw, {"law", "nodes", "inlets", "sinks", "collectors", "links", "ions"}, "liquid routing"
    )
    if raw["law"] != LAW_ID:
        raise ConfigError("A liquid routing requires law " + LAW_ID)
    outside = {c.id: c for c in base.model.extracellular}
    named = {}

    def holders(key):
        value = raw[key]
        if type(value) is not list:
            raise refusal(NODE if key == "nodes" else LINK, f"{key} is an explicit list")
        out = []
        for entry in value:
            holder = identifier(entry)
            if holder in named:
                raise refusal(LINK, f"holder {holder!r} is declared twice ({named[holder]}, {key})")
            named[holder] = key
            out.append(holder)
        return tuple(out)

    nodes = holders("nodes")
    for node in nodes:
        if node not in outside:
            raise refusal(NODE, f"{node!r} is not a finite outside node of the model")
        if outside[node].reservoir:
            raise refusal(
                NODE,
                f"{node!r} is a held bath, whose composition is the bath schedule's "
                "(cells.operator.scheduled_bath_composition@1)",
            )
    if len(nodes) > propagators.MAX_NODES:
        raise refusal(NODE, f"{len(nodes)} nodes, above {propagators.MAX_NODES} (P is dense)")
    inlets, sinks, collectors = holders("inlets"), holders("sinks"), holders("collectors")
    for holder in (*inlets, *sinks, *collectors):
        if holder in outside:
            raise refusal(
                LINK,
                f"holder {holder!r} names an outside node of the model; inlets, sinks and "
                "collectors are the router's own",
            )
    declaration = Declaration(LAW_ID, nodes, inlets, sinks, collectors, (), IONS_SAME)
    kind = holder_kinds(declaration)
    if type(raw["links"]) is not list:
        raise refusal(LINK, "links is an explicit list")
    links, seen = [], set()
    for entry in raw["links"]:
        _fields(entry, {"from", "to"}, f"{LAW_ID} link")
        source, destination = identifier(entry["from"]), identifier(entry["to"])
        for end in (source, destination):
            if end not in kind:
                if end in outside:
                    raise refusal(NODE, f"link {source} -> {destination}: {end!r} is not routed")
                raise refusal(LINK, f"link {source} -> {destination}: {end!r} is no holder")
        pair = (kind[source], kind[destination])
        if pair not in ADMITTED_LINKS or source == destination:
            raise refusal(
                LINK,
                f"link {source} -> {destination} runs from a {pair[0]} to a {pair[1]}; a link "
                "runs inlet -> node, node -> node, node -> sink, node -> collector or inlet -> "
                "collector",
            )
        if (source, destination) in seen:
            raise refusal(LINK, f"link {source} -> {destination} is declared twice")
        seen.add((source, destination))
        links.append(Link(source, destination))
    if raw["ions"] != IONS_SAME:
        raise refusal(
            IONS,
            f"version 1 declares its ions {IONS_SAME!r}: the liquid moved carries the receiving "
            "node's own ion composition (D246; the note's §3.3)",
        )
    return Declaration(LAW_ID, nodes, inlets, sinks, collectors, tuple(links), IONS_SAME)


def declaration_to_dict(declaration):
    if type(declaration) is not Declaration:
        raise ConfigError("Require explicit immutable liquid routing declaration types")
    d = declaration
    return dict(
        law=d.law,
        nodes=list(d.nodes),
        inlets=list(d.inlets),
        sinks=list(d.sinks),
        collectors=list(d.collectors),
        links=[{"from": link.source, "to": link.destination} for link in d.links],
        ions=d.ions,
    )


def _series(raw, key, what, dt, end):
    """((time, value), ...) of a piecewise-constant schedule: from 0.0, then on the grid inside
    (0, end), strictly increasing; each value a finite number."""
    if type(raw) is not list or not raw:
        raise refusal(SCHEDULE, f"{what}'s schedule is a non-empty list")
    out = []
    for entry in raw:
        _fields(entry, {"time", key}, f"{what}'s schedule entry")
        time = _finite(entry["time"], f"a time of {what}")
        value = _finite(entry[key], f"{what}'s {key}")
        if not out:
            if time != 0.0:
                raise refusal(SCHEDULE, f"{what}'s schedule starts at 0.0, not at {time!r}")
        elif not 0.0 < time < end or on_grid(time, dt) is None:
            raise refusal(
                SCHEDULE, f"{what} changes at {time!r} s: inside (0, end) and {ON_THE_GRID}"
            )
        elif time <= out[-1][0]:
            raise refusal(SCHEDULE, f"{what}'s changes increase strictly in time")
        out.append((time, value))
    return tuple(out)


def in_force(changes, time):
    """The value of a ((time, value), ...) series in force at `time` (from each change on)."""
    return changes[bisect_right([t for t, _ in changes], time) - 1][1]


def flow_times(program):
    """The flow segments' start times, sorted (0.0 first where any flow is declared)."""
    return tuple(sorted({t for _, _, changes in program.flows for t, _ in changes}))


def portion_volume(portion, kind, volumes):
    """A portion's volume, exactly (a Fraction of the declared doubles)."""
    if portion.volume_pL is not None:
        return Fraction(portion.volume_pL)
    node = portion.source if kind[portion.source] == "node" else portion.destination
    return Fraction(portion.fraction) * Fraction(volumes[node])


def _balance(node, inflow, outflow, where):
    if inflow != outflow:
        raise refusal(
            UNBALANCED,
            f"node {node} {where}: inflow {float(inflow)!r}, outflow {float(outflow)!r} "
            f"(difference {float(inflow - outflow)!r}); inflow equals outflow at every node",
        )


def parse_program(raw, base, declaration):
    dt, end = base.execution.dt, base.experiment.end_time
    neutral = neutral_species(base.model)
    kind = holder_kinds(declaration)
    volumes = {c.id: c.volume_pL for c in base.model.extracellular}
    links = {(link.source, link.destination) for link in declaration.links}
    for key in (INLETS_KEY, FLOWS_KEY, EVENTS_KEY):
        if type(raw[key]) is not list:
            raise refusal(SCHEDULE, f"{key} is an explicit list")
    # The inlets: every (inlet, neutral species) pair, once.
    inlets, seen = [], set()
    for entry in raw[INLETS_KEY]:
        _fields(entry, {"inlet", "species", "schedule"}, f"{INLETS_KEY} entry")
        inlet, species = identifier(entry["inlet"]), identifier(entry["species"])
        if inlet not in declaration.inlets:
            raise refusal(SCHEDULE, f"{INLETS_KEY} names {inlet!r}, which is no declared inlet")
        if species not in neutral:
            raise refusal(
                INLET,
                f"inlet {inlet} declares {species!r}, which is no neutral species of the model: an "
                f"inlet carries neutral species only, its ions being {IONS_SAME!r}",
            )
        if (inlet, species) in seen:
            raise refusal(SCHEDULE, f"inlet {inlet}'s {species} is declared twice")
        seen.add((inlet, species))
        changes = _series(
            entry["schedule"], "concentration_mM", f"inlet {inlet}'s {species}", dt, end
        )
        for time, value in changes:
            if value < 0.0:
                raise refusal(
                    INLET,
                    f"inlet {inlet}'s {species} is negative ({value:g} mM) from {time:g} s",
                )
        inlets.append((inlet, species, changes))
    missing = [(i, s) for i in declaration.inlets for s in neutral if (i, s) not in seen]
    if missing:
        raise refusal(
            INLET,
            f"inlet {missing[0][0]} declares no {missing[0][1]}: an inlet declares every neutral "
            "species of the model, so no supply is silently partial",
        )
    # The flows.
    flows, seen = [], set()
    for entry in raw[FLOWS_KEY]:
        _fields(entry, {"from", "to", "schedule"}, f"{FLOWS_KEY} entry")
        pair = (identifier(entry["from"]), identifier(entry["to"]))
        if pair not in links:
            raise refusal(SCHEDULE, f"a flow on {pair[0]} -> {pair[1]}, which is no declared link")
        if kind[pair[1]] == "sink":
            raise refusal(
                SINK_FLOW,
                f"a flow on {pair[0]} -> {pair[1]}: a sink takes portion events only, since a "
                "stream's free energy is a state function only where it is pooled (the note's "
                "§3.4)",
            )
        if pair in seen:
            raise refusal(SCHEDULE, f"the flow on {pair[0]} -> {pair[1]} is declared twice")
        seen.add(pair)
        changes = _series(
            entry["schedule"], "rate_pL_per_s", f"the flow on {pair[0]} -> {pair[1]}", dt, end
        )
        for time, rate in changes:
            if rate < 0.0:
                raise refusal(
                    SCHEDULE, f"the flow on {pair[0]} -> {pair[1]} is below 0 at {time:g} s"
                )
        flows.append((pair[0], pair[1], changes))
    program = Program(tuple(inlets), tuple(flows), ())
    nodes = declaration.nodes
    index = {node: k for k, node in enumerate(nodes)}
    holder_index = {
        **index,
        **{c: len(nodes) + k for k, c in enumerate(declaration.collectors)},
    }
    node_volumes = [volumes[node] for node in nodes]
    for start in flow_times(program):
        rates = {(a, b): in_force(changes, start) for a, b, changes in flows}
        inflow = dict.fromkeys(nodes, Fraction(0))
        outflow = dict.fromkeys(nodes, Fraction(0))
        for (a, b), rate in rates.items():
            if kind[b] == "node":
                inflow[b] += Fraction(rate)
            if kind[a] == "node":
                outflow[a] += Fraction(rate)
        for node in nodes:
            _balance(node, inflow[node], outflow[node], f"in the flow segment from {start:g} s")
        node_links = [
            (index[a], holder_index[b], q) for (a, b), q in rates.items() if kind[a] == "node"
        ]
        for node, rho in zip(
            nodes, propagators.throughputs(node_volumes, node_links, dt), strict=True
        ):
            if rho > propagators.MAX_THROUGHPUT:
                raise refusal(
                    THROUGHPUT,
                    f"node {node}'s throughput over a step of {dt!r} s in the flow segment from "
                    f"{start:g} s is {float(rho)!r}, above 1 (outflow × (h/2) / volume; Q11)",
                )
    # The events.
    events, last = [], None
    for entry in raw[EVENTS_KEY]:
        _fields(entry, {"time", "portions"}, f"{EVENTS_KEY} entry")
        time = _finite(entry["time"], "an event time")
        if not 0.0 < time < end or on_grid(time, dt) is None:
            raise refusal(SCHEDULE, f"an event at {time!r} s: inside (0, end) and {ON_THE_GRID}")
        if last is not None and time <= last:
            raise refusal(
                SCHEDULE, "events increase strictly in time; one event holds an instant's portions"
            )
        last = time
        if type(entry["portions"]) is not list or not entry["portions"]:
            raise refusal(SCHEDULE, f"the event at {time:g} s lists its portions")
        portions, used = [], set()
        for item in entry["portions"]:
            if type(item) is not dict or set(item) not in (
                {"from", "to", "fraction"},
                {"from", "to", "volume_pL"},
            ):
                raise refusal(
                    SCHEDULE,
                    f"a portion of the event at {time:g} s holds from, to and exactly one of "
                    "fraction and volume_pL",
                )
            pair = (identifier(item["from"]), identifier(item["to"]))
            if pair not in links:
                raise refusal(SCHEDULE, f"a portion on {pair[0]} -> {pair[1]}, no declared link")
            if pair in used:
                raise refusal(
                    SCHEDULE, f"the event at {time:g} s uses {pair[0]} -> {pair[1]} twice"
                )
            used.add(pair)
            if "fraction" in item:
                fraction = _finite(item["fraction"], "a portion's fraction")
                if not 0.0 < fraction <= 1.0:
                    raise refusal(SCHEDULE, "a portion's fraction lies in (0, 1]")
                if kind[pair[0]] == "inlet" and kind[pair[1]] == "collector":
                    raise refusal(
                        SCHEDULE,
                        f"the portion on {pair[0]} -> {pair[1]} is declared by volume_pL: an "
                        "inlet's portion into a collector has no node's volume to take a part of",
                    )
                portions.append(Portion(pair[0], pair[1], fraction, None))
            else:
                volume = _finite(item["volume_pL"], "a portion's volume_pL")
                if not volume > 0.0:
                    raise refusal(SCHEDULE, "a portion's volume_pL is above 0")
                portions.append(Portion(pair[0], pair[1], None, volume))
        inflow = dict.fromkeys(nodes, Fraction(0))
        outflow = dict.fromkeys(nodes, Fraction(0))
        for portion in portions:
            amount = portion_volume(portion, kind, volumes)
            if kind[portion.destination] == "node":
                inflow[portion.destination] += amount
            if kind[portion.source] == "node":
                outflow[portion.source] += amount
        for node in nodes:
            if outflow[node] > Fraction(volumes[node]):
                raise refusal(
                    SCHEDULE,
                    f"node {node} gives {float(outflow[node])!r} pL at {time:g} s, above its "
                    "volume",
                )
            _balance(node, inflow[node], outflow[node], f"at the event at {time:g} s")
        events.append(Event(time, tuple(portions)))
    zero_feed = any(v == 0 for _, _, series in inlets for _, v in series)
    if zero_feed or getattr(base.model, "initially_empty", ()):
        if getattr(base.execution, "backend", None) != "cpu":
            raise refusal(
                INLET, "exact neutral zeros in liquid routing are qualified on the cpu backend only"
            )
        wash_only = (
            len(nodes) == len(declaration.inlets) == len(declaration.sinks) == 1
            and not declaration.collectors
            and not flows
            and links == {(declaration.inlets[0], nodes[0]), (nodes[0], declaration.sinks[0])}
        )
        if not wash_only or any(
            len(e.portions) != 2 or any(p.fraction is None or p.fraction >= 1 for p in e.portions)
            for e in events
        ):
            raise refusal(
                INLET, "exact neutral zeros require balanced partial single-node wash events"
            )
    return Program(tuple(inlets), tuple(flows), tuple(events))


def program_to_dict(program):
    if type(program) is not Program or any(type(e) is not Event for e in program.events):
        raise ConfigError("Require explicit immutable liquid routing schedule types")
    return {
        INLETS_KEY: [
            dict(
                inlet=inlet,
                species=species,
                schedule=[dict(time=t, concentration_mM=c) for t, c in changes],
            )
            for inlet, species, changes in program.inlets
        ],
        FLOWS_KEY: [
            {"from": a, "to": b, "schedule": [dict(time=t, rate_pL_per_s=q) for t, q in changes]}
            for a, b, changes in program.flows
        ],
        EVENTS_KEY: [
            dict(
                time=e.time,
                portions=[
                    {"from": p.source, "to": p.destination}
                    | (
                        {"fraction": p.fraction}
                        if p.fraction is not None
                        else {"volume_pL": p.volume_pL}
                    )
                    for p in e.portions
                ],
            )
            for e in program.events
        ],
    }


# ------------------------------------------------------------------ the definition's checks


def flow_nodes(declaration, program):
    """The routed nodes a declared flow touches (its source or its destination)."""
    kind = holder_kinds(declaration)
    return {end for a, b, _ in program.flows for end in (a, b) if kind[end] == "node"}


def event_nodes(declaration, program):
    """The routed nodes a portion event touches."""
    kind = holder_kinds(declaration)
    return {
        end
        for event in program.events
        for p in event.portions
        for end in (p.source, p.destination)
        if kind[end] == "node"
    }


def faces_at(spec, node):
    return [f for f in spec.model.faces if node in (f.sender, f.receiver)]


def carried_rows(spec, face):
    """The species a face carries (a positive diffusivity)."""
    m = spec.model
    return [s for s, d in zip(m.species_ids, face.diffusivity_m2_per_s, strict=True) if d]


def face_rate(spec, face, species):
    """k = PA (1/V1 + 1/V2) of a face for one species, PA = D A / L in pL/s."""
    m = spec.model
    volumes = {c.id: c.volume_pL for c in m.extracellular}
    d = face.diffusivity_m2_per_s[list(m.species_ids).index(species)]
    pa = d * face.area_m2 / face.length_m * PL_PER_M3
    return pa * (1.0 / volumes[face.sender] + 1.0 / volumes[face.receiver])


def exact_heat(spec):
    return (FACES, EXACT_HEAT) in tuple(getattr(spec.model, "heat_bookings", ()))


def check_faces(spec, declaration, program):
    """The note's §4.3 and §6: a flow at a faced node is admitted under the exact heat only (the
    lift, phase 2 of the registered protocol), and refused beside the label owner (D327); at
    every routed node at most one face, carrying exactly one neutral species and no other row
    (the lift's form), its far node touched by no other face under the default heat, and kh <=
    KH_MAX across it where an event touches the node under the default heat. Returns the qualified
    faces' paths (species, node, path) that surface_crossings lists and the lift admits."""
    from cells.definitions import pump_composite_spec as composite_spec

    m = spec.model
    valence = dict(zip(m.species_ids, m.valence, strict=True))
    flowing, exchanged = flow_nodes(declaration, program), event_nodes(declaration, program)
    default = not exact_heat(spec)
    labelled = any(op.LAW_ID == LABELS_LAW for op, _, _ in composite_spec.entries(spec))
    admitted = []
    for node in declaration.nodes:
        faces = faces_at(spec, node)
        if not faces:
            continue
        if node in flowing and default:
            raise refusal(
                FACED_FLOW,
                f"face {faces[0].id} touches node {node}, which a flow routes; under the default "
                "face heat a flow at a faced node is refused (a flow can fill a trace-level "
                "chamber a face touches, the onset limit with no event to check at; the note's "
                "§4.3): a "
                f"flow's faces take {EXACT_HEAT} in version 1",
            )
        if node in flowing and labelled:  # D327: no world qualifies the pair yet.
            raise refusal(
                LABELLED_FACED_FLOW,
                f"face {faces[0].id} touches node {node}, which a flow routes, beside "
                f"{LABELS_LAW}: the lift's flow beside a face is refused beside the label owner "
                "until a world qualifies the pair (D327; no registered world declares both)",
            )
        if len(faces) > 1:
            raise refusal(FACE_FORM, f"faces {faces[0].id} and {faces[1].id} touch node {node}")
        face = faces[0]
        rows = carried_rows(spec, face)
        if len(rows) != 1 or valence[rows[0]] != 0:
            raise refusal(
                FACE_FORM,
                f"face {face.id} at node {node} carries {rows}; the lift admits a face that "
                "carries exactly one neutral species and no other row",
            )
        far = face.receiver if face.sender == node else face.sender
        if default and len(faces_at(spec, far)) > 1:
            raise refusal(
                FACE_FORM,
                f"face {face.id}'s far node {far} is touched by another face; under the default "
                "face heat the lift admits an isolated pair (the dt study's)",
            )
        if default and node in exchanged:
            kh = face_rate(spec, face, rows[0]) * spec.execution.dt
            if kh > KH_MAX:
                raise refusal(
                    EVENT_DOMAIN,
                    f"node {node}'s face {face.id} has kh = {kh!r} over a step of "
                    f"{spec.execution.dt!r} s, above {KH_MAX} (Q7, under the default face heat)",
                )
        admitted.append((rows[0], node, f"face {face.id}"))
    return admitted


def charged_movers(spec, nodes):
    """[(species, node, path)]: each declared mover of a charged row at the given nodes: the inner
    model's (patches facing them, faces touching them, kinds naming them), operators' in-step
    processes moving a charged row at outside nodes, and split writers' charged rows there."""
    from cells.definitions import pump_composite_spec as composite_spec
    from cells.registry import species_registry

    m = spec.model
    charged = {s for s, z in zip(m.species_ids, m.valence, strict=True) if z != 0}
    patches = {p.id: p for p in m.membranes}
    faces = {f.id: f for f in m.faces}
    found = []
    _, movers = species_registry.inner_movers(spec)
    for species, entries in movers.items():
        if species not in charged:
            continue
        for mover, law, entities in entries:
            for entity in entities:
                if mover in PATCH_MOVERS and entity in patches:
                    if patches[entity].outside in nodes:
                        found.append((species, patches[entity].outside, f"{mover} {entity}"))
                elif mover == "face" and entity in faces:
                    for end in (faces[entity].sender, faces[entity].receiver):
                        if end in nodes:
                            found.append((species, end, f"face {entity}"))
                elif entity in nodes:
                    found.append((species, entity, f"{mover} ({law})"))
    for op, other, _ in composite_spec.entries(spec):
        if op.LAW_ID == LAW_ID:
            continue
        if op.PROCESS:
            for species, where in op.moves_in_step(spec, other):
                if species in charged and where == "outside":
                    found.append((species, "an outside node", f"{op.LAW_ID}'s in-step process"))
        for species, node in op.written_rows(spec, other):
            if species in charged and node in nodes:
                found.append((species, node, f"{op.LAW_ID}'s half-steps"))
    return found


def check_ions(spec, declaration):
    """The note's §3.3: nodes a node-to-node link joins declare equal ion concentrations, and no
    mover of a charged row acts at them."""
    m = spec.model
    outside = {c.id: c for c in m.extracellular}
    kind = holder_kinds(declaration)
    joined = set()
    for link in declaration.links:
        if kind[link.source] == "node" and kind[link.destination] == "node":
            a, b = outside[link.source], outside[link.destination]
            joined |= {a.id, b.id}
            for row, (species, z) in enumerate(zip(m.species_ids, m.valence, strict=True)):
                if z == 0:
                    continue
                ca = a.initial_amount_fmol[row] / a.volume_pL
                cb = b.initial_amount_fmol[row] / b.volume_pL
                if abs(ca - cb) > ION_ULPS * math.ulp(max(abs(ca), abs(cb))):
                    raise refusal(
                        LINKED_IONS,
                        f"link {a.id} -> {b.id}: {species} is {ca!r} mM at {a.id} and {cb!r} mM at "
                        f"{b.id}; liquid from another node carries that node's ions, so the two "
                        "declare equal ion concentrations",
                    )
    found = charged_movers(spec, joined) if joined else []
    if found:
        species, node, path = found[0]
        raise refusal(
            CHARGED_MOVER,
            f"{species} is moved at node {node} by {path}, a node a node-to-node link joins; no "
            "mover of a charged row acts there in version 1, so the two nodes' ions stay equal",
        )


def check_options(spec):
    """The inner model's later options, refused by name beside the router until a world qualifies
    each pair (D327; the definition's: X2, the projective mode and fine windows are attached
    after it and refused at binding, refuse_attached)."""
    from cells.operators import site_occupancy

    for present, what in site_occupancy.later_options(spec):
        if present:
            raise refusal(
                OPTION, f"{what} is refused beside {LAW_ID} until a world qualifies the pair (D327)"
            )


def refuse_attached(spec):
    """At binding (initial_values): X2, the projective mode and fine windows, attached to the
    definition after its checks have run (energy_check_spec, projective_spec, fine_window_spec)."""
    attached = (
        (getattr(spec, "energy_check", None), "execution.energy_check (X2, D224)"),
        (getattr(spec, "projective", None), "execution.projective"),
        (getattr(spec, "fine_windows", None), "execution.fine_windows"),
    )
    for value, what in attached:
        if value is not None:
            raise refusal(
                OPTION, f"{what} is refused beside {LAW_ID} until a world qualifies the pair (D327)"
            )


def neutral_species(model):
    return [s for s, z in zip(model.species_ids, model.valence, strict=True) if z == 0]


def surface_crossings(spec, declaration, *, own=None):
    """[(species, node, path)] each declared path that may move a neutral species across a washed
    node's surface (the module docstring's refusals; fail closed): an inner mover whose entity is
    a patch facing the node, a face touching it, or the node itself, or which names no node or
    patch it is known to sit on; an exchange route through a patch facing it; a site population
    internalising from it; the gene unit's export into it and its outside degradation there
    (D327), whatever the row's charge; an operator's in-step process moving the species at an
    outside node; and an operator law neither read nor shown local. own: the caller's own law,
    which the operators' loop skips (the router passes its own)."""
    from cells.definitions import pump_composite_spec as composite_spec
    from cells.registry import species_registry

    m = spec.model
    washed = set(declaration.nodes)
    neutral = {s for s, z in zip(m.species_ids, m.valence, strict=True) if z == 0}
    patches = {p.id: p for p in m.membranes}
    faces = {f.id: f for f in m.faces}
    nodes = {c.id for c in m.cells} | {c.id for c in m.extracellular}
    found = []
    _, movers = species_registry.inner_movers(spec)
    for species, entries in movers.items():
        if species not in neutral:
            continue
        for kind, law, entities in entries:
            for entity in entities:
                if kind in PATCH_MOVERS and entity in patches:
                    if patches[entity].outside in washed:
                        found.append((species, patches[entity].outside, f"patch {entity}"))
                elif kind == "face" and entity in faces:
                    touched = {faces[entity].sender, faces[entity].receiver} & washed
                    found += [(species, n, f"face {entity}") for n in sorted(touched)]
                elif kind == "junction":
                    continue  # Between two cells: no outside node's surface.
                elif entity in nodes:
                    if entity in washed:
                        found.append((species, entity, f"{kind} ({law})"))
                else:
                    found.append((species, "?", f"{kind} ({law}) at {entity}, unclassified"))
    for op, other, _ in composite_spec.entries(spec):
        law = op.LAW_ID
        if law == own:
            continue
        if law == EXCHANGE:
            for r in other.routes:
                if r.outside in washed and r.species in neutral:
                    found.append((r.species, r.outside, f"{EXCHANGE}'s route {r.id}"))
        elif law == SITES:
            for population in other.populations:
                patch = patches.get(population.owner_id)
                facing = patch.outside if patch is not None else None
                if (
                    population.internalisation_rate is not None
                    and population.owner_kind == "patch"
                    and population.facing == "outside"
                    and facing in washed
                ):
                    found.append(
                        (population.ligand, facing, f"{SITES}'s internalisation {population.id}")
                    )
        elif law == POLYMERISATION:
            # Amendment T (D327, the fail-open fix): an export carries its row from its patch's
            # cell into the patch's finite outside node, and an outside degradation writes a row
            # an export carries there. Its other routes stay at its cells.
            for export in other.exports:
                if export.node in washed:
                    found.append((export.row, export.node, f"{law}'s export {export.id}"))
            for loss in other.outside_degradations:
                if loss.node in washed:
                    path = f"{law}'s outside degradation {loss.id}"
                    found.append((loss.polymer, loss.node, path))
        elif law not in SHOWN_LOCAL:
            why = REFUSED.get(law, "is not classified (neither read nor shown local)")
            found.append(("any species", "any node", f"{law}, which {why}"))
        if op.PROCESS:
            for species, kind in op.moves_in_step(spec, other):
                if species in neutral and kind == "outside":
                    found.append((species, "an outside node", f"{law}'s in-step process"))
    return found


def _is_equal_volume_replacement_node(node, declaration, program, volumes):
    """Whether every declared link and event touching `node` is a single-node equal-volume
    inlet-to-node / node-to-sink replacement (FR-91): no node-to-node links, no collectors, and
    every event touching `node` draws one portion to a sink and refills one portion of equal exact
    rational volume (at most V_node) from an inlet."""
    kind = holder_kinds(declaration)
    for link in declaration.links:
        if node in (link.source, link.destination):
            pair = (kind[link.source], kind[link.destination])
            if pair not in {("inlet", "node"), ("node", "sink")}:
                return False
    node_volume = Fraction(volumes[node])
    for event in program.events:
        touching = [p for p in event.portions if node in (p.source, p.destination)]
        if not touching:
            continue
        if len(touching) != 2:
            return False
        out = [p for p in touching if p.source == node and kind[p.destination] == "sink"]
        into = [p for p in touching if p.destination == node and kind[p.source] == "inlet"]
        if len(out) != 1 or len(into) != 1:
            return False
        v_out = portion_volume(out[0], kind, volumes)
        v_in = portion_volume(into[0], kind, volumes)
        if v_out != v_in or v_out <= 0 or v_out > node_volume:
            return False
    return True


def admitted_site_internalisations(spec, declaration, program):
    """FR-91: outward-facing patch internalisation paths under cells.operator.site_occupancy@1
    admitted beside events-only instantaneous equal-volume liquid replacement at a finite
    well-mixed extracellular node.

    Returns [(species, node, path)] matching surface_crossings' entries for qualified paths:
    no declared flows, no cells.operator.neutral_arrival_labels@1, private outward-facing patch
    population internalising a neutral ligand (valence == 0) into its patch's own cell
    (destination == "cell"), facing a finite non-reservoir routed node with no touching faces and
    with only single-node equal-volume inlet-to-node / node-to-sink links and replacement events."""
    from cells.definitions import pump_composite_spec as composite_spec

    if program.flows:
        return []
    entries = composite_spec.entries(spec)
    if any(op.LAW_ID == LABELS_LAW for op, _, _ in entries):
        return []
    m = spec.model
    valence = dict(zip(m.species_ids, m.valence, strict=True))
    outside = {c.id: c for c in m.extracellular}
    volumes = {c.id: c.volume_pL for c in m.extracellular}
    patches = {p.id: p for p in m.membranes}
    washed = set(declaration.nodes)
    admitted = []
    for op, other, _ in entries:
        if op.LAW_ID != SITES or getattr(other, "site_sets", ()):
            continue
        for population in other.populations:
            patch = patches.get(population.owner_id)
            facing = patch.outside if patch is not None else None
            if (
                population.internalisation_rate is None
                or population.owner_kind != "patch"
                or population.facing != "outside"
                or population.destination != "cell"
                or population.site_set is not None
                or facing not in washed
                or outside[facing].reservoir
                or valence.get(population.ligand) != 0
                or faces_at(spec, facing)
                or not _is_equal_volume_replacement_node(facing, declaration, program, volumes)
            ):
                continue
            admitted.append(
                (population.ligand, facing, f"{SITES}'s internalisation {population.id}")
            )
    return admitted


def check_definition(spec, declaration, program):
    """The definition's refusals (module docstring), in order: options, partners, a compartment's
    node, what is admitted beside events only beside a flow, faces and the surface, ions across
    node-to-node links, and the writers beside a flow. An inlet's site ligands are held to their
    traces by the site operator's own rule (site_occupancy.check_schedule_traces)."""
    from cells.definitions import pump_composite_spec as composite_spec
    from cells.registry import species_registry

    check_options(spec)
    entries = composite_spec.entries(spec)
    admitted_laws = (*PARTNERS, *EVENT_PARTNERS)
    for op, _, _ in entries:
        if op.LAW_ID != LAW_ID and op.LAW_ID not in admitted_laws:
            raise refusal(
                PARTNER,
                f"{op.LAW_ID} is refused beside {LAW_ID} in version 1, which admits "
                f"{', '.join(admitted_laws)} until a world qualifies another pair (D327)",
            )
    refuse_compartment_nodes(spec, declaration)
    if program.flows:
        check_events_only(spec, entries)
    admitted = check_faces(spec, declaration, program)
    admitted += admitted_site_internalisations(spec, declaration, program)
    found = [
        path for path in surface_crossings(spec, declaration, own=LAW_ID) if path not in admitted
    ]
    if found:
        species, node, path = found[0]
        also = "".join(f"; also {s} by {p} at node {n}" for s, n, p in found[1:])
        raise refusal(
            SURFACE,
            f"{species} may cross node {node}'s surface by {path}; a routed node's species cross "
            "its surface by no declared path in version 1 but the lift's face or a qualified "
            "events-only site internalisation (fail closed)" + also,
        )
    check_ions(spec, declaration)
    if program.flows:
        species_registry.check_row_writers(spec, f"{LAW_ID}: {FLOW_WRITER}")


def refuse_compartment_nodes(spec, declaration):
    """FR-49's narrowing, taken over from the wash (the plan's §3.3; D437): no routed node is a
    compartment's (compartments.compartment_nodes). A cell-owned compartment lies behind its owner's
    membrane, out of the liquid's reach, so routing it is no physical operation; routing any other
    finite node beside a compartment is admitted."""
    from cells.operators import compartments

    nodes = compartments.compartment_nodes(spec)
    for node in declaration.nodes:
        if node in nodes:
            c = nodes[node]
            raise refusal(
                COMPARTMENT_NODE,
                f"{node!r} is compartment {c.id!r} of {c.owner!r} ({compartments.LAW_ID}), which "
                "lies behind its owner's membrane, out of the liquid's reach; the router names "
                "only finite nodes the liquid reaches (FR-49's ruling 5, as the wash's narrowing "
                "was)",
            )


def check_events_only(spec, entries):
    """Beside a flow, what is admitted beside the router's events only (EVENT_PARTNERS; site sets;
    the label owner with a writer admitted by species) is refused by name: the wash's takeover
    qualifies each beside portion events, and none is measured beside a flow (D437, D327)."""
    from cells.operators import site_occupancy, species_labels

    for op, other, _ in entries:
        if op.LAW_ID in EVENT_PARTNERS:
            raise refusal(
                EVENTS_ONLY,
                f"{op.LAW_ID} is admitted beside {LAW_ID}'s events only (the wash's takeover, "
                "D437), and this definition declares a flow",
            )
        if op.LAW_ID == site_occupancy.LAW_ID and getattr(other, "site_sets", ()):
            raise refusal(
                EVENTS_ONLY,
                f"site sets ({site_occupancy.LAW_ID}) are admitted beside {LAW_ID}'s events only "
                "(the wash's takeover, D437), and this definition declares a flow",
            )
    if species_labels.by_species_writers(spec) and any(op.LABEL_OWNER for op, _, _ in entries):
        raise refusal(
            EVENTS_ONLY,
            f"the label owner beside a writer admitted by species is admitted beside {LAW_ID}'s "
            "events only (the wash's takeover, D437), and this definition declares a flow",
        )


def written_rows(spec, declaration, program):
    """FR-43 part 3: every neutral species at every node a flow touches."""
    neutral = neutral_species(spec.model)
    nodes = flow_nodes(declaration, program)
    return tuple((s, node) for node in declaration.nodes if node in nodes for s in neutral)


# ------------------------------------------------------------------ binding


def bind(spec, declaration, program):
    m, x = spec.model, spec.execution
    ids = list(m.species_ids)
    outside = [c.id for c in m.extracellular]
    volumes_of = {c.id: c.volume_pL for c in m.extracellular}
    o, s = x.extracellular_capacity, len(ids)
    d = declaration
    r, c, k, i = len(d.nodes), len(d.collectors), len(d.sinks), len(d.inlets)
    destinations = r + c + k
    kind = holder_kinds(d)
    slot = np.asarray([outside.index(n) for n in d.nodes], dtype=np.int64)
    node = np.zeros(o, dtype=bool)
    node[slot] = True
    ion = np.asarray([z != 0 for z in m.valence], dtype=bool)
    volumes = [volumes_of[n] for n in d.nodes]
    destination = {
        **{n: j for j, n in enumerate(d.nodes)},
        **{name: r + j for j, name in enumerate(d.collectors)},
        **{name: r + c + j for j, name in enumerate(d.sinks)},
    }
    inlet_index = {name: j for j, name in enumerate(d.inlets)}
    half = x.dt / 2
    # The flow segments (the note's §2): P(dt/2) of each, with its check.
    starts = flow_times(program)
    segment_nodes = np.zeros((len(starts), destinations, r))
    segment_inlets = np.zeros((len(starts), destinations, i))
    flowing = np.zeros(len(starts), dtype=bool)
    for g, start in enumerate(starts):
        rates = [(a, b, in_force(changes, start)) for a, b, changes in program.flows]
        node_links = [(destination[a], destination[b], q) for a, b, q in rates if kind[a] == "node"]
        fed = [
            (destination[b], q, inlet_index[a])
            for a, b, q in rates
            if kind[a] == "inlet" and kind[b] == "node"
        ]
        try:
            p = propagators.propagator(volumes, c, node_links, [(n, q) for n, q, _ in fed], half)
        except propagators.PropagatorError as error:
            name = {"throughput": THROUGHPUT, "nodes": NODE, "check": PROPAGATOR}[error.kind]
            raise refusal(name, f"the flow segment from {start:g} s: {error}") from error
        segment_nodes[g, : r + c, :] = p.nodes
        for column, (_, _, inlet) in enumerate(fed):
            segment_inlets[g, : r + c, inlet] += p.inlets[:, column]
        for a, b, q in rates:
            if kind[a] == "inlet" and kind[b] == "collector":
                segment_inlets[g, destination[b], inlet_index[a]] += q * half
        flowing[g] = any(q > 0.0 for _, _, q in rates)
    # The events: wash-form exchanges and general portions.
    events = program.events
    event_nodes_ = np.zeros((len(events), destinations, r))
    event_inlets = np.zeros((len(events), destinations, i))
    kept = np.tile(np.asarray(volumes, dtype=float), (len(events), 1))
    general = np.zeros(len(events), dtype=bool)
    washed = np.zeros((len(events), o), dtype=bool)
    wash_fraction = np.ones((len(events), o))
    wash_inlet = np.zeros((len(events), o), dtype=np.int64)
    wash_sink = np.zeros((len(events), o), dtype=np.int64)
    touch = np.zeros((len(events), o), dtype=bool)
    for e, event in enumerate(events):
        forms = wash_forms(event, kind)
        incoming = {n: Fraction(0) for n in d.nodes}
        for portion in event.portions:
            for end in (portion.source, portion.destination):
                if kind[end] == "node":
                    touch[e, outside.index(end)] = True
            if any(n in forms for n in (portion.source, portion.destination)):
                continue
            general[e] = True
            if kind[portion.source] == "node":
                source = destination[portion.source]
                fraction = (
                    portion.fraction
                    if portion.fraction is not None
                    else portion.volume_pL / volumes[source]
                )
                event_nodes_[e, destination[portion.destination], source] = fraction
            else:
                amount = portion_volume(portion, kind, volumes_of)
                event_inlets[e, destination[portion.destination], inlet_index[portion.source]] = (
                    float(amount)
                )
            if kind[portion.destination] == "node":
                incoming[portion.destination] += portion_volume(portion, kind, volumes_of)
        for n, inflow in incoming.items():
            kept[e, d.nodes.index(n)] = float(Fraction(volumes_of[n]) - inflow)
        for n, (fraction, inlet, sink) in forms.items():
            j = outside.index(n)
            washed[e, j] = True
            wash_fraction[e, j] = fraction
            wash_inlet[e, j] = inlet_index[inlet]
            wash_sink[e, j] = d.sinks.index(sink)
    if not general.any():
        general = np.zeros(0, dtype=bool)
    if not washed.any():
        washed = np.zeros((0, o), dtype=bool)
    pairs = np.asarray(
        [
            (outside.index(link.source), outside.index(link.destination))
            for link in d.links
            if kind[link.source] == "node" and kind[link.destination] == "node"
        ],
        dtype=np.int64,
    ).reshape(-1, 2)
    # Q7's check (default heat): each faced node an event touches, across its face.
    chi_slot, chi_far, chi_row, chi_z, chi_poly = [], [], [], [], []
    if not exact_heat(spec):
        exchanged = event_nodes(d, program)
        for n in d.nodes:
            faces = faces_at(spec, n)
            if n not in exchanged or len(faces) != 1:
                continue
            face = faces[0]
            rows = carried_rows(spec, face)
            if len(rows) != 1:
                continue  # Refused at the definition (check_faces).
            z = face_rate(spec, face, rows[0]) * x.dt
            chi_slot.append(outside.index(n))
            chi_far.append(outside.index(face.receiver if face.sender == n else face.sender))
            chi_row.append(ids.index(rows[0]))
            chi_z.append(z)
            chi_poly.append(1.0 if x.solver == EULER else 1.0 - z / 2.0)
    layout = dict(
        routing_node=node,
        routing_node_slot=slot,
        routing_ion=ion,
        routing_half_step_s=np.asarray(half, dtype=float),
        routing_segment_nodes=segment_nodes,
        routing_segment_inlets=segment_inlets,
        routing_segment_flowing=flowing,
        routing_event_nodes=event_nodes_,
        routing_event_inlets=event_inlets,
        routing_event_kept_pL=kept,
        routing_event_general=general,
        routing_event_wash=washed,
        routing_event_wash_fraction=wash_fraction,
        routing_event_wash_inlet=wash_inlet,
        routing_event_wash_sink=wash_sink,
        routing_event_touch=touch,
        routing_pairs=pairs,
        routing_chi_slot=np.asarray(chi_slot, dtype=np.int64),
        routing_chi_far=np.asarray(chi_far, dtype=np.int64),
        routing_chi_row=np.asarray(chi_row, dtype=np.int64),
        routing_chi_z=np.asarray(chi_z, dtype=float),
        routing_chi_poly=np.asarray(chi_poly, dtype=float),
    )
    sizes = dict(
        species=s,
        extracellular_slot=o,
        routing_collector=c,
        routing_sink=k,
        routing_inlet=i,
        routing_schedule=1,
    )
    state = {
        name: np.zeros(
            [sizes[axis] for axis in axes], dtype=np.int64 if name in INTEGER_FIELDS else float
        )
        for name, axes in STATE_AXES.items()
    }
    return state, layout


def wash_forms(event, kind):
    """{node: (fraction, inlet, sink)} of the event's wash-form exchanges: a node whose only
    portions are one to a sink and one from an inlet, each declared by the same fraction."""
    touching = {}
    for portion in event.portions:
        for end in (portion.source, portion.destination):
            if kind[end] == "node":
                touching.setdefault(end, []).append(portion)
    forms = {}
    for node, portions in touching.items():
        if len(portions) != 2:
            continue
        out = [p for p in portions if p.source == node and kind[p.destination] == "sink"]
        into = [p for p in portions if p.destination == node and kind[p.source] == "inlet"]
        if (
            len(out) == 1
            and len(into) == 1
            and out[0].fraction is not None
            and out[0].fraction == into[0].fraction
        ):
            forms[node] = (out[0].fraction, into[0].source, out[0].destination)
    return forms


# ------------------------------------------------------------------ the kernels


def barrier(values, *, xp):
    """jax.lax.optimization_barrier on the device, the identity on the host: the router's parts
    are fused apart from their neighbours, so a world's other programs keep their bits."""
    return jax.lax.optimization_barrier(values) if xp is jnp else values


def wash_terms(n, volume, fraction, buffer_mM, ion, temperature, *, xp):
    """One wash of liquid holding n ([species, node], fmol) in `volume` ([1, node], pL), at
    `fraction` ([1, node]), with buffer concentrations `buffer_mM` ([species, node]); an ion's
    (`ion`, [species, 1]) buffer is the node's own concentration. Returns (sample, supply, change,
    F_sample, F_buffer, H_mix), each [species, node]; the free energies and H_mix are zero for
    ions."""
    f = fraction
    c = n / volume
    neutral = ~ion
    c_n = xp.where(neutral, c, 1.0)
    cb = xp.where(neutral, buffer_mM, 1.0)
    sample = f * n
    supply = xp.where(neutral, f * volume * cb, sample)
    change = xp.where(neutral, supply - sample, 0.0)
    rt = 1e-3 * R * temperature
    f_sample = xp.where(
        neutral, rt * sample * (xp.log(xp.where(c_n == 0, 1.0, c_n)) - 1.0), 0.0
    )
    f_buffer = xp.where(
        neutral, rt * f * volume * cb * (xp.log(xp.where(cb == 0, 1.0, cb)) - 1.0), 0.0
    )
    mixed = (1.0 - f) * c_n + f * cb
    scale = xp.where(mixed == 0, 1.0, mixed)
    kept = ideal_mixing.phi(f * (c_n - cb) / scale, c_n / scale, xp=xp)
    added = ideal_mixing.phi((1.0 - f) * (cb - c_n) / scale, cb / scale, xp=xp)
    heat = xp.where(neutral, rt * volume * mixed * ((1.0 - f) * kept + f * added), 0.0)
    return sample, supply, change, f_sample, f_buffer, heat


def event_heat(heat, *, xp):
    """P8's seam (module docstring): the booked heat of an event's mixing, [node] or [collector]."""
    return heat


def flow_heat(heat, *, xp):
    """P8's seam (module docstring): the booked heat of a half-step's mixing."""
    return heat


def portion_heat(volume, conc, neutral, rt, *, xp):
    """The mixing heat of portions mixed at once at each holder, in phi form (never a remainder):
    H = RT sum_s c'_s sum_k v_k phi(c_k,s / c'_s), with c' their mix.

    volume [M, P] (pL, >= 0) and conc [S, M, P] (mM) for each holder's portions. Each phi argument
    is formed without cancellation: against the holder's largest portion, d_k = c_k - c_ref, the
    mix c' = c_ref + sum_k w_k d_k with w the volume fractions, and e_k = (d_k - sum w d) / c'. One
    portion, or portions of one composition, mix with exactly 0. Returns (heat [M], each portion's
    term [M, P]), pJ, the ions left out."""
    present = volume > 0
    total = entity_sum(volume, axis=1, xp=xp)
    weight = volume / xp.where(total > 0, total, 1.0)[:, None]
    conc = xp.where(present[None], conc, 1.0)
    reference = xp.argmax(volume, axis=1)
    c_ref = xp.take_along_axis(conc, reference[None, :, None], axis=2)
    delta = xp.where(present[None], conc - c_ref, 0.0)
    mean = entity_sum(weight[None] * delta, axis=2, xp=xp)
    mixed = c_ref[..., 0] + mean
    e = (delta - mean[..., None]) / mixed[..., None]
    phi = ideal_mixing.phi(e, conc / mixed[..., None], xp=xp)
    on = present[None] & neutral[:, None, None]
    term = xp.where(on, volume[None] * mixed[..., None] * phi, 0.0)
    per_portion = rt * species_sum(term, xp=xp)
    return entity_sum(per_portion, axis=1, xp=xp), per_portion


def free_energy(amount, volume, neutral, rt, *, xp):
    """@3's chemical F(n, V) = 1e-3 RT n (ln(n/V) - 1) of a liquid, summed over neutral species,
    0 at zero volume (n ln n -> 0): amount [S, H], volume [H] -> [H] (rt is 1e-3 RT)."""
    held = (volume > 0)[None, :] & (amount > 0) & neutral[:, None]
    c = xp.where(held, amount / xp.where(volume > 0, volume, 1.0)[None, :], 1.0)
    return rt * species_sum(xp.where(held, amount * (xp.log(c) - 1.0), 0.0), xp=xp)


class Routed(NamedTuple):
    """One routed exchange (route): the node change and every record's part, the nodes on their
    routed index."""

    change: object  # [S, R]
    removed: object  # [S, R] into records (collectors and sinks)
    supplied: object  # [S, R] from inlets
    carried_out: object  # [S, R]
    carried_in: object  # [S, R]
    removed_energy: object  # [R]
    supplied_energy: object  # [R]
    magnitude: object  # [R]
    node_heat: object  # [R]
    collector: object  # [S, C] its new amounts
    collector_volume: object  # [C]
    collector_in: object  # [S, C] what arrived
    collector_volume_in: object  # [C]
    collector_heat: object  # [C]
    collector_resident: object  # [C]
    collector_arriving: object  # [C]
    collector_energy_in: object  # [C]
    collector_magnitude: object  # [C]
    sink_in: object  # [S, K]
    sink_volume_in: object  # [K]
    sink_energy_in: object  # [K]
    inlet_out: object  # [S, I]
    inlet_volume_out: object  # [I]
    inlet_energy_out: object  # [I]


def route(n, volume, c_in, nc, vc, node_part, inlet_part, kept, neutral, rt, *, xp):
    """One routed exchange from the state just before it (the note's §2, "the step as portions"):
    a portion event's general portions, or a flow's half-step.

    n [S, R] the routed nodes' amounts, volume [R]; c_in [S, I] the inlets' concentrations; nc
    [S, C] and vc [C] the collectors' amounts and volumes; node_part [D, R] the fraction of each
    node's liquid that ends in each destination (nodes, collectors, sinks; a node's own entry is
    not read); inlet_part [D, I] the volume of each inlet's liquid that ends in each destination;
    kept [R] each node's kept volume, or None for the remainder V - the volumes moved in. Each
    moved amount is one expression used at both of its ends (D266), and only neutral rows move."""
    r, c = n.shape[1], nc.shape[1]
    d = node_part.shape[0]
    own = xp.arange(d)[:, None] == xp.arange(r)[None, :]
    fraction = xp.where(own, 0.0, node_part)
    move = neutral[:, None, None]
    m = xp.where(move, fraction[None] * n[:, None, :], 0.0)
    a = xp.where(move, inlet_part[None] * c_in[:, None, :], 0.0)
    carried_out = entity_sum(m[:, :r, :], axis=1, xp=xp)
    carried_in = entity_sum(m[:, :r, :], axis=2, xp=xp)
    removed = entity_sum(m[:, r:, :], axis=1, xp=xp)
    supplied = entity_sum(a[:, :r, :], axis=2, xp=xp)
    change = (carried_in + supplied) - (carried_out + removed)
    c_node = n / volume[None, :]
    g_node = xp.where(neutral[:, None], xp.log(xp.where(neutral[:, None], c_node, 1.0)) - 1.0, 0.0)
    g_in = xp.where(neutral[:, None], xp.log(c_in) - 1.0, 0.0)
    a_energy = a * g_in[:, None, :]
    removed_energy = rt * species_sum(removed * g_node, xp=xp)
    supplied_energy = rt * species_sum(entity_sum(a_energy[:, :r, :], axis=2, xp=xp), xp=xp)
    portion_volume = fraction * volume[None, :]
    collector_in = entity_sum(m[:, r : r + c, :], axis=2, xp=xp) + entity_sum(
        a[:, r : r + c, :], axis=2, xp=xp
    )
    collector_volume_in = entity_sum(portion_volume[r : r + c], axis=1, xp=xp) + entity_sum(
        inlet_part[r : r + c], axis=1, xp=xp
    )
    collector_energy_in = rt * species_sum(
        entity_sum(m[:, r : r + c, :] * g_node[:, None, :], axis=2, xp=xp)
        + entity_sum(a_energy[:, r : r + c, :], axis=2, xp=xp),
        xp=xp,
    )
    sink_in = entity_sum(m[:, r + c :, :], axis=2, xp=xp)
    sink_volume_in = entity_sum(portion_volume[r + c :], axis=1, xp=xp)
    sink_energy_in = rt * species_sum(
        entity_sum(m[:, r + c :, :] * g_node[:, None, :], axis=2, xp=xp), xp=xp
    )
    inlet_out = entity_sum(a, axis=1, xp=xp)
    inlet_volume_out = entity_sum(inlet_part, axis=0, xp=xp)
    inlet_energy_out = rt * species_sum(entity_sum(a_energy, axis=1, xp=xp), xp=xp)
    # The mixing at each node and collector: its kept or resident liquid, then every node's and
    # every inlet's portion into it.
    moved_in = entity_sum(portion_volume[:r], axis=1, xp=xp) + entity_sum(
        inlet_part[:r], axis=1, xp=xp
    )
    node_kept = volume - moved_in if kept is None else kept
    first_volume = xp.concatenate([node_kept, vc])
    resident = xp.where(neutral[:, None], nc / xp.where(vc > 0, vc, 1.0)[None, :], 1.0)
    first_conc = xp.concatenate([c_node, resident], axis=1)
    holders = r + c
    volumes = xp.concatenate(
        [first_volume[:, None], portion_volume[:holders], inlet_part[:holders]], axis=1
    )
    conc = xp.concatenate(
        [
            first_conc[:, :, None],
            xp.broadcast_to(c_node[:, None, :], (n.shape[0], holders, r)),
            xp.broadcast_to(c_in[:, None, :], (n.shape[0], holders, c_in.shape[1])),
        ],
        axis=2,
    )
    heat, terms = portion_heat(volumes, conc, neutral, rt, xp=xp)
    collector = nc + collector_in
    collector_volume = vc + collector_volume_in
    # Magnitudes of the energy bookings: each portion's F and heat, and the stored levels.
    node_magnitude = (
        xp.abs(removed_energy)
        + xp.abs(supplied_energy)
        + heat[:r]
        + rt * species_sum(xp.abs(n * g_node), xp=xp)
    )
    collector_magnitude = (
        xp.abs(collector_energy_in)
        + heat[r:]
        + xp.abs(free_energy(collector, collector_volume, neutral, rt, xp=xp))
    )
    return Routed(
        change=change,
        removed=removed,
        supplied=supplied,
        carried_out=carried_out,
        carried_in=carried_in,
        removed_energy=removed_energy,
        supplied_energy=supplied_energy,
        magnitude=node_magnitude,
        node_heat=heat[:r],
        collector=collector,
        collector_volume=collector_volume,
        collector_in=collector_in,
        collector_volume_in=collector_volume_in,
        collector_heat=heat[r:],
        collector_resident=terms[r:, 0],
        collector_arriving=entity_sum(terms[r:, 1:], axis=1, xp=xp),
        collector_energy_in=collector_energy_in,
        collector_magnitude=collector_magnitude,
        sink_in=sink_in,
        sink_volume_in=sink_volume_in,
        sink_energy_in=sink_energy_in,
        inlet_out=inlet_out,
        inlet_volume_out=inlet_volume_out,
        inlet_energy_out=inlet_energy_out,
    )


def label_report(state, control, p, rows, node_part, inlet_part, active, *, xp):
    """FR-57 (docs/LIQUID_ROUTING_DESIGN.md §3.5): the label owner's report of one routed exchange
    (an event's general portions, or a flow's half-step) for the labelled rows, a LiquidExchange
    [m, outside node]: removed, into sinks; supplied, from inlets; carried, node to node, (amount,
    source, destination); and collected, into collectors, its source -1 for an inlet's liquid.
    Each portion is the step's own expression (route's, D266), recomputed from barriered copies
    of its inputs, so that the physical computation keeps its fusions and bits; zero where
    `active` is False. carried is () without node-to-node links and collected () without
    collectors (static)."""
    slots = p.routing_node_slot
    n, c_in = barrier((_amounts(state, p)[rows][:, slots], control.routing_inlet_mM[rows]), xp=xp)
    node_part, inlet_part = barrier((node_part, inlet_part), xp=xp)
    r, c = n.shape[1], state.routing_collector_fmol.shape[1]
    own = xp.arange(node_part.shape[0])[:, None] == xp.arange(r)[None, :]
    fraction = xp.where(own, 0.0, node_part)
    move = (~p.routing_ion[rows] & active)[:, None, None]  # Only neutral rows move.
    m = xp.where(move, fraction[None] * n[:, None, :], 0.0)  # [m, destination, node]
    a = xp.where(move, inlet_part[None] * c_in[:, None, :], 0.0)  # [m, destination, inlet]
    removed = _full(entity_sum(m[:, r + c :, :], axis=1, xp=xp), p, xp=xp)
    supplied = _full(entity_sum(a[:, :r, :], axis=2, xp=xp), p, xp=xp)
    rows_ = m.shape[0]
    carried = ()
    if p.routing_pairs.shape[0]:  # Static: node-to-node links. Entity d r + j: node j to d.
        carried = (xp.reshape(m[:, :r, :], (rows_, r * r)), xp.tile(slots, r), xp.repeat(slots, r))
    collected = ()
    if c:  # Static: collectors. Entities k r + j (node j to k), then the inlets' k i + l.
        i = a.shape[2]
        k = xp.arange(c, dtype=slots.dtype)
        collected = (
            xp.concatenate(
                [
                    xp.reshape(m[:, r : r + c, :], (rows_, c * r)),
                    xp.reshape(a[:, r : r + c, :], (rows_, c * i)),
                ],
                axis=1,
            ),
            xp.concatenate([xp.tile(slots, c), xp.full(c * i, -1, dtype=slots.dtype)]),
            xp.concatenate([xp.repeat(k, r), xp.repeat(k, i)]),
        )
    return LiquidExchange(removed, supplied, carried, collected)


def quiet_report(p, rows, *, xp):
    """The report of a part that moves nothing (no event or no flow declared): zeros, which the
    owner reads as the wash's, keeping every share and record bit for bit."""
    zero = xp.zeros((rows.shape[0], p.routing_node.shape[0]))
    return LiquidExchange(zero, zero)


def event_report(state, new, control, p, rows, *, xp):
    """The label owner's report of the event due at the step start (FR-57): at its wash-form
    exchanges the wash's own report, this step's level records at the nodes exchanged (bit for bit
    the retired wash's, as its apply_events reported them; D437), and at its general portions
    label_report's."""
    applied = state.routing_events_applied[0]
    due = control.routing_events_due[0] == applied + 1
    index = xp.clip(applied, 0, p.routing_event_touch.shape[0] - 1)
    zero = xp.zeros((rows.shape[0], p.routing_node.shape[0]))
    removed = supplied = zero
    carried = collected = ()
    if p.routing_event_wash.shape[0]:  # Static: an event has a wash-form exchange.
        now = (p.routing_event_wash[index] & due)[None, :]
        removed = xp.where(now, new.routing_last_removed_fmol[rows], 0.0)
        supplied = xp.where(now, new.routing_last_supplied_fmol[rows], 0.0)
    if p.routing_event_general.shape[0]:  # Static: an event has a general portion.
        active = p.routing_event_general[index] & due
        general = label_report(
            state,
            control,
            p,
            rows,
            p.routing_event_nodes[index],
            p.routing_event_inlets[index],
            active,
            xp=xp,
        )
        if p.routing_event_wash.shape[0]:  # A node is exchanged in one form or the other.
            removed, supplied = removed + general.removed, supplied + general.supplied
        else:
            removed, supplied = general.removed, general.supplied
        carried, collected = general.carried, general.collected
    return LiquidExchange(removed, supplied, carried, collected)


def half_step_report(state, control, p, rows, *, xp):
    """The label owner's report of a half-step of the flow segment in force (FR-57): label_report
    at the segment's propagator, from the half-step's start; zeros where no rate is above 0."""
    segment = control.routing_segment[0].astype(np.int64)
    return label_report(
        barrier(state, xp=xp),
        control,
        p,
        rows,
        p.routing_segment_nodes[segment],
        p.routing_segment_inlets[segment],
        p.routing_segment_flowing[segment],
        xp=xp,
    )


def _full(values, p, *, xp):
    """[S, outside] from [S, routed node] values (0 at every other slot)."""
    s, o = values.shape[0], p.routing_node.shape[0]
    return scatter_add(xp.zeros((s, o)), (slice(None), p.routing_node_slot), values, xp=xp)


def _full_nodes(values, p, *, xp):
    """[outside] from [routed node] values (0 at every other slot)."""
    return scatter_add(xp.zeros(p.routing_node.shape[0]), (p.routing_node_slot,), values, xp=xp)


def _amounts(state, p):
    return p.extracellular_amount_reference + state.extracellular_amount_increment


def ion_drift(state, p, *, xp):
    """[pair] whether each node-to-node link's two ends hold equal ion concentrations, within
    ION_ULPS ulps of the larger (the note's §3.3, the run-time guard)."""
    n = _amounts(state, p)
    a, b = p.routing_pairs[:, 0], p.routing_pairs[:, 1]
    ca = n[:, a] / p.extracellular_volume[a][None, :]
    cb = n[:, b] / p.extracellular_volume[b][None, :]
    ion = p.routing_ion[:, None]
    close = xp.abs(ca - cb) <= ION_ULPS * float(np.finfo(float).eps) * xp.maximum(
        xp.abs(ca), xp.abs(cb)
    )
    return xp.all(xp.where(ion, close, True), axis=0)


def chi_values(state, p, *, xp):
    """[faced] chi across each exchanged faced node's face (the note's §4.1): the scheme's transfer
    over a step, |c1 - c2| / (1/V1 + 1/V2) × z × its factor, over the lower well's amount."""
    n = _amounts(state, p)
    slot, far, row = p.routing_chi_slot, p.routing_chi_far, p.routing_chi_row
    a, b = n[row, slot], n[row, far]
    va, vb = p.extracellular_volume[slot], p.extracellular_volume[far]
    ca, cb = a / va, b / vb
    moved = xp.abs(ca - cb) / (1.0 / va + 1.0 / vb) * p.routing_chi_z * p.routing_chi_poly
    return moved / xp.where(ca < cb, a, b)


def _wash_form(start, new, control, p, due, index, *, xp):
    """The wash-form exchanges of the event being applied, by the wash's kernel in apply_events'
    order and expressions (as the retired wash's apply_events had them; D437), its records under
    the router's names."""
    node = p.routing_event_wash[index] & due
    on = node[None, :]
    n = _amounts(start, p)
    volume = xp.where(node, p.extracellular_volume, 1.0)[None, :]
    buffer = xp.take(control.routing_inlet_mM, p.routing_event_wash_inlet[index], axis=1)
    sample, supply, change, f_sample, f_buffer, heat = wash_terms(
        xp.where(on, n, 1.0),
        volume,
        xp.where(node, p.routing_event_wash_fraction[index], 1.0)[None, :],
        xp.where(on, buffer, 1.0),
        p.routing_ion[:, None],
        p.temperature,
        xp=xp,
    )
    after = n + change
    heat_node = species_sum(xp.where(on, heat, 0.0), xp=xp)
    sample_energy = species_sum(xp.where(on, f_sample, 0.0), xp=xp)
    buffer_energy = species_sum(xp.where(on, f_buffer, 0.0), xp=xp)
    exchanged = on & ~p.routing_ion[:, None]
    stored = xp.abs(p.extracellular_amount_reference) + xp.abs(n) + xp.abs(supply)
    level = xp.abs(xp.log(xp.where(exchanged & (after > 0), after, 1.0) / volume)) + 1.0
    rt = 1e-3 * R * p.temperature
    terms = (
        xp.abs(f_sample) + xp.abs(f_buffer) + heat + xp.where(exchanged, rt * stored * level, 0.0)
    )
    magnitude = species_sum(xp.where(on, terms, 0.0), xp=xp)
    allowed_empty = getattr(p, "empty_outside_rows", False)
    checks = dict(
        amount=xp.all(
            xp.where(
                on,
                xp.isfinite(after) & ((after > 0) | (allowed_empty & (after == 0))),
                True,
            )
        ),
        heat=xp.all(xp.isfinite(heat_node) & (heat_node >= 0))
        & xp.all(xp.isfinite(sample_energy) & xp.isfinite(buffer_energy)),
    )
    booked = event_heat(heat_node, xp=xp)

    def add(field, term, mask):
        return xp.where(mask, getattr(start, field) + term, getattr(start, field))

    ion = p.routing_ion[:, None]
    # An ion's supplied record is its removed record (D266), one value behind a barrier: one
    # expression is not enough, since XLA may compute it once per consumer, and contract the
    # product into the sum in one copy only (the wash's retirement found the 3/7 world's chloride
    # records 2^-25 fmol apart in the router's program, and its outside ledger refused the step).
    collected = barrier(add("routing_removed_fmol", sample, on), xp=xp)
    last_sample = xp.where(on, sample, start.routing_last_removed_fmol)
    drawn = xp.where(node, p.routing_event_wash_fraction[index] * p.extracellular_volume, 0.0)
    sink, inlet = p.routing_event_wash_sink[index], p.routing_event_wash_inlet[index]
    s = sample.shape[0]
    sinks = start.routing_sink_fmol.shape[1]
    inlets = start.routing_inlet_supplied_fmol.shape[1]
    updated = new._replace(
        extracellular_amount_increment=add("extracellular_amount_increment", change, on),
        routing_removed_fmol=collected,
        routing_supplied_fmol=xp.where(ion, collected, add("routing_supplied_fmol", supply, on)),
        routing_removed_free_energy_pJ=add("routing_removed_free_energy_pJ", sample_energy, node),
        routing_supplied_free_energy_pJ=add("routing_supplied_free_energy_pJ", buffer_energy, node),
        routing_mixing_heat_pJ=add("routing_mixing_heat_pJ", booked, node),
        routing_last_mixing_heat_pJ=xp.where(node, booked, start.routing_last_mixing_heat_pJ),
        routing_last_removed_fmol=last_sample,
        routing_last_supplied_fmol=xp.where(
            ion, last_sample, xp.where(on, supply, start.routing_last_supplied_fmol)
        ),
        routing_energy_magnitude_pJ=add("routing_energy_magnitude_pJ", magnitude, node),
        routing_sink_fmol=new.routing_sink_fmol
        + scatter_add(
            xp.zeros((s, sinks)), (slice(None), sink), xp.where(exchanged, sample, 0.0), xp=xp
        ),
        routing_sink_volume_pL=new.routing_sink_volume_pL
        + scatter_add(xp.zeros(sinks), (sink,), drawn, xp=xp),
        routing_sink_free_energy_pJ=new.routing_sink_free_energy_pJ
        + scatter_add(xp.zeros(sinks), (sink,), xp.where(node, sample_energy, 0.0), xp=xp),
        routing_inlet_supplied_fmol=new.routing_inlet_supplied_fmol
        + scatter_add(
            xp.zeros((s, inlets)), (slice(None), inlet), xp.where(exchanged, supply, 0.0), xp=xp
        ),
        routing_inlet_volume_pL=new.routing_inlet_volume_pL
        + scatter_add(xp.zeros(inlets), (inlet,), drawn, xp=xp),
        routing_inlet_free_energy_pJ=new.routing_inlet_free_energy_pJ
        + scatter_add(xp.zeros(inlets), (inlet,), xp.where(node, buffer_energy, 0.0), xp=xp),
    )
    return updated, checks


def _routed_state(start, new, routed, p, active, booked, *, xp, last):
    """new with a routed exchange's terms added where `active` (route's Routed; booked: the
    booked heats (node [R], collector [C], resident [C], arriving [C])). last: an event's, which
    also sets the latest-event level records at the nodes and collectors it reached."""
    node_heat, collector_heat, resident, arriving = booked
    on = p.routing_node[None, :]

    def add(field, values, mask):
        return xp.where(mask, getattr(new, field) + values, getattr(new, field))

    full = lambda values: _full(values, p, xp=xp)  # noqa: E731
    nodes = lambda values: _full_nodes(values, p, xp=xp)  # noqa: E731
    collector_volume = routed.collector_volume
    stored = free_energy(
        routed.collector, collector_volume, ~p.routing_ion, 1e-3 * R * p.temperature, xp=xp
    )
    fields = dict(
        extracellular_amount_increment=add(
            "extracellular_amount_increment", full(routed.change), on & active
        ),
        routing_removed_fmol=add("routing_removed_fmol", full(routed.removed), on & active),
        routing_supplied_fmol=add("routing_supplied_fmol", full(routed.supplied), on & active),
        routing_carried_out_fmol=add(
            "routing_carried_out_fmol", full(routed.carried_out), on & active
        ),
        routing_carried_in_fmol=add(
            "routing_carried_in_fmol", full(routed.carried_in), on & active
        ),
        routing_mixing_heat_pJ=add(
            "routing_mixing_heat_pJ", nodes(node_heat), p.routing_node & active
        ),
        routing_removed_free_energy_pJ=add(
            "routing_removed_free_energy_pJ", nodes(routed.removed_energy), p.routing_node & active
        ),
        routing_supplied_free_energy_pJ=add(
            "routing_supplied_free_energy_pJ",
            nodes(routed.supplied_energy),
            p.routing_node & active,
        ),
        routing_energy_magnitude_pJ=add(
            "routing_energy_magnitude_pJ", nodes(routed.magnitude), p.routing_node & active
        ),
        routing_collector_fmol=xp.where(active, routed.collector, new.routing_collector_fmol),
        routing_collector_volume_pL=xp.where(
            active, collector_volume, new.routing_collector_volume_pL
        ),
        routing_collector_free_energy_pJ=xp.where(
            active, stored, new.routing_collector_free_energy_pJ
        ),
        routing_collector_mixing_heat_pJ=add(
            "routing_collector_mixing_heat_pJ", collector_heat, active
        ),
        routing_collector_delivered_free_energy_pJ=add(
            "routing_collector_delivered_free_energy_pJ", routed.collector_energy_in, active
        ),
        routing_collector_energy_magnitude_pJ=add(
            "routing_collector_energy_magnitude_pJ", routed.collector_magnitude, active
        ),
        routing_sink_fmol=add("routing_sink_fmol", routed.sink_in, active),
        routing_sink_volume_pL=add("routing_sink_volume_pL", routed.sink_volume_in, active),
        routing_sink_free_energy_pJ=add(
            "routing_sink_free_energy_pJ", routed.sink_energy_in, active
        ),
        routing_inlet_supplied_fmol=add("routing_inlet_supplied_fmol", routed.inlet_out, active),
        routing_inlet_volume_pL=add("routing_inlet_volume_pL", routed.inlet_volume_out, active),
        routing_inlet_free_energy_pJ=add(
            "routing_inlet_free_energy_pJ", routed.inlet_energy_out, active
        ),
    )
    if last is not None:
        touched, reached = (
            last  # [outside] the nodes the event touched; [C] the collectors reached.
        )
        at = touched & active
        fields.update(
            routing_last_removed_fmol=xp.where(
                at[None, :], full(routed.removed), new.routing_last_removed_fmol
            ),
            routing_last_supplied_fmol=xp.where(
                at[None, :], full(routed.supplied), new.routing_last_supplied_fmol
            ),
            routing_last_mixing_heat_pJ=xp.where(
                at, nodes(node_heat), new.routing_last_mixing_heat_pJ
            ),
            routing_collector_last_fmol=xp.where(
                (reached & active)[None, :], routed.collector_in, new.routing_collector_last_fmol
            ),
            routing_collector_last_volume_pL=xp.where(
                reached & active, routed.collector_volume_in, new.routing_collector_last_volume_pL
            ),
            routing_collector_last_loss_pJ=xp.where(
                reached & active, collector_heat, new.routing_collector_last_loss_pJ
            ),
            routing_collector_last_resident_pJ=xp.where(
                reached & active, resident, new.routing_collector_last_resident_pJ
            ),
            routing_collector_last_arriving_pJ=xp.where(
                reached & active, arriving, new.routing_collector_last_arriving_pJ
            ),
        )
    return new._replace(**fields)


def _routed_checks(start, routed, p, active, *, xp):
    """A routed exchange's run-time checks: every routed amount positive and finite after it, every
    record's amount finite and not negative, every heat finite and not negative."""
    active = xp.asarray(active)
    after = _amounts(start, p)[:, p.routing_node_slot] + routed.change
    heats = (routed.node_heat, routed.collector_heat)
    amount = xp.all(xp.isfinite(after) & (after > 0)) & xp.all(
        xp.isfinite(routed.collector) & (routed.collector >= 0)
    )
    heat = xp.all(xp.asarray([xp.all(xp.isfinite(h) & (h >= 0)) for h in heats]))
    return dict(amount=~active | amount, heat=~active | heat)


def apply_events(state, control, p, *, xp):
    """(state after the event due at the step start, its validity, its checks by name). Nothing due:
    the start state, bit for bit (the wash's selection)."""
    applied = state.routing_events_applied[0]
    count = control.routing_events_due[0]
    due = count == applied + 1
    index = xp.clip(applied, 0, p.routing_event_touch.shape[0] - 1)  # The event to apply.
    checks = dict(stale=due | (count == applied))
    new = state
    if p.routing_event_wash.shape[0]:  # Static: an event has a wash-form exchange.
        new, found = _wash_form(state, new, control, p, due, index, xp=xp)
        checks.update({f"wash {k}": v for k, v in found.items()})
    if p.routing_event_general.shape[0]:  # Static: an event has a general portion.
        active = p.routing_event_general[index] & due
        slots = p.routing_node_slot
        rt = 1e-3 * R * p.temperature
        routed = route(
            _amounts(state, p)[:, slots],
            p.extracellular_volume[slots],
            control.routing_inlet_mM,
            state.routing_collector_fmol,
            state.routing_collector_volume_pL,
            p.routing_event_nodes[index],
            p.routing_event_inlets[index],
            p.routing_event_kept_pL[index],
            ~p.routing_ion,
            rt,
            xp=xp,
        )
        booked = tuple(
            event_heat(h, xp=xp)
            for h in (
                routed.node_heat,
                routed.collector_heat,
                routed.collector_resident,
                routed.collector_arriving,
            )
        )
        reached = routed.collector_volume_in > 0
        touched = p.routing_event_touch[index]  # The general portions' nodes: a wash-form
        if p.routing_event_wash.shape[0]:  # exchange keeps the latest records it set.
            touched = touched & ~p.routing_event_wash[index]
        new = _routed_state(state, new, routed, p, active, booked, xp=xp, last=(touched, reached))
        checks.update(_routed_checks(state, routed, p, active, xp=xp))
    if p.routing_chi_slot.shape[0]:  # Static: Q7's check (the default heat at a faced node).
        touched = p.routing_event_touch[index][p.routing_chi_slot] & due
        checks["chi"] = xp.all(xp.where(touched, chi_values(new, p, xp=xp) <= CHI_MAX, True))
    if p.routing_pairs.shape[0]:  # Static: node-to-node links.
        checks["ions"] = xp.all(ion_drift(new, p, xp=xp))
    new = new._replace(
        routing_events_applied=xp.where(due, applied + 1, applied)[None].astype(
            state.routing_events_applied.dtype
        )
    )
    selected = type(state)(*(xp.where(due, a, b) for a, b in zip(new, state, strict=True)))
    valid = None
    for value in checks.values():
        valid = value if valid is None else valid & value
    return selected, valid, checks


def apply_half_step(state, h, control, p, *, xp):
    """(state after a half-step of h of the flow segment in force, its validity, its checks by
    name), each side of it held apart (barrier). A segment with no rate above 0: the start state,
    bit for bit."""
    start = barrier(state, xp=xp)
    segment = control.routing_segment[0].astype(np.int64)
    slots = p.routing_node_slot
    rt = 1e-3 * R * p.temperature
    routed = route(
        _amounts(start, p)[:, slots],
        p.extracellular_volume[slots],
        control.routing_inlet_mM,
        start.routing_collector_fmol,
        start.routing_collector_volume_pL,
        p.routing_segment_nodes[segment],
        p.routing_segment_inlets[segment],
        None,
        ~p.routing_ion,
        rt,
        xp=xp,
    )
    booked = tuple(
        flow_heat(heat, xp=xp)
        for heat in (
            routed.node_heat,
            routed.collector_heat,
            routed.collector_resident,
            routed.collector_arriving,
        )
    )
    flowing = p.routing_segment_flowing[segment]
    new = _routed_state(start, start, routed, p, True, booked, xp=xp, last=None)
    half = p.routing_half_step_s
    checks = dict(step=xp.abs(h - half) <= STEP_RTOL * half)
    checks.update(_routed_checks(start, routed, p, True, xp=xp))
    if p.routing_pairs.shape[0]:  # Static: node-to-node links.
        checks["ions"] = xp.all(ion_drift(new, p, xp=xp))
    selected = type(state)(*(xp.where(flowing, a, b) for a, b in zip(new, start, strict=True)))
    valid = None
    for value in checks.values():
        valid = value if valid is None else valid & value
    return barrier(selected, xp=xp), valid, checks


def own_valid(state, p, *, xp):
    """Its records: finite; amounts, volumes and heats not negative; the node records zero at every
    slot it does not route; the counter not negative."""
    on = p.routing_node
    valid = xp.all(state.routing_events_applied >= 0)
    for name in NODE_RECORDS:
        value = getattr(state, name)
        valid &= xp.all(xp.isfinite(value) & (value >= 0))
        valid &= xp.all(xp.where(on[None, :], True, value == 0))
    for name in (
        "routing_mixing_heat_pJ",
        "routing_last_mixing_heat_pJ",
        "routing_energy_magnitude_pJ",
        "routing_removed_free_energy_pJ",
        "routing_supplied_free_energy_pJ",
    ):
        value = getattr(state, name)
        valid &= xp.all(xp.isfinite(value)) & xp.all(xp.where(on, True, value == 0))
    for name in (
        "routing_mixing_heat_pJ",
        "routing_last_mixing_heat_pJ",
        "routing_energy_magnitude_pJ",
    ):
        valid &= xp.all(getattr(state, name) >= 0)
    for name in (
        "routing_collector_fmol",
        "routing_collector_volume_pL",
        "routing_collector_mixing_heat_pJ",
        "routing_collector_energy_magnitude_pJ",
        "routing_collector_last_fmol",
        "routing_collector_last_volume_pL",
        "routing_collector_last_loss_pJ",
        "routing_collector_last_resident_pJ",
        "routing_collector_last_arriving_pJ",
        "routing_sink_fmol",
        "routing_sink_volume_pL",
        "routing_inlet_supplied_fmol",
        "routing_inlet_volume_pL",
    ):
        value = getattr(state, name)
        valid &= xp.all(xp.isfinite(value) & (value >= 0))
    for name in (
        "routing_collector_free_energy_pJ",
        "routing_collector_delivered_free_energy_pJ",
        "routing_sink_free_energy_pJ",
        "routing_inlet_free_energy_pJ",
    ):
        valid &= xp.all(xp.isfinite(getattr(state, name)))
    return valid


def node_out(row, p, *, xp):
    """[species, outside] each node's removed + carried out - supplied - carried in (D150's sign),
    the carried terms only where node-to-node links exist (static)."""
    out = row.routing_removed_fmol - row.routing_supplied_fmol
    if p.routing_pairs.shape[0]:
        out = out + (row.routing_carried_out_fmol - row.routing_carried_in_fmol)
    return xp.where(p.routing_node[None, :], out, 0.0)


def _collectors(row):
    return row.routing_collector_volume_pL.shape[-1] > 0


# ------------------------------------------------------------------ run-time refusals' names


def _host(tree):
    return type(tree)(*(np.asarray(v) for v in tree))


def refusal_condition(state, control, p, dt):
    """(name, details) of the router's condition that refuses a step on the state it receives, or
    None (host side, NumPy; site_occupancy.refusal_condition's precedent): the event part's, then
    the first half-step's. A refusal it does not name is another operator's or the inner step's."""
    state, control, p = _host(state), _host(control), _host(p)
    if p.routing_event_touch.shape[0]:
        after, _, checks = apply_events(state, control, p, xp=np)
        applied = int(state.routing_events_applied[0])
        if not checks["stale"]:
            due = float(control.routing_events_due[0])
            return STALE, f"{due:g} events due against {applied} applied"
        if "chi" in checks and not checks["chi"]:
            chi = chi_values(after, p, xp=np)
            k = int(np.argmax(chi))
            return EVENT_DOMAIN, (
                f"chi = {float(chi[k])!r} across the face at outside slot "
                f"{int(p.routing_chi_slot[k])}, above {CHI_MAX}, with kh = "
                f"{float(p.routing_chi_z[k])!r}"
            )
        for key, name in (
            ("wash amount", AMOUNT),
            ("amount", AMOUNT),
            ("wash heat", HEAT_FLOOR),
            ("heat", HEAT_FLOOR),
            ("ions", ION_DRIFT),
        ):
            if key in checks and not checks[key]:
                return name, f"at the event applied after {applied} (the event part)"
        state = after
    if p.routing_segment_nodes.shape[0]:
        _, _, checks = apply_half_step(state, 0.5 * dt, control, p, xp=np)
        if not checks["step"]:
            return (
                STEP,
                f"a half-step of {0.5 * dt!r} s against the bound "
                f"{float(p.routing_half_step_s)!r} s",
            )
        for key, name in (("amount", AMOUNT), ("heat", HEAT_FLOOR), ("ions", ION_DRIFT)):
            if key in checks and not checks[key]:
                return name, "at the first half-step"
    return None


# ------------------------------------------------------------------ the operator


def _own_entry(spec):
    """The router's (declaration, program) in a composite definition."""
    from cells.definitions import pump_composite_spec as composite_spec

    (found,) = [(d, s) for op, d, s in composite_spec.entries(spec) if op.LAW_ID == LAW_ID]
    return found


class LiquidRouting(Operator):
    LAW_ID = LAW_ID
    STEP_ID = "exact_flow_propagator_half_steps@1"
    EVENT = True
    SPLIT = True
    # FR-57: its events and half-steps report the liquid they move to a label owner, a
    # LiquidExchange read by the exact map (contract.label_event, label_half_step).
    LABEL_EVENT = EXCHANGED
    LABEL_HALF_STEP = EXCHANGED
    RK4 = "split"  # Its flows are a split part, kept split: no coupled mode (the note's §6).
    # FR-43 part 3: a conversion at a flow's nodes (its rows change by inlets and records), each of
    # those rows claimed alone (sole_rows), so the registry's rule refuses every other writer there.
    ROW_MOVES = "conversion"
    STATE_AXES = STATE_AXES
    STATE_DTYPES = {k: np.int64 for k in INTEGER_FIELDS}
    LAYOUT_FIELDS = LAYOUT_FIELDS
    CONTROL_FIELDS = CONTROL_FIELDS
    EXPERIMENT_KEYS = (INLETS_KEY, FLOWS_KEY, EVENTS_KEY)
    # Door S: its nodes' declared volumes, anchors and outside mask, read as the physical ones,
    # fixed reads scoped to its nodes (and the far nodes of their faces), declared as the wash's
    # (at its event); its split part reads the same declared values, and a fixed read refuses every
    # changer of the field on those slots whatever its stage.
    CONFLICTS_VIEW = ("extracellular_volume", "extracellular_amount_reference", "outside_active")
    SCOPED_READS = {name: Read("fixed", "event", scoped=True) for name in CONFLICTS_VIEW}
    ENTITY_WRITES = {
        "extracellular_amount_increment": (
            "routing_removed_fmol",
            "routing_supplied_fmol",
            "routing_carried_out_fmol",
            "routing_carried_in_fmol",
        ),
    }
    IDENTITY_ROLE = "user"  # Species registry (D176): it routes species others declare.
    LEDGERS = LEDGERS
    LEDGER_DIAGNOSTICS = LEDGER_DIAGNOSTICS
    LEDGER_MESSAGE = LEDGER_MESSAGE
    VIEW_LAYERS = ({"id": "routing", "label": "Liquid routing", "representation": "prescribed"},)
    UNITS = {"routing_events_applied": "1"}
    RECORD_KINDS = {**dict.fromkeys(STATE_AXES, "cumulative"), **dict.fromkeys(LEVELS, "level")}
    ORIENTATION = {
        "routing_removed_fmol": {
            "from": "node",
            "to": "exterior",
            "says": "liquid of the node's that reached a record (a sink or a collector), out of "
            "the "
            "world, counted at the node it left first",
        },
        "routing_supplied_fmol": {
            "from": "exterior",
            "to": "node",
            "says": "inlet liquid that the node received, into the world",
        },
        "routing_carried_out_fmol": {
            "from": "node",
            "to": "exterior",
            "says": "liquid of the node's that reached another routed node",
        },
        "routing_carried_in_fmol": {
            "from": "exterior",
            "to": "node",
            "says": "liquid from another routed node that the node received",
        },
        "routing_sink_fmol": {
            "from": "holders",
            "to": "record",
            "says": "the portions the sink took from the routed nodes",
        },
        "routing_inlet_supplied_fmol": {
            "from": "inlet",
            "to": "holders",
            "says": "what the inlet supplied to the routed nodes and collectors",
        },
    }

    def view_sets(self, spec, declaration):
        """The run view's sets of its own axes: inlets, sinks, collectors and its one event list."""
        d = declaration
        return {
            "routing_inlet": {
                "id": "routing_inlet",
                "ids": tuple(d.inlets),
                "holds": "inlet",
                "roles": {
                    "inlet": "the declared liquid, beyond the world",
                    "holders": "the routed nodes and collectors it feeds",
                },
            },
            "routing_sink": {
                "id": "routing_sink",
                "ids": tuple(d.sinks),
                "holds": "sink",
                "roles": {
                    "holders": "the routed nodes it takes portions from",
                    "record": "the sink, a record beyond the world",
                },
            },
            "routing_collector": {
                "id": "routing_collector",
                "ids": tuple(d.collectors),
                "holds": "collector",
            },
            "routing_schedule": {
                "id": "routing_schedule",
                "ids": ("events",),
                "holds": "event list",
            },
        }

    def view_events(self, spec, declaration, schedule):
        """Each portion of each event, at its destination and from its source."""
        layer = self.VIEW_LAYERS[0]["id"]
        kind = holder_kinds(declaration)
        sets = dict(
            node="outside",
            inlet="routing_inlet",
            sink="routing_sink",
            collector="routing_collector",
        )
        events = []
        for event in schedule.events:
            for p in event.portions:
                amount = (
                    f"fraction {p.fraction!r}" if p.fraction is not None else f"{p.volume_pL!r} pL"
                )
                events.append(
                    dict(
                        time=float(event.time),
                        kind="portion",
                        layer=layer,
                        at={sets[kind[p.destination]]: p.destination},
                        label=f"portion {p.source} -> {p.destination}: {amount}",
                        **{"from": {sets[kind[p.source]]: p.source}},
                    )
                )
        return tuple(sorted(events, key=lambda e: (e["time"], e["label"])))

    # ------------------------------------------------------------ definition

    def parse(self, raw, base, inner_model):
        return parse_declaration(raw, base)

    def to_dict(self, declaration, base):
        return declaration_to_dict(declaration)

    def parse_schedule(self, raw, base, declaration):
        return parse_program(raw, base, declaration)

    def schedule_to_dict(self, schedule, base, declaration):
        return program_to_dict(schedule)

    def schedule_times(self, schedule):
        times = {e.time for e in schedule.events}
        times |= {t for _, _, changes in schedule.flows for t, _ in changes if t > 0}
        times |= {t for _, _, changes in schedule.inlets for t, _ in changes if t > 0}
        return tuple(sorted(times))

    def value_at(self, schedule, time):
        """(events due, the flow segment in force, the inlets' values in force), hashable."""
        due = bisect_right([e.time for e in schedule.events], time)
        starts = flow_times(schedule)
        segment = max(bisect_right(starts, time) - 1, 0)
        values = tuple(
            (inlet, species, in_force(changes, time)) for inlet, species, changes in schedule.inlets
        )
        return (due, segment, values)

    def control_values(self, spec, declaration, schedule, records, indices, times):
        ids = list(spec.model.species_ids)
        inlets = {name: j for j, name in enumerate(declaration.inlets)}
        due = np.zeros((len(records), 1))
        segment = np.zeros((len(records), 1))
        conc = np.ones((len(records), len(ids), len(inlets)))
        for k, (count, g, values) in enumerate(records):
            due[k, 0], segment[k, 0] = count, g
            for inlet, species, value in values:
                conc[k, ids.index(species), inlets[inlet]] = value
        return due[indices], segment[indices], conc[indices]

    def check_definition(self, spec, declaration, schedule, model):
        check_definition(spec, declaration, schedule)

    def bind_check_steps(self, spec, declaration, schedule, model):
        dt = spec.execution.dt
        idle = not (schedule.events or schedule.flows)

        def check(steps):
            if idle:
                return
            steps = np.asarray(steps, dtype=float)
            off = np.flatnonzero(np.abs(steps - dt) > STEP_RTOL * dt)
            if off.size:
                raise refusal(
                    CLOCK,
                    f"the clock takes a step of {float(steps[off[0]])!r} s against dt = {dt!r} s; "
                    "the router's exact step is bound for steps of dt (an end time off the grid, "
                    "fine windows or a schedule change off the grid make another), version 1",
                )

        return check

    def check_steps(self, spec, declaration, schedule, steps, controls, model):
        self.bind_check_steps(spec, declaration, schedule, model)(steps)

    def read_slots(self, spec, declaration):
        """Door S: its routed nodes and the far nodes of their faces (Q7's check reads both)."""
        outside = [c.id for c in spec.model.extracellular]
        slots = {outside.index(n) for n in declaration.nodes}
        for n in declaration.nodes:
            for face in faces_at(spec, n):
                slots.add(outside.index(face.receiver if face.sender == n else face.sender))
        return dict.fromkeys(self.SCOPED_READS, tuple(sorted(slots)))

    def written_rows(self, spec, declaration):
        """FR-43 part 3: every neutral species at every node a flow touches."""
        _, program = _own_entry(spec)
        return written_rows(spec, declaration, program)

    def sole_rows(self, spec, declaration):
        """Each row of written_rows, claimed alone. The reason holds the refusal's name, so the
        registry's message names it whichever guard of its rows raises (check_row_writers)."""
        reason = (
            f"which the router claims alone ({LAW_ID}: {FLOW_WRITER}: a flow's exact step is its "
            "network's linear system, and another writer's half-steps beside it are unmeasured, "
            "version 1)"
        )
        return tuple((s, node, reason) for s, node in self.written_rows(spec, declaration))

    def batch_signature(self, declaration):
        """Every batch is refused, a batch of one world included: execution/batch.py's parse_batch
        reads the first world's signature too, so batch execution and vector windows of any size
        reach this refusal."""
        raise refusal(
            OPTION,
            f"a batch of worlds (batch execution or vector windows) is refused beside {LAW_ID}: "
            "its "
            "propagators and events are bound per world (version 1, D327)",
        )

    def working_size(self, spec):
        declaration, _ = _own_entry(spec)
        d = declaration
        s = len(spec.model.species_ids)
        r, c, k, i = len(d.nodes), len(d.collectors), len(d.sinks), len(d.inlets)
        return 8 * 8 * s * (r + c + k) * (1 + r + i)

    def summary(self, spec, declaration, schedule, history):
        outside = [c.id for c in spec.model.extracellular]
        ids = list(spec.model.species_ids)

        def last(name):
            return np.asarray(getattr(history, name))[-1]

        nodes = {}
        for n in declaration.nodes:
            j = outside.index(n)
            nodes[n] = dict(
                removed_fmol=dict(
                    zip(ids, last("routing_removed_fmol")[:, j].tolist(), strict=True)
                ),
                supplied_fmol=dict(
                    zip(ids, last("routing_supplied_fmol")[:, j].tolist(), strict=True)
                ),
                mixing_heat_pJ=float(last("routing_mixing_heat_pJ")[j]),
            )
        collectors = {
            name: dict(
                amount_fmol=dict(
                    zip(ids, last("routing_collector_fmol")[:, k].tolist(), strict=True)
                ),
                volume_pL=float(last("routing_collector_volume_pL")[k]),
                free_energy_pJ=float(last("routing_collector_free_energy_pJ")[k]),
                mixing_heat_pJ=float(last("routing_collector_mixing_heat_pJ")[k]),
            )
            for k, name in enumerate(declaration.collectors)
        }
        return {
            "liquid_routing_law": LAW_ID,
            "liquid_routing_declaration": declaration_to_dict(declaration),
            "liquid_routing_events_applied": int(last("routing_events_applied")[0]),
            "liquid_routing_nodes": nodes,
            "liquid_routing_collectors": collectors,
            "liquid_routing_step": self.STEP_ID,
            "liquid_routing_propagator": (
                "scipy.linalg.expm on the host, once per flow segment, at dt / 2 "
                "(numerics/liquid_propagator.py)"
            ),
        }

    # ------------------------------------------------------------ binding

    def initial_values(self, spec, declaration, schedule, inner_state, inner_layout):
        refuse_attached(spec)
        return bind(spec, declaration, schedule)

    # ------------------------------------------------------------ step parts

    def statically_idle(self, p):
        return p.routing_event_touch.shape[0] == 0 and p.routing_segment_nodes.shape[0] == 0

    def event(self, state, control, p, *, xp, labels=None):
        """labels (FR-57): the labelled rows, given beside a label owner; the call then returns
        its report too (event_report), its state and validity bit for bit the unlabelled call's."""
        if p.routing_event_touch.shape[0] == 0:  # Static: no event declared.
            return (
                (state, None) if labels is None else (state, None, quiet_report(p, labels, xp=xp))
            )
        new, valid, _ = apply_events(state, control, p, xp=xp)
        if labels is None:
            return new, valid
        return new, valid, event_report(state, new, control, p, labels, xp=xp)

    def half_step(self, state, h, control, p, *, xp, labels=None):
        """labels (FR-57): the label owner's argument, (rows, arrival); the call then returns its
        report too (half_step_report). Its liquid's arrivals take no window's label: an inlet's
        joins the base (D327)."""
        if p.routing_segment_nodes.shape[0] == 0:  # Static: no flow declared.
            if labels is None:
                return state, None
            return state, None, quiet_report(p, labels[0], xp=xp)
        new, valid, _ = apply_half_step(state, h, control, p, xp=xp)
        if labels is None:
            return new, valid
        return new, valid, half_step_report(state, control, p, labels[0], xp=xp)

    def label_collectors(self, declaration):
        return tuple(declaration.collectors)

    def control_valid(self, control, p, *, xp):
        c = control.routing_inlet_mM
        partial = (
            p.routing_event_general.shape[0] == 0 and p.routing_segment_nodes.shape[0] == 0
        )
        valid = xp.all(
            xp.isfinite(c) & ((c > 0) | (partial & ~p.routing_ion[:, None] & (c == 0)))
        )
        valid &= xp.all(xp.isfinite(control.routing_events_due) & (control.routing_events_due >= 0))
        segments = p.routing_segment_nodes.shape[0]
        g = control.routing_segment
        return valid & xp.all((g >= 0) & (g < max(segments, 1)))

    def rate_checks(self, state, control, p, valid, *, xp):
        return valid & own_valid(state, p, xp=xp)

    def domain_valid(self, state, p, valid, *, xp):
        own = own_valid(state, p, xp=xp)
        return own if valid is None else valid & own

    # ------------------------------------------------------------ ledgers

    def ledger_terms(self, result, row, p, *, xp):
        """@3's outside and total ledgers gain each node's out - in (node_out); its energy ledger
        gains, over the nodes, H - (F_supplied - F_removed), and over the collectors H_c + F_c -
        F_delivered (static: only with collectors)."""
        out = node_out(row, p, xp=xp)
        if OUTSIDE_PAIR_KEY in result:
            add_outside_term(result, out, xp=xp)
        else:
            result["outside"] = result["outside"] + out
        add_total_term(result, out, xp=xp)
        exchanged = row.routing_supplied_free_energy_pJ - row.routing_removed_free_energy_pJ
        result["energy"] = result["energy"] + entity_sum(
            row.routing_mixing_heat_pJ - exchanged, axis=None, xp=xp
        )
        if _collectors(row):
            pooled = (
                row.routing_collector_mixing_heat_pJ
                + row.routing_collector_free_energy_pJ
                - row.routing_collector_delivered_free_energy_pJ
            )
            result["energy"] = result["energy"] + entity_sum(pooled, axis=None, xp=xp)
        return result, self.own_ledgers(row, p, xp=xp)

    def magnitude_terms(self, magnitudes, row, p, *, xp):
        """The moved neutral amounts in the material ledgers' magnitudes (an ion's terms cancel
        exactly), and the energy bookings' magnitudes in the energy ledger's."""
        on = p.routing_node[None, :] & ~p.routing_ion[:, None]
        moved = xp.where(on, row.routing_removed_fmol + row.routing_supplied_fmol, 0.0)
        if p.routing_pairs.shape[0]:
            moved = moved + xp.where(
                on, row.routing_carried_out_fmol + row.routing_carried_in_fmol, 0.0
            )
        magnitudes[1] = magnitudes[1] + moved
        magnitudes[2] = magnitudes[2] + entity_sum(moved, axis=1, xp=xp)
        energy = entity_sum(row.routing_energy_magnitude_pJ, axis=None, xp=xp)
        if _collectors(row):
            energy = energy + entity_sum(
                row.routing_collector_energy_magnitude_pJ, axis=None, xp=xp
            )
        magnitudes[6] = energy if magnitudes[6] is None else magnitudes[6] + energy
        return magnitudes

    def own_ledgers(self, row, p, *, xp):
        """routing_material [species]: its booked node terms, its records and its inlets, zero to
        rounding; routing_volume: its records' volume less its inlets'; routing_ions [species,
        outside]: each ion's removed less its supplied, zero bit for bit."""
        neutral = ~p.routing_ion[:, None]
        on = p.routing_node[None, :]
        booked = (
            row.routing_supplied_fmol
            + row.routing_carried_in_fmol
            - row.routing_removed_fmol
            - row.routing_carried_out_fmol
        )
        material = (
            entity_sum(xp.where(on & neutral, booked, 0.0), axis=1, xp=xp)
            + entity_sum(row.routing_collector_fmol, axis=1, xp=xp)
            + entity_sum(row.routing_sink_fmol, axis=1, xp=xp)
            - entity_sum(row.routing_inlet_supplied_fmol, axis=1, xp=xp)
        )
        volume = (
            entity_sum(row.routing_collector_volume_pL, axis=None, xp=xp)
            + entity_sum(row.routing_sink_volume_pL, axis=None, xp=xp)
            - entity_sum(row.routing_inlet_volume_pL, axis=None, xp=xp)
        )
        # The retired wash's own expression (its own ledger; D437): exactly zero, since an ion's
        # supplied record is its removed record (D266), and the same array at a wash-form exchange.
        ion = p.routing_ion[:, None]
        ions = xp.where(ion, row.routing_removed_fmol - row.routing_supplied_fmol, 0.0)
        return dict(routing_material=material, routing_volume=volume, routing_ions=ions)

    def own_magnitudes(self, row, p, *, xp):
        neutral = ~p.routing_ion[:, None]
        on = p.routing_node[None, :]
        moved = (
            row.routing_supplied_fmol
            + row.routing_carried_in_fmol
            + row.routing_removed_fmol
            + row.routing_carried_out_fmol
        )
        material = (
            entity_sum(xp.where(on & neutral, moved, 0.0), axis=1, xp=xp)
            + entity_sum(row.routing_collector_fmol, axis=1, xp=xp)
            + entity_sum(row.routing_sink_fmol, axis=1, xp=xp)
            + entity_sum(row.routing_inlet_supplied_fmol, axis=1, xp=xp)
        )
        volume = (
            entity_sum(row.routing_collector_volume_pL, axis=None, xp=xp)
            + entity_sum(row.routing_sink_volume_pL, axis=None, xp=xp)
            + entity_sum(row.routing_inlet_volume_pL, axis=None, xp=xp)
        )
        ion = p.routing_ion[:, None]
        ions = xp.where(ion, row.routing_removed_fmol + row.routing_supplied_fmol, 0.0)
        return (material, volume, ions)

    def own_bounds(self, magnitudes, steps):
        rounding = first.LEDGER_STEP_ROUNDING * np.finfo(float).eps * steps
        material, volume, ions = magnitudes
        return (
            FLOOR_FMOL + rounding * material,
            FLOOR_PL + rounding * volume,
            FLOOR_FMOL + rounding * ions,
        )
