"""cells.model.resolved_pump_tissue@3: cells.model.resolved_pump_tissue@2 with voltage-gated channel populations.

A channel population (definitions/surface_pump_v3_spec.py) is one more membrane process
at its patch: the constant-field flux of its law's ion with permeability
P * abundance * opening(gates) * availability, the shared-gate population
equations of cells.model.resolved_tissue@8 (surface_kinetic.readouts). It moves
material from the cell to the patch's outside node, charging both capacitor
components, and has its own per-species transfer and dissipation ledgers. The
field law, factored solver, junction gate, both pumps and every @2 check are
those of models/surface_pump_v2.py; each rate below is @2's sequence of
operations with the channel terms appended, so with no channels this identity
reproduces cells.model.resolved_pump_tissue@2. Accepted rows are checked on the host
(check_values) or, in vectorized worlds and projective bursts, on the device
(device_checks): the same tests with the same bounds.

Time integration. RK4 (reference runs) integrates the gate equations with every
other rate. The IMEX steps keep the split of @1 and @2: face electromigration
implicit, every other rate explicit at stage potentials, now including the
channel currents at stage gates. Gates are not advanced by the tableau: at each
stage they are the exponential update (numerics/exponential_gates.py) from the
step start to the stage time, from the start and stage membrane voltages. A
stage's voltage depends only on earlier stages' currents, so no iteration is
needed. Gates stay in [0, 1] at any step, and ARS(2,2,2) remains second order
(Euler first order); stiff NaV m gates relax to their quasi-steady values
instead of making the step unstable. The channel currents themselves stay
explicit, so their stiffness depends on how far the channels are open: an
IMEX step refuses itself (no repair) when dt times the membrane relaxation
rate at its actual openings (membrane_rate) exceeds the family's explicit
bound at any explicit stage. The step size the openings admit is therefore a
property of the run, not of the definition: window currents admit
millisecond steps, a fully open NaV1.2 population of 2.5e-7 m/s needs about
0.37 ms.

Extra membrane processes (opt-in hook for composing models; none by default).
readouts, explicit_rates and imex_step take an optional membrane_process,
called as membrane_process(ci, co, volume, voltage, xp=xp) with the patch's cell
and outside concentrations [species, membrane] (mM), its cell's volume
[membrane] (pL, the layout's) and its membrane voltage [membrane] (V). It
returns a MembraneProcess: outward flux [species, membrane] (fmol/s), heat
[membrane] (pJ/s) and a validity flag. The flux is added to the explicit
membrane terms at every explicit stage (and to readouts, so rhs and the field's
charge rates see it); its heat enters readouts' dissipation. imex_step then also
returns the step's applied transfer (the tableau's explicit weights, the exact
amount change) and its heat, booked as dt (q_start + q_end) / 2 from the start
state and the end state at its last-stage potentials, so a process whose heat
is nonnegative never books a negative increment. The composing model owns those
ledgers. The explicit-stage refusal (membrane_rate) does not include the
process: it must add no membrane conductance the family's bound does not cover
(an electroneutral process adds none). With no process the code is unchanged.
"""

import re
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import is_dataclass, make_dataclass, replace
from functools import cache, cached_property, partial
from types import MappingProxyType, SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions.specs import ConfigError
from cells.definitions.surface_pump_v3_spec import (
    BLOCK_READER,
    EXACT_FREE_ENERGY_HEAT,
    GATED_CODES,
    INITIALLY_EMPTY_KEY,
    LAW_CODES,
    MODEL_ID,
    NAV1P2_LAW_ID,
    ONE_WAY_ENTITIES,
    ONE_WAY_RECORDS_KEY,
    SERIES_GATE_LAW_ID,
    TRAPEZOID_JUNCTION_HEAT,
    Control,
    channel_blocks,
    channel_factors,
    channel_laws,
    channel_shifts,
    exact_patch_picks,  # FR-59's landing 1.
    initially_empty_to_dict,
    law_codes,
    one_way_pairs,
    projection,
    shifted_readers,
)
from cells.definitions.surface_pump_v3_spec import (
    NONNEGATIVE_NAK_LAW_ID as NONNEGATIVE_NAK_LAW_ID,
)
from cells.execution.errors import NumericalError
from cells.laws.channels import open_channel_block as block_law
from cells.laws.channels import sodium_channels, voltage_gates
from cells.laws.channels import voltage_shift as vshift
from cells.laws.electrochemistry import CHARGE_PER_FMOL, MOL_PER_FMOL, F, R, bernoulli
from cells.laws.junctions import junction_gate
from cells.laws.junctions import junction_series_gates as series_gates
from cells.laws.junctions.selective import selective_flux, selective_one_way
from cells.laws.pumps import calcium_atpase
from cells.laws.pumps import kinetic_pump as pump
from cells.laws.pumps import kinetic_pump_binding as pumps
from cells.laws.pumps import nak_atp_mass_action_nonnegative as nak_nonnegative
from cells.laws.reactions import rapid_binding as binding_law
from cells.laws.routes import constant_field_permeation as material_law
from cells.laws.routes import logmean_electrodiffusion_forms as forms_law
from cells.laws.routes import passive_permeation as exact_kernel
from cells.laws.routes import patch_electrodiffusion as constant_field_route
from cells.models import inner_laws
from cells.models import surface_kinetic as kinetic
from cells.models import surface_pump as first
from cells.models import surface_pump_v2 as second
from cells.models import surface_tissue as tissue
from cells.numerics import exponential_gates as gates
from cells.numerics import one_way_split
from cells.numerics import surface_field as field
from cells.numerics import surface_imex as imex
from cells.numerics import surface_transport as surface
from cells.numerics.compensated_sum import (
    OUTSIDE_PAIR_KEY,
    add_outside_term,
    add_total_pair,
    add_total_vector,
    finalize_outside,
    finalize_total,
)
from cells.numerics.extracellular_field import scatter
from cells.numerics.fixed_step import rk4_checked_step
from cells.numerics.species_sums import entity_sum, species_sum
from cells.registry import kind_registry
from cells.registry import laws as law_registry

OBSERVER_ID = kinetic.OBSERVER_ID
OBSERVATION_SAMPLING = kinetic.OBSERVATION_SAMPLING
STAGE_DOMAIN_ID = kinetic.STAGE_DOMAIN_ID
BATCH_CAPACITIES = (*tissue.BATCH_CAPACITIES, "channel_capacity")
STATE_AXES = second.STATE_AXES | {
    "channel_transferred": ["species", "channel_slot"],
    "channel_dissipated_energy_pJ": ["species", "channel_slot"],
}
STATE_TYPE = NamedTuple("SurfacePumpChannelState", [(k, object) for k in STATE_AXES])
# junction_heat_trapezoid: one element with the cells.heat.trapezoid_nonnegative@1 junction-heat
# booking, none by default, so the step's branch is static (shape, not value). Every
# @3 layout carries it (empty by default); the state layout (STATE_TYPE) is unchanged,
# and @3 checkpoints from source before this field do not load (snapshots already
# refuse a source change).
# N2 (D235) adds no layout field: its static switch is its tableau's operator time, a vector
# (implicit_conductances), so every other world's layout is today's.
CHANNEL_LAYOUT_FIELDS = (
    "channel_laws",
    "channel_relative_permeability",
    "channel_gate_active",
    "junction_heat_trapezoid",
)
LAYOUT_TYPE = NamedTuple(
    "SurfacePumpChannelLayout",
    [
        (k, object)
        for k in (
            *(k for k in second.LAYOUT_TYPE._fields if k != "channel_species"),
            *CHANNEL_LAYOUT_FIELDS,
        )
    ],
)
FLOOR_LAYOUT_TYPE = NamedTuple(  # Declared field solver surface_field.FLOOR_SOLVER_ID.
    "SurfacePumpChannelFloorLayout",
    [
        (k, object)
        for k in (
            *(k for k in second.FLOOR_LAYOUT_TYPE._fields if k != "channel_species"),
            *CHANNEL_LAYOUT_FIELDS,
        )
    ],
)
SPARSE_LAYOUT_TYPE = NamedTuple(  # Declared field solver surface_field.SPARSE_SOLVER_ID.
    "SurfacePumpChannelSparseLayout",
    [
        (k, object)
        for k in (
            *(k for k in second.SPARSE_LAYOUT_TYPE._fields if k != "channel_species"),
            *CHANNEL_LAYOUT_FIELDS,
        )
    ],
)
# The forms faces (cells.route.logmean_electrodiffusion_forms@1; MITOCHONDRIA_DESIGN's face note, its build
# plan's item 1): their own entity set, with their own state and layout fields, present only in a
# structure that declares forms faces (InnerStructure.forms_faces, _kind_types), so no other
# world's types, layouts or programs carry anything of them (D148 case 2). A mover is a row moving
# as itself or a binder's form (laws/routes/logmean_electrodiffusion_forms.Movers).
FORMS_STATE_AXES = {
    "forms_face_transferred": ["face_mover", "forms_face_slot"],  # Per mover, sender -> receiver.
    "forms_face_dissipated_energy_pJ": ["forms_face_slot"],
}
FORMS_LAYOUT_FIELDS = (
    "forms_face_active",  # [forms face]
    "forms_face_sender",  # [forms face] outside node
    "forms_face_receiver",  # [forms face] outside node
    "forms_face_factor",  # [mover, forms face] D A / L (m^3/s)
    "forms_face_valence",  # [mover, 1]
    "forms_face_stoichiometry",  # [mover, species]
    "forms_face_row",  # [mover] the species row a row mover reads (-1 for a binder form)
    "forms_face_binder",  # [mover] a binder form's binder in the general closure (-1 for a row)
    "forms_face_form",  # [mover] a binder form's index among its binder's forms (-1 for a row)
    "forms_face_form_movers",  # [form mover] the binder forms' movers; its size is static
    "forms_face_incidence",  # [floating component, forms face] (field.bind's face_incidence's form)
)
# FR-51 (D327): a blocked population's layout, present only where some population declares a block
# (InnerStructure.blocked_channels, _kind_types), so no other world's types, layouts or programs
# carry anything of it (D148). [mode, channel] and [channel] fields, M modes. A population without
# a block in a blocked world, and every padding slot, carries one mode with w = 1, K(0) = 1,
# steepness 0 and c_B = 0, so u = 1.0 exactly; a population's unused mode slots carry w = 0.
BLOCK_LAYOUT_FIELDS = (
    "channel_block_weight",  # [mode, channel] w_k (dimensionless)
    "channel_block_k0_mM",  # [mode, channel] K_k(0) (mM)
    "channel_block_steepness",  # [mode, channel] s sgn(z_B) m_k (dimensionless; a_k = this F/RT)
    "channel_block_concentration_mM",  # [channel] c_B (mM)
)
# FR-64 (D356, D361): the shifted readers' layout, present only where the structure declares a
# shift (InnerStructure.shifted_readers, _kind_types), so no other world's types, layouts or
# programs carry anything of it (D148). [reader, channel]: the reader axis is the structure's gate
# rows, then one row for the block, the last. A reader that is not shifted carries SHIFT_PADDING,
# which keeps every intermediate finite, and each kind's mask selects V there. FR-51's
# channel_block_reversal and channel_block_ion are the block row of channel_shift_reversal and
# channel_shift_row since FR-64.
SHIFT_LAYOUT_FIELDS = (
    "channel_shift_reversal",  # [reader, channel] True where the reader reads V - E of its row
    "channel_shift_ph",  # [reader, channel] True where it reads V - sigma (pH - pH_ref)
    "channel_shift_row",  # [reader, channel] the species row read: the ion, or the proton row
    "channel_shift_outside",  # [reader, channel] True where the pH is the patch's outside node's
    "channel_shift_V_per_ph",  # [reader, channel] sigma (V per pH unit)
    "channel_shift_reference_ph",  # [reader, channel] pH_ref
    "channel_shift_ph_low",  # [reader, channel] the window's low pH
    "channel_shift_ph_high",  # [reader, channel] its high pH
)
SHIFT_PADDING = MappingProxyType(
    dict(
        reversal=False, ph=False, row=0, outside=False, V_per_ph=0.0, reference_ph=7.0,
        ph_low=0.0, ph_high=14.0,
    )
)  # fmt: skip
# A factor's feedback (docs/CALCIUM_STORE_AND_CHANNELS_DESIGN.md §6.5): the loops' layout, present
# only where a routed slot closes a loop on its own gate (InnerStructure.loops, _kind_types), so no
# other world's types, layouts or programs carry anything of it. [P] and [M] are the read pairs and
# the moved rows that `loops` names, each once and in order (loop_positions).
LOOP_LAYOUT_FIELDS = (
    "loop_pair_row",  # [P] the species row that the pair's source reads
    "loop_pair_node",  # [P] the node it reads it at (cells, then outside nodes)
    "loop_flux_row",  # [M] the species row that the routed slot moves
    "loop_flux_end_a",  # [M] the two nodes it moves it between
    "loop_flux_end_b",
)
UNBLOCKED_FRACTION = "channel_unblocked_fraction"  # FR-51's readout column, only where declared.
UNBLOCKED_FRACTION_NOTE = (
    "the unblocked fraction u of each channel population at the row's read state: (sum_k w_k "
    "K_k/(c_B + K_k)) / (sum_k w_k) at the voltage its declared shift gives the block (the row's "
    "patch voltage V, or V less its voltage_shift.block, FR-64), which multiplies its flux "
    "(FR-51, cells.channel_block.open_channel_block_weighted_modes@1); 1 for a population "
    "without a block. Recorded only where a population declares a block. It is separate from "
    "channel_availability and channel_effective_availability, which carry the controls and the "
    "routing door's factors"
)
BLOCK_STRUCTURE_REFUSAL = (
    f"{block_law.LAW_ID} runs in @3 through its structure's implementation (registry.get_model), "
    "which holds the blocked populations' layout; a path without that structure would drop the "
    "block, so it refuses it"
)
SHIFT_STRUCTURE_REFUSAL = (
    "voltage_shift runs in @3 through its structure's implementation (registry.get_model), which "
    "holds the shifted readers; a path without that structure would drop the shift, so it refuses "
    "it (FR-64)"
)
# FR-64 beside X2 (D327; the lead's ruling of 27 November): execution.energy_check is attached after
# the definition's checks have run (energy_check_spec.parse_definition), so the binding refuses it,
# by name, before any step, as FR-45's site sets do (site_occupancy.check_set_composition).
SHIFT_X2_REFUSAL = (
    "execution.energy_check (X2, D224) is refused beside a declared voltage shift until a world "
    "qualifies the pair (FR-64, D327)"
)
FORMS_STRUCTURE_REFUSAL = (
    f"{forms_law.LAW_ID} runs in @3 through its structure's implementation (registry.get_model), "
    "which holds the forms faces' own entity set; a path without that structure would drop them, "
    "so it refuses them (version 1)"
)
FORMS_PROJECTIVE_REFUSAL = (
    f"{forms_law.LAW_ID} runs on the fine engine in version 1: execution.projective's settling "
    "test reads no forms face"
)
# FR-50 phase 2 (D327; fr50-one-way-records-v1 §3): @3's own one-way records, on a compact pair axis
# (one pair per declared entity and species, InnerStructure.one_way_records' order), present only
# where the model key one_way_records is declared (_kind_types), so no other world's types,
# layouts or programs carry anything of them (D148). Each pair's forward and backward records are
# cumulative, in fmol of its row, in its net record's orientation (ONE_WAY_NETS: outward for a
# patch's own routes and a channel population, sender to receiver for a junction and a face); its
# gap is the running maximum of each step's relative gap (numerics/one_way_split.py). The layout
# holds each pair's entity slot and species row; the entity kind is the structure's, static.
ONE_WAY_PAIR_AXIS = "one_way_pair"
ONE_WAY_STATE_AXES = {
    "one_way_forward_fmol": [ONE_WAY_PAIR_AXIS],
    "one_way_backward_fmol": [ONE_WAY_PAIR_AXIS],
    "one_way_gap_relative": [ONE_WAY_PAIR_AXIS],
}
ONE_WAY_LAYOUT_FIELDS = (
    "one_way_entity",  # [pair] the entity's slot (membrane, edge, face or channel slot)
    "one_way_row",  # [pair] the recorded species row
)
ONE_WAY_NETS = MappingProxyType(
    {
        "channel": "channel_transferred",
        "face": "face_transferred",
        "junction": "junction_transferred",
        "membrane": "membrane_transferred",
    }
)
ONE_WAY_STRUCTURE_REFUSAL = (
    f"{ONE_WAY_RECORDS_KEY} runs in @3 through its structure's implementation "
    "(registry.get_model), which holds the record pairs' fields; a path without that structure "
    "would drop them, so it refuses them (FR-50, version 1)"
)
ONE_WAY_PROJECTIVE_REFUSAL = (
    "one_way records run on the fine engine in version 1: a projective jump extrapolates each "
    "record and the running maximum of its gap, which then are no step rule's (FR-50; fails "
    "closed)"
)
# FR-59's landing 1 (seam D's branch X, D430; docs/EMPTY_POOL_TRANSPORT_DESIGN.md §5.2 and §15):
# where the structure picks cells.heat.exact_free_energy_heat@1 for @3's membranes, channels or
# pumps (exact_patches), a mover that reverses within a step and whose exact share falls below its
# floor books the trapezoid of its own powers at the step's two ends instead (the lead's ruling
# L1 (c)). This level records, per patch, the sum over the steps of each such booking less its
# share. It is never hidden: where every mover books exactly, the energy ledger's residual equals
# its sum to rounding. Present only where the booking is picked (_kind_types), so no other world's
# types, layouts or programs carry it (D148).
EXACT_EXCESS = "exact_heat_excess_pJ"
# The cumulative sum, per patch, of each step's exact shares' floor terms on the patch's movers
# (pJ; S_K of the identity's rounding bound, exact_identity_bound): the reviewer's B_K = 2.5 eps
# (K M_K + S_K), the lead's ruling of 29 November 2026. A restart and the device's row checks each
# see one row, so the sum rides in the state.
EXACT_TERMS = "exact_heat_terms_pJ"
EXACT_STATE_AXES = {EXACT_EXCESS: ["membrane_slot"], EXACT_TERMS: ["membrane_slot"]}
# The identity's ledger, present where the booking is picked: the energy ledger less the recorded
# excess. In an exact-alone world (InnerStructure.exact_alone) it is held to exact_identity_bound;
# in a mixed world, to today's energy bound. Today's energy bound is then no verdict on the raw
# ledger, which counts an honest booking difference as error (the lead's ruling (iii)).
EXACT_LEDGER = "exact_energy"
EXACT_DIAGNOSTIC = "exact_energy_balance_error_pJ"
EXACT_N2_REFUSAL = (
    f"{EXACT_FREE_ENERGY_HEAT} on @3's membranes, channels or pumps runs on the plain IMEX "
    "tableaux in version 1, not under N2's implicit conductances (FR-59)"
)
EXACT_STRUCTURE_REFUSAL = (
    f"{EXACT_FREE_ENERGY_HEAT} on @3's membranes, channels or pumps runs in @3 through its "
    "structure's implementation (registry.get_model), which holds its recorded excess; a path "
    "without that structure would book the tableau and drop the excess, so it refuses it (FR-59; "
    "fails closed)"
)
# FR-59's landing 2 (docs/EMPTY_POOL_TRANSPORT_DESIGN.md §5.1, §8): boolean masks on the layout
# marking listed initially_empty rows ([species, cell_slot] and [species, extracellular_slot]).
# Present ONLY when structure.initially_empty is non-empty, so every other world's types, layouts
# and programs stay unchanged (D148).
EMPTY_LAYOUT_FIELDS = ("empty_cell_rows", "empty_outside_rows")
EMPTY_STRUCTURE_REFUSAL = (
    "initially_empty rows run in @3 through its structure's implementation (registry.get_model), "
    "which carries the closed-domain masks and step rule (FR-59 landing 2; fails closed)"
)
NONNEGATIVE_PUMP_STRUCTURE_REFUSAL = (
    f"{nak_nonnegative.LAW_ID} runs in @3 through its structure's implementation "
    "(registry.get_model), which dispatches its closed-domain kernel (FR-59 landing 2; fails closed)"
)
EMPTY_RK4_REFUSAL = (
    "initially_empty requires an IMEX solver (ARS(2,2,2) or IMEX Euler), not rk4 (FR-59 landing 2)"
)
EMPTY_N2_REFUSAL = (
    "initially_empty runs on the plain IMEX tableaux in version 1, not under N2's implicit "
    "conductances (FR-59 landing 2)"
)
EMPTY_PROJECTIVE_REFUSAL = (
    "execution.projective refuses initially_empty rows in version 1 (FR-59 landing 2)"
)
# FR-80 (docs/BUFFERED_HELD_BATH_DESIGN.md): exact equilibrium free concentrations at buffered
# held baths, [species, extracellular_slot] bool mask and float mM array. Present ONLY when
# structure.buffered_held_baths is True, so every other world's types, layouts and programs stay
# unchanged (D148).
BUFFERED_BATH_LAYOUT_FIELDS = (
    "reservoir_free_mask",
    "reservoir_free_concentration_mM",
)
BUFFERED_BATH_STRUCTURE_REFUSAL = (
    "buffered held baths run in @3 through its structure's implementation (registry.get_model), "
    "which carries each buffered bath's equilibrium free concentrations for reservoir work "
    "(FR-80; fails closed)"
)
BUFFERED_BATH_PROJECTIVE_REFUSAL = (
    "execution.projective refuses buffered held baths in version 1 (FR-80; fails closed)"
)
ENERGY_RTOL = first.ENERGY_RTOL
EXPLICIT_STEP_BOUND = first.EXPLICIT_STEP_BOUND
# The kernel a channel law's material_term names: the material slope of the constant-field flux,
# which every population on @3 has (laws/routes/constant_field_permeation.py).
CHANNEL_MATERIAL_TERM = material_law.material_slope_per_s.__name__
# The ledger protocol (docs/INNER_MODEL_V4_DESIGN.md §7.4 (p)): @1's lists, which the shared
# check paths read from the model object (ledger_lists: per structure).
LEDGERS = first.LEDGERS
LEDGER_DIAGNOSTICS = first.LEDGER_DIAGNOSTICS
ledger_limits = first.ledger_limits
GATE_INTEGRATOR_ID = gates.LAW_ID
VOLTAGE_DOMAIN_V = voltage_gates.VOLTAGE_DOMAIN_V
# RK4 reference steps keep the resolved channel family's qualified bounds: 2.5 us with NaV1.2,
# 25 us with Kv1.5/Kir2.1. The laws' declarations hold them (models/inner_laws.py).
RK4_SODIUM_STEP = inner_laws.RK4_SODIUM_STEP_S
RK4_POTASSIUM_STEP = inner_laws.RK4_POTASSIUM_STEP_S
# Inactive population slots carry code 0 (domain_valid; the composite adapter's close), the
# code of this law. Where it is not declared, the host observer still reads its kinetics at an
# inactive slot, today's padding values, as a declared fill (docs/INNER_MODEL_V4_DESIGN.md
# §7.4 (b); temporary, until an explicit absent marker for padded entries).
PADDING_FILL_LAW = next(law for law, code in LAW_CODES.items() if code == 0)

parameters = first.parameters
batch_signature = first.batch_signature
physical_amounts = first.physical_amounts
global_charge_bound = first.global_charge_bound
node_charge = first.node_charge
rebind = first.rebind


class MembraneProcess(NamedTuple):
    """An extra explicit membrane process's rates (see the module docstring)."""

    flux: object  # [species, membrane] outward fmol/s
    heat: object  # [membrane] pJ/s
    valid: object


class Values(NamedTuple):
    field: object
    derivative: object
    channel_flux_fmol_s: object
    channel_targets: object
    channel_tau_s: object
    pump_affinity_J_mol: object
    calcium_pump_affinity_J_mol: object
    valid: object


def working_size(spec):
    """Stored values per accepted step plus a margin (surface_pump.working_size): @2's, the
    channel populations', the declared kinds' (kind_row_values), a series world's junction
    gates (FR-30), @3's own one-way records (FR-50 phase 2, three per pair) and the exact
    charged booking's recorded excess and its terms (FR-59, two per patch), each with the margin
    2."""
    x, s = spec.execution, len(spec.model.species_ids)
    series = (
        series_gates.GATE_COUNT * x.edge_capacity if declares_series_junctions(spec.model) else 0
    )
    forms = 0
    if getattr(spec.model, "forms_faces", ()):  # Each mover's transfer and each face's heat.
        faces = len(spec.model.forms_faces)
        forms = faces * (forms_law.mover_count(spec.model, forms_of_binders(spec.model)) + 1)
    return (
        second.working_size(projection(spec))
        + 2 * (2 + 2 * s) * x.channel_capacity
        + 2 * kind_row_values(spec)
        + 2 * series
        + 2 * forms
        + 2 * len(ONE_WAY_STATE_AXES) * len(one_way_pairs(spec.model))
        + 2 * len(EXACT_STATE_AXES) * x.membrane_capacity * _exact_picked(spec)
    )


def kind_row_values(spec):
    """The values the declared kinds add to every saved row (the runner stacks each state field
    at every accepted step), read from the row's own structure rather than a formula kept per
    kind: each kind state field (its bound state_axes, which the structure's state type holds)
    sized by its axes, @3's shared axes from the execution's capacities and the species, a kind's
    own axes from its view sets' IDs (view_sets, the run view's one list of its entities). So
    every kind's saved arrays count; an axis with no size is refused, never left uncounted, and
    check_definition refuses a count below the bound state's (the @3 owner's review; the lead's
    ruling: an overcount is the safe direction, for memory), so the estimate never undercounts a
    definition it admits. 0 without kinds, so a kind-free world's estimate is today's (the third
    review's finding 3)."""
    kinds = getattr(spec.model, "kinds", ())
    if not kinds:
        return 0
    x = spec.execution
    shared = {
        "species": len(spec.model.species_ids),
        "node": x.capacity + x.extracellular_capacity,  # Cells, then outside nodes.
        "cell_slot": x.capacity,
        "extracellular_slot": x.extracellular_capacity,
        "membrane_slot": x.membrane_capacity,
        "edge_slot": x.edge_capacity,
        "face_slot": x.face_capacity,
        "channel_slot": x.channel_capacity,
    }
    registry, declarations, total = kind_registry.active(), dict(kinds), 0
    for kind_id, entry in structure(spec.model).kinds:
        kind = kind_registry.bound(registry.lookup(kind_id), entry)
        own = {} if kind.view_sets is None else kind.view_sets(spec, declarations[kind_id])
        sizes = shared | {axis: len(entities["ids"]) for axis, entities in own.items()}
        for name, axes in kind.state_axes:
            unsized = [axis for axis in axes if axis not in sizes]
            if unsized:
                raise ConfigError(
                    f"Kind {kind_id}'s state field {name} has axes {unsized} that the trace "
                    "estimate cannot size: a kind's own axis is sized by its view set"
                )
            values = 1
            for axis in axes:
                values *= sizes[axis]
            total += values
    return total


def initial_values(spec, *, structure=None):
    series = series_junctions(structure)
    if structure is None and declares_series_junctions(spec.model):
        raise ConfigError(SERIES_STRUCTURE_REFUSAL)  # Fail closed: no one-gate path runs it.
    declared_forms = getattr(spec.model, "forms_faces", ())
    if bool(declared_forms) != forms_faces_declared(structure):
        raise ConfigError(FORMS_STRUCTURE_REFUSAL)  # Fail closed: a path without them drops them.
    blocked = bool(channel_blocks(spec.model))  # FR-51.
    if blocked != block_declared(structure):
        raise ConfigError(BLOCK_STRUCTURE_REFUSAL)  # Fail closed, as the forms faces are.
    recorded = bool(one_way_pairs(spec.model))  # FR-50 phase 2.
    if recorded != records_declared(structure) or (
        recorded and one_way_pairs(spec.model) != structure.one_way_records
    ):
        raise ConfigError(ONE_WAY_STRUCTURE_REFUSAL)  # Fail closed, as FR-51's block is.
    shifted = shifted_readers(spec.model)  # FR-64.
    if shifted != (() if structure is None else structure.shifted_readers):
        raise ConfigError(SHIFT_STRUCTURE_REFUSAL)  # Fail closed, as the block and the records.
    if shifted and getattr(spec, "energy_check", None) is not None:
        raise ConfigError(SHIFT_X2_REFUSAL)  # D327: until a world qualifies the pair.
    exact = exact_patches(structure)  # FR-59's landing 1.
    if bool(exact_patch_picks(getattr(spec.model, "heat_bookings", ()))) != exact:
        raise ConfigError(EXACT_STRUCTURE_REFUSAL)  # Fail closed, as the records are.
    declared_empty = getattr(spec.model, INITIALLY_EMPTY_KEY, ())  # FR-59's landing 2.
    empty = empty_rows_declared(structure)
    if bool(declared_empty) != empty or (empty and declared_empty != structure.initially_empty):
        raise ConfigError(EMPTY_STRUCTURE_REFUSAL)
    uses_nonneg = any(
        m.pump is not None and m.pump.law == nak_nonnegative.LAW_ID for m in spec.model.membranes
    )
    if uses_nonneg != uses_nonnegative_nak(structure):
        raise ConfigError(NONNEGATIVE_PUMP_STRUCTURE_REFUSAL)
    buffered_bath = _buffered_held_baths(spec.model)  # FR-80.
    if buffered_bath != buffered_held_baths_declared(structure):
        raise ConfigError(BUFFERED_BATH_STRUCTURE_REFUSAL)
    with forms_return_paths(spec.model):  # Left before anything else runs.
        state, layout = _todays_initial_values(spec)
    if (
        (structure is None or not structure.kinds)
        and not series
        and not declared_forms
        and not blocked
        and not recorded
        and not shifted
        and not exact
        and not empty
        and not buffered_bath
    ):
        return state, layout
    # Schema A (§7.4 (j), (k)): each declared kind adds its state and layout fields, by name, in
    # canonical order, into its structure's types.
    types = kind_types(structure)
    registry = kind_registry.active()
    declarations = dict(spec.model.kinds)
    fields, entries = state._asdict(), layout._asdict()
    if series:  # FR-30 (D262): the gates' factors and parameters, [series_gate, ..., edge_slot].
        fields[SERIES_GATES], entries[SERIES_PARAMETERS] = series_initial_values(spec)
    sizes = kind_registry.axis_sizes(STATE_AXES, fields)  # @3's axes, for the kinds' arrays.
    for kind_id, entry in structure.kinds:  # Each bound to its entry's fields (§7.4 (n) 5).
        kind = kind_registry.bound(registry.lookup(kind_id), entry)
        own_state, own_layout = kind.initial(spec, declarations[kind_id], entries)
        kind_registry.refuse_foreign_writes(
            kind, "initial values", own_state, kind.state_fields, "state"
        )
        kind_registry.refuse_foreign_writes(
            kind, "initial values", own_layout, kind.layout_fields, "layout"
        )
        kind_registry.refuse_misshapen(kind, "initial values", own_state, own_layout, sizes)
        fields |= own_state
        entries |= own_layout
    if declared_forms:  # The forms faces' own entity set, after the kinds (their closure's arrays).
        own_state, own_layout = forms_initial_values(spec, entries)
        fields |= own_state
        entries |= own_layout
    if blocked:  # FR-51: the blocked populations' layout.
        entries |= block_initial_values(spec, structure)
    if shifted:  # FR-64: the shifted readers' layout.
        entries |= shift_initial_values(spec, structure)
    if loops_declared(structure):  # The loops' layout (its kinds are declared: above).
        entries |= loop_initial_values(spec, structure)
    if recorded:  # FR-50 phase 2: the record pairs' state and layout, last.
        own_state, own_layout = one_way_initial_values(spec, structure)
        fields |= own_state
        entries |= own_layout
    if exact:  # FR-59's landing 1: the recorded excess and its terms, after the records, zero.
        for name in EXACT_STATE_AXES:
            fields[name] = np.zeros_like(state.membrane_dissipated_energy_pJ)
    if empty:  # FR-59's landing 2: closed-domain row masks, last among layout fields.
        entries |= empty_initial_values(spec)
    if buffered_bath:  # FR-80: exact equilibrium free concentrations at buffered held baths.
        entries |= buffered_bath_initial_values(spec, entries)
    kind = (
        types.FLOOR_LAYOUT_TYPE
        if "field_current_floor" in entries
        else types.SPARSE_LAYOUT_TYPE
        if "field_capacitor_values" in entries
        else types.LAYOUT_TYPE
    )
    return types.STATE_TYPE(**fields), kind(**entries)


def _todays_initial_values(spec):
    state, layout = second.initial_values(projection(spec))
    m, nc, s = spec.model, spec.execution.channel_capacity, len(spec.model.species_ids)
    v = layout._asdict()
    del v["channel_species"]
    v.update(
        channel_active=np.arange(nc) < len(m.channels),
        channel_membranes=np.zeros(nc, dtype=np.int64),
        channel_permeability=np.zeros(nc),
        channel_abundance=np.zeros(nc),
        channel_laws=np.zeros(nc, dtype=np.int64),
        channel_relative_permeability=np.zeros((s, nc)),
        channel_gate_active=np.zeros((2, nc), dtype=bool),
        junction_heat_trapezoid=np.zeros(int(m.junction_heat_booking == TRAPEZOID_JUNCTION_HEAT)),
    )
    if (imex.operator_times(v["imex_operator_time"])[1] is not None) != (
        spec.execution.solver in imex.IMPLICIT_CONDUCTANCE_IDS
    ):  # N2's switch is its tableau's vector operator time; only N2's IDs declare one.
        raise ConfigError(
            f"{spec.execution.solver}: the layout's operator time does not match its solver "
            "(a vector operator time is N2's alone, one entry per frozen block)"
        )
    gate, mids = np.zeros((2, nc)), [p.id for p in m.membranes]
    codes = law_codes()  # The registry's codes (today's five keep theirs, 0-4).
    for i, c in enumerate(m.channels):
        v["channel_membranes"][i] = mids.index(c.membrane_id)
        v["channel_permeability"][i] = c.max_permeability_m_per_s
        v["channel_abundance"][i] = c.abundance
        v["channel_laws"][i] = codes[c.kinetic_law]
        for ion in c.permeant_ions:
            row = m.species_ids.index(ion.species_id)
            v["channel_relative_permeability"][row, i] = ion.relative_permeability
        v["channel_gate_active"][: len(c.initial_gate), i] = True
        gate[: len(c.initial_gate), i] = c.initial_gate
    channel = dict(
        channel_gate=gate,
        channel_transferred=np.zeros((s, nc)),
        channel_dissipated_energy_pJ=np.zeros((s, nc)),
    )
    kind = (
        FLOOR_LAYOUT_TYPE
        if "field_current_floor" in v
        else SPARSE_LAYOUT_TYPE
        if "field_capacitor_values" in v
        else LAYOUT_TYPE
    )
    return STATE_TYPE(**(state._asdict() | channel)), kind(**v)


@contextmanager
def forms_return_paths(model):
    """field.bind's return paths for the model's forms faces, around one base binding: bind (their
    one reader) counts each forms face as a charged path between its two outside nodes, so a
    floating component whose only path to a clamp is a forms face binds. Nothing is set for a model
    without forms faces, and the context is left with the block."""
    faces = getattr(model, "forms_faces", ())
    if not faces:
        yield
        return
    oids = [o.id for o in model.extracellular]
    with field.return_paths([(oids.index(f.sender), oids.index(f.receiver)) for f in faces]):
        yield


def forms_of_binders(model):
    """{binder row: its forms, base first ((form ID, ((ligand, n), ...), mu°/RT), ...)} from the
    species registry (species_registry.forms_of), for each binder some forms face moves as its
    forms; {} without one. The law module takes them as data (laws/ import the registry only
    through cells.modules)."""
    rows = forms_law.form_binders(model)
    if not rows:
        return {}
    from cells.registry import species_registry  # Host side; the registry imports this module.

    spec = SimpleNamespace(model=model)
    return {row: species_registry.forms_of(spec, row) for row in rows}


def forms_faces_declared(structure):
    """Whether the structure declares forms faces (InnerStructure.forms_faces; static)."""
    return structure is not None and bool(structure.forms_faces)


def _has_forms(p):
    """Static: the layout of a world that declares forms faces (its type holds their fields)."""
    return "forms_face_active" in type(p)._fields


def block_declared(structure):
    """Whether the structure declares a blocked population (FR-51; static)."""
    return structure is not None and bool(structure.blocked_channels)


def _has_block(p):
    """Static: the layout of a world that declares a block (FR-51; its type holds its fields)."""
    return "channel_block_weight" in type(p)._fields


def block_initial_values(spec, structure):
    """The blocked populations' layout fields (BLOCK_LAYOUT_FIELDS), M = structure.block_modes
    mode slots per population."""
    m, nc, modes = spec.model, spec.execution.channel_capacity, structure.block_modes
    weight, k0, steepness = np.zeros((modes, nc)), np.ones((modes, nc)), np.zeros((modes, nc))
    weight[0] = 1.0  # One unblocked mode, where no block is declared (u = 1.0 exactly).
    concentration = np.zeros(nc)
    for slot, _, block in channel_blocks(m):
        for k, (mode, steep) in enumerate(zip(block.modes, block.steepness(), strict=True)):
            weight[k, slot], k0[k, slot], steepness[k, slot] = mode.weight, mode.k0_mM, steep
        concentration[slot] = block.concentration_mM
    return dict(
        channel_block_weight=weight,
        channel_block_k0_mM=k0,
        channel_block_steepness=steepness,
        channel_block_concentration_mM=concentration,
    )


def shifts_declared(structure):
    """Whether the structure declares a shifted reader (FR-64; static)."""
    return structure is not None and bool(structure.shifted_readers)


def shift_window_valid(state, p, structure, *, xp=jnp):
    """FR-64 (§3.5; the lead's ruling of 27 November): whether every active shifted reader's
    concentrations at a state's read are finite and positive and its pH in its window, the step's
    end state's check where a block reads a pH. A gate's shift is checked at the last stage, whose
    gates read that state; a block's alone would be checked only at the next step's start, so an
    accepted row could hold a state outside its window. FR-51's own block domain (its K_k normal)
    keeps its convention: checked at the stages, and at the next step's start."""
    kinds = _kinds(structure)
    read = _stage_read(state, p, kinds, xp=xp)[0] if kinds else state
    ci, co = physical_amounts(read, p)
    ci = xp.where(p.active, ci / p.volume, 1.0)
    co = xp.where(p.outside_active, co / p.extracellular_volume, 1.0)
    voltage = xp.zeros(p.channel_active.shape)  # The validity reads no voltage.
    return reader_voltages(ci, co, voltage, p, xp=xp, structure=structure).valid


def gate_shifts_declared(structure):
    """Whether the structure declares a shifted gate (FR-64; static)."""
    readers = () if structure is None else structure.shifted_readers
    return any(reader != BLOCK_READER for _, reader, _ in readers)


def block_shift_kinds(structure):
    """The kind keys of the structure's shifted blocks (FR-64; static)."""
    readers = () if structure is None else structure.shifted_readers
    return frozenset(kind for _, reader, kind in readers if reader == BLOCK_READER)


def shift_initial_values(spec, structure):
    """The shifted readers' layout fields (SHIFT_LAYOUT_FIELDS), [reader, channel], with the
    structure's gate rows and then the block's row: each shifted reader's own values (its kind's
    layout_values), and SHIFT_PADDING at every other reader."""
    m, nc = spec.model, spec.execution.channel_capacity
    rows = structure.gate_rows + 1
    kinds = dict(reversal=bool, ph=bool, outside=bool, row=np.int64)
    values = {
        key: np.full((rows, nc), value, dtype=kinds.get(key, float))
        for key, value in SHIFT_PADDING.items()
    }
    laws = channel_laws()
    for slot, _, declared in channel_shifts(m):
        gates = laws[m.channels[slot].kinetic_law].gates
        for reader, shift in declared.readers():
            row = rows - 1 if reader == BLOCK_READER else gates.index(reader)
            for key, value in shift.layout_values(m.species_ids).items():
                values[key][row, slot] = value
    return {f"channel_shift_{key}": value for key, value in values.items()}


def records_declared(structure):
    """Whether the structure declares @3's own one-way records (FR-50 phase 2; static)."""
    return structure is not None and bool(structure.one_way_records)


def one_way_slices(structure):
    """{entity kind: (start, stop)}: each declared kind's contiguous run of the structure's record
    pairs, in ONE_WAY_ENTITIES' order (static)."""
    kinds = [kind for kind, _, _ in structure.one_way_records]
    return {
        kind: (kinds.index(kind), len(kinds) - kinds[::-1].index(kind))
        for kind in ONE_WAY_ENTITIES
        if kind in kinds
    }


def one_way_initial_values(spec, structure):
    """(state, layout) of @3's own one-way records (ONE_WAY_STATE_AXES, ONE_WAY_LAYOUT_FIELDS):
    zeros, and each pair's entity slot (its position in the model's list of that kind, the
    layout's slot) and species row, in the structure's order."""
    m = spec.model
    slots = dict(
        channel=[c.id for c in m.channels],
        face=[f.id for f in m.faces],
        junction=[j.id for j in m.junctions],
        membrane=[p.id for p in m.membranes],
    )
    pairs = structure.one_way_records
    entity = np.asarray([slots[k].index(e) for k, e, _ in pairs], dtype=np.int64)
    row = np.asarray([m.species_ids.index(s) for _, _, s in pairs], dtype=np.int64)
    state = {name: np.zeros(len(pairs)) for name in ONE_WAY_STATE_AXES}
    return state, dict(one_way_entity=entity, one_way_row=row)


def forms_initial_values(spec, layout):
    """(state fields, layout fields) of the forms faces (FORMS_STATE_AXES, FORMS_LAYOUT_FIELDS),
    from the definition and the layout's fields (a mapping: its outside nodes and floating basis,
    and the general closure's arrays where a binder moves as its forms). One slot per declared
    forms face; the movers are the law's table (forms_law.movers)."""
    m = spec.model
    oids = [o.id for o in m.extracellular]
    network = None
    if "binding_rows" in layout:  # The general closure's arrays (its kind's initial values).
        network = (
            np.asarray(layout["binding_rows"]),
            np.asarray(layout["binding_counts"]),
            np.asarray(layout["binding_present"]),
            np.asarray(layout["binding_held"]).shape[0],
        )
    table = forms_law.movers(m, network, forms_of_binders(m))
    charge = np.asarray(table.stoichiometry) @ np.asarray(m.valence, dtype=float)
    if not np.array_equal(charge, np.asarray(table.valence, dtype=float)):  # Exact: integers.
        bad = table.names[int(np.flatnonzero(charge != np.asarray(table.valence))[0])]
        raise ConfigError(
            f"Forms face mover {bad} changes its rows' charge by other than its valence: a bound "
            "form carries its ligands, and the field books the rows' charge"
        )
    faces = len(m.forms_faces)
    sender = np.asarray([oids.index(f.sender) for f in m.forms_faces], dtype=np.int64)
    receiver = np.asarray([oids.index(f.receiver) for f in m.forms_faces], dtype=np.int64)
    n = np.asarray(layout["active"]).size
    basis = np.asarray(layout["field_floating_basis"])
    own = dict(
        forms_face_active=np.ones(faces, dtype=bool),
        forms_face_sender=sender,
        forms_face_receiver=receiver,
        forms_face_factor=forms_law.face_factors(m, table),
        forms_face_valence=np.asarray(table.valence, dtype=float)[:, None],
        forms_face_stoichiometry=np.asarray(table.stoichiometry, dtype=float),
        forms_face_row=np.asarray(table.row, dtype=np.int64),
        forms_face_binder=np.asarray(table.binder, dtype=np.int64),
        forms_face_form=np.asarray(table.form, dtype=np.int64),
        forms_face_form_movers=np.flatnonzero(np.asarray(table.binder) >= 0).astype(np.int64),
        forms_face_incidence=(basis[n + sender] - basis[n + receiver]).T,
    )
    state = dict(
        forms_face_transferred=np.zeros((len(table.names), faces)),
        forms_face_dissipated_energy_pJ=np.zeros(faces),
    )
    return state, own


def forms_faces_of(p):
    """The layout's forms faces as numerics/surface_transport.FormsFaces."""
    return surface.FormsFaces(
        p.forms_face_active,
        p.forms_face_sender,
        p.forms_face_receiver,
        p.forms_face_factor,
        p.forms_face_valence,
        p.forms_face_stoichiometry,
    )


def forms_ends(co, p, *, xp=jnp):
    """(left, right) [mover, forms face]: each mover's concentration (mM) at each forms face's
    sender and receiver, from the outside nodes' concentrations co [species, outside node] (the
    stage read's, or the predictor's at the predicted totals): a row mover reads its row (a ligand
    row's free amount at a closure node, its stored amount elsewhere); a binder's form is the
    closure's c_f = c_base beta_f prod x_L^n_L (rapid_binding.forms_from_free, the binding
    owner's export) at the read's free ligands and free base form. Static: without a binder form
    (the size of forms_face_form_movers) only the rows are read."""
    c = co[xp.maximum(p.forms_face_row, 0)]
    if p.forms_face_form_movers.shape[0]:
        nl, rows = p.binding_held.shape[0], p.binding_rows
        forms = binding_law.forms_from_free(
            xp.log(co[rows[:nl]]), co[rows[nl:]], p.binding_log_beta, p.binding_counts,
            p.binding_present, xp=xp,
        )  # fmt: skip
        gathered = forms[xp.maximum(p.forms_face_binder, 0), xp.maximum(p.forms_face_form, 0)]
        c = xp.where((p.forms_face_binder >= 0)[:, None], gathered, c)
    return c[:, p.forms_face_sender], c[:, p.forms_face_receiver]


def forms_field(co, p, *, xp=jnp):
    """field.solve's forms argument at outside concentrations co (the stage read's)."""
    left, right = forms_ends(co, p, xp=xp)
    return field.FormsField(forms_faces_of(p), left, right, p.forms_face_incidence)


def channel_kinetics(voltage, codes, *, xp=jnp, structure=None, gate_voltages=None):
    """Targets and time constants [..., rows, channel] in s; gate-free leaks get 0 and 1.

    gate_voltages (FR-64): where a gate shift is declared (static), each gate row's voltage V_r
    [..., rows, channel] (reader_voltages' gates; V itself on a row that is not shifted). Each
    declared gated law is then evaluated once per gate row, at that row's voltages, and row r is
    taken from its own evaluation: the whole gate moves, its target and tau together (D361). A row
    that is not shifted reads V itself, so its values are the law's at V.

    structure None: today's dispatch over the full catalogue. With a structure (§7.4 (c)), only
    the declared gated laws' kernels are traced, each selected where a slot carries its code, in
    code order (probe P2's form). A code-0 slot of a world that does not declare the code-0 law is
    padding: compiled programs give it 0 and 1, which nothing compiled reads, while the host, where
    the observer runs, gives it the code-0 law's values as today, a declared fill (§7.4 (b)).
    """
    if structure is None:
        gated = codes < GATED_CODES
        target, tau = sodium_channels.kinetics(voltage, xp.where(gated, codes, 0), xp=xp)
        rows = xp.expand_dims(gated, -2)
        return xp.where(rows, target, 0.0), xp.where(rows, tau, 1.0)
    rows = structure.gate_rows
    shape = (*voltage.shape[:-1], rows, voltage.shape[-1])
    target, tau = xp.zeros(shape, dtype=voltage.dtype), xp.ones(shape, dtype=voltage.dtype)
    laws = [law for law in structure.channel_laws if law.gated]
    fill = xp is np or structure.padding_fill  # The host's fill; compiled where slots close.
    if fill and PADDING_FILL_LAW not in structure.declared_channel_laws:
        laws.insert(0, inner_laws.CHANNEL_LAWS[PADDING_FILL_LAW])
    for law in laws:
        if len(law.gates) != rows:  # Not in R: every gated law has today's two gates.
            raise NotImplementedError("Channel laws with fewer gates than the structure's rows")
        if gate_voltages is None:
            law_target, law_tau = law.kinetics(voltage, xp=xp)
        else:  # FR-64: row r from the law at V_r.
            each = [law.kinetics(gate_voltages[..., r, :], xp=xp) for r in range(rows)]
            law_target = xp.stack([own[0][..., r, :] for r, own in enumerate(each)], axis=-2)
            law_tau = xp.stack([own[1][..., r, :] for r, own in enumerate(each)], axis=-2)
        mask = xp.expand_dims(codes == law.code, -2)
        target = xp.where(mask, law_target, target)
        tau = xp.where(mask, law_tau, tau)
    return target, tau


def channel_opening(gate, codes, *, xp=jnp, structure=None):
    """Open fractions [..., channel]: today's catalogue, or the declared gated laws (§7.4 (c))."""
    if structure is None:
        gated = codes < GATED_CODES
        return xp.where(gated, sodium_channels.opening(gate, xp.where(gated, codes, 0), xp=xp), 1.0)
    opening = xp.ones_like(gate[..., 0, :])
    for law in structure.channel_laws:
        if law.gated:
            opening = xp.where(codes == law.code, law.opening(gate, xp=xp), opening)
    return opening


def channel_voltage(membrane_voltage, p, *, xp=jnp):
    return xp.where(p.channel_active, membrane_voltage[p.channel_membranes], 0.0)


def channel_domain_valid(voltage, target, tau, p, *, xp=jnp, gate_voltages=None):
    """Active populations stay on their laws' -120..60 mV domain with finite kinetics; where a gate
    shift is declared (FR-64), each gate row's V_r too, where the law's kernel is evaluated."""
    inside = (voltage >= VOLTAGE_DOMAIN_V[0]) & (voltage <= VOLTAGE_DOMAIN_V[1])
    if gate_voltages is not None:
        rows = (gate_voltages >= VOLTAGE_DOMAIN_V[0]) & (gate_voltages <= VOLTAGE_DOMAIN_V[1])
        inside = inside & xp.all(rows, axis=-2)
    kinetics = xp.isfinite(target) & (target >= 0) & (target <= 1) & xp.isfinite(tau) & (tau > 0)
    return xp.all(xp.where(p.channel_active, inside & xp.all(kinetics, axis=-2), True))


class ReaderVoltages(NamedTuple):
    """FR-64: the voltage each reader of each population reads at a stage (reader_voltages)."""

    gates: object  # [rows, channel] each gate row's V_r: V - dV where shifted, V itself elsewhere
    block: object  # [channel] the block's V_ref: V - dV where shifted, V elsewhere
    shift: object  # [reader, channel] dV (V), 0 where a reader is not shifted
    valid: object  # every active shifted reader's concentrations finite and positive, pH in window


def reader_voltages(ci, co, voltage, p, *, xp=jnp, structure=None):
    """FR-64: the voltage each reader reads (ReaderVoltages), at the concentrations [species, cell]
    and [species, outside] (mM) of the caller's read and the populations' voltages [channel] (V,
    channel_voltage), in a world that declares a shift (shifts_declared).

    The one function every site calls (D361). A reader reads V_ref = V - dV, with dV of its kind
    (laws/channels/voltage_shift.KINDS) from the species row it names, at its population's cell
    and its patch's outside node, never from V. Only the kinds the structure declares are traced.
    The reversal is FR-51's arithmetic, moved: E of the row at both ends. The pH is the free proton
    read at the declared side, and leaving its window refuses the step, never clipped."""
    kinds = {kind for _, _, kind in structure.shifted_readers}
    patch = p.channel_membranes
    cell, outside = p.membrane_cell[patch], p.membrane_outside[patch]
    row = p.channel_shift_row
    c_in, c_out = ci[row, cell], co[row, outside]  # [reader, channel]
    shift, valid = xp.zeros(row.shape), True
    named = p.channel_shift_reversal
    if vshift.ReversalShift.KEY in kinds:
        inside = xp.where(named, c_in, 1.0)
        out = xp.where(named, c_out, 1.0)
        z = xp.where(named, xp.reshape(p.valence, (-1,))[row], 1.0)
        reversal = vshift.ReversalShift.delta_v(inside, out, z, p.temperature, xp=xp)
        shift = xp.where(named, reversal, shift)
        usable = xp.isfinite(c_in) & (c_in > 0) & xp.isfinite(c_out) & (c_out > 0)
        valid = valid & xp.all(xp.where(named & p.channel_active, usable, True))
    acid = p.channel_shift_ph
    if vshift.PhShift.KEY in kinds:
        h = xp.where(p.channel_shift_outside, c_out, c_in)
        dv = vshift.PhShift.delta_v(
            xp.where(acid, h, vshift.PH_REFERENCE_mM), p.channel_shift_V_per_ph,
            p.channel_shift_reference_ph, xp=xp,
        )  # fmt: skip
        shift = xp.where(acid, dv, shift)
        window = vshift.PhShift.valid(h, p.channel_shift_ph_low, p.channel_shift_ph_high, xp=xp)
        valid = valid & xp.all(xp.where(acid & p.channel_active, window, True))
    v_ref = xp.where(named | acid, voltage - shift, voltage)
    return ReaderVoltages(v_ref[:-1], v_ref[-1], shift, valid)


def channel_rates(
    gate,
    ci,
    co,
    membrane_voltage,
    delta_mu,
    availability,
    p,
    *,
    xp=jnp,
    structure=None,
    one_way=False,
):
    """Outward flux and heat [species, channel], kinetics and voltage of each population.

    one_way (FR-50 phase 2, D327): also, sixth, each population's one-way fluxes (outward, inward)
    [species, channel], built from this call's own factors (channel_one_way_split): the same
    concentrations, voltage, opening times availability and unblocked fraction u, so the opening,
    the availability and the block are shared by construction. Without it the operations are
    today's.

    FR-64: a declared shift moves only what reads a voltage besides permeation: each shifted gate
    row's kinetics read its V_r, and the block's u its V_ref (reader_voltages, formed once here at
    these concentrations). The flux, its heat and the one-way split read V, and the split takes
    this same u."""
    patch = p.channel_membranes
    voltage = channel_voltage(membrane_voltage, p, xp=xp)
    readers = gates = None
    if shifts_declared(structure):  # FR-64 (static): the readers' voltages, at this read.
        readers = reader_voltages(ci, co, voltage, p, xp=xp, structure=structure)
        gates = readers.gates if gate_shifts_declared(structure) else None
    target, tau = channel_kinetics(
        voltage, p.channel_laws, xp=xp, structure=structure, gate_voltages=gates
    )
    flux = selective_flux(
        ci[:, p.membrane_cell[patch]],
        co[:, p.membrane_outside[patch]],
        voltage,
        p.valence,
        p.temperature,
        p.membrane_area[patch],
        p.channel_permeability * p.channel_relative_permeability,
        0.0,
        p.channel_abundance,
        channel_opening(gate, p.channel_laws, xp=xp, structure=structure) * availability,
        xp=xp,
    )
    flux = xp.where(p.channel_active, flux, 0.0)
    u = None
    if _has_block(p):  # FR-51 (static): the unblocked fraction u multiplies the population's flux.
        u = channel_block(ci, co, voltage, p, xp=xp, structure=structure, readers=readers).u
        flux = flux * u
    rates = (flux, 1e-3 * flux * delta_mu[:, patch], target, tau, voltage)
    if not one_way:
        return rates
    opening = channel_opening(gate, p.channel_laws, xp=xp, structure=structure)
    split = channel_one_way_split(
        ci[:, p.membrane_cell[patch]], co[:, p.membrane_outside[patch]], voltage, opening,
        availability, u, p, xp=xp,
    )  # fmt: skip
    return (*rates, split)


def channel_one_way_split(c_in, c_out, voltage, opening, availability, u, p, *, xp=jnp):
    """FR-50 phase 2 (D327): each population's one-way fluxes (outward, inward) [species, channel]
    (fmol/s, each >= 0) from channel_rates' own factors: the constant-field law's two terms
    (laws/junctions/selective.selective_one_way) at the population's permeability, abundance and
    opening times availability at its cell's and outside node's concentrations c_in and c_out
    [species, channel], each times the unblocked fraction u where a block is declared (None: no
    block). Outward less inward is channel_rates' flux at rounding: the kernel closure of
    fr50-one-way-records-v1 §1. Inactive slots give zeros."""
    forward, backward = selective_one_way(
        c_in, c_out, voltage, p.valence, p.temperature, p.membrane_area[p.channel_membranes],
        p.channel_permeability * p.channel_relative_permeability, 0.0, p.channel_abundance,
        opening * availability, xp=xp,
    )  # fmt: skip
    forward = xp.where(p.channel_active, forward, 0.0)
    backward = xp.where(p.channel_active, backward, 0.0)
    if u is None:
        return forward, backward
    return forward * u, backward * u


class ChannelBlockValues(NamedTuple):
    """FR-51: each population's block at a stage (cells.channel_block.open_channel_block_weighted_modes@1)."""

    u: object  # [channel] the unblocked fraction; 1.0 on an inactive slot
    theta: object  # [mode, channel] the blocked fraction of each mode
    free: object  # [mode, channel] 1 - theta, formed directly
    slope: object  # [channel] (sum_k w_k |a_k| theta_k (1 - theta_k)) / (sum_k w_k), 1/V
    shift: object  # [channel] the block's dV (V) from its declared shift (FR-64); 0 where none
    valid: object  # Every active population's K_k and c_B + K_k finite and normal


def channel_block(ci, co, voltage, p, *, xp=jnp, structure=None, readers=None):
    """FR-51: each population's block (ChannelBlockValues) at a stage.

    The inputs are the concentrations [species, cell] and [species, outside] (mM) and the
    populations' voltages [channel] (V, channel_voltage). V_ref is the voltage the population's
    declared shift gives its block (FR-64): readers.block, given or formed here by reader_voltages
    at these concentrations where the structure declares a shift, or V. The fraction's form is
    exact at both ends (fr51-channel-block-v1 §1.3). It needs the layout's block fields: a world
    with a block (_has_block)."""
    if readers is None and shifts_declared(structure):
        readers = reader_voltages(ci, co, voltage, p, xp=xp, structure=structure)
    v_ref = voltage if readers is None else readers.block
    shift = xp.zeros_like(voltage) if readers is None else readers.shift[-1]
    k = block_law.dissociation(
        p.channel_block_k0_mM, p.channel_block_steepness, v_ref, p.temperature, xp=xp
    )
    blocker = p.channel_block_concentration_mM
    theta, free = block_law.fractions(blocker, k)
    weight = p.channel_block_weight
    u = block_law.unblocked_fraction(weight, free)
    slope = block_law.slope(weight, p.channel_block_steepness, p.temperature, theta, free, xp=xp)
    domain = xp.all(block_law.domain_valid(blocker, k, xp=xp), axis=0)
    return ChannelBlockValues(
        xp.where(p.channel_active, u, 1.0),
        theta,
        free,
        xp.where(p.channel_active, slope, 0.0),
        xp.where(p.channel_active, shift, 0.0),
        xp.all(xp.where(p.channel_active, domain, True)),
    )


class ChannelBlockTerms(NamedTuple):
    """FR-51's per-stage terms of each population [channel] (fr51-channel-block-v1 §2)."""

    block: ChannelBlockValues
    g_max_S: object  # today's term G_max (S)
    voltage_term_S: object  # T_V = u G_max + |I_free| slope (S)
    outside_term: object  # T_c,o (fmol/s per mM) under the reversal reference; else 0
    inside_term: object  # T_c,i (fmol/s per mM) under the reversal reference; else 0
    outside_through_e: object  # T_c,o's part through E, |J_free| slope R T/(|z| F c_o); else 0
    inside_through_e: object  # T_c,i's part through E, with c_i; else 0
    # FR-64: [species, channel] the block on pH's slope of each ion's flux in the free proton
    # concentration at its read side, |J_s,free| slope |sigma|/(h ln 10) (fmol/s per mM of h);
    # else 0
    proton_slope: object


def channel_block_terms(gate, ci, co, voltage, availability, p, *, xp=jnp, structure=None):
    """FR-51: each blocked population's per-stage terms (ChannelBlockTerms), at the concentrations
    [species, node] (mM), the populations' voltages [channel] (V) and their availabilities. These
    are the terms the stability rules use: membrane_rate's T_V and material_rate's T_c.
    - G_max is membrane_rate's own term, F^2/(R T) sum z^2 P r max(c_i, c_o) a o v A.
    - I_free and J_free are the population's unblocked current and flux at V.
    - T_c,o = u 1e15 A P r a o v B(x) + |J_free| slope R T/(|z| F c_o), at the outside end; T_c,i
      is the same with B(-x) and c_i. They are zero for a population whose block reads no reversal
      (FR-64: its voltage_shift.block), whose u does not depend on E, so such a world keeps today's
      rule.
    - FR-64, the block on pH: each permeant ion's flux depends on the free proton concentration h
      at the shift's side through u. Its slope there is bounded by
      |J_s,free| slope |sigma|/(h ln 10) (proton_slope; the note's §4.2, a term per ion, O3), and
      is zero elsewhere.
    Inactive slots give zeros."""
    block = channel_block(ci, co, voltage, p, xp=xp, structure=structure)
    patch = p.channel_membranes
    cell, outside = p.membrane_cell[patch], p.membrane_outside[patch]
    opening = channel_opening(gate, p.channel_laws, xp=xp, structure=structure)
    open_fraction = xp.where(p.channel_active, p.channel_abundance * opening, 0.0)
    largest = xp.maximum(ci[:, cell], co[:, outside])
    channel = species_sum(
        p.valence**2 * p.channel_permeability * p.channel_relative_permeability * largest, xp=xp
    ) * (open_fraction * availability)
    g_max = F * F / (R * p.temperature) * (channel * p.membrane_area[patch])
    free = selective_flux(
        ci[:, cell],
        co[:, outside],
        voltage,
        p.valence,
        p.temperature,
        p.membrane_area[patch],
        p.channel_permeability * p.channel_relative_permeability,
        0.0,
        p.channel_abundance,
        opening * availability,
        xp=xp,
    )
    free = xp.where(p.channel_active, free, 0.0)
    voltage_term = block.u * g_max + xp.abs(channel_current_A(free, p, xp=xp)) * block.slope
    if shifts_declared(structure):  # FR-64 (static): the block's reader row, the last.
        ion, named = p.channel_shift_row[-1], p.channel_shift_reversal[-1]
        named = named & (vshift.ReversalShift.KEY in block_shift_kinds(structure))
    else:
        ion, named = xp.zeros_like(p.channel_laws), xp.zeros_like(p.channel_active)
    z = xp.reshape(p.valence, (-1,))[ion]
    x = z * F * voltage / (R * p.temperature)
    conductance = (
        p.membrane_area[patch]
        * (p.channel_permeability * p.channel_relative_permeability[ion, xp.arange(ion.size)])
        * ((opening * availability) * p.channel_abundance)
        / MOL_PER_FMOL
    )
    flux_ion = xp.abs(free[ion, xp.arange(ion.size)])
    through_e = flux_ion * block.slope * (R * p.temperature / (xp.abs(z) * F))
    c_out = xp.where(named, co[ion, outside], 1.0)
    c_in = xp.where(named, ci[ion, cell], 1.0)
    outside_e, inside_e = through_e / c_out, through_e / c_in
    outside_term = block.u * conductance * bernoulli(x, xp=xp) + outside_e
    inside_term = block.u * conductance * bernoulli(-x, xp=xp) + inside_e
    live = p.channel_active & named
    proton = xp.zeros_like(free)
    if vshift.PhShift.KEY in block_shift_kinds(structure):  # FR-64 (static): the block on pH.
        acid = p.channel_shift_ph[-1] & p.channel_active
        row = p.channel_shift_row[-1]
        h = xp.where(p.channel_shift_outside[-1], co[row, outside], ci[row, cell])
        per_h = vshift.PhShift.slope(xp.where(acid, h, 1.0), p.channel_shift_V_per_ph[-1], xp=xp)
        proton = xp.where(acid, xp.abs(free) * (block.slope * per_h), 0.0)
    return ChannelBlockTerms(
        block,
        xp.where(p.channel_active, g_max, 0.0),
        xp.where(p.channel_active, voltage_term, 0.0),
        xp.where(live, outside_term, 0.0),
        xp.where(live, inside_term, 0.0),
        xp.where(live, outside_e, 0.0),
        xp.where(live, inside_e, 0.0),
        proton,
    )


def block_material_rates(state, p, potentials, *, xp=jnp, structure=None, control=None):
    """FR-51: the blocked populations' material rates (1/s) per node [cells, then outside nodes]:
    T_c,i over the cell's volume and T_c,o over the outside node's (criterion E), at the stage's
    amounts and potentials. A population whose law declares its material term is left out (static):
    channel_material_rates counts its T_c, the part through E included. FR-64: where a shift is
    declared (static), the terms read the stage's read, as the rates do, and the block on pH adds
    its slope in the free protons at its read node, over that node's volume, but not at a held
    bath (the note's §4.2)."""
    n = p.active.size
    kinds = _kinds(structure)
    read = _stage_read(state, p, kinds, xp=xp)[0] if kinds and shifts_declared(structure) else state
    ci, co = physical_amounts(read, p)
    ci = xp.where(p.active, ci / p.volume, 1.0)
    co = xp.where(p.outside_active, co / p.extracellular_volume, 1.0)
    patch_voltage = xp.where(
        p.membrane_active, potentials[p.membrane_cell] - potentials[n + p.membrane_outside], 0.0
    )
    terms = channel_block_terms(
        state.channel_gate,
        ci,
        co,
        channel_voltage(patch_voltage, p, xp=xp),
        control.channel,
        p,
        xp=xp,
        structure=structure,
    )
    if material_term_laws(structure):
        own = material_term_slots(p, structure, xp=xp)
        terms = terms._replace(
            inside_term=xp.where(own, 0.0, terms.inside_term),
            outside_term=xp.where(own, 0.0, terms.outside_term),
            proton_slope=xp.where(own, 0.0, terms.proton_slope),
        )
    patch = p.channel_membranes
    cell, outside = p.membrane_cell[patch], p.membrane_outside[patch]
    volume = xp.where(p.active, p.volume, 1.0)[cell]
    outside_volume = xp.where(p.outside_active, p.extracellular_volume, 1.0)[outside]
    inside_term, outside_term = terms.inside_term / volume, terms.outside_term / outside_volume
    if vshift.PhShift.KEY in block_shift_kinds(structure):  # FR-64: at the read node.
        proton = species_sum(terms.proton_slope, xp=xp)
        side, held = p.channel_shift_outside[-1], p.reservoir[outside]
        inside_term = inside_term + xp.where(side, 0.0, proton / volume)
        outside_term = outside_term + xp.where(side & ~held, proton / outside_volume, 0.0)
    cells = scatter(inside_term, xp.zeros(n), (cell,), xp=xp)
    nodes = scatter(outside_term, xp.zeros(p.outside_active.size), (outside,), xp=xp)
    return xp.concatenate((cells, nodes))


def material_term_laws(structure):
    """The declared channel laws that declare a material term (ChannelLaw.material_term; static)."""
    laws = () if structure is None else structure.channel_laws
    return tuple(law for law in laws if law.material_term is not None)


def material_term_slots(p, structure, *, xp=jnp):
    """[channel] the active populations whose law declares a material term."""
    own = xp.zeros(p.channel_laws.shape, dtype=bool)
    for law in material_term_laws(structure):
        own = own | (p.channel_laws == law.code)
    return own & p.channel_active


def channel_material_rates(state, read, potentials, control, p, *, xp=jnp, structure=None):
    """The material rates (1/s) per node [cells, then outside nodes] of the channel populations
    whose law declares a material term, at the stage's read amounts (`read`), gates, potentials and
    routed control (docs/CALCIUM_STORE_AND_CHANNELS_DESIGN.md §5.3). A population's flux of an ion
    has the slopes T_c = A P r a open v u B(-x)/V_c in the ion's amount at its cell and T_o = A P r
    a open v u B(x)/V_o at its outside node (the kernel CHANNEL_MATERIAL_TERM; v is the routed
    availability, and u is 1 without a block). Where a block reads the ion's reversal potential, u
    moves with those amounts too, and its part of each slope joins (channel_block_terms' parts
    through E; a law with several ions, whose other fluxes would have no such part, is refused under
    such a block at the parse). Both rows that the ion moves take T_c + T_o, its mode's rate; beside
    a held bath, whose row does not relax, the cell's takes T_c alone and the bath's nothing. The
    populations add per row, and a node's rate is the largest of its rows. Without potentials it
    fails closed: +inf at the ends of each such population, since B has no bound over the
    voltages."""
    n, o, patch = p.active.size, p.outside_active.size, p.channel_membranes
    cell, outside = p.membrane_cell[patch], p.membrane_outside[patch]
    own = material_term_slots(p, structure, xp=xp)
    held = p.reservoir[outside]
    zero = xp.zeros((p.channel_relative_permeability.shape[0], n + o))
    if potentials is None:
        rate = xp.where(own & (p.channel_relative_permeability > 0), xp.inf, 0.0)
        at_cell, at_outside = rate, xp.where(held, 0.0, rate)
    else:
        patch_voltage = xp.where(
            p.membrane_active, potentials[p.membrane_cell] - potentials[n + p.membrane_outside], 0.0
        )
        voltage = channel_voltage(patch_voltage, p, xp=xp)
        volume = xp.where(p.active, p.volume, 1.0)[cell]
        outside_volume = xp.where(p.outside_active, p.extracellular_volume, 1.0)[outside]
        opening = channel_opening(state.channel_gate, p.channel_laws, xp=xp, structure=structure)
        available = (opening * control.channel) * p.channel_abundance
        terms = None
        if _has_block(p):  # FR-51 (static): u, and the slopes' parts through the reversal.
            ci, co = physical_amounts(read, p)
            terms = channel_block_terms(
                state.channel_gate,
                xp.where(p.active, ci / p.volume, 1.0),
                xp.where(p.outside_active, co / p.extracellular_volume, 1.0),
                voltage,
                control.channel,
                p,
                xp=xp,
                structure=structure,
            )
            available = available * terms.block.u
        to_cell, to_outside = material_law.material_slope_per_s(
            voltage,
            p.valence,
            p.temperature,
            p.membrane_area[patch],
            p.channel_permeability * p.channel_relative_permeability,
            available,
            volume,
            outside_volume,
            xp=xp,
        )  # [species, channel]
        if terms is not None and shifts_declared(structure):  # FR-64: the block's reader row.
            ion = xp.arange(zero.shape[0])[:, None] == p.channel_shift_row[-1]
            to_cell = to_cell + xp.where(ion, terms.inside_through_e / volume, 0.0)
            to_outside = to_outside + xp.where(ion, terms.outside_through_e / outside_volume, 0.0)
            if vshift.PhShift.KEY in block_shift_kinds(structure):  # Each ion's, at its read end.
                side = p.channel_shift_outside[-1]
                to_cell = to_cell + xp.where(side, 0.0, terms.proton_slope / volume)
                to_outside = to_outside + xp.where(
                    side & ~held, terms.proton_slope / outside_volume, 0.0
                )
        mode = to_cell + to_outside
        at_cell = xp.where(own, xp.where(held, to_cell, mode), 0.0)
        at_outside = xp.where(own & ~held, mode, 0.0)
    rows = scatter(at_cell, zero, (cell,), xp=xp)
    rows = rows + scatter(at_outside, zero, (n + outside,), xp=xp)
    return xp.max(rows, axis=0)


def channel_to_membrane(value, p, *, xp=jnp):
    """Sum [species, channel] values into their patches [species, membrane]."""
    return scatter(value, xp.zeros_like(p.membrane_permeability), (p.channel_membranes,), xp=xp)


def channel_heat(heat, p, *, xp=jnp):
    return scatter(
        species_sum(heat, xp=xp), xp.zeros_like(p.membrane_area), (p.channel_membranes,), xp=xp
    )


def channel_current_A(flux, p, *, xp=np):
    """FR-34: each channel population's electric current [..., channel] (A, outward-positive:
    positive charge from its patch's cell to that patch's outside node, e sum_s z_s J_s, the
    convention of membrane_current_A and of the kinds' passive_current_A) from its outward flux
    [..., species, channel] (fmol/s): the recorded channel_flux_fmol_s at observed rows, one row or
    a stack of them, or clamped_channel_flux's. Host side by default; it records nothing."""
    charge = xp.moveaxis(p.valence * flux, -2, 0)  # [species, ..., channel], the fold's axis first.
    return CHARGE_PER_FMOL * species_sum(charge, xp=xp)


def clamped_channel_flux(
    state, control, p, voltages_V, *, xp=np, structure=None, block=False, one_way=False
):
    """FR-34, current at a declared voltage: each channel population's outward flux
    [species, channel] (fmol/s, the sign of channel_flux_fmol_s) and its current [channel] (A,
    outward-positive, channel_current_A) at the patch voltages phi_in - phi_out given [membrane]
    (V; a scalar applies to every patch), at a state and its controls.

    It is readouts' own path to the channel kernel: the kinds' stage read and the routing door where
    the structure declares them, the read's concentrations, the state's gates and the routed
    availabilities; then channel_rates itself, with the field's membrane voltage replaced by the one
    given. The gates are the state's, not their values at the declared voltage, so this is the
    population's instantaneous current there. Pure: nothing calls it and it records nothing, so no
    program or record changes (crossrev).

    The controls are the ones @3 receives: in a composite, the composite's control view
    (control_view(control, state, p), with the operators' factors and writes, as held_schedules
    holds them for its observations), never the composite's stored controls, which leave an
    operator's factor out (D265, finding 1).

    block (FR-51): where a population declares a block, also return, third, its
    ChannelBlockTerms at the same inputs (u, each mode's fractions, T_V, T_c,o and T_c,i), the
    stability rules' own terms. Refused in a world without a block.

    one_way (FR-50 phase 2): also return, last, each population's one-way fluxes (outward, inward)
    [species, channel] at the same inputs, channel_rates' own split (channel_one_way_split)."""
    if block and not _has_block(p):
        raise ConfigError("clamped_channel_flux(block=True) needs a world that declares a block")
    kinds = _kinds(structure)
    read = _stage_read(state, p, kinds, xp=xp)[0] if kinds else state
    if kinds and structure.routes:  # §7.4 (n): the routing door, after the read (static).
        control = _route(structure, kinds, read, control, p, xp=xp)[0]
    ci, co = physical_amounts(read, p)
    ci, co = (
        xp.where(p.active, ci / p.volume, 1.0),
        xp.where(p.outside_active, co / p.extracellular_volume, 1.0),
    )
    voltage = xp.broadcast_to(xp.asarray(voltages_V, dtype=float), p.membrane_area.shape)
    rates = channel_rates(
        state.channel_gate,
        ci,
        co,
        voltage,
        xp.zeros_like(p.membrane_permeability),  # No heat is asked for.
        control.channel,
        p,
        xp=xp,
        structure=structure,
        one_way=one_way,
    )
    flux = rates[0]
    split = (rates[5],) if one_way else ()
    if not block:
        return flux, channel_current_A(flux, p, xp=xp), *split
    terms = channel_block_terms(
        state.channel_gate,
        ci,
        co,
        channel_voltage(voltage, p, xp=xp),
        control.channel,
        p,
        xp=xp,
        structure=structure,
    )
    return flux, channel_current_A(flux, p, xp=xp), terms, *split


def empty_rows_declared(structure):
    """Whether the structure declares initially_empty rows (FR-59 landing 2; static)."""
    return structure is not None and bool(structure.initially_empty)


def _has_empty_rows(p):
    """Whether a layout carries FR-59 landing 2's closed-domain row masks (static)."""
    return hasattr(p, "empty_cell_rows")


def uses_nonnegative_nak(structure):
    """Whether the structure declares cells.cycle.nak_atp_mass_action_nonnegative@1 (static)."""
    return structure is not None and nak_nonnegative.LAW_ID in structure.pump_laws


def empty_initial_values(spec):
    """Layout masks for declared initially_empty rows: [species, cell_slot] and
    [species, extracellular_slot] bool arrays."""
    m, x = spec.model, spec.execution
    s = len(m.species_ids)
    cell_mask = np.zeros((s, x.capacity), dtype=bool)
    outside_mask = np.zeros((s, x.extracellular_capacity), dtype=bool)
    cids = {c.id: i for i, c in enumerate(m.cells)}
    oids = {o.id: i for i, o in enumerate(m.extracellular)}
    sids = {name: i for i, name in enumerate(m.species_ids)}
    for node_id, species_id in m.initially_empty:
        row = sids[species_id]
        if node_id in cids:
            cell_mask[row, cids[node_id]] = True
        else:
            outside_mask[row, oids[node_id]] = True
    return dict(empty_cell_rows=cell_mask, empty_outside_rows=outside_mask)


def _buffered_held_bath_kinds(model):
    """((kind ID, (held bath ID, ...)), ...) for declared stage-read kinds holding a held bath."""
    kinds = getattr(model, "kinds", ())
    if not kinds:
        return ()
    held_baths = {o.id for o in getattr(model, "extracellular", ()) if o.reservoir}
    if not held_baths:
        return ()
    registry = kind_registry.active()
    out = []
    for kind_id, declaration in sorted(kinds, key=lambda entry: entry[0]):
        kind = registry.lookup(kind_id)
        if kind.stage_read is None or kind.stage_rows is None:
            continue
        rows = tuple(kind.stage_rows(declaration))
        hits = sorted(
            {
                row[1]
                for row in rows
                if isinstance(row, (tuple, list)) and len(row) in (2, 3) and row[1] in held_baths
            }
        )
        if hits:
            out.append((kind_id, tuple(hits)))
    return tuple(out)


def _buffered_held_baths(model):
    """Whether any declared stage read holds rows on a held bath (FR-80)."""
    return bool(_buffered_held_bath_kinds(model))


def buffered_held_baths_declared(structure):
    """Whether the structure declares buffered held baths (FR-80; static)."""
    return structure is not None and structure.buffered_held_baths


def buffered_bath_initial_values(spec, entries):
    """Host-side layout fields for buffered held baths (FR-80): exact equilibrium free
    concentrations [species, extracellular_slot] for reservoir work. Fails closed if any
    stage-read kind other than cells.kind.rapid_proton_buffer@1 targets a held bath."""
    from cells.kinds import proton_buffer

    hits = _buffered_held_bath_kinds(spec.model)
    unknown = [(kind_id, baths) for kind_id, baths in hits if kind_id != proton_buffer.KIND_ID]
    if unknown:
        kind_id, baths = unknown[0]
        raise ConfigError(
            f"Stage read {kind_id} holds held bath {baths[0]}: only {proton_buffer.KIND_ID} "
            "(version 1 or cells.binding.rapid_binding@1) is qualified for buffered held-bath "
            "reservoir thermodynamics (FR-80; fails closed)"
        )
    mask, conc = proton_buffer.held_bath_free_concentrations(entries)
    return dict(reservoir_free_mask=mask, reservoir_free_concentration_mM=conc)


def nak_pump_rates(ci, co, delta_mu, control, p, *, xp=jnp, structure=None, voltage=None):
    """(Rates, domain arguments) of the Na/K pump law at its patches' inputs [species, membrane].

    Undeclared (§7.4 (c)): its kernel is not traced; its rates are exact zeros, which today's
    masked expressions turn into the same bits as a pump-free membrane's padding (whose drive and
    cycle energy are exactly +0.0), and its arguments are None (no domain to check).
    Where cells.cycle.nak_atp_mass_action_nonnegative@1 is declared (FR-59 landing 2), its
    closed-domain kernel is evaluated from the four ion concentrations and patch voltage.
    """
    if uses_nonnegative_nak(structure):
        slots = xp.arange(p.pump_capacity.shape[-1])
        present = p.pump_present
        args = (
            xp.where(present, ci[..., p.pump_sodium_species, slots], 1.0),
            xp.where(present, co[..., p.pump_sodium_species, slots], 1.0),
            xp.where(present, ci[..., p.pump_potassium_species, slots], 1.0),
            xp.where(present, co[..., p.pump_potassium_species, slots], 1.0),
            xp.where(present, voltage, 0.0),
            xp.where(present, p.temperature, 298.15),
            pumps.pump_parameters(p),
            control.pump,
        )
        return nak_nonnegative.kinetics(*args, xp=xp), args
    if structure is not None and pump.LAW_ID not in structure.pump_laws:
        zero = xp.zeros_like(p.pump_capacity)
        return pump.Rates(zero, zero, zero), None
    args = (
        *pumps.role_inputs(ci, co, delta_mu, p.temperature, p, xp=xp),
        pumps.pump_parameters(p),
        control.pump,
    )
    return pump.kinetics(*args, xp=xp), args


def calcium_pump_rates(ci, co, voltage, control, p, *, xp=jnp, structure=None):
    """surface_pump_v2.calcium_rates where the calcium pump law is declared; else its exact zeros.

    (cycles, dissipation, metabolic power, affinity, domain arguments or None), with the zeros
    through calcium_rates' own expressions, so a pump-free membrane keeps today's bits.
    """
    if structure is not None and calcium_atpase.LAW_ID not in structure.pump_laws:
        zero = xp.zeros_like(p.calcium_pump_capacity)
        cycles = xp.where(p.calcium_pump_present, zero, 0.0)
        affinity = xp.where(p.calcium_pump_present, zero, 0.0)
        return cycles, -1e-3 * cycles * zero, -1e-3 * cycles * zero, affinity, None
    return second.calcium_rates(ci, co, voltage, control, p, xp=xp)


def junction_gate_rhs(gate, junction_voltage, p, *, xp=jnp, structure=None):
    """The junction law's gate derivative; exact zeros, with no kernel, where none is declared.

    Callers keep today's mask on active junctions, so the catalogue path's program is today's.
    """
    if structure is not None and not structure.junction_laws:
        return xp.zeros_like(gate)
    return junction_gate.rhs(gate, junction_voltage, kinetic.junction_parameters(p), xp=xp)


def series_kinetics(voltage, p, structure, *, xp=jnp):
    """FR-30: each cells.junction.junction_series_gates@1 gate's Rates at the junction voltages [edge], in GATES
    order (the law's own kinetics, with the layout's parameters); a padded edge's relaxation is 1,
    so no update divides by its zero rates (its gates are held)."""
    kinds = structure.junction_series_kinds
    rates = series_gates.kinetics(voltage, series_parameters(p, kinds), kinds=kinds, xp=xp)
    return tuple(
        r._replace(relaxation_per_s=xp.where(p.junction_active, r.relaxation_per_s, 1.0))
        for r in rates
    )


def series_junction_rates(state, junction_voltage, p, structure, *, xp=jnp):
    """FR-30 (S2): (junction_gate's rate [edge], each gate's [series_gate, edge]), 0 on padded
    edges: each gate's own rhs, and the conductance's the product's (the chain rule). The step
    never integrates junction_gate: it sets it to the gates' product at every stage."""
    kinds = structure.junction_series_kinds
    gates = getattr(state, SERIES_GATES)
    each = series_gates.rhs(
        tuple(gates[k] for k in range(len(kinds))),
        junction_voltage,
        series_parameters(p, kinds),
        kinds=kinds,
        xp=xp,
    )
    total = xp.zeros_like(state.junction_gate)
    for k, rate in enumerate(each):
        others = xp.ones_like(state.junction_gate)
        for j in range(len(kinds)):
            others = others if j == k else others * gates[j]
        total = total + others * rate
    each = xp.stack([xp.where(p.junction_active, rate, 0.0) for rate in each])
    return xp.where(p.junction_active, total, 0.0), each


def series_conductance(gates, p, *, xp=jnp):
    """FR-30 (S2): each junction's conductance factor [edge], its gates' product; 0 padded."""
    product = series_gates.conductance(tuple(gates[k] for k in range(gates.shape[0])), xp=xp)
    return xp.where(p.junction_active, product, 0.0)


def series_stage(stage, start, p, *, xp=jnp):
    """FR-30 (S2), a tableau stage: its junction_gate set to its gates' product, as the tableau
    moved them from the step's start (`start`, for the order test's planted stale product)."""
    del start
    return with_series_conductance(stage, p, xp=xp)


def with_series_conductance(state, p, *, xp=jnp):
    """state with junction_gate set to its gates' product (S2: computed, never integrated)."""
    return state._replace(junction_gate=series_conductance(getattr(state, SERIES_GATES), p, xp=xp))


def series_junction_domain(state, junction_voltage, availability, p, structure, *, xp=jnp):
    """FR-30: every active junction on its law's domain, gate by gate (the law's domain_valid)."""
    kinds = structure.junction_series_kinds
    gates = getattr(state, SERIES_GATES)
    ok = series_gates.domain_valid(
        tuple(gates[k] for k in range(len(kinds))),
        junction_voltage,
        series_parameters(p, kinds),
        availability,
        kinds=kinds,
        xp=xp,
    )
    return xp.all(xp.where(p.junction_active, ok, True))


def series_rate_bound(spec):
    """FR-30: a bound (1/s) on a series world's junction gates' relaxation rates over the
    voltage domain, for the tableau's junction-gate step bound (N2 lifts it): each gate's α + β is
    convex in its exponent, so its largest value lies at |V| = 0 or the domain's edge. A gate
    whose residual is 1 is pinned open and sets none."""
    rates = [0.0]
    edges = (0.0, series_gates.MAX_ABS_VOLTAGE_V)
    for junction in spec.model.junctions:
        for gate in junction.gates:
            values = series_gate_parameters_of(gate)
            if series_gates.residual_of(gate.kind, values) >= 1.0:
                continue
            for v in edges:
                rate = series_gates.gate_kinetics(gate.kind, np.asarray(v), values, xp=np)
                rates.append(float(rate.relaxation_per_s))
    return max(rates)


def series_gate_parameters_of(gate):
    """A parsed SeriesGate's parameters as its kind's type (host values)."""
    return series_parameter_type(gate.kind)(*gate.parameters)


def host_gated_pumps(p, structure, *, xp=jnp):
    """B1 (docs/CORE_SEAMS_DESIGN.md §4.2, §4.5 Q1): the layout @3's pump laws see, each pump idle
    where its host is closed.

    Where the structure declares a closer (padding_fill) beside a pump law, each Na/K and Ca²⁺
    pump's presence is and-ed with its patch's activity through the host table: the view's, so a
    pump on a patch a closer has closed reads as a padded slot's (neutral inputs inside its domain;
    exact zeros for its cycles, heat, work and affinity) at every stage, on the host and the
    device. Its state (cycles and booked energy, history) is untouched. Static: in every other
    structure the layout is returned as it is, so closer-free and pump-free worlds keep their
    programs; no world of G1's or crossrev's declares both (18 November 2026)."""
    if structure is None or not (structure.padding_fill and structure.pump_laws):
        return p
    patches = host_table(p, xp=xp).active[: p.membrane_active.size]
    return p._replace(
        pump_present=p.pump_present & patches,
        calcium_pump_present=p.calcium_pump_present & patches,
    )


# Q2, the presence gate (docs/CORE_SEAMS_DESIGN.md §18 at 931b6606), in the form of B1's pump gate:
# where a closer is declared, each kind's entity is absent where its host is closed. @3's slot axes
# that are hosts themselves, by the host kind they index (kind_registry.AXIS_HOST_KINDS reversed).
SLOT_AXIS_HOSTS = MappingProxyType(
    {axis: host for host, axis in kind_registry.AXIS_HOST_KINDS.items()}
)


def _host_activity(host_kind, p, *, xp):
    """[host] one host kind's activity: cells' and outside nodes' masks, and patches' and
    junctions' through the host table (patches first, then junctions)."""
    if host_kind == "cell":
        return p.active
    if host_kind == "outside_node":
        return p.outside_active
    hosts, m = host_table(p, xp=xp).active, p.membrane_active.size
    return hosts[:m] if host_kind == "patch" else hosts[m:]


def _channel_activity(p, *, xp):
    """[channel slot] each population's activity: its own slot's and its patch's, as a
    composite's close() closes a population on a closed patch."""
    return p.channel_active & _host_activity("patch", p, xp=xp)[p.channel_membranes]


def _face_activity(p, *, xp):
    """[face slot] each face's activity: its own slot's and both its outside nodes', as close()
    closes a face at a closed node."""
    nodes = _host_activity("outside_node", p, xp=xp)
    return p.face_active & nodes[p.face_sender] & nodes[p.face_receiver]


# Q2's hosts for @3's slot axes that index no host kind (the lead's ruling of 19 November 2026,
# the operators owner's finding: a planted kind's channel_slot presence met the gate as a
# KeyError): channel populations and faces, each active where its slot and its hosts are.
SLOT_ACTIVITY = MappingProxyType({"channel_slot": _channel_activity, "face_slot": _face_activity})
# Every @3 slot axis whose entities the presence gate closes: one list for the gate and for the
# composite's lifecycle check of the axes it can host.
PRESENCE_SLOT_AXES = (*SLOT_AXIS_HOSTS, *SLOT_ACTIVITY)


def entity_activity(kind, axis, p, *, xp=jnp):
    """[entity] each of a kind's entities' host activity on one of its entity axes: an @3 slot
    axis that indexes a host kind is its own host (SLOT_AXIS_HOSTS); a channel population or a face
    is active where its slot and its hosts are (SLOT_ACTIVITY); an own axis names its host kind and
    the layout field of each entity's host index (kind.axis_hosts, AxisHost(kind, index))."""
    if axis in SLOT_AXIS_HOSTS:
        return _host_activity(SLOT_AXIS_HOSTS[axis], p, xp=xp)
    if axis in SLOT_ACTIVITY:
        return SLOT_ACTIVITY[axis](p, xp=xp)
    host = kind.axis_hosts[axis]
    return _host_activity(host.kind, p, xp=xp)[getattr(p, host.index)]


def presence_gated(p, structure, *, xp=jnp):
    """Q2 (CORE_SEAMS §18 at 931b6606): the layout the declared kinds' rates, readouts, stage
    checks and stage terms see, each entity absent where its host is closed.

    Where the structure declares a closer (padding_fill) beside declared kinds, each presence field
    a bound kind declares (kind_registry.presence_fields, F's contract: one or more bool
    masks per entity axis, the lead's ruling (2)) is and-ed with its entities' host activity through
    axis_hosts and the host table, on the host and the device. Kinds already give exact zeros where
    an entity is absent, which the binding check holds them to (_check_presence), so kind code is
    unchanged. The kinds' state, stage reads, bookings and ledger terms see the layout as it is, so
    a closed entity's history keeps counting. Static: in every other structure the layout is
    returned as it is, so closer-free worlds keep their programs."""
    if structure is None or not (structure.padding_fill and structure.kinds):
        return p
    gated = {}
    for kind in _kinds(structure):
        for axis, names in kind_registry.presence_fields(kind).items():
            activity = entity_activity(kind, axis, p, xp=xp)
            for name in names:
                mask = getattr(p, name)
                if mask.shape[-1]:  # Static: an empty mask (an undeclared law's) stays empty.
                    gated[name] = mask & activity
    return p._replace(**gated) if gated else p


KindRates = kind_registry.KindRates  # The kind contract's (§8.5 of docs/CORE_SEAMS_DESIGN.md).
LabelView = kind_registry.LabelView  # The kind contract's too: FR-42's end of a step.
OWN_SINK = kind_registry.qualified(MODEL_ID)  # @3 as the sink of its channel field (B1's door).
# FR-34's record of the effective availability: recorded only where the door routes into @3's
# channels (routes_into_channels), the one place it differs from channel_availability.
EFFECTIVE_AVAILABILITY = "channel_effective_availability"


def routes_into_channels(structure):
    """Whether the structure routes factors into @3's own channel slots (B1's door; static)."""
    return structure is not None and any(sink == OWN_SINK for sink, *_ in structure.routes)


# FR-30 (D262): cells.junction.junction_series_gates@1's state and layout fields, present only where the
# structure's junctions take that law (series_junctions); junction_gate then holds the
# junction's conductance, the product of its gates' factors (S2).
SERIES_GATES = "junction_series_gates"  # [series_gate, edge_slot]: each gate's factor c in [r, 1].
SERIES_GATES_AXES = ("series_gate", "edge_slot")
SERIES_PARAMETERS = "junction_series_parameters"  # [series_gate, series_parameter, edge_slot].
SERIES_PARAMETER_SLOTS = max(
    len(junction_gate.Parameters._fields), len(series_gates.BoltzmannEyring._fields)
)


def series_junctions(structure):
    """Whether the structure's junctions take cells.junction.junction_series_gates@1 (static)."""
    return structure is not None and bool(structure.junction_series_kinds)


def declares_series_junctions(model):
    """Whether a parsed model's junctions take cells.junction.junction_series_gates@1 (from the definition)."""
    return any(j.law == SERIES_GATE_LAW_ID for j in model.junctions)


def _kinds(structure):
    """The declared kinds' declarations, in hook order, each bound to its structure entry's
    fields (§7.4 (n) 5); none for today's structures."""
    if structure is None or not structure.kinds:
        return ()
    registry, entries = kind_registry.active(), dict(structure.kinds)
    return tuple(
        kind_registry.bound(registry.lookup(kind_id), entries[kind_id])
        for kind_id in hook_order(structure)
    )


def _route(structure, kinds, read, control, p, *, xp):
    """§7.4 (n), the routing door, at one stage: (the control with each routed slot set to its
    held value x its sources' factors, a left fold in declared order; valid: every factor finite
    and in [0, 1]). The factors are the sources' at the stage's read state. Static: without
    routes the control is returned as it is, and no factor is evaluated. The routed slots are the
    kinds' own control fields' and @3's own channel slots (B1's door)."""
    if structure is None or not structure.routes:
        return control, True
    by_id = {kind_registry.qualified(kind.kind_id): kind for kind in kinds}
    sources = sorted({kind_id for *_, named in structure.routes for kind_id, _ in named})
    values, valid = {}, True
    for kind_id in sources:
        factors = by_id[kind_id].factors(read, p, xp=xp)
        valid = valid & xp.all(xp.isfinite(factors) & (factors >= 0) & (factors <= 1))
        values[kind_id] = factors
    fields = {}
    for _, name, slot, named in structure.routes:
        held = fields.get(name, getattr(control, name))
        value = held[slot]
        for kind_id, position in named:  # The left fold, in declared order.
            value = value * values[kind_id][position]
        if xp is np:
            held = np.array(held, dtype=np.float64, copy=True)
            held[slot] = value
        else:
            held = held.at[slot].set(value)
        fields[name] = held
    return control._replace(**fields), valid


def _routes(model):
    """§7.4 (n): the routing door's table for a parsed model block, resolved at binding: ((sink
    kind ID, control field, slot, ((source kind ID, position), ...)), ...) in canonical kind
    order, then @3's own channel slots; () without a sink. Refused: an unknown source ID, one that
    two kinds expose, a field that is not the sink's own control field, and a slot routed twice.

    @3 is the sink of its own `channel` field (B1's door, docs/CORE_SEAMS_DESIGN.md §4.3): each
    population whose entry declares factors routes its slot, its position among the channels,
    through its sources, so "a sink routes its own control fields only" holds (sink ID: @3's
    namespaced model ID)."""
    registry, declared = kind_registry.active(), getattr(model, "kinds", ())
    sources = {}
    for kind_id, declaration in declared:
        kind = registry.lookup(kind_id)
        if kind.factor_sources is None:
            continue
        for position, source in enumerate(kind.factor_sources(declaration)):
            if source in sources:
                raise ConfigError(
                    f"Factor source {source!r} is exposed by {sources[source][0]} and {kind_id}"
                )
            sources[source] = (kind_id, position)
    routes, taken = [], set()
    for kind_id, declaration in declared:
        kind = registry.lookup(kind_id)
        if kind.routed_controls is None:
            continue
        entry = kind.structure_entry(declaration) if kind.structure_entry else ()
        own = kind_registry.bound(kind, entry).control_fields
        for name, slot, named in kind.routed_controls(declaration):
            where = f"Kind {kind_id}'s routed control {name}[{slot}]"
            if name not in own:
                raise ConfigError(f"{where}: a sink routes its own control fields only")
            if (name, slot) in taken:
                raise ConfigError(f"{where} is routed twice")
            taken.add((name, slot))
            unknown = [source for source in named if source not in sources]
            if unknown:
                raise ConfigError(f"{where} names unknown factor sources {unknown}")
            routes.append((kind_id, name, slot, tuple(sources[source] for source in named)))
    for slot, channel_id, named in channel_factors(model):  # B1: @3, the sink of its channels.
        unknown = [source for source in named if source not in sources]
        if unknown:
            raise ConfigError(
                f"Channel population {channel_id}'s factors name unknown factor sources {unknown}"
                + ("" if declared else " (only a declared kind exposes factors)")
            )
        routes.append((OWN_SINK, "channel", slot, tuple(sources[source] for source in named)))
    return tuple(routes)


def _feedback_rows(kind, declaration):
    """(a kind's rows read per source, its rows moved per routed slot), each as its feedback hook
    names them, None where it has none; a malformed result is refused by name."""
    try:
        return (
            kind_registry.kind_factor_rows(kind, declaration),
            kind_registry.kind_routed_rows(kind, declaration),
        )
    except ValueError as error:
        raise ConfigError(f"Kind {kind.kind_id}'s feedback hooks are refused: {error}") from error


class LoopNames(NamedTuple):
    """The routing door's two sides by name, for the loops its slots close (_loop_names)."""

    moved: object  # {(sink kind ID, control field, slot): ((species, node a, node b), ...)}
    pairs: object  # {source kind ID: ((species, node), ...)}, its sources' pairs flattened
    own: object  # {(source kind ID, position among its sources): its positions in `pairs`}


def _loop_names(model):
    """LoopNames of a parsed model block: the rows each routed slot moves, from the sinks'
    routed_rows and, for @3's own channel slots, the permeant ions of the population across its
    patch; and the rows each source reads, from the sources' factor_rows (kind_registry.Kind, a
    factor's feedback). A kind without its hook has no entry. Refused: a malformed hook result, and
    a species or node that the model does not declare."""
    registry, names = kind_registry.active(), LoopNames({}, {}, {})
    known = {*model.species_ids}, {x.id for x in (*model.cells, *model.extracellular)}

    def check(kind_id, hook, rows):
        for species, *nodes in rows:
            unknown = [species] if species not in known[0] else []
            unknown += [node for node in nodes if node not in known[1]]
            if unknown:
                raise ConfigError(
                    f"Kind {kind_id}'s {hook} names {unknown[0]!r}, which the model does not "
                    "declare"
                )

    for kind_id, declaration in getattr(model, "kinds", ()):
        kind = registry.lookup(kind_id)
        reads, moves = _feedback_rows(kind, declaration)
        for position, rows in enumerate(reads or ()):
            check(kind_id, "factor_rows", rows)
            flat = names.pairs.get(kind_id, ())
            names.own[kind_id, position] = tuple(range(len(flat), len(flat) + len(rows)))
            names.pairs[kind_id] = (*flat, *rows)
        if moves is not None:
            slots = kind.routed_controls(declaration)
            for (field_name, slot, _), rows in zip(slots, moves, strict=True):
                check(kind_id, "routed_rows", rows)
                names.moved[kind_id, field_name, slot] = rows
    ends = {patch.id: (patch.inside, patch.outside) for patch in model.membranes}
    for slot, _, _ in channel_factors(model):
        population = model.channels[slot]
        names.moved[OWN_SINK, "channel", slot] = tuple(
            (ion.species_id, *ends[population.membrane_id])
            for ion in population.permeant_ions
            if ion.relative_permeability
        )
    return names


def _refuse_unbounded_loop(model, names, route):
    """The refusal by name of a routed slot whose sink has neither feedback hook, where a source of
    the slot that has its hooks reads a row the sink's kind moves, at a node that is not a held
    bath. Its moved_rows stand in for the slot's: without routed_rows the core cannot tell which of
    them the slot moves, so the loop would have no bound."""
    registry, declarations = kind_registry.active(), dict(model.kinds)
    sink, field_name, slot, named = route
    kind = registry.lookup(sink)
    moved = kind.moved_rows(declarations[sink]) if kind.moved_rows is not None else ()
    ends = {tuple(row[:2]) for row in moved}
    held = {node.id for node in model.extracellular if node.reservoir}
    for kind_id, position in named:
        for pair in names.own.get((kind_id, position), ()):
            species, node = names.pairs[kind_id][pair]
            if (species, node) in ends and node not in held:
                source = registry.lookup(kind_id).factor_sources(declarations[kind_id])[position]
                raise ConfigError(
                    f"{sink} routes {field_name}[{slot}], which {source!r} drives from {species} "
                    f"at {node}, but declares no routed_flux: the loop has no bound"
                )


def _loops(model, routes):
    """InnerStructure.loops of a parsed model block, from the names of the door's two sides
    (_loop_names): the read pairs and the moved rows of each routed slot that closes a loop on its
    own gate. A pair closes one where a source of the slot reads, at a node that is not a held bath,
    a row that the slot moves there (a held amount does not move); every row of the slot then pairs
    with it, since each row's flux depends on the factor. () where no slot does, and where a source
    has no hooks; a sink without hooks is refused where one would (_refuse_unbounded_loop)."""
    if not routes:
        return ()
    names, loops = _loop_names(model), []
    held = {node.id for node in model.extracellular if node.reservoir}
    for position, route in enumerate(routes):
        rows = names.moved.get(route[:3])
        if rows is None:
            _refuse_unbounded_loop(model, names, route)
            continue
        ends = {(species, node) for species, *nodes in rows for node in nodes}
        closing = {
            (kind_id, pair)
            for kind_id, source in route[3]
            for pair in names.own.get((kind_id, source), ())
            if names.pairs[kind_id][pair] in ends and names.pairs[kind_id][pair][1] not in held
        }
        loops += [((position, row), pair) for row in range(len(rows)) for pair in sorted(closing)]
    return tuple(loops)


def loops_declared(structure):
    """Whether a routed slot closes a loop on its own gate (InnerStructure.loops; static)."""
    return structure is not None and bool(structure.loops)


def loop_positions(structure):
    """(the moved rows (route, row), the read pairs (source kind ID, pair)) that the structure's
    loops name, each once and in order: the layout's [M] and [P] (static)."""
    moves = tuple(dict.fromkeys(m for m, _ in structure.loops))
    return moves, tuple(sorted({pair for _, pair in structure.loops}))


def loop_initial_values(spec, structure):
    """The loops' layout fields (LOOP_LAYOUT_FIELDS): the species rows and the nodes of the moved
    rows and the read pairs that structure.loops names."""
    names, (moves, pairs) = _loop_names(spec.model), loop_positions(structure)
    species = {name: i for i, name in enumerate(spec.model.species_ids)}
    nodes = {name: i for i, name in enumerate(node_ids(spec)) if name is not None}
    moved = [names.moved[structure.routes[route][:3]][row] for route, row in moves]
    read = [names.pairs[kind_id][pair] for kind_id, pair in pairs]

    def indices(index, ids):
        return np.asarray([index[name] for name in ids], dtype=np.int64)

    return dict(
        loop_pair_row=indices(species, (name for name, _ in read)),
        loop_pair_node=indices(nodes, (node for _, node in read)),
        loop_flux_row=indices(species, (name for name, _, _ in moved)),
        loop_flux_end_a=indices(nodes, (a for _, a, _ in moved)),
        loop_flux_end_b=indices(nodes, (b for _, _, b in moved)),
    )


def _loop_fluxes(state, read, potentials, control, p, *, xp, structure, kinds):
    """[M] the flux (fmol/s, of either sign) of each moved row that closes a loop, at the routed
    control: its sink's routed_flux, or for @3's own channel slots channel_rates'."""
    by_id = {kind_registry.qualified(kind.kind_id): kind for kind in kinds}
    groups, parts, order = {}, [], []
    for m, (route, _) in enumerate(loop_positions(structure)[0]):
        sink, field_name, slot, _ = structure.routes[route]
        groups.setdefault(sink, {}).setdefault(field_name, []).append((m, slot))
    for sink, fields in groups.items():
        if sink == OWN_SINK:
            n = p.active.size
            ci, co = physical_amounts(read, p)
            voltage = potentials[p.membrane_cell] - potentials[n + p.membrane_outside]
            flux = channel_rates(
                state.channel_gate,
                xp.where(p.active, ci / p.volume, 1.0),
                xp.where(p.outside_active, co / p.extracellular_volume, 1.0),
                xp.where(p.membrane_active, voltage, 0.0),
                xp.zeros_like(p.membrane_permeability),  # No heat is asked for.
                control.channel,
                p,
                xp=xp,
                structure=structure,
            )[0]
            fluxes = {"channel": flux}
        else:
            fluxes = by_id[sink].routed_flux(read, potentials, control, p, xp=xp)
        for field_name, entries in fields.items():
            at, slots = (np.asarray(values) for values in zip(*entries, strict=True))
            parts.append(fluxes[field_name][p.loop_flux_row[at], slots])
            order += list(at)
    return xp.concatenate(parts)[np.argsort(order)]


def loop_material_rates(state, read, potentials, control, p, *, xp=jnp, structure=None, kinds=()):
    """The material rates (1/s) per node [cells, then outside nodes] of the loops that routed slots
    close on their own gates (InnerStructure.loops), at the stage's read amounts (`read`), gates,
    potentials and routed control (docs/CALCIUM_STORE_AND_CHANNELS_DESIGN.md §6.5). A slot's flux J
    of a row holds its factor f, and a source of the slot reads the amount n that the slot moves, so
    |dJ/dn| has the part (|J| |d ln f/d ln n|) / n through f. Each moved row and each pair of its
    slot that closes a loop adds it at both ends of the row; a node's rate is the largest of its
    rows. J is the routed flux: the held one, without f, does not vanish with the amount. The
    product comes before the division and n is at least the smallest normal float, so a zero amount,
    where J is 0 too, gives 0 and not a NaN. Without potentials it fails closed: +inf at both ends
    of each such row.

    Not bounded: a loop through two routes, and one through a source without its feedback hooks
    (kind_registry.Kind). Where a closure owns the row read, n is the free amount while the route
    moves the total, and the closure's own slope is not in the rate."""
    moves, pairs = loop_positions(structure)
    amounts = xp.concatenate(physical_amounts(read, p), axis=1)  # [species, node], fmol.
    if potentials is None:
        rate = xp.full(len(moves), xp.inf)
    else:
        flux = _loop_fluxes(
            state, read, potentials, control, p, xp=xp, structure=structure, kinds=kinds
        )
        own = {}  # {source kind ID: its pairs that close a loop}, both in order.
        for kind_id, pair in pairs:
            own.setdefault(kind_id, []).append(pair)
        by_id = {kind_registry.qualified(kind.kind_id): kind for kind in kinds}
        slopes = xp.concatenate(
            [
                by_id[kind_id].factor_log_slopes(read, p, xp=xp)[np.asarray(positions)]
                for kind_id, positions in own.items()
            ]
        )
        floor = np.finfo(np.float64).tiny
        amount = xp.maximum(amounts[p.loop_pair_row, p.loop_pair_node], floor)
        place, entry = ({x: i for i, x in enumerate(names)} for names in (moves, pairs))
        m = np.asarray([place[move] for move, _ in structure.loops])
        q = np.asarray([entry[pair] for _, pair in structure.loops])
        product = xp.abs(flux)[m] * xp.abs(slopes)[q]
        rate = scatter(product / amount[q], xp.zeros(len(moves)), (m,), xp=xp)
    zero = xp.zeros_like(amounts)
    rows = scatter(rate, zero, (p.loop_flux_row, p.loop_flux_end_a), xp=xp)
    rows = rows + scatter(rate, zero, (p.loop_flux_row, p.loop_flux_end_b), xp=xp)
    return xp.max(rows, axis=0)


def _stage_read(state, p, kinds, *, xp):
    """The kinds' stage reads, composed in hook order: (the state whose amounts the rates read,
    valid). A failed read refuses the step (§7.4 (g) 1)."""
    valid = True
    for kind in kinds:
        if kind.stage_read is not None:
            state, ok = kind.stage_read(state, p, xp=xp)
            valid = valid & ok
    return state, valid


def _field_values(state, read, control, p, *, xp):
    """tissue.field_values with the stage read's concentrations and the stored rows' charges: a
    read changes the concentrations the rates see, never a node's charge (§7.4 (k); FR-4's H_eq
    and buffer totals carry the charge). Today's call, unchanged, when nothing is read and no
    forms face or initially_empty mask is declared; the forms faces' movers join the offsets'
    current balance (static)."""
    forms = _has_forms(p)
    empty = _has_empty_rows(p)
    if read is state and not forms and not empty:
        return tissue.field_values(state, control, p, xp=xp)
    ci, co = physical_amounts(read, p)
    q = tissue.charge_increment(state, p, xp=xp)
    n = p.active.size
    # Today's operation order (crossrev compares the program text): the cells' concentrations,
    # then the outside nodes'.
    ci = xp.where(p.active, ci / p.volume, 1.0)
    co = xp.where(p.outside_active, co / p.extracellular_volume, 1.0)
    return field.solve(
        ci,
        co,
        p.initial_cell_charge_C + q[:n],
        p.initial_outside_charge_C + q[n:],
        control.membrane,
        control.junction,
        p.boundary_V,
        tissue.field_layout(p),
        xp=xp,
        **({"forms": forms_field(co, p, xp=xp)} if forms else {}),
        **({"empty_masks": (p.empty_cell_rows, p.empty_outside_rows)} if empty else {}),
    )


def forms_rates(read, potential, p, *, xp):
    """The forms faces' point law at a state's read and its node potentials: (their rates
    (surface_transport.FormsRates), each outside node's inflow [species, outside node])."""
    n = p.active.size
    _, co = physical_amounts(read, p)
    co = xp.where(p.outside_active, co / p.extracellular_volume, 1.0)
    faces = forms_faces_of(p)
    left, right = forms_ends(co, p, xp=xp)
    outside = potential[n:]
    rates = surface.forms_face_transport(
        left, right, outside[faces.sender] - outside[faces.receiver], p.temperature, faces, xp=xp
    )
    _, inflow = surface.forms_row_rates(rates.flux_fmol_s, faces, p.outside_active.size, xp=xp)
    return rates, inflow


def _stage_checks(kinds, read, cell, outside, p, *, xp):
    """The kinds' stage checks at the stage's total node rates (§7.4 (k)); true without any."""
    valid = True
    for kind in kinds:
        if kind.stage_check is not None:
            valid = valid & kind.stage_check(read, cell, outside, p, xp=xp)
    return valid


def _kind_rates(kinds, state, potentials, control, p, *, xp):
    """Each kind's rates at the stage, in hook order. A kind's derivatives name only its own
    state fields (kinds bound to their entries; the keys are checked while tracing)."""
    rates = []
    for kind in kinds:
        if kind.rates:
            kr = kind.rates(state, potentials, control, p, xp=xp)
            kind_registry.refuse_foreign_writes(
                kind, "rates", kr.derivatives, kind.state_fields, "state"
            )
            rates.append(kr)
    return rates


def _with_kind_derivatives(base, rates, structure, state, *, xp, extra=None):
    """base's derivative in the structure's state type, the kinds' fields by name, and extra's
    ({field: rate}: FR-30's series gates)."""
    types = kind_types(structure)
    derivatives = dict(extra or {})
    for kr in rates:
        derivatives |= kr.derivatives
    own = types.STATE_TYPE._fields[len(STATE_TYPE._fields) :]
    return types.STATE_TYPE(
        **base._asdict(),
        **{
            f: derivatives[f] if f in derivatives else xp.zeros_like(getattr(state, f)) for f in own
        },
    )


def _kind_bookings(kinds, applied, start, end, control, p, dt, *, xp):
    """Every kind's book hook on the same end state (before any kind books), each writing only its
    own state fields, so bookings commute and their order cannot matter (§7.4 (k)). Each receives
    the step's held control (§7.4 (l) 5: constant over the step), so a kind can book an exact
    per-step update at the step's values. Returns ({field: value}, valid): a booking may refuse
    the step (§7.5's negative exact share)."""
    booked, valid = {}, True
    for kind in kinds:
        if kind.book is None:
            continue
        values, ok = kind.book(applied, start, end, control, p, dt, xp=xp)
        foreign = set(values) - set(kind.state_fields)
        if foreign:
            raise ValueError(
                f"Kind {kind.kind_id}'s book writes {sorted(foreign)}; a booking writes only "
                "its own state fields"
            )
        booked |= values
        valid = valid & ok
    return booked, valid


def _stage_extrema(kinds, start, states, rates, p, *, xp):
    """Gap 7: each kind's stage_values at every explicit stage (its read state and the stage's
    total node rates, as stage_check sees them), reduced over the stages as its stage_extrema
    say, from the step start's value: {own state field: running extremum}."""
    out = {}
    for kind in kinds:
        if kind.stage_values is None:
            continue
        how = dict(kind.stage_extrema)
        per_stage = [
            kind.stage_values(
                _stage_read(state, p, kinds, xp=xp)[0],
                stage_rates.amount_increment,
                stage_rates.extracellular_amount_increment,
                p,
                xp=xp,
            )
            for state, stage_rates in zip(states, rates, strict=True)
        ]
        for name in per_stage[0]:
            if name not in kind.state_fields or how.get(name) not in ("max", "min"):
                raise ValueError(
                    f"Kind {kind.kind_id}'s stage value {name} is not one of its state fields "
                    "with a declared extremum (max or min)"
                )
            reduce = xp.maximum if how[name] == "max" else xp.minimum
            value = getattr(start, name)
            for values in per_stage:
                value = reduce(value, values[name])
            out[name] = value
    return out


def _availabilities(control, kinds):
    """Rule (d): today's control fields and the kinds' availability controls (those of kinds
    without a control_domain hook), each held to [0, 1]."""
    names = list(Control._fields)
    for kind in kinds:
        if kind.control_domain is None:
            names.extend(kind.control_fields)
    return [getattr(control, name) for name in names]


def readouts(state, control, p, *, xp=jnp, membrane_process=None, structure=None):
    """surface_pump_v2.readouts with the channel populations' currents and gate rates.

    membrane_process: the opt-in extra membrane process (module docstring). structure: the
    declared structure (§7.4), or None for today's dispatch over the full catalogue.
    """
    from cells.execution.schedule import SurfaceControl

    kinds = _kinds(structure)
    read, read_valid = _stage_read(state, p, kinds, xp=xp) if kinds else (state, True)
    if kinds and structure.routes:  # §7.4 (n): the routing door, after the read (static).
        control, routed = _route(structure, kinds, read, control, p, xp=xp)
        read_valid = read_valid & routed
    v = _field_values(  # §7.4 (k): the rates read `read`; the field solve the stored charges.
        state,
        read,
        SurfaceControl(control.membrane, control.junction * state.junction_gate),
        p,
        xp=xp,
    )
    r, n = v.rates, p.active.size
    ci, co = physical_amounts(read, p)
    ci, co = (
        xp.where(p.active, ci / p.volume, 1.0),
        xp.where(p.outside_active, co / p.extracellular_volume, 1.0),
    )
    channel, channel_d, target, tau, cv = channel_rates(
        state.channel_gate,
        ci,
        co,
        r.membrane_voltage_V,
        r.membrane_delta_mu_J_mol,
        control.channel,
        p,
        xp=xp,
        structure=structure,
    )
    gate_rate = xp.where(p.channel_gate_active, (target - state.channel_gate) / tau, 0.0)
    pumped = host_gated_pumps(p, structure, xp=xp)  # B1: idle on a closed host (static).
    pr, args = nak_pump_rates(
        ci[:, p.membrane_cell],
        co[:, p.membrane_outside],
        r.membrane_delta_mu_J_mol,
        control,
        pumped,
        xp=xp,
        structure=structure,
        voltage=r.membrane_voltage_V,
    )
    cycles = xp.where(pumped.pump_present, pr.cycles_fmol_s, 0.0)
    if empty_rows_declared(structure):
        pump_d = xp.where(
            xp.isfinite(pr.cycle_free_energy_J_mol), -1e-3 * cycles * pr.cycle_free_energy_J_mol, 0.0
        )
    else:
        pump_d = -1e-3 * cycles * pr.cycle_free_energy_J_mol
    metabolic = -1e-3 * cycles * pr.chemical_drive_J_mol
    ca_cycles, ca_d, ca_metabolic, ca_affinity, ca_args = calcium_pump_rates(
        ci[:, p.membrane_cell],
        co[:, p.membrane_outside],
        r.membrane_voltage_V,
        control,
        pumped,
        xp=xp,
        structure=structure,
    )
    series_rate = None  # FR-30 (S2): each series gate's own rate, where the law is declared.
    if series_junctions(structure):
        jgate_rate, series_rate = series_junction_rates(
            state, r.junction_voltage_V, p, structure, xp=xp
        )
    else:
        jgate_rate = xp.where(
            p.junction_active,
            junction_gate_rhs(
                state.junction_gate, r.junction_voltage_V, p, xp=xp, structure=structure
            ),
            0.0,
        )
    # Inward-positive pump stoichiometries, outward-positive channel flux.
    extra = (
        -p.stoichiometry * cycles
        - p.calcium_stoichiometry * ca_cycles
        + channel_to_membrane(channel, p, xp=xp)
    )
    process = None
    if membrane_process is not None:  # Opt-in (static); none by default.
        process = membrane_process(
            ci[:, p.membrane_cell],
            co[:, p.membrane_outside],
            p.volume[p.membrane_cell],
            r.membrane_voltage_V,
            xp=xp,
        )
        extra = extra + process.flux
    cell = r.cell_rate_fmol_s - scatter(extra, r.cell_rate_fmol_s, (p.membrane_cell,), xp=xp)
    out_extra = scatter(extra, r.outside_rate_fmol_s, (p.membrane_outside,), xp=xp)
    outside = r.outside_rate_fmol_s + xp.where(p.reservoir, 0.0, out_extra)
    supplied = r.reservoir_supply_fmol_s - xp.where(p.reservoir, out_extra, 0.0)
    forms = None
    if forms_faces_declared(structure):  # The forms faces' rates, at the read (static).
        forms, forms_inflow = forms_rates(read, v.potential_V, p, xp=xp)
        outside = outside + xp.where(p.reservoir, 0.0, forms_inflow)
        supplied = supplied - xp.where(p.reservoir, forms_inflow, 0.0)
    gated = presence_gated(p, structure, xp=xp)  # Q2: entities on closed hosts absent (static).
    if xp is np:
        observe_ctx = _OBSERVE_HOST_CTX.get()
        if observe_ctx is not None:
            observe_ctx["read"] = read
            observe_ctx["routed"] = control
            observe_ctx["gated"] = gated
    kind_rates = _kind_rates(kinds, read, v.potential_V, control, gated, xp=xp)
    for kr in kind_rates:  # §7.4 (k), rates: into the shared inventory (rule (c)).
        cell = cell + kr.cell
        outside = outside + xp.where(p.reservoir, 0.0, kr.outside)
        supplied = supplied - xp.where(p.reservoir, kr.outside, 0.0)
    total_flux = r.membrane_flux_fmol_s + extra
    for kr in kind_rates:  # Gap 9: a kind's patch flux joins the patches' total and current.
        if kr.membrane_flux is not None:
            total_flux = total_flux + kr.membrane_flux
    total_membrane_d = (
        r.membrane_dissipation_pJ_s + pump_d + ca_d + channel_heat(channel_d, p, xp=xp)
    )
    if process is not None:
        total_membrane_d = total_membrane_d + process.heat
    total_rates = r._replace(
        cell_rate_fmol_s=cell,
        outside_rate_fmol_s=outside,
        reservoir_supply_fmol_s=supplied,
        membrane_flux_fmol_s=total_flux,
        membrane_current_A=CHARGE_PER_FMOL * species_sum(p.valence * total_flux, xp=xp),
        membrane_dissipation_pJ_s=total_membrane_d,
    )
    qdot = CHARGE_PER_FMOL * species_sum(p.valence * xp.concatenate((cell, outside), axis=1), xp=xp)
    dphi = field._capacitor_solve(qdot, xp.zeros_like(qdot), tissue.field_layout(p), xp=xp)
    dvm = xp.where(p.membrane_active, dphi[p.membrane_cell] - dphi[n + p.membrane_outside], 0.0)
    electrode = xp.where(
        p.reservoir, field.capacitor_product(tissue.field_layout(p), dphi, xp=xp)[n:], 0.0
    )
    if empty_rows_declared(structure):
        ci_raw, co_raw = ci, co
        any_empty = xp.any(p.empty_cell_rows & (ci == 0)) | xp.any(p.empty_outside_rows & (co == 0))
        ci, co = xp.where(ci > 0, ci, 1.0), xp.where(co > 0, co, 1.0)
        co_res = xp.where(p.outside_active & p.reservoir, co_raw, 1.0)
    else:
        co_res = co
    chemical = (
        1e-3
        * R
        * p.temperature
        * (
            entity_sum(species_sum(xp.log(ci) * cell, xp=xp), axis=None, xp=xp)
            + entity_sum(species_sum(xp.log(co) * outside, xp=xp), axis=None, xp=xp)
        )
    )
    capacitor = 1e12 * entity_sum(
        p.membrane_capacitance * r.membrane_voltage_V * dvm, axis=None, xp=xp
    )
    mu = R * p.temperature * xp.log(co_res) + p.valence * F * v.potential_V[n:]
    if empty_rows_declared(structure):
        ci, co = ci_raw, co_raw
    reservoir_work = 1e-3 * species_sum(mu * supplied, xp=xp)
    electrode_work = 1e12 * p.boundary_V * electrode
    dissipation = (
        entity_sum(total_membrane_d, axis=None, xp=xp)
        + entity_sum(r.junction_dissipation_pJ_s, axis=None, xp=xp)
        + entity_sum(r.face_dissipation_pJ_s, axis=None, xp=xp)
    )
    if forms is not None:
        dissipation = dissipation + entity_sum(forms.dissipation_pJ_s, axis=None, xp=xp)
    for kr in kind_rates:  # The kinds' heat and work, by role (rule (a)).
        dissipation = dissipation + entity_sum(kr.heat_pJ_s, axis=None, xp=xp)
    energy = (
        chemical
        + capacitor
        + dissipation
        - entity_sum(reservoir_work + electrode_work, axis=None, xp=xp)
        - entity_sum(metabolic, axis=None, xp=xp)
        - entity_sum(ca_metabolic, axis=None, xp=xp)
    )
    for kr in kind_rates:
        energy = energy - entity_sum(kr.work_pJ_s, axis=None, xp=xp)
    for kr in kind_rates:  # §7.4 (m), gap 2: a kind's stored free energy, by role (static).
        if kr.stored_pJ_s is not None:
            energy = energy + entity_sum(kr.stored_pJ_s, axis=None, xp=xp)
    result = STATE_TYPE(
        cell,
        outside,
        r.membrane_flux_fmol_s,
        r.junction_flux_fmol_s,
        r.face_flux_fmol_s,
        supplied,
        r.membrane_dissipation_pJ_s,
        r.junction_dissipation_pJ_s,
        r.face_dissipation_pJ_s,
        electrode,
        reservoir_work,
        electrode_work,
        gate_rate,
        channel,
        channel_d,
        jgate_rate,
        cycles,
        pump_d,
        metabolic,
        ca_cycles,
        ca_d,
        ca_metabolic,
    )
    own = records_declared(structure) or exact_patches(structure)  # FR-50 phase 2; FR-59.
    if kinds or series_rate is not None or forms is not None or own:
        # FR-50 phase 2's records and FR-59's recorded excess take no rate (zeros): the step books
        # them after its tableau.
        extra = {} if series_rate is None else {SERIES_GATES: series_rate}
        if forms is not None:
            extra["forms_face_transferred"] = forms.flux_fmol_s
            extra["forms_face_dissipated_energy_pJ"] = forms.dissipation_pJ_s
        result = _with_kind_derivatives(result, kind_rates, structure, state, xp=xp, extra=extra)
    valid = v.converged
    if forms is not None:
        valid &= forms.valid
    if args is not None:  # The Na/K pump's domain, where its law is declared.
        if uses_nonnegative_nak(structure):
            valid = valid & xp.all(nak_nonnegative.domain_valid(*args, xp=xp))
        else:
            valid = valid & xp.all(pump.domain_valid(*args, xp=xp))
    if ca_args is not None:
        valid &= xp.all(calcium_atpase.domain_valid(*ca_args, xp=xp))
    if shifts_declared(structure):  # FR-64 (static): each reader's voltage, its domain and window.
        readers = reader_voltages(ci, co, cv, p, xp=xp, structure=structure)
        rows = readers.gates if gate_shifts_declared(structure) else None
        valid &= readers.valid & channel_domain_valid(cv, target, tau, p, xp=xp, gate_voltages=rows)
    else:
        valid &= channel_domain_valid(cv, target, tau, p, xp=xp)
    if _has_block(p):  # FR-51 (static): every K_k and c_B + K_k finite and normal.
        valid &= channel_block(ci, co, cv, p, xp=xp, structure=structure).valid
    if process is not None:
        valid &= process.valid
    if kinds:  # A failed stage read, a kind's domain or a stage check refuses the row.
        valid &= read_valid & _stage_checks(kinds, read, cell, outside, gated, xp=xp)
        for kr in kind_rates:
            valid &= kr.valid
    for value in _availabilities(control, kinds) if kinds else control:
        valid &= xp.all(xp.isfinite(value) & (value >= 0) & (value <= 1))
    for kind in kinds:
        if kind.control_domain is not None:
            valid &= kind.control_domain(control, p, xp=xp)
    if series_junctions(structure):  # FR-30: each gate on its law's domain.
        valid &= series_junction_domain(state, r.junction_voltage_V, control.junction, p, structure,
                                        xp=xp)  # fmt: skip
    elif structure is None or structure.junction_laws:
        valid &= xp.all(
            junction_gate.domain_valid(
                state.junction_gate,
                r.junction_voltage_V,
                kinetic.junction_parameters(p),
                control.junction,
                xp=xp,
            )
        )
    for value in result:
        valid &= xp.all(xp.isfinite(value))
    for value in (qdot, dphi, chemical, capacitor, dissipation, energy):
        valid &= xp.all(xp.isfinite(value))
    valid &= domain_valid(state, p, p.active, xp=xp, structure=structure)
    total_rates = total_rates._replace(valid=valid)
    if empty_rows_declared(structure):  # FR-59 landing 2 (§5.3): NaN while any listed row is 0.
        energy_out = xp.where(any_empty, xp.nan, energy)
    else:
        energy_out = energy
    v = v._replace(
        rates=total_rates,
        electrode_current_A=electrode,
        reservoir_supply_charge_A=CHARGE_PER_FMOL * species_sum(p.valence * supplied, xp=xp),
        membrane_voltage_rate_V_s=dvm,
        chemical_energy_rate_pJ_s=chemical,
        capacitor_energy_rate_pJ_s=capacitor,
        reservoir_power_pJ_s=entity_sum(reservoir_work, axis=None, xp=xp),
        electrode_power_pJ_s=entity_sum(electrode_work, axis=None, xp=xp),
        dissipation_pJ_s=dissipation,
        energy_balance_pJ_s=energy_out,
        converged=valid,
    )
    return Values(
        v,
        result,
        channel,
        target,
        tau,
        xp.where(pumped.pump_present, pr.cycle_free_energy_J_mol, 0.0),
        ca_affinity,
        valid,
    )


def field_values(state, control, p, *, xp=jnp, structure=None):
    return readouts(state, control, p, xp=xp, structure=structure).field


def rhs(state, control, p, active, *, xp=jnp, structure=None):
    values = readouts(state, control, p, xp=xp, structure=structure)
    derivative = values.derivative  # The structure's own state type (schema A).
    return type(derivative)(*(xp.where(values.valid, v, xp.nan) for v in derivative))


def domain_valid(state, p, active, *, xp=jnp, structure=None):
    if _has_empty_rows(p):
        valid = tissue.domain_valid(
            kinetic.passive_state(state),
            p,
            active,
            xp=xp,
            empty_masks=(p.empty_cell_rows, p.empty_outside_rows),
        )
    else:
        valid = tissue.domain_valid(kinetic.passive_state(state), p, active, xp=xp)
    laws = p.channel_laws
    if structure is None:  # Today's five (codes 0-4), the only laws the full catalogue runs: a code
        # the registry adds from 5 is refused here, so it never meets that path's dispatch.
        valid &= xp.all((laws >= 0) & (laws < len(LAW_CODES)))
    else:  # An active slot runs a declared law; no literal comes from the registry.
        declared = xp.zeros(laws.shape, dtype=bool)
        for law in structure.channel_laws:
            declared = declared | (laws == law.code)
        valid &= xp.all(xp.where(p.channel_active, declared, True))
    valid &= xp.all(xp.where(p.channel_active, True, laws == 0))
    masks = (
        p.channel_gate_active,
        p.channel_active,
        p.channel_active,
        p.junction_active,
        p.pump_present,
        p.pump_present,
        p.pump_present,
        p.calcium_pump_present,
        p.calcium_pump_present,
        p.calcium_pump_present,
    )
    todays = STATE_TYPE._fields[len(tissue.STATE_TYPE._fields) :]
    for name, mask in zip(todays, masks, strict=True):  # Today's fields; kinds' below.
        value = getattr(state, name)
        valid &= xp.all(xp.isfinite(value)) & xp.all(xp.where(mask, True, value == 0))
    valid &= xp.all((state.channel_gate >= 0) & (state.channel_gate <= 1))
    valid &= xp.all((state.junction_gate >= p.junction_minimum) & (state.junction_gate <= 1))
    if series_junctions(structure):  # FR-30 (D262): each gate's domain, and their product.
        valid &= series_domain_valid(state, p, structure, xp=xp)
    # Absent species routes never carry hidden transfers or heat.
    route = p.channel_relative_permeability * p.channel_permeability * p.channel_abundance
    valid &= xp.all(xp.where(route > 0, True, state.channel_transferred == 0))
    valid &= xp.all(xp.where(route > 0, True, state.channel_dissipated_energy_pJ == 0))
    valid &= xp.all(xp.where(p.pump_capacity > 0, True, state.pump_cycles == 0))
    valid &= xp.all(xp.where(p.calcium_pump_capacity > 0, True, state.calcium_pump_cycles == 0))
    if forms_faces_declared(structure):  # The forms faces: finite, and nothing on an absent mover.
        moved, heat = state.forms_face_transferred, state.forms_face_dissipated_energy_pJ
        valid &= xp.all(xp.isfinite(moved)) & xp.all(xp.isfinite(heat))
        valid &= xp.all(xp.where(p.forms_face_factor > 0, True, moved == 0))
    if exact_patches(structure):  # FR-59: finite, nothing on a padding patch, terms >= 0.
        for name in EXACT_STATE_AXES:
            value = getattr(state, name)
            valid &= xp.all(xp.isfinite(value))
            valid &= xp.all(xp.where(p.membrane_active, True, value == 0))
        valid &= xp.all(getattr(state, EXACT_TERMS) >= 0)
    if structure is not None and structure.kinds:  # Each declared kind's own domain (§7.4 (k)).
        kinds = _kinds(structure)
        _, read_valid = _stage_read(state, p, kinds, xp=xp)  # The reads hold at this state too.
        valid &= read_valid
        for kind in kinds:
            if kind.domain is not None:
                valid &= kind.domain(state, p, xp=xp)
    return valid


def hook_order(structure):
    """The kinds' hook-evaluation order (§7.4 (k)): named apart from the field order
    (structure.kinds, canonical), and equal to it in version 1."""
    return tuple(kind_id for kind_id, _ in structure.kinds)


def control_domain_valid(state, control, p, active, *, xp=jnp, structure=None):
    valid = domain_valid(state, p, active, xp=xp, structure=structure)
    if xp is np:
        if not valid:
            return np.asarray(False)
        try:
            return readouts(state, control, p, xp=np, structure=structure).valid
        except np.linalg.LinAlgError:
            return np.asarray(False)
    return jax.lax.cond(
        valid,
        lambda: readouts(state, control, p, structure=structure).valid,
        lambda: jnp.asarray(False),
    )


domain_valid.with_control = control_domain_valid


def explicit_rates(
    state,
    potential,
    control,
    p,
    *,
    xp=jnp,
    membrane_process=None,
    structure=None,
    conductances=None,
    read=None,
):
    """surface_pump_v2.explicit_rates with the channel currents at the same potentials.

    read (FR-64's O2(b)): the stage's read, formed once by the IMEX step where a gate shift is
    declared and kinds declare a stage read, and shared with the stage's gates; its validity is the
    step's. Otherwise the read is formed here, as before.

    The channel gates' rate is zero here: IMEX steps set them by the exponential update, and
    under N2 the junction gates' too ((a)).
    With a membrane_process (opt-in) its flux joins the explicit membrane terms
    and the call returns (rates, valid, MembraneProcess); otherwise (rates, valid).
    Under N2 (conductances, the step's frozen ConductanceWeights) the rates are the remainder:
    the routes' linear parts W dv leave them (explicit_remainder), after the kinds' stage checks,
    which read the whole node rates.
    """
    s, n = tissue.field_layout(p).surface, p.active.size
    kinds = _kinds(structure)
    if read is not None:  # FR-64's O2(b) (static): the caller's read, its validity the step's.
        read_valid = True
    else:
        read, read_valid = _stage_read(state, p, kinds, xp=xp) if kinds else (state, True)
    if kinds and structure.routes:  # §7.4 (n): the routing door, after the read (static).
        control, routed = _route(structure, kinds, read, control, p, xp=xp)
        read_valid = read_valid & routed
    ci, co = physical_amounts(read, p)
    ci = xp.where(p.active, ci / p.volume, 1.0)
    co = xp.where(p.outside_active, co / p.extracellular_volume, 1.0)
    if empty_rows_declared(structure):
        r = surface.transport(
            ci,
            co,
            potential[:n],
            potential[n:],
            control.membrane,
            control.junction * state.junction_gate,
            s,
            xp=xp,
            empty_masks=(p.empty_cell_rows, p.empty_outside_rows),
        )
        weight, log = imex.face_weights(xp.where(co > 0, co, 1.0), s, xp=xp)
    else:
        r = surface.transport(
            ci,
            co,
            potential[:n],
            potential[n:],
            control.membrane,
            control.junction * state.junction_gate,
            s,
            xp=xp,
        )
        weight, log = imex.face_weights(co, s, xp=xp)
    diffusion = weight * log
    channel, channel_d, target, tau, cv = channel_rates(
        state.channel_gate,
        ci,
        co,
        r.membrane_voltage_V,
        r.membrane_delta_mu_J_mol,
        control.channel,
        p,
        xp=xp,
        structure=structure,
    )
    pumped = host_gated_pumps(p, structure, xp=xp)  # B1: idle on a closed host (static).
    rate, args = nak_pump_rates(
        ci[:, p.membrane_cell],
        co[:, p.membrane_outside],
        r.membrane_delta_mu_J_mol,
        control,
        pumped,
        xp=xp,
        structure=structure,
        voltage=r.membrane_voltage_V,
    )
    cycles = xp.where(pumped.pump_present, rate.cycles_fmol_s, 0.0)
    ca_cycles, ca_d, ca_metabolic, _, ca_args = calcium_pump_rates(
        ci[:, p.membrane_cell],
        co[:, p.membrane_outside],
        r.membrane_voltage_V,
        control,
        pumped,
        xp=xp,
        structure=structure,
    )
    extra = (
        -p.stoichiometry * cycles
        - p.calcium_stoichiometry * ca_cycles
        + channel_to_membrane(channel, p, xp=xp)
    )
    process = None
    if membrane_process is not None:  # Opt-in (static); none by default.
        process = membrane_process(
            ci[:, p.membrane_cell],
            co[:, p.membrane_outside],
            p.volume[p.membrane_cell],
            r.membrane_voltage_V,
            xp=xp,
        )
        extra = extra + process.flux
    zero = xp.zeros_like(co)
    inflow = (
        scatter(r.membrane_flux_fmol_s + extra, zero, (p.membrane_outside,), xp=xp)
        - scatter(diffusion, zero, (p.face_sender,), xp=xp)
        + scatter(diffusion, zero, (p.face_receiver,), xp=xp)
    )
    forms_diffusion = None
    if forms_faces_declared(structure):  # The forms faces' diffusion, explicit as the faces'.
        faces = forms_faces_of(p)
        forms_weight, forms_log = imex.forms_face_weights(*forms_ends(co, p, xp=xp), faces, xp=xp)
        forms_diffusion = forms_weight * forms_log
        _, forms_inflow = surface.forms_row_rates(forms_diffusion, faces, co.shape[1], xp=xp)
        inflow = inflow + forms_inflow
    series_rate = None  # FR-30 (S2): each series gate's own rate, where the law is declared.
    if conductances is not None:  # N2 ((a), static): imex_step sets the junction gates by their
        # exponential update.
        gate = xp.zeros_like(state.junction_gate)
        if series_junctions(structure):
            series_rate = xp.zeros_like(getattr(state, SERIES_GATES))
    elif series_junctions(structure):
        gate, series_rate = series_junction_rates(state, r.junction_voltage_V, p, structure, xp=xp)
    else:
        gate = junction_gate_rhs(
            state.junction_gate, r.junction_voltage_V, p, xp=xp, structure=structure
        )
    outside_zero = xp.zeros_like(p.boundary_V)
    cell_rate = r.cell_rate_fmol_s - scatter(extra, r.cell_rate_fmol_s, (p.membrane_cell,), xp=xp)
    gated = presence_gated(p, structure, xp=xp)  # Q2: entities on closed hosts absent (static).
    kind_rates = _kind_rates(kinds, read, potential, control, gated, xp=xp)
    for kr in kind_rates:  # §7.4 (k), rates: into the shared inventory (rule (c)).
        cell_rate = cell_rate + kr.cell
        inflow = inflow + kr.outside
    rates = STATE_TYPE(
        cell_rate,
        xp.where(p.reservoir, 0.0, inflow),
        r.membrane_flux_fmol_s,
        r.junction_flux_fmol_s,
        diffusion,
        xp.where(p.reservoir, -inflow, 0.0),
        r.membrane_dissipation_pJ_s,
        r.junction_dissipation_pJ_s,
        xp.zeros_like(state.face_dissipated_energy_pJ),
        outside_zero,
        outside_zero,
        outside_zero,
        xp.zeros_like(state.channel_gate),
        channel,
        channel_d,
        xp.where(p.junction_active, gate, 0.0),
        cycles,
        xp.where(
            xp.isfinite(rate.cycle_free_energy_J_mol),
            -1e-3 * cycles * rate.cycle_free_energy_J_mol,
            0.0,
        )
        if empty_rows_declared(structure)
        else -1e-3 * cycles * rate.cycle_free_energy_J_mol,
        -1e-3 * cycles * rate.chemical_drive_J_mol,
        ca_cycles,
        ca_d,
        ca_metabolic,
    )
    # FR-50 phase 2's records and FR-59's recorded excess: their rates are zeros (as readouts').
    records = records_declared(structure) or exact_patches(structure)
    if kinds or series_rate is not None or forms_diffusion is not None or records:
        extra = {} if series_rate is None else {SERIES_GATES: series_rate}
        if forms_diffusion is not None:  # Their heat is the step's (imex_step).
            extra["forms_face_transferred"] = forms_diffusion
        rates = _with_kind_derivatives(rates, kind_rates, structure, state, xp=xp, extra=extra)
    if conductances is not None:  # N2 (static): the remainder, J - W dv, at these potentials.
        rates = explicit_remainder(rates, conductances, potential, r, p, xp=xp)
    valid = r.valid
    if kinds:  # A failed stage read, a kind's domain or a stage check refuses the step.
        outside_rate = xp.where(p.reservoir, 0.0, inflow)
        valid = (
            valid & read_valid & _stage_checks(kinds, read, cell_rate, outside_rate, gated, xp=xp)
        )
        for kr in kind_rates:
            valid = valid & kr.valid
    if args is not None:  # The Na/K pump's domain, where its law is declared.
        if uses_nonnegative_nak(structure):
            valid = valid & xp.all(nak_nonnegative.domain_valid(*args, xp=xp))
        else:
            valid = valid & xp.all(pump.domain_valid(*args, xp=xp))
    if ca_args is not None:
        valid &= xp.all(calcium_atpase.domain_valid(*ca_args, xp=xp))
    if shifts_declared(structure):  # FR-64 (static): each reader's voltage, its domain and window.
        readers = reader_voltages(ci, co, cv, p, xp=xp, structure=structure)
        rows = readers.gates if gate_shifts_declared(structure) else None
        valid &= readers.valid & channel_domain_valid(cv, target, tau, p, xp=xp, gate_voltages=rows)
    else:
        valid &= channel_domain_valid(cv, target, tau, p, xp=xp)
    if _has_block(p):  # FR-51 (static): every K_k and c_B + K_k finite and normal.
        valid &= channel_block(ci, co, cv, p, xp=xp, structure=structure).valid
    if series_junctions(structure):  # FR-30: each gate on its law's domain.
        valid &= series_junction_domain(state, r.junction_voltage_V, control.junction, p, structure,
                                        xp=xp)  # fmt: skip
    elif structure is None or structure.junction_laws:
        valid &= xp.all(
            junction_gate.domain_valid(
                state.junction_gate,
                r.junction_voltage_V,
                kinetic.junction_parameters(p),
                control.junction,
                xp=xp,
            )
        )
    for value in (*control, *rates):
        valid &= xp.all(xp.isfinite(value))
    for value in _availabilities(control, kinds) if kinds else control:
        valid &= xp.all((value >= 0) & (value <= 1))
    for kind in kinds:
        if kind.control_domain is not None:
            valid &= kind.control_domain(control, p, xp=xp)
    if process is not None:
        valid &= process.valid & xp.all(xp.isfinite(process.flux))
        valid &= xp.all(xp.isfinite(process.heat))
        return rates, valid, process
    return rates, valid


def implicit_rates(weight, potential, state, p, *, xp=jnp, conductances=None, forms_weight=None):
    """Face electromigration rates with frozen face weights; zero elsewhere.

    Under N2 (conductances, the step's frozen ConductanceWeights) the membranes', channels' and
    junctions' linear parts at the same potentials join them (linear_route_fluxes), with their
    amounts on both sides; their heat is set at the stage (implicit_route_heat). With forms faces
    (forms_weight, their movers' frozen weights; static) their electromigration joins the faces'."""
    s, n = tissue.field_layout(p).surface, p.active.size
    flux = imex.drift_flux(weight, potential[n:], s, xp=xp)
    zero = xp.zeros_like(state.extracellular_amount_increment)
    inflow = scatter(flux, zero, (p.face_receiver,), xp=xp) - scatter(
        flux, zero, (p.face_sender,), xp=xp
    )
    rates = type(state)(*(xp.zeros_like(v) for v in state))  # The state's own type (schema A).
    if forms_weight is not None:
        faces = forms_faces_of(p)
        forms_flux = imex.forms_drift_flux(forms_weight, potential[n:], p.temperature, faces, xp=xp)
        _, forms_inflow = surface.forms_row_rates(forms_flux, faces, zero.shape[1], xp=xp)
        inflow = inflow + forms_inflow
        rates = rates._replace(forms_face_transferred=forms_flux)
    if conductances is None:
        return rates._replace(
            extracellular_amount_increment=xp.where(p.reservoir, 0.0, inflow),
            face_transferred=flux,
            reservoir_supplied=xp.where(p.reservoir, -inflow, 0.0),
        )
    membrane, channel, junction = linear_route_fluxes(conductances, potential, p, xp=xp)
    cells, outside = route_amount_rates(membrane, channel, junction, p, xp=xp)
    inflow = inflow + outside
    return rates._replace(
        amount_increment=xp.where(p.active, cells, 0.0),
        extracellular_amount_increment=xp.where(p.reservoir, 0.0, inflow),
        membrane_transferred=membrane,
        junction_transferred=junction,
        face_transferred=flux,
        reservoir_supplied=xp.where(p.reservoir, -inflow, 0.0),
        channel_transferred=channel,
    )


# --- N2 (FR-8 rung 1, D235): membranes' and junctions' slope conductances in the operator ------
#
# Each constant-field route (a membrane's passive permeabilities, a channel population, a
# junction) is split as J(dv) = W dv + [J(dv) - W dv], W = dJ/d(dv) frozen for the step at the
# tableau's operator time (the face weights' time). The first part is implicit: its charge
# current is G dv, G = CHARGE_PER_FMOL sum_s z_s W_s >= 0 (S), a Laplacian block beside the faces'
# in (C + a dt L) phi = q, so one factorization still serves the step and the matrix stays SPD.
# The species move in flux form with the same W, so material and charge stay exact. The second
# part, the remainder, stays among the explicit rates; its derivative in dv vanishes at the
# operator time. Each part's heat, J x its electrochemical difference, is booked with its own
# weights of the tableau (the remainder at the explicit stages, the linear part at the implicit
# ones), so the heat accumulators integrate as the state does. The pieces are FR45's frozen-
# weight constant-field split (laws/routes/patch_electrodiffusion.py), in this file's sender ->
# receiver sign (cell -> outside for patches).
#
# (a): each junction gate is advanced by its exponential update at the stages, as the channel
# gates are (stage_junction_gates), not by the tableau, so the junction-gate step bound
# (GATE_STEP_BOUND) does not apply. The risk it opens, frozen W: W holds the junction gates'
# operator-time prediction for the whole step, while a gate may now move far within one step.
# The split stays exact (each stage's remainder is J - W dv at that stage's gate), so material,
# charge and the heat booking stay exact; what a gate that moves far can cost is accuracy and,
# at a large step, a transfer's sign. The per-element dissipation check and X2 refuse a
# wrong-signed transfer or a misbooking (as the channel gates' wrong-signed nav_0 transfer at
# 200 ms on H2 was refused, RUNG1 §10.13); nothing bounds the junction current's accuracy there.
#
# What stays explicit, and its checks. The stage rule (membrane_rate, explicit_only) counts the
# declared kinds' terms; the definition-time bound (implicit_conductance_rate_bound) counts face
# diffusion and every species' material relaxation; the calcium and kind bounds stay. A known
# gap, guarded by X2: the pumps' electrogenic currents stay explicit and no rule
# counts their slope, as today's never did. Their charge relaxation through dI/dV is
# 1.2e-4 per s on H2 and 4.8e-4 per s on W0 at the declared states (20 November 2026, a central
# difference of the pump law), against 1/(10 x 200 ms) = 0.5 per s.


class ConductanceWeights(NamedTuple):
    """N2's frozen slopes dJ/d(dv) (fmol/s per V, sender -> receiver flux)."""

    membrane: object  # [species, membrane]: the patches' own constant-field permeabilities
    channel: object  # [species, channel]: each population at its patch's voltage
    junction: object  # [species, junction]


def implicit_conductances(p):
    """Whether the layout's solver is an N2 ID: static, from its tableau's operator time, a vector
    (faces, then routes) under N2 alone (surface_imex.operator_times)."""
    return imex.operator_times(p.imex_operator_time)[1] is not None


def route_slope(c_from, c_to, dv, valence, temperature, area, permeability, available, *, xp):
    """dJ/d(dv) of selective_flux's constant-field flux (sender -> receiver, fmol/s per V):
    J = A P a/MOL (c_from B(-x) - c_to B(x)), x = z F dv/RT, so dJ/d(dv) = A P a/MOL (zF/RT)
    (-c_from B'(-x) - c_to B'(x)); B' < 0, so z dJ/d(dv) >= 0."""
    k = valence * F / (R * temperature)
    x = k * dv
    prefactor = area * permeability * available / MOL_PER_FMOL
    slope = constant_field_route.bernoulli_slope
    return prefactor * k * (-c_from * slope(-x, xp=xp) - c_to * slope(x, xp=xp))


def conductance_weights(state, read, potential, control, p, *, xp=jnp, structure=None):
    """N2's ConductanceWeights at a state (its read's concentrations, the given node potentials,
    its gates) under the step's controls, as transport and channel_rates form the fluxes."""
    n = p.active.size
    ci, co = physical_amounts(read, p)
    ci = xp.where(p.active, ci / p.volume, 1.0)
    co = xp.where(p.outside_active, co / p.extracellular_volume, 1.0)
    dv = xp.where(
        p.membrane_active, potential[p.membrane_cell] - potential[n + p.membrane_outside], 0.0
    )
    left, right = ci[:, p.membrane_cell], co[:, p.membrane_outside]
    membrane = route_slope(
        xp.where(p.membrane_active, left, 1.0),
        xp.where(p.membrane_active, right, 1.0),
        dv,
        p.valence,
        p.temperature,
        p.membrane_area,
        p.membrane_permeability,
        control.membrane,
        xp=xp,
    )
    patch = p.channel_membranes
    opening = channel_opening(state.channel_gate, p.channel_laws, xp=xp, structure=structure)
    channel = route_slope(
        left[:, patch],
        right[:, patch],
        channel_voltage(dv, p, xp=xp),
        p.valence,
        p.temperature,
        p.membrane_area[patch],
        p.channel_permeability * p.channel_relative_permeability,
        p.channel_abundance * opening * control.channel,
        xp=xp,
    )
    sender, receiver = ci[:, p.junction_sender], ci[:, p.junction_receiver]
    junction = route_slope(
        xp.where(p.junction_active, sender, 1.0),
        xp.where(p.junction_active, receiver, 1.0),
        xp.where(
            p.junction_active,
            potential[p.junction_sender] - potential[p.junction_receiver],
            0.0,
        ),
        p.valence,
        p.temperature,
        p.junction_area,
        p.junction_permeability,
        control.junction * state.junction_gate,
        xp=xp,
    )
    return ConductanceWeights(
        xp.where(p.membrane_active, membrane, 0.0),
        xp.where(p.channel_active, channel, 0.0),
        xp.where(p.junction_active, junction, 0.0),
    )


def conductance_laplacian(weights, p, *, xp=jnp):
    """N2's node-space Laplacian (S): each patch's G (its own and its channels') between its cell
    and outside node, each junction's between its two cells."""
    n, o = p.active.size, p.outside_active.size
    g_patch = CHARGE_PER_FMOL * species_sum(p.valence * weights.membrane, xp=xp)
    g_patch = g_patch + channel_to_membrane_sum(
        CHARGE_PER_FMOL * species_sum(p.valence * weights.channel, xp=xp), p, xp=xp
    )
    g_junction = CHARGE_PER_FMOL * species_sum(p.valence * weights.junction, xp=xp)
    zero = xp.zeros((n + o, n + o), dtype=g_patch.dtype)

    def block(g, a, b):
        return (
            scatter(g, zero, (a, a), xp=xp)
            + scatter(g, zero, (b, b), xp=xp)
            - scatter(g, zero, (a, b), xp=xp)
            - scatter(g, zero, (b, a), xp=xp)
        )

    return block(g_patch, p.membrane_cell, n + p.membrane_outside) + block(
        g_junction, p.junction_sender, p.junction_receiver
    )


def channel_to_membrane_sum(value, p, *, xp=jnp):
    """Sum a per-channel value [channel] into its patch [membrane]."""
    return scatter(value, xp.zeros_like(p.membrane_area), (p.channel_membranes,), xp=xp)


def linear_route_fluxes(weights, potential, p, *, xp=jnp):
    """(membrane [species, membrane], channel [species, channel], junction [species, junction]):
    N2's implicit parts W dv at the given node potentials (sender -> receiver)."""
    n = p.active.size
    dv = xp.where(
        p.membrane_active, potential[p.membrane_cell] - potential[n + p.membrane_outside], 0.0
    )
    dj = xp.where(
        p.junction_active, potential[p.junction_sender] - potential[p.junction_receiver], 0.0
    )
    return (
        weights.membrane * dv,
        weights.channel * channel_voltage(dv, p, xp=xp),
        (weights.junction * dj),
    )


def route_amount_rates(membrane, channel, junction, p, *, xp=jnp):
    """(cells [species, cell], outside [species, outside]): the amount rates of route fluxes
    (sender -> receiver; a channel's on its patch)."""
    patches = membrane + channel_to_membrane(channel, p, xp=xp)
    zero_cells = xp.zeros((patches.shape[0], p.active.size), dtype=patches.dtype)
    zero_outside = xp.zeros((patches.shape[0], p.outside_active.size), dtype=patches.dtype)
    cells = (
        scatter(junction, zero_cells, (p.junction_receiver,), xp=xp)
        - scatter(junction, zero_cells, (p.junction_sender,), xp=xp)
        - scatter(patches, zero_cells, (p.membrane_cell,), xp=xp)
    )
    return cells, scatter(patches, zero_outside, (p.membrane_outside,), xp=xp)


def route_delta_mu(read, potential, p, *, xp=jnp):
    """(membrane, junction) electrochemical differences (J/mol, sender minus receiver) at a
    state's read concentrations and the given node potentials, as transport forms them."""
    n = p.active.size
    ci, co = physical_amounts(read, p)
    ci = xp.where(p.active, ci / p.volume, 1.0)
    co = xp.where(p.outside_active, co / p.extracellular_volume, 1.0)
    rt, z = R * p.temperature, p.valence
    out = []
    for active, left, right, dv in (
        (
            p.membrane_active,
            ci[:, p.membrane_cell],
            co[:, p.membrane_outside],
            potential[p.membrane_cell] - potential[n + p.membrane_outside],
        ),
        (
            p.junction_active,
            ci[:, p.junction_sender],
            ci[:, p.junction_receiver],
            potential[p.junction_sender] - potential[p.junction_receiver],
        ),
    ):
        left, right = xp.where(active, left, 1.0), xp.where(active, right, 1.0)
        dv = xp.where(active, dv, 0.0)
        out.append(xp.where(active, rt * (xp.log(left) - xp.log(right)) + z * F * dv, 0.0))
    return tuple(out)


def route_heat_rates(membrane, channel, junction, mu_membrane, mu_junction, p, *, xp=jnp):
    """The heat rates (pJ/s) of route fluxes against their electrochemical differences:
    (membrane [membrane], channel [species, channel], junction [junction]), in the accumulators'
    shapes (transport's dissipation and channel_rates' heat)."""
    return (
        1e-3 * species_sum(membrane * mu_membrane, xp=xp),
        1e-3 * channel * mu_membrane[:, p.channel_membranes],
        1e-3 * species_sum(junction * mu_junction, xp=xp),
    )


def explicit_remainder(rates, weights, potential, r, p, *, xp=jnp):
    """N2's explicit rates: today's at a stage less the linear parts W dv at the stage's
    potentials, in the amounts, the transfers and the heat (r: the stage's transport values)."""
    membrane, channel, junction = linear_route_fluxes(weights, potential, p, xp=xp)
    cells, outside = route_amount_rates(membrane, channel, junction, p, xp=xp)
    heat_m, heat_c, heat_j = route_heat_rates(
        membrane, channel, junction, r.membrane_delta_mu_J_mol, r.junction_delta_mu_J_mol, p, xp=xp
    )
    return rates._replace(
        amount_increment=rates.amount_increment - xp.where(p.active, cells, 0.0),
        extracellular_amount_increment=rates.extracellular_amount_increment
        - xp.where(p.reservoir, 0.0, outside),
        reservoir_supplied=rates.reservoir_supplied - xp.where(p.reservoir, -outside, 0.0),
        membrane_transferred=rates.membrane_transferred - membrane,
        junction_transferred=rates.junction_transferred - junction,
        channel_transferred=rates.channel_transferred - channel,
        membrane_dissipated_energy_pJ=rates.membrane_dissipated_energy_pJ - heat_m,
        junction_dissipated_energy_pJ=rates.junction_dissipated_energy_pJ - heat_j,
        channel_dissipated_energy_pJ=rates.channel_dissipated_energy_pJ - heat_c,
    )


def implicit_route_heat(drift, stage, weights, potential, p, *, xp=jnp, kinds=()):
    """N2: the implicit rates at a stage with their routes' heat, the linear parts against the
    stage's electrochemical differences (its read concentrations, its potentials), and the stage's
    validity of that read."""
    read, ok = _stage_read(stage, p, kinds, xp=xp) if kinds else (stage, True)
    mu_membrane, mu_junction = route_delta_mu(read, potential, p, xp=xp)
    heat_m, heat_c, heat_j = route_heat_rates(
        drift.membrane_transferred,
        drift.channel_transferred,
        drift.junction_transferred,
        mu_membrane,
        mu_junction,
        p,
        xp=xp,
    )
    drift = drift._replace(
        membrane_dissipated_energy_pJ=heat_m,
        junction_dissipated_energy_pJ=heat_j,
        channel_dissipated_energy_pJ=heat_c,
    )
    return drift, ok


def operator_time_conductances(start, control, p, dt, *, xp=jnp, kinds=(), structure=None):
    """(N2's ConductanceWeights frozen for the step, the prediction's validity), from the step's
    start (`start`: readouts at the state) at the routes' operator time (the tableau's second
    entry), as the face weights at theirs:
    - the amounts advanced over that operator time x dt by the start derivative, the face weights'
      prediction, here for cells too;
    - the channel gates by their exponential update over that time at the start kinetics, and the
      junction gates likewise at the start's junction voltages (their law's relaxation), so a fast
      gate is never carried past its target;
    - the node potentials the field gives the predicted amounts' charges.
    The prediction must keep every concentration positive, its field finite and converged, and
    every slope finite."""
    state, derivative, potential = start.state, start.values.derivative, start.potential
    theta = imex.operator_times(p.imex_operator_time)[1] * dt
    gate = gates.advance(
        state.channel_gate,
        start.values.channel_targets,
        start.values.channel_tau_s,
        start.values.channel_targets,
        start.values.channel_tau_s,
        theta,
        xp=xp,
    )
    junction_voltage = xp.where(
        p.junction_active, potential[p.junction_sender] - potential[p.junction_receiver], 0.0
    )
    if series_junctions(structure):  # FR-30: each gate's own exponential update, then the product.
        series = predicted_series_gates(state, junction_voltage, theta, p, structure, xp=xp)
        ahead = with_series_conductance(state._replace(**{SERIES_GATES: series}), p, xp=xp)
        ahead = ahead._replace(
            amount_increment=state.amount_increment + theta * derivative.amount_increment,
            extracellular_amount_increment=state.extracellular_amount_increment
            + theta * derivative.extracellular_amount_increment,
            channel_gate=xp.where(p.channel_gate_active, gate, state.channel_gate),
        )
    else:  # Today's program, unchanged.
        rates = junction_gate.kinetics(junction_voltage, kinetic.junction_parameters(p), xp=xp)
        junction = state.junction_gate + (rates.target - state.junction_gate) * -xp.expm1(
            -rates.relaxation_per_s * theta
        )
        ahead = state._replace(
            amount_increment=state.amount_increment + theta * derivative.amount_increment,
            extracellular_amount_increment=state.extracellular_amount_increment
            + theta * derivative.extracellular_amount_increment,
            channel_gate=xp.where(p.channel_gate_active, gate, state.channel_gate),
            junction_gate=xp.where(p.junction_active, junction, state.junction_gate),
        )
    read, valid = _stage_read(ahead, p, kinds, xp=xp) if kinds else (ahead, True)
    ci, co = physical_amounts(read, p)
    valid = valid & xp.all(xp.where(p.active, xp.isfinite(ci) & (ci > 0), True))
    valid = valid & xp.all(xp.where(p.outside_active, xp.isfinite(co) & (co > 0), True))
    from cells.execution.schedule import SurfaceControl

    values = _field_values(
        ahead,
        read,
        SurfaceControl(control.membrane, control.junction * ahead.junction_gate),
        p,
        xp=xp,
    )
    ahead_potential = values.potential_V
    valid = valid & xp.all(xp.isfinite(ahead_potential)) & values.converged
    weights = conductance_weights(
        ahead, read, ahead_potential, control, p, xp=xp, structure=structure
    )
    for value in weights:
        valid = valid & xp.all(xp.isfinite(value))
    return weights, valid


class StepStart(NamedTuple):
    """The step's start, as operator_time_conductances reads it."""

    state: object
    values: object  # readouts at the state (Values)
    potential: object  # the start's node potentials


def potential_kinetics(potential, p, *, xp=jnp, structure=None, read=None):
    """Channel targets, time constants and voltage-domain status at node potentials.

    read (FR-64): where a gate shift is declared (static), the stage's read, whose concentrations
    give each gate row's V_r (reader_voltages); its validity joins the status."""
    n = p.active.size
    membrane = potential[p.membrane_cell] - potential[n + p.membrane_outside]
    voltage = channel_voltage(xp.where(p.membrane_active, membrane, 0.0), p, xp=xp)
    if read is None:
        target, tau = channel_kinetics(voltage, p.channel_laws, xp=xp, structure=structure)
        return target, tau, channel_domain_valid(voltage, target, tau, p, xp=xp)
    ci, co = physical_amounts(read, p)
    ci = xp.where(p.active, ci / p.volume, 1.0)
    co = xp.where(p.outside_active, co / p.extracellular_volume, 1.0)
    readers = reader_voltages(ci, co, voltage, p, xp=xp, structure=structure)
    target, tau = channel_kinetics(
        voltage, p.channel_laws, xp=xp, structure=structure, gate_voltages=readers.gates
    )
    valid = channel_domain_valid(voltage, target, tau, p, xp=xp, gate_voltages=readers.gates)
    return target, tau, valid & readers.valid


def stage_gates(gate, start, stage, fraction, dt, p, *, xp=jnp):
    """Exponential gate update from the step start to a stage at fraction * dt.

    start is (targets, time constants) at the step start; stage is (targets,
    time constants, voltage domain status) from potential_kinetics. Gate rows
    without a relaxation law (leaks, padding) keep their zero state.
    """
    advanced = gates.advance(gate, start[0], start[1], stage[0], stage[1], fraction * dt, xp=xp)
    return xp.where(p.channel_gate_active, advanced, gate), stage[2]


def junction_voltage_kinetics(potential, p, *, xp=jnp):
    """(the junction voltages, the junction law's kinetics at them) at the node potentials."""
    voltage = xp.where(
        p.junction_active, potential[p.junction_sender] - potential[p.junction_receiver], 0.0
    )
    return voltage, junction_gate.kinetics(voltage, kinetic.junction_parameters(p), xp=xp)


def stage_junctions(stage, state, start, potential, availability, fraction, dt, p, *, xp=jnp,
                    structure=None):  # fmt: skip
    """N2's (a) at a stage: (the stage with its junction gates by their exponential update, its
    validity): one gate's (stage_junction_gates), or each series gate's and their product
    (stage_series_gates, FR-30)."""
    if series_junctions(structure):
        return stage_series_gates(
            stage, state, start, potential, availability, fraction, dt, p, structure, xp=xp
        )
    junction, ok = stage_junction_gates(
        state.junction_gate, start, potential, availability, fraction, dt, p, xp=xp,
        structure=structure,
    )  # fmt: skip
    return stage._replace(junction_gate=junction), ok


def predicted_series_gates(state, junction_voltage, theta, p, structure, *, xp=jnp):
    """FR-30: each series gate after theta by its exponential update at the start's kinetics
    (N2's operator-time prediction, as for one gate) [series_gate, edge]; padded edges held."""
    gates = getattr(state, SERIES_GATES)
    out = []
    for k, rates in enumerate(series_kinetics(junction_voltage, p, structure, xp=xp)):
        moved = gates[k] + (rates.target - gates[k]) * -xp.expm1(-rates.relaxation_per_s * theta)
        out.append(xp.where(p.junction_active, moved, gates[k]))
    return xp.stack(out)


def stage_series_gates(stage, state, start, potential, availability, fraction, dt, p, structure, *,
                       xp=jnp):  # fmt: skip
    """N2's (a) for cells.junction.junction_series_gates@1 (FR-30): each gate's exponential update from the
    step start to the stage at fraction * dt, as stage_junction_gates' for one gate, from each
    gate's Rates at the start's (`start`) and the stage's junction voltages; then junction_gate
    their product (S2); with the law's domain at the stage. (stage, valid)."""
    voltage = xp.where(
        p.junction_active, potential[p.junction_sender] - potential[p.junction_receiver], 0.0
    )
    gates = getattr(state, SERIES_GATES)
    out = []
    for k, (begin, end) in enumerate(zip(start, series_kinetics(voltage, p, structure, xp=xp),
                                         strict=True)):  # fmt: skip
        advanced = gates_advance(gates[k], begin, end, fraction * dt, xp=xp)
        out.append(xp.where(p.junction_active, advanced, gates[k]))
    stage = with_series_conductance(stage._replace(**{SERIES_GATES: xp.stack(out)}), p, xp=xp)
    return stage, series_junction_domain(stage, voltage, availability, p, structure, xp=xp)


def gates_advance(gate, begin, end, interval, *, xp=jnp):
    """exponential_gates.advance from two junction Rates (targets and time constants)."""
    return gates.advance(gate, begin.target, 1.0 / begin.relaxation_per_s, end.target,
                         1.0 / end.relaxation_per_s, interval, xp=xp)  # fmt: skip


def stage_junction_gates(
    gate, start, potential, availability, fraction, dt, p, *, xp=jnp, structure=None
):
    """N2's (a): each junction gate's exponential update from the step start to a stage at
    fraction * dt, as stage_gates' for the channels (exponential_gates.advance: the mean of the
    start's and the stage's relaxation rates, the target linear between them), from the law's
    kinetics at the start's (`start`, junction_gate.Rates) and the stage's junction voltages; with
    the law's domain at the stage. A gate stays between its start and its targets, in
    [minimum, 1], at any step, so no junction-gate step bound applies. Without a declared
    junction law the gates hold, as junction_gate_rhs's zeros hold them today."""
    if structure is not None and not structure.junction_laws:
        return gate, True
    voltage, stage = junction_voltage_kinetics(potential, p, xp=xp)
    advanced = gates.advance(
        gate,
        start.target,
        1.0 / start.relaxation_per_s,
        stage.target,
        1.0 / stage.relaxation_per_s,
        fraction * dt,
        xp=xp,
    )
    advanced = xp.where(p.junction_active, advanced, gate)
    parameters = kinetic.junction_parameters(p)
    ok = xp.all(junction_gate.domain_valid(advanced, voltage, parameters, availability, xp=xp))
    return advanced, ok


# --- FR-42 (D289): labelled rows' one-way amounts over an inner step ---------------------------
#
# Labels are shares of a physical row; they follow material only through one-way amounts. With
# `labels` (the labelled species' rows, static), imex_step and checked_step also return transfers:
# per direction and entity kind, (amount [m, entity] fmol over the step, each >= 0, source and
# destination node [entity] on the combined axis, cells then outside nodes). The state and validity
# are the unlabelled call's bit for bit; without labels nothing is traced. Each entity's amounts are
# the trapezoid of its one-way fluxes at the step's start and end states (the Euler IMEX, whose
# weights are all >= 0, combines its one explicit stage directly), closed to the booked move by the
# shared rule (numerics/one_way_split.close_one_way; D453: the gap on the larger amount, clamped at
# zero): forward - backward is the booked net at rounding, both stay >= 0 and second order, and a
# smaller amount keeps its own scale. ARS(2,2,2)'s explicit weights (delta, 1 - delta, 0),
# delta < 0, would make a stage-weighted one-way amount negative where a flux falls by more than
# 59% within a step.
# Declared kinds report theirs through their own hook (D303 item 6, kind_registry.Kind's
# label_transfers, the same rule on their own one-way fluxes and booked nets), appended after the
# core's; their refusals are their label_refusals (kind_registry.label_refusal_errors).

FR42_REFUSAL = "FR-42 (labelled rows inside @3's step)"


def label_errors(p, rows, *, structure=None, solver=None, model=None):
    """FR-42's refusals at the definition (host side, the layout's values): the reasons the
    labelled rows `rows` cannot be carried, or []. Declared kinds give their own reasons
    (label_refusals, read from their declarations in `model`, the parsed inner model); without
    the model they stay refused."""
    errors = []
    if solver == "rk4" or getattr(p, "imex_explicit", np.zeros((1,))).shape[0] == 0:
        errors.append(f"{FR42_REFUSAL}: RK4 refuses labels in version 1")
    if structure is not None and structure.kinds:
        if model is None:
            errors.append(
                f"{FR42_REFUSAL}: declared kinds give their refusals from their declarations, "
                "which need the parsed model"
            )
        else:
            species = tuple(model.species_ids[int(r)] for r in rows)
            errors += [
                f"{FR42_REFUSAL}: {reason}"
                for reason in kind_registry.label_refusal_errors(model.kinds, species)
            ]
    rows = list(rows)
    s = tissue.field_layout(p).surface
    valence = np.asarray(p.valence).reshape(len(p.valence), -1)[:, 0]
    faces = np.asarray(s.face_active, dtype=bool)
    for r in rows:
        if valence[r] != 0 and faces.any():
            errors.append(f"{FR42_REFUSAL}: charged row {r} on a logmean face has no one-way form")
        # A channel carries row r where its relative permeability [species, channel] is nonzero,
        # on an active population with a permeability (FR-42's fix: species row, not channel).
        relative = getattr(p, "channel_relative_permeability", None)
        if relative is not None and np.asarray(relative).shape[-1]:
            carried = np.asarray(relative)[r] != 0
            carried &= np.asarray(p.channel_active, dtype=bool) & (
                np.asarray(p.channel_permeability) > 0
            )
            if np.any(carried):
                errors.append(f"{FR42_REFUSAL}: row {r} crosses a channel population")
        # A pump moves row r where its stoichiometry [species, membrane] is nonzero at a patch with
        # a capacity.
        pumps = (
            ("stoichiometry", "pump_capacity"),
            ("calcium_stoichiometry", "calcium_pump_capacity"),
        )
        for stoichiometry, capacity in pumps:
            if hasattr(p, stoichiometry):
                moved = np.asarray(getattr(p, stoichiometry))[r] != 0
                if hasattr(p, capacity):
                    moved &= np.asarray(getattr(p, capacity)) > 0
                if np.any(moved):
                    errors.append(f"{FR42_REFUSAL}: row {r} is moved by a pump")
                    break
        # A forms face moves row r where a mover it carries (a positive factor on an active face)
        # changes the row: as itself, as a binder's form, or as a ligand a form carries. FR-42's
        # face term assumes one face factor per row, so version 1 refuses it (the build plan's
        # item 1; the face builder's line, landing after FR-42's hook).
        if _has_forms(p):
            changes = np.asarray(p.forms_face_stoichiometry)[:, r] != 0  # [mover]
            carried = (np.asarray(p.forms_face_factor) > 0) & np.asarray(
                p.forms_face_active, dtype=bool
            )[None, :]
            if np.any(changes[:, None] & carried):
                errors.append(
                    f"{FR42_REFUSAL}: row {r} is moved by a forms face ({forms_law.LAW_ID}), "
                    "whose one-way term is not built (version 1)"
                )
    return errors


def one_way_fluxes(view, p, rows, *, xp=jnp):
    """FR-42: the labelled rows' one-way fluxes (fmol/s) at one end of a step (a LabelView: its
    read's amounts, its potentials and its control), as (forward, backward) per entity kind
    [m, entity], in the transport law's own directions: faces sender to receiver, membranes cell
    to outside, junctions sender to receiver. Faces carry
    uncharged rows (W ln(a/b) = c (a - b), c = face_factor / MOL_PER_FMOL, so c a and c b);
    membranes and junctions the constant-field law's two terms, opening x B(-x) c_from and
    B(x) c_to (laws/junctions/selective)."""
    from cells.laws.electrochemistry import bernoulli

    idx = xp.asarray(rows)
    s = tissue.field_layout(p).surface
    n = p.active.size
    ci, co = physical_amounts(view.read, p)
    ci = xp.where(p.active, ci / p.volume, 1.0)
    co = xp.where(p.outside_active, co / p.extracellular_volume, 1.0)
    z = p.valence[idx]
    rt = R * p.temperature
    cell, outside = view.potentials[:n], view.potentials[n:]

    def route(c_from, c_to, dv, area, permeability, opening, active):
        x = z * F * xp.where(active, dv, 0.0) / rt
        prefactor = area * permeability[idx] * opening / MOL_PER_FMOL
        c_from, c_to = xp.where(active, c_from, 1.0), xp.where(active, c_to, 1.0)
        forward = xp.where(active, prefactor * c_from * bernoulli(-x, xp=xp), 0.0)
        backward = xp.where(active, prefactor * c_to * bernoulli(x, xp=xp), 0.0)
        return forward, backward

    membrane = route(
        ci[idx][:, s.membrane_cell],
        co[idx][:, s.membrane_outside],
        cell[s.membrane_cell] - outside[s.membrane_outside],
        s.membrane_area,
        s.membrane_permeability,
        view.control.membrane,
        s.membrane_active,
    )
    junction = route(
        ci[idx][:, s.junction_sender],
        ci[idx][:, s.junction_receiver],
        cell[s.junction_sender] - cell[s.junction_receiver],
        s.junction_area,
        s.junction_permeability,
        view.control.junction * view.state.junction_gate,
        s.junction_active,
    )
    c = xp.where(s.face_active, s.face_factor[idx] / MOL_PER_FMOL, 0.0)
    face = (
        c * xp.where(s.face_active, co[idx][:, s.face_sender], 0.0),
        c * xp.where(s.face_active, co[idx][:, s.face_receiver], 0.0),
    )
    return dict(face=face, membrane=membrane, junction=junction)


def step_transfers(start, end, p, dt, rows, *, xp=jnp, direct=None):
    """FR-42: the step's transfers (module comment above) between its two ends (LabelViews): the
    trapezoid of the start and end one-way fluxes (or `direct`, the Euler IMEX's combined stage
    terms, the end then carrying only its state), closed to the booked net (the end state's
    accumulators less the start's) by the shared rule (numerics/one_way_split.close_one_way)."""
    idx = xp.asarray(rows)
    s = tissue.field_layout(p).surface
    n = p.active.size
    if direct is None:
        a = one_way_fluxes(start, p, rows, xp=xp)
        b = one_way_fluxes(end, p, rows, xp=xp)
        sums = {k: one_way_split.step_one_way_amounts(a[k], b[k], dt) for k in a}
    else:
        sums = direct
    nodes = dict(
        face=(n + s.face_sender, n + s.face_receiver),
        membrane=(s.membrane_cell, n + s.membrane_outside),
        junction=(s.junction_sender, s.junction_receiver),
    )
    booked = dict(face="face_transferred", membrane="membrane_transferred",
                  junction="junction_transferred")  # fmt: skip
    transfers = []
    for kind in ("face", "membrane", "junction"):
        forward, backward = sums[kind]
        net = (getattr(end.state, booked[kind]) - getattr(start.state, booked[kind]))[idx]
        split = one_way_split.close_one_way(forward, backward, net, xp=xp)  # The shared rule.
        source, destination = nodes[kind]
        transfers.append((split.forward, source, destination))
        transfers.append((split.backward, destination, source))
    return tuple(transfers)


# --- FR-50 (D327): the kinds' one-way records over an inner step -------------------------------
#
# A kind that declares one-way records (kind_registry.Kind's one_way_records, bound per definition)
# gives each record's one-way fluxes at the step's two ends (one_way_fluxes) and its net record at
# each end state (one_way_nets). The step applies the labels' rule (numerics/one_way_split.py) at
# the labels' ends, one end view serving both where both are declared, and writes after the kinds
# book: each record F and B gains its closed amount (numerics/one_way_split.close_one_way, D453),
# and its gap field max(gap, r), r the step's relative gap measured before the correction. Without
# a declared record nothing is traced.
#
# The records are passive (the lead's ruling, 24 November 2026): they never refuse a step. A pair
# whose step is unresolved (its end-of-step solve failed, or an amount came out not finite) keeps
# its records where they were, and its gap becomes ONE_WAY_UNRESOLVED, 2.0. That value is outside
# r's range [0, 1] by design, and the running maximum keeps it for the rest of the run, so every
# reading of the gap fails closed.
ONE_WAY_UNRESOLVED = 2.0


def one_way_kinds(kinds):
    """The kinds that declare one-way records (static: bound to their entries), in hook order."""
    return tuple(kind for kind in kinds if kind.one_way_records)


def _step_ends(state, stage, read, start, control, p, *, xp, kinds, structure, euler, weight):
    """(begin, end, weight, valid): FR-42's and FR-50's ends of a step. begin is the start's
    LabelView at its routed control; under the Euler IMEX end holds the end state alone and weight
    is its one stage's (dt a[last, 0] >= 0); otherwise end is crossing_view's solve at the end
    state, weight None, and valid that solve's."""
    routed = control
    if kinds and structure.routes:  # The routing door at the start, as readouts opens it.
        routed = _route(structure, kinds, read, control, p, xp=xp)[0]
    begin = LabelView(state, read, start, routed)
    if euler:
        return begin, LabelView(stage), weight, True
    end, valid = crossing_view(stage, control, p, xp=xp, kinds=kinds, structure=structure)
    return begin, end, None, valid


def one_way_records(
    recording, begin, end, start, stage, p, dt, *, weight=None, resolved=True, xp=jnp
):
    """FR-50: {record field: value at the step's end} for every recording kind's records, from its
    one-way fluxes at the step's two ends (LabelViews; under the Euler IMEX `weight` times the
    start's) and its net record's change from `start` to `stage`, by the shared rule. Where the
    step is unresolved (`resolved` false: its end view's solve failed) or a pair's amounts are not
    finite, the pair keeps its records, and its gap becomes ONE_WAY_UNRESOLVED (see above)."""
    out = {}
    for kind in recording:
        at_start = kind.one_way_fluxes(begin, p, xp=xp)
        at_end = kind.one_way_fluxes(end, p, xp=xp) if weight is None else None
        before, after = kind.one_way_nets(start, p, xp=xp), kind.one_way_nets(stage, p, xp=xp)
        for record in kind.one_way_records:
            forward, backward = one_way_split.step_one_way_amounts(
                at_start[record.net], None if at_end is None else at_end[record.net], dt,
                weight=weight,
            )  # fmt: skip
            split = one_way_split.close_one_way(
                forward, backward, after[record.net] - before[record.net], xp=xp
            )
            out[record.forward], out[record.backward], out[record.gap] = _record_step(
                getattr(start, record.forward), getattr(start, record.backward),
                getattr(start, record.gap), split, resolved, xp=xp,
            )  # fmt: skip
    return out


def _record_step(before_f, before_b, before_gap, split, resolved, *, xp):
    """(F, B, gap) at a step's end from their values at its start and the step's closed split
    (one_way_split.close_one_way): each record plus its closed amount, and the gap's running
    maximum of the step's relative gap; where the step is unresolved or an amount is not finite,
    the records stay and the gap becomes ONE_WAY_UNRESOLVED (see above)."""
    after_f, after_b = before_f + split.forward, before_b + split.backward
    relative = one_way_split.one_way_gap_relative(split, xp=xp)
    ok = resolved & xp.isfinite(after_f) & xp.isfinite(after_b) & xp.isfinite(relative)
    return (
        xp.where(ok, after_f, before_f),
        xp.where(ok, after_b, before_b),
        xp.maximum(before_gap, xp.where(ok, relative, ONE_WAY_UNRESOLVED)),
    )


# --- FR-50 phase 2 (D327): @3's own one-way records over an inner step --------------------------
#
# The model key one_way_records declares pairs (an entity of @3's and a species row; the
# structure's one_way_records, sorted, so each entity kind's pairs are contiguous: one_way_slices).
# Each pair's one-way fluxes at one end of a step (own_one_way_fluxes) are its net record's two
# directions at that end's LabelView, from @3's own kernels:
# - a patch's own route, a junction and an uncharged face row: FR-42's kernel (one_way_fluxes,
#   unchanged), read at the pair's row and entity;
# - a channel population: channel_rates' own split (channel_one_way_split), with the gates, the
#   read's concentrations, the end's potentials, the routed availability and the block's u there.
# The step applies the shared rule at the ends the kinds' records and the labels read (_step_ends)
# and writes after the tableau and the kinds' records: F and B gain their closed amounts, the gap
# max(gap, r), with the kinds' passive semantics (_record_step). Nothing reads the records, so a
# world's every other field is its twin's without the key.


def own_one_way_fluxes(view, p, structure, *, xp=jnp):
    """FR-50 phase 2: each declared pair's one-way fluxes (forward, backward) [pair] (fmol/s, each
    >= 0, in its net record's orientation) at one end of a step (a LabelView), in the structure's
    order (the comment above)."""
    slices = one_way_slices(structure)
    rows, entities = p.one_way_row, p.one_way_entity
    routes = None
    if set(slices) - {"channel"}:  # FR-42's kernel, over every row, where a route is recorded.
        routes = one_way_fluxes(view, p, tuple(range(p.valence.shape[0])), xp=xp)
    forward, backward = [], []
    for kind, (start, stop) in slices.items():
        if kind == "channel":
            terms = channel_one_way_fluxes(view, p, structure, xp=xp)
        else:
            terms = routes[kind]
        row, entity = rows[start:stop], entities[start:stop]
        forward.append(terms[0][row, entity])
        backward.append(terms[1][row, entity])
    return xp.concatenate(forward), xp.concatenate(backward)


def channel_one_way_fluxes(view, p, structure, *, xp=jnp):
    """FR-50 phase 2: every population's one-way fluxes (outward, inward) [species, channel] at one
    end of a step (a LabelView: its state's gates, its read's concentrations, its potentials and its
    routed control), channel_rates' own split at that end."""
    n = p.active.size
    ci, co = physical_amounts(view.read, p)
    ci = xp.where(p.active, ci / p.volume, 1.0)
    co = xp.where(p.outside_active, co / p.extracellular_volume, 1.0)
    voltage = xp.where(
        p.membrane_active,
        view.potentials[p.membrane_cell] - view.potentials[n + p.membrane_outside],
        0.0,
    )
    return channel_rates(
        view.state.channel_gate,
        ci,
        co,
        voltage,
        xp.zeros_like(p.membrane_permeability),  # No heat is asked for.
        view.control.channel,
        p,
        xp=xp,
        structure=structure,
        one_way=True,
    )[5]


def own_one_way_nets(state, p, structure, *, xp=jnp):
    """FR-50 phase 2: each declared pair's net record [pair] at a state (its entity kind's net
    record, ONE_WAY_NETS, at the pair's row and entity), in the structure's order."""
    rows, entities = p.one_way_row, p.one_way_entity
    nets = []
    for kind, (start, stop) in one_way_slices(structure).items():
        net = getattr(state, ONE_WAY_NETS[kind])
        nets.append(net[rows[start:stop], entities[start:stop]])
    return xp.concatenate(nets)


def own_one_way_records(
    begin, end, start, stage, p, dt, *, structure, weight=None, resolved=True, xp=jnp
):
    """FR-50 phase 2: {record field: value at the step's end} of @3's own records, from each pair's
    one-way fluxes at the step's two ends (LabelViews; under the Euler IMEX `weight` times the
    start's) and its net record's change from `start` to `stage`, by the shared rule, with the
    kinds' passive semantics (_record_step)."""
    at_start = own_one_way_fluxes(begin, p, structure, xp=xp)
    at_end = own_one_way_fluxes(end, p, structure, xp=xp) if weight is None else None
    forward, backward = one_way_split.step_one_way_amounts(at_start, at_end, dt, weight=weight)
    net = own_one_way_nets(stage, p, structure, xp=xp) - own_one_way_nets(
        start, p, structure, xp=xp
    )
    split = one_way_split.close_one_way(forward, backward, net, xp=xp)
    f, b, gap = _record_step(
        start.one_way_forward_fmol, start.one_way_backward_fmol, start.one_way_gap_relative,
        split, resolved, xp=xp,
    )  # fmt: skip
    return dict(one_way_forward_fmol=f, one_way_backward_fmol=b, one_way_gap_relative=gap)


def crosses_floating(structure):
    """Fix (A) (D273): whether a junction joins two capacitor components where one floats (the
    structure's crossing_junctions; static)."""
    return structure is not None and bool(structure.crossing_junctions)


def crossing_view(state, control, p, *, xp=jnp, kinds=(), structure=None):
    """(LabelView, valid): crossing_potential's solve with the read and the routed control it
    solves at, so FR-42's end of a step reads what the stage rates read."""
    from cells.execution.schedule import SurfaceControl

    read = _stage_read(state, p, kinds, xp=xp)[0] if kinds else state
    if kinds and structure.routes:  # §7.4 (n): the routing door, as readouts opens it.
        control = _route(structure, kinds, read, control, p, xp=xp)[0]
    values = _field_values(
        state,
        read,
        SurfaceControl(control.membrane, control.junction * state.junction_gate),
        p,
        xp=xp,
    )
    potential = values.potential_V
    valid = xp.all(xp.isfinite(potential)) & values.converged
    return LabelView(state, read, potential, control), valid


def crossing_potential(state, control, p, *, xp=jnp, kinds=(), structure=None):
    """Fix (A) (D273): a stage state's quasi-static potentials and their validity, solved as
    readouts solves the step start's: the field at the state's charges, with the stage read and the
    routing door, and each floating component's offset by current balance at the state's own
    junction openings. Where a junction joins capacitor components and one floats, the stage solve's
    offsets follow from current balance with a lagged junction current, and its junction converges
    at first order; the explicit rates (and N2's stage junction gates) read these instead."""
    view, valid = crossing_view(state, control, p, xp=xp, kinds=kinds, structure=structure)
    return view.potentials, valid


def imex_step(
    state, dt, control, p, *, xp=jnp, membrane_process=None, structure=None, labels=None,
    cycles=False,
):
    """surface_pump_v2.imex_step with channel currents and exponential stage gates.

    With a membrane_process (opt-in, module docstring) the call returns
    (state, valid, (transfer, heat)): the process's applied transfer
    [species, membrane] (fmol) and its trapezoid heat [membrane] (pJ) over the
    step, for the composing model's own ledgers. Otherwise (state, valid).
    With labels (FR-42) the labelled rows' transfers follow; with cycles too (FR-58's option (b),
    static, only where a label owner asks), each reporting kind's cycles over the step
    (label_cycles: CycleConversions), at the transfers' own ends.
    """
    hook = {} if membrane_process is None else dict(membrane_process=membrane_process)
    hook["structure"] = structure
    one = {"conversions": True} if cycles else {}  # FR-58's option (b) (static): one-end rows
    # are the kinds' conversions (label_cycles), not crossings; otherwise today's call.
    processes = []
    kinds = _kinds(structure)
    if labels is not None and forms_faces_declared(structure):  # Version 1 (label_errors' line).
        raise ConfigError(
            f"{FR42_REFUSAL}: {forms_law.LAW_ID}'s faces have no one-way term (version 1)"
        )
    if labels is not None:  # FR-42 (static, D303 item 6): a kind's moves need its refusals.
        for kind in kinds:
            if kind.rates is not None and kind.label_refusals is None:
                raise ConfigError(
                    f"{FR42_REFUSAL}: kind {kind.kind_id} has a rates hook and no label_refusals, "
                    "so it is refused beside labels (fail-closed)"
                )
    f = tissue.field_layout(p)
    s, explicit_matrix, implicit_matrix = f.surface, p.imex_explicit, p.imex_implicit
    stages = explicit_matrix.shape[0]
    first_values = readouts(state, control, p, xp=xp, structure=structure)
    start = first_values.field.potential_V
    valid = first_values.valid
    if kinds:  # The face weights' amounts are the read's (§7.4 (k)).
        read, read_valid = _stage_read(state, p, kinds, xp=xp)
        valid &= read_valid
    else:
        read = state
    drift = first_values.derivative.extracellular_amount_increment  # The stored totals' rate.
    operator_time = imex.operator_times(p.imex_operator_time)[0]  # The faces' (today's scalar).
    if structure is not None and structure.free_amount_reads:
        # P1 (CORE_SEAMS §17; §19 as amended, static): the predictor reads the quantity it
        # differentiates. The stored totals are predicted, and the stage read at them gives the
        # free amounts, its closure's after equilibration; a failed read refuses the step. Every
        # stage read here takes this form (_check_stage_rows), and the read leaves rows it does
        # not hold as stored. Elsewhere, today's form: the start read's amount plus the stored
        # derivative.
        stored = state.extracellular_amount_increment + operator_time * dt * drift
        ahead, ahead_ok = _stage_read(
            state._replace(extracellular_amount_increment=stored), p, kinds, xp=xp
        )
        valid &= ahead_ok
        predicted = p.extracellular_amount_reference + ahead.extracellular_amount_increment
    else:
        amount = p.extracellular_amount_reference + read.extracellular_amount_increment
        predicted = amount + operator_time * dt * drift
    predicted = xp.where(p.outside_active, predicted / p.extracellular_volume, 1.0)
    if empty_rows_declared(structure):
        valid &= xp.all(
            xp.isfinite(predicted) & xp.where(p.empty_outside_rows, predicted >= 0, predicted > 0)
        )
    else:
        valid &= xp.all(xp.isfinite(predicted) & (predicted > 0))
    weight, _ = imex.face_weights(xp.where(predicted > 0, predicted, 1.0), s, xp=xp)
    # The coefficient before the Laplacian, in today's order, so a world without N2 keeps
    # today's program text (crossrev compares it).
    coefficient = implicit_matrix[-1, -1] * dt
    laplacian = imex.operator_laplacian(weight, s, f, xp=xp)  # On the sparse field, its pattern's.
    forms_weight = None
    if forms_faces_declared(structure):  # The forms faces' movers, frozen as the faces' (static).
        faces = forms_faces_of(p)
        ends = forms_ends(xp.where(predicted > 0, predicted, 1.0), p, xp=xp)
        forms_weight, _ = imex.forms_face_weights(*ends, faces, xp=xp)
        laplacian = laplacian + imex.forms_face_laplacian(
            forms_weight, p.temperature, laplacian.shape[0], p.active.size, faces, xp=xp
        )
    n2 = implicit_conductances(p)  # N2 (D235, static): the routes' slopes join the operator.
    if n2 and forms_weight is not None:  # Version 1 (the parse refuses it first).
        raise ConfigError(forms_law.LAW_ID + " is refused under N2 in version 1")
    crossing = crosses_floating(structure)  # Fix (A) (D273, static): () for every other world.
    if n2:
        conductances, ok = operator_time_conductances(
            StepStart(state, first_values, start),
            control,
            p,
            dt,
            xp=xp,
            kinds=kinds,
            structure=structure,
        )
        valid &= ok
        laplacian = laplacian + conductance_laplacian(conductances, p, xp=xp)
        hook["conductances"] = conductances
    operator, ok = imex.factor_operator(coefficient, laplacian, p.boundary_V, f, xp=xp)
    valid &= ok
    rates, ok, *process = explicit_rates(state, start, control, p, xp=xp, **hook)
    processes += process
    explicit, implicit, valid = [rates], [None], valid & ok
    explicit_states = [state]  # Each explicit stage's state (gap 7's per-stage values).
    # Channel currents are explicit: refuse the step where their actual
    # conductance at an explicit stage exceeds the family's stability bound. Under N2 the
    # patches' and channels' slopes are implicit, so the rule counts the kinds' terms alone.
    valid &= dt * membrane_rate(
        state, control, p, xp=xp, structure=structure, potentials=start, explicit_only=n2
    ) <= (EXPLICIT_STEP_BOUND)
    material = material_rate(state, control, p, xp=xp, structure=structure, potentials=start)
    if material is not None:  # D4: a kind's material slope joins the same per-stage bound.
        valid &= dt * material <= EXPLICIT_STEP_BOUND
    # The start kinetics are the law's own (readouts at the start potentials).
    start_kinetics = (first_values.channel_targets, first_values.channel_tau_s)
    # (a)'s start: the junction law's kinetics at the start's junction voltages.
    if n2 and series_junctions(structure):  # FR-30: each gate's Rates at the start.
        voltage = xp.where(
            p.junction_active, start[p.junction_sender] - start[p.junction_receiver], 0.0
        )
        start_junction = series_kinetics(voltage, p, structure, xp=xp)
    else:  # Today's.
        start_junction = junction_voltage_kinetics(start, p, xp=xp)[1] if n2 else None
    potential, stage = start, state
    for i in range(1, stages):
        known = first._combine(
            state,
            dt,
            [(explicit_matrix[i, j], explicit[j]) for j in range(i)]
            + [(implicit_matrix[i, j], implicit[j]) for j in range(1, i)],
        )
        charge = node_charge(known, p, xp=xp)
        potential, residual = imex.solve_operator(charge, operator, xp=xp)
        scale = xp.maximum(  # Today's order of evaluation (crossrev compares the program text).
            xp.abs(charge), xp.abs(imex.operator_product(operator, potential, xp=xp))
        )
        valid &= xp.all(xp.isfinite(potential))
        valid &= xp.all(xp.abs(residual) <= field.CHARGE_ATOL_C + field.CHARGE_RTOL * scale)
        if n2:  # The routes' linear parts join the faces', their heat at the stage's state.
            drift = implicit_rates(weight, potential, state, p, xp=xp, conductances=conductances)
            stage = first._combine(known, dt, [(implicit_matrix[i, i], drift)])
            drift, ok = implicit_route_heat(
                drift, stage, conductances, potential, p, xp=xp, kinds=kinds
            )
            valid &= ok
        elif forms_weight is not None:  # The forms faces' electromigration beside the faces'.
            drift = implicit_rates(weight, potential, state, p, xp=xp, forms_weight=forms_weight)
        else:
            drift = implicit_rates(weight, potential, state, p, xp=xp)
        implicit.append(drift)
        stage = first._combine(known, dt, [(implicit_matrix[i, i], drift)])
        shared = None
        if gate_shifts_declared(structure):  # FR-64's O2(b) (static): one read per stage.
            shared, ok = _stage_read(stage, p, kinds, xp=xp) if kinds else (stage, True)
            valid &= ok
        gate, ok = stage_gates(
            state.channel_gate,
            start_kinetics,
            potential_kinetics(potential, p, xp=xp, structure=structure, read=shared),
            entity_sum(explicit_matrix[i], axis=None, xp=xp),
            dt,
            p,
            xp=xp,
        )
        stage, valid = stage._replace(channel_gate=gate), valid & ok
        if n2:  # (a): the junction gates by their exponential update, as the channel gates.
            fraction = entity_sum(explicit_matrix[i], axis=None, xp=xp)
            moved, ok = stage_junctions(
                stage,
                state,
                start_junction,
                potential,
                control.junction,
                fraction,
                dt,
                p,
                xp=xp,
                structure=structure,
            )
            if crossing:  # Fix (A): the gates again, at the moved stage's quasi-static potentials.
                quasi, solved = crossing_potential(
                    moved, control, p, xp=xp, kinds=kinds, structure=structure
                )
                moved, ok = stage_junctions(
                    stage,
                    state,
                    start_junction,
                    quasi,
                    control.junction,
                    fraction,
                    dt,
                    p,
                    xp=xp,
                    structure=structure,
                )
                valid &= solved
            stage = moved
            valid &= ok
        elif series_junctions(structure):  # FR-30 (S2): the tableau moved the gates; the product.
            stage = series_stage(stage, state, p, xp=xp)
        if i < stages - 1:
            if crossing:  # Fix (A): the rates at the stage state's quasi-static potentials.
                at, solved = crossing_potential(
                    stage, control, p, xp=xp, kinds=kinds, structure=structure
                )
                valid &= solved
            else:
                at = potential
            reads = {}
            if shared is not None and kinds:  # FR-64: the read's amounts on the moved gates.
                reads["read"] = stage._replace(
                    amount_increment=shared.amount_increment,
                    extracellular_amount_increment=shared.extracellular_amount_increment,
                )  # A stage read replaces amounts only (B4's and the general closure's).
            rates, ok, *process = explicit_rates(stage, at, control, p, xp=xp, **hook, **reads)
            processes += process
            explicit.append(rates)
            explicit_states.append(stage)
            valid &= ok & (
                dt
                * membrane_rate(
                    stage,
                    control,
                    p,
                    xp=xp,
                    structure=structure,
                    potentials=potential,
                    explicit_only=n2,
                )
                <= EXPLICIT_STEP_BOUND
            )
            material = material_rate(
                stage, control, p, xp=xp, structure=structure, potentials=potential
            )
            if material is not None:
                valid &= dt * material <= EXPLICIT_STEP_BOUND
    last = stages - 1

    def applied(name):
        return sum(
            explicit_matrix[last, j] * getattr(explicit[j], name) for j in range(stages - 1)
        ) + sum(implicit_matrix[last, j] * getattr(implicit[j], name) for j in range(1, stages))

    # Dissipation of the applied average face flux, J^2 RT / W >= 0.
    flux = applied("face_transferred")
    heat = (
        1e-3
        * R
        * p.temperature
        * species_sum(
            xp.where(weight > 0, flux * flux / xp.where(weight > 0, weight, 1.0), 0.0), xp=xp
        )
    )
    if forms_weight is not None:  # Each mover's dissipation, J^2 RT / W >= 0, as the faces'.
        forms_flux = applied("forms_face_transferred")
        forms_heat = (
            1e-3
            * R
            * p.temperature
            * species_sum(
                xp.where(
                    forms_weight > 0,
                    forms_flux * forms_flux / xp.where(forms_weight > 0, forms_weight, 1.0),
                    0.0,
                ),
                xp=xp,
            )
        )
        stage = stage._replace(
            forms_face_dissipated_energy_pJ=state.forms_face_dissipated_energy_pJ + dt * forms_heat
        )
    electrode = first.electrode_increment(state, stage, p, xp=xp)
    if empty_rows_declared(structure):
        co = xp.where(
            p.outside_active & p.reservoir,
            p.extracellular_amount_reference / p.extracellular_volume,
            1.0,
        )
    else:
        co = xp.where(
            p.outside_active, p.extracellular_amount_reference / p.extracellular_volume, 1.0
        )
    if buffered_held_baths_declared(structure):  # FR-80 (static): envelope-theorem free c_b.
        co = xp.where(p.reservoir_free_mask, p.reservoir_free_concentration_mM, co)
    mu = R * p.temperature * xp.log(co) + p.valence * F * p.boundary_V
    stage = stage._replace(
        face_dissipated_energy_pJ=state.face_dissipated_energy_pJ + dt * heat,
        electrode_charge_transferred_C=state.electrode_charge_transferred_C + electrode,
        reservoir_work_pJ=state.reservoir_work_pJ
        + 1e-3 * species_sum(mu * (dt * applied("reservoir_supplied")), xp=xp),
        electrode_work_pJ=state.electrode_work_pJ + 1e12 * p.boundary_V * electrode,
    )
    if exact_faces(structure):  # cells.heat.exact_free_energy_heat@1 (D280, a static choice).
        # Each face books its rows' exact free-energy release from the nodes' start and end
        # amounts, in place of the face heat above: no clamp, and no other form where a share
        # falls below its floor or a row's shares miss its exact change (the step is refused).
        release, booked = exact_face_heat(state, stage, p, xp=xp)
        valid &= booked
        stage = stage._replace(face_dissipated_energy_pJ=state.face_dissipated_energy_pJ + release)
    if p.junction_heat_trapezoid.shape[0]:  # cells.heat.trapezoid_nonnegative@1 (a static choice).
        # The tableau's explicit weights (delta, 1 - delta), delta < 0, book a negative
        # junction heat increment where a junction's power falls by more than 59% in a
        # step (its voltage crossing zero). This booking instead averages the start
        # and end states' junction powers, both >= 0 (sum_s J_s dmu_s with J_s and dmu_s
        # of one sign); the end state's at its last-stage potentials, which satisfy
        # C phi = its charges. Only this ledger changes: the state is the default's.
        end_power = junction_heat_rate(stage, potential, control, p, xp=xp)
        # Under N2 stage 0's explicit rates hold the remainder alone: the start's whole power.
        start_power = (
            junction_heat_rate(state, start, control, p, xp=xp)
            if n2
            else explicit[0].junction_dissipated_energy_pJ
        )
        stage = stage._replace(
            junction_dissipated_energy_pJ=state.junction_dissipated_energy_pJ
            + 0.5 * dt * (start_power + end_power)
        )
    booked = trapezoid_fields(structure)  # Seam D (§6.2): static; () by default.
    exact = exact_patches(structure)  # FR-59's landing 1 (branch X): static; False by default.
    if booked or exact:
        # The end state's rates, at the last-stage potentials, with the stage read and the routing
        # door (explicit_rates, as at every explicit stage): the trapezoid's end powers, and the
        # exact booking's reversal test and fallback. Evaluated once where both are picked.
        whole = {k: v for k, v in hook.items() if k != "conductances"}  # N2: whole heat rates.
        at = potential
        if crossing:  # Fix (A): as every explicit stage's rates.
            at, solved = crossing_potential(
                stage, control, p, xp=xp, kinds=kinds, structure=structure
            )
            valid &= solved
        end_rates, end_ok, *_ = explicit_rates(stage, at, control, p, xp=xp, **whole)
        valid &= end_ok
    if booked:
        # The trapezoid, written once: each booked class's heat rates (and any declared companion
        # work fields, FR-72) at the end state, averaged with stage 0's. Only those booked ledger
        # fields change; the physical state is the tableau's. Junctions keep their own switch above.
        start_rates = explicit[0]
        if n2:  # Stage 0's explicit rates hold the remainder alone: the start's whole rates.
            start_rates, start_ok, *_ = explicit_rates(state, start, control, p, xp=xp, **whole)
            valid &= start_ok
        stage = stage._replace(
            **{
                k: getattr(state, k) + 0.5 * dt * (getattr(start_rates, k) + getattr(end_rates, k))
                for k in booked
            }
        )
    if exact:  # cells.heat.exact_free_energy_heat@1 on @3's patches, channels and Na/K pumps.
        # Each picked class's heat fields take their movers' exact shares, in place of the
        # tableau's; a reversing mover below its floor books its trapezoid, its difference kept
        # in the recorded excess. The state is the tableau's; a share below its floor from a mover
        # that does not reverse, or a row whose shares miss its exact change, refuses the step.
        heat, excess, scale, ok = exact_patch_heat(
            state, stage, explicit, end_rates, dt, p, structure, xp=xp
        )
        valid &= ok
        stage = stage._replace(
            **{k: getattr(state, k) + v for k, v in heat.items()},
            **{EXACT_EXCESS: getattr(state, EXACT_EXCESS) + excess},
            **{EXACT_TERMS: getattr(state, EXACT_TERMS) + scale},
        )
    if kinds:  # Gap 7: the kinds' per-stage values, their running extrema over the stages.
        extrema = _stage_extrema(kinds, state, explicit_states, explicit, p, xp=xp)
        stage = stage._replace(**extrema)
    if kinds:  # §7.4 (k), book: a kind's bookings from the step's applied rates.
        booked, ok = _kind_bookings(kinds, applied, state, stage, control, p, dt, xp=xp)
        stage, valid = stage._replace(**booked), valid & ok
    recording, own, ends = one_way_kinds(kinds), records_declared(structure), None
    if recording or own:  # FR-50 (static): the one-way records, after the kinds book.
        euler = stages == 2 and not n2  # The Euler IMEX: its one explicit stage, weights >= 0.
        ends = _step_ends(
            state, stage, read, start, control, p, xp=xp, kinds=kinds, structure=structure,
            euler=euler, weight=dt * explicit_matrix[last, 0] if euler else None,
        )  # fmt: skip
        begin, end, weight, solved = ends
    if recording:  # The kinds' records (phase 1).
        gated = presence_gated(p, structure, xp=xp)  # The layout the kinds' rates see (Q2).
        records = one_way_records(
            recording, begin, end, state, stage, gated, dt, weight=weight, resolved=solved, xp=xp
        )
        stage = stage._replace(**records)  # Passive: the step's validity is its own.
    if own:  # Phase 2: @3's own records, at the same ends; passive too.
        records = own_one_way_records(
            begin, end, state, stage, p, dt, structure=structure, weight=weight, resolved=solved,
            xp=xp,
        )  # fmt: skip
        stage = stage._replace(**records)
    if vshift.PhShift.KEY in block_shift_kinds(structure):  # FR-64 (static): the end's window.
        valid &= shift_window_valid(stage, p, structure, xp=xp)
    valid &= domain_valid(stage, p, p.active, xp=xp, structure=structure)
    for value in stage:
        valid &= xp.all(xp.isfinite(value))
    extra = ()
    if labels is not None and ends is not None:  # FR-42 beside FR-50: the records' ends.
        begin, end, weight, _ = ends
        if weight is not None:  # The Euler IMEX: its one explicit stage, weights >= 0.
            terms = one_way_fluxes(begin, p, labels, xp=xp)
            direct = {k: (weight * f, weight * b) for k, (f, b) in terms.items()}
            transfers = step_transfers(begin, end, p, dt, labels, xp=xp, direct=direct)
            weighted = dict(weight=weight)
        else:
            transfers, weighted = step_transfers(begin, end, p, dt, labels, xp=xp), {}
        gated = presence_gated(p, structure, xp=xp)
        for kind in kinds:  # D303 item 6: each reporting kind's transfers, after the core's.
            if kind.label_transfers is not None:
                transfers += tuple(
                    kind.label_transfers(begin, end, gated, dt, labels, xp=xp, **weighted, **one)
                )
        extra = (transfers,)
        if cycles:  # FR-58's option (b) (static): each reporting kind's cycles, the same ends.
            extra += (_label_cycles(kinds, begin, end, gated, dt, weighted, xp=xp),)
    elif labels is not None:  # FR-42 (static): the labelled rows' transfers; nothing else changes.
        routed = control
        if kinds and structure.routes:  # The routing door at the start, as readouts opens it.
            routed = _route(structure, kinds, read, control, p, xp=xp)[0]
        begin = LabelView(state, read, start, routed)
        if stages == 2 and not n2:  # The Euler IMEX: its one explicit stage, weights >= 0.
            terms = one_way_fluxes(begin, p, labels, xp=xp)
            weight = dt * explicit_matrix[last, 0]
            direct = {k: (weight * f, weight * b) for k, (f, b) in terms.items()}
            end, weighted = LabelView(stage), dict(weight=weight)
            transfers = step_transfers(begin, end, p, dt, labels, xp=xp, direct=direct)
        else:
            end, _ = crossing_view(stage, control, p, xp=xp, kinds=kinds, structure=structure)
            transfers, weighted = step_transfers(begin, end, p, dt, labels, xp=xp), {}
        gated = presence_gated(p, structure, xp=xp)  # The layout the kinds' rates see (Q2).
        for kind in kinds:  # D303 item 6: each reporting kind's transfers, after the core's.
            if kind.label_transfers is not None:
                transfers += tuple(
                    kind.label_transfers(begin, end, gated, dt, labels, xp=xp, **weighted, **one)
                )
        extra = (transfers,)
        if cycles:  # FR-58's option (b) (static): each reporting kind's cycles, the same ends.
            extra += (_label_cycles(kinds, begin, end, gated, dt, weighted, xp=xp),)
    if membrane_process is None:
        kept = jax.tree.map(lambda old, new: xp.where(valid, new, old), state, stage)
        return (kept, valid, *extra)
    # The process's applied transfer (the tableau's explicit weights: the exact
    # amount change it made) and its heat, the trapezoid of its start power and
    # its power at the end state and last-stage potentials.
    transfer = dt * sum(explicit_matrix[last, j] * processes[j].flux for j in range(stages - 1))
    n = p.active.size
    ci, co = physical_amounts(stage, p)
    end = membrane_process(
        xp.where(p.active, ci / p.volume, 1.0)[:, p.membrane_cell],
        xp.where(p.outside_active, co / p.extracellular_volume, 1.0)[:, p.membrane_outside],
        p.volume[p.membrane_cell],
        xp.where(
            p.membrane_active, potential[p.membrane_cell] - potential[n + p.membrane_outside], 0.0
        ),
        xp=xp,
    )
    heat = 0.5 * dt * (processes[0].heat + end.heat)
    valid &= end.valid & xp.all(xp.isfinite(heat)) & xp.all(xp.isfinite(transfer))
    new = jax.tree.map(lambda old, new: xp.where(valid, new, old), state, stage)
    return (new, valid, (transfer, heat), *extra)


def junction_heat_rate(state, potential, control, p, *, xp=jnp):
    """Each junction's dissipation (pJ/s) at the given node potentials.

    The junction part of numerics/surface_transport.transport: constant-field
    flux (laws/junctions/selective.selective_flux) at the gated opening times the
    species' electrochemical potential difference, summed over species.
    """
    s = tissue.field_layout(p).surface
    ci, _ = physical_amounts(state, p)
    ci = xp.where(p.active, ci / p.volume, 1.0)
    active = s.junction_active
    left = xp.where(active, ci[:, s.junction_sender], 1.0)
    right = xp.where(active, ci[:, s.junction_receiver], 1.0)
    dv = xp.where(active, potential[s.junction_sender] - potential[s.junction_receiver], 0.0)
    mu = R * s.temperature * (xp.log(left) - xp.log(right)) + s.valence * F * dv
    flux = selective_flux(
        left,
        right,
        dv,
        s.valence,
        s.temperature,
        s.junction_area,
        s.junction_permeability,
        0.0,
        1.0,
        control.junction * state.junction_gate,
        xp=xp,
    )
    flux, mu = xp.where(active, flux, 0.0), xp.where(active, mu, 0.0)
    return 1e-3 * species_sum(flux * mu, xp=xp)


def _label_cycles(kinds, begin, end, gated, dt, weighted, *, xp):
    """FR-58's option (b): each kind's cycles over the step that declares label_cycles, in the
    kinds' order, at the labelled tail's ends and weight (CycleConversions, ...)."""
    return tuple(
        kind.label_cycles(begin, end, gated, dt, xp=xp, **weighted)
        for kind in kinds
        if kind.label_cycles is not None
    )


def checked_step(state, dt, control, p, active, *, structure=None, labels=None, cycles=False):
    """RK4 for an empty tableau (reference runs); otherwise the declared IMEX step. With `labels`
    (FR-42) the IMEX step also returns its transfers, and with `cycles` (FR-58's option (b),
    static) the kinds' cycles; RK4 refuses them in version 1."""
    if p.imex_explicit.shape[0] == 0:
        if labels is not None:
            raise ConfigError(f"{FR42_REFUSAL}: RK4 refuses labels in version 1")
        if structure is None:
            return rk4_checked_step(rhs, domain_valid, state, dt, control, p, active)
        bound = _bound_checks(structure)
        return rk4_checked_step(bound.rhs, bound.domain_valid, state, dt, control, p, active)
    if labels is not None and cycles:  # FR-58's option (b) (static).
        return imex_step(state, dt, control, p, structure=structure, labels=labels, cycles=True)
    if labels is not None:
        return imex_step(state, dt, control, p, structure=structure, labels=labels)
    return imex_step(state, dt, control, p, structure=structure)


def check_definition(spec, *, structure=None):
    from cells.definitions.surface_pump_v3_spec import control_values

    m = spec.model
    compact = replace(
        spec,
        execution=replace(
            spec.execution,
            capacity=len(m.cells),
            extracellular_capacity=len(m.extracellular),
            membrane_capacity=len(m.membranes),
            edge_capacity=len(m.junctions),
            face_capacity=len(m.faces),
            channel_capacity=len(m.channels),
        ),
    )
    _check_one_way_solver(spec)  # FR-50: ahead of the kinds' refusal, naming its own reason.
    _check_kinds_solver(spec)  # Ahead of the kinds' own checks: under RK4 they are moot.
    if structure is None and getattr(m, "heat_bookings", ()):
        # Seam D: the picks live in the structure, so a caller that ran @3 without one would book
        # the tableau silently; it refuses them instead. The water and replacement families run
        # @3 through compositions whose inner carries the structure, so they book the picks.
        raise ConfigError(
            "Heat bookings are @3's structure's (heat_bookings); this family runs @3 without "
            "one, so it refuses them"
        )
    if structure is None and getattr(m, INITIALLY_EMPTY_KEY, ()):
        raise ConfigError(EMPTY_STRUCTURE_REFUSAL)
    if structure is None and any(
        patch.pump is not None and patch.pump.law == nak_nonnegative.LAW_ID
        for patch in m.membranes
    ):
        raise ConfigError(NONNEGATIVE_PUMP_STRUCTURE_REFUSAL)
    if structure is None and _buffered_held_baths(m):
        raise ConfigError(BUFFERED_BATH_STRUCTURE_REFUSAL)
    if exact_faces(structure):  # D280: the faces' exact booking's scope (version 1).
        if getattr(m, "forms_faces", ()):
            raise ConfigError(
                f"{EXACT_FREE_ENERGY_HEAT} books today's faces' neutral rows; a world with "
                f"{forms_law.LAW_ID} faces books the tableau (version 1)"
            )
        _check_exact_faces(m)
    if empty_rows_declared(structure):  # FR-59's landing 2: closed-domain rows' scope (v1).
        _check_initially_empty(spec, structure)
    if exact_patches(structure):  # FR-59's landing 1: the exact charged booking's scope (v1).
        _check_exact_patches(spec)
    if getattr(m, "forms_faces", ()):  # The forms law's carriage (a one-ended binder, v1).
        problems = forms_law.carriage(m)[1]
        if problems:
            raise ConfigError(problems[0])
    for law in material_term_laws(structure):  # A named kernel that nothing runs bounds nothing.
        if law.material_term != CHANNEL_MATERIAL_TERM:
            raise ConfigError(
                f"Channel law {law.law_id} names the material term {law.material_term}; @3 runs "
                f"one for its channel laws, {CHANNEL_MATERIAL_TERM}, the material slope of their "
                "constant-field flux"
            )
    kinds = _kinds(structure)
    for kind in kinds:  # §7.4 (k): a kind's definition checks, ahead of @3's.
        if kind.check_definition is not None:
            kind.check_definition(spec)
    _check_stage_rows(spec, kinds)
    _check_held_rows(spec, kinds)
    state, p = initial_values(compact, structure=structure)
    if series_junctions(structure) and np.any(getattr(p, "passive_on_junction", False)):
        raise ConfigError(  # FR-30, v1 (D262): the kinds' junction routes are not wired.
            f"A kind's passive route on a {SERIES_GATE_LAW_ID} junction takes its own route "
            "factor through the gates (its residuals per gate), never the ionic conductance; that "
            "route factor is not built (v1, D262)"
        )
    controls = control_values(compact, [c.time for c in compact.experiment.changes])
    control_type = kind_types(structure).Control if structure is not None else Control
    if kinds:
        _check_device_hooks(
            kinds,
            state,
            p,
            control_type(*(v[0] for v in controls)),
            ledgers=structure.kind_ledgers,
            tol=np.asarray(compact.execution.material_balance_atol_fmol),
        )
        _check_routes(spec, structure, kinds, state, p, control_type(*(v[0] for v in controls)))
        # The trace estimate counts every kind value a row holds (the third review's finding 3):
        # an undercount is refused, and an overcount is the safe direction (the lead's ruling).
        estimated = kind_row_values(compact)
        held = sum(
            int(np.size(getattr(state, name))) for kind in kinds for name, _ in kind.state_axes
        )
        if estimated < held:
            raise ConfigError(
                f"The trace estimate counts {estimated} kind state values per row, while the "
                f"bound state holds {held}: it would undercount the trace, so the definition is "
                "refused (a kind's own axis is sized by its view set)"
            )
    from cells.execution.schedule import unique_control_rows

    unique = unique_control_rows(controls, control_type)
    with np.errstate(all="ignore"):
        validator = _HostInitialValidator(state, p, structure=structure)
        for control in unique:
            if not validator.check(control):
                raise ConfigError("Initial resolved channel/junction/pump domain invalid")
        potentials0 = validator.potentials_of(unique[0]) if unique else None
        if empty_rows_declared(structure):  # FR-59 landing 2 (§5.1, §8): dt * L <= 1 at start.
            control0 = unique[0]
            rate = float(
                np.max(
                    empty_row_material_rates(
                        state, control0, p, potentials0, xp=np, structure=structure
                    ),
                    initial=0.0,
                )
            )
            if not np.isfinite(rate) or compact.execution.dt * rate > EXPLICIT_STEP_BOUND:
                raise ConfigError(
                    f"IMEX step dt={compact.execution.dt:g} s exceeds the initially_empty "
                    f"material-rate bound (dt * L = {compact.execution.dt * rate:g} > "
                    f"{EXPLICIT_STEP_BOUND:g})"
                )
    if kinds:  # The moved-rows guard, after the initial domain holds (its rates are defined).
        initial_rates = validator.initial_kind_rates(unique[0]) if unique else None
        _check_moved_rows(
            compact,
            structure,
            kinds,
            state,
            p,
            unique,
            potentials=potentials0,
            initial_rates=initial_rates,
        )
        _check_unheld_cells(compact, structure, kinds, state, p, unique, potentials=potentials0)
        _check_presence(structure, kinds, state, p, unique, potentials=potentials0)
        # Beside a closer, a kind with entities and no presence is the composite's refusal
        # (pump_composite_adapter.kind_lifecycle_errors): a composite's parse checks the inner
        # projection, whose structure declares no closer, so a check here would never fire.


# Verified control-field dependencies of the built-in kinds' stage/domain hooks, checked by
# both qualified kind ID and hook identity against kind_registry.BUILTIN. Any custom, wrapped,
# or unknown kind conservatively falls back to all control fields.
_BUILTIN_OWN_CONTROL_KINDS = frozenset(
    {
        "cells.kind.transporter@1",
        "cells.kind.patch_damage@1",
    }
)
_BUILTIN_NO_CONTROL_KINDS = frozenset(
    {
        "cells.kind.rapid_proton_buffer@1",
        "cells.kind.ph_condition@1",
        "cells.kind.species_condition@1",
    }
)
_BUILTIN_PASSIVE_ROUTES_KIND = "cells.kind.passive_routes@1"
_KIND_CONTROL_HOOKS = ("rates", "readouts", "stage_term", "material_term", "control_domain")


def _kind_control_fields(kind, all_fields):
    """Control field names that ``kind``'s stage/domain hooks can read.

    For verified built-in kinds (matching both qualified kind ID and hook identity on
    ``kind_registry.BUILTIN``), returns the exact subset of control fields read by their hooks.
    Any custom, wrapped, or unknown kind falls back conservatively to ``all_fields``.
    """
    qid = kind_registry.qualified(kind.kind_id)
    if qid not in kind_registry.BUILTIN:
        return all_fields
    builtin = kind_registry.BUILTIN.lookup(qid)
    for hook in _KIND_CONTROL_HOOKS:
        got = getattr(kind, hook)
        if got is not None and got is not getattr(builtin, hook):
            return all_fields
    if qid in _BUILTIN_OWN_CONTROL_KINDS:
        return tuple(kind.control_fields)
    if qid == _BUILTIN_PASSIVE_ROUTES_KIND:
        return ("membrane", "junction", *kind.control_fields)
    if qid in _BUILTIN_NO_CONTROL_KINDS:
        return ()
    return all_fields


class _HostRouter:
    """Host-side routing door for fixed ``(structure, kinds, read, p)`` (FR-79).

    Evaluates each factor source's ``factors(read, p, xp=np)`` once and caches each routed
    control field by its exact IEEE-754 input bytes, preserving the exact left-fold order of
    ``_route``.
    """

    def __init__(self, structure, kinds, read, p):
        self.active = bool(structure is not None and structure.routes)
        self.valid = True
        self._routes_by_field = ()
        self._values = {}
        self._field_cache = {}
        if not self.active:
            return
        by_id = {kind_registry.qualified(kind.kind_id): kind for kind in kinds}
        sources = sorted({kind_id for *_, named in structure.routes for kind_id, _ in named})
        valid = True
        for kind_id in sources:
            factors = by_id[kind_id].factors(read, p, xp=np)
            valid = valid & bool(np.all(np.isfinite(factors) & (factors >= 0) & (factors <= 1)))
            self._values[kind_id] = factors
        self.valid = bool(valid)
        grouped = {}
        for _, name, slot, named in structure.routes:
            grouped.setdefault(name, []).append((slot, named))
        self._routes_by_field = tuple((name, tuple(entries)) for name, entries in grouped.items())

    def route(self, control):
        if not self.active:
            return control
        from cells.execution.schedule import array_signature

        fields = {}
        for name, entries in self._routes_by_field:
            raw = getattr(control, name)
            sig = (name, array_signature(raw))
            routed = self._field_cache.get(sig)
            if routed is None:
                held = np.array(raw, dtype=np.float64, copy=True)
                for slot, named in entries:
                    value = held[slot]
                    for kind_id, position in named:
                        value = value * self._values[kind_id][position]
                    held[slot] = value
                held.setflags(write=False)
                self._field_cache[sig] = held
                routed = held
            fields[name] = routed
        return control._replace(**fields)


class _HostInitialValidator:
    """Host-only exact validator of ``control_domain_valid(state, control, p, p.active, xp=np)``
    across many schedule rows at fixed initial ``(state, p, structure)`` (FR-79).

    Hoists all control-independent evaluations (state domain, stage read, routing factors,
    concentrations, layouts) and caches field, channel, pump, calcium pump, optional membrane
    process, per-kind rates, per-kind control domains, and capacitor solves by exact IEEE-754
    byte signatures of their respective control slices. Never alters any compiled JAX path.
    """

    def __init__(self, state, p, *, structure=None):
        self.state = state
        self.p = p
        self.structure = structure
        self.state_domain_ok = bool(domain_valid(state, p, p.active, xp=np, structure=structure))
        self.kinds = _kinds(structure)
        self.movers = tuple(kind for kind in self.kinds if kind.rates is not None)
        self.domain_kinds = tuple(kind for kind in self.kinds if kind.control_domain is not None)
        self.read = state
        self.read_valid = True
        self.router = None
        self.gated = p
        self._field_cache = {}
        self._pot_cache = {}
        self._jgate_domain_cache = {}
        self._channel_cache = {}
        self._nak_cache = {}
        self._ca_cache = {}
        self._proc_cache = {}
        self._kind_rate_cache = {}
        self._kind_domain_cache = {}
        self._avail_cache = {}
        self._cap_cache = {}
        self._row_cache = {}
        self._kind_fields_cache = {}
        if not self.state_domain_ok:
            return
        if self.kinds:
            read, read_valid = _stage_read(state, p, self.kinds, xp=np)
            self.read = read
            self.read_valid = bool(read_valid)
            self.router = _HostRouter(structure, self.kinds, read, p)
        else:
            self.router = _HostRouter(None, (), state, p)
        self.n = p.active.size
        ci, co = physical_amounts(self.read, p)
        self.ci = np.where(p.active, ci / p.volume, 1.0)
        self.co = np.where(p.outside_active, co / p.extracellular_volume, 1.0)
        self.pumped = host_gated_pumps(p, structure, xp=np)
        self.gated = presence_gated(p, structure, xp=np)
        self.layout = tissue.field_layout(p)
        self.empty_rows = empty_rows_declared(structure)
        self.forms_declared = forms_faces_declared(structure)
        self.has_block = _has_block(p)
        self.shifts = shifts_declared(structure)
        self.gate_shifts = gate_shifts_declared(structure)
        self.series = series_junctions(structure)
        self.check_jgate = (not self.series) and (structure is None or bool(structure.junction_laws))
        self.jparams = kinetic.junction_parameters(p) if self.check_jgate else None
        self.patch = p.channel_membranes
        self.opening = channel_opening(state.channel_gate, p.channel_laws, xp=np, structure=structure)
        self.chan_ci = self.ci[:, p.membrane_cell[self.patch]]
        self.chan_co = self.co[:, p.membrane_outside[self.patch]]
        self.chan_perm = p.channel_permeability * p.channel_relative_permeability
        self.mem_ci = self.ci[:, p.membrane_cell]
        self.mem_co = self.co[:, p.membrane_outside]
        if self.empty_rows:
            self.log_ci = np.log(np.where(self.ci > 0, self.ci, 1.0))
            self.log_co = np.log(np.where(self.co > 0, self.co, 1.0))
            self.log_co_res = np.log(np.where(p.outside_active & p.reservoir, self.co, 1.0))
        else:
            self.log_ci = np.log(self.ci)
            self.log_co = np.log(self.co)
            self.log_co_res = self.log_co
        if self.kinds:
            names = list(Control._fields)
            for kind in self.kinds:
                if kind.control_domain is None:
                    names.extend(kind.control_fields)
            self.avail_fields = tuple(names)
        else:
            self.avail_fields = None

    def _fields_for(self, kind, all_fields):
        key = (kind.kind_id, all_fields)
        fields = self._kind_fields_cache.get(key)
        if fields is None:
            fields = _kind_control_fields(kind, all_fields)
            self._kind_fields_cache[key] = fields
        return fields

    def _field_bundle(self, routed_control, mj_key):
        if mj_key in self._field_cache:
            return self._field_cache[mj_key]
        from cells.execution.schedule import SurfaceControl, array_signature

        state, read, p = self.state, self.read, self.p
        try:
            v = _field_values(
                state,
                read,
                SurfaceControl(routed_control.membrane, routed_control.junction * state.junction_gate),
                p,
                xp=np,
            )
        except np.linalg.LinAlgError:
            self._field_cache[mj_key] = None
            return None
        r = v.rates
        potentials = v.potential_V
        pot_key = array_signature(potentials)
        fb_ok = bool(v.converged)
        for arr in (
            r.membrane_flux_fmol_s,
            r.junction_flux_fmol_s,
            r.face_flux_fmol_s,
            r.membrane_dissipation_pJ_s,
            r.junction_dissipation_pJ_s,
            r.face_dissipation_pJ_s,
        ):
            fb_ok = fb_ok and bool(np.all(np.isfinite(arr)))
        bundle = (v, r, potentials, pot_key, fb_ok)
        self._field_cache[mj_key] = bundle
        return bundle

    def _potential_bundle(self, r, potentials, pot_key):
        if pot_key in self._pot_cache:
            return self._pot_cache[pot_key]
        state, read, p, structure = self.state, self.read, self.p, self.structure
        cv = channel_voltage(r.membrane_voltage_V, p, xp=np)
        readers = gates = None
        if self.shifts:
            readers = reader_voltages(self.ci, self.co, cv, p, xp=np, structure=structure)
            gates = readers.gates if self.gate_shifts else None
        target, tau = channel_kinetics(
            cv, p.channel_laws, xp=np, structure=structure, gate_voltages=gates
        )
        gate_rate = np.where(p.channel_gate_active, (target - state.channel_gate) / tau, 0.0)
        block_res = (
            channel_block(self.ci, self.co, cv, p, xp=np, structure=structure, readers=readers)
            if self.has_block
            else None
        )
        series_rate = None
        if self.series:
            jgate_rate, series_rate = series_junction_rates(
                state, r.junction_voltage_V, p, structure, xp=np
            )
        else:
            jgate_rate = np.where(
                p.junction_active,
                junction_gate_rhs(
                    state.junction_gate, r.junction_voltage_V, p, xp=np, structure=structure
                ),
                0.0,
            )
        forms_res = forms_rates(read, potentials, p, xp=np) if self.forms_declared else None
        mu = R * p.temperature * self.log_co_res + p.valence * F * potentials[self.n :]
        pot_ok = True
        if forms_res is not None:
            pot_ok = pot_ok and bool(forms_res[0].valid)
        if self.shifts:
            pot_ok = pot_ok and bool(readers.valid) and bool(
                channel_domain_valid(cv, target, tau, p, xp=np, gate_voltages=gates)
            )
        else:
            pot_ok = pot_ok and bool(channel_domain_valid(cv, target, tau, p, xp=np))
        if block_res is not None:
            pot_ok = pot_ok and bool(block_res.valid)
        finite_arrays = [gate_rate, jgate_rate]
        if series_rate is not None:
            finite_arrays.append(series_rate)
        if forms_res is not None:
            finite_arrays.append(forms_res[0].flux_fmol_s)
            finite_arrays.append(forms_res[0].dissipation_pJ_s)
        for arr in finite_arrays:
            pot_ok = pot_ok and bool(np.all(np.isfinite(arr)))
        bundle = (cv, block_res, forms_res, mu, pot_ok)
        self._pot_cache[pot_key] = bundle
        return bundle

    def potentials_of(self, control):
        """Return cached ``potential_V`` for ``control`` (evaluated on demand if absent)."""
        from cells.execution.schedule import control_slice_signature

        routed = self.router.route(control) if self.router is not None else control
        mj_key = control_slice_signature(routed, ("membrane", "junction"))
        bundle = self._field_bundle(routed, mj_key)
        return None if bundle is None else bundle[2]

    def initial_kind_rates(self, control0):
        """Cached ``kind.rates`` entries computed on ``(read, potentials0, p)`` when
        ``self.gated is self.p`` (reusable by ``_check_moved_rows`` on the unperturbed state)."""
        if self.gated is not self.p or not self.movers:
            return None
        from cells.execution.schedule import control_slice_signature

        routed0 = self.router.route(control0)
        mj0_key = control_slice_signature(routed0, ("membrane", "junction"))
        bundle0 = self._field_bundle(routed0, mj0_key)
        if bundle0 is None:
            return None
        pot0_key = bundle0[3]
        return {
            (kind_id, ksig): kr
            for (kind_id, pot_key, ksig), (kr, _) in self._kind_rate_cache.items()
            if pot_key == pot0_key
        }

    def check(self, control, *, membrane_process=None, process_key=None):
        if not self.state_domain_ok:
            return False
        if self.kinds and not (self.read_valid and self.router.valid):
            return False
        from cells.execution.schedule import array_signature

        routed_control = self.router.route(control)
        all_fields = routed_control._fields
        sigs = {
            name: array_signature(val)
            for name, val in zip(all_fields, routed_control, strict=True)
        }
        cacheable_row = (membrane_process is None) or (process_key is not None)
        full_key = (
            (tuple(sigs.values()), membrane_process is not None, process_key)
            if cacheable_row
            else None
        )
        if full_key is not None:
            cached_row = self._row_cache.get(full_key)
            if cached_row is not None:
                return cached_row

        def _finish(result):
            if full_key is not None:
                self._row_cache[full_key] = result
            return result

        avail_names = self.avail_fields if self.avail_fields is not None else all_fields
        for name in avail_names:
            akey = (name, sigs[name])
            aok = self._avail_cache.get(akey)
            if aok is None:
                value = getattr(routed_control, name)
                aok = bool(np.all(np.isfinite(value) & (value >= 0) & (value <= 1)))
                self._avail_cache[akey] = aok
            if not aok:
                return _finish(False)
        for kind in self.domain_kinds:
            ksig = tuple(sigs[name] for name in self._fields_for(kind, all_fields))
            dkey = (kind.kind_id, ksig)
            dok = self._kind_domain_cache.get(dkey)
            if dok is None:
                dok = bool(kind.control_domain(routed_control, self.p, xp=np))
                self._kind_domain_cache[dkey] = dok
            if not dok:
                return _finish(False)

        mj_key = (sigs["membrane"], sigs["junction"])
        bundle = self._field_bundle(routed_control, mj_key)
        if bundle is None or not bundle[4]:
            return _finish(False)
        _, r, potentials, pot_key, _ = bundle
        p, structure = self.p, self.structure

        cv, block_res, forms_res, mu, pot_ok = self._potential_bundle(r, potentials, pot_key)
        if not pot_ok:
            return _finish(False)

        if self.series or self.check_jgate:
            jg_key = (pot_key, mj_key[1])
            jg_ok = self._jgate_domain_cache.get(jg_key)
            if jg_ok is None:
                if self.series:
                    jg_ok = bool(
                        series_junction_domain(
                            self.state,
                            r.junction_voltage_V,
                            routed_control.junction,
                            p,
                            structure,
                            xp=np,
                        )
                    )
                else:
                    jg_ok = bool(
                        np.all(
                            junction_gate.domain_valid(
                                self.state.junction_gate,
                                r.junction_voltage_V,
                                self.jparams,
                                routed_control.junction,
                                xp=np,
                            )
                        )
                    )
                self._jgate_domain_cache[jg_key] = jg_ok
            if not jg_ok:
                return _finish(False)

        ch_key = (pot_key, sigs["channel"])
        ch = self._channel_cache.get(ch_key)
        if ch is None:
            channel = selective_flux(
                self.chan_ci,
                self.chan_co,
                cv,
                p.valence,
                p.temperature,
                p.membrane_area[self.patch],
                self.chan_perm,
                0.0,
                p.channel_abundance,
                self.opening * routed_control.channel,
                xp=np,
            )
            channel = np.where(p.channel_active, channel, 0.0)
            if block_res is not None:
                channel = channel * block_res.u
            channel_d = 1e-3 * channel * r.membrane_delta_mu_J_mol[:, self.patch]
            chan_to_mem = channel_to_membrane(channel, p, xp=np)
            chan_heat = channel_heat(channel_d, p, xp=np)
            ch_ok = bool(np.all(np.isfinite(channel)) and np.all(np.isfinite(channel_d)))
            ch = (chan_to_mem, chan_heat, ch_ok)
            self._channel_cache[ch_key] = ch
        chan_to_mem, chan_heat, ch_ok = ch
        if not ch_ok:
            return _finish(False)

        nak_key = (pot_key, sigs["pump"])
        nak = self._nak_cache.get(nak_key)
        if nak is None:
            pr, args = nak_pump_rates(
                self.mem_ci,
                self.mem_co,
                r.membrane_delta_mu_J_mol,
                routed_control,
                self.pumped,
                xp=np,
                structure=structure,
                voltage=r.membrane_voltage_V,
            )
            cycles = np.where(self.pumped.pump_present, pr.cycles_fmol_s, 0.0)
            if self.empty_rows:
                pump_d = np.where(
                    np.isfinite(pr.cycle_free_energy_J_mol),
                    -1e-3 * cycles * pr.cycle_free_energy_J_mol,
                    0.0,
                )
            else:
                pump_d = -1e-3 * cycles * pr.cycle_free_energy_J_mol
            metabolic = -1e-3 * cycles * pr.chemical_drive_J_mol
            nak_ok = True
            if args is not None:
                if uses_nonnegative_nak(structure):
                    nak_ok = bool(np.all(nak_nonnegative.domain_valid(*args, xp=np)))
                else:
                    nak_ok = bool(np.all(pump.domain_valid(*args, xp=np)))
            nak_ok = nak_ok and bool(
                np.all(np.isfinite(cycles))
                and np.all(np.isfinite(pump_d))
                and np.all(np.isfinite(metabolic))
            )
            nak = (cycles, pump_d, metabolic, nak_ok)
            self._nak_cache[nak_key] = nak
        cycles, pump_d, metabolic, nak_ok = nak
        if not nak_ok:
            return _finish(False)

        ca_key = (pot_key, sigs["calcium_pump"])
        ca = self._ca_cache.get(ca_key)
        if ca is None:
            ca_cycles, ca_d, ca_metabolic, _, ca_args = calcium_pump_rates(
                self.mem_ci,
                self.mem_co,
                r.membrane_voltage_V,
                routed_control,
                self.pumped,
                xp=np,
                structure=structure,
            )
            ca_ok = True if ca_args is None else bool(np.all(calcium_atpase.domain_valid(*ca_args, xp=np)))
            ca_ok = ca_ok and bool(
                np.all(np.isfinite(ca_cycles))
                and np.all(np.isfinite(ca_d))
                and np.all(np.isfinite(ca_metabolic))
            )
            ca = (ca_cycles, ca_d, ca_metabolic, ca_ok)
            self._ca_cache[ca_key] = ca
        ca_cycles, ca_d, ca_metabolic, ca_ok = ca
        if not ca_ok:
            return _finish(False)

        proc = None
        if membrane_process is not None:
            if process_key is None:
                proc = membrane_process(
                    self.mem_ci,
                    self.mem_co,
                    p.volume[p.membrane_cell],
                    r.membrane_voltage_V,
                    xp=np,
                )
            else:
                pkey = (pot_key, process_key)
                if pkey in self._proc_cache:
                    proc = self._proc_cache[pkey]
                else:
                    proc = membrane_process(
                        self.mem_ci,
                        self.mem_co,
                        p.volume[p.membrane_cell],
                        r.membrane_voltage_V,
                        xp=np,
                    )
                    self._proc_cache[pkey] = proc
            if not proc.valid:
                return _finish(False)

        kind_rates = []
        for kind in self.movers:
            ksig = tuple(sigs[name] for name in self._fields_for(kind, all_fields))
            kr_key = (kind.kind_id, pot_key, ksig)
            entry = self._kind_rate_cache.get(kr_key)
            if entry is None:
                kr = kind.rates(self.read, potentials, routed_control, self.gated, xp=np)
                kind_registry.refuse_foreign_writes(
                    kind, "rates", kr.derivatives, kind.state_fields, "state"
                )
                kr_ok = bool(kr.valid) and all(
                    bool(np.all(np.isfinite(v))) for v in kr.derivatives.values()
                )
                entry = (kr, kr_ok)
                self._kind_rate_cache[kr_key] = entry
            kr, kr_ok = entry
            if not kr_ok:
                return _finish(False)
            kind_rates.append(kr)

        extra = -p.stoichiometry * cycles - p.calcium_stoichiometry * ca_cycles + chan_to_mem
        if proc is not None:
            extra = extra + proc.flux
        cell = r.cell_rate_fmol_s - scatter(extra, r.cell_rate_fmol_s, (p.membrane_cell,), xp=np)
        out_extra = scatter(extra, r.outside_rate_fmol_s, (p.membrane_outside,), xp=np)
        outside = r.outside_rate_fmol_s + np.where(p.reservoir, 0.0, out_extra)
        supplied = r.reservoir_supply_fmol_s - np.where(p.reservoir, out_extra, 0.0)
        if forms_res is not None:
            forms_inflow = forms_res[1]
            outside = outside + np.where(p.reservoir, 0.0, forms_inflow)
            supplied = supplied - np.where(p.reservoir, forms_inflow, 0.0)
        for kr in kind_rates:
            cell = cell + kr.cell
            outside = outside + np.where(p.reservoir, 0.0, kr.outside)
            supplied = supplied - np.where(p.reservoir, kr.outside, 0.0)
        if self.kinds and not _stage_checks(self.kinds, self.read, cell, outside, self.gated, xp=np):
            return _finish(False)

        total_membrane_d = r.membrane_dissipation_pJ_s + pump_d + ca_d + chan_heat
        if proc is not None:
            total_membrane_d = total_membrane_d + proc.heat
        qdot = CHARGE_PER_FMOL * species_sum(
            p.valence * np.concatenate((cell, outside), axis=1), xp=np
        )
        q_key = array_signature(qdot)
        if q_key not in self._cap_cache:
            try:
                dphi = field._capacitor_solve(qdot, np.zeros_like(qdot), self.layout, xp=np)
            except np.linalg.LinAlgError:
                self._cap_cache[q_key] = None
                return _finish(False)
            dvm = np.where(
                p.membrane_active, dphi[p.membrane_cell] - dphi[self.n + p.membrane_outside], 0.0
            )
            electrode = np.where(
                p.reservoir, field.capacitor_product(self.layout, dphi, xp=np)[self.n :], 0.0
            )
            electrode_work = 1e12 * p.boundary_V * electrode
            self._cap_cache[q_key] = (dphi, dvm, electrode, electrode_work)
        cap = self._cap_cache[q_key]
        if cap is None:
            return _finish(False)
        dphi, dvm, electrode, electrode_work = cap
        chemical = (
            1e-3
            * R
            * p.temperature
            * (
                entity_sum(species_sum(self.log_ci * cell, xp=np), axis=None, xp=np)
                + entity_sum(species_sum(self.log_co * outside, xp=np), axis=None, xp=np)
            )
        )
        capacitor = 1e12 * entity_sum(
            p.membrane_capacitance * r.membrane_voltage_V * dvm, axis=None, xp=np
        )
        reservoir_work = 1e-3 * species_sum(mu * supplied, xp=np)
        dissipation = (
            entity_sum(total_membrane_d, axis=None, xp=np)
            + entity_sum(r.junction_dissipation_pJ_s, axis=None, xp=np)
            + entity_sum(r.face_dissipation_pJ_s, axis=None, xp=np)
        )
        if forms_res is not None:
            dissipation = dissipation + entity_sum(forms_res[0].dissipation_pJ_s, axis=None, xp=np)
        for kr in kind_rates:
            dissipation = dissipation + entity_sum(kr.heat_pJ_s, axis=None, xp=np)
        energy = (
            chemical
            + capacitor
            + dissipation
            - entity_sum(reservoir_work + electrode_work, axis=None, xp=np)
            - entity_sum(metabolic, axis=None, xp=np)
            - entity_sum(ca_metabolic, axis=None, xp=np)
        )
        for kr in kind_rates:
            energy = energy - entity_sum(kr.work_pJ_s, axis=None, xp=np)
        for kr in kind_rates:
            if kr.stored_pJ_s is not None:
                energy = energy + entity_sum(kr.stored_pJ_s, axis=None, xp=np)
        for arr in (
            cell,
            outside,
            supplied,
            electrode,
            reservoir_work,
            electrode_work,
            qdot,
            dphi,
            chemical,
            capacitor,
            dissipation,
            energy,
        ):
            if not np.all(np.isfinite(arr)):
                return _finish(False)
        return _finish(True)


# The moved-rows guard's perturbed state: each stored amount raised by up to this fraction of its
# reference, by a fixed pattern over (species, node), so a rate that moves a row only away from the
# initial concentrations is seen too.
GUARD_PERTURBATION = 0.1


def _perturbed(state, p):
    """The guard's second state: the initial amounts raised by a fixed pattern (all positive)."""

    def pattern(reference):
        s, n = np.indices(np.shape(reference))
        return GUARD_PERTURBATION * (1 + (7 * s + 3 * n) % 10) / 10 * np.asarray(reference)

    return state._replace(
        amount_increment=np.asarray(state.amount_increment) + pattern(p.amount_reference),
        extracellular_amount_increment=np.asarray(state.extracellular_amount_increment)
        + pattern(p.extracellular_amount_reference),
    )


def _check_moved_rows(
    spec, structure, kinds, state, p, controls, *, potentials=None, initial_rates=None
):
    """The operators owner's ruling (CORE_SEAMS §18, amended at f609dd7f; the lead's ruling 3 (a)):
    a kind's rates move only the rows its `moved_rows` declares, since refusal 4 admits a kind by
    them (a source kind, which declares none, moves nothing). Checked on the host at binding, with
    no program change: each kind's rates at the stage read of the initial state and of a perturbed
    state (_perturbed), at every change record's control after the routing door and at the initial
    state's node potentials; a nonzero cell or outside change at a (species, node) its moved_rows
    does not name refuses the definition, naming the kind and the row. Not exhaustive: a rate that
    moves a row only at states neither reaches would pass; a run-time check is the later option."""
    movers = [kind for kind in kinds if kind.rates is not None]
    if not movers or not controls:
        return
    from cells.execution.schedule import control_slice_signature

    declarations, nodes = dict(spec.model.kinds), node_ids(spec)
    species = list(spec.model.species_ids)
    allowed = {}
    for kind in movers:
        mask = np.zeros((len(species), len(nodes)), dtype=bool)
        declaration = declarations[kind_registry.qualified(kind.kind_id)]
        declared = kind.moved_rows(declaration) if kind.moved_rows is not None else ()
        for entry in declared:
            mask[species.index(entry[0]), nodes.index(entry[1])] = True
        allowed[kind.kind_id] = mask
    all_fields = controls[0]._fields
    kind_fields = {kind.kind_id: _kind_control_fields(kind, all_fields) for kind in movers}
    with np.errstate(all="ignore"):
        if potentials is None:
            potentials = readouts(state, controls[0], p, xp=np, structure=structure).field.potential_V
        for x in (state, _perturbed(state, p)):
            read, _ = _stage_read(x, p, kinds, xp=np)
            router = _HostRouter(structure, kinds, read, p)
            seen = {kind.kind_id: set() for kind in movers}
            for control in controls:
                routed = router.route(control)
                for kind in movers:
                    ksig = control_slice_signature(routed, kind_fields[kind.kind_id])
                    if ksig in seen[kind.kind_id]:
                        continue
                    seen[kind.kind_id].add(ksig)
                    if x is state and initial_rates is not None and (kind.kind_id, ksig) in initial_rates:
                        rates = initial_rates[(kind.kind_id, ksig)]
                    else:
                        rates = kind.rates(read, potentials, routed, p, xp=np)
                        kind_registry.refuse_foreign_writes(
                            kind, "rates", rates.derivatives, kind.state_fields, "state"
                        )
                    moved = np.concatenate(
                        (np.asarray(rates.cell), np.asarray(rates.outside)), axis=1
                    )
                    stray = np.argwhere((moved != 0) & ~allowed[kind.kind_id])
                    if len(stray):
                        row, node = stray[0]
                        raise ConfigError(
                            f"Kind {kind.kind_id}'s rates move {species[row]} at "
                            f"{nodes[node]}, which its moved_rows does not declare (refusal 4 "
                            "admits a kind by its moved_rows)"
                        )


def _check_unheld_cells(spec, structure, kinds, state, p, controls, *, potentials=None):
    """The refusal by name of a declared kind that charges a cell with no held patch
    (surface_pump.unheld_cells) other than through the cell's own patches, a route on a junction
    say: charge_rows has no capacitance to hold it to (docs/CALCIUM_STORE_AND_CHANNELS_DESIGN.md
    §8.3; @3's own junctions are explicit_rate_bound's). Checked on the host at binding, with no
    program change, and only in a world that has such a cell: each kind's stage term on held_view,
    at the stage read of the initial state and of a perturbed state (_perturbed), at every change
    record's control after the routing door and at the initial state's node potentials; a nonzero
    value at such a cell refuses the definition, naming the cell and the kind. Not exhaustive: a
    route that opens later meets the stage's infinite row, which refuses the step."""
    unheld = first.unheld_cells(spec.model)
    if not unheld or not controls:
        return
    staged = [kind for kind in kinds if kind.stage_term is not None]
    if not staged:
        return
    from cells.execution.schedule import control_slice_signature

    cells, loose = [c.id for c in spec.model.cells], _loose(p, xp=np)
    closed = presence_gated(p._replace(membrane_active=p.membrane_active & ~loose), structure, xp=np)
    all_fields = controls[0]._fields
    kind_fields = {kind.kind_id: _kind_control_fields(kind, all_fields) for kind in staged}
    with np.errstate(all="ignore"):
        if potentials is None:
            potentials = readouts(state, controls[0], p, xp=np, structure=structure).field.potential_V
        for x in (state, _perturbed(state, p)):
            read, _ = _stage_read(x, p, kinds, xp=np)
            router = _HostRouter(structure, kinds, read, p)
            seen = {kind.kind_id: set() for kind in staged}
            for control in controls:
                routed = router.route(control)
                shut = routed._replace(membrane=np.where(loose, 0.0, routed.membrane))
                for kind in staged:
                    ksig = control_slice_signature(shut, kind_fields[kind.kind_id])
                    if ksig in seen[kind.kind_id]:
                        continue
                    seen[kind.kind_id].add(ksig)
                    term = np.asarray(kind.stage_term(read, potentials, shut, closed, xp=np))
                    for i in np.flatnonzero(term[: len(cells)] != 0):
                        if cells[i] in unheld:
                            what = f"kind {kind.kind_id}, not through its patches"
                            raise ConfigError(first.UNHELD_CELL.format(cell=cells[i], what=what))


def _check_presence(structure, kinds, state, p, controls, *, potentials=None):
    """Q2's contract (CORE_SEAMS §18 at 931b6606): a kind that declares presence fields gives
    exactly zero rates, readouts and stage terms with every entity absent, since the presence gate
    (presence_gated) closes an entity by making it absent. Checked on the host at binding, with no
    program change: each such kind with every presence field false, at the initial state's stage
    read and node potentials and at every change record's control after the routing door; any
    nonzero value (a move, a derivative, a heat, work, stored or patch flux rate, a readout
    column, a stage or material term) refuses the definition, naming the kind and what does not
    vanish."""
    declared = [(kind, kind_registry.presence_fields(kind)) for kind in kinds]
    declared = [(kind, fields) for kind, fields in declared if fields]
    if not declared or not controls:
        return
    from cells.execution.schedule import control_slice_signature

    all_fields = controls[0]._fields
    with np.errstate(all="ignore"):
        if potentials is None:
            potentials = readouts(state, controls[0], p, xp=np, structure=structure).field.potential_V
        for kind, fields in declared:
            names = [name for group in fields.values() for name in group]
            loose = [n for n in names if np.asarray(getattr(p, n)).dtype != np.bool_]
            if loose:  # F's declaration says fill False; the gate ands, so it binds bool masks.
                raise ConfigError(
                    f"Kind {kind.kind_id}'s presence fields {', '.join(loose)} bind "
                    f"{', '.join(str(np.asarray(getattr(p, n)).dtype) for n in loose)} arrays, "
                    "not bool masks (Q2's presence gate ands them)"
                )
            absent = p._replace(
                **{name: np.zeros(np.shape(getattr(p, name)), dtype=bool) for name in names}
            )
            read, _ = _stage_read(state, absent, kinds, xp=np)
            router = _HostRouter(structure, kinds, read, absent)
            kfields = _kind_control_fields(kind, all_fields)
            seen = set()
            found = set()
            for control in controls:
                routed = router.route(control)
                ksig = control_slice_signature(routed, kfields)
                if ksig in seen:
                    continue
                seen.add(ksig)
                values = {}
                if kind.rates is not None:
                    kr = kind.rates(read, potentials, routed, absent, xp=np)
                    values.update(
                        {
                            "rates' cell moves": kr.cell,
                            "rates' outside moves": kr.outside,
                            "rates' heat": kr.heat_pJ_s,
                            "rates' work": kr.work_pJ_s,
                            "rates' patch flux": kr.membrane_flux,
                            "rates' stored rate": kr.stored_pJ_s,
                        }
                    )
                    values.update({f"derivative of {k}": v for k, v in kr.derivatives.items()})
                if kind.readouts is not None:
                    columns = kind.readouts(state, read, potentials, routed, absent, xp=np)
                    values.update({f"readout column {i}": c for i, c in enumerate(columns)})
                for hook in ("stage_term", "material_term"):
                    term = getattr(kind, hook)
                    if term is not None:
                        values[hook] = term(read, potentials, routed, absent, xp=np)
                found |= {
                    what
                    for what, value in values.items()
                    if value is not None and np.any(np.asarray(value) != 0)
                }
            if found:
                raise ConfigError(
                    f"Kind {kind.kind_id} declares presence fields "
                    f"({', '.join(names)}), but with every entity absent its "
                    + ", ".join(sorted(found))
                    + " do not vanish (the presence gate closes an entity by its absence)"
                )


def one_way_owners(model):
    """The owners of a parsed model's one-way records (FR-50): its declared kinds that keep them,
    in canonical order, then @3 itself where one_way_records is declared (phase 2); [] without
    any."""
    declared = kind_registry.declared_kinds(getattr(model, "kinds", ()))
    owners = [kind_id for kind_id, kind, _ in declared if kind.one_way_records]
    return owners + ([MODEL_ID] if one_way_pairs(model) else [])


def _check_one_way_solver(spec):
    """FR-50 (fr50-one-way-records-v1's K5 and E5; erratum 1): a definition whose kinds keep one-way
    records, or that declares @3's own (one_way_records), is refused under RK4, which has no end
    view of a step for the records' rule, as for FR-42's labels. Checked ahead of the kinds' own
    RK4 refusal, so this reason is the one given."""
    if spec.execution.solver != "rk4":
        return
    recording = one_way_owners(spec.model)
    if recording:
        raise ConfigError(
            f"one_way records ({', '.join(recording)}) are refused under RK4: the records' rule "
            "reads each step's two ends, and RK4 has no end view of a step (as for FR-42's "
            "labels); declare an IMEX solver (FR-50, version 1)"
        )


def _check_kinds_solver(spec):
    """Declared kinds need an IMEX solver; under RK4 they are refused, fail-closed (the core's
    review of refusal 4 version 1.1, finding 6; the lead's ruling, 16 November 2026). Every kind
    guard that bounds or books a step belongs to the IMEX step: StepChecks holds B7's term and the
    kinds' bound_rate (kind_rate) for the IMEX solvers only, and the per-stage rule (membrane_rate
    with each kind's stage_term) and the end-of-step bookings (book, §7.5's exact booking) run in
    imex_step only. An RK4 step keeps only its 0.1 ms cap. A design for kinds under RK4 can lift
    this refusal."""
    declared = [kind_id for kind_id, _ in getattr(spec.model, "kinds", ())]
    if declared and spec.execution.solver == "rk4":
        raise ConfigError(
            f"Declared kinds ({', '.join(declared)}) require an IMEX solver: under RK4 none of "
            "the kinds' step guards run (the definition-time bound terms, the per-stage rule, the "
            "end-of-step bookings), so @3 refuses them (fails closed)"
        )


def _check_stage_rows(spec, kinds):
    """§7.4 (k): stage reads compose in hook order, so two that share a row would compose by ID,
    not physically. A kind's stage read declares the rows it reads or rewrites, and two kinds'
    reads on a shared row are refused at binding (until a dependency order exists). A row is
    (species, node ID), or (species, node ID, the read's law ID): the third item is P1's selector
    (CORE_SEAMS §17; the binding owner's ruling (a), 19 November 2026). Rows are shared by their
    (species, node), whatever law each names.

    P1's predictor takes a stage read whole, so two more refusals hold until a world needs them:
    a read whose rows name a law that declares free_amounts on some rows and not on others, and a
    free-amount read beside another kind's read of today's form."""
    if not kinds:
        return
    declarations, claimed, laws = dict(spec.model.kinds), {}, law_registry.active()
    forms = {True: [], False: []}  # P1's form, or today's: the kinds whose reads hold rows.
    for kind in kinds:
        if kind.stage_read is None:
            continue
        if kind.stage_rows is None:
            raise ConfigError(f"Kind {kind.kind_id} has a stage read but declares no stage rows")
        marks = set()
        for row in kind.stage_rows(declarations[kind.kind_id]):
            row = tuple(row)
            if len(row) not in (2, 3):
                raise ConfigError(
                    f"Kind {kind.kind_id}'s stage row {row} is not (species, node ID) or "
                    "(species, node ID, the read's law ID)"
                )
            other = claimed.setdefault(row[:2], kind.kind_id)
            if other != kind.kind_id:
                raise ConfigError(
                    f"Kinds {other} and {kind.kind_id} both read row {row[:2]} at each stage; "
                    "stage reads on a shared row do not commute and are refused"
                )
            marks.add(reads_free_amounts(row, laws))
        if len(marks) > 1:
            raise ConfigError(
                f"Kind {kind.kind_id}'s stage rows name a law that declares free_amounts on some "
                "rows and not on others; P1's predictor takes a stage read whole, so it is refused"
            )
        for mark in marks:
            forms[mark].append(kind.kind_id)
    if forms[True] and forms[False]:
        raise ConfigError(
            f"P1's predictor reads {forms[True][0]}'s stage read at the predicted totals, while "
            f"{forms[False][0]}'s read keeps today's form; the two together are refused until a "
            "world needs them"
        )


def moved_nodes(model):
    """{(species, node ID): (mover, ...)} of every in-step mover of the inner model, from
    moved_rows: each route's two end nodes (a channel's or a pump's, its patch's), and a kind's
    named nodes. A mover is named "<mover kind> <entity>" (a kind's: its kind ID)."""
    ends = {m.id: (m.inside, m.outside) for m in model.membranes}
    ends |= {j.id: (j.sender, j.receiver) for j in model.junctions}
    ends |= {f.id: (f.sender, f.receiver) for f in model.faces}
    ends |= {f.id: (f.sender, f.receiver) for f in getattr(model, "forms_faces", ())}
    ends |= {c.id: ends[c.membrane_id] for c in model.channels}
    out = {}
    for species, movers in moved_rows(model).items():
        for mover, _, entities in movers:
            for entity in entities:
                nodes = ends.get(entity, (entity,)) if mover in INNER_MOVERS else (entity,)
                name = f"{mover} {entity}" if mover in INNER_MOVERS else mover
                for node in nodes:
                    out.setdefault((species, node), []).append(name)
    return {key: tuple(value) for key, value in out.items()}


INNER_MOVERS = ("membrane", "junction", "face", "channel", "pump")


def _check_held_rows(spec, kinds):
    """Gap 8, one writer: a row a kind holds (read at every stage, never moved, such as held fuel)
    is moved by nothing in the inner step, neither a route nor another kind. Operators' writers
    are the composite's admission (species_registry.moved_in_step)."""
    held = [kind for kind in kinds if kind.held_rows is not None]
    if not held:
        return
    declarations, movers = dict(spec.model.kinds), moved_nodes(spec.model)
    for kind in held:
        for species, node in kind.held_rows(declarations[kind.kind_id]):
            writers = movers.get((species, node), ())
            if writers:
                raise ConfigError(
                    f"Kind {kind.kind_id} holds {species} at {node}, which {writers[0]} moves in "
                    "the step; a held row is moved by nothing in the step (one writer)"
                )


PRODUCED_COMPENSATION_KEY = "produced_compensation"
LEDGER_TERM_KEYS = (
    "cell",
    "outside",
    "produced",
    PRODUCED_COMPENSATION_KEY,
    "heat_pJ",
    "work_pJ",
    "stored_pJ",
)


def _check_device_hooks(kinds, state, p, control, *, ledgers=(), tol=None):
    """§7.4 (k): the check-path hooks (stage_read, which domain_valid evaluates, domain,
    control_domain, ledger_terms) trace under jax.numpy with no value branch, so the device's row
    checks include the kinds as the host's do. Each is traced once here, on the definition's
    initial state, and its result's form is checked."""

    def refuse(kind, hook, reason):
        raise ConfigError(f"Kind {kind.kind_id}'s {hook} hook {reason}")

    def traced(kind, hook, function, *args):
        try:
            return jax.eval_shape(function, *args)
        except jax.errors.JAXTypeError as error:
            refuse(kind, hook, f"does not trace on the device (a value branch?): {error}")

    def boolean(kind, hook, value):
        if value.shape != () or value.dtype != np.bool_:
            refuse(kind, hook, f"must return one boolean, not {value.shape} {value.dtype}")

    shapes = dict(
        cell=np.shape(state.amount_increment),
        outside=np.shape(state.extracellular_amount_increment),
        produced=np.shape(state.amount_increment)[:1],
        produced_compensation=np.shape(state.amount_increment)[:1],
    )
    tree = jax.tree.structure(state)
    for kind in kinds:
        if kind.stage_read is not None:  # On the check path too: domain_valid evaluates reads.
            read, ok = traced(kind, "stage_read", partial(kind.stage_read, xp=jnp), state, p)
            if jax.tree.structure(read) != tree:
                refuse(kind, "stage_read", "must return a state of the structure's state type")
            boolean(kind, "stage_read", ok)
        if kind.stage_check is not None:  # On the step path; traced here for an early refusal.
            rates = (state.amount_increment, state.extracellular_amount_increment)
            check = traced(kind, "stage_check", partial(kind.stage_check, xp=jnp), state, *rates, p)
            boolean(kind, "stage_check", check)
        if kind.domain is not None:
            domain = traced(kind, "domain", partial(kind.domain, xp=jnp), state, p)
            boolean(kind, "domain", domain)
        if kind.control_domain is not None:
            hook = partial(kind.control_domain, xp=jnp)
            boolean(kind, "control_domain", traced(kind, "control_domain", hook, control, p))
        own = [ledger for ledger, _ in dict(ledgers).get(kind_registry.qualified(kind.kind_id), ())]
        if own and kind.ledger_terms is None:
            refuse(kind, "ledger_terms", f"is missing, so it values none of its ledgers {own}")
        if kind.ledger_terms is not None:
            terms = traced(kind, "ledger_terms", partial(kind.ledger_terms, xp=jnp), state, p)
            unknown = set(terms) - set(LEDGER_TERM_KEYS) - set(own)
            if unknown:
                refuse(kind, "ledger_terms", f"returns unknown terms {sorted(unknown)}")
            for key, shape in shapes.items():
                if key in terms and tuple(terms[key].shape) != shape:
                    refuse(kind, "ledger_terms", f"returns {key} of shape {terms[key].shape}")
            if PRODUCED_COMPENSATION_KEY in terms and "produced" not in terms:
                refuse(
                    kind,
                    "ledger_terms",
                    f"returns {PRODUCED_COMPENSATION_KEY} without produced",
                )
            missing = [ledger for ledger in own if ledger not in terms]
            if missing:  # E (§7.3): each declared ledger is valued under its own name.
                refuse(kind, "ledger_terms", f"values none of its declared ledgers {missing}")
        if own:  # Its bounds: one per ledger, each broadcasting against its value.
            bound = partial(kind.ledger_bounds, xp=jnp)
            bounds = traced(kind, "ledger_bounds", bound, state, p, tol, 0)
            if not (isinstance(bounds, tuple) and len(bounds) == len(own)):
                refuse(kind, "ledger_bounds", f"must return one bound per ledger ({len(own)})")
            for ledger, limit in zip(own, bounds, strict=True):
                shape = tuple(terms[ledger].shape)
                if np.broadcast_shapes(shape, tuple(limit.shape)) != shape:
                    refuse(kind, "ledger_bounds", f"bounds {ledger} with shape {limit.shape}")


def _check_routes(spec, structure, kinds, state, p, control):
    """§7.4 (n): every source's factors are [len(sources)] numbers on the device (traced once on the
    initial state), every routed slot lies inside its control field, and the feedback hooks of both
    sides have their forms (_check_feedback)."""
    declarations = dict(spec.model.kinds)
    for kind in kinds:
        _check_feedback(
            kind, declarations[kind_registry.qualified(kind.kind_id)], state, p, control
        )
        if kind.factor_sources is None:
            continue
        kind_id = kind_registry.qualified(kind.kind_id)
        count = len(kind.factor_sources(declarations[kind_id]))
        try:
            factors = jax.eval_shape(partial(kind.factors, xp=jnp), state, p)
        except jax.errors.JAXTypeError as error:
            raise ConfigError(f"Kind {kind_id}'s factors hook does not trace: {error}") from error
        if factors.shape != (count,) or not jnp.issubdtype(factors.dtype, jnp.floating):
            raise ConfigError(
                f"Kind {kind_id}'s factors must be {count} floats, not {factors.shape} "
                f"{factors.dtype}"
            )
    for kind_id, name, slot, _ in structure.routes:
        size = np.shape(getattr(control, name))[-1]
        if not 0 <= slot < size:
            raise ConfigError(
                f"Kind {kind_id}'s routed control {name}[{slot}] is outside [0, {size})"
            )


def _check_feedback(kind, declaration, state, p, control):
    """A kind's feedback hooks at the stage (kind_registry.Kind), traced once on the definition's
    initial state: factor_log_slopes gives one float64 per pair of its factor_rows, and routed_flux
    a float64 [species, slot] array for each control field that its routed_controls name. Another
    form is refused by name."""
    kind_id = kind_registry.qualified(kind.kind_id)

    def traced(hook, *args):
        try:
            return jax.eval_shape(partial(getattr(kind, hook), xp=jnp), *args)
        except jax.errors.JAXTypeError as error:
            raise ConfigError(f"Kind {kind_id}'s {hook} hook does not trace: {error}") from error

    def require(what, value, shape):
        if getattr(value, "shape", None) != shape or value.dtype != np.float64:
            found = getattr(value, "shape", type(value).__name__), getattr(value, "dtype", "")
            raise ConfigError(
                f"Kind {kind_id}'s {what} must be float64 {shape}, not {found[1]} {found[0]}"
            )

    reads, _ = _feedback_rows(kind, declaration)
    if reads is not None:
        slopes = traced("factor_log_slopes", state, p)
        require("factor_log_slopes", slopes, (sum(len(rows) for rows in reads),))
    fields = {name for name, *_ in kind.routed_controls(declaration)} if kind.routed_flux else ()
    if fields:
        nodes = p.active.size + p.outside_active.size
        potentials = jax.ShapeDtypeStruct((nodes,), np.float64)
        flux = traced("routed_flux", state, potentials, control, p)
        for name in sorted(fields):
            shape = (state.amount_increment.shape[0], np.shape(getattr(control, name))[-1])
            value = flux.get(name) if isinstance(flux, dict) else None
            require(f"routed_flux of {name}", value, shape)


def _patch_slopes(state, control, p, *, xp, structure, potentials, explicit_only):
    """membrane_rate's slopes at a stage: (F^2/RT; [membrane] sum z^2 P A max(c) of each patch with
    its populations at their actual openings, zeros under explicit_only; FR-51's T_V [channel] (S)
    of the blocked populations, which then replace their openings' terms, or None)."""
    ci, co = physical_amounts(state, p)
    ci = xp.where(p.active, ci / p.volume, 0.0)
    co = xp.where(p.outside_active, co / p.extracellular_volume, 0.0)
    slope, n, patch = F * F / (R * p.temperature), p.active.size, p.channel_membranes
    largest = xp.maximum(ci[:, p.membrane_cell], co[:, p.membrane_outside])
    passive = (
        species_sum(p.valence**2 * p.membrane_permeability * largest, xp=xp) * control.membrane
    )
    open_fraction = xp.where(
        p.channel_active,
        p.channel_abundance
        * channel_opening(state.channel_gate, p.channel_laws, xp=xp, structure=structure),
        0.0,
    )
    channel = species_sum(
        p.valence**2 * p.channel_permeability * p.channel_relative_permeability * largest[:, patch],
        xp=xp,
    ) * (open_fraction * control.channel)
    blocked = None
    if _has_block(p):  # FR-51 (static): each population enters with its T_V (S), not G_max alone.
        if potentials is None:
            raise ValueError("A blocked world's membrane rate needs the stage's potentials")
        patch_voltage = xp.where(
            p.membrane_active, potentials[p.membrane_cell] - potentials[n + p.membrane_outside], 0.0
        )
        block_ci, block_co = ci, co
        kinds = _kinds(structure)
        if kinds and shifts_declared(structure):  # FR-64 (static): the block reads the read.
            read, _ = _stage_read(state, p, kinds, xp=xp)
            block_ci, block_co = physical_amounts(read, p)
            block_ci = xp.where(p.active, block_ci / p.volume, 0.0)
            block_co = xp.where(p.outside_active, block_co / p.extracellular_volume, 0.0)
        blocked = channel_block_terms(
            state.channel_gate,
            block_ci,
            block_co,
            channel_voltage(patch_voltage, p, xp=xp),
            control.channel,
            p,
            xp=xp,
            structure=structure,
        ).voltage_term_S
        channel = xp.zeros_like(channel)
    membrane = xp.where(p.membrane_active, passive * p.membrane_area, 0.0)
    membrane += scatter(channel * p.membrane_area[patch], membrane, (patch,), xp=xp)
    if explicit_only:  # N2 (static): the patches' and channels' slopes are implicit.
        membrane = xp.zeros_like(membrane)
    return slope, membrane, blocked


def membrane_rate(
    state, control, p, *, xp=jnp, structure=None, potentials=None, explicit_only=False
):
    """Gershgorin rate (1/s) of membrane charge relaxation at a stage's actual openings.

    @1's membrane term, max_i sum_m G_m / C_i, with each population's open
    constant-field slope conductance F^2/RT sum z^2 P r a o v A max(c) added to
    its patch (o its opening, v its availability). max(c) bounds the
    constant-field slope, so this bounds the explicit channel stiffness.
    Quasi-steady gating slopes are not included; the step studies measure them.
    A channel population that the routing door factors (B1, docs/CORE_SEAMS_DESIGN.md §4.3) enters
    at its held availability: its factors are at most 1, so the held value bounds the routed one
    (conservative), and the door's order here stays the kinds' (after this term).
    explicit_only (N2, D235): the patches' and channels' terms are left out, since their slopes
    sit in the operator; the declared kinds' terms remain, and without kinds the rate is 0.
    Beside a floating node (surface_pump.floating_nodes) the rate is the largest of charge_rows,
    explicit_rate_bound's rows at the stage, with its limits. The choice is static: the structure's
    floating_nodes, or with no structure a NumPy caller's layout (the engine's compiled callers
    have a structure, registry.get_model's; one without keeps the sums below). Every other world
    keeps the sums below, with a limit of their own: a cell's sum still counts a patch that a
    closer has closed, and one that faces a node which floats only while a closer holds its faces
    closed.
    """
    if _beside_floating(structure, p, xp=xp):  # Static.
        rows = charge_rows(
            state,
            control,
            p,
            xp=xp,
            structure=structure,
            potentials=potentials,
            explicit_only=explicit_only,
        )
        return xp.maximum(xp.max(rows.cell), xp.max(rows.patch))
    slope, membrane, blocked = _patch_slopes(
        state,
        control,
        p,
        xp=xp,
        structure=structure,
        potentials=potentials,
        explicit_only=explicit_only,
    )
    n, patch = p.active.size, p.channel_membranes
    total = slope * scatter(membrane, xp.zeros(n), (p.membrane_cell,), xp=xp)
    if blocked is not None:  # FR-51: the blocked populations' T_V at their cells.
        total = total + scatter(blocked, xp.zeros(n), (p.membrane_cell[patch],), xp=xp)
    capacitance = scatter(p.membrane_capacitance, xp.zeros(n), (p.membrane_cell,), xp=xp)
    kinds = _kinds(structure)
    if not kinds:  # Today's rate: the cells' rows.
        return xp.max(xp.where(p.active, total / xp.where(p.active, capacitance, 1.0), 0.0))
    # Gap 5 with kinds: each kind's conductance at the stage, per node (cells, then outside
    # nodes), at the read amounts and the stage's potentials; and the free outside nodes' rows
    # too (a face-free compartment's small capacitance), with @3's own patch terms there.
    read, _ = _stage_read(state, p, kinds, xp=xp)
    control, _ = _route(structure, kinds, read, control, p, xp=xp)  # §7.4 (n); its validity is
    nodes = xp.zeros(n + p.outside_active.size)  # the stage's (explicit_rates, readouts).
    gated = presence_gated(p, structure, xp=xp)  # Q2 (static).
    for kind in kinds:
        if kind.stage_term is not None:
            nodes = nodes + kind.stage_term(read, potentials, control, gated, xp=xp)
    total = total + nodes[:n]
    cells = xp.max(xp.where(p.active, total / xp.where(p.active, capacitance, 1.0), 0.0))
    o = p.outside_active.size
    node_total = slope * scatter(membrane, xp.zeros(o), (p.membrane_outside,), xp=xp) + nodes[n:]
    if blocked is not None:  # FR-51: and at their outside nodes.
        node_total = node_total + scatter(blocked, xp.zeros(o), (p.membrane_outside[patch],), xp=xp)
    patches = xp.where(p.membrane_active, p.membrane_capacitance, 0.0)
    node_capacitance = scatter(patches, xp.zeros(o), (p.membrane_outside,), xp=xp)
    free = free_outside_nodes(p, xp=xp, without_fixed=True) & (node_capacitance > 0)
    outside = xp.max(xp.where(free, node_total / xp.where(free, node_capacitance, 1.0), 0.0))
    return xp.maximum(cells, outside)


class ChargeRows(NamedTuple):
    """The charge rule's rows (1/s) beside a floating node (charge_rows)."""

    cell: object  # [cell], each over the cell's held patches
    patch: object  # [membrane], one per loose patch; 0 elsewhere


def _beside_floating(structure, p, *, xp):
    """Static: whether membrane_rate takes charge_rows. The structure says so; with none, a NumPy
    caller's layout does (a compiled caller's is traced, so it is never read)."""
    if structure is not None:
        return structure.floating_nodes
    return xp is np and bool(np.any(_loose(p, xp=np)))


def _loose(p, *, xp):
    """[membrane] the loose patches: active, with a floating outside node (free_outside_nodes)."""
    return p.membrane_active & free_outside_nodes(p, xp=xp)[p.membrane_outside]


def held_view(control, p, loose, structure, *, xp=jnp):
    """(control, layout) on which the charge rule reads the kinds' part of a cell's row: the loose
    patches ([membrane], bool) closed, in every way the kind contract closes a patch. The layout
    holds them inactive (and, where a closer is declared, their entities absent: presence_gated),
    and the control's membrane availability is 0 there."""
    shut = control._replace(membrane=xp.where(loose, 0.0, control.membrane))
    closed = p._replace(membrane_active=p.membrane_active & ~loose)
    return shut, presence_gated(closed, structure, xp=xp)


def charge_rows(state, control, p, *, xp=jnp, structure=None, potentials=None, explicit_only=False):
    """The charge rule's rows at a stage (ChargeRows), beside a floating node
    (docs/CALCIUM_STORE_AND_CHANNELS_DESIGN.md §8.3; surface_pump.explicit_rate_bound's, with
    membrane_rate's openings, blocks and arguments):
    - a cell's: the slopes of its held patches and its kinds' there, a junction-hosted one's
      included, over the capacitance of its held patches;
    - a loose patch's (one that faces a floating node): its own slopes and the kinds' at its
      outside node, over its own capacitance. Where one patch faces the node that is the node's
      row; where several do, each takes all the kinds' slopes there, at least its own.
    The kinds' stage terms (S, per node) are read twice: as they are, for the loose patches' rows,
    and on held_view for the cells', since a loose patch's slope relaxes a voltage of its own. A
    kind that ignored the closure would count at the cell too, on the safe side. A cell charged
    with no held patch behind it has an infinite row, so the step is refused."""
    slope, membrane, blocked = _patch_slopes(
        state,
        control,
        p,
        xp=xp,
        structure=structure,
        potentials=potentials,
        explicit_only=explicit_only,
    )
    n, loose = p.active.size, _loose(p, xp=xp)
    held = p.membrane_active & ~loose
    own = slope * membrane
    if blocked is not None:  # FR-51: the blocked populations' T_V at their patches.
        own = own + scatter(blocked, xp.zeros_like(own), (p.channel_membranes,), xp=xp)
    cells = scatter(xp.where(held, own, 0.0), xp.zeros(n), (p.membrane_cell,), xp=xp)
    at_nodes = xp.zeros(p.outside_active.size)
    kinds = _kinds(structure)
    if kinds:  # Gap 5: each kind's conductance at the stage's read and potentials.
        read, _ = _stage_read(state, p, kinds, xp=xp)
        control, _ = _route(structure, kinds, read, control, p, xp=xp)  # Validity: the stage's.
        gated = presence_gated(p, structure, xp=xp)  # Q2 (static).
        shut, closed = held_view(control, p, loose, structure, xp=xp)
        for kind in kinds:
            if kind.stage_term is not None:
                at_nodes = at_nodes + kind.stage_term(read, potentials, control, gated, xp=xp)[n:]
                cells = cells + kind.stage_term(read, potentials, shut, closed, xp=xp)[:n]
    capacitance = xp.where(held, p.membrane_capacitance, 0.0)
    behind = scatter(capacitance, xp.zeros(n), (p.membrane_cell,), xp=xp)
    rows = xp.where(loose, own + at_nodes[p.membrane_outside], 0.0)
    return ChargeRows(
        cell=first.relaxation_rows(xp.where(p.active, cells, 0.0), behind, xp=xp),
        patch=first.relaxation_rows(rows, xp.where(loose, p.membrane_capacitance, 0.0), xp=xp),
    )


def empty_row_material_rates(state, control, p, potentials, *, xp=jnp, structure=None):
    """FR-59 landing 2 (§5.1): material relaxation rates (1/s) per node [cells, then outside nodes]
    at declared initially_empty rows, from the declared movers' own slopes at the stage:
    constant-field A P m B(+-x) / V for membrane routes and channel populations, and
    |nu_r dJ/dc_r| / V for the closed-domain Na/K cycle. Zero on every non-listed row."""
    n = p.active.size
    ci, co = physical_amounts(state, p)
    ci = xp.where(p.active, ci / p.volume, 1.0)
    co = xp.where(p.outside_active, co / p.extracellular_volume, 1.0)
    if potentials is None:
        return xp.concatenate(
            (
                xp.where(xp.any(p.empty_cell_rows, axis=0), xp.inf, 0.0),
                xp.where(xp.any(p.empty_outside_rows, axis=0), xp.inf, 0.0),
            )
        )
    v_cell = xp.where(p.active, p.volume, 1.0)
    v_out = xp.where(p.outside_active, p.extracellular_volume, 1.0)
    patch_voltage = xp.where(
        p.membrane_active, potentials[p.membrane_cell] - potentials[n + p.membrane_outside], 0.0
    )
    m_cell, m_out = material_law.material_slope_per_s(
        patch_voltage,
        p.valence,
        p.temperature,
        p.membrane_area,
        p.membrane_permeability,
        xp.where(p.membrane_active, control.membrane, 0.0),
        v_cell[p.membrane_cell],
        v_out[p.membrane_outside],
        xp=xp,
    )
    cell_rows = scatter(m_cell, xp.zeros_like(ci), (p.membrane_cell,), xp=xp)
    out_rows = scatter(m_out, xp.zeros_like(co), (p.membrane_outside,), xp=xp)
    c_patch = p.channel_membranes
    c_cell, c_out = p.membrane_cell[c_patch], p.membrane_outside[c_patch]
    opening = channel_opening(state.channel_gate, p.channel_laws, xp=xp, structure=structure)
    avail = xp.where(p.channel_active, opening * control.channel * p.channel_abundance, 0.0)
    cv = channel_voltage(patch_voltage, p, xp=xp)
    if _has_block(p):
        avail = avail * channel_block(ci, co, cv, p, xp=xp, structure=structure).u
    c_to_cell, c_to_out = material_law.material_slope_per_s(
        cv,
        p.valence,
        p.temperature,
        p.membrane_area[c_patch],
        p.channel_permeability * p.channel_relative_permeability,
        avail,
        v_cell[c_cell],
        v_out[c_out],
        xp=xp,
    )
    if material_term_laws(structure):  # Already counted by channel_material_rates.
        own = material_term_slots(p, structure, xp=xp)
        c_to_cell = xp.where(own, 0.0, c_to_cell)
        c_to_out = xp.where(own, 0.0, c_to_out)
    cell_rows = cell_rows + scatter(c_to_cell, xp.zeros_like(ci), (c_cell,), xp=xp)
    out_rows = out_rows + scatter(c_to_out, xp.zeros_like(co), (c_out,), xp=xp)
    if uses_nonnegative_nak(structure):
        pumped = host_gated_pumps(p, structure, xp=xp)
        present = pumped.pump_present
        p_cell, p_out = p.membrane_cell, p.membrane_outside
        na_i = xp.where(present, ci[pumped.pump_sodium_species, p_cell], 1.0)
        na_o = xp.where(present, co[pumped.pump_sodium_species, p_out], 1.0)
        k_i = xp.where(present, ci[pumped.pump_potassium_species, p_cell], 1.0)
        k_o = xp.where(present, co[pumped.pump_potassium_species, p_out], 1.0)
        slopes = nak_nonnegative.material_slopes(
            na_i,
            na_o,
            k_i,
            k_o,
            xp.where(present, patch_voltage, 0.0),
            xp.where(present, p.temperature, 298.15),
            pumps.pump_parameters(pumped),
            xp.where(present, control.pump, 0.0),
            xp=xp,
        )
        cell_rows = cell_rows + scatter(
            xp.where(present, slopes.na_inside_pL_s / v_cell[p_cell], 0.0),
            xp.zeros_like(ci),
            (pumped.pump_sodium_species, p_cell),
            xp=xp,
        )
        cell_rows = cell_rows + scatter(
            xp.where(present, slopes.k_inside_pL_s / v_cell[p_cell], 0.0),
            xp.zeros_like(ci),
            (pumped.pump_potassium_species, p_cell),
            xp=xp,
        )
        out_rows = out_rows + scatter(
            xp.where(present, slopes.na_outside_pL_s / v_out[p_out], 0.0),
            xp.zeros_like(co),
            (pumped.pump_sodium_species, p_out),
            xp=xp,
        )
        out_rows = out_rows + scatter(
            xp.where(present, slopes.k_outside_pL_s / v_out[p_out], 0.0),
            xp.zeros_like(co),
            (pumped.pump_potassium_species, p_out),
            xp=xp,
        )
    cell_rows = xp.where(p.empty_cell_rows, cell_rows, 0.0)
    out_rows = xp.where(p.empty_outside_rows, out_rows, 0.0)
    return xp.concatenate((xp.max(cell_rows, axis=0), xp.max(out_rows, axis=0)))


def material_rate(state, control, p, *, xp=jnp, structure=None, potentials=None):
    """The material relaxation rate (1/s) at a stage, or None where nothing declares a part of it
    (static, so no program changes there). Its parts, each per node (cells, then outside nodes), add
    per node, and the rate is the largest over cells and outside nodes that are not held baths (a
    held row does not relax). The step holds dt x rate <= EXPLICIT_STEP_BOUND at every explicit
    stage, as membrane_rate's charge rule. The rule of each part: a mode's own rate goes to every
    row the mode moves, at both ends, held baths left out; the modes add per row; a node's rate is
    its largest row. The parts:
    - the blocked populations' (FR-51, block_material_rates), at their own ends and the held
      availability;
    - each declared kind's material_term, at the stage's read amounts and potentials, after the
      routing door (D4, the FR-4/FR-5 note's §17);
    - the channel populations' whose law declares its material term (channel_material_rates), and
      the loops that routed slots close on their own gates (loop_material_rates), at the same read
      and control (docs/CALCIUM_STORE_AND_CHANNELS_DESIGN.md §5.3, §6.5 and §8.2);
    - the initially_empty rows' movers' slopes (FR-59 landing 2, empty_row_material_rates)."""
    kinds = _kinds(structure)
    sloped = [kind for kind in kinds if kind.material_term is not None]
    blocked = _has_block(p)  # FR-51 (static).
    channels, loops = bool(material_term_laws(structure)), loops_declared(structure)  # Static.
    empty = empty_rows_declared(structure)  # FR-59 landing 2 (static).
    if not (sloped or blocked or channels or loops or empty):
        return None
    n = p.active.size
    nodes = xp.zeros(n + p.outside_active.size)
    if blocked:  # FR-51: the blocked populations' T_c at their two ends, at the held availability.
        nodes = nodes + block_material_rates(
            state, p, potentials, xp=xp, structure=structure, control=control
        )
    if sloped or channels or loops:
        read, _ = _stage_read(state, p, kinds, xp=xp)
        control, _ = _route(structure, kinds, read, control, p, xp=xp)  # Validity: the stage's.
        gated = presence_gated(p, structure, xp=xp)  # Q2 (static).
        for kind in sloped:
            nodes = nodes + kind.material_term(read, potentials, control, gated, xp=xp)
    if channels:
        nodes = nodes + channel_material_rates(
            state, read, potentials, control, p, xp=xp, structure=structure
        )
    if loops:
        nodes = nodes + loop_material_rates(
            state, read, potentials, control, gated, xp=xp, structure=structure, kinds=kinds
        )
    if empty:
        nodes = nodes + empty_row_material_rates(
            state, control, p, potentials, xp=xp, structure=structure
        )
    cells = xp.max(xp.where(p.active, nodes[:n], 0.0), initial=0.0)
    moving = p.outside_active & ~p.reservoir
    return xp.maximum(cells, xp.max(xp.where(moving, nodes[n:], 0.0), initial=0.0))


def free_outside_nodes(p, *, xp=jnp, without_fixed=False):
    """[outside] the floating outside nodes of a layout, or of a composite's view of it
    (surface_pump.floating_nodes by activity masks): active, not a held bath, not the gauge and
    named by no active face, so that their patches relax their charge explicitly. A capacitor
    component's representative, which the field layout holds fixed for its capacitor solve, is one
    where no face names it. without_fixed (static) leaves out the field layout's fixed nodes too:
    the expression of a world that declares no floating node, kept in its order of operations, so
    that the world's program is unchanged (membrane_rate)."""
    o, n = p.outside_active.size, p.active.size
    zero = xp.zeros(o)
    faced = xp.where(p.face_active, 1.0, 0.0)
    named = scatter(faced, zero, (p.face_sender,), xp=xp) + scatter(
        faced, zero, (p.face_receiver,), xp=xp
    )
    if _has_forms(p):  # A forms face's ends are faced too: its electromigration is implicit.
        forms = xp.where(p.forms_face_active, 1.0, 0.0)
        named = named + scatter(forms, zero, (p.forms_face_sender,), xp=xp)
        named = named + scatter(forms, zero, (p.forms_face_receiver,), xp=xp)
    if without_fixed:
        fixed = p.field_fixed[n:] if hasattr(p, "field_fixed") else xp.zeros(o, dtype=bool)
        return p.outside_active & ~p.reservoir & (named == 0) & ~p.field_gauge_mask & ~fixed
    return p.outside_active & ~p.reservoir & (named == 0) & ~p.field_gauge_mask


def patch_node_conductance(slope, p, *, xp=jnp):
    """[cells, then outside nodes] a per-patch conductance [membrane] (S) at both of each active
    patch's ends: the form a kind's stage_term returns (gap 5)."""
    n, o = p.active.size, p.outside_active.size
    slope = xp.where(p.membrane_active, slope, 0.0)
    zero = xp.zeros(n + o)
    inside = scatter(slope, zero, (p.membrane_cell,), xp=xp)
    return inside + scatter(slope, zero, (n + p.membrane_outside,), xp=xp)


# ------------------------------------------------------------------ the host table (seam A's)
# docs/CORE_SEAMS_DESIGN.md §2 and §3. A host is an entity with two ends, each resolved at binding
# to a node index (cells, then outside nodes). The core gives one table per structure: each host's
# kind, its end-a node, its end-b node and its activity. Kinds read their ends through it, never
# through a host's own fields, so a population sits on any host by its index.
# - Layout data, not structure: the table is read from the layout, so a world of the same shapes
#   with another topology reuses the executable (P5).
# - No field of its own: it is read from the hosts' own layout fields (membrane_cell,
#   membrane_outside, membrane_active; junction_sender, junction_receiver, junction_active). So a
#   world that does not read it keeps its programs and bindings (A4). Under a composite it reads
#   the adapter's view, so a patch or junction that a closer closes reads inactive there.
# - The index space: the membrane slots (patches) first, then the edge slots (junctions), padded
#   slots included and inactive. A patch's end a is its cell and its end b its outside node; a
#   junction's end a is its sender and its end b its receiver.
# - The voltage rule: phi(a) - phi(b) for a patch and for a junction, @3's membrane and junction
#   voltages (numerics/surface_transport.transport). A route between two pools joins later as a
#   host kind of its own, whose rule is zero, with no change to the kinds that read the table.
HOST_KINDS = ("patch", "junction")  # In table order.


class HostTable(NamedTuple):
    """The host table of a layout (or of a composite's view), each field [host]."""

    kind: object  # int64, an index of HOST_KINDS
    end_a: object  # int64, a node index (cells, then outside nodes)
    end_b: object  # int64, a node index
    active: object  # bool: an inactive host (padding, or closed at the view) moves nothing


class Host(NamedTuple):
    """One declared host, resolved on the host side: its ID, kind, index and end nodes' IDs."""

    id: str
    kind: str  # One of HOST_KINDS.
    index: int  # Its row of the host table of this spec's layout (it depends on the capacities).
    end_a: str  # A patch's cell, a junction's sender.
    end_b: str  # A patch's outside node, a junction's receiver.


def host_table(p, *, xp=jnp):
    """The host table of a layout p (or a composite's view of it): HostTable, each field [host]."""
    n, m, e = p.active.size, p.membrane_active.size, p.junction_active.size
    return HostTable(
        kind=xp.concatenate(
            (xp.zeros(m, dtype=np.int64), xp.full(e, HOST_KINDS.index("junction"), dtype=np.int64))
        ),
        end_a=xp.concatenate((p.membrane_cell, p.junction_sender)),
        end_b=xp.concatenate((n + p.membrane_outside, p.junction_receiver)),
        active=xp.concatenate((p.membrane_active, p.junction_active)),
    )


def host_ends(values, hosts, p, *, xp=jnp):
    """(at end a, at end b), each [..., len(hosts)]: a node quantity values [..., node] (cells,
    then outside nodes, such as node_concentrations) read at the two ends of each listed host.
    hosts: host indices, layout data (a population's host, say)."""
    table = host_table(p, xp=xp)
    return values[..., table.end_a[hosts]], values[..., table.end_b[hosts]]


def host_voltage(potentials, p, *, xp=jnp):
    """[host] each host's voltage by its kind's rule (V), from node potentials [cells, then outside
    nodes]: phi(end a) - phi(end b) for a patch and for a junction; 0 at an inactive host."""
    table = host_table(p, xp=xp)
    return xp.where(table.active, potentials[table.end_a] - potentials[table.end_b], 0.0)


def host_scatter(at_a, at_b, hosts, p, *, xp=jnp):
    """(cell [..., cell], outside [..., outside node]): per-entity node changes summed into the
    nodes at its host's ends, at_a at end a and at_b at end b (each [..., len(hosts)]), in a kind's
    rates form (KindRates.cell, KindRates.outside). An entity on an inactive host adds nothing.
    A transfer f from end a to end b is at_a = -f, at_b = +f."""
    table = host_table(p, xp=xp)
    n, o = p.active.size, p.outside_active.size
    active = table.active[hosts]
    zero = xp.zeros((*at_a.shape[:-1], n + o), dtype=at_a.dtype)
    nodes = scatter(xp.where(active, at_a, 0.0), zero, (table.end_a[hosts],), xp=xp)
    nodes = nodes + scatter(xp.where(active, at_b, 0.0), zero, (table.end_b[hosts],), xp=xp)
    return nodes[..., :n], nodes[..., n:]


def host_node_conductance(slope, hosts, p, *, xp=jnp):
    """[cells, then outside nodes] a per-entity conductance (S) at both ends of its host, for a
    kind's stage_term (gap 5): patch_node_conductance for entities on any host. An entity on an
    inactive host adds nothing."""
    table = host_table(p, xp=xp)
    n, o = p.active.size, p.outside_active.size
    slope = xp.where(table.active[hosts], slope, 0.0)
    zero = xp.zeros(n + o)
    return scatter(slope, zero, (table.end_a[hosts],), xp=xp) + scatter(
        slope, zero, (table.end_b[hosts],), xp=xp
    )


def node_concentrations(state, p, *, xp=jnp):
    """[species, node] every node's concentrations (mM) at `state` (a stage's read state, say),
    cells then outside nodes, as the rates read them; padded nodes read 1."""
    ci, co = physical_amounts(state, p)
    return xp.concatenate(
        (
            xp.where(p.active, ci / p.volume, 1.0),
            xp.where(p.outside_active, co / p.extracellular_volume, 1.0),
        ),
        axis=1,
    )


def node_ids(spec):
    """The node index space's IDs, cells then outside nodes, each padded slot None."""
    m, x = spec.model, spec.execution
    cells = [c.id for c in m.cells] + [None] * (x.capacity - len(m.cells))
    outside = [o.id for o in m.extracellular]
    return cells + outside + [None] * (x.extracellular_capacity - len(outside))


def host_ids(spec):
    """The host table's IDs in host order: the membrane slots' patches, then the edge slots'
    junctions, each padded slot None."""
    m, x = spec.model, spec.execution
    patches = [p.id for p in m.membranes] + [None] * (x.membrane_capacity - len(m.membranes))
    junctions = [j.id for j in m.junctions] + [None] * (x.edge_capacity - len(m.junctions))
    return patches + junctions


def declared_hosts(spec):
    """{host ID: Host} of every declared patch and junction, on the host side.

    A row belongs to one spec's layout: a junction's is membrane_capacity + its position, so it
    follows the execution's capacities. A kind resolves its hosts' rows in `initial(spec, ...)`,
    whose spec is the one its layout is built for, and never keeps a row in its declaration:
    `parse` sees the definition's capacities, while check_definition binds a compact copy."""
    m, offset = spec.model, spec.execution.membrane_capacity
    out = {p.id: Host(p.id, "patch", i, p.inside, p.outside) for i, p in enumerate(m.membranes)}
    for i, j in enumerate(m.junctions):
        out[j.id] = Host(j.id, "junction", offset + i, j.sender, j.receiver)
    return out


def host_index(spec, host_id):
    """The host-table row of a declared patch or junction in this spec's layout (declared_hosts:
    resolve it in a kind's `initial`); ConfigError for any other ID."""
    host = declared_hosts(spec).get(host_id)
    if host is None:
        raise ConfigError(f"{host_id!r} is not a declared host (a membrane patch or a junction)")
    return host.index


def check_steps(spec, steps, controls):
    """@2's step checks on this definition's own event grid (channel events included).

    Observations must lie on accepted boundaries of the full grid; the junction,
    explicit-rate and calcium bounds depend only on the channel-free part. RK4
    also keeps the channel family's qualified step bounds. IMEX channel
    stiffness depends on the openings, so each IMEX step refuses itself when
    dt * membrane_rate exceeds the explicit bound at a stage. The checks of one
    chunk of steps (StepChecks); they read no controls.
    """
    bind_step_checks(spec)(steps)


def implicit_conductance_rate_bound(spec):
    """N2's definition-time explicit-rate bound (1/s, D235): surface_pump.explicit_rate_bound's
    terms for what stays explicit when the patches' and junctions' slopes sit in the operator.
    - The face-diffusion term stays as it is.
    - The membrane and junction charge terms, and the face-free node's (B7), leave: those charge
      modes are implicit.
    - Every species' material relaxation through patches and junctions stays explicit, since the
      remainder J - W dv carries the concentrations: neutral_material_rate's form, taken over
      every species, each patch's side weighted by its constant-field factor (B(-x) on the cell's,
      B(x) on the outside's, x = z F V/RT at the declared patch voltage). Junctions join cells
      near one potential and take the neutral factor 1. For a charged species this term is
      smaller than its charge term by about F^2 c V/(RT C) (about 10^4 in a cell)."""
    from cells.laws.electrochemistry import bernoulli

    _, p = kinetic.initial_values(spec)
    volume = np.where(p.outside_active & ~p.reservoir, p.extracellular_volume * 1e-15, np.inf)
    zero = np.zeros((len(p.valence), p.outside_active.size))
    rows = scatter(p.face_factor, zero, (p.face_sender,), xp=np)
    rows += scatter(p.face_factor, zero, (p.face_receiver,), xp=np)
    face = 2 * np.max(rows / volume, initial=0.0)
    species = np.asarray(p.valence).reshape(-1).size
    cell_volume = np.where(p.active, p.volume * 1e-15, np.inf)
    x = (
        np.asarray(p.valence).reshape(-1, 1)
        * F
        * np.where(p.membrane_active, p.initial_membrane_voltage_V, 0.0)
        / (R * p.temperature)
    )
    pm = p.membrane_permeability * np.where(p.membrane_active, p.membrane_area, 0.0)
    pj = p.junction_permeability * np.where(p.junction_active, p.junction_area, 0.0)
    cells = scatter(pm * bernoulli(-x, xp=np), np.zeros((species, p.active.size)),
                    (p.membrane_cell,), xp=np)  # fmt: skip
    cells += scatter(pj, np.zeros((species, p.active.size)), (p.junction_sender,), xp=np)
    cells += scatter(pj, np.zeros((species, p.active.size)), (p.junction_receiver,), xp=np)
    outside = scatter(pm * bernoulli(x, xp=np), np.zeros((species, p.outside_active.size)),
                      (p.membrane_outside,), xp=np)  # fmt: skip
    material = 2 * float(
        np.max(np.concatenate((cells / cell_volume, outside / volume), axis=1), initial=0.0)
    )
    return max(face, material)


def forms_rate_bound(spec):
    """The forms faces' explicit diffusion bound (1/s), the face term of
    surface_pump.explicit_rate_bound with the forms faces: 2 max over rows and finite outside nodes
    of the D A / (L V) of every face that moves the row there, today's and the forms faces'. A
    binder's forms move at its row's diffusivity (one class), so each form's term is its row's (the
    face note's §4: the face's explicit bound joins the per-stage bound per form)."""
    m = spec.model
    oids = [o.id for o in m.extracellular]
    volume = np.asarray([np.inf if o.reservoir else o.volume_pL * 1e-15 for o in m.extracellular])
    plain = np.zeros((len(m.species_ids), len(oids)))
    for face in m.faces:
        factor = np.asarray(face.diffusivity_m2_per_s) * face.area_m2 / face.length_m
        plain[:, oids.index(face.sender)] += factor
        plain[:, oids.index(face.receiver)] += factor
    rows = np.zeros_like(plain)  # Each row's forms faces, as itself or as its forms (one class).
    for face in m.forms_faces:
        factor = np.asarray(face.diffusivity_m2_per_s) * face.area_m2 / face.length_m
        rows[:, oids.index(face.sender)] += factor
        rows[:, oids.index(face.receiver)] += factor
    return 2 * float(np.max((rows + plain) / volume, initial=0.0))


def bind_step_checks(spec):
    """check_steps bound to one definition, for every chunk of its clock (StepChecks)."""
    return StepChecks(spec)


class StepChecks(first.StepChecks):
    """check_steps for one definition, called with the steps of each chunk of its clock.

    As surface_pump.StepChecks: what the checks read from the definition alone
    (accepted observations, the explicit-rate and calcium bounds of the
    channel-free projection, each building its layout, the junction bound and the
    gated RK4 laws) is evaluated at its first use and kept for the later chunks.
    A call makes check_steps' refusals in check_steps' order.
    """

    @cached_property
    def base(self):
        """The channel-free (@2) projection that the explicit and calcium bounds read."""
        return projection(self.spec)

    @cached_property
    def explicit_rate(self):
        if self.spec.execution.solver in imex.IMPLICIT_CONDUCTANCE_IDS:  # N2: what stays explicit.
            return implicit_conductance_rate_bound(self.base)
        if getattr(self.spec.model, "forms_faces", ()):  # The forms faces' per-mover term too.
            floating = first.floating_nodes(self.spec.model)  # A forms face holds its nodes too.
            with forms_return_paths(self.spec.model):  # The projection's binding sees them.
                base = first.explicit_rate_bound(self.base, floating=floating)
            return max(base, forms_rate_bound(self.spec))
        return first.explicit_rate_bound(self.base)

    @cached_property
    def calcium_rate(self):
        with forms_return_paths(self.spec.model):  # Nothing set without forms faces.
            return second.calcium_rate_bound(self.base)

    @cached_property
    def gated_laws(self):
        return {c.kinetic_law for c in self.spec.model.channels if c.initial_gate}

    @cached_property
    def rk4_bound(self):
        """(the smallest declared rk4_step_s over the world's gated laws, a law that has it), or
        None without gated laws: each law's declaration holds its reference RK4 step bound."""
        laws = channel_laws()
        unbounded = sorted(law for law in self.gated_laws if laws[law].rk4_step_s is None)
        if unbounded:  # Fail closed: a gated law without its bound runs on no RK4 grid.
            return (0.0, unbounded[0])
        bounds = sorted((laws[law].rk4_step_s, law) for law in self.gated_laws)
        return bounds[0] if bounds else None

    @cached_property
    def kind_rate(self):
        """Gap 5: the declared kinds' definition-time bound terms (1/s; the passive law's
        dt L <= 1, say), each its own rule: the largest."""
        registry, rates = kind_registry.active(), [0.0]
        for kind_id, declaration in getattr(self.spec.model, "kinds", ()):
            kind = registry.lookup(kind_id)
            if kind.bound_rate is not None:
                rates.append(float(kind.bound_rate(self.spec, declaration)))
        return max(rates)

    @cached_property
    def junction_rate(self):
        """The junction gates' relaxation-rate bound: the one-gate law's (first's), or each series
        gate's largest over the voltage domain (FR-30)."""
        if declares_series_junctions(self.spec.model):
            return series_rate_bound(self.spec)
        return first.junction_gate_rate_bound(self.spec)

    @cached_property
    def empty_row_rate(self):
        """FR-59 landing 2 (§5.1): material relaxation rate (1/s) at initially_empty rows at the
        declared start state, or 0.0 when no initially_empty row is declared."""
        if not getattr(self.spec.model, INITIALLY_EMPTY_KEY, ()):
            return 0.0
        from cells.definitions import pump_composite_spec as composite_spec
        from cells.definitions.surface_pump_v3_spec import control_values

        spec = (
            composite_spec.projection(self.spec)
            if isinstance(self.spec.model, composite_spec.CompositeModel)
            else self.spec
        )
        struct = structure(spec.model)
        state, p = initial_values(spec, structure=struct)
        controls = control_values(spec, [0.0])
        control_type = kind_types(struct).Control
        control0 = control_type(*(v[0] for v in controls))
        v0 = readouts(state, control0, p, xp=np, structure=struct)
        return float(
            np.max(
                empty_row_material_rates(
                    state, control0, p, v0.field.potential_V, xp=np, structure=struct
                ),
                initial=0.0,
            )
        )

    def __call__(self, steps):
        spec, step = self.spec, np.max(steps, initial=0)
        if getattr(spec.model, INITIALLY_EMPTY_KEY, ()):  # FR-59 landing 2, v1.
            if spec.execution.solver == "rk4":
                raise ConfigError(EMPTY_RK4_REFUSAL)
            if spec.execution.solver in imex.IMPLICIT_CONDUCTANCE_IDS:
                raise ConfigError(EMPTY_N2_REFUSAL)
            if getattr(spec, "projective", None) is not None:
                raise ConfigError(EMPTY_PROJECTIVE_REFUSAL)
        if declares_series_junctions(spec.model):  # FR-30, v1 (D262).
            if spec.execution.solver == "rk4":
                raise ConfigError(SERIES_RK4_REFUSAL)
            if getattr(spec, "projective", None) is not None:
                raise ConfigError(SERIES_PROJECTIVE_REFUSAL)
        if getattr(spec.model, "forms_faces", ()):  # The forms law, version 1.
            if getattr(spec, "projective", None) is not None:
                raise ConfigError(FORMS_PROJECTIVE_REFUSAL)
        if getattr(spec, "projective", None) is not None and _buffered_held_baths(spec.model):
            raise ConfigError(BUFFERED_BATH_PROJECTIVE_REFUSAL)
        if getattr(spec, "projective", None) is not None:  # FR-50, version 1: both phases'.
            owners = one_way_owners(spec.model)
            if owners:
                raise ConfigError(f"{ONE_WAY_PROJECTIVE_REFUSAL} ({', '.join(owners)})")
            if spec.execution.solver not in (imex.EULER_ID, imex.ARS222_ID):
                raise ConfigError(forms_law.LAW_ID + " runs on the plain IMEX tableaux (v1)")
        if spec.execution.solver == "rk4":
            tissue.check_steps(spec, steps, None)
            laws, bound = self.gated_laws, self.rk4_bound
            if NAV1P2_LAW_ID in laws and step > RK4_SODIUM_STEP + 1e-16:
                raise ConfigError("Resolved NaV1.2 channels require RK4 steps <= 2.5 us")
            if bound is not None and step > bound[0] + 1e-16:  # Each gated law's own bound.
                if bound[0] == RK4_POTASSIUM_STEP:
                    raise ConfigError("Resolved gated channels require RK4 steps <= 25 us")
                if bound[0] == 0.0:  # A gated law without a bound (rk4_bound).
                    raise ConfigError(
                        f"Resolved gated channels ({bound[1]}) declare no RK4 step bound, so they "
                        "run on no RK4 grid: use an IMEX solver"
                    )
                raise ConfigError(
                    f"Resolved gated channels ({bound[1]}) require RK4 steps <= "
                    f"{bound[0] * 1e6:g} us"
                )
        else:
            if (
                spec.execution.solver in imex.IMPLICIT_CONDUCTANCE_IDS
                and getattr(spec, "energy_check", None) is None
            ):  # N2's guard (RUNG1 §2, D235): no coarse step runs without X2.
                raise ConfigError(
                    f"{spec.execution.solver} runs only with execution.energy_check "
                    "cells.execution.step_doubled_energy@1 selected"
                )
            self.require_accepted_observations()
            if step * self.explicit_rate > EXPLICIT_STEP_BOUND:
                raise ConfigError("IMEX step exceeds the explicit-rate stability bound")
            if step * self.calcium_rate > EXPLICIT_STEP_BOUND:
                raise ConfigError("IMEX step exceeds the explicit calcium pump rate bound")
            if step * self.kind_rate > EXPLICIT_STEP_BOUND:
                raise ConfigError("IMEX step exceeds a declared kind's explicit-rate bound")
            if not np.isfinite(self.empty_row_rate) or step * self.empty_row_rate > EXPLICIT_STEP_BOUND:
                raise ConfigError("IMEX step exceeds the initially_empty material-rate bound")
        if (
            spec.execution.solver not in imex.IMPLICIT_CONDUCTANCE_IDS
            and step * self.junction_rate > first.GATE_STEP_BOUND
        ):  # N2's (a) advances the junction gates by their exponential update: no gate bound.
            raise ConfigError("Resolved junction step exceeds conservative kinetic bound")


def balances(state, p, *, structure=None, keep_total_pair=False, keep_outside_pair=False):
    total = state.membrane_transferred + channel_to_membrane(state.channel_transferred, p, xp=np)
    result = second.balances(
        state._replace(membrane_transferred=total),
        p,
        keep_total_pair=True,
        keep_outside_pair=keep_outside_pair,
    )
    result["energy"] += entity_sum(
        species_sum(state.channel_dissipated_energy_pJ, xp=np), axis=None, xp=np
    )
    if forms_faces_declared(structure):
        _fold_forms_ledgers(result, state, p, xp=np)
    if structure is not None and structure.kinds:
        _fold_kind_ledgers(
            result, state, p, _kinds(structure), xp=np, ledgers=structure.kind_ledgers
        )
    if exact_patches(structure):  # FR-59: the energy ledger less the recorded excess, last.
        excess = entity_sum(getattr(state, EXACT_EXCESS), axis=None, xp=np)
        result[EXACT_LEDGER] = result["energy"] - excess
    if not keep_total_pair:
        finalize_total(result)
    if not keep_outside_pair:
        finalize_outside(result)
    return result


def forms_row_transfers(state, p, *, xp):
    """[species, forms face] each forms face's cumulative row transfer, sender -> receiver: its
    movers' cumulative transfers through their stoichiometry, folded over the movers in order."""
    moved = p.forms_face_stoichiometry[:, :, None] * state.forms_face_transferred[:, None, :]
    return species_sum(moved, xp=xp)


def _fold_forms_ledgers(result, state, p, *, xp):
    """The forms faces' terms in today's ledgers, as the faces' (surface_tissue.balances): their
    rows' cumulative transfers close each outside node's material ledger (out of the sender, into
    the receiver; a held bath's through its supply, which the step books), and their heat joins the
    energy ledger's dissipation."""
    rows = forms_row_transfers(state, p, xp=xp)
    zero = xp.zeros_like(state.extracellular_amount_increment)
    into = scatter(rows, zero, (p.forms_face_receiver,), xp=xp) - scatter(
        rows, zero, (p.forms_face_sender,), xp=xp
    )
    if OUTSIDE_PAIR_KEY in result:
        add_outside_term(result, into, xp=xp, sign=-1)
    else:
        result["outside"] = result["outside"] - into
    result["energy"] = result["energy"] + entity_sum(
        state.forms_face_dissipated_energy_pJ, axis=None, xp=xp
    )


def _fold_kind_ledgers(result, state, p, kinds, *, xp, ledgers=()):
    """Rule (a): each kind's ledger terms fold into today's ledgers by role. Its cumulative
    inward-positive node transfers close the material ledgers (they are in the amounts, rule
    (c)); its heat and work accumulators join the energy ledger as dissipation and work; its
    stored term (free energy it holds beyond the stored rows' own terms, since the start: FR-4's
    buffer term, finite fuel's standard term) joins the stored energy. Its net production per
    species (`produced`, a reaction's record: finite fuel's ATP -> ADP + Pi) joins the global
    material ledger, which otherwise holds every kind to transfers (§7.4 (m)).

    E (§7.3): `ledgers`, the structure's kind_ledgers, then appends each kind's own ledgers after
    today's ten, in that order, each valued by the kind's ledger_terms under its own name (a
    moiety's Σ w x net production, say). () adds none, so today's balances are unchanged."""
    terms_of = {}
    for kind in kinds:
        if kind.ledger_terms is None:
            continue
        terms = terms_of[kind_registry.qualified(kind.kind_id)] = kind.ledger_terms(state, p, xp=xp)
        if "cell" in terms:
            result["local"] = result["local"] - terms["cell"]
        if "outside" in terms:
            if OUTSIDE_PAIR_KEY in result:
                add_outside_term(result, terms["outside"], xp=xp, sign=-1)
            else:
                result["outside"] = result["outside"] - terms["outside"]
        if "produced" in terms:
            if PRODUCED_COMPENSATION_KEY in terms:
                add_total_pair(
                    result,
                    (terms["produced"], terms[PRODUCED_COMPENSATION_KEY]),
                    xp=xp,
                    sign=-1,
                )
            else:
                add_total_vector(result, terms["produced"], xp=xp, sign=-1)
        if "heat_pJ" in terms:
            result["energy"] = result["energy"] + entity_sum(terms["heat_pJ"], axis=None, xp=xp)
        if "work_pJ" in terms:
            result["energy"] = result["energy"] - entity_sum(terms["work_pJ"], axis=None, xp=xp)
        if "stored_pJ" in terms:
            result["energy"] = result["energy"] + entity_sum(terms["stored_pJ"], axis=None, xp=xp)
    for kind_id, pairs in ledgers:
        terms = terms_of[kind_registry.qualified(kind_id)]
        for ledger, _ in pairs:
            result[ledger] = terms[ledger]


def channel_magnitudes(row, p, *, xp=np, structure=None):
    """surface_pump.ledger_magnitudes with both pumps' and the channels' accumulators."""
    membrane = (
        xp.abs(row.membrane_transferred)
        + channel_to_membrane(xp.abs(row.channel_transferred), p, xp=xp)
        + xp.abs(p.stoichiometry * row.pump_cycles)
        + xp.abs(p.calcium_stoichiometry * row.calcium_pump_cycles)
    )
    metabolic = xp.concatenate(
        (
            xp.abs(row.metabolic_work_pJ) + 1e-3 * xp.abs(p.pump_drive * row.pump_cycles),
            xp.abs(row.calcium_metabolic_work_pJ)
            + 1e-3 * xp.abs(p.calcium_pump_drive * row.calcium_pump_cycles),
        )
    )
    magnitudes = first.ledger_magnitudes(row, p, membrane, metabolic, xp=xp)
    if forms_faces_declared(structure):  # The forms faces' row transfers, at both their ends.
        moved = species_sum(
            xp.abs(p.forms_face_stoichiometry)[:, :, None]
            * xp.abs(row.forms_face_transferred)[:, None, :],
            xp=xp,
        )
        zero = xp.zeros_like(row.extracellular_amount_increment)
        index = ledger_lists(structure).LEDGERS.index("outside")
        magnitudes = list(magnitudes)
        magnitudes[index] = (
            magnitudes[index]
            + scatter(moved, zero, (p.forms_face_sender,), xp=xp)
            + scatter(moved, zero, (p.forms_face_receiver,), xp=xp)
        )
        magnitudes = tuple(magnitudes)
    if structure is None or not structure.kinds:
        return magnitudes
    magnitudes = list(magnitudes)  # Rule (a): the kinds' terms join their ledgers' magnitudes.
    for kind in _kinds(structure):
        if kind.ledger_terms is None:
            continue
        terms = kind.ledger_terms(row, p, xp=xp)
        names = ledger_lists(structure).LEDGERS
        for key, ledger in (("cell", "local"), ("outside", "outside"), ("produced", "total")):
            index = names.index(ledger)
            if key in terms and magnitudes[index] is not None:
                magnitudes[index] = magnitudes[index] + xp.abs(terms[key])
        # The energy ledger's bound scales with the flows, which take every *_dissipated_energy_pJ
        # and *_work_pJ field by name, the kinds' accumulators included.
    return tuple(magnitudes)


DISSIPATION_FIELDS = tuple(k for k in STATE_AXES if k.endswith("_dissipated_energy_pJ"))
# Seam D (docs/CORE_SEAMS_DESIGN.md §6.1-6.2): the heat fields of @3's own mover classes, which a
# booking other than the tableau books. Junctions keep their own switch (junction_heat_booking,
# the layout's junction_heat_trapezoid), so they are not listed here.
OWN_HEAT_FIELDS = MappingProxyType(
    {
        inner_laws.CHANNELS: ("channel_dissipated_energy_pJ",),
        inner_laws.MEMBRANES: ("membrane_dissipated_energy_pJ",),
        inner_laws.PUMPS: ("pump_dissipated_energy_pJ",),
        inner_laws.CALCIUM_PUMPS: ("calcium_pump_dissipated_energy_pJ",),
    }
)


def trapezoid_fields(structure):
    """The fields the step books by cells.heat.trapezoid_nonnegative@1 (seam D, §6.2; FR-72), in
    the structure's class order: each picked own class's (OWN_HEAT_FIELDS), and each picked kind's
    state fields whose energy role is heat (kind_registry.energy_role) plus any declared
    trapezoid_companion_fields (e.g. rotor works booked jointly with rotor drag heat so rotor_energy
    remains closed). () by default, so the step's branch is static and today's programs are
    unchanged. A kind that admits another booking books it itself."""
    if structure is None or not structure.heat_bookings:
        return ()
    kinds = {kind_registry.qualified(kind.kind_id): kind for kind in _kinds(structure)}
    out = []
    for mover, booking in structure.heat_bookings:
        if booking != TRAPEZOID_JUNCTION_HEAT or mover == inner_laws.JUNCTIONS:
            continue
        if mover in OWN_HEAT_FIELDS:
            out += OWN_HEAT_FIELDS[mover]
            continue
        kind = kinds[mover]
        out += [
            name
            for name in kind.state_fields
            if (role := kind_registry.energy_role(kind, name)) is not None and role.role == "heat"
        ]
        out += [name for name in kind.trapezoid_companion_fields if name not in out]
    return tuple(out)


# cells.heat.exact_free_energy_heat@1 on @3's faces (D280; docs/CORE_SEAMS_DESIGN.md §6.5): the passive
# routes' booking of INNER_MODEL_V4_DESIGN §7.5, version 1, for faces. Its sign rule's and raw-sum
# bound's factor is the passive routes' (kinds/passive_routes.RAW_SUM_FACTOR).
EXACT_FACE_RAW_SUM_FACTOR = 16.0


def exact_faces(structure):
    """Whether the structure picks cells.heat.exact_free_energy_heat@1 for @3's faces: a static switch,
    False for every definition that does not list it, so today's programs are unchanged."""
    return structure is not None and (
        (inner_laws.FACES, EXACT_FREE_ENERGY_HEAT) in structure.heat_bookings
    )


def _check_exact_faces(model):
    """The faces' exact booking's scope (version 1, as the passive routes'): every row a face
    carries (a species with a positive diffusivity on it, at each of its end nodes) is neutral,
    lies at two finite nodes (a held bath's row is never one) and is moved in the step by faces
    alone (moved_nodes). Operators' in-step writers are the composite's admission
    (pump_composite.exact_face_row_errors)."""
    valence = dict(zip(model.species_ids, model.valence, strict=True))
    held = {o.id for o in model.extracellular if o.reservoir}
    movers = moved_nodes(model)
    for face in model.faces:
        for species, diffusivity in zip(model.species_ids, face.diffusivity_m2_per_s, strict=True):
            if not diffusivity:
                continue
            if valence[species]:
                raise ConfigError(
                    f"Face {face.id} carries the charged row {species}; "
                    f"{EXACT_FREE_ENERGY_HEAT} books neutral rows only (version 1)"
                )
            bath = next((n for n in (face.sender, face.receiver) if n in held), None)
            if bath is not None:
                raise ConfigError(
                    f"Face {face.id} carries {species} to the held bath {bath}; "
                    f"{EXACT_FREE_ENERGY_HEAT} books faces between finite nodes (version 1)"
                )
            for node in (face.sender, face.receiver):
                others = [w for w in movers.get((species, node), ()) if not w.startswith("face ")]
                if others:
                    raise ConfigError(
                        f"Face {face.id} carries {species} at {node}, which {others[0]} also "
                        f"moves in the step; {EXACT_FREE_ENERGY_HEAT} books rows that faces "
                        "alone move (version 1)"
                    )


def exact_face_heat(start, end, p, *, xp=jnp):
    """cells.heat.exact_free_energy_heat@1 over one step: (each face's heat [face] in pJ, booked), from the
    step's start and end states.

    Each face's share of a row it carries is the amount it moved, sender to receiver, times the
    difference of the row's divided-difference potentials at its two ends, each from that node's
    start and end amounts in the ledger's own form (passive_permeation.divided_potential_RT):
    Q = 1e-3 RT moved (mu-bar_sender - mu-bar_receiver). Where faces alone move a row (the
    definition's check, which also keeps held baths out), a node's shares sum to its exact
    free-energy change, so the energy ledger closes to rounding for those rows.

    booked is False, and the step refused, where a share lies below its floor,
    -RAW_SUM_FACTOR eps (|mu-bar_s| + |mu-bar_r| + 2) |moved| RT (the passive routes' sign rule,
    INNER_MODEL_V4_DESIGN §7.5 as amended 17 November 2026), or where a finite node's shares miss
    its exact change by more than RAW_SUM_FACTOR eps times its terms and its inputs' rounding (the
    raw-sum bound). No clamp and no other form: a falling face heat is also the dissipation
    check's."""
    s = tissue.field_layout(p).surface
    eps = np.finfo(float).eps
    volume = xp.where(p.outside_active, p.extracellular_volume, 1.0)[None, :]
    reference = xp.where(p.outside_active, p.extracellular_amount_reference, 1.0)
    i0, i1 = start.extracellular_amount_increment, end.extracellular_amount_increment
    n0, n1 = reference + i0, reference + i1
    mu = exact_kernel.divided_potential_RT(n0, n1, volume, xp=xp)  # [species, outside node]
    carried = s.face_active[None, :] & (s.face_factor > 0)  # [species, face]
    moved = xp.where(carried, end.face_transferred - start.face_transferred, 0.0)
    mu_s, mu_r = mu[:, s.face_sender], mu[:, s.face_receiver]
    shares = 1e-3 * R * p.temperature * moved * (mu_s - mu_r)
    terms = (xp.abs(mu_s) + xp.abs(mu_r) + 2.0) * xp.abs(moved)  # RT fmol.
    floor = -(EXACT_FACE_RAW_SUM_FACTOR * eps * 1e-3 * R) * p.temperature * terms
    positive = xp.all(xp.where(carried, shares >= floor, True))
    zero = xp.zeros_like(n0)

    def at_ends(values):  # [species, face] -> [species, outside node], at both ends of each face.
        return scatter(values, zero, (s.face_sender,), xp=xp) + scatter(
            values, zero, (s.face_receiver,), xp=xp
        )

    # Raw sums at each node a face carries a row to (finite nodes, by the definition's check; a held
    # bath's change would be its supply): the shares' potential times the faces' net change,
    # against the row's exact change of G.
    rows = (at_ends(xp.where(carried, 1.0, 0.0)) > 0) & ~p.reservoir[None, :]
    safe0, safe1 = xp.where(n0 > 0, n0, 1.0), xp.where(n1 > 0, n1, 1.0)
    g0 = xp.where(n0 > 0, n0 * (xp.log(safe0 / volume) - 1.0), 0.0)
    g1 = xp.where(n1 > 0, n1 * (xp.log(safe1 / volume) - 1.0), 0.0)
    net = scatter(moved, zero, (s.face_receiver,), xp=xp) - scatter(
        moved, zero, (s.face_sender,), xp=xp
    )
    residual = xp.abs(mu * net - (g1 - g0))
    own = (
        xp.abs(g0)
        + xp.abs(g1)
        + scatter(xp.abs(mu_s * moved), zero, (s.face_sender,), xp=xp)
        + scatter(xp.abs(mu_r * moved), zero, (s.face_receiver,), xp=xp)
    )
    cumulative = xp.where(
        carried, xp.abs(start.face_transferred) + xp.abs(end.face_transferred), 0.0
    )
    inputs = xp.abs(mu) * (xp.abs(n0) + xp.abs(n1) + xp.abs(i0) + xp.abs(i1) + at_ends(cumulative))
    within = xp.all(
        xp.where(rows, residual <= EXACT_FACE_RAW_SUM_FACTOR * eps * (own + inputs), True)
    )
    heat = species_sum(xp.where(carried, shares, 0.0), xp=xp)  # A7: the species fold.
    return heat, positive & within


# cells.heat.exact_free_energy_heat@1 on @3's patches, channel populations and Na/K pumps (FR-59's
# landing 1; seam D's branch X, CORE_SEAMS_DESIGN §6.3, approved by D430;
# docs/EMPTY_POOL_TRANSPORT_DESIGN.md §5.2 and §15). Its floor's and raw sum's factor is the
# faces'.
EXACT_PATCH_RAW_SUM_FACTOR = EXACT_FACE_RAW_SUM_FACTOR


def _exact_picked(spec):
    """1 where a parsed definition picks the exact charged booking (working_size's count), else
    0."""
    return int(bool(exact_patch_picks(getattr(spec.model, "heat_bookings", ()))))


def exact_patches(structure):
    """Whether the structure picks cells.heat.exact_free_energy_heat@1 for @3's membranes, channels
    or pumps (FR-59's landing 1): a static switch, False for every definition that does not, so
    today's types, layouts and programs are unchanged (D148)."""
    return structure is not None and bool(exact_patch_picks(structure.heat_bookings))


def _exact_alone(model):
    """Whether a parsed model picks the exact charged booking and every mover in its world books
    exactly (InnerStructure.exact_alone; the lead's ruling (iii)): each patch's own routes under
    `membranes` where any patch has a permeability, each channel population under `channels`,
    each Na/K pump under `pumps`, each face that carries a row under the faces' exact booking
    (D280), and no calcium pump, no junction with a permeability, no forms face, no declared kind
    and no composite operator. Read from the declarations alone (moved_rows calls structure()).
    False where the booking is not picked."""
    bookings = tuple(getattr(model, "heat_bookings", ()))
    picks = set(exact_patch_picks(bookings))
    if not picks:
        return False
    if getattr(model, "kinds", ()) or getattr(model, "forms_faces", ()):
        return False
    if getattr(model, "operators", ()):
        return False
    membranes = getattr(model, "membranes", ())
    if any(m.calcium_pump is not None for m in membranes):
        return False
    if any(any(j.permeability_m_per_s) for j in getattr(model, "junctions", ())):
        return False
    if any(any(m.permeability_m_per_s) for m in membranes) and inner_laws.MEMBRANES not in picks:
        return False
    if getattr(model, "channels", ()) and inner_laws.CHANNELS not in picks:
        return False
    if any(m.pump is not None for m in membranes) and inner_laws.PUMPS not in picks:
        return False
    faces = [f for f in getattr(model, "faces", ()) if any(f.diffusivity_m2_per_s)]
    return not faces or (inner_laws.FACES, EXACT_FREE_ENERGY_HEAT) in bookings


def _check_initially_empty(spec, structure):
    """FR-59 landing 2 (docs/EMPTY_POOL_TRANSPORT_DESIGN.md §3.1, §7, §8): definition-time scope
    and static admission checks for declared initially_empty rows (version 1)."""
    del structure
    m = spec.model
    empty = tuple(m.initially_empty)
    empty_set = set(empty)
    if spec.execution.solver == "rk4":
        raise ConfigError(EMPTY_RK4_REFUSAL)
    if spec.execution.solver in imex.IMPLICIT_CONDUCTANCE_IDS:
        raise ConfigError(EMPTY_N2_REFUSAL)
    kinds = [kind_id for kind_id, _ in getattr(m, "kinds", ())]
    if kinds:
        raise ConfigError(
            f"initially_empty refuses declared kinds ({', '.join(kinds)}) in version 1 (FR-59)"
        )
    forms = sorted(f.id for f in getattr(m, "forms_faces", ()))
    if forms:
        raise ConfigError(
            f"initially_empty refuses forms faces ({', '.join(forms)}) in version 1 (FR-59)"
        )
    outside_by_id = {o.id: o for o in m.extracellular}
    valence_by_species = dict(zip(m.species_ids, m.valence, strict=True))
    has_charged = any(valence_by_species[s] != 0 for _, s in empty)
    for node_id, species_id in empty:
        if node_id in outside_by_id and outside_by_id[node_id].reservoir:
            raise ConfigError(
                f"initially_empty refuses held bath {node_id} ({species_id}): a held bath at "
                "c_b = 0 gives finite flux with infinite heat rate and requires infinite work to "
                "hold zero concentration; a boundary sink at c = 0 must be a mechanism with "
                "declared capacity and free-energy source (perfusion, a binder or scavenger, an "
                "electrode or pump, or a large finite pool)"
            )
        if valence_by_species[species_id] == 0:
            if has_charged:
                raise ConfigError(
                    f"initially_empty refuses neutral species {species_id} at {node_id} beside "
                    "charged initially_empty rows"
                )
            if node_id not in outside_by_id:
                raise ConfigError(
                    f"initially_empty refuses neutral species {species_id} at cell node {node_id} "
                    "(finite extracellular nodes only)"
                )
            if getattr(spec.execution, "backend", None) != "cpu":
                raise ConfigError(
                    f"initially_empty neutral row ({node_id}, {species_id}) is qualified on the "
                    "cpu backend only"
                )
    nodes_by_id = {n.id: n for n in (*m.cells, *m.extracellular)}
    for node_id in sorted({n for n, _ in empty}):
        node = nodes_by_id[node_id]
        if not any(z > 0 and a > 0 for z, a in zip(m.valence, node.initial_amount_fmol, strict=True)):
            raise ConfigError(
                f"initially_empty node {node_id} has no positive cation row "
                "(z > 0 with initial_amount_fmol > 0 required)"
            )
        if not any(z < 0 and a > 0 for z, a in zip(m.valence, node.initial_amount_fmol, strict=True)):
            raise ConfigError(
                f"initially_empty node {node_id} has no positive anion row "
                "(z < 0 with initial_amount_fmol > 0 required)"
            )
    listed_nodes = {n for n, _ in empty}
    touched_patches = [p for p in m.membranes if p.inside in listed_nodes or p.outside in listed_nodes]
    patch_nodes = listed_nodes | {n for p in touched_patches for n in (p.inside, p.outside)}
    for j in m.junctions:
        if j.sender in patch_nodes or j.receiver in patch_nodes:
            raise ConfigError(
                f"junction {j.id} sits at a node of a patch touching an initially_empty row "
                f"({j.sender}, {j.receiver}); junctions are refused there in version 1 (FR-59)"
            )
    for f in m.faces:
        if f.sender in patch_nodes or f.receiver in patch_nodes:
            raise ConfigError(
                f"face {f.id} sits at a node of a patch touching an initially_empty row "
                f"({f.sender}, {f.receiver}); faces are refused there in version 1 (FR-59)"
            )
    patch_by_id = {p.id: p for p in m.membranes}
    channel_by_id = {c.id: c for c in m.channels}
    for _, channel_id, shift_decl in channel_shifts(m):
        patch = patch_by_id[channel_by_id[channel_id].membrane_id]
        for reader, shift in shift_decl.readers():
            if isinstance(shift, vshift.ReversalShift):
                if (patch.inside, shift.ion) in empty_set or (patch.outside, shift.ion) in empty_set:
                    raise ConfigError(
                        f"channel {channel_id} ({reader}) reads the reversal potential of "
                        f"{shift.ion}, which is initially_empty on patch {patch.id}: E -> +-inf "
                        "at c = 0 (FR-59)"
                    )
            elif isinstance(shift, vshift.PhShift):
                read_node = patch.outside if shift.side == "outside" else patch.inside
                if (read_node, shift.proton) in empty_set:
                    raise ConfigError(
                        f"channel {channel_id} ({reader}) reads pH of {shift.proton} at "
                        f"{read_node}, which is initially_empty: pH is undefined at c = 0 (FR-59)"
                    )
    picks = set(exact_patch_picks(m.heat_bookings))
    ends = {p.id: (p.inside, p.outside) for p in m.membranes}
    ends |= {j.id: (j.sender, j.receiver) for j in m.junctions}
    ends |= {f.id: (f.sender, f.receiver) for f in m.faces}
    ends |= {c.id: ends[c.membrane_id] for c in m.channels}
    for species, movers in moved_rows(m).items():
        for mover, law_id, entities in movers:
            for entity in entities:
                nodes = ends.get(entity, (entity,)) if mover in INNER_MOVERS else (entity,)
                for node in nodes:
                    if (node, species) not in empty_set:
                        continue
                    if valence_by_species[species] == 0 and mover in INNER_MOVERS:
                        raise ConfigError(
                            f"initially_empty refuses {mover} {entity} moving neutral row "
                            f"({node}, {species})"
                        )
                    if mover == "membrane":
                        if law_id not in inner_laws.EMPTY_ROW_ROUTE_LAWS[inner_laws.MEMBRANES]:
                            raise ConfigError(
                                f"membrane {entity} moves initially_empty row ({node}, {species}) "
                                f"with {law_id}, which fails the closed-domain static rule (FR-59)"
                            )
                        if inner_laws.MEMBRANES not in picks:
                            raise ConfigError(
                                f"membrane {entity} moves initially_empty row ({node}, {species}): "
                                f"membranes must be booked under {EXACT_FREE_ENERGY_HEAT} (FR-59)"
                            )
                    elif mover == "channel":
                        if inner_laws.CHANNELS not in picks:
                            raise ConfigError(
                                f"channel {entity} moves initially_empty row ({node}, {species}): "
                                f"channels must be booked under {EXACT_FREE_ENERGY_HEAT} (FR-59)"
                            )
                    elif mover == "pump":
                        patch = patch_by_id[entity]
                        end = "N" if node == patch.inside else "P"
                        pump_law = inner_laws.PUMP_LAWS.get(law_id)
                        if pump_law is None:
                            raise ConfigError(
                                f"pump on {entity} moves initially_empty row ({node}, {species}) "
                                f"with unknown law {law_id}"
                            )
                        if law_id in inner_laws.NAK_PUMP_LAWS:
                            role = "sodium" if patch.pump.roles[0] == species else "potassium"
                        else:
                            role = "calcium"
                        reason = inner_laws.cycle_empty_row_reason(pump_law, role, end)
                        if reason is not None:
                            raise ConfigError(
                                f"pump on {entity} moves initially_empty row ({node}, {species}): "
                                f"{reason}"
                            )
                        if inner_laws.PUMPS not in picks:
                            raise ConfigError(
                                f"pump on {entity} moves initially_empty row ({node}, {species}): "
                                f"pumps must be booked under {EXACT_FREE_ENERGY_HEAT} (FR-59)"
                            )
                    else:
                        raise ConfigError(
                            f"{mover} {entity} moves initially_empty row ({node}, {species}) "
                            f"with {law_id}, which is refused at an initially_empty row in "
                            "version 1 (FR-59)"
                        )


def _check_exact_patches(spec):
    """FR-59's landing 1, its scope at the definition (version 1: D280's rule for the faces, carried
    to charged rows). Every row (a species at a node) that an exact-booked mover moves is moved in
    the step by exact-booked movers alone: a patch's own routes under `membranes`, a channel
    population under `channels`, a Na/K pump under `pumps`. The movers are moved_rows', read by
    their law IDs, so that a calcium pump, a pump there too, is not taken for a Na/K pump. A row
    that another mover also moves (an unpicked class, a calcium pump, a junction, a face, a forms
    face or a declared kind) is refused, naming both: the exact shares would split a change another
    mover also made. Held baths are admitted: a held node's divided potential is RT ln c_b, its
    amount being held (the design note's §5.2, as corrected on 29 November 2026). N2 is refused
    (EXACT_N2_REFUSAL), and so are forms faces and declared kinds, whose closures and stage reads
    can make free amounts differ from the stored totals the shares read (D327); composite operators
    are the composite's admission (pump_composite.exact_patch_errors)."""
    m = spec.model
    picks = set(exact_patch_picks(m.heat_bookings))
    if spec.execution.solver in imex.IMPLICIT_CONDUCTANCE_IDS:
        raise ConfigError(EXACT_N2_REFUSAL)
    named = ", ".join(sorted(picks))
    forms = sorted(f.id for f in getattr(m, "forms_faces", ()))
    if forms:  # D327: refused by name until a world qualifies the pair.
        raise ConfigError(
            f"{EXACT_FREE_ENERGY_HEAT} on @3's {named} refuses forms faces ({', '.join(forms)}) in "
            "version 1: their binders' forms carry rows whose free amounts differ from the stored "
            "totals the shares read (FR-59, D327)"
        )
    kinds = [kind_id for kind_id, _ in getattr(m, "kinds", ())]
    if kinds:  # D327: refused by name until a world qualifies the pair.
        raise ConfigError(
            f"{EXACT_FREE_ENERGY_HEAT} on @3's {named} refuses declared kinds ({', '.join(kinds)}) "
            "in version 1: a kind's stage read or closure can make the free amounts differ from "
            "the stored totals the shares read, and its own movers and ledgers lie outside the "
            "booking's scope (FR-59, D327)"
        )
    ends = {patch.id: (patch.inside, patch.outside) for patch in m.membranes}
    ends |= {j.id: (j.sender, j.receiver) for j in m.junctions}
    ends |= {f.id: (f.sender, f.receiver) for f in m.faces}
    ends |= {f.id: (f.sender, f.receiver) for f in getattr(m, "forms_faces", ())}
    ends |= {c.id: ends[c.membrane_id] for c in m.channels}
    rows = {}
    for species, movers in moved_rows(m).items():
        for mover, law, entities in movers:
            exact = (
                (mover == "membrane" and inner_laws.MEMBRANES in picks)
                or (mover == "channel" and inner_laws.CHANNELS in picks)
                or (mover == "pump" and law in inner_laws.NAK_PUMP_LAWS and inner_laws.PUMPS in picks)
            )
            for entity in entities:
                inner = mover in INNER_MOVERS
                nodes = ends.get(entity, (entity,)) if inner else (entity,)
                name = f"{mover} {entity}" if inner else mover
                if mover == "pump" and law not in inner_laws.NAK_PUMP_LAWS:
                    name = f"calcium pump {entity}"
                for node in nodes:
                    rows.setdefault((species, node), []).append((name, exact))
    for (species, node), movers in rows.items():
        booked = [name for name, exact in movers if exact]
        others = [name for name, exact in movers if not exact]
        if booked and others:
            raise ConfigError(
                f"{others[0]} moves {species} at {node}, which {booked[0]} books exactly "
                f"({EXACT_FREE_ENERGY_HEAT}); version 1 books rows that exact-booked movers alone "
                "move in the step (FR-59)"
            )


def _reverses(rates, *, xp):
    """Elementwise: whether a mover's rate does not keep one sign over the step's points (its
    start, its explicit stages and its end), a zero rate keeping none."""
    rising, falling = rates[0] > 0, rates[0] < 0
    for rate in rates[1:]:
        rising, falling = rising & (rate > 0), falling & (rate < 0)
    return ~(rising | falling)


def _reverses_sign(rates, *, xp):
    """Elementwise: whether a mover's rate takes both a strictly positive and a strictly negative
    value over the step's points (start, explicit stages and end)."""
    has_pos, has_neg = rates[0] > 0, rates[0] < 0
    for rate in rates[1:]:
        has_pos = has_pos | (rate > 0)
        has_neg = has_neg | (rate < 0)
    return has_pos & has_neg


def exact_patch_heat(start, end, explicit, finish, dt, p, structure, *, xp=jnp):
    """cells.heat.exact_free_energy_heat@1 over one step for @3's patches, channel populations and
    Na/K pumps, each class where the structure picks it (FR-59's landing 1; seam D's branch X):
    ({heat field: its increment}, the recorded excess's increment [membrane] in pJ, the shares'
    floor terms [membrane] in pJ (EXACT_TERMS' increment), booked).

    explicit: the rates at each explicit stage (stage 0's at the start); finish: the rates at the
    step's end state (the trapezoid's evaluation, at the last-stage potentials).

    Each mover books its share of the step's exact free-energy change (the design note's §5.2, as
    corrected): with each row's divided-difference potential at both ends of its patch, from each
    node's start and end amounts in the ledger's own form (passive_permeation.divided_potential_RT;
    at a held bath, whose amount the supply holds, exactly ln c_b), and the patch's mean voltage in
    the ledger's own form, V-bar = V0 + (dV0 + dV1) / 2 (surface_tissue.capacitor_change), so that
    d_s = RT (mu-bar_in - mu-bar_out) + z_s F V-bar (J/mol):
    - a patch's own route, species s: Q = 1e-3 dT d_s, with dT its outward transfer;
    - a channel population, species s: the same, at its patch;
    - a Na/K pump: Q = -1e-3 dxi (drive + sum_s nu_s d_s), with dxi its cycles and nu its inside
      change per forward cycle.
    The capacitor energy is quadratic in the charges, so the shares' electrical parts sum to its
    exact change (CORE_SEAMS_DESIGN §6.3), and each row's chemical parts to the row's exact change.
    So where exact-booked movers alone move every charged row, the energy ledger closes to
    rounding: it becomes an identity there, and no longer tests the work or the heat.

    booked is False, and the step refused, with no clamp, where:
    - a share lies below its floor, -16 eps (terms) 1e-3, the faces' factor on the share's terms
      ((|mu-bar_in| + |mu-bar_out| + 2) RT + |z F V-bar| per moved fmol, the pump's drive and
      stoichiometry beside them), from a mover that does not reverse within the step;
    - a row's shares miss its exact change by more than the faces' raw-sum bound (its own terms and
      its inputs' rounding).
    A mover reverses where its rate (a route's flux, a pump's cycles) does not keep one sign at the
    step's start, its explicit stages and its end. Where a reversing mover's share lies below its
    floor (the lead's ruling L1 (c), D430), its element books the trapezoid of its own powers at
    the step's two ends instead, which is never negative: a patch's own routes together (their
    heat is one field per patch), a channel population per species, a pump. The excess records the
    trapezoid less the shares, per patch (EXACT_EXCESS), so nothing is hidden. The raw sums read
    the shares, before this."""
    picks = exact_patch_picks(structure.heat_bookings)
    factor = EXACT_PATCH_RAW_SUM_FACTOR * np.finfo(float).eps
    rt = R * p.temperature
    cell, out = p.membrane_cell, p.membrane_outside
    vi = xp.where(p.active, p.volume, 1.0)[None, :]
    vo = xp.where(p.outside_active, p.extracellular_volume, 1.0)[None, :]
    ri = xp.where(p.active, p.amount_reference, 1.0)
    ro = xp.where(p.outside_active, p.extracellular_amount_reference, 1.0)
    i0, i1 = start.amount_increment, end.amount_increment
    o0, o1 = start.extracellular_amount_increment, end.extracellular_amount_increment
    ni0, ni1, no0, no1 = ri + i0, ri + i1, ro + o0, ro + o1
    mui = exact_kernel.divided_potential_RT(ni0, ni1, vi, xp=xp)  # [species, cell]
    muo = exact_kernel.divided_potential_RT(no0, no1, vo, xp=xp)  # [species, outside node]
    dv0 = tissue.capacitor_change(start, p, xp=xp)[2]
    dv1 = tissue.capacitor_change(end, p, xp=xp)[2]
    vbar = p.initial_membrane_voltage_V + 0.5 * (dv0 + dv1)  # [membrane] (V)
    electric = p.valence * F * vbar[None, :]  # [species, membrane] (J/mol)
    drop = rt * (mui[:, cell] - muo[:, out]) + electric  # d_s (J/mol)
    terms = rt * (xp.abs(mui[:, cell]) + xp.abs(muo[:, out]) + 2.0) + xp.abs(electric)
    zero_i, zero_o = xp.zeros_like(ni0), xp.zeros_like(no0)

    def at_cells(values):  # [species, membrane] -> [species, cell]
        return scatter(values, zero_i, (cell,), xp=xp)

    def outside(values):  # [species, membrane] -> [species, outside node]
        return scatter(values, zero_o, (out,), xp=xp)

    def trapezoid(name):  # The element's own powers at the step's two ends, each >= 0.
        return 0.5 * dt * (getattr(explicit[0], name) + getattr(finish, name))

    def points(name):  # A mover's rate at the start, at each explicit stage, at the end.
        return [getattr(rates, name) for rates in explicit] + [getattr(finish, name)]

    heat, excess, scale = {}, xp.zeros_like(vbar), xp.zeros_like(vbar)
    positive = xp.asarray(True)
    empty = empty_rows_declared(structure)
    if empty:
        row_empty = (
            (ni0[:, cell] == 0) | (no0[:, out] == 0) | (ni1[:, cell] == 0) | (no1[:, out] == 0)
        )
    moved_out = xp.zeros_like(drop)  # [species, membrane]: the exact movers' outward amounts,
    size = xp.zeros_like(drop)  # their magnitudes, each mover's own,
    held = xp.zeros_like(drop)  # their cumulative records' magnitudes at both ends,
    carried = xp.zeros_like(drop)  # and 1 where an exact mover moves the row.
    if inner_laws.MEMBRANES in picks:  # Each patch's own routes, per species.
        route = p.membrane_active[None, :] & (p.membrane_permeability > 0)
        moved = xp.where(route, end.membrane_transferred - start.membrane_transferred, 0.0)
        share = 1e-3 * moved * drop
        floor = -(factor * 1e-3) * terms * xp.abs(moved)
        scale = scale + species_sum(1e-3 * terms * xp.abs(moved), xp=xp)
        m_points = points("membrane_transferred")
        flips = _reverses(m_points, xp=xp) & route
        bad = share < floor
        positive &= xp.all(~(bad & ~flips))
        swap = xp.any(bad & flips, axis=0)  # [membrane]: the patch's routes take the trapezoid.
        if empty:  # FR-59 landing 2 (§5.2, §8): reversing mover at an empty row is refused.
            empty_m = row_empty & route
            rev_m = _reverses_sign(m_points, xp=xp) & route
            positive &= xp.all(~(empty_m & (rev_m | (bad & flips))))
            positive &= xp.all(~(xp.any(empty_m, axis=0) & swap))
        shares = species_sum(share, xp=xp)
        trap = trapezoid("membrane_dissipated_energy_pJ")
        heat["membrane_dissipated_energy_pJ"] = xp.where(swap, trap, shares)
        excess = excess + xp.where(swap, trap - shares, 0.0)
        moved_out, size = moved_out + moved, size + xp.abs(moved)
        held = held + xp.where(
            route, xp.abs(start.membrane_transferred) + xp.abs(end.membrane_transferred), 0.0
        )
        carried = carried + xp.where(route, 1.0, 0.0)
    if inner_laws.CHANNELS in picks:  # Each channel population, per species, at its patch.
        k = p.channel_membranes
        permeant = p.channel_relative_permeability * p.channel_permeability * p.channel_abundance
        route = p.channel_active[None, :] & (permeant > 0)
        moved = xp.where(route, end.channel_transferred - start.channel_transferred, 0.0)
        share = 1e-3 * moved * drop[:, k]
        floor = -(factor * 1e-3) * terms[:, k] * xp.abs(moved)
        scale = scale + channel_to_membrane_sum(
            species_sum(1e-3 * terms[:, k] * xp.abs(moved), xp=xp), p, xp=xp
        )
        c_points = points("channel_transferred")
        flips = _reverses(c_points, xp=xp) & route
        bad = share < floor
        positive &= xp.all(~(bad & ~flips))
        swap = bad & flips  # [species, channel]
        if empty:  # FR-59 landing 2 (§5.2, §8): reversing mover at an empty row is refused.
            empty_c = row_empty[:, k] & route
            rev_c = _reverses_sign(c_points, xp=xp) & route
            positive &= xp.all(~(empty_c & (rev_c | swap)))
        trap = trapezoid("channel_dissipated_energy_pJ")
        heat["channel_dissipated_energy_pJ"] = xp.where(swap, trap, share)
        excess = excess + channel_to_membrane_sum(
            species_sum(xp.where(swap, trap - share, 0.0), xp=xp), p, xp=xp
        )
        cumulative = xp.abs(start.channel_transferred) + xp.abs(end.channel_transferred)
        moved_out = moved_out + channel_to_membrane(moved, p, xp=xp)
        size = size + channel_to_membrane(xp.abs(moved), p, xp=xp)
        held = held + channel_to_membrane(xp.where(route, cumulative, 0.0), p, xp=xp)
        carried = carried + channel_to_membrane(xp.where(route, 1.0, 0.0), p, xp=xp)
    if inner_laws.PUMPS in picks:  # Each Na/K pump, per patch.
        present = p.pump_present
        nu = xp.where(present[None, :], p.stoichiometry, 0.0)  # Inside change per forward cycle.
        xi = xp.where(present, end.pump_cycles - start.pump_cycles, 0.0)
        drive = xp.where(present, p.pump_drive, 0.0)
        share = -1e-3 * xi * (drive + species_sum(nu * drop, xp=xp))
        floor = -(factor * 1e-3) * (
            xp.abs(drive) + species_sum(xp.abs(nu) * terms, xp=xp)
        ) * xp.abs(xi)
        scale = scale + 1e-3 * (xp.abs(drive) + species_sum(xp.abs(nu) * terms, xp=xp)) * xp.abs(xi)
        p_points = points("pump_cycles")
        flips = _reverses(p_points, xp=xp) & present
        bad = share < floor
        positive &= xp.all(~(bad & ~flips))
        swap = bad & flips  # [membrane]
        if empty:  # FR-59 landing 2 (§5.2, §8): reversing pump at an empty row is refused.
            empty_p = xp.any(row_empty & (nu != 0), axis=0) & present
            rev_p = _reverses_sign(p_points, xp=xp) & present
            positive &= xp.all(~(empty_p & (rev_p | swap)))
        trap = trapezoid("pump_dissipated_energy_pJ")
        heat["pump_dissipated_energy_pJ"] = xp.where(swap, trap, share)
        excess = excess + xp.where(swap, trap - share, 0.0)
        cycled = -nu * xi[None, :]  # Each row's outward amount.
        moved_out, size = moved_out + cycled, size + xp.abs(cycled)
        held = held + xp.abs(nu) * (xp.abs(start.pump_cycles) + xp.abs(end.pump_cycles))[None, :]
        carried = carried + xp.where(nu != 0, 1.0, 0.0)
    # Raw sums at each row an exact mover moves (cells, and finite outside nodes: a held bath's
    # change is its supply): the shares' potential times the movers' net change, against the
    # row's exact change of G, as the faces' raw sums (D280).
    within = xp.asarray(True)
    for n0, n1, d0, d1, mu, volume, net, own, inputs, rows in (
        (ni0, ni1, i0, i1, mui, vi, -at_cells(moved_out), at_cells(size), at_cells(held),
         (at_cells(carried) > 0) & p.active[None, :]),
        (no0, no1, o0, o1, muo, vo, outside(moved_out), outside(size), outside(held),
         (outside(carried) > 0) & p.outside_active[None, :] & ~p.reservoir[None, :]),
    ):  # fmt: skip
        safe0, safe1 = xp.where(n0 > 0, n0, 1.0), xp.where(n1 > 0, n1, 1.0)
        g0 = xp.where(n0 > 0, n0 * (xp.log(safe0 / volume) - 1.0), 0.0)
        g1 = xp.where(n1 > 0, n1 * (xp.log(safe1 / volume) - 1.0), 0.0)
        residual = xp.abs(mu * net - (g1 - g0))
        bound = xp.abs(g0) + xp.abs(g1) + xp.abs(mu) * own
        bound = bound + xp.abs(mu) * (xp.abs(n0) + xp.abs(n1) + xp.abs(d0) + xp.abs(d1) + inputs)
        within &= xp.all(xp.where(rows, residual <= factor * bound, True))
    return heat, excess, scale, positive & within


def check_values(state, spec, steps=None, *, structure=None, layout=None):
    """The family's host checks (surface_pump.checked_rows) with the channel ledgers."""
    if layout is None:
        _, p = initial_values(spec, structure=structure)
    else:
        p = (
            layout
            if all(isinstance(v, np.ndarray) for v in layout)
            else type(layout)(*(np.asarray(v) for v in layout))
        )
    kinds = structure is not None and bool(
        structure.kinds or structure.forms_faces or exact_patches(structure)
    )  # FR-59: the identity's ledger is the structure's too.
    return first.checked_rows(
        state,
        spec,
        p,
        domain=domain_valid if structure is None else _bound_checks(structure).domain_valid,
        balances=partial(balances, structure=structure) if kinds else balances,
        magnitudes=partial(channel_magnitudes, structure=structure)
        if kinds
        else channel_magnitudes,
        dissipation=dissipation_fields(structure),
        steps=steps,
        ledgers=ledger_lists(structure),
    )


def dissipation_fields(structure):
    """The heat fields the dissipation check holds non-negative and non-decreasing per element,
    on the host and the device, in the structure's state order: @3's own *_dissipated_energy_pJ
    fields, and each declared kind's fields whose energy role is heat and monotone (seam D,
    §6.1: a declaration, else today's suffix rule, kind_registry.energy_role). A heat declared
    non-monotone stays among the energy flows but leaves this check; a stored field is a level,
    in neither."""
    if structure is None or not (structure.kinds or structure.forms_faces):
        return DISSIPATION_FIELDS
    own = set(STATE_AXES) | set(FORMS_STATE_AXES)  # The forms faces' heat is @3's own.
    roles = {}
    for kind in _kinds(structure):
        for name in kind.state_fields:
            roles[name] = kind_registry.energy_role(kind, name)
    out = []
    for k in kind_types(structure).STATE_AXES:
        if k in own:
            if k.endswith("_dissipated_energy_pJ"):
                out.append(k)
        elif (role := roles.get(k)) is not None and role.role == "heat" and role.monotone:
            out.append(k)
    return tuple(out)


# Device checks (cells.execution.vector_windows, execution/projective.py): check_values'
# tests per accepted row, compiled. They are the host tests with the same
# functions and bounds: domain_valid (channel laws and padding, gates in [0, 1],
# no gate state on gate-free leaks or padding, no transfer or heat on an absent
# route), every ledger of balances() with the channel transfers in the membrane
# total and their heat in the energy ledger, bounds from surface_pump.ledger_limits
# with channel_magnitudes, and every dissipation field, channels' included.
DEVICE_CHECKS = first.DEVICE_CHECKS
DEVICE_DIAGNOSTICS = first.DEVICE_DIAGNOSTICS
device_failure_message = first.device_failure_message
device_check_constants = first.device_check_constants
LEDGER_NAMES = ("LEDGERS", "LEDGER_DIAGNOSTICS", "ledger_limits", "ENERGY_RTOL")


@cache
def ledger_lists(structure):
    """The ledger protocol of a structure (docs/INNER_MODEL_V4_DESIGN.md §7.4 (p)): LEDGERS,
    LEDGER_DIAGNOSTICS, ledger_limits and ENERGY_RTOL, which the shared check paths read
    (surface_pump.checked_rows, surface_pump_checks.row_checks), with DEVICE_CHECKS and
    DEVICE_DIAGNOSTICS built from them. A structure whose kinds declare no ledger of their own
    has today's: @1's own objects, so its programs are unchanged. Each declared kind's own ledgers
    (E, CORE_SEAMS §7.3; InnerStructure.kind_ledgers) follow @1's ten, in the structure's order:
    their names and diagnostics, their bounds through ledger_limits (the kind's ledger_bounds) and
    their values through balances (the kind's ledger_terms under the same names), which the shared
    check paths take with no edit. None is the module's."""
    names = LEDGER_NAMES + ("DEVICE_CHECKS", "DEVICE_DIAGNOSTICS")
    if exact_patches(structure):  # FR-59: the identity's ledger (kinds are refused beside it).
        ledgers = (*first.LEDGERS, EXACT_LEDGER)
        diagnostics = (*first.LEDGER_DIAGNOSTICS, EXACT_DIAGNOSTIC)
        after = first.DEVICE_DIAGNOSTICS[len(first.LEDGER_DIAGNOSTICS) :]  # The two ratios.
        return SimpleNamespace(
            LEDGERS=ledgers,
            LEDGER_DIAGNOSTICS=diagnostics,
            ledger_limits=partial(_exact_ledger_limits, structure=structure),
            ENERGY_RTOL=first.ENERGY_RTOL,
            DEVICE_CHECKS=("domain", *ledgers, "dissipation"),
            DEVICE_DIAGNOSTICS=(*("max_" + k for k in diagnostics), *after),
            ENERGY_UNBOUND=True,  # Today's bound is no verdict on the raw ledger (ruling (iii)).
        )
    if structure is None or not structure.kind_ledgers:
        return SimpleNamespace(**{name: getattr(first, name) for name in names})
    own = [pair for _, pairs in structure.kind_ledgers for pair in pairs]
    ledgers = (*first.LEDGERS, *(ledger for ledger, _ in own))
    diagnostics = (*first.LEDGER_DIAGNOSTICS, *(diagnostic for _, diagnostic in own))
    after = first.DEVICE_DIAGNOSTICS[len(first.LEDGER_DIAGNOSTICS) :]  # The two ratios.
    return SimpleNamespace(
        LEDGERS=ledgers,
        LEDGER_DIAGNOSTICS=diagnostics,
        ledger_limits=partial(_kind_ledger_limits, structure=structure),
        ENERGY_RTOL=first.ENERGY_RTOL,
        DEVICE_CHECKS=("domain", *ledgers, "dissipation"),
        DEVICE_DIAGNOSTICS=(*("max_" + k for k in diagnostics), *after),
    )


def exact_identity_bound(row, p, steps, flows, *, xp=np):
    """B_K = 2.5 eps (K M_K + S_K), the rounding bound of the energy ledger less the recorded excess
    in an exact-alone world (the reviewer's form; the lead's ruling of 29 November 2026): K the
    row's accepted steps (at least 1), M_K X2's magnitude at the row, its energy flows and the
    tissue ledger's stored terms (execution/energy_check.stored_terms_abs), and S_K the shares'
    floor terms summed over the steps (EXACT_TERMS)."""
    from cells.execution.energy_check import stored_terms_abs

    magnitude = flows + stored_terms_abs(row, p, xp=xp)
    terms = entity_sum(getattr(row, EXACT_TERMS), axis=None, xp=xp)
    k = xp.maximum(steps, 1)
    return 2.5 * np.finfo(float).eps * (k * magnitude + terms)


def _exact_ledger_limits(
    row, p, tol, rtol, *, steps, magnitudes, xp=np, flow_fields=None, structure
):
    """surface_pump.ledger_limits, then the identity ledger's bound (EXACT_LEDGER): in an
    exact-alone world, exact_identity_bound; in a mixed world, today's energy bound."""
    flows, bounds = first.ledger_limits(
        row, p, tol, rtol, steps=steps, magnitudes=magnitudes, xp=xp, flow_fields=flow_fields
    )
    if structure.exact_alone:
        own = exact_identity_bound(row, p, steps, flows, xp=xp)
    else:
        own = bounds[first.LEDGERS.index("energy")]
    return flows, (*bounds, own)


def _kind_ledger_limits(
    row, p, tol, rtol, *, steps, magnitudes, xp=np, flow_fields=None, structure
):
    """surface_pump.ledger_limits, then each declared kind's own ledgers' bounds, its
    ledger_bounds(row, p, tol, steps, *, xp), in the structure's order (E, §7.3): functions of the
    row and the layout at check time, one per ledger."""
    flows, bounds = first.ledger_limits(
        row, p, tol, rtol, steps=steps, magnitudes=magnitudes, xp=xp, flow_fields=flow_fields
    )
    kinds = {kind_registry.qualified(kind.kind_id): kind for kind in _kinds(structure)}
    extra = []
    for kind_id, pairs in structure.kind_ledgers:
        own = tuple(
            kinds[kind_registry.qualified(kind_id)].ledger_bounds(row, p, tol, steps, xp=xp)
        )
        if len(own) != len(pairs):
            raise ValueError(
                f"Kind {kind_id}'s ledger_bounds gives {len(own)} bounds for {len(pairs)} ledgers"
            )
        # A kind's bound that is not finite would admit any residual (|r| > NaN or +inf is
        # false): it becomes -inf, which no residual passes, on the host and the device (the
        # fourth review's finding 2). An operator's and @1's own bounds are not mapped: the gap
        # that leaves on the device is stated at surface_pump_checks.row_checks' comparison.
        extra.extend(xp.where(xp.isfinite(bound), bound, -xp.inf) for bound in own)
    return flows, (*bounds, *extra)


def device_balances(state, p, *, structure=None, keep_total_pair=False, keep_outside_pair=False):
    """balances() with jax.numpy: the same channel terms, then @2's, in the same order."""
    total = state.membrane_transferred + channel_to_membrane(state.channel_transferred, p, xp=jnp)
    result = second.device_balances(
        state._replace(membrane_transferred=total),
        p,
        keep_total_pair=True,
        keep_outside_pair=keep_outside_pair,
    )
    result["energy"] += entity_sum(
        species_sum(state.channel_dissipated_energy_pJ, xp=jnp), axis=None, xp=jnp
    )
    if forms_faces_declared(structure):
        _fold_forms_ledgers(result, state, p, xp=jnp)
    if structure is not None and structure.kinds:
        _fold_kind_ledgers(
            result, state, p, _kinds(structure), xp=jnp, ledgers=structure.kind_ledgers
        )
    if exact_patches(structure):  # FR-59: the energy ledger less the recorded excess, last.
        excess = entity_sum(getattr(state, EXACT_EXCESS), axis=None, xp=jnp)
        result[EXACT_LEDGER] = result["energy"] - excess
    if not keep_total_pair:
        finalize_total(result)
    if not keep_outside_pair:
        finalize_outside(result)
    return result


def device_checks(previous, row, p, constants, steps, *, structure=None, margins=False):
    """check_values' tests for one accepted row on the device: (failed, diagnostics).

    steps is the row's accepted-step count, the host check's value for that row.
    margins=True also returns each ledger's ratio to its bound (row_checks).
    """
    from cells.models.surface_pump_checks import row_checks

    kinds = structure is not None and bool(
        structure.kinds or structure.forms_faces or exact_patches(structure)
    )  # FR-59: the identity's ledger is the structure's too.
    return row_checks(
        previous,
        row,
        p,
        constants,
        steps,
        domain_valid=domain_valid if structure is None else _bound_checks(structure).domain_valid,
        balances=partial(device_balances, structure=structure) if kinds else device_balances,
        limits=ledger_lists(structure).ledger_limits,
        magnitudes=partial(channel_magnitudes, structure=structure)
        if kinds
        else channel_magnitudes,
        dissipation=dissipation_fields(structure),
        ledgers=ledger_lists(structure),
        margins=margins,
    )


OBSERVATION_FIELDS = second.OBSERVATION_FIELDS
Observations = make_dataclass(
    "SurfacePumpChannelObservations", [(k, np.ndarray) for k in OBSERVATION_FIELDS], frozen=True
)

# ------------------------------------------------------------------ field roles (B1, seam B)
# docs/CORE_SEAMS_DESIGN.md §4.2: each per-entity field declares its partition role, and the
# lifecycle (close, split, retire and open) is implemented once for every role:
# - extensive: divided by the host's fraction with the anchor rule, so the daughters sum to the
#   parent exactly; padded at retirement (its amount went to the daughters);
# - intensive: copied at a split; padded at retirement;
# - history: each daughter starts from 0; at retirement it moves into the closer's record, which
#   adjust_inner adds back;
# - structural: as declared at a split (law, host, ends); padded with its fill at retirement.
# Every padded value of @3's is 0 (the adapter's PADDED_FIELDS; a closed contact's gate), so no
# fill is declared. @3's own fields take these roles in place of the partition's hand-written
# lists: every state field, and the per-entity layout fields that the lifecycle splits, copies or
# pads today. These are host-side declarations: no program reads them.
ROLES = ("extensive", "intensive", "history", "structural")
FIELD_ROLES = MappingProxyType(
    {
        # State.
        "amount_increment": "extensive",  # The partition's carriers move its charge mismatch.
        "extracellular_amount_increment": "extensive",
        "membrane_transferred": "history",
        "junction_transferred": "history",
        "face_transferred": "history",
        "reservoir_supplied": "history",
        "membrane_dissipated_energy_pJ": "history",
        "junction_dissipated_energy_pJ": "history",
        "face_dissipated_energy_pJ": "history",
        "electrode_charge_transferred_C": "history",
        "reservoir_work_pJ": "history",
        "electrode_work_pJ": "history",
        # A closed slot keeps the code-0 law's gate update (docs/INNER_MODEL_V4_DESIGN.md §7.4
        # (b), (o)): its fill is that padding's, until an explicit absent marker.
        "channel_gate": "intensive",
        "channel_transferred": "history",
        "channel_dissipated_energy_pJ": "history",
        "junction_gate": "intensive",  # A closed contact holds 0.
        "pump_cycles": "history",
        "pump_dissipated_energy_pJ": "history",
        "metabolic_work_pJ": "history",
        "calcium_pump_cycles": "history",
        "calcium_pump_dissipated_energy_pJ": "history",
        "calcium_metabolic_work_pJ": "history",
        # Layout: the anchors the partition splits (volume, amounts, charge, area, capacitance,
        # contact area) and the pumps' per-patch capacities (composition's level (a)).
        "volume": "extensive",
        "amount_reference": "extensive",
        "initial_cell_charge_C": "extensive",
        "extracellular_volume": "extensive",
        "extracellular_amount_reference": "extensive",
        "initial_outside_charge_C": "extensive",
        "membrane_area": "extensive",
        "membrane_capacitance": "extensive",
        "pump_capacity": "extensive",
        "calcium_pump_capacity": "extensive",
        "junction_area": "extensive",
        # Layout copied at a split. A population takes its patch's fraction through the patch's
        # area: its abundance and permeability are copied.
        "membrane_permeability": "intensive",
        "channel_abundance": "intensive",
        "channel_permeability": "intensive",
        "channel_relative_permeability": "intensive",
        "junction_permeability": "intensive",
        "junction_threshold_voltage": "intensive",
        "junction_minimum": "intensive",  # A closed contact's minimum open fraction is 0.
        # Layout as declared: laws, hosts and ends.
        "channel_laws": "structural",  # Padded with code 0, the padding code.
        "channel_membranes": "structural",
        "membrane_cell": "structural",
        "membrane_outside": "structural",
        "junction_sender": "structural",
        "junction_receiver": "structural",
        "pump_present": "structural",
        "calcium_pump_present": "structural",
    }
)


# ------------------------------------------------------------------ the run view's declarations
# docs/RUN_VIEW_DESIGN.md §3 (D154), in the operator contract's forms: host-side metadata read
# only by the run-view writer (cells/records/run_view.py), so none changes a program, a binding or a
# checkpoint. They replace the writer's interim table for cells.model.resolved_pump_tissue@3. Each state
# field and observation column has its unit, record kind and layer; each readout its axes (the
# state's are STATE_AXES). Orientations name the roles of the record's entity set: a flow's
# {from, to} (which way a positive value moves) or a difference's {plus, minus} (plus less
# minus). The core's owner confirmed them from the code (core-next, 16 November 2026):
# numerics/surface_transport.transport takes a membrane's voltage as its cell's potential less
# its outside node's and a junction's as its sender's less its receiver's, and its positive route
# flux runs sender -> receiver, a membrane's cell -> outside node; surface_tissue.balances books
# membrane_transferred out of the cell into the node, junction and face transfers out of the
# sender into the receiver, and reservoir supply into the held node; surface_pump_v2.balances
# subtracts stoichiometry x cycles (inward-positive per cycle) from the membrane total.
_CONFIRMED = "the core's owner, from the code (core-next, 16 November 2026)"


def _flow(origin, target, says):
    return MappingProxyType({"from": origin, "to": target, "says": says, "confirmed": _CONFIRMED})


def _difference(plus, minus, says):
    return MappingProxyType({"plus": plus, "minus": minus, "says": says, "confirmed": _CONFIRMED})


_OUTWARD = _flow(
    "inside", "outside", "a positive amount leaves the patch's cell for its outside node"
)
_MEMBRANE_FLUX = _flow(
    "inside",
    "outside",
    "a positive amount leaves the patch's cell for its outside node; a declared kind's conversion "
    "at P (cells.kind.transporter@1, chemistry at P) appears as its forms crossing in opposite "
    "directions, the electron's charge written in them, so the patch's current is the charge the "
    "field sees",
)
_CHANNEL_OUTWARD = _flow(
    "inside",
    "outside",
    "a positive amount leaves the cell of the population's patch for that patch's outside node; "
    "the material balance adds it into the patch's total",
)
_SENDER_TO_RECEIVER = _flow(
    "sender", "receiver", "a positive amount leaves the sender for the receiver"
)
_PUMP_INWARD = _flow(
    "outside",
    "inside",
    "pump cycles are inward-positive: a positive cycle moves each moved row's per-cycle count "
    "(the law's moves, by role, signed) from the patch's outside node into its cell",
)
_SUPPLY = _flow(
    "exterior", "node", "a positive amount is supplied into the held outside node from beyond"
)
_MEMBRANE_VOLTAGE = _difference(
    "inside",
    "outside",
    "the potential of the patch's cell less that of its outside node: positive when the cell is "
    "at the higher potential",
)
_JUNCTION_VOLTAGE = _difference(
    "sender",
    "receiver",
    "the potential of the junction's sender cell less that of its receiver: positive when the "
    "sender is at the higher potential",
)
VIEW_LAYERS = (
    MappingProxyType(
        {"id": "membrane", "label": "Membrane voltage and ions", "representation": "simulated"}
    ),
    MappingProxyType(
        {
            "id": "channels",
            "label": "Channel populations and junction gates",
            "representation": "modelled",
        }
    ),
    MappingProxyType({"id": "pumps", "label": "Pump populations", "representation": "modelled"}),
)
# field: (unit, record kind, layer, readout axes or None for a state field, orientation or None)
_VIEW_TABLE = {
    # State.
    "amount_increment": ("fmol", "amount", "membrane", None, None),
    "extracellular_amount_increment": ("fmol", "amount", "membrane", None, None),
    "membrane_transferred": ("fmol", "cumulative", "membrane", None, _OUTWARD),
    "junction_transferred": ("fmol", "cumulative", "membrane", None, _SENDER_TO_RECEIVER),
    "face_transferred": ("fmol", "cumulative", "membrane", None, _SENDER_TO_RECEIVER),
    "reservoir_supplied": ("fmol", "cumulative", "membrane", None, _SUPPLY),
    "membrane_dissipated_energy_pJ": ("pJ", "cumulative", "membrane", None, None),
    "junction_dissipated_energy_pJ": ("pJ", "cumulative", "membrane", None, None),
    "face_dissipated_energy_pJ": ("pJ", "cumulative", "membrane", None, None),
    "electrode_charge_transferred_C": ("C", "cumulative", "membrane", None, None),
    "reservoir_work_pJ": ("pJ", "cumulative", "membrane", None, None),
    "electrode_work_pJ": ("pJ", "cumulative", "membrane", None, None),
    "channel_gate": ("1", "level", "channels", None, None),
    "channel_transferred": ("fmol", "cumulative", "channels", None, _CHANNEL_OUTWARD),
    "channel_dissipated_energy_pJ": ("pJ", "cumulative", "channels", None, None),
    "junction_gate": ("1", "level", "channels", None, None),
    "pump_cycles": ("fmol", "cumulative", "pumps", None, _PUMP_INWARD),
    "pump_dissipated_energy_pJ": ("pJ", "cumulative", "pumps", None, None),
    "metabolic_work_pJ": ("pJ", "cumulative", "pumps", None, None),
    "calcium_pump_cycles": ("fmol", "cumulative", "pumps", None, _PUMP_INWARD),
    "calcium_pump_dissipated_energy_pJ": ("pJ", "cumulative", "pumps", None, None),
    "calcium_metabolic_work_pJ": ("pJ", "cumulative", "pumps", None, None),
    # Readouts.
    "amount": ("fmol", "amount", "membrane", ("species", "cell_slot"), None),
    "extracellular_amount": ("fmol", "amount", "membrane", ("species", "extracellular_slot"), None),
    "cell_potential_V": ("V", "level", "membrane", ("cell_slot",), None),
    "extracellular_potential_V": ("V", "level", "membrane", ("extracellular_slot",), None),
    "membrane_voltage_V": ("V", "level", "membrane", ("membrane_slot",), _MEMBRANE_VOLTAGE),
    "junction_voltage_V": ("V", "level", "membrane", ("edge_slot",), _JUNCTION_VOLTAGE),
    "membrane_flux_fmol_s": (
        "fmol/s",
        "rate",
        "membrane",
        ("species", "membrane_slot"),
        _MEMBRANE_FLUX,
    ),
    "junction_flux_fmol_s": (
        "fmol/s",
        "rate",
        "membrane",
        ("species", "edge_slot"),
        _SENDER_TO_RECEIVER,
    ),
    "face_flux_fmol_s": (
        "fmol/s",
        "rate",
        "membrane",
        ("species", "face_slot"),
        _SENDER_TO_RECEIVER,
    ),
    "reservoir_supply_fmol_s": (
        "fmol/s",
        "rate",
        "membrane",
        ("species", "extracellular_slot"),
        _SUPPLY,
    ),
    "electrode_charge_C": ("C", "amount", "membrane", ("extracellular_slot",), None),
    "electrode_current_A": ("A", "rate", "membrane", ("extracellular_slot",), None),
    "reservoir_power_pJ_s": ("pJ/s", "rate", "membrane", ("world",), None),
    "electrode_power_pJ_s": ("pJ/s", "rate", "membrane", ("world",), None),
    "charge_residual_C": ("C", "level", "membrane", ("field_node",), None),
    "component_current_residual_A": ("A", "rate", "membrane", ("floating_component",), None),
    "energy_balance_pJ_s": ("pJ/s", "rate", "membrane", ("world",), None),
    "membrane_availability": ("1", "level", "membrane", ("membrane_slot",), None),
    "junction_availability": ("1", "level", "channels", ("edge_slot",), None),
    "channel_flux_fmol_s": (
        "fmol/s",
        "rate",
        "channels",
        ("species", "channel_slot"),
        _CHANNEL_OUTWARD,
    ),
    "channel_targets": ("1", "level", "channels", ("gate", "channel_slot"), None),
    "channel_tau_s": ("s", "level", "channels", ("gate", "channel_slot"), None),
    "pump_cycle_rate_fmol_s": ("fmol/s", "rate", "pumps", ("membrane_slot",), _PUMP_INWARD),
    "pump_affinity_J_mol": ("J/mol", "level", "pumps", ("membrane_slot",), None),
    "metabolic_power_pJ_s": ("pJ/s", "rate", "pumps", ("membrane_slot",), None),
    "channel_availability": ("1", "level", "channels", ("channel_slot",), None),
    "pump_availability": ("1", "level", "pumps", ("membrane_slot",), None),
    "calcium_pump_cycle_rate_fmol_s": ("fmol/s", "rate", "pumps", ("membrane_slot",), _PUMP_INWARD),
    "calcium_pump_affinity_J_mol": ("J/mol", "level", "pumps", ("membrane_slot",), None),
    "calcium_metabolic_power_pJ_s": ("pJ/s", "rate", "pumps", ("membrane_slot",), None),
    "calcium_pump_availability": ("1", "level", "pumps", ("membrane_slot",), None),
}
UNITS = MappingProxyType({k: v[0] for k, v in _VIEW_TABLE.items()})
RECORD_KINDS = MappingProxyType({k: v[1] for k, v in _VIEW_TABLE.items()})
RECORD_LAYERS = MappingProxyType({k: v[2] for k, v in _VIEW_TABLE.items()})
OBSERVATION_AXES = MappingProxyType({k: v[3] for k, v in _VIEW_TABLE.items() if v[3] is not None})
ORIENTATION = MappingProxyType({k: v[4] for k, v in _VIEW_TABLE.items() if v[4] is not None})
VIEW_AXIS_SETS = MappingProxyType({})  # A kind's axis that maps to an existing view set.
# Records that are residuals of the step's own balances, each with its own tolerance, apart from
# the physical records (the run view's loop closure measure, FR-11): the field solve's charge
# residual (CHARGE_ATOL_C + CHARGE_RTOL x scale) and the floating components' current residual
# (the Newton target or the attainable floor), both held by the step, and the stage energy-rate
# balance, zero to rounding (§7.4 (m)).
RECORD_DIAGNOSTICS = ("charge_residual_C", "component_current_residual_A", "energy_balance_pJ_s")
# {increment field: its reference layout field}: a stored amount is reference + increment.
RECORD_REFERENCES = MappingProxyType(
    {
        "amount_increment": "amount_reference",
        "extracellular_amount_increment": "extracellular_amount_reference",
    }
)
_VIEW_MAPS = ("UNITS", "OBSERVATION_AXES", "RECORD_KINDS", "ORIENTATION", "RECORD_LAYERS")
_RECORD_ROLES = ("RECORD_DIAGNOSTICS", "RECORD_REFERENCES")
# FR-50 phase 2: @3's own one-way records in the run view, on their pair set (one_way_view_set),
# whose roles name each pair's two ends: field -> (unit, record kind, orientation or None).
_ONE_WAY_ORIGIN = (
    "the end its net record's positive direction leaves: a membrane patch's or a channel "
    "population's cell, a junction's or a face's sender"
)
_ONE_WAY_DESTINATION = (
    "the end that direction enters: the patch's outside node, the junction's or the face's receiver"
)
ONE_WAY_VIEW = MappingProxyType(
    {
        "one_way_forward_fmol": (
            "fmol",
            "cumulative",
            _flow(
                "origin",
                "destination",
                "a positive amount crossed in the pair's net record's "
                "positive direction, its row's",
            ),  # fmt: skip
        ),
        "one_way_backward_fmol": (
            "fmol",
            "cumulative",
            _flow(
                "destination",
                "origin",
                "a positive amount crossed against the pair's net "
                "record's positive direction, its row's",
            ),  # fmt: skip
        ),
        "one_way_gap_relative": ("1", "level", None),
    }
)
ONE_WAY_NOTES = MappingProxyType(
    {
        "one_way_forward_fmol": "the cumulative one-way amount of each declared pair (an entity of "
        "@3's and a species row, one_way_records) in its net record's positive direction: the "
        "trapezoid of the step's two ends' one-way fluxes, or the Euler IMEX's start, closed to "
        "the booked net by the shared rule (numerics/one_way_split.py: the gap on the larger "
        "amount, clamped at zero). Forward less backward "
        "is the net record's change at rounding; the records are the declared laws' one-way "
        "fluxes, which follow their independence assumption (FR-50)",
        "one_way_backward_fmol": "as one_way_forward_fmol, against the net record's positive "
        "direction",
        "one_way_gap_relative": "the running maximum over the steps of |g| / max(F_t + B_t, |g|), "
        "the step rule's gap to the booked net measured before its correction, in [0, 1]; 2.0 "
        "marks a step whose end could not be solved, whose records were kept (FR-50)",
    }
)


# FR-59's landing 1: the recorded excess in the run view, its patch's own record.
EXACT_VIEW = MappingProxyType(
    {EXACT_EXCESS: ("pJ", "cumulative", "membrane"), EXACT_TERMS: ("pJ", "cumulative", "membrane")}
)
EXACT_NOTES = MappingProxyType(
    {
        EXACT_EXCESS: "the exact charged booking's recorded excess, per patch "
        f"({EXACT_FREE_ENERGY_HEAT} on @3's membranes, channels or pumps; FR-59): the sum over "
        "the steps of the trapezoid booked by a mover that reversed within a step and whose exact "
        "share fell below its floor, less that share (the lead's ruling L1 (c), D430). Zero where "
        "no such step occurred. Where every mover books exactly, the energy ledger's residual "
        "equals its sum to rounding. It is a record the booking keeps, neither a heat nor a work",
        EXACT_TERMS: "the exact charged booking's floor terms, per patch: the sum over the steps "
        "of each exact share's terms on the patch's movers, (|mu-bar_in| + |mu-bar_out| + 2) RT "
        "+ |z F V-bar| per moved fmol and a pump's drive and stoichiometry beside them, in pJ "
        "(FR-59). It is S_K of the rounding bound that holds the energy ledger less the recorded "
        "excess where every mover books exactly; a record, neither a heat nor a work"
    }
)
EMPTY_ROW_NOTES = MappingProxyType(
    {
        "pump_affinity_J_mol": "NaN at patches where any of the pump's four ion rows is 0 "
        "(initially_empty, FR-59 landing 2): no finite electrochemical affinity exists at c = 0; "
        "finite once all four ion rows are positive",
        "energy_balance_pJ_s": "NaN at observed rows where any declared initially_empty row is 0 "
        "(FR-59 landing 2): instantaneous chemical free-energy and dissipation rates diverge as "
        "ln(1/c), while integrated step heats and ledgers remain finite; finite once all rows are "
        "positive",
    }
)


def one_way_view_set(structure):
    """The run view's set of @3's own one-way record pairs (FR-50 phase 2): one ID per pair,
    entity kind:entity ID:species ID, in the structure's order, the species each carries, its
    entity kind and the entity it is at, and the roles its two records' orientations name."""
    pairs = structure.one_way_records
    return {
        "id": ONE_WAY_PAIR_AXIS,
        "ids": [f"{kind}:{entity}:{species}" for kind, entity, species in pairs],
        "holds": "one-way record pair",
        "roles": {"origin": _ONE_WAY_ORIGIN, "destination": _ONE_WAY_DESTINATION},
        "carries": [species for _, _, species in pairs],
        "kinds": [kind for kind, _, _ in pairs],
        "at": [{kind: entity} for kind, entity, _ in pairs],
    }


def declares_view(structure):
    """Whether the structure's run-view declarations are other than the module's own (static):
    it declares kinds, FR-30's series gates, FR-51's block or FR-50's own one-way records, each of
    whose records view_declarations adds. InnerImplementation folds them in exactly there (D402:
    before, only where kinds were declared, so a blocked world without kinds lacked its unblocked
    fraction's record and the run view refused it)."""
    return bool(
        _kinds(structure)
        or series_junctions(structure)
        or block_declared(structure)
        or records_declared(structure)
        or exact_patches(structure)
        or empty_rows_declared(structure)
    )


def view_declarations(structure):
    """The run view's declarations for a structure (D154): @3's own, then each declared kind's
    KindView entries for the fields its structure's types hold, its layers and its axis sets, its
    residual records (RECORD_DIAGNOSTICS) and its increments' references (RECORD_REFERENCES,
    where the reference is a field of the structure's layout), and the records of FR-30's gates,
    FR-51's block and FR-50's own one-way records where declared. A structure that declares none of
    these gets the module's own objects (declares_view)."""
    kinds = _kinds(structure)
    if not declares_view(structure):
        names = (*_VIEW_MAPS, "VIEW_LAYERS", "VIEW_AXIS_SETS", *_RECORD_ROLES)
        return {name: globals()[name] for name in names}
    types = kind_types(structure)
    present = {*types.STATE_TYPE._fields, *types.OBSERVATION_FIELDS}
    merged = {name: dict(globals()[name]) for name in _VIEW_MAPS}
    if series_junctions(structure):  # FR-30: the gates' factors; junction_gate, their product.
        for name, value in zip(("UNITS", "RECORD_KINDS", "RECORD_LAYERS"),
                               ("1", "level", "channels"), strict=True):  # fmt: skip
            merged[name][SERIES_GATES] = value
    layers, axis_sets = list(VIEW_LAYERS), {}
    diagnostics, references = list(RECORD_DIAGNOSTICS), dict(RECORD_REFERENCES)
    for kind in kinds:
        view = kind.view
        if view is None:
            continue
        parts = (
            view.units,
            view.observation_axes,
            view.record_kinds,
            view.orientation,
            view.record_layers,
        )
        for name, part in zip(_VIEW_MAPS, parts, strict=True):
            merged[name] |= {k: v for k, v in part.items() if k in present}
        known = {layer["id"] for layer in layers}
        layers += [MappingProxyType(dict(x)) for x in view.view_layers if x["id"] not in known]
        axis_sets |= dict(view.axis_sets)
        diagnostics += [k for k in view.record_diagnostics if k in present and k not in diagnostics]
        references |= {
            k: v
            for k, v in view.record_references.items()
            if k in present and v in types.LAYOUT_TYPE._fields
        }
    notes = dict(RECORD_NOTES)
    if routes_into_channels(structure):  # B1's door into @3, with FR-34's effective record.
        notes["channel_availability"] = ROUTED_CHANNEL_NOTE
        notes[EFFECTIVE_AVAILABILITY] = EFFECTIVE_AVAILABILITY_NOTE
        declared = ("1", "level", "channels", ("channel_slot",))
        for name, value in zip(("UNITS", "RECORD_KINDS", "RECORD_LAYERS", "OBSERVATION_AXES"),
                               declared, strict=True):  # fmt: skip
            merged[name][EFFECTIVE_AVAILABILITY] = value
    if block_declared(structure):  # FR-51: the unblocked fraction's record.
        notes[UNBLOCKED_FRACTION] = UNBLOCKED_FRACTION_NOTE
        declared = ("1", "level", "channels", ("channel_slot",))
        for name, value in zip(("UNITS", "RECORD_KINDS", "RECORD_LAYERS", "OBSERVATION_AXES"),
                               declared, strict=True):  # fmt: skip
            merged[name][UNBLOCKED_FRACTION] = value
    if records_declared(structure):  # FR-50 phase 2: @3's own one-way records (state fields).
        for name, (unit, kind, sign) in ONE_WAY_VIEW.items():
            merged["UNITS"][name], merged["RECORD_KINDS"][name] = unit, kind
            merged["RECORD_LAYERS"][name] = "membrane"
            if sign is not None:
                merged["ORIENTATION"][name] = sign
        notes |= ONE_WAY_NOTES
    if exact_patches(structure):  # FR-59's landing 1: the recorded excess (a state field).
        for name, (unit, kind, layer) in EXACT_VIEW.items():
            merged["UNITS"][name], merged["RECORD_KINDS"][name] = unit, kind
            merged["RECORD_LAYERS"][name] = layer
        notes |= EXACT_NOTES
    if empty_rows_declared(structure):  # FR-59's landing 2: NaN notes on singular rate columns.
        notes |= EMPTY_ROW_NOTES
    out = {name: MappingProxyType(value) for name, value in merged.items()}
    return out | dict(
        VIEW_LAYERS=tuple(layers),
        VIEW_AXIS_SETS=MappingProxyType(axis_sets),
        RECORD_DIAGNOSTICS=tuple(diagnostics),
        RECORD_REFERENCES=MappingProxyType(references),
        RECORD_NOTES=MappingProxyType(notes),
    )


# Notes a record carries, in the model's own words (its summary's membrane_transfer_ledger).
RECORD_NOTES = MappingProxyType(
    {
        "membrane_transferred": "the passive membrane routes only. A patch's total in the "
        "material balance is the balance's own sum: this record plus channel_transferred of its "
        "populations, less each pump's per-cycle rows times its cycles (pump_cycles); the pump is "
        "a separate term, never in this record",
    }
)


# B1's door (docs/CORE_SEAMS_DESIGN.md §4.3): what channel_availability records where a population
# declares factors, and FR-34's record of the value its flux runs at.
ROUTED_CHANNEL_NOTE = (
    "the held availability, before the routing door: the control @3 receives, which in a "
    "composite is its control view (the operators' factors and writes, as held_schedules holds "
    "them), never the composite's stored controls. An operator's write to the availability "
    "enters here, through the held value; a population that declares factors runs, at every "
    "stage, at this times its sources' factors (a left fold in declared order), which enter "
    "through the door; their product, the value its flux follows, is "
    "channel_effective_availability"
)
EFFECTIVE_AVAILABILITY_NOTE = (
    "the effective availability, the value each population's flux runs at: the held "
    "availability (channel_availability: the control @3 receives, which carries an operator's "
    "writes and, in a composite, its control view's factors; never the composite's stored "
    "controls) times its sources' factors at the row's read state, a left fold in declared "
    "order (B1's door); recorded only where a population declares factors, since elsewhere it "
    "is channel_availability"
)


def row_unblocked_fraction(read, membrane_voltage, p, structure=None):
    """FR-51's readout at an observed row, on the host: each population's u at the row's read
    concentrations and patch voltages (channel_unblocked_fraction), at the V_ref its declared
    shift gives the block (FR-64; the structure's)."""
    ci, co = physical_amounts(read, p)
    ci = np.where(p.active, ci / p.volume, 1.0)
    co = np.where(p.outside_active, co / p.extracellular_volume, 1.0)
    voltage = channel_voltage(membrane_voltage, p, xp=np)
    return channel_block(ci, co, voltage, p, xp=np, structure=structure).u


_OBSERVE_HOST_CTX = ContextVar("cells_surface_pump_v3_observe_ctx", default=None)
_EMPTY_OBS_SCHEMA_CACHE: dict = {}
_EMPTY_OBS_SCHEMA_LIMIT = 256


def _array_sig(v):
    if isinstance(v, np.ndarray):
        return (v.shape, v.dtype)
    shape = getattr(v, "shape", None)
    dtype = getattr(v, "dtype", None)
    if shape is not None and dtype is not None:
        return (tuple(shape), np.dtype(dtype))
    arr = np.asarray(v)
    return (arr.shape, arr.dtype)


def _empty_obs_schema_key(obs_cls, history, layout, kinds):
    try:
        key = (
            obs_cls,
            tuple((shape[1:], dtype) for shape, dtype in (_array_sig(v) for v in history)),
            tuple(_array_sig(v) for v in layout),
            tuple(kind.readouts for kind in kinds),
        )
        hash(key)
        return key
    except TypeError:
        return None


def observe_history(times, history, layout, requested, spec, *, structure=None, controls=None):
    from cells.definitions.surface_pump_v3_spec import control_values

    requested = np.asarray(requested, dtype=float)
    if any(t not in times for t in requested):
        raise ConfigError("Resolved kinetic observations require accepted times")
    types = kind_types(structure) if structure is not None else TODAYS_TYPES
    kinds = _kinds(structure)
    schema_key = _empty_obs_schema_key(types.Observations, history, layout, kinds)
    if len(requested) == 0:
        schema = _EMPTY_OBS_SCHEMA_CACHE.get(schema_key) if schema_key is not None else None
        if schema is not None:
            return types.Observations(
                *(np.empty((0, *shape), dtype=dtype) for shape, dtype in schema)
            )
        p = type(layout)(*(np.asarray(v) for v in layout))
        sample = observe_history(
            times[:1],
            types.STATE_TYPE(*(v[:1] for v in history)),
            p,
            times[:1],
            spec,
            structure=structure,
        )
        return types.Observations(
            *(np.empty((0, *v.shape[1:]), dtype=v.dtype) for v in vars(sample).values())
        )
    p = type(layout)(*(np.asarray(v) for v in layout))
    explicit_controls = controls is not None
    if not explicit_controls:
        controls = control_values(spec, requested)
    elif len(controls) != len(types.Control._fields) or any(
        np.asarray(v).shape[0] != len(requested) for v in controls
    ):
        raise ConfigError("Resolved kinetic observation controls must match requested times")
    records = []
    for j, t in enumerate(requested):
        i = int(np.flatnonzero(times == t)[0])
        state, control = (
            types.STATE_TYPE(*(v[i] for v in history)),
            types.Control(*(v[j] for v in controls)),
        )
        observe_ctx = {}
        token = _OBSERVE_HOST_CTX.set(observe_ctx)
        try:
            w = readouts(state, control, p, xp=np, structure=structure)
        finally:
            _OBSERVE_HOST_CTX.reset(token)
        if not w.valid:
            raise NumericalError("Resolved kinetic observation domain invalid")
        v, n, r = w.field, p.active.size, w.field.rates
        read = (
            observe_ctx["read"]
            if "read" in observe_ctx
            else (_stage_read(state, p, kinds, xp=np)[0] if kinds else state)
        )
        routed = (
            observe_ctx["routed"]
            if "routed" in observe_ctx
            else (_route(structure, kinds, read, control, p, xp=np)[0] if kinds else control)
        )
        gated = (
            observe_ctx["gated"]
            if "gated" in observe_ctx
            else presence_gated(p, structure, xp=np)
        )
        records.append(
            (
                np.asarray(t),
                *state,
                *physical_amounts(state, p),
                v.potential_V[:n],
                v.potential_V[n:],
                r.membrane_voltage_V,
                r.junction_voltage_V,
                r.membrane_flux_fmol_s,
                r.junction_flux_fmol_s,
                r.face_flux_fmol_s,
                r.reservoir_supply_fmol_s,
                v.electrode_charge_C,
                v.electrode_current_A,
                np.atleast_1d(v.reservoir_power_pJ_s),
                np.atleast_1d(v.electrode_power_pJ_s),
                v.charge_residual_C,
                v.component_current_residual_A,
                np.atleast_1d(v.energy_balance_pJ_s),
                control.membrane,
                control.junction,
                w.channel_flux_fmol_s,
                w.channel_targets,
                w.channel_tau_s,
                w.derivative.pump_cycles,
                w.pump_affinity_J_mol,
                w.derivative.metabolic_work_pJ,
                control.channel,
                control.pump,
                w.derivative.calcium_pump_cycles,
                w.calcium_pump_affinity_J_mol,
                w.derivative.calcium_metabolic_work_pJ,
                control.calcium_pump,
                *(  # Rule (b): the kinds' readout columns follow today's.
                    column
                    for kind in kinds
                    if kind.readouts is not None
                    for column in kind.readouts(
                        state,
                        read,
                        v.potential_V,
                        routed,
                        gated,
                        xp=np,
                    )
                ),
                # FR-51: the unblocked fraction, where a population declares a block.
                *(
                    (row_unblocked_fraction(read, r.membrane_voltage_V, p, structure),)
                    if _has_block(p)
                    else ()
                ),
                # FR-34: the routed availability, where the door routes into @3's channels.
                *((routed.channel,) if routes_into_channels(structure) else ()),
            )
        )
    result = types.Observations(*(np.stack(v) for v in zip(*records, strict=True)))
    if not explicit_controls and schema_key is not None and schema_key not in _EMPTY_OBS_SCHEMA_CACHE:
        if len(_EMPTY_OBS_SCHEMA_CACHE) >= _EMPTY_OBS_SCHEMA_LIMIT:
            del _EMPTY_OBS_SCHEMA_CACHE[next(iter(_EMPTY_OBS_SCHEMA_CACHE))]
        _EMPTY_OBS_SCHEMA_CACHE[schema_key] = tuple(
            (v.shape[1:], v.dtype) for v in vars(result).values()
        )
    return result


def ensemble_voltage(state, layout, spec, time, *, structure=None):
    from cells.definitions.surface_pump_v3_spec import control_values

    controls = control_values(spec, [time])
    types = kind_types(structure) if structure is not None else TODAYS_TYPES
    control = types.Control(*(v[0] for v in controls))
    p = type(layout)(*(np.asarray(v) for v in layout))
    v = field_values(
        types.STATE_TYPE(*(np.asarray(v) for v in state)), control, p, xp=np, structure=structure
    )
    if not v.converged:
        raise NumericalError("Resolved kinetic ensemble endpoint invalid")
    return v.rates.membrane_voltage_V[p.membrane_active]


def summarize(history, diagnostics, spec):
    nak_laws = {m.pump.law for m in spec.model.membranes if m.pump is not None}
    pump_law = next(iter(nak_laws)) if len(nak_laws) == 1 else pump.LAW_ID
    empty = getattr(spec.model, INITIALLY_EMPTY_KEY, ())
    extra = (
        {
            INITIALLY_EMPTY_KEY: initially_empty_to_dict(empty),
            "undefined_at_empty_rows": ["pump_affinity_J_mol", "energy_balance_pJ_s"],
        }
        if empty
        else {}
    )
    return (
        tissue.summarize(history, diagnostics, spec)
        | {
            "model": MODEL_ID,
            "field_solver": spec.execution.field_solver,
            "time_integrator": spec.execution.solver,
            "gate_integrator": "rk4" if spec.execution.solver == "rk4" else GATE_INTEGRATOR_ID,
            "state_fields": list(STATE_TYPE._fields),
            "junction_law": SERIES_GATE_LAW_ID
            if declares_series_junctions(spec.model)
            else junction_gate.RELAXATION_LAW_ID,
            "pump_law": pump_law,
            "calcium_pump_law": calcium_atpase.LAW_ID,
            "channel_laws": {c.id: c.kinetic_law for c in spec.model.channels},
            "membrane_transfer_ledger": "baseline passive only; channel and pump ledgers separate",
            "junction_heat_booking": spec.model.junction_heat_booking,
        }
        | extra
    )


# ------------------------------------------------------------------ declared structure (D172)
# docs/INNER_MODEL_V4_DESIGN.md §7.4: what a definition declares is structure (Python values,
# never a parameter value); every value is a layout array. registry.get_model returns one
# implementation object per structure, cached, so equal structures share the object, its
# functions and their compiled executables. Its structure-dependent functions are this module's,
# bound once to the structure (keyword `structure`), so a program traces only the declared laws'
# kernels. The module's own names keep structure=None, today's dispatch over the full catalogue,
# for callers that have not moved to the object yet (the composite's adapter until it does).


_STRUCTURE_CACHE: dict = {}
_STRUCTURE_CACHE_LIMIT = 128


def _structure_cache_key(model):
    if (
        crossing_junctions is not _DEFAULT_CROSSING_JUNCTIONS
        or first.floating_nodes is not _DEFAULT_FLOATING_NODES
    ):
        return None
    if not (
        is_dataclass(model)
        and getattr(model, "__dataclass_params__", None) is not None
        and model.__dataclass_params__.frozen
    ):
        return None
    ops = getattr(model, "operators", ())
    if ops:
        from cells.operators import OPERATORS

        ops_key = tuple((d.law, getattr(OPERATORS.get(d.law), "CLOSES", None)) for d in ops)
    else:
        ops_key = ()
    try:
        key = (
            model,
            kind_registry.active()._state_key(),
            law_registry.active()._state_key(),
            ops_key,
        )
        hash(key)
        return key
    except TypeError:
        return None


def structure(model):
    """The InnerStructure of a parsed @3 (or composite) model block, on the host."""
    cache_key = _structure_cache_key(model)
    if cache_key is not None:
        cached = _STRUCTURE_CACHE.get(cache_key)
        if cached is not None:
            return cached
    codes = inner_laws.channel_codes()
    declared = sorted({c.kinetic_law for c in model.channels}, key=codes.__getitem__)
    pump_laws = {m.pump.law for m in model.membranes if m.pump is not None}
    pump_laws |= {m.calcium_pump.law for m in model.membranes if m.calcium_pump is not None}
    fuels = {
        p.metabolism.kind
        for m in model.membranes
        for p in (m.pump, m.calcium_pump)
        if p is not None
    }
    built = inner_laws.InnerStructure(
        declared_channel_laws=tuple(declared),
        junction_laws=tuple(sorted({j.law for j in model.junctions})),
        pump_laws=tuple(law for law in inner_laws.PUMP_LAWS if law in pump_laws),
        fuel_kinds=tuple(sorted(fuels)),
        junction_heat_booking=model.junction_heat_booking,
        padding_fill=_closes_slots(model),
        kinds=_kind_entries(model),
        routes=(routes := _routes(model)),
        heat_bookings=getattr(model, "heat_bookings", ()),  # Seam D (§6.1): () by default.
        free_amount_reads=_free_amount_reads(model),  # P1 (§17): () by default.
        kind_ledgers=_kind_ledgers(model),  # E (§7.3): () by default.
        junction_series_kinds=_series_kinds(model),  # FR-30 (D262): () by default.
        crossing_junctions=crossing_junctions(model),  # Fix (A) (D273): () by default.
        forms_faces=tuple(sorted(f.id for f in getattr(model, "forms_faces", ()))),  # () default.
        blocked_channels=tuple(sorted(c_id for _, c_id, _ in channel_blocks(model))),  # FR-51.
        block_modes=max((len(b.modes) for _, _, b in channel_blocks(model)), default=0),
        floating_nodes=bool(first.floating_nodes(model)),  # False by default (the charge rule).
        loops=_loops(model, routes),  # () by default (a factor's feedback).
        one_way_records=one_way_pairs(model),  # FR-50 phase 2: () by default.
        shifted_readers=shifted_readers(model),  # FR-64: () by default.
        exact_alone=_exact_alone(model),  # FR-59: False by default.
        initially_empty=getattr(model, INITIALLY_EMPTY_KEY, ()),  # FR-59 landing 2: () by default.
        buffered_held_baths=_buffered_held_baths(model),  # FR-80: False by default.
    )
    if cache_key is not None:
        if len(_STRUCTURE_CACHE) >= _STRUCTURE_CACHE_LIMIT:
            del _STRUCTURE_CACHE[next(iter(_STRUCTURE_CACHE))]
        _STRUCTURE_CACHE[cache_key] = built
    return built


def crossing_junctions(model):
    """Fix (A) (D273): the IDs, sorted, of a parsed model's junctions that join two capacitor
    components where at least one floats, from its topology as numerics/surface_field.bind reads
    it: a membrane joins its cell and its outside node into one component; a component holding a
    reservoir is held, the one holding the closure's gauge has a fixed offset, and every other
    floats. Host side and static; () for a world whose junctions all join held components."""
    cells = getattr(model, "cells", ())
    outside = getattr(model, "extracellular", ())
    parent = {node.id: node.id for node in (*cells, *outside)}

    def root(node):
        # Path halving: the same components and representatives as following the links, in
        # near-constant time. Without it, a bath shared by every membrane makes the links one
        # chain, and structure() (called by the windowed path's control and readout passes)
        # cost O(n^2) per call: 0.14 s on GJ-N1's 625-cell field (D317 (d)).
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for membrane in getattr(model, "membranes", ()):
        if membrane.inside in parent and membrane.outside in parent:
            parent[root(membrane.outside)] = root(membrane.inside)
    held = {root(node.id) for node in outside if getattr(node, "reservoir", False)}
    gauge = getattr(model, "gauge_reference", None)
    gauges = gauge if isinstance(gauge, tuple) else ((gauge,) if gauge is not None else ())
    fixed = held | {root(g) for g in gauges if g in parent}
    return tuple(
        sorted(
            j.id
            for j in getattr(model, "junctions", ())
            if j.sender in parent
            and j.receiver in parent
            and root(j.sender) != root(j.receiver)
            and (root(j.sender) not in fixed or root(j.receiver) not in fixed)
        )
    )


_DEFAULT_CROSSING_JUNCTIONS = crossing_junctions
_DEFAULT_FLOATING_NODES = first.floating_nodes


def field_is_decoupled_single_cell_multi_gauge(p):
    """Host static predicate: True iff @3 layout `p` binds a decoupled single-cell grounded
    multi-gauge topology with no forms faces."""
    if _has_forms(p):
        return False
    return field.is_decoupled_single_cell_multi_gauge(tissue.field_layout(p))


SERIES_RK4_REFUSAL = (
    f"{SERIES_GATE_LAW_ID} runs on the IMEX tableaux in v1 (D262): RK4 would integrate "
    "junction_gate apart from its gates, while the IMEX step sets it to their product at every "
    "stage"
)
SERIES_PROJECTIVE_REFUSAL = (
    f"{SERIES_GATE_LAW_ID} runs on the fine engine in v1 (D262): execution.projective's settling "
    "test reads one junction gate's kinetics"
)
SERIES_STRUCTURE_REFUSAL = (
    f"{SERIES_GATE_LAW_ID} runs in @3 alone in v1, through its structure's implementation "
    "(registry.get_model), which holds the gates; a path without that structure, a composite's or "
    "a water family's, would run them as one gate, so it refuses them (FR-30, D262)"
)


def series_initial_values(spec):
    """FR-30: (each gate's initial factor [series_gate, edge_slot], each gate's parameters
    [series_gate, SERIES_PARAMETER_SLOTS, edge_slot], zero-padded) of a series world's junctions;
    padded edge slots hold 0, as a closed contact's junction_gate does."""
    edges, gates = spec.execution.edge_capacity, series_gates.GATE_COUNT
    factors = np.zeros((gates, edges))
    parameters = np.zeros((gates, SERIES_PARAMETER_SLOTS, edges))
    for i, j in enumerate(spec.model.junctions):
        for k, g in enumerate(j.gates):
            factors[k, i] = g.initial
            parameters[k, : len(g.parameters), i] = g.parameters
    return factors, parameters


def series_parameters(p, kinds):
    """Each gate's parameters as its kind's NamedTuple of [edge_slot] arrays, from the layout."""
    out = []
    for k, kind in enumerate(kinds):
        names = series_parameter_type(kind)._fields
        values = [p.junction_series_parameters[k, n] for n in range(len(names))]
        out.append(series_parameter_type(kind)(*values))
    return tuple(out)


def series_parameter_type(kind):
    """A series gate kind's parameter type (the law's own)."""
    return {
        "threshold_relaxation": junction_gate.Parameters,
        "boltzmann_eyring": series_gates.BoltzmannEyring,
    }[kind]


# junction_gate equals its gates' product to this many ulps of 1 (it is computed from them).
SERIES_PRODUCT_ULPS = 8.0


def series_domain_valid(state, p, structure, *, xp=jnp):
    """FR-30: every active junction's gates in [their residual, 1], padding at 0, and
    junction_gate their product (S2: it is computed from them, never integrated)."""
    gates = getattr(state, SERIES_GATES)
    kinds = structure.junction_series_kinds
    parameters = series_parameters(p, kinds)
    valid = True
    for k, (kind, values) in enumerate(zip(kinds, parameters, strict=True)):
        inside = (gates[k] >= series_gates.residual_of(kind, values)) & (gates[k] <= 1)
        valid = valid & xp.all(xp.where(p.junction_active, inside, gates[k] == 0))
    product = series_gates.conductance(tuple(gates[k] for k in range(len(kinds))), xp=xp)
    product = xp.where(p.junction_active, product, 0.0)
    eps = SERIES_PRODUCT_ULPS * float(np.finfo(np.float64).eps)
    return valid & xp.all(xp.abs(state.junction_gate - product) <= eps)


def _series_kinds(model):
    """FR-30: the gate kinds of the junctions' cells.junction.junction_series_gates@1 (the parse holds every
    junction to one law and every series junction to one kind per gate), or ()."""
    series = [j for j in model.junctions if j.law == SERIES_GATE_LAW_ID]
    return tuple(g.kind for g in series[0].gates) if series else ()


def _kind_ledgers(model):
    """E's list (InnerStructure.kind_ledgers; CORE_SEAMS §7.3): each declared kind's own ledgers,
    ((kind ID, ((ledger, diagnostic), ...)), ...) in canonical (kind ID) order, read once from
    its declaration through the kind contract's kind_ledgers. Names only: values and bounds are
    the kind's ledger_terms and ledger_bounds at check time. A malformed hook result, or a name
    one of @1's ten ledgers or their diagnostics holds, refuses the definition, naming the kind."""
    registry, taken, out = kind_registry.active(), {*first.LEDGERS, *first.LEDGER_DIAGNOSTICS}, []
    for kind_id, declaration in sorted(getattr(model, "kinds", ()), key=lambda entry: entry[0]):
        try:
            pairs = kind_registry.kind_ledgers(registry.lookup(kind_id), declaration)
        except ValueError as error:
            raise ConfigError(f"Kind {kind_id}'s ledgers are refused: {error}") from error
        clash = sorted({name for pair in pairs for name in pair} & taken)
        if clash:
            raise ConfigError(
                f"Kind {kind_id}'s ledgers {clash} take names of @1's ledgers or diagnostics"
            )
        if pairs:
            out.append((kind_id, tuple(pairs)))
    return tuple(out)


def reads_free_amounts(row, laws):
    """Whether a stage row's third item names a law of `laws` (a law registry) that declares
    free_amounts (P1's selector, the binding owner's ruling (a) of 19 November 2026). A row with
    no third item, or one naming a law the registry does not hold (version 1's read,
    cells.kind.rapid_proton_buffer@1) or a law without free_amounts, keeps today's predictor."""
    return (
        len(row) == 3
        and row[2] in laws
        and getattr(laws.lookup(row[2]), "free_amounts", None) is not None
    )


def _free_amount_reads(model):
    """P1's switch (InnerStructure.free_amount_reads): the declared kinds, sorted, whose stage
    rows all name a law that declares free_amounts. _check_stage_rows refuses a read whose rows
    mix the two forms, and a free-amount read beside a read of today's form."""
    kinds, laws = kind_registry.active(), law_registry.active()
    out = []
    for kind_id, declaration in getattr(model, "kinds", ()):
        kind = kinds.lookup(kind_id)
        if kind.stage_read is None or kind.stage_rows is None:
            continue
        rows = tuple(tuple(row) for row in kind.stage_rows(declaration))
        if rows and all(reads_free_amounts(row, laws) for row in rows):
            out.append(kind_id)
    return tuple(sorted(out))


def _kind_entries(model):
    """((kind ID, structure entry), ...) of the declared kinds, from the active registry."""
    registry = kind_registry.active()
    entries = []
    for kind_id, declaration in getattr(model, "kinds", ()):
        kind = registry.lookup(kind_id)
        entries.append((kind_id, kind.structure_entry(declaration) if kind.structure_entry else ()))
    return tuple(entries)


def _closes_slots(model):
    """Whether a composite's operators close activity masks mid-run (contract CLOSES)."""
    declared = getattr(model, "operators", ())
    if not declared:
        return False
    from cells.operators import OPERATORS

    return any(OPERATORS[d.law].CLOSES for d in declared)


def moved_rows(model):
    """Every in-step mover of the inner model, by species (§7.4 (f), answer 6), on the host.

    {species: ((mover kind, law ID, entity IDs), ...)} for the species something moves inside
    @3's step: membrane and junction routes with nonzero permeability, faces with nonzero
    diffusivity, each declared channel law's permeant ions on its populations, and the pumps'
    transported ions on their patches. Today's pumps hold their fuel as parameters, so they move
    no fuel row; a species absent from the mapping is moved by nothing in the step.
    """
    movers = {s: [] for s in model.species_ids}
    forms_moved = {}
    if getattr(model, "forms_faces", ()):  # Each forms face's rows, its forms' ligands included.
        forms_moved = forms_law.moved_rows_of(model, forms_of_binders(model))

    def add(species, kind, law, entities):
        if entities:
            movers[species].append((kind, law, tuple(entities)))

    for row, s in enumerate(model.species_ids):
        route = inner_laws.MEMBRANE_ROUTE_LAW_ID
        add(s, "membrane", route, [m.id for m in model.membranes if m.permeability_m_per_s[row]])
        add(s, "junction", route, [j.id for j in model.junctions if j.permeability_m_per_s[row]])
        add(
            s,
            "face",
            inner_laws.FACE_ROUTE_LAW_ID,
            [f.id for f in model.faces if f.diffusivity_m2_per_s[row]],
        )
        add(  # The forms faces (their own entity set): each row they carry or a form carries.
            s,
            "face",
            inner_laws.FORMS_FACE_ROUTE_LAW_ID,
            [f.id for f in getattr(model, "forms_faces", ()) if s in forms_moved.get(f.id, ())],
        )
    for law in structure(model).declared_channel_laws:
        for s in model.species_ids:
            add(
                s,
                "channel",
                law,
                [
                    c.id
                    for c in model.channels
                    if c.kinetic_law == law
                    and any(i.species_id == s and i.relative_permeability for i in c.permeant_ions)
                ],
            )
    for s in model.species_ids:
        for law_id in inner_laws.NAK_PUMP_LAWS:
            add(
                s,
                "pump",
                law_id,
                [
                    m.id
                    for m in model.membranes
                    if m.pump and m.pump.law == law_id and s in m.pump.roles
                ],
            )
        add(
            s,
            "pump",
            calcium_atpase.LAW_ID,
            [m.id for m in model.membranes if m.calcium_pump and m.calcium_pump.role == s],
        )
    # §7.4 (k): each declared kind's moved rows, (species, node ID) pairs, or (species, node ID,
    # law ID) triples, grouped as (kind ID, law ID, (node IDs, ...)); the registry places each
    # node from the model's node lists (the operators stream's moved_in_step).
    registry = kind_registry.active()
    for kind_id, declaration in getattr(model, "kinds", ()):
        kind = registry.lookup(kind_id)
        if kind.moved_rows is None:
            continue
        grouped = {}
        for entry in kind.moved_rows(declaration):
            species, node, law = (*entry, kind_id) if len(entry) == 2 else entry
            grouped.setdefault((species, law), []).append(node)
        for (species, law), nodes in grouped.items():
            add(species, kind_id, law, nodes)
    return MappingProxyType({s: tuple(v) for s, v in movers.items() if v})


class KindTypes(NamedTuple):
    """The types of one set of declared kinds (§7.4 (j), schema A)."""

    STATE_AXES: object
    STATE_TYPE: object
    LAYOUT_TYPE: object
    FLOOR_LAYOUT_TYPE: object
    SPARSE_LAYOUT_TYPE: object
    Control: object
    OBSERVATION_FIELDS: tuple
    Observations: object


TODAYS_TYPES = KindTypes(
    STATE_AXES,
    STATE_TYPE,
    LAYOUT_TYPE,
    FLOOR_LAYOUT_TYPE,
    SPARSE_LAYOUT_TYPE,
    Control,
    OBSERVATION_FIELDS,
    Observations,
)


@cache
def _kind_types(
    fields,
    registry,
    series=False,
    forms=False,
    block=False,
    loops=False,
    records=False,
    shifts=False,
    exact=False,
    empty=False,
    buffered_bath=False,
):
    """fields: ((kind ID, the bound kind's KindFields), ...) in canonical order. Classes are cached
    by field set (§7.4 (j); (n) 5): structures whose kinds carry the same fields share them, and a
    kind bound to fields other than its static ones (a declaration-dependent variant) names its
    extra fields in the classes' deterministic names. series (FR-30, D262): the structure's
    junctions take cells.junction.junction_series_gates@1, whose gates are a state field (SERIES_GATES, after the
    kinds' state fields) and whose parameters a layout field (SERIES_PARAMETERS). forms: the
    structure declares forms faces, whose state fields (FORMS_STATE_AXES) follow those and whose
    layout fields (FORMS_LAYOUT_FIELDS) follow the others. block (FR-51): a population declares a
    block, whose layout fields (BLOCK_LAYOUT_FIELDS) follow those and whose readout column
    (UNBLOCKED_FRACTION) follows the kinds' readout columns. loops: a routed slot closes a loop on
    its own gate, whose layout fields (LOOP_LAYOUT_FIELDS) follow those (its kinds are in
    `fields`). records (FR-50 phase 2): the model declares @3's own one-way records, whose state
    fields (ONE_WAY_STATE_AXES) come last among the state fields and whose layout fields
    (ONE_WAY_LAYOUT_FIELDS) last among the layout's. shifts (FR-64): a population declares a
    voltage shift, whose layout fields (SHIFT_LAYOUT_FIELDS) follow the block's; it adds no state
    or control. exact (FR-59's landing 1): the structure picks the exact booking for @3's
    patches, channels or pumps, whose recorded excess (EXACT_STATE_AXES) follows the records among
    the state fields and the observation columns. empty (FR-59's landing 2): the structure
    declares initially_empty rows, whose boolean layout masks (EMPTY_LAYOUT_FIELDS) follow the
    other layout fields; it adds no state, control or observation column. buffered_bath (FR-80):
    a declared stage read holds rows on a held bath, whose equilibrium free-concentration layout
    fields (BUFFERED_BATH_LAYOUT_FIELDS) follow the other layout fields; it adds no state,
    control or observation column."""
    if (
        not fields
        and not series
        and not forms
        and not block
        and not records
        and not shifts
        and not exact
        and not empty
        and not buffered_bath
    ):
        return TODAYS_TYPES

    def label(kind_id, own):
        static = registry.lookup(kind_id)
        known = {*static.state_fields, *static.layout_fields, *static.control_fields}
        known |= set(static.readout_columns)
        names = (
            *(name for name, _ in own.state_axes),
            *own.layout_fields,
            *own.control_fields,
            *own.readout_columns,
        )
        extra = "".join("_" + name for name in names if name not in known)
        return "_" + re.sub(r"\W", "_", kind_id) + extra

    suffix = "".join(label(kind_id, own) for kind_id, own in fields)  # Deterministic.
    suffix += "_" + SERIES_GATES if series else ""
    suffix += "_forms_faces" if forms else ""
    suffix += "_channel_block" if block else ""
    suffix += "_voltage_shift" if shifts else ""
    suffix += "_feedback_loops" if loops else ""
    suffix += "_one_way_records" if records else ""
    suffix += "_exact_heat" if exact else ""
    suffix += "_empty_rows" if empty else ""
    suffix += "_buffered_bath" if buffered_bath else ""
    axes = dict(STATE_AXES)
    for kind_id, own in fields:
        for name, name_axes in own.state_axes:  # Not `field`: the field-solver module's name.
            if name in axes:
                raise ValueError(f"Kind {kind_id}'s state field {name} is already declared")
            axes[name] = list(name_axes)
    series_state = (SERIES_GATES,) if series else ()
    if series:
        axes[SERIES_GATES] = list(SERIES_GATES_AXES)
    forms_state = tuple(FORMS_STATE_AXES) if forms else ()
    for name in forms_state:
        axes[name] = list(FORMS_STATE_AXES[name])
    records_state = tuple(ONE_WAY_STATE_AXES) if records else ()
    for name in records_state:
        axes[name] = list(ONE_WAY_STATE_AXES[name])
    exact_state = tuple(EXACT_STATE_AXES) if exact else ()
    for name in exact_state:
        axes[name] = list(EXACT_STATE_AXES[name])
    state = NamedTuple("SurfacePumpChannelState" + suffix, [(k, object) for k in axes])
    layout_extra = [name for _, own in fields for name in own.layout_fields]
    layout_extra += [SERIES_PARAMETERS] if series else []
    layout_extra += list(FORMS_LAYOUT_FIELDS) if forms else []
    layout_extra += list(BLOCK_LAYOUT_FIELDS) if block else []
    layout_extra += list(SHIFT_LAYOUT_FIELDS) if shifts else []
    layout_extra += list(LOOP_LAYOUT_FIELDS) if loops else []
    layout_extra += list(ONE_WAY_LAYOUT_FIELDS) if records else []
    layout_extra += list(EMPTY_LAYOUT_FIELDS) if empty else []
    layout_extra += list(BUFFERED_BATH_LAYOUT_FIELDS) if buffered_bath else []
    layout = NamedTuple(
        "SurfacePumpChannelLayout" + suffix,
        [(k, object) for k in (*LAYOUT_TYPE._fields, *layout_extra)],
    )
    floor = NamedTuple(
        "SurfacePumpChannelFloorLayout" + suffix,
        [(k, object) for k in (*FLOOR_LAYOUT_TYPE._fields, *layout_extra)],
    )
    sparse = NamedTuple(
        "SurfacePumpChannelSparseLayout" + suffix,
        [(k, object) for k in (*SPARSE_LAYOUT_TYPE._fields, *layout_extra)],
    )
    control = NamedTuple(
        "SurfacePumpChannelControl" + suffix,
        [
            (k, object)
            for k in (*Control._fields, *(f for _, own in fields for f in own.control_fields))
        ],
    )
    if not fields and not series and not forms and not records and not exact:  # A block adds none.
        state, control = STATE_TYPE, Control
    # Rule (b): a kind's state fields are observation columns right after today's state fields
    # (the windowed runner rebuilds states from observations by name); its readouts follow
    # today's readouts.
    today_state = len(STATE_TYPE._fields) + 1
    columns = (
        *OBSERVATION_FIELDS[:today_state],
        *(name for _, own in fields for name, _ in own.state_axes),
        *series_state,
        *forms_state,
        *records_state,
        *exact_state,
        *OBSERVATION_FIELDS[today_state:],
        *(column for _, own in fields for column in own.readout_columns),
        *((UNBLOCKED_FRACTION,) if block else ()),
    )
    observations = make_dataclass(
        "SurfacePumpChannelObservations" + suffix, [(k, np.ndarray) for k in columns], frozen=True
    )
    return KindTypes(axes, state, layout, floor, sparse, control, columns, observations)


def kind_types(structure):
    """The structure's types: today's own objects when it declares no kind (§7.4 (j), schema A),
    else classes cached by its kinds' fields, each kind bound to its structure entry ((n) 5), in
    canonical order. Where the door routes into @3's channels, the observations gain FR-34's
    effective availability last (_routed_kind_types); state, layout and controls are the same."""
    registry = kind_registry.active()
    fields = []
    for kind_id, entry in structure.kinds:
        kind = kind_registry.bound(registry.lookup(kind_id), entry)
        own = kind_registry.KindFields(
            kind.state_axes, kind.layout_fields, kind.control_fields, kind.readout_columns
        )
        fields.append((kind_id, own))
    series = series_junctions(structure)
    forms = forms_faces_declared(structure)
    block, loops = block_declared(structure), loops_declared(structure)  # FR-51; the feedback's.
    records = records_declared(structure)  # FR-50 phase 2.
    shifts = shifts_declared(structure)  # FR-64.
    flags = (
        series,
        forms,
        block,
        loops,
        records,
        shifts,
        exact_patches(structure),  # FR-59 landing 1.
        empty_rows_declared(structure),  # FR-59 landing 2.
        buffered_held_baths_declared(structure),  # FR-80 last.
    )
    if routes_into_channels(structure):
        return _routed_kind_types(tuple(fields), registry, *flags)
    return _kind_types(tuple(fields), registry, *flags)


@cache
def _routed_kind_types(
    fields,
    registry,
    series=False,
    forms=False,
    block=False,
    loops=False,
    records=False,
    shifts=False,
    exact=False,
    empty=False,
    buffered_bath=False,
):
    """_kind_types' classes with one more observation column, EFFECTIVE_AVAILABILITY, last."""
    types = _kind_types(
        fields, registry, series, forms, block, loops, records, shifts, exact, empty, buffered_bath
    )
    columns = (*types.OBSERVATION_FIELDS, EFFECTIVE_AVAILABILITY)
    observations = make_dataclass(
        types.Observations.__name__ + "_" + EFFECTIVE_AVAILABILITY,
        [(k, np.ndarray) for k in columns],
        frozen=True,
    )
    return types._replace(OBSERVATION_FIELDS=columns, Observations=observations)


class InnerImplementation:
    """cells.model.resolved_pump_tissue@3 for one declared structure (§7.4 (c)); see implementation().

    It has every public name of this module, with the same signature: structure-free names
    (types, constants, parameters, physical_amounts, projection, rebind, ...) are the module's
    own objects, and the step, readout, domain, check and observation functions are taken from
    it by every consumer. New names: structure, structure_key, declared_channel_laws,
    law_columns, gate_rows, junction_kinetics.
    """

    def __init__(self, structure):
        self.structure = structure
        self.structure_key = (MODEL_ID, structure)
        self.law_columns = MappingProxyType(
            {law: column for column, law in enumerate(structure.declared_channel_laws)}
        )
        # Bound once, so jit's static arguments and compile_window's key see stable objects.
        for name in STRUCTURED_FUNCTIONS:
            setattr(self, name, partial(getattr(_MODULE, name), structure=structure))
        self.domain_valid.with_control = self.control_domain_valid
        self.batch_signature = structured_batch_signature
        for name, value in kind_types(structure)._asdict().items():  # Schema A (§7.4 (j)).
            setattr(self, name, value)
        for name, value in vars(ledger_lists(structure)).items():  # The ledger protocol, (p).
            setattr(self, name, value)
        if declares_view(structure):  # The run view's declarations, wherever they add (D154, D402).
            for name, value in view_declarations(structure).items():
                setattr(self, name, value)

    def view_sets(self, spec):
        """{axis: view set} of the declared kinds' own axes (their view_sets hooks), and of @3's own
        one-way record pairs where declared (FR-50 phase 2, one_way_view_set), for the run view
        (D154): {"id", "ids", "roles", per-entity facts}; none without either."""
        out, declarations = {}, dict(getattr(spec.model, "kinds", ()))
        for kind in _kinds(self.structure):
            if kind.view_sets is not None:
                out |= kind.view_sets(spec, declarations[kind_registry.qualified(kind.kind_id)])
        if records_declared(self.structure):
            out[ONE_WAY_PAIR_AXIS] = one_way_view_set(self.structure)
        return out

    def __getattr__(self, name):
        # Only reached for names the object does not define: this module's own.
        if name.startswith("__"):
            raise AttributeError(name)
        try:
            return getattr(_MODULE, name)
        except AttributeError:
            raise AttributeError(
                f"cells.model.resolved_pump_tissue@3 implementation has no attribute {name!r}"
            ) from None

    def __dir__(self):
        return sorted(set(dir(_MODULE)) | set(vars(self)) | set(dir(type(self))))

    def __repr__(self):
        return f"<{MODEL_ID} implementation for {self.structure!r}>"

    @property
    def declared_channel_laws(self):
        return self.structure.declared_channel_laws

    @property
    def gate_rows(self):
        return self.structure.gate_rows

    def junction_kinetics(self, voltage, p, *, xp=jnp):
        """The declared junction law's kinetics at junction voltages (junction_gate.Rates); a
        series law's gates have one Rates each, so it refuses there (FR-30, D262)."""
        if series_junctions(self.structure):
            raise ConfigError(
                f"{SERIES_GATE_LAW_ID} has one Rates per gate: its gates' kinetics are the "
                "law's own (junction_series_gates.kinetics), not one junction Rates"
            )
        return junction_gate.kinetics(voltage, kinetic.junction_parameters(p), xp=xp)


# The module's functions that read the declared structure; the object binds each to its own.
STRUCTURED_FUNCTIONS = (
    "initial_values",
    "balances",
    "device_balances",
    "channel_magnitudes",
    "channel_kinetics",
    "channel_opening",
    "channel_rates",
    "clamped_channel_flux",
    "readouts",
    "field_values",
    "rhs",
    "domain_valid",
    "control_domain_valid",
    "explicit_rates",
    "potential_kinetics",
    "imex_step",
    "checked_step",
    "membrane_rate",
    "charge_rows",
    "material_rate",
    "check_definition",
    "check_values",
    "device_checks",
    "observe_history",
    "ensemble_voltage",
)


@cache
def _bound_checks(structure):
    """rhs and domain_valid bound to a structure, for the RK4 step and the row checks."""
    domain = partial(domain_valid, structure=structure)
    domain.with_control = partial(control_domain_valid, structure=structure)
    return SimpleNamespace(rhs=partial(rhs, structure=structure), domain_valid=domain)


def structured_batch_signature(model):
    """The batch signature with the declared structure: different law sets never share a batch.
    Nor do kinds whose own axes hold different numbers of entities (kind_axis_sizes): a structure
    entry is value-free, so one transporter population on the population axis and two of one law
    share theirs, as one passive route and two do, while their arrays differ in shape (the fourth
    review's finding 4). Where no kind has an own axis, the signature is today's."""
    sizes = kind_axis_sizes(model)
    forms = getattr(model, "forms_faces", ())
    shapes = ()
    if forms:  # The forms faces' static shapes: no mixed batch.
        count = forms_law.mover_count(model, forms_of_binders(model))
        shapes = ((("forms_faces", len(forms)), ("face_mover", count)),)
    return (
        *batch_signature(model),
        structure(model),
        *((sizes,) if sizes else ()),
        *shapes,
    )


def kind_axis_sizes(model):
    """((kind ID, ((own axis, size), ...)), ...) in the structure's order: each declared kind's own
    axes, sized as kind_row_values sizes them, by their view sets' IDs; () where no kind has one. A
    view set is read from its kind's declaration, so the hook gets a spec holding the model alone:
    a batch compares models. A hook that reads more is refused, naming its kind (fail closed; the
    @3 owner's review)."""
    kinds = getattr(model, "kinds", ())
    if not kinds:
        return ()
    spec, declarations = SimpleNamespace(model=model), dict(kinds)
    registry, out = kind_registry.active(), []
    for kind_id, entry in structure(model).kinds:
        kind = kind_registry.bound(registry.lookup(kind_id), entry)
        try:
            own = {} if kind.view_sets is None else kind.view_sets(spec, declarations[kind_id])
        except AttributeError as error:
            raise ConfigError(
                f"Kind {kind_id}'s view_sets read more than its declaration and the model during "
                f"batch planning ({error})"
            ) from error
        if own:
            out.append((kind_id, tuple((axis, len(own[axis]["ids"])) for axis in sorted(own))))
    return tuple(out)


def implementation(structure):
    """The one InnerImplementation of a structure (cached: equal structures share it). A
    structure that declares kinds is also keyed on the active kind registry, whose kinds its
    types are built from; one that declares none shares its object across registries, so a
    registered but undeclared kind changes nothing, the compile key included."""
    return _implementation(structure, kind_registry.active() if structure.kinds else None)


@cache
def _implementation(structure, registry):
    return InnerImplementation(structure)


def model_for(model):
    """registry.get_model's answer for a parsed @3 model block."""
    return implementation(structure(model))


_MODULE = sys.modules[__name__]
_DEFAULT_OBSERVE_HISTORY = observe_history
