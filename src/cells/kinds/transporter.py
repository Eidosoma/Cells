"""cells.kind.transporter@1: the inner model's transporter kind (B5), seam A's membrane-cycle kind.

**Two layouts in one kind** (docs/CORE_SEAMS_DESIGN.md §3.5 and §14 ruling 1, A3; the kinds owner's
design statement 1, confirmed 18 November 2026). A declaration whose every entry is in version 1's
form (today's keys and restrictions, below) keeps version 1's layout: its fields per patch, its
hook code, its refusals and its programs, unchanged. Any other declaration takes the population
axis (section "the population axis" below): populations on their own axis, any number per host,
each running its law's general form (laws/cycles/forms.py) in one generic program, with every free
energy the kind's from the species registry. An entry in the general form (keys id, host, law,
orientation, capacity_fmol_s, roles, parameters, held_rows) is never in version 1's form; entries
in today's keys on the population axis are read through a one-to-one map, and each entry writes
back in the form it was declared in. This pass's limits on the axis: hosts are membrane patches;
held rows are neutral (charged held rows, seam C's ATP4- with forms included, are out of scope).

**Chemistry at P** (K3; D235, host P): a mode may change a species at P without changing it at N,
as complexes III and IV convert cytochrome c on the P side. Its rows move at P's node, so its
charge there enters the field as charge at N does, and its standard part joins the population's
booking. The membrane
flux reads every P-side change as a crossing, so the patch's current stays F q J, the charge the
field sees: a conversion at P appears as its forms crossing in opposite directions, the electron's
charge written in them, and is no transport (the lead's convention for MT-1; a charge-only term is
a recorded follow-up).

**The material term's charged rows** (K3b): where a population declares a mode that changes a
charged species at one end only (at N, K1's ATP4-, ADP3- and Pi2-; at P, oxidised cytochrome c),
the material term bounds those rows too (the field cycle_row_end_chemistry, which exists only
there; a population's charged roles are recorded at the parse). A redox pool or a fuel row turns
over without a crossing charge, so the charge rule does not bound it; proton rows changed at both
ends stay on the charge rule. Where a general binding closure holds a bounded row, its slope runs
through the closure's derivative (cells.modules.free_log_sensitivity, the read's ln c_free by the
stored totals at the node), summed over the population's rows and a monomial form's other free
slots there, sum_m |nu_mk| sum_i |dJ_m/d ln c_i| |D_ik|: not through the free amount, which is too
tight by about total over free (10^5 for a buffered proton row).

**A population's own material rate** (docs/CALCIUM_STORE_AND_CHANNELS_DESIGN.md §6.3 and §8.2, step
5): where a population's law declares `material_term`, every row it moves is bounded, charged or
neutral, crossing or not, protons included. A mode's material block is nu g^T, with g_k = dJ/dn_k
over the rows it moves at both ends, so its one rate is the sum over all of them, and no one
species' share of it. The population gives

    lambda = sum over its modes m and moved rows k of |nu_mk dJ_m/dn_k|   (1/s)

to every row it moves; the populations add at a row, and a node's rate is its largest row sum. Near
a steady state a population's block is, scaled by its rows' amounts, u u^T with |u|^2 = lambda, so
the largest row sum bounds the block of all of them. Held rows and rows at held baths are left out:
they do not relax. A row that a general closure holds takes its slope through the closure's
derivative, as above. A row that version 1's proton buffer holds has no derivative, so a law with
the term that moves one is refused by name. A population whose law declares none keeps the rule of
its neutral rows and of K3b. The field cycle_material and the structure entry's flag exist only
where a declared law has the term, so every other definition keeps its fields and programs.

**Availability schedules on the population axis** (D228 item 5; the core's gap-6 schedules, §7.4
(l)): the experiment key `transporter_controls`, optional, each population at most once, an
omitted one at 1 throughout:

    [{"transporter_id": "pump_0", "schedule": [{"time": 0.0, "availability": 1.0},
                                               {"time": 60.0, "availability": 0.25}]}]

parsed into one kind_registry.Schedule, the series "ID.availability" per population in declared
order, each right-continuous and piecewise constant from time 0 with values in [0, 1]. Its
breakpoints join the change times, so each is a step boundary and every step holds the value at its
start; the held value multiplies each population's J+ (k a S) and its carriers. Without the key the
kind declares no schedule (parse_schedule returns None, the lead's ruling (A) of 19 November 2026),
so a definition keeps its change records, by value and type, and its availability is 1 as before.
Version 1's layout holds each patch's availability at 1 and refuses the key.

**The proton readouts on the population axis** (K4): a population may name its free-proton species
row under the optional key `proton_readout` ("proton_readout": "H"). Each such population then
reads out, per stage, cycle_membrane_potential_V (delta psi = phi_P - phi_N, Beard's sign) and
cycle_proton_motive_force_V (delta p = delta psi + (RT/F) ln(h_P / h_N), h the stage read's free
concentration at each end), both 0 for a population that names none. The fields and columns
exist only where a population names one, so a definition without the key keeps its fields, its
columns and its records (the lead's ruling (b), 20 November 2026). The N-to-P flows are the
counts' own orientation: a positive cycle_count changes each row by its per_cycle (the population
set's) from the N end towards the P end.

**FR-42's labels** (D303 item 6; docs/NEUTRAL_LABELS_DESIGN.md §11), in both layouts: a crossing
row's one-way moves are its counts times each mode's one-way cycle rates, J+ = k a S and
J- = J+ e^x, over the step, closed to the booked cycles (label_transfers). label_refusals
refuses a labelled species that a net-flow form changes, that a law changes at one end only or on
a held row, or whose counts at the two ends differ. Neither hook is traced without labels.

**FR-50's one-way records** (D327; the registered protocol fr50-one-way-records-v1), in both
layouts: a population asks with its optional key `"one_way": true`. Its forward and backward cycle
records are the integrals of J+ and J- over the run, by @3's shared step rule
(numerics/one_way_split.py) from the same one-way rates as the labels (record_fluxes; record_nets
reads the booked cycles), in fmol of cycles, with the running maximum of each step's relative gap:
- version 1: `transporter_forward_fmol`, `transporter_backward_fmol` and
  `transporter_one_way_gap_relative` [membrane_slot], closing to transporter_cycles;
- the population axis: `cycle_forward_fmol`, `cycle_backward_fmol` and
  `cycle_one_way_gap_relative` [mode, population], closing to cycle_count.
A population that does not ask keeps zeros. The fields, the masks (`transporter_one_way`,
`cycle_one_way`) and both hooks exist only where a population asks (declared_fields), so a
definition without the key keeps today's structure entry, fields and programs. A population whose
law runs the net-flow form is refused: it has no one-way cycle rates.

**The rotor axis** (FR-61, FR-62; docs/ROTARY_LOAD_DESIGN.md §13 and §14). A declaration written as
an object declares rotors on their own entity axis, `cycle_rotor`, beside its populations:

    {"populations": [...], "rotors": [{"id": "shaft", "host": "membrane_0", "count": 1,
        "drag": {"value": 0.01, "per": "Hz"}, "turned_by": "motor", "external_source": "hand"}]}

Each entry is `count` identical rotors on one membrane patch, with drag γ (pN·nm·s/rad; a drag per
Hz is converted once at the parse, γ = value / 2π) and two optional keys: `turned_by`, the
population whose law's turning mode steps it (a law with a rotation, laws/cycles/forms.Rotation:
cells.cycle.ion_rotary_step@1), and `external_source`, the agent whose torque τ_x does work on it,
scheduled by the experiment key `rotor_controls`, which also locks a rotor:

    [{"rotor_id": "shaft", "torque": [{"time": 0.0, "torque_pN_nm": -1.0}],
      "lock": [{"time": 0.0, "locked": 0}, {"time": 2.0, "locked": 1}]}]

each series right-continuous and piecewise constant from time 0, a lock's values the integers 0
and 1 alone (a real is refused), and an omitted series 0 throughout. A torque needs a declared
external source, a free rotor a nonzero drag, a turning population `"one_way": true` (its records
bound the solve's share, below), a rotating law's population exactly one rotor to turn, on its own
patch, and a rotor at most one population. The physics is laws/mechanics/overdamped_rotor.py's,
with no inertia and no thermal motion: γω = τ_u + τ_x. A free rotor's ω is τ_x / γ. A turned
rotor's ω is Θ j, with Θ = 2π / c its step and j its population's rate per rotor (cycles/s), solved
at every stage from f(j) = j − j+(j) + j−(j) = 0, each one-way rate at the load w = Θ (γω − τ_x) /
k_BT that the step does on the rotor: J+ = k a S e^(ζ q ψ) e^(−λ w) and J− = J+ e^X, X = x + w. A
locked rotor, an absent one (`rotor_present`, Q2's presence) and one on an inactive patch have ω = 0
and hold their population's turning mode at zero.

The turning mode's slopes (both step terms, at the loaded X) are each divided by the loop's f′ ≥ 1,
its kinetic heat is −RT J X, and the guard reads Σ J X. The rotor's own records [W] are its angle
(`rotor_angle_rad`), its drag heat N_r γ ω² (`rotor_dissipated_energy_pJ`, a heat), its external
agent's work N_r τ_x ω (`rotor_external_work_pJ`, a work), its population's work on it RT J w
(`rotor_population_energy_pJ`), and two running scales, booked at each step's end (book); its
readouts are `rotor_speed_rad_s` and `rotor_population_torque_pN_nm` (τ_u, 0 for a free or held
rotor). Its two ledgers (ledgers, ledger_bounds), per rotor:
- `rotor_energy` = W_p + W_x − D (pJ), and `rotor_turns` = θ − Θ (N_PER_FMOL / N_r) n (rad), n its
  turning mode's booked net cycles (fmol; 0 for a free rotor);
- each bounded by 2.5 ε k M, M its terms' running sum of absolute increments, plus the solve's
  share: the rotor module's SOLVE_SHARE times the turning mode's one-way turnover (its forward and
  backward records), times Θ N_PER_FMOL / N_r for the angle and 1e-3 RT LOAD_BOUND for the energy.
The stage's domain adds, for a turning mode: the root's check (overdamped_rotor.root_admitted), and
each exponential's argument at most ARGUMENT_BOUND (60) in the absolute sum of its parts, ψ's parts
counted as (F/RT)(|φ_N| + |φ_P|) (B10, B15), which holds |x|, |w| and |X| within it (two-sided); turning_refusals
names a stage so refused (the argument bound, the root's check), for the registered comparison's naming pass. The
controls' domain (control_domain) replaces the [0, 1] rule: availabilities in [0, 1], torques finite, locks
0 or 1. Refused by name: labels on a row a turning population moves (label_refusals), and
cells.heat.trapezoid_nonnegative@1 beside a rotor under IMEX Euler (_check_population_axis; under
ARS(2,2,2) and implicit-conductance solvers, FR-72 books rotor drag heat and both rotor works
jointly by trapezoid so rotor_energy remains closed). Every field, hook and column of the axis
exists only where rotors are declared (ROTOR_HOOKS in declared_fields' without), so a definition
without them keeps its structure entry, fields and programs (D148).

Version 1's layout:

docs/INNER_MODEL_V4_DESIGN.md §7.4 (g) 2 and (k); docs/COMPARTMENT_PH_TRANSFER_DESIGN.md §5–6
(FR-4's pump). The kind's hooks are the core's seams (`cells.registry.kind_registry.Kind`); its laws
are the kernels of processes/: per cycle a population hydrolyses one ATP to ADP + Pi at its
patch's inside cell and moves n of its role from the patch's inside to its outside.
- `cells.cycle.atp_driven_transporter_mass_action_positive@1` (laws/pumps/atp_transporter.py): a neutral role;
- `cells.cycle.proton_atp_mass_action_positive@1` (laws/pumps/proton_pump.py): FR-4's proton pump, a charged
  role (valence +1) on held fuel, read through the stage's read (free h at buffered nodes).

The declaration (model key `transporters`, absent unless declared), one entry per population:

    {"id": "pump_0", "patch": "bounding_0", "law": "cells.cycle.proton_atp_mass_action_positive@1",
     "capacity_fmol_s": 8.3027e-3, "stoichiometry": 2, "km_role_mM": 1e-4, "km_atp_mM": 0.1,
     "role": "H", "fuel": {"kind": "cells.fuel_kind.maintained_held_rows@1", "node": "cell_0",
                           "rows": ["ATP", "ADP", "Pi"], "ph_ref": 7.2, "ph_band": 0.05}}

- **law:** a law ID (registry/ids.py). The kind finds its laws in the active law registry: the cycle
  laws it hosts (registry/laws.py; §8.3 of docs/CORE_SEAMS_DESIGN.md), never a module tuple. Its two
  laws are declared here, on the law template, until each moves to its own module (§8.2). Version
  1's layout runs each of the two by name (VERSION_1_LAWS), so it refuses any other cycle law it
  hosts, until the cycle kind's general layout (§3.5).
- **capacity_fmol_s** k (fmol cycles/s: N x the per-member value for a lumped node), the
  **stoichiometry** n (an integer 1..4), the role's and ATP's half-saturations K and K_ATP (mM).
- **role:** the moved species row: valence 0 under the neutral law, +1 under the proton law.
- **fuel:** `rows` are the hydrolysed substrate and its two products, (ATP, ADP, Pi), neutral rows
  at `node`, which version 1 fixes to the patch's inside cell. Δ_rG'° comes from the species
  registry's potentials only, μ°'(ADP) + μ°'(Pi) − μ°'(ATP) at its standard concentration c0;
  never from the declaration. `kind`:
  - `cells.fuel_kind.maintained_held_rows@1`: the rows are read at every stage and never moved. The maintenance
    supplies the work −Δ_rG'_ATP per cycle, booked as the kind's work, and its material, +1 ATP,
    −1 ADP and −1 Pi per cycle, recorded in `transporter_fuel_supplied_fmol` (an observation:
    the held rows do not change, so no material ledger moves);
  - `cells.fuel_kind.finite_fuel_rows@1`: the pump moves its fuel rows, and the kind books their standard term
    Σ μ°' Δn as stored_pJ. Refused in this round: the stage energy-rate observation's
    standard-potential term waits for the landing (gap 2).
  `ph_ref` and `ph_band` are the fuel node's transformed-potential band (§5.2): required under the
  proton law, whose domain refuses |pH_in − ph_ref| > ph_band at the read's free h; null under
  the neutral law, which names no proton row in version 1.
- **one population per patch** in version 1: the kind's fields are per patch (`membrane_slot`),
  as today's pumps' are.

What the hooks do:
- **rates:** each declared law's kernel on its own slots (layout masks whose shape is the static
  dispatch: an undeclared law's mask has no element and its kernel is not traced), at the stage's
  read amounts and node potentials. The role moves n per cycle from the patch's inside to its
  outside into the shared inventory (rule (c)), so a charged role charges the field. Heat is
  −cycles x ΔG_cyc and the held fuel's work −cycles x Δ_rG'_ATP; the kind's own fields integrate
  with the tableau like any state.
- **The law's domain at the stage's own inputs** (KindRates.valid): a slot outside its law's
  domain (|ΔG_cyc/RT| > 80 with the patch voltage, a non-positive input, the proton law's pH
  band at the read's free h) refuses the row or the step.
- **readouts:** the instantaneous cycle rate, ΔG_cyc and Δ_rG'_ATP per patch at the observed
  row's read and potentials (free h at buffered nodes); zero where no population.
- **membrane_flux** (gap 9): the role's outward flux across each patch joins the patches' total
  flux and, for a charged role, the membrane current.
- **stage_term** (gap 5, B7 for kinds): each charged population's electrogenic slope, n e M e^a
  nF/RT with a = ΔG_cyc/RT, at the stage's read and patch voltage, at both of its patch's ends
  (cells, then outside nodes: surface_pump_v3.patch_node_conductance): the true slope in every
  regime, so a pump driven past its static head (the voltage where ΔG_cyc = 0) into reverse
  (a > 0) counts its e^a, at a face-free compartment's node as at the cell. Called without
  potentials it takes the static head, the forward regime's maximum (a <= 0 while the pump runs
  forward or stalls). **bound_rate:** B7's definition-time term, the slope bounded with the role's
  saturation and e^a at 1, over the capacitance of the cell's held patches or of the loose patch
  it sits on (surface_pump.explicit_rate_bound's rows).
- **No material slope in version 1's layout** (its limit): the rows that its two laws move at both
  ends have none, since a term there would change the programs of FR-4's, FR-5's and FR-50's judged
  worlds. A proton row's relaxation is held by its charge slope where its node has a charge row and
  n_eff >= n_C / z^2, with n_C = R T C 1e15 / F^2 in fmol (C the capacitance in the node's charge
  row: the lumen's one patch, and for the cell its held patches') and n_eff = dn_total / d ln
  c_free, the buffer's. In FR-4's declared world the charge rule is 67 times tighter than the
  proton's material rate at the lumen and 15,000 times at the cytosol; without the buffer it would
  be 527 and 13 times looser (n_eff / n_C at its start, with the plasma patch's C at the cytosol).
  A neutral role's row has no bound there.
- **held_rows** (gap 8): held fuel's rows at its node, which binding refuses any other writer of.
- **ledger_terms:** the role's cumulative transfers (n x cycles at its two nodes), the heat and
  the held fuel's work, folded into @3's ledgers by role (rule (a)).
- **moved_rows:** the role at both nodes (and finite fuel's rows, when admitted).
- **check_definition:** the registry's potentials for every fuel row, and finite fuel's refusal
  (gap 2).

The stage helpers `gather` (the role's and fuel's concentrations per patch), `proton_law` (the
proton kernel's inputs per patch), `patch_voltage`, `static_head_V`, `role_rows` and
`supply_record` are public, so a variant of this kind (a control's planted law, outside
src/cells) composes from them, never from private names.
"""

import hashlib
import math
import os
import shlex
import threading
from dataclasses import dataclass
from decimal import Decimal
from types import MappingProxyType, SimpleNamespace
from typing import NamedTuple

import numpy as np

from cells.laws.cycles import forms
from cells.laws.electrochemistry import CHARGE_PER_FMOL, F, R
from cells.laws.mechanics import overdamped_rotor as rotor
from cells.laws.pumps import atp_transporter as neutral
from cells.laws.pumps import proton_pump as proton
from cells.modules import (
    CYCLE_LAW,
    AxisHost,
    ConfigError,
    CycleConversions,
    Kind,
    KindFields,
    KindView,
    OneWayRecord,
    PartitionRole,
    Schedule,
    bounded_integer,
    close_one_way,
    compensated_axis_pair,
    declared_schedule,
    entity_sum,
    finite_number,
    parse_series,
    qualified,
    require_fields,
    scatter,
    series_to_dict,
    step_one_way_amounts,
)
from cells.registry import species_registry
from cells.registry.kind_registry import BUILTIN

KIND_ID = "cells.kind.transporter@1"
MODEL_KEY = "transporters"
NEUTRAL_LAW = qualified(neutral.LAW_ID)
PROTON_LAW = qualified(proton.LAW_ID)
# The laws version 1's layout runs, each by name through its own slots' mask (the static dispatch).
VERSION_1_LAWS = (NEUTRAL_LAW, PROTON_LAW)
HELD = "cells.fuel_kind.maintained_held_rows@1"
FINITE = "cells.fuel_kind.finite_fuel_rows@1"
FUEL_KINDS = (HELD, FINITE)
# The kind's two laws, each declared in its own module (CORE_SEAMS §8.2; the model table's law
# homes), where the law registry's loader registers them for the kind to find by interface and host.
NEUTRAL = neutral.LAW
PROTON = proton.LAW
ENTRY_FIELDS = (
    "id",
    "patch",
    "law",
    "capacity_fmol_s",
    "stoichiometry",
    "km_role_mM",
    "km_atp_mM",
    "role",
    "fuel",
)
FUEL_FIELDS = ("kind", "node", "rows", "ph_ref", "ph_band")
FUEL_ROLES = ("ATP", "ADP", "Pi")  # `rows` order: the substrate, then its two products.
SUPPLY_PER_CYCLE = (1.0, -1.0, -1.0)  # Held fuel's maintenance restores ATP, removes ADP, Pi.
STOICHIOMETRY_RANGE = (1, 4)
STATE_AXES = (
    ("transporter_cycles", ("membrane_slot",)),
    ("transporter_dissipated_energy_pJ", ("membrane_slot",)),
    ("transporter_metabolic_work_pJ", ("membrane_slot",)),
    ("transporter_fuel_supplied_fmol", ("species", "membrane_slot")),
)
LAYOUT_FIELDS = (
    "transporter_present",  # [membrane] a population on the patch
    "transporter_neutral",  # [membrane] the neutral law's slots, or [0] when it is undeclared
    "transporter_proton",  # [membrane] the proton law's slots, or [0] when it is undeclared
    "transporter_role",  # [membrane] the role's species row
    "transporter_fuel_rows",  # [3, membrane] the ATP, ADP and Pi rows
    "transporter_held",  # [membrane] held fuel
    "transporter_capacity_fmol_s",
    "transporter_stoichiometry",
    "transporter_km_role_mM",
    "transporter_km_atp_mM",
    "transporter_drive0_J_mol",  # [membrane] Δ_rG'° at the registry's c0
    "transporter_c0_mM",  # [] the registry's standard concentration
    "transporter_ph_ref",
    "transporter_ph_band",
)
CONTROL_FIELDS = ("transporter_availability",)
READOUT_COLUMNS = (
    "transporter_cycle_rate_fmol_s",
    "transporter_cycle_free_energy_J_mol",
    "transporter_chemical_drive_J_mol",
)
GAP_FINITE_FUEL = (
    "finite fuel (cells.fuel_kind.finite_fuel_rows@1) is refused in this round: the stage "
    "energy-rate "
    "observation's standard-potential term waits for the landing (gap 2)"
)
# FR-50's one-way records (the module docstring): a population asks with its optional key, and the
# fields, masks and hooks exist only where one does (declared_fields; bound() drops the hooks).
ONE_WAY_KEY = "one_way"
V1_ONE_WAY_STATE_AXES = (
    ("transporter_forward_fmol", ("membrane_slot",)),  # Forward cycles, cumulative.
    ("transporter_backward_fmol", ("membrane_slot",)),  # Backward cycles, cumulative.
    ("transporter_one_way_gap_relative", ("membrane_slot",)),  # The running maximum of r.
)
V1_ONE_WAY_FIELDS = ("transporter_one_way",)  # [membrane]: the patch's population records.
V1_ONE_WAY_RECORD = OneWayRecord(
    "transporter_cycles", "transporter_forward_fmol", "transporter_backward_fmol",
    "transporter_one_way_gap_relative",
)  # fmt: skip


@dataclass(frozen=True)
class Population:
    """One declared population, its patch's ends resolved at the parse."""

    id: str
    patch: str
    law: str  # namespaced
    capacity_fmol_s: float
    stoichiometry: int
    km_role_mM: float
    km_atp_mM: float
    role: str
    fuel_kind: str
    fuel_node: str
    fuel_rows: tuple  # (ATP, ADP, Pi)
    ph_ref: float | None
    ph_band: float | None
    inside: str  # the patch's inside cell
    outside: str  # the patch's outside node
    one_way: bool = False  # FR-50: its one-way cycle records.


# ---------------------------------------------------------------------------- definition


_HOSTED_LAWS_CACHE: tuple[tuple, MappingProxyType] | None = None


def hosted_laws():
    """{namespaced law ID: declaration} of the cycle laws this kind hosts, in canonical order:
    found in the active law registry by interface and host (CORE_SEAMS §8.3)."""
    global _HOSTED_LAWS_CACHE
    from cells.modules import hosted_laws as lookup

    found = lookup(CYCLE_LAW, KIND_ID)
    cached = _HOSTED_LAWS_CACHE
    if cached is not None and (
        cached[0] is found
        or (
            len(cached[0]) == len(found)
            and all(a is b for a, b in zip(cached[0], found, strict=True))
        )
    ):
        return dict(cached[1])
    mapping = {qualified(law.law_id): law for law in found}
    _HOSTED_LAWS_CACHE = (tuple(found), MappingProxyType(mapping))
    return dict(mapping)


def _taken_ids(m):
    pumps = [p.pump for p in m.membranes if getattr(p, "pump", None) is not None]
    pumps += [p.calcium_pump for p in m.membranes if getattr(p, "calcium_pump", None) is not None]
    nodes = (*m.cells, *m.extracellular, *m.membranes, *m.junctions, *m.faces, *pumps)
    return {node.id for node in nodes}


def _fuel(raw, where, law, patch, role, valence):
    fuel = require_fields(raw, set(FUEL_FIELDS), f"{where}'s fuel")
    if fuel["kind"] not in FUEL_KINDS:
        raise ConfigError(f"{where}: fuel kind is one of {', '.join(FUEL_KINDS)}")
    if fuel["node"] != patch.inside:
        raise ConfigError(
            f"{where}: the fuel node is the patch's inside cell {patch.inside!r} in version 1 "
            "(the pump hydrolyses ATP where its role starts)"
        )
    rows = fuel["rows"]
    if (
        not isinstance(rows, list)
        or len(rows) != len(FUEL_ROLES)
        or len(set(rows)) != len(rows)
        or any(not isinstance(row, str) or valence.get(row) != 0 or row == role for row in rows)
    ):
        raise ConfigError(
            f"{where}: fuel rows are three distinct neutral species rows (ATP, ADP, Pi), none "
            "of them the role"
        )
    ph_ref, ph_band = fuel["ph_ref"], fuel["ph_band"]
    if law == PROTON_LAW:
        if fuel["kind"] != HELD:
            raise ConfigError(
                f"{where}: the proton pump runs on held fuel in version 1 (finite fuel at a node "
                "with a dynamic proton row is refused, §5.2)"
            )
        ph_ref = finite_number(ph_ref, f"{where}: ph_ref", positive=True)
        ph_band = finite_number(ph_band, f"{where}: ph_band")
    elif ph_ref is not None or ph_band is not None:
        raise ConfigError(
            f"{where}: the neutral law names no proton row in version 1, so its fuel declares no "
            "pH band (ph_ref and ph_band null)"
        )
    return fuel["kind"], fuel["node"], tuple(rows), ph_ref, ph_band


def parse(entries, base):
    """The declaration (design statement 1, §1): today's tuple of Populations where every entry is
    in version 1's form, else the population axis (PopulationAxis); the dict form, populations and
    rotors, is the population axis with its rotor axis (RotorDeclaration; FR-61, FR-62)."""
    if isinstance(entries, dict):
        return _parse_rotor_declaration(entries, base)
    if isinstance(entries, list) and entries:
        if not all(map(_today_keys, entries)) or _diverts(entries):
            return _parse_population_axis(entries, base)
    return _parse_version_1(entries, base)


def _parse_version_1(entries, base):
    """Version 1's layout's declaration: a tuple of Populations, in declared order."""
    m = base.model
    if not isinstance(entries, list) or not entries:
        raise ConfigError(
            f"{MODEL_KEY} is a non-empty list of transporter populations (omit it for none)"
        )
    patches = {p.id: p for p in m.membranes}
    valence = dict(zip(m.species_ids, m.valence, strict=True))
    taken, ids, used = _taken_ids(m), set(), set()
    out = []
    for raw in entries:
        optional = {ONE_WAY_KEY} & set(raw) if isinstance(raw, dict) else set()
        require_fields(raw, set(ENTRY_FIELDS) | optional, "a transporter population")
        name = raw["id"]
        if not isinstance(name, str) or not name or name in ids or name in taken:
            raise ConfigError(f"transporter ID {name!r} must be unique among the model's IDs")
        ids.add(name)
        where = f"transporter {name!r}"
        law = qualified(raw["law"], f"{where}: law")
        hosted = hosted_laws()
        if law not in hosted:
            raise ConfigError(f"{where}: law is one of {', '.join(hosted)}")
        if law not in VERSION_1_LAWS:
            raise ConfigError(
                f"{where}: version 1's layout runs {', '.join(VERSION_1_LAWS)}, not {law}; the "
                "cycle kind's general layout will run any cycle law it hosts (CORE_SEAMS §3.5)"
            )
        patch = patches.get(raw["patch"])
        if patch is None:
            raise ConfigError(f"{where}: unknown membrane patch {raw['patch']!r}")
        if patch.id in used:
            raise ConfigError(
                f"{where}: patch {patch.id} already carries a transporter (one per patch in "
                "version 1: the kind's fields are per patch)"
            )
        used.add(patch.id)
        role = raw["role"]
        if role not in valence:
            raise ConfigError(f"{where}: role {role!r} is not a species row")
        if law == PROTON_LAW and valence[role] != 1:
            raise ConfigError(f"{where}: the proton pump's role has valence +1")
        if law == NEUTRAL_LAW and valence[role] != 0:
            raise ConfigError(f"{where}: the neutral law's role has valence 0")
        n = bounded_integer(
            raw["stoichiometry"],
            f"{where}: stoichiometry",
            minimum=STOICHIOMETRY_RANGE[0],
            maximum=STOICHIOMETRY_RANGE[1],
        )
        out.append(
            Population(
                name,
                patch.id,
                law,
                finite_number(raw["capacity_fmol_s"], f"{where}: capacity_fmol_s"),
                n,
                finite_number(raw["km_role_mM"], f"{where}: km_role_mM", positive=True),
                finite_number(raw["km_atp_mM"], f"{where}: km_atp_mM", positive=True),
                role,
                *_fuel(raw["fuel"], where, law, patch, role, valence),
                patch.inside,
                patch.outside,
                one_way=_one_way(raw, where),
            )
        )
    return tuple(out)


def _one_way(raw, where):
    """A population's optional one_way key (FR-50): true or false, false where it is not given."""
    one_way = raw.get(ONE_WAY_KEY, False)
    if not isinstance(one_way, bool):
        raise ConfigError(
            f"{where}: {ONE_WAY_KEY} is true or false (true keeps the population's one-way cycle "
            "records, forward and backward)"
        )
    return one_way


def to_dict(declaration):
    if isinstance(declaration, RotorDeclaration):
        out = {
            POPULATIONS_KEY: [_population_dict(t) for t in declaration],
            ROTORS_KEY: [_rotor_dict(r) for r in declaration.rotors],
        }
        if declaration.couplings:
            out[ROTOR_COUPLINGS_KEY] = [_coupling_dict(c) for c in declaration.couplings]
        return out
    if isinstance(declaration, PopulationAxis):
        return [_population_dict(t) for t in declaration]
    out = []
    for t in declaration:
        entry = dict(
            id=t.id,
            patch=t.patch,
            law=t.law,
            capacity_fmol_s=t.capacity_fmol_s,
            stoichiometry=t.stoichiometry,
            km_role_mM=t.km_role_mM,
            km_atp_mM=t.km_atp_mM,
            role=t.role,
            fuel=dict(
                kind=t.fuel_kind,
                node=t.fuel_node,
                rows=list(t.fuel_rows),
                ph_ref=t.ph_ref,
                ph_band=t.ph_band,
            ),
        )
        if t.one_way:  # FR-50: written only where asked, so a definition keeps its form.
            entry[ONE_WAY_KEY] = True
        out.append(entry)
    return out


def structure_entry(declaration):
    """Value-free: the declared laws and fuel kinds, sorted; on the population axis, CycleAxis.
    Where a population keeps one-way records (FR-50), OneWayEntry(that entry), so today's
    declarations keep today's entry."""
    if isinstance(declaration, PopulationAxis):
        asks = any(t.proton_readout is not None for t in declaration)
        ends = any(_end_chemistry_rows(t).any() for t in declaration)
        current = any(t.current_readout for t in declaration)
        laws = tuple(sorted({t.law for t in declaration}))
        entry = CycleAxis(laws, asks, ends, current, any(map(_bounds_material, declaration)))
        if isinstance(declaration, RotorDeclaration):  # FR-61, FR-62, FR-78, FR-85: only where rotors are.
            entry = RotorEntry(entry, any(r.turned for r in declaration.rotors))
            if declaration.couplings:
                entry = CoupledRotorEntry(entry)
            if (
                declaration.scheduled_direction
                or declaration.scheduled_drag
                or declaration.scheduled_resistance
            ):
                entry = ScheduledRotorEntry(
                    entry,
                    direction=declaration.scheduled_direction,
                    drag=declaration.scheduled_drag,
                    resistance=declaration.scheduled_resistance,
                )
    else:
        entry = (
            tuple(sorted({t.law for t in declaration})),
            tuple(sorted({t.fuel_kind for t in declaration})),
        )
    return OneWayEntry(entry) if any(t.one_way for t in declaration) else entry


def check_definition(spec):
    """Δ_rG'° from the registry only (each fuel row's standard_mu_RT), and version 1's refusals."""
    declaration = dict(spec.model.kinds)[KIND_ID]
    if isinstance(declaration, PopulationAxis):
        return _check_population_axis(spec, declaration)
    for t in declaration:
        where = f"transporter {t.id!r}"
        for row in t.fuel_rows:
            if species_registry.standard_potential(spec, row) is None:
                raise ConfigError(
                    f"{where}: fuel row {row} declares no standard potential (standard_mu_RT) "
                    "in the species registry; Δ_rG'° comes from the registry only"
                )
        if t.fuel_kind == FINITE:
            raise ConfigError(f"{where}: {GAP_FINITE_FUEL}")


def drive0_J_mol(spec, population):
    """Δ_rG'° (J/mol) at the registry's standard concentration: RT (μ°'(ADP) + μ°'(Pi) − μ°'(ATP))
    from the registry's μ°/RT, and that c0 (mM)."""
    (atp, c0), (adp, _), (pi, _) = (
        species_registry.standard_potential(spec, row) for row in population.fuel_rows
    )
    return R * spec.model.temperature_K * (adp + pi - atp), c0


def initial(spec, declaration, layout):
    """The kind's state (zeros) and layout, per membrane slot (or per population)."""
    if isinstance(declaration, PopulationAxis):
        return _population_initial(spec, declaration)
    m, k = spec.model, spec.execution.membrane_capacity
    s, ids, patches = len(m.species_ids), list(m.species_ids), [p.id for p in m.membranes]
    v = dict(
        transporter_present=np.zeros(k, dtype=bool),
        transporter_neutral=np.zeros(k, dtype=bool),
        transporter_proton=np.zeros(k, dtype=bool),
        transporter_role=np.zeros(k, dtype=np.int64),
        transporter_fuel_rows=np.zeros((len(FUEL_ROLES), k), dtype=np.int64),
        transporter_held=np.zeros(k, dtype=bool),
        transporter_capacity_fmol_s=np.zeros(k),
        transporter_stoichiometry=np.ones(k),
        transporter_km_role_mM=np.ones(k),
        transporter_km_atp_mM=np.ones(k),
        transporter_drive0_J_mol=np.zeros(k),
        transporter_ph_ref=np.zeros(k),
        transporter_ph_band=np.zeros(k),
    )
    c0 = None
    for t in declaration:
        j = patches.index(t.patch)
        v["transporter_present"][j] = True
        v["transporter_neutral" if t.law == NEUTRAL_LAW else "transporter_proton"][j] = True
        v["transporter_role"][j] = ids.index(t.role)
        v["transporter_fuel_rows"][:, j] = [ids.index(row) for row in t.fuel_rows]
        v["transporter_held"][j] = t.fuel_kind == HELD
        v["transporter_capacity_fmol_s"][j] = t.capacity_fmol_s
        v["transporter_stoichiometry"][j] = t.stoichiometry
        v["transporter_km_role_mM"][j] = t.km_role_mM
        v["transporter_km_atp_mM"][j] = t.km_atp_mM
        v["transporter_drive0_J_mol"][j], c0 = drive0_J_mol(spec, t)
        if t.law == PROTON_LAW:
            v["transporter_ph_ref"][j], v["transporter_ph_band"][j] = t.ph_ref, t.ph_band
    laws = {t.law for t in declaration}
    for law, name in ((NEUTRAL_LAW, "transporter_neutral"), (PROTON_LAW, "transporter_proton")):
        if law not in laws:  # The static dispatch: an undeclared law's kernel is not traced.
            v[name] = np.zeros(0, dtype=bool)
    v["transporter_c0_mM"] = np.asarray(c0, dtype=float)
    state = dict(
        transporter_cycles=np.zeros(k),
        transporter_dissipated_energy_pJ=np.zeros(k),
        transporter_metabolic_work_pJ=np.zeros(k),
        transporter_fuel_supplied_fmol=np.zeros((s, k)),
    )
    if any(t.one_way for t in declaration):  # declared_fields' test (FR-50).
        v["transporter_one_way"] = np.zeros(k, dtype=bool)
        for t in declaration:
            v["transporter_one_way"][patches.index(t.patch)] = t.one_way
        state |= {name: np.zeros(k) for name, _ in V1_ONE_WAY_STATE_AXES}
    return state, v


SCHEDULE_KEY = "transporter_controls"  # The population axis's availability schedules (gap 6).
SCHEDULE_FIELDS = ("transporter_id", "schedule")
DEFAULT_SERIES = ((0.0, 1.0),)  # A population without an entry: available throughout.


def series_name(population_id):
    return f"{population_id}.availability"


def parse_schedule(raw, base, declaration):
    """The population axis's availability schedules from `transporter_controls` (module
    docstring), the rotor axis's torque, lock, direction and drag schedules from `rotor_controls`,
    and any coupled SPD viscous resistance schedules from `rotor_coupling_controls` (FR-85); or
    None without any of those keys: the kind declares no schedule, so the definition keeps today's
    change records, every availability is 1, every torque 0, no rotor locked, every direction +1
    and every drag/resistance static (the lead's ruling (A)). A series exists only for a key the
    definition gives, so it writes back as declared."""
    if (
        SCHEDULE_KEY not in raw
        and ROTOR_SCHEDULE_KEY not in raw
        and ROTOR_COUPLING_SCHEDULE_KEY not in raw
    ):
        return None
    series = ()
    if SCHEDULE_KEY in raw:
        series += _availability_series(raw, declaration)
    if ROTOR_SCHEDULE_KEY in raw:
        series += _rotor_series(raw[ROTOR_SCHEDULE_KEY], declaration)
    if ROTOR_COUPLING_SCHEDULE_KEY in raw:
        series += _coupling_series(raw[ROTOR_COUPLING_SCHEDULE_KEY], declaration)
    return Schedule(series)


TORQUE_VALUE, LOCK_VALUE = "torque_pN_nm", "locked"
DIRECTION_VALUE, DRAG_VALUE = "direction", "drag"


def torque_series(rotor_id):
    return f"{rotor_id}.torque"


def lock_series(rotor_id):
    return f"{rotor_id}.lock"


def direction_series(rotor_id):
    return f"{rotor_id}.direction"


def drag_series(rotor_id):
    return f"{rotor_id}.drag"


def resistance_series(coupling_id, i, j):
    return f"{coupling_id}.resistance[{i},{j}]"


def _lock_points(entries, name):
    """A lock's ((time, value), ...): the integer-only parser (the integers 0 and 1, never a real
    or a boolean), its times from 0 and strictly increasing, as every series'."""
    if not isinstance(entries, list) or not entries:
        raise ConfigError(f"{name} is a non-empty list of {{time, {LOCK_VALUE}}} entries")
    points = []
    for entry in entries:
        require_fields(entry, {"time", LOCK_VALUE}, f"an entry of {name}")
        held = entry[LOCK_VALUE]
        if type(held) is not int or held not in (0, 1):
            raise ConfigError(f"{name}: {LOCK_VALUE} is the integer 0 (free) or 1 (locked)")
        points.append((finite_number(entry["time"], f"{name}: time"), float(held)))
    return Schedule(((name, tuple(points)),)).series[0][1]  # The shared rule for times.


def _direction_points(entries, name):
    """FR-85: a shaft gear/sense schedule's ((time, value), ...): strict integer +1 or -1 only
    (booleans, reals and other integers refused), times from 0 and strictly increasing."""
    if not isinstance(entries, list) or not entries:
        raise ConfigError(f"{name} is a non-empty list of {{time, {DIRECTION_VALUE}}} entries")
    points = []
    for entry in entries:
        require_fields(entry, {"time", DIRECTION_VALUE}, f"an entry of {name}")
        held = entry[DIRECTION_VALUE]
        if type(held) is not int or held not in (-1, 1):
            raise ConfigError(f"{name}: {DIRECTION_VALUE} is the integer 1 or -1")
        points.append((finite_number(entry["time"], f"{name}: time"), float(held)))
    return Schedule(((name, tuple(points)),)).series[0][1]


def _drag_points(entries, name):
    """FR-85: a scalar drag schedule's ((time, value), ...): positive finite numbers in the rotor's
    declared drag.per convention, times from 0 and strictly increasing."""
    if not isinstance(entries, list) or not entries:
        raise ConfigError(f"{name} is a non-empty list of {{time, {DRAG_VALUE}}} entries")
    points = []
    for entry in entries:
        require_fields(entry, {"time", DRAG_VALUE}, f"an entry of {name}")
        held = finite_number(entry[DRAG_VALUE], f"{name}: {DRAG_VALUE}", positive=True)
        points.append((finite_number(entry["time"], f"{name}: time"), held))
    return Schedule(((name, tuple(points)),)).series[0][1]


def _rotor_series(entries, declaration):
    """The rotor axis's series from `rotor_controls`:
    [{"rotor_id", "torque"?, "lock"?, "direction"?, "drag"?}], each rotor at most once; a torque
    needs its rotor's external_source, a lock is 0 or 1, a direction (+1 or -1) applies to turned
    rotors only, and a scalar drag (> 0) applies to uncoupled rotors only."""
    if not isinstance(declaration, RotorDeclaration):
        raise ConfigError(f"{ROTOR_SCHEDULE_KEY} schedules a declaration's rotors; it declares none")
    if not isinstance(entries, list) or not entries:
        raise ConfigError(f"{ROTOR_SCHEDULE_KEY} is a non-empty list of rotor schedules")
    rotors = {r.id: r for r in declaration.rotors}
    coupled_ids = {rid for c in declaration.couplings for rid in c.rotors}
    by_rotor = {}
    for entry in entries:
        optional = set(ROTOR_SCHEDULE_OPTIONAL) & set(entry) if isinstance(entry, dict) else set()
        require_fields(entry, set(ROTOR_SCHEDULE_FIELDS) | optional, f"an entry of {ROTOR_SCHEDULE_KEY}")
        name = entry["rotor_id"]
        if name not in rotors:
            raise ConfigError(f"{ROTOR_SCHEDULE_KEY}: unknown rotor {name!r}")
        if name in by_rotor:
            raise ConfigError(f"{ROTOR_SCHEDULE_KEY}: rotor {name!r} is scheduled twice")
        if not optional:
            raise ConfigError(
                f"{ROTOR_SCHEDULE_KEY}: rotor {name!r}'s entry schedules at least one of torque, "
                "lock, direction or drag"
            )
        rotor_items = []
        if "torque" in entry:
            if rotors[name].external_source is None:
                raise ConfigError(
                    f"{ROTOR_SCHEDULE_KEY}: rotor {name!r} has a torque schedule but no "
                    "external_source: a torque's supplier is named"
                )
            points = parse_series(
                entry["torque"], f"{ROTOR_SCHEDULE_KEY} {name} torque", value=TORQUE_VALUE,
                unit_interval=False,
            )  # fmt: skip
            rotor_items.append((torque_series(name), points))
        if "lock" in entry:
            rotor_items.append(
                (lock_series(name), _lock_points(entry["lock"], f"{ROTOR_SCHEDULE_KEY} {name} lock"))
            )
        if "direction" in entry:
            if not rotors[name].turned:
                raise ConfigError(
                    f"{ROTOR_SCHEDULE_KEY}: rotor {name!r} is a free rotor (no turned_by); "
                    "direction schedules apply only to turned rotors"
                )
            rotor_items.append(
                (
                    direction_series(name),
                    _direction_points(entry["direction"], f"{ROTOR_SCHEDULE_KEY} {name} direction"),
                )
            )
        if "drag" in entry:
            if name in coupled_ids:
                raise ConfigError(
                    f"{ROTOR_SCHEDULE_KEY}: rotor {name!r} belongs to a {ROTOR_COUPLINGS_KEY} "
                    f"group; schedule its viscous resistance via {ROTOR_COUPLING_SCHEDULE_KEY} "
                    "instead of drag"
                )
            rotor_items.append(
                (
                    drag_series(name),
                    _drag_points(entry["drag"], f"{ROTOR_SCHEDULE_KEY} {name} drag"),
                )
            )
        by_rotor[name] = rotor_items
    # Canonicalize to declaration.rotors order (matching schedule_to_dict and _availability_series).
    return tuple(item for r in declaration.rotors if r.id in by_rotor for item in by_rotor[r.id])


def _coupling_series(entries, declaration):
    """FR-85: scheduled coupled SPD viscous resistance series from `rotor_coupling_controls`:
    [{"coupling_id", "per"?, "resistance": [{"time", "matrix"}, ...]}]. Every scheduled matrix is
    validated symmetric and Cholesky-SPD at parse time and stored as upper-triangular scalar series
    in declared units."""
    if not isinstance(declaration, RotorDeclaration) or not declaration.couplings:
        raise ConfigError(
            f"{ROTOR_COUPLING_SCHEDULE_KEY} requires declared {MODEL_KEY}.{ROTOR_COUPLINGS_KEY}"
        )
    if not isinstance(entries, list) or not entries:
        raise ConfigError(
            f"{ROTOR_COUPLING_SCHEDULE_KEY} is a non-empty list of rotor coupling schedules"
        )
    by_id = {c.id: c for c in declaration.couplings}
    by_coupling = {}
    for entry in entries:
        optional = (
            set(ROTOR_COUPLING_SCHEDULE_OPTIONAL) & set(entry) if isinstance(entry, dict) else set()
        )
        require_fields(
            entry,
            set(ROTOR_COUPLING_SCHEDULE_FIELDS) | optional,
            f"an entry of {ROTOR_COUPLING_SCHEDULE_KEY}",
        )
        cid = entry["coupling_id"]
        if cid not in by_id:
            raise ConfigError(f"{ROTOR_COUPLING_SCHEDULE_KEY}: unknown rotor coupling {cid!r}")
        if cid in by_coupling:
            raise ConfigError(
                f"{ROTOR_COUPLING_SCHEDULE_KEY}: rotor coupling {cid!r} is scheduled twice"
            )
        coupling = by_id[cid]
        per = entry.get("per", coupling.resistance_per)
        if per not in rotor.DRAG_CONVENTIONS:
            raise ConfigError(
                f"{ROTOR_COUPLING_SCHEDULE_KEY} {cid}: per is "
                f"{' or '.join(map(repr, rotor.DRAG_CONVENTIONS))}"
            )
        if per != coupling.resistance_per:
            raise ConfigError(
                f"{ROTOR_COUPLING_SCHEDULE_KEY} {cid}: per={per!r} does not match the coupling's "
                f"declared resistance.per={coupling.resistance_per!r}"
            )
        res_entries = entry["resistance"]
        if not isinstance(res_entries, list) or not res_entries:
            raise ConfigError(
                f"{ROTOR_COUPLING_SCHEDULE_KEY} {cid}: resistance is a non-empty list of "
                "{time, matrix} entries"
            )
        g = len(coupling.rotors)
        times_list, mats_declared = [], []
        for bp in res_entries:
            require_fields(
                bp,
                {"time", "matrix"},
                f"an entry of {ROTOR_COUPLING_SCHEDULE_KEY} {cid} resistance",
            )
            t = finite_number(bp["time"], f"{ROTOR_COUPLING_SCHEDULE_KEY} {cid}: time")
            _, sym_decl, _ = _validate_spd_matrix(
                bp["matrix"],
                g,
                per,
                f"{ROTOR_COUPLING_SCHEDULE_KEY} {cid} at time {t}",
            )
            times_list.append(t)
            mats_declared.append(sym_decl)
        if times_list[0] != 0.0 or any(
            b <= a for a, b in zip(times_list, times_list[1:], strict=False)
        ):
            raise ConfigError(
                f"{ROTOR_COUPLING_SCHEDULE_KEY} {cid}: resistance schedule starts at time 0 and "
                "its times strictly increase"
            )
        by_coupling[cid] = [
            (
                resistance_series(cid, i, j),
                tuple((t, mat[i][j]) for t, mat in zip(times_list, mats_declared, strict=True)),
            )
            for i in range(g)
            for j in range(i, g)
        ]
    # Canonicalize to declaration.couplings order (matching schedule_to_dict).
    return tuple(
        item for c in declaration.couplings if c.id in by_coupling for item in by_coupling[c.id]
    )


def _availability_series(raw, declaration):
    """The population axis's availability series from `transporter_controls`."""
    if not isinstance(declaration, PopulationAxis):
        raise ConfigError(
            f"{SCHEDULE_KEY} schedules the population axis's availabilities; version 1's layout "
            "holds each patch's availability at 1"
        )
    entries = raw[SCHEDULE_KEY]
    if not isinstance(entries, list) or not entries:
        raise ConfigError(
            f"{SCHEDULE_KEY} is a non-empty list of availability schedules (omit it for none)"
        )
    ids = [t.id for t in declaration]
    given = {}
    for entry in entries:
        require_fields(entry, set(SCHEDULE_FIELDS), f"an entry of {SCHEDULE_KEY}")
        name = entry["transporter_id"]
        if name not in ids:
            raise ConfigError(f"{SCHEDULE_KEY}: unknown transporter population {name!r}")
        if name in given:
            raise ConfigError(f"{SCHEDULE_KEY}: transporter population {name!r} is scheduled twice")
        given[name] = parse_series(
            entry["schedule"], f"{SCHEDULE_KEY} {name}", value="availability"
        )
    return tuple((series_name(i), given.get(i, DEFAULT_SERIES)) for i in ids)


def schedule_to_dict(schedule, declaration):
    """parse_schedule's inverse: every population's series under its key where the definition
    gave that key (a series exists only then), and each scheduled rotor's torque and lock as
    declared, the lock's values written back as integers."""
    series = dict(schedule.series)
    out = {}
    if any(series_name(t.id) in series for t in declaration):
        out[SCHEDULE_KEY] = [
            dict(
                transporter_id=t.id,
                schedule=series_to_dict(series[series_name(t.id)], value="availability"),
            )
            for t in declaration
        ]
    rotors = getattr(declaration, "rotors", ())
    entries = []
    for r in rotors:
        entry = {}
        if torque_series(r.id) in series:
            entry["torque"] = series_to_dict(series[torque_series(r.id)], value=TORQUE_VALUE)
        if lock_series(r.id) in series:
            entry["lock"] = [
                {"time": time, LOCK_VALUE: int(held)} for time, held in series[lock_series(r.id)]
            ]
        if direction_series(r.id) in series:
            entry["direction"] = [
                {"time": time, DIRECTION_VALUE: int(held)}
                for time, held in series[direction_series(r.id)]
            ]
        if drag_series(r.id) in series:
            entry["drag"] = series_to_dict(series[drag_series(r.id)], value=DRAG_VALUE)
        if entry:
            entries.append(dict(rotor_id=r.id, **entry))
    if entries:
        out[ROTOR_SCHEDULE_KEY] = entries
    couplings = getattr(declaration, "couplings", ())
    coupling_entries = []
    for c in couplings:
        if resistance_series(c.id, 0, 0) not in series:
            continue
        g = len(c.rotors)
        base_pts = series[resistance_series(c.id, 0, 0)]
        res_out = []
        for idx_t, (time, _) in enumerate(base_pts):
            mat = [[0.0] * g for _ in range(g)]
            for i in range(g):
                for j in range(i, g):
                    val = series[resistance_series(c.id, i, j)][idx_t][1]
                    mat[i][j] = val
                    mat[j][i] = val
            res_out.append({"time": time, "matrix": mat})
        coupling_entries.append(dict(coupling_id=c.id, resistance=res_out))
    if coupling_entries:
        out[ROTOR_COUPLING_SCHEDULE_KEY] = coupling_entries
    return out


def _assemble_coupled_resistance(declaration, T, drag_cols, resistance_blocks):
    """Assemble global [T, W, W] physical resistance R_phys and Cholesky transpose
    C_phys = L_phys^T in rad_per_s (FR-85 / FR-87 single source of truth).

    drag_cols: {rotor_id: np.ndarray[T]} in rad_per_s for rotors with overridden drag; omitted
        rotors default to r.gamma.
    resistance_blocks: {coupling_id: np.ndarray[T, g, g]} symmetric SPD in rad_per_s (in each
        coupling's declared rotor order) for overridden couplings; omitted couplings default to
        c.resistance_rad.
    """
    rotors = declaration.rotors
    W = len(rotors)
    rotor_idx = {r.id: w for w, r in enumerate(rotors)}
    r_mats = np.zeros((T, W, W), dtype=np.float64)
    l_mats = np.zeros((T, W, W), dtype=np.float64)
    for w, r in enumerate(rotors):
        if r.id in drag_cols:
            gamma_t = np.asarray(drag_cols[r.id], dtype=np.float64)
        else:
            gamma_t = np.full(T, r.gamma, dtype=np.float64)
        r_mats[:, w, w] = gamma_t
        l_mats[:, w, w] = np.where(gamma_t > 0.0, np.sqrt(np.maximum(gamma_t, 0.0)), 0.0)
    for c in declaration.couplings:
        idx = [rotor_idx[rid] for rid in c.rotors]
        # Permute into ascending global rotor index order before Cholesky so the
        # assembled L^T (chol_t) is strictly upper-triangular on the global [W, W] grid.
        order = np.argsort(idx)
        idx_sorted = np.asarray(idx, dtype=int)[order]
        if c.id in resistance_blocks:
            if T:
                blocks = np.asarray(resistance_blocks[c.id], dtype=np.float64)
                blocks_sorted = blocks[:, order[:, None], order[None, :]]
                chol_blocks = np.linalg.cholesky(blocks_sorted)
                r_mats[:, idx_sorted[:, None], idx_sorted[None, :]] = blocks_sorted
                l_mats[:, idx_sorted[:, None], idx_sorted[None, :]] = chol_blocks
        elif T:
            block = np.asarray(c.resistance_rad, dtype=np.float64)
            block_sorted = block[np.ix_(order, order)]
            chol_block = np.linalg.cholesky(block_sorted)
            r_mats[:, idx_sorted[:, None], idx_sorted[None, :]] = block_sorted
            l_mats[:, idx_sorted[:, None], idx_sorted[None, :]] = chol_block
    return r_mats, np.swapaxes(l_mats, -2, -1).copy()


def assemble_coupled_resistance_step(declaration, *, drag_by_id=None, resistance_by_id=None):
    """Assemble one step's global [W, W] (R_phys, C_phys = L_phys^T) in rad_per_s (FR-87).

    drag_by_id: optional {rotor_id: float} in each rotor's declared drag.per units.
    resistance_by_id: optional {coupling_id: 2D symmetric matrix} in each coupling's declared
        resistance.per units (already validated via validate_live_spd_matrix).
    Calls _assemble_coupled_resistance directly for 0-ULP parity with control_values.
    """
    drag_cols = {}
    if drag_by_id:
        by_rotor = {r.id: r for r in declaration.rotors}
        for rid, val in drag_by_id.items():
            r = by_rotor[rid]
            arr = np.asarray([float(val)], dtype=np.float64)
            drag_cols[rid] = arr / (2.0 * math.pi) if r.drag_per == "Hz" else arr
    res_blocks = {}
    if resistance_by_id:
        by_coupling = {c.id: c for c in declaration.couplings}
        for cid, mat_decl in resistance_by_id.items():
            c = by_coupling[cid]
            arr = np.asarray(mat_decl, dtype=np.float64)
            block = arr / (2.0 * math.pi) if c.resistance_per == "Hz" else arr
            res_blocks[cid] = block[None, :, :]
    r_mats, chol_t = _assemble_coupled_resistance(declaration, 1, drag_cols, res_blocks)
    return r_mats[0], chol_t[0]


def control_values(spec, declaration, times):
    """Each population's availability at `times` (the change times) from its schedule, or 1
    where the definition declares none; version 1's availability is 1 on every declared
    population's patch, constant over the run."""
    if isinstance(declaration, PopulationAxis):
        schedule = declared_schedule(spec, KIND_ID)
        names = set() if schedule is None else set(schedule.names)
        T = len(times)

        def column(name, default):
            if name in names:
                return np.asarray(schedule.values(name, times), dtype=float)
            return np.full(T, default)

        populations = [column(series_name(t.id), 1.0) for t in declaration]
        out = dict(
            cycle_availability=np.stack(populations, axis=-1) if populations else np.ones((T, 0))
        )
        if isinstance(declaration, RotorDeclaration):  # FR-61, FR-62, FR-85.
            rotors = declaration.rotors
            out["rotor_torque_pN_nm"] = np.stack([column(torque_series(r.id), 0.0) for r in rotors], axis=-1)
            out["rotor_lock"] = np.stack([column(lock_series(r.id), 0.0) for r in rotors], axis=-1)
            if declaration.scheduled_direction:
                out["rotor_direction"] = np.stack(
                    [column(direction_series(r.id), 1.0) for r in rotors], axis=-1
                )
            if declaration.couplings and (
                declaration.scheduled_resistance or declaration.scheduled_drag
            ):
                drag_cols = {}
                for r in rotors:
                    if drag_series(r.id) in names:
                        vals = column(drag_series(r.id), r.drag_value)
                        drag_cols[r.id] = vals / (2.0 * math.pi) if r.drag_per == "Hz" else vals
                res_blocks = {}
                for c in declaration.couplings:
                    if resistance_series(c.id, 0, 0) in names:
                        g = len(c.rotors)
                        blocks = np.zeros((T, g, g), dtype=np.float64)
                        for i in range(g):
                            for j in range(i, g):
                                col = column(resistance_series(c.id, i, j), 0.0)
                                if c.resistance_per == "Hz":
                                    col = col / (2.0 * math.pi)
                                if T:
                                    blocks[:, i, j] = col
                                    blocks[:, j, i] = col
                        res_blocks[c.id] = blocks
                r_mats, chol_t = _assemble_coupled_resistance(declaration, T, drag_cols, res_blocks)
                out["rotor_resistance_matrix_ctrl"] = r_mats
                out["rotor_resistance_chol_ctrl"] = chol_t
            elif declaration.scheduled_drag:
                drag_cols = []
                for r in rotors:
                    if drag_series(r.id) in names:
                        vals = column(drag_series(r.id), r.drag_value)
                        drag_cols.append(vals / (2.0 * math.pi) if r.drag_per == "Hz" else vals)
                    else:
                        drag_cols.append(np.full(T, r.gamma, dtype=np.float64))
                out["rotor_drag_gamma"] = np.stack(drag_cols, axis=-1)
        return out
    patches = [p.id for p in spec.model.membranes]
    present = np.zeros(spec.execution.membrane_capacity)
    for t in declaration:
        present[patches.index(t.patch)] = 1.0
    return dict(transporter_availability=np.tile(present, (len(times), 1)))


def moved_rows(declaration):
    """The role at the patch's two nodes, each under its law (held fuel's rows are read, never
    moved; finite fuel, when admitted, adds its rows at the fuel node)."""
    if isinstance(declaration, PopulationAxis):
        return tuple(
            (species, node, t.law) for t in declaration for species, node in _rows(t, held=False)
        )
    out = []
    for t in declaration:
        out += [(t.role, t.inside, t.law), (t.role, t.outside, t.law)]
        if t.fuel_kind == FINITE:
            out += [(row, t.fuel_node, t.law) for row in t.fuel_rows]
    return tuple(out)


def role_species(declaration):
    """Each population as §5.2's admission reads it (F's EntityBinding; D142), in declared order and
    in either layout: the law it runs; the species each role its law's change rows name binds (the
    roles of registry/laws.cycle_changes' "role@end"); the node at each end those rows name, N at
    the population's N end (its host's end a, the cell, or b, the outside node; version 1's are
    always a) and P at the other; and its values for the law's parameter-named counts (the
    stoichiometry, for both built-in laws)."""
    from cells.modules import EntityBinding, cycle_changes

    hosted = hosted_laws()
    out = []
    for t in declaration:
        if isinstance(declaration, PopulationAxis):
            roles, values = dict(t.roles), dict(t.parameters)
            n_node, p_node = (t.inside, t.outside) if t.n_end == "a" else (t.outside, t.inside)
        else:  # Version 1's: N is the cell, as the general form's one-to-one map reads it.
            roles = {VERSION_1_ROLE[t.law]: t.role, **dict(zip(FUEL_ROLES, t.fuel_rows, strict=True))}
            values, n_node, p_node = {"stoichiometry": t.stoichiometry}, t.inside, t.outside
        rows = cycle_changes(hosted[t.law])
        named = [row["role"].split("@") for row in rows]
        counts = {
            name
            for row in rows
            for name in forms.count_parameters(row["per_cycle"])
        }
        node = {"N": n_node, "P": p_node}
        out.append(
            EntityBinding(
                t.law,
                MappingProxyType({role: roles[role] for role in dict.fromkeys(r for r, _ in named)}),
                MappingProxyType({end: node[end] for end in dict.fromkeys(e for _, e in named)}),
                MappingProxyType({name: values[name] for name in sorted(counts)}),
            )
        )
    return tuple(out)


def held_rows(declaration):
    """Held fuel's rows at its node: read at every stage, moved by nothing (gap 8, one writer)."""
    if isinstance(declaration, PopulationAxis):
        return tuple(dict.fromkeys(row for t in declaration for row in _rows(t, held=True)))
    return tuple(
        (row, t.fuel_node) for t in declaration if t.fuel_kind == HELD for row in t.fuel_rows
    )


def bound_rate(spec, declaration):
    """B7's definition-time term (1/s, gap 5) by the charge rule's rows (_charge_bound): the
    charged populations' slopes on a cell's held patches over those patches' capacitance, and on a
    loose patch over its own; the largest. A pump's slope is bounded by k S_ATP n² e F/(RT): the
    role's saturation and e^a at most 1 (forward or stalled), S_ATP at the held fuel's declared
    amount."""
    if isinstance(declaration, PopulationAxis):
        return _population_bound_rate(spec, declaration)
    m = spec.model
    charged = [t for t in declaration if t.law == PROTON_LAW]
    if not charged:
        return 0.0
    ids = list(m.species_ids)
    nodes = {node.id: node for node in (*m.cells, *m.extracellular)}
    slopes = []
    for t in charged:
        fuel = nodes[t.fuel_node]
        atp = fuel.initial_amount_fmol[ids.index(t.fuel_rows[0])] / fuel.volume_pL
        cycles = t.capacity_fmol_s * atp / (atp + t.km_atp_mM)
        slope = t.stoichiometry**2 * F / (R * m.temperature_K) * CHARGE_PER_FMOL * cycles
        slopes.append((t.patch, slope))
    return _charge_bound(m, slopes)


def _charge_bound(m, slopes):
    """The charge rule's largest row (1/s; surface_pump.explicit_rate_bound) from `slopes`,
    ((patch ID, S), ...) per population: a cell's held patches' slopes over the capacitance of all
    its held patches, and a loose patch's, one that faces a floating node, over its own. No other
    outside node has a row: a held bath, the gauge and a node that a face names are held."""
    from cells.modules import floating_nodes

    floating = floating_nodes(m)
    row_of, capacitance, conductance = {}, {}, {}
    for patch in m.membranes:
        row = ("patch", patch.id) if patch.outside in floating else ("cell", patch.inside)
        row_of[patch.id] = row
        capacitance[row] = capacitance.get(row, 0.0) + patch.capacitance_F
    for patch_id, slope in slopes:
        row = row_of[patch_id]
        conductance[row] = conductance.get(row, 0.0) + slope
    return max((g / capacitance[row] for row, g in conductance.items()), default=0.0)


# ---------------------------------------------------------------------------- the stage


def _concentrations(state, p, *, xp):
    """Every node's concentrations (mM) at `state`; padded nodes read 1."""
    from cells.modules import physical_amounts

    ci, co = physical_amounts(state, p)
    return (
        xp.where(p.active, ci / p.volume, 1.0),
        xp.where(p.outside_active, co / p.extracellular_volume, 1.0),
    )


def gather(state, p, *, xp):
    """(role inside, role outside, fuel [3, membrane]) concentrations per membrane slot."""
    ci, co = _concentrations(state, p, xp=xp)
    inside, outside = ci[:, p.membrane_cell], co[:, p.membrane_outside]  # [S, membrane]
    slots = xp.arange(p.transporter_role.shape[-1])
    fuel = inside[p.transporter_fuel_rows, slots[None, :]]
    return inside[p.transporter_role, slots], outside[p.transporter_role, slots], fuel


def proton_law(c_in, c_out, voltage, fuel, p, *, xp):
    """The proton kernel's (Inputs, Parameters) per membrane slot. Its c° is 1000 mM, so its
    Δ_rG'° is the registry's at c0 plus RT ln(1000 mM / c0)."""
    delta_g0 = p.transporter_drive0_J_mol + R * p.temperature * (
        math.log(proton.STANDARD_STATE_mM) - xp.log(p.transporter_c0_mM)
    )
    i = proton.Inputs(c_in, c_out, voltage, fuel[0], fuel[1], fuel[2], p.temperature)
    q = proton.Parameters(
        p.transporter_capacity_fmol_s,
        p.transporter_stoichiometry,
        p.transporter_km_role_mM,
        p.transporter_km_atp_mM,
        delta_g0,
        p.transporter_ph_ref,
        p.transporter_ph_band,
    )
    return i, q


def patch_voltage(potentials, p, *, xp):
    """[membrane] each patch's voltage, phi(inside cell) - phi(outside node) (V), from the stage's
    node potentials (cells, then outside nodes); 0 on padded patches."""
    n = p.active.size
    return xp.where(
        p.membrane_active, potentials[p.membrane_cell] - potentials[n + p.membrane_outside], 0.0
    )


def static_head_V(inputs, parameters, *, xp):
    """[membrane] the proton law's static head (V): the patch voltage where dG_cyc = 0,
    (d_rG'_ATP / n + RT ln(h_out / h_in)) / F, at the inputs' concentrations."""
    return (
        proton.chemical_drive(inputs, parameters, xp=xp) / parameters.protons_per_cycle
        + R * inputs.temperature_K * (xp.log(inputs.h_out_mM) - xp.log(inputs.h_in_mM))
    ) / F


def kinetics(state, potentials, availability, p, *, xp):
    """(cycles, ΔG_cyc, Δ_rG'_ATP, domain) per membrane slot, each declared law on its slots."""
    c_in, c_out, fuel = gather(state, p, xp=xp)
    voltage = patch_voltage(potentials, p, xp=xp)
    cycles = energy = drive = xp.zeros_like(c_in)
    valid = xp.ones(c_in.shape, dtype=bool)
    if p.transporter_neutral.shape[-1]:  # Static: the neutral law is declared.
        mask = p.transporter_neutral
        i = neutral.Inputs(
            c_in, c_out, fuel[0], fuel[1], fuel[2],
            p.transporter_drive0_J_mol, p.transporter_c0_mM, p.temperature,
        )  # fmt: skip
        q = neutral.Parameters(
            p.transporter_capacity_fmol_s,
            p.transporter_stoichiometry,
            p.transporter_km_role_mM,
            p.transporter_km_atp_mM,
        )
        r = neutral.kinetics(i, q, availability, xp=xp)
        cycles = xp.where(mask, r.cycles_fmol_s, cycles)
        energy = xp.where(mask, r.cycle_free_energy_J_mol, energy)
        drive = xp.where(mask, r.chemical_drive_J_mol, drive)
        valid = valid & xp.where(mask, neutral.domain_valid(i, q, availability, xp=xp), True)
    if p.transporter_proton.shape[-1]:  # Static: the proton law is declared.
        mask = p.transporter_proton
        i, q = proton_law(c_in, c_out, voltage, fuel, p, xp=xp)
        r = proton.kinetics(i, q, availability, xp=xp)
        cycles = xp.where(mask, r.cycles_fmol_s, cycles)
        energy = xp.where(mask, r.cycle_free_energy_J_mol, energy)
        drive = xp.where(mask, r.chemical_drive_J_mol, drive)
        valid = valid & xp.where(mask, proton.domain_valid(i, q, availability, xp=xp), True)
    return cycles, energy, drive, valid


def role_rows(p, species, *, xp):
    """[S, membrane]: the role's row on every patch that carries a population."""
    return (xp.arange(species)[:, None] == p.transporter_role[None, :]) & p.transporter_present


def supply_record(cycles, p, species, *, xp):
    """Held fuel's maintenance per cycle, [S, membrane]: +1 ATP, −1 ADP, −1 Pi."""
    rows = xp.arange(species)[:, None]
    held = p.transporter_held & p.transporter_present
    record = xp.zeros((species, cycles.shape[-1]), dtype=cycles.dtype)
    for k, coefficient in enumerate(SUPPLY_PER_CYCLE):
        at = (rows == p.transporter_fuel_rows[k][None, :]) & held
        record = record + xp.where(at, coefficient * cycles, 0.0)
    return record


def rates(state, potentials, control, p, *, xp):
    """The stage's moves, the kind's derivatives, heat and work (§7.4 (k), the rates hook)."""
    if MARK in type(p)._fields:  # Static: the population axis's layout.
        return _population_rates(state, potentials, control, p, xp=xp)
    from cells.modules import KindRates

    cycles, energy, drive, valid = kinetics(
        state, potentials, control.transporter_availability, p, xp=xp
    )
    moved = xp.where(valid, cycles, 0.0)
    species = state.amount_increment.shape[0]
    outward = xp.where(
        role_rows(p, species, xp=xp), (p.transporter_stoichiometry * moved)[None, :], 0.0
    )
    heat = -1e-3 * moved * energy
    work = xp.where(p.transporter_held, -1e-3 * moved * drive, 0.0)
    return KindRates(
        cell=-scatter(outward, state.amount_increment, (p.membrane_cell,), xp=xp),
        outside=scatter(
            outward, state.extracellular_amount_increment, (p.membrane_outside,), xp=xp
        ),
        derivatives=dict(
            transporter_cycles=moved,
            transporter_dissipated_energy_pJ=heat,
            transporter_metabolic_work_pJ=work,
            transporter_fuel_supplied_fmol=supply_record(moved, p, species, xp=xp),
        ),
        heat_pJ_s=heat,
        work_pJ_s=work,
        membrane_flux=outward,  # Gap 9: joins the patches' flux and current.
        valid=xp.all(valid),  # The laws' domains at the stage's read and potentials.
    )


def readouts(state, read, potentials, control, p, *, xp):
    """READOUT_COLUMNS per patch at the observed row's read and potentials; zero where no
    population."""
    if MARK in type(p)._fields:  # Static: the population axis's layout.
        return _population_readouts(read, potentials, control, p, xp=xp)
    del state
    values = kinetics(read, potentials, control.transporter_availability, p, xp=xp)[:3]
    return tuple(xp.where(p.transporter_present, value, 0.0) for value in values)


def stage_term(read, potentials, control, p, *, xp):
    """[cells, then outside nodes] conductance (S) of the charged populations at the stage (gap
    5): each proton pump's electrogenic slope n F |d cycles/dV|, the kernel's own conductance, at
    the stage's read and patch voltage, at both of its patch's ends, so a pump driven past its
    static head into reverse counts its e^a at the cell and at a face-free compartment's node
    (module docstring). Without potentials (membrane_rate called bare) the slope is taken at the
    static head, the forward regime's maximum."""
    if MARK in type(p)._fields:  # Static: the population axis's layout.
        return _population_stage_term(read, potentials, control, p, xp=xp)
    from cells.models.surface_pump_v3 import patch_node_conductance

    n = p.active.size
    if not p.transporter_proton.shape[-1]:  # Static: no charged law is declared.
        return xp.zeros(n + p.outside_active.size)
    c_in, c_out, fuel = gather(read, p, xp=xp)
    i, q = proton_law(c_in, c_out, xp.zeros_like(c_in), fuel, p, xp=xp)
    if potentials is None:  # Structure, not a value: the caller passes no potentials.
        voltage = static_head_V(i, q, xp=xp)
    else:
        voltage = patch_voltage(potentials, p, xp=xp)
    slope = proton.electrogenic_conductance_S(
        i._replace(voltage_V=voltage), q, control.transporter_availability, xp=xp
    )
    slope = xp.where(p.transporter_proton & p.membrane_active, slope, 0.0)
    return patch_node_conductance(slope, p, xp=xp)


# ---------------------------------------------------------------------------- the checks


def ledger_terms(state, p, *, xp):
    """The role's cumulative inward transfers at both nodes (n x cycles), heat and work."""
    if MARK in type(p)._fields:  # Static: the population axis's layout.
        return _population_ledger_terms(state, p, xp=xp)
    species = state.amount_increment.shape[0]
    moved = p.transporter_stoichiometry * state.transporter_cycles
    outward = xp.where(role_rows(p, species, xp=xp), moved[None, :], 0.0)
    return dict(
        cell=-scatter(outward, state.amount_increment, (p.membrane_cell,), xp=xp),
        outside=scatter(
            outward, state.extracellular_amount_increment, (p.membrane_outside,), xp=xp
        ),
        heat_pJ=state.transporter_dissipated_energy_pJ,
        work_pJ=state.transporter_metabolic_work_pJ,
    )


def domain(state, p, *, xp):
    """The kind's own fields: finite, and exact zeros where they do not apply (no population, no
    held fuel, a row that is not held fuel)."""
    if MARK in type(p)._fields:  # Static: the population axis's layout.
        return _population_domain(state, p, xp=xp)
    present = p.transporter_present
    valid = xp.asarray(True)
    for name in (
        "transporter_cycles",
        "transporter_dissipated_energy_pJ",
        "transporter_metabolic_work_pJ",
    ):
        value = getattr(state, name)
        valid = valid & xp.all(xp.isfinite(value)) & xp.all(xp.where(present, True, value == 0))
    held = p.transporter_held & present
    valid = valid & xp.all(xp.where(held, True, state.transporter_metabolic_work_pJ == 0))
    record = state.transporter_fuel_supplied_fmol
    rows = xp.arange(record.shape[0])[:, None]
    fuel = xp.zeros(record.shape, dtype=bool)
    for k in range(len(FUEL_ROLES)):
        fuel = fuel | (rows == p.transporter_fuel_rows[k][None, :])
    return valid & xp.all(xp.isfinite(record)) & xp.all(xp.where(fuel & held, True, record == 0))


# ============================================================================ the population axis
# Seam A's general layout (docs/CORE_SEAMS_DESIGN.md §3, §14 ruling 1 (A3), §16 and §19; the kinds
# owner's design statement 1, confirmed 18 November 2026): populations on their own axis, any
# number per host, each running its law's general form (laws/cycles/forms.py: data only) in
# one generic program over layout arrays. A form no population declares has zero-size arrays and is
# not traced. Every free energy is the kind's, from the species registry:
#     x_m = g°_m + sum_k nu_mk ln c_k - q_m psi,   psi = F (phi_N - phi_P) / RT,
#     J+ = k a S,   J = J+ (1 - e^x) (sign-exact),   J- = J+ e^x.
# This pass's limits (the lead's conditions on statement 1): hosts are membrane patches; held rows
# are neutral, so a charged held row (seam C's ATP4- with forms included) is out of scope. Chemistry
# at P, a mode changing a species at P without changing it at N, is admitted (K3), and a charged
# row changed at one end only is bounded by the material term (K3b; module docstring).
# The monomial form (K6, the lead's rulings of 20 November 2026; forms.py) runs on the same axis:
# - its fields (MONOMIAL_FIELDS) exist only where a declared law runs it, so every other world keeps
#   its fields and programs;
# - its references resolve at the parse into free slots (a species at an end): read roles are
#   bound like roles and never moved, and a registry form or a total is read only where a declared
#   closure holds the row, with beta from the species registry alone (the binding owner's three
#   conditions); its log k's CitedConstant is converted once, at the world's T (cited_log_k);
# - its slopes land on rows by species and end, its domain is one-sided (x <= 80), and its bare
#   stage and material terms (no potentials) fail closed, since its S reads psi.

MARK = "cycle_host"  # The population axis's first layout field: the traced hooks' static switch.
GENERAL_FIELDS = (
    "id",
    "host",
    "law",
    "orientation",
    "capacity_fmol_s",
    "roles",
    "parameters",
    "held_rows",
)
ENDS = ("a", "b")  # A host's ends: a patch's cell (a) and its outside node (b).
FORM_CODES = MappingProxyType(
    {"factored": 0, "diagram": 1, "net_flow": 2, "monomial": 3, "serial_loaded": 4}
)
# Seam D's non-negative heat booking (CORE_SEAMS §6.1), which the kind admits beyond the tableau
# (K2): the core books a picked kind's heat fields as dt (q_start + q_end) / 2.
TRAPEZOID_BOOKING = "cells.heat.trapezoid_nonnegative@1"
MAX_ABS_AFFINITY_OVER_RT = 80.0  # Per mode, as version 1's laws (§3.2).
# Version 1's keys read on the population axis (statement 1, §1): the role's name in each law's form.
VERSION_1_ROLE = MappingProxyType({PROTON_LAW: "proton", NEUTRAL_LAW: "role"})
GENERAL_STATE_AXES = (
    ("cycle_count", ("cycle_mode", "cycle_population")),
    ("cycle_dissipated_energy_pJ", ("cycle_population",)),
    ("cycle_metabolic_work_pJ", ("cycle_population",)),
    ("cycle_supplied_fmol", ("species", "cycle_population")),
)
DIAGRAM_FIELDS = (
    "log_k0",  # [D, P]: each edge direction's ln k0; slots e, E + e and the zero slot 2E
    "orders",  # [D, K, P]
    "zeta",  # [D, P]
    "term_slots",  # [T, J, P]: the directional diagrams
    "term_root",  # [T, P]
    "term_present",  # [T, P]
    "term_orders",  # [T, K, P]
    "term_zeta",  # [T, P]
    "plus_slots",  # [M, L, P]
    "minus_slots",  # [M, L, P]
    "plus_orders",  # [M, K, P]
    "plus_zeta",  # [M, P]
    "cut_slots",  # [M, C, I, P]: each cycle's contraction's diagrams
    "cut_present",  # [M, C, P]
    "cut_orders",  # [M, C, K, P]
    "cut_zeta",  # [M, C, P]
    "edge_states",  # [E, 2, P]
    "edge_present",  # [E, P]
    "state_present",  # [S, P]
    "log_scale",  # [P]: ln omega
    "ln_standard",  # [P]: ln c° of the diagram's activities
)
NET_FLOW_FIELDS = ("weight", "counts", "standard_RT", "charge", "shift", "present")
GENERAL_LAYOUT_FIELDS = (
    MARK,  # [P]: the host-table row of each population's host
    "cycle_present",  # [P]: each population present (Q2's presence: a closer's gate ands it)
    "cycle_n_at_b",  # [P]: N is the host's end b
    "cycle_capacity_fmol_s",  # [P]
    "cycle_form",  # [P]: FORM_CODES
    "cycle_row_species",  # [K, P]
    "cycle_row_at_n",  # [K, P]
    "cycle_row_present",  # [K, P]
    "cycle_row_held",  # [K, P]
    "cycle_row_charged",  # [K, P]
    "cycle_nu",  # [M, K, P]
    "cycle_mode_present",  # [M, P]
    "cycle_standard_RT",  # [M, P]: g°_m
    "cycle_charge_moved",  # [M, P]: q_m, N to P
    "cycle_moved_standard_RT",  # [M, P]: the moved rows' standard part, sigma_m
    "cycle_held_standard_RT",  # [M, P]: the held rows'
    "cycle_sat_row",  # [M, F, P]
    "cycle_sat_log_k",  # [M, F, P]
    "cycle_sat_hill",  # [M, F, P]
    "cycle_sat_present",  # [M, F, P]
    "cycle_band_row",  # [B, P]
    "cycle_band_center",  # [B, P]
    "cycle_band_width",  # [B, P]
    "cycle_band_present",  # [B, P]
    *(f"cycle_dg_{name}" for name in DIAGRAM_FIELDS),
    *(f"cycle_nf_{name}" for name in NET_FLOW_FIELDS),  # [M, U, P], counts [M, U, K, P]
)
# The monomial form's fields (K6), only where a declared law runs it (declared_fields), so a
# definition without one keeps today's fields and programs: its free slots (each a species at an
# end, R), and each mode's tables over them (forms.monomial_tables; Q factors, G terms each).
MONOMIAL_FIELDS = (
    "cycle_mono_slot_species",  # [R, P]
    "cycle_mono_slot_at_n",  # [R, P]
    "cycle_mono_slot_present",  # [R, P]
    "cycle_mono_slot_row",  # [R, P]: the row a slot is (its species at its end), else 0
    "cycle_mono_slot_is_row",  # [R, P]
    "cycle_mono_log_k",  # [M, P]
    "cycle_mono_orders",  # [M, R, P]
    "cycle_mono_zeta",  # [M, P]
    "cycle_mono_power",  # [M, Q, P]
    "cycle_mono_term_log_k",  # [M, Q, G, P]
    "cycle_mono_term_q",  # [M, Q, G, R, P]
    "cycle_mono_term_eta",  # [M, Q, G, P]
    "cycle_mono_term_present",  # [M, Q, G, P]
    "cycle_mono_share",  # [M, P]
    "cycle_mono_ln_standard",  # [P]: ln c° of the form's activities
)
# FR-78: reversible serial loaded motor kinetics fields, only where a declared law runs it.
SERIAL_LOADED_FIELDS = (
    "cycle_serial_present",  # [P]
    "cycle_serial_energy_kT",  # [P]: E (k_BT)
    "cycle_serial_drive_split",  # [P]: alpha in [0, 1]
    "cycle_serial_inh_row",  # [P]: inhibitory row index (0 when uninhibited)
    "cycle_serial_inh_present",  # [P]: whether inhibitory binding is active
    "cycle_serial_inh_k_mM",  # [P]: K_I (mM; 1.0 when uninhibited)
)
GENERAL_CONTROL_FIELDS = ("cycle_availability",)
GENERAL_READOUT_COLUMNS = (
    "cycle_rate_fmol_s",
    "cycle_free_energy_J_mol",
    "cycle_held_drive_J_mol",
)
# K4, the proton readouts: each asking population's potential difference and proton-motive force
# across its host, P less N. A population asks with its optional proton_readout key, naming its
# free-proton species row, and these fields and columns exist only where one does
# (declared_fields), so a definition without the key keeps today's fields, columns and records
# (the lead's ruling (b), 20 November 2026).
PROTON_READOUT_KEY = "proton_readout"
PROTON_READOUT_FIELDS = (
    "cycle_pmf_species",  # [P]: the population's free-proton species row
    "cycle_pmf_present",  # [P]: the population asks for the readouts
)
# K3b: the moved charged rows a mode changes at one end without changing their species at the
# other (chemistry at that end), only where a population declares such a mode (declared_fields):
# the material term bounds them though charged.
END_CHEMISTRY_FIELDS = ("cycle_row_end_chemistry",)  # [K, P]
# A law's own material bound (module docstring): the populations whose law declares a material term,
# only where one does (declared_fields), so every other world keeps its fields and programs.
MATERIAL_FIELDS = ("cycle_material",)  # [P]
# FR-34's current readout (D251, D252): a population asks with its optional key current_readout
# (true), and the field and column exist only where one does, as K4's (declared_fields).
CURRENT_READOUT_KEY = "current_readout"
CURRENT_READOUT_FIELDS = ("cycle_current_present",)  # [P]: the population asks
CURRENT_READOUT_COLUMNS = ("cycle_current_A",)  # [P]: _charge_current, outward-positive (A)
# FR-50's one-way records on the population axis (the module docstring), only where a population
# asks (declared_fields), as version 1's (V1_ONE_WAY_STATE_AXES).
GENERAL_ONE_WAY_STATE_AXES = (
    ("cycle_forward_fmol", ("cycle_mode", "cycle_population")),  # Forward cycles, cumulative.
    ("cycle_backward_fmol", ("cycle_mode", "cycle_population")),  # Backward cycles, cumulative.
    ("cycle_one_way_gap_relative", ("cycle_mode", "cycle_population")),  # The running max of r.
)
GENERAL_ONE_WAY_FIELDS = ("cycle_one_way",)  # [P]: the population records.
GENERAL_ONE_WAY_RECORD = OneWayRecord(
    "cycle_count", "cycle_forward_fmol", "cycle_backward_fmol", "cycle_one_way_gap_relative"
)
PROTON_READOUT_COLUMNS = (
    "cycle_membrane_potential_V",  # [P]: delta psi = phi_P - phi_N
    "cycle_proton_motive_force_V",  # [P]: delta p = delta psi + (RT/F) ln(h_P / h_N)
)
# The hooks only the population axis has: absent for version 1's entry, so its programs stay
# today's (KindFields.without; @3's material_rate adds a check when any kind declares one).
POPULATION_HOOKS = ("material_term", "view_sets", "standard_free_energies")
INV_LN10 = 1.0 / math.log(10.0)
LN_PH_STANDARD = math.log(1000.0)  # pH = -log10(c / 1000 mM)
# The rotor axis (FR-61, FR-62; the module docstring's section): the model key's dict form, its rotors'
# fields and keys, their state, layout, controls and readouts, and the hooks only a declaration with
# rotors has (absent elsewhere, so every rotorless definition keeps its fields and programs).
POPULATIONS_KEY, ROTORS_KEY = "populations", "rotors"
ROTOR_COUPLINGS_KEY = "rotor_couplings"
ROTOR_COUPLING_FIELDS = ("id", "rotors", "resistance")
RESISTANCE_FIELDS = ("per", "matrix")
ROTOR_FIELDS = ("id", "host", "count", "drag")
ROTOR_OPTIONAL = ("turned_by", "external_source")
DRAG_FIELDS = ("value", "per")
ROTOR_AXIS = "cycle_rotor"
ROTOR_STATE_AXES = (
    ("rotor_angle_rad", (ROTOR_AXIS,)),  # θ, each rotor's unwrapped angle.
    ("rotor_dissipated_energy_pJ", (ROTOR_AXIS,)),  # The entity's drag heat.
    ("rotor_external_work_pJ", (ROTOR_AXIS,)),  # The external agent's work on it, signed.
    ("rotor_population_energy_pJ", (ROTOR_AXIS,)),  # The turning population's work on it.
    ("rotor_energy_scale_pJ", (ROTOR_AXIS,)),  # rotor_energy's running scale (book).
    ("rotor_angle_scale_rad", (ROTOR_AXIS,)),  # rotor_turns' running scale (book).
)
# FR-72: booked jointly with rotor_dissipated_energy_pJ under cells.heat.trapezoid_nonnegative@1 so
# rotor_energy = W_p + W_x - D stays closed to rounding + SOLVE_SHARE at every step.
ROTOR_TRAPEZOID_WORK_FIELDS = ("rotor_external_work_pJ", "rotor_population_energy_pJ")
ROTOR_TRAPEZOID_SOLVERS = (
    "cells.solver.imex_ars222_face_electromigration@1",
    "cells.solver.imex_ars222_implicit_conductances@1",
)
ROTOR_LAYOUT_FIELDS = (
    "rotor_host",  # [W]: its patch's slot
    "rotor_present",  # [W]: Q2's presence, anded with its patch's activity
    "rotor_count",  # [W]: N_r
    "rotor_gamma",  # [W]: the drag (pN·nm·s/rad)
    "rotor_turned",  # [W]
    "rotor_population",  # [W]: the turning population's index (0 for a free rotor)
    "cycle_turns",  # [P]: the population turns a rotor
    "cycle_rotor_index",  # [P]: the rotor it turns (0 where none)
    "cycle_turning_mode",  # [P]: its turning mode's index
    "cycle_step_angle",  # [P]: Θ, its rotor's angle per cycle (rad)
    "cycle_load_share",  # [P]: λ
    "cycle_voltage_share",  # [P]: ζ
    "cycle_rotor_scale",  # [P]: N_PER_FMOL / N_r of its rotor
)
# FR-78: coupled SPD viscous resistance matrices (entity axis W last for lifecycle_axis, D148).
ROTOR_COUPLED_LAYOUT_FIELDS = (
    "rotor_resistance_matrix",  # [V, W]: symmetric block-diagonal SPD resistance R (pN·nm·s/rad)
    "rotor_resistance_chol",  # [V, W]: transposed Cholesky factor L^T (L L^T = R, so C @ w = L^T w)
    "rotor_group_matrix",  # [V, W]: transposed group map (1 at [m, rep(g)], so G^T @ x sums g)
)
ROTOR_CONTROL_FIELDS = ("rotor_torque_pN_nm", "rotor_lock")  # [W]
# FR-85: opt-in scheduled rotor state and control fields (present only when scheduled, D148).
ROTOR_DIRECTION_STATE_AXES = (("rotor_geared_turn_rad", (ROTOR_AXIS,)),)
ROTOR_DIRECTION_CONTROL_FIELDS = ("rotor_direction",)  # [W]: +1 or -1 shaft gear/sense
ROTOR_DRAG_CONTROL_FIELDS = ("rotor_drag_gamma",)  # [W]: scalar drag (pN·nm·s/rad)
ROTOR_COUPLED_CONTROL_FIELDS = (
    "rotor_resistance_matrix_ctrl",  # [V, W]: scheduled SPD physical resistance R (pN·nm·s/rad)
    "rotor_resistance_chol_ctrl",  # [V, W]: transposed Cholesky factor L^T of R
)
ROTOR_READOUT_COLUMNS = ("rotor_speed_rad_s", "rotor_population_torque_pN_nm")  # [W]
ROTOR_LEDGERS = (("rotor_energy", "rotor_energy_error_pJ"), ("rotor_turns", "rotor_turns_error_rad"))
ROTOR_HOOKS = ("control_domain", "book", "ledgers", "ledger_bounds")
ROTOR_SCHEDULE_KEY = "rotor_controls"
ROTOR_SCHEDULE_FIELDS = ("rotor_id",)
ROTOR_SCHEDULE_OPTIONAL = ("torque", "lock", "direction", "drag")
ROTOR_COUPLING_SCHEDULE_KEY = "rotor_coupling_controls"
ROTOR_COUPLING_SCHEDULE_FIELDS = ("coupling_id", "resistance")
ROTOR_COUPLING_SCHEDULE_OPTIONAL = ("per",)


class CycleAxis(NamedTuple):
    """The population axis's structure entry: its declared laws, sorted (value-free), whether a
    population asks for the proton readouts (K4), whether a mode changes a charged species at one
    end without changing it at the other (K3b), whether a population asks for its current (FR-34),
    and whether a declared law has a material term."""

    laws: tuple
    proton_readout: bool = False
    end_chemistry: bool = False
    current_readout: bool = False
    material: bool = False


class OneWayEntry(NamedTuple):
    """FR-50: the structure entry of a declaration where a population keeps one-way records, either
    layout's entry inside it. The marker keeps it distinct from every entry of today's."""

    entry: object  # Version 1's (laws, fuel kinds), or a CycleAxis.
    marker: str = ONE_WAY_KEY


class CyclePopulation(NamedTuple):
    """One population on the axis, its host's ends resolved at the parse."""

    id: str
    host: str
    law: str  # namespaced
    n_end: str  # "a" or "b": the host end that is N
    capacity_fmol_s: float
    roles: tuple  # ((role, species), ...), in the form's role order
    parameters: tuple  # ((name, value), ...), in the form's parameter order
    held_rows: tuple  # ((role, end), ...), as declared
    inside: str  # the host patch's cell (end a)
    outside: str  # its outside node (end b)
    source: object = None  # the version-1 Population an entry in today's keys was read from
    proton_readout: object = None  # K4: its free-proton species row, where it asks (else None)
    charged_roles: tuple = ()  # K3b: its roles whose species is charged, recorded at the parse
    current_readout: bool = False  # FR-34: its current read out at each observed row
    one_way: bool = False  # FR-50: its one-way cycle records


class PopulationAxis(tuple):
    """The population axis's declaration: CyclePopulations in declared order."""

    __slots__ = ()


class Rotor(NamedTuple):
    """One entity of the rotor axis (FR-61, FR-62): its declared count of identical rotors, its
    drag as declared (value and per) and as used (gamma, pN·nm·s/rad, converted once at parse),
    and who supplies its torque: the population that turns it, an outside agent, or both."""

    id: str
    host: str
    count: int
    drag_value: float
    drag_per: str
    gamma: float
    turned_by: str | None = None
    external_source: str | None = None

    @property
    def turned(self):
        return self.turned_by is not None


class RotorCoupling(NamedTuple):
    """One coupled SPD viscous resistance group of fixed-geometry rotors (FR-78): its unique ID,
    the ordered tuple of distinct rotor IDs (size 2..MAX_COUPLED_ROTORS, equal count), the
    declared drag convention and raw matrix, and the converted symmetric positive-definite matrix
    in pN·nm·s/rad."""

    id: str
    rotors: tuple
    resistance_per: str
    resistance_value: tuple  # tuple of tuples (raw declared values)
    resistance_rad: tuple  # tuple of tuples (symmetrized pN·nm·s/rad)


class RotorDeclaration(PopulationAxis):
    """The population axis with its rotors (the dict form of the model key): iterating gives the
    populations, as every population-axis hook reads them, `rotors` the rotor axis, `couplings`
    any coupled SPD resistance groups (FR-78), and internal static schedule-capability flags
    (FR-85, bound from experiment schedules at parse so static rotor worlds keep exact D148
    static absence without adding model JSON keys)."""

    def __new__(
        cls,
        populations,
        rotors,
        couplings=(),
        scheduled_direction=False,
        scheduled_drag=False,
        scheduled_resistance=False,
    ):
        out = super().__new__(cls, populations)
        out.rotors = tuple(rotors)
        out.couplings = tuple(couplings)
        out.scheduled_direction = bool(scheduled_direction)
        out.scheduled_drag = bool(scheduled_drag)
        out.scheduled_resistance = bool(scheduled_resistance)
        return out

    def with_schedule(self, schedule):
        """Return a RotorDeclaration carrying static capability flags for any FR-85 scheduled
        direction, drag, or coupled resistance series, or `self` unchanged when none are present."""
        if schedule is None:
            return self
        names = set(schedule.names)
        has_dir = any(direction_series(r.id) in names for r in self.rotors)
        has_drag = any(drag_series(r.id) in names for r in self.rotors)
        has_res = any(resistance_series(c.id, 0, 0) in names for c in self.couplings)
        if not (has_dir or has_drag or has_res):
            return self
        return RotorDeclaration(
            tuple(self),
            self.rotors,
            self.couplings,
            has_dir,
            has_drag,
            has_res,
        )

    def __eq__(self, other):
        return (
            isinstance(other, RotorDeclaration)
            and tuple.__eq__(self, other)
            and self.rotors == other.rotors
            and self.couplings == other.couplings
            and self.scheduled_direction == other.scheduled_direction
            and self.scheduled_drag == other.scheduled_drag
            and self.scheduled_resistance == other.scheduled_resistance
        )

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash(
            (
                tuple(self),
                self.rotors,
                self.couplings,
                self.scheduled_direction,
                self.scheduled_drag,
                self.scheduled_resistance,
            )
        )

    def __reduce__(self):
        if self.scheduled_direction or self.scheduled_drag or self.scheduled_resistance:
            return (
                RotorDeclaration,
                (
                    tuple(self),
                    self.rotors,
                    self.couplings,
                    self.scheduled_direction,
                    self.scheduled_drag,
                    self.scheduled_resistance,
                ),
            )
        return (RotorDeclaration, (tuple(self), self.rotors, self.couplings))

    def __repr__(self):
        if self.scheduled_direction or self.scheduled_drag or self.scheduled_resistance:
            return (
                f"RotorDeclaration({tuple(self)!r}, {self.rotors!r}, {self.couplings!r}, "
                f"{self.scheduled_direction!r}, {self.scheduled_drag!r}, "
                f"{self.scheduled_resistance!r})"
            )
        if self.couplings:
            return f"RotorDeclaration({tuple(self)!r}, {self.rotors!r}, {self.couplings!r})"
        return f"RotorDeclaration({tuple(self)!r}, {self.rotors!r})"


class RotorEntry(NamedTuple):
    """The structure entry of a declaration with rotors: the population axis's entry inside it,
    and whether any rotor is turned (the loop's static switch). The marker keeps it distinct from
    every entry of today's, so a rotorless declaration keeps its entry, fields and programs."""

    entry: object  # A CycleAxis.
    turned: bool
    marker: str = ROTORS_KEY


class CoupledRotorEntry(NamedTuple):
    """FR-78: wraps a RotorEntry only when rotor_couplings is declared, so uncoupled rotor worlds
    keep their exact RotorEntry structure_entry untouched (D148)."""

    entry: object  # A RotorEntry.
    marker: str = ROTOR_COUPLINGS_KEY


class ScheduledRotorEntry(NamedTuple):
    """FR-85: wraps a RotorEntry or CoupledRotorEntry only when scheduled direction, scalar drag,
    or coupled SPD resistance is declared in the experiment, so static rotor worlds keep their
    exact structure_entry, fields and compiled jaxpr untouched (D148)."""

    entry: object  # A RotorEntry or CoupledRotorEntry.
    direction: bool = False
    drag: bool = False
    resistance: bool = False
    marker: str = "rotor_scheduled"


def _today_keys(raw):
    """Whether an entry is in today's keys (the general form names a host)."""
    return not (isinstance(raw, dict) and "host" in raw)


def _diverts(entries):
    """Whether a declaration of entries in today's keys needs the population axis: two populations
    on one patch, or finite fuel under the neutral law (version 1 refuses both)."""
    patches, finite = [], False
    for raw in entries:
        if not isinstance(raw, dict):
            continue
        if isinstance(raw.get("patch"), str):
            patches.append(raw["patch"])
        fuel, law = raw.get("fuel"), raw.get("law")
        if (
            isinstance(fuel, dict)
            and fuel.get("kind") == FINITE
            and isinstance(law, str)
            and law
            and qualified(law) == NEUTRAL_LAW
        ):
            finite = True
    return finite or len(set(patches)) != len(patches)


def cycle_form(law_id):
    """The general form (a CycleForm) of a hosted law, or None."""
    law = hosted_laws().get(qualified(law_id))
    return None if law is None else getattr(law, "cycle", None)


def _mapped(t):
    """A version-1 Population read on the population axis (statement 1, §1's one-to-one map)."""
    params = dict(
        stoichiometry=float(t.stoichiometry), km_role_mM=t.km_role_mM, km_atp_mM=t.km_atp_mM
    )
    if t.law == PROTON_LAW:
        params |= dict(ph_ref=t.ph_ref, ph_band=t.ph_band)
    form = cycle_form(t.law)
    roles = dict(zip(FUEL_ROLES, t.fuel_rows, strict=True)) | {VERSION_1_ROLE[t.law]: t.role}
    held = tuple((role, "N") for role in FUEL_ROLES) if t.fuel_kind == HELD else ()
    return CyclePopulation(
        t.id,
        t.patch,
        t.law,
        "a",
        t.capacity_fmol_s,
        tuple((role, roles[role]) for role in form.role_names),
        tuple((name, params[name]) for name in form.parameter_names),
        held,
        t.inside,
        t.outside,
        t,
        one_way=t.one_way,
    )


def _counts(form, values):
    """Each mode's integer count per row, for a population's parameter values."""
    return forms.resolve(form, values)[0]


def _parse_general(raw, base, patches, valence, taken):
    """One entry in the general form (statement 1, §1)."""
    keys = {PROTON_READOUT_KEY, CURRENT_READOUT_KEY, ONE_WAY_KEY}  # Optional (K4, FR-34, FR-50).
    optional = keys & set(raw) if isinstance(raw, dict) else set()
    require_fields(raw, set(GENERAL_FIELDS) | optional, "a transporter population")
    name = raw["id"]
    if not isinstance(name, str) or not name or name in taken:
        raise ConfigError(f"transporter ID {name!r} must be unique among the model's IDs")
    where = f"transporter {name!r}"
    law = qualified(raw["law"], f"{where}: law")
    hosted = hosted_laws()
    if law not in hosted:
        raise ConfigError(f"{where}: law is one of {', '.join(hosted)}")
    form = getattr(hosted[law], "cycle", None)
    if form is None:
        raise ConfigError(f"{where}: {law} has no general form, so it runs on version 1's layout only")
    patch = patches.get(raw["host"])
    if patch is None:
        raise ConfigError(
            f"{where}: unknown host {raw['host']!r}: a host is a membrane patch in this pass"
        )
    orientation = raw["orientation"]
    if not (isinstance(orientation, dict) and set(orientation) == {"N"} and orientation["N"] in ENDS):
        raise ConfigError(f'{where}: orientation is {{"N": "a"}} or {{"N": "b"}} (the host end that is N)')
    capacity = finite_number(raw["capacity_fmol_s"], f"{where}: capacity_fmol_s")
    roles = raw["roles"]
    reads = form.monomial.read_roles if form.monomial is not None else ()  # Never moved (K6).
    named = (*form.role_names, *(role for role, _ in reads))
    if not (isinstance(roles, dict) and set(roles) == set(named)):
        raise ConfigError(f"{where}: roles binds each of {', '.join(named)} to a species row")
    species = [roles[role] for role in named]
    if any(s not in valence for s in species) or len(set(species)) != len(species):
        raise ConfigError(f"{where}: each role binds a distinct species row of the model")
    for role, z in (*form.roles, *reads):
        if z is not None and valence[roles[role]] != z:
            raise ConfigError(f"{where}: {law}'s role {role} has valence {z:+d}, not {roles[role]}'s")
    values = raw["parameters"]
    if not (isinstance(values, dict) and set(values) == set(form.parameter_names)):
        raise ConfigError(
            f"{where}: parameters gives {', '.join(form.parameter_names) or 'none'} (the law's)"
        )
    reasons = forms.parameter_errors(form, values)
    if reasons:
        raise ConfigError(f"{where}: " + "; ".join(reasons))
    held = raw["held_rows"]
    if not (
        isinstance(held, list)
        and all(isinstance(r, list) and len(r) == 2 and tuple(r) in form.rows for r in held)
        and len({tuple(r) for r in held}) == len(held)
    ):
        raise ConfigError(f"{where}: held_rows lists distinct rows of the law, each [role, N or P]")
    held = tuple(tuple(r) for r in held)
    proton = raw.get(PROTON_READOUT_KEY)
    readout = PROTON_READOUT_KEY in optional  # The current's readout needs no proton row.
    if readout and not (isinstance(proton, str) and valence.get(proton) == 1):
        raise ConfigError(
            f"{where}: {PROTON_READOUT_KEY} names the model's free-proton species row (valence "
            "+1), whose concentrations at the N and P ends give the population's proton-motive "
            "force"
        )
    current = raw.get(CURRENT_READOUT_KEY, False)
    if not isinstance(current, bool):
        raise ConfigError(
            f"{where}: {CURRENT_READOUT_KEY} is true or false (true reads the population's "
            "current out at each observed row)"
        )
    population = CyclePopulation(
        name,
        patch.id,
        law,
        orientation["N"],
        capacity,
        tuple((role, roles[role]) for role in named),
        tuple((p.name, values[p.name]) for p in form.parameters),  # As declared.
        held,
        patch.inside,
        patch.outside,
        proton_readout=proton,
        charged_roles=tuple(role for role in named if valence[roles[role]] != 0),
        current_readout=current,
        one_way=_one_way(raw, where),
    )
    _check_population(population, form, hosted[law], valence, where)
    return population


def _check_population(t, form, law, valence, where):
    """A population's rows and modes against the pass's rules (statement 1, §2; Q3, Q4), FR-50's
    refusal of one-way records on a net-flow form, and an electroneutral law's own statement."""
    if t.one_way and form.kinetics == "net_flow":
        raise ConfigError(
            f"{where}: {ONE_WAY_KEY} records are refused on {t.law}, whose modes run the net-flow "
            "form: it gives each mode's net rate alone, with no one-way cycle rates J+ and J- "
            "(FR-50, version 1)"
        )
    roles, held = dict(t.roles), set(t.held_rows)
    for role, end in held:
        if valence[roles[role]] != 0:
            raise ConfigError(
                f"{where}: held row {role}@{end} binds {roles[role]}, a charged row; a held row is "
                "neutral in this pass (a charged held row would create charge)"
            )
    fuel = [row for row in form.rows if row[0] in form.fuel_roles]
    held_fuel = [row for row in fuel if row in held]
    if held_fuel and len(held_fuel) != len(fuel):
        raise ConfigError(f"{where}: the fuel rows are held together or moved together")
    if fuel and held_fuel and HELD not in law.fuel_kinds:
        raise ConfigError(f"{where}: {t.law} runs on moved fuel only")
    if fuel and not held_fuel and FINITE not in law.fuel_kinds:
        raise ConfigError(
            f"{where}: {t.law} runs on held fuel (finite fuel at a node with a dynamic proton row is "
            "refused, §5.2)"
        )
    counts = _counts(form, dict(t.parameters))
    for (mode, _), row_counts in zip(form.modes, counts, strict=True):
        if not np.any(row_counts != 0):
            raise ConfigError(
                f"{where}: mode {mode} changes no row at the declared parameters"
            )
        charge = sum(int(valence[roles[r]]) * int(n) for (r, _), n in zip(form.rows, row_counts))
        if charge != 0:
            raise ConfigError(f"{where}: mode {mode} moves charge {charge:+d}: every mode conserves charge")
        rows = zip(form.rows, row_counts, strict=True)
        at_p = [(roles[r], int(n)) for (r, end), n in rows if end == "P" and n]
        moved = sum(int(valence[species]) * n for species, n in at_p)
        if law.electroneutral and moved != 0:  # Its rate has no voltage term to follow.
            bound = " and ".join(f"{abs(n)} {species}" for species, n in at_p)
            raise ConfigError(
                f"{where}: {t.law} is electroneutral; {bound} move charge {moved:+d} from N to P "
                f"per cycle (mode {mode})"
            )


def _parse_population_axis(entries, base):
    """The population axis's declaration (statement 1, §1): entries in the general form, and
    entries in today's keys read through the map, each checked by today's code for its own keys."""
    return PopulationAxis(_populations(entries, base, todays_keys=True))


def _populations(entries, base, *, todays_keys):
    """The populations of the population axis, in declared order, each checked; entries in today's
    keys are read through the map only where todays_keys (the dict form takes none)."""
    m = base.model
    patches = {p.id: p for p in m.membranes}
    valence = dict(zip(m.species_ids, m.valence, strict=True))
    taken, ids, out = _taken_ids(m), set(), []
    for raw in entries:
        if _today_keys(raw) and not todays_keys:
            raise ConfigError(
                f"a declaration with {ROTORS_KEY} takes its {POPULATIONS_KEY} in the general form "
                "(keys id, host, law, orientation, capacity_fmol_s, roles, parameters, held_rows): "
                "an entry in version 1's keys turns no rotor"
            )
        if _today_keys(raw):
            (version_1,) = _parse_version_1([raw], base)
            population = _mapped(version_1)
            _check_population(
                population,
                cycle_form(population.law),
                hosted_laws()[population.law],
                valence,
                f"transporter {population.id!r}",
            )
        else:
            population = _parse_general(raw, base, patches, valence, taken)
        if population.id in ids:
            raise ConfigError(f"transporter ID {population.id!r} must be unique among the model's IDs")
        ids.add(population.id)
        out.append(population)
    moved = {row for t in out for row in _rows(t, held=False)}
    for t in out:
        for row in _rows(t, held=True):
            if row in moved:
                raise ConfigError(
                    f"transporter {t.id!r} holds {row[0]} at {row[1]}, which another population "
                    "moves: a held row is moved by nothing (one writer)"
                )
    return tuple(out)


def _signed_finite(value, name):
    """value as a finite signed float (booleans refused)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be a finite number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ConfigError(f"{name} exceeds float64 range") from exc
    if not math.isfinite(result):
        raise ConfigError(f"{name} must be finite")
    return result


def _validate_spd_matrix(mat_raw, g, per, where):
    """Validate a g x g symmetric positive-definite viscous resistance matrix in declared `per`
    units (FR-78, FR-85). Returns (raw_rows, sym_declared_rows, mat_sym_rad)."""
    if not (
        isinstance(mat_raw, list)
        and len(mat_raw) == g
        and all(isinstance(row, list) and len(row) == g for row in mat_raw)
    ):
        raise ConfigError(f"{where}: resistance.matrix must be a {g}x{g} list of numbers")
    raw_rows = tuple(
        tuple(
            _signed_finite(mat_raw[i][j], f"{where}: resistance.matrix[{i}][{j}]")
            for j in range(g)
        )
        for i in range(g)
    )
    mat_rad = np.array(
        [[rotor.drag_per_rad(v, per) for v in row] for row in raw_rows], dtype=np.float64
    )
    for i in range(g):
        for j in range(i + 1, g):
            scale_ij = max(1.0, abs(float(mat_rad[i, i])), abs(float(mat_rad[j, j])))
            if abs(float(mat_rad[i, j] - mat_rad[j, i])) > 1e-12 * scale_ij:
                raise ConfigError(
                    f"{where}: resistance matrix is not symmetric "
                    f"(entry ({i},{j})={mat_rad[i, j]} vs ({j},{i})={mat_rad[j, i]})"
                )
    mat_sym = 0.5 * (mat_rad + mat_rad.T)
    eigvals = np.linalg.eigvalsh(mat_sym)
    if (
        not np.all(np.isfinite(eigvals))
        or float(eigvals[-1]) <= 0.0
        or float(eigvals[0]) <= 1e-12 * float(eigvals[-1])
    ):
        raise ConfigError(
            f"{where}: resistance matrix is not symmetric positive definite "
            f"(minimum eigenvalue {float(eigvals[0]):g})"
        )
    try:
        chol = np.linalg.cholesky(mat_sym)
    except np.linalg.LinAlgError:
        raise ConfigError(
            f"{where}: resistance matrix is not symmetric positive definite (Cholesky failed)"
        ) from None
    diag_mat = np.diag(mat_sym)
    if (
        not np.all(np.isfinite(chol))
        or np.any(diag_mat <= 0.0)
        or np.any(np.diag(chol) <= 1e-6 * np.sqrt(diag_mat))
    ):
        raise ConfigError(
            f"{where}: resistance matrix is not symmetric positive definite "
            "(non-positive Cholesky pivot)"
        )
    sym_declared = tuple(
        tuple(0.5 * (raw_rows[i][j] + raw_rows[j][i]) for j in range(g)) for i in range(g)
    )
    return raw_rows, sym_declared, mat_sym


def validate_live_spd_matrix(mat, g, per, where):
    """Validate a live g x g SPD resistance matrix (ndarray or nested list/tuple) by normalizing
    strictly to Python numeric lists and delegating to _validate_spd_matrix (FR-87 single source
    of truth). Returns (raw_rows, sym_declared_rows, mat_sym_rad)."""
    if per not in rotor.DRAG_CONVENTIONS:
        raise ConfigError(
            f"{where}: resistance.per is {' or '.join(map(repr, rotor.DRAG_CONVENTIONS))}"
        )
    if isinstance(mat, np.ndarray):
        if mat.ndim != 2 or mat.shape != (g, g):
            raise ConfigError(
                f"{where}: resistance matrix must have shape ({g}, {g}), got {mat.shape}"
            )
        if mat.dtype.kind not in ("f", "i", "u"):
            raise ConfigError(
                f"{where}: resistance matrix requires real numeric dtype, got {mat.dtype}"
            )
        rows_list = mat.tolist()
    elif isinstance(mat, (list, tuple)):
        if len(mat) != g:
            raise ConfigError(
                f"{where}: resistance matrix must be a {g}x{g} 2D numeric array or list"
            )
        rows_list = []
        for i, row in enumerate(mat):
            if isinstance(row, np.ndarray):
                if row.ndim != 1 or row.shape != (g,):
                    raise ConfigError(
                        f"{where}: resistance matrix row {i} must have length {g}"
                    )
                if row.dtype.kind not in ("f", "i", "u"):
                    raise ConfigError(
                        f"{where}: resistance matrix row {i} requires real numeric dtype, "
                        f"got {row.dtype}"
                    )
                rows_list.append(row.tolist())
            elif isinstance(row, (list, tuple)) and len(row) == g:
                parsed_row = []
                for j, val in enumerate(row):
                    if isinstance(val, (bool, np.bool_)):
                        raise ConfigError(
                            f"{where}: resistance.matrix[{i}][{j}] must be a finite number"
                        )
                    if isinstance(val, (np.floating, np.integer)):
                        parsed_row.append(val.item())
                    else:
                        parsed_row.append(val)
                rows_list.append(parsed_row)
            else:
                raise ConfigError(
                    f"{where}: resistance matrix must be a {g}x{g} 2D numeric array or list"
                )
    else:
        raise ConfigError(
            f"{where}: resistance matrix must be a {g}x{g} 2D numeric array or list"
        )
    return _validate_spd_matrix(rows_list, g, per, where)


def _parse_rotor_couplings(entries, rotors, taken):
    """Parse optional rotor_couplings (FR-78): disjoint SPD viscous resistance groups."""
    if not isinstance(entries, list) or not entries:
        raise ConfigError(
            f"{MODEL_KEY}.{ROTOR_COUPLINGS_KEY} is a non-empty list of rotor couplings "
            "(omit when unused)"
        )
    by_id = {r.id: r for r in rotors}
    seen_ids, assigned, out = set(), {}, []
    for item in entries:
        require_fields(item, set(ROTOR_COUPLING_FIELDS), "a rotor coupling")
        name = item["id"]
        if not isinstance(name, str) or not name or name in taken or name in seen_ids:
            raise ConfigError(f"rotor coupling ID {name!r} must be unique among the model's IDs")
        seen_ids.add(name)
        where = f"rotor coupling {name!r}"
        names = item["rotors"]
        if (
            not isinstance(names, list)
            or not (2 <= len(names) <= rotor.MAX_COUPLED_ROTORS)
            or not all(isinstance(rid, str) and rid for rid in names)
            or len(set(names)) != len(names)
        ):
            raise ConfigError(
                f"{where}: rotors lists 2 to {rotor.MAX_COUPLED_ROTORS} distinct rotor IDs"
            )
        for rid in names:
            if rid not in by_id:
                raise ConfigError(f"{where}: unknown rotor {rid!r}")
            if rid in assigned:
                raise ConfigError(
                    f"{where}: rotor {rid!r} already belongs to coupling {assigned[rid]!r}"
                )
            assigned[rid] = name
        counts = {by_id[rid].count for rid in names}
        if len(counts) != 1:
            raise ConfigError(
                f"{where}: coupled rotors must share equal count (got {sorted(counts)})"
            )
        res = require_fields(item["resistance"], set(RESISTANCE_FIELDS), f"{where}: resistance")
        per = res["per"]
        if per not in rotor.DRAG_CONVENTIONS:
            raise ConfigError(
                f"{where}: resistance.per is {' or '.join(map(repr, rotor.DRAG_CONVENTIONS))}"
            )
        raw_rows, _, mat_sym = _validate_spd_matrix(res["matrix"], len(names), per, where)
        for i, rid in enumerate(names):
            gamma_i = by_id[rid].gamma
            if abs(float(mat_sym[i, i]) - gamma_i) > 1e-12 * max(1.0, abs(gamma_i)):
                raise ConfigError(
                    f"{where}: diagonal resistance[{i}][{i}]={mat_sym[i, i]} does not match "
                    f"rotor {rid!r}'s drag={gamma_i} (rad_per_s)"
                )
        out.append(
            RotorCoupling(
                name,
                tuple(names),
                per,
                raw_rows,
                tuple(tuple(float(x) for x in row) for row in mat_sym),
            )
        )
    return tuple(out)


def _coupling_dict(c):
    return dict(
        id=c.id,
        rotors=list(c.rotors),
        resistance=dict(per=c.resistance_per, matrix=[list(row) for row in c.resistance_value]),
    )


def _parse_rotor_declaration(raw, base):
    """The dict form (FR-61, FR-62, FR-78): {"populations": [...], "rotors": [...],
    "rotor_couplings"?: [...]}, the population axis, its rotors, and any coupled resistance
    groups, each refusal naming its reason."""
    optional_top = {ROTOR_COUPLINGS_KEY} & set(raw) if isinstance(raw, dict) else set()
    require_fields(
        raw,
        {POPULATIONS_KEY, ROTORS_KEY} | optional_top,
        f"the {MODEL_KEY} declaration with rotors",
    )
    entries, rotors_raw = raw[POPULATIONS_KEY], raw[ROTORS_KEY]
    if not isinstance(entries, list):
        raise ConfigError(f"{MODEL_KEY}.{POPULATIONS_KEY} is a list (empty for free rotors alone)")
    if not isinstance(rotors_raw, list) or not rotors_raw:
        raise ConfigError(f"{MODEL_KEY}.{ROTORS_KEY} is a non-empty list of rotors")
    populations = _populations(entries, base, todays_keys=False)
    m = base.model
    patches = {p.id for p in m.membranes}
    taken = _taken_ids(m) | {t.id for t in populations}
    by_id = {t.id: t for t in populations}
    rotors, ids, turned = [], set(), {}
    for item in rotors_raw:
        optional = set(ROTOR_OPTIONAL) & set(item) if isinstance(item, dict) else set()
        require_fields(item, set(ROTOR_FIELDS) | optional, "a rotor")
        name = item["id"]
        if not isinstance(name, str) or not name or name in taken or name in ids:
            raise ConfigError(f"rotor ID {name!r} must be unique among the model's IDs")
        ids.add(name)
        where = f"rotor {name!r}"
        host = item["host"]
        if host not in patches:
            raise ConfigError(f"{where}: unknown host {host!r}: a rotor sits on a membrane patch")
        count = bounded_integer(item["count"], f"{where}: count", minimum=1, maximum=2**53)
        drag = require_fields(item["drag"], set(DRAG_FIELDS), f"{where}: drag")
        if drag["per"] not in rotor.DRAG_CONVENTIONS:
            raise ConfigError(
                f"{where}: drag.per is {' or '.join(map(repr, rotor.DRAG_CONVENTIONS))} (the drag's "
                "convention: torque per rad/s, or per revolution per second)"
            )
        value = finite_number(drag["value"], f"{where}: drag.value")
        source, by = item.get("external_source"), item.get("turned_by")
        if source is not None and not (isinstance(source, str) and source):
            raise ConfigError(f"{where}: external_source names the agent that applies its torque")
        if by is not None and not (isinstance(by, str) and by):
            raise ConfigError(f"{where}: turned_by names the population that turns it")
        if source is None and by is None:
            raise ConfigError(
                f"{where}: names its torque's supplier: turned_by (a population), "
                "external_source (an agent), or both"
            )
        if by is None and value == 0.0:
            raise ConfigError(f"{where}: a free rotor's drag is positive (its speed is τ/γ)")
        if by is not None:
            t = by_id.get(by)
            if t is None:
                raise ConfigError(f"{where}: turned_by names a population of {POPULATIONS_KEY}")
            if by in turned:
                raise ConfigError(
                    f"{where}: population {by!r} already turns rotor {turned[by]!r}; a population "
                    "turns one rotor and a rotor is turned by one population in version 1"
                )
            if t.host != host:
                raise ConfigError(f"{where}: its host {host!r} is not its population's {t.host!r}")
            if cycle_form(t.law).rotation is None:
                raise ConfigError(
                    f"{where}: population {by!r} runs {t.law}, whose form declares no rotation"
                )
            if not t.one_way:
                raise ConfigError(
                    f"{where}: population {by!r} keeps its one-way records ({ONE_WAY_KEY}: true), "
                    "whose turnover bounds the solve's share of the rotor's two ledgers"
                )
            turned[by] = name
        rotors.append(
            Rotor(name, host, count, value, drag["per"], rotor.drag_per_rad(value, drag["per"]), by,
                  source)  # fmt: skip
        )
    for t in populations:
        if cycle_form(t.law).rotation is not None and t.id not in turned:
            raise ConfigError(
                f"transporter {t.id!r}: {t.law}'s form declares a rotation, so the population turns "
                "exactly one rotor (turned_by)"
            )
    couplings = (
        _parse_rotor_couplings(raw[ROTOR_COUPLINGS_KEY], rotors, taken | ids)
        if ROTOR_COUPLINGS_KEY in optional_top
        else ()
    )
    return RotorDeclaration(populations, rotors, couplings)


def _rotor_dict(r):
    out = dict(id=r.id, host=r.host, count=r.count, drag=dict(value=r.drag_value, per=r.drag_per))
    if r.turned_by is not None:
        out["turned_by"] = r.turned_by
    if r.external_source is not None:
        out["external_source"] = r.external_source
    return out


def _end_node(t, end):
    """The node of a population's law end (N or P)."""
    n_node, p_node = (t.inside, t.outside) if t.n_end == "a" else (t.outside, t.inside)
    return n_node if end == "N" else p_node


def _rows(t, *, held):
    """(species, node ID) of a population's held rows (held=True) or moved rows (held=False)."""
    form, roles = cycle_form(t.law), dict(t.roles)
    counts = _counts(form, dict(t.parameters))
    out = []
    for k, (role, end) in enumerate(form.rows):
        if ((role, end) in t.held_rows) != held:
            continue
        if not held and not counts[:, k].any():
            continue  # A row the law reads but never changes is not moved.
        out.append((roles[role], _end_node(t, end)))
    return out


def _population_dict(t):
    if t.source is not None:  # Declared in today's keys: written back in them.
        return to_dict((t.source,))[0]
    out = dict(
        id=t.id,
        host=t.host,
        law=t.law,
        orientation={"N": t.n_end},
        capacity_fmol_s=t.capacity_fmol_s,
        roles=dict(t.roles),
        parameters=dict(t.parameters),
        held_rows=[list(row) for row in t.held_rows],
    )
    if t.proton_readout is not None:  # K4: omitted at its default, so a fingerprint is kept.
        out[PROTON_READOUT_KEY] = t.proton_readout
    if t.current_readout:  # FR-34: likewise, written only where asked.
        out[CURRENT_READOUT_KEY] = True
    if t.one_way:  # FR-50: likewise.
        out[ONE_WAY_KEY] = True
    return out


def declared_fields(entry):
    """The kind's fields for its structure entry (§7.4 (n) 5): version 1's for today's entry, with
    the population axis's own hooks absent; the population axis's for CycleAxis; and for
    OneWayEntry its entry's, with the layout's one-way records, their mask and hooks (FR-50)."""
    if isinstance(entry, OneWayEntry):
        fields = declared_fields(entry.entry)
        axis = isinstance(
            entry.entry, (CycleAxis, RotorEntry, CoupledRotorEntry, ScheduledRotorEntry)
        )
        return fields._replace(
            state_axes=fields.state_axes
            + (GENERAL_ONE_WAY_STATE_AXES if axis else V1_ONE_WAY_STATE_AXES),
            layout_fields=fields.layout_fields
            + (GENERAL_ONE_WAY_FIELDS if axis else V1_ONE_WAY_FIELDS),
            one_way_records=(GENERAL_ONE_WAY_RECORD if axis else V1_ONE_WAY_RECORD,),
        )
    if isinstance(entry, ScheduledRotorEntry):  # FR-85: opt-in scheduled rotor controls.
        fields = declared_fields(entry.entry)
        state_axes = fields.state_axes
        control_fields = fields.control_fields
        if entry.direction:
            state_axes = state_axes + ROTOR_DIRECTION_STATE_AXES
            control_fields = control_fields + ROTOR_DIRECTION_CONTROL_FIELDS
        coupled = isinstance(entry.entry, CoupledRotorEntry)
        if coupled and (entry.resistance or entry.drag):
            control_fields = control_fields + ROTOR_COUPLED_CONTROL_FIELDS
        elif entry.drag:
            control_fields = control_fields + ROTOR_DRAG_CONTROL_FIELDS
        return fields._replace(state_axes=state_axes, control_fields=control_fields)
    if isinstance(entry, CoupledRotorEntry):  # FR-78: coupled SPD resistance matrices.
        fields = declared_fields(entry.entry)
        return fields._replace(layout_fields=fields.layout_fields + ROTOR_COUPLED_LAYOUT_FIELDS)
    if isinstance(entry, RotorEntry):  # FR-61, FR-62, FR-72: the rotor axis and its hooks.
        fields = declared_fields(entry.entry)
        return KindFields(
            fields.state_axes + ROTOR_STATE_AXES,
            fields.layout_fields + ROTOR_LAYOUT_FIELDS,
            fields.control_fields + ROTOR_CONTROL_FIELDS,
            fields.readout_columns + ROTOR_READOUT_COLUMNS,
            trapezoid_companion_fields=ROTOR_TRAPEZOID_WORK_FIELDS,
        )
    if isinstance(entry, CycleAxis):
        layout = GENERAL_LAYOUT_FIELDS + (MONOMIAL_FIELDS if _declares_monomial(entry) else ())
        if _declares_serial_loaded(entry):  # FR-78: only where a serial_loaded law is declared.
            layout = layout + SERIAL_LOADED_FIELDS
        columns = GENERAL_READOUT_COLUMNS
        if entry.proton_readout:  # K4: only where a population asks.
            layout, columns = layout + PROTON_READOUT_FIELDS, columns + PROTON_READOUT_COLUMNS
        if entry.end_chemistry:  # K3b: only where a mode changes a charged species at one end.
            layout = layout + END_CHEMISTRY_FIELDS
        if entry.current_readout:  # FR-34: only where a population asks.
            layout, columns = layout + CURRENT_READOUT_FIELDS, columns + CURRENT_READOUT_COLUMNS
        if entry.material:  # Only where a declared law has a material term.
            layout = layout + MATERIAL_FIELDS
        return KindFields(GENERAL_STATE_AXES, layout, GENERAL_CONTROL_FIELDS, columns, ROTOR_HOOKS)
    return KindFields(
        STATE_AXES, LAYOUT_FIELDS, CONTROL_FIELDS, READOUT_COLUMNS, POPULATION_HOOKS + ROTOR_HOOKS
    )


def _end_chemistry_rows(t):
    """K3b: [rows] whether each of population t's law's rows is moved, binds a charged species, and
    is changed by a mode that does not change its role at the other end (chemistry at that end;
    each role binds one species, Q8)."""
    form = cycle_form(t.law)
    out = np.zeros(len(form.rows), dtype=bool)
    charged = set(t.charged_roles)
    for row_counts in _counts(form, dict(t.parameters)):
        ends = {}
        for (role, end), n in zip(form.rows, row_counts):
            if n:
                ends.setdefault(role, set()).add(end)
        for k, ((role, end), n) in enumerate(zip(form.rows, row_counts)):
            if n and ends[role] == {end} and role in charged and (role, end) not in t.held_rows:
                out[k] = True
    return out


def _bounds_material(t):
    """Whether population t's law declares a material term (module docstring)."""
    return getattr(hosted_laws().get(t.law), "material_term", None) is not None


def _declares_monomial(entry):
    """Whether a declared law of the population axis runs the monomial form (K6)."""
    hosted = hosted_laws()
    found = (getattr(hosted.get(qualified(law)), "cycle", None) for law in entry.laws)
    return any(form is not None and form.kinetics == "monomial" for form in found)


def _mono(p):
    """Static: whether the layout holds the monomial form's fields (a declared monomial law)."""
    return "cycle_mono_log_k" in type(p)._fields


def _declares_serial_loaded(entry):
    """Whether a declared law of the population axis runs the serial_loaded form (FR-78)."""
    hosted = hosted_laws()
    found = (getattr(hosted.get(qualified(law)), "cycle", None) for law in entry.laws)
    return any(form is not None and form.kinetics == "serial_loaded" for form in found)


def _serial(p):
    """Static: whether the layout holds the serial_loaded form's fields (FR-78)."""
    return "cycle_serial_present" in type(p)._fields


def _coupled_rotors(p):
    """Static: whether the layout holds coupled SPD rotor resistance matrices (FR-78)."""
    return "rotor_resistance_matrix" in type(p)._fields


# ---------------------------------------------------------------------------- its layout


def _potential(spec, species):
    found = species_registry.standard_potential(spec, species)
    return None if found is None else found[0]


def _c0(spec):
    registry = species_registry.declared(spec)
    return None if registry is None else registry.standard_concentration_mM


def _standard_part(spec, roles, rows, counts, mask):
    """sum_s Delta_s (mu°_s/RT - ln c0) over the species whose net change over the masked rows is
    nonzero (math.fsum of the terms); 0 where none is."""
    net = {}
    for (role, _), n, keep in zip(rows, counts, mask, strict=True):
        if keep and n:
            net[roles[role]] = net.get(roles[role], 0) + int(n)
    terms = [n * (_potential(spec, s) - math.log(_c0(spec))) for s, n in net.items() if n]
    return math.fsum(terms)


def _population_initial(spec, declaration):
    """The population axis's state (zeros) and layout arrays (module section's fields)."""
    m = spec.model
    ids = list(m.species_ids)
    valence = dict(zip(m.species_ids, m.valence, strict=True))
    hosted = hosted_laws()
    laws = [hosted[t.law] for t in declaration]
    # Each population's form, its named rates resolved with its own values (forms.resolved).
    all_forms = [
        forms.resolved(law.cycle, dict(t.parameters))
        for law, t in zip(laws, declaration, strict=True)
    ]
    P = len(declaration)
    K = max((len(f.rows) for f in all_forms), default=1)  # A free rotor's axis has no population.
    M = max((len(f.modes) for f in all_forms), default=1)
    v = dict(
        cycle_host=np.zeros(P, dtype=np.int64),
        cycle_present=np.ones(P, dtype=bool),
        cycle_n_at_b=np.zeros(P, dtype=bool),
        cycle_capacity_fmol_s=np.zeros(P),
        cycle_form=np.zeros(P, dtype=np.int64),
        cycle_row_species=np.zeros((K, P), dtype=np.int64),
        cycle_row_at_n=np.zeros((K, P), dtype=bool),
        cycle_row_present=np.zeros((K, P), dtype=bool),
        cycle_row_held=np.zeros((K, P), dtype=bool),
        cycle_row_charged=np.zeros((K, P), dtype=bool),
        cycle_nu=np.zeros((M, K, P)),
        cycle_mode_present=np.zeros((M, P), dtype=bool),
        cycle_standard_RT=np.zeros((M, P)),
        cycle_charge_moved=np.zeros((M, P)),
        cycle_moved_standard_RT=np.zeros((M, P)),
        cycle_held_standard_RT=np.zeros((M, P)),
    )
    patches = [p.id for p in m.membranes]
    resolved = []
    for j, (t, form) in enumerate(zip(declaration, all_forms, strict=True)):
        values, roles = dict(t.parameters), dict(t.roles)
        counts, saturation, bands = forms.resolve(form, values)
        resolved.append((counts, saturation, bands))
        v["cycle_host"][j] = patches.index(t.host)  # A patch's host-table row is its slot.
        v["cycle_n_at_b"][j] = t.n_end == "b"
        v["cycle_capacity_fmol_s"][j] = t.capacity_fmol_s
        v["cycle_form"][j] = FORM_CODES[form.kinetics]
        held = [row in t.held_rows for row in form.rows]
        for k, (role, end) in enumerate(form.rows):
            v["cycle_row_species"][k, j] = ids.index(roles[role])
            v["cycle_row_at_n"][k, j] = end == "N"
            v["cycle_row_present"][k, j] = True
            v["cycle_row_held"][k, j] = held[k]
            v["cycle_row_charged"][k, j] = valence[roles[role]] != 0
        for mm, row_counts in enumerate(counts):
            v["cycle_nu"][mm, : len(form.rows), j] = row_counts
            v["cycle_mode_present"][mm, j] = True
            v["cycle_charge_moved"][mm, j] = sum(
                valence[roles[r]] * int(n) for (r, e), n in zip(form.rows, row_counts) if e == "P"
            )
            everything = [True] * len(form.rows)
            v["cycle_standard_RT"][mm, j] = _standard_part(spec, roles, form.rows, row_counts, everything)
            v["cycle_moved_standard_RT"][mm, j] = _standard_part(
                spec, roles, form.rows, row_counts, [not h for h in held]
            )
            v["cycle_held_standard_RT"][mm, j] = _standard_part(spec, roles, form.rows, row_counts, held)
    # Factored forms: their Hill factors, padded to the most factors of any mode.
    width = max((len(f) for _, sat, _ in resolved for f in sat), default=0)
    width = width if any(f.kinetics == "factored" for f in all_forms) else 0
    for name, dtype in (("row", np.int64), ("log_k", float), ("hill", float), ("present", bool)):
        v[f"cycle_sat_{name}"] = np.zeros((M, width, P), dtype=dtype)
    for j, (form, (_, sat, _)) in enumerate(zip(all_forms, resolved, strict=True)):
        if form.kinetics != "factored":
            continue
        for mm, factors in enumerate(sat):
            for f, (row, k_mM, hill) in enumerate(factors):
                v["cycle_sat_row"][mm, f, j] = row
                v["cycle_sat_log_k"][mm, f, j] = math.log(k_mM)
                v["cycle_sat_hill"][mm, f, j] = hill
                v["cycle_sat_present"][mm, f, j] = True
    bands = max((len(b) for *_, b in resolved), default=0)
    for name, dtype in (("row", np.int64), ("center", float), ("width", float), ("present", bool)):
        v[f"cycle_band_{name}"] = np.zeros((bands, P), dtype=dtype)
    for j, (*_, band_list) in enumerate(resolved):
        for b, (row, center, band) in enumerate(band_list):
            v["cycle_band_row"][b, j] = row
            v["cycle_band_center"][b, j] = center
            v["cycle_band_width"][b, j] = band
            v["cycle_band_present"][b, j] = True
    v |= _diagram_layout(declaration, all_forms, K, M)
    v |= _net_flow_layout(spec, declaration, all_forms, K, M)
    if any(f.kinetics == "monomial" for f in all_forms):  # declared_fields' test (K6).
        v |= _monomial_layout(spec, declaration, all_forms, v, M)
    if any(f.kinetics == "serial_loaded" for f in all_forms):  # declared_fields' test (FR-78).
        v |= _serial_loaded_layout(declaration, all_forms)
    if any(_end_chemistry_rows(t).any() for t in declaration):  # structure_entry's test (K3b).
        v["cycle_row_end_chemistry"] = np.zeros((K, P), dtype=bool)
        for j, t in enumerate(declaration):
            rows = _end_chemistry_rows(t)
            v["cycle_row_end_chemistry"][: rows.size, j] = rows
    if any(t.proton_readout is not None for t in declaration):  # Its test (K4).
        v["cycle_pmf_species"] = np.array(
            [0 if t.proton_readout is None else ids.index(t.proton_readout) for t in declaration],
            dtype=np.int64,
        )
        v["cycle_pmf_present"] = np.array([t.proton_readout is not None for t in declaration])
    if any(t.current_readout for t in declaration):  # Its test (FR-34).
        v["cycle_current_present"] = np.array([t.current_readout for t in declaration])
    if any(map(_bounds_material, declaration)):  # structure_entry's test.
        v["cycle_material"] = np.array([_bounds_material(t) for t in declaration])
    state = dict(
        cycle_count=np.zeros((M, P)),
        cycle_dissipated_energy_pJ=np.zeros(P),
        cycle_metabolic_work_pJ=np.zeros(P),
        cycle_supplied_fmol=np.zeros((len(ids), P)),
    )
    if any(t.one_way for t in declaration):  # Its test (FR-50).
        v["cycle_one_way"] = np.array([t.one_way for t in declaration])
        state |= {name: np.zeros((M, P)) for name, _ in GENERAL_ONE_WAY_STATE_AXES}
    if isinstance(declaration, RotorDeclaration):  # FR-61, FR-62: the rotor axis.
        rotor_state, rotor_layout = _rotor_initial(spec, declaration)
        state |= rotor_state
        v |= rotor_layout
    return state, v


def _rotor_initial(spec, declaration):
    """The rotor axis's state (zeros) and layout (ROTOR_LAYOUT_FIELDS): each rotor's patch, count,
    drag and turning population, and each population's rotor, turning mode, step angle, shares and
    per-rotor scale (zero where it turns none)."""
    m = spec.model
    patches = [p.id for p in m.membranes]
    rotors, P = declaration.rotors, len(declaration)
    W = len(rotors)
    index = {t.id: j for j, t in enumerate(declaration)}
    v = dict(
        rotor_host=np.array([patches.index(r.host) for r in rotors], dtype=np.int64),
        rotor_present=np.ones(W, dtype=bool),
        rotor_count=np.array([float(r.count) for r in rotors]),
        rotor_gamma=np.array([r.gamma for r in rotors]),
        rotor_turned=np.array([r.turned for r in rotors], dtype=bool),
        rotor_population=np.array([index.get(r.turned_by, 0) for r in rotors], dtype=np.int64),
        cycle_turns=np.zeros(P, dtype=bool),
        cycle_rotor_index=np.zeros(P, dtype=np.int64),
        cycle_turning_mode=np.zeros(P, dtype=np.int64),
        cycle_step_angle=np.zeros(P),
        cycle_load_share=np.zeros(P),
        cycle_voltage_share=np.zeros(P),
        cycle_rotor_scale=np.zeros(P),
    )
    for w, r in enumerate(rotors):
        if not r.turned:
            continue
        j = index[r.turned_by]
        t = declaration[j]
        turn = forms.rotation_values(cycle_form(t.law), dict(t.parameters))
        v["cycle_turns"][j] = True
        v["cycle_rotor_index"][j] = w
        v["cycle_turning_mode"][j] = turn.mode
        v["cycle_step_angle"][j] = rotor.step_angle(turn.steps, turn.steps_per_turn)
        v["cycle_load_share"][j] = turn.load_share
        v["cycle_voltage_share"][j] = turn.voltage_share
        v["cycle_rotor_scale"][j] = rotor.N_PER_FMOL / float(r.count)
    if declaration.couplings:  # FR-78: coupled SPD resistance matrix, Cholesky, and group map.
        r_mat = np.diag([r.gamma for r in rotors]).astype(np.float64)
        l_mat = np.diag([math.sqrt(r.gamma) if r.gamma > 0.0 else 0.0 for r in rotors]).astype(
            np.float64
        )
        g_mat = np.eye(W, dtype=np.float64)
        rotor_idx = {r.id: w for w, r in enumerate(rotors)}
        for coupling in declaration.couplings:
            idx = [rotor_idx[rid] for rid in coupling.rotors]
            block = np.asarray(coupling.resistance_rad, dtype=np.float64)
            chol_block = np.linalg.cholesky(block)
            for a, wi in enumerate(idx):
                for b, wj in enumerate(idx):
                    r_mat[wi, wj] = block[a, b]
                    l_mat[wi, wj] = chol_block[a, b]
            rep = idx[0]
            for wi in idx:
                g_mat[wi, :] = 0.0
            for wi in idx:
                g_mat[rep, wi] = 1.0
        v["rotor_resistance_matrix"] = r_mat
        # Stored as [V, W] (entity axis W last): C = L^T so C @ omega = L^T @ omega,
        # and G_vw = G^T so G_vw.T @ x sums each coupled group onto its representative.
        v["rotor_resistance_chol"] = l_mat.T.copy()
        v["rotor_group_matrix"] = g_mat.T.copy()
    state = {name: np.zeros(W) for name, _ in ROTOR_STATE_AXES}
    if declaration.scheduled_direction:  # FR-85: cumulative geared turn integral (D148).
        state["rotor_geared_turn_rad"] = np.zeros(W)
    return state, v


def _serial_loaded_layout(declaration, all_forms):
    """The serial_loaded form's fields (SERIAL_LOADED_FIELDS), one entry per population (FR-78)."""
    P = len(declaration)
    o = dict(
        cycle_serial_present=np.zeros(P, dtype=bool),
        cycle_serial_energy_kT=np.zeros(P, dtype=np.float64),
        cycle_serial_drive_split=np.full(P, 0.5, dtype=np.float64),
        cycle_serial_inh_row=np.zeros(P, dtype=np.int64),
        cycle_serial_inh_present=np.zeros(P, dtype=bool),
        cycle_serial_inh_k_mM=np.ones(P, dtype=np.float64),
    )
    for j, (t, form) in enumerate(zip(declaration, all_forms, strict=True)):
        if form.kinetics != "serial_loaded":
            continue
        sv = forms.serial_loaded_values(form, dict(t.parameters))
        o["cycle_serial_present"][j] = True
        o["cycle_serial_energy_kT"][j] = sv.energy_kT
        o["cycle_serial_drive_split"][j] = sv.drive_split
        if sv.inhibition_row >= 0:
            o["cycle_serial_inh_row"][j] = sv.inhibition_row
            o["cycle_serial_inh_present"][j] = True
            o["cycle_serial_inh_k_mM"][j] = sv.inhibition_k_mM
    return o


def _diagram_layout(declaration, all_forms, K, M):
    """The diagram forms' tables (forms.diagram_tables), padded across populations; zero-size
    where no population runs a diagram, so the diagram's code is not traced."""
    P = len(declaration)
    tables = [forms.diagram_tables(f) if f.kinetics == "diagram" else None for f in all_forms]
    used = [x for x in tables if x is not None]
    names = {f"cycle_dg_{name}" for name in DIAGRAM_FIELDS}
    if not used:
        shapes = dict(
            log_k0=(0, P), orders=(0, K, P), zeta=(0, P), term_slots=(0, 0, P), term_root=(0, P),
            term_present=(0, P), term_orders=(0, K, P), term_zeta=(0, P), plus_slots=(M, 0, P),
            minus_slots=(M, 0, P), plus_orders=(M, K, P), plus_zeta=(M, P), cut_slots=(M, 0, 0, P),
            cut_present=(M, 0, P), cut_orders=(M, 0, K, P), cut_zeta=(M, 0, P),
            edge_states=(0, 2, P), edge_present=(0, P), state_present=(0, P), log_scale=(P,),
            ln_standard=(P,),
        )  # fmt: skip
        ints = {"term_slots", "term_root", "plus_slots", "minus_slots", "cut_slots", "edge_states"}
        bools = {"term_present", "cut_present", "edge_present", "state_present"}
        out = {}
        for name, shape in shapes.items():
            dtype = np.int64 if name in ints else bool if name in bools else float
            out[f"cycle_dg_{name}"] = np.zeros(shape, dtype=dtype)
        assert set(out) == names
        return out
    E = max(len(x.edge_states) for x in used)
    D = 2 * E + 1
    T = max(len(x.term_root) for x in used)
    J = max(x.term_slots.shape[1] for x in used)
    L = max(x.plus_slots.shape[1] for x in used)
    C = max(x.cut_slots.shape[1] for x in used)
    I = max(x.cut_slots.shape[2] for x in used)
    S = max(len(f.diagram.states) for f in all_forms if f.kinetics == "diagram")
    zero = D - 1
    o = dict(
        log_k0=np.zeros((D, P)), orders=np.zeros((D, K, P)), zeta=np.zeros((D, P)),
        term_slots=np.full((T, J, P), zero, dtype=np.int64), term_root=np.zeros((T, P), dtype=np.int64),
        term_present=np.zeros((T, P), dtype=bool), term_orders=np.zeros((T, K, P)),
        term_zeta=np.zeros((T, P)), plus_slots=np.full((M, L, P), zero, dtype=np.int64),
        minus_slots=np.full((M, L, P), zero, dtype=np.int64), plus_orders=np.zeros((M, K, P)),
        plus_zeta=np.zeros((M, P)), cut_slots=np.full((M, C, I, P), zero, dtype=np.int64),
        cut_present=np.zeros((M, C, P), dtype=bool), cut_orders=np.zeros((M, C, K, P)),
        cut_zeta=np.zeros((M, C, P)), edge_states=np.zeros((E, 2, P), dtype=np.int64),
        edge_present=np.zeros((E, P), dtype=bool), state_present=np.zeros((S, P), dtype=bool),
        log_scale=np.zeros(P), ln_standard=np.zeros(P),
    )  # fmt: skip
    for j, (form, x) in enumerate(zip(all_forms, tables, strict=True)):
        if x is None:
            continue
        e = len(x.edge_states)
        remap = np.concatenate([np.arange(e), E + np.arange(e), [zero]])  # This law's slots.
        k = len(form.rows)
        o["log_k0"][remap, j] = x.log_k0
        o["orders"][remap, :k, j] = x.orders
        o["zeta"][remap, j] = x.zeta
        t_n, j_n = x.term_slots.shape
        o["term_slots"][:t_n, :j_n, j] = remap[x.term_slots]
        o["term_root"][:t_n, j] = x.term_root
        o["term_present"][:t_n, j] = True
        m_n, l_n = x.plus_slots.shape
        o["plus_slots"][:m_n, :l_n, j] = remap[x.plus_slots]
        o["minus_slots"][:m_n, :l_n, j] = remap[x.minus_slots]
        c_n, i_n = x.cut_slots.shape[1:]
        o["cut_slots"][:m_n, :c_n, :i_n, j] = remap[x.cut_slots]
        o["cut_present"][:m_n, :c_n, j] = x.cut_present
        o["edge_states"][:e, :, j] = x.edge_states
        o["edge_present"][:e, j] = True
        o["state_present"][: len(form.diagram.states), j] = True
        o["log_scale"][j] = math.log(form.diagram.rate_scale_per_s)
        o["ln_standard"][j] = math.log(form.diagram.standard_state_mM)
        # Each directional-diagram term's exponents: the sum of its edge directions' (static).
        o["term_orders"][:, :, j] = entity_sum(
            o["orders"][o["term_slots"][:, :, j], :, j], axis=1, xp=np
        )
        o["term_zeta"][:, j] = entity_sum(o["zeta"][o["term_slots"][:, :, j], j], axis=1, xp=np)
        o["plus_orders"][:, :, j] = entity_sum(
            o["orders"][o["plus_slots"][:, :, j], :, j], axis=1, xp=np
        )
        o["plus_zeta"][:, j] = entity_sum(o["zeta"][o["plus_slots"][:, :, j], j], axis=1, xp=np)
        o["cut_orders"][:, :, :, j] = entity_sum(
            o["orders"][o["cut_slots"][:, :, :, j], :, j], axis=2, xp=np
        )
        o["cut_zeta"][:, :, j] = entity_sum(o["zeta"][o["cut_slots"][:, :, :, j], j], axis=2, xp=np)
    out = {f"cycle_dg_{name}": value for name, value in o.items()}
    assert set(out) == names
    return out


def cited_offset(constant):
    """A CitedConstant's temperature-free part in RT units, its scalar protons' nu_H ln 10^7 and its
    rt_term: the seam-E entry's dG_RT_offset. A RateConstant's, its protons' alone (it has no
    entry)."""
    return constant.protons * math.log(1e7) + getattr(constant, "rt_term", 0.0)


def cited_dg_RT(spec, constant):
    """A CitedConstant's dG°/RT at the world's temperature, computed as the species registry
    converts the law's seam-E entry (1000 dG / (R T) + dG_RT_offset, in Decimal, rounded once), so
    k and the entry carry one value (the lead's ruling 7)."""
    rt = Decimal(R) * Decimal(spec.model.temperature_K)
    return float(Decimal(constant.dg_kj_mol) * 1000 / rt + Decimal(cited_offset(constant)))


def cited_log_k(spec, constant):
    """A CitedConstant's log k at the world's temperature: offset - scale dG°/RT, its dG°/RT the
    seam-E entry's (cited_dg_RT); a RateConstant's alike, though it has no entry. A number is its
    own log k."""
    if not isinstance(constant, (forms.CitedConstant, forms.RateConstant)):
        return float(constant)
    return constant.offset - constant.scale * cited_dg_RT(spec, constant)


def _closure_rows(model):
    """{(species, node ID)} of the rows a declared general closure holds (its declaration's
    closure_rows): where a named form or a total may be read (the binding owner's condition 2)."""
    return {
        (row[0], row[1])
        for _, declaration in getattr(model, "kinds", ())
        for row in getattr(declaration, "closure_rows", ())
    }


def monomial_reader(spec, t, form, slots):
    """read(reference) for population t (forms.expand_rate's reader): each reference as monomials
    of free slots, a species at an end, registered in `slots` {(species index, "N"|"P"): index}.
    "free" (or the species' own ID) is its free slot; a registry form or "total" resolves through
    the species registry's form_log_constants only (the binding owner's conditions: a declared
    form, where a closure holds the row, beta from the registry alone), each form f as
    a_base beta_f prod a_L^n_L (c°/c0)^(sum n_L), its ligands' free slots at the same end."""
    m = spec.model
    ids, roles = list(m.species_ids), dict(t.roles)
    node = {"N": t.inside if t.n_end == "a" else t.outside}
    node["P"] = t.outside if t.n_end == "a" else t.inside
    held = _closure_rows(m)
    ln_std = math.log(form.monomial.standard_state_mM)
    where = f"transporter {t.id!r}"

    def slot(species, end):
        return slots.setdefault((ids.index(species), end), len(slots))

    def read(reference):
        species, end = roles[reference.role], reference.end
        if reference.form in ("free", species):
            return (forms.Monomial(0.0, ((slot(species, end), 1.0),)),)
        if (species, node[end]) not in held:
            raise ConfigError(
                f"{where}: {reference.form} of {species} at {node[end]} is read only where a "
                "closure holds the row; elsewhere the stored row is the total, with no speciation"
            )
        found = species_registry.forms_of(spec, species)  # Refuses a row with no declared forms.
        logs, c0 = species_registry.form_log_constants(spec, species)
        shift = ln_std - math.log(c0)

        def monomial(i):
            counts = found[i][1]
            terms = ((slot(species, end), 1.0), *((slot(lig, end), float(n)) for lig, n in counts))
            return forms.Monomial(logs[i] + sum(n for _, n in counts) * shift, terms)

        if reference.form == "total":
            return tuple(monomial(i) for i in range(len(found)))
        named = [f[0] for f in found]
        if reference.form not in named[1:]:
            raise ConfigError(f"{where}: {species} declares no form {reference.form!r}")
        return (monomial(named.index(reference.form)),)

    return read


def monomial_expanded(spec, t, form):
    """Population t's monomial rates over its free slots: ([ExpandedRate per mode], slots), each
    refusal a ConfigError naming the population (the parse's check and the layout share it)."""
    slots = {}
    read = monomial_reader(spec, t, form, slots)
    expanded = []
    for rate in form.monomial.rates:
        try:
            expanded.append(forms.expand_rate(rate, read, cited_log_k(spec, rate.log_k)))
        except ValueError as error:
            raise ConfigError(f"transporter {t.id!r}: {error}") from None
    return expanded, slots


def _monomial_layout(spec, declaration, all_forms, v, M):
    """The monomial form's fields (MONOMIAL_FIELDS), padded across populations; zeros where a
    population runs another form."""
    P = len(declaration)
    built = []
    for t, form in zip(declaration, all_forms, strict=True):
        if form.kinetics != "monomial":
            built.append(None)
            continue
        expanded, slots = monomial_expanded(spec, t, form)
        built.append((forms.monomial_tables(expanded, len(slots)), slots, form))
    used = [b for b in built if b is not None]
    R = max(len(b[1]) for b in used)
    Q = max(b[0].power.shape[1] for b in used)
    G = max(b[0].term_log_k.shape[2] for b in used)
    o = dict(
        cycle_mono_slot_species=np.zeros((R, P), dtype=np.int64),
        cycle_mono_slot_at_n=np.zeros((R, P), dtype=bool),
        cycle_mono_slot_present=np.zeros((R, P), dtype=bool),
        cycle_mono_slot_row=np.zeros((R, P), dtype=np.int64),
        cycle_mono_slot_is_row=np.zeros((R, P), dtype=bool),
        cycle_mono_log_k=np.zeros((M, P)), cycle_mono_orders=np.zeros((M, R, P)),
        cycle_mono_zeta=np.zeros((M, P)), cycle_mono_power=np.zeros((M, Q, P)),
        cycle_mono_term_log_k=np.zeros((M, Q, G, P)), cycle_mono_term_q=np.zeros((M, Q, G, R, P)),
        cycle_mono_term_eta=np.zeros((M, Q, G, P)),
        cycle_mono_term_present=np.zeros((M, Q, G, P), dtype=bool),
        cycle_mono_share=np.ones((M, P), dtype=np.int64), cycle_mono_ln_standard=np.zeros(P),
    )  # fmt: skip
    for j, b in enumerate(built):
        if b is None:
            continue
        tables, slots, form = b
        rows = {
            (int(v["cycle_row_species"][k, j]), "N" if v["cycle_row_at_n"][k, j] else "P"): k
            for k in range(len(form.rows))
        }
        for (species, end), r in slots.items():
            o["cycle_mono_slot_species"][r, j] = species
            o["cycle_mono_slot_at_n"][r, j] = end == "N"
            o["cycle_mono_slot_present"][r, j] = True
            if (species, end) in rows:
                o["cycle_mono_slot_row"][r, j] = rows[(species, end)]
                o["cycle_mono_slot_is_row"][r, j] = True
        m_n, r_n = tables.orders.shape
        q_n, g_n = tables.term_log_k.shape[1:]
        o["cycle_mono_log_k"][:m_n, j] = tables.log_k
        o["cycle_mono_orders"][:m_n, :r_n, j] = tables.orders
        o["cycle_mono_zeta"][:m_n, j] = tables.zeta
        o["cycle_mono_power"][:m_n, :q_n, j] = tables.power
        o["cycle_mono_term_log_k"][:m_n, :q_n, :g_n, j] = tables.term_log_k
        o["cycle_mono_term_q"][:m_n, :q_n, :g_n, :r_n, j] = tables.term_q
        o["cycle_mono_term_eta"][:m_n, :q_n, :g_n, j] = tables.term_eta
        o["cycle_mono_term_present"][:m_n, :q_n, :g_n, j] = tables.term_present
        o["cycle_mono_share"][:m_n, j] = tables.share
        o["cycle_mono_ln_standard"][j] = math.log(form.monomial.standard_state_mM)
    return o


def _net_flow_layout(spec, declaration, all_forms, K, M):
    """The net-flow forms' terms, padded across populations; zero-size where none runs one."""
    P = len(declaration)
    U = max((len(terms) for f in all_forms if f.kinetics == "net_flow" for terms in f.flux_terms), default=0)
    o = dict(
        weight=np.zeros((M, U, P)), counts=np.zeros((M, U, K, P)), standard_RT=np.zeros((M, U, P)),
        charge=np.zeros((M, U, P)), shift=np.zeros((M, U, P)), present=np.zeros((M, U, P), dtype=bool),
    )  # fmt: skip
    valence = dict(zip(spec.model.species_ids, spec.model.valence, strict=True))
    for j, (t, form) in enumerate(zip(declaration, all_forms, strict=True)):
        if form.kinetics != "net_flow":
            continue
        roles = dict(t.roles)
        for mm, terms in enumerate(form.flux_terms):
            for u, term in enumerate(terms):
                o["weight"][mm, u, j] = term.weight
                o["counts"][mm, u, : len(form.rows), j] = term.counts
                o["standard_RT"][mm, u, j] = _standard_part(
                    spec, roles, form.rows, term.counts, [True] * len(form.rows)
                )
                o["charge"][mm, u, j] = sum(
                    valence[roles[r]] * n for (r, e), n in zip(form.rows, term.counts) if e == "P"
                )
                o["shift"][mm, u, j] = term.shift
                o["present"][mm, u, j] = True
    return {f"cycle_nf_{name}": value for name, value in o.items()}


def _diagram_view(p):
    return SimpleNamespace(**{name: getattr(p, f"cycle_dg_{name}") for name in DIAGRAM_FIELDS})


# ---------------------------------------------------------------------------- its stage


class Evaluation(NamedTuple):
    """The population axis at one stage (statement 1, §4): every quantity its hooks project."""

    ln_c: object  # [K, P] (mM)
    c: object  # [K, P] (mM)
    row_node: object  # [K, P]
    psi: object  # [P]
    x: object  # [M, P]: Delta G / RT
    x_terms: object  # [M, P]: X, the absolute sum of x's terms
    held_x: object  # [M, P]: the held rows' part of x
    log_s: object  # [M, P]
    j_plus: object  # [M, P]
    j_minus: object  # [M, P]
    j: object  # [M, P]
    scale: object  # [M, P]: Phi, the one-way scale (a net-flow mode's sum_t k a |w_t| (1 + e^y_t))
    y_terms: object  # [M, P]: Y, the net-flow arguments' largest absolute sum (0 elsewhere)
    d_j_d_psi: object  # [M, P]
    d_j_d_ln_c: object  # [M, K, P]
    diagram: object  # forms.DiagramLogs, or None
    active: object  # [P]
    # [P]: the solver's switch, k > 0, a > 0 and active (its host active, itself present); J is
    # zero elsewhere.
    enabled: object
    valid: object  # [P]: the domain at the stage
    guard: object  # [P]: G = sum_m J x (RT fmol/s)
    allowance: object  # [P]: A (statement 1, §5.2, amendment 2)
    # K3b: a monomial form's slopes over its free slots [M, R, P] and each slot's node [R, P], for
    # the closure's derivative through slots that are no row; None without a monomial form.
    mono_slots: object = None
    # FR-61, FR-62: the turning modes at the stage (a Turning), or None without rotors.
    turning: object = None


class Turning(NamedTuple):
    """The turning modes at one stage (FR-61, FR-62; the module docstring's rotor axis), each [P]
    but `mask` [M, P] (each population's turning mode) and `d_j_d_ln_c` [K, P]: whether it runs
    (it turns a rotor, is enabled and present, and its rotor is not locked); its flux at the solved
    load, J = J+ − J− (fmol/s), and J+ and J−; its load w (k_BT per cycle); its affinity x and the
    loaded X = x + w; the solved rate of one rotor j (cycles/s); the loop's f′; its slopes at the
    loaded state, each over f′; w's parts (|w₀| + r |j|); the stage's validity of each; and its two
    parts, whether both arguments' parts are within the bound and whether the root meets its check
    (each True where the mode does not run), which turning_refusals names."""

    mask: object
    running: object
    j: object
    j_plus: object
    j_minus: object
    w: object
    x: object
    loaded: object
    solved: object
    f_prime: object
    d_j_d_psi: object
    d_j_d_ln_c: object
    load_parts: object
    valid: object
    bounded: object = None
    rooted: object = None
    free_omega: object = None
    cross_d_psi: object = None
    coupled_material: object = None


def _evaluate(read, potentials, control, p, *, xp, voltage_ab=None):
    """The population axis's one evaluation (statement 1, §4): rates, stage_term, material_term,
    readouts and probe are projections of it. voltage_ab, where given (clamped_rates, FR-34), is
    each host's voltage phi_a - phi_b in place of the potentials'."""
    from cells.modules import host_table, node_concentrations

    table = host_table(p, xp=xp)
    host = p.cycle_host
    active = table.active[host] & p.cycle_present  # Its host active, and itself present (Q2).
    a_node, b_node = table.end_a[host], table.end_b[host]
    n_node = xp.where(p.cycle_n_at_b, b_node, a_node)
    p_node = xp.where(p.cycle_n_at_b, a_node, b_node)
    row_node = xp.where(p.cycle_row_at_n, n_node[None, :], p_node[None, :])
    conc = node_concentrations(read, p, xp=xp)
    c = conc[p.cycle_row_species, row_node]
    present = p.cycle_row_present
    positive = xp.isfinite(c) & (c > 0)
    ln_c = xp.where(present, xp.log(xp.where(present & positive, c, 1.0)), 0.0)
    rt = R * p.temperature
    if voltage_ab is not None:  # Clamped (FR-34): phi_N - phi_P from the host's phi_a - phi_b.
        v_np = xp.where(p.cycle_n_at_b, -voltage_ab, voltage_ab)
    elif potentials is None:
        v_np = xp.zeros(host.shape)
    else:
        v_np = potentials[n_node] - potentials[p_node]
    psi = (F / rt) * v_np
    modes = p.cycle_mode_present
    nu = p.cycle_nu
    q = p.cycle_charge_moved
    x = p.cycle_standard_RT + entity_sum(nu * ln_c[None], axis=1, xp=xp) - q * psi[None, :]
    x = xp.where(modes, x, 0.0)
    x_terms = (
        xp.abs(p.cycle_standard_RT)
        + entity_sum(xp.abs(nu) * (xp.abs(ln_c[None]) + 1.0), axis=1, xp=xp)
        + xp.abs(q * psi[None, :])
    )
    held_rows = p.cycle_row_held[None]
    held_x = p.cycle_held_standard_RT + entity_sum(
        xp.where(held_rows, nu * ln_c[None], 0.0), axis=1, xp=xp
    )
    k, a = p.cycle_capacity_fmol_s, control.cycle_availability
    enabled = (k > 0) & (a > 0) & active
    log_ka = xp.log(xp.where(enabled, k, 1.0)) + xp.log(xp.where(enabled, a, 1.0))
    form = p.cycle_form[None, :]
    log_s = xp.zeros(x.shape)
    d_log_s = xp.zeros(nu.shape)
    d_log_s_psi = xp.zeros(x.shape)
    valid = xp.ones(host.shape, dtype=bool)
    if p.cycle_sat_row.shape[1]:  # Static: a factored form is declared.
        ls, grad = forms.hill_log_saturation(
            p.cycle_sat_row, p.cycle_sat_log_k, p.cycle_sat_hill, p.cycle_sat_present, ln_c, xp=xp
        )
        factored = form == FORM_CODES["factored"]
        log_s = xp.where(factored, ls, log_s)
        d_log_s = xp.where(factored[:, None, :], grad, d_log_s)
    diagram = None
    if p.cycle_dg_log_k0.shape[0]:  # Static: a diagram form is declared.
        diagram = forms.diagram_logs(_diagram_view(p), ln_c, psi, xp=xp)
        is_diagram = form == FORM_CODES["diagram"]
        log_s = xp.where(is_diagram, diagram.log_s, log_s)
        d_log_s = xp.where(is_diagram[:, None, :], diagram.d_log_s_d_ln_c, d_log_s)
        d_log_s_psi = xp.where(is_diagram, diagram.d_log_s_d_psi, d_log_s_psi)
    slots_ok = True
    mono_slots = None
    rotating = ROTOR_LAYOUT_FIELDS[0] in type(p)._fields  # Static (FR-61, FR-62): rotors declared.
    # [M, P]: each mode's ln S as a sum of parts (B10), for rotors; no array without them (D148).
    rate_parts = xp.zeros(x.shape) if rotating else None
    if _mono(p):  # Static: a monomial form is declared (K6).
        slot_node = xp.where(p.cycle_mono_slot_at_n, n_node[None, :], p_node[None, :])
        c_slot = conc[p.cycle_mono_slot_species, slot_node]  # [R, P], free (the stage's read)
        live = p.cycle_mono_slot_present
        slot_positive = xp.isfinite(c_slot) & (c_slot > 0)
        ln_c_slot = xp.log(xp.where(live & slot_positive, c_slot, 1.0))
        ln_a = xp.where(live, ln_c_slot - p.cycle_mono_ln_standard[None, :], 0.0)
        table = SimpleNamespace(
            **{n: getattr(p, f"cycle_mono_{n}") for n in forms.MonomialTables._fields}
        )
        mono = forms.monomial_logs(table, ln_a, psi, x, xp=xp)
        is_mono = form == FORM_CODES["monomial"]
        on_rows = forms.slots_on_rows(
            mono.d_ln_a, p.cycle_mono_slot_row, p.cycle_mono_slot_is_row, nu.shape[1], xp=xp
        )  # Slopes on rows by (species, node); the share's d/dx carries dx/d ln c = nu.
        log_s = xp.where(is_mono, mono.log_s, log_s)
        d_log_s = xp.where(is_mono[:, None, :], on_rows + mono.d_x[:, None, :] * nu, d_log_s)
        d_log_s_psi = xp.where(is_mono, mono.d_psi - q * mono.d_x, d_log_s_psi)  # dx/dpsi = -q
        slots_ok = xp.all(xp.where(live, slot_positive, True), axis=0)
        mono_slots = (mono.d_ln_a, slot_node)
        if rotating:  # Static: the parts of a monomial ln S (a turning mode's: no factors).
            magnitude = xp.where(live, xp.abs(ln_c_slot) + xp.abs(p.cycle_mono_ln_standard)[None, :], 0.0)
            rate_parts = (
                xp.abs(p.cycle_mono_log_k)
                + entity_sum(xp.abs(p.cycle_mono_orders) * magnitude[None], axis=1, xp=xp)
                + xp.abs(p.cycle_mono_zeta) * _psi_parts(potentials, voltage_ab, n_node, p_node, p, xp=xp)[None, :]
            )
    on = modes & enabled[None, :]
    log_plus = log_ka[None, :] + log_s
    j_fd = xp.where(on, forms.sign_exact_flux(log_plus, x, xp=xp), 0.0)
    j_plus = xp.where(on, xp.exp(log_plus), 0.0)
    j_minus = xp.where(on, xp.exp(log_plus + x), 0.0)
    j = j_fd
    scale = j_plus + j_minus
    d_j_d_psi = j * d_log_s_psi + q * j_minus
    d_j_d_ln_c = j[:, None, :] * d_log_s - j_minus[:, None, :] * nu
    y_terms = xp.zeros(x.shape)
    terms_count = xp.ones(x.shape)
    if p.cycle_nf_weight.shape[1]:  # Static: a net-flow form is declared.
        nf = SimpleNamespace(**{n: getattr(p, f"cycle_nf_{n}") for n in NET_FLOW_FIELDS})
        y = (
            nf.standard_RT
            + entity_sum(nf.counts * ln_c[None, None], axis=2, xp=xp)
            - nf.charge * psi[None, None, :]
            + nf.shift * psi[None, None, :]
        )  # [M, U, P]
        y_abs = (
            xp.abs(nf.standard_RT)
            + entity_sum(xp.abs(nf.counts) * (xp.abs(ln_c[None, None]) + 1.0), axis=2, xp=xp)
            + xp.abs(nf.charge * psi[None, None, :])
            + xp.abs(nf.shift * psi[None, None, :])
        )
        ka = xp.exp(log_ka)[None, None, :]
        weight = xp.where(nf.present & on[:, None, :], nf.weight * ka, 0.0)
        e_y = xp.exp(xp.where(nf.present, y, 0.0))
        j_nf = entity_sum(weight * -xp.expm1(xp.where(nf.present, y, 0.0)), axis=1, xp=xp)
        phi_nf = entity_sum(xp.abs(weight) * (1.0 + e_y), axis=1, xp=xp)  # Each term's own scale.
        flow = form == FORM_CODES["net_flow"]
        j = xp.where(flow, j_nf, j)
        scale = xp.where(flow, phi_nf, scale)
        d_j_d_psi = xp.where(
            flow, entity_sum(weight * e_y * (nf.charge - nf.shift), axis=1, xp=xp), d_j_d_psi
        )
        d_j_d_ln_c = xp.where(
            flow[:, None, :],
            -entity_sum(weight[:, :, None, :] * e_y[:, :, None, :] * nf.counts, axis=1, xp=xp),
            d_j_d_ln_c,
        )  # fmt: skip
        y_terms = xp.where(flow, xp.max(xp.where(nf.present, y_abs, 0.0), axis=1), y_terms)
        counted = xp.maximum(entity_sum(nf.present, axis=1, xp=xp), 1)
        terms_count = xp.where(flow, counted, terms_count)
        j_plus = xp.where(flow, xp.nan, j_plus)
        j_minus = xp.where(flow, xp.nan, j_minus)
    turning, loaded = None, x
    if rotating:  # Static (FR-61, FR-62): each turning mode at its loaded and solved state.
        psi_parts = _psi_parts(potentials, voltage_ab, n_node, p_node, p, xp=xp)
        x_parts = (
            xp.abs(p.cycle_standard_RT)
            + entity_sum(xp.abs(nu) * xp.abs(ln_c[None]), axis=1, xp=xp)
            + xp.abs(q) * psi_parts[None, :]
        )
        ka_parts = xp.where(enabled, xp.abs(xp.log(xp.where(enabled, k, 1.0))) + xp.abs(xp.log(xp.where(enabled, a, 1.0))), 0.0)
        turning = _turning(
            p, control, x, q, psi, psi_parts, log_plus, d_log_s, d_log_s_psi, nu, on, ka_parts,
            rate_parts, x_parts, c=c, row_node=row_node, log_ka=log_ka, xp=xp,
        )  # fmt: skip
        mask = turning.mask
        j_plus = xp.where(mask, turning.j_plus[None, :], j_plus)
        j_minus = xp.where(mask, turning.j_minus[None, :], j_minus)
        j = xp.where(mask, turning.j[None, :], j)
        scale = xp.where(mask, (turning.j_plus + turning.j_minus)[None, :], scale)
        d_j_d_psi = xp.where(mask, turning.d_j_d_psi[None, :], d_j_d_psi)
        d_j_d_ln_c = xp.where(mask[:, None, :], turning.d_j_d_ln_c[None], d_j_d_ln_c)
        x_terms = xp.where(mask, x_terms + turning.load_parts[None, :], x_terms)
        loaded = xp.where(mask, turning.loaded[None, :], x)
    # The domain at the stage: positive finite reads, |x| <= 80, the declared pH bands, finite
    # kinetics; only where the population's host is active (an inactive host moves nothing).
    rows_ok = xp.all(xp.where(present, positive, True), axis=0)
    within = xp.abs(x) <= MAX_ABS_AFFINITY_OVER_RT
    if _mono(p):  # Static (K6): the monomial form's domain is one-sided, x <= 80.
        within = xp.where(form == FORM_CODES["monomial"], x <= MAX_ABS_AFFINITY_OVER_RT, within)
    x_ok = xp.all(xp.where(modes, within, True), axis=0)
    finite = xp.all(xp.where(on, xp.isfinite(j) & xp.isfinite(scale), True), axis=0)
    if p.cycle_band_row.shape[0]:  # Static: a pH band is declared.
        cols = xp.arange(host.shape[0])
        ph = (LN_PH_STANDARD - ln_c[p.cycle_band_row, cols[None, :]]) * INV_LN10
        inside = xp.abs(ph - p.cycle_band_center) <= p.cycle_band_width
        bands_ok = xp.all(xp.where(p.cycle_band_present, inside, True), axis=0)
    else:
        bands_ok = True
    ok = rows_ok & x_ok & finite & bands_ok
    if _mono(p):  # Static: a world without the monomial form keeps today's program.
        ok = ok & slots_ok
    if rotating:  # Static: each turning mode's loop and its arguments' bound.
        ok = ok & turning.valid
    valid = xp.where(active, ok, True)
    # The guard (statement 1, §5.2; amendment 2): G = sum_m J x <= A, at the loaded X (FR-62).
    guard = entity_sum(j * x, axis=0, xp=xp)
    if rotating:  # Static: sum_m J X = sum_m J x + J w over each turning mode.
        guard = guard + turning.j * turning.w
    rows_count = entity_sum(present, axis=0, xp=xp)[None, :]
    mode_count = entity_sum(modes, axis=0, xp=xp)[None, :]
    coefficient = (rows_count + 10.0) * x_terms + (
        terms_count + mode_count + 12.0 + (rows_count + 11.0) * y_terms
    ) * xp.abs(loaded)
    allowance = forms.UNIT_ROUNDOFF * entity_sum(
        xp.where(on, scale * coefficient, 0.0), axis=0, xp=xp
    )
    valid = valid & xp.where(active, guard <= allowance, True)
    return Evaluation(
        ln_c, c, row_node, psi, x, x_terms, held_x, log_s, j_plus, j_minus, j, scale, y_terms,
        d_j_d_psi, d_j_d_ln_c, diagram, active, enabled, valid, guard, allowance, mono_slots,
        turning,
    )  # fmt: skip


def _psi_parts(potentials, voltage_ab, n_node, p_node, p, *, xp):
    """[P] the parts of ψ as an argument sums them (B15): (F/RT)(|φ_N| + |φ_P|), since ψ is formed
    as a difference of two potentials; a clamped voltage's (F/RT)|V| (FR-34); 0 without potentials."""
    if voltage_ab is not None:
        return (F / (R * p.temperature)) * xp.abs(xp.broadcast_to(voltage_ab, p.cycle_host.shape))
    if potentials is None:
        return xp.zeros(p.cycle_host.shape)
    return rotor.psi_parts(potentials[n_node], potentials[p_node], p.temperature, xp=xp)


def _take(values, mode, *, xp):
    """values [M, ...rest, P] at each population's mode [P]: [...rest, P] (an index, no sum)."""
    index = xp.broadcast_to(mode.reshape((1,) + (1,) * (values.ndim - 2) + mode.shape),
                            (1,) + values.shape[1:])  # fmt: skip
    return xp.take_along_axis(values, index, axis=0)[0]


def _serial_inhibition(p, c, *, xp):
    """(log_inh, inh_frac, inh_mask) for serial_loaded non-competitive inhibition (FR-78)."""
    K = c.shape[0]
    c_inh = _take(c, p.cycle_serial_inh_row, xp=xp)
    safe = p.cycle_serial_inh_present & xp.isfinite(c_inh) & (c_inh > 0)
    inh_ratio = xp.where(safe, c_inh / p.cycle_serial_inh_k_mM, 0.0)
    log_inh = xp.where(safe, xp.log1p(inh_ratio), 0.0)
    inh_frac = xp.where(safe, inh_ratio / (1.0 + inh_ratio), 0.0)
    inh_mask = (xp.arange(K)[:, None] == p.cycle_serial_inh_row[None, :]) & p.cycle_serial_inh_present[None, :]
    return log_inh, inh_frac, inh_mask


def _turning(p, control, x, q, psi, psi_parts, log_plus, d_log_s, d_log_s_psi, nu, on, ka_parts,
             rate_parts, x_parts, *, c=None, row_node=None, log_ka=None, xp):  # fmt: skip
    """The turning modes at the stage (Turning): each population's turning mode, loaded by its
    rotor's drag and torque (scalar or coupled SPD matrix, FR-78), solved with the rotor
    (laws/mechanics/overdamped_rotor), and its validity: the root's check, and each argument's
    absolute sum of parts at most ARGUMENT_BOUND (B10, B15)."""
    if _coupled_rotors(p):  # Static (FR-78): coupled SPD resistance matrix.
        return _turning_coupled(
            p, control, x, q, psi, psi_parts, log_plus, d_log_s, d_log_s_psi, nu, on, ka_parts,
            rate_parts, x_parts, c, row_node, log_ka, xp=xp,
        )  # fmt: skip
    M = x.shape[0]
    mode = p.cycle_turning_mode
    mask = (xp.arange(M)[:, None] == mode[None, :]) & p.cycle_turns[None, :]
    index = p.cycle_rotor_index
    if p.rotor_count.shape[0]:  # Static: an empty rotor axis has nothing to read.
        torque = control.rotor_torque_pN_nm[index]
        if "rotor_direction" in type(control)._fields:  # Static (FR-85).
            torque = control.rotor_direction[index] * torque
        locked = (control.rotor_lock > 0.5)[index] | ~_rotor_active(p, xp=xp)[index]
        gamma = (
            control.rotor_drag_gamma[index]
            if "rotor_drag_gamma" in type(control)._fields
            else p.rotor_gamma[index]
        )
    else:
        torque = gamma = xp.zeros(mode.shape)
        locked = xp.zeros(mode.shape, dtype=bool)
    theta, share, zeta = p.cycle_step_angle, p.cycle_load_share, p.cycle_voltage_share
    kbt = rotor.kbt_pn_nm(p.temperature)
    w0, r = -theta * torque / kbt, theta * theta * gamma / kbt
    q_t, x_t = _take(q, mode, xp=xp), _take(x, mode, xp=xp)
    log0 = _take(log_plus, mode, xp=xp) + zeta * q_t * psi  # The voltage share's term.
    running = p.cycle_turns & _take(on, mode, xp=xp) & ~locked
    scale = xp.where(running, p.cycle_rotor_scale, 1.0)
    if not _serial(p):  # Static (D148): exact uncoupled monomial path untouched.
        root = rotor.solve(
            xp.where(running, log0, 0.0), xp.where(running, x_t, 0.0), xp.where(running, w0, 0.0),
            xp.where(running, r, 0.0), share, scale, xp=xp,
        )  # fmt: skip
        w = xp.where(running, root.w, 0.0)
        loaded = x_t + w
        log_loaded = log0 - share * w
        plus = xp.where(running, xp.exp(log_loaded), 0.0)
        minus = xp.where(running, xp.exp(log_loaded + loaded), 0.0)
        net = xp.where(running, forms.sign_exact_flux(log_loaded, loaded, xp=xp), 0.0)
        slope = xp.where(running, root.f_prime, 1.0)
        d_psi = (net * (_take(d_log_s_psi, mode, xp=xp) + zeta * q_t) + q_t * minus) / slope
        d_ln_c = (net[None, :] * _take(d_log_s, mode, xp=xp) - minus[None, :] * _take(nu, mode, xp=xp)) / slope[None, :]
        solved = xp.where(running, root.j, 0.0)
        load_parts = xp.where(running, xp.abs(w0) + xp.abs(r * solved), 0.0)
        plus_parts = (ka_parts + _take(rate_parts, mode, xp=xp) + xp.abs(zeta * q_t) * psi_parts
                      + share * load_parts)  # fmt: skip
        minus_parts = plus_parts + _take(x_parts, mode, xp=xp) + load_parts
        # The argument bound holds |x|, |w| and |X| within it too: each is a part of ln J-'s sum.
        bounded = (plus_parts <= rotor.ARGUMENT_BOUND) & (minus_parts <= rotor.ARGUMENT_BOUND)
        rooted = rotor.root_admitted(root, xp=xp)
        return Turning(
            mask, running, net, plus, minus, w, x_t, loaded, solved, slope, d_psi, d_ln_c, load_parts,
            xp.where(running, rooted & bounded, True), xp.where(running, bounded, True),
            xp.where(running, rooted, True),
        )  # fmt: skip
    # Static: uncoupled turning with at least one serial_loaded population (FR-78).
    is_ser = p.cycle_serial_present
    log_inh, inh_frac, inh_mask = _serial_inhibition(p, c, xp=xp)
    log_k_eff = log_ka - log_inh
    ser_run = running & is_ser
    sroot = rotor.solve_serial_scalar(
        xp.where(ser_run, log_k_eff + xp.log(scale), 0.0),
        xp.where(ser_run, x_t, 0.0),
        xp.where(ser_run, w0, 0.0),
        xp.where(ser_run, r, 0.0),
        p.cycle_serial_energy_kT,
        p.cycle_serial_drive_split,
        xp=xp,
    )
    sw = xp.where(ser_run, sroot.w, 0.0)
    _, _, _, _, zeta_eff, _ = rotor.serial_one_way(
        xp.where(ser_run, log_k_eff + xp.log(scale), 0.0),
        xp.where(ser_run, x_t, 0.0),
        sw,
        p.cycle_serial_energy_kT,
        p.cycle_serial_drive_split,
        xp=xp,
    )
    s_plus = xp.where(ser_run, sroot.j_plus / scale, 0.0)
    s_minus = xp.where(ser_run, sroot.j_minus / scale, 0.0)
    s_net = xp.where(ser_run, sroot.j / scale, 0.0)
    s_slope = xp.where(ser_run, sroot.f_prime, 1.0)
    nu_t = _take(nu, mode, xp=xp)
    s_d_psi = q_t * (zeta_eff * s_net + s_minus) / s_slope
    s_d_ln_c = (
        -(zeta_eff * s_net + s_minus)[None, :] * nu_t - xp.where(inh_mask, (inh_frac * s_net)[None, :], 0.0)
    ) / s_slope[None, :]
    s_solved = xp.where(ser_run, sroot.j, 0.0)
    s_rooted = rotor.root_admitted(sroot, xp=xp)
    if _mono(p):  # Static: mixed world carrying both monomial and serial_loaded rotors.
        mono_run = running & ~is_ser
        mroot = rotor.solve(
            xp.where(mono_run, log0, 0.0), xp.where(mono_run, x_t, 0.0), xp.where(mono_run, w0, 0.0),
            xp.where(mono_run, r, 0.0), share, scale, xp=xp,
        )  # fmt: skip
        mw = xp.where(mono_run, mroot.w, 0.0)
        m_loaded = x_t + mw
        m_log_loaded = log0 - share * mw
        m_plus = xp.where(mono_run, xp.exp(m_log_loaded), 0.0)
        m_minus = xp.where(mono_run, xp.exp(m_log_loaded + m_loaded), 0.0)
        m_net = xp.where(mono_run, forms.sign_exact_flux(m_log_loaded, m_loaded, xp=xp), 0.0)
        m_slope = xp.where(mono_run, mroot.f_prime, 1.0)
        m_d_psi = (m_net * (_take(d_log_s_psi, mode, xp=xp) + zeta * q_t) + q_t * m_minus) / m_slope
        m_d_ln_c = (m_net[None, :] * _take(d_log_s, mode, xp=xp) - m_minus[None, :] * nu_t) / m_slope[None, :]
        m_solved = xp.where(mono_run, mroot.j, 0.0)
        m_rooted = rotor.root_admitted(mroot, xp=xp)
        w = xp.where(is_ser, sw, mw)
        plus = xp.where(is_ser, s_plus, m_plus)
        minus = xp.where(is_ser, s_minus, m_minus)
        net = xp.where(is_ser, s_net, m_net)
        slope = xp.where(is_ser, s_slope, m_slope)
        d_psi = xp.where(is_ser, s_d_psi, m_d_psi)
        d_ln_c = xp.where(is_ser[None, :], s_d_ln_c, m_d_ln_c)
        solved = xp.where(is_ser, s_solved, m_solved)
        rooted = xp.where(is_ser, s_rooted, m_rooted)
    else:
        w, plus, minus, net, slope = sw, s_plus, s_minus, s_net, s_slope
        d_psi, d_ln_c, solved, rooted = s_d_psi, s_d_ln_c, s_solved, s_rooted
    loaded = x_t + w
    load_parts = xp.where(running, xp.abs(w0) + xp.abs(r * solved), 0.0)
    x_parts_t = _take(x_parts, mode, xp=xp)
    serial_bounded = (
        (x_parts_t + load_parts <= rotor.ARGUMENT_BOUND)
        & (load_parts + xp.abs(p.cycle_serial_energy_kT) <= rotor.ARGUMENT_BOUND)
        & (x_parts_t + xp.abs(p.cycle_serial_energy_kT) <= rotor.ARGUMENT_BOUND)
        & (ka_parts + log_inh + xp.abs(loaded) <= rotor.ARGUMENT_BOUND)
    )
    if _mono(p):
        plus_parts = (ka_parts + _take(rate_parts, mode, xp=xp) + xp.abs(zeta * q_t) * psi_parts
                      + share * load_parts)  # fmt: skip
        minus_parts = plus_parts + x_parts_t + load_parts
        mono_bounded = (plus_parts <= rotor.ARGUMENT_BOUND) & (minus_parts <= rotor.ARGUMENT_BOUND)
        bounded = xp.where(is_ser, serial_bounded, mono_bounded)
    else:
        bounded = serial_bounded
    return Turning(
        mask, running, net, plus, minus, w, x_t, loaded, solved, slope, d_psi, d_ln_c, load_parts,
        xp.where(running, rooted & bounded, True), xp.where(running, bounded, True),
        xp.where(running, rooted, True),
    )  # fmt: skip


def _turning_coupled(p, control, x, q, psi, psi_parts, log_plus, d_log_s, d_log_s_psi, nu, on,
                     ka_parts, rate_parts, x_parts, c, row_node, log_ka, *, xp):  # fmt: skip
    """Coupled SPD viscous-load stage solve (FR-78): Schur elimination of free unlocked rotors,
    global damped Newton on turned unlocked rotors, and exact implicit coupled derivatives."""
    M, P = x.shape[0], x.shape[1]
    W = p.rotor_count.shape[0]
    mode = p.cycle_turning_mode
    mask = (xp.arange(M)[:, None] == mode[None, :]) & p.cycle_turns[None, :]
    torque_w = control.rotor_torque_pN_nm
    locked_w = (control.rotor_lock > 0.5) | ~_rotor_active(p, xp=xp)
    free_run_w = ~p.rotor_turned & ~locked_w
    r_phys = (
        control.rotor_resistance_matrix_ctrl
        if "rotor_resistance_matrix_ctrl" in type(control)._fields
        else p.rotor_resistance_matrix
    )
    if P == 0:  # Static: free coupled rotors only (empty populations list).
        _, _, free_tau_sol, _ = rotor.schur_free_elimination(
            r_phys, torque_w, xp.zeros(W, dtype=bool), free_run_w, xp=xp
        )
        free_omega = xp.where(free_run_w, free_tau_sol, 0.0)
        z = xp.zeros(0)
        zt = xp.ones(0, dtype=bool)
        zf = xp.zeros(0, dtype=bool)
        return Turning(
            mask, zf, z, z, z, z, z, z, z, z, z, xp.zeros((nu.shape[1], 0)), z, zt, zt, zt,
            free_omega=free_omega, cross_d_psi=z,
        )  # fmt: skip
    index = p.cycle_rotor_index
    pop_w = p.rotor_population
    running = p.cycle_turns & _take(on, mode, xp=xp) & ~locked_w[index]
    turned_run_w = p.rotor_turned & ~locked_w & running[pop_w]
    if "rotor_direction" in type(control)._fields:  # Static (FR-85).
        dir_w = xp.where(p.rotor_turned, control.rotor_direction, 1.0)
        r_motor, torque_motor = rotor.motor_frame_load(r_phys, torque_w, dir_w, xp=xp)
    else:
        r_motor, torque_motor = r_phys, torque_w
    r_eff, tau_eff, free_tau_sol, free_rt_sol = rotor.schur_free_elimination(
        r_motor, torque_motor, turned_run_w, free_run_w, xp=xp
    )
    kbt = rotor.kbt_pn_nm(p.temperature)
    theta, share, zeta = p.cycle_step_angle, p.cycle_load_share, p.cycle_voltage_share
    q_t, x_t = _take(q, mode, xp=xp), _take(x, mode, xp=xp)
    nu_t = _take(nu, mode, xp=xp)
    log0 = _take(log_plus, mode, xp=xp) + zeta * q_t * psi
    scale = xp.where(running, p.cycle_rotor_scale, 1.0)
    theta_w = xp.where(turned_run_w, theta[pop_w], 0.0)
    scale_w = xp.where(turned_run_w, p.cycle_rotor_scale[pop_w], 1.0)
    r_tilde = (theta_w[:, None] * r_eff * theta_w[None, :]) / kbt
    w0_w = -theta_w * tau_eff / kbt
    x_w = xp.where(turned_run_w, x_t[pop_w], 0.0)
    log0_w = xp.where(turned_run_w, log0[pop_w], 0.0)
    share_w = share[pop_w]
    r_diag = xp.diag(r_tilde)
    has_serial = _serial(p)
    has_mono = _mono(p)
    if has_serial:
        is_ser_p = p.cycle_serial_present
        log_inh, inh_frac, inh_mask = _serial_inhibition(p, c, xp=xp)
        log_k_eff = log_ka - log_inh
        is_ser_w = turned_run_w & is_ser_p[pop_w]
        e_kt_w = p.cycle_serial_energy_kT[pop_w]
        alpha_w = p.cycle_serial_drive_split[pop_w]
        log_k_rot_w = xp.where(is_ser_w, log_k_eff[pop_w] + xp.log(scale_w), 0.0)
        ser_init = rotor.solve_serial_scalar(
            log_k_rot_w, x_w, xp.where(is_ser_w, w0_w, 0.0), xp.where(is_ser_w, r_diag, 0.0),
            e_kt_w, alpha_w, xp=xp,
        ).w  # fmt: skip
    if has_mono or not has_serial:
        mono_run_w = turned_run_w & ~is_ser_w if has_serial else turned_run_w
        mono_init = rotor.solve(
            xp.where(mono_run_w, log0_w, 0.0), x_w, xp.where(mono_run_w, w0_w, 0.0),
            xp.where(mono_run_w, r_diag, 0.0), share_w, scale_w, xp=xp,
        ).w  # fmt: skip
    if has_serial and has_mono:
        w_init = xp.where(is_ser_w, ser_init, mono_init)
    elif has_serial:
        w_init = ser_init
    else:
        w_init = mono_init

    def eval_motor(w_vec):
        if has_serial and not has_mono:
            sp, sm, sn, _, _, sd = rotor.serial_one_way(log_k_rot_w, x_w, w_vec, e_kt_w, alpha_w, xp=xp)
            return sp, sm, sn, sd
        mp, mm, mn = rotor.one_way(log0_w, x_w, w_vec, share_w, scale_w, xp=xp)
        md = share_w * mp + (1.0 - share_w) * mm
        if not has_serial:
            return mp, mm, mn, md
        sp, sm, sn, _, _, sd = rotor.serial_one_way(log_k_rot_w, x_w, w_vec, e_kt_w, alpha_w, xp=xp)
        return (
            xp.where(is_ser_w, sp, mp),
            xp.where(is_ser_w, sm, mm),
            xp.where(is_ser_w, sn, mn),
            xp.where(is_ser_w, sd, md),
        )

    croot = rotor.solve_coupled(eval_motor, w0_w, r_tilde, w_init, turned_run_w, xp=xp)
    rooted_w = rotor.coupled_root_admitted(croot, w0_w, turned_run_w, xp=xp)
    omega_turned = xp.where(turned_run_w, theta_w * croot.j, 0.0)
    free_omega = xp.where(free_run_w, free_tau_sol - free_rt_sol @ omega_turned, 0.0)
    w = xp.where(running, croot.w[index], 0.0)
    solved = xp.where(running, croot.j[index], 0.0)
    loaded = x_t + w
    plus = xp.where(running, croot.j_plus[index] / scale, 0.0)
    minus = xp.where(running, croot.j_minus[index] / scale, 0.0)
    net = xp.where(running, croot.j[index] / scale, 0.0)
    # Exact coupled implicit response operator A = (I + D R_tilde)^(-1) on turned_run_w.
    op_a = rotor.coupled_derivative_operator(croot.r_tilde, croot.dj_dw_neg, turned_run_w, xp=xp)
    b_psi_mono = net * (_take(d_log_s_psi, mode, xp=xp) + zeta * q_t) + q_t * minus
    b_lnc_mono = net[None, :] * _take(d_log_s, mode, xp=xp) - minus[None, :] * nu_t
    if has_serial:
        ser_run_p = running & is_ser_p
        _, _, _, _, zeta_eff_p, _ = rotor.serial_one_way(
            xp.where(ser_run_p, log_k_eff + xp.log(scale), 0.0),
            xp.where(ser_run_p, x_t, 0.0),
            xp.where(ser_run_p, w, 0.0),
            p.cycle_serial_energy_kT,
            p.cycle_serial_drive_split,
            xp=xp,
        )
        b_psi_ser = q_t * (zeta_eff_p * net + minus)
        b_lnc_ser = -(zeta_eff_p * net + minus)[None, :] * nu_t - xp.where(
            inh_mask, (inh_frac * net)[None, :], 0.0
        )
        b_psi_p = xp.where(is_ser_p, b_psi_ser, b_psi_mono)
        b_lnc_p = xp.where(is_ser_p[None, :], b_lnc_ser, b_lnc_mono)
    else:
        b_psi_p, b_lnc_p = b_psi_mono, b_lnc_mono
    b_psi_p = xp.where(running, b_psi_p, 0.0)
    b_lnc_p = xp.where(running[None, :], b_lnc_p, 0.0)
    sign_p = xp.where(p.cycle_n_at_b, -1.0, 1.0)
    sign_w = sign_p[pop_w]
    host_w = p.cycle_host[pop_w]
    b_v_w = xp.where(turned_run_w, scale_w * b_psi_p[pop_w] * sign_w, 0.0)
    pair_active = turned_run_w[:, None] & turned_run_w[None, :]
    same_host = (host_w[:, None] == host_w[None, :]) & pair_active
    dj_dv_w = entity_sum(xp.where(same_host, op_a * b_v_w[None, :], 0.0), axis=1, xp=xp)
    cross_dv_w = entity_sum(
        xp.where(~same_host & pair_active, xp.abs(op_a) * xp.abs(b_v_w)[None, :], 0.0),
        axis=1,
        xp=xp,
    )
    d_psi = xp.where(running, dj_dv_w[index] * sign_p / scale, 0.0)
    cross_d_psi = xp.where(running, cross_dv_w[index] / scale, 0.0)
    b_lnc_w = xp.where(turned_run_w[None, :], scale_w[None, :] * b_lnc_p[:, pop_w], 0.0)
    sp_w = p.cycle_row_species[:, pop_w]
    nd_w = row_node[:, pop_w]
    pr_w = p.cycle_row_present[:, pop_w]
    match = (
        (sp_w[:, None, :, None] == sp_w[None, :, None, :])
        & (nd_w[:, None, :, None] == nd_w[None, :, None, :])
        & pr_w[:, None, :, None]
        & pr_w[None, :, None, :]
        & pair_active[None, None, :, :]
    )
    b_matched = entity_sum(xp.where(match, b_lnc_w[None, :, None, :], 0.0), axis=1, xp=xp)  # [K, W, W]
    dj_dlnc_w = entity_sum(op_a[None, :, :] * b_matched, axis=2, xp=xp)  # [K, W]
    d_ln_c = xp.where(running[None, :], dj_dlnc_w[:, index] / scale[None, :], 0.0)
    slope = xp.where(running, 1.0 / xp.maximum(xp.diag(op_a)[index], 1e-30), 1.0)
    load_parts_w = xp.abs(w0_w) + xp.abs(croot.r_tilde) @ xp.abs(croot.j)
    load_parts = xp.where(running, load_parts_w[index], 0.0)
    x_parts_t = _take(x_parts, mode, xp=xp)
    plus_parts = (ka_parts + _take(rate_parts, mode, xp=xp) + xp.abs(zeta * q_t) * psi_parts
                  + share * load_parts)  # fmt: skip
    minus_parts = plus_parts + x_parts_t + load_parts
    mono_bounded = (plus_parts <= rotor.ARGUMENT_BOUND) & (minus_parts <= rotor.ARGUMENT_BOUND)
    if has_serial:
        serial_bounded = (
            (x_parts_t + load_parts <= rotor.ARGUMENT_BOUND)
            & (load_parts + xp.abs(p.cycle_serial_energy_kT) <= rotor.ARGUMENT_BOUND)
            & (x_parts_t + xp.abs(p.cycle_serial_energy_kT) <= rotor.ARGUMENT_BOUND)
            & (ka_parts + log_inh + xp.abs(loaded) <= rotor.ARGUMENT_BOUND)
        )
        bounded = xp.where(is_ser_p, serial_bounded, mono_bounded)
    else:
        bounded = mono_bounded
    rooted = xp.where(running, rooted_w[index], True)
    return Turning(
        mask, running, net, plus, minus, w, x_t, loaded, solved, slope, d_psi, d_ln_c, load_parts,
        xp.where(running, rooted & bounded, True), xp.where(running, bounded, True),
        xp.where(running, rooted, True), free_omega=free_omega, cross_d_psi=cross_d_psi,
        coupled_material=(op_a, b_lnc_p, turned_run_w, scale_w),
    )  # fmt: skip


TURNING_REFUSALS = ("the argument bound", "the root's check")  # turning_refusals' names, in its order.


def turning_refusals(read, potentials, control, p, *, xp=np):
    """The rotor axis's names for a stage its validity refuses (the rotary-load protocol's naming pass, its
    TABLE.md §5): [(population index, name), ...] for each turning mode that runs and is refused, its names in
    TURNING_REFUSALS' order, "the argument bound" where an exponential argument's absolute sum of parts exceeds
    rotor.ARGUMENT_BOUND and "the root's check" where the root fails overdamped_rotor.root_admitted; [] where every
    turning mode is admitted, or no rotor is declared. At a stage's read, potentials and control, on the host: it
    books nothing, and no step calls it."""
    if ROTOR_LAYOUT_FIELDS[0] not in type(p)._fields:
        return []
    t = _evaluate(read, potentials, control, p, xp=xp).turning
    out = []
    for k in range(int(np.asarray(t.running).shape[0])):
        for name, ok in zip(TURNING_REFUSALS, (t.bounded, t.rooted), strict=True):
            if not bool(np.asarray(ok)[k]):
                out.append((k, name))
    return out


def _rotor_active(p, *, xp):
    """[W] each rotor present (Q2) on an active patch."""
    from cells.modules import host_table

    return host_table(p, xp=xp).active[p.rotor_host] & p.rotor_present


class RotorValues(NamedTuple):
    """The rotor axis at one stage, each [W]: its speed ω (rad/s), the turning population's torque
    on it τ_u (pN·nm; 0 for a free or locked rotor), and the rates of its drag heat, of its external
    agent's work and of its population's work on it (pJ/s)."""

    omega: object
    torque: object
    drag_heat: object
    external_work: object
    population_work: object


def _rotor_values(e, control, p, *, xp):
    """The rotor axis's RotorValues at the evaluation e (the module docstring's rotor axis): a
    turned rotor's ω is γ Θ times its population's solved rate, a free rotor's τ_x/γ_drag, a
    locked rotor's 0."""
    torque, locked = control.rotor_torque_pN_nm, control.rotor_lock > 0.5
    gamma = (
        control.rotor_drag_gamma
        if "rotor_drag_gamma" in type(control)._fields
        else p.rotor_gamma
    )
    count, turned = p.rotor_count, p.rotor_turned
    locked = locked | ~_rotor_active(p, xp=xp)  # An absent rotor, or one on a closed patch, is held.
    free = torque / xp.where(gamma > 0, gamma, 1.0)
    if p.cycle_turns.shape[0]:  # Static: an empty population axis turns nothing.
        pop = p.rotor_population
        t = e.turning
        turned_omega = p.cycle_step_angle[pop] * t.solved[pop]
        if "rotor_direction" in type(control)._fields:  # Static (FR-85).
            turned_omega = control.rotor_direction * turned_omega
        work = 1e-3 * R * p.temperature * t.j[pop] * t.w[pop]
    else:
        turned_omega = work = xp.zeros(gamma.shape)
    if _coupled_rotors(p):  # Static (FR-78, FR-85): coupled SPD resistance and Cholesky drag heat.
        r_phys = (
            control.rotor_resistance_matrix_ctrl
            if "rotor_resistance_matrix_ctrl" in type(control)._fields
            else p.rotor_resistance_matrix
        )
        chol_phys = (
            control.rotor_resistance_chol_ctrl
            if "rotor_resistance_chol_ctrl" in type(control)._fields
            else p.rotor_resistance_chol
        )
        omega = xp.where(locked, 0.0, xp.where(turned, turned_omega, e.turning.free_omega))
        drag_torque = r_phys @ omega
        torque_u = xp.where(turned & ~locked, drag_torque - torque, 0.0)
        z = chol_phys @ omega
        drag = rotor.PJ_PER_PN_NM * count * z * z
    else:
        omega = xp.where(locked, 0.0, xp.where(turned, turned_omega, free))
        torque_u = xp.where(turned & ~locked, gamma * omega - torque, 0.0)
        drag = rotor.PJ_PER_PN_NM * count * gamma * omega * omega
    external = rotor.PJ_PER_PN_NM * count * torque * omega
    population = xp.where(turned & ~locked, work, 0.0)
    return RotorValues(omega, torque_u, drag, external, population)


def _flat_scatter(values, species, nodes, shape, *, xp):
    """values [K, P] summed into [species, node] at (species [K, P], node [K, P])."""
    return scatter(values, xp.zeros(shape), (species, nodes), xp=xp)


_HOST_EVAL_LOCAL = threading.local()


def _host_eval_key(read, potentials, control, p):
    """Exact bitwise input key for host-only `_evaluate` reuse between rates and readouts."""
    h = hashlib.blake2b(digest_size=16)

    def feed(arr):
        a = np.asarray(arr)
        h.update(str(a.shape).encode())
        h.update(b":")
        h.update(a.dtype.str.encode())
        h.update(b":")
        if a.dtype == object:
            h.update(repr(a).encode())
        elif a.flags.c_contiguous:
            h.update(memoryview(a.ravel().view(np.uint8)))
        else:
            h.update(a.tobytes())

    feed(read.amount_increment)
    feed(read.extracellular_amount_increment)
    if potentials is None:
        h.update(b"\x00")
    else:
        h.update(b"\x01")
        feed(potentials)
    for name in type(control)._fields:
        if name.startswith(("cycle_", "rotor_")):
            feed(getattr(control, name))
    for v in p:
        feed(v)
    return (
        type(read),
        type(control),
        type(p),
        _evaluate,
        rotor.solve_coupled,
        rotor.solve,
        rotor.solve_serial_scalar,
        forms.sign_exact_flux,
        h.digest(),
    )


def _freeze_arrays(obj):
    """Mark freshly owned NumPy arrays read-only so cached host evaluations cannot be mutated."""
    if isinstance(obj, np.ndarray):
        if obj.flags.owndata:
            obj.setflags(write=False)
    elif isinstance(obj, tuple):
        for item in obj:
            _freeze_arrays(item)


def _population_rates(state, potentials, control, p, *, xp):
    from cells.modules import KindRates

    e = _evaluate(state, potentials, control, p, xp=xp)
    if xp is np:
        _freeze_arrays(e)
        _HOST_EVAL_LOCAL.last = (_host_eval_key(state, potentials, control, p), e)
    n, o = p.active.size, p.outside_active.size
    species = state.amount_increment.shape[0]
    moved = p.cycle_row_present & ~p.cycle_row_held
    row_rate = xp.where(moved, entity_sum(p.cycle_nu * e.j[:, None, :], axis=0, xp=xp), 0.0)
    nodes = _flat_scatter(row_rate, p.cycle_row_species, e.row_node, (species, n + o), xp=xp)
    rt = R * p.temperature
    heat = -1e-3 * rt * entity_sum(e.j * e.x, axis=0, xp=xp)
    work = -1e-3 * rt * entity_sum(e.j * e.held_x, axis=0, xp=xp)
    stored = 1e-3 * rt * entity_sum(e.j * p.cycle_moved_standard_RT, axis=0, xp=xp)
    held = p.cycle_row_present & p.cycle_row_held
    supply_rows = xp.where(held, -entity_sum(p.cycle_nu * e.j[:, None, :], axis=0, xp=xp), 0.0)
    cols = xp.broadcast_to(xp.arange(supply_rows.shape[-1])[None, :], supply_rows.shape)
    supply = scatter(supply_rows, xp.zeros((species, supply_rows.shape[-1])), (p.cycle_row_species, cols), xp=xp)
    at_p = moved & ~p.cycle_row_at_n
    outward = xp.where(p.cycle_n_at_b, -1.0, 1.0)[None, :]
    crossing = xp.where(at_p, row_rate * outward, 0.0)
    hosts = xp.broadcast_to(p.cycle_host[None, :], crossing.shape)
    flux = scatter(
        crossing, xp.zeros((species, p.membrane_active.size)), (p.cycle_row_species, hosts), xp=xp
    )
    derivatives = dict(
        cycle_count=e.j.copy() if xp is np else e.j,
        cycle_dissipated_energy_pJ=heat,
        cycle_metabolic_work_pJ=work,
        cycle_supplied_fmol=supply,
    )
    heat_rate, work_rate = heat, work
    if e.turning is not None:  # Static (FR-61, FR-62): the loaded heat and the rotor axis.
        t = e.turning
        # The kinetic heat is -RT J X = -RT J x - RT J w: the free energy drawn less the
        # population's work on its rotor, which the rotor axis books.
        heat = heat - 1e-3 * rt * t.j * t.w
        derivatives["cycle_dissipated_energy_pJ"] = heat
        values = _rotor_values(e, control, p, xp=xp)
        zero = xp.zeros(values.omega.shape)
        derivatives |= dict(
            rotor_angle_rad=values.omega,
            rotor_dissipated_energy_pJ=values.drag_heat,
            rotor_external_work_pJ=values.external_work,
            rotor_population_energy_pJ=values.population_work,
            rotor_energy_scale_pJ=zero,  # The two scales are booked at each step's end (book).
            rotor_angle_scale_rad=zero,
        )
        if "rotor_geared_turn_rad" in type(state)._fields:  # Static (FR-85): booked at step end.
            derivatives["rotor_geared_turn_rad"] = zero
        heat_rate = xp.concatenate((heat, values.drag_heat))
        work_rate = xp.concatenate((work, values.external_work))
    return KindRates(
        cell=nodes[:, :n],
        outside=nodes[:, n:],
        derivatives=derivatives,
        heat_pJ_s=heat_rate,
        work_pJ_s=work_rate,
        membrane_flux=flux,
        valid=xp.all(e.valid),
        stored_pJ_s=stored,
    )


def _population_readouts(read, potentials, control, p, *, xp):
    e = None
    if xp is np:
        cached = getattr(_HOST_EVAL_LOCAL, "last", None)
        if cached is not None and cached[0] == _host_eval_key(read, potentials, control, p):
            e = cached[1]
            _HOST_EVAL_LOCAL.last = None
    if e is None:
        e = _evaluate(read, potentials, control, p, xp=xp)
    rt = R * p.temperature
    modes = p.cycle_mode_present & e.active[None, :]  # An absent population reads zero (Q2).
    out = (
        xp.where(modes, e.j, 0.0),
        xp.where(modes, rt * e.x, 0.0),
        xp.where(modes, rt * e.held_x, 0.0),
    )
    if "cycle_pmf_species" in type(p)._fields:  # Static: a population asks (K4).
        out += _proton_readouts(read, potentials, e, p, xp=xp)
    if "cycle_current_present" in type(p)._fields:  # Static: a population asks (FR-34).
        out += (xp.where(p.cycle_current_present, _charge_current(e, p, xp=xp), 0.0),)
    if e.turning is not None:  # Static (FR-61, FR-62): each rotor's speed and its torque.
        values = _rotor_values(e, control, p, xp=xp)
        out += (values.omega, values.torque)
    return out


def _charge_current(e, p, *, xp):
    """FR-34: [P] each population's electric current through its host, in A, outward-positive:
    positive charge moving from the host's end a to its end b (a patch's cell to its outside
    node), the convention of the routes' passive_current_A and of @3's membrane_current_A. It is e
    times the charge the population's modes move from N to P per second, sum_m q_m J_m, turned
    where N is end b; 0 where the population is absent (Q2)."""
    toward_p = CHARGE_PER_FMOL * entity_sum(p.cycle_charge_moved * e.j, axis=0, xp=xp)
    return xp.where(e.active, xp.where(p.cycle_n_at_b, -toward_p, toward_p), 0.0)


def clamped_rates(read, control, p, voltages_V, *, xp=np):
    """FR-34, current at a declared voltage, on the population axis: each population's signed
    cycles per mode [M, P] (fmol/s, its counts' N-to-P orientation) and its current [P] (A,
    outward-positive, as _charge_current) at the host voltages phi_a - phi_b given [P] (V; a
    scalar applies to every population), at a state's stage read and controls: the step's own
    evaluation with the voltage clamped. Pure: it records nothing."""
    if MARK not in type(p)._fields:
        raise ValueError("clamped_rates evaluates the population axis's layout only")
    voltage = xp.broadcast_to(xp.asarray(voltages_V, dtype=float), p.cycle_host.shape)
    e = _evaluate(read, None, control, p, xp=xp, voltage_ab=voltage)
    modes = p.cycle_mode_present & e.active[None, :]
    return xp.where(modes, e.j, 0.0), _charge_current(e, p, xp=xp)


def _proton_readouts(read, potentials, e, p, *, xp):
    """K4: [P] each asking population's delta psi = phi_P - phi_N and its proton-motive force
    delta p = delta psi + (RT/F) ln(h_P / h_N) (V), h the free concentration of its proton row at
    each end: the stage read's, which its rows' x reads too, so a mode moving n protons from N to P
    alone has x = n F delta p / RT. Zero where a population does not ask or is absent (Q2); without
    potentials (a bare call) delta psi is 0, as x's psi is."""
    from cells.modules import host_table, node_concentrations

    table = host_table(p, xp=xp)
    host = p.cycle_host
    a_node, b_node = table.end_a[host], table.end_b[host]
    n_node = xp.where(p.cycle_n_at_b, b_node, a_node)
    p_node = xp.where(p.cycle_n_at_b, a_node, b_node)
    conc = node_concentrations(read, p, xp=xp)
    h_n, h_p = conc[p.cycle_pmf_species, n_node], conc[p.cycle_pmf_species, p_node]
    asks = e.active & p.cycle_pmf_present
    # Positive at every valid state (@3's domain holds each active node's amounts positive).
    ok = asks & xp.isfinite(h_n) & (h_n > 0) & xp.isfinite(h_p) & (h_p > 0)
    ln_ratio = xp.log(xp.where(ok, h_p, 1.0)) - xp.log(xp.where(ok, h_n, 1.0))
    if potentials is None:
        v_pn = xp.zeros(host.shape)
    else:
        v_pn = potentials[p_node] - potentials[n_node]
    delta_p = v_pn + (R * p.temperature / F) * ln_ratio
    return xp.where(asks, v_pn, 0.0), xp.where(asks, delta_p, 0.0)


def _conductance(e, p, *, xp):
    """[P] each population's |dI/dV| (S), I its current a to b and V = phi_a - phi_b."""
    rt = R * p.temperature
    total = entity_sum(p.cycle_charge_moved * e.d_j_d_psi, axis=0, xp=xp)
    if e.turning is not None and e.turning.cross_d_psi is not None:  # Static (FR-78).
        q_t = _take(p.cycle_charge_moved, p.cycle_turning_mode, xp=xp)
        return CHARGE_PER_FMOL * (F / rt) * (xp.abs(total) + xp.abs(q_t) * e.turning.cross_d_psi)
    return CHARGE_PER_FMOL * (F / rt) * xp.abs(total)


def _population_stage_term(read, potentials, control, p, *, xp):
    """[cells, then outside nodes] each population's conductance at both ends of its host. Called
    bare (no potentials), at zero voltage and at each mode's static head, x = 0: dJ/dpsi = q J+.
    A charged monomial population (K6) has no voltage-free bound there, since its S reads psi, so
    the bare term fails closed for it: +inf (FR-15 P2's ruling for a potential-free path)."""
    from cells.modules import host_node_conductance

    e = _evaluate(read, potentials, control, p, xp=xp)
    if potentials is None:  # Each factored or diagram mode at its static head, x = 0.
        flow = p.cycle_form[None, :] == FORM_CODES["net_flow"]
        at_head = p.cycle_charge_moved * xp.where(flow, 0.0, e.j_plus)
        e = e._replace(d_j_d_psi=xp.where(flow, e.d_j_d_psi, at_head))
    slope = xp.where(e.active, _conductance(e, p, xp=xp), 0.0)
    if potentials is None and _mono(p):  # Static (K6).
        charged = xp.any(p.cycle_mode_present & (p.cycle_charge_moved != 0), axis=0)
        bare = (p.cycle_form == FORM_CODES["monomial"]) & charged & e.active
        slope = xp.where(bare, xp.inf, slope)
    if potentials is None and _serial(p):  # Static (FR-78): serial_loaded reads psi.
        charged = xp.any(p.cycle_mode_present & (p.cycle_charge_moved != 0), axis=0)
        bare = (p.cycle_form == FORM_CODES["serial_loaded"]) & charged & e.active
        slope = xp.where(bare, xp.inf, slope)
    return host_node_conductance(slope, p.cycle_host, p, xp=xp)


def material_term(read, potentials, control, p, *, xp):
    """[cells, then outside nodes] the kind's material slope (1/s; D4): per node, the largest over
    the bounded rows there of their sum over the populations. A population whose law declares a
    material term gives its own rate, sum over its modes and its moved rows at both ends of |nu
    dJ/dn|, to every row it moves (module docstring). Any other gives each neutral row it moves the
    row's own slope, sum over modes of |nu dJ/dn| (statement 1, §2: an upper bound of it even where
    modes add), and where a mode changes a charged species at one end only (K3b) those rows too: a
    redox pool or a fuel row turns over without a crossing charge, so the charge rule does not bound
    it. Where a general closure holds such a row, its slope runs through the closure's derivative.
    Version 1's entry has none."""
    slope, row_node = _material_slopes(read, potentials, control, p, xp=xp)
    n, o = p.active.size, p.outside_active.size
    species = read.amount_increment.shape[0]
    nodes = _flat_scatter(slope, p.cycle_row_species, row_node, (species, n + o), xp=xp)
    return xp.max(nodes, axis=0)


def _material_slopes(read, potentials, control, p, *, xp):
    """material_term's [K, P] slope of each row (1/s) and the rows' nodes [K, P]."""
    e = _evaluate(read, potentials, control, p, xp=xp)
    volume = xp.concatenate((xp.where(p.active, p.volume, 1.0), xp.where(p.outside_active, p.extracellular_volume, 1.0)))
    amount = e.c * volume[e.row_node]  # [K, P] fmol
    neutral = p.cycle_row_present & ~p.cycle_row_held & ~p.cycle_row_charged
    ends = END_CHEMISTRY_FIELDS[0] in type(p)._fields  # Static (K3b): only where declared.
    if ends:
        neutral = neutral | p.cycle_row_end_chemistry
    own = MATERIAL_FIELDS[0] in type(p)._fields  # Static: only where a law declares the term.
    bounded = through = neutral
    moved = bath = None
    if own:  # Every row such a population moves, but at a held bath, whose rows do not relax.
        moved = p.cycle_row_present & ~p.cycle_row_held & xp.any(p.cycle_nu != 0, axis=0)
        bath = xp.concatenate((xp.zeros(p.active.size, dtype=bool), p.reservoir))[e.row_node]
        moved = moved & ~bath & p.cycle_material[None, :]
        bounded = neutral | moved
        through = bounded if ends else moved  # Any other population's rows stay as they were.
    per_row = entity_sum(xp.abs(p.cycle_nu * e.d_j_d_ln_c), axis=0, xp=xp)  # [K, P] fmol/s per ln c
    slope = xp.where(bounded & (amount > 0), per_row / xp.where(amount > 0, amount, 1.0), 0.0)
    sensitivity = None
    if ends or own:
        from cells.modules import free_log_sensitivity

        sensitivity = free_log_sensitivity(read, p, xp=xp)
        if sensitivity is not None:  # Static: a general closure is declared (K3b).
            held_slope, on_closure = _closure_slopes(e, sensitivity, p, xp=xp)
            slope = xp.where(through & on_closure, held_slope, slope)
    if potentials is None and _mono(p):  # Static (K6): S reads psi, so no bound without it.
        bare = (p.cycle_form == FORM_CODES["monomial"])[None, :] & bounded & e.active[None, :]
        slope = xp.where(bare, xp.inf, slope)
    if potentials is None and _serial(p):  # Static (FR-78): serial_loaded reads psi.
        bare = (p.cycle_form == FORM_CODES["serial_loaded"])[None, :] & bounded & e.active[None, :]
        slope = xp.where(bare, xp.inf, slope)
    cross_p = None
    if e.turning is not None and e.turning.coupled_material is not None:  # Static (FR-78).
        if bath is None:
            bath = xp.concatenate((xp.zeros(p.active.size, dtype=bool), p.reservoir))[e.row_node]
        cross_p = _coupled_cross_material(e, amount, bath, bounded, sensitivity, p, xp=xp)
        nu_t = xp.abs(_take(p.cycle_nu, p.cycle_turning_mode, xp=xp))
        if not own:
            slope = slope + xp.where(bounded & ~bath, nu_t * cross_p[None, :], 0.0)
        else:
            slope = slope + xp.where(
                (~p.cycle_material[None, :]) & bounded & ~bath, nu_t * cross_p[None, :], 0.0
            )
    if own:  # The population's own rate (1/s), on every row it moves.
        rate = entity_sum(xp.where(moved, slope, 0.0), axis=0, xp=xp)
        if cross_p is not None:  # Static (FR-78): unmatched coupled cross-species/cross-patch rate.
            nu_t = xp.abs(_take(p.cycle_nu, p.cycle_turning_mode, xp=xp))
            max_nu = xp.max(xp.where(moved, nu_t, 0.0), axis=0)
            rate = rate + max_nu * cross_p
        slope = xp.where(p.cycle_material[None, :], xp.where(moved, rate[None, :], 0.0), slope)
    return slope, e.row_node


def _coupled_cross_material(e, amount, bath, bounded, sensitivity, p, *, xp):
    """FR-78: [P] Gershgorin bound on coupled motor material sensitivity from partner rotors'
    unmatched moved non-bath rows (cross-species and cross-patch coupling), in 1/s per unit |nu|.
    Vanishes identically when all coupled rotors move the same species on the same nodes."""
    op_a, b_lnc_p, turned_run_w, scale_w = e.turning.coupled_material
    u_active = bounded & ~bath & xp.any(p.cycle_nu != 0, axis=0)
    u_slope = xp.where(
        u_active & (amount > 0), xp.abs(b_lnc_p) / xp.where(amount > 0, amount, 1.0), 0.0
    )
    if sensitivity is not None:  # Closure-held partner row: route through D = d ln c_free / dn_tot.
        d, held = sensitivity
        species, node, present = p.cycle_row_species, e.row_node, p.cycle_row_present
        on_closure = held[species, node] & present
        cross = xp.abs(d[species[:, None, :], species[None, :, :], node[None, :, :]])
        same = (node[:, None, :] == node[None, :, :]) & present[:, None, :] & present[None, :, :]
        cross = xp.where(same, cross, 0.0)
        u_closure = entity_sum(xp.abs(b_lnc_p)[:, None, :] * cross, axis=0, xp=xp)
        if e.mono_slots is not None:
            d_ln_a, slot_node = e.mono_slots
            d_ln_a_t = _take(d_ln_a, p.cycle_turning_mode, xp=xp)  # [R, P]
            off_row = p.cycle_mono_slot_present & ~p.cycle_mono_slot_is_row
            slot_slopes = xp.abs(e.turning.j[None, :] * d_ln_a_t)
            slot_species = p.cycle_mono_slot_species
            slot_cross = xp.abs(d[slot_species[:, None, :], species[None, :, :], node[None, :, :]])
            at_node = (slot_node[:, None, :] == node[None, :, :]) & off_row[:, None, :]
            u_closure = u_closure + entity_sum(
                slot_slopes[:, None, :] * xp.where(at_node, slot_cross, 0.0), axis=0, xp=xp
            )
        u_slope = xp.where(u_active & on_closure, u_closure, u_slope)
    pop_w = p.rotor_population
    u_w = xp.where(turned_run_w[None, :], scale_w[None, :] * u_slope[:, pop_w], 0.0)  # [K, W]
    sp_w = p.cycle_row_species[:, pop_w]
    nd_w = e.row_node[:, pop_w]
    pr_w = p.cycle_row_present[:, pop_w]
    act_w = u_active[:, pop_w]
    same_pair = (
        (sp_w[:, None, :, None] == sp_w[None, :, None, :])
        & (nd_w[:, None, :, None] == nd_w[None, :, None, :])
        & act_w[:, None, :, None]
        & pr_w[None, :, None, :]
    )  # [K_m, K_n, W_m, W_n]
    on_m = xp.any(same_pair, axis=0)  # [K_n, W_m, W_n]: partner row (k_n, n) already on rotor m
    pair_active = turned_run_w[:, None] & turned_run_w[None, :]
    unmatched = (~on_m) & pair_active[None, :, :]
    cross_w = entity_sum(
        xp.where(unmatched, xp.abs(op_a)[None, :, :] * u_w[:, None, :], 0.0), axis=(0, 2), xp=xp
    ) / scale_w
    return xp.where(e.turning.running, cross_w[p.cycle_rotor_index], 0.0)


def _closure_slopes(e, sensitivity, p, *, xp):
    """K3b: [K, P] each row's slope through a general closure's derivative D (1/fmol; the read's
    ln c_free by the stored totals at one node), sum_m |nu_mk| sum_i |dJ_m/d ln c_i| |D_ik| over the
    population's rows i and, for a monomial form, its free slots that are no row, at row k's node;
    and [K, P] whether the closure holds row k."""
    d, held = sensitivity
    species, node, present = p.cycle_row_species, e.row_node, p.cycle_row_present
    on_closure = held[species, node] & present
    cross = xp.abs(d[species[:, None, :], species[None, :, :], node[None, :, :]])  # [K_i, K_k, P]
    same = (node[:, None, :] == node[None, :, :]) & present[:, None, :] & present[None, :, :]
    cross = xp.where(same, cross, 0.0)
    through = entity_sum(xp.abs(e.d_j_d_ln_c)[:, :, None, :] * cross[None], axis=1, xp=xp)
    if e.mono_slots is not None:  # Static (K6): slots no row holds move with the totals too.
        d_ln_a, slot_node = e.mono_slots
        off_row = p.cycle_mono_slot_present & ~p.cycle_mono_slot_is_row  # [R, P]
        slopes = xp.abs(e.j[:, None, :] * d_ln_a)  # [M, R, P]: dJ/d ln a = J d log S / d ln a
        slot_species = p.cycle_mono_slot_species
        slot_cross = xp.abs(d[slot_species[:, None, :], species[None, :, :], node[None, :, :]])
        at_node = (slot_node[:, None, :] == node[None, :, :]) & off_row[:, None, :]
        slot_cross = xp.where(at_node, slot_cross, 0.0)  # [R, K_k, P]
        through = through + entity_sum(slopes[:, :, None, :] * slot_cross[None], axis=1, xp=xp)
    return entity_sum(xp.abs(p.cycle_nu) * through, axis=0, xp=xp), on_closure


def _population_ledger_terms(state, p, *, xp):
    n, o = p.active.size, p.outside_active.size
    species = state.amount_increment.shape[0]
    from cells.modules import host_table

    table = host_table(p, xp=xp)
    host = p.cycle_host
    n_node = xp.where(p.cycle_n_at_b, table.end_b[host], table.end_a[host])
    p_node = xp.where(p.cycle_n_at_b, table.end_a[host], table.end_b[host])
    row_node = xp.where(p.cycle_row_at_n, n_node[None, :], p_node[None, :])
    moved = p.cycle_row_present & ~p.cycle_row_held
    counted = entity_sum(p.cycle_nu * state.cycle_count[:, None, :], axis=0, xp=xp)
    rows = xp.where(moved, counted, 0.0)
    nodes = _flat_scatter(rows, p.cycle_row_species, row_node, (species, n + o), xp=xp)
    produced, produced_compensation = compensated_axis_pair(nodes, axis=1, xp=xp)
    rt = R * p.temperature
    stored = 1e-3 * rt * entity_sum(state.cycle_count * p.cycle_moved_standard_RT, axis=0, xp=xp)
    terms = dict(
        cell=nodes[:, :n],
        outside=nodes[:, n:],
        produced=produced,
        produced_compensation=produced_compensation,
        heat_pJ=state.cycle_dissipated_energy_pJ,
        work_pJ=state.cycle_metabolic_work_pJ,
        stored_pJ=stored,
    )
    if ROTOR_LAYOUT_FIELDS[0] in type(p)._fields:  # Static (FR-61, FR-62, FR-78): the rotor axis.
        terms["heat_pJ"] = xp.concatenate((terms["heat_pJ"], state.rotor_dissipated_energy_pJ))
        terms["work_pJ"] = xp.concatenate((terms["work_pJ"], state.rotor_external_work_pJ))
        raw_energy = (
            state.rotor_population_energy_pJ
            + state.rotor_external_work_pJ
            - state.rotor_dissipated_energy_pJ
        )
        terms["rotor_energy"] = (
            p.rotor_group_matrix.T @ raw_energy if _coupled_rotors(p) else raw_energy
        )
        if "rotor_geared_turn_rad" in type(state)._fields:  # Static (FR-85): geared turn ledger.
            terms["rotor_turns"] = xp.where(
                p.rotor_turned, state.rotor_angle_rad - state.rotor_geared_turn_rad, 0.0
            )
        else:
            angle, cycles = _turned_cycles(state, p, xp=xp)
            terms["rotor_turns"] = xp.where(
                p.rotor_turned, state.rotor_angle_rad - angle * cycles, 0.0
            )
    return terms


def _turned_cycles(state, p, *, xp):
    """([W], [W]): each turned rotor's angle per fmol of its population's cycles, Θ N_PER_FMOL /
    N_r, and those booked net cycles (its turning mode's cycle_count, fmol); 0 for a free rotor."""
    if not p.cycle_turns.shape[0]:  # Static: no population, so every rotor is free.
        zero = xp.zeros(p.rotor_count.shape)
        return zero, zero
    pop = p.rotor_population
    cycles = _take(state.cycle_count, p.cycle_turning_mode, xp=xp)[pop]
    angle = p.cycle_step_angle[pop] * p.cycle_rotor_scale[pop]
    return xp.where(p.rotor_turned, angle, 0.0), xp.where(p.rotor_turned, cycles, 0.0)


def _turned_turnover(state, p, *, xp):
    """[W] each turned rotor's population's cumulative one-way turnover on its turning mode,
    forward plus backward (fmol of cycles; FR-50's records, which a turning population keeps); 0
    for a free rotor."""
    if not p.cycle_turns.shape[0] or "cycle_forward_fmol" not in type(state)._fields:  # Static:
        return xp.zeros(p.rotor_count.shape)  # no population, or none keeps records (none turns).
    pop, mode = p.rotor_population, p.cycle_turning_mode
    total = _take(state.cycle_forward_fmol, mode, xp=xp) + _take(state.cycle_backward_fmol, mode, xp=xp)
    return xp.where(p.rotor_turned, total[pop], 0.0)


def ledgers(declaration):
    """The rotor axis's two ledgers (FR-61, FR-62; CORE_SEAMS §7.3's hook), only where a declaration
    has rotors: rotor_energy, the population's and the external agent's works less the drag heat
    (pJ), and rotor_turns, each turned rotor's angle less Θ N_PER_FMOL / N_r times its turning
    mode's booked net cycles (rad)."""
    return ROTOR_LEDGERS if isinstance(declaration, RotorDeclaration) else ()


def ledger_bounds(row, p, tol, steps, *, xp):
    """The two ledgers' bounds at a checked row (the module docstring's rotor axis): rounding,
    2.5 eps k M with M each ledger's running sum of its terms' absolute increments (booked at each
    step's end), plus the solve's share, the rotor module's SOLVE_SHARE times each turned rotor's
    one-way turnover, in rad for rotor_turns and, with |w| at most LOAD_BOUND, in pJ for
    rotor_energy."""
    del tol
    rounding = 2.5 * float(np.finfo(np.float64).eps) * steps
    turnover = _turned_turnover(row, p, xp=xp)
    energy_turnover = p.rotor_group_matrix.T @ turnover if _coupled_rotors(p) else turnover
    angle, _ = _turned_cycles(row, p, xp=xp)
    rt = R * p.temperature
    energy = rounding * row.rotor_energy_scale_pJ + (
        1e-3 * rt * rotor.LOAD_BOUND * rotor.SOLVE_SHARE * energy_turnover
    )
    turns = rounding * row.rotor_angle_scale_rad + angle * rotor.SOLVE_SHARE * turnover
    return energy, turns


def book(applied, start, end, control, p, dt, *, xp):
    """The two ledgers' running scales at each step's end (the kind contract's book hook): each adds
    its terms' absolute increments over the step, so a signed work that cancels cannot shrink the
    bound. When shaft direction is scheduled (FR-85), also accumulates the exact geared cycle turn
    integral over the step at the step-start held direction."""
    increment = (
        xp.abs(end.rotor_population_energy_pJ - start.rotor_population_energy_pJ)
        + xp.abs(end.rotor_external_work_pJ - start.rotor_external_work_pJ)
        + xp.abs(end.rotor_dissipated_energy_pJ - start.rotor_dissipated_energy_pJ)
    )
    if _coupled_rotors(p):  # Static (FR-78): aggregate group energy scale on representative.
        increment = p.rotor_group_matrix.T @ increment
    angle, cycles_end = _turned_cycles(end, p, xp=xp)
    if "rotor_geared_turn_rad" in type(start)._fields:  # Static (FR-85).
        if p.cycle_turns.shape[0]:
            step_cycles = (
                dt * _take(applied("cycle_count"), p.cycle_turning_mode, xp=xp)[p.rotor_population]
            )
            geared_inc = xp.where(p.rotor_turned, control.rotor_direction * angle * step_cycles, 0.0)
        else:
            geared_inc = xp.zeros(p.rotor_count.shape)
        turned = xp.abs(end.rotor_angle_rad - start.rotor_angle_rad) + xp.abs(geared_inc)
        return dict(
            rotor_energy_scale_pJ=start.rotor_energy_scale_pJ + increment,
            rotor_angle_scale_rad=start.rotor_angle_scale_rad + turned,
            rotor_geared_turn_rad=start.rotor_geared_turn_rad + geared_inc,
        ), True
    _, cycles_start = _turned_cycles(start, p, xp=xp)
    turned = xp.abs(end.rotor_angle_rad - start.rotor_angle_rad) + angle * xp.abs(cycles_end - cycles_start)
    return dict(
        rotor_energy_scale_pJ=start.rotor_energy_scale_pJ + increment,
        rotor_angle_scale_rad=start.rotor_angle_scale_rad + turned,
    ), True


def control_domain(control, p, *, xp):
    """The kind's controls' domain where rotors are declared (the kind contract's control_domain, in
    place of the [0, 1] rule for all of them): each availability in [0, 1], each torque finite,
    each lock 0 or 1, and any opt-in FR-85 direction/drag/SPD-resistance controls valid."""
    a = control.cycle_availability
    lock = control.rotor_lock
    valid = (
        xp.all(xp.isfinite(a) & (a >= 0) & (a <= 1))
        & xp.all(xp.isfinite(control.rotor_torque_pN_nm))
        & xp.all((lock == 0) | (lock == 1))
    )
    if "rotor_direction" in type(control)._fields:  # Static (FR-85).
        direction = control.rotor_direction
        valid = (
            valid
            & xp.all((direction == 1.0) | (direction == -1.0))
            & xp.all(xp.where(p.rotor_turned, True, direction == 1.0))
        )
    if "rotor_drag_gamma" in type(control)._fields:  # Static (FR-85).
        gamma = control.rotor_drag_gamma
        valid = valid & xp.all(
            xp.isfinite(gamma) & xp.where(p.rotor_turned, gamma >= 0.0, gamma > 0.0)
        )
    if "rotor_resistance_matrix_ctrl" in type(control)._fields:  # Static (FR-85).
        r_mat = control.rotor_resistance_matrix_ctrl
        chol_t = control.rotor_resistance_chol_ctrl
        diag_r = xp.diag(r_mat)
        diag_c = xp.diag(chol_t)
        same_group = (p.rotor_group_matrix @ p.rotor_group_matrix.T) > 0.5
        valid = (
            valid
            & xp.all(xp.isfinite(r_mat))
            & xp.all(xp.isfinite(chol_t))
            & xp.all(xp.where(same_group, True, r_mat == 0.0))
            & xp.all(xp.where(same_group, True, chol_t == 0.0))
            & xp.all(xp.abs(r_mat - r_mat.T) <= 1e-12 * xp.maximum(1.0, xp.abs(r_mat)))
            & xp.all(xp.tril(chol_t, k=-1) == 0.0)
            & xp.all(
                xp.abs(chol_t.T @ chol_t - r_mat) <= 1e-10 * xp.maximum(1.0, xp.abs(r_mat))
            )
            & xp.all(xp.where(p.rotor_turned & (diag_r == 0.0), diag_c == 0.0, diag_c > 0.0))
        )
    return valid


def _population_domain(state, p, *, xp):
    """The population axis's own fields: finite, and exact zeros where they do not apply (an
    absent mode's cycles, a population that holds no row's work, a species it does not hold)."""
    valid = xp.all(xp.isfinite(state.cycle_count)) & xp.all(xp.where(p.cycle_mode_present, True, state.cycle_count == 0))
    for name in ("cycle_dissipated_energy_pJ", "cycle_metabolic_work_pJ"):
        valid = valid & xp.all(xp.isfinite(getattr(state, name)))
    holds = xp.any(p.cycle_row_present & p.cycle_row_held, axis=0)
    valid = valid & xp.all(xp.where(holds, True, state.cycle_metabolic_work_pJ == 0))
    record = state.cycle_supplied_fmol
    rows = xp.arange(record.shape[0])[:, None, None]
    held = (rows == p.cycle_row_species[None]) & (p.cycle_row_present & p.cycle_row_held)[None]
    held = xp.any(held, axis=1)  # [S, P]
    valid = valid & xp.all(xp.isfinite(record)) & xp.all(xp.where(held, True, record == 0))
    if ROTOR_LAYOUT_FIELDS[0] in type(p)._fields:  # Static (FR-61, FR-62): the rotor axis's own.
        for name, _ in ROTOR_STATE_AXES:
            valid = valid & xp.all(xp.isfinite(getattr(state, name)))
        if "rotor_geared_turn_rad" in type(state)._fields:  # Static (FR-85).
            valid = (
                valid
                & xp.all(xp.isfinite(state.rotor_geared_turn_rad))
                & xp.all(xp.where(p.rotor_turned, True, state.rotor_geared_turn_rad == 0.0))
            )
    return valid


def _population_bound_rate(spec, declaration):
    """B7's definition-time term on the population axis: as version 1's, for each factored
    population with a charged mode, (F/RT) CHARGE sum_m q_m^2 k S_max_m on its host, by the charge
    rule's rows (_charge_bound); S_max takes a held row's saturation at its declared amount and
    every other factor at 1, availability and e^x at most 1. Each saturation is taken in log space,
    -log(1 + e^(h ln(K/c))), so a steep factor's (K/c)^h never overflows: where it would, the
    population's term is e^(-huge) = 0."""
    m = spec.model
    ids = list(m.species_ids)
    valence = dict(zip(m.species_ids, m.valence, strict=True))
    nodes = {node.id: node for node in (*m.cells, *m.extracellular)}
    slopes = []
    for t in declaration:
        form = cycle_form(t.law)
        if form.kinetics != "factored":
            continue
        roles = dict(t.roles)
        counts, saturation, _ = forms.resolve(form, dict(t.parameters))
        slope = 0.0
        for mm, row_counts in enumerate(counts):
            q = sum(valence[roles[r]] * int(n) for (r, e), n in zip(form.rows, row_counts) if e == "P")
            if not q:
                continue
            log_s = 0.0
            for row, k_mM, hill in saturation[mm]:
                if form.rows[row] in t.held_rows:
                    role, end = form.rows[row]
                    node = nodes[_end_node(t, end)]
                    c = node.initial_amount_fmol[ids.index(roles[role])] / node.volume_pL
                    # In log space, as the rate path (probe) is: (K/c)^h can overflow a float.
                    log_s -= float(np.logaddexp(0.0, hill * (math.log(k_mM) - math.log(c))))
            slope += q * q * F / (R * m.temperature_K) * CHARGE_PER_FMOL * t.capacity_fmol_s * math.exp(log_s)
        if slope:
            slopes.append((t.host, slope))
    return _charge_bound(m, slopes)


# ---------------------------------------------------------------------------- its checks


class CycleCheck(NamedTuple):
    """One population's mode at parse (statement 1, §4): its charge sum, the charge it moves N to P,
    and, for a diagram's cycle, Wegscheider's record (forms.Wegscheider)."""

    population: str
    mode: str
    charge_sum: int
    charge_moved: int
    wegscheider: object  # forms.Wegscheider, or None
    admitted: bool


def cycle_checks(spec):
    """Every population's modes checked at the engine's potentials (statement 1, §4, §5.1)."""
    declaration = dict(spec.model.kinds)[KIND_ID]
    valence = dict(zip(spec.model.species_ids, spec.model.valence, strict=True))
    out = []
    for t in declaration:
        form = forms.resolved(cycle_form(t.law), dict(t.parameters))  # Its declared rates.
        roles = dict(t.roles)
        counts = _counts(form, dict(t.parameters))
        for mm, ((mode, _), row_counts) in enumerate(zip(form.modes, counts, strict=True)):
            charge = sum(valence[roles[r]] * int(n) for (r, _), n in zip(form.rows, row_counts))
            moved = sum(valence[roles[r]] * int(n) for (r, e), n in zip(form.rows, row_counts) if e == "P")
            record = None
            if form.kinetics == "diagram":
                z = {role: valence[roles[role]] for role in form.role_names}
                mu = {role: _potential(spec, roles[role]) for role in form.role_names}
                record = forms.wegscheider(form, mm, z, mu, _c0(spec) or 1.0)
            ok = charge == 0 and (record is None or record.admitted)
            out.append(CycleCheck(t.id, mode, charge, moved, record, ok))
    return tuple(out)


_GPU_DETERMINISTIC_FLAG = "--xla_gpu_deterministic_ops=true"


def _has_gpu_deterministic_ops_flag(env=None) -> bool:
    """Whether XLA_FLAGS unambiguously sets --xla_gpu_deterministic_ops=true (D335/D482)."""
    raw = (os.environ if env is None else env).get("XLA_FLAGS", "")
    if not isinstance(raw, str) or not raw:
        return False
    try:
        tokens = shlex.split(raw)
    except ValueError:
        return False
    matches = [tok for tok in tokens if "xla_gpu_deterministic_ops" in tok.lower()]
    return bool(matches) and all(tok == _GPU_DETERMINISTIC_FLAG for tok in matches)


def _backend_admits_rotor_extensions(backend) -> bool:
    """Whether `backend` is CPU or deterministic GPU (--xla_gpu_deterministic_ops=true)."""
    if backend == "cpu":
        return True
    return backend == "gpu" and _has_gpu_deterministic_ops_flag()


def _check_population_axis(spec, declaration):
    """The population axis's refusals at the definition: a registry potential for every species a
    mode converts, the form's temperature domain, §5.2's boundary for moved fuel (with its one
    exception, a law in base forms at a node where a general binding closure holds the proton
    row: K1, _general_closure_nodes), a law's material term on a row that version 1's proton buffer
    holds, whose derivative is not defined, Wegscheider's condition on every diagram cycle
    (statement 1, §5.1), and every monomial reference resolving under the binding owner's three
    conditions (K6), each naming the population."""
    m = spec.model
    from cells.modules import moved_nodes

    movers = moved_nodes(m)
    kinds = dict(m.kinds)
    closure = kinds.get("cells.kind.rapid_proton_buffer@1")
    proton = getattr(closure, "proton", None)  # The closure's declared proton row, if any; else
    if proton is None:  # the row named H, as in a world with no closure (never skipped).
        proton = "H" if "H" in m.species_ids else None
    held_protons = _general_closure_nodes(m, proton)  # §5.2's one exception, by row (K1).
    buffers = getattr(closure, "buffers", ())  # Version 1's proton buffer's, by node.
    buffered = {(row, node) for node, rows in buffers for row in (proton, *rows)}
    picked = dict(getattr(m, "heat_bookings", ())).get(KIND_ID)
    backend = getattr(getattr(spec, "execution", None), "backend", None)
    admits_backend = _backend_admits_rotor_extensions(backend)
    has_projective = getattr(spec, "projective", None) is not None
    if isinstance(declaration, RotorDeclaration) and declaration.couplings:
        if not admits_backend:
            raise ConfigError(
                "coupled rotors (rotor_couplings) are qualified on the cpu backend only "
                f"(or gpu with XLA_FLAGS including {_GPU_DETERMINISTIC_FLAG})"
            )
        if has_projective:
            raise ConfigError("coupled rotors (rotor_couplings) are refused beside execution.projective")
    if isinstance(declaration, RotorDeclaration) and (
        declaration.scheduled_direction
        or declaration.scheduled_drag
        or declaration.scheduled_resistance
    ):
        if not admits_backend:
            raise ConfigError(
                "scheduled rotor direction, drag, and coupled resistance controls are qualified "
                "on the cpu backend only (or gpu with XLA_FLAGS including "
                f"{_GPU_DETERMINISTIC_FLAG})"
            )
        if has_projective:
            raise ConfigError(
                "scheduled rotor direction, drag, and coupled resistance controls are refused "
                "beside execution.projective"
            )
    if picked == TRAPEZOID_BOOKING and isinstance(declaration, RotorDeclaration):
        solver = getattr(getattr(spec, "execution", None), "solver", None)
        if solver not in ROTOR_TRAPEZOID_SOLVERS:
            raise ConfigError(
                f"{TRAPEZOID_BOOKING} beside a rotor requires ARS(2,2,2) or an "
                f"implicit-conductance solver (not {solver!r}): IMEX Euler's tableau "
                "weight is already non-negative while its one-way turnover records use "
                "start-only weights"
            )
    if picked == TRAPEZOID_BOOKING:  # K2: the booking's contract, a non-negative power per state.
        for t in declaration:
            if cycle_form(t.law).kinetics == "net_flow":
                raise ConfigError(
                    f"transporter {t.id!r}: {TRAPEZOID_BOOKING} books a non-negative power at each "
                    "state, which a net-flow population keeps only within its guard's allowance: "
                    "refused (its heat stays on the tableau's booking)"
                )
    for t in declaration:
        where = f"transporter {t.id!r}"
        form, roles = cycle_form(t.law), dict(t.roles)
        if form.kinetics == "monomial":  # K6: each reference resolves, or the parse refuses.
            monomial_expanded(spec, t, forms.resolved(form, dict(t.parameters)))
        if form.kinetics == "serial_loaded":  # FR-78: CPU or deterministic GPU; fine-engine only.
            if not admits_backend:
                raise ConfigError(
                    f"{where}: {t.law} (serial_loaded kinetics) is qualified on the cpu backend "
                    f"only (or gpu with XLA_FLAGS including {_GPU_DETERMINISTIC_FLAG})"
                )
            if has_projective:
                raise ConfigError(
                    f"{where}: {t.law} (serial_loaded kinetics) is refused beside execution.projective"
                )
        counts = _counts(form, dict(t.parameters))
        stoichiometries = [*counts, *(term.counts for terms in form.flux_terms for term in terms)]
        for row_counts in stoichiometries:
            net = {}
            for (role, _), n in zip(form.rows, row_counts):
                net[roles[role]] = net.get(roles[role], 0) + int(n)
            for species, n in net.items():
                if n and _potential(spec, species) is None:
                    raise ConfigError(
                        f"{where}: {species} declares no standard potential (standard_mu_RT) in the "
                        "species registry; a mode's free energy comes from the registry only"
                    )
        if form.temperature_K is not None:
            low, high = form.temperature_K
            if not low <= m.temperature_K <= high:
                raise ConfigError(f"{where}: {t.law} runs between {low} and {high} K")
        fuel = [row for row in form.rows if row[0] in form.fuel_roles and row not in t.held_rows]
        # K1: the exception holds only for a law whose moves are in base forms (no transformed
        # potential), at a node whose proton row a general closure holds; any other stays refused.
        base = getattr(hosted_laws().get(t.law), "forms", None) == "base"
        for role, end in fuel:
            node = _end_node(t, end)
            excepted = base and node in held_protons
            if proton is not None and movers.get((proton, node)) and not excepted:
                raise ConfigError(
                    f"{where}: its fuel row {roles[role]} moves at {node}, whose proton row {proton} "
                    "is moved in the step: finite fuel at a node with a dynamic proton row is refused "
                    "(§5.2's boundary), unless a general binding closure holds that proton row "
                    "there and the law declares its moves in base forms"
                )
        if _bounds_material(t):
            rotor_proton = (
                isinstance(declaration, RotorDeclaration)
                and form.rotation is not None
                and base
            )
            for species, node in _rows(t, held=False):
                if (species, node) in buffered:
                    if rotor_proton and admits_backend and species == proton:
                        continue
                    raise ConfigError(
                        f"{where}: {t.law} declares a material term and moves {species} at {node}, "
                        "a row that version 1's proton buffer holds: its read has no derivative "
                        "for the term, so nothing would bound the row (a general closure's has)"
                    )
                if (
                    rotor_proton
                    and not admits_backend
                    and species == proton
                    and node in held_protons
                ):
                    raise ConfigError(
                        f"{where}: {t.law} moving buffered proton row {species} at {node} is "
                        "qualified on the cpu backend only (or gpu with XLA_FLAGS including "
                        f"{_GPU_DETERMINISTIC_FLAG})"
                    )
    # One law moves a species by ATP on a patch (D175). Version 2 of the ATP-driven law is the
    # equation of @3's own calcium pump and of version 1's two laws (docs/
    # CALCIUM_STORE_AND_CHANNELS_DESIGN.md §6.3): one of those beside it, for the same species, is
    # refused. Another population of version 2 is not, since it is the same law.
    from cells.laws.pumps.atp_transporter_v2 import DECLARED_ID as version_2

    pumps = [p for p in m.membranes if getattr(p, "calcium_pump", None) is not None]
    beside = {(p.id, p.calcium_pump.role): p.calcium_pump for p in pumps}
    version_1 = [t for t in declaration if t.law in VERSION_1_ROLE]
    beside |= {(t.host, dict(t.roles)[VERSION_1_ROLE[t.law]]): t for t in version_1}
    for t in declaration:
        other = beside.get((t.host, dict(t.roles)["role"])) if t.law == version_2 else None
        if other is not None:
            raise ConfigError(
                f"transporter {t.id!r}: {t.law} moves {dict(t.roles)['role']} on {t.host} beside "
                f"{other.id!r} ({qualified(other.law)}): one law moves a species by ATP on a patch"
            )
    laws = {t.id: t.law for t in declaration}
    for check in cycle_checks(spec):
        if not check.admitted:
            w, law = check.wegscheider, laws[check.population]
            form = cycle_form(law)
            _, signed = form.diagram.cycles[[m for m, _ in form.modes].index(check.mode)]
            edges = ", ".join(e for e, _ in signed)
            raise ConfigError(
                f"transporter {check.population!r} ({law}): mode {check.mode}, its cycle through "
                f"{edges}, fails Wegscheider's condition at the registry's potentials and its "
                f"declared rates (coefficients {w.coefficients}, psi {float(w.psi):.3e} against "
                f"{float(w.psi_band):.3e}, constant {float(w.constant):.3e} against "
                f"{float(w.band):.3e}): refused, never repaired (§16)"
            )


def _general_closure_nodes(model, proton):
    """The nodes where a general binding closure (cells.binding.rapid_binding@1) holds `proton` as its declared
    proton row, among its closure_rows: §5.2's one exception (K1; CORE_SEAMS §3.4), where finite
    fuel may move while protons move, for a population whose law declares its moves in base forms
    (forms "base"; the check's caller asks it). There the closure's read gives free h and each
    binder's free base form, and the species registry admits a mover of its rows only under base
    forms with every ligand written out (check_closure_rows), so no transformed potential is used
    (MITOCHONDRIA_DESIGN §1.3). The population then books its moved rows' standard part, the
    closure its speciation term S_c and @3 the rows' ideal terms, which together are the change in
    the closure's G* (the binding owner, 20 November 2026). Version 1's buffer declares no
    closure_rows and a closure that declares no proton row holds none, so neither admits a node."""
    if proton is None:
        return frozenset()
    return frozenset(
        node
        for _, declaration in getattr(model, "kinds", ())
        if getattr(declaration, "proton", None) == proton
        for species, node in getattr(declaration, "closure_rows", ())
        if species == proton
    )


# ---------------------------------------------------------------------------- the probe (§19 item 1)


class CycleProbe(NamedTuple):
    """The population axis's contents at one state (statement 1, §4), each [.., population]."""

    modes: object  # SimpleNamespace of [M, P] arrays
    edges: object  # SimpleNamespace of [E, P] arrays, or None
    occupancy: object  # [S, P], or None
    rows: object  # SimpleNamespace of [K, P] arrays
    populations: object  # SimpleNamespace of [P] arrays


def probe(read, potentials, control, p, *, xp=np):
    """Every quantity of §19 item 1 at a state, from the run's own evaluation (statement 1, §4),
    in either layout: version 1's gives one mode per patch (its membrane slots) and no diagram."""
    if MARK not in type(p)._fields:
        return _version_1_probe(read, potentials, control, p, xp=xp)
    e = _evaluate(read, potentials, control, p, xp=xp)
    rt = R * p.temperature
    nan = xp.nan
    flow = p.cycle_form[None, :] == FORM_CODES["net_flow"]
    sign = xp.where(p.cycle_n_at_b, -1.0, 1.0)  # dpsi/dV, V = phi_a - phi_b
    d_j_d_v = e.d_j_d_psi * (F / rt) * sign[None, :]
    modes = SimpleNamespace(
        present=p.cycle_mode_present, x=e.x, x_terms=e.x_terms, log_s=xp.where(flow, nan, e.log_s),
        s=xp.where(flow, nan, xp.exp(e.log_s)), j_plus=e.j_plus, j_minus=e.j_minus, j=e.j,
        scale=e.scale, d_j_d_v=d_j_d_v, pi_plus=None, pi_minus=None, share=None, j_minus_diagram=None,
    )  # fmt: skip
    edges = occupancy = None
    if e.diagram is not None:
        d = e.diagram
        is_diagram = p.cycle_form[None, :] == FORM_CODES["diagram"]
        modes.pi_plus = xp.where(is_diagram, xp.exp(d.log_plus), nan)
        modes.pi_minus = xp.where(is_diagram, xp.exp(d.log_minus), nan)
        modes.share = xp.where(is_diagram, xp.exp(d.log_share), nan)
        # ln(k a) as the material path reads it where k a is not a normal number (ln k + ln a under
        # its switch); ln(k a) itself elsewhere, so every ordinary world keeps its bits. A floor at
        # 1e-300 here over-reported a 1e-302 population's turnover a hundredfold (the Lean
        # project's eight-state record, 20 November 2026).
        k, a = p.cycle_capacity_fmol_s, control.cycle_availability
        normal = k * a >= np.finfo(np.float64).tiny
        log_ka = xp.where(
            normal,
            xp.log(xp.where(normal, k * a, 1.0)),
            xp.log(xp.where(e.enabled, k, 1.0)) + xp.log(xp.where(e.enabled, a, 1.0)),
        )
        carriers = xp.exp(log_ka - p.cycle_dg_log_scale)
        carriers = xp.where(e.enabled, carriers, 0.0)  # The solver's switch: off carries nothing.
        modes.j_minus_diagram = xp.where(is_diagram, carriers[None] * xp.exp(d.log_minus + d.log_share), nan)
        n_edges = p.cycle_dg_edge_present.shape[0]
        cols = xp.arange(p.cycle_host.shape[0])
        forward = xp.exp(d.log_rates[:n_edges])
        backward = xp.exp(d.log_rates[n_edges : 2 * n_edges])
        source, target = p.cycle_dg_edge_states[:, 0], p.cycle_dg_edge_states[:, 1]
        p_from = d.occupancy[source, cols[None, :]]
        p_to = d.occupancy[target, cols[None, :]]
        edges = SimpleNamespace(
            present=p.cycle_dg_edge_present, alpha_fwd=forward, alpha_bwd=backward,
            oneway_fwd=p_from * forward, oneway_bwd=p_to * backward,
            net_fmol_s=carriers[None] * (p_from * forward - p_to * backward),
        )  # fmt: skip
        occupancy = d.occupancy
    moved = p.cycle_row_present & ~p.cycle_row_held
    held = p.cycle_row_present & p.cycle_row_held
    change = entity_sum(p.cycle_nu * e.j[:, None, :], axis=0, xp=xp)
    volume = xp.concatenate((xp.where(p.active, p.volume, 1.0), xp.where(p.outside_active, p.extracellular_volume, 1.0)))
    amount = e.c * volume[e.row_node]
    per_mode = p.cycle_nu * e.d_j_d_ln_c / xp.where(amount > 0, amount, 1.0)[None]
    rows = SimpleNamespace(
        species=p.cycle_row_species, at_n=p.cycle_row_at_n, held=p.cycle_row_held,
        present=p.cycle_row_present, rate=xp.where(moved, change, 0.0),
        held_supply=xp.where(held, -change, 0.0),
        self_slope=xp.where(moved, entity_sum(per_mode, axis=0, xp=xp), 0.0),
        max_mode_slope=xp.where(moved, xp.max(xp.abs(per_mode), axis=0), 0.0),
    )  # fmt: skip
    charge = entity_sum(p.cycle_charge_moved * e.j, axis=0, xp=xp) * sign
    heat = -1e-3 * rt * entity_sum(e.j * e.x, axis=0, xp=xp)
    modes.loaded_x = e.x
    if e.turning is not None:  # FR-61, FR-62: a turning mode's heat is -RT J X, X = x + w.
        heat = heat - 1e-3 * rt * e.turning.j * e.turning.w
        modes.loaded_x = xp.where(e.turning.mask, e.turning.loaded[None, :], e.x)
    populations = SimpleNamespace(
        heat_pJ_s=heat,
        work_pJ_s=-1e-3 * rt * entity_sum(e.j * e.held_x, axis=0, xp=xp),
        stored_pJ_s=1e-3 * rt * entity_sum(e.j * p.cycle_moved_standard_RT, axis=0, xp=xp),
        charge_a_to_b_fmol_s=charge, current_a_to_b_pA=1e12 * CHARGE_PER_FMOL * charge,
        conductance_pS=1e12 * _conductance(e, p, xp=xp), guard=e.guard, allowance=e.allowance,
        valid=e.valid,
    )  # fmt: skip
    return CycleProbe(modes, edges, occupancy, rows, populations)


def _version_1_log_s(c_in, fuel, p, *, xp):
    """[membrane] ln S of version 1's two laws, which share its form: the role's saturation at the
    patch's cell and ATP's, at those concentrations (fuel [3, membrane]); padded slots read 1 mM."""
    n, present = p.transporter_stoichiometry, p.transporter_present
    role = xp.log(p.transporter_km_role_mM) - xp.log(xp.where(present, c_in, 1.0))
    atp = xp.log(p.transporter_km_atp_mM) - xp.log(xp.where(present, fuel[0], 1.0))
    return -xp.logaddexp(0.0, n * role) - xp.logaddexp(0.0, atp)


def _version_1_probe(read, potentials, control, p, *, xp):
    """The probe on version 1's layout (one mode per patch, rows role@N, role@P and the fuel at N):
    J, x, heat and work from version 1's own kinetics, J+ = k a S from the law's saturation (both of
    version 1's laws share its form), J- = J+ e^x, and the proton law's conductance from its kernel.
    It reports; it books nothing."""
    rt = R * p.temperature
    if potentials is None:
        potentials = xp.zeros(p.active.size + p.outside_active.size)
    a = control.transporter_availability
    cycles, energy, drive, valid = kinetics(read, potentials, a, p, xp=xp)
    c_in, c_out, fuel = gather(read, p, xp=xp)
    n = p.transporter_stoichiometry
    present = p.transporter_present
    log_s = _version_1_log_s(c_in, fuel, p, xp=xp)
    k = p.transporter_capacity_fmol_s
    on = present & (k > 0) & (a > 0)
    log_plus = xp.log(xp.where(on, k, 1.0)) + xp.log(xp.where(on, a, 1.0)) + log_s
    x = xp.where(present, energy / rt, 0.0)
    j_plus = xp.where(on, xp.exp(log_plus), 0.0)
    j_minus = xp.where(on, xp.exp(log_plus + x), 0.0)
    if p.transporter_proton.shape[-1]:  # Static: the proton law moves one charge per proton.
        q = xp.where(p.transporter_proton, n, 0.0)
    else:
        q = xp.zeros_like(n)
    voltage = patch_voltage(potentials, p, xp=xp)
    ln_c = (xp.log(xp.where(present, c_in, 1.0)), xp.log(xp.where(present, c_out, 1.0)), *(xp.log(xp.where(present, f, 1.0)) for f in fuel))
    x_terms = xp.abs(p.transporter_drive0_J_mol / rt) + n * (xp.abs(ln_c[0]) + xp.abs(ln_c[1]) + 2.0)
    x_terms = x_terms + sum(xp.abs(v) + 1.0 for v in ln_c[2:]) + xp.abs(q * (F / rt) * voltage)
    modes = SimpleNamespace(
        present=present[None], x=x[None], x_terms=x_terms[None], log_s=log_s[None],
        s=xp.exp(log_s)[None], j_plus=j_plus[None], j_minus=j_minus[None], j=cycles[None],
        scale=(j_plus + j_minus)[None], d_j_d_v=(j_minus * q * F / rt)[None], pi_plus=None,
        pi_minus=None, share=None, j_minus_diagram=None,
    )  # fmt: skip
    zero = xp.zeros_like(cycles)
    rows = SimpleNamespace(
        present=xp.broadcast_to(present, (5, present.size)),
        held=xp.stack([xp.zeros_like(present), xp.zeros_like(present), *(p.transporter_held,) * 3]),
        rate=xp.stack([-n * cycles, n * cycles, zero, zero, zero]),
        held_supply=xp.stack([zero, zero, xp.where(p.transporter_held, cycles, 0.0),
                              xp.where(p.transporter_held, -cycles, 0.0),
                              xp.where(p.transporter_held, -cycles, 0.0)]),
    )  # fmt: skip
    if p.transporter_proton.shape[-1]:
        i, qp = proton_law(c_in, c_out, voltage, fuel, p, xp=xp)
        conductance = xp.where(p.transporter_proton, proton.electrogenic_conductance_S(i, qp, a, xp=xp), 0.0)
    else:
        conductance = zero
    guard = cycles * x
    coefficient = 15.0 * x_terms + 14.0 * xp.abs(x)  # K = 5 rows, M = T = 1 (statement 1, §5.2)
    populations = SimpleNamespace(
        heat_pJ_s=-1e-3 * cycles * energy, work_pJ_s=xp.where(p.transporter_held, -1e-3 * cycles * drive, 0.0),
        stored_pJ_s=zero, charge_a_to_b_fmol_s=q * cycles,
        current_a_to_b_pA=1e12 * CHARGE_PER_FMOL * q * cycles, conductance_pS=1e12 * conductance,
        guard=guard, allowance=forms.UNIT_ROUNDOFF * (j_plus + j_minus) * coefficient, valid=valid,
    )  # fmt: skip
    return CycleProbe(modes, None, None, rows, populations)


# ============================================================================ FR-42's labels
# The kinds hook (D303 item 6; docs/NEUTRAL_LABELS_DESIGN.md §11; the contract in
# kind_registry.Kind), in both layouts and traced only where rows are labelled. Every flux-force
# form runs J = J+ (1 - e^x), so a mode's one-way cycle rates are J+ and J- = J+ e^x (Hill's one-way
# cycle fluxes: each completion one way moves its rows' counts that way). A crossing row moves
# |nu| J+ from the end where it is consumed to the end where it is made, and |nu| J- back.


def _version_1_one_way(view, p, *, xp):
    """(J+, J-) [membrane], fmol cycles/s, at one end of a step (a LabelView): J+ = k a S and J- =
    J+ e^x, x = dG_cyc/RT, the form version 1's two laws share (their kernels' J = J+ (1 - e^x), as
    the probe reads it); 0 where no population runs."""
    a = view.control.transporter_availability
    _, energy, _, _ = kinetics(view.read, view.potentials, a, p, xp=xp)
    c_in, _, fuel = gather(view.read, p, xp=xp)
    present, k = p.transporter_present, p.transporter_capacity_fmol_s
    on = present & (k > 0) & (a > 0)
    log_plus = xp.log(xp.where(on, k, 1.0)) + xp.log(xp.where(on, a, 1.0))
    log_plus = log_plus + _version_1_log_s(c_in, fuel, p, xp=xp)
    x = xp.where(present, energy / (R * p.temperature), 0.0)
    return xp.where(on, xp.exp(log_plus), 0.0), xp.where(on, xp.exp(log_plus + x), 0.0)


def _population_one_way(view, p, *, xp):
    """(J+, J-) [mode, population], fmol cycles/s, at one end of a step, from the axis's one
    evaluation; 0 for a net-flow mode, which has no one-way form (label_refusals refuses a
    labelled row one changes), selected before any arithmetic reads its NaN."""
    e = _evaluate(view.read, view.potentials, view.control, p, xp=xp)
    flow = p.cycle_form[None, :] == FORM_CODES["net_flow"]
    return xp.where(flow, 0.0, e.j_plus), xp.where(flow, 0.0, e.j_minus)


def _population_ends(p, *, xp):
    """(N node, P node) [population] on the combined node axis (cells, then outside nodes)."""
    from cells.modules import host_table

    table = host_table(p, xp=xp)
    a_node, b_node = table.end_a[p.cycle_host], table.end_b[p.cycle_host]
    return xp.where(p.cycle_n_at_b, b_node, a_node), xp.where(p.cycle_n_at_b, a_node, b_node)


def _closed_cycles(start, end, p, dt, *, weight=None, xp):
    """(forward, backward) cycles over one step, fmol of cycles, each >= 0: the trapezoid of J+ and
    J- at the step's two ends (under the Euler IMEX, `weight` times the start's), closed to the
    booked net (transporter_cycles or cycle_count, end less start) by the shared rule (FR-42,
    FR-50; numerics/one_way_split.close_one_way, D453): [membrane] in version 1, [mode,
    population] on the axis. label_transfers and label_cycles both read it."""
    axis = MARK in type(p)._fields  # Static: the population axis's layout.
    one_way = _population_one_way if axis else _version_1_one_way
    at_start = one_way(start, p, xp=xp)
    at_end = one_way(end, p, xp=xp) if weight is None else None
    forward, backward = step_one_way_amounts(at_start, at_end, dt, weight=weight)
    booked = "cycle_count" if axis else "transporter_cycles"
    net = getattr(end.state, booked) - getattr(start.state, booked)
    split = close_one_way(forward, backward, net, xp=xp)  # The shared rule (FR-42, FR-50).
    return split.forward, split.backward


def label_transfers(start, end, p, dt, rows, *, weight=None, xp, conversions=False):
    """FR-42's kinds hook (D303 item 6): the labelled rows' one-way amounts over one step, fmol,
    each >= 0, ends on the combined node axis. Each mode's forward and backward cycles are the
    trapezoid of its J+ and J- at the step's two ends (under the Euler IMEX, `weight` times the
    start's), closed to its booked net (transporter_cycles or cycle_count, end less start) by the
    shared rule (_closed_cycles); a row's amounts are its |nu| times them, summed over the modes.
    - Version 1: (the role [m, membrane], from the patch's cell to its outside node) for forward
      cycles, n per cycle, and back for backward ones.
    - The population axis: (N to P [m, population]) and (P to N): a row consumed at N per forward
      cycle (nu at N < 0) moves its forward cycles N to P and its backward ones P to N; a row made
      at N moves the other way. label_refusals admits only rows that cross so, with equal and
      opposite counts at the two ends, by a flux-force form, on moved rows.
    conversions (FR-58's option (b), static, only where the owner also asks for label_cycles):
    a mode's change of a row at one end is a conversion, label_cycles', not a crossing, so only
    rows a mode changes at both ends are reported here."""
    axis = MARK in type(p)._fields  # Static: the population axis's layout.
    forward, backward = _closed_cycles(start, end, p, dt, weight=weight, xp=xp)
    idx = xp.asarray(rows)
    if not axis:
        role = (p.transporter_role[None, :] == idx[:, None]) & p.transporter_present[None, :]
        n = p.transporter_stoichiometry[None, :]
        cell, outside = p.membrane_cell, p.active.size + p.membrane_outside
        return (
            (xp.where(role, n * forward[None, :], 0.0), cell, outside),
            (xp.where(role, n * backward[None, :], 0.0), outside, cell),
        )
    at_n = (p.cycle_row_species[None] == idx[:, None, None]) & p.cycle_row_at_n[None]
    at_n = at_n & (p.cycle_row_present & ~p.cycle_row_held)[None]  # [m, K, P]: moved, at N.
    nu = entity_sum(xp.where(at_n[:, None], p.cycle_nu[None], 0.0), axis=2, xp=xp)  # [m, M, P]
    if conversions:  # FR-58's option (b) (static): a row changed at N alone is converted there.
        at_p = (p.cycle_row_species[None] == idx[:, None, None]) & ~p.cycle_row_at_n[None]
        at_p = at_p & (p.cycle_row_present & ~p.cycle_row_held)[None]
        nu_p = entity_sum(xp.where(at_p[:, None], p.cycle_nu[None], 0.0), axis=2, xp=xp)
        nu = xp.where(nu_p != 0, nu, 0.0)
    leaves, enters = xp.maximum(-nu, 0.0), xp.maximum(nu, 0.0)  # N's per forward cycle.
    to_p = entity_sum(leaves * forward[None] + enters * backward[None], axis=1, xp=xp)
    to_n = entity_sum(enters * forward[None] + leaves * backward[None], axis=1, xp=xp)
    n_node, p_node = _population_ends(p, xp=xp)
    return ((to_p, n_node, p_node), (to_n, p_node, n_node))


def label_cycles(start, end, p, dt, *, weight=None, xp):
    """FR-58's option (b) (kind_registry.Kind): every population's forward and backward cycles
    over one step, CycleConversions [mode, population], the same ends, weight and closing rule as
    label_transfers (_closed_cycles). Only the population axis carries a complete-cycle group:
    label_refusals refuses one in version 1's layout, so version 1 never asks."""
    if MARK not in type(p)._fields:  # Static: version 1's layout is refused at the definition.
        raise ValueError(f"{KIND_ID}: label_cycles runs on the population axis only")
    return CycleConversions(*_closed_cycles(start, end, p, dt, weight=weight, xp=xp))


def label_conversions(declaration):
    """FR-58's option (b) (kind_registry.Kind), host side: ((population, mode, (m, j), ((species,
    end, node, count), ...)), ...), each population's modes that change a row at one end only,
    (m, j) the mode's place in label_cycles' [mode, population], node the end's node ID (the host
    patch's, resolved at the parse), with the row's change per forward cycle, in declared order.
    A row changed at both ends by equal and opposite counts crosses (label_transfers'), and one
    changed unequally at both is refused when labelled (label_refusals); neither is listed.
    Version 1's layout lists none."""
    if not isinstance(declaration, PopulationAxis):
        return ()
    out = []
    for j, t in enumerate(declaration):
        form, roles = cycle_form(t.law), dict(t.roles)
        counts = _counts(form, dict(t.parameters))  # [mode, row]
        node = {"N": t.inside if t.n_end == "a" else t.outside}
        node["P"] = t.outside if t.n_end == "a" else t.inside
        for m, (mode, _) in enumerate(form.modes):
            ends = {}
            for k, (role, end) in enumerate(form.rows):
                if counts[m, k]:
                    ends.setdefault(roles[role], {"N": 0.0, "P": 0.0})[end] += float(counts[m, k])
            changes = tuple(
                (name, end, node[end], at[end])
                for name, at in ends.items()
                for end in ("N", "P")
                if at[end] and not at["N" if end == "P" else "P"]
            )
            if changes:
                out.append((t.id, mode, (m, j), changes))
    return tuple(out)


def record_fluxes(view, p, *, xp):
    """FR-50's hook (the contract in kind_registry.Kind): each recording population's one-way cycle
    rates (J+, J-) at one end of a step, fmol of cycles per s, each >= 0, from the labels' kernels:
    {transporter_cycles: [membrane]} in version 1, {cycle_count: [mode, population]} on the axis;
    0 where a population keeps no records."""
    if MARK in type(p)._fields:  # Static: the population axis's layout.
        forward, backward = _population_one_way(view, p, xp=xp)
        on = p.cycle_one_way[None, :]
        return {"cycle_count": (xp.where(on, forward, 0.0), xp.where(on, backward, 0.0))}
    forward, backward = _version_1_one_way(view, p, xp=xp)
    on = p.transporter_one_way
    return {"transporter_cycles": (xp.where(on, forward, 0.0), xp.where(on, backward, 0.0))}


def record_nets(state, p, *, xp):
    """FR-50's hook: the booked cycles of each recording population at a state (transporter_cycles
    or cycle_count), and 0 where a population keeps no records."""
    if MARK in type(p)._fields:  # Static: the population axis's layout.
        return {"cycle_count": xp.where(p.cycle_one_way[None, :], state.cycle_count, 0.0)}
    return {"transporter_cycles": xp.where(p.transporter_one_way, state.transporter_cycles, 0.0)}


def label_refusals(declaration, species, *, carriers=()):
    """FR-42 (D303 item 6): why the populations cannot carry the labelled species (IDs, in the
    label rows' order), or []. A species a population's law changes, on its moved or held rows
    (moved_rows, held_rows), is carried only where it crosses: changed at its N and P ends by equal
    and opposite counts in every mode, on moved rows, by a flux-force form. Each population is read
    through its general form (version 1's through the one-to-one map, as role_species reads it).
    Refused: a net-flow form (no one-way cycle rates); a species changed at one end only (chemistry
    there); a held row the law changes (held fuel: its maintenance's new material is not
    reported); unequal counts at the two ends. A species a population only reads is not moved.
    carriers (FR-58's option (b)): the names that are only a complete-cycle group's carriers. A
    change at one end is admitted for them on the population axis, where label_cycles reports the
    mode's cycles; every other refusal stands, and version 1's layout, which runs held fuel only,
    refuses them."""
    carriers = set(carriers)
    if isinstance(declaration, PopulationAxis):
        populations = tuple(declaration)
    else:
        populations = tuple(_mapped(t) for t in declaration)
    out = []
    turning = {r.turned_by for r in getattr(declaration, "rotors", ()) if r.turned}
    for t in populations:
        form, roles = cycle_form(t.law), dict(t.roles)
        counts = _counts(form, dict(t.parameters))  # [mode, row]
        if t.id in turning:  # FR-61, FR-62: refused by name in version 1.
            moved = {roles[r] for k, (r, _) in enumerate(form.rows) if np.any(counts[:, k] != 0)}
            out += [
                f"{t.id} turns a rotor and moves the labelled {name}: labels on a row a turning "
                "population moves are refused in version 1"
                for name in species
                if name in moved
            ]
            continue
        for name in species:
            changed = [
                k
                for k, (role, _) in enumerate(form.rows)
                if roles[role] == name and np.any(counts[:, k] != 0)
            ]
            if not changed:
                continue
            if form.kinetics == "net_flow":
                out.append(
                    f"{t.id} runs {t.law}, a net-flow form with no one-way cycle rates, and "
                    f"changes the labelled {name}"
                )
                continue
            held = [form.rows[k][1] for k in changed if tuple(form.rows[k]) in t.held_rows]
            if held:
                out.append(
                    f"{t.id}'s law changes the labelled {name} at its {held[0]} end, a held row "
                    "(its maintenance's new material is not reported)"
                )
                continue
            for m, (mode, _) in enumerate(form.modes):
                ends = {"N": 0.0, "P": 0.0}
                for k in changed:
                    ends[form.rows[k][1]] += float(counts[m, k])
                if ends["N"] == ends["P"] == 0.0:
                    continue
                if ends["N"] == 0.0 or ends["P"] == 0.0:
                    side = "N" if ends["N"] else "P"
                    if name in carriers and isinstance(declaration, PopulationAxis):
                        continue  # FR-58's option (b): label_cycles reports its cycles.
                    if name in carriers:
                        out.append(
                            f"{t.id} changes the group carrier {name} at its {side} end in "
                            "version 1's layout, which runs held fuel only: a complete-cycle group "
                            "needs the population axis"
                        )
                        continue
                    out.append(
                        f"{t.id}'s mode {mode} changes the labelled {name} at its {side} end only "
                        "(chemistry there, not a crossing)"
                    )
                elif ends["N"] + ends["P"] != 0.0:
                    out.append(
                        f"{t.id}'s mode {mode} changes the labelled {name} by {ends['N']:g} at N "
                        f"and {ends['P']:g} at P, unequal counts at the two ends"
                    )
    return out


def view_sets(spec, declaration):
    """The population axis's own sets (D154): one entry per population, with its law, its host, its
    orientation and each mode's per-cycle changes per species and end; none for version 1."""
    if not isinstance(declaration, PopulationAxis):
        return {}
    populations, per_cycle = [], []
    for t in declaration:
        form, roles = cycle_form(t.law), dict(t.roles)
        counts = _counts(form, dict(t.parameters))
        per_cycle.append(
            [
                {
                    "mode": mode,
                    "changes": [
                        {"species": roles[r], "end": e, "per_cycle": int(n)}
                        for (r, e), n in zip(form.rows, row_counts)
                        if n
                    ],
                }
                for (mode, _), row_counts in zip(form.modes, counts, strict=True)
            ]
        )
        populations.append(t)
    modes = max((len(cycle_form(t.law).modes) for t in declaration), default=1)
    roles = {
        "N": "the population's N end, at its host's end a or b (orientation)",
        "P": "its P end, the host's other end",
    }
    if any(t.current_readout for t in declaration):  # FR-34: the current's ends, only then.
        roles |= {
            "inside": "the population's host's end a: its patch's cell",
            "outside": "its host's end b: the patch's outside node",
        }
    return {
        "cycle_population": {
            "id": "cycle_population",
            "ids": [t.id for t in populations],
            "roles": roles,
            "kinds": ["cycle" for _ in populations],
            "laws": [{"law_id": t.law} for t in populations],
            "at": [{"membrane": t.host} for t in populations],
            "orientation": [{"N": t.n_end} for t in populations],
            "per_cycle": per_cycle,
        },
        "cycle_mode": {  # No ends, so no roles: the view's writer refuses an empty roles map.
            "id": "cycle_mode",
            "ids": [f"mode_{k}" for k in range(modes)],
        },
    } | _rotor_view_set(declaration)


def _rotor_view_set(declaration):
    """The rotor axis's view set (FR-61, FR-62): its rotors, each with its patch, count, drag as
    declared and its torque's suppliers; none without rotors."""
    rotors = getattr(declaration, "rotors", ())
    if not rotors:
        return {}
    return {
        ROTOR_AXIS: {
            "id": ROTOR_AXIS,
            "ids": [r.id for r in rotors],
            "roles": {"host": "the membrane patch the rotor sits on"},
            "kinds": ["rotor" for _ in rotors],
            "at": [{"membrane": r.host} for r in rotors],
            "count": [r.count for r in rotors],
            "drag": [{"value": r.drag_value, "per": r.drag_per} for r in rotors],
            "turned_by": [r.turned_by for r in rotors],
            "external_source": [r.external_source for r in rotors],
        }
    }


# The run view's declarations (D154; kind_registry.KindView, the core's 74a75241). A positive cycle
# moves n of the role from the patch's cell to its outside node (ledger_terms: the role's rows
# lose n x cycles at the cell and gain them at the outside node). The fuel record is left
# unoriented on purpose: its rows change at the fuel node, not across the patch.
_CYCLES = MappingProxyType(
    {
        "from": "inside",
        "to": "outside",
        "says": "a positive cycle moves n (the stoichiometry) of the role from the patch's cell to "
        "its outside node; held fuel's maintenance restores its ATP "
        "(transporter_fuel_supplied_fmol)",
    }
)
_MODES = MappingProxyType(
    {
        "from": "N",
        "to": "P",
        "says": "a positive count is a mode's forward cycles, each changing the population's rows by "
        "its per-cycle counts (the population set's per_cycle), from its N end towards its P end; "
        "held rows' maintenance restores them (cycle_supplied_fmol)",
    }
)
# K4's readouts are differences on the population set's roles, P less N.
_POTENTIAL_DIFFERENCE = MappingProxyType(
    {
        "plus": "P",
        "minus": "N",
        "says": "the potential of the population's P end less that of its N end (delta psi = "
        "phi_P - phi_N); 0 where the population names no proton_readout",
    }
)
_OUTWARD_CURRENT = MappingProxyType(
    {
        "from": "inside",
        "to": "outside",
        "says": "outward-positive, in A: positive charge moving from the population's host's end a "
        "(its patch's cell) to its end b, e times the charge its modes move from N to P per "
        "second, turned where N is end b: its share of the patch's membrane_current_A; the rate at "
        "the observed row, 0 where the population does not ask (current_readout false) or is "
        "absent",
        "confirmed": "the kinds owner, from the code (FR-34, 20 November 2026)",
    }
)
_PROTON_MOTIVE_FORCE = MappingProxyType(
    {
        "plus": "P",
        "minus": "N",
        "says": "the proton-motive force, delta psi + (RT/F) ln(h_P / h_N): the electrochemical "
        "potential of the population's proton_readout row at its P end less that at its N end, "
        "per unit charge, h each end's free concentration (the stage read's, as the kinetics read "
        "their rows); a mode that moves n protons from N to P and nothing else has a free energy "
        "of n F times it (cycle_free_energy_J_mol); 0 where the population names no "
        "proton_readout",
    }
)
VIEW = KindView(
    units=MappingProxyType(
        {
            "transporter_cycles": "fmol",
            "transporter_dissipated_energy_pJ": "pJ",
            "transporter_metabolic_work_pJ": "pJ",
            "transporter_fuel_supplied_fmol": "fmol",
            "transporter_cycle_rate_fmol_s": "fmol/s",
            "transporter_cycle_free_energy_J_mol": "J/mol",
            "transporter_chemical_drive_J_mol": "J/mol",
            # The population axis's (each present only where a structure holds it).
            "cycle_count": "fmol",
            "cycle_dissipated_energy_pJ": "pJ",
            "cycle_metabolic_work_pJ": "pJ",
            "cycle_supplied_fmol": "fmol",
            "cycle_rate_fmol_s": "fmol/s",
            "cycle_free_energy_J_mol": "J/mol",
            "cycle_held_drive_J_mol": "J/mol",
            "cycle_membrane_potential_V": "V",
            "cycle_proton_motive_force_V": "V",
            "cycle_current_A": "A",
            # FR-50's records (each only where a population asks).
            "transporter_forward_fmol": "fmol",
            "transporter_backward_fmol": "fmol",
            "transporter_one_way_gap_relative": "1",
            "cycle_forward_fmol": "fmol",
            "cycle_backward_fmol": "fmol",
            "cycle_one_way_gap_relative": "1",
            # The rotor axis's (FR-61, FR-62, FR-85; each only where declared).
            "rotor_angle_rad": "rad",
            "rotor_geared_turn_rad": "rad",
            "rotor_dissipated_energy_pJ": "pJ",
            "rotor_external_work_pJ": "pJ",
            "rotor_population_energy_pJ": "pJ",
            "rotor_energy_scale_pJ": "pJ",
            "rotor_angle_scale_rad": "rad",
            "rotor_speed_rad_s": "rad/s",
            "rotor_population_torque_pN_nm": "pN nm",
        }
    ),
    observation_axes=MappingProxyType(
        {c: ("membrane_slot",) for c in READOUT_COLUMNS}
        | {c: ("cycle_mode", "cycle_population") for c in GENERAL_READOUT_COLUMNS}
        | {c: ("cycle_population",) for c in PROTON_READOUT_COLUMNS}
        | {c: ("cycle_population",) for c in CURRENT_READOUT_COLUMNS}
        | {c: (ROTOR_AXIS,) for c in ROTOR_READOUT_COLUMNS}
    ),
    record_kinds=MappingProxyType(
        {
            "transporter_cycles": "cumulative",
            "transporter_dissipated_energy_pJ": "cumulative",
            "transporter_metabolic_work_pJ": "cumulative",
            "transporter_fuel_supplied_fmol": "cumulative",
            "transporter_cycle_rate_fmol_s": "rate",
            "transporter_cycle_free_energy_J_mol": "level",
            "transporter_chemical_drive_J_mol": "level",
            "cycle_count": "cumulative",
            "cycle_dissipated_energy_pJ": "cumulative",
            "cycle_metabolic_work_pJ": "cumulative",
            "cycle_supplied_fmol": "cumulative",
            "cycle_rate_fmol_s": "rate",
            "cycle_free_energy_J_mol": "level",
            "cycle_held_drive_J_mol": "level",
            "cycle_membrane_potential_V": "level",
            "cycle_proton_motive_force_V": "level",
            "cycle_current_A": "rate",
            "transporter_forward_fmol": "cumulative",
            "transporter_backward_fmol": "cumulative",
            "transporter_one_way_gap_relative": "level",
            "cycle_forward_fmol": "cumulative",
            "cycle_backward_fmol": "cumulative",
            "cycle_one_way_gap_relative": "level",
            "rotor_angle_rad": "cumulative",
            "rotor_geared_turn_rad": "cumulative",
            "rotor_dissipated_energy_pJ": "cumulative",
            "rotor_external_work_pJ": "cumulative",
            "rotor_population_energy_pJ": "cumulative",
            "rotor_energy_scale_pJ": "cumulative",
            "rotor_angle_scale_rad": "cumulative",
            "rotor_speed_rad_s": "rate",
            "rotor_population_torque_pN_nm": "level",
        }
    ),
    orientation=MappingProxyType(
        {
            "transporter_cycles": _CYCLES,
            "transporter_cycle_rate_fmol_s": _CYCLES,
            "cycle_count": _MODES,  # The N-to-P flows (K4): each row's per_cycle times the count.
            "cycle_rate_fmol_s": _MODES,
            "transporter_forward_fmol": MappingProxyType(
                {**_CYCLES, "says": f"{_CYCLES['says']}; the forward cycles alone (FR-50)"}
            ),
            "transporter_backward_fmol": MappingProxyType(
                {**_CYCLES, "says": f"{_CYCLES['says']}; the backward cycles alone, counted "
                 "positive (FR-50)"}
            ),
            "cycle_forward_fmol": MappingProxyType(
                {**_MODES, "says": f"{_MODES['says']}; the forward cycles alone (FR-50)"}
            ),
            "cycle_backward_fmol": MappingProxyType(
                {**_MODES, "says": f"{_MODES['says']}; the backward cycles alone, counted "
                 "positive (FR-50)"}
            ),
            "cycle_membrane_potential_V": _POTENTIAL_DIFFERENCE,
            "cycle_proton_motive_force_V": _PROTON_MOTIVE_FORCE,
            "cycle_current_A": _OUTWARD_CURRENT,
        }
    ),
    record_layers=MappingProxyType(
        dict.fromkeys(
            (
                *(f for f, _ in STATE_AXES),
                *READOUT_COLUMNS,
                *(f for f, _ in GENERAL_STATE_AXES),
                *(f for f, _ in (*V1_ONE_WAY_STATE_AXES, *GENERAL_ONE_WAY_STATE_AXES)),
                *GENERAL_READOUT_COLUMNS,
                *PROTON_READOUT_COLUMNS,
                *CURRENT_READOUT_COLUMNS,
                *(f for f, _ in ROTOR_STATE_AXES),
                *(f for f, _ in ROTOR_DIRECTION_STATE_AXES),
                *ROTOR_READOUT_COLUMNS,
            ),
            "pumps",
        )
    ),
)


# ---------------------------------------------------------------------------- the lifecycle's declarations
# Item 3, B1's kind-side roles (CORE_SEAMS §4.2 and §18's B1 lift; the lead's rulings of 18 and 19
# November 2026): every field of both layouts declares its partition role (F's PartitionRole) and
# its axes, and the population axis names its host. They are read on the host only, so no program
# changes; a kind beside a closer stays refused until the core gates its rates by its host's
# activity (B1's third step). Structural fields fill with the layout's own padding (version 1's
# saturation constants and stoichiometry pad with 1, the population axis's slots and indices with
# 0, which its presence masks keep out of every sum). The law-internal axes (modes, rows, Hill
# factors, bands, a diagram's edge directions, edges and terms, a net-flow law's terms) are
# declared as they are, pending F's internal_axes (the lead's answer of 19 November), which B2's
# own-axis maps honour: they are copied whole at a split and never hosted. Version 1's per-law
# masks have the slot axis, or size 0 where their law is undeclared (the static dispatch).
_STRUCTURAL = {
    "transporter_present": False,
    "transporter_neutral": False,
    "transporter_proton": False,
    "transporter_role": 0,
    "transporter_fuel_rows": 0,
    "transporter_held": False,
    "transporter_stoichiometry": 1.0,
    "transporter_km_role_mM": 1.0,
    "transporter_km_atp_mM": 1.0,
    MARK: 0,
    "cycle_present": False,
    "cycle_n_at_b": False,
    "cycle_form": 0,
    "cycle_row_species": 0,
    "cycle_row_at_n": False,
    "cycle_row_present": False,
    "cycle_row_held": False,
    "cycle_row_charged": False,
    "cycle_nu": 0,
    "cycle_mode_present": False,
    "cycle_sat_row": 0,
    "cycle_sat_present": False,
    "cycle_band_row": 0,
    "cycle_band_present": False,
    **{f"cycle_dg_{n}": 0 for n in ("term_slots", "term_root", "plus_slots", "minus_slots")},
    **{f"cycle_dg_{n}": 0 for n in ("cut_slots", "edge_states")},
    **{f"cycle_dg_{n}": False for n in ("term_present", "cut_present", "edge_present")},
    "cycle_dg_state_present": False,
    "cycle_nf_counts": 0,
    "cycle_nf_present": False,
    "cycle_mono_slot_species": 0,
    "cycle_mono_slot_at_n": False,
    "cycle_mono_slot_present": False,
    "cycle_mono_slot_row": 0,
    "cycle_mono_slot_is_row": False,
    "cycle_mono_term_present": False,
    "cycle_mono_share": 1,
    "cycle_pmf_species": 0,
    "cycle_pmf_present": False,
    "cycle_row_end_chemistry": False,
    "cycle_current_present": False,
    "cycle_material": False,
    "transporter_one_way": False,  # FR-50's masks.
    "cycle_one_way": False,
    # The rotor axis's (FR-61, FR-62): its indices and masks. The rotor axis declares no presence in
    # version 1, so a closer refuses it at the lifecycle's presence step.
    "rotor_host": 0,
    "rotor_present": False,
    "rotor_turned": False,
    "rotor_population": 0,
    "cycle_turns": False,
    "cycle_rotor_index": 0,
    "cycle_turning_mode": 0,
    "cycle_serial_present": False,
    "cycle_serial_inh_row": 0,
    "cycle_serial_inh_present": False,
    "rotor_group_matrix": 0.0,
}
_EXTENSIVE = ("transporter_capacity_fmol_s", "cycle_capacity_fmol_s", "rotor_count")
_PER_ENTITY = (
    *LAYOUT_FIELDS, *CONTROL_FIELDS, *GENERAL_LAYOUT_FIELDS, *MONOMIAL_FIELDS,
    *SERIAL_LOADED_FIELDS, *PROTON_READOUT_FIELDS, *END_CHEMISTRY_FIELDS, *CURRENT_READOUT_FIELDS,
    *GENERAL_CONTROL_FIELDS, *V1_ONE_WAY_FIELDS, *GENERAL_ONE_WAY_FIELDS, *MATERIAL_FIELDS,
    *ROTOR_LAYOUT_FIELDS, *ROTOR_COUPLED_LAYOUT_FIELDS, *ROTOR_CONTROL_FIELDS,
    *ROTOR_DIRECTION_CONTROL_FIELDS, *ROTOR_DRAG_CONTROL_FIELDS, *ROTOR_COUPLED_CONTROL_FIELDS,
)  # fmt: skip
# Each one-way record takes its net record's role (history), as the design note's §2.3 says; version
# 1 refuses records beside a slot changer all the same (pump_composite's structure errors).
_HISTORY = (
    *STATE_AXES, *GENERAL_STATE_AXES, *V1_ONE_WAY_STATE_AXES, *GENERAL_ONE_WAY_STATE_AXES,
    *ROTOR_STATE_AXES, *ROTOR_DIRECTION_STATE_AXES,
)  # fmt: skip
PARTITION_ROLES = MappingProxyType(
    {
        **{name: PartitionRole("history") for name, _ in _HISTORY},
        **{name: PartitionRole("structural", fill) for name, fill in _STRUCTURAL.items()},
        **{name: PartitionRole("extensive") for name in _EXTENSIVE},
        **{
            name: PartitionRole("intensive")
            for name in _PER_ENTITY
            if name not in _STRUCTURAL and name not in _EXTENSIVE
        },
    }
)
POPULATION_AXIS = "cycle_population"
_AXIS = MappingProxyType(  # The population axis's shapes' letters (GENERAL_LAYOUT_FIELDS' notes).
    {
        "P": POPULATION_AXIS,
        "M": "cycle_mode",
        "K": "cycle_row",
        "F": "cycle_saturation",
        "B": "cycle_band",
        "D": "cycle_direction",
        "T": "cycle_term",
        "J": "cycle_term_edge",
        "L": "cycle_mode_edge",
        "C": "cycle_cut",
        "I": "cycle_cut_edge",
        "E": "cycle_edge",
        "X": "cycle_edge_end",
        "S": "cycle_state",
        "U": "cycle_flux_term",
        "R": "cycle_read",  # The monomial form's free slots (K6).
        "Q": "cycle_mono_factor",
        "G": "cycle_mono_term",
        "W": ROTOR_AXIS,  # The rotor axis's entities (FR-61, FR-62), not internal.
        "V": "cycle_rotor_partner",  # Coupled resistance matrix partner axis (FR-78), internal.
    }
)
_SHAPES = {
    MARK: "P", "cycle_present": "P", "cycle_n_at_b": "P", "cycle_capacity_fmol_s": "P", "cycle_form": "P",
    "cycle_row_species": "KP", "cycle_row_at_n": "KP", "cycle_row_present": "KP",
    "cycle_row_held": "KP", "cycle_row_charged": "KP", "cycle_nu": "MKP",
    "cycle_mode_present": "MP", "cycle_standard_RT": "MP", "cycle_charge_moved": "MP",
    "cycle_moved_standard_RT": "MP", "cycle_held_standard_RT": "MP",
    **{f"cycle_sat_{n}": "MFP" for n in ("row", "log_k", "hill", "present")},
    **{f"cycle_band_{n}": "BP" for n in ("row", "center", "width", "present")},
    "cycle_dg_log_k0": "DP", "cycle_dg_orders": "DKP", "cycle_dg_zeta": "DP",
    "cycle_dg_term_slots": "TJP", "cycle_dg_term_root": "TP", "cycle_dg_term_present": "TP",
    "cycle_dg_term_orders": "TKP", "cycle_dg_term_zeta": "TP", "cycle_dg_plus_slots": "MLP",
    "cycle_dg_minus_slots": "MLP", "cycle_dg_plus_orders": "MKP", "cycle_dg_plus_zeta": "MP",
    "cycle_dg_cut_slots": "MCIP", "cycle_dg_cut_present": "MCP", "cycle_dg_cut_orders": "MCKP",
    "cycle_dg_cut_zeta": "MCP", "cycle_dg_edge_states": "EXP", "cycle_dg_edge_present": "EP",
    "cycle_dg_state_present": "SP", "cycle_dg_log_scale": "P", "cycle_dg_ln_standard": "P",
    "cycle_nf_counts": "MUKP",
    **{f"cycle_nf_{n}": "MUP" for n in ("weight", "standard_RT", "charge", "shift", "present")},
    "cycle_availability": "P",
    **{f"cycle_mono_{n}": "RP" for n in ("slot_species", "slot_at_n", "slot_present", "slot_row")},
    "cycle_mono_slot_is_row": "RP", "cycle_mono_log_k": "MP", "cycle_mono_orders": "MRP",
    "cycle_mono_zeta": "MP", "cycle_mono_power": "MQP", "cycle_mono_term_log_k": "MQGP",
    "cycle_mono_term_q": "MQGRP", "cycle_mono_term_eta": "MQGP", "cycle_mono_term_present": "MQGP",
    "cycle_mono_share": "MP", "cycle_mono_ln_standard": "P",
    "cycle_pmf_species": "P", "cycle_pmf_present": "P", "cycle_row_end_chemistry": "KP",
    "cycle_current_present": "P", "cycle_one_way": "P", "cycle_material": "P",
    "rotor_host": "W", "rotor_present": "W", "rotor_count": "W", "rotor_gamma": "W", "rotor_turned": "W",
    "rotor_population": "W", "rotor_torque_pN_nm": "W", "rotor_lock": "W",
    "rotor_direction": "W", "rotor_drag_gamma": "W",
    "cycle_turns": "P", "cycle_rotor_index": "P", "cycle_turning_mode": "P", "cycle_step_angle": "P",
    "cycle_load_share": "P", "cycle_voltage_share": "P", "cycle_rotor_scale": "P",
    "cycle_serial_present": "P", "cycle_serial_energy_kT": "P", "cycle_serial_drive_split": "P",
    "cycle_serial_inh_row": "P", "cycle_serial_inh_present": "P", "cycle_serial_inh_k_mM": "P",
    "rotor_resistance_matrix": "VW", "rotor_resistance_chol": "VW", "rotor_group_matrix": "VW",
    "rotor_resistance_matrix_ctrl": "VW", "rotor_resistance_chol_ctrl": "VW",
}  # fmt: skip
FIELD_AXES = MappingProxyType(
    {
        **{
            name: ("membrane_slot",)
            for name in (*LAYOUT_FIELDS, *CONTROL_FIELDS, *V1_ONE_WAY_FIELDS)
        },
        "transporter_fuel_rows": ("transporter_fuel_role", "membrane_slot"),
        "transporter_c0_mM": (),  # One value: the registry's standard concentration.
        **{name: tuple(_AXIS[c] for c in letters) for name, letters in _SHAPES.items()},
    }
)
AXIS_HOSTS = MappingProxyType(
    {POPULATION_AXIS: AxisHost("patch", MARK), ROTOR_AXIS: AxisHost("patch", "rotor_host")}
)
# The laws' internal axes (F's internal_axes; the lead's Q5 answer): version 1's fuel roles and the
# population axis's own (every _AXIS letter but P), copied whole at a split and never hosted.
INTERNAL_AXES = (
    "transporter_fuel_role",
    *(axis for letter, axis in _AXIS.items() if letter not in ("P", "W")),  # P and W are entities.
)
# Q2's presence (F's presence; CORE_SEAMS §18): each entity axis's masks, every one its rates,
# readouts and stage terms read. Version 1's slots: its population's mask and its two law masks
# (each of size 0 where its law is undeclared). The population axis: each population's presence,
# anded into its host's activity in the one evaluation.
PRESENCE = MappingProxyType(
    {
        "membrane_slot": ("transporter_present", "transporter_neutral", "transporter_proton"),
        POPULATION_AXIS: ("cycle_present",),
        ROTOR_AXIS: ("rotor_present",),  # FR-61, FR-62: anded with its patch's activity.
    }
)


def standard_free_energies(declaration):
    """Seam E's kind hook (the lead's answer of 19 November): each diagram-form population's cycles'
    standard free energies implied by their own constants, as F's FreeEnergyEntry, in declared
    order, for each cycle that converts a species (forms.implied_free_energy): its stoichiometry
    over the species its roles bind, dG°/RT and c0 in mM, and the law and the mode of its form that
    produced it, so the binding owner's check computes its band from that form. The species
    registry's check compares each with its own sum of nu mu°/RT, as Wegscheider's condition did at
    parse. A monomial mode whose k is a CitedConstant (K6) and that converts a species gives its
    cited dG° the same way, in kJ/mol with its pH-7 offset (dG_kJ_mol, dG_basis and dG_RT_offset,
    F's form), at its form's standard state: the value k is built from (cited_dg_RT). Factored and
    net-flow laws have no constants of their own, and version 1's laws are factored: ()."""
    from cells.modules import TEMPERATURE_INDEPENDENT, FreeEnergyEntry

    if not isinstance(declaration, PopulationAxis):
        return ()
    hosted, out = hosted_laws(), []
    for t in declaration:
        form = forms.resolved(hosted[t.law].cycle, dict(t.parameters))  # Its declared rates.
        if form.kinetics == "monomial":
            roles = dict(t.roles)
            counts = _counts(form, dict(t.parameters))
            for (mode, _), rate, row_counts in zip(
                form.modes, form.monomial.rates, counts, strict=True
            ):
                if not isinstance(rate.log_k, forms.CitedConstant):  # A RateConstant: no entry.
                    continue
                net = {}
                for (role, _), n in zip(form.rows, row_counts, strict=True):
                    net[roles[role]] = net.get(roles[role], 0) + int(n)
                stoichiometry = tuple((s, n) for s, n in net.items() if n)
                if stoichiometry:  # A pure transport mode converts nothing: no entry.
                    out.append(
                        FreeEnergyEntry(
                            stoichiometry,
                            c0=form.monomial.standard_state_mM,
                            law_id=t.law,
                            mode=mode,
                            dG_kJ_mol=rate.log_k.dg_kj_mol,
                            dG_basis=TEMPERATURE_INDEPENDENT,
                            dG_RT_offset=cited_offset(rate.log_k),
                        )
                    )
            continue
        if form.kinetics != "diagram":
            continue
        roles = dict(t.roles)
        for m, (mode, _) in enumerate(form.modes):
            net, value, c0 = forms.implied_free_energy(form, m)
            if net:
                stoichiometry = tuple((roles[r], n) for r, n in net.items())
                out.append(FreeEnergyEntry(stoichiometry, value, c0, law_id=t.law, mode=mode))
    return tuple(out)


TRANSPORTER = BUILTIN.register(
    Kind(
        kind_id=KIND_ID,
        model_key=MODEL_KEY,
        state_axes=STATE_AXES,
        layout_fields=LAYOUT_FIELDS,
        control_fields=CONTROL_FIELDS,
        readout_columns=READOUT_COLUMNS,
        parse=parse,
        to_dict=to_dict,
        structure_entry=structure_entry,
        initial=initial,
        control_values=control_values,
        experiment_keys=(SCHEDULE_KEY, ROTOR_SCHEDULE_KEY, ROTOR_COUPLING_SCHEDULE_KEY),
        parse_schedule=parse_schedule,
        schedule_to_dict=schedule_to_dict,
        rates=rates,
        stage_term=stage_term,
        bound_rate=bound_rate,
        held_rows=held_rows,
        ledger_terms=ledger_terms,
        domain=domain,
        readouts=readouts,
        moved_rows=moved_rows,
        check_definition=check_definition,
        declared_fields=declared_fields,
        material_term=material_term,
        # The rotor axis's hooks (FR-61, FR-62), absent on every entry without rotors (ROTOR_HOOKS
        # in declared_fields' without), so no rotorless program changes.
        control_domain=control_domain,
        book=book,
        ledgers=ledgers,
        ledger_bounds=ledger_bounds,
        view=VIEW,
        view_sets=view_sets,
        partition_roles=PARTITION_ROLES,
        field_axes=FIELD_AXES,
        one_way_fluxes=record_fluxes,  # FR-50: bound only where a population keeps records.
        one_way_nets=record_nets,
        axis_hosts=AXIS_HOSTS,
        internal_axes=INTERNAL_AXES,
        presence=PRESENCE,
        standard_free_energies=standard_free_energies,
        role_species=role_species,
        # Version 1's per-law masks: full on the patches, or empty where their law is undeclared
        # (the static dispatch), which F's array-axes check admits for these alone.
        dispatch_masks=("transporter_neutral", "transporter_proton"),
        # Seam D (K2): the core's trapezoid books this kind's heat fields where a definition picks
        # it ({"cells.kind.transporter@1": "cells.heat.trapezoid_nonnegative@1"} under heat_bookings).
        heat_bookings=(TRAPEZOID_BOOKING,),
        # FR-42's hook (D303 item 6), both layouts: traced only where rows are labelled.
        label_refusals=label_refusals,
        label_transfers=label_transfers,
        # FR-58's option (b): a complete-cycle group's one-end conversions and their cycles.
        label_conversions=label_conversions,
        label_cycles=label_cycles,
    )
)
