"""Operator cells.operator.local_species_reactions@1: reactions on the shared species inventory
(D152, version 1).

docs/SHARED_INVENTORY_REACTIONS_DESIGN.md (accepted 14 November 2026; rulings in §9). One reaction
network per composition, a split part (Strang halves) around @3's step. Every reaction is local: it
acts within one node, a cell or a finite outside node, on @3's species rows, which @3 owns
(neutral ones, and charged ones under FR-15 S1). The operator writes those rows in place and books
its writes in its own accumulators, as D150's operators do (§1.1): no second inventory, no @3 route
accumulator, no membrane-process hook.

Declaration (§2.1): `standard_concentration_mM` (c0 > 0); `species`, each a species of the inner
model with `moieties` (integer counts; null: the species is its own moiety), `standard_mu_RT`
(mu°/RT at c0), D150's identity (`catalogue`, `evidence`; species_common.parse_species, which
refuses a species with a membrane, junction or channel route of @3's, a channel whose law declares
its material term excepted) and, optionally,
`counter_ion` (FR-15 S1: a charged row that keeps @3's routes where @3's explicit-rate bound
covers it, species_common.check_counter_ion); `reactions`, each with `sites` ({"cells": [...] or
"all", "outside": [...] or "all"}: cells and finite outside nodes), integer `reactants` and
`products`, a `law` with its parameters, and `factors`. Every
species a reaction names (reactant, product, catalyst, factor) is listed. A route is one reaction
at one site.

Laws (§2.2), with c = n/V at the declared volume V and m the scheduled multiplier:
* `mass_action` (driven): J = m F k V prod c^alpha, `rate_constant` k >= 0 in mM^(1-q)/s, order
  q = sum alpha <= 3;
* `michaelis_menten` (driven): J = m F V k_cat c_E c_S / (K_M + c_S) with `catalyst` E (read, never
  written) and `catalytic_rate_per_s` k_cat >= 0, or m F V V_max c_S / (K_M + c_S) with `catalyst`
  null and `max_rate_mM_per_s` V_max >= 0 (the other case's key is refused, with the reason);
  `saturation_mM` K_M > 0; reactants exactly {S: 1}, so no other species is consumed without
  appearing in the rate;
* `cells.species_reaction.ideal_detailed_balance_mass_action@1` (passive):
  J = m V c0 k_f [prod a^alpha - exp(sum nu mu°/RT) prod a^beta], a = c/c0,
  `forward_rate_per_s` k_f > 0; closed, no factors, each side of molecularity <= 3; through
  laws/reactions/mass_action.reversible_flux, unchanged;
* factors on driven laws (they multiply): `hill_activation` x^n/(K^n + x^n) and `hill_inhibition`
  K^n/(K^n + x^n), `half_saturation_mM` K > 0 and `hill_coefficient` n > 0, the species x read.
Mass action consumes only its reactants (nu < 0 implies alpha >= 1), Michaelis-Menten only S, and
each passive flux every species it consumes, so no rate fails to vanish with a species it consumes
(§2.2): the parser makes that refusal unreachable. Parameters are per reaction, shared by its sites,
and bound per world as layout arrays, never closed-over constants (§2.3); the static structure
(species, stoichiometry, laws, factor kinds and species, sites) is the batch signature.

Material (§3.1): integer coefficients; a reaction that conserves every declared moiety is closed,
checked in integers; any other must be a pure source (every nu >= 0) or a pure sink (every nu <= 0),
or it is refused, as is one that changes no species. Charged species (FR-15 S1, 19 November
2026): every reaction conserves charge, sum nu z = 0 in integers, so a source or sink of a
charged species carries its counter-ions. In exact arithmetic every node's charge is then
unchanged and the z F phi terms of the booked rows cancel; in floating point each written row's
stored increment rounds once per half-step, so a node's charge moves by at most
(eps/2) F sum_s |z_s| (|d_s'| + |dn_s|) per half-step, d' the row's increment after the update,
plus the rounding of each nu dxi. The capacitor ledger allows the stored increments' rounding,
COMPONENT_STEP_ROUNDING (2.5) eps x steps x sum |z F d|, beside @3's own; the operator's two
half-steps take at most 2 eps of it per step in the worst case, and the measured runs use about
1e-4 of the allowance (surface_field's note) (§3.2). Neutral rows are as before.

The half-step (§4.2, Appendix A): SSPRK(3,3) in Butcher form at one sub-step, h = dt/2, per node
on the combined node axis (cells, then outside nodes): Y1 = n, Y2 = n + h nu J(Y1), Y3 = n + h nu
(J(Y1) + J(Y2))/4, dxi = h (J(Y1) + J(Y2) + 4 J(Y3))/6, dn = nu dxi, so the material identity
holds by construction. The stage condition h max L <= 1/2 at every stage, on unidirectional fluxes
(a passive route's forward flux consumes its reactants and its reverse flux its products), is
dt L <= 1; with it every stage is positive (the SSP property). A failure, or any non-finite or
non-positive stage or result, refuses the step (refused, never repaired); stage_report diagnoses
one on the host.

The step a declared accuracy needs (FR-43 / D315; docs/FR43_SHARED_INVENTORIES_DESIGN.md §1.5). The
half-step is third order (the chain's errors at dt = 10, 5 and 2.5 ms fell by 8.9 and 8.4), so at a
fixed k dt the error is fixed, and accuracy, not the stage condition, sets the step for fast
transfers. Measured on FR-43's chain (tests/species_cap_fixtures.chain_world; links at k_f = 20
and 0.2 /s, L = 33 /s): at 16 to 1,024 species the error over the largest amount is 1.45e-4,
1.63e-5 and 1.93e-6 at dt = 10, 5 and 2.5 ms (dt L = 0.33, 0.17, 0.08), the same at every size, so
2e-5 needs dt of about 0.1 / k_f, six times below the stage condition's dt L <= 1 (30 ms here). At
k_f = 400 /s, dt = 5 ms (dt L = 3.3) is refused at the first step, dt = 1 ms (dt L = 0.66) gives
1.4e-3, and 2e-5 needs about 0.25 ms. So a run costs about 10 k_f steps per simulated second at
that accuracy. A transfer fast against the step the rest of a world needs is stiff, and needs a
separate law with a stiff integrator (D152 §7.3's door, deferred by D315), not a smaller check.

Energy (§3.3). Per node, G = RT sum n (ln(n/V) - 1) + sum mu°' n with mu°' = RT (mu°/RT - ln c0):
@3's chemical term on the touched rows plus the standard-potential term, which @3's term lacks and
the operator owns as a declared free-energy term, not a flow (`reaction_standard_energy_pJ`).
Per node and half-step the exact dG of the written rows, anchored at the half-step's start (D150's
adapter.species_chemical_free_energy_pJ, @3's own term one row at a time, plus the standard term),
is booked by the node's class in the step, which its multipliers set: driven only, W = dG and
H = 0; passive only, H = -dG and W = 0; both, H = sum of the passive routes' H_r and W = dG + H,
each H_r by the per-route hybrid: a route whose three stage rates and end-state affinity share one
nonzero sign books its average-vector-field share -dxi_r sum_s nu_sr mu-bar_s (McLachlan, Quispel
& Robidoux 1999), with mu-bar_s the divided-difference potential over the half-step; any other
books its stage quadrature h sum_k b_k RT J_r(Y_k) A_r(Y_k) >= 0. So W - H = dG exactly, and the
energy ledger gains standard term + heat - work. The known limit (§3.3, option (a)): at a half-step
in which a driven route carries a trace species across a passive route's equilibrium, the
quadrature samples the log-singular start and overbooks that step's heat (5.4-5.6 times at a
1e-12 mM trace in probe 2g), W by the same amount; guard and production worlds stay resolved at
every switch-on.

Energy guards (ENERGY_GUARD_STATEMENT). Under the IMEX solvers the shared energy bound is set by the
ions' flows, not by these bookings: in C2's mixed heredity chain it was 0.35 times this operator's
booking |W - H| with the reacting pair at µM and 409 times at nM, so an error the size of a booking
is seen at µM and unseen at nM, and a 1e-6 relative error is unseen at both; the face-free
species-only world, where this operator is the only energy flow, judged at rounding, and a NumPy ΔG
test per law are the guards of record.

Schedule `reaction_controls` (§2.1): per reaction (site null) and optionally per site, a
piecewise-constant multiplier m >= 0 from time 0, changing on the clock's grid (D283) inside the
horizon; on a passive reaction it scales both directions. A route takes its site's schedule, else
its reaction's.

Refusals at the definition (§2.5): the cases above; a held-bath site; more than 1,024 species per
world (D150's cap: FR-43 / D315, 16 by FR-9 / D165); an identity that differs from a D150
operator's; a turnover route on a (species, node) a reaction writes (one local-kinetics writer per
row, §1.1); a cell route on a slot that cells.operator.scheduled_cell_replacement@1 replaces
(§2.1); RK4 (§4.6);
every provider or closer of the outside masks and anchors (CONFLICTS_VIEW: insertion@1 and @2,
and the lumens); the bridge (cells.operator.cytoplasmic_bridge_closure@1) and out-of-scope
features beside cells.operator.isopotential_partition@1 (check_partition_composition: only
equal-volume symmetric splits with mass_action or
cells.species_reaction.ideal_detailed_balance_mass_action@1, and no templates, labels, rotors,
buffers or initially_empty); and a volume changer other than water (the lumens, replacement@2 by
its water: species_common.check_volume_changers, at every finite node it reads). The stationary
analysis refuses the composite by its own ID check (§4.6).

Volumes and cell activity (FR-43 / D315; FR-90). The cell and outside volumes and the cell
activity mask `active` are current reads at the split (SCOPED_READS; `active` is also a reference
read at step end, C3). Where water changes volumes, each half-step takes the view's volumes for its
concentrations, rates, stage condition and bookings, held over the half-step, so a reacting row's
dilution has its booked counterpart in water's dilution term and the energy ledger closes; water is
declared before the network (C2's order rule). Where `cells.operator.isopotential_partition@1`
closes cells, each half-step reads `view.active`: pending daughter slots stay bitwise untouched and
exempt from positivity/load checks before birth, retired parent slots freeze their extents and
accumulators bitwise on retirement, and newly born daughters react from their split inventories.
Where no operator changes a read field, C1's fallback keeps the declared layout and the program is
0-diff.

Benign padding (the lead's ruling Q11 (a)): padded nodes hold an amount of 1 and a volume of 1,
padded factor slots K = 1 and n = 1 with kind 0, other laws' K_M 1, so every unused law branch and
padded entry stays finite.

Idle (§4.5): no route, statically idle; every multiplier zero in a step, the start state is selected
(never offset by a computed zero), so every field is bitwise the composition's without the operator.
Within a step, each (species, node) entry is written only where a route with a positive multiplier
changes it, and each node's fields only where such a route acts: a catalyst's or factor's row is
read, never offset, and an idle node beside an active one keeps every field bit for bit.

Labels (FR-42, D289; operators/species_labels.py): a reporter. Given labels (rows, arrival), the
half-step also returns its one-way moves for the labelled rows (one_way_moves): each route's
forward and reverse extents, the SSPRK(3,3) combination of its stages' one-way rates (a driven
route's are its extent and 0; a passive route's its two unidirectional fluxes, FR-42's stage 3),
times its consumed coefficients as out and its produced ones, at the arrival label, as into. The
physics is unchanged: the labelled call's state is bit for bit the unlabelled one's, and without
labels nothing of it is traced.

Conversions' stages (FR-58; docs/EXCHANGEABLE_LABEL_DESIGN.md §6; contract.ConversionStages): with
stages=True (static, passed where the label owner declares groups), the labelled half-step also
returns the labelled rows' amounts at its three stages (Y1, Y2 and Y3, as the scheme computed them)
and each route's one-way amounts at each stage, h times its stage's forward and reverse rates. The
owner's groups take them (K1). It reads no share and knows no group, and its state, validity and
moves are the call without stages, bit for bit. label_conversions lists the routes.
"""

import math
from collections import Counter
from dataclasses import dataclass
from types import MappingProxyType
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions import pump_composite_spec as composite_spec
from cells.definitions.spec_values import identifier
from cells.definitions.specs import ConfigError, _fields
from cells.execution.errors import NumericalError
from cells.laws.electrochemistry import R
from cells.laws.reactions import rapid_proton_buffer
from cells.models import pump_composite_adapter as adapter
from cells.numerics.clock_instants import ON_THE_GRID, on_grid  # D283's one predicate.
from cells.numerics.compensated_sum import OUTSIDE_PAIR_KEY, add_outside_term, add_total_term
from cells.numerics.species_sums import (
    SCAN_UNROLL as SCAN_UNROLL,
)
from cells.numerics.species_sums import (
    UNROLLED_TERMS as UNROLLED_TERMS,
)
from cells.numerics.species_sums import (
    entity_sum,
    species_sum,
)
from cells.operators import species_common as common
from cells.operators.contract import ConversionStages, Operator, Read, check_declarations, reads_of
from cells.operators.species_turnover import ROW_BARRIER, set_rows

LAW_ID = "cells.operator.local_species_reactions@1"
STEP_ID = "ssprk33_unidirectional_stage_condition_exact_bookings@1"
THETA = 0.5  # The stage condition h max L <= THETA at every stage (dt L <= 1 at one sub-step).
THETA_STAB = 1.0  # FR-89: O(entries) equilibrium spectral contraction stage bound h max rho <= 1.
PASSIVE_HEAT_TOL_PJ = 1e-12  # Explicit fail-closed rounding tolerance on passive half-step heat.
SERIES_BELOW = 1e-6  # |x| below which mu-bar's ratio (1 + x) log1p(x) / x takes its series.
LOG_EXP_MAX = 709.782712893384  # Largest log strictly below float64 exp overflow.
LOG_EXP_MIN = -745.0  # Below float64 subnormal exp floor (~5e-324); avoids underflow traps.
TINY_NORMAL = float(np.finfo(np.float64).tiny)  # Smallest positive normal float64 (~2.225e-308).
LOG_NORMAL_MIN = math.log(TINY_NORMAL)  # Smallest normal float64 log (~-708.3964).
CONTROLS_KEY = "reaction_controls"
TURNOVER_LAW = "cells.operator.scheduled_species_turnover@1"
PARTITION_LAW = "cells.operator.isopotential_partition@1"
BRIDGE_LAW = "cells.operator.cytoplasmic_bridge_closure@1"
LABELS_LAW = "cells.operator.neutral_arrival_labels@1"
PASSIVE_LAW = "cells.species_reaction.ideal_detailed_balance_mass_action@1"
PASSIVE_SATURABLE_LAW = "cells.species_reaction.reversible_saturable_detailed_balance@1"
PASSIVE_LAWS = (PASSIVE_LAW, PASSIVE_SATURABLE_LAW)
MASS_ACTION, MICHAELIS_MENTEN = "mass_action", "michaelis_menten"
PARTITION_ADMITTED_LAWS = (MASS_ACTION, PASSIVE_LAW)
LAWS = (PASSIVE_LAW, PASSIVE_SATURABLE_LAW, MASS_ACTION, MICHAELIS_MENTEN)
# Route law codes (layout) and factor kinds (layout; 0 pads a reaction's unused factor slots).
PASSIVE, DRIVEN_MASS_ACTION, DRIVEN_MICHAELIS_MENTEN, PASSIVE_SATURABLE = range(4)
CODES = {
    PASSIVE_LAW: PASSIVE,
    PASSIVE_SATURABLE_LAW: PASSIVE_SATURABLE,
    MASS_ACTION: DRIVEN_MASS_ACTION,
    MICHAELIS_MENTEN: DRIVEN_MICHAELIS_MENTEN,
}
FACTOR_LAWS = {"hill_activation": 1, "hill_inhibition": 2}
LAW_KEYS = {PASSIVE_LAW: {"forward_rate_per_s"}, MASS_ACTION: {"rate_constant"}}
# Each law as a word, for the run view's set of routes (a set's kinds are words, never IDs).
LAW_WORDS = {
    PASSIVE_LAW: "passive",
    PASSIVE_SATURABLE_LAW: "passive_saturable",
    MASS_ACTION: "mass_action",
    MICHAELIS_MENTEN: "michaelis_menten",
}
# Michaelis-Menten's rate key by case (the lead's ruling Q8): k_cat with a catalyst, V_max without.
CATALYTIC_RATE, MAX_RATE = "catalytic_rate_per_s", "max_rate_mM_per_s"
REACTION_KEYS = {"id", "sites", "reactants", "products", "law", "factors"}
MAX_MOLECULARITY = 3
EXTENDED_MAX_MOLECULARITY = 16
DEFAULT_ELEMENTARY_MAX_MOLECULARITY = 4
MAX_ELEMENTARY_MAX_MOLECULARITY = 6
WITNESS_THERMO_RT_TOL = 1e-9
MAX_AFFINITY_SHARE = 8
DENOMINATOR_COMMON_MODULAR = "common_modular"
DENOMINATOR_INDEPENDENT = "independent"
DENOMINATORS = (DENOMINATOR_COMMON_MODULAR, DENOMINATOR_INDEPENDENT)
# Thermodynamically neutral constitutive kinetic modifiers on PASSIVE_SATURABLE_LAW (scale forward
# and reverse fluxes identically: v = m(x, u) * (v_+ - v_-) with finite m(x, u) >= 0).
MOD_COLLECTIVE_TEAM = "collective_team_activity"
MOD_WORKLOAD_COMPETITION = "workload_competition"
MOD_RATIONAL_ACTIVITY = "rational_activity_factor"
MOD_POWER_BINDING = "power_binding"
MOD_DISCRETE_MOTOR_GATE = "discrete_motor_gate"
MOD_PRECURSOR_RENEWAL = "precursor_renewal"
MODIFIER_KINDS = (
    MOD_COLLECTIVE_TEAM,
    MOD_WORKLOAD_COMPETITION,
    MOD_RATIONAL_ACTIVITY,
    MOD_POWER_BINDING,
    MOD_DISCRETE_MOTOR_GATE,
    MOD_PRECURSOR_RENEWAL,
)
MODIFIER_CODES = {k: i + 1 for i, k in enumerate(MODIFIER_KINDS)}
TEAM_SHIFT_LINEAR_FRACTION = "linear_fraction"
TEAM_SHIFT_RATIO = "ratio"
TEAM_SHIFT_PMF_LOGISTIC = "pmf_logistic"
TEAM_SHIFT_PMF_TANH = "pmf_tanh"
TEAM_SHIFT_EXTERNAL_SIGNAL = "external_signal"
TEAM_SHIFT_KINDS = (
    TEAM_SHIFT_LINEAR_FRACTION,
    TEAM_SHIFT_RATIO,
    TEAM_SHIFT_PMF_LOGISTIC,
    TEAM_SHIFT_PMF_TANH,
    TEAM_SHIFT_EXTERNAL_SIGNAL,
)
TEAM_SHIFT_CODES = {k: i + 1 for i, k in enumerate(TEAM_SHIFT_KINDS)}
TEAM_ACTIVITY_MODES = ("active", "inactive", "weighted")
TEAM_ACTIVITY_MODE_CODES = {k: i for i, k in enumerate(TEAM_ACTIVITY_MODES)}
RATIONAL_ACTIVITY_MODES = ("active", "inactive")
RATIONAL_ACTIVITY_MODE_CODES = {k: i for i, k in enumerate(RATIONAL_ACTIVITY_MODES)}
MOTOR_GATE_MODES = ("cw_access", "release", "retain")
MOTOR_GATE_MODE_CODES = {k: i for i, k in enumerate(MOTOR_GATE_MODES)}
# D150's statement (secreted-species design §7, the lead's ruling 4), adapted to these bookings
# with C2's measured ratios (this note §3.4, §10.4; tests/unit/test_species_reactions_guards.py).
ENERGY_GUARD_STATEMENT = (
    "Under the IMEX solvers the shared energy bound is set by the ions' flows, not by these "
    "bookings: in C2's mixed heredity chain it was 0.35 times this operator's booking |W - H| "
    "with the reacting pair at µM and 409 times at nM, so an error the size of a booking is seen "
    "at µM and unseen at nM, and a 1e-6 relative error is unseen at both; the face-free "
    "species-only world, where this operator is the only energy flow, judged at rounding, and a "
    "NumPy ΔG test per law are the guards of record."
)

STATE_AXES = {
    "reaction_extent_fmol": ["reaction_route"],  # Signed; non-negative on driven routes.
    "reaction_produced_fmol": ["species", "cell_slot"],
    "reaction_consumed_fmol": ["species", "cell_slot"],
    "reaction_outside_produced_fmol": ["species", "extracellular_slot"],
    "reaction_outside_consumed_fmol": ["species", "extracellular_slot"],
    "reaction_dissipated_energy_pJ": ["cell_slot"],
    "reaction_outside_dissipated_energy_pJ": ["extracellular_slot"],
    "reaction_work_pJ": ["cell_slot"],
    "reaction_outside_work_pJ": ["extracellular_slot"],
    "reaction_standard_energy_pJ": ["cell_slot"],  # The owned standard-potential term (§3.3).
    "reaction_outside_standard_energy_pJ": ["extracellular_slot"],
    "reaction_energy_magnitude_pJ": ["cell_slot"],
    "reaction_outside_energy_magnitude_pJ": ["extracellular_slot"],
}
CELL_FIELDS = (
    "reaction_produced_fmol",
    "reaction_consumed_fmol",
    "reaction_dissipated_energy_pJ",
    "reaction_work_pJ",
    "reaction_standard_energy_pJ",
    "reaction_energy_magnitude_pJ",
)
OUTSIDE_FIELDS = (
    "reaction_outside_produced_fmol",
    "reaction_outside_consumed_fmol",
    "reaction_outside_dissipated_energy_pJ",
    "reaction_outside_work_pJ",
    "reaction_outside_standard_energy_pJ",
    "reaction_outside_energy_magnitude_pJ",
)
NON_NEGATIVE_FIELDS = (
    "reaction_produced_fmol",
    "reaction_consumed_fmol",
    "reaction_outside_produced_fmol",
    "reaction_outside_consumed_fmol",
    "reaction_energy_magnitude_pJ",
    "reaction_outside_energy_magnitude_pJ",
)
SIGNED_FIELDS = (  # Finite; the heat's sign is the composite's dissipation check's (_own_valid).
    "reaction_extent_fmol",
    "reaction_dissipated_energy_pJ",
    "reaction_outside_dissipated_energy_pJ",
    "reaction_work_pJ",
    "reaction_outside_work_pJ",
    "reaction_standard_energy_pJ",
    "reaction_outside_standard_energy_pJ",
)
READOUT_COLUMNS = (
    "reaction_rate_fmol_per_s",  # [route] at each row's state and held controls.
    "reaction_affinity_RT",  # [route] A/RT on passive routes, 0 on driven ones.
)
LAYOUT_FIELDS = (
    "reaction_rows",  # [species rows] int64: the network's species on @3's axis, declared order.
    "reaction_route_node",  # [route] int64: its cell, or its outside node.
    "reaction_route_outside",  # [route] bool: at an outside node (else a cell).
    "reaction_route_law",  # [route] int64: PASSIVE, DRIVEN_MASS_ACTION, DRIVEN_MICHAELIS_MENTEN.
    "reaction_entry_row",  # [route, entry] int64: unique touched species rows (ascending; 0 pad).
    "reaction_entry_alpha",  # [route, entry]: alpha (0 in padded slots).
    "reaction_entry_beta",  # [route, entry]: beta (0 in padded slots).
    "reaction_route_catalyst",  # [route] int64: Michaelis-Menten catalyst row (0 if none).
    "reaction_route_has_catalyst",  # [route] bool: True where a Michaelis-Menten route has one.
    "reaction_route_substrate",  # [route] int64: a Michaelis-Menten route's substrate (row).
    "reaction_rate_constant",  # [route]: k, k_cat or V_max (driven), k_f (passive).
    "reaction_saturation_mM",  # [route]: K_M (1 on other laws).
    "reaction_factor_kind",  # [route, factor] int64: 0 none, 1 activation, 2 inhibition.
    "reaction_factor_species",  # [route, factor] int64: the factor's species (row).
    "reaction_factor_half_saturation_mM",  # [route, factor]: K (1 where none).
    "reaction_factor_coefficient",  # [route, factor]: n (1 where none).
    "reaction_factor_slots",  # [declared factor] int64: its slot route x width + i, route-major.
    "reaction_standard_mu_RT",  # [species rows]: mu°/RT at c0.
    "reaction_standard_concentration_mM",  # []: c0.
)
# FR-89 extended static state, readouts, and layout (used only by ExtendedLocalSpeciesReactions,
# leaving legacy LocalSpeciesReactions bit-for-bit untouched under D148).
# Per operators/contract.py (HEAT_SUFFIX), diagnostic per-route heat outside HEAT_FIELDS ends in
# _heat_pJ (matching templated_polymerisation.py's poly_*_heat_pJ) so it never double-counts in
# ENERGY_FLOW_FIELDS while remaining unclamped in EXTENDED_SIGNED_FIELDS.
EXTENDED_STATE_AXES = {
    **STATE_AXES,
    "reaction_route_heat_pJ": ["reaction_route"],
}
EXTENDED_SIGNED_FIELDS = (*SIGNED_FIELDS, "reaction_route_heat_pJ")
EXTENDED_READOUT_COLUMNS = (*READOUT_COLUMNS, "reaction_dissipation_rate_pJ_per_s")
EXTENDED_LAYOUT_FIELDS = (
    *LAYOUT_FIELDS,
    "reaction_entry_km_mM",  # [route, entry]: K_M where saturated, 1.0 elsewhere (benign).
    "reaction_entry_saturated",  # [route, entry] bool: True where species has finite K_M.
    "reaction_route_affinity_share",  # [route] int64: integer m in 1..8 (1 on other laws).
    "reaction_route_denom_independent",  # [route] bool: True for independent, False common_modular.
    "reaction_route_gamma0",  # [route]: precomputed static Haldane log-ratio gamma_0.
    "reaction_factor_basal",  # [route, factor]: basal_fraction in [0, 1) (0 where none).
    "reaction_routed_node_mask",  # [node] bool: True iff at least one route acts on that node.
    # Constitutive thermodynamically neutral kinetic modifier tables (all 0-length / 0 bytes when
    # no constitutive modifiers are declared, preserving 0-diff D148 invariance on non-modifier
    # ExtendedLocalSpeciesReactions worlds).
    "reaction_mod_route_slot",  # [route, W_mod] int64: modifier index (N_mod sentinel if empty).
    "reaction_mod_route",  # [N_mod] int64: owning route index per modifier instance.
    "reaction_mod_kind",  # [N_mod] int64: MODIFIER_CODES (1..6).
    "reaction_mod_int0",  # [N_mod] int64: channel / wc / species / shaft / precursor group index.
    "reaction_mod_int1",  # [N_mod] int64: mode code or integer binding exponent m >= 1.
    "reaction_mod_float0",  # [N_mod]: K / x_ref / cw_access (benign 1.0 otherwise).
    "reaction_mod_float1",  # [N_mod]: a_ref / release_fraction (benign 0.0 otherwise).
    "reaction_mod_team_weight_species",  # [N_team, W_tw] int64: species row per group weight.
    "reaction_mod_team_weight_val",  # [N_team, W_tw]: linear weight per group member.
    "reaction_mod_team_weight_valid",  # [N_team, W_tw] bool: True for declared group weights.
    "reaction_mod_team_params",  # [N_team, 5]: (rest_logit, site_logit, setpoint, scale, gain).
    "reaction_mod_team_mixture",  # [N_team, N_team]: block-diagonal coupling matrix M.
    "reaction_mod_team_ens_abund",  # [N_ens, N_team]: ensemble team abundances (row sum == 1).
    "reaction_mod_team_shift_kind",  # [N_shift] int64: TEAM_SHIFT_CODES (1..5).
    "reaction_mod_team_shift_stage",  # [N_shift] int64: 0=local, 1=shared, 2=logit.
    "reaction_mod_team_shift_target",  # [N_team, N_shift] bool: teams receiving each shift.
    "reaction_mod_team_shift_sp",  # [N_shift, 3] int64: species rows (sp0, sp1, sp2).
    "reaction_mod_team_shift_ext",  # [N_shift] int64: external signal index (-1 if none).
    "reaction_mod_team_shift_params",  # [N_shift, 6]: (gain, ref, scale, sensor, thermal, ref_h).
    "reaction_mod_team_custom_weights",  # [N_wt, N_team]: non-negative custom team weights.
    "reaction_mod_wc_params",  # [N_wc, 2]: (budget, half) per workload class.
    "reaction_mod_wc_species",  # [N_wc, T_wc] int64: species row per demand term.
    "reaction_mod_wc_cofactor",  # [N_wc, T_wc] int64: cofactor row per demand term.
    "reaction_mod_wc_has_cofactor",  # [N_wc, T_wc] bool: True when cofactor multiplies term.
    "reaction_mod_wc_demand",  # [N_wc, T_wc]: non-negative demand weight (0 pad).
    "reaction_mod_pr_species",  # [N_pr, T_pr] int64: precursor species row.
    "reaction_mod_pr_scale_mM",  # [N_pr, T_pr]: positive scale P_i (1.0 pad).
    "reaction_mod_pr_half_mM",  # [N_pr, T_pr]: positive half-saturation K_i (1.0 pad).
    "reaction_mod_pr_exponent",  # [N_pr, T_pr]: positive exponent n_i (0.0 pad).
    "reaction_mod_pr_valid",  # [N_pr, T_pr] bool: True for declared precursors.
    "reaction_mod_motor_cw",  # [N_shafts]: default binary CW/CCW state (0.0 or 1.0).
    "reaction_mod_ext_signals",  # [N_ext]: default external stimulus signal values.
)


@dataclass(frozen=True)
class ReactingSpecies:
    identity: common.SpeciesIdentity
    moieties: tuple | None  # ((moiety, count), ...) as declared; None: its own moiety.
    standard_mu_RT: float
    # FR-15 S1: a charged row that carries a reaction's charge balance and keeps @3's own routes,
    # admitted where @3's explicit-rate bound covers it (species_common.check_counter_ion).
    counter_ion: bool = False


@dataclass(frozen=True)
class Factor:
    law: str
    species: str
    half_saturation_mM: float
    hill_coefficient: float
    basal_fraction: float = 0.0


@dataclass(frozen=True)
class ElementaryStepWitness:
    id: str
    reactants: tuple  # ((species, count), ...) as declared.
    products: tuple  # ((species, count), ...) as declared.
    standard_delta_g_RT: float | None = None
    equilibrium_constant: float | None = None


@dataclass(frozen=True)
class LumpedElementaryWitness:
    steps: tuple  # (ElementaryStepWitness, ...)
    max_elementary_molecularity: int = DEFAULT_ELEMENTARY_MAX_MOLECULARITY
    intermediates: tuple = ()  # (species_id, ...) transient intermediates cancelling to net 0.


@dataclass(frozen=True)
class TeamShift:
    kind: str  # One of TEAM_SHIFT_KINDS.
    gain: float
    reference: float = 0.0
    scale: float = 1.0
    species: str | None = None
    species_den: str | None = None
    signal_id: str | None = None
    default_value: float = 0.0
    sensor_bound_species: str | None = None
    sensor_free_species: str | None = None
    proton_species: str | None = None
    thermal_mV: float = 0.0
    reference_proton_mM: float = 1.0


@dataclass(frozen=True)
class TeamChannel:
    id: str
    abundance: float
    rest_logit: float
    site_logit: float
    setpoint: float
    total_scale_mM: float
    species_weights: tuple  # ((species, weight), ...)
    shifts: tuple = ()  # (TeamShift, ...) local shifts added before mixture coupling.


@dataclass(frozen=True)
class CollectiveTeamEnsemble:
    id: str
    teams: tuple  # (TeamChannel, ...)
    mixture: tuple  # ((float, ...), ...) C x C coupling matrix.
    team_gain: float = 1.0
    shared_shifts: tuple = ()  # (TeamShift, ...) added after mixture, before team_gain.
    logit_shifts: tuple = ()  # (TeamShift, ...) added directly to logit (e.g. external bias).
    mean_channel: str | None = None  # Published mean channel ID (defaults to f"{id}_mean").


@dataclass(frozen=True)
class WorkloadTerm:
    species: str
    demand: float
    cofactor: str | None = None


@dataclass(frozen=True)
class WorkloadClass:
    id: str
    budget: float
    half: float
    terms: tuple  # (WorkloadTerm, ...)


@dataclass(frozen=True)
class PrecursorTerm:
    species: str
    scale_mM: float
    half_saturation_mM: float
    exponent: float


@dataclass(frozen=True)
class ConstitutiveModifier:
    kind: str  # One of MODIFIER_KINDS.
    channel: str | None = None
    mode: str | None = None
    weights: tuple = ()  # ((channel_id, weight), ...) for collective_team_activity weighted mode.
    inline_ensemble: CollectiveTeamEnsemble | None = None
    class_id: str | None = None
    budget: float | None = None
    half: float | None = None
    terms: tuple = ()  # (WorkloadTerm, ...)
    reaction_class: str | None = None
    half_saturation: float | None = None
    reference_activity: float | None = None
    species: str | None = None
    reference_mM: float | None = None
    exponent: int | None = None
    shaft: int | None = None
    cw_access: float | None = None
    release_fraction: float | None = None
    default_cw: int = 0
    precursors: tuple = ()  # (PrecursorTerm, ...)


@dataclass(frozen=True)
class Reaction:
    id: str
    sites: tuple  # (("cells" | "outside", "all" or (node id, ...)), ...) as declared.
    reactants: tuple  # ((species, count), ...) as declared.
    products: tuple
    law: str
    rate_constant: float  # k, k_cat or V_max, or k_f (passive).
    saturation_mM: float | None  # Michaelis-Menten K_M (scalar) or None.
    catalyst: str | None  # Michaelis-Menten or passive_saturable read-only catalyst.
    factors: tuple
    kind: str  # "closed", "source" or "sink" (§3.1).
    saturation_map: tuple = ()  # ((species, K_M), ...) for PASSIVE_SATURABLE_LAW.
    denominator: str | None = None  # "common_modular" or "independent" for PASSIVE_SATURABLE_LAW.
    affinity_share: int = 1  # Integer m in [1, 8] for PASSIVE_SATURABLE_LAW (1 on others).
    modifiers: tuple = ()  # (ConstitutiveModifier, ...) for PASSIVE_SATURABLE_LAW.
    lumped_elementary_witness: LumpedElementaryWitness | None = None


@dataclass(frozen=True)
class Route:
    reaction: str
    kind: str  # "cell" or "outside".
    node: str


@dataclass(frozen=True)
class Reactions:
    law: str
    standard_concentration_mM: float
    species: tuple
    reactions: tuple
    routes: tuple  # Every (reaction, site), reaction by reaction in declared order.
    # FR-26's occupant rule (D244): ((replacement template ID, ((reaction ID, multiplier), ...)),
    # ...), a newcomer's multiplier for each reaction's route in its cell; () when not declared.
    templates: tuple = ()
    collective_teams: tuple = ()  # (CollectiveTeamEnsemble, ...)
    workload_classes: tuple = ()  # (WorkloadClass, ...)
    motor_shaft_count: int | None = None


@dataclass(frozen=True)
class ReactionControl:
    reaction_id: str
    site: str | None  # None: every site of the reaction without its own schedule.
    changes: tuple  # ((time, multiplier), ...).


# ------------------------------------------------------------------ the declaration


def _number(value, what, *, low=None, strict=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ConfigError(f"{LAW_ID}: {what} is a finite number")
    value = float(value)
    if low is not None and (value <= low if strict else value < low):
        raise ConfigError(f"{LAW_ID}: {what} must be {'>' if strict else '>='} {low}")
    return value


def _moieties(raw, name):
    if raw is None:
        return None
    if not isinstance(raw, dict) or not raw:
        raise ConfigError(
            f"{LAW_ID}: species {name} declares its moieties as integer counts (null: its own "
            "moiety)"
        )
    out = []
    for moiety, count in raw.items():
        if type(count) is not int or count < 1:
            raise ConfigError(f"{LAW_ID}: species {name}'s moiety counts are positive integers")
        out.append((identifier(moiety), count))
    return tuple(out)


def moiety_counts(species):
    """{moiety: count} of a ReactingSpecies (its own moiety when none is declared)."""
    if species.moieties is None:
        return {species.identity.id: 1}
    return dict(species.moieties)


def _species(raw, base):
    if type(raw) is not list or not raw:
        raise ConfigError(f"{LAW_ID} declares the species its network names in a non-empty list")
    identities, counter_ions = [], set()
    for entry in raw:
        keys = {"id", "moieties", "standard_mu_RT", "catalogue", "evidence"}
        if isinstance(entry, dict) and "counter_ion" in entry:
            keys.add("counter_ion")  # Optional (FR-15 S1); absent, a row as before.
        _fields(entry, keys, "reacting species")
        identities.append({k: entry[k] for k in ("id", "catalogue", "evidence")})
        flag = entry.get("counter_ion", False)
        if type(flag) is not bool:
            raise ConfigError(f"{LAW_ID}: species {entry['id']!r}'s counter_ion is true or false")
        if flag:
            counter_ions.add(identifier(entry["id"]))
    # Charged rows admitted (FR-15 S1), each impermeant on @3's routes unless a covered counter-ion.
    parsed = common.parse_species(
        identities, base, LAW_ID, charged=True, counter_ions=frozenset(counter_ions)
    )
    return tuple(
        ReactingSpecies(
            identity,
            _moieties(entry["moieties"], identity.id),
            _number(entry["standard_mu_RT"], f"species {identity.id}'s standard_mu_RT"),
            identity.id in counter_ions,
        )
        for entry, identity in zip(raw, parsed, strict=True)
    )


def _side(raw, listed, name, which):
    if not isinstance(raw, dict):
        raise ConfigError(f"{LAW_ID}: reaction {name} declares its {which} as {{species: count}}")
    out = []
    for species, count in raw.items():
        if species not in listed:
            raise ConfigError(
                f"{LAW_ID}: reaction {name} names {species!r}, not a listed species of the network"
            )
        if type(count) is not int or count < 1:
            raise ConfigError(
                f"{LAW_ID}: reaction {name}'s coefficients are positive integers ({which} "
                f"{species}: {count!r})"
            )
        out.append((species, count))
    return tuple(out)


def _sites(raw, base, name):
    if not isinstance(raw, dict) or not raw or set(raw) - {"cells", "outside"}:
        raise ConfigError(
            f"{LAW_ID}: reaction {name} declares its sites as {{'cells': [...] or 'all', "
            "'outside': [...] or 'all'}"
        )
    m = base.model
    outside = {c.id: c for c in m.extracellular}
    known = dict(
        cells=[c.id for c in m.cells], outside=[c.id for c in m.extracellular if not c.reservoir]
    )
    declared, routes = [], []
    for kind in ("cells", "outside"):
        if kind not in raw:
            continue
        value = raw[kind]
        if value == "all":
            nodes = list(known[kind])
        elif type(value) is list and value:
            nodes = [identifier(v) for v in value]
            for node in nodes:
                if kind == "outside" and node in outside and outside[node].reservoir:
                    raise ConfigError(
                        f"{LAW_ID}: reaction {name} acts at a held bath ({node}), whose "
                        "composition is held: a reaction there would be a source or sink of the "
                        "bath, not of the inventory"
                    )
                if node not in known[kind]:
                    raise ConfigError(
                        f"{LAW_ID}: reaction {name} acts at {node!r}, not a declared "
                        + ("cell" if kind == "cells" else "outside node")
                    )
            if len(set(nodes)) != len(nodes):
                raise ConfigError(f"{LAW_ID}: reaction {name} lists a site twice")
        else:
            raise ConfigError(
                f"{LAW_ID}: reaction {name}'s {kind} sites are a non-empty list or 'all'"
            )
        declared.append((kind, "all" if value == "all" else tuple(nodes)))
        routes += [Route(name, "cell" if kind == "cells" else "outside", n) for n in nodes]
    if not routes:
        raise ConfigError(f"{LAW_ID}: reaction {name} acts at no site")
    return tuple(declared), routes


def _factors(raw, listed, name, law):
    if type(raw) is not list:
        raise ConfigError(f"{LAW_ID}: reaction {name}'s factors are an explicit list")
    if raw and law == PASSIVE_LAW:
        raise ConfigError(
            f"{LAW_ID}: passive reaction {name} takes no factors in version 1 (a species-dependent "
            "factor of a reversible reaction is a later door)"
        )
    out = []
    for entry in raw:
        keys = {"law", "species", "half_saturation_mM", "hill_coefficient"}
        if law == PASSIVE_SATURABLE_LAW and isinstance(entry, dict) and "basal_fraction" in entry:
            keys.add("basal_fraction")
        _fields(entry, keys, "factor")
        if entry["law"] not in FACTOR_LAWS:
            raise ConfigError(f"{LAW_ID}: a factor's law is one of " + ", ".join(FACTOR_LAWS))
        if entry["species"] not in listed:
            raise ConfigError(
                f"{LAW_ID}: a factor of reaction {name} reads {entry['species']!r}, not a listed "
                "species of the network"
            )
        basal = 0.0
        if "basal_fraction" in entry:
            basal = _number(entry["basal_fraction"], "a factor's basal_fraction", low=0)
            if basal >= 1.0:
                raise ConfigError(
                    f"{LAW_ID}: a factor's basal_fraction must lie in [0, 1) (got {basal!r})"
                )
        out.append(
            Factor(
                entry["law"],
                entry["species"],
                _number(
                    entry["half_saturation_mM"], "a factor's half_saturation_mM", low=0, strict=True
                ),
                _number(
                    entry["hill_coefficient"], "a factor's hill_coefficient", low=0, strict=True
                ),
                basal,
            )
        )
    return tuple(out)


def _kind(reactants, products, species, name, valence):
    """closed, source or sink (§3.1), in integer arithmetic; refused otherwise. Every reaction
    conserves charge, sum nu z = 0, in integers (FR-15 S1; valence: {species: z})."""
    nu = {s.identity.id: 0 for s in species}
    for s, count in reactants:
        nu[s] -= count
    for s, count in products:
        nu[s] += count
    if not any(nu.values()):
        raise ConfigError(f"{LAW_ID}: reaction {name} changes no species")
    charge = sum(int(valence[s]) * v for s, v in nu.items())
    if charge:
        raise ConfigError(
            f"{LAW_ID}: reaction {name} changes the net charge by sum(nu z) = {charge}: every "
            "reaction conserves charge, so a source or sink of a charged species carries its "
            "counter-ions (FR-15)"
        )
    moieties = {}
    for s in species:
        for moiety, count in moiety_counts(s).items():
            moieties[moiety] = moieties.get(moiety, 0) + count * nu[s.identity.id]
    if not any(moieties.values()):
        return "closed"
    if all(v >= 0 for v in nu.values()):
        return "source"
    if all(v <= 0 for v in nu.values()):
        return "sink"
    raise ConfigError(
        f"{LAW_ID}: reaction {name} is unbalanced in its declared moieties and is neither a pure "
        "source (every net coefficient >= 0) nor a pure sink (every net coefficient <= 0)"
    )


def _fraction_closed(value, what):
    val = _number(value, what, low=0)
    if val > 1.0:
        raise ConfigError(f"{LAW_ID}: {what} must lie in [0, 1] (got {val!r})")
    return val


def _witness_side(raw, allowed, name, step_id, which):
    if not isinstance(raw, dict) or not raw:
        raise ConfigError(
            f"{LAW_ID}: reaction {name}'s elementary witness step {step_id!r} requires a non-empty "
            f"mapping for {which}"
        )
    out = []
    for sp, count in raw.items():
        if sp not in allowed:
            raise ConfigError(
                f"{LAW_ID}: reaction {name}'s elementary witness step {step_id!r} names unknown "
                f"species {sp!r} in {which}"
            )
        if type(count) is not int or count < 1:
            raise ConfigError(
                f"{LAW_ID}: reaction {name}'s elementary witness step {step_id!r} requires "
                f"positive integer counts ({which} {sp!r}: {count!r})"
            )
        out.append((sp, count))
    out.sort(key=lambda item: item[0])
    return tuple(out)


def _parse_lumped_witness(raw, listed, mu_by_name, reactants, products, name):
    if type(raw) is list:
        steps_raw = raw
        max_mol = DEFAULT_ELEMENTARY_MAX_MOLECULARITY
        intermediates = ()
    elif isinstance(raw, dict):
        keys = {"steps"}
        for opt in ("max_elementary_molecularity", "intermediates"):
            if opt in raw:
                keys.add(opt)
        _fields(raw, keys, f"reaction {name} lumped_elementary_witness")
        steps_raw = raw["steps"]
        max_mol = raw.get("max_elementary_molecularity", DEFAULT_ELEMENTARY_MAX_MOLECULARITY)
        if type(max_mol) is not int or not (1 <= max_mol <= MAX_ELEMENTARY_MAX_MOLECULARITY):
            raise ConfigError(
                f"{LAW_ID}: reaction {name}'s lumped_elementary_witness "
                f"max_elementary_molecularity must be an integer in "
                f"[1, {MAX_ELEMENTARY_MAX_MOLECULARITY}] (got {max_mol!r})"
            )
        raw_inter = raw.get("intermediates", [])
        if type(raw_inter) is not list:
            raise ConfigError(
                f"{LAW_ID}: reaction {name}'s lumped_elementary_witness intermediates "
                "must be a list"
            )
        inter_ids = [identifier(x) for x in raw_inter]
        if len(set(inter_ids)) != len(inter_ids):
            raise ConfigError(
                f"{LAW_ID}: reaction {name}'s lumped_elementary_witness lists an intermediate twice"
            )
        overlap = [x for x in inter_ids if x in listed]
        if overlap:
            raise ConfigError(
                f"{LAW_ID}: reaction {name}'s lumped_elementary_witness intermediate "
                f"{overlap[0]!r} is already a listed network species"
            )
        intermediates = tuple(inter_ids)
    else:
        raise ConfigError(
            f"{LAW_ID}: reaction {name}'s lumped_elementary_witness must be a list of elementary "
            "steps or a mapping with 'steps'"
        )
    if type(steps_raw) is not list or not steps_raw:
        raise ConfigError(
            f"{LAW_ID}: reaction {name}'s lumped_elementary_witness must declare at least one "
            "elementary step (empty witness refused)"
        )
    allowed = listed | set(intermediates)
    steps = []
    seen_ids = set()
    witness_nu = Counter()
    step_dgs = []
    for entry in steps_raw:
        if not isinstance(entry, dict):
            raise ConfigError(
                f"{LAW_ID}: reaction {name}'s lumped_elementary_witness steps must be mappings"
            )
        has_dg = "standard_delta_g_RT" in entry
        has_keq = "equilibrium_constant" in entry
        if has_dg == has_keq:
            raise ConfigError(
                f"{LAW_ID}: reaction {name}'s elementary witness step {entry.get('id')!r} must "
                "declare exactly one of standard_delta_g_RT or equilibrium_constant"
            )
        thermo_key = "standard_delta_g_RT" if has_dg else "equilibrium_constant"
        _fields(entry, {"id", "reactants", "products", thermo_key}, "elementary witness step")
        sid = identifier(entry["id"])
        if sid in seen_ids:
            raise ConfigError(
                f"{LAW_ID}: reaction {name}'s lumped_elementary_witness declares duplicate step "
                f"id {sid!r}"
            )
        seen_ids.add(sid)
        s_react = _witness_side(entry["reactants"], allowed, name, sid, "reactants")
        s_prod = _witness_side(entry["products"], allowed, name, sid, "products")
        alpha_s = sum(c for _, c in s_react)
        beta_s = sum(c for _, c in s_prod)
        if alpha_s > max_mol or beta_s > max_mol:
            raise ConfigError(
                f"{LAW_ID}: reaction {name}'s elementary witness step {sid!r} exceeds elementary "
                f"molecularity bound {max_mol} (reactants={alpha_s}, products={beta_s})"
            )
        step_nu = Counter()
        for sp, c in s_react:
            step_nu[sp] -= c
        for sp, c in s_prod:
            step_nu[sp] += c
        if not any(step_nu.values()):
            raise ConfigError(
                f"{LAW_ID}: reaction {name}'s elementary witness step {sid!r} changes no species"
            )
        for sp, v in step_nu.items():
            witness_nu[sp] += v
        if has_dg:
            dg_val = _number(
                entry["standard_delta_g_RT"],
                f"elementary witness step {sid!r}'s standard_delta_g_RT",
            )
            keq_val = None
            step_dgs.append(dg_val)
        else:
            keq_val = _number(
                entry["equilibrium_constant"],
                f"elementary witness step {sid!r}'s equilibrium_constant",
                low=0,
                strict=True,
            )
            dg_val = None
            step_dgs.append(-math.log(keq_val))
        steps.append(ElementaryStepWitness(sid, s_react, s_prod, dg_val, keq_val))
    witness_net = {sp: v for sp, v in witness_nu.items() if v != 0}
    lumped_nu = Counter()
    for sp, c in reactants:
        lumped_nu[sp] -= c
    for sp, c in products:
        lumped_nu[sp] += c
    lumped_net = {sp: v for sp, v in lumped_nu.items() if v != 0}
    if witness_net != lumped_net:
        raise ConfigError(
            f"{LAW_ID}: reaction {name}'s lumped_elementary_witness net stoichiometry "
            f"{dict(sorted(witness_net.items()))} does not match the lumped reaction's net "
            f"stoichiometry {dict(sorted(lumped_net.items()))}"
        )
    lumped_dg = math.fsum(float(v) * mu_by_name[sp] for sp, v in sorted(lumped_net.items()))
    witness_dg = math.fsum(step_dgs)
    tol = WITNESS_THERMO_RT_TOL * max(1.0, abs(lumped_dg))
    if abs(witness_dg - lumped_dg) > tol:
        diff_dg = abs(witness_dg - lumped_dg)
        raise ConfigError(
            f"{LAW_ID}: reaction {name}'s lumped_elementary_witness thermodynamic sum "
            f"delta_g_RT={witness_dg:.12g} does not match the lumped reaction's "
            f"delta_g_RT={lumped_dg:.12g} (|diff|={diff_dg:.3e} > tol={tol:.3e})"
        )
    return LumpedElementaryWitness(tuple(steps), max_mol, intermediates)


def _witness_to_dict(witness):
    steps = []
    for st in witness.steps:
        entry = {
            "id": st.id,
            "reactants": dict(sorted(st.reactants, key=lambda item: item[0])),
            "products": dict(sorted(st.products, key=lambda item: item[0])),
        }
        if st.standard_delta_g_RT is not None:
            entry["standard_delta_g_RT"] = st.standard_delta_g_RT
        else:
            entry["equilibrium_constant"] = st.equilibrium_constant
        steps.append(entry)
    out = {"steps": steps, "max_elementary_molecularity": witness.max_elementary_molecularity}
    if witness.intermediates:
        out["intermediates"] = list(witness.intermediates)
    return out


def _parse_team_shift(raw, listed, what, signal_defaults=None):
    if not isinstance(raw, dict) or raw.get("kind") not in TEAM_SHIFT_KINDS:
        raise ConfigError(
            f"{LAW_ID}: {what}'s shift kind must be one of " + ", ".join(TEAM_SHIFT_KINDS)
        )
    kind = raw["kind"]
    if kind == TEAM_SHIFT_LINEAR_FRACTION:
        _fields(raw, {"kind", "species", "gain", "scale_mM", "reference"}, f"{what} shift")
        sp = raw["species"]
        if type(sp) is not str or sp not in listed:
            raise ConfigError(f"{LAW_ID}: {what}'s shift names unknown species {sp!r}")
        return TeamShift(
            kind=kind,
            gain=_number(raw["gain"], f"{what}'s shift gain"),
            reference=_number(raw["reference"], f"{what}'s shift reference"),
            scale=_number(raw["scale_mM"], f"{what}'s shift scale_mM", low=0, strict=True),
            species=sp,
        )
    if kind == TEAM_SHIFT_RATIO:
        _fields(raw, {"kind", "species", "species_den", "gain", "reference"}, f"{what} shift")
        sp0, sp1 = raw["species"], raw["species_den"]
        for sp in (sp0, sp1):
            if type(sp) is not str or sp not in listed:
                raise ConfigError(f"{LAW_ID}: {what}'s shift names unknown species {sp!r}")
        return TeamShift(
            kind=kind,
            gain=_number(raw["gain"], f"{what}'s shift gain"),
            reference=_number(raw["reference"], f"{what}'s shift reference"),
            species=sp0,
            species_den=sp1,
        )
    if kind in (TEAM_SHIFT_PMF_LOGISTIC, TEAM_SHIFT_PMF_TANH):
        keys = {"kind", "gain", "reference_mV", "scale_mV"}
        for opt in ("signal_id", "default_pmf_mV", "proton_sensor"):
            if opt in raw:
                keys.add(opt)
        _fields(raw, keys, f"{what} shift")
        ref_mV = _number(raw["reference_mV"], f"{what}'s shift reference_mV")
        scale_mV = _number(raw["scale_mV"], f"{what}'s shift scale_mV", low=0, strict=True)
        gain = _number(raw["gain"], f"{what}'s shift gain")
        sig_id = identifier(raw.get("signal_id", "pmf_mV"))
        default_pmf = (
            _number(raw["default_pmf_mV"], f"{what}'s shift default_pmf_mV")
            if "default_pmf_mV" in raw
            else ref_mV
        )
        if signal_defaults is not None:
            if sig_id in signal_defaults and signal_defaults[sig_id] != default_pmf:
                raise ConfigError(
                    f"{LAW_ID}: conflicting default values for signal_id {sig_id!r} "
                    f"({signal_defaults[sig_id]} vs {default_pmf})"
                )
            signal_defaults[sig_id] = default_pmf
        sb = sf = ph = None
        thermal_mV = 0.0
        ref_h = 1.0
        if "proton_sensor" in raw and raw["proton_sensor"] is not None:
            ps = raw["proton_sensor"]
            _fields(
                ps,
                {
                    "sensor_bound_species",
                    "sensor_free_species",
                    "proton_species",
                    "thermal_mV",
                    "reference_proton_mM",
                },
                f"{what} proton_sensor",
            )
            sb = ps["sensor_bound_species"]
            sf = ps["sensor_free_species"]
            ph = ps["proton_species"]
            for sp in (sb, sf, ph):
                if type(sp) is not str or sp not in listed:
                    raise ConfigError(
                        f"{LAW_ID}: {what}'s proton_sensor names unknown species {sp!r}"
                    )
            thermal_mV = _number(
                ps["thermal_mV"], f"{what}'s proton_sensor thermal_mV", low=0, strict=True
            )
            ref_h = _number(
                ps["reference_proton_mM"],
                f"{what}'s proton_sensor reference_proton_mM",
                low=0,
                strict=True,
            )
        return TeamShift(
            kind=kind,
            gain=gain,
            reference=ref_mV,
            scale=scale_mV,
            signal_id=sig_id,
            default_value=default_pmf,
            sensor_bound_species=sb,
            sensor_free_species=sf,
            proton_species=ph,
            thermal_mV=thermal_mV,
            reference_proton_mM=ref_h,
        )
    # TEAM_SHIFT_EXTERNAL_SIGNAL
    keys = {"kind", "signal_id", "gain"}
    for opt in ("reference", "default_value"):
        if opt in raw:
            keys.add(opt)
    _fields(raw, keys, f"{what} shift")
    sig_id = identifier(raw["signal_id"])
    default_val = _number(raw.get("default_value", 0.0), f"{what}'s shift default_value")
    if signal_defaults is not None:
        if sig_id in signal_defaults and signal_defaults[sig_id] != default_val:
            raise ConfigError(
                f"{LAW_ID}: conflicting default values for signal_id {sig_id!r} "
                f"({signal_defaults[sig_id]} vs {default_val})"
            )
        signal_defaults[sig_id] = default_val
    return TeamShift(
        kind=kind,
        gain=_number(raw["gain"], f"{what}'s shift gain"),
        reference=_number(raw.get("reference", 0.0), f"{what}'s shift reference"),
        signal_id=sig_id,
        default_value=default_val,
    )


def _team_shift_to_dict(shift):
    if shift.kind == TEAM_SHIFT_LINEAR_FRACTION:
        return {
            "kind": shift.kind,
            "species": shift.species,
            "gain": shift.gain,
            "scale_mM": shift.scale,
            "reference": shift.reference,
        }
    if shift.kind == TEAM_SHIFT_RATIO:
        return {
            "kind": shift.kind,
            "species": shift.species,
            "species_den": shift.species_den,
            "gain": shift.gain,
            "reference": shift.reference,
        }
    if shift.kind in (TEAM_SHIFT_PMF_LOGISTIC, TEAM_SHIFT_PMF_TANH):
        out = {
            "kind": shift.kind,
            "gain": shift.gain,
            "reference_mV": shift.reference,
            "scale_mV": shift.scale,
            "signal_id": shift.signal_id,
            "default_pmf_mV": shift.default_value,
        }
        if shift.sensor_bound_species is not None:
            out["proton_sensor"] = {
                "sensor_bound_species": shift.sensor_bound_species,
                "sensor_free_species": shift.sensor_free_species,
                "proton_species": shift.proton_species,
                "thermal_mV": shift.thermal_mV,
                "reference_proton_mM": shift.reference_proton_mM,
            }
        return out
    return {
        "kind": shift.kind,
        "signal_id": shift.signal_id,
        "gain": shift.gain,
        "reference": shift.reference,
        "default_value": shift.default_value,
    }


def _ensemble_mean_channel(ensemble):
    return ensemble.mean_channel if ensemble.mean_channel is not None else f"{ensemble.id}_mean"


def _parse_team_ensemble(
    raw, listed, seen_channels, seen_ensemble_ids, what, signal_defaults=None
):
    if not isinstance(raw, dict):
        raise ConfigError(f"{LAW_ID}: {what} must be a mapping")
    keys = {"id", "teams", "mixture"}
    for opt in ("team_gain", "shared_shifts", "logit_shifts", "mean_channel"):
        if opt in raw:
            keys.add(opt)
    _fields(raw, keys, what)
    eid = identifier(raw["id"])
    if eid in seen_ensemble_ids:
        raise ConfigError(f"{LAW_ID}: duplicate collective team ensemble id {eid!r}")
    seen_ensemble_ids.add(eid)
    teams_raw = raw["teams"]
    if type(teams_raw) is not list or not teams_raw:
        raise ConfigError(
            f"{LAW_ID}: collective team ensemble {eid!r} requires a non-empty teams list"
        )
    teams = []
    team_ids = []
    abundances = []
    for t_raw in teams_raw:
        if not isinstance(t_raw, dict):
            raise ConfigError(f"{LAW_ID}: team entries in {eid!r} must be mappings")
        t_keys = {
            "id",
            "abundance",
            "rest_logit",
            "site_logit",
            "setpoint",
            "total_scale_mM",
            "species_weights",
        }
        if "shifts" in t_raw:
            t_keys.add("shifts")
        _fields(t_raw, t_keys, f"team channel in {eid}")
        tid = identifier(t_raw["id"])
        if tid in seen_channels or tid in team_ids:
            raise ConfigError(f"{LAW_ID}: duplicate team activity channel id {tid!r}")
        team_ids.append(tid)
        abund = _number(t_raw["abundance"], f"team {tid!r}'s abundance", low=0)
        abundances.append(abund)
        rest_logit = _number(t_raw["rest_logit"], f"team {tid!r}'s rest_logit")
        site_logit = _number(t_raw["site_logit"], f"team {tid!r}'s site_logit")
        setpoint = _number(t_raw["setpoint"], f"team {tid!r}'s setpoint")
        total_scale = _number(
            t_raw["total_scale_mM"], f"team {tid!r}'s total_scale_mM", low=0, strict=True
        )
        sw_raw = t_raw["species_weights"]
        if not isinstance(sw_raw, dict):
            raise ConfigError(
                f"{LAW_ID}: team {tid!r}'s species_weights must be a mapping {{species: weight}}"
            )
        sw_pairs = []
        for sp, w_val in sw_raw.items():
            if sp not in listed:
                raise ConfigError(
                    f"{LAW_ID}: team {tid!r}'s species_weights names unknown species {sp!r}"
                )
            sw_pairs.append((sp, _number(w_val, f"team {tid!r}'s weight for {sp!r}")))
        sw_pairs.sort(key=lambda item: item[0])
        shifts_raw = t_raw.get("shifts", [])
        if type(shifts_raw) is not list:
            raise ConfigError(f"{LAW_ID}: team {tid!r}'s shifts must be a list")
        shifts = tuple(
            _parse_team_shift(s, listed, f"team {tid}", signal_defaults=signal_defaults)
            for s in shifts_raw
        )
        teams.append(
            TeamChannel(
                tid,
                abund,
                rest_logit,
                site_logit,
                setpoint,
                total_scale,
                tuple(sw_pairs),
                shifts,
            )
        )
    if abs(math.fsum(abundances) - 1.0) > 1e-9:
        raise ConfigError(
            f"{LAW_ID}: collective team ensemble {eid!r} team abundances must sum to 1.0 "
            f"(got {math.fsum(abundances):.12g})"
        )
    n_teams = len(teams)
    mix_raw = raw["mixture"]
    if type(mix_raw) is not list or len(mix_raw) != n_teams:
        raise ConfigError(
            f"{LAW_ID}: collective team ensemble {eid!r}'s mixture must be a {n_teams}x{n_teams} "
            "matrix"
        )
    mix_rows = []
    for r_i, row_raw in enumerate(mix_raw):
        if type(row_raw) is not list or len(row_raw) != n_teams:
            raise ConfigError(
                f"{LAW_ID}: collective team ensemble {eid!r}'s mixture row {r_i} must have length "
                f"{n_teams}"
            )
        mix_rows.append(
            tuple(
                _number(v, f"ensemble {eid!r}'s mixture[{r_i},{c_i}]")
                for c_i, v in enumerate(row_raw)
            )
        )
    team_gain = _number(raw.get("team_gain", 1.0), f"ensemble {eid!r}'s team_gain")
    shared_raw = raw.get("shared_shifts", [])
    if type(shared_raw) is not list:
        raise ConfigError(f"{LAW_ID}: ensemble {eid!r}'s shared_shifts must be a list")
    shared_shifts = tuple(
        _parse_team_shift(s, listed, f"ensemble {eid}", signal_defaults=signal_defaults)
        for s in shared_raw
    )
    logit_raw = raw.get("logit_shifts", [])
    if type(logit_raw) is not list:
        raise ConfigError(f"{LAW_ID}: ensemble {eid!r}'s logit_shifts must be a list")
    logit_shifts = tuple(
        _parse_team_shift(s, listed, f"ensemble {eid}", signal_defaults=signal_defaults)
        for s in logit_raw
    )
    if "mean_channel" in raw:
        mean_ch_decl = identifier(raw["mean_channel"])
    else:
        mean_ch_decl = None
    mean_ch = mean_ch_decl if mean_ch_decl is not None else f"{eid}_mean"
    if mean_ch in seen_channels or mean_ch in team_ids:
        raise ConfigError(f"{LAW_ID}: duplicate team activity channel id {mean_ch!r}")
    seen_channels.update(team_ids)
    seen_channels.add(mean_ch)
    return CollectiveTeamEnsemble(
        eid,
        tuple(teams),
        tuple(mix_rows),
        team_gain,
        shared_shifts,
        logit_shifts,
        mean_ch_decl,
    )


def _ensemble_to_dict(ens):
    out = {
        "id": ens.id,
        "teams": [
            {
                "id": t.id,
                "abundance": t.abundance,
                "rest_logit": t.rest_logit,
                "site_logit": t.site_logit,
                "setpoint": t.setpoint,
                "total_scale_mM": t.total_scale_mM,
                "species_weights": dict(sorted(t.species_weights, key=lambda item: item[0])),
                **({"shifts": [_team_shift_to_dict(s) for s in t.shifts]} if t.shifts else {}),
            }
            for t in ens.teams
        ],
        "mixture": [list(r) for r in ens.mixture],
        "team_gain": ens.team_gain,
    }
    if ens.shared_shifts:
        out["shared_shifts"] = [_team_shift_to_dict(s) for s in ens.shared_shifts]
    if ens.logit_shifts:
        out["logit_shifts"] = [_team_shift_to_dict(s) for s in ens.logit_shifts]
    if ens.mean_channel is not None:
        out["mean_channel"] = ens.mean_channel
    return out


def _parse_workload_terms(raw, listed, what):
    if type(raw) is not list or not raw:
        raise ConfigError(f"{LAW_ID}: {what} requires a non-empty list of demand terms")
    out = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise ConfigError(f"{LAW_ID}: {what} term must be a mapping")
        keys = {"species", "demand"}
        if "cofactor" in entry:
            keys.add("cofactor")
        _fields(entry, keys, f"{what} term")
        sp = entry["species"]
        if type(sp) is not str or sp not in listed:
            raise ConfigError(f"{LAW_ID}: {what} names unknown species {sp!r}")
        demand = _number(entry["demand"], f"{what}'s demand for {sp!r}", low=0)
        cof = entry.get("cofactor", None)
        if cof is not None and (type(cof) is not str or cof not in listed):
            raise ConfigError(f"{LAW_ID}: {what} names unknown cofactor species {cof!r}")
        out.append(WorkloadTerm(sp, demand, cof))
    return tuple(out)


def _parse_workload_classes(raw, listed):
    if type(raw) is not list or not raw:
        raise ConfigError(f"{LAW_ID}: workload_classes, where given, must be a non-empty list")
    out = []
    seen = set()
    for entry in raw:
        _fields(entry, {"id", "budget", "half", "terms"}, "workload class")
        cid = identifier(entry["id"])
        if cid in seen:
            raise ConfigError(f"{LAW_ID}: duplicate workload class id {cid!r}")
        seen.add(cid)
        budget = _number(entry["budget"], f"workload class {cid!r}'s budget", low=0, strict=True)
        half = _number(entry["half"], f"workload class {cid!r}'s half", low=0, strict=True)
        terms = _parse_workload_terms(entry["terms"], listed, f"workload class {cid!r}")
        out.append(WorkloadClass(cid, budget, half, terms))
    return tuple(out)


def _workload_class_to_dict(wc):
    return {
        "id": wc.id,
        "budget": wc.budget,
        "half": wc.half,
        "terms": [
            {
                "species": t.species,
                "demand": t.demand,
                **({"cofactor": t.cofactor} if t.cofactor is not None else {}),
            }
            for t in wc.terms
        ],
    }


def _parse_modifiers(
    raw,
    listed,
    name,
    law,
    top_channels,
    top_team_only,
    seen_channels,
    seen_ensemble_ids,
    workload_class_ids,
    motor_shaft_count,
    shaft_defaults,
    signal_defaults,
):
    if type(raw) is not list:
        raise ConfigError(f"{LAW_ID}: reaction {name}'s modifiers must be an explicit list")
    if raw and law != PASSIVE_SATURABLE_LAW:
        raise ConfigError(
            f"{LAW_ID}: reaction {name} uses {law}; constitutive modifiers are admitted on "
            f"{PASSIVE_SATURABLE_LAW} only"
        )
    if not raw:
        return ()
    # Pass 1: parse any inline team ensembles on this reaction so sibling rational_activity_factor
    # modifiers on the same reaction can reference them regardless of list order. Global uniqueness
    # is enforced via seen_channels while reaction-local visibility stays scoped to local_channels.
    local_channels = set(top_channels)
    local_team_only = set(top_team_only)
    inline_by_pos = {}
    for idx, entry in enumerate(raw):
        if not isinstance(entry, dict) or entry.get("kind") not in MODIFIER_KINDS:
            raise ConfigError(
                f"{LAW_ID}: reaction {name}'s modifier kind must be one of "
                + ", ".join(MODIFIER_KINDS)
            )
        if entry["kind"] == MOD_COLLECTIVE_TEAM and "ensemble" in entry:
            ens = _parse_team_ensemble(
                entry["ensemble"],
                listed,
                seen_channels,
                seen_ensemble_ids,
                f"reaction {name} inline collective_team_activity ensemble",
                signal_defaults=signal_defaults,
            )
            local_channels.update(t.id for t in ens.teams)
            local_channels.add(_ensemble_mean_channel(ens))
            local_team_only.update(t.id for t in ens.teams)
            inline_by_pos[idx] = ens

    out = []
    for idx, entry in enumerate(raw):
        kind = entry["kind"]
        if kind == MOD_COLLECTIVE_TEAM:
            keys = {"kind"}
            for opt in ("channel", "mode", "weights", "ensemble"):
                if opt in entry:
                    keys.add(opt)
            _fields(entry, keys, f"reaction {name} {MOD_COLLECTIVE_TEAM} modifier")
            ens = inline_by_pos.get(idx)
            mode = entry.get("mode", "active")
            if mode not in TEAM_ACTIVITY_MODES:
                raise ConfigError(
                    f"{LAW_ID}: reaction {name}'s {MOD_COLLECTIVE_TEAM} mode must be one of "
                    + ", ".join(TEAM_ACTIVITY_MODES)
                    + f" (got {mode!r})"
                )
            if mode == "weighted":
                if "channel" in entry:
                    raise ConfigError(
                        f"{LAW_ID}: reaction {name}'s {MOD_COLLECTIVE_TEAM} weighted mode takes "
                        "'weights', not 'channel'"
                    )
                w_raw = entry.get("weights")
                if not isinstance(w_raw, dict) or not w_raw:
                    raise ConfigError(
                        f"{LAW_ID}: reaction {name}'s {MOD_COLLECTIVE_TEAM} weighted mode "
                        "requires a non-empty 'weights' mapping"
                    )
                w_pairs = []
                for ch_id, w_val in w_raw.items():
                    if ch_id not in local_team_only:
                        raise ConfigError(
                            f"{LAW_ID}: reaction {name}'s {MOD_COLLECTIVE_TEAM} weighted mode "
                            f"names unknown team channel {ch_id!r}"
                        )
                    w_pairs.append(
                        (ch_id, _number(w_val, f"reaction {name}'s team weight {ch_id!r}", low=0))
                    )
                w_pairs.sort(key=lambda item: item[0])
                if math.fsum(w for _, w in w_pairs) <= 0.0:
                    raise ConfigError(
                        f"{LAW_ID}: reaction {name}'s {MOD_COLLECTIVE_TEAM} weights must sum to > 0"
                    )
                out.append(
                    ConstitutiveModifier(
                        kind=kind,
                        mode=mode,
                        weights=tuple(w_pairs),
                        inline_ensemble=ens,
                    )
                )
            else:
                if "weights" in entry:
                    raise ConfigError(
                        f"{LAW_ID}: reaction {name}'s {MOD_COLLECTIVE_TEAM} {mode!r} mode does "
                        "not accept 'weights'"
                    )
                if "channel" in entry:
                    ch = entry["channel"]
                else:
                    if ens is None:
                        raise ConfigError(
                            f"{LAW_ID}: reaction {name}'s {MOD_COLLECTIVE_TEAM} modifier requires "
                            "a declared 'channel' or inline 'ensemble'"
                        )
                    ch = _ensemble_mean_channel(ens)
                if type(ch) is not str or ch not in local_channels:
                    raise ConfigError(
                        f"{LAW_ID}: reaction {name}'s {MOD_COLLECTIVE_TEAM} references unknown "
                        f"team channel {ch!r}"
                    )
                out.append(
                    ConstitutiveModifier(
                        kind=kind,
                        channel=ch,
                        mode=mode,
                        inline_ensemble=ens,
                    )
                )
        elif kind == MOD_WORKLOAD_COMPETITION:
            if "class_id" in entry:
                _fields(entry, {"kind", "class_id"}, f"reaction {name} {MOD_WORKLOAD_COMPETITION}")
                cid = entry["class_id"]
                if type(cid) is not str or cid not in workload_class_ids:
                    raise ConfigError(
                        f"{LAW_ID}: reaction {name}'s {MOD_WORKLOAD_COMPETITION} references "
                        f"unknown workload class {cid!r}"
                    )
                out.append(ConstitutiveModifier(kind=kind, class_id=cid))
            else:
                keys = {"kind", "budget", "half", "terms"}
                if "reaction_class" in entry:
                    keys.add("reaction_class")
                _fields(entry, keys, f"reaction {name} {MOD_WORKLOAD_COMPETITION}")
                budget = _number(
                    entry["budget"], f"reaction {name}'s workload budget", low=0, strict=True
                )
                half = _number(
                    entry["half"], f"reaction {name}'s workload half", low=0, strict=True
                )
                terms = _parse_workload_terms(
                    entry["terms"], listed, f"reaction {name}'s {MOD_WORKLOAD_COMPETITION}"
                )
                rcls = identifier(entry["reaction_class"]) if "reaction_class" in entry else None
                out.append(
                    ConstitutiveModifier(
                        kind=kind,
                        budget=budget,
                        half=half,
                        terms=terms,
                        reaction_class=rcls,
                    )
                )
        elif kind == MOD_RATIONAL_ACTIVITY:
            keys = {"kind", "channel", "half_saturation", "reference_activity"}
            if "mode" in entry:
                keys.add("mode")
            _fields(entry, keys, f"reaction {name} {MOD_RATIONAL_ACTIVITY}")
            ch = entry["channel"]
            if type(ch) is not str or ch not in local_channels:
                raise ConfigError(
                    f"{LAW_ID}: reaction {name}'s {MOD_RATIONAL_ACTIVITY} references unknown team "
                    f"channel {ch!r}"
                )
            k_val = _number(
                entry["half_saturation"],
                f"reaction {name}'s {MOD_RATIONAL_ACTIVITY} half_saturation",
                low=0,
                strict=True,
            )
            a_ref = _fraction_closed(
                entry["reference_activity"],
                f"reaction {name}'s {MOD_RATIONAL_ACTIVITY} reference_activity",
            )
            mode = entry.get("mode", "active")
            if mode not in RATIONAL_ACTIVITY_MODES:
                raise ConfigError(
                    f"{LAW_ID}: reaction {name}'s {MOD_RATIONAL_ACTIVITY} mode must be one of "
                    + ", ".join(RATIONAL_ACTIVITY_MODES)
                    + f" (got {mode!r})"
                )
            out.append(
                ConstitutiveModifier(
                    kind=kind,
                    channel=ch,
                    mode=mode,
                    half_saturation=k_val,
                    reference_activity=a_ref,
                )
            )
        elif kind == MOD_POWER_BINDING:
            _fields(
                entry,
                {"kind", "species", "reference_mM", "exponent"},
                f"reaction {name} {MOD_POWER_BINDING}",
            )
            sp = entry["species"]
            if type(sp) is not str or sp not in listed:
                raise ConfigError(
                    f"{LAW_ID}: reaction {name}'s {MOD_POWER_BINDING} names unknown species {sp!r}"
                )
            x_ref = _number(
                entry["reference_mM"],
                f"reaction {name}'s {MOD_POWER_BINDING} reference_mM",
                low=0,
                strict=True,
            )
            exp_m = entry["exponent"]
            if type(exp_m) is not int or exp_m < 1:
                raise ConfigError(
                    f"{LAW_ID}: reaction {name}'s {MOD_POWER_BINDING} exponent must be a positive "
                    f"integer >= 1 (got {exp_m!r})"
                )
            if exp_m > (1 << 63) - 1:
                raise ConfigError(
                    f"{LAW_ID}: reaction {name}'s {MOD_POWER_BINDING} exponent exceeds int64 range "
                    f"(got {exp_m!r})"
                )
            out.append(
                ConstitutiveModifier(kind=kind, species=sp, reference_mM=x_ref, exponent=exp_m)
            )
        elif kind == MOD_DISCRETE_MOTOR_GATE:
            keys = {"kind", "shaft"}
            for opt in ("mode", "cw_access", "release_fraction", "default_cw"):
                if opt in entry:
                    keys.add(opt)
            _fields(entry, keys, f"reaction {name} {MOD_DISCRETE_MOTOR_GATE}")
            shaft = entry["shaft"]
            if type(shaft) is not int or shaft < 0:
                raise ConfigError(
                    f"{LAW_ID}: reaction {name}'s {MOD_DISCRETE_MOTOR_GATE} shaft must be a "
                    f"non-negative integer (got {shaft!r})"
                )
            if motor_shaft_count is not None and shaft >= motor_shaft_count:
                raise ConfigError(
                    f"{LAW_ID}: reaction {name}'s {MOD_DISCRETE_MOTOR_GATE} shaft {shaft} is out "
                    f"of range for motor_shaft_count={motor_shaft_count}"
                )
            mode = entry.get("mode", "cw_access")
            if mode not in MOTOR_GATE_MODES:
                raise ConfigError(
                    f"{LAW_ID}: reaction {name}'s {MOD_DISCRETE_MOTOR_GATE} mode must be one of "
                    + ", ".join(MOTOR_GATE_MODES)
                    + f" (got {mode!r})"
                )
            cw_acc = _fraction_closed(
                entry.get("cw_access", 1.0),
                f"reaction {name}'s {MOD_DISCRETE_MOTOR_GATE} cw_access",
            )
            rel_frac = _fraction_closed(
                entry.get("release_fraction", 0.0),
                f"reaction {name}'s {MOD_DISCRETE_MOTOR_GATE} release_fraction",
            )
            raw_def = entry.get("default_cw", 0)
            if type(raw_def) is bool:
                def_cw = 1 if raw_def else 0
            elif type(raw_def) is int and raw_def in (0, 1):
                def_cw = raw_def
            else:
                raise ConfigError(
                    f"{LAW_ID}: reaction {name}'s {MOD_DISCRETE_MOTOR_GATE} default_cw must be "
                    f"binary 0/1 or bool (got {raw_def!r})"
                )
            if shaft in shaft_defaults and shaft_defaults[shaft] != def_cw:
                raise ConfigError(
                    f"{LAW_ID}: conflicting default_cw values for shaft {shaft} "
                    f"({shaft_defaults[shaft]} vs {def_cw})"
                )
            shaft_defaults[shaft] = def_cw
            out.append(
                ConstitutiveModifier(
                    kind=kind,
                    mode=mode,
                    shaft=shaft,
                    cw_access=cw_acc,
                    release_fraction=rel_frac,
                    default_cw=def_cw,
                )
            )
        else:  # MOD_PRECURSOR_RENEWAL
            _fields(entry, {"kind", "precursors"}, f"reaction {name} {MOD_PRECURSOR_RENEWAL}")
            pre_raw = entry["precursors"]
            if type(pre_raw) is not list or not pre_raw:
                raise ConfigError(
                    f"{LAW_ID}: reaction {name}'s {MOD_PRECURSOR_RENEWAL} requires a non-empty "
                    "precursors list"
                )
            pre_terms = []
            for p_item in pre_raw:
                _fields(
                    p_item,
                    {"species", "scale_mM", "half_saturation_mM", "exponent"},
                    f"reaction {name} precursor term",
                )
                sp = p_item["species"]
                if type(sp) is not str or sp not in listed:
                    raise ConfigError(
                        f"{LAW_ID}: reaction {name}'s {MOD_PRECURSOR_RENEWAL} names unknown "
                        f"species {sp!r}"
                    )
                p_scale = _number(
                    p_item["scale_mM"],
                    f"reaction {name}'s precursor {sp!r} scale_mM",
                    low=0,
                    strict=True,
                )
                k_i = _number(
                    p_item["half_saturation_mM"],
                    f"reaction {name}'s precursor {sp!r} half_saturation_mM",
                    low=0,
                    strict=True,
                )
                n_i = _number(
                    p_item["exponent"],
                    f"reaction {name}'s precursor {sp!r} exponent",
                    low=0,
                    strict=True,
                )
                pre_terms.append(PrecursorTerm(sp, p_scale, k_i, n_i))
            out.append(ConstitutiveModifier(kind=kind, precursors=tuple(pre_terms)))
    return tuple(out)


def _modifier_to_dict(mod):
    if mod.kind == MOD_COLLECTIVE_TEAM:
        out = {"kind": mod.kind, "mode": mod.mode}
        if mod.mode == "weighted":
            out["weights"] = dict(sorted(mod.weights, key=lambda item: item[0]))
        else:
            out["channel"] = mod.channel
        if mod.inline_ensemble is not None:
            out["ensemble"] = _ensemble_to_dict(mod.inline_ensemble)
        return out
    if mod.kind == MOD_WORKLOAD_COMPETITION:
        if mod.class_id is not None:
            return {"kind": mod.kind, "class_id": mod.class_id}
        out = {
            "kind": mod.kind,
            "budget": mod.budget,
            "half": mod.half,
            "terms": [
                {
                    "species": t.species,
                    "demand": t.demand,
                    **({"cofactor": t.cofactor} if t.cofactor is not None else {}),
                }
                for t in mod.terms
            ],
        }
        if mod.reaction_class is not None:
            out["reaction_class"] = mod.reaction_class
        return out
    if mod.kind == MOD_RATIONAL_ACTIVITY:
        return {
            "kind": mod.kind,
            "channel": mod.channel,
            "mode": mod.mode,
            "half_saturation": mod.half_saturation,
            "reference_activity": mod.reference_activity,
        }
    if mod.kind == MOD_POWER_BINDING:
        return {
            "kind": mod.kind,
            "species": mod.species,
            "reference_mM": mod.reference_mM,
            "exponent": mod.exponent,
        }
    if mod.kind == MOD_DISCRETE_MOTOR_GATE:
        out = {
            "kind": mod.kind,
            "shaft": mod.shaft,
            "mode": mod.mode,
            "cw_access": mod.cw_access,
            "release_fraction": mod.release_fraction,
        }
        if mod.default_cw:
            out["default_cw"] = mod.default_cw
        return out
    return {
        "kind": mod.kind,
        "precursors": [
            {
                "species": t.species,
                "scale_mM": t.scale_mM,
                "half_saturation_mM": t.half_saturation_mM,
                "exponent": t.exponent,
            }
            for t in mod.precursors
        ],
    }


def _law_keys(raw, law):
    """The law's parameter keys; catalysed laws' rate key follows their catalyst (ruling Q8)."""
    if law not in (MICHAELIS_MENTEN, PASSIVE_SATURABLE_LAW):
        return LAW_KEYS[law]
    if "catalyst" not in raw:
        raise ConfigError(
            f"{LAW_ID}: a {law} reaction declares its catalyst (a listed species, or null)"
        )
    catalysed = raw["catalyst"] is not None
    key, other = (CATALYTIC_RATE, MAX_RATE) if catalysed else (MAX_RATE, CATALYTIC_RATE)
    if other in raw:
        if law == MICHAELIS_MENTEN:
            raise ConfigError(
                f"{LAW_ID}: michaelis_menten reaction {raw.get('id')!r} "
                + (
                    "declares a catalyst, so its rate is catalytic_rate_per_s (k_cat, 1/s: J = V "
                    "k_cat c_E c_S / (K_M + c_S)), not max_rate_mM_per_s"
                    if catalysed
                    else "declares no catalyst, so its rate is max_rate_mM_per_s (V_max, mM/s: "
                    "J = V V_max c_S / (K_M + c_S)), not catalytic_rate_per_s"
                )
            )
        raise ConfigError(
            f"{LAW_ID}: {PASSIVE_SATURABLE_LAW} reaction {raw.get('id')!r} "
            + (
                "declares a catalyst, so its rate is catalytic_rate_per_s (k_cat, 1/s), not "
                "max_rate_mM_per_s"
                if catalysed
                else "declares no catalyst, so its rate is max_rate_mM_per_s (V_max, mM/s), not "
                "catalytic_rate_per_s"
            )
        )
    if law == PASSIVE_SATURABLE_LAW:
        ext = {"catalyst", "saturation_mM", "denominator", "affinity_share", key}
        if "modifiers" in raw:
            ext.add("modifiers")
        if "lumped_elementary_witness" in raw:
            ext.add("lumped_elementary_witness")
        return ext
    return {"catalyst", "saturation_mM", key}


def _reaction(
    raw,
    base,
    species,
    *,
    top_channels=frozenset(),
    top_team_only=frozenset(),
    seen_channels=None,
    seen_ensemble_ids=None,
    workload_class_ids=frozenset(),
    motor_shaft_count=None,
    shaft_defaults=None,
    signal_defaults=None,
):
    listed = {s.identity.id for s in species}
    mu_by_name = {s.identity.id: float(s.standard_mu_RT) for s in species}
    if not isinstance(raw, dict) or raw.get("law") not in LAWS:
        raise ConfigError(f"{LAW_ID}: a reaction's law is one of " + ", ".join(LAWS))
    law = raw["law"]
    if law != PASSIVE_SATURABLE_LAW:
        if "modifiers" in raw:
            raise ConfigError(
                f"{LAW_ID}: reaction {raw.get('id')!r} uses {law}; constitutive modifiers are "
                f"admitted on {PASSIVE_SATURABLE_LAW} only"
            )
        if "lumped_elementary_witness" in raw:
            raise ConfigError(
                f"{LAW_ID}: reaction {raw.get('id')!r} uses {law}; lumped_elementary_witness is "
                f"admitted on {PASSIVE_SATURABLE_LAW} only"
            )
    _fields(raw, REACTION_KEYS | _law_keys(raw, law), f"{law} reaction")
    name = identifier(raw["id"])
    sites, routes = _sites(raw["sites"], base, name)
    reactants = _side(raw["reactants"], listed, name, "reactants")
    products = _side(raw["products"], listed, name, "products")
    factors = _factors(raw["factors"], listed, name, law)
    valence = dict(zip(base.model.species_ids, base.model.valence, strict=True))
    kind = _kind(reactants, products, species, name, valence)
    alpha, beta = sum(c for _, c in reactants), sum(c for _, c in products)
    catalyst, saturation = None, None
    saturation_map, denominator, affinity_share = (), None, 1
    modifiers, witness = (), None
    if law == PASSIVE_LAW:
        if kind != "closed":
            raise ConfigError(
                f"{LAW_ID}: passive reaction {name} must be closed in its declared moieties (an "
                "open passive reaction needs a chemostat, a later door)"
            )
        if alpha > MAX_MOLECULARITY or beta > MAX_MOLECULARITY:
            raise ConfigError(
                f"{LAW_ID}: passive reaction {name} has molecularity above {MAX_MOLECULARITY} "
                "(each direction is an elementary step)"
            )
        rate = _number(
            raw["forward_rate_per_s"], f"{name}'s forward_rate_per_s", low=0, strict=True
        )
    elif law == PASSIVE_SATURABLE_LAW:
        if kind != "closed":
            raise ConfigError(
                f"{LAW_ID}: passive reaction {name} must be closed in its declared moieties (an "
                "open passive reaction needs a chemostat, a later door)"
            )
        if not reactants or not products:
            raise ConfigError(
                f"{LAW_ID}: passive reaction {name} requires non-empty reactants and products"
            )
        if alpha > EXTENDED_MAX_MOLECULARITY or beta > EXTENDED_MAX_MOLECULARITY:
            raise ConfigError(
                f"{LAW_ID}: passive reaction {name} has side molecularity above "
                f"{EXTENDED_MAX_MOLECULARITY} (reactants={alpha}, products={beta})"
            )
        reactants = tuple(sorted(reactants, key=lambda item: item[0]))
        products = tuple(sorted(products, key=lambda item: item[0]))
        catalyst = raw["catalyst"]
        if catalyst is not None:
            if type(catalyst) is not str or catalyst not in listed:
                raise ConfigError(
                    f"{LAW_ID}: reaction {name}'s catalyst {catalyst!r} is not a listed species"
                )
            if any(catalyst == s for s, _ in (*reactants, *products)):
                raise ConfigError(
                    f"{LAW_ID}: reaction {name}'s catalyst is read, never written (it is not a "
                    "reactant or a product)"
                )
        key = CATALYTIC_RATE if catalyst is not None else MAX_RATE
        rate = _number(raw[key], f"{name}'s {key}", low=0, strict=True)
        denominator = raw["denominator"]
        if denominator not in DENOMINATORS:
            raise ConfigError(
                f"{LAW_ID}: reaction {name}'s denominator must be one of "
                + ", ".join(DENOMINATORS)
                + f" (got {denominator!r})"
            )
        affinity_share = raw["affinity_share"]
        if type(affinity_share) is not int or not (1 <= affinity_share <= MAX_AFFINITY_SHARE):
            raise ConfigError(
                f"{LAW_ID}: reaction {name}'s affinity_share must be an integer in "
                f"[1, {MAX_AFFINITY_SHARE}] (got {affinity_share!r})"
            )
        raw_sat = raw["saturation_mM"]
        if not isinstance(raw_sat, dict):
            raise ConfigError(
                f"{LAW_ID}: reaction {name}'s saturation_mM must be a mapping {{species: K_M}}"
            )
        participating = {s for s, _ in (*reactants, *products)}
        sat_pairs = []
        for sp, km_val in raw_sat.items():
            if sp not in participating:
                raise ConfigError(
                    f"{LAW_ID}: reaction {name}'s saturation_mM names {sp!r}, which does not "
                    "participate as a reactant or product"
                )
            sat_pairs.append(
                (sp, _number(km_val, f"{name}'s saturation_mM[{sp!r}]", low=0, strict=True))
            )
        sat_pairs.sort(key=lambda item: item[0])
        saturation_map = tuple(sat_pairs)
        if "lumped_elementary_witness" in raw and raw["lumped_elementary_witness"] is not None:
            witness = _parse_lumped_witness(
                raw["lumped_elementary_witness"], listed, mu_by_name, reactants, products, name
            )
        if "modifiers" in raw:
            modifiers = _parse_modifiers(
                raw["modifiers"],
                listed,
                name,
                law,
                top_channels,
                top_team_only,
                set(top_channels) if seen_channels is None else seen_channels,
                set() if seen_ensemble_ids is None else seen_ensemble_ids,
                workload_class_ids,
                motor_shaft_count,
                {} if shaft_defaults is None else shaft_defaults,
                {} if signal_defaults is None else signal_defaults,
            )
    elif law == MASS_ACTION:
        if alpha > MAX_MOLECULARITY:
            raise ConfigError(
                f"{LAW_ID}: reaction {name} has molecularity above {MAX_MOLECULARITY} (orders 0 to "
                "3; cooperativity enters through Hill factors)"
            )
        rate = _number(raw["rate_constant"], f"{name}'s rate_constant", low=0)
    else:
        if len(reactants) != 1 or reactants[0][1] != 1:
            raise ConfigError(
                f"{LAW_ID}: michaelis_menten reaction {name} consumes one substrate S (reactants "
                "exactly {S: 1}); another reactant would be consumed without appearing in its rate"
            )
        catalyst = raw["catalyst"]
        if catalyst is not None:
            if catalyst not in listed:
                raise ConfigError(
                    f"{LAW_ID}: reaction {name}'s catalyst {catalyst!r} is not a listed species"
                )
            if any(catalyst == s for s, _ in (*reactants, *products)):
                raise ConfigError(
                    f"{LAW_ID}: reaction {name}'s catalyst is read, never written (it is not a "
                    "reactant or a product)"
                )
        key = CATALYTIC_RATE if catalyst is not None else MAX_RATE
        rate = _number(raw[key], f"{name}'s {key}", low=0)
        saturation = _number(raw["saturation_mM"], f"{name}'s saturation_mM", low=0, strict=True)
    reaction = Reaction(
        name,
        sites,
        reactants,
        products,
        law,
        rate,
        saturation,
        catalyst,
        factors,
        kind,
        saturation_map,
        denominator,
        affinity_share,
        modifiers,
        witness,
    )
    return reaction, routes


def _templates(raw, reactions):
    """FR-26's optional templates: [{template_id, multipliers: {reaction id: multiplier}}]."""
    if type(raw) is not list or not raw:
        raise ConfigError(f"{LAW_ID}: templates, where given, is a non-empty list")
    names = {r.id for r in reactions}
    out = []
    for entry in raw:
        _fields(entry, {"template_id", "multipliers"}, f"{LAW_ID} template")
        tid = identifier(entry["template_id"])
        if not isinstance(entry["multipliers"], dict) or not entry["multipliers"]:
            raise ConfigError(f"{LAW_ID}: template {tid} names its reactions' multipliers")
        rows = []
        for reaction, value in entry["multipliers"].items():
            if reaction not in names:
                raise ConfigError(f"{LAW_ID}: template {tid} names an undeclared reaction")
            rows.append((reaction, _number(value, f"{tid}'s multiplier of {reaction}", low=0)))
        out.append((tid, tuple(rows)))
    if len({tid for tid, _ in out}) != len(out):
        raise ConfigError(f"{LAW_ID}: a template is declared twice")
    return tuple(out)


def parse_reactions(raw, base):
    keys = {"law", "standard_concentration_mM", "species", "reactions"}
    for opt in ("templates", "collective_teams", "workload_classes", "motor_shaft_count"):
        if opt in raw:
            keys.add(opt)
    _fields(raw, keys, "species reactions")
    if raw["law"] != LAW_ID:
        raise ConfigError("Species reactions require law " + LAW_ID)
    c0 = _number(raw["standard_concentration_mM"], "standard_concentration_mM", low=0, strict=True)
    species = _species(raw["species"], base)
    listed = {s.identity.id for s in species}
    collective_teams = ()
    top_channels = set()
    top_team_only = set()
    seen_ensemble_ids = set()
    signal_defaults = {}
    if "collective_teams" in raw:
        ct_raw = raw["collective_teams"]
        if type(ct_raw) is not list or not ct_raw:
            raise ConfigError(f"{LAW_ID}: collective_teams, where given, must be a non-empty list")
        parsed_ct = []
        for entry in ct_raw:
            ens = _parse_team_ensemble(
                entry,
                listed,
                top_channels,
                seen_ensemble_ids,
                "collective_teams ensemble",
                signal_defaults=signal_defaults,
            )
            top_team_only.update(t.id for t in ens.teams)
            parsed_ct.append(ens)
        collective_teams = tuple(parsed_ct)
    seen_channels = set(top_channels)
    workload_classes = ()
    if "workload_classes" in raw:
        workload_classes = _parse_workload_classes(raw["workload_classes"], listed)
    workload_class_ids = {wc.id for wc in workload_classes}
    motor_shaft_count = None
    if "motor_shaft_count" in raw:
        msc = raw["motor_shaft_count"]
        if type(msc) is not int or msc < 1:
            raise ConfigError(
                f"{LAW_ID}: motor_shaft_count must be a positive integer >= 1 (got {msc!r})"
            )
        motor_shaft_count = msc
    if type(raw["reactions"]) is not list:
        raise ConfigError(f"{LAW_ID} reactions require an explicit list")
    reactions, routes = [], []
    shaft_defaults = {}
    for entry in raw["reactions"]:
        reaction, own = _reaction(
            entry,
            base,
            species,
            top_channels=top_channels,
            top_team_only=top_team_only,
            seen_channels=seen_channels,
            seen_ensemble_ids=seen_ensemble_ids,
            workload_class_ids=workload_class_ids,
            motor_shaft_count=motor_shaft_count,
            shaft_defaults=shaft_defaults,
            signal_defaults=signal_defaults,
        )
        reactions.append(reaction)
        routes += own
    if len({r.id for r in reactions}) != len(reactions):
        raise ConfigError(f"{LAW_ID}: reaction IDs are unique")
    if (collective_teams or workload_classes or motor_shaft_count is not None) and not any(
        r.law == PASSIVE_SATURABLE_LAW for r in reactions
    ):
        raise ConfigError(
            f"{LAW_ID}: collective_teams, workload_classes, and motor_shaft_count require at least "
            f"one {PASSIVE_SATURABLE_LAW} reaction"
        )
    templates = _templates(raw["templates"], reactions) if "templates" in raw else ()
    return Reactions(
        LAW_ID,
        c0,
        species,
        tuple(reactions),
        tuple(routes),
        templates,
        collective_teams,
        workload_classes,
        motor_shaft_count,
    )


def reactions_to_dict(declaration):
    if type(declaration) is not Reactions or any(
        type(r) is not Reaction for r in declaration.reactions
    ):
        raise ConfigError("Require explicit immutable species reaction declaration types")
    species = [
        dict(
            id=s.identity.id,
            moieties=None if s.moieties is None else dict(s.moieties),
            standard_mu_RT=s.standard_mu_RT,
            catalogue=None
            if s.identity.catalogue is None
            else dict(catalogue=s.identity.catalogue[0], entry=s.identity.catalogue[1]),
            evidence=s.identity.evidence,
            **({"counter_ion": True} if s.counter_ion else {}),  # Absent as before (FR-15 S1).
        )
        for s in declaration.species
    ]
    reactions = []
    for r in declaration.reactions:
        entry = dict(
            id=r.id,
            sites={k: v if v == "all" else list(v) for k, v in r.sites},
            reactants=dict(r.reactants),
            products=dict(r.products),
            law=r.law,
            factors=[
                dict(
                    law=f.law,
                    species=f.species,
                    half_saturation_mM=f.half_saturation_mM,
                    hill_coefficient=f.hill_coefficient,
                    **({"basal_fraction": f.basal_fraction} if f.basal_fraction != 0.0 else {}),
                )
                for f in r.factors
            ],
        )
        if r.law == PASSIVE_LAW:
            entry["forward_rate_per_s"] = r.rate_constant
        elif r.law == PASSIVE_SATURABLE_LAW:
            key = CATALYTIC_RATE if r.catalyst is not None else MAX_RATE
            entry.update(
                {
                    "catalyst": r.catalyst,
                    key: r.rate_constant,
                    "saturation_mM": dict(sorted(r.saturation_map, key=lambda item: item[0])),
                    "denominator": r.denominator,
                    "affinity_share": r.affinity_share,
                }
            )
            if r.modifiers:
                entry["modifiers"] = [_modifier_to_dict(m) for m in r.modifiers]
            if r.lumped_elementary_witness is not None:
                entry["lumped_elementary_witness"] = _witness_to_dict(r.lumped_elementary_witness)
        elif r.law == MASS_ACTION:
            entry["rate_constant"] = r.rate_constant
        else:
            key = CATALYTIC_RATE if r.catalyst is not None else MAX_RATE
            entry.update(
                {"catalyst": r.catalyst, key: r.rate_constant, "saturation_mM": r.saturation_mM}
            )
        reactions.append(entry)
    out = dict(
        law=declaration.law,
        standard_concentration_mM=declaration.standard_concentration_mM,
        species=species,
        reactions=reactions,
    )
    if (
        declaration.templates
    ):  # FR-26: absent when not declared, so definitions round-trip as before.
        out["templates"] = [
            dict(template_id=tid, multipliers=dict(rows)) for tid, rows in declaration.templates
        ]
    if declaration.collective_teams:
        out["collective_teams"] = [_ensemble_to_dict(e) for e in declaration.collective_teams]
    if declaration.workload_classes:
        out["workload_classes"] = [
            _workload_class_to_dict(wc) for wc in declaration.workload_classes
        ]
    if declaration.motor_shaft_count is not None:
        out["motor_shaft_count"] = declaration.motor_shaft_count
    return out


ORDER_UNITS = ("mM/s", "1/s", "1/(mM s)", "1/(mM^2 s)")  # Mass action's k by order q = 0 to 3.


def parameters(reaction):
    """{law, parameters, units, factors}: a reaction's parameters under their law-specific names and
    units (the lead's ruling Q8), as each of its routes uses them."""
    if reaction.law == MASS_ACTION:
        order = sum(c for _, c in reaction.reactants)
        values = {"rate_constant": reaction.rate_constant}
        units = {"rate_constant": ORDER_UNITS[order]}
    elif reaction.law == MICHAELIS_MENTEN:
        key = CATALYTIC_RATE if reaction.catalyst is not None else MAX_RATE
        values = {key: reaction.rate_constant, "saturation_mM": reaction.saturation_mM}
        units = {key: "1/s" if reaction.catalyst is not None else "mM/s", "saturation_mM": "mM"}
        if reaction.catalyst is not None:
            values["catalyst"] = reaction.catalyst
    elif reaction.law == PASSIVE_SATURABLE_LAW:
        key = CATALYTIC_RATE if reaction.catalyst is not None else MAX_RATE
        values = {
            key: reaction.rate_constant,
            "saturation_mM": dict(sorted(reaction.saturation_map, key=lambda item: item[0])),
            "denominator": reaction.denominator,
            "affinity_share": reaction.affinity_share,
        }
        units = {
            key: "1/s" if reaction.catalyst is not None else "mM/s",
            "saturation_mM": "mM",
            "affinity_share": "1",
        }
        if reaction.catalyst is not None:
            values["catalyst"] = reaction.catalyst
    else:
        values = {"forward_rate_per_s": reaction.rate_constant}
        units = {"forward_rate_per_s": "1/s"}
    factors = [
        dict(
            law=f.law,
            species=f.species,
            half_saturation_mM=f.half_saturation_mM,
            hill_coefficient=f.hill_coefficient,
            **({"basal_fraction": f.basal_fraction} if f.basal_fraction != 0.0 else {}),
        )
        for f in reaction.factors
    ]
    out = dict(law=reaction.law, parameters=values, units=units, factors=factors)
    if reaction.modifiers:
        out["modifiers"] = [_modifier_to_dict(m) for m in reaction.modifiers]
    if reaction.lumped_elementary_witness is not None:
        out["lumped_elementary_witness"] = _witness_to_dict(reaction.lumped_elementary_witness)
    return out


# ------------------------------------------------------------------ the schedule


def _changes(raw, base, what):
    if type(raw) is not list or not raw:
        raise ConfigError(f"{LAW_ID}: {what} lists its changes")
    dt, end = base.execution.dt, base.experiment.end_time
    changes = []
    for change in raw:
        _fields(change, {"time", "multiplier"}, f"{CONTROLS_KEY} change")
        time = _number(change["time"], f"a change time of {what}")
        if on_grid(time, dt) is None:
            raise ConfigError(f"{LAW_ID}: a schedule change must be {ON_THE_GRID}")
        if not 0.0 <= time <= end:
            raise ConfigError(f"{LAW_ID}: a schedule change lies outside the horizon")
        changes.append((time, _number(change["multiplier"], f"a multiplier of {what}", low=0)))
    times = [t for t, _ in changes]
    if any(b <= a for a, b in zip(times, times[1:], strict=False)):
        raise ConfigError(f"{LAW_ID}: schedule times increase strictly")
    if times[0] != 0.0:
        raise ConfigError(f"{LAW_ID}: {what} starts at time 0")
    return tuple(changes)


def parse_controls(raw, base, declaration):
    entries = raw[CONTROLS_KEY]
    if type(entries) is not list:
        raise ConfigError(f"{CONTROLS_KEY} requires an explicit list")
    sites = {r.id: [] for r in declaration.reactions}
    for route in declaration.routes:
        sites[route.reaction].append(route.node)
    controls, seen = [], set()
    for entry in entries:
        _fields(entry, {"reaction_id", "site", "schedule"}, f"{CONTROLS_KEY} entry")
        reaction, site = entry["reaction_id"], entry["site"]
        if reaction not in sites:
            raise ConfigError(f"{CONTROLS_KEY} names an undeclared reaction {reaction!r}")
        if site is not None and identifier(site) not in sites[reaction]:
            raise ConfigError(f"{LAW_ID}: {site!r} is not a site of reaction {reaction}")
        if (reaction, site) in seen:
            raise ConfigError(f"{LAW_ID}: one schedule per reaction and site ({reaction}, {site})")
        seen.add((reaction, site))
        what = f"the schedule of {reaction}" + ("" if site is None else f" at {site}")
        controls.append(ReactionControl(reaction, site, _changes(entry["schedule"], base, what)))
    for reaction, nodes in sites.items():
        own = [n for n in nodes if (reaction, n) in seen]
        if (reaction, None) not in seen and len(own) != len(nodes):
            missing = next(n for n in nodes if (reaction, n) not in seen)
            raise ConfigError(
                f"{LAW_ID}: reaction {reaction} needs a schedule at {missing} (its own or the "
                "reaction's, site null)"
            )
        if (reaction, None) in seen and len(own) == len(nodes):
            raise ConfigError(
                f"{LAW_ID}: the schedule of reaction {reaction} (site null) applies to no site: "
                "every site has its own"
            )
    return tuple(controls)


def route_tables(declaration, schedule, spec=None):
    """Per route, its multiplier table ((time, multiplier), ...): its site's, else its
    reaction's. FR-26's occupant rule (D244): with templates and replacement@1 in `spec`, a cell
    route on a replaced slot follows the slot's occupants, the founder's table ending at its death
    and each newcomer's template multiplier held through its life (a newcomer's own schedule is
    version 1.1); a founder's change at or after its death is refused. Without templates the tables
    are as before, bit for bit."""
    keyed = {(c.reaction_id, c.site): c.changes for c in schedule}
    tables = [
        keyed.get((r.reaction, r.node), keyed.get((r.reaction, None))) for r in declaration.routes
    ]
    if spec is None or not declaration.templates:
        return tables
    lives = common.occupants(spec)
    multipliers = {tid: dict(rows) for tid, rows in declaration.templates}
    for k, route in enumerate(declaration.routes):
        if route.kind != "cell" or len(lives[route.node]) == 1:
            continue
        newcomers = lives[route.node][1:]
        death = newcomers[0].birth
        late = [t for t, _ in tables[k] if t >= death]
        if late:
            raise ConfigError(
                f"{LAW_ID}: reaction {route.reaction}'s schedule at {route.node} changes at "
                f"{late[0]:g} s, after its founder's death at {death:g} s; a newcomer takes its "
                "template's multiplier (give the other sites their own schedules)"
            )
        given = [(o.birth, multipliers.get(o.template, {}).get(route.reaction)) for o in newcomers]
        # A gap is refused at the definition (check_replaced_slots); the controls may be built
        # before that check runs.
        tables[k] = (*tables[k], *((t, m) for t, m in given if m is not None))
    return tables


# ------------------------------------------------------------------ binding


def _entry_width(reactions):
    """Static per-route sparse entry width M >= 1 (dynamic over the declared reactions)."""
    return max(
        1,
        max(
            (len({s for s, _ in (*r.reactants, *r.products)}) for r in reactions),
            default=0,
        ),
    )


def bind(spec, declaration):
    m, x = spec.model, spec.execution
    names = [s.identity.id for s in declaration.species]
    row = {n: i for i, n in enumerate(names)}
    species_index = {n: i for i, n in enumerate(m.species_ids)}
    cell_index = {c.id: i for i, c in enumerate(m.cells)}
    outside_index = {c.id: i for i, c in enumerate(m.extracellular)}
    by_id = {r.id: r for r in declaration.reactions}
    routes = declaration.routes
    count = len(routes)
    entry_width = _entry_width(declaration.reactions)
    width = max((len(r.factors) for r in declaration.reactions), default=0)
    entry_row = np.zeros((count, entry_width), dtype=np.int64)
    entry_alpha = np.zeros((count, entry_width), dtype=np.float64)
    entry_beta = np.zeros((count, entry_width), dtype=np.float64)
    route_catalyst = np.zeros(count, dtype=np.int64)
    route_has_catalyst = np.zeros(count, dtype=bool)
    node, law = np.zeros(count, dtype=np.int64), np.zeros(count, dtype=np.int64)
    substrate = np.zeros(count, dtype=np.int64)
    rate, saturation = np.zeros(count), np.ones(count)
    factor_kind = np.zeros((count, width), dtype=np.int64)
    factor_species = np.zeros((count, width), dtype=np.int64)
    factor_k, factor_n = np.ones((count, width)), np.ones((count, width))
    entries_by_reaction = {}
    for r in declaration.reactions:
        reactants = dict(r.reactants)
        products = dict(r.products)
        touched = sorted({row[s] for s in (*reactants, *products)})
        entries_by_reaction[r.id] = (
            touched,
            [float(reactants.get(names[s], 0)) for s in touched],
            [float(products.get(names[s], 0)) for s in touched],
        )
    for j, route in enumerate(routes):
        r = by_id[route.reaction]
        touched, a_vals, b_vals = entries_by_reaction[r.id]
        n_entries = len(touched)
        entry_row[j, :n_entries] = touched
        entry_alpha[j, :n_entries] = a_vals
        entry_beta[j, :n_entries] = b_vals
        node[j] = cell_index[route.node] if route.kind == "cell" else outside_index[route.node]
        law[j] = CODES[r.law]
        rate[j] = r.rate_constant
        if r.law == MICHAELIS_MENTEN:
            substrate[j] = row[r.reactants[0][0]]
            saturation[j] = r.saturation_mM
            if r.catalyst is not None:
                route_catalyst[j] = row[r.catalyst]
                route_has_catalyst[j] = True
        for i, f in enumerate(r.factors):
            factor_kind[j, i] = FACTOR_LAWS[f.law]
            factor_species[j, i] = row[f.species]
            factor_k[j, i], factor_n[j, i] = f.half_saturation_mM, f.hill_coefficient
    layout = dict(
        reaction_rows=np.asarray([species_index[n] for n in names], dtype=np.int64),
        reaction_route_node=node,
        reaction_route_outside=np.asarray([r.kind == "outside" for r in routes], dtype=bool),
        reaction_route_law=law,
        reaction_entry_row=entry_row,
        reaction_entry_alpha=entry_alpha,
        reaction_entry_beta=entry_beta,
        reaction_route_catalyst=route_catalyst,
        reaction_route_has_catalyst=route_has_catalyst,
        reaction_route_substrate=substrate,
        reaction_rate_constant=rate,
        reaction_saturation_mM=saturation,
        reaction_factor_kind=factor_kind,
        reaction_factor_species=factor_species,
        reaction_factor_half_saturation_mM=factor_k,
        reaction_factor_coefficient=factor_n,
        reaction_factor_slots=np.flatnonzero(factor_kind).astype(np.int64),
        reaction_standard_mu_RT=np.asarray([s.standard_mu_RT for s in declaration.species]),
        reaction_standard_concentration_mM=np.asarray(declaration.standard_concentration_mM),
    )
    shapes = dict(
        species=len(m.species_ids),
        cell_slot=x.capacity,
        extracellular_slot=x.extracellular_capacity,
        reaction_route=count,
    )
    state = {k: np.zeros([shapes[a] for a in axes]) for k, axes in STATE_AXES.items()}
    return state, layout


# ------------------------------------------------------------------ definition checks


def row_volumes(op, view, model):
    """The (cell, outside) volumes at an observed row: the view's where op reads them current (the
    composite passes it views, FR-43), else None: the declared ones (network())."""
    if view is None or op not in getattr(model, "view_readers", ()):
        return None
    return (np.asarray(view.volume), np.asarray(view.extracellular_volume))


def row_outside_active(op, view, model):
    """The outside activity mask at an observed row: the view's where op reads it current and a
    closer is in the composition, else None: the declared mask (network())."""
    if (
        view is None
        or op not in getattr(model, "view_readers", ())
        or not getattr(model, "closers", ())
        or "outside_active" not in getattr(op, "VIEW_READS", ())
    ):
        return None
    return np.asarray(view.outside_active)


def row_active(op, view, model):
    """The cell activity mask at an observed row: the view's where op reads it current and a
    closer is in the composition (FR-90), else None: the declared mask (network())."""
    if (
        view is None
        or op not in getattr(model, "view_readers", ())
        or not getattr(model, "closers", ())
    ):
        return None
    return np.asarray(view.active)


def written(declaration):
    """{(species, node id): reaction id} of every row a reaction writes (net coefficient != 0)."""
    by_id = {r.id: r for r in declaration.reactions}
    out = {}
    for route in declaration.routes:
        r = by_id[route.reaction]
        nu = dict.fromkeys((s for s, _ in (*r.reactants, *r.products)), 0)
        for s, c in r.reactants:
            nu[s] -= c
        for s, c in r.products:
            nu[s] += c
        for s, v in nu.items():
            if v:
                out.setdefault((s, route.node), r.id)
    return out


def check_turnover_rows(spec, declaration):
    """Refuse a turnover route on a (species, node) the network writes (§1.1)."""
    rows = written(declaration)
    for op, other, _ in composite_spec.entries(spec):
        if op.LAW_ID != TURNOVER_LAW:
            continue
        for route in other.routes:
            reaction = rows.get((route.species, route.node))
            if reaction is not None:
                raise ConfigError(
                    f"{LAW_ID}: turnover route {route.id} acts on {route.species} at {route.node}, "
                    f"which reaction {reaction} writes: one local-kinetics writer per species and "
                    "node in version 1; declare the production and clearance of a reacting species "
                    "as source and sink reactions of the network"
                )


def _volume_read_nodes(spec, declaration):
    """Outside nodes checked by species_common.check_volume_changers for
    cells.operator.local_species_reactions@1: every finite outside node (preserving all
    lumen/replacement refusals), excluding neutral cells.operator.continuum_field_exchange@1 ports
    that host neither a reaction route nor a rapid proton buffer, and Phase 2b buffered continuum
    ports that host no reaction route."""
    index = {c.id: i for i, c in enumerate(spec.model.extracellular)}
    finite = set(common.finite_nodes(spec))
    cfe_neutral_ports = set()
    cfe_buffered_ports = set()
    for decl in getattr(spec.model, "operators", ()):
        if getattr(decl, "law", None) == "cells.operator.continuum_field_exchange@1":
            target = (
                cfe_buffered_ports
                if getattr(decl, "electrolyte", None) is not None
                else cfe_neutral_ports
            )
            target.update(index[pt.outside_node] for pt in decl.ports if pt.outside_node in index)
    if not (cfe_neutral_ports or cfe_buffered_ports):
        return common.finite_nodes(spec)
    routed_out = {
        index[r.node] for r in declaration.routes if r.kind == "outside" and r.node in index
    }
    buf_decl = dict(getattr(spec.model, "kinds", ())).get("cells.kind.rapid_proton_buffer@1")
    buf_out = set()
    if buf_decl is not None:
        if hasattr(buf_decl, "buffers"):
            buf_nodes = (
                buf_decl.buffers.keys()
                if isinstance(buf_decl.buffers, dict)
                else (n for n, _ in buf_decl.buffers)
            )
            buf_out = {index[n] for n in buf_nodes if n in index}
        elif hasattr(buf_decl, "closure_rows"):
            buf_out = {index[n] for _, n in buf_decl.closure_rows if n in index}
    return tuple(
        sorted((((finite - cfe_neutral_ports) | buf_out) - cfe_buffered_ports) | routed_out)
    )


def check_partition_composition(spec, declaration):
    """FR-90: fail-closed admission boundary for cells.operator.local_species_reactions@1 beside
    cells.operator.isopotential_partition@1."""
    entries = composite_spec.entries(spec)
    laws = {op.LAW_ID for op, _, _ in entries}
    if BRIDGE_LAW in laws:
        raise ConfigError(
            f"{LAW_ID} refuses {BRIDGE_LAW}: cytoplasmic bridge closure is not qualified beside "
            "local species reactions"
        )
    partition_decl = next((d for op, d, _ in entries if op.LAW_ID == PARTITION_LAW), None)
    if partition_decl is None:
        return
    if LABELS_LAW in laws:
        raise ConfigError(
            f"{LAW_ID} refuses {LABELS_LAW} beside {PARTITION_LAW}: arrival labels are not "
            "qualified on dividing cells"
        )
    if declaration.templates:
        raise ConfigError(
            f"{LAW_ID}: cell-replacement templates are refused beside {PARTITION_LAW}"
        )
    if getattr(spec.model, "initially_empty", ()):
        raise ConfigError(f"{LAW_ID}: initially_empty is refused beside {PARTITION_LAW}")
    kinds = dict(getattr(spec.model, "kinds", ()))
    for kind_id in ("cells.kind.rapid_proton_buffer@1", "cells.kind.transporter@1"):
        if kind_id in kinds:
            raise ConfigError(
                f"{LAW_ID} refuses {kind_id} beside {PARTITION_LAW}: buffered proton closures "
                "and transporters/rotors are not qualified on dividing cells"
            )
    for r in declaration.reactions:
        if r.law not in PARTITION_ADMITTED_LAWS:
            allowed = ", ".join(PARTITION_ADMITTED_LAWS)
            raise ConfigError(
                f"{LAW_ID}: reaction {r.id!r} uses {r.law}; beside {PARTITION_LAW} only "
                f"{allowed} are admitted"
            )
    for d in partition_decl.divisions:
        if d.volume_fraction != 0.5:
            raise ConfigError(
                f"{LAW_ID}: division {d.id!r} has volume_fraction {d.volume_fraction}; beside "
                f"{PARTITION_LAW} only equal-volume divisions (volume_fraction == 0.5) are admitted"
            )
        if d.mismatch_carriers or any(k.fraction != 0.5 for k in d.patches):
            raise ConfigError(
                f"{LAW_ID}: division {d.id!r} declares asymmetric patch fractions or mismatch "
                f"carriers; beside {PARTITION_LAW} only symmetric equal-volume divisions "
                "(patch fraction == 0.5, no mismatch carriers) are admitted"
            )


def check_replaced_slots(spec, declaration):
    """A cell route on a slot that replacement@1 replaces is admitted only where every newcomer
    there comes from a template whose multiplier for the route's reaction this declaration gives
    (FR-26's occupant rule, D244); a donor copy there is version 1.1. Each template is a replacement
    template, and each multiplier a reaction with a cell route on a slot its newcomers fill
    (outside routes compose as before; §2.1, the lead's ruling 6)."""
    replacement, events = common.replacement_of(spec)
    multipliers = {tid: dict(rows) for tid, rows in declaration.templates}
    known = set() if replacement is None else {t.id for t in replacement.templates}
    for tid in multipliers:
        if tid not in known:
            raise ConfigError(
                f"{LAW_ID} declares multipliers for {tid}, not a replacement template"
            )
    filled = {}
    for v in events:
        filled.setdefault(v.slot, []).append(v)
    used = set()
    for route in declaration.routes:
        if route.kind != "cell" or route.node not in filled:
            continue
        for v in filled[route.node]:
            if v.newcomer != "isolated_template":
                raise ConfigError(
                    f"{LAW_ID}: reaction {route.reaction} acts in cell {route.node}, which a "
                    "donor copy fills; a donor copy's reaction multipliers are version 1.1"
                )
            if route.reaction not in multipliers.get(v.template, {}):
                raise ConfigError(
                    f"{LAW_ID}: reaction {route.reaction} acts in cell {route.node}, a slot "
                    f"{common.REPLACEMENT_LAW} replaces, and a newcomer from template "
                    f"{v.template} takes no multiplier for it: declare it in this operator's "
                    "templates (its occupant rule)"
                )
            used.add((v.template, route.reaction))
    for tid, rows in multipliers.items():
        unused = sorted(set(rows) - {r for t, r in used if t == tid})
        if unused:
            raise ConfigError(
                f"{LAW_ID}: template {tid}'s multiplier for {unused[0]} applies to no cell route "
                "on a slot its newcomers fill"
            )


# ------------------------------------------------------------------ device parts


def _species_mask(rows, size, *, xp):
    """[species] True on the network's rows."""
    if xp is jnp:
        return jnp.zeros(size, dtype=bool).at[rows].set(True)
    out = np.zeros(size, dtype=bool)
    out[np.asarray(rows)] = True
    return out


def _scatter_entries(values, entry_row, node, k, size, *, xp):
    """[route, entry] values summed onto [k, size] by each entry's (species row, node)."""
    if values.size == 0 or k == 0:
        return xp.zeros((k, size), dtype=values.dtype)
    if xp is jnp:
        return jnp.zeros((k, size), dtype=values.dtype).at[entry_row, node[:, None]].add(values)
    out = np.zeros((k, size), dtype=values.dtype)
    np.add.at(out, (np.asarray(entry_row), np.asarray(node)[:, None]), values)
    return out


def _placed(values, slots, shape, *, xp):
    """values [k] at the flat slots [k] of an array of `shape`, zero elsewhere (exact placement)."""
    size = int(np.prod(shape))
    if xp is jnp:
        return jnp.zeros(size, dtype=values.dtype).at[slots].set(values).reshape(shape)
    out = np.zeros(size)
    out[np.asarray(slots)] = values
    return out.reshape(shape)


def _node_sum(values, node, size, *, xp):
    """[route] values summed onto [node]."""
    if xp is jnp:
        return jnp.zeros(size, dtype=values.dtype).at[node].add(values)
    out = np.zeros(size)
    np.add.at(out, np.asarray(node), values)
    return out


class Network(NamedTuple):
    """The network's arrays for one half-step, on the combined node axis (cells, then outside)."""

    node: object  # [route] combined node index.
    rows: int  # Number of network species rows (static).
    size: int  # Cells plus outside slots (static).
    mask: object  # [node] active cells and finite outside nodes.
    volume: object  # [node] pL: the view's current ones, else the declared ones (network()).
    route_volume: object  # [route] pL.
    entry_row: object  # [route, entry] int64: unique touched species rows (ascending; 0 pad).
    entry_alpha: object  # [route, entry]: reactant coefficients (0 in padded slots).
    entry_beta: object  # [route, entry]: product coefficients (0 in padded slots).
    entry_nu: object  # [route, entry]: beta - alpha (0 in padded slots).
    catalyst: object  # [route] int64: Michaelis-Menten catalyst row (0 if none).
    has_catalyst: object  # [route] bool: True on catalysed Michaelis-Menten routes.
    passive: object  # [route] bool.
    saturable: object  # [route] bool: Michaelis-Menten.
    on: object  # [route] bool: a positive multiplier in this step.
    multiplier: object  # [route]: scheduled multiplier >= 0 (masked on inactive nodes).
    driven_scale: object  # [route] m k V (driven laws), fmol/s per mM^q.
    passive_scale: object  # [route] m V c0 k_f.
    delta_mu_RT: object  # [route] sum nu mu°/RT.
    standard_pJ: object  # [rows] mu°' = RT (mu°/RT - ln c0), pJ/fmol.
    RT: object  # pJ/fmol.


_F64_SIGN_MASK = 0x8000000000000000
_F64_MAG_MASK = 0x7FFFFFFFFFFFFFFF
_F64_NORMAL_MIN_BITS = 0x0010000000000000
_F64_INF_BITS = 0x7FF0000000000000
_F64_MANTISSA_MASK = 0x000FFFFFFFFFFFFF
_F64_EXP_ONE_BITS = 0x3FF0000000000000
_F64_SAFE_ADD_BITS = 0x0350000000000000  # 2^-970: ulp(x) >= 2^-1022 for all x >= 2^-970.
_F64_ERR_SAFE_BITS = 0x0360000000000000  # 2^-969: |x| * 2^-53 >= 2^-1022 for all |x| >= 2^-969.
# 2^-962 (biased exp 61): above this threshold, DAZ/FTZ cannot alter a + b.
_F64_LOW_ADD_THRESH_BITS = 0x03D0000000000000
_F64_SUB_SCALE_EXP = 108  # Scale low-exp operands by 2^108 into [2^-966, 2^-854) (100% normal).
_F64_SUB_SCALE_BITS = _F64_SUB_SCALE_EXP << 52  # 0x06C0000000000000.
_F64_SUB_BASE_EXP = _F64_SUB_SCALE_EXP + 1  # Biased exp 109 -> 2^-914 = 2^-1022 * 2^108.
_F64_SUB_BASE_BITS = _F64_SUB_BASE_EXP << 52  # 0x06D0000000000000.
_F64_SUB_BASE_VAL = 2.0 ** (_F64_SUB_BASE_EXP - 1023)  # 2^-914 (exact normal binary64).
_F64_QUAD_SCALE_EXP = 256  # Scale tiny rates/extents by 2^256 into normal range.
_F64_QUAD_SCALE_BITS = _F64_QUAD_SCALE_EXP << 52
_F64_QUAD_BASE_EXP = _F64_QUAD_SCALE_EXP + 1  # Biased exp 257 -> 2^-766.
_F64_QUAD_BASE_BITS = _F64_QUAD_BASE_EXP << 52
_F64_QUAD_BASE_VAL = 2.0 ** (_F64_QUAD_BASE_EXP - 1023)  # 2^-766 (exact normal binary64).
_F64_SMALL_CHANGE_THRESH_BITS = 128 << 52  # 2^-895: safely above subnormal after nu * sum.
_F64_NORMAL_MIN = 2.0**-1022
_VELTKAMP_SPLIT = 134217729.0  # 2^27 + 1 (exact Veltkamp split constant for binary64).


def _float64_raw_bits(f, *, xp):
    """Raw IEEE-754 float64 ``uint64`` bits (sign + exponent + significand), immune to XLA CPU
    DAZ/FTZ and LLVM ``InstCombine`` float-compare rewrites."""
    if xp is jnp:
        return jax.lax.bitcast_convert_type(
            jax.lax.stop_gradient(jnp.asarray(f, dtype=jnp.float64)), jnp.uint64
        )
    arr = np.asarray(f, dtype=np.float64)
    if arr.ndim > 0 and not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    return arr.view(np.uint64)


def _float64_mag_bits(f, *, xp):
    """IEEE-754 float64 magnitude bits (exponent + significand), immune to XLA CPU DAZ/FTZ."""
    return _float64_raw_bits(f, xp=xp) & xp.uint64(_F64_MAG_MASK)


def _float64_raw_bits_barrier(f, *, xp):
    """Raw IEEE-754 float64 ``uint64`` bits behind an optimization barrier so LLVM ``InstCombine``
    cannot fold ``(bitcast(x) & mask) == 0`` or sign checks back into DAZ-sensitive ``fcmp``."""
    return _mod_barrier(_float64_raw_bits(f, xp=xp), xp)


def _float64_mag_bits_barrier(f, *, xp):
    """Barrier-protected IEEE-754 float64 magnitude bits immune to LLVM bitcast-to-fcmp folds."""
    return _float64_raw_bits_barrier(f, xp=xp) & xp.uint64(_F64_MAG_MASK)


def _safe_scale_product(*factors, xp):
    """Exact left-to-right product on normal float64 scales; tracks both intermediate overflow and
    intermediate subnormal/underflow risk across forward prefixes and reverse-AD suffixes,
    classifying zero/subnormal/normal/nonfinite via exact IEEE-754 float64 magnitude bits (immune
    to XLA CPU DAZ/FTZ) so compiled CPU JAX and NumPy agree identically with NaN-free autodiff and
    no eager inf/nan primitives on finite inputs while keeping exact 0.0/-0.0 handling and 0-ULP
    D148 bitwise parity on all ordinary normal-range worlds."""
    hi_limit = LOG_EXP_MAX - 1e-6
    lo_limit = LOG_NORMAL_MIN + 1e-6
    u0 = xp.uint64(0)
    u_min = xp.uint64(_F64_NORMAL_MIN_BITS)
    u_inf = xp.uint64(_F64_INF_BITS)
    f0 = factors[0]
    mag0 = _float64_mag_bits(f0, xp=xp)
    all_finite = mag0 < u_inf
    any_nan = mag0 > u_inf
    z0 = mag0 == u0
    any_zero = z0
    nz0 = all_finite & (mag0 >= u_min)
    subn0 = (mag0 != u0) & (mag0 < u_min)
    any_subn = subn0
    neg = f0 < 0.0
    abs0 = xp.abs(xp.where(nz0, f0, 1.0))
    log0 = xp.log(abs0)
    logs = [log0]
    acc = log0
    risk = subn0 | (nz0 & ((acc < lo_limit) | (acc > hi_limit)))
    for f in factors[1:]:
        mag = _float64_mag_bits(f, xp=xp)
        fin = mag < u_inf
        zf = mag == u0
        nz = fin & (mag >= u_min)
        subn = (mag != u0) & (mag < u_min)
        all_finite = all_finite & fin
        any_nan = any_nan | (mag > u_inf)
        any_zero = any_zero | zf
        any_subn = any_subn | subn
        neg = neg ^ (f < 0.0)
        abs_f = xp.abs(xp.where(nz, f, 1.0))
        lf = xp.log(abs_f)
        logs.append(lf)
        acc = acc + lf
        risk = risk | subn | (all_finite & ((acc < lo_limit) | (acc > hi_limit)))
    if len(logs) >= 3:
        suf = logs[-1]
        for lf in reversed(logs[1:-1]):
            suf = suf + lf
            risk = risk | (all_finite & ((suf < lo_limit) | (suf > hi_limit)))
    use_safe = (~all_finite) | risk
    prod = xp.where(use_safe, 1.0, f0)
    for f in factors[1:]:
        prod = prod * xp.where(use_safe, 1.0, f)
    sign = xp.where(neg, -1.0, 1.0)
    any_eff_zero = any_zero | any_subn
    log_active = all_finite & risk & ~any_eff_zero
    log_over = log_active & (acc > LOG_EXP_MAX)
    log_in = log_active & (acc >= LOG_NORMAL_MIN) & (acc <= LOG_EXP_MAX)
    out_inf = log_over | (~all_finite & ~(any_nan | any_eff_zero))
    out_nan = (~all_finite) & (any_nan | any_eff_zero)
    safe_val = xp.where(log_in, sign * xp.exp(xp.where(log_in, acc, 0.0)), 0.0)
    safe_val = xp.where(out_inf & ~neg, xp.inf, safe_val)
    safe_val = xp.where(out_inf & neg, -xp.inf, safe_val)
    safe_val = xp.where(out_nan, xp.nan, safe_val)
    return xp.where(use_safe, safe_val, prod)


def network(p, multiplier, *, xp, volumes=None, active=None, outside_active=None):
    """volumes: (cell, outside) pL, the view's current volumes where an operator of the composition
    changes them (FR-43 / D315), else None: the declared ones bound at the definition (C1's
    fallback, today's program). active / outside_active: the view's current activity masks where a
    closer changes them (FR-90 / FR-73 Phase B1), else None: the declared masks (0-diff C1
    fallback)."""
    n = p.active.shape[0]
    size = n + p.outside_active.shape[0]
    rows = p.reaction_rows.shape[0]
    node = xp.where(p.reaction_route_outside, n + p.reaction_route_node, p.reaction_route_node)
    cell_active = p.active if active is None else active
    out_active = p.outside_active if outside_active is None else outside_active
    mask = xp.concatenate((cell_active, out_active & ~p.reservoir))
    if active is not None or outside_active is not None:
        multiplier = xp.where(mask[node], multiplier, 0.0)
    cell, outside = (p.volume, p.extracellular_volume) if volumes is None else volumes
    volume = xp.concatenate((cell, outside))
    route_volume = volume[node]
    entry_row = p.reaction_entry_row
    entry_alpha, entry_beta = p.reaction_entry_alpha, p.reaction_entry_beta
    entry_nu = entry_beta - entry_alpha
    law = p.reaction_route_law
    c0, rate = p.reaction_standard_concentration_mM, p.reaction_rate_constant
    RT = 1e-3 * R * p.temperature
    entry_mu = p.reaction_standard_mu_RT[entry_row]
    delta_mu_RT = species_sum(xp.moveaxis(entry_nu * entry_mu, 1, 0), xp=xp)
    return Network(
        node=node,
        rows=rows,
        size=size,
        mask=mask,
        volume=volume,
        route_volume=route_volume,
        entry_row=entry_row,
        entry_alpha=entry_alpha,
        entry_beta=entry_beta,
        entry_nu=entry_nu,
        catalyst=p.reaction_route_catalyst,
        has_catalyst=p.reaction_route_has_catalyst,
        passive=law == PASSIVE,
        saturable=law == DRIVEN_MICHAELIS_MENTEN,
        on=multiplier > 0,
        multiplier=multiplier,
        driven_scale=_safe_scale_product(multiplier, rate, route_volume, xp=xp),
        passive_scale=_safe_scale_product(multiplier, route_volume, c0, rate, xp=xp),
        delta_mu_RT=delta_mu_RT,
        standard_pJ=RT * (p.reaction_standard_mu_RT - xp.log(c0)),
        RT=RT,
    )


def _scale_low_exp_f64(raw_bits, *, xp):
    """Scale finite binary64 bit patterns with biased exponent ``<= 60`` by ``2^108`` into exact
    normal float64 values in ``[2^-966, 2^-854)`` (or exact signed zero), immune to DAZ/FTZ."""
    u_sign = xp.uint64(_F64_SIGN_MASK)
    u_mag = xp.uint64(_F64_MAG_MASK)
    u_min = xp.uint64(_F64_NORMAL_MIN_BITS)
    u_mant = xp.uint64(_F64_MANTISSA_MASK)
    u_scale = xp.uint64(_F64_SUB_SCALE_BITS)
    u_base = xp.uint64(_F64_SUB_BASE_BITS)
    sign = raw_bits & u_sign
    mag = raw_bits & u_mag
    is_sub = mag < u_min
    sub_mag = _mod_barrier(
        _bits_to_float64(u_base | (mag & u_mant), xp=xp) - xp.float64(_F64_SUB_BASE_VAL),
        xp,
    )
    sub_bits = _float64_raw_bits(sub_mag, xp=xp) | sign
    norm_bits = raw_bits + u_scale
    return _bits_to_float64(xp.where(is_sub, sub_bits, norm_bits), xp=xp)


def _add_subnormal_zero_safe_impl(a, b, *, xp):
    """Exact IEEE-754 binary64 addition ``a + b`` immune to XLA CPU DAZ/FTZ."""
    u0 = xp.uint64(0)
    u_sign = xp.uint64(_F64_SIGN_MASK)
    u_mag = xp.uint64(_F64_MAG_MASK)
    u_mant = xp.uint64(_F64_MANTISSA_MASK)
    u_min = xp.uint64(_F64_NORMAL_MIN_BITS)
    u_thresh = xp.uint64(_F64_LOW_ADD_THRESH_BITS)
    u_scale = xp.uint64(_F64_SUB_SCALE_BITS)
    u_base = xp.uint64(_F64_SUB_BASE_BITS)
    u_base_exp = xp.uint64(_F64_SUB_BASE_EXP)
    u52 = xp.uint64(52)

    a_f64 = xp.asarray(a, dtype=xp.float64)
    b_f64 = xp.asarray(b, dtype=xp.float64)
    raw_a, raw_b = _mod_barrier(
        (_float64_raw_bits(a_f64, xp=xp), _float64_raw_bits(b_f64, xp=xp)), xp
    )
    mag_a = raw_a & u_mag
    mag_b = raw_b & u_mag
    low_exp = (mag_a < u_thresh) & (mag_b < u_thresh)

    ba = xp.where(low_exp, raw_a, u0)
    bb = xp.where(low_exp, raw_b, u0)
    ba_mag = ba & u_mag
    bb_mag = bb & u_mag
    base_val = xp.float64(_F64_SUB_BASE_VAL)
    sub_a, sub_b = _mod_barrier(
        (
            _bits_to_float64(u_base | (ba_mag & u_mant), xp=xp) - base_val,
            _bits_to_float64(u_base | (bb_mag & u_mant), xp=xp) - base_val,
        ),
        xp,
    )
    a_scaled = _bits_to_float64(
        xp.where(ba_mag < u_min, _float64_raw_bits(sub_a, xp=xp) | (ba & u_sign), ba + u_scale),
        xp=xp,
    )
    b_scaled = _bits_to_float64(
        xp.where(bb_mag < u_min, _float64_raw_bits(sub_b, xp=xp) | (bb & u_sign), bb + u_scale),
        xp=xp,
    )
    s_scaled = _mod_barrier(a_scaled + b_scaled, xp)

    s_bits = _float64_raw_bits(s_scaled, xp=xp)
    s_sign = s_bits & u_sign
    s_mag = s_bits & u_mag
    s_exp = s_mag >> u52
    is_norm_out = s_exp >= u_base_exp
    is_sub_out = (s_mag != u0) & ~is_norm_out
    shift = u_base_exp - xp.where(is_sub_out, s_exp, u_base_exp)
    shift_ok = is_sub_out & (shift <= u52)
    safe_shift = xp.where(shift_ok, shift, u0)
    sub_frac = (u_min | (s_mag & u_mant)) >> safe_shift
    sub_bits = xp.where(shift_ok, s_sign | sub_frac, s_sign)
    norm_bits = xp.where(is_norm_out, s_bits, u_scale) - u_scale
    out_bits = xp.where(is_norm_out, norm_bits, xp.where(is_sub_out, sub_bits, s_bits))
    exact_low = _bits_to_float64(out_bits, xp=xp)
    return xp.where(low_exp, exact_low, a_f64 + b_f64)


@jax.custom_jvp
def _add_subnormal_zero_safe_jax(a, b):
    return _add_subnormal_zero_safe_impl(a, b, xp=jnp)


@_add_subnormal_zero_safe_jax.defjvp
def _add_subnormal_zero_safe_jax_jvp(primals, tangents):
    a, b = primals
    da, db = tangents
    return _add_subnormal_zero_safe_jax(a, b), da + db


def _add_subnormal_zero_safe(a, b, *, xp):
    """Exact IEEE-754 binary64 addition ``a + b`` immune to XLA CPU DAZ/FTZ.

    Passes all pairs with ``max(|a|, |b|) >= 2^-962`` (biased exponent >= 61, including inf/NaN)
    directly through ordinary ``a + b`` (above ``2^-962``, any subnormal addend is strictly
    ``< 0.5 ulp`` and any non-zero difference is strictly normal ``>= 2^-1015``). For low-exponent
    pairs with both operands ``< 2^-962``, scales both operands by ``2^108`` via ``uint64`` bit
    operations into normal binary64 values, sums in normal float64, and decodes back down by
    ``2^-108`` via ``uint64`` bit operations (exact with zero double rounding on all subnormal
    sums because every finite binary64 value is an exact multiple of ``2^-1074``).
    """
    if xp is jnp:
        return _add_subnormal_zero_safe_jax(
            jnp.asarray(a, dtype=jnp.float64), jnp.asarray(b, dtype=jnp.float64)
        )
    return _add_subnormal_zero_safe_impl(a, b, xp=xp)


def _scale_f64_256_many(raw_tuple, *, xp):
    """Batch ``_scale_f64_256`` across a tuple of ``uint64`` bit arrays using one barrier."""
    u_sign = xp.uint64(_F64_SIGN_MASK)
    u_mag = xp.uint64(_F64_MAG_MASK)
    u_min = xp.uint64(_F64_NORMAL_MIN_BITS)
    u_mant = xp.uint64(_F64_MANTISSA_MASK)
    u_scale = xp.uint64(_F64_QUAD_SCALE_BITS)
    u_base = xp.uint64(_F64_QUAD_BASE_BITS)
    base_val = xp.float64(_F64_QUAD_BASE_VAL)
    mags = [r & u_mag for r in raw_tuple]
    subs = _mod_barrier(
        tuple(_bits_to_float64(u_base | (m & u_mant), xp=xp) - base_val for m in mags), xp
    )
    return tuple(
        _bits_to_float64(
            xp.where(m < u_min, _float64_raw_bits(sub, xp=xp) | (r & u_sign), r + u_scale),
            xp=xp,
        )
        for r, m, sub in zip(raw_tuple, mags, subs, strict=True)
    )


def _scale_f64_256(raw_bits, *, xp):
    """Scale finite binary64 bit patterns with biased exponent ``<= 600`` by ``2^256`` into exact
    normal float64 values (or exact signed zero), immune to XLA CPU DAZ/FTZ."""
    return _scale_f64_256_many((raw_bits,), xp=xp)[0]


def _scale_f64_256_vals_impl(vals_tuple, *, xp):
    raw_tuple = _mod_barrier(tuple(_float64_raw_bits(v, xp=xp) for v in vals_tuple), xp)
    return _scale_f64_256_many(raw_tuple, xp=xp)


@jax.custom_jvp
def _scale_f64_256_vals_jax(vals_tuple):
    return _scale_f64_256_vals_impl(vals_tuple, xp=jnp)


@_scale_f64_256_vals_jax.defjvp
def _scale_f64_256_vals_jax_jvp(primals, tangents):
    (vals_tuple,) = primals
    (dvals_tuple,) = tangents
    out = _scale_f64_256_vals_jax(vals_tuple)
    scale = jnp.float64(2.0**_F64_QUAD_SCALE_EXP)
    return out, tuple(dv * scale for dv in dvals_tuple)


def _scale_f64_256_vals(vals_tuple, *, xp):
    """Differentiable counterpart of ``_scale_f64_256_many`` operating on float64 arrays."""
    f_tuple = tuple(xp.asarray(v, dtype=xp.float64) for v in vals_tuple)
    if xp is jnp:
        return _scale_f64_256_vals_jax(f_tuple)
    return _scale_f64_256_vals_impl(f_tuple, xp=xp)


def _unscale_f64_pow2_impl(val, shift_exp, *, xp, _barrier_in=True):
    """Scale any IEEE-754 float64 ``val`` (zero, subnormal, normal, inf, or NaN) down by
    ``2^-shift_exp`` (``uint64`` exponent shift ``>= 0``) purely via ``uint64`` bit operations with
    exact IEEE-754 round-to-nearest-even into subnormals, immune to XLA CPU DAZ/FTZ and free of
    unsigned-subtraction warnings."""
    u0 = xp.uint64(0)
    u1 = xp.uint64(1)
    u52 = xp.uint64(52)
    u53 = xp.uint64(53)
    u2047 = xp.uint64(2047)
    u_sign = xp.uint64(_F64_SIGN_MASK)
    u_mag = xp.uint64(_F64_MAG_MASK)
    u_mant = xp.uint64(_F64_MANTISSA_MASK)
    u_min = xp.uint64(_F64_NORMAL_MIN_BITS)

    shift_u = xp.asarray(shift_exp, dtype=xp.uint64)
    v_bits = (
        _float64_raw_bits_barrier(val, xp=xp) if _barrier_in else _float64_raw_bits(val, xp=xp)
    )
    v_sign = v_bits & u_sign
    v_mag = v_bits & u_mag
    v_exp = v_mag >> u52
    v_frac = v_mag & u_mant

    passthrough = (shift_u == u0) | (v_mag == u0) | (v_exp == u2047)
    is_norm = (~passthrough) & (v_exp > shift_u)
    norm_shift_bits = xp.where(is_norm, shift_u << u52, u0)
    norm_bits = xp.where(is_norm, v_bits, norm_shift_bits) - norm_shift_bits

    is_sub_in = (~passthrough) & (v_exp == u0)
    is_small = (~passthrough) & (~is_norm) & (v_exp >= u1)
    shift_p1 = shift_u + u1
    rshift_norm = shift_p1 - xp.where(is_small, v_exp, shift_p1)
    rshift = xp.where(is_sub_in, shift_u, rshift_norm)
    in_sub = (is_small & (rshift <= u53)) | (is_sub_in & (shift_u <= u52))
    safe_rshift = xp.where(in_sub, rshift, u1)
    sig = xp.where(is_sub_in, v_frac, u_min | v_frac)
    q = sig >> safe_rshift
    half = u1 << (safe_rshift - u1)
    rem = sig & ((u1 << safe_rshift) - u1)
    round_up = (rem > half) | ((rem == half) & ((q & u1) != u0))
    sub_mag_bits = q + xp.where(round_up, u1, u0)
    sub_bits = xp.where(in_sub, v_sign | sub_mag_bits, v_sign)

    out_bits = xp.where(passthrough, v_bits, xp.where(is_norm, norm_bits, sub_bits))
    return _bits_to_float64(out_bits, xp=xp)


@jax.custom_jvp
def _unscale_f64_pow2_jax_b(val, shift_u):
    return _unscale_f64_pow2_impl(val, shift_u, xp=jnp, _barrier_in=True)


@jax.custom_jvp
def _unscale_f64_pow2_jax_nb(val, shift_u):
    return _unscale_f64_pow2_impl(val, shift_u, xp=jnp, _barrier_in=False)


def _unscale_f64_pow2_jvp_common(primals, tangents, *, barrier_in):
    val, shift_u = primals
    dval, _ = tangents
    out = (
        _unscale_f64_pow2_jax_b(val, shift_u)
        if barrier_in
        else _unscale_f64_pow2_jax_nb(val, shift_u)
    )
    u0 = jnp.uint64(0)
    u52 = jnp.uint64(52)
    u1022 = jnp.uint64(1022)
    u1023 = jnp.uint64(1023)
    u2047 = jnp.uint64(2047)
    u_mag = jnp.uint64(_F64_MAG_MASK)
    v_bits = (
        _float64_raw_bits_barrier(val, xp=jnp) if barrier_in else _float64_raw_bits(val, xp=jnp)
    )
    v_exp = (v_bits & u_mag) >> u52
    in_norm_shift = shift_u <= u1022
    safe_exp = u1023 - jnp.where(in_norm_shift, shift_u, u0)
    scale = jnp.where(in_norm_shift, _bits_to_float64(safe_exp << u52, xp=jnp), 0.0)
    eff_scale = jnp.where(v_exp == u2047, 1.0, scale)
    return out, dval * eff_scale


_unscale_f64_pow2_jax_b.defjvp(
    lambda p, t: _unscale_f64_pow2_jvp_common(p, t, barrier_in=True)
)
_unscale_f64_pow2_jax_nb.defjvp(
    lambda p, t: _unscale_f64_pow2_jvp_common(p, t, barrier_in=False)
)


def _unscale_f64_pow2(val, shift_exp, *, xp, _barrier_in=True):
    """Differentiable IEEE-754 down-scaling ``val * 2^-shift_exp`` immune to XLA CPU DAZ/FTZ."""
    if xp is jnp:
        v_f64 = jnp.asarray(val, dtype=jnp.float64)
        s_u64 = jnp.asarray(shift_exp, dtype=jnp.uint64)
        return (
            _unscale_f64_pow2_jax_b(v_f64, s_u64)
            if _barrier_in
            else _unscale_f64_pow2_jax_nb(v_f64, s_u64)
        )
    return _unscale_f64_pow2_impl(val, shift_exp, xp=xp, _barrier_in=_barrier_in)


def _is_pos_finite_f64(x, *, xp):
    """DAZ/FTZ-immune finite strictly-positive predicate ``0 < x < +inf`` via raw IEEE-754 bits."""
    raw = _float64_raw_bits_barrier(x, xp=xp)
    return (raw != xp.uint64(0)) & (raw < xp.uint64(_F64_INF_BITS))


def _is_nonneg_finite_f64(x, *, xp):
    """DAZ/FTZ-immune finite non-negative predicate ``0 <= x < +inf`` (accepts ``-0.0``) via raw
    IEEE-754 bits."""
    raw = _float64_raw_bits_barrier(x, xp=xp)
    mag = raw & xp.uint64(_F64_MAG_MASK)
    is_neg_nz = (raw > xp.uint64(_F64_SIGN_MASK)) & (mag < xp.uint64(_F64_INF_BITS))
    return (mag < xp.uint64(_F64_INF_BITS)) & ~is_neg_nz


def _abs_subnormal_safe_impl(x, *, xp):
    return _bits_to_float64(_float64_mag_bits_barrier(x, xp=xp), xp=xp)


@jax.custom_jvp
def _abs_subnormal_safe_jax(x):
    return _abs_subnormal_safe_impl(x, xp=jnp)


@_abs_subnormal_safe_jax.defjvp
def _abs_subnormal_safe_jax_jvp(primals, tangents):
    (x,) = primals
    (dx,) = tangents
    out = _abs_subnormal_safe_jax(x)
    u0 = jnp.uint64(0)
    u_sign = jnp.uint64(_F64_SIGN_MASK)
    u_mag = jnp.uint64(_F64_MAG_MASK)
    u_inf = jnp.uint64(_F64_INF_BITS)
    raw = _float64_raw_bits_barrier(x, xp=jnp)
    mag = raw & u_mag
    is_neg_nz = ((raw & u_sign) != u0) & (mag != u0) & (mag <= u_inf)
    return out, jnp.where(is_neg_nz, -dx, dx)


def _abs_subnormal_safe(x, *, xp):
    """DAZ/FTZ-immune exact ``|x|`` via clearing the IEEE-754 sign bit (with exact JAX AD)."""
    if xp is jnp:
        return _abs_subnormal_safe_jax(jnp.asarray(x, dtype=jnp.float64))
    return _abs_subnormal_safe_impl(x, xp=xp)


def _sign_subnormal_safe(x, *, xp):
    """DAZ/FTZ-immune exact ``sign(x)`` in ``{-1.0, 0.0, 1.0, nan}`` via raw IEEE-754 bits."""
    u0 = xp.uint64(0)
    u_sign = xp.uint64(_F64_SIGN_MASK)
    u_mag = xp.uint64(_F64_MAG_MASK)
    u_inf = xp.uint64(_F64_INF_BITS)
    raw = _float64_raw_bits_barrier(x, xp=xp)
    mag = raw & u_mag
    is_nan = mag > u_inf
    is_nz = mag != u0
    is_neg = (raw & u_sign) != u0
    return xp.where(is_nan, xp.nan, xp.where(is_nz, xp.where(is_neg, -1.0, 1.0), 0.0))


def _log_pos_subnormal_safe_impl(x, *, xp):
    u0 = xp.uint64(0)
    u_sign = xp.uint64(_F64_SIGN_MASK)
    u_mag = xp.uint64(_F64_MAG_MASK)
    u_min = xp.uint64(_F64_NORMAL_MIN_BITS)
    x_f64 = xp.asarray(x, dtype=xp.float64)
    raw = _float64_raw_bits_barrier(x_f64, xp=xp)
    mag = raw & u_mag
    is_neg_nz = ((raw & u_sign) != u0) & (mag != u0)
    is_pos_sub = (raw != u0) & (raw < u_min)
    x_s = xp.where(is_pos_sub, _scale_f64_256(xp.where(is_pos_sub, raw, u0), xp=xp), 1.0)
    log_sub = xp.log(x_s) - (_F64_QUAD_SCALE_EXP * math.log(2.0))
    safe_other = xp.where(is_pos_sub | is_neg_nz, 1.0, x_f64)
    return xp.where(is_neg_nz, xp.nan, xp.where(is_pos_sub, log_sub, xp.log(safe_other)))


@jax.custom_jvp
def _safe_inv_jax(y):
    return 1.0 / y


@_safe_inv_jax.defjvp
def _safe_inv_jax_jvp(primals, tangents):
    (y,) = primals
    (dy,) = tangents
    inv = _safe_inv_jax(y)
    t = jax.lax.optimization_barrier(inv * dy)
    return inv, -(t * inv)


@jax.custom_jvp
def _safe_div_jax(a, b):
    # Prevent XLA CPU constant-divisor reciprocal rewrite (a / C -> a * (1 / C)) from flushing
    # 1 / C to 0.0 under FTZ whenever |b| > 2^512 (exact 0-ULP power-of-two exponent shift).
    abs_b = jnp.abs(b)
    big_b = abs_b > jnp.float64(math.ldexp(1.0, 512))
    s_dn = jnp.float64(math.ldexp(1.0, -512))
    a_s = jax.lax.optimization_barrier(jnp.where(big_b, a * s_dn, a))
    b_s = jax.lax.optimization_barrier(jnp.where(big_b, b * s_dn, b))
    return a_s / b_s


@_safe_div_jax.defjvp
def _safe_div_jax_jvp(primals, tangents):
    a, b = primals
    da, db = tangents
    q = _safe_div_jax(a, b)
    t = jax.lax.optimization_barrier(q * db)
    diff = da - t
    abs_b = jnp.abs(b)
    big_b = abs_b > jnp.float64(math.ldexp(1.0, 512))
    tiny_b = (abs_b > 0.0) & (abs_b < jnp.float64(math.ldexp(1.0, -512)))
    s_dn = jnp.float64(math.ldexp(1.0, -512))
    s_up = jnp.float64(math.ldexp(1.0, 512))
    b_s = jnp.where(big_b, b * s_dn, jnp.where(tiny_b, b * s_up, b))
    inv_bs = _safe_inv_jax(b_s)
    dq = jnp.where(
        big_b,
        jax.lax.optimization_barrier(jnp.where(big_b, diff, 0.0) * s_dn) * inv_bs,
        jnp.where(
            tiny_b,
            jax.lax.optimization_barrier(jnp.where(tiny_b, diff, 0.0) * inv_bs) * s_up,
            jnp.where(big_b | tiny_b, 0.0, diff) * inv_bs,
        ),
    )
    return q, dq


@jax.custom_jvp
def _log_pos_subnormal_safe_jax(x):
    return _log_pos_subnormal_safe_impl(x, xp=jnp)


@_log_pos_subnormal_safe_jax.defjvp
def _log_pos_subnormal_safe_jax_jvp(primals, tangents):
    (x,) = primals
    (dx,) = tangents
    out = _log_pos_subnormal_safe_jax(x)
    u0 = jnp.uint64(0)
    u_min = jnp.uint64(_F64_NORMAL_MIN_BITS)
    u_inf = jnp.uint64(_F64_INF_BITS)
    raw = _float64_raw_bits_barrier(x, xp=jnp)
    is_pos_sub = (raw != u0) & (raw < u_min)
    is_pos_norm = (raw >= u_min) & (raw < u_inf)
    big_x = is_pos_norm & (x > jnp.float64(math.ldexp(1.0, 512)))
    s_dn = jnp.float64(math.ldexp(1.0, -512))
    (x_sc,) = _scale_f64_256_vals_jax((jnp.where(is_pos_sub, x, 0.0),))
    x_s = jnp.where(is_pos_sub, x_sc, 1.0)
    inv_xs = jnp.where(is_pos_sub, _safe_inv_jax(x_s), 0.0)
    x_norm_s = jnp.where(big_x, x * s_dn, jnp.where(is_pos_norm, x, 1.0))
    inv_xn = jnp.where(is_pos_norm, _safe_inv_jax(x_norm_s), 0.0)
    scale256 = jnp.float64(2.0**_F64_QUAD_SCALE_EXP)
    dout_norm = jnp.where(
        big_x,
        jax.lax.optimization_barrier(jnp.where(big_x, dx, 0.0) * s_dn) * inv_xn,
        jnp.where(is_pos_norm & (~big_x), dx, 0.0) * inv_xn,
    )
    dout = jnp.where(
        is_pos_sub,
        jax.lax.optimization_barrier(jnp.where(is_pos_sub, dx, 0.0) * inv_xs) * scale256,
        jnp.where(is_pos_norm, dout_norm, 0.0),
    )
    return out, dout


def _log_pos_subnormal_safe(x, *, xp):
    """DAZ/FTZ-immune ``log(x)`` for binary64 (normal or subnormal; negative nonzero -> NaN),
    with exact double-``where`` JAX AD."""
    if xp is jnp:
        return _log_pos_subnormal_safe_jax(jnp.asarray(x, dtype=jnp.float64))
    return _log_pos_subnormal_safe_impl(x, xp=xp)


def _f64_le_subnormal_safe(a, b, *, xp):
    """Exact IEEE-754 ``a <= b`` via monotone total-order ``uint64`` mapping (normalizes ``-0.0``
    to ``+0.0`` and returns ``False`` if either operand is ``NaN``), immune to XLA CPU DAZ/FTZ."""
    u0 = xp.uint64(0)
    u_sign = xp.uint64(_F64_SIGN_MASK)
    u_mag = xp.uint64(_F64_MAG_MASK)
    u_inf = xp.uint64(_F64_INF_BITS)
    u_all = xp.uint64(0xFFFFFFFFFFFFFFFF)
    raw_a, raw_b = _mod_barrier(
        (_float64_raw_bits(a, xp=xp), _float64_raw_bits(b, xp=xp)), xp
    )
    mag_a = raw_a & u_mag
    mag_b = raw_b & u_mag
    any_nan = (mag_a > u_inf) | (mag_b > u_inf)
    ua = xp.where(mag_a == u0, u0, raw_a)
    ub = xp.where(mag_b == u0, u0, raw_b)
    ka = xp.where((ua & u_sign) != u0, ua ^ u_all, ua ^ u_sign)
    kb = xp.where((ub & u_sign) != u0, ub ^ u_all, ub ^ u_sign)
    return (~any_nan) & (ka <= kb)


def _exact_prod_cmp_bounds(low, high, vol, amount, *, xp):
    """Exact real-arithmetic predicate ``low <= amount / vol <= high`` across all IEEE-754
    binary64 inputs (subnormals, normals up to ``DBL_MAX``, zero/negative volumes, ``±inf``, and
    ``NaN``) using FMA-immune 106-bit Veltkamp-Dekker ``_two_prod_unit`` cross-multiplication on
    normalized ``[1, 2)`` significands and ``int64`` exponents (zero division warnings, zero
    overflow/subnormal loss, immune to XLA CPU DAZ/FTZ)."""
    u0 = xp.uint64(0)
    u52 = xp.uint64(52)
    u_sign = xp.uint64(_F64_SIGN_MASK)
    u_mag = xp.uint64(_F64_MAG_MASK)
    u_min = xp.uint64(_F64_NORMAL_MIN_BITS)
    u_inf = xp.uint64(_F64_INF_BITS)
    u_one = xp.uint64(_F64_EXP_ONE_BITS)
    i0 = xp.int64(0)
    i1 = xp.int64(1)
    i_bias_norm = xp.int64(1023)
    i_bias_sub = xp.int64(1023 + _F64_QUAD_SCALE_EXP)

    low_f, high_f, vol_f, amt_f = xp.broadcast_arrays(
        xp.asarray(low, dtype=xp.float64),
        xp.asarray(high, dtype=xp.float64),
        xp.asarray(vol, dtype=xp.float64),
        xp.asarray(amount, dtype=xp.float64),
    )
    raw_l, raw_h, raw_v, raw_a = _mod_barrier(
        (
            _float64_raw_bits(low_f, xp=xp),
            _float64_raw_bits(high_f, xp=xp),
            _float64_raw_bits(vol_f, xp=xp),
            _float64_raw_bits(amt_f, xp=xp),
        ),
        xp,
    )

    def _classify(raw):
        mag = raw & u_mag
        is_nan = mag > u_inf
        is_inf = mag == u_inf
        is_fin = mag < u_inf
        is_zero = mag == u0
        is_neg = ((raw & u_sign) != u0) & (~is_zero) & (~is_nan)
        is_pos = ((raw & u_sign) == u0) & (~is_zero) & (~is_nan)
        fin_nz = is_fin & (~is_zero)
        is_sub = fin_nz & (mag < u_min)
        return mag, is_nan, is_inf, is_fin, is_zero, is_neg, is_pos, fin_nz, is_sub

    mag_l, l_nan, l_inf, l_fin, l_zero, l_neg, l_pos, l_fnz, l_sub = _classify(raw_l)
    mag_h, h_nan, h_inf, h_fin, h_zero, h_neg, h_pos, h_fnz, h_sub = _classify(raw_h)
    mag_v, v_nan, v_inf, v_fin, v_zero, v_neg, _v_pos, v_fnz, v_sub = _classify(raw_v)
    mag_a, a_nan, _a_inf, a_fin, a_zero, a_neg, a_pos, a_fnz, a_sub = _classify(raw_a)

    sl_s, sh_s, sv_s, sa_s = _scale_f64_256_many(
        (
            xp.where(l_sub, mag_l, u0),
            xp.where(h_sub, mag_h, u0),
            xp.where(v_sub, mag_v, u0),
            xp.where(a_sub, mag_a, u0),
        ),
        xp=xp,
    )

    def _me(mag, fnz, is_sub, scaled):
        mag_s = _float64_raw_bits(scaled, xp=xp) & u_mag
        eff = xp.where(is_sub, mag_s, xp.where(fnz, mag, u_one))
        m = _norm_mantissa_f64(eff, xp=xp)
        bias = xp.where(is_sub, i_bias_sub, i_bias_norm)
        e = xp.where(fnz, (eff >> u52).astype(xp.int64) - bias, i0)
        return m, e

    m_l, e_l = _me(mag_l, l_fnz, l_sub, sl_s)
    m_h, e_h = _me(mag_h, h_fnz, h_sub, sh_s)
    m_v, e_v = _me(mag_v, v_fnz, v_sub, sv_s)
    m_a, e_a = _me(mag_a, a_fnz, a_sub, sa_s)

    a_neg_eff = xp.where(v_neg, a_pos, a_neg)
    a_pos_eff = xp.where(v_neg, a_neg, a_pos)

    def _mag_cmp(m_b, e_b):
        hi, lo = _two_prod_unit(m_b, m_v, xp=xp)
        ge2 = hi >= 2.0
        p_hi = xp.where(ge2, 0.5 * hi, hi)
        p_lo = xp.where(ge2, 0.5 * lo, lo)
        e_p = e_b + e_v + xp.where(ge2, i1, i0)
        lt = (e_p < e_a) | ((e_p == e_a) & ((p_hi < m_a) | ((p_hi == m_a) & (p_lo < 0.0))))
        gt = (e_p > e_a) | ((e_p == e_a) & ((p_hi > m_a) | ((p_hi == m_a) & (p_lo > 0.0))))
        return lt, gt

    l_lt, l_gt = _mag_cmp(m_l, e_l)
    h_lt, h_gt = _mag_cmp(m_h, e_h)

    low_le_fin = xp.where(
        l_neg,
        a_zero | a_pos_eff | (a_neg_eff & ~l_lt),
        xp.where(l_zero, a_zero | a_pos_eff, a_pos_eff & ~l_gt),
    )
    high_ge_fin = xp.where(
        h_neg,
        a_neg_eff & ~h_gt,
        xp.where(h_zero, a_zero | a_neg_eff, a_neg_eff | a_zero | (a_pos_eff & ~h_lt)),
    )
    low_ok_fin = xp.where(l_fin, low_le_fin, l_neg)
    high_ok_fin = xp.where(h_fin, high_ge_fin, h_pos)
    in_fin = low_ok_fin & high_ok_fin

    in_a_inf = xp.where(a_pos_eff, h_inf & h_pos, l_inf & l_neg)
    vz_neg = ((raw_a ^ raw_v) & u_sign) != u0
    in_v_zero = (~a_zero) & xp.where(vz_neg, l_inf & l_neg, h_inf & h_pos)
    in_v_inf = v_inf & a_fin & (l_neg | l_zero) & (h_pos | h_zero)

    any_nan = l_nan | h_nan | v_nan | a_nan
    out = xp.where(
        v_fnz,
        xp.where(a_fin, in_fin, in_a_inf),
        xp.where(v_zero, in_v_zero, in_v_inf),
    )
    return (~any_nan) & out


def _mul_subnormal_safe_impl(a, b, *, xp):
    u0 = xp.uint64(0)
    u52 = xp.uint64(52)
    u61 = xp.uint64(61)
    u256 = xp.uint64(_F64_QUAD_SCALE_EXP)
    u600 = xp.uint64(600)
    u1143 = xp.uint64(1143)
    u2047 = xp.uint64(2047)
    u_mag = xp.uint64(_F64_MAG_MASK)
    a_f64 = xp.asarray(a, dtype=xp.float64)
    b_f64 = xp.asarray(b, dtype=xp.float64)
    raw_a, raw_b = _mod_barrier(
        (_float64_raw_bits(a_f64, xp=xp), _float64_raw_bits(b_f64, xp=xp)), xp
    )
    mag_a = raw_a & u_mag
    mag_b = raw_b & u_mag
    e_a = mag_a >> u52
    e_b = mag_b >> u52
    use_sc = (
        (e_a < u2047)
        & (e_b < u2047)
        & (mag_a != u0)
        & (mag_b != u0)
        & ((e_a < u61) | (e_b < u61) | ((e_a + e_b) < u1143))
    )
    sc_a = use_sc & (e_a <= u600)
    sc_b = use_sc & (e_b <= u600)
    a_sc, b_sc = _scale_f64_256_many(
        (xp.where(sc_a, raw_a, u0), xp.where(sc_b, raw_b, u0)), xp=xp
    )
    a_s = xp.where(sc_a, a_sc, xp.where(use_sc, a_f64, 0.0))
    b_s = xp.where(sc_b, b_sc, xp.where(use_sc, b_f64, 0.0))
    sh = xp.where(sc_a, u256, u0) + xp.where(sc_b, u256, u0)
    res_sc = _unscale_f64_pow2_impl(_mod_barrier(a_s * b_s, xp), sh, xp=xp, _barrier_in=False)
    ord_p = xp.where(use_sc, 0.0, a_f64) * xp.where(use_sc, 0.0, b_f64)
    return xp.where(use_sc, res_sc, ord_p)


@jax.custom_jvp
def _mul_subnormal_safe_jax(a, b):
    return _mul_subnormal_safe_impl(a, b, xp=jnp)


@_mul_subnormal_safe_jax.defjvp
def _mul_subnormal_safe_jax_jvp(primals, tangents):
    a, b = primals
    da, db = tangents
    out = _mul_subnormal_safe_jax(a, b)
    u0 = jnp.uint64(0)
    u52 = jnp.uint64(52)
    u_mag = jnp.uint64(_F64_MAG_MASK)
    raw_a, raw_b = _mod_barrier(
        (_float64_raw_bits(a, xp=jnp), _float64_raw_bits(b, xp=jnp)), jnp
    )
    mag_a = raw_a & u_mag
    mag_b = raw_b & u_mag
    sub_a = ((mag_a >> u52) == u0) & (mag_a != u0)
    sub_b = ((mag_b >> u52) == u0) & (mag_b != u0)
    a_sub_s, b_sub_s = _scale_f64_256_vals_jax(
        (jnp.where(sub_a, a, 0.0), jnp.where(sub_b, b, 0.0))
    )
    scale_inv = jnp.float64(2.0 ** (-_F64_QUAD_SCALE_EXP))
    term_a = jnp.where(sub_b, (da * b_sub_s) * scale_inv, da * b)
    term_b = jnp.where(sub_a, (db * a_sub_s) * scale_inv, db * a)
    return out, term_a + term_b


def _mul_subnormal_safe(a, b, *, xp):
    """Exact IEEE-754 ``a * b`` immune to XLA CPU DAZ/FTZ for finite normal/subnormal operands,
    with exact JAX AD."""
    if xp is jnp:
        return _mul_subnormal_safe_jax(
            jnp.asarray(a, dtype=jnp.float64), jnp.asarray(b, dtype=jnp.float64)
        )
    return _mul_subnormal_safe_impl(a, b, xp=xp)


def _div_subnormal_safe_impl(num, den, *, xp):
    u0 = xp.uint64(0)
    u52 = xp.uint64(52)
    u61 = xp.uint64(61)
    u256 = xp.uint64(_F64_QUAD_SCALE_EXP)
    u600 = xp.uint64(600)
    u900 = xp.uint64(900)
    u1200 = xp.uint64(1200)
    u2047 = xp.uint64(2047)
    u_mag = xp.uint64(_F64_MAG_MASK)
    n_f64 = xp.asarray(num, dtype=xp.float64)
    d_f64 = xp.asarray(den, dtype=xp.float64)
    raw_n, raw_d = _mod_barrier(
        (_float64_raw_bits(n_f64, xp=xp), _float64_raw_bits(d_f64, xp=xp)), xp
    )
    mag_n = raw_n & u_mag
    mag_d = raw_d & u_mag
    e_n = mag_n >> u52
    e_d = mag_d >> u52
    use_sc = (
        (e_n < u2047)
        & (e_d < u2047)
        & (mag_d != u0)
        & ((e_n < u61) | (e_d < u61) | ((e_n + u900) < e_d))
    )
    sc_n = use_sc & (e_n <= u1200)
    sc_d = use_sc & (e_d <= u600)
    n_sc, d_sc = _scale_f64_256_many(
        (xp.where(sc_n, raw_n, u0), xp.where(sc_d, raw_d, u0)), xp=xp
    )
    n_s = xp.where(sc_n, n_sc, xp.where(use_sc, n_f64, 0.0))
    d_s = xp.where(sc_d, d_sc, xp.where(use_sc, d_f64, 1.0))
    q_s = _mod_barrier(n_s / xp.where(use_sc, d_s, 1.0), xp)
    sh_down = xp.where(sc_n & ~sc_d, u256, u0)
    q_up = _mod_barrier(
        xp.where(sc_d & ~sc_n, q_s, 0.0) * xp.float64(2.0**_F64_QUAD_SCALE_EXP), xp
    )
    res_sc = xp.where(
        sc_d & ~sc_n, q_up, _unscale_f64_pow2_impl(q_s, sh_down, xp=xp, _barrier_in=False)
    )
    ord_q = xp.where(use_sc, 0.0, n_f64) / xp.where(use_sc, 1.0, d_f64)
    return xp.where(use_sc, res_sc, ord_q)


@jax.custom_jvp
def _div_subnormal_safe_jax(num, den):
    return _div_subnormal_safe_impl(num, den, xp=jnp)


@_div_subnormal_safe_jax.defjvp
def _div_subnormal_safe_jax_jvp(primals, tangents):
    num, den = primals
    dnum, dden = tangents
    q = _div_subnormal_safe_jax(num, den)
    u0 = jnp.uint64(0)
    u52 = jnp.uint64(52)
    u61 = jnp.uint64(61)
    u2047 = jnp.uint64(2047)
    u_mag = jnp.uint64(_F64_MAG_MASK)
    raw_d, raw_q = _mod_barrier(
        (_float64_raw_bits(den, xp=jnp), _float64_raw_bits(q, xp=jnp)), jnp
    )
    mag_d = raw_d & u_mag
    mag_q = raw_q & u_mag
    e_d = mag_d >> u52
    e_q = mag_q >> u52
    low_d = (e_d < u61) & (mag_d != u0)
    norm_d = (e_d >= u61) & (e_d < u2047)
    big_d = norm_d & (jnp.abs(den) > jnp.float64(math.ldexp(1.0, 512)))
    sub_q = (e_q == u0) & (mag_q != u0)
    fin_q = e_q < u2047
    d_low_s, q_sub_s = _scale_f64_256_vals_jax(
        (jnp.where(low_d, den, 0.0), jnp.where(sub_q, q, 0.0))
    )
    scale64 = jnp.float64(math.ldexp(1.0, 64))
    scale192 = jnp.float64(math.ldexp(1.0, _F64_QUAD_SCALE_EXP - 64))
    scale_inv = jnp.float64(2.0 ** (-_F64_QUAD_SCALE_EXP))
    s_dn = jnp.float64(math.ldexp(1.0, -512))
    safe_q = jnp.where(fin_q, q, 0.0)
    # On low-exponent denominators (|den| < 2^-962), lift tangents linearly by 2^64 before
    # forming dnum - q * dden (preventing FTZ flush on subnormal-adjacent products like
    # (2/3) * 2^-1022 while keeping huge tangents up to ~9.7e288 overflow-free), then apply
    # the remaining 2^192 factor after multiplying by 1 / (den * 2^256).
    dnum_64 = jax.lax.optimization_barrier(jnp.where(low_d, dnum, 0.0) * scale64)
    dden_64 = jax.lax.optimization_barrier(jnp.where(low_d, dden, 0.0) * scale64)
    q_dden_low = jnp.where(sub_q, (dden_64 * q_sub_s) * scale_inv, dden_64 * safe_q)
    diff_low = dnum_64 - q_dden_low
    dnum_n = jnp.where(norm_d, dnum, 0.0)
    dden_n = jnp.where(norm_d, dden, 0.0)
    q_dden_norm = jnp.where(sub_q, (dden_n * q_sub_s) * scale_inv, dden_n * safe_q)
    diff_norm = dnum_n - q_dden_norm
    inv_ds = jnp.where(low_d, _safe_inv_jax(jnp.where(low_d, d_low_s, 1.0)), 0.0)
    den_n_s = jnp.where(big_d, den * s_dn, jnp.where(norm_d, den, 1.0))
    inv_dn = jnp.where(norm_d, _safe_inv_jax(den_n_s), 0.0)
    dq_low = jax.lax.optimization_barrier(diff_low * inv_ds) * scale192
    dq_norm = jnp.where(
        big_d,
        jax.lax.optimization_barrier(jnp.where(big_d, diff_norm, 0.0) * s_dn) * inv_dn,
        jnp.where(norm_d & (~big_d), diff_norm, 0.0) * inv_dn,
    )
    dq = jnp.where(low_d, dq_low, jnp.where(norm_d, dq_norm, 0.0))
    return q, dq


def _div_subnormal_safe(num, den, *, xp):
    """Exact IEEE-754 ``num / den`` immune to XLA CPU DAZ/FTZ for finite normal/subnormal
    operands (avoids ``0.0 / 0.0 = NaN`` on subnormal ratios and subnormal quotient flush), with
    exact double-``where`` JAX AD."""
    if xp is jnp:
        return _div_subnormal_safe_jax(
            jnp.asarray(num, dtype=jnp.float64), jnp.asarray(den, dtype=jnp.float64)
        )
    return _div_subnormal_safe_impl(num, den, xp=xp)


def _node_sum_subnormal_safe(values, node, size, *, xp):
    """DAZ/FTZ-immune ``_node_sum(values, node, size, xp=xp)`` preserving subnormal/small-normal
    per-route terms through scatter-addition."""
    u0 = xp.uint64(0)
    u_mag = xp.uint64(_F64_MAG_MASK)
    u_thresh = xp.uint64(_F64_SMALL_CHANGE_THRESH_BITS)
    v_f64 = xp.asarray(values, dtype=xp.float64)
    raw = _float64_raw_bits_barrier(v_f64, xp=xp)
    mag = raw & u_mag
    is_small = (mag != u0) & (mag < u_thresh)
    norm_vals = xp.where(is_small, 0.0, v_f64)
    small_scaled = _scale_f64_256_vals((xp.where(is_small, v_f64, 0.0),), xp=xp)[0]
    s_norm = _node_sum(norm_vals, node, size, xp=xp)
    s_small = _unscale_f64_pow2(
        _node_sum(small_scaled, node, size, xp=xp), xp.uint64(_F64_QUAD_SCALE_EXP), xp=xp
    )
    return _add_subnormal_zero_safe(s_norm, s_small, xp=xp)


def _species_sum_subnormal_safe(values, *, xp, barrier=None):
    """DAZ/FTZ-immune ``species_sum`` preserving subnormal/small-normal species contributions."""
    u0 = xp.uint64(0)
    u_mag = xp.uint64(_F64_MAG_MASK)
    u_thresh = xp.uint64(_F64_SMALL_CHANGE_THRESH_BITS)
    v_f64 = xp.asarray(values, dtype=xp.float64)
    raw = _float64_raw_bits_barrier(v_f64, xp=xp)
    mag = raw & u_mag
    is_small = (mag != u0) & (mag < u_thresh)
    norm_vals = xp.where(is_small, 0.0, v_f64)
    small_scaled = _scale_f64_256_vals((xp.where(is_small, v_f64, 0.0),), xp=xp)[0]
    s_norm = species_sum(norm_vals, xp=xp, barrier=barrier)
    s_small = _unscale_f64_pow2(
        species_sum(small_scaled, xp=xp, barrier=barrier), xp.uint64(_F64_QUAD_SCALE_EXP), xp=xp
    )
    return _add_subnormal_zero_safe(s_norm, s_small, xp=xp)


def _split_subnormal_f64(x, *, xp):
    """Split ``x`` into ``(subnormal_part, normal_or_zero_part)`` via raw magnitude bits,
    immune to XLA CPU DAZ/FTZ."""
    u0 = xp.uint64(0)
    u_min = xp.uint64(_F64_NORMAL_MIN_BITS)
    x_f64 = xp.asarray(x, dtype=xp.float64)
    mag = _float64_mag_bits_barrier(x_f64, xp=xp)
    is_sub = (mag != u0) & (mag < u_min)
    return xp.where(is_sub, x_f64, 0.0), xp.where(is_sub, 0.0, x_f64)


def _pos_part_subnormal_safe_impl(x, *, xp):
    u0 = xp.uint64(0)
    u_sign = xp.uint64(_F64_SIGN_MASK)
    u_mag = xp.uint64(_F64_MAG_MASK)
    u_inf = xp.uint64(_F64_INF_BITS)
    x_f64 = xp.asarray(x, dtype=xp.float64)
    raw = _float64_raw_bits_barrier(x_f64, xp=xp)
    is_nan = (raw & u_mag) > u_inf
    is_neg = (raw & u_sign) != u0
    return xp.where(is_nan, x_f64, xp.where(is_neg, 0.0, x_f64))


@jax.custom_jvp
def _pos_part_subnormal_safe_jax(x):
    return _pos_part_subnormal_safe_impl(x, xp=jnp)


@_pos_part_subnormal_safe_jax.defjvp
def _pos_part_subnormal_safe_jax_jvp(primals, tangents):
    (x,) = primals
    (dx,) = tangents
    out = _pos_part_subnormal_safe_jax(x)
    u0 = jnp.uint64(0)
    u_sign = jnp.uint64(_F64_SIGN_MASK)
    u_mag = jnp.uint64(_F64_MAG_MASK)
    u_inf = jnp.uint64(_F64_INF_BITS)
    raw = _float64_raw_bits_barrier(x, xp=jnp)
    mag = raw & u_mag
    is_nan = mag > u_inf
    is_neg = (raw & u_sign) != u0
    is_zero = mag == u0
    dout = jnp.where(is_nan, dx, jnp.where(is_zero, 0.5 * dx, jnp.where(is_neg, 0.0, dx)))
    return out, dout


def _pos_part_subnormal_safe(x, *, xp):
    """Exact ``max(x, 0.0)`` preserving positive subnormals and NaN, immune to XLA CPU DAZ/FTZ,
    with exact JAX AD."""
    if xp is jnp:
        return _pos_part_subnormal_safe_jax(jnp.asarray(x, dtype=jnp.float64))
    return _pos_part_subnormal_safe_impl(x, xp=xp)


def _neg_part_subnormal_safe_impl(x, *, xp):
    u0 = xp.uint64(0)
    u_sign = xp.uint64(_F64_SIGN_MASK)
    u_mag = xp.uint64(_F64_MAG_MASK)
    u_inf = xp.uint64(_F64_INF_BITS)
    x_f64 = xp.asarray(x, dtype=xp.float64)
    raw = _float64_raw_bits_barrier(x_f64, xp=xp)
    is_nan = (raw & u_mag) > u_inf
    is_neg = (raw & u_sign) != u0
    abs_x = _bits_to_float64(raw & u_mag, xp=xp)
    return xp.where(is_nan, x_f64, xp.where(is_neg, abs_x, 0.0))


@jax.custom_jvp
def _neg_part_subnormal_safe_jax(x):
    return _neg_part_subnormal_safe_impl(x, xp=jnp)


@_neg_part_subnormal_safe_jax.defjvp
def _neg_part_subnormal_safe_jax_jvp(primals, tangents):
    (x,) = primals
    (dx,) = tangents
    out = _neg_part_subnormal_safe_jax(x)
    u0 = jnp.uint64(0)
    u_sign = jnp.uint64(_F64_SIGN_MASK)
    u_mag = jnp.uint64(_F64_MAG_MASK)
    u_inf = jnp.uint64(_F64_INF_BITS)
    raw = _float64_raw_bits_barrier(x, xp=jnp)
    mag = raw & u_mag
    is_nan = mag > u_inf
    is_neg = (raw & u_sign) != u0
    is_zero = mag == u0
    dout = jnp.where(is_nan, dx, jnp.where(is_zero, -0.5 * dx, jnp.where(is_neg, -dx, 0.0)))
    return out, dout


def _neg_part_subnormal_safe(x, *, xp):
    """Exact ``max(-x, 0.0)`` preserving negative subnormal magnitudes and NaN, immune to
    XLA CPU DAZ/FTZ, with exact JAX AD."""
    if xp is jnp:
        return _neg_part_subnormal_safe_jax(jnp.asarray(x, dtype=jnp.float64))
    return _neg_part_subnormal_safe_impl(x, xp=xp)


def _prepare_scaled_h_rates(h, rates, *, xp):
    """Identify low-exponent ``(h, *rates)`` lanes whose product/quadrature can touch the
    subnormal zone, and scale ``h`` and/or ``rates`` by ``2^256`` into 100% normal float64."""
    u0 = xp.uint64(0)
    u52 = xp.uint64(52)
    u61 = xp.uint64(61)
    u256 = xp.uint64(_F64_QUAD_SCALE_EXP)
    u600 = xp.uint64(600)
    u1143 = xp.uint64(1143)
    u2047 = xp.uint64(2047)
    u_mag = xp.uint64(_F64_MAG_MASK)

    h_f64 = xp.asarray(h, dtype=xp.float64)
    r_f64s = [xp.asarray(r, dtype=xp.float64) for r in rates]
    raw_all = _mod_barrier(
        (_float64_raw_bits(h_f64, xp=xp), *(_float64_raw_bits(r, xp=xp) for r in r_f64s)), xp
    )
    raw_h, raw_rs = raw_all[0], list(raw_all[1:])
    mag_h = raw_h & u_mag
    e_h = mag_h >> u52
    mag_rs = [raw & u_mag for raw in raw_rs]
    e_rs = [mag >> u52 for mag in mag_rs]
    max_mag_r = mag_rs[0]
    all_fin = (e_h < u2047) & (e_rs[0] < u2047)
    for mag_r, e_r in zip(mag_rs[1:], e_rs[1:], strict=True):
        max_mag_r = xp.maximum(max_mag_r, mag_r)
        all_fin = all_fin & (e_r < u2047)
    max_e_r = max_mag_r >> u52
    any_nz = (mag_h != u0) & (max_mag_r != u0)
    use_scaled = all_fin & any_nz & ((e_h < u61) | (max_e_r < u61) | ((e_h + max_e_r) < u1143))

    scale_h = use_scaled & (e_h <= u600)
    scale_r = use_scaled & (max_e_r <= u600)
    scaled_all = _scale_f64_256_vals(
        (xp.where(scale_h, h_f64, 0.0), *(xp.where(scale_r, r_f64, 0.0) for r_f64 in r_f64s)),
        xp=xp,
    )
    h_s = xp.where(scale_h, scaled_all[0], xp.where(use_scaled, h_f64, 0.0))
    r_ss = [
        xp.where(scale_r, sc_r, xp.where(use_scaled, r_f64, 0.0))
        for r_f64, sc_r in zip(r_f64s, scaled_all[1:], strict=True)
    ]
    shift_tot = xp.where(scale_h, u256, u0) + xp.where(scale_r, u256, u0)
    return use_scaled, h_s, r_ss, shift_tot


def _change_subnormal_safe(values, net, *, xp):
    """DAZ/FTZ-immune ``_change(values, net, xp=xp)`` preserving subnormal/small-normal route
    extents through stoichiometric multiplication and scatter-addition."""
    u0 = xp.uint64(0)
    u_mag = xp.uint64(_F64_MAG_MASK)
    u_thresh = xp.uint64(_F64_SMALL_CHANGE_THRESH_BITS)
    v_f64 = xp.asarray(values, dtype=xp.float64)
    raw = _float64_raw_bits_barrier(v_f64, xp=xp)
    mag = raw & u_mag
    is_small = (mag != u0) & (mag < u_thresh)
    norm_vals = xp.where(is_small, 0.0, v_f64)
    small_scaled = _scale_f64_256_vals((xp.where(is_small, v_f64, 0.0),), xp=xp)[0]
    dn_norm = _change(norm_vals, net, xp=xp)
    dn_small_scaled = _change(small_scaled, net, xp=xp)
    dn_small = _unscale_f64_pow2(dn_small_scaled, xp.uint64(_F64_QUAD_SCALE_EXP), xp=xp)
    return _add_subnormal_zero_safe(dn_norm, dn_small, xp=xp)


def _ovf_mul_jax(t):
    """Linear overflow multiplier returning ``0.0`` for ``t == 0`` and ``±inf`` for ``|t| >= 1``
    using only finite factors separated by optimization barriers so XLA cannot reassociate
    ``c * c * c`` into ``inf`` and trigger ``inf * 0 = NaN`` in ``jacfwd`` or ``jacrev``."""
    c = jnp.float64(math.ldexp(1.0, 512))
    t1 = jax.lax.optimization_barrier(t * c)
    t2 = jax.lax.optimization_barrier(t1 * c)
    return t2 * c


def _chemical_energy_subnormal_safe_impl(
    safe_n, safe_change, volume, temperature, standard_pJ, *, xp
):
    u0 = xp.uint64(0)
    u_mag = xp.uint64(_F64_MAG_MASK)
    u_inf = xp.uint64(_F64_INF_BITS)
    u_thresh = xp.uint64(_F64_LOW_ADD_THRESH_BITS)
    u_n_cap = xp.uint64(600 << 52)
    u_shift = xp.uint64(_F64_QUAD_SCALE_EXP)
    log_256 = _F64_QUAD_SCALE_EXP * math.log(2.0)
    raw_n, raw_dn, raw_v = _mod_barrier(
        (
            _float64_raw_bits(safe_n, xp=xp),
            _float64_raw_bits(safe_change, xp=xp),
            _float64_raw_bits(volume, xp=xp),
        ),
        xp,
    )
    mag_dn = raw_dn & u_mag

    n_pos = (raw_n != u0) & (raw_n < u_inf)
    vol_ok = (raw_v != u0) & (raw_v < u_inf)
    nv_ok = n_pos & vol_ok
    low_both = nv_ok & (raw_n < u_n_cap) & (mag_dn < u_n_cap)
    low_dn_only = nv_ok & (raw_n >= u_n_cap) & (mag_dn != u0) & (mag_dn < u_thresh)
    low_n_big_dn = nv_ok & (raw_n < u_thresh) & (raw_dn >= u_n_cap) & (raw_dn < u_inf)
    special = low_both | low_dn_only | low_n_big_dn

    fb_ok = (
        nv_ok
        & (~special)
        & (mag_dn < u_inf)
        & ((xp.where(n_pos, safe_n, 1.0) + xp.where(mag_dn < u_inf, safe_change, 0.0)) > 0.0)
    )
    rt = 1e-3 * R * temperature
    n_fb = xp.where(fb_ok, safe_n, 1.0)
    dn_fb = xp.where(fb_ok, safe_change, 0.0)
    safe_vol = xp.where(vol_ok, volume, 1.0)
    if xp is np:
        with np.errstate(over="ignore"):
            c_ratio = n_fb / safe_vol
            x_fb = dn_fb / n_fb
    else:
        c_ratio = n_fb / safe_vol
        x_fb = dn_fb / n_fb
    c_use_sub = (~xp.isfinite(c_ratio)) | (c_ratio <= 0.0)
    ln_n_fb = xp.log(n_fb)
    ln_v = xp.where(vol_ok, xp.log(safe_vol), xp.nan)
    safe_ln_v = xp.where(vol_ok, ln_v, 0.0)
    ln_c_fb = xp.where(
        c_use_sub, ln_n_fb - safe_ln_v, xp.log(xp.where(c_use_sub, 1.0, c_ratio))
    )
    x_fb_ovf = fb_ok & (dn_fb > 0.0) & (~xp.isfinite(x_fb))
    fb_valid = fb_ok & ((xp.isfinite(x_fb) & (x_fb > -1.0)) | x_fb_ovf)
    safe_x_fb = xp.where(fb_valid & (~x_fb_ovf), x_fb, 0.0)
    ln_dn_fb_ovf = xp.log(xp.where(x_fb_ovf, dn_fb, 1.0))
    lx_fb = xp.where(x_fb_ovf, ln_dn_fb_ovf - ln_n_fb, xp.log1p(safe_x_fb))
    t1_fb = xp.where(fb_valid, dn_fb * (ln_c_fb - 1.0), xp.nan)
    t2_fb = xp.where(fb_valid, (n_fb + dn_fb) * lx_fb, xp.nan)
    t_sum_fb = xp.where(x_fb_ovf, dn_fb * (ln_dn_fb_ovf - safe_ln_v - 1.0), t1_fb + t2_fb)
    chemical = xp.where(fb_valid, rt * t_sum_fb, xp.nan)
    chemical_terms = xp.where(fb_valid, rt * (xp.abs(t1_fb) + xp.abs(t2_fb)), xp.nan)
    standard_rows = xp.where(fb_valid, standard_pJ[:, None] * dn_fb, xp.nan)

    n_sc_b, dn_sc_b, dn_sc_o, n_sc_big = _scale_f64_256_vals_impl(
        (
            xp.where(low_both, safe_n, 0.0),
            xp.where(low_both, safe_change, 0.0),
            xp.where(low_dn_only, safe_change, 0.0),
            xp.where(low_n_big_dn, safe_n, 0.0),
        ),
        xp=xp,
    )
    n_s = xp.where(low_both, n_sc_b, 1.0)
    dn_s_both = xp.where(low_both, dn_sc_b, 0.0)
    x_b = _div_subnormal_safe_impl(dn_s_both, n_s, xp=xp)
    both_ok = low_both & xp.isfinite(x_b) & (x_b > -1.0)
    safe_x_b = xp.where(both_ok, x_b, 0.0)
    ln_c_b = xp.log(n_s) - safe_ln_v - log_256
    t1_b = xp.where(both_ok, dn_s_both * (ln_c_b - 1.0), xp.nan)
    t2_b = xp.where(both_ok, (n_s + dn_s_both) * xp.log1p(safe_x_b), xp.nan)

    dn_s_only = xp.where(low_dn_only, dn_sc_o, 0.0)
    ln_c_o = xp.log(xp.where(low_dn_only, safe_n, 1.0)) - safe_ln_v
    t1_o = dn_s_only * (ln_c_o - 1.0)
    t2_o = dn_s_only

    use_scaled = low_both | low_dn_only
    sc_c_in, sc_m_in, sc_s_in = _mod_barrier(
        (
            rt * xp.where(low_both, t1_b + t2_b, t1_o + t2_o),
            rt * xp.where(low_both, xp.abs(t1_b) + xp.abs(t2_b), xp.abs(t1_o) + xp.abs(t2_o)),
            xp.where(
                low_both,
                xp.where(both_ok, standard_pJ[:, None] * dn_s_both, xp.nan),
                standard_pJ[:, None] * dn_s_only,
            ),
        ),
        xp,
    )
    chem_sc = _unscale_f64_pow2_impl(sc_c_in, u_shift, xp=xp, _barrier_in=False)
    mag_sc = _unscale_f64_pow2_impl(sc_m_in, u_shift, xp=xp, _barrier_in=False)
    std_sc = _unscale_f64_pow2_impl(sc_s_in, u_shift, xp=xp, _barrier_in=False)

    dn_big = xp.where(low_n_big_dn, safe_change, 1.0)
    ln_n_big = xp.log(xp.where(low_n_big_dn, n_sc_big, 1.0)) - log_256
    ln_dn_big = xp.log(dn_big)
    t1_big = dn_big * (ln_n_big - safe_ln_v - 1.0)
    t2_big = dn_big * (ln_dn_big - ln_n_big)
    chem_big = rt * dn_big * (ln_dn_big - safe_ln_v - 1.0)
    mag_big = rt * (xp.abs(t1_big) + xp.abs(t2_big))
    std_big = standard_pJ[:, None] * dn_big

    return (
        xp.where(
            ~nv_ok,
            xp.nan,
            xp.where(use_scaled, chem_sc, xp.where(low_n_big_dn, chem_big, chemical)),
        ),
        xp.where(
            ~nv_ok,
            xp.nan,
            xp.where(use_scaled, mag_sc, xp.where(low_n_big_dn, mag_big, chemical_terms)),
        ),
        xp.where(
            ~nv_ok,
            xp.nan,
            xp.where(use_scaled, std_sc, xp.where(low_n_big_dn, std_big, standard_rows)),
        ),
    )


@jax.custom_jvp
def _chemical_energy_subnormal_safe_jax(safe_n, safe_change, volume, temperature, standard_pJ):
    return _chemical_energy_subnormal_safe_impl(
        safe_n, safe_change, volume, temperature, standard_pJ, xp=jnp
    )


@_chemical_energy_subnormal_safe_jax.defjvp
def _chemical_energy_subnormal_safe_jax_jvp(primals, tangents):
    safe_n, safe_change, volume, temperature, standard_pJ = primals
    n_dot, dn_dot, v_dot, t_dot, std_dot = tangents
    chem_out, mag_out, std_out = _chemical_energy_subnormal_safe_jax(
        safe_n, safe_change, volume, temperature, standard_pJ
    )
    u0 = jnp.uint64(0)
    u_mag = jnp.uint64(_F64_MAG_MASK)
    u_inf = jnp.uint64(_F64_INF_BITS)
    u_thresh = jnp.uint64(_F64_LOW_ADD_THRESH_BITS)
    u_n_cap = jnp.uint64(600 << 52)
    u_shift = jnp.uint64(_F64_QUAD_SCALE_EXP)
    log_256 = _F64_QUAD_SCALE_EXP * math.log(2.0)

    raw_n, raw_dn, raw_v = _mod_barrier(
        (
            _float64_raw_bits(safe_n, xp=jnp),
            _float64_raw_bits(safe_change, xp=jnp),
            _float64_raw_bits(volume, xp=jnp),
        ),
        jnp,
    )
    mag_dn = raw_dn & u_mag
    n_pos = (raw_n != u0) & (raw_n < u_inf)
    vol_ok = (raw_v != u0) & (raw_v < u_inf)
    nv_ok = n_pos & vol_ok
    low_both = nv_ok & (raw_n < u_n_cap) & (mag_dn < u_n_cap)
    low_dn_only = nv_ok & (raw_n >= u_n_cap) & (mag_dn != u0) & (mag_dn < u_thresh)
    low_n_big_dn = nv_ok & (raw_n < u_thresh) & (raw_dn >= u_n_cap) & (raw_dn < u_inf)
    special = low_both | low_dn_only | low_n_big_dn

    fb_ok = (
        nv_ok
        & (~special)
        & (mag_dn < u_inf)
        & ((jnp.where(n_pos, safe_n, 1.0) + jnp.where(mag_dn < u_inf, safe_change, 0.0)) > 0.0)
    )
    rt = 1e-3 * R * temperature
    safe_vol = jnp.where(vol_ok, volume, 1.0)
    safe_ln_v = jnp.where(vol_ok, jnp.log(safe_vol), 0.0)

    # Fallback (normal) regime
    n_fb = jnp.where(fb_ok, safe_n, 1.0)
    dn_fb = jnp.where(fb_ok, safe_change, 0.0)
    c_ratio = _safe_div_jax(n_fb, safe_vol)
    c_use_sub = (~jnp.isfinite(c_ratio)) | (c_ratio <= 0.0)
    ln_n_fb = jnp.log(n_fb)
    ln_c_fb = jnp.where(
        c_use_sub, ln_n_fb - safe_ln_v, jnp.log(jnp.where(c_use_sub, 1.0, c_ratio))
    )
    x_fb = _div_subnormal_safe_jax(dn_fb, n_fb)
    x_fb_ovf = fb_ok & (dn_fb > 0.0) & (~jnp.isfinite(x_fb))
    fb_valid = fb_ok & ((jnp.isfinite(x_fb) & (x_fb > -1.0)) | x_fb_ovf)
    safe_x_fb = jnp.where(fb_valid & (~x_fb_ovf), x_fb, 0.0)
    ln_dn_fb_ovf = jnp.log(jnp.where(x_fb_ovf, dn_fb, 1.0))
    lx_fb = jnp.where(x_fb_ovf, ln_dn_fb_ovf - ln_n_fb, jnp.log1p(safe_x_fb))
    t1_fb = jnp.where(fb_valid, dn_fb * (ln_c_fb - 1.0), jnp.nan)
    t2_fb = jnp.where(fb_valid, (n_fb + dn_fb) * lx_fb, jnp.nan)
    t_sum_fb = jnp.where(x_fb_ovf, dn_fb * (ln_dn_fb_ovf - safe_ln_v - 1.0), t1_fb + t2_fb)

    # Scaled (low_both + low_dn_only) and asymptotic (low_n_big_dn) regimes
    n_sc_b, dn_sc_b, dn_sc_o, n_sc_big = _scale_f64_256_vals_jax(
        (
            jnp.where(low_both, safe_n, 0.0),
            jnp.where(low_both, safe_change, 0.0),
            jnp.where(low_dn_only, safe_change, 0.0),
            jnp.where(low_n_big_dn, safe_n, 0.0),
        )
    )
    n_s = jnp.where(low_both, n_sc_b, 1.0)
    dn_s_both = jnp.where(low_both, dn_sc_b, 0.0)
    x_b = _div_subnormal_safe_jax(dn_s_both, n_s)
    both_ok = low_both & jnp.isfinite(x_b) & (x_b > -1.0)
    safe_x_b = jnp.where(both_ok, x_b, 0.0)
    ln_c_b = jnp.log(n_s) - safe_ln_v - log_256
    lx_b = jnp.log1p(safe_x_b)
    t1_b = jnp.where(both_ok, dn_s_both * (ln_c_b - 1.0), jnp.nan)
    t2_b = jnp.where(both_ok, (n_s + dn_s_both) * lx_b, jnp.nan)

    dn_s_only = jnp.where(low_dn_only, dn_sc_o, 0.0)
    safe_n_only = jnp.where(low_dn_only, safe_n, 1.0)
    ln_c_o = jnp.log(safe_n_only) - safe_ln_v
    t1_o = dn_s_only * (ln_c_o - 1.0)
    t2_o = dn_s_only

    dn_big = jnp.where(low_n_big_dn, safe_change, 1.0)
    ln_n_big = jnp.log(jnp.where(low_n_big_dn, n_sc_big, 1.0)) - log_256
    ln_dn_big = jnp.log(dn_big)
    lx_big = ln_dn_big - ln_n_big
    t1_big = dn_big * (ln_n_big - safe_ln_v - 1.0)
    t2_big = dn_big * lx_big
    t_sum_big = dn_big * (ln_dn_big - safe_ln_v - 1.0)

    # Unified exact analytic JVP across all four regimes
    ok_all = fb_valid | both_ok | low_dn_only | low_n_big_dn
    t1_all = jnp.where(
        both_ok, t1_b, jnp.where(low_dn_only, t1_o, jnp.where(low_n_big_dn, t1_big, t1_fb))
    )
    t2_all = jnp.where(
        both_ok, t2_b, jnp.where(low_dn_only, t2_o, jnp.where(low_n_big_dn, t2_big, t2_fb))
    )
    tsum_sgn_src = jnp.where(
        both_ok,
        t1_b + t2_b,
        jnp.where(low_dn_only, t1_o + t2_o, jnp.where(low_n_big_dn, t_sum_big, t_sum_fb)),
    )
    same_sign = (t1_all >= 0.0) == (t2_all >= 0.0)
    s1 = jnp.where(t1_all < 0.0, -1.0, 1.0)
    s2 = jnp.where(t2_all < 0.0, -1.0, 1.0)
    s_sum = jnp.where(tsum_sgn_src < 0.0, -1.0, 1.0)

    # d/dn coefficients (scaled-free for low_both; unscaled after *rt for low_dn_only, with
    # pre-scaled rt when |rt| > 2^260 so d(c_n_o)/d(dn) never overflows rt * 2^256).
    rt_o = jnp.where(low_dn_only & jnp.isfinite(rt), rt, 0.0)
    rt_o_big = jnp.abs(rt_o) > math.ldexp(1.0, 260)
    rt_o_sc = jnp.where(rt_o_big, rt_o * math.ldexp(1.0, -256), 0.0)
    c_n_o = jnp.where(
        rt_o_big,
        _safe_div_jax(rt_o_sc * dn_s_only, safe_n_only),
        _unscale_f64_pow2_jax_b(
            jnp.where(rt_o_big, 0.0, rt_o) * _safe_div_jax(dn_s_only, safe_n_only),
            u_shift,
        ),
    )
    c_sum_n = jnp.where(
        both_ok,
        rt * lx_b,
        jnp.where(
            low_dn_only,
            c_n_o,
            jnp.where(low_n_big_dn, rt * lx_big, jnp.where(fb_valid, rt * lx_fb, 0.0)),
        ),
    )

    # d/d(dn) coefficients
    c_sum_dn_fb = jnp.where(x_fb_ovf, ln_dn_fb_ovf - safe_ln_v, ln_c_fb + lx_fb)
    c_sum_dn = jnp.where(
        both_ok,
        rt * (ln_c_b + lx_b),
        jnp.where(
            low_dn_only,
            rt * ln_c_o + c_n_o,
            jnp.where(
                low_n_big_dn,
                rt * (ln_dn_big - safe_ln_v),
                jnp.where(fb_valid, rt * c_sum_dn_fb, 0.0),
            ),
        ),
    )

    # d/dv term: -rt * (dn / vol), overflow-safe on unscaled regimes and DAZ-safe on scaled regimes
    dn_sc_v = jnp.where(both_ok, dn_s_both, jnp.where(low_dn_only, dn_s_only, 0.0))
    rt_v_big = (both_ok | low_dn_only) & jnp.isfinite(rt) & (jnp.abs(rt) > math.ldexp(1.0, 260))
    rt_v_sc = jnp.where(rt_v_big, rt * math.ldexp(1.0, -256), 0.0)
    rt_dnv_sc_big = _safe_div_jax(rt_v_sc * dn_sc_v, safe_vol)
    rt_dnv_sc_std = jnp.where(rt_v_big, 0.0, rt) * _safe_div_jax(dn_sc_v, safe_vol)
    rt_dnv_sc = jnp.where(rt_v_big, rt_dnv_sc_big, rt_dnv_sc_std)
    dnv_sc_ovf = (both_ok | low_dn_only) & (~jnp.isfinite(rt_dnv_sc))
    c_v_sc = jnp.where(
        rt_v_big,
        jnp.where(dnv_sc_ovf, 0.0, rt_dnv_sc_big),
        _unscale_f64_pow2_jax_b(jnp.where(dnv_sc_ovf, 0.0, rt_dnv_sc_std), u_shift),
    )
    dn_unsc = jnp.where(low_n_big_dn, dn_big, jnp.where(fb_valid, dn_fb, 0.0))
    rt_dnv_unsc = rt * _safe_div_jax(dn_unsc, safe_vol)
    dnv_unsc_ovf = (low_n_big_dn | fb_valid) & (~jnp.isfinite(rt_dnv_unsc))
    dnv_ovf = dnv_sc_ovf | dnv_unsc_ovf
    c_v_fin = jnp.where(
        both_ok | low_dn_only,
        c_v_sc,
        jnp.where(low_n_big_dn | fb_valid, jnp.where(dnv_unsc_ovf, 0.0, rt_dnv_unsc), 0.0),
    )
    sgn_dn_v = jnp.where(
        jnp.where(both_ok | low_dn_only, dn_sc_v, dn_unsc) < 0.0, -1.0, 1.0
    )
    dchem_v = jnp.where(dnv_ovf, -sgn_dn_v * _ovf_mul_jax(v_dot), -c_v_fin * v_dot)

    safe_temp = jnp.where(jnp.isfinite(temperature) & (temperature > 0.0), temperature, 1.0)
    chem_fin_ok = ok_all & jnp.isfinite(chem_out)
    c_chem_t = _safe_div_jax(jnp.where(chem_fin_ok, chem_out, 0.0), safe_temp)
    chem_t_ovf = ok_all & ((~jnp.isfinite(chem_out)) | (~jnp.isfinite(c_chem_t)))
    dchem_t = jnp.where(
        chem_t_ovf,
        jnp.where(chem_out < 0.0, -1.0, 1.0) * _ovf_mul_jax(t_dot),
        jnp.where(ok_all & (~chem_t_ovf), c_chem_t, 0.0) * t_dot,
    )
    mag_fin_ok = ok_all & jnp.isfinite(mag_out)
    c_mag_t = _safe_div_jax(jnp.where(mag_fin_ok, mag_out, 0.0), safe_temp)
    mag_t_ovf = ok_all & ((~jnp.isfinite(mag_out)) | (~jnp.isfinite(c_mag_t)))
    dmag_t = jnp.where(
        mag_t_ovf,
        _ovf_mul_jax(t_dot),
        jnp.where(ok_all & (~mag_t_ovf), c_mag_t, 0.0) * t_dot,
    )

    dchem = c_sum_n * n_dot + c_sum_dn * dn_dot + dchem_v + dchem_t

    # d(mag) for opposite-sign (t1, t2)
    x_big = _div_subnormal_safe_jax(dn_big, jnp.where(low_n_big_dn, safe_n, 1.0))
    x_big_ovf = low_n_big_dn & (~jnp.isfinite(x_big))
    x_any_ovf = x_fb_ovf | x_big_ovf
    safe_x_big = jnp.where(low_n_big_dn & (~x_big_ovf), x_big, 0.0)
    c_mag_n_fin = jnp.where(
        both_ok,
        rt * (s1 * safe_x_b + s2 * (lx_b - safe_x_b)),
        jnp.where(
            low_dn_only,
            s1 * c_n_o,
            jnp.where(
                low_n_big_dn,
                rt * (s1 * safe_x_big + s2 * (lx_big - safe_x_big)),
                jnp.where(fb_valid, rt * (s1 * safe_x_fb + s2 * (lx_fb - safe_x_fb)), 0.0),
            ),
        ),
    )
    c_mag_n_ovf = x_any_ovf | (ok_all & (~jnp.isfinite(c_mag_n_fin)))
    dmag_n_opp = jnp.where(
        c_mag_n_ovf,
        s1 * _ovf_mul_jax(n_dot),
        jnp.where(c_mag_n_ovf, 0.0, c_mag_n_fin) * n_dot,
    )
    c_mag_dn_opp = jnp.where(
        both_ok,
        rt * (s1 * (ln_c_b - 1.0) + s2 * (lx_b + 1.0)),
        jnp.where(
            low_dn_only,
            rt * (s1 * (ln_c_o - 1.0) + s2) + s2 * c_n_o,
            jnp.where(
                low_n_big_dn,
                rt * (s1 * (ln_n_big - safe_ln_v - 1.0) + s2 * (lx_big + 1.0)),
                jnp.where(fb_valid, rt * (s1 * (ln_c_fb - 1.0) + s2 * (lx_fb + 1.0)), 0.0),
            ),
        ),
    )
    dmag = jnp.where(
        same_sign,
        s_sum * (c_sum_n * n_dot + c_sum_dn * dn_dot + dchem_v) + dmag_t,
        dmag_n_opp + c_mag_dn_opp * dn_dot + s1 * dchem_v + dmag_t,
    )
    dstd = (
        jnp.where(ok_all, standard_pJ[:, None], 0.0) * dn_dot
        + jnp.where(ok_all, safe_change, 0.0) * std_dot[:, None]
    )
    return (chem_out, mag_out, std_out), (dchem, dmag, dstd)


def _chemical_energy_subnormal_safe(safe_n, safe_change, volume, temperature, standard_pJ, *, xp):
    """DAZ/FTZ-immune chemical free-energy change, magnitude, and standard term matching
    ``adapter.species_chemical_free_energy_pJ`` identically on normal rows while preserving exact
    scaled evaluation and exact analytic JAX AD across normal, subnormal, equilibrium, and
    overflowing-ratio regimes."""
    if xp is jnp:
        return _chemical_energy_subnormal_safe_jax(
            jnp.asarray(safe_n, dtype=jnp.float64),
            jnp.asarray(safe_change, dtype=jnp.float64),
            jnp.asarray(volume, dtype=jnp.float64),
            jnp.asarray(temperature, dtype=jnp.float64),
            jnp.asarray(standard_pJ, dtype=jnp.float64),
        )
    return _chemical_energy_subnormal_safe_impl(
        safe_n, safe_change, volume, temperature, standard_pJ, xp=xp
    )


def _pow2_f64_jax(exp_i64):
    """Exact IEEE-754 float64 power of two ``2**exp_i64`` for ``exp_i64 in [-1022, 1023]``."""
    bits = (
        (jnp.asarray(exp_i64, dtype=jnp.int64) + jnp.int64(1023)).astype(jnp.uint64)
        << jnp.uint64(52)
    )
    return _bits_to_float64(bits, xp=jnp)


def _norm_mant_exp_jax(x):
    """Decompose finite binary64 ``x`` into ``(mant, exp_i64)`` with ``|mant| in [1, 2)`` (or
    ``(0.0, 0)`` for zero/nonfinite) purely via integer bit ops, immune to DAZ/FTZ."""
    u0 = jnp.uint64(0)
    u52 = jnp.uint64(52)
    u_sign = jnp.uint64(_F64_SIGN_MASK)
    u_mag = jnp.uint64(_F64_MAG_MASK)
    u_frac = jnp.uint64((1 << 52) - 1)
    u_exp1023 = jnp.uint64(1023 << 52)
    u_min = jnp.uint64(_F64_NORMAL_MIN_BITS)
    u_inf = jnp.uint64(_F64_INF_BITS)
    raw = _float64_raw_bits(x, xp=jnp)
    mag = raw & u_mag
    is_sub = (mag != u0) & (mag < u_min)
    is_fin_nz = (mag != u0) & (mag < u_inf)
    sub_f = jnp.where(is_sub, mag, jnp.uint64(1)).astype(jnp.float64)
    sub_raw = _float64_raw_bits(sub_f, xp=jnp)
    frac_bits = jnp.where(is_sub, sub_raw & u_frac, raw & u_frac)
    mant_bits = (raw & u_sign) | u_exp1023 | frac_bits
    mant = jnp.where(is_fin_nz, _bits_to_float64(mant_bits, xp=jnp), 0.0)
    exp_norm = (mag >> u52).astype(jnp.int64) - jnp.int64(1023)
    exp_sub = (sub_raw >> u52).astype(jnp.int64) - jnp.int64(2097)
    exp_out = jnp.where(is_fin_nz, jnp.where(is_sub, exp_sub, exp_norm), jnp.int64(0))
    return mant, exp_out


def _scale_mul_pow2_5step_jax(val, mant, exp_i64):
    """Linearly compute ``val * mant * 2**exp_i64`` across ``exp_i64 in [-2560, 2560]`` with
    five finite power-of-two steps (``mant`` applied at step 5 so only ``|e5| <= 512`` sits
    downstream in reverse mode, preventing ``2^(e3+e4+e5) = +inf`` from multiplying ``0.0``)."""
    i512 = jnp.int64(512)
    e1 = jnp.clip(exp_i64 // jnp.int64(5), -i512, i512)
    r1 = exp_i64 - e1
    e2 = jnp.clip(r1 // jnp.int64(4), -i512, i512)
    r2 = r1 - e2
    e3 = jnp.clip(r2 // jnp.int64(3), -i512, i512)
    r3 = r2 - e3
    e4 = jnp.clip(r3 // jnp.int64(2), -i512, i512)
    e5 = jnp.clip(r3 - e4, -i512, i512)
    t1 = jax.lax.optimization_barrier(val * _pow2_f64_jax(e1))
    t2 = jax.lax.optimization_barrier(t1 * _pow2_f64_jax(e2))
    t3 = jax.lax.optimization_barrier(t2 * _pow2_f64_jax(e3))
    t4 = jax.lax.optimization_barrier(t3 * _pow2_f64_jax(e4))
    return jax.lax.optimization_barrier(t4 * mant) * _pow2_f64_jax(e5)


def _trilinear_pow2_jax(a, b, c, exp_i64, c_exp_i64, ert_shift=None):
    """Compute ``(a * b * c) * 2**exp_i64`` safely across all four 2nd-order AD compositions
    (``ff``, ``fr``, ``rf``, ``rr``) for ``|a| <= 1``, ``|b| <= 2``, and ``c`` with binary
    exponent ``c_exp_i64`` (and derivative scale ``2**(-ert_shift)`` when subnormal-scaled).
    When ``exp_i64 > 0`` and ``c_exp_i64 < 0``, pre-scales ``c`` into ``|c_s| < 1`` (within
    ``dc`` headroom) and groups ``a_s * (b_eff * c_s)`` so padded tiny ``|b| ~ 2^-64`` attenuates
    ``dc`` before ``2^e_out`` in ``fr`` while ``db * c_s`` never overflows. Otherwise cancels
    opposite-sign ``(exp_i64, c_exp_i64)`` into ``e_out`` and splits the remainder evenly,
    clamping ``e_out`` so ``e_out + c_exp_i64 in [-1022, 1020]`` while keeping ``e_a`` finite."""
    i0 = jnp.int64(0)
    i1 = jnp.int64(1)
    i1020 = jnp.int64(1020)
    i1022 = jnp.int64(1022)
    ert_s = i0 if ert_shift is None else jnp.asarray(ert_shift, dtype=jnp.int64)
    b_eff = jnp.where(c == 0.0, jax.lax.stop_gradient(b), b)

    use_bc = (exp_i64 > i0) & (c_exp_i64 < i0)
    e_c = jnp.where(
        use_bc,
        jnp.clip(jnp.minimum(exp_i64, -c_exp_i64 - i1), i0, i1020 + ert_s),
        i0,
    )
    rem_bc = jnp.where(use_bc, exp_i64 - e_c, i0)
    e_out_bc = jnp.clip(rem_bc // jnp.int64(2), -i1020, i1020)
    e_a_bc = jnp.clip(rem_bc - e_out_bc, -i1022, i1022)

    lo_out = jnp.maximum(-i1020, -i1022 - c_exp_i64)
    hi_out = jnp.minimum(i1020, i1020 - c_exp_i64)
    cancel = jnp.where(
        (exp_i64 < i0) & (c_exp_i64 > i0),
        jnp.maximum(exp_i64, -c_exp_i64),
        i0,
    )
    target_out = cancel + (exp_i64 - cancel) // jnp.int64(2)
    e_out_ab = jnp.clip(target_out, lo_out, hi_out)
    e_a_ab = jnp.clip(exp_i64 - e_out_ab, -i1022, i1022)

    e_a = jnp.where(use_bc, e_a_bc, e_a_ab)
    e_out = jnp.where(use_bc, e_out_bc, e_out_ab)
    ea1 = e_a // jnp.int64(2)
    ea2 = e_a - ea1
    ec1 = e_out // jnp.int64(2)
    ec2 = e_out - ec1
    ecs1 = e_c // jnp.int64(2)
    ecs2 = e_c - ecs1

    a_s = jax.lax.optimization_barrier(
        jax.lax.optimization_barrier(a * _pow2_f64_jax(ea1)) * _pow2_f64_jax(ea2)
    )
    c_bc = jnp.where(use_bc, c, 0.0)
    c_s = jax.lax.optimization_barrier(
        jax.lax.optimization_barrier(c_bc * _pow2_f64_jax(ecs1)) * _pow2_f64_jax(ecs2)
    )
    p_bc = jax.lax.optimization_barrier(
        jnp.where(use_bc, a_s, 0.0) * jax.lax.optimization_barrier(b_eff * c_s)
    )
    p_ab = jax.lax.optimization_barrier(
        jax.lax.optimization_barrier(jnp.where(use_bc, 0.0, a_s) * b_eff)
        * jnp.where(use_bc, 0.0, c)
    )
    p = jnp.where(use_bc, p_bc, p_ab)
    return jax.lax.optimization_barrier(p * _pow2_f64_jax(ec1)) * _pow2_f64_jax(ec2)


def _norm_rt_linear_jax(rt):
    """Linearly prepare ``rt == rt_eff * 2**ert_shift`` with ``ert_shift = 0`` for all normal
    or zero ``rt`` (avoiding cancelling ``2^(+-ert)`` round-trips in ``rf``/``rr``!) and
    ``ert_shift = -256`` (via ``_scale_f64_256_vals_jax``) for subnormal ``rt`` (e.g.
    ``2^-1050``), also returning ``rt_eff``'s binary exponent ``e_rt_eff``."""
    u0 = jnp.uint64(0)
    u_mag = jnp.uint64(_F64_MAG_MASK)
    u_min = jnp.uint64(_F64_NORMAL_MIN_BITS)
    raw_rt = _float64_raw_bits(rt, xp=jnp)
    mag_rt = raw_rt & u_mag
    is_sub_rt = (mag_rt != u0) & (mag_rt < u_min)
    (rt_sub_sc,) = _scale_f64_256_vals_jax((jnp.where(is_sub_rt, rt, 0.0),))
    rt_eff = jnp.where(is_sub_rt, rt_sub_sc, rt)
    _, ert_raw = _norm_mant_exp_jax(rt)
    ert_shift = jnp.where(is_sub_rt, jnp.int64(-_F64_QUAD_SCALE_EXP), jnp.int64(0))
    e_rt_eff = ert_raw - ert_shift
    return rt_eff, ert_shift, e_rt_eff


@jax.custom_jvp
def _inv_vol_norm_jax(vol):
    """Primal-only normalized ``1 / vol == inv_m * 2**inv_e`` (with ``pad_v = 64`` only for
    subnormal ``ev < -1022`` so ``d(inv_m)/d(vol)`` stays finite down to ``vol = 2^-1074``)."""
    mv, ev = _norm_mant_exp_jax(vol)
    nz = mv != 0.0
    need_pad = nz & (ev < jnp.int64(-1022))
    pad_v = jnp.where(need_pad, jnp.int64(64), jnp.int64(0))
    pad_sc = jnp.where(need_pad, jnp.float64(math.ldexp(1.0, -64)), jnp.float64(1.0))
    inv_m = jnp.where(nz, (1.0 / jnp.where(nz, mv, 1.0)) * pad_sc, 0.0)
    inv_e = jnp.where(nz, -ev + pad_v, jnp.int64(0))
    return inv_m, inv_e


@_inv_vol_norm_jax.defjvp
def _inv_vol_norm_jax_jvp(primals, tangents):
    (vol,) = primals
    (dvol,) = tangents
    inv_m, inv_e = _inv_vol_norm_jax(vol)
    mv, ev = _norm_mant_exp_jax(vol)
    nz = mv != 0.0
    safe_mv = jnp.where(nz, mv, 1.0)
    dinv_m = _scale_mul_pow2_5step_jax(
        dvol,
        jnp.where(nz, -1.0 / (safe_mv * safe_mv), 0.0),
        jnp.where(nz, jnp.int64(-2) * ev - inv_e, jnp.int64(0)),
    )
    return (inv_m, inv_e), (dinv_m, jnp.zeros(inv_e.shape, jax.dtypes.float0))


@jax.custom_jvp
def _log_vol_scaled_jax(vol):
    """Primal-only subnormal-safe ``log(vol)`` scaled by ``2**(-lv_e)`` (``lv_e = 64`` when
    subnormal ``ev < -1022``) so ``d(log_sc)/d(vol)`` stays finite down to ``vol = 2^-1074``
    and exact (no DAZ flush) up to ``vol = DBL_MAX`` across all four 2nd-order AD modes."""
    mv, ev = _norm_mant_exp_jax(vol)
    nz = mv != 0.0
    lv_e = jnp.where(nz & (ev < jnp.int64(-1022)), jnp.int64(64), jnp.int64(0))
    lv_sc = jnp.where(nz & (ev < jnp.int64(-1022)), jnp.float64(math.ldexp(1.0, -64)), 1.0)
    lv = jnp.where(nz, _log_pos_subnormal_safe_impl(jnp.where(nz, vol, 1.0), xp=jnp) * lv_sc, 0.0)
    return lv, lv_e


@_log_vol_scaled_jax.defjvp
def _log_vol_scaled_jax_jvp(primals, tangents):
    (vol,) = primals
    (dvol,) = tangents
    lv, lv_e = _log_vol_scaled_jax(vol)
    mv, ev = _norm_mant_exp_jax(vol)
    nz = mv != 0.0
    safe_mv = jnp.where(nz, mv, 1.0)
    dlv = _scale_mul_pow2_5step_jax(
        dvol,
        jnp.where(nz, 1.0 / safe_mv, 0.0),
        jnp.where(nz, -ev - lv_e, jnp.int64(0)),
    )
    return (lv, lv_e), (dlv, jnp.zeros(lv_e.shape, jax.dtypes.float0))


_DP_SERIES_CUTOVER = 0.125
_DP_SLOPE_N_COEFFS = tuple(1.0 / (j + 1) for j in range(19))
_DP_SLOPE_DN_COEFFS = tuple(1.0 / (j + 2) for j in range(19))
_DP_H1_COEFFS = tuple(-(j + 1) / (j + 2) for j in range(19))
_DP_H2_COEFFS = tuple(-(j + 1) / (j + 3) for j in range(19))


def _horner_neg_x(x, coeffs):
    """Evaluate ``sum_{j=0}^{len(coeffs)-1} coeffs[j] * (-x)**j`` via Horner's rule."""
    neg_x = -x
    acc = jnp.asarray(coeffs[-1], dtype=jnp.float64)
    for coeff in reversed(coeffs[:-1]):
        acc = acc * neg_x + coeff
    return acc


def _dp_slopes_norm_impl_jax(n, dn):
    """Normalized ``rt``-free slopes ``(mn_m, mn_e, mdn_m, mdn_e)`` of ``mean(n, dn)`` with
    ``slope = m * 2**e`` (zero/invalid -> ``(0.0, 0)``). A 64-bit exponent pad is applied only
    on ``low_n_big_dn`` or subnormal-origin ``n`` or ``n + dn`` (``< 2^-1015`` -> scaled
    ``< 2^-759``) so ``d(m)/d(n, dn)`` stays finite at subnormal endpoints without perturbing
    ordinary ``low_both`` or normal exponents."""
    u0 = jnp.uint64(0)
    u_thresh = jnp.uint64(_F64_LOW_ADD_THRESH_BITS)
    u_sub_pad = jnp.uint64(264 << 52)
    u_n_cap = jnp.uint64(600 << 52)
    u_inf = jnp.uint64(_F64_INF_BITS)
    log_256 = _F64_QUAD_SCALE_EXP * math.log(2.0)
    raw_n = _float64_raw_bits(n, xp=jnp)
    raw_dn = _float64_raw_bits(dn, xp=jnp)
    low_n_big_dn = (raw_n != u0) & (raw_n < u_thresh) & (raw_dn >= u_n_cap) & (raw_dn < u_inf)
    n_ord = jnp.where(low_n_big_dn, 1.0, n)
    dn_ord = jnp.where(low_n_big_dn, 0.0, dn)
    n_end_neg = jnp.where(
        (~low_n_big_dn) & (dn_ord < 0.0) & ((n_ord + dn_ord) > 0.0), n_ord + dn_ord, 1.0
    )
    raw_n_end = _float64_raw_bits(n_end_neg, xp=jnp)
    need_pad = (
        low_n_big_dn
        | ((raw_n != u0) & (raw_n < u_sub_pad))
        | ((raw_n_end != u0) & (raw_n_end < u_sub_pad))
    )
    pad_e = jnp.where(need_pad, jnp.int64(64), jnp.int64(0))
    pad_scale = jnp.where(need_pad, jnp.float64(math.ldexp(1.0, -64)), jnp.float64(1.0))
    (n_sc_big,) = _scale_f64_256_vals_jax((jnp.where(low_n_big_dn, n, 0.0),))
    x_p = _div_subnormal_safe_jax(dn_ord, n_ord)
    x_ovf = (~low_n_big_dn) & (dn_ord > 0.0) & (~jnp.isfinite(x_p))
    neg_depl = (~low_n_big_dn) & (dn_ord < -0.5 * n_ord) & ((n_ord + dn_ord) > 0.0)
    small = (~low_n_big_dn) & (~x_ovf) & (~neg_depl) & (jnp.abs(x_p) <= _DP_SERIES_CUTOVER)
    xs = jnp.where(small, x_p, 0.0)
    xb = jnp.where((~low_n_big_dn) & (~x_ovf) & (~neg_depl) & (~small), x_p, 1.0)
    ln_n_ord = jnp.log(n_ord)
    ln_dn_nz = jnp.log(jnp.where(x_ovf | low_n_big_dn, dn, 1.0))
    n_end_depl = jnp.where(neg_depl, n_ord + dn_ord, 1.0)
    safe_dn_depl = jnp.where(neg_depl, dn_ord, -1.0)
    ln_n_asymp = jnp.log(jnp.where(low_n_big_dn, n_sc_big, 1.0)) - log_256
    lx_depl = jnp.log(n_end_depl) - ln_n_ord
    lx_big = jnp.log1p(xb)

    num_n = jnp.where(
        low_n_big_dn,
        ln_dn_nz - ln_n_asymp,
        jnp.where(
            small,
            _horner_neg_x(xs, _DP_SLOPE_N_COEFFS),
            jnp.where(
                neg_depl,
                lx_depl,
                jnp.where(x_ovf, ln_dn_nz - ln_n_ord, lx_big),
            ),
        ),
    )
    num_dn = jnp.where(
        low_n_big_dn | x_ovf,
        1.0,
        jnp.where(
            small,
            _horner_neg_x(xs, _DP_SLOPE_DN_COEFFS),
            jnp.where(
                neg_depl,
                1.0 - _safe_div_jax(n_ord, safe_dn_depl) * lx_depl,
                1.0 - _safe_div_jax(lx_big, xb),
            ),
        ),
    )
    denom = jnp.where(small, n_ord, jnp.where(low_n_big_dn, dn, dn_ord))
    md, ed = _norm_mant_exp_jax(denom)

    m_nn, e_nn = _norm_mant_exp_jax(num_n)
    v_n = (m_nn != 0.0) & (md != 0.0)
    q_n = jnp.where(v_n, m_nn / jnp.where(v_n, md, 1.0), 0.0)
    qn_m, qn_e = _norm_mant_exp_jax(q_n)
    mn_m = jnp.where(v_n & (qn_m != 0.0), qn_m * pad_scale, 0.0)
    mn_e = jnp.where(v_n & (qn_m != 0.0), e_nn - ed + qn_e + pad_e, jnp.int64(0))

    m_ndn, e_ndn = _norm_mant_exp_jax(num_dn)
    v_dn = (m_ndn != 0.0) & (md != 0.0)
    q_dn = jnp.where(v_dn, m_ndn / jnp.where(v_dn, md, 1.0), 0.0)
    qdn_m, qdn_e = _norm_mant_exp_jax(q_dn)
    mdn_m = jnp.where(v_dn & (qdn_m != 0.0), qdn_m * pad_scale, 0.0)
    mdn_e = jnp.where(v_dn & (qdn_m != 0.0), e_ndn - ed + qdn_e + pad_e, jnp.int64(0))
    return mn_m, mn_e, mdn_m, mdn_e


@jax.custom_jvp
def _dp_slopes_norm_jax(n, dn):
    return _dp_slopes_norm_impl_jax(n, dn)


@_dp_slopes_norm_jax.defjvp
def _dp_slopes_norm_jax_jvp(primals, tangents):
    n, dn = primals
    dn_t, ddn_t = tangents
    mn_m, mn_e, mdn_m, mdn_e = _dp_slopes_norm_jax(n, dn)

    u0 = jnp.uint64(0)
    u_thresh = jnp.uint64(_F64_LOW_ADD_THRESH_BITS)
    u_n_cap = jnp.uint64(600 << 52)
    u_inf = jnp.uint64(_F64_INF_BITS)
    log_256 = _F64_QUAD_SCALE_EXP * math.log(2.0)
    raw_n = _float64_raw_bits(n, xp=jnp)
    raw_dn = _float64_raw_bits(dn, xp=jnp)
    low_n_big_dn = (raw_n != u0) & (raw_n < u_thresh) & (raw_dn >= u_n_cap) & (raw_dn < u_inf)
    (n_sc_big,) = _scale_f64_256_vals_jax((jnp.where(low_n_big_dn, n, 0.0),))
    n_ord = jnp.where(low_n_big_dn, 1.0, n)
    dn_ord = jnp.where(low_n_big_dn, 0.0, dn)
    x_p = _div_subnormal_safe_jax(dn_ord, n_ord)
    x_ovf = (~low_n_big_dn) & (dn_ord > 0.0) & (~jnp.isfinite(x_p))
    neg_depl = (~low_n_big_dn) & (dn_ord < -0.5 * n_ord) & ((n_ord + dn_ord) > 0.0)
    small_h = (~low_n_big_dn) & (~x_ovf) & (~neg_depl) & (jnp.abs(x_p) <= _DP_SERIES_CUTOVER)

    s_dn_512 = jnp.float64(math.ldexp(1.0, -512))
    big_sum = jnp.maximum(jnp.abs(n), jnp.abs(dn)) > jnp.float64(math.ldexp(1.0, 512))
    m_raw = jnp.where(
        low_n_big_dn,
        dn,
        jnp.where(big_sum, n * s_dn_512 + dn * s_dn_512, n + dn),
    )
    mn, en = _norm_mant_exp_jax(n)
    mm, em_raw = _norm_mant_exp_jax(m_raw)
    em = em_raw + jnp.where((~low_n_big_dn) & big_sum, jnp.int64(512), jnp.int64(0))

    # 1. Exact d(mn_m)/dn = (-1 / (n * (n + dn))) * 2**(-mn_e).
    valid_nn = (mn != 0.0) & (mm != 0.0)
    q_nn = jnp.where(valid_nn, -1.0 / jnp.where(valid_nn, mn * mm, 1.0), 0.0)
    ds_n_n = _scale_mul_pow2_5step_jax(
        dn_t, q_nn, jnp.where(valid_nn, -en - em - mn_e, jnp.int64(0))
    )

    # 2. Exact mixed partial d(slope_n)/d(dn) == d(slope_dn)/dn and d(slope_dn)/d(dn).
    xh = jnp.where(small_h, x_p, 0.0)
    xb_h = jnp.where((~low_n_big_dn) & (~x_ovf) & (~neg_depl) & (~small_h), x_p, 1.0)
    ln_n_ord = jnp.log(n_ord)
    ln_dn_nz = jnp.log(jnp.where(x_ovf | low_n_big_dn, dn, 1.0))
    n_end_depl = jnp.where(neg_depl, n_ord + dn_ord, 1.0)
    safe_dn_depl = jnp.where(neg_depl, dn_ord, -1.0)
    ln_n_asymp = jnp.log(jnp.where(low_n_big_dn, n_sc_big, 1.0)) - log_256
    lx_depl = jnp.log(n_end_depl) - ln_n_ord
    lx_big_h = jnp.log1p(xb_h)

    h1_big = jnp.where(
        low_n_big_dn,
        1.0 - (ln_dn_nz - ln_n_asymp),
        jnp.where(
            neg_depl,
            _safe_div_jax(dn_ord, n_end_depl) - lx_depl,
            jnp.where(
                x_ovf,
                1.0 - (ln_dn_nz - ln_n_ord),
                _safe_div_jax(xb_h, 1.0 + xb_h) - lx_big_h,
            ),
        ),
    )
    h1_small = _horner_neg_x(xh, _DP_H1_COEFFS)
    h2_big = jnp.where(
        low_n_big_dn | x_ovf,
        -1.0,
        jnp.where(
            neg_depl,
            -1.0
            - _safe_div_jax(n_ord, n_end_depl)
            + 2.0 * _safe_div_jax(n_ord, safe_dn_depl) * lx_depl,
            -1.0 - _safe_div_jax(1.0, 1.0 + xb_h) + 2.0 * _safe_div_jax(lx_big_h, xb_h),
        ),
    )
    h2_small = _horner_neg_x(xh, _DP_H2_COEFFS)

    safe_dn_nz_h = jnp.where(small_h, 1.0, dn)
    mdn_h, edn_h = _norm_mant_exp_jax(safe_dn_nz_h)
    den2_m = jnp.where(small_h, mn * mn, mdn_h * mdn_h)
    den2_e = jnp.where(small_h, jnp.int64(2) * en, jnp.int64(2) * edn_h)

    mh1, eh1 = _norm_mant_exp_jax(jnp.where(small_h, h1_small, h1_big))
    valid_h1 = (mh1 != 0.0) & (den2_m != 0.0)
    q_h1 = jnp.where(valid_h1, mh1 / jnp.where(valid_h1, den2_m, 1.0), 0.0)
    e_h1 = eh1 - den2_e
    ds_n_dn = _scale_mul_pow2_5step_jax(
        ddn_t, q_h1, jnp.where(valid_h1, e_h1 - mn_e, jnp.int64(0))
    )
    ds_dn_n = _scale_mul_pow2_5step_jax(
        dn_t, q_h1, jnp.where(valid_h1, e_h1 - mdn_e, jnp.int64(0))
    )

    mh2, eh2 = _norm_mant_exp_jax(jnp.where(small_h, h2_small, h2_big))
    valid_h2 = (mh2 != 0.0) & (den2_m != 0.0)
    q_h2 = jnp.where(valid_h2, mh2 / jnp.where(valid_h2, den2_m, 1.0), 0.0)
    ds_dn_dn = _scale_mul_pow2_5step_jax(
        ddn_t, q_h2, jnp.where(valid_h2, eh2 - den2_e - mdn_e, jnp.int64(0))
    )

    z_e_n = jnp.zeros(mn_e.shape, jax.dtypes.float0)
    z_e_dn = jnp.zeros(mdn_e.shape, jax.dtypes.float0)
    return (mn_m, mn_e, mdn_m, mdn_e), (
        ds_n_n + ds_n_dn,
        z_e_n,
        ds_dn_n + ds_dn_dn,
        z_e_dn,
    )


def _divided_potential_subnormal_safe_impl(
    n, dn, vol, rt, standard_pJ, *, xp, return_mean_ndn=False
):
    u0 = xp.uint64(0)
    u_mag = xp.uint64(_F64_MAG_MASK)
    u_inf = xp.uint64(_F64_INF_BITS)
    u_thresh = xp.uint64(_F64_LOW_ADD_THRESH_BITS)
    u_n_cap = xp.uint64(600 << 52)
    log_256 = _F64_QUAD_SCALE_EXP * math.log(2.0)
    raw_n, raw_dn, raw_v = _mod_barrier(
        (
            _float64_raw_bits(n, xp=xp),
            _float64_raw_bits(dn, xp=xp),
            _float64_raw_bits(vol, xp=xp),
        ),
        xp,
    )
    mag_dn = raw_dn & u_mag
    n_pos = (raw_n != u0) & (raw_n < u_inf)
    dn_fin = mag_dn < u_inf
    vol_ok = (raw_v != u0) & (raw_v < u_inf)
    low_both = n_pos & dn_fin & vol_ok & (raw_n < u_n_cap) & (mag_dn < u_n_cap)
    low_n_big_dn = (
        n_pos & dn_fin & vol_ok & (raw_n < u_thresh) & (raw_dn >= u_n_cap) & (raw_dn < u_inf)
    )
    use_ord = n_pos & dn_fin & vol_ok & (~low_both) & (~low_n_big_dn) & (raw_n >= u_thresh)
    use_pair = low_both | use_ord
    n_sc_b, dn_sc_b = _scale_f64_256_vals_impl(
        (xp.where(low_both, n, 0.0), xp.where(low_both, dn, 0.0)), xp=xp
    )
    n_pair = xp.where(low_both, n_sc_b, xp.where(use_ord, n, 1.0))
    dn_pair = xp.where(low_both, dn_sc_b, xp.where(use_ord, dn, 0.0))
    if xp is np:
        with np.errstate(over="ignore"):
            x_p = _div_subnormal_safe_impl(dn_pair, n_pair, xp=xp)
    else:
        x_p = _div_subnormal_safe_impl(dn_pair, n_pair, xp=xp)
    x_ovf = use_pair & (dn_pair > 0.0) & (~xp.isfinite(x_p))
    # Near-empty withdrawal (dn < -0.5 * n): Sterbenz's lemma makes n_end = n + dn bit-exact,
    # avoiding log1p(dn / n) rounding loss near x = -1.
    neg_depl = use_pair & (dn_pair < -0.5 * n_pair) & ((n_pair + dn_pair) > 0.0)
    p_valid = use_pair & (neg_depl | (xp.isfinite(x_p) & (x_p > -1.0)) | x_ovf)
    safe_x = xp.where(p_valid & (~x_ovf) & (~neg_depl), x_p, 0.0)
    small = p_valid & (~x_ovf) & (~neg_depl) & (xp.abs(safe_x) < SERIES_BELOW)
    big = p_valid & (~x_ovf) & (~neg_depl) & (~small)
    xs = xp.where(small, safe_x, 0.0)
    xb = xp.where(big, safe_x, 1.0)
    n_end_depl = xp.where(neg_depl, n_pair + dn_pair, 1.0)
    safe_dn_depl = xp.where(neg_depl, dn_pair, -1.0)
    ln_n_p = xp.log(n_pair)
    mean_pair = xp.where(
        small,
        ln_n_p + (1.0 + xs / 2.0 - (xs * xs) / 6.0),
        xp.where(
            neg_depl,
            ln_n_p + (n_end_depl / safe_dn_depl) * (xp.log(n_end_depl) - ln_n_p),
            xp.where(
                big,
                ln_n_p + ((1.0 + xb) / xb) * xp.log1p(xb),
                xp.where(x_ovf, xp.log(xp.where(x_ovf, dn_pair, 1.0)), xp.nan),
            ),
        ),
    ) - xp.where(low_both, log_256, 0.0)
    mean_big = xp.log(xp.where(low_n_big_dn, dn, 1.0))
    ln_v = xp.where(vol_ok, _log_pos_subnormal_safe(xp.where(vol_ok, vol, 1.0), xp=xp), xp.nan)
    mean_raw = xp.where(use_pair, mean_pair, xp.where(low_n_big_dn, mean_big, xp.nan))
    mean = mean_raw - ln_v - 1.0
    out = xp.where(
        n_pos & dn_fin & vol_ok,
        rt * mean + standard_pJ[:, None],
        xp.where((raw_n == u_inf) & dn_fin & vol_ok, xp.inf, xp.nan),
    )
    out = jax.lax.optimization_barrier(out) if xp is jnp else out
    if return_mean_ndn:
        ok_all = p_valid | low_n_big_dn
        mean_ndn = mean_raw - 1.0
        mean_ndn_out = xp.where(
            ok_all, xp.where(low_both, mean_ndn * math.ldexp(1.0, -64), mean_ndn), 0.0
        )
        return out, mean_ndn_out
    return out


@jax.custom_jvp
def _dp_out_and_mean_jax(n, dn, vol, rt, standard_pJ):
    return _divided_potential_subnormal_safe_impl(
        n, dn, vol, rt, standard_pJ, xp=jnp, return_mean_ndn=True
    )


@_dp_out_and_mean_jax.defjvp
def _dp_out_and_mean_jax_jvp(primals, tangents):
    n, dn, vol, rt, standard_pJ = primals
    n_dot, dn_dot, v_dot, rt_dot, std_dot = tangents
    out, mean_ndn_out = _dp_out_and_mean_jax(n, dn, vol, rt, standard_pJ)
    u0 = jnp.uint64(0)
    u_mag = jnp.uint64(_F64_MAG_MASK)
    u_inf = jnp.uint64(_F64_INF_BITS)
    u_thresh = jnp.uint64(_F64_LOW_ADD_THRESH_BITS)
    u_n_cap = jnp.uint64(600 << 52)

    raw_n = _float64_raw_bits(n, xp=jnp)
    raw_dn = _float64_raw_bits(dn, xp=jnp)
    raw_v = _float64_raw_bits(vol, xp=jnp)
    mag_dn = raw_dn & u_mag
    n_pos = (raw_n != u0) & (raw_n < u_inf)
    dn_fin = mag_dn < u_inf
    vol_ok = (raw_v != u0) & (raw_v < u_inf)
    low_both = n_pos & dn_fin & vol_ok & (raw_n < u_n_cap) & (mag_dn < u_n_cap)
    low_n_big_dn = (
        n_pos & dn_fin & vol_ok & (raw_n < u_thresh) & (raw_dn >= u_n_cap) & (raw_dn < u_inf)
    )
    use_ord = n_pos & dn_fin & vol_ok & (~low_both) & (~low_n_big_dn) & (raw_n >= u_thresh)
    use_pair = low_both | use_ord
    n_sc_b, dn_sc_b = _scale_f64_256_vals_jax(
        (jnp.where(low_both, n, 0.0), jnp.where(low_both, dn, 0.0))
    )
    n_pair = jnp.where(low_both, n_sc_b, jnp.where(use_ord, n, 1.0))
    dn_pair = jnp.where(low_both, dn_sc_b, jnp.where(use_ord, dn, 0.0))
    x_p = _div_subnormal_safe_jax(dn_pair, n_pair)
    x_ovf = use_pair & (dn_pair > 0.0) & (~jnp.isfinite(x_p))
    neg_depl = use_pair & (dn_pair < -0.5 * n_pair) & ((n_pair + dn_pair) > 0.0)
    p_valid = use_pair & (neg_depl | (jnp.isfinite(x_p) & (x_p > -1.0)) | x_ovf)
    safe_vol = jnp.where(vol_ok, vol, 1.0)

    # Single-recursion JVP with rt-free normalized slopes (mn_m, mn_e, mdn_m, mdn_e) and
    # normalized (rt, vol) custom-JVP multipliers: exact across rt = 0 / 2^-1050 / 2^-1022 /
    # 5e305, vol = 2^-1050 / 1e-300 / 4e307, low_both, and 3rd-order d^3(dp)/(d(rt)^2 dn) == 0.
    ok_all = p_valid | low_n_big_dn
    n_slope_in = jnp.where(low_both, n_sc_b, jnp.where(ok_all, n, 1.0))
    dn_slope_in = jnp.where(low_both, dn_sc_b, jnp.where(ok_all, dn, 0.0))
    mn_m, mn_e, mdn_m, mdn_e = _dp_slopes_norm_jax(n_slope_in, dn_slope_in)

    low_e = jnp.where(low_both, jnp.int64(_F64_QUAD_SCALE_EXP), jnp.int64(0))
    n_dot_ok = jnp.where(ok_all, n_dot, 0.0)
    dn_dot_ok = jnp.where(ok_all, dn_dot, 0.0)
    v_dot_ok = jnp.where(ok_all, v_dot, 0.0)
    rt_dot_ok = jnp.where(ok_all, rt_dot, 0.0)
    rt_ok = jnp.where(ok_all, rt, 0.0)
    safe_vol_ok = jnp.where(ok_all, safe_vol, 1.0)
    mn_m_ok = jnp.where(ok_all, mn_m, 0.0)
    mn_e_ok = jnp.where(ok_all, mn_e + low_e, jnp.int64(0))
    mdn_m_ok = jnp.where(ok_all, mdn_m, 0.0)
    mdn_e_ok = jnp.where(ok_all, mdn_e + low_e, jnp.int64(0))

    rt_eff, ert_shift, e_rt_eff = _norm_rt_linear_jax(rt_ok)
    inv_vm, inv_ve = _inv_vol_norm_jax(safe_vol_ok)
    ln_v_sc, lv_e = _log_vol_scaled_jax(safe_vol_ok)

    dout_n = _trilinear_pow2_jax(
        n_dot_ok,
        mn_m_ok,
        rt_eff,
        jnp.where(ok_all, mn_e_ok + ert_shift, jnp.int64(0)),
        e_rt_eff,
        ert_shift,
    )
    dout_dn = _trilinear_pow2_jax(
        dn_dot_ok,
        mdn_m_ok,
        rt_eff,
        jnp.where(ok_all, mdn_e_ok + ert_shift, jnp.int64(0)),
        e_rt_eff,
        ert_shift,
    )
    dout_v = _trilinear_pow2_jax(
        v_dot_ok,
        -inv_vm,
        rt_eff,
        jnp.where(ok_all, inv_ve + ert_shift, jnp.int64(0)),
        e_rt_eff,
        ert_shift,
    )

    mean_e = jnp.where(low_both, jnp.int64(64), jnp.int64(0))
    dout_rt = _scale_mul_pow2_5step_jax(
        rt_dot_ok, jnp.where(ok_all, mean_ndn_out, 0.0), mean_e
    ) + _scale_mul_pow2_5step_jax(rt_dot_ok, -ln_v_sc, lv_e)
    dout = dout_n + dout_dn + dout_v + dout_rt + jnp.where(ok_all, 1.0, 0.0) * std_dot[:, None]

    dmean_ndn_n = _scale_mul_pow2_5step_jax(
        n_dot_ok, mn_m_ok, jnp.where(ok_all, mn_e_ok - mean_e, jnp.int64(0))
    )
    dmean_ndn_dn = _scale_mul_pow2_5step_jax(
        dn_dot_ok, mdn_m_ok, jnp.where(ok_all, mdn_e_ok - mean_e, jnp.int64(0))
    )
    return (out, mean_ndn_out), (dout, dmean_ndn_n + dmean_ndn_dn)


def _divided_potential_subnormal_safe_jax(n, dn, vol, rt, standard_pJ):
    return _dp_out_and_mean_jax(n, dn, vol, rt, standard_pJ)[0]


def _has_collective_teams(p) -> bool:
    """Compile-time static check: True iff ``p`` declares at least one collective team."""
    tp = getattr(p, "reaction_mod_team_params", None)
    return tp is not None and tp.shape[0] > 0


def node_amounts(state, p, *, xp, active=None, outside_active=None):
    """[rows, node] the network's amounts, cells then outside nodes (1 where masked: benign)."""
    rows = p.reaction_rows
    if _has_collective_teams(p):
        cell_amt = _add_subnormal_zero_safe(
            p.amount_reference[rows], state.amount_increment[rows], xp=xp
        )
        out_amt = _add_subnormal_zero_safe(
            p.extracellular_amount_reference[rows],
            state.extracellular_amount_increment[rows],
            xp=xp,
        )
    else:
        cell_amt = p.amount_reference[rows] + state.amount_increment[rows]
        out_amt = (
            p.extracellular_amount_reference[rows] + state.extracellular_amount_increment[rows]
        )
    amounts = xp.concatenate((cell_amt, out_amt), axis=1)
    cell_active = p.active if active is None else active
    out_active = p.outside_active if outside_active is None else outside_active
    mask = xp.concatenate((cell_active, out_active & ~p.reservoir))
    return xp.where(mask[None, :], amounts, 1.0)


class Rates(NamedTuple):
    rate: object  # [route] fmol/s, signed on passive routes.
    affinity: object  # [route] A/RT on passive routes (finite padding elsewhere).
    consumption: object  # [route, entry] fmol/s: what each route's fluxes consume of each entry.


def _passive_ideal_flux(
    fwd_log,
    rev_log,
    passive_scale,
    log_passive_scale,
    passive_explicit,
    *,
    xp,
    signed_zero_idle=True,
):
    """Smooth, overflow/underflow-safe ideal detailed-balance mass-action
    ``(net_rate, affinity, forward, reverse)`` from activity and standard-potential logs.

    - Ordinary active routes (``use_norm``) evaluate ``scale * exp(fwd_log)`` and
      ``scale * exp(rev_log)`` with the smooth signed ``expm1`` form (bit-for-bit identical to
      ``mass_action.reversible_flux_entries`` away from underflow/overflow, with exact non-zero
      JAX autodiff derivatives at equilibrium ``affinity == 0``).
    - Extreme active routes whose product ``passive_scale`` underflows/overflows float64 or whose
      exponents exceed ``|log| > 700`` evaluate in log-space (exact when representable; clean
      ``+inf`` / ``±inf`` fail-closed without ``exp`` overflow warnings when unrepresentable).
    - Explicitly switched-off routes (``multiplier == 0`` or ``k == 0``) never evaluate ``exp``
      and keep finite ``affinity = fwd_log - rev_log`` with optional signed-zero idle rate parity.
    """
    affinity = fwd_log - rev_log
    scale = xp.where(passive_explicit, passive_scale, 0.0)
    max_log = xp.maximum(fwd_log, rev_log)
    use_log = passive_explicit & (
        ~(scale > 0.0)
        | ~xp.isfinite(scale)
        | (scale < 1e-300)
        | (xp.abs(fwd_log) > 700.0)
        | (xp.abs(rev_log) > 700.0)
        | ((log_passive_scale + max_log) > 700.0)
    )
    use_norm = passive_explicit & ~use_log

    norm_scale = xp.where(use_norm, scale, 0.0)
    norm_fwd = norm_scale * xp.exp(xp.where(use_norm, fwd_log, 0.0))
    norm_rev = norm_scale * xp.exp(xp.where(use_norm, rev_log, 0.0))

    log_fwd = xp.where(use_log, log_passive_scale + fwd_log, 0.0)
    log_rev = xp.where(use_log, log_passive_scale + rev_log, 0.0)
    fwd_over = use_log & (log_fwd > LOG_EXP_MAX)
    rev_over = use_log & (log_rev > LOG_EXP_MAX)
    fwd_in = use_log & (log_fwd >= LOG_EXP_MIN) & (log_fwd <= LOG_EXP_MAX)
    rev_in = use_log & (log_rev >= LOG_EXP_MIN) & (log_rev <= LOG_EXP_MAX)
    log_forward = xp.where(
        fwd_over, xp.inf, xp.where(fwd_in, xp.exp(xp.where(fwd_in, log_fwd, 0.0)), 0.0)
    )
    log_reverse = xp.where(
        rev_over, xp.inf, xp.where(rev_in, xp.exp(xp.where(rev_in, log_rev, 0.0)), 0.0)
    )

    forward = xp.where(use_log, log_forward, norm_fwd)
    reverse = xp.where(use_log, log_reverse, norm_rev)

    use_fwd = passive_explicit & (affinity >= 0.0)
    use_rev = passive_explicit & (affinity < 0.0)
    safe_fwd = xp.where(use_fwd & ~((affinity == 0.0) & ~xp.isfinite(forward)), forward, 0.0)
    safe_rev = xp.where(use_rev, reverse, 0.0)
    rate_fwd = safe_fwd * (-xp.expm1(xp.where(use_fwd, -affinity, 0.0)))
    rate_rev = safe_rev * xp.expm1(xp.where(use_rev, affinity, 0.0))
    active_rate = xp.where(affinity >= 0.0, rate_fwd, rate_rev)
    if signed_zero_idle:
        idle_rate = xp.where(xp.isnan(affinity), affinity, xp.where(affinity < 0.0, -0.0, 0.0))
    else:
        idle_rate = 0.0
    net_rate = xp.where(passive_explicit, active_rate, idle_rate)
    return net_rate, affinity, forward, reverse


def route_rates(amounts, net, p, *, xp, one_way=False):
    """Each route's rate at the node amounts [rows, node] (§2.2, Appendix A); with one_way (FR-42,
    static) (Rates, its one-way rates: ([route] forward, [route] reverse) fmol/s)."""
    if hasattr(p, "empty_outside_rows"):
        # FR-74 (static): admission restricts neutral initially_empty networks to driven mass
        # action without catalysts; zero substrates give exact zero rate and Hill factors evaluate
        # cleanly at zero concentration (0 for activation, 1 for inhibition).
        c = amounts[net.entry_row, net.node[:, None]] / net.route_volume[:, None]
        safe_c = xp.where(c == 0, 1.0, c)
        terms = xp.where(net.entry_alpha == 0, 1.0, xp.where(c == 0, 0.0, safe_c**net.entry_alpha))
        driven = net.driven_scale * xp.prod(terms, axis=1)
        kind, slots = p.reaction_factor_kind, p.reaction_factor_slots
        route = slots // max(kind.shape[1], 1)
        row = p.reaction_factor_species.reshape(-1)[slots]
        x = amounts[row, net.node[route]] / net.route_volume[route]
        half = p.reaction_factor_half_saturation_mM.reshape(-1)[slots]
        power = p.reaction_factor_coefficient.reshape(-1)[slots]
        activate = kind.reshape(-1)[slots] == 1
        z = power * (xp.log(xp.where(x == 0, 1.0, x)) - xp.log(half))
        factor = xp.exp(-xp.logaddexp(0.0, xp.where(activate, -z, z)))
        factor = xp.where(x == 0, xp.where(activate, 0.0, 1.0), factor)
        factors = xp.where(kind != 0, _placed(factor, slots, kind.shape, xp=xp), 1.0)
        driven = driven * xp.prod(factors, axis=1)
        zero = xp.zeros_like(driven)
        out = Rates(driven, zero, xp.maximum(-net.entry_nu, 0.0) * driven[:, None])
        return (out, (driven, zero)) if one_way else out
    node_col = net.node[:, None]  # [route, 1]
    safe_amounts = xp.where((amounts > 0.0) & xp.isfinite(amounts), amounts, 1.0)
    log_n = xp.log(safe_amounts)  # [rows, node]
    log_vol = xp.log(net.route_volume)  # [route]
    entry_log_c = log_n[net.entry_row, node_col] - log_vol[:, None]  # [route, entry]
    # Passive: smooth differentiable signed expm1 net rate, affinity, and unidirectional fluxes
    # from the activity logarithms. Log activities and standard-potential differences are masked to
    # passive routes; exponentials are masked to explicitly active passive routes (m > 0 and k > 0)
    # with log-space evaluation when passive_scale underflows/overflows float64 or |log| > 700, so
    # driven routes and switched-off passive routes never overflow exp or produce 0 * inf = NaN,
    # active underflowed-product routes evaluate accurately (or fail closed cleanly on overflow),
    # and ordinary active routes plus passive m == 0 affinities/signed zeros stay bit-for-bit
    # unchanged with exact JAX autodiff derivatives at equilibrium.
    passive_amounts = xp.where(net.passive[:, None], safe_amounts[net.entry_row, node_col], 1.0)
    passive_denom = xp.where(net.passive, net.route_volume, 1.0) * xp.where(
        net.passive, p.reaction_standard_concentration_mM, 1.0
    )
    entry_log_a = xp.where(
        net.passive[:, None], xp.log(passive_amounts / passive_denom[:, None]), 0.0
    )
    passive_dmu = xp.where(net.passive, net.delta_mu_RT, 0.0)
    fwd_log = xp.where(
        net.passive, species_sum(xp.moveaxis(net.entry_alpha * entry_log_a, 1, 0), xp=xp), 0.0
    )
    rev_log = xp.where(
        net.passive,
        species_sum(xp.moveaxis(net.entry_beta * entry_log_a, 1, 0), xp=xp) + passive_dmu,
        0.0,
    )
    passive_explicit = net.passive & net.on & (p.reaction_rate_constant > 0.0)
    safe_mult = xp.where(passive_explicit, net.multiplier, 1.0)
    safe_rate = xp.where(passive_explicit, p.reaction_rate_constant, 1.0)
    log_passive_scale = xp.where(
        passive_explicit,
        xp.log(safe_mult)
        + log_vol
        + xp.log(p.reaction_standard_concentration_mM)
        + xp.log(safe_rate),
        0.0,
    )
    net_rate, affinity, forward, reverse = _passive_ideal_flux(
        fwd_log,
        rev_log,
        net.passive_scale,
        log_passive_scale,
        passive_explicit,
        xp=xp,
        signed_zero_idle=True,
    )
    # Driven: m F k V prod c^alpha (mass action), m F k V c_E c_S / (K_M + c_S) (Michaelis-Menten,
    # with or without its catalyst), the factors in log space, evaluated at the declared factors'
    # slots only (the padding's ln f is 0, placed). One branch each: ln f = -logaddexp(0, s z)
    # with s = -1 on an activation and +1 on an inhibition, and s z is -z or z exactly, so every
    # ln f is bit for bit the two-branch form's, and the sum over the factor axis is unchanged.
    kind, slots = p.reaction_factor_kind, p.reaction_factor_slots
    route = slots // max(kind.shape[1], 1)
    factor_species = p.reaction_factor_species.reshape(-1)[slots]
    x = log_n[factor_species, net.node[route]] - log_vol[route]  # [declared factor] ln x.
    z = p.reaction_factor_coefficient.reshape(-1)[slots] * (
        x - xp.log(p.reaction_factor_half_saturation_mM.reshape(-1)[slots])
    )
    sign = xp.where(kind.reshape(-1)[slots] == 1, -1.0, 1.0)
    log_f = _placed(-xp.logaddexp(0.0, sign * z), slots, kind.shape, xp=xp)
    factor = xp.exp(entity_sum(log_f, axis=1, xp=xp))
    driven_mask = ~net.passive
    substrate = safe_amounts[p.reaction_route_substrate, net.node]
    c_s = xp.where(net.saturable, substrate, 0.0) / net.route_volume
    saturation = xp.where(net.saturable, p.reaction_saturation_mM + c_s, 1.0)
    log_c_cat = log_n[net.catalyst, net.node] - log_vol
    driven_log_c = xp.where(driven_mask[:, None], entry_log_c, 0.0)
    catalysis_log = species_sum(
        xp.moveaxis(net.entry_alpha * driven_log_c, 1, 0), xp=xp
    ) + xp.where(driven_mask & net.has_catalyst, log_c_cat, 0.0)
    driven_scale = xp.where(driven_mask, net.driven_scale, 0.0)
    driven = driven_scale * factor * xp.exp(catalysis_log) / saturation
    rate = xp.where(net.passive, net_rate, driven)
    consumed, produced = xp.maximum(-net.entry_nu, 0.0), xp.maximum(net.entry_nu, 0.0)
    consumption = xp.where(
        net.passive[:, None],
        consumed * xp.where(consumed > 0.0, forward[:, None], 0.0)
        + produced * xp.where(produced > 0.0, reverse[:, None], 0.0),
        consumed * xp.where(consumed > 0.0, driven[:, None], 0.0),
    )
    if not one_way:
        return Rates(rate, affinity, consumption)
    # FR-42 (static): each route's one-way rates, a passive route's two, a driven route's own.
    gross = (xp.where(net.passive, forward, driven), xp.where(net.passive, reverse, 0.0))
    return Rates(rate, affinity, consumption), gross


class _BufferContext(NamedTuple):
    """Bound monoprotic proton-buffer arrays on the combined node axis [cells, then outside]."""

    proton_row: object  # Scalar int64 index into the reaction network's species axis.
    has_proton_row: object  # [rows] bool: True at the network's proton row.
    buffered: object  # [node] bool: active finite nodes buffered for the network's proton row.
    member: object  # [buffer, node] bool: declared inert buffers present at each node.
    binder_mM: object  # [buffer, node] mM: fixed inert buffer totals at each node.
    k_mM: object  # [buffer] mM: monoprotic dissociation constants.
    k_on: object  # [buffer] 1/(mM s): association rate constants for the lag envelope.


def _has_monoprotic_buffer(p):
    """Static: whether layout ``p`` carries a rapid proton buffer closure compatible with
    monoprotic single-ligand free-proton evaluation (version 1 or 1-ligand 2-form general)."""
    fields = type(p)._fields
    if "proton_buffer_rows" in fields:
        return True
    return (
        "binding_rows" in fields
        and p.binding_counts.shape[1:] == (2, 1)
        and p.binding_step_kon.shape == (p.binding_counts.shape[0],)
    )


def _buffer_context(state, net, p, *, xp):
    """Return ``_BufferContext`` when ``p`` carries a monoprotic proton closure, else ``None``
    (statically absent on every unbuffered reaction world)."""
    if not _has_monoprotic_buffer(p):
        return None
    fields = type(p)._fields
    if "proton_buffer_rows" in fields:
        proton_species = p.proton_buffer_rows[0]
        binder_species = p.proton_buffer_rows[1:]
        member = p.proton_buffer_member & net.mask[None, :]
        k_mM = p.proton_buffer_k_mM
        k_on = p.proton_buffer_k_on
        monoprotic = xp.asarray(True)
    else:
        proton_species = p.binding_rows[0]
        binder_species = p.binding_rows[1:]
        member = p.binding_member & net.mask[None, :]
        monoprotic = (
            xp.all(p.binding_present)
            & xp.all(p.binding_counts[:, 0, 0] == 0.0)
            & xp.all(p.binding_counts[:, 1, 0] == 1.0)
        )
        k_mM = xp.where(monoprotic, xp.exp(-p.binding_log_beta[:, 1]), 1.0)
        k_on = p.binding_step_kon
    has_proton_row = p.reaction_rows == proton_species
    has_proton = xp.any(has_proton_row)
    proton_row = xp.argmax(has_proton_row)
    buffered = xp.any(member, axis=0) & has_proton & monoprotic
    binder_amounts = xp.concatenate(
        (
            p.amount_reference[binder_species] + state.amount_increment[binder_species],
            p.extracellular_amount_reference[binder_species]
            + state.extracellular_amount_increment[binder_species],
        ),
        axis=1,
    )
    safe_vol = xp.where(net.mask, net.volume, 1.0)
    binder_mM = xp.where(member, binder_amounts / safe_vol[None, :], 0.0)
    return _BufferContext(
        proton_row=proton_row,
        has_proton_row=has_proton_row,
        buffered=buffered,
        member=member & buffered[None, :],
        binder_mM=xp.where(buffered[None, :], binder_mM, 0.0),
        k_mM=k_mM,
        k_on=k_on,
    )


def _free_proton_amounts(amounts, buf, net, *, xp):
    """Replace total proton equivalents by free proton amounts ``h * V`` at buffered nodes.
    Returns ``(effective_amounts [rows, node], free_h_mM [node], valid)``."""
    safe_vol = xp.where(net.mask, net.volume, 1.0)
    total_mM = xp.where(buf.buffered, amounts[buf.proton_row] / safe_vol, 1.0)
    h_mM, ok = rapid_proton_buffer.free_proton(total_mM, buf.binder_mM, buf.k_mM[:, None], xp=xp)
    valid = xp.all(xp.where(buf.buffered, ok, True))
    free_fmol = xp.where(buf.buffered, h_mM * safe_vol, amounts[buf.proton_row])
    effective = xp.where(
        buf.has_proton_row[:, None] & buf.buffered[None, :], free_fmol[None, :], amounts
    )
    return effective, xp.where(buf.buffered, h_mM, 1.0), valid


def _buffer_energy_change(h0, h1, n0, dn, buf, net, *, xp):
    """Exact multi-binder binding free-energy correction Delta S_c [node] (pJ) over a half-step
    at fixed volume and inert monoprotic binder totals:
    ``Delta S_c = RT V integral_{H_0}^{H_1} ln(h(H) / H) dH``, in cancellation-free log1p form."""
    safe_vol = xp.where(net.mask, net.volume, 1.0)
    n1 = n0 + dn
    active = buf.buffered & (n0 > 0) & (n1 > 0) & (h0 > 0) & (h1 > 0)
    safe_h0 = xp.where(active, h0, 1.0)
    safe_h1 = xp.where(active, h1, 1.0)
    safe_H0 = xp.where(active, n0 / safe_vol, 1.0)
    safe_dH = xp.where(active, dn / safe_vol, 0.0)
    safe_H1 = safe_H0 + safe_dH
    k = buf.k_mM[:, None]
    b = xp.where(buf.member, buf.binder_mM, 0.0)
    denom = 1.0 + species_sum(
        b * k / ((k + safe_h0[None, :]) * (k + safe_h1[None, :])),
        xp=xp,
        barrier=ROW_BARRIER,
    )
    dh = safe_dH / denom
    bound_term = species_sum(
        b * xp.log1p(dh[None, :] / (k + safe_h0[None, :])),
        xp=xp,
        barrier=ROW_BARRIER,
    )
    primitive = (
        safe_dH * xp.log(safe_h0 / safe_H0)
        + safe_H1 * (xp.log1p(dh / safe_h0) - xp.log1p(safe_dH / safe_H0))
        + safe_dH
        - dh
        - bound_term
    )
    return xp.where(active, net.RT * safe_vol * primitive, 0.0)


def _stage_rates_buffered(amounts, net, p, h, buf, *, xp, one_way=False):
    """Buffered counterpart of ``stage_rates``: evaluates rates at free protons, bounds the stage
    by the tighter of total-proton positivity and free-proton relaxation ``V h / (dh/dH)``, and
    enforces the closure's kinetic lag envelope on the total net reaction proton rate."""
    effective, h_mM, free_ok = _free_proton_amounts(amounts, buf, net, xp=xp)
    rates = route_rates(effective, net, p, xp=xp, one_way=one_way)
    rates, *gross = rates if one_way else (rates,)
    safe_vol = xp.where(net.mask, net.volume, 1.0)
    positive_h = buf.buffered & (h_mM > 0)
    safe_h = xp.where(positive_h, h_mM, 1.0)
    dh_dh = rapid_proton_buffer.free_per_total(safe_h, buf.binder_mM, buf.k_mM[:, None], xp=xp)
    eff_proton_fmol = xp.where(positive_h, safe_vol * safe_h / dh_dh, 1.0)
    safe_amounts = xp.where(amounts > 0, amounts, 1.0)
    denom = xp.where(
        buf.has_proton_row[:, None] & positive_h[None, :],
        xp.minimum(safe_amounts, eff_proton_fmol[None, :]),
        amounts,
    )
    load = (
        _scatter_entries(rates.consumption, net.entry_row, net.node, net.rows, net.size, xp=xp)
        / denom
    )
    hl = xp.where(net.mask[None, :], h * load, 0.0)
    net_change = _change(rates.rate, net, xp=xp)
    proton_rate_mM_s = xp.where(buf.buffered, net_change[buf.proton_row] / safe_vol, 0.0)
    env_ok = rapid_proton_buffer.envelope_valid(
        safe_h,
        buf.binder_mM,
        buf.k_mM[:, None],
        buf.k_on[:, None],
        proton_rate_mM_s,
        buf.member,
        xp=xp,
    )
    lag_ok = xp.all(xp.where(buf.buffered, env_ok, True))
    finite_ok = xp.all(xp.isfinite(rates.rate)) & xp.all(xp.isfinite(hl))
    ok = xp.all(hl <= THETA) & free_ok & lag_ok & finite_ok
    return (rates, ok, xp.max(hl, initial=0.0), h_mM, *gross)


def stage_rates(amounts, net, p, h, *, xp, one_way=False):
    """(Rates, the stage condition h max L <= 1/2 at these amounts, max h L); with one_way
    (FR-42, static) the stage's one-way rates last."""
    rates = route_rates(amounts, net, p, xp=xp, one_way=one_way)
    rates, *gross = rates if one_way else (rates,)
    consumed = _scatter_entries(
        rates.consumption, net.entry_row, net.node, net.rows, net.size, xp=xp
    )
    if hasattr(p, "empty_outside_rows"):
        load = consumed / xp.where(amounts == 0, 1.0, amounts)
        load = xp.where((amounts == 0) & (consumed != 0), xp.inf, load)
        hl = xp.where(net.mask[None, :], h * load, 0.0)
        return (rates, xp.all(hl <= THETA), xp.max(hl, initial=0.0), *gross)
    pos_ok = xp.all(xp.where(net.mask[None, :], xp.isfinite(amounts) & (amounts > 0.0), True))
    safe_denom = xp.where((amounts > 0.0) & xp.isfinite(amounts), amounts, 1.0)
    load = consumed / safe_denom
    hl = xp.where(net.mask[None, :], h * load, 0.0)
    finite_ok = xp.all(xp.isfinite(rates.rate)) & xp.all(xp.isfinite(hl))
    return (rates, pos_ok & finite_ok & xp.all(hl <= THETA), xp.max(hl, initial=0.0), *gross)


def _change(values, net, *, xp):
    """[rows, node] sum_r nu_r values_r at each node."""
    return _scatter_entries(
        net.entry_nu * xp.where(net.entry_nu != 0.0, values[:, None], 0.0),
        net.entry_row,
        net.node,
        net.rows,
        net.size,
        xp=xp,
    )


def divided_potential(n, dn, net, *, xp, subnormal_safe=False):
    """mu-bar [rows, node], pJ/fmol: the divided difference of g(n) = RT n (ln(n/V) - 1) + mu°' n
    over the half-step, in its stable form (§3.3; the series 1 + x/2 - x^2/6 for |x| < 1e-6)."""
    if subnormal_safe:
        vol = net.volume[None, :]
        if xp is jnp:
            return _divided_potential_subnormal_safe_jax(
                jnp.asarray(n, dtype=jnp.float64),
                jnp.asarray(dn, dtype=jnp.float64),
                jnp.asarray(vol, dtype=jnp.float64),
                jnp.asarray(net.RT, dtype=jnp.float64),
                jnp.asarray(net.standard_pJ, dtype=jnp.float64),
            )
        return _divided_potential_subnormal_safe_impl(
            n, dn, vol, net.RT, net.standard_pJ, xp=xp
        )
    x = dn / n
    small = xp.abs(x) < SERIES_BELOW
    xs = xp.where(small, x, 0.0)
    ratio = xp.where(
        small, 1.0 + xs / 2 - xs * xs / 6, (1.0 + x) * xp.log1p(x) / xp.where(small, 1.0, x)
    )
    mean = xp.log(n / net.volume[None, :]) + ratio - 1.0
    out = net.RT * mean + net.standard_pJ[:, None]
    # Barrier keeps XLA from fusing divided_potential across the sparse gather into nu * mu-bar,
    # matching liquid_routing.barrier so mixed-node ledger bookings keep their exact dense bits.
    return jax.lax.optimization_barrier(out) if xp is jnp else out


class Step(NamedTuple):
    """One half-step of the network: everything the state update and the bookings read."""

    dn: object  # [rows, node] the net change.
    extent: object  # [route] delta xi.
    written: object  # [rows, node] bool: a row a route with a positive multiplier changes.
    touched: object  # [node] bool: a node with a route with a positive multiplier.
    mixed: object  # [node] bool.
    passive_only: object
    driven_only: object
    free_energy: object  # [node] dG, standard term included, pJ.
    standard: object  # [node] the standard-potential term, pJ.
    magnitude: object  # [node] |terms| of the bookings, pJ.
    heat: object  # [node] pJ.
    work: object  # [node] pJ.
    nonreversing: object  # [route] bool: the hybrid's branch (meaningful on passive routes).
    route_heat: object  # [route] H_r at mixed nodes (0 on driven routes).
    rates: object  # ([route] J at Y1, Y2, Y3), fmol/s.
    affinities: object  # ([route] A/RT at Y1, Y2, Y3), and at the end state below.
    end_affinity: object
    max_hl: object  # The largest h L over the three stages.
    valid: object


def half_step_terms(
    state,
    multiplier,
    h,
    p,
    *,
    xp,
    one_way=False,
    volumes=None,
    active=None,
    outside_active=None,
    stages=False,
):
    """SSPRK(3,3) over h on the network (§4.2, Appendix A) and the bookings (§3.3): a Step; with
    one_way (FR-42, static) (Step, each stage's one-way rates); with stages too (FR-58, static)
    (Step, the one-way rates, (Y1, Y2, Y3) [rows, node] the stage amounts). volumes: network()'s,
    held fixed over the half-step: its concentrations, rates, stage condition and bookings take
    them. active / outside_active: network()'s current activity masks, else None."""
    net = network(
        p, multiplier, xp=xp, volumes=volumes, active=active, outside_active=outside_active
    )
    n = node_amounts(state, p, xp=xp, active=active, outside_active=outside_active)
    buf = _buffer_context(state, net, p, xp=xp)
    if buf is None:
        s1, ok1, l1, *g1 = stage_rates(n, net, p, h, xp=xp, one_way=one_way)
        y2 = n + h * _change(s1.rate, net, xp=xp)
        s2, ok2, l2, *g2 = stage_rates(y2, net, p, h, xp=xp, one_way=one_way)
        y3 = n + h * _change(0.25 * (s1.rate + s2.rate), net, xp=xp)
        s3, ok3, l3, *g3 = stage_rates(y3, net, p, h, xp=xp, one_way=one_way)
    else:
        s1, ok1, l1, h_start, *g1 = _stage_rates_buffered(
            n, net, p, h, buf, xp=xp, one_way=one_way
        )
        y2 = n + h * _change(s1.rate, net, xp=xp)
        s2, ok2, l2, _, *g2 = _stage_rates_buffered(y2, net, p, h, buf, xp=xp, one_way=one_way)
        y3 = n + h * _change(0.25 * (s1.rate + s2.rate), net, xp=xp)
        s3, ok3, l3, _, *g3 = _stage_rates_buffered(y3, net, p, h, buf, xp=xp, one_way=one_way)
    extent = h * (s1.rate + s2.rate + 4.0 * s3.rate) / 6.0
    dn = _change(extent, net, xp=xp)
    end = n + dn
    rows = net.mask[None, :]
    valid = ok1 & ok2 & ok3
    if hasattr(p, "empty_outside_rows"):
        allowed_empty = xp.concatenate(
            (p.empty_cell_rows, p.empty_outside_rows), axis=1
        )[p.reaction_rows]
        for amounts in (y2, y3, end):
            valid &= xp.all(
                xp.where(
                    rows,
                    xp.isfinite(amounts) & ((amounts > 0) | (allowed_empty & (amounts == 0))),
                    True,
                )
            )
    else:
        for amounts in (y2, y3, end):
            valid &= xp.all(xp.where(rows, xp.isfinite(amounts) & (amounts > 0), True))
    # The node's class in this step, from its multipliers (§3.3).
    on = xp.where(net.on, 1.0, 0.0)
    driven_on = _node_sum(xp.where(net.passive, 0.0, on), net.node, net.size, xp=xp) > 0
    passive_on = _node_sum(xp.where(net.passive, on, 0.0), net.node, net.size, xp=xp) > 0
    touched = (driven_on | passive_on) & net.mask
    mixed = driven_on & passive_on & net.mask
    written = (
        _scatter_entries(
            xp.abs(net.entry_nu) * on[:, None],
            net.entry_row,
            net.node,
            net.rows,
            net.size,
            xp=xp,
        )
        > 0
    ) & rows
    # The exact dG of the rows written, anchored at the half-step's start (@3's own term, one row at
    # a time, plus the owned standard-potential term), with its absolute terms.
    change = xp.where(written, dn, 0.0)
    if hasattr(p, "empty_outside_rows"):
        n_end = n + change
        born = (n == 0) & (change > 0)
        emptied = (n > 0) & (n_end == 0)
        anchor = xp.where((n == 0) | emptied, 1.0, n)
        increment = xp.where((n == 0) | emptied, 0.0, change)
    else:
        anchor = xp.where((n > 0.0) & xp.isfinite(n), n, 1.0)
        increment = xp.where(
            (n > 0.0) & xp.isfinite(n) & xp.isfinite(change) & ((n + change) > 0.0),
            change,
            0.0,
        )
    chemical = adapter.species_chemical_free_energy_pJ(
        anchor, increment, net.volume[None, :], p.temperature, xp=xp
    )
    chemical_terms = adapter.species_chemical_magnitude_pJ(
        anchor, increment, net.volume[None, :], p.temperature, xp=xp
    )
    if hasattr(p, "empty_outside_rows"):
        from_empty = (
            net.RT
            * change
            * (xp.log(xp.where(born, change, 1.0) / net.volume[None, :]) - 1.0)
        )
        to_empty = (
            -net.RT * n * (xp.log(xp.where(emptied, n, 1.0) / net.volume[None, :]) - 1.0)
        )
        chemical = xp.where(born, from_empty, xp.where(emptied, to_empty, chemical))
        chemical_terms = xp.where(
            born, xp.abs(from_empty), xp.where(emptied, xp.abs(to_empty), chemical_terms)
        )
    standard_rows = net.standard_pJ[:, None] * (
        change if hasattr(p, "empty_outside_rows") else increment
    )
    free_energy = species_sum(chemical + standard_rows, xp=xp, barrier=ROW_BARRIER)
    standard = species_sum(standard_rows, xp=xp, barrier=ROW_BARRIER)
    magnitude = species_sum(chemical_terms + xp.abs(standard_rows), xp=xp, barrier=ROW_BARRIER)
    # The hybrid at mixed nodes (§3.3): a passive route keeps its share only when it does not
    # reverse within the step (three stage rates and the end-state affinity of one nonzero sign)
    # and its endpoint share is non-negative, else its stage quadrature of RT A J >= 0.
    if buf is None:
        end_for_affinity = (
            xp.where(end == 0, 1.0, end)
            if hasattr(p, "empty_outside_rows")
            else xp.where((end > 0.0) & xp.isfinite(end), end, 1.0)
        )
    else:
        safe_end = xp.where((end > 0.0) & xp.isfinite(end), end, 1.0)
        end_for_affinity, h_end, end_free_ok = _free_proton_amounts(safe_end, buf, net, xp=xp)
        valid &= end_free_ok
        binding_change = _buffer_energy_change(
            h_start, h_end, anchor[buf.proton_row], increment[buf.proton_row], buf, net, xp=xp
        )
        free_energy = free_energy + binding_change
        magnitude = magnitude + xp.abs(binding_change)
    end_passive_amounts = xp.where(
        net.passive[:, None], end_for_affinity[net.entry_row, net.node[:, None]], 1.0
    )
    end_passive_denom = xp.where(net.passive, net.route_volume, 1.0) * xp.where(
        net.passive, p.reaction_standard_concentration_mM, 1.0
    )
    end_log_a = xp.where(
        net.passive[:, None], xp.log(end_passive_amounts / end_passive_denom[:, None]), 0.0
    )
    end_passive_dmu = xp.where(net.passive, net.delta_mu_RT, 0.0)
    end_affinity = xp.where(
        net.passive,
        species_sum(xp.moveaxis(net.entry_alpha * end_log_a, 1, 0), xp=xp)
        - (species_sum(xp.moveaxis(net.entry_beta * end_log_a, 1, 0), xp=xp) + end_passive_dmu),
        0.0,
    )
    sign = xp.sign(s1.rate)
    nonreversing = (
        (sign != 0)
        & (xp.sign(s2.rate) == sign)
        & (xp.sign(s3.rate) == sign)
        & (xp.sign(end_affinity) == sign)
    )
    potential = divided_potential(anchor, increment, net, xp=xp)
    entry_potential = potential[net.entry_row, net.node[:, None]]
    safe_extent = xp.where(xp.isfinite(extent), extent, 0.0)
    share = -safe_extent * species_sum(xp.moveaxis(net.entry_nu * entry_potential, 1, 0), xp=xp)
    q_mask = net.passive & net.on
    quadrature = (
        h
        * net.RT
        * (
            xp.where(q_mask, s1.rate, 0.0) * xp.where(q_mask, s1.affinity, 0.0)
            + xp.where(q_mask, s2.rate, 0.0) * xp.where(q_mask, s2.affinity, 0.0)
            + 4.0 * xp.where(q_mask, s3.rate, 0.0) * xp.where(q_mask, s3.affinity, 0.0)
        )
        / 6.0
    )
    route_heat = xp.where(
        net.passive & net.on, xp.where(nonreversing & (share >= 0.0), share, quadrature), 0.0
    )
    mixed_heat = _node_sum(route_heat, net.node, net.size, xp=xp)
    passive_only = passive_on & ~driven_on & net.mask
    driven_only = driven_on & ~passive_on & net.mask
    heat = xp.where(mixed, mixed_heat, xp.where(passive_only, -free_energy, 0.0))
    work = xp.where(mixed, free_energy + heat, xp.where(driven_only, free_energy, 0.0))
    magnitude = magnitude + xp.where(mixed, xp.abs(heat), 0.0)
    for value in (free_energy, heat, work, magnitude):
        valid &= xp.all(xp.where(net.mask, xp.isfinite(value), True))
    max_hl = xp.maximum(xp.maximum(l1, l2), l3)
    step = Step(
        dn,
        extent,
        written,
        touched,
        mixed,
        passive_only,
        driven_only,
        free_energy,
        standard,
        magnitude,
        heat,
        work,
        nonreversing,
        route_heat,
        (s1.rate, s2.rate, s3.rate),
        (s1.affinity, s2.affinity, s3.affinity),
        end_affinity,
        max_hl,
        valid,
    )
    if stages:  # FR-58 (static): the stage amounts, as computed above.
        return step, (*g1, *g2, *g3), (n, y2, y3)
    return (step, (*g1, *g2, *g3)) if one_way else step


def _own_valid(state, p, *, xp):
    """Finite, and signed as booked: the material accumulators and magnitudes >= 0, a driven
    route's extent >= 0. The heat's sign is the composite's dissipation check's (-1e-12 pJ), since
    a passive-only node books -dG, which rounding can leave at about -1e-18 pJ (§3.3)."""
    valid = xp.asarray(True)
    for name in NON_NEGATIVE_FIELDS:
        value = getattr(state, name)
        valid &= xp.all(xp.isfinite(value)) & xp.all(value >= 0)
    for name in SIGNED_FIELDS:
        valid &= xp.all(xp.isfinite(getattr(state, name)))
    driven = p.reaction_route_law != PASSIVE
    return valid & xp.all(xp.where(driven, state.reaction_extent_fmol >= 0, True))


def reactions_domain_valid(state, p, *, xp):
    """Its own fields (finite, signed as booked, zero on padding and off the network's rows) and
    the network's rows (finite and positive at active cells and finite outside nodes)."""
    valid = _own_valid(state, p, xp=xp)
    rows = p.reaction_rows
    listed = _species_mask(rows, state.amount_increment.shape[0], xp=xp)
    finite = p.outside_active & ~p.reservoir
    for names, mask in ((CELL_FIELDS, p.active), (OUTSIDE_FIELDS, finite)):
        for name in names:
            value = getattr(state, name)
            where = mask if value.ndim == 1 else listed[:, None] & mask[None, :]
            valid &= xp.all(xp.where(where, True, value == 0))
    if _has_collective_teams(p):
        cells = _add_subnormal_zero_safe(
            p.amount_reference[rows], state.amount_increment[rows], xp=xp
        )
        nodes = _add_subnormal_zero_safe(
            p.extracellular_amount_reference[rows],
            state.extracellular_amount_increment[rows],
            xp=xp,
        )
        valid &= xp.all(xp.where(p.active[None, :], _is_pos_finite_f64(cells, xp=xp), True))
        if hasattr(p, "empty_outside_rows"):
            allowed_empty = p.empty_outside_rows[rows]
            valid &= xp.all(
                xp.where(
                    finite[None, :],
                    _is_pos_finite_f64(nodes, xp=xp)
                    | (allowed_empty & (_float64_mag_bits_barrier(nodes, xp=xp) == xp.uint64(0))),
                    True,
                )
            )
        else:
            valid &= xp.all(xp.where(finite[None, :], _is_pos_finite_f64(nodes, xp=xp), True))
        return valid
    cells = p.amount_reference[rows] + state.amount_increment[rows]
    nodes = p.extracellular_amount_reference[rows] + state.extracellular_amount_increment[rows]
    valid &= xp.all(xp.where(p.active[None, :], xp.isfinite(cells) & (cells > 0), True))
    if hasattr(p, "empty_outside_rows"):
        allowed_empty = p.empty_outside_rows[rows]
        valid &= xp.all(
            xp.where(
                finite[None, :],
                xp.isfinite(nodes) & ((nodes > 0) | (allowed_empty & (nodes == 0))),
                True,
            )
        )
    else:
        valid &= xp.all(xp.where(finite[None, :], xp.isfinite(nodes) & (nodes > 0), True))
    return valid


def _split(values, n):
    return values[..., :n], values[..., n:]


def reactions_half_step(
    state,
    multiplier,
    h,
    p,
    *,
    xp=jnp,
    labels=None,
    volumes=None,
    active=None,
    outside_active=None,
    stages=False,
):
    """(state after h of the network, validity): the network's rows and the operator's own fields,
    each entry selected where a route with a positive multiplier writes it, else its start value
    (never offset by a computed zero, §4.5). With labels (FR-42, D289; static), also its one-way
    moves (one_way_moves); with stages too (FR-58, static), also its ConversionStages
    (conversion_stages). volumes: the view's current volumes, or None (network()). active /
    outside_active: the view's current activity masks (FR-90 / FR-73 Phase B1), or None."""
    if labels is None:
        step = half_step_terms(
            state,
            multiplier,
            h,
            p,
            xp=xp,
            volumes=volumes,
            active=active,
            outside_active=outside_active,
        )
    elif stages:
        step, gross, amounts = half_step_terms(
            state,
            multiplier,
            h,
            p,
            xp=xp,
            one_way=True,
            volumes=volumes,
            active=active,
            outside_active=outside_active,
            stages=True,
        )
    else:
        step, gross = half_step_terms(
            state,
            multiplier,
            h,
            p,
            xp=xp,
            one_way=True,
            volumes=volumes,
            active=active,
            outside_active=outside_active,
        )
    rows = p.reaction_rows
    n = p.active.shape[0]
    cell_rows, outside_rows = _split(step.written, n)
    cell_dn, outside_dn = _split(step.dn, n)
    cell_on, outside_on = _split(step.touched, n)

    def rows_update(full, written, values):
        old = full[rows]
        return set_rows(full, rows, xp.where(written, old + values, old), xp=xp)

    def nodes_update(old, touched, values):
        return xp.where(touched, old + values, old)

    heat, work = _split(step.heat, n), _split(step.work, n)
    standard, magnitude = _split(step.standard, n), _split(step.magnitude, n)
    new = state._replace(
        amount_increment=rows_update(state.amount_increment, cell_rows, cell_dn),
        extracellular_amount_increment=rows_update(
            state.extracellular_amount_increment, outside_rows, outside_dn
        ),
        reaction_extent_fmol=xp.where(
            multiplier > 0
            if (active is None and outside_active is None)
            else (
                (multiplier > 0)
                & xp.concatenate(
                    (
                        p.active if active is None else active,
                        (p.outside_active if outside_active is None else outside_active)
                        & ~p.reservoir,
                    )
                )[
                    xp.where(
                        p.reaction_route_outside,
                        n + p.reaction_route_node,
                        p.reaction_route_node,
                    )
                ]
            ),
            state.reaction_extent_fmol + step.extent,
            state.reaction_extent_fmol,
        ),
        reaction_produced_fmol=rows_update(
            state.reaction_produced_fmol, cell_rows, xp.maximum(cell_dn, 0.0)
        ),
        reaction_consumed_fmol=rows_update(
            state.reaction_consumed_fmol, cell_rows, xp.maximum(-cell_dn, 0.0)
        ),
        reaction_outside_produced_fmol=rows_update(
            state.reaction_outside_produced_fmol, outside_rows, xp.maximum(outside_dn, 0.0)
        ),
        reaction_outside_consumed_fmol=rows_update(
            state.reaction_outside_consumed_fmol, outside_rows, xp.maximum(-outside_dn, 0.0)
        ),
        reaction_dissipated_energy_pJ=nodes_update(
            state.reaction_dissipated_energy_pJ, cell_on, heat[0]
        ),
        reaction_outside_dissipated_energy_pJ=nodes_update(
            state.reaction_outside_dissipated_energy_pJ, outside_on, heat[1]
        ),
        reaction_work_pJ=nodes_update(state.reaction_work_pJ, cell_on, work[0]),
        reaction_outside_work_pJ=nodes_update(state.reaction_outside_work_pJ, outside_on, work[1]),
        reaction_standard_energy_pJ=nodes_update(
            state.reaction_standard_energy_pJ, cell_on, standard[0]
        ),
        reaction_outside_standard_energy_pJ=nodes_update(
            state.reaction_outside_standard_energy_pJ, outside_on, standard[1]
        ),
        reaction_energy_magnitude_pJ=nodes_update(
            state.reaction_energy_magnitude_pJ, cell_on, magnitude[0]
        ),
        reaction_outside_energy_magnitude_pJ=nodes_update(
            state.reaction_outside_energy_magnitude_pJ, outside_on, magnitude[1]
        ),
    )
    valid = step.valid & _own_valid(new, p, xp=xp)
    if labels is None:
        return new, valid
    moves = one_way_moves(
        gross, multiplier, h, p, labels, xp=xp, active=active, outside_active=outside_active
    )
    if not stages:
        return new, valid, moves
    return new, valid, moves, conversion_stages(gross, amounts, h, p, labels, xp=xp)


def conversion_stages(gross, amounts, h, p, labels, *, xp=jnp):
    """FR-58's ConversionStages (contract): the labelled rows' amounts at the three stages [3, m,
    node], each taken from the network's own stage amounts Y1, Y2 and Y3 (1 for a labelled row the
    network does not hold: benign, never read), and each route's one-way amounts at each stage
    [3, route], h times its stage's forward and reverse rates."""
    label_rows = xp.asarray(labels[0])
    match = p.reaction_rows[None, :] == label_rows[:, None]  # [m, network rows]
    own, at = xp.any(match, axis=1)[:, None], xp.argmax(match, axis=1)
    held = xp.stack([xp.where(own, y[at], 1.0) for y in amounts])
    if _has_collective_teams(p):
        forward = _mul_subnormal_safe(h, xp.stack([f for f, _ in gross]), xp=xp)
        reverse = _mul_subnormal_safe(h, xp.stack([r for _, r in gross]), xp=xp)
    else:
        forward = xp.stack([h * f for f, _ in gross])
        reverse = xp.stack([h * r for _, r in gross])
    return ConversionStages(held, forward, reverse)


def one_way_moves(gross, multiplier, h, p, labels, *, xp=jnp, active=None, outside_active=None):
    """(out [m, node], into [m, label, node], ()) of the labelled rows over a half-step h (FR-42's
    interface, operators/contract.py; the network's node axis, cells then outside nodes). Each
    route's one-way extents, forward and reverse, are the SSPRK(3,3) combination of its stages'
    one-way rates, as its extent is of its net rates (a driven route's forward extent is its
    extent, its reverse 0; FR-42's stage 3 adds a passive route's two). The forward extent
    consumes max(-nu, 0) and makes max(nu, 0), the reverse the opposite, so a species on both
    sides of a route counts its net in each direction. Out is what they consume, into what they
    make, at the arrival label. Into minus out is each row's booked move, at rounding."""
    net = network(p, multiplier, xp=xp, active=active, outside_active=outside_active)
    (f1, r1), (f2, r2), (f3, r3) = gross
    forward = h * (f1 + f2 + 4.0 * f3) / 6.0
    reverse = h * (r1 + r2 + 4.0 * r3) / 6.0
    consumed, produced = xp.maximum(-net.entry_nu, 0.0), xp.maximum(net.entry_nu, 0.0)
    if _has_collective_teams(p):
        use_f, h_fs, (f1_s, f2_s, f3_s), sh_f = _prepare_scaled_h_rates(h, (f1, f2, f3), xp=xp)
        fwd_q_s = _mod_barrier(
            (
                _mod_barrier(h_fs * f1_s, xp)
                + _mod_barrier(h_fs * f2_s, xp)
                + _mod_barrier(4.0 * _mod_barrier(h_fs * f3_s, xp), xp)
            )
            / 6.0,
            xp,
        )
        forward = xp.where(
            use_f, _unscale_f64_pow2(fwd_q_s, sh_f, xp=xp, _barrier_in=False), forward
        )
        use_r, h_rs, (r1_s, r2_s, r3_s), sh_r = _prepare_scaled_h_rates(h, (r1, r2, r3), xp=xp)
        rev_q_s = _mod_barrier(
            (
                _mod_barrier(h_rs * r1_s, xp)
                + _mod_barrier(h_rs * r2_s, xp)
                + _mod_barrier(4.0 * _mod_barrier(h_rs * r3_s, xp), xp)
            )
            / 6.0,
            xp,
        )
        reverse = xp.where(
            use_r, _unscale_f64_pow2(rev_q_s, sh_r, xp=xp, _barrier_in=False), reverse
        )
        u0 = xp.uint64(0)
        u_mag = xp.uint64(_F64_MAG_MASK)
        u_thresh = xp.uint64(_F64_SMALL_CHANGE_THRESH_BITS)
        raw_fwd, raw_rev = _mod_barrier(
            (_float64_raw_bits(forward, xp=xp), _float64_raw_bits(reverse, xp=xp)), xp
        )
        mag_fwd = raw_fwd & u_mag
        mag_rev = raw_rev & u_mag
        fwd_small = (mag_fwd != u0) & (mag_fwd < u_thresh)
        rev_small = (mag_rev != u0) & (mag_rev < u_thresh)
        fwd_norm = xp.where(fwd_small, 0.0, forward)
        rev_norm = xp.where(rev_small, 0.0, reverse)
        fwd_sm_s, rev_sm_s = _scale_f64_256_vals(
            (xp.where(fwd_small, forward, 0.0), xp.where(rev_small, reverse, 0.0)), xp=xp
        )
        taken_norm = _scatter_entries(
            consumed * fwd_norm[:, None] + produced * rev_norm[:, None],
            net.entry_row,
            net.node,
            net.rows,
            net.size,
            xp=xp,
        )
        made_norm = _scatter_entries(
            produced * fwd_norm[:, None] + consumed * rev_norm[:, None],
            net.entry_row,
            net.node,
            net.rows,
            net.size,
            xp=xp,
        )
        taken_sm_s = _scatter_entries(
            consumed * fwd_sm_s[:, None] + produced * rev_sm_s[:, None],
            net.entry_row,
            net.node,
            net.rows,
            net.size,
            xp=xp,
        )
        made_sm_s = _scatter_entries(
            produced * fwd_sm_s[:, None] + consumed * rev_sm_s[:, None],
            net.entry_row,
            net.node,
            net.rows,
            net.size,
            xp=xp,
        )
        u_shift = xp.uint64(_F64_QUAD_SCALE_EXP)
        taken_small = _unscale_f64_pow2(taken_sm_s, u_shift, xp=xp)
        made_small = _unscale_f64_pow2(made_sm_s, u_shift, xp=xp)
        taken = _add_subnormal_zero_safe(taken_norm, taken_small, xp=xp)
        made = _add_subnormal_zero_safe(made_norm, made_small, xp=xp)
        label_rows, arrival = labels
        match = p.reaction_rows[None, :] == xp.asarray(label_rows)[:, None]  # [m, network rows]
        own, at = xp.any(match, axis=1)[:, None], xp.argmax(match, axis=1)
        out = xp.where(own, taken[at], 0.0)
        into = _mul_subnormal_safe(
            arrival[:, :, None], xp.where(own, made[at], 0.0)[:, None, :], xp=xp
        )
        return out, into, ()
    taken = consumed * forward[:, None] + produced * reverse[:, None]
    made = produced * forward[:, None] + consumed * reverse[:, None]
    taken = _scatter_entries(taken, net.entry_row, net.node, net.rows, net.size, xp=xp)
    made = _scatter_entries(made, net.entry_row, net.node, net.rows, net.size, xp=xp)
    label_rows, arrival = labels
    match = p.reaction_rows[None, :] == xp.asarray(label_rows)[:, None]  # [m, network rows]
    own, at = xp.any(match, axis=1)[:, None], xp.argmax(match, axis=1)
    out = xp.where(own, taken[at], 0.0)
    return out, arrival[:, :, None] * xp.where(own, made[at], 0.0)[:, None, :], ()


def stage_report(
    state, control, p, dt, volumes=None, active=None, *, motor_cw=None, external_signals=None
):
    """Host-side diagnosis of a refused step (§4.2): the largest h L over the three stages at this
    state and control (h = dt/2), the condition's verdict, and the largest dt that the start state's
    own rates admit (dt L <= 1 at the first stage; the later stages can bind sooner). volumes: the
    row's current volumes where they change (network()), else the declared ones. active: the row's
    current cell activity mask where a closer changes it (FR-90), else the declared mask."""
    if hasattr(p, "reaction_entry_km_mM"):
        return _extended_stage_report(
            state,
            control,
            p,
            dt,
            volumes=volumes,
            motor_cw=motor_cw,
            external_signals=external_signals,
        )
    if motor_cw is not None:
        raise ConfigError(
            f"{LAW_ID}: motor_cw supplied on a reaction network with no constitutive modifiers"
        )
    if external_signals is not None:
        raise ConfigError(
            f"{LAW_ID}: external_signals supplied on a reaction network with no constitutive "
            "modifiers"
        )
    multiplier = np.asarray(control.reaction_multiplier)
    step = half_step_terms(state, multiplier, 0.5 * dt, p, xp=np, volumes=volumes, active=active)
    net = network(p, multiplier, xp=np, volumes=volumes, active=active)
    n = node_amounts(state, p, xp=np, active=active)
    buf = _buffer_context(state, net, p, xp=np)
    if buf is None:
        rates = route_rates(n, net, p, xp=np)
        denom = n
    else:
        effective, h_mM, _ = _free_proton_amounts(n, buf, net, xp=np)
        rates = route_rates(effective, net, p, xp=np)
        safe_vol = np.where(net.mask, net.volume, 1.0)
        positive_h = buf.buffered & (h_mM > 0)
        safe_h = np.where(positive_h, h_mM, 1.0)
        dh_dh = rapid_proton_buffer.free_per_total(safe_h, buf.binder_mM, buf.k_mM[:, None], xp=np)
        eff_proton_fmol = np.where(positive_h, safe_vol * safe_h / dh_dh, 1.0)
        safe_n = np.where(n > 0, n, 1.0)
        denom = np.where(
            buf.has_proton_row[:, None] & positive_h[None, :],
            np.minimum(safe_n, eff_proton_fmol[None, :]),
            n,
        )
    consumed = _scatter_entries(
        rates.consumption, net.entry_row, net.node, net.rows, net.size, xp=np
    )
    if hasattr(p, "empty_outside_rows"):
        raw_load = consumed / np.where(denom == 0, 1.0, denom)
        raw_load = np.where((denom == 0) & (consumed != 0), np.inf, raw_load)
    else:
        raw_load = consumed / denom
    load = np.where(net.mask[None, :], raw_load, 0)
    largest = float(np.max(load, initial=0.0))
    return dict(
        max_hL=float(step.max_hl),
        admitted=bool(step.max_hl <= THETA),
        valid=bool(step.valid),
        start_rate_per_s=largest,
        admissible_dt_at_start_s=math.inf if largest == 0 else 1.0 / largest,
    )


# ------------------------------------------------------------------ the operator


class LocalSpeciesReactions(Operator):
    LAW_ID = LAW_ID
    # FR-43 part 3: a conversion of the rows its routes write, whose shared rows need the species
    # registry's potential (check_shared_rows; FR-43 / D315).
    ROW_MOVES = "conversion"
    SHARED_ROW_POTENTIAL = True
    # FR-58: its labelled half-step reports its conversions' stages where asked (stages=).
    LABEL_CONVERSIONS = True
    STEP_ID = STEP_ID
    SPLIT = True
    RK4 = "split"  # Declared; RK4 is refused at the definition (§4.6).
    STATE_AXES = STATE_AXES
    HEAT_FIELDS = ("reaction_dissipated_energy_pJ", "reaction_outside_dissipated_energy_pJ")
    WORK_FIELDS = ("reaction_work_pJ", "reaction_outside_work_pJ")
    LAYOUT_FIELDS = LAYOUT_FIELDS
    CONTROL_FIELDS = ("reaction_multiplier",)
    # B1′: D152's multiplier, which a rate route may multiply in the half-steps (both directions,
    # so detailed balance is kept; docs/INVENTORY_COUPLING_DESIGN.md §2.1).
    ROUTABLE_CONTROLS = MappingProxyType({"reaction_multiplier": "rate"})
    EXPERIMENT_KEYS = (CONTROLS_KEY,)
    # The volumes and cell activity mask are current reads at the split (FR-43 / D315; FR-90):
    # where water changes volumes or cells.operator.isopotential_partition@1 closes cells, each
    # half-step reads the view's changed fields; unchanged fields fall back to the declared layout
    # (C1, 0-diff). `active` is also a reference read at step end (C3): reactions_domain_valid
    # checks declared slots so retired parents hold their frozen accumulators while padding stays
    # zero. Water is the one volume changer admitted (species_common.check_volume_changers).
    # Providers and closers of the outside mask and anchors (insertion@1, insertion@2, lumens)
    # stay refused.
    CONFLICTS_VIEW = ("outside_active", "extracellular_amount_reference")
    VIEW_READS = ("volume", "extracellular_volume", "active")
    # Door S (docs/SCOPED_COMPOSITION_DESIGN.md §5): its outside reads are at finite nodes only
    # (node_amounts and reactions_domain_valid mask held baths), so a change at a held bath, such
    # as a bath dose, does not meet them.
    SCOPED_READS = {
        "volume": Read("current", "split"),
        "extracellular_volume": Read("current", "split", scoped=True),
        "active": (Read("current", "split"), Read("reference", "end")),
        "outside_active": Read("fixed", "split", scoped=True),
        "extracellular_amount_reference": Read("fixed", "split", scoped=True),
    }
    READOUT_COLUMNS = READOUT_COLUMNS
    ENTITY_WRITES = {
        "amount_increment": ("reaction_produced_fmol", "reaction_consumed_fmol"),
        "extracellular_amount_increment": (
            "reaction_outside_produced_fmol",
            "reaction_outside_consumed_fmol",
        ),
    }
    # Its layer in the run view (docs/RUN_VIEW_DESIGN.md §3): simulated, since every rate follows
    # from the state (the multipliers only scale it).
    VIEW_LAYERS = (
        {"id": "reactions", "label": "Species reactions", "representation": "simulated"},
    )
    # Its records in the run view (the contract): the readouts are per route, as the extent is;
    # A/RT is a number; every accumulator is a total since the start (the heat and work fields by
    # their roles); the rate is a rate and the affinity a level.
    OBSERVATION_AXES = {
        "reaction_rate_fmol_per_s": ("reaction_route",),
        "reaction_affinity_RT": ("reaction_route",),
    }
    UNITS = {"reaction_affinity_RT": "1"}
    RECORD_KINDS = {
        "reaction_extent_fmol": "cumulative",
        "reaction_produced_fmol": "cumulative",
        "reaction_consumed_fmol": "cumulative",
        "reaction_outside_produced_fmol": "cumulative",
        "reaction_outside_consumed_fmol": "cumulative",
        "reaction_standard_energy_pJ": "cumulative",
        "reaction_outside_standard_energy_pJ": "cumulative",
        "reaction_energy_magnitude_pJ": "cumulative",
        "reaction_outside_energy_magnitude_pJ": "cumulative",
        "reaction_rate_fmol_per_s": "rate",
        "reaction_affinity_RT": "level",
    }
    # Signs, by the roles of its route set (view_sets), as the code computes them: a passive
    # route's net rate is its forward flux less its reverse one, and its affinity the forward
    # log-term less the reverse one (laws/reactions/mass_action.reversible_flux); a driven route
    # runs forward only, and its affinity is reported as 0 (observe).
    ORIENTATION = {
        "reaction_extent_fmol": {
            "from": "reactants",
            "to": "products",
            "says": "a positive extent is net forward progress since the start: the route has "
            "turned its reactants into its products; a driven route's is zero or more",
            "source": "species_reactions' half-step: dxi = h (J(Y1) + J(Y2) + 4 J(Y3)) / 6",
        },
        "reaction_rate_fmol_per_s": {
            "from": "reactants",
            "to": "products",
            "says": "a positive rate runs the route forward, its reactants into its products; a "
            "passive route's is its forward flux less its reverse flux, a driven route's is zero "
            "or more",
            "source": "laws/reactions/mass_action.reversible_flux and "
            "species_reactions.route_rates",
        },
        "reaction_affinity_RT": {
            "plus": "reactants",
            "minus": "products",
            "says": "A/RT, the reactants' chemical potential less the products' over RT (minus "
            "the reaction's free energy over RT): positive drives a passive route forward, zero "
            "at its equilibrium; 0 on driven routes",
            "source": "laws/reactions/mass_action.reversible_flux and species_reactions.observe",
        },
    }

    def view_sets(self, spec, declaration):
        """The run view's set of its own axis (cells/records/run_view.py): its routes, each one reaction
        at one site, in the declaration's order (reaction by reaction, then site), each named
        `reaction:node`, at its cell or outside node, with its law as a word and the roles its
        signs name."""  # noqa: E501
        laws = {r.id: r.law for r in declaration.reactions}
        routes = declaration.routes
        return {
            "reaction_route": {
                "id": "reaction_route",
                "ids": tuple(f"{r.reaction}:{r.node}" for r in routes),
                "holds": "reaction route",
                "at": tuple({"cell" if r.kind == "cell" else "outside": r.node} for r in routes),
                "kinds": tuple(LAW_WORDS[laws[r.reaction]] for r in routes),
                "roles": {
                    "reactants": "the species the route's reaction consumes when it runs forward",
                    "products": "the species it makes when it runs forward",
                },
            }
        }

    # ------------------------------------------------------------ definition

    def parse(self, raw, base, inner_model):
        return parse_reactions(raw, base)

    def to_dict(self, declaration, base):
        return reactions_to_dict(declaration)

    def parse_schedule(self, raw, base, declaration):
        return parse_controls(raw, base, declaration)

    def schedule_to_dict(self, schedule, base, declaration):
        return {
            CONTROLS_KEY: [
                dict(
                    reaction_id=c.reaction_id,
                    site=c.site,
                    schedule=[dict(time=t, multiplier=v) for t, v in c.changes],
                )
                for c in schedule
            ]
        }

    def schedule_times(self, schedule):
        return common.schedule_times(schedule)

    def value_at(self, schedule, time):
        return common.value_at(schedule, time)

    def control_values(self, spec, declaration, schedule, records, indices, times):
        tables = route_tables(declaration, schedule, spec)
        return (common.control_arrays(tables, times, 1)[..., 0],)

    def routable_elements(self, declaration, field):
        """B1′: reaction_multiplier's elements are its routes (reaction, site), by reaction ID,
        each at its cell (None for an outside node), in control order."""
        return tuple(
            (route.reaction, route.node if route.kind == "cell" else None)
            for route in declaration.routes
        )

    def half_step_rows(self, declaration):
        """B1′: each reaction's reactants and products at each of its cell sites (a catalyst and
        a rate factor are read, not moved)."""
        reactions = {r.id: r for r in declaration.reactions}
        return tuple(
            dict.fromkeys(
                (species, route.node)
                for route in declaration.routes
                if route.kind == "cell"
                for species, _ in (
                    *reactions[route.reaction].reactants,
                    *reactions[route.reaction].products,
                )
            )
        )

    def check_definition(self, spec, declaration, schedule, model):
        if spec.execution.solver == "rk4":
            raise ConfigError(
                f"{LAW_ID} refuses RK4 in version 1 (§4.6): its bookings are exact and checked "
                "at rounding in the face-free world under IMEX, D150's RK4 worlds stay the "
                "transport's sharp reference, and no consumer needs it"
            )
        common.check_species_cap(spec, LAW_ID)
        common.check_identities(spec, LAW_ID, tuple(s.identity for s in declaration.species))
        check_turnover_rows(spec, declaration)
        common.check_volume_changers(
            spec,
            LAW_ID,
            _volume_read_nodes(spec, declaration),
            admitted=common.VOLUME_CHANGERS_ADMITTED,
        )
        common.registry.check_shared_rows(spec, LAW_ID)
        check_partition_composition(spec, declaration)
        check_replaced_slots(spec, declaration)
        route_tables(declaration, schedule, spec)  # FR-26: a founder's change after its death.

    def read_slots(self, spec, declaration):
        """Door S: every finite outside node (its domain reads them all; held baths are masked)."""
        finite = tuple(i for i, c in enumerate(spec.model.extracellular) if not c.reservoir)
        return dict.fromkeys(
            (k for k in self.SCOPED_READS if any(r.scoped for r in reads_of(self, k))), finite
        )

    def species_identities(self, declaration):
        """The species identities it declares (registry/species_registry.py, D176)."""
        return tuple(s.identity for s in declaration.species)

    def written_rows(self, spec, declaration):
        """The rows its routes write, a nonzero net coefficient at a node (written; a catalyst or
        a factor's row is read, not written): the registry's row rules read them
        (species_registry.check_row_writers and check_shared_rows; FR-43 / D315, part 3)."""
        return tuple(written(declaration))

    def production_bound(self, spec, declaration):
        """{(species, node): fmol/s}: the largest rate at which its routes make each row (FR-43
        part 3), for a consumer's bounds (the integer population's event rates,
        integer_unit_population.check_hazard_bound; the unit producer's R5, supply_bound). A
        driven route makes its products only: a zero-order mass-action source at most nu k V m, a
        Michaelis-Menten route without a catalyst at most nu V_max V m, with m the route's largest
        multiplier over its schedule and its newcomers' templates (a factor or a rate route
        multiplies it by at most 1) and V its node's largest volume (species_common
        .largest_volumes). Any other driven route makes its products with no static bound
        (math.inf), and a passive route, which runs both ways, every row it changes. A route
        whose largest multiplier is 0 makes nothing."""
        (schedule,) = (s for _, d, s in composite_spec.entries(spec) if d is declaration)
        tables = route_tables(declaration, schedule, spec)
        volumes = common.largest_volumes(spec)
        by_id = {r.id: r for r in declaration.reactions}
        out = {}
        for route, table in zip(declaration.routes, tables, strict=True):
            r = by_id[route.reaction]
            multiplier = max(float(m) for _, m in table)
            if multiplier == 0.0:
                continue
            nu = dict.fromkeys((s for s, _ in (*r.reactants, *r.products)), 0)
            for s, c in r.reactants:
                nu[s] -= c
            for s, c in r.products:
                nu[s] += c
            if r.law in PASSIVE_LAWS:
                made = {s: math.inf for s, v in nu.items() if v}
            else:
                bounded = (r.law == MASS_ACTION and not r.reactants) or (
                    r.law == MICHAELIS_MENTEN and r.catalyst is None
                )
                rate = r.rate_constant * volumes[route.node] * multiplier if bounded else math.inf
                made = {s: v * rate for s, v in nu.items() if v > 0}
            for s, value in made.items():
                out[(s, route.node)] = out.get((s, route.node), 0.0) + value
        return out

    def species_potentials(self, declaration):
        """Its declared mu°/RT of each reacting species at its c0 (core/species_registry.py,
        check_potentials: the registry's, where it gives one, must agree; F2)."""
        c0 = declaration.standard_concentration_mM
        return tuple((s.identity.id, s.standard_mu_RT, c0) for s in declaration.species)

    def species_moieties(self, declaration):
        """Net row changes of closed reactions (registry/species_registry.py, check_moieties;
        FR-89 admission correctness tightening: closed reactions must conserve model-level moieties
        while open sources/sinks are excluded)."""
        out = []
        for r in declaration.reactions:
            if r.kind != "closed":
                continue
            nu = {}
            for s, c in r.reactants:
                nu[s] = nu.get(s, 0) - int(c)
            for s, c in r.products:
                nu[s] = nu.get(s, 0) + int(c)
            pairs = tuple((s, v) for s, v in nu.items() if v != 0)
            out.append((r.id, pairs))
        return tuple(out)

    def batch_signature(self, declaration):
        """The static network: species, stoichiometry, laws, catalysts, factor kinds and species,
        and sites; identities, moieties and every parameter are not part of it."""
        return (
            LAW_ID,
            tuple(s.identity.id for s in declaration.species),
            tuple(
                (
                    r.law,
                    r.reactants,
                    r.products,
                    r.catalyst,
                    tuple((f.law, f.species) for f in r.factors),
                )
                for r in declaration.reactions
            ),
            tuple(
                (
                    [r.id for r in declaration.reactions].index(route.reaction),
                    route.kind,
                    route.node,
                )
                for route in declaration.routes
            ),
        )

    def working_size(self, spec):
        """Values per saved row (execution/resources.row_bytes): the accumulators at every slot and
        the routes' extents, times a margin of 8."""
        x, s = spec.execution, len(spec.model.species_ids)
        (declaration,) = (d for op, d, _ in composite_spec.entries(spec) if op.LAW_ID == LAW_ID)
        count = len(declaration.routes)
        return 8 * ((4 * s + 8) * (x.capacity + x.extracellular_capacity) + count)

    def fixed_working_size(self, spec):
        """Values held once per resident copy (execution/resources.fixed_bytes): the bound sparse
        network — its per-species arrays (2*k + 1), its sparse [route, entry_width] stoichiometry
        arrays (3 arrays), its per-route catalyst and scalar vectors, and its per-factor arrays
        (4 [route, width] arrays plus declared factor slots; D328), times a margin of 8."""
        (declaration,) = (d for op, d, _ in composite_spec.entries(spec) if op.LAW_ID == LAW_ID)
        k, count = len(declaration.species), len(declaration.routes)
        if not count:
            return 0
        entry_width = _entry_width(declaration.reactions)
        width = max((len(r.factors) for r in declaration.reactions), default=0)
        by_id = {r.id: r for r in declaration.reactions}
        factors = sum(len(by_id[route.reaction].factors) for route in declaration.routes)
        return 8 * (2 * k + 1 + count * (3 * entry_width + 4 * width + 16) + factors)

    def summary(self, spec, declaration, schedule, history):
        identities = common.summary_identities(tuple(s.identity for s in declaration.species))
        by_id = {r.id: r for r in declaration.reactions}
        return {
            "reaction_law": LAW_ID,
            "reaction_standard_concentration_mM": declaration.standard_concentration_mM,
            "reaction_species": {
                s.identity.id: dict(
                    identities[s.identity.id],
                    moieties=moiety_counts(s),
                    standard_mu_RT=s.standard_mu_RT,
                )
                for s in declaration.species
            },
            "reaction_network": {
                r.id: dict(
                    law=r.law,
                    kind=r.kind,
                    reactants=dict(r.reactants),
                    products=dict(r.products),
                    sites=[route.node for route in declaration.routes if route.reaction == r.id],
                )
                for r in declaration.reactions
            },
            "reaction_routes": [
                dict(reaction=route.reaction, site=route.node, **parameters(by_id[route.reaction]))
                for route in declaration.routes
            ],
            "reaction_step": "SSPRK(3,3) half-steps under h max L <= 1/2 (dt L <= 1), exact "
            "dG bookings with the per-route hybrid at mixed nodes",
        }

    # ------------------------------------------------------------ binding

    def initial_values(self, spec, declaration, schedule, inner_state, inner_layout):
        return bind(spec, declaration)

    # ------------------------------------------------------------ step parts

    def statically_idle(self, p):
        return p.reaction_route_node.shape[0] == 0

    def half_step(self, state, h, control, p, *, xp, labels=None, view=None, stages=False):
        """labels (FR-42, D289; static): (rows, arrival); the call then also returns its one-way
        moves, and with stages (FR-58, static) its ConversionStages after them. view: the reader
        view the composite passes where an operator changes volumes (FR-43 / D315) or cell
        activity (FR-90); unchanged fields fall back to the declared layout (C1, 0-diff)."""
        m = control.reaction_multiplier
        if view is None:
            volumes, active = None, None
        else:
            volumes = (
                None
                if (view.volume is p.volume and view.extracellular_volume is p.extracellular_volume)
                else (view.volume, view.extracellular_volume)
            )
            active = None if view.active is p.active else view.active
        if labels is None:
            return reactions_half_step(state, m, h, p, xp=xp, volumes=volumes, active=active)
        if stages:
            return reactions_half_step(
                state, m, h, p, xp=xp, labels=labels, volumes=volumes, active=active, stages=True
            )
        return reactions_half_step(
            state, m, h, p, xp=xp, labels=labels, volumes=volumes, active=active
        )

    def label_conversions(self, declaration):
        """FR-58 (contract): one conversion per route, in route order: (route id, reaction,
        node kind ("cell" or "outside"), node, reactants, products, kind ("closed", "source" or
        "sink")), the reactants and products ((species, count), ...) as declared."""
        reactions = {r.id: r for r in declaration.reactions}
        return tuple(
            (
                f"{route.reaction}:{route.node}",
                route.reaction,
                route.kind,
                route.node,
                reactions[route.reaction].reactants,
                reactions[route.reaction].products,
                reactions[route.reaction].kind,
            )
            for route in declaration.routes
        )

    def label_moieties(self, declaration):
        """FR-58 (contract): each species of the network with its declared moieties' counts
        (moiety_counts: a species declared with none is its own moiety)."""
        return tuple(
            (s.identity.id, tuple(sorted(moiety_counts(s).items()))) for s in declaration.species
        )

    def control_valid(self, control, p, *, xp):
        m = control.reaction_multiplier
        return xp.all(xp.isfinite(m) & (m >= 0))

    def rates(self, state, control, p, view, *, xp):
        return {k: xp.zeros_like(getattr(state, k)) for k in self.STATE_AXES}, None, None

    def rate_checks(self, state, control, p, valid, *, xp):
        return valid & reactions_domain_valid(state, p, xp=xp)

    def domain_valid(self, state, p, valid, *, xp):
        own = reactions_domain_valid(state, p, xp=xp)
        return own if valid is None else valid & own

    # ------------------------------------------------------------ ledgers

    def ledger_terms(self, result, row, p, *, xp):
        """@3's local and outside ledgers gain consumed - produced, the total their node sums; the
        energy ledger gains the standard-potential term + heat - work (§2.5)."""
        cell = row.reaction_consumed_fmol - row.reaction_produced_fmol
        outside = row.reaction_outside_consumed_fmol - row.reaction_outside_produced_fmol
        result["local"] = result["local"] + cell
        if OUTSIDE_PAIR_KEY in result:
            add_outside_term(result, outside, xp=xp)
        else:
            result["outside"] = result["outside"] + outside
        add_total_term(result, cell, xp=xp)
        add_total_term(result, outside, xp=xp)
        result["energy"] = (
            result["energy"]
            + entity_sum(row.reaction_standard_energy_pJ, axis=None, xp=xp)
            + entity_sum(row.reaction_outside_standard_energy_pJ, axis=None, xp=xp)
            + entity_sum(row.reaction_dissipated_energy_pJ, axis=None, xp=xp)
            + entity_sum(row.reaction_outside_dissipated_energy_pJ, axis=None, xp=xp)
            - entity_sum(row.reaction_work_pJ, axis=None, xp=xp)
            - entity_sum(row.reaction_outside_work_pJ, axis=None, xp=xp)
        )
        return result, {}

    def observe(self, row, state, control, p, view, model, spec):
        columns = {k: getattr(state, k) for k in self.STATE_AXES}
        multiplier = np.asarray(control.reaction_multiplier)
        active = row_active(self, view, model)
        net = network(p, multiplier, xp=np, volumes=row_volumes(self, view, model), active=active)
        n = node_amounts(state, p, xp=np, active=active)
        buf = _buffer_context(state, net, p, xp=np)
        if buf is not None:
            n, _, _ = _free_proton_amounts(n, buf, net, xp=np)
        rates = route_rates(n, net, p, xp=np)
        columns["reaction_rate_fmol_per_s"] = np.asarray(rates.rate)
        passive = net.passive if active is None else (net.passive & net.mask[net.node])
        columns["reaction_affinity_RT"] = np.where(passive, rates.affinity, 0.0)
        return columns

    def magnitude_terms(self, magnitudes, row, p, *, xp):
        """The moved amounts in the material ledgers and the absolute terms of every booking in
        the energy ledger's; every term is zero without reactions, so the bounds are then @3's."""
        cell = row.reaction_produced_fmol + row.reaction_consumed_fmol
        outside = row.reaction_outside_produced_fmol + row.reaction_outside_consumed_fmol
        magnitudes[0] = magnitudes[0] + cell
        magnitudes[1] = magnitudes[1] + outside
        magnitudes[2] = (
            magnitudes[2] + entity_sum(cell, axis=1, xp=xp) + entity_sum(outside, axis=1, xp=xp)
        )
        energy = entity_sum(row.reaction_energy_magnitude_pJ, axis=None, xp=xp) + entity_sum(
            row.reaction_outside_energy_magnitude_pJ, axis=None, xp=xp
        )
        magnitudes[6] = energy if magnitudes[6] is None else magnitudes[6] + energy
        return magnitudes


# ------------------------------------------------------------------ FR-89 extended passive kinetics


def uses_extended_passive_kinetics(model) -> bool:
    """True iff ``cells.operator.local_species_reactions@1`` declares any FR-89 passive saturable
    reaction (``cells.species_reaction.reversible_saturable_detailed_balance@1``). False on every
    legacy and FR-84 Phase 2b non-FR-89 world, guaranteeing 0-diff D148 jaxprs."""
    for decl in getattr(model, "operators", ()):
        if getattr(decl, "law", None) == LAW_ID:
            return any(r.law == PASSIVE_SATURABLE_LAW for r in getattr(decl, "reactions", ()))
    return False


def _collect_modifier_structure(declaration):
    """Build normalized index tables for all constitutive modifiers on a Reactions declaration.

    Shared by ``bind_extended``, ``ExtendedLocalSpeciesReactions.fixed_working_size``,
    ``pack_motor_cw``, ``pack_external_signals``, and ``export_extended_reaction_graph`` so
    bindings, runtime overrides, memory sizing, and declarative GPU export agree identically.
    """
    names = [s.identity.id for s in declaration.species]
    row = {n: i for i, n in enumerate(names)}
    by_id = {r.id: r for r in declaration.reactions}
    routes = declaration.routes
    count = len(routes)

    # 1. Ensembles (top-level followed by inline reaction ensembles, in declared order).
    ensembles = list(declaration.collective_teams)
    for r in declaration.reactions:
        for mod in r.modifiers:
            if mod.kind == MOD_COLLECTIVE_TEAM and mod.inline_ensemble is not None:
                ensembles.append(mod.inline_ensemble)
    team_index = {}
    channel_index = {}
    all_teams = []
    team_ens_idx = []
    for e_idx, ens in enumerate(ensembles):
        for team in ens.teams:
            t_idx = len(all_teams)
            team_index[team.id] = t_idx
            channel_index[team.id] = t_idx
            all_teams.append((ens, team))
            team_ens_idx.append(e_idx)
    n_teams = len(all_teams)
    mean_channels = []
    for e_idx, ens in enumerate(ensembles):
        mch = _ensemble_mean_channel(ens)
        channel_index[mch] = n_teams + e_idx
        mean_channels.append(mch)

    # 2. External signal channels (ordered unique signal IDs with their declared defaults).
    ext_index = {}
    ext_signals = []  # [(signal_id, default_value), ...]

    def _reg_ext(shift):
        if shift.signal_id is None:
            return -1
        if shift.signal_id not in ext_index:
            ext_index[shift.signal_id] = len(ext_signals)
            ext_signals.append((shift.signal_id, float(shift.default_value)))
        return ext_index[shift.signal_id]

    shifts = []  # [(team_indices_tuple, stage, TeamShift, ext_idx), ...]
    t_offset = 0
    for ens in ensembles:
        c_e = len(ens.teams)
        ens_t_indices = tuple(range(t_offset, t_offset + c_e))
        for local_i, team in enumerate(ens.teams):
            for sh in team.shifts:
                shifts.append(((t_offset + local_i,), 0, sh, _reg_ext(sh)))
        for sh in ens.shared_shifts:
            shifts.append((ens_t_indices, 1, sh, _reg_ext(sh)))
        for sh in ens.logit_shifts:
            shifts.append((ens_t_indices, 2, sh, _reg_ext(sh)))
        t_offset += c_e

    # 3. Workload competition classes (top-level named classes + inline reaction classes).
    wc_list = []  # [(id_or_None, budget, half, terms), ...]
    wc_by_id = {}
    for wc in declaration.workload_classes:
        wc_by_id[wc.id] = len(wc_list)
        wc_list.append((wc.id, float(wc.budget), float(wc.half), wc.terms))
    inline_wc_map = {}  # (rxn_id, mod_pos) -> wc_idx
    for r in declaration.reactions:
        for m_pos, mod in enumerate(r.modifiers):
            if mod.kind == MOD_WORKLOAD_COMPETITION and mod.class_id is None:
                inline_wc_map[(r.id, m_pos)] = len(wc_list)
                wc_list.append((mod.reaction_class, float(mod.budget), float(mod.half), mod.terms))

    # 4. Precursor renewal groups & custom weighted-team combinations (per reaction modifier).
    pr_list = []  # [precursors_tuple, ...]
    pr_map = {}  # (rxn_id, mod_pos) -> pr_idx
    wt_list = []  # [((ch_id, w), ...), ...]
    wt_map = {}  # (rxn_id, mod_pos) -> wt_idx
    max_shaft = -1
    shaft_defaults = {}
    for r in declaration.reactions:
        for m_pos, mod in enumerate(r.modifiers):
            if mod.kind == MOD_PRECURSOR_RENEWAL:
                pr_map[(r.id, m_pos)] = len(pr_list)
                pr_list.append(mod.precursors)
            elif mod.kind == MOD_COLLECTIVE_TEAM and mod.mode == "weighted":
                wt_map[(r.id, m_pos)] = len(wt_list)
                wt_list.append(mod.weights)
            elif mod.kind == MOD_DISCRETE_MOTOR_GATE:
                max_shaft = max(max_shaft, int(mod.shaft))
                shaft_defaults[int(mod.shaft)] = int(mod.default_cw)

    n_shafts = (
        int(declaration.motor_shaft_count)
        if declaration.motor_shaft_count is not None
        else (max_shaft + 1 if max_shaft >= 0 else 0)
    )
    motor_default_cw = [float(shaft_defaults.get(s, 0)) for s in range(n_shafts)]

    # 5. Per-route modifier instances.
    route_mod_lists = []
    mod_instances = []  # [(route_idx, rxn_id, m_pos, mod), ...]
    for j, route in enumerate(routes):
        r = by_id[route.reaction]
        r_slots = []
        for m_pos, mod in enumerate(r.modifiers):
            r_slots.append(len(mod_instances))
            mod_instances.append((j, r.id, m_pos, mod))
        route_mod_lists.append(r_slots)

    return dict(
        row=row,
        count=count,
        ensembles=ensembles,
        all_teams=all_teams,
        team_ens_idx=team_ens_idx,
        team_index=team_index,
        channel_index=channel_index,
        mean_channels=mean_channels,
        ext_index=ext_index,
        ext_signals=ext_signals,
        shifts=shifts,
        wc_list=wc_list,
        wc_by_id=wc_by_id,
        inline_wc_map=inline_wc_map,
        pr_list=pr_list,
        pr_map=pr_map,
        wt_list=wt_list,
        wt_map=wt_map,
        n_shafts=n_shafts,
        motor_default_cw=motor_default_cw,
        route_mod_lists=route_mod_lists,
        mod_instances=mod_instances,
    )


def _bind_constitutive_modifiers(declaration):
    """Bind constitutive modifier layout arrays (all 0-length / 0 bytes when unused)."""
    info = _collect_modifier_structure(declaration)
    row = info["row"]
    count = info["count"]
    mod_instances = info["mod_instances"]
    n_mod = len(mod_instances)

    if n_mod == 0:
        return dict(
            reaction_mod_route_slot=np.zeros((0, 0), dtype=np.int64),
            reaction_mod_route=np.zeros((0,), dtype=np.int64),
            reaction_mod_kind=np.zeros((0,), dtype=np.int64),
            reaction_mod_int0=np.zeros((0,), dtype=np.int64),
            reaction_mod_int1=np.zeros((0,), dtype=np.int64),
            reaction_mod_float0=np.zeros((0,), dtype=np.float64),
            reaction_mod_float1=np.zeros((0,), dtype=np.float64),
            reaction_mod_team_weight_species=np.zeros((0, 0), dtype=np.int64),
            reaction_mod_team_weight_val=np.zeros((0, 0), dtype=np.float64),
            reaction_mod_team_weight_valid=np.zeros((0, 0), dtype=bool),
            reaction_mod_team_params=np.zeros((0, 5), dtype=np.float64),
            reaction_mod_team_mixture=np.zeros((0, 0), dtype=np.float64),
            reaction_mod_team_ens_abund=np.zeros((0, 0), dtype=np.float64),
            reaction_mod_team_shift_kind=np.zeros((0,), dtype=np.int64),
            reaction_mod_team_shift_stage=np.zeros((0,), dtype=np.int64),
            reaction_mod_team_shift_target=np.zeros((0, 0), dtype=bool),
            reaction_mod_team_shift_sp=np.zeros((0, 3), dtype=np.int64),
            reaction_mod_team_shift_ext=np.zeros((0,), dtype=np.int64),
            reaction_mod_team_shift_params=np.zeros((0, 6), dtype=np.float64),
            reaction_mod_team_custom_weights=np.zeros((0, 0), dtype=np.float64),
            reaction_mod_wc_params=np.zeros((0, 2), dtype=np.float64),
            reaction_mod_wc_species=np.zeros((0, 0), dtype=np.int64),
            reaction_mod_wc_cofactor=np.zeros((0, 0), dtype=np.int64),
            reaction_mod_wc_has_cofactor=np.zeros((0, 0), dtype=bool),
            reaction_mod_wc_demand=np.zeros((0, 0), dtype=np.float64),
            reaction_mod_pr_species=np.zeros((0, 0), dtype=np.int64),
            reaction_mod_pr_scale_mM=np.zeros((0, 0), dtype=np.float64),
            reaction_mod_pr_half_mM=np.zeros((0, 0), dtype=np.float64),
            reaction_mod_pr_exponent=np.zeros((0, 0), dtype=np.float64),
            reaction_mod_pr_valid=np.zeros((0, 0), dtype=bool),
            reaction_mod_motor_cw=np.zeros((0,), dtype=np.float64),
            reaction_mod_ext_signals=np.zeros((0,), dtype=np.float64),
        )

    route_mod_lists = info["route_mod_lists"]
    w_mod = max(len(slots) for slots in route_mod_lists)
    route_slot = np.full((count, w_mod), n_mod, dtype=np.int64)
    for j, slots in enumerate(route_mod_lists):
        if slots:
            route_slot[j, : len(slots)] = slots

    mod_route = np.zeros(n_mod, dtype=np.int64)
    mod_kind = np.zeros(n_mod, dtype=np.int64)
    mod_int0 = np.zeros(n_mod, dtype=np.int64)
    mod_int1 = np.zeros(n_mod, dtype=np.int64)
    mod_float0 = np.ones(n_mod, dtype=np.float64)
    mod_float1 = np.zeros(n_mod, dtype=np.float64)
    for q, (j, rid, m_pos, mod) in enumerate(mod_instances):
        mod_route[q] = j
        mod_kind[q] = MODIFIER_CODES[mod.kind]
        if mod.kind == MOD_COLLECTIVE_TEAM:
            mod_int1[q] = TEAM_ACTIVITY_MODE_CODES[mod.mode]
            mod_int0[q] = (
                info["wt_map"][(rid, m_pos)]
                if mod.mode == "weighted"
                else info["channel_index"][mod.channel]
            )
        elif mod.kind == MOD_WORKLOAD_COMPETITION:
            mod_int0[q] = (
                info["wc_by_id"][mod.class_id]
                if mod.class_id is not None
                else info["inline_wc_map"][(rid, m_pos)]
            )
        elif mod.kind == MOD_RATIONAL_ACTIVITY:
            mod_int0[q] = info["channel_index"][mod.channel]
            mod_int1[q] = RATIONAL_ACTIVITY_MODE_CODES[mod.mode]
            mod_float0[q] = float(mod.half_saturation)
            mod_float1[q] = float(mod.reference_activity)
        elif mod.kind == MOD_POWER_BINDING:
            mod_int0[q] = row[mod.species]
            mod_int1[q] = int(mod.exponent)
            mod_float0[q] = float(mod.reference_mM)
        elif mod.kind == MOD_DISCRETE_MOTOR_GATE:
            mod_int0[q] = int(mod.shaft)
            mod_int1[q] = MOTOR_GATE_MODE_CODES[mod.mode]
            mod_float0[q] = float(mod.cw_access)
            mod_float1[q] = float(mod.release_fraction)
        else:  # MOD_PRECURSOR_RENEWAL
            mod_int0[q] = info["pr_map"][(rid, m_pos)]

    # Collective team tables.
    all_teams = info["all_teams"]
    ensembles = info["ensembles"]
    n_teams = len(all_teams)
    n_ens = len(ensembles)
    w_tw = max((len(team.species_weights) for _, team in all_teams), default=0)
    tw_sp = np.zeros((n_teams, w_tw), dtype=np.int64)
    tw_val = np.zeros((n_teams, w_tw), dtype=np.float64)
    tw_valid = np.zeros((n_teams, w_tw), dtype=bool)
    team_params = np.zeros((n_teams, 5), dtype=np.float64)
    team_mixture = np.zeros((n_teams, n_teams), dtype=np.float64)
    team_ens_abund = np.zeros((n_ens, n_teams), dtype=np.float64)
    for t_idx, (ens, team) in enumerate(all_teams):
        team_params[t_idx] = (
            team.rest_logit,
            team.site_logit,
            team.setpoint,
            team.total_scale_mM,
            ens.team_gain,
        )
        team_ens_abund[info["team_ens_idx"][t_idx], t_idx] = team.abundance
        for k_w, (sp, w_v) in enumerate(sorted(team.species_weights, key=lambda item: item[0])):
            tw_sp[t_idx, k_w] = row[sp]
            tw_val[t_idx, k_w] = float(w_v)
            tw_valid[t_idx, k_w] = True
    t_off = 0
    for ens in ensembles:
        c_e = len(ens.teams)
        team_mixture[t_off : t_off + c_e, t_off : t_off + c_e] = np.asarray(
            ens.mixture, dtype=np.float64
        )
        t_off += c_e

    shifts = info["shifts"]
    n_shift = len(shifts)
    sh_kind = np.zeros(n_shift, dtype=np.int64)
    sh_stage = np.zeros(n_shift, dtype=np.int64)
    sh_target = np.zeros((n_teams, n_shift), dtype=bool)
    sh_sp = np.zeros((n_shift, 3), dtype=np.int64)
    sh_ext = np.full(n_shift, -1, dtype=np.int64)
    sh_params = np.zeros((n_shift, 6), dtype=np.float64)
    sh_params[:, 2] = 1.0  # benign scale
    sh_params[:, 5] = 1.0  # benign ref_h_mM
    for s_idx, (targets, stage, sh, e_idx) in enumerate(shifts):
        sh_kind[s_idx] = TEAM_SHIFT_CODES[sh.kind]
        sh_stage[s_idx] = stage
        for t_idx in targets:
            sh_target[t_idx, s_idx] = True
        sh_ext[s_idx] = e_idx
        if sh.kind == TEAM_SHIFT_LINEAR_FRACTION:
            sh_sp[s_idx, 0] = row[sh.species]
            sh_params[s_idx, 0] = sh.gain
            sh_params[s_idx, 1] = sh.reference
            sh_params[s_idx, 2] = sh.scale
        elif sh.kind == TEAM_SHIFT_RATIO:
            sh_sp[s_idx, 0] = row[sh.species]
            sh_sp[s_idx, 1] = row[sh.species_den]
            sh_params[s_idx, 0] = sh.gain
            sh_params[s_idx, 1] = sh.reference
        elif sh.kind in (TEAM_SHIFT_PMF_LOGISTIC, TEAM_SHIFT_PMF_TANH):
            sh_params[s_idx, 0] = sh.gain
            sh_params[s_idx, 1] = sh.reference
            sh_params[s_idx, 2] = sh.scale
            if sh.sensor_bound_species is not None:
                sh_sp[s_idx, 0] = row[sh.sensor_bound_species]
                sh_sp[s_idx, 1] = row[sh.sensor_free_species]
                sh_sp[s_idx, 2] = row[sh.proton_species]
                sh_params[s_idx, 3] = 1.0
                sh_params[s_idx, 4] = sh.thermal_mV
                sh_params[s_idx, 5] = sh.reference_proton_mM
        else:  # TEAM_SHIFT_EXTERNAL_SIGNAL
            sh_params[s_idx, 0] = sh.gain
            sh_params[s_idx, 1] = sh.reference

    wt_list = info["wt_list"]
    n_wt = len(wt_list)
    wt_weights = np.zeros((n_wt, n_teams), dtype=np.float64)
    for wi, pairs in enumerate(wt_list):
        for ch_id, w_v in sorted(pairs, key=lambda item: item[0]):
            wt_weights[wi, info["team_index"][ch_id]] = float(w_v)

    # Workload competition tables.
    wc_list = info["wc_list"]
    n_wc = len(wc_list)
    t_wc = max((len(terms) for _, _, _, terms in wc_list), default=0)
    wc_params = np.zeros((n_wc, 2), dtype=np.float64)
    wc_sp = np.zeros((n_wc, t_wc), dtype=np.int64)
    wc_cof = np.zeros((n_wc, t_wc), dtype=np.int64)
    wc_has_cof = np.zeros((n_wc, t_wc), dtype=bool)
    wc_demand = np.zeros((n_wc, t_wc), dtype=np.float64)
    for wi, (_, budget, half, terms) in enumerate(wc_list):
        wc_params[wi] = (budget, half)
        for ti, term in enumerate(terms):
            wc_sp[wi, ti] = row[term.species]
            wc_demand[wi, ti] = float(term.demand)
            if term.cofactor is not None:
                wc_cof[wi, ti] = row[term.cofactor]
                wc_has_cof[wi, ti] = True

    # Precursor renewal tables.
    pr_list = info["pr_list"]
    n_pr = len(pr_list)
    t_pr = max((len(pre) for pre in pr_list), default=0)
    pr_sp = np.zeros((n_pr, t_pr), dtype=np.int64)
    pr_scale = np.ones((n_pr, t_pr), dtype=np.float64)
    pr_half = np.ones((n_pr, t_pr), dtype=np.float64)
    pr_exp = np.zeros((n_pr, t_pr), dtype=np.float64)
    pr_valid = np.zeros((n_pr, t_pr), dtype=bool)
    for pi, pre_terms in enumerate(pr_list):
        for ti, term in enumerate(pre_terms):
            pr_sp[pi, ti] = row[term.species]
            pr_scale[pi, ti] = float(term.scale_mM)
            pr_half[pi, ti] = float(term.half_saturation_mM)
            pr_exp[pi, ti] = float(term.exponent)
            pr_valid[pi, ti] = True

    motor_cw = np.asarray(info["motor_default_cw"], dtype=np.float64)
    ext_sig = np.asarray([dv for _, dv in info["ext_signals"]], dtype=np.float64)
    return dict(
        reaction_mod_route_slot=route_slot,
        reaction_mod_route=mod_route,
        reaction_mod_kind=mod_kind,
        reaction_mod_int0=mod_int0,
        reaction_mod_int1=mod_int1,
        reaction_mod_float0=mod_float0,
        reaction_mod_float1=mod_float1,
        reaction_mod_team_weight_species=tw_sp,
        reaction_mod_team_weight_val=tw_val,
        reaction_mod_team_weight_valid=tw_valid,
        reaction_mod_team_params=team_params,
        reaction_mod_team_mixture=team_mixture,
        reaction_mod_team_ens_abund=team_ens_abund,
        reaction_mod_team_shift_kind=sh_kind,
        reaction_mod_team_shift_stage=sh_stage,
        reaction_mod_team_shift_target=sh_target,
        reaction_mod_team_shift_sp=sh_sp,
        reaction_mod_team_shift_ext=sh_ext,
        reaction_mod_team_shift_params=sh_params,
        reaction_mod_team_custom_weights=wt_weights,
        reaction_mod_wc_params=wc_params,
        reaction_mod_wc_species=wc_sp,
        reaction_mod_wc_cofactor=wc_cof,
        reaction_mod_wc_has_cofactor=wc_has_cof,
        reaction_mod_wc_demand=wc_demand,
        reaction_mod_pr_species=pr_sp,
        reaction_mod_pr_scale_mM=pr_scale,
        reaction_mod_pr_half_mM=pr_half,
        reaction_mod_pr_exponent=pr_exp,
        reaction_mod_pr_valid=pr_valid,
        reaction_mod_motor_cw=motor_cw,
        reaction_mod_ext_signals=ext_sig,
    )


def bind_extended(spec, declaration):
    """Bind FR-89 extended layout and state on top of legacy ``bind`` (used only by
    ``ExtendedLocalSpeciesReactions``)."""
    state, layout = bind(spec, declaration)
    m, x = spec.model, spec.execution
    names = [s.identity.id for s in declaration.species]
    row = {n: i for i, n in enumerate(names)}
    mu_by_name = {s.identity.id: float(s.standard_mu_RT) for s in declaration.species}
    cell_index = {c.id: i for i, c in enumerate(m.cells)}
    outside_index = {c.id: i for i, c in enumerate(m.extracellular)}
    by_id = {r.id: r for r in declaration.reactions}
    routes = declaration.routes
    count = len(routes)
    entry_width = _entry_width(declaration.reactions)
    width = max((len(r.factors) for r in declaration.reactions), default=0)
    log_c0 = math.log(declaration.standard_concentration_mM)

    route_catalyst = layout["reaction_route_catalyst"].copy()
    route_has_catalyst = layout["reaction_route_has_catalyst"].copy()
    entry_km = np.ones((count, entry_width), dtype=np.float64)
    entry_sat = np.zeros((count, entry_width), dtype=bool)
    route_share = np.ones(count, dtype=np.int64)
    route_denom_ind = np.zeros(count, dtype=bool)
    route_gamma0 = np.zeros(count, dtype=np.float64)
    factor_basal = np.zeros((count, width), dtype=np.float64)
    routed_node_mask = np.zeros(x.capacity + x.extracellular_capacity, dtype=bool)

    meta_by_reaction = {}
    for r in declaration.reactions:
        reactants = dict(r.reactants)
        products = dict(r.products)
        touched = sorted({row[s] for s in (*reactants, *products)})
        sat_dict = dict(r.saturation_map)
        km_vals = [float(sat_dict[names[s]]) if names[s] in sat_dict else 1.0 for s in touched]
        sat_vals = [names[s] in sat_dict for s in touched]
        gamma0 = 0.0
        if r.law == PASSIVE_SATURABLE_LAW:
            dg0 = sum(
                (float(products.get(names[s], 0)) - float(reactants.get(names[s], 0)))
                * mu_by_name[names[s]]
                for s in touched
            )
            log_k_shift = sum(
                (float(products.get(names[s], 0)) - float(reactants.get(names[s], 0)))
                * (math.log(sat_dict[names[s]]) - log_c0)
                for s in touched
                if names[s] in sat_dict
            )
            gamma0 = (dg0 + log_k_shift) / float(r.affinity_share)
        meta_by_reaction[r.id] = (km_vals, sat_vals, gamma0)

    n_cap = x.capacity
    for j, route in enumerate(routes):
        r = by_id[route.reaction]
        idx_node = (
            cell_index[route.node]
            if route.kind == "cell"
            else n_cap + outside_index[route.node]
        )
        routed_node_mask[idx_node] = True
        if r.law == PASSIVE_SATURABLE_LAW:
            km_vals, sat_vals, gamma0 = meta_by_reaction[r.id]
            n_entries = len(km_vals)
            entry_km[j, :n_entries] = km_vals
            entry_sat[j, :n_entries] = sat_vals
            route_share[j] = int(r.affinity_share)
            route_denom_ind[j] = r.denominator == DENOMINATOR_INDEPENDENT
            route_gamma0[j] = gamma0
            if r.catalyst is not None:
                route_catalyst[j] = row[r.catalyst]
                route_has_catalyst[j] = True
        for i, f in enumerate(r.factors):
            factor_basal[j, i] = f.basal_fraction

    layout["reaction_route_catalyst"] = route_catalyst
    layout["reaction_route_has_catalyst"] = route_has_catalyst
    layout["reaction_entry_km_mM"] = entry_km
    layout["reaction_entry_saturated"] = entry_sat
    layout["reaction_route_affinity_share"] = route_share
    layout["reaction_route_denom_independent"] = route_denom_ind
    layout["reaction_route_gamma0"] = route_gamma0
    layout["reaction_factor_basal"] = factor_basal
    layout["reaction_routed_node_mask"] = routed_node_mask
    layout.update(_bind_constitutive_modifiers(declaration))
    state["reaction_route_heat_pJ"] = np.zeros(count, dtype=np.float64)
    return state, layout


class ExtendedNetwork(NamedTuple):
    """FR-89 extended network arrays on the combined node axis [cells, then outside]."""

    node: object
    rows: int
    size: int
    mask: object
    volume: object
    route_volume: object
    entry_row: object
    entry_alpha: object
    entry_beta: object
    entry_nu: object
    catalyst: object
    has_catalyst: object
    passive: object  # [route] bool: PASSIVE or PASSIVE_SATURABLE.
    passive_ideal: object  # [route] bool: PASSIVE only.
    passive_saturable: object  # [route] bool: PASSIVE_SATURABLE only.
    saturable: object  # [route] bool: DRIVEN_MICHAELIS_MENTEN.
    on: object  # [route] bool: multiplier > 0.
    multiplier: object  # [route]: scheduled multiplier >= 0.
    driven_scale: object
    passive_scale: object
    delta_mu_RT: object
    standard_pJ: object
    sigma: object  # [route]: sum_s |nu_{r,s}| for the O(entries) spectral bound.
    RT: object


def _extended_network(p, multiplier, *, xp, volumes=None, active=None, outside_active=None):
    n = p.active.shape[0]
    size = n + p.outside_active.shape[0]
    rows = p.reaction_rows.shape[0]
    node = xp.where(p.reaction_route_outside, n + p.reaction_route_node, p.reaction_route_node)
    if active is None and outside_active is None:
        mask = xp.concatenate((p.active, p.outside_active & ~p.reservoir))
    else:
        cell_active = p.active if active is None else active
        out_active = p.outside_active if outside_active is None else outside_active
        mask = xp.concatenate((cell_active, out_active & ~p.reservoir))
        multiplier = xp.where(mask[node], multiplier, 0.0)
    cell, outside = (p.volume, p.extracellular_volume) if volumes is None else volumes
    volume = xp.concatenate((cell, outside))
    route_volume = volume[node]
    entry_row = p.reaction_entry_row
    entry_alpha, entry_beta = p.reaction_entry_alpha, p.reaction_entry_beta
    entry_nu = entry_beta - entry_alpha
    law = p.reaction_route_law
    c0, rate = p.reaction_standard_concentration_mM, p.reaction_rate_constant
    RT = 1e-3 * R * p.temperature
    entry_mu = p.reaction_standard_mu_RT[entry_row]
    delta_mu_RT = species_sum(xp.moveaxis(entry_nu * entry_mu, 1, 0), xp=xp)
    sigma = species_sum(xp.moveaxis(xp.abs(entry_nu), 1, 0), xp=xp)
    passive_ideal = law == PASSIVE
    passive_saturable = law == PASSIVE_SATURABLE
    passive = passive_ideal | passive_saturable
    driven_rate = xp.where(~passive, rate, 0.0)
    ideal_rate_k = xp.where(passive_ideal, rate, 0.0)
    return ExtendedNetwork(
        node=node,
        rows=rows,
        size=size,
        mask=mask,
        volume=volume,
        route_volume=route_volume,
        entry_row=entry_row,
        entry_alpha=entry_alpha,
        entry_beta=entry_beta,
        entry_nu=entry_nu,
        catalyst=p.reaction_route_catalyst,
        has_catalyst=p.reaction_route_has_catalyst,
        passive=passive,
        passive_ideal=passive_ideal,
        passive_saturable=passive_saturable,
        saturable=law == DRIVEN_MICHAELIS_MENTEN,
        on=multiplier > 0,
        multiplier=multiplier,
        driven_scale=_safe_scale_product(multiplier, driven_rate, route_volume, xp=xp),
        passive_scale=_safe_scale_product(multiplier, route_volume, c0, ideal_rate_k, xp=xp),
        delta_mu_RT=delta_mu_RT,
        standard_pJ=RT * (p.reaction_standard_mu_RT - xp.log(c0)),
        sigma=sigma,
        RT=RT,
    )


def _log_sum_exp_share(y, m_share, *, xp):
    """[route] log(sum_{j=0}^{m-1} exp(j * y)), overflow-free for all real y and m in 1..8."""
    j = xp.arange(MAX_AFFINITY_SHARE, dtype=xp.float64)[None, :]
    active = j < m_share[:, None]
    m_minus_1 = (m_share - 1).astype(xp.float64)
    shift = xp.where(m_share > 1, xp.maximum(0.0, m_minus_1 * y), 0.0)
    terms = xp.where(
        active & (j > 0.0),
        j * y[:, None] - shift[:, None],
        xp.where(active, -shift[:, None], 0.0),
    )
    exp_terms = xp.where(active, xp.exp(terms), 0.0)
    total = entity_sum(exp_terms, axis=1, xp=xp)
    return shift + xp.log(total)


def _has_constitutive_modifiers(p) -> bool:
    """Static predicate: True iff layout ``p`` binds at least one FR-89 constitutive modifier.
    False on all non-modifier ExtendedLocalSpeciesReactions worlds and synthetic layouts,
    guaranteeing strict 0-diff jaxpr invariance when constitutive modifiers are unused."""
    mod_kind = getattr(p, "reaction_mod_kind", None)
    return mod_kind is not None and mod_kind.shape[0] > 0


def _constitutive_modifier_kwargs(p, motor_cw, external_signals):
    """Forward modifier runtime overrides iff ``p`` binds constitutive modifiers; fail closed
    when non-None overrides are passed to a non-modifier extended world (0 JAX ops when None)."""
    if _has_constitutive_modifiers(p):
        return dict(motor_cw=motor_cw, external_signals=external_signals)
    if motor_cw is not None:
        raise ConfigError(
            f"{LAW_ID}: motor_cw supplied on a reaction network with no constitutive modifiers"
        )
    if external_signals is not None:
        raise ConfigError(
            f"{LAW_ID}: external_signals supplied on a reaction network with no constitutive "
            "modifiers"
        )
    return {}


def _unwrap_declaration(declaration_or_spec):
    if type(declaration_or_spec) is Reactions:
        return declaration_or_spec
    model = getattr(declaration_or_spec, "model", declaration_or_spec)
    for op_decl in getattr(model, "operators", ()):
        if getattr(op_decl, "law", None) == LAW_ID:
            return op_decl
    raise ConfigError(f"Expected a {LAW_ID} Reactions declaration or CompositeSpec")


def pack_motor_cw(declaration_or_spec, cw_by_shaft=None):
    """Pack a runtime shaft state dict ``{shaft_index: 0|1}`` or sequence into the float64
    ``[n_shafts]`` array consumed by ``reaction_mod_motor_cw`` / ``motor_cw=``."""
    decl = _unwrap_declaration(declaration_or_spec)
    info = _collect_modifier_structure(decl)
    n_shafts = info["n_shafts"]
    out = np.asarray(info["motor_default_cw"], dtype=np.float64).copy()
    if cw_by_shaft is None:
        return out
    if isinstance(cw_by_shaft, dict):
        for k, v in cw_by_shaft.items():
            if type(k) is not int or not (0 <= k < n_shafts):
                raise ConfigError(
                    f"{LAW_ID}: invalid motor shaft index {k!r} (valid range: 0..{n_shafts - 1})"
                )
            if type(v) is bool:
                out[k] = 1.0 if v else 0.0
            elif type(v) in (int, float) and v in (0, 1):
                out[k] = float(v)
            else:
                raise ConfigError(
                    f"{LAW_ID}: motor shaft {k} state must be binary 0/1 or bool (got {v!r})"
                )
        return out
    arr = np.asarray(cw_by_shaft, dtype=np.float64)
    if arr.shape != (n_shafts,):
        raise ConfigError(
            f"{LAW_ID}: motor_cw sequence must have shape ({n_shafts},) (got {arr.shape})"
        )
    if not np.all(np.isfinite(arr) & ((arr == 0.0) | (arr == 1.0))):
        raise ConfigError(f"{LAW_ID}: motor_cw values must be binary 0 or 1")
    return arr.copy()


def pack_external_signals(declaration_or_spec, signals=None):
    """Pack a runtime external signal dict ``{signal_id: value}`` into the float64 ``[n_ext]``
    array consumed by ``reaction_mod_ext_signals`` / ``external_signals=``."""
    decl = _unwrap_declaration(declaration_or_spec)
    info = _collect_modifier_structure(decl)
    ext_index = info["ext_index"]
    out = np.asarray([dv for _, dv in info["ext_signals"]], dtype=np.float64).copy()
    if signals is None:
        return out
    if not isinstance(signals, dict):
        arr = np.asarray(signals, dtype=np.float64)
        if arr.shape != out.shape:
            raise ConfigError(
                f"{LAW_ID}: external_signals array must have shape {out.shape} (got {arr.shape})"
            )
        if not np.all(np.isfinite(arr)):
            raise ConfigError(f"{LAW_ID}: external_signals values must be finite")
        return arr.copy()
    for name, val in signals.items():
        if name not in ext_index:
            raise ConfigError(f"{LAW_ID}: unknown external signal channel {name!r}")
        out[ext_index[name]] = _number(val, f"external signal {name!r}")
    return out


def _resolve_motor_cw(motor_cw, p, n_nodes, *, xp):
    n_shafts = p.reaction_mod_motor_cw.shape[0]
    if n_shafts == 0:
        if motor_cw is not None:
            if isinstance(motor_cw, dict) and len(motor_cw) > 0:
                raise ConfigError(f"{LAW_ID}: motor_cw supplied but no motor shafts are declared")
            if not isinstance(motor_cw, dict) and xp.asarray(motor_cw).size > 0:
                raise ConfigError(f"{LAW_ID}: motor_cw supplied but no motor shafts are declared")
        return xp.zeros((0, n_nodes), dtype=xp.float64), xp.asarray(True)
    if motor_cw is None:
        cw_1d = xp.asarray(p.reaction_mod_motor_cw, dtype=xp.float64)
        cw_2d = xp.broadcast_to(cw_1d[:, None], (n_shafts, n_nodes))
    elif isinstance(motor_cw, dict):
        base = np.array(p.reaction_mod_motor_cw, dtype=np.float64, copy=True)
        for k, v in motor_cw.items():
            if type(k) is not int or not (0 <= k < n_shafts):
                raise ConfigError(
                    f"{LAW_ID}: invalid motor shaft index {k!r} (valid range: 0..{n_shafts - 1})"
                )
            if type(v) is bool:
                base[k] = 1.0 if v else 0.0
            elif type(v) in (int, float) and v in (0, 1):
                base[k] = float(v)
            else:
                raise ConfigError(
                    f"{LAW_ID}: motor shaft {k} state must be binary 0/1 or bool (got {v!r})"
                )
        cw_1d = xp.asarray(base, dtype=xp.float64)
        cw_2d = xp.broadcast_to(cw_1d[:, None], (n_shafts, n_nodes))
    else:
        arr = xp.asarray(motor_cw, dtype=xp.float64)
        if arr.ndim == 1:
            if arr.shape[0] != n_shafts:
                raise ConfigError(
                    f"{LAW_ID}: motor_cw must have length {n_shafts} (got {arr.shape[0]})"
                )
            cw_2d = xp.broadcast_to(arr[:, None], (n_shafts, n_nodes))
        elif arr.ndim == 2:
            if arr.shape != (n_shafts, n_nodes):
                raise ConfigError(
                    f"{LAW_ID}: 2D motor_cw must have shape ({n_shafts}, {n_nodes}) "
                    f"(got {arr.shape})"
                )
            cw_2d = arr
        else:
            raise ConfigError(f"{LAW_ID}: motor_cw must be 1D or 2D (got ndim={arr.ndim})")
    cw_valid = xp.all(xp.isfinite(cw_2d) & ((cw_2d == 0.0) | (cw_2d == 1.0)))
    return cw_2d, cw_valid


def _resolve_external_signals(external_signals, p, n_nodes, *, xp):
    n_ext = p.reaction_mod_ext_signals.shape[0]
    if n_ext == 0:
        if external_signals is not None:
            if isinstance(external_signals, dict) and len(external_signals) > 0:
                raise ConfigError(
                    f"{LAW_ID}: external_signals supplied but no external signal channels declared"
                )
            if not isinstance(external_signals, dict) and xp.asarray(external_signals).size > 0:
                raise ConfigError(
                    f"{LAW_ID}: external_signals supplied but no external signal channels declared"
                )
        return xp.zeros((0, n_nodes), dtype=xp.float64), xp.asarray(True)
    if external_signals is None:
        ext_1d = xp.asarray(p.reaction_mod_ext_signals, dtype=xp.float64)
        ext_2d = xp.broadcast_to(ext_1d[:, None], (n_ext, n_nodes))
    elif isinstance(external_signals, dict):
        base = np.array(p.reaction_mod_ext_signals, dtype=np.float64, copy=True)
        for k, v in external_signals.items():
            if type(k) is not int or not (0 <= k < n_ext):
                raise ConfigError(
                    f"{LAW_ID}: external_signals dict key {k!r} must be an int index in "
                    f"[0, {n_ext}) (use pack_external_signals(declaration, dict) for named signals)"
                )
            base[k] = _number(v, f"external_signals[{k}]")
        ext_1d = xp.asarray(base, dtype=xp.float64)
        ext_2d = xp.broadcast_to(ext_1d[:, None], (n_ext, n_nodes))
    else:
        arr = xp.asarray(external_signals, dtype=xp.float64)
        if arr.ndim == 1:
            if arr.shape[0] != n_ext:
                raise ConfigError(
                    f"{LAW_ID}: external_signals must have length {n_ext} (got {arr.shape[0]})"
                )
            ext_2d = xp.broadcast_to(arr[:, None], (n_ext, n_nodes))
        elif arr.ndim == 2:
            if arr.shape != (n_ext, n_nodes):
                raise ConfigError(
                    f"{LAW_ID}: 2D external_signals must have shape ({n_ext}, {n_nodes}) "
                    f"(got {arr.shape})"
                )
            ext_2d = arr
        else:
            raise ConfigError(
                f"{LAW_ID}: external_signals must be 1D or 2D (got ndim={arr.ndim})"
            )
    ext_valid = xp.all(xp.isfinite(ext_2d))
    return ext_2d, ext_valid


def _mod_barrier(value, xp):
    """``jax.lax.optimization_barrier`` on the device; identity on NumPy."""
    if xp is np:
        return value
    return jax.lax.optimization_barrier(value)


def _safe_two_sum(a, b, *, xp):
    """Overflow/NaN-safe, FMA-immune Knuth ``TwoSum`` returning ``(s, e)`` with
    ``s + e == a + b`` exactly for finite binary64 operands.

    When ``a``, ``b``, or ``s = a + b`` is non-finite (for example, float64 overflow to ``+-inf``),
    ``s`` preserves the IEEE-754 non-finite result and ``e`` is masked to ``0.0`` so the error term
    never generates ``inf - inf = NaN`` or raises ``invalid`` under strict ``np.errstate`` or JAX
    AD.
    """
    if xp is np:
        with np.errstate(over="ignore", invalid="ignore"):
            s = a + b
    else:
        s = _mod_barrier(a + b, xp)
    fin = xp.isfinite(s) & xp.isfinite(a) & xp.isfinite(b)
    safe_s = xp.where(fin, s, 0.0)
    safe_a = xp.where(fin, a, 0.0)
    safe_b = xp.where(fin, b, 0.0)
    v = _mod_barrier(safe_s - safe_a, xp)
    a_prime = _mod_barrier(safe_s - v, xp)
    da, db = _mod_barrier((safe_a - a_prime, safe_b - v), xp)
    e = _mod_barrier(da + db, xp)
    return s, e


def _safe_two_word_add(hi, lo, value, *, xp):
    """Add ``value`` into a renormalized compensated ``(hi, lo)`` pair via Knuth ``TwoSum``."""
    s, e = _safe_two_sum(hi, value, xp=xp)
    c = _mod_barrier(lo + e, xp)
    return _safe_two_sum(s, c, xp=xp)


def _safe_pair_add(a, b, *, xp):
    """Add two compensated ``(hi, lo)`` pairs into a renormalized compensated ``(hi, lo)`` pair."""
    hi_a, lo_a = a
    hi_b, lo_b = b
    s, e = _safe_two_sum(hi_a, hi_b, xp=xp)
    c = _mod_barrier(_mod_barrier(lo_a + lo_b, xp) + e, xp)
    return _safe_two_sum(s, c, xp=xp)


COMPENSATED_FOLD_PRECISION_TOL = 1.0e-13


def _renorm_quad_5(s0, s1, s2, s3, s4, *, xp):
    """Hida-Li-Bailey two-pass ``TwoSum`` renormalization reducing 5 terms ``(s0..s4)`` into 4
    non-overlapping float64 limbs ``(b0, b1, b2, b3)`` plus exact dropped residual ``e_drop``
    with ``b0 + b1 + b2 + b3 + e_drop == s0 + s1 + s2 + s3 + s4`` for finite operands."""
    # Pass 1 (bottom-up TwoSum sweep): propagate carries upward and push roundoff errors downward.
    t3, c4 = _safe_two_sum(s3, s4, xp=xp)
    t2, c3 = _safe_two_sum(s2, t3, xp=xp)
    t1, c2 = _safe_two_sum(s1, t2, xp=xp)
    c0, c1 = _safe_two_sum(s0, t1, xp=xp)

    # Pass 2 (top-down branchless zero-eliminating TwoSum compaction for NumPy == JAX parity).
    z = xp.zeros_like(c0)
    b0 = b1 = b2 = b3 = z
    k = xp.zeros(c0.shape, dtype=xp.int64)
    s = c0
    for c_i in (c1, c2, c3, c4):
        s_new, e = _safe_two_sum(s, c_i, xp=xp)
        nz = e != 0.0
        b0 = xp.where(nz & (k == 0), s_new, b0)
        b1 = xp.where(nz & (k == 1), s_new, b1)
        b2 = xp.where(nz & (k == 2), s_new, b2)
        b3 = xp.where(nz & (k == 3), s_new, b3)
        k = xp.where(nz, k + 1, k)
        s = xp.where(nz, e, s_new)
    b0 = xp.where(k == 0, s, b0)
    b1 = xp.where(k == 1, s, b1)
    b2 = xp.where(k == 2, s, b2)
    b3 = xp.where(k == 3, s, b3)
    e_drop = xp.where(k >= 4, s, z)
    return b0, b1, b2, b3, e_drop


def _safe_nonneg_add_upper(a, b, *, xp):
    """Return a float64 upper bound ``>= a + b`` for non-negative ``a, b`` that is bitwise
    identical between NumPy and compiled JAX even under XLA CPU DAZ/FTZ.

    Exact whenever both operands are ``0`` or ``>= 2^-970`` and ``a + b`` is exact in binary64;
    clamps nonzero subnormal inputs up to ``2^-1022`` via raw IEEE-754 magnitude bits and bumps
    up by at least one ULP whenever round-to-nearest-even can round downward, preserving IEEE-754
    non-finite propagation without NumPy overflow/invalid warnings.
    """
    u0 = xp.uint64(0)
    u_min = xp.uint64(_F64_NORMAL_MIN_BITS)
    u_safe = xp.uint64(_F64_SAFE_ADD_BITS)
    mag_a = _float64_mag_bits(a, xp=xp)
    mag_b = _float64_mag_bits(b, xp=xp)
    nz_a = mag_a != u0
    nz_b = mag_b != u0
    a_n = xp.where(nz_a & (mag_a < u_min), _F64_NORMAL_MIN, a)
    b_n = xp.where(nz_b & (mag_b < u_min), _F64_NORMAL_MIN, b)
    s, e = _safe_two_sum(a_n, b_n, xp=xp)
    small_op = (nz_a & (mag_a < u_safe)) | (nz_b & (mag_b < u_safe))
    bump = xp.isfinite(s) & xp.where(small_op, nz_a & nz_b, e > 0.0)
    mag_s = _float64_mag_bits(s, xp=xp)
    s_small = mag_s < u_safe
    if xp is np:
        with np.errstate(over="ignore", invalid="ignore"):
            step = np.where(s_small, _F64_NORMAL_MIN, np.where(bump, s, 0.0) * (2.0**-52))
            up = s + np.where(bump, step, 0.0)
    else:
        step = xp.where(
            s_small,
            _F64_NORMAL_MIN,
            _mod_barrier(xp.where(bump, s, 0.0) * (2.0**-52), xp),
        )
        up = _mod_barrier(s + xp.where(bump, step, 0.0), xp)
    return xp.where(bump, up, s)


def _quad_all_finite(quad, *, xp):
    """Elementwise bool mask True iff all 4 limbs and ``drop_abs`` of ``quad`` are finite."""
    w0, w1, w2, w3, drop_abs = quad
    return (
        xp.isfinite(w0)
        & xp.isfinite(w1)
        & xp.isfinite(w2)
        & xp.isfinite(w3)
        & xp.isfinite(drop_abs)
    )


def _quad_add(carry, term, *, xp):
    """Fold ``term`` through a 4-limb (~212-bit) error-free ``TwoSum`` cascade with Hida-Li-Bailey
    renormalization and non-negative dropped-error upper-bound accumulation."""
    w0, w1, w2, w3, drop_abs = carry
    s0, e0 = _safe_two_sum(w0, term, xp=xp)
    s1, e1 = _safe_two_sum(w1, e0, xp=xp)
    s2, e2 = _safe_two_sum(w2, e1, xp=xp)
    s3, e3 = _safe_two_sum(w3, e2, xp=xp)
    b0, b1, b2, b3, e_drop = _renorm_quad_5(s0, s1, s2, s3, e3, xp=xp)
    fin = xp.isfinite(b0) & xp.isfinite(term) & xp.isfinite(w0)
    drop_sum = _safe_nonneg_add_upper(drop_abs, xp.abs(e_drop), xp=xp)
    drop_next = xp.where(fin, drop_sum, drop_abs)
    return b0, b1, b2, b3, drop_next


def _quad_fold_terms(init_carry, terms, *, xp):
    """Fold ``terms`` along axis 0 into 4-limb quad ``init_carry`` bit-for-bit identically
    between NumPy and compiled JAX (using ``jax.lax.scan(..., unroll=1)`` on JAX so XLA compiles
    a single ``_quad_add`` body regardless of ``terms.shape[0]``)."""
    n_terms = terms.shape[0]
    if n_terms == 0:
        return init_carry
    if xp is not np and n_terms > 1:
        final_carry, _ = jax.lax.scan(
            lambda carry, term: (_quad_add(carry, term, xp=xp), None),
            init_carry,
            terms,
            unroll=1,
        )
        return final_carry
    carry = init_carry
    for idx in range(n_terms):
        carry = _quad_add(carry, terms[idx], xp=xp)
    return carry


def _quad_add_quad(qa, qb, *, xp):
    """Add two 4-limb quads ``(w0, w1, w2, w3, drop_abs)`` into a renormalized 4-limb quad."""
    a0, a1, a2, a3, da = qa
    b0, b1, b2, b3, db = qb
    drop_init = _safe_nonneg_add_upper(da, db, xp=xp)
    return _quad_fold_terms(
        (a0, a1, a2, a3, drop_init),
        xp.stack((b0, b1, b2, b3), axis=0),
        xp=xp,
    )


def _compensated_fold_quad4(values, *, xp):
    """FMA-immune, overflow/NaN-safe 4-limb (~212-bit) Knuth ``TwoSum`` serial left fold over
    axis 0 with Hida-Li-Bailey renormalization and non-negative dropped-error upper bound.

    Returns the full 5-tuple ``(w0, w1, w2, w3, drop_abs)`` bit-for-bit identically between
    NumPy and compiled JAX.
    """
    n_terms = values.shape[0]
    if n_terms == 0:
        z = xp.zeros(values.shape[1:], dtype=xp.float64)
        return z, z, z, z, z
    values = _mod_barrier(values, xp)
    if n_terms == 1:
        v0 = values[0]
        z = xp.zeros_like(v0)
        return v0, z, z, z, z
    if n_terms == 2:
        hi, lo = _safe_two_sum(values[0], values[1], xp=xp)
        z = xp.zeros_like(hi)
        return hi, lo, z, z, z
    z0 = xp.zeros_like(values[0])
    return _quad_fold_terms((values[0], z0, z0, z0, z0), values[1:], xp=xp)


def _collapse_quad_to_pair(quad, *, xp):
    """Collapse a 4-limb quad ``(w0, w1, w2, w3, drop_abs)`` to a renormalized ``(hi, lo)`` pair
    plus a guaranteed upper bound ``drop_total >= drop_abs + |(w0 + w1 + w2 + w3) - (hi + lo)|``."""
    w0, w1, w2, w3, drop_abs = quad
    t23, e23 = _safe_two_sum(w2, w3, xp=xp)
    tail, e123 = _safe_two_sum(w1, t23, xp=xp)
    hi, lo = _safe_two_sum(w0, tail, xp=xp)
    e_col = _safe_nonneg_add_upper(xp.abs(e123), xp.abs(e23), xp=xp)
    fin = (
        xp.isfinite(hi)
        & xp.isfinite(lo)
        & xp.isfinite(w0)
        & xp.isfinite(w1)
        & xp.isfinite(w2)
        & xp.isfinite(w3)
    )
    drop_total = xp.where(fin, _safe_nonneg_add_upper(drop_abs, e_col, xp=xp), drop_abs)
    return hi, lo, drop_total


def _compensated_fold_quad(values, *, xp):
    """FMA-immune, overflow/NaN-safe 4-limb (~212-bit) Knuth ``TwoSum`` serial left fold over
    axis 0 with Hida-Li-Bailey renormalization and residual tracking.

    Maintains 4 non-overlapping float64 limbs ``(w0, w1, w2, w3)`` (exact across up to 4
    separated magnitude tiers / ~212 bits of dynamic range) plus an accumulated non-negative
    dropped-error bound. Collapses the final 4-limb expansion to a renormalized ``(hi, lo)`` pair
    and returns ``(hi, lo, drop_total)`` with ``drop_total >= |exact_sum - (hi + lo)|``
    unconditionally (including any 3rd/4th-limb collapse residual), bit-for-bit identically
    between NumPy and compiled JAX.
    """
    n_terms = values.shape[0]
    if n_terms <= 2:
        w0, w1, _, _, drop_abs = _compensated_fold_quad4(values, xp=xp)
        return w0, w1, drop_abs
    return _collapse_quad_to_pair(_compensated_fold_quad4(values, xp=xp), xp=xp)


def _compensated_fold_pair(values, *, xp):
    """FMA-immune, overflow/NaN-safe 4-limb (~212-bit) Knuth ``TwoSum`` serial left fold over
    axis 0 returning a renormalized ``(hi, lo)`` pair.

    Exact across up to 4 separated float64 magnitude tiers (~212 bits) while staying bit-for-bit
    identical between NumPy and compiled JAX (unrolled for ``K <= UNROLLED_TERMS`` and
    ``jax.lax.scan`` above). For fail-closed beyond-4-limb cancellation detection, use
    ``_compensated_fold_pair_checked``.
    """
    hi, lo, _ = _compensated_fold_quad(values, xp=xp)
    return hi, lo


def _compensated_fold_pair_checked(
    values,
    *,
    xp,
    abs_tol: float = 0.0,
    rel_tol: float = COMPENSATED_FOLD_PRECISION_TOL,
):
    """Checked 4-limb (~212-bit) compensated fold returning ``(hi, lo, precision_ok)``.

    ``precision_ok`` fails closed (``False``) whenever any operand/result is non-finite or the
    accumulated dropped-limb bound exceeds ``max(abs_tol, rel_tol * |hi|)``.

    Default ``abs_tol=0.0, rel_tol=COMPENSATED_FOLD_PRECISION_TOL`` is strictly scale-invariant
    (any non-zero dropped 5th limb against ``hi == 0`` fails closed regardless of unit scale).
    Callers in dimensionless log/logit space pass explicit ``abs_tol=COMPENSATED_FOLD_PRECISION_TOL,
    rel_tol=0.0``.
    """
    hi, lo, drop_abs = _compensated_fold_quad(values, xp=xp)
    fin = xp.isfinite(hi) & xp.isfinite(lo) & xp.isfinite(drop_abs)
    safe_abs_hi = xp.where(fin, xp.abs(hi), 0.0)
    safe_drop = xp.where(fin, drop_abs, 0.0)
    if rel_tol == 0.0:
        limit = abs_tol
    elif abs_tol == 0.0:
        limit = rel_tol * safe_abs_hi
    else:
        limit = xp.maximum(abs_tol, rel_tol * safe_abs_hi)
    precision_ok = fin & (safe_drop <= limit)
    return hi, lo, precision_ok


def _bits_to_float64(bits, *, xp):
    """Bitcast ``uint64`` array to IEEE-754 ``float64`` identically on NumPy and JAX."""
    if xp is jnp:
        return jax.lax.bitcast_convert_type(jnp.asarray(bits, dtype=jnp.uint64), jnp.float64)
    arr = np.asarray(bits, dtype=np.uint64)
    if arr.ndim > 0 and not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    return arr.view(np.float64)


def _norm_mantissa_f64(mag_bits, *, xp):
    """Map IEEE-754 magnitude bits of a finite positive normal binary64 into ``[1.0, 2.0)``."""
    m_bits = (mag_bits & xp.uint64(_F64_MANTISSA_MASK)) | xp.uint64(_F64_EXP_ONE_BITS)
    return _bits_to_float64(m_bits, xp=xp)


def _two_prod_unit(a, b, *, xp):
    """FMA-immune Veltkamp-Dekker exact ``TwoProd(a, b) -> (p, e)`` for ``a, b in [1.0, 2.0)``.

    Because both operands lie in ``[1.0, 2.0)``, Veltkamp splitting and all partial products
    stay strictly within ``[2^-104, 2^28]`` (zero overflow, zero subnormals, 100% immune to
    XLA CPU DAZ/FTZ) with exact ``p + e == a * b``.
    """
    p = _mod_barrier(a * b, xp)
    ca = _mod_barrier(a * _VELTKAMP_SPLIT, xp)
    a_hi = _mod_barrier(ca - _mod_barrier(ca - a, xp), xp)
    a_lo = _mod_barrier(a - a_hi, xp)
    cb = _mod_barrier(b * _VELTKAMP_SPLIT, xp)
    b_hi = _mod_barrier(cb - _mod_barrier(cb - b, xp), xp)
    b_lo = _mod_barrier(b - b_hi, xp)
    e = _mod_barrier(
        _mod_barrier(
            _mod_barrier(
                _mod_barrier(_mod_barrier(a_hi * b_hi, xp) - p, xp)
                + _mod_barrier(a_hi * b_lo, xp),
                xp,
            )
            + _mod_barrier(a_lo * b_hi, xp),
            xp,
        )
        + _mod_barrier(a_lo * b_lo, xp),
        xp,
    )
    return p, e


def _safe_nonneg_scale(scale, value, mask, *, xp):
    """Compute exact IEEE-754 upward-rounded (RNDU) ``|scale| * value`` on finite normal results
    for non-negative ``value`` on ``mask``, with a conservative ``_F64_NORMAL_MIN`` (``2^-1022``)
    upper bound at the subnormal/DAZ floor (zero underestimates; preserves non-finite inputs on
    ``mask`` as ``+inf``; zero NumPy overflow warnings)."""
    u0 = xp.uint64(0)
    u_min = xp.uint64(_F64_NORMAL_MIN_BITS)
    u_inf = xp.uint64(_F64_INF_BITS)
    u_mag = xp.uint64(_F64_MAG_MASK)
    bits_v = _float64_raw_bits(value, xp=xp)
    bits_s = _float64_raw_bits(scale, xp=xp)
    mag_v = bits_v & u_mag
    mag_s = bits_s & u_mag
    v_fin = mag_v < u_inf
    s_fin = mag_s < u_inf
    v_pos = (bits_v != u0) & (bits_v < u_inf)
    nonfin = mask & (~v_fin | (~s_fin & (mag_v != u0)))
    active = mask & v_pos & s_fin & (mag_s != u0)
    v_norm = xp.where(active & (mag_v < u_min), _F64_NORMAL_MIN, value)
    s_norm = xp.where(active & (mag_s < u_min), _F64_NORMAL_MIN, xp.abs(scale))
    s_safe = xp.where(active, s_norm, 1.0)
    v_safe = xp.where(active, v_norm, 1.0)
    if xp is np:
        with np.errstate(over="ignore", invalid="ignore"):
            prod = s_safe * v_safe
    else:
        prod = _mod_barrier(s_safe * v_safe, xp)
    mag_p = _float64_mag_bits(prod, xp=xp)
    p_fin = mag_p < u_inf
    p_normal = active & p_fin & (mag_p >= u_min)
    m_s = _norm_mantissa_f64(_float64_mag_bits(s_safe, xp=xp), xp=xp)
    m_v = _norm_mantissa_f64(_float64_mag_bits(v_safe, xp=xp), xp=xp)
    _, err_m = _two_prod_unit(m_s, m_v, xp=xp)
    prod_up = _bits_to_float64(mag_p + xp.uint64(1), xp=xp)
    prod_rndu = xp.where(
        active & p_fin & (mag_p < u_min),
        _F64_NORMAL_MIN,
        xp.where(p_normal & (err_m > 0.0), prod_up, prod),
    )
    return xp.where(nonfin, xp.inf, xp.where(active, prod_rndu, 0.0))


def _safe_nonneg_div(value, scale, mask, *, xp):
    """Compute exact IEEE-754 upward-rounded (RNDU) ``value / scale`` on finite normal results
    for non-negative ``value`` and positive ``scale`` on ``mask``, with a conservative
    ``_F64_NORMAL_MIN`` (``2^-1022``) upper bound at the subnormal/DAZ floor (zero underestimates;
    returns ``+inf`` on non-finite ``value`` or non-positive/subnormal/non-finite ``scale`` with
    positive ``value``; zero NumPy overflow warnings)."""
    u0 = xp.uint64(0)
    u_min = xp.uint64(_F64_NORMAL_MIN_BITS)
    u_inf = xp.uint64(_F64_INF_BITS)
    u_mag = xp.uint64(_F64_MAG_MASK)
    u52 = xp.uint64(52)
    u1023 = xp.uint64(1023)
    bits_v = _float64_raw_bits(value, xp=xp)
    bits_s = _float64_raw_bits(scale, xp=xp)
    mag_v = bits_v & u_mag
    v_fin = mag_v < u_inf
    v_pos = (bits_v != u0) & (bits_v < u_inf)
    s_pos_norm = (bits_s >= u_min) & (bits_s < u_inf)
    nonfin = mask & (~v_fin | (v_pos & ~s_pos_norm))
    active = mask & v_pos & s_pos_norm
    v_sub = active & (mag_v < u_min)
    v_norm = xp.where(v_sub, _F64_NORMAL_MIN, value)
    s_safe = xp.where(active, scale, 1.0)
    v_safe = xp.where(active, v_norm, 1.0)
    if xp is np:
        with np.errstate(over="ignore", invalid="ignore"):
            quot = v_safe / s_safe
    else:
        quot = _mod_barrier(v_safe / s_safe, xp)
    mag_q = _float64_mag_bits(quot, xp=xp)
    q_fin = mag_q < u_inf
    q_normal = active & q_fin & (mag_q >= u_min)
    mag_vn = _float64_mag_bits(v_safe, xp=xp)
    mag_sn = _float64_mag_bits(s_safe, xp=xp)
    m_v = _norm_mantissa_f64(mag_vn, xp=xp)
    m_s = _norm_mantissa_f64(mag_sn, xp=xp)
    m_q = _norm_mantissa_f64(xp.where(q_normal, mag_q, xp.uint64(_F64_EXP_ONE_BITS)), xp=xp)
    shift_one = ((mag_vn >> u52) + u1023) > ((mag_sn >> u52) + (mag_q >> u52))
    v_scaled = xp.where(shift_one, 2.0 * m_v, m_v)
    pm, em = _two_prod_unit(m_q, m_s, xp=xp)
    rem = _mod_barrier(v_scaled - pm, xp)
    need_bump = q_normal & (rem > em)
    quot_up = _bits_to_float64(mag_q + xp.uint64(1), xp=xp)
    quot_rndu = xp.where(
        active & q_fin & (mag_q < u_min),
        _F64_NORMAL_MIN,
        xp.where(need_bump, quot_up, quot),
    )
    return xp.where(nonfin, xp.inf, xp.where(active, quot_rndu, 0.0))


def _exact_prod_err(a, b, prod, mask, *, xp):
    """Exact IEEE-754 rounding error magnitude ``|a * b - fl(a * b)|`` on finite normal products
    (with conservative DAZ/FTZ-immune upper bounds at the subnormal/underflow floor and ``+inf``
    on non-finite operands/products) without altering ``prod``."""
    u0 = xp.uint64(0)
    u_min = xp.uint64(_F64_NORMAL_MIN_BITS)
    u_inf = xp.uint64(_F64_INF_BITS)
    u52 = xp.uint64(52)
    u_mant = xp.uint64(_F64_MANTISSA_MASK)
    mag_a = _float64_mag_bits(a, xp=xp)
    mag_b = _float64_mag_bits(b, xp=xp)
    mag_p = _float64_mag_bits(prod, xp=xp)
    a_fin = mag_a < u_inf
    b_fin = mag_b < u_inf
    p_fin = mag_p < u_inf
    active = mask & (mag_a != u0) & (mag_b != u0)
    nonfin = mask & (~a_fin | ~b_fin | (active & ~p_fin))
    a_sub = active & a_fin & (mag_a < u_min)
    b_sub = active & b_fin & (mag_b < u_min)
    p_sub = active & a_fin & b_fin & p_fin & (mag_p < u_min)
    normal_ok = active & a_fin & b_fin & p_fin & ~a_sub & ~b_sub & ~p_sub

    m_a = _norm_mantissa_f64(xp.where(normal_ok, mag_a, xp.uint64(_F64_EXP_ONE_BITS)), xp=xp)
    m_b = _norm_mantissa_f64(xp.where(normal_ok, mag_b, xp.uint64(_F64_EXP_ONE_BITS)), xp=xp)
    pm, em = _two_prod_unit(m_a, m_b, xp=xp)
    mag_em = _float64_mag_bits(em, xp=xp)
    em_nz = normal_ok & (mag_em != u0)
    ea_i = (mag_a >> u52).astype(xp.int64)
    eb_i = (mag_b >> u52).astype(xp.int64)
    eem_i = (mag_em >> u52).astype(xp.int64)
    # Exact subnormal product |a * b| < 2^-1022 that rounded UP to 2^-1022 on IEEE-754 RNE
    # (while XLA CPU FTZ flushes to 0.0): treat identically as subnormal -> _F64_NORMAL_MIN.
    ea_plus_eb = ea_i + eb_i
    exact_p_sub = normal_ok & (
        (ea_plus_eb < xp.int64(1023))
        | ((ea_plus_eb == xp.int64(1023)) & ((pm < 2.0) | ((pm == 2.0) & (em < 0.0))))
    )
    biased_e = ea_plus_eb + eem_i - xp.int64(2046)
    e_in_norm = em_nz & (biased_e >= xp.int64(1)) & (biased_e <= xp.int64(2046))
    e_ovf = em_nz & (biased_e > xp.int64(2046))
    safe_be = xp.where(e_in_norm, biased_e, xp.int64(1023)).astype(xp.uint64)
    exact_e = _bits_to_float64((safe_be << u52) | (mag_em & u_mant), xp=xp)
    norm_err = xp.where(
        ~em_nz,
        0.0,
        xp.where(e_ovf, xp.inf, xp.where(e_in_norm, exact_e, _F64_NORMAL_MIN)),
    )

    # Conservative DAZ/FTZ-immune bound for subnormal operand or subnormal/underflowed product:
    # if a is subnormal (|a| < 2^-1022), |a * b| < 2^-1022 * |b| (exact power-of-two multiply
    # whenever |b| >= 1.0, clamped up to _F64_NORMAL_MIN when |b| < 1.0); symmetric for b; if both
    # are normal and |a * b| < 2^-1022, |a * b - fl(a * b)| <= 2^-1022.
    b_for_suba = xp.where(a_sub & b_fin, xp.abs(xp.where(b_fin, b, 0.0)), 0.0)
    a_for_subb = xp.where(b_sub & a_fin, xp.abs(xp.where(a_fin, a, 0.0)), 0.0)
    if xp is np:
        with np.errstate(over="ignore", invalid="ignore"):
            sub_a_raw = b_for_suba * _F64_NORMAL_MIN
            sub_b_raw = a_for_subb * _F64_NORMAL_MIN
    else:
        sub_a_raw = _mod_barrier(b_for_suba * _F64_NORMAL_MIN, xp)
        sub_b_raw = _mod_barrier(a_for_subb * _F64_NORMAL_MIN, xp)
    sub_a_bound = xp.where(
        _float64_mag_bits(sub_a_raw, xp=xp) < u_min, _F64_NORMAL_MIN, sub_a_raw
    )
    sub_b_bound = xp.where(
        _float64_mag_bits(sub_b_raw, xp=xp) < u_min, _F64_NORMAL_MIN, sub_b_raw
    )
    sub_err = xp.where(
        a_sub & b_sub,
        _F64_NORMAL_MIN,
        xp.where(a_sub, sub_a_bound, xp.where(b_sub, sub_b_bound, _F64_NORMAL_MIN)),
    )
    any_sub = a_sub | b_sub | p_sub | exact_p_sub
    return xp.where(nonfin, xp.inf, xp.where(any_sub, sub_err, norm_err))


def _nonneg_fold_upper(terms, *, xp):
    """DAZ/FTZ-immune upward-bounded serial fold of non-negative ``terms`` along axis 0 via
    ``_safe_nonneg_add_upper``, bitwise identical between NumPy and compiled JAX."""
    n_terms = terms.shape[0]
    if n_terms == 0:
        return xp.zeros(terms.shape[1:], dtype=xp.float64)
    if n_terms == 1:
        return _safe_nonneg_add_upper(terms[0], xp.zeros_like(terms[0]), xp=xp)
    if xp is not np and n_terms > 2:
        final_acc, _ = jax.lax.scan(
            lambda acc, term: (_safe_nonneg_add_upper(acc, term, xp=xp), None),
            terms[0],
            terms[1:],
            unroll=1,
        )
        return final_acc
    acc = terms[0]
    for idx in range(1, n_terms):
        acc = _safe_nonneg_add_upper(acc, terms[idx], xp=xp)
    return acc


def _mul_div_limb_err(
    p_k,
    w_k,
    non_pow2,
    mask,
    *,
    xp,
    allow_pow2_w: bool = False,
    scale_mag=None,
    is_div: bool = False,
):
    """DAZ/FTZ-immune upper bound on IEEE-754 rounding error of ``scale * w_k`` or ``w_k / scale``.

    Returns ``0.0`` whenever ``w_k == 0`` or the operation is exact in normal binary64 (exact
    power-of-two ``scale``, or exact power-of-two ``w_k`` for multiplication when
    ``allow_pow2_w=True``) with exact result magnitude ``>= 2^-1022``; otherwise returns
    ``|p_k| * 2^-53 >= 0.5 * ulp(p_k)`` (or ``_F64_NORMAL_MIN`` when ``|p_k| < 2^-969`` or the
    exact power-of-two product/quotient is strictly subnormal ``< 2^-1022``).
    """
    u0 = xp.uint64(0)
    u_min = xp.uint64(_F64_NORMAL_MIN_BITS)
    u_inf = xp.uint64(_F64_INF_BITS)
    u_safe = xp.uint64(_F64_ERR_SAFE_BITS)
    u52 = xp.uint64(52)
    mag_w = _float64_mag_bits(w_k, xp=xp)
    mag_p = _float64_mag_bits(p_k, xp=xp)
    w_nz = mask & (mag_w != u0)
    p_fin = mag_p < u_inf
    if allow_pow2_w:
        non_pow2_w = (mag_w & xp.uint64(_F64_MANTISSA_MASK)) != u0
        inexact_scale = non_pow2 & non_pow2_w
    else:
        inexact_scale = non_pow2
    if scale_mag is not None:
        w_norm_fin = (mag_w >= u_min) & (mag_w < u_inf)
        s_norm_fin = (scale_mag >= u_min) & (scale_mag < u_inf)
        ew_i = (mag_w >> u52).astype(xp.int64)
        es_i = (scale_mag >> u52).astype(xp.int64)
        if is_div:
            exact_sub = w_norm_fin & s_norm_fin & ~non_pow2 & ((ew_i + xp.int64(1023)) <= es_i)
        else:
            exact_sub = w_norm_fin & s_norm_fin & ~inexact_scale & ((ew_i + es_i) <= xp.int64(1023))
    else:
        exact_sub = False
    has_err = w_nz & p_fin & (inexact_scale | (mag_p < u_min) | exact_sub)
    p_small = mag_p < u_safe
    if xp is np:
        with np.errstate(over="ignore", invalid="ignore"):
            err_val = np.where(
                p_small,
                _F64_NORMAL_MIN,
                np.abs(np.where(has_err & ~p_small, p_k, 0.0)) * (2.0**-53),
            )
    else:
        err_val = xp.where(
            p_small,
            _F64_NORMAL_MIN,
            _mod_barrier(xp.abs(xp.where(has_err & ~p_small, p_k, 0.0)) * (2.0**-53), xp),
        )
    return xp.where(has_err, err_val, 0.0)


def _quad_scale(quad, scale, mask, *, xp, scale_err=None):
    """Scale a 4-limb quad limb-wise by ``scale`` on ``mask`` (zero elsewhere), propagating
    ``drop_abs`` via ``_safe_nonneg_scale`` without NumPy overflow warnings.

    When ``scale_err`` is provided, also returns a conservative upper bound on propagated plus
    new IEEE-754 per-limb scalar-multiplication rounding error (``0.0`` for exact normal
    power-of-two scaling) without altering any limb values.
    """
    w0, w1, w2, w3, drop = quad
    if xp is np:
        with np.errstate(over="ignore", invalid="ignore"):
            s0 = np.where(mask, scale * np.where(mask, w0, 0.0), 0.0)
            m1 = mask & np.isfinite(s0)
            s1 = np.where(m1, scale * np.where(m1, w1, 0.0), 0.0)
            m2 = m1 & np.isfinite(s1)
            s2 = np.where(m2, scale * np.where(m2, w2, 0.0), 0.0)
            m3 = m2 & np.isfinite(s2)
            s3 = np.where(m3, scale * np.where(m3, w3, 0.0), 0.0)
    else:
        s0 = xp.where(mask, _mod_barrier(scale * xp.where(mask, w0, 0.0), xp), 0.0)
        m1 = mask & xp.isfinite(s0)
        s1 = xp.where(m1, _mod_barrier(scale * xp.where(m1, w1, 0.0), xp), 0.0)
        m2 = m1 & xp.isfinite(s1)
        s2 = xp.where(m2, _mod_barrier(scale * xp.where(m2, w2, 0.0), xp), 0.0)
        m3 = m2 & xp.isfinite(s2)
        s3 = xp.where(m3, _mod_barrier(scale * xp.where(m3, w3, 0.0), xp), 0.0)
    if scale_err is None:
        s_drop = _safe_nonneg_scale(scale, drop, mask, xp=xp)
        return s0, s1, s2, s3, s_drop
    # Batch drop and scale_err into a single RNDU call to halve XLA HLO TwoProd compilation cost.
    drop_b = xp.broadcast_to(drop, s0.shape)
    err_b = xp.broadcast_to(scale_err, s0.shape)
    scale_b = xp.broadcast_to(scale, s0.shape)
    mask_b = xp.broadcast_to(mask, s0.shape)
    scaled_pair = _safe_nonneg_scale(
        scale_b[None, ...], xp.stack((drop_b, err_b), axis=0), mask_b[None, ...], xp=xp
    )
    s_drop, prop_err = scaled_pair[0], scaled_pair[1]
    out = (s0, s1, s2, s3, s_drop)
    mag_s = _float64_mag_bits(scale, xp=xp)
    non_pow2 = (mag_s & xp.uint64(_F64_MANTISSA_MASK)) != xp.uint64(0)
    e0 = _mul_div_limb_err(s0, w0, non_pow2, mask, xp=xp, allow_pow2_w=True, scale_mag=mag_s)
    e1 = _mul_div_limb_err(s1, w1, non_pow2, m1, xp=xp, allow_pow2_w=True, scale_mag=mag_s)
    e2 = _mul_div_limb_err(s2, w2, non_pow2, m2, xp=xp, allow_pow2_w=True, scale_mag=mag_s)
    e3 = _mul_div_limb_err(s3, w3, non_pow2, m3, xp=xp, allow_pow2_w=True, scale_mag=mag_s)
    e01 = _safe_nonneg_add_upper(e0, e1, xp=xp)
    e23 = _safe_nonneg_add_upper(e2, e3, xp=xp)
    e_all = _safe_nonneg_add_upper(e01, e23, xp=xp)
    return out, _safe_nonneg_add_upper(prop_err, e_all, xp=xp)


def _quad_div(quad, scale, mask, *, xp, scale_err=None):
    """Divide a 4-limb quad limb-wise by positive ``scale`` on ``mask`` (zero elsewhere),
    propagating ``drop_abs`` via ``_safe_nonneg_div`` without NumPy overflow warnings.

    When ``scale_err`` is provided, also returns a conservative upper bound on propagated plus
    new IEEE-754 per-limb scalar-division rounding error (``0.0`` for exact normal power-of-two
    division) without altering any limb values.
    """
    w0, w1, w2, w3, drop = quad
    if xp is np:
        with np.errstate(over="ignore", invalid="ignore"):
            q0 = np.where(mask, np.where(mask, w0, 0.0) / scale, 0.0)
            m1 = mask & np.isfinite(q0)
            q1 = np.where(m1, np.where(m1, w1, 0.0) / scale, 0.0)
            m2 = m1 & np.isfinite(q1)
            q2 = np.where(m2, np.where(m2, w2, 0.0) / scale, 0.0)
            m3 = m2 & np.isfinite(q2)
            q3 = np.where(m3, np.where(m3, w3, 0.0) / scale, 0.0)
    else:
        q0 = xp.where(mask, _mod_barrier(xp.where(mask, w0, 0.0) / scale, xp), 0.0)
        m1 = mask & xp.isfinite(q0)
        q1 = xp.where(m1, _mod_barrier(xp.where(m1, w1, 0.0) / scale, xp), 0.0)
        m2 = m1 & xp.isfinite(q1)
        q2 = xp.where(m2, _mod_barrier(xp.where(m2, w2, 0.0) / scale, xp), 0.0)
        m3 = m2 & xp.isfinite(q2)
        q3 = xp.where(m3, _mod_barrier(xp.where(m3, w3, 0.0) / scale, xp), 0.0)
    if scale_err is None:
        q_drop = _safe_nonneg_div(drop, scale, mask, xp=xp)
        return q0, q1, q2, q3, q_drop
    drop_b = xp.broadcast_to(drop, q0.shape)
    err_b = xp.broadcast_to(scale_err, q0.shape)
    scale_b = xp.broadcast_to(scale, q0.shape)
    mask_b = xp.broadcast_to(mask, q0.shape)
    div_pair = _safe_nonneg_div(
        xp.stack((drop_b, err_b), axis=0), scale_b[None, ...], mask_b[None, ...], xp=xp
    )
    q_drop, prop_err = div_pair[0], div_pair[1]
    out = (q0, q1, q2, q3, q_drop)
    mag_s = _float64_mag_bits(scale, xp=xp)
    non_pow2 = (mag_s & xp.uint64(_F64_MANTISSA_MASK)) != xp.uint64(0)
    e0 = _mul_div_limb_err(q0, w0, non_pow2, mask, xp=xp, scale_mag=mag_s, is_div=True)
    e1 = _mul_div_limb_err(q1, w1, non_pow2, m1, xp=xp, scale_mag=mag_s, is_div=True)
    e2 = _mul_div_limb_err(q2, w2, non_pow2, m2, xp=xp, scale_mag=mag_s, is_div=True)
    e3 = _mul_div_limb_err(q3, w3, non_pow2, m3, xp=xp, scale_mag=mag_s, is_div=True)
    e01 = _safe_nonneg_add_upper(e0, e1, xp=xp)
    e23 = _safe_nonneg_add_upper(e2, e3, xp=xp)
    e_all = _safe_nonneg_add_upper(e01, e23, xp=xp)
    return out, _safe_nonneg_add_upper(prop_err, e_all, xp=xp)


def _compensated_fold(values, *, xp):
    """Collapse ``_compensated_fold_pair(values, xp=xp)`` to binary64."""
    hi, lo = _compensated_fold_pair(values, xp=xp)
    if values.shape[0] <= 1:
        return hi
    return _mod_barrier(hi + lo, xp)


def _weighted_log_activity(weights_mat, log_vals, *, xp, return_valid: bool = False):
    """Overflow/underflow-safe and JAX-AD-safe ``log(sum_t w[k, t] * exp(log_vals[t, n]))``
    where every row of ``weights_mat`` [K, N_team] is non-negative with positive row sum."""
    k_rows = weights_mat.shape[0]
    pos = weights_mat > 0.0
    safe_w = xp.where(pos, weights_mat, 1.0)
    log_terms = xp.log(safe_w)[:, :, None] + log_vals[None, :, :]
    first_idx = xp.argmax(pos, axis=1)
    fallback = log_terms[xp.arange(k_rows), first_idx, :]
    masked_terms = xp.where(pos[:, :, None], log_terms, fallback[:, None, :])
    m_max = xp.max(masked_terms, axis=1)
    finite_m = xp.isfinite(m_max)
    safe_m = xp.where(finite_m, m_max, 0.0)
    active = pos[:, :, None] & finite_m[:, None, :] & xp.isfinite(log_terms)
    scaled = xp.where(
        active,
        xp.exp(xp.where(active, log_terms - safe_m[:, None, :], 0.0)),
        0.0,
    )
    s_hi, s_lo, fold_ok = _compensated_fold_pair_checked(xp.moveaxis(scaled, 1, 0), xp=xp)
    d_hi, d_lo = _safe_two_word_add(s_hi, s_lo, xp.asarray(-1.0, dtype=xp.float64), xp=xp)
    safe_delta = xp.where(finite_m, _mod_barrier(d_hi + d_lo, xp), 0.0)
    out = xp.where(finite_m, safe_m + xp.log1p(safe_delta), m_max)
    if return_valid:
        return out, xp.where(finite_m, fold_ok, True)
    return out


def evaluate_collective_teams(
    c,
    log_c,
    p,
    *,
    xp=jnp,
    external_signals=None,
    pos_a=None,
    nonneg_a=None,
    node_mask=None,
    conc_underflow_mask=None,
):
    """Evaluate all declared ``collective_team_activity`` ensembles on concentrations ``c`` and
    ``log_c`` [rows, node].

    Returns ``(log_ch_a, log_ch_1ma, log_wt, team_valid)`` where:
    - ``log_ch_a`` [N_team + N_ens, node]: overflow/underflow-safe ``ln(a_c)`` per team channel
      followed by each ensemble's abundance-weighted mean ``ln(mean_a)``;
    - ``log_ch_1ma`` [N_team + N_ens, node]: cancellation-free ``ln(1 - a_c)`` & ``ln(1 - mean_a)``;
    - ``log_wt`` [N_wt, node]: custom non-negative weighted team combinations ``ln(sum w_t a_t)``;
    - ``team_valid``: scalar bool, True iff runtime external signals, referenced species inputs
      (non-negative finite, non-0/0 ratios, strictly positive proton sensors), team logits, and
      4-limb (~212-bit) precision-loss bounds linearly propagated through
      ``site_logit / total_scale``, ``mixture``, and ``team_gain`` into dimensionless logit ``z``
      space are all valid on ``node_mask``: accumulated 4-limb truncation error
      ``z_drop_acc <= COMPENSATED_FOLD_PRECISION_TOL``, final collapse bound
      ``z_drop <= COMPENSATED_FOLD_PRECISION_TOL * max(|z_hi|, 1.0)``, and sensor-product plus
      non-power-of-two scalar mul/div rounding bound
      ``z_scale_err <= COMPENSATED_FOLD_PRECISION_TOL * max(|z_hi| / 100.0, 1.0)``.
    """
    n_teams = p.reaction_mod_team_params.shape[0]
    n_nodes = c.shape[1]
    if n_teams == 0:
        empty = xp.zeros((0, n_nodes), dtype=xp.float64)
        _, ext_valid = _resolve_external_signals(external_signals, p, n_nodes, xp=xp)
        return empty, empty, empty, ext_valid

    u0 = xp.uint64(0)
    u_min = xp.uint64(_F64_NORMAL_MIN_BITS)
    bits_c = _float64_raw_bits(c, xp=xp)
    if pos_a is None or nonneg_a is None:
        fin_c = (bits_c & xp.uint64(_F64_MAG_MASK)) < xp.uint64(_F64_INF_BITS)
        safe_fin_c = xp.where(fin_c, c, 0.0)
        if pos_a is None:
            pos_a = fin_c & (safe_fin_c > 0.0)
        if nonneg_a is None:
            c_neg_bits = (bits_c > xp.uint64(0x8000000000000000)) & (
                bits_c < xp.uint64(0xFFF0000000000000)
            )
            nonneg_a = fin_c & ~c_neg_bits
    if node_mask is None:
        node_mask = xp.ones(n_nodes, dtype=bool)
    c_sub_bits = (bits_c != u0) & (bits_c < u_min)
    if conc_underflow_mask is None:
        conc_underflow = c_sub_bits
    else:
        conc_underflow = conc_underflow_mask | c_sub_bits
    c_safe = xp.where(pos_a, c, 0.0)
    amt_ok = xp.asarray(True)
    fold_ok = xp.asarray(True)

    w_tw = p.reaction_mod_team_weight_species.shape[1]
    if w_tw > 0:
        w_sp = p.reaction_mod_team_weight_species
        w_valid = p.reaction_mod_team_weight_valid[:, :, None]
        w_val = p.reaction_mod_team_weight_val[:, :, None]
        amt_ok = amt_ok & xp.all(
            xp.where(w_valid & node_mask[None, None, :], nonneg_a[w_sp, :], True)
        )
        w_active = w_valid & (_float64_mag_bits(w_val, xp=xp) != u0)
        c_sp = c_safe[w_sp, :]
        w_terms = xp.where(w_active, w_val * xp.where(w_active, c_sp, 0.0), 0.0)
        w_prod_err_terms = _exact_prod_err(w_val, c_sp, w_terms, w_valid, xp=xp)
        w_prod_err_terms = xp.where(
            w_active & conc_underflow[w_sp, :], xp.inf, w_prod_err_terms
        )
        w_prod_err = _nonneg_fold_upper(xp.moveaxis(w_prod_err_terms, 1, 0), xp=xp)
        w_quad = _compensated_fold_quad4(xp.moveaxis(w_terms, 1, 0), xp=xp)
        fold_ok = fold_ok & xp.all(
            xp.where(
                node_mask[None, :],
                _quad_all_finite(w_quad, xp=xp) & xp.isfinite(w_prod_err),
                True,
            )
        )
    else:
        z_init = xp.zeros((n_teams, n_nodes), dtype=xp.float64)
        w_quad = (z_init, z_init, z_init, z_init, z_init)
        w_prod_err = z_init

    params = p.reaction_mod_team_params
    rest_logit = params[:, 0:1]
    site_logit = params[:, 1:2]
    setpoint = params[:, 2:3]
    total_scale = params[:, 3:4]
    team_gain = params[:, 4:5]
    mag_sl = _float64_mag_bits(site_logit, xp=xp)
    mag_ts = _float64_mag_bits(total_scale, xp=xp)
    mag_tg = _float64_mag_bits(team_gain, xp=xp)
    sl_nz = mag_sl != u0
    sl_sub = sl_nz & (mag_sl < u_min)
    ts_sub = sl_nz & (mag_ts != u0) & (mag_ts < u_min)
    tg_nz = mag_tg != u0
    tg_sub = tg_nz & (mag_tg < u_min)
    scale_2d = _mod_barrier(xp.broadcast_to(total_scale, w_quad[0].shape), xp)
    q_quad, q_scale_err = _quad_div(w_quad, scale_2d, sl_nz, xp=xp, scale_err=w_prod_err)
    d_quad = _quad_add(q_quad, xp.where(sl_nz, -setpoint, 0.0), xp=xp)
    rs_quad, rs_scale_err = _quad_scale(d_quad, site_logit, sl_nz, xp=xp, scale_err=q_scale_err)
    fold_ok = fold_ok & xp.all(
        xp.where(
            node_mask[None, :],
            ~sl_sub
            & ~ts_sub
            & ~tg_sub
            & _quad_all_finite(q_quad, xp=xp)
            & _quad_all_finite(d_quad, xp=xp)
            & _quad_all_finite(rs_quad, xp=xp)
            & xp.isfinite(q_scale_err)
            & xp.isfinite(rs_scale_err),
            True,
        )
    )

    n_shift = p.reaction_mod_team_shift_kind.shape[0]
    ext_vals, ext_valid = _resolve_external_signals(external_signals, p, n_nodes, xp=xp)
    if n_shift > 0:
        sh_kind = p.reaction_mod_team_shift_kind[:, None]
        sh_p = p.reaction_mod_team_shift_params
        gain = sh_p[:, 0:1]
        ref = sh_p[:, 1:2]
        scale = sh_p[:, 2:3]
        has_sensor = sh_p[:, 3:4] > 0.5
        thermal_mV = sh_p[:, 4:5]
        ref_h_mM = sh_p[:, 5:6]
        sp0 = p.reaction_mod_team_shift_sp[:, 0]
        sp1 = p.reaction_mod_team_shift_sp[:, 1]
        sp2 = p.reaction_mod_team_shift_sp[:, 2]
        if ext_vals.shape[0] > 0:
            safe_ext_idx = xp.maximum(p.reaction_mod_team_shift_ext, 0)
            u_ext_raw = xp.where(
                (p.reaction_mod_team_shift_ext >= 0)[:, None], ext_vals[safe_ext_idx, :], 0.0
            )
            u_ext = xp.where(xp.isfinite(u_ext_raw), u_ext_raw, 0.0)
        else:
            u_ext = xp.zeros((n_shift, n_nodes), dtype=xp.float64)
        sh_scale_2d = _mod_barrier(xp.broadcast_to(scale, (n_shift, n_nodes)), xp)
        # 1: linear_fraction (exact c == 0 limit; fail closed on negative/non-finite).
        is_sh1 = sh_kind == 1
        sh1_ok = xp.all(xp.where(is_sh1 & node_mask[None, :], nonneg_a[sp0, :], True))
        val1 = xp.where(
            is_sh1,
            gain * (_mod_barrier(xp.where(is_sh1, c_safe[sp0, :], 0.0) / sh_scale_2d, xp) - ref),
            0.0,
        )
        # 2: ratio (exact 0/c = 0 and c/0 = 1 limits; fail closed on 0/0 or negative/non-finite).
        is_sh2 = sh_kind == 2
        pos_num = pos_a[sp0, :]
        pos_den = pos_a[sp1, :]
        nn_num = nonneg_a[sp0, :]
        nn_den = nonneg_a[sp1, :]
        sh2_ok = xp.all(
            xp.where(is_sh2 & node_mask[None, :], nn_num & nn_den & (pos_num | pos_den), True)
        )
        both_pos = is_sh2 & pos_num & pos_den
        dlog = xp.where(both_pos, log_c[sp0, :] - log_c[sp1, :], 0.0)
        frac2_pos = xp.exp(-xp.logaddexp(0.0, -dlog))
        frac2 = xp.where(both_pos, frac2_pos, xp.where(pos_num & ~pos_den, 1.0, 0.0))
        val2 = xp.where(is_sh2, gain * (frac2 - ref), 0.0)
        # 3 & 4: pmf_logistic & pmf_tanh (optional log-ratio proton sensor requires c > 0).
        is_sh34 = (sh_kind == 3) | (sh_kind == 4)
        use_sensor = is_sh34 & has_sensor
        sensor_pos = pos_a[sp0, :] & pos_a[sp1, :] & pos_a[sp2, :]
        sh_sensor_ok = xp.all(xp.where(use_sensor & node_mask[None, :], sensor_pos, True))
        safe_sensor = use_sensor & sensor_pos
        sensor_delta = xp.where(
            safe_sensor,
            thermal_mV
            * (
                xp.where(safe_sensor, log_c[sp0, :], 0.0)
                - xp.where(safe_sensor, log_c[sp1, :], 0.0)
                + xp.log(xp.where(use_sensor, ref_h_mM, 1.0))
                - xp.where(safe_sensor, log_c[sp2, :], 0.0)
            ),
            0.0,
        )
        pmf_arg = xp.where(is_sh34, (u_ext + sensor_delta - ref) / sh_scale_2d, 0.0)
        val3 = gain * (xp.exp(-xp.logaddexp(0.0, -pmf_arg)) - 0.5)
        val4 = gain * xp.tanh(pmf_arg)
        # 5: external_signal
        val5 = gain * (u_ext - ref)
        amt_ok = amt_ok & sh1_ok & sh2_ok & sh_sensor_ok
        shift_val = xp.where(
            is_sh1,
            val1,
            xp.where(
                is_sh2,
                val2,
                xp.where(sh_kind == 3, val3, xp.where(sh_kind == 4, val4, val5)),
            ),
        )
        target = p.reaction_mod_team_shift_target
        stage = p.reaction_mod_team_shift_stage[None, :]
        local_mask = (target & (stage == 0))[:, :, None]
        shared_mask = (target & (stage == 1))[:, :, None]
        logit_mask = (target & (stage == 2))[:, :, None]
        stage_terms = xp.stack(
            (
                xp.where(local_mask, shift_val[None, :, :], 0.0),
                xp.where(shared_mask, shift_val[None, :, :], 0.0),
                xp.where(logit_mask, shift_val[None, :, :], 0.0),
            ),
            axis=0,
        )
        st_quad = _compensated_fold_quad4(xp.moveaxis(stage_terms, 2, 0), xp=xp)
        fold_ok = fold_ok & xp.all(
            xp.where(node_mask[None, None, :], _quad_all_finite(st_quad, xp=xp), True)
        )
        local_quad = tuple(arr[0] for arr in st_quad)
        shared_quad = tuple(arr[1] for arr in st_quad)
        logit_quad = tuple(arr[2] for arr in st_quad)
        rs_quad = _quad_add_quad(rs_quad, local_quad, xp=xp)
    else:
        zeros = xp.zeros((n_teams, n_nodes), dtype=xp.float64)
        shared_quad = (zeros, zeros, zeros, zeros, zeros)
        logit_quad = (zeros, zeros, zeros, zeros, zeros)

    fold_ok = fold_ok & xp.all(xp.where(node_mask[None, :], _quad_all_finite(rs_quad, xp=xp), True))
    raw_shift = _mod_barrier(rs_quad[0] + rs_quad[1], xp)
    mix = p.reaction_mod_team_mixture[:, :, None]
    mag_mix = _float64_mag_bits(mix, xp=xp)
    mix_nz = mag_mix != u0
    mix_sub = xp.any(mix_nz & (mag_mix < u_min), axis=1)
    fold_ok = fold_ok & xp.all(xp.where(node_mask[None, :], ~mix_sub, True))
    if n_teams == 1:
        coupled_quad, coupled_scale_err = _quad_scale(
            rs_quad, mix[:, 0, :], mix_nz[:, 0, :], xp=xp, scale_err=rs_scale_err
        )
    else:
        rs_b = tuple(arr[None, :, :] for arr in rs_quad)
        (m0_terms, m1_terms, m2_terms, m3_terms, md_terms), ms_terms = _quad_scale(
            rs_b, mix, mix_nz, xp=xp, scale_err=rs_scale_err[None, :, :]
        )
        mix_stacked = xp.stack((m0_terms, m1_terms, m2_terms, m3_terms, md_terms, ms_terms), axis=0)
        mf_quad = _compensated_fold_quad4(xp.moveaxis(mix_stacked, 2, 0), xp=xp)
        fold_ok = fold_ok & xp.all(
            xp.where(node_mask[None, None, :], _quad_all_finite(mf_quad, xp=xp), True)
        )
        c0_q = tuple(arr[0] for arr in mf_quad)
        c1_q = tuple(arr[1] for arr in mf_quad)
        c2_q = tuple(arr[2] for arr in mf_quad)
        c3_q = tuple(arr[3] for arr in mf_quad)
        md0, md1, md2, md3, md_drop = (arr[4] for arr in mf_quad)
        prop_rs_drop = _safe_nonneg_add_upper(md0, xp.maximum(md1, 0.0), xp=xp)
        prop_rs_drop = _safe_nonneg_add_upper(prop_rs_drop, xp.maximum(md2, 0.0), xp=xp)
        prop_rs_drop = _safe_nonneg_add_upper(prop_rs_drop, xp.maximum(md3, 0.0), xp=xp)
        prop_rs_drop = _safe_nonneg_add_upper(prop_rs_drop, md_drop, xp=xp)
        ms0, ms1, ms2, ms3, ms_drop = (arr[5] for arr in mf_quad)
        coupled_scale_err = _safe_nonneg_add_upper(ms0, xp.maximum(ms1, 0.0), xp=xp)
        coupled_scale_err = _safe_nonneg_add_upper(coupled_scale_err, xp.maximum(ms2, 0.0), xp=xp)
        coupled_scale_err = _safe_nonneg_add_upper(coupled_scale_err, xp.maximum(ms3, 0.0), xp=xp)
        coupled_scale_err = _safe_nonneg_add_upper(coupled_scale_err, ms_drop, xp=xp)
        coupled_drop = _safe_nonneg_add_upper(c0_q[4], c1_q[4], xp=xp)
        coupled_drop = _safe_nonneg_add_upper(coupled_drop, c2_q[4], xp=xp)
        coupled_drop = _safe_nonneg_add_upper(coupled_drop, c3_q[4], xp=xp)
        coupled_drop = _safe_nonneg_add_upper(coupled_drop, prop_rs_drop, xp=xp)
        c_tail = xp.stack((*c1_q[:4], *c2_q[:4], *c3_q[:4]), axis=0)
        coupled_quad = _quad_fold_terms((*c0_q[:4], coupled_drop), c_tail, xp=xp)
    if n_shift > 0:
        pre_quad = _quad_add_quad(coupled_quad, shared_quad, xp=xp)
    else:
        pre_quad = coupled_quad
    st_quad, z_scale_err = _quad_scale(
        pre_quad, team_gain, tg_nz, xp=xp, scale_err=coupled_scale_err
    )
    z_quad = _quad_add(st_quad, rest_logit, xp=xp)
    if n_shift > 0:
        z_quad = _quad_add_quad(z_quad, logit_quad, xp=xp)
    z_hi, z_lo, z_drop = _collapse_quad_to_pair(z_quad, xp=xp)
    z_drop_acc = z_quad[4]
    z_quad_fin = (
        _quad_all_finite(coupled_quad, xp=xp)
        & _quad_all_finite(pre_quad, xp=xp)
        & _quad_all_finite(st_quad, xp=xp)
        & _quad_all_finite(z_quad, xp=xp)
        & xp.isfinite(z_hi)
        & xp.isfinite(z_lo)
        & xp.isfinite(z_drop)
        & xp.isfinite(coupled_scale_err)
        & xp.isfinite(z_scale_err)
    )
    z_hi_abs = xp.where(z_quad_fin, xp.abs(z_hi), 0.0)
    z_acc_ok = xp.where(z_quad_fin, z_drop_acc, 0.0) <= COMPENSATED_FOLD_PRECISION_TOL
    z_col_ok = xp.where(z_quad_fin, z_drop, 0.0) <= (
        COMPENSATED_FOLD_PRECISION_TOL * xp.maximum(z_hi_abs, 1.0)
    )
    z_scale_ok = xp.where(z_quad_fin, z_scale_err, 0.0) <= (
        COMPENSATED_FOLD_PRECISION_TOL * xp.maximum(z_hi_abs / 100.0, 1.0)
    )
    z_drop_ok = xp.all(
        xp.where(node_mask[None, :], z_quad_fin & z_acc_ok & z_col_ok & z_scale_ok, True)
    )
    fold_ok = fold_ok & z_drop_ok
    z = _mod_barrier(z_hi + z_lo, xp)
    z_finite = xp.all(xp.where(node_mask[None, :], xp.isfinite(z) & xp.isfinite(raw_shift), True))
    log_a = -xp.logaddexp(0.0, -z)
    log_1ma = -xp.logaddexp(0.0, z)
    ens_abund = p.reaction_mod_team_ens_abund
    log_mean_a, mean_a_ok = _weighted_log_activity(ens_abund, log_a, xp=xp, return_valid=True)
    log_mean_1ma, mean_1ma_ok = _weighted_log_activity(ens_abund, log_1ma, xp=xp, return_valid=True)
    fold_ok = fold_ok & xp.all(xp.where(node_mask[None, :], mean_a_ok & mean_1ma_ok, True))
    log_ch_a = xp.concatenate((log_a, log_mean_a), axis=0)
    log_ch_1ma = xp.concatenate((log_1ma, log_mean_1ma), axis=0)

    n_wt = p.reaction_mod_team_custom_weights.shape[0]
    if n_wt > 0:
        log_wt, wt_ok = _weighted_log_activity(
            p.reaction_mod_team_custom_weights, log_a, xp=xp, return_valid=True
        )
        fold_ok = fold_ok & xp.all(xp.where(node_mask[None, :], wt_ok, True))
    else:
        log_wt = xp.zeros((0, n_nodes), dtype=xp.float64)
    team_valid = ext_valid & amt_ok & z_finite & fold_ok
    return log_ch_a, log_ch_1ma, log_wt, team_valid


def evaluate_constitutive_modifiers(
    amounts, net, p, *, xp=jnp, motor_cw=None, external_signals=None
):
    """Evaluate all six thermodynamically neutral constitutive kinetic modifiers on ``amounts``
    [rows, node] for ``ExtendedLocalSpeciesReactions``.

    Returns ``(route_log_mod, route_mod_active, mod_valid)``:
    - ``route_log_mod`` [route]: composed sum of ``ln(m_k)`` across all modifiers attached to each
      route (``0.0`` where no modifiers attach or where a discrete gate or zero binding factor is
      zero);
    - ``route_mod_active`` [route] bool: True iff every attached modifier is strictly positive;
    - ``mod_valid`` scalar bool: True iff all runtime inputs (binary shaft states, finite external
      signals, non-negative finite referenced amounts, valid ratios/sensors) and all active
      modifier log-factors are finite.
    """
    n_routes = net.node.shape[0]
    if not _has_constitutive_modifiers(p):
        _constitutive_modifier_kwargs(p, motor_cw, external_signals)
        return (
            xp.zeros(n_routes, dtype=xp.float64),
            xp.ones(n_routes, dtype=bool),
            xp.asarray(True),
        )
    n_teams = p.reaction_mod_team_params.shape[0]
    fin_v = xp.isfinite(net.volume)
    vol_ok = fin_v & (xp.where(fin_v, net.volume, 0.0) > 0.0)
    safe_vol_node = xp.where(vol_ok, net.volume, 1.0)
    if n_teams > 0:
        u0_m = xp.uint64(0)
        u_min_m = xp.uint64(_F64_NORMAL_MIN_BITS)
        u_inf_m = xp.uint64(_F64_INF_BITS)
        bits_amt = _float64_raw_bits(amounts, xp=xp)
        fin_a = (bits_amt & xp.uint64(_F64_MAG_MASK)) < u_inf_m
        safe_fin_a = xp.where(fin_a, amounts, 0.0)
        pos_a = fin_a & (safe_fin_a > 0.0)
        amt_neg_bits = (bits_amt > xp.uint64(0x8000000000000000)) & (
            bits_amt < xp.uint64(0xFFF0000000000000)
        )
        nonneg_a = fin_a & ~amt_neg_bits
    else:
        fin_a = xp.isfinite(amounts)
        safe_fin_a = xp.where(fin_a, amounts, 0.0)
        pos_a = fin_a & (safe_fin_a > 0.0)
        nonneg_a = fin_a & (safe_fin_a >= 0.0)
    safe_pos_a = xp.where(pos_a, amounts, 1.0)
    vol_2d = _mod_barrier(xp.broadcast_to(safe_vol_node[None, :], amounts.shape), xp)
    c = _mod_barrier(xp.where(pos_a, amounts, 0.0) / vol_2d, xp)
    if n_teams > 0:
        # Detect DAZ/FTZ-immune concentration underflow: positive finite amount (normal or
        # subnormal) whose concentration c = amounts / vol is subnormal/flushed-to-zero or rounded
        # up from strictly subnormal < 2^-1022 to 2^-1022.
        amt_pos_bits = (bits_amt != u0_m) & (bits_amt < u_inf_m)
        mag_c_m = _float64_mag_bits(c, xp=xp)
        c_roundup_sub = (
            amt_pos_bits
            & vol_ok[None, :]
            & (mag_c_m == u_min_m)
            & (vol_2d > 1.0)
            & (xp.where(amt_pos_bits, amounts, 0.0) < (vol_2d * _F64_NORMAL_MIN))
        )
        conc_underflow_m = amt_pos_bits & (
            (bits_amt < u_min_m) | (mag_c_m < u_min_m) | c_roundup_sub
        )
    else:
        conc_underflow_m = None
    log_c = xp.log(safe_pos_a) - xp.log(safe_vol_node)[None, :]
    n_nodes = c.shape[1]

    kind = p.reaction_mod_kind
    int0 = p.reaction_mod_int0
    int1 = p.reaction_mod_int1
    f0 = p.reaction_mod_float0
    f1 = p.reaction_mod_float1
    mod_node = net.node[p.reaction_mod_route]
    active_node = net.mask
    mod_node_active = active_node[mod_node]
    vol_valid = xp.all(xp.where(mod_node_active, vol_ok[mod_node], True))
    n_mod = kind.shape[0]

    mod_log = xp.zeros(n_mod, dtype=xp.float64)
    mod_zero = xp.zeros(n_mod, dtype=bool)

    # 1 & 3: collective_team_activity and rational_activity_factor.
    if n_teams > 0:
        team_node_mask = (
            _node_sum(
                (((kind == 1) | (kind == 3)) & mod_node_active).astype(xp.float64),
                mod_node,
                n_nodes,
                xp=xp,
            )
            > 0.0
        )
    else:
        team_node_mask = active_node
    log_ch_a, log_ch_1ma, log_wt, team_valid = evaluate_collective_teams(
        c,
        log_c,
        p,
        xp=xp,
        external_signals=external_signals,
        pos_a=pos_a,
        nonneg_a=nonneg_a,
        node_mask=team_node_mask,
        conc_underflow_mask=conc_underflow_m,
    )
    if n_teams > 0:
        is_ct = kind == 1
        is_ct_ch = is_ct & (int1 != 2)
        safe_ct_ch = xp.where(is_ct_ch, int0, 0)
        ct_log = xp.where(
            int1 == 0, log_ch_a[safe_ct_ch, mod_node], log_ch_1ma[safe_ct_ch, mod_node]
        )
        if log_wt.shape[0] > 0:
            is_ct_wt = is_ct & (int1 == 2)
            safe_wt = xp.where(is_ct_wt, int0, 0)
            ct_log = xp.where(is_ct_wt, log_wt[safe_wt, mod_node], ct_log)
        mod_log = xp.where(is_ct, ct_log, mod_log)

        is_ra = kind == 3
        safe_ra_ch = xp.where(is_ra, int0, 0)
        ra_log_src = xp.where(
            is_ra,
            xp.where(
                int1 == 0,
                log_ch_a[safe_ra_ch, mod_node],
                log_ch_1ma[safe_ra_ch, mod_node],
            ),
            0.0,
        )
        ra_a = xp.where(is_ra, xp.exp(ra_log_src), 0.0)
        safe_ra_f0 = xp.where(is_ra, f0, 1.0)
        safe_ra_f1 = xp.where(is_ra, f1, 0.0)
        ra_log = xp.log(safe_ra_f0 + safe_ra_f1) - xp.log(safe_ra_f0 + ra_a)
        mod_log = xp.where(is_ra, ra_log, mod_log)

    # 2: workload_competition (overflow-safe shifted log-sum-exp denominator; exact c == 0 limit).
    wc_ok = xp.asarray(True)
    n_wc = p.reaction_mod_wc_params.shape[0]
    if n_wc > 0:
        budget = p.reaction_mod_wc_params[:, 0:1]
        half = p.reaction_mod_wc_params[:, 1:2]
        log_half = xp.log(half)
        demand = p.reaction_mod_wc_demand
        pos_d = demand > 0.0
        safe_d = xp.where(pos_d, demand, 1.0)
        wc_sp = p.reaction_mod_wc_species
        wc_has_cof = p.reaction_mod_wc_has_cofactor[:, :, None]
        wc_cof = p.reaction_mod_wc_cofactor
        wc_sp_pos = pos_a[wc_sp, :]
        wc_sp_nn = nonneg_a[wc_sp, :]
        wc_cof_pos = (~wc_has_cof) | pos_a[wc_cof, :]
        wc_cof_nn = (~wc_has_cof) | nonneg_a[wc_cof, :]
        pos_t = pos_d[:, :, None] & wc_sp_pos & wc_cof_pos
        wc_nn_2d = xp.all(xp.where(pos_d[:, :, None], wc_sp_nn & wc_cof_nn, True), axis=1)
        log_c_sp = xp.where(pos_t, log_c[wc_sp, :], 0.0)
        log_c_cof = xp.where(pos_t & wc_has_cof, log_c[wc_cof, :], 0.0)
        log_t = xp.log(safe_d)[:, :, None] + log_c_sp + log_c_cof
        m_terms = xp.where(pos_t, log_t, log_half[:, :, None])
        m_max = xp.maximum(log_half, xp.max(m_terms, axis=1))
        exp_half = xp.exp(log_half - m_max)
        exp_terms = xp.where(
            pos_t,
            xp.exp(xp.where(pos_t, log_t - m_max[:, None, :], 0.0)),
            0.0,
        )
        denom_hi, denom_lo, denom_ok = _compensated_fold_pair_checked(
            xp.moveaxis(exp_terms, 1, 0), xp=xp
        )
        denom_hi, denom_lo = _safe_two_word_add(denom_hi, denom_lo, exp_half, xp=xp)
        dd_hi, dd_lo = _safe_two_word_add(
            denom_hi, denom_lo, xp.asarray(-1.0, dtype=xp.float64), xp=xp
        )
        safe_dd = xp.where(xp.isfinite(m_max), _mod_barrier(dd_hi + dd_lo, xp), 0.0)
        log_wc = xp.log(budget) - (m_max + xp.log1p(safe_dd))
        is_wc = kind == 2
        safe_wc = xp.where(is_wc, int0, 0)
        mod_log = xp.where(is_wc, log_wc[safe_wc, mod_node], mod_log)
        wc_ok = xp.all(
            xp.where(
                is_wc & mod_node_active,
                wc_nn_2d[safe_wc, mod_node] & denom_ok[safe_wc, mod_node],
                True,
            )
        )

    # 4: power_binding (exact integer exponent m >= 1 in log space; exact c == 0 zero-gate).
    is_pb = kind == 4
    safe_pb_sp = xp.where(is_pb, int0, 0)
    pb_pos = pos_a[safe_pb_sp, mod_node]
    pb_nn = nonneg_a[safe_pb_sp, mod_node]
    pb_zero = is_pb & pb_nn & ~pb_pos
    safe_pb_f0 = xp.where(is_pb, f0, 1.0)
    safe_pb_log_c = xp.where(is_pb & pb_pos, log_c[safe_pb_sp, mod_node], 0.0)
    pb_exp = xp.where(is_pb, int1.astype(xp.float64), 0.0)
    pb_log = pb_exp * (safe_pb_log_c - xp.log(safe_pb_f0))
    pb_finite = (~pb_pos) | (xp.isfinite(pb_log) & (pb_log <= LOG_EXP_MAX))
    pb_ok = xp.all(xp.where(is_pb & mod_node_active, pb_nn & pb_finite, True))
    mod_log = xp.where(is_pb & pb_pos, pb_log, mod_log)
    mod_zero = mod_zero | pb_zero

    # 5: discrete_motor_gate (binary CW/CCW state; supports exact 0.0 gate without log(0)).
    cw_2d, cw_valid = _resolve_motor_cw(motor_cw, p, n_nodes, xp=xp)
    if cw_2d.shape[0] > 0:
        is_mg = kind == 5
        safe_sh = xp.where(is_mg, int0, 0)
        is_cw = cw_2d[safe_sh, mod_node] != 0.0
        gate_val = xp.where(
            int1 == 0,
            xp.where(is_cw, f0, 1.0),
            xp.where(
                int1 == 1,
                xp.where(is_cw, f1, 0.0),
                xp.where(is_cw, 1.0 - f1, 1.0),
            ),
        )
        mg_zero = is_mg & (gate_val == 0.0)
        mg_log = xp.log(xp.where(is_mg & ~mg_zero, gate_val, 1.0))
        mod_log = xp.where(is_mg, mg_log, mod_log)
        mod_zero = mod_zero | mg_zero

    # 6: precursor_renewal (overflow/underflow-safe product of (P_i / (c_i + K_i))^n_i;
    # exact finite limit (P_i / K_i)^n_i at c_i == 0).
    pr_ok = xp.asarray(True)
    n_pr = p.reaction_mod_pr_species.shape[0]
    if n_pr > 0:
        valid_pr = p.reaction_mod_pr_valid[:, :, None]
        pr_sp = p.reaction_mod_pr_species
        pr_pos = pos_a[pr_sp, :]
        pr_nn = nonneg_a[pr_sp, :]
        pr_nn_2d = xp.all(xp.where(valid_pr, pr_nn, True), axis=1)
        log_p_i = xp.log(p.reaction_mod_pr_scale_mM)[:, :, None]
        log_k_i = xp.log(p.reaction_mod_pr_half_mM)[:, :, None]
        pr_use_pos = valid_pr & pr_pos
        safe_log_c_i = xp.where(pr_use_pos, log_c[pr_sp, :], 0.0)
        log_denom_i = xp.where(pr_use_pos, xp.logaddexp(safe_log_c_i, log_k_i), log_k_i)
        n_i = p.reaction_mod_pr_exponent[:, :, None]
        pr_terms = xp.where(valid_pr, n_i * (log_p_i - log_denom_i), 0.0)
        pr_hi, pr_lo, pr_fold_ok = _compensated_fold_pair_checked(
            xp.moveaxis(pr_terms, 1, 0),
            xp=xp,
            abs_tol=COMPENSATED_FOLD_PRECISION_TOL,
            rel_tol=0.0,
        )
        log_pr = pr_hi if pr_terms.shape[1] <= 1 else _mod_barrier(pr_hi + pr_lo, xp)
        is_pr = kind == 6
        safe_pr = xp.where(is_pr, int0, 0)
        mod_log = xp.where(is_pr, log_pr[safe_pr, mod_node], mod_log)
        pr_ok = xp.all(
            xp.where(
                is_pr & mod_node_active,
                pr_nn_2d[safe_pr, mod_node] & pr_fold_ok[safe_pr, mod_node],
                True,
            )
        )

    # Compose multiple modifiers per route via 4-limb FMA-immune Knuth TwoSum compensated fold.
    pad_log = xp.concatenate((mod_log, xp.zeros((1,), dtype=xp.float64)), axis=0)
    pad_zero = xp.concatenate((mod_zero, xp.zeros((1,), dtype=bool)), axis=0)
    slots = p.reaction_mod_route_slot
    gathered_log = pad_log[slots]
    gathered_zero = pad_zero[slots]
    route_mod_active = ~xp.any(gathered_zero, axis=1)
    rm_hi, rm_lo, rm_fold_ok = _compensated_fold_pair_checked(
        xp.moveaxis(gathered_log, 1, 0),
        xp=xp,
        abs_tol=COMPENSATED_FOLD_PRECISION_TOL,
        rel_tol=0.0,
    )
    route_log_mod = xp.where(
        route_mod_active,
        rm_hi if gathered_log.shape[1] <= 1 else _mod_barrier(rm_hi + rm_lo, xp),
        0.0,
    )
    mod_finite = xp.all(
        xp.where(
            mod_node_active & ~mod_zero,
            xp.isfinite(mod_log) & (mod_log <= LOG_EXP_MAX),
            True,
        )
    )
    route_mod_finite = xp.all(
        xp.where(
            route_mod_active & active_node[net.node],
            xp.isfinite(route_log_mod) & (route_log_mod <= LOG_EXP_MAX) & rm_fold_ok,
            True,
        )
    )
    mod_valid = (
        vol_valid
        & team_valid
        & wc_ok
        & pb_ok
        & cw_valid
        & pr_ok
        & mod_finite
        & route_mod_finite
    )
    return route_log_mod, route_mod_active, mod_valid


def _extended_route_rates(
    amounts,
    net,
    p,
    *,
    xp,
    include_consumption=True,
    motor_cw=None,
    external_signals=None,
    return_mod_valid=False,
):
    """Evaluate FR-89 extended route rates and unidirectional (forward, reverse) fluxes in log
    space (using log(c) - log(K) and logaddexp(0, log(c) - log(K)) with zero c/K divisions)."""
    node_col = net.node[:, None]
    if _has_collective_teams(p):
        safe_amounts = xp.where(_is_pos_finite_f64(amounts, xp=xp), amounts, 1.0)
        log_n = _log_pos_subnormal_safe(safe_amounts, xp=xp)
    else:
        safe_amounts = xp.where((amounts > 0.0) & xp.isfinite(amounts), amounts, 1.0)
        log_n = xp.log(safe_amounts)
    safe_vol = xp.where(
        (net.route_volume > 0.0) & xp.isfinite(net.route_volume), net.route_volume, 1.0
    )
    log_vol = xp.log(safe_vol)
    log_c0 = xp.log(p.reaction_standard_concentration_mM)
    entry_log_c = log_n[net.entry_row, node_col] - log_vol[:, None]
    entry_log_a = entry_log_c - log_c0

    # Ideal passive branch (masked to passive_ideal so non-ideal routes cannot overflow exp;
    # log-space fallback on scale underflow/overflow or |log| > 700, smooth expm1 for JAX AD).
    ideal_log_a = xp.where(net.passive_ideal[:, None], entry_log_a, 0.0)
    ideal_dmu = xp.where(net.passive_ideal, net.delta_mu_RT, 0.0)
    ideal_scale = xp.where(net.passive_ideal, net.passive_scale, 0.0)
    ideal_fwd_log = xp.where(
        net.passive_ideal,
        species_sum(xp.moveaxis(net.entry_alpha * ideal_log_a, 1, 0), xp=xp),
        0.0,
    )
    ideal_rev_log = xp.where(
        net.passive_ideal,
        species_sum(xp.moveaxis(net.entry_beta * ideal_log_a, 1, 0), xp=xp) + ideal_dmu,
        0.0,
    )
    ideal_active = net.passive_ideal & net.on & (p.reaction_rate_constant > 0.0)
    safe_mult_id = xp.where(ideal_active, net.multiplier, 1.0)
    safe_rate_id = xp.where(ideal_active, p.reaction_rate_constant, 1.0)
    log_ideal_scale = xp.where(
        ideal_active, xp.log(safe_mult_id) + log_vol + log_c0 + xp.log(safe_rate_id), 0.0
    )
    ideal_rate, ideal_affinity, ideal_forward, ideal_reverse = _passive_ideal_flux(
        ideal_fwd_log,
        ideal_rev_log,
        ideal_scale,
        log_ideal_scale,
        ideal_active,
        xp=xp,
        signed_zero_idle=False,
    )

    # Allosteric Hill / basal-Hill factors in log space.
    kind, slots = p.reaction_factor_kind, p.reaction_factor_slots
    route = slots // max(kind.shape[1], 1)
    factor_species = p.reaction_factor_species.reshape(-1)[slots]
    x_fac = log_n[factor_species, net.node[route]] - log_vol[route]
    z = p.reaction_factor_coefficient.reshape(-1)[slots] * (
        x_fac - xp.log(p.reaction_factor_half_saturation_mM.reshape(-1)[slots])
    )
    sign = xp.where(kind.reshape(-1)[slots] == 1, -1.0, 1.0)
    log_f0 = -xp.logaddexp(0.0, sign * z)
    basal = p.reaction_factor_basal.reshape(-1)[slots]
    has_basal = basal > 0.0
    safe_basal = xp.where(has_basal, basal, 0.5)
    log_f_slot = xp.where(
        has_basal,
        xp.logaddexp(xp.log(safe_basal), xp.log1p(-safe_basal) + log_f0),
        log_f0,
    )
    log_f = _placed(log_f_slot, slots, kind.shape, xp=xp)
    log_phi_all = entity_sum(log_f, axis=1, xp=xp)

    # FR-89 passive saturable detailed-balance branch (log-space ratios;
    # common_modular / independent).
    is_ps = net.passive_saturable
    has_mods = _has_constitutive_modifiers(p)
    if has_mods:
        route_log_mod, route_mod_active, mod_valid = evaluate_constitutive_modifiers(
            amounts,
            net,
            p,
            xp=xp,
            motor_cw=motor_cw,
            external_signals=external_signals,
        )
        ps_active = is_ps & net.on & (p.reaction_rate_constant > 0.0) & route_mod_active
    else:
        ps_active = is_ps & net.on & (p.reaction_rate_constant > 0.0)
        mod_valid = True
    entry_sat = p.reaction_entry_saturated
    entry_log_k_eff = xp.where(entry_sat, xp.log(p.reaction_entry_km_mM), log_c0)
    entry_log_ratio = entry_log_c - entry_log_k_eff
    m_share = p.reaction_route_affinity_share
    m_f = m_share.astype(xp.float64)
    a_tilde = net.entry_alpha / m_f[:, None]
    b_tilde = net.entry_beta / m_f[:, None]
    ps_x = net.delta_mu_RT + species_sum(xp.moveaxis(net.entry_nu * entry_log_a, 1, 0), xp=xp)
    ps_affinity = -ps_x
    ps_y = ps_x / m_f
    log_n_plus = species_sum(
        xp.moveaxis(xp.where(net.entry_alpha > 0.0, a_tilde * entry_log_ratio, 0.0), 1, 0),
        xp=xp,
    )
    log_n_minus = p.reaction_route_gamma0 + species_sum(
        xp.moveaxis(xp.where(net.entry_beta > 0.0, b_tilde * entry_log_ratio, 0.0), 1, 0),
        xp=xp,
    )
    log1p_ratio = xp.logaddexp(0.0, entry_log_ratio)
    log_pi_r = species_sum(
        xp.moveaxis(xp.where(entry_sat, a_tilde * log1p_ratio, 0.0), 1, 0),
        xp=xp,
    )
    log_pi_p = species_sum(
        xp.moveaxis(xp.where(entry_sat, b_tilde * log1p_ratio, 0.0), 1, 0),
        xp=xp,
    )
    m_max = xp.maximum(log_pi_r, log_pi_p)
    m_min = xp.minimum(log_pi_r, log_pi_p)
    log_d_cm = m_max + xp.log1p(xp.exp(m_min - m_max) * (-xp.expm1(-m_min)))
    log_d = xp.where(p.reaction_route_denom_independent, log_pi_r + log_pi_p, log_d_cm)
    log_c_cat = log_n[net.catalyst, net.node] - log_vol
    safe_rate_ps = xp.where(ps_active, p.reaction_rate_constant, 1.0)
    safe_mult_ps = xp.where(ps_active, net.multiplier, 1.0)
    log_pref = (
        xp.log(safe_mult_ps)
        + log_vol
        + xp.log(safe_rate_ps)
        + xp.where(net.has_catalyst & is_ps, log_c_cat, 0.0)
        + log_phi_all
    )
    if has_mods:
        log_pref = log_pref + xp.where(ps_active, route_log_mod, 0.0)
    lse_pos = _log_sum_exp_share(xp.where(ps_active, ps_y, 0.0), m_share, xp=xp)
    lse_neg = _log_sum_exp_share(xp.where(ps_active, -ps_y, 0.0), m_share, xp=xp)
    log_ps_fwd = xp.where(ps_active, log_pref + log_n_plus - log_d - lse_pos, 0.0)
    log_ps_rev = xp.where(ps_active, log_pref + log_n_minus - log_d - lse_neg, 0.0)
    ps_fwd_over = ps_active & (log_ps_fwd > LOG_EXP_MAX)
    ps_rev_over = ps_active & (log_ps_rev > LOG_EXP_MAX)
    ps_fwd_in = ps_active & ~ps_fwd_over
    ps_rev_in = ps_active & ~ps_rev_over
    ps_forward = xp.where(
        ps_fwd_over,
        xp.inf,
        xp.where(ps_fwd_in, xp.exp(xp.where(ps_fwd_in, log_ps_fwd, 0.0)), 0.0),
    )
    ps_reverse = xp.where(
        ps_rev_over,
        xp.inf,
        xp.where(ps_rev_in, xp.exp(xp.where(ps_rev_in, log_ps_rev, 0.0)), 0.0),
    )
    use_fwd = ps_active & (ps_x <= 0.0)
    use_rev = ps_active & (ps_x > 0.0)
    safe_ps_fwd = xp.where(use_fwd & ~((ps_x == 0.0) & ~xp.isfinite(ps_forward)), ps_forward, 0.0)
    safe_ps_rev = xp.where(use_rev, ps_reverse, 0.0)
    ps_net_fwd = -safe_ps_fwd * xp.expm1(xp.where(use_fwd, ps_x, 0.0))
    ps_net_rev = safe_ps_rev * xp.expm1(xp.where(use_rev, -ps_x, 0.0))
    ps_net = xp.where(ps_active, xp.where(ps_x <= 0.0, ps_net_fwd, ps_net_rev), 0.0)

    # Driven branch (mass_action and michaelis_menten, masked to ~net.passive).
    is_driven = ~net.passive
    driven_active = is_driven & net.on & (p.reaction_rate_constant > 0.0)
    factor_driven = xp.exp(xp.where(driven_active, log_phi_all, 0.0))
    substrate = safe_amounts[p.reaction_route_substrate, net.node]
    c_s = xp.where(driven_active & net.saturable, substrate, 0.0) / safe_vol
    saturation = xp.where(driven_active & net.saturable, p.reaction_saturation_mM + c_s, 1.0)
    driven_log_c = xp.where(driven_active[:, None], entry_log_c, 0.0)
    catalysis_log = species_sum(
        xp.moveaxis(net.entry_alpha * driven_log_c, 1, 0), xp=xp
    ) + xp.where(driven_active & net.has_catalyst & net.saturable, log_c_cat, 0.0)
    safe_mult_dr = xp.where(driven_active, net.multiplier, 1.0)
    safe_rate_dr = xp.where(driven_active, p.reaction_rate_constant, 1.0)
    log_driven_scale = xp.where(
        driven_active, xp.log(safe_mult_dr) + xp.log(safe_rate_dr) + log_vol, 0.0
    )
    driven_high = driven_active & (
        ~(net.driven_scale > 0.0)
        | ~xp.isfinite(net.driven_scale)
        | (net.driven_scale < 1e-300)
        | ~xp.isfinite(saturation)
        | (xp.abs(catalysis_log) > 700.0)
        | (log_phi_all < -700.0)
        | ((log_driven_scale + catalysis_log) > 700.0)
        | ((log_driven_scale + catalysis_log) < -700.0)
    )
    driven_norm = driven_active & ~driven_high
    log_sub_c = log_n[p.reaction_route_substrate, net.node] - log_vol
    log_sat_dr = xp.where(
        driven_high & net.saturable,
        xp.logaddexp(xp.log(p.reaction_saturation_mM), log_sub_c),
        0.0,
    )
    log_driven_high = log_driven_scale + log_phi_all + catalysis_log - log_sat_dr
    dr_over = driven_high & (log_driven_high > LOG_EXP_MAX)
    dr_in = driven_high & (log_driven_high >= LOG_NORMAL_MIN) & (log_driven_high <= LOG_EXP_MAX)
    driven_log_val = xp.where(
        dr_over, xp.inf, xp.where(dr_in, xp.exp(xp.where(dr_in, log_driven_high, 0.0)), 0.0)
    )
    driven = xp.where(
        driven_high,
        driven_log_val,
        xp.where(
            driven_norm,
            xp.where(driven_norm, net.driven_scale, 0.0)
            * factor_driven
            * xp.exp(xp.where(driven_norm, catalysis_log, 0.0))
            / xp.where(driven_norm, saturation, 1.0),
            0.0,
        ),
    )

    rate = xp.where(is_ps, ps_net, xp.where(net.passive_ideal, ideal_rate, driven))
    affinity = xp.where(is_ps, ps_affinity, xp.where(net.passive_ideal, ideal_affinity, 0.0))
    forward = xp.where(is_ps, ps_forward, xp.where(net.passive_ideal, ideal_forward, driven))
    reverse = xp.where(is_ps, ps_reverse, xp.where(net.passive_ideal, ideal_reverse, 0.0))
    if not include_consumption:
        out_pair = (Rates(rate, affinity, None), (forward, reverse))
        return (*out_pair, mod_valid) if return_mod_valid else out_pair
    consumed, produced = xp.maximum(-net.entry_nu, 0.0), xp.maximum(net.entry_nu, 0.0)
    consumption = xp.where(
        net.passive[:, None],
        consumed * xp.where(consumed > 0.0, forward[:, None], 0.0)
        + produced * xp.where(produced > 0.0, reverse[:, None], 0.0),
        consumed * xp.where(consumed > 0.0, driven[:, None], 0.0),
    )
    out_pair = (Rates(rate, affinity, consumption), (forward, reverse))
    return (*out_pair, mod_valid) if return_mod_valid else out_pair


def _extended_buffer_context(state, net, p, *, xp):
    """Routed-node monoprotic buffer context: masks ``_buffer_context`` by
    ``p.reaction_routed_node_mask`` so unrouted buffered outside nodes (e.g. exterior continuum
    ports) do not trigger ``free_proton``, ``envelope_valid``, or ``_buffer_energy_change``."""
    buf = _buffer_context(state, net, p, xp=xp)
    if buf is None:
        return None
    routed_buffered = buf.buffered & p.reaction_routed_node_mask
    return buf._replace(
        buffered=routed_buffered,
        member=buf.member & routed_buffered[None, :],
        binder_mM=xp.where(routed_buffered[None, :], buf.binder_mM, 0.0),
    )


def _barrier(x, *, xp):
    """Prevent XLA from reassociating scaled products across divisions/sums on constant inputs."""
    return jax.lax.optimization_barrier(x) if xp is not np else x


def _scaled_rate_over_denom(rate, denom, h, *, xp, subnormal_safe=False):
    """Compute h * rate / denom without intermediate overflow, subnormal FTZ flush, or XLA
    compile-time reassociation / reciprocal-constant folding."""
    if subnormal_safe:
        u0 = xp.uint64(0)
        u_sign = xp.uint64(_F64_SIGN_MASK)
        u_mag = xp.uint64(_F64_MAG_MASK)
        u_min = xp.uint64(_F64_NORMAL_MIN_BITS)
        u_inf = xp.uint64(_F64_INF_BITS)
        r_f = xp.asarray(rate, dtype=xp.float64)
        d_f = xp.asarray(denom, dtype=xp.float64)
        h_f = xp.asarray(h, dtype=xp.float64)
        raw_r, raw_d, raw_h = _mod_barrier(
            (
                _float64_raw_bits(r_f, xp=xp),
                _float64_raw_bits(d_f, xp=xp),
                _float64_raw_bits(h_f, xp=xp),
            ),
            xp,
        )
        mag_h = raw_h & u_mag
        pos_r = (raw_r != u0) & (raw_r < u_inf)
        pos_d = (raw_d != u0) & (raw_d < u_inf)
        pos_h = (raw_h != u0) & (raw_h < u_inf)
        nonneg_h = (mag_h < u_inf) & ~((raw_h > u_sign) & (mag_h < u_inf))
        is_zero = ((raw_r & u_mag) == u0) & nonneg_h & pos_d
        ord_box = (
            (r_f >= 1e-100)
            & (r_f <= 1e100)
            & (d_f >= 1e-100)
            & (d_f <= 1e100)
            & (h_f >= 1e-100)
            & (h_f <= 1e100)
        )
        use_ord = is_zero | ord_box
        finite_pos = pos_r & pos_d & pos_h
        use_log = (~use_ord) & finite_pos
        use_raw = ~(use_ord | use_log)

        h_ord = xp.where(ord_box, h_f, 1.0)
        r_ord = xp.where(ord_box, r_f, 0.0)
        d_ord = xp.where(ord_box, d_f, 1.0)
        ord_val = h_ord * (r_ord / d_ord)

        sub_h = use_log & (raw_h < u_min)
        sub_r = use_log & (raw_r < u_min)
        sub_d = use_log & (raw_d < u_min)
        h_sc, r_sc, d_sc = _scale_f64_256_vals(
            (
                xp.where(sub_h, h_f, 0.0),
                xp.where(sub_r, r_f, 0.0),
                xp.where(sub_d, d_f, 0.0),
            ),
            xp=xp,
        )
        log_256 = _F64_QUAD_SCALE_EXP * math.log(2.0)
        lh = xp.where(
            sub_h,
            xp.log(xp.where(sub_h, h_sc, 1.0)) - log_256,
            xp.log(xp.where(use_log & ~sub_h, h_f, 1.0)),
        )
        lr = xp.where(
            sub_r,
            xp.log(xp.where(sub_r, r_sc, 1.0)) - log_256,
            xp.log(xp.where(use_log & ~sub_r, r_f, 1.0)),
        )
        ld = xp.where(
            sub_d,
            xp.log(xp.where(sub_d, d_sc, 1.0)) - log_256,
            xp.log(xp.where(use_log & ~sub_d, d_f, 1.0)),
        )
        log_arg = (lh + lr) - ld
        log_over = use_log & (log_arg > 709.782712893384)
        log_in = use_log & (log_arg >= -708.0) & (log_arg <= 709.782712893384)
        log_val = xp.where(
            log_over, xp.inf, xp.where(log_in, xp.exp(xp.where(log_in, log_arg, 0.0)), 0.0)
        )

        h_raw = xp.where(use_raw, h_f, 0.0)
        r_raw = xp.where(use_raw, r_f, 0.0)
        d_raw = xp.where(use_raw, d_f, 1.0)
        raw_val = h_raw * (r_raw / d_raw)
        return xp.where(use_ord, ord_val, xp.where(use_log, log_val, raw_val))
    is_zero = (rate == 0.0) & xp.isfinite(h) & (h >= 0.0) & xp.isfinite(denom) & (denom > 0.0)
    ord_box = (
        (rate >= 1e-100)
        & (rate <= 1e100)
        & (denom >= 1e-100)
        & (denom <= 1e100)
        & (h >= 1e-100)
        & (h <= 1e100)
    )
    use_ord = is_zero | ord_box
    finite_pos = (
        xp.isfinite(rate)
        & (rate > 0.0)
        & xp.isfinite(denom)
        & (denom > 0.0)
        & xp.isfinite(h)
        & (h > 0.0)
    )
    use_log = (~use_ord) & finite_pos
    use_raw = ~(use_ord | use_log)

    h_ord = xp.where(ord_box, h, 1.0)
    r_ord = xp.where(ord_box, rate, 0.0)
    d_ord = xp.where(ord_box, denom, 1.0)
    ord_val = h_ord * (r_ord / d_ord)

    h_log = xp.where(use_log, h, 1.0)
    r_log = xp.where(use_log, rate, 1.0)
    d_log = xp.where(use_log, denom, 1.0)
    log_arg = (xp.log(h_log) + xp.log(r_log)) - xp.log(d_log)
    log_over = use_log & (log_arg > 709.782712893384)
    log_in = use_log & (log_arg >= -708.0) & (log_arg <= 709.782712893384)
    log_val = xp.where(
        log_over, xp.inf, xp.where(log_in, xp.exp(xp.where(log_in, log_arg, 0.0)), 0.0)
    )

    h_raw = xp.where(use_raw, h, 0.0)
    r_raw = xp.where(use_raw, rate, 0.0)
    d_raw = xp.where(use_raw, denom, 1.0)
    raw_val = h_raw * (r_raw / d_raw)
    return xp.where(use_ord, ord_val, xp.where(use_log, log_val, raw_val))


def _h_consumption_load(net, forward, reverse, safe_denom, h, *, xp, subnormal_safe=False):
    """[rows, node] scaled consumption load h * L_s avoiding intermediate overflow."""
    consumed_coeff = xp.maximum(-net.entry_nu, 0.0)
    produced_coeff = xp.maximum(net.entry_nu, 0.0)
    entry_denom = safe_denom[net.entry_row, net.node[:, None]]
    h_fwd_over_d = _scaled_rate_over_denom(
        xp.where(consumed_coeff > 0.0, forward[:, None], 0.0),
        entry_denom,
        h,
        xp=xp,
        subnormal_safe=subnormal_safe,
    )
    h_rev_over_d = _scaled_rate_over_denom(
        xp.where((produced_coeff > 0.0) & net.passive[:, None], reverse[:, None], 0.0),
        entry_denom,
        h,
        xp=xp,
        subnormal_safe=subnormal_safe,
    )
    hl_entries = consumed_coeff * h_fwd_over_d + produced_coeff * h_rev_over_d
    return xp.where(
        net.mask[None, :],
        _scatter_entries(hl_entries, net.entry_row, net.node, net.rows, net.size, xp=xp),
        0.0,
    )


def _h_spectral_bound(net, forward, reverse, safe_denom, h, *, xp, subnormal_safe=False):
    """O(entries) scaled equilibrium spectral upper bound h * rho_bound [node] =
    min(sum_r h * Lambda_r, max_s h * G_s), avoiding intermediate overflow on large fluxes."""
    active_entry = (net.passive & net.on)[:, None] & (net.entry_nu != 0.0)
    entry_denom = safe_denom[net.entry_row, net.node[:, None]]
    h_fwd_over_d = _scaled_rate_over_denom(
        xp.where(active_entry, forward[:, None], 0.0),
        entry_denom,
        h,
        xp=xp,
        subnormal_safe=subnormal_safe,
    )
    h_rev_over_d = _scaled_rate_over_denom(
        xp.where(active_entry, reverse[:, None], 0.0),
        entry_denom,
        h,
        xp=xp,
        subnormal_safe=subnormal_safe,
    )
    h_jbar_over_d = 0.5 * h_fwd_over_d + 0.5 * h_rev_over_d
    h_lambda_r = species_sum(
        xp.moveaxis(h_jbar_over_d * (net.entry_nu * net.entry_nu), 1, 0), xp=xp
    )
    h_sum_lambda = _node_sum(h_lambda_r, net.node, net.size, xp=xp)
    h_g_entries = (h_jbar_over_d * net.sigma[:, None]) * xp.abs(net.entry_nu)
    h_g_species = _scatter_entries(
        h_g_entries, net.entry_row, net.node, net.rows, net.size, xp=xp
    )
    h_max_g = xp.max(xp.where(net.mask[None, :], h_g_species, 0.0), axis=0)
    return xp.where(net.mask, xp.minimum(h_sum_lambda, h_max_g), 0.0)


def _spectral_bound(net, forward, reverse, safe_denom, *, xp):
    """O(entries) equilibrium spectral upper bound rho_bound [node] =
    min(sum_r Lambda_r, max_s G_s)."""
    return _h_spectral_bound(net, forward, reverse, safe_denom, 1.0, xp=xp)


def _extended_stage_rates(amounts, net, p, h, *, xp, motor_cw=None, external_signals=None):
    has_teams = _has_collective_teams(p)
    pos_ok = xp.all(
        xp.where(
            net.mask[None, :],
            _is_pos_finite_f64(amounts, xp=xp)
            if has_teams
            else (xp.isfinite(amounts) & (amounts > 0.0)),
            True,
        )
    )
    if _has_constitutive_modifiers(p):
        rates, gross, mod_valid = _extended_route_rates(
            amounts,
            net,
            p,
            xp=xp,
            include_consumption=False,
            motor_cw=motor_cw,
            external_signals=external_signals,
            return_mod_valid=True,
        )
    else:
        rates, gross = _extended_route_rates(amounts, net, p, xp=xp, include_consumption=False)
        mod_valid = True
    if has_teams:
        safe_denom = xp.where(_is_pos_finite_f64(amounts, xp=xp), amounts, 1.0)
        hl = _h_consumption_load(
            net, gross[0], gross[1], safe_denom, h, xp=xp, subnormal_safe=True
        )
        h_rho = _h_spectral_bound(
            net, gross[0], gross[1], safe_denom, h, xp=xp, subnormal_safe=True
        )
    else:
        safe_denom = xp.where((amounts > 0.0) & xp.isfinite(amounts), amounts, 1.0)
        hl = _h_consumption_load(net, gross[0], gross[1], safe_denom, h, xp=xp)
        h_rho = _h_spectral_bound(net, gross[0], gross[1], safe_denom, h, xp=xp)
    finite_ok = (
        xp.all(xp.isfinite(rates.rate))
        & xp.all(xp.isfinite(gross[0]))
        & xp.all(xp.isfinite(gross[1]))
        & xp.all(xp.isfinite(hl))
        & xp.all(xp.isfinite(h_rho))
    )
    ok = pos_ok & finite_ok & xp.all(hl <= THETA) & xp.all(h_rho <= THETA_STAB)
    if _has_constitutive_modifiers(p):
        ok = ok & mod_valid
    return rates, ok, xp.max(hl, initial=0.0), xp.max(h_rho, initial=0.0), gross


def _extended_stage_rates_buffered(
    amounts, net, p, h, buf, *, xp, motor_cw=None, external_signals=None
):
    has_teams = _has_collective_teams(p)
    pos_ok = xp.all(
        xp.where(
            net.mask[None, :],
            _is_pos_finite_f64(amounts, xp=xp)
            if has_teams
            else (xp.isfinite(amounts) & (amounts > 0.0)),
            True,
        )
    )
    safe_amounts = xp.where(
        _is_pos_finite_f64(amounts, xp=xp)
        if has_teams
        else ((amounts > 0.0) & xp.isfinite(amounts)),
        amounts,
        1.0,
    )
    effective, h_mM, free_ok = _free_proton_amounts(safe_amounts, buf, net, xp=xp)
    if _has_constitutive_modifiers(p):
        rates, gross, mod_valid = _extended_route_rates(
            effective,
            net,
            p,
            xp=xp,
            include_consumption=False,
            motor_cw=motor_cw,
            external_signals=external_signals,
            return_mod_valid=True,
        )
    else:
        rates, gross = _extended_route_rates(effective, net, p, xp=xp, include_consumption=False)
        mod_valid = True
    safe_vol = xp.where(net.mask, net.volume, 1.0)
    positive_h = buf.buffered & (h_mM > 0.0)
    safe_h = xp.where(positive_h, h_mM, 1.0)
    dh_dh = rapid_proton_buffer.free_per_total(safe_h, buf.binder_mM, buf.k_mM[:, None], xp=xp)
    eff_proton_fmol = xp.where(positive_h, safe_vol * safe_h / dh_dh, 1.0)
    safe_denom = xp.where(
        buf.has_proton_row[:, None] & positive_h[None, :],
        xp.minimum(safe_amounts, eff_proton_fmol[None, :]),
        safe_amounts,
    )
    hl = _h_consumption_load(
        net, gross[0], gross[1], safe_denom, h, xp=xp, subnormal_safe=has_teams
    )
    h_rho = _h_spectral_bound(
        net, gross[0], gross[1], safe_denom, h, xp=xp, subnormal_safe=has_teams
    )
    net_change = _change(rates.rate, net, xp=xp)
    proton_rate_mM_s = xp.where(buf.buffered, net_change[buf.proton_row] / safe_vol, 0.0)
    env_ok = rapid_proton_buffer.envelope_valid(
        safe_h,
        buf.binder_mM,
        buf.k_mM[:, None],
        buf.k_on[:, None],
        proton_rate_mM_s,
        buf.member,
        xp=xp,
    )
    lag_ok = xp.all(xp.where(buf.buffered, env_ok, True))
    finite_ok = (
        xp.all(xp.isfinite(rates.rate))
        & xp.all(xp.isfinite(gross[0]))
        & xp.all(xp.isfinite(gross[1]))
        & xp.all(xp.isfinite(hl))
        & xp.all(xp.isfinite(h_rho))
    )
    ok = pos_ok & finite_ok & free_ok & lag_ok & xp.all(hl <= THETA) & xp.all(h_rho <= THETA_STAB)
    if _has_constitutive_modifiers(p):
        ok = ok & mod_valid
    return rates, ok, xp.max(hl, initial=0.0), xp.max(h_rho, initial=0.0), h_mM, gross


class ExtendedStep(NamedTuple):
    """One FR-89 extended half-step with spectral contraction diagnostic and exact per-route
    heat."""

    dn: object
    extent: object
    written: object
    touched: object
    mixed: object
    passive_only: object
    driven_only: object
    free_energy: object
    standard: object
    magnitude: object
    heat: object
    work: object
    nonreversing: object
    route_heat: object  # [route] exact per-route heat (passive-only & mixed; 0 on driven/idle).
    raw_share: object  # [route] raw AVF endpoint divided-potential share (diagnostic).
    quadrature: object  # [route] nonnegative SSPRK(3,3) stage quadrature (diagnostic).
    rates: object
    affinities: object
    end_affinity: object
    max_hl: object
    max_h_rho: object
    valid: object


def _extended_half_step_terms(
    state,
    multiplier,
    h,
    p,
    *,
    xp,
    one_way=False,
    volumes=None,
    active=None,
    outside_active=None,
    stages=False,
    motor_cw=None,
    external_signals=None,
):
    net = _extended_network(
        p, multiplier, xp=xp, volumes=volumes, active=active, outside_active=outside_active
    )
    n = node_amounts(state, p, xp=xp, active=active, outside_active=outside_active)
    buf = _extended_buffer_context(state, net, p, xp=xp)
    has_teams = _has_collective_teams(p)
    extreme_h = (h < 1e-290) | (h > 1e290)
    h_stage = xp.where(extreme_h, 0.0, h)

    def stage_dn_single(rate):
        big = (xp.abs(rate) > 1e300) | extreme_h
        if has_teams:
            use_sc, h_s, (r_s,), sh = _prepare_scaled_h_rates(h, (rate,), xp=xp)
            r_ord = xp.where(use_sc, 0.0, rate)
            dn_ord = h_stage * _change(xp.where(big, 0.0, r_ord), net, xp=xp) + _change(
                _barrier(h * xp.where(big, r_ord, 0.0), xp=xp), net, xp=xp
            )
            hr_sc = _unscale_f64_pow2(_mod_barrier(h_s * r_s, xp), sh, xp=xp)
            dn_sc = _change_subnormal_safe(xp.where(use_sc, hr_sc, 0.0), net, xp=xp)
            return _add_subnormal_zero_safe(dn_ord, dn_sc, xp=xp)
        return h_stage * _change(xp.where(big, 0.0, rate), net, xp=xp) + _change(
            _barrier(h * xp.where(big, rate, 0.0), xp=xp), net, xp=xp
        )

    def stage_dn_pair(r1, r2):
        big = (xp.abs(r1) > 1e300) | (xp.abs(r2) > 1e300) | extreme_h
        if has_teams:
            use_sc, h_s, (r1_s, r2_s), sh = _prepare_scaled_h_rates(h, (r1, r2), xp=xp)
            r1_ord = xp.where(use_sc, 0.0, r1)
            r2_ord = xp.where(use_sc, 0.0, r2)
            norm = 0.25 * (xp.where(big, 0.0, r1_ord) + xp.where(big, 0.0, r2_ord))
            scaled = 0.25 * (
                _barrier(h * xp.where(big, r1_ord, 0.0), xp=xp)
                + _barrier(h * xp.where(big, r2_ord, 0.0), xp=xp)
            )
            dn_ord = h_stage * _change(norm, net, xp=xp) + _change(scaled, net, xp=xp)
            hp_sc = _unscale_f64_pow2(
                _mod_barrier(
                    0.25 * (_mod_barrier(h_s * r1_s, xp) + _mod_barrier(h_s * r2_s, xp)),
                    xp,
                ),
                sh,
                xp=xp,
            )
            dn_sc = _change_subnormal_safe(xp.where(use_sc, hp_sc, 0.0), net, xp=xp)
            return _add_subnormal_zero_safe(dn_ord, dn_sc, xp=xp)
        norm = 0.25 * (xp.where(big, 0.0, r1) + xp.where(big, 0.0, r2))
        scaled = 0.25 * (
            _barrier(h * xp.where(big, r1, 0.0), xp=xp)
            + _barrier(h * xp.where(big, r2, 0.0), xp=xp)
        )
        return h_stage * _change(norm, net, xp=xp) + _change(scaled, net, xp=xp)

    mod_kw = (
        dict(motor_cw=motor_cw, external_signals=external_signals)
        if _has_constitutive_modifiers(p)
        else {}
    )
    if buf is None:
        s1, ok1, l1, rho1, g1 = _extended_stage_rates(n, net, p, h, xp=xp, **mod_kw)
        dn1 = stage_dn_single(s1.rate)
        y2 = _add_subnormal_zero_safe(n, dn1, xp=xp) if has_teams else (n + dn1)
        s2, ok2, l2, rho2, g2 = _extended_stage_rates(y2, net, p, h, xp=xp, **mod_kw)
        dn2 = stage_dn_pair(s1.rate, s2.rate)
        y3 = _add_subnormal_zero_safe(n, dn2, xp=xp) if has_teams else (n + dn2)
        s3, ok3, l3, rho3, g3 = _extended_stage_rates(y3, net, p, h, xp=xp, **mod_kw)
    else:
        s1, ok1, l1, rho1, h_start, g1 = _extended_stage_rates_buffered(
            n, net, p, h, buf, xp=xp, **mod_kw
        )
        dn1 = stage_dn_single(s1.rate)
        y2 = _add_subnormal_zero_safe(n, dn1, xp=xp) if has_teams else (n + dn1)
        s2, ok2, l2, rho2, _, g2 = _extended_stage_rates_buffered(
            y2, net, p, h, buf, xp=xp, **mod_kw
        )
        dn2 = stage_dn_pair(s1.rate, s2.rate)
        y3 = _add_subnormal_zero_safe(n, dn2, xp=xp) if has_teams else (n + dn2)
        s3, ok3, l3, rho3, _, g3 = _extended_stage_rates_buffered(
            y3, net, p, h, buf, xp=xp, **mod_kw
        )
    big123 = (
        (xp.abs(s1.rate) > 1e300)
        | (xp.abs(s2.rate) > 1e300)
        | (xp.abs(s3.rate) > 1e300)
        | extreme_h
    )
    h_ext_norm = xp.where(big123, 0.0, h)
    extent = xp.where(
        big123,
        (
            _barrier(h * xp.where(big123, s1.rate, 0.0), xp=xp)
            + _barrier(h * xp.where(big123, s2.rate, 0.0), xp=xp)
            + 4.0 * _barrier(h * xp.where(big123, s3.rate, 0.0), xp=xp)
        )
        / 6.0,
        h_ext_norm
        * (
            xp.where(big123, 0.0, s1.rate)
            + xp.where(big123, 0.0, s2.rate)
            + 4.0 * xp.where(big123, 0.0, s3.rate)
        )
        / 6.0,
    )
    if has_teams:
        use_q, h_qs, (r1_qs, r2_qs, r3_qs), sh_q = _prepare_scaled_h_rates(
            h, (s1.rate, s2.rate, s3.rate), xp=xp
        )
        ext_q_s = _mod_barrier(
            (
                _mod_barrier(h_qs * r1_qs, xp)
                + _mod_barrier(h_qs * r2_qs, xp)
                + _mod_barrier(4.0 * _mod_barrier(h_qs * r3_qs, xp), xp)
            )
            / 6.0,
            xp,
        )
        extent = xp.where(use_q, _unscale_f64_pow2(ext_q_s, sh_q, xp=xp), extent)
        dn = _change_subnormal_safe(extent, net, xp=xp)
        end = _add_subnormal_zero_safe(n, dn, xp=xp)
    else:
        dn = _change(extent, net, xp=xp)
        end = n + dn
    rows = net.mask[None, :]
    valid = ok1 & ok2 & ok3
    for amounts in (y2, y3, end):
        if has_teams:
            valid &= xp.all(xp.where(rows, _is_pos_finite_f64(amounts, xp=xp), True))
        else:
            valid &= xp.all(xp.where(rows, xp.isfinite(amounts) & (amounts > 0.0), True))

    on = xp.where(net.on, 1.0, 0.0)
    driven_on = _node_sum(xp.where(net.passive, 0.0, on), net.node, net.size, xp=xp) > 0
    passive_on = _node_sum(xp.where(net.passive, on, 0.0), net.node, net.size, xp=xp) > 0
    touched = (driven_on | passive_on) & net.mask
    mixed = driven_on & passive_on & net.mask
    passive_only = passive_on & ~driven_on & net.mask
    driven_only = driven_on & ~passive_on & net.mask
    written = (
        _scatter_entries(
            xp.abs(net.entry_nu) * on[:, None],
            net.entry_row,
            net.node,
            net.rows,
            net.size,
            xp=xp,
        )
        > 0
    ) & rows

    change = xp.where(written, dn, 0.0)
    # Guard invalid rejected steps where end <= 0 so log1p never raises under np.errstate.
    if has_teams:
        n_pos = _is_pos_finite_f64(n, xp=xp)
        safe_n = xp.where(n_pos, n, 1.0)
        safe_change = xp.where(
            n_pos
            & xp.isfinite(change)
            & _is_pos_finite_f64(_add_subnormal_zero_safe(n, change, xp=xp), xp=xp),
            change,
            0.0,
        )
        chemical, chemical_terms, standard_rows = _chemical_energy_subnormal_safe(
            safe_n, safe_change, net.volume[None, :], p.temperature, net.standard_pJ, xp=xp
        )
        free_energy = _species_sum_subnormal_safe(
            _add_subnormal_zero_safe(chemical, standard_rows, xp=xp), xp=xp, barrier=ROW_BARRIER
        )
        standard = _species_sum_subnormal_safe(standard_rows, xp=xp, barrier=ROW_BARRIER)
        magnitude = _species_sum_subnormal_safe(
            _add_subnormal_zero_safe(
                chemical_terms, _abs_subnormal_safe(standard_rows, xp=xp), xp=xp
            ),
            xp=xp,
            barrier=ROW_BARRIER,
        )
        potential = divided_potential(safe_n, safe_change, net, xp=xp, subnormal_safe=True)
        if buf is None:
            end_for_affinity = xp.where(_is_pos_finite_f64(end, xp=xp), end, 1.0)
        else:
            safe_end_total = xp.where(_is_pos_finite_f64(end, xp=xp), end, 1.0)
            end_for_affinity, h_end, end_free_ok = _free_proton_amounts(
                safe_end_total, buf, net, xp=xp
            )
            valid &= end_free_ok
            binding_change = _buffer_energy_change(
                h_start, h_end, safe_n[buf.proton_row], safe_change[buf.proton_row], buf, net, xp=xp
            )
            free_energy = _add_subnormal_zero_safe(free_energy, binding_change, xp=xp)
            magnitude = _add_subnormal_zero_safe(
                magnitude, _abs_subnormal_safe(binding_change, xp=xp), xp=xp
            )
            n_h = safe_n[buf.proton_row]
            dn_h = safe_change[buf.proton_row]
            safe_vol = xp.where(net.mask, net.volume, 1.0)
            safe_H0 = xp.where(buf.buffered, n_h / safe_vol, 1.0)
            safe_h0 = xp.where(buf.buffered & (h_start > 0.0), h_start, 1.0)
            big_dn = xp.abs(dn_h) > 1e-30 * n_h
            safe_dn_h = xp.where(big_dn, dn_h, 1.0)
            mu_h_corr = xp.where(
                buf.buffered,
                xp.where(
                    big_dn,
                    binding_change / safe_dn_h,
                    net.RT * (xp.log(safe_h0) - xp.log(safe_H0)),
                ),
                0.0,
            )
            potential = potential + xp.where(buf.has_proton_row[:, None], mu_h_corr[None, :], 0.0)
    else:
        safe_n = xp.where((n > 0.0) & xp.isfinite(n), n, 1.0)
        safe_change = xp.where(
            (n > 0.0) & xp.isfinite(n) & xp.isfinite(change) & ((n + change) > 0.0), change, 0.0
        )
        chemical = adapter.species_chemical_free_energy_pJ(
            safe_n, safe_change, net.volume[None, :], p.temperature, xp=xp
        )
        chemical_terms = adapter.species_chemical_magnitude_pJ(
            safe_n, safe_change, net.volume[None, :], p.temperature, xp=xp
        )
        standard_rows = net.standard_pJ[:, None] * safe_change
        free_energy = species_sum(chemical + standard_rows, xp=xp, barrier=ROW_BARRIER)
        standard = species_sum(standard_rows, xp=xp, barrier=ROW_BARRIER)
        magnitude = species_sum(chemical_terms + xp.abs(standard_rows), xp=xp, barrier=ROW_BARRIER)

        potential = divided_potential(safe_n, safe_change, net, xp=xp)
        if buf is None:
            end_for_affinity = xp.where((end > 0.0) & xp.isfinite(end), end, 1.0)
        else:
            safe_end_total = xp.where((end > 0.0) & xp.isfinite(end), end, 1.0)
            end_for_affinity, h_end, end_free_ok = _free_proton_amounts(
                safe_end_total, buf, net, xp=xp
            )
            valid &= end_free_ok
            binding_change = _buffer_energy_change(
                h_start, h_end, safe_n[buf.proton_row], safe_change[buf.proton_row], buf, net, xp=xp
            )
            free_energy = free_energy + binding_change
            magnitude = magnitude + xp.abs(binding_change)
            # Exact buffered divided potential for the proton row: mu_bar_H_ideal + dS_c / dn_H.
            n_h = safe_n[buf.proton_row]
            dn_h = safe_change[buf.proton_row]
            safe_vol = xp.where(net.mask, net.volume, 1.0)
            safe_H0 = xp.where(buf.buffered, n_h / safe_vol, 1.0)
            safe_h0 = xp.where(buf.buffered & (h_start > 0.0), h_start, 1.0)
            big_dn = xp.abs(dn_h) > 1e-30 * n_h
            safe_dn_h = xp.where(big_dn, dn_h, 1.0)
            mu_h_corr = xp.where(
                buf.buffered,
                xp.where(
                    big_dn,
                    binding_change / safe_dn_h,
                    net.RT * (xp.log(safe_h0) - xp.log(safe_H0)),
                ),
                0.0,
            )
            potential = potential + xp.where(buf.has_proton_row[:, None], mu_h_corr[None, :], 0.0)

    log_vol = xp.log(xp.where(net.route_volume > 0.0, net.route_volume, 1.0))
    log_c0 = xp.log(p.reaction_standard_concentration_mM)
    if has_teams:
        safe_end_aff = xp.where(
            _is_pos_finite_f64(end_for_affinity, xp=xp), end_for_affinity, 1.0
        )
        end_log_a = (
            _log_pos_subnormal_safe(safe_end_aff[net.entry_row, net.node[:, None]], xp=xp)
            - log_vol[:, None]
            - log_c0
        )
    else:
        safe_end_aff = xp.where(
            (end_for_affinity > 0.0) & xp.isfinite(end_for_affinity), end_for_affinity, 1.0
        )
        end_log_a = (
            xp.log(safe_end_aff[net.entry_row, net.node[:, None]]) - log_vol[:, None] - log_c0
        )
    end_affinity = -(
        net.delta_mu_RT + species_sum(xp.moveaxis(net.entry_nu * end_log_a, 1, 0), xp=xp)
    )

    if has_teams:
        sign = _sign_subnormal_safe(s1.rate, xp=xp)
        nonreversing = (
            (sign != 0)
            & (_sign_subnormal_safe(s2.rate, xp=xp) == sign)
            & (_sign_subnormal_safe(s3.rate, xp=xp) == sign)
            & (_sign_subnormal_safe(end_affinity, xp=xp) == sign)
        )
    else:
        sign = xp.sign(s1.rate)
        nonreversing = (
            (sign != 0)
            & (xp.sign(s2.rate) == sign)
            & (xp.sign(s3.rate) == sign)
            & (xp.sign(end_affinity) == sign)
        )
    entry_potential = potential[net.entry_row, net.node[:, None]]
    safe_extent = xp.where(xp.isfinite(extent), extent, 0.0)
    if has_teams:
        delta_mu_pot = species_sum(xp.moveaxis(net.entry_nu * entry_potential, 1, 0), xp=xp)
        raw_ext = _float64_raw_bits_barrier(safe_extent, xp=xp)
        mag_ext = raw_ext & xp.uint64(_F64_MAG_MASK)
        low_ext = (
            (mag_ext != xp.uint64(0))
            & (mag_ext < xp.uint64(_F64_LOW_ADD_THRESH_BITS))
            & xp.isfinite(delta_mu_pot)
            & (xp.abs(delta_mu_pot) < 1e200)
        )
        ext_s = _scale_f64_256_vals((xp.where(low_ext, safe_extent, 0.0),), xp=xp)[0]
        share_low = _unscale_f64_pow2(
            _mod_barrier(-ext_s * xp.where(low_ext, delta_mu_pot, 0.0), xp),
            xp.uint64(_F64_QUAD_SCALE_EXP),
            xp=xp,
            _barrier_in=False,
        )
        share = xp.where(low_ext, share_low, -safe_extent * delta_mu_pot)
    else:
        share = -safe_extent * species_sum(xp.moveaxis(net.entry_nu * entry_potential, 1, 0), xp=xp)
    q_mask = net.passive & net.on
    q_big = q_mask & (
        (xp.abs(s1.rate) > 1e290)
        | (xp.abs(s2.rate) > 1e290)
        | (xp.abs(s3.rate) > 1e290)
        | extreme_h
    )
    h_q_norm = xp.where(q_big, 0.0, h)
    q_norm = q_mask & ~q_big
    quadrature = xp.where(
        q_big,
        net.RT
        * (
            _barrier(h * xp.where(q_big, s1.rate, 0.0), xp=xp) * xp.where(q_big, s1.affinity, 0.0)
            + _barrier(h * xp.where(q_big, s2.rate, 0.0), xp=xp)
            * xp.where(q_big, s2.affinity, 0.0)
            + 4.0
            * _barrier(h * xp.where(q_big, s3.rate, 0.0), xp=xp)
            * xp.where(q_big, s3.affinity, 0.0)
        )
        / 6.0,
        h_q_norm
        * net.RT
        * (
            xp.where(q_norm, s1.rate, 0.0) * xp.where(q_norm, s1.affinity, 0.0)
            + xp.where(q_norm, s2.rate, 0.0) * xp.where(q_norm, s2.affinity, 0.0)
            + 4.0 * xp.where(q_norm, s3.rate, 0.0) * xp.where(q_norm, s3.affinity, 0.0)
        )
        / 6.0,
    )
    if has_teams:
        q_sc = (
            q_mask
            & use_q
            & xp.isfinite(s1.affinity)
            & xp.isfinite(s2.affinity)
            & xp.isfinite(s3.affinity)
            & (xp.abs(s1.affinity) < 1e200)
            & (xp.abs(s2.affinity) < 1e200)
            & (xp.abs(s3.affinity) < 1e200)
        )
        a1_q = xp.where(q_sc, s1.affinity, 0.0)
        a2_q = xp.where(q_sc, s2.affinity, 0.0)
        a3_q = xp.where(q_sc, s3.affinity, 0.0)
        q_scaled = _mod_barrier(
            net.RT
            * (
                _mod_barrier(h_qs * r1_qs, xp) * a1_q
                + _mod_barrier(h_qs * r2_qs, xp) * a2_q
                + 4.0 * _mod_barrier(h_qs * r3_qs, xp) * a3_q
            )
            / 6.0,
            xp,
        )
        quadrature = xp.where(q_sc, _unscale_f64_pow2(q_scaled, sh_q, xp=xp), quadrature)

    # Single explicit energy-rounding policy (Adviser Amendments 3 & 4; zero silent clamping):
    # 1. Fail-closed pre-allocation energy check on passive-only nodes: -dG* >= -1e-12 pJ.
    valid &= xp.all(xp.where(passive_only, -free_energy >= -PASSIVE_HEAT_TOL_PJ, True))
    # 2. Mixed nodes (Adviser Amendment 3): use endpoint share ONLY when nonreversing & share >= 0,
    #    else nonnegative stage quadrature, keeping W = dG + H exact.
    if has_teams:
        share_clean = nonreversing & _is_nonneg_finite_f64(share, xp=xp)
        mixed_route_heat = xp.where(
            net.passive & net.on,
            xp.where(share_clean, share, quadrature),
            0.0,
        )
        mixed_heat = _node_sum_subnormal_safe(mixed_route_heat, net.node, net.size, xp=xp)
        unclean_route = xp.where(net.passive & net.on & ~share_clean, 1.0, 0.0)
    else:
        mixed_route_heat = xp.where(
            net.passive & net.on,
            xp.where(nonreversing & (share >= 0.0), share, quadrature),
            0.0,
        )
        mixed_heat = _node_sum(mixed_route_heat, net.node, net.size, xp=xp)
        # 3. Passive-only per-route allocation: exact AVF share when every active passive route at
        #    node i satisfies nonreversing & (share >= 0); otherwise normalized quadrature (or equal
        #    split at exact zero quadrature), preserving rounding-sized residuals faithfully with
        #    zero clamping and exact node sum sum_{r at i} H_r == -dG*_i.
        unclean_route = xp.where(
            net.passive & net.on & ~(nonreversing & (share >= 0.0)), 1.0, 0.0
        )
    all_clean_node = _node_sum(unclean_route, net.node, net.size, xp=xp) == 0.0
    quad_passive = xp.where(net.passive & net.on, quadrature, 0.0)
    quad_node_sum = (
        _node_sum_subnormal_safe(quad_passive, net.node, net.size, xp=xp)
        if has_teams
        else _node_sum(quad_passive, net.node, net.size, xp=xp)
    )
    passive_count_node = _node_sum(
        xp.where(net.passive & net.on, 1.0, 0.0), net.node, net.size, xp=xp
    )
    route_at_passive_only = passive_only[net.node]
    route_all_clean = all_clean_node[net.node]
    route_node_heat = (-free_energy)[net.node]
    route_quad_sum = quad_node_sum[net.node]
    route_passive_count = passive_count_node[net.node]
    if has_teams:
        finite_quad = xp.isfinite(quad_passive) & _is_pos_finite_f64(route_quad_sum, xp=xp)
        safe_quad_sum = xp.where(finite_quad, route_quad_sum, 1.0)
        safe_count = xp.where(route_passive_count > 0.0, route_passive_count, 1.0)
        quad_ratio = _div_subnormal_safe(
            xp.where(finite_quad, quad_passive, 0.0), safe_quad_sum, xp=xp
        )
        alloc_quad = _mul_subnormal_safe(route_node_heat, quad_ratio, xp=xp)
        alloc_eq = _div_subnormal_safe(route_node_heat, safe_count, xp=xp)
        passive_only_route_heat = xp.where(
            route_all_clean,
            share,
            xp.where(finite_quad, alloc_quad, alloc_eq),
        )
    else:
        finite_quad = (
            xp.isfinite(quad_passive) & xp.isfinite(route_quad_sum) & (route_quad_sum > 0.0)
        )
        safe_quad_sum = xp.where(finite_quad, route_quad_sum, 1.0)
        safe_count = xp.where(route_passive_count > 0.0, route_passive_count, 1.0)
        passive_only_route_heat = xp.where(
            route_all_clean,
            share,
            xp.where(
                finite_quad,
                route_node_heat * (xp.where(finite_quad, quad_passive, 0.0) / safe_quad_sum),
                route_node_heat / safe_count,
            ),
        )
    route_heat = xp.where(
        net.passive & net.on,
        xp.where(route_at_passive_only, passive_only_route_heat, mixed_route_heat),
        0.0,
    )
    # 4. Fail-closed per-route energy check: H_r >= -1e-12 pJ on every active passive route.
    valid &= xp.all(xp.where(net.passive & net.on, route_heat >= -PASSIVE_HEAT_TOL_PJ, True))

    heat = xp.where(mixed, mixed_heat, xp.where(passive_only, -free_energy, 0.0))
    if has_teams:
        work = xp.where(
            mixed,
            _add_subnormal_zero_safe(free_energy, heat, xp=xp),
            xp.where(driven_only, free_energy, 0.0),
        )
        magnitude = _add_subnormal_zero_safe(
            magnitude, xp.where(mixed, _abs_subnormal_safe(heat, xp=xp), 0.0), xp=xp
        )
    else:
        work = xp.where(mixed, free_energy + heat, xp.where(driven_only, free_energy, 0.0))
        magnitude = magnitude + xp.where(mixed, xp.abs(heat), 0.0)
    for value in (free_energy, heat, work, magnitude):
        valid &= xp.all(xp.where(net.mask, xp.isfinite(value), True))
    valid &= xp.all(xp.isfinite(route_heat))
    max_hl = xp.maximum(xp.maximum(l1, l2), l3)
    max_h_rho = xp.maximum(xp.maximum(rho1, rho2), rho3)
    step = ExtendedStep(
        dn,
        extent,
        written,
        touched,
        mixed,
        passive_only,
        driven_only,
        free_energy,
        standard,
        magnitude,
        heat,
        work,
        nonreversing,
        route_heat,
        share,
        quadrature,
        (s1.rate, s2.rate, s3.rate),
        (s1.affinity, s2.affinity, s3.affinity),
        end_affinity,
        max_hl,
        max_h_rho,
        valid,
    )
    if stages:
        return step, (g1, g2, g3), (n, y2, y3)
    return (step, (g1, g2, g3)) if one_way else step


def _extended_own_valid(state, p, *, xp):
    has_teams = _has_collective_teams(p)
    valid = xp.asarray(True)
    for name in NON_NEGATIVE_FIELDS:
        value = getattr(state, name)
        if has_teams:
            valid &= xp.all(_is_nonneg_finite_f64(value, xp=xp))
        else:
            valid &= xp.all(xp.isfinite(value)) & xp.all(value >= 0)
    for name in EXTENDED_SIGNED_FIELDS:
        valid &= xp.all(xp.isfinite(getattr(state, name)))
    driven = (p.reaction_route_law != PASSIVE) & (p.reaction_route_law != PASSIVE_SATURABLE)
    if has_teams:
        return valid & xp.all(
            xp.where(driven, _is_nonneg_finite_f64(state.reaction_extent_fmol, xp=xp), True)
        )
    return valid & xp.all(xp.where(driven, state.reaction_extent_fmol >= 0, True))


def _extended_reactions_domain_valid(state, p, *, xp):
    has_teams = _has_collective_teams(p)
    valid = _extended_own_valid(state, p, xp=xp)
    rows = p.reaction_rows
    listed = _species_mask(rows, state.amount_increment.shape[0], xp=xp)
    finite = p.outside_active & ~p.reservoir
    for names, mask in ((CELL_FIELDS, p.active), (OUTSIDE_FIELDS, finite)):
        for name in names:
            value = getattr(state, name)
            where = mask if value.ndim == 1 else listed[:, None] & mask[None, :]
            if has_teams:
                valid &= xp.all(
                    xp.where(where, True, _float64_mag_bits_barrier(value, xp=xp) == xp.uint64(0))
                )
            else:
                valid &= xp.all(xp.where(where, True, value == 0))
    if has_teams:
        cells = _add_subnormal_zero_safe(
            p.amount_reference[rows], state.amount_increment[rows], xp=xp
        )
        nodes = _add_subnormal_zero_safe(
            p.extracellular_amount_reference[rows],
            state.extracellular_amount_increment[rows],
            xp=xp,
        )
        valid &= xp.all(xp.where(p.active[None, :], _is_pos_finite_f64(cells, xp=xp), True))
        valid &= xp.all(xp.where(finite[None, :], _is_pos_finite_f64(nodes, xp=xp), True))
        return valid
    cells = p.amount_reference[rows] + state.amount_increment[rows]
    nodes = p.extracellular_amount_reference[rows] + state.extracellular_amount_increment[rows]
    valid &= xp.all(xp.where(p.active[None, :], xp.isfinite(cells) & (cells > 0), True))
    valid &= xp.all(xp.where(finite[None, :], xp.isfinite(nodes) & (nodes > 0), True))
    return valid


def _extended_reactions_half_step(
    state,
    multiplier,
    h,
    p,
    *,
    xp=jnp,
    labels=None,
    volumes=None,
    active=None,
    outside_active=None,
    stages=False,
    motor_cw=None,
    external_signals=None,
):
    mod_kw = (
        dict(motor_cw=motor_cw, external_signals=external_signals)
        if _has_constitutive_modifiers(p)
        else {}
    )
    if labels is None:
        step = _extended_half_step_terms(
            state,
            multiplier,
            h,
            p,
            xp=xp,
            volumes=volumes,
            active=active,
            outside_active=outside_active,
            **mod_kw,
        )
    elif stages:
        step, gross, amounts = _extended_half_step_terms(
            state,
            multiplier,
            h,
            p,
            xp=xp,
            one_way=True,
            volumes=volumes,
            active=active,
            outside_active=outside_active,
            stages=True,
            **mod_kw,
        )
    else:
        step, gross = _extended_half_step_terms(
            state,
            multiplier,
            h,
            p,
            xp=xp,
            one_way=True,
            volumes=volumes,
            active=active,
            outside_active=outside_active,
            **mod_kw,
        )
    rows = p.reaction_rows
    n = p.active.shape[0]
    cell_rows, outside_rows = _split(step.written, n)
    cell_dn, outside_dn = _split(step.dn, n)
    cell_on, outside_on = _split(step.touched, n)

    has_teams = _has_collective_teams(p)

    def rows_update(full, written, values):
        old = full[rows]
        updated = _add_subnormal_zero_safe(old, values, xp=xp) if has_teams else (old + values)
        return set_rows(full, rows, xp.where(written, updated, old), xp=xp)

    def nodes_update(old, touched, values):
        updated = _add_subnormal_zero_safe(old, values, xp=xp) if has_teams else (old + values)
        return xp.where(touched, updated, old)

    heat, work = _split(step.heat, n), _split(step.work, n)
    standard, magnitude = _split(step.standard, n), _split(step.magnitude, n)
    route_on = (
        None
        if (active is None and outside_active is None)
        else (
            (multiplier > 0)
            & xp.concatenate(
                (
                    p.active if active is None else active,
                    (p.outside_active if outside_active is None else outside_active)
                    & ~p.reservoir,
                )
            )[
                xp.where(
                    p.reaction_route_outside,
                    n + p.reaction_route_node,
                    p.reaction_route_node,
                )
            ]
        )
    )
    new = state._replace(
        amount_increment=rows_update(state.amount_increment, cell_rows, cell_dn),
        extracellular_amount_increment=rows_update(
            state.extracellular_amount_increment, outside_rows, outside_dn
        ),
        reaction_extent_fmol=xp.where(
            multiplier > 0 if route_on is None else route_on,
            _add_subnormal_zero_safe(state.reaction_extent_fmol, step.extent, xp=xp)
            if has_teams
            else (state.reaction_extent_fmol + step.extent),
            state.reaction_extent_fmol,
        ),
        reaction_route_heat_pJ=xp.where(
            multiplier > 0 if route_on is None else route_on,
            _add_subnormal_zero_safe(state.reaction_route_heat_pJ, step.route_heat, xp=xp)
            if has_teams
            else (state.reaction_route_heat_pJ + step.route_heat),
            state.reaction_route_heat_pJ,
        ),
        reaction_produced_fmol=rows_update(
            state.reaction_produced_fmol,
            cell_rows,
            _pos_part_subnormal_safe(cell_dn, xp=xp) if has_teams else xp.maximum(cell_dn, 0.0),
        ),
        reaction_consumed_fmol=rows_update(
            state.reaction_consumed_fmol,
            cell_rows,
            _neg_part_subnormal_safe(cell_dn, xp=xp) if has_teams else xp.maximum(-cell_dn, 0.0),
        ),
        reaction_outside_produced_fmol=rows_update(
            state.reaction_outside_produced_fmol,
            outside_rows,
            _pos_part_subnormal_safe(outside_dn, xp=xp)
            if has_teams
            else xp.maximum(outside_dn, 0.0),
        ),
        reaction_outside_consumed_fmol=rows_update(
            state.reaction_outside_consumed_fmol,
            outside_rows,
            _neg_part_subnormal_safe(outside_dn, xp=xp)
            if has_teams
            else xp.maximum(-outside_dn, 0.0),
        ),
        reaction_dissipated_energy_pJ=nodes_update(
            state.reaction_dissipated_energy_pJ, cell_on, heat[0]
        ),
        reaction_outside_dissipated_energy_pJ=nodes_update(
            state.reaction_outside_dissipated_energy_pJ, outside_on, heat[1]
        ),
        reaction_work_pJ=nodes_update(state.reaction_work_pJ, cell_on, work[0]),
        reaction_outside_work_pJ=nodes_update(state.reaction_outside_work_pJ, outside_on, work[1]),
        reaction_standard_energy_pJ=nodes_update(
            state.reaction_standard_energy_pJ, cell_on, standard[0]
        ),
        reaction_outside_standard_energy_pJ=nodes_update(
            state.reaction_outside_standard_energy_pJ, outside_on, standard[1]
        ),
        reaction_energy_magnitude_pJ=nodes_update(
            state.reaction_energy_magnitude_pJ, cell_on, magnitude[0]
        ),
        reaction_outside_energy_magnitude_pJ=nodes_update(
            state.reaction_outside_energy_magnitude_pJ, outside_on, magnitude[1]
        ),
    )
    valid = step.valid & _extended_own_valid(new, p, xp=xp)
    if labels is None:
        return new, valid
    moves = _extended_one_way_moves(
        gross, multiplier, h, p, labels, xp=xp, active=active, outside_active=outside_active
    )
    if not stages:
        return new, valid, moves
    return new, valid, moves, conversion_stages(gross, amounts, h, p, labels, xp=xp)


def _extended_one_way_moves(
    gross, multiplier, h, p, labels, *, xp=jnp, active=None, outside_active=None
):
    """Overflow-safe FR-89 counterpart of ``one_way_moves`` on large unidirectional fluxes."""
    net = _extended_network(p, multiplier, xp=xp, active=active, outside_active=outside_active)
    (f1, r1), (f2, r2), (f3, r3) = gross
    extreme_h = (h < 1e-290) | (h > 1e290)
    f_big = (f1 > 1e300) | (f2 > 1e300) | (f3 > 1e300) | extreme_h
    h_f_norm = xp.where(f_big, 0.0, h)
    forward = xp.where(
        f_big,
        (
            _barrier(h * xp.where(f_big, f1, 0.0), xp=xp)
            + _barrier(h * xp.where(f_big, f2, 0.0), xp=xp)
            + 4.0 * _barrier(h * xp.where(f_big, f3, 0.0), xp=xp)
        )
        / 6.0,
        h_f_norm
        * (xp.where(f_big, 0.0, f1) + xp.where(f_big, 0.0, f2) + 4.0 * xp.where(f_big, 0.0, f3))
        / 6.0,
    )
    r_big = (r1 > 1e300) | (r2 > 1e300) | (r3 > 1e300) | extreme_h
    h_r_norm = xp.where(r_big, 0.0, h)
    reverse = xp.where(
        r_big,
        (
            _barrier(h * xp.where(r_big, r1, 0.0), xp=xp)
            + _barrier(h * xp.where(r_big, r2, 0.0), xp=xp)
            + 4.0 * _barrier(h * xp.where(r_big, r3, 0.0), xp=xp)
        )
        / 6.0,
        h_r_norm
        * (xp.where(r_big, 0.0, r1) + xp.where(r_big, 0.0, r2) + 4.0 * xp.where(r_big, 0.0, r3))
        / 6.0,
    )
    consumed, produced = xp.maximum(-net.entry_nu, 0.0), xp.maximum(net.entry_nu, 0.0)
    if _has_collective_teams(p):
        use_f, h_fs, (f1_s, f2_s, f3_s), sh_f = _prepare_scaled_h_rates(h, (f1, f2, f3), xp=xp)
        fwd_q_s = _mod_barrier(
            (
                _mod_barrier(h_fs * f1_s, xp)
                + _mod_barrier(h_fs * f2_s, xp)
                + _mod_barrier(4.0 * _mod_barrier(h_fs * f3_s, xp), xp)
            )
            / 6.0,
            xp,
        )
        forward = xp.where(
            use_f, _unscale_f64_pow2(fwd_q_s, sh_f, xp=xp, _barrier_in=False), forward
        )
        use_r, h_rs, (r1_s, r2_s, r3_s), sh_r = _prepare_scaled_h_rates(h, (r1, r2, r3), xp=xp)
        rev_q_s = _mod_barrier(
            (
                _mod_barrier(h_rs * r1_s, xp)
                + _mod_barrier(h_rs * r2_s, xp)
                + _mod_barrier(4.0 * _mod_barrier(h_rs * r3_s, xp), xp)
            )
            / 6.0,
            xp,
        )
        reverse = xp.where(
            use_r, _unscale_f64_pow2(rev_q_s, sh_r, xp=xp, _barrier_in=False), reverse
        )
        u0 = xp.uint64(0)
        u_mag = xp.uint64(_F64_MAG_MASK)
        u_thresh = xp.uint64(_F64_SMALL_CHANGE_THRESH_BITS)
        raw_fwd, raw_rev = _mod_barrier(
            (_float64_raw_bits(forward, xp=xp), _float64_raw_bits(reverse, xp=xp)), xp
        )
        mag_fwd = raw_fwd & u_mag
        mag_rev = raw_rev & u_mag
        fwd_small = (mag_fwd != u0) & (mag_fwd < u_thresh)
        rev_small = (mag_rev != u0) & (mag_rev < u_thresh)
        fwd_norm = xp.where(fwd_small, 0.0, forward)
        rev_norm = xp.where(rev_small, 0.0, reverse)
        fwd_sm_s, rev_sm_s = _scale_f64_256_vals(
            (xp.where(fwd_small, forward, 0.0), xp.where(rev_small, reverse, 0.0)), xp=xp
        )
        taken_norm = _scatter_entries(
            consumed * fwd_norm[:, None] + produced * rev_norm[:, None],
            net.entry_row,
            net.node,
            net.rows,
            net.size,
            xp=xp,
        )
        made_norm = _scatter_entries(
            produced * fwd_norm[:, None] + consumed * rev_norm[:, None],
            net.entry_row,
            net.node,
            net.rows,
            net.size,
            xp=xp,
        )
        taken_sm_s = _scatter_entries(
            consumed * fwd_sm_s[:, None] + produced * rev_sm_s[:, None],
            net.entry_row,
            net.node,
            net.rows,
            net.size,
            xp=xp,
        )
        made_sm_s = _scatter_entries(
            produced * fwd_sm_s[:, None] + consumed * rev_sm_s[:, None],
            net.entry_row,
            net.node,
            net.rows,
            net.size,
            xp=xp,
        )
        u_shift = xp.uint64(_F64_QUAD_SCALE_EXP)
        taken_small = _unscale_f64_pow2(taken_sm_s, u_shift, xp=xp)
        made_small = _unscale_f64_pow2(made_sm_s, u_shift, xp=xp)
        taken = _add_subnormal_zero_safe(taken_norm, taken_small, xp=xp)
        made = _add_subnormal_zero_safe(made_norm, made_small, xp=xp)
        label_rows, arrival = labels
        match = p.reaction_rows[None, :] == xp.asarray(label_rows)[:, None]  # [m, network rows]
        own, at = xp.any(match, axis=1)[:, None], xp.argmax(match, axis=1)
        out = xp.where(own, taken[at], 0.0)
        into = _mul_subnormal_safe(
            arrival[:, :, None], xp.where(own, made[at], 0.0)[:, None, :], xp=xp
        )
        return out, into, ()
    taken = consumed * forward[:, None] + produced * reverse[:, None]
    made = produced * forward[:, None] + consumed * reverse[:, None]
    taken = _scatter_entries(taken, net.entry_row, net.node, net.rows, net.size, xp=xp)
    made = _scatter_entries(made, net.entry_row, net.node, net.rows, net.size, xp=xp)
    label_rows, arrival = labels
    match = p.reaction_rows[None, :] == xp.asarray(label_rows)[:, None]  # [m, network rows]
    own, at = xp.any(match, axis=1)[:, None], xp.argmax(match, axis=1)
    out = xp.where(own, taken[at], 0.0)
    return out, arrival[:, :, None] * xp.where(own, made[at], 0.0)[:, None, :], ()


def _extended_stage_report(
    state, control, p, dt, volumes=None, *, motor_cw=None, external_signals=None
):
    multiplier = np.asarray(control.reaction_multiplier)
    mod_kw = _constitutive_modifier_kwargs(p, motor_cw, external_signals)
    step = _extended_half_step_terms(
        state, multiplier, 0.5 * dt, p, xp=np, volumes=volumes, **mod_kw
    )
    net = _extended_network(p, multiplier, xp=np, volumes=volumes)
    n = node_amounts(state, p, xp=np)
    buf = _extended_buffer_context(state, net, p, xp=np)
    if buf is None:
        _, gross = _extended_route_rates(n, net, p, xp=np, include_consumption=False, **mod_kw)
        denom = np.where((n > 0.0) & np.isfinite(n), n, 1.0)
    else:
        effective, h_mM, _ = _free_proton_amounts(n, buf, net, xp=np)
        _, gross = _extended_route_rates(
            effective, net, p, xp=np, include_consumption=False, **mod_kw
        )
        safe_vol = np.where(net.mask, net.volume, 1.0)
        positive_h = buf.buffered & (h_mM > 0.0)
        safe_h = np.where(positive_h, h_mM, 1.0)
        dh_dh = rapid_proton_buffer.free_per_total(safe_h, buf.binder_mM, buf.k_mM[:, None], xp=np)
        eff_proton_fmol = np.where(positive_h, safe_vol * safe_h / dh_dh, 1.0)
        safe_n = np.where((n > 0.0) & np.isfinite(n), n, 1.0)
        denom = np.where(
            buf.has_proton_row[:, None] & positive_h[None, :],
            np.minimum(safe_n, eff_proton_fmol[None, :]),
            safe_n,
        )
    load = _h_consumption_load(net, gross[0], gross[1], denom, 1.0, xp=np)
    largest_load = float(np.max(load, initial=0.0))
    largest_rho = float(np.max(_spectral_bound(net, gross[0], gross[1], denom, xp=np), initial=0.0))
    limit_rate = max(largest_load, 0.5 * largest_rho)
    return dict(
        max_hL=float(step.max_hl),
        max_h_rho=float(step.max_h_rho),
        admitted=bool(step.max_hl <= THETA and step.max_h_rho <= THETA_STAB),
        valid=bool(step.valid),
        start_rate_per_s=largest_load,
        start_rho_per_s=largest_rho,
        admissible_dt_at_start_s=math.inf if limit_rate == 0.0 else 1.0 / limit_rate,
    )


def _modifier_signature_part(declaration):
    """Static structural batch-signature contribution of constitutive modifiers (empty tuple when
    no constitutive modifiers or team ensembles are declared, preserving exact FR-89 signatures)."""
    if not (
        declaration.collective_teams
        or declaration.workload_classes
        or declaration.motor_shaft_count is not None
        or any(r.modifiers for r in declaration.reactions)
    ):
        return ()

    def shift_sig(sh):
        return (
            sh.kind,
            sh.species,
            sh.species_den,
            sh.signal_id,
            sh.sensor_bound_species,
            sh.sensor_free_species,
            sh.proton_species,
        )

    def ens_sig(ens):
        return (
            ens.id,
            _ensemble_mean_channel(ens),
            tuple(
                (
                    t.id,
                    tuple(sorted(sp for sp, _ in t.species_weights)),
                    tuple(shift_sig(s) for s in t.shifts),
                )
                for t in ens.teams
            ),
            tuple(shift_sig(s) for s in ens.shared_shifts),
            tuple(shift_sig(s) for s in ens.logit_shifts),
        )

    def mod_sig(m):
        if m.kind == MOD_COLLECTIVE_TEAM:
            return (
                m.kind,
                m.mode,
                m.channel,
                tuple(sorted(ch for ch, _ in m.weights)),
                None if m.inline_ensemble is None else ens_sig(m.inline_ensemble),
            )
        if m.kind == MOD_WORKLOAD_COMPETITION:
            if m.class_id is not None:
                return (m.kind, "class", m.class_id)
            return (m.kind, "inline", tuple((t.species, t.cofactor) for t in m.terms))
        if m.kind == MOD_RATIONAL_ACTIVITY:
            return (m.kind, m.channel, m.mode)
        if m.kind == MOD_POWER_BINDING:
            return (m.kind, m.species)
        if m.kind == MOD_DISCRETE_MOTOR_GATE:
            return (m.kind, m.shaft, m.mode)
        return (m.kind, tuple(t.species for t in m.precursors))

    return (
        (
            "constitutive_modifiers",
            tuple(ens_sig(e) for e in declaration.collective_teams),
            tuple(
                (wc.id, tuple((t.species, t.cofactor) for t in wc.terms))
                for wc in declaration.workload_classes
            ),
            declaration.motor_shaft_count,
            tuple(tuple(mod_sig(m) for m in r.modifiers) for r in declaration.reactions),
        ),
    )


def export_extended_reaction_graph(declaration_or_spec, spec=None):
    """Read-only declarative export of an extended ``cells.operator.local_species_reactions@1``
    reaction graph for downstream fused GPU/CPU graph compilers.

    Returns a fresh, JSON-serializable dictionary containing normalized species indexing,
    stoichiometry, standard thermodynamics (``delta_g_standard_RT``, ``log_k_eq``, Haldane
    ``gamma0``, ``affinity_share``), molecularity and validated ``lumped_elementary_witness``
    metadata, all constitutive modifier declarations with resolved integer indices, and route
    mappings—without exposing private internal layout arrays or mutating ``declaration``.
    """
    if spec is None and type(declaration_or_spec) is not Reactions:
        spec = declaration_or_spec
    declaration = _unwrap_declaration(declaration_or_spec)
    info = _collect_modifier_structure(declaration)
    row = info["row"]
    mu_by_name = {s.identity.id: float(s.standard_mu_RT) for s in declaration.species}
    log_c0 = math.log(declaration.standard_concentration_mM)
    valence = None
    cell_index = None
    outside_index = None
    if spec is not None and hasattr(spec, "model"):
        m = spec.model
        valence = dict(zip(m.species_ids, m.valence, strict=True))
        cell_index = {c.id: i for i, c in enumerate(m.cells)}
        outside_index = {c.id: i for i, c in enumerate(m.extracellular)}

    species_out = [
        {
            "index": i,
            "id": s.identity.id,
            "standard_mu_RT": float(s.standard_mu_RT),
            "moieties": dict(sorted(moiety_counts(s).items())),
            "counter_ion": bool(s.counter_ion),
            "valence": int(valence[s.identity.id]) if valence is not None else None,
        }
        for i, s in enumerate(declaration.species)
    ]

    def _export_shift(sh, stage):
        d = _team_shift_to_dict(sh)
        d["stage"] = stage
        if sh.species is not None:
            d["species_index"] = row[sh.species]
        if sh.species_den is not None:
            d["species_den_index"] = row[sh.species_den]
        if sh.signal_id is not None:
            d["signal_index"] = info["ext_index"][sh.signal_id]
        if sh.sensor_bound_species is not None:
            d["proton_sensor"]["sensor_bound_index"] = row[sh.sensor_bound_species]
            d["proton_sensor"]["sensor_free_index"] = row[sh.sensor_free_species]
            d["proton_sensor"]["proton_index"] = row[sh.proton_species]
        return d

    teams_out = []
    for e_idx, ens in enumerate(info["ensembles"]):
        mch = info["mean_channels"][e_idx]
        teams_out.append(
            {
                "index": e_idx,
                "id": ens.id,
                "team_gain": float(ens.team_gain),
                "mixture": [[float(v) for v in r_mix] for r_mix in ens.mixture],
                "mean_channel": mch,
                "mean_channel_index": info["channel_index"][mch],
                "teams": [
                    {
                        "id": t.id,
                        "team_index": info["team_index"][t.id],
                        "channel_index": info["channel_index"][t.id],
                        "abundance": float(t.abundance),
                        "rest_logit": float(t.rest_logit),
                        "site_logit": float(t.site_logit),
                        "setpoint": float(t.setpoint),
                        "total_scale_mM": float(t.total_scale_mM),
                        "species_weights": [
                            {"species": sp, "species_index": row[sp], "weight": float(w)}
                            for sp, w in sorted(t.species_weights, key=lambda item: item[0])
                        ],
                        "shifts": [_export_shift(sh, "local") for sh in t.shifts],
                    }
                    for t in ens.teams
                ],
                "shared_shifts": [_export_shift(sh, "shared") for sh in ens.shared_shifts],
                "logit_shifts": [_export_shift(sh, "logit") for sh in ens.logit_shifts],
            }
        )

    wc_out = [
        {
            "index": wi,
            "id": wid,
            "budget": float(budget),
            "half": float(half),
            "terms": [
                {
                    "species": t.species,
                    "species_index": row[t.species],
                    "demand": float(t.demand),
                    "cofactor": t.cofactor,
                    "cofactor_index": row[t.cofactor] if t.cofactor is not None else None,
                }
                for t in terms
            ],
        }
        for wi, (wid, budget, half, terms) in enumerate(info["wc_list"])
    ]

    ext_out = [
        {"index": i, "id": sig_id, "default_value": float(dv)}
        for i, (sig_id, dv) in enumerate(info["ext_signals"])
    ]

    rxn_index = {r.id: i for i, r in enumerate(declaration.reactions)}
    reactions_out = []
    max_lhs = 0
    max_rhs = 0
    all_mod_kinds = set()
    n_witnessed = 0
    for r_idx, r in enumerate(declaration.reactions):
        reactants_dict = dict(r.reactants)
        products_dict = dict(r.products)
        alpha = sum(int(c) for _, c in r.reactants)
        beta = sum(int(c) for _, c in r.products)
        max_lhs = max(max_lhs, alpha)
        max_rhs = max(max_rhs, beta)
        touched = sorted({row[s] for s in (*reactants_dict, *products_dict)})
        names = [s.identity.id for s in declaration.species]
        net_stoich = []
        dg0_terms = []
        for s_i in touched:
            sp = names[s_i]
            nu = int(products_dict.get(sp, 0)) - int(reactants_dict.get(sp, 0))
            if nu != 0:
                net_stoich.append({"species": sp, "species_index": s_i, "nu": nu})
                dg0_terms.append(float(nu) * mu_by_name[sp])
        dg0 = math.fsum(dg0_terms)
        sat_dict = dict(r.saturation_map)
        gamma0 = 0.0
        if r.law == PASSIVE_SATURABLE_LAW:
            log_k_shift = math.fsum(
                (float(products_dict.get(names[s_i], 0)) - float(reactants_dict.get(names[s_i], 0)))
                * (math.log(sat_dict[names[s_i]]) - log_c0)
                for s_i in touched
                if names[s_i] in sat_dict
            )
            gamma0 = (dg0 + log_k_shift) / float(r.affinity_share)
        if r.law == PASSIVE_LAW:
            rate_key = "forward_rate_per_s"
        elif r.law == MASS_ACTION:
            rate_key = "rate_constant"
        else:
            rate_key = CATALYTIC_RATE if r.catalyst is not None else MAX_RATE

        mods_out = []
        for m_pos, m in enumerate(r.modifiers):
            all_mod_kinds.add(m.kind)
            md = _modifier_to_dict(m)
            if m.kind == MOD_COLLECTIVE_TEAM:
                if m.mode == "weighted":
                    md["weighted_index"] = info["wt_map"][(r.id, m_pos)]
                    md["team_indices"] = {
                        ch: info["team_index"][ch]
                        for ch, _ in sorted(m.weights, key=lambda item: item[0])
                    }
                else:
                    md["channel_index"] = info["channel_index"][m.channel]
            elif m.kind == MOD_WORKLOAD_COMPETITION:
                md["workload_class_index"] = (
                    info["wc_by_id"][m.class_id]
                    if m.class_id is not None
                    else info["inline_wc_map"][(r.id, m_pos)]
                )
            elif m.kind == MOD_RATIONAL_ACTIVITY:
                md["channel_index"] = info["channel_index"][m.channel]
            elif m.kind == MOD_POWER_BINDING:
                md["species_index"] = row[m.species]
            elif m.kind == MOD_PRECURSOR_RENEWAL:
                md["precursor_group_index"] = info["pr_map"][(r.id, m_pos)]
                for p_d, p_t in zip(md["precursors"], m.precursors, strict=True):
                    p_d["species_index"] = row[p_t.species]
            mods_out.append(md)

        witness_out = None
        if r.lumped_elementary_witness is not None:
            n_witnessed += 1
            w = r.lumped_elementary_witness
            obs_max = max(
                max(sum(c for _, c in st.reactants), sum(c for _, c in st.products))
                for st in w.steps
            )
            w_steps = []
            w_dgs = []
            for st in w.steps:
                st_dg = (
                    float(st.standard_delta_g_RT)
                    if st.standard_delta_g_RT is not None
                    else -math.log(float(st.equilibrium_constant))
                )
                w_dgs.append(st_dg)
                w_steps.append(
                    {
                        "id": st.id,
                        "reactants": [
                            {
                                "species": sp,
                                "species_index": row.get(sp),
                                "count": int(c),
                            }
                            for sp, c in sorted(st.reactants, key=lambda item: item[0])
                        ],
                        "products": [
                            {
                                "species": sp,
                                "species_index": row.get(sp),
                                "count": int(c),
                            }
                            for sp, c in sorted(st.products, key=lambda item: item[0])
                        ],
                        "standard_delta_g_RT": st_dg,
                        "equilibrium_constant": (
                            float(st.equilibrium_constant)
                            if st.equilibrium_constant is not None
                            else None
                        ),
                    }
                )
            witness_out = {
                "max_elementary_molecularity": int(w.max_elementary_molecularity),
                "observed_max_elementary_molecularity": int(obs_max),
                "intermediates": list(w.intermediates),
                "total_delta_g_standard_RT": float(math.fsum(w_dgs)),
                "steps": w_steps,
            }

        reactions_out.append(
            {
                "index": r_idx,
                "id": r.id,
                "law": r.law,
                "kind": r.kind,
                "sites": {k: v if v == "all" else list(v) for k, v in r.sites},
                "reactants": [
                    {"species": sp, "species_index": row[sp], "count": int(c)}
                    for sp, c in sorted(r.reactants, key=lambda item: item[0])
                ],
                "products": [
                    {"species": sp, "species_index": row[sp], "count": int(c)}
                    for sp, c in sorted(r.products, key=lambda item: item[0])
                ],
                "net_stoichiometry": net_stoich,
                "reactant_molecularity": int(alpha),
                "product_molecularity": int(beta),
                "max_side_molecularity": int(max(alpha, beta)),
                "thermodynamics": {
                    "delta_g_standard_RT": float(dg0),
                    "log_k_eq": float(-dg0),
                    "gamma0": float(gamma0),
                    "affinity_share": int(r.affinity_share),
                    "thermodynamically_neutral_modifiers": r.law in PASSIVE_LAWS,
                },
                "kinetics": {
                    "rate_constant": float(r.rate_constant),
                    "rate_key": rate_key,
                    "catalyst": r.catalyst,
                    "catalyst_index": row[r.catalyst] if r.catalyst is not None else None,
                    "saturation_mM": (
                        {
                            sp: float(v)
                            for sp, v in sorted(r.saturation_map, key=lambda item: item[0])
                        }
                        if r.law == PASSIVE_SATURABLE_LAW
                        else r.saturation_mM
                    ),
                    "denominator": r.denominator,
                },
                "factors": [
                    {
                        "law": f.law,
                        "species": f.species,
                        "species_index": row[f.species],
                        "half_saturation_mM": float(f.half_saturation_mM),
                        "hill_coefficient": float(f.hill_coefficient),
                        "basal_fraction": float(f.basal_fraction),
                    }
                    for f in r.factors
                ],
                "modifiers": mods_out,
                "lumped_elementary_witness": witness_out,
            }
        )

    routes_out = [
        {
            "index": j,
            "reaction_id": rt.reaction,
            "reaction_index": rxn_index[rt.reaction],
            "kind": rt.kind,
            "node": rt.node,
            "node_index": (
                cell_index[rt.node]
                if (rt.kind == "cell" and cell_index is not None)
                else outside_index[rt.node]
                if (rt.kind == "outside" and outside_index is not None)
                else None
            ),
        }
        for j, rt in enumerate(declaration.routes)
    ]

    return {
        "schema_version": 1,
        "law": declaration.law,
        "standard_concentration_mM": float(declaration.standard_concentration_mM),
        "max_molecularity_cap": int(EXTENDED_MAX_MOLECULARITY),
        "species": species_out,
        "collective_teams": teams_out,
        "workload_classes": wc_out,
        "external_signals": ext_out,
        "motor_shaft_count": int(info["n_shafts"]),
        "motor_default_cw": [int(v) for v in info["motor_default_cw"]],
        "reactions": reactions_out,
        "routes": routes_out,
        "summary": {
            "n_species": len(species_out),
            "n_reactions": len(reactions_out),
            "n_routes": len(routes_out),
            "max_reactant_molecularity": int(max_lhs),
            "max_product_molecularity": int(max_rhs),
            "modifier_kinds": sorted(all_mod_kinds),
            "n_witnessed_reactions": int(n_witnessed),
        },
    }


class ExtendedLocalSpeciesReactions(LocalSpeciesReactions):
    """FR-89 static subclass of ``LocalSpeciesReactions`` dispatched ONLY when a model declares
    ``cells.species_reaction.reversible_saturable_detailed_balance@1``. Keeps legacy
    ``LocalSpeciesReactions`` (``OPERATORS[LAW_ID]``) bit-for-bit untouched for D148
    static-absence across all legacy and non-FR-89 FR-84 Phase 2b worlds."""

    STATE_AXES = EXTENDED_STATE_AXES
    LAYOUT_FIELDS = EXTENDED_LAYOUT_FIELDS
    READOUT_COLUMNS = EXTENDED_READOUT_COLUMNS
    OBSERVATION_AXES = {
        **LocalSpeciesReactions.OBSERVATION_AXES,
        "reaction_dissipation_rate_pJ_per_s": ("reaction_route",),
    }
    UNITS = {
        **LocalSpeciesReactions.UNITS,
        "reaction_route_heat_pJ": "pJ",
        "reaction_dissipation_rate_pJ_per_s": "pJ/s",
    }
    RECORD_KINDS = {
        **LocalSpeciesReactions.RECORD_KINDS,
        "reaction_route_heat_pJ": "cumulative",
        "reaction_dissipation_rate_pJ_per_s": "rate",
    }

    def export_extended_reaction_graph(self, declaration_or_spec, spec=None):
        """Return a read-only JSON-serializable descriptor of the extended reaction graph."""
        return export_extended_reaction_graph(declaration_or_spec, spec=spec)

    def batch_signature(self, declaration):
        return (
            *super().batch_signature(declaration),
            tuple(
                (
                    r.affinity_share,
                    r.denominator,
                    tuple(sorted(sp for sp, _ in r.saturation_map)),
                    tuple(f.basal_fraction > 0.0 for f in r.factors),
                )
                for r in declaration.reactions
            ),
            *_modifier_signature_part(declaration),
        )

    def working_size(self, spec):
        x, s = spec.execution, len(spec.model.species_ids)
        (declaration,) = (d for op, d, _ in composite_spec.entries(spec) if op.LAW_ID == LAW_ID)
        count = len(declaration.routes)
        return 8 * ((4 * s + 8) * (x.capacity + x.extracellular_capacity) + 2 * count)

    def fixed_working_size(self, spec):
        x = spec.execution
        (declaration,) = (d for op, d, _ in composite_spec.entries(spec) if op.LAW_ID == LAW_ID)
        k, count = len(declaration.species), len(declaration.routes)
        nodes = x.capacity + x.extracellular_capacity
        if not count:
            return 8 * nodes
        entry_width = _entry_width(declaration.reactions)
        width = max((len(r.factors) for r in declaration.reactions), default=0)
        by_id = {r.id: r for r in declaration.reactions}
        factors = sum(len(by_id[route.reaction].factors) for route in declaration.routes)
        base = 2 * k + 1 + nodes + count * (5 * entry_width + 5 * width + 19) + factors
        info = _collect_modifier_structure(declaration)
        n_mod = len(info["mod_instances"])
        if n_mod == 0:
            return 8 * base
        w_mod = max((len(slots) for slots in info["route_mod_lists"]), default=0)
        n_teams = len(info["all_teams"])
        n_ens = len(info["ensembles"])
        w_tw = max((len(t.species_weights) for _, t in info["all_teams"]), default=0)
        n_shift = len(info["shifts"])
        n_wt = len(info["wt_list"])
        n_wc = len(info["wc_list"])
        t_wc = max((len(terms) for _, _, _, terms in info["wc_list"]), default=0)
        n_pr = len(info["pr_list"])
        t_pr = max((len(pre) for pre in info["pr_list"]), default=0)
        mod_entries = (
            count * w_mod
            + 6 * n_mod
            + n_teams * (3 * w_tw + 5 + n_teams + n_ens + n_shift + n_wt)
            + 12 * n_shift
            + n_wc * (2 + 4 * t_wc)
            + n_pr * (5 * t_pr)
            + info["n_shafts"]
            + len(info["ext_signals"])
        )
        return 8 * (base + mod_entries)

    def summary(self, spec, declaration, schedule, history):
        out = super().summary(spec, declaration, schedule, history)
        out["reaction_step"] = (
            "SSPRK(3,3) half-steps under h max L <= 1/2 and O(entries) spectral bound "
            "h max rho_bound <= 1, exact dG* bookings with buffered divided potentials and "
            "per-route heat attribution"
        )
        return out

    def initial_values(self, spec, declaration, schedule, inner_state, inner_layout):
        return bind_extended(spec, declaration)

    def half_step(
        self,
        state,
        h,
        control,
        p,
        *,
        xp,
        labels=None,
        view=None,
        stages=False,
        motor_cw=None,
        external_signals=None,
    ):
        m = control.reaction_multiplier
        if view is None:
            volumes, active = None, None
        else:
            volumes = (
                None
                if (view.volume is p.volume and view.extracellular_volume is p.extracellular_volume)
                else (view.volume, view.extracellular_volume)
            )
            active = None if view.active is p.active else view.active
        mod_kw = _constitutive_modifier_kwargs(p, motor_cw, external_signals)
        if labels is None:
            return _extended_reactions_half_step(
                state, m, h, p, xp=xp, volumes=volumes, active=active, **mod_kw
            )
        if stages:
            return _extended_reactions_half_step(
                state,
                m,
                h,
                p,
                xp=xp,
                labels=labels,
                volumes=volumes,
                active=active,
                stages=True,
                **mod_kw,
            )
        return _extended_reactions_half_step(
            state, m, h, p, xp=xp, labels=labels, volumes=volumes, active=active, **mod_kw
        )

    def rate_checks(self, state, control, p, valid, *, xp):
        return valid & _extended_reactions_domain_valid(state, p, xp=xp)

    def domain_valid(self, state, p, valid, *, xp):
        own = _extended_reactions_domain_valid(state, p, xp=xp)
        return own if valid is None else valid & own

    def observe(
        self,
        row,
        state,
        control,
        p,
        view,
        model,
        spec,
        *,
        motor_cw=None,
        external_signals=None,
    ):
        columns = {k: getattr(state, k) for k in self.STATE_AXES}
        multiplier = np.asarray(control.reaction_multiplier)
        active = row_active(self, view, model)
        outside_active = row_outside_active(self, view, model)
        net = _extended_network(
            p,
            multiplier,
            xp=np,
            volumes=row_volumes(self, view, model),
            active=active,
            outside_active=outside_active,
        )
        n = node_amounts(state, p, xp=np, active=active, outside_active=outside_active)
        buf = _extended_buffer_context(state, net, p, xp=np)
        if buf is not None:
            n, _, _ = _free_proton_amounts(n, buf, net, xp=np)
        has_mods = _has_constitutive_modifiers(p)
        mod_kw = _constitutive_modifier_kwargs(p, motor_cw, external_signals)
        if has_mods:
            rates, gross, mod_valid = _extended_route_rates(
                n, net, p, xp=np, include_consumption=False, return_mod_valid=True, **mod_kw
            )
            if not bool(mod_valid):
                raise ConfigError(
                    f"{LAW_ID}: invalid constitutive modifier runtime inputs or non-finite "
                    "modifier evaluation in observe"
                )
        else:
            rates, gross = _extended_route_rates(n, net, p, xp=np, include_consumption=False)
        rate = np.asarray(rates.rate)
        forward, reverse = np.asarray(gross[0]), np.asarray(gross[1])
        passive_mask = (
            net.passive
            if (active is None and outside_active is None)
            else (net.passive & net.mask[net.node])
        )
        affinity = np.where(passive_mask, np.asarray(rates.affinity), 0.0)
        if not (
            np.all(np.isfinite(rate))
            and np.all(np.isfinite(forward))
            and np.all(np.isfinite(reverse))
            and np.all(np.isfinite(affinity))
        ):
            raise NumericalError(
                f"{LAW_ID}: non-finite reaction rate, unidirectional flux, or affinity in observe"
            )
        columns["reaction_rate_fmol_per_s"] = rate
        columns["reaction_affinity_RT"] = affinity
        active_passive = net.passive & net.on
        diss = np.where(
            active_passive,
            _safe_scale_product(
                np.broadcast_to(net.RT, rate.shape),
                np.where(active_passive, rate, 0.0),
                np.where(active_passive, affinity, 0.0),
                xp=np,
            ),
            0.0,
        )
        if not np.all(np.isfinite(diss)):
            raise NumericalError(f"{LAW_ID}: non-finite reaction dissipation rate in observe")
        columns["reaction_dissipation_rate_pJ_per_s"] = diss
        return columns


EXTENDED_OPERATOR = check_declarations(ExtendedLocalSpeciesReactions)()


def uses_dormant_outside_active(model) -> bool:
    """True iff ``cells.operator.moving_slot_division@1`` is declared beside
    ``cells.operator.local_species_reactions@1``, enabling view-masked ``outside_active`` without
    altering legacy, FR-89, or FR-90/partition worlds (D148 static absence)."""
    return any(
        getattr(decl, "law", None) == "cells.operator.moving_slot_division@1"
        for decl in getattr(model, "operators", ())
    )


_DORMANT_SCOPED_READS = {
    "volume": Read("current", "split"),
    "extracellular_volume": Read("current", "split", scoped=True),
    "active": (Read("current", "split"), Read("reference", "end")),
    "outside_active": (Read("current", "split"), Read("reference", "end")),
    "extracellular_amount_reference": Read("reference", "split", scoped=True),
}


class DormantLocalSpeciesReactions(LocalSpeciesReactions):
    """Static subclass dispatched ONLY beside ``cells.operator.moving_slot_division@1``."""

    CONFLICTS_VIEW = ()
    VIEW_READS = ("volume", "extracellular_volume", "active", "outside_active")
    SCOPED_READS = _DORMANT_SCOPED_READS

    def half_step(self, state, h, control, p, *, xp, labels=None, view=None, stages=False):
        m = control.reaction_multiplier
        if view is None:
            volumes, active, outside_active = None, None, None
        else:
            volumes = (
                None
                if (view.volume is p.volume and view.extracellular_volume is p.extracellular_volume)
                else (view.volume, view.extracellular_volume)
            )
            active = None if view.active is p.active else view.active
            outside_active = (
                None if view.outside_active is p.outside_active else view.outside_active
            )
        if labels is None:
            return reactions_half_step(
                state, m, h, p, xp=xp, volumes=volumes, active=active, outside_active=outside_active
            )
        if stages:
            return reactions_half_step(
                state,
                m,
                h,
                p,
                xp=xp,
                labels=labels,
                volumes=volumes,
                active=active,
                outside_active=outside_active,
                stages=True,
            )
        return reactions_half_step(
            state,
            m,
            h,
            p,
            xp=xp,
            labels=labels,
            volumes=volumes,
            active=active,
            outside_active=outside_active,
        )

    def observe(self, row, state, control, p, view, model, spec):
        columns = {k: getattr(state, k) for k in self.STATE_AXES}
        multiplier = np.asarray(control.reaction_multiplier)
        active = row_active(self, view, model)
        outside_active = row_outside_active(self, view, model)
        net = network(
            p,
            multiplier,
            xp=np,
            volumes=row_volumes(self, view, model),
            active=active,
            outside_active=outside_active,
        )
        n = node_amounts(state, p, xp=np, active=active, outside_active=outside_active)
        buf = _buffer_context(state, net, p, xp=np)
        if buf is not None:
            n, _, _ = _free_proton_amounts(n, buf, net, xp=np)
        rates = route_rates(n, net, p, xp=np)
        columns["reaction_rate_fmol_per_s"] = np.asarray(rates.rate)
        passive = (
            net.passive
            if (active is None and outside_active is None)
            else (net.passive & net.mask[net.node])
        )
        columns["reaction_affinity_RT"] = np.where(passive, rates.affinity, 0.0)
        return columns


class DormantExtendedLocalSpeciesReactions(ExtendedLocalSpeciesReactions):
    """Static FR-89 subclass dispatched ONLY beside ``cells.operator.moving_slot_division@1``."""

    CONFLICTS_VIEW = ()
    VIEW_READS = ("volume", "extracellular_volume", "active", "outside_active")
    SCOPED_READS = _DORMANT_SCOPED_READS

    def half_step(
        self,
        state,
        h,
        control,
        p,
        *,
        xp,
        labels=None,
        view=None,
        stages=False,
        motor_cw=None,
        external_signals=None,
    ):
        m = control.reaction_multiplier
        if view is None:
            volumes, active, outside_active = None, None, None
        else:
            volumes = (
                None
                if (view.volume is p.volume and view.extracellular_volume is p.extracellular_volume)
                else (view.volume, view.extracellular_volume)
            )
            active = None if view.active is p.active else view.active
            outside_active = (
                None if view.outside_active is p.outside_active else view.outside_active
            )
        mod_kw = _constitutive_modifier_kwargs(p, motor_cw, external_signals)
        if labels is None:
            return _extended_reactions_half_step(
                state,
                m,
                h,
                p,
                xp=xp,
                volumes=volumes,
                active=active,
                outside_active=outside_active,
                **mod_kw,
            )
        if stages:
            return _extended_reactions_half_step(
                state,
                m,
                h,
                p,
                xp=xp,
                labels=labels,
                volumes=volumes,
                active=active,
                outside_active=outside_active,
                stages=True,
                **mod_kw,
            )
        return _extended_reactions_half_step(
            state,
            m,
            h,
            p,
            xp=xp,
            labels=labels,
            volumes=volumes,
            active=active,
            outside_active=outside_active,
            **mod_kw,
        )


DORMANT_OPERATOR = check_declarations(DormantLocalSpeciesReactions)()
DORMANT_EXTENDED_OPERATOR = check_declarations(DormantExtendedLocalSpeciesReactions)()


# Static subclass variant surfaced ONLY by cells.registry.declarations (cells.declarations@3);
# runtime LocalSpeciesReactions / EXTENDED_OPERATOR declarations stay minimal per world for
# exact D148 static-absence (0-diff jaxprs).
LocalSpeciesReactions.MANIFEST_VARIANTS = (ExtendedLocalSpeciesReactions,)
