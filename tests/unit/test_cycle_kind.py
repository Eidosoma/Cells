"""cells.kind.transporter@1's population axis: seam A's general layout (the kinds owner's design
statement 1, confirmed 18 November 2026, and its amendments).

Each claim with its plant (D187); every world is this file's own (no seam-A reference state):
- selection (§1): a declaration in version 1's form keeps today's structure entry, fields and hooks
  (planted: an entry that does not remove the axis's hooks); the general form, two populations on
  one patch and finite fuel under the neutral law take the population axis; each entry writes
  back in the form it was declared in;
- the general parse refuses with its reason (unknown host, orientation, roles, valence, ranges,
  held rows, fuel kinds, a charged held row (Q4), duplicate IDs), and admits chemistry at P (K3;
  refused before it, as Q3);
- the layouts agree (condition 2): at the start, the probe's x, S, J+, J-, J, heat, work, charge
  and conductance, and the proton law's step terms; over steps (@3's own IMEX step on the host, the
  runner's checked step for a declared tableau, without its compile), the cycles, amounts, supply,
  heat and work, within bounds derived from the two evaluations' rounding whose X and one-way
  scale are read from the probe at both ends, for the neutral world and the charged one (planted:
  one side's capacity 1e-9 larger, refused); the compiled path's agreement is FR-4's quick world,
  the kinds owner's evidence, and §10's composed world runs compiled in
  tests/unit/test_cycle_kind_runs.py;
- N = b: the role moves from the outside node, the free energy's voltage term turns with it;
- the probe is the run's own arithmetic: its rates are the rates hook's, J = J+ - J-, heat,
  rows, current, and its conductance and material slopes against central differences;
- the guard (§5.2): factored and diagram populations give G <= 0 exactly at every draw; an honest
  net-flow law stays within the allowance at states down to equilibrium, and so does one booked in
  a cycle basis with a signed weight, whose mode runs against its own free energy at some states;
  an effective-charge net-flow law, the basis law with a wrong sign and a planted factored
  evaluation (S - 0.05) are refused;
- Wegscheider at the definition: a diagram whose constants are off by 1e-9 is refused;
- availability schedules (D228 item 5): `transporter_controls` parses, writes back and reads back
  to the same schedule, its breakpoint a step boundary; without the key there is no schedule and
  the change records are today's, by value and type; it is refused with its reason (an unknown or
  repeated population, a value outside [0, 1], a breakpoint past the horizon, the key on version
  1's layout); the held value is right-continuous (planted: a left-continuous read), J+ scales
  with it, and a breakpoint to 0 stops the cycles there, every ledger closing; in every kinetic
  form (neutral and charged factored, diagram, net flow) a held availability is the capacity
  times it, and 0 runs no cycle;
- four laws against their own rate equations (their section): the sodium-calcium exchange,
  ATP-driven transport of one species on held fuel, and two electroneutral symports. Each registered
  law meets its rate, its reversal, its stoichiometry and charge at both ends, detailed balance with
  a heat that is never negative, its work, its slopes and its domain against 60-digit decimals, and
  each planted law, layout or evaluation misses exactly its criteria; closed worlds' steps close
  every ledger forward and backward; the exchange's charge slope holds the step; their refusals,
  the pump at valence zero is version 1's law, a second law of a pathway on one patch, a salt that
  moves charge; a closure's free rows; a restart from the checkpoint file (the worlds are stepped in
  NumPy, and one evaluation is jitted: no world compiles);
- a law's own material bound (calcium step 5): the term is the sum over a population's moved rows at
  both ends, added over the populations at a row, and bounds the block of them all; it runs through
  a closure's derivative, leaves out held rows and held baths, and holds the step; a population
  whose law has none keeps its rows, and a world without one its fields; a row that version 1's
  proton buffer holds is refused;
- a current readout without a proton readout: a population's own current, in A;
- M2 (amendment 2): log, exp, expm1 and log1p within 1, 2, 4 and 2 ulp under jit on this device and
  in NumPy, against 60-digit decimals.
"""

import contextlib
import copy
import dataclasses
import functools
import math
from decimal import Decimal, localcontext
from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cells.definitions.specs import ConfigError, parse_spec
from cells.definitions.surface_pump_v3_spec import control_values
from cells.execution.errors import NumericalError
from cells.kinds import transporter
from cells.laws.electrochemistry import CHARGE_PER_FMOL, F, R
from cells.laws.cycles import forms
from cells.laws.cycles import electroneutral_symport_reversible_tanh as salt
from cells.laws.cycles import ion_rotary_step
from cells.laws.cycles import na_k_2anion_symport_reversible_tanh as nkcc
from cells.laws.cycles import sodium_calcium_exchange_symmetric_barrier as na_ca
from cells.laws.cycles.forms import CycleForm, FluxTerm, Saturation
from cells.laws.mechanics import overdamped_rotor as rotor_law
from cells.laws.pumps import atp_transporter_v2 as atp_pump
from cells.models import surface_pump_v3
from cells.registry import kind_registry
from cells.registry import laws as law_registry
from cells.registry.models import get_model
from tests.unit import test_cycle_forms as tf
from tests.unit import test_transporter_kind as tk
from validation.tissue import pump_water_fixtures as water_fixtures
from validation.tissue import surface_pump_v2_fixtures as calcium_fixtures

EPS = np.finfo(float).eps
U = EPS / 2


# ------------------------------------------------------------------ worlds and laws


def general(entry, *, role=None, n_end="a"):
    """A version-1 entry written in the general form (statement 1, §1's map)."""
    params = dict(
        stoichiometry=entry["stoichiometry"],
        km_role_mM=entry["km_role_mM"],
        km_atp_mM=entry["km_atp_mM"],
    )
    proton = entry["law"] == transporter.PROTON_LAW
    if proton:
        params |= dict(ph_ref=entry["fuel"]["ph_ref"], ph_band=entry["fuel"]["ph_band"])
    rows = entry["fuel"]["rows"]
    name = role or ("proton" if proton else "role")
    held = entry["fuel"]["kind"] == transporter.HELD
    return dict(
        id=entry["id"],
        host=entry["patch"],
        law=entry["law"],
        orientation={"N": n_end},
        capacity_fmol_s=entry["capacity_fmol_s"],
        roles={name: entry["role"], "ATP": rows[0], "ADP": rows[1], "Pi": rows[2]},
        parameters=params,
        held_rows=[["ATP", "N"], ["ADP", "N"], ["Pi", "N"]] if held else [],
    )


def add_species(raw, sid, valence, mu_RT, mM):
    """raw with species sid (valence, mu°/RT at the world's c0) at {node: mM}, impermeant, its
    charge compensated in each node's fixed charge so the field starts where it did."""
    m = raw["model"]
    m["species"].append(dict(id=sid, valence=valence, standard_mu_RT=mu_RT))
    for node in (*m["cells"], *m["extracellular"]):
        amount = node["volume_pL"] * mM.get(node["id"], 1e-6)
        node["initial_amount_fmol"][sid] = amount
        node["fixed_charge_equivalent_fmol"] -= valence * amount
    for patch in m["membranes"]:
        patch["permeability_m_per_s"][sid] = 0.0
    raw["execution"]["material_balance_atol_fmol"][sid] = 1e-15
    return raw


SLIP = law_registry.CycleLaw(
    "seamtest.cycle.slip_exchanger@1",
    (),
    (),
    None,
    None,
    cycle=tf.slip_form(),
    host=transporter.KIND_ID,
    provenance="calibrated",
    source="a test-only diagram (tests/unit/test_cycle_forms.py), never shipped",
)
OFFSET = law_registry.CycleLaw(
    "seamtest.cycle.shifted_exchange@1",
    (),
    (),
    None,
    None,
    cycle=CycleForm(
        kinetics="net_flow",
        roles=(("X", 1), ("Y", 0)),
        rows=(("X", "N"), ("X", "P"), ("Y", "N"), ("Y", "P")),
        modes=(("exchange", (-1, 1, 1, -1)),),
        flux_terms=((FluxTerm(1.0, (-1, 1, 1, -1), 0.2),),),
    ),
    host=transporter.KIND_ID,
    provenance="calibrated",
    source="a test-only net-flow law with an effective-charge error, never shipped",
)
HONEST = dataclasses.replace(
    OFFSET,
    law_id="seamtest.cycle.net_exchange@1",
    cycle=OFFSET.cycle._replace(flux_terms=((FluxTerm(1.0, (-1, 1, 1, -1), 0.0),),)),
)
AT_P = law_registry.CycleLaw(
    "seamtest.cycle.chemistry_at_p@1",
    (),
    (),
    None,
    None,
    cycle=CycleForm(
        kinetics="factored",
        roles=(("Z", 0), ("W", 0)),
        rows=(("Z", "N"), ("Z", "P"), ("W", "P")),
        modes=(("cyc", (-1, 1, 1)),),
        saturation=((Saturation(("Z", "N"), 1.0, 1),),),
    ),
    host=transporter.KIND_ID,
    provenance="calibrated",
    source="a test-only law converting at P, refused in this pass (Q3)",
)
BASIS_ROWS = (("X", "N"), ("X", "P"), ("Y", "N"), ("Y", "P"))
CYCLE_A, CYCLE_B = (-1, 1, 0, 0), (0, 0, -1, 1)  # X, then Y, from N to P.
CYCLE_C = (-1, 1, 1, -1)  # C = A - B: X from N to P against Y from P to N.


def basis_law(law_id, sign, k=(0.02, 0.01, 0.4)):
    """Cycles A, B and C = A - B booked in the basis {A, B}: mode A runs J_A + J_C and mode B runs
    J_B + sign J_C, each J_x = k_x (1 - e^(x_x)) dissipative alone. With sign = -1 (a signed weight)
    sum_m J_m x_m = J_A x_A + J_B x_B + J_C x_C <= 0, though mode B may run against its own x_B;
    sign = +1 books C into B with the wrong sign, adding J_C (x_A + x_B) - J_C x_C, which the large
    k_C drives positive wherever |x_A| < |x_B|."""
    k_a, k_b, k_c = k
    return law_registry.CycleLaw(
        law_id,
        (),
        (),
        None,
        None,
        cycle=CycleForm(
            kinetics="net_flow",
            roles=(("X", 1), ("Y", 0)),
            rows=BASIS_ROWS,
            modes=(("A", CYCLE_A), ("B", CYCLE_B)),
            flux_terms=(
                (FluxTerm(k_a, CYCLE_A), FluxTerm(k_c, CYCLE_C)),
                (FluxTerm(k_b, CYCLE_B), FluxTerm(sign * k_c, CYCLE_C)),
            ),
        ),
        host=transporter.KIND_ID,
        provenance="calibrated",
        source="a test-only net-flow law booked in a cycle basis, never shipped",
    )


SIGNED = basis_law("seamtest.cycle.signed_basis@1", -1)
WRONG_SIGN = basis_law("seamtest.cycle.wrong_sign_basis@1", +1)
TEST_LAWS = (SLIP, OFFSET, HONEST, AT_P, SIGNED, WRONG_SIGN)


@contextlib.contextmanager
def scoped(*kinds):
    """The transporter (and kinds) in a test kind registry, the test laws in a test law registry."""
    with tk.scoped(*kinds), law_registry.scope(law_registry.BUILTIN.extended(*TEST_LAWS)):
        yield


def start(spec):
    structure = surface_pump_v3.structure(spec.model)
    state, p = surface_pump_v3.initial_values(spec, structure=structure)
    controls = control_values(spec, [0.0])
    control = type(controls)(*(v[0] for v in controls))
    return structure, state, p, control


def potentials_for(p, cell=0.0, outside=0.0):
    out = np.full(p.active.size + p.outside_active.size, outside)
    out[: p.active.size] = cell
    return out


def exchange_world(*populations, x=(12.0, 140.0), w=(0.8, 0.2)):
    """Heredity cell D (held_world's Y, ATP, ADP, Pi) with X+ and W (registry potentials), and the
    populations; the exchanger's neutral role Y binds W."""
    raw = tk.held_world(*populations)
    add_species(raw, "X", 1, -2.0, {"cell_0": x[0], "bath_0": x[1]})
    add_species(raw, "W", 0, 1.5, {"cell_0": w[0], "bath_0": w[1]})
    return raw


def exchanger(law="seamtest.cycle.slip_exchanger@1", capacity=0.05, **over):
    entry = dict(
        id="exchanger_0",
        host="membrane_0",
        law=law,
        orientation={"N": "a"},
        capacity_fmol_s=capacity,
        roles={"X": "X", "Y": "W"},
        parameters={},
        held_rows=[],
    )
    entry.update(over)
    return entry


# ------------------------------------------------------------------ selection (§1)


def test_version_1_form_keeps_todays_entry_fields_and_hooks():
    with scoped():
        spec = parse_spec(tk.held_world())
        ((kind_id, entry),) = surface_pump_v3.structure(spec.model).kinds
    assert entry == ((transporter.NEUTRAL_LAW,), (transporter.HELD,))  # Today's plain tuple.
    bound = kind_registry.bound(transporter.TRANSPORTER, entry)
    assert bound.state_axes == transporter.STATE_AXES
    assert bound.layout_fields == transporter.LAYOUT_FIELDS
    assert bound.control_fields == transporter.CONTROL_FIELDS
    assert bound.readout_columns == transporter.READOUT_COLUMNS
    assert bound.material_term is None and bound.view_sets is None  # Today's hooks, exactly,
    # with role_species, §5.2's admission's reading, which both layouts carry (host-side), the
    # schedule's two definition-time hooks (D228 item 5): parse_schedule returns None without its
    # key and refuses it on version 1's layout, so its programs and change records are today's;
    # and FR-42's two (D303 item 6), traced only where rows are labelled; and FR-58's option (b)'s
    # two, which list nothing on version 1's layout and are never asked there (its carriers are
    # refused by name).
    hooks = [f.name for f in dataclasses.fields(bound) if callable(getattr(bound, f.name))]
    assert sorted(hooks) == sorted(
        ["parse", "to_dict", "structure_entry", "initial", "control_values", "rates",
         "stage_term", "bound_rate", "held_rows", "ledger_terms", "domain", "readouts",
         "moved_rows", "check_definition", "role_species", "parse_schedule", "schedule_to_dict",
         "label_refusals", "label_transfers", "label_conversions", "label_cycles"]
    )  # fmt: skip
    ((_, declaration),) = spec.model.kinds
    assert transporter.label_conversions(declaration) == ()  # Version 1's lists none.
    # Planted: an entry that keeps the axis's hooks gives version 1 a material_term.
    def keeps(entry):
        return transporter.declared_fields(entry)._replace(without=())

    planted = dataclasses.replace(transporter.TRANSPORTER, declared_fields=keeps)
    assert kind_registry.bound(planted, entry).material_term is not None


def test_the_general_form_and_both_diversions_take_the_population_axis_and_write_back():
    pump = tk.population()
    with scoped():
        for raw in (
            tk.held_world(general(pump)),
            tk.held_world(pump, tk.population(id="transporter_1", capacity_fmol_s=0.05)),
            tk.held_world(tk.population(fuel=tk.fuel(kind=transporter.FINITE))),
            tk.held_world(pump, dict(general(pump), id="transporter_1")),
        ):
            spec = parse_spec(copy.deepcopy(raw))
            ((_, entry),) = surface_pump_v3.structure(spec.model).kinds
            assert isinstance(entry, transporter.CycleAxis), raw["model"]["transporters"]
            declaration = dict(spec.model.kinds)[transporter.KIND_ID]
            assert transporter.to_dict(declaration) == raw["model"]["transporters"]
            # Exact types too, so a definition's bytes are kept: an int stays an int.
            for a, b in zip(transporter.to_dict(declaration), raw["model"]["transporters"], strict=True):
                assert repr(a) == repr(b)
        with pytest.raises(ConfigError, match="runs on held fuel"):  # Today's refusal, unchanged.
            finite = tk.fuel(kind=transporter.FINITE)
            parse_spec(tk.held_world(tk.population(law=transporter.PROTON_LAW, role="Na", fuel=finite)))


@pytest.mark.parametrize(
    "over,reason",
    [
        (dict(host="nowhere"), "a host is a membrane patch"),
        (dict(orientation={"N": "c"}), "orientation is"),
        (dict(roles={"role": "Y"}), "roles binds each of"),
        (dict(roles={"role": "Y", "ATP": "ATP", "ADP": "ATP", "Pi": "Pi"}), "distinct species"),
        (dict(parameters=dict(stoichiometry=5, km_role_mM=1.0, km_atp_mM=0.1)), "is at most 4"),
        (dict(parameters=dict(stoichiometry=1.5, km_role_mM=1.0, km_atp_mM=0.1)), "is an integer"),
        (dict(held_rows=[["ATP", "P"]]), "held_rows lists distinct rows"),
        (dict(held_rows=[["ATP", "N"]]), "held together or moved together"),
        (dict(law="cells.cycle.proton_atp_mass_action_positive@1"), "roles binds each of proton"),
        (dict(proton_readout="Y"), "proton_readout names the model's free-proton species row"),
        (dict(proton_readout="nowhere"), "proton_readout names the model's free-proton"),
    ],
)
def test_the_general_parse_refuses_with_its_reason(over, reason):
    entry = dict(general(tk.population()), **over)
    with scoped(), pytest.raises(ConfigError, match=reason):
        parse_spec(tk.held_world(entry))


def test_a_current_readout_needs_no_proton_row_and_reads_the_populations_own_current():
    """FR-34's key alone is admitted: it writes back, and adds its own field and column and none of
    the proton readouts'. Two populations of the pump on calcium, N the cell and N the bath, read
    1e-15 F n z J, positive from the cell to the bath, at the reference's J; a third that does not
    ask reads 0. Planted: the current left in the counts' N-to-P orientation misses the second. A
    proton_readout that names no proton row stays refused beside it. No step, no compile."""
    asked = [
        pump_case("Ca", 1, (1e-3, 1e-3, 0.1), "pump_a"),
        pump_case("Ca", 2, (2e-3, 1e-3, 0.1), "pump_b", n_end="b"),
        pump_case("Ca", 1, (1e-3, 1e-3, 0.1), "pump_0"),
    ]
    entries = [case.entry | {transporter.CURRENT_READOUT_KEY: True} for case in asked[:2]]
    entries.append(asked[2].entry)
    with tk.scoped():
        spec, _, state, p, control = na_ca_start(core_world(*entries))
        with pytest.raises(ConfigError, match="proton_readout names the model's free-proton"):
            parse_spec(core_world(entries[0] | {transporter.PROTON_READOUT_KEY: "Ca"}))
        ((_, entry),) = surface_pump_v3.structure(spec.model).kinds
    assert transporter.to_dict(dict(spec.model.kinds)[transporter.KIND_ID]) == entries
    assert entry == transporter.CycleAxis((atp_pump.DECLARED_ID,), False, False, True, True)
    bound = kind_registry.bound(transporter.TRANSPORTER, entry)
    assert bound.readout_columns[-1:] == transporter.CURRENT_READOUT_COLUMNS
    assert not set(transporter.PROTON_READOUT_COLUMNS) & set(bound.readout_columns)
    volts = -0.06
    readouts = transporter.readouts(state, state, np.array([volts, 0.0]), control, p, xp=np)
    current = readouts[-1]
    nodes = (*spec.model.cells, *spec.model.extracellular)
    mM = {
        s: tuple(n.initial_amount_fmol[k] / n.volume_pL for n in nodes)
        for k, s in enumerate(spec.model.species_ids)
    }
    for j, case in enumerate(asked):
        plus, minus, *_ = reference(case.exact, *own(case, mM, volts))
        toward_p = 1e-15 * float(SI_F) * case.q * float(plus - minus)
        outward = (toward_p, -toward_p, 0.0)[j]
        assert toward_p != 0 and float(current[j]) == pytest.approx(outward, rel=1e-12, abs=0)
        if j == 1:  # Planted: the counts' orientation, not the host's end a to end b.
            assert float(current[j]) != pytest.approx(toward_p, rel=1e-12, abs=0)


def test_the_general_parse_refuses_a_charged_held_row_chemistry_at_p_and_moved_proton_fuel():
    base = general(tk.population(**tk.PUMP, fuel=tk.fuel(ph_ref=7.2, ph_band=0.05)))
    with scoped(*tk.CHARGED_KINDS):
        world = tk.charged_world()
        world["model"]["transporters"] = [dict(base, held_rows=[["proton", "N"], *base["held_rows"]])]
        with pytest.raises(ConfigError, match="a held row is neutral in this pass"):
            parse_spec(world)
        world["model"]["transporters"] = [dict(base, held_rows=[])]
        with pytest.raises(ConfigError, match="runs on held fuel"):
            parse_spec(world)
    raw = tk.held_world()
    raw = tk.held_world(
        dict(id="p_0", host="membrane_0", law="seamtest.cycle.chemistry_at_p@1", orientation={"N": "a"},
             capacity_fmol_s=0.1, roles={"Z": "Y", "W": "ATP"}, parameters={}, held_rows=[])
    )  # fmt: skip
    with scoped():  # Chemistry at P (Q3's refusal until K3) is admitted; its rows are neutral,
        ((_, entry),) = surface_pump_v3.structure(parse_spec(raw).model).kinds  # so no K3b field.
    assert entry == transporter.CycleAxis(("seamtest.cycle.chemistry_at_p@1",))
    with scoped(), pytest.raises(ConfigError, match="must be unique"):
        parse_spec(tk.held_world(general(tk.population()), general(tk.population())))


# ------------------------------------------------------------------ the layouts agree (condition 2)

STEPS = 8
X_MAX = 80.0  # The bounds' largest X, read from the probe at both ends of the steps.
RHO_MAX = 1.1  # Their largest one-way scale per net flux, (J+ + J-) / |J|, read the same way.
ROWS = 5  # K: the role at both ends and the three fuel rows, for both laws.


def stepped(raw, kinds=(), steps=STEPS):
    """(spec, the initial state, the state after `steps` of @3's own IMEX step on the host in
    NumPy, each valid, the layout, the control)."""
    with scoped(*kinds):
        spec = parse_spec(copy.deepcopy(raw))
        impl = get_model(spec.model)
        first, p = impl.initial_values(spec)
        assert p.imex_explicit.shape[0] > 0  # A declared tableau: the runner's checked step.
        control = impl.Control(*(v[0] for v in control_values(spec, [0.0])))
        state = first
        for _ in range(steps):
            state, valid = impl.imex_step(state, spec.execution.dt, control, p, xp=np)
            assert bool(valid)
    return spec, first, state, p, control


def probed(spec, state, p, control, kinds):
    """The probe at a state, at its own potentials (@3's readouts) and read."""
    from cells.kinds import proton_buffer

    with scoped(*kinds):
        structure = surface_pump_v3.structure(spec.model)
        values = surface_pump_v3.readouts(state, control, p, xp=np, structure=structure)
        read = proton_buffer.stage_read(state, p, xp=np)[0] if kinds else state
        return transporter.probe(read, values.field.potential_V, control, p, xp=np)


@pytest.mark.parametrize("charged", (False, True), ids=("neutral", "charged"))
def test_the_layouts_agree_over_steps_within_their_rounding(charged):
    raw, kinds = (tk.charged_world(), tk.CHARGED_KINDS) if charged else (tk.held_world(), ())
    twin = copy.deepcopy(raw)
    twin["model"]["transporters"] = [general(raw["model"]["transporters"][0])]
    _, _, a, _, _ = stepped(raw, kinds)
    spec, first, b, p, control = stepped(twin, kinds)
    for state in (first, b):  # The bounds' premises, read rather than assumed.
        modes = probed(spec, state, p, control, kinds).modes
        assert float(np.max(modes.x_terms[:, 0])) <= X_MAX
        assert float(np.max((modes.j_plus + modes.j_minus)[:, 0] / np.abs(modes.j[:, 0]))) <= RHO_MAX
    cycles_a = float(a.transporter_cycles[0])
    cycles_b = float(b.cycle_count[0, 0])
    # The bound, derived (statement 1, amendment 2): at every stage each layout's J is within
    # ((K + 10) X + 14) u of the exact, relative to its one-way scale J+ + J- <= RHO_MAX |J| (x's
    # error through e^x, and J+'s own exp and logs); the two layouts differ by twice that, and over
    # the STEPS steps (their increments, and each step's effect on the next one's state) by at most
    # STEPS times it relative to the cycles, since J keeps its sign.
    bound = STEPS * 2 * U * ((ROWS + 10) * X_MAX + 14) * RHO_MAX * abs(cycles_a)
    assert cycles_a != 0 and abs(cycles_a - cycles_b) <= bound, (cycles_a, cycles_b, bound)
    n = float(np.max(np.abs(p.cycle_nu)))  # The most of one row a cycle moves.
    for name in ("amount_increment", "extracellular_amount_increment", "reservoir_supplied"):
        x, y = getattr(a, name), getattr(b, name)
        assert float(np.max(np.abs(x - y))) <= n * bound, name
    # Heat and work, 1e-3 RT J x per stage (x the free energy or the held rows' drive): x within
    # (K + 1) u X of the exact and the product within 2 u, so each layout's within
    # u |J| X (((K + 10) X + 14) RHO_MAX + K + 3) of the exact, twice that apart, over STEPS steps.
    rt = 1e-3 * R * spec.model.temperature_K
    energy = STEPS * 2 * U * X_MAX * (((ROWS + 10) * X_MAX + 14) * RHO_MAX + ROWS + 3) * rt * abs(cycles_a)
    for v1, axis in (
        ("transporter_dissipated_energy_pJ", "cycle_dissipated_energy_pJ"),
        ("transporter_metabolic_work_pJ", "cycle_metabolic_work_pJ"),
    ):
        x, y = float(getattr(a, v1)[0]), float(getattr(b, axis)[0])
        assert x != 0 and abs(x - y) <= energy, (v1, x, y, energy)
    # Planted: a capacity 1e-9 larger on one side moves its cycles far outside the bound.
    planted = copy.deepcopy(twin)
    planted["model"]["transporters"][0]["capacity_fmol_s"] *= 1 + 1e-9
    _, _, c, _, _ = stepped(planted, kinds)
    assert abs(cycles_a - float(c.cycle_count[0, 0])) > 100 * bound
    heat_a, heat_c = float(a.transporter_dissipated_energy_pJ[0]), float(c.cycle_dissipated_energy_pJ[0])
    assert abs(heat_a - heat_c) > energy  # And its heat outside the heat's.


def test_the_probe_agrees_between_the_layouts_at_the_start():
    """The probe on version 1's layout and on the general form of the same world: x, S, J+, J-, J,
    heat, work, the charge moved and the conductance agree to rounding, for both of the laws."""
    from cells.kinds import proton_buffer

    for raw, kinds, volts in (
        (tk.held_world(), (), 0.0),
        (tk.charged_world(), tk.CHARGED_KINDS, -0.07),
    ):
        twin = copy.deepcopy(raw)
        twin["model"]["transporters"] = [general(raw["model"]["transporters"][0])]
        out = []
        with scoped(*kinds):
            for world in (raw, twin):
                spec = parse_spec(copy.deepcopy(world))
                _, state, p, control = start(spec)
                read = proton_buffer.stage_read(state, p, xp=np)[0] if kinds else state
                out.append(transporter.probe(read, potentials_for(p, volts), control, p, xp=np))
        one, two = out
        slot = 0  # The population's patch, membrane_0: slot 0 on version 1, population 0 here.
        for name in ("x", "s", "j_plus", "j_minus", "j"):
            a, b = float(getattr(one.modes, name)[0, slot]), float(getattr(two.modes, name)[0, 0])
            assert a == pytest.approx(b, rel=64 * U * 80, abs=1e-300), name
        for name in ("heat_pJ_s", "work_pJ_s", "charge_a_to_b_fmol_s", "conductance_pS"):
            a = float(getattr(one.populations, name)[slot])
            b = float(getattr(two.populations, name)[0])
            assert a == pytest.approx(b, rel=64 * U * 80, abs=1e-300), name


def test_the_population_axis_step_terms_are_version_1s_for_the_proton_law():
    with scoped(*tk.CHARGED_KINDS):
        v1 = parse_spec(tk.charged_world())
        raw = tk.charged_world()
        raw["model"]["transporters"] = [general(raw["model"]["transporters"][0])]
        gen = parse_spec(raw)
        rates = []
        for spec in (v1, gen):
            _, state, p, control = start(spec)
            from cells.kinds import proton_buffer

            read, ok = proton_buffer.stage_read(state, p, xp=np)
            assert bool(ok)
            bare = transporter.stage_term(read, None, control, p, xp=np)
            shaped = transporter.stage_term(read, potentials_for(p, -0.07), control, p, xp=np)
            bound = transporter.bound_rate(spec, dict(spec.model.kinds)[transporter.KIND_ID])
            rates.append((bare, shaped, bound))
    (b1, s1, r1), (b2, s2, r2) = rates
    np.testing.assert_allclose(b2, b1, rtol=64 * U * 100, atol=0.0)
    np.testing.assert_allclose(s2, s1, rtol=64 * U * 100, atol=0.0)
    assert r2 == pytest.approx(r1, rel=1e-13, abs=0)
    # Planted: a held row's steep saturation (the proton law's ATP factor at Hill 4, K 1e100 mM)
    # makes (K/c)^h overflow a float, which raised OverflowError; the bound, in log space, admits
    # it with that population's term at e^(-huge) = 0 (D148's recorded widening).
    form = transporter.PROTON.cycle
    steep_factors = (form.saturation[0][0], Saturation(("ATP", "N"), "km_atp_mM", 4))
    steep = dataclasses.replace(
        transporter.PROTON,
        law_id="tests.cycle.steep_fuel@1",
        cycle=form._replace(saturation=(steep_factors,)),
    )
    raw = tk.charged_world()
    entry = general(raw["model"]["transporters"][0])
    entry["law"], entry["parameters"]["km_atp_mM"] = "tests.cycle.steep_fuel@1", 1e100
    raw["model"]["transporters"] = [entry]
    with tk.scoped(*tk.CHARGED_KINDS), law_registry.scope(law_registry.BUILTIN.extended(steep)):
        spec = parse_spec(raw)
        assert transporter.bound_rate(spec, dict(spec.model.kinds)[transporter.KIND_ID]) == 0.0


# ------------------------------------------------------------------ finite fuel's population
# Its run, beside an exchanger on one patch: tests/unit/test_cycle_kind_runs.py.


FINITE_POP = dict(
    id="fuel_pump_0",
    host="membrane_0",
    law="cells.cycle.atp_driven_transporter_mass_action_positive@1",
    orientation={"N": "a"},
    capacity_fmol_s=0.1,
    roles={"role": "Y", "ATP": "ATP", "ADP": "ADP", "Pi": "Pi"},
    parameters=dict(stoichiometry=1, km_role_mM=1.0, km_atp_mM=0.1),
    held_rows=[],
)


# ------------------------------------------------------------------ N = b, and the probe


def test_n_at_b_takes_the_role_from_the_outside_node_and_turns_the_voltage_term():
    a = general(tk.population(id="t_a"))
    b = general(tk.population(id="t_b"), n_end="b")
    b["held_rows"] = [["ATP", "N"], ["ADP", "N"], ["Pi", "N"]]
    with scoped():
        spec = parse_spec(tk.held_world(a, b))
        _, state, p, control = start(spec)
    pr = transporter.probe(state, potentials_for(p, -0.05, 0.0), control, p, xp=np)
    m = spec.model
    ids, cell, bath = list(m.species_ids), m.cells[0], m.extracellular[0]

    def conc(node, row):
        return node.initial_amount_fmol[ids.index(row)] / node.volume_pL

    for j, (n_node, p_node) in enumerate(((cell, bath), (bath, cell))):
        drive = tk.DRIVE0_J_MOL / (R * m.temperature_K) + math.log(
            conc(n_node, "ADP") * conc(n_node, "Pi") / (conc(n_node, "ATP") * 1000.0)
        )
        x = drive + math.log(conc(p_node, "Y") / conc(n_node, "Y"))
        assert float(pr.modes.x[0, j]) == pytest.approx(x, rel=1e-12, abs=1e-12)
        s = 1.0 / (1.0 + 1.0 / conc(n_node, "Y")) / (1.0 + 0.1 / conc(n_node, "ATP"))
        assert float(pr.modes.s[0, j]) == pytest.approx(s, rel=1e-12, abs=0)
    rows = pr.rows.rate[:, 1]  # N = b: the role leaves the bath and enters the cell.
    j = float(pr.modes.j[0, 1])  # Each row is its nu times J, summed over the modes: within 4 u.
    assert rows[0] == pytest.approx(-j, rel=4 * U, abs=0) and rows[1] == pytest.approx(j, rel=4 * U, abs=0)


def test_the_probe_is_the_runs_own_arithmetic_with_its_slopes_against_differences():
    with scoped():
        spec = parse_spec(exchange_world(exchanger(), FINITE_POP))
        _, state, p, control = start(spec)
    v = potentials_for(p, -0.06, 0.0)
    pr = transporter.probe(state, v, control, p, xp=np)
    r = transporter.rates(state, v, control, p, xp=np)
    np.testing.assert_array_equal(r.derivatives["cycle_count"], pr.modes.j)
    # The solver's own switch (the third review's finding 4): on a closed patch J is zero, and so
    # are the diagram's population-scaled fields, which read its carriers (planted: k a alone).
    closed = p._replace(membrane_active=np.zeros_like(np.asarray(p.membrane_active)))
    off = transporter.probe(state, v, control, closed, xp=np)
    assert not np.any(off.modes.j) and not np.any(off.edges.net_fmol_s)
    assert not np.any(np.nan_to_num(off.modes.j_minus_diagram))
    # The diagram's carriers read k a as the material path does (the Lean project's eight-state
    # finding): at this world's k a, the formula before the fix, bit for bit; at k a = 1e-302 the
    # reverse cycle flux is the material J-, where the old floor at 1e-300 read it 100 times over.
    diagram = transporter._evaluate(state, v, control, p, xp=np).diagram
    dg = (p.cycle_form == transporter.FORM_CODES["diagram"])[None, :] & p.cycle_mode_present
    per_carrier = np.exp(diagram.log_minus + diagram.log_share)

    def floored(ka):
        return np.exp(np.log(np.maximum(ka, 1e-300)) - p.cycle_dg_log_scale)[None, :] * per_carrier

    ka = p.cycle_capacity_fmol_s * control.cycle_availability
    np.testing.assert_array_equal(pr.modes.j_minus_diagram[dg], floored(ka)[dg])
    low = p._replace(cycle_capacity_fmol_s=np.full_like(p.cycle_capacity_fmol_s, 1e-302))
    tiny = transporter.probe(state, v, control, low, xp=np)
    np.testing.assert_allclose(tiny.modes.j_minus_diagram[dg], tiny.modes.j_minus[dg], rtol=1e-9)
    planted = floored(1e-302 * control.cycle_availability)[dg] / tiny.modes.j_minus[dg]
    np.testing.assert_allclose(planted, 100.0, rtol=1e-9)
    fd_modes = p.cycle_form[None, :] != transporter.FORM_CODES["net_flow"]
    on = fd_modes & p.cycle_mode_present
    gap = np.abs(np.where(on, pr.modes.j_plus - pr.modes.j_minus - pr.modes.j, 0.0))
    assert np.all(gap <= 8 * U * np.where(on, pr.modes.j_plus + pr.modes.j_minus, 0.0))
    rt = R * spec.model.temperature_K
    np.testing.assert_allclose(r.heat_pJ_s, -1e-3 * rt * np.sum(pr.modes.j * pr.modes.x, axis=0), rtol=1e-14)
    # The conductance against central differences of the current in V (both populations' sum).
    def current(volts):
        q = transporter.probe(state, potentials_for(p, volts, 0.0), control, p, xp=np)
        return np.sum(q.populations.current_a_to_b_pA)

    h = 1e-6
    slope = (current(-0.06 + h) - current(-0.06 - h)) / (2 * h)  # pA/V = pS
    total = float(np.sum(np.abs(pr.populations.conductance_pS)))
    assert abs(abs(slope) - total) <= 1e-6 * total + 1e-12, (slope, total)
    # Planted: a conductance without the charge's second factor (q, not q^2) is off.
    assert abs(abs(slope) - total / 2) > 1e-3 * total


# ------------------------------------------------------------------ the guard (§5.2)


def evaluate_guard(raw, volts, *, plant=None):
    with scoped():
        spec = parse_spec(raw)
        _, state, p, control = start(spec)
    evaluate = jax.jit(lambda s, v, c, q: transporter._evaluate(s, v, c, q, xp=jnp))
    arrays = jax.tree.map(jnp.asarray, (state, control, p))
    out = []
    for volt in volts:
        e = evaluate(arrays[0], jnp.asarray(potentials_for(p, volt, 0.0)), arrays[1], arrays[2])
        out.append((np.asarray(e.guard), np.asarray(e.allowance), np.asarray(e.valid), np.asarray(e.x)))
    return out


def test_the_guard_holds_exactly_for_diagram_and_factored_populations():
    raw = exchange_world(exchanger(), FINITE_POP)
    # The exchanger's reversal (x = 3.84 - psi here, so at about +103 mV) lies in the sweep:
    # sweep V through it finely, under jit here.
    volts = np.linspace(-0.2, 0.2, 2001)
    xs = []
    for guard, _, valid, x in evaluate_guard(raw, volts):
        assert np.all(guard <= 0.0)
        assert np.all(valid)
        xs.append(x[0, 0])
    assert min(xs) < 0.0 < max(xs)  # The exchange mode's x changes sign inside the sweep.


def test_an_honest_net_flow_law_stays_within_the_allowance_and_an_offset_one_is_refused():
    honest = exchange_world(exchanger(law="seamtest.cycle.net_exchange@1", capacity=1.0))
    offset = exchange_world(exchanger(law="seamtest.cycle.shifted_exchange@1", capacity=1.0))
    with scoped():
        spec = parse_spec(honest)
        _, state, p, control = start(spec)
    # x = 0 where V equals the exchange's reversal; sweep finely around it.
    e0 = transporter.probe(state, potentials_for(p, 0.0, 0.0), control, p, xp=np)
    x0 = float(e0.modes.x[0, 0])
    v_rev = x0 * R * spec.model.temperature_K / (F * float(p.cycle_charge_moved[0, 0]))
    volts = v_rev + np.concatenate([np.linspace(-1e-3, 1e-3, 801), [0.0, 1e-15, -1e-15]])
    near = evaluate_guard(honest, volts)
    for guard, allowance, valid, _ in near:
        assert guard[0] <= allowance[0] and valid[0]
    # The offset law runs against its free energy between x = 0 and x = -0.2 psi: refused there.
    refused = [not bool(valid[0]) for _, _, valid, _ in evaluate_guard(offset, volts)]
    assert any(refused)
    margins = [g[0] / a[0] for g, a, v, _ in evaluate_guard(offset, volts) if not v[0]]
    assert min(margins) > 1.0


def test_a_signed_cycle_basis_is_admitted_and_silent_and_its_wrong_sign_is_refused():
    """A net-flow law booked in a cycle basis (a signed weight, J_B - J_C) is admitted, and the
    guard stays silent at every swept state, though mode B runs against its own free energy at
    some of them; each mode's one-way scale is its terms' own, with |w|; the same law with C booked
    into B with the wrong sign breaks sum J x <= 0, and the guard refuses it there, by a margin."""
    signed = exchange_world(exchanger(law=SIGNED.law_id, capacity=1.0))
    wrong = exchange_world(exchanger(law=WRONG_SIGN.law_id, capacity=1.0))
    # x_A = ln(140/12) - F V / RT and x_B = ln(0.2/0.8): |x_A| < |x_B| for V in about 29-103 mV.
    volts = np.linspace(-0.2, 0.2, 801)
    for guard, allowance, valid, _ in evaluate_guard(signed, volts):
        assert guard[0] <= allowance[0] and valid[0]
    with scoped():
        spec = parse_spec(signed)
        _, state, p, control = start(spec)
    against = []
    for volt in volts[::8]:
        modes = transporter.probe(state, potentials_for(p, volt, 0.0), control, p, xp=np).modes
        against.append(float(modes.j[1, 0] * modes.x[1, 0]) > 0.0)  # Mode B against its own x_B.
    assert any(against)
    # Each mode's one-way scale is its terms' own, k a sum_t |w_t| (1 + e^(y_t)), with y_A = x_A,
    # y_B = x_B and y_C = x_A - x_B here (planted: the signed sum, which a negative weight shrinks).
    modes = transporter.probe(state, potentials_for(p, 0.05, 0.0), control, p, xp=np).modes
    k_a, k_b, k_c = 0.02, 0.01, 0.4
    ka = float(p.cycle_capacity_fmol_s[0] * control.cycle_availability[0])
    x_a, x_b = float(modes.x[0, 0]), float(modes.x[1, 0])
    expected = (
        ka * (k_a * (1 + math.exp(x_a)) + k_c * (1 + math.exp(x_a - x_b))),
        ka * (k_b * (1 + math.exp(x_b)) + abs(-k_c) * (1 + math.exp(x_a - x_b))),
    )
    for m, phi in enumerate(expected):
        assert float(modes.scale[m, 0]) == pytest.approx(phi, rel=64 * U, abs=0), m
    refused = [(g[0], a[0]) for g, a, v, _ in evaluate_guard(wrong, volts) if not v[0]]
    assert refused and min(g / a for g, a in refused) > 1.0


def test_a_planted_factored_evaluation_is_refused_by_the_guard(monkeypatch):
    """S - 0.05 injected into the factored flux (the lead's substitution for the unrepresentable
    negative S): where S < 0.05 the flux runs against x, and the guard refuses."""
    raw = tk.held_world(FINITE_POP)
    original = forms.sign_exact_flux

    def planted(log_plus, x, *, xp=jnp):
        return (xp.exp(log_plus) - 0.05 * 0.1) * -xp.expm1(x)  # k S - k 0.05 with k = 0.1

    with scoped():
        spec = parse_spec(raw)
        _, state, p, control = start(spec)
        clean = transporter._evaluate(state, potentials_for(p, -0.05), control, p, xp=np)
        assert bool(clean.valid[0]) and float(clean.guard[0]) <= 0.0
        monkeypatch.setattr(forms, "sign_exact_flux", planted)
        # Starve the role so S < 0.05 at the cell: its read goes through the state's increment.
        ids = list(spec.model.species_ids)
        y = ids.index("Y")
        low = state.amount_increment.copy()
        low[y, 0] = -p.amount_reference[y, 0] * (1 - 1e-3)
        e = transporter._evaluate(state._replace(amount_increment=low), potentials_for(p, -0.05), control, p, xp=np)
        assert float(e.guard[0]) > float(e.allowance[0]) and not bool(e.valid[0])
    monkeypatch.setattr(forms, "sign_exact_flux", original)


# ------------------------------------------------------------------ Wegscheider at the definition


def test_an_inconsistent_diagram_is_refused_at_the_definition():
    form = tf.slip_form()
    edges = form.diagram.edges
    off = (edges[0]._replace(forward=edges[0].forward._replace(k0_per_s=edges[0].forward.k0_per_s * (1 + 1e-9))), *edges[1:])
    bad = dataclasses.replace(
        SLIP, law_id="seamtest.cycle.slip_off@1", cycle=form._replace(diagram=form.diagram._replace(edges=off))
    )
    with tk.scoped(), law_registry.scope(law_registry.BUILTIN.extended(*TEST_LAWS, bad)):
        parse_spec(exchange_world(exchanger()))  # The consistent one is admitted.
        with pytest.raises(ConfigError, match="fails Wegscheider's condition"):
            parse_spec(exchange_world(exchanger(law="seamtest.cycle.slip_off@1")))


# ------------------------------------------------------- availability schedules (D228 item 5)

BREAK_S = 0.002  # A step boundary inside held_world's 4 ms.


def scheduled(entries=None, *population):
    """held_world's general-layout population, with `transporter_controls` where given."""
    raw = tk.held_world(*(population or (general(tk.population()),)))
    if entries is not None:
        raw["experiment"][transporter.SCHEDULE_KEY] = entries
    return raw


def series(*points):
    return [{"time": t, "availability": a} for t, a in points]


def test_an_availability_schedule_parses_writes_back_and_without_the_key_keeps_todays_records():
    from cells.definitions.surface_pump_v3_spec import KindChange

    entries = [dict(transporter_id="transporter_0", schedule=series((0.0, 1.0), (BREAK_S, 0.25)))]
    with scoped():
        spec = parse_spec(scheduled(entries))
        schedule = kind_registry.declared_schedule(spec, transporter.KIND_ID)
        assert schedule.series == (("transporter_0.availability", ((0.0, 1.0), (BREAK_S, 0.25))),)
        records = spec.experiment._held_availabilities()
        assert BREAK_S in [r.time for r in records]  # Its breakpoint: a step boundary.
        assert all(isinstance(r, KindChange) for r in records)
        written = spec.to_dict()["experiment"][transporter.SCHEDULE_KEY]
        assert written == entries  # Written back whole, and read back to the same schedule.
        again = parse_spec(spec.to_dict())
        assert kind_registry.declared_schedule(again, transporter.KIND_ID) == schedule
        # Without the key: no schedule, and the change records are today's, by value and type.
        plain = parse_spec(scheduled())
        assert kind_registry.declared_schedule(plain, transporter.KIND_ID) is None
        today = plain.experiment._held_availabilities()
        assert not any(isinstance(r, KindChange) for r in today)
        assert transporter.SCHEDULE_KEY not in plain.to_dict()["experiment"]


@pytest.mark.parametrize(
    "entries,population,reason",
    [
        ([dict(transporter_id="nobody", schedule=series((0.0, 1.0)))], None, "unknown transporter"),
        ([dict(transporter_id="transporter_0", schedule=series((0.0, 1.0)))] * 2, None, "twice"),
        ([dict(transporter_id="transporter_0", schedule=series((0.0, 1.5)))], None, r"\[0, 1\]"),
        ([dict(transporter_id="transporter_0", schedule=series((0.0, 1.0), (0.01, 0.5)))], None,
         "past the horizon"),
        ([dict(transporter_id="transporter_0", schedule=series((0.0, 1.0)))], "version 1",
         "version 1's layout holds each patch's availability at 1"),
    ],
)  # fmt: skip
def test_an_availability_schedule_refuses_with_its_reason(entries, population, reason):
    raw = scheduled(entries, *((tk.population(),) if population else ()))
    with scoped(), pytest.raises(ConfigError, match=reason):
        parse_spec(raw)


def test_the_held_availability_scales_j_and_a_breakpoint_to_zero_stops_the_cycles():
    entries = [dict(transporter_id="transporter_0", schedule=series((0.0, 1.0), (BREAK_S, 0.0)))]
    quarter = [dict(transporter_id="transporter_0", schedule=series((0.0, 0.25)))]
    with scoped():
        spec = parse_spec(scheduled(entries))
        impl = get_model(spec.model)
        state, p = impl.initial_values(spec)
        times = [0.0, 0.001, BREAK_S, 0.003]
        held = [float(v[0]) for v in control_values(spec, times).cycle_availability]
        # Right-continuous: the new value from its breakpoint on, the old one just before it (a
        # planted left-continuous read would give 1 at the breakpoint).
        assert held == [1.0, 1.0, 0.0, 0.0]
        before = control_values(spec, [BREAK_S - 1e-9]).cycle_availability
        assert float(before[0, 0]) == 1.0
        full = impl.Control(*(v[0] for v in control_values(spec, [0.0])))
        spec4 = parse_spec(scheduled(quarter))
        part = impl.Control(*(v[0] for v in control_values(spec4, [0.0])))
        one = transporter.probe(state, potentials_for(p), full, p, xp=np).modes
        four = transporter.probe(state, potentials_for(p), part, p, xp=np).modes
        # J+ = exp(ln k + ln a + ln S): within a few roundings of its exponent (as for k alone).
        allowed = 4 * EPS * (abs(math.log(float(one.j_plus[0, 0]))) + 4)
        expected = 0.25 * float(one.j_plus[0, 0])
        assert float(four.j_plus[0, 0]) == pytest.approx(expected, rel=allowed, abs=0)
        # The run's own rule: each step holds the value at its start (the change times).
        states = [state]
        for k in range(4):
            control = impl.Control(*(v[0] for v in control_values(spec, [k * spec.execution.dt])))
            state, valid = impl.imex_step(state, spec.execution.dt, control, p, xp=np)
            assert bool(valid)
            states.append(state)
        cycles = [float(np.sum(s.cycle_count)) for s in states]
        assert cycles[1] > 0 and cycles[2] > cycles[1]  # Available: the cycles run.
        assert cycles[2] == cycles[3] == cycles[4]  # Unavailable from the breakpoint: none.
        history = impl.STATE_TYPE(*(np.stack(v) for v in zip(*states, strict=True)))
        impl.check_values(history, spec, steps=np.arange(len(states)))  # Every ledger closes.


def _charged_general(**over):
    raw = tk.charged_world(**over)
    raw["model"][transporter.MODEL_KEY] = [general(e) for e in raw["model"][transporter.MODEL_KEY]]
    return raw


def _neutral(**over):
    return scheduled(None, general(tk.population(**over)))


def _net_flow(**over):
    return exchange_world(exchanger(law="seamtest.cycle.net_exchange@1", **over))


FORMS = {  # Each kinetic form's world, its population and the kinds it needs.
    "neutral factored": (_neutral, "transporter_0", ()),
    "charged factored": (_charged_general, "transporter_0", tk.CHARGED_KINDS),
    "diagram": (lambda **over: exchange_world(exchanger(**over)), "exchanger_0", ()),
    "net flow": (_net_flow, "exchanger_0", ()),
    "monomial": (lambda **over: na_ca_world(na_ca_entry(**over)), "exchanger_0", ()),
}


def four_steps(raw, kinds):
    """The states after four of @3's own IMEX steps at dt 1e-4 (a step every form admits), with
    every step valid and every ledger closing."""
    raw = copy.deepcopy(raw)
    raw["execution"]["dt"] = 1e-4
    with scoped(*kinds):
        spec = parse_spec(raw)
        impl = get_model(spec.model)
        state, p = impl.initial_values(spec)
        control = impl.Control(*(v[0] for v in control_values(spec, [0.0])))
        states = [state]
        for _ in range(4):
            state, valid = impl.imex_step(state, spec.execution.dt, control, p, xp=np)
            assert bool(valid)
            states.append(state)
        history = impl.STATE_TYPE(*(np.stack(v) for v in zip(*states, strict=True)))
        impl.check_values(history, spec, steps=np.arange(len(states)))
    return state


@pytest.mark.parametrize("form", list(FORMS))
def test_a_held_availability_is_the_capacity_times_it_in_every_kinetic_form(form):
    """The availability enters every form only through k a: a schedule at 0.3 gives the steps of
    the capacity times 0.3 with none (within J+'s log-space rounding, ln k + ln a against ln(k a)),
    and a schedule at 0 runs no cycle."""
    build, pid, kinds = FORMS[form]
    raw = build()
    (entry,) = raw["model"][transporter.MODEL_KEY]
    k = entry["capacity_fmol_s"]
    at = {}
    for a in (0.3, 0.0):
        given = copy.deepcopy(raw)
        given["experiment"][transporter.SCHEDULE_KEY] = [
            dict(transporter_id=pid, schedule=series((0.0, a)))
        ]
        at[a] = four_steps(given, kinds)
    scaled = four_steps(build(capacity_fmol_s=k * 0.3), kinds)
    cycles = float(np.sum(at[0.3].cycle_count))
    assert cycles != 0 and cycles == pytest.approx(
        float(np.sum(scaled.cycle_count)), rel=1e-12, abs=0
    )
    np.testing.assert_allclose(at[0.3].amount_increment, scaled.amount_increment, rtol=1e-12)
    assert float(np.sum(np.abs(at[0.0].cycle_count))) == 0.0  # Unavailable: no cycle at all.


# ------------------------------------------------------- the monomial form on the kind (K6)

# A closure-free monomial exchanger: X+ from N to P against Y from P to N, its S a monomial in X at
# N and Y at P with a voltage term, one saturating factor on X at N, and a share of 2.
MONO = law_registry.CycleLaw(
    "seamtest.cycle.monomial_exchange@1",
    (),
    (),
    None,
    None,
    cycle=CycleForm(
        kinetics="monomial",
        roles=(("X", 1), ("Y", 0)),
        rows=(("X", "N"), ("X", "P"), ("Y", "N"), ("Y", "P")),
        modes=(("exchange", (-1, 1, 1, -1)),),
        monomial=forms.MonomialForm((
            forms.MonomialRate(
                log_k=math.log(2.0),
                orders=((forms.Reference("X", "N"), 1.0), (forms.Reference("Y", "P"), 1.0)),
                zeta=0.5,
                factors=(forms.MonomialFactor(1.0, (
                    forms.MonomialTerm(10.0, ((forms.Reference("X", "N"), 1.0),)),
                )),),
                share=2,
            ),
        )),
    ),
    host=transporter.KIND_ID,
    provenance="calibrated",
    source="a test-only monomial law (K6), never shipped",
)  # fmt: skip


@contextlib.contextmanager
def mono_scoped(*laws):
    with tk.scoped(), law_registry.scope(law_registry.BUILTIN.extended(*TEST_LAWS, MONO, *laws)):
        yield


def mono_world():
    return exchange_world(exchanger(law=MONO.law_id))


def mono_probe(spec, state, p, control, potentials):
    return transporter.probe(state, potentials, control, p, xp=np)


def test_a_monomial_population_runs_its_closed_form_with_exact_row_slopes():
    with mono_scoped():
        spec = parse_spec(mono_world())
        structure, state, p, control = start(spec)
        entry = dict(structure.kinds)[transporter.KIND_ID]
        bound = kind_registry.bound(transporter.TRANSPORTER, entry)
        assert set(transporter.MONOMIAL_FIELDS) <= set(bound.layout_fields)
        volts = -0.03
        potentials = potentials_for(p, volts)
        e = transporter._evaluate(state, potentials, control, p, xp=np)
    ids = list(spec.model.species_ids)
    cell, bath = spec.model.cells[0], spec.model.extracellular[0]

    def c(node, s):
        return node.initial_amount_fmol[ids.index(s)] / node.volume_pL

    a_x, a_y = c(cell, "X") / 1000.0, c(bath, "W") / 1000.0  # N is the cell; activities at 1 M.
    psi = F * volts / (R * spec.model.temperature_K)
    x = float(e.x[0, 0])
    log_s = math.log(2.0 * a_x * a_y) + 0.5 * psi - math.log1p(10.0 * a_x)
    log_s -= math.log(1.0 + math.exp(x / 2))  # The share, n = 2.
    terms = abs(math.log(2.0 * a_x * a_y)) + abs(0.5 * psi) + 2 + abs(x)
    assert float(e.log_s[0, 0]) == pytest.approx(log_s, rel=0, abs=32 * U * terms)
    j = float(e.j[0, 0])
    assert j * x <= 0 and float(e.j_plus[0, 0]) > 0  # The contract's sign, exactly.
    # The rows' slopes against central differences of J: X at N is read twice (the monomial and the
    # factor) and through x; Y at N only through x. Planted: X at N's factor slope dropped.
    with mono_scoped():
        numeric = {}
        for k, (row, node) in enumerate((("X", 0), ("X", 1), ("W", 0), ("W", 1))):
            numeric[k] = _row_difference(spec, state, p, control, potentials, ids.index(row), node)
            assert float(e.d_j_d_ln_c[0, k, 0]) == pytest.approx(numeric[k], rel=1e-6, abs=1e-12)
        h = 1e-6
        up = mono_probe(spec, state, p, control, potentials_for(p, volts + h)).modes.j[0, 0]
        down = mono_probe(spec, state, p, control, potentials_for(p, volts - h)).modes.j[0, 0]
        dpsi = (float(up) - float(down)) / (2 * h * F / (R * spec.model.temperature_K))
        assert float(e.d_j_d_psi[0, 0]) == pytest.approx(dpsi, rel=1e-6, abs=1e-12)
    no_factor = float(e.d_j_d_ln_c[0, 0, 0]) + j * 10.0 * a_x / (1 + 10.0 * a_x)
    assert abs(no_factor - numeric[0]) > 1e-3 * abs(numeric[0])  # Caught at 1e-6.


def _row_difference(spec, state, p, control, potentials, species, node, h=1e-6):
    """dJ/d ln c of one species at one node (0: the cell, 1: the outside node), by central
    differences of its amount at the probe's own arithmetic."""
    out = []
    for sign in (1.0, -1.0):
        if node == 0:
            inc = state.amount_increment.copy()
            total = p.amount_reference[species, 0] + inc[species, 0]
            inc[species, 0] += sign * h * total
            moved = state._replace(amount_increment=inc)
        else:
            inc = state.extracellular_amount_increment.copy()  # bath_0, the outside node.
            total = p.extracellular_amount_reference[species, 0] + inc[species, 0]
            inc[species, 0] += sign * h * total
            moved = state._replace(extracellular_amount_increment=inc)
        out.append(float(transporter.probe(moved, potentials, control, p, xp=np).modes.j[0, 0]))
    return (out[0] - out[1]) / (math.log1p(h) - math.log1p(-h))


def test_the_monomial_domain_is_one_sided_and_its_bare_terms_fail_closed():
    """x far below -80 is admitted for the monomial form and refused for the factored form it
    is not; without potentials its charged slope has no bound, so the bare stage term is +inf."""
    with mono_scoped():
        spec = parse_spec(mono_world())
        structure, state, p, control = start(spec)
        deep = potentials_for(p, 2.4)  # psi ~ +90: x ~ -86 for X+ from N to P.
        e = transporter._evaluate(state, deep, control, p, xp=np)
        assert float(e.x[0, 0]) < -80 and bool(e.valid[0])
        assert np.isinf(transporter.stage_term(state, None, control, p, xp=np)).any()
        assert np.all(np.isfinite(transporter.stage_term(state, deep, control, p, xp=np)))
    with scoped():
        spec2 = parse_spec(exchange_world(exchanger(law="seamtest.cycle.net_exchange@1")))
        _, state2, p2, control2 = start(spec2)
        e2 = transporter._evaluate(state2, potentials_for(p2, 2.4), control2, p2, xp=np)
        assert float(e2.x[0, 0]) < -80 and not bool(e2.valid[0])  # |x| <= 80 there.
        # The other forms keep their fields: no monomial field in a world that runs none.
        entry = dict(surface_pump_v3.structure(spec2.model).kinds)[transporter.KIND_ID]
        bound = kind_registry.bound(transporter.TRANSPORTER, entry)
        assert not set(transporter.MONOMIAL_FIELDS) & set(bound.layout_fields)


def test_a_monomial_reference_resolves_only_under_the_binding_owners_conditions():
    """A total, or a named form, is read only where a declared closure holds the row; a row with
    no declared forms has none to read (the binding owner's conditions 1 and 2)."""
    rate = MONO.cycle.monomial.rates[0]
    reason = "read only where a closure holds the row"
    for form_name, law_id in (("total", "seamtest.cycle.monomial_total@1"),
                              ("Mg", "seamtest.cycle.monomial_mg@1")):
        total = rate._replace(orders=((forms.Reference("X", "N", form_name), 1.0),))
        law = dataclasses.replace(
            MONO, law_id=law_id,
            cycle=MONO.cycle._replace(monomial=MONO.cycle.monomial._replace(rates=(total,))),
        )  # fmt: skip
        with mono_scoped(law), pytest.raises(ConfigError, match=reason):
            parse_spec(exchange_world(exchanger(law=law.law_id)))



def hydrolysis(dg_kj_mol, law_id="seamtest.cycle.monomial_hydrolysis@1"):
    """A converting monomial law at N, ATP -> ADP + Pi, its k from a cited dG° (K6)."""
    return law_registry.CycleLaw(
        law_id,
        (),
        (),
        None,
        None,
        cycle=CycleForm(
            kinetics="monomial",
            roles=(("ATP", 0), ("ADP", 0), ("Pi", 0)),
            rows=(("ATP", "N"), ("ADP", "N"), ("Pi", "N")),
            modes=(("hydrolysis", (-1, 1, 1)),),
            monomial=forms.MonomialForm((
                forms.MonomialRate(
                    log_k=forms.CitedConstant(dg_kj_mol, protons=0, scale=0.5, offset=0.25),
                    orders=((forms.Reference("ATP", "N"), 1.0),),
                ),
            )),
        ),
        host=transporter.KIND_ID,
        provenance="calibrated",
        source="a test-only converting monomial law (K6), never shipped",
    )  # fmt: skip


def hydrolysis_world(law_id):
    return tk.held_world(
        dict(
            id="hydrolysis_0", host="membrane_0", law=law_id, orientation={"N": "a"},
            capacity_fmol_s=0.01, roles={"ATP": "ATP", "ADP": "ADP", "Pi": "Pi"}, parameters={},
            held_rows=[],
        )  # fmt: skip
    )


def test_a_cited_dg_is_the_laws_seam_e_entry_and_builds_its_k_from_one_value():
    """The world's registry gives ADP's potential so that dG° = -30.5 kJ/mol (tk.DRIVE0_J_MOL): a
    law citing it is admitted, its entry carries the kJ form, and its k is built from the same
    converted value, bit for bit; a law citing -35 kJ/mol is refused by the registry's check."""
    from decimal import Decimal

    from cells.modules import TEMPERATURE_INDEPENDENT

    cited = tk.DRIVE0_J_MOL / 1000.0
    with mono_scoped(hydrolysis(cited)):
        spec = parse_spec(hydrolysis_world("seamtest.cycle.monomial_hydrolysis@1"))
        (entry,) = transporter.standard_free_energies(dict(spec.model.kinds)[transporter.KIND_ID])
        _, _, p, _ = start(spec)
    assert entry.dG_kJ_mol == cited and entry.dG_basis == TEMPERATURE_INDEPENDENT
    assert entry.dG_RT_offset == 0.0 and entry.c0 == 1000.0 and entry.mode == "hydrolysis"
    assert dict(entry.stoichiometry) == {"ATP": -1, "ADP": 1, "Pi": 1}
    rt = Decimal(R) * Decimal(spec.model.temperature_K)
    converted = float(Decimal(cited) * 1000 / rt + Decimal(0.0))  # The registry's own arithmetic.
    assert float(p.cycle_mono_log_k[0, 0]) == 0.25 - 0.5 * converted  # One value, bit for bit.
    with mono_scoped(hydrolysis(-35.0, "seamtest.cycle.monomial_off@1")):
        with pytest.raises(ConfigError, match="monomial_off"):
            parse_spec(hydrolysis_world("seamtest.cycle.monomial_off@1"))


# ------------------------------------------------------- the trapezoid heat booking (K2)


def trapezoid_booked(raw):
    raw = copy.deepcopy(raw)
    raw["model"]["heat_bookings"] = {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING}
    return raw


@pytest.mark.parametrize("layout", ("version 1", "population axis"))
def test_the_trapezoid_books_the_kinds_heat_and_leaves_every_other_field(layout):
    """Seam D's cells.heat.trapezoid_nonnegative@1, picked for the kind: four steps under the tableau and
    under the trapezoid give every field but the heat bitwise equal, the heat non-decreasing, and
    every ledger closed (the energy ledger with the trapezoid's heat)."""
    raw = tk.held_world() if layout == "version 1" else tk.held_world(general(tk.population()))
    heat = "transporter_dissipated_energy_pJ"
    if layout != "version 1":
        heat = "cycle_dissipated_energy_pJ"
    ends = {}
    for name, world in (("tableau", raw), ("trapezoid", trapezoid_booked(raw))):
        with scoped():
            spec = parse_spec(copy.deepcopy(world))
            impl = get_model(spec.model)
            state, p = impl.initial_values(spec)
            control = impl.Control(*(v[0] for v in control_values(spec, [0.0])))
            states = [state]
            for _ in range(4):
                state, valid = impl.imex_step(state, spec.execution.dt, control, p, xp=np)
                assert bool(valid)
                states.append(state)
            history = impl.STATE_TYPE(*(np.stack(v) for v in zip(*states, strict=True)))
            impl.check_values(history, spec, steps=np.arange(len(states)))  # Every ledger closes.
            ends[name] = (spec, states)
    (_, tableau), (booked, trapezoid) = ends["tableau"], ends["trapezoid"]
    assert booked.model.heat_bookings == ((transporter.KIND_ID, transporter.TRAPEZOID_BOOKING),)
    for name in type(tableau[-1])._fields:
        if name != heat:
            assert np.array_equal(getattr(tableau[-1], name), getattr(trapezoid[-1], name)), name
    assert not np.array_equal(getattr(tableau[-1], heat), getattr(trapezoid[-1], heat))
    assert np.all(np.diff(np.stack([getattr(s, heat) for s in trapezoid]), axis=0) >= 0)


def test_the_trapezoid_pick_is_refused_for_a_net_flow_population_and_an_unadmitting_kind():
    """A net-flow population's heat is non-negative only within its guard's allowance, so the
    pick is refused where one is declared; planted: the kind without the declaration refuses it."""
    with scoped(), pytest.raises(ConfigError, match="only within its guard's allowance"):
        parse_spec(trapezoid_booked(exchange_world(exchanger(law="seamtest.cycle.net_exchange@1"))))
    plain = dataclasses.replace(transporter.TRANSPORTER, heat_bookings=())
    with tk.scoped(plain), pytest.raises(ConfigError, match="admits no heat booking"):
        parse_spec(trapezoid_booked(tk.held_world()))


# ----------------------------------------------------------------- the proton readouts (K4)

UNIPORT = law_registry.CycleLaw(
    "seamtest.cycle.proton_uniport@1",
    (),
    (),
    None,
    None,
    cycle=CycleForm(
        kinetics="net_flow",
        roles=(("H", 1),),
        rows=(("H", "N"), ("H", "P")),
        modes=(("uniport", (-2, 2)),),
        flux_terms=((FluxTerm(1.0, (-2, 2)),),),
    ),
    host=transporter.KIND_ID,
    provenance="calibrated",
    source="a test-only law moving two protons from N to P and nothing else, never shipped",
)


def proton_world():
    """held_world with H+ at pH 7.2 in the cell and 7.0 in the bath, and three proton uniports:
    two naming H for the proton readouts, N the cell for one and the bath for the other, and one
    naming none."""

    def uniport(name, n_end, **over):
        return dict(
            id=name,
            host="membrane_0",
            law=UNIPORT.law_id,
            orientation={"N": n_end},
            capacity_fmol_s=0.01,
            roles={"H": "H"},
            parameters={},
            held_rows=[],
            **over,
        )

    raw = tk.held_world(
        uniport("u_a", "a", proton_readout="H"),
        uniport("u_b", "b", proton_readout="H"),
        uniport("u_0", "a"),
    )
    return add_species(raw, "H", 1, 0.0, {"cell_0": 10.0**-4.2, "bath_0": 10.0**-4.0})


def test_the_proton_readouts_tie_delta_p_to_a_pure_proton_modes_x_with_beards_sign():
    """K4: delta psi = phi_P - phi_N and delta p = delta psi + (RT/F) ln(h_P / h_N) per asking
    population, so a mode moving two protons from N to P alone has RT x = 2 F delta p, at set
    potentials and through the core's observations (the stage read, the field's potentials).
    Turning N to the other end flips both; a population naming no row reads 0, and a definition
    without the key keeps today's entry, fields and columns. Planted: either sign flipped (delta
    psi as phi_N - phi_P, or ln(h_N / h_P)) breaks the tie. The run view states both as
    differences P less N, and the counts' N-to-P orientation."""
    from cells.execution.state import initialise
    from cells.records import run_view

    raw = proton_world()
    with mono_scoped(UNIPORT):
        spec = parse_spec(copy.deepcopy(raw))
        structure, state, p, control = start(spec)
        impl = get_model(spec.model)
        history = impl.STATE_TYPE(*(np.asarray(v)[None] for v in state))
        observed = impl.observe_history(np.zeros(1), history, p, [0.0], spec)
        plan = run_view.prepare(spec, run_view.Request(), layout=initialise(spec).layout)
        view = plan.view(run_view.single_file_bases([0.0], [0.0]), "write_run")
        for entry in raw["model"]["transporters"]:  # The same world without the key.
            entry.pop("proton_readout", None)
        bare = surface_pump_v3.structure(parse_spec(raw).model).kinds
    declaration = dict(spec.model.kinds)[transporter.KIND_ID]
    assert transporter.to_dict(declaration) == proton_world()["model"]["transporters"]
    ((_, entry),) = structure.kinds
    assert entry == transporter.CycleAxis((UNIPORT.law_id,), True)
    bound = kind_registry.bound(transporter.TRANSPORTER, entry)
    assert bound.readout_columns[-2:] == transporter.PROTON_READOUT_COLUMNS
    assert set(transporter.PROTON_READOUT_FIELDS) <= set(type(p)._fields)
    ((_, entry),) = bare  # Without the key: today's entry, fields and columns.
    assert entry == transporter.CycleAxis((UNIPORT.law_id,))
    bound = kind_registry.bound(transporter.TRANSPORTER, entry)
    assert bound.readout_columns == transporter.GENERAL_READOUT_COLUMNS
    assert not set(transporter.PROTON_READOUT_FIELDS) & set(bound.layout_fields)

    def ties(rt_x, delta_p):
        return np.allclose(rt_x, 2.0 * F * delta_p, rtol=1e-12, atol=0.0)

    potentials = potentials_for(p, -0.15, 0.0)
    _, rt_x, _, dpsi, dp = transporter.readouts(state, state, potentials, control, p, xp=np)
    observed_dp = observed.cycle_proton_motive_force_V[0]
    observed_rt_x = observed.cycle_free_energy_J_mol[0]
    assert dpsi[0] == 0.15 and dpsi[1] == -0.15 and dp[1] == -dp[0]  # N at the bath: flipped.
    log_ratio = 0.2 * math.log(10.0)  # ln(h_bath / h_cell)
    expected = 0.15 + R * spec.model.temperature_K / F * log_ratio
    assert dp[0] == pytest.approx(expected, rel=1e-12)
    assert ties(rt_x[0, :2], dp[:2]) and ties(observed_rt_x[0, :2], observed_dp[:2])
    assert observed_dp[0] != 0 and observed_dp[1] == -observed_dp[0]
    assert dpsi[2] == dp[2] == 0 and rt_x[0, 2] != 0  # Naming no row: 0, its x read as before.
    assert observed.cycle_membrane_potential_V[0][2] == observed_dp[2] == 0
    chem = dp - dpsi
    for planted in (chem - dpsi, dpsi - chem):  # Planted: each sign flipped.
        assert not ties(rt_x[0, :2], planted[:2])
    records = {r["field"]: r for r in view["records"]}
    for column in transporter.PROTON_READOUT_COLUMNS:
        record = records[column]
        assert record["unit"] == "V" and record["kind"] == "level", record
        assert (record["difference"]["plus"], record["difference"]["minus"]) == ("P", "N")
    count = records["cycle_count"]["sign"]
    assert (count["from"], count["to"]) == ("N", "P")
    run_view.validate(view)


def test_an_asking_population_reads_out_its_share_of_the_current_and_clamped_rates_agree():
    """FR-34 (D251, D252): cycle_current_A is each asking population's current through its host in
    A, outward-positive (end a to end b, the cell to the bath here): e times the charge its modes
    move N to P, turned where N is end b. A population that does not ask reads 0, and the H row's
    share of the patch's own outward flux is the three uniports' currents. clamped_rates at the
    row's own voltage gives the readouts' J and current exactly, and FR-34's control holds to
    rounding: half the availability, half the current. Without the key the world keeps its entry,
    fields and columns. The key round-trips, a non-boolean is refused, and the run view states the
    column's unit, kind and sign. Planted: the current left in the counts' N-to-P orientation
    misses u_b's, whose N is the bath. Parses and observes one world, without stepping: about 3 s."""
    from cells.execution.state import initialise
    from cells.records import run_view

    raw = proton_world()
    for entry in raw["model"]["transporters"][:2]:  # u_a (N the cell) and u_b (N the bath).
        entry[transporter.CURRENT_READOUT_KEY] = True
    with mono_scoped(UNIPORT):
        spec = parse_spec(copy.deepcopy(raw))
        structure, state, p, control = start(spec)
        impl = get_model(spec.model)
        history = impl.STATE_TYPE(*(np.asarray(v)[None] for v in state))
        observed = impl.observe_history(np.zeros(1), history, p, [0.0], spec)
        plan = run_view.prepare(spec, run_view.Request(), layout=initialise(spec).layout)
        view = plan.view(run_view.single_file_bases([0.0], [0.0]), "write_run")
        field = surface_pump_v3.readouts(state, control, p, xp=np, structure=structure).field
        bare_raw = copy.deepcopy(raw)
        for entry in bare_raw["model"]["transporters"]:
            entry.pop(transporter.CURRENT_READOUT_KEY, None)
        bare = surface_pump_v3.structure(parse_spec(bare_raw).model).kinds
        planted = copy.deepcopy(raw)
        planted["model"]["transporters"][0][transporter.CURRENT_READOUT_KEY] = "yes"
        with pytest.raises(ConfigError, match="current_readout is true or false"):
            parse_spec(planted)
    declaration = dict(spec.model.kinds)[transporter.KIND_ID]
    assert transporter.to_dict(declaration) == raw["model"]["transporters"]
    ((_, entry),) = structure.kinds
    assert entry == transporter.CycleAxis((UNIPORT.law_id,), True, False, True)
    bound = kind_registry.bound(transporter.TRANSPORTER, entry)
    assert bound.readout_columns[-1:] == transporter.CURRENT_READOUT_COLUMNS
    ((_, entry),) = bare  # Without the key: today's entry, fields and columns.
    assert entry == transporter.CycleAxis((UNIPORT.law_id,), True)
    bound = kind_registry.bound(transporter.TRANSPORTER, entry)
    assert not set(transporter.CURRENT_READOUT_COLUMNS) & set(bound.readout_columns)
    assert not set(transporter.CURRENT_READOUT_FIELDS) & set(bound.layout_fields)

    potentials = potentials_for(p, -0.15, 0.0)
    rate, *_, current = transporter.readouts(state, state, potentials, control, p, xp=np)
    toward_p = 2.0 * CHARGE_PER_FMOL * rate[0]  # Each moves 2 H+ from N to P per cycle.
    assert current[0] == toward_p[0] != 0 and current[1] == -toward_p[1] != 0  # u_b: N the bath.
    assert current[2] == 0 and rate[0, 2] != 0  # u_0 does not ask.
    assert current[1] != toward_p[1]  # Planted: the counts' orientation, not end a to end b.
    volts = np.full(3, potentials[0] - potentials[p.active.size])  # phi_cell - phi_bath.
    clamped, at_volts = transporter.clamped_rates(state, control, p, volts)
    assert np.array_equal(clamped, rate) and np.array_equal(at_volts[:2], current[:2])
    halved = control._replace(cycle_availability=0.5 * control.cycle_availability)
    _, half = transporter.clamped_rates(state, halved, p, volts)
    assert half == pytest.approx(0.5 * at_volts, rel=4 * np.finfo(float).eps, abs=0.0)
    # Observed: the uniports' currents are the H row's share of the patch's outward flux.
    h_row = list(spec.model.species_ids).index("H")
    patch_h = CHARGE_PER_FMOL * float(np.asarray(observed.membrane_flux_fmol_s[0])[h_row, 0])
    observed_v = np.asarray(field.potential_V)
    own = np.full(3, observed_v[0] - observed_v[p.active.size])  # The row's phi_cell - phi_bath.
    _, all_current = transporter.clamped_rates(state, control, p, own)
    assert float(np.sum(all_current)) == pytest.approx(patch_h, rel=1e-12, abs=0.0)
    assert np.array_equal(
        np.asarray(observed.cycle_current_A[0]), np.where([True, True, False], all_current, 0.0)
    )
    record = {r["field"]: r for r in view["records"]}["cycle_current_A"]
    assert (record["unit"], record["kind"]) == ("A", "rate")
    assert (record["sign"]["from"], record["sign"]["to"]) == ("inside", "outside")
    run_view.validate(view)


# ------------------------------------------------------- moved fuel at a closure node (K1)

CLOSURE_HYDROLYSIS = law_registry.CycleLaw(
    "seamtest.cycle.closure_hydrolysis@1",
    (),
    (transporter.FINITE,),
    None,
    None,
    reads=("cells.binding.rapid_binding@1",),
    forms="base",
    cycle=CycleForm(
        kinetics="net_flow",
        roles=(("ATP", -4), ("ADP", -3), ("Pi", -2), ("H", 1)),
        rows=(("ATP", "N"), ("ADP", "N"), ("Pi", "N"), ("H", "N")),
        modes=(("hydrolysis", (-1, 1, 1, 1)),),
        flux_terms=((FluxTerm(1.0, (-1, 1, 1, 1)),),),
        fuel_roles=("ATP", "ADP", "Pi"),
    ),
    host=transporter.KIND_ID,
    provenance="calibrated",
    source="a test-only base-form hydrolysis on finite fuel releasing its proton at N (K1), never "
    "shipped",
)


MU_H_SHIFT = 5.0  # H's mu°/RT off 0, so its standard part is not invisible to the ledger.


INHIBITED_HYDROLYSIS = law_registry.CycleLaw(
    "seamtest.cycle.inhibited_hydrolysis@1",
    (),
    (transporter.FINITE,),
    None,
    None,
    reads=("cells.binding.rapid_binding@1",),
    forms="base",
    cycle=CycleForm(
        kinetics="monomial",
        roles=(("ATP", -4), ("ADP", -3), ("Pi", -2), ("H", 1)),
        rows=(("ATP", "N"), ("ADP", "N"), ("Pi", "N"), ("H", "N")),
        modes=(("hydrolysis", (-1, 1, 1, 1)),),
        fuel_roles=("ATP", "ADP", "Pi"),
        monomial=forms.MonomialForm((
            forms.MonomialRate(
                log_k=-12.0,
                orders=((forms.Reference("ATP", "N"), 1.0), (forms.Reference("H", "N"), -1.0)),
            ),
        )),
    ),
    host=transporter.KIND_ID,
    provenance="calibrated",
    source="a test-only hydrolysis first order in free ATP and inhibited by free h (K3b), never "
    "shipped",
)  # fmt: skip


@contextlib.contextmanager
def closure_scoped():
    """The transporter and the binding closure's kind, the test laws, CLOSURE_HYDROLYSIS and the
    inhibited hydrolysis."""
    laws = law_registry.BUILTIN.extended(*TEST_LAWS, CLOSURE_HYDROLYSIS, INHIBITED_HYDROLYSIS)
    with tk.scoped(*tk.CHARGED_KINDS), law_registry.scope(laws):
        yield


def closure_fuel_world(closure="general", n_end="a", lumped=False, binder=False):
    """The binding owner's buffered cell (B binds H at the cell; every route, channel and pump at
    availability 0) with ATP4-, ADP3- and Pi2- rows, and one population hydrolysing ATP at the cell
    on finite fuel, its proton released into the cell's H row: fuel moving where protons move.
    H's potential is moved off 0 (and HB's with it, so B's binding constant is kept), so that a
    proton's standard part counted twice would show in the energy ledger. The fuel rows have no
    forms: the species registry refuses every mover of a row with forms (check_two_form_rows), a
    closure's binder included. closure: "general", cells.binding.rapid_binding@1 holding H at the cell;
    "version 1", cells.kind.rapid_proton_buffer@1 there; or "no proton row", the general closure declaring
    none. n_end "b" puts the population's N, and so its fuel and H, at the bath. lumped adds the
    built-in neutral law on finite fuel at the cell (transformed potentials: no base forms), its
    role Y and its lumped fuel nATP, nADP and nPi neutral rows that no closure holds. binder makes
    ATP a binder of the general closure at the cell (its form HATP, pK 7.8; the registry defers its
    base-form move to the closure's admission) and runs the inhibited hydrolysis on it."""
    from cells.kinds import proton_buffer
    from tests.unit.test_proton_buffer_kind import buffered_world
    from tests.unit.test_rapid_binding_world import general as closed

    raw = buffered_world(quiet=True)
    rows = {e["id"]: e for e in raw["model"]["species"]}
    rows["H"]["standard_mu_RT"] += MU_H_SHIFT
    rows["B"]["protonated_standard_mu_RT"] += MU_H_SHIFT
    if closure != "version 1":
        raw = closed(raw)
    m = raw["model"]
    if closure == "no proton row":
        del m[proton_buffer.MODEL_KEY][0]["proton_row"]
    cell, bath = m["cells"][0]["id"], m["extracellular"][0]["id"]
    fuel = (("ATP", -4, 0.0, 2.0), ("ADP", -3, -9.0, 0.2), ("Pi", -2, -6.0, 1.0))
    for sid, z, mu_RT, mM in fuel:
        add_species(raw, sid, z, mu_RT, {cell: mM, bath: mM})
    if binder:
        atp = next(e for e in m["species"] if e["id"] == "ATP")
        hatp = atp["standard_mu_RT"] + rows["H"]["standard_mu_RT"] - 7.8 * math.log(10.0)
        atp["forms"] = [dict(id="HATP", counts={"H": 1}, standard_mu_RT=hatp)]
        (read,) = m[proton_buffer.MODEL_KEY]
        read["binders"][cell] = sorted([*read["binders"][cell], "ATP"])
        read["k_on_per_mM_s"]["ATP"] = {"H": 1e7}
    m[transporter.MODEL_KEY] = [
        dict(
            id="hydrolysis_0",
            host=m["membranes"][0]["id"],
            law=(INHIBITED_HYDROLYSIS if binder else CLOSURE_HYDROLYSIS).law_id,
            orientation={"N": n_end},
            capacity_fmol_s=0.05,
            roles={"ATP": "ATP", "ADP": "ADP", "Pi": "Pi", "H": "H"},
            parameters={},
            held_rows=[],
        )
    ]
    if lumped:
        neutral = (("Y", 0.0, 1.0), ("nATP", 0.0, 2.0), ("nADP", -6.0, 0.2), ("nPi", -6.0, 1.0))
        for sid, mu_RT, mM in neutral:
            add_species(raw, sid, 0, mu_RT, {cell: mM, bath: mM})
        m[transporter.MODEL_KEY].append(
            dict(
                id="lumped_0",
                host=m["membranes"][0]["id"],
                law=transporter.NEUTRAL_LAW,
                orientation={"N": "a"},
                capacity_fmol_s=0.01,
                roles={"role": "Y", "ATP": "nATP", "ADP": "nADP", "Pi": "nPi"},
                parameters=dict(stoichiometry=1, km_role_mM=1.0, km_atp_mM=0.1),
                held_rows=[],
            )
        )
    return raw


def test_moved_fuel_at_a_general_closures_proton_row_runs_and_its_energy_closes():
    """K1, §5.2's one exception: fuel may move at a node whose proton row moves where a general
    binding closure holds that row. Four steps of a population hydrolysing ATP at the cell, whose
    H the general closure holds: the cycles run, the cell's ATP, ADP, Pi and H totals change by
    their counts, and every ledger closes, the energy ledger with the population's standard part,
    the closure's S_c and @3's ideal terms (the binding owner's split). Planted, each refused at
    the definition by §5.2's boundary: version 1's buffer at the cell; a general closure that
    declares no proton row; the population's N at the bath, where the closure holds nothing; and
    the built-in neutral law on lumped finite fuel at the cell (no base forms). Planted too,
    stepped once: the population's g° shifted by 1 (its heat then booked from a wrong x, RT per
    cycle, a fifth of a proton's standard part counted twice), which the energy ledger refuses.
    The population names H for K4's readouts: at the buffered cell, delta p's proton term is
    (RT/F) ln(h_bath / h_cell) of the closure's free h, about -12 mV, not of the stored totals,
    about -357 mV (@3's observations at the start)."""

    def run(spec, impl, p, steps=4):
        state, _ = impl.initial_values(spec)
        control = impl.Control(*(v[0] for v in control_values(spec, [0.0])))
        states = [state]
        for _ in range(steps):
            state, valid = impl.imex_step(state, spec.execution.dt, control, p, xp=np)
            assert bool(valid)
            states.append(state)
        history = impl.STATE_TYPE(*(np.stack(v) for v in zip(*states, strict=True)))
        impl.check_values(history, spec, steps=np.arange(len(states)))  # Every ledger closes.
        return states

    from cells.kinds import proton_buffer

    raw = closure_fuel_world()
    raw["model"][transporter.MODEL_KEY][0]["proton_readout"] = "H"  # K4's readouts too.
    with closure_scoped():
        spec = parse_spec(raw)
        impl = get_model(spec.model)
        _, p = impl.initial_values(spec)
        states = run(spec, impl, p)
        history = impl.STATE_TYPE(*(np.asarray(v)[None] for v in states[0]))
        observed = impl.observe_history(np.zeros(1), history, p, [0.0], spec)
        read, read_ok = proton_buffer.stage_read(states[0], p, xp=np)
        shifted = p._replace(cycle_standard_RT=p.cycle_standard_RT + 1.0)
        with pytest.raises(NumericalError, match="energy"):  # Planted: the ledger sees it.
            run(spec, impl, shifted, steps=1)
        for planted in (
            dict(closure="version 1"),
            dict(closure="no proton row"),
            dict(n_end="b"),  # The fuel and H at the bath, where the closure holds nothing.
            dict(lumped=True),  # A law without base forms at the closure's node.
        ):
            with pytest.raises(ConfigError, match="§5.2's boundary"):
                parse_spec(closure_fuel_world(**planted))
    cycles = float(states[-1].cycle_count[0, 0])
    assert cycles > 0
    ids = list(spec.model.species_ids)
    moved = states[-1].amount_increment[:, 0] - states[0].amount_increment[:, 0]
    for species, n in (("ATP", -1), ("ADP", 1), ("Pi", 1), ("H", 1)):
        assert moved[ids.index(species)] == pytest.approx(n * cycles, rel=1e-9), species

    def h_ratio(s):  # h at the bath over h at the cell, of state s's H rows.
        h = ids.index("H")
        cell = (p.amount_reference + s.amount_increment)[h, 0] / p.volume[0]
        bath = (p.extracellular_amount_reference + s.extracellular_amount_increment)[h, 0]
        return bath / p.extracellular_volume[0] / cell

    assert bool(read_ok)
    delta_p = observed.cycle_proton_motive_force_V[0][0]
    term = float(delta_p - observed.cycle_membrane_potential_V[0][0])
    rt_f = R * spec.model.temperature_K / F
    assert term == pytest.approx(rt_f * math.log(h_ratio(read)), rel=1e-9)  # Free h.
    assert term - rt_f * math.log(h_ratio(states[0])) > 0.3  # Not the stored totals' (planted).
    # K3b, at the start (no step): with ATP a binder of the closure, ATP's material slope runs
    # through the closure's derivative, its own D and free h's through the inhibition, and bounds
    # the central difference of its rate against its stored total; planted: through the free
    # amount instead (too tight by total over free) and through D's diagonal alone (too loose).
    with closure_scoped():
        spec = parse_spec(closure_fuel_world(binder=True))
        impl = get_model(spec.model)
        state, p = impl.initial_values(spec)
        control = impl.Control(*(v[0] for v in control_values(spec, [0.0])))
        volts = potentials_for(p, 0.0, 0.0)

        def flux(s):
            read, ok = proton_buffer.stage_read(s, p, xp=np)
            assert bool(ok)
            return float(transporter._evaluate(read, volts, control, p, xp=np).j[0, 0]), read

        j, read = flux(state)
        slopes, _ = transporter._material_slopes(read, volts, control, p, xp=np)
        e = transporter._evaluate(read, volts, control, p, xp=np)
        d, held = proton_buffer.free_log_sensitivity(read, p, xp=np)
    ids = list(spec.model.species_ids)
    a, h = ids.index("ATP"), ids.index("H")
    assert bool(held[a, 0]) and bool(held[h, 0]) and j > 0
    total = float((p.amount_reference + state.amount_increment)[a, 0])
    delta = 1e-4 * total  # Its curvature error ~1e-8; the closure's solve noise far below.
    moved = {}
    for sign in (1, -1):
        shifted = state.amount_increment.copy()
        shifted[a, 0] += sign * delta
        moved[sign], _ = flux(state._replace(amount_increment=shifted))
    central = abs(moved[1] - moved[-1]) / (2 * delta)  # |dJ/dn_ATP| at the cell (1/s)
    k = 0  # Row 0 is ATP at N, the cell.
    g = np.abs(e.d_j_d_ln_c[0, :, 0])  # Rows ATP, ADP, Pi, H.
    through = g[0] * abs(d[a, a, 0]) + g[3] * abs(d[h, a, 0])  # ATP's own term and free h's.
    assert float(slopes[k, 0]) == pytest.approx(through, rel=1e-12)
    assert float(slopes[k, 0]) == pytest.approx(central, rel=1e-5)  # The terms add: exact here.
    free = float((p.amount_reference + read.amount_increment)[a, 0])
    assert g[0] / free > 2.0 * central  # Planted: through the free amount, too tight.
    assert g[0] * abs(d[a, a, 0]) < 0.97 * central  # Planted: D's diagonal alone, too loose.


# ------------------------------------------------------------------- chemistry at P (K3)

Q_CYCLE = (-1, 1, -2, 2, -2, 4)  # QH2 + 2 Cox+ (P) + 2 H+ (N) -> Q + 2 Cred (P) + 4 H+ (P)


def p_redox(forms="base"):
    """A test-only cytochrome c reducer at P, complex III's net Q cycle on charged cytochrome c
    forms (Cox+ to Cred), saturating in Cox, its moves in base forms read through cells.binding.rapid_binding@1
    (never shipped)."""
    return law_registry.CycleLaw(
        "seamtest.cycle.p_side_redox@1",
        (),
        (),
        None,
        None,
        reads=("cells.binding.rapid_binding@1",),
        forms=forms,
        cycle=CycleForm(
            kinetics="factored",
            roles=(("QH2", 0), ("Q", 0), ("Cox", 1), ("Cred", 0), ("H", 1)),
            rows=(("QH2", "N"), ("Q", "N"), ("Cox", "P"), ("Cred", "P"), ("H", "N"), ("H", "P")),
            modes=(("q_cycle", Q_CYCLE),),
            saturation=((Saturation(("Cox", "P"), 1.0, 1),),),
        ),
        host=transporter.KIND_ID,
        provenance="calibrated",
        source="a test-only cytochrome c reducer at P (K3), never shipped",
    )


@contextlib.contextmanager
def p_redox_scoped(*kinds, law=None):
    laws = law_registry.BUILTIN.extended(*TEST_LAWS, law or p_redox())
    with tk.scoped(*(kinds or tk.CHARGED_KINDS)), law_registry.scope(laws):
        yield


def p_redox_world():
    """The binding owner's buffered cell under the general closure (H held at the cell; H's
    potential off 0, HB's with it) with Q, QH2 and cytochrome c's two forms, Cox+ and Cred, at
    distinct nonzero potentials, and one reducer whose N is the bath (end b): P is the buffered
    cell, so the mode's P rows meet §5.2's admission at the closure's H row. Its Cox pool is small,
    so Cox's material slope leads the cell's."""
    from tests.unit.test_proton_buffer_kind import buffered_world
    from tests.unit.test_rapid_binding_world import general as closed

    raw = buffered_world(quiet=True)
    rows = {e["id"]: e for e in raw["model"]["species"]}
    rows["H"]["standard_mu_RT"] += MU_H_SHIFT
    rows["B"]["protonated_standard_mu_RT"] += MU_H_SHIFT
    raw = closed(raw)
    m = raw["model"]
    cell, bath = m["cells"][0]["id"], m["extracellular"][0]["id"]
    redox = (
        ("QH2", 0, 0.0, 1.0),
        ("Q", 0, -8.0, 0.5),
        ("Cox", 1, -3.0, 0.02),
        ("Cred", 0, 2.0, 0.5),
    )
    for sid, z, mu_RT, mM in redox:
        add_species(raw, sid, z, mu_RT, {cell: mM, bath: mM})
    m[transporter.MODEL_KEY] = [
        dict(
            id="redox_0",
            host=m["membranes"][0]["id"],
            law="seamtest.cycle.p_side_redox@1",
            orientation={"N": "b"},
            capacity_fmol_s=0.05,
            roles={"QH2": "QH2", "Q": "Q", "Cox": "Cox", "Cred": "Cred", "H": "H"},
            parameters={},
            held_rows=[],
        )
    ]
    return raw


def test_a_mode_converting_cytochrome_c_at_p_moves_bounds_and_books_it_there():
    """K3: a mode that changes a species at P without changing it at N. Admitted, with its P rows
    through §5.2's admission at the closure's H row (planted: the law without base forms is
    refused there). At the start: the material term bounds the charged Cox+ row at P, its slope
    |nu dJ/dn| from the evaluation's own derivative (planted: without K3's rows the cell's term is
    far smaller); the membrane flux reads every P-side change as a crossing, so its charge is the
    patch's current, -q J outward with N at the bath. Four steps: the P rows move at the cell by
    their counts and every ledger closes, the energy ledger with the conversions' standard parts
    (planted: the P-side change booked at N, which the cell's material ledger refuses; and, stepped
    once, the population's g° shifted by 1, which the energy ledger refuses)."""

    def run(impl, spec, p, control, steps=4):
        state, _ = impl.initial_values(spec)
        states = [state]
        for _ in range(steps):
            state, valid = impl.imex_step(state, spec.execution.dt, control, p, xp=np)
            assert bool(valid)
            states.append(state)
        history = impl.STATE_TYPE(*(np.stack(v) for v in zip(*states, strict=True)))
        impl.check_values(history, spec, steps=np.arange(len(states)))  # Every ledger closes.
        return states, history

    with p_redox_scoped():
        spec = parse_spec(p_redox_world())
        impl = get_model(spec.model)
        _, p = impl.initial_values(spec)
        control = impl.Control(*(v[0] for v in control_values(spec, [0.0])))
        states, history = run(impl, spec, p, control)
        shifted = p._replace(cycle_standard_RT=p.cycle_standard_RT + 1.0)
        with pytest.raises(NumericalError, match="energy"):  # Planted: the ledger sees it.
            run(impl, spec, shifted, control, steps=1)
    with p_redox_scoped(law=p_redox(forms=None)), pytest.raises(ConfigError, match="base forms"):
        parse_spec(p_redox_world())
    booked_at_n = dataclasses.replace(
        transporter.TRANSPORTER,
        ledger_terms=lambda state, p, *, xp: transporter.ledger_terms(
            state, p._replace(cycle_row_at_n=xp.ones_like(p.cycle_row_at_n)), xp=xp
        ),
    )
    from cells.kinds import proton_buffer

    with p_redox_scoped(booked_at_n, proton_buffer.PROTON_BUFFER):  # Planted: P booked at N.
        with pytest.raises(NumericalError, match="accounting failed: local"):
            get_model(spec.model).check_values(history, spec, steps=np.arange(len(states)))
    entry = dict(impl.structure.kinds)[transporter.KIND_ID]
    assert entry.end_chemistry and "cycle_row_end_chemistry" in type(p)._fields
    ids, k = list(spec.model.species_ids), 2  # Row 2 is Cox at P.
    potentials = potentials_for(p, 0.0, 0.0)
    read, read_ok = proton_buffer.stage_read(states[0], p, xp=np)  # Free h at the cell.
    assert bool(read_ok)
    e = transporter._evaluate(read, potentials, control, p, xp=np)
    amount = (p.amount_reference + read.amount_increment)[ids.index("Cox"), 0]
    slope = abs(2.0 * float(e.d_j_d_ln_c[0, k, 0])) / float(amount)
    term = transporter.material_term(read, potentials, control, p, xp=np)
    assert float(term[0]) == pytest.approx(slope, rel=1e-12)  # The cell's term is Cox's slope.
    without = p._replace(cycle_row_end_chemistry=np.zeros_like(p.cycle_row_end_chemistry))
    assert float(transporter.material_term(read, potentials, control, without, xp=np)[0]) < (
        1e-3 * slope
    )
    rates = transporter.rates(read, potentials, control, p, xp=np)
    j = float(rates.derivatives["cycle_count"][0, 0])
    charge = float(np.sum(np.asarray(spec.model.valence) * rates.membrane_flux[:, 0]))
    assert j > 0 and charge == pytest.approx(-2.0 * j, rel=1e-12)  # q = 2, outward is P to N.
    cycles = float(states[-1].cycle_count[0, 0])
    moved = states[-1].amount_increment[:, 0] - states[0].amount_increment[:, 0]
    for species, n in (("Cox", -2), ("Cred", 2), ("H", 4)):
        assert moved[ids.index(species)] == pytest.approx(n * cycles, rel=1e-9), species


# ------------------------------------------------------ P at a finite outside node (K3b)

P_ACID = law_registry.CycleLaw(
    "seamtest.cycle.p_side_acid@1",
    (),
    (),
    None,
    None,
    reads=("cells.binding.rapid_binding@1",),
    forms="base",
    cycle=CycleForm(
        kinetics="factored",
        roles=(("HA", 0), ("A", -1), ("H", 1)),
        rows=(("HA", "P"), ("A", "P"), ("H", "P")),
        modes=(("release", (-1, 1, 1)),),
        saturation=((Saturation(("HA", "P"), 1.0, 1),),),
    ),
    host=transporter.KIND_ID,
    provenance="calibrated",
    source="a test-only acid releasing its proton at P only (K3b), never shipped",
)


def lumen_acid_world(closure_at_lumen):
    """FR-4's development world under the general closure (the binding owner's lumen_general), its
    lumen a finite outside node, with an acid HA and its base A- at every node and one population
    on the bounding patch, N at the cell and P at the lumen (host P's orientation), releasing H+
    from HA at P only. Without the closure at the lumen, the closure holds the cell's rows alone
    and B_L is a plain row."""
    from tests.unit.test_rapid_binding_world import fr, lumen_general

    raw = lumen_general()
    m = raw["model"]
    if not closure_at_lumen:
        (read,) = m["stage_reads"]
        read["binders"] = {fr.CELL: ["B_c"]}
        read["k_on_per_mM_s"] = {"B_c": {"H": 1e7}}
        del next(e for e in m["species"] if e["id"] == "B_L")["forms"]
    nodes = [node["id"] for node in (*m["cells"], *m["extracellular"])]
    for sid, z, mu_RT, mM in (("HA", 0, 0.0, 1.0), ("A", -1, -2.0, 0.1)):
        add_species(raw, sid, z, mu_RT, dict.fromkeys(nodes, mM))
    m[transporter.MODEL_KEY] = [
        dict(
            id="acid_0",
            host="bounding_0",
            law=P_ACID.law_id,
            orientation={"N": "a"},
            capacity_fmol_s=0.01,
            roles={"HA": "HA", "A": "A", "H": "H"},
            parameters={},
            held_rows=[],
        )
    ]
    return raw


@pytest.mark.parametrize("closure_at_lumen", (True, False))
def test_p_at_a_finite_outside_node_books_and_bounds_with_and_without_a_closure(closure_at_lumen):
    """K3b (b), host P's orientation: N at the cell, P at FR-4's lumen, a finite outside node. Two
    steps of an acid releasing H+ at P only: the lumen's rows move by their counts and every ledger
    closes. The H row it changes at P only is bounded through the closure's derivative where the
    closure holds the lumen's H, by sum_i |dJ/d ln c_i| |D_iH| and far below its free amount's
    slope (the buffer's capacity), and through the free amount where it does not."""
    from cells.kinds import proton_buffer

    laws = law_registry.BUILTIN.extended(*TEST_LAWS, P_ACID)
    with tk.scoped(*tk.CHARGED_KINDS), law_registry.scope(laws):
        spec = parse_spec(lumen_acid_world(closure_at_lumen))
        impl = get_model(spec.model)
        state, p = impl.initial_values(spec)
        control = impl.Control(*(v[0] for v in control_values(spec, [0.0])))
        states = [state]
        for _ in range(2):
            state, valid = impl.imex_step(state, spec.execution.dt, control, p, xp=np)
            assert bool(valid)
            states.append(state)
        history = impl.STATE_TYPE(*(np.stack(v) for v in zip(*states, strict=True)))
        impl.check_values(history, spec, steps=np.arange(len(states)))  # Every ledger closes.
        read, read_ok = proton_buffer.stage_read(states[0], p, xp=np)
        volts = potentials_for(p, 0.0, 0.0)
        slopes, row_node = transporter._material_slopes(read, volts, control, p, xp=np)
        e = transporter._evaluate(read, volts, control, p, xp=np)
        d, held = proton_buffer.free_log_sensitivity(read, p, xp=np)
    ids = list(spec.model.species_ids)
    n = len(spec.model.cells)
    o = [x.id for x in spec.model.extracellular].index("lumen_0")
    cycles = float(states[-1].cycle_count[0, 0])
    before, after = (s.extracellular_amount_increment[:, o] for s in (states[0], states[-1]))
    assert bool(read_ok) and cycles > 0
    for species, count in (("HA", -1), ("A", 1), ("H", 1)):
        moved = after[ids.index(species)] - before[ids.index(species)]
        assert moved == pytest.approx(count * cycles, rel=1e-9), species
    k, h = 2, ids.index("H")  # Row 2 is H at P, the lumen.
    assert int(row_node[k, 0]) == n + o and bool(held[h, n + o]) == closure_at_lumen
    g = np.abs(e.d_j_d_ln_c[0, :, 0])
    free_h = float((p.extracellular_amount_reference + read.extracellular_amount_increment)[h, o])
    by_amount = g[k] / free_h
    slope = float(slopes[k, 0])
    if closure_at_lumen:
        through = sum(g[i] * abs(d[ids.index(s), h, n + o]) for i, s in enumerate(("HA", "A", "H")))
        assert slope == pytest.approx(through, rel=1e-12) and 0 < slope < 1e-2 * by_amount
    else:
        assert slope == pytest.approx(by_amount, rel=1e-12) and slope > 0


# ------------------------------------------- four laws against their own rate equations
# The sodium-calcium exchange (a synthetic rate form), ATP-driven transport of one species on held
# fuel, and two electroneutral symports (manufactured rate forms), on one small world of this file's
# own: heredity cell D's rows with calcium, closed, its bath finite and the gauge, with no pump,
# channel or permeability, so nothing moves but the populations. Each law's reference is its rate
# equation and the moved species' electrochemical potentials, as its module writes them, in 60-digit
# decimals from the SI constants: independent of the forms, not code-blind.

SI_F = Decimal("6.02214076e23") * Decimal("1.602176634e-19")  # C/mol
SI_R = Decimal("6.02214076e23") * Decimal("1.380649e-23")  # J/(mol K)
CORE_T_K = 310.0  # Heredity cell D's.
CORE_RT_F = float(SI_R * Decimal(CORE_T_K) / SI_F)
NA_CA_MM = dict(cell_0=dict(Ca=2e-4), bath_0=dict(Ca=1.8))  # The exchange's reversal: -30.0 mV.
NA_CA_NU = (3, -3, -1, 1)  # (Na, N), (Na, P), (Ca, N), (Ca, P) per forward cycle.
FUEL = ("ATP", "ADP", "Pi")
FUEL_MU = dict(ATP=3.0, ADP=-4.0, Pi=-2.5)  # RT, against 1 mM: hydrolysis has -9.5 RT.


def na_ca_entry(law=na_ca.DECLARED_ID, *, name="exchanger_0", k=0.5, km=(20.0, 1e-3), **over):
    """One population of the exchanger (or of `law`), its N the cell."""
    given = dict(
        id=name,
        capacity_fmol_s=k,
        roles={"Na": "Na", "Ca": "Ca"},
        parameters=dict(km_na_mM=km[0], km_ca_mM=km[1]),
    )
    given.update(over)
    return exchanger(law=law, **given)


def na_ca_world(*entries, volts=None, mM=NA_CA_MM, dt=1e-4):
    """Heredity cell D closed and bare: its bath finite and the gauge, no pump, channel or
    permeability; mM's species, calcium among them; the cell at `volts` (its own where None); and
    the exchangers."""
    raw = water_fixtures.heredity_cell("D", dt=dt, end_time=8 * dt)
    m, experiment = raw["model"], raw["experiment"]
    m["species"].append(dict(id="Ca", valence=2))
    z = {e["id"]: e["valence"] for e in m["species"]}
    (cell,), (bath,), (patch,) = m["cells"], m["extracellular"], m["membranes"]
    q = cell["initial_charge_C"] if volts is None else patch["capacitance_F"] * volts
    for node, charge in ((cell, q), (bath, -q)):
        amounts = node["initial_amount_fmol"]
        amounts.update({s: node["volume_pL"] * c for s, c in mM[node["id"]].items()})
        node["initial_charge_C"] = charge
        total = math.fsum(z[s] * n for s, n in amounts.items())
        node["fixed_charge_equivalent_fmol"] = charge / CHARGE_PER_FMOL - total
    bath["reservoir"], m["closure"]["gauge_reference"] = False, bath["id"]
    patch.update(pump=None, permeability_m_per_s=dict.fromkeys(z, 0.0))
    m["channels"], experiment["channel_controls"], experiment["pump_controls"] = [], [], []
    raw["execution"]["channel_capacity"] = 0
    raw["execution"]["material_balance_atol_fmol"]["Ca"] = 1e-10
    m[transporter.MODEL_KEY] = list(entries or [na_ca_entry()])
    return raw


def core_world(*entries, rows=None, **over):
    """na_ca_world with a divalent anion S, a neutral Y and the fuel, each {species: (valence, the
    registry's mu in RT against 1 mM, mM in the cell, mM in the bath)} of `rows`."""
    raw = na_ca_world(*entries, **over)
    raw["model"]["standard_concentration_mM"] = 1.0
    given = dict(
        S=(-2, 0.0, 2.0, 0.5),
        Y=(0, 0.0, 0.3, 1.0),
        ATP=(0, FUEL_MU["ATP"], 3.0, 1e-3),
        ADP=(0, FUEL_MU["ADP"], 0.4, 1e-3),
        Pi=(0, FUEL_MU["Pi"], 5.0, 1e-3),
    )
    for sid, (z, mu, cell, bath) in (given | (rows or {})).items():
        add_species(raw, sid, z, mu, {"cell_0": cell, "bath_0": bath})
    return raw


def na_ca_conc(raw):
    """(Na_N, Na_P, Ca_N, Ca_P) of a definition, in mM."""
    nodes = (*raw["model"]["cells"], *raw["model"]["extracellular"])
    return tuple(n["initial_amount_fmol"][s] / n["volume_pL"] for s in ("Na", "Ca") for n in nodes)


def na_ca_start(raw):
    """(spec, implementation, state, layout, control) at the start, inside the caller's scope."""
    spec = parse_spec(copy.deepcopy(raw))
    impl = get_model(spec.model)
    state, p = impl.initial_values(spec)
    return spec, impl, state, p, impl.Control(*(v[0] for v in control_values(spec, [0.0])))


class Judged(NamedTuple):
    """A population and its reference: its entry; the reference's rows as (species, end), their
    counts per cycle, which of them are held, and its charge per cycle from N to P; exact(conc, u),
    the reference's (J+, J-, x, the held rows' part of x) at its rows' mM and u = F (phi_N -
    phi_P)/RT in decimals; and the lowest x its domain admits."""

    entry: dict
    rows: tuple
    nu: tuple
    held: tuple
    q: int
    exact: object
    low: float = -math.inf


def both_ends(*species):
    return tuple((s, end) for s in species for end in ("N", "P"))


@functools.cache
def na_ca_exact(k, k_na, k_ca):
    """The exchange: J+ = k b^3 c e^(-u/2) / D and J- = k a^3 d e^(u/2) / D, and x from the
    electrochemical potentials of three Na+ moved from P to N and one Ca2+ from N to P."""
    k, k_na, k_ca = map(Decimal, (k, k_na, k_ca))

    def exact(conc, u):
        na_n, na_p, ca_n, ca_p = conc
        a, b, c, d = na_n / k_na, na_p / k_na, ca_n / k_ca, ca_p / k_ca
        per = k / ((1 + a**3 + b**3) * (1 + c + d))
        plus, minus = per * b**3 * c * (-u / 2).exp(), per * a**3 * d * (u / 2).exp()
        return plus, minus, 3 * ((na_n / na_p).ln() + u) - ((ca_n / ca_p).ln() + 2 * u), Decimal(0)

    return exact


@functools.cache
def pump_exact(z, n, k, km, km_atp):
    """The pump, in its rational form (one denominator, no 1 - e^x): J+ = k c_N^n ATP / D and J- = k
    ADP Pi e^g c_P^n e^(-n z u) / D with D = (K^n + c_N^n)(K_ATP + ATP) and g the fuel's standard
    part, at c0 = 1 mM; x from the hydrolysis and from n ions' electrochemical potentials."""
    k, km, km_atp = map(Decimal, (k, km, km_atp))
    g = Decimal(FUEL_MU["ADP"]) + Decimal(FUEL_MU["Pi"]) - Decimal(FUEL_MU["ATP"])

    def exact(conc, u):
        c_n, c_p, atp, adp, pi = conc
        per = k / ((km**n + c_n**n) * (km_atp + atp))
        minus = per * adp * pi * c_p**n * (g - n * z * u).exp()
        held = g + (adp * pi / atp).ln()
        return per * c_n**n * atp, minus, held + n * (c_p.ln() - (c_n.ln() + z * u)), held

    return exact


@functools.cache
def symport_exact(counts, k):
    """A symport of `counts` ions from P to N: J = k (P - N) / (P + N), which is k tanh(-x/2), with
    P and N the products of its rows' concentrations there, so x = ln (N / P)."""
    k = Decimal(k)

    def exact(conc, u):
        at_n, at_p = (
            math.prod(c**n for c, n in zip(conc[i::2], counts, strict=True)) for i in (0, 1)
        )
        return k * at_p / (at_p + at_n), k * at_n / (at_p + at_n), (at_n / at_p).ln(), Decimal(0)

    return exact


def na_ca_case(values, name="exchanger_0", law=na_ca.DECLARED_ID):
    k, *km = values
    entry = na_ca_entry(law, name=name, k=k, km=km)
    return Judged(entry, both_ends("Na", "Ca"), NA_CA_NU, (False,) * 4, -1, na_ca_exact(*values))


VALENCE = dict(Na=1, K=1, M=-1, Ca=2, S=-2, Y=0)


def pump_case(role, n, values, name="pump_0", law=atp_pump.DECLARED_ID, n_end="a"):
    """The pump (or `law`) moving n of `role` per ATP, values its (capacity, K, K_ATP)."""
    k, km, km_atp = values
    entry = exchanger(
        law,
        id=name,
        orientation={"N": n_end},
        capacity_fmol_s=k,
        roles=dict(role=role, **{s: s for s in FUEL}),
        parameters=dict(stoichiometry=n, km_role_mM=km, km_atp_mM=km_atp),
        held_rows=[[s, "N"] for s in FUEL],
    )
    rows = (*both_ends(role), *((s, "N") for s in FUEL))
    held, z = (False, False, True, True, True), VALENCE[role]
    exact = pump_exact(z, n, k, km, km_atp)
    return Judged(entry, rows, (-n, n, -1, 1, 1), held, n * z, exact, -80.0)


def symport_case(law, roles, counts, parameters, k, name="symport_0", n_end="a"):
    """A symport of the species of `roles` ({role: species}) at `counts`, from P to N."""
    entry = exchanger(
        law,
        id=name,
        orientation={"N": n_end},
        capacity_fmol_s=k,
        roles=dict(roles),
        parameters=dict(parameters),
    )
    nu = tuple(n if end == "N" else -n for n in counts for end in ("N", "P"))
    rows, held = both_ends(*roles.values()), (False,) * len(nu)
    return Judged(entry, rows, nu, held, 0, symport_exact(counts, k))


def nkcc_case(k, name="symport_0", law=nkcc.DECLARED_ID, n_end="a"):
    return symport_case(law, dict(Na="Na", K="K", anion="M"), (1, 1, 2), {}, k, name, n_end)


def salt_case(salts, k, name="symport_0", law=salt.DECLARED_ID, n_end="a"):
    """The configured symport of salts = (cation, anion, n_cation, n_anion)."""
    cation, anion, *counts = salts
    parameters = dict(zip(("n_cation", "n_anion"), counts, strict=True))
    roles = dict(cation=cation, anion=anion)
    return symport_case(law, roles, tuple(counts), parameters, k, name, n_end)


def put(spec, state, p, mM):
    """The state whose nodes hold mM = {species: (the cell's, the bath's)}, and the concentrations
    it gives back (each amount is a reference plus an increment, so it rounds)."""
    ids = list(spec.model.species_ids)
    inc, out = state.amount_increment.copy(), state.extracellular_amount_increment.copy()
    given = {}
    for s, (cell, bath) in mM.items():
        k = ids.index(s)
        inc[k, 0] = cell * p.volume[0] - p.amount_reference[k, 0]
        out[k, 0] = bath * p.extracellular_volume[0] - p.extracellular_amount_reference[k, 0]
        stored = p.extracellular_amount_reference[k, 0] + out[k, 0]
        given[s] = (
            float((p.amount_reference[k, 0] + inc[k, 0]) / p.volume[0]),
            float(stored / p.extracellular_volume[0]),
        )
    return state._replace(amount_increment=inc, extracellular_amount_increment=out), given


def own(case, mM, volts):
    """A case's rows' mM and its phi_N - phi_P (V), at the nodes' mM and the cell's voltage."""
    at_b = case.entry["orientation"]["N"] == "b"
    conc = tuple(mM[s][(end == "P") != at_b] for s, end in case.rows)
    return conc, -volts if at_b else volts


@functools.cache
def reference(exact, conc, volts):
    """exact's values at a state, its own detailed balance checked."""
    with localcontext() as ctx:
        ctx.prec = 60
        u = SI_F * Decimal(volts) / (SI_R * Decimal(CORE_T_K))
        plus, minus, x, held = exact(tuple(map(Decimal, conc)), u)
        assert abs(minus / plus / x.exp() - 1) < Decimal("1e-50")
        return plus, minus, x, held


@functools.cache
def reference_slopes(exact, conc, volts):
    """(dJ/dpsi, dJ/d ln c at each row), by central differences of the reference in decimals (their
    steps of 1e-20 leave an error far below a double's)."""
    with localcontext() as ctx:
        ctx.prec = 60
        h, out = Decimal("1e-20"), []
        u = SI_F * Decimal(volts) / (SI_R * Decimal(CORE_T_K))
        for row in (None, *range(len(conc))):
            ends = []
            for step in (h, -h):
                at = tuple(Decimal(c) * (1 + step if i == row else 1) for i, c in enumerate(conc))
                plus, minus, *_ = exact(at, u + (step if row is None else 0))
                ends.append(plus - minus)
            out.append((ends[0] - ends[1]) / (2 * h))
        return tuple(out)


def node_of(case, end):
    """0 (the cell) or 1 (the bath): the node of a case's end."""
    return int((end == "P") != (case.entry["orientation"]["N"] == "b"))


def own_rate(case, mM, volts, volumes, *, only=None, held=False, closed=None):
    """The reference's rate of a case's own material block (1/s): |nu dJ/dn| summed over the rows it
    moves, at the nodes' mM, the cell's voltage and the nodes' volumes (pL); at a row that a closure
    holds, through d ln c_free / dn_total, its value in `closed` by (species, node). Planted: over
    `only` some of its rows, or over the rows it holds too."""
    conc, own_volts = own(case, mM, volts)
    _, *slopes = reference_slopes(case.exact, conc, own_volts)
    total = []
    for (s, end), n, holds, c, d in zip(case.rows, case.nu, case.held, conc, slopes, strict=True):
        if (held or not holds) and (only is None or (s, end) in only):
            node = node_of(case, end)
            total.append(abs(n * float(d)) * (closed or {}).get((s, node), 1 / (c * volumes[node])))
    return math.fsum(total)


def moved_to(case, mM, volts, target):
    """The state (mM, V) moved to where the case's x is the target: by the voltage for a cycle that
    moves charge, else by raising the first moved row's concentration that takes x that way."""
    at_b = case.entry["orientation"]["N"] == "b"
    x = float(reference(case.exact, *own(case, mM, volts))[2])
    if case.q:
        shift = (x - target) / case.q * CORE_RT_F
        return mM, volts - shift if at_b else volts + shift
    (species, end), nu = next(
        (row, nu)
        for row, nu, held in zip(case.rows, case.nu, case.held, strict=True)
        if not held and (target - x) / nu >= 0
    )
    values = list(mM[species])
    values[(end == "P") != at_b] *= math.exp((target - x) / nu)
    return {**mM, species: tuple(values)}, volts


CRITERIA = {"rate", "slopes", "reversal", "cycle", "balance", "domain"}
OF_THE_FORM, OF_THE_COUNTS = {"rate", "slopes"}, CRITERIA
JUDGED_TOL = 2e-13  # Relative to the one-way scale J+ + J-, or to a one-way flux itself.
EDGES = (79.999999, 80.000001, -79.999999, -80.000001)  # x, about the domain's ends.


def cycle_misses(world, cases, states, bases):
    """{criterion: [P], whether each population misses it at some state}, for a started world
    (na_ca_start) and its populations' cases:
    - rate: J, J+ and J- are the reference's (JUDGED_TOL);
    - balance: x is the moved species' electrochemical free energy, so J+/J- = e^(-x); the heat is
      -RT J x and never negative, the guard holds, and the work is -RT J times the held rows' x;
    - cycle: each moved row changes by its count per cycle, a held row only in its supply, and the
      host carries the case's charge;
    - slopes: dJ/dpsi and each dJ/d ln c are the reference's differences, at the first six states;
    - reversal: each base state moved to x = -0.2, 0 and 0.2 gives J positive, 0 and negative;
    - domain: valid exactly where low <= x <= 80, at every state and at each base moved to EDGES."""
    spec, _, state, p, control = world
    misses = {name: np.zeros(len(cases), dtype=bool) for name in sorted(CRITERIA)}
    rt, rows = SI_R * Decimal(CORE_T_K), p.cycle_nu.shape[1]
    nu, held = (
        np.array([(*row, *(0,) * (rows - len(row))) for row in values]).T
        for values in ([c.nu for c in cases], [c.held for c in cases])
    )
    turned = np.array([c.entry["orientation"]["N"] == "b" for c in cases])
    q = np.array([c.q for c in cases]) * np.where(turned, -1, 1)  # From the cell to the bath.

    def near(name, j, value, exact, scale, tol=JUDGED_TOL):
        misses[name][j] |= not abs(Decimal(float(value)) - exact) <= Decimal(tol) * scale

    def at(mM, volts):
        s, given = put(spec, state, p, mM)
        potentials = np.array([volts, 0.0])
        with np.errstate(all="ignore"):  # A population moved far out overflows beside another.
            return s, potentials, transporter.probe(s, potentials, control, p, xp=np), given

    for i, (mM, volts) in enumerate(states):
        s, potentials, pr, given = at(mM, volts)
        m, pop, j = pr.modes, pr.populations, np.asarray(pr.modes.j[0])
        misses["balance"] |= ~((pop.heat_pJ_s >= 0) & (pop.guard <= 0))
        moved = np.abs(pr.rows.rate - np.where(held, 0, nu) * j)
        supplied = np.abs(pr.rows.held_supply + np.where(held, nu, 0) * j)
        misses["cycle"] |= np.any(np.maximum(moved, supplied) > 8 * U * np.abs(j), axis=0)
        misses["cycle"] |= np.abs(pop.charge_a_to_b_fmol_s - q * j) > 8 * U * np.abs(j)
        e = transporter._evaluate(s, potentials, control, p, xp=np) if i < 6 else None
        for n, case in enumerate(cases):
            conc, own_volts = own(case, given, volts)
            plus, minus, x, part = reference(case.exact, conc, own_volts)
            scale = plus + minus
            near("rate", n, j[n], plus - minus, scale)
            near("rate", n, m.j_plus[0, n], plus, plus)
            near("rate", n, m.j_minus[0, n], minus, minus)
            near("balance", n, m.x[0, n], x, Decimal(float(m.x_terms[0, n])), 8 * U)
            misses["domain"][n] |= bool(pop.valid[n]) != (case.low <= x <= 80)
            if not misses["rate"][n]:  # The heat's value needs the rate's; its sign does not.
                for value, energy in ((pop.heat_pJ_s[n], x), (pop.work_pJ_s[n], part)):
                    given_pJ = -rt * energy * (plus - minus) / 1000
                    near("balance", n, value, given_pJ, rt * scale * (abs(energy) + 1) / 1000)
            if e is not None:
                d_psi, *d_ln_c = reference_slopes(case.exact, conc, own_volts)
                near("slopes", n, e.d_j_d_psi[0, n], d_psi, scale, 1e-12)
                for row, d in enumerate(d_ln_c):
                    near("slopes", n, e.d_j_d_ln_c[0, row, n], d, 4 * scale, 1e-12)
    alike = [(c.rows, c.nu, c.entry["orientation"]["N"]) for c in cases]  # They share one x.
    for key in dict.fromkeys(alike):
        same = np.array([other == key for other in alike])
        case = cases[int(np.argmax(same))]
        for mM, volts in bases:
            _, stored = put(spec, state, p, mM)
            for target in EDGES:
                *_, pr, _ = at(*moved_to(case, stored, volts, target))
                misses["domain"] |= same & (pr.populations.valid != (case.low <= target <= 80))
            below, zero, above = (
                at(*moved_to(case, stored, volts, target))[2].modes for target in (-0.2, 0.0, 0.2)
            )
            wrong = ~((below.j[0] > 0) & (above.j[0] < 0))
            wrong |= np.abs(zero.j[0]) > JUDGED_TOL * zero.scale[0]
            misses["reversal"] |= same & wrong
    return misses


def drawn(n, seed, **spans):
    """n states (mM, V): each species' two concentrations log-uniform over 10**(low, high), its
    span, and the cell between -0.15 and 0.15 V."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        mM = {s: tuple(map(float, 10 ** rng.uniform(*span, 2))) for s, span in spans.items()}
        out.append((mM, float(rng.uniform(-0.15, 0.15))))
    return out


def core_start(cases):
    return na_ca_start(core_world(*(c.entry for c in cases)))


def judged(laws, cases_of, states, bases):
    """{name: the criteria it misses} of each of laws ({name: its declaration}), judged by the cases
    cases_of(name, its law ID, a prefix of their IDs) in one world that holds them all."""
    groups = [cases_of(name, law.law_id, f"p{i}") for i, (name, law) in enumerate(laws.items())]
    cases = [case for group in groups for case in group]
    found, out, first = cycle_misses(core_start(cases), cases, states, bases), {}, 0
    for name, group in zip(laws, groups, strict=True):
        own_cases, first = slice(first, first + len(group)), first + len(group)
        out[name] = {criterion for criterion, by in found.items() if by[own_cases].any()}
    return out


def compiled_misses(world, cases, states):
    """[P]: whether a population's J, evaluated under jit, misses the reference's at some state."""
    spec, _, state, p, control = world
    evaluate = jax.jit(lambda s, v, c, q: transporter._evaluate(s, v, c, q, xp=jnp).j)
    q, c = (jax.tree.map(jnp.asarray, tree) for tree in (p, control))
    misses = np.zeros(len(cases), dtype=bool)
    for mM, volts in states:
        s, given = put(spec, state, p, mM)
        j = evaluate(jax.tree.map(jnp.asarray, s), jnp.array([volts, 0.0]), c, q)
        for n, case in enumerate(cases):
            plus, minus, *_ = reference(case.exact, *own(case, given, volts))
            error = abs(Decimal(float(j[0, n])) - plus + minus)
            misses[n] |= not error <= Decimal(JUDGED_TOL) * (plus + minus)
    return misses


def _flat(values):
    return values._replace(d_psi=0.0 * values.d_psi)


FLUX, LOGS = forms.sign_exact_flux, forms.monomial_logs
LAYOUT_PLANTS = {  # Plants of the bound layout.
    "a standard part": lambda p: dict(cycle_standard_RT=p.cycle_standard_RT + 1.0),
    "the electrical sign": lambda p: dict(cycle_charge_moved=-p.cycle_charge_moved),
    "n applied to K twice": lambda p: dict(cycle_sat_log_k=p.cycle_sat_log_k * p.cycle_sat_hill),
    "the held part off": lambda p: dict(cycle_held_standard_RT=p.cycle_held_standard_RT + 1.0),
}
KERNEL_PLANTS = {  # Plants of the kind's evaluation: (module, name, value).
    "domain at 79": (transporter, "MAX_ABS_AFFINITY_OVER_RT", 79.0),
    "the flux reversed": (forms, "sign_exact_flux", lambda *a, **kw: -FLUX(*a, **kw)),
    "no slope of its own": (forms, "monomial_logs", lambda *a, **kw: _flat(LOGS(*a, **kw))),
}


def planted_runs(plants, world, cases, states, bases):
    """{plant: {criterion: [P]}} of cycle_misses with each plant of the layout or of the kernel,
    and of compiled_misses where it is "compiled"."""
    spec, impl, state, p, control = world
    out = {}
    for plant in plants:
        if plant == "compiled":
            out[plant] = {"rate": compiled_misses(world, cases, states)}
            continue
        change = LAYOUT_PLANTS.get(plant, lambda p: {})(p)
        with pytest.MonkeyPatch.context() as patch:
            if plant in KERNEL_PLANTS:
                patch.setattr(*KERNEL_PLANTS[plant])
            moved = (spec, impl, state, p._replace(**change), control)
            out[plant] = cycle_misses(moved, cases, states[:12], bases[:1])
    return out


# ------------------------------------------- the sodium-calcium exchange


def na_ca_reversal(conc):
    """3 E_Na - 2 E_Ca (V), from the two ions' Nernst potentials."""
    na_n, na_p, ca_n, ca_p = conc
    e_na, e_ca = (CORE_RT_F / z * math.log(o / n) for z, o, n in ((1, na_p, na_n), (2, ca_p, ca_n)))
    return 3 * e_na - 2 * e_ca


def na_ca_planted(law_id, *, counts=NA_CA_NU, standard_mM=1.0, power=-3, off=1.0, ends=2, **rate):
    """The exchanger with its form changed: its counts, its activities' standard state, the power of
    K_Na, its constant K_Ca^-1 times `off`, the ends its calcium factor reads, or a field of its
    rate."""
    (base,) = na_ca.CYCLE.monomial.rates
    k_na, k_ca = forms.Scaled("km_na_mM", 1.0, power), base.constants[1]
    sodium, calcium = base.factors
    sodium = sodium._replace(terms=tuple(t._replace(k=k_na) for t in sodium.terms))
    factors = (sodium, calcium._replace(terms=calcium.terms[:ends]))
    constants = (k_na, k_ca._replace(factor=off))
    changed = base._replace(factors=factors, constants=constants, **rate)
    cycle = na_ca.CYCLE._replace(
        modes=(("exchange", counts),),
        monomial=forms.MonomialForm((changed,), standard_state_mM=standard_mM),
    )
    return dataclasses.replace(na_ca.LAW, law_id=law_id, cycle=cycle)


# Each planted law with the criteria (cycle_misses) it must miss, and no other. The free energy is
# the counts' and the kind's, whatever the synthetic form is: a plant of the form alone keeps the
# reversal, the detailed balance and the heat's sign, and only a plant of the counts misses them.
NA_CA_PLANTS = {
    "split reversed": (
        na_ca_planted("seamtest.cycle.na_ca_split_reversed@1", zeta=0.5),
        OF_THE_FORM,
    ),
    "no split": (na_ca_planted("seamtest.cycle.na_ca_no_split@1", zeta=0.0), OF_THE_FORM),
    "K_Na once": (na_ca_planted("seamtest.cycle.na_ca_linear_k_na@1", power=-1), OF_THE_FORM),
    "against 1 M": (na_ca_planted("seamtest.cycle.na_ca_molar@1", standard_mM=1e3), OF_THE_FORM),
    "off by 1e-9": (na_ca_planted("seamtest.cycle.na_ca_off@1", off=1 + 1e-9), OF_THE_FORM),
    "orders exchanged": (
        na_ca_planted(
            "seamtest.cycle.na_ca_orders@1", orders=((na_ca.NA_P, 1.0), (na_ca.CA_N, 3.0))
        ),
        OF_THE_FORM,
    ),
    "reverse term": (
        na_ca_planted(
            "seamtest.cycle.na_ca_reverse@1",
            orders=((na_ca.NA_N, 3.0), (na_ca.CA_P, 1.0)),
            zeta=0.5,
        ),
        OF_THE_FORM,
    ),
    "one end in D": (na_ca_planted("seamtest.cycle.na_ca_one_end@1", ends=1), OF_THE_FORM),
    "four Na": (na_ca_planted("seamtest.cycle.na_ca_four@1", counts=(4, -4, -1, 1)), OF_THE_COUNTS),
    "backward": (
        na_ca_planted("seamtest.cycle.na_ca_backward@1", counts=(-3, 3, 1, -1)),
        OF_THE_COUNTS,
    ),
}
NA_CA_RUN_MISSES = {  # The registered law besides: under jit, and under plants of the evaluation.
    "compiled": set(),
    "domain at 79": {"domain"},
    "no slope of its own": {"slopes"},
    "a standard part": CRITERIA - {"cycle"},
    "the flux reversed": CRITERIA - {"cycle"},  # Its heat is negative: the guard refuses it.
}
NA_CA_STATES = drawn(24, 20261125, Na=(-1, 2.6), Ca=(-6, 1))
NA_CA_BASES = [  # Calcium from 50 mM down to a trace.
    (dict(Na=(na_n, na_p), Ca=(ca_n, ca_p)), 0.0)
    for na_n, na_p, ca_n, ca_p in (
        (12.0, 140.0, 2e-4, 1.8), (140.0, 12.0, 1e-9, 50.0), (1e-3, 400.0, 10.0, 1e-9)
    )
]  # fmt: skip


@pytest.fixture(scope="module")
def na_ca_judged():
    """{plant: the criteria it misses}: None, the registered law, and each planted law, in one world
    that holds six populations of each, every one with its own capacity, K_Na and K_Ca; and the
    registered law's six alone, under jit and under four plants of the kind's evaluation."""
    rng = np.random.default_rng(7)
    spans = ((-4, 1), (0, 2.3), (-5, 0.5))
    sets = [tuple(float(10 ** rng.uniform(*span)) for span in spans) for _ in range(6)]

    def cases_of(_, law_id, prefix):
        return [na_ca_case(values, f"{prefix}_{n}", law_id) for n, values in enumerate(sets)]

    plants = {name: law for name, (law, _) in NA_CA_PLANTS.items()}
    with tk.scoped(), law_registry.scope(law_registry.BUILTIN.extended(*plants.values())):
        laws = {None: na_ca.LAW} | plants
        out = judged(laws, cases_of, NA_CA_STATES, NA_CA_BASES)
        alone = cases_of(None, na_ca.DECLARED_ID, "p")
        runs = planted_runs(NA_CA_RUN_MISSES, core_start(alone), alone, NA_CA_STATES, NA_CA_BASES)
    return out | {name: {c for c, by in found.items() if by.any()} for name, found in runs.items()}


def step_terms(law):
    """The step terms a law declares, each the name of the kind's hook that supplies it."""
    declared = [name for name in law_registry.STEP_TERMS if getattr(law, name) is not None]
    assert all(getattr(law, name) == name and hasattr(transporter, name) for name in declared)
    return declared


def test_the_exchange_is_registered_as_a_moved_form_with_a_synthetic_rate():
    """Its declaration: hosted by the kind, moved from an older family and never calibrated, its
    Citation saying that only the coupling is supported, and that the reversal is contested, and
    that the denominator, the split and every number are synthetic, with the works for and against
    it; a population's parameters its only numbers; and its step terms the kind's two."""
    law = law_registry.active().lookup(na_ca.LAW_ID)
    assert law is na_ca.LAW and law.host == transporter.KIND_ID and law.cycle.errors() == []
    assert law.provenance == "parity" and law.source.source.startswith("only the 3:1 coupling")
    assert "the reversal itself is contested" in law.source.source
    assert (
        "every number are synthetic" in law.source.source
        and "no number taken" in law.source.licence
    )
    assert [w.doi for w in law.source.works] == [
        "10.1085/jgp.100.6.963",
        "10.1113/jphysiol.2002.025866",
        "10.1111/j.1469-7793.2000.t01-2-00339.x",
        "10.1038/nature02271",
    ]
    assert law.cycle.parameter_names == ("km_na_mM", "km_ca_mM")
    assert law.reads == ("cells.binding.rapid_binding@1",) and law.forms == "base"
    assert step_terms(law) == ["stage_term", "material_term"]


@pytest.mark.parametrize("plant", [None, *NA_CA_RUN_MISSES, *NA_CA_PLANTS], ids=str)
def test_the_exchange_meets_its_rate_equation_and_each_plant_misses_its_criteria(
    na_ca_judged, plant
):
    """The registered law, in NumPy and under jit, meets every criterion of cycle_misses against the
    60-digit reference, at 24 random states and at its domain's edges and its reversal from three
    more, for six parameter sets; each plant misses exactly the criteria it is planted against. The
    reference is independent of the forms, not code-blind."""
    expected = {None: set()} | NA_CA_RUN_MISSES | {name: c for name, (_, c) in NA_CA_PLANTS.items()}
    assert na_ca_judged[plant] == expected[plant]


def test_the_exchanges_charge_slope_holds_the_step_at_both_its_ends():
    """The stage term is the reference's |dI/dV| at the cell and at the bath, at every voltage; over
    the cell's capacitance it is the step's charge rate, so a step 1% inside the bound is taken and
    one 1% outside is refused (at the reversal, where nothing moves). Without potentials it fails
    closed. Planted: the kind without its stage term takes the larger step."""
    values, mM = (0.5, 20.0, 1e-3), dict(cell_0=dict(Ca=0.1), bath_0=dict(Ca=1.8))
    conc = na_ca_conc(na_ca_world(mM=mM))
    head = na_ca_reversal(conc)
    raw = na_ca_world(na_ca_case(values).entry, mM=mM, volts=head)

    def slope(volts):  # The reference's |dI/dV| (S): one charge per cycle.
        d_psi, *_ = reference_slopes(na_ca_exact(*values), conc, volts)
        return CHARGE_PER_FMOL / CORE_RT_F * abs(float(d_psi))

    rate = slope(head) / raw["model"]["membranes"][0]["capacitance_F"]
    with tk.scoped():
        _, impl, state, p, control = na_ca_start(raw)
        for volts in (-0.15, -0.06, 0.0, 0.06, head):
            term = transporter.stage_term(state, np.array([volts, 0.0]), control, p, xp=np)
            assert list(term) == pytest.approx([slope(volts)] * 2, rel=1e-11, abs=0), volts
        assert np.all(np.isinf(transporter.stage_term(state, None, control, p, xp=np)))
        assert bool(impl.imex_step(state, 0.99 / rate, control, p, xp=np)[1])
        assert not bool(impl.imex_step(state, 1.01 / rate, control, p, xp=np)[1])
    with tk.scoped(dataclasses.replace(transporter.TRANSPORTER, stage_term=None)):
        _, impl, state, p, control = na_ca_start(raw)
        assert bool(impl.imex_step(state, 1.01 / rate, control, p, xp=np)[1])


UNEVEN = na_ca_planted(
    "seamtest.cycle.na_ca_uneven@1", counts=(3, -2, -1, 1)
)  # It creates a charge.
NA_CA_REFUSALS = {  # name: (the entry's changes, the world's, the reason, None where admitted)
    "the twin of the rows below": ({}, {}, None),
    "a stoichiometry": (
        dict(parameters=dict(km_na_mM=20.0, km_ca_mM=1e-3, n_Na=4)), {}, "parameters gives km_na_mM"
    ),
    "a mode that creates charge": (dict(law=UNEVEN.law_id), {}, r"moves charge \+1: every mode"),
    "a missing role": (dict(roles={"Na": "Na"}), {}, "roles binds each of Na, Ca"),
    "a missing species": (dict(roles={"Na": "Na", "Ca": "Sr"}), {}, "a distinct species row"),
    "potassium for calcium": (dict(roles={"Na": "Na", "Ca": "K"}), {}, r"role Ca has valence \+2"),
    "the roles exchanged": (dict(roles={"Na": "Ca", "Ca": "Na"}), {}, r"role Na has valence \+1"),
    "a half-saturation of zero": (dict(km=(0.0, 1e-3)), {}, "parameter km_na_mM is positive"),
    "a held ion": (dict(held_rows=[["Na", "P"]]), {}, "a held row is neutral in this pass"),
    "x inside 80": ({}, dict(x=79.5), None),
    "x outside 80": ({}, dict(x=80.5), "domain invalid"),
    "x far below -80": ({}, dict(x=-95.0), None),
    "RK4": ({}, dict(solver="rk4"), "require an IMEX solver"),
}  # fmt: skip


@pytest.mark.parametrize("name", NA_CA_REFUSALS)
def test_an_exchange_population_is_refused_with_its_reason(name):
    """A stoichiometry (the law's, never a population's), a mode that creates charge, a missing or a
    wrong species, a half-saturation of zero, a held ion, a start outside the domain (one-sided, by
    its concentrations) and RK4 are each refused by name; the twin without the fault is admitted."""
    over, world, reason = NA_CA_REFUSALS[name]
    mM = NA_CA_MM
    if "x" in world:  # The bath's Na from x = 3 ln(Na_N/Na_P) + ln(Ca_P/Ca_N), the cell at 0 V.
        ca_n, ca_p = (1e-9, 50.0) if world["x"] > 0 else (50.0, 1e-9)
        na_p = na_ca_conc(na_ca_world())[0] * math.exp((math.log(ca_p / ca_n) - world["x"]) / 3)
        mM = dict(cell_0=dict(Ca=ca_n), bath_0=dict(Ca=ca_p, Na=na_p))
    raw = na_ca_world(na_ca_entry(**over), mM=mM, volts=0.0)
    raw["execution"]["solver"] = world.get("solver", raw["execution"]["solver"])
    with tk.scoped(), law_registry.scope(law_registry.BUILTIN.extended(UNEVEN)):
        if reason is None:
            parse_spec(raw)
        else:
            with pytest.raises(ConfigError, match=reason):
                parse_spec(raw)


def test_an_exchange_world_restarts_bitwise_from_its_checkpoint_file(tmp_path):
    """Eight host steps, and four from a checkpoint file written after the first four, end in the
    same state bit for bit, the cycles and the heat with them. Planted: a checkpoint that lost its
    cycles is refused by its ledgers, and one unit in the last place of the restored calcium shows
    at the end. Host steps through the runner's own checkpoint file: nothing compiles."""
    from cells.execution.runner import timeline
    from cells.execution.state import initialise
    from cells.records.io import load_snapshot, write_snapshot

    def stepped(state, n):
        for _ in range(n):
            state, valid = impl.imex_step(state, spec.execution.dt, control, p, xp=np)
            assert bool(valid)
        return state

    with tk.scoped():
        spec, impl, state, p, control = na_ca_start(na_ca_world())
        half = stepped(state, 4)
        whole = stepped(half, 4)
        at = dict(time=float(timeline(spec)[4]), step_index=4)
        checkpoint = dataclasses.replace(initialise(spec), state=half, **at)
        snapshot = load_snapshot(write_snapshot(tmp_path / "half", spec, checkpoint))
        restored = impl.STATE_TYPE(*(np.asarray(v) for v in snapshot.checkpoint.state))
        resumed = stepped(restored, 4)
        lost = half._replace(cycle_count=np.zeros_like(half.cycle_count))
        with pytest.raises(NumericalError, match="accounting failed"):
            write_snapshot(tmp_path / "lost", spec, dataclasses.replace(checkpoint, state=lost))
        ca = (list(spec.model.species_ids).index("Ca"), 0)
        nudged = restored.amount_increment.copy()
        nudged[ca] = np.nextafter(nudged[ca], np.inf)
        other = stepped(restored._replace(amount_increment=nudged), 4)
    assert float(whole.cycle_count[0, 0]) != 0
    for name, a, b in zip(impl.STATE_TYPE._fields, whole, resumed, strict=True):
        assert np.array_equal(np.asarray(a), np.asarray(b)), name
    assert not np.array_equal(other.amount_increment, whole.amount_increment)


# ------------------------------------------- the ATP-driven pump of any valence, and two symports

(NKCC_RATE,), (SALT_RATE,) = nkcc.CYCLE.monomial.rates, salt.CYCLE.monomial.rates
ROLE_K, ATP_K = atp_pump.CYCLE.saturation[0]


def pump_planted(law_id, **cycle):
    """The pump with fields of its form changed."""
    return dataclasses.replace(atp_pump.LAW, law_id=law_id, cycle=atp_pump.CYCLE._replace(**cycle))


def nkcc_planted(law_id, *, counts=(1, -1, 1, -1, 2, -2), rate=NKCC_RATE, **law):
    """The Na, K and two-anion symport with its counts or its rate changed."""
    cycle = nkcc.CYCLE._replace(modes=(("import", counts),), monomial=forms.MonomialForm((rate,)))
    return dataclasses.replace(nkcc.LAW, law_id=law_id, cycle=cycle, **law)


def salt_planted(law_id, *, sign="", rate=SALT_RATE, **law):
    """The configured symport with its direction or its rate changed."""
    other = "-" if sign == "" else ""
    counts = tuple(f"{s}{n}" for n in ("n_cation", "n_anion") for s in (sign, other))
    cycle = salt.CYCLE._replace(modes=(("import", counts),), monomial=forms.MonomialForm((rate,)))
    return dataclasses.replace(salt.LAW, law_id=law_id, cycle=cycle, **law)


def one_anion(rate):
    """A symport's rate whose S holds its anion once at each end, whatever its count."""
    ((term,),) = (factor.terms for factor in rate.factors)
    orders = tuple(
        (ref, (1.0 if ref.end == "N" else -1.0) if ref.role == "anion" else order)
        for ref, order in term.orders
    )
    return rate._replace(factors=(forms.MonomialFactor(1.0, (term._replace(orders=orders),)),))


CORE_PLANTS = {  # {law: {plant: (the planted law, the criteria it must miss, and no other)}}
    "pump": {
        "no ATP in S": (
            pump_planted("seamtest.cycle.pump_no_atp@1", saturation=((ROLE_K,),)), OF_THE_FORM
        ),
        "S at P": (
            pump_planted(
                "seamtest.cycle.pump_s_at_p@1", saturation=((ROLE_K._replace(row=("role", "P")), ATP_K),)
            ),
            OF_THE_FORM,
        ),
        "n left out of S": (
            pump_planted("seamtest.cycle.pump_hill_1@1", saturation=((ROLE_K._replace(hill=1), ATP_K),)),
            OF_THE_FORM,
        ),
        "no Pi made": (
            pump_planted(
                "seamtest.cycle.pump_no_pi@1",
                modes=(("cycle", ("-stoichiometry", "stoichiometry", -1, 1, 0)),),
            ),
            OF_THE_COUNTS,
        ),
        "backward": (
            pump_planted(
                "seamtest.cycle.pump_backward@1",
                modes=(("cycle", ("stoichiometry", "-stoichiometry", -1, 1, 1)),),
            ),
            OF_THE_COUNTS,
        ),
    },
    "NKCC": {
        "1:1:1": (
            nkcc_planted(
                "seamtest.cycle.nkcc_1_1_1@1",
                counts=(1, -1, 1, -1, 1, -1),
                rate=one_anion(NKCC_RATE),
                electroneutral=False,
            ),
            OF_THE_COUNTS,
        ),
        "no factor": (
            nkcc_planted("seamtest.cycle.nkcc_bare@1", rate=NKCC_RATE._replace(factors=())), OF_THE_FORM
        ),
        "one anion in S": (
            nkcc_planted("seamtest.cycle.nkcc_one_anion@1", rate=one_anion(NKCC_RATE)), OF_THE_FORM
        ),
        "backward": (
            nkcc_planted("seamtest.cycle.nkcc_backward@1", counts=(-1, 1, -1, 1, -2, 2)), OF_THE_COUNTS
        ),
    },
    "salt": {
        "no factor": (
            salt_planted("seamtest.cycle.salt_bare@1", rate=SALT_RATE._replace(factors=())), OF_THE_FORM
        ),
        "one anion in S": (
            salt_planted("seamtest.cycle.salt_one_anion@1", rate=one_anion(SALT_RATE)), OF_THE_FORM
        ),
        "backward": (salt_planted("seamtest.cycle.salt_backward@1", sign="-"), OF_THE_COUNTS),
    },
}  # fmt: skip
CORE_LAWS = dict(pump=atp_pump.LAW, NKCC=nkcc.LAW, salt=salt.LAW)
CORE_RUN_MISSES = {  # The registered laws besides: {plant: {law: the criteria}}, none of the rest.
    "domain at 79": dict.fromkeys(CORE_LAWS, {"domain"}),
    "a standard part": dict.fromkeys(CORE_LAWS, CRITERIA - {"cycle"}),
    "the electrical sign": dict(pump=CRITERIA),
    "n applied to K twice": dict(pump=OF_THE_FORM),
    "the held part off": dict.fromkeys(CORE_LAWS, {"balance"}),
}
CORE_EXPECTED = {(law, None): set() for law in CORE_LAWS}
for at_law, plants in CORE_PLANTS.items():
    CORE_EXPECTED |= {(at_law, plant): criteria for plant, (_, criteria) in plants.items()}
for at_plant, by_law in CORE_RUN_MISSES.items():
    CORE_EXPECTED |= {(law, at_plant): by_law.get(law, set()) for law in CORE_LAWS}
CORE_SPANS = dict(
    Na=(-1, 2.6), K=(-1, 2.6), M=(-1, 2.6), Ca=(-6, 1), S=(-3, 2), Y=(-3, 2),
    ATP=(-2, 1), ADP=(-3, 0.5), Pi=(-2, 1),
)  # fmt: skip
CORE_STATES, CORE_BASES = drawn(24, 5, **CORE_SPANS), drawn(2, 6, **CORE_SPANS)
PUMP_K_SPANS = dict(Ca=(-5, 0.5), Na=(0, 2.3), M=(0, 2.3), Y=(-2, 1.5))
SALTS = (("K", "M", 1, 1), ("Ca", "M", 1, 2), ("Na", "S", 2, 1))


def core_cases(law, law_id, prefix):
    """A law's cases: the pump at each valence (Ca, Na, M and the neutral Y) and at n = 1 to 4, and
    each symport, at every salt of SALTS; some with N the bath, each with its own numbers."""
    rng = np.random.default_rng(17)

    def capacity():
        return float(10 ** rng.uniform(-4, 1))

    if law == "NKCC":
        return [nkcc_case(capacity(), f"{prefix}_{end}", law_id, end) for end in "ab"]
    if law == "salt":
        return [
            salt_case(salts, capacity(), f"{prefix}_{i}", law_id, "ab"[i % 2])
            for i, salts in enumerate(SALTS)
        ]
    return [
        pump_case(
            role,
            n,
            (capacity(), float(10 ** rng.uniform(*span)), float(10 ** rng.uniform(-2, 0.5))),
            f"{prefix}_{role}_{n}",
            law_id,
            "b" if n == 2 else "a",
        )
        for role, span in PUMP_K_SPANS.items()
        for n in (1, 2, 3, 4)
    ]


@pytest.fixture(scope="module")
def core_judged():
    """{(law, plant): the criteria it misses}: None, the registered law, and each planted one, in
    one world that holds core_cases of each; and the registered laws alone, under plants of the
    bound layout and of the kind's evaluation."""
    laws = {(law, None): declared for law, declared in CORE_LAWS.items()}
    plants = {(law, p): plant for law, by in CORE_PLANTS.items() for p, (plant, _) in by.items()}
    with tk.scoped(), law_registry.scope(law_registry.BUILTIN.extended(*plants.values())):
        out = judged(
            laws | plants, lambda at, *rest: core_cases(at[0], *rest), CORE_STATES, CORE_BASES
        )
        groups = {law: core_cases(law, d.law_id, law) for law, d in CORE_LAWS.items()}
        alone = [case for group in groups.values() for case in group]
        runs = planted_runs(CORE_RUN_MISSES, core_start(alone), alone, CORE_STATES, CORE_BASES)
    of = np.array([law for law, group in groups.items() for _ in group])
    for plant, found in runs.items():
        for law in CORE_LAWS:
            out[law, plant] = {c for c, by in found.items() if by[of == law].any()}
    return out


@pytest.mark.parametrize("law,plant", CORE_EXPECTED, ids=str)
def test_the_pump_and_the_symports_meet_their_equations_and_each_plant_misses_its_criteria(
    core_judged, law, plant
):
    """Each registered law meets every criterion of cycle_misses against its 60-digit reference, at
    24 random states and at its domain's edges and its reversal from two more: the pump at valences
    2, 1, -1 and 0 and n = 1 to 4, the symports at 1:1:2, 1:1, 1:2 and 2:1, with N the cell or the
    bath. Each plant misses exactly the criteria it is planted against. The references are
    independent of the forms, not code-blind."""
    assert core_judged[law, plant] == CORE_EXPECTED[law, plant]


@pytest.mark.parametrize("law", CORE_LAWS)
def test_the_pump_and_the_symports_are_registered_with_their_provenance(law):
    """Each is the kind's, in base forms with a closure's read, and moved from an older family's
    form: parity, with a Citation of no work. The pump runs on held fuel alone, with the kind's two
    step terms; the symports are labelled manufactured, with no outside source, declare themselves
    electroneutral, and so have the material term alone."""
    module = dict(pump=atp_pump, NKCC=nkcc, salt=salt)[law]
    held = law == "pump"
    declared = law_registry.active().lookup(module.LAW_ID)
    assert declared is module.LAW and declared.host == transporter.KIND_ID
    assert declared.errors() == [] and declared.source.works == ()
    assert declared.provenance == "parity"
    assert declared.fuel_kinds == ((transporter.HELD,) if held else ())
    manufactured = "manufactured: the rate form has no outside source"
    assert declared.source.source.startswith(manufactured) == declared.electroneutral == (not held)
    assert declared.reads == ("cells.binding.rapid_binding@1",) and declared.forms == "base"
    assert step_terms(declared) == ["stage_term", "material_term"][not held :]


@pytest.mark.parametrize("n", (1, 2, 3, 4))
def test_at_valence_zero_the_pump_is_version_1s_neutral_law(n):
    """On held fuel and a neutral role, the pump's J, J+, J-, x, heat, work and supply are those of
    version 1's law on version 1's layout, its own kernel, at 24 random states. Planted: version 1's
    with K larger by 1e-9 is told apart."""
    values = k, km, km_atp = 0.3, 1.2, 0.4
    old = dict(capacity_fmol_s=k, stoichiometry=n, km_role_mM=km, km_atp_mM=km_atp)
    with tk.scoped():
        worlds = [
            na_ca_start(core_world(entry))
            for entry in (
                pump_case("Y", n, values).entry,
                tk.population(**old),
                tk.population(**old | dict(km_role_mM=km * (1 + 1e-9))),
            )
        ]
        assert "transporter_stoichiometry" in type(worlds[1][3])._fields  # Version 1's layout.
        worst = np.zeros(2)
        for mM, volts in CORE_STATES:
            probes = []
            for spec, _, state, p, control in worlds:
                s, _ = put(spec, state, p, mM)
                probes.append(transporter.probe(s, np.array([volts, 0.0]), control, p, xp=np))
            new = probes[0]
            rt = R * CORE_T_K * 1e-3
            x, scale = abs(float(new.modes.x[0, 0])), float(new.modes.scale[0, 0])
            size = float(new.modes.x_terms[0, 0])
            for i, other in enumerate(probes[1:]):
                m, pop = other.modes, other.populations
                gaps = [
                    abs(float(a[0, 0] - b[0, 0])) / scale
                    for a, b in zip(
                        (new.modes.j, new.modes.j_plus, new.modes.j_minus),
                        (m.j, m.j_plus, m.j_minus),
                        strict=True,
                    )
                ]
                gaps.append(abs(float(new.modes.x[0, 0] - m.x[0, 0])) / size)
                for name in ("heat_pJ_s", "work_pJ_s"):
                    gap = float(getattr(new.populations, name)[0] - getattr(pop, name)[0])
                    gaps.append(abs(gap) / (rt * scale * (x + size)))
                gaps.append(
                    float(np.max(np.abs(new.rows.held_supply - other.rows.held_supply))) / scale
                )
                worst[i] = max(worst[i], *gaps)
    assert worst[0] <= JUDGED_TOL < worst[1]


RUNS = {  # name: (the case, the cell's and the bath's mM, the cell's volts, the booking picked).
    "exchange out": (na_ca_case((20.0, 20.0, 1e-3)), {}, -0.06, None),
    "exchange in": (na_ca_case((20.0, 20.0, 1e-3)), {}, 0.02, transporter.TRAPEZOID_BOOKING),
    "pump out": (pump_case("Ca", 1, (2.0, 1e-2, 0.5)), dict(Ca=(0.1, 1.8)), -0.06, None),
    "pump back": (
        pump_case("Ca", 2, (1e-8, 1e-3, 0.5)),
        dict(Ca=(1e-3, 1.8)),
        -0.06,
        transporter.TRAPEZOID_BOOKING,
    ),
    "pump of an anion": (pump_case("M", 3, (2.0, 30.0, 0.5)), {}, 0.02, None),
    "pump of a neutral": (pump_case("Y", 2, (2.0, 0.5, 0.5)), {}, -0.06, None),
    "NKCC in": (nkcc_case(20.0), {}, -0.06, None),
    "salt out": (salt_case(("K", "M", 1, 1), 20.0), {}, -0.06, transporter.TRAPEZOID_BOOKING),
    "salt of two anions": (salt_case(("Ca", "M", 1, 2), 2.0), dict(Ca=(0.1, 1.8)), -0.06, None),
}  # fmt: skip


@pytest.mark.parametrize("name", RUNS)
def test_a_cycle_laws_steps_move_its_counts_and_charge_and_close_every_ledger(name):
    """Eight host steps of the closed world, forward and backward, under the tableau's heat and the
    trapezoid's: the cell and the finite bath change by the law's counts per cycle and nothing else
    does; a held row only in its supply; the charge that crosses moves the voltage by the
    capacitor's closed form; the heat grows at every step, the work is the cycles times the held
    fuel's drive, and every ledger closes. At the start the stage term is the reference's |dI/dV| at
    both ends and the material term its own rate there, the sum over its rows at both. Planted,
    each refused by its ledger: the first moved species moved twice, the free energy off by one RT
    and, on held fuel, its drive off by one RT."""
    case, mM, volts, booking = RUNS[name]
    ends = {"cell_0": dict(Ca=2e-4), "bath_0": dict(Ca=1.8)}
    for s, values in mM.items():
        for node, value in zip(ends, values, strict=True):
            ends[node][s] = value
    raw = core_world(case.entry, mM=ends, volts=volts)
    if booking is not None:
        raw = trapezoid_booked(raw)
    nodes = (*raw["model"]["cells"], *raw["model"]["extracellular"])
    start_mM = {
        s["id"]: tuple(n["initial_amount_fmol"][s["id"]] / n["volume_pL"] for n in nodes)
        for s in raw["model"]["species"]
    }

    def run(impl, spec, p, control, state, steps):
        states = [state]
        for _ in range(steps):
            state, valid = impl.imex_step(state, spec.execution.dt, control, p, xp=np)
            assert bool(valid)
            states.append(state)
        history = impl.STATE_TYPE(*(np.stack(v) for v in zip(*states, strict=True)))
        impl.check_values(history, spec, steps=np.arange(len(states)))  # Every ledger closes.
        return states

    planted = ["cycle_standard_RT", *(["cycle_held_standard_RT"] if any(case.held) else [])]
    with tk.scoped():
        spec, impl, state, p, control = na_ca_start(raw)
        (check,) = transporter.cycle_checks(spec)
        assert (check.charge_sum, check.charge_moved, check.admitted) == (0, case.q, True)
        states = run(impl, spec, p, control, state, 8)
        first, last = (
            impl.readouts(s, control, p, xp=np).field.potential_V for s in (state, states[-1])
        )
        charge_term = transporter.stage_term(state, first, control, p, xp=np)
        material_term = transporter.material_term(state, first, control, p, xp=np)
        for field in planted:
            with pytest.raises(NumericalError, match="energy"):
                off = p._replace(**{field: getattr(p, field) + 1.0})
                run(impl, spec, off, control, state, 1)
    ids, end = list(spec.model.species_ids), states[-1]
    cycles = float(end.cycle_count[0, 0])
    at_start = own(case, start_mM, float(first[0] - first[1]))
    *_, x, held = reference(case.exact, *at_start)
    assert cycles != 0 and (cycles > 0) == (x < 0)
    d_psi, *_ = reference_slopes(case.exact, *at_start)
    slope = CHARGE_PER_FMOL / CORE_RT_F * abs(case.q * float(d_psi))
    assert list(charge_term) == pytest.approx([slope] * 2, rel=1e-10, abs=0)
    volumes = [node["volume_pL"] for node in nodes]
    rate = own_rate(case, start_mM, float(first[0] - first[1]), volumes)
    assert list(material_term) == pytest.approx([rate] * 2, rel=1e-9, abs=0)
    per = {(s, e): n for (s, e), n in zip(case.rows, case.nu, strict=True)}
    moved = {row: n for (row, n), h in zip(per.items(), case.held, strict=True) if not h}
    for k, s in enumerate(ids):
        changes = {"N": end.amount_increment[k, 0], "P": end.extracellular_amount_increment[k, 0]}
        for e, value in changes.items():
            count = moved.get((s, e), 0)
            assert float(value) == pytest.approx(count * cycles, rel=8 * EPS, abs=0), (s, e)
        supply = 0 if (s, "N") in moved else -per.get((s, "N"), 0)
        given = float(end.cycle_supplied_fmol[k, 0])
        assert given == pytest.approx(supply * cycles, rel=8 * EPS, abs=0), s
    volts_moved = float((last[0] - last[1]) - (first[0] - first[1]))
    charge = -case.q * CHARGE_PER_FMOL * cycles / spec.model.membranes[0].capacitance_F
    assert volts_moved == pytest.approx(charge, rel=1e-9, abs=0 if case.q else 1e-13)
    heat = np.stack([s.cycle_dissipated_energy_pJ[0] for s in states])
    work = -1e-3 * R * CORE_T_K * float(held) * cycles
    assert np.all(np.diff(heat) > 0)
    assert float(end.cycle_metabolic_work_pJ[0]) == pytest.approx(work, rel=1e-12, abs=0)

    def twice(state, potentials, control, p, *, xp):  # Planted: a species moved twice in the cell.
        r = transporter.rates(state, potentials, control, p, xp=xp)
        k = ids.index(case.rows[0][0])
        return r._replace(cell=xp.where(xp.arange(len(ids))[:, None] == k, 2.0, 1.0) * r.cell)

    with tk.scoped(dataclasses.replace(transporter.TRANSPORTER, rates=twice)):
        spec, impl, state, p, control = na_ca_start(raw)
        with pytest.raises(NumericalError, match="accounting failed: local"):
            run(impl, spec, p, control, state, 1)


def test_the_four_laws_read_a_closures_free_rows():
    """Beside two binders that the general closure holds at the cell, one of calcium (0.1 mM, K_d 1
    uM: the free calcium is 1/84 of the total) and one of potassium (100 mM, K_d 60 mM: 0.6 of it),
    the exchange, the pump, the symport of two anions and the calcium salt each read the free ion
    and move the total's base row: x is the free concentration's, and one step takes their cycles
    from the totals and closes every ledger. The material term's rates run through the closure's
    derivative d ln c_free / dn_total, its closed form for one binder. Planted: x at the stored
    totals; the derivative left out, over ten times too tight; and, each refused at the closure's
    rows, a copy of each law without the read and one without base forms."""
    from cells.kinds import proton_buffer

    binders = dict(Ca=("B", 2e-4, 1e-3, 0.1), K=("D", 90.0, 60.0, 100.0))  # Free, K_d, binder: mM.
    total = {s: free + at * free / (free + k_d) for s, (_, free, k_d, at) in binders.items()}
    cases = dict(
        exchange=na_ca_case((0.5, 20.0, 1e-3)),
        pump=pump_case("Ca", 1, (1e-3, 1e-3, 0.1)),
        NKCC=nkcc_case(0.5, "symport_0"),
        salt=salt_case(("Ca", "M", 1, 2), 1e-3, "symport_1"),
    )

    def world(*entries):
        cell = {s: total[s] for s in binders}
        raw = core_world(*entries, mM=dict(cell_0=cell, bath_0=dict(Ca=1.8)))
        m = raw["model"]
        for s, (binder, _, k_d, at) in binders.items():
            row = next(e for e in m["species"] if e["id"] == s)
            row["standard_mu_RT"] = 0.0
            add_species(raw, binder, -2, 0.0, {"cell_0": at, "bath_0": 1e-9})
            bound = dict(id=f"{s}{binder}", counts={s: 1}, standard_mu_RT=math.log(k_d))
            m["species"][-1]["forms"] = [bound]
        m[proton_buffer.MODEL_KEY] = [
            dict(
                read_id="cells.binding.rapid_binding@1",
                ligand_rows=list(binders),
                binders={"cell_0": [b for b, *_ in binders.values()]},
                k_on_per_mM_s={b: {s: 1e6} for s, (b, *_) in binders.items()},
            )
        ]
        return raw

    unread = [
        dataclasses.replace(na_ca.LAW, law_id="seamtest.cycle.na_ca_unread@1", reads=()),
        dataclasses.replace(atp_pump.LAW, law_id="seamtest.cycle.pump_unread@1", reads=()),
        dataclasses.replace(nkcc.LAW, law_id="seamtest.cycle.nkcc_unread@1", reads=()),
        dataclasses.replace(salt.LAW, law_id="seamtest.cycle.salt_unread@1", reads=()),
    ]
    formless = [
        dataclasses.replace(na_ca.LAW, law_id="seamtest.cycle.na_ca_formless@1", forms=None),
        dataclasses.replace(atp_pump.LAW, law_id="seamtest.cycle.pump_formless@1", forms=None),
        dataclasses.replace(nkcc.LAW, law_id="seamtest.cycle.nkcc_formless@1", forms=None),
        dataclasses.replace(salt.LAW, law_id="seamtest.cycle.salt_formless@1", forms=None),
    ]
    raw = world(*(c.entry for c in cases.values()))
    laws = law_registry.BUILTIN.extended(*unread, *formless)
    with tk.scoped(*tk.CHARGED_KINDS), law_registry.scope(laws):
        spec, impl, state, p, control = na_ca_start(raw)
        volts = np.asarray(impl.readouts(state, control, p, xp=np).field.potential_V)
        read, ok = proton_buffer.stage_read(state, p, xp=np)
        after, valid = impl.imex_step(state, spec.execution.dt, control, p, xp=np)
        history = impl.STATE_TYPE(*(np.stack(v) for v in zip(state, after, strict=True)))
        impl.check_values(history, spec, steps=np.arange(2))  # Every ledger closes.
        for planted, reason in (
            (unread, "lack cells.binding.rapid_binding@1"),
            (formless, "declares no base forms"),
        ):
            for law, case in zip(planted, cases.values(), strict=True):
                with pytest.raises(ConfigError, match=reason):
                    parse_spec(world(dict(case.entry, law=law.law_id)))
        # FR-71: ion_rotary_step@1 declares base forms and reads cells.binding.rapid_binding@1,
        # so a turning population at a general closure's row is admitted, while unread or formless
        # planted copies stay refused by name.
        turning = world(cases["exchange"].entry)
        turning["model"]["transporters"] = {
            "populations": [rotary("rot_0", ion="K", k=1e-6)],
            "rotors": [shaft("s_0", "rot_0")],
        }
        parse_spec(turning)
        rot_unread = dataclasses.replace(
            ion_rotary_step.LAW, law_id="seamtest.cycle.rotary_unread@1", reads=()
        )
        rot_formless = dataclasses.replace(
            ion_rotary_step.LAW, law_id="seamtest.cycle.rotary_formless@1", forms=None
        )
        with law_registry.scope(laws.extended(rot_unread, rot_formless)):
            for planted_rot, reason in (
                (rot_unread, "lack cells.binding.rapid_binding@1"),
                (rot_formless, "declares no base forms"),
            ):
                bad = copy.deepcopy(turning)
                bad["model"]["transporters"]["populations"][0]["law"] = planted_rot.law_id
                with pytest.raises(ConfigError, match=reason):
                    parse_spec(bad)
    assert bool(ok) and bool(valid)
    m = transporter.probe(read, volts, control, p, xp=np).modes
    nodes = (*raw["model"]["cells"], *raw["model"]["extracellular"])
    stored = {
        s["id"]: tuple(n["initial_amount_fmol"][s["id"]] / n["volume_pL"] for n in nodes)
        for s in raw["model"]["species"]
    }
    free = stored | {s: (f, stored[s][1]) for s, (_, f, *_) in binders.items()}
    v = float(volts[0] - volts[1])
    for j, case in enumerate(cases.values()):
        x, at_totals = (float(reference(case.exact, *own(case, at, v))[2]) for at in (free, stored))
        assert float(m.x[0, j]) == pytest.approx(x, rel=0, abs=1e-11)  # The free ion's, as solved.
        assert abs(float(m.x[0, j]) - at_totals) > 0.4  # Planted: the stored totals'.
    volumes = [node["volume_pL"] for node in nodes]
    closed = {
        (s, 0): 1 / (f * volumes[0] * (1 + at * k_d / (f + k_d) ** 2))
        for s, (_, f, k_d, at) in binders.items()
    }
    through, left_out = (
        largest(
            row_sums(
                cases.values(), [own_rate(c, free, v, volumes, closed=d) for c in cases.values()]
            )
        )
        for d in (closed, None)
    )
    term = transporter.material_term(read, volts, control, p, xp=np)
    assert list(term) == pytest.approx(through, rel=1e-8, abs=0)
    assert left_out[0] > 10 * through[0]  # Planted: the closure's derivative left out.
    ids, cycles = list(spec.model.species_ids), np.asarray(after.cycle_count[0])
    assert np.all(cycles != 0)
    for s in binders:
        taken = math.fsum(
            n * float(c)
            for case, c in zip(cases.values(), cycles, strict=True)
            for row, n in zip(case.rows, case.nu, strict=True)
            if row == (s, "N")
        )
        assert float(after.amount_increment[ids.index(s), 0]) == pytest.approx(
            taken, rel=1e-12, abs=0
        )


def own_calcium_pump(raw, species):
    """@3's own calcium pump on the world's one patch, for a divalent species."""
    pump = calcium_fixtures.calcium_pump(0) | dict(
        roles=dict(calcium=species), stoichiometry={species: -1}
    )
    raw["model"]["membranes"][0]["calcium_pump"] = pump
    schedule = [dict(time=0.0, availability=1.0)]
    raw["experiment"]["calcium_pump_controls"] = [dict(pump_id=pump["id"], schedule=schedule)]


def permeable_fuel(raw):
    raw["model"]["membranes"][0]["permeability_m_per_s"]["ATP"] = 1e-12


def rk4(raw):
    raw["execution"]["solver"] = "rk4"


def changed(case, **over):
    """A case's entry with fields changed, parameters by name."""
    parameters = case.entry["parameters"] | over.pop("parameters", {})
    return case.entry | dict(parameters=parameters) | over


THE_PUMP, NEUTRAL = pump_case("Ca", 1, (0.5, 1e-3, 0.1)), pump_case("Y", 4, (0.5, 1.0, 0.1))
UNSTATED = salt_planted("seamtest.cycle.salt_unstated@1", electroneutral=False)
NKCC_1_1_1 = nkcc_planted("seamtest.cycle.nkcc_stated@1", counts=(1, -1, 1, -1, 1, -1))
VERSION_1 = tk.population(stoichiometry=4, role="Y")
FINITE_1 = tk.population(role="Y", fuel=tk.fuel(kind=transporter.FINITE))
PROTON_1 = tk.population(  # Any monovalent cation is a role there: Na stands in for the proton.
    law=transporter.PROTON_LAW, role="Na", fuel=tk.fuel(ph_ref=2.0, ph_band=0.5)
)
CORE_REFUSALS = {  # name: (the entries, the world's change, the reason, None where admitted)
    "the pump": ([THE_PUMP.entry], None, None),
    "two populations of the pump": ([THE_PUMP.entry, changed(THE_PUMP, id="pump_1")], None, None),
    "five per ATP": ([changed(THE_PUMP, parameters=dict(stoichiometry=5))], None, "is at most 4"),
    "none per ATP": ([changed(THE_PUMP, parameters=dict(stoichiometry=0))], None, "is positive"),
    "K of zero": (
        [changed(THE_PUMP, parameters=dict(km_role_mM=0.0))], None, "km_role_mM is positive"
    ),
    "K_ATP of zero": (
        [changed(THE_PUMP, parameters=dict(km_atp_mM=0.0))], None, "km_atp_mM is positive"
    ),
    "moved fuel": ([changed(THE_PUMP, held_rows=[])], None, "runs on held fuel"),
    "fuel held in part": (
        [changed(THE_PUMP, held_rows=[["ATP", "N"]])], None, "held together or moved together"
    ),
    "a charged fuel row": (
        [changed(THE_PUMP, roles=THE_PUMP.entry["roles"] | dict(ATP="Na"))],
        None,
        r"role ATP has valence \+0, not Na's",
    ),
    "fuel that a route moves": (
        [THE_PUMP.entry], permeable_fuel, "which membrane membrane_0 moves"
    ),
    "fuel that a population moves": ([THE_PUMP.entry, FINITE_1], None, "which another population"),
    "x inside 80": ([NEUTRAL.entry], 79.5, None),
    "x outside 80": ([NEUTRAL.entry], 80.5, "domain invalid"),
    "x inside -80": ([NEUTRAL.entry], -79.5, None),
    "x outside -80": ([NEUTRAL.entry], -80.5, "domain invalid"),
    "the pump on RK4": ([THE_PUMP.entry], rk4, "require an IMEX solver"),
    "@3's own pump of the same ion": (
        [THE_PUMP.entry],
        functools.partial(own_calcium_pump, species="Ca"),
        r"moves Ca on membrane_0 beside 'calcium_pump_0' "
        r"\(cells.cycle.ca_atp_mass_action_positive@1\): "
        "one law moves a species by ATP",
    ),
    "@3's own pump of another ion": (
        [THE_PUMP.entry], functools.partial(own_calcium_pump, species="Mg"), None
    ),
    "version 1's law of the same species": (
        [NEUTRAL.entry, VERSION_1], None, "beside 'transporter_0'.*one law moves a species by ATP"
    ),
    "version 1's law of another species": ([THE_PUMP.entry, VERSION_1], None, None),
    "version 1's proton law of the same species": (
        [pump_case("Na", 1, (0.5, 10.0, 0.1)).entry, PROTON_1],
        None,
        "beside 'transporter_0'.*one law moves a species by ATP",
    ),
    "version 1's proton law of another species": ([THE_PUMP.entry, PROTON_1], None, None),
    "K with M": ([salt_case(("K", "M", 1, 1), 0.5).entry], None, None),
    "Ca with two M": ([salt_case(("Ca", "M", 1, 2), 0.5).entry], None, None),
    "two Na with S": ([salt_case(("Na", "S", 2, 1), 0.5).entry], None, None),
    "K with two M": (
        [salt_case(("K", "M", 1, 2), 0.5).entry],
        None,
        "is electroneutral; 1 K and 2 M move charge \\+1 from N to P per cycle",
    ),
    "Ca with one M": (
        [salt_case(("Ca", "M", 1, 1), 0.5).entry],
        None,
        "is electroneutral; 1 Ca and 1 M move charge -1 from N to P per cycle",
    ),
    "K with two M, the statement absent": (
        [salt_case(("K", "M", 1, 2), 0.5, law=UNSTATED.law_id).entry], None, None
    ),
    "three anions": ([salt_case(("Ca", "M", 1, 3), 0.5).entry], None, "n_anion is at most 2"),
    "NKCC": ([nkcc_case(0.5).entry], None, None),
    "NKCC at 1:1:1": (
        [nkcc_case(0.5, law=NKCC_1_1_1.law_id).entry],
        None,
        "is electroneutral; 1 Na and 1 K and 1 M move charge -1 from N to P per cycle",
    ),
    "NKCC on RK4": ([nkcc_case(0.5).entry], rk4, "require an IMEX solver"),
}  # fmt: skip


@pytest.mark.parametrize("name", CORE_REFUSALS)
def test_a_pump_or_symport_population_is_refused_with_its_reason(name):
    """The pump's counts, half-saturations, fuel (moved, held in part, charged, or moved by a route
    or by another population), domain at both ends, RK4, and a second law of its mechanism on its
    patch for its species; the symports' counts and, by name, species and counts that move charge;
    each with its admitted neighbour. Planted: the configured symport's copy that does not declare
    itself electroneutral admits the salt that moves charge."""
    entries, change, reason = CORE_REFUSALS[name]
    over, rows = {}, dict(Mg=(2, 0.0, 0.5, 0.8))
    if isinstance(change, float):  # Y's two ends from x = the drive + 4 ln(Y_P / Y_N).
        held = float(reference(NEUTRAL.exact, (1.0, 1.0, 3.0, 0.4, 5.0), 0.0)[3])
        rows["Y"] = (0, 0.0, 1e-4, 1e-4 * math.exp((change - held) / 4))
        over, change = dict(volts=0.0), None
    raw = core_world(*entries, rows=rows, **over)
    if change is not None:
        change(raw)
    with tk.scoped(), law_registry.scope(law_registry.BUILTIN.extended(UNSTATED, NKCC_1_1_1)):
        if reason is None:
            parse_spec(raw)
        else:
            with pytest.raises(ConfigError, match=reason):
                parse_spec(raw)


# ------------------------------------------- a law's own material bound


def row_sums(cases, rates):
    """{(species, node): the sum of the rates of the populations that move it}."""
    out = {}
    for case, rate in zip(cases, rates, strict=True):
        for (s, end), holds in zip(case.rows, case.held, strict=True):
            if not holds:
                key = s, node_of(case, end)
                out[key] = out.get(key, 0.0) + rate
    return out


def largest(sums):
    """[the cell's, the bath's] largest row sum."""
    return [max(v for (_, node), v in sums.items() if node == at) for at in (0, 1)]


def material_block(cases, mM, volts, volumes):
    """The moved rows' block d(dn_k/dt)/dn_l of all the cases (1/s), from the reference's slopes."""
    rows = sorted(row_sums(cases, [0.0] * len(cases)))
    block = np.zeros((len(rows), len(rows)))
    for case in cases:
        conc, own_volts = own(case, mM, volts)
        _, *slopes = reference_slopes(case.exact, conc, own_volts)
        moved = [
            (rows.index((s, node_of(case, end))), n, float(d) / (c * volumes[node_of(case, end)]))
            for (s, end), n, h, c, d in zip(
                case.rows, case.nu, case.held, conc, slopes, strict=True
            )
            if not h
        ]
        for k, n, _ in moved:
            for other, _, g in moved:
                block[k, other] += n * g
    return block


def test_the_material_term_is_each_populations_own_rate_and_bounds_the_whole_block():
    """Six populations of the four registered laws that share rows, one with its N at the bath, at
    24 random states. At each node the term is the largest over the rows there of the sum, over the
    populations that move the row, of each one's own rate: |nu dJ/dn| over its moved rows at both
    ends, in the reference's decimals. The block of all their rows has no rate above it. Planted,
    each told apart at some state: a row's own slope in place of the population's rate, the largest
    population in place of the sum, the far end left out, and the rows that the pump holds counted.
    At two species' equal shares the exchange's own rate is its block's one eigenvalue, which the
    largest over species reads twice too low."""
    cases = [
        na_ca_case((0.5, 20.0, 1e-3), "exchange"),
        pump_case("Ca", 1, (0.3, 5e-3, 0.2), "pump_ca"),
        pump_case("Y", 2, (0.3, 0.5, 0.2), "pump_y", n_end="b"),
        nkcc_case(0.4, "nkcc"),
        salt_case(("Ca", "M", 1, 2), 0.2, "salt_ca"),
        salt_case(("K", "M", 1, 1), 0.3, "salt_k"),
    ]
    planted = {}

    def rates(given, volts, **over):
        return [own_rate(case, given, volts, volumes, **over) for case in cases]

    with tk.scoped():
        spec, _, state, p, control = core_start(cases)
        volumes = float(p.volume[0]), float(p.extracellular_volume[0])
        for mM, volts in drawn(24, 11, **CORE_SPANS):
            s, given = put(spec, state, p, mM)
            term = transporter.material_term(s, np.array([volts, 0.0]), control, p, xp=np)
            own_rates = rates(given, volts)
            expected = largest(row_sums(cases, own_rates))
            assert list(term) == pytest.approx(expected, rel=1e-8, abs=0)
            radius = np.max(np.abs(np.linalg.eigvals(material_block(cases, given, volts, volumes))))
            assert radius <= max(term) * (1 + 1e-9)
            own_slopes, alone = {}, {}
            for case, rate in zip(cases, own_rates, strict=True):
                for s, end in (row for row, h in zip(case.rows, case.held, strict=True) if not h):
                    row = s, node_of(case, end)
                    slope = own_rate(case, given, volts, volumes, only={(s, end)})
                    own_slopes[row] = own_slopes.get(row, 0.0) + slope
                    alone[row] = max(alone.get(row, 0.0), rate)
            near = rates(given, volts, only={(s, "N") for s in CORE_SPANS})
            for name, sums in (
                ("a row's own slope", own_slopes),
                ("the largest population", alone),
                ("the far end left out", row_sums(cases, near)),
                ("held rows", row_sums(cases, rates(given, volts, held=True))),
            ):
                off = max(abs(a / b - 1) for a, b in zip(largest(sums), expected, strict=True))
                planted[name] = max(off, planted.get(name, 0.0))
        assert min(planted.values()) > 0.1, planted
        (case, *_), (n_na, n_ca) = cases, (12.0, 1.8)
        sodium = 9 * (1 / (n_na * volumes[0]) + 1 / (140.0 * volumes[1]))
        ca = 1 / ((sodium - 1 / (n_ca * volumes[1])) * volumes[0])  # Calcium's share is sodium's.
        mM = dict(Na=(n_na, 140.0), Ca=(ca, n_ca))
        head = na_ca_reversal((n_na, 140.0, ca, n_ca))
        spec, _, state, p, control = core_start([case])
        s, given = put(spec, state, p, mM)
        term = transporter.material_term(s, np.array([head, 0.0]), control, p, xp=np)
        eigenvalues = np.linalg.eigvals(material_block([case], given, head, volumes))
    assert list(term) == pytest.approx([np.max(np.abs(eigenvalues))] * 2, rel=1e-9, abs=0)
    shares = [
        own_rate(case, given, head, volumes, only={r for r in case.rows if r[0] == s})
        for s in ("Na", "Ca")
    ]
    assert max(shares) == pytest.approx(0.5 * term[0], rel=1e-9, abs=0)


@pytest.mark.parametrize("held", (False, True), ids=("finite bath", "held bath"))
def test_the_exchanges_own_rate_holds_the_step_and_leaves_out_a_held_bath(held):
    """At its reversal, where nothing moves, and with calcium scarce in the cell, the exchange's own
    rate is over twenty times its charge rate: a step 1% inside it is taken and one 1% outside is
    refused. The rows at a held bath do not relax: with one the rate is the cell's two rows' alone
    and the bath's term is zero. Planted: the kind without its material term takes the larger
    step."""
    values, mM = (5.0, 20.0, 1e-3), dict(cell_0=dict(Ca=2e-4), bath_0=dict(Ca=1.8))
    conc = na_ca_conc(na_ca_world(mM=mM))
    head = na_ca_reversal(conc)
    case = na_ca_case(values)
    raw = na_ca_world(case.entry, mM=mM, volts=head)
    if held:
        raw["model"]["extracellular"][0]["reservoir"] = True
        raw["model"]["closure"]["gauge_reference"] = None
    given = dict(Na=conc[:2], Ca=conc[2:])
    nodes = (*raw["model"]["cells"], *raw["model"]["extracellular"])
    volumes = [node["volume_pL"] for node in nodes]
    cell = {("Na", "N"), ("Ca", "N")}
    rate = own_rate(case, given, head, volumes, only=cell if held else None)
    d_psi, *_ = reference_slopes(case.exact, conc, head)
    charge = CHARGE_PER_FMOL / CORE_RT_F * abs(float(d_psi))
    assert rate > 20 * charge / raw["model"]["membranes"][0]["capacitance_F"]
    with tk.scoped():
        _, impl, state, p, control = na_ca_start(raw)
        term = transporter.material_term(state, np.array([head, 0.0]), control, p, xp=np)
        assert list(term) == pytest.approx([rate, 0.0 if held else rate], rel=1e-9, abs=0)
        assert bool(impl.imex_step(state, 0.99 / rate, control, p, xp=np)[1])
        assert not bool(impl.imex_step(state, 1.01 / rate, control, p, xp=np)[1])
    with tk.scoped(dataclasses.replace(transporter.TRANSPORTER, material_term=None)):
        _, impl, state, p, control = na_ca_start(raw)
        assert bool(impl.imex_step(state, 1.01 / rate, control, p, xp=np)[1])


def test_a_population_without_the_term_keeps_its_rows_and_a_world_without_it_its_fields():
    """A law's own rate is static. Beside the exchange, a population of version 1's neutral law,
    which declares no term, keeps the slopes of its rows bit for bit, and the structure's entry and
    layout say that a law has the term. Alone, or beside a copy of the exchange that declares none,
    the entry and the fields are those of before, and the copy's charged rows have no slope."""
    neutral = general(tk.population())
    bare = dataclasses.replace(
        na_ca.LAW, law_id="seamtest.cycle.na_ca_bare@1", stage_term=None, material_term=None
    )
    entries = dict(alone=(), beside=(na_ca_case((0.5, 20.0, 1e-3)).entry,))
    entries["beside the copy"] = (na_ca_case((0.5, 20.0, 1e-3), law=bare.law_id).entry,)
    found = {}
    with tk.scoped(), law_registry.scope(law_registry.BUILTIN.extended(bare)):
        for name, others in entries.items():
            spec, _, state, p, control = na_ca_start(core_world(neutral, *others))
            ((_, entry),) = surface_pump_v3.structure(spec.model).kinds
            potentials = np.array([-0.05, 0.0])
            slopes, _ = transporter._material_slopes(state, potentials, control, p, xp=np)
            found[name] = entry, transporter.MATERIAL_FIELDS[0] in type(p)._fields, slopes
    laws = {
        name: sorted({transporter.NEUTRAL_LAW, *(e["law"] for e in others)})
        for name, others in entries.items()
    }
    for name, (entry, field, slopes) in found.items():
        marked = name == "beside"
        assert entry == transporter.CycleAxis(tuple(laws[name]), False, False, False, marked)
        assert field == marked and np.any(slopes[:, 0] > 0)
        assert np.array_equal(slopes[:, 0], found["alone"][2][:, 0])
    assert np.all(found["beside"][2][:4, 1] > 0)  # Its four rows, all charged and crossing.
    assert not np.any(found["beside the copy"][2][:, 1])  # Planted: no term, so no slope.


def test_a_row_that_version_1s_proton_buffer_holds_is_refused_to_a_law_with_the_term():
    """Version 1's proton buffer gives its read no derivative, so a law with a material term that
    moves the proton row at a buffered node is refused by name: a planted uniport, and the pump. The
    same uniport without the term is admitted there, and with it where no buffer holds the row. (The
    general closure's derivative is in the row of the closure's free rows.)"""
    buffered = dataclasses.replace(
        UNIPORT,
        law_id="seamtest.cycle.buffered_uniport@1",
        reads=("cells.kind.rapid_proton_buffer@1",),
    )
    termed = dataclasses.replace(
        UNIPORT,
        law_id="seamtest.cycle.termed_uniport@1",
        reads=("cells.kind.rapid_proton_buffer@1",),
        material_term="material_term",
    )

    pump = pump_case("Na", 1, (1e-6, 1e-4, 0.1), "atp_0").entry
    pump = pump | dict(roles=pump["roles"] | dict(role="H"))
    uniports = [
        exchanger(law.law_id, capacity=1e-6, roles=dict(H="H")) for law in (buffered, termed)
    ]

    def parsed(entry, kinds=tk.CHARGED_KINDS):
        raw = tk.charged_world()
        raw["model"]["transporters"] = [entry]
        if not kinds:  # The same world without the buffer.
            del raw["model"]["stage_reads"]
        laws = law_registry.BUILTIN.extended(buffered, termed)
        with tk.scoped(*(kinds or (transporter.TRANSPORTER,))), law_registry.scope(laws):
            parse_spec(raw)

    parsed(uniports[0])
    parsed(uniports[1], kinds=())
    for entry in (uniports[1], pump):
        with pytest.raises(ConfigError, match="moves H at cell_0, a row that version 1's proton"):
            parsed(entry)
    # FR-71: ion_rotary_step@1 moving version 1's buffered proton row is admitted on CPU (with
    # proton_buffer.free_log_sensitivity providing d ln h / d n_H); non-CPU backends and moving
    # an inert buffer row stay refused.
    raw = tk.charged_world()
    raw["model"]["transporters"] = {
        "populations": [rotary("rot_0", ion="H", k=1e-9)], "rotors": [shaft("s_0", "rot_0")],
    }
    with tk.scoped(*tk.CHARGED_KINDS):
        parse_spec(raw)
        gpu = copy.deepcopy(raw)
        gpu["execution"]["backend"] = "gpu"
        with pytest.raises(ConfigError, match="a row that version 1's proton"):
            parse_spec(gpu)


# ------------------------------------------------------------------ M2 on this device (amendment 2)

M2 = {"log": 1.0, "exp": 2.0, "expm1": 4.0, "log1p": 2.0}


def _exact(name, v):
    """The function's value at the double v, to 60 digits (more near 0 for expm1 and log1p)."""
    extra = 10 + (max(0, -int(math.floor(math.log10(abs(float(v)))))) if v else 0)
    with localcontext() as ctx:
        ctx.prec = 60 + (extra if name in ("expm1", "log1p") else 0)
        d = Decimal(float(v))
        if name == "log":
            return +d.ln()
        if name == "exp":
            return +d.exp()
        return +(d.exp() - 1) if name == "expm1" else +((1 + d).ln())


def test_the_transcendental_functions_keep_m2_under_jit_on_this_device_and_in_numpy():
    rng = np.random.default_rng(11)
    draws = {
        "log": 10.0 ** rng.uniform(-20, 10, 1500),
        "exp": rng.uniform(-300, 300, 1500),
        "expm1": np.concatenate([rng.uniform(-80, 80, 1000), 10.0 ** rng.uniform(-300, -3, 500)]),
        "log1p": np.concatenate([rng.uniform(-0.999, 1e3, 1000), 10.0 ** rng.uniform(-300, -3, 500)]),
    }
    for name, args in draws.items():
        for impl in (jax.jit(getattr(jnp, name)), getattr(np, name)):
            got = np.asarray(impl(jnp.asarray(args) if impl is not getattr(np, name) else args))
            worst = max(
                float(abs(Decimal(float(y)) - _exact(name, x)) / Decimal(math.ulp(float(_exact(name, x)))))
                for x, y in zip(args, got, strict=True)
            )
            assert worst <= M2[name], (name, impl, worst)
    # Planted: a function one ulp off everywhere for exp fails a 0.5-ulp claim.
    off = np.nextafter(np.exp(draws["exp"]), np.inf)
    worst = max(float(abs(Decimal(float(y)) - _exact("exp", x)) / Decimal(math.ulp(float(_exact("exp", x))))) for x, y in zip(draws["exp"], off, strict=True))
    assert worst > 0.5


# ------------------------------------------------------------------ FR-61, FR-62: the rotor axis

ROTARY = ion_rotary_step.DECLARED_ID
SI_KB = Decimal("1.380649e-23")  # J/K, exact (SI 2019): k_B T in pN nm is 1e21 k_B T.
N_PER_FMOL = Decimal(602214076)  # Cycles per fmol, N_A 1e-15, exact.


def rotary(name="motor_0", ion="X", c=3, lam=0.3, zeta=0.4, k=2e-6, n_end="b", **over):
    """A turning population of the rotary step (one_way, as a turning population must keep)."""
    entry = dict(
        id=name, host="membrane_0", law=ROTARY, orientation={"N": n_end}, capacity_fmol_s=k,
        roles={"ion": ion}, parameters={"steps_per_turn": c, "load_share": lam, "voltage_share": zeta},
        held_rows=[], one_way=True,
    )  # fmt: skip
    entry.update(over)
    return entry


def shaft(name="shaft_0", turned_by="motor_0", drag=(0.01, "Hz"), count=1, **over):
    entry = dict(id=name, host="membrane_0", count=count, drag=dict(value=drag[0], per=drag[1]))
    if turned_by is not None:
        entry["turned_by"] = turned_by
    entry["external_source"] = "hand"
    entry.update(over)
    return {k: v for k, v in entry.items() if v is not None}


def rotor_world(populations, rotors, controls=None, *, end=None, **mM):
    """exchange_world with a rotor declaration, and its rotor_controls."""
    raw = exchange_world(**mM)
    raw["model"][transporter.MODEL_KEY] = {"populations": list(populations), "rotors": list(rotors)}
    if controls is not None:
        raw["experiment"][transporter.ROTOR_SCHEDULE_KEY] = controls
    if end is not None:
        raw["experiment"]["end_time"] = end
        raw["experiment"]["observation_times"] = [0.0, end]
        raw["execution"]["max_steps"] = int(round(end / raw["execution"]["dt"])) + 4
    return raw


def torque(name, *points):
    return dict(rotor_id=name, torque=[{"time": t, "torque_pN_nm": v} for t, v in points])


class RotaryCase(NamedTuple):
    """A turning population and its rotor, as the reference reads them."""

    entry: dict
    rotor: dict
    z: int


def rotary_exact(case, cP, cN, psi, tau, T):
    """The loaded root at 50 digits from the law as written (ion_rotary_step's docstring): J+, J-,
    the loaded X and w, the rate of one rotor j (cycles/s), and the slopes over the loop's f′.
    Inputs are doubles; psi is F (phi_N - phi_P) / RT."""
    with localcontext() as ctx:
        ctx.prec = 50
        d = lambda v: Decimal(float(v))  # noqa: E731
        e, r_ = case.entry, case.rotor
        lam, zeta = d(e["parameters"]["load_share"]), d(e["parameters"]["voltage_share"])
        theta = 2 * Decimal(math.pi) / d(e["parameters"]["steps_per_turn"])
        per = r_["drag"]["per"]
        gamma = d(r_["drag"]["value"]) / (2 * Decimal(math.pi) if per == "Hz" else 1)
        kbt = SI_KB * d(T) * Decimal("1e21")
        s = N_PER_FMOL / d(r_["count"])
        q, psi = -case.z, d(psi)
        x = (d(cN) / d(cP)).ln() - q * psi
        w0, r = -theta * d(tau) / kbt, theta * theta * gamma / kbt
        free_plus = d(e["capacity_fmol_s"]) * d(cP) * (zeta * q * psi).exp()

        def ones(j):
            w = w0 + r * j
            plus = free_plus * (-lam * w).exp()
            return plus, plus * (x + w).exp(), w

        def g(j):
            plus, minus, _ = ones(j)
            return j - s * (plus - minus)

        free = -g(Decimal(0))
        if r == 0:
            j = free
        else:
            end = min(abs(free), abs(x + w0) / r) * (1 if free >= 0 else -1)
            low, high = sorted((Decimal(0), end))
            for _ in range(190):
                middle = (low + high) / 2
                low, high = (middle, high) if g(middle) < 0 else (low, middle)
            j = (low + high) / 2
        plus, minus, w = ones(j)
        slope = 1 + s * r * (lam * plus + (1 - lam) * minus)
        return SimpleNamespace(
            plus=plus, minus=minus, net=plus - minus, x=x, w=w, X=x + w, j=j, theta=theta,
            gamma=gamma, s=s, d_psi=(zeta * q * (plus - minus) + q * minus) / slope,
            d_ln_c=(plus / slope, -minus / slope),  # The rows' order: (ion, P), (ion, N).
        )  # fmt: skip


ROTARY_CASES = (  # Loads, shares, steps, counts and orientations that differ.
    RotaryCase(rotary("m0"), shaft("r0", "m0"), 1),
    RotaryCase(rotary("m1", c=8, lam=0.0, zeta=1.0), shaft("r1", "m1", (2e-3, "rad_per_s")), 1),
    RotaryCase(rotary("m2", c=2, lam=1.0, zeta=0.0, n_end="a"), shaft("r2", "m2", (0.05, "Hz"), 3), 1),
    RotaryCase(rotary("m3", ion="W", c=4, lam=0.5, zeta=0.5, k=5e-6), shaft("r3", "m3", (0.0, "Hz")), 0),
    RotaryCase(rotary("m4", ion="W", c=3, lam=0.7), shaft("r4", "m4", (0.2, "Hz"), 2), 0),
)
ROTARY_TORQUES = (8.0, 4.0, 3.0, 2.0, 1.0)  # pN nm: each rotor's torque scale in the drawn states.
ROTARY_STATES = drawn(10, 20261129, X=(-0.5, 2.3), W=(-1.0, 1.5))


def _turning_plant(change):
    """A plant of the kind's turning modes: change(Turning) -> Turning."""
    original = transporter._turning
    return lambda *a, **k: change(original(*a, **k))


ROTARY_PLANTS = {  # name: ([(module, attribute, value)], the criteria it must miss, and no other)
    "J- without its load": ([(transporter, "_turning", _turning_plant(
        lambda t: t._replace(j_minus=t.j_minus * np.exp(-t.w))))], {"rate", "balance"}),
    "the heat at x": ([(transporter, "_turning", _turning_plant(  # The guard, Σ J x, refuses too.
        lambda t: t._replace(w=0.0 * t.w)))], {"balance", "domain"}),
    "slopes not over f'": ([(transporter, "_turning", _turning_plant(
        lambda t: t._replace(d_j_d_psi=t.d_j_d_psi * t.f_prime,
                             d_j_d_ln_c=t.d_j_d_ln_c * t.f_prime[None])))], {"slopes"}),
    "a short solve": ([(rotor_law, "BISECTIONS", 12), (rotor_law, "POLISH", 0)],
                      {"rate", "balance", "slopes", "domain"}),
    "no argument bound": ([(rotor_law, "ARGUMENT_BOUND", math.inf)], {"domain"}),
    "psi's parts as |psi|": ([(transporter, "_psi_parts", lambda pots, v, n, pp, p, *, xp: (
        F / (R * p.temperature)) * xp.abs(pots[n] - pots[pp]))], {"domain"}),
}  # fmt: skip


def rotary_edges():
    """(case, mM, volts (cell, bath), torque, admitted) about the bound on a turning mode's arguments,
    ARGUMENT_BOUND in the absolute sum of each one's parts, which holds |x| and |X| within it: by a
    concentration and the load, by the voltage at a negative x, and at a common potential, where ψ
    is 0 and its parts are (F/RT)(|φ_N| + |φ_P|). One population, k = 1 fmol/s, λ = ζ = 0, and a
    drag-free rotor (X = x + w0), so that ln J-'s parts are x's and the load's alone."""
    case = RotaryCase(rotary("e0", ion="X", c=1, lam=0.0, zeta=0.0, k=1.0), shaft("s0", "e0", (0.0, "Hz")), 1)
    kbt = float(SI_KB * Decimal(CORE_T_K) * Decimal("1e21"))
    bound = rotor_law.ARGUMENT_BOUND
    tau = lambda w: -w * kbt / (2 * math.pi)  # noqa: E731  (w0 = -Θ τ / k_BT, Θ = 2π)
    out = []
    for parts, admitted in ((bound - 1e-6, True), (bound + 1e-6, False)):
        # x = 25 by the bath's level (each concentration raised, never lowered: put's increments
        # would cancel), and w0 = 25 - parts: X = 50 - parts.
        out.append((case, dict(X=(1.0, math.exp(25.0))), (0.0, 0.0), tau(25.0 - parts), admitted))
        # x = -40 by the bath's potential (x = -q ψ = ψ at c_N = c_P), and |w0| = parts - 40.
        out.append((case, dict(X=(1.0, 1.0)), (0.0, -40.0 * CORE_RT_F), tau(parts - 40.0), admitted))
        # ψ = 0 at a common potential, its parts 2 x 20, with x = 15: |w0| = parts - 55.
        common = 20.0 * CORE_RT_F
        out.append((case, dict(X=(1.0, math.exp(15.0))), (common, common), tau(parts - 55.0), admitted))
    return out


def rotary_misses(world, cases, states, edge_world, edges):
    """{criterion: whether some case misses it} (CRITERIA's names, on the turning modes):
    - rate: J, J+ and J- are the reference's (JUDGED_TOL of J+ + J-), and ω = Θ j;
    - balance: the loaded X and ln(J-/J+) are the reference's X (JUDGED_TOL of its parts), the heat
      is -RT J X >= 0, the guard holds, and the rotor's powers are the reference's, RT J w and
      N_r γ ω²;
    - slopes: dJ/dψ and dJ/d ln c at both rows are the reference's over f′ (1e-12 of J+ + J-);
    - domain: valid at every drawn state, and at each edge exactly where admitted."""
    spec, _, state, p, control = world
    misses = dict.fromkeys(sorted(CRITERIA - {"reversal", "cycle"}), False)
    T = spec.model.temperature_K
    rt = float(SI_R * Decimal(T))

    def near(name, value, exact, scale, tol=JUDGED_TOL):
        misses[name] |= not abs(Decimal(float(value)) - exact) <= Decimal(tol) * abs(scale)

    for (mM, volts), torques in zip(states, ROTARY_TORQUE_DRAWS, strict=True):
        s, given = put(spec, state, p, mM)
        pots = np.array([volts, 0.0])
        c = control._replace(rotor_torque_pN_nm=np.array(torques))
        with np.errstate(all="ignore"):
            pr = transporter.probe(s, pots, c, p, xp=np)
            e = transporter._evaluate(s, pots, c, p, xp=np)
            kr = transporter._population_rates(s, pots, c, p, xp=np)
            omega, _ = transporter._population_readouts(s, pots, c, p, xp=np)[-2:]
        misses["domain"] |= not bool(np.all(pr.populations.valid))
        misses["balance"] |= not bool(np.all((pr.populations.heat_pJ_s >= 0) & (pr.populations.guard <= pr.populations.allowance)))
        for n, case in enumerate(cases):
            at_b = case.entry["orientation"]["N"] == "b"
            ion = case.entry["roles"]["ion"]
            cP, cN = given[ion][int(at_b) ^ 1], given[ion][int(at_b)]
            phi_n, phi_p = (0.0, volts) if at_b else (volts, 0.0)
            psi = SI_F * Decimal(phi_n - phi_p) / (SI_R * Decimal(T))
            ref = rotary_exact(case, cP, cN, psi, torques[n], T)
            scale = ref.plus + ref.minus
            near("rate", pr.modes.j[0, n], ref.net, scale)
            near("rate", pr.modes.j_plus[0, n], ref.plus, ref.plus)
            near("rate", pr.modes.j_minus[0, n], ref.minus, ref.minus)
            near("rate", omega[n], ref.theta * ref.j, ref.theta * ref.s * scale)
            parts = abs(ref.x) + abs(ref.w) + 30
            near("balance", pr.modes.loaded_x[0, n], ref.X, parts)
            ratio = np.log(pr.modes.j_minus[0, n] / pr.modes.j_plus[0, n])
            near("balance", ratio, ref.X, parts)
            energy = Decimal(rt) * scale * parts / 1000
            work = Decimal(rt) * ref.net * ref.w / 1000
            near("balance", kr.derivatives["rotor_population_energy_pJ"][n], work, energy)
            heat = -Decimal(rt) * ref.net * ref.X / 1000
            near("balance", pr.populations.heat_pJ_s[n], heat, energy)
            count = Decimal(case.rotor["count"])
            om = ref.theta * ref.j
            drag = count * ref.gamma * om * om * Decimal("1e-9")
            power = count * ref.gamma * abs(om) * (abs(om) + abs(ref.theta * ref.s * scale)) * Decimal("1e-9")
            near("balance", kr.derivatives["rotor_dissipated_energy_pJ"][n], drag, power + Decimal("1e-300"), 1e-12)
            near("slopes", e.d_j_d_psi[0, n], ref.d_psi, scale, 1e-12)
            for row in range(2):
                near("slopes", e.d_j_d_ln_c[0, row, n], ref.d_ln_c[row], scale, 1e-12)
    spec, _, state, p, control = edge_world
    for case, mM, volts, tau, admitted in edges:
        s, _ = put(spec, state, p, mM)
        c = control._replace(rotor_torque_pN_nm=np.array([tau]))
        with np.errstate(all="ignore"):
            valid = transporter.probe(s, np.array(volts), c, p, xp=np).populations.valid
        misses["domain"] |= bool(valid[0]) != admitted
    return {name for name, missed in misses.items() if missed}


ROTARY_TORQUE_DRAWS = [
    tuple(float(v) for v in np.random.default_rng(seed).uniform(-1, 1, len(ROTARY_CASES)) * ROTARY_TORQUES)
    for seed in range(len(ROTARY_STATES))
]


@pytest.fixture(scope="module")
def rotary_worlds():
    raw = rotor_world([c.entry for c in ROTARY_CASES], [c.rotor for c in ROTARY_CASES])
    edge = rotary_edges()
    raw_edge = rotor_world([edge[0][0].entry], [edge[0][0].rotor])
    with scoped():
        worlds = []
        for r in (raw, raw_edge):
            spec = parse_spec(r)
            _, state, p, control = start(spec)
            worlds.append((spec, None, state, p, control))
    return worlds[0], worlds[1], edge


@pytest.mark.parametrize("plant", [None, *ROTARY_PLANTS], ids=str)
def test_the_rotary_step_holds_detailed_balance_under_its_load_and_each_plant_misses_it(
    plant, rotary_worlds, monkeypatch
):
    """FR-62 (docs/ROTARY_LOAD_DESIGN.md §13, §14.4): each turning population of five, with drags
    from none to heavy, both orientations, a charged and a neutral ion, at ten drawn states with
    drawn torques, is the 50-digit root of its loop (rotary_exact): its rates, ω, the loaded X, its
    heat -RT J X and the rotor's powers, and its slopes over f′; its domain bounds each argument's
    parts, ψ's at both potentials (B10, B15), which holds x and X within the bound on both sides.
    Each plant of the turning modes misses its criteria and no other. Host only, NumPy: about 5 s
    (the references' roots)."""
    world, edge_world, edges = rotary_worlds
    expected = set()
    if plant is not None:
        patches, expected = ROTARY_PLANTS[plant]
        for module, name, value in patches:
            monkeypatch.setattr(module, name, value)
    with scoped():
        found = rotary_misses(world, ROTARY_CASES, ROTARY_STATES, edge_world, edges)
    assert found == expected, (plant, found)


def rotor_steps(raw, steps, *, kinds=()):
    """(spec, impl, p, [the states at each step's end, the start first], [each step's control]):
    @3's own IMEX step on the host, each step holding its schedules' values at its start, as the
    runner's breakpoints do."""
    with scoped(*kinds):
        spec = parse_spec(copy.deepcopy(raw))
        impl = get_model(spec.model)
        state, p = impl.initial_values(spec)
        dt, states, controls = spec.execution.dt, [state], []
        for k in range(steps):
            control = impl.Control(*(v[0] for v in control_values(spec, [k * dt])))
            state, valid = impl.imex_step(state, dt, control, p, xp=np)
            assert bool(valid), k
            states.append(state)
            controls.append(control)
        history = impl.STATE_TYPE(*(np.stack(v) for v in zip(*states, strict=True)))
        diagnostics = impl.check_values(history, spec, steps=np.arange(steps + 1))
    return spec, impl, p, states, controls, diagnostics


def test_a_free_rotor_turns_exactly_under_its_schedules_and_a_lock_holds_it():
    """FR-61 (§14.4: a free rotor, with no population; the torque and lock schedules): two free rotors
    on a population axis of length zero, one torque switching at a breakpoint and one locked at
    another. On each step ω = τ/γ, so the angle, the drag heat N γ ω² and the work N τ ω are exact
    sums; a locked rotor's records hold bit for bit and it reads ω = 0; both ledgers close (the
    host's checks of every row). A drag per Hz is γ = value / 2π. Host only: about 1.5 s."""
    rotors = [
        shaft("r0", None, (1.5, "rad_per_s"), 2),
        shaft("r1", None, (0.5, "Hz"), 1),
    ]
    controls = [
        torque("r0", (0.0, 3.0), (0.002, -1.5)),
        dict(torque("r1", (0.0, 2.0)), lock=[{"time": 0.0, "locked": 0}, {"time": 0.003, "locked": 1}]),
    ]
    raw = rotor_world([], rotors, controls, end=0.005)
    spec, impl, p, states, used, diagnostics = rotor_steps(raw, 5)
    dt = spec.execution.dt
    gamma = np.array([1.5, 0.5 / (2 * math.pi)])
    assert np.array_equal(p.rotor_gamma, gamma) and list(p.rotor_count) == [2, 1]
    tau = [np.array([3.0, 2.0])] * 2 + [np.array([-1.5, 2.0])] * 3
    held = [np.array([1.0, 1.0])] * 3 + [np.array([1.0, 0.0])] * 2  # r1 locked from 3 ms.
    omega = [t / gamma * h for t, h in zip(tau, held, strict=True)]
    final = states[-1]
    turned = sum(np.abs(w) * dt for w in omega)  # r0 reverses: its angle's rounding is of this.
    assert np.all(np.abs(final.rotor_angle_rad - sum(w * dt for w in omega)) <= 4 * EPS * turned)
    drag = sum(np.array([2, 1]) * gamma * w * w * dt * 1e-9 for w in omega)
    work = sum(np.array([2, 1]) * t * w * dt * 1e-9 for t, w in zip(tau, omega, strict=True))
    assert np.allclose(final.rotor_dissipated_energy_pJ, drag, rtol=1e-15, atol=0)
    assert np.allclose(final.rotor_external_work_pJ, work, rtol=1e-15, atol=0)
    for name in ("rotor_angle_rad", "rotor_dissipated_energy_pJ", "rotor_external_work_pJ"):
        assert np.asarray(getattr(states[3], name))[1] == np.asarray(getattr(final, name))[1], name
    with scoped():
        columns = transporter._population_readouts(final, None, used[-1], p, xp=np)
    assert list(columns[-2]) == [-1.5 / 1.5, 0.0] and list(columns[-1]) == [0.0, 0.0]
    assert diagnostics["max_rotor_energy_error_pJ"] <= 1e-24
    assert diagnostics["max_rotor_turns_error_rad"] == 0.0  # A free rotor's: θ - 0.
    assert spec.model.kinds[0][1].rotors[1].drag_per == "Hz"  # Kept as declared, converted once.


def held_drive(name="m0", lam=0.3, **over):
    """A turning population at a held neutral drive: W held at both its ends (cell 0.8, bath 0.2)."""
    return rotary(name, ion="W", lam=lam, zeta=0.0, held_rows=[["ion", "P"], ["ion", "N"]], **over)


def held_reference(spec, entry, rotor, tau, bath=0.2):
    """rotary_exact at held_drive's drive (W held at 0.8 mM in the cell and `bath` in the bath), at
    the world's temperature."""
    case = RotaryCase(entry, rotor, 0)
    return rotary_exact(case, 0.8, bath, 0.0, tau, spec.model.temperature_K)


def test_a_turned_rotor_at_a_held_drive_books_its_root_and_closes_both_ledgers():
    """FR-62 (§14.4: one-way records on a turning population; the availability schedule): at a
    held drive and a constant torque the root is constant, so over five steps the angle, the
    cycles, the one-way records, the heat -RT J X, the population's work RT J w, the drag heat and
    the external work are the 50-digit root's rates times the time, and both ledgers close. At
    the stall torque J+ = J- != 0: no cycles and no turn, while both records grow. A drive of 10^6
    (W at 8e-7 mM in the bath) under the same load: the backward record, 3.5e5 times smaller than
    the net, keeps its own scale. The step rule before D453 booked the net count's rounding on it
    and missed by about 120 times the tolerance in these five steps (one row, about 1 s). An
    availability of 0 holds the rotor (ω 0, its records still), and a lock holds the population's
    records and the rotor's bit for bit. Host only: about 4 s."""
    rotor = shaft("r0", "m0", (0.01, "Hz"), 2)
    rt = float(SI_R * Decimal(CORE_T_K))
    # A load against the motor, its stall, and a strong drive under the load (D453).
    for bath, tau in ((0.2, -1.0), (0.2, None), (8e-7, -1.0)):
        entry = held_drive()
        raw = rotor_world([entry], [rotor], end=0.005, w=(0.8, bath))
        with scoped():
            spec = parse_spec(copy.deepcopy(raw))
        if tau is None:  # Stall: X = 0, tau = -k_B T x / Θ.
            kbt = SI_KB * Decimal(spec.model.temperature_K) * Decimal("1e21")
            x = (Decimal(bath) / Decimal(0.8)).ln()
            tau = float(kbt * x / (2 * Decimal(math.pi) / 3))
        raw["experiment"][transporter.ROTOR_SCHEDULE_KEY] = [torque("r0", (0.0, tau))]
        spec, impl, p, states, _, diagnostics = rotor_steps(raw, 5)
        ref = held_reference(spec, entry, rotor, tau, bath)
        t, f = Decimal(5 * spec.execution.dt), states[-1]
        scale = (ref.plus + ref.minus) * t
        checks = dict(
            cycle_count=(f.cycle_count[0, 0], ref.net * t, scale),
            cycle_forward_fmol=(f.cycle_forward_fmol[0, 0], ref.plus * t, ref.plus * t),
            cycle_backward_fmol=(f.cycle_backward_fmol[0, 0], ref.minus * t, ref.minus * t),
            rotor_angle_rad=(f.rotor_angle_rad[0], ref.theta * ref.j * t, ref.theta * ref.s * scale),
            cycle_dissipated_energy_pJ=(
                f.cycle_dissipated_energy_pJ[0], -Decimal(rt) * ref.net * ref.X * t / 1000,
                Decimal(rt) * scale * (abs(ref.x) + abs(ref.w) + 1) / 1000,
            ),
            rotor_population_energy_pJ=(
                f.rotor_population_energy_pJ[0], Decimal(rt) * ref.net * ref.w * t / 1000,
                Decimal(rt) * scale * (abs(ref.w) + 1) / 1000,
            ),
        )  # fmt: skip
        for name, (value, exact, size) in checks.items():
            error = abs(Decimal(float(value)) - exact)
            assert error <= Decimal(JUDGED_TOL) * size, (bath, tau, name)
        assert diagnostics["max_rotor_energy_error_pJ"] <= 1e-22, tau
        assert diagnostics["max_rotor_turns_error_rad"] <= 1e-12, tau
        if abs(ref.X) < Decimal("1e-12"):  # The stall: both records grow, no turn.
            assert float(f.cycle_forward_fmol[0, 0]) > 0 and float(f.cycle_backward_fmol[0, 0]) > 0
            assert abs(float(f.rotor_angle_rad[0])) <= 1e-10 * float(ref.theta * ref.s * scale)
    # An availability of 0 from 2 ms, and a lock from 3 ms: each holds what it holds, bit for bit.
    raw = rotor_world([held_drive()], [rotor], [torque("r0", (0.0, -1.0))], end=0.005)
    raw["experiment"][transporter.SCHEDULE_KEY] = [
        dict(transporter_id="m0", schedule=[{"time": 0.0, "availability": 1.0},
                                            {"time": 0.002, "availability": 0.0}])
    ]  # fmt: skip
    _, _, p, states, used, _ = rotor_steps(raw, 5)
    for name in ("rotor_angle_rad", "cycle_count", "cycle_forward_fmol", "rotor_external_work_pJ"):
        assert np.array_equal(np.asarray(getattr(states[2], name)), np.asarray(getattr(states[5], name)))
    with scoped():
        assert transporter._population_readouts(states[5], None, used[-1], p, xp=np)[-2][0] == 0.0
    raw["experiment"].pop(transporter.SCHEDULE_KEY)
    raw["experiment"][transporter.ROTOR_SCHEDULE_KEY] = [
        dict(torque("r0", (0.0, -1.0)), lock=[{"time": 0.0, "locked": 0}, {"time": 0.003, "locked": 1}])
    ]
    _, _, p, states, _, _ = rotor_steps(raw, 5)
    names = ("rotor_angle_rad", "rotor_dissipated_energy_pJ", "rotor_population_energy_pJ",
             "rotor_external_work_pJ", "cycle_count", "cycle_forward_fmol", "cycle_backward_fmol",
             "cycle_dissipated_energy_pJ")  # fmt: skip
    for name in names:
        assert np.array_equal(np.asarray(getattr(states[3], name)), np.asarray(getattr(states[5], name))), name
    assert float(states[3].rotor_angle_rad[0]) != 0.0


def test_a_turning_populations_current_is_its_loaded_rates_and_vanishes_at_its_stall_voltage():
    """FR-34 beside FR-62 (§14.4: the current readout and clamped rates; the proton readout): an
    asking turning population of a cation reads out e q J at its loaded rate, which clamped_rates
    gives at the row's own voltage, and 0 at the voltage where its loaded X is 0. A turning
    population that names its proton row reads out Δψ and Δp that no load changes. Host only, no
    step: about 1 s."""
    entry = rotary("m0", c=3, lam=0.4, zeta=0.25, **{transporter.CURRENT_READOUT_KEY: True})
    rotor = shaft("r0", "m0", (0.02, "Hz"))
    raw = rotor_world([entry], [rotor], [torque("r0", (0.0, -2.0))])
    with scoped():
        spec = parse_spec(raw)
        _, state, p, control = start(spec)
        volts = np.array([-0.05, 0.0])
        columns = transporter._population_readouts(state, volts, control, p, xp=np)
        e = transporter._evaluate(state, volts, control, p, xp=np)
        current = columns[len(transporter.GENERAL_READOUT_COLUMNS)][0]
        # N is the bath (end b): a cation's forward cycle moves charge from the cell outward.
        assert current == pytest.approx(CHARGE_PER_FMOL * float(e.j[0, 0]), rel=1e-15, abs=0)
        cycles, clamped = transporter.clamped_rates(state, control, p, volts[0] - volts[1], xp=np)
        assert cycles[0, 0] == pytest.approx(float(e.j[0, 0]), rel=1e-14, abs=0)
        assert clamped[0] == pytest.approx(current, rel=1e-14, abs=0)
        # The stall voltage: X = x + w = 0, by bisection on the cell's potential.
        low, high = -0.3, 0.3
        for _ in range(80):
            middle = (low + high) / 2
            t = transporter._evaluate(state, np.array([middle, 0.0]), control, p, xp=np).turning
            low, high = (middle, high) if float(t.loaded[0]) > 0 else (low, middle)
        at_stall = transporter._population_readouts(state, np.array([low, 0.0]), control, p, xp=np)
        assert abs(at_stall[len(transporter.GENERAL_READOUT_COLUMNS)][0]) <= 1e-12 * abs(current)
    raw = rotor_world([rotary("m0", ion="X", proton_readout="X")], [rotor])
    with scoped():
        spec = parse_spec(raw)
        _, state, p, control = start(spec)
        volts = np.array([-0.05, 0.0])
        free = transporter._population_readouts(state, volts, control, p, xp=np)
        loaded = transporter._population_readouts(
            state, volts, control._replace(rotor_torque_pN_nm=np.array([-5.0])), p, xp=np
        )
    first = len(transporter.GENERAL_READOUT_COLUMNS)
    for k in range(first, first + len(transporter.PROTON_READOUT_COLUMNS)):
        assert np.array_equal(free[k], loaded[k]), k
    assert free[0][0, 0] != loaded[0][0, 0]  # The load moves the rate.


ROTOR_REFUSALS = {  # name: (populations, rotors, rotor_controls, the reason)
    "version 1's keys turn no rotor": (
        [tk.population()], [shaft("r0", "pump_0")], None, "an entry in version 1's keys turns no rotor"),
    "a population that turns two rotors": (
        [rotary("m0"), rotary("m1")], [shaft("r0", "m0"), shaft("r1", "m0")], None,
        "already turns rotor"),
    "a rotating population that turns no rotor": (
        [rotary("m0")], [shaft("r0", None)], None, "turns exactly one rotor"),
    "a rotor turned by a law without a rotation": (
        [exchanger()], [shaft("r0", "exchanger_0")], None, "whose form declares no rotation"),
    "a turning population without its records": (
        [rotary("m0", one_way=False)], [shaft("r0", "m0")], None, "keeps its one-way records"),
    "a rotor on another patch": (
        [rotary("m0")], [shaft("r0", "m0", host="membrane_1")], None, "unknown host|is not its population's"),
    "a free rotor without drag": ([], [shaft("r0", None, (0.0, "Hz"))], None, "a free rotor's drag is positive"),
    "a negative drag": ([], [shaft("r0", None, (-1.0, "Hz"))], None, "drag.value must be finite and nonnegative"),
    "a drag per revolution": ([], [shaft("r0", None, (1.0, "rev"))], None, "drag.per is"),
    "a count of zero": ([], [shaft("r0", None, count=0)], None, "count"),
    "no supplier": ([], [shaft("r0", None, external_source=None)], None, "names its torque's supplier"),
    "a repeated rotor ID": ([], [shaft("r0", None), shaft("r0", None)], None, "must be unique"),
    "no rotors": ([rotary("m0")], [], None, "non-empty list of rotors"),
    "a torque without its source": (
        [rotary("m0")], [shaft("r0", "m0", external_source=None)], [torque("r0", (0.0, 1.0))],
        "external_source"),
    "a torque that is not finite": ([], [shaft("r0", None)], [torque("r0", (0.0, math.inf))], "finite"),
    "a lock of 2": ([], [shaft("r0", None)], [dict(rotor_id="r0", lock=[{"time": 0.0, "locked": 2}])],
                    "the integer 0 \\(free\\) or 1"),
    "a lock written as a real": ([], [shaft("r0", None)], [dict(rotor_id="r0", lock=[{"time": 0.0, "locked": 1.0}])],
                                 "the integer 0 \\(free\\) or 1"),
    "a lock written as a boolean": ([], [shaft("r0", None)], [dict(rotor_id="r0", lock=[{"time": 0.0, "locked": True}])],
                                    "the integer 0 \\(free\\) or 1"),
    "an empty rotor entry": ([], [shaft("r0", None)], [dict(rotor_id="r0")], "schedules at least one of torque, lock, direction or drag"),
    "an unknown rotor": ([], [shaft("r0", None)], [torque("r9", (0.0, 1.0))], "unknown rotor"),
    "a rotor scheduled twice": ([], [shaft("r0", None)], [torque("r0", (0.0, 1.0))] * 2, "at most once|twice"),
}  # fmt: skip


@pytest.mark.parametrize("name", ROTOR_REFUSALS)
def test_a_rotor_declaration_is_refused_with_its_reason(name):
    """FR-61, FR-62 (§14.4): each refusal of the rotor axis's parse and schedules, by name. Parses
    only: about 0.1 s each."""
    populations, rotors, controls, reason = ROTOR_REFUSALS[name]
    raw = rotor_world(populations, rotors, controls)
    with scoped(), pytest.raises(ConfigError, match=reason):
        parse_spec(raw)


def test_labels_the_trapezoid_and_every_operator_but_one_are_refused_beside_a_rotor_by_name():
    """FR-61, FR-62, FR-72, FR-81 (§14.3, §14.4; docs/ROTOR_EXCHANGE_COMPOSITION_DESIGN.md):
    refuses FR-42's labels on a row a turning population moves (its label_refusals; the labels'
    operator is refused beside a rotor before them), cells.heat.trapezoid_nonnegative@1 beside a
    rotor under IMEX Euler (admitted under ARS(2,2,2) and implicit-conductance solvers), and a
    rotor schedule on a world without rotors, by name; the composite's allow-list admits
    ROTOR_ADMITTED (compartments, scheduled bath composition, liquid routing) beside a rotor, and
    refuses every other registered operator by name (outside FR-71's passive closed reactions).
    Parses only: about 0.5 s."""
    from cells.models import pump_composite
    from cells.registry import operators

    raw = rotor_world([rotary("m0", ion="W")], [shaft("r0", "m0")])
    picked = copy.deepcopy(raw)
    picked["model"]["heat_bookings"] = {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING}
    picked["execution"]["solver"] = "cells.solver.imex_euler_face_electromigration@1"
    stray = exchange_world(exchanger(capacity=1e-6))
    stray["experiment"][transporter.ROTOR_SCHEDULE_KEY] = [torque("r0", (0.0, 1.0))]
    for world, reason in (
        (picked, "requires ARS\\(2,2,2\\) or an implicit-conductance solver"),
        (stray, "schedules a declaration's rotors; it declares none"),
    ):
        with scoped(), pytest.raises(ConfigError, match=reason):
            parse_spec(world)
    with scoped():
        spec = parse_spec(raw)
    declaration = dict(spec.model.kinds)[transporter.KIND_ID]
    (reason,) = transporter.label_refusals(declaration, ("W",))
    assert reason.startswith("m0 turns a rotor and moves the labelled W")
    assert transporter.label_refusals(declaration, ("X",)) == []
    laws = sorted(op.LAW_ID for op in operators.active().operators())
    assert set(pump_composite.ROTOR_ADMITTED) <= set(laws) and len(laws) > 10
    for law in laws:
        errors = pump_composite.rotor_errors([(SimpleNamespace(LAW_ID=law), None)], spec)
        assert (errors == []) == (law in pump_composite.ROTOR_ADMITTED), law
        assert all(law in e and "['r0']" in e for e in errors), law
    rotorless = SimpleNamespace(model=SimpleNamespace(kinds=()))
    assert pump_composite.rotor_errors([(SimpleNamespace(LAW_ID=laws[0]), None)], rotorless) == []


def _leak(raw, *, block=False, shift=False, records=False):
    """A gate-free K leak population on membrane_0 beside the rotor: FR-51's block, FR-64's shift
    of it, and @3's own one-way records of the patch's K route and the population's."""
    m, e, x = raw["model"], raw["experiment"], raw["execution"]
    channel = dict(
        id="leak_0", membrane_id="membrane_0", kinetic_law="cells.channel.kleak_always_open@1",
        max_permeability_m_per_s=1e-10, abundance=1.0, initial_gate=[],
        permeant_ions=[dict(species_id="K", relative_permeability=1.0)],
    )  # fmt: skip
    if block:
        channel["block"] = dict(
            law="cells.channel_block.open_channel_block_weighted_modes@1",
            blocker=dict(id="blocker", valence=4, side="inside", concentration_mM=5e-3),
            modes=[dict(weight=0.6, k0_mM=1e-3, electrical_distance=0.85),
                   dict(weight=0.4, k0_mM=1e-1, electrical_distance=0.30)],
        )  # fmt: skip
    if shift:
        channel["voltage_shift"] = {"block": {"reversal_of": "K"}}
    m["channels"] = [*m.get("channels", []), channel]
    e["channel_controls"] = [
        *e.get("channel_controls", []), dict(channel_id="leak_0", schedule=[dict(time=0.0, availability=1.0)])
    ]
    x["channel_capacity"] = len(m["channels"])
    if records:
        m["one_way_records"] = [
            dict(entity="membrane", id="membrane_0", species=["K"]),
            dict(entity="channel", id="leak_0", species=["K"]),
        ]
    return raw


ROTOR_OPTIONS = {  # The D327 probe's admitted options beside a rotor (§14.4, §15): a host row each.
    "IMEX Euler": lambda r: r["execution"].update(solver="cells.solver.imex_euler_face_electromigration@1"),
    "implicit conductances": lambda r: r["execution"].update(
        solver="cells.solver.imex_ars222_implicit_conductances@1"),
    "the floor field solver": lambda r: r["execution"].update(
        field_solver="cells.solver.capacitive_reduction_gauged_damped_newton@3"),
    "the sparse field solver": lambda r: r["execution"].update(
        field_solver="cells.solver.sparse_capacitive_reduction_gauged_damped_newton@1"),
    "FR-51's block": lambda r: _leak(r, block=True),
    "FR-64's shift": lambda r: _leak(r, block=True, shift=True),
    "@3's own one-way records": lambda r: _leak(r, records=True),
}  # fmt: skip


@pytest.mark.parametrize("option", ROTOR_OPTIONS)
def test_a_turned_rotor_steps_and_closes_both_ledgers_under_each_admitted_option(option):
    """D327 (§14.4, §15): each option the probe admits beside a rotor, on a turned rotor at a held
    drive beside a switching torque: three of @3's host steps, each valid, and every ledger closes
    on every row, the rotor's two among them. Host only: about 0.7 s each."""
    raw = rotor_world([held_drive()], [shaft("r0", "m0", (0.01, "Hz"), 2)],
                      [torque("r0", (0.0, -1.0), (0.002, -2.0))], end=0.005)  # fmt: skip
    ROTOR_OPTIONS[option](raw)
    _, _, _, states, _, diagnostics = rotor_steps(raw, 3)
    assert float(states[-1].rotor_angle_rad[0]) > 0.0
    assert diagnostics["max_rotor_energy_error_pJ"] <= 1e-22
    assert diagnostics["max_rotor_turns_error_rad"] <= 1e-12


def test_turning_refusals_names_a_refused_stage_and_no_admitted_one(rotary_worlds):
    """The rotary-load protocol's naming pass (its TABLE.md §5): at each edge of the argument bound, the rotor axis's
    turning_refusals names "the argument bound" exactly where the stage is refused, and nothing where it is admitted;
    a world without rotors gives []. Host only: under 0.5 s."""
    _, edge_world, edges = rotary_worlds
    spec, _, state, p, control = edge_world
    with scoped():
        for case, mM, volts, tau, admitted in edges:
            s, _ = put(spec, state, p, mM)
            c = control._replace(rotor_torque_pN_nm=np.array([tau]))
            with np.errstate(all="ignore"):
                names = transporter.turning_refusals(s, np.array(volts), c, p)
            assert names == ([] if admitted else [(0, "the argument bound")]), (mM, volts, tau)
        plain = parse_spec(exchange_world(exchanger(capacity=1e-6)))
        _, s, q, c = start(plain)
        assert transporter.turning_refusals(s, potentials_for(q), c, q) == []


def test_trapezoid_booking_beside_rotors_closes_ledgers_and_keeps_heat_nonnegative(monkeypatch):
    """FR-72: cells.heat.trapezoid_nonnegative@1 on cells.kind.transporter@1 beside public rotors
    books cycle heat, rotor drag heat, and both rotor work fields jointly by trapezoid under
    ARS(2,2,2) and implicit-conductance solvers, keeping heat increments non-negative across sharp
    transients where ARS(2,2,2)'s negative weight (-0.7071) trips dissipation checks, preserving
    every physical state field bitwise, closing rotor_energy/rotor_turns/global energy, catching
    a planted omission of companion work fields, and enforcing kind_registry seam validation.
    Host only: about 2 s."""
    from cells.execution.errors import NumericalError
    from cells.models import surface_pump_v3 as v3
    from cells.registry import kind_registry

    # 1. Stall-crossing voltage relaxation via a gentle K leak at dt = 2.5e-4:
    #    default ARS(2,2,2) books negative rotor drag heat and cycle heat via delta = -0.707 and
    #    fails check_values on dissipation monotonicity, while FR-72 trapezoid keeps both heats
    #    >= 0, preserves every physical state field bitwise, and closes all ledgers (rotor_energy,
    #    rotor_turns, global energy) with nonzero external torque work W_x and population work W_p.
    raw = rotor_world(
        [rotary("m0", ion="X", capacity_fmol_s=1e-2)],
        [shaft("r0", "m0", (0.01, "Hz"), 20)],
        [torque("r0", (0.0, -0.15))],
        end=0.005,
        x=(26.0, 10.0),
    )
    raw["execution"]["dt"] = 2.5e-4
    raw["execution"]["max_steps"] = 40
    raw = _leak(raw)
    raw["model"]["channels"][-1]["max_permeability_m_per_s"] = 5e-8
    with scoped():
        spec_tab = parse_spec(copy.deepcopy(raw))
        impl_tab = get_model(spec_tab.model)
        st_tab, p_tab = impl_tab.initial_values(spec_tab)
        ctrl_tab = impl_tab.Control(*(v[0] for v in control_values(spec_tab, [0.0])))
        next_tab, ok_tab = impl_tab.imex_step(st_tab, spec_tab.execution.dt, ctrl_tab, p_tab, xp=np)
        assert bool(ok_tab)
        assert float(next_tab.rotor_dissipated_energy_pJ[0]) < -1e-13
        assert float(next_tab.cycle_dissipated_energy_pJ[0]) < -1e-17
    with pytest.raises(NumericalError, match="dissipated_energy_pJ|dissipation"):
        rotor_steps(raw, 2)
    trap = trapezoid_booked(raw)
    spec_tr, impl_tr, p_tr, states_tr, _, diag_tr = rotor_steps(trap, 4)
    assert float(states_tr[1].rotor_dissipated_energy_pJ[0]) > 0.0
    assert float(states_tr[1].cycle_dissipated_energy_pJ[0]) > 0.0
    assert abs(float(states_tr[-1].rotor_external_work_pJ[0])) > 1e-12
    assert abs(float(states_tr[-1].rotor_population_energy_pJ[0])) > 1e-12
    assert all(
        float(b.rotor_dissipated_energy_pJ[0] - a.rotor_dissipated_energy_pJ[0]) >= 0.0
        and float(b.cycle_dissipated_energy_pJ[0] - a.cycle_dissipated_energy_pJ[0]) >= 0.0
        for a, b in zip(states_tr[:-1], states_tr[1:], strict=True)
    )
    # Physical state fields match tableau step bit-for-bit; only the 4 trapezoid fields differ.
    booked_set = set(v3.trapezoid_fields(impl_tr.structure))
    assert booked_set == {
        "cycle_dissipated_energy_pJ",
        "rotor_dissipated_energy_pJ",
        "rotor_external_work_pJ",
        "rotor_population_energy_pJ",
    }
    scale_set = {"rotor_energy_scale_pJ"}
    for field in next_tab._fields:
        if field in booked_set or field in scale_set:
            continue
        np.testing.assert_array_equal(getattr(states_tr[1], field), getattr(next_tab, field))
    assert diag_tr["max_rotor_energy_error_pJ"] <= 1e-21
    assert diag_tr["max_rotor_turns_error_rad"] <= 1e-12

    # 2. Planted fault: booking drag heat alone on trapezoid (dropping companion work fields)
    #    breaks rotor_energy well above its rounding + SOLVE_SHARE bound and fails check_values.
    orig_trapezoid_fields = v3.trapezoid_fields
    monkeypatch.setattr(
        v3,
        "trapezoid_fields",
        lambda structure: tuple(
            f
            for f in orig_trapezoid_fields(structure)
            if f not in transporter.ROTOR_TRAPEZOID_WORK_FIELDS
        ),
    )
    with pytest.raises(NumericalError, match="rotor_energy"):
        rotor_steps(trap, 2)
    monkeypatch.undo()

    # 3. Free rotor (0 populations) + locked rotor + N2 implicit-conductance solver all close.
    free_raw = trapezoid_booked(
        rotor_world(
            [],
            [shaft("r0", None, (1.5, "rad_per_s"), 2), shaft("r1", None, (0.5, "Hz"), 1)],
            [
                torque("r0", (0.0, 3.0), (0.002, -1.5)),
                dict(
                    torque("r1", (0.0, 2.0)),
                    lock=[{"time": 0.0, "locked": 0}, {"time": 0.003, "locked": 1}],
                ),
            ],
            end=0.005,
        )
    )
    _, _, _, free_states, _, free_diag = rotor_steps(free_raw, 5)
    assert free_diag["max_rotor_energy_error_pJ"] == 0.0
    assert float(free_states[4].rotor_dissipated_energy_pJ[1]) == float(
        free_states[3].rotor_dissipated_energy_pJ[1]
    )
    n2_raw = copy.deepcopy(trap)
    n2_raw["execution"]["solver"] = "cells.solver.imex_ars222_implicit_conductances@1"
    _, _, _, n2_states, _, n2_diag = rotor_steps(n2_raw, 3)
    assert float(n2_states[1].rotor_dissipated_energy_pJ[0]) > 0.0
    assert n2_diag["max_rotor_energy_error_pJ"] <= 1e-21

    # 4. kind_registry seam validation on trapezoid_companion_fields (static and bound).
    bad_field = kind_registry.Kind(
        kind_id="tests.kind.bad_companion@1",
        model_key="bad_companion",
        state_axes=(("bad_dissipated_energy_pJ", ("cell",)),),
        heat_bookings=(transporter.TRAPEZOID_BOOKING,),
        trapezoid_companion_fields=("nonexistent_field_pJ",),
    )
    assert any("does not hold" in e for e in kind_registry.declaration_errors(bad_field))
    no_trap = kind_registry.Kind(
        kind_id="tests.kind.no_trap@1",
        model_key="no_trap",
        state_axes=(("bad_work_pJ", ("cell",)),),
        trapezoid_companion_fields=("bad_work_pJ",),
    )
    assert any(
        "require cells.heat.trapezoid_nonnegative@1" in e
        for e in kind_registry.declaration_errors(no_trap)
    )
    dyn_bad = kind_registry.Kind(
        kind_id="tests.kind.dyn_bad_companion@1",
        model_key="dyn_bad_companion",
        heat_bookings=(transporter.TRAPEZOID_BOOKING,),
        declared_fields=lambda _e: kind_registry.KindFields(
            (("bad_dissipated_energy_pJ", ("cell",)),),
            (),
            (),
            (),
            trapezoid_companion_fields=("nonexistent_field_pJ",),
        ),
    )
    with pytest.raises(ValueError, match="trapezoid_companion_fields name distinct own state"):
        kind_registry.bound(dyn_bad, ())
    dyn_no_trap = kind_registry.Kind(
        kind_id="tests.kind.dyn_no_trap@1",
        model_key="dyn_no_trap",
        declared_fields=lambda _e: kind_registry.KindFields(
            (("bad_work_pJ", ("cell",)),),
            (),
            (),
            (),
            trapezoid_companion_fields=("bad_work_pJ",),
        ),
    )
    with pytest.raises(ValueError, match="require cells.heat.trapezoid_nonnegative@1"):
        kind_registry.bound(dyn_no_trap, ())


def test_coupled_rotors_and_serial_loaded_motor_match_reference_and_close_ledgers(monkeypatch):
    """FR-78: joint SPD viscous shaft coupling (rotor_couplings) and reversible two-step serial
    loaded motor kinetics (cells.cycle.ion_rotary_serial@1). Verifies:
    1) 5-shaft coupled SPD resistance torque-edge benchmark (unforced cruise vs selective opposing
       torque back-driving shaft 0 and slowing unforced neighbors, exact J+/J-, power closure,
       external work isolated to rotor_external_work_pJ);
    2) exact finite-difference parity of coupled dJ/dV and coupled dJ/d ln c (including N-side
       inhibition);
    3) single-shaft serial_loaded vs independent SciPy brentq across cruise, doubled drag,
       opposing torque, and acid/neutral pH drives (<= 1e-9);
    4) mixed coupled group (turned + free + locked + disabled) stepped under FR-72 trapezoid heat
       with strictly non-negative per-shaft drag heat and closed group rotor_energy / per-shaft
       rotor_turns ledgers, plus to_dict() round-trip;
    5) all fail-closed parse/definition/bare-term refusals, planted group-ledger corruption, and
       D148 static-absence on uncoupled ion_rotary_step@1. Host only: ~3 s."""
    from scipy.optimize import brentq

    from cells.execution.errors import NumericalError
    from cells.laws.cycles import ion_rotary_serial
    from cells.laws.mechanics import overdamped_rotor as rotor_law

    SERIAL = ion_rotary_serial.DECLARED_ID
    assert ion_rotary_serial.CYCLE.errors() == []

    def serial_pop(
        name="m0",
        ion="X",
        c=60,
        e_kt=3.200827785449053,
        ki=6.705810166865249e-4,
        k=3.612854493341793e-5,
        n_end="a",
        **over,
    ):
        entry = dict(
            id=name, host="membrane_0", law=SERIAL, orientation={"N": n_end}, capacity_fmol_s=k,
            roles={"ion": ion},
            parameters={"steps_per_turn": c, "intermediate_energy_kT": e_kt, "inhibition_k_mM": ki},
            held_rows=[], one_way=True,
        )
        entry.update(over)
        return entry

    # 1. Exact 5-shaft coupled SPD resistance benchmark (docs/COUPLED_ROTARY_LOAD_DESIGN.md §4).
    r_diag, r_off = 0.151965111605, -0.005838638395
    r_mat = [[r_diag if i == j else r_off for j in range(5)] for i in range(5)]
    pops5 = [serial_pop(f"m{i}") for i in range(5)]
    rotors5 = [shaft(f"r{i}", f"m{i}", (r_diag, "rad_per_s"), 1) for i in range(5)]
    coupling5 = [
        dict(
            id="coupled_5",
            rotors=[f"r{i}" for i in range(5)],
            resistance=dict(per="rad_per_s", matrix=r_mat),
        )
    ]
    raw5 = rotor_world(
        pops5,
        rotors5,
        [torque("r0", (0.0, -308.734553))],
        end=0.004,
        x=(3.981069147e-5, 1.0e-4),
    )
    raw5["model"]["temperature_K"] = 310.15
    raw5["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = coupling5
    spec5 = parse_spec(raw5)
    # Round-trip to_dict preserves rotor_couplings and parses to identical fingerprint.
    assert parse_spec(spec5.to_dict()).fingerprint == spec5.fingerprint
    assert transporter.ROTOR_COUPLINGS_KEY in spec5.to_dict()["model"][transporter.MODEL_KEY]
    _, state5, p5, ctrl5 = start(spec5)
    volts5 = np.array([-0.109916930, 0.0])  # V = phi_in - phi_out = -109.916930 mV
    e_forced = transporter._evaluate(state5, volts5, ctrl5, p5, xp=np)
    rv_forced = transporter._rotor_values(e_forced, ctrl5, p5, xp=np)
    assert bool(np.all(e_forced.valid))
    # Compare against unforced cruise (tau_x = 0 on all 5 shafts).
    ctrl0 = ctrl5._replace(rotor_torque_pN_nm=np.zeros(5))
    e_cruise = transporter._evaluate(state5, volts5, ctrl0, p5, xp=np)
    rv_cruise = transporter._rotor_values(e_cruise, ctrl0, p5, xp=np)
    assert bool(np.all(e_cruise.valid))
    assert float(rv_forced.omega[0]) == pytest.approx(-338.66189, abs=1e-4)
    for i in range(1, 5):
        assert float(rv_forced.omega[i]) == pytest.approx(941.80862, abs=1e-4)
        # Neighbor slowing relative to unforced cruise (-30.14 rad/s vs 0 in uncoupled rotors).
        assert float(rv_forced.omega[i] - rv_cruise.omega[i]) == pytest.approx(-30.14, abs=0.05)
    # One-way fluxes per rotor match exact reference values and close J+ - J- == J.
    scale5 = float(p5.cycle_rotor_scale[0])
    assert float(e_forced.j_plus[0, 0] * scale5) == pytest.approx(3066.782, abs=1e-2)
    assert float(e_forced.j_minus[0, 0] * scale5) == pytest.approx(6300.765, abs=1e-2)
    assert float(e_forced.j_plus[0, 1] * scale5) == pytest.approx(10596.633, abs=1e-2)
    assert float(e_forced.j_minus[0, 1] * scale5) == pytest.approx(1603.024, abs=1e-2)
    np.testing.assert_allclose(e_forced.j[0], e_forced.j_plus[0] - e_forced.j_minus[0], rtol=1e-13, atol=1e-18)
    # Exact group power closure and strictly non-negative Cholesky drag heat on every shaft.
    assert np.all(np.asarray(rv_forced.drag_heat) >= 0.0)
    q_fluid = float(np.sum(rv_forced.drag_heat))
    w_motor = float(np.sum(rv_forced.population_work))
    w_ext = float(np.sum(rv_forced.external_work))
    assert abs(w_motor + w_ext - q_fluid) / q_fluid <= 1e-12
    # External torque appears solely in shaft 0's external_work; shafts 1..4 have zero external work.
    assert float(rv_forced.external_work[0]) == pytest.approx(
        rotor_law.PJ_PER_PN_NM * (-308.734553) * float(rv_forced.omega[0]), rel=1e-14
    )
    np.testing.assert_array_equal(np.asarray(rv_forced.external_work[1:]), np.zeros(4))

    # 2. Exact finite-difference parity of coupled dJ/dV and coupled dJ/d ln c (P and inhibited N).
    pr5 = transporter.probe(state5, volts5, ctrl5, p5, xp=np)
    eps_v = 1e-7
    j_vp = transporter._evaluate(state5, volts5 + np.array([eps_v, 0.0]), ctrl5, p5, xp=np).j[0]
    j_vm = transporter._evaluate(state5, volts5 - np.array([eps_v, 0.0]), ctrl5, p5, xp=np).j[0]
    np.testing.assert_allclose(pr5.modes.d_j_d_v[0], (j_vp - j_vm) / (2 * eps_v), rtol=1e-7, atol=1e-18)
    eps_lnc = 1e-7
    c_in0, c_out0 = 3.981069147e-5, 1.0e-4
    # Row 0 is ion@P (outside), row 1 is ion@N (inside, inhibited).
    s_pp, _ = put(spec5, state5, p5, {"X": (c_in0, c_out0 * math.exp(eps_lnc))})
    s_pm, _ = put(spec5, state5, p5, {"X": (c_in0, c_out0 * math.exp(-eps_lnc))})
    j_pp = transporter._evaluate(s_pp, volts5, ctrl5, p5, xp=np).j[0]
    j_pm = transporter._evaluate(s_pm, volts5, ctrl5, p5, xp=np).j[0]
    np.testing.assert_allclose(e_forced.d_j_d_ln_c[0, 0], (j_pp - j_pm) / (2 * eps_lnc), rtol=1e-7, atol=1e-18)
    s_np, _ = put(spec5, state5, p5, {"X": (c_in0 * math.exp(eps_lnc), c_out0)})
    s_nm, _ = put(spec5, state5, p5, {"X": (c_in0 * math.exp(-eps_lnc), c_out0)})
    j_np = transporter._evaluate(s_np, volts5, ctrl5, p5, xp=np).j[0]
    j_nm = transporter._evaluate(s_nm, volts5, ctrl5, p5, xp=np).j[0]
    np.testing.assert_allclose(e_forced.d_j_d_ln_c[0, 1], (j_np - j_nm) / (2 * eps_lnc), rtol=1e-7, atol=1e-18)

    # 3. Single-shaft serial_loaded vs independent SciPy brentq across drag, torque, and pH regimes.
    e_kt = 3.200827785449053
    ki = 6.705810166865249e-4
    k_att = 3.612854493341793e-5
    theta60 = 2.0 * math.pi / 60.0
    kbt_310 = rotor_law.kbt_pn_nm(310.15)
    for gamma_val, tau_val, v_mV, c_in, c_out in (
        (r_diag, 0.0, -109.916930, 3.981069147e-5, 1.0e-4),       # cruise
        (2.0 * r_diag, 0.0, -109.916930, 3.981069147e-5, 1.0e-4), # doubled drag
        (r_diag, -308.734553, -109.916930, 3.981069147e-5, 1.0e-4),  # back-driving
        (r_diag, 0.0, -90.0, 1.0e-4, 1.0e-2),                     # acid bath (pH 5 vs 7)
        (r_diag, 0.0, -140.0, 1.0e-5, 1.0e-4),                    # alkaline cytosol (pH 8 vs 7)
    ):
        raw1 = rotor_world(
            [serial_pop("m0", c=60, e_kt=e_kt, ki=ki, k=k_att)],
            [shaft("r0", "m0", (gamma_val, "rad_per_s"), 1)],
            [torque("r0", (0.0, tau_val))],
            x=(c_in, c_out),
        )
        raw1["model"]["temperature_K"] = 310.15
        sp1 = parse_spec(raw1)
        _, st1, p1, ct1 = start(sp1)
        vv1 = np.array([v_mV * 1e-3, 0.0])
        ev1 = transporter._evaluate(st1, vv1, ct1, p1, xp=np)
        rv1 = transporter._rotor_values(ev1, ct1, p1, xp=np)
        assert bool(np.all(ev1.valid))
        # Independent SciPy brentq root directly from the closed-form two-step serial equation.
        psi_val = (F / (R * 310.15)) * (v_mV * 1e-3)
        drive = math.log(c_out / c_in) - psi_val
        k_rot = (k_att * rotor_law.N_PER_FMOL) / (1.0 + c_in / ki)

        def f_brent(omega, g=gamma_val, tv=tau_val, dr=drive, kr=k_rot):
            w_val = theta60 * (g * omega - tv) / kbt_310
            u = math.exp(0.5 * (dr - e_kt))
            rv = math.exp(w_val - e_kt)
            denom = u + 1.0 / u + 1.0 + rv
            j_net = kr * (u - rv / u) / denom
            return omega - theta60 * j_net

        om_ref = brentq(f_brent, -5000.0, 5000.0, xtol=1e-14, rtol=1e-14)
        assert float(rv1.omega[0]) == pytest.approx(om_ref, rel=0.0, abs=1e-9)

    # 4. Mixed coupled group (3 turned + 1 free + 1 locked + 1 disabled) stepped under FR-72
    #    trapezoid heat: non-negative drag heat per shaft, closed rotor_energy & rotor_turns.
    r6_diag, r6_off = 0.15, -0.008
    r6 = [[r6_diag if i == j else r6_off for j in range(6)] for i in range(6)]
    pops6 = [
        serial_pop("m0"),
        serial_pop("m1"),
        rotary("m2", ion="X", c=12, lam=0.4, zeta=0.5, k=2e-6, n_end="a"),  # mixed monomial+serial!
        serial_pop("m3"),  # turned rotor r3 locked
        serial_pop("m4"),  # turned rotor r4 disabled (availability = 0)
    ]
    rotors6 = [
        shaft("r0", "m0", (r6_diag, "rad_per_s"), 2),
        shaft("r1", "m1", (r6_diag, "rad_per_s"), 2),
        shaft("r2", "m2", (r6_diag, "rad_per_s"), 2),
        shaft("r3", "m3", (r6_diag, "rad_per_s"), 2),
        shaft("r4", "m4", (r6_diag, "rad_per_s"), 2),
        shaft("r5", None, (r6_diag, "rad_per_s"), 2),  # free rotor in the coupled group!
    ]
    raw6 = trapezoid_booked(
        rotor_world(
            pops6,
            rotors6,
            [
                torque("r0", (0.0, -250.0)),
                dict(torque("r3", (0.0, 10.0)), lock=[{"time": 0.0, "locked": 1}]),
                torque("r5", (0.0, 15.0)),
            ],
            end=0.004,
            x=(3.981069147e-5, 1.0e-4),
        )
    )
    raw6["model"]["temperature_K"] = 310.15
    raw6["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
        dict(id="mixed_6", rotors=[f"r{i}" for i in range(6)], resistance=dict(per="rad_per_s", matrix=r6))
    ]
    raw6["experiment"][transporter.SCHEDULE_KEY] = [
        dict(transporter_id="m4", schedule=[{"time": 0.0, "availability": 0.0}])
    ]
    _, _, p6, states6, used6, diag6 = rotor_steps(raw6, 4)
    assert diag6["max_rotor_energy_error_pJ"] <= 1e-18
    assert diag6["max_rotor_turns_error_rad"] <= 1e-11
    # Locked rotor r3 and disabled rotor r4 stay at zero angle; free rotor r5 turns via coupling+torque.
    assert float(states6[-1].rotor_angle_rad[3]) == 0.0
    assert float(states6[-1].rotor_angle_rad[4]) == 0.0
    assert float(states6[-1].rotor_angle_rad[5]) != 0.0
    # Every step's per-shaft Cholesky drag heat increment is strictly non-negative.
    for a, b in zip(states6[:-1], states6[1:], strict=True):
        assert np.all(np.asarray(b.rotor_dissipated_energy_pJ - a.rotor_dissipated_energy_pJ) >= 0.0)
    # Bare potential-free calls fail closed (+inf) for serial_loaded, matching monomial.
    assert np.any(np.isinf(transporter.stage_term(states6[0], None, used6[0], p6, xp=np)))
    assert np.any(np.isinf(transporter.material_term(states6[0], None, used6[0], p6, xp=np)))

    # 5. Planted corruption: dropping a coupled shaft from rotor_group_matrix breaks rotor_energy.
    orig_rotor_initial = transporter._rotor_initial

    def corrupt_rotor_initial(spec, declaration):
        st, v = orig_rotor_initial(spec, declaration)
        if "rotor_group_matrix" in v:
            v["rotor_group_matrix"] = np.eye(v["rotor_group_matrix"].shape[0])
        return st, v

    monkeypatch.setattr(transporter, "_rotor_initial", corrupt_rotor_initial)
    with pytest.raises(NumericalError, match="rotor_energy"):
        rotor_steps(raw6, 2)
    monkeypatch.undo()

    # 6. Fail-closed parse & definition refusals for rotor_couplings and serial_loaded.
    def coupled_plant(couplings=None, *, backend=None, projective=False, rotors_over=None, pops_over=None):
        r = copy.deepcopy(raw5)
        if pops_over is not None:
            r["model"][transporter.MODEL_KEY]["populations"] = pops_over
        if rotors_over is not None:
            r["model"][transporter.MODEL_KEY]["rotors"] = rotors_over
        if couplings is not None:
            r["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = couplings
        if backend is not None:
            r["execution"]["backend"] = backend
        if projective:
            r["execution"]["projective"] = {
                "method": "cells.execution.projective_forward_euler@1",
                "burst_steps": 2,
                "jump": {"rule": "fixed", "steps": 2, "min_steps": 1},
            }
        return r

    asym = [row[:] for row in r_mat]
    asym[0][1] += 1e-3
    non_spd = [[r_diag if i == j else -0.1 for j in range(5)] for i in range(5)]
    diag_bad = [row[:] for row in r_mat]
    diag_bad[0][0] = r_diag * 1.1
    mismatch_rotors = copy.deepcopy(rotors5)
    mismatch_rotors[1]["count"] = 2
    bad_inh = copy.deepcopy(pops5)
    bad_inh[0]["parameters"]["inhibition_k_mM"] = -1.0
    refusal_cases = (
        (coupled_plant([]), "non-empty list of rotor couplings"),
        (coupled_plant([dict(id="one", rotors=["r0"], resistance=dict(per="rad_per_s", matrix=[[r_diag]]))]), "2 to 16 distinct rotor IDs"),
        (coupled_plant([dict(id="asym", rotors=[f"r{i}" for i in range(5)], resistance=dict(per="rad_per_s", matrix=asym))]), "not symmetric"),
        (coupled_plant([dict(id="nonspd", rotors=[f"r{i}" for i in range(5)], resistance=dict(per="rad_per_s", matrix=non_spd))]), "not symmetric positive definite"),
        (coupled_plant([dict(id="diagbad", rotors=[f"r{i}" for i in range(5)], resistance=dict(per="rad_per_s", matrix=diag_bad))]), "does not match rotor"),
        (
            coupled_plant([
                dict(id="g1", rotors=["r0", "r1"], resistance=dict(per="rad_per_s", matrix=[[r_diag, r_off], [r_off, r_diag]])),
                dict(id="g2", rotors=["r1", "r2"], resistance=dict(per="rad_per_s", matrix=[[r_diag, r_off], [r_off, r_diag]])),
            ]),
            "already belongs to coupling",
        ),
        (coupled_plant(rotors_over=mismatch_rotors), "equal count"),
        (coupled_plant(pops_over=bad_inh), "inhibition_k_mM"),
        (coupled_plant(backend="gpu"), "cpu backend only"),
        (coupled_plant(projective=True), "execution.projective"),
    )
    for bad_raw, pattern in refusal_cases:
        with pytest.raises(ConfigError, match=pattern):
            parse_spec(bad_raw)

    # 7. D148 static-absence & B1/B2/B3 regression checks.
    plain_raw = rotor_world([rotary("m0")], [shaft("r0", "m0")])
    with scoped():
        plain_spec = parse_spec(plain_raw)
        _, _, p_plain, _ = start(plain_spec)
    for field in (*transporter.SERIAL_LOADED_FIELDS, *transporter.ROTOR_COUPLED_LAYOUT_FIELDS):
        assert field not in type(p_plain)._fields
    assert transporter.ROTOR_COUPLINGS_KEY not in plain_spec.to_dict()["model"][transporter.MODEL_KEY]
    # Uncoupled rotor keeps exact 3-field RotorEntry inside OneWayEntry (no CoupledRotorEntry).
    plain_entry = transporter.structure_entry(dict(plain_spec.model.kinds)[transporter.KIND_ID])
    assert isinstance(plain_entry.entry, transporter.RotorEntry)
    assert len(plain_entry.entry) == 3
    coupled_entry = transporter.structure_entry(dict(spec5.model.kinds)[transporter.KIND_ID])
    assert isinstance(coupled_entry.entry, transporter.CoupledRotorEntry)

    # B1 regression: entity axis W is last on all ROTOR_COUPLED_LAYOUT_FIELDS so lifecycle_axis
    # and partition.kind_role_fields accept the bound coupled kind without error.
    from cells.models import pump_composite_adapter as adapter
    from cells.operators import partition
    from cells.registry import kind_registry

    bound_coupled = kind_registry.bound(transporter.TRANSPORTER, coupled_entry)
    for fname in transporter.ROTOR_COUPLED_LAYOUT_FIELDS:
        assert transporter.FIELD_AXES[fname] == ("cycle_rotor_partner", transporter.ROTOR_AXIS)
        assert (
            adapter.lifecycle_axis(fname, bound_coupled.field_axes[fname], bound_coupled.internal_axes)
            == transporter.ROTOR_AXIS
        )
    role_fields = partition.kind_role_fields(
        SimpleNamespace(inner=SimpleNamespace(BOUND_KINDS=(bound_coupled,)))
    )
    assert isinstance(role_fields, tuple)

    # B2 regression: coupled material_term bounds cross-species spectral radius (positive off-diag).
    r2_diag, r2_off = 0.20, 0.195
    raw_xs = rotor_world(
        [
            serial_pop("mw", ion="W", c=10, e_kt=2.0, ki=1.0, k=1e-4, n_end="a"),
            serial_pop("mz", ion="Z", c=10, e_kt=2.0, ki=1.0, k=1e-4, n_end="a"),
        ],
        [
            shaft("rw", "mw", (r2_diag, "rad_per_s"), 1),
            shaft("rz", "mz", (r2_diag, "rad_per_s"), 1),
        ],
        [torque("rw", (0.0, 0.0)), torque("rz", (0.0, 0.0))],
        w=(0.05, 1.0),
    )
    raw_xs["model"]["species"].append({"id": "Z", "valence": 0, "standard_mu_RT": 0.0})
    for nd in (*raw_xs["model"]["cells"], *raw_xs["model"]["extracellular"]):
        nd["initial_amount_fmol"]["Z"] = (0.05 if nd["id"] == "cell_0" else 1.0) * nd["volume_pL"]
    for patch in raw_xs["model"]["membranes"]:
        patch["permeability_m_per_s"]["Z"] = 0.0
    raw_xs["execution"]["material_balance_atol_fmol"]["Z"] = 1e-10
    raw_xs["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
        dict(
            id="cross_sp",
            rotors=["rw", "rz"],
            resistance=dict(per="rad_per_s", matrix=[[r2_diag, r2_off], [r2_off, r2_diag]]),
        )
    ]
    spec_xs = parse_spec(raw_xs)
    _, st_xs, p_xs, ct_xs = start(spec_xs)
    v_xs = np.array([0.0, 0.0])
    mat_rate = float(transporter.material_term(st_xs, v_xs, ct_xs, p_xs, xp=np)[0])
    # Exact 2x2 cell-only ODE Jacobian spectral radius by finite difference on (n_W, n_Z).
    sp_ids = list(spec_xs.model.species_ids)
    iw, iz = sp_ids.index("W"), sp_ids.index("Z")
    jac_xs = np.zeros((2, 2))
    dn = 1e-7
    for col, sidx in enumerate((iw, iz)):
        inc_p = st_xs.amount_increment.copy()
        inc_m = st_xs.amount_increment.copy()
        inc_p[sidx, 0] += dn
        inc_m[sidx, 0] -= dn
        rp = transporter.rates(st_xs._replace(amount_increment=inc_p), v_xs, ct_xs, p_xs, xp=np).cell
        rm = transporter.rates(st_xs._replace(amount_increment=inc_m), v_xs, ct_xs, p_xs, xp=np).cell
        jac_xs[0, col] = (float(rp[iw, 0]) - float(rm[iw, 0])) / (2 * dn)
        jac_xs[1, col] = (float(rp[iz, 0]) - float(rm[iz, 0])) / (2 * dn)
    rho_xs = float(np.max(np.abs(np.linalg.eigvals(jac_xs))))
    assert rho_xs > 0.0
    assert mat_rate >= rho_xs * (1.0 - 1e-6), (mat_rate, rho_xs)

    # B3 regression: subtraction-free serial_one_way matches 60-digit Decimal at extreme arguments.
    with localcontext() as ctx:
        ctx.prec = 60
        for d_val, w_val, e_val, a_val in (
            (-30.0, 30.0, -20.0, 0.0),
            (30.0, -30.0, -20.0, 0.75),
            (-16.0, 39.10, -10.0, 0.5),
        ):
            jp, jm, jn, lam, zet, dneg = rotor_law.serial_one_way(
                np.array([10.0]),
                np.array([-d_val]),
                np.array([w_val]),
                np.array([e_val]),
                np.array([a_val]),
                xp=np,
            )
            dd, dw, de, da = (Decimal(str(v)) for v in (d_val, w_val, e_val, a_val))
            e1 = (da * (dd - de)).exp()
            e2 = (-(Decimal(1) - da) * (dd - de)).exp()
            e3 = Decimal(1)
            e4 = (dw - de).exp()
            s_dec = e1 + e2 + e3 + e4
            k_dec = Decimal(10).exp()
            jp_dec = k_dec * e1 / s_dec
            jm_dec = jp_dec * (-dd + dw).exp()
            lam_dec = e4 / s_dec
            zet_dec = (e2 + da * (e3 + e4)) / s_dec
            dneg_dec = lam_dec * jp_dec + ((e1 + e2 + e3) / s_dec) * jm_dec
            assert float(lam[0]) == pytest.approx(float(lam_dec), rel=1e-13, abs=0.0)
            assert float(zet[0]) == pytest.approx(float(zet_dec), rel=1e-13, abs=0.0)
            assert float(dneg[0]) == pytest.approx(float(dneg_dec), rel=1e-13, abs=0.0)


def test_scheduled_rotor_direction_drag_and_coupled_resistance():
    """FR-85: piecewise-constant scheduled shaft gear/sense (`direction`), uncoupled scalar viscous
    drag (`drag`), and coupled SPD viscous resistance (`rotor_coupling_controls`). Verifies:
    1) 5-shaft coupled SPD `ion_rotary_serial@1` under 3-interval regulated direction reversal
       ([+1]*5 -> [-1,+1,+1,+1,+1] with modified SPD resistance -> [+1]*5, zero external torque):
       inward motor flux stays positive in all 3 intervals, shaft 0 reverses physical speed,
       neighbor speeds respond reciprocally, signed physical torque/speed match motor work, exact
       finite-difference parity of coupled dJ/dV & dJ/d ln c under reversed gear & new R, zero
       edge impulse, motor_work == viscous_dissipation (< 1e-12 rel), and closed ledgers under
       ARS(2,2,2)+trapezoid, N2 implicit conductances, and IMEX Euler;
    2) independent scheduled coupled SPD resistance (nominal -> 2x SPD -> nominal, direction +1,
       zero external torque) and mixed coupled + uncoupled sibling scheduled scalar drag;
    3) uncoupled scheduled scalar `drag` (rad_per_s and Hz, plus free rotor) and uncoupled
       scheduled `direction` on both `ion_rotary_step@1` and `ion_rotary_serial@1`, including
       nonzero applied physical external torque under direction=-1 closing W_pop + W_ext == Q_drag;
    4) all fail-closed parse/definition/control_domain refusals, to_dict() round-trip parity,
       batch_signature/structure_key separation, B1 lifecycle axis checks, and D148 static absence.
    Host only: ~5 s."""
    from cells.laws.cycles import ion_rotary_serial
    from cells.laws.mechanics import overdamped_rotor as rotor_law
    from cells.models import pump_composite_adapter as adapter
    from cells.operators import partition
    from cells.registry import kind_registry

    SERIAL = ion_rotary_serial.DECLARED_ID

    def serial_pop(name="m0", ion="X", c=60, e_kt=3.200827785449053, ki=6.705810166865249e-4,
                   k=3.612854493341793e-5, n_end="a"):
        return dict(
            id=name, host="membrane_0", law=SERIAL, orientation={"N": n_end}, capacity_fmol_s=k,
            roles={"ion": ion},
            parameters={"steps_per_turn": c, "intermediate_energy_kT": e_kt, "inhibition_k_mM": ki},
            held_rows=[], one_way=True,
        )

    r_diag, r_off = 0.151965111605, -0.005838638395
    r_nom = [[r_diag if i == j else r_off for j in range(5)] for i in range(5)]
    # Slightly modified physical SPD resistance during the reversal interval.
    r_rev = [
        [
            (1.12 * r_diag if i == 0 else 1.04 * r_diag)
            if i == j
            else (0.85 * r_off if (i == 0 or j == 0) else 1.05 * r_off)
            for j in range(5)
        ]
        for i in range(5)
    ]
    r_2x = [[2.0 * v for v in row] for row in r_nom]

    pops5 = [serial_pop(f"m{i}") for i in range(5)]
    rotors5 = [shaft(f"r{i}", f"m{i}", (r_diag, "rad_per_s"), 1, external_source=None) for i in range(5)]
    coupling5 = [
        dict(
            id="coupled_5",
            rotors=[f"r{i}" for i in range(5)],
            resistance=dict(per="rad_per_s", matrix=r_nom),
        )
    ]

    # 1. Coupled 5-shaft 3-interval regulated direction reversal + state-dependent SPD resistance,
    #    strictly zero external torque (no external_source even needed).
    raw_rev = trapezoid_booked(
        rotor_world(
            pops5,
            rotors5,
            [
                dict(
                    rotor_id="r0",
                    direction=[
                        {"time": 0.0, "direction": 1},
                        {"time": 0.001, "direction": -1},
                        {"time": 0.002, "direction": 1},
                    ],
                )
            ],
            end=0.003,
            x=(3.981069147e-5, 1.0e-4),
        )
    )
    raw_rev["model"]["temperature_K"] = 310.15
    raw_rev["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = coupling5
    raw_rev["experiment"][transporter.ROTOR_COUPLING_SCHEDULE_KEY] = [
        dict(
            coupling_id="coupled_5",
            resistance=[
                {"time": 0.0, "matrix": r_nom},
                {"time": 0.001, "matrix": r_rev},
                {"time": 0.002, "matrix": r_nom},
            ],
        )
    ]
    spec_rev = parse_spec(raw_rev)
    # Round-trip to_dict / parse_spec preserves schedules and fingerprint identically; no new model keys.
    rt_rev = spec_rev.to_dict()
    assert parse_spec(rt_rev) == spec_rev
    assert parse_spec(rt_rev).fingerprint == spec_rev.fingerprint
    assert set(rt_rev["model"][transporter.MODEL_KEY]) == {
        "populations",
        "rotors",
        "rotor_couplings",
    }
    assert transporter.ROTOR_COUPLING_SCHEDULE_KEY in rt_rev["experiment"]

    # Instantaneous stage physics at t=0 (+1, R_nom), t=0.001 (-1, R_rev), t=0.002 (+1, R_nom).
    struct_rev = surface_pump_v3.structure(spec_rev.model)
    st_rev, p_rev = surface_pump_v3.initial_values(spec_rev, structure=struct_rev)
    ctrls_rev = control_values(spec_rev, [0.0, 0.001, 0.002])
    c_i0 = jax.tree.map(lambda a: a[0], ctrls_rev)
    c_i1 = jax.tree.map(lambda a: a[1], ctrls_rev)
    c_i2 = jax.tree.map(lambda a: a[2], ctrls_rev)
    volts5 = np.array([-0.109916930, 0.0])
    e0 = transporter._evaluate(st_rev, volts5, c_i0, p_rev, xp=np)
    e1 = transporter._evaluate(st_rev, volts5, c_i1, p_rev, xp=np)
    e2 = transporter._evaluate(st_rev, volts5, c_i2, p_rev, xp=np)
    rv0 = transporter._rotor_values(e0, c_i0, p_rev, xp=np)
    rv1 = transporter._rotor_values(e1, c_i1, p_rev, xp=np)
    rv2 = transporter._rotor_values(e2, c_i2, p_rev, xp=np)
    assert bool(np.all(e0.valid)) and bool(np.all(e1.valid)) and bool(np.all(e2.valid))
    # Shaft 0 reverses physical speed (+w -> -w' -> +w) while ALL 5 motors keep positive inward flux!
    assert float(rv0.omega[0]) > 0.0 and float(rv1.omega[0]) < 0.0 and float(rv2.omega[0]) > 0.0
    np.testing.assert_allclose(rv0.omega, rv2.omega, rtol=1e-14, atol=0.0)
    assert np.all(np.asarray(e0.j[0]) > 0.0)
    assert np.all(np.asarray(e1.j[0]) > 0.0)
    assert np.all(np.asarray(e2.j[0]) > 0.0)
    # Neighbors 1..4 shift reciprocally when shaft 0 reverses gear & R changes.
    assert np.all(np.asarray(rv1.omega[1:]) > 0.0)
    assert float(rv1.omega[1]) != pytest.approx(float(rv0.omega[1]), rel=1e-4)
    # Readouts: physical shaft torque * physical speed == motor work / 1e-9; external work == 0.
    for rv in (rv0, rv1, rv2):
        np.testing.assert_array_equal(np.asarray(rv.external_work), np.zeros(5))
        assert np.all(np.asarray(rv.drag_heat) >= 0.0)
        np.testing.assert_allclose(
            rotor_law.PJ_PER_PN_NM * np.asarray(rv.torque) * np.asarray(rv.omega),
            np.asarray(rv.population_work),
            rtol=1e-12,
            atol=1e-24,
        )
        w_m = float(np.sum(rv.population_work))
        q_d = float(np.sum(rv.drag_heat))
        assert abs(w_m - q_d) / q_d <= 1e-12
    # Shaft 0 physical motor torque flips sign along with physical speed during reversal.
    assert float(rv0.torque[0]) > 0.0 and float(rv1.torque[0]) < 0.0 and float(rv2.torque[0]) > 0.0
    # Verify exact finite-difference parity of coupled dJ/dV and dJ/d ln c under reversed gear & R_rev.
    pr1 = transporter.probe(st_rev, volts5, c_i1, p_rev, xp=np)
    eps_v = 1e-7
    j_vp = transporter._evaluate(st_rev, volts5 + np.array([eps_v, 0.0]), c_i1, p_rev, xp=np).j[0]
    j_vm = transporter._evaluate(st_rev, volts5 - np.array([eps_v, 0.0]), c_i1, p_rev, xp=np).j[0]
    np.testing.assert_allclose(pr1.modes.d_j_d_v[0], (j_vp - j_vm) / (2 * eps_v), rtol=1e-7, atol=1e-18)
    eps_c = 1e-7
    c_in0, c_out0 = 3.981069147e-5, 1.0e-4
    s_np, _ = put(spec_rev, st_rev, p_rev, {"X": (c_in0 * math.exp(eps_c), c_out0)})
    s_nm, _ = put(spec_rev, st_rev, p_rev, {"X": (c_in0 * math.exp(-eps_c), c_out0)})
    j_np = transporter._evaluate(s_np, volts5, c_i1, p_rev, xp=np).j[0]
    j_nm = transporter._evaluate(s_nm, volts5, c_i1, p_rev, xp=np).j[0]
    np.testing.assert_allclose(e1.d_j_d_ln_c[0, 1], (j_np - j_nm) / (2 * eps_c), rtol=1e-7, atol=1e-18)

    # Multi-step host integration across all 3 intervals (3 steps, 1 ms each) under:
    # (a) ARS(2,2,2) + trapezoid, (b) N2 implicit conductances + trapezoid, (c) IMEX Euler (tableau).
    for solver_id, use_trap in (
        ("cells.solver.imex_ars222_face_electromigration@1", True),
        ("cells.solver.imex_ars222_implicit_conductances@1", True),
        ("cells.solver.imex_euler_face_electromigration@1", False),
    ):
        case_raw = copy.deepcopy(raw_rev)
        case_raw["execution"]["solver"] = solver_id
        if not use_trap:
            case_raw["model"].pop("heat_bookings", None)
        _, _, _, states, _, diag = rotor_steps(case_raw, 3)
        assert diag["max_rotor_energy_error_pJ"] <= 1e-18, solver_id
        assert diag["max_rotor_turns_error_rad"] <= 1e-10, solver_id
        # Interval 0 (0..1): theta0 rises; Interval 1 (1..2): theta0 falls; Interval 2 (2..3): rises.
        assert float(states[1].rotor_angle_rad[0]) > 0.0
        assert float(states[2].rotor_angle_rad[0]) < float(states[1].rotor_angle_rad[0])
        assert float(states[3].rotor_angle_rad[0]) > float(states[2].rotor_angle_rad[0])
        # All 5 motors keep positive inward cycle_count increments on every single step!
        for a, b in zip(states[:-1], states[1:], strict=True):
            assert np.all(np.asarray(b.cycle_count[0] - a.cycle_count[0]) > 0.0)
            assert np.all(np.asarray(b.rotor_dissipated_energy_pJ - a.rotor_dissipated_energy_pJ) >= 0.0)
            np.testing.assert_array_equal(np.asarray(b.rotor_external_work_pJ), np.zeros(5))
        # Exact work == viscous dissipation across the whole 3-interval trajectory.
        w_tot = float(np.sum(states[-1].rotor_population_energy_pJ))
        q_tot = float(np.sum(states[-1].rotor_dissipated_energy_pJ))
        assert abs(w_tot - q_tot) / q_tot <= 1e-12

    # 2. Independent scheduled coupled SPD resistance (nominal -> 2x SPD -> nominal, fixed +1 dir),
    #    plus mixed coupled group + uncoupled sibling scheduled scalar drag.
    raw_2x = copy.deepcopy(raw_rev)
    raw_2x["experiment"].pop(transporter.ROTOR_SCHEDULE_KEY)
    raw_2x["experiment"][transporter.ROTOR_COUPLING_SCHEDULE_KEY] = [
        dict(
            coupling_id="coupled_5",
            per="rad_per_s",
            resistance=[
                {"time": 0.0, "matrix": r_nom},
                {"time": 0.001, "matrix": r_2x},
                {"time": 0.002, "matrix": r_nom},
            ],
        )
    ]
    spec_2x = parse_spec(raw_2x)
    assert parse_spec(spec_2x.to_dict()).fingerprint == spec_2x.fingerprint
    _, _, _, states_2x, _, diag_2x = rotor_steps(raw_2x, 3)
    assert diag_2x["max_rotor_energy_error_pJ"] <= 1e-18
    assert diag_2x["max_rotor_turns_error_rad"] <= 1e-10
    assert "rotor_geared_turn_rad" not in type(states_2x[0])._fields  # D148: no direction scheduled!
    d_int0 = np.asarray(states_2x[1].rotor_angle_rad - states_2x[0].rotor_angle_rad)
    d_int1 = np.asarray(states_2x[2].rotor_angle_rad - states_2x[1].rotor_angle_rad)
    d_int2 = np.asarray(states_2x[3].rotor_angle_rad - states_2x[2].rotor_angle_rad)
    assert np.all(d_int1 < 0.8 * d_int0) and np.all(d_int2 > 1.2 * d_int1)
    assert (
        abs(
            float(np.sum(states_2x[-1].rotor_population_energy_pJ))
            - float(np.sum(states_2x[-1].rotor_dissipated_energy_pJ))
        )
        / float(np.sum(states_2x[-1].rotor_dissipated_energy_pJ))
        <= 1e-12
    )

    # Mixed coupled group (r0, r1) + uncoupled sibling (r2) with scheduled scalar drag.
    raw_mix = rotor_world(
        [serial_pop("m0"), serial_pop("m1"), serial_pop("m2")],
        [
            shaft("r0", "m0", (r_diag, "rad_per_s"), 1, external_source=None),
            shaft("r1", "m1", (r_diag, "rad_per_s"), 1, external_source=None),
            shaft("r2", "m2", (r_diag, "rad_per_s"), 1, external_source=None),
        ],
        [dict(rotor_id="r2", drag=[{"time": 0.0, "drag": r_diag}, {"time": 0.001, "drag": 3.0 * r_diag}])],
        end=0.002,
        x=(3.981069147e-5, 1.0e-4),
    )
    raw_mix["model"]["temperature_K"] = 310.15
    raw_mix["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
        dict(id="pair", rotors=["r0", "r1"], resistance=dict(per="rad_per_s", matrix=[[r_diag, r_off], [r_off, r_diag]]))
    ]
    _, _, _, st_mix, _, diag_mix = rotor_steps(raw_mix, 2)
    assert diag_mix["max_rotor_energy_error_pJ"] <= 1e-18
    assert diag_mix["max_rotor_turns_error_rad"] <= 1e-10
    d_r2_a = float(st_mix[1].rotor_angle_rad[2] - st_mix[0].rotor_angle_rad[2])
    d_r2_b = float(st_mix[2].rotor_angle_rad[2] - st_mix[1].rotor_angle_rad[2])
    assert d_r2_b < 0.7 * d_r2_a

    # 3. Uncoupled scheduled scalar `drag` (rad_per_s and Hz) and scheduled `direction` on both
    #    `ion_rotary_step@1` and `ion_rotary_serial@1`, with nonzero physical external torque under
    #    direction=-1 verifying tau_motor_ext = -tau_phys_ext and W_pop + W_ext == Q_drag.
    for law_label, pop_entry in (
        ("monomial", rotary("m0", ion="X", c=12, lam=0.5, zeta=0.5, k=2e-6, n_end="a")),
        ("serial", serial_pop("m0")),
    ):
        raw_unc = trapezoid_booked(
            rotor_world(
                [pop_entry],
                [shaft("r0", "m0", (0.5, "Hz"), 1)],
                [
                    dict(
                        rotor_id="r0",
                        torque=[{"time": 0.0, "torque_pN_nm": 12.0}],
                        direction=[{"time": 0.0, "direction": 1}, {"time": 0.001, "direction": -1}],
                        drag=[{"time": 0.0, "drag": 0.5}, {"time": 0.001, "drag": 1.0}],
                    )
                ],
                end=0.002,
                x=(3.981069147e-5, 1.0e-4),
            )
        )
        raw_unc["model"]["temperature_K"] = 310.15
        spec_unc = parse_spec(raw_unc)
        assert parse_spec(spec_unc.to_dict()).fingerprint == spec_unc.fingerprint
        _, _, p_unc, st_unc, used_unc, diag_unc = rotor_steps(raw_unc, 2)
        assert diag_unc["max_rotor_energy_error_pJ"] <= 1e-18, law_label
        assert diag_unc["max_rotor_turns_error_rad"] <= 1e-10, law_label
        # In interval 0 (dir=+1), positive tau_ext=12 assists (+W_ext); in interval 1 (dir=-1),
        # shaft turns negative while tau_ext=+12 opposes (-W_ext)!
        w_ext_0 = float(st_unc[1].rotor_external_work_pJ[0] - st_unc[0].rotor_external_work_pJ[0])
        w_ext_1 = float(st_unc[2].rotor_external_work_pJ[0] - st_unc[1].rotor_external_work_pJ[0])
        assert w_ext_0 > 0.0 and w_ext_1 < 0.0, (law_label, w_ext_0, w_ext_1)
        w_p = float(st_unc[-1].rotor_population_energy_pJ[0])
        w_x = float(st_unc[-1].rotor_external_work_pJ[0])
        q_d = float(st_unc[-1].rotor_dissipated_energy_pJ[0])
        assert abs(w_p + w_x - q_d) / q_d <= 1e-12, law_label
        # Verify Hz drag conversion on control_values: 0.5 Hz -> 0.5/(2pi), 1.0 Hz -> 1.0/(2pi).
        assert float(used_unc[0].rotor_drag_gamma[0]) == pytest.approx(0.5 / (2.0 * math.pi), rel=1e-15)
        assert float(used_unc[1].rotor_drag_gamma[0]) == pytest.approx(1.0 / (2.0 * math.pi), rel=1e-15)
        # Verify exact tau_motor_ext = -tau_phys_ext under direction = -1: physical torque * omega
        # matches motor work rate and negative external work equals tau_phys_ext * omega_phys.
        e_unc1 = transporter._evaluate(st_unc[1], np.array([-0.109916930, 0.0]), used_unc[1], p_unc, xp=np)
        rv_unc1 = transporter._rotor_values(e_unc1, used_unc[1], p_unc, xp=np)
        assert float(rv_unc1.omega[0]) < 0.0
        assert float(rv_unc1.external_work[0]) == pytest.approx(
            rotor_law.PJ_PER_PN_NM * 12.0 * float(rv_unc1.omega[0]), rel=1e-14
        )
        assert float(rv_unc1.population_work[0]) == pytest.approx(
            rotor_law.PJ_PER_PN_NM * float(rv_unc1.torque[0]) * float(rv_unc1.omega[0]), rel=1e-12
        )

    # Coupled group mixing turned + free + locked rotors under direction=-1 and per="Hz" resistance
    # schedule: free rotor responds accurately via Schur elimination and closes group rotor_energy.
    r3_hz_a = [[2.0 * math.pi * (0.15 if i == j else -0.01) for j in range(3)] for i in range(3)]
    r3_hz_b = [[2.0 * math.pi * (0.22 if i == j else -0.015) for j in range(3)] for i in range(3)]
    raw_hz = trapezoid_booked(
        rotor_world(
            [serial_pop("m0"), serial_pop("m1")],
            [
                shaft("r0", "m0", (2.0 * math.pi * 0.15, "Hz"), 1),
                shaft("r1", "m1", (2.0 * math.pi * 0.15, "Hz"), 1),
                shaft("r2", None, (2.0 * math.pi * 0.15, "Hz"), 1),
            ],
            [
                dict(
                    rotor_id="r0",
                    direction=[{"time": 0.0, "direction": 1}, {"time": 0.001, "direction": -1}],
                ),
                dict(rotor_id="r1", lock=[{"time": 0.0, "locked": 1}]),
                dict(rotor_id="r2", torque=[{"time": 0.0, "torque_pN_nm": 5.0}]),
            ],
            end=0.002,
            x=(3.981069147e-5, 1.0e-4),
        )
    )
    raw_hz["model"]["temperature_K"] = 310.15
    raw_hz["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
        dict(id="hz_3", rotors=["r0", "r1", "r2"], resistance=dict(per="Hz", matrix=r3_hz_a))
    ]
    raw_hz["experiment"][transporter.ROTOR_COUPLING_SCHEDULE_KEY] = [
        dict(
            coupling_id="hz_3",
            per="Hz",
            resistance=[{"time": 0.0, "matrix": r3_hz_a}, {"time": 0.001, "matrix": r3_hz_b}],
        )
    ]
    spec_hz = parse_spec(raw_hz)
    assert parse_spec(spec_hz.to_dict()).fingerprint == spec_hz.fingerprint
    _, _, _, st_hz, _, diag_hz = rotor_steps(raw_hz, 2)
    assert diag_hz["max_rotor_energy_error_pJ"] <= 1e-18
    assert diag_hz["max_rotor_turns_error_rad"] <= 1e-10
    assert float(st_hz[-1].rotor_angle_rad[1]) == 0.0  # locked r1 stays at 0
    assert float(st_hz[1].rotor_angle_rad[0]) > 0.0
    assert float(st_hz[2].rotor_angle_rad[0]) < float(st_hz[1].rotor_angle_rad[0])

    # Free uncoupled rotor with scheduled scalar drag follows exact closed form omega = tau / gamma(t).
    raw_free = rotor_world(
        [],
        [shaft("r0", None, (1.0, "rad_per_s"), 2)],
        [
            dict(
                rotor_id="r0",
                torque=[{"time": 0.0, "torque_pN_nm": 4.0}],
                drag=[{"time": 0.0, "drag": 1.0}, {"time": 0.001, "drag": 2.0}],
            )
        ],
        end=0.002,
    )
    _, _, _, st_free, _, diag_free = rotor_steps(raw_free, 2)
    assert diag_free["max_rotor_energy_error_pJ"] <= 1e-22
    assert float(st_free[-1].rotor_angle_rad[0]) == pytest.approx(4.0 * 0.001 + 2.0 * 0.001, rel=1e-14)

    # 4. Fail-closed parse, definition, and control_domain refusals.
    def plant_unc(rc=None, *, backend=None, projective=False):
        r = copy.deepcopy(raw_unc)
        if rc is not None:
            r["experiment"][transporter.ROTOR_SCHEDULE_KEY] = rc
        if backend is not None:
            r["execution"]["backend"] = backend
        if projective:
            r["execution"]["projective"] = {
                "method": "cells.execution.projective_forward_euler@1",
                "burst_steps": 2,
                "jump": {"rule": "fixed", "steps": 2, "min_steps": 1},
            }
        return r

    def plant_coup(rcc=None, rc=None, *, drop_couplings=False, backend=None, projective=False):
        r = copy.deepcopy(raw_rev)
        if drop_couplings:
            r["model"][transporter.MODEL_KEY].pop(transporter.ROTOR_COUPLINGS_KEY, None)
        if rcc is not None:
            r["experiment"][transporter.ROTOR_COUPLING_SCHEDULE_KEY] = rcc
        if rc is not None:
            r["experiment"][transporter.ROTOR_SCHEDULE_KEY] = rc
        if backend is not None:
            r["execution"]["backend"] = backend
        if projective:
            r["execution"]["projective"] = {
                "method": "cells.execution.projective_forward_euler@1",
                "burst_steps": 2,
                "jump": {"rule": "fixed", "steps": 2, "min_steps": 1},
            }
        return r

    asym_rev = [row[:] for row in r_nom]
    asym_rev[0][1] += 1e-3
    non_spd_rev = [[r_diag if i == j else -0.1 for j in range(5)] for i in range(5)]
    bad_bool_mat = [row[:] for row in r_nom]
    bad_bool_mat[0][0] = True
    raw_free_dir = rotor_world(
        [],
        [shaft("r0", None, (1.0, "rad_per_s"), 1)],
        [dict(rotor_id="r0", direction=[{"time": 0.0, "direction": 1}])],
        end=0.004,
    )
    refusals = (
        (plant_unc([dict(rotor_id="r0", direction=[{"time": 0.0, "direction": 0}])]), "integer 1 or -1"),
        (plant_unc([dict(rotor_id="r0", direction=[{"time": 0.0, "direction": 2}])]), "integer 1 or -1"),
        (plant_unc([dict(rotor_id="r0", direction=[{"time": 0.0, "direction": 1.0}])]), "integer 1 or -1"),
        (plant_unc([dict(rotor_id="r0", direction=[{"time": 0.0, "direction": True}])]), "integer 1 or -1"),
        (plant_unc([dict(rotor_id="r0", direction=[{"time": 0.001, "direction": 1}])]), "starts at time 0"),
        (raw_free_dir, "free rotor"),
        (plant_unc([dict(rotor_id="r0", drag=[{"time": 0.0, "drag": 0.0}])]), "positive"),
        (plant_unc([dict(rotor_id="r0", drag=[{"time": 0.0, "drag": -0.5}])]), "positive"),
        (plant_unc([dict(rotor_id="r0", drag=[{"time": 0.0, "drag": math.nan}])]), "finite"),
        (plant_unc([dict(rotor_id="r0", drag=[{"time": 0.0, "drag": math.inf}])]), "finite"),
        (plant_unc([dict(rotor_id="r0", drag=[{"time": 0.0, "drag": True}])]), "finite number"),
        (plant_unc([dict(rotor_id="r0", drag=[{"time": 0.0, "drag": "0.5"}])]), "finite number"),
        (plant_unc([dict(rotor_id="r0", drag=[{"time": 0.0, "drag": 0.5}, {"time": 0.0, "drag": 1.0}])]), "strictly increase"),
        (plant_unc([dict(rotor_id="r0", drag=[{"time": 0.001, "drag": 0.5}])]), "starts at time 0"),
        (plant_unc(backend="gpu"), "cpu backend only"),
        (plant_unc(projective=True), "execution.projective"),
        (plant_coup(rc=[dict(rotor_id="r0", drag=[{"time": 0.0, "drag": r_diag}])]), "rotor_coupling_controls"),
        (plant_coup(drop_couplings=True), "requires declared transporters.rotor_couplings"),
        (plant_coup(rcc=[]), "non-empty list of rotor coupling schedules"),
        (plant_coup(rcc=[dict(coupling_id="missing", resistance=[{"time": 0.0, "matrix": r_nom}])]), "unknown rotor coupling"),
        (plant_coup(rcc=[dict(coupling_id="coupled_5", resistance=[{"time": 0.0, "matrix": r_nom}])] * 2), "scheduled twice"),
        (plant_coup(rcc=[dict(coupling_id="coupled_5", per="Hz", resistance=[{"time": 0.0, "matrix": r_nom}])]), "does not match"),
        (plant_coup(rcc=[dict(coupling_id="coupled_5", resistance=[])]), "non-empty list"),
        (plant_coup(rcc=[dict(coupling_id="coupled_5", resistance=[{"time": 0.0, "matrix": asym_rev}])]), "not symmetric"),
        (plant_coup(rcc=[dict(coupling_id="coupled_5", resistance=[{"time": 0.0, "matrix": non_spd_rev}])]), "not symmetric positive definite"),
        (plant_coup(rcc=[dict(coupling_id="coupled_5", resistance=[{"time": 0.0, "matrix": [[r_diag]]}])]), "5x5"),
        (plant_coup(rcc=[dict(coupling_id="coupled_5", resistance=[{"time": 0.0, "matrix": bad_bool_mat}])]), "finite number"),
        (plant_coup(rcc=[dict(coupling_id="coupled_5", resistance=[{"time": 0.001, "matrix": r_nom}])]), "starts at time 0"),
        (plant_coup(rcc=[dict(coupling_id="coupled_5", resistance=[{"time": 0.0, "matrix": r_nom}, {"time": 0.0, "matrix": r_rev}])]), "strictly increase"),
        (plant_coup(backend="gpu"), "cpu backend only"),
        (plant_coup(projective=True), "execution.projective"),
    )
    for bad_raw, pattern in refusals:
        with pytest.raises(ConfigError, match=pattern):
            parse_spec(bad_raw)

    # control_domain refuses tampered direction, negative drag, and tampered resistance/Cholesky.
    assert bool(transporter.control_domain(c_i1, p_rev, xp=np))
    assert not bool(transporter.control_domain(c_i1._replace(rotor_direction=np.zeros(5)), p_rev, xp=np))
    bad_r = np.array(c_i1.rotor_resistance_matrix_ctrl, copy=True)
    bad_r[0, 1] += 1e-2
    assert not bool(transporter.control_domain(c_i1._replace(rotor_resistance_matrix_ctrl=bad_r), p_rev, xp=np))
    bad_c = np.array(c_i1.rotor_resistance_chol_ctrl, copy=True)
    bad_c[1, 0] = 1e-3  # breaks upper-triangularity
    assert not bool(transporter.control_domain(c_i1._replace(rotor_resistance_chol_ctrl=bad_c), p_rev, xp=np))

    # batch_signature & structure_key separate static vs direction vs resistance vs drag worlds.
    raw_static = copy.deepcopy(raw_rev)
    raw_static["experiment"].pop(transporter.ROTOR_SCHEDULE_KEY)
    raw_static["experiment"].pop(transporter.ROTOR_COUPLING_SCHEDULE_KEY)
    spec_static = parse_spec(raw_static)
    sig_static = surface_pump_v3.structured_batch_signature(spec_static.model)
    sig_rev = surface_pump_v3.structured_batch_signature(spec_rev.model)
    sig_2x = surface_pump_v3.structured_batch_signature(spec_2x.model)
    assert len({sig_static, sig_rev, sig_2x}) == 3
    # Static coupled world keeps exact CoupledRotorEntry (no ScheduledRotorEntry, D148).
    static_entry = transporter.structure_entry(dict(spec_static.model.kinds)[transporter.KIND_ID])
    assert isinstance(static_entry.entry, transporter.CoupledRotorEntry)

    # B1 lifecycle axis check on ScheduledRotorEntry bound kind.
    rev_entry = transporter.structure_entry(dict(spec_rev.model.kinds)[transporter.KIND_ID])
    bound_rev = kind_registry.bound(transporter.TRANSPORTER, rev_entry)
    assert kind_registry.missing_partition_roles(bound_rev) == ()
    for fname in transporter.ROTOR_COUPLED_CONTROL_FIELDS:
        assert transporter.FIELD_AXES[fname] == ("cycle_rotor_partner", transporter.ROTOR_AXIS)
        assert (
            adapter.lifecycle_axis(fname, bound_rev.field_axes[fname], bound_rev.internal_axes)
            == transporter.ROTOR_AXIS
        )
    assert isinstance(
        partition.kind_role_fields(SimpleNamespace(inner=SimpleNamespace(BOUND_KINDS=(bound_rev,)))),
        tuple,
    )

    # 5. Regression checks for non-ascending coupling rotor order (F1), non-model schedule entry
    #    order round-trip (F2), rank-1 singular PSD refusal (F3), cross-group Cholesky refusal
    #    on zero-drag uncoupled sibling (F4), and 0-ulp per="Hz" parity (F5).
    # F1a + F1b: reversed coupling rotor list ["r1", "r0"] with scheduled resistance & sibling drag.
    r_asym_diag_a = [[0.20, -0.02], [-0.02, 0.12]]  # r1=0.20, r0=0.12
    r_asym_diag_b = [[0.28, -0.03], [-0.03, 0.16]]
    raw_f1 = rotor_world(
        [serial_pop("m0"), serial_pop("m1"), serial_pop("m2")],
        [
            shaft("r0", "m0", (0.12, "rad_per_s"), 1, external_source=None),
            shaft("r1", "m1", (0.20, "rad_per_s"), 1, external_source=None),
            shaft("r2", "m2", (0.15, "rad_per_s"), 1, external_source=None),
        ],
        [dict(rotor_id="r2", drag=[{"time": 0.0, "drag": 0.15}, {"time": 0.002, "drag": 0.30}])],
        end=0.004,
        x=(3.981069147e-5, 1.0e-4),
    )
    raw_f1["model"]["temperature_K"] = 310.15
    raw_f1["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
        dict(id="rev_pair", rotors=["r1", "r0"], resistance=dict(per="rad_per_s", matrix=r_asym_diag_a))
    ]
    # F1b: sibling uncoupled drag beside static reversed ["r1", "r0"] coupling.
    spec_f1b = parse_spec(raw_f1)
    c_f1b = control_values(spec_f1b, [0.0, 0.002])
    assert float(c_f1b.rotor_resistance_matrix_ctrl[0, 0, 0]) == pytest.approx(0.12, rel=1e-15)
    assert float(c_f1b.rotor_resistance_matrix_ctrl[0, 1, 1]) == pytest.approx(0.20, rel=1e-15)
    assert np.all(np.tril(c_f1b.rotor_resistance_chol_ctrl[0], k=-1) == 0.0)
    # F1a: scheduled resistance on reversed ["r1", "r0"] coupling.
    raw_f1a = copy.deepcopy(raw_f1)
    raw_f1a["experiment"][transporter.ROTOR_COUPLING_SCHEDULE_KEY] = [
        dict(
            coupling_id="rev_pair",
            resistance=[{"time": 0.0, "matrix": r_asym_diag_a}, {"time": 0.002, "matrix": r_asym_diag_b}],
        )
    ]
    spec_f1a = parse_spec(raw_f1a)
    c_f1a = control_values(spec_f1a, [0.0, 0.002])
    assert float(c_f1a.rotor_resistance_matrix_ctrl[1, 0, 0]) == pytest.approx(0.16, rel=1e-15)
    assert float(c_f1a.rotor_resistance_matrix_ctrl[1, 1, 1]) == pytest.approx(0.28, rel=1e-15)
    assert np.all(np.tril(c_f1a.rotor_resistance_chol_ctrl[1], k=-1) == 0.0)
    _, _, _, _, _, diag_f1a = rotor_steps(raw_f1a, 2)
    assert diag_f1a["max_rotor_energy_error_pJ"] <= 1e-18
    assert diag_f1a["max_rotor_turns_error_rad"] <= 1e-10

    # F2: reversed input entry order in both rotor_controls and rotor_coupling_controls round-trips
    # to exact equality with canonical model declaration order.
    raw_f2 = rotor_world(
        [serial_pop(f"m{i}") for i in range(4)],
        [shaft(f"r{i}", f"m{i}", (0.15, "rad_per_s"), 1, external_source=None) for i in range(4)],
        [
            dict(rotor_id="r3", direction=[{"time": 0.0, "direction": 1}, {"time": 0.002, "direction": -1}]),
            dict(rotor_id="r0", direction=[{"time": 0.0, "direction": -1}, {"time": 0.002, "direction": 1}]),
        ],
        end=0.004,
        x=(3.981069147e-5, 1.0e-4),
    )
    raw_f2["model"]["temperature_K"] = 310.15
    r_g = [[0.15, -0.01], [-0.01, 0.15]]
    r_g2 = [[0.22, -0.02], [-0.02, 0.22]]
    raw_f2["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
        dict(id="g0", rotors=["r0", "r1"], resistance=dict(per="rad_per_s", matrix=r_g)),
        dict(id="g1", rotors=["r2", "r3"], resistance=dict(per="rad_per_s", matrix=r_g)),
    ]
    raw_f2["experiment"][transporter.ROTOR_COUPLING_SCHEDULE_KEY] = [
        dict(coupling_id="g1", resistance=[{"time": 0.0, "matrix": r_g}, {"time": 0.002, "matrix": r_g2}]),
        dict(coupling_id="g0", resistance=[{"time": 0.0, "matrix": r_g}, {"time": 0.002, "matrix": r_g2}]),
    ]
    spec_f2 = parse_spec(raw_f2)
    spec_f2_rt = parse_spec(spec_f2.to_dict())
    assert spec_f2_rt == spec_f2
    assert spec_f2_rt.fingerprint == spec_f2.fingerprint

    # F3: rank-1 singular PSD matrices refused on both turned and free coupled rotors.
    for singular in ([[0.15, 0.15], [0.15, 0.15]], [[0.3, 0.3], [0.3, 0.3]]):
        raw_s_turned = copy.deepcopy(raw_f1a)
        raw_s_turned["experiment"][transporter.ROTOR_COUPLING_SCHEDULE_KEY][0]["resistance"][1]["matrix"] = singular
        with pytest.raises(ConfigError, match="not symmetric positive definite"):
            parse_spec(raw_s_turned)
        raw_s_free = rotor_world(
            [],
            [shaft("r0", None, (0.15, "rad_per_s"), 1), shaft("r1", None, (0.15, "rad_per_s"), 1)],
            [dict(rotor_id="r0", torque=[{"time": 0.0, "torque_pN_nm": 1.0}])],
            end=0.004,
        )
        raw_s_free["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
            dict(id="sing_free", rotors=["r0", "r1"], resistance=dict(per="rad_per_s", matrix=singular))
        ]
        with pytest.raises(ConfigError, match="not symmetric positive definite"):
            parse_spec(raw_s_free)

    # F4: cross-group nonzero chol_t entry on a zero-drag uncoupled turned sibling is refused.
    raw_f4 = rotor_world(
        [serial_pop("m0"), serial_pop("m1"), serial_pop("m2")],
        [
            shaft("r0", "m0", (0.0, "rad_per_s"), 1, external_source=None),
            shaft("r1", "m1", (0.15, "rad_per_s"), 1, external_source=None),
            shaft("r2", "m2", (0.15, "rad_per_s"), 1, external_source=None),
        ],
        [],
        end=0.004,
        x=(3.981069147e-5, 1.0e-4),
    )
    raw_f4["model"]["temperature_K"] = 310.15
    raw_f4["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
        dict(id="g12", rotors=["r1", "r2"], resistance=dict(per="rad_per_s", matrix=r_g))
    ]
    raw_f4["experiment"].pop(transporter.ROTOR_SCHEDULE_KEY, None)
    raw_f4["experiment"][transporter.ROTOR_COUPLING_SCHEDULE_KEY] = [
        dict(coupling_id="g12", resistance=[{"time": 0.0, "matrix": r_g}, {"time": 0.002, "matrix": r_g2}])
    ]
    spec_f4 = parse_spec(raw_f4)
    _, p_f4 = surface_pump_v3.initial_values(spec_f4, structure=surface_pump_v3.structure(spec_f4.model))
    c_f4 = jax.tree.map(lambda a: a[0], control_values(spec_f4, [0.0]))
    assert bool(transporter.control_domain(c_f4, p_f4, xp=np))
    bad_f4_c = np.array(c_f4.rotor_resistance_chol_ctrl, copy=True)
    bad_f4_c[0, 1] = 1e-6  # cross-group entry on zero-drag uncoupled r0
    assert not bool(transporter.control_domain(c_f4._replace(rotor_resistance_chol_ctrl=bad_f4_c), p_f4, xp=np))

    # F5: exact 0-ulp bitwise parity between static per="Hz" resistance and constant scheduled per="Hz".
    r_hz_const = [[0.15, -0.01], [-0.01, 0.15]]
    raw_f5 = rotor_world(
        [serial_pop("m0"), serial_pop("m1")],
        [
            shaft("r0", "m0", (0.15, "Hz"), 1, external_source=None),
            shaft("r1", "m1", (0.15, "Hz"), 1, external_source=None),
        ],
        [],
        end=0.004,
        x=(3.981069147e-5, 1.0e-4),
    )
    raw_f5["model"]["temperature_K"] = 310.15
    raw_f5["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
        dict(id="hz_pair", rotors=["r0", "r1"], resistance=dict(per="Hz", matrix=r_hz_const))
    ]
    raw_f5["experiment"].pop(transporter.ROTOR_SCHEDULE_KEY, None)
    raw_f5["experiment"][transporter.ROTOR_COUPLING_SCHEDULE_KEY] = [
        dict(coupling_id="hz_pair", per="Hz", resistance=[{"time": 0.0, "matrix": r_hz_const}])
    ]
    spec_f5 = parse_spec(raw_f5)
    _, p_f5 = surface_pump_v3.initial_values(spec_f5, structure=surface_pump_v3.structure(spec_f5.model))
    c_f5 = jax.tree.map(lambda a: a[0], control_values(spec_f5, [0.0]))
    np.testing.assert_array_equal(c_f5.rotor_resistance_matrix_ctrl, p_f5.rotor_resistance_matrix)
    np.testing.assert_array_equal(c_f5.rotor_resistance_chol_ctrl, p_f5.rotor_resistance_chol)


# ------------------------------------------------------------------ FR-82: affine counts & bioenergetic cycles


def _bioenergetic_base_world(
    populations,
    *,
    rotors=None,
    temperature_K=310.15,
    dt=1e-4,
    end=8e-4,
    trapezoid=False,
    moieties=None,
    with_closure=False,
    c_cell=None,
    c_out=None,
    mu_RT=None,
):
    """Self-contained single-cell + finite outside compartment world with Frame-B bioenergetic
    species (ATP4-, ADP3-, Pi2-, H+, NADH2-, NAD-, Q, QH2, O2, Sugar, PEP3-, SugarP2-, Pyruvate-).
    Standard chemical potentials mu°/RT at c0 = 1000 mM (1 M) are realistic general bioenergetic
    values chosen strictly via species_registry so every law's x = dG/RT is exact."""
    from tests.unit.test_rapid_binding_world import fr, lumen_general

    raw = lumen_general() if with_closure else tk.held_world()
    m = raw["model"]
    m["temperature_K"] = temperature_K
    m["standard_concentration_mM"] = 1000.0
    for sid in ("ATP", "ADP", "Pi"):
        m["species"] = [e for e in m["species"] if e["id"] != sid]
        for node in (*m["cells"], *m["extracellular"]):
            node["initial_amount_fmol"].pop(sid, None)
        for patch in m["membranes"]:
            patch["permeability_m_per_s"].pop(sid, None)
        raw["execution"]["material_balance_atol_fmol"].pop(sid, None)
    raw["execution"]["dt"] = dt
    raw["execution"]["max_steps"] = max(20, int(round(end / dt)) + 4)
    if "end_time" in raw["experiment"]:
        raw["experiment"]["end_time"] = end
    if "observation_times" in raw["experiment"]:
        raw["experiment"]["observation_times"] = [0.0, end]
    cell_id = m["cells"][0]["id"]
    if with_closure:
        # Energize the cell-lumen membrane (phi_cell = -0.16 V, phi_lumen = 0 V) so PMF ~ +160 mV
        # drives ATP synthesis and the proton rotary motor forward while keeping cells.binding.rapid_binding@1
        # well inside its lag envelope.
        c_plasma = sum(p_m["capacitance_F"] for p_m in m["membranes"] if p_m["inside"] == cell_id and p_m["outside"] != fr.LUMEN)
        c_bound = sum(p_m["capacitance_F"] for p_m in m["membranes"] if p_m["inside"] == cell_id and p_m["outside"] == fr.LUMEN)
        for c_nd in m["cells"]:
            if c_nd["id"] == cell_id:
                dq_c = -(c_plasma + c_bound) * 0.16 / CHARGE_PER_FMOL
                c_nd["fixed_charge_equivalent_fmol"] += dq_c
                if "initial_charge_C" in c_nd:
                    c_nd["initial_charge_C"] += dq_c * CHARGE_PER_FMOL
        for x_nd in m["extracellular"]:
            if x_nd["id"] == fr.LUMEN:
                dq_l = c_bound * 0.16 / CHARGE_PER_FMOL
                x_nd["fixed_charge_equivalent_fmol"] += dq_l
                if "initial_charge_C" in x_nd:
                    x_nd["initial_charge_C"] += dq_l * CHARGE_PER_FMOL
        # Keep proton buffer only at cell_0 and lumen_0 (clean base-form H+ buffering).
        (read,) = m["stage_reads"]
        read["ligand_rows"] = ["H"]
        read["binders"] = {fr.CELL: ["B_c"], fr.LUMEN: ["B_L"]}
        read["k_on_per_mM_s"] = {"B_c": {"H": 1e7}, "B_L": {"H": 1e7}}
        patch_id = "bounding_0"
        out_id = fr.LUMEN
    else:
        patch_id = m["membranes"][0]["id"]
        out_id = m["extracellular"][0]["id"]
    # General Frame-B base-form potentials (mu°/RT at 1 M, 310.15 K) giving realistic drives:
    # - ATP synthesis: g0 = mu(ATP) - mu(ADP) - mu(Pi) - mu(H) = -2.0 (at pH 7: +14.1 RT = +36.4 kJ/mol)
    # - NDH-2: g0 = mu(NAD) + mu(QH2) - mu(NADH) - mu(Q) - mu(H) = -46.0 (at pH 7: -29.9 RT = -77 kJ/mol)
    # - Quinol oxidase (per O2): g0 = 2 mu(Q) - 2 mu(QH2) - mu(O2) = -112.0 (-289 kJ/mol)
    # - PTS: g0 = mu(SugarP) + mu(Pyruvate) - mu(Sugar) - mu(PEP) = -18.0 (-46.4 kJ/mol)
    default_mu = {
        "H": 0.0,
        "ADP": 0.0,
        "Pi": 0.0,
        "ATP": -2.0,
        "NADH": 0.0,
        "NAD": -26.0,
        "Q": 0.0,
        "QH2": -20.0,
        "O2": 152.0,
        "Sugar": 0.0,
        "PEP": 0.0,
        "SugarP": -8.0,
        "Pyruvate": -10.0,
    }
    if mu_RT:
        default_mu.update(mu_RT)
    valences = {
        "H": 1,
        "ADP": -3,
        "Pi": -2,
        "ATP": -4,
        "NADH": -2,
        "NAD": -1,
        "Q": 0,
        "QH2": 0,
        "O2": 0,
        "Sugar": 0,
        "PEP": -3,
        "SugarP": -2,
        "Pyruvate": -1,
    }
    # Physiological-scale concentrations (mM): pH_N = 7.4 (3.98e-5 mM), pH_P = 6.6 (2.51e-4 mM).
    default_cell = {
        "H": 1e-4 * 10 ** (-0.4),
        "ADP": 0.8,
        "Pi": 5.0,
        "ATP": 4.0,
        "NADH": 0.6,
        "NAD": 2.4,
        "Q": 1.2,
        "QH2": 0.8,
        "O2": 0.15,
        "Sugar": 0.1,
        "PEP": 0.5,
        "SugarP": 1.5,
        "Pyruvate": 0.8,
    }
    default_out = {
        "H": 1e-4 * 10 ** (0.4),
        "ADP": 0.1,
        "Pi": 1.0,
        "ATP": 0.1,
        "NADH": 0.1,
        "NAD": 0.1,
        "Q": 0.1,
        "QH2": 0.1,
        "O2": 0.15,
        "Sugar": 5.0,
        "PEP": 0.1,
        "SugarP": 0.1,
        "Pyruvate": 0.1,
    }
    if c_cell:
        default_cell.update(c_cell)
    if c_out:
        default_out.update(c_out)
    present = {e["id"]: e for e in m["species"]}
    cell_id = m["cells"][0]["id"]
    for sid, z in valences.items():
        if sid in present:
            present[sid]["standard_mu_RT"] = default_mu[sid]
            if not with_closure or sid != "H":
                for node in (*m["cells"], *m["extracellular"]):
                    target = default_cell[sid] if node["id"] == cell_id else default_out[sid]
                    old = node["initial_amount_fmol"][sid]
                    new = node["volume_pL"] * target
                    node["initial_amount_fmol"][sid] = new
                    node["fixed_charge_equivalent_fmol"] -= z * (new - old)
        else:
            conc_map = {n["id"]: (default_cell[sid] if n["id"] == cell_id else default_out[sid])
                        for n in (*m["cells"], *m["extracellular"])}
            add_species(raw, sid, z, default_mu[sid], conc_map)
    # Give every existing species (Na, K, Cl, buffers) a standard_mu_RT so registry is uniform.
    for e in m["species"]:
        e.setdefault("standard_mu_RT", 0.0)
    if moieties is not None:
        m["moieties"] = moieties
    if rotors is not None:
        m[transporter.MODEL_KEY] = {
            transporter.POPULATIONS_KEY: [dict(p, host=p.get("host", patch_id)) for p in populations],
            transporter.ROTORS_KEY: [dict(r, host=r.get("host", patch_id)) for r in rotors],
        }
    else:
        m[transporter.MODEL_KEY] = [dict(p, host=p.get("host", patch_id)) for p in populations]
    if trapezoid:
        m["heat_bookings"] = {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING}
        raw["execution"]["solver"] = "cells.solver.imex_ars222_face_electromigration@1"
    return raw, patch_id, cell_id, out_id


def test_affine_counts_resolve_and_refuse_planted_breaches():
    """FR-82: integer Affine(parameter, scale, offset) counts in CycleForm.modes validate,
    serialize through declarations, extract count names, resolve exact integers across forms,
    transporter, and species_registry (moieties & binding closure), and refuse every planted
    breach (non-integer scale/offset, zero scale, non-integer/unknown parameter, non-integer
    runtime value, diagram Affine count, degenerate zero mode, charge-unbalanced Affine count)."""
    from cells.laws.cycles import proton_coupled_atp_synthase_stoichiometric as atp_syn
    from cells.registry import declarations, species_registry

    # 1. Valid integer Affine counts across scales/offsets.
    form = atp_syn.CYCLE
    assert form.errors() == []
    assert kind_registry.law_count_names(atp_syn.LAW) == {"n_H"}
    for n_h in (1, 3, 4, 8):
        counts, _, _ = forms.resolve(form, {"n_H": n_h, "K_ADP_mM": 0.1, "K_Pi_mM": 1.0, "K_ATP_mM": 0.5})
        assert counts.dtype == np.int64
        assert list(counts[0]) == [-1, -1, 1, n_h - 1, -n_h]
    # Negative scale and general scale*p + offset forms also validate and resolve exactly.
    general_affine = CycleForm(
        kinetics="monomial",
        roles=(("A", 1), ("B", 1)),
        rows=(("A", "N"), ("A", "P"), ("B", "N"), ("B", "P")),
        modes=(
            (
                "exchange",
                (
                    forms.Affine("n", 2, -1),
                    forms.Affine("n", -2, 1),
                    forms.Affine("n", -1, 0),
                    forms.Affine("n", 1, 0),
                ),
            ),
        ),
        parameters=(forms.Parameter("n", "1", low=1, high=4, integer=True, positive=True),),
        monomial=forms.MonomialForm((forms.MonomialRate(),), standard_state_mM=1.0),
    )
    assert general_affine.errors() == []
    c_gen, _, _ = forms.resolve(general_affine, {"n": 3})
    assert list(c_gen[0]) == [5, -5, -3, 3]
    # Declarations manifest serializes Affine counts cleanly and format_errors passes.
    doc = declarations.manifest()
    assert declarations.format_errors(doc) == []
    (entry,) = (e for e in doc["pieces"] if e["id"] == atp_syn.DECLARED_ID)
    h_n_change = next(c for c in entry["changes"] if c["role"] == "H@N")
    assert h_n_change == {"mode": "synthesis", "per_cycle": {"offset": -1, "parameter": "n_H", "scale": 1}, "role": "H@N"}

    # 2. Planted form-level breaches in CycleForm.errors().
    bad_counts = (
        forms.Affine("n_H", 1.0, -1),  # float scale
        forms.Affine("n_H", 1, -1.5),  # float offset
        forms.Affine("n_H", True, 0),  # bool scale
        forms.Affine("n_H", 0, 1),  # zero scale
        forms.Affine("K_ADP_mM", 1, 0),  # non-integer parameter
        forms.Affine("missing", 1, 0),  # unknown parameter
    )
    for bad in bad_counts:
        planted = form._replace(modes=(("synthesis", (-1, -1, 1, bad, "-n_H")),))
        found = "; ".join(planted.errors())
        assert "is an integer or an integer parameter's name" in found, (bad, found)
    # Diagram form refuses Affine count.
    diag = tf.pump_form()
    diag_affine = diag._replace(
        parameters=(forms.Parameter("n", "1", low=1, high=4, integer=True, positive=True),),
        modes=(("pump", (forms.Affine("n", -1, 0), 2, -1, 1, 1)),),
    )
    assert any("a diagram's counts are integers" in e for e in diag_affine.errors())
    # Non-integer runtime value refused directly by forms.resolve().
    with pytest.raises(ValueError, match="requires an integer value"):
        forms.resolve(form, {"n_H": 3.5, "K_ADP_mM": 0.1, "K_Pi_mM": 1.0, "K_ATP_mM": 0.5})
    # Direct contract checks on laws.resolve_count and forms.resolve single-dash & integer rules.
    exact_val = law_registry.resolve_count("-n", {"n": 3.0})
    assert exact_val == -3 and type(exact_val) is int
    exact_aff = law_registry.resolve_count(forms.Affine("n", 1, -1), {"n": 3.0})
    assert exact_aff == 2 and type(exact_aff) is int
    for count_expr, params, err_pat in (
        ("-n", {"n": 2.5}, "requires an integer value"),
        ("-n", {"n": True}, "requires an integer value"),
        ("-n", {"n": float("nan")}, "requires an integer value"),
        ("-n", {"n": float("inf")}, "requires an integer value"),
        ("--n", {"n": 3}, "unsupported cycle count"),
        ("-", {"n": 3}, "unsupported cycle count"),
        (forms.Affine("n", 1, -1), {"n": 2.5}, "requires an integer value"),
        (forms.Affine("n", 1, -1), {"n": True}, "requires an integer value"),
        (forms.Affine("n", 1, -1), {"n": float("nan")}, "requires an integer value"),
    ):
        with pytest.raises(ValueError, match=err_pat):
            law_registry.resolve_count(count_expr, params)
    double_dash_form = form._replace(modes=(("synthesis", (-1, -1, 1, 2, "--n_H")),))
    with pytest.raises(ValueError, match="unsupported count"):
        forms.resolve(double_dash_form, {"n_H": 3, "K_ADP_mM": 0.1, "K_Pi_mM": 1.0, "K_ATP_mM": 0.5})

    # 3. Planted charge-unbalanced Affine count refused at parse AND by species_registry closure.
    unbalanced_form = form._replace(
        modes=(("synthesis", (-1, -1, 1, forms.Affine("n_H", 1, 0), "-n_H")),)  # charge +1!
    )
    assert unbalanced_form.errors() == []  # Structural form is valid; charge checked at bind.
    unbalanced_law = dataclasses.replace(
        atp_syn.LAW,
        law_id="seamtest.cycle.unbalanced_affine_atp@1",
        cycle=unbalanced_form,
    )
    pop_unbal = dict(
        id="bad_atp",
        law=unbalanced_law.law_id,
        orientation={"N": "a"},
        capacity_fmol_s=1e-4,
        roles=dict(ADP="ADP", Pi="Pi", ATP="ATP", H="H"),
        parameters=dict(n_H=4, K_ADP_mM=0.05, K_Pi_mM=1.0, K_ATP_mM=0.5),
        held_rows=[],
    )
    raw_unbal, *_ = _bioenergetic_base_world([pop_unbal], with_closure=True)
    with tk.scoped(*tk.CHARGED_KINDS), law_registry.scope(law_registry.BUILTIN.extended(unbalanced_law)):
        with pytest.raises(ConfigError, match="moves charge \\+1: every mode conserves charge"):
            parse_spec(raw_unbal)
        # Also verify species_registry.entity_modes resolves Affine directly and mode_errors catches it.
        pop_ok = dict(pop_unbal, id="ok_atp", law=atp_syn.DECLARED_ID)
        raw_ok, *_ = _bioenergetic_base_world([pop_ok], with_closure=True)
        spec_ok = parse_spec(raw_ok)
        decl_ok = dict(spec_ok.model.kinds)[transporter.KIND_ID]
        resolved = species_registry.entity_modes(transporter.TRANSPORTER, decl_ok)
        assert resolved is not None and len(resolved) == 1
        (_, _, mode_map) = resolved[0]
        h_counts = sorted(cnt for sp, _, cnt in mode_map["synthesis"] if sp == "H")
        assert h_counts == [-4, 3]
        # Verify mode_errors directly rejects the unbalanced affine count rows.
        valence_map = dict(zip(spec_ok.model.species_ids, spec_ok.model.valence, strict=True))
        bad_rows = tuple(
            (sp, nd, 4 if (sp == "H" and cnt == 3) else cnt) for sp, nd, cnt in mode_map["synthesis"]
        )
        assert any("charge per cycle is +1" in err for err in species_registry.mode_errors(valence_map, set(), bad_rows, True))

    # 4. Planted degenerate all-zero resolved mode refused at parse.
    degen_form = CycleForm(
        kinetics="monomial",
        roles=(("X", 0),),
        rows=(("X", "N"), ("X", "P")),
        modes=(("noop", (forms.Affine("n", 1, -2), forms.Affine("n", -1, 2))),),
        parameters=(forms.Parameter("n", "1", low=1, high=4, integer=True, positive=True),),
        monomial=forms.MonomialForm((forms.MonomialRate(),), standard_state_mM=1.0),
    )
    degen_law = law_registry.CycleLaw(
        "seamtest.cycle.degen_affine@1",
        reads=("cells.binding.rapid_binding@1",),
        forms="base",
        material_term="material_term",
        cycle=degen_form,
        host=transporter.KIND_ID,
        provenance="calibrated",
        source="test-only degenerate affine mode",
    )
    pop_degen = dict(
        id="degen",
        law=degen_law.law_id,
        orientation={"N": "a"},
        capacity_fmol_s=1e-4,
        roles=dict(X="Sugar"),
        parameters=dict(n=2),
        held_rows=[],
    )
    raw_degen, *_ = _bioenergetic_base_world([pop_degen])
    with tk.scoped(), law_registry.scope(law_registry.BUILTIN.extended(degen_law)):
        with pytest.raises(ConfigError, match="changes no row at the declared parameters"):
            parse_spec(raw_degen)


def test_four_bioenergetic_cycle_laws_meet_thermodynamics_and_each_plant_misses():
    """FR-82: independent 60-digit Decimal verification of all four new bioenergetic cycle laws:
    1) cells.cycle.proton_coupled_atp_synthase_stoichiometric@1 (n_H = 1, 3, 4, 8),
    2) cells.cycle.nadh_quinone_oxidoreductase_nonpumping@1,
    3) cells.cycle.quinol_oxygen_proton_cycle@1 (n_H = 0, 4, 8; including x < -100 respiratory drive),
    4) cells.cycle.pep_sugar_phosphotransferase@1.
    Checks exact thermodynamic equilibrium (x = 0 -> J = 0), exact local detailed balance
    J+/J- = exp(-x) to < 1e-13, exact charge transfer, voltage/concentration slopes, non-negative
    dissipation, and planted refusals (corrupted S, out-of-range n_H, missing potential, bad valence)."""
    from cells.laws.cycles import (
        nadh_quinone_oxidoreductase_nonpumping as ndh2,
        pep_sugar_phosphotransferase as pts,
        proton_coupled_atp_synthase_stoichiometric as atp_syn,
        quinol_oxygen_proton_cycle as qox,
    )

    T_K = 310.15
    c0_mM = 1000.0
    # Verify metadata on all 4 registered laws.
    for mod, electro, has_stage in (
        (atp_syn, False, True),
        (ndh2, True, False),
        (qox, False, True),
        (pts, True, False),
    ):
        law = law_registry.active().lookup(mod.DECLARED_ID)
        assert law is mod.LAW
        assert law.host == transporter.KIND_ID
        assert law.reads == ("cells.binding.rapid_binding@1",)
        assert law.forms == "base"
        assert law.material_term == "material_term"
        assert (law.stage_term == "stage_term") is has_stage
        assert law.electroneutral is electro
        assert law.provenance == "cited"
        assert law.cycle.kinetics == "monomial"

    def eval_single(pop, v_cell, *, c_cell=None, c_out=None, mu_RT=None, corrupt_log_k=0.0):
        raw, _, _, _ = _bioenergetic_base_world(
            [pop], temperature_K=T_K, c_cell=c_cell, c_out=c_out, mu_RT=mu_RT
        )
        with tk.scoped():
            spec = parse_spec(raw)
            _, st, p, ctrl = start(spec)
            if corrupt_log_k:
                p = p._replace(cycle_mono_log_k=p.cycle_mono_log_k + corrupt_log_k)
            volts = potentials_for(p, cell=v_cell, outside=0.0)
            pr = transporter.probe(st, volts, ctrl, p, xp=np)
            st_cond = float(transporter.stage_term(st, volts, ctrl, p, xp=np)[0])
        return spec, st, p, ctrl, volts, pr, st_cond

    def dec(val):
        return Decimal(str(float(val)))

    # ---- (a) proton_coupled_atp_synthase_stoichiometric@1 across n_H = 1, 3, 4, 8 ----
    k_cap = 2.5e-3
    k_adp, k_pi, k_atp = 0.08, 1.2, 0.6
    for n_h in (1, 3, 4, 8):
        pop = dict(
            id="atp",
            law=atp_syn.DECLARED_ID,
            orientation={"N": "a"},
            capacity_fmol_s=k_cap,
            roles=dict(ADP="ADP", Pi="Pi", ATP="ATP", H="H"),
            parameters=dict(n_H=n_h, K_ADP_mM=k_adp, K_Pi_mM=k_pi, K_ATP_mM=k_atp),
            held_rows=[],
        )
        c_n = dict(ADP=0.9, Pi=4.5, ATP=3.2, H=3.5e-5)
        c_p = dict(H=2.8e-4)
        mu = dict(ADP=0.0, Pi=0.0, ATP=-2.0, H=0.0)
        # Solve exact stall voltage V_eq in 60-digit Decimal so x(V_eq) = 0 identically.
        with localcontext() as ctx:
            ctx.prec = 60
            d_rt = dec(R) * dec(T_K)
            d_f = dec(F)
            d_c0 = dec(c0_mM)
            # Net chemical change: ATP(+1), ADP(-1), Pi(-1), H(-1) -> sum nu = -2, so -(-2)*ln(c0) = +2 ln(c0)
            g0_d = dec(mu["ATP"]) - dec(mu["ADP"]) - dec(mu["Pi"]) - dec(mu["H"]) + Decimal(2) * d_c0.ln()
            ln_q_chem = (
                dec(c_n["ATP"]).ln()
                - dec(c_n["ADP"]).ln()
                - dec(c_n["Pi"]).ln()
                + Decimal(n_h - 1) * dec(c_n["H"]).ln()
                - Decimal(n_h) * dec(c_p["H"]).ln()
            )
            psi_eq = -(g0_d + ln_q_chem) / Decimal(n_h)
            v_eq = float(psi_eq * d_rt / d_f)

        # Test synthesis (more negative V -> x < 0), stall (V_eq -> x = 0), hydrolysis (more positive V -> x > 0).
        for label, v_cell in (("synthesis", v_eq - 0.05), ("stall", v_eq), ("hydrolysis", v_eq + 0.03)):
            spec, st, p, ctrl, volts, pr, st_cond = eval_single(pop, v_cell, c_cell=c_n, c_out=c_p, mu_RT=mu)
            with localcontext() as ctx:
                ctx.prec = 60
                d_rt = dec(R) * dec(T_K)
                d_f = dec(F)
                psi_d = d_f * dec(v_cell) / d_rt
                x_d = g0_d + ln_q_chem + Decimal(n_h) * psi_d
                s_d = (
                    (Decimal(1) + dec(k_adp) / dec(c_n["ADP"])) ** (-1)
                    * (Decimal(1) + dec(k_pi) / dec(c_n["Pi"])) ** (-1)
                    * (Decimal(1) + dec(c_n["ATP"]) / dec(k_atp)) ** (-1)
                    * (
                        Decimal(1)
                        + ((dec(c_n["H"]) / dec(c_p["H"])) * psi_d.exp()) ** (Decimal(n_h) / Decimal(2))
                    )
                    ** (-1)
                )
                jp_d = dec(k_cap) * s_d
                jm_d = jp_d * x_d.exp()
                j_d = jp_d - jm_d
                heat_d = -Decimal("1e-3") * d_rt * j_d * x_d
            assert int(p.cycle_charge_moved[0, 0]) == -n_h
            assert list(p.cycle_nu[0, :, 0]) == [-1.0, -1.0, 1.0, float(n_h - 1), float(-n_h)]
            assert float(pr.modes.x[0, 0]) == pytest.approx(float(x_d), rel=1e-13, abs=1e-13)
            assert float(pr.modes.j_plus[0, 0]) == pytest.approx(float(jp_d), rel=1e-13, abs=0.0)
            assert float(pr.modes.j_minus[0, 0]) == pytest.approx(float(jm_d), rel=1e-13, abs=0.0)
            assert float(pr.modes.j[0, 0]) == pytest.approx(
                float(j_d), rel=1e-13, abs=2e-13 * float(jp_d)
            )
            assert float(pr.modes.j_plus[0, 0]) / float(pr.modes.j_minus[0, 0]) == pytest.approx(
                math.exp(-float(x_d)), rel=1e-13
            )
            assert float(pr.populations.heat_pJ_s[0]) == pytest.approx(float(heat_d), rel=1e-13, abs=1e-24)
            assert float(pr.populations.heat_pJ_s[0]) >= 0.0
            assert float(pr.populations.work_pJ_s[0]) == 0.0
            if label == "synthesis":
                assert float(pr.modes.j[0, 0]) > 0.0
            elif label == "stall":
                assert abs(float(pr.modes.j[0, 0])) <= 1e-14 * float(pr.modes.j_plus[0, 0])
            else:
                assert float(pr.modes.j[0, 0]) < 0.0
            assert st_cond > 0.0
        # Central-difference check on dJ/dpsi and dJ/d ln c at synthesis state (n_H = 4).
        if n_h == 4:
            spec, st, p, ctrl, volts, pr, _ = eval_single(pop, v_eq - 0.04, c_cell=c_n, c_out=c_p, mu_RT=mu)
            dv = 1e-7
            jp_v = float(transporter.probe(st, potentials_for(p, cell=v_eq - 0.04 + dv), ctrl, p, xp=np).modes.j[0, 0])
            jm_v = float(transporter.probe(st, potentials_for(p, cell=v_eq - 0.04 - dv), ctrl, p, xp=np).modes.j[0, 0])
            dj_dpsi_fd = ((jp_v - jm_v) / (2 * dv)) * (R * T_K / F)
            e_ev = transporter._evaluate(st, volts, ctrl, p, xp=np)
            assert float(e_ev.d_j_d_psi[0, 0]) == pytest.approx(dj_dpsi_fd, rel=1e-7)
            # Planted corruption on cycle_mono_log_k misses the 60-digit reference.
            _, _, _, _, _, pr_bad, _ = eval_single(
                pop, v_eq - 0.04, c_cell=c_n, c_out=c_p, mu_RT=mu, corrupt_log_k=0.1
            )
            assert abs(float(pr_bad.modes.j_plus[0, 0]) - float(pr.modes.j_plus[0, 0])) > 0.05 * float(pr.modes.j_plus[0, 0])

    # ---- (b) nadh_quinone_oxidoreductase_nonpumping@1 ----
    k_nadh, k_q = 0.05, 0.2
    pop_ndh = dict(
        id="ndh2",
        law=ndh2.DECLARED_ID,
        orientation={"N": "a"},
        capacity_fmol_s=k_cap,
        roles=dict(NADH="NADH", Q="Q", NAD="NAD", QH2="QH2", H="H"),
        parameters=dict(K_NADH_mM=k_nadh, K_Q_mM=k_q),
        held_rows=[],
    )
    mu_ndh = dict(NADH=0.0, NAD=-10.0, Q=0.0, QH2=-6.0, H=0.0)
    base_n = dict(NADH=0.8, Q=1.1, NAD=1.6, H=4.0e-5)
    # Solve exact equilibrium [QH2]_eq: g0 = mu(NAD)+mu(QH2)-mu(NADH)-mu(Q)-mu(H) + ln(c0).
    with localcontext() as ctx:
        ctx.prec = 60
        d_c0 = dec(c0_mM)
        g0_ndh = dec(mu_ndh["NAD"]) + dec(mu_ndh["QH2"]) - dec(mu_ndh["NADH"]) - dec(mu_ndh["Q"]) - dec(mu_ndh["H"]) + d_c0.ln()
        qh2_eq = float((dec(base_n["NADH"]) * dec(base_n["Q"]) * dec(base_n["H"]) / dec(base_n["NAD"])) * (-g0_ndh).exp())
    for label, qh2_val in (("forward", qh2_eq * 0.2), ("eq", qh2_eq), ("reverse", qh2_eq * 5.0)):
        c_here = dict(base_n, QH2=qh2_val)
        _, st1, p1, ctrl1, v1, pr1, sc1 = eval_single(pop_ndh, -0.16, c_cell=c_here, mu_RT=mu_ndh)
        _, _, _, _, _, pr2, _ = eval_single(pop_ndh, +0.08, c_cell=c_here, mu_RT=mu_ndh)
        # Strictly electroneutral: identical across voltages and zero charge conductance.
        assert float(pr1.modes.j[0, 0]) == float(pr2.modes.j[0, 0])
        assert int(p1.cycle_charge_moved[0, 0]) == 0 and sc1 == 0.0
        assert float(transporter._evaluate(st1, v1, ctrl1, p1, xp=np).d_j_d_psi[0, 0]) == 0.0
        with localcontext() as ctx:
            ctx.prec = 60
            x_d = g0_ndh + (dec(c_here["NAD"]) * dec(qh2_val) / (dec(c_here["NADH"]) * dec(c_here["Q"]) * dec(c_here["H"]))).ln()
            s_d = (Decimal(1) + dec(k_nadh) / dec(c_here["NADH"])) ** (-1) * (Decimal(1) + dec(k_q) / dec(c_here["Q"])) ** (-1)
            jp_d = dec(k_cap) * s_d
            jm_d = jp_d * x_d.exp()
            j_d = jp_d - jm_d
        assert float(pr1.modes.x[0, 0]) == pytest.approx(float(x_d), rel=1e-13, abs=1e-13)
        assert float(pr1.modes.j[0, 0]) == pytest.approx(
            float(j_d), rel=1e-13, abs=2e-13 * float(jp_d)
        )
        assert float(pr1.modes.j_plus[0, 0]) / float(pr1.modes.j_minus[0, 0]) == pytest.approx(math.exp(-float(x_d)), rel=1e-13)
        assert float(pr1.populations.heat_pJ_s[0]) >= 0.0 and float(pr1.populations.work_pJ_s[0]) == 0.0
        if label == "forward":
            assert float(pr1.modes.j[0, 0]) > 0.0
        elif label == "eq":
            assert abs(float(pr1.modes.j[0, 0])) <= 1e-14 * float(pr1.modes.j_plus[0, 0])
        else:
            assert float(pr1.modes.j[0, 0]) < 0.0

    # ---- (c) quinol_oxygen_proton_cycle@1 across n_H = 0, 4, 8 ----
    k_o2_M = 2.0e-5  # 0.02 mM in M
    for n_h in (0, 4, 8):
        pop_qox = dict(
            id="qox",
            law=qox.DECLARED_ID,
            orientation={"N": "a"},
            capacity_fmol_s=k_cap,
            roles=dict(QH2="QH2", O2="O2", Q="Q", H="H"),
            parameters=dict(n_H=n_h, k_O2=k_o2_M),
            held_rows=[],
        )
        # 1) Strongly exergonic respiratory state (x < -100): must be admitted by one-sided monomial domain!
        c_resp = dict(QH2=1.4, Q=0.6, O2=0.10, H=4.0e-5)
        c_resp_p = dict(H=2.5e-4)
        mu_resp = dict(Q=0.0, QH2=-20.0, O2=152.0, H=0.0)  # g0 = 2*0 - 2*(-20) - 152 + ln(1000) = -105.09
        _, st_r, p_r, ctrl_r, v_r, pr_r, sc_r = eval_single(
            pop_qox, -0.15, c_cell=c_resp, c_out=c_resp_p, mu_RT=mu_resp
        )
        assert bool(transporter._evaluate(st_r, v_r, ctrl_r, p_r, xp=np).valid[0])
        assert int(p_r.cycle_charge_moved[0, 0]) == n_h
        if n_h == 0:
            assert float(pr_r.modes.x[0, 0]) < -100.0
            assert sc_r == 0.0
        else:
            assert sc_r > 0.0
        # Verify 60-digit Decimal reference (including O2 saturation in M and affinity share 4).
        with localcontext() as ctx:
            ctx.prec = 60
            d_rt, d_f, d_c0 = dec(R) * dec(T_K), dec(F), dec(c0_mM)
            psi_d = d_f * dec(-0.15) / d_rt
            # Net: Q(+2), QH2(-2), O2(-1) -> sum nu = -1, so g0 = 2 mu(Q) - 2 mu(QH2) - mu(O2) + ln(c0).
            g0_r = Decimal(2) * dec(mu_resp["Q"]) - Decimal(2) * dec(mu_resp["QH2"]) - dec(mu_resp["O2"]) + d_c0.ln()
            x_d = (
                g0_r
                + Decimal(2) * (dec(c_resp["Q"]) / dec(c_resp["QH2"])).ln()
                - dec(c_resp["O2"]).ln()
                + Decimal(n_h) * (dec(c_resp_p["H"]) / dec(c_resp["H"])).ln()
                - Decimal(n_h) * psi_d
            )
            a_o2 = dec(c_resp["O2"]) / Decimal(1000)
            s0_d = (Decimal(1) + dec(k_o2_M) / a_o2) ** (-1) * (
                Decimal(1) + dec(c_resp["Q"]) / dec(c_resp["QH2"])
            ) ** (-2)
            share_denom = sum((Decimal(i) * x_d / Decimal(4)).exp() for i in range(4))
            s_d = s0_d / share_denom
            jp_d = dec(k_cap) * s_d
            j_d = dec(k_cap) * s0_d * (Decimal(1) - (x_d / Decimal(4)).exp())
        assert float(pr_r.modes.x[0, 0]) == pytest.approx(float(x_d), rel=1e-13, abs=1e-13)
        assert float(pr_r.modes.j_plus[0, 0]) == pytest.approx(float(jp_d), rel=1e-13)
        assert float(pr_r.modes.j[0, 0]) == pytest.approx(float(j_d), rel=1e-13)
        # Check O2 saturation scaling: low O2 (0.2*k_O2) vs high O2 (5*k_O2).
        _, _, _, _, _, pr_lo, _ = eval_single(
            pop_qox, -0.15, c_cell=dict(c_resp, O2=0.2 * k_o2_M * 1000.0), c_out=c_resp_p, mu_RT=mu_resp
        )
        _, _, _, _, _, pr_hi, _ = eval_single(
            pop_qox, -0.15, c_cell=dict(c_resp, O2=5.0 * k_o2_M * 1000.0), c_out=c_resp_p, mu_RT=mu_resp
        )
        exact_ratio = (
            ((5.0 / 6.0) / (0.2 / 1.2))
            * (-math.expm1(float(pr_hi.modes.x[0, 0]) / 4.0))
            / (-math.expm1(float(pr_lo.modes.x[0, 0]) / 4.0))
        )
        assert float(pr_hi.modes.j[0, 0]) / float(pr_lo.modes.j[0, 0]) == pytest.approx(
            exact_ratio, rel=1e-13
        )
        # 2) Exact thermodynamic stall (x = 0 -> J = 0) and exact J+/J- = exp(-x) near equilibrium.
        if n_h > 0:
            mu_mild = dict(Q=0.0, QH2=-4.0, O2=28.0, H=0.0)
            with localcontext() as ctx:
                ctx.prec = 60
                d_rt, d_f, d_c0 = dec(R) * dec(T_K), dec(F), dec(c0_mM)
                g0_m = Decimal(2) * dec(mu_mild["Q"]) - Decimal(2) * dec(mu_mild["QH2"]) - dec(mu_mild["O2"]) + d_c0.ln()
                chem_m = (
                    g0_m
                    + Decimal(2) * (dec(c_resp["Q"]) / dec(c_resp["QH2"])).ln()
                    - dec(c_resp["O2"]).ln()
                    + Decimal(n_h) * (dec(c_resp_p["H"]) / dec(c_resp["H"])).ln()
                )
                v_stall = float((chem_m / Decimal(n_h)) * d_rt / d_f)
            _, _, _, _, _, pr_st, _ = eval_single(pop_qox, v_stall, c_cell=c_resp, c_out=c_resp_p, mu_RT=mu_mild)
            assert abs(float(pr_st.modes.x[0, 0])) <= 1e-13
            assert abs(float(pr_st.modes.j[0, 0])) <= 1e-13 * float(pr_st.modes.j_plus[0, 0])
            _, _, _, _, _, pr_rev, _ = eval_single(pop_qox, v_stall - 0.05, c_cell=c_resp, c_out=c_resp_p, mu_RT=mu_mild)
            assert float(pr_rev.modes.x[0, 0]) > 0.0 and float(pr_rev.modes.j[0, 0]) < 0.0
            assert float(pr_rev.modes.j_plus[0, 0]) / float(pr_rev.modes.j_minus[0, 0]) == pytest.approx(
                math.exp(-float(pr_rev.modes.x[0, 0])), rel=1e-13
            )

    # ---- (d) pep_sugar_phosphotransferase@1 ----
    k_sug, k_pep = 0.04, 0.15
    pop_pts = dict(
        id="pts",
        law=pts.DECLARED_ID,
        orientation={"N": "a"},
        capacity_fmol_s=k_cap,
        roles=dict(Sugar="Sugar", PEP="PEP", SugarP="SugarP", Pyruvate="Pyruvate"),
        parameters=dict(K_Sugar_mM=k_sug, K_PEP_mM=k_pep),
        held_rows=[],
    )
    mu_pts = dict(Sugar=0.0, PEP=0.0, SugarP=-2.0, Pyruvate=-3.0)  # g0 = -5.0 (sum nu = 0, c0 cancels)
    c_pts_n = dict(PEP=0.6, Pyruvate=0.9)
    c_pts_p = dict(Sugar=2.0)
    with localcontext() as ctx:
        ctx.prec = 60
        g0_pts = dec(mu_pts["SugarP"]) + dec(mu_pts["Pyruvate"]) - dec(mu_pts["Sugar"]) - dec(mu_pts["PEP"])
        sugarp_eq = float((dec(c_pts_p["Sugar"]) * dec(c_pts_n["PEP"]) / dec(c_pts_n["Pyruvate"])) * (-g0_pts).exp())
    for label, sp_val in (("forward", sugarp_eq * 0.1), ("eq", sugarp_eq), ("reverse", sugarp_eq * 4.0)):
        c_n_h = dict(c_pts_n, SugarP=sp_val)
        _, st1, p1, ctrl1, v1, pr1, sc1 = eval_single(pop_pts, -0.15, c_cell=c_n_h, c_out=c_pts_p, mu_RT=mu_pts)
        _, _, _, _, _, pr2, _ = eval_single(pop_pts, +0.05, c_cell=c_n_h, c_out=c_pts_p, mu_RT=mu_pts)
        assert float(pr1.modes.j[0, 0]) == float(pr2.modes.j[0, 0])
        assert int(p1.cycle_charge_moved[0, 0]) == 0 and sc1 == 0.0
        assert float(transporter._evaluate(st1, v1, ctrl1, p1, xp=np).d_j_d_psi[0, 0]) == 0.0
        with localcontext() as ctx:
            ctx.prec = 60
            x_d = g0_pts + (dec(sp_val) * dec(c_n_h["Pyruvate"]) / (dec(c_pts_p["Sugar"]) * dec(c_n_h["PEP"]))).ln()
            s_d = (Decimal(1) + dec(k_sug) / dec(c_pts_p["Sugar"])) ** (-1) * (
                Decimal(1) + dec(k_pep) / dec(c_n_h["PEP"])
            ) ** (-1)
            jp_d = dec(k_cap) * s_d
            jm_d = jp_d * x_d.exp()
            j_d = jp_d - jm_d
        assert float(pr1.modes.x[0, 0]) == pytest.approx(float(x_d), rel=1e-13, abs=1e-13)
        assert float(pr1.modes.j[0, 0]) == pytest.approx(
            float(j_d), rel=1e-13, abs=2e-13 * float(jp_d)
        )
        assert float(pr1.modes.j_plus[0, 0]) / float(pr1.modes.j_minus[0, 0]) == pytest.approx(math.exp(-float(x_d)), rel=1e-13)
        assert float(pr1.populations.heat_pJ_s[0]) >= 0.0 and float(pr1.populations.work_pJ_s[0]) == 0.0
        if label == "forward":
            assert float(pr1.modes.j[0, 0]) > 0.0
        elif label == "eq":
            assert abs(float(pr1.modes.j[0, 0])) <= 1e-14 * float(pr1.modes.j_plus[0, 0])
        else:
            assert float(pr1.modes.j[0, 0]) < 0.0

    # ---- Planted parameter / valence / potential refusals ----
    bad_pops = (
        (dict(id="a0", law=atp_syn.DECLARED_ID, orientation={"N": "a"}, capacity_fmol_s=1e-4,
              roles=dict(ADP="ADP", Pi="Pi", ATP="ATP", H="H"),
              parameters=dict(n_H=0, K_ADP_mM=0.1, K_Pi_mM=1.0, K_ATP_mM=0.5), held_rows=[]), "at least 1"),
        (dict(id="a9", law=atp_syn.DECLARED_ID, orientation={"N": "a"}, capacity_fmol_s=1e-4,
              roles=dict(ADP="ADP", Pi="Pi", ATP="ATP", H="H"),
              parameters=dict(n_H=9, K_ADP_mM=0.1, K_Pi_mM=1.0, K_ATP_mM=0.5), held_rows=[]), "at most 8"),
        (dict(id="q_neg", law=qox.DECLARED_ID, orientation={"N": "a"}, capacity_fmol_s=1e-4,
              roles=dict(QH2="QH2", O2="O2", Q="Q", H="H"),
              parameters=dict(n_H=-1, k_O2=1e-5), held_rows=[]), "at least 0"),
        (dict(id="q_big", law=qox.DECLARED_ID, orientation={"N": "a"}, capacity_fmol_s=1e-4,
              roles=dict(QH2="QH2", O2="O2", Q="Q", H="H"),
              parameters=dict(n_H=13, k_O2=1e-5), held_rows=[]), "at most 12"),
        (dict(id="bad_z", law=pts.DECLARED_ID, orientation={"N": "a"}, capacity_fmol_s=1e-4,
              roles=dict(Sugar="Sugar", PEP="Pi", SugarP="SugarP", Pyruvate="Pyruvate"),
              parameters=dict(K_Sugar_mM=0.1, K_PEP_mM=0.1), held_rows=[]), "valence -3"),
    )
    for bad_pop, pattern in bad_pops:
        raw_bad, *_ = _bioenergetic_base_world([bad_pop])
        with tk.scoped(), pytest.raises(ConfigError, match=pattern):
            parse_spec(raw_bad)
    # Missing standard_mu_RT on a converted species is refused.
    raw_nomu, *_ = _bioenergetic_base_world([pop_pts])
    for sp in raw_nomu["model"]["species"]:
        if sp["id"] == "PEP":
            sp.pop("standard_mu_RT", None)
    with tk.scoped(), pytest.raises(ConfigError, match="declares no standard potential"):
        parse_spec(raw_nomu)


def test_composed_bioenergetic_world_with_rotor_closes_ledgers_and_converges():
    """FR-82: end-to-end composed multi-cycle world running all 4 new bioenergetic laws +
    cells.cycle.ion_rotary_serial@1 rotor + cells.binding.rapid_binding@1 proton buffer +
    cells.heat.trapezoid_nonnegative@1 under ARS(2,2,2). Verifies carbon, phosphorus, adenine,
    pyridine, quinone, redox-electron, proton, charge, rotor, and free-energy closure with zero
    unexplained external work, planted moiety refusal, and dt vs dt/2 vs dt/4 convergence."""
    from cells.laws.cycles import (
        ion_rotary_serial,
        nadh_quinone_oxidoreductase_nonpumping as ndh2,
        pep_sugar_phosphotransferase as pts,
        proton_coupled_atp_synthase_stoichiometric as atp_syn,
        quinol_oxygen_proton_cycle as qox,
    )

    moieties = [
        {"id": "carbon", "weights": {"Sugar": 6, "SugarP": 6, "PEP": 3, "Pyruvate": 3}},
        {"id": "phosphorus", "weights": {"ATP": 3, "ADP": 2, "Pi": 1, "PEP": 1, "SugarP": 1}},
        {"id": "adenine", "weights": {"ATP": 1, "ADP": 1}},
        {"id": "pyridine", "weights": {"NAD": 1, "NADH": 1}},
        {"id": "quinone", "weights": {"Q": 1, "QH2": 1}},
        {"id": "electrons_redox", "weights": {"NADH": 2, "QH2": 2, "O2": -4}},
    ]
    pops = [
        dict(
            id="atp_syn",
            law=atp_syn.DECLARED_ID,
            orientation={"N": "a"},
            capacity_fmol_s=5e-4,
            roles=dict(ADP="ADP", Pi="Pi", ATP="ATP", H="H"),
            parameters=dict(n_H=4, K_ADP_mM=0.08, K_Pi_mM=1.0, K_ATP_mM=0.5),
            held_rows=[],
            one_way=True,
        ),
        dict(
            id="ndh2",
            law=ndh2.DECLARED_ID,
            orientation={"N": "a"},
            capacity_fmol_s=1e-3,
            roles=dict(NADH="NADH", Q="Q", NAD="NAD", QH2="QH2", H="H"),
            parameters=dict(K_NADH_mM=0.05, K_Q_mM=0.2),
            held_rows=[],
            one_way=True,
        ),
        dict(
            id="qox",
            law=qox.DECLARED_ID,
            orientation={"N": "a"},
            capacity_fmol_s=6e-4,
            roles=dict(QH2="QH2", O2="O2", Q="Q", H="H"),
            parameters=dict(n_H=8, k_O2=2e-5),
            held_rows=[],
            one_way=True,
        ),
        dict(
            id="pts",
            law=pts.DECLARED_ID,
            orientation={"N": "a"},
            capacity_fmol_s=8e-4,
            roles=dict(Sugar="Sugar", PEP="PEP", SugarP="SugarP", Pyruvate="Pyruvate"),
            parameters=dict(K_Sugar_mM=0.05, K_PEP_mM=0.15),
            held_rows=[],
            one_way=True,
        ),
        dict(
            id="motor",
            law=ion_rotary_serial.DECLARED_ID,
            orientation={"N": "a"},
            capacity_fmol_s=2e-4,
            roles=dict(ion="H"),
            parameters=dict(steps_per_turn=26, intermediate_energy_kT=2.0, inhibition_k_mM=1e-2),
            held_rows=[],
            one_way=True,
        ),
    ]
    rotors = [
        dict(
            id="shaft",
            count=100,
            drag=dict(value=0.05, per="rad_per_s"),
            turned_by="motor",
        )
    ]

    # Planted moiety error (corrupting SugarP carbon weight) is refused by species_registry.
    bad_moieties = copy.deepcopy(moieties)
    bad_moieties[0]["weights"]["SugarP"] = 5
    raw_bad_m, *_ = _bioenergetic_base_world(
        pops, rotors=rotors, trapezoid=True, moieties=bad_moieties, with_closure=True
    )
    with tk.scoped(*tk.CHARGED_KINDS), pytest.raises(ConfigError, match="changes moiety carbon"):
        parse_spec(raw_bad_m)

    # Parse once and step at dt, dt/2, and dt/4 to the same physical horizon T = 8e-4 s (D224: fast).
    raw_run, *_ = _bioenergetic_base_world(
        pops,
        rotors=rotors,
        dt=2e-4,
        end=8e-4,
        trapezoid=True,
        moieties=moieties,
        with_closure=True,
    )
    with tk.scoped(*tk.CHARGED_KINDS):
        spec2 = parse_spec(raw_run)
        impl = get_model(spec2.model)
        st0, p2 = impl.initial_values(spec2)
        ctrl = impl.Control(*(v[0] for v in control_values(spec2, [0.0])))

        def step_horizon(dt, n_steps):
            st = st0
            states = [st]
            for _ in range(n_steps):
                st, ok = impl.imex_step(st, dt, ctrl, p2, xp=np)
                assert bool(ok)
                states.append(st)
            return states

        st1 = step_horizon(4e-4, 2)
        st2 = step_horizon(2e-4, 4)
        st4 = step_horizon(1e-4, 8)
        history2 = impl.STATE_TYPE(*(np.stack(v) for v in zip(*st2, strict=True)))
        diag2 = impl.check_values(history2, spec2, steps=np.arange(len(st2)))

    # Zero unexplained external work across all populations and rotor.
    assert np.all(np.asarray(st2[-1].cycle_metabolic_work_pJ) == 0.0)
    assert float(st2[-1].rotor_external_work_pJ[0]) == 0.0
    # All 5 populations turned over and every step booked strictly non-negative heat.
    assert np.all(np.abs(np.asarray(st2[-1].cycle_count[0])) > 0.0)
    assert abs(float(st2[-1].rotor_angle_rad[0])) > 0.0
    for a, b in zip(st2[:-1], st2[1:], strict=True):
        assert np.all(np.asarray(b.cycle_dissipated_energy_pJ - a.cycle_dissipated_energy_pJ) >= 0.0)
        assert float(b.rotor_dissipated_energy_pJ[0] - a.rotor_dissipated_energy_pJ[0]) >= 0.0
    # Verify exact conservation of all 6 declared moieties (total cell + outside inventory).
    ids = list(spec2.model.species_ids)
    tot0 = (
        np.sum(p2.amount_reference + st2[0].amount_increment, axis=1)
        + np.sum(p2.extracellular_amount_reference + st2[0].extracellular_amount_increment, axis=1)
    )
    tot1 = (
        np.sum(p2.amount_reference + st2[-1].amount_increment, axis=1)
        + np.sum(p2.extracellular_amount_reference + st2[-1].extracellular_amount_increment, axis=1)
    )
    for moiety in moieties:
        m0 = sum(w * float(tot0[ids.index(sp)]) for sp, w in moiety["weights"].items())
        m1 = sum(w * float(tot1[ids.index(sp)]) for sp, w in moiety["weights"].items())
        assert abs(m1 - m0) <= 1e-13 * max(1.0, abs(m0)), (moiety["id"], m0, m1)
    # Verify rotor ledger closure and second-order dt -> dt/2 convergence against dt/4 reference.
    assert diag2["max_rotor_energy_error_pJ"] <= 1e-18
    assert diag2["max_rotor_turns_error_rad"] <= 1e-11
    err1 = float(np.max(np.abs(st1[-1].amount_increment - st4[-1].amount_increment)))
    err2 = float(np.max(np.abs(st2[-1].amount_increment - st4[-1].amount_increment)))
    assert err1 > 0.0 and err2 < err1 / 3.0, (err1, err2)
    ang_err1 = abs(float(st1[-1].rotor_angle_rad[0] - st4[-1].rotor_angle_rad[0]))
    ang_err2 = abs(float(st2[-1].rotor_angle_rad[0] - st4[-1].rotor_angle_rad[0]))
    assert ang_err1 > 0.0 and ang_err2 < ang_err1 / 3.0, (ang_err1, ang_err2)


def test_existing_cycle_laws_keep_zero_jaxpr_diff_under_affine_counts():
    """FR-82 / D148: existing fixed-count and bare-parameter-count cycle laws produce identical
    layout fields, arrays, and jaxpr equations, and rewriting a bare signed count as an equivalent
    integer Affine produces 0 jaxpr diff."""
    from cells.laws.cycles import proton_coupled_atp_synthesis_cycle as fixed_atp

    # 1. Fixed-count law (cells.cycle.proton_coupled_atp_synthesis_cycle@1) and bare-parameter-count law
    #    (cells.cycle.electroneutral_symport_reversible_tanh@1) trace cleanly with identical layouts.
    affine_salt_cycle = salt.CYCLE._replace(
        modes=(
            (
                "import",
                (
                    forms.Affine("n_cation", 1, 0),
                    forms.Affine("n_cation", -1, 0),
                    forms.Affine("n_anion", 1, 0),
                    forms.Affine("n_anion", -1, 0),
                ),
            ),
        )
    )
    affine_salt_law = dataclasses.replace(
        salt.LAW,
        law_id="seamtest.cycle.affine_salt_equiv@1",
        cycle=affine_salt_cycle,
    )

    def trace_rates(law_id):
        pop = dict(
            id="s0",
            law=law_id,
            orientation={"N": "a"},
            capacity_fmol_s=1e-3,
            roles=dict(cation="K", anion="M"),
            parameters=dict(n_cation=1, n_anion=1),
            held_rows=[],
        )
        raw, *_ = _bioenergetic_base_world([pop])
        with tk.scoped(), law_registry.scope(law_registry.BUILTIN.extended(affine_salt_law)):
            spec = parse_spec(raw)
            _, st, p, ctrl = start(spec)
            volts = potentials_for(p, cell=-0.07, outside=0.0)
            jaxpr = jax.make_jaxpr(
                lambda s, v, c: transporter.rates(s, v, c, p, xp=jnp)
            )(st, volts, ctrl)
        return p, str(jaxpr.jaxpr)

    p_str, jaxpr_str = trace_rates(salt.DECLARED_ID)
    p_aff, jaxpr_aff = trace_rates(affine_salt_law.law_id)
    assert type(p_str)._fields == type(p_aff)._fields
    for f in type(p_str)._fields:
        np.testing.assert_array_equal(getattr(p_str, f), getattr(p_aff, f))
    assert jaxpr_str == jaxpr_aff

    # 2. Existing fixed-count mitochondrial ATP synthesis law resolves identical counts and
    #    keeps exact fixed-count jaxpr (no extra fields or ops).
    counts_fixed, _, _ = forms.resolve(
        fixed_atp.CYCLE, {"K_MgADP": 347.0e-6, "K_MgATP": 24.0e-6}
    )
    assert list(counts_fixed[0]) == [-1, -1, 1, 2, -3]


# ------------------------------------------------------------------ FR-86: multi-ATP synthase


def _multi_atp_world(
    populations,
    *,
    temperature_K=310.15,
    c0_mM=1000.0,
    dt=1e-4,
    end=8e-4,
    v_cell=-0.18,
    trapezoid=False,
    moieties=None,
    with_closure=False,
    c_cell=None,
    c_out=None,
    mu_RT=None,
):
    """Self-contained single-cell + finite-compartment world for FR-86 multi-ATP synthase tests
    with minimal species (ADP3-, Pi2-, ATP4-, H+, neutral Water) and configurable c0 (1 M or 1 mM)."""
    from tests.unit.test_rapid_binding_world import fr, lumen_general

    raw = lumen_general() if with_closure else tk.held_world()
    m = raw["model"]
    m["temperature_K"] = temperature_K
    m["standard_concentration_mM"] = c0_mM
    for sid in ("ATP", "ADP", "Pi"):
        m["species"] = [e for e in m["species"] if e["id"] != sid]
        for node in (*m["cells"], *m["extracellular"]):
            node["initial_amount_fmol"].pop(sid, None)
        for patch in m["membranes"]:
            patch["permeability_m_per_s"].pop(sid, None)
        raw["execution"]["material_balance_atol_fmol"].pop(sid, None)
    raw["execution"]["dt"] = dt
    raw["execution"]["max_steps"] = max(20, int(round(end / dt)) + 4)
    if "end_time" in raw["experiment"]:
        raw["experiment"]["end_time"] = end
    if "observation_times" in raw["experiment"]:
        raw["experiment"]["observation_times"] = [0.0, end]
    cell_id = m["cells"][0]["id"]
    if with_closure:
        c_plasma = sum(
            p_m["capacitance_F"]
            for p_m in m["membranes"]
            if p_m["inside"] == cell_id and p_m["outside"] != fr.LUMEN
        )
        c_bound = sum(
            p_m["capacitance_F"]
            for p_m in m["membranes"]
            if p_m["inside"] == cell_id and p_m["outside"] == fr.LUMEN
        )
        for c_nd in m["cells"]:
            if c_nd["id"] == cell_id:
                dq_c = (c_plasma + c_bound) * v_cell / CHARGE_PER_FMOL
                c_nd["fixed_charge_equivalent_fmol"] += dq_c
                if "initial_charge_C" in c_nd:
                    c_nd["initial_charge_C"] += dq_c * CHARGE_PER_FMOL
        for x_nd in m["extracellular"]:
            if x_nd["id"] == fr.LUMEN:
                dq_l = -c_bound * v_cell / CHARGE_PER_FMOL
                x_nd["fixed_charge_equivalent_fmol"] += dq_l
                if "initial_charge_C" in x_nd:
                    x_nd["initial_charge_C"] += dq_l * CHARGE_PER_FMOL
        (read,) = m["stage_reads"]
        read["ligand_rows"] = ["H"]
        read["binders"] = {fr.CELL: ["B_c"], fr.LUMEN: ["B_L"]}
        read["k_on_per_mM_s"] = {"B_c": {"H": 1e7}, "B_L": {"H": 1e7}}
        patch_id = "bounding_0"
        out_id = fr.LUMEN
    else:
        patch_id = m["membranes"][0]["id"]
        out_id = m["extracellular"][0]["id"]
    default_mu = {"H": 0.0, "ADP": 0.0, "Pi": 0.0, "ATP": -2.0, "Water": 0.0}
    if mu_RT:
        default_mu.update(mu_RT)
    valences = {"H": 1, "ADP": -3, "Pi": -2, "ATP": -4, "Water": 0}
    default_cell = {
        "H": 1e-4 * 10 ** (-0.4),
        "ADP": 0.8,
        "Pi": 5.0,
        "ATP": 4.0,
        "Water": c0_mM,
    }
    default_out = {
        "H": 1e-4 * 10 ** (0.4),
        "ADP": 0.1,
        "Pi": 1.0,
        "ATP": 0.1,
        "Water": c0_mM,
    }
    if c_cell:
        default_cell.update(c_cell)
    if c_out:
        default_out.update(c_out)
    present = {e["id"]: e for e in m["species"]}
    for sid, z in valences.items():
        if sid in present:
            present[sid]["standard_mu_RT"] = default_mu[sid]
            if not with_closure or sid != "H":
                for node in (*m["cells"], *m["extracellular"]):
                    target = default_cell[sid] if node["id"] == cell_id else default_out[sid]
                    old = node["initial_amount_fmol"][sid]
                    new = node["volume_pL"] * target
                    node["initial_amount_fmol"][sid] = new
                    node["fixed_charge_equivalent_fmol"] -= z * (new - old)
        else:
            conc_map = {
                n["id"]: (default_cell[sid] if n["id"] == cell_id else default_out[sid])
                for n in (*m["cells"], *m["extracellular"])
            }
            add_species(raw, sid, z, default_mu[sid], conc_map)
    for e in m["species"]:
        e.setdefault("standard_mu_RT", 0.0)
    if moieties is not None:
        m["moieties"] = moieties
    m[transporter.MODEL_KEY] = [dict(p, host=p.get("host", patch_id)) for p in populations]
    if trapezoid:
        m["heat_bookings"] = {transporter.KIND_ID: transporter.TRAPEZOID_BOOKING}
        raw["execution"]["solver"] = "cells.solver.imex_ars222_face_electromigration@1"
    return raw, patch_id, cell_id, out_id


def test_linear_counts_and_parameterized_share_contract_and_refusals():
    """FR-86: Linear(terms, offset) multi-parameter integer counts and parameterized MonomialRate.share
    validate, resolve exact ints across forms/laws/kind_registry/transporter/species_registry,
    serialize cleanly through declarations and library_pages._format_count, refuse every planted
    breach (including Rotation refusal), and keep 0-diff jaxpr vs literal share (D148)."""
    import importlib.util
    from pathlib import Path

    from cells.laws.cycles import proton_coupled_multi_atp_synthase as multi_atp
    from cells.registry import declarations, species_registry

    form = multi_atp.CYCLE
    assert form.errors() == []
    # 1. count_parameters vs backward-compatible count_parameter.
    lin = forms.Linear((("n_H", 1), ("n_ATP", -1)))
    lin_off = forms.Linear((("a", 2), ("b", -3)), 1)
    assert forms.count_parameters(3) == () and law_registry.count_parameters(3) == ()
    assert forms.count_parameters("-n_H") == ("n_H",) and law_registry.count_parameters("-n_H") == ("n_H",)
    aff = forms.Affine("n_H", 1, -1)
    assert forms.count_parameters(aff) == ("n_H",) and law_registry.count_parameters(aff) == ("n_H",)
    assert forms.count_parameters(lin) == ("n_H", "n_ATP")
    assert law_registry.count_parameters(lin) == ("n_H", "n_ATP")
    assert forms.count_parameter(3) is None and law_registry.count_parameter(3) is None
    assert forms.count_parameter("-n_H") == "n_H" and law_registry.count_parameter("-n_H") == "n_H"
    assert forms.count_parameter(aff) == "n_H" and law_registry.count_parameter(aff) == "n_H"
    assert kind_registry.law_count_names(multi_atp.LAW) == {"n_H", "n_ATP"}

    # 2. Exact integer resolution of Linear counts with zero and nonzero offsets.
    c_10_3, _, _ = forms.resolve(
        form, {"n_H": 10, "n_ATP": 3, "affinity_share": 6, "K_ADP_mM": 0.1, "K_Pi_mM": 1.0}
    )
    assert c_10_3.dtype == np.int64 and list(c_10_3[0]) == [-3, -3, 3, 7, -10, 3]
    val_off = law_registry.resolve_count(lin_off, {"a": 5.0, "b": 2})
    assert val_off == 5 and type(val_off) is int
    val_zero = law_registry.resolve_count(lin, {"n_H": 3, "n_ATP": 3})
    assert val_zero == 0 and type(val_zero) is int

    # 3. Declarations manifest JSON serialization & library_pages._format_count rendering.
    doc = declarations.manifest()
    assert declarations.format_errors(doc) == []
    (entry,) = (e for e in doc["pieces"] if e["id"] == multi_atp.DECLARED_ID)
    h_n_change = next(c for c in entry["changes"] if c["role"] == "H@N")
    assert h_n_change == {
        "mode": "synthesis",
        "per_cycle": {"offset": 0, "terms": [["n_H", 1], ["n_ATP", -1]]},
        "role": "H@N",
    }
    lp_path = Path(__file__).resolve().parents[2] / "scripts" / "library_pages.py"
    lp_spec = importlib.util.spec_from_file_location("_library_pages_fr86", lp_path)
    lp_mod = importlib.util.module_from_spec(lp_spec)
    lp_spec.loader.exec_module(lp_mod)
    assert lp_mod._format_count(h_n_change["per_cycle"]) == "`n_H - n_ATP`"
    assert lp_mod._format_count({"terms": [["a", 2], ["b", -3]], "offset": 1}) == "`2*a - 3*b + 1`"
    assert lp_mod._format_count({"terms": [["a", -1], ["b", 1]], "offset": -2}) == "`-a + b - 2`"
    assert lp_mod._format_count({"terms": [["a", -2], ["b", 3]], "offset": 0}) == "`-2*a + 3*b`"

    # 4. transporter.role_species & species_registry.entity_modes resolve Linear counts.
    pop_ok = dict(
        id="atp_m",
        law=multi_atp.DECLARED_ID,
        orientation={"N": "a"},
        capacity_fmol_s=1e-4,
        roles=dict(ADP="ADP", Pi="Pi", ATP="ATP", H="H", Water="Water"),
        parameters=dict(n_H=10, n_ATP=3, affinity_share=6, K_ADP_mM=0.08, K_Pi_mM=1.0),
        held_rows=[],
    )
    raw_ok, *_ = _multi_atp_world([pop_ok], with_closure=True)
    with tk.scoped(*tk.CHARGED_KINDS):
        spec_ok = parse_spec(raw_ok)
        decl_ok = dict(spec_ok.model.kinds)[transporter.KIND_ID]
        bindings = transporter.role_species(decl_ok)
        assert dict(bindings[0].parameters) == {"n_ATP": 3, "n_H": 10}
        resolved = species_registry.entity_modes(transporter.TRANSPORTER, decl_ok)
        assert resolved is not None and len(resolved) == 1
        h_counts = sorted(cnt for sp, _, cnt in resolved[0][2]["synthesis"] if sp == "H")
        assert h_counts == [-10, 7]

    # 5. Planted Linear refusals in CycleForm.errors(), diagram, forms.resolve, and laws.resolve_count.
    bad_linears = (
        forms.Linear((), 0),  # empty terms
        forms.Linear([("n_H", 1)], 0),  # non-tuple terms
        forms.Linear((("n_H", 1), ("n_H", -1)), 0),  # duplicate param
        forms.Linear((("missing", 1),), 0),  # unknown param
        forms.Linear((("K_ADP_mM", 1),), 0),  # non-integer param
        forms.Linear((("n_H", 0),), 0),  # zero scale
        forms.Linear((("n_H", 1.0),), 0),  # float scale
        forms.Linear((("n_H", True),), 0),  # bool scale
        forms.Linear((("n_H", 1),), 1.5),  # float offset
        forms.Linear((("n_H", 1),), True),  # bool offset
    )
    for bad in bad_linears:
        planted = form._replace(modes=(("synthesis", ("-n_ATP", "-n_ATP", "n_ATP", bad, "-n_H", "n_ATP")),))
        found = "; ".join(planted.errors())
        assert "is an integer or an integer parameter's name" in found, (bad, found)
    # Diagram refuses Linear count.
    diag = tf.pump_form()
    diag_lin = diag._replace(
        parameters=(
            forms.Parameter("a", "1", low=1, high=4, integer=True, positive=True),
            forms.Parameter("b", "1", low=1, high=4, integer=True, positive=True),
        ),
        modes=(("pump", (forms.Linear((("a", -1), ("b", 1))), 2, -1, 1, 1)),),
    )
    assert any("a diagram's counts are integers" in e for e in diag_lin.errors())
    for bad_vals in (
        {"n_H": 10 / 3, "n_ATP": 3},
        {"n_H": True, "n_ATP": 3},
        {"n_H": float("nan"), "n_ATP": 3},
        {"n_H": float("inf"), "n_ATP": 3},
    ):
        with pytest.raises(ValueError, match="requires an integer value"):
            law_registry.resolve_count(lin, bad_vals)
        with pytest.raises(ValueError, match="requires an integer value"):
            forms.resolve(form, bad_vals | {"affinity_share": 6, "K_ADP_mM": 0.1, "K_Pi_mM": 1.0})
    with pytest.raises(ValueError, match="unsupported cycle count"):
        law_registry.resolve_count(forms.Linear((("n_H", 0),), 0), {"n_H": 10})
    with pytest.raises(ValueError, match="linear count"):
        forms.resolve(
            form._replace(
                modes=(("synthesis", ("-n_ATP", "-n_ATP", "n_ATP", forms.Linear((), 0), "-n_H", "n_ATP")),)
            ),
            {"n_H": 10, "n_ATP": 3, "affinity_share": 6, "K_ADP_mM": 0.1, "K_Pi_mM": 1.0},
        )

    # 6. Parameterized MonomialRate.share validation, resolution, defensive checks, and Rotation refusal.
    resolved_form = forms.resolved(
        form, {"n_H": 10, "n_ATP": 3, "affinity_share": 6, "K_ADP_mM": 0.1, "K_Pi_mM": 1.0}
    )
    assert resolved_form.monomial.rates[0].share == 6 and type(resolved_form.monomial.rates[0].share) is int
    # A form with literal share and no named monomial params returns itself unchanged.
    plain_mono = CycleForm(
        kinetics="monomial",
        roles=(("A", 0),),
        rows=(("A", "N"), ("A", "P")),
        modes=(("m", (-1, 1)),),
        monomial=forms.MonomialForm((forms.MonomialRate(share=3),), standard_state_mM=1.0),
    )
    assert plain_mono.errors() == [] and forms.resolved(plain_mono, {}) is plain_mono

    bad_share_params = (
        ("missing", form.parameters),
        ("K_ADP_mM", form.parameters),  # non-integer
        (
            "m_nonpos",
            (*form.parameters, forms.Parameter("m_nonpos", "1", low=1, high=4, integer=True, positive=False)),
        ),
        (
            "m_nolow",
            (*form.parameters, forms.Parameter("m_nolow", "1", low=None, high=4, integer=True, positive=True)),
        ),
        (
            "m_nohigh",
            (*form.parameters, forms.Parameter("m_nohigh", "1", low=1, high=None, integer=True, positive=True)),
        ),
        (
            "m_low0",
            (*form.parameters, forms.Parameter("m_low0", "1", low=0, high=4, integer=True, positive=True)),
        ),
        (
            "m_hi9",
            (*form.parameters, forms.Parameter("m_hi9", "1", low=1, high=forms.MAX_SHARE + 1, integer=True, positive=True)),
        ),
        (
            "m_flt",
            (*form.parameters, forms.Parameter("m_flt", "1", low=1.0, high=4, integer=True, positive=True)),
        ),
        (
            "m_bool",
            (*form.parameters, forms.Parameter("m_bool", "1", low=True, high=4, integer=True, positive=True)),
        ),
        (0, form.parameters),
        (forms.MAX_SHARE + 1, form.parameters),
        (True, form.parameters),
    )
    for bad_share, params in bad_share_params:
        bad_rate = form.monomial.rates[0]._replace(share=bad_share)
        planted = form._replace(parameters=params, monomial=form.monomial._replace(rates=(bad_rate,)))
        assert any("its share is an integer from 1 to" in e for e in planted.errors()), (bad_share, planted.errors())

    # Rotation refuses named share (even when bounded to [1, 1]).
    rot_named = ion_rotary_step.CYCLE._replace(
        parameters=(
            *ion_rotary_step.CYCLE.parameters,
            forms.Parameter("m_rot", "1", low=1, high=1, integer=True, positive=True),
        ),
        monomial=ion_rotary_step.CYCLE.monomial._replace(
            rates=(ion_rotary_step.CYCLE.monomial.rates[0]._replace(share="m_rot"),)
        ),
    )
    assert any("share 1 and no factors" in e for e in rot_named.errors())

    # Runtime refusal in _resolved_monomial and defensive checks in expand_rate & monomial_tables.
    for bad_val, pat in (
        (True, "requires an integer value"),
        (2.5, "requires an integer value"),
        (float("nan"), "requires an integer value"),
        (0, "must be in"),
        (forms.MAX_SHARE + 1, "must be in"),
    ):
        with pytest.raises(ValueError, match=pat):
            forms.resolved(
                form, {"n_H": 10, "n_ATP": 3, "affinity_share": bad_val, "K_ADP_mM": 0.1, "K_Pi_mM": 1.0}
            )
    with pytest.raises(ValueError, match="resolved integer"):
        forms.expand_rate(form.monomial.rates[0], lambda r: (forms.Monomial(0.0, ((0, 1.0),)),), 0.0)
    with pytest.raises(ValueError, match="resolved integer"):
        forms.monomial_tables([forms.ExpandedRate(0.0, {}, 0.0, (), 0)], 1)
    with pytest.raises(ValueError, match="resolved integer"):
        forms.monomial_tables([forms.ExpandedRate(0.0, {}, 0.0, (), "affinity_share")], 1)

    # 7. D148 0-diff jaxpr: named share resolved to 6 equals literal share=6 in layout & jaxpr.
    lit_cycle = form._replace(
        parameters=tuple(p for p in form.parameters if p.name != "affinity_share"),
        monomial=form.monomial._replace(rates=(form.monomial.rates[0]._replace(share=6),)),
    )
    lit_law = dataclasses.replace(multi_atp.LAW, law_id="seamtest.cycle.multi_atp_lit6@1", cycle=lit_cycle)

    def trace_rates(law_id, params):
        pop = dict(pop_ok, law=law_id, parameters=params)
        raw, *_ = _multi_atp_world([pop])
        with tk.scoped(), law_registry.scope(law_registry.BUILTIN.extended(lit_law)):
            spec = parse_spec(raw)
            _, st, p, ctrl = start(spec)
            volts = potentials_for(p, cell=-0.16, outside=0.0)
            jaxpr = jax.make_jaxpr(lambda s, v, c: transporter.rates(s, v, c, p, xp=jnp))(st, volts, ctrl)
        return p, str(jaxpr.jaxpr)

    p_named, j_named = trace_rates(multi_atp.DECLARED_ID, dict(n_H=10, n_ATP=3, affinity_share=6, K_ADP_mM=0.08, K_Pi_mM=1.0))
    p_lit, j_lit = trace_rates(lit_law.law_id, dict(n_H=10, n_ATP=3, K_ADP_mM=0.08, K_Pi_mM=1.0))
    assert type(p_named)._fields == type(p_lit)._fields
    for f in type(p_named)._fields:
        np.testing.assert_array_equal(getattr(p_named, f), getattr(p_lit, f))
    assert j_named == j_lit


def test_multi_atp_synthase_thermodynamics_invariance_and_plants():
    """FR-86: independent 60-digit Decimal verification of cells.cycle.proton_coupled_multi_atp_synthase@1
    across (10,3,6), (8,3,3), (14,3,6), (3,3,1) [zero H@N], and (4,1,1): 6-row stoichiometry, exact
    charge balance & q = -n_H, exact J = k a S_0 (1 - exp(X/m)) & J+/J- = exp(-X) across varied
    voltage/pH/activities (synthesis, equilibrium X=0 -> J=0, hydrolysis, strong drive X<-100),
    exact 1 M vs 1 mM frame invariance (both fixed physical Water and unit-activity Water c_W=c0),
    central-difference parity of stage_term & material_term across all 6 rows, and planted faults."""
    from cells.laws.cycles import proton_coupled_multi_atp_synthase as multi_atp

    law = law_registry.active().lookup(multi_atp.DECLARED_ID)
    assert law is multi_atp.LAW
    assert law.host == transporter.KIND_ID
    assert law.reads == ("cells.binding.rapid_binding@1",)
    assert law.forms == "base"
    assert law.stage_term == "stage_term"
    assert law.material_term == "material_term"
    assert law.electroneutral is False
    assert law.provenance == "cited"
    assert law.cycle.kinetics == "monomial"

    T_K = 310.15
    k_cap = 3.0e-3
    k_adp, k_pi = 0.08, 1.2

    def dec(val):
        return Decimal(str(float(val)))

    def eval_pop(pop, v_cell, *, c0_mM=1000.0, c_cell=None, c_out=None, mu_RT=None):
        raw, _, _, _ = _multi_atp_world(
            [pop], temperature_K=T_K, c0_mM=c0_mM, c_cell=c_cell, c_out=c_out, mu_RT=mu_RT
        )
        with tk.scoped():
            spec = parse_spec(raw)
            checks = transporter.cycle_checks(spec)
            _, st, p, ctrl = start(spec)
            volts = potentials_for(p, cell=v_cell, outside=0.0)
            pr = transporter.probe(st, volts, ctrl, p, xp=np)
            ev = transporter._evaluate(st, volts, ctrl, p, xp=np)
            st_cond = transporter.stage_term(st, volts, ctrl, p, xp=np)
            mat_rate = transporter.material_term(st, volts, ctrl, p, xp=np)
        return spec, checks, st, p, ctrl, volts, pr, ev, st_cond, mat_rate

    gears = ((10, 3, 6), (8, 3, 3), (14, 3, 6), (3, 3, 1), (4, 1, 1))
    # Vary nucleotide/phosphate/proton concentrations across gears to exercise full activity space.
    state_sets = (
        (dict(ADP=0.9, Pi=4.5, ATP=3.2, H=3.5e-5, Water=1000.0), dict(H=2.8e-4, Water=1000.0)),
        (dict(ADP=0.4, Pi=2.0, ATP=5.0, H=5.0e-5, Water=1000.0), dict(H=4.0e-4, Water=1000.0)),
        (dict(ADP=1.5, Pi=8.0, ATP=2.0, H=2.5e-5, Water=1000.0), dict(H=5.0e-4, Water=1000.0)),
        (dict(ADP=0.6, Pi=3.0, ATP=2.5, H=4.0e-5, Water=1000.0), dict(H=3.0e-4, Water=1000.0)),
        (dict(ADP=1.1, Pi=6.0, ATP=4.0, H=3.0e-5, Water=1000.0), dict(H=2.0e-4, Water=1000.0)),
    )
    mu_1M = dict(ADP=0.0, Pi=0.0, ATP=-2.0, H=0.0, Water=-1.5)

    for (n_h, n_atp, share), (c_n, c_p) in zip(gears, state_sets, strict=True):
        pop = dict(
            id="multi",
            law=multi_atp.DECLARED_ID,
            orientation={"N": "a"},
            capacity_fmol_s=k_cap,
            roles=dict(ADP="ADP", Pi="Pi", ATP="ATP", H="H", Water="Water"),
            parameters=dict(n_H=n_h, n_ATP=n_atp, affinity_share=share, K_ADP_mM=k_adp, K_Pi_mM=k_pi),
            held_rows=[],
        )
        with localcontext() as ctx:
            ctx.prec = 60
            d_rt, d_f, d_c0 = dec(R) * dec(T_K), dec(F), dec(1000.0)
            # sum_s Delta_s = -n_ATP -> -sum_s Delta_s * ln(c0) = +n_ATP * ln(c0).
            g0_d = (
                Decimal(n_atp) * (dec(mu_1M["ATP"]) + dec(mu_1M["Water"]) - dec(mu_1M["ADP"]) - dec(mu_1M["Pi"]) - dec(mu_1M["H"]))
                + Decimal(n_atp) * d_c0.ln()
            )
            ln_q = (
                Decimal(n_atp) * (dec(c_n["ATP"]) * dec(c_p["Water"]) / (dec(c_n["ADP"]) * dec(c_n["Pi"]))).ln()
                + Decimal(n_h - n_atp) * dec(c_n["H"]).ln()
                - Decimal(n_h) * dec(c_p["H"]).ln()
            )
            v_eq = float((-(g0_d + ln_q) / Decimal(n_h)) * d_rt / d_f)

        for label, v_cell in (("synthesis", v_eq - 0.06), ("stall", v_eq), ("hydrolysis", v_eq + 0.04)):
            _, checks, _, p, _, _, pr, ev, st_cond, _ = eval_pop(
                pop, v_cell, c0_mM=1000.0, c_cell=c_n, c_out=c_p, mu_RT=mu_1M
            )
            assert checks[0].charge_sum == 0 and checks[0].charge_moved == -n_h and checks[0].admitted
            assert list(p.cycle_nu[0, :, 0]) == [
                float(-n_atp), float(-n_atp), float(n_atp), float(n_h - n_atp), float(-n_h), float(n_atp)
            ]
            assert int(p.cycle_charge_moved[0, 0]) == -n_h
            assert bool(ev.valid[0])
            with localcontext() as ctx:
                ctx.prec = 60
                d_rt, d_f = dec(R) * dec(T_K), dec(F)
                psi_d = d_f * dec(v_cell) / d_rt
                x_d = g0_d + ln_q + Decimal(n_h) * psi_d
                s0_d = (Decimal(1) + dec(k_adp) / dec(c_n["ADP"])) ** (-1) * (
                    Decimal(1) + dec(k_pi) / dec(c_n["Pi"])
                ) ** (-1)
                denom_d = sum((Decimal(i) * x_d / Decimal(share)).exp() for i in range(share))
                jp_d = dec(k_cap) * s0_d / denom_d
                jm_d = jp_d * x_d.exp()
                j_d = dec(k_cap) * s0_d * (Decimal(1) - (x_d / Decimal(share)).exp())
                heat_d = -Decimal("1e-3") * d_rt * j_d * x_d
            assert float(pr.modes.x[0, 0]) == pytest.approx(float(x_d), rel=1e-13, abs=1e-13)
            assert float(pr.modes.j_plus[0, 0]) == pytest.approx(float(jp_d), rel=1e-13, abs=0.0)
            assert float(pr.modes.j_minus[0, 0]) == pytest.approx(float(jm_d), rel=1e-13, abs=0.0)
            assert float(pr.modes.j[0, 0]) == pytest.approx(float(j_d), rel=1e-13, abs=2e-13 * float(jp_d))
            # Exact rate identity J = k a S_0 (1 - exp(X/m)) and J+/J- = exp(-X) at the evaluated X to < 1e-14 rel.
            x_eval = float(pr.modes.x[0, 0])
            s0_f = (1.0 + k_adp / c_n["ADP"]) ** (-1) * (1.0 + k_pi / c_n["Pi"]) ** (-1)
            j_analytic = k_cap * s0_f * (-math.expm1(x_eval / share))
            assert float(pr.modes.j[0, 0]) == pytest.approx(j_analytic, rel=1e-14, abs=1e-14 * float(jp_d))
            assert float(pr.modes.j_plus[0, 0]) / float(pr.modes.j_minus[0, 0]) == pytest.approx(
                math.exp(-x_eval), rel=1e-14
            )
            assert float(pr.populations.heat_pJ_s[0]) == pytest.approx(float(heat_d), rel=1e-13, abs=1e-24)
            assert float(pr.populations.heat_pJ_s[0]) >= 0.0 and float(pr.populations.work_pJ_s[0]) == 0.0
            assert float(st_cond[0]) > 0.0
            if label == "synthesis":
                assert float(pr.modes.j[0, 0]) > 0.0
            elif label == "stall":
                assert abs(float(pr.modes.j[0, 0])) <= 1e-13 * float(pr.modes.j_plus[0, 0])
            else:
                assert float(pr.modes.j[0, 0]) < 0.0

    # Exact J == 0.0 when x == 0.0 identically (zero voltage, unit activities, zero g0 at c0 = 1 mM).
    pop_10_3_6 = dict(
        id="multi",
        law=multi_atp.DECLARED_ID,
        orientation={"N": "a"},
        capacity_fmol_s=k_cap,
        roles=dict(ADP="ADP", Pi="Pi", ATP="ATP", H="H", Water="Water"),
        parameters=dict(n_H=10, n_ATP=3, affinity_share=6, K_ADP_mM=k_adp, K_Pi_mM=k_pi),
        held_rows=[],
    )
    unit_c = dict(ADP=1.0, Pi=1.0, ATP=1.0, H=1.0, Water=1.0)
    zero_mu = dict(ADP=0.0, Pi=0.0, ATP=0.0, H=0.0, Water=0.0)
    _, _, _, _, _, _, pr_eq0, _, _, _ = eval_pop(
        pop_10_3_6, 0.0, c0_mM=1.0, c_cell=unit_c, c_out=unit_c, mu_RT=zero_mu
    )
    assert float(pr_eq0.modes.x[0, 0]) == 0.0 and float(pr_eq0.modes.j[0, 0]) == 0.0

    # Strongly exergonic drive (X < -100) admitted by one-sided monomial domain.
    c_n0, c_p0 = state_sets[0]
    _, _, _, _, _, _, pr_strong, ev_strong, _, _ = eval_pop(
        pop_10_3_6, -0.45, c0_mM=1000.0, c_cell=c_n0, c_out=c_p0, mu_RT=mu_1M
    )
    assert float(pr_strong.modes.x[0, 0]) < -100.0 and bool(ev_strong.valid[0]) and float(pr_strong.modes.j[0, 0]) > 0.0

    # Exact 1 M vs 1 mM standard-state frame invariance (both unit-activity Water c_W=c0 and fixed physical Water).
    shift = math.log(1.0 / 1000.0)
    mu_1mM_unit_w = {k: (v if k == "Water" else v + shift) for k, v in mu_1M.items()}
    c_n_1mM = dict(c_n0, Water=1.0)
    c_p_1mM = dict(c_p0, Water=1.0)
    _, _, _, _, _, _, pr_1M, _, _, _ = eval_pop(
        pop_10_3_6, -0.22, c0_mM=1000.0, c_cell=c_n0, c_out=c_p0, mu_RT=mu_1M
    )
    _, _, _, _, _, _, pr_1mM_u, _, _, _ = eval_pop(
        pop_10_3_6, -0.22, c0_mM=1.0, c_cell=c_n_1mM, c_out=c_p_1mM, mu_RT=mu_1mM_unit_w
    )
    assert abs(float(pr_1M.modes.x[0, 0]) - float(pr_1mM_u.modes.x[0, 0])) <= 1e-13
    assert abs(float(pr_1M.modes.j[0, 0]) - float(pr_1mM_u.modes.j[0, 0])) / abs(float(pr_1M.modes.j[0, 0])) <= 1e-13
    assert abs(float(pr_1M.modes.j_plus[0, 0]) - float(pr_1mM_u.modes.j_plus[0, 0])) / float(pr_1M.modes.j_plus[0, 0]) <= 1e-13
    # Fixed physical concentrations for all species (every species' mu shifted by ln(1/1000)).
    mu_1mM_all = {k: v + shift for k, v in mu_1M.items()}
    _, _, _, _, _, _, pr_1mM_f, _, _, _ = eval_pop(
        pop_10_3_6, -0.22, c0_mM=1.0, c_cell=c_n0, c_out=c_p0, mu_RT=mu_1mM_all
    )
    assert abs(float(pr_1M.modes.x[0, 0]) - float(pr_1mM_f.modes.x[0, 0])) <= 1e-13
    assert abs(float(pr_1M.modes.j[0, 0]) - float(pr_1mM_f.modes.j[0, 0])) / abs(float(pr_1M.modes.j[0, 0])) <= 1e-13
    # Planted broken frame shift (changing c0 from 1000 to 1 without shifting mu_RT) is caught.
    _, _, _, _, _, _, pr_broken_frame, _, _, _ = eval_pop(
        pop_10_3_6, -0.22, c0_mM=1.0, c_cell=c_n_1mM, c_out=c_p_1mM, mu_RT=mu_1M
    )
    assert abs(float(pr_broken_frame.modes.x[0, 0]) - float(pr_1M.modes.x[0, 0])) > 10.0

    # Central-difference parity of analytical stage_term and material_term across all 6 rows at (10, 3, 6).
    v_fd = -0.17
    spec_fd, _, st_fd, p_fd, ctrl_fd, volts_fd, pr_fd, ev_fd, st_cond_fd, mat_fd = eval_pop(
        pop_10_3_6, v_fd, c0_mM=1000.0, c_cell=c_n0, c_out=c_p0, mu_RT=mu_1M
    )
    dv = 1e-7
    jp_v = float(transporter.probe(st_fd, potentials_for(p_fd, cell=v_fd + dv), ctrl_fd, p_fd, xp=np).modes.j[0, 0])
    jm_v = float(transporter.probe(st_fd, potentials_for(p_fd, cell=v_fd - dv), ctrl_fd, p_fd, xp=np).modes.j[0, 0])
    dj_dv_fd = (jp_v - jm_v) / (2 * dv)
    dj_dpsi_fd = dj_dv_fd * (R * T_K / F)
    assert float(ev_fd.d_j_d_psi[0, 0]) == pytest.approx(dj_dpsi_fd, rel=1e-7)
    # stage_term conductance S = |q| * CHARGE_PER_FMOL * |dJ/dV| on cell_0.
    expected_cond_S = abs(float(p_fd.cycle_charge_moved[0, 0])) * CHARGE_PER_FMOL * abs(dj_dv_fd)
    assert float(st_cond_fd[0]) == pytest.approx(expected_cond_S, rel=1e-7)
    # Central-difference check on dJ / d ln c_k for every one of the 6 rows, plus material_term.
    h_ln = 1e-7
    row_defs = multi_atp.CYCLE.rows
    lam_fd = 0.0
    ids_fd = list(spec_fd.model.species_ids)
    for k_idx, (role, end) in enumerate(row_defs):
        sp_idx = ids_fd.index(role)
        if end == "N":
            n_fmol = float(p_fd.amount_reference[sp_idx, 0])
            inc_p = np.array(st_fd.amount_increment, copy=True)
            inc_m = np.array(st_fd.amount_increment, copy=True)
            inc_p[sp_idx, 0] += n_fmol * math.expm1(h_ln)
            inc_m[sp_idx, 0] += n_fmol * math.expm1(-h_ln)
            st_p = st_fd._replace(amount_increment=inc_p)
            st_m = st_fd._replace(amount_increment=inc_m)
        else:
            n_fmol = float(p_fd.extracellular_amount_reference[sp_idx, 0])
            inc_p = np.array(st_fd.extracellular_amount_increment, copy=True)
            inc_m = np.array(st_fd.extracellular_amount_increment, copy=True)
            inc_p[sp_idx, 0] += n_fmol * math.expm1(h_ln)
            inc_m[sp_idx, 0] += n_fmol * math.expm1(-h_ln)
            st_p = st_fd._replace(extracellular_amount_increment=inc_p)
            st_m = st_fd._replace(extracellular_amount_increment=inc_m)
        jp_c = float(transporter.probe(st_p, volts_fd, ctrl_fd, p_fd, xp=np).modes.j[0, 0])
        jm_c = float(transporter.probe(st_m, volts_fd, ctrl_fd, p_fd, xp=np).modes.j[0, 0])
        dj_dlnc_fd = (jp_c - jm_c) / (2 * h_ln)
        assert float(ev_fd.d_j_d_ln_c[0, k_idx, 0]) == pytest.approx(dj_dlnc_fd, rel=1e-6, abs=1e-12), (role, end)
        if end == "N":
            lam_fd += abs(float(p_fd.cycle_nu[0, k_idx, 0]) * dj_dlnc_fd / n_fmol)
    # Cell-node material_term equals sum over moved rows (all N rows + P rows if non-held bath; here outside is reservoir).
    assert float(mat_fd[0]) == pytest.approx(lam_fd, rel=1e-6)

    # Planted parameter / valence / wrong-gear faults all caught (evaluated near moderate drive where share separates strongly).
    v_mod = -0.14
    pr_mod = eval_pop(pop_10_3_6, v_mod, c0_mM=1000.0, c_cell=c_n0, c_out=c_p0, mu_RT=mu_1M)[6]
    pop_wrong_nh = dict(pop_10_3_6, parameters=dict(pop_10_3_6["parameters"], n_H=9))
    pop_wrong_sh = dict(pop_10_3_6, parameters=dict(pop_10_3_6["parameters"], affinity_share=3))
    pr_wrong_nh = eval_pop(pop_wrong_nh, v_mod, c0_mM=1000.0, c_cell=c_n0, c_out=c_p0, mu_RT=mu_1M)[6]
    pr_wrong_sh = eval_pop(pop_wrong_sh, v_mod, c0_mM=1000.0, c_cell=c_n0, c_out=c_p0, mu_RT=mu_1M)[6]
    assert abs(float(pr_wrong_nh.modes.j[0, 0]) - float(pr_mod.modes.j[0, 0])) > 0.05 * abs(float(pr_mod.modes.j[0, 0]))
    assert abs(float(pr_wrong_sh.modes.j[0, 0]) - float(pr_mod.modes.j[0, 0])) > 0.05 * abs(float(pr_mod.modes.j[0, 0]))

    bad_pops = (
        (dict(pop_10_3_6, parameters=dict(pop_10_3_6["parameters"], n_H=10 / 3)), "is an integer"),
        (dict(pop_10_3_6, parameters=dict(pop_10_3_6["parameters"], n_H=0)), "at least 1"),
        (dict(pop_10_3_6, parameters=dict(pop_10_3_6["parameters"], n_H=25)), "at most 24"),
        (dict(pop_10_3_6, parameters=dict(pop_10_3_6["parameters"], n_ATP=7)), "at most 6"),
        (dict(pop_10_3_6, parameters=dict(pop_10_3_6["parameters"], affinity_share=9)), "at most 8"),
        (dict(pop_10_3_6, roles=dict(pop_10_3_6["roles"], Water="K")), "valence \\+0"),
    )
    for bad_pop, pat in bad_pops:
        raw_bad, *_ = _multi_atp_world([bad_pop])
        with tk.scoped(), pytest.raises(ConfigError, match=pat):
            parse_spec(raw_bad)


def test_multi_atp_synthase_compiled_world_held_and_finite_water_closes_ledgers(tmp_path):
    """FR-86: compiled @3 end-to-end run on cells.cycle.proton_coupled_multi_atp_synthase@1
    at (n_H=10, n_ATP=3, affinity_share=6) with one single compiled program reused across:
      1) finite unheld Water@P — forward synthesis (X < 0) + checkpoint restart,
      2) finite unheld Water@P — reverse hydrolysis (X > 0),
      3) held unit-activity Water@P (c_Water = c0) — forward synthesis,
      4) held unit-activity Water@P (c_Water = c0) — reverse hydrolysis.
    Verifies signed extent, charge, water material supply, heat, zero metabolic work (unheld) vs
    exact -n_ATP * J * mu_Water boundary work (held), FR-50 one-way records, row_checks='device',
    bitwise checkpoint restart, and closure of all material/charge/energy/work ledgers."""
    from cells.laws.cycles import proton_coupled_multi_atp_synthase as multi_atp
    from cells.records.io import load_snapshot, write_snapshot
    from tests.window_row_check_fixtures import windows

    T_K = 310.15
    c0_mM = 1000.0
    mu_water_rt = -5.0
    dt, end = 1e-4, 8e-4
    mu_rt = dict(ADP=0.0, Pi=0.0, ATP=-2.0, H=0.0, Water=mu_water_rt)
    moieties = [
        {"id": "adenine", "weights": {"ATP": 1, "ADP": 1}},
        {"id": "phosphorus", "weights": {"ATP": 3, "ADP": 2, "Pi": 1}},
    ]

    def build_spec(*, held_water, v_cell, with_closure=False):
        pop = dict(
            id="synthase",
            law=multi_atp.DECLARED_ID,
            orientation={"N": "a"},
            capacity_fmol_s=6e-4,
            roles=dict(ADP="ADP", Pi="Pi", ATP="ATP", H="H", Water="Water"),
            parameters=dict(n_H=10, n_ATP=3, affinity_share=6, K_ADP_mM=0.08, K_Pi_mM=1.0),
            held_rows=[["Water", "P"]] if held_water else [],
            one_way=True,
        )
        raw, _, cell_id, out_id = _multi_atp_world(
            [pop],
            temperature_K=T_K,
            c0_mM=c0_mM,
            dt=dt,
            end=end,
            v_cell=v_cell,
            trapezoid=True,
            moieties=moieties,
            with_closure=True,
            c_cell=dict(ADP=0.9, Pi=4.5, ATP=3.0, Water=c0_mM),
            c_out=dict(Water=c0_mM),
            mu_RT=mu_rt,
        )
        if not with_closure:
            # Finite lumen_0 + grounded ecs_0 without compiling rapid_binding Newton loop (D224 speed).
            raw["model"].pop("stage_reads", None)
            zmap = {s["id"]: s["valence"] for s in raw["model"]["species"]}
            raw["model"]["species"] = [s for s in raw["model"]["species"] if s["id"] not in ("B_c", "B_L")]
            for nd in (*raw["model"]["cells"], *raw["model"]["extracellular"]):
                for b in ("B_c", "B_L"):
                    amt = nd["initial_amount_fmol"].pop(b, 0.0)
                    nd["fixed_charge_equivalent_fmol"] += zmap[b] * amt
            for pm in raw["model"]["membranes"]:
                pm["permeability_m_per_s"].pop("B_c", None)
                pm["permeability_m_per_s"].pop("B_L", None)
            raw["execution"]["material_balance_atol_fmol"].pop("B_c", None)
            raw["execution"]["material_balance_atol_fmol"].pop("B_L", None)
        raw["experiment"]["observation_times"] = [0.0, 4 * dt, end]
        spec = parse_spec(raw)
        return spec, cell_id, out_id

    def run_and_check(*, held_water, v_cell, expect_sign, check_restart=False):
        spec, cell_id, out_id = build_spec(held_water=held_water, v_cell=v_cell)
        impl = get_model(spec.model)
        wins = windows(spec, 4, "device")
        assert len(wins) == 2 and any(w.row_checks.decided_by == "device" for w in wins)
        # Collect all observed rows and run full host ledger check too.
        rows = {}
        for w in wins:
            for k_i, t_val in enumerate(np.asarray(w.times)):
                rows[float(t_val)] = type(w.final.state)(*(np.asarray(v)[k_i] for v in w.history))
        times = sorted(rows)
        history = impl.STATE_TYPE(*(np.stack(v) for v in zip(*(rows[t] for t in times), strict=True)))
        steps = np.array([int(round(t / dt)) for t in times])
        diag = impl.check_values(history, spec, steps=steps)
        assert diag["max_energy_balance_relative"] <= 1e-5
        assert diag["max_global_charge_bound_ratio"] <= 1.0
        assert diag["max_metabolic_work_error_pJ"] <= 1e-12
        assert diag["max_balance_error_fmol"] <= 1e-12
        assert diag["max_global_balance_error_fmol"] <= 1e-12

        final = wins[-1].final.state
        extent = float(final.cycle_count[0, 0])
        assert extent * expect_sign > 0.0
        # FR-50 one-way records close to booked extent with small relative gap.
        fwd = float(final.cycle_forward_fmol[0, 0])
        bwd = float(final.cycle_backward_fmol[0, 0])
        gap = float(final.cycle_one_way_gap_relative[0, 0])
        assert fwd >= 0.0 and bwd >= 0.0 and gap < 1e-2
        assert (fwd - bwd) == pytest.approx(extent, rel=1e-12, abs=1e-18)
        assert (fwd > bwd) if expect_sign > 0 else (bwd > fwd)
        # Non-negative kinetic heat.
        assert float(final.cycle_dissipated_energy_pJ[0]) > 0.0

        # Water stoichiometry, supply, and work accounting.
        ids = list(spec.model.species_ids)
        w_idx = ids.index("Water")
        atp_idx, adp_idx, pi_idx, h_idx = (ids.index(s) for s in ("ATP", "ADP", "Pi", "H"))
        out_idx = [n.id for n in spec.model.extracellular].index(out_id)
        assert float(final.amount_increment[atp_idx, 0]) == pytest.approx(3.0 * extent, rel=1e-12)
        assert float(final.amount_increment[adp_idx, 0]) == pytest.approx(-3.0 * extent, rel=1e-12)
        assert float(final.amount_increment[pi_idx, 0]) == pytest.approx(-3.0 * extent, rel=1e-12)
        assert float(final.amount_increment[h_idx, 0]) == pytest.approx(7.0 * extent, rel=1e-12)
        assert float(final.extracellular_amount_increment[h_idx, out_idx]) == pytest.approx(-10.0 * extent, rel=1e-12)
        if held_water:
            assert float(final.extracellular_amount_increment[w_idx, out_idx]) == 0.0
            assert float(final.cycle_supplied_fmol[w_idx, 0]) == pytest.approx(-3.0 * extent, rel=1e-12)
            expected_work = -1e-3 * R * T_K * 3.0 * extent * mu_water_rt
            assert float(final.cycle_metabolic_work_pJ[0]) == pytest.approx(expected_work, rel=1e-12)
            assert abs(float(final.cycle_metabolic_work_pJ[0])) > 0.0
        else:
            assert float(final.extracellular_amount_increment[w_idx, out_idx]) == pytest.approx(3.0 * extent, rel=1e-12)
            assert float(final.cycle_supplied_fmol[w_idx, 0]) == 0.0
            assert float(final.cycle_metabolic_work_pJ[0]) == 0.0

        if check_restart:
            snap_path = write_snapshot(tmp_path / "fr86_half", spec, wins[0].final)
            loaded = load_snapshot(snap_path)
            resumed = windows(spec, 4, "device", loaded.checkpoint)
            assert len(resumed) == 1
            for a_arr, b_arr in zip(final, resumed[-1].final.state, strict=True):
                a_np, b_np = np.asarray(a_arr), np.asarray(b_arr)
                assert a_np.dtype == b_np.dtype and a_np.tobytes() == b_np.tobytes()

    with tk.scoped(*tk.CHARGED_KINDS):
        run_and_check(held_water=False, v_cell=-0.22, expect_sign=+1, check_restart=True)
        run_and_check(held_water=False, v_cell=-0.05, expect_sign=-1)
        run_and_check(held_water=True, v_cell=-0.22, expect_sign=+1)
        run_and_check(held_water=True, v_cell=-0.05, expect_sign=-1)
        # Also verify base-form cells.binding.rapid_binding@1 host step closure cleanly (no extra compile).
        spec_cl, _, _ = build_spec(held_water=True, v_cell=-0.22, with_closure=True)
        impl_cl = get_model(spec_cl.model)
        st_cl, p_cl = impl_cl.initial_values(spec_cl)
        ctrl_cl = impl_cl.Control(*(val[0] for val in control_values(spec_cl, [0.0])))
        st_cl1, ok_cl = impl_cl.imex_step(st_cl, dt, ctrl_cl, p_cl, xp=np)
        assert bool(ok_cl) and float(st_cl1.cycle_count[0, 0]) > 0.0


def test_live_motor_session_host_contract_refusals_export_and_d148(monkeypatch):
    """FR-87 host-only contract, single-source SPD/Cholesky parity, zero-anchored grid & D283
    parity, strong exception guarantee, all named fail-closed refusals, fixed-dt operator guard,
    FR-85 export round-trip, host observe/readouts parity, and D148 static-absence check.
    Host only (zero XLA compilation): ~2 s."""
    import json
    from types import SimpleNamespace

    from cells.definitions import energy_check_spec
    from cells.definitions import pump_composite_spec as cs
    from cells.definitions import surface_pump_v3_spec as v3_spec
    from cells.execution import live_session as ls_mod
    from cells.execution import windows as exec_windows
    from cells.execution.grid import EventGrid
    from cells.execution.live_session import LiveMotorSession
    from cells.execution.windows import WindowPolicy
    from cells.laws.cycles import ion_rotary_serial
    from cells.operators import continuum_field_exchange as cfe

    SERIAL = ion_rotary_serial.DECLARED_ID

    def serial_pop(name="m0", ion="X", c=60, e_kt=3.200827785449053, ki=6.705810166865249e-4,
                   k=3.612854493341793e-5, n_end="a"):
        return dict(
            id=name, host="membrane_0", law=SERIAL, orientation={"N": n_end}, capacity_fmol_s=k,
            roles={"ion": ion},
            parameters={"steps_per_turn": c, "intermediate_energy_kT": e_kt, "inhibition_k_mM": ki},
            held_rows=[], one_way=True,
        )

    # 1. Single-source SPD / Cholesky bitwise parity across rad_per_s and Hz,
    #    non-monotonic coupling rotor indices ["r2", "r0"] with uncoupled "r1" in between.
    spec_mix_last = None
    for per in ("rad_per_s", "Hz"):
        d0, d1, off = 0.16, 0.22, -0.015
        r_blk0 = [[d0, off], [off, d0]]
        r_blk1 = [[1.25 * d0, 0.8 * off], [0.8 * off, 1.15 * d0]]
        raw_mix = trapezoid_booked(
            rotor_world(
                [serial_pop("m0"), serial_pop("m1"), serial_pop("m2")],
                [
                    shaft("r0", "m0", (d0, per), 1, external_source=None),
                    shaft("r1", "m1", (d1, per), 1, external_source="load_1"),
                    shaft("r2", "m2", (d0, per), 1, external_source=None),
                ],
                [
                    dict(rotor_id="r1", drag=[{"time": 0.0, "drag": d1}, {"time": 0.002, "drag": 1.5 * d1}]),
                ],
                end=0.004,
                x=(3.981069147e-5, 1.0e-4),
            )
        )
        raw_mix["model"]["temperature_K"] = 310.15
        raw_mix["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
            dict(id="c_nonmono", rotors=["r2", "r0"], resistance=dict(per=per, matrix=r_blk0))
        ]
        raw_mix["experiment"][transporter.ROTOR_COUPLING_SCHEDULE_KEY] = [
            dict(
                coupling_id="c_nonmono",
                per=per,
                resistance=[{"time": 0.0, "matrix": r_blk0}, {"time": 0.002, "matrix": r_blk1}],
            )
        ]
        spec_mix_last = parse_spec(raw_mix)
        decl_mix = dict(spec_mix_last.model.kinds)[transporter.KIND_ID]
        cv_mix = transporter.control_values(spec_mix_last, decl_mix, [0.0, 0.002])
        for row_idx, (d_val, blk) in enumerate(((d1, r_blk0), (1.5 * d1, r_blk1))):
            _, sym_decl, _ = transporter.validate_live_spd_matrix(blk, 2, per, "parity")
            r_step, c_step = transporter.assemble_coupled_resistance_step(
                decl_mix, drag_by_id={"r1": d_val}, resistance_by_id={"c_nonmono": sym_decl}
            )
            assert r_step.tobytes() == cv_mix["rotor_resistance_matrix_ctrl"][row_idx].tobytes()
            assert c_step.tobytes() == cv_mix["rotor_resistance_chol_ctrl"][row_idx].tobytes()

    # Shared compact specs: coupled-only (2 shafts), coupled+uncoupled (2+1 shafts),
    # uncoupled 1-shaft (ion_rotary_step@1), and free-rotor-only.
    r_diag, r_off = 0.151965111605, -0.005838638395
    r_nom2 = [[r_diag, r_off], [r_off, r_diag]]
    r_alt2 = [[1.15 * r_diag, 0.9 * r_off], [0.9 * r_off, 1.05 * r_diag]]

    def coupled_raw(*, end=0.010, with_uncoupled=False):
        pops = [serial_pop(f"m{i}") for i in range(2 + int(with_uncoupled))]
        rots = [shaft(f"r{i}", f"m{i}", (r_diag, "rad_per_s"), 1, external_source=None) for i in range(2)]
        if with_uncoupled:
            rots.append(shaft("r2", "m2", (0.20, "Hz"), 1, external_source="load_2"))
        raw = trapezoid_booked(
            rotor_world(pops, rots, [], end=end, x=(3.981069147e-5, 1.0e-4))
        )
        raw["model"]["temperature_K"] = 310.15
        raw["execution"]["dt"] = 1e-3
        raw["execution"]["max_steps"] = 64
        raw["execution"]["jit"] = False
        raw["experiment"].pop(transporter.ROTOR_SCHEDULE_KEY, None)
        raw["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
            dict(id="g0", rotors=["r0", "r1"], resistance=dict(per="rad_per_s", matrix=r_nom2))
        ]
        return raw

    # 2. Capability normalization & unavailable capability refusals.
    spec_coup_only = parse_spec(coupled_raw(end=0.004))
    assert not dict(spec_coup_only.model.kinds)[transporter.KIND_ID].scheduled_direction
    sess_auto = LiveMotorSession(spec_coup_only)
    assert dict(sess_auto.capabilities) == {
        "direction": True,
        "resistance": True,
        "drag": False,
        "torque": False,
        "locked": True,
        "ports": False,
    }
    assert not dict(spec_coup_only.model.kinds)[transporter.KIND_ID].scheduled_direction
    with pytest.raises(ConfigError, match="live_session_capability_unavailable"):
        LiveMotorSession(spec_coup_only, live_drag=True)

    raw_step1 = rotor_world(
        [rotary("m0", ion="X", k=1e-6)],
        [shaft("r0", "m0", (0.05, "Hz"), 1, external_source="ext")],
        [],
        end=0.004,
    )
    raw_step1["execution"]["jit"] = False
    raw_step1["experiment"].pop(transporter.ROTOR_SCHEDULE_KEY, None)
    spec_step1 = parse_spec(raw_step1)
    sess_u = LiveMotorSession(spec_step1)
    assert sess_u.capabilities["direction"] and sess_u.capabilities["drag"] and not sess_u.capabilities["resistance"]
    with pytest.raises(ConfigError, match="live_session_capability_unavailable"):
        LiveMotorSession(spec_step1, live_resistance=True)

    raw_free = rotor_world(
        [], [shaft("f0", None, (0.05, "rad_per_s"), 1, external_source="ext")], [], end=0.004
    )
    raw_free["execution"]["jit"] = False
    raw_free["experiment"].pop(transporter.ROTOR_SCHEDULE_KEY, None)
    spec_free = parse_spec(raw_free)
    sess_f = LiveMotorSession(spec_free)
    assert not sess_f.capabilities["direction"] and sess_f.capabilities["drag"]
    with pytest.raises(ConfigError, match="live_session_capability_unavailable"):
        LiveMotorSession(spec_free, live_direction=True)
    with pytest.raises(ConfigError, match="live_session_capability_not_enabled"):
        sess_f.set_rotor_controls(directions={"f0": -1})

    # 3. Coupled + uncoupled session: zero-anchored segment grid & D283 parity, atomic control
    #    refusals, host observe/readouts, FR-85 export & round-trip, and close().
    raw_m = coupled_raw(end=0.010, with_uncoupled=True)
    raw_m["experiment"]["transporter_controls"] = [
        dict(transporter_id="m0", schedule=[{"time": 0.0, "availability": 1.0}, {"time": 0.003, "availability": 0.9}]),
        dict(transporter_id="m1", schedule=[{"time": 0.0, "availability": 1.0}]),
        dict(transporter_id="m2", schedule=[{"time": 0.0, "availability": 1.0}]),
    ]
    spec_m = parse_spec(raw_m)
    sess_m = LiveMotorSession(spec_m)
    saved_ckpt0 = sess_m._checkpoint

    # Strong exception guarantee + exhaustive set_rotor_controls refusals at t = 0.
    before_ctrl = sess_m.current_controls
    before_hist = sess_m.control_history
    before_ov = {k: v.tobytes() for k, v in sess_m._rotor_overlay.items()}

    non_spd_neg = [[-0.1, 0.0], [0.0, -0.1]]
    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_m.set_rotor_controls(directions={"r0": -1}, coupling_resistance=non_spd_neg)
    assert sess_m.current_controls == before_ctrl
    assert sess_m.control_history == before_hist
    assert {k: v.tobytes() for k, v in sess_m._rotor_overlay.items()} == before_ov

    with pytest.raises(ConfigError, match="live_session_empty_control_update"):
        sess_m.set_rotor_controls()
    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_m.set_rotor_controls(directions={"r0": -1}, coupling_per="rad_per_s")

    bad_mats = (
        non_spd_neg,
        [[r_diag, r_diag], [r_diag, r_diag]],
        [[r_diag, 0.01], [-0.01, r_diag]],
        np.eye(3),
        np.ones(2),
        np.ones((1, 2, 2)),
        [[float("nan"), 0.0], [0.0, r_diag]],
        [[float("inf"), 0.0], [0.0, r_diag]],
        np.eye(2, dtype=bool),
        np.eye(2, dtype=np.complex128),
        "not_a_matrix",
    )
    for bad_m in bad_mats:
        with pytest.raises(ConfigError, match="live_session_invalid_control"):
            sess_m.set_rotor_controls(coupling_resistance=bad_m)
    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_m.set_rotor_controls(coupling_resistance={"unknown_g": r_alt2})
    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_m.set_rotor_controls(coupling_resistance=r_alt2, coupling_per="Hz")

    for bad_d in (0, 2, 1.0, -1.0, True, False, None, "1"):
        with pytest.raises(ConfigError, match="live_session_invalid_control"):
            sess_m.set_rotor_controls(directions={"r0": bad_d})
    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_m.set_rotor_controls(directions={"no_such": -1})
    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_m.set_rotor_controls(directions=np.array([1.0, 1.0, 1.0]))
    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_m.set_rotor_controls(directions=[1, 1])

    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_m.set_rotor_controls(drag={"r0": 0.2})
    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_m.set_rotor_controls(drag=[0.2, 0.2, 0.2])
    for bad_drag in (0.0, -0.1, float("nan"), float("inf"), True):
        with pytest.raises(ConfigError, match="live_session_invalid_control"):
            sess_m.set_rotor_controls(drag={"r2": bad_drag})

    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_m.set_rotor_controls(torque={"r0": 1.0})
    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_m.set_rotor_controls(torque=[0.0, 0.0, 1.0])
    for bad_t in (float("nan"), float("inf"), True):
        with pytest.raises(ConfigError, match="live_session_invalid_control"):
            sess_m.set_rotor_controls(torque={"r2": bad_t})
    for bad_l in (True, False, 2, -1, 0.5, "1"):
        with pytest.raises(ConfigError, match="live_session_invalid_control"):
            sess_m.set_rotor_controls(locked={"r0": bad_l})
    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_m.set_rotor_controls(locked=np.array([0.0, 0.0, 0.0]))

    sess_dis = LiveMotorSession(
        sess_m.spec, live_direction=False, live_resistance=False, live_drag=False
    )
    with pytest.raises(ConfigError, match="live_session_capability_not_enabled"):
        sess_dis.set_rotor_controls(directions={"r0": -1})
    with pytest.raises(ConfigError, match="live_session_capability_not_enabled"):
        sess_dis.set_rotor_controls(coupling_resistance=r_alt2)
    with pytest.raises(ConfigError, match="live_session_capability_not_enabled"):
        sess_dis.set_rotor_controls(drag={"r2": 0.3})

    for bad_time in (0.0, -1e-3, 2 * math.ulp(0.0), 0.020, float("nan"), float("inf"), True):
        with pytest.raises(ConfigError, match="live_session_invalid_time"):
            sess_m._segment_times(bad_time)
    with pytest.raises(ConfigError, match="live_session_invalid_time"):
        sess_m.advance_by(0.0)
    with pytest.raises(ConfigError, match="live_session_invalid_time"):
        sess_m.advance_by(-1e-3)
    with pytest.raises(ConfigError, match="live_session_near_miss_time"):
        sess_m._segment_times(0.004 + 5e-10)
    with pytest.raises(ConfigError, match="live_session_near_miss_time"):
        sess_m._segment_times(5e-10)
    sess_m._checkpoint = dataclasses.replace(sess_m._checkpoint, step_index=62)
    with pytest.raises(ConfigError, match="live_session_max_steps_exceeded"):
        sess_m._segment_times(0.005)
    sess_m._checkpoint = saved_ckpt0

    # Zero-anchored segment grid, D283 snap, host observe/readouts, and FR-85 export parity.
    obs_before = sess_m.observe()
    rd_before = sess_m.readouts()
    assert bool(rd_before.valid) and sess_m.compile_count == 0

    snap_mark = 0.008 + 2 * math.ulp(0.008)
    marks = [0.00437, 0.00472, 0.006, snap_mark, 0.010]
    concat = [0.0]
    all_snaps = []
    obs_after = None
    for m_t in marks:
        t_app, seg_t, seg_s, snaps = sess_m._segment_times(m_t)
        assert seg_t[0] == sess_m.time and seg_t[-1] == t_app and len(seg_s) == len(seg_t) - 1
        concat.extend(float(v) for v in seg_t[1:])
        all_snaps.extend(snaps)
        sess_m._checkpoint = dataclasses.replace(
            sess_m._checkpoint, time=t_app, step_index=sess_m.step_index + len(seg_s)
        )
        if m_t == 0.00437:
            snap_new = sess_m.set_rotor_controls(
                directions={"r0": -1},
                coupling_resistance={"g0": r_alt2},
                drag={"r2": 0.35},
                torque={"r2": 2.5},
                locked={"r1": 1},
            )
            assert snap_new.directions["r0"] == -1 and snap_new.drag["r2"] == 0.35 and snap_new.locked["r1"] == 1
            obs_after = sess_m.observe()
            assert bool(sess_m.readouts().valid)
        elif m_t == 0.00472:
            sess_m.set_rotor_controls(directions={"r0": 1}, locked={"r1": 0})
    assert all_snaps == [(snap_mark, 8 * 1e-3)]
    assert obs_after is not None
    assert float(obs_before.rotor_speed_rad_s[0, 0]) > 0.0 and float(obs_after.rotor_speed_rad_s[0, 0]) < 0.0
    assert float(obs_before.rotor_population_torque_pN_nm[0, 0]) > 0.0
    assert float(obs_after.rotor_population_torque_pN_nm[0, 0]) < 0.0
    assert float(obs_after.rotor_speed_rad_s[0, 1]) == 0.0  # locked r1

    exported = sess_m.export_fr85_controls()
    json.dumps(exported)
    r2_exp = next(e for e in exported[transporter.ROTOR_SCHEDULE_KEY] if e["rotor_id"] == "r2")
    assert r2_exp["drag"][-1] == {"time": 0.00437, "drag": 0.35}
    replay = sess_m.export_replay_spec(end_time=0.010, exact_grid=True)
    grid_ref = EventGrid(replay)
    expected_times = np.fromiter(grid_ref, dtype=np.float64, count=len(grid_ref))
    assert np.asarray(concat, dtype=np.float64).tobytes() == expected_times.tobytes()

    sess_m.close()
    assert sess_m.closed
    for closed_call in (
        lambda: sess_m.set_rotor_controls(directions={"r0": 1}),
        lambda: sess_m.advance_to(0.002),
        lambda: sess_m.advance_by(0.001),
        lambda: sess_m.observe(),
        lambda: sess_m.readouts(),
        lambda: sess_m.save_snapshot("/tmp/should_never_be_created_fr87"),
    ):
        with pytest.raises(ConfigError, match="live_session_closed"):
            closed_call()

    # 4. Constructor preflight refusals (GPU, RK4, projective, X2, N2, fine_windows, non-@3,
    #    rotorless @3, future offline rotor schedule, bad policy, device+jit=False, max_trace_bytes).
    with monkeypatch.context() as mp:
        mp.setattr(exec_windows, "_validate_simulation_spec", lambda s: s)
        for bad_spec, pat in (
            (
                dataclasses.replace(
                    spec_step1, execution=dataclasses.replace(spec_step1.execution, backend="gpu")
                ),
                "live_session_cpu_only",
            ),
            (
                dataclasses.replace(
                    spec_step1, execution=dataclasses.replace(spec_step1.execution, solver="rk4")
                ),
                "live_session_rk4_refused",
            ),
            (dataclasses.replace(spec_step1, projective=object()), "live_session_projective_refused"),
            (
                dataclasses.replace(
                    spec_step1,
                    energy_check=energy_check_spec.EnergyCheck(energy_check_spec.CHECK_ID, 2e-3),
                ),
                "live_session_energy_check_refused",
            ),
            (
                dataclasses.replace(
                    spec_step1,
                    execution=dataclasses.replace(
                        spec_step1.execution,
                        solver="cells.solver.imex_ars222_implicit_conductances@1",
                    ),
                ),
                "live_session_energy_check_refused",
            ),
            (
                dataclasses.replace(spec_step1, fine_windows=object()),
                "live_session_fine_windows_refused",
            ),
            (
                dataclasses.replace(
                    spec_step1,
                    execution=dataclasses.replace(spec_step1.execution, max_trace_bytes=64),
                ),
                "max_trace_bytes",
            ),
        ):
            with pytest.raises(ConfigError, match=pat):
                LiveMotorSession(bad_spec)

    raw_norot = copy.deepcopy(raw_step1)
    raw_norot["model"].pop(transporter.MODEL_KEY, None)
    raw_norot["experiment"].pop("transporter_controls", None)
    spec_norot = parse_spec(raw_norot)
    with pytest.raises(ConfigError, match="live_session_no_rotors"):
        LiveMotorSession(spec_norot)
    with pytest.raises(ConfigError, match="live_session_unsupported_model"):
        LiveMotorSession(v3_spec.projection(spec_norot))
    with pytest.raises(ConfigError, match="live_session_future_rotor_schedule"):
        LiveMotorSession(spec_mix_last)
    with pytest.raises(ConfigError, match="WindowPolicy"):
        LiveMotorSession(spec_step1, policy="bad")  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="jit"):
        LiveMotorSession(spec_step1, policy=WindowPolicy(window_steps=8, row_checks="device"))

    # 5. Fixed-dt operator guard (host-only, zero compile): continuum_field_exchange@1 & liquid_routing@1.
    raw_cfe = copy.deepcopy(raw_step1)
    raw_cfe["model"]["species"].append(dict(id="S", valence=0, standard_mu_RT=0.0))
    for nd in (*raw_cfe["model"]["cells"], *raw_cfe["model"]["extracellular"]):
        nd["initial_amount_fmol"]["S"] = 2.0 * nd["volume_pL"]
    raw_cfe["model"]["membranes"][0]["permeability_m_per_s"]["S"] = 0.0
    raw_cfe["execution"]["material_balance_atol_fmol"]["S"] = 1e-10
    raw_cfe["model"]["extracellular"].append(
        dict(
            id="port_0",
            volume_pL=1.0,
            initial_amount_fmol={s["id"]: 1.0 for s in raw_cfe["model"]["species"]},
            fixed_charge_equivalent_fmol=-sum(
                s["valence"] * 1.0 for s in raw_cfe["model"]["species"]
            ),
            initial_charge_C=0.0,
            reservoir=False,
            boundary_potential_V=0.0,
        )
    )
    raw_cfe["execution"]["extracellular_capacity"] = 2
    raw_cfe["model"]["membranes"].append(
        dict(
            id="membrane_port",
            inside="cell_0",
            outside="port_0",
            area_m2=raw_cfe["model"]["membranes"][0]["area_m2"],
            capacitance_F=raw_cfe["model"]["membranes"][0]["capacitance_F"],
            permeability_m_per_s={s["id"]: 0.0 for s in raw_cfe["model"]["species"]},
            law="cells.route.constant_field@1",
            pump=None,
            calcium_pump=None,
        )
    )
    raw_cfe["execution"]["membrane_capacity"] = 2
    raw_cfe["experiment"]["membrane_controls"].append(
        dict(membrane_id="membrane_port", schedule=[{"time": 0.0, "availability": 1.0}])
    )
    raw_cfe = cs.frozen_definition(raw_cfe)
    raw_cfe["model"]["operators"].append(
        {
            "law": cfe.LAW_ID,
            "grid": {
                "shape": [2, 2, 1],
                "low_m": [0.0, 0.0, 0.0],
                "spacing_m": [10e-6, 10e-6, 10e-6],
                "boundaries": {
                    "x_low": {"kind": "periodic"},
                    "x_high": {"kind": "periodic"},
                    "y_low": {"kind": "periodic"},
                    "y_high": {"kind": "periodic"},
                    "z_low": {"kind": "neumann"},
                    "z_high": {"kind": "neumann"},
                },
            },
            "species": [
                {
                    "id": "S",
                    "diffusivity_m2_per_s": 1e-10,
                    "initial": {"form": "uniform", "concentration_mM": 1.0},
                    "catalogue": None,
                    "evidence": None,
                }
            ],
            "ports": [
                {
                    "id": "p0",
                    "outside_node": "port_0",
                    "footprint": {"law": "trilinear"},
                    "exchange_interval_steps": 2,
                    "initial_position_m": [5e-6, 5e-6, 5e-6],
                }
            ],
        }
    )
    raw_cfe["experiment"][cfe.TRAJECTORIES_KEY] = {
        "p0": [
            {"time": 0.0, "position_m": [5e-6, 5e-6, 5e-6]},
            {"time": 0.004, "position_m": [15e-6, 5e-6, 5e-6]},
        ]
    }
    spec_cfe = parse_spec(raw_cfe)
    sess_cfe = LiveMotorSession(spec_cfe)
    assert sess_cfe.fixed_dt_operators == (cfe.LAW_ID,)
    assert sess_cfe._segment_times(0.002)[0] == 0.002
    with pytest.raises(ConfigError, match="live_session_off_grid_fixed_dt_operator"):
        sess_cfe._segment_times(0.00237)
    # Active vs idle liquid_routing@1 detection.
    with monkeypatch.context() as mp:
        mp.setattr(
            cs,
            "entries",
            lambda _s: (
                (
                    SimpleNamespace(LAW_ID="cells.operator.liquid_routing@1"),
                    None,
                    SimpleNamespace(events=(object(),), flows=()),
                ),
            ),
        )
        assert ls_mod._fixed_dt_operators(spec_cfe) == ("cells.operator.liquid_routing@1",)
        mp.setattr(
            cs,
            "entries",
            lambda _s: (
                (
                    SimpleNamespace(LAW_ID="cells.operator.liquid_routing@1"),
                    None,
                    SimpleNamespace(events=(), flows=()),
                ),
            ),
        )
        assert ls_mod._fixed_dt_operators(spec_cfe) == ()

    # 6. D148 static-absence: observe_history(..., controls=None) == explicit controls bitwise.
    impl_off = get_model(spec_mix_last.model)
    st_off, p_off = impl_off.initial_values(spec_mix_last)
    t_obs = np.array([0.0], dtype=np.float64)
    hist_off = impl_off.STATE_TYPE(*(np.asarray(v)[None] for v in st_off))
    obs_default = impl_off.observe_history(t_obs, hist_off, p_off, t_obs, spec_mix_last)
    obs_explicit = impl_off.observe_history(
        t_obs, hist_off, p_off, t_obs, spec_mix_last, controls=control_values(spec_mix_last, t_obs)
    )
    for k in vars(obs_default):
        assert getattr(obs_default, k).tobytes() == getattr(obs_explicit, k).tobytes(), k


def test_live_moving_field_session_host_math_propulsion_boundaries_and_refusals():
    """FR-88 host-only contract (Tier 2, zero JAX compiles, < 3 s cold):
    1) Boundary mapper exactness (periodic half-open [low, high) + wrap recovery, cancellation-free
       wall-distance reflection including +-1e-20 & multi-bounce & wall_margin_m, clamp, strict,
       grid_reflect across neumann/dirichlet/periodic faces, velocity sign flips, fail-closed checks);
    2) GrandResistanceCoupling symmetric Jacobi equilibration across 1e14 SI diagonal scale ratio,
       complete-block enforcement (refusing partial coupled subsets & multi-rotor uncoupled sets),
       Schur-complement consistency enforced across BOTH set_controls AND inherited set_rotor_controls
       (coupling_resistance & drag), PropulsionMobilityCoupling kinematic-only scope, SO(3) orientation
       validation, and constant-turning circular-arc body-frame vs lab-frame pose refinement;
    3) Adviser Amendment 1 prescribed-prefix preservation & hold-waypoint export (K_exch=4,
       step 0->0 & step 8->1 loaded at step 9 + live suffix + boundary-override & 1-ULP decimal
       cases), synthetic hold distinction (`is_position_change=False`), and 0-ULP apply_event parity;
    4) Adviser Amendment 2 exact neutral `sample_field_at()` bit-for-bit parity with
       `continuum_field_exchange.py:1756-1765` on overlapping Phase 2a footprints (`sigma_p < 1`);
    5) All 11 new FR-88 named fail-closed refusals + strong exception guarantee on atomic
       `set_controls(...)`."""
    import dataclasses
    import json

    from cells.definitions import pump_composite_spec as cs
    from cells.execution.live_session import (
        GrandResistanceCoupling,
        LiveMotorSession,
        PropulsionMobilityCoupling,
    )
    from cells.laws.cycles import ion_rotary_serial
    from cells.numerics import continuum_grid as cg
    from cells.operators import continuum_field_exchange as cfe

    SERIAL = ion_rotary_serial.DECLARED_ID

    def serial_pop(name="m0", ion="X", c=60, e_kt=3.200827785449053, ki=6.705810166865249e-4,
                   k=3.612854493341793e-5, n_end="a"):
        return dict(
            id=name, host="membrane_0", law=SERIAL, orientation={"N": n_end}, capacity_fmol_s=k,
            roles={"ion": ion},
            parameters={"steps_per_turn": c, "intermediate_energy_kT": e_kt, "inhibition_k_mM": ki},
            held_rows=[], one_way=True,
        )

    def _make_grand_resistance_si(g: int, scale: float = 1.0):
        """Construct a well-conditioned mixed-unit SI (6+G)x(6+G) SPD grand resistance matrix
        spanning a ~1.2e14 diagonal scale ratio."""
        r_bb = np.diag(
            np.array([2.0e-8, 2.4e-8, 2.4e-8, 2.5e-20, 3.2e-20, 3.2e-20], dtype=np.float64) * scale
        )
        r_vo = np.array(
            [[0.0, 1.0e-15, -0.5e-15], [1.0e-15, 0.0, 0.8e-15], [-0.5e-15, 0.8e-15, 0.0]],
            dtype=np.float64,
        ) * scale
        r_bb[:3, 3:] = r_vo
        r_bb[3:, :3] = r_vo.T
        r_bs = np.zeros((6, g), dtype=np.float64)
        r_bs[0, :] = -4.0e-16 * scale
        r_bs[3, :] = 1.5e-22 * scale
        for j in range(g):
            r_bs[1, j] = (2.0e-17 if j % 2 == 0 else -2.0e-17) * scale
            r_bs[5, j] = (1.0e-23 if j % 2 == 0 else -1.0e-23) * scale
        r_ss = np.full((g, g), 1.0e-24 * scale, dtype=np.float64)
        np.fill_diagonal(r_ss, 2.0e-22 * scale)
        r_grand = np.zeros((6 + g, 6 + g), dtype=np.float64)
        r_grand[:6, :6] = r_bb
        r_grand[:6, 6:] = r_bs
        r_grand[6:, :6] = r_bs.T
        r_grand[6:, 6:] = r_ss
        return r_grand

    # 1. Mixed-unit SI GrandResistanceCoupling equilibration (1.2e14 diagonal scale ratio).
    r_grand5 = _make_grand_resistance_si(5)
    diag5 = np.diag(r_grand5)
    assert float(np.max(diag5) / np.min(diag5)) > 1e14
    gr5 = GrandResistanceCoupling(
        rotor_ids=("r0", "r1", "r2", "r3", "r4"),
        matrix_si=r_grand5,
        coupling_id="g5",
    )
    m_v5, m_w5 = gr5.propulsion_mobility()
    r_eff5_pn = gr5.effective_shaft_resistance_pN_nm_s_per_rad()
    assert not m_v5.flags.writeable and not m_w5.flags.writeable and not r_eff5_pn.flags.writeable
    omega5 = np.array([620.0, -580.0, 610.0, 605.0, 615.0], dtype=np.float64)
    u5 = np.concatenate((m_v5 @ omega5, m_w5 @ omega5))
    v_full5 = np.concatenate((u5, omega5))
    p_grand = float(v_full5 @ r_grand5 @ v_full5)
    p_eff = float(omega5 @ (r_eff5_pn * 1e-21) @ omega5)
    assert abs(p_grand - p_eff) / p_eff <= 1e-14
    inv_sqrt_db = 1.0 / np.sqrt(np.diag(r_grand5[:6, :6]))
    w_res = inv_sqrt_db * (r_grand5[:6, :6] @ u5 + r_grand5[:6, 6:] @ omega5)
    w_scale = np.max(np.abs(inv_sqrt_db * (r_grand5[:6, 6:] @ omega5)))
    assert float(np.max(np.abs(w_res)) / w_scale) <= 1e-14

    # Malformed GrandResistanceCoupling & PropulsionMobilityCoupling refusals.
    asym5 = r_grand5.copy()
    asym5[0, 6] += 1e-12
    non_spd5 = r_grand5.copy()
    non_spd5[6, 6] = -1e-22
    for bad_fn in (
        lambda: GrandResistanceCoupling(rotor_ids=(), matrix_si=np.eye(6)),
        lambda: GrandResistanceCoupling(rotor_ids=("r0", "r0"), matrix_si=np.eye(8)),
        lambda: GrandResistanceCoupling(rotor_ids=("r0",), matrix_si=np.eye(6)),
        lambda: GrandResistanceCoupling(rotor_ids=("r0", "r1", "r2", "r3", "r4"), matrix_si=asym5),
        lambda: GrandResistanceCoupling(rotor_ids=("r0", "r1", "r2", "r3", "r4"), matrix_si=non_spd5),
        lambda: GrandResistanceCoupling(rotor_ids=("r0",), matrix_si=np.eye(7, dtype=bool)),
        lambda: GrandResistanceCoupling(rotor_ids=("r0",), matrix_si=np.eye(7), tolerance_rtol=0.0),
        lambda: PropulsionMobilityCoupling(rotor_ids=("r0",), linear_m_per_rad=[[1.0, 2.0]] * 3, angular_per_rad=[[0.0]] * 3),
        lambda: PropulsionMobilityCoupling(rotor_ids=("r0",), linear_m_per_rad=[[float("nan")]] * 3, angular_per_rad=[[0.0]] * 3),
    ):
        with pytest.raises(ConfigError, match="live_session_invalid_propulsion"):
            bad_fn()

    # 2. Complete-block GrandResistanceCoupling enforcement & mechanical consistency across ALL
    #    load setters (set_controls AND inherited set_rotor_controls), plus PropulsionMobilityCoupling
    #    kinematic-only scope and SO(3) orientation validation.
    r_grand3 = _make_grand_resistance_si(3, scale=1.0)
    gr3 = GrandResistanceCoupling(rotor_ids=("r0", "r1", "r2"), matrix_si=r_grand3, coupling_id="g3")
    r_eff3 = gr3.effective_shaft_resistance_pN_nm_s_per_rad()

    r_grand3_alt = _make_grand_resistance_si(3, scale=1.25)
    gr3_alt = GrandResistanceCoupling(
        rotor_ids=("r0", "r1", "r2"), matrix_si=r_grand3_alt, coupling_id="g3"
    )
    r_eff3_alt = gr3_alt.effective_shaft_resistance_pN_nm_s_per_rad()

    r_grand1 = _make_grand_resistance_si(1, scale=1.0)
    gr1 = GrandResistanceCoupling(rotor_ids=("r3",), matrix_si=r_grand1)
    gamma3_rad = float(gr1.effective_shaft_resistance_pN_nm_s_per_rad()[0, 0])
    gamma3_hz = gamma3_rad * (2.0 * math.pi)

    r_grand1_alt = _make_grand_resistance_si(1, scale=1.5)
    gr1_alt = GrandResistanceCoupling(rotor_ids=("r3",), matrix_si=r_grand1_alt)
    gamma3_hz_alt = float(gr1_alt.effective_shaft_resistance_pN_nm_s_per_rad()[0, 0]) * (2.0 * math.pi)

    raw_prop = trapezoid_booked(
        rotor_world(
            [serial_pop(f"m{i}") for i in range(5)],
            [
                shaft("r0", "m0", (float(r_eff3[0, 0]), "rad_per_s"), 1, external_source=None),
                shaft("r1", "m1", (float(r_eff3[1, 1]), "rad_per_s"), 1, external_source=None),
                shaft("r2", "m2", (float(r_eff3[2, 2]), "rad_per_s"), 1, external_source=None),
                shaft("r3", "m3", (gamma3_hz, "Hz"), 1, external_source=None),
                shaft("r4", "m4", (gamma3_rad, "rad_per_s"), 1, external_source=None),
            ],
            [],
            end=0.008,
            x=(3.981069147e-5, 1.0e-4),
        )
    )
    raw_prop["model"]["temperature_K"] = 310.15
    raw_prop["execution"]["dt"] = 1e-3
    raw_prop["execution"]["jit"] = False
    raw_prop["experiment"].pop(transporter.ROTOR_SCHEDULE_KEY, None)
    raw_prop["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
        dict(
            id="g3",
            rotors=["r0", "r1", "r2"],
            resistance=dict(per="rad_per_s", matrix=r_eff3.tolist()),
        )
    ]
    spec_prop = parse_spec(raw_prop)

    # Partial coupled subset ("r0", "r1"), mixed coupled+uncoupled ("r0", "r3"), and multi-rotor
    # uncoupled ("r3", "r4") MUST be refused fail-closed in v1 (`live_session_invalid_propulsion`).
    gr_partial = GrandResistanceCoupling(rotor_ids=("r0", "r1"), matrix_si=_make_grand_resistance_si(2))
    gr_mixed = GrandResistanceCoupling(rotor_ids=("r0", "r3"), matrix_si=_make_grand_resistance_si(2))
    gr_unc2 = GrandResistanceCoupling(rotor_ids=("r3", "r4"), matrix_si=_make_grand_resistance_si(2))
    for bad_prop in (
        "not_a_mapping",
        {"": gr3},
        {"b": "not_a_coupling"},
        {"b": gr_partial},
        {"b": gr_mixed},
        {"b": gr_unc2},
        {"b": GrandResistanceCoupling(rotor_ids=("r3",), matrix_si=r_grand1, coupling_id="g3")},
        {"b": GrandResistanceCoupling(rotor_ids=("r0", "r1", "r2"), matrix_si=r_grand3, coupling_id="no_such")},
    ):
        with pytest.raises(ConfigError, match="live_session_invalid_propulsion"):
            LiveMotorSession(spec_prop, propulsion=bad_prop)  # type: ignore[arg-type]

    # Perturbed GrandResistanceCoupling (1% off-diagonal) refused fail-closed.
    r_grand3_pert = r_grand3.copy()
    r_grand3_pert[6, 7] *= 1.01
    r_grand3_pert[7, 6] = r_grand3_pert[6, 7]
    gr3_pert = GrandResistanceCoupling(
        rotor_ids=("r0", "r1", "r2"), matrix_si=r_grand3_pert, coupling_id="g3"
    )
    with pytest.raises(ConfigError, match="live_session_propulsion_resistance_mismatch"):
        LiveMotorSession(spec_prop, propulsion={"body_coupled": gr3_pert})

    # Permuted rotor_ids order on GrandResistanceCoupling matches permuted physical block!
    perm_idx = [0, 1, 2, 3, 4, 5, 8, 6, 7]
    r_grand3_perm = r_grand3[np.ix_(perm_idx, perm_idx)]
    gr3_perm = GrandResistanceCoupling(
        rotor_ids=("r2", "r0", "r1"), matrix_si=r_grand3_perm, coupling_id="g3"
    )

    sess_p = LiveMotorSession(
        spec_prop,
        propulsion={"body_c": gr3_perm, "body_u": gr1},
    )
    # Non-field session refuses field-specific methods with `live_session_no_continuum_field` and
    # `live_ports=True` with `live_session_capability_unavailable`.
    with pytest.raises(ConfigError, match="live_session_capability_unavailable"):
        LiveMotorSession(spec_prop, live_ports=True)
    for field_call in (
        lambda: sess_p.field_readout(),
        lambda: sess_p.sample_field_at(),
        lambda: sess_p.map_port_positions({"p0": (0.0, 0.0, 0.0)}),
        lambda: sess_p.export_continuum_trajectories(),
    ):
        with pytest.raises(ConfigError, match="live_session_no_continuum_field"):
            field_call()

    # Adviser Amendment 2: inherited `set_rotor_controls` MUST refuse changing coupling_resistance
    # or drag without matching GrandResistanceCoupling, leaving state unchanged!
    before_p_ctrl = sess_p.current_controls
    with pytest.raises(ConfigError, match="live_session_propulsion_resistance_mismatch"):
        sess_p.set_rotor_controls(coupling_resistance={"g3": r_eff3_alt})
    assert sess_p.current_controls == before_p_ctrl
    with pytest.raises(ConfigError, match="live_session_propulsion_resistance_mismatch"):
        sess_p.set_rotor_controls(drag={"r3": gamma3_hz_alt})
    assert sess_p.current_controls == before_p_ctrl

    # Changing direction alone keeps R_phys identical -> admitted on set_rotor_controls!
    sess_p.set_rotor_controls(directions={"r0": -1})
    # Atomic set_controls updating BOTH coupling_resistance/drag AND matching GrandResistanceCoupling succeeds!
    res_atomic = sess_p.set_controls(
        coupling_resistance={"g3": r_eff3_alt},
        drag={"r3": gamma3_hz_alt},
        propulsion={"body_c": gr3_alt, "body_u": gr1_alt},
    )
    assert res_atomic.rotors is not None and res_atomic.ports is None
    assert sess_p.propulsion_couplings["body_c"] == gr3_alt

    # Check propulsion_readout in body frame vs SO(3) lab frame + orientation refusals.
    pr_body = sess_p.propulsion_readout()
    assert pr_body["body_c"].frame == "body"
    assert pr_body["body_c"].total_viscous_power_pJ_s is not None
    assert pr_body["body_c"].total_viscous_power_pJ_s > 0.0
    ang = 0.7
    q_z = np.array(
        [[math.cos(ang), -math.sin(ang), 0.0], [math.sin(ang), math.cos(ang), 0.0], [0.0, 0.0, 1.0]]
    )
    pr_lab = sess_p.propulsion_readout(orientations={"body_c": q_z})
    assert pr_lab["body_c"].frame == "lab" and pr_lab["body_u"].frame == "body"
    np.testing.assert_allclose(
        pr_lab["body_c"].linear_velocity_m_per_s,
        q_z @ pr_body["body_c"].linear_velocity_m_per_s,
        rtol=1e-14,
        atol=0.0,
    )
    for bad_q in (
        "bad_map",
        {"unknown_body": q_z},
        {"body_c": np.diag([-1.0, 1.0, 1.0])},  # reflection det = -1
        {"body_c": np.eye(3) * 1.1},
        {"body_c": np.eye(2)},
        {"body_c": np.full((3, 3), float("nan"))},
    ):
        with pytest.raises(ConfigError, match="live_session_invalid_orientation"):
            sess_p.propulsion_readout(orientations=bad_q)  # type: ignore[arg-type]

    # Explicit scope distinction: PropulsionMobilityCoupling is kinematic-only (no R_phys check).
    kin_map = PropulsionMobilityCoupling(
        rotor_ids=("r0", "r1", "r2"),
        linear_m_per_rad=((1e-8, 1e-8, 1e-8), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        angular_per_rad=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1e-3, 0.0, 0.0)),
        coupling_id="g3",
    )
    sess_p.set_propulsion_couplings({"kin_body": kin_map})
    # Mutating coupling_resistance on set_rotor_controls succeeds with PropulsionMobilityCoupling.
    sess_p.set_rotor_controls(coupling_resistance={"g3": r_eff3})
    assert sess_p.propulsion_readout()["kin_body"].total_viscous_power_pJ_s is None

    # 3. Adviser Amendment 2: Constant-turning circular-arc reference & pose-refinement test!
    # Free rotor under constant torque tau=4.0, drag=1.0 -> exact constant omega = 4.0 rad/s.
    # M_v = [v0/omega, 0, 0]^T, M_Omega = [0, 0, Omega0/omega]^T -> quarter circle Omega0*T = pi/2.
    T_arc = 0.016
    omega_const = 4.0
    v0_arc = 2.0e-5  # 20 um/s
    w0_arc = (0.5 * math.pi) / T_arc  # quarter-turn in T_arc seconds
    R_arc = v0_arc / w0_arc
    x_exact = np.array([R_arc * math.sin(w0_arc * T_arc), R_arc * (1.0 - math.cos(w0_arc * T_arc)), 0.0])

    raw_arc = rotor_world(
        [],
        [shaft("f0", None, (1.0, "rad_per_s"), 1, external_source="ext")],
        [dict(rotor_id="f0", torque=[{"time": 0.0, "torque_pN_nm": omega_const}])],
        end=T_arc,
    )
    raw_arc["execution"]["dt"] = 1e-3
    raw_arc["execution"]["jit"] = False
    spec_arc = parse_spec(raw_arc)
    arc_coupling = PropulsionMobilityCoupling(
        rotor_ids=("f0",),
        linear_m_per_rad=((v0_arc / omega_const,), (0.0,), (0.0,)),
        angular_per_rad=((0.0,), (0.0,), (w0_arc / omega_const,)),
    )

    from cells.execution import schedule as exec_schedule
    from cells.execution.state import Checkpoint

    def _rot_z(theta: float) -> np.ndarray:
        c, s = math.cos(theta), math.sin(theta)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    def _host_advance_session(sess: LiveMotorSession, n_steps_adv: int):
        """Pure-NumPy host stepping (zero JAX compile/dispatch) keeping Checkpoint exact."""
        impl_h = sess._model
        st_h = impl_h.STATE_TYPE(*(np.asarray(v) for v in sess._checkpoint.state))
        p_h = sess._host_layout
        dt_h = sess.dt
        t0_h = sess.time
        st_start = st_h
        for s_i in range(n_steps_adv):
            t_cur = (sess.step_index + s_i) * dt_h
            ctrl_h = sess._build_control_row(t_cur)
            st_h, ok_h = impl_h.imex_step(st_h, dt_h, ctrl_h, p_h, xp=np)
            assert bool(ok_h)
        new_step = sess.step_index + n_steps_adv
        new_t = float(new_step) * dt_h
        sess._checkpoint = Checkpoint(
            st_h,
            sess._checkpoint.layout,
            new_t,
            new_step,
            exec_schedule.event_index(sess.spec, new_t),
        )
        dth = np.asarray(st_h.rotor_angle_rad, dtype=np.float64) - np.asarray(
            st_start.rotor_angle_rad, dtype=np.float64
        )
        omega_end = sess._instantaneous_omega(st_h, new_t)
        return sess._build_propulsion_states(
            omega_end, orientations=None, delta_theta_all=dth, dt_seg=new_t - t0_h
        )

    euler_errs: list[float] = []
    mid_errs: list[float] = []
    for n_seg in (4, 8, 16):
        steps_per_seg = 16 // n_seg
        dt_seg = T_arc / n_seg
        x_euler = np.zeros(3)
        x_mid = np.zeros(3)
        q_cur = np.eye(3)
        body_sum = np.zeros(3)
        with LiveMotorSession(spec_arc, propulsion={"swimmer": arc_coupling}) as s_arc:
            for _ in range(n_seg):
                # Instantaneous lab velocity at start of segment using propulsion_readout(orientations=...)
                pr_k = s_arc.propulsion_readout(orientations={"swimmer": q_cur})["swimmer"]
                seg_prop = _host_advance_session(s_arc, steps_per_seg)
                bp = seg_prop["swimmer"]
                assert bp.frame == "body"
                assert bp.body_frame_integrated_displacement_m is not None
                assert bp.body_frame_integrated_rotation_rad is not None
                ds_b = bp.body_frame_integrated_displacement_m
                dth_b = bp.body_frame_integrated_rotation_rad
                body_sum += ds_b
                # 1st-order Euler using lab velocity at segment start
                x_euler = x_euler + pr_k.linear_velocity_m_per_s * dt_seg
                # 2nd-order midpoint Lie-group update using exact body-frame integrals
                q_mid = q_cur @ _rot_z(0.5 * float(dth_b[2]))
                x_mid = x_mid + q_mid @ ds_b
                q_cur = q_cur @ _rot_z(float(dth_b[2]))
        # Body-frame velocity integral (v0*T, 0, 0) MUST differ decisively from lab chord (R, R, 0)!
        np.testing.assert_allclose(body_sum, [v0_arc * T_arc, 0.0, 0.0], rtol=1e-13, atol=1e-20)
        assert float(np.linalg.norm(body_sum - x_exact)) > 0.5 * R_arc
        euler_errs.append(float(np.linalg.norm(x_euler - x_exact)))
        mid_errs.append(float(np.linalg.norm(x_mid - x_exact)))
    # Verify 1st-order Euler (~2x per halving) and 2nd-order midpoint (~4x per halving) refinement!
    assert euler_errs[0] / euler_errs[1] > 1.8 and euler_errs[1] / euler_errs[2] > 1.8
    assert mid_errs[0] / mid_errs[1] > 3.9 and mid_errs[1] / mid_errs[2] > 3.9
    assert mid_errs[-1] < 1e-3 * R_arc

    # 4. Continuum moving-port host tests: boundaries, prescribed-prefix preservation (Adviser
    #    Amendment 1), exact neutral sample_field_at (Adviser Amendment 2), and all refusals.
    def _field_host_raw(
        *,
        overlap_mode: str = cfe.OVERLAP_PARTITIONED,
        k_exch: int = 4,
        end: float = 0.024,
        n_ports: int = 2,
        x_bc: str = "neumann",
        trajectories: dict | None = None,
    ):
        raw = copy.deepcopy(raw_arc)
        raw["experiment"]["end_time"] = end
        raw["experiment"]["observation_times"] = [0.0, end]
        raw["execution"]["max_steps"] = 64
        raw["model"]["species"].append(dict(id="S", valence=0, standard_mu_RT=0.0))
        for nd in (*raw["model"]["cells"], *raw["model"]["extracellular"]):
            nd["initial_amount_fmol"]["S"] = 2.0 * nd["volume_pL"]
        raw["model"]["membranes"][0]["permeability_m_per_s"]["S"] = 0.0
        raw["execution"]["material_balance_atol_fmol"]["S"] = 1e-10

        v_vox = 1.0  # 10 um cube = 1 pL
        init_pos = [
            [10e-6, 15e-6, 5e-6],
            [50e-6, 15e-6, 5e-6],
        ][:n_ports]
        ports = []
        for p_i in range(n_ports):
            oid = f"port_{p_i}"
            mid = f"membrane_port_{p_i}"
            # Linear gradient 1.0 + 2.0 * x / 100e-6 -> evaluate initial concentration at pos0
            c_init = 1.0 + 2.0 * (init_pos[p_i][0] / 100e-6)
            # Note: with trilinear on uniform/linear gradient, use exact sample below after grid build.
            raw["model"]["extracellular"].append(
                dict(
                    id=oid,
                    volume_pL=v_vox,
                    initial_amount_fmol={
                        s["id"]: (c_init if s["id"] == "S" else 1.0) for s in raw["model"]["species"]
                    },
                    fixed_charge_equivalent_fmol=-sum(
                        s["valence"] * 1.0 for s in raw["model"]["species"]
                    ),
                    initial_charge_C=0.0,
                    reservoir=False,
                    boundary_potential_V=0.0,
                )
            )
            raw["model"]["membranes"].append(
                dict(
                    id=mid,
                    inside="cell_0",
                    outside=oid,
                    area_m2=raw["model"]["membranes"][0]["area_m2"],
                    capacitance_F=raw["model"]["membranes"][0]["capacitance_F"],
                    permeability_m_per_s={s["id"]: 0.0 for s in raw["model"]["species"]},
                    law="cells.route.constant_field@1",
                    pump=None,
                    calcium_pump=None,
                )
            )
            raw["experiment"]["membrane_controls"].append(
                dict(membrane_id=mid, schedule=[{"time": 0.0, "availability": 1.0}])
            )
            ports.append(
                {
                    "id": f"p{p_i}",
                    "outside_node": oid,
                    "footprint": {"law": "trilinear"},
                    "exchange_interval_steps": k_exch,
                    "initial_position_m": init_pos[p_i],
                }
            )
        raw["execution"]["extracellular_capacity"] = 1 + n_ports
        raw["execution"]["membrane_capacity"] = 1 + n_ports
        raw = cs.frozen_definition(raw)
        x_low_bc = {"kind": "dirichlet", "concentration_mM": {"S": 1.0}} if x_bc == "dirichlet" else {"kind": "neumann"}
        x_high_bc = {"kind": "dirichlet", "concentration_mM": {"S": 3.0}} if x_bc == "dirichlet" else {"kind": "neumann"}
        grid_shape = [10, 4, 1]
        low_m = [0.0, 0.0, 0.0]
        spacing_m = [10e-6, 10e-6, 10e-6]
        # Build explicit 3D linear-in-x grid so initial sample matches exactly.
        nx, ny, nz = grid_shape
        xs = (np.arange(nx) + 0.5) * spacing_m[0]
        c_arr = np.broadcast_to((1.0 + 2.0 * xs / (nx * spacing_m[0]))[None, None, :], (nz, ny, nx)).copy()
        idx0, w0 = cg.compute_stencils(
            np.asarray(init_pos, dtype=np.float64),
            np.asarray(low_m, dtype=np.float64),
            np.asarray(spacing_m, dtype=np.float64),
            (nx, ny, nz),
            np.asarray([False, True, False]),
            np.full(n_ports, cg.FOOTPRINT_TRILINEAR, dtype=np.int64),
            np.zeros(n_ports, dtype=np.float64),
            8,
            xp=np,
        )
        c0_samp = cg.sample_ports(c_arr[None, ...] * v_vox, idx0, w0, xp=np)[0] / v_vox
        for p_i in range(n_ports):
            raw["model"]["extracellular"][1 + p_i]["initial_amount_fmol"]["S"] = float(c0_samp[p_i]) * v_vox
        raw["model"]["operators"].append(
            {
                "law": cfe.LAW_ID,
                "overlap_mode": overlap_mode,
                "grid": {
                    "shape": grid_shape,
                    "low_m": low_m,
                    "spacing_m": spacing_m,
                    "boundaries": {
                        "x_low": x_low_bc,
                        "x_high": x_high_bc,
                        "y_low": {"kind": "periodic"},
                        "y_high": {"kind": "periodic"},
                        "z_low": {"kind": "neumann"},
                        "z_high": {"kind": "neumann"},
                    },
                },
                "species": [
                    {
                        "id": "S",
                        "diffusivity_m2_per_s": 1e-10,
                        "initial": {"form": "explicit_array", "concentration_mM": c_arr.tolist()},
                        "catalogue": None,
                        "evidence": None,
                    }
                ],
                "ports": ports,
            }
        )
        raw["experiment"][cfe.TRAJECTORIES_KEY] = {} if trajectories is None else trajectories
        return raw

    spec_f2 = parse_spec(_field_host_raw(overlap_mode=cfe.OVERLAP_PARTITIONED, k_exch=4, n_ports=2))
    sess_f2 = LiveMotorSession(spec_f2)
    assert sess_f2.has_continuum_field and sess_f2.capabilities["ports"] is True
    assert sess_f2.port_ids == ("p0", "p1") and sess_f2.exchange_interval_steps == 4

    # 4a. Boundary mapping exactness (periodic half-open + cancellation-free wall-distance reflect
    #     + clamp + strict + dirichlet grid_reflect + velocity sign flips).
    L_x, L_y = 100e-6, 40e-6
    for y_raw in (0.0, 0.5 * L_y, L_y, -1e-20, -1e-6, 2.25 * L_y, -2.25 * L_y):
        mp = sess_f2.map_port_positions({"p0": (50e-6, y_raw, 5e-6)}, boundary_mode="grid_reflect")
        ym = mp.positions_m["p0"][1]
        wy = mp.wrap_counts["p0"][1]
        assert 0.0 <= ym < L_y
        assert abs((ym + wy * L_y) - y_raw) <= 2e-15 * max(L_y, abs(y_raw))

    for x_raw, exp_x, exp_rc, exp_sgn in (
        (0.0, 0.0, 0, 1),
        (L_x, L_x, 0, 1),
        (-1e-20, 1e-20, 1, -1),
        (L_x + 1e-20, L_x, 1, -1),
        (1.2 * L_x, 0.8 * L_x, 1, -1),
        (-0.2 * L_x, 0.2 * L_x, 1, -1),
        (2.3 * L_x, 0.3 * L_x, 2, 1),
        (-1.3 * L_x, 0.7 * L_x, 2, 1),
    ):
        mp = sess_f2.map_port_positions(
            {"p0": (x_raw, 15e-6, 5e-6)},
            velocities={"p0": (2.0e-5, -1.0e-5, 0.5e-5)},
            boundary_mode="grid_reflect",
        )
        assert abs(mp.positions_m["p0"][0] - exp_x) <= 1e-18
        assert mp.reflection_counts["p0"][0] == exp_rc
        assert mp.velocity_signs["p0"][0] == exp_sgn
        assert mp.velocities_m_per_s is not None
        assert mp.velocities_m_per_s["p0"][0] == pytest.approx(exp_sgn * 2.0e-5, rel=1e-15)
        assert not mp.positions_array_m.flags.writeable
        assert mp.velocities_array_m_per_s is not None and not mp.velocities_array_m_per_s.flags.writeable

    # Wall margin reflection & clamp mode.
    mp_m = sess_f2.map_port_positions(
        {"p0": (1e-6, 15e-6, 5e-6)},
        boundary_mode=("reflect", "periodic", "clamp"),
        wall_margin_m=(5e-6, 0.0, 2e-6),
    )
    assert mp_m.positions_m["p0"][0] == pytest.approx(9e-6, rel=1e-15)
    assert mp_m.reflection_counts["p0"] == (1, 0, 0)
    mp_cl = sess_f2.map_port_positions(
        {"p0": (-5e-6, 15e-6, 20e-6)},
        velocities={"p0": (-1e-5, 1e-5, 1e-5)},
        boundary_mode=("clamp", "periodic", "clamp"),
    )
    assert mp_cl.positions_m["p0"][0] == 0.0 and mp_cl.positions_m["p0"][2] == 10e-6
    assert mp_cl.clamped["p0"] == (True, False, True)
    assert mp_cl.velocity_signs["p0"] == (0, 1, 0)
    assert mp_cl.velocities_m_per_s["p0"] == (0.0, 1e-5, 0.0)

    # Dirichlet axial face also uses grid_reflect cleanly.
    spec_dir = parse_spec(_field_host_raw(x_bc="dirichlet", n_ports=1))
    sess_dir = LiveMotorSession(spec_dir)
    mp_dir = sess_dir.map_port_positions({"p0": (-5e-6, 45e-6, 5e-6)}, boundary_mode="grid_reflect")
    assert mp_dir.positions_m["p0"][0] == pytest.approx(5e-6, rel=1e-15)
    assert mp_dir.positions_m["p0"][1] == pytest.approx(5e-6, rel=1e-15)
    assert mp_dir.wrap_counts["p0"][1] == 1 and mp_dir.reflection_counts["p0"][0] == 1

    # Boundary mismatch & strict out-of-bounds refusals.
    for bad_mode, bad_margin in (
        ("unknown_mode", (0.0, 0.0, 0.0)),
        (("periodic", "periodic", "reflect"), (0.0, 0.0, 0.0)),  # periodic on neumann x
        (("reflect", "reflect", "reflect"), (0.0, 0.0, 0.0)),    # reflect on periodic y
        (("reflect", "clamp", "reflect"), (0.0, 0.0, 0.0)),      # clamp on periodic y
        ("grid_reflect", (-1e-6, 0.0, 0.0)),
        ("grid_reflect", (0.0, 1e-6, 0.0)),                      # nonzero margin on periodic y
        ("grid_reflect", (50e-6, 0.0, 0.0)),                     # 2*margin >= span
        (("strict", "strict"), (0.0, 0.0, 0.0)),
    ):
        with pytest.raises(ConfigError, match="live_session_boundary_rule_mismatch"):
            sess_f2.map_port_positions({"p0": (10e-6, 15e-6, 5e-6)}, boundary_mode=bad_mode, wall_margin_m=bad_margin)
    with pytest.raises(ConfigError, match="live_session_port_out_of_bounds"):
        sess_f2.map_port_positions({"p0": (-1e-6, 15e-6, 5e-6)}, boundary_mode="strict")
    # Extreme finite inputs overflow reduction ratio -> fail-closed ConfigError (not OverflowError).
    for ext_pos in ((1e305, 15e-6, 5e-6), (-1e305, 15e-6, 5e-6), (10e-6, 1e305, 5e-6)):
        with pytest.raises(ConfigError, match="live_session_invalid_port_position"):
            sess_f2.map_port_positions({"p0": ext_pos}, boundary_mode="grid_reflect")

    # 4b. Adviser Amendment 2: Exact neutral sample_field_at() bit-for-bit parity with
    #     continuum_field_exchange.py:1756-1765 on overlapping Phase 2a footprints (sigma_p < 1)!
    overlap_pos = {"p0": (25e-6, 15e-6, 5e-6), "p1": (27e-6, 15e-6, 5e-6)}
    samp_ov = sess_f2.sample_field_at(overlap_pos)
    assert np.all(samp_ov.stage_volume_scale < 1.0)
    p_f2 = sess_f2._host_layout
    grid_f2 = np.asarray(sess_f2.checkpoint.state.field_amount_fmol, dtype=np.float64)
    idx_ref, w_ref = cg.compute_stencils(
        np.asarray([[25e-6, 15e-6, 5e-6], [27e-6, 15e-6, 5e-6]], dtype=np.float64),
        p_f2.field_low_m,
        p_f2.field_spacing_m,
        (10, 4, 1),
        p_f2.field_periodic_xyz,
        p_f2.field_port_footprint_kind,
        p_f2.field_port_gaussian_sigma_m,
        8,
        xp=np,
    )
    sig_ref, _ = cg.compute_overlap_partitions(idx_ref, w_ref, 40, xp=np)
    n_in_ref = cg.sample_ports_partitioned(grid_f2, idx_ref, w_ref, sig_ref, xp=np)
    c_ref = n_in_ref / (sig_ref[None, :] * p_f2.field_voxel_volume_pL)
    assert samp_ov.staged_amount_fmol.tobytes() == n_in_ref.tobytes()
    assert samp_ov.sampled_concentration_mM.tobytes() == c_ref.tobytes()
    assert samp_ov.stage_volume_scale.tobytes() == sig_ref.tobytes()
    assert not samp_ov.sampled_concentration_mM.flags.writeable

    # 4c. Timing refusals, disjoint overlap refusal, strong exception guarantee on set_controls.
    with pytest.raises(ConfigError, match="live_session_initial_port_position_immutable"):
        sess_f2.set_port_positions({"p0": (20e-6, 15e-6, 5e-6)})
    # Simulate advancing to step 1 (mid-interval for K_exch=4) -> mid-exchange refusal.
    ckpt_s1 = dataclasses.replace(sess_f2._checkpoint, time=1e-3, step_index=1)
    sess_f2._checkpoint = ckpt_s1
    with pytest.raises(ConfigError, match="live_session_mid_exchange_port_update"):
        sess_f2.set_port_positions({"p0": (20e-6, 15e-6, 5e-6)})

    # Simulate step 4 (valid exchange boundary) -> test invalid positions & atomic rollback!
    sess_f2._checkpoint = dataclasses.replace(sess_f2._checkpoint, time=4e-3, step_index=4)
    for bad_pos in (
        {},
        {"unknown_p": (10e-6, 15e-6, 5e-6)},
        {"p0": (10e-6, 15e-6)},
        {"p0": (True, 15e-6, 5e-6)},
        {"p0": (float("nan"), 15e-6, 5e-6)},
        np.zeros((3, 3)),
        "not_positions",
    ):
        with pytest.raises(ConfigError, match="live_session_invalid_port_position"):
            sess_f2.set_port_positions(bad_pos)  # type: ignore[arg-type]

    # Strong exception guarantee on atomic set_controls: valid rotor + OOB port -> BOTH unchanged!
    before_rot = sess_f2.current_controls
    before_port = sess_f2.current_port_positions
    with pytest.raises(ConfigError, match="live_session_port_out_of_bounds"):
        sess_f2.set_controls(
            drag={"f0": 2.0},
            port_positions={"p0": (-5e-6, 15e-6, 5e-6)},
            boundary_mode="strict",
        )
    assert sess_f2.current_controls == before_rot and sess_f2.current_port_positions == before_port
    # Invalid rotor + valid port -> BOTH unchanged!
    with pytest.raises(ConfigError, match="live_session_invalid_control"):
        sess_f2.set_controls(
            drag={"f0": -1.0},
            port_positions={"p0": (20e-6, 15e-6, 5e-6)},
        )
    assert sess_f2.current_controls == before_rot and sess_f2.current_port_positions == before_port
    with pytest.raises(ConfigError, match="live_session_empty_control_update"):
        sess_f2.set_controls()

    # Same-step partial-dict set_port_positions preserves omitted port's wrap/reflection/clamped
    # counters (and replaces ONLY explicitly re-supplied ports at that step).
    snap_p0 = sess_f2.set_port_positions(
        {"p0": (-5e-6, 45e-6, 20e-6)},
        boundary_mode=("reflect", "periodic", "clamp"),
    )
    assert snap_p0.wrap_increments["p0"] == (0, 1, 0)
    assert snap_p0.reflection_increments["p0"] == (1, 0, 0)
    assert snap_p0.clamped_axes["p0"] == (False, False, True)
    assert sess_f2.cumulative_port_wraps["p0"] == (0, 1, 0)
    assert sess_f2.cumulative_port_reflections["p0"] == (1, 0, 0)
    snap_p1 = sess_f2.set_port_positions(
        {"p1": (105e-6, 85e-6, 5e-6)},
        boundary_mode="grid_reflect",
    )
    assert snap_p1.wrap_increments["p0"] == (0, 1, 0)
    assert snap_p1.reflection_increments["p0"] == (1, 0, 0)
    assert snap_p1.clamped_axes["p0"] == (False, False, True)
    assert snap_p1.wrap_increments["p1"] == (0, 2, 0)
    assert snap_p1.reflection_increments["p1"] == (1, 0, 0)
    assert sess_f2.cumulative_port_wraps == {"p0": (0, 1, 0), "p1": (0, 2, 0)}
    assert sess_f2.cumulative_port_reflections == {"p0": (1, 0, 0), "p1": (1, 0, 0)}
    # Explicitly re-updating p0 at the same step replaces p0's increment while preserving p1's!
    snap_p0_replace = sess_f2.set_port_positions(
        {"p0": (12e-6, 15e-6, 5e-6)},
        boundary_mode="strict",
    )
    assert snap_p0_replace.wrap_increments["p0"] == (0, 0, 0)
    assert snap_p0_replace.reflection_increments["p0"] == (0, 0, 0)
    assert snap_p0_replace.clamped_axes["p0"] == (False, False, False)
    assert snap_p0_replace.wrap_increments["p1"] == (0, 2, 0)
    assert snap_p0_replace.reflection_increments["p1"] == (1, 0, 0)
    assert sess_f2.cumulative_port_wraps == {"p0": (0, 0, 0), "p1": (0, 2, 0)}
    assert sess_f2.cumulative_port_reflections == {"p0": (0, 0, 0), "p1": (1, 0, 0)}

    # Phase 1 disjoint_only refuses overlapping ports fail-closed (`live_session_overlapping_ports_disjoint_mode`).
    spec_disj = parse_spec(_field_host_raw(overlap_mode=cfe.OVERLAP_DISJOINT, k_exch=4, n_ports=2))
    sess_disj = LiveMotorSession(spec_disj)
    sess_disj._checkpoint = dataclasses.replace(sess_disj._checkpoint, time=4e-3, step_index=4)
    with pytest.raises(ConfigError, match="live_session_overlapping_ports_disjoint_mode"):
        sess_disj.set_port_positions(overlap_pos)
    with pytest.raises(ConfigError, match="live_session_overlapping_ports_disjoint_mode"):
        sess_disj.sample_field_at(overlap_pos)

    # Future prescribed trajectory: live_ports="auto" -> False; live_ports=True -> refused.
    raw_presc = _field_host_raw(
        overlap_mode=cfe.OVERLAP_PARTITIONED,
        k_exch=4,
        end=0.024,
        n_ports=1,
        trajectories={
            "p0": [
                {"time": 0.0, "position_m": [10e-6, 15e-6, 5e-6]},
                {"time": 0.008, "position_m": [50e-6, 15e-6, 5e-6]},
            ]
        },
    )
    spec_presc = parse_spec(raw_presc)
    with pytest.raises(ConfigError, match="live_session_future_port_trajectory"):
        LiveMotorSession(spec_presc, live_ports=True)
    sess_presc = LiveMotorSession(spec_presc)
    assert sess_presc.capabilities["ports"] is False
    with pytest.raises(ConfigError, match="live_session_capability_not_enabled"):
        sess_presc.set_port_positions({"p0": (20e-6, 15e-6, 5e-6)})

    # 4d. Adviser Amendment 1 (Host): Prescribed prefix (K_exch=4, step 0->10e-6, step 8->50e-6)
    #     loaded at step 9 -> live updates at step 12 & step 20; step 4 MUST stay 30e-6 (0.5)!
    #     Also test boundary-override at step 8 and synthetic hold is_position_change=False!
    #     (Full compiled stepping + save/load snapshot + 0-ULP replay runs in Tier 3.)
    t_step9 = 9 * 1e-3
    ckpt_9 = dataclasses.replace(
        sess_presc.checkpoint,
        time=t_step9,
        step_index=9,
        event_index=exec_schedule.event_index(sess_presc.spec, t_step9),
    )
    sess_res9 = LiveMotorSession(spec_presc, checkpoint=ckpt_9)
    assert sess_res9.capabilities["ports"] is True  # max wp time 0.008 <= 9*dt
    sess_res9._checkpoint = dataclasses.replace(sess_res9._checkpoint, time=12 * 1e-3, step_index=12)
    sess_res9.set_port_positions({"p0": (20e-6, 15e-6, 5e-6)})
    sess_res9._checkpoint = dataclasses.replace(sess_res9._checkpoint, time=20 * 1e-3, step_index=20)
    sess_res9.set_port_positions({"p0": (80e-6, 15e-6, 5e-6)})
    traj_exp = sess_res9.export_continuum_trajectories()
    json.dumps(traj_exp)
    # Step 0->10e-6, step 8->50e-6 preserved verbatim, hold step 11->50e-6, step 12->20e-6,
    # hold step 19->20e-6, step 20->80e-6 (zero-velocity hold at every live exchange start!).
    assert [pt["time"] for pt in traj_exp["p0"]] == [
        0.0,
        0.008,
        11 * 1e-3,
        12 * 1e-3,
        19 * 1e-3,
        20 * 1e-3,
    ]
    replay_p = sess_res9.export_replay_spec(end_time=0.024, exact_grid=True)
    _, _, sched_p = next(
        (op, d, sc) for op, d, sc in cs.entries(replay_p) if op.LAW_ID == cfe.LAW_ID
    )
    # Exact apply_event evaluation at every exchange start 0, 4, 8, 12, 16, 20:
    expected_x = {0: 10e-6, 4: 30e-6, 8: 50e-6, 12: 20e-6, 16: 20e-6, 20: 80e-6}
    for st_k, x_exp in expected_x.items():
        t_k = float(st_k) * 1e-3
        t0, p0, vel = cfe._segment_at(sched_p.resolved[0], t_k)
        pos_eval = p0[0] + (t_k - t0) * vel[0]
        assert pos_eval == pytest.approx(x_exp, rel=0.0, abs=1e-20), (st_k, pos_eval, x_exp)
        if st_k >= 8:
            assert vel == (0.0, 0.0, 0.0)

    # Synthetic hold waypoints on reload are distinguished via is_position_change=False!
    from cells.execution import live_session as ls_mod

    _, _, hist_re = ls_mod._reconstruct_prefix_and_port_history(
        sess_res9._field_decl, sched_p, 1e-3
    )
    by_step = {h.step_index: h for h in hist_re}
    assert by_step[0].is_position_change is True
    assert by_step[8].is_position_change is True
    assert by_step[11].is_position_change is False  # synthetic hold cleanly distinguished!
    assert by_step[12].is_position_change is True
    assert by_step[19].is_position_change is False  # synthetic hold cleanly distinguished!
    assert by_step[20].is_position_change is True

    # Boundary-override at step 8 on prescribed prefix [(0, 10e-6), (8, 50e-6)] preserves step 4 = 30e-6!
    t_step8 = 8 * 1e-3
    ckpt_8 = dataclasses.replace(
        sess_presc.checkpoint,
        time=t_step8,
        step_index=8,
        event_index=exec_schedule.event_index(sess_presc.spec, t_step8),
    )
    sess_ov8 = LiveMotorSession(spec_presc, checkpoint=ckpt_8)
    sess_ov8.set_port_positions({"p0": (25e-6, 15e-6, 5e-6)})
    traj_ov8 = sess_ov8.export_continuum_trajectories()
    assert [pt["time"] for pt in traj_ov8["p0"]] == [0.0, 4 * 1e-3, 7 * 1e-3, 8 * 1e-3]
    assert traj_ov8["p0"][1]["position_m"][0] == pytest.approx(30e-6, rel=0.0, abs=1e-20)
    assert traj_ov8["p0"][2]["position_m"][0] == pytest.approx(30e-6, rel=0.0, abs=1e-20)
    assert traj_ov8["p0"][3]["position_m"][0] == pytest.approx(25e-6, rel=0.0, abs=1e-20)

    # Multi-interval boundary-override at step 16 on [(0, 10e-6), (16, 90e-6)] emits hold waypoints
    # at step_s + k_exch - 1 (7, 11, 15) after every materialized historical anchor (4, 8, 12).
    raw_presc16 = _field_host_raw(
        overlap_mode=cfe.OVERLAP_PARTITIONED,
        k_exch=4,
        end=0.024,
        n_ports=1,
        trajectories={
            "p0": [
                {"time": 0.0, "position_m": [10e-6, 15e-6, 5e-6]},
                {"time": 0.016, "position_m": [90e-6, 15e-6, 5e-6]},
            ]
        },
    )
    spec_presc16 = parse_spec(raw_presc16)
    sess_p16_base = LiveMotorSession(spec_presc16)
    t_step16 = 16 * 1e-3
    ckpt_16 = dataclasses.replace(
        sess_p16_base.checkpoint,
        time=t_step16,
        step_index=16,
        event_index=exec_schedule.event_index(sess_p16_base.spec, t_step16),
    )
    sess_ov16 = LiveMotorSession(spec_presc16, checkpoint=ckpt_16)
    sess_ov16.set_port_positions({"p0": (25e-6, 15e-6, 5e-6)})
    traj_ov16 = sess_ov16.export_continuum_trajectories()
    assert [pt["time"] for pt in traj_ov16["p0"]] == [
        0.0,
        4 * 1e-3,
        7 * 1e-3,
        8 * 1e-3,
        11 * 1e-3,
        12 * 1e-3,
        15 * 1e-3,
        16 * 1e-3,
    ]
    assert traj_ov16["p0"][1]["position_m"][0] == pytest.approx(30e-6, rel=1e-15, abs=0.0)
    assert traj_ov16["p0"][2]["position_m"] == traj_ov16["p0"][1]["position_m"]
    assert traj_ov16["p0"][3]["position_m"][0] == pytest.approx(50e-6, rel=1e-15, abs=0.0)
    assert traj_ov16["p0"][4]["position_m"] == traj_ov16["p0"][3]["position_m"]
    assert traj_ov16["p0"][5]["position_m"][0] == pytest.approx(70e-6, rel=1e-15, abs=0.0)
    assert traj_ov16["p0"][6]["position_m"] == traj_ov16["p0"][5]["position_m"]
    assert traj_ov16["p0"][7]["position_m"][0] == pytest.approx(25e-6, rel=0.0, abs=0.0)

    # Closed-session guards on all new FR-88 methods.
    sess_f2.close()
    for closed_fn in (
        lambda: sess_f2.set_port_positions({"p0": (10e-6, 15e-6, 5e-6)}),
        lambda: sess_f2.set_controls(drag={"f0": 1.0}),
        lambda: sess_f2.set_propulsion_couplings({}),
        lambda: sess_f2.map_port_positions({"p0": (10e-6, 15e-6, 5e-6)}),
        lambda: sess_f2.field_readout(),
        lambda: sess_f2.sample_field_at(),
        lambda: sess_f2.extents_readout(),
        lambda: sess_f2.propulsion_readout(),
    ):
        with pytest.raises(ConfigError, match="live_session_closed"):
            closed_fn()


def test_host_observe_single_evaluate_empty_fastpath_and_coupled_fixed_point(monkeypatch):
    """Item 5 #1 and #2 (host-only, ~0.2 s):
    - overdamped_rotor.solve_coupled breaks early only at exact IEEE-754 bitwise fixed point,
      matching an unbroken 24-iteration loop to 0 ULP on every CoupledRoot field;
    - surface_pump_v3.observe_history invokes transporter._evaluate once (not twice) per row,
      reusing it bitwise and never returning stale values if an input array is mutated in place;
    - empty-window observe_history returns exact (0, *shape)/dtype Observations from the cached
      schema without invoking transporter._evaluate."""
    from cells.laws.cycles import ion_rotary_serial
    from cells.laws.mechanics import overdamped_rotor as rotor_law

    r_diag, r_off = 0.151965111605, -0.005838638395
    r_mat = [[r_diag if i == j else r_off for j in range(5)] for i in range(5)]
    pops5 = [
        dict(
            id=f"m{i}",
            host="membrane_0",
            law=ion_rotary_serial.DECLARED_ID,
            orientation={"N": "a"},
            capacity_fmol_s=3.612854493341793e-5,
            roles={"ion": "X"},
            parameters={
                "steps_per_turn": 60,
                "intermediate_energy_kT": 3.200827785449053,
                "inhibition_k_mM": 6.705810166865249e-4,
            },
            held_rows=[],
            one_way=True,
        )
        for i in range(5)
    ]
    rotors5 = [shaft(f"r{i}", f"m{i}", (r_diag, "rad_per_s"), 1) for i in range(5)]
    raw5 = rotor_world(
        pops5,
        rotors5,
        [torque("r0", (0.0, -308.734553))],
        end=0.004,
        x=(3.981069147e-5, 1.0e-4),
    )
    raw5["model"]["temperature_K"] = 310.15
    raw5["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
        dict(
            id="coupled_5",
            rotors=[f"r{i}" for i in range(5)],
            resistance=dict(per="rad_per_s", matrix=r_mat),
        )
    ]
    spec5 = parse_spec(raw5)
    _, state5, p5, ctrl5 = start(spec5)
    impl5 = get_model(spec5.model)

    # 1. Host solve_coupled bitwise parity against forced 24-iteration _loop (both early-break and
    #    general asymmetric drives).
    r_tilde = np.asarray(r_mat, dtype=np.float64)
    active = np.ones(5, dtype=bool)
    eval_calls = 0

    def motor(w):
        nonlocal eval_calls
        eval_calls += 1
        plus = np.exp(-0.5 * w)
        minus = np.exp(0.5 * w - 1.2)
        return plus, minus, plus - minus, 0.5 * (plus + minus)

    def ref_24(w0_vec):
        w_ref = np.zeros(5, dtype=np.float64)
        eye = np.eye(5, dtype=np.float64)
        for _ in range(rotor_law.COUPLED_NEWTON_STEPS):
            _, _, j_net, d_neg = motor(w_ref)
            f = w_ref - w0_vec - r_tilde @ j_net
            jac = eye + r_tilde * d_neg[None, :]
            dw = -np.linalg.solve(jac, f)
            max_dw = np.max(np.abs(dw))
            if max_dw > rotor_law.COUPLED_MAX_STEP:
                dw = dw * (rotor_law.COUPLED_MAX_STEP / max_dw)
            f_norm = np.sum(f * f)
            best_w, best_norm = w_ref, f_norm
            for alpha in (0.0625, 0.125, 0.25, 0.5, 1.0):
                cand = w_ref + alpha * dw
                _, _, jc, _ = motor(cand)
                fc = cand - w0_vec - r_tilde @ jc
                cn = np.sum(fc * fc)
                if np.all(np.isfinite(cand)) and np.isfinite(cn) and cn <= f_norm:
                    best_w, best_norm = cand, cn
            w_ref = best_w if best_norm <= f_norm else w_ref
        p_ref, m_ref, j_ref, d_ref = motor(w_ref)
        return rotor_law.CoupledRoot(
            j_ref, w_ref, p_ref, m_ref, d_ref, w_ref - w0_vec - r_tilde @ j_ref, r_tilde
        )

    saw_early_break = False
    for w0_vec in (
        np.zeros(5, dtype=np.float64),
        np.array([0.5, -0.2, 0.1, -0.3, 0.4], dtype=np.float64),
    ):
        eval_calls = 0
        got_root = rotor_law.solve_coupled(motor, w0_vec, r_tilde, np.zeros(5), active, xp=np)
        if eval_calls < rotor_law.COUPLED_NEWTON_STEPS * 6 + 1:
            saw_early_break = True
        for a, b in zip(got_root, ref_24(w0_vec), strict=True):
            assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    assert saw_early_break

    # 2. Single transporter._evaluate per observed row + empty-window fast-path.
    t1 = np.array([0.0], dtype=np.float64)
    hist1 = impl5.STATE_TYPE(*(np.asarray(v)[None] for v in state5))
    orig_eval = transporter._evaluate
    calls = 0

    def counted_eval(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_eval(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(transporter, "_evaluate", counted_eval)
        obs1 = impl5.observe_history(t1, hist1, p5, t1, spec5)
        assert calls == 1
        calls = 0
        obs0 = impl5.observe_history(t1, hist1, p5, np.array([], dtype=np.float64), spec5)
        assert calls == 0
    for k, v1 in vars(obs1).items():
        v0 = getattr(obs0, k)
        assert v0.shape == (0, *v1.shape[1:]) and v0.dtype == v1.dtype

    # Round 2 regression: explicit non-float64 controls must NOT pollute the empty-window schema cache.
    from cells.models import surface_pump_v3 as v3_mod

    v3_mod._EMPTY_OBS_SCHEMA_CACHE.clear()
    int_ctrl = type(ctrl5)(*(np.asarray(v, dtype=np.int64)[None] for v in ctrl5))
    obs_int = impl5.observe_history(t1, hist1, p5, t1, spec5, controls=int_ctrl)
    assert obs_int.membrane_availability.dtype == np.int64
    obs0_after = impl5.observe_history(t1, hist1, p5, np.array([], dtype=np.float64), spec5)
    assert obs0_after.membrane_availability.dtype == np.float64
    for k, v1 in vars(obs1).items():
        assert getattr(obs0_after, k).dtype == v1.dtype

    # 3. Direct uncached transporter.readouts matches observe_history bitwise & detects edits.
    volts = np.array(
        [float(obs1.cell_potential_V[0, 0]), float(obs1.extracellular_potential_V[0, 0])]
    )
    transporter._HOST_EVAL_LOCAL.last = None
    direct_cols = transporter.readouts(state5, state5, volts, ctrl5, p5, xp=np)
    assert direct_cols[-2].tobytes() == obs1.rotor_speed_rad_s[0].tobytes()
    assert direct_cols[-1].tobytes() == obs1.rotor_population_torque_pN_nm[0].tobytes()
    # Mutating potentials in-place after rates() must miss the host eval cache.
    volts_mut = volts.copy()
    transporter.rates(state5, volts_mut, ctrl5, p5, xp=np)
    volts_mut[0] -= 0.05
    after_mut = transporter.readouts(state5, state5, volts_mut, ctrl5, p5, xp=np)
    transporter._HOST_EVAL_LOCAL.last = None
    fresh_mut = transporter.readouts(state5, state5, volts_mut, ctrl5, p5, xp=np)
    for a, b in zip(after_mut, fresh_mut, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    assert after_mut[-2].tobytes() != direct_cols[-2].tobytes()
    # Finding 14 regression: mutating returned cycle_count derivative in place must NOT alias
    # _HOST_EVAL_LOCAL or corrupt the next independent host readout.
    transporter._HOST_EVAL_LOCAL.last = None
    kr5 = transporter.rates(state5, volts, ctrl5, p5, xp=np)
    assert not transporter._HOST_EVAL_LOCAL.last[1].j.flags.writeable
    kr5.derivatives["cycle_count"] *= 2.0
    after_deriv_mut = transporter.readouts(state5, state5, volts, ctrl5, p5, xp=np)
    for a, b in zip(after_deriv_mut, direct_cols, strict=True):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()


def test_live_session_padded_dev_input_cache_and_vectorized_segment_times():
    """LiveMotorSession Phase 2 prep caches match uncached _build_controls_batch + np.pad bit
    for bit across padded/full chunks, single/multi-regime intervals, unchanged/updated overlays,
    and vectorized _segment_times (no XLA rollout compile)."""
    from cells.execution.live_session import LiveMotorSession
    from cells.execution.windows import WindowPolicy
    from cells.laws.cycles import ion_rotary_serial

    r_diag, r_off = 0.151965111605, -0.005838638395
    r_mat = [[r_diag if i == j else r_off for j in range(5)] for i in range(5)]
    r_mat2 = [[1.5 * r_diag if i == j else 0.5 * r_off for j in range(5)] for i in range(5)]
    pops5 = [
        dict(
            id=f"m{i}",
            host="membrane_0",
            law=ion_rotary_serial.DECLARED_ID,
            orientation={"N": "a"},
            capacity_fmol_s=3.612854493341793e-5,
            roles={"ion": "X"},
            parameters={
                "steps_per_turn": 60,
                "intermediate_energy_kT": 3.200827785449053,
                "inhibition_k_mM": 6.705810166865249e-4,
            },
            held_rows=[],
            one_way=True,
        )
        for i in range(5)
    ]
    rotors5 = [shaft(f"r{i}", f"m{i}", (r_diag, "rad_per_s"), 1) for i in range(5)]
    raw = rotor_world(
        pops5,
        rotors5,
        [torque("r0", (0.0, 0.0))],
        end=0.01,
        x=(3.981069147e-5, 1.0e-4),
    )
    raw["model"]["temperature_K"] = 310.15
    raw["model"][transporter.MODEL_KEY][transporter.ROTOR_COUPLINGS_KEY] = [
        dict(
            id="coupled_5",
            rotors=[f"r{i}" for i in range(5)],
            resistance=dict(per="rad_per_s", matrix=r_mat),
        )
    ]
    raw["experiment"]["membrane_controls"][0]["schedule"].append(
        {"time": 0.005, "availability": 0.5}
    )
    spec = parse_spec(raw)
    dt = spec.execution.dt

    with LiveMotorSession(spec, policy=WindowPolicy(8, "checkpoints", "host")) as sess:
        # Vectorized _segment_times (no base breakpoint inside) & multi-breakpoint path.
        for t_mark in (3 * dt, 3.37 * dt, 0.007):
            t_app, seg_t, seg_s, _ = sess._segment_times(t_mark)
            nominal = sess._base_grid.last_nominal + 1
            nom_pts = [k * dt for k in range(nominal) if 0.0 < k * dt < t_app]
            base_pts = [float(b) for b in sess._base_clock if 0.0 < float(b) < t_app]
            ref_t = np.asarray(sorted({0.0, *nom_pts, *base_pts, t_app}), dtype=np.float64)
            assert seg_t.tobytes() == ref_t.tobytes()
            assert seg_s.tobytes() == np.diff(ref_t).tobytes()

        def assert_matches_uncached(t_starts, steps, width):
            real = len(steps)
            pad = width - real
            ref_en = np.arange(width) < real
            ref_st = np.pad(steps, (0, pad))
            ref_batch = sess._build_controls_batch(t_starts)
            ref_ctrl = type(ref_batch)(
                *(np.pad(v, ((0, pad), *((0, 0) for _ in v.shape[1:]))) for v in ref_batch)
            )
            got_st, got_ctrl, got_en = sess._prepare_chunk_dev_inputs(t_starts, steps, real, width)
            assert np.asarray(got_en).tobytes() == ref_en.tobytes()
            assert np.asarray(got_st).tobytes() == ref_st.tobytes()
            for a, b in zip(got_ctrl, ref_ctrl, strict=True):
                aa, bb = np.asarray(a), np.asarray(b)
                assert aa.shape == bb.shape and aa.dtype == bb.dtype
                assert aa.tobytes() == bb.tobytes()
            return got_ctrl

        # Padded single-regime chunk, repeated call (cache hit), full chunk, and overlay switch.
        t_pad = np.arange(5, dtype=np.float64) * dt
        s_pad = np.full(5, dt, dtype=np.float64)
        c1 = assert_matches_uncached(t_pad, s_pad, 8)
        c2 = assert_matches_uncached(t_pad, s_pad, 8)
        assert all(a is b for a, b in zip(c1, c2, strict=True))

        # Full chunk (padding == 0) + multi-regime chunk straddling t=0.005.
        t_full = np.arange(8, dtype=np.float64) * dt
        assert_matches_uncached(t_full, np.full(8, dt, dtype=np.float64), 8)
        t_cross = np.array([0.004, 0.0045, 0.005, 0.0055, 0.006], dtype=np.float64)
        assert_matches_uncached(t_cross, np.full(5, 0.0005, dtype=np.float64), 8)

        # Updating rotor controls refreshes changed overlay leaves while preserving unchanged ones.
        sess.set_rotor_controls(
            directions={f"r{i}": (-1 if i % 2 else 1) for i in range(5)},
            coupling_resistance={"coupled_5": r_mat2},
        )
        c3 = assert_matches_uncached(t_pad, s_pad, 8)
        assert c3.membrane is c1.membrane  # Unchanged base leaf reused from device cache.
        assert c3.rotor_direction is not c1.rotor_direction
        with pytest.raises(ValueError, match="window_width"):
            sess._prepare_chunk_dev_inputs(t_pad, s_pad, 5, 12)
    assert not sess._enabled_cache
    assert not sess._base_dev_leaves_cache
    assert not sess._overlay_dev_cache



