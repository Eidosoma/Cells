"""Seam D: one heat booking per mover class (docs/CORE_SEAMS_DESIGN.md §6.1-6.2; the lead's rulings
of 18 and 19 November 2026: D's plan, the classes (b), "stored" a level, the water and replacement
families booking what is picked). Host-side claims; the booking probe's runs are in
test_heat_bookings_probe.py, the booked heat's form in test_heat_bookings_formula.py:
- the key's parse, round trip and default (omitted, so no fingerprint or structure moves), and its
  refusals: junctions, the tableau listed, a class that admits nothing, RK4, and a caller that
  checks @3 without its structure;
- the faces' exact booking (cells.heat.exact_free_energy_heat@1, D280) refuses a face that carries a charged
  row, touches a held bath, or carries a row another mover moves in the step (version 1's scope);
- the exact charged booking on @3's membranes, channels and Na/K pumps (FR-59's landing 1, D430)
  refuses a row another mover also moves (an unpicked class, a calcium pump, a junction or a face),
  N2, every composite operator (the lead's ruling L3) and the water family, and its pick on the
  calcium pumps; an admitted world carries the recorded excess, a world without the pick today's
  types;
- the dissipation check and the run view read declared energy roles, with today's suffix rule as
  the default.
"""

import copy
import dataclasses
import math

import jax
import numpy as np
import pytest

from cells.definitions import surface_pump_v3_spec as spec3
from cells.definitions.specs import ConfigError, parse_spec
from cells.laws.electrochemistry import F, R
from cells.models import surface_pump_v3
from cells.registry import kind_registry
from cells.registry.models import get_model
from validation.empty_pool_transport import worlds as pool_worlds
from validation.tissue import pump_water_fixtures as water_fixtures
from validation.tissue import secreted_species_fixtures as sfx
from validation.tissue import surface_pump_v2_fixtures as calcium_fixtures
from validation.tissue import surface_pump_v3_fixtures as fx

TRAPEZOID = spec3.TRAPEZOID_JUNCTION_HEAT
EXACT = spec3.EXACT_FREE_ENERGY_HEAT
SOLVER = "cells.solver.imex_ars222_face_electromigration@1"
DISSIPATION_REFUSAL = "dissipation cannot be negative or decrease"

# The booking probe's world (STEP0 §5.1): P_Na puts the GHK rest 20 mV above E_K.
T = fx.HEREDITY_TEMPERATURE_K
_, NA_I, K_I, M_I, _ = fx.HEREDITY_STATES["H"]
NA_O, K_O = fx.HEREDITY_BATH_mM["Na"], fx.HEREDITY_BATH_mM["K"]
P_K = 1e-9  # m/s
RT_F = R * T / F
E_K = RT_F * math.log(K_O / K_I)
V_REST = E_K + 0.020
_X = math.exp(V_REST / RT_F)
P_NA = P_K * (_X * K_I - K_O) / (NA_O - _X * NA_I)
CROSSING, CONTROL = E_K - 0.015, E_K + 0.010  # The two arms' starting voltages (V).
RUNG = 0.03  # dt G/C at which the tableau's crossing step was refused (STEP0 §6.1, step 22).


CROSSED_STEPS = 30  # Past the crossing step at RUNG (STEP0 §6.1: step 22).


def _ghk_current_A(v):
    total = 0.0
    for p, ci, co in ((P_K, K_I, K_O), (P_NA, NA_I, NA_O)):
        x = v / RT_F
        flux = p * fx.HEREDITY_AREA_M2 * x * (ci - co * math.exp(-x)) / (1 - math.exp(-x))
        total += F * flux
    return total


def _g_over_c():
    h = 1e-6
    slope = (_ghk_current_A(V_REST + h) - _ghk_current_A(V_REST - h)) / (2 * h)
    return slope / fx.HEREDITY_CAPACITANCE_F


def probe_world(v0, *, bookings=None, rung=RUNG, steps=None):
    """STEP0's booking world at one rung: the heredity cell, its pump and gated populations
    removed, its patch's own permeabilities zeroed, and the two leaks. steps: STEP0's five
    relaxation times by default; CROSSED_STEPS runs just past the crossing."""
    dt = rung / _g_over_c()
    steps = max(8, math.ceil(5 / rung)) if steps is None else steps
    raw = fx.heredity_cells(
        [(v0, NA_I, K_I, M_I)],
        dt=dt,
        end_time=steps * dt,
        solver=SOLVER,
        observation_times=[k * dt for k in range(steps + 1)],
    )
    m = raw["model"]
    m["membranes"][0]["pump"] = None
    m["membranes"][0]["permeability_m_per_s"] = {
        s: 0.0 for s in m["membranes"][0]["permeability_m_per_s"]
    }
    m["channels"] = [
        fx.channel("kleak", 0, spec3.KLEAK_LAW_ID, "K", P_K, 1.0, []),
        fx.channel("naleak", 0, spec3.NALEAK_LAW_ID, "Na", P_NA, 1.0, []),
    ]
    e = raw["experiment"]
    e["pump_controls"] = []
    e["channel_controls"] = [
        dict(channel_id=c, schedule=[dict(time=0.0, availability=1.0)]) for c in ("kleak", "naleak")
    ]
    raw["execution"]["channel_capacity"] = 2
    raw["execution"]["max_steps"] = steps + 8
    if bookings is not None:
        m[spec3.HEAT_BOOKINGS_KEY] = dict(bookings)
    return raw


FACE_RATE = 1.0  # 1/s: each node's exchange rate through the face, D A / (L V) at V = 1 pL.


def face_world(low_mM=sfx.TRACE_mM, bookings=None, *, steps=5):
    """The faces' booking world (D280): two 1 pL outside nodes joined by one face that diffuses
    the neutral inventory row S at FACE_RATE, S at 1 mM in n1 and at low_mM elsewhere (its trace
    by default), as cells.model.resolved_pump_tissue@3 itself: the fixture's composite has no operators."""
    area, length = 1e-10, 1e-5
    rest = {} if low_mM == sfx.TRACE_mM else dict(n2=low_mM, cell_0=low_mM, bath=low_mM)
    raw = sfx.world(
        nodes=(("n1", 1.0), ("n2", 1.0)),
        contacts=(("contact_1", "cell_0", "n1"), ("contact_2", "cell_0", "n2")),
        faces=(("face_12", "n1", "n2", area, length),),
        dt=1e-3,
        end=1e-3 * steps,
        observation_times=[0.0, 1e-3 * steps],
        diffusivity=FACE_RATE * length * 1e-15 / area,
        concentrations_mM={"n1": 1.0, **rest},
    )
    m = raw["model"]
    assert m.pop("operators") == []
    m["id"] = m.pop("inner_model")
    if bookings is not None:
        m[spec3.HEAT_BOOKINGS_KEY] = dict(bookings)
    return raw


def _clear_compiled():
    """A fresh trace: compiled steps are cached by structure (surface_pump_v3._implementation)."""
    jax.clear_caches()
    surface_pump_v3._implementation.cache_clear()


def test_the_default_is_omitted_and_the_key_round_trips():
    plain = parse_spec(probe_world(CROSSING))
    assert plain.model.heat_bookings == ()
    assert spec3.HEAT_BOOKINGS_KEY not in spec3.to_dict(plain)["model"]
    assert surface_pump_v3.structure(plain.model).heat_bookings == ()
    booked = parse_spec(probe_world(CROSSING, bookings={"pumps": TRAPEZOID, "channels": TRAPEZOID}))
    assert booked.model.heat_bookings == (("channels", TRAPEZOID), ("pumps", TRAPEZOID))
    written = spec3.to_dict(booked)
    assert written["model"][spec3.HEAT_BOOKINGS_KEY] == {"channels": TRAPEZOID, "pumps": TRAPEZOID}
    assert parse_spec(written).model == booked.model
    assert surface_pump_v3.structure(booked.model).heat_bookings == booked.model.heat_bookings
    assert surface_pump_v3.trapezoid_fields(surface_pump_v3.structure(booked.model)) == (
        "channel_dissipated_energy_pJ",
        "pump_dissipated_energy_pJ",
    )


@pytest.mark.parametrize(
    "bookings,message",
    [
        ({"junctions": TRAPEZOID}, "junction_heat_booking, not heat_bookings"),
        ({"channels": "explicit_tableau"}, "the tableau .* is the default"),
        (  # FR-59, Q3 (a): the calcium cycle is outside version 1.
            {"calcium_pumps": "cells.heat.exact_free_energy_heat@1"},
            "calcium_pumps admit cells.heat.trapezoid_nonnegative@1 beyond the tableau",
        ),
        ({"walls": TRAPEZOID}, "neither one of @3's own mover classes"),
        ({"channels": 1}, "maps mover classes to booking IDs"),
        (
            {"faces": TRAPEZOID},
            "faces admit cells.heat.exact_free_energy_heat@1 beyond the tableau",
        ),
    ],
)
def test_heat_bookings_refusals(bookings, message):
    with pytest.raises(ConfigError, match=message):
        parse_spec(probe_world(CROSSING, bookings=bookings))


def _charged_face_row(raw):
    raw["model"]["faces"][0]["diffusivity_m2_per_s"]["Na"] = 1e-10


def _membrane_also_moves(raw):
    patch = next(p for p in raw["model"]["membranes"] if p["id"] == "contact_2")
    patch["permeability_m_per_s"][sfx.SPECIES] = 1e-9


def _face_to_the_bath(raw):
    face = dict(raw["model"]["faces"][0], id="face_2b", sender="n2", receiver="bath")
    raw["model"]["faces"].append(face)
    raw["execution"]["face_capacity"] = 2


@pytest.mark.parametrize(
    "edit,message",
    [
        (
            _charged_face_row,
            "carries the charged row Na; cells.heat.exact_free_energy_heat@1 books neutral",
        ),
        (_membrane_also_moves, "which membrane contact_2 also moves in the step"),
        (_face_to_the_bath, "carries S to the held bath bath; .* between finite nodes"),
    ],
)
def test_the_faces_exact_booking_refuses_rows_outside_its_scope(edit, message):
    raw = face_world(bookings={"faces": EXACT})
    edit(raw)
    with pytest.raises(ConfigError, match=message):
        parse_spec(raw)
    raw["model"].pop(spec3.HEAT_BOOKINGS_KEY)  # The same world books the tableau without it.
    parse_spec(raw)


# ------------------------------------------------------------------ FR-59: exact charged booking


def charged_world(**kw):
    """FR-59's bath world (validation/empty_pool_transport/worlds.py): a cell, a finite pool at a
    trace of potassium and a held bath at +20 mV, with the Na/K pump, a Cl route and K and Na leak
    populations, exact for membranes, channels and pumps."""
    return pool_worlds.cell_pool(
        1e-15, bath=True, phi_b=0.02, bookings=pool_worlds.EXACT_PICKS, **kw
    )


def _channels_unpicked(raw):  # The leak populations' rows meet the exact pump's at the cell.
    raw["model"]["heat_bookings"] = {"membranes": EXACT, "pumps": EXACT}


def _calcium_pump(raw):  # Ca through the patch's own route and its calcium pump.
    m = raw["model"]
    m["species"].append(dict(id="Ca", valence=2))
    for owner, mM in ((m["cells"][0], 1e-4), *((node, 2.0) for node in m["extracellular"])):
        owner["initial_amount_fmol"]["Ca"] = mM  # 1 pL.
        owner["fixed_charge_equivalent_fmol"] -= 2 * mM
    for patch in m["membranes"]:
        patch["permeability_m_per_s"]["Ca"] = 0.0
    m["membranes"][0]["permeability_m_per_s"]["Ca"] = 1e-11
    m["membranes"][0]["calcium_pump"] = calcium_fixtures.calcium_pump(0)
    raw["experiment"]["calcium_pump_controls"] = [
        dict(pump_id="calcium_pump_0", schedule=[dict(time=0.0, availability=1.0)])
    ]
    raw["execution"]["material_balance_atol_fmol"]["Ca"] = 1e-10


def _junction(raw):  # A second cell on the bath, joined to the first by a junction moving K.
    from cells.laws.junctions import junction_gate

    m, e, x = raw["model"], raw["experiment"], raw["execution"]
    q = pool_worlds.CAPACITANCE_F * pool_worlds.VOLTAGE_V
    cell = copy.deepcopy(m["cells"][0])
    amounts = cell["initial_amount_fmol"]
    cell.update(
        id="cell_b",
        initial_charge_C=q,
        fixed_charge_equivalent_fmol=q / pool_worlds.CHARGE_PER_FMOL
        - math.fsum(z * amounts[s] for s, z in pool_worlds.VALENCE.items()),
    )
    m["cells"].append(cell)
    wall = dict(m["membranes"][1], id="wall_b", inside="cell_b")
    wall["permeability_m_per_s"] = dict(Na=0.0, K=0.0, Cl=0.0)
    m["membranes"].append(wall)
    params = junction_gate.Parameters(0.015, 0.1)
    m["junctions"] = [
        dict(
            id="gap", sender="cell", receiver="cell_b", area_m2=1e-11,
            permeability_m_per_s=dict(Na=0.0, K=1e-9, Cl=0.0), law="cells.route.constant_field@1",
            gate=dict(law=junction_gate.LAW_ID, threshold_voltage_V=0.015,
                      minimum_open_fraction=0.1,
                      initial_gate=float(junction_gate.kinetics(0.0, params, xp=np).target)),
        )
    ]  # fmt: skip
    always = [dict(time=0.0, availability=1.0)]
    e["membrane_controls"].append(dict(membrane_id="wall_b", schedule=always))
    e["junction_controls"] = [dict(junction_id="gap", schedule=copy.deepcopy(always))]
    x.update(capacity=2, edge_capacity=1, membrane_capacity=3)


def _face(raw):  # A face from the pool to the bath carrying K.
    raw["model"]["faces"] = [
        dict(id="drain", sender="pool", receiver="bath", area_m2=1e-10, length_m=1e-5,
             diffusivity_m2_per_s=dict(Na=0.0, K=1e-12, Cl=0.0),
             law="cells.route.logmean_electrodiffusion@1")
    ]  # fmt: skip
    raw["execution"]["face_capacity"] = 1


def _n2(raw):
    raw["execution"]["solver"] = "cells.solver.imex_ars222_implicit_conductances@1"


ROWS = "version 1 books rows that exact-booked movers alone move in the step"


@pytest.mark.parametrize(
    "edit,message",
    [
        (_channels_unpicked, f"channel na_leak moves Na at cell, which pump patch .*{ROWS}"),
        (_calcium_pump, f"calcium pump patch moves Ca at cell, which membrane patch .*{ROWS}"),
        (_junction, f"junction gap moves K at cell, which channel k_leak .*{ROWS}"),
        (_face, f"face drain moves K at pool, which pump patch .*{ROWS}"),
        (_n2, "runs on the plain IMEX tableaux in version 1, not under N2"),
    ],
)
def test_the_exact_charged_booking_refuses_what_lies_outside_its_scope(edit, message):
    raw = charged_world()
    edit(raw)
    with pytest.raises(ConfigError, match=message):
        parse_spec(raw)
    raw["model"].pop(spec3.HEAT_BOOKINGS_KEY)  # The same world books the tableau without it.
    parse_spec(raw)


def _kinds_world():  # The passive routes' closed pair (a declared kind), picking the booking.
    from tests.unit.test_passive_routes_kind import closed_pair

    raw = closed_pair()
    raw["model"][spec3.HEAT_BOOKINGS_KEY] = dict(pool_worlds.EXACT_PICKS)
    return raw


def _forms_world():  # A forms face's world (the rapid-binding world's), picking the booking.
    from tests.unit import test_rapid_binding_world as rapid

    raw = rapid.face_world(rapid.FORMS, floating=True)
    raw["model"][spec3.HEAT_BOOKINGS_KEY] = dict(pool_worlds.EXACT_PICKS)
    return raw


@pytest.mark.parametrize(
    "build,message",
    [
        (_kinds_world, "refuses declared kinds .* in version 1"),
        (_forms_world, "refuses forms faces .* in version 1"),
    ],
)
def test_the_exact_charged_booking_refuses_declared_kinds_and_forms_faces(build, message):
    """D327: a kind's stage read or closure, or a binder's forms on a forms face, can make the free
    amounts differ from the stored totals the shares read; both are refused by name in version 1,
    and each world parses without the pick."""
    raw = build()
    with pytest.raises(ConfigError, match=message):
        parse_spec(raw)
    raw["model"].pop(spec3.HEAT_BOOKINGS_KEY)
    parse_spec(raw)


def test_the_exact_charged_booking_runs_beside_no_operator_and_no_fixed_family():
    """The lead's ruling L3 (D430): the composite refuses every operator beside the booking, and the
    water family, whose fixed fields drop the recorded excess, refuses the booking itself. The
    composite with no operator is admitted, and two of its host steps pass its host checks."""
    from cells.definitions import pump_composite_spec as cs

    family = water_fixtures.with_water(water_fixtures.heredity_cell("D", end_time=0.01))
    family["model"][spec3.HEAT_BOOKINGS_KEY] = dict(pool_worlds.EXACT_PICKS)
    with pytest.raises(ConfigError, match="does not run cells.heat.exact_free_energy_heat@1 on"):
        parse_spec(family)
    composite = cs.frozen_definition(family)
    with pytest.raises(ConfigError, match="is refused beside cells.heat.exact_free_energy_heat@1"):
        parse_spec(composite)
    alone = parse_spec(cs.frozen_definition(charged_world(steps=2)))
    assert alone.model.heat_bookings == tuple(sorted(pool_worlds.EXACT_PICKS.items()))
    from cells.execution.schedule import control_values
    from validation.empty_pool_transport.d327_probe import host_step

    model = get_model(alone.model)  # D327's check: two host steps, the composite's host checks.
    state, p = model.initial_values(alone)
    controls = control_values(alone, [0.0])
    control = type(controls)(*(v[0] for v in controls))
    rows = [state]
    for _ in range(2):
        state, valid = host_step(model, state, alone.execution.dt, control, p)
        assert bool(valid)
        rows.append(state)
    history = model.STATE_TYPE(*(np.stack(v) for v in zip(*rows, strict=True)))
    model.check_values(history, alone, steps=np.arange(3))
    assert not np.any(np.asarray(history.exact_heat_excess_pJ))


def test_the_exact_charged_booking_binds_x2_and_refuses_the_projective_mode_and_batch_paths():
    """D327: X2 binds beside the booking, which holds a step whose recorded excess changes (the
    lead's ruling (a); its rows are in test_step_doubled_energy_windows.py); the projective mode is
    refused at its parse; a batch, vector windows included, at its parse."""
    from cells.execution import batch
    from validation.empty_pool_transport import d327_probe

    raw = charged_world()
    raw["execution"]["energy_check"] = copy.deepcopy(d327_probe.X2)
    spec = parse_spec(raw)
    state, _ = get_model(spec.model).initial_values(spec)
    assert hasattr(state, surface_pump_v3.EXACT_EXCESS)
    raw = charged_world()
    raw["execution"]["projective"] = copy.deepcopy(d327_probe.PROJECTIVE)
    with pytest.raises(ConfigError, match="execution.projective refuses cells.heat.exact_free"):
        parse_spec(raw)
    data = dict(
        schema_version=1, kind="independent_worlds",
        worlds=[dict(world_id=1, simulation=charged_world())],
        execution=dict(mapping="lax_map", max_worlds=1, max_padded_steps=10**6,
                       max_working_bytes=2**33),
    )  # fmt: skip
    with pytest.raises(ConfigError, match="runs on the scalar runner and its windows in version 1"):
        batch.parse_batch(data)


def test_the_exact_charged_booking_carries_its_recorded_excess_only_where_picked():
    spec = parse_spec(charged_world())
    model = get_model(spec.model)
    assert surface_pump_v3.exact_patches(model.structure)
    assert surface_pump_v3.exact_patch_picks(spec.model.heat_bookings) == (
        "channels",
        "membranes",
        "pumps",
    )
    state, _ = model.initial_values(spec)
    excess = getattr(state, surface_pump_v3.EXACT_EXCESS)
    assert excess.shape == state.membrane_dissipated_energy_pJ.shape and not np.any(excess)
    assert surface_pump_v3.EXACT_EXCESS in model.OBSERVATION_FIELDS
    assert model.RECORD_KINDS[surface_pump_v3.EXACT_EXCESS] == "cumulative"
    assert surface_pump_v3.EXACT_EXCESS not in surface_pump_v3.dissipation_fields(model.structure)
    plain = charged_world()
    plain["model"].pop(spec3.HEAT_BOOKINGS_KEY)
    structure = surface_pump_v3.structure(parse_spec(plain).model)
    assert not surface_pump_v3.exact_patches(structure)
    assert surface_pump_v3.kind_types(structure) is surface_pump_v3.TODAYS_TYPES  # D148.
    trapezoid = parse_spec(probe_world(CROSSING, bookings={"channels": TRAPEZOID}))
    assert not surface_pump_v3.exact_patches(surface_pump_v3.structure(trapezoid.model))


def test_rk4_refuses_a_booking():
    raw = probe_world(CROSSING, bookings={"channels": TRAPEZOID})
    raw["execution"]["solver"] = "rk4"
    with pytest.raises(ConfigError, match="requires an IMEX solver"):
        parse_spec(raw)


def test_a_caller_without_the_structure_refuses_a_booking_rather_than_ignore_it():
    spec = parse_spec(probe_world(CROSSING, bookings={"channels": TRAPEZOID}))
    surface_pump_v3.check_definition(spec, structure=surface_pump_v3.structure(spec.model))
    with pytest.raises(ConfigError, match="runs @3 without one"):
        surface_pump_v3.check_definition(spec)


# ------------------------------------------------------------------ declared monotonicity


def test_the_dissipation_check_reads_declared_roles_with_the_suffix_rule_by_default():
    from cells.kinds import passive_routes
    from tests.unit.test_passive_routes_kind import closed_pair

    spec = parse_spec(closed_pair())
    structure = surface_pump_v3.structure(spec.model)
    fields = surface_pump_v3.dissipation_fields(structure)
    suffixed = tuple(
        k
        for k in surface_pump_v3.kind_types(structure).STATE_AXES
        if k.endswith("_dissipated_energy_pJ")
    )
    assert fields == suffixed and "passive_dissipated_energy_pJ" in fields  # Today's rule.
    declared = dataclasses.replace(
        passive_routes.PASSIVE_ROUTES,
        energy_roles={"passive_dissipated_energy_pJ": kind_registry.EnergyRole("heat", False)},
    )
    registry = kind_registry.KindRegistry()  # The world declares the passive routes alone.
    registry.register(declared)
    with kind_registry.scope(registry):
        structure = surface_pump_v3.structure(spec.model)
        fields = surface_pump_v3.dissipation_fields(structure)
    assert "passive_dissipated_energy_pJ" not in fields  # Declared heat, not monotone.
    assert fields == tuple(k for k in suffixed if k != "passive_dissipated_energy_pJ")


def test_the_run_views_monotone_claim_reads_declared_roles(monkeypatch):
    from cells.kinds import passive_routes
    from cells.records import run_view
    from tests.unit.test_passive_routes_kind import closed_pair

    monkeypatch.setattr(run_view, "_engine_source", lambda root=None: None)

    def plan():
        spec = parse_spec(closed_pair())
        _, layout = get_model(spec.model).initial_values(spec)
        return run_view.prepare(spec, run_view.Request(), layout=layout)

    default = plan()
    assert default._monotone("passive_dissipated_energy_pJ")  # Today's suffix rule.
    assert default._monotone("channel_dissipated_energy_pJ")  # @3's own fields keep it.
    declared = dataclasses.replace(
        passive_routes.PASSIVE_ROUTES,
        energy_roles={"passive_dissipated_energy_pJ": kind_registry.EnergyRole("heat", False)},
    )
    registry = kind_registry.KindRegistry()
    registry.register(declared)
    with kind_registry.scope(registry):
        assert not plan()._monotone("passive_dissipated_energy_pJ")  # Declared non-monotone.


# ------------------------------------------------------------------ FR-59 landing 2: empty rows


def empty_world(**kw):
    """FR-59 landing 2's closed-domain bath world: K_o = 0 in the finite pool, exact heat bookings
    and the closed-domain Na/K cycle."""
    return pool_worlds.cell_pool(
        0.0,
        bath=True,
        phi_b=0.02,
        bookings=pool_worlds.EXACT_PICKS,
        pump_law=pool_worlds.NONNEGATIVE_PUMP,
        initially_empty={"pool": ["K"]},
        **kw,
    )


def _unmoved_empty_world(**kw):
    """A valid @3 world with an unmoved initially_empty row and no exact heat bookings, so
    families, operators, projective mode and batch test the initially_empty refusal itself."""
    raw = pool_worlds.cell_pool(0.0, initially_empty={"pool": ["K"]}, **kw)
    raw["model"]["membranes"][0]["pump"] = None
    raw["experiment"]["pump_controls"] = []
    return raw


def _held_zero_bath(raw):
    bath = next(n for n in raw["model"]["extracellular"] if n["id"] == "bath")
    bath["fixed_charge_equivalent_fmol"] += bath["initial_amount_fmol"]["K"]
    bath["initial_amount_fmol"]["K"] = 0.0
    raw["model"]["initially_empty"] = {"bath": ["K"]}
    pool = next(n for n in raw["model"]["extracellular"] if n["id"] == "pool")
    pool["initial_amount_fmol"]["K"] = 5.0
    pool["fixed_charge_equivalent_fmol"] -= 5.0


def _neutral_empty_row(raw):
    m = raw["model"]
    m["species"].append(dict(id="S", valence=0))
    for owner in (*m["cells"], *m["extracellular"]):
        owner["initial_amount_fmol"]["S"] = 0.0 if owner["id"] == "pool" else 1.0
    for patch in m["membranes"]:
        patch["permeability_m_per_s"]["S"] = 0.0
    raw["execution"]["material_balance_atol_fmol"]["S"] = 1e-10
    m["initially_empty"]["pool"].append("S")


def _no_positive_cation(raw):
    pool = next(n for n in raw["model"]["extracellular"] if n["id"] == "pool")
    pool["fixed_charge_equivalent_fmol"] += pool["initial_amount_fmol"]["Na"]
    pool["initial_amount_fmol"]["Na"] = 0.0
    raw["model"]["initially_empty"] = {"pool": ["K", "Na"]}


def _no_positive_anion(raw):
    pool = next(n for n in raw["model"]["extracellular"] if n["id"] == "pool")
    pool["fixed_charge_equivalent_fmol"] -= pool["initial_amount_fmol"]["Cl"]
    pool["initial_amount_fmol"]["Cl"] = 0.0
    raw["model"]["initially_empty"] = {"pool": ["Cl", "K"]}


def _positive_nak_pump(raw):
    raw["model"]["membranes"][0]["pump"]["law"] = pool_worlds.POSITIVE_PUMP


def _empty_ca_with_calcium_pump(raw):
    _calcium_pump(raw)
    m = raw["model"]
    m["membranes"][0]["permeability_m_per_s"]["Ca"] = 0.0
    cell = m["cells"][0]
    cell["fixed_charge_equivalent_fmol"] += 2 * cell["initial_amount_fmol"]["Ca"]
    cell["initial_amount_fmol"]["Ca"] = 0.0
    pool = next(n for n in m["extracellular"] if n["id"] == "pool")
    pool["initial_amount_fmol"]["K"] = 5.0
    pool["fixed_charge_equivalent_fmol"] -= 5.0
    m["initially_empty"] = {"cell": ["Ca"]}


def _unbooked_membrane_empty(raw):
    raw["model"]["membranes"][0]["permeability_m_per_s"]["K"] = 1e-11
    raw["model"]["heat_bookings"] = {"channels": EXACT, "pumps": EXACT}


def _unbooked_channel_empty(raw):
    m = raw["model"]
    m["channels"].append(
        dict(
            id="pool_k_leak",
            membrane_id="patch",
            kinetic_law="cells.channel.kleak_always_open@1",
            max_permeability_m_per_s=1e-11,
            abundance=1.0,
            initial_gate=[],
            permeant_ions=[dict(species_id="K", relative_permeability=1.0)],
        )
    )
    raw["experiment"]["channel_controls"].append(
        dict(channel_id="pool_k_leak", schedule=[dict(time=0.0, availability=1.0)])
    )
    raw["execution"]["channel_capacity"] = len(m["channels"])
    m["heat_bookings"] = {"membranes": EXACT, "pumps": EXACT}


def _unbooked_pump_empty(raw):
    raw["model"]["heat_bookings"] = {"channels": EXACT, "membranes": EXACT}


def _reversal_shift_on_empty(raw):
    m = raw["model"]
    ch = dict(
        id="pool_k_shift",
        membrane_id="patch",
        kinetic_law="cells.channel.kleak_always_open@1",
        max_permeability_m_per_s=1e-11,
        abundance=1.0,
        initial_gate=[],
        permeant_ions=[dict(species_id="K", relative_permeability=1.0)],
        block=copy.deepcopy(pool_worlds.BLOCK),
        voltage_shift={"block": {"reversal_of": "K"}},
    )
    m["channels"].append(ch)
    raw["experiment"]["channel_controls"].append(
        dict(channel_id="pool_k_shift", schedule=[dict(time=0.0, availability=1.0)])
    )
    raw["execution"]["channel_capacity"] = len(m["channels"])


def _rk4_empty(raw):
    raw["model"].pop(spec3.HEAT_BOOKINGS_KEY)
    raw["model"]["membranes"][0]["pump"] = None
    raw["experiment"]["pump_controls"] = []
    raw["execution"]["solver"] = "rk4"


def _tiny_pool_with_k_leak(raw, *, v_pool_pL=1e-6, p_k=1e-11):
    """Shrink the finite pool so L_out = A P_K B(x) / V_pool dominates G/C (~0.5 /s vs ~22 /s)."""
    pool = next(n for n in raw["model"]["extracellular"] if n["id"] == "pool")
    pool["volume_pL"] = v_pool_pL
    pool["initial_amount_fmol"] = dict(Na=145.0 * v_pool_pL, K=0.0, Cl=145.0 * v_pool_pL)
    pool["fixed_charge_equivalent_fmol"] = pool["initial_charge_C"] / pool_worlds.CHARGE_PER_FMOL
    raw["model"]["membranes"][0]["permeability_m_per_s"]["K"] = p_k


def _step_exceeds_empty_bound(raw):
    # V_pool = 1e-6 pL, P_K = 1e-11 m/s -> L_out ~= 22.1 /s; dt = 0.1 s gives dt * L > 2 > 1.
    _tiny_pool_with_k_leak(raw, v_pool_pL=1e-6, p_k=1e-11)
    raw["execution"]["dt"] = 0.1
    raw["experiment"]["end_time"] = 0.1
    raw["experiment"]["observation_times"] = [0.0, 0.1]


@pytest.mark.parametrize(
    "edit,message",
    [
        (
            _held_zero_bath,
            r"initially_empty refuses held bath bath \(K\):.*infinite heat rate.*infinite work"
            r".*mechanism",
        ),
        (_neutral_empty_row, "refuses neutral species S at pool"),
        (_no_positive_cation, "pool has no positive cation row"),
        (_no_positive_anion, "pool has no positive anion row"),
        (_positive_nak_pump, "positive-domain"),
        (_empty_ca_with_calcium_pump, "positive-domain"),
        (_unbooked_membrane_empty, "membranes must be booked under cells.heat.exact_free_energy_heat@1"),
        (_unbooked_channel_empty, "channels must be booked under cells.heat.exact_free_energy_heat@1"),
        (_unbooked_pump_empty, "pumps must be booked under cells.heat.exact_free_energy_heat@1"),
        (_junction, "junction gap sits at a node of a patch touching an initially_empty row"),
        (_face, "face drain sits at a node of a patch touching an initially_empty row"),
        (_reversal_shift_on_empty, "reads the reversal potential of K, which is initially_empty"),
        (_rk4_empty, "initially_empty requires an IMEX solver"),
        (_n2, "initially_empty runs on the plain IMEX tableaux in version 1, not under N2"),
        (_step_exceeds_empty_bound, "exceeds the initially_empty material-rate bound"),
    ],
)
def test_initially_empty_refusals_by_name(edit, message):
    """FR-59 landing 2 (§3.1, §7, §8): every out-of-scope partner, boundary sink, mover law,
    missing booking, solver and step bound is refused by name."""
    raw = empty_world()
    edit(raw)
    with pytest.raises(ConfigError, match=message):
        parse_spec(raw)


def _with_first_cell_empty(raw):
    raw = copy.deepcopy(raw)
    raw["model"].pop(spec3.HEAT_BOOKINGS_KEY, None)
    cell = raw["model"]["cells"][0]
    sp = next(s["id"] for s in raw["model"]["species"] if s["valence"] > 0)
    z = next(s["valence"] for s in raw["model"]["species"] if s["id"] == sp)
    cell["fixed_charge_equivalent_fmol"] += z * cell["initial_amount_fmol"][sp]
    cell["initial_amount_fmol"][sp] = 0.0
    raw["model"]["initially_empty"] = {cell["id"]: [sp]}
    return raw


def test_initially_empty_refuses_kinds_forms_operators_families_projective_batch_and_structureless():
    """FR-59 landing 2: kinds, forms faces, composite operators, water@1, projective mode, batch
    and structureless @3 calls are refused; composite with operators=[] is admitted and passes
    host checks; StepChecks enforces dt * L <= 1."""
    from cells.definitions import pump_composite_spec as cs
    from cells.execution import batch
    from cells.execution.schedule import control_values
    from validation.empty_pool_transport import d327_probe
    from validation.empty_pool_transport.d327_probe import host_step

    with pytest.raises(ConfigError, match="initially_empty refuses declared kinds"):
        parse_spec(_with_first_cell_empty(_kinds_world()))
    with pytest.raises(ConfigError, match="initially_empty refuses forms faces"):
        parse_spec(_with_first_cell_empty(_forms_world()))

    # Water@1 refuses initially_empty itself and nonnegative Na/K pump law itself.
    water_empty = water_fixtures.with_water(_unmoved_empty_world())
    with pytest.raises(ConfigError, match="does not run initially_empty rows"):
        parse_spec(water_empty)
    water_nonneg = water_fixtures.with_water(
        pool_worlds.cell_pool(5.0, pump_law=pool_worlds.NONNEGATIVE_PUMP)
    )
    with pytest.raises(ConfigError, match=f"does not run {pool_worlds.NONNEGATIVE_PUMP}"):
        parse_spec(water_nonneg)

    # Composite refuses any operator beside initially_empty, but admits operators=[].
    with pytest.raises(ConfigError, match="is refused beside initially_empty rows"):
        parse_spec(cs.frozen_definition(water_empty))
    alone = parse_spec(cs.frozen_definition(empty_world(steps=2)))
    assert alone.model.initially_empty == (("pool", "K"),)
    model = get_model(alone.model)
    state, p = model.initial_values(alone)
    controls = control_values(alone, [0.0])
    control = type(controls)(*(v[0] for v in controls))
    rows = [state]
    for _ in range(2):
        state, valid = host_step(model, state, alone.execution.dt, control, p)
        assert bool(valid)
        rows.append(state)
    history = model.STATE_TYPE(*(np.stack(v) for v in zip(*rows, strict=True)))
    model.check_values(history, alone, steps=np.arange(3))
    assert not np.any(np.asarray(history.exact_heat_excess_pJ))

    # Projective mode and batch refuse initially_empty itself (even without exact bookings).
    proj = _unmoved_empty_world()
    proj["execution"]["projective"] = copy.deepcopy(d327_probe.PROJECTIVE)
    with pytest.raises(ConfigError, match="execution.projective refuses initially_empty rows"):
        parse_spec(proj)
    data = dict(
        schema_version=1,
        kind="independent_worlds",
        worlds=[dict(world_id=1, simulation=_unmoved_empty_world())],
        execution=dict(
            mapping="lax_map", max_worlds=1, max_padded_steps=10**6, max_working_bytes=2**33
        ),
    )
    with pytest.raises(ConfigError, match="initially_empty rows run on the scalar runner"):
        batch.parse_batch(data)

    # Structureless calls fail closed for both initially_empty and nonnegative Na/K law.
    spec_empty = parse_spec(_unmoved_empty_world())
    with pytest.raises(ConfigError, match="initially_empty rows run in @3 through its structure"):
        surface_pump_v3.check_definition(spec_empty)
    with pytest.raises(ConfigError, match="initially_empty rows run in @3 through its structure"):
        surface_pump_v3.initial_values(spec_empty)
    spec_pos = parse_spec(pool_worlds.cell_pool(5.0, pump_law=pool_worlds.NONNEGATIVE_PUMP))
    with pytest.raises(ConfigError, match=f"{pool_worlds.NONNEGATIVE_PUMP} runs in @3 through its structure"):
        surface_pump_v3.check_definition(spec_pos)
    with pytest.raises(ConfigError, match=f"{pool_worlds.NONNEGATIVE_PUMP} runs in @3 through its structure"):
        surface_pump_v3.initial_values(spec_pos)

    # StepChecks enforces dt * L <= 1 on dynamically supplied step arrays (G/C ~= 0.5 /s, L ~= 22 /s).
    leak_raw = pool_worlds.cell_pool(
        0.0,
        dt=0.01,
        steps=2,
        bookings=pool_worlds.EXACT_PICKS,
        pump_law=pool_worlds.NONNEGATIVE_PUMP,
        initially_empty={"pool": ["K"]},
    )
    _tiny_pool_with_k_leak(leak_raw, v_pool_pL=1e-6, p_k=1e-11)
    spec_leak = parse_spec(leak_raw)
    m_leak = get_model(spec_leak.model)
    m_leak.check_steps(spec_leak, np.array([0.01]), None)
    with pytest.raises(ConfigError, match="exceeds the initially_empty material-rate bound"):
        m_leak.check_steps(spec_leak, np.array([0.1]), None)


def test_composite_empty_operators_initially_empty_and_check_background_guard():
    """FR-59 landing 2 regression (F1, N1): cells.model.resolved_pump_composite@1 with
    operators=[] and initially_empty (including a CompositeChange schedule step) runs through
    check_steps, runner.timeline, runner.run, plan_windows and run_windowed bitwise equal to
    standalone @3; direct species_registry.check_background admits only exact 0.0 on
    initially_empty rows."""
    from cells.definitions import pump_composite_spec as composite_spec
    from cells.execution import runner
    from cells.execution import windows as exec_windows
    from cells.registry import species_registry

    steps, dt = 2, 1e-3
    raw_v3 = pool_worlds.cell_pool(
        0.0,
        dt=dt,
        steps=steps,
        bath=False,
        leak={"K": 1e-12},
        bookings=pool_worlds.EXACT_PICKS,
        solver=pool_worlds.EULER,
        pump_law=pool_worlds.NONNEGATIVE_PUMP,
        initially_empty={"pool": ["K"]},
        observe_every=1,
    )
    raw_v3["experiment"]["pump_controls"] = [
        {
            "pump_id": "pump",
            "schedule": [
                {"time": 0.0, "availability": 1.0},
                {"time": dt, "availability": 0.5},
            ],
        }
    ]
    raw_comp = composite_spec.frozen_definition(raw_v3)
    assert raw_comp["model"]["id"] == composite_spec.MODEL_ID
    assert raw_comp["model"]["operators"] == []

    spec_v3 = parse_spec(raw_v3)
    spec_comp = parse_spec(raw_comp)
    assert len(spec_comp.experiment.changes) == 2
    assert all(
        isinstance(c, composite_spec.CompositeChange) for c in spec_comp.experiment.changes
    )

    comp_model = get_model(spec_comp.model)
    comp_model.check_steps(spec_comp, np.array([dt]), None)
    # Composite StepChecks enforces empty_row_rate identically to standalone @3.
    v3_checks = get_model(spec_v3.model).bind_step_checks(spec_v3)
    comp_checks = comp_model.inner.bind_step_checks(spec_comp)
    assert comp_checks.empty_row_rate == v3_checks.empty_row_rate > 0.0
    leak_v3 = pool_worlds.cell_pool(
        0.0,
        dt=1e-3,
        steps=2,
        leak={"K": 1e-11},
        bookings=pool_worlds.EXACT_PICKS,
        pump_law=pool_worlds.NONNEGATIVE_PUMP,
        initially_empty={"pool": ["K"]},
    )
    _tiny_pool_with_k_leak(leak_v3, v_pool_pL=1e-6, p_k=1e-11)
    leak_comp = parse_spec(composite_spec.frozen_definition(leak_v3))
    leak_model = get_model(leak_comp.model)
    leak_model.check_steps(leak_comp, np.array([1e-3]), None)
    with pytest.raises(ConfigError, match="exceeds the initially_empty material-rate bound"):
        leak_model.check_steps(leak_comp, np.array([0.1]), None)

    assert np.array_equal(runner.timeline(spec_v3), runner.timeline(spec_comp))

    # Host runner.run and run_windowed (jit=False) match standalone @3 bitwise across changes.
    raw_v3_host = copy.deepcopy(raw_v3)
    raw_v3_host["execution"]["jit"] = False
    raw_comp_host = copy.deepcopy(raw_comp)
    raw_comp_host["execution"]["jit"] = False
    res_v3 = runner.run(parse_spec(raw_v3_host))
    res_comp = runner.run(parse_spec(raw_comp_host))
    assert np.array_equal(res_v3.times, res_comp.times)
    for field in res_v3.history._fields:
        a = np.asarray(getattr(res_v3.history, field))
        b = np.asarray(getattr(res_comp.history, field))
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), field
    for field in vars(res_v3.observations):
        a = np.asarray(getattr(res_v3.observations, field))
        b = np.asarray(getattr(res_comp.observations, field))
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), field
    comp_summary = comp_model.summarize(res_comp.history, res_comp.diagnostics, spec_comp)
    assert comp_summary["initially_empty"] == {"pool": ["K"]}
    assert comp_summary["pump_law"] == pool_worlds.NONNEGATIVE_PUMP

    policy = exec_windows.WindowPolicy(steps, "full", "host")
    plan_v3 = exec_windows.plan_windows(spec_v3, policy)
    plan_comp = exec_windows.plan_windows(spec_comp, policy)
    assert (plan_v3.start_step, plan_v3.window_count, plan_v3.max_observations) == (
        plan_comp.start_step,
        plan_comp.window_count,
        plan_comp.max_observations,
    )
    win_comp = exec_windows.run_windowed(parse_spec(raw_comp_host), policy)
    assert win_comp.final.step_index == steps
    for a, b, c in zip(
        res_v3.final.state, res_comp.final.state, win_comp.final.state, strict=True
    ):
        a, b, c = np.asarray(a), np.asarray(b), np.asarray(c)
        assert a.dtype == b.dtype == c.dtype and a.shape == b.shape == c.shape
        assert a.tobytes() == b.tobytes() == c.tobytes()

    # N1: direct species_registry.check_background admits exact 0.0 and refuses nonzero/non-finite.
    reg = species_registry.build([{"id": "Na"}, {"id": "K"}, {"id": "Cl"}])
    with_reg = dataclasses.replace(
        spec_v3, model=dataclasses.replace(spec_v3.model, species_registry=reg)
    )
    species_registry.check_background(with_reg)
    k_idx = list(spec_v3.model.species_ids).index("K")
    for bad in (-1e-12, 1.0, math.nan, math.inf):
        pool_node = with_reg.model.extracellular[0]
        amounts = list(pool_node.initial_amount_fmol)
        amounts[k_idx] = bad
        bad_pool = dataclasses.replace(pool_node, initial_amount_fmol=tuple(amounts))
        bad_model = dataclasses.replace(
            with_reg.model, extracellular=(bad_pool, *with_reg.model.extracellular[1:])
        )
        with pytest.raises(ConfigError, match="initially_empty"):
            species_registry.check_background(dataclasses.replace(with_reg, model=bad_model))
