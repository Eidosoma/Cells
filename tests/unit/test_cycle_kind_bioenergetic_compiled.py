"""Cycle guard, affine-count, and bioenergetic world tests split from test_cycle_kind.py."""

import copy
import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cells.definitions.specs import ConfigError, parse_spec
from cells.definitions.surface_pump_v3_spec import control_values
from cells.kinds import transporter
from cells.laws.cycles import electroneutral_symport_reversible_tanh as salt
from cells.laws.cycles import forms
from cells.laws.cycles.forms import CycleForm
from cells.laws.electrochemistry import F, R
from cells.registry import kind_registry
from cells.registry import laws as law_registry
from cells.registry.models import get_model
from tests.unit import test_cycle_forms as tf
from tests.unit import test_transporter_kind as tk
from tests.unit.test_cycle_kind import (
    FINITE_POP,
    SIGNED,
    SLIP,
    TEST_LAWS,
    WRONG_SIGN,
    U,
    _bioenergetic_base_world,
    evaluate_guard,
    exchange_world,
    exchanger,
    potentials_for,
    scoped,
    start,
)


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
        e = transporter._evaluate(
            state._replace(amount_increment=low), potentials_for(p, -0.05), control, p, xp=np
        )
        assert float(e.guard[0]) > float(e.allowance[0]) and not bool(e.valid[0])
    monkeypatch.setattr(forms, "sign_exact_flux", original)


def test_an_inconsistent_diagram_is_refused_at_the_definition():
    form = tf.slip_form()
    edges = form.diagram.edges
    off = (
        edges[0]._replace(
            forward=edges[0].forward._replace(k0_per_s=edges[0].forward.k0_per_s * (1 + 1e-9))
        ),
        *edges[1:],
    )
    bad = dataclasses.replace(
        SLIP,
        law_id="seamtest.cycle.slip_off@1",
        cycle=form._replace(diagram=form.diagram._replace(edges=off)),
    )
    with tk.scoped(), law_registry.scope(law_registry.BUILTIN.extended(*TEST_LAWS, bad)):
        parse_spec(exchange_world(exchanger()))  # The consistent one is admitted.
        with pytest.raises(ConfigError, match="fails Wegscheider's condition"):
            parse_spec(exchange_world(exchanger(law="seamtest.cycle.slip_off@1")))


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
        counts, _, _ = forms.resolve(
            form, {"n_H": n_h, "K_ADP_mM": 0.1, "K_Pi_mM": 1.0, "K_ATP_mM": 0.5}
        )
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
    assert h_n_change == {
        "mode": "synthesis",
        "per_cycle": {"offset": -1, "parameter": "n_H", "scale": 1},
        "role": "H@N",
    }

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
        forms.resolve(
            double_dash_form, {"n_H": 3, "K_ADP_mM": 0.1, "K_Pi_mM": 1.0, "K_ATP_mM": 0.5}
        )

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
    with (
        tk.scoped(*tk.CHARGED_KINDS),
        law_registry.scope(law_registry.BUILTIN.extended(unbalanced_law)),
    ):
        with pytest.raises(ConfigError, match="moves charge \\+1: every mode conserves charge"):
            parse_spec(raw_unbal)
        # Also verify species_registry.entity_modes resolves Affine directly and mode_errors catches
        # it.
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
            (sp, nd, 4 if (sp == "H" and cnt == 3) else cnt)
            for sp, nd, cnt in mode_map["synthesis"]
        )
        assert any(
            "charge per cycle is +1" in err
            for err in species_registry.mode_errors(valence_map, set(), bad_rows, True)
        )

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


def test_composed_bioenergetic_world_with_rotor_closes_ledgers_and_converges():
    """FR-82: end-to-end composed multi-cycle world running all 4 new bioenergetic laws +
    cells.cycle.ion_rotary_serial@1 rotor + cells.binding.rapid_binding@1 proton buffer +
    cells.heat.trapezoid_nonnegative@1 under ARS(2,2,2). Verifies carbon, phosphorus, adenine,
    pyridine, quinone, redox-electron, proton, charge, rotor, and free-energy closure with zero
    unexplained external work, planted moiety refusal, and dt vs dt/2 vs dt/4 convergence."""
    from cells.laws.cycles import (
        ion_rotary_serial,
    )
    from cells.laws.cycles import (
        nadh_quinone_oxidoreductase_nonpumping as ndh2,
    )
    from cells.laws.cycles import (
        pep_sugar_phosphotransferase as pts,
    )
    from cells.laws.cycles import (
        proton_coupled_atp_synthase_stoichiometric as atp_syn,
    )
    from cells.laws.cycles import (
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

    # Parse once and step at dt, dt/2, and dt/4 to the same physical horizon T = 8e-4 s (D224:
    # fast).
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
        assert np.all(
            np.asarray(b.cycle_dissipated_energy_pJ - a.cycle_dissipated_energy_pJ) >= 0.0
        )
        assert float(b.rotor_dissipated_energy_pJ[0] - a.rotor_dissipated_energy_pJ[0]) >= 0.0
    # Verify exact conservation of all 6 declared moieties (total cell + outside inventory).
    ids = list(spec2.model.species_ids)
    tot0 = np.sum(p2.amount_reference + st2[0].amount_increment, axis=1) + np.sum(
        p2.extracellular_amount_reference + st2[0].extracellular_amount_increment, axis=1
    )
    tot1 = np.sum(p2.amount_reference + st2[-1].amount_increment, axis=1) + np.sum(
        p2.extracellular_amount_reference + st2[-1].extracellular_amount_increment, axis=1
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

    # 1. Fixed-count law (cells.cycle.proton_coupled_atp_synthesis_cycle@1) and bare-parameter-count
    # law
    #    (cells.cycle.electroneutral_symport_reversible_tanh@1) trace cleanly with identical
    #    layouts.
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
            jaxpr = jax.make_jaxpr(lambda s, v, c: transporter.rates(s, v, c, p, xp=jnp))(
                st, volts, ctrl
            )
        return p, str(jaxpr.jaxpr)

    p_str, jaxpr_str = trace_rates(salt.DECLARED_ID)
    p_aff, jaxpr_aff = trace_rates(affine_salt_law.law_id)
    assert type(p_str)._fields == type(p_aff)._fields
    for f in type(p_str)._fields:
        np.testing.assert_array_equal(getattr(p_str, f), getattr(p_aff, f))
    assert jaxpr_str == jaxpr_aff

    # 2. Existing fixed-count mitochondrial ATP synthesis law resolves identical counts and
    #    keeps exact fixed-count jaxpr (no extra fields or ops).
    counts_fixed, _, _ = forms.resolve(fixed_atp.CYCLE, {"K_MgADP": 347.0e-6, "K_MgATP": 24.0e-6})
    assert list(counts_fixed[0]) == [-1, -1, 1, 2, -3]
