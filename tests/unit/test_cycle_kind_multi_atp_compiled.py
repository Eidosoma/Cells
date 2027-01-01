"""Multi-ATP synthase Linear-count and compiled world tests split from test_cycle_kind.py."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cells.definitions.specs import parse_spec
from cells.definitions.surface_pump_v3_spec import control_values
from cells.kinds import transporter
from cells.laws.cycles import forms, ion_rotary_step
from cells.laws.cycles.forms import CycleForm
from cells.laws.electrochemistry import R
from cells.registry import kind_registry
from cells.registry import laws as law_registry
from cells.registry.models import get_model
from tests.unit import test_cycle_forms as tf
from tests.unit import test_transporter_kind as tk
from tests.unit.test_cycle_kind import (
    _multi_atp_world,
    potentials_for,
    start,
)


def test_linear_counts_and_parameterized_share_contract_and_refusals():
    """FR-86: Linear(terms, offset) multi-parameter integer counts and parameterized
    MonomialRate.share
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
    assert forms.count_parameters("-n_H") == ("n_H",) and law_registry.count_parameters("-n_H") == (
        "n_H",
    )
    aff = forms.Affine("n_H", 1, -1)
    assert forms.count_parameters(aff) == ("n_H",) and law_registry.count_parameters(aff) == (
        "n_H",
    )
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

    # 5. Planted Linear refusals in CycleForm.errors(), diagram, forms.resolve, and
    # laws.resolve_count.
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
        planted = form._replace(
            modes=(("synthesis", ("-n_ATP", "-n_ATP", "n_ATP", bad, "-n_H", "n_ATP")),)
        )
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
                modes=(
                    (
                        "synthesis",
                        ("-n_ATP", "-n_ATP", "n_ATP", forms.Linear((), 0), "-n_H", "n_ATP"),
                    ),
                )
            ),
            {"n_H": 10, "n_ATP": 3, "affinity_share": 6, "K_ADP_mM": 0.1, "K_Pi_mM": 1.0},
        )

    # 6. Parameterized MonomialRate.share validation, resolution, defensive checks, and Rotation
    # refusal.
    resolved_form = forms.resolved(
        form, {"n_H": 10, "n_ATP": 3, "affinity_share": 6, "K_ADP_mM": 0.1, "K_Pi_mM": 1.0}
    )
    assert (
        resolved_form.monomial.rates[0].share == 6
        and type(resolved_form.monomial.rates[0].share) is int
    )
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
            (
                *form.parameters,
                forms.Parameter("m_nonpos", "1", low=1, high=4, integer=True, positive=False),
            ),
        ),
        (
            "m_nolow",
            (
                *form.parameters,
                forms.Parameter("m_nolow", "1", low=None, high=4, integer=True, positive=True),
            ),
        ),
        (
            "m_nohigh",
            (
                *form.parameters,
                forms.Parameter("m_nohigh", "1", low=1, high=None, integer=True, positive=True),
            ),
        ),
        (
            "m_low0",
            (
                *form.parameters,
                forms.Parameter("m_low0", "1", low=0, high=4, integer=True, positive=True),
            ),
        ),
        (
            "m_hi9",
            (
                *form.parameters,
                forms.Parameter(
                    "m_hi9", "1", low=1, high=forms.MAX_SHARE + 1, integer=True, positive=True
                ),
            ),
        ),
        (
            "m_flt",
            (
                *form.parameters,
                forms.Parameter("m_flt", "1", low=1.0, high=4, integer=True, positive=True),
            ),
        ),
        (
            "m_bool",
            (
                *form.parameters,
                forms.Parameter("m_bool", "1", low=True, high=4, integer=True, positive=True),
            ),
        ),
        (0, form.parameters),
        (forms.MAX_SHARE + 1, form.parameters),
        (True, form.parameters),
    )
    for bad_share, params in bad_share_params:
        bad_rate = form.monomial.rates[0]._replace(share=bad_share)
        planted = form._replace(
            parameters=params, monomial=form.monomial._replace(rates=(bad_rate,))
        )
        assert any("its share is an integer from 1 to" in e for e in planted.errors()), (
            bad_share,
            planted.errors(),
        )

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
                form,
                {"n_H": 10, "n_ATP": 3, "affinity_share": bad_val, "K_ADP_mM": 0.1, "K_Pi_mM": 1.0},
            )
    with pytest.raises(ValueError, match="resolved integer"):
        forms.expand_rate(
            form.monomial.rates[0], lambda r: (forms.Monomial(0.0, ((0, 1.0),)),), 0.0
        )
    with pytest.raises(ValueError, match="resolved integer"):
        forms.monomial_tables([forms.ExpandedRate(0.0, {}, 0.0, (), 0)], 1)
    with pytest.raises(ValueError, match="resolved integer"):
        forms.monomial_tables([forms.ExpandedRate(0.0, {}, 0.0, (), "affinity_share")], 1)

    # 7. D148 0-diff jaxpr: named share resolved to 6 equals literal share=6 in layout & jaxpr.
    lit_cycle = form._replace(
        parameters=tuple(p for p in form.parameters if p.name != "affinity_share"),
        monomial=form.monomial._replace(rates=(form.monomial.rates[0]._replace(share=6),)),
    )
    lit_law = dataclasses.replace(
        multi_atp.LAW, law_id="seamtest.cycle.multi_atp_lit6@1", cycle=lit_cycle
    )

    def trace_rates(law_id, params):
        pop = dict(pop_ok, law=law_id, parameters=params)
        raw, *_ = _multi_atp_world([pop])
        with tk.scoped(), law_registry.scope(law_registry.BUILTIN.extended(lit_law)):
            spec = parse_spec(raw)
            _, st, p, ctrl = start(spec)
            volts = potentials_for(p, cell=-0.16, outside=0.0)
            jaxpr = jax.make_jaxpr(lambda s, v, c: transporter.rates(s, v, c, p, xp=jnp))(
                st, volts, ctrl
            )
        return p, str(jaxpr.jaxpr)

    p_named, j_named = trace_rates(
        multi_atp.DECLARED_ID, dict(n_H=10, n_ATP=3, affinity_share=6, K_ADP_mM=0.08, K_Pi_mM=1.0)
    )
    p_lit, j_lit = trace_rates(lit_law.law_id, dict(n_H=10, n_ATP=3, K_ADP_mM=0.08, K_Pi_mM=1.0))
    assert type(p_named)._fields == type(p_lit)._fields
    for f in type(p_named)._fields:
        np.testing.assert_array_equal(getattr(p_named, f), getattr(p_lit, f))
    assert j_named == j_lit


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
            # Finite lumen_0 + grounded ecs_0 without compiling rapid_binding Newton loop (D224
            # speed).
            raw["model"].pop("stage_reads", None)
            zmap = {s["id"]: s["valence"] for s in raw["model"]["species"]}
            raw["model"]["species"] = [
                s for s in raw["model"]["species"] if s["id"] not in ("B_c", "B_L")
            ]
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
        history = impl.STATE_TYPE(
            *(np.stack(v) for v in zip(*(rows[t] for t in times), strict=True))
        )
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
        assert float(final.extracellular_amount_increment[h_idx, out_idx]) == pytest.approx(
            -10.0 * extent, rel=1e-12
        )
        if held_water:
            assert float(final.extracellular_amount_increment[w_idx, out_idx]) == 0.0
            assert float(final.cycle_supplied_fmol[w_idx, 0]) == pytest.approx(
                -3.0 * extent, rel=1e-12
            )
            expected_work = -1e-3 * R * T_K * 3.0 * extent * mu_water_rt
            assert float(final.cycle_metabolic_work_pJ[0]) == pytest.approx(
                expected_work, rel=1e-12
            )
            assert abs(float(final.cycle_metabolic_work_pJ[0])) > 0.0
        else:
            assert float(final.extracellular_amount_increment[w_idx, out_idx]) == pytest.approx(
                3.0 * extent, rel=1e-12
            )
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
        # Also verify base-form cells.binding.rapid_binding@1 host step closure cleanly (no extra
        # compile).
        spec_cl, _, _ = build_spec(held_water=True, v_cell=-0.22, with_closure=True)
        impl_cl = get_model(spec_cl.model)
        st_cl, p_cl = impl_cl.initial_values(spec_cl)
        ctrl_cl = impl_cl.Control(*(val[0] for val in control_values(spec_cl, [0.0])))
        st_cl1, ok_cl = impl_cl.imex_step(st_cl, dt, ctrl_cl, p_cl, xp=np)
        assert bool(ok_cl) and float(st_cl1.cycle_count[0, 0]) > 0.0
