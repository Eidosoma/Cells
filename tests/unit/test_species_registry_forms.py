"""The species registry's hook, absent rows and two-form rows (registry/species_registry.py; D176).

* The core parser's hook (docs/INNER_MODEL_V4_DESIGN.md §7.4 (f) 7): parse_entries pops the
  registry keys from the parser's copy of the model, returns None when the model declares none,
  and to_entries writes the entries back.
* Absent rows (operators/PLAN.md §2.4, accepted 15 November 2026): with a registry declared, a row
  is never an exact zero at a node; the refusal names the background to declare. Without one, the
  inner model's own refusal stands.
* Two-form rows (the lead, 15 November 2026): the row's standard_mu_RT is the base form's at its
  valence z, protonated_standard_mu_RT the form at z + 1. With the proton row's potential they give
  K = c0 exp(mu°_HB - mu°_B - mu°_H): planted round trips to pK 7.2 and 6.0 at c0 = 1000 mM, the
  same K from consistently converted potentials at c0 = 1 mM. A route or reaction naming a two-form
  row is refused.
* Moved by the step reads the inner model's movers from the core's join (surface_pump_v3's
  moved_rows through the structure, §7.4 (f) 6 and (k) 7): the movers are the registry's earlier
  walk's, and a planted kind that moves a two-form row is refused.
"""

import copy
import dataclasses
import json
import math
import re
from decimal import Decimal
from fractions import Fraction
from types import SimpleNamespace

import pytest

import cells.__main__ as cli
from cells.definitions.specs import ConfigError, parse_spec
from cells.definitions.surface_pump_v3_spec import to_dict as v3_to_dict
from cells.laws.electrochemistry import R as GAS_R
from cells.registry import species_registry as registry
from cells.registry import thermodynamic_consistency as tc
from cells.registry.inventory_species import add_inventory_species
from validation.tissue import cell_replacement_fixtures as rfx
from validation.tissue import regulated_availability_fixtures as rf

LN10 = math.log(10.0)


class _Model:
    """A parsed model with a declared registry (the core's hook is not yet in its parser), with
    attributes overridden as given."""

    def __init__(self, model, declared, **overrides):
        self._model, self.species_registry = model, declared
        self.__dict__.update(overrides)

    def __getattr__(self, name):
        return getattr(self._model, name)


class _Spec:
    def __init__(self, spec, declared, **overrides):
        self.model = _Model(spec.model, declared, **overrides)
        self.experiment, self.execution = spec.experiment, spec.execution


def sheet_with_buffer():
    """The heredity sheet (plain @3, no faces) with a neutral row B at a trace: nothing moves B."""
    raw = rfx.heredity_sheet(radius=1, disc=0, dt=1e-3, end_time=0.02)
    return add_inventory_species(
        raw, "B", trace_mM=1e-6, diffusivity_m2_per_s=1e-10, floor_fmol=1e-20
    )


def with_amount(spec, declared, node_id, species, value):
    """spec with one node's amount of one species replaced (a proxy: parse_spec refuses a zero)."""
    row = spec.model.species_ids.index(species)

    def edit(node):
        if node.id != node_id:
            return node
        amounts = list(node.initial_amount_fmol)
        amounts[row] = value
        return dataclasses.replace(node, initial_amount_fmol=tuple(amounts))

    m = spec.model
    return _Spec(
        spec,
        declared,
        cells=tuple(edit(c) for c in m.cells),
        extracellular=tuple(edit(n) for n in m.extracellular),
    )


def forms(c0, mu_b, mu_hb, mu_h, proton_valence=1):
    """A minimal spec: the proton row H and a two-form row B at c0."""
    declared = registry.build(
        [dict(id="H", standard_mu_RT=mu_h),
         dict(id="B", standard_mu_RT=mu_b, protonated_standard_mu_RT=mu_hb)],
        c0,
    )  # fmt: skip
    model = SimpleNamespace(
        species_registry=declared, species_ids=("H", "B"), valence=(proton_valence, -1)
    )
    return SimpleNamespace(model=model)


def planted(pk, c0, mu_b, mu_h):
    """mu°_HB/RT giving pK = pk at c0 (mM): K = 10**(3 - pk) mM = c0 exp(mu_HB - mu_B - mu_H)."""
    return mu_b + mu_h + math.log(10.0 ** (3.0 - pk) / c0)


def test_the_hook_pops_the_registry_keys_and_round_trips():
    raw = dict(
        id="cells.model.resolved_pump_tissue@3",
        standard_concentration_mM=1000.0,
        species=[
            dict(id="H", valence=1, standard_mu_RT=0.0),
            dict(id="B", valence=-1, standard_mu_RT=0.0, protonated_standard_mu_RT=-7.2 * LN10,
                 background=dict(trace_mM=1e-9, floor_fmol=1e-12)),
            dict(id="Na", valence=1),
        ],
    )  # fmt: skip
    declared = registry.parse_entries(raw)
    assert raw["species"] == [
        dict(id="H", valence=1),
        dict(id="B", valence=-1),
        dict(id="Na", valence=1),
    ]
    assert "standard_concentration_mM" not in raw
    b = declared.entry("B")
    assert (b.standard_mu_RT, b.protonated_standard_mu_RT) == (0.0, -7.2 * LN10)
    assert b.background == registry.Background(1e-9, 1e-12)
    assert declared.entry("Na") == registry.Entry("Na", None, None, None)
    species, model = registry.to_entries(declared)
    assert model == dict(standard_concentration_mM=1000.0)
    assert set(species) == {"H", "B"}
    again = registry.build(
        [dict(id=e.id, **species.get(e.id, {})) for e in declared.entries], 1000.0
    )
    assert again == declared
    plain = dict(species=[dict(id="Na", valence=1)])
    assert registry.parse_entries(copy.deepcopy(plain)) is None


def test_an_absent_row_is_a_declared_trace_never_zero():
    spec = parse_spec(sheet_with_buffer())
    cell = spec.model.cells[0].id
    bare = registry.build([dict(id="B")])
    registry.check_background(_Spec(spec, bare))
    for value in (0.0, -1e-30, math.nan):
        with pytest.raises(ConfigError, match=rf"species B: {cell} holds .* fmol\. A row absent"):
            registry.check_background(with_amount(spec, bare, cell, "B", value))
    declared = registry.build([dict(id="B", background=dict(trace_mM=1e-6, floor_fmol=1e-20))])
    registry.check_background(_Spec(spec, declared))
    with pytest.raises(ConfigError, match="below its declared trace"):
        registry.check_background(with_amount(spec, declared, cell, "B", 0.0))
    # Without a registry, the inner model's own refusal stands, unchanged.
    raw = sheet_with_buffer()
    raw["model"]["cells"][0]["initial_amount_fmol"]["B"] = 0.0
    with pytest.raises(ConfigError, match="amount must be finite and positive"):
        parse_spec(raw)


@pytest.mark.parametrize("pk", [7.2, 6.0])
def test_two_form_potentials_give_the_planted_pk_at_any_standard_concentration(pk):
    for mu_b, mu_h in ((0.0, 0.0), (1.3, -0.4)):
        spec = forms(1000.0, mu_b, planted(pk, 1000.0, mu_b, mu_h), mu_h)
        k = registry.dissociation_constant_mM(spec, "B", "H")
        assert math.isclose(k, 10.0 ** (3.0 - pk), rel_tol=1e-12)
        assert math.isclose(registry.pK(spec, "B", "H"), pk, rel_tol=0, abs_tol=1e-12)
        assert registry.standard_potential(spec, "B") == (mu_b, 1000.0)  # The scalar reader.
        # The same species at c0 = 1 mM: every mu°/RT gains ln(1 / 1000); K and pK are unchanged.
        shift = math.log(1.0 / 1000.0)
        moved = forms(1.0, mu_b + shift, planted(pk, 1000.0, mu_b, mu_h) + shift, mu_h + shift)
        assert math.isclose(registry.dissociation_constant_mM(moved, "B", "H"), k, rel_tol=1e-12)
        assert math.isclose(registry.pK(moved, "B", "H"), pk, rel_tol=0, abs_tol=1e-12)


def test_two_form_refusals():
    with pytest.raises(ConfigError, match="without its base form's"):
        registry.build([dict(id="B", protonated_standard_mu_RT=-3.0)], 1000.0)
    with pytest.raises(ConfigError, match="protonated_standard_mu_RT must be a finite number"):
        registry.build([dict(id="B", standard_mu_RT=0.0, protonated_standard_mu_RT=math.inf)], 1.0)
    with pytest.raises(ConfigError, match="the proton row H must have valence"):
        registry.dissociation_constant_mM(
            forms(1000.0, 0.0, -10.0, 0.0, proton_valence=2), "B", "H"
        )
    spec = forms(1000.0, 0.0, -10.0, 0.0)
    with pytest.raises(ConfigError, match="the proton row B cannot have two forms"):
        registry.dissociation_constant_mM(spec, "B", "B")
    bare = SimpleNamespace(
        model=SimpleNamespace(
            species_registry=registry.build(
                [dict(id="H"), dict(id="B", standard_mu_RT=0.0, protonated_standard_mu_RT=-1.0)],
                1000.0,
            ),
            species_ids=("H", "B"),
            valence=(1, -1),
        )
    )
    with pytest.raises(ConfigError, match="the proton row H declares no standard_mu_RT"):
        registry.dissociation_constant_mM(bare, "B", "H")


def test_a_route_or_a_reaction_naming_a_two_form_row_is_refused(monkeypatch):
    spec = parse_spec(sheet_with_buffer())
    two = dict(standard_mu_RT=0.0, protonated_standard_mu_RT=-7.2 * LN10)
    inert = registry.build([dict(id="B", **two)], 1000.0)
    registry.check_definition(_Spec(spec, inert))  # Nothing moves B and no operator names it.
    moved = registry.build([dict(id="Na", **two)], 1000.0)
    with pytest.raises(ConfigError, match="species Na has two forms .* moves its cell rows"):
        registry.check_two_form_rows(_Spec(spec, moved))
    # A reaction's owner: D150's turnover names R on the coupling sheet; nothing moves R in the
    # step there (its in-step movers are the real world's).
    coupled = parse_spec(rf.with_turnover(rf.sheet(), "cell_0", 0.5))
    movers = registry.moved_in_step(coupled)
    assert movers["R"] == {"cell": (), "outside": ()}
    monkeypatch.setattr(registry, "moved_in_step", lambda _: movers)
    tagged = registry.build([dict(id="R", **two)], 1000.0)
    with pytest.raises(
        ConfigError,
        match="species R has two forms .* cells.operator.scheduled_species_turnover@1 names it",
    ):
        registry.check_two_form_rows(_Spec(coupled, tagged))


def walked(spec):
    """The registry's own walk of the inner model before it read the core's join (e66fea95's
    moved_in_step without its operators): {species: {kind: set of movers}}."""
    m = registry._inner_model(spec)
    ids, both = m.species_ids, ("cell", "outside")
    moved = {s: {"cell": set(), "outside": set()} for s in ids}
    for p in m.membranes:
        for row, value in enumerate(p.permeability_m_per_s):
            if value != 0:
                for k in both:
                    moved[ids[row]][k].add(f"membrane {p.id}")
        if p.pump is not None:
            for s in p.pump.roles:
                for k in both:
                    moved[s][k].add(f"the Na/K pump on membrane {p.id}")
        if p.calcium_pump is not None:
            for k in both:
                moved[p.calcium_pump.role][k].add(f"the calcium pump on membrane {p.id}")
    for j in m.junctions:
        for row, value in enumerate(j.permeability_m_per_s):
            if value != 0:
                moved[ids[row]]["cell"].add(f"junction {j.id}")
    for c in m.channels:
        for ion in c.permeant_ions:
            if ion.relative_permeability != 0:
                for k in both:
                    moved[ion.species_id][k].add(f"channel {c.id}")
    for f in m.faces:
        for row, value in enumerate(f.diffusivity_m2_per_s):
            if value != 0:
                moved[ids[row]]["outside"].add(f"face {f.id}")
    return moved


def test_the_core_join_gives_the_registry_walks_movers():
    from validation.tissue import surface_pump_v3_fixtures as v3fx

    for raw in (
        sheet_with_buffer(),  # Junctions, channels, pumps.
        v3fx.definition("release"),  # A calcium pump, padded slots.
        rf.with_turnover(rf.sheet(), "cell_0", 0.5),  # A composite's inner model.
    ):
        spec = parse_spec(raw)
        moved = registry.moved_in_step(spec)
        expected = walked(spec)
        for species, kinds in expected.items():
            for kind, movers in kinds.items():
                assert set(moved[species][kind]) == movers, (species, kind)


def test_a_planted_kind_that_moves_a_two_form_row_is_refused(monkeypatch):
    """A declared kind's moved rows reach moved_in_step through the core's join (§7.4 (k) 7):
    planted here as one more entry of surface_pump_v3.moved_rows, (kind, law, node IDs)."""
    from cells.models import surface_pump_v3

    spec = parse_spec(sheet_with_buffer())
    cell = spec.model.cells[0].id
    two = dict(standard_mu_RT=0.0, protonated_standard_mu_RT=-7.2 * LN10)
    declared = registry.build([dict(id="B", **two)], 1000.0)
    registry.check_two_form_rows(_Spec(spec, declared))  # Today nothing moves B.
    join = surface_pump_v3.moved_rows

    def planted(model):
        rows = dict(join(model))
        rows["B"] = (*rows.get("B", ()), ("planted_kind", "planted_exchange@1", (cell,)))
        return rows

    monkeypatch.setattr(surface_pump_v3, "moved_rows", planted)
    mover = f"planted_kind (planted_exchange@1) at {cell}"
    assert registry.moved_in_step(spec)["B"] == {"cell": (mover,), "outside": ()}
    with pytest.raises(ConfigError, match=rf"species B has two forms .*{re.escape(mover)} moves"):
        registry.check_two_form_rows(_Spec(spec, declared))


# ------------------------------------------------------------------ FR-68 thermodynamic consistency


def _fr68_isomer_network(*, temperature_K=298.15, with_provenance=True):
    """A composite world with three neutral isomers (S, I1, I2) forming a closed passive cycle
    in cells.operator.local_species_reactions@1 (at c0=1 mM), a driven mass_action reaction,
    plus species_registry potentials at c0=1000 mM and a multi-form ligand binder."""
    from validation.tissue import species_reactions_fixtures as srfx

    raw = srfx.species_world(extra=("I1", "I2", "B_lig", "H_lig"), faces=False)
    m = raw["model"]
    m["temperature_K"] = temperature_K
    m["standard_concentration_mM"] = 1000.0
    # Operator potentials at c0_op = 1.0 mM; registry at 1000.0 mM gains +ln(1000).
    shift = math.log(1000.0)
    mu_op = {"S": -1.2, "I1": 0.45, "I2": -2.85}
    prov = dict(
        source="Standard Reference Table 1",
        temperature_K=temperature_K,
        standard_concentration_mM=1000.0,
        pH=7.0,
        ionic_strength_M=0.15,
        free_mg_mM=1.0,
        frame="species_1M",
    )
    by_id = {entry["id"]: entry for entry in m["species"]}
    for sp, mu_val in mu_op.items():
        by_id[sp]["standard_mu_RT"] = mu_val + shift
        if with_provenance:
            by_id[sp]["potential_provenance"] = dict(prov)
    by_id["H_lig"]["standard_mu_RT"] = 0.0
    by_id["B_lig"]["standard_mu_RT"] = 0.5
    by_id["B_lig"]["forms"] = [
        dict(
            id="HB_lig",
            counts={"H_lig": 1},
            standard_mu_RT=0.5 - 6.8 * LN10,
            valence=0,
            **({"potential_provenance": dict(prov)} if with_provenance else {}),
        )
    ]
    if with_provenance:
        by_id["H_lig"]["potential_provenance"] = dict(prov)
        by_id["B_lig"]["potential_provenance"] = dict(prov)

    sp_entries = [
        srfx.species(sp, moieties={"M": 1}, mu=mu_op[sp]) for sp in ("S", "I1", "I2")
    ]
    reactions = [
        dict(
            id="r1_s_to_i1",
            sites={"cells": ["cell_0"]},
            reactants={"S": 1},
            products={"I1": 1},
            law=srfx.PASSIVE,
            forward_rate_per_s=1.0,
            factors=[],
        ),
        dict(
            id="r2_i1_to_i2",
            sites={"cells": ["cell_0"]},
            reactants={"I1": 1},
            products={"I2": 1},
            law=srfx.PASSIVE,
            forward_rate_per_s=1.0,
            factors=[],
        ),
        dict(
            id="r3_i2_to_s",
            sites={"cells": ["cell_0"]},
            reactants={"I2": 1},
            products={"S": 1},
            law=srfx.PASSIVE,
            forward_rate_per_s=1.0,
            factors=[],
        ),
        srfx.mass_action("driven_bypass", {"cells": ["cell_0"]}, {"S": 1}, {"I2": 1}, 0.1),
    ]
    controls = [(r["id"], None, [(0.0, 1.0)]) for r in reactions]
    return srfx.with_reactions(raw, sp_entries, reactions, controls)


def test_fr68_provenance_and_references_round_trip_and_preserve_legacy_fingerprint():
    """FR-68 schema: optional provenance and thermodynamic_references parse, validate fail-closed,
    and round-trip losslessly, while legacy definitions omitting them keep exact fingerprints."""
    legacy_raw = sheet_with_buffer()
    legacy_spec = parse_spec(copy.deepcopy(legacy_raw))
    assert registry.declared(legacy_spec) is None
    assert v3_to_dict(legacy_spec)["model"].get("thermodynamic_references") is None

    raw = copy.deepcopy(legacy_raw)
    m = raw["model"]
    temp = m["temperature_K"]
    m["standard_concentration_mM"] = 1000.0
    m["species"][0]["standard_mu_RT"] = 0.0
    m["species"][0]["potential_provenance"] = dict(
        source="Table A1",
        temperature_K=temp,
        standard_concentration_mM=1000.0,
        pH=7.0,
        ionic_strength_M=0.1,
        free_mg_mM=0.5,
        frame="species_1M",
        notes="reference anchor",
    )
    b_entry = next(e for e in m["species"] if e["id"] == "B")
    b_entry["standard_mu_RT"] = -3.0
    b_entry["potential_provenance"] = dict(
        source="Table A1", temperature_K=temp, pH=7.0, frame="species_1M"
    )
    dg_kj = -3.0 * GAS_R * temp / 1000.0
    m["thermodynamic_references"] = dict(
        reactions=[
            dict(
                id="ref_dg_rt",
                stoichiometry={"B": 1},
                dG_RT=-3.0,
                source="Ref 1",
                tolerance_RT=1e-6,
                independent=True,
            ),
            dict(
                id="ref_dg_kj",
                stoichiometry={"B": 1},
                dG_kJ_mol=dg_kj,
                dG_RT_offset=0.0,
                source="Ref 2",
                temperature_K=temp,
                independent=True,
            ),
            dict(
                id="ref_keq",
                stoichiometry={"B": 1},
                K_eq=math.exp(3.0),
                source="Ref 3",
                independent=True,
            ),
            dict(
                id="ref_lnkeq",
                stoichiometry={"B": 1},
                ln_K_eq=3.0,
                source="Ref 4",
                independent=True,
            ),
        ],
        transforms=[
            dict(
                id="ph_shift",
                quantity="pH",
                from_value=7.0,
                to_value=7.4,
                source="Legendre transform",
                notes="acid-base adjustment",
            )
        ],
        enforce=False,
        strict_sources=False,
        temperature_tolerance_K=1e-6,
        loop_tolerance_RT=1e-9,
    )
    spec = parse_spec(copy.deepcopy(raw))
    decl = registry.declared(spec)
    assert decl.entry("B").potential_provenance.source == "Table A1"
    assert len(decl.thermodynamic_references.reactions) == 4
    assert len(decl.thermodynamic_references.transforms) == 1
    reparsed = parse_spec(v3_to_dict(spec))
    assert registry.declared(reparsed) == decl
    assert reparsed.fingerprint == spec.fingerprint

    # Schema refusals (fail closed).
    with pytest.raises(ConfigError, match="potential_provenance without standard_mu_RT"):
        registry.build(
            [dict(id="A", potential_provenance=dict(source="S", temperature_K=298.15))], 1000.0
        )
    with pytest.raises(ConfigError, match="exactly one of"):
        registry.build(
            [dict(id="A", standard_mu_RT=0.0)],
            1000.0,
            thermodynamic_references=dict(
                reactions=[dict(id="bad", stoichiometry={"A": 1}, dG_RT=0.0, K_eq=1.0, source="S")]
            ),
        )
    with pytest.raises(ConfigError, match="dG_RT_offset is only valid beside dG_kJ_mol"):
        registry.build(
            [dict(id="A", standard_mu_RT=0.0)],
            1000.0,
            thermodynamic_references=dict(
                reactions=[
                    dict(id="bad", stoichiometry={"A": 1}, dG_RT=0.0, dG_RT_offset=1.0, source="S")
                ]
            ),
        )
    with pytest.raises(ConfigError, match="from_value and to_value must differ"):
        registry.build(
            [dict(id="A", standard_mu_RT=0.0)],
            1000.0,
            thermodynamic_references=dict(
                transforms=[
                    dict(id="t", quantity="pH", from_value=7.0, to_value=7.0, source="S")
                ]
            ),
        )


def test_fr68_closed_multi_mechanism_network_and_planted_loop_violations():
    """FR-68 Hess-law / Wegscheider loop closure across bindings, passive local reactions,
    transporter diagram cycles, and cited reactions, with planted 1e-3 RT, sign, 10x, and zero
    slips each caught with exact loop vectors and residuals."""
    # 1. Exact rational nullspace check on a 3-reaction cycle + binding equilibrium.
    raw = _fr68_isomer_network()
    spec = parse_spec(copy.deepcopy(raw))
    report = tc.check_thermodynamic_consistency(spec, strict_sources=True)
    assert report["ok"] is True, report["findings"]
    assert report["summary"]["independent_loops"] == 1
    assert report["summary"]["bindings"] == 1
    assert report["summary"]["reactions"] == 4  # 3 passive + 1 driven (excluded from loops)
    loop = report["loops"][0]
    assert loop["ok"] is True
    assert abs(loop["residual_RT"]) < 1e-13
    assert loop["coefficients"] == {
        "reaction:r1_s_to_i1": 1,
        "reaction:r2_i1_to_i2": 1,
        "reaction:r3_i2_to_s": 1,
    }
    # Verify JSON serializability.
    assert json.loads(json.dumps(report))["format"] == tc.FORMAT

    # 2. Planted 1e-3 RT loop-closure violation via an independent reaction in a 3-reaction cycle.
    true_dg_r3 = -1.2 - (-2.85)  # mu(S) - mu(I2) = +1.65 RT
    planted_r3 = registry.CitedReaction(
        id="r3_corrupted",
        stoichiometry=(("I2", -1), ("S", 1)),
        dG_RT=true_dg_r3 + 1e-3,
        standard_concentration_mM=1000.0,
        source="Planted slip",
        independent=True,
    )
    bad = tc.audit_spec(spec, cited_reactions=(planted_r3,))
    assert bad["ok"] is False
    loop_findings = [f for f in bad["findings"] if f["code"] == "loop_closure_violation"]
    assert len(loop_findings) >= 1
    assert any(
        "cited:r3_corrupted" in f["details"]["coefficients"]
        and math.isclose(abs(f["details"]["residual_RT"]), 1e-3, rel_tol=1e-12)
        for f in loop_findings
    )
    with pytest.raises(ConfigError, match="loop_closure_violation"):
        tc.require_thermodynamic_consistency(spec, cited_reactions=(planted_r3,))

    # 3. Planted slips against cited reaction values (sign slip, factor of 10 in K_eq, zero mu).
    true_dg_r1 = 0.45 - (-1.2)  # +1.65 RT (S -> I1)
    sign_slip = registry.CitedReaction(
        id="r1_sign",
        stoichiometry=(("S", -1), ("I1", 1)),
        dG_RT=-true_dg_r1,
        standard_concentration_mM=1000.0,
        source="Cited Table",
    )
    sign_rep = tc.audit_spec(spec, cited_reactions=(sign_slip,))
    assert not sign_rep["ok"]
    f_sign = next(f for f in sign_rep["findings"] if f["code"] == "cited_reaction_mismatch")
    assert math.isclose(f_sign["details"]["residual_RT"], -2.0 * true_dg_r1, rel_tol=1e-12)

    ten_x_keq = registry.CitedReaction(
        id="r1_10x",
        stoichiometry=(("S", -1), ("I1", 1)),
        K_eq=10.0 * math.exp(-true_dg_r1),
        standard_concentration_mM=1000.0,
        source="Cited Table",
    )
    ten_rep = tc.audit_spec(spec, cited_reactions=(ten_x_keq,))
    assert not ten_rep["ok"]
    f_10x = next(f for f in ten_rep["findings"] if f["code"] == "cited_reaction_mismatch")
    assert math.isclose(f_10x["details"]["residual_RT"], -LN10, rel_tol=1e-12)

    # Zeroed potential slip on I1 (left at 0.0 instead of 0.45 + ln(1000)).
    zero_raw = _fr68_isomer_network(with_provenance=False)
    for entry in zero_raw["model"]["species"]:
        if entry["id"] == "I1":
            entry["standard_mu_RT"] = 0.0
    (op_block,) = [
        o for o in zero_raw["model"]["operators"] if o["law"] == tc.LOCAL_REACTIONS_LAW
    ]
    for sp_entry in op_block["species"]:
        if sp_entry["id"] == "I1":
            sp_entry["standard_mu_RT"] = -math.log(1000.0)
    zero_spec = parse_spec(zero_raw)
    honest_cited_r1 = registry.CitedReaction(
        id="r1_lit",
        stoichiometry=(("S", -1), ("I1", 1)),
        dG_RT=true_dg_r1,
        standard_concentration_mM=1000.0,
        source="Literature benchmark",
    )
    zero_rep = tc.audit_spec(zero_spec, cited_reactions=(honest_cited_r1,))
    assert not zero_rep["ok"]
    assert any(f["code"] == "cited_reaction_mismatch" for f in zero_rep["findings"])

    # 4. Multi-mechanism 4-edge box: species_registry.forms + transporter diagram cycle + cited.
    from cells.registry import laws as law_registry
    from tests.unit import test_cycle_kind as ck
    from tests.unit import test_kinds_lifecycle_declarations as kl
    from tests.unit import test_transporter_kind as tk

    laws = law_registry.BUILTIN.extended(*ck.TEST_LAWS, kl.PUMP)
    with tk.scoped(), law_registry.scope(laws):
        base_pump_spec = parse_spec(kl.pump_world())
        # Attach Mg (+2) and MgATP/MgADP forms on the registry view for the combined 4-edge box.
        base_reg = registry.declared(base_pump_spec)
        z_map = dict(zip(base_pump_spec.model.species_ids, base_pump_spec.model.valence))
        mu_atp = base_reg.entry("ATP").standard_mu_RT
        mu_adp = base_reg.entry("ADP").standard_mu_RT
        mu_pi = base_reg.entry("Pi").standard_mu_RT
        mu_mgatp = mu_atp + math.log(24e-6)
        mu_mgadp = mu_adp + math.log(347e-6)
        aug_entries = []
        for e in base_reg.entries:
            if e.id == "ATP":
                aug_entries.append(
                    dataclasses.replace(
                        e,
                        forms=(registry.Form("MgATP", (("Mg", 1),), mu_mgatp, z_map["ATP"] + 2),),
                    )
                )
            elif e.id == "ADP":
                aug_entries.append(
                    dataclasses.replace(
                        e,
                        forms=(registry.Form("MgADP", (("Mg", 1),), mu_mgadp, z_map["ADP"] + 2),),
                    )
                )
            else:
                aug_entries.append(e)
        aug_entries.append(registry.Entry("Mg", None, 0.0, None))
        aug_reg = dataclasses.replace(base_reg, entries=tuple(aug_entries))
        aug_spec = _Spec(
            base_pump_spec,
            aug_reg,
            species_ids=(*base_pump_spec.model.species_ids, "Mg"),
            valence=(*base_pump_spec.model.valence, 2),
        )
        # Honest MgATP -> MgADP + Pi closes the 4-edge box identically.
        mg_hyd_dg = mu_mgadp + mu_pi - mu_mgatp
        honest_box = registry.CitedReaction(
            id="mg_atp_hydrolysis",
            stoichiometry=(("MgATP", -1), ("MgADP", 1), ("Pi", 1)),
            dG_RT=mg_hyd_dg,
            standard_concentration_mM=1000.0,
            source="Magnesium-complexed hydrolysis reference",
        )
        box_ok = tc.audit_spec(aug_spec, cited_reactions=(honest_box,))
        assert box_ok["ok"] is True, box_ok["findings"]
        assert box_ok["summary"]["cycles"] == 1
        assert box_ok["summary"]["bindings"] == 2
        assert box_ok["summary"]["independent_loops"] == 1
        assert abs(box_ok["loops"][0]["residual_RT"]) < 1e-13
        assert set(box_ok["loops"][0]["coefficients"]) == {
            "binding:ATP:MgATP",
            "binding:ADP:MgADP",
            f"cycle:{kl.PUMP.law_id}:pump#0",
            "cited:mg_atp_hydrolysis",
        }
        # Plant a 1e-3 RT corruption on the Mg-complexed hydrolysis reaction.
        corrupt_box = dataclasses.replace(honest_box, dG_RT=mg_hyd_dg + 1e-3, independent=True)
        box_bad = tc.audit_spec(aug_spec, cited_reactions=(corrupt_box,))
        assert box_bad["ok"] is False
        lf = next(f for f in box_bad["findings"] if f["code"] == "loop_closure_violation")
        assert math.isclose(abs(lf["details"]["residual_RT"]), 1e-3, rel_tol=1e-12)

    # 5. Two-form protonated_standard_mu_RT binding audit produces exact K_d and pK.
    two_form_spec = forms(1000.0, 0.0, planted(7.2, 1000.0, 0.0, 0.0), 0.0)
    tf_rep = tc.audit_spec(two_form_spec)
    assert tf_rep["ok"] is True
    assert tf_rep["summary"]["bindings"] == 1
    b_rec = tf_rep["bindings"][0]
    assert math.isclose(b_rec["pK"], 7.2, abs_tol=1e-12)
    assert math.isclose(b_rec["K_d_mM"], 10.0 ** (3.0 - 7.2), rel_tol=1e-12)


def test_fr68_condition_provenance_and_transform_bridging():
    """FR-68 provenance and condition checks: T_ref mismatch, conflicting pH/frame/c0 tables,
    ConditionTransform bridging, strict_sources, PotentialSet coverage, and opt-in enforce."""
    # 1. Temperature mismatch: T_ref = 298.15 K vs model.temperature_K = 310.15 K.
    raw = _fr68_isomer_network(temperature_K=310.15, with_provenance=True)
    for entry in raw["model"]["species"]:
        if entry["id"] == "S":
            entry["potential_provenance"]["temperature_K"] = 298.15
    spec = parse_spec(copy.deepcopy(raw))
    rep = tc.audit_spec(spec, strict_sources=True)
    assert rep["ok"] is False
    t_findings = [f for f in rep["findings"] if f["code"] == "temperature_mismatch"]
    assert len(t_findings) == 1
    assert t_findings[0]["scope"] == "species:S"
    assert math.isclose(t_findings[0]["details"]["delta_K"], -12.0, abs_tol=1e-12)
    # Bridged by a declared temperature_K transform -> passes!
    t_bridge = registry.ConditionTransform(
        id="vant_hoff_298_310",
        quantity="temperature_K",
        from_value=298.15,
        to_value=310.15,
        source="van 't Hoff enthalpy adjustment",
    )
    assert tc.audit_spec(spec, strict_sources=True, transforms=(t_bridge,))["ok"] is True
    # Or admitted when temperature_tolerance_K covers the gap.
    assert tc.audit_spec(spec, strict_sources=True, temperature_tolerance_K=15.0)["ok"] is True

    # 2. Conflicting pH tables (7.0 vs 7.4) refused unless bridged by a ConditionTransform.
    ph_raw = _fr68_isomer_network(temperature_K=298.15, with_provenance=True)
    for entry in ph_raw["model"]["species"]:
        if entry["id"] == "I1":
            entry["potential_provenance"]["pH"] = 7.4
    ph_spec = parse_spec(copy.deepcopy(ph_raw))
    ph_rep = tc.audit_spec(ph_spec, strict_sources=True)
    assert ph_rep["ok"] is False
    assert any(
        f["code"] == "condition_mismatch" and f["details"]["quantity"] == "pH"
        for f in ph_rep["findings"]
    )
    ph_bridge = registry.ConditionTransform(
        id="ph_70_to_74",
        quantity="pH",
        from_value=7.0,
        to_value=7.4,
        source="Alberty Legendre transform",
    )
    assert tc.audit_spec(ph_spec, strict_sources=True, transforms=(ph_bridge,))["ok"] is True

    # 3. Conflicting frames, ionic strength, free Mg, c0, and unknown transform refusal.
    frame_raw = _fr68_isomer_network(temperature_K=298.15, with_provenance=True)
    for entry in frame_raw["model"]["species"]:
        if entry["id"] == "I2":
            entry["potential_provenance"]["frame"] = "biochemical_pH7"
            entry["potential_provenance"]["standard_concentration_mM"] = 1.0
            entry["potential_provenance"]["ionic_strength_M"] = 0.25
            entry["potential_provenance"]["free_mg_mM"] = 5.0
            entry["potential_provenance"]["transform"] = "undeclared_xform"
    frame_spec = parse_spec(frame_raw)
    frame_rep = tc.audit_spec(frame_spec)
    codes = {f["code"] for f in frame_rep["findings"]}
    assert {"frame_mismatch", "standard_state_mismatch", "unknown_transform", "condition_mismatch"} <= codes
    cond_quants = {
        f["details"]["quantity"]
        for f in frame_rep["findings"]
        if f["code"] == "condition_mismatch"
    }
    assert {"ionic_strength_M", "free_mg_mM"} <= cond_quants

    # 4. strict_sources=True catches missing provenance; PotentialSet passes strict_sources=True.
    bare_raw = _fr68_isomer_network(with_provenance=False)
    bare_spec = parse_spec(bare_raw)
    assert tc.audit_spec(bare_spec, strict_sources=False)["ok"] is True
    strict_rep = tc.audit_spec(bare_spec, strict_sources=True)
    assert strict_rep["ok"] is False
    assert any(f["code"] == "missing_provenance" for f in strict_rep["findings"])

    from tests.unit import test_species_registry_free_energies as tfe

    beard_raw = registry.with_potential_set(
        tfe.set_world(potential_set=registry.BEARD_2005_V2),
        registry.BEARD_2005_V2.name,
        proton_buffers={"Buf": 7.4},
    )
    beard_spec = parse_spec(beard_raw)
    assert tc.audit_spec(beard_spec, strict_sources=True)["ok"] is True
    # Cited dG_kJ_mol + pH-7 offset matches Beard ATP synthesis; sign slip (-36.03) is caught!
    pi_poly_offset = -math.log(1.0 + 1e-7 / 1.7783e-7) - math.log(1e7)
    atp_honest = registry.CitedReaction(
        id="atp_syn_beard",
        stoichiometry=(("ADP", -1), ("Pi", -1), ("H", -1), ("ATP", 1)),
        dG_kJ_mol=36.03,
        dG_RT_offset=pi_poly_offset,
        standard_concentration_mM=1000.0,
        source="Beard 2005 Table 2",
        tolerance_RT=1e-10,
    )
    assert tc.audit_spec(beard_spec, cited_reactions=(atp_honest,))["ok"] is True
    atp_sign_slip = dataclasses.replace(atp_honest, id="atp_sign_slip", dG_kJ_mol=-36.03)
    slip_rep = tc.audit_spec(beard_spec, cited_reactions=(atp_sign_slip,))
    assert slip_rep["ok"] is False
    assert any(f["code"] == "cited_reaction_mismatch" for f in slip_rep["findings"])

    # 5. Opt-in enforce=True runs inside parse_spec (check_definition).
    ph_raw["model"]["thermodynamic_references"] = dict(enforce=True, strict_sources=True)
    with pytest.raises(ConfigError, match="condition_mismatch"):
        parse_spec(copy.deepcopy(ph_raw))
    ph_raw["model"]["thermodynamic_references"]["transforms"] = [
        dict(id="ph_70_to_74", quantity="pH", from_value=7.0, to_value=7.4, source="Legendre")
    ]
    assert parse_spec(ph_raw) is not None


def test_fr68_cli_audit_thermodynamics(tmp_path, capsys):
    """CLI `cells audit-thermodynamics` prints JSON report and exits 0 (ok) or 2 (findings)."""
    honest_raw = _fr68_isomer_network(temperature_K=298.15, with_provenance=True)
    honest_path = tmp_path / "honest.json"
    honest_path.write_text(json.dumps(honest_raw))
    rc_ok = cli.main(["audit-thermodynamics", str(honest_path), "--strict-sources"])
    out_ok = json.loads(capsys.readouterr().out)
    assert rc_ok == 0
    assert out_ok["format"] == tc.FORMAT and out_ok["ok"] is True

    bad_raw = copy.deepcopy(honest_raw)
    for entry in bad_raw["model"]["species"]:
        if entry["id"] == "S":
            entry["potential_provenance"]["temperature_K"] = 310.15
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad_raw))
    rc_bad = cli.main(["audit-thermodynamics", str(bad_path), "--strict-sources"])
    out_bad = json.loads(capsys.readouterr().out)
    assert rc_bad == 2
    assert out_bad["ok"] is False
    assert any(f["code"] == "temperature_mismatch" for f in out_bad["findings"])

    # Standalone rational_nullspace exactness check on fractional stoichiometry.
    mat = [[Fraction(1), Fraction(-1, 2), Fraction(-1, 2)], [Fraction(-1), Fraction(1), Fraction(0)]]
    ns = tc.rational_nullspace(mat)
    assert ns == ((1, 1, 1),)
    assert all(
        sum(mat[i][j] * ns[0][j] for j in range(3)) == 0 for i in range(len(mat))
    )
    # Direct audit_reaction_network smoke check.
    net = tc.audit_reaction_network(
        [
            tc.NetworkEdge("e1", "cited_reaction", (("A", Fraction(-1)), ("B", Fraction(1))), Decimal("1.0"), Decimal("1e-12"), "s"),
            tc.NetworkEdge("e2", "cited_reaction", (("B", Fraction(-1)), ("C", Fraction(1))), Decimal("2.0"), Decimal("1e-12"), "s"),
            tc.NetworkEdge("e3", "cited_reaction", (("C", Fraction(-1)), ("A", Fraction(1))), Decimal("-3.0"), Decimal("1e-12"), "s"),
        ]
    )
    assert net["ok"] is True and net["loops"][0]["coefficients"] == {"e1": 1, "e2": 1, "e3": 1}


def test_fr68_review_regressions(tmp_path, capsys, monkeypatch):
    """Regression coverage for FR-68 review findings F1-F10."""
    import subprocess
    import sys
    from pathlib import Path

    # F1: importing thermodynamic_consistency must not import jax/jaxlib; R matches electrochemistry.
    assert tc.GAS_CONSTANT_J_MOL_K == GAS_R
    src_dir = Path(tc.__file__).resolve().parents[2]
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            f"import sys; sys.path.insert(0, {str(src_dir)!r}); "
            "import cells.registry.thermodynamic_consistency; "
            "assert 'jax' not in sys.modules and 'jaxlib' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    # F2: audit_spec and CLI inherit model-declared thermodynamic_references settings when omitted.
    raw = _fr68_isomer_network(with_provenance=False)
    raw["model"]["thermodynamic_references"] = dict(
        enforce=False, strict_sources=True, temperature_tolerance_K=15.0, loop_tolerance_RT=2e-3
    )
    spec = parse_spec(copy.deepcopy(raw))
    inherited = tc.audit_spec(spec)
    assert inherited["strict_sources"] is True
    assert inherited["ok"] is False
    assert any(f["code"] == "missing_provenance" for f in inherited["findings"])
    # Explicit override strict_sources=False wins over model setting, while loop_tolerance_RT=2e-3 inherits.
    planted_r3 = registry.CitedReaction(
        id="r3_corrupt",
        stoichiometry=(("I2", -1), ("S", 1)),
        dG_RT=1.65 + 1e-3,
        standard_concentration_mM=1000.0,
        source="Planted",
        independent=True,
    )
    assert tc.audit_spec(spec, strict_sources=False, cited_reactions=(planted_r3,))["ok"] is True
    assert (
        tc.audit_spec(
            spec, strict_sources=False, cited_reactions=(planted_r3,), loop_tolerance_RT=1e-4
        )["ok"]
        is False
    )
    cfg = tmp_path / "strict_model.json"
    cfg.write_text(json.dumps(raw))
    assert cli.main(["audit-thermodynamics", str(cfg)]) == 2
    assert json.loads(capsys.readouterr().out)["strict_sources"] is True
    assert cli.main(["audit-thermodynamics", str(cfg), "--no-strict-sources"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    # F3: invalid tolerances raise ConfigError (and CLI exits cleanly with code 2, never traceback).
    honest_raw = _fr68_isomer_network(with_provenance=True)
    honest_spec = parse_spec(copy.deepcopy(honest_raw))
    for bad_val in (float("nan"), float("inf"), -1.0, True):
        with pytest.raises(ConfigError):
            tc.audit_spec(honest_spec, temperature_tolerance_K=bad_val)
        with pytest.raises(ConfigError):
            tc.audit_spec(honest_spec, loop_tolerance_RT=bad_val)
        with pytest.raises(ConfigError):
            tc.audit_reaction_network([], loop_tolerance_RT=bad_val)
    honest_cfg = tmp_path / "honest_f3.json"
    honest_cfg.write_text(json.dumps(honest_raw))
    for arg in ("nan", "-1.0", "inf"):
        rc = cli.main(["audit-thermodynamics", str(honest_cfg), "--loop-tolerance-RT", arg])
        err = capsys.readouterr().err
        assert rc == 2 and "loop_tolerance_RT" in err

    # F4: standalone zero-stoichiometry edge is checked as a 1-edge unit loop.
    zero_bad = tc.audit_reaction_network(
        [tc.NetworkEdge("zero_edge", "cited_reaction", (), Decimal("5.0"), Decimal("1e-12"), "s")]
    )
    assert zero_bad["ok"] is False
    assert zero_bad["loops"][0]["coefficients"] == {"zero_edge": 1}
    assert math.isclose(zero_bad["loops"][0]["residual_RT"], 5.0, abs_tol=1e-12)
    zero_ok = tc.audit_reaction_network(
        [tc.NetworkEdge("zero_ok", "cited_reaction", (), Decimal("0.0"), Decimal("1e-12"), "s")]
    )
    assert zero_ok["ok"] is True and zero_ok["loops"][0]["coefficients"] == {"zero_ok": 1}

    # F5: duplicate edge IDs refused in audit_reaction_network; colliding Stage C entries disambiguated.
    dup_edges = [
        tc.NetworkEdge("dup", "cited_reaction", (("A", Fraction(-1)), ("B", Fraction(1))), Decimal("1.0"), Decimal("1e-12"), "s"),
        tc.NetworkEdge("dup", "cited_reaction", (("A", Fraction(-1)), ("B", Fraction(1))), Decimal("2.0"), Decimal("1e-12"), "s"),
    ]
    with pytest.raises(ConfigError, match="Duplicate network edge id"):
        tc.audit_reaction_network(dup_edges)
    from cells.registry import laws as law_registry
    from cells.registry.kind_registry import FreeEnergyEntry
    from tests.unit import test_cycle_kind as ck
    from tests.unit import test_kinds_lifecycle_declarations as kl

    fe = FreeEnergyEntry(
        (("S", -1), ("I1", 1)), dG_RT=1.65, c0=1000.0, law_id=kl.PUMP.law_id, mode="pump"
    )
    monkeypatch.setattr(
        registry,
        "declared_free_energies",
        lambda _spec: (("Kind A", (fe,)), ("Kind B", (fe,))),
    )
    with law_registry.scope(law_registry.BUILTIN.extended(*ck.TEST_LAWS, kl.PUMP)):
        fe_rep = tc.audit_spec(honest_spec)
    assert fe_rep["ok"] is True
    assert len({c["id"] for c in fe_rep["cycles"]}) == 2
    monkeypatch.undo()

    # F6: rational_nullspace works on float rows (no AssertionError) and refuses ragged / non-finite.
    assert tc.rational_nullspace([[0.3, -0.1, -0.2]]) == ((1, 3, 0), (2, 0, 3))
    assert tc.rational_nullspace([[0.3, -0.1, -0.2], [-0.1, 0.2, -0.1]]) == ((1, 1, 1),)
    with pytest.raises(ValueError, match="Ragged"):
        tc.rational_nullspace([[1, 0], [1]])
    with pytest.raises(ValueError, match="Non-finite"):
        tc.rational_nullspace([[float("nan"), 1.0]])

    # F7: two-form pseudo-form B[+H] is accepted in thermodynamic_references and cited_reactions.
    mu_hb = planted(7.2, 1000.0, 0.0, 0.0)
    built_tf = registry.build(
        [
            dict(id="H", standard_mu_RT=0.0),
            dict(id="B", standard_mu_RT=0.0, protonated_standard_mu_RT=mu_hb),
        ],
        1000.0,
        thermodynamic_references=dict(
            reactions=[
                dict(
                    id="cited_hb",
                    stoichiometry={"B": -1, "H": -1, "B[+H]": 1},
                    dG_RT=mu_hb,
                    standard_concentration_mM=1000.0,
                    source="Buffer table",
                )
            ]
        ),
    )
    tf_spec = SimpleNamespace(
        model=SimpleNamespace(species_registry=built_tf, species_ids=("H", "B"), valence=(1, -1))
    )
    tf_ok = tc.audit_spec(tf_spec)
    assert tf_ok["ok"] is True and tf_ok["summary"]["independent_loops"] == 1
    assert abs(tf_ok["loops"][0]["residual_RT"]) < 1e-13
    bad_hb = registry.CitedReaction(
        id="cited_hb_slip",
        stoichiometry=(("B", -1), ("H", -1), ("B[+H]", 1)),
        dG_RT=mu_hb + 1e-3,
        standard_concentration_mM=1000.0,
        source="Slipped",
    )
    assert tc.audit_spec(tf_spec, cited_reactions=(bad_hb,))["ok"] is False

    # F8: invalid direct Python CitedReaction / ConditionTransform instances raise ConfigError.
    with pytest.raises(ConfigError):
        tc.audit_spec(
            honest_spec,
            cited_reactions=(registry.CitedReaction("no_val", (("S", -1), ("I1", 1)), "S"),),
        )
    with pytest.raises(ConfigError):
        tc.audit_spec(
            honest_spec,
            cited_reactions=(
                registry.CitedReaction("nan_val", (("S", -1), ("I1", 1)), "S", dG_RT=float("nan")),
            ),
        )
    with pytest.raises(ConfigError):
        tc.audit_spec(
            honest_spec,
            transforms=(registry.ConditionTransform("same", "pH", 7.0, 7.0, "S"),),
        )

    # F9: entry citing a transform whose quantity/endpoints don't match emits inapplicable_transform.
    f9_raw = _fr68_isomer_network(with_provenance=True)
    for entry in f9_raw["model"]["species"]:
        if entry["id"] == "S":
            entry["potential_provenance"]["transform"] = "wrong_range"
    f9_spec = parse_spec(f9_raw)
    wrong_t = registry.ConditionTransform("wrong_range", "pH", 6.0, 8.0, "Table")
    f9_rep = tc.audit_spec(f9_spec, transforms=(wrong_t,))
    assert f9_rep["ok"] is False
    assert any(f["code"] == "inapplicable_transform" for f in f9_rep["findings"])
    right_t = registry.ConditionTransform("wrong_range", "pH", 7.0, 7.4, "Table")
    assert tc.audit_spec(f9_spec, transforms=(right_t,))["ok"] is True

    # F10: _ConditionGraph.partition is order-independent near floating-point tolerance.
    g = tc._ConditionGraph((), 1e-9)
    p1 = g.partition("pH", [("a", 0.0), ("b", 0.7e-9), ("c", 1.4e-9)])
    p2 = g.partition("pH", [("a", 0.0), ("c", 1.4e-9), ("b", 0.7e-9)])
    assert len(p1) == 1 and len(p2) == 1


def test_fr68_joint_feasibility_certification(tmp_path, capsys):
    """FR-68 exact rational joint-feasibility certification (Farkas's lemma over Q):
    ID-order invariance across all 6 permutations of the 3-estimate counterexample (network,
    audit_spec, CLI), multi-step cycle cancellation hidden from RREF basis, exact 0.0 vs
    positive loop_tolerance_RT certification labeling, degenerate cases, and 30-edge stress test."""
    import itertools
    import random
    import time

    ab = (("A", Fraction(-1)), ("B", Fraction(1)))

    # 1. Three independent estimates of A -> B: (0, +1.5, -1.5 RT), each ±1.0 RT (infeasible)
    #    and (0, +1.0, -1.0 RT) (tight feasible boundary) across all 3! = 6 ID permutations.
    base_raw = sheet_with_buffer()
    base_spec = parse_spec(copy.deepcopy(base_raw))
    ids = ("e1", "e2", "e3")

    for perm in itertools.permutations(ids):
        id_zero, id_pos, id_neg = perm
        infeas_edges = [
            tc.NetworkEdge(id_zero, "cited_reaction", ab, Decimal("0.0"), Decimal("1.0"), "s0"),
            tc.NetworkEdge(id_pos, "cited_reaction", ab, Decimal("1.5"), Decimal("1.0"), "s1"),
            tc.NetworkEdge(id_neg, "cited_reaction", ab, Decimal("-1.5"), Decimal("1.0"), "s2"),
        ]
        net = tc.audit_reaction_network(infeas_edges)
        assert net["ok"] is False
        assert net["certification"] == "joint_feasibility"
        assert net["joint_feasible"] is False
        assert net["witness_potentials_RT"] is None
        cert = net["infeasibility_certificate"]
        assert cert is not None
        assert cert["coefficients"] == {id_pos: 1, id_neg: -1}
        assert math.isclose(cert["residual_RT"], 3.0, rel_tol=0.0, abs_tol=1e-12)
        assert cert["residual_RT"] > cert["band_RT"]
        assert any(
            f["code"] == "loop_closure_violation"
            and set(f["details"]["coefficients"]) == {id_pos, id_neg}
            and math.isclose(abs(f["details"]["residual_RT"]), 3.0, rel_tol=0.0, abs_tol=1e-12)
            for f in net["findings"]
        )
        if id_zero == "e1":
            # When the 0 RT edge is the RREF pivot, both basis loops pass individually, yet
            # joint-feasibility certification catches and emits the violating (+1.5, -1.5) cycle.
            rref_loops = [lp for lp in net["loops"] if lp["source"] == "rref_basis"]
            cert_loops = [
                lp for lp in net["loops"] if lp["source"] == "joint_feasibility_certificate"
            ]
            assert len(rref_loops) == 2 and all(lp["ok"] for lp in rref_loops)
            assert len(cert_loops) == 1 and cert_loops[0]["ok"] is False
            assert any(f["scope"] == "loop:joint_feasibility" for f in net["findings"])

        # End-to-end audit_spec + CLI (charge-balanced Na -> K, both valence +1).
        infeas_cited = (
            registry.CitedReaction(
                id_zero, (("Na", -1), ("K", 1)), "est_0", dG_RT=0.0, tolerance_RT=1.0,
                independent=True,
            ),
            registry.CitedReaction(
                id_pos, (("Na", -1), ("K", 1)), "est_pos", dG_RT=1.5, tolerance_RT=1.0,
                independent=True,
            ),
            registry.CitedReaction(
                id_neg, (("Na", -1), ("K", 1)), "est_neg", dG_RT=-1.5, tolerance_RT=1.0,
                independent=True,
            ),
        )
        rep = tc.audit_spec(base_spec, cited_reactions=infeas_cited)
        assert rep["ok"] is False
        assert rep["certification"] == "joint_feasibility"
        assert rep["joint_feasible"] is False
        assert rep["summary"]["certification"] == "joint_feasibility"
        assert rep["summary"]["joint_feasible"] is False
        assert rep["summary"]["independent_loops"] == 2
        assert rep["infeasibility_certificate"]["coefficients"] == {
            f"cited:{id_pos}": 1,
            f"cited:{id_neg}": -1,
        }
        raw_infeas = copy.deepcopy(base_raw)
        raw_infeas["model"]["thermodynamic_references"] = dict(
            reactions=[
                dict(
                    id=id_zero,
                    stoichiometry={"Na": -1, "K": 1},
                    dG_RT=0.0,
                    tolerance_RT=1.0,
                    source="est_0",
                    independent=True,
                ),
                dict(
                    id=id_pos,
                    stoichiometry={"Na": -1, "K": 1},
                    dG_RT=1.5,
                    tolerance_RT=1.0,
                    source="est_pos",
                    independent=True,
                ),
                dict(
                    id=id_neg,
                    stoichiometry={"Na": -1, "K": 1},
                    dG_RT=-1.5,
                    tolerance_RT=1.0,
                    source="est_neg",
                    independent=True,
                ),
            ]
        )
        cfg_path = tmp_path / f"infeas_{'_'.join(perm)}.json"
        cfg_path.write_text(json.dumps(raw_infeas))
        rc = cli.main(["audit-thermodynamics", str(cfg_path)])
        cli_out = json.loads(capsys.readouterr().out)
        assert rc == 2
        assert cli_out["ok"] is False
        assert cli_out["certification"] == "joint_feasibility"
        assert cli_out["joint_feasible"] is False

        # Feasible 4th case: (0, +1.0, -1.0 RT) with ±1.0 RT -> exact tight witness mu_B - mu_A = 0.
        feas_edges = [
            tc.NetworkEdge(id_zero, "cited_reaction", ab, Decimal("0.0"), Decimal("1.0"), "s0"),
            tc.NetworkEdge(id_pos, "cited_reaction", ab, Decimal("1.0"), Decimal("1.0"), "s1"),
            tc.NetworkEdge(id_neg, "cited_reaction", ab, Decimal("-1.0"), Decimal("1.0"), "s2"),
        ]
        net_ok = tc.audit_reaction_network(feas_edges)
        assert net_ok["ok"] is True
        assert net_ok["certification"] == "joint_feasibility"
        assert net_ok["joint_feasible"] is True
        assert net_ok["infeasibility_certificate"] is None
        mu = net_ok["witness_potentials_RT"]
        assert mu is not None and set(mu) == {"A", "B"}
        for edge in feas_edges:
            assert abs((mu["B"] - mu["A"]) - float(edge.dG_RT)) <= float(edge.band_RT) + 1e-12

        feas_cited = (
            registry.CitedReaction(
                id_zero, (("Na", -1), ("K", 1)), "est_0", dG_RT=0.0, tolerance_RT=1.0,
                independent=True,
            ),
            registry.CitedReaction(
                id_pos, (("Na", -1), ("K", 1)), "est_pos", dG_RT=0.9, tolerance_RT=1.0,
                independent=True,
            ),
            registry.CitedReaction(
                id_neg, (("Na", -1), ("K", 1)), "est_neg", dG_RT=-0.9, tolerance_RT=1.0,
                independent=True,
            ),
        )
        rep_ok = tc.audit_spec(base_spec, cited_reactions=feas_cited)
        assert rep_ok["ok"] is True
        assert rep_ok["certification"] == "joint_feasibility"
        assert rep_ok["joint_feasible"] is True
        w_spec = rep_ok["witness_potentials_RT"]
        assert abs((w_spec["K"] - w_spec["Na"]) - 0.0) <= 1.0 + 1e-12
        assert abs((w_spec["K"] - w_spec["Na"]) - 0.9) <= 1.0 + 1e-12
        assert abs((w_spec["K"] - w_spec["Na"]) - (-0.9)) <= 1.0 + 1e-12

        if id_zero in ("e1", "e2") and id_pos == "e3":
            # Verify CLI exit 0 on feasible configs (both pivot-zero and pivot-nonzero ID orders).
            raw_feas = copy.deepcopy(raw_infeas)
            for rxn in raw_feas["model"]["thermodynamic_references"]["reactions"]:
                if rxn["id"] == id_pos:
                    rxn["dG_RT"] = 0.9
                elif rxn["id"] == id_neg:
                    rxn["dG_RT"] = -0.9
            cfg_ok = tmp_path / f"feas_{'_'.join(perm)}.json"
            cfg_ok.write_text(json.dumps(raw_feas))
            rc_ok = cli.main(["audit-thermodynamics", str(cfg_ok)])
            cli_ok = json.loads(capsys.readouterr().out)
            assert rc_ok == 0 and cli_ok["ok"] is True and cli_ok["joint_feasible"] is True

    # 2. Multi-step 4-species bridge network where both RREF basis loops pass (|2.5| <= 3.0),
    #    yet eliminating the shared B->C bridge yields cycle e1 - e3 - e4 + e5 (5.0 > 4.0 RT).
    bridge_defs = [
        ("e1", (("A", Fraction(-1)), ("B", Fraction(1))), Decimal("0.0")),
        ("e2", (("B", Fraction(-1)), ("C", Fraction(1))), Decimal("0.0")),
        ("e3", (("C", Fraction(-1)), ("D", Fraction(1))), Decimal("0.0")),
        ("e4", (("A", Fraction(-1)), ("C", Fraction(1))), Decimal("-2.5")),
        ("e5", (("B", Fraction(-1)), ("D", Fraction(1))), Decimal("2.5")),
    ]
    bridge_edges = [
        tc.NetworkEdge(eid, "cited_reaction", st, dg, Decimal("1.0"), "bridge")
        for eid, st, dg in bridge_defs
    ]
    bridge_rep = tc.audit_reaction_network(bridge_edges)
    rref_bridge = [lp for lp in bridge_rep["loops"] if lp["source"] == "rref_basis"]
    assert len(rref_bridge) == 2 and all(lp["ok"] for lp in rref_bridge)
    assert bridge_rep["ok"] is False
    assert bridge_rep["certification"] == "joint_feasibility"
    assert bridge_rep["joint_feasible"] is False
    assert bridge_rep["infeasibility_certificate"]["coefficients"] == {
        "e1": 1,
        "e3": -1,
        "e4": -1,
        "e5": 1,
    }
    assert math.isclose(bridge_rep["infeasibility_certificate"]["residual_RT"], 5.0, abs_tol=1e-12)

    rng = random.Random(2026)
    id_pool = ["x0", "x1", "x2", "x3", "x4"]
    for _ in range(15):
        shuffled_ids = id_pool[:]
        rng.shuffle(shuffled_ids)
        rename = dict(zip([d[0] for d in bridge_defs], shuffled_ids, strict=True))
        perm_edges = [
            tc.NetworkEdge(rename[eid], "cited_reaction", st, dg, Decimal("1.0"), "bridge")
            for eid, st, dg in bridge_defs
        ]
        rng.shuffle(perm_edges)
        p_rep = tc.audit_reaction_network(perm_edges)
        assert p_rep["ok"] is False
        assert p_rep["joint_feasible"] is False
        assert p_rep["infeasibility_certificate"]["coefficients"] == {
            rename["e1"]: 1,
            rename["e3"]: -1,
            rename["e4"]: -1,
            rename["e5"]: 1,
        }

    # Relaxing e4, e5 to ±1.9 makes the bridge network jointly feasible (3.8 <= 4.0).
    bridge_ok = tc.audit_reaction_network(
        [
            tc.NetworkEdge(
                eid,
                "cited_reaction",
                st,
                Decimal("-1.9") if eid == "e4" else (Decimal("1.9") if eid == "e5" else dg),
                Decimal("1.0"),
                "bridge",
            )
            for eid, st, dg in bridge_defs
        ]
    )
    assert bridge_ok["ok"] is True and bridge_ok["joint_feasible"] is True
    mu_b = bridge_ok["witness_potentials_RT"]
    for eid, st, dg in bridge_defs:
        target = -1.9 if eid == "e4" else (1.9 if eid == "e5" else float(dg))
        pred = sum(float(nu) * mu_b[sp] for sp, nu in st)
        assert abs(pred - target) <= 1.0 + 1e-12

    # 3. Exact 0.0 vs positive loop_tolerance_RT certification labeling, plus degenerate/tree cases.
    empty_def = tc.audit_reaction_network([])
    assert empty_def["ok"] is True and empty_def["certification"] == "joint_feasibility"
    assert empty_def["joint_feasible"] is True and empty_def["witness_potentials_RT"] == {}
    empty_zero = tc.audit_reaction_network([], loop_tolerance_RT=0.0)
    assert empty_zero["certification"] == "joint_feasibility"
    assert empty_zero["joint_feasible"] is True
    empty_pos = tc.audit_reaction_network([], loop_tolerance_RT=2.0)
    assert empty_pos["certification"] == "basis_cycles_only"
    assert empty_pos["joint_feasible"] is None
    assert empty_pos["witness_potentials_RT"] is None

    # Tree network (full column rank, d == 0): exact witness potential, zero loops.
    bc = (("B", Fraction(-1)), ("C", Fraction(1)))
    ca = (("C", Fraction(-1)), ("A", Fraction(1)))
    tree_edges = [
        tc.NetworkEdge("t1", "cited_reaction", ab, Decimal("1.25"), Decimal("0"), "t"),
        tc.NetworkEdge("t2", "cited_reaction", bc, Decimal("-0.75"), Decimal("0"), "t"),
    ]
    tree_rep = tc.audit_reaction_network(tree_edges)
    assert tree_rep["ok"] is True and tree_rep["joint_feasible"] is True and tree_rep["loops"] == []
    mu_t = tree_rep["witness_potentials_RT"]
    assert math.isclose(mu_t["B"] - mu_t["A"], 1.25, abs_tol=1e-12)
    assert math.isclose(mu_t["C"] - mu_t["B"], -0.75, abs_tol=1e-12)

    # Zero-stoichiometry and cancelling-stoichiometry edges (r == 0).
    cancel_st = (("A", Fraction(1)), ("A", Fraction(-1)))
    cancel_ok = tc.audit_reaction_network(
        [tc.NetworkEdge("c0", "cited_reaction", cancel_st, Decimal("0.5"), Decimal("1.0"), "s")]
    )
    assert cancel_ok["ok"] is True and cancel_ok["joint_feasible"] is True
    cancel_bad = tc.audit_reaction_network(
        [tc.NetworkEdge("c1", "cited_reaction", cancel_st, Decimal("-2.0"), Decimal("1.0"), "s")]
    )
    assert cancel_bad["ok"] is False and cancel_bad["joint_feasible"] is False
    assert cancel_bad["infeasibility_certificate"]["coefficients"] == {"c1": -1}

    # Exact zero-tolerance mode (loop_tolerance_RT == 0.0) certifies joint_feasibility with b_e = 0.
    exact_cycle = [
        tc.NetworkEdge("z1", "cited_reaction", ab, Decimal("1.0"), Decimal("1.0"), "s"),
        tc.NetworkEdge("z2", "cited_reaction", bc, Decimal("2.0"), Decimal("1.0"), "s"),
        tc.NetworkEdge("z3", "cited_reaction", ca, Decimal("-3.0"), Decimal("1.0"), "s"),
    ]
    z_ok = tc.audit_reaction_network(exact_cycle, loop_tolerance_RT=0.0)
    assert z_ok["ok"] is True and z_ok["certification"] == "joint_feasibility"
    assert z_ok["joint_feasible"] is True
    z3_pert = Decimal("-3.0") + Decimal("1e-25")
    perturbed_cycle = exact_cycle[:2] + [
        tc.NetworkEdge("z3", "cited_reaction", ca, z3_pert, Decimal("1.0"), "s"),
    ]
    z_bad = tc.audit_reaction_network(perturbed_cycle, loop_tolerance_RT=0.0)
    assert z_bad["ok"] is False and z_bad["certification"] == "joint_feasibility"
    assert z_bad["joint_feasible"] is False

    # Explicit positive scalar override labels basis_cycles_only and joint_feasible=None.
    pivot_zero_edges = [
        tc.NetworkEdge("e1", "cited_reaction", ab, Decimal("0.0"), Decimal("1.0"), "s0"),
        tc.NetworkEdge("e2", "cited_reaction", ab, Decimal("1.5"), Decimal("1.0"), "s1"),
        tc.NetworkEdge("e3", "cited_reaction", ab, Decimal("-1.5"), Decimal("1.0"), "s2"),
    ]
    override_rep = tc.audit_reaction_network(pivot_zero_edges, loop_tolerance_RT=2.0)
    assert override_rep["certification"] == "basis_cycles_only"
    assert override_rep["joint_feasible"] is None
    assert override_rep["witness_potentials_RT"] is None
    assert override_rep["infeasibility_certificate"] is None
    assert override_rep["ok"] is True
    spec_override = tc.audit_spec(base_spec, loop_tolerance_RT=2.0)
    assert spec_override["certification"] == "basis_cycles_only"
    assert spec_override["joint_feasible"] is None
    assert spec_override["summary"]["certification"] == "basis_cycles_only"
    assert spec_override["summary"]["joint_feasible"] is None

    # Invalid negative band / non-finite dG_RT refused with ConfigError.
    with pytest.raises(ConfigError, match="band_RT"):
        tc.audit_reaction_network(
            [tc.NetworkEdge("neg_b", "cited_reaction", ab, Decimal("0.0"), Decimal("-0.1"), "s")]
        )
    with pytest.raises(ConfigError, match="dG_RT"):
        tc.audit_reaction_network(
            [tc.NetworkEdge("nan_g", "cited_reaction", ab, Decimal("NaN"), Decimal("0.1"), "s")]
        )

    # 4. Performance / stress check: 15-species, 30-edge coupled network (< 0.5 s).
    stress_rng = random.Random(68)
    n_sp, n_edges = 15, 30
    sp_names = [f"S{i}" for i in range(n_sp)]
    mu_true = {sp: Decimal(stress_rng.randint(-200, 200)) / Decimal(10) for sp in sp_names}
    stress_edges = []
    for e_idx in range(n_edges):
        if e_idx < n_sp - 1:
            stoich = ((sp_names[e_idx], Fraction(-1)), (sp_names[e_idx + 1], Fraction(1)))
        elif e_idx == n_edges - 1:
            stoich = (
                (sp_names[0], Fraction(-1)),
                (sp_names[3], Fraction(1, 2)),
                (sp_names[7], Fraction(1, 2)),
            )
        else:
            a_sp, b_sp = stress_rng.sample(sp_names, 2)
            stoich = ((a_sp, Fraction(-1)), (b_sp, Fraction(1)))
        exact_dg = sum(
            Decimal(nu.numerator) / Decimal(nu.denominator) * mu_true[sp]
            for sp, nu in stoich
        )
        jitter = Decimal(stress_rng.randint(-8, 8)) / Decimal(100)
        stress_edges.append(
            tc.NetworkEdge(
                f"rxn_{e_idx:02d}", "cited_reaction", stoich, exact_dg + jitter, Decimal("0.1"),
                "stress",
            )
        )

    t0 = time.perf_counter()
    stress_ok = tc.audit_reaction_network(stress_edges)
    dt_feas = time.perf_counter() - t0
    assert dt_feas < 0.5, f"Feasible 30-edge solve took {dt_feas:.3f}s"
    assert stress_ok["ok"] is True and stress_ok["joint_feasible"] is True
    mu_s = stress_ok["witness_potentials_RT"]
    for edge in stress_edges:
        pred = sum(float(nu) * mu_s[sp] for sp, nu in edge.stoichiometry)
        assert abs(pred - float(edge.dG_RT)) <= float(edge.band_RT) + 1e-11

    corrupt_last = dataclasses.replace(
        stress_edges[-1], dG_RT=stress_edges[-1].dG_RT + Decimal("2.0")
    )
    stress_infeas_edges = stress_edges[:-1] + [corrupt_last]
    t1 = time.perf_counter()
    stress_bad = tc.audit_reaction_network(stress_infeas_edges)
    dt_infeas = time.perf_counter() - t1
    assert dt_infeas < 0.5, f"Infeasible 30-edge solve took {dt_infeas:.3f}s"
    assert stress_bad["ok"] is False and stress_bad["joint_feasible"] is False
    cert_s = stress_bad["infeasibility_certificate"]
    assert cert_s is not None and abs(cert_s["residual_RT"]) > cert_s["band_RT"]
    # Independently verify S @ c == 0 for the returned stress certificate.
    edge_by_id = {e.id: e for e in stress_infeas_edges}
    for sp in sp_names:
        net_sp = sum(
            c * next((nu for s, nu in edge_by_id[eid].stoichiometry if s == sp), Fraction(0))
            for eid, c in cert_s["coefficients"].items()
        )
        assert net_sp == 0



