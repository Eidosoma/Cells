"""FR-89 extended passive saturable refusal matrix and admission tests
split from test_species_reactions_refusals.py."""

import pytest

from cells.definitions import pump_composite_spec as cs
from cells.definitions.specs import ConfigError, parse_spec
from cells.operators import species_reactions as sr
from tests.unit.test_species_reactions_refusals import (
    _fr89_base_world,
    _fr89_buffered_rotor_world,
    _fr89_reaction,
)
from validation.tissue import species_reactions_fixtures as rfx


@pytest.mark.parametrize(
    ("label", "builder", "pattern"),
    [
        (
            "R1_open_source",
            lambda: _fr89_base_world(
                reactions=[_fr89_reaction(reactants={}, products={"S": 1}, saturation_mM={})]
            ),
            "must be closed",
        ),
        (
            "R2_no_change",
            lambda: _fr89_base_world(
                reactions=[_fr89_reaction(reactants={"S": 1}, products={"S": 1}, saturation_mM={})]
            ),
            "changes no species",
        ),
        (
            "R3_charge_imbalance",
            lambda: _fr89_base_world(
                extra_species=("P",),
                species=[
                    {**rfx.species("K", moieties={"k": 1}, mu=0.0), "counter_ion": True},
                    rfx.species("S", moieties={"k": 1}, mu=0.0),
                ],
                reactions=[_fr89_reaction(reactants={"K": 1}, products={"S": 1}, saturation_mM={})],
            ),
            "changes the net charge",
        ),
        (
            "R4_mol17_refused",
            lambda: _fr89_base_world(
                reactions=[
                    _fr89_reaction(reactants={"S": 17}, products={"P": 17}, saturation_mM={})
                ]
            ),
            "side molecularity above 16",
        ),
        (
            "R4_legacy_mol4_refused",
            lambda: _fr89_base_world(
                reactions=[rfx.passive("p4", {"cells": ["cell_0"]}, {"S": 4}, {"P": 4}, 1.0)]
            ),
            "molecularity above 3",
        ),
        (
            "R5_share_bool",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(affinity_share=True)]),
            "affinity_share must be an integer",
        ),
        (
            "R5_share_zero",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(affinity_share=0)]),
            "affinity_share must be an integer",
        ),
        (
            "R5_share_nine",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(affinity_share=9)]),
            "affinity_share must be an integer",
        ),
        (
            "R5_share_float",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(affinity_share=2.0)]),
            "affinity_share must be an integer",
        ),
        (
            "R6_denom_convenience_refused",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(denominator="convenience")]),
            "denominator must be one of common_modular, independent",
        ),
        (
            "R6_denom_unknown",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(denominator="hill")]),
            "denominator must be one of common_modular, independent",
        ),
        (
            "R7_sat_not_dict",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(saturation_mM=0.5)]),
            "saturation_mM must be a mapping",
        ),
        (
            "R7_sat_non_participant",
            lambda: _fr89_base_world(
                reactions=[_fr89_reaction(catalyst="E", saturation_mM={"S": 0.5, "E": 0.5})]
            ),
            "does not participate as a reactant or product",
        ),
        (
            "R7_sat_non_positive",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(saturation_mM={"S": 0.0})]),
            "must be > 0",
        ),
        (
            "R7_sat_nan",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(saturation_mM={"S": float("nan")})]),
            "finite number",
        ),
        (
            "R8_rate_key_mismatch_with_cat",
            lambda: _fr89_base_world(
                reactions=[
                    {**_fr89_reaction(catalyst=None), "catalyst": "E"}  # max_rate with catalyst
                ]
            ),
            "catalytic_rate_per_s",
        ),
        (
            "R8_rate_key_mismatch_no_cat",
            lambda: _fr89_base_world(
                reactions=[
                    {**_fr89_reaction(catalyst="E"), "catalyst": None}  # k_cat without catalyst
                ]
            ),
            "max_rate_mM_per_s",
        ),
        (
            "R8_rate_zero",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(rate=0.0)]),
            "must be > 0",
        ),
        (
            "R9_cat_unlisted",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(catalyst="NOPE")]),
            "not a listed species",
        ),
        (
            "R9_cat_is_reactant",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(catalyst="S")]),
            "catalyst is read, never written",
        ),
        (
            "R10_basal_one",
            lambda: _fr89_base_world(
                reactions=[
                    _fr89_reaction(
                        factors=[
                            {
                                "law": "hill_activation",
                                "species": "R",
                                "half_saturation_mM": 0.5,
                                "hill_coefficient": 2.0,
                                "basal_fraction": 1.0,
                            }
                        ]
                    )
                ]
            ),
            r"basal_fraction must lie in \[0, 1\)",
        ),
        (
            "R10_basal_negative",
            lambda: _fr89_base_world(
                reactions=[
                    _fr89_reaction(
                        factors=[
                            {
                                "law": "hill_inhibition",
                                "species": "R",
                                "half_saturation_mM": 0.5,
                                "hill_coefficient": 2.0,
                                "basal_fraction": -0.1,
                            }
                        ]
                    )
                ]
            ),
            "must be >= 0",
        ),
        (
            "R10_basal_on_driven_refused",
            lambda: _fr89_base_world(
                reactions=[
                    rfx.mass_action(
                        "ma",
                        {"cells": ["cell_0"]},
                        {"S": 1},
                        {"P": 1},
                        1.0,
                        factors=[
                            {
                                "law": "hill_activation",
                                "species": "R",
                                "half_saturation_mM": 0.5,
                                "hill_coefficient": 2.0,
                                "basal_fraction": 0.1,
                            }
                        ],
                    )
                ]
            ),
            "factor",
        ),
        (
            "R11_unknown_key",
            lambda: _fr89_base_world(reactions=[{**_fr89_reaction(), "extra": 1}]),
            "unknown=.*extra",
        ),
        (
            "R12_held_bath_site",
            lambda: _fr89_base_world(reactions=[_fr89_reaction(sites={"outside": ["bath"]})]),
            "held bath",
        ),
        (
            "R13_model_moiety_violation",
            lambda: _fr89_base_world(
                moieties=[{"id": "S_only", "weights": {"S": 1}}],
                reactions=[_fr89_reaction()],
            ),
            "changes moiety S_only by -1 per turnover",
        ),
        (
            "R14_registry_potential_mismatch",
            lambda: _fr89_base_world(registry_mu={"S": 9.0, "P": -0.5}),
            "one authority for each standard potential",
        ),
        (
            "R15_inert_buffer_named",
            lambda: _fr89_buffered_rotor_world(
                extra_listed=(rfx.species("B", moieties={"b": 1}, mu=0.0),)
            ),
            "B",
        ),
        (
            "R16_multi_ligand_buffer",
            lambda: _fr89_buffered_rotor_world(multi_ligand=True, with_rotor=False),
            "monoprotic one-site proton buffer",
        ),
        (
            "R17_v1_buffer_with_ndh2",
            lambda: _fr89_buffered_rotor_world(use_rapid_binding=False, with_ndh2=True),
            "material term",
        ),
        (
            "R18_driven_beside_rotor",
            lambda: _fr89_buffered_rotor_world(
                reactions=[rfx.mass_action("ma", {"cells": ["cell_0"]}, {"S": 1}, {"P": 1}, 1.0)]
            ),
            "only passive closed reactions",
        ),
        (
            "R18_templates_beside_rotor",
            lambda: _fr89_buffered_rotor_world(with_templates=True),
            "cells.operator.scheduled_cell_replacement@1|cell-replacement templates are refused",
        ),
        (
            "R19_gpu_beside_rotor",
            lambda: _fr89_buffered_rotor_world(backend="gpu"),
            "cpu backend only",
        ),
        (
            "R19_rk4",
            lambda: _fr89_base_world(solver="rk4"),
            "refuses RK4",
        ),
        (
            "R20_volume_changer_beside_buffer",
            lambda: _fr89_buffered_rotor_world(with_water=True),
            "counts bound ligands twice|volume-changing operator",
        ),
        (
            "R20_reaction_on_cfe_port",
            lambda: _fr89_buffered_rotor_world(with_cfe_port_route=True, with_rotor=False),
            "continuum_field_exchange@1",
        ),
        (
            "R21_exact_patch_heat",
            lambda: (
                lambda r: (
                    r["model"].update(
                        heat_bookings={"membranes": "cells.heat.exact_free_energy_heat@1"}
                    ),
                    r,
                )[1]
            )(_fr89_base_world()),
            "cells.heat.exact_free_energy_heat@1",
        ),
        (
            "R21_initially_empty_passive",
            lambda: (
                lambda r: (
                    r["model"].update(initially_empty={"ecs_0": ["S"]}),
                    r["model"]["extracellular"][1]["initial_amount_fmol"].update(S=0.0),
                    r,
                )[2]
            )(_fr89_base_world(reactions=[_fr89_reaction(sites={"outside": ["ecs_0"]})])),
            "require driven mass action",
        ),
    ],
)
def test_fr89_refusals_fail_closed(label, builder, pattern):
    with pytest.raises(ConfigError, match=pattern):
        parse_spec(builder())


def test_fr89_admission_round_trip_parameters_and_fr68_loop_closure():
    """FR-89 valid admission (mol 12, both denominators, catalyst + basal-Hill beside
    cells.binding.rapid_binding@1 + rotor), exact to_dict round-trip, parameters() units, and
    FR-68 thermodynamic loop closure."""
    from cells.registry import thermodynamic_consistency as tc

    # 1. Admission beside monoprotic cells.binding.rapid_binding@1 + rotor with catalyst & factor.
    spec_buf = parse_spec(_fr89_buffered_rotor_world())
    assert parse_spec(cs.to_dict(spec_buf)) == spec_buf
    rxn_decl = next(d for o, d, _ in cs.entries(spec_buf) if o.LAW_ID == sr.LAW_ID)
    p_info = sr.parameters(rxn_decl.reactions[0])
    assert p_info["law"] == sr.PASSIVE_SATURABLE_LAW
    assert p_info["units"][sr.CATALYTIC_RATE] == "1/s"
    assert p_info["parameters"]["catalyst"] == "E"
    assert p_info["parameters"]["denominator"] == "common_modular"
    assert p_info["factors"][0]["basal_fraction"] == 0.1

    # 2. Maximum side molecularity 12 admitted cleanly + both denominators + empty saturation.
    raw_12 = _fr89_base_world(
        reactions=[
            _fr89_reaction(
                rid="mol12",
                reactants={"S": 12},
                products={"P": 12},
                saturation_mM={},
                denominator="independent",
                affinity_share=8,
            )
        ]
    )
    spec_12 = parse_spec(raw_12)
    assert parse_spec(cs.to_dict(spec_12)) == spec_12
    assert sr.parameters(spec_12.model.operators[0].reactions[0])["units"][sr.MAX_RATE] == "mM/s"

    # Direct template guard check on buffered_proton_composition.passive_reactions_refusal:
    from dataclasses import replace as dc_replace

    from cells.registry import buffered_proton_composition as bpc

    reason_tmpl = bpc.passive_reactions_refusal(
        spec_buf, dc_replace(rxn_decl, templates=(("T", (("rev_sat", 0.5),)),))
    )
    assert reason_tmpl is not None and "cell-replacement templates are refused" in reason_tmpl

    # 3. FR-68 thermodynamic_consistency.audit_spec classifies FR-89 passive reactions as passive
    #    in rational loop closure and catches a planted inconsistent potential.
    raw_tc = _fr89_base_world(
        extra_species=("P", "Q"),
        species=[
            rfx.species("S", moieties={"m": 1}, mu=1.0),
            rfx.species("P", moieties={"m": 1}, mu=0.2),
            rfx.species("Q", moieties={"m": 1}, mu=-0.5),
        ],
        registry_mu={"S": 1.0, "P": 0.2, "Q": -0.5},
        reactions=[
            _fr89_reaction("r1", reactants={"S": 1}, products={"P": 1}, saturation_mM={"S": 0.5}),
            _fr89_reaction("r2", reactants={"P": 1}, products={"Q": 1}, saturation_mM={"P": 0.5}),
            _fr89_reaction("r3", reactants={"Q": 1}, products={"S": 1}, saturation_mM={"Q": 0.5}),
        ],
    )
    spec_tc = parse_spec(raw_tc)
    report = tc.audit_spec(spec_tc)
    assert report["ok"] and report["joint_feasible"]
    rxn_entries = {e["reaction_id"]: e for e in report["reactions"]}
    assert set(rxn_entries) == {"r1", "r2", "r3"}
    for entry in rxn_entries.values():
        assert entry["class"] == "passive" and entry["included_in_loop_closure"] is True
    # Plant a loop-breaking cited reaction edge on the exact same cycle (S -> P -> Q -> S).
    planted_bad = tc.audit_spec(
        spec_tc,
        cited_reactions=[
            {
                "id": "planted_break",
                "stoichiometry": {"S": -1, "P": 1},
                "dG_RT": -0.1,  # True dG_RT = 0.2 - 1.0 = -0.8 -> breaks loop closure!
                "standard_concentration_mM": 1.0,
                "source": "planted_test",
            }
        ],
    )
    assert not planted_bad["ok"] and not planted_bad["joint_feasible"]
