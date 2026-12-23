"""O2 first declared runnable molecular machine: `cells.machine.atp_synthase@1`
(docs/O2_DECLARED_MACHINES_DESIGN.md; docs/MOLECULAR_MACHINES_DESIGN.md §4-5).

Seconds and reason (D224): ~24-31 s cold on CPU (1 compiled `cells.model.resolved_pump_tissue@3`
window program with `row_checks='device'` on synthesis and bitwise host checkpoint restart /
stall / hydrolysis reuse, 1 compiled `cells.execution.runner.run` execution of
`cells.model.resolved_pump_composite@1` with `reservoir_outside=True`, plus buffered
`cells.kind.rapid_proton_buffer@1` / `cells.binding.rapid_binding@1` `CompositeModel` ledger
checks across finite water and held unit-activity water on NumPy host). Verifies end-to-end
runnable ATP synthase declaration, reference preparations, fail-closed refusals, analytical stall
shifts (Petersen 2012, Soga 2017, default 1000 mM consistency, 1 M <-> 1 mM standard-state
invariance), and conserved execution.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from cells.definitions.pump_composite_spec import MODEL_ID as COMPOSITE_MODEL_ID
from cells.definitions.pump_composite_spec import CompositeModel, projection
from cells.definitions.specs import ConfigError, parse_spec
from cells.definitions.surface_pump_v3_spec import control_values
from cells.execution import runner
from cells.kinds import transporter
from cells.laws.electrochemistry import R
from cells.machines import atp_synthase
from cells.records.io import load_snapshot, write_snapshot
from cells.registry import machines as machine_registry
from cells.registry.models import get_model
from tests.window_row_check_fixtures import windows


def test_atp_synthase_machine_declaration_preparations_and_refusals():
    """Registry lookup, 4 stoichiometry_only biological preparations, fail-closed builder refusals,
    exact analytical stall potential / delta-pH identities across all 4 preparations, Petersen
    2012 (+0.6695 pH vs +0.7439 pH) and Soga 2017 (+26.71 mV vs +29.68 mV) gear stall shifts,
    and exact 1 M <-> 1 mM standard-state invariance."""
    reg = machine_registry.active()
    machine = reg.get(atp_synthase.DECLARED_ID)
    assert machine is atp_synthase.MACHINE
    assert reg.lookup(atp_synthase.DECLARED_ID) is atp_synthase.MACHINE
    assert atp_synthase.DECLARED_ID in reg
    assert "cells.machine.nonexistent@1" not in reg
    assert "not_a_machine_id" not in reg
    assert 123 not in reg
    assert reg.get("cells.machine.nonexistent@1") is None
    with pytest.raises(KeyError):
        reg.lookup("cells.machine.nonexistent@1")
    assert machine.errors() == []
    assert machine.representation == "aggregate_cycle"
    assert machine.host_kind == "cells.kind.transporter@1"
    assert machine.models == (
        "cells.model.resolved_pump_composite@1",
        "cells.model.resolved_pump_tissue@3",
    )
    assert len(machine.bound_pieces) == 6
    assert machine.models_explicitly and machine.omits

    # All 4 reference biological preparations carry parameter_status == 'stoichiometry_only'
    # and pair structural PDB citations with turnover studies.
    expected_preps = {
        "yeast_mito_c10": (
            4932,
            10,
            {"n_H": 10, "n_ATP": 3},
            "10.1073/pnas.1202799109",
            "PDB:2XOK",
        ),
        "bacillus_ps3_c10": (
            2334,
            10,
            {"n_H": 10, "n_ATP": 3},
            "10.1073/pnas.1700801114",
            "PDB:6N2Y",
        ),
        "bovine_mito_c8": (9913, 8, {"n_H": 8, "n_ATP": 3}, "10.1073/pnas.1011099107", "PDB:2XND"),
        "spinach_chloroplast_c14": (
            3562,
            14,
            {"n_H": 14, "n_ATP": 3},
            "10.1073/pnas.0708356105",
            "PDB:2W5J",
        ),
    }
    assert set(expected_preps) == {p.preparation_id for p in machine.identity.preparations}
    f0_arch = machine.identity.subunit_architecture["f0_membrane_sector"]
    f1_arch = machine.identity.subunit_architecture["f1_catalytic_sector"]
    assert "bacterial b_2 delta" in f0_arch and "chloroplast bb' delta" in f0_arch
    assert "mitochondrial single b" in f0_arch
    assert "bacterial/chloroplast gamma epsilon" in f1_arch
    assert "mitochondrial gamma delta epsilon" in f1_arch
    for prep_id, (taxon_id, c_ring, stoich, doi, pdb_id) in expected_preps.items():
        prep = atp_synthase.get_preparation(prep_id)
        assert prep.taxon_id == taxon_id
        assert prep.c_ring_subunits == c_ring
        assert dict(prep.stoichiometry) == stoich
        assert prep.parameter_status == "stoichiometry_only"
        assert prep.doi == doi
        assert pdb_id in prep.citation and pdb_id in prep.notes
        pop = machine.build_transporter(preparation=prep_id)
        assert pop["law"] == atp_synthase.MULTI_ATP_LAW_ID
        assert pop["parameters"]["n_H"] == stoich["n_H"]
        assert pop["parameters"]["n_ATP"] == stoich["n_ATP"]

    # Single-ATP law builder works cleanly when requested.
    pop_single = machine.build_transporter(law="single_atp", n_H=4, K_ATP_mM=2.0)
    assert pop_single["law"] == atp_synthase.SINGLE_ATP_LAW_ID
    assert pop_single["parameters"]["n_H"] == 4 and pop_single["held_rows"] == []

    # Fail-closed builder refusals.
    with pytest.raises(ValueError, match="Unknown ATP synthase preparation"):
        atp_synthase.get_preparation("unknown_prep")
    for kwargs, match in (
        (dict(preparation="yeast_mito_c10", n_H=8), "Conflicting preparation"),
        (dict(preparation="bovine_mito_c8", n_ATP=2), "Conflicting preparation"),
        (dict(preparation="yeast_mito_c10", law="single_atp"), "requires n_ATP=1"),
        (dict(n_H=True), "exact integer"),
        (dict(n_ATP=1.5), "exact integer"),
        (dict(affinity_share=9), r"in \[1, 8\]"),
        (dict(K_ADP_mM=0.0), "positive finite"),
        (dict(rate_constant=-1.0), "positive finite"),
        (dict(abundance=False), "positive finite"),
        (dict(law="nonexistent_law"), "Unknown ATP synthase law"),
        (dict(n_end="c"), "n_end must be"),
        (dict(roles={"bad_role": "ATP"}), "Unknown role key"),
        (dict(law="single_atp", held_water=False), "implicit unit-activity water"),
        (dict(rate_constant=1e-200, abundance=1e-200), "positive and finite"),
        (dict(rate_constant=1e200, abundance=1e200), "positive and finite"),
    ):
        with pytest.raises(ConfigError, match=match):
            machine.build_transporter(**kwargs)
    with pytest.raises(ConfigError, match="implicit unit-activity water"):
        machine.build_world_definition(law="single_atp", n_H=3, n_ATP=1, water_p_mM=500.0)
    with pytest.raises(ConfigError, match="implicit unit-activity water"):
        machine.build_world_definition(law="single_atp", n_H=3, n_ATP=1, water_n_mM=500.0)
    with pytest.raises(ConfigError, match="implicit unit-activity water"):
        machine.build_world_definition(law="single_atp", n_H=3, n_ATP=1, held_water=False)
    with pytest.raises(ConfigError, match="implicit water"):
        machine.build_world_definition(
            law="single_atp",
            n_H=3,
            n_ATP=1,
            potentials={**atp_synthase.default_standard_potentials(), "Water": -3.0},
        )
    with pytest.raises(ConfigError, match="implicit unit-activity water"):
        atp_synthase.thermodynamic_stall_potential_V(
            n_H=3,
            n_ATP=1,
            atp_mM=3.0,
            adp_mM=0.9,
            pi_mM=4.5,
            h_n_mM=1000.0 * 10.0 ** (-7.4),
            h_p_mM=1000.0 * 10.0 ** (-6.8),
            water_p_mM=500.0,
            explicit_water=False,
        )
    # Implicit-water vs explicit-water stall agreement at unit water and divergence at 500 mM.
    h_n_w, h_p_w = 1000.0 * 10.0 ** (-7.4), 1000.0 * 10.0 ** (-6.8)
    v_impl = atp_synthase.thermodynamic_stall_potential_V(
        n_H=3,
        n_ATP=1,
        atp_mM=3.0,
        adp_mM=0.9,
        pi_mM=4.5,
        h_n_mM=h_n_w,
        h_p_mM=h_p_w,
        explicit_water=False,
        potentials={**atp_synthase.default_standard_potentials(), "Water": -3.0},
    )
    v_expl_unit = atp_synthase.thermodynamic_stall_potential_V(
        n_H=3, n_ATP=1, atp_mM=3.0, adp_mM=0.9, pi_mM=4.5, h_n_mM=h_n_w, h_p_mM=h_p_w
    )
    v_expl_500 = atp_synthase.thermodynamic_stall_potential_V(
        n_H=3,
        n_ATP=1,
        atp_mM=3.0,
        adp_mM=0.9,
        pi_mM=4.5,
        h_n_mM=h_n_w,
        h_p_mM=h_p_w,
        water_p_mM=500.0,
    )
    assert v_impl == v_expl_unit == pytest.approx(-0.150635194, abs=1e-6)
    assert v_expl_500 == pytest.approx(-0.144463011, abs=1e-6)
    assert atp_synthase.thermodynamic_stall_delta_ph(
        n_H=3,
        n_ATP=1,
        atp_mM=3.0,
        adp_mM=0.9,
        pi_mM=4.5,
        vm_V=v_impl,
        ph_n=7.4,
        explicit_water=False,
    ) == pytest.approx(0.6, rel=1e-13, abs=1e-13)
    # Extreme float64 stall arithmetic via signed log-sums (no overflow/underflow in intermediates)
    # and fail-closed non-finite output guards.
    zero_mu = dict.fromkeys(("ATP", "ADP", "Pi", "H", "Water"), 0.0)
    for c_ext in (1.0, 1e-200, 1e200):
        assert (
            atp_synthase.thermodynamic_stall_potential_V(
                n_H=10,
                n_ATP=3,
                atp_mM=c_ext,
                adp_mM=c_ext,
                pi_mM=c_ext,
                water_p_mM=c_ext,
                h_n_mM=1000.0,
                h_p_mM=1000.0,
                potentials=zero_mu,
            )
            == 0.0
        )
        assert (
            atp_synthase.thermodynamic_stall_delta_ph(
                n_H=10,
                n_ATP=3,
                atp_mM=c_ext,
                adp_mM=c_ext,
                pi_mM=c_ext,
                water_p_mM=c_ext,
                h_n_mM=1000.0,
                vm_V=0.0,
                potentials=zero_mu,
            )
            == 0.0
        )
    for (hn_ext, hp_ext), expected_v in (
        ((1e150, 1e-200), -18.7607463),
        ((1e-200, 1e150), +17.8380867),
    ):
        v_ext = atp_synthase.thermodynamic_stall_potential_V(
            n_H=10,
            n_ATP=3,
            atp_mM=1.0,
            adp_mM=1.0,
            pi_mM=1.0,
            h_n_mM=hn_ext,
            h_p_mM=hp_ext,
            temperature_K=310.0,
            standard_concentration_mM=1.0,
            potentials=zero_mu,
        )
        assert v_ext == pytest.approx(expected_v, abs=1e-6)
    with pytest.raises(ConfigError, match="non-finite"):
        atp_synthase.thermodynamic_stall_potential_V(
            n_H=10,
            n_ATP=3,
            atp_mM=3.0,
            adp_mM=0.9,
            pi_mM=4.5,
            h_n_mM=h_n_w,
            h_p_mM=h_p_w,
            temperature_K=1e308,
            potentials=zero_mu,
        )
    with pytest.raises(ConfigError, match="non-finite"):
        atp_synthase.thermodynamic_stall_delta_ph(
            n_H=10, n_ATP=3, atp_mM=3.0, adp_mM=0.9, pi_mM=4.5, vm_V=1e308, potentials=zero_mu
        )
    with pytest.raises(ConfigError, match="overflowed"):
        atp_synthase.thermodynamic_stall_potential_V(
            n_H=10,
            n_ATP=3,
            atp_mM=1.0,
            adp_mM=1.0,
            pi_mM=1.0,
            h_n_mM=1.0,
            h_p_mM=1.0,
            potentials={"ATP": 1e308, "ADP": -1e308, "Pi": 0.0, "H": 0.0},
        )
    with pytest.raises(ValueError, match="either ph_n or h_n_mM"):
        machine.build_world_definition(ph_n=7.4, h_n_mM=1e-4)
    with pytest.raises(ValueError, match="either ph_n or h_n_mM"):
        atp_synthase.thermodynamic_stall_delta_ph(
            n_H=10, n_ATP=3, atp_mM=3.0, adp_mM=0.9, pi_mM=4.5, ph_n=7.4, h_n_mM=1e-4
        )
    for bad_ph in (-400.0, 400.0):
        with pytest.raises(ValueError, match="concentration range|out-of-range"):
            atp_synthase.thermodynamic_stall_delta_ph(
                n_H=10, n_ATP=3, atp_mM=3.0, adp_mM=0.9, pi_mM=4.5, ph_n=bad_ph
            )
        with pytest.raises(ValueError, match="concentration range|out-of-range"):
            machine.build_world_definition(ph_n=bad_ph)
        with pytest.raises(ValueError, match="concentration range|out-of-range"):
            machine.build_world_definition(ph_p=bad_ph)
        with pytest.raises(ValueError, match="concentration range|out-of-range"):
            machine.build_world_definition(proton_buffer={"pK": bad_ph})
    with pytest.raises(ValueError, match="composite=True"):
        machine.build_world_definition(composite=False, operators=[{"law": "dummy"}])

    # Default standard_concentration_mM (1000.0 mM) consistency across all four helpers:
    # passing `potentials=default_standard_potentials()` with default args matches default calls
    # and yields exact zero flux in `build_world_definition()` with default args.
    default_mu = atp_synthase.default_standard_potentials()
    h_n_def = 1000.0 * (10.0 ** (-7.4))
    h_p_def = 1000.0 * (10.0 ** (-6.8))
    v_stall_def = atp_synthase.thermodynamic_stall_potential_V(
        n_H=10, n_ATP=3, atp_mM=3.0, adp_mM=0.9, pi_mM=4.5, h_n_mM=h_n_def, h_p_mM=h_p_def
    )
    v_stall_def_mu = atp_synthase.thermodynamic_stall_potential_V(
        n_H=10,
        n_ATP=3,
        atp_mM=3.0,
        adp_mM=0.9,
        pi_mM=4.5,
        h_n_mM=h_n_def,
        h_p_mM=h_p_def,
        potentials=default_mu,
    )
    assert abs(v_stall_def - v_stall_def_mu) <= 1e-15
    dph_def = atp_synthase.thermodynamic_stall_delta_ph(
        n_H=10, n_ATP=3, atp_mM=3.0, adp_mM=0.9, pi_mM=4.5, vm_V=v_stall_def, ph_n=7.4
    )
    dph_def_mu = atp_synthase.thermodynamic_stall_delta_ph(
        n_H=10,
        n_ATP=3,
        atp_mM=3.0,
        adp_mM=0.9,
        pi_mM=4.5,
        vm_V=v_stall_def,
        ph_n=7.4,
        potentials=default_mu,
    )
    assert abs(dph_def - dph_def_mu) <= 1e-15
    assert dph_def == pytest.approx(7.4 - 6.8, rel=1e-13, abs=1e-13)
    spec_def = parse_spec(
        machine.build_world_definition(
            preparation="yeast_mito_c10",
            vm_V=v_stall_def_mu,
            atp_mM=3.0,
            adp_mM=0.9,
            pi_mM=4.5,
            ph_n=7.4,
            ph_p=6.8,
            potentials=default_mu,
            jit=False,
        )
    )
    impl_def = get_model(spec_def.model)
    st_def, p_def = impl_def.initial_values(spec_def)
    ctrl_def = impl_def.Control(*(v[0] for v in control_values(spec_def, [0.0])))
    ro_def = impl_def.readouts(st_def, ctrl_def, p_def, xp=np)
    pr_def = transporter.probe(st_def, np.asarray(ro_def.field.potential_V), ctrl_def, p_def, xp=np)
    assert abs(float(pr_def.modes.x[0, 0])) <= 1e-12
    assert abs(float(pr_def.modes.j[0, 0])) <= 1e-12 * float(pr_def.modes.j_plus[0, 0])

    # Default internal pH consistency: thermodynamic_stall_delta_ph() and
    # build_atp_synthase_vesicle_definition() share DEFAULT_PH_N = 7.4 (and DEFAULT_PH_P = 6.8),
    # so plugging default-ph_n stall delta-pH into default-ph_n vesicle builder yields exact stall.
    assert atp_synthase.DEFAULT_PH_N == 7.4 and atp_synthase.DEFAULT_PH_P == 6.8
    dph_default_phn = atp_synthase.thermodynamic_stall_delta_ph(
        n_H=10, n_ATP=3, atp_mM=3.0, adp_mM=0.9, pi_mM=4.5, vm_V=-0.18
    )
    dph_explicit_phn = atp_synthase.thermodynamic_stall_delta_ph(
        n_H=10,
        n_ATP=3,
        atp_mM=3.0,
        adp_mM=0.9,
        pi_mM=4.5,
        vm_V=-0.18,
        ph_n=atp_synthase.DEFAULT_PH_N,
    )
    assert abs(dph_default_phn - dph_explicit_phn) <= 1e-15
    spec_dph_def = parse_spec(
        machine.build_world_definition(
            preparation="yeast_mito_c10",
            ph_p=atp_synthase.DEFAULT_PH_N - dph_default_phn,
            jit=False,
        )
    )
    impl_dph = get_model(spec_dph_def.model)
    st_dph, p_dph = impl_dph.initial_values(spec_dph_def)
    ctrl_dph = impl_dph.Control(*(v[0] for v in control_values(spec_dph_def, [0.0])))
    ro_dph = impl_dph.readouts(st_dph, ctrl_dph, p_dph, xp=np)
    pr_dph = transporter.probe(
        st_dph, np.asarray(ro_dph.field.potential_V), ctrl_dph, p_dph, xp=np
    )
    assert abs(float(pr_dph.modes.x[0, 0])) <= 1e-12
    assert abs(float(pr_dph.modes.j[0, 0])) <= 1e-12 * float(pr_dph.modes.j_plus[0, 0])

    # Exact V_stall <-> delta_pH inverse consistency and exact X=0, J=0 check against engine probe
    # across all 4 biological preparations.
    for prep_id in expected_preps:
        prep = atp_synthase.get_preparation(prep_id)
        nh, natp = prep.stoichiometry["n_H"], prep.stoichiometry["n_ATP"]
        h_n = 1000.0 * (10.0 ** (-7.4))
        h_p = 1000.0 * (10.0 ** (-6.8))
        v_stall = atp_synthase.thermodynamic_stall_potential_V(
            n_H=nh,
            n_ATP=natp,
            atp_mM=3.0,
            adp_mM=0.9,
            pi_mM=4.5,
            h_n_mM=h_n,
            h_p_mM=h_p,
            temperature_K=310.0,
            standard_concentration_mM=1000.0,
        )
        dph_stall = atp_synthase.thermodynamic_stall_delta_ph(
            n_H=nh,
            n_ATP=natp,
            atp_mM=3.0,
            adp_mM=0.9,
            pi_mM=4.5,
            vm_V=v_stall,
            temperature_K=310.0,
            standard_concentration_mM=1000.0,
            ph_n=7.4,
        )
        assert dph_stall == pytest.approx(7.4 - 6.8, rel=1e-13, abs=1e-13)

        # Verify zero-flux stall directly through transporter.probe on parsed world (host numpy).
        raw_eq = machine.build_world_definition(
            preparation=prep_id,
            vm_V=v_stall,
            atp_mM=3.0,
            adp_mM=0.9,
            pi_mM=4.5,
            ph_n=7.4,
            ph_p=6.8,
            temperature_K=310.0,
            standard_concentration_mM=1000.0,
            jit=False,
        )
        spec_eq = parse_spec(raw_eq)
        impl_eq = get_model(spec_eq.model)
        st_eq, p_eq = impl_eq.initial_values(spec_eq)
        ctrl_eq = impl_eq.Control(*(v[0] for v in control_values(spec_eq, [0.0])))
        ro_eq = impl_eq.readouts(st_eq, ctrl_eq, p_eq, xp=np)
        assert bool(ro_eq.valid)
        volts_eq = np.asarray(ro_eq.field.potential_V)
        assert float(volts_eq[0] - volts_eq[1]) == pytest.approx(v_stall, rel=1e-12, abs=1e-14)
        pr_eq = transporter.probe(st_eq, volts_eq, ctrl_eq, p_eq, xp=np)
        assert abs(float(pr_eq.modes.x[0, 0])) <= 1e-12
        assert abs(float(pr_eq.modes.j[0, 0])) <= 1e-12 * float(pr_eq.modes.j_plus[0, 0])

    # Petersen et al. (2012) yeast stall shift: +0.6695 pH at 10:3 vs +0.7439 pH at 3:1.
    for (nh, natp), expected_dph in (((10, 3), 0.6695295001244413), ((3, 1), 0.7439216668049348)):
        dph_low = atp_synthase.thermodynamic_stall_delta_ph(
            n_H=nh,
            n_ATP=natp,
            atp_mM=49.0e-6,
            adp_mM=51.4e-3,
            pi_mM=10.0,
            vm_V=-0.060,
            temperature_K=296.15,
            standard_concentration_mM=1000.0,
            ph_n=8.38,
        )
        dph_high = atp_synthase.thermodynamic_stall_delta_ph(
            n_H=nh,
            n_ATP=natp,
            atp_mM=751.0e-6,
            adp_mM=4.62e-3,
            pi_mM=10.0,
            vm_V=-0.060,
            temperature_K=296.15,
            standard_concentration_mM=1000.0,
            ph_n=8.38,
        )
        assert (dph_high - dph_low) == pytest.approx(expected_dph, rel=1e-12, abs=1e-12)

    # Soga et al. (2017) Bacillus PS3 stall shift: +26.71 mV at 10:3 vs +29.68 mV at 3:1.
    h_n_soga = 1000.0 * (10.0 ** (-8.04))
    h_p_soga = 1000.0 * (10.0 ** (-6.98))
    for (nh, natp), expected_mv in (((10, 3), 26.713108168640957), ((3, 1), 29.68123129848995)):
        v_low = atp_synthase.thermodynamic_stall_potential_V(
            n_H=nh,
            n_ATP=natp,
            atp_mM=513.0e-6,
            adp_mM=640.0e-3,
            pi_mM=10.0,
            h_n_mM=h_n_soga,
            h_p_mM=h_p_soga,
            temperature_K=298.15,
            standard_concentration_mM=1000.0,
        )
        v_high = atp_synthase.thermodynamic_stall_potential_V(
            n_H=nh,
            n_ATP=natp,
            atp_mM=513.0e-6,
            adp_mM=20.0e-3,
            pi_mM=10.0,
            h_n_mM=h_n_soga,
            h_p_mM=h_p_soga,
            temperature_K=298.15,
            standard_concentration_mM=1000.0,
        )
        # Higher load requires a larger PMF (more negative V_m = phi_N - phi_P).
        assert (-(v_high - v_low) * 1000.0) == pytest.approx(expected_mv, rel=1e-12, abs=1e-12)

    # Exact 1 M (1000 mM) <-> 1 mM (1.0 mM) standard-state invariance.
    h_n_inv = 1000.0 * (10.0 ** (-7.3))
    h_p_inv = 1000.0 * (10.0 ** (-6.5))
    v_1M = atp_synthase.thermodynamic_stall_potential_V(
        n_H=10,
        n_ATP=3,
        atp_mM=2.5,
        adp_mM=0.8,
        pi_mM=5.0,
        h_n_mM=h_n_inv,
        h_p_mM=h_p_inv,
        temperature_K=310.0,
        standard_concentration_mM=1000.0,
    )
    v_1mM = atp_synthase.thermodynamic_stall_potential_V(
        n_H=10,
        n_ATP=3,
        atp_mM=2.5,
        adp_mM=0.8,
        pi_mM=5.0,
        h_n_mM=h_n_inv,
        h_p_mM=h_p_inv,
        temperature_K=310.0,
        standard_concentration_mM=1.0,
    )
    assert abs(v_1M - v_1mM) <= 1e-14
    dph_1M = atp_synthase.thermodynamic_stall_delta_ph(
        n_H=10,
        n_ATP=3,
        atp_mM=2.5,
        adp_mM=0.8,
        pi_mM=5.0,
        vm_V=-0.12,
        temperature_K=310.0,
        standard_concentration_mM=1000.0,
        ph_n=7.3,
    )
    dph_1mM = atp_synthase.thermodynamic_stall_delta_ph(
        n_H=10,
        n_ATP=3,
        atp_mM=2.5,
        adp_mM=0.8,
        pi_mM=5.0,
        vm_V=-0.12,
        temperature_K=310.0,
        standard_concentration_mM=1.0,
        ph_n=7.3,
    )
    assert abs(dph_1M - dph_1mM) <= 1e-14


def test_atp_synthase_machine_runs_synthesis_stall_and_hydrolysis_with_closed_ledgers(tmp_path):
    """Compiled end-to-end execution of `cells.machine.atp_synthase@1`:
      1) `cells.model.resolved_pump_tissue@3` (single compiled program reused across synthesis
         J > 0, exact stall J = 0 at V_stall, and hydrolysis reversal J < 0) with
         `row_checks='device'`, full material/charge/heat/work/energy closure, and bitwise
         checkpoint restart;
      2) `cells.model.resolved_pump_composite@1` with `cells.kind.rapid_proton_buffer@1` /
         `cells.binding.rapid_binding@1` across finite water and held unit-activity water with
         full `CompositeModel` ledger closure."""
    machine = machine_registry.active().lookup(atp_synthase.DECLARED_ID)
    dt, end_time = 1.0e-4, 8.0e-4
    obs = [0.0, 4.0 * dt, end_time]
    T_K = 310.0
    c0_mM = 1000.0
    mu_water_rt = -3.0
    mu_custom = dict(
        atp_synthase.default_standard_potentials(
            temperature_K=T_K, standard_concentration_mM=c0_mM
        ),
        Water=mu_water_rt,
    )
    h_n = 1000.0 * (10.0 ** (-7.4))
    h_p = 1000.0 * (10.0 ** (-6.8))
    v_stall = atp_synthase.thermodynamic_stall_potential_V(
        n_H=10,
        n_ATP=3,
        atp_mM=3.0,
        adp_mM=0.9,
        pi_mM=4.5,
        h_n_mM=h_n,
        h_p_mM=h_p,
        temperature_K=T_K,
        standard_concentration_mM=c0_mM,
        potentials=mu_custom,
    )

    def _run_v3(
        vm_V: float, *, expect_sign: int, row_mode: str = "host", check_restart: bool = False
    ):
        raw = machine.build_world_definition(
            preparation="yeast_mito_c10",
            affinity_share=6,
            rate_constant=2.0e-5,
            vm_V=vm_V,
            atp_mM=3.0,
            adp_mM=0.9,
            pi_mM=4.5,
            ph_n=7.4,
            ph_p=6.8,
            temperature_K=T_K,
            standard_concentration_mM=c0_mM,
            potentials=mu_custom,
            held_water=True,
            dt=dt,
            end_time=end_time,
            observation_times=obs,
            jit=True,
        )
        spec = parse_spec(raw)
        impl = get_model(spec.model)
        wins = windows(spec, 4, row_mode)
        assert len(wins) == 2
        if row_mode == "device":
            assert any(w.row_checks.decided_by == "device" for w in wins)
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
        fwd = float(final.cycle_forward_fmol[0, 0])
        bwd = float(final.cycle_backward_fmol[0, 0])
        assert fwd >= 0.0 and bwd >= 0.0
        assert (fwd - bwd) == pytest.approx(extent, rel=1e-12, abs=1e-18)
        if expect_sign == 0:
            assert abs(extent) <= 1e-12 * 6.0e-4 * end_time
            assert float(final.cycle_dissipated_energy_pJ[0]) >= 0.0
            assert abs(float(final.cycle_dissipated_energy_pJ[0])) <= 1e-20
        else:
            assert extent * expect_sign > 0.0
            assert (fwd > bwd) if expect_sign > 0 else (bwd > fwd)
            assert float(final.cycle_dissipated_energy_pJ[0]) > 0.0

        # Exact 10:3 stoichiometry & held unit-activity water boundary work accounting.
        sp_ids = list(spec.model.species_ids)
        atp_i, adp_i, pi_i, h_i, w_i = (sp_ids.index(s) for s in ("ATP", "ADP", "Pi", "H", "Water"))
        assert float(final.amount_increment[atp_i, 0]) == pytest.approx(
            3.0 * extent, rel=1e-12, abs=1e-18
        )
        assert float(final.amount_increment[adp_i, 0]) == pytest.approx(
            -3.0 * extent, rel=1e-12, abs=1e-18
        )
        assert float(final.amount_increment[pi_i, 0]) == pytest.approx(
            -3.0 * extent, rel=1e-12, abs=1e-18
        )
        assert float(final.amount_increment[h_i, 0]) == pytest.approx(
            7.0 * extent, rel=1e-12, abs=1e-18
        )
        assert float(final.extracellular_amount_increment[h_i, 0]) == pytest.approx(
            -10.0 * extent, rel=1e-12, abs=1e-18
        )
        assert float(final.extracellular_amount_increment[w_i, 0]) == 0.0
        assert float(final.cycle_supplied_fmol[w_i, 0]) == pytest.approx(
            -3.0 * extent, rel=1e-12, abs=1e-18
        )
        expected_work = -1.0e-3 * R * T_K * 3.0 * extent * mu_water_rt
        assert float(final.cycle_metabolic_work_pJ[0]) == pytest.approx(
            expected_work, rel=1e-12, abs=1e-20
        )

        if check_restart:
            snap = write_snapshot(tmp_path / "atp_synthase_half", spec, wins[0].final)
            loaded = load_snapshot(snap)
            resumed = windows(spec, 4, "host", loaded.checkpoint)
            assert len(resumed) == 1
            for arr_a, arr_b in zip(final, resumed[-1].final.state, strict=True):
                np_a, np_b = np.asarray(arr_a), np.asarray(arr_b)
                assert np_a.dtype == np_b.dtype and np_a.tobytes() == np_b.tobytes()

    _run_v3(v_stall - 0.06, expect_sign=+1, row_mode="device", check_restart=True)
    _run_v3(v_stall, expect_sign=0, row_mode="host")
    _run_v3(v_stall + 0.025, expect_sign=-1, row_mode="host")

    # 2. Composite model (`cells.model.resolved_pump_composite@1`):
    #    (a) Full compiled `cells.execution.runner.run` end-to-end path with
    #        `reservoir_outside=True` (exercises `CompositeModel.checked_step`, grounded-bath
    #        closure, runner timeline, and ledger checks; note `jit=False` triggers ~16.5 s of
    #        eager JAX op dispatch on CPU, whereas `jit=True, trapezoid_heat=False` runs the
    #        full compiled production path in ~11 s with ~3e-7 energy closure);
    #    (b) Buffered `cells.kind.rapid_proton_buffer@1` / `cells.binding.rapid_binding@1` stepped
    #        on NumPy host across finite water and held unit-activity water with full
    #        `CompositeModel` ledger closure (`trapezoid_heat=True`).
    v_stall_c8 = atp_synthase.thermodynamic_stall_potential_V(
        n_H=8,
        n_ATP=3,
        atp_mM=3.0,
        adp_mM=0.9,
        pi_mM=4.5,
        h_n_mM=h_n,
        h_p_mM=h_p,
        temperature_K=T_K,
        standard_concentration_mM=c0_mM,
        potentials=mu_custom,
    )
    raw_comp_run = machine.build_world_definition(
        preparation="bovine_mito_c8",
        affinity_share=3,
        composite=True,
        proton_buffer=False,
        reservoir_outside=True,
        held_water=True,
        trapezoid_heat=False,
        vm_V=v_stall_c8 - 0.06,
        atp_mM=3.0,
        adp_mM=0.9,
        pi_mM=4.5,
        ph_n=7.4,
        ph_p=6.8,
        temperature_K=T_K,
        standard_concentration_mM=c0_mM,
        potentials=mu_custom,
        dt=dt,
        end_time=dt,
        observation_times=[0.0, dt],
        jit=True,
    )
    spec_comp_run = parse_spec(raw_comp_run)
    assert isinstance(spec_comp_run.model, CompositeModel)
    res_comp = runner.run(spec_comp_run)
    assert res_comp.diagnostics["max_energy_balance_relative"] <= 1e-5
    assert res_comp.diagnostics["max_balance_error_fmol"] <= 1e-12
    assert res_comp.diagnostics["max_global_balance_error_fmol"] <= 1e-12
    assert res_comp.diagnostics["max_global_charge_bound_ratio"] <= 1.0
    extent_run = float(res_comp.final.state.cycle_count[0, 0])
    assert extent_run > 0.0
    assert float(res_comp.final.state.cycle_dissipated_energy_pJ[0]) > 0.0
    w_i_run = list(spec_comp_run.model.species_ids).index("Water")
    assert float(res_comp.final.state.extracellular_amount_increment[w_i_run, 0]) == 0.0
    assert float(res_comp.final.state.cycle_supplied_fmol[w_i_run, 0]) == pytest.approx(
        -3.0 * extent_run, rel=1e-12
    )
    assert float(res_comp.final.state.cycle_metabolic_work_pJ[0]) == pytest.approx(
        -1.0e-3 * R * T_K * 3.0 * extent_run * mu_water_rt, rel=1e-12
    )

    for held_water in (False, True):
        raw_comp = machine.build_world_definition(
            preparation="bovine_mito_c8",
            affinity_share=3,
            composite=True,
            proton_buffer=True,
            held_water=held_water,
            vm_V=v_stall_c8 - 0.06,
            atp_mM=3.0,
            adp_mM=0.9,
            pi_mM=4.5,
            ph_n=7.4,
            ph_p=6.8,
            temperature_K=T_K,
            standard_concentration_mM=c0_mM,
            potentials=mu_custom,
            dt=dt,
            end_time=2.0 * dt,
            observation_times=[0.0, 2.0 * dt],
            jit=False,
        )
        spec_comp = parse_spec(raw_comp)
        assert isinstance(spec_comp.model, CompositeModel)
        assert raw_comp["model"]["id"] == COMPOSITE_MODEL_ID
        impl_comp = get_model(spec_comp.model)
        st_c, p_c = impl_comp.initial_values(spec_comp)
        st_in = impl_comp.inner.STATE_TYPE(
            *(getattr(st_c, f) for f in impl_comp.inner.STATE_TYPE._fields)
        )
        p_in = impl_comp.inner.LAYOUT_TYPE(
            *(getattr(p_c, f) for f in impl_comp.inner.LAYOUT_TYPE._fields)
        )
        ctrl_in = impl_comp.inner.Control(
            *(v[0] for v in control_values(projection(spec_comp), [0.0]))
        )
        st_in1, ok_c = impl_comp.inner.imex_step(st_in, dt, ctrl_in, p_in, xp=np)
        assert bool(ok_c)
        final_c = st_c._replace(**st_in1._asdict())
        hist_c = impl_comp.STATE_TYPE(
            *(np.stack(v) for v in zip(st_c, final_c, strict=True))
        )
        diag_c = impl_comp.check_values(hist_c, spec_comp, steps=np.array([0, 1]))
        assert diag_c["max_energy_balance_relative"] <= 1e-5
        assert diag_c["max_balance_error_fmol"] <= 1e-12
        assert diag_c["max_global_balance_error_fmol"] <= 1e-12
        assert diag_c["max_global_charge_bound_ratio"] <= 1.0
        extent_c = float(final_c.cycle_count[0, 0])
        assert extent_c > 0.0
        assert float(final_c.cycle_dissipated_energy_pJ[0]) > 0.0
        sp_ids = list(spec_comp.model.species_ids)
        w_i = sp_ids.index("Water")
        if held_water:
            assert float(final_c.extracellular_amount_increment[w_i, 0]) == 0.0
            assert float(final_c.cycle_supplied_fmol[w_i, 0]) == pytest.approx(
                -3.0 * extent_c, rel=1e-12
            )
            expected_work = -1.0e-3 * R * T_K * 3.0 * extent_c * mu_water_rt
            assert float(final_c.cycle_metabolic_work_pJ[0]) == pytest.approx(
                expected_work, rel=1e-12
            )
        else:
            assert float(final_c.extracellular_amount_increment[w_i, 0]) == pytest.approx(
                3.0 * extent_c, rel=1e-12
            )
            assert float(final_c.cycle_supplied_fmol[w_i, 0]) == 0.0
            assert float(final_c.cycle_metabolic_work_pJ[0]) == 0.0
            assert math.isfinite(float(final_c.cycle_dissipated_energy_pJ[0]))
