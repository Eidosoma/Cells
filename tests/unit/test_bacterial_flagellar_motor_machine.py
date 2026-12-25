"""O2 second declared runnable molecular machine: `cells.machine.bacterial_flagellar_motor@1`
(docs/O2_DECLARED_MACHINES_DESIGN.md; docs/ROTARY_LOAD_DESIGN.md;
docs/COUPLED_ROTARY_LOAD_DESIGN.md).

Seconds and reason (D224): ~31-40 s cold unpinned on CPU (~62-78 s pinned single-core via
`scripts/test_tiers.py measure` under concurrent load; tier 2 alongside
`test_atp_synthase_machine.py` at 67.79 s). Runs 1 compiled `cells.model.resolved_pump_tissue@3`
window program with `row_checks='device'` reused across forward driving, exact thermodynamic stall,
mechanical-work-driven reverse ion pumping, and bitwise checkpoint restart; 1 compiled
`cells.execution.runner.run` execution of `cells.model.resolved_pump_composite@1` using
`cells.cycle.ion_rotary_serial@1` on `vibrio_c34_na_motor` with `reservoir_outside=True`; plus
host-NumPy `CompositeModel` buffered proton checks across both `cells.binding.rapid_binding@1` and
`cells.kind.rapid_proton_buffer@1`, and 15 live engine probes spanning every preparation, rotary
law, direction, buffer mode, and operating regime. Verifies 0-infra-edit O2 scaling (2 machines in
`cells.machines_manifest@1` with unchanged existing manifests), all 4 `stoichiometry_only`
biological preparations, fail-closed refusals, analytical stall torque and stall potential inverses,
and conserved execution across all 5 bound pieces.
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
from cells.laws.electrochemistry import F, R
from cells.laws.mechanics import overdamped_rotor
from cells.machines import atp_synthase
from cells.machines import bacterial_flagellar_motor as bfm
from cells.records.io import load_snapshot, write_snapshot
from cells.registry import declarations
from cells.registry import machines as machine_registry
from cells.registry.models import get_model
from tests.window_row_check_fixtures import windows


def test_bacterial_flagellar_motor_declaration_preparations_refusals_and_probes():
    """Registry lookup, 2-machine `cells.machines_manifest@1` export with unchanged schemas,
    all 4 `stoichiometry_only` biological preparations, fail-closed refusals, extreme signed
    log-sum stall limits, exact analytical stall torque <-> stall potential inverses across gears
    and directions, 15 live engine probes spanning all preparations/laws/directions/buffers/regimes,
    and host-NumPy `direction=-1` geared reversal."""
    reg = machine_registry.active()
    machine = reg.get(bfm.DECLARED_ID)
    assert machine is bfm.MACHINE
    assert reg.lookup(bfm.DECLARED_ID) is bfm.MACHINE
    assert bfm.DECLARED_ID in reg
    assert machine.errors() == []
    assert machine.representation == "overdamped_ion_rotary_motor"
    assert machine.host_kind == "cells.kind.transporter@1"
    assert machine.host_location == "membrane_patch"
    assert dict(machine.host_ends) == {
        "N": "cytoplasm",
        "P": "periplasm_or_extracellular",
    }
    assert machine.models == (
        "cells.model.resolved_pump_composite@1",
        "cells.model.resolved_pump_tissue@3",
    )
    assert [bp.id for bp in machine.bound_pieces] == [
        bfm.ROTARY_STEP_LAW_ID,
        bfm.ROTARY_SERIAL_LAW_ID,
        bfm.HOST_KIND_ID,
        bfm.RAPID_BINDING_LAW_ID,
        bfm.PROTON_BUFFER_KIND_ID,
    ]
    assert machine.models_explicitly and machine.omits
    assert machine.identity.go_complex_id == "GO:0120100"
    assert "TCDB 1.A.30" in machine.identity.ec_number
    stator_arch = machine.identity.subunit_architecture["stator_complex"]
    rotor_arch = machine.identity.subunit_architecture["rotor_switch_complex"]
    assert "MotA_5 MotB_2" in stator_arch and "PomA_5 PomB_2" in stator_arch
    assert "PDB:6YKM" in stator_arch and "PDB:6YSL" in stator_arch and "PDB:8ZYV" in stator_arch
    assert "PDB:7NVG" in rotor_arch and "PDB:8UOX" in rotor_arch and "FliY" in rotor_arch

    # 2-machine companion manifest export leaves existing declarations & standing schemas intact.
    doc = declarations.manifest()
    sdoc = declarations.standing_manifest(doc=doc)
    mdoc = declarations.machines_manifest(doc=doc)
    assert set(doc) == set(declarations.TOP_KEYS)
    assert set(sdoc) == set(declarations.STANDING_MANIFEST_TOP_KEYS)
    assert declarations.machines_format_errors(mdoc) == []
    assert declarations.machines_coverage_errors(mdoc, doc) == []
    assert [m["id"] for m in mdoc["machines"]] == [m.machine_id for m in reg.machines()]
    assert {atp_synthase.DECLARED_ID, bfm.DECLARED_ID} <= {m["id"] for m in mdoc["machines"]}

    # All 4 reference biological preparations carry parameter_status == 'stoichiometry_only'
    # and verified primary citations / PDB structures.
    expected_preps = {
        "salmonella_c34_h_motor": (
            28901,
            34,
            {"n_H": 1, "steps_per_turn": 34},
            "H",
            "10.1038/s41564-024-01630-z",
            "PDB:8UOX",
        ),
        "campylobacter_c38_h_motor": (
            197,
            38,
            {"n_H": 1, "steps_per_turn": 38},
            "H",
            "10.1016/j.cell.2020.08.016",
            "PDB:6YKM",
        ),
        "vibrio_c34_na_motor": (
            663,
            34,
            {"n_Na": 1, "steps_per_turn": 34},
            "Na",
            "10.1073/pnas.2415713122",
            "PDB:8ZYV",
        ),
        "ecoli_single_stator_step26": (
            562,
            None,
            {"n_Na": 1, "steps_per_turn": 26},
            "Na",
            "10.1038/nature04003",
            None,
        ),
    }
    assert set(expected_preps) == {p.preparation_id for p in machine.identity.preparations}
    for prep_id, (taxon_id, c_ring, stoich, ion, doi, pdb_id) in expected_preps.items():
        prep = bfm.get_preparation(prep_id)
        assert prep.taxon_id == taxon_id
        assert prep.c_ring_subunits == c_ring
        assert dict(prep.stoichiometry) == stoich
        assert prep.parameter_status == "stoichiometry_only"
        assert prep.doi == doi
        if pdb_id is not None:
            assert pdb_id in prep.citation and pdb_id in prep.notes
        block_step = machine.build_transporter(preparation=prep_id)
        pop_step = block_step["populations"][0]
        assert pop_step["law"] == bfm.ROTARY_STEP_LAW_ID
        assert pop_step["roles"] == {"ion": ion}
        assert pop_step["parameters"]["steps_per_turn"] == stoich["steps_per_turn"]
        block_ser = machine.build_transporter(
            preparation=prep_id,
            law="rotary_serial",
            intermediate_energy_kT=1.5,
            inhibition_k_mM=2.0,
        )
        pop_ser = block_ser["populations"][0]
        assert pop_ser["law"] == bfm.ROTARY_SERIAL_LAW_ID
        assert pop_ser["roles"] == {"ion": ion}
        assert pop_ser["parameters"] == {
            "steps_per_turn": stoich["steps_per_turn"],
            "intermediate_energy_kT": 1.5,
            "inhibition_k_mM": 2.0,
        }

    # Fail-closed builder and analytical refusals.
    with pytest.raises(ConfigError, match="Unknown bacterial flagellar motor preparation"):
        bfm.get_preparation("unknown_motor")
    for kwargs, match in (
        (dict(preparation="salmonella_c34_h_motor", steps_per_turn=26), "Conflicting preparation"),
        (dict(preparation="vibrio_c34_na_motor", ion="H"), "Conflicting preparation"),
        (dict(steps_per_turn=True), "exact integer"),
        (dict(steps_per_turn=0), r"in \[1, 100000\]"),
        (dict(steps_per_turn=34.5), "exact integer"),
        (dict(law="nonexistent_law"), "Unknown flagellar motor law"),
        (dict(law="rotary_step", intermediate_energy_kT=1.0), "apply only to law='rotary_serial'"),
        (dict(law="rotary_step", inhibition_k_mM=1.0), "apply only to law='rotary_serial'"),
        (dict(law="rotary_serial", load_share=0.5), "apply only to law='rotary_step'"),
        (dict(law="rotary_serial", voltage_share=0.5), "apply only to law='rotary_step'"),
        (dict(load_share=-0.1), r"in \[0, 1\]"),
        (dict(load_share=1.1), r"in \[0, 1\]"),
        (dict(load_share=True), r"in \[0, 1\]"),
        (dict(voltage_share=float("nan")), r"in \[0, 1\]"),
        (dict(law="rotary_serial", intermediate_energy_kT=float("inf")), "finite number"),
        (dict(law="rotary_serial", inhibition_k_mM=0.0), "positive finite"),
        (dict(rate_constant=-1.0), "positive finite"),
        (dict(abundance=False), "positive finite"),
        (dict(rate_constant=1e-200, abundance=1e-200), "positive and finite"),
        (dict(rate_constant=1e200, abundance=1e200), "positive and finite"),
        (dict(drag_pN_nm_s_per_rad=-0.1), "non-negative finite"),
        (dict(rotor_count=0), "integer in"),
        (dict(population_id="same", rotor_id="same"), "must be distinct"),
        (dict(n_end="c"), "n_end must be"),
        (dict(one_way=False), "require one_way=True"),
    ):
        with pytest.raises(ConfigError, match=match):
            machine.build_transporter(**kwargs)

    for kwargs, match in (
        (dict(direction=0), "exact integer -1 or \\+1"),
        (dict(direction=True), "exact integer -1 or \\+1"),
        (dict(direction=1.0), "exact integer -1 or \\+1"),
        (dict(ion_valence=0), "nonzero exact integer"),
        (dict(ion_valence=True), "nonzero exact integer"),
        (dict(preparation="salmonella_c34_h_motor", ion_valence=2), "requires ion_valence=1"),
        (dict(preparation="vibrio_c34_na_motor", ion_valence=-1), "requires ion_valence=1"),
        (dict(preparation="vibrio_c34_na_motor", proton_buffer=True), "only supported for H\\+"),
        (
            dict(preparation="ecoli_single_stator_step26", proton_buffer={"pK": 7.2}),
            "only supported for H\\+",
        ),
        (dict(preparation="vibrio_c34_na_motor", ph_n=7.4), "apply only to H\\+"),
        (dict(preparation="salmonella_c34_h_motor", ph_n=7.4, c_n_mM=1e-4), "not both"),
        (dict(preparation="salmonella_c34_h_motor", ph_p=6.8, c_p_mM=1e-4), "not both"),
        (
            dict(preparation="salmonella_c34_h_motor", ph_n=-400.0),
            "concentration range|out-of-range",
        ),
        (
            dict(preparation="salmonella_c34_h_motor", ph_p=400.0),
            "concentration range|out-of-range",
        ),
        (
            dict(preparation="salmonella_c34_h_motor", proton_buffer={"species_id": "H"}),
            "must not collide",
        ),
        (
            dict(preparation="salmonella_c34_h_motor", proton_buffer={"mode": "bogus"}),
            "proton_buffer.mode must be",
        ),
        (
            dict(preparation="salmonella_c34_h_motor", proton_buffer={"unknown_k": 1}),
            "Unknown proton_buffer key",
        ),
        (dict(external_source=None, external_torque_pN_nm=10.0), "requires external_source"),
        (dict(composite=False, operators=[{"law": "dummy"}]), "composite=True"),
        (dict(one_way=False), "require one_way=True"),
        (dict(end_time=1e308, dt=1e-300), "end_time / dt must be positive and finite"),
        (dict(c_n_mM=1e200, cell_volume_pL=1e200), "Initial intracellular amount"),
        (dict(c_p_mM=1e200, outside_volume_pL=1e200), "Initial extracellular amount"),
        (dict(capacitance_F=1e250, vm_V=1e100), "q_cell_C is non-finite"),
    ):
        with pytest.raises(ConfigError, match=match):
            machine.build_world_definition(**kwargs)

    # Extreme 1e200 buffered concentration avoids intermediate b * c overflow and stays finite,
    # and Salmonella citation carries only genuine S. enterica PDBs (no B. subtilis PDB:6YSL).
    raw_big_buf = machine.build_world_definition(
        preparation="salmonella_c34_h_motor",
        c_n_mM=1e200,
        c_p_mM=1e200,
        proton_buffer={"cell_mM": 1e200, "outside_mM": 1e200, "pK": 7.2, "buffer_outside": True},
        cell_volume_pL=1.0,
        outside_volume_pL=1.0,
    )
    assert math.isfinite(raw_big_buf["model"]["cells"][0]["initial_amount_fmol"]["H"])
    assert math.isfinite(raw_big_buf["model"]["extracellular"][0]["initial_amount_fmol"]["H"])
    assert "PDB:6YSL" not in bfm.get_preparation("salmonella_c34_h_motor").citation
    assert "6(6):712-721" in bfm.get_preparation("salmonella_c34_h_motor").citation

    # Extreme float64 signed log-sum stall limits (zero intermediate ratio overflow/underflow)
    # and fail-closed non-finite output guards.
    for c_ext in (1.0, 1e-300, 1e300):
        assert (
            bfm.thermodynamic_stall_torque_pN_nm(
                steps_per_turn=34, ion_valence=1, c_n_mM=c_ext, c_p_mM=c_ext, vm_V=0.0
            )
            == 0.0
        )
        assert (
            bfm.thermodynamic_stall_potential_V(
                steps_per_turn=34, ion_valence=1, c_n_mM=c_ext, c_p_mM=c_ext
            )
            == 0.0
        )
    tau_extreme = bfm.thermodynamic_stall_torque_pN_nm(
        steps_per_turn=34,
        ion_valence=1,
        c_n_mM=1e-200,
        c_p_mM=1e200,
        vm_V=0.0,
        temperature_K=310.0,
    )
    assert math.isfinite(tau_extreme)
    assert tau_extreme == pytest.approx(
        -(34.0 / (2.0 * math.pi)) * overdamped_rotor.kbt_pn_nm(310.0) * (400.0 * math.log(10.0)),
        rel=1e-13,
    )
    v_extreme = bfm.thermodynamic_stall_potential_V(
        steps_per_turn=34,
        ion_valence=1,
        c_n_mM=1e-200,
        c_p_mM=1e200,
        external_torque_pN_nm=tau_extreme,
        temperature_K=310.0,
    )
    assert abs(v_extreme) <= 1e-12
    for fn, bad_kwargs in (
        (
            bfm.thermodynamic_stall_torque_pN_nm,
            dict(steps_per_turn=34, ion_valence=1, c_n_mM=1.0, c_p_mM=1.0, vm_V=1e308),
        ),
        (
            bfm.thermodynamic_stall_torque_pN_nm,
            dict(
                steps_per_turn=34,
                ion_valence=1,
                c_n_mM=1.0,
                c_p_mM=1.0,
                vm_V=-0.1,
                temperature_K=1e308,
            ),
        ),
        (
            bfm.thermodynamic_stall_potential_V,
            dict(
                steps_per_turn=1,
                ion_valence=1,
                c_n_mM=1.0,
                c_p_mM=1.0,
                external_torque_pN_nm=1e308,
                temperature_K=1.0,
            ),
        ),
        (
            bfm.thermodynamic_stall_potential_V,
            dict(steps_per_turn=34, ion_valence=0, c_n_mM=1.0, c_p_mM=1.0),
        ),
    ):
        with pytest.raises(ConfigError):
            fn(**bad_kwargs)

    # Exact zero-parameter gear proportionality and voltage slope
    # (e / Theta = 254.994 pN*nm/V at c=10).
    tau_34 = bfm.thermodynamic_stall_torque_pN_nm(
        steps_per_turn=34, ion_valence=1, c_n_mM=10.0, c_p_mM=100.0, vm_V=-0.12
    )
    tau_38 = bfm.thermodynamic_stall_torque_pN_nm(
        steps_per_turn=38, ion_valence=1, c_n_mM=10.0, c_p_mM=100.0, vm_V=-0.12
    )
    tau_26 = bfm.thermodynamic_stall_torque_pN_nm(
        steps_per_turn=26, ion_valence=1, c_n_mM=10.0, c_p_mM=100.0, vm_V=-0.12
    )
    assert tau_38 / tau_34 == pytest.approx(38.0 / 34.0, rel=1e-14)
    assert tau_34 / tau_26 == pytest.approx(34.0 / 26.0, rel=1e-14)
    slope_c10 = abs(
        bfm.thermodynamic_stall_torque_pN_nm(
            steps_per_turn=10, ion_valence=1, c_n_mM=1.0, c_p_mM=1.0, vm_V=-1.0
        )
    )
    assert slope_c10 == pytest.approx(
        (10.0 / (2.0 * math.pi)) * overdamped_rotor.kbt_pn_nm(310.0) * (F / (R * 310.0)),
        rel=1e-14,
    )
    assert slope_c10 == pytest.approx(254.994418, abs=1e-4)
    # Zero external torque reduces V_stall identically to the ion's Nernst potential.
    v_nernst = bfm.thermodynamic_stall_potential_V(
        steps_per_turn=34, ion_valence=1, c_n_mM=10.0, c_p_mM=100.0, temperature_K=310.0
    )
    assert v_nernst == pytest.approx((R * 310.0 / F) * math.log(10.0), rel=1e-14)
    # Inverse holds for negative/multivalent valences and both directions.
    for z_val in (-2, -1, 1, 2):
        for d_val in (1, -1):
            t_z = bfm.thermodynamic_stall_torque_pN_nm(
                steps_per_turn=34,
                ion_valence=z_val,
                c_n_mM=15.0,
                c_p_mM=80.0,
                vm_V=-0.09,
                direction=d_val,
            )
            v_z = bfm.thermodynamic_stall_potential_V(
                steps_per_turn=34,
                ion_valence=z_val,
                c_n_mM=15.0,
                c_p_mM=80.0,
                external_torque_pN_nm=t_z,
                direction=d_val,
            )
            assert v_z == pytest.approx(-0.09, rel=1e-14, abs=1e-15)

    # Analytical stall torque <-> stall potential inverses across all 4 preparations and both
    # directions, plus 15 live host-NumPy engine probes covering every preparation, both rotary
    # laws (`rotary_step`, `rotary_serial`), both directions (+1, -1), both proton buffer modes
    # (`cells.binding.rapid_binding@1`, `cells.kind.rapid_proton_buffer@1`), and all 3 regimes
    # (forward, stall, reverse).
    for _, _, stoich, ion, _, _ in expected_preps.values():
        steps = stoich["steps_per_turn"]
        c_n = 1000.0 * (10.0 ** (-7.4)) if ion == "H" else 10.0
        c_p = 1000.0 * (10.0 ** (-6.8)) if ion == "H" else 100.0
        for d_sign in (1, -1):
            tau_s = bfm.thermodynamic_stall_torque_pN_nm(
                steps_per_turn=steps,
                ion_valence=1,
                c_n_mM=c_n,
                c_p_mM=c_p,
                vm_V=-0.12,
                direction=d_sign,
            )
            v_s = bfm.thermodynamic_stall_potential_V(
                steps_per_turn=steps,
                ion_valence=1,
                c_n_mM=c_n,
                c_p_mM=c_p,
                external_torque_pN_nm=tau_s,
                direction=d_sign,
            )
            assert v_s == pytest.approx(-0.12, rel=1e-14, abs=1e-15)

    probe_matrix: tuple[tuple[str, str, int, bool | dict[str, object]], ...] = (
        ("salmonella_c34_h_motor", "rotary_step", 1, True),
        (
            "salmonella_c34_h_motor",
            "rotary_serial",
            -1,
            {"mode": "rapid_proton_buffer", "pK": 7.2},
        ),
        ("campylobacter_c38_h_motor", "rotary_step", -1, False),
        ("vibrio_c34_na_motor", "rotary_serial", 1, False),
        ("ecoli_single_stator_step26", "rotary_step", 1, False),
    )
    for prep_id, law, d_sign, buf_fwd in probe_matrix:
        _, _, stoich, ion, _, _ = expected_preps[prep_id]
        steps = stoich["steps_per_turn"]
        c_n = 1000.0 * (10.0 ** (-7.4)) if ion == "H" else 10.0
        c_p = 1000.0 * (10.0 ** (-6.8)) if ion == "H" else 100.0
        tau_s = bfm.thermodynamic_stall_torque_pN_nm(
            steps_per_turn=steps,
            ion_valence=1,
            c_n_mM=c_n,
            c_p_mM=c_p,
            vm_V=-0.12,
            direction=d_sign,
        )
        for label, tau_x in (
            ("fwd", 0.0),
            ("stall", tau_s),
            ("rev", tau_s - d_sign * 40.0),
        ):
            raw = machine.build_world_definition(
                preparation=prep_id,
                law=law,
                direction=d_sign,
                external_torque_pN_nm=tau_x,
                vm_V=-0.12,
                proton_buffer=buf_fwd if label == "fwd" else False,
                jit=False,
            )
            spec = parse_spec(raw)
            impl = get_model(spec.model)
            st, params = impl.initial_values(spec)
            ctrl = impl.Control(*(v[0] for v in control_values(spec, [0.0])))
            ro = impl.readouts(st, ctrl, params, xp=np)
            assert bool(ro.valid)
            hist1 = impl.STATE_TYPE(*(np.asarray(v)[None, ...] for v in st))
            obs = impl.observe_history(np.array([0.0]), hist1, params, [0.0], spec)
            j = float(obs.cycle_rate_fmol_s[0, 0, 0])
            omega = float(obs.rotor_speed_rad_s[0, 0])
            tau_u = float(obs.rotor_population_torque_pN_nm[0, 0])
            if label == "stall":
                assert abs(j) <= 1e-16
                assert abs(omega) <= 1e-12
                assert tau_u == pytest.approx(-tau_s, rel=1e-12, abs=1e-11)
            elif label == "fwd":
                assert j > 0.0 and omega * d_sign > 0.0 and tau_u * d_sign > 0.0
            else:
                assert j < 0.0 and omega * d_sign < 0.0

    # Verify FR-85 direction=-1 physical reversal with inward ion flux on host NumPy step.
    for law in ("rotary_step", "rotary_serial"):
        raw_dir = machine.build_world_definition(
            preparation="vibrio_c34_na_motor",
            law=law,
            direction=-1,
            external_torque_pN_nm=0.0,
            vm_V=-0.12,
            dt=1.0e-4,
            end_time=2.0e-4,
            jit=False,
        )
        spec_dir = parse_spec(raw_dir)
        impl_dir = get_model(spec_dir.model)
        st0, p_dir = impl_dir.initial_values(spec_dir)
        ctrl0 = impl_dir.Control(*(v[0] for v in control_values(spec_dir, [0.0])))
        st1, ok = impl_dir.imex_step(st0, 1.0e-4, ctrl0, p_dir, xp=np)
        assert bool(ok)
        hist = impl_dir.STATE_TYPE(*(np.stack(v) for v in zip(st0, st1, strict=True)))
        diag = impl_dir.check_values(hist, spec_dir, steps=np.array([0, 1]))
        assert diag["max_rotor_energy_error_pJ"] <= 1e-18
        assert diag["max_rotor_turns_error_rad"] <= 1e-10
        assert diag["max_energy_balance_relative"] <= 1e-6
        assert float(st1.cycle_count[0, 0]) > 0.0  # inward Na+ down its gradient
        assert float(st1.rotor_angle_rad[0]) < 0.0  # physical CW reversal


def test_bacterial_flagellar_motor_compiled_forward_stall_reverse_and_composite(tmp_path):
    """Compiled end-to-end execution of `cells.machine.bacterial_flagellar_motor@1`:
      1) `cells.model.resolved_pump_tissue@3` (`salmonella_c34_h_motor`, `law='rotary_step'`,
         single compiled window program reused across forward driving, exact stall, and opposing
         reverse mechanical-work-driven H+ pumping) with `row_checks='device'`, exact material /
         charge / energy / `rotor_energy` / `rotor_turns` closure, and bitwise checkpoint restart;
      2) `cells.model.resolved_pump_composite@1` compiled via `cells.execution.runner.run`
         (`vibrio_c34_na_motor`, `law='rotary_serial'`, `reservoir_outside=True`);
      3) Buffered `CompositeModel` (`salmonella_c34_h_motor`, `law='rotary_serial'`) exercising
         both `cells.binding.rapid_binding@1` and `cells.kind.rapid_proton_buffer@1` on host
         NumPy with full ledger closure."""
    machine = machine_registry.active().lookup(bfm.DECLARED_ID)
    dt, end_time = 1.0e-4, 8.0e-4
    obs = [0.0, 4.0 * dt, end_time]
    T_K = 310.0
    ph_n, ph_p = 7.4, 6.8
    h_n = 1000.0 * (10.0 ** (-ph_n))
    h_p = 1000.0 * (10.0 ** (-ph_p))
    vm_V = -0.12
    tau_stall = bfm.thermodynamic_stall_torque_pN_nm(
        steps_per_turn=34,
        ion_valence=1,
        c_n_mM=h_n,
        c_p_mM=h_p,
        vm_V=vm_V,
        temperature_K=T_K,
        direction=1,
    )
    assert tau_stall < 0.0  # opposing physical external torque at direction=+1

    def _run_v3(
        tau_ext: float, *, expect_sign: int, row_mode: str = "host", check_restart: bool = False
    ):
        raw = machine.build_world_definition(
            preparation="salmonella_c34_h_motor",
            law="rotary_step",
            rate_constant=5.0e-4,
            rotor_count=100,
            drag_pN_nm_s_per_rad=0.2,
            external_torque_pN_nm=tau_ext,
            vm_V=vm_V,
            ph_n=ph_n,
            ph_p=ph_p,
            temperature_K=T_K,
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
        assert diag["max_balance_error_fmol"] <= 1e-12
        assert diag["max_global_balance_error_fmol"] <= 1e-12
        assert diag["max_rotor_energy_error_pJ"] <= 1e-18
        assert diag["max_rotor_turns_error_rad"] <= 1e-10

        final = wins[-1].final.state
        extent = float(final.cycle_count[0, 0])
        angle = float(final.rotor_angle_rad[0])
        fwd = float(final.cycle_forward_fmol[0, 0])
        bwd = float(final.cycle_backward_fmol[0, 0])
        q_kin = float(final.cycle_dissipated_energy_pJ[0])
        q_drag = float(final.rotor_dissipated_energy_pJ[0])
        w_pop = float(final.rotor_population_energy_pJ[0])
        w_ext = float(final.rotor_external_work_pJ[0])

        assert fwd > 0.0 and bwd > 0.0
        assert (fwd - bwd) == pytest.approx(extent, rel=1e-12, abs=1e-18)
        assert (w_pop + w_ext) == pytest.approx(q_drag, rel=1e-12, abs=1e-21)

        # Exact 1:1 H+ transport stoichiometry and exact step angle Theta = 2*pi/34.
        h_i = list(spec.model.species_ids).index("H")
        assert float(final.amount_increment[h_i, 0]) == pytest.approx(
            extent, rel=1e-12, abs=1e-18
        )
        assert float(final.extracellular_amount_increment[h_i, 0]) == pytest.approx(
            -extent, rel=1e-12, abs=1e-18
        )
        expected_angle = (2.0 * math.pi / 34.0) * (overdamped_rotor.N_PER_FMOL / 100.0) * extent
        assert angle == pytest.approx(expected_angle, rel=1e-12, abs=1e-12)

        if expect_sign == 0:
            assert abs(extent) <= 1e-12 * 5.0e-4 * end_time
            assert abs(angle) <= 1e-10
            assert q_kin >= 0.0 and abs(q_kin) <= 1e-18
            assert q_drag >= 0.0 and abs(q_drag) <= 1e-18
        elif expect_sign > 0:
            assert extent > 0.0 and angle > 0.0 and fwd > bwd
            assert w_ext == 0.0 and w_pop > 0.0 and q_drag > 0.0 and q_kin > 0.0
        else:
            # Mechanical external work drives reverse H+ pumping against
            # the electrochemical gradient.
            assert extent < 0.0 and angle < 0.0 and bwd > fwd
            assert w_ext > 0.0 and w_pop < 0.0 and q_drag > 0.0 and q_kin > 0.0

        if check_restart:
            snap = write_snapshot(tmp_path / "bfm_half", spec, wins[0].final)
            loaded = load_snapshot(snap)
            resumed = windows(spec, 4, "host", loaded.checkpoint)
            assert len(resumed) == 1
            for arr_a, arr_b in zip(final, resumed[-1].final.state, strict=True):
                np_a, np_b = np.asarray(arr_a), np.asarray(arr_b)
                assert np_a.dtype == np_b.dtype and np_a.tobytes() == np_b.tobytes()

    _run_v3(0.0, expect_sign=+1, row_mode="device", check_restart=True)
    _run_v3(tau_stall, expect_sign=0, row_mode="host")
    _run_v3(tau_stall - 40.0, expect_sign=-1, row_mode="host")

    # 2. Compiled `cells.model.resolved_pump_composite@1` via `runner.run` on
    #    Na+-driven `vibrio_c34_na_motor` with `law='rotary_serial'` and grounded bath.
    raw_comp_run = machine.build_world_definition(
        preparation="vibrio_c34_na_motor",
        law="rotary_serial",
        intermediate_energy_kT=2.0,
        inhibition_k_mM=50.0,
        rate_constant=5.0e-4,
        rotor_count=100,
        drag_pN_nm_s_per_rad=0.2,
        composite=True,
        reservoir_outside=True,
        trapezoid_heat=False,
        vm_V=-0.12,
        dt=dt,
        end_time=dt,
        observation_times=[0.0, dt],
        jit=True,
    )
    spec_comp_run = parse_spec(raw_comp_run)
    assert isinstance(spec_comp_run.model, CompositeModel)
    assert raw_comp_run["model"]["id"] == COMPOSITE_MODEL_ID
    res_comp = runner.run(spec_comp_run)
    assert res_comp.diagnostics["max_energy_balance_relative"] <= 1e-5
    assert res_comp.diagnostics["max_balance_error_fmol"] <= 1e-12
    assert res_comp.diagnostics["max_global_balance_error_fmol"] <= 1e-12
    assert res_comp.diagnostics["max_global_charge_bound_ratio"] <= 1.0
    assert res_comp.diagnostics["max_rotor_energy_error_pJ"] <= 1e-18
    assert res_comp.diagnostics["max_rotor_turns_error_rad"] <= 1e-10
    assert float(res_comp.final.state.cycle_count[0, 0]) > 0.0
    assert float(res_comp.final.state.rotor_angle_rad[0]) > 0.0
    assert float(res_comp.final.state.rotor_dissipated_energy_pJ[0]) > 0.0

    # 3. Buffered `CompositeModel` on host NumPy exercising BOTH `cells.binding.rapid_binding@1`
    #    and `cells.kind.rapid_proton_buffer@1` beside `law='rotary_serial'`.
    for buf_cfg in (True, {"mode": "rapid_proton_buffer", "pK": 7.2, "cell_mM": 25.0}):
        raw_buf = machine.build_world_definition(
            preparation="campylobacter_c38_h_motor",
            law="rotary_serial",
            intermediate_energy_kT=1.5,
            inhibition_k_mM=1.0e-3,
            composite=True,
            proton_buffer=buf_cfg,
            vm_V=-0.12,
            ph_n=7.4,
            ph_p=6.8,
            dt=dt,
            end_time=dt,
            observation_times=[0.0, dt],
            jit=False,
        )
        spec_buf = parse_spec(raw_buf)
        assert isinstance(spec_buf.model, CompositeModel)
        impl_buf = get_model(spec_buf.model)
        st_b, p_b = impl_buf.initial_values(spec_buf)
        st_in = impl_buf.inner.STATE_TYPE(
            *(getattr(st_b, f) for f in impl_buf.inner.STATE_TYPE._fields)
        )
        p_in = impl_buf.inner.LAYOUT_TYPE(
            *(getattr(p_b, f) for f in impl_buf.inner.LAYOUT_TYPE._fields)
        )
        ctrl_in = impl_buf.inner.Control(
            *(v[0] for v in control_values(projection(spec_buf), [0.0]))
        )
        st_in1, ok_b = impl_buf.inner.imex_step(st_in, dt, ctrl_in, p_in, xp=np)
        assert bool(ok_b)
        final_b = st_b._replace(**st_in1._asdict())
        hist_b = impl_buf.STATE_TYPE(*(np.stack(v) for v in zip(st_b, final_b, strict=True)))
        diag_b = impl_buf.check_values(hist_b, spec_buf, steps=np.array([0, 1]))
        assert diag_b["max_energy_balance_relative"] <= 1e-5
        assert diag_b["max_balance_error_fmol"] <= 1e-12
        assert diag_b["max_global_balance_error_fmol"] <= 1e-12
        assert diag_b["max_global_charge_bound_ratio"] <= 1.0
        assert diag_b["max_rotor_energy_error_pJ"] <= 1e-18
        assert diag_b["max_rotor_turns_error_rad"] <= 1e-10
        assert float(final_b.cycle_count[0, 0]) > 0.0
        assert float(final_b.rotor_angle_rad[0]) > 0.0
