"""cells.machine.bacterial_flagellar_motor@1: second declared runnable molecular machine
(docs/O2_DECLARED_MACHINES_DESIGN.md; docs/ROTARY_LOAD_DESIGN.md;
docs/COUPLED_ROTARY_LOAD_DESIGN.md).

Inert machine module loaded deterministically via `model_table.MACHINE_HOMES`: importing this
module registers nothing on `machines.BUILTIN` until `cells.registry.machines.active()` loads it.

This machine binds registered Cells engine pieces (`cells.kind.transporter@1`,
`cells.cycle.ion_rotary_step@1`, `cells.cycle.ion_rotary_serial@1`,
`cells.binding.rapid_binding@1`, `cells.kind.rapid_proton_buffer@1`) on
`cells.model.resolved_pump_tissue@3` and `cells.model.resolved_pump_composite@1` with zero
traced JAX kernel edits and zero O2 infrastructure edits. All five bound pieces are actively
runnable through this machine's builders.

All four attached biological reference preparations carry `parameter_status="stoichiometry_only"`:
only the structural C-ring symmetry or single-stator stepping symmetry (`steps_per_turn`) and
driving ion identity (`H+` or `Na+`) are taken from cited structural/experimental studies. In real
multi-stator bacterial flagellar motors, multiple stator units engage the C-ring in parallel so
effective ions per revolution scale with active stator count, whereas the aggregate engine laws
couple one effective ion crossing per rotor step (`Theta = 2*pi / steps_per_turn`) with declared
user/model kinetic and mechanical parameters (`load_share`, `voltage_share`,
`intermediate_energy_kT`, `inhibition_k_mM`, `drag_pN_nm_s_per_rad`, `rate_constant`, `abundance`).
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType

from cells.definitions.specs import ConfigError
from cells.laws.electrochemistry import CHARGE_PER_FMOL, F, R
from cells.laws.mechanics import overdamped_rotor
from cells.registry.kind_registry import qualified
from cells.registry.laws import Citation, CitedWork
from cells.registry.machines import (
    BiologicalIdentity,
    BiologicalPreparation,
    BoundPiece,
    MachineDeclaration,
)

MACHINE_ID = "cells.machine.bacterial_flagellar_motor@1"
DECLARED_ID = qualified(MACHINE_ID)

ROTARY_STEP_LAW_ID = "cells.cycle.ion_rotary_step@1"
ROTARY_SERIAL_LAW_ID = "cells.cycle.ion_rotary_serial@1"
HOST_KIND_ID = "cells.kind.transporter@1"
RAPID_BINDING_LAW_ID = "cells.binding.rapid_binding@1"
PROTON_BUFFER_KIND_ID = "cells.kind.rapid_proton_buffer@1"

_PH_REFERENCE_MM = 1000.0  # 1 M = 1000 mM
_MAX_STEPS_PER_TURN = 100_000

PREPARATIONS: tuple[BiologicalPreparation, ...] = (
    BiologicalPreparation(
        preparation_id="salmonella_c34_h_motor",
        organism="Salmonella enterica",
        taxon_id=28901,
        compartment="inner_membrane",
        c_ring_subunits=34,
        stoichiometry=MappingProxyType({"n_H": 1, "steps_per_turn": 34}),
        parameter_status="stoichiometry_only",
        citation=(
            "Johnson S, Deme JC, Furlong EJ, Caesar JJE, Chevance FFV, Hughes KT, Lea SM (2024) "
            "Nat Microbiol 9(5):1282-1292 (C34 C-ring PDB:8UOX); basal body PDB:7NVG Johnson S "
            "et al. (2021) Nat Microbiol 6(6):712-721"
        ),
        doi="10.1038/s41564-024-01630-z",
        notes=(
            "H+-driven enteric flagellar motor with 34-fold FliG/FliM C-ring cryo-EM symmetry "
            "(PDB:8UOX, doi:10.1038/s41564-024-01630-z; 34-fold FliF MS-ring PDB:7NVG, "
            "doi:10.1038/s41564-021-00895-y; pentameric-dimeric MotA5MotB2 stator architecture "
            "resolved in Bacillus subtilis PDB:6YSL, doi:10.1038/s41564-020-0788-8). "
            "stoichiometry_only: steps_per_turn=34 sets an effective tight-coupling 1 H+/step "
            "symmetry gear, not a measured full-motor ion-per-revolution count; in vivo multiple "
            "parallel MotA5MotB2 stator units (up to ~10-12 at high load) scale ions per turn "
            "with active stator occupancy, and all kinetic/drag prefactors are user/model inputs."
        ),
    ),
    BiologicalPreparation(
        preparation_id="campylobacter_c38_h_motor",
        organism="Campylobacter jejuni",
        taxon_id=197,
        compartment="inner_membrane",
        c_ring_subunits=38,
        stoichiometry=MappingProxyType({"n_H": 1, "steps_per_turn": 38}),
        parameter_status="stoichiometry_only",
        citation=(
            "Santiveri M, Roa-Eguiara A, Kuhne C, Wadhwa N, Hu H, Berg HC, Erhardt M, Taylor NMI "
            "(2020) Cell 183(1):244-257.e16 (MotA5MotB2 stator PDB:6YKM); in situ C38 C-ring "
            "cryo-ET Drobnic T et al. (2025) Nat Microbiol 10(7):1723-1740"
        ),
        doi="10.1016/j.cell.2020.08.016",
        notes=(
            "H+-driven high-torque epsilon-proteobacterial motor combining the Campylobacter "
            "jejuni MotA5MotB2 stator cryo-EM structure (PDB:6YKM, doi:10.1016/j.cell.2020.08.016) "
            "with the 38-fold in situ C-ring symmetry resolved by subtomogram cryo-ET (Drobnic T "
            "et al. 2025, doi:10.1038/s41564-025-02012-9, accommodating 17 stator complexes). "
            "stoichiometry_only: steps_per_turn=38 sets an effective 1 H+/step tight-coupling "
            "symmetry gear rather than full multi-stator ion flux per revolution, and all "
            "kinetic/drag parameters remain explicit user/model inputs."
        ),
    ),
    BiologicalPreparation(
        preparation_id="vibrio_c34_na_motor",
        organism="Vibrio alginolyticus",
        taxon_id=663,
        compartment="inner_membrane",
        c_ring_subunits=34,
        stoichiometry=MappingProxyType({"n_Na": 1, "steps_per_turn": 34}),
        parameter_status="stoichiometry_only",
        citation=(
            "Nishikino T, Takekawa N, Kishikawa J, Hirose M, Kojima S, Homma M, Kato T, Imada K "
            "(2025) PNAS 122(1):e2415713122 (PomA5PomB2 Na+ stator PDB:8ZYV); C34 C-ring cryo-ET "
            "Carroll BL et al. (2020) eLife 9:e61446"
        ),
        doi="10.1073/pnas.2415713122",
        notes=(
            "Na+-driven marine polar flagellar motor combining the Vibrio alginolyticus "
            "PomA5PomB2 cryo-EM stator structure with NaCl (PDB:8ZYV, "
            "doi:10.1073/pnas.2415713122) and 34-fold C-ring symmetry across CCW and CW states "
            "(Carroll BL et al. 2020, doi:10.7554/eLife.61446). stoichiometry_only: "
            "steps_per_turn=34 sets an effective tight-coupling 1 Na+/step symmetry gear, not a "
            "measured multi-stator Na+/rev count, and all kinetic/drag parameters are user/model "
            "inputs."
        ),
    ),
    BiologicalPreparation(
        preparation_id="ecoli_single_stator_step26",
        organism="Escherichia coli",
        taxon_id=562,
        compartment="inner_membrane",
        c_ring_subunits=None,
        stoichiometry=MappingProxyType({"n_Na": 1, "steps_per_turn": 26}),
        parameter_status="stoichiometry_only",
        citation=(
            "Sowa Y, Rowe AD, Leake MC, Yakushi T, Homma M, Ishijima A, Berry RM (2005) "
            "Nature 437(7060):916-919"
        ),
        doi="10.1038/nature04003",
        notes=(
            "Functional single-stator stepping benchmark resolving 26 discrete steps per "
            "revolution in a chimeric Na+-driven stator (Vibrio alginolyticus-derived PomA/PotB) "
            "expressed in Escherichia coli at low sodium motive force "
            "(doi:10.1038/nature04003). c_ring_subunits is None "
            "because 26 is an observed single-stator stepping periodicity rather than a C-ring "
            "subunit count (native enteric C-rings carry ~34 FliG/FliM subunits in cryo-EM such "
            "as Salmonella PDB:8UOX and native E. coli motors are H+-driven). stoichiometry_only: "
            "steps_per_turn=26 sets an effective tight-coupling 1 Na+/step gear with explicit "
            "user/model kinetic and drag parameters."
        ),
    ),
)
_PREPARATIONS_BY_ID = MappingProxyType({p.preparation_id: p for p in PREPARATIONS})

IDENTITY = BiologicalIdentity(
    canonical_name="Bacterial flagellar rotary motor (MotAB/PomAB stator + FliG/FliM/FliN C-ring)",
    complex_class="bacterial_flagellar_motor",
    ec_number="none; non-enzymatic motor (TCDB 1.A.30)",
    go_complex_id="GO:0120100",
    subunit_architecture=MappingProxyType(
        {
            "stator_complex": (
                "Pentameric-dimeric ion-conducting stator units anchored to peptidoglycan "
                "(H+-driven MotA_5 MotB_2 in enteric, epsilon-proteobacterial, and Gram-positive "
                "bacteria such as Salmonella enterica, Escherichia coli, Campylobacter jejuni "
                "[PDB:6YKM], and Bacillus subtilis [PDB:6YSL]; Na+-driven PomA_5 PomB_2 in marine "
                "Vibrio alginolyticus [PDB:8ZYV]); multiple stator units (~10-12 in enteric "
                "bacteria, 17 in C. jejuni) dynamically engage the C-ring in parallel"
            ),
            "rotor_switch_complex": (
                "Transmembrane MS-ring (FliF, 34-fold in Salmonella basal body PDB:7NVG) coupled "
                "to cytoplasmic C-ring switch complex (FliG/FliM/FliN, 34-fold in Salmonella "
                "PDB:8UOX and Vibrio alginolyticus cryo-ET, 38-fold in Campylobacter jejuni "
                "cryo-ET; Gram-positive Bacillus subtilis replaces FliN with FliY) driving the "
                "axial rod, hook, and flagellar filament"
            ),
        }
    ),
    preparations=PREPARATIONS,
)


def _exact_int(value: object, name: str, *, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{name} must be an exact integer, got {value!r}")
    if not (low <= value <= high):
        raise ConfigError(f"{name} must be an integer in [{low}, {high}], got {value}")
    return value


def _validate_direction(value: object, name: str = "direction") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value not in (-1, 1):
        raise ConfigError(f"{name} must be exact integer -1 or +1, got {value!r}")
    return value


def _validate_ion_valence(value: object, name: str = "ion_valence") -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not (-6 <= value <= 6)
        or value == 0
    ):
        raise ConfigError(f"{name} must be a nonzero exact integer in [-6, 6], got {value!r}")
    return value


def _positive_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be a positive finite number, got {value!r}")
    out = float(value)
    if not (math.isfinite(out) and out > 0.0):
        raise ConfigError(f"{name} must be a positive finite number, got {value!r}")
    return out


def _nonnegative_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be a non-negative finite number, got {value!r}")
    out = float(value)
    if not (math.isfinite(out) and out >= 0.0):
        raise ConfigError(f"{name} must be a non-negative finite number, got {value!r}")
    return out


def _unit_interval(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be a finite number in [0, 1], got {value!r}")
    out = float(value)
    if not (math.isfinite(out) and 0.0 <= out <= 1.0):
        raise ConfigError(f"{name} must be a finite number in [0, 1], got {value!r}")
    return out


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ConfigError(f"{name} must be a finite number, got {value!r}")
    return out


def _finite_fsum(values: Sequence[float], label: str) -> float:
    try:
        out = math.fsum(values)
    except OverflowError as exc:
        raise ConfigError(f"{label} overflowed float64 range") from exc
    if not math.isfinite(out):
        raise ConfigError(f"{label} is non-finite: {out!r}")
    return out


def _ph_to_mM(value: object, name: str) -> float:
    ph = _finite(value, name)
    try:
        conc_mM = _PH_REFERENCE_MM * (10.0 ** (-ph))
    except OverflowError as exc:
        raise ConfigError(
            f"{name}={ph!r} overflows concentration range (must yield 1e-300 <= c_mM <= 1e300)"
        ) from exc
    if not (math.isfinite(conc_mM) and 1.0e-300 <= conc_mM <= 1.0e300):
        raise ConfigError(
            f"{name}={ph!r} produces out-of-range concentration {conc_mM!r} mM "
            "(must be in [1e-300, 1e300])"
        )
    return conc_mM


def _bool_flag(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{name} must be a bool, got {value!r}")
    return value


def _nonempty_name(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{name} must be a non-empty string, got {value!r}")
    return value


def get_preparation(preparation_id: str) -> BiologicalPreparation:
    """Return the cited `BiologicalPreparation` for `preparation_id`, failing closed if unknown."""
    if not isinstance(preparation_id, str) or preparation_id not in _PREPARATIONS_BY_ID:
        available = ", ".join(sorted(_PREPARATIONS_BY_ID))
        raise ConfigError(
            f"Unknown bacterial flagellar motor preparation {preparation_id!r}; "
            f"available: {available}"
        )
    return _PREPARATIONS_BY_ID[preparation_id]


def _preparation_ion_and_steps(prep: BiologicalPreparation) -> tuple[str, int]:
    steps = prep.stoichiometry["steps_per_turn"]
    if "n_H" in prep.stoichiometry:
        return "H", steps
    if "n_Na" in prep.stoichiometry:
        return "Na", steps
    raise ConfigError(f"Preparation {prep.preparation_id!r} has unrecognized ion stoichiometry")


def thermodynamic_stall_torque_pN_nm(
    *,
    steps_per_turn: int,
    ion_valence: int,
    c_n_mM: float,
    c_p_mM: float,
    vm_V: float,
    temperature_K: float = 310.0,
    direction: int = 1,
) -> float:
    """Exact zero-flux physical external stall torque tau_ext (pN*nm) where X = x + w_0 = 0.

    Matches `cells.cycle.ion_rotary_step@1`, `cells.cycle.ion_rotary_serial@1`, and
    `cells.laws.mechanics.overdamped_rotor` with zero free kinetic parameters. With forward cycle
    `ion(P) -> ion(N)` moving charge `q = -z` from N to P, dimensionless membrane voltage
    `psi = F * V_m / (R * T)` (`V_m = phi_N - phi_P`), step angle `Theta = 2*pi / c`, and
    external load work `w_0 = -Theta * (direction * tau_ext) / (k_B * T)`:

        x = ln(c_N) - ln(c_P) - q * psi = ln(c_N) - ln(c_P) + z * psi,
        X = x + w_0 = 0  ==>  tau_ext_stall = direction * (c / (2*pi)) * k_B * T * x.

    Passing this value as `external_torque_pN_nm` yields exact zero flux (`J = 0`) and zero rotor
    speed (`omega = 0`), while the motor's own counterbalancing stall torque readout is
    `rotor_population_torque_pN_nm = -tau_ext_stall = direction * (c / (2*pi)) * k_B * T * (-x)`.
    Evaluates signed log sums via `_finite_fsum` with zero intermediate concentration ratios,
    failing closed with `ConfigError` on invalid or non-finite inputs or outputs.
    """
    c_steps = _exact_int(steps_per_turn, "steps_per_turn", low=1, high=_MAX_STEPS_PER_TURN)
    z = _validate_ion_valence(ion_valence, "ion_valence")
    c_n = _positive_finite(c_n_mM, "c_n_mM")
    c_p = _positive_finite(c_p_mM, "c_p_mM")
    vm = _finite(vm_V, "vm_V")
    temp = _positive_finite(temperature_K, "temperature_K")
    dir_sign = _validate_direction(direction, "direction")

    rt = R * temp
    if not (math.isfinite(rt) and rt > 0.0):
        raise ConfigError(f"R * temperature_K is non-finite or non-positive: {rt!r}")
    psi = 0.0 if vm == 0.0 else (F / rt) * vm
    if not math.isfinite(psi):
        raise ConfigError(f"Computed dimensionless voltage is non-finite: {psi!r}")
    z_psi = z * psi
    if not math.isfinite(z_psi):
        raise ConfigError(f"Computed electrical affinity z * psi is non-finite: {z_psi!r}")
    x_aff = _finite_fsum((math.log(c_n), -math.log(c_p), z_psi), "electrochemical affinity")
    kbt = overdamped_rotor.kbt_pn_nm(temp)
    if not (math.isfinite(kbt) and kbt > 0.0):
        raise ConfigError(f"k_B * temperature_K is non-finite or non-positive: {kbt!r}")
    theta = overdamped_rotor.step_angle(1, c_steps)
    tau_ext = dir_sign * (kbt / theta) * x_aff
    if not math.isfinite(tau_ext):
        raise ConfigError(f"Computed stall torque is non-finite: {tau_ext!r}")
    return 0.0 if tau_ext == 0.0 else tau_ext


def thermodynamic_stall_potential_V(
    *,
    steps_per_turn: int,
    ion_valence: int,
    c_n_mM: float,
    c_p_mM: float,
    external_torque_pN_nm: float = 0.0,
    temperature_K: float = 310.0,
    direction: int = 1,
) -> float:
    """Exact zero-flux membrane potential V_m = phi_N - phi_P (V) where X = x + w_0 = 0.

    Solves `ln(c_N) - ln(c_P) + z * F * V_stall / (R * T) - (2*pi / c) * (direction * tau_ext) /
    (k_B * T) = 0`:

        V_stall = (R * T / (z * F)) * (
            ln(c_P) - ln(c_N) + (2*pi / c) * (direction * tau_ext) / (k_B * T)
        ).

    At `external_torque_pN_nm = 0.0`, reduces identically to the ion's Nernst equilibrium
    potential `(R * T / (z * F)) * (ln(c_P) - ln(c_N))`. Exact inverse of
    `thermodynamic_stall_torque_pN_nm`. Evaluates signed log sums via `_finite_fsum` with zero
    intermediate concentration ratios, failing closed with `ConfigError` on invalid or non-finite
    inputs or outputs.
    """
    c_steps = _exact_int(steps_per_turn, "steps_per_turn", low=1, high=_MAX_STEPS_PER_TURN)
    z = _validate_ion_valence(ion_valence, "ion_valence")
    c_n = _positive_finite(c_n_mM, "c_n_mM")
    c_p = _positive_finite(c_p_mM, "c_p_mM")
    tau_ext = _finite(external_torque_pN_nm, "external_torque_pN_nm")
    temp = _positive_finite(temperature_K, "temperature_K")
    dir_sign = _validate_direction(direction, "direction")

    rt = R * temp
    if not (math.isfinite(rt) and rt > 0.0):
        raise ConfigError(f"R * temperature_K is non-finite or non-positive: {rt!r}")
    kbt = overdamped_rotor.kbt_pn_nm(temp)
    if not (math.isfinite(kbt) and kbt > 0.0):
        raise ConfigError(f"k_B * temperature_K is non-finite or non-positive: {kbt!r}")
    theta = overdamped_rotor.step_angle(1, c_steps)
    w0_neg = 0.0 if tau_ext == 0.0 else (theta / kbt) * (dir_sign * tau_ext)
    if not math.isfinite(w0_neg):
        raise ConfigError(
            f"Computed dimensionless external torque work is non-finite: {w0_neg!r}"
        )
    rhs = _finite_fsum((math.log(c_p), -math.log(c_n), w0_neg), "stall potential affinity")
    v_stall = (rt / (z * F)) * rhs
    if not math.isfinite(v_stall):
        raise ConfigError(f"Computed stall potential is non-finite: {v_stall!r}")
    return 0.0 if v_stall == 0.0 else v_stall


def build_motor_transporter(
    *,
    population_id: str = "flagellar_motor",
    rotor_id: str = "flagellar_shaft",
    host: str = "membrane_0",
    preparation: str | None = None,
    law: str = "rotary_step",
    ion: str | None = None,
    steps_per_turn: int | None = None,
    load_share: float | None = None,
    voltage_share: float | None = None,
    intermediate_energy_kT: float | None = None,
    inhibition_k_mM: float | None = None,
    rate_constant: float = 5.0e-4,
    abundance: float = 1.0,
    rotor_count: int = 100,
    drag_pN_nm_s_per_rad: float = 0.2,
    external_source: str | None = "external_load",
    n_end: str = "a",
    one_way: bool = True,
) -> dict:
    """Build a validated `cells.kind.transporter@1` rotary block (`{"populations": [...],
    "rotors": [...]}`) for the bacterial flagellar motor.

    Supports both `law='rotary_step'` (`cells.cycle.ion_rotary_step@1`, default, qualified under
    `rotary-load-v3` D463) and `law='rotary_serial'` (`cells.cycle.ion_rotary_serial@1`, landed
    D481). Fails closed on unknown preparations, conflicting `(preparation, ion, steps_per_turn)`,
    law-incompatible parameters, invalid shares/booleans/non-integers, non-positive or overflowed
    `rate_constant * abundance`, negative drag, or unknown law selections.
    """
    pop_id = _nonempty_name(population_id, "population_id")
    shaft_id = _nonempty_name(rotor_id, "rotor_id")
    if pop_id == shaft_id:
        raise ConfigError(
            f"population_id and rotor_id must be distinct, both got {pop_id!r}"
        )
    host_id = _nonempty_name(host, "host")
    if n_end not in ("a", "b"):
        raise ConfigError(f"n_end must be 'a' or 'b', got {n_end!r}")
    one_way_flag = _bool_flag(one_way, "one_way")
    if not one_way_flag:
        raise ConfigError(
            "Turning rotary motor populations require one_way=True "
            "(cells.kind.transporter@1 enforces one-way records on rotary populations)"
        )
    k_rate = _positive_finite(rate_constant, "rate_constant")
    abund = _positive_finite(abundance, "abundance")
    n_rotors = _exact_int(rotor_count, "rotor_count", low=1, high=10**9)
    drag_val = _nonnegative_finite(drag_pN_nm_s_per_rad, "drag_pN_nm_s_per_rad")
    ext_src = (
        None if external_source is None else _nonempty_name(external_source, "external_source")
    )

    if law in ("rotary_step", ROTARY_STEP_LAW_ID):
        law_mode = "rotary_step"
        law_id = ROTARY_STEP_LAW_ID
    elif law in ("rotary_serial", ROTARY_SERIAL_LAW_ID):
        law_mode = "rotary_serial"
        law_id = ROTARY_SERIAL_LAW_ID
    else:
        raise ConfigError(
            f"Unknown flagellar motor law {law!r}; choose 'rotary_step' ({ROTARY_STEP_LAW_ID}) "
            f"or 'rotary_serial' ({ROTARY_SERIAL_LAW_ID})"
        )

    if preparation is not None:
        prep = get_preparation(preparation)
        prep_ion, prep_steps = _preparation_ion_and_steps(prep)
        if steps_per_turn is not None:
            given_steps = _exact_int(
                steps_per_turn, "steps_per_turn", low=1, high=_MAX_STEPS_PER_TURN
            )
            if given_steps != prep_steps:
                raise ConfigError(
                    f"Conflicting preparation {preparation!r} (steps_per_turn={prep_steps}) and "
                    f"steps_per_turn={given_steps}"
                )
        if ion is not None:
            given_ion = _nonempty_name(ion, "ion")
            if given_ion != prep_ion:
                raise ConfigError(
                    f"Conflicting preparation {preparation!r} (ion={prep_ion!r}) and "
                    f"ion={given_ion!r}"
                )
        resolved_ion, resolved_steps = prep_ion, prep_steps
    else:
        resolved_ion = "H" if ion is None else _nonempty_name(ion, "ion")
        resolved_steps = (
            34
            if steps_per_turn is None
            else _exact_int(steps_per_turn, "steps_per_turn", low=1, high=_MAX_STEPS_PER_TURN)
        )

    if law_mode == "rotary_step":
        if intermediate_energy_kT is not None or inhibition_k_mM is not None:
            raise ConfigError(
                f"intermediate_energy_kT and inhibition_k_mM apply only to law='rotary_serial' "
                f"({ROTARY_SERIAL_LAW_ID}), not law='rotary_step' ({ROTARY_STEP_LAW_ID})"
            )
        lam = 0.5 if load_share is None else _unit_interval(load_share, "load_share")
        zeta = 0.5 if voltage_share is None else _unit_interval(voltage_share, "voltage_share")
        parameters: dict[str, object] = {
            "steps_per_turn": resolved_steps,
            "load_share": lam,
            "voltage_share": zeta,
        }
    else:
        if load_share is not None or voltage_share is not None:
            raise ConfigError(
                f"load_share and voltage_share apply only to law='rotary_step' "
                f"({ROTARY_STEP_LAW_ID}), not law='rotary_serial' ({ROTARY_SERIAL_LAW_ID})"
            )
        e_kt = (
            0.0
            if intermediate_energy_kT is None
            else _finite(intermediate_energy_kT, "intermediate_energy_kT")
        )
        k_inh = (
            1.0
            if inhibition_k_mM is None
            else _positive_finite(inhibition_k_mM, "inhibition_k_mM")
        )
        parameters = {
            "steps_per_turn": resolved_steps,
            "intermediate_energy_kT": e_kt,
            "inhibition_k_mM": k_inh,
        }

    capacity_fmol_s = k_rate * abund
    if not (math.isfinite(capacity_fmol_s) and capacity_fmol_s > 0.0):
        raise ConfigError(
            "rate_constant * abundance must be positive and finite, "
            f"got {capacity_fmol_s!r} (rate_constant={k_rate!r}, abundance={abund!r})"
        )

    population = {
        "id": pop_id,
        "host": host_id,
        "law": law_id,
        "orientation": {"N": n_end},
        "capacity_fmol_s": capacity_fmol_s,
        "roles": {"ion": resolved_ion},
        "parameters": parameters,
        "held_rows": [],
        "one_way": one_way_flag,
    }
    rotor: dict[str, object] = {
        "id": shaft_id,
        "host": host_id,
        "count": n_rotors,
        "turned_by": pop_id,
        "drag": {"value": drag_val, "per": "rad_per_s"},
    }
    if ext_src is not None:
        rotor["external_source"] = ext_src

    return {"populations": [population], "rotors": [rotor]}


def _resolve_proton_buffer_config(
    proton_buffer: bool | Mapping[str, object],
    *,
    ion_id: str,
) -> dict[str, object] | None:
    if isinstance(proton_buffer, bool):
        if not proton_buffer:
            return None
        if ion_id != "H":
            raise ConfigError(
                "proton_buffer is only supported for H+-driven motors (ion='H'), "
                f"got ion={ion_id!r}"
            )
        return {
            "species_id": "B",
            "pK": 7.2,
            "cell_mM": 50.0,
            "outside_mM": 1.0e-6,
            "k_on_per_mM_s": 1.0e8,
            "buffer_outside": False,
            "mode": "rapid_binding",
        }
    if not isinstance(proton_buffer, Mapping):
        raise ConfigError(f"proton_buffer must be a bool or mapping, got {proton_buffer!r}")
    if ion_id != "H":
        raise ConfigError(
            f"proton_buffer is only supported for H+-driven motors (ion='H'), got ion={ion_id!r}"
        )
    allowed = {
        "species_id",
        "pK",
        "cell_mM",
        "outside_mM",
        "k_on_per_mM_s",
        "buffer_outside",
        "mode",
    }
    unknown = sorted(set(proton_buffer) - allowed)
    if unknown:
        raise ConfigError(f"Unknown proton_buffer key(s): {', '.join(unknown)}")
    species_id = _nonempty_name(proton_buffer.get("species_id", "B"), "proton_buffer.species_id")
    if species_id == ion_id:
        raise ConfigError(
            f"proton_buffer.species_id must not collide with driving ion {ion_id!r}"
        )
    pk_val = _finite(proton_buffer.get("pK", 7.2), "proton_buffer.pK")
    _ph_to_mM(pk_val, "proton_buffer.pK")
    mode = proton_buffer.get("mode", "rapid_binding")
    if mode not in ("rapid_binding", "rapid_proton_buffer"):
        raise ConfigError(
            f"proton_buffer.mode must be 'rapid_binding' or 'rapid_proton_buffer', got {mode!r}"
        )
    return {
        "species_id": species_id,
        "pK": pk_val,
        "cell_mM": _positive_finite(proton_buffer.get("cell_mM", 50.0), "proton_buffer.cell_mM"),
        "outside_mM": _positive_finite(
            proton_buffer.get("outside_mM", 1.0e-6), "proton_buffer.outside_mM"
        ),
        "k_on_per_mM_s": _positive_finite(
            proton_buffer.get("k_on_per_mM_s", 1.0e8), "proton_buffer.k_on_per_mM_s"
        ),
        "buffer_outside": _bool_flag(
            proton_buffer.get("buffer_outside", False), "proton_buffer.buffer_outside"
        ),
        "mode": mode,
    }


def build_motor_vesicle_definition(
    *,
    preparation: str | None = None,
    law: str = "rotary_step",
    ion: str | None = None,
    ion_valence: int = 1,
    steps_per_turn: int | None = None,
    load_share: float | None = None,
    voltage_share: float | None = None,
    intermediate_energy_kT: float | None = None,
    inhibition_k_mM: float | None = None,
    rate_constant: float = 5.0e-4,
    abundance: float = 1.0,
    rotor_count: int = 100,
    drag_pN_nm_s_per_rad: float = 0.2,
    external_torque_pN_nm: float = 0.0,
    external_source: str | None = "external_load",
    direction: int = 1,
    vm_V: float = -0.12,
    ph_n: float | None = None,
    ph_p: float | None = None,
    c_n_mM: float | None = None,
    c_p_mM: float | None = None,
    temperature_K: float = 310.0,
    standard_concentration_mM: float = 1000.0,
    reservoir_outside: bool = False,
    proton_buffer: bool | Mapping[str, object] = False,
    composite: bool = False,
    operators: Sequence[Mapping[str, object]] = (),
    cell_volume_pL: float = 0.75,
    outside_volume_pL: float = 1.0,
    membrane_area_m2: float = 3.26e-10,
    capacitance_F: float | None = None,
    dt: float = 1.0e-4,
    end_time: float = 8.0e-4,
    observation_times: Sequence[float] | None = None,
    trapezoid_heat: bool = True,
    one_way: bool = True,
    jit: bool = True,
    solver: str = "cells.solver.imex_ars222_face_electromigration@1",
    field_solver: str = "cells.solver.capacitive_reduction_gauged_damped_newton@2",
    population_id: str = "flagellar_motor",
    rotor_id: str = "flagellar_shaft",
) -> dict:
    """Build a complete, runnable, conserved single-vesicle bacterial flagellar motor world.

    Targets `cells.model.resolved_pump_tissue@3` by default, or
    `cells.model.resolved_pump_composite@1` when `composite=True`. Supports both
    `cells.cycle.ion_rotary_step@1` (`law='rotary_step'`) and `cells.cycle.ion_rotary_serial@1`
    (`law='rotary_serial'`), both H+-driven (with optional `proton_buffer` using
    `cells.binding.rapid_binding@1` or `cells.kind.rapid_proton_buffer@1`) and Na+-driven motors,
    scheduled physical rotational sense (`direction` in `{+1, -1}`), external load torque
    (`external_torque_pN_nm`), exact capacitor charge initialization for `vm_V = phi_N - phi_P`,
    and conserved material, charge, energy, `rotor_energy`, and `rotor_turns` ledgers.
    """
    comp_flag = _bool_flag(composite, "composite")
    res_out = _bool_flag(reservoir_outside, "reservoir_outside")
    trap_flag = _bool_flag(trapezoid_heat, "trapezoid_heat")
    jit_flag = _bool_flag(jit, "jit")
    if operators and not comp_flag:
        raise ConfigError(
            "operators require composite=True (cells.model.resolved_pump_composite@1)"
        )

    z = _validate_ion_valence(ion_valence, "ion_valence")
    dir_sign = _validate_direction(direction, "direction")
    tau_ext = _finite(external_torque_pN_nm, "external_torque_pN_nm")
    if external_source is None and tau_ext != 0.0:
        raise ConfigError(
            "external_torque_pN_nm != 0.0 requires external_source to be set (not None)"
        )

    temp = _positive_finite(temperature_K, "temperature_K")
    c0 = _positive_finite(standard_concentration_mM, "standard_concentration_mM")
    vm = _finite(vm_V, "vm_V")
    v_cell = _positive_finite(cell_volume_pL, "cell_volume_pL")
    v_out = _positive_finite(outside_volume_pL, "outside_volume_pL")
    area = _positive_finite(membrane_area_m2, "membrane_area_m2")
    cap = 0.05 * area if capacitance_F is None else _positive_finite(capacitance_F, "capacitance_F")
    step_dt = _positive_finite(dt, "dt")
    t_end = _positive_finite(end_time, "end_time")

    transporters_block = build_motor_transporter(
        population_id=population_id,
        rotor_id=rotor_id,
        host="membrane_0",
        preparation=preparation,
        law=law,
        ion=ion,
        steps_per_turn=steps_per_turn,
        load_share=load_share,
        voltage_share=voltage_share,
        intermediate_energy_kT=intermediate_energy_kT,
        inhibition_k_mM=inhibition_k_mM,
        rate_constant=rate_constant,
        abundance=abundance,
        rotor_count=rotor_count,
        drag_pN_nm_s_per_rad=drag_pN_nm_s_per_rad,
        external_source=external_source,
        n_end="a",
        one_way=one_way,
    )
    resolved_ion = str(transporters_block["populations"][0]["roles"]["ion"])
    resolved_rotor_id = str(transporters_block["rotors"][0]["id"])

    if resolved_ion in ("H", "Na") and z != 1:
        raise ConfigError(
            f"ion={resolved_ion!r} requires ion_valence=1, got ion_valence={z}"
        )

    if resolved_ion == "H":
        if ph_n is not None and c_n_mM is not None:
            raise ConfigError("Pass either ph_n or c_n_mM, not both")
        if ph_p is not None and c_p_mM is not None:
            raise ConfigError("Pass either ph_p or c_p_mM, not both")
        c_n = (
            _positive_finite(c_n_mM, "c_n_mM")
            if c_n_mM is not None
            else _ph_to_mM(7.4 if ph_n is None else ph_n, "ph_n")
        )
        c_p = (
            _positive_finite(c_p_mM, "c_p_mM")
            if c_p_mM is not None
            else _ph_to_mM(6.8 if ph_p is None else ph_p, "ph_p")
        )
    else:
        if ph_n is not None or ph_p is not None:
            raise ConfigError(
                f"ph_n and ph_p apply only to H+-driven motors (ion='H'), "
                f"not ion={resolved_ion!r}; pass c_n_mM and c_p_mM"
            )
        c_n = 10.0 if c_n_mM is None else _positive_finite(c_n_mM, "c_n_mM")
        c_p = 100.0 if c_p_mM is None else _positive_finite(c_p_mM, "c_p_mM")

    buf_cfg = _resolve_proton_buffer_config(proton_buffer, ion_id=resolved_ion)

    species_defs: list[dict[str, object]] = [
        {"id": resolved_ion, "valence": z, "standard_mu_RT": 0.0},
    ]
    valences: dict[str, int] = {resolved_ion: z}
    cell_conc: dict[str, float] = {resolved_ion: c_n}
    out_conc: dict[str, float] = {resolved_ion: c_p}

    stage_reads: list[dict[str, object]] | None = None
    if buf_cfg is not None:
        b_id = str(buf_cfg["species_id"])
        k_mM = _ph_to_mM(buf_cfg["pK"], "proton_buffer.pK")
        b_cell = float(buf_cfg["cell_mM"])
        b_out = float(buf_cfg["outside_mM"])
        k_on = float(buf_cfg["k_on_per_mM_s"])
        buf_out = bool(buf_cfg["buffer_outside"])
        buf_mode = str(buf_cfg["mode"])
        # K_mM = c0 * exp(mu_HB - mu_B - mu_H) with mu_B = mu_H = 0 => mu_HB = ln(K_mM) - ln(c0).
        mu_hb = _finite_fsum((math.log(k_mM), -math.log(c0)), "proton buffer mu_HB")
        buffers_map: dict[str, list[str]] = {"cell_0": [b_id]}
        valences[b_id] = -1
        cell_conc[b_id] = b_cell
        out_conc[b_id] = b_out
        denom_cell = c_n + k_mM
        frac_cell = 1.0 if not math.isfinite(denom_cell) else c_n / denom_cell
        cell_conc["H"] = _finite_fsum(
            (c_n, b_cell * frac_cell), "buffered intracellular H+ concentration"
        )
        if buf_out:
            denom_out = c_p + k_mM
            frac_out = 1.0 if not math.isfinite(denom_out) else c_p / denom_out
            out_conc["H"] = _finite_fsum(
                (c_p, b_out * frac_out), "buffered extracellular H+ concentration"
            )
            buffers_map["bath_0"] = [b_id]
        if buf_mode == "rapid_binding":
            species_defs.append(
                {
                    "id": b_id,
                    "valence": -1,
                    "standard_mu_RT": 0.0,
                    "forms": [
                        {
                            "id": f"H{b_id}",
                            "counts": {"H": 1},
                            "valence": 0,
                            "standard_mu_RT": mu_hb,
                        }
                    ],
                }
            )
            stage_reads = [
                {
                    "read_id": RAPID_BINDING_LAW_ID,
                    "ligand_rows": ["H"],
                    "proton_row": "H",
                    "binders": buffers_map,
                    "k_on_per_mM_s": {b_id: {"H": k_on}},
                }
            ]
        else:
            species_defs.append(
                {
                    "id": b_id,
                    "valence": -1,
                    "standard_mu_RT": 0.0,
                    "protonated_standard_mu_RT": mu_hb,
                }
            )
            stage_reads = [
                {
                    "read_id": PROTON_BUFFER_KIND_ID,
                    "proton_row": "H",
                    "buffers": buffers_map,
                    "k_on_per_mM_s": {b_id: k_on},
                }
            ]

    species_ids = [str(entry["id"]) for entry in species_defs]
    cell_amounts: dict[str, float] = {}
    for sid in species_ids:
        amt = cell_conc[sid] * v_cell
        if not math.isfinite(amt):
            raise ConfigError(f"Initial intracellular amount for {sid!r} is non-finite: {amt!r}")
        cell_amounts[sid] = amt
    out_amounts: dict[str, float] = {}
    for sid in species_ids:
        amt = out_conc[sid] * v_out
        if not math.isfinite(amt):
            raise ConfigError(f"Initial extracellular amount for {sid!r} is non-finite: {amt!r}")
        out_amounts[sid] = amt

    q_cell_C = cap * vm
    if not math.isfinite(q_cell_C):
        raise ConfigError(f"Initial intracellular charge q_cell_C is non-finite: {q_cell_C!r}")
    q_cell_fmol = q_cell_C / CHARGE_PER_FMOL
    if not math.isfinite(q_cell_fmol):
        raise ConfigError(
            f"Initial intracellular charge equivalent is non-finite: {q_cell_fmol!r}"
        )
    cell_fixed_charge = _finite_fsum(
        (q_cell_fmol, *(-valences[sid] * cell_amounts[sid] for sid in species_ids)),
        "cell_fixed_charge",
    )
    if res_out:
        q_out_C = 0.0
        out_fixed_charge = _finite_fsum(
            tuple(-valences[sid] * out_amounts[sid] for sid in species_ids),
            "out_fixed_charge",
        )
        outside_node: dict[str, object] = {
            "id": "bath_0",
            "volume_pL": v_out,
            "initial_amount_fmol": out_amounts,
            "fixed_charge_equivalent_fmol": out_fixed_charge,
            "initial_charge_C": q_out_C,
            "reservoir": True,
            "boundary_potential_V": 0.0,
        }
        closure_block = {
            "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
            "gauge_reference": None,
        }
    else:
        q_out_C = -cap * vm
        if not math.isfinite(q_out_C):
            raise ConfigError(f"Initial extracellular charge q_out_C is non-finite: {q_out_C!r}")
        q_out_fmol = q_out_C / CHARGE_PER_FMOL
        if not math.isfinite(q_out_fmol):
            raise ConfigError(
                f"Initial extracellular charge equivalent is non-finite: {q_out_fmol!r}"
            )
        out_fixed_charge = _finite_fsum(
            (q_out_fmol, *(-valences[sid] * out_amounts[sid] for sid in species_ids)),
            "out_fixed_charge",
        )
        outside_node = {
            "id": "bath_0",
            "volume_pL": v_out,
            "initial_amount_fmol": out_amounts,
            "fixed_charge_equivalent_fmol": out_fixed_charge,
            "initial_charge_C": q_out_C,
            "reservoir": False,
            "boundary_potential_V": 0.0,
        }
        closure_block = {
            "law": "cells.field_closure.resolved_capacitor_components_current_continuity@1",
            "gauge_reference": "bath_0",
        }

    obs_times = [0.0, t_end] if observation_times is None else [
        _nonnegative_finite(t, "observation_times") for t in observation_times
    ]
    model_block: dict[str, object] = {
        "id": (
            "cells.model.resolved_pump_composite@1"
            if comp_flag
            else "cells.model.resolved_pump_tissue@3"
        ),
        "temperature_K": temp,
        "standard_concentration_mM": c0,
        "species": species_defs,
        "cells": [
            {
                "id": "cell_0",
                "volume_pL": v_cell,
                "initial_amount_fmol": cell_amounts,
                "fixed_charge_equivalent_fmol": cell_fixed_charge,
                "initial_charge_C": q_cell_C,
            }
        ],
        "extracellular": [outside_node],
        "membranes": [
            {
                "id": "membrane_0",
                "inside": "cell_0",
                "outside": "bath_0",
                "area_m2": area,
                "capacitance_F": cap,
                "permeability_m_per_s": dict.fromkeys(species_ids, 0.0),
                "law": "cells.route.constant_field@1",
                "pump": None,
                "calcium_pump": None,
            }
        ],
        "junctions": [],
        "faces": [],
        "closure": closure_block,
        "channels": [],
        "transporters": transporters_block,
    }
    if stage_reads is not None:
        model_block["stage_reads"] = stage_reads
    if trap_flag:
        model_block["heat_bookings"] = {
            HOST_KIND_ID: "cells.heat.trapezoid_nonnegative@1",
        }
    if comp_flag:
        model_block["inner_model"] = "cells.model.resolved_pump_tissue@3"
        model_block["operators"] = [copy.deepcopy(dict(op)) for op in operators]

    experiment_block: dict[str, object] = {
        "end_time": t_end,
        "observation_times": obs_times,
        "membrane_controls": [
            {"membrane_id": "membrane_0", "schedule": [{"time": 0.0, "availability": 1.0}]}
        ],
        "junction_controls": [],
        "pump_controls": [],
        "calcium_pump_controls": [],
        "channel_controls": [],
    }
    rotor_control_entry: dict[str, object] = {"rotor_id": resolved_rotor_id}
    if external_source is not None:
        rotor_control_entry["torque"] = [{"time": 0.0, "torque_pN_nm": tau_ext}]
    if dir_sign == -1:
        rotor_control_entry["direction"] = [{"time": 0.0, "direction": -1}]
    if len(rotor_control_entry) > 1:
        experiment_block["rotor_controls"] = [rotor_control_entry]

    step_ratio = t_end / step_dt
    if not (math.isfinite(step_ratio) and step_ratio > 0.0):
        raise ConfigError(
            f"end_time / dt must be positive and finite, got {step_ratio!r} "
            f"(end_time={t_end!r}, dt={step_dt!r})"
        )
    max_steps = max(20, int(math.ceil(step_ratio)) + 8)

    return {
        "schema_version": 1,
        "model": model_block,
        "experiment": experiment_block,
        "execution": {
            "dt": step_dt,
            "capacity": 1,
            "extracellular_capacity": 1,
            "membrane_capacity": 1,
            "edge_capacity": 0,
            "face_capacity": 0,
            "channel_capacity": 0,
            "backend": "cpu",
            "jit": jit_flag,
            "precision": "float64",
            "solver": solver,
            "field_solver": field_solver,
            "max_steps": max_steps,
            "max_trace_bytes": 2**31,
            "material_balance_atol_fmol": dict.fromkeys(species_ids, 1.0e-12),
        },
    }


MACHINE = MachineDeclaration(
    machine_id=DECLARED_ID,
    representation="overdamped_ion_rotary_motor",
    models=(
        "cells.model.resolved_pump_composite@1",
        "cells.model.resolved_pump_tissue@3",
    ),
    host_kind=HOST_KIND_ID,
    host_location="membrane_patch",
    host_ends=MappingProxyType(
        {
            "N": "cytoplasm",
            "P": "periplasm_or_extracellular",
        }
    ),
    bound_pieces=(
        BoundPiece(
            id=ROTARY_STEP_LAW_ID,
            role="primary_rotary_step_law",
            required=True,
            summary=(
                "Reversible monomial ion-coupled overdamped rotary step law coupling one ion "
                "transfer from P to N to one fixed rotor step with exact local detailed balance "
                "(qualified under rotary-load-v3, D463)."
            ),
        ),
        BoundPiece(
            id=ROTARY_SERIAL_LAW_ID,
            role="serial_rotary_motor_law",
            required=False,
            summary=(
                "Two-step serial reversible loaded ion-coupled rotary motor law with intermediate-"
                "state free energy, N-side non-competitive inhibition, state-dependent effective "
                "load/drive shares, and exact local detailed balance (landed D481)."
            ),
        ),
        BoundPiece(
            id=HOST_KIND_ID,
            role="membrane_cycle_host",
            required=True,
            summary=(
                "Membrane cycle kind hosting rotary transporter populations, overdamped rotor "
                "axes, external torque and rotational-sense schedules, one-way records, and "
                "conserved material, charge, energy, rotor_energy, and rotor_turns ledgers."
            ),
        ),
        BoundPiece(
            id=RAPID_BINDING_LAW_ID,
            role="proton_and_ligand_speciation_read",
            required=False,
            summary=(
                "General multi-ligand rapid binding stage read resolving free proton concentration "
                "and speciation free energy on buffered H+-driven motor compartments."
            ),
        ),
        BoundPiece(
            id=PROTON_BUFFER_KIND_ID,
            role="proton_buffer_composition",
            required=False,
            summary=(
                "Rapid monoprotic proton buffer host kind maintaining equilibrium free H+ and "
                "speciation free energy when proton_buffer is enabled on H+-driven motors."
            ),
        ),
    ),
    models_explicitly=(
        "tight_ion_to_step_coupling",
        "electrogenic_h_or_na_driving",
        "overdamped_viscous_drag_and_external_load_torque",
        "exact_local_detailed_balance",
        "zero_parameter_thermodynamic_stall_torque_and_potential",
        "reversible_back_driven_ion_pumping",
        "scheduled_rotational_sense_reversal",
        "conserved_material_charge_energy_and_rotor_ledgers",
    ),
    omits=(
        "rotor_inertia",
        "uncoupled_ion_slip",
        "stochastic_single_stator_stepping",
        "angle_dependent_torque_ripple",
        "load_dependent_stator_recruitment_and_remodeling",
        "chemotaxis_chey_p_switching_kinetics",
        "3d_flagellar_filament_hydrodynamics",
        "subunit_assembly_from_polypeptides",
    ),
    identity=IDENTITY,
    build_transporter=build_motor_transporter,
    build_world_definition=build_motor_vesicle_definition,
    provenance="cited",
    source=Citation(
        "overdamped ion-driven bacterial flagellar rotary motor declaration binding structural "
        "C-ring/stepping symmetry and driving-ion identity to reversible local-detailed-balance "
        "rotary laws on the transporter rotor axis",
        "docs/O2_DECLARED_MACHINES_DESIGN.md; docs/ROTARY_LOAD_DESIGN.md §3; "
        "docs/COUPLED_ROTARY_LOAD_DESIGN.md §3; docs/SCHEDULED_ROTOR_CONTROLS_DESIGN.md §3",
        "stoichiometry_only: only structural C-ring symmetry or single-stator stepping symmetry "
        "(steps_per_turn) and driving-ion identity (H+ or Na+) are taken from cited structural "
        "and biophysical studies; all kinetic shares, intermediate energies, inhibition constants, "
        "viscous drags, and rate capacities are declared user/model parameters",
        (
            "aggregate population-mean overdamped rotary dynamics without rotor inertia, thermal "
            "angle noise, or discrete stochastic single-stator jumps",
            "effective tight 1-ion-per-step coupling with declared steps_per_turn symmetry gear; "
            "real multi-stator motors engage multiple stator units in parallel (scaling effective "
            "ions per revolution with active stator occupancy) and may exhibit ion slip",
            "omits angle-dependent torque ripple, load-dependent stator recruitment/remodeling, "
            "CheY-P chemotaxis switching kinetics, and 3D flagellar filament hydrodynamics",
        ),
        (
            CitedWork(
                (
                    "Johnson S",
                    "Deme JC",
                    "Furlong EJ",
                    "Caesar JJE",
                    "Chevance FFV",
                    "Hughes KT",
                    "Lea SM",
                ),
                2024,
                "Structural basis of directional switching by the bacterial flagellum (PDB:8UOX)",
                doi="10.1038/s41564-024-01630-z",
            ),
            CitedWork(
                (
                    "Johnson S",
                    "Furlong EJ",
                    "Deme JC",
                    "Nord AL",
                    "Caesar JJE",
                    "Chevance FFV",
                    "Berry RM",
                    "Hughes KT",
                    "Lea SM",
                ),
                2021,
                "Molecular structure of the intact bacterial flagellar basal body (PDB:7NVG)",
                doi="10.1038/s41564-021-00895-y",
            ),
            CitedWork(
                (
                    "Deme JC",
                    "Johnson S",
                    "Vickery O",
                    "Aron A",
                    "Monkhouse H",
                    "Griffiths T",
                    "Hennell James R",
                    "Berks BC",
                    "Coulton JW",
                    "Stansfeld PJ",
                    "Lea SM",
                ),
                2020,
                "Structures of the stator complex that drives rotation of the bacterial flagellum "
                "(Bacillus subtilis PDB:6YSL)",
                doi="10.1038/s41564-020-0788-8",
            ),
            CitedWork(
                (
                    "Santiveri M",
                    "Roa-Eguiara A",
                    "Kuhne C",
                    "Wadhwa N",
                    "Hu H",
                    "Berg HC",
                    "Erhardt M",
                    "Taylor NMI",
                ),
                2020,
                "Structure and Function of Stator Units of the Bacterial Flagellar Motor "
                "(PDB:6YKM)",
                doi="10.1016/j.cell.2020.08.016",
            ),
            CitedWork(
                (
                    "Drobnic T",
                    "Cohen EJ",
                    "Calcraft T",
                    "Alzheimer M",
                    "Froschauer K",
                    "Svensson S",
                    "Hoffmann WH",
                    "Singh N",
                    "Garg SG",
                    "Henderson LD",
                    "Umrekar TR",
                    "Nans A",
                    "Ribardo D",
                    "Pedaci F",
                    "Nord AL",
                    "Hochberg GKA",
                    "Hendrixson DR",
                    "Sharma CM",
                    "Rosenthal PB",
                    "Beeby M",
                ),
                2025,
                "In situ structure of a bacterial flagellar motor at subnanometre resolution "
                "reveals adaptations for increased torque",
                doi="10.1038/s41564-025-02012-9",
            ),
            CitedWork(
                (
                    "Nishikino T",
                    "Takekawa N",
                    "Kishikawa J",
                    "Hirose M",
                    "Kojima S",
                    "Homma M",
                    "Kato T",
                    "Imada K",
                ),
                2025,
                "Structural insight into sodium ion pathway in the bacterial flagellar stator "
                "from marine Vibrio (PDB:8ZYV)",
                doi="10.1073/pnas.2415713122",
            ),
            CitedWork(
                (
                    "Carroll BL",
                    "Nishikino T",
                    "Guo W",
                    "Zhu S",
                    "Kojima S",
                    "Homma M",
                    "Liu J",
                ),
                2020,
                "The flagellar motor of Vibrio alginolyticus undergoes major structural "
                "remodeling during rotational switching",
                doi="10.7554/eLife.61446",
            ),
            CitedWork(
                (
                    "Sowa Y",
                    "Rowe AD",
                    "Leake MC",
                    "Yakushi T",
                    "Homma M",
                    "Ishijima A",
                    "Berry RM",
                ),
                2005,
                "Direct observation of steps in rotation of the bacterial flagellar motor",
                doi="10.1038/nature04003",
            ),
            CitedWork(
                ("Seifert U",),
                2012,
                "Stochastic thermodynamics, fluctuation theorems and molecular machines",
                doi="10.1088/0034-4885/75/12/126001",
            ),
        ),
    ),
    test="tests/unit/test_bacterial_flagellar_motor_machine.py",
)
