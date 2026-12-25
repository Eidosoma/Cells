"""cells.machine.quinol_oxidase@1: third declared runnable molecular machine
(docs/O2_DECLARED_MACHINES_DESIGN.md; docs/STOICHIOMETRIC_BIOENERGETIC_CYCLES_DESIGN.md §2.3).

Inert machine module loaded deterministically via `model_table.MACHINE_HOMES`: importing this
module registers nothing on `machines.BUILTIN` until `cells.registry.machines.active()` loads it.

This machine binds registered Cells engine pieces (`cells.cycle.quinol_oxygen_proton_cycle@1`,
`cells.kind.transporter@1`, `cells.binding.rapid_binding@1`, `cells.kind.rapid_proton_buffer@1`) on
`cells.model.resolved_pump_tissue@3` and `cells.model.resolved_pump_composite@1` with zero traced
JAX kernel edits and zero O2 infrastructure edits. All four bound pieces are actively runnable
through this machine's builders.

All four attached biological reference preparations carry `parameter_status="stoichiometry_only"`:
only the structural/experimental integer `(n_QH2, n_O2, n_H)` coupling stoichiometry (8 H+/O2 for
proton-pumping cytochrome bo3, 4 H+/O2 for non-pumping Q-loop cytochrome bd, and 0 H+/O2 for
electroneutral alternative oxidase) is taken from the cited literature, while kinetic prefactors
(`k_O2_M`, `rate_constant`, `abundance`) remain explicit model/user parameters and all standard
chemical potentials come from `cells.registry.species_registry` (`cells.potential_set.beard2005@1`
ubiquinol/O2 potentials by default, overridable via `potentials` for menaquinol oxidases).
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType

from cells.definitions.specs import ConfigError
from cells.laws.electrochemistry import CHARGE_PER_FMOL, F, R
from cells.registry import species_registry
from cells.registry.kind_registry import qualified
from cells.registry.laws import Citation, CitedWork
from cells.registry.machines import (
    BiologicalIdentity,
    BiologicalPreparation,
    BoundPiece,
    MachineDeclaration,
)

MACHINE_ID = "cells.machine.quinol_oxidase@1"
DECLARED_ID = qualified(MACHINE_ID)

QUINOL_OXIDASE_LAW_ID = "cells.cycle.quinol_oxygen_proton_cycle@1"
HOST_KIND_ID = "cells.kind.transporter@1"
RAPID_BINDING_LAW_ID = "cells.binding.rapid_binding@1"
PROTON_BUFFER_KIND_ID = "cells.kind.rapid_proton_buffer@1"
DEFAULT_POTENTIAL_SET = "cells.potential_set.beard2005@1"

DEFAULT_N_PH = 7.4
DEFAULT_P_PH = 7.0
DEFAULT_QH2_MM = 1.4
DEFAULT_Q_MM = 0.6
DEFAULT_O2_MM = 0.2
DEFAULT_K_O2_M = 2.0e-5  # 20 uM = 0.02 mM in M (law unit: M)

_LN10 = math.log(10.0)
_PH_REFERENCE_MM = 1000.0  # 1 M = 1000 mM
_N_H_MIN = 0
_N_H_MAX = 12
_CORE_SPECIES = ("QH2", "O2", "Q", "H")

PREPARATIONS: tuple[BiologicalPreparation, ...] = (
    BiologicalPreparation(
        preparation_id="ecoli_cytochrome_bo3",
        organism="Escherichia coli",
        taxon_id=562,
        compartment="inner_membrane",
        c_ring_subunits=None,
        stoichiometry=MappingProxyType({"n_QH2": 2, "n_O2": 1, "n_H": 8}),
        parameter_status="stoichiometry_only",
        citation=(
            "Puustinen A, Finel M, Haltia T, Gennis RB, Wikstrom M (1991) Biochemistry "
            "30(16):3936-3942; structure PDB:7N9Z Li J et al. (2021) PNAS 118(34):e2106750118"
        ),
        doi="10.1021/bi00230a019",
        notes=(
            "Four-subunit proton-pumping heme-copper ubiquinol oxidase (CyoA/CyoB/CyoC/CyoD; "
            "low-spin heme b and high-spin heme o3-CuB binuclear center; cryo-EM in MSP nanodisc "
            "PDB:7N9Z, doi:10.1073/pnas.2106750118). Tight-coupling stoichiometry of 2 H+/e- = "
            "8 H+/O2 (4 vectorial chemical charges separated plus 4 pumped protons per O2, q=+8) "
            "from Puustinen et al. (1991, doi:10.1021/bi00230a019). stoichiometry_only: kinetic "
            "parameters (k_O2_M, rate_constant, abundance) are explicit user/model inputs, and "
            "standard chemical potentials come from species_registry (BEARD_2005 ubiquinol/O2 "
            "potentials by default)."
        ),
    ),
    BiologicalPreparation(
        preparation_id="ecoli_cytochrome_bd1",
        organism="Escherichia coli",
        taxon_id=562,
        compartment="inner_membrane",
        c_ring_subunits=None,
        stoichiometry=MappingProxyType({"n_QH2": 2, "n_O2": 1, "n_H": 4}),
        parameter_status="stoichiometry_only",
        citation=(
            "Puustinen A, Finel M, Haltia T, Gennis RB, Wikstrom M (1991) Biochemistry "
            "30(16):3936-3942; structure PDB:6RKO Safarian S et al. (2019) Science "
            "366(6461):100-104"
        ),
        doi="10.1021/bi00230a019",
        notes=(
            "Four-subunit electrogenic non-pumping cytochrome bd-I ubiquinol oxidase "
            "(CydA/CydB/CydX/CydH; hemes b558, b595, and d; cryo-EM PDB:6RKO, "
            "doi:10.1126/science.aay0967). Generates PMF purely by vectorial Q-loop charge "
            "separation at 1 H+/e- = 4 H+/O2 (q=+4) without active proton pumping (Puustinen "
            "et al. 1991, doi:10.1021/bi00230a019). stoichiometry_only: kinetic parameters "
            "(k_O2_M, rate_constant, abundance) are explicit user/model inputs."
        ),
    ),
    BiologicalPreparation(
        preparation_id="mtb_cytochrome_bd",
        organism="Mycobacterium tuberculosis",
        taxon_id=1773,
        compartment="plasma_membrane",
        c_ring_subunits=None,
        stoichiometry=MappingProxyType({"n_QH2": 2, "n_O2": 1, "n_H": 4}),
        parameter_status="stoichiometry_only",
        citation=(
            "Safarian S, Opel-Reading HK, Wu D, Mehdipour AR, Hards K, Harold LK, Radloff M, "
            "Stewart I, Welsch S, Hummer G, Cook GM, Krause KL, Michel H (2021) Nat Commun "
            "12:5236 (structure PDB:7NKZ)"
        ),
        doi="10.1038/s41467-021-25537-z",
        notes=(
            "Actinobacterial cytochrome bd-type menaquinol oxidase (CydA/CydB; hemes b558, b595, "
            "and d; cryo-EM PDB:7NKZ, doi:10.1038/s41467-021-25537-z, resolving the "
            "actinobacterial Q-loop disulfide and MK-9 binding site near heme b595) using "
            "non-pumping electrogenic Q-loop stoichiometry of 1 H+/e- = 4 H+/O2 (q=+4). "
            "Important thermodynamic caveat: default cells.potential_set.beard2005@1 potentials "
            "represent ubiquinol/ubiquinone rather than menaquinol/menaquinone; pass explicit "
            "`potentials` to override QH2/Q for menaquinol thermodynamics. stoichiometry_only: "
            "kinetic parameters remain explicit user/model inputs."
        ),
    ),
    BiologicalPreparation(
        preparation_id="tbrucei_alternative_oxidase",
        organism="Trypanosoma brucei",
        taxon_id=5691,
        compartment="mitochondrial_inner_membrane",
        c_ring_subunits=None,
        stoichiometry=MappingProxyType({"n_QH2": 2, "n_O2": 1}),
        parameter_status="stoichiometry_only",
        citation=(
            "Shiba T, Kido Y, Sakamoto K, Inaoka DK, Tsuge C, Tatsumi R, Takahashi G, Balogun EO, "
            "Nara T, Aoki T, Honma T, Tanaka A, Inoue M, Matsuoka S, Saimoto H, Moore AL, "
            "Harada S, Kita K (2013) PNAS 110(12):4580-4585 (structure PDB:3VV9)"
        ),
        doi="10.1073/pnas.1218386110",
        notes=(
            "Cyanide-insensitive non-electrogenic alternative oxidase (AOX; monotopic homodimer "
            "hosting a non-heme diiron carboxylate active site in a four-helix bundle; crystal "
            "structure PDB:3VV9, doi:10.1073/pnas.1218386110). Couples 2 QH2 + O2 -> 2 Q (+ 2 H2O) "
            "with n_H = 0 translocated protons (q = 0; `n_H` is omitted from the strictly positive "
            "stoichiometry mapping and resolved as 0 by `_preparation_n_H`), dissipating the "
            "redox free energy as heat without generating PMF. stoichiometry_only: kinetic "
            "parameters remain explicit user/model inputs."
        ),
    ),
)
_PREPARATIONS_BY_ID = MappingProxyType({p.preparation_id: p for p in PREPARATIONS})

IDENTITY = BiologicalIdentity(
    canonical_name=(
        "Quinol:O2 respiratory terminal oxidase "
        "(cytochrome bo3 / cytochrome bd / alternative oxidase)"
    ),
    complex_class="quinol_oxygen_terminal_oxidase",
    ec_number="7.1.1.3 / 7.1.1.7 / 1.10.3.11",
    go_complex_id="GO:0098803 (respiratory chain complex; GO:0009319 for cytochrome bo3)",
    subunit_architecture=MappingProxyType(
        {
            "heme_copper_bo3_oxidase": (
                "Four-subunit proton-pumping heme-copper ubiquinol oxidase "
                "(CyoA/CyoB/CyoC/CyoD in Escherichia coli [PDB:7N9Z], carrying low-spin heme b, "
                "high-spin heme o3-CuB binuclear center, and proton-conducting D- and K-channels; "
                "2 H+/e- = 8 H+/O2)"
            ),
            "cytochrome_bd_oxidase": (
                "Non-pumping electrogenic cytochrome bd-type quinol oxidase with vectorial Q-loop "
                "charge separation (CydA/CydB/CydX/CydH in Escherichia coli [PDB:6RKO] and "
                "CydA/CydB in Mycobacterium tuberculosis [PDB:7NKZ], carrying hemes b558, b595, "
                "and d; 1 H+/e- = 4 H+/O2)"
            ),
            "alternative_oxidase": (
                "Monotopic homodimeric non-heme diiron carboxylate quinol oxidase "
                "(Trypanosoma brucei AOX [PDB:3VV9], four-helix bundle diiron active site; "
                "non-electrogenic 0 H+/e- = 0 H+/O2)"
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
    except (OverflowError, ValueError) as exc:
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
            f"Unknown quinol oxidase preparation {preparation_id!r}; available: {available}"
        )
    return _PREPARATIONS_BY_ID[preparation_id]


def _preparation_n_H(prep: BiologicalPreparation) -> int:
    """Return integer protons translocated N -> P per O2 (`0` when `"n_H"` is omitted, as AOX)."""
    return int(prep.stoichiometry.get("n_H", 0))


def default_standard_potentials(
    *,
    temperature_K: float = 310.0,
    standard_concentration_mM: float = 1000.0,
    potential_set: str = DEFAULT_POTENTIAL_SET,
) -> dict[str, float]:
    """Frame-B standard chemical potentials (mu^0 / RT) for QH2, O2, Q, and H from
    `cells.registry.species_registry` at `temperature_K` and `standard_concentration_mM`.

    Water is implicit at unit activity (`mu = 0`), matching `species_registry.BEARD_2005` and
    `cells.cycle.quinol_oxygen_proton_cycle@1`. Note that `BEARD_2005` represents ubiquinol /
    ubiquinone; callers modeling menaquinol oxidases (such as `mtb_cytochrome_bd`) may pass an
    explicit `potentials` override.
    """
    temp = _positive_finite(temperature_K, "temperature_K")
    c0 = _positive_finite(standard_concentration_mM, "standard_concentration_mM")
    if potential_set not in species_registry.POTENTIAL_SETS:
        available = ", ".join(sorted(species_registry.POTENTIAL_SETS))
        raise ConfigError(f"Unknown potential set {potential_set!r}; available: {available}")
    values = species_registry.potential_set_values(
        potential_set, temperature_K=temp, standard_concentration_mM=c0
    )
    return {key: float(values[key]) for key in _CORE_SPECIES}


def _resolve_potentials(
    potentials: Mapping[str, float] | None,
    *,
    temperature_K: float,
    standard_concentration_mM: float,
) -> dict[str, float]:
    if potentials is None:
        return default_standard_potentials(
            temperature_K=temperature_K,
            standard_concentration_mM=standard_concentration_mM,
        )
    if not isinstance(potentials, Mapping):
        raise ConfigError(f"potentials must be a mapping, got {potentials!r}")
    missing = [key for key in _CORE_SPECIES if key not in potentials]
    if missing:
        raise ConfigError(f"potentials missing required species: {', '.join(missing)}")
    return {key: _finite(potentials[key], f"potentials[{key!r}]") for key in _CORE_SPECIES}


def _resolve_proton_concentrations(
    *,
    ph_n: float | None,
    ph_p: float | None,
    h_n_mM: float | None,
    h_p_mM: float | None,
) -> tuple[float, float]:
    if ph_n is not None and h_n_mM is not None:
        raise ConfigError("Pass either ph_n or h_n_mM, not both")
    if ph_p is not None and h_p_mM is not None:
        raise ConfigError("Pass either ph_p or h_p_mM, not both")
    h_n = (
        _positive_finite(h_n_mM, "h_n_mM")
        if h_n_mM is not None
        else _ph_to_mM(DEFAULT_N_PH if ph_n is None else ph_n, "ph_n")
    )
    h_p = (
        _positive_finite(h_p_mM, "h_p_mM")
        if h_p_mM is not None
        else _ph_to_mM(DEFAULT_P_PH if ph_p is None else ph_p, "ph_p")
    )
    return h_n, h_p


def _redox_affinity_at_zero_pmf(
    *,
    qh2_mM: float,
    q_mM: float,
    o2_mM: float,
    temperature_K: float,
    standard_concentration_mM: float,
    potentials: Mapping[str, float] | None,
) -> tuple[float, float]:
    """Compute dimensionless redox affinity X_redox (excluding proton-gradient and voltage terms)
    for Frame-B quinol:O2 reduction using signed sums of logarithms:

        X_redox = (2 mu_Q^0 - 2 mu_QH2^0 - mu_O2^0) / (R T) + ln(c_0) + 2 ln([Q]_N)
                  - 2 ln([QH2]_N) - ln([O2]_N),

    where each species' dimensionless standard potential `mu_s^0 / (R T)` (`standard_mu_RT`) is
    evaluated at `standard_concentration_mM = c_0`. Because
    `2 QH2(N) + O2(N) + n_H H+(N) <-> 2 Q(N) + n_H H+(P) (+ 2 H2O)` has zero scalar net
    protons, X_redox is independent of individual compartment pH and exact under `1 M <-> 1 mM`
    standard-state shifts.
    """
    temp = _positive_finite(temperature_K, "temperature_K")
    c0 = _positive_finite(standard_concentration_mM, "standard_concentration_mM")
    qh2 = _positive_finite(qh2_mM, "qh2_mM")
    q_conc = _positive_finite(q_mM, "q_mM")
    o2 = _positive_finite(o2_mM, "o2_mM")
    mu = _resolve_potentials(potentials, temperature_K=temp, standard_concentration_mM=c0)
    log_q = math.log(q_conc)
    log_qh2 = math.log(qh2)
    x_redox = _finite_fsum(
        (
            mu["Q"],
            -mu["QH2"],
            mu["Q"],
            -mu["QH2"],
            -mu["O2"],
            math.log(c0),
            log_q,
            -log_qh2,
            log_q,
            -log_qh2,
            -math.log(o2),
        ),
        "redox affinity",
    )
    return x_redox, temp


def thermodynamic_stall_potential_V(
    *,
    n_H: int,
    qh2_mM: float = DEFAULT_QH2_MM,
    q_mM: float = DEFAULT_Q_MM,
    o2_mM: float = DEFAULT_O2_MM,
    ph_n: float | None = None,
    ph_p: float | None = None,
    h_n_mM: float | None = None,
    h_p_mM: float | None = None,
    temperature_K: float = 310.0,
    standard_concentration_mM: float = 1000.0,
    potentials: Mapping[str, float] | None = None,
) -> float:
    """Exact zero-flux membrane potential V_m = phi_N - phi_P (V) where X = Delta G / RT = 0.

    Matches `cells.cycle.quinol_oxygen_proton_cycle@1` (`q = +n_H`, `psi = F * V_m / (R * T)`)
    with zero free kinetic parameters:

        X = X_redox + n_H * (ln([H+]_P) - ln([H+]_N)) - n_H * psi = 0
        ==> V_stall = (R * T / (n_H * F)) * (X_redox + n_H * ln([H+]_P) - n_H * ln([H+]_N)).

    Defaults `ph_n=DEFAULT_N_PH` (7.4) and `ph_p=DEFAULT_P_PH` (7.0), matching
    `build_quinol_oxidase_vesicle_definition`. Fails closed with `ConfigError` (a `ValueError`
    subclass) when `n_H == 0` because electroneutral alternative oxidase (`q = 0`) has no finite
    membrane-potential stall point (use `thermodynamic_stall_quinone_ratio` instead). Evaluates
    signed sums of logarithms without intermediate concentration ratios or products.
    """
    nh = _exact_int(n_H, "n_H", low=_N_H_MIN, high=_N_H_MAX)
    if nh == 0:
        raise ConfigError(
            "thermodynamic_stall_potential_V is undefined for electroneutral n_H=0 "
            "(alternative oxidase has q=0 and no membrane-potential stall point; "
            "use thermodynamic_stall_quinone_ratio)"
        )
    h_n, h_p = _resolve_proton_concentrations(
        ph_n=ph_n, ph_p=ph_p, h_n_mM=h_n_mM, h_p_mM=h_p_mM
    )
    x_redox, temp = _redox_affinity_at_zero_pmf(
        qh2_mM=qh2_mM,
        q_mM=q_mM,
        o2_mM=o2_mM,
        temperature_K=temperature_K,
        standard_concentration_mM=standard_concentration_mM,
        potentials=potentials,
    )
    rt = R * temp
    if not (math.isfinite(rt) and rt > 0.0):
        raise ConfigError(f"R * temperature_K is non-finite or non-positive: {rt!r}")
    log_hp = math.log(h_p)
    log_hn = math.log(h_n)
    x_chem = _finite_fsum(
        (x_redox, *(val for _ in range(nh) for val in (log_hp, -log_hn))),
        "chemical affinity",
    )
    v_stall = (rt / (nh * F)) * x_chem
    if not math.isfinite(v_stall):
        raise ConfigError(f"Computed stall potential is non-finite: {v_stall!r}")
    return 0.0 if v_stall == 0.0 else v_stall


def thermodynamic_stall_delta_ph(
    *,
    n_H: int,
    qh2_mM: float = DEFAULT_QH2_MM,
    q_mM: float = DEFAULT_Q_MM,
    o2_mM: float = DEFAULT_O2_MM,
    vm_V: float = 0.0,
    temperature_K: float = 310.0,
    standard_concentration_mM: float = 1000.0,
    potentials: Mapping[str, float] | None = None,
) -> float:
    """Exact zero-flux Delta pH = pH_N - pH_P = log10([H+]_P / [H+]_N) at `vm_V` where X = 0.

    Matches `cells.cycle.quinol_oxygen_proton_cycle@1` (`q = +n_H`, zero net scalar protons) with
    zero free kinetic parameters:

        X = X_redox + n_H * ln(10) * Delta_pH - n_H * psi = 0
        ==> Delta_pH_stall = (n_H * psi - X_redox) / (n_H * ln(10)).

    Setting `ph_p = DEFAULT_N_PH - thermodynamic_stall_delta_ph(...)` alongside default
    `ph_n = DEFAULT_N_PH` (7.4) in `build_quinol_oxidase_vesicle_definition` gives exact zero flux
    (`X = 0`, `J = 0`). Fails closed with `ConfigError` (a `ValueError` subclass) when `n_H == 0`
    because electroneutral alternative oxidase translocates zero protons.
    """
    nh = _exact_int(n_H, "n_H", low=_N_H_MIN, high=_N_H_MAX)
    if nh == 0:
        raise ConfigError(
            "thermodynamic_stall_delta_ph is undefined for electroneutral n_H=0 "
            "(alternative oxidase translocates zero protons; "
            "use thermodynamic_stall_quinone_ratio)"
        )
    vm = _finite(vm_V, "vm_V")
    x_redox, temp = _redox_affinity_at_zero_pmf(
        qh2_mM=qh2_mM,
        q_mM=q_mM,
        o2_mM=o2_mM,
        temperature_K=temperature_K,
        standard_concentration_mM=standard_concentration_mM,
        potentials=potentials,
    )
    rt = R * temp
    if not (math.isfinite(rt) and rt > 0.0):
        raise ConfigError(f"R * temperature_K is non-finite or non-positive: {rt!r}")
    psi = 0.0 if vm == 0.0 else (F / rt) * vm
    if not math.isfinite(psi):
        raise ConfigError(f"Computed dimensionless voltage is non-finite: {psi!r}")
    nh_psi = nh * psi
    if not math.isfinite(nh_psi):
        raise ConfigError(f"Computed electrical affinity n_H * psi is non-finite: {nh_psi!r}")
    dph = _finite_fsum((nh_psi, -x_redox), "stall delta-pH numerator") / (nh * _LN10)
    if not math.isfinite(dph):
        raise ConfigError(f"Computed stall delta-pH is non-finite: {dph!r}")
    return 0.0 if dph == 0.0 else dph


def thermodynamic_stall_quinone_ratio(
    *,
    n_H: int,
    o2_mM: float = DEFAULT_O2_MM,
    vm_V: float = 0.0,
    ph_n: float | None = None,
    ph_p: float | None = None,
    h_n_mM: float | None = None,
    h_p_mM: float | None = None,
    temperature_K: float = 310.0,
    standard_concentration_mM: float = 1000.0,
    potentials: Mapping[str, float] | None = None,
) -> float:
    """Exact zero-flux quinone/quinol ratio `[Q]_N / [QH2]_N` at thermodynamic equilibrium `X = 0`.

    Valid for ALL integer `n_H` in `[0, 12]`, including electroneutral `n_H = 0` alternative
    oxidase (where the result is strictly independent of `vm_V`, `ph_n`, and `ph_p`):

        ln([Q]_N / [QH2]_N)_stall = 0.5 * (
            (2 mu_QH2^0 - 2 mu_Q^0 + mu_O2^0) / (R T) - ln(c_0) + ln([O2]_N)
            + n_H * (ln([H+]_N) - ln([H+]_P)) + n_H * psi
        ),

    with dimensionless standard potentials `mu_s^0 / (R T)` (`standard_mu_RT`) at `c_0`.

    Defaults `ph_n=DEFAULT_N_PH` (7.4) and `ph_p=DEFAULT_P_PH` (7.0), matching
    `build_quinol_oxidase_vesicle_definition`. Evaluates signed sums of logarithms via
    `_finite_fsum` and fails closed with `ConfigError` if inputs are invalid or if the resulting
    exponential overflows or underflows positive float64 range.
    """
    nh = _exact_int(n_H, "n_H", low=_N_H_MIN, high=_N_H_MAX)
    vm = _finite(vm_V, "vm_V")
    temp = _positive_finite(temperature_K, "temperature_K")
    c0 = _positive_finite(standard_concentration_mM, "standard_concentration_mM")
    o2 = _positive_finite(o2_mM, "o2_mM")
    h_n, h_p = _resolve_proton_concentrations(
        ph_n=ph_n, ph_p=ph_p, h_n_mM=h_n_mM, h_p_mM=h_p_mM
    )
    mu = _resolve_potentials(potentials, temperature_K=temp, standard_concentration_mM=c0)

    base_terms: tuple[float, ...] = (
        mu["QH2"],
        -mu["Q"],
        mu["QH2"],
        -mu["Q"],
        mu["O2"],
        -math.log(c0),
        math.log(o2),
    )
    if nh > 0:
        rt = R * temp
        if not (math.isfinite(rt) and rt > 0.0):
            raise ConfigError(f"R * temperature_K is non-finite or non-positive: {rt!r}")
        psi = 0.0 if vm == 0.0 else (F / rt) * vm
        if not math.isfinite(psi):
            raise ConfigError(f"Computed dimensionless voltage is non-finite: {psi!r}")
        nh_psi = nh * psi
        if not math.isfinite(nh_psi):
            raise ConfigError(f"Computed electrical affinity n_H * psi is non-finite: {nh_psi!r}")
        log_hn = math.log(h_n)
        log_hp = math.log(h_p)
        terms = (
            *base_terms,
            *(val for _ in range(nh) for val in (log_hn, -log_hp)),
            nh_psi,
        )
    else:
        terms = base_terms

    log_ratio = 0.5 * _finite_fsum(terms, "stall log quinone ratio")
    if not math.isfinite(log_ratio):
        raise ConfigError(f"Computed stall log quinone ratio is non-finite: {log_ratio!r}")
    try:
        ratio = math.exp(log_ratio)
    except OverflowError as exc:
        raise ConfigError(
            f"Computed stall quinone ratio exp({log_ratio!r}) overflowed float64 range"
        ) from exc
    if not (math.isfinite(ratio) and ratio > 0.0):
        raise ConfigError(
            f"Computed stall quinone ratio exp({log_ratio!r})={ratio!r} is outside positive "
            "float64 range"
        )
    return ratio


def build_quinol_oxidase_transporter(
    *,
    population_id: str = "quinol_oxidase",
    host: str = "membrane_0",
    preparation: str | None = None,
    n_H: int | None = None,
    k_O2_M: float = DEFAULT_K_O2_M,
    rate_constant: float = 5.0e-4,
    abundance: float = 1.0,
    n_end: str = "a",
    roles: Mapping[str, str] | None = None,
    held_rows: Sequence[Sequence[str]] = (),
    one_way: bool = True,
) -> dict:
    """Build a validated `cells.kind.transporter@1` population entry for a quinol:O2 oxidase.

    Binds `cells.cycle.quinol_oxygen_proton_cycle@1` across all four cited `stoichiometry_only`
    preparations (`ecoli_cytochrome_bo3` `n_H=8`, `ecoli_cytochrome_bd1` `n_H=4`,
    `mtb_cytochrome_bd` `n_H=4`, `tbrucei_alternative_oxidase` `n_H=0`) or an explicit custom
    integer `n_H` in `[0, 12]`. Fails closed on unknown preparations, conflicting `(preparation,
    n_H)`, booleans, non-integers, out-of-range `n_H`, non-positive or overflowed kinetic
    parameters, invalid `roles` or `held_rows`, or invalid `n_end`.
    """
    pop_id = _nonempty_name(population_id, "population_id")
    host_id = _nonempty_name(host, "host")
    if n_end not in ("a", "b"):
        raise ConfigError(f"n_end must be 'a' or 'b', got {n_end!r}")
    one_way_flag = _bool_flag(one_way, "one_way")
    k_o2 = _positive_finite(k_O2_M, "k_O2_M")
    k_rate = _positive_finite(rate_constant, "rate_constant")
    abund = _positive_finite(abundance, "abundance")

    if preparation is not None:
        prep = get_preparation(preparation)
        prep_nh = _preparation_n_H(prep)
        if n_H is not None:
            given_nh = _exact_int(n_H, "n_H", low=_N_H_MIN, high=_N_H_MAX)
            if given_nh != prep_nh:
                raise ConfigError(
                    f"Conflicting preparation {preparation!r} (n_H={prep_nh}) and n_H={given_nh}"
                )
        nh = prep_nh
    else:
        nh = 8 if n_H is None else _exact_int(n_H, "n_H", low=_N_H_MIN, high=_N_H_MAX)

    default_roles = {"QH2": "QH2", "O2": "O2", "Q": "Q", "H": "H"}
    if roles is None:
        resolved_roles = dict(default_roles)
    else:
        if not isinstance(roles, Mapping):
            raise ConfigError(f"roles must be a mapping, got {roles!r}")
        unknown = sorted(set(roles) - set(default_roles))
        if unknown:
            raise ConfigError(
                f"Unknown role key(s) for {QUINOL_OXIDASE_LAW_ID}: {', '.join(unknown)}"
            )
        resolved_roles = {
            **default_roles,
            **{k: _nonempty_name(v, f"roles[{k!r}]") for k, v in roles.items()},
        }

    if isinstance(held_rows, (str, bytes)) or not isinstance(held_rows, Sequence):
        raise ConfigError(f"held_rows must be a sequence of (role, end) pairs, got {held_rows!r}")
    resolved_held_rows: list[list[str]] = []
    seen_held: set[tuple[str, str]] = set()
    for item in held_rows:
        if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != 2:
            raise ConfigError(f"Each held_rows entry must be a (role, end) pair, got {item!r}")
        role_k, end_k = item[0], item[1]
        if role_k not in default_roles:
            raise ConfigError(
                f"Unknown held_rows role {role_k!r}; expected one of {', '.join(default_roles)}"
            )
        if end_k not in ("N", "P"):
            raise ConfigError(f"held_rows end must be 'N' or 'P', got {end_k!r}")
        pair = (str(role_k), str(end_k))
        if pair in seen_held:
            raise ConfigError(f"Duplicate held_rows entry {pair!r}")
        seen_held.add(pair)
        resolved_held_rows.append([pair[0], pair[1]])

    capacity_fmol_s = k_rate * abund
    if not (math.isfinite(capacity_fmol_s) and capacity_fmol_s > 0.0):
        raise ConfigError(
            "rate_constant * abundance must be positive and finite, "
            f"got {capacity_fmol_s!r} (rate_constant={k_rate!r}, abundance={abund!r})"
        )

    return {
        "id": pop_id,
        "host": host_id,
        "law": QUINOL_OXIDASE_LAW_ID,
        "orientation": {"N": n_end},
        "capacity_fmol_s": capacity_fmol_s,
        "roles": resolved_roles,
        "parameters": {
            "n_H": nh,
            "k_O2": k_o2,
        },
        "held_rows": resolved_held_rows,
        "one_way": one_way_flag,
    }


def _resolve_proton_buffer_config(
    proton_buffer: bool | Mapping[str, object],
    *,
    n_H: int,
) -> dict[str, object] | None:
    if isinstance(proton_buffer, bool):
        if not proton_buffer:
            return None
        return {
            "species_id": "B",
            "pK": 7.2,
            "cell_mM": 50.0,
            "outside_mM": 1.0e-6,
            "k_on_per_mM_s": 1.0e7,
            "buffer_outside": False,
            "mode": "rapid_binding",
        }
    if not isinstance(proton_buffer, Mapping):
        raise ConfigError(f"proton_buffer must be a bool or mapping, got {proton_buffer!r}")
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
    if species_id in _CORE_SPECIES:
        raise ConfigError(
            f"proton_buffer.species_id must not collide with core species: {species_id!r}"
        )
    pk_val = _finite(proton_buffer.get("pK", 7.2), "proton_buffer.pK")
    _ph_to_mM(pk_val, "proton_buffer.pK")
    mode = proton_buffer.get("mode", "rapid_binding")
    if mode not in ("rapid_binding", "rapid_proton_buffer"):
        raise ConfigError(
            f"proton_buffer.mode must be 'rapid_binding' or 'rapid_proton_buffer', got {mode!r}"
        )
    if mode == "rapid_proton_buffer" and n_H > 0:
        raise ConfigError(
            f"proton_buffer.mode='rapid_proton_buffer' ({PROTON_BUFFER_KIND_ID}) is refused for "
            f"electrogenic n_H={n_H} > 0 because {QUINOL_OXIDASE_LAW_ID} declares material_term "
            "on H and requires mode='rapid_binding' "
            f"({RAPID_BINDING_LAW_ID}, which provides the closure derivative); "
            "mode='rapid_proton_buffer' is admitted only when n_H=0"
        )
    return {
        "species_id": species_id,
        "pK": pk_val,
        "cell_mM": _positive_finite(proton_buffer.get("cell_mM", 50.0), "proton_buffer.cell_mM"),
        "outside_mM": _positive_finite(
            proton_buffer.get("outside_mM", 1.0e-6), "proton_buffer.outside_mM"
        ),
        "k_on_per_mM_s": _positive_finite(
            proton_buffer.get("k_on_per_mM_s", 1.0e7), "proton_buffer.k_on_per_mM_s"
        ),
        "buffer_outside": _bool_flag(
            proton_buffer.get("buffer_outside", False), "proton_buffer.buffer_outside"
        ),
        "mode": mode,
    }


def build_quinol_oxidase_vesicle_definition(
    *,
    preparation: str | None = None,
    n_H: int | None = None,
    k_O2_M: float = DEFAULT_K_O2_M,
    rate_constant: float = 5.0e-4,
    abundance: float = 1.0,
    vm_V: float = -0.15,
    qh2_mM: float = DEFAULT_QH2_MM,
    q_mM: float = DEFAULT_Q_MM,
    o2_mM: float = DEFAULT_O2_MM,
    o2_outside_mM: float | None = None,
    ph_n: float | None = None,
    ph_p: float | None = None,
    h_n_mM: float | None = None,
    h_p_mM: float | None = None,
    temperature_K: float = 310.0,
    standard_concentration_mM: float = 1000.0,
    potentials: Mapping[str, float] | None = None,
    held_o2: bool = False,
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
    population_id: str = "quinol_oxidase",
) -> dict:
    """Build a complete, runnable, conserved single-vesicle quinol:O2 terminal oxidase world.

    Targets `cells.model.resolved_pump_tissue@3` by default, or
    `cells.model.resolved_pump_composite@1` when `composite=True`. Supports all four cited
    `stoichiometry_only` preparations (`ecoli_cytochrome_bo3`, `ecoli_cytochrome_bd1`,
    `mtb_cytochrome_bd`, `tbrucei_alternative_oxidase`) as well as custom integer `n_H` in
    `[0, 12]`, explicit Frame-B species (`QH2`, `O2`, `Q`, `H`) with conserved quinone moiety
    (`Q + QH2`), default proton levels `ph_n=DEFAULT_N_PH` (7.4) and `ph_p=DEFAULT_P_PH` (7.0)
    matching all analytical stall helpers, optional rapid proton buffering
    (`cells.binding.rapid_binding@1` for all `n_H >= 0`, and `cells.kind.rapid_proton_buffer@1`
    when `n_H = 0`), optional held O2 (`held_o2=True`), exact capacitor charge initialization for
    `vm_V = phi_N - phi_P`, and conserved material, charge, and energy ledgers on CPU FP64.
    """
    comp_flag = _bool_flag(composite, "composite")
    res_out = _bool_flag(reservoir_outside, "reservoir_outside")
    held_o2_flag = _bool_flag(held_o2, "held_o2")
    trap_flag = _bool_flag(trapezoid_heat, "trapezoid_heat")
    jit_flag = _bool_flag(jit, "jit")
    if operators and not comp_flag:
        raise ConfigError(
            "operators require composite=True (cells.model.resolved_pump_composite@1)"
        )

    temp = _positive_finite(temperature_K, "temperature_K")
    c0 = _positive_finite(standard_concentration_mM, "standard_concentration_mM")
    vm = _finite(vm_V, "vm_V")
    qh2 = _positive_finite(qh2_mM, "qh2_mM")
    q_conc = _positive_finite(q_mM, "q_mM")
    o2 = _positive_finite(o2_mM, "o2_mM")
    o2_out = o2 if o2_outside_mM is None else _positive_finite(o2_outside_mM, "o2_outside_mM")
    v_cell = _positive_finite(cell_volume_pL, "cell_volume_pL")
    v_out = _positive_finite(outside_volume_pL, "outside_volume_pL")
    area = _positive_finite(membrane_area_m2, "membrane_area_m2")
    cap = 0.05 * area if capacitance_F is None else _positive_finite(capacitance_F, "capacitance_F")
    step_dt = _positive_finite(dt, "dt")
    t_end = _positive_finite(end_time, "end_time")

    h_n, h_p = _resolve_proton_concentrations(
        ph_n=ph_n, ph_p=ph_p, h_n_mM=h_n_mM, h_p_mM=h_p_mM
    )

    pop = build_quinol_oxidase_transporter(
        population_id=population_id,
        host="membrane_0",
        preparation=preparation,
        n_H=n_H,
        k_O2_M=k_O2_M,
        rate_constant=rate_constant,
        abundance=abundance,
        n_end="a",
        held_rows=(("O2", "N"),) if held_o2_flag else (),
        one_way=one_way,
    )
    resolved_nh = int(pop["parameters"]["n_H"])
    mu = _resolve_potentials(potentials, temperature_K=temp, standard_concentration_mM=c0)
    buf_cfg = _resolve_proton_buffer_config(proton_buffer, n_H=resolved_nh)

    species_defs: list[dict[str, object]] = [
        {"id": "QH2", "valence": 0, "standard_mu_RT": mu["QH2"]},
        {"id": "O2", "valence": 0, "standard_mu_RT": mu["O2"]},
        {"id": "Q", "valence": 0, "standard_mu_RT": mu["Q"]},
        {"id": "H", "valence": 1, "standard_mu_RT": mu["H"]},
    ]
    valences: dict[str, int] = {"QH2": 0, "O2": 0, "Q": 0, "H": 1}
    cell_conc: dict[str, float] = {"QH2": qh2, "O2": o2, "Q": q_conc, "H": h_n}
    out_conc: dict[str, float] = {"QH2": 1.0e-3, "O2": o2_out, "Q": 1.0e-3, "H": h_p}

    stage_reads: list[dict[str, object]] | None = None
    if buf_cfg is not None:
        b_id = str(buf_cfg["species_id"])
        k_mM = _ph_to_mM(buf_cfg["pK"], "proton_buffer.pK")
        b_cell = float(buf_cfg["cell_mM"])
        b_out = float(buf_cfg["outside_mM"])
        k_on = float(buf_cfg["k_on_per_mM_s"])
        buf_out = bool(buf_cfg["buffer_outside"])
        buf_mode = str(buf_cfg["mode"])
        # K_mM = c0 * exp(mu_HB - mu_B - mu_H) with mu_B = 0 => mu_HB = mu_H + ln(K_mM) - ln(c0).
        mu_hb = _finite_fsum((mu["H"], math.log(k_mM), -math.log(c0)), "proton buffer mu_HB")
        buffers_map: dict[str, list[str]] = {"cell_0": [b_id]}
        valences[b_id] = -1
        cell_conc[b_id] = b_cell
        out_conc[b_id] = b_out
        denom_cell = h_n + k_mM
        frac_cell = 1.0 if not math.isfinite(denom_cell) else h_n / denom_cell
        cell_conc["H"] = _finite_fsum(
            (h_n, b_cell * frac_cell), "buffered intracellular H+ concentration"
        )
        if buf_out:
            denom_out = h_p + k_mM
            frac_out = 1.0 if not math.isfinite(denom_out) else h_p / denom_out
            out_conc["H"] = _finite_fsum(
                (h_p, b_out * frac_out), "buffered extracellular H+ concentration"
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

    if observation_times is None:
        obs_times = [0.0, t_end]
    else:
        if isinstance(observation_times, (str, bytes)) or not isinstance(
            observation_times, Sequence
        ):
            raise ConfigError(
                f"observation_times must be a non-empty sequence, got {observation_times!r}"
            )
        obs_times = [_nonnegative_finite(t, "observation_times") for t in observation_times]
        if not obs_times:
            raise ConfigError("observation_times must be non-empty")

    model_block: dict[str, object] = {
        "id": (
            "cells.model.resolved_pump_composite@1"
            if comp_flag
            else "cells.model.resolved_pump_tissue@3"
        ),
        "temperature_K": temp,
        "standard_concentration_mM": c0,
        "species": species_defs,
        "moieties": [
            {"id": "quinone", "weights": {"Q": 1, "QH2": 1}},
        ],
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
        "transporters": [pop],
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
        "experiment": {
            "end_time": t_end,
            "observation_times": obs_times,
            "membrane_controls": [
                {"membrane_id": "membrane_0", "schedule": [{"time": 0.0, "availability": 1.0}]}
            ],
            "junction_controls": [],
            "pump_controls": [],
            "calcium_pump_controls": [],
            "channel_controls": [],
        },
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
    representation="aggregate_cycle",
    models=(
        "cells.model.resolved_pump_composite@1",
        "cells.model.resolved_pump_tissue@3",
    ),
    host_kind=HOST_KIND_ID,
    host_location="membrane_patch",
    host_ends=MappingProxyType(
        {
            "N": "cytoplasm_or_matrix",
            "P": "periplasm_or_intermembrane_space",
        }
    ),
    bound_pieces=(
        BoundPiece(
            id=QUINOL_OXIDASE_LAW_ID,
            role="primary_respiratory_cycle",
            required=True,
            summary=(
                "Reversible Frame-B quinol:O2 terminal oxidase cycle law coupling four-electron "
                "O2 reduction (2 QH2 + O2 -> 2 Q + 2 H2O) to declared integer n_H in [0, 12] "
                "proton translocation N -> P with affinity share 4, O2 saturation, and exact "
                "local detailed balance (landed D488)."
            ),
        ),
        BoundPiece(
            id=HOST_KIND_ID,
            role="membrane_cycle_host",
            required=True,
            summary=(
                "Membrane cycle kind hosting transporter populations, thermodynamic affinities, "
                "one-way records, trapezoid heat booking, and conserved material, charge, and "
                "energy ledgers."
            ),
        ),
        BoundPiece(
            id=RAPID_BINDING_LAW_ID,
            role="proton_and_ligand_speciation_read",
            required=False,
            summary=(
                "General multi-ligand rapid binding stage read resolving free proton "
                "concentration, speciation free energy, and closure derivatives for material_term "
                "across all n_H in [0, 12]."
            ),
        ),
        BoundPiece(
            id=PROTON_BUFFER_KIND_ID,
            role="proton_buffer_composition",
            required=False,
            summary=(
                "Rapid monoprotic proton buffer host kind supporting stage-read buffering on "
                "buffered compartments (general rapid_binding read for all n_H, and direct "
                "monoprotic rapid_proton_buffer read for electroneutral n_H=0 AOX)."
            ),
        ),
    ),
    models_explicitly=(
        "integer_proton_o2_stoichiometry",
        "electrogenic_and_electroneutral_respiratory_branches",
        "four_electron_affinity_sharing",
        "oxygen_michaelis_saturation_and_quinone_pool_fraction",
        "exact_local_detailed_balance",
        "zero_parameter_thermodynamic_stall_potential_delta_ph_and_quinone_ratio",
        "strongly_exergonic_one_sided_monomial_domain",
        "conserved_quinone_moiety_charge_and_energy_ledgers",
    ),
    omits=(
        "single_electron_semiquinone_and_heme_intermediates",
        "reactive_oxygen_and_peroxide_side_reactions",
        "uncoupled_proton_slip",
        "intramembrane_o2_channel_diffusion_limitation",
        "menaquinol_specific_standard_potentials_in_default_set",
        "enzyme_specific_calibrated_kinetics",
        "subunit_assembly_from_polypeptides",
        "3d_spatial_placement_within_membrane",
    ),
    identity=IDENTITY,
    build_transporter=build_quinol_oxidase_transporter,
    build_world_definition=build_quinol_oxidase_vesicle_definition,
    provenance="cited",
    source=Citation(
        "aggregate Frame-B respiratory quinol:O2 terminal oxidase declaration binding cited "
        "integer proton-to-O2 stoichiometries (cytochrome bo3, cytochrome bd, alternative oxidase) "
        "to a reversible four-electron detailed-balance cycle law",
        "docs/O2_DECLARED_MACHINES_DESIGN.md; docs/STOICHIOMETRIC_BIOENERGETIC_CYCLES_DESIGN.md "
        "§2.3",
        "stoichiometry_only: only integer (n_QH2, n_O2, n_H) stoichiometries are taken from cited "
        "biochemical and structural studies; kinetic parameters (k_O2_M, rate_constant, abundance) "
        "are declared user/model inputs and standard chemical potentials come from "
        "species_registry (BEARD_2005 ubiquinol/O2 by default)",
        (
            "aggregate four-electron reversible cycle flux without explicit single-electron "
            "semiquinone, heme, CuB, or diiron catalytic intermediates",
            "tight integer coupling of n_H protons per O2 (0..12) with no uncoupled proton slip, "
            "peroxide, or reactive oxygen side reactions",
            "default BEARD_2005 potentials represent ubiquinol/ubiquinone rather than "
            "menaquinol/menaquinone (explicit `potentials` override required for menaquinol)",
            "O2 saturation and quinol-fraction prefactor with affinity share 4 is a synthetic "
            "detailed-balance form, not enzyme-specific calibrated kinetics or intramembrane "
            "channel diffusion",
        ),
        (
            CitedWork(
                ("Puustinen A", "Finel M", "Haltia T", "Gennis RB", "Wikstrom M"),
                1991,
                "Properties of the two terminal oxidases of Escherichia coli",
                doi="10.1021/bi00230a019",
            ),
            CitedWork(
                (
                    "Li J",
                    "Han L",
                    "Vallese F",
                    "Ding Z",
                    "Choi SK",
                    "Hong S",
                    "Luo Y",
                    "Liu B",
                    "Chan CK",
                    "Tajkhorshid E",
                    "Zhu J",
                    "Clarke O",
                    "Zhang K",
                    "Gennis R",
                ),
                2021,
                "Cryo-EM structures of Escherichia coli cytochrome bo3 reveal bound phospholipids "
                "and ubiquinone-8 in a dynamic substrate binding site (PDB:7N9Z)",
                doi="10.1073/pnas.2106750118",
            ),
            CitedWork(
                (
                    "Safarian S",
                    "Hahn A",
                    "Mills DJ",
                    "Radloff M",
                    "Eisinger ML",
                    "Nikolaev A",
                    "Meier-Credo J",
                    "Melin F",
                    "Miyoshi H",
                    "Gennis RB",
                    "Sakamoto J",
                    "Langer JD",
                    "Hellwig P",
                    "Kuhlbrandt W",
                    "Michel H",
                ),
                2019,
                "Active site rearrangement and structural divergence in prokaryotic respiratory "
                "oxidases (PDB:6RKO)",
                doi="10.1126/science.aay0967",
            ),
            CitedWork(
                (
                    "Safarian S",
                    "Opel-Reading HK",
                    "Wu D",
                    "Mehdipour AR",
                    "Hards K",
                    "Harold LK",
                    "Radloff M",
                    "Stewart I",
                    "Welsch S",
                    "Hummer G",
                    "Cook GM",
                    "Krause KL",
                    "Michel H",
                ),
                2021,
                "The cryo-EM structure of the bd oxidase from M. tuberculosis reveals a unique "
                "structural framework and enables rational drug design to combat TB (PDB:7NKZ)",
                doi="10.1038/s41467-021-25537-z",
            ),
            CitedWork(
                (
                    "Shiba T",
                    "Kido Y",
                    "Sakamoto K",
                    "Inaoka DK",
                    "Tsuge C",
                    "Tatsumi R",
                    "Takahashi G",
                    "Balogun EO",
                    "Nara T",
                    "Aoki T",
                    "Honma T",
                    "Tanaka A",
                    "Inoue M",
                    "Matsuoka S",
                    "Saimoto H",
                    "Moore AL",
                    "Harada S",
                    "Kita K",
                ),
                2013,
                "Structure of the trypanosome cyanide-insensitive alternative oxidase (PDB:3VV9)",
                doi="10.1073/pnas.1218386110",
            ),
            CitedWork(
                ("Beard DA",),
                2005,
                "A biophysical model of the mitochondrial respiratory system and oxidative "
                "phosphorylation",
                doi="10.1371/journal.pcbi.0010036",
            ),
            CitedWork(
                ("Seifert U",),
                2012,
                "Stochastic thermodynamics, fluctuation theorems and molecular machines",
                doi="10.1088/0034-4885/75/12/126001",
            ),
        ),
    ),
    test="tests/unit/test_quinol_oxidase_machine.py",
)
