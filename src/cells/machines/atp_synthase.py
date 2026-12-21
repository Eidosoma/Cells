"""cells.machine.atp_synthase@1: first declared runnable molecular machine
(docs/O2_DECLARED_MACHINES_DESIGN.md; docs/MOLECULAR_MACHINES_DESIGN.md §4–5;
docs/MULTI_ATP_SYNTHASE_DESIGN.md).

Inert machine module loaded deterministically via `model_table.MACHINE_HOMES`: importing this
module registers nothing on `machines.BUILTIN` until `cells.registry.machines.active()` loads it.

This machine binds qualified Cells engine pieces (`cells.kind.transporter@1`,
`cells.cycle.proton_coupled_multi_atp_synthase@1`,
`cells.cycle.proton_coupled_atp_synthase_stoichiometric@1`,
`cells.cycle.proton_coupled_atp_synthesis_cycle@1`, `cells.binding.rapid_binding@1`,
`cells.kind.rapid_proton_buffer@1`) on `cells.model.resolved_pump_tissue@3` and
`cells.model.resolved_pump_composite@1` with zero traced JAX kernel edits.

All four attached biological reference preparations carry `parameter_status="stoichiometry_only"`:
only the structural integer `(n_H, n_ATP)` gear ratio is taken from the cited literature, while
kinetic prefactors (`affinity_share`, `K_ADP_mM`, `K_Pi_mM`, `rate_constant`, `abundance`) remain
explicit model/user parameters and all standard chemical potentials come from
`cells.registry.species_registry`.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType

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

MACHINE_ID = "cells.machine.atp_synthase@1"
DECLARED_ID = qualified(MACHINE_ID)

MULTI_ATP_LAW_ID = "cells.cycle.proton_coupled_multi_atp_synthase@1"
SINGLE_ATP_LAW_ID = "cells.cycle.proton_coupled_atp_synthase_stoichiometric@1"
PAUSED_MITO_LAW_ID = "cells.cycle.proton_coupled_atp_synthesis_cycle@1"
HOST_KIND_ID = "cells.kind.transporter@1"
RAPID_BINDING_LAW_ID = "cells.binding.rapid_binding@1"
PROTON_BUFFER_KIND_ID = "cells.kind.rapid_proton_buffer@1"
DEFAULT_POTENTIAL_SET = "cells.potential_set.beard2005@1"

_LN10 = math.log(10.0)
_PH_REFERENCE_MM = 1000.0  # 1 M = 1000 mM

PREPARATIONS: tuple[BiologicalPreparation, ...] = (
    BiologicalPreparation(
        preparation_id="yeast_mito_c10",
        organism="Saccharomyces cerevisiae",
        taxon_id=4932,
        compartment="mitochondrial_inner_membrane",
        c_ring_subunits=10,
        stoichiometry=MappingProxyType({"n_H": 10, "n_ATP": 3}),
        parameter_status="stoichiometry_only",
        citation="Petersen J, Forster K, Turina P, Graber P (2012) PNAS 109(28):11150-11155",
        doi="10.1073/pnas.1202799109",
        notes=(
            "Structural c10:3 gear ratio (10 H+ per 3 ATP); kinetic prefactors are user/model "
            "parameters. Petersen et al. (2012) measured thermodynamic H+/ATP = 2.9 +/- 0.2 in "
            "reconstituted yeast mitochondrial proteoliposomes."
        ),
    ),
    BiologicalPreparation(
        preparation_id="bacillus_ps3_c10",
        organism="Bacillus sp. PS3",
        taxon_id=2334,
        compartment="plasma_membrane",
        c_ring_subunits=10,
        stoichiometry=MappingProxyType({"n_H": 10, "n_ATP": 3}),
        parameter_status="stoichiometry_only",
        citation=(
            "Soga N, Kimura K, Kinosita K Jr, Yoshida M, Suzuki T (2017) "
            "PNAS 114(19):4960-4965"
        ),
        doi="10.1073/pnas.1700801114",
        notes=(
            "Structural c10:3 gear ratio (10 H+ per 3 ATP); kinetic prefactors are user/model "
            "parameters. Soga et al. (2017) measured thermodynamic stall equilibrium across "
            "membrane potential and pH consistent with 3.3 +/- 0.1 H+/ATP."
        ),
    ),
    BiologicalPreparation(
        preparation_id="bovine_mito_c8",
        organism="Bos taurus",
        taxon_id=9913,
        compartment="mitochondrial_inner_membrane",
        c_ring_subunits=8,
        stoichiometry=MappingProxyType({"n_H": 8, "n_ATP": 3}),
        parameter_status="stoichiometry_only",
        citation=(
            "Watt IN, Montgomery MG, Runswick MJ, Leslie AGW, Walker JE (2010) "
            "PNAS 107(39):16823-16827"
        ),
        doi="10.1073/pnas.1011099107",
        notes=(
            "Structural c8:3 gear ratio (8 H+ per 3 ATP) from the bovine mitochondrial F1-c8 "
            "crystal structure; kinetic prefactors are user/model parameters."
        ),
    ),
    BiologicalPreparation(
        preparation_id="spinach_chloroplast_c14",
        organism="Spinacia oleracea",
        taxon_id=3562,
        compartment="chloroplast_thylakoid_membrane",
        c_ring_subunits=14,
        stoichiometry=MappingProxyType({"n_H": 14, "n_ATP": 3}),
        parameter_status="stoichiometry_only",
        citation="Steigmiller S, Turina P, Graber P (2008) PNAS 105(10):3745-3750",
        doi="10.1073/pnas.0708356105",
        notes=(
            "Structural c14:3 gear ratio (14 H+ per 3 ATP); kinetic prefactors are user/model "
            "parameters. Steigmiller et al. (2008) measured thermodynamic H+/ATP = 4.0 +/- 0.2 "
            "in reconstituted chloroplast F0F1 proteoliposomes."
        ),
    ),
)
_PREPARATIONS_BY_ID = MappingProxyType({p.preparation_id: p for p in PREPARATIONS})

IDENTITY = BiologicalIdentity(
    canonical_name="F-type H+-transporting ATP synthase (F0F1)",
    complex_class="f_type_atp_synthase",
    ec_number="7.1.2.2",
    go_complex_id="GO:0045259",
    subunit_architecture=MappingProxyType(
        {
            "f0_membrane_sector": "c_n ring + a + b_2 peripheral stalk",
            "f1_catalytic_sector": (
                "alpha_3 beta_3 catalytic crown + gamma delta epsilon central stalk"
            ),
        }
    ),
    preparations=PREPARATIONS,
)


def _exact_int(value: object, name: str, *, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an exact integer, got {value!r}")
    if not (low <= value <= high):
        raise ValueError(f"{name} must be an integer in [{low}, {high}], got {value}")
    return value


def _positive_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    out = float(value)
    if not (math.isfinite(out) and out > 0.0):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return out


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return out


def _ph_to_mM(value: object, name: str) -> float:
    ph = _finite(value, name)
    try:
        conc_mM = _PH_REFERENCE_MM * (10.0 ** (-ph))
    except OverflowError as exc:
        raise ValueError(
            f"{name}={ph!r} overflows concentration range (must yield 1e-300 <= c_mM <= 1e300)"
        ) from exc
    if not (math.isfinite(conc_mM) and 1.0e-300 <= conc_mM <= 1.0e300):
        raise ValueError(
            f"{name}={ph!r} produces out-of-range concentration {conc_mM!r} mM "
            "(must be in [1e-300, 1e300])"
        )
    return conc_mM


def _bool_flag(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}")
    return value


def _nonempty_name(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


def get_preparation(preparation_id: str) -> BiologicalPreparation:
    """Return the cited `BiologicalPreparation` for `preparation_id`, failing closed if unknown."""
    if not isinstance(preparation_id, str) or preparation_id not in _PREPARATIONS_BY_ID:
        available = ", ".join(sorted(_PREPARATIONS_BY_ID))
        raise ValueError(
            f"Unknown ATP synthase preparation {preparation_id!r}; available: {available}"
        )
    return _PREPARATIONS_BY_ID[preparation_id]


def default_standard_potentials(
    *,
    temperature_K: float = 310.0,
    standard_concentration_mM: float = 1000.0,
    potential_set: str = DEFAULT_POTENTIAL_SET,
) -> dict[str, float]:
    """Frame-B standard chemical potentials (mu^0 / RT) for ATP, ADP, Pi, H, and unit-activity
    Water from `cells.registry.species_registry` at `temperature_K` and `standard_concentration_mM`.

    Water defaults to `0.0` at its unit-activity reference `c_Water = standard_concentration_mM`,
    matching `species_registry.BEARD_2005`'s unit-activity water convention across all `c_0`.
    """
    temp = _positive_finite(temperature_K, "temperature_K")
    c0 = _positive_finite(standard_concentration_mM, "standard_concentration_mM")
    if potential_set not in species_registry.POTENTIAL_SETS:
        available = ", ".join(sorted(species_registry.POTENTIAL_SETS))
        raise ValueError(f"Unknown potential set {potential_set!r}; available: {available}")
    values = species_registry.potential_set_values(
        potential_set, temperature_K=temp, standard_concentration_mM=c0
    )
    return {
        "ATP": float(values["ATP"]),
        "ADP": float(values["ADP"]),
        "Pi": float(values["Pi"]),
        "H": float(values["H"]),
        "Water": 0.0,
    }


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
        raise ValueError(f"potentials must be a mapping, got {potentials!r}")
    required = ("ATP", "ADP", "Pi", "H")
    missing = [key for key in required if key not in potentials]
    if missing:
        raise ValueError(f"potentials missing required species: {', '.join(missing)}")
    out = {key: _finite(potentials[key], f"potentials[{key!r}]") for key in required}
    out["Water"] = (
        0.0
        if "Water" not in potentials
        else _finite(potentials["Water"], "potentials['Water']")
    )
    return out


def _reaction_affinity_at_zero_vm(
    *,
    n_H: int,
    n_ATP: int,
    atp_mM: float,
    adp_mM: float,
    pi_mM: float,
    h_n_mM: float,
    water_p_mM: float | None,
    temperature_K: float,
    standard_concentration_mM: float,
    potentials: Mapping[str, float] | None,
) -> tuple[float, float, int, int]:
    """Compute chemical reaction term X_rxn (dimensionless, excluding proton-gradient and voltage
    terms) for `n_ATP ADP(N) + n_ATP Pi(N) + n_ATP H(N) <-> n_ATP ATP(N) + n_ATP Water(P)`."""
    nh = _exact_int(n_H, "n_H", low=1, high=24)
    natp = _exact_int(n_ATP, "n_ATP", low=1, high=6)
    temp = _positive_finite(temperature_K, "temperature_K")
    c0 = _positive_finite(standard_concentration_mM, "standard_concentration_mM")
    atp = _positive_finite(atp_mM, "atp_mM")
    adp = _positive_finite(adp_mM, "adp_mM")
    pi = _positive_finite(pi_mM, "pi_mM")
    h_n = _positive_finite(h_n_mM, "h_n_mM")
    water = c0 if water_p_mM is None else _positive_finite(water_p_mM, "water_p_mM")
    mu = _resolve_potentials(
        potentials, temperature_K=temp, standard_concentration_mM=c0
    )
    dmu_rxn = mu["ATP"] + mu["Water"] - mu["ADP"] - mu["Pi"] - mu["H"]
    ln_q_rxn = math.log((atp / c0) * (water / c0) / ((adp / c0) * (pi / c0) * (h_n / c0)))
    x_rxn = natp * (dmu_rxn + ln_q_rxn)
    return x_rxn, temp, nh, natp


def thermodynamic_stall_potential_V(
    *,
    n_H: int,
    n_ATP: int,
    atp_mM: float,
    adp_mM: float,
    pi_mM: float,
    h_n_mM: float,
    h_p_mM: float,
    water_p_mM: float | None = None,
    temperature_K: float = 310.0,
    standard_concentration_mM: float = 1000.0,
    potentials: Mapping[str, float] | None = None,
) -> float:
    """Exact zero-flux membrane potential V_m = phi_N - phi_P (V) where X = Delta G / RT = 0.

    Uses standard chemical potentials from `cells.registry.species_registry` (or explicit
    `potentials`) with zero free parameters; `water_p_mM` defaults to `standard_concentration_mM`
    for unit water activity.
    """
    h_p = _positive_finite(h_p_mM, "h_p_mM")
    h_n = _positive_finite(h_n_mM, "h_n_mM")
    x_rxn, temp, nh, _ = _reaction_affinity_at_zero_vm(
        n_H=n_H,
        n_ATP=n_ATP,
        atp_mM=atp_mM,
        adp_mM=adp_mM,
        pi_mM=pi_mM,
        h_n_mM=h_n,
        water_p_mM=water_p_mM,
        temperature_K=temperature_K,
        standard_concentration_mM=standard_concentration_mM,
        potentials=potentials,
    )
    x_chem = x_rxn + nh * math.log(h_n / h_p)
    return -(R * temp / (nh * F)) * x_chem


def thermodynamic_stall_delta_ph(
    *,
    n_H: int,
    n_ATP: int,
    atp_mM: float,
    adp_mM: float,
    pi_mM: float,
    vm_V: float = 0.0,
    water_p_mM: float | None = None,
    temperature_K: float = 310.0,
    standard_concentration_mM: float = 1000.0,
    potentials: Mapping[str, float] | None = None,
    ph_n: float | None = None,
    h_n_mM: float | None = None,
) -> float:
    """Exact zero-flux Delta pH = pH_N - pH_P = log10([H+]_P / [H+]_N) at `vm_V` where X = 0.

    Because Frame-B ATP synthesis consumes `n_ATP` scalar protons at the catalytic N face, the
    catalytic-side proton activity is set by `h_n_mM` when provided, else `1000 * 10**(-ph_n)`
    (default `ph_n=7.0`). Passing both `ph_n` and `h_n_mM` raises `ValueError`. `water_p_mM`
    defaults to `standard_concentration_mM` for unit activity.
    """
    vm = _finite(vm_V, "vm_V")
    if ph_n is not None and h_n_mM is not None:
        raise ValueError("Pass either ph_n or h_n_mM, not both")
    if h_n_mM is not None:
        resolved_h_n = _positive_finite(h_n_mM, "h_n_mM")
    else:
        resolved_h_n = _ph_to_mM(7.0 if ph_n is None else ph_n, "ph_n")
    x_rxn, temp, nh, _ = _reaction_affinity_at_zero_vm(
        n_H=n_H,
        n_ATP=n_ATP,
        atp_mM=atp_mM,
        adp_mM=adp_mM,
        pi_mM=pi_mM,
        h_n_mM=resolved_h_n,
        water_p_mM=water_p_mM,
        temperature_K=temperature_K,
        standard_concentration_mM=standard_concentration_mM,
        potentials=potentials,
    )
    psi = F * vm / (R * temp)
    return (x_rxn + nh * psi) / (nh * _LN10)


def build_atp_synthase_transporter(
    *,
    population_id: str = "atp_synthase",
    host: str = "membrane_0",
    preparation: str | None = None,
    law: str = "multi_atp",
    n_H: int | None = None,
    n_ATP: int | None = None,
    affinity_share: int = 3,
    K_ADP_mM: float = 0.08,
    K_Pi_mM: float = 1.0,
    K_ATP_mM: float = 1.0,
    rate_constant: float = 6.0e-4,
    abundance: float = 1.0,
    n_end: str = "a",
    roles: Mapping[str, str] | None = None,
    held_water: bool = True,
    one_way: bool = True,
) -> dict:
    """Build a validated `cells.kind.transporter@1` population entry for ATP synthase.

    Supports `law='multi_atp'` (`cells.cycle.proton_coupled_multi_atp_synthase@1`, default) and
    `law='single_atp'` (`cells.cycle.proton_coupled_atp_synthase_stoichiometric@1`). Fails closed
    on unknown preparations, conflicting `(preparation, n_H, n_ATP)`, booleans, non-integers,
    non-positive kinetic parameters, or unknown law selections.
    """
    pop_id = _nonempty_name(population_id, "population_id")
    host_id = _nonempty_name(host, "host")
    if n_end not in ("a", "b"):
        raise ValueError(f"n_end must be 'a' or 'b', got {n_end!r}")
    one_way_flag = _bool_flag(one_way, "one_way")
    held_water_flag = _bool_flag(held_water, "held_water")
    k_rate = _positive_finite(rate_constant, "rate_constant")
    abund = _positive_finite(abundance, "abundance")
    k_adp = _positive_finite(K_ADP_mM, "K_ADP_mM")
    k_pi = _positive_finite(K_Pi_mM, "K_Pi_mM")

    if law in ("multi_atp", MULTI_ATP_LAW_ID):
        law_mode = "multi_atp"
        law_id = MULTI_ATP_LAW_ID
    elif law in ("single_atp", SINGLE_ATP_LAW_ID):
        law_mode = "single_atp"
        law_id = SINGLE_ATP_LAW_ID
    else:
        raise ValueError(
            f"Unknown ATP synthase law {law!r}; choose 'multi_atp' ({MULTI_ATP_LAW_ID}) or "
            f"'single_atp' ({SINGLE_ATP_LAW_ID})"
        )

    if preparation is not None:
        prep = get_preparation(preparation)
        prep_nh = prep.stoichiometry["n_H"]
        prep_natp = prep.stoichiometry["n_ATP"]
        if n_H is not None:
            given_nh = _exact_int(n_H, "n_H", low=1, high=24)
            if given_nh != prep_nh:
                raise ValueError(
                    f"Conflicting preparation {preparation!r} (n_H={prep_nh}) and n_H={given_nh}"
                )
        if n_ATP is not None:
            given_natp = _exact_int(n_ATP, "n_ATP", low=1, high=6)
            if given_natp != prep_natp:
                raise ValueError(
                    f"Conflicting preparation {preparation!r} (n_ATP={prep_natp}) and "
                    f"n_ATP={given_natp}"
                )
        resolved_nh, resolved_natp = prep_nh, prep_natp
    else:
        resolved_nh = (10 if law_mode == "multi_atp" else 3) if n_H is None else n_H
        resolved_natp = (3 if law_mode == "multi_atp" else 1) if n_ATP is None else n_ATP

    if law_mode == "multi_atp":
        nh = _exact_int(resolved_nh, "n_H", low=1, high=24)
        natp = _exact_int(resolved_natp, "n_ATP", low=1, high=6)
        share = _exact_int(affinity_share, "affinity_share", low=1, high=8)
        default_roles = {"ADP": "ADP", "Pi": "Pi", "ATP": "ATP", "H": "H", "Water": "Water"}
        parameters = {
            "n_H": nh,
            "n_ATP": natp,
            "affinity_share": share,
            "K_ADP_mM": k_adp,
            "K_Pi_mM": k_pi,
        }
        held_rows = [["Water", "P"]] if held_water_flag else []
    else:
        natp = _exact_int(resolved_natp, "n_ATP", low=1, high=6)
        if natp != 1:
            raise ValueError(
                f"Single-ATP law {SINGLE_ATP_LAW_ID} requires n_ATP=1, got n_ATP={natp}"
            )
        nh = _exact_int(resolved_nh, "n_H", low=1, high=8)
        k_atp = _positive_finite(K_ATP_mM, "K_ATP_mM")
        default_roles = {"ADP": "ADP", "Pi": "Pi", "ATP": "ATP", "H": "H"}
        parameters = {
            "n_H": nh,
            "K_ADP_mM": k_adp,
            "K_Pi_mM": k_pi,
            "K_ATP_mM": k_atp,
        }
        held_rows = []

    if roles is None:
        resolved_roles = dict(default_roles)
    else:
        if not isinstance(roles, Mapping):
            raise ValueError(f"roles must be a mapping, got {roles!r}")
        unknown = sorted(set(roles) - set(default_roles))
        if unknown:
            raise ValueError(f"Unknown role key(s) for {law_id}: {', '.join(unknown)}")
        resolved_roles = {
            **default_roles,
            **{k: _nonempty_name(v, f"roles[{k!r}]") for k, v in roles.items()},
        }

    return {
        "id": pop_id,
        "host": host_id,
        "law": law_id,
        "orientation": {"N": n_end},
        "capacity_fmol_s": k_rate * abund,
        "roles": resolved_roles,
        "parameters": parameters,
        "held_rows": held_rows,
        "one_way": one_way_flag,
    }


def _resolve_proton_buffer_config(
    proton_buffer: bool | Mapping[str, object],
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
        }
    if not isinstance(proton_buffer, Mapping):
        raise ValueError(f"proton_buffer must be a bool or mapping, got {proton_buffer!r}")
    allowed = {"species_id", "pK", "cell_mM", "outside_mM", "k_on_per_mM_s", "buffer_outside"}
    unknown = sorted(set(proton_buffer) - allowed)
    if unknown:
        raise ValueError(f"Unknown proton_buffer key(s): {', '.join(unknown)}")
    species_id = _nonempty_name(proton_buffer.get("species_id", "B"), "proton_buffer.species_id")
    if species_id in ("ATP", "ADP", "Pi", "H", "Water"):
        raise ValueError(
            f"proton_buffer.species_id must not collide with core species: {species_id!r}"
        )
    pk_val = _finite(proton_buffer.get("pK", 7.2), "proton_buffer.pK")
    _ph_to_mM(pk_val, "proton_buffer.pK")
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
    }


def build_atp_synthase_vesicle_definition(
    *,
    preparation: str | None = None,
    law: str = "multi_atp",
    n_H: int | None = None,
    n_ATP: int | None = None,
    affinity_share: int = 3,
    K_ADP_mM: float = 0.08,
    K_Pi_mM: float = 1.0,
    K_ATP_mM: float = 1.0,
    rate_constant: float = 6.0e-4,
    abundance: float = 1.0,
    vm_V: float = -0.18,
    atp_mM: float = 3.0,
    adp_mM: float = 0.9,
    pi_mM: float = 4.5,
    ph_n: float | None = None,
    ph_p: float | None = None,
    h_n_mM: float | None = None,
    h_p_mM: float | None = None,
    water_p_mM: float | None = None,
    water_n_mM: float | None = None,
    temperature_K: float = 310.0,
    standard_concentration_mM: float = 1000.0,
    potentials: Mapping[str, float] | None = None,
    held_water: bool = True,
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
    population_id: str = "atp_synthase",
) -> dict:
    """Build a complete, runnable, conserved single-vesicle membrane ATP synthase world definition.

    Targets `cells.model.resolved_pump_tissue@3` by default, or
    `cells.model.resolved_pump_composite@1` when `composite=True`. Supports explicit Frame-B
    species (`ATP`, `ADP`, `Pi`, `H`, and `Water` for `multi_atp`), unit-activity held water or
    finite water, optional monoprotic `cells.kind.rapid_proton_buffer@1`, exact capacitor charge
    initialization for `vm_V = phi_N - phi_P`, and conserved material/charge/energy ledgers.
    """
    comp_flag = _bool_flag(composite, "composite")
    res_out = _bool_flag(reservoir_outside, "reservoir_outside")
    trap_flag = _bool_flag(trapezoid_heat, "trapezoid_heat")
    jit_flag = _bool_flag(jit, "jit")
    if operators and not comp_flag:
        raise ValueError("operators require composite=True (cells.model.resolved_pump_composite@1)")

    temp = _positive_finite(temperature_K, "temperature_K")
    c0 = _positive_finite(standard_concentration_mM, "standard_concentration_mM")
    vm = _finite(vm_V, "vm_V")
    atp = _positive_finite(atp_mM, "atp_mM")
    adp = _positive_finite(adp_mM, "adp_mM")
    pi = _positive_finite(pi_mM, "pi_mM")
    v_cell = _positive_finite(cell_volume_pL, "cell_volume_pL")
    v_out = _positive_finite(outside_volume_pL, "outside_volume_pL")
    area = _positive_finite(membrane_area_m2, "membrane_area_m2")
    cap = 0.05 * area if capacitance_F is None else _positive_finite(capacitance_F, "capacitance_F")
    step_dt = _positive_finite(dt, "dt")
    t_end = _positive_finite(end_time, "end_time")

    if ph_n is not None and h_n_mM is not None:
        raise ValueError("Pass either ph_n or h_n_mM, not both")
    if ph_p is not None and h_p_mM is not None:
        raise ValueError("Pass either ph_p or h_p_mM, not both")
    if h_n_mM is not None:
        h_n = _positive_finite(h_n_mM, "h_n_mM")
    else:
        h_n = _ph_to_mM(7.4 if ph_n is None else ph_n, "ph_n")
    if h_p_mM is not None:
        h_p = _positive_finite(h_p_mM, "h_p_mM")
    else:
        h_p = _ph_to_mM(6.8 if ph_p is None else ph_p, "ph_p")

    pop = build_atp_synthase_transporter(
        population_id=population_id,
        host="membrane_0",
        preparation=preparation,
        law=law,
        n_H=n_H,
        n_ATP=n_ATP,
        affinity_share=affinity_share,
        K_ADP_mM=K_ADP_mM,
        K_Pi_mM=K_Pi_mM,
        K_ATP_mM=K_ATP_mM,
        rate_constant=rate_constant,
        abundance=abundance,
        n_end="a",
        held_water=held_water,
        one_way=one_way,
    )
    uses_water = pop["law"] == MULTI_ATP_LAW_ID
    mu = _resolve_potentials(potentials, temperature_K=temp, standard_concentration_mM=c0)
    buf_cfg = _resolve_proton_buffer_config(proton_buffer)

    species_defs: list[dict[str, object]] = [
        {"id": "ATP", "valence": -4, "standard_mu_RT": mu["ATP"]},
        {"id": "ADP", "valence": -3, "standard_mu_RT": mu["ADP"]},
        {"id": "Pi", "valence": -2, "standard_mu_RT": mu["Pi"]},
        {"id": "H", "valence": 1, "standard_mu_RT": mu["H"]},
    ]
    valences: dict[str, int] = {"ATP": -4, "ADP": -3, "Pi": -2, "H": 1}
    cell_conc: dict[str, float] = {"ATP": atp, "ADP": adp, "Pi": pi, "H": h_n}
    out_conc: dict[str, float] = {"ATP": 0.1, "ADP": 0.1, "Pi": 1.0, "H": h_p}

    if uses_water:
        w_p = c0 if water_p_mM is None else _positive_finite(water_p_mM, "water_p_mM")
        w_n = c0 if water_n_mM is None else _positive_finite(water_n_mM, "water_n_mM")
        species_defs.append({"id": "Water", "valence": 0, "standard_mu_RT": mu["Water"]})
        valences["Water"] = 0
        cell_conc["Water"] = w_n
        out_conc["Water"] = w_p

    stage_reads: list[dict[str, object]] | None = None
    if buf_cfg is not None:
        b_id = str(buf_cfg["species_id"])
        k_mM = _ph_to_mM(buf_cfg["pK"], "proton_buffer.pK")
        b_cell = float(buf_cfg["cell_mM"])
        b_out = float(buf_cfg["outside_mM"])
        k_on = float(buf_cfg["k_on_per_mM_s"])
        buf_out = bool(buf_cfg["buffer_outside"])
        # K_mM = c0 * exp(mu_HB - mu_B - mu_H) with mu_B = 0 => mu_HB = mu_H + ln(K_mM / c0).
        mu_hb = mu["H"] + math.log(k_mM / c0)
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
        valences[b_id] = -1
        cell_conc[b_id] = b_cell
        out_conc[b_id] = b_out
        cell_conc["H"] = h_n + b_cell * h_n / (h_n + k_mM)
        buffers_map: dict[str, list[str]] = {"cell_0": [b_id]}
        if buf_out:
            out_conc["H"] = h_p + b_out * h_p / (h_p + k_mM)
            buffers_map["bath_0"] = [b_id]
        stage_reads = [
            {
                "read_id": RAPID_BINDING_LAW_ID,
                "ligand_rows": ["H"],
                "proton_row": "H",
                "binders": buffers_map,
                "k_on_per_mM_s": {b_id: {"H": k_on}},
            }
        ]

    species_ids = [str(entry["id"]) for entry in species_defs]
    cell_amounts = {sid: cell_conc[sid] * v_cell for sid in species_ids}
    out_amounts = {sid: out_conc[sid] * v_out for sid in species_ids}

    q_cell_C = cap * vm
    cell_fixed_charge = q_cell_C / CHARGE_PER_FMOL - math.fsum(
        valences[sid] * cell_amounts[sid] for sid in species_ids
    )
    if res_out:
        q_out_C = 0.0
        out_fixed_charge = -math.fsum(valences[sid] * out_amounts[sid] for sid in species_ids)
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
        out_fixed_charge = q_out_C / CHARGE_PER_FMOL - math.fsum(
            valences[sid] * out_amounts[sid] for sid in species_ids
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

    obs_times = [0.0, t_end] if observation_times is None else [float(t) for t in observation_times]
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
            {"id": "adenine", "weights": {"ATP": 1, "ADP": 1}},
            {"id": "phosphorus", "weights": {"ATP": 3, "ADP": 2, "Pi": 1}},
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
            "max_steps": max(20, int(math.ceil(t_end / step_dt)) + 8),
            "max_trace_bytes": 2**31,
            "material_balance_atol_fmol": dict.fromkeys(species_ids, 1.0e-10),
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
            "N": "catalytic_matrix_or_cytoplasm",
            "P": "proton_reservoir_or_ims_or_periplasm",
        }
    ),
    bound_pieces=(
        BoundPiece(
            id=MULTI_ATP_LAW_ID,
            role="primary_catalytic_cycle",
            required=True,
            summary=(
                "Reversible Frame-B multi-ATP proton-coupled rotary synthesis/hydrolysis cycle "
                "law with explicit stoichiometric water and parameterized affinity share."
            ),
        ),
        BoundPiece(
            id=SINGLE_ATP_LAW_ID,
            role="single_atp_catalytic_cycle",
            required=False,
            summary=(
                "Configurable single-ATP integer n_H:1 proton-coupled ATP synthase cycle law "
                "with implicit unit-activity water."
            ),
        ),
        BoundPiece(
            id=PAUSED_MITO_LAW_ID,
            role="paused_mito_aggregate_cycle",
            required=False,
            summary=(
                "Fixed n_A=3 mitochondrial Frame-B ATP synthesis cycle law (Beard 2005/2006; "
                "mitochondria validation lane paused under D268)."
            ),
        ),
        BoundPiece(
            id=RAPID_BINDING_LAW_ID,
            role="proton_and_ligand_speciation_read",
            required=False,
            summary=(
                "General multi-ligand rapid binding stage read resolving free base-form "
                "concentrations for proton and divalent-cation speciation."
            ),
        ),
        BoundPiece(
            id=HOST_KIND_ID,
            role="membrane_cycle_host",
            required=True,
            summary=(
                "Membrane cycle kind hosting transporter populations, thermodynamic affinities, "
                "one-way records, and conserved material, charge, and energy ledgers."
            ),
        ),
        BoundPiece(
            id=PROTON_BUFFER_KIND_ID,
            role="proton_buffer_composition",
            required=False,
            summary=(
                "Rapid monoprotic proton buffer stage read maintaining equilibrium free H+ and "
                "speciation free energy on buffered compartments."
            ),
        ),
    ),
    models_explicitly=(
        "integer_proton_atp_stoichiometry",
        "electrogenic_membrane_potential_coupling",
        "reversible_synthesis_and_hydrolysis",
        "exact_local_detailed_balance",
        "explicit_stoichiometric_water_accounting",
        "substrate_michaelis_saturation",
        "thermodynamic_stall_equilibrium",
        "conserved_material_charge_energy_ledgers",
    ),
    omits=(
        "rotor_shaft_inertia",
        "uncoupled_proton_slip",
        "explicit_mechanical_torque_angle_state",
        "subunit_assembly_from_polypeptides",
        "enzyme_specific_elementary_kinetics",
        "3d_spatial_placement_within_membrane",
    ),
    identity=IDENTITY,
    build_transporter=build_atp_synthase_transporter,
    build_world_definition=build_atp_synthase_vesicle_definition,
    provenance="cited",
    source=Citation(
        "aggregate Frame-B proton-coupled F0F1 ATP synthase declaration binding structural "
        "c-ring integer stoichiometries to reversible detailed-balance cycle laws",
        "docs/O2_DECLARED_MACHINES_DESIGN.md; docs/MOLECULAR_MACHINES_DESIGN.md §4-5; "
        "docs/MULTI_ATP_SYNTHASE_DESIGN.md §3",
        "stoichiometry_only: only integer c-ring and catalytic stoichiometries are taken from "
        "cited structural/experimental papers; kinetic prefactors are declared user/model "
        "parameters and standard potentials come from species_registry",
        (
            "aggregate reversible cycle flux without explicit mechanical rotor angle or shaft "
            "inertia",
            "tight integer coupling with no uncoupled proton slip mode",
            "kinetic prefactors are general detailed-balance forms, not calibrated enzyme "
            "elementary rate constants",
        ),
        (
            CitedWork(
                ("Petersen J", "Forster K", "Turina P", "Graber P"),
                2012,
                "Comparison of the H+/ATP ratios of the H+-ATP synthases from yeast and from "
                "chloroplast",
                doi="10.1073/pnas.1202799109",
            ),
            CitedWork(
                ("Soga N", "Kimura K", "Kinosita K Jr", "Yoshida M", "Suzuki T"),
                2017,
                "Perfect chemomechanical coupling of FoF1-ATP synthase",
                doi="10.1073/pnas.1700801114",
            ),
            CitedWork(
                ("Watt IN", "Montgomery MG", "Runswick MJ", "Leslie AGW", "Walker JE"),
                2010,
                "Bioenergetic cost of making an adenosine triphosphate molecule in animal "
                "mitochondria",
                doi="10.1073/pnas.1011099107",
            ),
            CitedWork(
                ("Steigmiller S", "Turina P", "Graber P"),
                2008,
                "The thermodynamic H+/ATP ratios of the H+-ATPsynthases from chloroplasts and "
                "Escherichia coli",
                doi="10.1073/pnas.0708356105",
            ),
        ),
    ),
    test="tests/unit/test_atp_synthase_machine.py",
)
