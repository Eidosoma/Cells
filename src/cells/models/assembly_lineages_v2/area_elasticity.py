"""cells.assembly_mechanics.area_elasticity@1: the membrane's tension from its area strain, the
linear stretch law (FR-39 Phase B, landing 1; docs/VESICLE_PORES_PHASE_B_LAWS.md §2.1, §3, tagged
fr39-phase-b-laws-2026-11-28; D430, D432).

    F_el = ½ K A_ref max(0, α)² / k_BT,   σ = K max(0, α),   α = A_proj / A_ref − 1

- **The areas** (the sheet's §2.1). A_ref = q·W/2 is the bilayer's area at zero tension, from the
  geometry's own quanta and the counts: the area the landed lumen law uses, so the reference area
  has one home. A_proj = 4πR² − πr² is the membrane's projected area, with R = (3V/(4π))^(1/3) the
  sphere of the lumen's volume V (cells.assembly_mechanics.permeating_lumen@1) and r = 0 while the
  membrane is closed: landing 1 has no open pore. The physical areas are formed first
  (A_ref = q·W/2, A_proj from V), then their ratio, as the landed lumen law forms its tension.
- **One-sided** (the sheet's §3.2): σ = 0 at α ≤ 0, a floppy vesicle, whose shape is not
  represented; the law refuses any compressive tension. σ is continuous at α = 0 and its slope jumps
  from 0 to K, so the representation restarts its integration at the crossing α = 0, as at the
  landed lumen's kink (OL6 §3.2).
- **The force on V** (the sheet's §2.3): ∂F_el/∂V·k_BT = σ·∂A_proj/∂V = 2σ/R, the Laplace pressure,
  which enters water's drive (permeating_lumen.py). Its derivative in the counts, through A_ref,
  is −(K/k_BT)(α + α²/2)·∂A_ref/∂n: a membrane molecule joining a stretched membrane relieves it.
- **The modulus** `area_modulus_N_per_m`, {value, provenance}: version 1 admits a K measured in a
  source that was read (the sheet's §3.3: egg PC, 0.140 N/m, Kwok and Evans 1981, by micropipette).
  The parse cannot check a provenance, so each world's reviewer does. Not admitted: Rawicz et al.
  2000's twelve-lipid mean, and POPC's polymer-brush estimate of Mathai et al. 2008.
- **What K means** (§3.4): a modulus measured over the measured tension range, with no separate
  undulation regime, so a vesicle reaches tension sooner than it would with one (a stated
  simplification). The two-regime form waits for Rawicz et al. 2000 in full (§3.6); it will read
  the geometry's kappa_kT, so κ has one home.
- **Domain** (§3.5): 0 ≤ α ≤ α_max = 0.05, twice egg PC's largest measured lytic strain ("2–3% area
  increase", Kwok and Evans 1981). A founder beyond it is refused, and a run that reaches it stops
  `outside_domain` (cells.assembly_representation.rate_equations@1).
"""

import math

from cells.definitions.specs import ConfigError, finite_number, require_fields
from cells.models.assembly_lineages_v2 import AREA_ELASTICITY, MODEL_ID
from cells.models.assembly_lineages_v2.interfaces import AssemblyMechanics
from cells.modules import Citation, CitedWork

# The registration call is the registry's own (the surface exports it in module stage 1).
from cells.registry import laws as law_registry

TEST = (
    "tests/unit/test_assembly_lineages_v2_permeating_lumen.py::"
    "test_a_vesicle_swells_to_sigma_max_and_lyses_with_its_volume_released"
)
KEYS = ("area_modulus_N_per_m",)  # beside `law`
ALPHA_MAX = 0.05  # the sheet's §3.5: twice egg PC's largest measured lytic strain (3%)
FOUR_PI = 4.0 * math.pi


def parse_data(raw, world):
    """The world's area-elasticity entry: K, {value, provenance}, a positive finite modulus."""
    where = f"world: mechanics: {AREA_ELASTICITY}"
    require_fields(raw, {"law", *KEYS}, where)
    if set(raw) != {"law", *KEYS}:
        raise ConfigError(
            f"{where} declares {', '.join(KEYS)}, {{value, provenance}}; "
            f"unknown={sorted(set(raw) - {'law', *KEYS})}"
        )
    entry = raw["area_modulus_N_per_m"]
    if not isinstance(entry, dict) or set(entry) != {"value", "provenance"}:
        raise ConfigError(
            f"{where}: area_modulus_N_per_m is {{value, provenance}}, a modulus measured in a "
            "source that was read (the sheet's §3.3)"
        )
    value = finite_number(entry["value"], f"{where}: area_modulus_N_per_m", positive=True)
    if not isinstance(entry["provenance"], str) or not entry["provenance"]:
        raise ConfigError(f"{where}: area_modulus_N_per_m states its provenance")
    return {"area_modulus_N_per_m": (value, entry["provenance"])}


def data_to_dict(data):
    value, provenance = data["area_modulus_N_per_m"]
    return {"area_modulus_N_per_m": {"value": value, "provenance": provenance}}


def modulus(world):
    """K (N/m) of a world that declares the law."""
    for law_id, data in world.mechanics or ():
        if law_id == AREA_ELASTICITY:
            return data["area_modulus_N_per_m"][0]
    return None


def sphere(volume_m3, xp):
    """(R in m, 4πR² in m²) of the sphere of volume V (m³): R = (3V/(4π))^(1/3), by a cube root."""
    radius = xp.cbrt(3.0 * volume_m3 / FOUR_PI)
    return radius, FOUR_PI * radius * radius


def dilation(area_proj, area_ref):
    """α = A_proj/A_ref − 1, from the two physical areas (m²)."""
    return area_proj / area_ref - 1.0


def tension(alpha, k, xp):
    """σ = K max(0, α) (N/m): 0 while floppy and at α = 0, with a zero slope there (the double
    where's floppy side), K α while stretched."""
    return xp.where(alpha > 0.0, k * alpha, 0.0)


def energy(alpha, area_ref, k, kT, xp):
    """F_el = ½ K A_ref max(0, α)² / k_BT (k_BT); 0 while floppy."""
    stretched = xp.where(alpha > 0.0, alpha, 0.0)
    return 0.5 * k * area_ref * stretched * stretched / kT


FORMULAS = {
    "areas": "A_ref = q W / 2 (the geometry's quanta, at zero tension); A_proj = 4 pi R^2 - pi "
    "r^2, R = (3 V / (4 pi))^(1/3), r = 0 while closed",
    "dilation": "alpha = A_proj / A_ref - 1",
    "F_el": "1/2 K A_ref max(0, alpha)^2 / k_BT (k_BT)",
    "tension": "sigma = K max(0, alpha): 0 while floppy (alpha <= 0), no compressive tension; the "
    "crossing alpha = 0 restarts the integration",
    "laplace": "dF_el/dV k_BT = sigma dA_proj/dV = 2 sigma / R",
    "domain": f"0 <= alpha <= alpha_max = {ALPHA_MAX:g}: a founder beyond it is refused, a run "
    "reaching it stops outside_domain",
}

LAW = law_registry.BUILTIN.register(
    AssemblyMechanics(
        "cells.assembly_mechanics.area_elasticity@1",
        host=MODEL_ID,
        provenance="cited",
        source=Citation(
            "docs/VESICLE_PORES_PHASE_B_LAWS.md §2.1 and §3, tagged fr39-phase-b-laws-2026-11-28 "
            "(D430, D432); Idiart and Levin (2004), Phys Rev E 69:061922, Eqs. 8 and 9; Ryham, "
            "Berezovik and Cohen (2011), Biophys J 101:2929 (the DAV model's tension); Kwok and "
            "Evans (1981), Biophys J 35:637, the text before Fig. 7",
            "a Hooke-like area-stretch law, E_s = kappa (A - A_0)^2 / (2 A_0) and sigma = kappa "
            "(A - A_0) / A_0, one-sided at zero strain; the modulus measured by micropipette",
            "no numbers taken: the modulus is the world's, with its provenance; alpha_max = 0.05 "
            "is twice egg PC's measured lytic strain of 2-3% area increase (Kwok and Evans 1981, "
            "the abstract)",
            (
                "one-sided: sigma = 0 at alpha <= 0, where a floppy vesicle's shape is not "
                "represented (the landed lumen law's floppy branch)",
                "version 1 has no undulation regime: the two-regime form waits for Rawicz et al. "
                "2000 in full (the sheet's §3.6)",
                "the projected area is the sphere's of the lumen's volume: the vesicle is a sphere "
                "when tense",
            ),
            (
                CitedWork(
                    ("M. A. Idiart", "Y. Levin"),
                    2004,
                    "Rupture of a liposomal vesicle",
                    url="https://ar5iv.labs.arxiv.org/html/cond-mat/0404557",
                ),
                CitedWork(
                    ("R. Kwok", "E. Evans"),
                    1981,
                    "Thermoelasticity of large lecithin bilayer vesicles",
                    doi="10.1016/S0006-3495(81)84817-5",
                ),
            ),
        ),
        test=TEST,
        energy_role="passive",
        energy_source=None,
        role="elasticity",
        reads=("the reference area A_ref = q W / 2", "the projected area A_proj from the volume"),
        data=KEYS,
        parse_data=parse_data,
        data_to_dict=data_to_dict,
        energy=energy,
        formulas=FORMULAS,
    )
)
assert LAW.law_id == AREA_ELASTICITY
