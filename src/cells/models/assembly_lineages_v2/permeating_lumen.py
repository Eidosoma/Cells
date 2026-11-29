"""cells.assembly_mechanics.permeating_lumen@1: the lumen's volume as a coordinate, filled by water
through the membrane (FR-39 Phase B, landing 1; docs/VESICLE_PORES_PHASE_B_LAWS.md §2, §4, tagged
fr39-phase-b-laws-2026-11-28; D430, D432).

**The coordinate.** Under `lumen_volume: permeating` each living vesicle carries its lumen's volume
V (m³) beside its counts, in cells.assembly_representation.rate_equations@1 only (the exact kernel
has no volume coordinate, and refuses the law by name). The representation integrates it as
x = ρ0·V, ρ0 = N_A·c0 molecules per m³: the volume counted in molecules at the standard
concentration, a number of the counts' own size, so the step control's tolerances mean the same
for it. Its records give V in m³.

**Its free energy** (k_BT), the landed lumen law's closed form (cells.free_energy.osmotic_lumen@1,
its module docstring) with V a coordinate instead of min(V_osm, V_sph):

    F_lumen = −N_L ln(N_A c0 V_L) + N_A c_ext V_L = −N_L ln x + (c_ext/c0) x

with N_L every lumen species and c_ext the bath's total osmolarity, held. With the ideal term's
lumen part at X = 1, as under the osmotic lumen, the lumen is an ideal dilute solution against a
held bath. Its V-derivative is the osmotic pressure difference, van 't Hoff's law:
−k_BT ∂F_lumen/∂V = Δπ = k_BT (N_L/V − N_A c_ext).

**The water** (the sheet's §4), one law with the engine's water operator
(cells.operator.ideal_osmosis_linear_compliance_water@1): dV/dt = J_w, with

    J_w = conductance × availability × drive,   conductance = A_proj·L_p,  availability = 1,
    drive = ψ_bath − ψ_lumen,   ψ_lumen = 2σ/R − k_BT N_L/V,   ψ_bath = −k_BT N_A c_ext

(Pa, the bath's pressure the reference), so drive = Δπ − 2σ/R = −k_BT ∂F_cont/∂V. The flow and its
dissipation, J_w·drive/k_BT ≥ 0 per second, are the operator's own functions in their one home
(numerics/osmotic_water.hydraulic_flow and hydraulic_heat), at the scales 1 and 1/k_BT where the
operator's are 1e15 and 1e-3. The dissipation is heat; the volume comes from the held bath and is
recorded as ∫J_w dt. σ and A_proj are cells.assembly_mechanics.area_elasticity@1's.

**What differs from the water operator, so it is not reused as it stands** (the sheet's §4.1): its
pressure law is linear compliance, P = K_v (V/V_ref − 1) + P₀, the vesicle's is Laplace's 2σ/R;
its areas are fixed, while the vesicle's A_proj moves with V; its host is the pump composite.

**The declaration** (a world's `mechanics` entry), each {value, provenance}:
- `outside_osmolarity_mM`: c_ext, held, as the landed lumen law declares it;
- `hydraulic_permeability_m_per_Pa_s`: L_p, under the water operator's own name (one convention);
  a source that reports P_f is converted in the provenance by L_p = P_f·v_w/(R_gas·T) at the
  source's temperature (the sheet's §4.2). L_p has no temperature law here, as the operator has
  none;
- `founder_reduced_volume`: v₀, the founder vesicles' volume over the sphere of their reference
  area, V₀ = v₀·V_sph(A_ref), V_sph(A) = A^(3/2)/(6√π): 1 is just spherical, below 1 floppy (the
  lead's working value of 28 November 2026, stated in the sheet's dated note).

**Domain** (the sheet's §4.4): a dilute lumen, Σ_s c_s,in ≤ 0.25 M (refused at each founder, and a
run that reaches it stops `outside_domain`: the lead's ruling of 28 November 2026); V > 0 on every
accepted step (a step result otherwise is retried); a sphere when tense, and at α ≤ 0 the
volume-equivalent radius, the shape not represented.
"""

import math

from cells.definitions.specs import ConfigError, finite_number, require_fields
from cells.models.assembly_lineages_v2 import MODEL_ID, PERMEATING_LUMEN
from cells.models.assembly_lineages_v2.interfaces import AssemblyMechanics
from cells.modules import Citation, CitedWork
from cells.numerics import osmotic_water

# The registration call is the registry's own (the surface exports it in module stage 1).
from cells.registry import laws as law_registry

TEST = (
    "tests/unit/test_assembly_lineages_v2_permeating_lumen.py::"
    "test_a_vesicle_swells_to_sigma_max_and_lyses_with_its_volume_released"
)
AVOGADRO = 6.02214076e23  # mol⁻¹, exact (SI 2019)
KEYS = ("outside_osmolarity_mM", "hydraulic_permeability_m_per_Pa_s", "founder_reduced_volume")
UNITS = {"outside_osmolarity_mM": "mM", "hydraulic_permeability_m_per_Pa_s": "m/(Pa s)",
         "founder_reduced_volume": "1"}  # fmt: skip
DILUTE_BOUND_M = 0.25  # the sheet's §4.4 and §12: Σ_s c_s,in ≤ 0.25 M (mol/L)
SIX_ROOT_PI = 6.0 * math.sqrt(math.pi)  # V_sph = A^(3/2) / (6 √π)


def parse_data(raw, world):
    """The world's permeating-lumen entry: its three declared values, each positive and finite."""
    where = f"world: mechanics: {PERMEATING_LUMEN}"
    require_fields(raw, {"law", *KEYS}, where)
    if set(raw) != {"law", *KEYS}:
        raise ConfigError(
            f"{where} declares {', '.join(KEYS)}, each {{value, provenance}}; "
            f"unknown={sorted(set(raw) - {'law', *KEYS})}"
        )
    out = {}
    for name in KEYS:
        entry = raw[name]
        if not isinstance(entry, dict) or set(entry) != {"value", "provenance"}:
            raise ConfigError(f"{where}: {name} is {{value, provenance}}")
        value = finite_number(entry["value"], f"{where}: {name}", positive=True)
        if not isinstance(entry["provenance"], str) or not entry["provenance"]:
            raise ConfigError(f"{where}: {name} states its provenance")
        out[name] = (value, entry["provenance"])
    return out


def data_to_dict(data):
    return {name: {"value": data[name][0], "provenance": data[name][1]} for name in KEYS}


def declared(world):
    """The law's parsed entry in a world's mechanics, or None."""
    for law_id, data in world.mechanics or ():
        if law_id == PERMEATING_LUMEN:
            return data
    return None


def outside_mM(world):
    data = declared(world)
    return None if data is None else data["outside_osmolarity_mM"][0]


def rho0(world):
    """ρ0 = N_A·c0, molecules per m³ (c0 in mol/L, times 10³ L/m³): x = ρ0·V."""
    return AVOGADRO * world.units.standard_concentration_mM * 1e-3 * 1e3


def constants(world):
    """(ρ0 per m³, c_ext/c0, L_p in m/(Pa s), k_BT in J, v₀): the law's constants, host floats."""
    data = declared(world)
    return (
        rho0(world),
        data["outside_osmolarity_mM"][0] / world.units.standard_concentration_mM,
        data["hydraulic_permeability_m_per_Pa_s"][0],
        world.units.kT_J,
        data["founder_reduced_volume"][0],
    )


def energy(n_lumen, x, ratio, xp):
    """F_lumen = −N_L ln x + (c_ext/c0) x (k_BT) at a volume count x = ρ0·V > 0; its logarithm is
    taken at 1 where x ≤ 0, which no living vesicle reaches (a step result there is retried)."""
    safe = xp.where(x > 0.0, x, 1.0)
    return -n_lumen * xp.log(safe) + ratio * x


def osmotic_pressures(n_lumen, x, rho, ratio, kT):
    """(Π_lumen, Π_bath) in Pa: k_BT N_L/V and k_BT N_A c_ext, from x = ρ0·V."""
    return kT * rho * (n_lumen / x), kT * rho * ratio


def drive(n_lumen, x, laplace_Pa, rho, ratio, kT):
    """ψ_bath − ψ_lumen (Pa), ψ = P − Π, the bath's pressure the reference: Δπ − 2σ/R, with
    `laplace_Pa` = 2σ/R the lumen's Laplace pressure."""
    lumen_pi, bath_pi = osmotic_pressures(n_lumen, x, rho, ratio, kT)
    psi_lumen = laplace_Pa - lumen_pi
    psi_bath = -bath_pi
    return psi_bath - psi_lumen


def flow(area_proj_m2, drive_Pa, lp):
    """J_w (m³/s), bath to lumen positive: the water operator's flux law in its one home, at
    conductance A_proj·L_p and availability 1."""
    return osmotic_water.hydraulic_flow(area_proj_m2 * lp, 1.0, drive_Pa)


def heat(flow_m3_s, drive_Pa, kT):
    """J_w·drive/k_BT (k_BT/s) ≥ 0: the flow's dissipation in its one home, at the scale 1/k_BT."""
    return osmotic_water.hydraulic_heat(1.0 / kT, flow_m3_s, drive_Pa)


def concentration_M(n_lumen, x, world):
    """Σ_s c_s,in in mol/L, of N_L lumen molecules in x = ρ0·V: c0·N_L/x."""
    return world.units.standard_concentration_mM * 1e-3 * n_lumen / x


def founder_volume_m3(world, area_ref_m2):
    """V₀ = v₀·A_ref^(3/2)/(6√π) (m³) of a founder vesicle of reference area A_ref (m²), in
    binary64 in that order (the sheet's amendment 1, §A1.5), so a reference that recomputes it by
    the written rule finds the same bits."""
    v0 = declared(world)["founder_reduced_volume"][0]
    return v0 * area_ref_m2**1.5 / SIX_ROOT_PI


FORMULAS = {
    "coordinate": "V, the lumen's volume, a coordinate; integrated as x = rho0 V, rho0 = N_A c0 "
    "(molecules per m^3)",
    "F_lumen": "-N_L ln(N_A c0 V_L) + N_A c_ext V_L = -N_L ln x + (c_ext / c0) x (k_BT), with the "
    "ideal term's lumen part at X = 1",
    "osmotic": "-k_BT dF_lumen/dV = Delta pi = k_BT (N_L / V - N_A c_ext) (van 't Hoff)",
    "water": "dV/dt = J_w = conductance x availability x drive (numerics/osmotic_water."
    "hydraulic_flow), conductance = A_proj L_p, availability = 1, drive = psi_bath - psi_lumen = "
    "Delta pi - 2 sigma / R = -k_BT dF_cont/dV, psi = P - Pi",
    "heat": "J_w drive / k_BT >= 0 per second (numerics/osmotic_water.hydraulic_heat, scale "
    "1/k_BT); the volume from the held bath, recorded as the integral of J_w",
    "founder": "V_0 = v_0 V_sph(A_ref), V_sph(A) = A^(3/2) / (6 sqrt(pi))",
    "domain": f"sum_s c_s,in <= {DILUTE_BOUND_M:g} M (a founder beyond it refused, a run reaching "
    "it stops outside_domain); V > 0 on every accepted step",
}

LAW = law_registry.BUILTIN.register(
    AssemblyMechanics(
        "cells.assembly_mechanics.permeating_lumen@1",
        host=MODEL_ID,
        provenance="cited",
        source=Citation(
            "docs/VESICLE_PORES_PHASE_B_LAWS.md §2 and §4, tagged fr39-phase-b-laws-2026-11-28 "
            "(D430, D432); the water operator cells.operator.ideal_osmosis_linear_compliance_water"
            "@1's flux law (docs/PUMP_WATER_MODEL.md), shared in numerics/osmotic_water.py; the "
            "osmotic lumen's closed form (cells.free_energy.osmotic_lumen@1); Idiart and Levin "
            "(2004), Phys Rev E 69:061922, Eqs. 1, 2 and 4; Mathai et al. (2008), J Gen Physiol "
            "131:69, Eq. 2",
            "water through a membrane at area x L_p x the water potential's difference, psi = P - "
            "Pi, with van 't Hoff's osmotic pressure and Laplace's pressure 2 sigma / R inside, "
            "against a held bath",
            "no numbers taken: c_ext, L_p and v_0 are the world's, each with its provenance",
            (
                "the bath is held: its osmolarity and pressure are fixed",
                "L_p has no temperature law, as the water operator's has none",
                "a dilute lumen (sum c_in <= 0.25 M), its osmotic pressure ideal",
            ),
            (
                CitedWork(
                    ("M. A. Idiart", "Y. Levin"),
                    2004,
                    "Rupture of a liposomal vesicle",
                    url="https://ar5iv.labs.arxiv.org/html/cond-mat/0404557",
                ),
            ),
        ),
        test=TEST,
        energy_role="passive",
        energy_source=None,
        role="lumen",
        reads=("the lumen's counts N_L", "its volume V, a coordinate",
               "the membrane's projected area and tension (area elasticity)"),  # fmt: skip
        data=KEYS,
        parse_data=parse_data,
        data_to_dict=data_to_dict,
        energy=energy,
        formulas=FORMULAS,
    )
)
assert LAW.law_id == PERMEATING_LUMEN
