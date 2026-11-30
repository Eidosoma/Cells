"""cells.assembly_mechanics.pore_episode@1: the open pore's episode, from its opening to its reseal
or its burst (FR-39 Phase B, landing 2; docs/VESICLE_PORES_PHASE_B_LAWS.md §5.3 and §6–§10, tagged
fr39-phase-b-laws-2026-11-28, with its amendments 1–3 of 29 November 2026; D430, D432).

**What it adds.** Under `lumen_volume: permeating` with cells.assembly_mechanics.area_elasticity@1
and the pore law cells.assembly_hazard.pore_nucleation@1, an opening no longer ruptures the vesicle:
its pore opens at r_0, grows, leaks volume and every lumen species, and reseals at r_min, or bursts
at r_term = R/2 as the limit. It runs in cells.assembly_representation.rate_equations@1 only; the
exact kernel refuses it with the permeating lumen (it has no volume coordinate).

**The vesicle while open** (the sheet's §2): its counts n, its volume V and its pore radius r, with
R = (3V/(4π))^(1/3), A_proj = 4πR² − πr², A_ref = q·W/2 and α = A_proj/A_ref − 1, σ = K·max(0, α).
Its part of F_cont is the edge, 2πrΓ/k_BT, beside the lumen's and the elastic law's parts; Γ is the
pore law's one line tension (its `gamma_N`, the user's ruling of 28 November 2026).

**The radius** (Ryham, Berezovik and Cohen 2011, Eq. 1; §6): (2η_m + C·η_s·r)·dr/dt = σr − Γ,
the gradient form dr/dt = −(∂F/∂r)·k_BT/(2π(2η_m + Cη_s·r)), with η_m(T) the pore law's membrane
viscosity (η₂₉₈ and its E_A, one friction for the opening's damping and the open pore).

**The leak** (§7): Q = r³·Δp_L/(3η_s), Δp_L = 2σ/R, out of the lumen, so dV/dt = J_w − Q; each lumen
species s by convection Q·c_s,in, upwind, and by diffusion G_D(r)·D_s·(c_s,in − c_s,out) in both
directions, G_D(r) = [h_m/(πr²) + 1/(2r)]⁻¹, to its held bath place (each crossing species has one,
at c_s,out > 0), with that place's reservoir work, −μ_held per molecule taken.

**Its dissipation, channel by channel** (§6.1, §7.3, and amendment 2 §A2.3's general convective
form, since c_ext may exceed the crossing species' Σ c_out):
- friction: 2π(σr − Γ)²/((2η_m + Cη_s·r)·k_BT) ≥ 0;
- convection: (Q/k_BT)·[Δp_L + R_gas·T·Σ_s(c_in ln(c_in/c_out) − c_in + c_out) + R_gas·T·(c_ext −
  Σ_s c_out)], each term ≥ 0 since c_ext ≥ Σ_s c_out (§0.2c rule 6);
- diffusion: Σ_s J_s,diff·ln(c_in/c_out) ≥ 0 (in molecules per second times k_BT).
Together with the water's channel they are −dF_cont/dt + dW/dt exactly (derived; §9), so the
energy books close with no other term. The form is the ideal lumen's; the world's own check ties
it to F_cont's gradients at drawn open states (rate_equations.episode_check), so a term that made
the lumen nonideal would be refused there (the family's excess terms today read the membrane).

**The opening** (§5.3, amendment 1 §A1.6 and G13): at the located H = E_k, σ_open is the closed
state's; r_c = Γ/σ_open, δr = (k_BT/(πσ_open))^(1/2) and r_0 = r_c + δr. Its bookings, each the
engine's at its own event: q_open = −ΔF_open = ln(A_ref·n_s) − σ_β/σ_open (the pore law's pair, w =
0), and q_settle = −(F_cont(n, V, r_0) − [F_cont(n, V, closed) + ΔF_open]), here in the exact local
form πσ_open(r_0 − r_c)²/k_BT − ln(A_ref·n_s) − Kπ²r_0⁴/(2A_ref·k_BT) where α(r_0) ≥ 0 (derived: the
elastic change at fixed V is −πσ_open·r_0² + Kπ²r_0⁴/(2A_ref), and 2πr_0Γ − πσr_0² = πΓ²/σ −
πσ(r_0 − r_c)²), since a difference of F_cont, about 4 × 10¹¹ k_BT in R1, would round far above the
closed form's band (F6: 1 − ln(A_ref·n_s) − Kπ²r_0⁴/(2A_ref·k_BT) at r_0 = r_c + δr). The run's
closure checks both against F_cont at every row. While the pore is open, H stays at E_k exactly
(amendment 3) and no opening is drawn; one pore is open at a time.

**The reseal** (§8.1, amendment 1 §A1.6): the first strict downward crossing of r_min after the
pore has been above it; armed by the upward crossing, or at the start if r_0 ≥ r_min. A pore that
turns back below r_0 before arming stops the run `outside_domain`. Its booking, at the engine's own
located r: q_reseal = −(F_cont(closed) − F_cont(r)) = 2πrΓ/k_BT − [F_el(α_closed) − F_el(α_r)],
the elastic part in the local form ½Kπr²(α_closed + α_r)/k_BT where both strains are positive. The
pore is removed, the counter c ← c + 1, E_c+1 = −ln u(7, key, c+1) and H ← 0.

**The burst** (§8.2): the upward crossing r = R/2, Phase A's outcome: the release from the open
state, cause `pore`. With σ from F the pore's own area relieves the strain by r = 2R·α^(1/2) ≤
0.447R at α ≤ α_max, so inside the domain R/2 is reached only if the tension cannot relax.

**A σ_max lysis while the pore is open** releases the vesicle from its open state, its edge energy
included: the builder's reading, accepted by the lead on 29 November 2026. The sheet's §A1.7 writes
"the closed state for a σ_max lysis", the case where the pore is closed; it is silent on an open
one.

**The domain** (§6.3, §7.5, §8.4): Re = ρ·v_L·r/η_s ≤ Re_max, v_L = Q/(πr²), with ρ the leaking
liquid's (the lumen's) density, declared; beyond it the run stops `outside_domain`, as at α > α_max
and Σ c_in > 0.25 M.

**The declaration** (a world's `mechanics` entry, after the lumen and the elasticity), each
{value, provenance}: `aqueous_friction_C` (Ryham et al.'s C), `solvent_viscosity_Pa_s` (η_s, the
lumen's liquid, which leaks), `membrane_thickness_m` (h_m), `reseal_radius_m` (r_min),
`liquid_density_kg_per_m3` (ρ), `reynolds_max` (Re_max) and `diffusivity_m2_per_s`, a map from each
lumen species to its D_s at T.
"""

import math

from cells.definitions.specs import ConfigError, finite_number, require_fields
from cells.models.assembly_lineages_v2 import MODEL_ID, PORE_EPISODE
from cells.models.assembly_lineages_v2.interfaces import AssemblyMechanics
from cells.modules import Citation, CitedWork

# The registration call is the registry's own (the surface exports it in module stage 1).
from cells.registry import laws as law_registry

TEST = (
    "tests/unit/test_assembly_lineages_v2_pore_episode.py::"
    "test_an_episode_opens_leaks_and_reseals_as_the_independent_solve"
)
AVOGADRO = 6.02214076e23  # mol⁻¹, exact (SI 2019)
SCALARS = ("aqueous_friction_C", "solvent_viscosity_Pa_s", "membrane_thickness_m",
           "reseal_radius_m", "liquid_density_kg_per_m3", "reynolds_max")  # fmt: skip
DIFFUSIVITY = "diffusivity_m2_per_s"
KEYS = (*SCALARS, DIFFUSIVITY)
UNITS = {"aqueous_friction_C": "1", "solvent_viscosity_Pa_s": "Pa s", "membrane_thickness_m": "m",
         "reseal_radius_m": "m", "liquid_density_kg_per_m3": "kg/m^3", "reynolds_max": "1",
         DIFFUSIVITY: "m^2/s"}  # fmt: skip
TERMINAL_FRACTION = 0.5  # r_term = R/2 (the sheet's §8.2 and §12)
FATES = ("resealed", "ruptured", "threshold", "outside_domain", "open at horizon")  # §10


def _entry(entry, where):
    if not isinstance(entry, dict) or set(entry) != {"value", "provenance"}:
        raise ConfigError(f"{where} is {{value, provenance}}")
    value = finite_number(entry["value"], where, positive=True)
    if not isinstance(entry["provenance"], str) or not entry["provenance"]:
        raise ConfigError(f"{where} states its provenance")
    return value, entry["provenance"]


def parse_data(raw, world):
    """The world's pore-episode entry: six positive finite values and each lumen species' D_s."""
    where = f"world: mechanics: {PORE_EPISODE}"
    require_fields(raw, {"law", *KEYS}, where)
    if set(raw) != {"law", *KEYS}:
        raise ConfigError(
            f"{where} declares {', '.join(KEYS)}, each {{value, provenance}} ({DIFFUSIVITY} a map "
            f"from each lumen species to one); unknown={sorted(set(raw) - {'law', *KEYS})}"
        )
    out = {name: _entry(raw[name], f"{where}: {name}") for name in SCALARS}
    table = raw[DIFFUSIVITY]
    if not isinstance(table, dict) or not table:
        raise ConfigError(f"{where}: {DIFFUSIVITY} maps each lumen species to its D_s")
    out[DIFFUSIVITY] = {str(s): _entry(e, f"{where}: {DIFFUSIVITY}: {s}") for s, e in table.items()}
    return out


def data_to_dict(data):
    out = {name: {"value": data[name][0], "provenance": data[name][1]} for name in SCALARS}
    out[DIFFUSIVITY] = {s: {"value": v, "provenance": p} for s, (v, p) in data[DIFFUSIVITY].items()}
    return out


def declared(world):
    """The law's parsed entry in a world's mechanics, or None."""
    for law_id, data in world.mechanics or ():
        if law_id == PORE_EPISODE:
            return data
    return None


# -- the law, traceable (xp is numpy or jax.numpy; every length in m, every time in s)
def start(sigma, gamma, kT, xp=math):
    """(r_c, δr, r_0) of an opening at the tension σ > 0: r_c = Γ/σ, δr = (k_BT/(πσ))^(1/2), where
    the barrier E(r) = 2πrΓ − πσr² has fallen k_BT, and r_0 = r_c + δr (§5.3)."""
    r_c = gamma / sigma
    dr = xp.sqrt(kT / (math.pi * sigma))
    return r_c, dr, r_c + dr


def friction(r, eta_m, c, eta_s):
    """2η_m + C·η_s·r (Pa·s·m): the membrane's and the water's friction on the pore's edge."""
    return 2.0 * eta_m + c * eta_s * r


def radius_rate(sigma, r, gamma, eta_m, c, eta_s):
    """dr/dt = (σr − Γ)/(2η_m + C·η_s·r) (m/s; Ryham et al. 2011, Eq. 1)."""
    return (sigma * r - gamma) / friction(r, eta_m, c, eta_s)


def leak_flow(r, laplace_pa, eta_s):
    """Q = r³·Δp_L/(3η_s) (m³/s), out of the lumen, Δp_L = 2σ/R (§7.1)."""
    return r**3 * laplace_pa / (3.0 * eta_s)


def conductance(r, h_m):
    """G_D(r) = [h_m/(πr²) + 1/(2r)]⁻¹ = 2πr²/(2h_m + πr) (m): the pore's diffusive conductance,
    its length and both access resistances (Sahu and Zwolak 2019, Eq. 4; §7.2)."""
    return 2.0 * math.pi * r * r / (2.0 * h_m + math.pi * r)


def reynolds(q, r, rho, eta_s):
    """Re = ρ·v_L·r/η_s with v_L = Q/(πr²), so ρQ/(πrη_s) (§7.5)."""
    return rho * q / (math.pi * r * eta_s)


def friction_heat(sigma, r, gamma, eta_m, c, eta_s, kT):
    """The friction's dissipation, 2π(σr − Γ)²/((2η_m + Cη_s·r)·k_BT) ≥ 0 (k_BT/s)."""
    return 2.0 * math.pi * (sigma * r - gamma) ** 2 / (friction(r, eta_m, c, eta_s) * kT)


def mixing(inside, outside, xp):
    """c_in·ln(c_in/c_out) − c_in + c_out ≥ 0, from ln(1 + (c_in − c_out)/c_out) (concentrations in
    molecules per m³, each > 0)."""
    difference = inside - outside
    return inside * xp.log1p(difference / outside) - difference


def convection_heat(q, laplace_pa, inside, outside, bath, kT, xp):
    """The convective channel's dissipation (k_BT/s), amendment 2 §A2.3's general form:
    (Q/k_BT)·Δp_L + Q·Σ_s mixing(c_in, c_out) + Q·(c_ext − Σ_s c_out), with the concentrations in
    molecules per m³ (so R_gas·T·c is k_BT times them) and `bath` the held c_ext."""
    return q * laplace_pa / kT + q * xp.sum(mixing(inside, outside, xp), axis=-1) + q * (
        bath - xp.sum(outside, axis=-1)
    )


def diffusion_flux(r, h_m, diffusivity, inside, outside):
    """J_s,diff = G_D(r)·D_s·(c_s,in − c_s,out) (molecules/s, out of the lumen positive), with r
    broadcast against the species' last axis."""
    return conductance(r, h_m) * diffusivity * (inside - outside)


def diffusion_heat(flux, inside, outside, xp):
    """Σ_s J_s,diff·ln(c_s,in/c_s,out) ≥ 0 (k_BT/s), each term's sign its flux's."""
    return xp.sum(flux * xp.log(inside / outside), axis=-1)


def edge_energy(r, gamma, kT):
    """The open pore's edge, 2πrΓ/k_BT (k_BT); 0 at r = 0, a closed vesicle."""
    return 2.0 * math.pi * r * gamma / kT


# -- the bookings at an opening and a reseal (host floats; the module docstring's local forms)
def elastic_energy(alpha, area_ref, modulus, kT):
    """F_el = ½K·A_ref·max(0, α)²/k_BT (area elasticity's, on the host)."""
    a = max(0.0, alpha)
    return 0.5 * modulus * area_ref * a * a / kT


def settle_heat(sigma, gamma, r0, r_c, alpha_closed, area_ref, log_sites, modulus, kT):
    """q_settle = −(F_cont(n, V, r_0) − [F_cont(n, V, closed) + ΔF_open]) (k_BT), with ΔF_open =
    σ_β/σ − ln(A_ref·n_s), σ_β = πΓ²/k_BT and σ = K·α_closed: where α(r_0) = α_closed − πr_0²/A_ref
    ≥ 0, πσ(r_0 − r_c)²/k_BT − ln(A_ref·n_s) − Kπ²r_0⁴/(2A_ref·k_BT), the definition exactly in
    real arithmetic and without its cancellation (r_c = Γ/σ, and r_0 − r_c is exact in binary64);
    otherwise the definition's own terms, the elastic energy then all released."""
    if alpha_closed - math.pi * r0 * r0 / area_ref >= 0.0:
        return (math.pi * sigma * (r0 - r_c) ** 2 / kT - log_sites
                - modulus * math.pi**2 * r0**4 / (2.0 * area_ref * kT))  # fmt: skip
    delta_open = math.pi * gamma * gamma / (kT * sigma) - log_sites
    change = edge_energy(r0, gamma, kT) - elastic_energy(alpha_closed, area_ref, modulus, kT)
    return delta_open - change


def reseal_heat(r, gamma, alpha_open, area_ref, modulus, kT):
    """q_reseal = −(F_cont(closed) − F_cont(r)) at fixed counts and V (k_BT): the edge 2πrΓ/k_BT
    less the elastic rise as the pore's area returns to the membrane, α_closed = α_r + πr²/A_ref;
    where both are positive, ½Kπr²(α_closed + α_r)/k_BT, without cancellation."""
    hole = math.pi * r * r / area_ref
    alpha_closed = alpha_open + hole
    if alpha_open >= 0.0:
        rise = 0.5 * modulus * math.pi * r * r * (alpha_closed + alpha_open) / kT
    else:
        rise = elastic_energy(alpha_closed, area_ref, modulus, kT)
    return edge_energy(r, gamma, kT) - rise


FORMULAS = {
    "state": "the pore's radius r while open (none closed), with A_proj = 4 pi R^2 - pi r^2",
    "F_edge": "2 pi r Gamma / k_BT, Gamma the pore law's gamma_N",
    "radius": "(2 eta_m + C eta_s r) dr/dt = sigma r - Gamma (Ryham et al. 2011, Eq. 1)",
    "leak": "Q = r^3 Delta p_L / (3 eta_s), Delta p_L = 2 sigma / R; dV/dt = J_w - Q",
    "species": "out of the lumen: Q c_s,in + G_D(r) D_s (c_s,in - c_s,out), G_D = [h_m/(pi r^2) + "
    "1/(2r)]^-1, to the held bath place with its reservoir work",
    "heat": "friction 2 pi (sigma r - Gamma)^2 / ((2 eta_m + C eta_s r) k_BT); convection "
    "(Q/k_BT)[Delta p_L + R T sum_s (c_in ln(c_in/c_out) - c_in + c_out) + R T (c_ext - sum_s "
    "c_out)]; diffusion sum_s J_s,diff ln(c_in/c_out); each >= 0",
    "opening": "at H = E_k: r_0 = Gamma/sigma + (k_BT/(pi sigma))^(1/2); q_open = -dF_open; "
    "q_settle = -(F(r_0) - [F(closed) + dF_open]); H frozen at E_k while open",
    "reseal": "the first strict downward crossing of r_min after the pore was above it; q_reseal "
    "= -(F(closed) - F(r)); c <- c + 1, E_c = -ln u(7, key, c), H <- 0",
    "burst": "r = R/2, upward: the release from the open state, cause pore",
    "domain": "Re = rho Q/(pi r eta_s) <= Re_max; a pore back below r_0 before arming stops the "
    "run outside_domain",
}

LAW = law_registry.BUILTIN.register(
    AssemblyMechanics(
        "cells.assembly_mechanics.pore_episode@1",
        host=MODEL_ID,
        provenance="cited",
        source=Citation(
            "docs/VESICLE_PORES_PHASE_B_LAWS.md §5.3 and §6-§10, tagged fr39-phase-b-laws-2026-"
            "11-28, with its amendments 1-3 of 29 November 2026 (D430, D432); Ryham, Berezovik and "
            "Cohen (2011), Biophys J 101:2929, Eq. 1 and Appendix A; Karatekin et al. (2003), "
            "Biophys J 84:1734, Eqs. 3 and 4; Idiart and Levin (2004), Phys Rev E 69:061922, Eqs. "
            "5 and 7; Sahu and Zwolak (2019), Rev Mod Phys, Eq. 4",
            "an open pore of radius r on a tense spherical vesicle: the edge against the tension "
            "with membrane and aqueous friction, Laplace-driven leak-out through the hole, each "
            "species' convection and diffusion through it, resealing at r_min, bursting at R/2",
            "no numbers taken: C, eta_s, h_m, r_min, rho, Re_max and each D_s are the world's, "
            "each with its provenance; Gamma, eta_298 and E_A are the pore law's",
            (
                "one pore at a time; H frozen while it is open",
                "the hole is not selective: only the Laplace pressure drives flow through it",
                "a low Reynolds number (Re <= Re_max); a thin hole (r < R/2)",
                "the lumen an ideal dilute solution against held baths",
            ),
            (
                CitedWork(
                    ("R. Ryham", "I. Berezovik", "F. S. Cohen"),
                    2011,
                    "Aqueous viscosity is the primary source of friction in lipidic pore dynamics",
                    doi="10.1016/j.bpj.2011.11.009",
                ),
                CitedWork(
                    ("E. Karatekin", "O. Sandre", "H. Guitouni", "N. Borghi", "P.-H. Puech",
                     "F. Brochard-Wyart"),  # fmt: skip
                    2003,
                    "Cascades of transient pores in giant vesicles: line tension and transport",
                    doi="10.1016/S0006-3495(03)74981-9",
                ),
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
        role="episode",
        reads=("the pore's radius r, a coordinate while open", "the vesicle's tension and radius",
               "each lumen species' count and its bath's held concentration",
               "the pore law's line tension and membrane viscosity"),  # fmt: skip
        data=KEYS,
        parse_data=parse_data,
        data_to_dict=data_to_dict,
        energy=edge_energy,
        formulas=FORMULAS,
    )
)
assert LAW.law_id == PORE_EPISODE
