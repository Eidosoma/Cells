"""cells.cycle.nak_atp_mass_action_nonnegative@1: the Na/K-ATPase on maintained pools, closed to zero.

FR-59 landing 2 (docs/EMPTY_POOL_TRANSPORT_DESIGN.md §3.1, §4.1): the same factored 3 Na out /
2 K in ATPase on maintained metabolic pools as cells.cycle.nak_atp_mass_action_positive@1, written
in its one-way rates so the cancelled singular factors c_Na,i^-3 and c_K,o^-2 leave the expression
and the rate stays finite and smooth on the closed domain c >= 0 for all four ion rows:

    Lambda = (ADP * Pi / (1000 mM * ATP)) * exp((delta_g0 - F * V) / (R * T)),
    S_ATP  = ATP / (K_ATP + ATP),
    J+     = k * a * S_ATP * (c_Na,i^3 / (K_Na^3 + c_Na,i^3)) * (c_K,o^2 / (K_K^2 + c_K,o^2)),
    J-     = k * a * S_ATP * Lambda * (c_Na,o^3 / (K_Na^3 + c_Na,i^3))
                                    * (c_K,i^2 / (K_K^2 + c_K,o^2)),
    J      = J+ - J-.

On the positive interior (all four ion concentrations > 0) this equals
cells.cycle.nak_atp_mass_action_positive@1 to rounding; when any of the four ion rows is 0, J+ and
J- take the exact one-sided limit, J stays finite and smooth, and cycle_free_energy_J_mol is NaN
(no finite electrochemical affinity exists at c = 0). No |affinity / RT| cap applies because no
affinity enters the rate.

Inert law module (docs/CORE_SEAMS_DESIGN.md §8.2): declares LAW on
cells.model.resolved_pump_tissue@3 and registers nothing at import. Pure functions in the xp style;
no concentration floor, clipping or state repair.
"""

from typing import Any, NamedTuple

import jax.numpy as jnp

from cells.laws.cycles.forms import CycleForm, Parameter, Saturation
from cells.laws.electrochemistry import F, R
from cells.modules import Citation, CycleLaw

LAW_ID = "cells.cycle.nak_atp_mass_action_nonnegative@1"
MAINTAINED_FUEL_ID = "cells.fuel_kind.maintained_chemical_reservoirs@1"
SODIUM_PER_CYCLE = -3
POTASSIUM_PER_CYCLE = 2
TEMPERATURE_DOMAIN_K = (200.0, 400.0)
MAX_ABS_VOLTAGE_OVER_RT = 1600.0
STANDARD_STATE_mM = 1000.0


class Parameters(NamedTuple):
    """Numeric pytree; every leaf broadcasts over [..., membrane_slot].

    Matches nak_atp_mass_action_positive.Parameters field for field: capacity in fmol cycles/s,
    pools and Km in mM, delta_g0 in J/mol cycles.
    """

    capacity_fmol_s: Any
    atp_mM: Any
    adp_mM: Any
    pi_mM: Any
    km_na_mM: Any
    km_k_mM: Any
    km_atp_mM: Any
    delta_g0_J_mol: Any


class Rates(NamedTuple):
    cycles_fmol_s: Any
    cycle_free_energy_J_mol: Any
    chemical_drive_J_mol: Any


class OneWayRates(NamedTuple):
    forward_fmol_s: Any
    backward_fmol_s: Any


class MaterialSlopes(NamedTuple):
    """Nonnegative partial depletion slopes |nu_r * dJ / dc_r| in (fmol/s)/mM = pL/s per ion row."""

    na_inside_pL_s: Any
    na_outside_pL_s: Any
    k_inside_pL_s: Any
    k_outside_pL_s: Any


CYCLE = CycleForm(
    kinetics="factored",
    roles=(("sodium", 1), ("potassium", 1), ("ATP", None), ("ADP", None), ("Pi", None)),
    rows=(
        ("sodium", "N"),
        ("sodium", "P"),
        ("potassium", "N"),
        ("potassium", "P"),
        ("ATP", "N"),
        ("ADP", "N"),
        ("Pi", "N"),
    ),
    modes=(("cycle", (-3, 3, 2, -2, -1, 1, 1)),),
    parameters=(
        Parameter("km_na_mM", "mM", positive=True),
        Parameter("km_k_mM", "mM", positive=True),
        Parameter("km_atp_mM", "mM", positive=True),
    ),
    fuel_roles=("ATP", "ADP", "Pi"),
    saturation=(
        (
            Saturation(("sodium", "N"), "km_na_mM", 3),
            Saturation(("potassium", "P"), "km_k_mM", 2),
            Saturation(("ATP", "N"), "km_atp_mM", 1),
        ),
    ),
    temperature_K=TEMPERATURE_DOMAIN_K,
)


def chemical_drive(parameters, temperature_K, *, xp=jnp):
    """Free energy of forward hydrolysis with the explicit 1 M standard state (J/mol)."""
    p = parameters
    return p.delta_g0_J_mol + R * temperature_K * (
        xp.log(p.adp_mM) + xp.log(p.pi_mM) - xp.log(p.atp_mM) - xp.log(STANDARD_STATE_mM)
    )


def _scaled_parts(
    na_inside_mM, na_outside_mM, k_inside_mM, k_outside_mM, voltage_V, temperature_K, parameters,
    availability, *, xp,
):
    p = parameters
    rt = R * temperature_K
    drive = chemical_drive(p, temperature_K, xp=xp)
    exp_arg = (drive - F * voltage_V) / rt
    m_atp = xp.maximum(p.km_atp_mM, p.atp_mM)
    sat_atp = (p.atp_mM / m_atp) / (p.km_atp_mM / m_atp + p.atp_mM / m_atp)
    m_na = xp.maximum(p.km_na_mM, na_inside_mM)
    r_na_km = p.km_na_mM / m_na
    r_na_in = na_inside_mM / m_na
    denom_na = r_na_km * r_na_km * r_na_km + r_na_in * r_na_in * r_na_in
    m_k = xp.maximum(p.km_k_mM, k_outside_mM)
    r_k_km = p.km_k_mM / m_k
    r_k_out = k_outside_mM / m_k
    denom_k = r_k_km * r_k_km + r_k_out * r_k_out
    sat_na_fwd = (r_na_in * r_na_in * r_na_in) / denom_na
    sat_k_fwd = (r_k_out * r_k_out) / denom_k
    enabled = (p.capacity_fmol_s > 0) & (availability > 0)
    prefactor = xp.where(enabled, p.capacity_fmol_s * availability * sat_atp, 0.0)
    j_plus = xp.where(enabled, prefactor * sat_na_fwd * sat_k_fwd, 0.0)
    has_rev = enabled & (na_outside_mM > 0) & (k_inside_mM > 0)
    na_ratio = na_outside_mM / m_na
    k_ratio = k_inside_mM / m_k
    extreme = (xp.abs(exp_arg) > 200.0) | (na_ratio > 1e20) | (k_ratio > 1e20)
    safe_exp = xp.where(extreme, 0.0, exp_arg)
    safe_na_ratio = xp.where(extreme, 0.0, na_ratio)
    safe_k_ratio = xp.where(extreme, 0.0, k_ratio)
    direct_minus = (
        prefactor
        * xp.exp(safe_exp)
        * ((safe_na_ratio * safe_na_ratio * safe_na_ratio) / denom_na)
        * ((safe_k_ratio * safe_k_ratio) / denom_k)
    )
    safe_prefactor = xp.where(has_rev, prefactor, 1.0)
    safe_na_out = xp.where(has_rev, na_outside_mM, 1.0)
    safe_k_in = xp.where(has_rev, k_inside_mM, 1.0)
    log_minus = (
        xp.log(safe_prefactor)
        + exp_arg
        + 3.0 * (xp.log(safe_na_out) - xp.log(m_na))
        - xp.log(denom_na)
        + 2.0 * (xp.log(safe_k_in) - xp.log(m_k))
        - xp.log(denom_k)
    )
    log_space_minus = xp.where(has_rev, xp.exp(xp.where(has_rev & extreme, log_minus, 0.0)), 0.0)
    j_minus = xp.where(has_rev, xp.where(extreme, log_space_minus, direct_minus), 0.0)
    return (
        drive,
        rt,
        prefactor,
        m_na,
        r_na_km,
        r_na_in,
        denom_na,
        sat_na_fwd,
        m_k,
        r_k_km,
        r_k_out,
        denom_k,
        sat_k_fwd,
        j_plus,
        j_minus,
    )


def one_way_rates(
    na_inside_mM,
    na_outside_mM,
    k_inside_mM,
    k_outside_mM,
    voltage_V,
    temperature_K,
    parameters,
    availability,
    *,
    xp=jnp,
):
    """Nonnegative one-way cycle rates (J+, J-) in fmol/s on the closed domain c >= 0."""
    parts = _scaled_parts(
        na_inside_mM,
        na_outside_mM,
        k_inside_mM,
        k_outside_mM,
        voltage_V,
        temperature_K,
        parameters,
        availability,
        xp=xp,
    )
    return OneWayRates(parts[13], parts[14])


def kinetics(
    na_inside_mM,
    na_outside_mM,
    k_inside_mM,
    k_outside_mM,
    voltage_V,
    temperature_K,
    parameters,
    availability,
    *,
    xp=jnp,
):
    """Signed cycle rate and energies on c >= 0, from the four ion concentrations and voltage V.

    voltage_V is phi_in - phi_out (V). On the positive interior all outputs match
    cells.cycle.nak_atp_mass_action_positive@1 to rounding; near stall (|dG / RT| < 1 with all
    four ion rows > 0) expm1 avoids catastrophic cancellation in J+ - J-. At any zero ion row,
    cycles_fmol_s is the exact one-sided limit and cycle_free_energy_J_mol is NaN.
    """
    parts = _scaled_parts(
        na_inside_mM,
        na_outside_mM,
        k_inside_mM,
        k_outside_mM,
        voltage_V,
        temperature_K,
        parameters,
        availability,
        xp=xp,
    )
    drive, rt, j_plus, j_minus = parts[0], parts[1], parts[13], parts[14]
    all_pos = (
        (na_inside_mM > 0) & (na_outside_mM > 0) & (k_inside_mM > 0) & (k_outside_mM > 0)
    )
    s_na_i = xp.where(all_pos, na_inside_mM, 1.0)
    s_na_o = xp.where(all_pos, na_outside_mM, 1.0)
    s_k_i = xp.where(all_pos, k_inside_mM, 1.0)
    s_k_o = xp.where(all_pos, k_outside_mM, 1.0)
    energy_pos = (
        drive
        + rt * (3.0 * (xp.log(s_na_o) - xp.log(s_na_i)) + 2.0 * (xp.log(s_k_i) - xp.log(s_k_o)))
        - F * voltage_V
    )
    energy = xp.where(all_pos, energy_pos, xp.nan)
    a = xp.where(all_pos, energy_pos / rt, 0.0)
    near_stall = all_pos & (xp.abs(a) < 1.0)
    safe_a = xp.where(near_stall, a, 0.0)
    stall_cycles = xp.where(
        safe_a <= 0.0, -j_plus * xp.expm1(safe_a), j_minus * xp.expm1(-safe_a)
    )
    cycles = xp.where(near_stall, stall_cycles, j_plus - j_minus)
    return Rates(cycles, energy, drive)


def material_slopes(
    na_inside_mM,
    na_outside_mM,
    k_inside_mM,
    k_outside_mM,
    voltage_V,
    temperature_K,
    parameters,
    availability,
    *,
    xp=jnp,
):
    """Nonnegative per-row depletion slopes |nu_r * dJ / dc_r| in (fmol/s)/mM = pL/s.

    Dividing each field by its compartment volume (pL) gives the material relaxation rate L_r (1/s)
    used by @3's empty-row step bound dt * L <= 1. Every slope is finite and nonnegative on c >= 0
    and vanishes smoothly where its own concentration is 0.
    """
    (
        _,
        _,
        prefactor,
        m_na,
        r_na_km,
        r_na_in,
        denom_na,
        sat_na_fwd,
        m_k,
        r_k_km,
        r_k_out,
        denom_k,
        sat_k_fwd,
        _,
        j_minus,
    ) = _scaled_parts(
        na_inside_mM,
        na_outside_mM,
        k_inside_mM,
        k_outside_mM,
        voltage_V,
        temperature_K,
        parameters,
        availability,
        xp=xp,
    )
    # dJ / d(na_in) = (3 * na_in^2 / (K_Na^3 + na_in^3)) * (prefactor * sat_k_fwd * K_Na^3/(...) + J-)
    s_na = 3.0 * (r_na_in * r_na_in) / (m_na * denom_na)
    r_na = (r_na_km * r_na_km * r_na_km) / denom_na
    d_na_in = s_na * (prefactor * sat_k_fwd * r_na + j_minus)
    # |dJ / d(na_out)| = 3 * J- / na_out (0 at na_out = 0 since J- ~ na_out^3).
    d_na_out = xp.where(
        na_outside_mM > 0, 3.0 * j_minus / xp.where(na_outside_mM > 0, na_outside_mM, 1.0), 0.0
    )
    # |dJ / d(k_in)| = 2 * J- / k_in (0 at k_in = 0 since J- ~ k_in^2).
    d_k_in = xp.where(
        k_inside_mM > 0, 2.0 * j_minus / xp.where(k_inside_mM > 0, k_inside_mM, 1.0), 0.0
    )
    # dJ / d(k_out) = (2 * k_out / (K_K^2 + k_out^2)) * (prefactor * sat_na_fwd * K_K^2/(...) + J-)
    s_k = 2.0 * r_k_out / (m_k * denom_k)
    r_k = (r_k_km * r_k_km) / denom_k
    d_k_out = s_k * (prefactor * sat_na_fwd * r_k + j_minus)
    return MaterialSlopes(
        abs(SODIUM_PER_CYCLE) * d_na_in,
        abs(SODIUM_PER_CYCLE) * d_na_out,
        abs(POTASSIUM_PER_CYCLE) * d_k_in,
        abs(POTASSIUM_PER_CYCLE) * d_k_out,
    )


def domain_valid(
    na_inside_mM,
    na_outside_mM,
    k_inside_mM,
    k_outside_mM,
    voltage_V,
    temperature_K,
    parameters,
    availability,
    *,
    xp=jnp,
):
    """Per-route validity predicate on the closed ion domain c >= 0; no repair."""
    p = parameters

    def positive(value):
        return xp.isfinite(value) & (value > 0)

    def nonnegative(value):
        return xp.isfinite(value) & (value >= 0)

    valid = (
        nonnegative(na_inside_mM)
        & nonnegative(na_outside_mM)
        & nonnegative(k_inside_mM)
        & nonnegative(k_outside_mM)
    )
    fields = [xp.where(nonnegative(p.capacity_fmol_s), p.capacity_fmol_s, 0.0)]
    valid = valid & nonnegative(p.capacity_fmol_s)
    for value in p[1:-1]:
        ok = positive(value)
        valid = valid & ok
        fields.append(xp.where(ok, value, 1.0))
    dg_ok = xp.isfinite(p.delta_g0_J_mol)
    valid = valid & dg_ok
    fields.append(xp.where(dg_ok, p.delta_g0_J_mol, 0.0))
    safe = Parameters(*fields)
    temp_ok = (
        xp.isfinite(temperature_K)
        & (temperature_K >= TEMPERATURE_DOMAIN_K[0])
        & (temperature_K <= TEMPERATURE_DOMAIN_K[1])
    )
    safe_temp = xp.where(temp_ok, temperature_K, 298.15)
    rt = R * safe_temp
    valid = valid & temp_ok
    avail_ok = xp.isfinite(availability) & (availability >= 0) & (availability <= 1)
    valid = valid & avail_ok
    safe_avail = xp.where(avail_ok, availability, 0.0)
    v_scaled = F * voltage_V / rt
    v_ok = xp.isfinite(voltage_V) & xp.isfinite(v_scaled) & (xp.abs(v_scaled) <= MAX_ABS_VOLTAGE_OVER_RT)
    valid = valid & v_ok
    safe_v = xp.where(v_ok, voltage_V, 0.0)
    safe_na_i = xp.where(nonnegative(na_inside_mM), na_inside_mM, 0.0)
    safe_na_o = xp.where(nonnegative(na_outside_mM), na_outside_mM, 0.0)
    safe_k_i = xp.where(nonnegative(k_inside_mM), k_inside_mM, 0.0)
    safe_k_o = xp.where(nonnegative(k_outside_mM), k_outside_mM, 0.0)
    one_way = one_way_rates(
        safe_na_i, safe_na_o, safe_k_i, safe_k_o, safe_v, safe_temp, safe, safe_avail, xp=xp
    )
    drive = chemical_drive(safe, safe_temp, xp=xp)
    return (
        valid
        & xp.isfinite(drive)
        & xp.isfinite(one_way.forward_fmol_s)
        & xp.isfinite(one_way.backward_fmol_s)
    )


LAW = CycleLaw(
    LAW_ID,
    (("sodium", SODIUM_PER_CYCLE), ("potassium", POTASSIUM_PER_CYCLE)),
    (MAINTAINED_FUEL_ID,),
    kinetics,
    domain_valid,
    cycle=CYCLE,
    host="cells.model.resolved_pump_tissue@3",
    provenance="cited",
    source=Citation(
        "Cells Na/K-ATPase mass-action cycle closed to zero ion concentrations",
        "src/cells/laws/pumps/nak_atp_mass_action_positive.py, "
        "docs/KINETIC_PUMP_PROCESS.md, and docs/EMPTY_POOL_TRANSPORT_DESIGN.md §3.1, §4.1",
        "no numbers taken: the law is a form, its parameters a definition's values",
        (
            "same factored mass-action law as cells.cycle.nak_atp_mass_action_positive@1 on the "
            "positive interior, written in its one-way rates J+ and J- from the four ion "
            "concentrations and membrane voltage so the closed domain c >= 0 stays finite without "
            "an |affinity / RT| cap",
        ),
    ),
)
