"""Operator cells.operator.volume_surface_exchange@1: volume <-> surface exchange (FR-69).

Design specification: docs/FR69_VOLUME_SURFACE_EXCHANGE_DESIGN.md (D142).

Models neutral solute binding/unbinding between finite @3 bulk compartments (active cells or
finite non-reservoir extracellular nodes) and a connected graph of finite-area membrane patches,
coupled with symmetric area-weighted lateral diffusion across shared surface edges (including
unequal-area face-to-rim joins and nonnegative cotangent weights from Delaunay 3-D triangulated
cell meshes):

* Physical units matching cells.model.resolved_pump_composite@1:
  - Bulk and surface inventories: fmol.
  - Bulk volumes in @3: V_pL (pL), converted via V_um3 = 1000 * V_pL (1 pL = 1000 um^3).
  - Patch areas A_p > 0 (um^2), areal densities sigma_p = n_p / A_p (fmol/um^2).
  - Local bulk concentrations c_b = n_b / V_um3 (1 fmol/um^3 = 1000 mM; c_b_mM = 1000 * c_b).
  - Binding rate constants k_on >= 0 (um/s), k_off >= 0 (1/s), either both > 0 (reversible
    passive binding with detailed-balance standard potential mu0_surf = RT ln(1000 k_off / k_on)
    relative to @3's 1 mM = 1 fmol/pL reference) or both == 0 (pure lateral transport). Optional
    per-patch kinetic scale m_p >= 0 scales k_on and k_off identically so K_eq = k_on / k_off is
    uniform across every connected surface cycle (Wegscheider closure).
  - Lateral diffusivity D_lat >= 0 (um^2/s); edge conductance w_pq = L_pq / d_pq (or cotangent
    weight w_pq >= 0).
* Equations:
  - Binding flux (positive bulk -> surface): J_p = m_p (k_on c_{b(p)} - k_off sigma_p),
    transferring R_p = A_p J_p (fmol/s) with equal-and-opposite bulk and surface increments.
  - Lateral edge flux (positive patch_a -> patch_b): F_e = D_lat w_e (sigma_a - sigma_b) (fmol/s).
    Uniform surface density sigma_p == sigma_0 produces identically zero lateral flux across
    unequal-area face-to-rim joins.
* Integrator and exact discrete 2nd law:
  - Strang-split half-steps (SPLIT = True, RK4 = "split", h = dt / 2) via SSPRK(3,3) over the
    sparse patch/edge graph (O(S (P + E)) per half-step).
  - Unidirectional diagonal exit-rate stability bound h * L_max <= THETA = 0.5 (dt * L_max <= 1),
    checked both statically at bind_check_steps and dynamically in every half_step.
  - Under h * L_max <= 0.5, the forward-Euler operator I + h L is a nonnegative detailed-balance
    stochastic matrix with diagonal >= 0.5, so every SSPRK(3,3) stage preserves surface
    nonnegativity (including from exact zero initial surface inventory), strict bulk positivity
    (>= 0.5 n_bulk), and exact discrete free-energy monotonicity dH = -dG >= 0 by Jensen's
    inequality.
  - Passive heat dH = -dG is booked into vse_dissipated_energy_pJ (HEAT_FIELDS) with zero silent
    clamping and fail-closed rounding guard dH >= -PASSIVE_HEAT_TOL_PJ (-1e-12 pJ), closing @3's
    energy ledger to machine precision alongside Knuth TwoSum bulk+surface material and moiety
    ledgers.
* Execution scope (v1): CPU FP64 only (explicit GPU refusal), fixed bulk volumes and patch
  geometry (CONFLICTS_VIEW), neutral @3-impermeant species, zero edits to pump_composite.py or
  surface_pump_v3.py (D148 0-ULP static-absence invariance).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType, SimpleNamespace
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from cells.definitions.spec_values import identifier
from cells.definitions.specs import ConfigError, _fields
from cells.laws.electrochemistry import R as R_GAS
from cells.models import surface_pump as first
from cells.numerics.compensated_sum import (
    OUTSIDE_PAIR_KEY,
    add_outside_term,
    add_total_term,
    compensated_axis_pair,
    compensated_axis_sum,
    pair_add,
)
from cells.numerics.species_sums import entity_sum, species_sum
from cells.operators import species_common as common
from cells.operators.contract import Operator
from cells.operators.species_turnover import set_rows
from cells.records.volume_surface_replay import MeshPatchGraph, triangulated_mesh_patch_graph
from cells.registry import species_registry

LAW_ID = "cells.operator.volume_surface_exchange@1"
STEP_ID = "ssprk33_conservative_volume_surface_half_steps@1"

UM3_PER_PL = 1000.0  # Exact: 1 pL = 1e-15 m^3 = 1000 um^3.
THETA = 0.5  # Unidirectional SSP stage bound h * L_max <= 0.5 (dt * L_max <= 1.0).
PASSIVE_HEAT_TOL_PJ = 1e-12  # Explicit fail-closed rounding guard on passive half-step heat.
MATERIAL_FLOOR_FMOL = 1e-15  # Own ledger material/moiety absolute floor (fmol).
BULK_CELL, BULK_OUTSIDE = 0, 1
_NORMAL_MIN = float(np.finfo(np.float64).tiny)  # 2^-1022 (~2.225e-308), XLA:CPU DAZ/FTZ floor.
_NORMAL_MAX = float(np.finfo(np.float64).max)  # ~1.7976931348623157e+308.
_MAX_BULK_VOL_PL = _NORMAL_MAX / UM3_PER_PL  # Prevents 1000 * V_pL overflow.
_SCALE_LO = float(2.0**-900)  # Exact power-of-2 prescaling threshold for tiny sums (~1.18e-271).
_SCALE_HI = float(2.0**1000)  # Exact power-of-2 prescaling threshold for huge sums (~1.07e+301).
_POW2_UP = float(2.0**100)  # Exact +100-bit exponent lift (0-ULP exact on normal float64).
_POW2_UP_INV = float(2.0**-100)
_POW2_DN = float(2.0**-20)  # Exact -20-bit exponent headroom below DBL_MAX (0-ULP exact).
_POW2_DN_INV = float(2.0**20)

CHARGED_LIMIT = (
    ": charged bulk-surface adsorption requires surface electrostatics / double-layer work, "
    "which version 1 defers"
)

REFUSED_PARTNERS = MappingProxyType(
    {
        "cells.operator.scheduled_cell_replacement@1": (
            "replaces cell contents without resetting connected surface patch inventories"
        ),
        "cells.operator.scheduled_cell_replacement@2": (
            "replaces cell contents without resetting connected surface patch inventories"
        ),
        "cells.operator.liquid_routing@1": (
            "routes finite bulk liquid without tracking coupled surface patch exchange"
        ),
        "cells.operator.continuum_field_exchange@1": (
            "stages finite outside nodes from a 3D continuum grid; refused beside "
            "volume-surface exchange in version 1"
        ),
        "cells.operator.neutral_arrival_labels@1": (
            "volume-surface exchange does not report arrival-time labels in version 1"
        ),
    }
)

STATE_AXES = {
    "vse_surface_increment_fmol": ["vse_species", "vse_patch"],
    "vse_bulk_to_surface_cell_fmol": ["species", "cell_slot"],
    "vse_bulk_to_surface_outside_fmol": ["species", "extracellular_slot"],
    "vse_binding_net_fmol": ["vse_species", "vse_patch"],
    "vse_lateral_net_fmol": ["vse_species", "vse_edge"],
    "vse_dissipated_energy_pJ": ["vse_species"],
    "vse_energy_magnitude_pJ": ["vse_species"],
}

LAYOUT_FIELDS = (
    "vse_species_rows",  # [S_vse] int64: indices on @3's species axis
    "vse_species_kon",  # [S_vse] float64: k_on (um/s)
    "vse_species_koff",  # [S_vse] float64: k_off (1/s)
    "vse_species_dlat",  # [S_vse] float64: D_lat (um^2/s)
    "vse_species_mu0_RT",  # [S_vse] float64: ln(1000 * k_off / k_on) where binding active, else 0
    "vse_patch_area_um2",  # [P] float64: patch area A_p > 0 (um^2)
    "vse_patch_binding_scale",  # [P] float64: kinetic scale m_p >= 0 (0 without bulk_node)
    "vse_patch_has_bulk",  # [P] bool: True iff patch declares an adjacent finite bulk_node
    "vse_patch_bulk_slot",  # [P] int64: index into unique bulk pools [0, U) (0 when ~has_bulk)
    "vse_bulk_kind",  # [U] int64: BULK_CELL (0) or BULK_OUTSIDE (1)
    "vse_bulk_node",  # [U] int64: slot index on cell or extracellular axis
    "vse_edge_a",  # [E] int64: patch_a index in [0, P)
    "vse_edge_b",  # [E] int64: patch_b index in [0, P)
    "vse_edge_conductance",  # [E] float64: dimensionless conductance w_e >= 0
    "vse_initial_amount_fmol",  # [S_vse, P] float64: initial surface inventory n_surf0 >= 0
    "vse_moiety_matrix",  # [S_vse, M] float64: positive integer moiety stoichiometry c_{s,m}
)

LEDGERS = ("volume_surface_material", "volume_surface_moiety")
LEDGER_DIAGNOSTICS = (
    "volume_surface_material_error_fmol",
    "volume_surface_moiety_error_fmol",
)
LEDGER_MESSAGE = "Volume-surface exchange accounting failed: "

READOUT_COLUMNS = (
    "vse_surface_amount_fmol",
    "vse_surface_density_fmol_per_um2",
    "vse_patch_area_um2",
    "vse_patch_bulk_volume_um3",
    "vse_binding_flux_fmol_per_um2_s",
    "vse_lateral_flux_fmol_per_s",
    "vse_binding_dissipation_rate_pJ_per_s",
    "vse_lateral_dissipation_rate_pJ_per_s",
    "vse_moiety_total_fmol",
)

OBSERVATION_AXES = MappingProxyType(
    {
        "vse_surface_amount_fmol": ("vse_species", "vse_patch"),
        "vse_surface_density_fmol_per_um2": ("vse_species", "vse_patch"),
        "vse_patch_area_um2": ("vse_patch",),
        "vse_patch_bulk_volume_um3": ("vse_patch",),
        "vse_binding_flux_fmol_per_um2_s": ("vse_species", "vse_patch"),
        "vse_lateral_flux_fmol_per_s": ("vse_species", "vse_edge"),
        "vse_binding_dissipation_rate_pJ_per_s": ("vse_species", "vse_patch"),
        "vse_lateral_dissipation_rate_pJ_per_s": ("vse_species", "vse_edge"),
        "vse_moiety_total_fmol": ("vse_moiety",),
    }
)

UNITS = MappingProxyType(
    {
        "vse_surface_density_fmol_per_um2": "fmol/um2",
        "vse_patch_area_um2": "um2",
        "vse_patch_bulk_volume_um3": "um3",
        "vse_binding_flux_fmol_per_um2_s": "fmol/(um2*s)",
        "vse_binding_dissipation_rate_pJ_per_s": "pJ/s",
        "vse_lateral_dissipation_rate_pJ_per_s": "pJ/s",
    }
)

RECORD_KINDS = MappingProxyType(
    {
        "vse_surface_increment_fmol": "amount",
        "vse_bulk_to_surface_cell_fmol": "cumulative",
        "vse_bulk_to_surface_outside_fmol": "cumulative",
        "vse_binding_net_fmol": "cumulative",
        "vse_lateral_net_fmol": "cumulative",
        "vse_dissipated_energy_pJ": "cumulative",
        "vse_energy_magnitude_pJ": "cumulative",
        "vse_surface_amount_fmol": "amount",
        "vse_surface_density_fmol_per_um2": "level",
        "vse_patch_area_um2": "level",
        "vse_patch_bulk_volume_um3": "level",
        "vse_binding_flux_fmol_per_um2_s": "rate",
        "vse_lateral_flux_fmol_per_s": "rate",
        "vse_binding_dissipation_rate_pJ_per_s": "rate",
        "vse_lateral_dissipation_rate_pJ_per_s": "rate",
        "vse_moiety_total_fmol": "amount",
    }
)

ORIENTATION = MappingProxyType(
    {
        "vse_binding_net_fmol": {
            "from": "bulk",
            "to": "surface",
            "says": (
                "positive for cumulative net solute transfer from the adjacent finite "
                "bulk volume onto the membrane patch"
            ),
        },
        "vse_binding_flux_fmol_per_um2_s": {
            "from": "bulk",
            "to": "surface",
            "says": (
                "positive for areal binding flux J = m (k_on c - k_off sigma) from the "
                "adjacent bulk volume onto the membrane patch"
            ),
        },
        "vse_lateral_net_fmol": {
            "from": "patch_a",
            "to": "patch_b",
            "says": (
                "positive for cumulative net lateral solute transfer from patch_a to "
                "patch_b across the shared edge"
            ),
        },
        "vse_lateral_flux_fmol_per_s": {
            "from": "patch_a",
            "to": "patch_b",
            "says": (
                "positive for lateral diffusive flux F = D_lat w (sigma_a - sigma_b) "
                "from patch_a to patch_b"
            ),
        },
    }
)

RECORD_REFERENCES = MappingProxyType({"vse_surface_increment_fmol": "vse_initial_amount_fmol"})


# ------------------------------------------------------------------ declaration dataclasses


@dataclass(frozen=True)
class ExchangeSpecies:
    identity: common.SpeciesIdentity
    moieties: tuple | None  # ((moiety_id, int_count), ...) or None (its own moiety)
    k_on_um_per_s: float
    k_off_per_s: float
    lateral_diffusivity_um2_per_s: float
    explicit_moieties: bool = False


@dataclass(frozen=True)
class SurfacePatch:
    id: str
    area_um2: float
    bulk_kind: str | None  # "cell", "outside", or None
    bulk_id: str | None
    initial_amounts_fmol: tuple  # ((species_id, amount_fmol), ...) in species declaration order
    binding_scale: float
    explicit_binding_scale: bool = False


@dataclass(frozen=True)
class SurfaceEdge:
    id: str
    patch_a: str
    patch_b: str
    conductance: float
    shared_edge_length_um: float | None = None
    center_distance_um: float | None = None


@dataclass(frozen=True)
class VolumeSurfaceDeclaration:
    law: str
    species: tuple  # (ExchangeSpecies, ...)
    patches: tuple  # (SurfacePatch, ...)
    edges: tuple  # (SurfaceEdge, ...)


# ------------------------------------------------------------------ parsing helpers


def _fields_opt(value, required, name, *, optional=()):
    if not isinstance(value, dict):
        raise ConfigError(f"{name} must be an object")
    allowed = set(required) | set(optional)
    missing = set(required) - value.keys()
    unknown = value.keys() - allowed
    if missing or unknown:
        raise ConfigError(
            f"{name}: missing={sorted(missing, key=str)}, unknown={sorted(unknown, key=str)}"
        )
    return value


def _number(value, what, *, low=None, strict=False) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ConfigError(f"{LAW_ID}: {what} must be a finite number")
    out = float(value)
    if low is not None and (out <= low if strict else out < low):
        op = ">" if strict else ">="
        raise ConfigError(f"{LAW_ID}: {what} must be {op} {low}, got {out}")
    return out


def _parse_moieties(raw, species_name: str):
    if raw is None:
        return None
    if not isinstance(raw, dict) or not raw:
        raise ConfigError(
            f"{LAW_ID}: species {species_name!r} moieties must be null or a non-empty object "
            "of positive integer counts"
        )
    out = []
    for moiety, count in raw.items():
        if type(count) is not int or count < 1:
            raise ConfigError(
                f"{LAW_ID}: species {species_name!r} moiety {moiety!r} count must be a positive int"
            )
        out.append((identifier(moiety), count))
    return tuple(out)


def moiety_table(declaration: VolumeSurfaceDeclaration) -> tuple[tuple[str, ...], np.ndarray]:
    """Return ``(moiety_ids, matrix [S_vse, M])`` of declared species moieties in order."""
    moiety_ids: list[str] = []
    per_species: list[dict[str, int]] = []
    for sp in declaration.species:
        counts = {sp.identity.id: 1} if sp.moieties is None else dict(sp.moieties)
        per_species.append(counts)
        for mid in counts:
            if mid not in moiety_ids:
                moiety_ids.append(mid)
    mat = np.zeros((len(declaration.species), len(moiety_ids)), dtype=np.float64)
    idx_by_id = {mid: j for j, mid in enumerate(moiety_ids)}
    for i, counts in enumerate(per_species):
        for mid, cnt in counts.items():
            mat[i, idx_by_id[mid]] = float(cnt)
    return tuple(moiety_ids), mat


def unique_bulk_nodes(declaration: VolumeSurfaceDeclaration) -> tuple[tuple[str, str], ...]:
    """Ordered unique ``(bulk_kind, bulk_id)`` pairs referenced by patches."""
    seen: list[tuple[str, str]] = []
    for patch in declaration.patches:
        if patch.bulk_kind is not None and patch.bulk_id is not None:
            key = (patch.bulk_kind, patch.bulk_id)
            if key not in seen:
                seen.append(key)
    return tuple(seen)


def parse_declaration(raw, base) -> VolumeSurfaceDeclaration:
    _fields(raw, {"law", "species", "patches", "edges"}, f"{LAW_ID} declaration")
    if raw["law"] != LAW_ID:
        raise ConfigError(f"Volume-surface exchange requires law {LAW_ID}")

    raw_species = raw["species"]
    if type(raw_species) is not list or not raw_species:
        raise ConfigError(f"{LAW_ID} declares its species in a non-empty list")

    ident_entries = []
    parsed_species_meta = []
    for entry in raw_species:
        _fields_opt(
            entry,
            {
                "id",
                "catalogue",
                "evidence",
                "k_on_um_per_s",
                "k_off_per_s",
                "lateral_diffusivity_um2_per_s",
            },
            f"{LAW_ID} species entry",
            optional={"moieties"},
        )
        sid = identifier(entry["id"])
        kon = _number(entry["k_on_um_per_s"], f"species {sid!r} k_on_um_per_s", low=0.0)
        koff = _number(entry["k_off_per_s"], f"species {sid!r} k_off_per_s", low=0.0)
        if (kon == 0.0) != (koff == 0.0):
            raise ConfigError(
                f"{LAW_ID}: species {sid!r} detailed-balance binding requires both k_on_um_per_s "
                f"and k_off_per_s to be > 0 (reversible) or both == 0 (lateral-only); got "
                f"k_on={kon}, k_off={koff}"
            )
        dlat = _number(
            entry["lateral_diffusivity_um2_per_s"],
            f"species {sid!r} lateral_diffusivity_um2_per_s",
            low=0.0,
        )
        explicit_m = "moieties" in entry
        moieties = _parse_moieties(entry.get("moieties"), sid)
        ident_entries.append({k: entry[k] for k in ("id", "catalogue", "evidence")})
        parsed_species_meta.append((moieties, kon, koff, dlat, explicit_m))

    identities = common.parse_species(
        ident_entries, base, LAW_ID, charged=False, limit=CHARGED_LIMIT
    )
    species = tuple(
        ExchangeSpecies(ident, moieties, kon, koff, dlat, explicit_m)
        for ident, (moieties, kon, koff, dlat, explicit_m) in zip(
            identities, parsed_species_meta, strict=True
        )
    )
    species_ids = [s.identity.id for s in species]
    species_set = set(species_ids)

    raw_patches = raw["patches"]
    if type(raw_patches) is not list or not raw_patches:
        raise ConfigError(f"{LAW_ID} declares its patches in a non-empty list")

    m = base.model
    cells = {c.id: c for c in m.cells}
    outside = {c.id: c for c in m.extracellular}
    patches = []
    seen_patches = set()

    for entry in raw_patches:
        _fields_opt(
            entry,
            {"id", "area_um2", "bulk_node", "initial_amounts_fmol"},
            f"{LAW_ID} patch entry",
            optional={"binding_scale"},
        )
        pid = identifier(entry["id"])
        if pid in seen_patches:
            raise ConfigError(f"{LAW_ID}: patch {pid!r} is declared twice")
        seen_patches.add(pid)
        area = _number(entry["area_um2"], f"patch {pid!r} area_um2", low=0.0, strict=True)

        raw_bulk = entry["bulk_node"]
        if raw_bulk is None:
            bulk_kind, bulk_id = None, None
        else:
            _fields(raw_bulk, {"kind", "id"}, f"{LAW_ID} patch {pid!r} bulk_node")
            bulk_kind = raw_bulk["kind"]
            bulk_id = identifier(raw_bulk["id"])
            if bulk_kind == "cell":
                if bulk_id not in cells:
                    raise ConfigError(
                        f"{LAW_ID}: patch {pid!r} references unknown cell bulk_node {bulk_id!r}"
                    )
            elif bulk_kind == "outside":
                if bulk_id not in outside:
                    raise ConfigError(
                        f"{LAW_ID}: patch {pid!r} references unknown outside bulk_node {bulk_id!r}"
                    )
                if outside[bulk_id].reservoir:
                    raise ConfigError(
                        f"{LAW_ID}: patch {pid!r} bulk_node {bulk_id!r} is a held reservoir bath; "
                        "conservative volume-surface exchange requires a finite bulk volume"
                    )
            else:
                raise ConfigError(
                    f"{LAW_ID}: patch {pid!r} bulk_node kind must be 'cell' or 'outside', "
                    f"got {bulk_kind!r}"
                )

        if "binding_scale" in entry:
            b_scale = _number(entry["binding_scale"], f"patch {pid!r} binding_scale", low=0.0)
            explicit_scale = True
            if bulk_kind is None and b_scale > 0.0:
                raise ConfigError(
                    f"{LAW_ID}: patch {pid!r} has bulk_node=null but positive "
                    f"binding_scale={b_scale}"
                )
        else:
            b_scale = 0.0 if bulk_kind is None else 1.0
            explicit_scale = False

        raw_init = entry["initial_amounts_fmol"]
        if type(raw_init) is not dict:
            raise ConfigError(
                f"{LAW_ID}: patch {pid!r} initial_amounts_fmol must be an object naming exactly "
                f"the declared species {sorted(species_set)}"
            )
        unknown_sp = sorted(set(raw_init) - species_set, key=str)
        missing_sp = sorted(species_set - set(raw_init), key=str)
        if unknown_sp or missing_sp:
            raise ConfigError(
                f"{LAW_ID}: patch {pid!r} initial_amounts_fmol must name exactly the declared "
                f"species {sorted(species_set)} (missing={missing_sp}, unknown={unknown_sp})"
            )
        init_pairs = tuple(
            (
                sid,
                _number(raw_init[sid], f"patch {pid!r} initial_amounts_fmol[{sid!r}]", low=0.0),
            )
            for sid in species_ids
        )
        patches.append(
            SurfacePatch(
                id=pid,
                area_um2=area,
                bulk_kind=bulk_kind,
                bulk_id=bulk_id,
                initial_amounts_fmol=init_pairs,
                binding_scale=b_scale,
                explicit_binding_scale=explicit_scale,
            )
        )

    raw_edges = raw["edges"]
    if type(raw_edges) is not list:
        raise ConfigError(f"{LAW_ID} edges must be an explicit list")

    edges = []
    seen_edge_ids = set()
    seen_pairs = set()
    for entry in raw_edges:
        if not isinstance(entry, dict):
            raise ConfigError(f"{LAW_ID} edge entry must be an object")
        has_geom = "shared_edge_length_um" in entry or "center_distance_um" in entry
        has_cond = "conductance" in entry
        if has_geom and has_cond:
            raise ConfigError(
                f"{LAW_ID}: edge must declare either (shared_edge_length_um, center_distance_um) "
                "or conductance, not both"
            )
        if has_cond:
            _fields(entry, {"id", "patch_a", "patch_b", "conductance"}, f"{LAW_ID} edge entry")
        elif has_geom:
            _fields(
                entry,
                {"id", "patch_a", "patch_b", "shared_edge_length_um", "center_distance_um"},
                f"{LAW_ID} edge entry",
            )
        else:
            raise ConfigError(
                f"{LAW_ID}: edge must declare either (shared_edge_length_um, center_distance_um) "
                "or conductance"
            )
        eid = identifier(entry["id"])
        if eid in seen_edge_ids:
            raise ConfigError(f"{LAW_ID}: edge {eid!r} is declared twice")
        seen_edge_ids.add(eid)
        pa = identifier(entry["patch_a"])
        pb = identifier(entry["patch_b"])
        if pa not in seen_patches:
            raise ConfigError(f"{LAW_ID}: edge {eid!r} references unknown patch_a {pa!r}")
        if pb not in seen_patches:
            raise ConfigError(f"{LAW_ID}: edge {eid!r} references unknown patch_b {pb!r}")
        if pa == pb:
            raise ConfigError(f"{LAW_ID}: edge {eid!r} is a self-loop on patch {pa!r}")
        pair_key = (pa, pb) if pa < pb else (pb, pa)
        if pair_key in seen_pairs:
            raise ConfigError(
                f"{LAW_ID}: duplicate lateral edge between patches "
                f"{pair_key[0]!r} and {pair_key[1]!r}"
            )
        seen_pairs.add(pair_key)

        if has_cond:
            cond = _number(entry["conductance"], f"edge {eid!r} conductance", low=0.0)
            length_um, dist_um = None, None
        else:
            length_um = _number(
                entry["shared_edge_length_um"],
                f"edge {eid!r} shared_edge_length_um",
                low=0.0,
                strict=True,
            )
            dist_um = _number(
                entry["center_distance_um"],
                f"edge {eid!r} center_distance_um",
                low=0.0,
                strict=True,
            )
            cond = length_um / dist_um
            if not math.isfinite(cond):
                raise ConfigError(f"{LAW_ID}: edge {eid!r} conductance L/d is not finite")

        edges.append(
            SurfaceEdge(
                id=eid,
                patch_a=pa,
                patch_b=pb,
                conductance=cond,
                shared_edge_length_um=length_um,
                center_distance_um=dist_um,
            )
        )

    return VolumeSurfaceDeclaration(
        law=LAW_ID, species=species, patches=tuple(patches), edges=tuple(edges)
    )


def declaration_to_dict(declaration: VolumeSurfaceDeclaration) -> dict[str, Any]:
    if type(declaration) is not VolumeSurfaceDeclaration:
        raise ConfigError("Require explicit immutable VolumeSurfaceDeclaration type")
    sp_out = []
    for sp in declaration.species:
        item = dict(
            id=sp.identity.id,
            catalogue=None
            if sp.identity.catalogue is None
            else dict(catalogue=sp.identity.catalogue[0], entry=sp.identity.catalogue[1]),
            evidence=sp.identity.evidence,
            k_on_um_per_s=sp.k_on_um_per_s,
            k_off_per_s=sp.k_off_per_s,
            lateral_diffusivity_um2_per_s=sp.lateral_diffusivity_um2_per_s,
        )
        if sp.explicit_moieties or sp.moieties is not None:
            item["moieties"] = None if sp.moieties is None else dict(sp.moieties)
        sp_out.append(item)

    patch_out = []
    for p in declaration.patches:
        item = dict(
            id=p.id,
            area_um2=p.area_um2,
            bulk_node=None if p.bulk_kind is None else dict(kind=p.bulk_kind, id=p.bulk_id),
            initial_amounts_fmol=dict(p.initial_amounts_fmol),
        )
        if p.explicit_binding_scale:
            item["binding_scale"] = p.binding_scale
        patch_out.append(item)

    edge_out = []
    for e in declaration.edges:
        if e.shared_edge_length_um is not None and e.center_distance_um is not None:
            edge_out.append(
                dict(
                    id=e.id,
                    patch_a=e.patch_a,
                    patch_b=e.patch_b,
                    shared_edge_length_um=e.shared_edge_length_um,
                    center_distance_um=e.center_distance_um,
                )
            )
        else:
            edge_out.append(
                dict(
                    id=e.id,
                    patch_a=e.patch_a,
                    patch_b=e.patch_b,
                    conductance=e.conductance,
                )
            )

    return dict(law=declaration.law, species=sp_out, patches=patch_out, edges=edge_out)


# ------------------------------------------------------------------ admission & definition checks


def refuse_attached(spec):
    """Fail closed on non-CPU, non-float64, and attached modes (X2/projective/fine_windows)."""
    x = spec.execution
    if x.backend != "cpu":
        raise ConfigError(
            f"{LAW_ID}: backend {x.backend!r} is refused (version 1 is CPU FP64 only)"
        )
    precision = getattr(x, "precision", "float64")
    if precision != "float64":
        raise ConfigError(
            f"{LAW_ID}: precision {precision!r} is refused (version 1 is CPU FP64 only)"
        )
    for attr, label in (
        ("energy_check", "execution.energy_check (X2)"),
        ("projective", "execution.projective"),
        ("fine_windows", "execution.fine_windows"),
    ):
        if getattr(spec, attr, None) is not None:
            raise ConfigError(f"{LAW_ID}: {label} is refused in version 1")


def _host_bulk_volumes_pL(spec, declaration: VolumeSurfaceDeclaration) -> np.ndarray:
    m = spec.model
    bulk_list = unique_bulk_nodes(declaration)
    cell_vols_pL = {c.id: float(c.volume_pL) for c in m.cells}
    out_vols_pL = {c.id: float(c.volume_pL) for c in m.extracellular}
    return np.asarray(
        [cell_vols_pL[bid] if kind == "cell" else out_vols_pL[bid] for kind, bid in bulk_list],
        dtype=np.float64,
    ).reshape(len(bulk_list))


def max_exit_rate_host(spec, declaration: VolumeSurfaceDeclaration) -> float:
    """Exact maximum unidirectional diagonal exit rate L_max (1/s) over bulk pools and patches.

    Evaluates ``_max_exit_rate(..., xp=np)`` directly on the bound NumPy layout arrays and bulk
    volumes so ``bind_check_steps`` and ``compute_half_step`` execute identical floating-point
    accumulations and agree to 0 ULP.
    """
    _, layout = bind(spec, declaration)
    v_bulk_pL = _host_bulk_volumes_pL(spec, declaration)
    with np.errstate(over="ignore"):
        v_bulk_um3 = UM3_PER_PL * v_bulk_pL
    return float(_max_exit_rate(v_bulk_um3, SimpleNamespace(**layout), xp=np))


def check_definition(spec, declaration: VolumeSurfaceDeclaration, schedule, model):
    refuse_attached(spec)
    common.check_species_cap(spec, LAW_ID)
    common.check_identities(spec, LAW_ID, tuple(s.identity for s in declaration.species))
    species_registry.check_row_writers(spec, LAW_ID)
    for op in model.operators:
        if op.LAW_ID in REFUSED_PARTNERS:
            raise ConfigError(
                f"{LAW_ID}: refused beside {op.LAW_ID}: {REFUSED_PARTNERS[op.LAW_ID]}"
            )


def bind_check_steps(spec, declaration: VolumeSurfaceDeclaration, schedule, model):
    refuse_attached(spec)
    _, layout = bind(spec, declaration)
    v_bulk_pL = _host_bulk_volumes_pL(spec, declaration)
    with np.errstate(over="ignore"):
        v_bulk_um3 = UM3_PER_PL * v_bulk_pL
    lay_ns = SimpleNamespace(**layout)
    l_max = float(_max_exit_rate(v_bulk_um3, lay_ns, xp=np))

    def check(steps):
        max_dt = float(np.max(np.asarray(steps, dtype=np.float64), initial=0.0))
        if max_dt <= 0.0:
            return
        if v_bulk_pL.size > 0 and (
            not np.all(np.isfinite(v_bulk_um3))
            or np.any(v_bulk_pL < _NORMAL_MIN)
            or np.any(v_bulk_um3 < _NORMAL_MIN)
        ):
            raise ConfigError(
                f"{LAW_ID}: bulk volume is outside float64 normal range for volume-surface exchange"
            )
        h = 0.5 * max_dt
        if not math.isfinite(h) or h < _NORMAL_MIN:
            raise ConfigError(
                f"{LAW_ID}: half-step h={h:.6g} s for dt={max_dt:.6g} s is outside float64 "
                "normal range"
            )
        factors, step_ok = _prepare_step_factors(h, v_bulk_um3, lay_ns, xp=np)
        if not bool(step_ok):
            admissible = (2.0 * THETA) / l_max if (math.isfinite(l_max) and l_max > 0.0) else 0.0
            raise ConfigError(
                f"{LAW_ID}: step size dt={max_dt:.6g} s exceeds explicit nonnegativity/SSP "
                f"stability bound dt * L_max <= {2.0 * THETA:g} (L_max={l_max:.6g} /s, "
                f"h * L_max={float(factors.step_frac):.6g}; require dt <= {admissible:.6g} s)"
            )

    return check


# ------------------------------------------------------------------ binding


def bind(spec, declaration: VolumeSurfaceDeclaration):
    m, x = spec.model, spec.execution
    model_species = list(m.species_ids)
    cell_ids = [c.id for c in m.cells]
    out_ids = [c.id for c in m.extracellular]
    patch_ids = [p.id for p in declaration.patches]
    patch_idx = {pid: i for i, pid in enumerate(patch_ids)}

    bulk_list = unique_bulk_nodes(declaration)
    bulk_idx = {key: i for i, key in enumerate(bulk_list)}

    s_vse = len(declaration.species)
    n_p = len(declaration.patches)
    n_e = len(declaration.edges)
    n_u = len(bulk_list)

    kon = np.asarray([s.k_on_um_per_s for s in declaration.species], dtype=np.float64)
    koff = np.asarray([s.k_off_per_s for s in declaration.species], dtype=np.float64)
    dlat = np.asarray(
        [s.lateral_diffusivity_um2_per_s for s in declaration.species], dtype=np.float64
    )
    mu0_rt = np.asarray(
        [
            (math.log(UM3_PER_PL) + (math.log(s.k_off_per_s) - math.log(s.k_on_um_per_s)))
            if s.k_on_um_per_s > 0.0
            else 0.0
            for s in declaration.species
        ],
        dtype=np.float64,
    )

    patch_has_bulk = np.asarray([p.bulk_kind is not None for p in declaration.patches], dtype=bool)
    patch_bulk_slot = np.asarray(
        [
            bulk_idx[(p.bulk_kind, p.bulk_id)] if p.bulk_kind is not None else 0
            for p in declaration.patches
        ],
        dtype=np.int64,
    )
    bulk_kind = np.asarray(
        [BULK_CELL if kind == "cell" else BULK_OUTSIDE for kind, _ in bulk_list],
        dtype=np.int64,
    ).reshape(n_u)
    bulk_node = np.asarray(
        [
            cell_ids.index(bid) if kind == "cell" else out_ids.index(bid)
            for kind, bid in bulk_list
        ],
        dtype=np.int64,
    ).reshape(n_u)

    init_amt = np.zeros((s_vse, n_p), dtype=np.float64)
    for p_i, patch in enumerate(declaration.patches):
        for s_i, (_, amt) in enumerate(patch.initial_amounts_fmol):
            init_amt[s_i, p_i] = amt

    _, moi_mat = moiety_table(declaration)

    layout = dict(
        vse_species_rows=np.asarray(
            [model_species.index(s.identity.id) for s in declaration.species], dtype=np.int64
        ),
        vse_species_kon=kon,
        vse_species_koff=koff,
        vse_species_dlat=dlat,
        vse_species_mu0_RT=mu0_rt,
        vse_patch_area_um2=np.asarray([p.area_um2 for p in declaration.patches], dtype=np.float64),
        vse_patch_binding_scale=np.asarray(
            [p.binding_scale for p in declaration.patches], dtype=np.float64
        ),
        vse_patch_has_bulk=patch_has_bulk,
        vse_patch_bulk_slot=patch_bulk_slot,
        vse_bulk_kind=bulk_kind,
        vse_bulk_node=bulk_node,
        vse_edge_a=np.asarray([patch_idx[e.patch_a] for e in declaration.edges], dtype=np.int64),
        vse_edge_b=np.asarray([patch_idx[e.patch_b] for e in declaration.edges], dtype=np.int64),
        vse_edge_conductance=np.asarray(
            [e.conductance for e in declaration.edges], dtype=np.float64
        ),
        vse_initial_amount_fmol=init_amt,
        vse_moiety_matrix=moi_mat,
    )

    state = {
        "vse_surface_increment_fmol": np.zeros((s_vse, n_p), dtype=np.float64),
        "vse_bulk_to_surface_cell_fmol": np.zeros(
            (len(model_species), x.capacity), dtype=np.float64
        ),
        "vse_bulk_to_surface_outside_fmol": np.zeros(
            (len(model_species), x.extracellular_capacity), dtype=np.float64
        ),
        "vse_binding_net_fmol": np.zeros((s_vse, n_p), dtype=np.float64),
        "vse_lateral_net_fmol": np.zeros((s_vse, n_e), dtype=np.float64),
        "vse_dissipated_energy_pJ": np.zeros((s_vse,), dtype=np.float64),
        "vse_energy_magnitude_pJ": np.zeros((s_vse,), dtype=np.float64),
    }
    return state, layout


# ------------------------------------------------------------------ array kernels (NumPy & JAX)


def _scatter_axis1(values, index, size: int, *, xp):
    if xp is jnp:
        return jnp.zeros((values.shape[0], size), dtype=values.dtype).at[:, index].add(values)
    out = np.zeros((values.shape[0], size), dtype=values.dtype)
    np.add.at(out, (slice(None), np.asarray(index, dtype=np.int64)), values)
    return out


def _scatter_max_axis1(abs_values, index, size: int, *, xp):
    if xp is jnp:
        return jnp.zeros((abs_values.shape[0], size), dtype=abs_values.dtype).at[:, index].max(
            abs_values
        )
    out = np.zeros((abs_values.shape[0], size), dtype=abs_values.dtype)
    np.maximum.at(out, (slice(None), np.asarray(index, dtype=np.int64)), abs_values)
    return out


def _scaled_add(a, b, *, xp):
    """Exact power-of-2 prescaled ``a + b`` returning ``(sum_val, ok_mask)``.

    Immune to overflow/``debug_infs`` near ``DBL_MAX`` and XLA:CPU FTZ near ``DBL_MIN``; rejects
    non-finite, overflowing, or nonzero subnormal sums identically on NumPy and compiled XLA:CPU.
    """
    fin = xp.isfinite(a) & xp.isfinite(b)
    af = xp.where(fin, a, 0.0)
    bf = xp.where(fin, b, 0.0)
    mag = xp.maximum(xp.abs(af), xp.abs(bf))
    up = (mag > 0.0) & (mag < _SCALE_LO)
    down = mag > _SCALE_HI
    sc = xp.where(up, _POW2_UP, xp.where(down, _POW2_DN, 1.0))
    inv = xp.where(up, _POW2_UP_INV, xp.where(down, _POW2_DN_INV, 1.0))
    s_sc = af * sc + bf * sc
    min_s = xp.where(up, _NORMAL_MIN * _POW2_UP, _NORMAL_MIN)
    max_s = xp.where(down, _NORMAL_MAX * _POW2_DN, _NORMAL_MAX)
    abs_s = xp.abs(s_sc)
    sub = ((abs_s > 0.0) & (abs_s < min_s)) | ((s_sc == 0.0) & (af != -bf))
    ovf = (~xp.isfinite(s_sc)) | (abs_s > max_s)
    ok_mask = fin & (~sub) & (~ovf)
    return xp.where(ok_mask, s_sc, 0.0) * inv, ok_mask


def _scaled_add_masked(old, delta, active, *, xp):
    """Masked ``where(active, old + delta, old)`` refusing overflow or subnormal cancellation."""
    a = xp.where(active, old, 0.0)
    b = xp.where(active, delta, 0.0)
    s, ok_mask = _scaled_add(a, b, xp=xp)
    return xp.where(active, s, old), xp.all(ok_mask)


def _scaled_add_no_ovf_masked(old, delta, active, *, xp):
    """Masked ``where(active, old + delta, old)`` refusing overflow without rejecting subnormals."""
    a = xp.where(active, old, 0.0)
    b = xp.where(active, delta, 0.0)
    fin = xp.isfinite(a) & xp.isfinite(b)
    af = xp.where(fin, a, 0.0)
    bf = xp.where(fin, b, 0.0)
    mag = xp.maximum(xp.abs(af), xp.abs(bf))
    down = mag > _SCALE_HI
    sc = xp.where(down, _POW2_DN, 1.0)
    inv = xp.where(down, _POW2_DN_INV, 1.0)
    s_sc = af * sc + bf * sc
    max_s = xp.where(down, _NORMAL_MAX * _POW2_DN, _NORMAL_MAX)
    ovf = (~xp.isfinite(s_sc)) | (xp.abs(s_sc) > max_s)
    ok_mask = fin & (~ovf)
    s = xp.where(ok_mask, s_sc, 0.0) * inv
    return xp.where(active, s, old), xp.all(ok_mask)


def _scaled_ssprk_stage3(y0, dy1, dy2, *, xp):
    """Power-of-2 prescaled SSPRK(3,3) Stage-3 update ``y0 + 0.25 * (dy1 + dy2)``."""
    fin = xp.isfinite(y0) & xp.isfinite(dy1) & xp.isfinite(dy2)
    y0_f = xp.where(fin, y0, 0.0)
    dy1_f = xp.where(fin, dy1, 0.0)
    dy2_f = xp.where(fin, dy2, 0.0)
    mag = xp.maximum(xp.abs(y0_f), xp.maximum(xp.abs(dy1_f), xp.abs(dy2_f)))
    up = (mag > 0.0) & (mag < _SCALE_LO)
    down = mag > _SCALE_HI
    sc = xp.where(up, _POW2_UP, xp.where(down, _POW2_DN, 1.0))
    inv = xp.where(up, _POW2_UP_INV, xp.where(down, _POW2_DN_INV, 1.0))
    y0_s = y0_f * sc
    q_s = 0.25 * (dy1_f * sc + dy2_f * sc)
    y3_s = y0_s + q_s
    min_s = xp.where(up, _NORMAL_MIN * _POW2_UP, _NORMAL_MIN)
    max_s = xp.where(down, _NORMAL_MAX * _POW2_DN, _NORMAL_MAX)
    abs_s = xp.abs(y3_s)
    sub = ((abs_s > 0.0) & (abs_s < min_s)) | ((y3_s == 0.0) & (y0_s != -q_s))
    ovf = (~xp.isfinite(y3_s)) | (abs_s > max_s)
    ok_mask = fin & (~sub) & (~ovf)
    return xp.where(ok_mask, y3_s, 0.0) * inv, xp.all(ok_mask)


def _scaled_ssprk_combine(f1, f2, f3, *, xp):
    """Power-of-2 prescaled SSPRK(3,3) combination ``((f1 + f2) + 4 * f3) / 6``."""
    fin = xp.isfinite(f1) & xp.isfinite(f2) & xp.isfinite(f3)
    f1_f = xp.where(fin, f1, 0.0)
    f2_f = xp.where(fin, f2, 0.0)
    f3_f = xp.where(fin, f3, 0.0)
    mag = xp.maximum(xp.abs(f1_f), xp.maximum(xp.abs(f2_f), xp.abs(f3_f)))
    up = (mag > 0.0) & (mag < _SCALE_LO)
    down = mag > _SCALE_HI
    sc = xp.where(up, _POW2_UP, xp.where(down, _POW2_DN, 1.0))
    inv = xp.where(up, _POW2_UP_INV, xp.where(down, _POW2_DN_INV, 1.0))
    s12 = f1_f * sc + f2_f * sc
    t3 = 4.0 * (f3_f * sc)
    num_s = s12 + t3
    dq_s = num_s / 6.0
    min_s = xp.where(up, _NORMAL_MIN * _POW2_UP, _NORMAL_MIN)
    max_s = xp.where(down, _NORMAL_MAX * _POW2_DN, _NORMAL_MAX)
    abs_s = xp.abs(dq_s)
    sub = (
        ((abs_s > 0.0) & (abs_s < min_s))
        | ((dq_s == 0.0) & ((num_s != 0.0) | (s12 != -t3)))
    )
    ovf = (~xp.isfinite(dq_s)) | (abs_s > max_s)
    ok_mask = fin & (~sub) & (~ovf)
    return xp.where(ok_mask, dq_s, 0.0) * inv, xp.all(ok_mask)


def _scaled_scatter_axis1(values, index, size: int, *, xp):
    """Per-target-slot power-of-2 prescaled scatter-add (FTZ & overflow safe)."""
    fin = xp.isfinite(values)
    vf = xp.where(fin, values, 0.0)
    slot_mag = _scatter_max_axis1(xp.abs(vf), index, size, xp=xp)
    up = (slot_mag > 0.0) & (slot_mag < _SCALE_LO)
    down = slot_mag > _SCALE_HI
    sc_slot = xp.where(up, _POW2_UP, xp.where(down, _POW2_DN, 1.0))
    inv_slot = xp.where(up, _POW2_UP_INV, xp.where(down, _POW2_DN_INV, 1.0))
    out_s = _scatter_axis1(vf * sc_slot[:, index], index, size, xp=xp)
    min_s = xp.where(up, _NORMAL_MIN * _POW2_UP, _NORMAL_MIN)
    max_s = xp.where(down, _NORMAL_MAX * _POW2_DN, _NORMAL_MAX)
    abs_s = xp.abs(out_s)
    sub = (abs_s > 0.0) & (abs_s < min_s)
    ovf = (~xp.isfinite(out_s)) | (abs_s > max_s)
    ok_mask = (~sub) & (~ovf)
    return xp.where(ok_mask, out_s, 0.0) * inv_slot, xp.all(fin) & xp.all(ok_mask)


def _scaled_lateral_divergence(values, edge_a, edge_b, size: int, *, xp):
    """Per-patch power-of-2 prescaled ``scatter(v, edge_b) - scatter(v, edge_a)``."""
    fin = xp.isfinite(values)
    vf = xp.where(fin, values, 0.0)
    abs_v = xp.abs(vf)
    slot_mag = xp.maximum(
        _scatter_max_axis1(abs_v, edge_a, size, xp=xp),
        _scatter_max_axis1(abs_v, edge_b, size, xp=xp),
    )
    up = (slot_mag > 0.0) & (slot_mag < _SCALE_LO)
    down = slot_mag > _SCALE_HI
    sc_slot = xp.where(up, _POW2_UP, xp.where(down, _POW2_DN, 1.0))
    inv_slot = xp.where(up, _POW2_UP_INV, xp.where(down, _POW2_DN_INV, 1.0))
    in_s = _scatter_axis1(vf * sc_slot[:, edge_b], edge_b, size, xp=xp)
    out_s = _scatter_axis1(vf * sc_slot[:, edge_a], edge_a, size, xp=xp)
    div_s = in_s - out_s
    min_s = xp.where(up, _NORMAL_MIN * _POW2_UP, _NORMAL_MIN)
    max_s = xp.where(down, _NORMAL_MAX * _POW2_DN, _NORMAL_MAX)
    abs_s = xp.abs(div_s)
    sub = ((abs_s > 0.0) & (abs_s < min_s)) | ((div_s == 0.0) & (in_s != out_s))
    ovf = (~xp.isfinite(div_s)) | (abs_s > max_s)
    ok_mask = (~sub) & (~ovf)
    return xp.where(ok_mask, div_s, 0.0) * inv_slot, xp.all(fin) & xp.all(ok_mask)


def _species_mask(rows, total_species: int, *, xp):
    if xp is jnp:
        return jnp.zeros((total_species,), dtype=bool).at[rows].set(True)
    mask = np.zeros((total_species,), dtype=bool)
    mask[np.asarray(rows, dtype=np.int64)] = True
    return mask


def _has_subnormal(x, *, xp):
    """Bit-exact IEEE-754 subnormal detector (0 < |x| < 2^-1022), immune to XLA:CPU DAZ/FTZ."""
    arr = xp.asarray(x, dtype=xp.float64)
    if xp is jnp:
        bits = jax.lax.bitcast_convert_type(arr, jnp.uint64)
        mask = jnp.uint64(0x7FFFFFFFFFFFFFFF)
        normal_min_bits = jnp.uint64(0x0010000000000000)
        zero_bits = jnp.uint64(0)
    else:
        bits = np.ascontiguousarray(arr, dtype=np.float64).view(np.uint64)
        mask = np.uint64(0x7FFFFFFFFFFFFFFF)
        normal_min_bits = np.uint64(0x0010000000000000)
        zero_bits = np.uint64(0)
    mag = bits & mask
    return xp.any((mag > zero_bits) & (mag < normal_min_bits))


def _frexp_pos(x, active, *, xp):
    """Exact (m, e) for active finite positive normal x: m in [0.5, 1.0), int32 e."""
    safe = xp.where(active & xp.isfinite(x) & (x > 0.0), x, 0.5)
    if xp is jnp:
        b = jax.lax.bitcast_convert_type(safe, jnp.uint64)
        e = (b >> jnp.uint64(52)).astype(jnp.int32) - jnp.int32(1022)
        m = jax.lax.bitcast_convert_type(
            (b & jnp.uint64(0x000FFFFFFFFFFFFF)) | jnp.uint64(0x3FE0000000000000),
            jnp.float64,
        )
        return m, e
    m, e = np.frexp(safe)
    return m, np.asarray(e, dtype=np.int32)


def _ldexp_normal(m, e, *, xp):
    """Exact ``m * 2^e`` for normal ``m in [0.5, 1.0)`` and ``e in [-1021, 1024]``."""
    if xp is jnp:
        b = jax.lax.bitcast_convert_type(m, jnp.uint64)
        exp_u = (e.astype(jnp.int32) + jnp.int32(1022)).astype(jnp.uint64) << jnp.uint64(52)
        return jax.lax.bitcast_convert_type(
            (b & jnp.uint64(0x000FFFFFFFFFFFFF)) | exp_u, jnp.float64
        )
    return np.ldexp(m, e)


def _frexp_norm(m, e, active, *, xp):
    """Renormalize active positive normal (m, e) so m in [0.5, 1.0) with exact int32 exponent."""
    m_n, de = _frexp_pos(m, active, xp=xp)
    zero_i = xp.asarray(0, dtype=xp.int32)
    return m_n, xp.where(active, xp.asarray(e, dtype=xp.int32) + de, zero_i)


def _frexp_diff(m_a, e_a, pos_a, m_b, e_b, pos_b, *, xp):
    """Exact exponent-scaled ``(m_a * 2^e_a) - (m_b * 2^e_b)`` without overflow/underflow.

    Returns ``(m_res, e_res, sign, nonzero, ua, ub)`` representing ``sign * m_res * 2^e_res`` with
    ``m_res in [0.5, 1.0)`` and ``ua, ub`` aligned to ``max(e_a, e_b)``.
    """
    ma, ea = _frexp_norm(m_a, e_a, pos_a, xp=xp)
    mb, eb = _frexp_norm(m_b, e_b, pos_b, xp=xp)
    both = pos_a & pos_b
    emax = xp.where(both, xp.maximum(ea, eb), xp.where(pos_a, ea, eb))
    neg100 = xp.asarray(-100, dtype=xp.int32)
    sa = xp.where(pos_a, xp.maximum(ea - emax, neg100), neg100)
    sb = xp.where(pos_b, xp.maximum(eb - emax, neg100), neg100)
    ua = xp.where(pos_a, _ldexp_normal(ma, sa, xp=xp), 0.0)
    ub = xp.where(pos_b, _ldexp_normal(mb, sb, xp=xp), 0.0)
    delta = ua - ub
    nz = (pos_a | pos_b) & (delta != 0.0)
    md, dd = _frexp_pos(xp.abs(delta), nz, xp=xp)
    eres = xp.where(nz, emax + dd, xp.asarray(0, dtype=xp.int32))
    sign = xp.where(delta > 0.0, 1.0, xp.where(delta < 0.0, -1.0, 0.0))
    return md, eres, sign, nz, ua, ub


def _frexp_diff_host(m_a, e_a, pos_a, m_b, e_b, pos_b, *, m_scale=1.0, e_scale=0):
    """Host-only NumPy exponent-scaled ``scale * (a - b)`` returning ``(val, ua, ub)``.

    Allows host subnormals down to ``2^-1074`` and maps exponent ``> 1024`` to ``+-inf`` without
    NumPy RuntimeWarnings so ``observe()`` stays accurate across the full float64 range.
    """
    md, ed, sign, nz, ua, ub = _frexp_diff(m_a, e_a, pos_a, m_b, e_b, pos_b, xp=np)
    mp, ep = _frexp_norm(md * m_scale, ed + np.asarray(e_scale, dtype=np.int32), nz, xp=np)
    ovf = nz & (ep > 1024)
    under = nz & (ep < -1074)
    in_r = nz & ~ovf & ~under
    ovf_val = np.where(sign > 0.0, np.inf, np.where(sign < 0.0, -np.inf, 0.0))
    val = np.where(
        ovf,
        ovf_val,
        np.where(in_r, sign * np.ldexp(mp, np.where(in_r, ep, np.int32(0))), 0.0),
    )
    return val, ua, ub


def _bulk_pools_parts(state, p, *, xp):
    """Gather (bulk_ref [S_vse, U], bulk_inc [S_vse, U], v_bulk_pL [U]) before summing."""
    s_vse = p.vse_species_rows.shape[0]
    n_u = p.vse_bulk_kind.shape[0]
    if n_u == 0:
        empty_sn = xp.zeros((s_vse, 0), dtype=xp.float64)
        empty_u = xp.zeros((0,), dtype=xp.float64)
        return empty_sn, empty_sn, empty_u
    rows = p.vse_species_rows
    n_cells = p.active.shape[0]
    all_ref = xp.concatenate(
        (p.amount_reference[rows], p.extracellular_amount_reference[rows]), axis=1
    )
    all_inc = xp.concatenate(
        (state.amount_increment[rows], state.extracellular_amount_increment[rows]), axis=1
    )
    all_vol_pL = xp.concatenate((p.volume, p.extracellular_volume), axis=0)
    flat_idx = xp.where(p.vse_bulk_kind == BULK_CELL, p.vse_bulk_node, n_cells + p.vse_bulk_node)
    return all_ref[:, flat_idx], all_inc[:, flat_idx], all_vol_pL[flat_idx]


def _bulk_pools_raw(state, p, *, xp):
    """Gather (n_bulk [S_vse, U], v_bulk_pL [U]) without multiplying by UM3_PER_PL."""
    bulk_ref, bulk_inc, v_bulk_pL = _bulk_pools_parts(state, p, xp=xp)
    return bulk_ref + bulk_inc, v_bulk_pL


def _bulk_pools(state, p, *, xp):
    """Gather (n_bulk [S_vse, U], v_bulk_pL [U], v_bulk_um3 [U]) for all unique bulk pools."""
    n_bulk, v_bulk_pL = _bulk_pools_raw(state, p, xp=xp)
    return n_bulk, v_bulk_pL, UM3_PER_PL * v_bulk_pL


class _PrecomputedStepFactors(NamedTuple):
    """Static ``frexp`` factors hoisted once per half-step across SSP check and all 3 stages."""

    route_b: object
    m_kon: object
    e_kon: object
    m_v: object
    e_v: object
    m_koff: object
    e_koff: object
    m_a_b: object
    e_a_b: object
    m_hma: object
    e_hma: object
    route_l: object
    m_aa: object
    e_aa: object
    m_ab: object
    e_ab: object
    m_hdw: object
    e_hdw: object
    step_frac: object
    overflow: object


def _prepare_step_factors(h, v_bulk_um3, p, *, xp, cap_exp: int = 1):
    """Hoist static ``frexp`` decompositions and evaluate SSP bound ``h * L_max <= THETA``.

    Single source of truth for static ``bind_check_steps``, ``max_exit_rate_host``, and dynamic
    ``compute_half_step`` so all three share identical mantissa parenthesization to 0 ULP.
    """
    s_vse = p.vse_species_rows.shape[0]
    n_p = p.vse_patch_area_um2.shape[0]
    n_u = p.vse_bulk_kind.shape[0]
    n_e = p.vse_edge_a.shape[0]
    zero_i = xp.asarray(0, dtype=xp.int32)
    cap_i = xp.asarray(cap_exp, dtype=xp.int32)
    min_i = xp.asarray(-1021, dtype=xp.int32)

    h_f = xp.asarray(h, dtype=xp.float64)
    h_pos = xp.isfinite(h_f) & (h_f > 0.0)
    mh, eh = _frexp_pos(h_f, h_pos, xp=xp)
    area = p.vse_patch_area_um2
    a_ok = xp.isfinite(area) & (area > 0.0)

    if n_u > 0:
        m_bind = xp.where(p.vse_patch_has_bulk, p.vse_patch_binding_scale, 0.0)
        v_adj = v_bulk_um3[p.vse_patch_bulk_slot]
        v_ok = xp.isfinite(v_adj) & (v_adj > 0.0)
        kon = p.vse_species_kon[:, None]
        koff = p.vse_species_koff[:, None]
        active_b = (
            h_pos
            & p.vse_patch_has_bulk[None, :]
            & (m_bind[None, :] > 0.0)
            & (kon > 0.0)
            & v_ok[None, :]
            & a_ok[None, :]
        )
        active_off = (
            h_pos
            & p.vse_patch_has_bulk[None, :]
            & (m_bind[None, :] > 0.0)
            & (koff > 0.0)
        )
        route_b = active_b & active_off
        m_kon, e_kon = _frexp_pos(kon, active_b, xp=xp)
        m_v, e_v = _frexp_pos(v_adj[None, :], active_b, xp=xp)
        m_koff, e_koff = _frexp_pos(koff, active_off, xp=xp)
        m_a_b, e_a_b = _frexp_pos(area[None, :], active_b, xp=xp)
        m_m, e_m = _frexp_pos(m_bind[None, :], active_b | active_off, xp=xp)
        m_hma, e_hma = _frexp_norm(mh * (m_a_b * m_m), eh + e_a_b + e_m, active_b, xp=xp)

        # SSP bulk & unbinding fractions from the exact same hoisted factors.
        mn_b, en_b = _frexp_norm(
            (m_hma * m_kon) / m_v, e_hma + e_kon - e_v, active_b, xp=xp
        )
        ovf_b = active_b & (en_b > cap_i)
        in_b = active_b & (en_b >= min_i) & (en_b <= cap_i)
        alpha = xp.where(in_b, _ldexp_normal(mn_b, xp.where(in_b, en_b, zero_i), xp=xp), 0.0)
        bulk_l = _scatter_axis1(alpha, p.vse_patch_bulk_slot, n_u, xp=xp)
        ovf_bulk = xp.any(ovf_b) | xp.any(~xp.isfinite(bulk_l))
        max_bulk = xp.where(ovf_bulk, 0.0, xp.max(bulk_l))

        mn_o, en_o = _frexp_norm(mh * (m_koff * m_m), eh + e_koff + e_m, active_off, xp=xp)
        ovf_o = active_off & (en_o > cap_i)
        in_o = active_off & (en_o >= min_i) & (en_o <= cap_i)
        gamma = xp.where(in_o, _ldexp_normal(mn_o, xp.where(in_o, en_o, zero_i), xp=xp), 0.0)
    else:
        route_b = m_kon = e_kon = m_v = e_v = m_koff = e_koff = m_a_b = e_a_b = m_hma = e_hma = None
        ovf_bulk = xp.asarray(False)
        max_bulk = xp.asarray(0.0, dtype=xp.float64)
        ovf_o = xp.asarray(False)
        gamma = xp.zeros((s_vse, n_p), dtype=xp.float64)

    if n_e > 0:
        aa = area[p.vse_edge_a][None, :]
        ab = area[p.vse_edge_b][None, :]
        dlat = p.vse_species_dlat[:, None]
        cond = p.vse_edge_conductance[None, :]
        active_e = h_pos & (dlat > 0.0) & (cond > 0.0)
        act_ea = active_e & a_ok[p.vse_edge_a][None, :]
        act_eb = active_e & a_ok[p.vse_edge_b][None, :]
        route_l = act_ea & act_eb
        m_aa, e_aa = _frexp_pos(aa, act_ea, xp=xp)
        m_ab, e_ab = _frexp_pos(ab, act_eb, xp=xp)
        m_d, e_d = _frexp_pos(dlat, active_e, xp=xp)
        m_w, e_w = _frexp_pos(cond, active_e, xp=xp)
        m_hdw, e_hdw = _frexp_norm(mh * (m_d * m_w), eh + e_d + e_w, active_e, xp=xp)

        mn_qa, en_qa = _frexp_norm(m_hdw / m_aa, e_hdw - e_aa, act_ea, xp=xp)
        mn_qb, en_qb = _frexp_norm(m_hdw / m_ab, e_hdw - e_ab, act_eb, xp=xp)
        ovf_l = (act_ea & (en_qa > cap_i)) | (act_eb & (en_qb > cap_i))
        in_qa = act_ea & (en_qa >= min_i) & (en_qa <= cap_i)
        in_qb = act_eb & (en_qb >= min_i) & (en_qb <= cap_i)
        q_a = xp.where(in_qa, _ldexp_normal(mn_qa, xp.where(in_qa, en_qa, zero_i), xp=xp), 0.0)
        q_b = xp.where(in_qb, _ldexp_normal(mn_qb, xp.where(in_qb, en_qb, zero_i), xp=xp), 0.0)
        lat_l = _scatter_axis1(q_a, p.vse_edge_a, n_p, xp=xp) + _scatter_axis1(
            q_b, p.vse_edge_b, n_p, xp=xp
        )
    else:
        route_l = m_aa = e_aa = m_ab = e_ab = m_hdw = e_hdw = None
        ovf_l = xp.asarray(False)
        lat_l = xp.zeros((s_vse, n_p), dtype=xp.float64)

    surf_l = gamma + lat_l
    ovf_surf = xp.any(ovf_o) | xp.any(ovf_l) | xp.any(~xp.isfinite(surf_l))
    max_surf = xp.where(ovf_surf, 0.0, xp.max(surf_l))
    overflow = ovf_bulk | ovf_surf
    step_frac = xp.where(overflow, 0.0, xp.maximum(max_bulk, max_surf))
    step_ok = (~overflow) & xp.isfinite(step_frac) & (step_frac <= THETA)
    factors = _PrecomputedStepFactors(
        route_b=route_b,
        m_kon=m_kon,
        e_kon=e_kon,
        m_v=m_v,
        e_v=e_v,
        m_koff=m_koff,
        e_koff=e_koff,
        m_a_b=m_a_b,
        e_a_b=e_a_b,
        m_hma=m_hma,
        e_hma=e_hma,
        route_l=route_l,
        m_aa=m_aa,
        e_aa=e_aa,
        m_ab=m_ab,
        e_ab=e_ab,
        m_hdw=m_hdw,
        e_hdw=e_hdw,
        step_frac=step_frac,
        overflow=overflow,
    )
    return factors, step_ok


def _max_exit_rate(v_bulk_um3, p, *, xp):
    """Exact maximum diagonal exit rate L_max (1/s) computed dynamically from layout arrays."""
    factors, _ = _prepare_step_factors(
        xp.asarray(1.0, dtype=xp.float64), v_bulk_um3, p, xp=xp, cap_exp=1024
    )
    return xp.where(factors.overflow, xp.asarray(np.inf, dtype=xp.float64), factors.step_frac)


def _max_step_exit_fraction(h, v_bulk_um3, p, *, xp):
    """Dimensionless SSP exit fraction ``h * L_max`` and validity ``h * L_max <= THETA``."""
    factors, step_ok = _prepare_step_factors(h, v_bulk_um3, p, xp=xp, cap_exp=1)
    return factors.step_frac, step_ok


def _stage_step_fluxes_pre(n_bulk, n_surf, factors: _PrecomputedStepFactors, p, *, xp):
    """Evaluate step-scaled binding ``h * R_bind`` and lateral ``h * F_lat`` from step factors."""
    s_vse = p.vse_species_rows.shape[0]
    n_p = p.vse_patch_area_um2.shape[0]
    n_u = p.vse_bulk_kind.shape[0]
    n_e = p.vse_edge_a.shape[0]
    zero_i = xp.asarray(0, dtype=xp.int32)
    max_i = xp.asarray(1024, dtype=xp.int32)
    min_i = xp.asarray(-1021, dtype=xp.int32)
    sig_gap = xp.asarray(53, dtype=xp.int32)
    stage_ok = xp.asarray(True)

    # Single frexp pass over n_surf reused by both binding and lateral blocks.
    m_ns_all, e_ns_all = _frexp_pos(n_surf, n_surf > 0.0, xp=xp)

    if n_u > 0:
        n_adj = n_bulk[:, p.vse_patch_bulk_slot]
        pos_on = factors.route_b & (n_adj > 0.0)
        pos_off = factors.route_b & (n_surf > 0.0)
        m_nb_u, e_nb_u = _frexp_pos(n_bulk, n_bulk > 0.0, xp=xp)
        m_nb = m_nb_u[:, p.vse_patch_bulk_slot]
        e_nb = e_nb_u[:, p.vse_patch_bulk_slot]

        md_b, ed_b, sign_b, nz_b, _, _ = _frexp_diff(
            factors.m_kon * (m_nb / factors.m_v),
            factors.e_kon + e_nb - factors.e_v,
            pos_on,
            factors.m_koff * (m_ns_all / factors.m_a_b),
            factors.e_koff + e_ns_all - factors.e_a_b,
            pos_off,
            xp=xp,
        )
        m_hr, e_hr = _frexp_norm(factors.m_hma * md_b, factors.e_hma + ed_b, nz_b, xp=xp)
        ovf_b = nz_b & (e_hr > max_i)
        unf_b = nz_b & (e_hr < min_i)
        empty_b = (n_adj == 0.0) | (n_surf == 0.0)
        e_min_b = xp.where(
            pos_on & pos_off, xp.minimum(e_nb, e_ns_all), xp.where(pos_on, e_nb, e_ns_all)
        )
        sig_unf_b = unf_b & (empty_b | (e_hr >= e_min_b - sig_gap))
        stage_ok &= ~xp.any(ovf_b | sig_unf_b)
        ok_b = nz_b & ~ovf_b & ~unf_b
        hr_bind = xp.where(
            ok_b, sign_b * _ldexp_normal(m_hr, xp.where(ok_b, e_hr, zero_i), xp=xp), 0.0
        )
        h_dbulk_pos, db_ok = _scaled_scatter_axis1(
            xp.where(p.vse_patch_has_bulk[None, :], hr_bind, 0.0),
            p.vse_patch_bulk_slot,
            n_u,
            xp=xp,
        )
        h_dbulk = -h_dbulk_pos
        stage_ok &= db_ok
    else:
        hr_bind = xp.zeros((s_vse, n_p), dtype=xp.float64)
        h_dbulk = xp.zeros((s_vse, 0), dtype=xp.float64)

    if n_e > 0:
        na = n_surf[:, p.vse_edge_a]
        nb = n_surf[:, p.vse_edge_b]
        pos_a = factors.route_l & (na > 0.0)
        pos_b = factors.route_l & (nb > 0.0)
        m_na = m_ns_all[:, p.vse_edge_a]
        e_na = e_ns_all[:, p.vse_edge_a]
        m_nb_l = m_ns_all[:, p.vse_edge_b]
        e_nb_l = e_ns_all[:, p.vse_edge_b]

        md_l, ed_l, sign_l, nz_l, _, _ = _frexp_diff(
            m_na / factors.m_aa,
            e_na - factors.e_aa,
            pos_a,
            m_nb_l / factors.m_ab,
            e_nb_l - factors.e_ab,
            pos_b,
            xp=xp,
        )
        m_hf, e_hf = _frexp_norm(factors.m_hdw * md_l, factors.e_hdw + ed_l, nz_l, xp=xp)
        ovf_l = nz_l & (e_hf > max_i)
        unf_l = nz_l & (e_hf < min_i)
        empty_l = (na == 0.0) | (nb == 0.0)
        e_min_l = xp.where(pos_a & pos_b, xp.minimum(e_na, e_nb_l), xp.where(pos_a, e_na, e_nb_l))
        sig_unf_l = unf_l & (empty_l | (e_hf >= e_min_l - sig_gap))
        stage_ok &= ~xp.any(ovf_l | sig_unf_l)
        ok_l = nz_l & ~ovf_l & ~unf_l
        hf_lat = xp.where(
            ok_l, sign_l * _ldexp_normal(m_hf, xp.where(ok_l, e_hf, zero_i), xp=xp), 0.0
        )
        h_dlat, dl_ok = _scaled_lateral_divergence(
            hf_lat, p.vse_edge_a, p.vse_edge_b, n_p, xp=xp
        )
        stage_ok &= dl_ok
    else:
        hf_lat = xp.zeros((s_vse, 0), dtype=xp.float64)
        h_dlat = xp.zeros((s_vse, n_p), dtype=xp.float64)

    h_dsurf, ds_mask = _scaled_add(hr_bind, h_dlat, xp=xp)
    stage_ok &= xp.all(ds_mask) & xp.all(xp.isfinite(h_dbulk)) & xp.all(xp.isfinite(h_dsurf))
    return hr_bind, hf_lat, h_dbulk, h_dsurf, stage_ok


def _stage_fluxes(n_bulk, n_surf, v_bulk_um3, p, *, xp):
    """Evaluate binding rates R_bind [S_vse, P] and lateral fluxes F_lat [S_vse, E] (fmol/s)."""
    factors, _ = _prepare_step_factors(xp.asarray(1.0, dtype=xp.float64), v_bulk_um3, p, xp=xp)
    r_bind, f_lat, dn_bulk, dn_surf, _ = _stage_step_fluxes_pre(
        n_bulk, n_surf, factors, p, xp=xp
    )
    return r_bind, f_lat, dn_bulk, dn_surf


def surface_free_energy_change_pJ(n0, dn, area_um2, mu0_rt, temperature, *, xp):
    """Exact Henry-surface (or ideal-bulk when ``mu0_rt == 0``) free-energy change dG (pJ) and
    rounding magnitude M (pJ).

    Matches G(n) = RT * n * (ln(n / A) - 1) + RT * mu0_RT * n for n > 0 and G(0) = 0 by
    continuity. Uses the cancellation-free ``log1p(dn / n0)`` form on small relative changes
    (``|dn| <= 0.5 * n0``, double-where guarded so ``dn / n0`` never overflows float64 or trips
    ``jax.debug_infs``), direct endpoint log differences ``G(n1) - G(n0)`` on large changes
    (``|dn| > 0.5 * n0``), and exact closed-domain branches for ``n0 == 0`` or ``n0 + dn == 0``.
    """
    rt = 1e-3 * R_GAS * temperature
    n1 = n0 + dn
    both_pos = (n0 > 0.0) & (n1 > 0.0)
    born = (n0 == 0.0) & (n1 > 0.0)
    emptied = (n0 > 0.0) & (n1 == 0.0)

    safe_n0 = xp.where(both_pos | emptied, n0, 1.0)
    safe_dn = xp.where(both_pos, dn, 0.0)
    safe_n1 = xp.where(both_pos | born, n1, 1.0)
    safe_area = xp.where(area_um2 > 0.0, area_um2, 1.0)

    # Split log(n / A) as log(n) - log(A) so tiny n / huge A never underflows to log(0) = -inf.
    log_area = xp.log(safe_area)
    log_n0 = xp.log(safe_n0)
    log_n1 = xp.log(safe_n1)

    log_s0 = (log_n0 - log_area) - 1.0
    log_s1 = (log_n1 - log_area) - 1.0

    # Small relative change (|dn| <= 0.5 * n0): cancellation-free log1p with |rel| <= 0.5.
    small_rel = both_pos & (xp.abs(safe_dn) <= 0.5 * safe_n0)
    rel_num = xp.where(small_rel, safe_dn, 0.0)
    rel_den = xp.where(small_rel, safe_n0, 1.0)
    log_step_small = xp.log1p(rel_num / rel_den)
    t1_small = xp.where(small_rel, safe_dn, 0.0) * xp.where(small_rel, log_s0, 0.0)
    t2_small = xp.where(small_rel, safe_n1, 0.0) * log_step_small
    dg_small = rt * (t1_small + t2_small)
    mag_small = rt * (xp.abs(t1_small) + xp.abs(t2_small))

    # Large relative change (|dn| > 0.5 * n0): direct endpoint log difference G(n1) - G(n0),
    # double-where guarded so unused extreme branches emit zero overflow/invalid warnings.
    large_or_born = (both_pos & ~small_rel) | born
    large_or_empty = (both_pos & ~small_rel) | emptied
    g1_large = xp.where(large_or_born, safe_n1, 0.0) * xp.where(large_or_born, log_s1, 0.0)
    g0_large = xp.where(large_or_empty, safe_n0, 0.0) * xp.where(large_or_empty, log_s0, 0.0)
    dg_large = rt * (g1_large - g0_large)
    mag_large = rt * (xp.abs(g1_large) + xp.abs(g0_large))

    dg_pos = xp.where(small_rel, dg_small, dg_large)
    mag_pos = xp.where(small_rel, mag_small, mag_large)

    # Zero-to-positive branch (initial empty patch filling); parenthesize as rt * (n1 * log_s1)
    # to match dg_large bitwise and avoid subnormal rounding in (rt * n1).
    dg_born = rt * g1_large
    mag_born = xp.abs(dg_born)

    # Positive-to-zero branch.
    dg_empty = -rt * g0_large
    mag_empty = xp.abs(dg_empty)

    dg_mix = xp.where(both_pos, dg_pos, xp.where(born, dg_born, xp.where(emptied, dg_empty, 0.0)))
    mag_mix = xp.where(
        both_pos, mag_pos, xp.where(born, mag_born, xp.where(emptied, mag_empty, 0.0))
    )

    dg_std = (rt * mu0_rt) * dn
    return dg_mix + dg_std, mag_mix + xp.abs(dg_std)


class HalfStepResult(NamedTuple):
    dn_bulk_to_surf: object  # [S_vse, U] net transfer bulk -> surface
    dn_surf: object  # [S_vse, P] net change in surface amount
    dq_bind: object  # [S_vse, P] net binding transfer bulk -> patch
    dq_lat: object  # [S_vse, E] net lateral transfer patch_a -> patch_b
    heat_pJ: object  # [S_vse] exact passive dissipation -dG_step
    energy_mag_pJ: object  # [S_vse] absolute free-energy booking terms
    valid: object


def compute_half_step(state, h, p, *, xp):
    """SSPRK(3,3) conservative volume-surface half-step over duration h."""
    n_u = p.vse_bulk_kind.shape[0]
    n_p = p.vse_patch_area_um2.shape[0]
    n_e = p.vse_edge_a.shape[0]

    bulk_ref, bulk_inc, v_bulk_pL = _bulk_pools_parts(state, p, xp=xp)
    n_bulk, nb_sum_mask = _scaled_add(bulk_ref, bulk_inc, xp=xp)
    n_surf, ns_sum_mask = _scaled_add(
        p.vse_initial_amount_fmol, state.vse_surface_increment_fmol, xp=xp
    )

    # Input positivity / nonnegativity, finiteness, and float64 normal-range guards (DAZ/FTZ safe).
    valid = xp.isfinite(h) & (h >= 0.0) & (~_has_subnormal(h, xp=xp))
    valid &= xp.all(xp.isfinite(p.vse_patch_area_um2) & (p.vse_patch_area_um2 >= _NORMAL_MIN))
    valid &= (
        xp.all(ns_sum_mask)
        & xp.all(xp.isfinite(n_surf) & (n_surf >= 0.0))
        & (~_has_subnormal(p.vse_initial_amount_fmol, xp=xp))
        & (~_has_subnormal(state.vse_surface_increment_fmol, xp=xp))
        & (~_has_subnormal(n_surf, xp=xp))
    )
    valid &= (~_has_subnormal(p.vse_species_kon, xp=xp)) & (
        ~_has_subnormal(p.vse_species_koff, xp=xp)
    )
    valid &= (~_has_subnormal(p.vse_species_dlat, xp=xp)) & (
        ~_has_subnormal(p.vse_patch_binding_scale, xp=xp)
    )
    if n_e > 0:
        valid &= ~_has_subnormal(p.vse_edge_conductance, xp=xp)
    if n_u > 0:
        v_pL_ok = (
            xp.isfinite(v_bulk_pL)
            & (v_bulk_pL >= _NORMAL_MIN)
            & (v_bulk_pL <= _MAX_BULK_VOL_PL)
        )
        valid &= xp.all(v_pL_ok)
        valid &= (
            xp.all(nb_sum_mask)
            & (~_has_subnormal(bulk_ref, xp=xp))
            & (~_has_subnormal(bulk_inc, xp=xp))
            & xp.all(xp.isfinite(n_bulk) & (n_bulk >= _NORMAL_MIN))
        )
        safe_v_pL = xp.where(v_pL_ok, v_bulk_pL, 1.0)
    else:
        safe_v_pL = v_bulk_pL

    safe_h = xp.where(xp.isfinite(h) & (h >= 0.0) & (~_has_subnormal(h, xp=xp)), h, 0.0)
    safe_n_bulk = xp.where(nb_sum_mask & xp.isfinite(n_bulk) & (n_bulk >= _NORMAL_MIN), n_bulk, 1.0)
    safe_v_um3 = UM3_PER_PL * safe_v_pL
    safe_n_surf = xp.where(ns_sum_mask & xp.isfinite(n_surf) & (n_surf >= 0.0), n_surf, 0.0)

    # Hoist static frexp decompositions once and enforce explicit SSP bound h * L_max <= THETA.
    factors, step_rate_ok = _prepare_step_factors(safe_h, safe_v_um3, p, xp=xp)
    valid &= step_rate_ok

    # Stage 1 (step-scaled h * R, h * F evaluated in frexp/ldexp space).
    hr1, hf1, hdb1, hds1, ok1 = _stage_step_fluxes_pre(
        safe_n_bulk, safe_n_surf, factors, p, xp=xp
    )
    b2, b2_mask = _scaled_add(safe_n_bulk, hdb1, xp=xp)
    s2, s2_mask = _scaled_add(safe_n_surf, hds1, xp=xp)

    # Stage 2.
    hr2, hf2, hdb2, hds2, ok2 = _stage_step_fluxes_pre(b2, s2, factors, p, xp=xp)
    b3, b3_ok = _scaled_ssprk_stage3(safe_n_bulk, hdb1, hdb2, xp=xp)
    s3, s3_ok = _scaled_ssprk_stage3(safe_n_surf, hds1, hds2, xp=xp)

    # Stage 3.
    hr3, hf3, _, _, ok3 = _stage_step_fluxes_pre(b3, s3, factors, p, xp=xp)
    valid &= ok1 & ok2 & ok3 & xp.all(b2_mask) & xp.all(s2_mask) & b3_ok & s3_ok

    # Combine integrated fluxes once with power-of-2 prescaling so FTZ/overflow never corrupts dq.
    dq_bind, dqb_ok = _scaled_ssprk_combine(hr1, hr2, hr3, xp=xp)
    dq_lat, dql_ok = _scaled_ssprk_combine(hf1, hf2, hf3, xp=xp)
    valid &= dqb_ok & dql_ok

    if n_u > 0:
        dn_bulk_to_surf, dnb_ok = _scaled_scatter_axis1(
            xp.where(p.vse_patch_has_bulk[None, :], dq_bind, 0.0),
            p.vse_patch_bulk_slot,
            n_u,
            xp=xp,
        )
        dn_bulk = -dn_bulk_to_surf
        valid &= dnb_ok
    else:
        dn_bulk_to_surf = xp.zeros((p.vse_species_rows.shape[0], 0), dtype=xp.float64)
        dn_bulk = dn_bulk_to_surf

    if n_e > 0:
        dn_lat, dnl_ok = _scaled_lateral_divergence(
            dq_lat, p.vse_edge_a, p.vse_edge_b, n_p, xp=xp
        )
        valid &= dnl_ok
    else:
        dn_lat = xp.zeros((p.vse_species_rows.shape[0], n_p), dtype=xp.float64)
    dn_surf, dns_mask = _scaled_add(dq_bind, dn_lat, xp=xp)
    valid &= xp.all(dns_mask)

    end_bulk, eb_mask = _scaled_add(safe_n_bulk, dn_bulk, xp=xp)
    end_surf, es_mask = _scaled_add(safe_n_surf, dn_surf, xp=xp)
    valid &= xp.all(eb_mask) & xp.all(es_mask)

    for stage_s in (s2, s3, end_surf):
        valid &= xp.all(xp.isfinite(stage_s) & (stage_s >= 0.0)) & (~_has_subnormal(stage_s, xp=xp))
    if n_u > 0:
        for stage_b in (b2, b3, end_bulk):
            valid &= xp.all(xp.isfinite(stage_b) & (stage_b >= _NORMAL_MIN))

    # Exact discrete free-energy change dG_step = dG_bulk + dG_surf (zero silent clamping).
    safe_dn_surf = xp.where(es_mask & xp.isfinite(dn_surf) & (end_surf >= 0.0), dn_surf, 0.0)
    dg_surf_sp, mag_surf_sp = surface_free_energy_change_pJ(
        safe_n_surf,
        safe_dn_surf,
        p.vse_patch_area_um2[None, :],
        p.vse_species_mu0_RT[:, None],
        p.temperature,
        xp=xp,
    )
    dg_surf = compensated_axis_sum(dg_surf_sp, axis=1, xp=xp)
    mag_surf = entity_sum(mag_surf_sp, axis=1, xp=xp)

    if n_u > 0:
        safe_dn_bulk = xp.where(
            eb_mask & xp.isfinite(dn_bulk) & (end_bulk >= _NORMAL_MIN), dn_bulk, 0.0
        )
        dg_bulk_su, mag_bulk_su = surface_free_energy_change_pJ(
            safe_n_bulk, safe_dn_bulk, safe_v_pL[None, :], 0.0, p.temperature, xp=xp
        )
        dg_bulk = compensated_axis_sum(dg_bulk_su, axis=1, xp=xp)
        mag_bulk = entity_sum(mag_bulk_su, axis=1, xp=xp)
    else:
        dg_bulk = xp.zeros((p.vse_species_rows.shape[0],), dtype=xp.float64)
        mag_bulk = xp.zeros((p.vse_species_rows.shape[0],), dtype=xp.float64)

    dg_total = dg_bulk + dg_surf
    heat_pJ = -dg_total
    energy_mag_pJ = mag_bulk + mag_surf + xp.abs(heat_pJ)

    valid &= xp.all(xp.isfinite(heat_pJ) & (heat_pJ >= -PASSIVE_HEAT_TOL_PJ))
    valid &= xp.all(xp.isfinite(energy_mag_pJ) & (energy_mag_pJ >= 0.0))

    return HalfStepResult(
        dn_bulk_to_surf=dn_bulk_to_surf,
        dn_surf=dn_surf,
        dq_bind=dq_bind,
        dq_lat=dq_lat,
        heat_pJ=heat_pJ,
        energy_mag_pJ=energy_mag_pJ,
        valid=valid,
    )


def apply_half_step(state, h, p, *, xp=jnp):
    step = compute_half_step(state, h, p, xp=xp)
    rows = p.vse_species_rows
    n_u = p.vse_bulk_kind.shape[0]
    n_cells = p.active.shape[0]
    n_out = p.outside_active.shape[0]

    new_cell_inc = state.amount_increment
    new_out_inc = state.extracellular_amount_increment
    new_b2s_cell = state.vse_bulk_to_surface_cell_fmol
    new_b2s_out = state.vse_bulk_to_surface_outside_fmol
    upd_ok = xp.asarray(True)

    if n_u > 0:
        is_cell = p.vse_bulk_kind == BULK_CELL
        cell_vals = xp.where(is_cell[None, :], step.dn_bulk_to_surf, 0.0)
        out_vals = xp.where(~is_cell[None, :], step.dn_bulk_to_surf, 0.0)
        cell_idx = xp.where(is_cell, p.vse_bulk_node, 0)
        out_idx = xp.where(~is_cell, p.vse_bulk_node, 0)

        cell_delta = _scatter_axis1(cell_vals, cell_idx, n_cells, xp=xp)
        out_delta = _scatter_axis1(out_vals, out_idx, n_out, xp=xp)
        cell_written = cell_delta != 0.0
        out_written = out_delta != 0.0

        old_ci = state.amount_increment[rows]
        old_oi = state.extracellular_amount_increment[rows]
        old_bc = state.vse_bulk_to_surface_cell_fmol[rows]
        old_bo = state.vse_bulk_to_surface_outside_fmol[rows]

        upd_ci, ok_ci = _scaled_add_masked(old_ci, -cell_delta, cell_written, xp=xp)
        upd_oi, ok_oi = _scaled_add_masked(old_oi, -out_delta, out_written, xp=xp)
        upd_bc, ok_bc = _scaled_add_masked(old_bc, cell_delta, cell_written, xp=xp)
        upd_bo, ok_bo = _scaled_add_masked(old_bo, out_delta, out_written, xp=xp)
        upd_ok &= ok_ci & ok_oi & ok_bc & ok_bo

        new_cell_inc = set_rows(state.amount_increment, rows, upd_ci, xp=xp)
        new_out_inc = set_rows(state.extracellular_amount_increment, rows, upd_oi, xp=xp)
        new_b2s_cell = set_rows(state.vse_bulk_to_surface_cell_fmol, rows, upd_bc, xp=xp)
        new_b2s_out = set_rows(state.vse_bulk_to_surface_outside_fmol, rows, upd_bo, xp=xp)

    new_surf_inc, ok_si = _scaled_add_masked(
        state.vse_surface_increment_fmol, step.dn_surf, step.dn_surf != 0.0, xp=xp
    )
    new_bind_net, ok_bn = _scaled_add_masked(
        state.vse_binding_net_fmol, step.dq_bind, step.dq_bind != 0.0, xp=xp
    )
    new_lat_net, ok_ln = _scaled_add_masked(
        state.vse_lateral_net_fmol, step.dq_lat, step.dq_lat != 0.0, xp=xp
    )
    moved_s = (
        xp.any(step.dn_surf != 0.0, axis=1)
        | xp.any(step.dq_bind != 0.0, axis=1)
        | (xp.any(step.dq_lat != 0.0, axis=1) if p.vse_edge_a.shape[0] > 0 else False)
    )
    new_heat, ok_ht = _scaled_add_no_ovf_masked(
        state.vse_dissipated_energy_pJ, step.heat_pJ, moved_s, xp=xp
    )
    new_emag, ok_em = _scaled_add_no_ovf_masked(
        state.vse_energy_magnitude_pJ, step.energy_mag_pJ, moved_s, xp=xp
    )
    upd_ok &= ok_si & ok_bn & ok_ln & ok_ht & ok_em

    candidate = state._replace(
        amount_increment=new_cell_inc,
        extracellular_amount_increment=new_out_inc,
        vse_surface_increment_fmol=new_surf_inc,
        vse_bulk_to_surface_cell_fmol=new_b2s_cell,
        vse_bulk_to_surface_outside_fmol=new_b2s_out,
        vse_binding_net_fmol=new_bind_net,
        vse_lateral_net_fmol=new_lat_net,
        vse_dissipated_energy_pJ=new_heat,
        vse_energy_magnitude_pJ=new_emag,
    )
    valid = step.valid & upd_ok & own_valid(candidate, p, xp=xp)
    moving = valid & xp.any(moved_s)
    selected = type(state)(*(xp.where(moving, a, b) for a, b in zip(candidate, state, strict=True)))
    return selected, valid


def own_valid(state, p, *, xp):
    valid = xp.asarray(True)
    for name in STATE_AXES:
        valid &= xp.all(xp.isfinite(getattr(state, name)))
    surf, surf_ok = _scaled_add_no_ovf_masked(
        p.vse_initial_amount_fmol,
        state.vse_surface_increment_fmol,
        xp.ones_like(p.vse_initial_amount_fmol, dtype=bool),
        xp=xp,
    )
    valid &= surf_ok & xp.all(xp.isfinite(surf) & (surf >= 0.0))
    valid &= xp.all(state.vse_dissipated_energy_pJ >= -PASSIVE_HEAT_TOL_PJ)
    valid &= xp.all(state.vse_energy_magnitude_pJ >= 0.0)

    # Zero off declared VSE species and inactive/reservoir slots.
    listed = _species_mask(p.vse_species_rows, state.amount_increment.shape[0], xp=xp)
    finite_out = p.outside_active & ~p.reservoir
    valid &= xp.all(
        xp.where(
            listed[:, None] & p.active[None, :],
            True,
            state.vse_bulk_to_surface_cell_fmol == 0.0,
        )
    )
    valid &= xp.all(
        xp.where(
            listed[:, None] & finite_out[None, :],
            True,
            state.vse_bulk_to_surface_outside_fmol == 0.0,
        )
    )
    return valid


def _surface_energy_from_initial(row, p, *, xp):
    """Total surface free energy change from t=0 (scalar pJ) and magnitude scale (scalar pJ)."""
    dg_sp, mag_sp = surface_free_energy_change_pJ(
        p.vse_initial_amount_fmol,
        row.vse_surface_increment_fmol,
        p.vse_patch_area_um2[None, :],
        p.vse_species_mu0_RT[:, None],
        p.temperature,
        xp=xp,
    )
    dg_s = compensated_axis_sum(dg_sp, axis=1, xp=xp)
    mag_s = entity_sum(mag_sp, axis=1, xp=xp)
    return species_sum(dg_s, xp=xp), species_sum(mag_s, xp=xp)


def _material_residuals_and_magnitudes(row, p, *, xp):
    """Per-species and per-moiety compensated material closure residuals and magnitudes (fmol)."""
    rows = p.vse_species_rows
    surf_pair = compensated_axis_pair(row.vse_surface_increment_fmol, axis=1, xp=xp)
    cell_pair = compensated_axis_pair(-row.vse_bulk_to_surface_cell_fmol[rows], axis=1, xp=xp)
    out_pair = compensated_axis_pair(-row.vse_bulk_to_surface_outside_fmol[rows], axis=1, xp=xp)
    tot_pair = pair_add(surf_pair, pair_add(cell_pair, out_pair, xp=xp), xp=xp)
    mat_res = tot_pair[0] + tot_pair[1]

    mat_mag = (
        entity_sum(
            xp.abs(row.vse_surface_increment_fmol) + xp.abs(p.vse_initial_amount_fmol),
            axis=1,
            xp=xp,
        )
        + entity_sum(xp.abs(row.vse_bulk_to_surface_cell_fmol[rows]), axis=1, xp=xp)
        + entity_sum(xp.abs(row.vse_bulk_to_surface_outside_fmol[rows]), axis=1, xp=xp)
    )

    moi_res = species_sum(p.vse_moiety_matrix * mat_res[:, None], xp=xp)
    moi_mag = species_sum(p.vse_moiety_matrix * mat_mag[:, None], xp=xp)
    return mat_res, moi_res, mat_mag, moi_mag


# ------------------------------------------------------------------ 3-D membrane_surface bridge


def mesh_graph_from_membrane_surface(
    positions_um: np.ndarray,
    topology,
    *,
    patch_prefix: str = "v",
    edge_prefix: str = "e",
) -> MeshPatchGraph:
    """Bridge ``cells.laws.mechanics.membrane_surface.Topology`` directly to an FR-69 patch graph.

    Extracts active vertices and faces from ``topology``, validates oriented 2-manifold topology
    (including single-cycle / single-chain vertex-umbrella manifold checks refusing pinched
    vertices), cross-verifies against ``membrane_surface.geometry(positions_um, topology, xp=np)``
    (D526 Meyer areas and closed signed volume), and returns a ``MeshPatchGraph`` ready for
    ``to_operator_blocks(...)``.
    """
    from cells.laws.mechanics import membrane_surface as ms

    pos = np.asarray(positions_um, dtype=np.float64)
    va = np.asarray(topology.vertex_active, dtype=bool)
    fa = np.asarray(topology.face_active, dtype=bool)
    periods = np.asarray(topology.periods, dtype=np.float64)
    face_image = np.asarray(topology.face_image, dtype=np.float64)
    if np.any(periods != 0.0) or np.any(face_image[fa] != 0.0):
        raise ValueError(
            "periodic membrane_surface topologies are unsupported in "
            f"{LAW_ID} version 1"
        )
    if not np.all(va):
        active_indices = np.flatnonzero(va)
        remap = np.full(va.shape[0], -1, dtype=np.int64)
        remap[active_indices] = np.arange(active_indices.size, dtype=np.int64)
        pos_active = pos[active_indices]
        faces_active = remap[np.asarray(topology.faces, dtype=np.int64)[fa]]
        if np.any(faces_active < 0):
            raise ValueError(
                "active face references an inactive vertex in membrane_surface.Topology"
            )
    else:
        pos_active = pos
        faces_active = np.asarray(topology.faces, dtype=np.int64)[fa]

    closed = bool(np.asarray(topology.closed))
    graph = triangulated_mesh_patch_graph(
        pos_active,
        faces_active,
        closed=closed,
        patch_prefix=patch_prefix,
        edge_prefix=edge_prefix,
    )
    # Cross-verify Meyer dual areas and volume directly against membrane_surface.geometry.
    g = ms.geometry(pos, topology, xp=np)
    ms_areas = np.asarray(g.vertex_area, dtype=np.float64)[va]
    if not np.allclose(graph.patch_areas_um2, ms_areas, rtol=1e-13, atol=1e-14):
        raise ValueError("Meyer dual areas disagreed with membrane_surface.geometry")
    if closed and graph.enclosed_volume_um3 is not None:
        ms_vol = float(np.asarray(g.volume))
        if not math.isclose(graph.enclosed_volume_um3, ms_vol, rel_tol=1e-13, abs_tol=1e-14):
            raise ValueError("Enclosed volume disagreed with membrane_surface.geometry")
    return graph


# ------------------------------------------------------------------ the operator class


class VolumeSurfaceExchange(Operator):
    LAW_ID = LAW_ID
    STEP_ID = STEP_ID
    SPLIT = True
    RK4 = "split"
    ROW_MOVES = "conversion"
    IDENTITY_ROLE = "user"
    STATE_AXES = STATE_AXES
    HEAT_FIELDS = ("vse_dissipated_energy_pJ",)
    WORK_FIELDS = ()
    LAYOUT_FIELDS = LAYOUT_FIELDS
    CONTROL_FIELDS = ()
    EXPERIMENT_KEYS = ()
    CONFLICTS_VIEW = ("volume", "extracellular_volume", "active", "outside_active")
    ENTITY_WRITES = {
        "amount_increment": ("vse_bulk_to_surface_cell_fmol",),
        "extracellular_amount_increment": ("vse_bulk_to_surface_outside_fmol",),
    }
    LEDGERS = LEDGERS
    LEDGER_DIAGNOSTICS = LEDGER_DIAGNOSTICS
    LEDGER_MESSAGE = LEDGER_MESSAGE
    READOUT_COLUMNS = READOUT_COLUMNS
    OBSERVATION_AXES = OBSERVATION_AXES
    UNITS = UNITS
    RECORD_KINDS = RECORD_KINDS
    ORIENTATION = ORIENTATION
    RECORD_REFERENCES = RECORD_REFERENCES
    VIEW_LAYERS = (
        {
            "id": "volume_surface_exchange",
            "label": "Conservative volume-surface exchange and lateral diffusion",
            "representation": "simulated",
        },
    )

    # ------------------------------------------------------------ run view metadata

    def view_sets(self, spec, declaration: VolumeSurfaceDeclaration):
        moi_ids, _ = moiety_table(declaration)
        return {
            "vse_species": {
                "id": "vse_species",
                "ids": tuple(s.identity.id for s in declaration.species),
                "holds": "neutral species participating in volume-surface exchange",
            },
            "vse_patch": {
                "id": "vse_patch",
                "ids": tuple(p.id for p in declaration.patches),
                "holds": "connected surface patches holding areal solute inventories",
                "roles": {
                    "bulk": "adjacent finite bulk compartment",
                    "surface": "membrane patch surface",
                },
            },
            "vse_edge": {
                "id": "vse_edge",
                "ids": tuple(e.id for e in declaration.edges),
                "holds": "shared lateral surface edges connecting neighboring patches",
                "roles": {
                    "patch_a": "first patch of the shared edge",
                    "patch_b": "second patch of the shared edge",
                },
            },
            "vse_moiety": {
                "id": "vse_moiety",
                "ids": moi_ids,
                "holds": "conserved species moieties accounted over bulk and surface",
            },
        }

    # ------------------------------------------------------------ definition

    def parse(self, raw, base, inner_model):
        return parse_declaration(raw, base)

    def to_dict(self, declaration, base):
        return declaration_to_dict(declaration)

    def species_identities(self, declaration: VolumeSurfaceDeclaration):
        return tuple(s.identity for s in declaration.species)

    def written_rows(self, spec, declaration: VolumeSurfaceDeclaration):
        active_bulks = []
        for p in declaration.patches:
            if p.bulk_kind is not None and p.bulk_id is not None and p.binding_scale > 0.0:
                if p.bulk_id not in active_bulks:
                    active_bulks.append(p.bulk_id)
        return tuple(
            (s.identity.id, bid)
            for s in declaration.species
            if s.k_on_um_per_s > 0.0
            for bid in active_bulks
        )

    def check_definition(self, spec, declaration, schedule, model):
        check_definition(spec, declaration, schedule, model)

    def bind_check_steps(self, spec, declaration, schedule, model):
        return bind_check_steps(spec, declaration, schedule, model)

    def batch_signature(self, declaration: VolumeSurfaceDeclaration):
        moi_ids, _ = moiety_table(declaration)
        return (
            LAW_ID,
            len(declaration.species),
            len(declaration.patches),
            len(declaration.edges),
            len(unique_bulk_nodes(declaration)),
            len(moi_ids),
        )

    def working_size(self, spec):
        decl = next(d for d in spec.model.operators if d.law == LAW_ID)
        s_vse = len(decl.species)
        n_p = len(decl.patches)
        n_e = len(decl.edges)
        n_u = len(unique_bulk_nodes(decl))
        return 12 * s_vse * (n_p + n_e + n_u) + 8 * (n_p + n_e + s_vse)

    def summary(self, spec, declaration: VolumeSurfaceDeclaration, schedule, history):
        m = spec.model
        cell_vols = {c.id: float(c.volume_pL) * UM3_PER_PL for c in m.cells}
        out_vols = {c.id: float(c.volume_pL) * UM3_PER_PL for c in m.extracellular}
        sp_ids = [s.identity.id for s in declaration.species]
        moi_ids, _ = moiety_table(declaration)
        last_surf_inc = np.asarray(history.vse_surface_increment_fmol)[-1]
        last_heat = np.asarray(history.vse_dissipated_energy_pJ)[-1]

        init_amt = np.zeros((len(sp_ids), len(declaration.patches)), dtype=np.float64)
        for p_i, p in enumerate(declaration.patches):
            for s_i, (_, amt) in enumerate(p.initial_amounts_fmol):
                init_amt[s_i, p_i] = amt
        final_surf = init_amt + last_surf_inc
        areas = np.asarray([p.area_um2 for p in declaration.patches], dtype=np.float64)
        final_sigma = final_surf / areas[None, :]

        return {
            "volume_surface_law": LAW_ID,
            "volume_surface_step": STEP_ID,
            "volume_surface_species": sp_ids,
            "volume_surface_moieties": list(moi_ids),
            "volume_surface_max_exit_rate_per_s": max_exit_rate_host(spec, declaration),
            "volume_surface_patches": {
                p.id: {
                    "area_um2": p.area_um2,
                    "bulk_node": None
                    if p.bulk_kind is None
                    else {
                        "kind": p.bulk_kind,
                        "id": p.bulk_id,
                        "volume_um3": cell_vols[p.bulk_id]
                        if p.bulk_kind == "cell"
                        else out_vols[p.bulk_id],
                    },
                    "binding_scale": p.binding_scale,
                    "final_amounts_fmol": {
                        sid: float(final_surf[s_i, p_i]) for s_i, sid in enumerate(sp_ids)
                    },
                    "final_densities_fmol_per_um2": {
                        sid: float(final_sigma[s_i, p_i]) for s_i, sid in enumerate(sp_ids)
                    },
                }
                for p_i, p in enumerate(declaration.patches)
            },
            "volume_surface_edges": {
                e.id: {
                    "patch_a": e.patch_a,
                    "patch_b": e.patch_b,
                    "conductance": e.conductance,
                    "shared_edge_length_um": e.shared_edge_length_um,
                    "center_distance_um": e.center_distance_um,
                }
                for e in declaration.edges
            },
            "volume_surface_dissipated_energy_pJ": {
                sid: float(last_heat[s_i]) for s_i, sid in enumerate(sp_ids)
            },
        }

    # ------------------------------------------------------------ binding & step

    def initial_values(self, spec, declaration, schedule, inner_state, inner_layout):
        refuse_attached(spec)
        return bind(spec, declaration)

    def half_step(self, state, h, control, p, *, xp):
        return apply_half_step(state, h, p, xp=xp)

    def rate_checks(self, state, control, p, valid, *, xp):
        return valid & own_valid(state, p, xp=xp)

    def domain_valid(self, state, p, valid, *, xp):
        own = own_valid(state, p, xp=xp)
        return own if valid is None else valid & own

    # ------------------------------------------------------------ ledgers

    def ledger_terms(self, result, row, p, *, xp):
        s_total = row.amount_increment.shape[0]
        n_p = p.vse_patch_area_um2.shape[0]
        result["local"] = result["local"] + row.vse_bulk_to_surface_cell_fmol
        if OUTSIDE_PAIR_KEY in result:
            add_outside_term(result, row.vse_bulk_to_surface_outside_fmol, xp=xp)
        else:
            result["outside"] = result["outside"] + row.vse_bulk_to_surface_outside_fmol
        surf_full = set_rows(
            xp.zeros((s_total, n_p), dtype=xp.float64),
            p.vse_species_rows,
            row.vse_surface_increment_fmol,
            xp=xp,
        )
        add_total_term(result, surf_full, xp=xp, sign=1)

        dg_surf_total, _ = _surface_energy_from_initial(row, p, xp=xp)
        heat_total = species_sum(row.vse_dissipated_energy_pJ, xp=xp)
        result["energy"] = result["energy"] + dg_surf_total + heat_total
        return result, self.own_ledgers(row, p, xp=xp)

    def own_ledgers(self, row, p, *, xp):
        mat_res, moi_res, _, _ = _material_residuals_and_magnitudes(row, p, xp=xp)
        return dict(volume_surface_material=mat_res, volume_surface_moiety=moi_res)

    def magnitude_terms(self, magnitudes, row, p, *, xp):
        s_total = row.amount_increment.shape[0]
        magnitudes[0] = magnitudes[0] + xp.abs(row.vse_bulk_to_surface_cell_fmol)
        magnitudes[1] = magnitudes[1] + xp.abs(row.vse_bulk_to_surface_outside_fmol)
        surf_abs_s = entity_sum(xp.abs(row.vse_surface_increment_fmol), axis=1, xp=xp)
        surf_full_abs = set_rows(
            xp.zeros((s_total,), dtype=xp.float64), p.vse_species_rows, surf_abs_s, xp=xp
        )
        magnitudes[2] = magnitudes[2] + surf_full_abs

        _, surf_mag_total = _surface_energy_from_initial(row, p, xp=xp)
        e_mag = (
            surf_mag_total
            + species_sum(row.vse_energy_magnitude_pJ, xp=xp)
            + species_sum(xp.abs(row.vse_dissipated_energy_pJ), xp=xp)
        )
        magnitudes[6] = e_mag if magnitudes[6] is None else magnitudes[6] + e_mag
        return magnitudes

    def own_magnitudes(self, row, p, *, xp):
        _, _, mat_mag, moi_mag = _material_residuals_and_magnitudes(row, p, xp=xp)
        return (mat_mag, moi_mag)

    def own_bounds(self, magnitudes, steps):
        rounding = first.LEDGER_STEP_ROUNDING * np.finfo(float).eps * steps
        mat_mag, moi_mag = magnitudes
        return (
            MATERIAL_FLOOR_FMOL + rounding * mat_mag,
            MATERIAL_FLOOR_FMOL + rounding * moi_mag,
        )

    # ------------------------------------------------------------ observations

    def observe(self, row, state, control, p, view, model, spec):
        n_bulk, _, v_bulk_um3 = _bulk_pools(state, p, xp=np)
        n_surf = np.asarray(
            p.vse_initial_amount_fmol + state.vse_surface_increment_fmol, dtype=float
        )
        areas = np.asarray(p.vse_patch_area_um2, dtype=float)
        with np.errstate(over="ignore"):
            sigma = n_surf / areas[None, :]
        n_p = areas.shape[0]
        n_u = p.vse_bulk_kind.shape[0]
        n_e = p.vse_edge_a.shape[0]
        rt = 1e-3 * R_GAS * float(p.temperature)

        # Bulk volume per patch (0.0 when bulk_node is None).
        if n_u > 0:
            patch_vol_um3 = np.where(
                p.vse_patch_has_bulk, v_bulk_um3[p.vse_patch_bulk_slot], 0.0
            )
            n_adj = n_bulk[:, p.vse_patch_bulk_slot]
            v_adj = v_bulk_um3[p.vse_patch_bulk_slot]
            m_bind = np.where(p.vse_patch_has_bulk, p.vse_patch_binding_scale, 0.0)
            route_on_b = (
                (m_bind[None, :] > 0.0)
                & (p.vse_species_kon[:, None] > 0.0)
                & (p.vse_species_koff[:, None] > 0.0)
            )
            pos_a_b = route_on_b & (n_adj > 0.0)
            pos_b_b = route_on_b & (n_surf > 0.0)
            both_pos_b = pos_a_b & pos_b_b
            one_empty_b = pos_a_b ^ pos_b_b
            log_a_b = np.where(
                pos_a_b,
                np.log(np.where(pos_a_b, p.vse_species_kon[:, None], 1.0))
                + np.log(np.where(pos_a_b, n_adj, 1.0))
                - np.log(np.where(pos_a_b, v_adj[None, :], 1.0)),
                0.0,
            )
            log_b_b = np.where(
                pos_b_b,
                np.log(np.where(pos_b_b, p.vse_species_koff[:, None], 1.0))
                + np.log(np.where(pos_b_b, n_surf, 1.0))
                - np.log(np.where(pos_b_b, areas[None, :], 1.0)),
                0.0,
            )
            m_kon, e_kon = _frexp_pos(p.vse_species_kon[:, None], pos_a_b, xp=np)
            m_nb, e_nb = _frexp_pos(n_adj, pos_a_b, xp=np)
            m_v, e_v = _frexp_pos(v_adj[None, :], pos_a_b, xp=np)
            m_koff, e_koff = _frexp_pos(p.vse_species_koff[:, None], pos_b_b, xp=np)
            m_ns, e_ns = _frexp_pos(n_surf, pos_b_b, xp=np)
            m_a_b, e_a_b = _frexp_pos(areas[None, :], route_on_b, xp=np)
            m_m_b, e_m_b = _frexp_pos(m_bind[None, :], route_on_b, xp=np)
            j_bind, ua_b, ub_b = _frexp_diff_host(
                m_kon * (m_nb / m_v),
                e_kon + e_nb - e_v,
                pos_a_b,
                m_koff * (m_ns / m_a_b),
                e_koff + e_ns - e_a_b,
                pos_b_b,
                m_scale=m_m_b,
                e_scale=e_m_b,
            )
            r_bind, _, _ = _frexp_diff_host(
                m_kon * (m_nb / m_v),
                e_kon + e_nb - e_v,
                pos_a_b,
                m_koff * (m_ns / m_a_b),
                e_koff + e_ns - e_a_b,
                pos_b_b,
                m_scale=m_a_b * m_m_b,
                e_scale=e_a_b + e_m_b,
            )
            near_b = (
                both_pos_b
                & (ua_b > 0.0)
                & (ub_b > 0.0)
                & (np.minimum(ua_b, ub_b) >= 0.5 * np.maximum(ua_b, ub_b))
            )
            log_ratio_near_b = np.log1p(
                np.where(near_b, ua_b - ub_b, 0.0) / np.where(near_b, ub_b, 1.0)
            )
            log_ratio_b = np.where(near_b, log_ratio_near_b, log_a_b - log_b_b)
            fin_b = both_pos_b & np.isfinite(r_bind) & (r_bind != 0.0) & (log_ratio_b != 0.0)
            inf_b = both_pos_b & np.isinf(r_bind) & (log_ratio_b != 0.0)
            with np.errstate(over="ignore"):
                diss_pos_b = np.where(
                    fin_b,
                    np.where(fin_b, r_bind, 0.0) * (rt * np.where(fin_b, log_ratio_b, 0.0)),
                    np.where(inf_b, np.inf, 0.0),
                )
            diss_bind = np.where(both_pos_b, diss_pos_b, np.where(one_empty_b, np.inf, 0.0))
        else:
            patch_vol_um3 = np.zeros((n_p,), dtype=np.float64)
            j_bind = np.zeros_like(n_surf)
            diss_bind = np.zeros_like(n_surf)

        if n_e > 0:
            na = n_surf[:, p.vse_edge_a]
            nb = n_surf[:, p.vse_edge_b]
            aa = areas[p.vse_edge_a][None, :]
            ab = areas[p.vse_edge_b][None, :]
            route_on_l = (p.vse_species_dlat[:, None] > 0.0) & (
                p.vse_edge_conductance[None, :] > 0.0
            )
            pos_a_l = route_on_l & (na > 0.0)
            pos_b_l = route_on_l & (nb > 0.0)
            both_pos_l = pos_a_l & pos_b_l
            one_empty_l = pos_a_l ^ pos_b_l
            log_sa_l = np.where(
                both_pos_l,
                np.log(np.where(both_pos_l, na, 1.0)) - np.log(np.where(both_pos_l, aa, 1.0)),
                0.0,
            )
            log_sb_l = np.where(
                both_pos_l,
                np.log(np.where(both_pos_l, nb, 1.0)) - np.log(np.where(both_pos_l, ab, 1.0)),
                0.0,
            )
            m_na, e_na = _frexp_pos(na, pos_a_l, xp=np)
            m_nb_l, e_nb_l = _frexp_pos(nb, pos_b_l, xp=np)
            m_aa, e_aa = _frexp_pos(aa, pos_a_l, xp=np)
            m_ab, e_ab = _frexp_pos(ab, pos_b_l, xp=np)
            m_d, e_d = _frexp_pos(p.vse_species_dlat[:, None], route_on_l, xp=np)
            m_w, e_w = _frexp_pos(p.vse_edge_conductance[None, :], route_on_l, xp=np)
            f_lat, ua_l, ub_l = _frexp_diff_host(
                m_na / m_aa,
                e_na - e_aa,
                pos_a_l,
                m_nb_l / m_ab,
                e_nb_l - e_ab,
                pos_b_l,
                m_scale=m_d * m_w,
                e_scale=e_d + e_w,
            )
            near_l = (
                both_pos_l
                & (ua_l > 0.0)
                & (ub_l > 0.0)
                & (np.minimum(ua_l, ub_l) >= 0.5 * np.maximum(ua_l, ub_l))
            )
            log_ratio_near_l = np.log1p(
                np.where(near_l, ua_l - ub_l, 0.0) / np.where(near_l, ub_l, 1.0)
            )
            log_ratio_l = np.where(near_l, log_ratio_near_l, log_sa_l - log_sb_l)
            fin_l = both_pos_l & np.isfinite(f_lat) & (f_lat != 0.0) & (log_ratio_l != 0.0)
            inf_l = both_pos_l & np.isinf(f_lat) & (log_ratio_l != 0.0)
            with np.errstate(over="ignore"):
                diss_pos_l = np.where(
                    fin_l,
                    np.where(fin_l, f_lat, 0.0) * (rt * np.where(fin_l, log_ratio_l, 0.0)),
                    np.where(inf_l, np.inf, 0.0),
                )
            diss_lat = np.where(both_pos_l, diss_pos_l, np.where(one_empty_l, np.inf, 0.0))
        else:
            f_lat = np.zeros((n_surf.shape[0], 0), dtype=np.float64)
            diss_lat = np.zeros((n_surf.shape[0], 0), dtype=np.float64)

        # Combined bulk + surface totals per species and per declared moiety.
        rows = p.vse_species_rows
        finite_out = p.outside_active & ~p.reservoir
        cell_amt = np.where(
            p.active[None, :], p.amount_reference[rows] + state.amount_increment[rows], 0.0
        )
        out_amt = np.where(
            finite_out[None, :],
            p.extracellular_amount_reference[rows] + state.extracellular_amount_increment[rows],
            0.0,
        )
        total_sp = (
            compensated_axis_sum(cell_amt, axis=1, xp=np)
            + compensated_axis_sum(out_amt, axis=1, xp=np)
            + compensated_axis_sum(n_surf, axis=1, xp=np)
        )
        moiety_totals = species_sum(p.vse_moiety_matrix * total_sp[:, None], xp=np)

        columns = {k: getattr(state, k) for k in self.STATE_AXES}
        columns.update(
            vse_surface_amount_fmol=n_surf,
            vse_surface_density_fmol_per_um2=sigma,
            vse_patch_area_um2=areas,
            vse_patch_bulk_volume_um3=patch_vol_um3,
            vse_binding_flux_fmol_per_um2_s=j_bind,
            vse_lateral_flux_fmol_per_s=f_lat,
            vse_binding_dissipation_rate_pJ_per_s=diss_bind,
            vse_lateral_dissipation_rate_pJ_per_s=diss_lat,
            vse_moiety_total_fmol=moiety_totals,
        )
        return columns
