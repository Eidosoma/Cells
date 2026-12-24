"""cells.model.coupled_membrane_transport@1: coupled moving 3-D membrane + transport definition.

Design note: docs/COUPLED_MEMBRANE_TRANSPORT_M2_DESIGN.md.

Couples fixed-topology 3-D triangulated Helfrich membrane mechanics (bending, Gaussian curvature,
global area elasticity, and closed-manifold volume/pressure) with conservative neutral-solute
volume-surface binding/unbinding and Delaunay cotangent lateral surface diffusion in unified
physical units (um, s, fmol, pJ, K):
- boundary_mode == "closed": closed, connected, orientable 2-manifold whose dynamic enclosed
  volume V(x) > 0 IS the finite bulk compartment (bulk_volume_um3 must be null). Both 3-D van 't
  Hoff osmotic pressure Pi = RT (sum_s n_{s,b}) / V(x) and 2-D ideal surface pressure
  pi_v = RT (sum_s n_{s,v}) / A_v(x) act variationally on the vertices.
- boundary_mode == "periodic_planar": periodic rectangular planar sheet with positive periods
  [Lx, Ly] in x, y and free z (chi = 0; volume_modulus == 0, pressure_difference == 0,
  preferred_volume == null). Either declares a constant finite bulk_volume_um3 > 0 (bulk-surface
  exchange against a fixed fluid slab + surface-pressure mechanics) or bulk_volume_um3 = null
  (pure lateral surface diffusion + surface-pressure mechanics; k_on, initial_bulk_amount_fmol,
  and binding_scale must all be zero).

Execution is CPU FP64 only (backend == "gpu" is refused fail-closed), with solver in ("rk4",
"euler") for the mechanical step inside Strang-split SSPRK(3,3) transport half-steps.
"""

from __future__ import annotations

import copy
import math
from collections import deque
from dataclasses import asdict, dataclass, fields

import numpy as np

from cells.definitions.spec_values import identifier, positive, signed_number
from cells.definitions.specs import (
    ConfigError,
    ExecutionSpec,
    SimulationSpec,
    _fields,
    _integer,
    _number,
)

MODEL_ID = "cells.model.coupled_membrane_transport@1"
UNITS = "physical"
SOLVERS = ("rk4", "euler")
BOUNDARY_MODES = ("closed", "periodic_planar")
MAX_IMAGE = 2**20
MAX_ANGLE_FLOOR = math.pi / 3.0
_NORMAL_MIN = float(np.finfo(np.float64).tiny)

VERTEX_PARAMETER_KINDS = ("bending_modulus", "gaussian_modulus", "spontaneous_curvature")
GLOBAL_PARAMETER_KINDS = (
    "area_modulus",
    "preferred_area",
    "volume_modulus",
    "preferred_volume",
    "pressure_difference",
)
PARAMETER_KINDS = (*VERTEX_PARAMETER_KINDS, *GLOBAL_PARAMETER_KINDS)


@dataclass(frozen=True)
class Species:
    id: str
    k_on_um_per_s: float
    k_off_per_s: float
    lateral_diffusivity_um2_per_s: float
    initial_bulk_amount_fmol: float
    moieties: tuple[tuple[str, int], ...] | None = None
    explicit_moieties: bool = False


@dataclass(frozen=True)
class Vertex:
    id: str
    position: tuple[float, float, float]
    friction: float
    bending_modulus: float
    gaussian_modulus: float
    spontaneous_curvature: float
    initial_surface_amounts_fmol: tuple[tuple[str, float], ...]
    binding_scale: float = 1.0
    explicit_binding_scale: bool = False


@dataclass(frozen=True)
class Face:
    id: str
    vertices: tuple[str, str, str]
    image: tuple[tuple[int, int], tuple[int, int], tuple[int, int]] = (
        (0, 0),
        (0, 0),
        (0, 0),
    )


@dataclass(frozen=True)
class CoupledMembraneModel:
    units: str
    temperature_K: float
    boundary_mode: str
    periods: tuple[float, float] | None
    bulk_volume_um3: float | None
    length_floor: float
    angle_floor: float
    area_modulus: float
    preferred_area: float
    volume_modulus: float
    preferred_volume: float | None
    pressure_difference: float
    species: tuple[Species, ...]
    vertices: tuple[Vertex, ...]
    faces: tuple[Face, ...]


@dataclass(frozen=True)
class ParameterChange:
    time: float
    bending_modulus: tuple[tuple[str, float], ...] = ()
    gaussian_modulus: tuple[tuple[str, float], ...] = ()
    spontaneous_curvature: tuple[tuple[str, float], ...] = ()
    area_modulus: float | None = None
    preferred_area: float | None = None
    volume_modulus: float | None = None
    preferred_volume: float | None = None
    pressure_difference: float | None = None


@dataclass(frozen=True)
class Experiment:
    end_time: float
    observation_times: tuple[float, ...]
    changes: tuple[ParameterChange, ...]


@dataclass(frozen=True)
class Execution(ExecutionSpec):
    vertex_capacity: int = 0


EXECUTION_FIELDS = {f.name for f in fields(Execution)} - {"membrane_capacity"}


def _nonneg_normal(value, name: str) -> float:
    out = _number(value, name)
    if 0.0 < out < _NORMAL_MIN:
        raise ConfigError(f"{name} must be 0 or a normal float64 >= {_NORMAL_MIN:.3e}, got {out}")
    return out


def _pos_normal(value, name: str) -> float:
    out = positive(value, name)
    if out < _NORMAL_MIN:
        raise ConfigError(f"{name} must be a normal float64 >= {_NORMAL_MIN:.3e}, got {out}")
    return out


def _signed(value, name: str) -> float:
    return signed_number(value, name)


def _triple(value, name: str) -> tuple[float, float, float]:
    if type(value) is not list or len(value) != 3:
        raise ConfigError(f"{name} must be a triple of finite numbers")
    return tuple(_signed(v, name) for v in value)


def _image_pair(value, name: str) -> tuple[int, int]:
    if type(value) is not list or len(value) != 2:
        raise ConfigError(f"{name} must be a pair of integers")
    for n in value:
        if type(n) is not int or abs(n) > MAX_IMAGE:
            raise ConfigError(f"{name} entries must be integers with |n| <= {MAX_IMAGE}")
    return (value[0], value[1])


def _face_images(raw_face, boundary_mode: str):
    if boundary_mode == "closed":
        if "image" in raw_face:
            raw_img = raw_face["image"]
            if type(raw_img) is not list or len(raw_img) != 3:
                raise ConfigError("Closed-surface face image, if given, must be three zero pairs")
            imgs = tuple(_image_pair(p, "face image") for p in raw_img)
            if any(p != (0, 0) for p in imgs):
                raise ConfigError("Closed surfaces cannot declare nonzero periodic face images")
        return ((0, 0), (0, 0), (0, 0))
    if "image" not in raw_face:
        raise ConfigError("Periodic planar faces must declare periodic image offsets")
    raw_img = raw_face["image"]
    if type(raw_img) is not list or len(raw_img) != 3:
        raise ConfigError("face image must list three [ix, iy] integer pairs")
    imgs = tuple(_image_pair(p, "face image") for p in raw_img)
    if imgs[0] != (0, 0):
        raise ConfigError("Corner 0 of a periodic face must have image [0, 0]")
    return imgs


def _named(rows, name: str):
    if type(rows) is not list or not rows:
        raise ConfigError(f"{name} must be a nonempty list")
    ids = [identifier(r.get("id") if isinstance(r, dict) else None) for r in rows]
    if len(set(ids)) != len(ids):
        raise ConfigError(f"Duplicate {name} ID")
    return rows


def _fields_opt(value, required, name: str, *, optional=()):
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


def _parse_moieties(raw, species_name: str):
    if raw is None:
        return None
    if not isinstance(raw, dict) or not raw:
        raise ConfigError(
            f"species {species_name!r} moieties must be null or a non-empty object of positive "
            "integer counts"
        )
    out = []
    for moiety, count in raw.items():
        if type(count) is not int or count < 1:
            raise ConfigError(
                f"species {species_name!r} moiety {moiety!r} count must be a positive int"
            )
        out.append((identifier(moiety), count))
    out.sort(key=lambda item: item[0])
    return tuple(out)


def moiety_table(model: CoupledMembraneModel) -> tuple[tuple[str, ...], np.ndarray]:
    """Return ``(moiety_ids, matrix [S, M])`` of declared species moieties in sorted order."""
    moiety_set: set[str] = set()
    per_species: list[dict[str, int]] = []
    for sp in model.species:
        counts = {sp.id: 1} if sp.moieties is None else dict(sp.moieties)
        per_species.append(counts)
        moiety_set.update(counts)
    moiety_ids = tuple(sorted(moiety_set))
    mat = np.zeros((len(model.species), len(moiety_ids)), dtype=np.float64)
    idx_by_id = {mid: j for j, mid in enumerate(moiety_ids)}
    for i, counts in enumerate(per_species):
        for mid, cnt in counts.items():
            mat[i, idx_by_id[mid]] = float(cnt)
    return moiety_ids, mat


def extract_edges_with_opposites(model: CoupledMembraneModel):
    """Validate closed/periodic orientable 2-manifold topology and return edges + opposite corners.

    Returns ``(edges, opposites, chi)`` where:
    - ``edges``: tuple of ``(tail_slot, head_slot, (dx, dy))`` in deterministic order;
    - ``opposites``: tuple of ``((face_0, corner_0), (face_1, corner_1))`` naming the exact two
      opposing face corners for each undirected edge (for exact O(E) cotangent weight assembly);
    - ``chi = V - E + F`` Euler characteristic.

    Refuses degenerate faces, boundary edges, non-manifold edges, inconsistent orientations,
    non-manifold pinched vertices (single-cycle umbrella check), degree < 3 vertices, disconnected
    surfaces, and wrong Euler characteristic.
    """
    nv = len(model.vertices)
    slot = {v.id: i for i, v in enumerate(model.vertices)}
    edge_map: dict[tuple[int, int, int, int], int] = {}
    edge_uses: list[list[int]] = []
    edge_opps: list[list[tuple[int, int]]] = []
    edges: list[tuple[int, int, tuple[int, int]]] = []
    face_count_at = np.zeros(nv, dtype=int)
    adj: list[list[int]] = [[] for _ in range(nv)]
    umbrella_next: list[dict[tuple[int, int, int], tuple[int, int, int]]] = [{} for _ in range(nv)]

    for f_idx, face in enumerate(model.faces):
        vs = [slot[vid] for vid in face.vertices]
        if len(set(vs)) != 3:
            raise ConfigError(f"Face {face.id} must reference three distinct vertices")
        imgs = face.image
        for k in range(3):
            a, b = vs[k], vs[(k + 1) % 3]
            c = vs[(k + 2) % 3]
            opp_corner = (k + 2) % 3
            ia, ib, ic = imgs[k], imgs[(k + 1) % 3], imgs[(k + 2) % 3]
            dx, dy = ib[0] - ia[0], ib[1] - ia[1]
            cx, cy = ic[0] - ia[0], ic[1] - ia[1]
            face_count_at[a] += 1
            ray_out = (b, dx, dy)
            ray_next = (c, cx, cy)
            if ray_out in umbrella_next[a]:
                raise ConfigError(
                    f"Edge ({model.vertices[a].id}, {model.vertices[b].id}) has duplicate "
                    "directed half-edge (non-manifold or inconsistent face orientations)"
                )
            umbrella_next[a][ray_out] = ray_next
            if (a, 0, 0) < (b, dx, dy):
                key = (a, b, dx, dy)
                direction = 1
            else:
                key = (b, a, -dx, -dy)
                direction = -1
            idx = edge_map.get(key)
            if idx is None:
                idx = len(edges)
                edge_map[key] = idx
                edges.append((key[0], key[1], (key[2], key[3])))
                edge_uses.append([])
                edge_opps.append([])
                adj[key[0]].append(key[1])
                adj[key[1]].append(key[0])
            edge_uses[idx].append(direction)
            edge_opps[idx].append((f_idx, opp_corner))

    for (a, b, img), uses in zip(edges, edge_uses, strict=True):
        if len(uses) != 2:
            raise ConfigError(
                f"Edge ({model.vertices[a].id}, {model.vertices[b].id}, image={img}) borders "
                f"{len(uses)} faces; orientable manifold without boundary requires exactly 2"
            )
        if sorted(uses) != [-1, 1]:
            raise ConfigError(
                f"Edge ({model.vertices[a].id}, {model.vertices[b].id}) has inconsistent face "
                "orientations (adjacent faces must traverse shared edges in opposite directions)"
            )

    if np.any(face_count_at < 3):
        raise ConfigError("Every vertex must belong to at least three triangles")

    # Single-cycle vertex-umbrella check (O(F)): refuses non-manifold pinched vertices.
    for v_idx in range(nv):
        links = umbrella_next[v_idx]
        expected = int(face_count_at[v_idx])
        start = next(iter(links))
        cur = start
        visited_faces = 0
        while visited_faces < expected:
            cur = links.get(cur)
            if cur is None:
                break
            visited_faces += 1
            if cur == start:
                break
        if cur != start or visited_faces != expected:
            raise ConfigError(
                f"Vertex {model.vertices[v_idx].id} is a non-manifold pinched vertex "
                f"(umbrella cycle visits {visited_faces} of {expected} incident faces)"
            )

    visited = np.zeros(nv, dtype=bool)
    queue = deque([0])
    visited[0] = True
    while queue:
        u = queue.popleft()
        for w in adj[u]:
            if not visited[w]:
                visited[w] = True
                queue.append(w)
    if not bool(np.all(visited)):
        raise ConfigError("Coupled membrane mesh must be a single connected surface")

    chi = nv - len(edges) + len(model.faces)
    if model.boundary_mode == "periodic_planar":
        if chi != 0:
            raise ConfigError(
                f"Periodic planar triangulation must satisfy V - E + F = 0 (got {chi})"
            )
    else:
        if chi > 2 or chi % 2 != 0:
            raise ConfigError(
                f"Closed orientable 2-manifold must have even Euler characteristic <= 2 (got {chi})"
            )
    opposites = tuple((op[0], op[1]) for op in edge_opps)
    return tuple(edges), opposites, chi


def to_dict(spec):
    m, e, x = spec.model, spec.experiment, spec.execution
    if (
        type(m) is not CoupledMembraneModel
        or type(e) is not Experiment
        or type(x) is not Execution
    ):
        raise ConfigError(f"{MODEL_ID} requires its own model/experiment/execution")
    execution = asdict(x)
    del execution["membrane_capacity"]

    species_out = []
    for sp in m.species:
        row = {
            "id": sp.id,
            "k_on_um_per_s": sp.k_on_um_per_s,
            "k_off_per_s": sp.k_off_per_s,
            "lateral_diffusivity_um2_per_s": sp.lateral_diffusivity_um2_per_s,
            "initial_bulk_amount_fmol": sp.initial_bulk_amount_fmol,
        }
        if sp.explicit_moieties or sp.moieties is not None:
            row["moieties"] = None if sp.moieties is None else dict(sorted(sp.moieties))
        species_out.append(row)

    vertices_out = []
    for v in m.vertices:
        row = {
            "id": v.id,
            "position": list(v.position),
            "friction": v.friction,
            "bending_modulus": v.bending_modulus,
            "gaussian_modulus": v.gaussian_modulus,
            "spontaneous_curvature": v.spontaneous_curvature,
            "initial_surface_amounts_fmol": dict(sorted(v.initial_surface_amounts_fmol)),
        }
        if v.explicit_binding_scale:
            row["binding_scale"] = v.binding_scale
        vertices_out.append(row)

    faces_out = []
    for f in m.faces:
        row = {"id": f.id, "vertices": list(f.vertices)}
        if m.boundary_mode == "periodic_planar":
            row["image"] = [list(img) for img in f.image]
        faces_out.append(row)

    controls_out = []
    for p in e.changes:
        row = {"time": p.time}
        for kind in VERTEX_PARAMETER_KINDS:
            row[kind] = dict(sorted(getattr(p, kind)))
        for kind in GLOBAL_PARAMETER_KINDS:
            val = getattr(p, kind)
            if val is not None:
                row[kind] = val
        controls_out.append(row)

    return {
        "schema_version": 1,
        "model": {
            "id": MODEL_ID,
            "units": m.units,
            "temperature_K": m.temperature_K,
            "boundary_mode": m.boundary_mode,
            "periods": list(m.periods) if m.periods is not None else None,
            "bulk_volume_um3": m.bulk_volume_um3,
            "length_floor": m.length_floor,
            "angle_floor": m.angle_floor,
            "area_modulus": m.area_modulus,
            "preferred_area": m.preferred_area,
            "volume_modulus": m.volume_modulus,
            "preferred_volume": m.preferred_volume,
            "pressure_difference": m.pressure_difference,
            "species": species_out,
            "vertices": vertices_out,
            "faces": faces_out,
        },
        "experiment": {
            "end_time": e.end_time,
            "observation_times": list(e.observation_times),
            "parameter_controls": controls_out,
        },
        "execution": execution,
    }


def parse_model(raw) -> CoupledMembraneModel:
    _fields(
        raw,
        {
            "id",
            "units",
            "temperature_K",
            "boundary_mode",
            "periods",
            "bulk_volume_um3",
            "length_floor",
            "angle_floor",
            "area_modulus",
            "preferred_area",
            "volume_modulus",
            "preferred_volume",
            "pressure_difference",
            "species",
            "vertices",
            "faces",
        },
        "model",
    )
    if raw["id"] != MODEL_ID or raw["units"] != UNITS:
        raise ConfigError(f"Require {MODEL_ID} in physical units (um, s, fmol, pJ, K)")
    temperature_K = _pos_normal(raw["temperature_K"], "temperature_K")
    boundary_mode = raw["boundary_mode"]
    if boundary_mode not in BOUNDARY_MODES:
        raise ConfigError(f"boundary_mode must be one of {BOUNDARY_MODES}")

    raw_periods = raw["periods"]
    raw_bulk_vol = raw["bulk_volume_um3"]
    if boundary_mode == "closed":
        if raw_periods is not None:
            raise ConfigError("Closed surfaces must declare periods: null")
        if raw_bulk_vol is not None:
            raise ConfigError(
                "Closed surfaces use dynamic enclosed volume V(x) and must declare "
                "bulk_volume_um3: null"
            )
        periods = None
        bulk_volume_um3 = None
        has_bulk = True
    else:
        if type(raw_periods) is not list or len(raw_periods) != 2:
            raise ConfigError("periodic_planar requires periods: [Lx, Ly]")
        periods = (
            _pos_normal(raw_periods[0], "periods[0]"),
            _pos_normal(raw_periods[1], "periods[1]"),
        )
        if raw_bulk_vol is None:
            bulk_volume_um3 = None
            has_bulk = False
        else:
            bulk_volume_um3 = _pos_normal(raw_bulk_vol, "bulk_volume_um3")
            has_bulk = True

    length_floor = _pos_normal(raw["length_floor"], "length_floor")
    angle_floor = _pos_normal(raw["angle_floor"], "angle_floor")
    if angle_floor >= MAX_ANGLE_FLOOR:
        raise ConfigError(f"angle_floor must be strictly below pi/3 ({MAX_ANGLE_FLOOR:.6g} rad)")

    area_modulus = _number(raw["area_modulus"], "area_modulus")
    preferred_area = _pos_normal(raw["preferred_area"], "preferred_area")
    volume_modulus = _number(raw["volume_modulus"], "volume_modulus")
    pressure_difference = _signed(raw["pressure_difference"], "pressure_difference")
    raw_v0 = raw["preferred_volume"]
    if boundary_mode == "periodic_planar":
        if volume_modulus != 0.0 or pressure_difference != 0.0:
            raise ConfigError(
                "periodic_planar sheets cannot declare nonzero volume_modulus or "
                "pressure_difference"
            )
        if raw_v0 is not None:
            raise ConfigError("periodic_planar sheets must declare preferred_volume: null")
        preferred_volume = None
    else:
        preferred_volume = _pos_normal(raw_v0, "preferred_volume")

    species_list: list[Species] = []
    for entry in _named(raw["species"], "species"):
        _fields_opt(
            entry,
            {
                "id",
                "k_on_um_per_s",
                "k_off_per_s",
                "lateral_diffusivity_um2_per_s",
                "initial_bulk_amount_fmol",
            },
            "species",
            optional={"moieties"},
        )
        sid = entry["id"]
        kon = _nonneg_normal(entry["k_on_um_per_s"], f"species {sid!r} k_on_um_per_s")
        koff = _nonneg_normal(entry["k_off_per_s"], f"species {sid!r} k_off_per_s")
        if (kon == 0.0) != (koff == 0.0):
            raise ConfigError(
                f"species {sid!r}: detailed-balance binding requires both k_on_um_per_s and "
                f"k_off_per_s to be > 0 (reversible) or both == 0 (lateral-only); "
                f"got k_on={kon}, k_off={koff}"
            )
        dlat = _nonneg_normal(
            entry["lateral_diffusivity_um2_per_s"],
            f"species {sid!r} lateral_diffusivity_um2_per_s",
        )
        init_bulk = _nonneg_normal(
            entry["initial_bulk_amount_fmol"], f"species {sid!r} initial_bulk_amount_fmol"
        )
        if not has_bulk and (kon > 0.0 or init_bulk > 0.0):
            raise ConfigError(
                f"species {sid!r}: periodic_planar sheet with bulk_volume_um3=null cannot "
                "declare nonzero k_on_um_per_s or initial_bulk_amount_fmol"
            )
        explicit_m = "moieties" in entry
        moieties = _parse_moieties(entry.get("moieties"), sid)
        species_list.append(
            Species(
                id=sid,
                k_on_um_per_s=kon,
                k_off_per_s=koff,
                lateral_diffusivity_um2_per_s=dlat,
                initial_bulk_amount_fmol=init_bulk,
                moieties=moieties,
                explicit_moieties=explicit_m,
            )
        )
    species_ids = [s.id for s in species_list]
    species_set = set(species_ids)

    vertices: list[Vertex] = []
    for v in _named(raw["vertices"], "vertex"):
        _fields_opt(
            v,
            {
                "id",
                "position",
                "friction",
                "bending_modulus",
                "gaussian_modulus",
                "spontaneous_curvature",
                "initial_surface_amounts_fmol",
            },
            "vertex",
            optional={"binding_scale"},
        )
        vid = v["id"]
        if "binding_scale" in v:
            b_scale = _nonneg_normal(v["binding_scale"], f"vertex {vid!r} binding_scale")
            explicit_bs = True
            if not has_bulk and b_scale > 0.0:
                raise ConfigError(
                    f"vertex {vid!r}: periodic_planar sheet with bulk_volume_um3=null cannot "
                    f"declare positive binding_scale={b_scale}"
                )
        else:
            b_scale = 1.0 if has_bulk else 0.0
            explicit_bs = False

        raw_init = v["initial_surface_amounts_fmol"]
        if type(raw_init) is not dict:
            raise ConfigError(
                f"vertex {vid!r} initial_surface_amounts_fmol must be an object naming exactly "
                f"the declared species {sorted(species_set)}"
            )
        unknown_sp = sorted(set(raw_init) - species_set, key=str)
        missing_sp = sorted(species_set - set(raw_init), key=str)
        if unknown_sp or missing_sp:
            raise ConfigError(
                f"vertex {vid!r} initial_surface_amounts_fmol must name exactly the declared "
                f"species {sorted(species_set)} (missing={missing_sp}, unknown={unknown_sp})"
            )
        init_pairs = tuple(
            (
                sid,
                _nonneg_normal(
                    raw_init[sid], f"vertex {vid!r} initial_surface_amounts_fmol[{sid!r}]"
                ),
            )
            for sid in species_ids
        )
        vertices.append(
            Vertex(
                id=vid,
                position=_triple(v["position"], "vertex position"),
                friction=_pos_normal(v["friction"], "friction"),
                bending_modulus=_number(v["bending_modulus"], "bending_modulus"),
                gaussian_modulus=_signed(v["gaussian_modulus"], "gaussian_modulus"),
                spontaneous_curvature=_signed(v["spontaneous_curvature"], "spontaneous_curvature"),
                initial_surface_amounts_fmol=init_pairs,
                binding_scale=b_scale,
                explicit_binding_scale=explicit_bs,
            )
        )

    known_v = {v.id for v in vertices}
    faces: list[Face] = []
    for f in _named(raw["faces"], "face"):
        allowed = {"id", "vertices"} | (
            {"image"} if boundary_mode == "periodic_planar" else set()
        )
        if boundary_mode == "closed" and "image" in f:
            _fields(f, {"id", "vertices", "image"}, "face")
        else:
            _fields(f, allowed, "face")
        verts = f["vertices"]
        if type(verts) is not list or len(verts) != 3 or not set(verts) <= known_v:
            raise ConfigError("Each face must list three declared vertex IDs")
        faces.append(Face(f["id"], tuple(verts), _face_images(f, boundary_mode)))

    names = [v.id for v in vertices] + [f.id for f in faces]
    if len(set(names)) != len(names):
        raise ConfigError("Vertex and face IDs must be globally unique")

    model = CoupledMembraneModel(
        units=UNITS,
        temperature_K=temperature_K,
        boundary_mode=boundary_mode,
        periods=periods,
        bulk_volume_um3=bulk_volume_um3,
        length_floor=length_floor,
        angle_floor=angle_floor,
        area_modulus=area_modulus,
        preferred_area=preferred_area,
        volume_modulus=volume_modulus,
        preferred_volume=preferred_volume,
        pressure_difference=pressure_difference,
        species=tuple(species_list),
        vertices=tuple(vertices),
        faces=tuple(faces),
    )
    extract_edges_with_opposites(model)
    return model


def _parse_vertex_overrides(raw, kind: str, ids: set[str], convert):
    if not isinstance(raw, dict) or not set(raw) <= ids:
        raise ConfigError(f"{kind} overrides must name declared vertices")
    return tuple((key, convert(raw[key], kind)) for key in sorted(raw))


def parse_experiment(raw, model: CoupledMembraneModel) -> Experiment:
    _fields(raw, {"end_time", "observation_times", "parameter_controls"}, "experiment")
    end = _pos_normal(raw["end_time"], "end_time")
    times = raw["observation_times"]
    if type(times) is not list or not times:
        raise ConfigError("Require observation_times")
    times = tuple(_number(t, "observation time") for t in times)
    if any(t > end for t in times) or any(b <= a for a, b in zip(times, times[1:], strict=False)):
        raise ConfigError("observation_times must strictly increase within the horizon")
    controls = raw["parameter_controls"]
    if type(controls) is not list or not controls:
        raise ConfigError("Require parameter_controls, starting at time zero")

    vertex_ids = {v.id for v in model.vertices}
    vertex_converters = {
        "bending_modulus": _number,
        "gaussian_modulus": _signed,
        "spontaneous_curvature": _signed,
    }
    global_converters = {
        "area_modulus": _number,
        "preferred_area": _pos_normal,
        "volume_modulus": _number,
        "preferred_volume": _pos_normal,
        "pressure_difference": _signed,
    }
    required_keys = {"time", *VERTEX_PARAMETER_KINDS}
    allowed_keys = required_keys | set(GLOBAL_PARAMETER_KINDS)

    changes: list[ParameterChange] = []
    for p in controls:
        if not isinstance(p, dict):
            raise ConfigError("parameter control must be an object")
        missing = required_keys - p.keys()
        unknown = p.keys() - allowed_keys
        if missing or unknown:
            raise ConfigError(
                f"parameter control: missing={sorted(missing)}, unknown={sorted(unknown)}"
            )
        time = _number(p["time"], "control time")
        if time > end or (changes and time <= changes[-1].time):
            raise ConfigError("Parameter control times must strictly increase within the horizon")
        global_vals = {}
        for kind, conv in global_converters.items():
            if kind in p and p[kind] is not None:
                val = conv(p[kind], kind)
                if model.boundary_mode == "periodic_planar" and kind in (
                    "volume_modulus",
                    "preferred_volume",
                    "pressure_difference",
                ):
                    raise ConfigError(f"periodic_planar control cannot override {kind}")
                global_vals[kind] = val
            else:
                global_vals[kind] = None
        changes.append(
            ParameterChange(
                time=time,
                **{
                    kind: _parse_vertex_overrides(p[kind], kind, vertex_ids, conv)
                    for kind, conv in vertex_converters.items()
                },
                **global_vals,
            )
        )
    if changes[0].time != 0.0:
        raise ConfigError("parameter_controls must start at time zero")
    return Experiment(end, times, tuple(changes))


def parse_execution(raw, model: CoupledMembraneModel) -> Execution:
    _fields(raw, EXECUTION_FIELDS, "execution")
    if raw["backend"] != "cpu":
        raise ConfigError(
            f"{MODEL_ID} is CPU-only in M2; backend={raw['backend']!r} is refused (no GPU path)"
        )
    if (
        raw["precision"] != "float64"
        or raw["solver"] not in SOLVERS
        or type(raw["jit"]) is not bool
    ):
        raise ConfigError(f"{MODEL_ID} requires cpu float64, rk4 or euler, boolean jit")
    edges, _, _ = extract_edges_with_opposites(model)
    return Execution(
        dt=_pos_normal(raw["dt"], "dt"),
        capacity=_integer(raw["capacity"], "face capacity", minimum=len(model.faces)),
        jit=raw["jit"],
        max_steps=_integer(raw["max_steps"], "max_steps", maximum=10**8),
        max_trace_bytes=_integer(raw["max_trace_bytes"], "max_trace_bytes", maximum=2**53 - 1),
        backend="cpu",
        precision="float64",
        solver=raw["solver"],
        edge_capacity=_integer(raw["edge_capacity"], "edge capacity", minimum=len(edges)),
        vertex_capacity=_integer(
            raw["vertex_capacity"], "vertex capacity", minimum=len(model.vertices)
        ),
    )


def parse(data) -> SimulationSpec:
    raw = copy.deepcopy(data)
    _fields(raw, {"schema_version", "model", "experiment", "execution"}, "definition")
    if raw["schema_version"] != 1:
        raise ConfigError(f"{MODEL_ID} requires schema_version 1")
    model = parse_model(raw["model"])
    spec = SimulationSpec(
        model, parse_experiment(raw["experiment"], model), parse_execution(raw["execution"], model)
    )
    from cells.models.coupled_membrane_transport import check_definition

    try:
        check_definition(spec)
    except (ArithmeticError, ValueError) as error:
        if isinstance(error, ConfigError):
            raise
        raise ConfigError("Invalid coupled membrane transport definition: " + str(error)) from error
    return spec


def held_parameters(spec: SimulationSpec, change: ParameterChange) -> dict[str, np.ndarray]:
    """Arrays (padded to capacity) of the mechanical parameters in effect under one control."""
    m, x = spec.model, spec.execution
    nv = len(m.vertices)
    values = {
        "bending_modulus": np.zeros(x.vertex_capacity, dtype=np.float64),
        "gaussian_modulus": np.zeros(x.vertex_capacity, dtype=np.float64),
        "spontaneous_curvature": np.zeros(x.vertex_capacity, dtype=np.float64),
        "area_modulus": np.array(
            [m.area_modulus if change.area_modulus is None else change.area_modulus],
            dtype=np.float64,
        ),
        "preferred_area": np.array(
            [m.preferred_area if change.preferred_area is None else change.preferred_area],
            dtype=np.float64,
        ),
        "volume_modulus": np.array(
            [m.volume_modulus if change.volume_modulus is None else change.volume_modulus],
            dtype=np.float64,
        ),
        "preferred_volume": np.array(
            [
                1.0
                if m.preferred_volume is None
                else (
                    m.preferred_volume
                    if change.preferred_volume is None
                    else change.preferred_volume
                )
            ],
            dtype=np.float64,
        ),
        "pressure_difference": np.array(
            [
                m.pressure_difference
                if change.pressure_difference is None
                else change.pressure_difference
            ],
            dtype=np.float64,
        ),
    }
    for kind in VERTEX_PARAMETER_KINDS:
        values[kind][:nv] = [getattr(v, kind) for v in m.vertices]
    slots = {v.id: i for i, v in enumerate(m.vertices)}
    for kind in VERTEX_PARAMETER_KINDS:
        for key, value in getattr(change, kind):
            values[kind][slots[key]] = value
    return values


def control_values(spec: SimulationSpec, times):
    """Right-continuous mechanical parameters at each time (one row per time)."""
    from cells.models.coupled_membrane_transport import Control

    changes = spec.experiment.changes
    times_arr = np.asarray(times, dtype=np.float64)
    indices = np.searchsorted([c.time for c in changes], times_arr, side="right") - 1
    if len(indices) == 0:
        held0 = held_parameters(spec, changes[0])
        return Control(
            *(np.zeros((0, *held0[kind].shape), dtype=np.float64) for kind in PARAMETER_KINDS)
        )
    uniq = sorted(set(indices.tolist()))
    pos_by_rec = {rec_i: pos for pos, rec_i in enumerate(uniq)}
    local = np.fromiter(
        (pos_by_rec[i] for i in indices.tolist()), dtype=np.intp, count=len(indices)
    )
    held = [held_parameters(spec, changes[i]) for i in uniq]
    return Control(*(np.stack([h[kind] for h in held])[local] for kind in PARAMETER_KINDS))
