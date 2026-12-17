"""cells.model.triangulated_membrane_mechanics@1: definition of a 3-D triangulated membrane.

Design note: docs/TRIANGULATED_MEMBRANE_MECHANICS_DESIGN.md.

The model represents a fixed-topology 3-D triangular surface mesh in reduced units:
- boundary_mode == "closed": a closed, connected, orientable 2-manifold (e.g. genus-0 sphere or
  genus-1 torus), with outward face orientation, positive enclosed volume, and Euler characteristic
  chi = V - E + F = 2 - 2 g;
- boundary_mode == "periodic_planar": a periodic rectangular planar sheet with positive periods
  [Lx, Ly] in x, y and free displacement in z (chi = 0; volume/pressure terms must be zero).

Each vertex declares its 3-D position, positive friction eta_v, bending modulus kappa_v >= 0,
Gaussian modulus kappa_bar_v, and spontaneous curvature C0_v. Global membrane parameters are
area_modulus K_A >= 0, preferred_area A_0 > 0, and (for closed surfaces) volume_modulus K_V >= 0,
preferred_volume V_0 > 0, and pressure_difference DeltaP.

Experiment parameter_controls are right-continuous overrides starting at time zero (mirroring
cells.model.apical_vertex_mechanics@1). Execution is CPU-only float64 in M1 (backend == "gpu" is
refused fail-closed), with solver in ("rk4", "euler") and capacities for faces (capacity), vertices
(vertex_capacity), and edges (edge_capacity).
"""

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

MODEL_ID = "cells.model.triangulated_membrane_mechanics@1"
UNITS = "reduced"
SOLVERS = ("rk4", "euler")
BOUNDARY_MODES = ("closed", "periodic_planar")
MAX_IMAGE = 2**20
MAX_ANGLE_FLOOR = math.pi / 3.0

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
class Vertex:
    id: str
    position: tuple[float, float, float]
    friction: float
    bending_modulus: float
    gaussian_modulus: float
    spontaneous_curvature: float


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
class TriangulatedMembraneModel:
    units: str
    boundary_mode: str
    periods: tuple[float, float] | None
    length_floor: float
    angle_floor: float
    area_modulus: float
    preferred_area: float
    volume_modulus: float
    preferred_volume: float | None
    pressure_difference: float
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


def to_dict(spec):
    m, e, x = spec.model, spec.experiment, spec.execution
    if (
        type(m) is not TriangulatedMembraneModel
        or type(e) is not Experiment
        or type(x) is not Execution
    ):
        raise ConfigError(f"{MODEL_ID} requires its own model/experiment/execution")
    execution = asdict(x)
    del execution["membrane_capacity"]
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
            row[kind] = dict(getattr(p, kind))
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
            "boundary_mode": m.boundary_mode,
            "periods": list(m.periods) if m.periods is not None else None,
            "length_floor": m.length_floor,
            "angle_floor": m.angle_floor,
            "area_modulus": m.area_modulus,
            "preferred_area": m.preferred_area,
            "volume_modulus": m.volume_modulus,
            "preferred_volume": m.preferred_volume,
            "pressure_difference": m.pressure_difference,
            "vertices": [
                {
                    "id": v.id,
                    "position": list(v.position),
                    "friction": v.friction,
                    "bending_modulus": v.bending_modulus,
                    "gaussian_modulus": v.gaussian_modulus,
                    "spontaneous_curvature": v.spontaneous_curvature,
                }
                for v in m.vertices
            ],
            "faces": faces_out,
        },
        "experiment": {
            "end_time": e.end_time,
            "observation_times": list(e.observation_times),
            "parameter_controls": controls_out,
        },
        "execution": execution,
    }


def _signed(value, name):
    return signed_number(value, name)


def _triple(value, name):
    if type(value) is not list or len(value) != 3:
        raise ConfigError(f"{name} must be a triple of finite numbers")
    return tuple(_signed(v, name) for v in value)


def _image_pair(value, name):
    if type(value) is not list or len(value) != 2:
        raise ConfigError(f"{name} must be a pair of integers")
    for n in value:
        if type(n) is not int or abs(n) > MAX_IMAGE:
            raise ConfigError(f"{name} entries must be integers with |n| <= {MAX_IMAGE}")
    return (value[0], value[1])


def _face_images(raw_face, boundary_mode):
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


def _named(rows, name):
    if type(rows) is not list or not rows:
        raise ConfigError(f"{name} must be a nonempty list")
    ids = [identifier(r.get("id") if isinstance(r, dict) else None) for r in rows]
    if len(set(ids)) != len(ids):
        raise ConfigError(f"Duplicate {name} ID")
    return rows


def extract_edges(model):
    """Validate closed/periodic orientable 2-manifold topology and return unique undirected edges.

    Returns ((tail_slot, head_slot, (dx, dy)), ...) in deterministic order and Euler characteristic
    chi = V - E + F. Refuses degenerate faces, boundary edges, non-manifold edges, inconsistent
    face orientations, vertices with degree < 3, disconnected surfaces, and wrong Euler
    characteristic for periodic_planar (chi != 0).
    """
    nv = len(model.vertices)
    slot = {v.id: i for i, v in enumerate(model.vertices)}
    edge_map = {}
    edge_uses = []
    edges = []
    face_count_at = np.zeros(nv, dtype=int)
    adj = [[] for _ in range(nv)]
    umbrella_next = [{} for _ in range(nv)]

    for face in model.faces:
        vs = [slot[vid] for vid in face.vertices]
        if len(set(vs)) != 3:
            raise ConfigError(f"Face {face.id} must reference three distinct vertices")
        imgs = face.image
        for k in range(3):
            a, b = vs[k], vs[(k + 1) % 3]
            c = vs[(k + 2) % 3]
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
                adj[key[0]].append(key[1])
                adj[key[1]].append(key[0])
            edge_uses[idx].append(direction)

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

    # Single-cycle vertex-umbrella check (O(F)): refuses non-manifold pinched vertices where two
    # sheets touch at one or more vertices without sharing a boundary edge.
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

    # Connected single surface check.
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
        raise ConfigError("Triangulated membrane mesh must be a single connected surface")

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
    return tuple(edges), chi


def parse_model(raw):
    _fields(
        raw,
        {
            "id",
            "units",
            "boundary_mode",
            "periods",
            "length_floor",
            "angle_floor",
            "area_modulus",
            "preferred_area",
            "volume_modulus",
            "preferred_volume",
            "pressure_difference",
            "vertices",
            "faces",
        },
        "model",
    )
    if raw["id"] != MODEL_ID or raw["units"] != UNITS:
        raise ConfigError(f"Require {MODEL_ID} in reduced units")
    boundary_mode = raw["boundary_mode"]
    if boundary_mode not in BOUNDARY_MODES:
        raise ConfigError(f"boundary_mode must be one of {BOUNDARY_MODES}")

    raw_periods = raw["periods"]
    if boundary_mode == "closed":
        if raw_periods is not None:
            raise ConfigError("Closed surfaces must declare periods: null")
        periods = None
    else:
        if type(raw_periods) is not list or len(raw_periods) != 2:
            raise ConfigError("periodic_planar requires periods: [Lx, Ly]")
        periods = (positive(raw_periods[0], "periods[0]"), positive(raw_periods[1], "periods[1]"))

    length_floor = positive(raw["length_floor"], "length_floor")
    angle_floor = positive(raw["angle_floor"], "angle_floor")
    if angle_floor >= MAX_ANGLE_FLOOR:
        raise ConfigError(f"angle_floor must be strictly below pi/3 ({MAX_ANGLE_FLOOR:.6g} rad)")

    area_modulus = _number(raw["area_modulus"], "area_modulus")
    preferred_area = positive(raw["preferred_area"], "preferred_area")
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
        preferred_volume = positive(raw_v0, "preferred_volume")

    vertices = []
    for v in _named(raw["vertices"], "vertex"):
        _fields(
            v,
            {
                "id",
                "position",
                "friction",
                "bending_modulus",
                "gaussian_modulus",
                "spontaneous_curvature",
            },
            "vertex",
        )
        vertices.append(
            Vertex(
                id=v["id"],
                position=_triple(v["position"], "vertex position"),
                friction=positive(v["friction"], "friction"),
                bending_modulus=_number(v["bending_modulus"], "bending_modulus"),
                gaussian_modulus=_signed(v["gaussian_modulus"], "gaussian_modulus"),
                spontaneous_curvature=_signed(v["spontaneous_curvature"], "spontaneous_curvature"),
            )
        )
    known = {v.id for v in vertices}
    faces = []
    for f in _named(raw["faces"], "face"):
        allowed = {"id", "vertices"} | (
            {"image"} if boundary_mode == "periodic_planar" else set()
        )
        if boundary_mode == "closed" and "image" in f:
            _fields(f, {"id", "vertices", "image"}, "face")
        else:
            _fields(f, allowed, "face")
        verts = f["vertices"]
        if type(verts) is not list or len(verts) != 3 or not set(verts) <= known:
            raise ConfigError("Each face must list three declared vertex IDs")
        faces.append(Face(f["id"], tuple(verts), _face_images(f, boundary_mode)))

    names = [v.id for v in vertices] + [f.id for f in faces]
    if len(set(names)) != len(names):
        raise ConfigError("Vertex and face IDs must be globally unique")

    model = TriangulatedMembraneModel(
        units=UNITS,
        boundary_mode=boundary_mode,
        periods=periods,
        length_floor=length_floor,
        angle_floor=angle_floor,
        area_modulus=area_modulus,
        preferred_area=preferred_area,
        volume_modulus=volume_modulus,
        preferred_volume=preferred_volume,
        pressure_difference=pressure_difference,
        vertices=tuple(vertices),
        faces=tuple(faces),
    )
    extract_edges(model)
    return model


def _parse_vertex_overrides(raw, kind, ids, convert):
    if not isinstance(raw, dict) or not set(raw) <= ids:
        raise ConfigError(f"{kind} overrides must name declared vertices")
    return tuple((key, convert(raw[key], kind)) for key in sorted(raw))


def parse_experiment(raw, model):
    _fields(raw, {"end_time", "observation_times", "parameter_controls"}, "experiment")
    end = positive(raw["end_time"], "end_time")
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
        "preferred_area": positive,
        "volume_modulus": _number,
        "preferred_volume": positive,
        "pressure_difference": _signed,
    }
    required_keys = {"time", *VERTEX_PARAMETER_KINDS}
    allowed_keys = required_keys | set(GLOBAL_PARAMETER_KINDS)

    changes = []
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
                    raise ConfigError(
                        f"periodic_planar control cannot override {kind}"
                    )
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


def parse_execution(raw, model):
    _fields(raw, EXECUTION_FIELDS, "execution")
    if raw["backend"] != "cpu":
        raise ConfigError(
            f"{MODEL_ID} is CPU-only in M1; backend={raw['backend']!r} is refused (no GPU path)"
        )
    if (
        raw["precision"] != "float64"
        or raw["solver"] not in SOLVERS
        or type(raw["jit"]) is not bool
    ):
        raise ConfigError(f"{MODEL_ID} requires cpu float64, rk4 or euler, boolean jit")
    edges, _ = extract_edges(model)
    return Execution(
        dt=positive(raw["dt"], "dt"),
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


def parse(data):
    raw = copy.deepcopy(data)
    _fields(raw, {"schema_version", "model", "experiment", "execution"}, "definition")
    if raw["schema_version"] != 1:
        raise ConfigError(f"{MODEL_ID} requires schema_version 1")
    model = parse_model(raw["model"])
    spec = SimulationSpec(
        model, parse_experiment(raw["experiment"], model), parse_execution(raw["execution"], model)
    )
    from cells.models.triangulated_membrane import check_definition

    try:
        check_definition(spec)
    except (ArithmeticError, ValueError) as error:
        if isinstance(error, ConfigError):
            raise
        raise ConfigError("Invalid triangulated membrane definition: " + str(error)) from error
    return spec


def held_parameters(spec, change):
    """Arrays (padded to capacity) of the membrane parameters in effect under one control."""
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


def control_values(spec, times):
    """Right-continuous parameters at each time (one row per time)."""
    from cells.models.triangulated_membrane import Control

    changes = spec.experiment.changes
    held = [held_parameters(spec, c) for c in changes]
    indices = np.searchsorted([c.time for c in changes], np.asarray(times), side="right") - 1
    return Control(*(np.stack([h[kind] for h in held])[indices] for kind in PARAMETER_KINDS))
