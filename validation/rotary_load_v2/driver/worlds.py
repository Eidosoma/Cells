"""The rotary-load-v2 worlds (spec/PROTOCOL.md, spec/CRITERIA.md §4, baseline SPEC/TABLE §4).

Translates a world block of `worlds.json` (schema "rotary-load inputs, version 2") into the Cells
engine definition at a given step, reads back the echo from the parsed definition, and enforces
value-based recognition for the first-run rule (no registered world may be stepped before the cold
registered run at the registration tag).

- Arms 3 to 5 run on `cells.model.resolved_pump_tissue@3` alone, solved by
  `cells.solver.imex_ars222_face_electromigration@1` (ARS(2,2,2)) with `cells.kind.transporter@1`
  and `cells.cycle.ion_rotary_step@1` (`one_way=True` for turned rotors, which records
  `cycle_forward_fmol`, `cycle_backward_fmol`, and `cycle_one_way_gap_relative`).
- X2 (`cells.execution.step_doubled_energy@1`) is declared where the run's `energy_check` is set
  (honest Arms 3-5 runs, cap 0.002), and omitted on all plant runs (D417 reading 1) and Arm 6.
- Arm 6 runs on `cells.model.assembly_lineages@2` with `cells.reaction.stochastic_mass_action@1`.
"""

import copy
import json
import math
import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "rotary-load inputs, version 2"
MODEL = "cells.model.resolved_pump_tissue@3"
SOLVER = "cells.solver.imex_ars222_face_electromigration@1"
FIELD_SOLVER = "cells.solver.capacitive_reduction_gauged_damped_newton@2"
CLOSURE = "cells.field_closure.resolved_capacitor_components_current_continuity@1"
ROUTE_LAW = "cells.route.constant_field@1"
KIND = "cells.kind.transporter@1"
LAW = "cells.cycle.ion_rotary_step@1"
X2 = "cells.execution.step_doubled_energy@1"
REGISTER_MODEL = "cells.model.assembly_lineages@2"
REGISTER_REACTION = "cells.reaction.stochastic_mass_action@1"
REGISTER_FREE_ENERGY = "cells.free_energy.ideal_mixing@1"

CELL, NODE, PATCH = "cell_P", "node_N", "patch_PN"
POPULATION, ROTOR, AGENT = "rotary_step", "rotor", "torque_agent"
ION, COUNTER, INERT = "ion", "counter_ion", "inert"
CELL_VOLUME_PL = 1.0  # Held-drive and free-rotor cell (held rows read their declared levels).
NODE_VOLUME_PL = 1.0
PATCH_AREA_M2 = 1e-10
PATCH_CAPACITANCE_F = 1e-12  # Held-drive or free-rotor patch: no charge moves across it.
CHARGE_PER_FMOL = 6.02214076e23 * 1.602176634e-19 * 1e-15  # Exact SI F * 1e-15 C/fmol.

C0_MM = 1000.0  # The register's standard concentration (1 M = 1000 mM).
REGISTER_CONVENTIONS = {
    "free_energy_form": "discrete",
    "condensed_measure": "multinomial",
    "membrane_kinetics": "count_on_m",
    "lumen_volume": "declared",
    "empty_catalyst_phase": "uncatalysed",
    "last_molecule": "kept",
}
REGISTER_POOL_L = 1e-21
DRIVE, LOAD = ("D_hi", "D_lo"), ("L_lo", "L_hi")
ECHO_KEYS = (
    "end_s",
    "ion",
    "lock",
    "membrane",
    "population",
    "register",
    "rotor",
    "temperature_K",
    "torque_pN_nm",
)


class WorldError(ValueError):
    """A block this registration's worlds do not hold."""


# ------------------------------------------------------------------ times


def on_grid(t, dt):
    """The step index of time t on the grid of step dt, or None if t is not a multiple of dt."""
    k = round(t / dt)
    return int(k) if abs(k * dt - t) <= 1e-12 * max(1.0, abs(t)) else None


def output_times(block, dt):
    """TABLE §3's rows: t = 0 and every registered output the step divides."""
    out = [0.0]
    for t in block.get("outputs_s") or ():
        if t > 0 and on_grid(t, dt) is not None:
            out.append(float(t))
    return out


# ------------------------------------------------------------------ the first-run rule


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def registered_inputs():
    """The registered worlds.json: spec/worlds.json, else ROTARY_LOAD_V2_WORLDS; None if absent."""
    candidates = (
        PACKAGE_ROOT / "spec" / "worlds.json",
        os.environ.get("ROTARY_LOAD_V2_WORLDS"),
    )
    for path in candidates:
        if path and Path(path).is_file():
            return json.loads(Path(path).read_text(encoding="utf-8"))
    return None


def registered(block):
    """Return the registered world name whose block equals `block` by value, or None.

    Raises WorldError if no registered worlds.json is found, so the first-run rule fails closed.
    """
    data = registered_inputs()
    if data is None:
        raise WorldError(
            "the first-run rule needs spec/worlds.json or ROTARY_LOAD_V2_WORLDS"
        )
    mine = canonical(block)
    for name, other in data["worlds"].items():
        if canonical(other) == mine:
            return name
    return None


# ------------------------------------------------------------------ arms 3 to 5


def _node(name, volume, amounts, charge, *, outside, reservoir=False):
    node = {
        "id": name,
        "volume_pL": volume,
        "initial_amount_fmol": dict(amounts),
        "fixed_charge_equivalent_fmol": 0.0,
        "initial_charge_C": charge,
    }
    if outside:
        node |= {"reservoir": reservoir, "boundary_potential_V": 0.0}
    return node


def _schedule(series, value_key):
    return [{"time": float(t), value_key: v} for t, v in series]


def needs_agent(block):
    return not block["rotor"]["turned"] or any(v != 0.0 for _, v in block["torque_pN_nm"])


def rotor_entry(block):
    """The rotor's declaration (one entity): turned where `turned`, external agent when needed."""
    rotor = block["rotor"]
    entry = {
        "id": ROTOR,
        "host": PATCH,
        "count": rotor["count"],
        "drag": {"value": rotor["drag"]["value"], "per": rotor["drag"]["per"]},
    }
    if rotor["turned"]:
        entry["turned_by"] = POPULATION
    if needs_agent(block):
        entry["external_source"] = AGENT
    return entry


def rotor_controls(block):
    entry = {"rotor_id": ROTOR}
    if needs_agent(block):
        entry["torque"] = _schedule(block["torque_pN_nm"], "torque_pN_nm")
    if any(v != 0 for _, v in block["lock"]):
        entry["lock"] = _schedule(block["lock"], "locked")
    return [entry] if len(entry) > 1 else []


def population_entry(block):
    population, ion = block["population"], block["ion"]
    if population.get("slip") is not None:
        raise WorldError("a slip mode is P3's plant, which its patch declares")
    return {
        "id": POPULATION,
        "host": PATCH,
        "law": LAW,
        "orientation": {"N": "b"},
        "capacity_fmol_s": population["capacity_fmol_s"],
        "roles": {"ion": ION},
        "parameters": {
            "steps_per_turn": population["steps_per_turn"],
            "load_share": population["load_share"],
            "voltage_share": population["voltage_share"],
        },
        "held_rows": [["ion", "P"], ["ion", "N"]] if ion["held"] else [],
        "one_way": True,
    }


def _pools(block):
    """(species, cell, node, closure gauge, capacitance_F) for an arm 3-5 world."""
    ion, membrane = block["ion"], block["membrane"]
    if ion is None:  # Free rotor: one inert species, zero voltage.
        species = [{"id": INERT, "valence": 0}]
        cell = _node(CELL, CELL_VOLUME_PL, {INERT: CELL_VOLUME_PL}, 0.0, outside=False)
        node = _node(
            NODE, NODE_VOLUME_PL, {INERT: NODE_VOLUME_PL}, 0.0, outside=True, reservoir=True
        )
        return species, cell, node, None, PATCH_CAPACITANCE_F
    z = ion["valence"]
    if ion["held"]:
        if z != 0:
            raise WorldError("a held ion must be neutral")
        species = [{"id": ION, "valence": 0}]
        cell = _node(
            CELL, CELL_VOLUME_PL, {ION: ion["start_mM"]["P"] * CELL_VOLUME_PL}, 0.0, outside=False
        )
        node = _node(
            NODE,
            NODE_VOLUME_PL,
            {ION: ion["start_mM"]["N"] * NODE_VOLUME_PL},
            0.0,
            outside=True,
            reservoir=True,
        )
        return species, cell, node, None, PATCH_CAPACITANCE_F
    if membrane is None or ion["volumes_pL"] is None:
        raise WorldError("finite pools declare their volumes and the membrane")
    if z == 0:
        raise WorldError("finite pools here carry a charged ion")
    capacitance = membrane["capacitance_pF"] * 1e-12
    anchor = capacitance * membrane["start_voltage_mV"] * 1e-3  # Cell +C V0; outside -C V0.
    species = [{"id": ION, "valence": z}, {"id": COUNTER, "valence": -z}]
    nodes = []
    for name, side, charge in ((CELL, "P", anchor), (NODE, "N", -anchor)):
        volume = ion["volumes_pL"][side]
        n_ion = ion["start_mM"][side] * volume
        counter = (z * n_ion - charge / CHARGE_PER_FMOL) / z
        if not counter > 0:
            raise WorldError(
                f"the {side} pool cannot hold its anchor with a positive counter-ion amount"
            )
        nodes.append(
            _node(name, volume, {ION: n_ion, COUNTER: counter}, charge, outside=name == NODE)
        )
    return species, nodes[0], nodes[1], NODE, capacitance


def definition(block, step_s, *, energy_check=None):
    """Build the engine definition of an arm 3-5 world at step `step_s`."""
    for key in ("end_s", "rotor", "torque_pN_nm", "lock", "temperature_K", "execution"):
        if key not in block:
            raise WorldError(f"a rotor world's block holds {key}")
    if on_grid(block["end_s"], step_s) is None:
        raise WorldError("the step must divide the horizon")
    for series in (block["torque_pN_nm"], block["lock"]):
        if any(on_grid(t, step_s) is None for t, _ in series):
            raise WorldError("every schedule time must be a multiple of the step")
    species, cell, node, gauge, capacitance = _pools(block)
    ids = [s["id"] for s in species]
    patch = {
        "id": PATCH,
        "inside": CELL,
        "outside": NODE,
        "area_m2": PATCH_AREA_M2,
        "capacitance_F": capacitance,
        "permeability_m_per_s": dict.fromkeys(ids, 0.0),
        "law": ROUTE_LAW,
        "pump": None,
        "calcium_pump": None,
    }
    populations = [] if block["population"] is None else [population_entry(block)]
    if (block["population"] is None) == block["rotor"]["turned"]:
        raise WorldError("a turned rotor has its population and a free rotor none")
    tolerance = block["execution"]["material_tolerance_fmol"]
    steps = on_grid(block["end_s"], step_s)
    model = {
        "id": MODEL,
        "temperature_K": block["temperature_K"],
        "species": species,
        "cells": [cell],
        "extracellular": [node],
        "membranes": [patch],
        "junctions": [],
        "faces": [],
        "closure": {"law": CLOSURE, "gauge_reference": gauge},
        "channels": [],
        "transporters": {"populations": populations, "rotors": [rotor_entry(block)]},
    }
    experiment = {
        "end_time": block["end_s"],
        "observation_times": output_times(block, step_s),
        "membrane_controls": [
            {"membrane_id": PATCH, "schedule": [{"time": 0.0, "availability": 1.0}]}
        ],
        "junction_controls": [],
        "pump_controls": [],
        "calcium_pump_controls": [],
        "channel_controls": [],
    }
    controls = rotor_controls(block)
    if controls:
        experiment["rotor_controls"] = controls
    execution = {
        "dt": step_s,
        "capacity": 1,
        "extracellular_capacity": 1,
        "membrane_capacity": 1,
        "edge_capacity": 0,
        "face_capacity": 1,
        "channel_capacity": 0,
        "backend": "cpu",
        "jit": True,
        "precision": "float64",
        "solver": SOLVER,
        "field_solver": FIELD_SOLVER,
        "max_steps": steps + 8,
        "max_trace_bytes": 2**31,
        "material_balance_atol_fmol": dict.fromkeys(ids, tolerance),
    }
    if energy_check is not None:
        execution["energy_check"] = {"check": X2, "integration_error_cap": energy_check["cap"]}
    return {"schema_version": 1, "model": model, "experiment": experiment, "execution": execution}


# ------------------------------------------------------------------ arm 6


def register_world(block, lane):
    """Build one lane's world of the Arm 6 register (LAWS.md §8)."""
    reg = block["register"]
    if reg["states"] != 3:
        raise WorldError("the register has three states")
    A, w, sigma, lam = reg["drive_kBT"], reg["load_kBT"], reg["drive_share"], reg["load_share"]
    logs = {
        DRIVE[0]: sigma * A,
        DRIVE[1]: -(1.0 - sigma) * A,
        LOAD[0]: -lam * w,
        LOAD[1]: (1.0 - lam) * w,
    }

    def species(name, moiety, phase):
        return {
            "id": name,
            "moieties": {moiety: 1},
            "standard_mu_RT": {phase: 0.0},
            "catalogue": None,
            "evidence": None,
        }

    held = [
        {"id": n, "kind": "held", "held_mM": C0_MM * math.exp(logs[n])}
        for n in (*DRIVE, *LOAD)
    ]
    steps = [
        {
            "id": f"step_{i}",
            "phase": "pool",
            "law": REGISTER_REACTION,
            "forward_rate_per_s": reg["rate_per_s"],
            "reactants": {f"R{i}": 1, DRIVE[0]: 1, LOAD[0]: 1},
            "products": {f"R{(i + 1) % 3}": 1, DRIVE[1]: 1, LOAD[1]: 1},
        }
        for i in range(3)
    ]
    return {
        "units": {
            "time": "s",
            "temperature_K": block["temperature_K"],
            "standard_concentration_mM": C0_MM,
        },
        "conventions": dict(REGISTER_CONVENTIONS),
        "species": [
            *(species(f"R{i}", "r", "solution") for i in range(3)),
            species(DRIVE[0], "d", "solution"),
            species(DRIVE[1], "d", "solution"),
            species(LOAD[0], "l", "solution"),
            species(LOAD[1], "l", "solution"),
            species("M", "m", "bilayer"),
        ],
        "phases": {
            "pool": {
                "volume_L": REGISTER_POOL_L,
                "species": [*({"id": f"R{i}", "kind": "finite"} for i in range(3)), *held],
            },
            "membrane": {"species": ["M"]},
        },
        "steps": steps,
        "free_energy": [{"law": REGISTER_FREE_ENERGY}],
        "founder": {**{f"R{i}@pool": int(i == lane % 3) for i in range(3)}, "M@membrane": 1},
    }


def register_definition(block, lane, seed):
    return {
        "schema_version": 1,
        "model": {"id": REGISTER_MODEL, "world": register_world(block, lane)},
        "experiment": {
            "time_horizon_s": block["end_s"],
            "event_limit": 2**40,
            "row_every_events": 2**40,
            "observation_times_s": [],
            "trace": False,
            "uniforms": False,
        },
        "execution": {
            "backend": "cpu",
            "precision": "float64",
            "mode": "single_lineage",
            "stream": {"seed": seed, "environment": 0, "lineage": lane, "branch": 0},
            "molecule_capacity": 8,
            "chunk_events": 32,
        },
    }


# ------------------------------------------------------------------ the echo (TABLE §4)


def _series(entries, key, cast):
    return [[float(e["time"]), cast(e[key])] for e in entries]


def echo(definition_ran, block):
    """TABLE §4 echo: block keys minus outputs_s, compare_s, execution, read back from spec."""
    if "register" in block:
        return register_echo(definition_ran, block)
    m, x, e = definition_ran["model"], definition_ran["execution"], definition_ran["experiment"]
    declared = m["transporters"]
    (rotor,) = declared["rotors"]
    nodes = {n["id"]: n for n in (*m["cells"], *m["extracellular"])}
    sides = {"P": nodes[CELL], "N": nodes[NODE]}
    out = {"end_s": float(e["end_time"]), "temperature_K": float(m["temperature_K"])}
    out["rotor"] = {
        "count": int(rotor["count"]),
        "drag": {"per": rotor["drag"]["per"], "value": float(rotor["drag"]["value"])},
        "turned": rotor.get("turned_by") is not None,
    }
    controls = {c["rotor_id"]: c for c in e.get("rotor_controls", [])}.get(rotor["id"], {})
    out["torque_pN_nm"] = (
        _series(controls["torque"], "torque_pN_nm", float) if "torque" in controls else [[0.0, 0.0]]
    )
    out["lock"] = _series(controls["lock"], "locked", int) if "lock" in controls else [[0.0, 0]]
    populations = declared["populations"]
    if not populations:
        out["population"], out["ion"] = None, None
    else:
        (pop,) = populations
        parameters = pop["parameters"]
        out["population"] = {
            "capacity_fmol_s": float(pop["capacity_fmol_s"]),
            "load_share": float(parameters["load_share"]),
            "slip": None,
            "steps_per_turn": int(parameters["steps_per_turn"]),
            "voltage_share": float(parameters["voltage_share"]),
        }
        ion_id = pop["roles"]["ion"]
        valence = {s["id"]: s["valence"] for s in m["species"]}[ion_id]
        held = sorted(map(tuple, pop.get("held_rows", []))) == [("ion", "N"), ("ion", "P")]
        levels = {
            side: node["initial_amount_fmol"][ion_id] / node["volume_pL"]
            for side, node in sides.items()
        }
        out["ion"] = {
            "held": held,
            "start_mM": {"N": float(levels["N"]), "P": float(levels["P"])},
            "valence": float(valence),
            "volumes_pL": (
                None if held else {side: float(n["volume_pL"]) for side, n in sides.items()}
            ),
        }
    if block.get("membrane") is None:
        out["membrane"] = None
    else:
        (patch,) = m["membranes"]
        capacitance = patch["capacitance_F"]
        out["membrane"] = {
            "capacitance_pF": float(capacitance * 1e12),
            "start_voltage_mV": float(sides["P"]["initial_charge_C"] / capacitance * 1e3),
        }
    out = {k: v for k, v in out.items() if k in block}
    out["step_s"] = float(x["dt"])
    return out


def register_echo(lane_definition, block, lanes=None):
    """Arm 6 echo from lane 0's parsed definition."""
    world = lane_definition["model"]["world"]
    held = {
        s["id"]: s["held_mM"]
        for s in world["phases"]["pool"]["species"]
        if s["kind"] == "held"
    }
    c0 = world["units"]["standard_concentration_mM"]
    A = math.log(held[DRIVE[0]] / held[DRIVE[1]])
    w = math.log(held[LOAD[1]] / held[LOAD[0]])
    rates = {s["forward_rate_per_s"] for s in world["steps"]}
    if len(rates) != 1:
        raise WorldError("the register's three steps share one rate")
    register = {
        "drive_kBT": A,
        "drive_share": math.log(held[DRIVE[0]] / c0) / A if A else None,
        "lanes": int(lanes) if lanes is not None else None,
        "load_kBT": w,
        "load_share": -math.log(held[LOAD[0]] / c0) / w if w else None,
        "rate_per_s": float(rates.pop()),
        "states": sum(1 for s in world["phases"]["pool"]["species"] if s["kind"] == "finite"),
    }
    out = {
        "end_s": float(lane_definition["experiment"]["time_horizon_s"]),
        "register": register,
        "temperature_K": float(world["units"]["temperature_K"]),
    }
    out = {k: v for k, v in out.items() if k in block}
    out["step_s"] = None
    return out


def expected_echo(block, step_s):
    """Echo of a run refused at parse (TABLE §4): block as registered, key for key, with step_s."""
    out = {k: copy.deepcopy(v) for k, v in block.items() if k in ECHO_KEYS}
    out["step_s"] = None if "register" in block else float(step_s)
    return out
