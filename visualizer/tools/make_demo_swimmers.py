#!/usr/bin/env python3
"""Write a demonstration replay package: 32 swimmers, drawn as E. coli, run and tumble in a glucose field. Invented.

    python3 -I tools/make_demo_swimmers.py FOLDER [--small]

Writes one source package (cells.experiment_package@3, level "source") into a folder of its own under FOLDER, and
nothing else there: FOLDER/demo-swimmers (32 swimmers for 30 s) or, with --small, FOLDER/demo-swimmers-small (4
swimmers for 6 s, for the test). The same bytes on every make. Pack it with tools/pack_replay.py as any source package.

It is an illustration for the viewer and nothing else (docs/spatial_replay_v2/DEMO_SWIMMERS.md): every number is
invented here, by a toy of invented rules stepped forward by this tool; it is not a run of Cells' engine and not a
result, and it stands in for no other run or study. The package says so in its manifest, its view and every origin.
It imports the fixtures' maker's helpers (tools/make_replay_fixtures.py) and the contract, and changes neither.
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import make_replay_fixtures as F  # noqa: E402  (the fixtures' maker: arrays, a view, a run's files, the reader's level at a place)
from lib import replay_contract as C  # noqa: E402

MADE_BY = "visualizer/tools/make_demo_swimmers.py"
MADE = "2026-12-12T00:00:00Z"  # the one time the package states: it is the same bytes whenever it is written
LICENCE = "MIT"
PACKAGE_ID, SMALL_ID = "demo-swimmers", "demo-swimmers-small"
RUN_ID = "swimming"

# ---------------------------------------------------------------- every invented number (DEMO_SWIMMERS.md, its table)

SEED = 20261212
STEPS_PER_S = 128  # the toy's step, and a saved row of the swimmers and their motors: 1/128 s
DT = 1.0 / STEPS_PER_S
UPTAKE_EVERY = 8  # steps between two saved rows of the uptake, the stocks, the level met and the glucose left: 1/16 s
FIELD_EVERY = 16  # steps between two saved rows of the glucose field: 1/8 s
SPREAD_EVERY = 8  # steps between two steps of the spreading: 1/16 s
SPACING = (1000.0, 1000.0, 5000.0)  # nm: a cell of the grid along x, y and z
SHAPE = (56, 40, 2)  # cells along x, y and z: a shallow chamber of 56 by 40 by 10 µm, as under a microscope
LOW = tuple(-n * h / 2.0 for n, h in zip(SHAPE, SPACING))
# Where the swimmers swim: the whole chamber along x and y, and its upper half through the depth, between its middle plane
# and the lid, so that the slice the view draws across the middle lies under them as a floor.
SWIM_LOW, SWIM_HIGH = (LOW[0], LOW[1], 0.0), (-LOW[0], -LOW[1], -LOW[2])
START_KEEP = 1000.0  # nm: at the start, a swimmer's middle is at least this inside each half of its layer's depth
RADIUS = 500.0  # nm: every swimmer 1 µm across
LENGTHS = tuple(1900.0 + 100.0 * k for k in range(8))  # nm, a swimmer's whole length: eight lengths, four swimmers of each
MOTOR_COUNTS = (4, 3, 5, 2, 4, 1, 3, 5, 2, 4, 3, 5, 4, 2, 3, 4)  # the motors of swimmer b: MOTOR_COUNTS[b % 16]
ALONG = 0.8  # the share of the rod's straight middle that motors stand along
TILT = math.radians(50.0)  # how far a motor's axis leans back from the rod's surface, towards -x
MOTOR_RATE = (90.0, 130.0)  # turns a second, each motor its own, either way
RUN_SPEED = (20000.0, 30000.0)  # nm a second, each swimmer its own
TUMBLE_TURN = 1.5  # turns a second, times the share of its motors reversed
TUMBLE_SPREAD = (0.6, 1.4)  # each tumble's own factor on that
ROLL = 2.5  # turns a second, times the net share of its motors turning the swimming way
WANDER = 0.35  # rad over the square root of a second: the heading's wander while it runs
EPISODE_RATE = 1.1  # a second: episodes of reversal while none is under way, before the response
ONE_SHARE = 0.35  # the share of episodes that reverse one motor
STAGGER = 0.05  # s: the others of an episode reverse within this of the first
SHORT_SHARE = 0.15  # the share of spells that are short
SHORT = (0.05, 0.11)  # s: a short spell
LONG_LEAST, LONG_MEAN_MORE, LONG_MOST = 0.13, 0.15, 0.6  # s: a long spell
STOP_RATE = 1.0 / 16.0  # a second: pauses of a motor turning the swimming way
STOP = (0.25, 0.7)  # s: a pause
MEMORY = 1.0  # s: the response's memory of the level met
GAIN = 10.0  # the response's gain
FLOOR = 0.2  # the least share of its own rate of episodes the response leaves
OFFSET = 200.0  # µM added to the remembered level in the response's ratio
WALL_REACH = 5000.0  # nm: within this of a wall along the chamber, a swimmer heading into it is turned away
REACH = tuple(min(WALL_REACH, 0.6 * (high - low) / 2.0) for low, high in zip(SWIM_LOW, SWIM_HIGH))  # each axis's reach: 1.5 µm through the depth, so that no swimmer is within reach of both
WALL_TURN = 2.0  # turns a second at the reach's edge, and more nearer the wall: times the square of the reach over the gap
WALL_TURN_MOST = 0.8  # rad: the most a swimmer is turned from a wall in one step
WALL_LEAVE = math.sin(math.radians(10.0))  # within reach, a swimmer is turned until it heads away from the wall by 10°
CLOSEST = 1000.0  # nm: the tool refuses a make in which a swimmer's middle comes nearer a wall than this
BACKGROUND = 1000.0  # µM at the start, away from the rich region
RICH_PEAK = 200.0  # µM more at the rich region's middle
RICH_AT = (12000.0, 4000.0)  # nm, along the chamber; the same through its depth
RICH_WIDTH = 10000.0  # nm: the rich region falls off as exp(-r^2 / (2 width^2)) along the chamber
UPTAKE_MOST = 450.0  # amol a second
UPTAKE_HALF = 5000.0  # µM: the level at which a swimmer takes half its most
SPREADING = 0.1  # µm^2 a second
AMOL_PER_UM3_UM = 1e-3  # a µM is 0.001 amol in a µm^3: a unit's conversion, not an invented number
SLOTS = 12  # the exchange's slots: a swimmer moves at most 1.9 µm in 1/16 s, so its column changes at most twice along x and twice along y: 5 columns of 2 cells at most, and a make that needs more is refused
START_TILT = 0.15  # the most a swimmer's heading rises or falls at the start (the sine of the angle)

# Swimmer 1's written schedule (swimmer-0, four motors), in steps after its start: (motor, first step, steps, state),
# the state -1 reversed and 0 stopped. Before and after it, swimmer 1 follows the rules every swimmer does; for QUIET
# steps before it, no episode or pause of its own begins, so that each one under way has ended when the schedule starts.
SCRIPT = (
    (1, 64, 38, -1),  # one motor reversed
    (0, 192, 32, -1), (2, 196, 26, -1),  # two reversed
    (0, 320, 45, -1), (1, 322, 38, -1), (2, 325, 41, -1), (3, 326, 36, -1),  # all four, staggered
    (3, 448, 64, 0),  # one stopped, and started again
    (2, 560, 8, -1),  # a reversal shorter than a change of form takes
)
SCRIPT_STEPS, QUIET = 640, 96
OPENING_AFTER = 60  # steps after the schedule's start the package opens at: just before its first reversal

FULL = {"id": PACKAGE_ID, "swimmers": 32, "seconds": 30, "script_at": 1280}
SMALL = {"id": SMALL_ID, "swimmers": 4, "seconds": 6, "script_at": 64}

# ---------------------------------------------------------------- the manifest's parameters: label and unit

PARAMETERS = {
    "swimmers": ("Swimmers in the run", "1"),
    "run_s": ("The run's length", "s"),
    "sample_interval_s": ("Time between two saved rows of the swimmers and their motors", "s"),
    "uptake_interval_s": ("Time between two saved rows of the uptake", "s"),
    "field_interval_s": ("Time between two saved rows of the glucose field", "s"),
    "seed": ("The seed of the toy's chance", "1"),
    "run_speed_least_um_s": ("The least run speed of a swimmer", "um/s"),
    "run_speed_most_um_s": ("The most run speed of a swimmer", "um/s"),
    "tumble_turn_turns_s": ("Turns a second of a tumble with every motor reversed", "1/s"),
    "tumble_spread_least": ("The least factor of a tumble's own turning", "1"),
    "tumble_spread_most": ("The most factor of a tumble's own turning", "1"),
    "roll_turns_s": ("Turns a second of the roll with every motor turning the swimming way", "1/s"),
    "wander_rad_sqrt_s": ("The heading's wander while it runs", "rad/s^0.5"),
    "wall_reach_um": ("How near a wall a swimmer heading into it is turned away", "um"),
    "wall_turn_turns_s": ("Turns a second of the turn away from a wall, at the edge of its reach", "1/s"),
    "wall_turn_most_rad": ("The most a swimmer is turned from a wall in one step", "rad"),
    "motor_rate_least_turns_s": ("The least rate of a motor", "1/s"),
    "motor_rate_most_turns_s": ("The most rate of a motor", "1/s"),
    "motor_tilt_deg": ("How far a motor's axis leans back from the rod's surface", "deg"),
    "episode_rate_s": ("Episodes of reversal a second, before the response", "1/s"),
    "one_motor_share": ("The share of episodes that reverse one motor", "1"),
    "stagger_s": ("The most time between the first and another motor of an episode reversing", "s"),
    "short_spell_share": ("The share of spells reversed that are short", "1"),
    "short_spell_least_s": ("The shortest short spell", "s"),
    "short_spell_most_s": ("The longest short spell", "s"),
    "long_spell_least_s": ("The shortest long spell", "s"),
    "long_spell_mean_more_s": ("A long spell's mean time beyond its shortest", "s"),
    "long_spell_most_s": ("The longest long spell", "s"),
    "pause_rate_s": ("Pauses of a turning motor a second", "1/s"),
    "pause_least_s": ("The shortest pause", "s"),
    "pause_most_s": ("The longest pause", "s"),
    "memory_s": ("The response's memory of the level met", "s"),
    "gain": ("The response's gain", "1"),
    "floor": ("The least share of its own rate of episodes the response leaves", "1"),
    "offset_uM": ("The level added to the remembered level in the response's ratio", "uM"),
    "schedule_start_s": ("The time swimmer 1's written schedule starts", "s"),
    "schedule_s": ("The length of swimmer 1's written schedule", "s"),
    "schedule_quiet_s": ("How long before swimmer 1's schedule it begins no episode or pause of its own", "s"),
    "background_uM": ("Glucose at the start, away from the rich region", "uM"),
    "rich_peak_uM": ("Glucose at the start at the rich region's middle, more than elsewhere", "uM"),
    "rich_width_um": ("The width over which the rich region falls off", "um"),
    "uptake_most_amol_s": ("The most a swimmer takes up a second", "amol/s"),
    "uptake_half_uM": ("The level at which a swimmer takes up half its most", "uM"),
    "spreading_um2_s": ("How fast the level spreads between cells", "um^2/s"),
    "cell_um": ("A cell of the grid", "um"),
}


def invented(says):
    return {"kind": "simulated", "provider_ref": "demo-swimmers", "says": f"Invented: {says}"}


TOY = invented("written by the toy of invented rules, as a model's output would be; no run of Cells' engine.")
SET = {"kind": "prescribed", "provider_ref": "demo-swimmers", "says": "Invented: swimmer 1's written schedule; no run of Cells' engine."}
ALWAYS = {"birth_s": None, "death_s": None}
STATE_WORDS = ("running", "tumbling", "slowed", "standing")  # a swimmer's state, by its number in swimmer-state

# ---------------------------------------------------------------- small helpers


def unit(v):
    size = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / size, v[1] / size, v[2] / size)


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def qmul(a, b):
    """a then b in a's frame: the product a b of two turns as (x, y, z, w)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


def about(axis, angle):
    s = math.sin(angle / 2.0)
    return (axis[0] * s, axis[1] * s, axis[2] * s, math.cos(angle / 2.0))


def rotate(q, v):
    x, y, z, w = q
    tx, ty, tz = 2.0 * (y * v[2] - z * v[1]), 2.0 * (z * v[0] - x * v[2]), 2.0 * (x * v[1] - y * v[0])
    return (v[0] + w * tx + y * tz - z * ty, v[1] + w * ty + z * tx - x * tz, v[2] + w * tz + x * ty - y * tx)


def normalised(q, before):
    """q of length one, in the same half of the turns' sphere as the turn before it (so that slerp takes the short way)."""
    size = math.sqrt(sum(c * c for c in q))
    q = tuple(c / size for c in q)
    return tuple(-c for c in q) if before is not None and sum(a * b for a, b in zip(q, before)) < 0.0 else q


def from_to(a, b):
    """The turn that takes the unit vector a to the unit vector b."""
    d = dot(a, b)
    if d < -1.0 + 1e-12:
        side = unit(cross(a, (1.0, 0.0, 0.0) if abs(a[0]) < 0.9 else (0.0, 1.0, 0.0)))
        return (side[0], side[1], side[2], 0.0)
    c = cross(a, b)
    return normalised((c[0], c[1], c[2], 1.0 + d), None)


class Chance:
    """The toy's chance, from one seed, through random.Random.random alone (its sequence is the same on every Python)."""

    def __init__(self, seed):
        self.rng = random.Random(seed)

    def uniform(self, a, b):
        return a + (b - a) * self.rng.random()

    def chance(self, p):
        return self.rng.random() < p

    def below(self, n):
        return min(n - 1, int(self.rng.random() * n))

    def normal(self):
        u = 1.0 - self.rng.random()
        return math.sqrt(-2.0 * math.log(u)) * math.cos(2.0 * math.pi * self.rng.random())

    def exponential(self, mean):
        return -mean * math.log(1.0 - self.rng.random())

    def steps(self, seconds):
        return max(1, round(seconds * STEPS_PER_S))


def declared(names):
    return [{"parameter_id": name, "label": PARAMETERS[name][0], "unit": PARAMETERS[name][1]} for name in names]


def cell_of(place):
    """The number of the grid's cell that holds a place, as the reader finds it (min(floor(t), n - 1) along each axis)."""
    at = []
    for axis in range(3):
        t = (place[axis] - LOW[axis]) / SPACING[axis]
        if not 0.0 <= t <= SHAPE[axis]:
            raise ValueError(f"a swimmer left the grid along axis {axis}: {place}")
        at.append(min(math.floor(t), SHAPE[axis] - 1))
    return at[0] + SHAPE[0] * (at[1] + SHAPE[1] * at[2])


def stencil(place):
    """The column of cells that holds a place, through the chamber's depth: each of its cells with an even share. The level
    is the same through the depth (it evens out across 10 µm far faster than along the chamber), and stays so."""
    at = []
    for axis in range(2):
        t = (place[axis] - LOW[axis]) / SPACING[axis]
        at.append(min(max(math.floor(t), 0), SHAPE[axis] - 1))
    nx, ny, nz = SHAPE
    return [(at[0] + nx * (at[1] + ny * k), 1.0 / nz) for k in range(nz)]


def spread(level, ks):
    """One step of the spreading, closed at the walls: each pair of neighbouring cells along an axis exchanges that axis's
    share `ks[axis]` of its difference. What one cell loses its neighbour gains, so the sum is kept to rounding."""
    nx, ny, nz = SHAPE
    plane, n = nx * ny, len(level)
    change = [0.0] * n
    kx, ky, kz = ks
    for row in range(0, n, nx):
        for i in range(row, row + nx - 1):
            f = kx * (level[i + 1] - level[i])
            change[i] += f
            change[i + 1] -= f
    for layer in range(0, n, plane):
        for i in range(layer, layer + plane - nx):
            f = ky * (level[i + nx] - level[i])
            change[i] += f
            change[i + nx] -= f
    for i in range(0, n - plane):
        f = kz * (level[i + plane] - level[i])
        change[i] += f
        change[i + plane] -= f
    return [v + c for v, c in zip(level, change)]


# ---------------------------------------------------------------- the toy


class Motor:
    def __init__(self, entity, label, rate, mount, axis):
        self.entity, self.label, self.rate, self.mount, self.axis = entity, label, rate, mount, axis
        self.state, self.until, self.phase = 1, None, 0.0


class Swimmer:
    def __init__(self, b, chance):
        self.b, self.entity, self.label = b, f"swimmer-{b}", f"Swimmer {b + 1}"
        self.length = LENGTHS[b % len(LENGTHS)]
        self.between = self.length - 2.0 * RADIUS
        self.speed = chance.uniform(*RUN_SPEED)
        count = MOTOR_COUNTS[b % len(MOTOR_COUNTS)]
        start = chance.uniform(0.0, 2.0 * math.pi)
        self.motors = []
        for k in range(count):
            around = start + 2.0 * math.pi * (k + chance.uniform(0.15, 0.85)) / count
            along = (chance.uniform(-0.5, 0.5)) * ALONG * self.between
            normal = (0.0, math.cos(around), math.sin(around))
            axis = (-math.sin(TILT), math.cos(TILT) * normal[1], math.cos(TILT) * normal[2])
            mount = (along, RADIUS * normal[1], RADIUS * normal[2])
            self.motors.append(Motor(f"{self.entity}-motor-{k}", f"Motor {k + 1} of swimmer {b + 1}", chance.uniform(*MOTOR_RATE), mount, axis))
        margin = [min(REACH[a] + 2000.0, (SWIM_HIGH[a] - SWIM_LOW[a]) / 2.0 - START_KEEP) for a in range(3)]
        self.place = tuple(chance.uniform(SWIM_LOW[a] + margin[a], SWIM_HIGH[a] - margin[a]) for a in range(3))
        z = chance.uniform(-START_TILT, START_TILT)
        phi = chance.uniform(0.0, 2.0 * math.pi)
        heading = (math.sqrt(1.0 - z * z) * math.cos(phi), math.sqrt(1.0 - z * z) * math.sin(phi), z)
        self.turn = normalised(qmul(from_to((1.0, 0.0, 0.0), heading), about((1.0, 0.0, 0.0), chance.uniform(0.0, 2.0 * math.pi))), None)
        self.pending = []  # (step, motor, steps, state): reversals or pauses still to begin
        self.tumbling, self.row_state, self.counts = False, 0, (count, 0, count)
        self.tumble_way, self.tumble_factor = 1.0, 1.0
        self.memory, self.signal = None, 0.0
        self.stock = 0.0
        self.taken = {}  # cell -> amount, since the uptake's row before, in the order first met


def make(folder_out, plan):
    """Step the toy and write the package. Returns the package's folder and a few counts for the summary."""
    chance = Chance(SEED)
    count, steps = plan["swimmers"], plan["seconds"] * STEPS_PER_S
    script_at = plan["script_at"]
    folder = folder_out / plan["id"]
    nx, ny, nz = SHAPE
    per_cell = math.prod(h / 1000.0 for h in SPACING) * AMOL_PER_UM3_UM  # amol in a cell for each µM of its level
    swimmers = [Swimmer(b, chance) for b in range(count)]
    if len(swimmers[0].motors) != 4:
        raise ValueError("swimmer 1's schedule is written for four motors")
    for motor, first, length, state in SCRIPT:
        swimmers[0].pending.append((script_at + first, motor, length, state))

    def scripted(s, n):
        return s.b == 0 and script_at - QUIET <= n < script_at + SCRIPT_STEPS

    # The glucose at the start, at each cell's middle.
    level = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                middle = (LOW[0] + (i + 0.5) * SPACING[0], LOW[1] + (j + 0.5) * SPACING[1])
                r2 = sum((middle[a] - RICH_AT[a]) ** 2 for a in range(2))  # the same through the chamber's depth
                level.append(BACKGROUND + RICH_PEAK * math.exp(-r2 / (2.0 * RICH_WIDTH * RICH_WIDTH)))
    spread_k = tuple(SPREADING * (SPREAD_EVERY * DT) / (h / 1000.0) ** 2 for h in SPACING)
    total_at_start = math.fsum(level) * per_cell

    motors = [m for s in swimmers for m in s.motors]
    positions, orientations = [], []
    phases = {m.entity: [] for m in motors}
    motor_states, swimmer_states, tumbling_rows = [], [], []
    uptake_cells, uptake_amounts, uptake_valid, stocks, left = [], [], [], [], []
    field_rows, events = [], []
    sequence = {}

    def event(n, kind, label, entities, origin, change):
        """An exact event on the saved row n. Only swimmer 1's are saved (the recording reduction `events-of-one`): every
        swimmer's changes stand in its tracks, and 32 swimmers' would put about a thousand marks on a 30 s timeline."""
        if not entities[0].startswith(f"{swimmers[0].entity}-") and entities[0] != swimmers[0].entity:
            return
        t = n * DT
        seq = sequence.get(n, 0)
        sequence[n] = seq + 1
        events.append({"event_id": f"e{len(events)}", "kind": kind, "label": label, "timing": {"kind": "exact", "time_s": t, "sequence": seq}, "entity_ids": entities, "origin": origin, "state_change": change, "source_resolution_s": DT})

    def save_bodies():
        for s in swimmers:
            positions.extend(s.place)
            orientations.extend(s.turn)
        for m in motors:
            phases[m.entity].append(m.phase)

    def save_uptake(first):
        for s in swimmers:
            pairs = list(s.taken.items())
            if len(pairs) > SLOTS:
                raise ValueError(f"{s.entity} took from {len(pairs)} cells in a row, more than its {SLOTS} slots")
            uptake_valid.append(0 if first else 1)
            for slot in range(SLOTS):
                cell, amount = pairs[slot] if slot < len(pairs) else (0, 0.0)
                uptake_cells.append(cell)
                uptake_amounts.append(amount)
            s.taken = {}
            stocks.append(s.stock)
        left.append(math.fsum(level) * per_cell)

    save_bodies()
    save_uptake(True)
    field_rows.append(list(level))
    for s in swimmers:
        here = level[cell_of(s.place)]
        s.memory = here
    walls_turned, closest, nearest = 0, math.inf, None
    for n in range(steps):
        tumbling_now = 0
        for s in swimmers:
            mine = scripted(s, n)
            # Ends of spells and pauses at this step.
            for m in s.motors:
                if m.until == n:
                    if m.state == 0:
                        event(n, "example.motor_started", f"{m.label} starts again", [m.entity], SET if mine else TOY, {"from": "stopped", "to": "counter-clockwise"})
                    m.state, m.until = 1, None
            # What begins at this step: written, or by the rules.
            for item in [p for p in s.pending if p[0] == n]:
                s.pending.remove(item)
                _, k, length, state = item
                m = s.motors[k]
                if m.state != 1:
                    if mine:
                        raise ValueError(f"swimmer 1's schedule asks {m.entity} to change at step {n}, where it does not turn the swimming way")
                    continue
                m.state, m.until = state, n + length
                if state == 0:
                    event(n, "example.motor_stopped", f"{m.label} stops", [m.entity], SET if mine else TOY, {"from": "counter-clockwise", "to": "stopped"})
            if not mine:
                turning = [m for m in s.motors if m.state == 1]
                under_way = any(m.state == -1 for m in s.motors) or any(p[3] == -1 for p in s.pending)
                rate = EPISODE_RATE * min(1.0, max(FLOOR, 1.0 - GAIN * s.signal))
                if not under_way and turning and chance.chance(rate * DT):
                    picked = list(turning)
                    many = 1 if len(picked) == 1 or chance.chance(ONE_SHARE) else 2 + chance.below(len(picked) - 1)
                    chosen = []
                    for _ in range(many):
                        chosen.append(picked.pop(chance.below(len(picked))))
                    for order, m in enumerate(chosen):
                        delay = 0 if order == 0 else chance.below(chance.steps(STAGGER) + 1)
                        if chance.chance(SHORT_SHARE):
                            spell = chance.steps(chance.uniform(*SHORT))
                        else:
                            spell = chance.steps(min(LONG_MOST, LONG_LEAST + chance.exponential(LONG_MEAN_MORE)))
                        k = s.motors.index(m)
                        if delay == 0:
                            m.state, m.until = -1, n + spell
                        else:
                            s.pending.append((n + delay, k, spell, -1))
                for m in s.motors:
                    if m.state == 1 and not any(p[1] == s.motors.index(m) for p in s.pending) and chance.chance(STOP_RATE * DT):
                        m.state, m.until = 0, n + chance.steps(chance.uniform(*STOP))
                        event(n, "example.motor_stopped", f"{m.label} stops", [m.entity], TOY, {"from": "counter-clockwise", "to": "stopped"})
            # The swimmer's state in this step, from its motors' alone.
            ccw = sum(1 for m in s.motors if m.state == 1)
            cw = sum(1 for m in s.motors if m.state == -1)
            total = len(s.motors)
            state = 1 if cw else 0 if ccw == total else 3 if ccw == 0 else 2
            if cw and not s.tumbling:
                around = chance.uniform(0.0, 2.0 * math.pi)
                s.tumble_way, s.tumble_factor = (1.0 if around < math.pi else -1.0), chance.uniform(*TUMBLE_SPREAD)
                reversed_now = [m for m in s.motors if m.state == -1]
                event(n, "example.tumble_began", f"{s.label} begins to tumble: {len(reversed_now)} of its {total} motors turn clockwise", [s.entity, *(m.entity for m in reversed_now)], SET if mine else TOY, {"from": STATE_WORDS[s.row_state], "to": "tumbling"})
            s.tumbling = bool(cw)
            tumbling_now += 1 if cw else 0
            s.row_state = state
            s.counts = (ccw, cw, total)
        for s in swimmers:
            swimmer_states.append(s.row_state)
        for m in motors:
            motor_states.append(0 if m.state == 1 else 1 if m.state == -1 else 2)
        tumbling_rows.append(float(tumbling_now))
        # The motion over this step, by the one rule.
        for s in swimmers:
            ccw, cw, total = s.counts
            heading = rotate(s.turn, (1.0, 0.0, 0.0))
            speed = 0.0 if cw else s.speed * ccw / total
            s.place = tuple(s.place[a] + speed * DT * heading[a] for a in range(3))
            turn = s.turn
            if ccw != cw:
                turn = qmul(turn, about((1.0, 0.0, 0.0), 2.0 * math.pi * ROLL * (ccw - cw) / total * DT))
            if cw:
                # In the shallow chamber a tumble turns the swimmer about the chamber's upright (the world's z), one way or the
                # other: its heading's rise is kept, and it turns along the chamber.
                turn = qmul(about((0.0, 0.0, 1.0), s.tumble_way * 2.0 * math.pi * TUMBLE_TURN * s.tumble_factor * cw / total * DT), turn)
            elif speed > 0.0:
                # The heading wanders along the chamber: a small turn about its upright.
                turn = qmul(about((0.0, 0.0, 1.0), WANDER * math.sqrt(DT) * chance.normal()), turn)
            if speed > 0.0:
                # The side walls within reach that the swimmer does not head away from by 10° turn it along the chamber,
                # about its upright, towards the way out of them all (a corner's two together); the lid or the middle
                # plane tilts it, about the level line across its heading. Each turn is the harder the nearer the wall.
                heading = rotate(turn, (1.0, 0.0, 0.0))
                push, most = [0.0, 0.0], 0.0
                for a in range(2):
                    for side in (-1.0, 1.0):
                        gap = SWIM_HIGH[a] - s.place[a] if side > 0 else s.place[a] - SWIM_LOW[a]
                        if gap < REACH[a] and side * heading[a] > -WALL_LEAVE:
                            weight = (REACH[a] / max(gap, 1.0)) ** 2
                            push[a] -= side * weight
                            most = max(most, weight)
                if most > 0.0:
                    way = heading[0] * push[1] - heading[1] * push[0]
                    turn = qmul(about((0.0, 0.0, 1.0 if way >= 0.0 else -1.0), min(WALL_TURN_MOST, 2.0 * math.pi * WALL_TURN * DT * most)), turn)
                    walls_turned += 1
                for side in (-1.0, 1.0):
                    heading = rotate(turn, (1.0, 0.0, 0.0))
                    gap = SWIM_HIGH[2] - s.place[2] if side > 0 else s.place[2] - SWIM_LOW[2]
                    if gap < REACH[2] and side * heading[2] > -WALL_LEAVE:
                        axis = cross(heading, (0.0, 0.0, -side))
                        if math.sqrt(dot(axis, axis)) < 1e-9:
                            axis = rotate(turn, (0.0, 1.0, 0.0))
                        turn = qmul(about(unit(axis), min(WALL_TURN_MOST, 2.0 * math.pi * WALL_TURN * DT * (REACH[2] / max(gap, 1.0)) ** 2)), turn)
                        walls_turned += 1
            s.turn = normalised(turn, s.turn)
            for a in range(3):
                gap = min(s.place[a] - SWIM_LOW[a], SWIM_HIGH[a] - s.place[a])
                if gap < closest:
                    closest, nearest = gap, (s.entity, n, a, s.row_state)
            for m in s.motors:
                if m.state != 0:
                    m.phase = m.phase + m.state * 2.0 * math.pi * m.rate * DT
        # The uptake at the step's end, from the column of cells that holds each swimmer's middle, split evenly through it.
        for s in swimmers:
            cell_of(s.place)  # inside the grid, or the make is refused
            block = stencil(s.place)
            here = sum(level[cell] * share for cell, share in block)
            s.memory += (here - s.memory) * DT / MEMORY
            s.signal = (here - s.memory) / (s.memory + OFFSET)
            rate = UPTAKE_MOST * here / (UPTAKE_HALF + here) * DT
            for cell, share in block:
                if share <= 0.0:
                    continue
                taken = min(rate * share, level[cell] * per_cell)
                level[cell] -= taken / per_cell
                s.stock += taken
                s.taken[cell] = s.taken.get(cell, 0.0) + taken
        if (n + 1) % SPREAD_EVERY == 0:
            level = spread(level, spread_k)
        save_bodies()
        if (n + 1) % UPTAKE_EVERY == 0:
            save_uptake(False)
        if (n + 1) % FIELD_EVERY == 0:
            field_rows.append(list(level))
    if closest < CLOSEST:
        raise ValueError(f"a swimmer's middle came within {closest} nm of a wall (swimmer, step, axis, state: {nearest})")
    # The last row says the step it ends.
    swimmer_states.extend(swimmer_states[-count:])
    motor_states.extend(motor_states[-len(motors):])
    tumbling_rows.append(tumbling_rows[-1])
    return write(folder, plan, swimmers, motors, positions, orientations, phases, motor_states, swimmer_states, tumbling_rows, uptake_cells, uptake_amounts, uptake_valid, stocks, left, field_rows, events, total_at_start, {"walls_turned": walls_turned, "closest_nm": closest})


# ---------------------------------------------------------------- the package


def write(folder, plan, swimmers, motors, positions, orientations, phases, motor_states, swimmer_states, tumbling_rows, uptake_cells, uptake_amounts, uptake_valid, stocks, left, field_rows, events, total_at_start, counts):
    count, steps = len(swimmers), plan["seconds"] * STEPS_PER_S
    end = float(plan["seconds"])
    times = [n * DT for n in range(steps + 1)]
    uptake_times = [n * DT for n in range(0, steps + 1, UPTAKE_EVERY)]
    field_times = [n * DT for n in range(0, steps + 1, FIELD_EVERY)]
    nx, ny, nz = SHAPE
    arrays = F.Arrays(RUN_ID)
    whole = {"start_s": 0.0, "end_s": end, "end_inclusive": True}
    arrays.add("bodies-time", "float64", ["sample"], [len(times)], times, times=times)
    arrays.add("uptake-time", "float64", ["sample"], [len(uptake_times)], uptake_times, times=uptake_times)
    arrays.add("medium-time", "float64", ["sample"], [len(field_times)], field_times, times=field_times)
    names = [s.entity for s in swimmers]
    xyz, xyzw = {"xyz": list(C.COMPONENT_AXES["xyz"])}, {"xyzw": list(C.COMPONENT_AXES["xyzw"])}
    arrays.add("swimmer-position", "float64", ["sample", "entity", "xyz"], [len(times), count, 3], positions, index_maps=xyz, times=times)
    arrays.add("swimmer-orientation", "float64", ["sample", "entity", "xyzw"], [len(times), count, 4], orientations, index_maps=xyzw, times=times)
    for m in motors:
        arrays.add(f"{m.entity}-phase-values", "float64", ["sample", "entity"], [len(times), 1], phases[m.entity], times=times)
    arrays.add("motor-state-values", "uint8", ["sample", "entity"], [len(times), len(motors)], motor_states, times=times)
    arrays.add("swimmer-state-values", "uint8", ["sample", "entity"], [len(times), count], swimmer_states, times=times)
    arrays.add("tumbling-values", "float64", ["sample", "entity"], [len(times), 1], tumbling_rows, times=times)
    arrays.add("uptake-cell", "uint32", ["sample", "entity", "slot"], [len(uptake_times), count, SLOTS], uptake_cells, times=uptake_times)
    arrays.add("uptake-amount", "float64", ["sample", "entity", "slot"], [len(uptake_times), count, SLOTS], uptake_amounts, times=uptake_times)
    arrays.add("uptake-valid", "uint8", ["sample", "entity"], [len(uptake_times), count], uptake_valid, times=uptake_times)
    arrays.add("stock-values", "float64", ["sample", "entity"], [len(uptake_times), count], stocks, times=uptake_times)
    arrays.add("glucose-left-values", "float64", ["sample", "entity"], [len(uptake_times), 1], left, times=uptake_times)
    flat_field = [v for row in field_rows for v in row]
    arrays.add("glucose-values", "float64", ["sample", *C.GRID_AXES], [len(field_times), nz, ny, nx], flat_field, times=field_times)
    grid = {"shape": list(SHAPE), "low": list(LOW), "spacing": list(SPACING), "values_at": "cell"}
    policy = {"value": "linear", "max_gap_s": FIELD_EVERY * DT, "basis": "Invented: each cell's level is taken to change at a constant rate between saved times"}
    field = {"field_id": "glucose", "label": "Glucose", "entity_id": "medium", "frame_id": "world", "quantity": {"meaning": "The level of glucose in the medium, the mean over each cell (invented numbers)", "unit": "uM", "role": "state"}, "epochs": [{"epoch_id": "g0", "start_s": 0.0, "end_s": None, "grid": grid}]}
    # The level each swimmer met: the saved field's own value at its place, as the reader gives it.
    met = []
    for row, t in enumerate(uptake_times):
        n = row * UPTAKE_EVERY
        for b in range(count):
            place = positions[3 * (n * count + b) : 3 * (n * count + b) + 3]
            found = F.grid_met(field, grid, flat_field, None, None, field_times, policy, place, t)
            if found is None:
                raise ValueError(f"no level met by swimmer {b} at {t}")
            met.append(found)
    arrays.add("level-met-values", "float64", ["sample", "entity"], [len(uptake_times), count], met, times=uptake_times)

    every_motor = [m.entity for m in motors]
    phase_ids = [f"{m.entity}-phase" for m in motors]
    smooth = "Invented: a constant rate between saved rows"
    frames = [{"frame_id": f"{s.entity}-frame", "parent_frame_id": "world", "pose_track_id": "swimmer-pose", "origin": TOY} for s in swimmers]
    entities = [{"id": "medium", "label": "The medium", "type": "example.medium", "instance_kind": "context", "lifetime": ALWAYS}]
    shapes, relationships, models = [], [], []
    tracks = [{"track_id": "swimmer-pose", "kind": "rigid_pose", "label": "Where each swimmer is and how it is turned", "entity_ids": names, "frame_ids": [f"{s.entity}-frame" for s in swimmers], "parent_frame_id": "world", "stream_id": "bodies", "segments": [{"segment_id": "s0", "arrays": {"position": "swimmer-position", "orientation": "swimmer-orientation"}, "interpolation": {"position": "linear", "orientation": "slerp", "max_gap_s": DT, "basis": "Invented: a constant velocity and a constant turn through each toy step"}}], "origin": TOY}]
    words = {"positive": "counter-clockwise", "negative": "clockwise", "seen_from": "the far end of the motor's thread, outside the swimmer"}
    for s in swimmers:
        entities.append({"id": s.entity, "label": s.label, "type": "example.swimmer", "instance_kind": "individual", "lifetime": ALWAYS, "frame_id": f"{s.entity}-frame"})
        shapes.append({"representation_id": f"{s.entity}-shape", "entity_id": s.entity, "frame_id": f"{s.entity}-frame", "kind": "capsule", "axis": [1.0, 0.0, 0.0], "length": s.between, "radius": RADIUS, "origin": invented("the swimmer's length and width, as a model that has a body would state them.")})
        turning = []
        for m in s.motors:
            frames.append({"frame_id": f"{m.entity}-frame", "parent_frame_id": f"{s.entity}-frame", "phase_attachment": {"track_id": f"{m.entity}-phase", "axis_in_mount": [0.0, 0.0, 1.0], "mount": {"position": list(m.mount), "orientation": list(from_to((0.0, 0.0, 1.0), m.axis))}, "rest": {"position": [0.0, 0.0, 0.0], "orientation": [0.0, 0.0, 0.0, 1.0]}}, "origin": invented("where the motor stands on its swimmer and the axis it turns about, as a model that has them would state them.")})
            entities.append({"id": m.entity, "label": m.label, "type": "example.motor", "instance_kind": "individual", "lifetime": ALWAYS, "frame_id": f"{m.entity}-frame"})
            relationships.append({"kind": "part_of", "from": m.entity, "to": s.entity, "intervals": [{"start_s": 0.0, "end_s": None}]})
            tracks.append({"track_id": f"{m.entity}-phase", "kind": "phase", "label": f"Angle of {m.label.lower()}", "entity_ids": [m.entity], "unit": "rad", "unwrapped": True, "stream_id": "bodies", "direction_words": words, "zero_definition": "The motor's angle at the first sample", "segments": [{"segment_id": "s0", "arrays": {"value": f"{m.entity}-phase-values"}, "interpolation": {"value": "phase_linear", "max_gap_s": DT, "basis": "Invented: each motor turns at a constant rate through each toy step"}}], "origin": TOY})
            turning.append({"entity_id": m.entity, "frame_id": f"{m.entity}-frame", "role": "flagellum", "leaves": "+axis", "foot": "mount"})
        models.append({
            "body_model_id": f"{s.entity}-model", "entity_id": s.entity, "kind": "rod_bacterium", "taxon": 83333,
            "origin": {"kind": "illustrative", "says": "Invented numbers: each swimmer is drawn with the viewer's model of a rod-shaped bacterium, at the sizes of its file for E. coli (taxon 83333), for the picture; nothing here was measured of that organism."},
            "ports": {
                "pose": {"frame_id": f"{s.entity}-frame"},
                "shape": {"representation_id": f"{s.entity}-shape", "stands_for": "cell_membrane"},
                "turning": turning,
                "places": [{"track_id": "level-met", "place": "envelope", "display": "tint"}, {"track_id": "stock", "place": "cytoplasm", "display": "level"}, {"track_id": "motor-state", "place": "filament", "display": "tint"}],
            },
        })
    tracks += [
        {"track_id": "motor-state", "kind": "quantity", "label": "Which way each motor turns", "entity_ids": every_motor, "stream_id": "bodies", "quantity": {"meaning": "Which way each motor turns through the step a saved row begins, seen from the far end of its thread, or that it stands still (invented)", "unit": "1", "role": "categorical", "categories": {"0": "counter-clockwise", "1": "clockwise", "2": "stopped"}}, "segments": [{"segment_id": "s0", "arrays": {"value": "motor-state-values"}, "interpolation": {"value": "hold"}}], "origin": TOY},
        {"track_id": "swimmer-state", "kind": "quantity", "label": "What each swimmer does", "entity_ids": names, "stream_id": "bodies", "quantity": {"meaning": "What each swimmer does through the step a saved row begins, by the toy's one rule from its motors (invented)", "unit": "1", "role": "categorical", "categories": {"0": "running", "1": "tumbling", "2": "slowed", "3": "standing"}}, "segments": [{"segment_id": "s0", "arrays": {"value": "swimmer-state-values"}, "interpolation": {"value": "hold"}}], "origin": TOY},
        {"track_id": "tumbling", "kind": "quantity", "label": "Swimmers tumbling", "entity_ids": ["medium"], "stream_id": "bodies", "quantity": {"meaning": "How many swimmers tumble through the step a saved row begins (invented)", "unit": "1", "role": "state"}, "segments": [{"segment_id": "s0", "arrays": {"value": "tumbling-values"}, "interpolation": {"value": "hold"}}], "origin": TOY},
        {"track_id": "glucose-samples", "kind": "field", "label": "Glucose, saved", "field_id": "glucose", "entity_ids": ["medium"], "stream_id": "medium", "segments": [{"segment_id": "s0", "topology_epoch": "g0", "arrays": {"value": "glucose-values"}, "interpolation": policy}], "origin": TOY},
        {"track_id": "level-met", "kind": "quantity", "label": "The glucose each swimmer met", "entity_ids": names, "stream_id": "uptake", "quantity": {"meaning": "The level of glucose at the swimmer's middle, the saved field's own value there (invented)", "unit": "uM", "role": "state", "sampled_from": {"field_id": "glucose"}}, "segments": [{"segment_id": "s0", "arrays": {"value": "level-met-values"}, "interpolation": {"value": "linear", "max_gap_s": UPTAKE_EVERY * DT, "basis": smooth}}], "origin": TOY},
        {"track_id": "stock", "kind": "quantity", "label": "Glucose each swimmer holds", "entity_ids": names, "stream_id": "uptake", "quantity": {"meaning": "The glucose each swimmer has taken from the medium since the start; nothing leaves it (invented)", "unit": "amol", "role": "state"}, "segments": [{"segment_id": "s0", "arrays": {"value": "stock-values"}, "interpolation": {"value": "linear", "max_gap_s": UPTAKE_EVERY * DT, "basis": smooth}}], "origin": TOY},
        {"track_id": "glucose-left", "kind": "quantity", "label": "Glucose left in the medium", "entity_ids": ["medium"], "stream_id": "uptake", "quantity": {"meaning": "The glucose in the whole medium: each cell's level times its volume, added (invented)", "unit": "amol", "role": "state"}, "segments": [{"segment_id": "s0", "arrays": {"value": "glucose-left-values"}, "interpolation": {"value": "linear", "max_gap_s": UPTAKE_EVERY * DT, "basis": smooth}}], "origin": TOY},
        {"track_id": "uptake", "kind": "exchange", "label": "Glucose each swimmer took from the medium", "field_id": "glucose", "entity_ids": names, "stream_id": "uptake", "amount": {"meaning": "The glucose a swimmer took from a cell since the row before (invented)", "unit": "amol", "positive": "from_field"}, "segments": [{"segment_id": "s0", "topology_epoch": "g0", "arrays": {"cell": "uptake-cell", "amount": "uptake-amount", "validity": "uptake-valid"}, "interpolation": {"cell": "sample_only", "amount": "sample_only"}}], "origin": TOY},
    ]

    # The physical approximations: each the toy's, invented, in the namespace example, with its numbers as it ran.
    def numbers(*pairs):
        return [{"parameter_id": name, "value": value, "source": f"Invented: {why}"} for name, value, why in pairs]

    script_motors = [m.entity for m in swimmers[0].motors]
    schedule_s = plan["script_at"] * DT
    physical = [
        {"id": "motion", "label": "How each swimmer moves", "applies_to": {"entities": names, "tracks": ["swimmer-pose", "swimmer-state", "tumbling"]},
         "says": "Invented: one rule moves every swimmer, from its motors' states in each toy step alone. While every motor turns counter-clockwise (the swimming sense, seen from the far end of its thread), it runs along its own long axis at its own speed, its heading wandering a little along the chamber; while any motor turns clockwise, it tumbles: it turns about the chamber's upright, one way or the other as the tumble begins, faster the more of its motors are reversed, and does not advance; while none is reversed and some stand still, it runs slower, by the share turning; while all stand still, it does not move. It rolls about its long axis against its motors' net turning.",
         "resolved": ["Each swimmer's place and turn", "Whether it runs, tumbles, runs slowed or stands"], "eliminated": ["The flow of the water about a swimmer and its threads", "Its thermal motion", "Swimmers meeting one another"],
         "pieces": [{"id": "example.law.runAndTumble@1", "role": "law"}],
         "parameters": numbers(("run_speed_least_um_s", RUN_SPEED[0] / 1000.0, "the least of the swimmers' speeds, each drawn between the two"), ("run_speed_most_um_s", RUN_SPEED[1] / 1000.0, "the most of them"), ("tumble_turn_turns_s", TUMBLE_TURN, "how fast a tumble turns with every motor reversed"), ("tumble_spread_least", TUMBLE_SPREAD[0], "each tumble's own factor, drawn between the two"), ("tumble_spread_most", TUMBLE_SPREAD[1], "the same"), ("roll_turns_s", ROLL, "how fast a swimmer rolls"), ("wander_rad_sqrt_s", WANDER, "how much the heading wanders")),
         "reads": {"tracks": ["motor-state"]}, "sets": {"tracks": ["swimmer-pose", "swimmer-state", "tumbling"], "event_kinds": ["example.tumble_began"]}},
        {"id": "walls", "label": "Near a wall", "applies_to": {"entities": names, "tracks": ["swimmer-pose"]},
         "says": "Invented: the swimmers swim in the chamber's upper half, between its middle plane and the lid, and stay there: within 5 µm of a side wall (1.5 µm of the lid or of the middle plane), a swimmer that moves and does not head away from the wall by at least 10° is turned away from it, the harder the nearer it is (as the square of the reach over its gap). The chamber has no periodic wrap.",
         "resolved": ["A swimmer's turn near a wall"], "eliminated": ["What a real wall does to a swimmer"],
         "pieces": [{"id": "example.law.turnFromWalls@1", "role": "law"}],
         "parameters": numbers(("wall_reach_um", WALL_REACH / 1000.0, "how near a wall along the chamber the turn begins; 1.5 µm from the lid and from the middle plane"), ("wall_turn_turns_s", WALL_TURN, "how fast it turns away at the edge of the reach, the square of the reach over its gap times that nearer"), ("wall_turn_most_rad", WALL_TURN_MOST, "the most it turns away in one step")),
         "sets": {"tracks": ["swimmer-pose"]}},
        {"id": "motors", "label": "The motors", "applies_to": {"entities": every_motor, "tracks": [*phase_ids, "motor-state"]},
         "says": "Invented: each motor turns at its own rate, counter-clockwise or clockwise, or stands still. While none of a swimmer's motors is reversed, an episode of reversal begins now and then: it reverses one motor, or two to all of those turning, the first at once and the others within 0.05 s, each for a spell of its own, mostly longer than 0.12 s and now and then shorter. A motor turning counter-clockwise also stops now and then, and starts again. A stopped motor's angle is the same number row after row.",
         "resolved": ["Each motor's angle", "Which way each motor turns"], "eliminated": ["What drives a motor and what switches it"],
         "pieces": [{"id": "example.kind.flagellarMotor@1", "role": "kind"}, {"id": "example.law.motorSwitching@1", "role": "law"}],
         "parameters": numbers(("motor_rate_least_turns_s", MOTOR_RATE[0], "the least of the motors' rates, each drawn between the two"), ("motor_rate_most_turns_s", MOTOR_RATE[1], "the most of them"), ("motor_tilt_deg", 50.0, "how far each motor's axis leans back from the rod"), ("episode_rate_s", EPISODE_RATE, "how often an episode of reversal begins"), ("one_motor_share", ONE_SHARE, "how often an episode reverses one motor"), ("stagger_s", STAGGER, "how far apart the motors of an episode reverse"), ("short_spell_share", SHORT_SHARE, "how often a spell is short"), ("short_spell_least_s", SHORT[0], "the shortest short spell"), ("short_spell_most_s", SHORT[1], "the longest short spell"), ("long_spell_least_s", LONG_LEAST, "the shortest long spell"), ("long_spell_mean_more_s", LONG_MEAN_MORE, "a long spell's mean beyond its shortest"), ("long_spell_most_s", LONG_MOST, "the longest spell"), ("pause_rate_s", STOP_RATE, "how often a turning motor stops"), ("pause_least_s", STOP[0], "the shortest pause"), ("pause_most_s", STOP[1], "the longest pause"), ("seed", SEED, "the seed of the toy's chance")),
         "sets": {"tracks": [*phase_ids, "motor-state"], "event_kinds": ["example.motor_stopped", "example.motor_started"]}},
        {"id": "response", "label": "The response to the level met", "applies_to": {"entities": names},
         "says": "Invented: a swimmer begins episodes of reversal less often while the level of glucose it meets is rising, against its memory of what it met over about the last second; a falling level does not make it reverse more often. It reads the toy's own level of the column of cells that holds its middle, in each step.",
         "resolved": ["How often each swimmer's motors reverse"], "eliminated": ["The chain of reactions a response stands for"],
         "pieces": [{"id": "example.law.levelResponse@1", "role": "law"}],
         "parameters": numbers(("memory_s", MEMORY, "the memory"), ("gain", GAIN, "the gain"), ("floor", FLOOR, "the least share of the rate it leaves"), ("offset_uM", OFFSET, "the level added to the remembered one in the ratio")),
         "reads": {"fields": ["glucose"]}, "sets": {"tracks": ["motor-state"]}},
        {"id": "schedule", "label": "Swimmer 1's written schedule", "applies_to": {"entities": script_motors, "tracks": [f"{m}-phase" for m in script_motors]},
         "says": f"Invented: for {SCRIPT_STEPS * DT:g} s from {schedule_s:g} s, swimmer 1's motors follow a schedule written by hand, so that the picture shows one motor reversed, two, all four staggered, one stopped and started again, and a reversal shorter than a change of form takes. For {QUIET * DT:g} s before it no episode or pause of swimmer 1's own begins, so that each one under way has ended when it starts; before that and after it, the same rules as every other swimmer's.",
         "resolved": ["When swimmer 1's motors reverse and stop in that window"],
         "pieces": [{"id": "example.law.writtenSchedule@1", "role": "law"}],
         "parameters": numbers(("schedule_start_s", schedule_s, "when the schedule starts"), ("schedule_s", SCRIPT_STEPS * DT, "how long it lasts"), ("schedule_quiet_s", QUIET * DT, "how long before it swimmer 1 begins no episode or pause of its own")),
         "sets": {"tracks": ["motor-state"]}},
        {"id": "uptake", "label": "What the swimmers take up", "applies_to": {"tracks": ["uptake", "stock", "glucose-samples", "glucose-left"]},
         "says": "Invented and exaggerated: in each toy step each swimmer takes glucose from the column of cells, 1 µm by 1 µm across the chamber's depth, that holds its middle, split evenly through it, at a rate that saturates with the level there, never more than a cell holds; what it takes is what the cells lose, and it holds it, so that each pass leaves a paler track behind it. The level is the same through the chamber's depth (it evens out across 10 µm far faster than along it). Nothing enters or leaves the medium.",
         "resolved": ["What each swimmer takes", "The level of each cell"], "eliminated": ["What a swimmer does with what it takes"],
         "pieces": [{"id": "example.operator.glucoseUptake@1", "role": "operator"}],
         "parameters": numbers(("uptake_most_amol_s", UPTAKE_MOST, "the most a swimmer takes a second, far more than would let a hollow go unseen"), ("uptake_half_uM", UPTAKE_HALF, "the level at which it takes half that"), ("cell_um", SPACING[0] / 1000.0, "the grid's cell along the chamber, 5 µm through its depth")),
         "reads": {"fields": ["glucose"]}, "sets": {"tracks": ["uptake", "stock", "glucose-samples", "glucose-left"]}},
        {"id": "spreading", "label": "How the glucose spreads", "applies_to": {"tracks": ["glucose-samples", "glucose-left"]},
         "says": "Invented: every 1/16 s, each pair of neighbouring cells exchanges a share of the difference of their levels, and nothing passes the walls. It is far slower than glucose spreads in water: at that rate a box this size would even out in seconds and no hollow would show.",
         "resolved": ["The level of each cell"], "eliminated": ["The flow of the water"],
         "pieces": [{"id": "example.operator.slowSpreading@1", "role": "operator"}],
         "parameters": numbers(("spreading_um2_s", SPREADING, "far slower than glucose spreads in water"), ("background_uM", BACKGROUND, "the level at the start"), ("rich_peak_uM", RICH_PEAK, "the rich region's level more than that, at its middle"), ("rich_width_um", RICH_WIDTH / 1000.0, "how far the rich region reaches")),
         "reads": {"fields": ["glucose"]}, "sets": {"tracks": ["glucose-samples", "glucose-left"]}},
    ]
    run_wide = {"id": "invented", "applies_to": "run", "says": "Invented numbers: a toy of invented rules, stepped forward by the viewer's demonstration tool, wrote every number of this run. It is an illustration for the viewer: not a run of Cells' engine, not a model of anything measured, and not a result."}
    saved = {"id": "saved", "applies_to": "run", "says": f"The swimmers and their motors are saved at every toy step (1/{STEPS_PER_S} s); the uptake, what each swimmer holds, the level each met and the glucose left every 1/{STEPS_PER_S // UPTAKE_EVERY} s; the glucose field every 1/{STEPS_PER_S // FIELD_EVERY} s.", "sampling": "Every toy step for the swimmers and motors; coarser for the medium"}
    one = {"id": "events-of-one", "applies_to": {"entities": [swimmers[0].entity, *script_motors]}, "says": "Only swimmer 1's events are saved (it beginning to tumble, its motors stopping and starting again); every swimmer's state and every motor's are in their tracks, and about a thousand events of all 32 would hide one another on the timeline.", "selection": "The events of swimmer 1 and its motors alone"}
    detail = {"physical_approximation": [run_wide, *physical], "recording_reduction": [saved, one], "rendering_representation": []}
    capabilities = ["raw_binary@1", "rigid_pose@1", "phase_attachment@1", "entity_quantity@1", "events@1", C.FIELD_GRID_CAPABILITY, C.FIELD_EXCHANGE_CAPABILITY, C.BODY_MODEL_CAPABILITY]
    view = F.view_of(
        RUN_ID, 0.0, end, capabilities=capabilities, detail=detail, frames=frames, entities=entities, shapes=shapes, relationships=relationships, fields=[field],
        streams=[
            {"stream_id": "bodies", "label": f"The swimmers and their motors, every 1/{STEPS_PER_S} s", "segments": [{"segment_id": "s0", "support": whole, "time": "bodies-time"}]},
            {"stream_id": "uptake", "label": f"The uptake, every 1/{STEPS_PER_S // UPTAKE_EVERY} s", "segments": [{"segment_id": "s0", "support": whole, "time": "uptake-time"}]},
            {"stream_id": "medium", "label": f"The glucose field, every 1/{STEPS_PER_S // FIELD_EVERY} s", "segments": [{"segment_id": "s0", "support": whole, "time": "medium-time"}]},
        ],
        tracks=tracks, events="events.json",
    )
    view["time"]["origin"] = "The toy's first step"
    view["body_models"] = models
    events.sort(key=lambda item: (item["timing"]["time_s"], item["timing"]["sequence"]))
    F.write_run(folder, RUN_ID, view, arrays, events=events)
    for one in ("evidence.json",):  # the evidence's words, the toy's own
        path = folder / "runs" / RUN_ID / one
        evidence = json.loads(path.read_text("utf-8"))
        says = {"status": "not_checked", "says": "Invented numbers from a toy of invented rules: nothing is checked against a model or a measurement."}
        evidence["validation"] = {"numerical": says, "physical": says, "biological": says}
        F.write_json(path, evidence)

    run_parameters = {"swimmers": count, "run_s": end, "sample_interval_s": DT, "uptake_interval_s": UPTAKE_EVERY * DT, "field_interval_s": FIELD_EVERY * DT, "seed": SEED}
    run = F.run_entry(RUN_ID, RUN_ID, f"{count} swimmers in a glucose field, invented", run_parameters)
    # How it opens: paused just before swimmer 1's first written reversal, among the swimmers, swimmer 1 in the middle.
    opening_step = plan["script_at"] + OPENING_AFTER
    # The camera above swimmer 1, leaning out to the side away from the chamber's middle, so that it looks down on the
    # swimmer with the coloured floor (the slice across the middle plane) under and around it, the chamber beyond.
    at = positions[3 * (opening_step * count) : 3 * (opening_step * count) + 3]
    flat = math.hypot(at[0], at[1])
    away = (at[0] / flat, at[1] / flat) if flat > 1000.0 else (0.0, -1.0)
    look = unit((0.6 * away[0], 0.6 * away[1], 0.8))
    swarm = [at[a] + 16000.0 * look[a] for a in range(3)]  # near enough that swimmer 1 is drawn at the level `near`
    presets = [
        {"preset_id": "among", "label": "Among the swimmers", "frame_id": "world", "position": swarm, "target": list(at), "up": [0.0, 0.0, 1.0]},
        {"preset_id": "box", "label": "The whole chamber, from above", "frame_id": "world", "position": [0.0, -25000.0, 68000.0], "target": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0]},
        {"preset_id": "close", "label": "Close on a swimmer", "frame_id": "world", "position": [at[0] + 2500.0, at[1] - 7000.0, at[2] + 4000.0], "target": list(at), "up": [0.0, 0.0, 1.0]},
        {"preset_id": "motor", "label": "At a motor", "frame_id": "world", "position": [at[0] + 600.0, at[1] - 1700.0, at[2] + 1000.0], "target": list(at), "up": [0.0, 0.0, 1.0]},
    ]
    first = swimmers[0]
    hints = {
        "says": "Opens on the picture, among the swimmers just before swimmer 1's first motor reverses, swimmer 1 kept in the middle, the glucose drawn as a slice across the chamber's middle plane (a floor under the swimmers) and seen through as a volume, and nothing over it. A part's card, the trails, the charts and what each swimmer took (\"What moved\") are each a press away. Invented numbers: an illustration, not a result.",
        "opening": {"run_ids": [RUN_ID], "time_s": opening_step * DT, "camera_preset_id": "among", "centre_on": first.entity, "fields": [{"field_id": "glucose", "drawn": ["volume", "slice"]}]},
        "camera_presets": presets,
    }
    F.write_json(folder / C.PRESENTATION_FILE, {"format": C.PRESENTATION_FORMAT, "schema_version": C.SCHEMA_VERSION, **hints})
    used = list(dict.fromkeys([*run_parameters, *(item["parameter_id"] for entry in physical for item in entry.get("parameters", []))]))
    manifest = {
        "format": C.PACKAGE_FORMAT,
        "schema_version": C.SCHEMA_VERSION,
        "level": "source",
        "experiment": {
            "id": plan["id"],
            "title": f"{count} swimmers drawn as E. coli in a glucose field: a demonstration with invented numbers",
            "question": "What does the viewer's whole picture show of many swimmers whose motors turn, stop and reverse one by one, in a medium whose glucose they take up?",
            "description": f"An illustration for the viewer: {count} rod-shaped swimmers, each with one to five motors, run and tumble in a box of medium and take up its glucose, which spreads slowly and is left hollowed where they have been. A toy of invented rules wrote every number. It is not a run of Cells' engine and not a result, and it stands in for no other run or study.",
            "status": "Demonstration with invented numbers: an illustration for the viewer, not a run of Cells' engine and not a result",
            "judgement": {"judged": False},
        },
        "example": {"says": C.EXAMPLE_SAYS, "made_by": MADE_BY},
        "subjects": [{"id": "subject-0", "label": "Invented swimmers in an invented medium"}],
        "parameters": declared(used),
        "runs": [run],
        "comparisons": [],
        "provenance": {"made_by": MADE_BY, "engine": None, "says": "Written by the viewer's demonstration tool from a toy of invented rules. No engine ran."},
        "visibility": "public",
        "licence": LICENCE,
        "required_capabilities": capabilities,
        "optional_capabilities": [],
        "created_utc": MADE,
        "presentation": {"file": C.PRESENTATION_FILE},
    }
    F.write_json(folder / C.MANIFEST_FILE, manifest)
    return folder, {"swimmers": count, "motors": len(motors), "rows": len(times), "events": len(events), "glucose_at_start_amol": total_at_start, "glucose_left_amol": left[-1], **counts}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder", help="the folder the package is written under, in a folder of its own")
    parser.add_argument("--small", action="store_true", help=f"write {SMALL_ID}: {SMALL['swimmers']} swimmers for {SMALL['seconds']} s, for the test")
    args = parser.parse_args(argv)
    plan = SMALL if args.small else FULL
    out = Path(args.folder)
    target = out / plan["id"]
    if target.exists():
        parser.error(f"{plan['id']} is there already under the folder given: the package is written into a folder of its own")
    began = time.monotonic()
    folder, counts = make(out, plan)
    print(json.dumps({"package": folder.name, **counts, "seconds": round(time.monotonic() - began, 1)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
