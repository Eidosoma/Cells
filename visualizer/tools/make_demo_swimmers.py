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
import operator
import random
import sys
import time
from array import array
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

FULL = {"id": PACKAGE_ID, "swimmers": 32, "seconds": 30, "script_at": 1280}
SMALL = {"id": SMALL_ID, "swimmers": 4, "seconds": 6, "script_at": 64}

# ---------------------------------------------------------------- the worlds: the swimmers' chamber, and the others

# What differs between the packages this tool writes: the box and its grid, how the swimmers turn in it, how a swimmer
# takes from the field, the fields themselves and the words. The swimmers' chamber is the module's own settings above;
# `use(name)` sets the module for another world, before anything is made (one world a make: each maker beside this tool,
# tools/make_demo_patch.py and tools/make_demo_long_box.py, calls `main` with its world's name).
WORLD = "swimmers"
MOTION = "chamber"  # "chamber": tumbles and wander about the upright, the swimmers in a shallow layer; "box": in any way
STENCIL = "column"  # "column": the column of cells through the chamber's depth; "cell": the one cell that holds the middle
FIELD_DTYPE = "float64"  # how the saved fields' values are stored
PRODUCT = None  # a second field, given off where the first is taken: its settings, where a world has one
START = None  # a world's own rule for where swimmer b starts: (b, chance) -> place, or None for anywhere in the box
GLUCOSE_START = None  # a world's own rule for the glucose at the start at a cell's middle: (x, y, z) -> µM, or None
WORDS = {}  # a world's own words (the swimmers' chamber writes its own, below)
RICH_EDGE = START_INSIDE_WITHIN = START_LOW_END = 0.0  # a world's own (WORLDS): the patch's edge, where its starters start, the long box's start
START_INSIDE = 0  # how many swimmers start within the patch (WORLDS)
START_FROM_WALL = None  # nm: where a world sets it, the least distance from a wall a swimmer starts at
AIM = None  # a world's own rule for a swimmer's heading at the start: (b, place) -> heading, or None for chance's
SPREAD_MODES = False  # a world whose glucose spreads too fast for an explicit step keeps it in its modes (Modes, below)
KEEP_RATE = 0.0  # a second: there, the modes that decay faster than this are dropped as they arise
ENDS = None  # µM (low, high): a world whose two x faces are held at those levels, the ramp between them at the start
READ_SPREAD = False  # a swimmer reads the level as spread at the last fold (Modes.spread_at), not less its own last takings
RESPONSE_MOST = 1.0  # the most share of its own rate of episodes the response sets: above 1, a falling level makes it reverse more often


def ball(at, radius, edge, high, low):
    """A level high in a rounded region and low elsewhere: a ball of `radius` about `at` with an edge `edge` wide."""
    return lambda x, y, z: low + high / (1.0 + math.exp((math.dist((x, y, z), at) - radius) / edge))


def step_along(at, width, high, low):
    """A level high towards +x and low towards -x, falling steeply about x = `at` over `width`."""
    return lambda x, y, z: low + high / (1.0 + math.exp(-(x - at) / width))


def starts(aimed, at, distance, outside):
    """Swimmers 0 to `aimed` - 1 start `distance` from `at` (and head for it: `aim`); every other one anywhere in the
    box farther than `outside` from it."""
    def place(b, chance):
        while True:
            there = anywhere(chance)
            if b >= aimed:
                if math.dist(there, at) > outside:
                    return there
                continue
            way = unit(tuple(there[a] - at[a] for a in range(3)))
            there = tuple(at[a] + distance * way[a] for a in range(3))
            if all(SWIM_LOW[a] + START_FROM_WALL <= there[a] <= SWIM_HIGH[a] - START_FROM_WALL for a in range(3)):
                return there
    return place


def cluster(at, radius):
    """Every swimmer starts within `radius` of `at`: together, as a loose group."""
    def place(b, chance):
        while True:
            offset = tuple(chance.uniform(-radius, radius) for _ in range(3))
            if math.sqrt(dot(offset, offset)) <= radius:
                return tuple(at[a] + offset[a] for a in range(3))
    return place


def slab(x_from, x_to, margin):
    """Every swimmer starts between x = `x_from` and `x_to`, anywhere across the box at least `margin` from its walls."""
    def place(b, chance):
        return (chance.uniform(x_from, x_to), *(chance.uniform(SWIM_LOW[a] + margin, SWIM_HIGH[a] - margin) for a in (1, 2)))
    return place


def aim(aimed, at):
    """Swimmers 0 to `aimed` - 1 start heading straight for `at`; the others as chance has it."""
    return lambda b, place: unit(tuple(at[a] - place[a] for a in range(3))) if b < aimed else None


def anywhere(chance):
    """Anywhere in the box at least START_FROM_WALL from every wall, where a world sets it; else past the walls' reach."""
    if START_FROM_WALL:
        margin = [START_FROM_WALL] * 3
    else:
        margin = [min(REACH[a] + 2000.0, (SWIM_HIGH[a] - SWIM_LOW[a]) / 2.0 - START_KEEP) for a in range(3)]
    return tuple(chance.uniform(SWIM_LOW[a] + margin[a], SWIM_HIGH[a] - margin[a]) for a in range(3))


def low_end(at, length):
    """Anywhere across the box, in the `length` of it past x = `at` (the steep part at the start), towards +x."""
    def place(b, chance):
        margin = [START_FROM_WALL] * 3 if START_FROM_WALL else [min(REACH[a] + 2000.0, (SWIM_HIGH[a] - SWIM_LOW[a]) / 2.0 - START_KEEP) for a in range(3)]
        x = chance.uniform(at, at + length)
        return (x, *(chance.uniform(SWIM_LOW[a] + margin[a], SWIM_HIGH[a] - margin[a]) for a in (1, 2)))
    return place


WORLDS = {
    "patch": {
        "PACKAGE_ID": "demo-patch", "SMALL_ID": "demo-patch-small", "MADE_BY": "visualizer/tools/make_demo_patch.py", "MADE": "2026-12-13T00:00:00Z",
        "FULL": {"id": "demo-patch", "swimmers": 12, "seconds": 30, "script_at": 1280}, "SMALL": {"id": "demo-patch-small", "swimmers": 4, "seconds": 6, "script_at": 64},
        "SPACING": (1000.0, 1000.0, 1000.0), "SHAPE": (48, 32, 24), "MOTION": "box", "STENCIL": "block", "START_TILT": 1.0, "START_FROM_WALL": 4000.0,
        "FIELD_EVERY": 32, "SPREAD_EVERY": 16, "FIELD_DTYPE": "float32", "SLOTS": 32,
        "BACKGROUND": 5.0, "RICH_PEAK": 1000.0, "RICH_AT": (6000.0, 2000.0, 0.0), "RICH_WIDTH": 7000.0, "RICH_EDGE": 1500.0,
        "UPTAKE_MOST": 50.0, "UPTAKE_HALF": 300.0, "SPREADING": 0.02, "OFFSET": 50.0,
        "PRODUCT": {"yield": 0.3, "spreading": 0.01, "lifetime_s": 8.0},
        "START_INSIDE": 4, "START_INSIDE_WITHIN": 11000.0,
    },
    "tank": {
        "PACKAGE_ID": "demo-full-tank", "SMALL_ID": "demo-full-tank-small", "MADE_BY": "visualizer/tools/make_demo_full_tank.py", "MADE": "2026-12-13T00:00:00Z",
        "FULL": {"id": "demo-full-tank", "swimmers": 28, "seconds": 30, "script_at": 1280}, "SMALL": {"id": "demo-full-tank-small", "swimmers": 4, "seconds": 6, "script_at": 64},
        "SPACING": (1000.0, 1000.0, 1000.0), "SHAPE": (48, 32, 24), "MOTION": "box", "STENCIL": "block", "START_TILT": 1.0, "START_FROM_WALL": 8000.0,
        "FIELD_EVERY": 32, "SPREAD_EVERY": 16, "FIELD_DTYPE": "float32", "SLOTS": 32,
        "BACKGROUND": 1200.0, "RICH_PEAK": 0.0,
        "UPTAKE_MOST": 20.0, "UPTAKE_HALF": 300.0, "SPREADING": 0.02, "OFFSET": 50.0,
        # The walls turn a swimmer within 3 µm, and hard, so that the swimmers spend their time through the whole depth
        # and the middle, not in a shell under the walls; episodes twice a second, so that they cross the middle often.
        "WALL_REACH": 3000.0, "WALL_TURN": 30.0, "EPISODE_RATE": 2.0,
    },
    "long-box": {
        "PACKAGE_ID": "demo-long-box", "SMALL_ID": "demo-long-box-small", "MADE_BY": "visualizer/tools/make_demo_long_box.py", "MADE": "2026-12-13T00:00:00Z",
        "FULL": {"id": "demo-long-box", "swimmers": 32, "seconds": 30, "script_at": 1280}, "SMALL": {"id": "demo-long-box-small", "swimmers": 4, "seconds": 6, "script_at": 64},
        "SPACING": (1000.0, 1000.0, 1000.0), "SHAPE": (240, 24, 24), "MOTION": "box", "STENCIL": "block", "START_TILT": 1.0, "START_FROM_WALL": 2500.0,
        "FIELD_EVERY": 64, "SPREAD_EVERY": 16, "FIELD_DTYPE": "float32", "SLOTS": 24,
        "BACKGROUND": 5.0, "RICH_PEAK": 1000.0, "RICH_AT": (-100000.0, 0.0, 0.0), "RICH_WIDTH": 4000.0,
        "UPTAKE_MOST": 200.0, "UPTAKE_HALF": 300.0, "SPREADING": 0.02, "OFFSET": 20.0,
        "START_LOW_END": 25000.0,
        # The swimmers keep together where they eat: they turn back from a falling level (RESPONSE_MOST), their memory
        # is short and their heading wanders more, so that few run far ahead into the full part and the eaten part's
        # edge, where the level rises steeply, moves along the box as they use it up.
        "EPISODE_RATE": 2.0, "RESPONSE_MOST": 5.0, "MEMORY": 0.5, "WANDER": 1.0,
    },
    "wide": {
        "PACKAGE_ID": "demo-wide-tank", "SMALL_ID": "demo-wide-tank-small", "MADE_BY": "visualizer/tools/make_demo_wide_tank.py", "MADE": "2026-12-13T00:00:00Z",
        "FULL": {"id": "demo-wide-tank", "swimmers": 32, "seconds": 30, "script_at": 1280}, "SMALL": {"id": "demo-wide-tank-small", "swimmers": 4, "seconds": 6, "script_at": 64},
        # 384 by 96 by 48 µm: at this spreading the loss reaches about 270 µm in 30 s, so the box is long enough for its
        # far end to lose little, and narrow enough to be saved every second within about 60 MB.
        "SPACING": (2000.0, 2000.0, 2000.0), "SHAPE": (192, 48, 24), "MOTION": "box", "STENCIL": "block", "START_TILT": 1.0,
        "FIELD_EVERY": 128, "SPREAD_EVERY": 8, "FIELD_DTYPE": "float32", "SLOTS": 27,
        "BACKGROUND": 1000.0, "RICH_PEAK": 0.0,
        "UPTAKE_MOST": 400.0, "UPTAKE_HALF": 300.0, "SPREADING": 600.0, "OFFSET": 50.0,
        # The glucose spreads as it does in water, far too fast for an explicit step at 2 µm (it would need about a
        # millisecond): it is kept in its modes (Modes), folded and decayed exactly every 1/16 s.
        "SPREAD_MODES": True, "KEEP_RATE": 30.0,
        # The swimmers start together and stay a loose group: short runs, a wandering heading, a weak response.
        "GROUP_AT": (-150000.0, 0.0, 0.0), "GROUP_RADIUS": 16000.0, "EPISODE_RATE": 3.0, "WANDER": 2.0, "GAIN": 1.0,
    },
}
WORLDS["gradient"] = {
    "PACKAGE_ID": "demo-gradient", "SMALL_ID": "demo-gradient-small", "MADE_BY": "visualizer/tools/make_demo_gradient.py", "MADE": "2026-12-13T00:00:00Z",
    "FULL": {"id": "demo-gradient", "swimmers": 32, "seconds": 30, "script_at": 1280}, "SMALL": {"id": "demo-gradient-small", "swimmers": 4, "seconds": 6, "script_at": 64},
    "SPACING": (2000.0, 2000.0, 2000.0), "SHAPE": (96, 32, 32), "MOTION": "box", "STENCIL": "block", "START_TILT": 1.0,
    "FIELD_EVERY": 64, "SPREAD_EVERY": 2, "FIELD_DTYPE": "float32", "SLOTS": 27,
    "BACKGROUND": 0.0, "RICH_PEAK": 1000.0,
    "UPTAKE_MOST": 800.0, "UPTAKE_HALF": 300.0, "SPREADING": 600.0, "OFFSET": 50.0,
    # The glucose spreads as it does in water, kept in the box's own modes about the ramp that its two held faces keep
    # (a sink at nothing at -x, a source at the most at +x), folded every 1/64 s so that what a swimmer takes between
    # two folds is a small share of what its cells hold.
    "SPREAD_MODES": True, "KEEP_RATE": 30.0, "ENDS": (0.0, 1000.0), "READ_SPREAD": True,
    "START_FROM": (-92000.0, 0.0), "START_MARGIN": 4000.0,
    # Runs longer while the level met rises, and cut short while it falls (up to 5 times as many episodes), with a
    # memory of half a second, so that the swimmers climb and stay at the high end as a loose crowd.
    "RESPONSE_MOST": 5.0, "MEMORY": 0.5,
}
GROUP_AT, GROUP_RADIUS = (0.0, 0.0, 0.0), 0.0  # a world's own (WORLDS): where its swimmers start together
START_FROM, START_MARGIN = (0.0, 0.0), 0.0  # a world's own (WORLDS): the stretch along x its swimmers start in, and how far from the other walls
TEXTBOOK = "A textbook figure, not invented"  # the one kind of number in these demonstrations not invented


def use(name):
    """Set the module for a world: its box and grid, its rules and its words (WORLDS), the reaches worked out again."""
    global LOW, SWIM_LOW, SWIM_HIGH, REACH, START, AIM, GLUCOSE_START, WORLD
    settings = WORLDS[name]
    globals().update({key: value for key, value in settings.items() if key.isupper()})
    WORLD = name
    LOW = tuple(-n * h / 2.0 for n, h in zip(SHAPE, SPACING))
    SWIM_LOW, SWIM_HIGH = LOW, tuple(-v for v in LOW)
    REACH = tuple(min(WALL_REACH, 0.6 * (high - low) / 2.0) for low, high in zip(SWIM_LOW, SWIM_HIGH))
    WORDS.update(WORLD_WORDS[name])
    WORDS["response_reads"] = "It reads the toy's own level at its middle, interpolated between the eight cells nearest it, in each step."
    WORDS["walls"] = WORDS["walls"].format(reach=WALL_REACH / 1000.0)
    spreading = ("spreading_um2_s", SPREADING,"far slower than glucose spreads in water")
    if name == "patch":
        GLUCOSE_START = ball(RICH_AT, RICH_WIDTH, RICH_EDGE, RICH_PEAK, BACKGROUND)
        START = starts(START_INSIDE, RICH_AT, START_INSIDE_WITHIN, RICH_WIDTH + 2.0 * RICH_EDGE)
        AIM = aim(START_INSIDE, RICH_AT)
        WORDS["spreading_numbers"] = (spreading, ("product_spreading_um2_s", PRODUCT["spreading"], "slower still, so that the product stays in its wakes"), ("product_lifetime_s", PRODUCT["lifetime_s"], "how long the product lasts in the medium (its level falls by e in that time), so that the recent wakes stand out and the old ones fade"),("background_uM", BACKGROUND, "the level at the start away from the patch"), ("patch_peak_uM", RICH_PEAK, "the level at the start within the patch, more than that"), ("patch_radius_um", RICH_WIDTH / 1000.0, "the patch's radius"), ("patch_edge_um", RICH_EDGE / 1000.0, "how wide the patch's edge is"), ("patch_starters", START_INSIDE, "how many swimmers start outside the patch heading straight for its middle, so that the patch is crossed in the first seconds; the others start anywhere farther than its edge"), ("patch_starters_from_um", START_INSIDE_WITHIN / 1000.0, "how far from the patch's middle those start"), ("start_from_wall_um", START_FROM_WALL / 1000.0, "the least distance from a wall a swimmer starts at"))
    elif name == "wide":
        GLUCOSE_START = lambda x, y, z: BACKGROUND  # noqa: E731  (the same everywhere)
        START = cluster(GROUP_AT, GROUP_RADIUS)
        WORDS["spreading_numbers"] = (("spreading_um2_s", SPREADING, f"{TEXTBOOK}: glucose spreads in water at about 600 µm² a second (6 × 10⁻¹⁰ m²/s), a figure any textbook gives; the toy uses it as it is"), ("keep_rate_per_s", KEEP_RATE, "the fastest a mode of the spreading decays and is kept: one that decays faster is dropped as it arises, since it is gone within 1/30 s"), ("background_uM", BACKGROUND, "the level everywhere at the start"), ("group_at_um", GROUP_AT[0] / 1000.0, "where along the box the middle of the group the swimmers start in stands, across it at its middle"), ("group_radius_um", GROUP_RADIUS / 1000.0, "the radius of the ball the swimmers start in"))
    elif name == "gradient":
        low, high = ENDS
        GLUCOSE_START = lambda x, y, z: low + (high - low) * (x - LOW[0]) / (-2.0 * LOW[0])  # noqa: E731  (the ramp)
        START = slab(START_FROM[0], START_FROM[1], START_MARGIN)
        WORDS["spreading_numbers"] = (("spreading_um2_s", SPREADING, f"{TEXTBOOK}: glucose spreads in water at about 600 µm² a second (6 × 10⁻¹⁰ m²/s), a figure any textbook gives; the toy uses it as it is"), ("keep_rate_per_s", KEEP_RATE, "the fastest a mode of the spreading across the box decays and is kept: one that decays faster is dropped as it arises, since it is gone within 1/30 s; every mode along the box alone is kept"), ("low_face_uM", low, "the level the -x face is held at, a sink: nothing"), ("high_face_uM", high, "the level the +x face is held at, a source: the most"), ("start_from_um", START_FROM[0] / 1000.0, "where along the box the stretch the swimmers start in begins"), ("start_to_um", START_FROM[1] / 1000.0, "where it ends: the swimmers start spread through the low half"))
    elif name == "tank":
        GLUCOSE_START = lambda x, y, z: BACKGROUND  # noqa: E731  (the same everywhere)
        START = None
        WORDS["spreading_numbers"] = (spreading, ("background_uM", BACKGROUND, "the level everywhere at the start"), ("start_from_wall_um", START_FROM_WALL / 1000.0, "the least distance from a wall a swimmer starts at: they start about the middle, and spread through the whole depth in seconds"))
    else:
        GLUCOSE_START = step_along(RICH_AT[0], RICH_WIDTH, RICH_PEAK, BACKGROUND)
        START = low_end(RICH_AT[0], START_LOW_END)
        WORDS["spreading_numbers"] = (spreading, ("background_uM", BACKGROUND, "the level at the start at the low end"), ("high_uM", RICH_PEAK, "the level at the start towards the high end, more than that"), ("step_at_um", RICH_AT[0] / 1000.0, "where along the box the level falls steeply at the start"), ("step_width_um", RICH_WIDTH / 1000.0, "how steeply it falls there"), ("start_length_um", START_LOW_END / 1000.0, "the stretch just past the fall, on the high side, the swimmers start in"))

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
    "product_yield": ("The share of what a swimmer takes that it gives off as the product", "1"),
    "product_spreading_um2_s": ("How fast the product spreads between cells", "um^2/s"),
    "product_lifetime_s": ("How long the product lasts in the medium", "s"),
    "response_most": ("The most the response multiplies the rate of episodes by while the level falls", "1"),
    "patch_peak_uM": ("Glucose at the start within the patch, more than elsewhere", "uM"),
    "patch_radius_um": ("The patch's radius", "um"),
    "patch_edge_um": ("The width of the patch's edge", "um"),
    "patch_starters": ("Swimmers that start heading for the patch's middle", "1"),
    "patch_starters_from_um": ("How far from the patch's middle they start", "um"),
    "start_from_wall_um": ("The least distance from a wall a swimmer starts at", "um"),
    "high_uM": ("Glucose at the start towards the high end, more than at the low end", "uM"),
    "step_at_um": ("Where along the box the level falls steeply at the start", "um"),
    "step_width_um": ("How steeply the level falls there", "um"),
    "start_length_um": ("The stretch past the fall the swimmers start in", "um"),
    "keep_rate_per_s": ("The fastest a mode of the spreading decays and is kept", "1/s"),
    "group_at_um": ("Where along the box the swimmers' group starts", "um"),
    "group_radius_um": ("The radius of the ball the swimmers start in", "um"),
    "low_face_uM": ("The level the -x face is held at", "uM"),
    "high_face_uM": ("The level the +x face is held at", "uM"),
    "start_from_um": ("Where along the box the swimmers' starting stretch begins", "um"),
    "start_to_um": ("Where along the box the swimmers' starting stretch ends", "um"),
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
    if STENCIL == "block":
        # In a box: the eight cells whose middles are nearest the swimmer's middle, each by its share as a level is
        # interpolated between them (the shares of a cell met twice at a wall added).
        along = []
        for axis in range(3):
            t = (place[axis] - LOW[axis]) / SPACING[axis] - 0.5
            low = math.floor(t)
            f = t - low
            along.append([(min(max(low, 0), SHAPE[axis] - 1), 1.0 - f), (min(max(low + 1, 0), SHAPE[axis] - 1), f)])
        shares = {}
        for i, wi in along[0]:
            for j, wj in along[1]:
                for k, wk in along[2]:
                    cell = i + SHAPE[0] * (j + SHAPE[1] * k)
                    shares[cell] = shares.get(cell, 0.0) + wi * wj * wk
        return list(shares.items())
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


class Modes:
    """A field that spreads fast, kept in its grid's own modes of spreading (SPREAD_MODES), for a world whose spreading an
    explicit step could not follow. The grid's law is spreading between neighbouring cells, closed at the walls; its modes
    are the products of a cosine along each axis (k = 0 .. n - 1, orthonormal over the cells), each decaying at its own
    rate D (λx + λy + λz), λ = (4 / h²) sin²(π k / 2n). The field is the sum of the modes kept (those that decay slower
    than KEEP_RATE a second) and what was taken since the last fold, held cell by cell; a fold adds that to the modes and
    lets every mode decay exactly over the time since. Mode (0, 0, 0) is the whole box's glucose, which a fold changes by
    what was taken and nothing else, so the books close to rounding. It reads and writes as the list of levels does.

    With `ends` (low, high), the two faces across x are held at those levels instead (a source at one end, a sink at the
    other). The field is then the straight ramp between them, which the law keeps as it is, and modes about it that are
    naught at the two faces: a sine along x (k = 1 .. n), a cosine along y and z. Every mode (k, 0, 0) is kept, since
    only these hold glucose in all and pass it through the faces; a fold counts what each passes in at the high face and
    out at the low one over its time (`came_in`, `went_out`), from its exact decay, so the books close to rounding."""

    def __init__(self, start, ends=None):
        nx, ny, nz = SHAPE
        self.n = nx * ny * nz
        self.ends = ends
        tables, rates = [], []
        for axis, count in enumerate(SHAPE):
            h = SPACING[axis] / 1000.0
            if ends and axis == 0:  # held at the two faces: sines, naught there
                tables.append([[math.sqrt((1.0 if k == count else 2.0) / count) * math.sin(math.pi * k * (i + 0.5) / count) for i in range(count)] for k in range(1, count + 1)])
                rates.append([SPREADING * 4.0 / (h * h) * math.sin(math.pi * k / (2.0 * count)) ** 2 for k in range(1, count + 1)])
                continue
            tables.append([[(1.0 if k == 0 else math.sqrt(2.0)) / math.sqrt(count) * math.cos(math.pi * k * (i + 0.5) / count) for i in range(count)] for k in range(count)])
            rates.append([SPREADING * 4.0 / (h * h) * math.sin(math.pi * k / (2.0 * count)) ** 2 for k in range(count)])
        self.modes = [(k, l, m) for k in range(nx) for l in range(ny) for m in range(nz) if rates[0][k] + rates[1][l] + rates[2][m] <= KEEP_RATE or (ends and l == 0 and m == 0)]
        self.rate = [rates[0][k] + rates[1][l] + rates[2][m] for k, l, m in self.modes]
        self.fx, self.fy, self.fz = tables
        self.a = [0.0] * len(self.modes)
        if ends:
            hx, hy, hz = (s / 1000.0 for s in SPACING)
            low, high = ends
            self.base = [low + (high - low) * (i + 0.5) / nx for i in range(nx)]  # the ramp, at each cell's middle
            self.base_sum = math.fsum(self.base) * ny * nz
            self.came_in = self.went_out = 0.0  # amol through the high face and the low one, since the start
            area = ny * hy * nz * hz
            self.ramp_flow = SPREADING * (high - low) / (nx * hx) * area * AMOL_PER_UM3_UM  # amol a second, in at the high face and out at the low
            # Mode (k, 0, 0): its level in the cells next to a face is a φx(face cell) / sqrt(ny nz) and naught at the
            # face, half a cell away; what passes in through that face, a second, for each unit of a.
            reach = SPREADING * (2.0 / hx) * hy * hz * math.sqrt(ny * nz) * AMOL_PER_UM3_UM
            self.through = [(idx, -reach * self.fx[k][0], -reach * self.fx[k][nx - 1], math.fsum(self.fx[k]) * math.sqrt(ny * nz)) for idx, (k, l, m) in enumerate(self.modes) if l == 0 and m == 0]
        else:
            self.base = None
            self.a[0] = start * math.sqrt(self.n)  # the same level everywhere: mode (0, 0, 0) alone
        self.fresh, self.cache = {}, {}

    def weights(self, cell):
        nx, ny, _ = SHAPE
        i, j, k = cell % nx, (cell // nx) % ny, cell // (nx * ny)
        fx, fy, fz = self.fx, self.fy, self.fz
        return [fx[a][i] * fy[b][j] * fz[c][k] for a, b, c in self.modes]

    def __getitem__(self, cell):
        smooth = self.cache.get(cell)
        if smooth is None:
            smooth = self.cache[cell] = sum(map(operator.mul, self.a, self.weights(cell))) + (self.base[cell % SHAPE[0]] if self.base else 0.0)
        return smooth - self.fresh.get(cell, 0.0)

    def __setitem__(self, cell, value):
        self.fresh[cell] = self.fresh.get(cell, 0.0) + (self[cell] - value)

    def spread_at(self, cell):
        """A cell's level as spread at the last fold, before what was taken since: what a swimmer meets where the
        glucose spreads within milliseconds, which its own last takings, held cell by cell till the fold, would hide."""
        return self[cell] + self.fresh.get(cell, 0.0)

    def fold(self, seconds):
        """Add what was taken since the last fold to the modes, then let each decay over `seconds`."""
        a = self.a
        for cell, taken in self.fresh.items():
            a = [x - taken * w for x, w in zip(a, self.weights(cell))]
        if self.ends:
            # What passes the faces over the fold's time: the ramp's steady flow, and each mode (k, 0, 0)'s, from its
            # level decaying exactly (the integral of a e^(-r t) over the time).
            came, went = [self.ramp_flow * seconds], [self.ramp_flow * seconds]
            for idx, at_low, at_high, _ in self.through:
                r = self.rate[idx]
                spent = a[idx] * (-math.expm1(-r * seconds) / r)
                came.append(at_high * spent)
                went.append(-at_low * spent)
            self.came_in += math.fsum(came)
            self.went_out += math.fsum(went)
        self.a = [x * math.exp(-r * seconds) for x, r in zip(a, self.rate)]
        self.fresh, self.cache = {}, {}
        return self

    def total(self):
        """The sum of the levels over every cell: mode (0, 0, 0)'s share (or, with held ends, the ramp's and each mode
        (k, 0, 0)'s), less what is taken and not yet folded."""
        if self.ends:
            return self.base_sum + math.fsum(self.a[idx] * held for idx, _, _, held in self.through) - math.fsum(self.fresh.values())
        return self.a[0] * math.sqrt(self.n) - math.fsum(self.fresh.values())

    def dense(self):
        """Every cell's level, x fastest, worked out by the modes axis by axis."""
        nx, ny, nz = SHAPE
        by_kl = {}
        for (k, l, m), c in zip(self.modes, self.a):
            row = by_kl.setdefault((k, l), [0.0] * nz)
            fz = self.fz[m]
            for z in range(nz):
                row[z] += c * fz[z]
        by_k = {}
        for (k, l), row in by_kl.items():
            out = by_k.setdefault(k, [0.0] * (ny * nz))
            fy = self.fy[l]
            for y in range(ny):
                f, base = fy[y], y * nz
                for z in range(nz):
                    out[base + z] += f * row[z]
        ks = sorted(by_k)
        across = [[self.fx[k][i] for k in ks] for i in range(nx)]
        level = [0.0] * self.n
        for z in range(nz):
            for y in range(ny):
                coeffs = [by_k[k][y * nz + z] for k in ks]
                base = nx * (y + ny * z)
                for i in range(nx):
                    level[base + i] = sum(map(operator.mul, coeffs, across[i]))
        if self.base:
            level = [v + self.base[c % nx] for c, v in enumerate(level)]
        for cell, taken in self.fresh.items():
            level[cell] -= taken
        return level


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
        self.place = START(b, chance) if START else anywhere(chance)
        z = chance.uniform(-START_TILT, START_TILT)
        phi = chance.uniform(0.0, 2.0 * math.pi)
        heading = (math.sqrt(1.0 - z * z) * math.cos(phi), math.sqrt(1.0 - z * z) * math.sin(phi), z)
        if AIM and AIM(b, self.place):
            heading = AIM(b, self.place)
        self.turn =normalised(qmul(from_to((1.0, 0.0, 0.0), heading), about((1.0, 0.0, 0.0), chance.uniform(0.0, 2.0 * math.pi))), None)
        self.pending = []  # (step, motor, steps, state): reversals or pauses still to begin
        self.tumbling, self.row_state, self.counts = False, 0, (count, 0, count)
        self.tumble_way, self.tumble_factor, self.tumble_axis = 1.0, 1.0, (0.0, 1.0, 0.0)
        self.memory, self.signal = None, 0.0
        self.stock, self.given = 0.0, 0.0
        self.taken = {}  # cell -> amount, since the uptake's row before, in the order first met
        self.gave = {}  # the same of the product given off, where the world has one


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
                if GLUCOSE_START:
                    level.append(GLUCOSE_START(LOW[0] + (i + 0.5) * SPACING[0], LOW[1] + (j + 0.5) * SPACING[1], LOW[2] + (k + 0.5) * SPACING[2]))
                    continue
                middle = (LOW[0] + (i + 0.5) * SPACING[0], LOW[1] + (j + 0.5) * SPACING[1])
                r2 = sum((middle[a] - RICH_AT[a]) ** 2 for a in range(2))  # the same through the chamber's depth
                level.append(BACKGROUND + RICH_PEAK * math.exp(-r2 / (2.0 * RICH_WIDTH * RICH_WIDTH)))
    spread_k = tuple(SPREADING * (SPREAD_EVERY * DT) / (h / 1000.0) ** 2 for h in SPACING)
    total_at_start = math.fsum(level) * per_cell
    if SPREAD_MODES:  # spreading too fast for an explicit step: the field kept in its modes, from the same level everywhere
        if ENDS:  # the two x faces held, the ramp between them at the start
            level = Modes(0.0, ends=ENDS)
        elif max(level) != min(level):
            raise ValueError("a field kept in its modes starts at the same level everywhere")
        else:
            level = Modes(level[0])
    # The product, where the world has one: nothing at the start, given off where the glucose is taken.
    product = [0.0] * len(level) if PRODUCT else None
    product_k = tuple(PRODUCT["spreading"] * (SPREAD_EVERY * DT) / (h / 1000.0) ** 2 for h in SPACING) if PRODUCT else None
    # It breaks down in the medium, each cell's by the same share at each spreading step, so that only the recent wakes
    # stand out; what has broken down is counted, so that what was given off is what is in the medium and what broke down.
    keep = math.exp(-SPREAD_EVERY * DT / PRODUCT["lifetime_s"]) if PRODUCT else None
    broken, broken_rows = [0.0], []

    motors = [m for s in swimmers for m in s.motors]
    positions, orientations = [], []
    phases = {m.entity: [] for m in motors}
    motor_states, swimmer_states, tumbling_rows = [], [], []
    uptake_cells, uptake_amounts, uptake_valid, stocks, left = [], [], [], [], []
    release_cells, release_amounts, givens, made = [], [], [], []
    came_in, went_out = [], []  # with held ends: amol in through the high face and out through the low, since the start
    field_rows, product_rows, events = [], [], []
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
            if PRODUCT:
                pairs = list(s.gave.items())
                for slot in range(SLOTS):
                    cell, amount = pairs[slot] if slot < len(pairs) else (0, 0.0)
                    release_cells.append(cell)
                    release_amounts.append(amount)
                s.gave = {}
                givens.append(s.given)
        left.append((level.total() if SPREAD_MODES else math.fsum(level)) * per_cell)
        if ENDS:
            came_in.append(level.came_in)
            went_out.append(level.went_out)
        if PRODUCT:
            made.append(math.fsum(product) * per_cell)
            broken_rows.append(broken[0])

    save_bodies()
    save_uptake(True)
    field_rows.append(level.dense() if SPREAD_MODES else list(level))
    if PRODUCT:
        product_rows.append(list(product))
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
                rate = EPISODE_RATE * min(RESPONSE_MOST, max(FLOOR, 1.0 - GAIN * s.signal))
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
                s.tumble_axis = (0.0, math.cos(around), math.sin(around))  # in a box: an axis across its length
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
            if cw and MOTION == "box":
                # In a box a tumble turns the swimmer about an axis across its length, chosen as the tumble begins.
                turn = qmul(turn, about(s.tumble_axis, 2.0 * math.pi * TUMBLE_TURN * s.tumble_factor * cw / total * DT))
            elif cw:
                # In the shallow chamber a tumble turns the swimmer about the chamber's upright (the world's z), one way or the
                # other: its heading's rise is kept, and it turns along the chamber.
                turn = qmul(about((0.0, 0.0, 1.0), s.tumble_way * 2.0 * math.pi * TUMBLE_TURN * s.tumble_factor * cw / total * DT), turn)
            elif speed > 0.0 and MOTION == "box":
                # In a box the heading wanders any way: a small turn about an axis across its length.
                around = chance.uniform(0.0, 2.0 * math.pi)
                turn = qmul(turn, about((0.0, math.cos(around), math.sin(around)), WANDER * math.sqrt(DT) * chance.normal()))
            elif speed > 0.0:
                # The heading wanders along the chamber: a small turn about its upright.
                turn = qmul(about((0.0, 0.0, 1.0), WANDER * math.sqrt(DT) * chance.normal()), turn)
            if speed > 0.0 and MOTION == "box":
                # In a box every wall within reach that the swimmer does not head away from by 10° turns it towards the way
                # out of them all (a corner's walls together), the harder the nearer the wall.
                heading = rotate(turn, (1.0, 0.0, 0.0))
                push, most = [0.0, 0.0, 0.0], 0.0
                for a in range(3):
                    for side in (-1.0, 1.0):
                        gap = SWIM_HIGH[a] - s.place[a] if side > 0 else s.place[a] - SWIM_LOW[a]
                        if gap < REACH[a] and side * heading[a] > -WALL_LEAVE:
                            weight = (REACH[a] / max(gap, 1.0)) ** 2
                            push[a] -= side * weight
                            most = max(most, weight)
                if most > 0.0:
                    axis = cross(heading, unit(push))
                    if math.sqrt(dot(axis, axis)) < 1e-9:
                        axis = rotate(turn, (0.0, 1.0, 0.0))
                    turn = qmul(about(unit(axis), min(WALL_TURN_MOST, 2.0 * math.pi * WALL_TURN * DT * most)), turn)
                    walls_turned += 1
            elif speed > 0.0:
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
            here = sum((level.spread_at(cell) if READ_SPREAD else level[cell]) * share for cell, share in block)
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
                if PRODUCT:  # given off into the same cell, a share of what is taken
                    given = PRODUCT["yield"] * taken
                    product[cell] += given / per_cell
                    s.given += given
                    s.gave[cell] = s.gave.get(cell, 0.0) + given
        if (n + 1) % SPREAD_EVERY == 0:
            level = level.fold(SPREAD_EVERY * DT) if SPREAD_MODES else spread(level, spread_k)
            if PRODUCT:
                product = spread(product, product_k)
                before = math.fsum(product)
                product = [v * keep for v in product]
                broken[0] += (before - math.fsum(product)) * per_cell
        save_bodies()
        if (n + 1) % UPTAKE_EVERY == 0:
            save_uptake(False)
        if (n + 1) % FIELD_EVERY == 0:
            field_rows.append(level.dense() if SPREAD_MODES else list(level))
            if PRODUCT:
                product_rows.append(list(product))
    if closest < CLOSEST:
        raise ValueError(f"a swimmer's middle came within {closest} nm of a wall (swimmer, step, axis, state: {nearest})")
    # The last row says the step it ends.
    swimmer_states.extend(swimmer_states[-count:])
    motor_states.extend(motor_states[-len(motors):])
    tumbling_rows.append(tumbling_rows[-1])
    second = {"cells": release_cells, "amounts": release_amounts, "givens": givens, "made": made, "broken": broken_rows, "rows": product_rows} if PRODUCT else None
    ends = {"in": came_in, "out": went_out} if ENDS else None
    return write(folder, plan, swimmers, motors, positions, orientations, phases, motor_states, swimmer_states, tumbling_rows, uptake_cells, uptake_amounts, uptake_valid, stocks, left, field_rows, events, total_at_start, {"walls_turned": walls_turned, "closest_nm": closest}, second, ends)


# ---------------------------------------------------------------- the package


def say(key, text):
    """A world's own words for `key`, else the swimmers' chamber's (`text`)."""
    return WORDS.get(key, text)


def write(folder, plan, swimmers, motors, positions, orientations, phases, motor_states, swimmer_states, tumbling_rows, uptake_cells, uptake_amounts, uptake_valid, stocks, left, field_rows, events, total_at_start, counts, second=None, ends=None):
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
    # A field's values as they are stored (in 32 bits where the world says so): the level each swimmer met is read from them.
    stored = (lambda rows: [v for row in rows for v in row]) if FIELD_DTYPE == "float64" else (lambda rows: list(array("f", [v for row in rows for v in row])))
    flat_field = stored(field_rows)
    arrays.add("glucose-values", FIELD_DTYPE, ["sample", *C.GRID_AXES], [len(field_times), nz, ny, nx], flat_field, times=field_times)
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
    if ends:  # what came in through the high face and went out through the low, since the start
        arrays.add("glucose-in-values", "float64", ["sample", "entity"], [len(uptake_times), 1], ends["in"], times=uptake_times)
        arrays.add("glucose-out-values", "float64", ["sample", "entity"], [len(uptake_times), 1], ends["out"], times=uptake_times)
    product_field = None
    if second:
        # The second field, the product given off where the glucose is taken: its values, what each swimmer gave and where,
        # what each has given in all, the product in the whole box, and the level of it each swimmer met.
        flat_product = stored(second["rows"])
        arrays.add("product-values", FIELD_DTYPE, ["sample", *C.GRID_AXES], [len(field_times), nz, ny, nx], flat_product, times=field_times)
        arrays.add("release-cell", "uint32", ["sample", "entity", "slot"], [len(uptake_times), count, SLOTS], second["cells"], times=uptake_times)
        arrays.add("release-amount", "float64", ["sample", "entity", "slot"], [len(uptake_times), count, SLOTS], second["amounts"], times=uptake_times)
        arrays.add("release-valid", "uint8", ["sample", "entity"], [len(uptake_times), count], uptake_valid, times=uptake_times)
        arrays.add("given-values", "float64", ["sample", "entity"], [len(uptake_times), count], second["givens"], times=uptake_times)
        arrays.add("product-made-values", "float64", ["sample", "entity"], [len(uptake_times), 1], second["made"], times=uptake_times)
        arrays.add("product-broken-values", "float64", ["sample", "entity"], [len(uptake_times), 1], second["broken"], times=uptake_times)
        product_field = {"field_id": "product", "label": "Product", "entity_id": "medium", "frame_id": "world", "quantity": {"meaning": "The level of the product the swimmers give off where they take up glucose, the mean over each cell (invented numbers)", "unit": "uM", "role": "state"}, "epochs": [{"epoch_id": "p0", "start_s": 0.0, "end_s": None, "grid": grid}]}
        product_met = []
        for row, t in enumerate(uptake_times):
            n = row * UPTAKE_EVERY
            for b in range(count):
                place = positions[3 * (n * count + b) : 3 * (n * count + b) + 3]
                product_met.append(F.grid_met(product_field, grid, flat_product, None, None, field_times, policy, place, t))
        arrays.add("product-met-values", "float64", ["sample", "entity"], [len(uptake_times), count], product_met, times=uptake_times)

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
    if ends:
        tracks += [
            {"track_id": "glucose-in", "kind": "quantity", "label": "Glucose in through the high end", "entity_ids": ["medium"], "stream_id": "uptake", "quantity": {"meaning": "The glucose that has come into the box through its +x face, held at its most, since the start (invented)", "unit": "amol", "role": "state"}, "segments": [{"segment_id": "s0", "arrays": {"value": "glucose-in-values"}, "interpolation": {"value": "linear", "max_gap_s": UPTAKE_EVERY * DT, "basis": smooth}}], "origin": TOY},
            {"track_id": "glucose-out", "kind": "quantity", "label": "Glucose out through the low end", "entity_ids": ["medium"], "stream_id": "uptake", "quantity": {"meaning": "The glucose that has gone out of the box through its -x face, held at nothing, since the start (invented)", "unit": "amol", "role": "state"}, "segments": [{"segment_id": "s0", "arrays": {"value": "glucose-out-values"}, "interpolation": {"value": "linear", "max_gap_s": UPTAKE_EVERY * DT, "basis": smooth}}], "origin": TOY},
        ]
    if second:
        tracks += [
            {"track_id": "product-samples", "kind": "field", "label": "Product, saved", "field_id": "product", "entity_ids": ["medium"], "stream_id": "medium", "segments": [{"segment_id": "s0", "topology_epoch": "p0", "arrays": {"value": "product-values"}, "interpolation": policy}], "origin": TOY},
            {"track_id": "product-met", "kind": "quantity", "label": "The product each swimmer met", "entity_ids": names, "stream_id": "uptake", "quantity": {"meaning": "The level of the product at the swimmer's middle, the saved field's own value there (invented)", "unit": "uM", "role": "state", "sampled_from": {"field_id": "product"}}, "segments": [{"segment_id": "s0", "arrays": {"value": "product-met-values"}, "interpolation": {"value": "linear", "max_gap_s": UPTAKE_EVERY * DT, "basis": smooth}}], "origin": TOY},
            {"track_id": "given", "kind": "quantity", "label": "Product each swimmer has given off", "entity_ids": names, "stream_id": "uptake", "quantity": {"meaning": "The product each swimmer has given off into the medium since the start (invented)", "unit": "amol", "role": "state"}, "segments": [{"segment_id": "s0", "arrays": {"value": "given-values"}, "interpolation": {"value": "linear", "max_gap_s": UPTAKE_EVERY * DT, "basis": smooth}}], "origin": TOY},
            {"track_id": "product-made", "kind": "quantity", "label": "Product in the medium", "entity_ids": ["medium"], "stream_id": "uptake", "quantity": {"meaning": "The product in the whole medium: each cell's level times its volume, added (invented)", "unit": "amol", "role": "state"}, "segments": [{"segment_id": "s0", "arrays": {"value": "product-made-values"}, "interpolation": {"value": "linear", "max_gap_s": UPTAKE_EVERY * DT, "basis": smooth}}], "origin": TOY},
            {"track_id": "product-broken", "kind": "quantity", "label": "Product broken down", "entity_ids": ["medium"], "stream_id": "uptake", "quantity": {"meaning": "The product that has broken down in the medium since the start (invented)", "unit": "amol", "role": "state"}, "segments": [{"segment_id": "s0", "arrays": {"value": "product-broken-values"}, "interpolation": {"value": "linear", "max_gap_s": UPTAKE_EVERY * DT, "basis": smooth}}], "origin": TOY},
            {"track_id": "release", "kind": "exchange", "label": "Product each swimmer gave off into the medium", "field_id": "product", "entity_ids": names, "stream_id": "uptake", "amount": {"meaning": "The product a swimmer gave off into a cell since the row before (invented)", "unit": "amol", "positive": "to_field"}, "segments": [{"segment_id": "s0", "topology_epoch": "p0", "arrays": {"cell": "release-cell", "amount": "release-amount", "validity": "release-valid"}, "interpolation": {"cell": "sample_only", "amount": "sample_only"}}], "origin": TOY},
        ]

    # The physical approximations: each the toy's, invented, in the namespace example, with its numbers as it ran.
    def numbers(*pairs):
        return [{"parameter_id": name, "value": value, "source": why if why.startswith(TEXTBOOK) else f"Invented: {why}"} for name, value, why in pairs]

    script_motors = [m.entity for m in swimmers[0].motors]
    schedule_s = plan["script_at"] * DT
    physical = [
        {"id": "motion", "label": "How each swimmer moves", "applies_to": {"entities": names, "tracks": ["swimmer-pose", "swimmer-state", "tumbling"]},
         "says": say("motion", "Invented: one rule moves every swimmer, from its motors' states in each toy step alone. While every motor turns counter-clockwise (the swimming sense, seen from the far end of its thread), it runs along its own long axis at its own speed, its heading wandering a little along the chamber; while any motor turns clockwise, it tumbles: it turns about the chamber's upright, one way or the other as the tumble begins, faster the more of its motors are reversed, and does not advance; while none is reversed and some stand still, it runs slower, by the share turning; while all stand still, it does not move. It rolls about its long axis against its motors' net turning."),
         "resolved": ["Each swimmer's place and turn", "Whether it runs, tumbles, runs slowed or stands"], "eliminated": ["The flow of the water about a swimmer and its threads", "Its thermal motion", "Swimmers meeting one another"],
         "pieces": [{"id": "example.law.runAndTumble@1", "role": "law"}],
         "parameters": numbers(("run_speed_least_um_s", RUN_SPEED[0] / 1000.0, "the least of the swimmers' speeds, each drawn between the two"), ("run_speed_most_um_s", RUN_SPEED[1] / 1000.0, "the most of them"), ("tumble_turn_turns_s", TUMBLE_TURN, "how fast a tumble turns with every motor reversed"), ("tumble_spread_least", TUMBLE_SPREAD[0], "each tumble's own factor, drawn between the two"), ("tumble_spread_most", TUMBLE_SPREAD[1], "the same"), ("roll_turns_s", ROLL, "how fast a swimmer rolls"), ("wander_rad_sqrt_s", WANDER, "how much the heading wanders")),
         "reads": {"tracks": ["motor-state"]}, "sets": {"tracks": ["swimmer-pose", "swimmer-state", "tumbling"], "event_kinds": ["example.tumble_began"]}},
        {"id": "walls", "label": "Near a wall", "applies_to": {"entities": names, "tracks": ["swimmer-pose"]},
         "says": say("walls", "Invented: the swimmers swim in the chamber's upper half, between its middle plane and the lid, and stay there: within 5 µm of a side wall (1.5 µm of the lid or of the middle plane), a swimmer that moves and does not head away from the wall by at least 10° is turned away from it, the harder the nearer it is (as the square of the reach over its gap). The chamber has no periodic wrap."),
         "resolved": ["A swimmer's turn near a wall"], "eliminated": ["What a real wall does to a swimmer"],
         "pieces": [{"id": "example.law.turnFromWalls@1", "role": "law"}],
         "parameters": numbers(("wall_reach_um", WALL_REACH / 1000.0, say("walls_reach", "how near a wall along the chamber the turn begins; 1.5 µm from the lid and from the middle plane")), ("wall_turn_turns_s", WALL_TURN, "how fast it turns away at the edge of the reach, the square of the reach over its gap times that nearer"), ("wall_turn_most_rad", WALL_TURN_MOST, "the most it turns away in one step")),
         "sets": {"tracks": ["swimmer-pose"]}},
        {"id": "motors", "label": "The motors", "applies_to": {"entities": every_motor, "tracks": [*phase_ids, "motor-state"]},
         "says": "Invented: each motor turns at its own rate, counter-clockwise or clockwise, or stands still. While none of a swimmer's motors is reversed, an episode of reversal begins now and then: it reverses one motor, or two to all of those turning, the first at once and the others within 0.05 s, each for a spell of its own, mostly longer than 0.12 s and now and then shorter. A motor turning counter-clockwise also stops now and then, and starts again. A stopped motor's angle is the same number row after row.",
         "resolved": ["Each motor's angle", "Which way each motor turns"], "eliminated": ["What drives a motor and what switches it"],
         "pieces": [{"id": "example.kind.flagellarMotor@1", "role": "kind"}, {"id": "example.law.motorSwitching@1", "role": "law"}],
         "parameters": numbers(("motor_rate_least_turns_s", MOTOR_RATE[0], "the least of the motors' rates, each drawn between the two"), ("motor_rate_most_turns_s", MOTOR_RATE[1], "the most of them"), ("motor_tilt_deg", 50.0, "how far each motor's axis leans back from the rod"), ("episode_rate_s", EPISODE_RATE, "how often an episode of reversal begins"), ("one_motor_share", ONE_SHARE, "how often an episode reverses one motor"), ("stagger_s", STAGGER, "how far apart the motors of an episode reverse"), ("short_spell_share", SHORT_SHARE, "how often a spell is short"), ("short_spell_least_s", SHORT[0], "the shortest short spell"), ("short_spell_most_s", SHORT[1], "the longest short spell"), ("long_spell_least_s", LONG_LEAST, "the shortest long spell"), ("long_spell_mean_more_s", LONG_MEAN_MORE, "a long spell's mean beyond its shortest"), ("long_spell_most_s", LONG_MOST, "the longest spell"), ("pause_rate_s", STOP_RATE, "how often a turning motor stops"), ("pause_least_s", STOP[0], "the shortest pause"), ("pause_most_s", STOP[1], "the longest pause"), ("seed", SEED, "the seed of the toy's chance")),
         "sets": {"tracks": [*phase_ids, "motor-state"], "event_kinds": ["example.motor_stopped", "example.motor_started"]}},
        {"id": "response", "label": "The response to the level met", "applies_to": {"entities": names},
         "says": "Invented: a swimmer begins episodes of reversal less often while the level of glucose it meets is rising, against its memory of what it met over about the last " + ("second" if MEMORY == 1.0 else f"{MEMORY:g} s") + "; " + (f"while it is falling, more often, at most {RESPONSE_MOST:g} times its own rate. " if RESPONSE_MOST > 1.0 else "a falling level does not make it reverse more often. ") + say("response_reads","It reads the toy's own level of the column of cells that holds its middle, in each step."),
         "resolved": ["How often each swimmer's motors reverse"], "eliminated": ["The chain of reactions a response stands for"],
         "pieces": [{"id": "example.law.levelResponse@1", "role": "law"}],
         "parameters": numbers(("memory_s", MEMORY, "the memory"), ("gain", GAIN, "the gain"), ("floor", FLOOR, "the least share of the rate it leaves"), ("offset_uM", OFFSET, "the level added to the remembered one in the ratio"), *((("response_most", RESPONSE_MOST, "the most it multiplies the rate by while the level falls"),) if RESPONSE_MOST > 1.0 else ())),
         "reads": {"fields": ["glucose"]}, "sets": {"tracks": ["motor-state"]}},
        {"id": "schedule", "label": "Swimmer 1's written schedule", "applies_to": {"entities": script_motors, "tracks": [f"{m}-phase" for m in script_motors]},
         "says": f"Invented: for {SCRIPT_STEPS * DT:g} s from {schedule_s:g} s, swimmer 1's motors follow a schedule written by hand, so that the picture shows one motor reversed, two, all four staggered, one stopped and started again, and a reversal shorter than a change of form takes. For {QUIET * DT:g} s before it no episode or pause of swimmer 1's own begins, so that each one under way has ended when it starts; before that and after it, the same rules as every other swimmer's.",
         "resolved": ["When swimmer 1's motors reverse and stop in that window"],
         "pieces": [{"id": "example.law.writtenSchedule@1", "role": "law"}],
         "parameters": numbers(("schedule_start_s", schedule_s, "when the schedule starts"), ("schedule_s", SCRIPT_STEPS * DT, "how long it lasts"), ("schedule_quiet_s", QUIET * DT, "how long before it swimmer 1 begins no episode or pause of its own")),
         "sets": {"tracks": ["motor-state"]}},
        {"id": "uptake", "label": "What the swimmers take up", "applies_to": {"tracks": ["uptake", "stock", "glucose-samples", "glucose-left", *(["release", "given", "product-samples", "product-made"] if second else [])]},
         "says": say("uptake", "Invented and exaggerated: in each toy step each swimmer takes glucose from the column of cells, 1 µm by 1 µm across the chamber's depth, that holds its middle, split evenly through it, at a rate that saturates with the level there, never more than a cell holds; what it takes is what the cells lose, and it holds it, so that each pass leaves a paler track behind it. The level is the same through the chamber's depth (it evens out across 10 µm far faster than along it). Nothing enters or leaves the medium."),
         "resolved": ["What each swimmer takes", "The level of each cell"], "eliminated": ["What a swimmer does with what it takes"],
         "pieces": [{"id": "example.operator.glucoseUptake@1", "role": "operator"}],
         "parameters": numbers(("uptake_most_amol_s", UPTAKE_MOST, "the most a swimmer takes a second, far more than would let a hollow go unseen"), ("uptake_half_uM", UPTAKE_HALF, "the level at which it takes half that"), ("cell_um", SPACING[0] / 1000.0, say("cell", "the grid's cell along the chamber, 5 µm through its depth")), *((("product_yield", PRODUCT["yield"], "the share of what a swimmer takes that it gives off as the product, into the same cell"),) if second else ())),
         "reads": {"fields": ["glucose"]}, "sets": {"tracks": ["uptake", "stock", "glucose-samples", "glucose-left", *(["release", "given", "product-samples", "product-made"] if second else [])]}},
        {"id": "spreading", "label": say("spreading_label", "How the glucose spreads"), "applies_to": {"tracks": ["glucose-samples", "glucose-left", *(["product-samples", "product-made", "product-broken"] if second else []), *(["glucose-in", "glucose-out"] if ends else [])]},
         "says": say("spreading", "Invented: every 1/16 s, each pair of neighbouring cells exchanges a share of the difference of their levels, and nothing passes the walls. It is far slower than glucose spreads in water: at that rate a box this size would even out in seconds and no hollow would show."),
         "resolved": ["The level of each cell"], "eliminated": ["The flow of the water"],
         "pieces": [{"id": say("spreading_piece", "example.operator.slowSpreading@1"), "role": "operator"}],
         "parameters": numbers(*WORDS.get("spreading_numbers", (("spreading_um2_s", SPREADING, "far slower than glucose spreads in water"), ("background_uM", BACKGROUND, "the level at the start"), ("rich_peak_uM", RICH_PEAK, "the rich region's level more than that, at its middle"), ("rich_width_um", RICH_WIDTH / 1000.0, "how far the rich region reaches")))),
         "reads": {"fields": ["glucose", *(["product"] if second else [])]}, "sets": {"tracks": ["glucose-samples", "glucose-left", *(["product-samples", "product-made", "product-broken"] if second else []), *(["glucose-in", "glucose-out"] if ends else [])]}},
    ]
    run_wide = {"id": "invented", "applies_to": "run", "says": say("run_wide", "Invented numbers: a toy of invented rules, stepped forward by the viewer's demonstration tool, wrote every number of this run. It is an illustration for the viewer: not a run of Cells' engine, not a model of anything measured, and not a result.")}
    field_every = f"1/{STEPS_PER_S // FIELD_EVERY} s" if STEPS_PER_S % FIELD_EVERY == 0 else f"{FIELD_EVERY * DT:g} s"
    saved = {"id": "saved", "applies_to": "run", "says": say("saved", f"The swimmers and their motors are saved at every toy step (1/{STEPS_PER_S} s); the uptake, what each swimmer holds, the level each met and the glucose left every 1/{STEPS_PER_S // UPTAKE_EVERY} s; the glucose field every {field_every}.") + say("stored", ""), "sampling": "Every toy step for the swimmers and motors; coarser for the medium"}
    one = {"id": "events-of-one", "applies_to": {"entities": [swimmers[0].entity, *script_motors]}, "says": say("events", "Only swimmer 1's events are saved (it beginning to tumble, its motors stopping and starting again); every swimmer's state and every motor's are in their tracks, and about a thousand events of all 32 would hide one another on the timeline."), "selection": "The events of swimmer 1 and its motors alone"}
    detail = {"physical_approximation": [run_wide, *physical], "recording_reduction": [saved, one], "rendering_representation": []}
    capabilities = ["raw_binary@1", "rigid_pose@1", "phase_attachment@1", "entity_quantity@1", "events@1", C.FIELD_GRID_CAPABILITY, C.FIELD_EXCHANGE_CAPABILITY, C.BODY_MODEL_CAPABILITY]
    view = F.view_of(
        RUN_ID, 0.0, end, capabilities=capabilities, detail=detail, frames=frames, entities=entities, shapes=shapes, relationships=relationships, fields=[field, *([product_field] if product_field else [])],
        streams=[
            {"stream_id": "bodies", "label": f"The swimmers and their motors, every 1/{STEPS_PER_S} s", "segments": [{"segment_id": "s0", "support": whole, "time": "bodies-time"}]},
            {"stream_id": "uptake", "label": f"The uptake, every 1/{STEPS_PER_S // UPTAKE_EVERY} s", "segments": [{"segment_id": "s0", "support": whole, "time": "uptake-time"}]},
            {"stream_id": "medium", "label": f"{say('medium_stream', 'The glucose field')}, every {field_every}", "segments": [{"segment_id": "s0", "support": whole, "time": "medium-time"}]},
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
    run = F.run_entry(RUN_ID, RUN_ID, say("run_label", "{count} swimmers in a glucose field, invented").format(count=count), run_parameters)
    if WORLD != "swimmers":
        return finish(folder, plan, count, swimmers, motors, positions, times, events, left, total_at_start, counts, second, run, run_parameters, physical, capabilities)
    # How it opens: paused at the run's start, among the swimmers, swimmer 1 in the middle.
    opening_step = 0  # it opens at the run's start, the chamber full and dark, so that playing shows the draining from the beginning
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
        "says": "Opens on the picture at the run's start, the chamber full, among the swimmers, swimmer 1 kept in the middle, the glucose drawn as a slice across the chamber's middle plane (a floor under the swimmers) and seen through as a volume, and nothing over it. A part's card, the trails, the charts and what each swimmer took (\"What moved\") are each a press away. Invented numbers: an illustration, not a result.",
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


def finish(folder, plan, count, swimmers, motors, positions, times, events, left, total_at_start, counts, second, run, run_parameters, physical, capabilities):
    """The document of hints and the manifest of a world other than the swimmers' chamber: it opens on the whole box at
    the run's start, its glucose seen through as a volume, from the world's own camera; nothing is kept in the middle."""
    box = [(-v, v) for v in LOW]
    view_from = WORDS["camera"]
    presets = [
        {"preset_id": "box", "label": WORDS["camera_label"], "frame_id": "world", "position": list(view_from), "target": [0.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0]},
        {"preset_id": "side", "label": "From the side", "frame_id": "world", "position": [0.0, 2.6 * box[1][1] + WORDS.get("far", 1.2) * box[0][1], 0.0], "target": [0.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0]},  # on the -y side, +x to the right
        {"preset_id": "above", "label": "From above", "frame_id": "world", "position": [0.0, -0.05 * box[0][1], -(WORDS.get("far", 1.2) + 0.2) * box[0][1] - 3.0 * box[2][1]], "target": [0.0, 0.0, 0.0], "up": [0.0, 1.0, 0.0]},  # above the box (box[a][1] is the low side), +x to the right
    ]
    hints = {
        "says": WORDS["hints"],
        "opening": {"run_ids": [RUN_ID], "time_s": 0.0, "camera_preset_id": "box", "fields": [{"field_id": "glucose", "drawn": ["volume"]}]},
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
            "title": WORDS["title"].format(count=count),
            "question": WORDS["question"],
            "description": WORDS["description"].format(count=count) + say("wrote", " A toy of invented rules wrote every number.") + " It is not a run of Cells' engine and not a result, and it stands in for no other run or study.",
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
    summary = {"swimmers": count, "motors": len(motors), "rows": len(times), "events": len(events), "glucose_at_start_amol": total_at_start, "glucose_left_amol": left[-1], **counts}
    if second:
        summary["product_made_amol"] = second["made"][-1]
    return folder, summary


ALONG_SAYS = "Invented: one rule moves every swimmer, from its motors' states in each toy step alone. While every motor turns counter-clockwise (the swimming sense, seen from the far end of its thread), it runs along its own long axis at its own speed, its heading wandering a little; while any motor turns clockwise, it tumbles: it turns about an axis across its length, chosen as the tumble begins, faster the more of its motors are reversed, and does not advance; while none is reversed and some stand still, it runs slower, by the share turning; while all stand still, it does not move. It rolls about its long axis against its motors' net turning."
BOX_WALLS = "Invented: the swimmers stay inside the box: within {reach:g} µm of a wall, a swimmer that moves and does not head away from the wall by at least 10° is turned towards the way out (a corner's walls together), the harder the nearer it is (as the square of the reach over its gap). The box has no periodic wrap."
CELL_UPTAKE = "Invented and exaggerated: in each toy step each swimmer takes glucose from the eight cells of 1 µm whose middles are nearest its own, each by its share as a level is interpolated between them, at a rate that saturates with the level at its middle, never more than a cell holds; what it takes is what the cells lose, and it holds it, so that each pass leaves a hollowed track about 2 µm wide behind it. Nothing enters or leaves the medium."
STORED = " The fields' values are saved in 32 bits: each is the toy's 64-bit level rounded once, so a field's saved sum keeps its books to that rounding."
WORLD_WORDS = {
    "patch": {
        "title": "{count} swimmers drawn as E. coli at a patch of glucose in a deep box: a demonstration with invented numbers",
        "question": "What does the viewer show of two fields in three dimensions: a patch of glucose eaten in tracks by the swimmers that pass through it, and the product they give off in their wakes?",
        "description": "An illustration for the viewer: {count} rod-shaped swimmers run and tumble in a box 48 by 32 by 24 µm, in cells of 1 µm. Its glucose starts as one patch, high in a rounded region away from the walls and near nothing elsewhere, and is eaten in tracks by the swimmers that pass through it; the product they give off where they take it up starts at nothing and rises in their wakes.",
        "run_label": "{count} swimmers at a patch of glucose in a deep box, invented",
        "medium_stream": "The glucose and the product",
        "motion": ALONG_SAYS, "walls": BOX_WALLS, "walls_reach": "how near a wall the turn begins",
        "uptake": CELL_UPTAKE + " Of what it takes from each cell, it gives off a share into the same cell as a second field, the product, and it holds the rest.",
        "cell": "the grid's cell, the same along every axis",
        "spreading_label": "How the glucose and the product spread",
        "spreading": "Invented: every 1/8 s, each pair of neighbouring cells exchanges a share of the difference of their levels, of each field at its own rate, and nothing passes the walls. Both are far slower than such small molecules spread in water, the product slower than the glucose, so that the hollowed tracks stay and the product stays in the wakes it was given off in. The product also breaks down in the medium: at each of those steps every cell's level of it falls by the same share, by e in 8 s, so that the recent wakes stand out and the old ones fade; what breaks down is counted in its own track, so that what the swimmers gave off is what the medium holds and what broke down.",
        "saved": "The swimmers and their motors are saved at every toy step (1/128 s); the uptake and the product given off, what each swimmer holds and has given, the level of each field each met, and each field in all every 1/16 s; both fields every 1/4 s.",
        "stored": STORED,
        "events": "Only swimmer 1's events are saved (it beginning to tumble, its motors stopping and starting again); every swimmer's state and every motor's are in their tracks.",
        "hints": "Opens at the run's start on the whole box, its glucose seen through as a volume: the patch, which the swimmers will hollow in tracks. The product they give off is the second field, one choice away. Invented numbers: an illustration, not a result.",
        "camera": (-30000.0, -62000.0, 38000.0), "camera_label": "The whole box",
    },
    "tank": {
        "title": "{count} swimmers drawn as E. coli in a deep tank that starts full: a demonstration with invented numbers",
        "question": "What does the viewer show of a field that is high everywhere at the start, where only what the swimmers have eaten tells one place from another?",
        "description": "An illustration for the viewer: {count} rod-shaped swimmers run and tumble through the whole depth of a box 48 by 32 by 24 µm, in cells of 1 µm, whose glucose is the same everywhere at the start. They eat it in tracks that cross, so that where they have been most it falls by a clear part of its start, while corners no swimmer reached are left nearly as they were.",
        "run_label": "{count} swimmers in a deep tank that starts full, invented",
        "motion": ALONG_SAYS, "walls": BOX_WALLS, "walls_reach": "how near a wall the turn begins",
        "uptake": CELL_UPTAKE,
        "cell": "the grid's cell, the same along every axis",
        "spreading": "Invented: every 1/8 s, each pair of neighbouring cells exchanges a share of the difference of their levels, and nothing passes the walls. It is far slower than glucose spreads in water, so that the eaten tracks stay.",
        "saved": "The swimmers and their motors are saved at every toy step (1/128 s); the uptake, what each swimmer holds, the level each met and the glucose left every 1/16 s; the glucose field every 1/4 s.",
        "stored": STORED,
        "events": "Only swimmer 1's events are saved (it beginning to tumble, its motors stopping and starting again); every swimmer's state and every motor's are in their tracks.",
        "hints": "Opens at the run's start on the whole box, full of glucose seen through as a volume: only what the swimmers eat will tell one place from another. Invented numbers: an illustration, not a result.",
        "camera": (-30000.0, -62000.0, 38000.0), "camera_label": "The whole box",
    },
    "long-box": {
        "title": "{count} swimmers drawn as E. coli in a long box whose glucose they use up along it: a demonstration with invented numbers",
        "question": "What does the viewer show of a level that falls steeply along a long box, where the steep part moves along it as the swimmers use the glucose up?",
        "description": "An illustration for the viewer: {count} rod-shaped swimmers run and tumble in a box 240 by 24 by 24 µm, in cells of 1 µm. Its glucose is high along the box and falls steeply near one end at the start; the swimmers start just past the fall, on the high side, and use the glucose up as they go, so that the edge of what they have eaten, where the level rises steeply to the full part, moves along the box as the run plays.",
        "run_label": "{count} swimmers in a long box, invented",
        "motion": ALONG_SAYS, "walls": BOX_WALLS, "walls_reach": "how near a wall the turn begins",
        "uptake": CELL_UPTAKE,
        "cell": "the grid's cell, the same along every axis",
        "spreading": "Invented: every 1/8 s, each pair of neighbouring cells exchanges a share of the difference of their levels, and nothing passes the walls. It is far slower than glucose spreads in water, so that what is used up stays used up.",
        "saved": "The swimmers and their motors are saved at every toy step (1/128 s); the uptake, what each swimmer holds, the level each met and the glucose left every 1/16 s; the glucose field every 1/2 s.",
        "stored": STORED,
        "events": "Only swimmer 1's events are saved (it beginning to tumble, its motors stopping and starting again); every swimmer's state and every motor's are in their tracks.",
        "hints": "Opens at the run's start on the whole long box, its glucose seen through as a volume: high along the box and falling steeply near one end, just past which the swimmers start. Invented numbers: an illustration, not a result.",
        "camera": (0.0, -340000.0, 170000.0), "camera_label": "The whole box", "far": 2.6,
    },
    "wide": {
        "title": "{count} swimmers drawn as E. coli in a wide tank whose glucose spreads as fast as in water: a demonstration with invented numbers",
        "question": "What does the viewer show of a field that spreads as fast as glucose does in water, where no single swimmer's track can be told and the loss is one broad smooth fall about where the swimmers are?",
        "description": "An illustration for the viewer: {count} rod-shaped swimmers run and tumble as a loose group near one end of a box 384 by 96 by 48 µm, in cells of 2 µm, whose glucose is the same everywhere at the start and spreads as fast as glucose does in water. They eat it strongly, so that the level falls about them in one broad smooth fall a hundred micrometres and more across, while the far end loses little; no single swimmer's track can be told in the field, and what each swimmer took is seen in the exchange alone.",
        "wrote": " A toy of invented rules wrote every number, but for the rate the glucose spreads at, a textbook figure.",
        "run_wide": "Invented numbers: a toy of invented rules, stepped forward by the viewer's demonstration tool, wrote every number of this run, but for the rate the glucose spreads at (glucose's in water, a textbook figure). It is an illustration for the viewer: not a run of Cells' engine, not a model of anything measured, and not a result.",
        "run_label": "{count} swimmers in a wide tank whose glucose spreads as fast as in water, invented",
        "motion": ALONG_SAYS, "walls": BOX_WALLS, "walls_reach": "how near a wall the turn begins",
        "uptake": "Invented and exaggerated: in each toy step each swimmer takes glucose from the eight cells of 2 µm whose middles are nearest its own, each by its share as a level is interpolated between them, at a rate that saturates with the level at its middle, never more than a cell holds; what it takes is what the medium loses, and it holds it. The glucose spreads so fast that no track is left: within a second what a swimmer took is missed over tens of micrometres.",
        "cell": "the grid's cell, 2 µm along every axis",
        "spreading_piece": "example.operator.spreadingInModes@1",
        "spreading": "Invented, at a rate not invented: the glucose spreads between neighbouring cells, closed at the walls, at 600 µm² a second, as glucose does in water (a textbook figure). An explicit step would have to be about a millisecond at 2 µm, so the field is kept in the grid's own modes of that spreading (a cosine along each axis), each of which decays at its own rate exactly: every 1/16 s what the swimmers took since is added to the modes, and every mode decays by its own rate over that time. A mode that decays faster than 30 times a second is dropped as it arises: it would fall by e within 1/30 s, and be gone long before the next saved row. The first mode is the glucose in the whole box, which only what is taken changes, so that the books close to rounding.",
        "spreading_label": "How the glucose spreads",
        "saved": "The swimmers and their motors are saved at every toy step (1/128 s); the uptake, what each swimmer holds, the level each met and the glucose left every 1/16 s; the glucose field every 1 s, which changes smoothly and is taken to change at a constant rate between saved rows.",
        "stored": STORED,
        "events": "Only swimmer 1's events are saved (it beginning to tumble, its motors stopping and starting again); every swimmer's state and every motor's are in their tracks.",
        "hints": "Opens at the run's start on the whole box, its glucose seen through as a volume: the same everywhere, until the swimmers' eating makes one broad smooth fall about them. Invented numbers, but for the rate the glucose spreads at: an illustration, not a result.",
        "camera": (0.0, -545000.0, 272000.0), "camera_label": "The whole box", "far": 2.6,
    },
    "gradient": {
        "title": "{count} swimmers drawn as E. coli climbing a glucose gradient: a demonstration with invented numbers",
        "question": "What does the viewer show of swimmers that climb a level rising smoothly from one end of a box to the other, and gather at the high end, where their eating makes a paler hollow against the level the ends hold?",
        "description": "An illustration for the viewer: {count} rod-shaped swimmers run and tumble in a box 192 by 64 by 64 µm, in cells of 2 µm, whose glucose rises in a straight ramp from nothing at its -x face to its most at its +x face, the two faces held at those levels as the ends of such a chamber are on a bench, and spreads as fast as glucose does in water. The swimmers start spread through the low half; they run longer while the level they meet is rising, climb the ramp and gather at the high end as a loose crowd, where their eating makes a paler hollow against the ramp.",
        "wrote": " A toy of invented rules wrote every number, but for the rate the glucose spreads at, a textbook figure.",
        "run_wide": "Invented numbers: a toy of invented rules, stepped forward by the viewer's demonstration tool, wrote every number of this run, but for the rate the glucose spreads at (glucose's in water, a textbook figure). It is an illustration for the viewer: not a run of Cells' engine, not a model of anything measured, and not a result.",
        "run_label": "{count} swimmers climbing a glucose gradient, invented",
        "motion": ALONG_SAYS, "walls": BOX_WALLS, "walls_reach": "how near a wall the turn begins",
        "uptake": "Invented and exaggerated: in each toy step each swimmer takes glucose from the eight cells of 2 µm whose middles are nearest its own, each by its share as a level is interpolated between them, at a rate that saturates with the level at its middle, never more than a cell holds; what it takes is what the medium loses, and it holds it. A swimmer where there is next to nothing takes next to nothing: in the low end of the box, it takes little until it has climbed.",
        "cell": "the grid's cell, 2 µm along every axis",
        "spreading_piece": "example.operator.heldEndsInModes@1",
        "spreading": "Invented, at a rate not invented: the glucose spreads between neighbouring cells at 600 µm² a second, as glucose does in water (a textbook figure), closed at the four side walls and held at the two end faces: the -x face at nothing (a sink) and the +x face at the most (a source), as the ends of such a chamber are on a bench. Left to itself the straight ramp between them stays as it is. An explicit step would have to be about a millisecond at 2 µm, so the field is the ramp and the grid's own modes about it (a sine along the box, naught at the two faces; a cosine across it), each of which decays at its own rate exactly: every 1/64 s what the swimmers took since is added to the modes, and every mode decays over that time. A mode across the box that decays faster than 30 times a second is dropped as it arises (it would fall by e within 1/30 s); every mode along the box alone is kept, since only these hold glucose in all and pass it through the faces. What passes each face is counted from each mode's exact decay (Glucose in through the high end, Glucose out through the low end), so that the books close to rounding: what the box holds is its start, less what the swimmers took, plus what came in and less what went out.",
        "spreading_label": "How the glucose spreads, and the ends held",
        "saved": "The swimmers and their motors are saved at every toy step (1/128 s); the uptake, what each swimmer holds, the level each met, the glucose left and what passed each end every 1/16 s; the glucose field every 1/2 s, which changes smoothly and is taken to change at a constant rate between saved rows.",
        "stored": STORED,
        "events": "Only swimmer 1's events are saved (it beginning to tumble, its motors stopping and starting again); every swimmer's state and every motor's are in their tracks.",
        "hints": "Opens at the run's start on the whole box, its glucose seen through as a volume: rising from nothing at the left end to its most at the right, the swimmers spread through the low half. Invented numbers, but for the rate the glucose spreads at: an illustration, not a result.",
        "camera": (0.0, -300000.0, 150000.0), "camera_label": "The whole box", "far": 2.6,
    },
}


def main(argv=None, world=None):
    """Make one package: the swimmers' chamber, or the world named (`use`), as the maker beside this tool asks."""
    if world:
        use(world)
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
