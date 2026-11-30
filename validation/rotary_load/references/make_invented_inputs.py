"""SPEC.md 7: inputs_invented.json, a small world of each kind, in inputs.json's schema, for the rehearsal.

  python make_invented_inputs.py --out <dir>

Every drag, torque, rate, pool, schedule, time and seed is this file's own, none of the registered folder's, and
each world differs from every registered world by TABLE.md 7's rule (see README.md, Invented worlds). Steps and
times are dyadic multiples of 3/512 s, so every grid relation is exact in binary.
"""
import argparse
import json
import os
from decimal import Decimal as D, localcontext

T_K = 310.15
HELD = {"held": True, "start_mM": {"N": 0.125, "P": 64.0}, "valence": 0, "volumes_pL": None}
KAPPA = 3e-08
NR = 5
STEPS_PER_TURN = 7
EXEC = {"material_tolerance_fmol": 1e-11}
CAP = {"cap": 0.002}

H3C, H3F = 0.09375, 0.005859375            # arm 3: 3/32 and 3/512 s
H5C, H5F = 0.0234375, 0.005859375          # arm 5: 3/128 and 3/512 s
H4 = [0.046875, 0.0234375, 0.01171875]     # arm 4: 3/64, 3/128, 3/256 s
H4_RETRY = 0.005859375                     # 3/512 s

VARIANTS = {
    "P1": "the population's work on its rotor is not booked",
    "P2": "the load's work enters the affinity with its sign reversed",
    "P3": "a slip mode at a twentieth of the capacity, and the angle read from the population's ion transfer",
    "P4": "no load in the reverse rate",
    "P5": "the drag heat booked from the mean speed since t = 0",
    "P6": "a drag declared per Hz taken as per rad/s",
    "P7": "the reverse step's ion not moved",
    "P8": "the angle advanced per fmol of cycles, not per rotor",
    "P9": "the drag torque lagged one step",
}


def grid(step_num, step_den, n):
    return [step_num * i / step_den for i in range(n + 1)]


def stall_torque():
    """The double nearest -ln(cP/cN) k_BT / Theta at T's double (SPEC.md 1's rule, for the invented drive)."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from rl_core import K_B, pi
    with localcontext() as ctx:
        ctx.prec = 80
        A = (D(HELD["start_mM"]["P"]) / D(HELD["start_mM"]["N"])).ln()
        kBT = K_B * D(T_K) * D(10) ** 21
        Theta = 2 * pi() / STEPS_PER_TURN
        return float(-A * kBT / Theta)


def held_world(drag, per, torque, lam, end=1.5, outputs=None, count=NR):
    return {"end_s": end, "execution": dict(EXEC), "ion": json.loads(json.dumps(HELD)), "lock": [[0.0, 0]],
            "membrane": None, "outputs_s": outputs or grid(3, 32, 16),
            "population": {"capacity_fmol_s": KAPPA, "load_share": lam, "slip": None,
                           "steps_per_turn": STEPS_PER_TURN, "voltage_share": 0.5},
            "rotor": {"count": count, "drag": {"per": per, "value": drag}, "turned": True},
            "temperature_K": T_K, "torque_pN_nm": torque}


def free_world(drag, per, torque, count=3):
    return {"end_s": 3.0, "execution": dict(EXEC), "ion": None, "lock": [[0.0, 0]], "membrane": None,
            "outputs_s": grid(3, 32, 32), "population": None,
            "rotor": {"count": count, "drag": {"per": per, "value": drag}, "turned": False},
            "temperature_K": T_K, "torque_pN_nm": torque}


# arm 5's schedule: switches at n * 3/128 s (n below), from the first level at t = 0; no switch time is a
# registered schedule time (n = 104 rather than 100, whose 2.34375 s the registered arm 5 schedule holds)
SWITCH_N = [0, 3, 12, 19, 40, 51, 77, 104, 113]


def two_level(a, b):
    return [[n * 3 / 128, (a if i % 2 == 0 else b)] for i, n in enumerate(SWITCH_N)]


def pool_world(P, N, V0, lam, zeta, torque, lock):
    outs = grid(3, 32, 64)
    return {"compare_s": outs[1:], "end_s": 6.0, "execution": dict(EXEC),
            "ion": {"held": False, "start_mM": {"N": N[1], "P": P[1]}, "valence": 1,
                    "volumes_pL": {"N": N[0], "P": P[0]}},
            "lock": lock, "membrane": {"capacitance_pF": 0.25, "start_voltage_mV": V0}, "outputs_s": outs,
            "population": {"capacity_fmol_s": 4.5e-06, "load_share": lam, "slip": None, "steps_per_turn": 24,
                           "voltage_share": zeta},
            "rotor": {"count": 64, "drag": {"per": "rad_per_s", "value": 0.075}, "turned": True},
            "temperature_K": T_K, "torque_pN_nm": torque}


def reg_world(w, end):
    return {"end_s": end, "register": {"drive_kBT": 3.0, "drive_share": 0.5, "lanes": 512, "load_kBT": w,
                                       "load_share": 0.5, "rate_per_s": 7.5, "states": 3},
            "temperature_K": T_K}


def run(arm, world, h, role="judged", plant=None, variant=None, seed=None, name=None, cap=True):
    if name is None:
        name = "%s h=%r" % (world, h) if h is not None else world
    return {"arm": arm, "energy_check": (dict(CAP) if cap and arm != 6 and role != "plant" else None),
            "expects": None, "name": name, "plant": plant, "role": role, "seed": seed,
            "step": ({"s": h} if h is not None else None), "variant": variant, "world": world}


def make():
    worlds = {}
    worlds["inv-La-0"] = held_world(0.07, "rad_per_s", [[0.0, 0.0]], 0.0)
    worlds["inv-La-h"] = held_world(0.07, "rad_per_s", [[0.0, 0.0]], 0.5)
    worlds["inv-La-1"] = held_world(0.07, "rad_per_s", [[0.0, 0.0]], 1.0)
    worlds["inv-Z"] = held_world(0.0, "rad_per_s", [[0.0, -2.5]], 0.5)
    worlds["inv-S"] = held_world(0.045, "rad_per_s", [[0.0, stall_torque()]], 0.5)
    worlds["inv-P"] = held_world(0.045, "rad_per_s", [[0.0, -45.0]], 0.5)
    worlds["inv-H"] = held_world(0.3, "Hz", [[0.0, 0.0]], 0.5)
    worlds["inv-Tf"] = free_world(25.0, "Hz", two_level(0.0, 4.5))
    # unequal reversing levels, so that no output's angle cancels to an exact zero (reading 1, item 2)
    worlds["inv-Tr"] = free_world(2.5, "rad_per_s", two_level(1.75, -1.3))
    worlds["inv-Tc"] = held_world(0.045, "rad_per_s", two_level(-8.5, -21.0), 0.5, end=3.0, outputs=grid(3, 32, 32))
    worlds["inv-Fa"] = pool_world((0.125, 40.0), (0.0025, 0.5), 30.0, 0.5, 0.5, [[0.0, 0.0], [1.5, -70.0]],
                                  [[0.0, 0], [3.0, 1], [3.75, 0]])
    worlds["inv-Fb"] = pool_world((0.0025, 0.5), (0.125, 40.0), -30.0, 0.0, 1.0, [[0.0, 0.0]], [[0.0, 0]])
    worlds["inv-Ga"] = reg_world(1.5, 14.0)
    worlds["inv-Gb"] = reg_world(3.0, 6.0)
    worlds["inv-Gc"] = reg_world(4.5, 14.0)
    runs = []
    for wn in ("inv-La-0", "inv-La-h", "inv-La-1"):
        runs += [run(3, wn, H3C), run(3, wn, H3F)]
    for wn in ("inv-Z", "inv-S", "inv-P", "inv-H"):
        runs.append(run(3, wn, H3C))
    for wn in ("inv-Fa", "inv-Fb"):
        runs += [run(4, wn, h) for h in H4]
    runs.append(run(4, "inv-Fa", H4[1], role="support", variant="restart at 1.5 s",
                    name="inv-Fa h=%r restart" % H4[1]))
    for wn in ("inv-Tf", "inv-Tr", "inv-Tc"):
        runs += [run(5, wn, H5C), run(5, wn, H5F)]
    for wn, seed in (("inv-Ga", 77001), ("inv-Gb", 77002), ("inv-Gc", 77003)):
        runs.append(run(6, wn, None, seed=seed))

    def plant(arm, pid, wn, h):
        return run(arm, wn, h, role="plant", plant=pid, variant=VARIANTS[pid],
                   name="inv-%s %s h=%r" % (pid, wn, h))
    runs += [plant(3, "P1", "inv-La-0", H3F), plant(3, "P2", "inv-Z", H3C), plant(3, "P3", "inv-S", H3C),
             plant(3, "P4", "inv-La-h", H3F), plant(3, "P6", "inv-H", H3C), plant(3, "P8", "inv-La-1", H3F),
             plant(3, "P9", "inv-La-0", H3F), plant(4, "P7", "inv-Fa", H4[2]), plant(5, "P5", "inv-Tf", H5F)]
    return {"retry": {"arm4_step_s": H4_RETRY, "arm6_seeds": {"inv-Ga": 77011, "inv-Gb": 77012, "inv-Gc": 77013}},
            "runs": runs,
            "schedule_rule": ("invented arm 5: switches at n * 3/128 s for n in %s, from the first level at t = 0; "
                              "chosen by hand so that a switch falls on an output and a zero-torque segment holds "
                              "the horizon (SPEC.md section 7)" % SWITCH_N),
            "schema": "rotary-load inputs, version 1",
            "worlds": worlds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    doc = make()
    with open(os.path.join(a.out, "inputs_invented.json"), "w") as f:
        json.dump(doc, f, sort_keys=True, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
