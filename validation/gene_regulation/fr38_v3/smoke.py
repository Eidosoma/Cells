"""FR-38 v3's smokes, read from their records (CRITERIA.md §9), host side: it runs no engine.

**The step smoke** (`step`): every invented world of each family's shape at every registered step,
each at its family's registered horizon, X2 on. For each run it gives:
- that it completed, refused by nothing, and X2's run-level maxima;
- its execution block against its family's keys (amendment 1, item 1: every key but `dt` and
  `energy_check`, leaf for leaf);
- its process's peak resident memory and wall time.

**The plant smoke** (`plants`): every plant run at h, with no energy check, beside the honest run
it is judged as. For each plant:
- that it completed, refused by nothing;
- its negative control (CRITERIA.md §6.1), bit for bit:
  - `Pa1`, `Pa2`, `Pa3`, `Pa4`, `Pc1`, `Pc2`, `Pc4`: every physical series, E1's: every series but
    the labels and the removal records by label, and for `Pa4` also less the generations'
    counters;
  - `Pa5`'s part 1: every series at every output to its checkpoint, against `A` at h;
- its named check's distance from the honest run at h, against the invented honest tolerance:
  - C2's τ = 3 est + e_ref + e_round (CRITERIA.md §3.2), with est from the honest run's three
    rungs, e_round = κ ε S_h s_y, and e_ref at its ceiling, 10⁻¹¹ s_y, since the builder reads no
    reference;
  - E3's ρ_R = κ_R ε S_h s_y;
  - C1 and E2: any difference, bit for bit.

  Each ratio is the largest over the named series of max_t |y_plant − y_honest| / τ. A ratio
  above 1 is a difference beyond the invented honest tolerance. Above 2 it is a catch whatever the
  reference, since the honest run lies within τ of it.

The distances are over every output. Amendment 1's restriction to stepped entries is the
references' and the judge's sizing (§6.4), not this smoke's. Every departure named below lies at
outputs that SPEC.md §8 makes stepped (amendment 1, item 8).

The honest E3 and E2 at h are read too, from the plant smoke's `A reordered` and `A restart`:
- E3: the physical series bit for bit, the labels within ρ_R;
- E2: part 1 to its checkpoint and part 2 from it, every series bit for bit.

python -m validation.gene_regulation.fr38_v3.smoke step|plants --step STEP_RECORDS
[--plants PLANT_RECORDS] --keys EXECUTION_KEYS_JSON --out OUT.json
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

EPS = 2.0**-52
KAPPA = {
    "A": 7,
    "L": 8,
    "R": 7,
}  # The filed engine constants, the note of record's (spec/ENGINE-CONSTANTS-2026-11-30-2.json).
E_REF = 1e-11  # The reference's accuracy ceiling over s_y (CRITERIA.md §3.0).
H = 0.5
RUNGS = ("2.0", "1.0", "0.5")  # 4h, 2h, h.
LABELS = re.compile(r"^(label|removed)_")
GENERATION = re.compile(r"/g\d+$")

PLANTS = {  # plant: (honest base run, its family's rungs run, the check, the named series' rule)
    "Pa1": ("A", "A", "C2", lambda k: k.startswith(("label_R@", "label_R_s@"))),
    "Pa2": ("A reordered", "A", "E3", lambda k: k.startswith("label_")),
    "Pa3": ("A", "A", "C2", lambda k: re.match(r"^removed_[^@H]+@cell_0/", k) is not None),
    "Pa4": ("A", "A", "C2", lambda k: k.endswith("/g1")),
    "Pc1": ("C", "C", "C2", lambda k: k.startswith("label_")),
    "Pc2": ("C", "C", "C2", lambda k: k.startswith("label_")),
    "Pc4": ("C", "C", "C2", lambda k: k.startswith("label_") and "@space_0/" in k),
    "Pd1": (
        "D rate0",
        None,
        "C1",
        lambda k: k in ("int_D@deg_R_s", "H_deg@deg_R_s", "label_R_s@cell_0/resyn"),
    ),
    "Pd5": (
        "D",
        "D",
        "C2",
        lambda k: (
            k in ("n_R@cell_0", "n_M2@cell_0", "int_D@deg_R_b") or k.startswith("label_R@cell_0/")
        ),
    ),
}
NEGATIVE = {"Pa1", "Pa2", "Pa3", "Pa4", "Pc1", "Pc2", "Pc4"}


def slug(text):
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-")


def load(folder, name, key):
    path = Path(folder) / slug(name) / slug(key) / "record.json"
    return json.loads(path.read_text()) if path.exists() else None


def bits(values):
    return np.asarray(values, dtype=float).tobytes()


def physical(name, generations=True):
    """E1's physical series: every series but the labels and removal records by label."""
    if LABELS.match(name):
        return False
    return generations or GENERATION.search(name) is None


def compare(a, b, names, upto=None, offset=0):
    """The names whose series differ bit for bit between records a and b (b from `offset` on, both
    to `upto` outputs where given)."""
    out = []
    for k in names:
        x, y = a["series"].get(k), b["series"].get(k)
        if x is None or y is None:
            out.append(k)
            continue
        x = x[:upto] if upto else x
        y = y[offset : offset + len(x)]
        if bits(x) != bits(y):
            out.append(k)
    return out


def scale(name, series):
    """s_y (READOUTS.md §4) on the engine's own series at h."""
    if name.startswith("label_"):
        row, rest = name[len("label_") :].split("@", 1)
        return max(abs(v) for v in series[f"n_{row}@{rest.split('/')[0]}"])
    if name.startswith("removed_H@"):
        release = name[len("removed_H@") :].split("/")[0]
        return max(abs(v) for v in series[f"H@{release}"])
    if name.startswith("removed_"):
        row, rest = name[len("removed_") :].split("@", 1)
        return max(abs(v) for v in series[f"n_{row}@{rest.split('/')[0]}"])
    if GENERATION.search(name):
        return max(abs(v) for v in series[GENERATION.sub("", name)])
    return max(abs(v) for v in series[name])


def order(name):
    return 2 if LABELS.match(name) else 3


def tolerance(name, rungs, steps_h):
    """C2's τ for one series (module docstring)."""
    y4, y2, y1 = (np.asarray(rungs[k]["series"][name]) for k in RUNGS)
    p = order(name)
    d1, d2 = float(np.max(np.abs(y2 - y1))), float(np.max(np.abs(y4 - y2)))
    est = max(d1 / (2**p - 1), d2 / (2**p * (2**p - 1)))
    s = scale(name, rungs["0.5"]["series"])
    kappa = KAPPA["L"] if LABELS.match(name) else KAPPA["A"]
    return 3 * est + E_REF * s + kappa * EPS * steps_h * s, est, s


def ratios(plant, honest, names, check, rungs, steps_h):
    """The named check's largest ratio, and the series it sits at."""
    best = (0.0, None, 0.0, 0.0)
    for k in names:
        x, y = np.asarray(plant["series"][k]), np.asarray(honest["series"][k])
        distance = float(np.max(np.abs(x - y)))
        if check in ("C1", "E2"):
            ratio = float("inf") if bits(x) != bits(y) else 0.0
            tau = 0.0
        elif check == "E3":
            tau = KAPPA["R"] * EPS * steps_h * scale(k, honest["series"])
            ratio = distance / tau if tau > 0 else (float("inf") if distance else 0.0)
        else:
            tau = tolerance(k, rungs, steps_h)[0]
            ratio = distance / tau if tau > 0 else (float("inf") if distance else 0.0)
        if ratio > best[0] or best[1] is None:
            best = (ratio, k, distance, tau)
    return dict(ratio=best[0], at=best[1], distance=best[2], tau=best[3], series=len(names))


def run_summary(r, keys):
    x2 = (r.get("checks") or {}).get("energy_check")
    family = r["family"]
    execution = (
        None
        if r["definition"] is None
        else {
            k: v for k, v in r["definition"]["execution"].items() if k not in ("dt", "energy_check")
        }
    )
    return dict(
        status=r["status"],
        refusal=r["refusal"],
        steps=r["steps"],
        series=len(r["series"]),
        execution_matches_family=execution == keys["families"][family]["execution"],
        x2_max_ratio=None if not x2 else x2["max_ratio"],
        x2_max_integration_error=None if not x2 else x2["max_integration_error"],
        peak_rss_bytes=r["peak_rss_bytes"],
        wall_s=round(r["wall_s"], 1),
    )


def step(folder, keys):
    out = {}
    for family in ("A", "C", "D"):
        for key in RUNGS:
            r = load(folder, family, key)
            out[f"{family} {key}"] = None if r is None else run_summary(r, keys)
        r = load(Path(folder) / "retry", family, "0.25")
        out[f"{family} 0.25 (retry)"] = None if r is None else run_summary(r, keys)
    done = [v for v in out.values() if v is not None]
    return dict(
        runs=out,
        all_present=len(done) == len(out),
        all_completed=all(v["status"] == "completed" and v["refusal"] is None for v in done),
        all_execution_match=all(v["execution_matches_family"] for v in done),
    )


def plants(step_folder, plant_folder, keys):
    out = {}
    for name, (base, rungs_of, check, rule) in PLANTS.items():
        plant = load(plant_folder, name, "0.5")
        folder = plant_folder if base in ("A reordered", "D rate0") else step_folder
        honest = load(folder, base, "0.5")
        if plant is None or honest is None:
            out[name] = dict(present=False)
            continue
        rec = dict(present=True, run=run_summary(plant, keys))
        if name in NEGATIVE:
            names = [k for k in honest["series"] if physical(k, generations=name != "Pa4")]
            rec["negative_control"] = dict(
                series=len(names), differing=compare(plant, honest, names)
            )
        named = sorted(k for k in honest["series"] if rule(k))
        rungs = None if rungs_of is None else {k: load(step_folder, rungs_of, k) for k in RUNGS}
        if check == "C2" and any(v is None for v in rungs.values()):
            rec["catch"] = dict(check=check, pending=f"{rungs_of}'s rungs are not all written yet")
            out[name] = rec
            continue
        steps_h = int(round(honest["t"][-1] / H))
        if check == "E3":  # Against A at h, by ID.
            reference = load(step_folder, "A", "0.5")
            rec["catch"] = dict(
                check=check, **ratios(plant, reference, named, check, rungs, steps_h)
            )
            rec["honest_E3"] = dict(
                physical_differing=compare(
                    honest, reference, [k for k in reference["series"] if physical(k)]
                ),
                **ratios(honest, reference, named, check, rungs, steps_h),
            )
        else:
            rec["catch"] = dict(check=check, **ratios(plant, honest, named, check, rungs, steps_h))
        out[name] = rec
    # Pa5 and the honest restart.
    a = load(step_folder, "A", "0.5")
    one, two = load(plant_folder, "Pa5", "part 1"), load(plant_folder, "Pa5", "part 2")
    r1, r2 = load(plant_folder, "A restart", "part 1"), load(plant_folder, "A restart", "part 2")
    if a is not None and None not in (one, two):
        k1 = len(one["t"])
        rec = dict(present=True, part1=run_summary(one, keys), part2=run_summary(two, keys))
        rec["negative_control"] = dict(
            series=len(a["series"]), differing=compare(one, a, list(a["series"]), upto=k1)
        )
        names = [k for k in a["series"]]
        differing = compare(two, a, names, offset=k1 - 1)
        rec["catch"] = dict(
            check="E2", series=len(names), differing=len(differing), first=differing[:5]
        )
        out["Pa5"] = rec
    if a is not None and None not in (r1, r2):
        k1 = len(r1["t"])
        out["honest E2 (A restart)"] = dict(
            part1_differing=compare(r1, a, list(a["series"]), upto=k1),
            part2_differing=compare(r2, a, list(a["series"]), offset=k1 - 1),
            checks_equal=json.dumps(r2["checks"], sort_keys=True)
            == json.dumps(a["checks"], sort_keys=True),
        )
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("which", choices=("step", "plants"))
    parser.add_argument("--step", required=True)
    parser.add_argument("--plants")
    parser.add_argument("--keys", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    keys = json.loads(Path(args.keys).read_text())
    result = step(args.step, keys) if args.which == "step" else plants(args.step, args.plants, keys)
    Path(args.out).write_text(json.dumps(result, indent=1, default=str) + "\n")
    print(json.dumps(result, default=str)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
