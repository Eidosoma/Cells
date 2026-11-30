"""Deterministic regeneration (README.md of the spec folder): run the whole writer under several PYTHONHASHSEED
values, require byte-identical files, then install the first run's files in <out> with provenance.json and
SHA256SUMS. Run times go to a separate file outside <out>.

  python regen_check.py --revision <40 hex> --out <out> --scratch <dir> --seeds 20261129,0,4242
"""
import argparse
import decimal
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = ["inputs_invented.json", "reference_invented.json", "reference_arm3.json", "reference_arm4.json",
         "reference_arm5.json", "reference_arm6.json"]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--revision", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--seeds", default="20261129,0,4242")
    ap.add_argument("--times", required=True)
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    assert len(seeds) >= 3, "the own seed and at least two more"
    runs = {}
    times = {}
    for s in seeds:
        d = os.path.join(a.scratch, "seed_%d" % s)
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d)
        env = dict(os.environ, PYTHONHASHSEED=str(s))
        t0 = time.time()
        subprocess.run([sys.executable, os.path.join(HERE, "make_invented_inputs.py"), "--out", d], env=env,
                       check=True)
        subprocess.run([sys.executable, os.path.join(HERE, "write_references.py"), "--revision", a.revision,
                        "--out", d, "--times", os.path.join(a.scratch, "times_seed_%d.json" % s)], env=env,
                       check=True)
        times["seed %d" % s] = round(time.time() - t0, 1)
        runs[s] = {f: sha(os.path.join(d, f)) for f in FILES}
        print("seed %d: %s" % (s, json.dumps(runs[s], sort_keys=True)), flush=True)
    first = runs[seeds[0]]
    same = all(runs[s] == first for s in seeds)
    if not same:
        print("NOT BYTE-IDENTICAL across seeds")
        sys.exit(2)
    os.makedirs(a.out, exist_ok=True)
    src = os.path.join(a.scratch, "seed_%d" % seeds[0])
    for f in FILES:
        shutil.copyfile(os.path.join(src, f), os.path.join(a.out, f))
    spec_inputs = os.path.join(HERE, "..", "spec", "inputs.json")
    prov = {"kind": "rotary-load references provenance, version 1",
            "writer_revision": a.revision,
            "criteria_tag": "rotary-load-criteria-2026-11-29",
            "inputs_sha256": sha(spec_inputs),
            "pythonhashseed": {"own": seeds[0], "others": seeds[1:], "byte_identical": True},
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "decimal": decimal.__version__,
            "libmpdec": getattr(decimal, "__libmpdec_version__", None),
            "libraries": "the standard library alone (decimal, fractions, math, json, hashlib)",
            "files_sha256": first,
            "precision_digits": {"arms 3, 5, 6 and roots": 100, "arm 4 trajectories": 70,
                                 "self-check": 60}}
    with open(os.path.join(a.out, "provenance.json"), "w") as f:
        json.dump(prov, f, sort_keys=True, indent=1)
        f.write("\n")
    listed = sorted(FILES + ["provenance.json"])
    with open(os.path.join(a.out, "SHA256SUMS"), "w") as f:
        for name in listed:
            f.write("%s  %s\n" % (sha(os.path.join(a.out, name)), name))
    with open(a.times, "w") as f:
        json.dump({"seconds_per_seed": times}, f, sort_keys=True, indent=1)
        f.write("\n")
    print("byte-identical under seeds %s; installed in %s" % (seeds, a.out))


if __name__ == "__main__":
    main()
