"""FR-38 v3 code-blind references: the deterministic-regeneration check (README.md of the spec).

    python regen_check.py --canonical out --seed 11 --other DIR1:29 --other DIR2:1129

Compares every output file but the run-time sidecar, byte for byte, between the canonical
directory and each other seed's directory. On success it writes <canonical>/provenance.json (the
seeds checked, the platform and each file's sha256 per seed) and then <canonical>/SHA256SUMS in
sha256sum's format, for every file of the canonical directory. It exits nonzero on any
difference and then writes neither.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys

import numpy as np

EXCLUDED = {"run_times.json", "provenance.json", "SHA256SUMS"}


def sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--canonical", required=True)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--other", action="append", required=True, help="DIR:SEED")
    args = ap.parse_args(argv)
    files = sorted(f for f in os.listdir(args.canonical) if f not in EXCLUDED)
    canon = {f: sha(os.path.join(args.canonical, f)) for f in files}
    others = []
    bad = []
    for spec in args.other:
        d, s = spec.rsplit(":", 1)
        got = {}
        for f in files:
            p = os.path.join(d, f)
            got[f] = sha(p) if os.path.exists(p) else None
            if got[f] != canon[f]:
                bad.append(f"{f}: seed {s} differs")
        extra = sorted(set(os.listdir(d)) - set(files) - EXCLUDED)
        if extra:
            bad.append(f"seed {s} wrote extra files {extra}")
        seeds_used = json.load(open(os.path.join(d, "run_times.json"))).get("hash_seed_proof", {})
        others.append(dict(seed=int(s), sha256=got, hash_seed_proof=seeds_used))
    if bad:
        print("REGENERATION CHECK FAILED")
        for b in bad:
            print("  ", b)
        return 1
    fi = np.finfo(np.longdouble)
    import scipy
    prov = {
        "kind": "cells.fr38_v3.references_provenance@1",
        "check": "every output file but run_times.json is bitwise equal under every seed listed",
        "own_seed": args.seed,
        "seeds_checked": [o["seed"] for o in others],
        "files": canon,
        "other_seeds": others,
        "own_hash_seed_proof": json.load(open(os.path.join(args.canonical, "run_times.json"))).get(
            "hash_seed_proof", {}),
        "platform": {
            "machine": platform.machine(),
            "operating_system": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "mpmath": "not used: stdlib decimal, 50 digits",
            "long_double": f"{fi.dtype}, {fi.nmant + 1}-bit significand, eps {float(fi.eps)!r}, "
                           f"{np.dtype(np.longdouble).itemsize}-byte storage",
            "blas_threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                            "MKL_NUM_THREADS")},
        },
    }
    with open(os.path.join(args.canonical, "provenance.json"), "w") as fh:
        fh.write(json.dumps(prov, sort_keys=True, indent=1) + "\n")
    names = sorted(f for f in os.listdir(args.canonical) if f != "SHA256SUMS")
    with open(os.path.join(args.canonical, "SHA256SUMS"), "w") as fh:
        for f in names:
            fh.write(f"{sha(os.path.join(args.canonical, f))}  {f}\n")
    print(f"regeneration check passed: {len(files)} files equal under seeds "
          f"{[args.seed] + [o['seed'] for o in others]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
