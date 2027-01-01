"""Test the sign of one-event heat errors on both sides of a rounding tie.

The old founder contains one other catalyst. The exact heat is zero.
Replay the version chosen on the command line without changing its law.
"""

import argparse
import json
from fractions import Fraction as F

import jax
from gard_catalysis import check_reverse_subtraction

from cells.models.assembly_lineages import gard


def grid(version):
    law = {1: gard.GARD_PAIR_CONSISTENT, 2: gard.GARD_PAIR_CONSISTENT_V2}[version]
    for exponent in (21, 54):
        diagonal = 2.0**exponent
        for i in range(5):
            other = i * 2.0 ** (exponent - 54)
            row = check_reverse_subtraction(law, diagonal, other)
            # Compare with storing the full row sum in ONE nearest word.
            rounded = F(float(F(diagonal) + F(other)))
            predicted = 1 + rounded - F(diagonal)
            observed = F(row["reverse_factor"])
            sign = (other > (observed - 1)) - (other < (observed - 1))
            heat = row["heat_kT"]
            yield dict(
                row,
                quarter=i,
                predicted_one_word=float(predicted),
                matches_one_word=(predicted == observed),
                sign_matches=(sign == (heat > 0) - (heat < 0)),
                ok=bool(row["passed"] and heat == 0),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, choices=(1, 2), required=True)
    options = parser.parse_args()
    if jax.default_backend() != "cpu" or not jax.config.x64_enabled:
        raise RuntimeError("requires CPU JAX with binary64")
    rows = list(grid(options.version))
    print(json.dumps(rows, sort_keys=True, allow_nan=False))
    raise SystemExit(int(not all(r["ok"] for r in rows)))
