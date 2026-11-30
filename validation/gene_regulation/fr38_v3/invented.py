"""FR-38 v3's invented inputs: a file of the registered schema (`cells.fr38_v3.inputs@1`) for the
builder's development, smokes and format sample, never a registered world.

**What it keeps:** each family's shape and timing exactly, as the registered file has them.
- Shape: places, patches, rows, chains, releases, pools, routes, labels and windows, the
  replacement, the restart.
- Timing: each horizon, output grid, window, event and checkpoint. So the step smoke runs every
  registered step at each family's registered horizon (CRITERIA.md §9), and every plant's change
  carries over unchanged.

**What it changes:** rates only, so that each family differs from its registered world by a
factor of at least 2 in one group of CRITERIA.md §9's first-run rule (FACTORS):
- A and C: every export's k_E × 2.5, the template's newcomer rate with it, so k_E / k_f moves
  by 2.5;
- D: the chain's k_I × 2.5, so k_I c_T M_pol τ moves by 2.5. D has no export.
Each changed rate's `stated` records its factor. groups() forms every group the rule names that a
family has, and ratios() each group's invented over registered value, recorded beside the file.

python -m validation.gene_regulation.fr38_v3.invented OUT_FOLDER [--inputs FILE]: writes
OUT_FOLDER/invented_inputs.json and its group ratios, invented_ratios.json.
"""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

from validation.gene_regulation.fr38_v3 import worlds

FACTORS = {"A": {"exports": 2.5}, "C": {"exports": 2.5}, "D": {"k_I": 2.5}}
NOTE = "the builder's invented inputs (fr38_v3/invented.py): never a registered world"


def _scaled(rate, factor):
    return {"stated": f"{factor!r} × ({rate['stated']})", "value": rate["value"] * factor}


def invented(registered):
    """The invented file (module docstring) from the registered one."""
    out = copy.deepcopy(registered)
    out["governs"] = NOTE
    for family, change in FACTORS.items():
        b = out["families"][family]
        if "exports" in change:
            f = change["exports"]
            for export in b["exports"]:
                b["exports"][export]["k_E_per_s"] = _scaled(b["exports"][export]["k_E_per_s"], f)
                for t in b["templates"].values():
                    if export in t["rates"]:
                        t["rates"][export] = _scaled(t["rates"][export], f)
        if "k_I" in change:
            f = change["k_I"]
            for chain in b["chains"].values():
                chain["k_I_per_mM_s"] = chain["k_I_per_mM_s"] * f
                for t in b["templates"].values():
                    if chain["id"] in t["rates"]:
                        t["rates"][chain["id"]] = _scaled(t["rates"][chain["id"]], f)
    return out


def groups(inputs, family):
    """CRITERIA.md §9's groups the family has, by producer: {name: value}. k_f is the producer's
    durable row's summed loss rate at its cell."""
    b = inputs["families"][family]
    copy_fmol = float(inputs["constants"]["copy_fmol"])
    out = {}
    for chain in b["chains"].values():
        cell, durable = chain["cell"], chain["release"]["fates"]["durable"]
        k_f = sum(
            d["k_per_s"]["value"]
            for d in b["degradations"].values()
            if d["row"] == durable and d["place"] == cell
        )
        tag = chain["id"]
        tau = chain["release"]["dwell_s"]
        out[f"tau k_f ({tag})"] = tau * k_f
        V_c = b["places"][cell]["volume_pL"]
        c_T = chain["template_copies"] * copy_fmol / V_c
        M_pol = b["pools"][chain["pool"]]["machines_copies"] * copy_fmol / V_c
        out[f"k_I c_T M_pol tau ({tag})"] = chain["k_I_per_mM_s"] * c_T * M_pol * tau
        for name, w in b["windows"].items():
            out[f"(t2 - t1) k_f ({tag}, {name})"] = (w["to_s"] - w["from_s"]) * k_f
        for r in b["replacements"]:
            if r["slot"] == cell:
                out[f"t_e k_f ({tag})"] = r["time_s"] * k_f
        for e, x in b["exports"].items():
            if x["cell"] == cell:
                out[f"k_E / k_f ({e})"] = x["k_E_per_s"]["value"] / k_f
                out[f"V_o / V_c ({e})"] = b["places"][x["node"]]["volume_pL"] / V_c
                if "N" not in x["coupling"]:  # A weak coupling: a at the start, |a|.
                    (gone,) = [r for r, nu in x["coupling"].items() if nu < 0]
                    (made,) = [r for r, nu in x["coupling"].items() if nu > 0]
                    s = b["species"]
                    a = (
                        s[made]["standard_mu_RT"]
                        - s[gone]["standard_mu_RT"]
                        + math.log(
                            b["starts"][cell][made]["fmol"] / b["starts"][cell][gone]["fmol"]
                        )
                    )
                    out[f"|a| ({e})"] = abs(a)
        for d, x in b["outside_degradations"].items():
            out[f"k_o / k_f ({d}, {tag})"] = x["k_per_s"]["value"] / k_f
    return out


def ratios(registered, made):
    """Each family's groups, invented over registered, and the largest departure's factor."""
    out = {}
    for family in registered["families"]:
        g0, g1 = groups(registered, family), groups(made, family)
        rows = {k: g1[k] / g0[k] for k in g0 if g0[k] != 0.0}
        largest = max(rows.values(), key=lambda r: max(r, 1 / r))
        out[family] = dict(
            ratios=rows,
            largest_factor=max(largest, 1 / largest),
            meets_the_rule=max(largest, 1 / largest) >= 2.0,
        )
    return out


def write(folder, inputs_path=None):
    """invented_inputs.json and invented_ratios.json in FOLDER; returns (path, sha256)."""
    registered, path, sha = worlds.load(inputs_path)
    made = invented(registered)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(made, indent=1, sort_keys=False) + "\n").encode()
    target = folder / "invented_inputs.json"
    target.write_bytes(data)
    rec = dict(
        registered=str(path),
        registered_sha256=sha,
        invented=str(target),
        invented_sha256=hashlib.sha256(data).hexdigest(),
        factors=FACTORS,
        families=ratios(registered, made),
    )
    if not all(f["meets_the_rule"] for f in rec["families"].values()):
        raise ValueError(f"a family meets no group of the first-run rule: {rec['families']}")
    (folder / "invented_ratios.json").write_text(json.dumps(rec, indent=1) + "\n")
    return target, rec["invented_sha256"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out")
    parser.add_argument("--inputs", default=None)
    args = parser.parse_args(argv)
    print(*write(args.out, args.inputs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
