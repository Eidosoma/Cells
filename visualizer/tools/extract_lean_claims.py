"""Write the Lean project's claims as the Laws library reads them, from the project's own index.

The Lean proofs project keeps its claims about the engine's pieces in lean/claims.json, its index
(its own schema, lean/claims.schema.json; its README says how it is read). This tool reads that
index in a checkout of the repository and writes the file the page reads (data/laws/claims.json,
cells.visualizer.lean_claims@1, held to schema/LAWS_LIBRARY.md, "The Lean project's claims"):

    for each claim  its ID, title and topic, the IDs it names in formal.about as written, its
                    three statuses (formal, numerical, biology) as written, each of its numerical
                    comparisons with its own engine and record revisions and the laws and operators
                    it ran, its recorded numerical result (numerical.result) whole and verbatim,
                    character for character as the index holds it, or null where it holds none,
                    what the index holds of
                    its biological evidence (the quantity, the finding, each cited work with its DOI
                    or address, its stated uncertainty and its assessment, and how many paired
                    comparisons it has), and its page's path, lean/claims/<id>.md
    as a whole      the lookup from each ID that formal.about names to the claims that name it;
                    the totals counted by distinct claim ID, as the Lean project counts them; the
                    revision the index was read at, and the revision its registry says it was read
                    at, or null where the registry records none

The join to the engine's pieces is formal.about alone, by the full ID as written: never a
comparison's list of the pieces it exercised, for taking part in a comparison says nothing of
which piece gave which value (the recorded result says that, in the Lean project's words). The file
does not read the engine's declarations: which named IDs are pieces of the manifest is decided
by the page against its own Laws library, so the file is made again only when lean/ moves.

The revision is that of the newest commit that changed lean/ in the checkout, whose lean/ is
the checkout's own (the tool checks that the two trees are one and that lean/ has no change
that is not committed): so the same lean/ gives the same bytes, whatever was committed after it.
The page says that revision, never that the claims are the newest.

--at REVISION makes the file from lean/ as Git holds it at that revision (the newest commit at or
before it that changed lean/), whatever the checkout holds now: the test holds the committed file
to a make at its own stamp, so a landing of the Lean project that moves lean/ stops no one.
--check makes the file at its stamp and compares it with the committed file (exit status 1 where
they differ), then says whether lean/ has moved since, from which revision to which (exit status
0 either way: the file is made again at each refresh of the engine's data, in the same step as
the manifest).

The tool refuses (exit status 2, nothing written) a checkout with no lean/claims.json, an index
of another version than 1, a lean/ with changes not committed, a claim listed twice, a claim
with no page, and a comparison a claim names that the index does not hold.

    python3 -I tools/extract_lean_claims.py [--repo PATH] [--at REVISION] [--out data/laws/claims.json | -]
    python3 -I tools/extract_lean_claims.py --check [--repo PATH] [--out data/laws/claims.json]

Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FORMAT = "cells.visualizer.lean_claims@1"
INDEX_VERSION = 1
REVISION = re.compile(r"^[0-9a-f]{40}$")
# What the file keeps of each cited work: the work, where it is found, and what the index states of its limits and its outcome.
EVIDENCE_KEYS = ("citation", "doi", "url", "uncertainty", "assessment")


class Refused(Exception):
    """An index or a checkout the tool will not read."""


def git(repo, *args):
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if done.returncode != 0:
        raise Refused(f"git {' '.join(args)} failed in the checkout: {done.stderr.strip() or done.returncode}")
    return done.stdout.strip()


def read_revision(repo):
    """The newest commit that changed lean/, checked to hold the checkout's own lean/ with nothing uncommitted."""
    if git(repo, "status", "--porcelain", "--untracked-files=all", "--", "lean"):
        raise Refused("lean/ has changes that are not committed: the index is read only as a commit holds it")
    revision = git(repo, "log", "-1", "--format=%H", "--", "lean")
    if not REVISION.match(revision):
        raise Refused("no commit of the checkout changed lean/")
    if git(repo, "rev-parse", f"{revision}:lean") != git(repo, "rev-parse", "HEAD:lean"):
        raise Refused(f"lean/ at {revision[:8]}, the newest commit that changed it, is not the checkout's lean/")
    return revision


def registry_stamp(registry):
    """What lean/registry.json says of the revision it was read at: its `revision` and `dirty`, or null where it records none."""
    revision = registry.get("revision") if isinstance(registry, dict) else None
    dirty = registry.get("dirty") if isinstance(registry, dict) else None
    return {"path": "lean/registry.json", "revision": revision if isinstance(revision, str) and revision else None, "dirty": dirty if isinstance(dirty, bool) else None}


def biology_of(biology):
    """What the index holds of a claim's biological evidence, in its own words: nothing is added."""
    out = {"status": biology["status"], "observable": biology.get("observable"), "unit": biology.get("unit")}
    if biology.get("finding"):
        out["finding"] = biology["finding"]
    out["evidence"] = [{key: item[key] for key in EVIDENCE_KEYS if item.get(key)} for item in biology.get("evidence") or []]
    out["pairs"] = len(biology.get("pairs") or [])
    return out


def build(index, registry, revision, pages):
    if index.get("version") != INDEX_VERSION:
        raise Refused(f"the index is version {index.get('version')!r}, not {INDEX_VERSION}, the one this tool knows")
    comparisons = index.get("comparisons") or {}
    claims, seen = [], set()
    named = {}
    for claim in index.get("claims") or []:
        identifier = claim["id"]
        if identifier in seen:
            raise Refused(f"{identifier} is listed twice")
        seen.add(identifier)
        page = f"lean/claims/{identifier}.md"
        if page not in pages:
            raise Refused(f"{identifier} has no page {page}")
        formal, numerical = claim["formal"], claim["numerical"]
        about = list(formal.get("about") or [])
        for name in dict.fromkeys(about):
            named.setdefault(name, []).append(identifier)
        compared = []
        for key in numerical.get("comparisons") or []:
            if key not in comparisons:
                raise Refused(f"{identifier} names a comparison the index does not hold: {key}")
            entry = comparisons[key]
            # The pieces it ran (its laws and operators, as the index lists them): taking part is not a finding about a piece.
            ran = list(dict.fromkeys([*(entry.get("laws") or []), *(entry.get("operators") or [])]))
            compared.append({"id": key, "kind": entry.get("kind"), "engine_revision": entry.get("engine_revision"), "record_revision": entry.get("record_revision"), "pieces": ran})
        # The recorded result, whole and as written: never stripped, shortened or put in other words.
        result = numerical.get("result")
        claims.append({
            "id": identifier,
            "title": claim["title"],
            "category": claim.get("category"),
            "about": about,
            "formal": formal["status"],
            "numerical": numerical["status"],
            "comparisons": compared,
            "result": result if isinstance(result, str) and result else None,
            "biology": biology_of(claim["biology"]),
            "page": page,
        })
    # The totals as the Lean project counts them: each claim once, by its ID, whatever it names.
    totals = {
        "claims": len(claims),
        "formal": dict(sorted(Counter(claim["formal"] for claim in claims).items())),
        "numerical": dict(sorted(Counter(claim["numerical"] for claim in claims).items())),
        "biology": dict(sorted(Counter(claim["biology"]["status"] for claim in claims).items())),
        "naming_no_id": sum(not claim["about"] for claim in claims),
        "ids_named": len(named),
    }
    return {
        "format": FORMAT,
        "stamp": {
            "generator": "visualizer/tools/extract_lean_claims.py",
            "read": f"Read from the Lean project's index at {revision[:8]}",
            "index": {"path": "lean/claims.json", "version": index["version"], "revision": revision, "short": revision[:8], "dirty": False, "commit": "the newest commit that changed lean/ in the checkout it was made in"},
            "registry": registry_stamp(registry),
        },
        "categories": index.get("categories") or {},
        "totals": totals,
        "named": dict(sorted(named.items())),
        "claims": claims,
    }


def dumps(data):
    """The file's text: its head as JSON, then one line a claim and one line an ID of the lookup, so that a change reads as lines."""
    lines = ["{"]
    keys = list(data)
    for position, key in enumerate(keys):
        comma = "," if position < len(keys) - 1 else ""
        value = data[key]
        if key == "claims":
            body = ",\n".join("  " + json.dumps(claim, ensure_ascii=False, separators=(",", ":")) for claim in value)
            lines.append(f' "claims": [\n{body}\n ]{comma}')
        elif key == "named":
            body = ",\n".join(f"  {json.dumps(name)}: {json.dumps(ids, separators=(',', ':'))}" for name, ids in value.items())
            lines.append(f' "named": {{\n{body}\n }}{comma}')
        else:
            lines.append(f" {json.dumps(key)}: {json.dumps(value, ensure_ascii=False, separators=(',', ':'))}{comma}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def make(repo):
    lean = Path(repo) / "lean"
    if not (lean / "claims.json").is_file():
        raise Refused("the checkout has no lean/claims.json")
    revision = read_revision(repo)
    index = json.loads((lean / "claims.json").read_text(encoding="utf-8"))
    registry_path = lean / "registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.is_file() else None
    pages = {f"lean/claims/{path.name}" for path in (lean / "claims").glob("*.md")}
    return build(index, registry, revision, pages)


def make_at(repo, at):
    """The file made from lean/ as Git holds it at a revision: the newest commit at or before it that changed lean/."""
    revision = git(repo, "log", "-1", "--format=%H", at, "--", "lean")
    if not REVISION.match(revision):
        raise Refused(f"no commit at or before {at} changed lean/")
    index = json.loads(git(repo, "show", f"{revision}:lean/claims.json"))
    listed = set(git(repo, "ls-tree", "--name-only", revision, "lean/").splitlines())
    registry = json.loads(git(repo, "show", f"{revision}:lean/registry.json")) if "lean/registry.json" in listed else None
    pages = {name for name in git(repo, "ls-tree", "--name-only", revision, "lean/claims/").splitlines() if name.endswith(".md")}
    return build(index, registry, revision, pages)


def check(repo, path):
    """The committed file against a make at its own stamp; then whether lean/ has moved since. Returns the exit status."""
    text = Path(path).read_text(encoding="utf-8")
    stamp = json.loads(text)["stamp"]["index"]["revision"]
    made = dumps(make_at(repo, stamp))
    if made != text:
        print(f"{path} is not the make of lean/ at {stamp[:8]}, its stamp: make it again", file=sys.stderr)
        return 1
    newest = git(repo, "log", "-1", "--format=%H", "--", "lean")
    later = subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", stamp, newest], capture_output=True).returncode == 0
    if newest != stamp and later:
        print(f"the file is the make of lean/ at {stamp[:8]}, its stamp; lean/ has moved since, from {stamp[:8]} to {newest[:8]}: it is made again at the next refresh of the engine's data")
    elif newest != stamp:
        print(f"the file is the make of lean/ at {stamp[:8]}, its stamp; lean/ here was last changed at {newest[:8]}, which does not come after it")
    else:
        print(f"the file is the make of lean/ at {stamp[:8]}, the newest commit that changed lean/ here")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", default=str(ROOT.parent), help="the checkout whose lean/ is read (the one this tool is in, unless given)")
    parser.add_argument("--out", default=str(ROOT / "data" / "laws" / "claims.json"), help="the file to write, or - for standard output")
    parser.add_argument("--at", help="make it from lean/ as Git holds it at this revision")
    parser.add_argument("--check", action="store_true", help="hold the file to a make at its stamp, and say whether lean/ has moved since")
    args = parser.parse_args(argv)
    try:
        if args.check:
            return check(args.repo, args.out)
        data = make_at(args.repo, args.at) if args.at else make(args.repo)
    except Refused as refused:
        print(f"refused: {refused}", file=sys.stderr)
        return 2
    text = dumps(data)
    if args.out == "-":
        sys.stdout.write(text)
    else:
        Path(args.out).write_text(text, encoding="utf-8")
        totals = data["totals"]
        print(f"{totals['claims']} claims ({', '.join(f'{n} {k}' for k, n in totals['formal'].items())}; numerical {', '.join(f'{n} {k}' for k, n in totals['numerical'].items())}); "
              f"{totals['ids_named']} IDs named; {data['stamp']['read']} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
