"""Write the Laws library's list from the engine's declarations manifest.

The list is data/laws/pieces.json, held to schema/LAWS_LIBRARY.md (cells.visualizer.laws@2).
What a piece is, which model holds it and where it is declared are read from the manifest
alone (data/engine/declarations.json, cells.declarations@3, whose format is the engine's page
docs/library/DECLARATIONS_FORMAT.md). Nothing of the engine's source is read, imported or run.

Each piece and model of the manifest is carried unchanged under `declared`; the list adds only
the viewer's layer (data/laws/overlay.json): the family each piece is shelved in, by its
interface and an operator's parts of the step; the models' short names and their Engine view
boxes; the laws design notes name and the manifest does not list. A piece's Engine view box is
the map's own (data/architecture/overlay.json, its components' path globs), matched to the
piece's `module_path`, and carries no level.

The reader refuses a manifest of another major of `cells.declarations`, one whose tree was not
clean (`dirty` not false), and one whose revision is not a full Git revision.

How a piece stands is the engine's to state: the manifest's `status` and `status_source`, carried
unchanged under `declared`, and, where the engine's standing file is there (data/engine/standing.json,
`cells.standing_manifest@1`, written in the same step as the manifest and copied beside it), that
file whole, carried unchanged under `standing` for the page's one resolver
(src/lenses/laws_standing.js). The reader refuses a file of another format or major, one whose
revision is not whole or whose tree was not clean, and one whose `pieces` or `models` name an ID the
manifest does not declare as such; a revision other than the manifest's, and a top-level key it
does not read, are said and carried. Without the file the list has no `standing`, as before.

Each piece and model's page in the engine's library is read by git in the engine's checkout at the
manifest's revision, by the format page's rule (docs/library/DECLARATIONS_FORMAT.md, "The ID rule"
and "Pages: `doc`"): an ID `namespace.name@major` has its page at
`docs/library/<namespace>/<section>/<name>@<major>.md`, the section `laws`, `kinds`, `operators` or
`models` as the manifest's `piece` says, and a piece outside the `cells` package has none. Where the
page is there at that revision, the entry gains `page`: its path and its "In one sentence" line as
written; where it is not, nothing. The reader refuses a checkout that does not hold the manifest's
revision, since the pages could not be read at it.

    python3 tools/extract_laws.py [--manifest data/engine/declarations.json] [--overlay data/laws/overlay.json]
                                  [--architecture data/architecture/overlay.json] [--standing data/engine/standing.json]
                                  [--repo the engine's checkout] [--out data/laws/pieces.json | -]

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
FORMAT = "cells.visualizer.laws@2"
OVERLAY = "cells.visualizer.laws_overlay@2"
MANIFEST = "cells.declarations"
MAJOR = 3
REVISION = re.compile(r"^[0-9a-f]{40}$")
ID = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*@[0-9]+$")


class Refused(Exception):
    """A manifest or an overlay the reader will not read."""


def namespaced(identifier):
    """D185: a bare ID is in the cells namespace (the format page, "The ID rule")."""
    return identifier if "." in identifier.split("@")[0] else f"cells.{identifier}"


def check_manifest(manifest):
    kind = manifest.get("kind")
    match = re.fullmatch(rf"{re.escape(MANIFEST)}@([0-9]+)", str(kind))
    if not match:
        raise Refused(f"not a {MANIFEST} manifest: kind is {kind!r}")
    if int(match.group(1)) != MAJOR:
        raise Refused(f"{kind} is another major than {MANIFEST}@{MAJOR}, the one this reader knows")
    if manifest.get("dirty") is not False:
        raise Refused(f"the manifest's tree was not clean (dirty is {manifest.get('dirty')!r})")
    if not REVISION.match(str(manifest.get("revision"))):
        raise Refused(f"the manifest's revision is not a full Git revision: {manifest.get('revision')!r}")
    for key in ("pieces", "models", "not_extracted",):
        if not isinstance(manifest.get(key), list):
            raise Refused(f"the manifest has no list {key}")


# ---------------------------------------------------------------- the Engine view's boxes


def glob_regex(pattern):
    """A path glob where * stays inside one directory and ** crosses directories (the map's extractor's rule)."""
    out, index = [], 0
    while index < len(pattern):
        if pattern.startswith("**/", index):
            out.append("(?:.*/)?")
            index += 3
        elif pattern.startswith("**", index):
            out.append(".*")
            index += 2
        elif pattern[index] == "*":
            out.append("[^/]*")
            index += 1
        elif pattern[index] == "?":
            out.append("[^/]")
            index += 1
        else:
            out.append(re.escape(pattern[index]))
            index += 1
    return re.compile("^" + "".join(out) + "$")


class Boxes:
    """The Engine view's boxes (the map's overlay components), matched to a file: the first that matches, never the catch-all."""

    def __init__(self, architecture):
        self.components = [(component, [glob_regex(pattern) for pattern in component.get("match", [])]) for component in architecture.get("components", []) if component.get("match")]
        self.labels = {component["id"]: component["label"] for component in architecture.get("components", [])}

    def of(self, path):
        if not path:
            return None
        for component, patterns in self.components:
            if not component.get("catch_all") and any(pattern.match(path) for pattern in patterns):
                return {"id": component["id"], "label": component["label"]}
        return None

    def named(self, ids):
        return [{"id": box, "label": self.labels[box]} for box in ids if box in self.labels]


# ---------------------------------------------------------------- the list


def family_of(piece, families):
    """The first family whose match the piece meets: its piece type, its interface, an operator's parts."""
    for family in families:
        match = family.get("match")
        if not match:
            continue
        if match.get("piece") and match["piece"] != piece["piece"]:
            continue
        if "interface" in match and match["interface"] != piece["interface"]:
            continue
        if "interfaces" in match and piece["interface"] not in match["interfaces"]:
            continue
        if "parts" in match and list((piece.get("fields") or {}).get("parts") or []) != list(match["parts"]):
            continue
        return family["id"]
    raise Refused(f"{piece['id']}: no family of the overlay takes a {piece['piece']} of {piece['interface']}")


STANDING = "cells.standing_manifest"
STANDING_MAJOR = 1


def check_standing(standing, manifest):
    """The standing file as the engine writes it beside the manifest: its format and major, the manifest's revision, a clean
    tree, and maps `pieces` and `models` whose IDs the manifest declares as such. Any other key is carried, and named."""
    match = re.fullmatch(rf"{re.escape(STANDING)}@([0-9]+)", str(standing.get("format")))
    if not match or int(match.group(1)) != STANDING_MAJOR:
        raise Refused(f"the standing file is not {STANDING}@{STANDING_MAJOR}: format is {standing.get('format')!r}")
    if not REVISION.match(str(standing.get("revision"))):
        raise Refused(f"the standing file's revision is not a full Git revision: {standing.get('revision')!r}")
    if standing.get("dirty") is not False:
        raise Refused(f"the standing file's tree was not clean (dirty is {standing.get('dirty')!r})")
    if standing.get("revision") != manifest["revision"]:
        print(f"note: the standing file is at {standing['revision'][:8]} and the manifest at {manifest['revision'][:8]}: the page says both", file=sys.stderr)
    for key, kind in (("pieces", "piece"), ("models", "model")):
        entries = standing.get(key, {})
        if not isinstance(entries, dict):
            raise Refused(f"the standing file's {key} is not a map from an ID to an entry")
        declared = {item[name] for item in manifest[key] for name in ("id", "declared_id") if item.get(name)}
        for identifier in entries:
            if identifier not in declared:
                raise Refused(f"the standing file names {identifier!r} among its {key}, which the manifest does not declare as a {kind}")
    unread = sorted(set(standing) - {"format", "revision", "dirty", "origin", "status_vocabulary", "pieces", "models"})
    if unread:
        print(f"note: the standing file's top-level keys {', '.join(unread)} are carried and not read", file=sys.stderr)
    return standing


SECTIONS = {"law": "laws", "kind": "kinds", "operator": "operators"}
SENTENCE = re.compile(r"^\*\*In one sentence:\*\*\s*(.+?)\s*$")


class Pages:
    """The engine's pages, read by git in its checkout at the manifest's revision, by the format page's rule."""

    def __init__(self, repo, revision):
        self.repo, self.revision = Path(repo), revision
        if subprocess.run(["git", "-C", str(self.repo), "cat-file", "-e", f"{revision}^{{commit}}"], capture_output=True).returncode != 0:
            raise Refused(f"the manifest's revision {revision[:8]} is not in the checkout read: its pages cannot be read at it")
        listed = subprocess.run(["git", "-C", str(self.repo), "ls-tree", "-r", "--name-only", revision, "--", "docs/library/"], capture_output=True, text=True)
        self.files = set(listed.stdout.splitlines())

    @staticmethod
    def path_of(identifier, section):
        """`namespace.name@major` -> docs/library/<namespace>/<section>/<name>@<major>.md (the format page's ID rule and its pages)."""
        namespace, _, rest = str(identifier).partition(".")
        return f"docs/library/{namespace}/{section}/{rest}.md" if namespace and rest else None

    def page(self, item, section):
        """Its page where it is there at the revision: the path and the "In one sentence" line as written; else None."""
        if section != "models" and not item.get("module_path"):
            return None  # a piece outside the cells package has no page (the format page, `doc`)
        path = self.path_of(item["id"], section)
        if path not in self.files:
            return None
        text = subprocess.run(["git", "-C", str(self.repo), "show", f"{self.revision}:{path}"], capture_output=True, text=True).stdout
        sentence = next((match.group(1) for match in map(SENTENCE.match, text.splitlines()) if match), None)
        return {"path": path, "sentence": sentence}


def build(manifest, overlay, architecture, viewer_ids, standing=None, pages=None):
    check_manifest(manifest)
    if overlay.get("format") != OVERLAY:
        raise Refused(f"the overlay is not {OVERLAY}")
    if viewer_ids["revision"] != manifest["revision"]:
        raise Refused("the identifier moves and declarations are from different revisions")
    boxes = Boxes(architecture)
    by_id = {piece["id"]: piece for piece in manifest["pieces"]}
    declared = set(by_id) | {model["id"] for model in manifest["models"]}
    documented_reads = overlay.get("documented_reads", {})
    for reader, reads in documented_reads.items():
        recorded = (by_id.get(reader, {}).get("fields") or {}).get("reads")
        for target, text in reads.items():
            if target == reader or target not in by_id or not isinstance(recorded, list) or text not in recorded:
                raise Refused(f"{reader}: the documented read of {target} is missing from its declaration")
    pieces = []
    for piece in manifest["pieces"]:
        entry = {"id": piece["declared_id"], "family": family_of(piece, overlay["families"]), "where": "declared", "box": boxes.of(piece.get("module_path")), "declared": piece}
        if pages and (page := pages.page(piece, SECTIONS.get(piece["piece"], f"{piece['piece']}s"))):
            entry["page"] = page
        if reads := documented_reads.get(piece["id"]):
            entry["documented_reads"] = [{"name": by_id[target]["declared_id"], "note": text} for target, text in reads.items()]
        pieces.append(entry)
    for item in overlay["designed"]:
        if not ID.match(item["id"]):
            raise Refused(f"a design note's piece has no ID: {item['id']!r}")
        if viewer_ids["aliases"].get(item["id"], namespaced(item["id"])) in declared:
            raise Refused(f"{item['id']} is named in a design note and declared: it is a declared piece now")
        pieces.append({"id": item["id"], "family": item["family"], "where": "design", "box": None, "declared": None, "kind": item["kind"], "named_in": item["named_in"]})
    used = {piece["family"] for piece in pieces}
    families = [{key: family[key] for key in ("id", "label", "short", "shelf", "description") if key in family} for family in overlay["families"] if family["id"] in used]
    shelves_used = {family["shelf"] for family in families}
    shelves = [shelf for shelf in overlay["shelves"] if shelf["id"] in shelves_used]
    models = []
    for model in manifest["models"]:
        words = overlay["models"].get(model["declared_id"], {})
        entry = {"id": model["declared_id"], "short": words.get("short"), "boxes": boxes.named(words.get("boxes", [])), "declared": model}
        if pages and (page := pages.page(model, "models")):
            entry["page"] = page
        models.append(entry)
    revision = manifest["revision"]
    counts = {
        "pieces": len(manifest["pieces"]),
        "by_piece": dict(sorted(Counter(piece["piece"] for piece in manifest["pieces"]).items())),
        "by_interface": dict(sorted(Counter(piece["interface"] for piece in manifest["pieces"]).items())),
        "by_family": {family["id"]: sum(piece["family"] == family["id"] for piece in pieces) for family in families},
        "models": dict(Counter(model["type"] for model in manifest["models"])),
        "designed": len(overlay["designed"]),
        "not_extracted": len(manifest["not_extracted"]),
    }
    out = {
        "format": FORMAT,
        "stamp": {
            "generator": "visualizer/tools/extract_laws.py",
            "read": f"Read from the engine's declarations at main {revision[:8]}",
            "manifest": {"path": "data/engine/declarations.json", "kind": manifest["kind"], "revision": revision, "short": revision[:8], "dirty": manifest["dirty"], "origin": manifest.get("origin")},
            "overlay_as_of": overlay["as_of"],
            "boxes": "data/architecture/overlay.json: the Engine view's components, matched to each piece's module_path",
            **({"pages": {"read": f"The engine's pages, read by git at the manifest's revision, main {revision[:8]}", "revision": revision,
                          "pieces": sum("page" in piece for piece in pieces), "models": sum("page" in model for model in models)}} if pages else {}),
        },
        "shelves": shelves,
        "families": families,
        "pieces": pieces,
        "models": models,
        "not_extracted": manifest["not_extracted"],
        "viewer_ids": viewer_ids,
        "counts": counts,
    }
    if standing is not None:
        out["standing"] = check_standing(standing, manifest)
    return out


def refresh_aliases(viewer_ids, moves, revision):
    if moves.get("kind") != "cells.id_moves.map@1" or moves.get("final") is not True:
        raise Refused("the identifier table must be a final cells.id_moves.map@1")
    aliases = {}
    for row in moves["rows"]:
        for old in row["old"]:
            if aliases.setdefault(old, row["new"]) != row["new"]:
                raise Refused(f"the identifier table gives {old} two destinations")
    return {**viewer_ids, "revision": revision, "aliases": dict(sorted(aliases.items()))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", default=str(ROOT / "data" / "engine" / "declarations.json"))
    parser.add_argument("--overlay", default=str(ROOT / "data" / "laws" / "overlay.json"))
    parser.add_argument("--viewer-ids", default=str(ROOT / "data" / "engine" / "viewer-ids.json"))
    parser.add_argument("--rename-map", help="refresh the viewer IDs from scripts/moves/id-rename-map.json at the manifest revision")
    parser.add_argument("--architecture", default=str(ROOT / "data" / "architecture" / "overlay.json"))
    parser.add_argument("--standing", default=str(ROOT / "data" / "engine" / "standing.json"), help="the engine's standing file (cells.standing_manifest@1), read where it is there")
    parser.add_argument("--repo", default=str(ROOT.parent), help="the engine's checkout whose pages are read, by git at the manifest's revision")
    parser.add_argument("--out", default=str(ROOT / "data" / "laws" / "pieces.json"), help="the list to write, or - for standard output")
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(Path(args.manifest).read_text())
        ids_path = Path(args.viewer_ids)
        viewer_ids = json.loads(ids_path.read_text())
        if args.rename_map:
            viewer_ids = refresh_aliases(viewer_ids, json.loads(Path(args.rename_map).read_text()), manifest["revision"])
        standing_path = Path(args.standing)
        standing = json.loads(standing_path.read_text()) if standing_path.is_file() else None
        data = build(manifest, json.loads(Path(args.overlay).read_text()), json.loads(Path(args.architecture).read_text()), viewer_ids, standing, Pages(args.repo, manifest["revision"]))
        if args.rename_map:
            ids_path.write_text(json.dumps(viewer_ids, indent=2, ensure_ascii=False) + "\n")
    except Refused as refused:
        print(f"refused: {refused}", file=sys.stderr)
        return 2
    text = json.dumps(data, indent=1, ensure_ascii=False) + "\n"
    if args.out == "-":
        sys.stdout.write(text)
    else:
        Path(args.out).write_text(text)
        counts = data["counts"]
        pages = data["stamp"].get("pages", {})
        print(f"{counts['pieces']} declared pieces ({', '.join(f'{n} {k}s' for k, n in counts['by_piece'].items())}), {len(data['models'])} models, "
              f"{counts['designed']} named in a design note; pages for {pages.get('pieces', 0)} pieces and {pages.get('models', 0)} models; {data['stamp']['read']} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
