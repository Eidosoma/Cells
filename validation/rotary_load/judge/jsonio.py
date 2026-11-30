"""JSON for the judge: every occurrence of a repeated key kept, NaN and Infinity read as values.

TABLE.md section 1: a file with a duplicate key at any level is refused (the reader uses a pairs hook), and
CRITERIA.md section 4: an entry that a repeated key reaches is formed from every occurrence. JObj keeps the
first occurrence as the dict's value and every occurrence in `dups`; `variants` enumerates the resolved
structures, one per choice of occurrence, so that every occurrence is judged.
"""

import hashlib
import itertools
import json
import re


class JObj(dict):
    """A JSON object; `dups` maps each repeated key to the list of all its values, in order."""

    def __init__(self, pairs=()):
        dict.__init__(self)
        self.dups = None
        for k, v in pairs:
            if dict.__contains__(self, k):
                if self.dups is None:
                    self.dups = {}
                if k not in self.dups:
                    self.dups[k] = [dict.__getitem__(self, k)]
                self.dups[k].append(v)
            else:
                dict.__setitem__(self, k, v)


class ParseResult:
    def __init__(self, obj=None, error=None, has_dups=False):
        self.obj = obj
        self.error = error
        self.has_dups = has_dups

    @property
    def ok(self):
        return self.error is None


def parse_bytes(raw, parse_float=None):
    """Parse JSON bytes. Returns ParseResult; error is a string when the file does not parse."""
    found = []

    def hook(pairs):
        o = JObj(pairs)
        if o.dups:
            found.append(True)
        return o

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return ParseResult(error="not utf-8: %s" % exc)
    try:
        if parse_float is None:
            obj = json.loads(text, object_pairs_hook=hook)
        else:
            obj = json.loads(text, object_pairs_hook=hook, parse_float=parse_float)
    except (ValueError, RecursionError) as exc:
        return ParseResult(error="does not parse: %s" % exc)
    return ParseResult(obj=obj, has_dups=bool(found))


def parse_file(path, parse_float=None):
    with open(path, "rb") as fh:
        raw = fh.read()
    return raw, parse_bytes(raw, parse_float=parse_float)


def sha256_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path):
    with open(path, "rb") as fh:
        return sha256_bytes(fh.read())


EMPTY_SHA256 = sha256_bytes(b"")  # an empty file's sha256, computed (no literal hash in code)

_SUMS_LINE = re.compile(r"^([0-9a-f]{64})  (\S(?:.*\S)?)$")
SUMS_LINE = _SUMS_LINE  # one line of SHA256SUMS' text form: 64 lowercase hex, two spaces, a path
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")


def parse_sha256sums(raw):
    """SHA256SUMS: one line per file, 64 lowercase hex digits, two spaces, the name. Returns
    ({name: [sha, ...]}, [malformed lines])."""
    out, bad = {}, []
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return {}, ["not utf-8"]
    for line in text.splitlines():
        if not line.strip():
            continue
        m = _SUMS_LINE.match(line)
        if not m:
            bad.append(line)
            continue
        out.setdefault(m.group(2), []).append(m.group(1))
    return out, bad


def _dup_sites(o, acc):
    if isinstance(o, JObj):
        if o.dups:
            for k, vals in o.dups.items():
                acc.append((o, k, len(vals)))
                for v in vals:
                    _dup_sites(v, acc)
        for k, v in dict.items(o):
            if o.dups and k in o.dups:
                continue
            _dup_sites(v, acc)
    elif isinstance(o, list):
        for v in o:
            _dup_sites(v, acc)


def _materialize(o, sel):
    if isinstance(o, JObj):
        out = {}
        for k in dict.keys(o):
            if o.dups and k in o.dups:
                i = sel.get((id(o), k), 0)
                out[k] = _materialize(o.dups[k][i], sel)
            else:
                out[k] = _materialize(dict.__getitem__(o, k), sel)
        return out
    if isinstance(o, dict):
        return {k: _materialize(v, sel) for k, v in o.items()}
    if isinstance(o, list):
        return [_materialize(v, sel) for v in o]
    return o


def variants(o, limit=64):
    """Every resolved structure of a parsed document: the product of the repeated keys' occurrences when it
    has at most `limit` members; otherwise the first-occurrence structure and each occurrence alone."""
    sites = []
    _dup_sites(o, sites)
    if not sites:
        return [_materialize(o, {})]
    total = 1
    for _, _, n in sites:
        total *= n
    if total <= limit:
        combos = list(itertools.product(*[range(n) for _, _, n in sites]))
    else:
        combos = [tuple(0 for _ in sites)]
        for i, (_, _, n) in enumerate(sites):
            for j in range(1, n):
                c = [0] * len(sites)
                c[i] = j
                combos.append(tuple(c))
    out = []
    for combo in combos:
        sel = {(id(node), k): idx for (node, k, _), idx in zip(sites, combo)}
        out.append(_materialize(o, sel))
    return out


def dup_keys(o, path=""):
    """The repeated keys of a parsed document, each with its path ("a.b"), in document order."""
    out = []
    if isinstance(o, JObj):
        for k in dict.keys(o):
            p = "%s.%s" % (path, k) if path else k
            if o.dups and k in o.dups:
                out.append(p)
                for v in o.dups[k]:
                    out.extend(dup_keys(v, p))
            else:
                out.extend(dup_keys(dict.__getitem__(o, k), p))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            out.extend(dup_keys(v, "%s[%d]" % (path, i)))
    return out


def plain(o):
    """A parsed document without its JObj wrappers (first occurrence of a repeated key)."""
    return _materialize(o, {})


def dumps_record(obj):
    """The judge's own files: sorted keys, fixed separators, a final newline."""
    return (json.dumps(obj, sort_keys=True, indent=1, ensure_ascii=False, allow_nan=True) + "\n").encode("utf-8")
