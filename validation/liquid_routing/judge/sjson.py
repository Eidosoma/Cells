"""Strict JSON for the judge, the canonical form of amendment 5's L1, and JSON pointers.

- A duplicate key anywhere in a file is found and reported, never silently merged (amendment 5, C16).
- NaN and Infinity are read (D5); the reader classifies them, it never refuses a file for them.
- The sign of zero is kept: a JSON ``-0`` is read as ``-0.0``, since class E compares bits (CRITERIA §3.1).
- A boolean is never a number.
"""

import hashlib
import json
import math
import struct

EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


class Obj(dict):
    """A JSON object that remembers the keys it saw twice, and every occurrence of each (amendment 7, item 2: an
    entry that a repeated key reaches is formed from each of the key's occurrences). Its own value of such a key is
    the last occurrence, as a plain reading gives it."""

    __slots__ = ("dups", "alts")


def _pairs_hook(pairs):
    obj = Obj()
    dups = []
    alts = {}
    for key, value in pairs:
        if key in obj:
            dups.append(key)
            alts.setdefault(key, [obj[key]]).append(value)
        obj[key] = value
    obj.dups = dups
    obj.alts = alts
    return obj


class Lit(float):
    """A JSON number read from an inputs file, with its literal's text (amendment 7, item 7: S and "divides" are
    formed in exact arithmetic on the registered literals, read as decimals). It is the double everywhere else."""

    def __new__(cls, text):
        obj = float.__new__(cls, text)
        obj.text = text if isinstance(text, str) else repr(float(text))
        return obj

    @classmethod
    def of_decimal(cls, value):
        """A value given exactly as a decimal, such as a retry's step (amendment 4 item 2's fractions)."""
        obj = float.__new__(cls, str(value))
        obj.text = str(value)
        return obj


def _parse_int(text):
    if text == "-0":
        return -0.0
    return int(text)


def _parse_lit_int(text):
    if text == "-0":
        return Lit("-0")
    return int(text)


class Loaded:
    """A file read strictly: its object, its sha256 and the JSON paths of its duplicate keys."""

    def __init__(self, path, raw, obj, dups, error=None):
        self.path = path
        self.raw = raw
        self.sha256 = hashlib.sha256(raw).hexdigest() if raw is not None else None
        self.obj = obj
        self.dups = dups
        self.error = error

    @property
    def ok(self):
        return self.error is None and not self.dups


def loads(raw, literals=False):
    text = raw.decode("utf-8")
    if literals:
        obj = json.loads(text, object_pairs_hook=_pairs_hook, parse_int=_parse_lit_int, parse_float=Lit)
    else:
        obj = json.loads(text, object_pairs_hook=_pairs_hook, parse_int=_parse_int)
    return obj, list(find_dups(obj, ""))


def load(path, literals=False):
    """A file read strictly. ``literals`` keeps each non-integer number's literal text (an inputs file)."""
    try:
        with open(path, "rb") as handle:
            raw = handle.read()
    except OSError as exc:
        return Loaded(path, None, None, [], error="cannot read: %s" % exc.__class__.__name__)
    try:
        obj, dups = loads(raw, literals=literals)
    except (ValueError, UnicodeDecodeError) as exc:
        return Loaded(path, raw, None, [], error="not JSON: %s" % exc)
    return Loaded(path, raw, obj, dups)


# --- every occurrence of a repeated key (amendment 7, item 2) ------------------------------------------------------


def _key(node):
    """A comparable form of a JSON value: bits for doubles, every occurrence of a repeated key."""
    if isinstance(node, dict):
        alts = getattr(node, "alts", None) or {}
        return ("d", tuple(sorted((k, tuple(_key(a) for a in alts[k]) if k in alts else _key(v))
                                  for k, v in node.items())))
    if isinstance(node, list):
        return ("l", tuple(_key(v) for v in node))
    if isinstance(node, bool):
        return ("b", node)
    if isinstance(node, float):
        return ("f", struct.pack(">d", node))
    if isinstance(node, int):
        return ("i", node)
    return ("o", node)


def _distinct(values):
    out, seen = [], []
    for value in values:
        key = _key(value)
        if key not in seen:
            seen.append(key)
            out.append(value)
    return out


def dup_sites(node, path=""):
    """{pointer: number of distinct occurrences} for every repeated key whose occurrences differ, at any depth and in
    every occurrence (amendment 7, item 2). A key repeated with equal values has one occurrence to form from."""
    sites = {}
    if isinstance(node, dict):
        alts = getattr(node, "alts", None) or {}
        for key, value in node.items():
            sub = path + "/" + escape(key)
            values = _distinct(alts[key]) if key in alts else [value]
            if len(values) > 1:
                sites[sub] = len(values)
            for item in values:
                for pointer, count in dup_sites(item, sub).items():
                    sites[pointer] = max(sites.get(pointer, 0), count)
    elif isinstance(node, list):
        for index, item in enumerate(node):
            for pointer, count in dup_sites(item, "%s/%d" % (path, index)).items():
                sites[pointer] = max(sites.get(pointer, 0), count)
    return sites


def resolve_dups(node, choices, path=""):
    """A plain copy of ``node`` with each repeated key taking the occurrence ``choices`` names (an index into its
    distinct occurrences); a site that ``choices`` does not name takes its last occurrence, as a plain reading does."""
    if isinstance(node, dict):
        alts = getattr(node, "alts", None) or {}
        out = {}
        for key, value in node.items():
            sub = path + "/" + escape(key)
            if key in alts:
                values = _distinct(alts[key])
                last = [i for i, v in enumerate(values) if _key(v) == _key(alts[key][-1])][0]
                index = choices.get(sub, last)
                value = values[index if 0 <= index < len(values) else last]
            out[key] = resolve_dups(value, choices, sub)
        return out
    if isinstance(node, list):
        return [resolve_dups(item, choices, "%s/%d" % (path, index)) for index, item in enumerate(node)]
    return node


def find_dups(node, path):
    if isinstance(node, Obj) and node.dups:
        for key in node.dups:
            yield path + "/" + escape(key)
    if isinstance(node, dict):
        for key, value in node.items():
            yield from find_dups(value, path + "/" + escape(key))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from find_dups(value, path + "/" + str(index))


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def as_double(value):
    """The binary64 a JSON number stands for, or None if it is no number or is an integer no double holds."""
    if not is_number(value):
        return None
    if isinstance(value, float):
        return value
    try:
        converted = float(value)
    except OverflowError:
        return None
    if int(converted) != value:
        return None
    return converted


def is_finite_number(value):
    converted = as_double(value)
    return converted is not None and math.isfinite(converted)


# --- JSON pointers (RFC 6901) --------------------------------------------------------------------


def escape(token):
    return token.replace("~", "~0").replace("/", "~1")


def unescape(token):
    return token.replace("~1", "/").replace("~0", "~")


def pointer_tokens(pointer):
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise ValueError("a pointer starts with /")
    return [unescape(token) for token in pointer[1:].split("/")]


def resolve(document, pointer):
    """The (container, key) pairs from the root to the pointer's target, or None if it does not resolve."""
    node = document
    steps = []
    for token in pointer_tokens(pointer):
        if isinstance(node, dict):
            if token not in node:
                return None
            steps.append((node, token))
            node = node[token]
        elif isinstance(node, list):
            if not token.isdigit() or (len(token) > 1 and token[0] == "0"):
                return None
            index = int(token)
            if index >= len(node):
                return None
            steps.append((node, index))
            node = node[index]
        else:
            return None
    return steps


def _deep_copy(node):
    if isinstance(node, dict):
        return {key: _deep_copy(value) for key, value in node.items()}
    if isinstance(node, list):
        return [_deep_copy(value) for value in node]
    return node


def remove_pointers(document, pointers):
    """Remove each pointer's subtree (amendment 5, L1).

    Returns (copy, problems). Every pointer is resolved against the whole object before any removal, and they
    are removed deepest and highest index first. The empty pointer and one that does not resolve are problems.
    """
    problems = []
    copy = _deep_copy(document)
    located = []
    seen = set()
    for pointer in pointers:
        if not isinstance(pointer, str):
            problems.append("a pointer that is not a string")
            continue
        if pointer in seen:
            continue
        seen.add(pointer)
        if pointer == "":
            problems.append("the empty pointer")
            continue
        try:
            tokens = pointer_tokens(pointer)
        except ValueError:
            problems.append("malformed pointer %r" % pointer)
            continue
        if resolve(copy, pointer) is None:
            problems.append("pointer %r does not resolve" % pointer)
            continue
        located.append(tokens)

    def order(tokens):
        key = []
        node = copy
        for token in tokens:
            if isinstance(node, list):
                key.append((1, int(token), ""))
                node = node[int(token)]
            else:
                key.append((0, 0, token))
                node = node[token]
        return (len(tokens), key)

    for tokens in sorted(located, key=order, reverse=True):
        steps = resolve(copy, "/" + "/".join(escape(t) for t in tokens))
        if steps is None:
            continue  # inside a subtree that an ancestor's removal already took
        container, key = steps[-1]
        del container[key]
    return copy, problems


# --- The canonical form (amendment 5, L1) --------------------------------------------------------


def _canonical(node):
    if node is None:
        return "null"
    if node is True:
        return "true"
    if node is False:
        return "false"
    if is_number(node):
        try:
            converted = float(node)
        except OverflowError:
            raise ValueError("a number no double holds")
        if not math.isfinite(converted):
            raise ValueError("NaN or infinity has no canonical form")
        return repr(converted)
    if isinstance(node, str):
        return json.dumps(node, ensure_ascii=False)
    if isinstance(node, list):
        return "[" + ",".join(_canonical(value) for value in node) + "]"
    if isinstance(node, dict):
        return "{" + ",".join(json.dumps(key, ensure_ascii=False) + ":" + _canonical(node[key])
                              for key in sorted(node)) + "}"
    raise ValueError("not a JSON value: %s" % type(node).__name__)


def canonical_bytes(node):
    return _canonical(node).encode("utf-8")


def canonical_sha256(node):
    return hashlib.sha256(canonical_bytes(node)).hexdigest()


def dump_record(obj):
    """The judge's own files: sorted keys, fixed separators, no NaN, one trailing newline."""
    return (json.dumps(obj, sort_keys=True, indent=1, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def is_hex(text, length):
    return isinstance(text, str) and len(text) == length and all(c in "0123456789abcdefABCDEF" for c in text)
