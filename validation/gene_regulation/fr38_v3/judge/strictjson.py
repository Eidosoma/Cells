"""The judge's strict JSON reader (RULES.md section 2).

Every file the judge reads goes through `load_bytes` or `load_path`:
- a duplicate key refuses the file, naming the key and its path;
- NaN, Infinity and -Infinity refuse the file, naming where they stand;
- number tokens keep their JSON type: an integer token reads as `int`, any other number as `float`, and
  `true`/`false` as `bool` (never a number);
- -0.0 reads back as -0.0.
"""

import json


class StrictJSONError(Exception):
    """A file the strict reader refuses; `fault` names the fault."""

    def __init__(self, fault):
        super().__init__(fault)
        self.fault = fault


class _DuplicateKey(Exception):
    pass


class _NonFinite(Exception):
    pass


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise _DuplicateKey(key)
        out[key] = value
    return out


def _constant(name):
    raise _NonFinite(name)


def _float(text):
    value = float(text)
    if value != value or value in (float("inf"), float("-inf")):
        raise _NonFinite(text)  # a literal that overflows binary64, such as 1e400
    return value


def load_bytes(data, name="<bytes>"):
    """Parse JSON bytes strictly; raise StrictJSONError naming the fault."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise StrictJSONError(f"{name}: not UTF-8 ({exc})") from None
    try:
        return json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant, parse_float=_float)
    except _DuplicateKey as exc:
        raise StrictJSONError(f"{name}: duplicate key {exc.args[0]!r}{_where(text, exc.args[0])}") from None
    except _NonFinite as exc:
        raise StrictJSONError(f"{name}: non-finite number {exc.args[0]}{_where(text, exc.args[0])}") from None
    except json.JSONDecodeError as exc:
        raise StrictJSONError(f"{name}: does not parse: {exc.msg} at line {exc.lineno} column {exc.colno}") from None


def load_path(path):
    with open(path, "rb") as handle:
        data = handle.read()
    return load_bytes(data, str(path)), data


def _where(text, token):
    """The path of the first object that holds `token` twice as a key, or of a non-finite constant."""
    path = _find_path(text, token)
    return f" at {path}" if path else ""


def _find_path(text, token):
    # A small scanner that tracks the key path; used only to name a fault, never to read values.
    stack = []  # entries: ["obj", current key, seen keys] or ["arr", index]
    i, n = 0, len(text)
    expect_key = False
    while i < n:
        c = text[i]
        if c == '"':
            j = i + 1
            buf = []
            while j < n and text[j] != '"':
                if text[j] == "\\":
                    buf.append(text[j:j + 2])
                    j += 2
                    continue
                buf.append(text[j])
                j += 1
            raw = "".join(buf)
            try:
                s = json.loads('"' + raw + '"')
            except json.JSONDecodeError:
                s = raw
            i = j + 1
            if stack and stack[-1][0] == "obj" and expect_key:
                if s in stack[-1][2] and s == token:
                    return _fmt(stack[:-1] + [["obj", None, set()]]) + "/" + s
                stack[-1][2].add(s)
                stack[-1][1] = s
                expect_key = False
            continue
        if c == "{":
            stack.append(["obj", None, set()])
            expect_key = True
        elif c == "[":
            stack.append(["arr", 0])
        elif c in "}]":
            if stack:
                stack.pop()
        elif c == ",":
            if stack and stack[-1][0] == "obj":
                expect_key = True
            elif stack:
                stack[-1][1] += 1
        elif text.startswith(token, i) and token in ("NaN", "Infinity", "-Infinity"):
            return _fmt(stack)
        i += 1
    return ""


def _fmt(stack):
    parts = []
    for frame in stack:
        if frame[0] == "obj":
            if frame[1] is not None:
                parts.append(str(frame[1]))
        else:
            parts.append(f"[{frame[1]}]")
    return "/".join(parts) if parts else "<top>"


def is_real(value):
    """A JSON real token: a float, never an int or a bool."""
    return type(value) is float


def is_int(value):
    """A JSON integer token: an int, never a bool."""
    return type(value) is int


def is_number(value):
    return type(value) in (int, float)
