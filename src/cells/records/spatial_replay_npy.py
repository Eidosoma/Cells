"""Read NumPy's .npy and .npz files with the standard library only.

Canonical pure-Python reader under ``src/cells/records/`` for the spatial replay contract, v2
(visualizer/schema/SPATIAL_REPLAY.md, revision 2.0; first agreed as revision 1.6, 1 December
2026).
Used by ``cells.records.spatial_replay_validate`` and the visualizer tools without importing
NumPy or JAX. A .npz is a zip of .npy members; a .npy is a short header (a Python dict literal
giving the element type, the order and the shape) followed by the raw values.

Only what saved Cells runs use is supported: little-endian or single-byte numbers and
booleans, and little-endian fixed-width Unicode text ('<U<n>', as the engine's relationship
tables write their string ids), in C order. Column-major arrays may also be requested in
row-major order. Anything else, text in another byte order included, raises ``ValueError``
and says what it met.
"""

from __future__ import annotations

import ast
import codecs
import struct
import sys
import zipfile
from array import array
from itertools import product
from math import prod

MAGIC = b"\x93NUMPY"
# NumPy element type -> the standard library's array type code.
CODES = {
    "<f8": "d", "<f4": "f",
    "<i8": "q", "<i4": "i", "<i2": "h", "|i1": "b",
    "<u8": "Q", "<u4": "I", "<u2": "H", "|u1": "B",
    "|b1": "B",
}


class Array:
    """A saved array: its NumPy type, its shape and its values as one flat ``array`` (numbers
    and booleans) or one flat list of ``str`` (text), in C order."""

    def __init__(self, descr, shape, values):
        self.descr = descr
        self.shape = tuple(shape)
        self.values = values

    @property
    def boolean(self):
        return self.descr == "|b1"

    @property
    def text(self):
        return self.descr[1:2] == "U"

    def __repr__(self):
        return f"Array({self.descr}, shape={self.shape})"


def read_npy(raw, name="array", *, allow_fortran=False, values=True):
    """Parse the bytes of one .npy file. Bytes that are not one raise ``ValueError`` and nothing
    else, held as ``npy_header`` holds a header (B4 of the lead's review, 10 December 2026): a
    file cut short or ending inside its header, a header past ``HEADER_LIMIT``, one that is not a
    literal, or not a dict giving an element type and a shape of whole numbers from 0. With
    ``values`` false, everything is held as it is held otherwise, text as UTF-32 among it, and no
    value is made (the Array's values are None), so that its type and shape can be held to what
    is asked of them first (B4 of the bounds round's search: 16 million elements of text were
    made, 25 s, before their type was compared)."""
    if len(raw) < 10 or raw[:6] != MAGIC:
        raise ValueError(f"{name}: not a .npy file")
    major = raw[6]
    if major == 1:
        (length,) = struct.unpack("<H", raw[8:10])
        start = 10
    elif major in (2, 3):
        if len(raw) < 12:
            raise ValueError(f"{name}: not a .npy file")
        (length,) = struct.unpack("<I", raw[8:12])
        start = 12
    else:
        raise ValueError(f"{name}: .npy version {major} is not supported")
    if length > HEADER_LIMIT:
        raise ValueError(f"{name}: its header is {length} bytes, more than {HEADER_LIMIT}")
    if len(raw) < start + length:
        raise ValueError(f"{name}: the file ends inside its header")
    text = raw[start : start + length]
    try:
        header = ast.literal_eval(text.decode("utf-8" if major == 3 else "latin1"))
    except (ValueError, SyntaxError, UnicodeDecodeError, MemoryError, RecursionError):
        raise ValueError(f"{name}: its header is not a dict of NumPy's format") from None
    descr = header.get("descr") if isinstance(header, dict) else None
    shape = header.get("shape") if isinstance(header, dict) else None
    whole = isinstance(shape, tuple) and all(type(n) is int and n >= 0 for n in shape)
    if not (isinstance(descr, str) and whole):
        raise ValueError(f"{name}: its header gives no element type and shape")
    if header.get("fortran_order") and not allow_fortran:
        raise ValueError(f"{name}: Fortran order is not supported")
    if isinstance(descr, str) and descr[1:2] == "U":
        parsed = _read_text(memoryview(raw)[start + length :], descr, shape, name, values)
        return _row_major(parsed, header.get("fortran_order")) if values else parsed
    code = CODES.get(descr)
    if code is None:
        raise ValueError(f"{name}: element type {descr} is not supported")
    made = array(code)
    count = prod(shape)
    if max(0, len(raw) - start - length) < count * made.itemsize:
        raise ValueError(f"{name}: the file is shorter than its shape {shape} says")
    if not values:
        return Array(descr, shape, None)
    made.frombytes(raw[start + length : start + length + count * made.itemsize])
    if sys.byteorder == "big" and made.itemsize > 1:
        made.byteswap()
    return _row_major(Array(descr, shape, made), header.get("fortran_order"))


def _row_major(parsed, fortran):
    if fortran and len(parsed.shape) > 1:
        strides = [prod(parsed.shape[:i]) for i in range(len(parsed.shape))]
        indices = product(*(range(n) for n in parsed.shape))
        values = parsed.values
        ordered = (
            values[sum(i * stride for i, stride in zip(index, strides, strict=True))]
            for index in indices
        )
        parsed.values = array(values.typecode, ordered) if isinstance(values, array) else list(ordered)
    return parsed


def _read_text(body, descr, shape, name, values=True):
    """Fixed-width Unicode text, '<U<n>': n code points per element, each four bytes of UTF-32
    little-endian, padded with NUL code points, which are dropped from the end as NumPy drops
    them. Any other byte order ('>U', '|U', '=U') is refused, never misread. With ``values``
    false, the text is held as UTF-32 a piece at a time and no element is made."""
    width = descr[2:]
    # Text of no width holds no bytes whatever its shape, so its shape is held to nothing: refused
    # (F7 of the search of 10 December 2026: '<U0' over 10**12 elements built a list of them).
    if descr[0] != "<" or not width.isdigit() or int(width) == 0:
        raise ValueError(f"{name}: element type {descr} is not supported (text is read as little-endian '<U' only)")
    size = 4 * int(width)
    count = prod(shape)
    data = body[: count * size]
    if len(data) != count * size:
        raise ValueError(f"{name}: the file is shorter than its shape {shape} says")
    try:
        if not values:  # each code point is four bytes: a piece of whole ones fails as an element
            held = codecs.getincrementaldecoder("utf-32-le")()
            for begun in range(0, len(data), 1 << 20):
                held.decode(bytes(data[begun : begun + (1 << 20)]))
            return Array(descr, shape, None)
        data = bytes(data)
        made = [
            data[k * size : (k + 1) * size].decode("utf-32-le").rstrip("\x00") for k in range(count)
        ]
    except UnicodeDecodeError as error:
        raise ValueError(f"{name}: an element is not UTF-32 text ({error.reason})") from None
    return Array(descr, shape, made)


def read_npz(path, names=None, *, allow_fortran=False):
    """{name: Array} for the members of a .npz file (all of them, or only ``names``)."""
    out = {}
    with zipfile.ZipFile(path) as archive:
        members = {info.filename[:-4]: info for info in archive.infolist() if info.filename.endswith(".npy")}
        for name in members if names is None else names:
            if name not in members:
                raise ValueError(f"{path}: no array called {name}")
            out[name] = read_npy(archive.read(members[name]), name, allow_fortran=allow_fortran)
    return out


HEADER_LIMIT = 65536  # a .npy header longer than this is not read (a package is untrusted input)
MEMBER_LIMIT = 65536  # nor a .npz of more members than this


def npy_header(stream, name="array", size=None):
    """The element type and shape of one .npy file, from its header alone: (descr, shape). ``stream`` is a binary file
    at the file's start; only the header is read, never the values. Where the file's length is given (``size``), a file
    shorter than its shape says is refused, as ``read_npy`` would refuse it."""
    lead = stream.read(10)
    if len(lead) < 10 or lead[:6] != MAGIC:
        raise ValueError(f"{name}: not a .npy file")
    major = lead[6]
    if major == 1:
        (length,) = struct.unpack("<H", lead[8:10])
        start = 10
    elif major in (2, 3):
        more = stream.read(2)
        if len(more) < 2:
            raise ValueError(f"{name}: not a .npy file")
        (length,) = struct.unpack("<I", lead[8:10] + more)
        start = 12
    else:
        raise ValueError(f"{name}: .npy version {major} is not supported")
    if length > HEADER_LIMIT:
        raise ValueError(f"{name}: its header is {length} bytes, more than {HEADER_LIMIT}")
    text = stream.read(length)
    if len(text) != length:
        raise ValueError(f"{name}: the file ends inside its header")
    try:
        header = ast.literal_eval(text.decode("utf-8" if major == 3 else "latin1"))
    except (ValueError, SyntaxError, UnicodeDecodeError, MemoryError, RecursionError):
        raise ValueError(f"{name}: its header is not a dict of NumPy's format") from None
    descr = header.get("descr") if isinstance(header, dict) else None
    shape = header.get("shape") if isinstance(header, dict) else None
    if not (isinstance(descr, str) and isinstance(shape, tuple) and all(type(n) is int and n >= 0 for n in shape)):
        raise ValueError(f"{name}: its header gives no element type and shape")
    if header.get("fortran_order"):
        raise ValueError(f"{name}: Fortran order is not supported")
    if descr[1:2] == "U":
        if descr[0] != "<" or not descr[2:].isdigit() or int(descr[2:]) == 0:
            raise ValueError(f"{name}: element type {descr} is not supported (text is read as little-endian '<U' only)")
        item = 4 * int(descr[2:])
    elif descr in CODES:
        item = array(CODES[descr]).itemsize
    else:
        raise ValueError(f"{name}: element type {descr} is not supported")
    if size is not None and size < start + length + prod(shape) * item:
        raise ValueError(f"{name}: the file is shorter than its shape {shape} says")
    return descr, shape


def npz_headers(path):
    """{name: (descr, shape)} for every .npy member of a .npz file, each from its header alone: no array is
    decompressed past its header, so a large file costs no more to check than a small one."""
    out = {}
    with zipfile.ZipFile(path) as archive:
        members = [info for info in archive.infolist() if info.filename.endswith(".npy")]
        if len(members) > MEMBER_LIMIT:
            raise ValueError(f"more than {MEMBER_LIMIT} arrays")
        for info in members:
            with archive.open(info) as stream:
                out[info.filename[:-4]] = npy_header(stream, info.filename[:-4], info.file_size)
    return out
