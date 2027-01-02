# SPDX-License-Identifier: Apache-2.0
"""Pure-Python reference packers for the published weight layouts, and the check-layout command.

Specifications: spec/ikc/layouts/q8_0_planar_v1.md and spec/ikc/layouts/xetile16_v0.md.
"""
from array import array
from collections import namedtuple
from functools import lru_cache
import hashlib
from importlib import resources
import json
from operator import itemgetter
from pathlib import Path
import subprocess
import tempfile
import threading

from .common import gate, split_command, unique_keys

Q8 = "ikc:layout/q8_0-planar@1"
XETILE16 = "xetile16_v0"
ALIASES = {
    Q8: (Q8, "q8_0-planar", "q8_0_planar_v0"),
    XETILE16: (XETILE16, "xetile16"),
}
Q8_TYPE = "Q8_0"
MAX_DIM = 2**31 - 1
MAX_CAPTURE = 65536

TILE_ROWS, TILE_COLS, MAX_K = 16, 256, 1 << 20

# scale_byte locates the scale in a native block. Only the vector generator uses it.
TileType = namedtuple("TileType", "type_id block_elems block_bytes block_hw dword_fields scale_byte")
TILE_TYPES = {
    "Q4_0": TileType(2, 32, 18, 72, 32, 0),
    "Q2_K": TileType(10, 256, 84, 42, 21, 80),
    "Q3_K": TileType(11, 256, 110, 55, 27, 108),
    "Q4_K": TileType(12, 256, 144, 72, 36, 0),
    "Q6_K": TileType(14, 256, 210, 105, 52, 208),
    "IQ2_XXS": TileType(16, 256, 66, 33, 16, 0),
    "IQ2_XS": TileType(17, 256, 74, 37, 18, 0),
    "IQ3_XXS": TileType(18, 256, 98, 49, 24, 0),
    "IQ1_S": TileType(19, 256, 50, 25, 12, 0),
    "IQ3_S": TileType(21, 256, 110, 55, 27, 0),
    "IQ2_S": TileType(22, 256, 82, 41, 20, 0),
    "IQ4_XS": TileType(23, 256, 136, 68, 33, 0),
    "IQ1_M": TileType(29, 256, 56, 28, 14, 48),
    "MXFP4": TileType(39, 32, 17, 68, 34, 0),
    "Q2_0": TileType(42, 64, 18, 36, 16, 0),
    "MXFP8": TileType(44, 32, 33, 132, 66, 0),
}


def canonical_layout(name):
    for canonical, names in ALIASES.items():
        if name in names:
            return canonical
    raise ValueError(f"unknown layout {name!r}; known: {', '.join(n for v in ALIASES.values() for n in v)}")


def layout_types(layout):
    return (Q8_TYPE,) if canonical_layout(layout) == Q8 else tuple(TILE_TYPES)


def _tile_type(name):
    if name not in TILE_TYPES:
        raise ValueError(f"unknown {XETILE16} type {name!r}; known: {', '.join(TILE_TYPES)}")
    return TILE_TYPES[name]


# ikc:layout/q8_0-planar@1

def q8_pack(raw):
    blocks = range(0, len(raw), 34)
    return b"".join(raw[i + 2:i + 34] for i in blocks) + b"".join(raw[i:i + 2] for i in blocks)


def q8_unpack(packed):
    n = len(packed) // 34
    return b"".join(packed[32 * n + 2 * b:32 * n + 2 * b + 2] + packed[32 * b:32 * b + 32] for b in range(n))


# xetile16_v0

def raw_field(name, d):
    """First halfword, within the 256-column row slice, of 32-bit field d."""
    if not 0 <= d < _tile_type(name).dword_fields:
        raise ValueError(f"field {d} out of range for {name}")
    if name == "Q2_K":
        return 8 + 2 * d if d < 16 else 2 * (d - 16) if d < 20 else 40
    if name == "Q3_K":
        return 16 + 2 * d if d < 16 else 2 * (d - 16) if d < 24 else 48 + 2 * (d - 24)
    if name == "Q4_K":
        return 8 + 2 * d if d < 32 else 2 + 2 * (d - 32) if d < 35 else 0
    if name == "IQ3_S":
        return (1 + 2 * d if d < 16 else 37 + 2 * (d - 16) if d < 24 else 33 + 2 * (d - 24) if d < 26 else 53)
    if name == "IQ2_XXS":
        return 1 + 4 * d if d < 8 else 3 + 4 * (d - 8)
    if name == "IQ4_XS":
        return 4 + 2 * d if d < 32 else 2
    if name in ("IQ1_M", "MXFP4", "Q6_K", "MXFP8"):
        return 2 * d
    if name in ("Q2_0", "Q4_0"):
        return 9 * (d // 4) + 1 + 2 * (d % 4)
    return 1 + 2 * d  # IQ1_S, IQ2_XS, IQ2_S, IQ3_XXS


def raw_pos(name, i):
    """Source (row, halfword in the row slice) of tile halfword i."""
    t = _tile_type(name)
    if not 0 <= i < TILE_ROWS * t.block_hw:
        raise ValueError(f"halfword {i} out of range for {name}")
    tail = i - 32 * t.dword_fields
    if tail < 0:
        return i % 32 // 2, raw_field(name, i // 32) + i % 2
    if name in ("Q3_K", "Q6_K"):
        return tail % 16, t.block_hw - 1
    return tail % 16, tail // 16 * (9 if name in ("Q2_0", "Q4_0") else 1)


def bijective(name):
    t = _tile_type(name)
    positions = {raw_pos(name, i) for i in range(TILE_ROWS * t.block_hw)}
    return positions == {(r, f) for r in range(TILE_ROWS) for f in range(t.block_hw)}


@lru_cache(maxsize=None)
def _inverse(name):
    """For each (row, field) in row-major order, the tile halfword stored there."""
    size = TILE_ROWS * TILE_TYPES[name].block_hw
    if not bijective(name):
        raise ValueError(f"{name} mapping is not a bijection")
    return tuple(sorted(range(size), key=lambda i: raw_pos(name, i)))


def _halfwords(data):
    # Items are only moved. Host byte order cannot change the result.
    return memoryview(bytes(data)).cast("H")


def tile_pack(name, raw, cols):
    bhw, tiles = _tile_type(name).block_hw, cols // TILE_COLS
    row_hw, band = tiles * bhw, TILE_ROWS * tiles * bhw
    pick = itemgetter(*(row * row_hw + field for row, field in
                        (raw_pos(name, i) for i in range(TILE_ROWS * bhw))))
    source, out = _halfwords(raw), array("H")
    for start in range(0, len(source), band):
        for b in range(tiles):
            out.extend(pick(source[start + b * bhw:start + band]))
    return out.tobytes()


def tile_unpack(name, packed, cols):
    bhw, tiles = _tile_type(name).block_hw, cols // TILE_COLS
    tile_hw, inverse = TILE_ROWS * bhw, _inverse(name)
    picks = [itemgetter(*inverse[r * bhw:(r + 1) * bhw]) for r in range(TILE_ROWS)]
    source, out = _halfwords(packed), array("H")
    for start in range(0, len(source), tiles * tile_hw):
        for pick in picks:
            for b in range(tiles):
                out.extend(pick(source[start + b * tile_hw:start + (b + 1) * tile_hw]))
    return out.tobytes()


# Both layouts

def packed_bytes(layout, type_name, rows, cols):
    """Size of the raw and of the packed matrix. Raises ValueError on a bad type or shape."""
    layout = canonical_layout(layout)
    if type_name not in layout_types(layout):
        raise ValueError(f"layout {layout} has no type {type_name!r}; known: {', '.join(layout_types(layout))}")
    if type(rows) is not int or type(cols) is not int or not (0 < rows <= MAX_DIM and 0 < cols <= MAX_DIM):
        raise ValueError(f"invalid shape {rows!r} x {cols!r}")
    if layout == Q8:
        if cols % 64:
            raise ValueError(f"invalid shape {rows} x {cols}: need K % 64 == 0")
        return rows * (cols // 32) * 34
    if rows % TILE_ROWS or cols % TILE_COLS or cols > MAX_K:
        raise ValueError(f"invalid shape {rows} x {cols}: need N % 16 == 0, K % 256 == 0 and K <= {MAX_K}")
    return rows * (cols // TILE_COLS) * TILE_TYPES[type_name].block_hw * 2


def _convert(layout, type_name, data, rows, cols, inverse):
    size = packed_bytes(layout, type_name, rows, cols)
    given = memoryview(data).nbytes  # len() counts items, which are not bytes in a typed buffer
    if given != size:
        raise ValueError(f"{type_name} {rows} x {cols} needs {size} bytes, got {given}")
    if canonical_layout(layout) == Q8:
        return (q8_unpack if inverse else q8_pack)(bytes(data))
    return (tile_unpack if inverse else tile_pack)(type_name, data, cols)


def pack(layout, type_name, raw, rows, cols):
    return _convert(layout, type_name, raw, rows, cols, False)


def unpack(layout, type_name, packed, rows, cols):
    return _convert(layout, type_name, packed, rows, cols, True)


# Vectors

# FP16 bit patterns: quiet and signaling NaN, infinities, zeros, subnormals and largest finite values, both signs.
SCALE_PATTERNS = (0x7fff, 0xffff, 0x8000, 0x0001, 0x7e00, 0xfe00, 0x7c01, 0xfc01,
                  0x7c00, 0xfc00, 0x0000, 0x8001, 0x03ff, 0x83ff, 0x7bff, 0xfbff)


def generate_raw(layout, type_name, rows, cols):
    """Raw bytes of a built-in vector: a splitmix64 byte stream with SCALE_PATTERNS in the first 16 block scales."""
    size, mask = packed_bytes(layout, type_name, rows, cols), 2**64 - 1
    if canonical_layout(layout) == Q8:
        state, stride, scale = 0x20261229 ^ (rows * 1000 + cols), 34, 0
    else:
        t = TILE_TYPES[type_name]
        state, stride, scale = 0x20261227 ^ (t.type_id << 16) ^ (rows * 1000 + cols), t.block_bytes, t.scale_byte
    raw = bytearray()
    for _ in range(size):
        state = (state + 0x9e3779b97f4a7c15) & mask
        z = (state ^ (state >> 30)) * 0xbf58476d1ce4e5b9 & mask
        z = (z ^ (z >> 27)) * 0x94d049bb133111eb & mask
        raw.append((z ^ (z >> 31)) & 0xff)
    for block, value in zip(range(size // stride), SCALE_PATTERNS):
        # MXFP4 and MXFP8 have a one-byte E8M0 scale. They get the high byte of the pattern.
        field = value.to_bytes(2, "little")[1:] if type_name in ("MXFP4", "MXFP8") else value.to_bytes(2, "little")
        at = block * stride + scale
        raw[at:at + len(field)] = field
    return bytes(raw)


def _resource(name):
    node = resources.files(__package__).joinpath("vectors").joinpath(name)
    if not node.is_file():
        raise ValueError(f"missing built-in vector file {name}")
    return node.read_bytes()


def manifest():
    return json.loads(_resource("manifest.json").decode("utf-8"), object_pairs_hook=unique_keys)["vectors"]


def _load(vector):
    """The raw and packed bytes of a manifest entry, checked against its sizes and digests."""
    size = packed_bytes(vector["layout_id"], vector["type"], vector["rows"], vector["cols"])
    blobs = []
    for kind in ("raw", "packed"):
        name = vector[f"{kind}_file"]
        blob = _resource(name)
        if not len(blob) == vector[f"{kind}_bytes"] == size:
            raise ValueError(f"{name}: size differs from the manifest or the layout")
        if hashlib.sha256(blob).hexdigest() != vector[f"{kind}_sha256"]:
            raise ValueError(f"{name}: SHA-256 differs from the manifest")
        blobs.append(blob)
    return blobs


def _compare(label, got, want):
    if got == want:
        return []
    if len(got) != len(want):
        return [f"{label}: expected {len(want)} bytes, got {len(got)}"]
    at = next(i for i, (a, b) in enumerate(zip(got, want)) if a != b)
    return [f"{label}: first difference at byte {at}: expected 0x{want[at]:02x}, got 0x{got[at]:02x}"]


def _check_pair(layout, type_name, rows, cols, raw, packed):
    return (_compare("pack", pack(layout, type_name, raw, rows, cols), packed)
            + _compare("unpack", unpack(layout, type_name, packed, rows, cols), raw))


def _run_bounded(command, timeout):
    """Run a command. Returns the exit code and the last MAX_CAPTURE bytes of stderr; stdout is discarded."""
    tail = bytearray()

    def drain(stream):
        # Keep reading past the cap, so that a verbose command cannot block on a full pipe.
        with stream:
            while chunk := stream.read(MAX_CAPTURE):
                tail.extend(chunk)
                del tail[:-MAX_CAPTURE]

    proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE, bufsize=0)
    reader = threading.Thread(target=drain, args=(proc.stderr,), daemon=True)
    reader.start()
    try:
        code = proc.wait(timeout)
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    finally:
        # A background child of the command may hold the pipe open. Do not wait for it.
        reader.join(5)
    return code, bytes(tail)


def _check_external(command, type_name, rows, cols, raw, packed, timeout=60):
    """Run CMD pack|unpack TYPE N K IN OUT in both directions."""
    errors = []
    with tempfile.TemporaryDirectory(prefix="ikc-layout-") as tmp:
        for op, source, want in (("pack", raw, packed), ("unpack", packed, raw)):
            src, dst = Path(tmp, op + ".in"), Path(tmp, op + ".out")
            src.write_bytes(source)
            try:
                code, stderr = _run_bounded(
                    [*command, op, type_name, str(rows), str(cols), str(src), str(dst)], timeout)
            except subprocess.TimeoutExpired:
                errors.append(f"{op}: command exceeded {timeout} s")
                continue
            if code:
                detail = stderr.decode("utf-8", "replace").strip()[-400:]
                errors.append(f"{op}: command exited with {code}" + (f": {detail}" if detail else ""))
            elif not dst.is_file():
                errors.append(f"{op}: command wrote no output file")
            else:
                with dst.open("rb") as stream:
                    got = stream.read(len(want) + 1)
                if len(got) > len(want):
                    errors.append(f"{op}: output is larger than the expected {len(want)} bytes")
                else:
                    errors += _compare(op, got, want)
    return errors


def _list():
    layouts = []
    for layout, names in ALIASES.items():
        types = [dict(type=Q8_TYPE, block_elems=32, native_block_bytes=34)] if layout == Q8 else [
            dict(type=name, type_id=t.type_id, block_elems=t.block_elems, native_block_bytes=t.block_bytes,
                 block_bytes_per_256=2 * t.block_hw) for name, t in TILE_TYPES.items()]
        layouts.append(dict(layout_id=layout, aliases=list(names[1:]), types=types))
    keys = ("layout_id", "type", "rows", "cols", "raw_bytes", "raw_file", "packed_file")
    return dict(ok=True, status="pass", layouts=layouts, vectors=[{k: v[k] for k in keys} for v in manifest()])


@gate
def cmd_check_layout(args):
    """Check a weight-layout packer against the built-in vectors or a pair of files."""
    files, shape = (args.raw, args.packed), (args.rows, args.cols)
    if args.list:
        if any(v is not None for v in (args.layout, args.type, args.cmd_external, *files, *shape)):
            raise ValueError("--list takes no layout or check options")
        return 0, _list()
    if args.layout is None:
        raise ValueError("name a layout, or use --list")
    layout = canonical_layout(args.layout)
    if args.type is not None and args.type not in layout_types(layout):
        raise ValueError(f"layout {layout} has no type {args.type!r}; known: {', '.join(layout_types(layout))}")

    if any(v is not None for v in (*files, *shape)):
        if any(v is None for v in (*files, *shape)):
            raise ValueError("a file check needs --raw, --packed, --rows and --cols")
        if args.cmd_external is not None:
            raise ValueError("--cmd runs on the built-in vectors and cannot be combined with --raw/--packed")
        type_name = args.type or (Q8_TYPE if layout == Q8 else None)
        if type_name is None:
            raise ValueError(f"a {layout} file check needs --type")
        raw, packed = args.raw.read_bytes(), args.packed.read_bytes()
        errors = _check_pair(layout, type_name, *shape, raw, packed)
        rows = [dict(type=type_name, rows=args.rows, cols=args.cols, ok=not errors, errors=errors,
                     raw_sha256=hashlib.sha256(raw).hexdigest(), packed_sha256=hashlib.sha256(packed).hexdigest())]
        source = "files"
    else:
        command = None
        if args.cmd_external is not None:
            command = split_command(args.cmd_external)
        source, rows = "command" if command else "builtin", []
        for v in manifest():
            if v["layout_id"] != layout or args.type not in (None, v["type"]):
                continue
            key = (v["type"], v["rows"], v["cols"])
            raw, packed = _load(v)
            errors = _check_pair(layout, *key, raw, packed)
            if raw != generate_raw(layout, *key):
                errors.append("raw file differs from the documented generator")
            if layout == XETILE16 and not bijective(v["type"]):
                errors.append("mapping is not a bijection")
            if command:
                errors += ["command " + e for e in _check_external(command, *key, raw, packed)]
            rows.append(dict(type=key[0], rows=key[1], cols=key[2], ok=not errors, errors=errors,
                             raw_sha256=v["raw_sha256"], packed_sha256=v["packed_sha256"]))
            if command and layout == XETILE16 and key[1:] == (16, 256):
                # One tile cannot show a wrong tile or band stride, so also run a generated 2 x 2 tile matrix.
                key = (v["type"], 32, 512)
                raw = generate_raw(layout, *key)
                packed = pack(layout, key[0], raw, *key[1:])
                errors = ["command " + e for e in _check_external(command, *key, raw, packed)]
                rows.append(dict(type=key[0], rows=32, cols=512, ok=not errors, errors=errors, generated=True,
                                 raw_sha256=hashlib.sha256(raw).hexdigest(),
                                 packed_sha256=hashlib.sha256(packed).hexdigest()))
        missing = {args.type} if args.type else set(layout_types(layout))
        missing -= {r["type"] for r in rows}
        if missing:
            raise ValueError(f"no built-in vector for {', '.join(sorted(missing))}")
    ok = all(r["ok"] for r in rows)
    return int(not ok), dict(ok=ok, status="pass" if ok else "fail", layout_id=layout, source=source, checks=rows)


def register_check_layout(sub):
    p = sub.add_parser("check-layout", help=cmd_check_layout.__doc__)
    p.add_argument("layout", nargs="?", metavar="layout_id", help="layout ID or alias")
    p.add_argument("--list", action="store_true", help="list the layouts, their types and the built-in vectors")
    p.add_argument("--type", help="check one type (default: every type of the layout)")
    p.add_argument("--raw", type=Path, help="native row-major blocks")
    p.add_argument("--packed", type=Path, help="the same matrix in the layout")
    p.add_argument("--rows", type=int, metavar="N")
    p.add_argument("--cols", type=int, metavar="K")
    # dest differs from the option name because "cmd" holds the subcommand.
    p.add_argument("--cmd", dest="cmd_external", metavar="CMD",
                   help="external packer to test, run as: CMD pack|unpack TYPE N K IN OUT")
    p.add_argument("--json", action="store_true", help="accepted for scripts; the output is always JSON")
    p.add_argument("--sarif", metavar="FILE_OR_DASH", help="write SARIF 2.1.0 report to file or '-' for stdout")
    p.add_argument("--badge", metavar="FILE_OR_DASH", help="write status badge JSON or SVG to file or '-' for stdout")
    p.add_argument("--badge-format", choices=("json", "svg"), help="override badge format (default: svg for .svg, else json)")
    p.set_defaults(func=cmd_check_layout)
    return p
