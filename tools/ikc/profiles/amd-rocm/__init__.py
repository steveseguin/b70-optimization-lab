# SPDX-License-Identifier: Apache-2.0
"""Offline AMDGPU HSACO/ELF64 metadata spill and scratch scanner (pure stdlib).

``spill_bytes`` is an exact byte count only when reported explicitly (without a
contradictory positive register spill count) or when BOTH SGPR and VGPR spill
counts are present and zero. Partial register coverage (only one of SGPR/VGPR
reported as 0) or scratch-only metadata keeps ``spill_bytes`` as
``{"value": None, "status": "unsupported"}`` and ``spill_registers`` as ``None``
so incomplete telemetry can never certify zero spills. Any positive spill count
always fails ``scan`` while preserving individual observed/missing counts.
"""
import re
import struct

_EM_AMDGPU = 224
_SHT_NOBITS = 8
_SHT_NOTE = 7
_SPIRV_MAGICS = (b"\x03\x02\x23\x07", b"\x07\x23\x02\x03")
_ELF_HDR = struct.Struct("<16sHHIQQQIHHHHHH")
_SHDR = struct.Struct("<IIQQQQIIQQ")

_SGPR_KEYS = (".sgpr_spill_count", "sgpr_spill_count", "SGPRSpillCount")
_VGPR_KEYS = (".vgpr_spill_count", "vgpr_spill_count", "VGPRSpillCount")
_SPILL_BYTE_KEYS = (".spill_bytes", "spill_bytes", "SpillBytes")
_PRIVATE_KEYS = (".private_segment_fixed_size", "private_segment_fixed_size", "PrivateSegmentFixedSize")
_NUMERIC_KEYS = frozenset(_SGPR_KEYS + _VGPR_KEYS + _SPILL_BYTE_KEYS + _PRIVATE_KEYS)
_NAME_RE = re.compile(r"""^\s*(?:-\s*)?(?:['"]?(?:\.name|\.symbol|Name|name)['"]?)\s*:\s*(.+?)\s*$""")
_INT_RE = re.compile(r"""^\s*(?:-\s*)?['"]?([.\w]+)['"]?\s*:\s*(-?[0-9]+)\s*(?:#.*)?$""")
_KV_RE = re.compile(r"""^\s*(?:-\s*)?['"]?([.\w]+)['"]?\s*:\s*(\S.*?)\s*$""")
_DASH_RE = re.compile(r"^\s*-\s+")


class _MsgpackReader:
    """Minimal MessagePack reader with strict bounds and container limits."""

    def __init__(self, data):
        self.data = data
        self.pos = 0

    def _take(self, n):
        if n < 0 or self.pos + n > len(self.data):
            raise ValueError("truncated MessagePack value")
        out = self.data[self.pos:self.pos + n]
        self.pos += n
        return out

    def _uint(self, fmt):
        return struct.unpack(fmt, self._take(struct.calcsize(fmt)))[0]

    def _array(self, count, depth):
        if count > len(self.data) - self.pos:
            raise ValueError("MessagePack array length exceeds remaining bytes")
        return [self.unpack(depth + 1) for _ in range(count)]

    def _map(self, count, depth):
        if count > len(self.data) - self.pos:
            raise ValueError("MessagePack map length exceeds remaining bytes")
        out = {}
        for _ in range(count):
            key = self.unpack(depth + 1)
            val = self.unpack(depth + 1)
            if isinstance(key, str):
                if key in out:
                    raise ValueError(f"duplicate MessagePack map key {key!r}")
                out[key] = val
        return out

    def unpack(self, depth=0):
        if depth > 32:
            raise ValueError("MessagePack nesting too deep")
        b = self._take(1)[0]
        if b <= 0x7F:
            return b
        if b >= 0xE0:
            return b - 256
        if 0x80 <= b <= 0x8F:
            return self._map(b & 0x0F, depth)
        if 0x90 <= b <= 0x9F:
            return self._array(b & 0x0F, depth)
        if 0xA0 <= b <= 0xBF:
            return self._take(b & 0x1F).decode("utf-8")
        if b == 0xC0:
            return None
        if b == 0xC2:
            return False
        if b == 0xC3:
            return True
        if b in (0xC4, 0xD9):
            n = self._uint("<B")
            raw = self._take(n)
            return raw if b == 0xC4 else raw.decode("utf-8")
        if b in (0xC5, 0xDA):
            n = self._uint(">H")
            raw = self._take(n)
            return raw if b == 0xC5 else raw.decode("utf-8")
        if b in (0xC6, 0xDB):
            n = self._uint(">I")
            raw = self._take(n)
            return raw if b == 0xC6 else raw.decode("utf-8")
        if b == 0xCA:
            return self._uint(">f")
        if b == 0xCB:
            return self._uint(">d")
        if b in (0xCC, 0xD0):
            return self._uint(">B") if b == 0xCC else struct.unpack(">b", self._take(1))[0]
        if b in (0xCD, 0xD1):
            return self._uint(">H") if b == 0xCD else struct.unpack(">h", self._take(2))[0]
        if b in (0xCE, 0xD2):
            return self._uint(">I") if b == 0xCE else struct.unpack(">i", self._take(4))[0]
        if b in (0xCF, 0xD3):
            return self._uint(">Q") if b == 0xCF else struct.unpack(">q", self._take(8))[0]
        if b in (0xDC, 0xDD):
            n = self._uint(">H" if b == 0xDC else ">I")
            return self._array(n, depth)
        if b in (0xDE, 0xDF):
            n = self._uint(">H" if b == 0xDE else ">I")
            return self._map(n, depth)
        raise ValueError(f"unsupported MessagePack tag 0x{b:02x}")


def _elf_sections(blob):
    if len(blob) < _ELF_HDR.size:
        raise ValueError("truncated ELF64 header")
    hdr = _ELF_HDR.unpack_from(blob, 0)
    ident = hdr[0]
    if ident[:4] != b"\x7fELF" or ident[4] != 2 or ident[5] != 1 or ident[6] != 1:
        raise ValueError("not a little-endian ELF64 image")
    if hdr[2] != _EM_AMDGPU:
        raise ValueError("ELF machine is not AMDGPU")
    shoff, shentsize, shnum, shstrndx = hdr[6], hdr[11], hdr[12], hdr[13]
    if shoff == 0 or shentsize < _SHDR.size or shnum == 0 or shstrndx >= shnum:
        raise ValueError("invalid ELF section header table")
    if shoff + shnum * shentsize > len(blob):
        raise ValueError("truncated ELF section header table")
    raw = [_SHDR.unpack_from(blob, shoff + i * shentsize) for i in range(shnum)]
    str_sec = raw[shstrndx]
    if str_sec[1] == _SHT_NOBITS:
        shstr = b""
    else:
        if str_sec[5] and (str_sec[4] + str_sec[5] > len(blob)):
            raise ValueError("section name table outside file")
        shstr = blob[str_sec[4]:str_sec[4] + str_sec[5]]

    def sec_name(offset):
        if offset >= len(shstr):
            raise ValueError("section name offset out of range")
        end = shstr.find(b"\x00", offset)
        if end < 0:
            raise ValueError("unterminated section name")
        return shstr[offset:end].decode("utf-8", "replace")

    out = []
    for s in raw:
        name = sec_name(s[0]) if s[0] else ""
        sh_type, offset, size = s[1], s[4], s[5]
        if sh_type == _SHT_NOBITS:
            data = b""
        else:
            if offset + size > len(blob):
                raise ValueError(f"section {name!r} extends past EOF")
            data = blob[offset:offset + size]
        out.append((name, sh_type, data))
    return out


def _elf_notes(data):
    pos, size = 0, len(data)
    while pos < size:
        if size - pos < 12:
            if data[pos:].strip(b"\x00"):
                raise ValueError("non-zero trailing bytes in note section")
            break
        namesz, descsz, ntype = struct.unpack_from("<III", data, pos)
        name_off = pos + 12
        name_end = name_off + namesz
        desc_off = (name_end + 3) & ~3
        desc_end = desc_off + descsz
        next_pos = (desc_end + 3) & ~3
        if namesz == 0 or desc_end > size:
            raise ValueError("note entry extends past section")
        if next_pos > size:
            next_pos = desc_end
        owner = data[name_off:name_end].rstrip(b"\x00")
        yield owner, ntype, data[desc_off:desc_end]
        pos = next_pos if next_pos > pos else size


def _uint_field(d, keys):
    found = None
    for key in keys:
        if key in d:
            val = d[key]
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"invalid metadata field {key}")
            if found is not None and val != found:
                raise ValueError("conflicting alias metadata values")
            found = val
    return found


def _kernel_from_fields(d):
    if not isinstance(d, dict):
        raise ValueError("kernel metadata entry is not a map")
    sgpr = _uint_field(d, _SGPR_KEYS)
    vgpr = _uint_field(d, _VGPR_KEYS)
    spill_explicit = _uint_field(d, _SPILL_BYTE_KEYS)
    scratch = _uint_field(d, _PRIVATE_KEYS)
    if sgpr is None and vgpr is None and spill_explicit is None and scratch is None:
        raise ValueError("kernel metadata entry lacks spill and scratch fields")
    scratch_v = scratch or 0
    reg_complete = sgpr is not None and vgpr is not None
    reg_spills = (sgpr + vgpr) if reg_complete else None
    has_pos_reg_spill = bool((sgpr or 0) > 0 or (vgpr or 0) > 0)
    spill_bad = bool((spill_explicit or 0) > 0 or has_pos_reg_spill)
    # Never treat register counts as bytes, and never certify spill_bytes=0 unless
    # EITHER explicit spill_bytes==0 (uncontradicted by positive register spills)
    # OR BOTH sgpr_spill_count and vgpr_spill_count are observed and 0.
    if spill_explicit is not None:
        spill_val = None if (spill_explicit == 0 and has_pos_reg_spill) else spill_explicit
    elif reg_complete and reg_spills == 0:
        spill_val = 0
    else:
        spill_val = None
    spill_status = "fail" if spill_bad else ("pass" if spill_val == 0 else "unsupported")
    status = "fail" if spill_bad else ("warn" if scratch_v else "pass")
    name = d.get(".name") or d.get("name") or d.get("Name") or d.get(".symbol") or "<kernel>"
    return dict(name=str(name), spill_bytes=spill_val, spill_status=spill_status,
                scratch_bytes=scratch_v, scratch_reported=scratch is not None,
                spill_registers=reg_spills,
                sgpr_spill_count=sgpr, vgpr_spill_count=vgpr,
                status=status)


def _kernels_from_obj(obj):
    if isinstance(obj, dict):
        present = [key for key in ("amdhsa.kernels", "kernels") if key in obj]
        if len(present) > 1:
            raise ValueError("conflicting kernel collections in metadata")
        if present:
            obj = obj[present[0]]
        else:
            obj = [obj]
    if not isinstance(obj, list) or not obj:
        raise ValueError("metadata contains no kernel entries")
    return [_kernel_from_fields(item) for item in obj]


def _parse_yaml_metadata(text):
    blocks = []
    current = None
    for line in text.splitlines():
        m = _NAME_RE.match(line)
        if m:
            if current is None or ".name" in current:
                current = {}
                blocks.append(current)
            current[".name"] = m.group(1).strip("'\"")
            continue
        m = _INT_RE.match(line)
        if m and m.group(1) in _NUMERIC_KEYS:
            key = m.group(1)
            if current is None or _DASH_RE.match(line):
                current = {}
                blocks.append(current)
            if key in current:
                raise ValueError(f"duplicate numeric metadata key {key}")
            current[key] = int(m.group(2))
            continue
        m_kv = _KV_RE.match(line)
        if m_kv and m_kv.group(1) in _NUMERIC_KEYS:
            raise ValueError(f"non-decimal numeric metadata value for {m_kv.group(1)}")
    if not blocks:
        raise ValueError("no kernel metadata keys found")
    return [_kernel_from_fields(b) for b in blocks]


def _parse_payload(data):
    try:
        reader = _MsgpackReader(data)
        obj = reader.unpack()
        if data[reader.pos:].strip(b"\x00"):
            raise ValueError("trailing data after MessagePack document")
        return _kernels_from_obj(obj)
    except (ValueError, UnicodeDecodeError, struct.error, RecursionError):
        if data and (0x80 <= data[0] <= 0x9F or data[0] in (0xDC, 0xDD, 0xDE, 0xDF)):
            raise
    return _parse_yaml_metadata(data.decode("utf-8", errors="strict"))


def _unsupported(error=None):
    row = dict(status="unsupported",
               spill_bytes=dict(value=None, status="unsupported"))
    if error:
        row["error"] = error
    return 5, row


def probe(blob, exit_code=None):
    """Inspect an offline HSACO/ELF64 blob. Never executes or invokes tools."""
    if isinstance(exit_code, bool):
        return _unsupported("exit_code must be an integer or None, not bool")
    if exit_code is not None and exit_code != 0:
        return 1, dict(status="fail", spill_bytes=dict(value=None, status="unsupported"),
                       spills=0, scratch_warnings=0,
                       error=f"non-zero compiler exit code {exit_code}")
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        return _unsupported("artifact is not a byte buffer")
    blob = bytes(blob)
    if len(blob) < 4 or blob[:4] in _SPIRV_MAGICS or blob[:4] != b"\x7fELF":
        return _unsupported("not an AMDGPU ELF64 artifact")
    try:
        sections = _elf_sections(blob)
        rows = []
        for name, sh_type, data in sections:
            if sh_type == _SHT_NOTE or name == ".note":
                for owner, ntype, desc in _elf_notes(data):
                    if (owner == b"AMDGPU" and ntype == 32) or (owner == b"AMD" and ntype in (10, 32)):
                        rows.extend(_parse_payload(desc))
            elif name == ".AMDGPU.config" and data:
                rows.extend(_parse_payload(data))
    except (ValueError, UnicodeDecodeError, struct.error, IndexError, RecursionError, OverflowError) as exc:
        return _unsupported(f"unrecognized or invalid AMDGPU metadata: {exc}")
    if not rows:
        return _unsupported("no AMDGPU spill or scratch metadata found")
    bad = [r for r in rows if r["status"] == "fail"]
    warns = [r for r in rows if r["status"] == "warn"]
    code = 1 if bad else 0
    status = "fail" if bad else ("warn" if warns else "pass")
    spill_total = (sum(r["spill_bytes"] for r in rows)
                   if all(r["spill_bytes"] is not None for r in rows) else None)
    spill_status = "fail" if bad else ("unsupported" if spill_total is None else "pass")
    spill_regs = (sum(r["spill_registers"] for r in rows)
                  if all(r["spill_registers"] is not None for r in rows) else None)
    sgpr_total = (sum(r["sgpr_spill_count"] for r in rows)
                  if all(r["sgpr_spill_count"] is not None for r in rows) else None)
    vgpr_total = (sum(r["vgpr_spill_count"] for r in rows)
                  if all(r["vgpr_spill_count"] is not None for r in rows) else None)
    result = dict(status=status,
                  spill_bytes=dict(value=spill_total, status=spill_status),
                  spill_registers=spill_regs,
                  sgpr_spill_count=sgpr_total,
                  vgpr_spill_count=vgpr_total,
                  scratch_bytes=sum(r["scratch_bytes"] for r in rows),
                  spills=len(bad), scratch_warnings=len(warns),
                  spill_kernels=bad, scratch_warning_kernels=warns,
                  kernels=rows, kernel_count=len(rows), violating_kernels=len(bad))
    if bad:
        result["error"] = "register spill usage detected"
    return code, result
