<!-- SPDX-License-Identifier: MIT-0 -->
# Layout `ikc:layout/q8_0-planar@1`

Aliases: `q8_0-planar`, `q8_0_planar_v0`.

This layout moves the scales of a `Q8_0` matrix out of its blocks, so that the codes of a row are contiguous. It is a
bijection on bytes. No value is computed or converted.

The key words "must", "must not" and "may" state requirements. `/` on sizes is exact division.

## 1. Parameters

| Symbol | Meaning |
| --- | --- |
| `N` | rows |
| `K` | columns, the contiguous dimension of the source |
| `n`, `k`, `c` | row `0 <= n < N`, block in the row `0 <= k < K/32`, code in the block `0 <= c < 32` |
| `b` | block in the matrix, `b = n * (K/32) + k` |

A shape is valid when `N > 0`, `K > 0` and `K % 64 == 0`. All sizes below must also fit the size type in use.

The mapping itself needs only `K % 32 == 0`. The stricter rule keeps every code row, and the scale plane, on a 64-byte
boundary of a 64-byte aligned buffer. An implementation must refuse `K % 64 == 32`.

## 2. Source: `Q8_0`

The source is `N * (K/32)` blocks in row-major order, without padding. A block has 34 bytes and holds 32 elements:

| Bytes in the block | Content |
| --- | --- |
| `0 .. 1` | scale `d`, IEEE 754 binary16, little-endian |
| `2 .. 33` | codes `qs[0 .. 31]`, signed 8-bit |

Element `(n, 32k + c)` has the value `d * qs[c]` of block `(n, k)`. The mapping does not use this value.

## 3. Packed form

| Plane | Shape | Offset | Bytes |
| --- | --- | --- | --- |
| codes `qs` | `[N][K]` int8 | `0` | `qs_plane_bytes = N * K` |
| scales `d` | `[N][K/32]` binary16, little-endian | `N * K` | `scale_plane_bytes = N * (K/32) * 2 = N * K / 16` |

```text
packed_bytes          = N * (K/32) * 34 = qs_plane_bytes + scale_plane_bytes
inplace_scratch_bytes = scale_plane_bytes = N * K / 16
```

The source has `packed_bytes` bytes too. There is no padding, header or extra resident byte.

For every block `b`, code `c` and scale byte `s` in `{0, 1}`:

```text
packed[32*b + c]          = raw[34*b + 2 + c]
packed[N*K + 2*b + s]     = raw[34*b + s]
```

Unpacking uses the same two equations from right to left. In matrix coordinates, code `(n, 32k + c)` is at byte
`n*K + 32k + c` and scale `(n, k)` is at byte `N*K + 2 * (n * (K/32) + k)`.

**Bijection.** The first equation maps the `32B` code bytes onto `[0, 32B)`, where `B = N * (K/32)`. The second maps the
`2B` scale bytes onto `[32B, 34B)`. Each is one-to-one, the targets are disjoint, and together they cover all `34B` bytes.

The scale plane starts at `N * K` for the `N` of the stored matrix. A consumer that reads only the first `M < N` rows
must still use `N * K`; `M * K` points into the codes.

## 4. Bit preservation

Bytes must be copied as bytes, for example with `memcpy` or `memmove`. A scale must not pass through a floating-point
register or conversion, because that may change a signaling NaN, a NaN payload or a subnormal. All 65,536 scale patterns
must survive, including `0x7fff`, `0xffff`, `0x7c01`, `0x8000` (`-0.0`) and `0x0001`. The code `-128` is valid.

Host byte order does not matter, since the two bytes of a scale keep their order.

## 5. Alignment

| Access | Alignment |
| --- | --- |
| packing and unpacking on the host | 1 byte |
| row start and scale plane, relative to the buffer | 64 bytes, by the shape rule |

A consumer that needs aligned rows must also align the start of the buffer to 64 bytes.

## 6. Operations

| Operation | Buffers | Scratch |
| --- | --- | --- |
| pack, unpack | separate `src` and `dst`, `packed_bytes` each | none |
| pack in place, unpack in place | one `data` buffer of `packed_bytes` | at least `inplace_scratch_bytes`, from the caller |

In place, a valid order is:

- **Pack:** for `b` ascending, save the scale of block `b` to scratch, then move its codes from `34b + 2` down to `32b`.
  Finally copy the scratch to offset `N * K`.
- **Unpack:** save the scale plane to scratch. Then, for `b` descending, move the codes from `32b` up to `34b + 2` and
  write the scale to `34b`.

The source and target of one move can overlap, so these moves need `memmove` semantics.

## 7. Failure

Tail policy: `fail_closed_reject`. An implementation must check all of the following before the first write to any data
or scratch buffer, and report failure if one holds:

- a null pointer;
- an invalid shape, or a size that overflows;
- scratch smaller than `inplace_scratch_bytes`;
- two buffers that share a byte. For scratch, the whole range the caller declared counts, not only the part needed;
- a buffer whose address plus size wraps the address space.

Buffers that only touch (`end(a) == start(b)`) are valid. Addresses must be compared as integers.

A read-only mapping of a model file cannot be packed in place. Pack it into a separate buffer.

## 8. Conformance

- C99 reference: [`ikc_q8_0_planar.h`](../reference/ikc_q8_0_planar.h).
- Vectors: `tools/ikc/vectors/`, shapes `2 x 64` and `4 x 128`, with sizes and SHA-256 digests in `manifest.json`.
- `ikc check-layout q8_0-planar --cmd CMD` tests another packer. It runs `CMD pack|unpack Q8_0 N K IN OUT`.

A packer conforms when it reproduces every packed vector and every raw vector byte for byte, and refuses the inputs of
section 7. The vectors do not test the refusals.
