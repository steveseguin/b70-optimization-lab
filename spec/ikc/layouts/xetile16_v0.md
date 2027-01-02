<!-- SPDX-License-Identifier: MIT-0 -->
# Layout `xetile16_v0`

Alias: `xetile16`.

This layout groups a block-quantized matrix into tiles of 16 rows and 256 columns. Within a tile, equal fields of the 16
rows are next to each other, so one 64-byte read returns the same 32-bit field of all 16 rows. The layout is a bijection
on 16-bit halfwords. No value is computed or converted.

The key words "must", "must not" and "may" state requirements. `/` is integer division (floor) and `%` its remainder. All
indices start at 0.

## 1. Terms

| Symbol | Meaning |
| --- | --- |
| `N`, `K` | rows and columns of the matrix. Columns are the contiguous dimension of the source |
| halfword | 2 bytes at an even offset of the matrix, moved together in their original order |
| row slice | the bytes of 256 consecutive columns of one row, starting at a multiple of 256 |
| tile | 16 row slices, one above the other |
| band | 16 consecutive rows, starting at a multiple of 16, over all `K` columns |
| `bhw` | halfwords in a row slice (`block_hw` in the table) |
| `F` | 32-bit fields in a row slice (`dword_fields` in the table) |
| tail | the `bhw - 2F` halfwords of a row slice that belong to no 32-bit field |

A shape is valid when `N > 0`, `N % 16 == 0`, `K > 0`, `K % 256 == 0` and `K <= 1048576`.

## 2. Types

| Type | `type_id` | `block_elems` | `native_block_bytes` | `block_bytes_per_256` | `block_hw` | `dword_fields` | `tile_dw` | `hw_tail_rule`: source halfwords |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Q4_0` | 2 | 32 | 18 | 144 | 72 | 32 | 576 | `0, 9, 18, 27, 36, 45, 54, 63` |
| `Q2_K` | 10 | 256 | 84 | 84 | 42 | 21 | 336 | none |
| `Q3_K` | 11 | 256 | 110 | 110 | 55 | 27 | 440 | `54` |
| `Q4_K` | 12 | 256 | 144 | 144 | 72 | 36 | 576 | none |
| `Q6_K` | 14 | 256 | 210 | 210 | 105 | 52 | 840 | `104` |
| `IQ2_XXS` | 16 | 256 | 66 | 66 | 33 | 16 | 264 | `0` |
| `IQ2_XS` | 17 | 256 | 74 | 74 | 37 | 18 | 296 | `0` |
| `IQ3_XXS` | 18 | 256 | 98 | 98 | 49 | 24 | 392 | `0` |
| `IQ1_S` | 19 | 256 | 50 | 50 | 25 | 12 | 200 | `0` |
| `IQ3_S` | 21 | 256 | 110 | 110 | 55 | 27 | 440 | `0` |
| `IQ2_S` | 22 | 256 | 82 | 82 | 41 | 20 | 328 | `0` |
| `IQ4_XS` | 23 | 256 | 136 | 136 | 68 | 33 | 544 | `0, 1` |
| `IQ1_M` | 29 | 256 | 56 | 56 | 28 | 14 | 224 | none |
| `MXFP4` | 39 | 32 | 17 | 136 | 68 | 34 | 544 | none |
| `Q2_0` | 42 | 64 | 18 | 72 | 36 | 16 | 288 | `0, 9, 18, 27` |
| `MXFP8` | 44 | 32 | 33 | 264 | 132 | 66 | 1056 | none |

```text
block_bytes_per_256 = native_block_bytes * (256 / block_elems)
block_hw            = block_bytes_per_256 / 2
tile_dw             = 16 * block_hw / 2 = 8 * block_hw        (32-bit words in a tile)
```

Points that are easy to get wrong:

- **`IQ3_S` and `Q3_K` have the same sizes** (`110` bytes, `block_hw = 55`, `dword_fields = 27`) but different maps. The
  tail of `IQ3_S` is halfword `0`, the tail of `Q3_K` is halfword `54`. An implementation must select the map by type,
  never by block size. `IQ4_XS` and `MXFP4` also share a size (`136` bytes) and differ in both `dword_fields` and map.
- **`Q2_0` has 64-element blocks.** A row slice holds four blocks of 18 bytes (9 halfwords). `block_bytes_per_256` is 72,
  the native block is 18. Its tail is the first halfword of each block: `0, 9, 18, 27`.
- **`MXFP4` and `MXFP8` have odd-byte 32-element blocks** (`17` and `33` bytes respectively; `MXFP8` stores one E8M0 shared
  block exponent followed by 32 E4M3FN element codes). A row slice holds eight blocks. Halfwords cross the boundary
  between an even block and the next odd one, so a single block cannot be moved by itself.
- **`Q4_0` and `Q4_K` share `block_bytes_per_256 = 144`** (`block_hw = 72`), but `Q4_0` holds eight 18-byte blocks with
  eight FP16 scale tail halfwords (`0, 9, ..., 63`) whereas `Q4_K` has zero tail halfwords. Select the map by type.
- `type_id` is the number the reference header uses. Not every file format assigns these numbers the same way, `42` for
  `Q2_0` in particular. Exchange the type name.

## 3. Source

The source is the matrix in its native block format, row-major, without padding between blocks or rows. A row has
`(K/256) * bhw` halfwords. The layout does not depend on the meaning of the bytes in a block.

## 4. Map within a tile

Let `t` be the type. A tile has `16 * bhw` halfwords. `raw_field(t, d)` gives the first of the two row-slice halfwords
that form 32-bit field `d`, for `0 <= d < F`:

| Type | `raw_field(t, d)` |
| --- | --- |
| `Q4_K` | `8 + 2d` for `d < 32`; `2 + 2(d - 32)` for `32 <= d < 35`; `0` for `d = 35` |
| `Q3_K` | `16 + 2d` for `d < 16`; `2(d - 16)` for `16 <= d < 24`; `48 + 2(d - 24)` for `24 <= d < 27` |
| `Q2_K` | `8 + 2d` for `d < 16`; `2(d - 16)` for `16 <= d < 20`; `40` for `d = 20` |
| `IQ3_S` | `1 + 2d` for `d < 16`; `37 + 2(d - 16)` for `16 <= d < 24`; `33 + 2(d - 24)` for `24 <= d < 26`; `53` for `d = 26` |
| `IQ2_XXS` | `1 + 4d` for `d < 8`; `3 + 4(d - 8)` for `8 <= d < 16` |
| `IQ4_XS` | `4 + 2d` for `d < 32`; `2` for `d = 32` |
| `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ1_S` | `1 + 2d` |
| `IQ1_M`, `MXFP4`, `Q6_K`, `MXFP8` | `2d` |
| `Q2_0`, `Q4_0` | `9 * (d / 4) + 1 + 2 * (d % 4)` |

`raw_pos(t, i) = (row, field)` gives the source of tile halfword `i`, for `0 <= i < 16 * bhw`:

```text
if i < 32 * F:                      32-bit fields: field d for rows 0..15, then field d + 1
    row   = (i % 32) / 2
    field = raw_field(t, i / 32) + (i % 2)
else:                               tail: one halfword for rows 0..15, then the next
    j     = i - 32 * F
    row   = j % 16
    field = bhw - 1                 if t is Q3_K or Q6_K  (54 or 104)
            9 * (j / 16)            if t is Q2_0 or Q4_0
            j / 16                  for every other type
```

An unknown type, `d >= F` or `i >= 16 * bhw` is an error. An implementation must not substitute another type.

## 5. Tiles and bands

Bands follow one another in row order. Within a band, tiles follow one another in column order. For type `t` and width
`K`:

```text
row_hw  = (K/256) * bhw             halfwords in a row
tile_hw = 16 * bhw                  halfwords in a tile
band_hw = 16 * row_hw               halfwords in a band
(row, field)      = raw_pos(t, i)
band_map(t, K)[i] = row * row_hw + field            for 0 <= i < tile_hw
```

For band `a` (`0 <= a < N/16`), tile `b` (`0 <= b < K/256`) and tile halfword `i`, all relative to the start of band `a`:

```text
tiled = b * tile_hw + i
raw   = b * bhw + band_map(t, K)[i] = b * bhw + row * row_hw + field

packed_hw[a * band_hw + tiled] = raw_hw[a * band_hw + raw]
```

Halfword `h` is bytes `2h` and `2h + 1`. Unpacking uses the same equation from right to left. Both forms have

```text
packed_bytes = N * (K/256) * block_bytes_per_256
```

There is no padding, header or extra resident byte. Every entry of `band_map` fits 32 bits. The largest is
`8,110,211`, for `MXFP8` at `K = 1048576`.

With `K = 256` there is one tile and `row_hw = bhw`. Test `K >= 512` and `N >= 32` too, because an error in the tile or
band stride does not show at `16 x 256`.

## 6. Byte order

The two bytes of a halfword keep their order. The packed bytes therefore do not depend on the host. A consumer reads the
packed form as little-endian: bytes `4w .. 4w + 3` of a tile are 32-bit word `w`, and for `w < 16F` it holds field
`w / 16` of row `w % 16`, with halfword `raw_field` in the low half. Multi-byte values in the source, such as binary16
scales, are little-endian as well. Halfwords must be copied as raw bits, so that NaN payloads and `-0.0` survive.

## 7. Bijection

For each type, `raw_pos(t, .)` must hit every pair in `[0, 16) x [0, bhw)` exactly once. To prove it for one type, mark
`row * bhw + field` for all `16 * bhw` values of `i`. The proof fails if a pair is out of range or already marked. If it
does not fail, the map is one-to-one between two sets of equal size, so it is a bijection.

It then holds for any valid shape. Tile `b` of band `a` takes its halfwords from columns `256b .. 256b + 255` of rows
`16a .. 16a + 15`. These sets are disjoint and cover the matrix, and so do the packed ranges.

An implementation should run this check for all 16 types, at compile time or in a test.

## 8. Alignment

| Access | Alignment |
| --- | --- |
| packing and unpacking on the host: `src`, `dst` and `data` | 1 byte, when halfwords are moved with `memcpy` |
| `uint16_t *scratch` of the C99 reference header | `_Alignof(uint16_t)`, 2 bytes on common targets |
| consumer that reads 32-bit fields | 4 bytes at the start of the packed buffer |

The in-place functions of the reference header take scratch as `uint16_t *`. The caller must pass a pointer aligned for
that type, for example an array of `uint16_t` or memory from `malloc`. In C, converting a misaligned address to
`uint16_t *` is undefined behavior even if the function only copies bytes. The byte alignment of `data` does not extend
to `scratch`. The header does not check the alignment.

`tile_dw` is an integer for every type, so each tile starts at a multiple of 4 bytes from the start of the buffer.

## 9. Operations and scratch

| Operation | Buffers | Scratch |
| --- | --- | --- |
| pack or unpack a band out of place | separate `src` and `dst`, `2 * band_hw` bytes each | none |
| pack or unpack a matrix in place | one `data` buffer of `packed_bytes` | at least one band, from the caller |

```text
required_scratch_hw(t, K)  = (K/256) * 16 * block_hw                 halfwords
scratch bytes              = (K/256) * 16 * block_bytes_per_256
```

The in-place operation copies one band at a time to scratch and writes the permuted band back. Scratch does not depend on
`N`. The maximum is 17,301,504 bytes, for `MXFP8` at `K = 1048576`. A table of `band_map` takes at most
`2112 * 4 = 8,448` bytes more.

## 10. Failure

Tail policy: `fail_closed_reject`. A matrix whose shape is not valid stays in its native form; it is not padded. An
implementation must check all of the following before the first write to any data or scratch buffer, and report failure
if one holds:

- a null pointer;
- an unknown type or an invalid shape;
- scratch smaller than `required_scratch_hw`;
- two buffers that share a byte. For scratch, the whole range the caller declared counts, not only the part needed;
- a buffer whose address plus size wraps the address space.

Buffers that only touch (`end(a) == start(b)`) are valid. Addresses must be compared as integers.

## 11. Conformance

- C99 reference: [`ikc_xetile16.h`](../reference/ikc_xetile16.h).
- Vectors: `tools/ikc/vectors/`, all 16 types at `16 x 256` and `IQ1_S` at `32 x 512`, with sizes and SHA-256 digests in
  `manifest.json`.
- `ikc check-layout xetile16 [--type TYPE] --cmd CMD` tests another packer. It runs `CMD pack|unpack TYPE N K IN OUT`
  on the vectors, and on a generated `32 x 512` matrix of each type.

A packer conforms for a type when it reproduces the packed and raw bytes of all these cases of that type, and refuses the
inputs of section 10. The cases do not test the refusals. A packer that supports only some types must refuse the others.
