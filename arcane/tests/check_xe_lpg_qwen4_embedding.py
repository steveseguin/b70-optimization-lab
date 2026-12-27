"""Check Qwen4 UD-Q4_K_XL host embedding reads without allocating an 11.52 GB buffer."""
import argparse
import hashlib
import json
import mmap
from pathlib import Path
import random
import struct
import time


def inspect(path):
    with path.open("rb") as stream:
        def read(fmt):
            return struct.unpack("<" + fmt, stream.read(struct.calcsize("<" + fmt)))

        def string():
            return stream.read(read("Q")[0]).decode("utf-8")

        magic, version, tensors, fields = read("4sIQQ")
        if (magic, version, tensors, fields) != (b"GGUF", 3, 1, 3):
            raise ValueError("Expected the second UD-Q4_K_XL shard")
        split = {}
        for _ in range(fields):
            key = string()
            kind, = read("I")
            split[key], = read({2: "H", 4: "I", 5: "i"}[kind])
        if split != {"split.no": 1, "split.count": 2, "split.tensors.count": 912}:
            raise ValueError(split)
        name = string()
        dims, width, rows, kind, rel = read("IQQIQ")
        if (name, dims, width, rows, kind, rel) != ("per_layer_token_embd.weight", 2, 128, 160003584, 20, 0):
            raise ValueError("Unexpected IQ4_NL table")
        offset = (stream.tell() + 31) & ~31
        stride = width // 32 * 18
        if path.stat().st_size != offset + rows * stride:
            raise ValueError("Unexpected file length")
        sample = [0, 1, rows - 1, rows - 2]
        for boundary in (4096, 65536, 2**31, 2**32, 2**33):
            pivot = (boundary - offset) // stride
            sample.extend(range(pivot - 1, pivot + 2))
        sample.extend(random.Random(265).sample(range(rows), 2048))
        indices = [offset + stride * index for index in sample]
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as table:
            start = time.perf_counter()
            mapped = [table[p:p + stride] for p in indices]
            elapsed = time.perf_counter() - start
            for p, expected in zip(indices, mapped):
                stream.seek(p)
                if len(expected) != stride or stream.read(stride) != expected:
                    raise AssertionError(f"Row mismatch at byte {p}")
        return dict(bytes=path.stat().st_size, rows=rows, row_bytes=stride, offset=offset,
                    reads=len(indices), mapped_ms=round(1000 * elapsed, 2),
                    sample_sha256=hashlib.sha256(b"".join(mapped)).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("embedding", type=Path)
    print(json.dumps(inspect(parser.parse_args().embedding)))
