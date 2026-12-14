#!/usr/bin/env python3
"""Issue #416 / #418 gate: opt-in exact-prefix disk checkpoints for Dense --serve workers.

Runs offline C++ Store/Session unit tests by default (host g++ only, no GPU), each
compiled twice: -O2 and -fsanitize=address,undefined. They cover format 2 (#418):
SHA-NI vs portable SHA-256 equality, clean option_mismatch for legacy format-1
entries, and a same-layout GGUF revision pair that the format-1 sampled digest
could not tell apart. Issue #422 adds differential tests of the overlapped
StreamedWeightsDigest against gguf_loaded_weights_digest (SHA-NI and scalar,
mapped and read_at, 1-3 window files, 1-byte flips, split shards, backpressure
with out-of-order uploads). Pass --live (or set ARCANE_TEST_CKPT_LIVE=1) after building
arcane/build/b70_engine to exercise the full Card-0 cross-process Qwen2.5-0.5B +
SmolLM2-135M live hardware matrix.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import queue
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest

TESTS_DIR = Path(__file__).resolve().parent
ARCANE_DIR = TESTS_DIR.parent
REPO_ROOT = ARCANE_DIR.parent
DEFAULT_ENGINE = ARCANE_DIR / "build" / "b70_engine"
DEFAULT_QWEN25 = Path(
    "/media/steve/extended-ssd/llm-models/canary-bench-p2/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf"
)
DEFAULT_SMOLLM2 = Path(
    "/media/steve/extended-ssd/llm-models/canary-bench-p2/SmolLM2-135M-Instruct-Q8_0.gguf"
)

LIVE_REQUESTED = False
DIGEST_LOG = "prefix checkpoints: weights digest over "

CPP_UNIT_SRC = r"""
#define B70_SHARED_HOST_ONLY 1
#include "dense_prefix_ckpt.hpp"
#include "gguf.hpp"
#include "tokenizer.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pc = b70::pckpt;
namespace fs = std::filesystem;

struct FakeGraph final : pc::GraphOps {
    int pos = 0;
    int ctx = 2048;
    int vocab = 32000;
    uint32_t flags = pc::kFlagEsimdHcUp;
    std::string block;
    std::string tag = "test/engine v1";
    std::vector<int32_t> hist;
    bool is_armed = false;
    uint32_t armed_pos = 0;
    std::vector<int32_t> armed_tokens;
    b70::PageAlignedBuffer<uint8_t> armed_payload;
    double armed_io_ms = 0.0;

    static constexpr uint64_t kLayers = 2, kKvHeads = 2, kHeadDim = 16;

    std::string runtime_block() const override { return block; }
    int current_pos() const override { return pos; }
    int max_ctx() const override { return ctx; }
    int vocab_size() const override { return vocab; }
    size_t history_size() const override { return hist.size(); }
    uint32_t prefill_flags() const override { return flags; }
    std::string engine_tag() const override { return tag; }
    uint64_t payload_bytes(uint32_t positions) override {
        return 4ull * positions * kLayers * kKvHeads * kHeadDim;
    }
    void snapshot(uint32_t positions, std::vector<int32_t>& tokens,
                  b70::PageAlignedBuffer<uint8_t>& payload) override {
        assert(positions > 0 && positions <= hist.size());
        tokens.assign(hist.begin(), hist.begin() + positions);
        const uint64_t bytes = payload_bytes(positions);
        payload.resize(bytes);
        for (uint64_t i = 0; i < bytes; ++i) {
            payload.data()[i] = static_cast<uint8_t>((i * 131u + positions * 17u) & 0xffu);
        }
    }
    void arm(uint32_t positions, std::vector<int32_t>&& tokens,
             b70::PageAlignedBuffer<uint8_t>&& payload, double io_ms) override {
        is_armed = true;
        armed_pos = positions;
        armed_tokens = std::move(tokens);
        armed_payload = std::move(payload);
        armed_io_ms = io_ms;
    }
    void disarm() noexcept override {
        is_armed = false;
        armed_pos = 0;
        armed_tokens.clear();
        armed_payload.reset();
    }
    bool armed() const noexcept override { return is_armed; }
};

static pc::Identity make_id(uint64_t seed) {
    pc::Identity id{};
    id.weights.total_bytes = 123456789ull + seed;
    id.weights.shard_count = 1;
    id.weights.full_digest.fill(static_cast<uint8_t>(seed & 0xffu));
    id.weights.arch = "qwen2";
    id.weights.dims = {2, 64, 128, 4, 2, 16, 16, 32000, 32768, 32768, 0};
    id.weights.float_bits = {0x358637bdu, 0x49742400u, 0x3f800000u};
    id.tokenizer.has_tokenizer = 1;
    id.tokenizer.tokenizer.fill(static_cast<uint8_t>((seed + 11) & 0xffu));
    id.tokenizer.has_gguf_meta = 1;
    id.tokenizer.gguf_meta.fill(static_cast<uint8_t>((seed + 29) & 0xffu));
    return id;
}

static std::string hexd(const pc::Digest& d) { return pc::hex(d.data(), d.size()); }

// SHA-NI (when the CPU has it) against the portable rounds, one-shot and in uneven pieces.
static void sha_differential() {
    // FIPS 180-4 / NIST known answers pin the scalar reference itself.
    struct Kat { std::string msg; const char* hex; };
    const Kat kats[] = {
        {"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
        {"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
        {"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
         "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"},
        {std::string(1000000, 'a'), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"},
    };
    for (const Kat& k : kats)
        for (const bool scalar : {true, false}) {
            pc::Sha256 h(scalar);
            h.update(k.msg.data(), k.msg.size());
            assert(hexd(h.finish()) == k.hex);
        }
    const bool hw = pc::Sha256().uses_sha_ni();
    assert(!pc::Sha256(true).uses_sha_ni());
    if (hw) std::puts("SHA-NI available: differential compares SHA-NI against the portable rounds");
    else std::puts("SKIPPED SHA-NI differential: this CPU/compiler has no SHA-NI; both sides run the portable rounds");

    std::mt19937_64 rng(418);
    std::vector<uint8_t> buf((2u << 20) + 64);
    for (auto& b : buf) b = static_cast<uint8_t>(rng());
    for (size_t n = 0; n <= 8193; ++n) {
        const uint8_t* p = buf.data() + (n % 7);   // unaligned starts too
        pc::Sha256 a, b(true);
        a.update(p, n);
        b.update(p, n);
        assert(a.finish() == b.finish());
    }
    const size_t big = 2u << 20;
    const pc::Digest ref = [&] { pc::Sha256 h(true); h.update(buf.data() + 1, big); return h.finish(); }();
    for (const size_t piece : {size_t{1}, size_t{3}, size_t{63}, size_t{64}, size_t{65}, size_t{4097}, size_t{1} << 20, big}) {
        for (const bool scalar : {false, true}) {
            if (scalar && piece < 63) continue;   // the scalar path is the reference; keep the ASan run short
            pc::Sha256 h(scalar);
            for (size_t off = 0; off < big; off += piece) h.update(buf.data() + 1 + off, std::min(piece, big - off));
            assert(h.finish() == ref);
        }
    }
    // finish() resets: the object hashes the next message from scratch.
    pc::Sha256 h;
    h.update("abc", 3);
    (void)h.finish();
    h.update("abc", 3);
    assert(hexd(h.finish()) == kats[1].hex);
    std::puts("PASS sha256 differential 0..8193 + 2 MiB");
}

// A format-1 (Wave-18N) header, byte for byte as the old encode_header wrote it.
static std::vector<uint8_t> encode_v1_header(const pc::Identity& idn, const std::string& id, uint32_t positions,
                                             uint64_t payload_bytes) {
    pc::ByteWriter w;
    w.raw(pc::kMagic, sizeof(pc::kMagic));
    w.u32(1);
    const uint32_t tag = pc::kEndianTag;
    w.raw(&tag, sizeof(tag));
    w.u32(0);
    w.u32(0);
    w.u64(idn.weights.total_bytes);   // v1: GGUF file size
    w.digest(idn.weights.full_digest);   // v1: sampled digest
    w.str(idn.weights.arch);
    for (const uint32_t v : idn.weights.dims) w.u32(v);
    for (const uint32_t v : idn.weights.float_bits) w.u32(v);
    w.u8(idn.tokenizer.has_tokenizer);
    w.digest(idn.tokenizer.tokenizer);
    w.u8(idn.tokenizer.has_gguf_meta);
    w.digest(idn.tokenizer.gguf_meta);
    const pc::RuntimeContract& c = idn.contract;
    for (const uint32_t v : {c.layout_version, c.kv_format, c.quality_mode, c.tp, c.wide_slots, c.prefill_flags}) w.u32(v);
    w.str(c.engine_tag);
    w.str(id);
    w.u32(positions);
    w.u64(uint64_t(positions) * 4u);
    w.u64(payload_bytes);
    const auto total = static_cast<uint32_t>(w.b.size() + 32);
    for (int i = 0; i < 4; ++i) w.b[size_t(16 + i)] = static_cast<uint8_t>(total >> (8 * i));
    w.digest(pc::sha256(w.b.data(), w.b.size()));
    return std::move(w.b);
}

static void legacy_v1_rejected(const fs::path& root, const pc::Identity& base_id) {
    static_assert(pc::kFormatVersion == 2);
    pc::Identity v1 = base_id;
    v1.contract.prefill_flags = pc::kFlagEsimdHcUp;
    v1.contract.engine_tag = "test/engine v1";
    const uint32_t positions = 10;
    const uint64_t payload = 4ull * positions * 2 * 2 * 16;
    const std::vector<uint8_t> hdr = encode_v1_header(v1, "legacy", positions, payload);
    pc::EntryHeader e;
    std::string detail;
    assert(pc::decode_header(hdr.data(), hdr.size(), e, detail) == pc::Miss::OptionMismatch);
    assert(detail == "format version 1");
    {
        std::vector<uint8_t> file = hdr;
        for (uint32_t i = 0; i < positions; ++i) {
            const int32_t t = int32_t(100 + i);
            const auto* b = reinterpret_cast<const uint8_t*>(&t);
            file.insert(file.end(), b, b + 4);
        }
        file.resize(file.size() + payload, 0x5a);
        const pc::Digest d = pc::sha256(file.data(), file.size());
        file.insert(file.end(), d.begin(), d.end());
        std::ofstream f(root / pc::entry_file_name("legacy"), std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
    }
    auto fg = std::make_unique<FakeGraph>();
    auto* raw = fg.get();
    pc::Session sess({root, 1u << 20}, base_id, std::move(fg));
    assert(sess.handle({"PC", "load", "legacy"}, {}).line.rfind("@@PCMISS option_mismatch ", 0) == 0);
    assert(!raw->armed());
    assert(sess.handle({"PC", "delete", "legacy"}, {}).line == "@@PCOK delete legacy removed=1");
    std::puts("PASS legacy format-1 entry -> option_mismatch");
}

// Everything open_prefix_ckpt binds, built the same way from a loaded GGUF.
static pc::Identity identity_of(const std::string& path, const std::string& ple = "") {
    const b70::GGUFFile g(path, ple);
    pc::Identity id;
    std::string err;
    const bool ok = pc::gguf_loaded_weights_digest(g, id.weights.total_bytes, id.weights.shard_count,
                                                   id.weights.full_digest, err);
    if (!ok) std::fprintf(stderr, "digest failed: %s\n", err.c_str());
    assert(ok && err.empty());
    pc::set_model_fields(id.weights, g.cfg);
    const auto tok = b70::GGUFTokenizer::from_gguf(path);
    id.tokenizer.has_tokenizer = 1;
    id.tokenizer.tokenizer = pc::tokenizer_digest(tok);
    id.tokenizer.has_gguf_meta = pc::gguf_metadata_digest(path, id.tokenizer.gguf_meta) ? 1 : 0;
    return id;
}

static void gguf_revision(const fs::path& root, const std::string& rev_a, const std::string& rev_b,
                          const std::string& side) {
    // The pair the format-1 identity could not tell apart: same size, sampled windows, metadata, tokenizer, table.
    uint64_t size_a = 0, size_b = 0;
    pc::Digest sample_a{}, sample_b{}, meta_a{}, meta_b{};
    std::string err;
    assert(pc::sample_file_digest(rev_a, size_a, sample_a, err) && pc::sample_file_digest(rev_b, size_b, sample_b, err));
    assert(size_a == size_b && size_a >= 640u * 1024u && sample_a == sample_b);
    assert(pc::gguf_metadata_digest(rev_a, meta_a) && pc::gguf_metadata_digest(rev_b, meta_b) && meta_a == meta_b);

    // Streaming whole-file digest == [u64 size | bytes] through the mapping and through read_at.
    uint64_t total = 0;
    pc::Digest file_a{}, file_b{};
    assert(pc::full_file_digest(rev_a, total, file_a, err) && total == size_a);
    assert(pc::full_file_digest(rev_b, total, file_b, err) && file_a != file_b);
    {
        b70::MappedFile mf(rev_a);
        pc::Sha256 h1;
        assert(pc::hash_mapped_file(h1, mf, err));
        assert(h1.finish() == file_a);
        pc::Sha256 h2;   // the pages released by the first pass fault back in unchanged
        assert(pc::hash_mapped_file(h2, mf, err));
        assert(h2.finish() == file_a);
        const uint8_t* keep = mf.data;
        mf.data = nullptr;   // the pread (read_at) path
        pc::Sha256 h3;
        const bool ok = pc::hash_mapped_file(h3, mf, err);
        mf.data = keep;
        assert(ok && h3.finish() == file_a);
    }

    const pc::Identity id_a = identity_of(rev_a), id_a2 = identity_of(rev_a), id_b = identity_of(rev_b);
    assert(id_a.weights == id_a2.weights);
    assert(id_a.weights.total_bytes == size_a && id_a.weights.shard_count == 1);
    assert(id_a.weights.arch == id_b.weights.arch && id_a.weights.dims == id_b.weights.dims &&
           id_a.weights.float_bits == id_b.weights.float_bits && id_a.weights.total_bytes == id_b.weights.total_bytes);
    assert(id_a.weights.full_digest != id_b.weights.full_digest);
    assert(id_a.tokenizer == id_b.tokenizer && id_a.tokenizer.has_tokenizer && id_a.tokenizer.has_gguf_meta);

    // A sidecar (--ple path) is a second shard: it changes the count, the total and the digest.
    const pc::Identity id_side = identity_of(rev_a, side);
    assert(id_side.weights.shard_count == 2 && id_side.weights.total_bytes == size_a + fs::file_size(side));
    assert(id_side.weights.full_digest != id_a.weights.full_digest);

    const fs::path dir = root / "rev";
    {
        auto fg = std::make_unique<FakeGraph>();
        fg->pos = 11;
        for (int i = 0; i < 11; ++i) fg->hist.push_back(40 + i);
        pc::Session sess({dir, 1u << 20}, id_a, std::move(fg));
        assert(sess.handle({"PC", "save", "rev"}, {}).line.rfind("@@PCOK save rev positions=10 ", 0) == 0);
    }
    {
        auto fg = std::make_unique<FakeGraph>();
        auto* raw = fg.get();
        pc::Session sess({dir, 1u << 20}, id_b, std::move(fg));
        assert(sess.handle({"PC", "load", "rev"}, {}).line.rfind("@@PCMISS model_mismatch ", 0) == 0);
        assert(!raw->armed());
    }
    {
        auto fg = std::make_unique<FakeGraph>();
        pc::Session sess({dir, 1u << 20}, id_side, std::move(fg));
        assert(sess.handle({"PC", "load", "rev"}, {}).line.rfind("@@PCMISS model_mismatch ", 0) == 0);
    }
    {
        auto fg = std::make_unique<FakeGraph>();
        auto* raw = fg.get();
        pc::Session sess({dir, 1u << 20}, id_a2, std::move(fg));
        assert(sess.handle({"PC", "load", "rev"}, {}).line.rfind("@@PCOK load rev positions=10 ", 0) == 0);
        assert(raw->armed() && raw->armed_tokens.front() == 40 && raw->armed_tokens.back() == 49);
    }
    std::puts("PASS same-layout GGUF revision -> model_mismatch, same revision -> hit");
}

// ---- Issue #422: StreamedWeightsDigest == gguf_loaded_weights_digest ------------------------------------------
struct FakeGguf {
    b70::MappedFile file;
    std::vector<std::unique_ptr<b70::MappedFile>> extra_files;
    std::unordered_map<std::string, b70::TensorInfo> tensors;
    explicit FakeGguf(const std::string& p) : file(p) {}
};

static void write_pattern(const fs::path& p, size_t size, uint64_t seed) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    std::vector<uint64_t> buf(size_t{1} << 17);   // 1 MiB
    uint64_t x = seed * 0x9e3779b97f4a7c15ull + 1;
    for (size_t done = 0; done < size;) {
        for (auto& v : buf) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            v = x;
        }
        const size_t n = std::min(size - done, buf.size() * sizeof(uint64_t));
        f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(n));
        done += n;
    }
    assert(f.good());
}

static void flip_byte(const fs::path& p, uint64_t off) {
    std::fstream f(p, std::ios::binary | std::ios::in | std::ios::out);
    f.seekg(static_cast<std::streamoff>(off));
    char c = 0;
    f.read(&c, 1);
    c = static_cast<char>(c ^ 0x01);
    f.seekp(static_cast<std::streamoff>(off));
    f.write(&c, 1);
    assert(f.good());
}

// Tensors of uneven sizes (some inside one window, some across several) cover [4096, size) of `mf`.
static void add_tensors(FakeGguf& g, const b70::MappedFile& mf, const std::string& prefix, size_t first = 4096) {
    static const size_t sizes[] = {3u << 20 | 5u, 700u << 10, 17u << 20 | 1u, 1u, 9u << 20, 65537u, 5u << 20};
    size_t off = first, i = 0;
    while (off < mf.size) {
        const size_t n = std::min(sizes[i % (sizeof(sizes) / sizeof(sizes[0]))], mf.size - off);
        b70::TensorInfo t;
        t.name = prefix + std::to_string(i);
        t.n_dims = 1;
        t.ne[0] = n;
        t.type = static_cast<uint32_t>(i % 3);
        t.offset = off - first;
        t.nbytes = n;
        t.host_ptr = mf.data + off;
        t.file_ptr = (&mf == &g.file) ? nullptr : &mf;
        g.tensors[t.name] = t;
        off += n;
        ++i;
    }
}

static std::vector<const b70::TensorInfo*> by_offset(const FakeGguf& g) {
    std::vector<const b70::TensorInfo*> v;
    for (const auto& kv : g.tensors) v.push_back(&kv.second);
    std::sort(v.begin(), v.end(), [](const b70::TensorInfo* a, const b70::TensorInfo* b) {
        return std::make_pair(a->file_ptr != nullptr, a->host_ptr) < std::make_pair(b->file_ptr != nullptr, b->host_ptr);
    });
    return v;
}

static volatile uint64_t g_sink = 0;
static void touch(const b70::TensorInfo& t) {   // the "upload": read every page of the tensor
    uint64_t s = 0;
    for (size_t i = 0; i < t.nbytes; i += 4096) s += t.host_ptr[i];
    s += t.host_ptr[t.nbytes - 1];
    g_sink = g_sink + s;
}

struct Ref {
    uint64_t total = 0;
    uint32_t shards = 0;
    pc::Digest d{};
};

static Ref reference(const FakeGguf& g) {
    Ref r;
    std::string err;
    const bool ok = pc::gguf_loaded_weights_digest(g, r.total, r.shards, r.d, err);
    if (!ok) std::fprintf(stderr, "reference digest failed: %s\n", err.c_str());
    assert(ok);
    return r;
}

enum class Order { File, Reverse, Interleaved };

// Expects every tensor, uploads them in `order`, and checks the streamed digest against `ref`.
static void stream_check(const FakeGguf& g, const Ref& ref, bool force_scalar, Order order, const char* what) {
    pc::StreamedWeightsDigest sd(force_scalar);
    std::string err;
    assert(sd.init_from_gguf(g, err));
    std::vector<const b70::TensorInfo*> ts = by_offset(g);
    for (const auto* t : ts) sd.expect_tensor(*t);
    assert(sd.start());
    if (order == Order::Reverse) std::reverse(ts.begin(), ts.end());
    if (order == Order::Interleaved) {
        std::vector<const b70::TensorInfo*> v;
        for (size_t i = 1; i < ts.size(); i += 2) v.push_back(ts[i]);
        for (size_t i = 0; i < ts.size(); i += 2) v.push_back(ts[i]);
        ts.swap(v);
    }
    for (const auto* t : ts) {
        touch(*t);
        sd.on_tensor_uploaded(*t);
    }
    Ref got;
    const bool ok = sd.finish(g, got.total, got.shards, got.d, err);
    if (!ok) std::fprintf(stderr, "streamed digest failed (%s): %s\n", what, err.c_str());
    assert(ok);
    if (got.d != ref.d) std::fprintf(stderr, "digest mismatch: %s\n", what);
    assert(got.d == ref.d && got.total == ref.total && got.shards == ref.shards);
    assert(sd.unreleased_windows() == 0);
    assert(sd.peak_unreleased_hashed() <= pc::kMaxAheadWindows);
    assert(sd.expected_tensors() == sd.uploaded_tensors());
}

// Every combination on one fixture: SHA-NI / scalar, three upload orders, and the unmapped (read_at) path.
static Ref stream_matrix(FakeGguf& g, const char* what, bool full = true) {
    const Ref ref = reference(g);
    stream_check(g, ref, false, Order::File, what);
    stream_check(g, ref, true, Order::Interleaved, what);
    if (full) {
        stream_check(g, ref, false, Order::Reverse, what);
        stream_check(g, ref, true, Order::File, what);
        // Unmapped shards hash through read_at; the table then records unknown absolute offsets, for both.
        std::vector<const uint8_t*> keep{g.file.data};
        for (auto& ef : g.extra_files) keep.push_back(ef->data);
        g.file.data = nullptr;
        for (auto& ef : g.extra_files) ef->data = nullptr;
        const Ref ref_unmapped = reference(g);
        stream_check(g, ref_unmapped, false, Order::File, what);
        stream_check(g, ref_unmapped, true, Order::Reverse, what);
        g.file.data = keep[0];
        for (size_t i = 0; i < g.extra_files.size(); ++i) g.extra_files[i]->data = keep[i + 1];
        assert(ref_unmapped.d != ref.d);
    }
    return ref;
}

static void streamed_digest_tests(const fs::path& root) {
    static_assert(pc::kStreamWindow == (size_t{16} << 20) && pc::kMaxAheadWindows == 4);
    const fs::path dir = root / "stream";
    fs::create_directories(dir);
    const size_t W = pc::kStreamWindow;

    // 1. A small file (< one window), exactly one window, and 33 MiB + 17 B (three windows, short tail).
    for (const auto& [name, size] : std::vector<std::pair<std::string, size_t>>{
             {"small", (5u << 20) + 7u}, {"exact", W}, {"multi", 2 * W + (1u << 20) + 17u}}) {
        const fs::path p = dir / (name + ".bin");
        write_pattern(p, size, size);
        FakeGguf g(p.string());
        add_tensors(g, g.file, "t.");
        stream_matrix(g, name.c_str());
        // A tensor table entry the digest cannot place (foreign owner) hashes as unknown in both.
        b70::MappedFile foreign(p.string());
        b70::TensorInfo t;
        t.name = "foreign";
        t.nbytes = 64;
        t.host_ptr = foreign.data;
        t.file_ptr = &foreign;
        g.tensors[t.name] = t;
        stream_matrix(g, (name + "+foreign").c_str(), false);
    }
    std::puts("PASS streamed digest == loaded digest: < 1 window, exactly 1 window, 33 MiB + 17 B");

    // 2. One flipped byte inside window 1 and inside window 2 changes the digest; streamed still matches.
    {
        const fs::path p = dir / "multi.bin";
        Ref base;
        {
            FakeGguf g(p.string());
            add_tensors(g, g.file, "t.");
            base = reference(g);
        }
        for (const uint64_t off : {uint64_t(W) + 12345u, uint64_t(2 * W) + 5u}) {
            flip_byte(p, off);
            FakeGguf g(p.string());
            add_tensors(g, g.file, "t.");
            const Ref r = stream_matrix(g, "flip", false);
            assert(r.d != base.d && r.total == base.total);
            flip_byte(p, off);
        }
    }
    std::puts("PASS streamed digest: 1-byte flips in window 1 and window 2 detected");

    // 3. Split shards and a --ple-style owner override (a primary-named tensor served by the extra shard).
    {
        const fs::path p0 = dir / "split0.bin", p1 = dir / "split1.bin";
        write_pattern(p0, W + (3u << 20) + 1u, 7);
        write_pattern(p1, (6u << 20) + 333u, 8);
        FakeGguf g(p0.string());
        g.extra_files.push_back(std::make_unique<b70::MappedFile>(p1.string()));
        add_tensors(g, g.file, "blk.");
        add_tensors(g, *g.extra_files[0], "shard1.", 0);
        b70::TensorInfo& ple = g.tensors["blk.1"];   // override: same name, bytes from the extra shard
        ple.file_ptr = g.extra_files[0].get();
        ple.host_ptr = g.extra_files[0]->data + 1000;
        ple.nbytes = 4096;
        const Ref r = stream_matrix(g, "split");
        assert(r.shards == 2 && r.total == fs::file_size(p0) + fs::file_size(p1));
    }
    std::puts("PASS streamed digest == loaded digest: split shards + owner override");

    // 4. Backpressure: > 5 windows, the uploads of the first four windows held back. The worker stops after kMaxAheadWindows
    //    hashed-but-unuploaded windows and resumes as uploads land (in an interleaved order).
    {
        const fs::path p = dir / "big.bin";
        write_pattern(p, 5 * W + (2u << 20) + 4099u, 9);
        FakeGguf g(p.string());
        add_tensors(g, g.file, "t.");
        const Ref ref = reference(g);
        for (const bool scalar : {false, true}) {
            pc::StreamedWeightsDigest sd(scalar);
            std::string err;
            assert(sd.init_from_gguf(g, err));
            std::vector<const b70::TensorInfo*> ts = by_offset(g);
            for (const auto* t : ts) sd.expect_tensor(*t);
            std::vector<const b70::TensorInfo*> tail, held;
            for (const auto* t : ts)
                (static_cast<size_t>(t->host_ptr - g.file.data) >= 4 * W ? tail : held).push_back(t);
            assert(!tail.empty() && held.size() >= 4);
            assert(sd.start());
            for (const auto* t : tail) {
                touch(*t);
                sd.on_tensor_uploaded(*t);
            }
            const auto t0 = std::chrono::steady_clock::now();
            while (sd.backpressure_waits() == 0 &&
                   std::chrono::steady_clock::now() - t0 < std::chrono::seconds(60))
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            assert(sd.backpressure_waits() > 0);
            assert(sd.peak_unreleased_hashed() == pc::kMaxAheadWindows);
            std::vector<const b70::TensorInfo*> order;
            for (size_t i = 1; i < held.size(); i += 2) order.push_back(held[i]);
            for (size_t i = 0; i < held.size(); i += 2) order.push_back(held[i]);
            for (const auto* t : order) {
                touch(*t);
                sd.on_tensor_uploaded(*t);
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
            Ref got;
            assert(sd.finish(g, got.total, got.shards, got.d, err));
            assert(got.d == ref.d && got.total == ref.total && got.shards == ref.shards);
            assert(sd.unreleased_windows() == 0 && sd.peak_unreleased_hashed() <= pc::kMaxAheadWindows);
        }
        stream_check(g, ref, false, Order::Reverse, "big reverse");

        // An expected upload that never lands: finish() lifts the backpressure instead of waiting forever.
        {
            pc::StreamedWeightsDigest sd;
            std::string err;
            assert(sd.init_from_gguf(g, err));
            for (const auto* t : by_offset(g)) sd.expect_tensor(*t);
            assert(sd.start());
            Ref got;
            assert(sd.finish(g, got.total, got.shards, got.d, err));
            assert(got.d == ref.d && sd.unreleased_windows() == 0);
        }
        // Destroyed while the worker waits (an exception unwinding the graph): joins, no hang, no digest.
        {
            auto sd = std::make_unique<pc::StreamedWeightsDigest>();
            std::string err;
            assert(sd->init_from_gguf(g, err));
            for (const auto* t : by_offset(g)) sd->expect_tensor(*t);
            assert(sd->start());
            const auto t0 = std::chrono::steady_clock::now();
            while (sd->backpressure_waits() == 0 && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(60))
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            assert(sd->backpressure_waits() > 0);
            sd.reset();
        }
        // Protocol errors fail closed.
        {
            pc::StreamedWeightsDigest sd;
            std::string err;
            Ref got;
            assert(!sd.finish(g, got.total, got.shards, got.d, err) && !err.empty());
            assert(!sd.start());
        }
    }
    std::puts("PASS streamed digest backpressure: <= 4 windows ahead, out-of-order uploads, finish/abort never hang");

    // 5. Environment switches.
    {
        ::unsetenv("B70_PCKPT_OVERLAP_DIGEST");
        ::unsetenv("B70_PCKPT_PROFILE");
        assert(pc::overlap_digest_enabled() && !pc::profile_digest_enabled());
        for (const char* off : {"0", "false", "off", "OFF"}) {
            ::setenv("B70_PCKPT_OVERLAP_DIGEST", off, 1);
            assert(!pc::overlap_digest_enabled());
        }
        for (const char* on : {"1", "true", "on"}) {
            ::setenv("B70_PCKPT_PROFILE", on, 1);
            assert(pc::profile_digest_enabled());
        }
        ::unsetenv("B70_PCKPT_OVERLAP_DIGEST");
        ::unsetenv("B70_PCKPT_PROFILE");
        assert(pc::vm_hwm_kib() > 0);
        assert(pc::io_read_bytes() >= -1);
    }
    std::puts("PASS streamed digest env switches + /proc profile readers");
    fs::remove_all(dir);
}

// Issue #424: separate worker processes use the real v2 header and FakeGraph KV layout.
static int store_race(int argc, char** argv) {
    const std::string_view mode = argv[1];
    const fs::path dir = argv[2];
    const std::string id = argv[3];
    FakeGraph graph;
    auto identity = make_id(1);
    identity.contract.engine_tag = graph.engine_tag();
    identity.contract.prefill_flags = graph.prefill_flags();
    const uint64_t payload_bytes = argc >= 6 ? std::stoull(argv[5]) : graph.payload_bytes(10);
    const uint32_t positions = static_cast<uint32_t>(payload_bytes / graph.payload_bytes(1));
    assert(positions > 0 && payload_bytes == graph.payload_bytes(positions));
    const auto header = pc::encode_header({identity, id, positions, positions * sizeof(int32_t), payload_bytes});
    const auto bytes = pc::Store::entry_bytes(header.size(), positions, payload_bytes);
    pc::Store store({dir, argc >= 5 ? std::stoull(argv[4]) : bytes});
    if (mode == "--store-race-size") {
        std::printf("%" PRIu64 "\n", bytes);
    } else if (mode == "--store-race-writer") {
        // <dir> <id> [<max_bytes> <payload_bytes> [<pattern>]]
        const int pattern = argc >= 7 ? std::stoi(argv[6]) : 1;
        const std::vector<int32_t> tokens(positions, pattern);
        const std::vector<uint8_t> payload(payload_bytes, static_cast<uint8_t>(pattern));
        try {
            const auto result = store.save(header, id, tokens.data(), positions, payload.data(), payload_bytes);
            if (!result.error.empty()) {
                std::puts(result.error.c_str());
                return 1;
            }
            assert(result.file_bytes == bytes);
            std::printf("bytes=%" PRIu64 " evicted=%d\n", result.file_bytes, result.evicted);
        } catch (const fs::filesystem_error& e) {
            if (e.path2() == pc::entry_path(dir, id)) std::puts("rename failed");
            else if (e.path1() == dir / ".arcane-prefix-cache.lock") std::puts("lock failed");
            else throw;
            return 1;
        }
    } else if (mode == "--store-race-load") {
        const auto result = store.load(identity, id, graph.max_ctx(), graph.vocab_size(),
                                       [&](uint32_t n) { return graph.payload_bytes(n); });
        if (result.miss == pc::Miss::NotFound) {
            std::puts("not_found");
            return 0;
        }
        assert(result.miss == pc::Miss::None && result.positions == positions && result.file_bytes == bytes);
        const int pattern = result.tokens.at(0);
        assert(result.tokens == std::vector<int32_t>(positions, pattern));
        assert(result.payload.count == payload_bytes);
        for (size_t i = 0; i < payload_bytes; ++i) assert(result.payload.data()[i] == pattern);
        std::printf("pattern=%d\n", pattern);
    } else if (mode == "--store-race-remove") {
        std::printf("removed=%d\n", store.remove(id));
    } else if (mode == "--store-race-purge") {
        std::printf("removed=%d\n", store.purge());
    } else {
        return 2;
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 4 && std::string_view(argv[1]).starts_with("--store-race-")) return store_race(argc, argv);
    sha_differential();
    // 1. Strict id validation
    assert(pc::id_error("chat_01.v2-a").empty());
    for (const char* bad : {"", ".", "..", "../x", "a/b", "a\\b", "a b", "a:b"}) {
        assert(!pc::id_error(bad).empty());
    }
    assert(!pc::id_error(std::string(65, 'a')).empty());
    assert(pc::id_error(std::string(64, 'a')).empty());

    const fs::path root = fs::temp_directory_path() / "arcane_pckpt_unit_test";
    fs::remove_all(root);
    fs::create_directories(root);
    // Unrelated file must survive PC purge and LRU eviction.
    const fs::path keep_file = root / "notes.txt";
    { std::ofstream f(keep_file); f << "keep-me\n"; }

    // 2. Round-trip save -> unload -> fresh Session load -> exact payload
    const pc::Identity base_id = make_id(1);
    const uint64_t per_pos_bytes = 4ull * 2 * 2 * 16; // 256 B/pos
    uint64_t one_file_bytes = 0;
    {
        auto fg = std::make_unique<FakeGraph>();
        auto* raw = fg.get();
        raw->pos = 11;
        for (int i = 0; i < 11; ++i) raw->hist.push_back(100 + i);
        pc::Session sess({root, 4096}, base_id, std::move(fg));

        // Too short (< 2) rejected
        raw->pos = 1;
        raw->hist = {100};
        assert(sess.handle({"PC", "save", "too_short"}, {}).line.rfind("@@ERR bad_request PC:", 0) == 0);
        raw->pos = 11;
        raw->hist.resize(11);
        for (int i = 0; i < 11; ++i) raw->hist[size_t(i)] = 100 + i;

        // Invalid states rejected
        assert(sess.handle({"PC", "save", "../escape"}, {}).line.rfind("@@ERR bad_request PC:", 0) == 0);
        assert(sess.handle({"PC", "save", "x"}, {true, -1, false}).line == "@@ERR needs_reset");
        assert(sess.handle({"PC", "save", "x"}, {false, -1, true}).line.rfind("@@ERR bad_request PC:", 0) == 0);

        const auto rep = sess.handle({"PC", "save", "sess_a"}, {});
        assert(rep.line.rfind("@@PCOK save sess_a positions=10 ", 0) == 0);
        one_file_bytes = sess.store().total_bytes();
        assert(one_file_bytes > 10 * per_pos_bytes + 40);
    }

    // Load in fresh session, verify 1-short positions=10 & exact payload bytes
    {
        auto fg = std::make_unique<FakeGraph>();
        auto* raw = fg.get();
        pc::Session sess({root, 4096}, base_id, std::move(fg));
        assert(sess.handle({"PC", "load", "missing_id"}, {}).line.rfind("@@PCMISS not_found ", 0) == 0);
        assert(!raw->armed());

        const auto rep = sess.handle({"PC", "load", "sess_a"}, {});
        assert(rep.line.rfind("@@PCOK load sess_a positions=10 ", 0) == 0);
        assert(raw->armed() && raw->armed_pos == 10 && raw->armed_tokens.size() == 10);
        assert(raw->armed_tokens[0] == 100 && raw->armed_tokens[9] == 109);
        assert(raw->armed_payload.count == 10 * per_pos_bytes);
        for (uint64_t i = 0; i < raw->armed_payload.count; ++i) {
            assert(raw->armed_payload.data()[i] == static_cast<uint8_t>((i * 131u + 10u * 17u) & 0xffu));
        }

        // ctx_too_small check
        raw->disarm();
        raw->pos = 0;
        raw->ctx = 10;
        assert(sess.handle({"PC", "load", "sess_a"}, {}).line.rfind("@@PCMISS ctx_too_small ", 0) == 0);
        assert(!raw->armed() && raw->pos == 0);
    }

    // 3. Mismatch & corruption checks
    {
        auto fg1 = std::make_unique<FakeGraph>();
        pc::Identity bad_w = base_id; bad_w.weights.total_bytes += 1;
        pc::Session sw({root, 4096}, bad_w, std::move(fg1));
        assert(sw.handle({"PC", "load", "sess_a"}, {}).line.rfind("@@PCMISS model_mismatch ", 0) == 0);

        auto fg2 = std::make_unique<FakeGraph>();
        auto fg_d = std::make_unique<FakeGraph>();
        pc::Identity bad_d = base_id; bad_d.weights.full_digest[31] ^= 0x01u;
        pc::Session sd({root, 4096}, bad_d, std::move(fg_d));
        assert(sd.handle({"PC", "load", "sess_a"}, {}).line.rfind("@@PCMISS model_mismatch ", 0) == 0);

        auto fg_s = std::make_unique<FakeGraph>();
        pc::Identity bad_s = base_id; bad_s.weights.shard_count = 2;
        pc::Session ss({root, 4096}, bad_s, std::move(fg_s));
        assert(ss.handle({"PC", "load", "sess_a"}, {}).line.rfind("@@PCMISS model_mismatch ", 0) == 0);

        pc::Identity bad_t = base_id; bad_t.tokenizer.tokenizer[0] ^= 0xffu;
        pc::Session st({root, 4096}, bad_t, std::move(fg2));
        assert(st.handle({"PC", "load", "sess_a"}, {}).line.rfind("@@PCMISS tokenizer_mismatch ", 0) == 0);

        auto fg3 = std::make_unique<FakeGraph>();
        fg3->flags = 0;
        pc::Session so({root, 4096}, base_id, std::move(fg3));
        assert(so.handle({"PC", "load", "sess_a"}, {}).line.rfind("@@PCMISS option_mismatch ", 0) == 0);
    }

    // Corrupt trailer bit-flip & truncation
    const fs::path ckpt_a = root / pc::entry_file_name("sess_a");
    {
        std::vector<uint8_t> orig;
        {
            std::ifstream f(ckpt_a, std::ios::binary);
            orig.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        }
        auto flip = orig;
        flip[orig.size() - 50] ^= 0x01u;
        { std::ofstream f(ckpt_a, std::ios::binary | std::ios::trunc); f.write(reinterpret_cast<const char*>(flip.data()), flip.size()); }
        pc::Session s({root, 4096}, base_id, std::make_unique<FakeGraph>());
        assert(s.handle({"PC", "load", "sess_a"}, {}).line.rfind("@@PCMISS corrupt ", 0) == 0);

        // Truncate
        { std::ofstream f(ckpt_a, std::ios::binary | std::ios::trunc); f.write(reinterpret_cast<const char*>(orig.data()), orig.size() - 10); }
        assert(s.handle({"PC", "load", "sess_a"}, {}).line.rfind("@@PCMISS corrupt ", 0) == 0);

        // Restore
        { std::ofstream f(ckpt_a, std::ios::binary | std::ios::trunc); f.write(reinterpret_cast<const char*>(orig.data()), orig.size()); }
    }

    // 4. Max-bytes too-large guard + LRU eviction + delete + purge
    {
        auto fg = std::make_unique<FakeGraph>();
        auto* raw = fg.get();
        raw->pos = 11;
        for (int i = 0; i < 11; ++i) raw->hist.push_back(200 + i);
        // Budget fits 1 entry cleanly, rejects > budget, evicts 1 when saving a 2nd.
        pc::Session slim({root, one_file_bytes + 64}, base_id, std::move(fg));
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        const auto ev = slim.handle({"PC", "save", "sess_b"}, {});
        assert(ev.line.find("evicted=1") != std::string::npos);
        raw->pos = 0; raw->hist.clear();
        assert(slim.handle({"PC", "load", "sess_a"}, {}).line.rfind("@@PCMISS not_found ", 0) == 0);

        // Too-large entry does not touch sess_b
        pc::Session tiny({root, one_file_bytes - 1}, base_id, std::make_unique<FakeGraph>());
        auto* raw2 = new FakeGraph();
        raw2->pos = 11; raw2->hist.assign(11, 5);
        pc::Session tiny2({root, one_file_bytes - 1}, base_id, std::unique_ptr<pc::GraphOps>(raw2));
        assert(tiny2.handle({"PC", "save", "sess_c"}, {}).line.rfind("@@ERR prefix_ckpt_too_large ", 0) == 0);

        assert(slim.handle({"PC", "delete", "sess_b"}, {}).line == "@@PCOK delete sess_b removed=1");
        assert(slim.handle({"PC", "delete", "sess_b"}, {}).line == "@@PCOK delete sess_b removed=0");
        raw->pos = 11; raw->hist.assign(11, 200);
        assert(slim.handle({"PC", "save", "sess_d"}, {}).line.rfind("@@PCOK save sess_d ", 0) == 0);
        assert(slim.handle({"PC", "purge"}, {}).line == "@@PCOK purge removed=1");
        assert(fs::exists(keep_file));
    }

    legacy_v1_rejected(root, base_id);
    assert(fs::exists(keep_file));
    streamed_digest_tests(root);

    if (argc == 4) {
        gguf_revision(root, argv[1], argv[2], argv[3]);
    } else {
        std::puts("SKIPPED same-layout GGUF revision test: run with <rev_a.gguf> <rev_b.gguf> <sidecar.gguf>");
    }

    fs::remove_all(root);
    std::puts("PASS C++ host dense_prefix_ckpt unit tests");
    return 0;
}
"""


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_gguf(path: Path, tensors: list[tuple[str, list[int], bytes]], with_model: bool = True) -> None:
    """A valid little GGUF v3: llama hyperparameters, a GPT-2 byte tokenizer and F32 tensors (32-byte aligned)."""
    def kv_str(k: str, v: str) -> bytes:
        return _gguf_str(k) + struct.pack("<I", 8) + _gguf_str(v)

    def kv_u32(k: str, v: int) -> bytes:
        return _gguf_str(k) + struct.pack("<II", 4, v)

    def kv_f32(k: str, v: float) -> bytes:
        return _gguf_str(k) + struct.pack("<If", 6, v)

    def kv_arr(k: str, t: int, values: list[bytes]) -> bytes:
        return _gguf_str(k) + struct.pack("<IIQ", 9, t, len(values)) + b"".join(values)

    items: list[bytes] = []
    if with_model:
        direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
        toks, extra = [], 256
        for b in range(256):
            toks.append(chr(b if b in direct else extra))
            extra += b not in direct
        toks += ["ab", "<|endoftext|>"]
        items += [
            kv_str("general.architecture", "llama"),
            kv_str("general.name", "pckpt-418-revision"),
            kv_u32("llama.block_count", 2),
            kv_u32("llama.embedding_length", 64),
            kv_u32("llama.feed_forward_length", 128),
            kv_u32("llama.attention.head_count", 4),
            kv_u32("llama.attention.head_count_kv", 2),
            kv_u32("llama.context_length", 2048),
            kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5),
            kv_f32("llama.rope.freq_base", 10000.0),
            kv_str("tokenizer.ggml.model", "gpt2"),
            kv_str("tokenizer.ggml.pre", "llama-bpe"),
            kv_arr("tokenizer.ggml.tokens", 8, [_gguf_str(t) for t in toks]),
            kv_arr("tokenizer.ggml.merges", 8, [_gguf_str("a b")]),
            kv_arr("tokenizer.ggml.token_type", 5, [struct.pack("<i", t) for t in [1] * 257 + [3]]),
            kv_u32("tokenizer.ggml.eos_token_id", 257),
        ]
    info = b""
    offset = 0
    for name, ne, data in tensors:
        info += _gguf_str(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", d) for d in ne)
        info += struct.pack("<IQ", 0, offset)   # F32
        offset += (len(data) + 31) & ~31
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(items)) + b"".join(items) + info
    head += b"\0" * ((-len(head)) % 32)
    body = b""
    for _, _, data in tensors:
        body += data + b"\0" * ((-len(data)) % 32)
    path.write_bytes(head + body)


def write_revision_pair(td: Path) -> tuple[Path, Path, Path]:
    """rev_a / rev_b: one valid >= 640 KiB GGUF layout, equal in size, metadata, tokenizer, tensor table, first
    256 KiB, middle 64 KiB and last 64 KiB; they differ only at byte 300 KiB (inside token_embd.weight)."""
    n_embd, rows = 64, 4096   # 1 MiB of F32
    data = bytearray((i * 2654435761 >> 7) & 0xFF for i in range(n_embd * rows * 4))
    rev_a, rev_b, side = td / "rev_a.gguf", td / "rev_b.gguf", td / "side.gguf"
    write_gguf(rev_a, [("token_embd.weight", [n_embd, rows], bytes(data))])
    raw = bytearray(rev_a.read_bytes())
    k = 300 * 1024
    size = len(raw)
    assert size >= 640 * 1024
    head, mid0, tail0 = 256 * 1024, size // 2 - 32 * 1024, size - 64 * 1024
    assert head <= k < mid0 or mid0 + 64 * 1024 <= k < tail0, "byte 300 KiB must sit outside every v1 window"
    raw[k] ^= 0x01
    rev_b.write_bytes(bytes(raw))
    write_gguf(side, [("pckpt_side.weight", [8, 8], bytes(range(256)))], with_model=False)
    return rev_a, rev_b, side


def parse_kv_tokens(line: str) -> dict[str, str]:
    out = {}
    for tok in line.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


class DenseWorker:
    def __init__(self, engine: Path, model: Path, extra_args: list[str], card: int = 0):
        env = os.environ.copy()
        # Keep in-memory host cache off unless explicitly overridden so disk PC is isolated.
        env.setdefault("B70_HOST_CACHE", "0")
        cmd = [
            str(engine),
            "--model",
            str(model),
            "--card",
            str(card),
            "--ctx",
            "2048",
            "--serve",
            *extra_args,
        ]
        self.t_start = time.monotonic()
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self._q: queue.Queue[str | None] = queue.Queue()
        self._stderr_lines: list[str] = []
        self._out_thread = threading.Thread(target=self._pump_stdout, daemon=True)
        self._err_thread = threading.Thread(target=self._pump_stderr, daemon=True)
        self._out_thread.start()
        self._err_thread.start()
        self.cap_line = self._read_until("@@CAP", timeout=120.0)
        self.ready_line = self._read_until("@@READY", timeout=120.0)
        self.t_ready = time.monotonic()

    def _pump_stdout(self) -> None:
        assert self.proc.stdout is not None
        try:
            for line in self.proc.stdout:
                self._q.put(line)
        finally:
            self._q.put(None)

    def _pump_stderr(self) -> None:
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            self._stderr_lines.append(line.rstrip())

    def _readline(self, timeout: float = 60.0) -> str | None:
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            err = "\n".join(self._stderr_lines[-30:])
            raise TimeoutError(f"Worker timed out after {timeout:.1f}s; stderr:\n{err}")

    def _read_until(self, prefix: str, timeout: float = 120.0) -> str:
        deadline = time.monotonic() + timeout
        while True:
            rem = max(0.1, deadline - time.monotonic())
            line = self._readline(timeout=rem)
            if line is None:
                err = "\n".join(self._stderr_lines[-30:])
                raise RuntimeError(f"Worker exited while waiting for {prefix}; stderr:\n{err}")
            s = line.strip()
            if s.startswith(prefix):
                return s
            if s.startswith("@@ERR"):
                raise RuntimeError(f"Worker error waiting for {prefix}: {s}")

    def stderr_has(self, text: str, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        while True:
            if any(text in line for line in list(self._stderr_lines)):
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)

    def cmd(self, line: str, timeout: float = 60.0) -> str:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        reply = self._readline(timeout=timeout)
        if reply is None:
            err = "\n".join(self._stderr_lines[-30:])
            raise RuntimeError(f"EOF after {line!r}; stderr:\n{err}")
        return reply.strip()

    def tokenize(self, text: str) -> list[int]:
        rep = self.cmd("E " + text.encode("utf-8").hex())
        if rep == "@@IDS":
            return []
        if not rep.startswith("@@IDS "):
            raise RuntimeError(f"Unexpected E reply: {rep}")
        return [int(x) for x in rep.split()[1:]]

    def feed(self, toks: list[int]) -> tuple[dict[str, str], float]:
        t0 = time.monotonic()
        rep = self.cmd("F " + " ".join(str(t) for t in toks), timeout=120.0)
        wall_ms = (time.monotonic() - t0) * 1000.0
        if not rep.startswith("@@FED "):
            raise RuntimeError(f"Unexpected F reply: {rep}")
        parts = rep.split()
        info = {"count": parts[1], "next_tok": parts[2], "ms": parts[3]}
        info.update(parse_kv_tokens(" ".join(parts[4:])))
        return info, wall_ms

    def gen(self, max_toks: int = 24) -> tuple[list[int], float]:
        assert self.proc.stdin is not None
        t0 = time.monotonic()
        t_first = None
        out: list[int] = []
        self.proc.stdin.write(f"G {max_toks}\n")
        self.proc.stdin.flush()
        deadline = time.monotonic() + 120.0
        while True:
            rem = max(0.1, deadline - time.monotonic())
            line = self._readline(timeout=rem)
            if line is None:
                err = "\n".join(self._stderr_lines[-30:])
                raise RuntimeError(f"EOF in G; stderr:\n{err}")
            s = line.strip()
            if s.startswith("@@TOK "):
                if t_first is None:
                    t_first = time.monotonic()
                out.append(int(s.split()[1]))
            elif s.startswith("@@EOS "):
                if t_first is None:
                    t_first = time.monotonic()
                out.append(int(s.split()[1]))
            elif s.startswith("@@DONE "):
                break
            elif s.startswith("@@ERR"):
                raise RuntimeError(f"Error in G: {s}")
        first_ms = ((t_first or time.monotonic()) - t0) * 1000.0
        return out, first_ms

    def close(self) -> None:
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.write("Q\n")
                self.proc.stdin.flush()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                pass
        finally:
            for stream in (self.proc.stdout, self.proc.stderr, self.proc.stdin):
                if stream:
                    try:
                        stream.close()
                    except Exception:
                        pass
            self._out_thread.join(timeout=1.0)
            self._err_thread.join(timeout=1.0)


class DensePrefixCkptOfflineTests(unittest.TestCase):
    """Host C++ only: never touches a GPU."""

    FLAVOURS = {
        "O2": ["-O2"],
        "asan_ubsan": ["-O1", "-g", "-fno-omit-frame-pointer", "-fsanitize=address,undefined",
                       "-fno-sanitize-recover=undefined"],
        "tsan": ["-O1", "-g", "-fno-omit-frame-pointer", "-fsanitize=thread"],
    }

    def test_store_mutation_lock_contract(self) -> None:
        source = (ARCANE_DIR / "include/runtime/dense_prefix_ckpt.hpp").read_text(encoding="utf-8")
        lock = source.split("class StoreMutationLock {", 1)[1].split("struct StoreConfig", 1)[0]
        acquire, release = lock.split("~StoreMutationLock()", 1)
        for fragment in (
            "#ifdef _WIN32", "::CreateFileW(", "FILE_SHARE_READ | FILE_SHARE_WRITE", "OPEN_ALWAYS",
            "::LockFileEx(file_, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &range)", "::GetLastError()",
            "::CloseHandle(file_)", "file_ = INVALID_HANDLE_VALUE", "::open(",
            "O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW", "::flock(fd_, LOCK_EX)",
            "while (rc < 0 && errno == EINTR)", "::close(fd_)", "fd_ = -1",
        ):
            self.assertIn(fragment, acquire)
        for fragment in (
            "if (file_ != INVALID_HANDLE_VALUE)", "::UnlockFileEx(file_, 0, 1, 0, &range)",
            "::CloseHandle(file_)", "file_ = INVALID_HANDLE_VALUE", "if (fd_ >= 0)", "::close(fd_)", "fd_ = -1",
        ):
            self.assertIn(fragment, release.split("private:", 1)[0])

    def _check_concurrent_budget(self, exe: Path, td: Path, env: dict[str, str]) -> None:
        def command(cache, mode, key, *args):
            return [str(exe), f"--store-race-{mode}", str(cache), key, *map(str, args)]

        def run(cache, mode, key, *args, expected_rc=0):
            result = subprocess.run(command(cache, mode, key, *args), capture_output=True, text=True,
                                    env=env, timeout=15)
            self.assertEqual(result.returncode, expected_rc, msg=result.stderr or result.stdout)
            return result.stdout.strip()

        def check_cache(cache, expected_sizes):
            committed = [p for p in cache.glob("ckpt_*.arcpckp") if p.is_file()]
            self.assertCountEqual([p.stat().st_size for p in committed], expected_sizes)
            self.assertEqual(list(cache.glob("*.tmp.*")), [])

        def race(cache, workers, staged_sizes, committed_sizes):
            # Hold the native lock independently. Writers must finish staging, but no
            # worker may publish, delete or purge until the parent releases the lock.
            children = []
            lock_path = cache / ".arcane-prefix-cache.lock"
            try:
                with lock_path.open("a+b") as lock:
                    if os.name == "nt":
                        import msvcrt
                        lock.seek(0)
                        msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(lock, fcntl.LOCK_EX)
                    inode = lock_path.stat().st_ino
                    for args in workers:
                        children.append(subprocess.Popen(command(cache, *args), stdout=subprocess.PIPE,
                                                         stderr=subprocess.PIPE, text=True, env=env))
                    deadline = time.monotonic() + 15
                    while True:
                        for child in children:
                            if child.poll() is not None:
                                self.fail(f"worker finished while locked: {child.communicate()}")
                        staged = [p.stat().st_size for p in cache.glob("*.tmp.*")]
                        if sorted(staged) == sorted(staged_sizes):
                            break
                        self.assertLess(time.monotonic(), deadline, f"incomplete staging: {staged}")
                        time.sleep(0.01)
                    self.assertEqual(sum(staged), sum(staged_sizes))
                    for child in children:
                        with self.assertRaises(subprocess.TimeoutExpired):
                            child.wait(timeout=0.1)
                    self.assertCountEqual([p.stat().st_size for p in cache.glob("ckpt_*.arcpckp")], committed_sizes)
                replies = []
                for child in children:
                    out, err = child.communicate(timeout=15)
                    self.assertEqual(child.returncode, 0, msg=err or out)
                    replies.append(out.strip())
                self.assertEqual(lock_path.stat().st_ino, inode)
                return replies
            finally:
                for child in children:
                    if child.poll() is None:
                        child.kill()
                    child.communicate()

        # The encoded header includes the id, so query each case's exact one-entry cap.
        payload = 10 * 256
        for first, second in (("sess_a", "sess_b"), ("same_id", "same_id")):
            cache = td / first
            cache.mkdir()
            size = int(run(cache, "size", first))
            replies = race(cache, [("writer", first, size, payload, 1), ("writer", second, size, payload, 2)],
                           [size, size], [])
            self.assertCountEqual(replies, [f"bytes={size} evicted=0", f"bytes={size} evicted={int(first != second)}"])
            check_cache(cache, [size])
            if first == second:
                self.assertIn(run(cache, "load", first), ("pattern=1", "pattern=2"))
            else:
                self.assertIn((run(cache, "load", first), run(cache, "load", second)),
                              (("pattern=1", "not_found"), ("not_found", "pattern=2")))

        cache = td / "serial"
        size = int(run(cache, "size", "a"))
        self.assertEqual(run(cache, "writer", "a"), f"bytes={size} evicted=0")
        time.sleep(0.02)
        self.assertEqual(run(cache, "writer", "b"), f"bytes={size} evicted=1")
        self.assertEqual(run(cache, "load", "a"), "not_found")
        self.assertEqual(run(cache, "load", "b"), "pattern=1")
        check_cache(cache, [size])

        for operation in ("remove", "purge"):
            cache = td / operation
            self.assertEqual(run(cache, operation, "a"), "removed=0")
            self.assertFalse(cache.exists())
            run(cache, "writer", "a")
            replies = race(cache, [("writer", "a", size, payload, 2), (operation, "a")], [size], [size])
            self.assertEqual(replies, [f"bytes={size} evicted=0", "removed=1"])
            # If deletion ran first, only the replacement can survive.
            result = run(cache, "load", "a")
            self.assertIn(result, ("not_found", "pattern=2"))
            check_cache(cache, [] if result == "not_found" else [size])

        cache = td / "errors"
        size = int(run(cache, "size", "keep"))
        run(cache, "writer", "keep")
        keep = next(cache.glob("ckpt_*.arcpckp"))
        original = keep.read_bytes()
        self.assertEqual(run(cache, "writer", "keep", size, payload * 2, expected_rc=1), "prefix_ckpt_too_large")
        check_cache(cache, [size])
        # Leave room for both entries so the failure exercises rename without first evicting keep.
        conflict = cache / f"ckpt_{hashlib.sha256(b'fail').hexdigest()}.arcpckp"
        conflict.mkdir()
        self.assertEqual(run(cache, "writer", "fail", 2 * size, payload, expected_rc=1), "rename failed")
        check_cache(cache, [size])
        self.assertEqual(keep.read_bytes(), original)
        self.assertEqual(run(cache, "load", "keep"), "pattern=1")

        cache = td / "lock-error"
        (cache / ".arcane-prefix-cache.lock").mkdir(parents=True)
        self.assertEqual(run(cache, "writer", "a", expected_rc=1), "lock failed")
        check_cache(cache, [])

    def _tsan_compiler(self, td: Path) -> str:
        # Some hosts can link TSan but cannot reserve its shadow memory at startup.
        oneapi = Path(os.environ.get("ONEAPI_ROOT", "/opt/intel/oneapi"))
        candidates = [os.environ["CXX_HOST"]] if os.environ.get("CXX_HOST") else [
            "clang++", str(oneapi / "compiler/latest/bin/compiler/clang++"), "g++",
        ]
        probe = td / "tsan_probe"
        errors = []
        for candidate in candidates:
            compiler = shutil.which(candidate)
            if not compiler:
                continue
            res = subprocess.run([compiler, "-std=c++20", "-pthread", "-fsanitize=thread", "-x", "c++",
                                  "-", "-o", str(probe)], input="int main() {}", text=True, capture_output=True)
            if res.returncode == 0:
                res = subprocess.run([str(probe)], text=True, capture_output=True, timeout=15)
                if res.returncode == 0:
                    return compiler
            errors.append(f"{compiler}: {res.stderr.strip() or res.returncode}")
        self.skipTest("ThreadSanitizer probe failed: " + " / ".join(errors))

    def _run(self, flavour: str) -> None:
        compiler = os.environ.get("CXX_HOST") or shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            self.skipTest("No host C++20 compiler available")
        inc = ARCANE_DIR / "include"
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            if flavour == "tsan":
                compiler = self._tsan_compiler(tdp)
            src = tdp / "test_pckpt.cpp"
            exe = tdp / f"test_pckpt_{flavour}"
            src.write_text(CPP_UNIT_SRC, encoding="utf-8")
            subprocess.run(
                [compiler, "-std=c++20", "-pthread", "-Wall", "-Wextra", *self.FLAVOURS[flavour],
                 f"-I{inc}", f"-I{inc / 'runtime'}", f"-I{inc / 'loaders'}", str(src), "-o", str(exe)],
                check=True,
            )
            env = os.environ.copy()
            env.setdefault("ASAN_OPTIONS", "detect_leaks=1:abort_on_error=1")
            env.setdefault("UBSAN_OPTIONS", "print_stacktrace=1:halt_on_error=1")
            self._check_concurrent_budget(exe, tdp, env)
            if flavour == "tsan":
                return
            rev_a, rev_b, side = write_revision_pair(tdp)
            res = subprocess.run([str(exe), str(rev_a), str(rev_b), str(side)], capture_output=True, text=True,
                                 env=env, timeout=600)
            self.assertEqual(res.returncode, 0, msg=f"stderr={res.stderr}\nstdout={res.stdout}")
            for line in res.stdout.splitlines():
                if line.startswith("SKIPPED") or line.startswith("SHA-NI"):
                    print(f"[{flavour}] {line}", flush=True)
            self.assertIn("PASS sha256 differential 0..8193 + 2 MiB", res.stdout)
            self.assertIn("PASS legacy format-1 entry -> option_mismatch", res.stdout)
            for line in (
                "PASS streamed digest == loaded digest: < 1 window, exactly 1 window, 33 MiB + 17 B",
                "PASS streamed digest: 1-byte flips in window 1 and window 2 detected",
                "PASS streamed digest == loaded digest: split shards + owner override",
                "PASS streamed digest backpressure: <= 4 windows ahead, out-of-order uploads, finish/abort never hang",
                "PASS streamed digest env switches + /proc profile readers",
            ):
                self.assertIn(line, res.stdout)
            self.assertIn("PASS same-layout GGUF revision -> model_mismatch, same revision -> hit", res.stdout)
            self.assertIn("PASS C++ host dense_prefix_ckpt unit tests", res.stdout)

    def test_cpp_host_store_and_session_O2(self) -> None:
        self._run("O2")

    def test_cpp_host_store_and_session_asan_ubsan(self) -> None:
        self._run("asan_ubsan")

    def test_cpp_host_concurrent_budget_tsan(self) -> None:
        self._run("tsan")


class DensePrefixCkptLiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not (LIVE_REQUESTED or os.environ.get("ARCANE_TEST_CKPT_LIVE") == "1"):
            raise unittest.SkipTest("Set ARCANE_TEST_CKPT_LIVE=1 or pass --live for live GPU tests")
        if not DEFAULT_ENGINE.is_file():
            raise RuntimeError(f"Missing engine binary: {DEFAULT_ENGINE}")
        if not DEFAULT_QWEN25.is_file() or not DEFAULT_SMOLLM2.is_file():
            raise RuntimeError("Missing Qwen2.5-0.5B or SmolLM2-135M GGUF for #416 live test")

    def test_live_prefix_checkpoint_roundtrip_and_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "pckpt"

            # 1. Default launch (no --prefix-cache-dir): prefix_ckpt=0 and zero files
            w0 = DenseWorker(DEFAULT_ENGINE, DEFAULT_QWEN25, [])
            try:
                self.assertIn("prefix_ckpt=0", w0.cap_line)
                self.assertEqual(w0.cmd("PC purge"), "@@ERR no_prefix_ckpt")
                # #418: no --prefix-cache-dir -> the weights are never hashed
                self.assertFalse(w0.stderr_has(DIGEST_LOG, timeout=0.5))
            finally:
                w0.close()

            # 2. Ineligible launch (--kv q8_0 with --prefix-cache-dir): prefix_ckpt=0
            wq8 = DenseWorker(DEFAULT_ENGINE, DEFAULT_QWEN25, ["--kv", "q8_0", "--prefix-cache-dir", str(cdir)])
            try:
                self.assertIn("prefix_ckpt=0", wq8.cap_line)
                self.assertEqual(wq8.cmd("PC save a"), "@@ERR no_prefix_ckpt")
                self.assertFalse(wq8.stderr_has(DIGEST_LOG, timeout=0.5))
            finally:
                wq8.close()

            # 3. Unsaved session leaves 0 files; eligible session saves ~570 tok A, runs B, exits
            w1 = DenseWorker(DEFAULT_ENGINE, DEFAULT_QWEN25, ["--prefix-cache-dir", str(cdir)])
            try:
                self.assertIn("prefix_ckpt=1", w1.cap_line)
                # #418: an eligible worker binds checkpoints to a digest of every loaded weight byte
                self.assertTrue(w1.stderr_has(DIGEST_LOG), "\n".join(w1._stderr_lines[-20:]))
                base_para = (
                    "Review this deterministic Python compiler optimization snippet and explain how "
                    "constant propagation avoids redundant branch checks inside tight loops. "
                )
                toks_a: list[int] = []
                i = 0
                while len(toks_a) < 570:
                    toks_a = w1.tokenize(base_para * (20 + i))
                    i += 1
                toks_a = toks_a[:570]
                toks_b = w1.tokenize("Briefly list three prime numbers smaller than twenty.")
                toks_suf = w1.tokenize(" Continue with two concise bullet points on loop unrolling.")[:17]
                toks_a_plus = toks_a + toks_suf
                toks_changed = toks_a[:300] + w1.tokenize(" Completely different continuation branch.")

                # Golden greedy & seeded outputs on w1
                fed_a_cold, wall_cold_a_ms = w1.feed(toks_a)
                self.assertEqual(int(fed_a_cold["restored"]), 0)
                self.assertEqual(int(fed_a_cold["eval"]), len(toks_a))
                gen_a_cold, _ = w1.gen(24)

                # Unsaved session check: R and verify cdir empty
                self.assertEqual(w1.cmd("R"), "@@OK")
                self.assertFalse(cdir.exists() and any(cdir.iterdir()))

                # Now save exact A (stores len(A)-1 = 569 positions), switch to B, get cold A+17 and seeded
                fed_a_save, _ = w1.feed(toks_a)
                save_rep = w1.cmd("PC save sess_a")
                self.assertIn(f"positions={len(toks_a) - 1} ", save_rep)
                self.assertEqual(w1.cmd("R"), "@@OK")
                w1.feed(toks_b)
                w1.gen(12)

                self.assertEqual(w1.cmd("R"), "@@OK")
                fed_ap_cold, _ = w1.feed(toks_a_plus)
                gen_ap_cold, _ = w1.gen(24)

                self.assertEqual(w1.cmd("R"), "@@OK")
                self.assertEqual(w1.cmd("S seed=42 temp=0.7 top_k=40"), "@@OK")
                w1.feed(toks_a_plus)
                gen_ap_seeded_cold, _ = w1.gen(24)
            finally:
                w1.close()

            # Full cold reload baseline wall (process start -> model load -> F(A) -> first token)
            t_cold_proc0 = time.monotonic()
            wcold = DenseWorker(DEFAULT_ENGINE, DEFAULT_QWEN25, [])
            try:
                wcold.feed(toks_a)
                cold_gen, _ = wcold.gen(1)
                cold_start_to_first_ms = (time.monotonic() - t_cold_proc0) * 1000.0
                self.assertEqual(cold_gen[0], gen_a_cold[0])
            finally:
                wcold.close()

            # 4. Fresh process after unloading worker: PC load sess_a -> F(A), F(A+17) greedy & seeded, changed
            t_res_proc0 = time.monotonic()
            w2 = DenseWorker(DEFAULT_ENGINE, DEFAULT_QWEN25, ["--prefix-cache-dir", str(cdir)])
            try:
                self.assertTrue(w2.cmd("PC save ../bad").startswith("@@ERR bad_request"))
                load_rep = w2.cmd("PC load sess_a")
                self.assertTrue(load_rep.startswith(f"@@PCOK load sess_a positions={len(toks_a) - 1} "), load_rep)
                fed_res_a, wall_res_a_ms = w2.feed(toks_a)
                gen_res_a, _ = w2.gen(24)
                res_start_to_first_ms = (time.monotonic() - t_res_proc0) * 1000.0

                self.assertEqual(int(fed_res_a["restored"]), len(toks_a) - 1)
                self.assertEqual(int(fed_res_a["eval"]), 1)
                self.assertEqual(gen_res_a, gen_a_cold)

                # Replay A + 17 greedy
                self.assertEqual(w2.cmd("R"), "@@OK")
                self.assertTrue(w2.cmd("PC load sess_a").startswith("@@PCOK load "))
                fed_res_ap, wall_res_ap_ms = w2.feed(toks_a_plus)
                gen_res_ap, _ = w2.gen(24)
                self.assertEqual(int(fed_res_ap["restored"]), len(toks_a) - 1)
                self.assertEqual(int(fed_res_ap["eval"]), len(toks_a_plus) - (len(toks_a) - 1))
                self.assertEqual(gen_res_ap, gen_ap_cold)

                # Replay A + 17 seeded (exact deterministic parity across process unload)
                self.assertEqual(w2.cmd("R"), "@@OK")
                self.assertTrue(w2.cmd("PC load sess_a").startswith("@@PCOK load "))
                self.assertEqual(w2.cmd("S seed=42 temp=0.7 top_k=40"), "@@OK")
                fed_res_seed, _ = w2.feed(toks_a_plus)
                gen_res_seed, _ = w2.gen(24)
                self.assertEqual(int(fed_res_seed["restored"]), len(toks_a) - 1)
                self.assertEqual(gen_res_seed, gen_ap_seeded_cold)

                # Changed prompt falls back cleanly to cold replay (restored=0)
                self.assertEqual(w2.cmd("R"), "@@OK")
                self.assertEqual(w2.cmd("S temp=0"), "@@OK")
                self.assertTrue(w2.cmd("PC load sess_a").startswith("@@PCOK load "))
                fed_chg, _ = w2.feed(toks_changed)
                self.assertEqual(int(fed_chg["restored"]), 0)
                self.assertEqual(int(fed_chg["eval"]), len(toks_changed))

                # Corrupt checkpoint -> @@PCMISS corrupt, clean cold replay still succeeds
                ckpt_files = list(cdir.glob("ckpt_*.arcpckp"))
                self.assertEqual(len(ckpt_files), 1)
                orig_bytes = ckpt_files[0].read_bytes()
                ckpt_files[0].write_bytes(orig_bytes[:-16])
                self.assertEqual(w2.cmd("R"), "@@OK")
                self.assertTrue(w2.cmd("PC load sess_a").startswith("@@PCMISS corrupt "))
                fed_after_corrupt, _ = w2.feed(toks_b)
                self.assertEqual(int(fed_after_corrupt["restored"]), 0)
                ckpt_files[0].write_bytes(orig_bytes)

                # Save file size for eviction test below
                ckpt_size = len(orig_bytes)
            finally:
                w2.close()

            # 5. Different model (SmolLM2-135M) hits model_mismatch and replays cleanly
            w_other = DenseWorker(DEFAULT_ENGINE, DEFAULT_SMOLLM2, ["--prefix-cache-dir", str(cdir)])
            try:
                miss_rep = w_other.cmd("PC load sess_a")
                self.assertTrue(miss_rep.startswith("@@PCMISS model_mismatch "), miss_rep)
                sm_toks = w_other.tokenize("Hello from SmolLM2.")
                fed_sm, _ = w_other.feed(sm_toks)
                self.assertEqual(int(fed_sm["restored"]), 0)
                w_other.gen(8)
            finally:
                w_other.close()

            # 6. Delete, max-bytes LRU eviction & purge
            w3 = DenseWorker(
                DEFAULT_ENGINE,
                DEFAULT_QWEN25,
                ["--prefix-cache-dir", str(cdir), "--prefix-cache-max-bytes", str(ckpt_size + 4096)],
            )
            try:
                self.assertEqual(w3.cmd("PC delete sess_a"), "@@PCOK delete sess_a removed=1")
                self.assertTrue(w3.cmd("PC load sess_a").startswith("@@PCMISS not_found "))
                w3.feed(toks_a)
                self.assertTrue(w3.cmd("PC save evict_1").startswith("@@PCOK save evict_1 "))
                self.assertEqual(w3.cmd("R"), "@@OK")
                time.sleep(0.05)
                w3.feed(toks_a)
                ev2 = w3.cmd("PC save evict_2")
                self.assertIn("evicted=1", ev2)
                self.assertEqual(w3.cmd("R"), "@@OK")
                self.assertTrue(w3.cmd("PC load evict_1").startswith("@@PCMISS not_found "))
                self.assertEqual(w3.cmd("PC purge"), "@@PCOK purge removed=1")
            finally:
                w3.close()

            print(
                f"LIVE_CKPT_REPORT tokens={len(toks_a)} restored={len(toks_a)-1} "
                f"cold_feed_ms={fed_a_cold['ms']} res_feed_ms={fed_res_a['ms']} "
                f"restore_h2d_ms={fed_res_a.get('restore_ms')} res_ap17_ms={fed_res_ap['ms']} "
                f"cold_start_to_first_ms={cold_start_to_first_ms:.1f} "
                f"res_start_to_first_ms={res_start_to_first_ms:.1f} load_rep={load_rep!r}",
                flush=True,
            )


if __name__ == "__main__":
    if "--live" in sys.argv:
        LIVE_REQUESTED = True
        sys.argv.remove("--live")
    unittest.main(verbosity=2)
