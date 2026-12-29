// SPDX-License-Identifier: MIT-0
// LiquidAI LFM2.5-24B-A2B-DSpark-F16. The target supplies embeddings, scaled
// logits and committed activations. This component never samples target tokens.
#ifndef B70_LFM3_DSPARK_CORE_HPP
#define B70_LFM3_DSPARK_CORE_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#ifndef B70_SHARED_HOST_ONLY
#include <sycl/sycl.hpp>
#endif

namespace b70::lfm3::dspark {

inline constexpr int kLayers = 5, kTaps = 5, kHd = 64, kGqa = 4, kRank = 256;
inline constexpr int kBlock = 9, kContext = 131072, kVocab = 128000, kMask = 125017;
inline constexpr int kTapRows = 512;  // Lfm3Graph::MAX_PREFILL_CHUNK is currently 256.
inline constexpr std::array<int, kTaps> kTargetLayers{2, 10, 18, 26, 34};
inline constexpr float kTheta = 10000000.0f, kEps = 1e-5f, kScale = 0.125f;
inline constexpr int kTile = 128;
inline constexpr size_t kTensorCount = 62;
using Half = uint16_t;  // Raw IEEE binary16, including on a host without SYCL.

inline void require(bool ok, const char* msg) {
    if (!ok) throw std::invalid_argument(std::string("LFM DSpark: ") + msg);
}

// Shape variation is for in-memory tests only. The file reader always checks
// the complete production schema, even if a smaller context is requested.
struct Shape {
    int hidden = 2048, ff = 6144, vocab = kVocab, mask = kMask;
    int heads() const { return hidden / kHd; }
    int kv() const { return hidden / kGqa; }
    void check() const {
        require(hidden > 0 && hidden <= 2048 && hidden % (kHd * kGqa) == 0, "hidden width");
        require(ff > 0 && ff <= 6144 && vocab > 0 && vocab <= kVocab, "FFN or vocabulary");
        require(mask >= 0 && mask < vocab, "mask token");
    }
    bool operator==(const Shape&) const = default;
};

struct Layer {
    float *attn_norm, *q_norm, *k_norm, *ffn_norm;
    Half *q, *k, *v, *o, *gate, *up, *down;
};
struct Weights {
    Half *fc, *conf, *w1, *w2;
    float *enc_norm, *out_norm, *bias;
    std::array<Layer, kLayers> layer;
};
struct Tensor {
    std::string name;
    uint32_t type;  // GGML F32=0, F16=1
    int cols, rows; // rows=0 denotes a vector. [2304,1] is a matrix.
    size_t offset, bytes;
};

struct Candidate { float score; int32_t id; };
// A bad score poisons the entire row. For equal scores the lowest token ID
// wins, independent of work-group partitioning or merge order.
inline Candidate best(Candidate a, Candidate b) {
    if (a.id < 0) return a;
    if (b.id < 0) return b;
    return (b.score > a.score || (b.score == a.score && b.id < a.id)) ? b : a;
}
inline constexpr Candidate kEmpty{-std::numeric_limits<float>::infinity(), kVocab};
struct Result {
    int count, bad;
    float last;
    int32_t ids[kBlock];
    float confs[kBlock];
};
struct Stats {
    uint64_t draft_calls = 0, drafted_tokens = 0, early_stops = 0;
    float last_conf = 0;
};
struct Scratch {
    float *rot, *taps, *h, *xn, *q, *k, *v, *attn, *gate, *up, *logits, *parts;
    Half *keys, *values;
    Candidate* winners;
    Result* result;
    int* bad;
};

// One layout for sizing, the host oracle, and the device allocation. Shape
// bounds keep even the 131072-position case below 4 GiB. All strides are
// counts of elements unless explicitly named bytes.
class Layout {
    size_t bytes_ = 0;
    template<class T> T* reserve(size_t count) {
        bytes_ = (bytes_ + 31) & ~size_t(31);
        T* p = base ? reinterpret_cast<T*>(base + bytes_) : nullptr;
        bytes_ += count * sizeof(T);
        return p;
    }
    template<class T> void tensor(T*& p, std::string name, int cols, int rows = 0) {
        const size_t n = size_t(cols) * std::max(rows, 1);
        p = reserve<T>(n);
        const size_t len = n * sizeof(T);
        tensors.push_back({std::move(name), sizeof(T) == 2 ? 1u : 0u, cols, rows, bytes_ - len, len});
    }
public:
    const Shape shape;
    const int capacity;
    std::byte* const base;
    std::vector<Tensor> tensors;
    size_t weight_bytes = 0;
    Weights w{};
    Scratch s{};
    size_t bytes() const { return bytes_; }
    explicit Layout(int max_ctx, Shape dims = {}, std::byte* storage = nullptr)
        : shape(dims), capacity(max_ctx), base(storage) {
        static_assert(sizeof(size_t) >= 8);
        shape.check();
        require(capacity > 0 && capacity <= kContext, "context capacity");
        const int e = shape.hidden, d = shape.kv(), f = shape.ff;
        tensor(w.bias, "conf_proj.bias", 1);
        tensor(w.conf, "conf_proj.weight", e + kRank, 1);
        tensor(w.fc, "fc.weight", kTaps * e, e);
        tensor(w.enc_norm, "enc.output_norm.weight", e);
        for (int i = 0; i < kLayers; ++i) {
            auto& l = w.layer[i];
            const std::string p = "blk." + std::to_string(i) + ".";
            tensor(l.attn_norm, p + "attn_norm.weight", e);
            tensor(l.q, p + "attn_q.weight", e, e);
            tensor(l.k, p + "attn_k.weight", e, d);
            tensor(l.v, p + "attn_v.weight", e, d);
            tensor(l.q_norm, p + "attn_q_norm.weight", kHd);
            tensor(l.k_norm, p + "attn_k_norm.weight", kHd);
            tensor(l.o, p + "attn_output.weight", e, e);
            tensor(l.ffn_norm, p + "ffn_norm.weight", e);
            tensor(l.gate, p + "ffn_gate.weight", e, f);
            tensor(l.up, p + "ffn_up.weight", e, f);
            tensor(l.down, p + "ffn_down.weight", f, e);
        }
        tensor(w.w1, "markov_w1.weight", kRank, shape.vocab);
        tensor(w.w2, "markov_w2.weight", kRank, shape.vocab);
        tensor(w.out_norm, "output_norm.weight", e);
        weight_bytes = bytes_;
        const size_t rows = std::max(kBlock, std::min(capacity, kTapRows));
        s.rot = reserve<float>(rows * kHd);
        // Verification may stage more rows than will fit in the cache.
        s.taps = reserve<float>(size_t(kTapRows) * kTaps * e);
        s.h = reserve<float>(rows * e);
        s.xn = reserve<float>(rows * e);
        s.q = reserve<float>(kBlock * e);
        s.k = reserve<float>(rows * d);
        s.v = reserve<float>(rows * d);
        s.attn = reserve<float>(kBlock * e);
        s.gate = reserve<float>(kBlock * f);
        s.up = reserve<float>(kBlock * f);
        s.logits = reserve<float>(kBlock * shape.vocab);
        const size_t parts = (capacity + kBlock + kTile - 1) / kTile;
        s.parts = reserve<float>(parts * kBlock * shape.heads() * (kHd + 2));
        s.keys = reserve<Half>(size_t(kLayers) * capacity * d);
        s.values = reserve<Half>(size_t(kLayers) * capacity * d);
        s.winners = reserve<Candidate>((shape.vocab + 3) / 4);
        s.result = reserve<Result>(1);
        s.bad = reserve<int>(1);
    }
};

class HostStorage {
    std::vector<std::byte> data_;
public:
    Layout layout;
    explicit HostStorage(int capacity, Shape shape = {})
        : data_(Layout(capacity, shape).bytes()), layout(capacity, shape, data_.data()) {}
    HostStorage(const HostStorage&) = delete;
    HostStorage& operator=(const HostStorage&) = delete;
};

// Bounded reader for the official v3 F16 sidecar. Parse the header once into
// offsets and keep the same open stream for the subsequent pageable upload.
class Gguf {
public:
    static constexpr size_t kFileBytes = 663691296;
    static constexpr size_t kHeaderBytes = 8225792; // through the 32-byte alignment pad
    using Offsets = std::array<size_t, kTensorCount>;
private:
    std::ifstream file_;
    Layout schema_{1};
    Offsets offsets_{};

    struct Cursor {
        std::span<const std::byte> data;
        size_t pos = 0;
        const std::byte* take(size_t n) {
            require(n <= data.size() - pos, "truncated header");
            const auto* p = data.data() + pos;
            pos += n;
            return p;
        }
        template<class T> T read() {
            T x;
            std::memcpy(&x, take(sizeof(x)), sizeof(x));
            return x;
        }
        std::string_view str() {
            const size_t n = read<uint64_t>();
            return {reinterpret_cast<const char*>(take(n)), n};
        }
    };

    static void metadata(Cursor& c) {
        using namespace std::literals;
        // Exactly 32 distinct keys. The three tokenizer arrays are walked in
        // place, with no per-token allocations or attacker-controlled sizes.
        static constexpr std::pair<std::string_view, uint32_t> ints[] = {
            {"dflash.block_count", kLayers}, {"dflash.context_length", kContext},
            {"dflash.embedding_length", 2048}, {"dflash.feed_forward_length", 6144},
            {"dflash.attention.head_count", 32}, {"dflash.attention.head_count_kv", 8},
            {"dflash.attention.key_length", kHd}, {"dflash.attention.value_length", kHd},
            {"general.file_type", 1}, {"dflash.block_size", kBlock}, {"general.quantization_version", 2},
            {"tokenizer.ggml.bos_token_id", 124894}, {"tokenizer.ggml.eos_token_id", 124900},
            {"tokenizer.ggml.padding_token_id", 124893}, {"tokenizer.ggml.mask_token_id", kMask}
        };
        static constexpr std::pair<std::string_view, std::string_view> strings[] = {
            {"general.architecture", "dflash"}, {"general.name", "LFM2.5-24B-A2B-DSpark"},
            {"general.size_label", "328M"}, {"general.type", "model"},
            {"tokenizer.ggml.model", "gpt2"}, {"tokenizer.ggml.pre", "lfm2"}, {"tokenizer.chat_template", ""}
        };
        std::array<std::string_view, 32> seen{};
        for (size_t i = 0; i < seen.size(); ++i) {
            const auto key = c.str();
            require(!key.empty() && std::find(seen.begin(), seen.end(), key) == seen.end(), "duplicate metadata");
            seen[i] = key;
            const auto t = c.read<uint32_t>();
            if (t == 4) {
                const auto v = c.read<uint32_t>();
                require(std::any_of(std::begin(ints), std::end(ints),
                    [&](auto p) { return key == p.first && v == p.second; }), "integer metadata");
            } else if (t == 8) {
                const auto v = c.str();
                require(std::any_of(std::begin(strings), std::end(strings),
                    [&](auto p) { return key == p.first && (p.second.empty() || v == p.second); }), "string metadata");
            } else if (t == 6) {
                const float v = c.read<float>();
                require((key == "dflash.rope.freq_base" && v == kTheta) ||
                        (key == "dflash.attention.layer_norm_rms_epsilon" && v == kEps), "float metadata");
            } else if (t == 7) {
                const auto v = c.read<uint8_t>();
                require(((key == "dflash.sample_from_anchor" || key == "dflash.has_confidence_head") && v == 1) ||
                        ((key == "tokenizer.ggml.add_bos_token" || key == "tokenizer.ggml.add_eos_token") && v == 0),
                        "boolean metadata");
            } else {
                require(t == 9, "unexpected metadata type");
                const auto elem = c.read<uint32_t>();
                const auto n = c.read<uint64_t>();
                if (key == "dflash.target_layers") {
                    require(elem == 5 && n == kTaps, "target layer array");
                    for (int layer : kTargetLayers) require(c.read<int32_t>() == layer + 1, "target layer");
                } else if (key == "tokenizer.ggml.token_type") {
                    require(elem == 5 && n == kVocab, "token types");
                    c.take(n * sizeof(int32_t));
                } else {
                    const bool tokens = key == "tokenizer.ggml.tokens";
                    require(elem == 8 && ((tokens && n == kVocab) ||
                            (key == "tokenizer.ggml.merges" && n == 293320)), "tokenizer array");
                    for (size_t j = 0; j < n; ++j) {
                        const auto text = c.str();
                        if (tokens && j == kMask) require(text == "[PAD125017]"sv, "mask spelling");
                    }
                }
            }
        }
    }

public:
    static Offsets parse(std::span<const std::byte> header, size_t file_bytes) {
        static_assert(std::endian::native == std::endian::little);
        require(file_bytes == kFileBytes && header.size() == kHeaderBytes, "sidecar length");
        Cursor c{header};
        require(c.read<uint32_t>() == 0x46554747 && c.read<uint32_t>() == 3, "GGUF magic/version");
        require(c.read<uint64_t>() == kTensorCount && c.read<uint64_t>() == 32, "GGUF counts");
        metadata(c);
        const Layout schema(1);
        Offsets offsets{};
        std::array<std::pair<size_t, size_t>, kTensorCount> ranges{};
        for (auto& range : ranges) {
            const auto name = c.str();
            const auto& ts = schema.tensors;
            const auto it = std::find_if(ts.begin(), ts.end(), [&](const Tensor& t) { return t.name == name; });
            require(it != ts.end(), "unknown tensor");
            const size_t index = size_t(it - ts.begin());
            require(!offsets[index], "duplicate tensor");
            require(c.read<uint32_t>() == (it->rows ? 2u : 1u) &&
                    c.read<uint64_t>() == size_t(it->cols) &&
                    (!it->rows || c.read<uint64_t>() == size_t(it->rows)) &&
                    c.read<uint32_t>() == it->type, "tensor shape/type");
            const size_t off = c.read<uint64_t>();
            require(off % 32 == 0 && off <= file_bytes - kHeaderBytes - it->bytes, "tensor outside file");
            offsets[index] = kHeaderBytes + off;
            range = {off, off + it->bytes};
        }
        require((c.pos + 31) / 32 * 32 == kHeaderBytes, "GGUF data start");
        std::sort(ranges.begin(), ranges.end());
        size_t next = 0;
        for (auto [start, end] : ranges) {
            require(start == next, "overlap or gap in tensor data");
            next = (end + 31) / 32 * 32;
        }
        require(next == file_bytes - kHeaderBytes, "tensor data length");
        return offsets;
    }

    explicit Gguf(const std::string& path) : file_(path, std::ios::binary | std::ios::ate) {
        require(file_ && file_.tellg() == std::streamoff(kFileBytes), "cannot open sidecar or wrong file size");
        std::vector<std::byte> header(kHeaderBytes);
        file_.seekg(0);
        file_.read(reinterpret_cast<char*>(header.data()), header.size());
        require(bool(file_), "header read");
        offsets_ = parse(header, kFileBytes);
    }
    const Offsets& offsets() const { return offsets_; }

    // The sink must finish using the chunk before returning.
    template<class Sink> void upload(Sink&& sink) {
        std::vector<std::byte> buf(4u << 20);
        for (size_t i = 0; i < offsets_.size(); ++i) {
            const auto& t = schema_.tensors[i];
            file_.seekg(std::streamoff(offsets_[i]));
            for (size_t j = 0; j < t.bytes; ) {
                const size_t n = std::min(buf.size(), t.bytes - j);
                file_.read(reinterpret_cast<char*>(buf.data()), n);
                require(bool(file_), "weight read");
                if (t.type == 1) {
                    for (size_t p = 0; p < n; p += 2) {
                        Half h;
                        std::memcpy(&h, buf.data() + p, 2);
                        require((h & 0x7c00u) != 0x7c00u, "nonfinite F16 weight");
                    }
                } else {
                    for (size_t p = 0; p < n; p += 4) {
                        float f;
                        std::memcpy(&f, buf.data() + p, 4);
                        require(std::isfinite(f), "nonfinite F32 weight");
                    }
                }
                sink(t.offset + j, buf.data(), n);
                j += n;
            }
        }
    }
};

// Calculate angles once per block on the host. Large positions retain their
// low bits, and the oracle and device use identical FP32 sin/cos tables.
inline void rotations(float* out, int pos, int rows) {
    for (int d = 0; d < kHd / 2; ++d) {
        const double freq = std::pow(double(kTheta), -2.0 * d / kHd);
        for (int r = 0; r < rows; ++r) {
            const double a = (pos + r) * freq;
            out[r * kHd + d] = float(std::cos(a));
            out[r * kHd + d + kHd / 2] = float(std::sin(a));
        }
    }
}

inline Half to_half(float x) { return std::bit_cast<Half>(static_cast<_Float16>(x)); }
inline float from_half(Half x) { return float(std::bit_cast<_Float16>(x)); }
inline float sigmoid(float x) {
    const float t = std::exp(-std::abs(x));
    return (x < 0 ? t : 1.0f) / (1.0f + t);
}

// Host reference. Mirror the reduction order for projections and the small
// heads. Attention deliberately uses a separate, unsplit softmax oracle.
template<int N, class F>
inline float cpu_sum(int n, F term) {
    std::array<float, N> a{};
    for (int i = 0; i < n; ++i) a[i % N] = term(i, a[i % N]);
    for (int s = N / 2; s; s /= 2)
        for (int i = 0; i < s; ++i) a[i] += a[i + s];
    return a[0];
}

struct Cpu {
    void drain() const noexcept {}
    void capture(float* dest, const float* src, int rows, int e) const {
        for (int r = 0; r < rows; ++r)
            std::copy_n(src + size_t(r) * e, e, dest + size_t(r) * kTaps * e);
    }
    void prepare(float* table, int pos, int rows) const { rotations(table, pos, rows); }
    void linear(const float* x, const Half* w, float* y, int rows, int in, int out, bool add = false) const {
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < out; ++j) {
                const float dot = cpu_sum<64>(in, [&](int i, float a) {
                    return std::fma(x[size_t(r) * in + i], from_half(w[size_t(j) * in + i]), a);
                });
                auto& dst = y[size_t(r) * out + j];
                dst = add ? dst + dot : dot;
            }
        }
    }
    void norm(const float* x, const float* w, float* y, int rows, int n) const {
        for (int r = 0; r < rows; ++r) {
            const float ss = cpu_sum<64>(n, [&](int i, float a) { return std::fma(x[i], x[i], a); });
            const float inv = 1.0f / std::sqrt(ss / n + kEps);
            for (int i = 0; i < n; ++i) y[i] = (x[i] * inv) * w[i];
            x += n;
            y += n;
        }
    }
    void rope(float* x, const float* w, const float* table, int rows, int width) const {
        norm(x, w, x, rows * (width / kHd), kHd);
        for (int r = 0; r < rows; ++r) {
            for (int h = 0; h < width; h += kHd) {
                auto* p = x + size_t(r) * width + h;
                for (int i = 0; i < 32; ++i) {
                    const float a = p[i], b = p[i + 32], c = table[i], s = table[i + 32];
                    p[i] = a * c - b * s;
                    p[i + 32] = a * s + b * c;
                }
            }
            table += kHd;
        }
    }
    void begin_store(int* bad) const { *bad = 0; }
    void store(const float* k, const float* v, Half* ck, Half* cv, size_t n, int* bad) const {
        for (size_t i = 0; i < n; ++i) {
            ck[i] = to_half(k[i]);
            cv[i] = to_half(v[i]);
            if (!std::isfinite(from_half(ck[i])) || !std::isfinite(from_half(cv[i]))) *bad = 1;
        }
    }
    void end_store(const int* bad) const { require(!*bad, "nonfinite committed KV"); }

    void attention(const Scratch& s, const Half* ck, const Half* cv, int ctx, int rows, Shape shape) const {
        const int kv = shape.kv(), heads = shape.heads(), n = ctx + rows;
        std::vector<double> scores(n);
        for (int j = 0; j < rows * heads; ++j) {
            const int head = (j % heads) / kGqa;
            const auto* query = s.q + size_t(j) * kHd;
            for (int t = 0; t < n; ++t) {
                const size_t base = size_t(t < ctx ? t : t - ctx) * kv + head * kHd;
                double dot = 0;
                for (int d = 0; d < kHd; ++d)
                    dot += double(query[d]) * (t < ctx ? from_half(ck[base + d]) : s.k[base + d]);
                scores[t] = dot * kScale;
            }
            const double m = *std::max_element(scores.begin(), scores.end());
            double sum = 0;
            for (double& a : scores) sum += (a = std::exp(a - m));
            for (int d = 0; d < kHd; ++d) {
                double val = 0;
                for (int t = 0; t < n; ++t) {
                    const size_t i = size_t(t < ctx ? t : t - ctx) * kv + head * kHd + d;
                    val += scores[t] * (t < ctx ? from_half(cv[i]) : s.v[i]);
                }
                s.attn[size_t(j) * kHd + d] = float(val / sum);
            }
        }
    }
    void swiglu(float* gate, const float* up, size_t n) const {
        for (size_t i = 0; i < n; ++i) gate[i] = (gate[i] * sigmoid(gate[i])) * up[i];
    }
    Result propose(const Layout& a, int32_t prev, int rows, float p_min) const {
        const auto& w = a.w;
        const int e = a.shape.hidden, vocab = a.shape.vocab;
        Result result{};
        for (int r = 0; r < rows; ++r) {
            const auto* w1 = w.w1 + size_t(prev) * kRank;
            const auto* h = a.s.xn + size_t(r) * e;
            const float hidden = cpu_sum<64>(e, [&](int i, float z) {
                return std::fma(from_half(w.conf[i]), h[i], z);
            });
            const float markov = cpu_sum<64>(kRank, [&](int i, float z) {
                return std::fma(from_half(w.conf[e + i]), from_half(w1[i]), z);
            });
            const float raw = hidden + markov + w.bias[0];
            require(std::isfinite(raw), "nonfinite confidence");
            result.last = sigmoid(raw);
            if (p_min > 0 && result.last < p_min) break;
            Candidate win = kEmpty;
            for (int v = 0; v < vocab; ++v) {
                const auto* w2 = w.w2 + size_t(v) * kRank;
                const float dot = cpu_sum<16>(kRank, [&](int i, float z) {
                    return std::fma(from_half(w2[i]), from_half(w1[i]), z);
                });
                const float score = a.s.logits[size_t(r) * vocab + v] + dot;
                require(std::isfinite(score), "nonfinite logit");
                win = best(win, {score, v});
            }
            result.ids[r] = prev = win.id;
            result.confs[r] = result.last;
            ++result.count;
        }
        return result;
    }
};

// Both backends execute the same block contract. Captures are staged in
// [row,tap,hidden] order. A partial commit discards every unaccepted row,
// including its capture eligibility. Drafting never writes persistent KV.
template<class Backend>
class Session {
    const Layout& a_;
    Backend ops_;
    int ctx_ = 0;
    std::array<int, kTaps> captured_{};
    Stats stats_{};
public:
    Session(const Layout& a, Backend ops) : a_(a), ops_(std::move(ops)) {
        require(a.base != nullptr, "unbound storage");
    }
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    int ctx_len() const { return ctx_; }
    const Stats& stats() const { return stats_; }
    void reset() { ctx_ = 0; captured_.fill(0); }

    void capture_tap(int tap, const float* x, int rows) {
        require(tap >= 0 && tap < kTaps && x && rows > 0 && rows <= kTapRows,
                "invalid capture");
        require(!captured_[tap], "duplicate capture without commit or discard");
        const int e = a_.shape.hidden;
        ops_.capture(a_.s.taps + size_t(tap) * e, x, rows, e);
        captured_[tap] = rows;
    }

    void commit_taps(int rows, int base) {
        require(base == ctx_ && rows >= 0 && rows <= a_.capacity - ctx_, "noncontiguous or oversized commit");
        if (!rows) { captured_.fill(0); return; }
        for (int n : captured_) require(n == captured_[0] && n >= rows, "missing or short tap");
        const auto& s = a_.s;
        const auto& w = a_.w;
        const int e = a_.shape.hidden, kv = a_.shape.kv();
        ops_.prepare(s.rot, base, rows);
        ops_.begin_store(s.bad);
        ops_.linear(s.taps, w.fc, s.h, rows, kTaps * e, e);
        ops_.norm(s.h, w.enc_norm, s.xn, rows, e);
        for (int i = 0; i < kLayers; ++i) {
            const auto& l = w.layer[i];
            // Already encoder-normalized. No layer attention norm on this path.
            ops_.linear(s.xn, l.k, s.k, rows, e, kv);
            ops_.linear(s.xn, l.v, s.v, rows, e, kv);
            ops_.rope(s.k, l.k_norm, s.rot, rows, kv);
            const size_t off = (size_t(i) * a_.capacity + base) * kv;
            ops_.store(s.k, s.v, s.keys + off, s.values + off, size_t(rows) * kv, s.bad);
        }
        ops_.end_store(s.bad);
        ctx_ += rows;
        captured_.fill(0);
    }

    template<class Embed, class Head>
    int draft_block(int32_t anchor, int pos, int rows, float p_min, Embed&& embed, Head&& head,
                    std::vector<int32_t>& drafts, std::vector<float>* confs = nullptr) {
        const auto shape = a_.shape;
        require(anchor >= 0 && anchor < shape.vocab, "anchor token");
        require(rows >= 1 && rows <= kBlock && pos >= ctx_ && pos <= a_.capacity - rows, "draft position/width");
        require(p_min >= 0 && p_min <= 1, "invalid confidence threshold");
        const auto& s = a_.s;
        const auto& w = a_.w;
        const int e = shape.hidden, kv = shape.kv(), ff = shape.ff;
        std::array<int32_t, kBlock> ids;
        ids.fill(shape.mask);
        ids[0] = anchor;
        drafts.reserve(rows);
        if (confs) confs->reserve(rows);
        ops_.prepare(s.rot, pos, rows);
        // A callback can enqueue a copy from ids and then throw. Keep ids
        // alive until that copy completes even on a later submission error.
        struct DrainOnFailure {
            Backend& ops;
            ~DrainOnFailure() { if (std::uncaught_exceptions()) ops.drain(); }
        } guard{ops_};
        std::forward<Embed>(embed)(ids.data(), rows, s.h);
        for (int i = 0; i < kLayers; ++i) {
            const auto& l = w.layer[i];
            ops_.norm(s.h, l.attn_norm, s.xn, rows, e);
            ops_.linear(s.xn, l.q, s.q, rows, e, e);
            ops_.linear(s.xn, l.k, s.k, rows, e, kv);
            ops_.linear(s.xn, l.v, s.v, rows, e, kv);
            ops_.rope(s.q, l.q_norm, s.rot, rows, e);
            ops_.rope(s.k, l.k_norm, s.rot, rows, kv);
            const size_t off = size_t(i) * a_.capacity * kv;
            ops_.attention(s, s.keys + off, s.values + off, ctx_, rows, shape);
            ops_.linear(s.attn, l.o, s.h, rows, e, e, true);
            ops_.norm(s.h, l.ffn_norm, s.xn, rows, e);
            ops_.linear(s.xn, l.gate, s.gate, rows, e, ff);
            ops_.linear(s.xn, l.up, s.up, rows, e, ff);
            ops_.swiglu(s.gate, s.up, size_t(rows) * ff);
            ops_.linear(s.gate, l.down, s.h, rows, ff, e, true);
        }
        ops_.norm(s.h, w.out_norm, s.xn, rows, e);
        std::forward<Head>(head)(static_cast<const float*>(s.xn), rows, s.logits);
        const Result result = ops_.propose(a_, anchor, rows, p_min);
        require(!result.bad && result.count >= 0 && result.count <= rows, "invalid proposal");
        drafts.assign(result.ids, result.ids + result.count);
        if (confs) confs->assign(result.confs, result.confs + result.count);
        ++stats_.draft_calls;
        stats_.drafted_tokens += result.count;
        stats_.early_stops += (result.count < rows);
        stats_.last_conf = result.last;
        return result.count;
    }
};

#ifndef B70_SHARED_HOST_ONLY
// SPMD only. Every cross-lane exchange below uses local memory and uniform
// work-group barriers. No private arrays in device code.
class CaptureTap;
class Linear;
class RmsNorm;
class HeadNormRope;
class StoreKV;
class AttentionTile;
class AttentionMerge;
class SwiGLU;
class Confidence;
class MarkovTile;
class Argmax;

inline float unpack(Half h) { return float(sycl::bit_cast<sycl::half>(h)); }
inline float device_sigmoid(float x) {
    const float t = sycl::exp(-sycl::fabs(x));
    return (x < 0 ? t : 1.0f) / (1.0f + t);
}
inline sycl::nd_range<1> groups(size_t n, size_t wg) {
    return sycl::nd_range<1>(sycl::range<1>(n * wg), sycl::range<1>(wg));
}
using Local = sycl::local_accessor<float, 1>;
template<int N, bool Max = false>
inline float tree(sycl::nd_item<1> it, Local tmp, float x) {
    const int lane = int(it.get_local_linear_id());
    tmp[lane] = x;
    sycl::group_barrier(it.get_group());
    for (int stride = N / 2; stride; stride /= 2) {
        if (lane < stride) {
            const float a = tmp[lane], b = tmp[lane + stride];
            tmp[lane] = Max ? sycl::fmax(a, b) : a + b;
        }
        sycl::group_barrier(it.get_group());
    }
    return tmp[0]; // barrier again before reusing tmp
}

struct Gpu {
    sycl::queue& queue;
    explicit Gpu(sycl::queue& q) : queue(q) {
        require(q.is_in_order(), "in-order queue required");
    }
    void drain() const noexcept {
        try { queue.wait(); } catch (...) {}
    }
    void prepare(float* table, int pos, int rows) const {
        std::vector<float> host(size_t(rows) * kHd);
        rotations(host.data(), pos, rows);
        queue.memcpy(table, host.data(), host.size() * sizeof(float));
        queue.wait_and_throw(); // also works with discard_events queues
    }
    void capture(float* dest, const float* src, int rows, int e) const {
        queue.parallel_for<CaptureTap>(sycl::range<1>(size_t(rows) * e), [=](sycl::id<1> id) {
            const size_t i = id[0];
            dest[(i / e) * kTaps * e + i % e] = src[i];
        });
    }
    void linear(const float* x, const Half* w, float* y, int rows, int in, int out, bool add = false) const {
        queue.submit([&](sycl::handler& h) {
            Local tmp(sycl::range<1>(64), h);
            h.parallel_for<Linear>(groups(size_t(rows) * out, 64), [=](sycl::nd_item<1> it) {
                const size_t j = it.get_group_linear_id();
                const int lane = int(it.get_local_linear_id());
                const auto* row = x + (j / out) * in;
                const auto* col = w + (j % out) * in;
                float dot = 0;
                for (int i = lane; i < in; i += 64) dot = sycl::fma(row[i], unpack(col[i]), dot);
                dot = tree<64>(it, tmp, dot);
                if (!lane) y[j] = add ? y[j] + dot : dot;
            });
        });
    }
    void norm(const float* x, const float* w, float* y, int rows, int n) const {
        queue.submit([&](sycl::handler& h) {
            Local tmp(sycl::range<1>(64), h);
            h.parallel_for<RmsNorm>(groups(rows, 64), [=](sycl::nd_item<1> it) {
                const size_t start = it.get_group_linear_id() * n;
                const int lane = int(it.get_local_linear_id());
                float ss = 0;
                for (int i = lane; i < n; i += 64) {
                    const float v = x[start + i];
                    ss = sycl::fma(v, v, ss);
                }
                const float inv = 1.0f / sycl::sqrt(tree<64>(it, tmp, ss) / n + kEps);
                for (int i = lane; i < n; i += 64) y[start + i] = (x[start + i] * inv) * w[i];
            });
        });
    }
    void rope(float* x, const float* w, const float* table, int rows, int width) const {
        const int heads = width / kHd;
        queue.submit([&](sycl::handler& h) {
            Local tmp(sycl::range<1>(64), h);
            h.parallel_for<HeadNormRope>(groups(size_t(rows) * heads, 64), [=](sycl::nd_item<1> it) {
                const size_t j = it.get_group_linear_id();
                const int d = int(it.get_local_linear_id());
                auto* p = x + j * kHd;
                const float v = p[d];
                const float inv = 1.0f / sycl::sqrt(tree<64>(it, tmp, v * v) / kHd + kEps);
                // The GGUF has already permuted Q, K and their norm weights.
                if (d < 32) {
                    const auto* rot = table + (j / heads) * kHd;
                    const float a = (v * inv) * w[d], b = (p[d + 32] * inv) * w[d + 32];
                    const float c = rot[d], s = rot[d + 32];
                    p[d] = a * c - b * s;
                    p[d + 32] = a * s + b * c;
                }
            });
        });
    }
    void begin_store(int* bad) const { queue.memset(bad, 0, sizeof(int)); }
    void store(const float* k, const float* v, Half* ck, Half* cv, size_t n, int* bad) const {
        queue.parallel_for<StoreKV>(sycl::range<1>(n), [=](sycl::id<1> id) {
            const size_t i = id[0];
            const Half a = sycl::bit_cast<Half>(sycl::half(k[i]));
            const Half b = sycl::bit_cast<Half>(sycl::half(v[i]));
            ck[i] = a;
            cv[i] = b;
            if ((a & 0x7c00u) == 0x7c00u || (b & 0x7c00u) == 0x7c00u) {
                sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(*bad).store(1);
            }
        });
    }
    void end_store(const int* bad) const {
        int status = 0;
        queue.memcpy(&status, bad, sizeof(status));
        queue.wait_and_throw();
        require(!status, "nonfinite committed KV");
    }

    // A tile stores its maximum, denominator and 64 unnormalized value
    // sums. The merge rescales both sums to the common maximum. All rows
    // see the same [0,ctx) FP16 prefix and [0,rows) ephemeral FP32 suffix.
    void attention(const Scratch& s, const Half* ck, const Half* cv, int ctx, int rows, Shape shape) const {
        const int heads = shape.heads(), kv = shape.kv(), n = ctx + rows;
        const int tiles = (n + kTile - 1) / kTile;
        const size_t jobs = size_t(rows) * heads;
        const float *queries = s.q, *keys = s.k, *values = s.v;
        float *parts = s.parts, *out = s.attn;
        queue.submit([&](sycl::handler& h) {
            Local tmp(sycl::range<1>(kTile), h), weights(sycl::range<1>(kTile), h);
            h.parallel_for<AttentionTile>(groups(jobs * tiles, kTile), [=](sycl::nd_item<1> it) {
                const size_t group = it.get_group_linear_id(), j = group / tiles;
                const int lane = int(it.get_local_linear_id()), first = int(group % tiles) * kTile;
                const int t = first + lane, head = (int(j % heads) / kGqa) * kHd;
                const float* query = queries + j * kHd;
                float score = -std::numeric_limits<float>::infinity();
                if (t < n) {
                    const size_t off = size_t(t < ctx ? t : t - ctx) * kv + head;
                    float dot = 0;
                    for (int d = 0; d < kHd; ++d) {
                        const float key = t < ctx ? unpack(ck[off + d]) : keys[off + d];
                        dot = sycl::fma(query[d], key, dot);
                    }
                    score = dot * kScale;
                }
                const float peak = tree<kTile, true>(it, tmp, score);
                sycl::group_barrier(it.get_group());
                const float weight = t < n ? sycl::exp(score - peak) : 0.0f;
                weights[lane] = weight;
                const float sum = tree<kTile>(it, tmp, weight);
                auto* p = parts + group * (kHd + 2);
                if (!lane) { p[kHd] = peak; p[kHd + 1] = sum; }
                if (lane < kHd) {
                    float val = 0;
                    const int end = sycl::min(n, first + kTile);
                    for (int col = first; col < end; ++col) {
                        const size_t i = size_t(col < ctx ? col : col - ctx) * kv + head + lane;
                        const float v = col < ctx ? unpack(cv[i]) : values[i];
                        val = sycl::fma(weights[col - first], v, val);
                    }
                    p[lane] = val;
                }
            });
        });
        queue.parallel_for<AttentionMerge>(sycl::range<1>(jobs * kHd), [=](sycl::id<1> id) {
            const size_t j = id[0] / kHd, d = id[0] % kHd;
            const auto* start = parts + j * tiles * (kHd + 2);
            float peak = start[kHd];
            for (int i = 1; i < tiles; ++i) peak = sycl::fmax(peak, start[i * (kHd + 2) + kHd]);
            float sum = 0, value = 0;
            for (int i = 0; i < tiles; ++i) {
                const auto* p = start + i * (kHd + 2);
                const float scale = sycl::exp(p[kHd] - peak);
                sum = sycl::fma(p[kHd + 1], scale, sum);
                value = sycl::fma(p[d], scale, value);
            }
            out[id[0]] = value / sum;
        });
    }
    void swiglu(float* gate, const float* up, size_t n) const {
        queue.parallel_for<SwiGLU>(sycl::range<1>(n), [=](sycl::id<1> id) {
            const size_t i = id[0];
            gate[i] = (gate[i] * device_sigmoid(gate[i])) * up[i];
        });
    }

    // Ordered submissions keep the previous token on device. Each vocab
    // entry is scored once. Only a four-way winner survives to the merge.
    Result propose(const Layout& a, int32_t anchor, int rows, float p_min) const {
        const auto* w1 = a.w.w1;
        const auto* w2 = a.w.w2;
        const auto* conf = a.w.conf;
        const auto* bias = a.w.bias;
        auto* result = a.s.result;
        auto* winners = a.s.winners;
        const int e = a.shape.hidden, vocab = a.shape.vocab, blocks = (vocab + 3) / 4;
        queue.memset(result, 0, sizeof(Result));
        for (int r = 0; r < rows; ++r) {
            const float* hidden = a.s.xn + size_t(r) * e;
            const float* base = a.s.logits + size_t(r) * vocab;
            queue.submit([&](sycl::handler& h) {
                Local ht(sycl::range<1>(64), h), mt(sycl::range<1>(64), h);
                h.parallel_for<Confidence>(groups(1, 64), [=](sycl::nd_item<1> it) {
                    if (result->count != r || result->bad) return;
                    const int lane = int(it.get_local_linear_id());
                    const int prev = r ? result->ids[r - 1] : anchor;
                    const auto* row = w1 + size_t(prev) * kRank;
                    float u = 0, v = 0;
                    for (int i = lane; i < e; i += 64) u = sycl::fma(unpack(conf[i]), hidden[i], u);
                    for (int i = lane; i < kRank; i += 64) v = sycl::fma(unpack(conf[e + i]), unpack(row[i]), v);
                    u = tree<64>(it, ht, u);
                    v = tree<64>(it, mt, v);
                    if (!lane) {
                        const float raw = u + v + bias[0];
                        result->bad = !sycl::isfinite(raw);
                        result->last = device_sigmoid(raw);
                    }
                });
            });
            queue.submit([&](sycl::handler& h) {
                Local tmp(sycl::range<1>(64), h);
                h.parallel_for<MarkovTile>(groups(blocks, 64), [=](sycl::nd_item<1> it) {
                    if (result->count != r || result->bad || result->last < p_min) return;
                    const int lane = int(it.get_local_linear_id());
                    const int block = int(it.get_group_linear_id()), id = block * 4 + lane / 16;
                    const int prev = r ? result->ids[r - 1] : anchor;
                    const auto* row = w1 + size_t(prev) * kRank;
                    float sum = 0;
                    if (id < vocab) {
                        const auto* col = w2 + size_t(id) * kRank;
                        for (int i = lane % 16; i < kRank; i += 16)
                            sum = sycl::fma(unpack(row[i]), unpack(col[i]), sum);
                    }
                    tmp[lane] = sum;
                    sycl::group_barrier(it.get_group());
                    for (int stride = 8; stride; stride /= 2) {
                        if (lane % 16 < stride) tmp[lane] += tmp[lane + stride];
                        sycl::group_barrier(it.get_group());
                    }
                    if (!lane) {
                        Candidate win = kEmpty;
                        for (int i = 0; i < 4 && id + i < vocab; ++i) {
                            const float score = base[id + i] + tmp[i * 16];
                            win = best(win, {score, sycl::isfinite(score) ? id + i : -1});
                        }
                        winners[block] = win;
                    }
                });
            });
            queue.submit([&](sycl::handler& h) {
                sycl::local_accessor<Candidate, 1> tmp(sycl::range<1>(128), h);
                h.parallel_for<Argmax>(groups(1, 128), [=](sycl::nd_item<1> it) {
                    if (result->count != r || result->bad || result->last < p_min) return;
                    const int lane = int(it.get_local_linear_id());
                    Candidate win = kEmpty;
                    for (int i = lane; i < blocks; i += 128) win = best(win, winners[i]);
                    tmp[lane] = win;
                    sycl::group_barrier(it.get_group());
                    for (int stride = 64; stride; stride /= 2) {
                        if (lane < stride) tmp[lane] = best(tmp[lane], tmp[lane + stride]);
                        sycl::group_barrier(it.get_group());
                    }
                    if (!lane) {
                        const int id = tmp[0].id;
                        if (id < 0 || id >= vocab) result->bad = 1;
                        else {
                            result->ids[r] = id;
                            result->confs[r] = result->last;
                            result->count = r + 1;
                        }
                    }
                });
            });
        }
        Result host{};
        queue.memcpy(&host, result, sizeof(host));
        queue.wait_and_throw();
        return host;
    }
};
#endif // B70_SHARED_HOST_ONLY

} // namespace b70::lfm3::dspark
#endif // B70_LFM3_DSPARK_CORE_HPP
