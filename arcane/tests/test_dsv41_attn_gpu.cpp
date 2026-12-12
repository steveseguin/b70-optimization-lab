// Wave-17H DeepSeek-V4.1 attention gate. -DB70_SHARED_HOST_ONLY runs the
// CPU oracles and portable kernel logic. Without it, also check SYCL on the
// externally selected GPU. Compile both paths with -ffp-contract=off.
#include "../include/kernels/attention/xe2_dsv41_attn.hpp"

#include <array>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {
using namespace b70::dsv41_attn;
using Floats = std::vector<float>;
using Ids = std::vector<int32_t>;
static_assert(kDim == 5120 && kQLora == 1280 && kHeads * kHeadDim == 32768);
static_assert(kRopeDim == 64 && kIdxHeads * kIdxDim == 4096 && kOGroups * kOLora == 8192);
static_assert(kCompRowHalfs == kHeadDim + kIdxDim && kSwa == 128);

void check(bool ok, const char* name) {
    if (!ok) throw std::runtime_error(name);
}

template<class Fn>
void rejects(Fn fn, const char* name) {
    try { fn(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error(name);
}

template<class T>
void exact(const std::vector<T>& got, const std::vector<T>& want, const char* name) {
    check(got.size() == want.size(), name);
    if (got.empty() || !std::memcmp(got.data(), want.data(), got.size() * sizeof(T))) return;
    size_t i = 0;
    while (i < got.size() && !std::memcmp(&got[i], &want[i], sizeof(T))) ++i;
    throw std::runtime_error(std::string(name) + " bits differ at " + std::to_string(i));
}

template<class A, class B>
void close_to(const std::vector<A>& got, const std::vector<B>& want, float atol, float rtol, const char* name) {
    check(got.size() == want.size(), name);
    for (size_t i = 0; i < got.size(); ++i) {
        const float a = float(got[i]), b = float(want[i]);
        if (!(std::isfinite(a) && std::abs(a - b) <= atol + rtol * std::abs(b))) {
            std::fprintf(stderr, "%s[%zu] got %.9g expected %.9g\n", name, i, a, b);
            throw std::runtime_error(name);
        }
    }
}

Floats samples(size_t n, uint32_t seed, float scale = 1) {
    Floats v(n);
    for (float& x : v) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        x = float(int(seed >> 8) - 8388608) * (scale / 8388608);
    }
    return v;
}

#ifdef B70_SHARED_HOST_ONLY
using Half = _Float16;
#else
using Half = sycl::half;

sycl::queue& queue() {
    static sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    return q;
}

template<class T>
struct Device {
    size_t n;
    T* p;

    explicit Device(size_t size) : n(size), p(size ? sycl::malloc_device<T>(size, queue()) : nullptr) {
        if (n && !p) throw std::bad_alloc();
        if (n) queue().memset(p, 0xff, n * sizeof(T));
    }
    explicit Device(const std::vector<T>& src) : Device(src.size()) {
        if (n) queue().memcpy(p, src.data(), n * sizeof(T)).wait_and_throw();
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() {
        if (p) {
            try { queue().wait(); sycl::free(p, queue()); } catch (...) {}
        }
    }
    static std::vector<T> read(const T* ptr, size_t count) {
        std::vector<T> v(count);
        if (count) queue().memcpy(v.data(), ptr, count * sizeof(T)).wait_and_throw();
        return v;
    }
    std::vector<T> read() const { return read(p, n); }
};
#endif
using Halves = std::vector<Half>;
static_assert(sizeof(Half) == 2);

Halves halves(const Floats& v) {
    Halves h(v.size());
    for (size_t i = 0; i < v.size(); ++i) h[i] = Half(v[i]);
    return h;
}
Floats rounded(const Floats& v) {
    const auto h = halves(v);
    return Floats(h.begin(), h.end());
}

// Independent host formulas use a scalar FP64 sum for norms and dot products.
// The second FP32 control matches the exact SG16 butterfly for matmul and RMS.
template<int Width, class F>
float tree(int n, F term) {
    std::array<float, Width> x{};
    for (int i = 0; i < n; ++i) x[i % Width] += term(i);
    const auto fold = [](float* p) {
        for (int s = 8; s > 0; s /= 2)
            for (int i = 0; i < s; ++i) p[i] += p[i + s];
    };
    for (int j = 0; j < Width; j += 16) fold(x.data() + j);
    if constexpr (Width == 256) {
        for (int i = 0; i < 16; ++i) x[i] = x[i * 16];
        fold(x.data());
    }
    return x[0];
}

void norm(float* x, const Floats& w, bool ordered) {
    const int n = int(w.size());
    double sum = 0;
    for (int i = 0; i < n; ++i) sum += double(x[i]) * x[i];
    const float ss = ordered ? tree<256>(n, [&](int i) { return x[i] * x[i]; }) : float(sum);
    const float r = 1.0f / std::sqrt(ss / n + 1e-20f);
    for (int i = 0; i < n; ++i) x[i] = (x[i] * r) * w[i];
}

void test_math() {
    for (int dim : {128, 512, 1280, 5120}) {
        Floats x = samples(3 * dim, dim), w = samples(dim, 71);
        std::fill_n(x.begin(), dim, 0);
        for (int i = dim; i < 2 * dim; ++i) x[i] *= 1e-10f;
        Floats expected = x, control = x;
        for (int m = 0; m < 3; ++m) {
            norm(expected.data() + m * dim, w, false);
            norm(control.data() + m * dim, w, true);
        }
        close_to(control, expected, 5e-7f, 5e-7f, "RMS tree");
        Floats scaled = control;
        for (float& v : scaled) v *= 1.0f / 64;
        for (size_t i = 0; i < scaled.size(); ++i) check(scaled[i] * 64 == control[i], "scale");
#ifndef B70_SHARED_HOST_ONLY
        Device<float> dx(x), dw(w), dy(x.size());
        rms_norm_f32(queue(), dx.p, dw.p, dy.p, 3, dim);
        rms_norm_f32(queue(), dx.p, dw.p, dx.p, 3, dim);
        const auto out = dy.read();
        exact(dx.read(), out, "in-place RMS");
        close_to(out, control, 5e-7f, 5e-7f, "device RMS");
        scale_f32(queue(), dy.p, dy.n, 1.0f / 64);
        close_to(dy.read(), scaled, 1e-8f, 5e-7f, "device scale");
#endif
    }
    const auto check_matmul = [](int M, int N, int K) {
        const auto w = samples(N * K, 12, 0.03f), x = samples(M * K, 34), bias = samples(N, 56);
        for (bool add : {false, true}) {
            Floats control(M * N), expected(M * N);
            for (int m = 0; m < M; ++m) {
                for (int i = 0; i < N; ++i) {
                    const float b = add ? bias[i] : 0;
                    double dot = 0;
                    for (int j = 0; j < K; ++j) dot += double(x[m * K + j]) * w[i * K + j];
                    expected[m * N + i] = float(dot + b);
                    const float acc = tree<16>(K, [&](int j) { return x[m * K + j] * w[i * K + j]; });
                    control[m * N + i] = add ? acc + b : acc;
                }
            }
            close_to(control, expected, 3e-6f, 1e-6f, "matmul FP64");
#ifndef B70_SHARED_HOST_ONLY
            Device<float> dx(x), dw(w), db(bias), dy(M * N), serial(M * N);
            const float* bias_n = add ? db.p : nullptr;
            matmul_f32_f32acc(queue(), dw.p, dx.p, dy.p, M, N, K, bias_n);
            for (int m = 0; m < M; ++m)
                matmul_f32_f32acc(queue(), dw.p, dx.p + m * K, serial.p + m * N, 1, N, K, bias_n);
            const auto got = dy.read();
            exact(got, serial.read(), "FP32 matmul vs M=1");
            exact(got, control, "FP32 matmul vs SG16 tree");
#endif
        }
    };
    for (int M : {1, 2, 3, 4, 5, 6, 7, 64}) check_matmul(M, 13, 37);
    check_matmul(3, 384, 5120);
    std::puts("PASS RMSNorm 128/512/1280/5120, scale, FP32 matmul with and without bias");
}

// ggml-cpu/ops.cpp::ggml_rope_cache_init, GGML_ROPE_TYPE_NORMAL.
// Freeze the two rounded powf results and the truncated correction bounds
// independently of the header's parameter resolver.
void rope_ref(float* x, int dim, int pos, int ratio, bool forward) {
    float theta = float(pos);
    for (int j = 0; j < 32; ++j) {
        const float r = 1.0f - std::clamp((j - 15.0f) / 10, 0.0f, 1.0f);
        const float a = ratio ? theta / 16 * (1 - r) + theta * r : theta;
        const int d = dim - 64 + 2 * j;
        const float u = x[d], v = x[d + 1], c = std::cos(a), s = forward ? std::sin(a) : -std::sin(a);
        x[d] = u * c - v * s;
        x[d + 1] = u * s + v * c;
        theta *= ratio ? 0.687656044960022f : 0.7498942017555237f;
    }
}

void test_rope() {
    const Ids pos{0, 1, 65535, 65536, 1048575};
    const int M = int(pos.size()), heads = 3;
    for (int ratio : {0, 1, 2}) {
        const auto p = detail::resolve_rope(ratio);
        check(p.magnitude == 1 && (!ratio || (p.low == 15 && p.high == 25)), "YaRN parameters");
        for (int dim : {128, 512}) for (bool mapped : {false, true}) {
            const auto x = samples(M * heads * dim, 81);
            Floats expected = x, portable = x;
#ifndef B70_SHARED_HOST_ONLY
            Device<float> dx(x);
            Device<int32_t> dp(pos);
#endif
            for (bool forward : {true, false}) {
                for (int i = 0; i < M * heads; ++i) {
                    const int position = mapped ? pos[i / heads] : 65534 + i / heads;
                    rope_ref(expected.data() + i * dim, dim, position, ratio, forward);
                    for (int j = 0; j < 32; ++j) {
                        const float a = p.angle(position, j);
                        detail::rotate(portable.data() + i * dim + dim - 64 + 2 * j, std::cos(a),
                                       forward ? std::sin(a) : -std::sin(a));
                    }
                }
                exact(portable, expected, "RoPE recurrence");
#ifndef B70_SHARED_HOST_ONLY
                rope_last64_inplace_f32(queue(), dx.p, 65534, mapped ? dp.p : nullptr, M, heads, dim, ratio, forward);
                const auto got = dx.read();
                close_to(got, expected, 7e-7f, 4e-7f, "SYCL RoPE");
                for (int i = 0; i < M * heads; ++i)
                    check(!std::memcmp(got.data() + i * dim, x.data() + i * dim, (dim - 64) * sizeof(float)),
                          "RoPE touched prefix");
                if (!forward) close_to(got, x, 8e-7f, 4e-7f, "SYCL undo-RoPE");
#endif
            }
            close_to(expected, x, 3e-7f, 0, "undo-RoPE");
        }
    }
    std::puts("PASS interleaved RoPE and undo, ratios 0/1/2, explicit and linear positions through 1048575");
}

// Compare complete, independently pooled groups to a stream carrying a
// pending even token. The index projection reads both ends of the latent.
void test_commit() {
    constexpr int M = 12;
    const auto kv = samples(M * 512, 74), cw = samples(512, 97), iw = samples(128, 21);
    Floats gate = samples(M * 512, 38, 4), w(128 * 512);
    for (int m = 0; m < M; ++m) {
        gate[m * 512] = m % 2 ? -1000 : 1000;
        gate[m * 512 + 1] = 9;
    }
    for (int d = 0; d < 128; ++d) {
        w[d * 512 + d] = 0.5f;
        w[d * 512 + 448 + (d % 64)] = -0.25f;
    }
    const auto finish = [&](Floats v, int p, int ratio, bool ordered) {
        norm(v.data(), cw, ordered);
        Floats ik(128);
        for (int d = 0; d < 128; ++d) ik[d] = v[d] * 0.5f - v[448 + d % 64] * 0.25f;
        norm(ik.data(), iw, ordered);
        rope_ref(v.data(), 512, p, ratio, true);
        rope_ref(ik.data(), 128, p, ratio, true);
        v.insert(v.end(), ik.begin(), ik.end());
        return v;
    };
    for (int ratio : {1, 2}) {
        Floats expected;
        for (int p = 0; p < M; p += ratio) {
            Floats v(512);
            for (int d = 0; d < 512; ++d) {
                const int i = p * 512 + d;
                if (ratio == 1) v[d] = kv[i];
                else {
                    const double a = 1 / (1 + std::exp(double(gate[i + 512]) - gate[i]));
                    v[d] = float(a * kv[i] + (1 - a) * kv[i + 512]);
                }
            }
            const auto row = finish(v, p, ratio, false);
            expected.insert(expected.end(), row.begin(), row.end());
        }
        Floats streamed, prev_kv(512), prev_gate(512);
        int pos = 0;
        for (int len : {1, 1, 3, 2, 5}) {
            const auto range = detail::completed(pos, len, ratio);
            check(size_t(range.first_row) * 640 == streamed.size(), "first committed row");
            for (int b = 0; b < range.num_rows; ++b) {
                const int p = (range.first_row + b) * ratio;
                Floats v(512);
                for (int d = 0; d < 512; ++d) {
                    const int i = p * 512 + d;
                    v[d] = ratio == 1 ? kv[i] :
                        detail::pool_pair(p < pos ? prev_kv[d] : kv[i], kv[i + 512],
                                          p < pos ? prev_gate[d] : gate[i], gate[i + 512]);
                }
                const auto row = finish(v, p, ratio, true);
                streamed.insert(streamed.end(), row.begin(), row.end());
            }
            pos += len;
            if (ratio == 2 && pos % 2) {
                std::copy_n(kv.data() + (pos - 1) * 512, 512, prev_kv.begin());
                std::copy_n(gate.data() + (pos - 1) * 512, 512, prev_gate.begin());
            }
        }
        close_to(streamed, expected, 2e-6f, 1e-6f, "streaming compressor");
        close_to(rounded(streamed), expected, 2e-6f, 0.00051f, "FP16 compressor");
#ifndef B70_SHARED_HOST_ONLY
        auto& q = queue();
        Device<float> dk(kv), dg(gate), dcw(cw), diw(iw), dw(w), comp((M + 1) * 512), ik((M + 1) * 128);
        Device<int32_t> dp(M + 1);
        CompressedSourceCache cache;
        cache.init(q, ratio, M + 1);
        check(cache.max_rows == (M + ratio) / ratio &&
              cache.vram_bytes == size_t(cache.max_rows) * 1280 + (ratio == 2 ? 4096 : 0), "cache size");
        const auto run = [&](const Ids& chunks) {
            int start = 0, projected = 0;
            for (int len : chunks) {
                const auto r = commit_compressed_source(q, cache, dk.p + start * 512,
                    ratio == 2 ? dg.p + start * 512 : nullptr, dcw.p, diw.p, start, len, 1e-20f,
                    comp.p, ik.p, dp.p, [&](const float* x, float* y, int count) {
                        check(count > 0, "empty projection");
                        projected += count;
                        matmul_f32_f32acc(q, dw.p, x, y, count, 128, 512);
                    });
                check(r.first_row == start / ratio && r.num_rows == (start + len) / ratio - start / ratio,
                      "commit range");
                const auto positions = Device<int32_t>::read(dp.p, r.num_rows);
                for (int b = 0; b < r.num_rows; ++b)
                    check(positions[b] == ratio * (r.first_row + b), "commit position");
                start += len;
                if (ratio == 2 && start % 2) {
                    const auto saved_k = Device<float>::read(cache.pending_kv, 512);
                    const auto saved_g = Device<float>::read(cache.pending_gate, 512);
                    check(!std::memcmp(saved_k.data(), kv.data() + (start - 1) * 512, 512 * sizeof(float)) &&
                          !std::memcmp(saved_g.data(), gate.data() + (start - 1) * 512, 512 * sizeof(float)),
                          "pending pair state");
                }
            }
            check(projected == M / ratio, "projection count");
            return Device<Half>::read(cache.rows_f16, expected.size());
        };
        const auto single = run({M});
        cache.reset(q);
        exact(Device<Half>::read(cache.rows_f16, cache.max_rows * 640), Halves(cache.max_rows * 640, Half(0)),
              "compressed reset");
        const auto split = run({1, 1, 3, 2, 5});
        exact(split, single, "split compressed rows");
        close_to(single, streamed, 4e-6f, 0.00051f, "SYCL compressed rows");
        cache.free(q);
        check(!cache.rows_f16 && !cache.pending_kv && !cache.pending_gate && !cache.vram_bytes, "free cache");
#endif
    }
    std::puts("PASS HCA and CSA commits, FP16 latent/index layout, chunks 1+1+3+2+5");
}

struct Selection {
    Ids rows, blocks;
};

Ids best_ids(const Floats& scores, Ids ids, int keep) {
    std::sort(ids.begin(), ids.end(), [&](int a, int b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
    });
    if (int(ids.size()) > keep) ids.resize(keep);
    return ids;
}

// Exact binary fractions keep ties and negative scores identical across
// reductions. With negative weights the newest block loses without the pin.
Selection selection_case(int pos0, int M, int ratio, bool pick, const Ids& input,
                         int top = 512, int bs = 8, int block_top = 2048, bool mixed = false) {
    const int n = (pos0 + M) / ratio, blocks = (n + bs - 1) / bs;
    const int kb = pick ? std::min(block_top, blocks) : 0, kr = std::min(top, n);
    const int in_count = int(input.size()) / M;
    check(input.size() == size_t(in_count * M), "candidate input");
    Halves comp(size_t(n) * 640, Half(-77));
    Floats iq(size_t(M) * 4096), iw(size_t(M) * 32);
    for (int j = 0; j < n; ++j) {
        for (int d = 0; d < 128; ++d)
            comp[j * 640 + 512 + d] = Half(mixed ? ((13 * j + 5 * d) % 23 - 11) * 0.125f :
                                                d == 0 ? float(1 + j / 3) : 0.0f);
    }
    for (int m = 0; m < M; ++m) for (int h = 0; h < 32; ++h) {
        iw[m * 32 + h] = (mixed ? ((7 * h + 3 * m) % 11 - 5) : input.empty() ? -1 : 1) / 64.0f;
        for (int d = 0; d < 128; ++d)
            iq[(m * 32 + h) * 128 + d] = mixed ? ((m + h * 11 + d * 3) % 17 - 8) * 0.125f :
                                                  h % 2 ? -2.0f : 1.0f;
    }
    Selection expected;
    const auto layout = detail::layout(top, block_top);
    Floats tile(layout.stride());
    Ids ids(layout.stride());
    std::vector<uint64_t> keys(4096);
    for (int m = 0; m < M && n; ++m) {
        const int visible = (pos0 + m + 1) / ratio;
        Floats scores(n, -INFINITY), pool(blocks, -INFINITY);
        std::vector<bool> allowed(blocks, input.empty());
        for (int i = 0; i < in_count; ++i) {
            const int id = input[m * in_count + i];
            if (id >= 0 && id < blocks) allowed[id] = true;
        }
        Ids eligible;
        for (int j = 0; j < n; ++j) {
            if (!allowed[j / bs]) continue;
            eligible.push_back(j);
            if (j >= visible) continue;
            float score = 0;
            for (int h = 0; h < 32; ++h) {
                float dot = 0;
                const float* query = iq.data() + (m * 32 + h) * 128;
                const Half* k = comp.data() + j * 640 + 512;
                for (int d = 0; d < 128; ++d) dot += query[d] * float(k[d]);
                score += std::max(0.0f, dot) * iw[m * 32 + h];
            }
            scores[j] = score;
            pool[j / bs] = std::max(pool[j / bs], score);
        }
        if (visible) pool[(visible - 1) / bs] += 1e30f;
        auto want = best_ids(scores, eligible, kr);
        want.resize(kr, n);
        std::sort(want.begin(), want.end());
        expected.rows.insert(expected.rows.end(), want.begin(), want.end());
        Ids all_blocks(blocks);
        std::iota(all_blocks.begin(), all_blocks.end(), 0);
        const auto want_blocks = best_ids(pool, all_blocks, kb);
        expected.blocks.insert(expected.blocks.end(), want_blocks.begin(), want_blocks.end());

        // Exercise the device network and carry state on CPU, including
        // maximum-size lists, the final partial tile and exact padding IDs.
        Ids got(kr), got_blocks(kb), list(in_count);
        if (in_count) {
            std::vector<uint32_t> tmp(detail::sort_size(in_count));
            detail::unique_blocks(input.data() + m * in_count, list.data(), in_count, blocks,
                                  tmp.data(), 0, 1, [] {});
        }
        const int total = in_count ? in_count * bs : n, step = detail::kTile / bs * bs;
        for (int base = 0; base < total; base += step) {
            const int count = std::min(step, total - base);
            for (int i = 0; i < count; ++i) {
                const int row = detail::candidate_row(in_count ? list.data() : nullptr, base + i, bs, n);
                ids[i] = row;
                tile[i] = row < n ? scores[row] : -INFINITY;
            }
            for (int level = 0; level <= int(pick); ++level) {
                const detail::Merge op{level ? layout.block_offset() : detail::kTile,
                                       level ? (count + bs - 1) / bs : count, level ? kb : kr,
                                       level ? blocks : n, base, bs, visible, bool(level), count};
                auto& result = level ? got_blocks : got;
                op.run(tile.data(), ids.data(), base + count == total ? result.data() : nullptr,
                       keys.data(), 0, 1, [](bool = false) {});
            }
        }
        exact(got, want, "tiled CPU row merge");
        exact(got_blocks, want_blocks, "tiled CPU block merge");
    }
#ifndef B70_SHARED_HOST_ONLY
    const size_t cap = select_scratch_floats(M, pos0 + M, ratio, top, block_top);
    Device<Half> dc(comp);
    Device<float> dq(iq), dw(iw), scores(cap);
    Device<int32_t> src(input), out(expected.rows.size()), bout(expected.blocks.size()), ids_dev(cap);
    int nblk = -1, nsel = -1;
    const auto run = [&](size_t floats, size_t indices) {
        select_lightning_topk(queue(), dc.p, dq.p, dw.p, pos0, M, ratio, pick, src.p, in_count,
                              bout.p, nblk, out.p, nsel, scores.p, floats, ids_dev.p, indices, top, bs, block_top);
    };
    if (cap) {
        rejects([&] { run(cap - 1, cap); }, "accepted short score scratch");
        rejects([&] { run(cap, cap - 1); }, "accepted short index scratch");
    }
    run(cap, cap);
    check(nblk == kb && nsel == kr, "selection counts");
    exact(out.read(), expected.rows, "SYCL row selection");
    exact(bout.read(), expected.blocks, "SYCL candidate blocks");
#endif
    return expected;
}

void test_selection() {
    check(select_scratch_floats(1024, 1048576, 1) == select_scratch_floats_needed(256) &&
          select_scratch_floats_needed(1024) * 8 == 9u * 1024 * 1024, "scratch bound");
    check(detail::key(-0.0f, 3) == detail::key(0.0f, 3) &&
          detail::key(-9.0f, 1) > detail::key(-INFINITY, 0), "signed score ordering");
    check(selection_case(0, 1, 2, true, {}).rows.empty(), "zero rows");
    const auto short_list = selection_case(0, 7, 2, true, {}, 32, 8, 4);
    check(short_list.rows.size() == 21 && short_list.rows[2] == 2, "masked padding");
    selection_case(0, 257, 2, false, {}, 32, 8, 4, true);
    const auto pinned = selection_case(157, 3, 1, true, {}, 32, 8, 4);
    for (int m = 0; m < 3; ++m) {
        check(pinned.blocks[4 * m] == 19 && pinned.blocks[4 * m + 1] == 0, "newest block pin");
        check(pinned.rows[32 * m] == 0 && pinned.rows[32 * m + 31] == 31, "pin changed row rank");
    }
    const auto within = selection_case(157, 3, 1, false, pinned.blocks, 32, 8, 4);
    check(within.rows[23] == 23 && within.rows[24] == 152, "restricted rows");
    const auto partial = selection_case(158, 1, 1, false, {19, 1, 2, 0}, 32, 8, 4);
    check(partial.rows[31] == 159, "partial block leaked a row");
    selection_case(156, 2, 1, false, {8, 8, 20, -1, 4, INT32_MAX, 2, 4}, 32, 8, 4, true);
    selection_case(156, 1, 1, false, {INT32_MAX, -1, 20}, 32, 8, 4);
    selection_case(4101, 2, 1, true, {}, 32, 7, 4, true);
    const auto full = selection_case(16384, 1, 1, true, {});
    check(full.blocks.size() == 2048 && full.blocks[0] == 2048 && full.rows.size() == 512, "default thresholds");
    selection_case(16384, 1, 1, false, full.blocks);
    std::puts("PASS Lightning rows and blocks, masking, ties, pin, restrictions, 512/2048 thresholds, tiled merges");
}

// Dense CPU control reads rounded keys by absolute position. The ring path
// below must present exactly this sequence of keys for every query.
void attention_ref(const float* query, const float* window, int length, const Floats& sinks,
                   const Floats& comp, const int32_t* ids, int width, int pos, int ratio, float* out) {
    std::vector<const float*> keys;
    for (int j = 0; j < length; ++j) keys.push_back(window + j * 512);
    for (int j = 0; j < width; ++j)
        if (ids[j] >= 0 && ids[j] < (pos + 1) / ratio) keys.push_back(comp.data() + ids[j] * 640);
    std::vector<double> weights(keys.size());
    for (int h = 0; h < 64; ++h) {
        const float* x = query + h * 512;
        double mx = sinks[h];
        for (size_t j = 0; j < keys.size(); ++j) {
            double s = 0;
            for (int d = 0; d < 512; ++d) s += double(x[d]) * keys[j][d];
            weights[j] = s / std::sqrt(512.0);
            mx = std::max(mx, weights[j]);
        }
        double denom = std::exp(sinks[h] - mx);
        std::array<double, 512> acc{};
        for (size_t j = 0; j < keys.size(); ++j) {
            const double w = std::exp(weights[j] - mx);
            denom += w;
            for (int d = 0; d < 512; ++d) acc[d] += w * keys[j][d];
        }
        for (int d = 0; d < 512; ++d) out[h * 512 + d] = float(acc[d] / denom);
        rope_ref(out + h * 512, 512, pos, ratio, false);
    }
}

void window_case(int ratio, int start, int width) {
    const int count = start ? 1 : 134;
    const int end = start + count, n_comp = ratio ? end / ratio : 0;
    const auto kv = samples(end * 512, 94);
    const auto raw = rounded(kv);
    Floats query = samples(count * 32768, 39, 1.5f);
    Floats sinks = samples(64, 22, 3);
    sinks[0] = 0;
    sinks[1] = 100;
    std::fill_n(query.begin(), 512, 0);
    const auto comp = rounded(samples(n_comp * 640, 73));
    Ids ids(count * width);
    for (int m = 0; m < count && width; ++m) {
        // The first queries have invisible suffixes. Later ones include
        // historical latents and a moving subset of the most recent rows.
        const int nv = (start + m + 1) / ratio;
        for (int i = 0; i < width; ++i)
            ids[m * width + i] = i < 2 ? i : std::max(0, nv - width) + i;
    }
    const auto expected_ring = [&](int pos) {
        Floats ring(128 * 512, 0);
        for (int p = std::max(0, pos - 128); p < pos; ++p)
            std::copy_n(raw.data() + p * 512, 512, ring.data() + (p % 128) * 512);
        return ring;
    };
    Floats expected(query.size());
    for (int m = 0; m < count; ++m) {
        const int pos = start + m, first = std::max(0, pos - 127);
        attention_ref(query.data() + m * 32768, raw.data() + first * 512, pos - first + 1,
                      sinks, comp, width ? ids.data() + m * width : nullptr, width, pos, ratio,
                      expected.data() + m * 32768);
    }
    if (!start) {
        const float at_zero = ratio == 1 ? (raw[0] + comp[0]) / 3 : raw[0] / 2;
        check(expected[0] == at_zero && std::abs(expected[512]) < 1e-38f, "sink and first visible latent");
    }
#ifndef B70_SHARED_HOST_ONLY
    auto& q = queue();
    Device<float> dq(query), dk(kv), ds(sinks), dy(query.size());
    Device<Half> dc(halves(comp)), scratch((128 + count) * 512);
    Device<int32_t> di(ids);
    RawWindowCache ring;
    ring.init(q);
    check(ring.vram_bytes == 128 * 1024, "raw window bytes");
#endif
    const auto run = [&](const Ids& chunks) {
        Floats host_ring = expected_ring(start);
        int offset = 0;
#ifdef B70_SHARED_HOST_ONLY
        Floats result(query.size());
#else
        ring.reset(q);
        exact(Device<Half>::read(ring.ring_f16, 128 * 512), Halves(128 * 512, Half(0)), "ring reset");
        if (start) {
            const auto prefix = halves(host_ring);
            q.memcpy(ring.ring_f16, prefix.data(), ring.vram_bytes).wait_and_throw();
        }
        q.memset(dy.p, 0xff, dy.n * sizeof(float));
#endif
        for (int M : chunks) {
            const int p = start + offset, tail = std::min(p, 127);
            Floats staged((tail + M) * 512);
            for (int i = 0; i < tail; ++i)
                std::copy_n(host_ring.data() + ((p - tail + i) % 128) * 512, 512, staged.data() + i * 512);
            std::copy_n(raw.data() + p * 512, M * 512, staged.data() + tail * 512);
            for (int t = 0; t < M; ++t) {
                const int pos = p + t, len = std::min(128, pos + 1);
                const float* window = staged.data() + (tail + t + 1 - len) * 512;
                check(!std::memcmp(window, raw.data() + (pos + 1 - len) * 512, len * 512 * sizeof(float)),
                      "causal window contents");
#ifdef B70_SHARED_HOST_ONLY
                const int m = offset + t;
                attention_ref(query.data() + m * 32768, window, len, sinks, comp,
                              width ? ids.data() + m * width : nullptr, width, pos, ratio, result.data() + m * 32768);
#endif
            }
            for (int t = std::max(0, M - 128); t < M; ++t)
                std::copy_n(staged.data() + (tail + t) * 512, 512, host_ring.data() + ((p + t) % 128) * 512);
            exact(host_ring, expected_ring(p + M), "host ring state");
#ifndef B70_SHARED_HOST_ONLY
            attend_and_update_window(q, ring, dq.p + offset * 32768, dk.p + p * 512, ds.p, dc.p,
                                     width ? di.p + offset * width : nullptr, width, p, M, ratio, scratch.p,
                                     dy.p + offset * 32768);
            exact(Device<Half>::read(scratch.p, staged.size()), halves(staged), "SYCL window snapshot");
            exact(Device<Half>::read(ring.ring_f16, 128 * 512), halves(host_ring), "SYCL ring state");
#endif
            offset += M;
        }
        check(offset == count, "window chunk count");
#ifndef B70_SHARED_HOST_ONLY
        const auto result = dy.read();
        close_to(result, expected, 3e-6f, 4e-6f, "SYCL joint attention");
#else
        exact(result, expected, "joint attention from staged windows");
#endif
        return result;
    };
    if (start) {
        run({1});
    } else {
        const auto one = run({130, 1, 3});
        const auto two = run({65, 65, 1, 3});
        exact(two, one, "130 vs 65+65 attention");
    }
#ifndef B70_SHARED_HOST_ONLY
    ring.free(q);
    check(!ring.ring_f16 && !ring.vram_bytes, "free window");
#endif
}

void test_window() {
    for (int ratio : {0, 1, 2}) window_case(ratio, 0, ratio ? 11 : 0);
    window_case(2, 1024, 512);
    std::puts("PASS joint attention, sinks, FP16 ring, ratios 0/1/2, M=1/3/130, 130 == 65+65, 512 latents");
}

void test_groups() {
    constexpr int M = 3;
    const auto attn = samples(M * 32768, 12);
    Floats cat(M * 8192), pack(M * 4096);
#ifndef B70_SHARED_HOST_ONLY
    Device<float> da(attn), dc(cat.size()), dp(pack.size());
#endif
    for (int g = 0; g < 8; ++g) {
        const auto projection = samples(M * 1024, 85 + g);
        for (int m = 0; m < M; ++m) {
            std::copy_n(attn.data() + m * 32768 + g * 4096, 4096, pack.data() + m * 4096);
            std::copy_n(projection.data() + m * 1024, 1024, cat.data() + m * 8192 + g * 1024);
        }
        for (int i = 0; i < M * 4096; ++i) {
            const int head = (i / 512) % 8 + 8 * g;
            check(pack[i] == attn[(i / 4096 * 64 + head) * 512 + i % 512], "wo_a head layout");
        }
#ifndef B70_SHARED_HOST_ONLY
        extract_wo_a_group_in(queue(), da.p, dp.p, M, g);
        exact(dp.read(), pack, "extract group");
        Device<float> dg(projection);
        insert_wo_a_group_out(queue(), dg.p, dc.p, M, g);
#endif
    }
    for (int g = 0; g < 8; ++g) {
        const auto projection = samples(M * 1024, 85 + g);
        for (int i = 0; i < M * 1024; ++i)
            check(cat[(i / 1024 * 8 + g) * 1024 + i % 1024] == projection[i], "wo_a concatenation");
    }
#ifndef B70_SHARED_HOST_ONLY
    exact(dc.read(), cat, "insert groups");
#endif
    std::puts("PASS wo_a pack and unpack, all 8 groups");
}

void test_validation() {
    Floats a(64);
    detail::check_buffers({{a.data(), 32}}, {{a.data() + 32, 32}});
    rejects([&] { detail::check_buffers({{a.data(), 32}}, {{a.data() + 31, 32}}); }, "partial overlap");
    rejects([&] { detail::check_buffers({{a.data(), 32}, {a.data() + 8, 8}}); }, "outputs overlap");
    rejects([&] { detail::check_buffers({{a.data(), SIZE_MAX}}); }, "extent overflow");
    rejects([] { detail::completed(INT32_MAX, 2, 1); }, "position overflow");
    rejects([] { select_scratch_floats(1, 32, 0); }, "invalid ratio");
    rejects([] { select_scratch_floats(1, 32, 1, 0); }, "zero k");
#ifndef B70_SHARED_HOST_ONLY
    auto& q = queue();
    sycl::queue unordered(q.get_context(), q.get_device());
    Device<float> dx(65536), dw(512);
    rejects([&] { scale_f32(unordered, dx.p, 1, 1); }, "unordered queue");
    rejects([&] { scale_f32(q, nullptr, 1, 1); }, "null pointer");
    rejects([&] { rms_norm_f32(q, dx.p, dw.p, dx.p + 1, 1, 512); }, "RMS overlap");
    rejects([&] { matmul_f32_f32acc(q, dw.p, dx.p, dx.p, 1, 1, 512); }, "matmul overlap");
    rejects([&] { rope_last64_inplace_f32(q, dx.p, 0, nullptr, 1, 1, 32, 2, true); }, "short RoPE");
    rejects([&] { insert_wo_a_group_out(q, dx.p, dx.p + 1, 1, 2); }, "group overlap");
    rejects([&] { extract_wo_a_group_in(q, dx.p, dw.p, 1, 8); }, "invalid group");
    RawWindowCache raw;
    rejects([&] { raw.reset(q); }, "unallocated window");
    CompressedSourceCache cache;
    rejects([&] { cache.init(q, 0, 16); }, "invalid cache ratio");
    cache.init(q, 2, 2);
    Device<int32_t> di(select_scratch_floats_needed(1));
    const auto commit = [&](int p, const float* gates, float* scratch) {
        commit_compressed_source(q, cache, dx.p, gates, dw.p, dw.p, p, 2, 1e-20f,
                                 scratch, dx.p + 2560, di.p, [](const float*, float*, int) {
            throw std::runtime_error("invalid commit reached projection");
        });
    };
    rejects([&] { commit(0, nullptr, dx.p + 2048); }, "missing gate");
    rejects([&] { commit(2, dx.p + 1024, dx.p + 2048); }, "cache capacity");
    rejects([&] { commit(0, dx.p + 1024, dx.p + 1); }, "compression scratch overlap");
    rejects([&] {
        int kb, kr;
        select_lightning_topk(q, cache.rows_f16, dx.p, dw.p, 1, 1, 2, false, nullptr, 0,
                              nullptr, kb, di.p, kr, dx.p + 8192, di.n, di.p, di.n);
    }, "row output overlaps selection scratch");
    cache.free(q);
    raw.init(q);
    rejects([&] { attend_and_update_window(q, raw, dx.p, dx.p, dw.p, nullptr, nullptr, 0, 0, 1, 0,
                                          raw.ring_f16, dx.p + 32768); }, "scratch overlaps ring");
    raw.free(q);
#endif
    std::puts("PASS extent, alias and argument checks");
}
} // namespace

int main() {
    try {
#ifdef B70_SHARED_HOST_ONLY
        std::puts("DeepSeek-V4.1 attention CPU oracles");
#else
        std::printf("DeepSeek-V4.1 attention CPU oracles + SYCL on %s\n",
                    queue().get_device().get_info<sycl::info::device::name>().c_str());
#endif
        test_math();
        test_rope();
        test_commit();
        test_selection();
        test_window();
        test_groups();
        test_validation();
#ifndef B70_SHARED_HOST_ONLY
        queue().wait_and_throw();
#endif
        std::puts("ALL PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
