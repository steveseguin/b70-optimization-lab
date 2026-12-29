// Wave-24N: host/AOT/Card-5 gate for 0x41804180u VNNI unpack, WG=128 pack,
// generalized choose_ks, DFlash-2 p.fc (K=33280), and same_input reuse.
#include "../src/models/xe2_q4k_muse_vnni_dpas.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace vnni = b70::q4k_muse_vnni;

namespace {
int checks = 0;

void require(bool ok, const char* what) {
    ++checks;
    if (!ok) throw std::runtime_error(what);
}

void host_tests() {
    for (int ks : {1, 2, 4, 8}) {
        require(vnni::choose_ks(ks, 2, 6656, 33280) == ks, "choose_ks K=33280 M=2");
        require(vnni::choose_ks(ks, 4, 6656, 33280) == ks, "choose_ks K=33280 M=4");
    }
    require(vnni::choose_ks(4, 8, 6656, 33280) == 4, "choose_ks K=33280 M=8 KS=4");
    require(vnni::choose_ks(8, 8, 6656, 33280) == 0, "choose_ks K=33280 M=8 KS=8 exceeds partials");
    for (int m = 2; m <= 8; ++m)
        require(vnni::select_project_ks(m, 6656, 33280) == 4, "select_project_ks p.fc M=2..8");
    for (int k : {768, 6656, 19968, 33280}) {
        const int blocks = k / 256;
        for (int ks : {1, 2, 4, 8}) {
            if (blocks < ks) {
                require(vnni::choose_ks(ks, 2, 16, k) == 0, "choose_ks blocks < ks rejected");
                continue;
            }
            require(vnni::choose_ks(ks, 2, 16, k) == ks, "choose_ks non-pow2 blocks accepted");
            int begin = vnni::partition_start(blocks, 0, ks);
            require(begin == 0, "partition starts at 0");
            for (int part = 1; part <= ks; ++part) {
                const int end = vnni::partition_start(blocks, part, ks);
                require(end > begin, "partition non-empty");
                require(end - begin >= blocks / ks && end - begin <= (blocks + ks - 1) / ks,
                        "partition balanced");
                begin = end;
            }
            require(begin == blocks, "partition covers exact [0, blocks)");
        }
    }
    require(!vnni::vnni_verify_for(1, 6656, 33280, 5), "vnni_verify_for M=1 K=33280 false");
    require(!vnni::vnni_verify_for(3, 6656, 33280, 6), "vnni_verify_for respects raised min_m");
    for (int m = 2; m <= 8; ++m)
        require(vnni::vnni_verify_for(m, 6656, 33280, 5), "vnni_verify_for M=2..8 K=33280 true");
    for (int m = 1; m <= 8; ++m)
        for (int n : {1024, 4096, 6656, 16384, 19968})
            require(vnni::vnni_verify_for(m, n, 6656, 5) == vnni::vnni_verify(m, n, 5),
                    "vnni_verify_for K=6656 matches vnni_verify");
    std::printf("HOST_W24N_VNNI_PASS checks=%d\n", checks);
}

#ifndef B70_SHARED_HOST_ONLY
#ifndef B70_XE_LPG
void put32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }

std::vector<uint8_t> weights(int n, int k, uint32_t seed = 11) {
    std::vector<uint8_t> w(size_t(n) * (k / 256) * 144);
    for (int row = 0; row < n; ++row) {
        for (int b = 0; b < k / 256; ++b) {
            uint8_t* p = w.data() + (size_t(row) * (k / 256) + b) * 144;
            const uint16_t d = uint16_t(0x2600 + ((row + b) & 7));
            const uint16_t dm = uint16_t(0x1980 + ((row + 2 * b) & 3));
            std::memcpy(p, &d, 2);
            std::memcpy(p + 2, &dm, 2);
            put32(p + 4, 0x01010101u);
            const uint32_t m = uint32_t((row + 3 * b) & 63);
            put32(p + 8, (m | ((m & 48u) << 2)) * 0x01010101u);
            put32(p + 12, (1u | ((m & 15u) << 4)) * 0x01010101u);
            for (int i = 0; i < 128; ++i)
                p[16 + i] = uint8_t(seed + 37 * row + 71 * b + 19 * i);
        }
    }
    return w;
}

std::vector<float> input(int m, int k) {
    std::vector<float> x(size_t(m) * k);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = std::sin(float(i) * 0.017f) * 0.2f + float(int(i % 13) - 6) * 0.001f;
    return x;
}

float bf_round(float v) {
    const uint32_t u = std::bit_cast<uint32_t>(v);
    const uint32_t rounded = u + 0x7fffu + ((u >> 16) & 1u);
    return std::bit_cast<float>(rounded & 0xffff0000u);
}

// When planes != 0, both d*q and neg_min multiply the exact BF16 activation plane(s).
std::vector<float> reference(const std::vector<uint8_t>& w, const std::vector<float>& x,
                             int n_rows, int k, int m, int planes) {
    std::vector<float> y(size_t(m) * n_rows), rounded = x;
    if (planes) {
        for (float& v : rounded) {
            const float hi = bf_round(v);
            v = planes == 1 ? hi : hi + bf_round(v - hi);
        }
    }
    const int blocks = k / 256;
    for (int row = 0; row < n_rows; ++row) {
        for (int token = 0; token < m; ++token) {
            double sum = 0.0;
            for (int b = 0; b < blocks; ++b) {
                const uint8_t* src = w.data() + (size_t(row) * blocks + b) * 144;
                uint32_t h[4];
                std::memcpy(h, src, sizeof(h));
                const float d = b70::f16_bits_to_f32(uint16_t(h[0]));
                const float neg = -b70::f16_bits_to_f32(uint16_t(h[0] >> 16)) * float(h[2] & 63u);
                for (int col = 0; col < 256; ++col) {
                    const size_t i = size_t(token) * k + b * 256 + col;
                    const int code = (src[16 + (col / 64) * 32 + col % 32] >> (4 * ((col / 32) % 2))) & 15;
                    sum += double(rounded[i]) * (d * code + neg);
                }
            }
            y[size_t(token) * n_rows + row] = float(sum);
        }
    }
    return y;
}

struct Buffer {
    sycl::queue& q;
    void* p;
    Buffer(sycl::queue& q, size_t bytes) : q(q), p(sycl::aligned_alloc_device(64, bytes, q)) {
        require(p != nullptr, "USM alloc");
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { q.wait(); sycl::free(p, q); }
    template<class T> T* as() { return static_cast<T*>(p); }
};

struct Packed {
    std::vector<vnni::PackedUniformQ4KTile16x256> tiles;
    Packed(int n, int k) : tiles(vnni::packed_bytes(n, k) / vnni::kTileBytes) {}
    uint8_t* data() { return reinterpret_cast<uint8_t*>(tiles.data()); }
    size_t size() const { return tiles.size() * sizeof(tiles[0]); }
};

std::vector<float> read_vec(sycl::queue& q, const float* p, size_t count) {
    std::vector<float> v(count);
    q.memcpy(v.data(), p, count * sizeof(float)).wait_and_throw();
    return v;
}

void check_accuracy(const std::vector<float>& got, const std::vector<float>& ref,
                    int ref_period, int n, int m, int planes, const char* what,
                    float& worst2, double& min_cos1, float& worst1_bf) {
    double dot = 0.0, aa = 0.0, bb = 0.0;
    float max_abs = 0.0f;
    for (int tok = 0; tok < m; ++tok) {
        for (int row = 0; row < n; ++row) {
            const float g = got[size_t(tok) * n + row];
            const float r = ref[size_t(tok) * ref_period + (row % ref_period)];
            require(std::isfinite(g), "nonfinite output");
            const float err = std::abs(g - r);
            if (!(planes == 2 ? (err < 5e-4f) : (err < 1e-3f + 1e-5f * std::abs(r)))) {
                std::fprintf(stderr, "%s planes=%d m=%d n=%d tok=%d row=%d got=%g ref=%g err=%g\n",
                             what, planes, m, n, tok, row, g, r, err);
                throw std::runtime_error(what);
            }
            max_abs = std::max(max_abs, err);
            dot += double(g) * r;
            aa += double(g) * g;
            bb += double(r) * r;
            ++checks;
        }
    }
    const double cos = dot / std::sqrt(std::max(1e-30, aa * bb));
    if (planes == 2) {
        worst2 = std::max(worst2, max_abs);
    } else {
        worst1_bf = std::max(worst1_bf, max_abs);
        min_cos1 = std::min(min_cos1, cos);
        require(cos >= 0.99999, "1-plane cosine vs BF16-plane ref");
    }
}

void gpu_tests(sycl::queue& q) {
    Buffer partials(q, vnni::kMaxPartialsFloats * sizeof(float));
    float worst2 = 0.0f, worst1_bf = 0.0f;
    double min_cos1 = 1.0;

    struct Shape { int n, k; std::vector<int> ms; };
    const Shape shapes[] = {
        {1024, 6656, {2, 3, 4, 5, 8, 9, 64, 65, 256}},
        {6656, 19968, {2, 3, 4, 5, 8, 9, 64, 65, 256}},
        {6656, 33280, {2, 3, 4, 5, 8, 9, 64, 65, 256}},
    };

    for (const Shape& sh : shapes) {
        constexpr int period = 256;
        const int n = sh.n, k = sh.k;
        auto raw = weights(n, k, 11);
        const size_t repeat = size_t(period) * (k / 256) * 144;
        require(n % period == 0 && std::memcmp(raw.data(), raw.data() + repeat, raw.size() - repeat) == 0,
                "weight periodicity");
        Packed packed(n, k);
        require(vnni::pack_uniform_q4k_rows_to_vnni(raw.data(), n, k, packed.data()), "pack VNNI");
        Buffer rw(q, raw.size()), pw(q, packed.size());
        q.memcpy(rw.p, raw.data(), raw.size());
        q.memcpy(pw.p, packed.data(), packed.size());
        b70::DevWeight raw_dw{rw.as<uint8_t>(), b70::GGML_Q4_K, n, k, 1, size_t(k / 256 * 144), 0, raw.size()};

        const int max_m = 256;
        auto host_x = input(max_m, k);
        Buffer dx(q, host_x.size() * 4);
        Buffer pack(q, 2 * size_t(max_m) * k * sizeof(vnni::bf16));
        Buffer sums(q, size_t(max_m) * (k / 256) * 4);
        Buffer y0(q, size_t(max_m) * n * 4), y1(q, size_t(max_m) * n * 4);
        q.memcpy(dx.p, host_x.data(), host_x.size() * 4);
        q.wait_and_throw();

        for (int m : sh.ms) {
            if (m <= 8) {
                b70::q4k_uniform::project(q, raw_dw, dx.as<float>(), y0.as<float>(), m, ::b70::prof_emit);
                vnni::simt_project(q, pw.as<uint8_t>(), dx.as<float>(), y1.as<float>(), n, k, m);
                const auto a = read_vec(q, y0.as<float>(), size_t(m) * n);
                const auto b = read_vec(q, y1.as<float>(), size_t(m) * n);
                require(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0, "SimtProject 0-ULP");
            }
            for (int planes : {1, 2}) {
                const auto ref = reference(raw, host_x, period, k, m, planes);
                if (m <= 8) {
                    const int ks = vnni::select_project_ks(m, n, k);
                    vnni::dpas_project(q, pw.as<uint8_t>(), dx.as<float>(), pack.as<vnni::bf16>(),
                                       sums.as<float>(), partials.as<float>(), y0.as<float>(),
                                       n, k, m, planes, ks, false, false);
                    const auto g0 = read_vec(q, y0.as<float>(), size_t(m) * n);
                    check_accuracy(g0, ref, period, n, m, planes, "DpasProject", worst2, min_cos1, worst1_bf);

                    // same_input=true must be bit-identical to same_input=false
                    q.memset(y1.p, 0xff, size_t(m) * n * 4);
                    vnni::dpas_project(q, pw.as<uint8_t>(), dx.as<float>(), pack.as<vnni::bf16>(),
                                       sums.as<float>(), partials.as<float>(), y1.as<float>(),
                                       n, k, m, planes, ks, true, false);
                    const auto g1 = read_vec(q, y1.as<float>(), size_t(m) * n);
                    require(std::memcmp(g0.data(), g1.data(), g0.size() * sizeof(float)) == 0,
                            "DpasProject same_input bit-exact");
                } else {
                    vnni::dpas_prefill(q, pw.as<uint8_t>(), dx.as<float>(), y0.as<float>(),
                                       n, k, m, pack.as<vnni::bf16>(), sums.as<float>(), planes, false);
                    const auto g0 = read_vec(q, y0.as<float>(), size_t(m) * n);
                    check_accuracy(g0, ref, period, n, m, planes, "DpasPrefill", worst2, min_cos1, worst1_bf);

                    q.memset(y1.p, 0xff, size_t(m) * n * 4);
                    vnni::dpas_prefill(q, pw.as<uint8_t>(), dx.as<float>(), y1.as<float>(),
                                       n, k, m, pack.as<vnni::bf16>(), sums.as<float>(), planes, true);
                    const auto g1 = read_vec(q, y1.as<float>(), size_t(m) * n);
                    require(std::memcmp(g0.data(), g1.data(), g0.size() * sizeof(float)) == 0,
                            "DpasPrefill same_input bit-exact");
                }
            }
        }
    }

    // SimtGateUpSwiGLU 0-ULP parity on K=6656
    {
        constexpr int n = 512, k = 6656;
        auto rg = weights(n, k, 13), ru = weights(n, k, 29);
        Packed pg(n, k), pu(n, k);
        require(vnni::pack_uniform_q4k_rows_to_vnni(rg.data(), n, k, pg.data()), "pack gate");
        require(vnni::pack_uniform_q4k_rows_to_vnni(ru.data(), n, k, pu.data()), "pack up");
        Buffer drg(q, rg.size()), dru(q, ru.size()), dpg(q, pg.size()), dpu(q, pu.size());
        q.memcpy(drg.p, rg.data(), rg.size());
        q.memcpy(dru.p, ru.data(), ru.size());
        q.memcpy(dpg.p, pg.data(), pg.size());
        q.memcpy(dpu.p, pu.data(), pu.size());
        b70::DevWeight dwg{drg.as<uint8_t>(), b70::GGML_Q4_K, n, k, 1, size_t(k / 256 * 144), 0, rg.size()};
        b70::DevWeight dwu{dru.as<uint8_t>(), b70::GGML_Q4_K, n, k, 1, size_t(k / 256 * 144), 0, ru.size()};
        auto hx = input(8, k);
        Buffer dx(q, hx.size() * 4), y0(q, 8 * n * 4), y1(q, 8 * n * 4);
        q.memcpy(dx.p, hx.data(), hx.size() * 4);
        for (int m : {1, 2, 4, 8}) {
            b70::q4k_uniform::gate_up_swiglu(q, dwg, dwu, dx.as<float>(), y0.as<float>(), m, ::b70::prof_emit);
            vnni::simt_gate_up_swiglu(q, dpg.as<uint8_t>(), dpu.as<uint8_t>(),
                                      dx.as<float>(), y1.as<float>(), n, k, m);
            const auto a = read_vec(q, y0.as<float>(), size_t(m) * n);
            const auto b = read_vec(q, y1.as<float>(), size_t(m) * n);
            require(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0, "SimtGateUpSwiGLU 0-ULP");
        }
    }

    std::printf("GPU_W24N_VNNI_NUMERICS_PASS checks=%d two_max_abs=%.6g one_bf_max_abs=%.6g one_min_cos=%.9g\n",
                checks, worst2, worst1_bf, min_cos1);
}
#endif
#endif
} // namespace

int main(int argc, char** argv) {
    bool gpu = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--gpu") == 0) gpu = true;
    host_tests();
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
    if (gpu) {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        std::printf("DEV %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        gpu_tests(q);
    }
#else
    if (gpu) throw std::runtime_error("GPU mode requires BMG SYCL build");
#endif
    return 0;
}
