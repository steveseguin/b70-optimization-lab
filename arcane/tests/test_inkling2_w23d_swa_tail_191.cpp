// tests/test_inkling2_w23d_swa_tail_191.cpp — Wave-23D Track B (#191): Card-4 SYCL verification of Inkling's
// 1,040-row SWA snapshot tail (WinDecK M=1,8 and WinTileK M=9,13,64) against an FP16-qNaN-poisoned 2,048-slot ring.
#include "../src/models/xe2_swa_relpe.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace sr = b70::swa_relpe;

namespace {

constexpr int NH = 24;
constexpr int NKVH = 8;
constexpr int G = NH / NKVH;
constexpr int HD = sr::HD;
constexpr int KD = NKVH * HD;
constexpr int WIN = 1024;
constexpr int EXT = 1024;
constexpr int NR = sr::NR_MAX;
constexpr int RING = 2048;
constexpr int KM = RING - 1;
constexpr int MAX_M = 64;
constexpr uint16_t FP16_QNAN = 0x7e00u;

uint16_t f32_to_f16_bits(float v) {
    sycl::half h(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float det_val(int pos, int ch, uint32_t salt) {
    const uint32_t x = uint32_t(pos) * 747796405u + uint32_t(ch) * 2891336453u + salt * 1664525u + 1013904223u;
    const int32_t s = int32_t(x & 0x3ffu) - 512;
    return float(s) * 0.001953125f;
}

int run_matrix(sycl::queue &q, int n_base, int tail, bool expect_clean, int &cases_checked) {
    const size_t kv_ring_elems = size_t(RING) * KD;
    std::vector<uint16_t> h_k_ref(kv_ring_elems), h_vt_ref(kv_ring_elems);
    std::vector<uint16_t> h_k_test(kv_ring_elems), h_vt_test(kv_ring_elems);
    std::vector<float> h_q(size_t(MAX_M) * NH * HD);
    std::vector<float> h_rc(size_t(MAX_M) * NH * NR);
    std::vector<float> h_rel_bias(size_t(EXT) * NR);
    std::vector<float> h_sink(size_t(MAX_M) * NH);
    std::vector<float> h_gate(size_t(MAX_M) * NH * HD);

    for (int r = 0; r < MAX_M; ++r) {
        for (int c = 0; c < NH * HD; ++c) {
            h_q[size_t(r) * NH * HD + size_t(c)] = det_val(r, c, 1u) * 2.0f;
            h_gate[size_t(r) * NH * HD + size_t(c)] = det_val(r, c, 2u) * 1.5f;
        }
        for (int h = 0; h < NH; ++h) {
            h_sink[size_t(r) * NH + size_t(h)] = -0.5f + det_val(r, h, 3u);
            for (int i = 0; i < NR; ++i)
                h_rc[size_t(r) * NH * NR + size_t(h) * NR + size_t(i)] = det_val(r * NH + h, i, 4u);
        }
    }
    for (int d = 0; d < EXT; ++d)
        for (int i = 0; i < NR; ++i)
            h_rel_bias[size_t(d) * NR + size_t(i)] = det_val(d, i, 5u) * 0.5f;

    uint16_t *d_k_ref = sycl::malloc_device<uint16_t>(kv_ring_elems, q);
    uint16_t *d_vt_ref = sycl::malloc_device<uint16_t>(kv_ring_elems, q);
    uint16_t *d_k_test = sycl::malloc_device<uint16_t>(kv_ring_elems, q);
    uint16_t *d_vt_test = sycl::malloc_device<uint16_t>(kv_ring_elems, q);
    float *d_q = sycl::malloc_device<float>(h_q.size(), q);
    float *d_rc = sycl::malloc_device<float>(h_rc.size(), q);
    float *d_rel_bias = sycl::malloc_device<float>(h_rel_bias.size(), q);
    float *d_sink = sycl::malloc_device<float>(h_sink.size(), q);
    float *d_gate = sycl::malloc_device<float>(h_gate.size(), q);
    float *d_out_ref = sycl::malloc_device<float>(h_q.size(), q);
    float *d_out_test = sycl::malloc_device<float>(h_q.size(), q);
    if (!d_k_ref || !d_vt_ref || !d_k_test || !d_vt_test || !d_q || !d_rc || !d_rel_bias ||
        !d_sink || !d_gate || !d_out_ref || !d_out_test) {
        throw std::runtime_error("device malloc failed");
    }

    q.memcpy(d_q, h_q.data(), h_q.size() * sizeof(float));
    q.memcpy(d_rc, h_rc.data(), h_rc.size() * sizeof(float));
    q.memcpy(d_rel_bias, h_rel_bias.data(), h_rel_bias.size() * sizeof(float));
    q.memcpy(d_sink, h_sink.data(), h_sink.size() * sizeof(float));
    q.memcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(float));
    q.wait_and_throw();

    sr::Workspace ws = sr::alloc_workspace(q, 0, 0, WIN, MAX_M, NKVH, G);
    const int widths[] = {1, 8, 9, 13, 64};
    std::vector<float> out_ref, out_test;
    int mismatches = 0, nans = 0;

    for (int align = 0; align < 16; ++align) {
        const int n = n_base + align;
        for (int m : widths) {
            if (!expect_clean && (align != 14 || m != 13)) continue;
            std::fill(h_k_test.begin(), h_k_test.end(), FP16_QNAN);
            std::fill(h_vt_test.begin(), h_vt_test.end(), FP16_QNAN);

            // Seed full prior history [n - RING, n + m), then keep only [n - tail, n + m) in test ring.
            for (int p = n - RING; p < n + m; ++p) {
                const int slot = p & KM;
                const bool kept = (p >= n - tail);
                for (int c = 0; c < KD; ++c) {
                    const uint16_t kv = f32_to_f16_bits(det_val(p, c, 11u));
                    const uint16_t vv = f32_to_f16_bits(det_val(p, c, 17u));
                    h_k_ref[size_t(slot) * KD + size_t(c)] = kv;
                    h_vt_ref[size_t(c) * RING + size_t(slot)] = vv;
                    if (kept) {
                        h_k_test[size_t(slot) * KD + size_t(c)] = kv;
                        h_vt_test[size_t(c) * RING + size_t(slot)] = vv;
                    }
                }
            }
            q.memcpy(d_k_ref, h_k_ref.data(), kv_ring_elems * sizeof(uint16_t));
            q.memcpy(d_vt_ref, h_vt_ref.data(), kv_ring_elems * sizeof(uint16_t));
            q.memcpy(d_k_test, h_k_test.data(), kv_ring_elems * sizeof(uint16_t));
            q.memcpy(d_vt_test, h_vt_test.data(), kv_ring_elems * sizeof(uint16_t));

            const size_t out_elems = size_t(m) * NH * HD;
            q.fill(d_out_ref, 0.0f, out_elems);
            q.fill(d_out_test, 0.0f, out_elems);
            q.wait_and_throw();

            sr::AttnArgs a{};
            a.ntok = m;
            a.pos0 = n;
            a.nh = NH;
            a.nkvh = NKVH;
            a.win = WIN;
            a.ext = EXT;
            a.scale = 1.0f / std::sqrt(float(HD));
            a.Q = d_q;
            a.vld = RING;
            a.km = KM;
            a.Rc = d_rc;
            a.rel_bias = d_rel_bias;
            a.nr = NR;
            a.sink = d_sink;
            a.gate = d_gate;

            a.K = reinterpret_cast<const sycl::half *>(d_k_ref);
            a.Vt = reinterpret_cast<const sycl::half *>(d_vt_ref);
            a.out = d_out_ref;
            sr::launch_attn_window<G>(q, a, ws);

            a.K = reinterpret_cast<const sycl::half *>(d_k_test);
            a.Vt = reinterpret_cast<const sycl::half *>(d_vt_test);
            a.out = d_out_test;
            sr::launch_attn_window<G>(q, a, ws);

            out_ref.resize(out_elems);
            out_test.resize(out_elems);
            q.memcpy(out_ref.data(), d_out_ref, out_elems * sizeof(float));
            q.memcpy(out_test.data(), d_out_test, out_elems * sizeof(float));
            q.wait_and_throw();

            ++cases_checked;
            if (std::memcmp(out_ref.data(), out_test.data(), out_elems * sizeof(float)) != 0) ++mismatches;
            for (float v : out_test) {
                if (!std::isfinite(v)) {
                    ++nans;
                    break;
                }
            }
        }
    }

    sr::free_workspace(ws);
    for (void *p : {(void *)d_k_ref, (void *)d_vt_ref, (void *)d_k_test, (void *)d_vt_test,
                    (void *)d_q, (void *)d_rc, (void *)d_rel_bias, (void *)d_sink,
                    (void *)d_gate, (void *)d_out_ref, (void *)d_out_test}) {
        sycl::free(p, q);
    }

    if (expect_clean) {
        if (mismatches != 0 || nans != 0) return 1;
        return 0;
    }
    return (mismatches > 0 && nans > 0) ? 0 : 1;
}

} // namespace

int main() {
    auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
    if (devs.empty()) {
        std::fprintf(stderr, "No SYCL GPU devices visible\n");
        return 1;
    }
    sycl::queue q(devs[0], sycl::property::queue::in_order{});
    const auto name = devs[0].get_info<sycl::info::device::name>();
    std::string bdf;
    try {
        if (devs[0].has(sycl::aspect::ext_intel_pci_address))
            bdf = devs[0].get_info<sycl::ext::intel::info::device::pci_address>();
    } catch (...) {}
    const char *aff = std::getenv("ZE_AFFINITY_MASK");
    std::printf("DEVICE name=%s bdf=%s ZE_AFFINITY_MASK=%s\n",
                name.c_str(), bdf.empty() ? "unknown" : bdf.c_str(), aff ? aff : "");

    int cases_checked = 0;
    if (run_matrix(q, 2048, 1040, true, cases_checked) != 0) return 2;
    if (run_matrix(q, 32768, 1040, true, cases_checked) != 0) return 3;
    int neg_cases = 0;
    if (run_matrix(q, 2048, 1024, false, neg_cases) != 0) return 4;

    std::printf("GPU_SWA_TAIL191 PASS tail=1040 cases=%d memcmp=0 neg_tail1024_nan=1\n", cases_checked);
    return 0;
}
