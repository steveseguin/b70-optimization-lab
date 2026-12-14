#!/usr/bin/env python3
"""No-model Wave-20C Gemma4 MTP P2P broadcast+pick parity and timeout gate.

Run with oneAPI on PATH (uses OpenCL CPU by default); set
B70_TEST_SYCL_DEVICE=level_zero:gpu for a B70 device. No GGUF or network.
The source contract runs without oneAPI; kernel checks are skipped in that case.
"""
import shutil
import subprocess
import unittest
from pathlib import Path

from test_wave15i_ple_fuse_mrope_mtp import MODELS, compile_and_run_sycl, marked

ROOT = Path(__file__).resolve().parents[2]
MTP_HEADER = MODELS / "gemma4_mtp.hpp"
OTHER_TU = MODELS / "other_models_tu.cpp"
NAME = "Wave-20C Gemma4 MTP P2P pick kernels"

MAIN = r"""
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace b70;

template <typename T>
struct DevBuf {
    sycl::queue& q;
    T* ptr = nullptr;
    size_t n = 0;
    DevBuf(sycl::queue& qq, size_t count) : q(qq), n(count) {
        ptr = sycl::malloc_device<T>(n, q);
        if (!ptr) throw std::runtime_error("USM alloc failed");
        q.memset(ptr, 0, n * sizeof(T)).wait_and_throw();
    }
    void upload(const std::vector<T>& v) {
        if (v.size() > n) throw std::runtime_error("upload overflow");
        q.memcpy(ptr, v.data(), v.size() * sizeof(T)).wait_and_throw();
    }
    std::vector<T> download() {
        std::vector<T> out(n);
        q.memcpy(out.data(), ptr, n * sizeof(T)).wait_and_throw();
        return out;
    }
    ~DevBuf() {
        q.wait();
        if (ptr) sycl::free(ptr, q);
    }
};

struct NormScaleScoreKernel {
    const float* norm;
    const float* base;
    float* logits;
    int V;
    int n_embd;
    int rank;
    void operator()(sycl::nd_item<1> it) const {
        const int i = static_cast<int>(it.get_global_id(0));
        if (i >= V) return;
        const float w = norm[i % n_embd];
        logits[i] = base[i] + (rank == 0 ? 0.25f * w : -0.25f * w);
    }
};

int32_t host_pick_oracle(const std::vector<std::vector<float>>& shards, int shard_v) {
    const int world = static_cast<int>(shards.size());
    std::vector<int32_t> best_id(static_cast<size_t>(world), 0);
    std::vector<float> best_val(static_cast<size_t>(world), 0.0f);
    for (int r = 0; r < world; ++r) {
        float bv = -1e38f;
        int32_t bi = 0;
        for (int i = 0; i < shard_v; ++i) {
            const float v = shards[static_cast<size_t>(r)][static_cast<size_t>(i)];
            if (v > bv) { bv = v; bi = i; }
        }
        best_id[static_cast<size_t>(r)] = bi;
        best_val[static_cast<size_t>(r)] = shards[static_cast<size_t>(r)][static_cast<size_t>(bi)];
    }
    int best_r = 0;
    for (int r = 1; r < world; ++r) {
        const float v = best_val[static_cast<size_t>(r)];
        const float bv = best_val[static_cast<size_t>(best_r)];
        if (v > bv || (std::isnan(bv) && !std::isnan(v))) best_r = r;
    }
    return best_id[static_cast<size_t>(best_r)] + best_r * shard_v;
}

template <int WG>
struct RecordKernel {
    const float* L;
    Gemma4MtpP2pPickRecord* out;
    int V;
    sycl::local_accessor<float, 1> smax;
    sycl::local_accessor<int32_t, 1> sidx;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        int32_t idx = 0;
        float val = 0.0f;
        gemma4_mtp_pick_wg<WG>(it, L, V, smax, sidx, idx, val);
        if (it.get_local_id(0) == 0) {
            Gemma4MtpP2pPickRecord rec;
            rec.id = idx;
            rec.val = val;
            out[0] = rec;
        }
    }
};

struct PersistentHarness {
    sycl::queue& q;
    int world = 0;
    int n_embd = 0;
    int shard_v = 0;
    std::vector<std::unique_ptr<DevBuf<uint32_t>>> boxes;
    std::vector<std::unique_ptr<DevBuf<float>>> dst_norms;
    std::vector<std::unique_ptr<DevBuf<float>>> base_logits;
    std::vector<std::unique_ptr<DevBuf<float>>> logits;
    DevBuf<float> d_norm;
    DevBuf<Gemma4MtpP2pPickRecord> d_rec0;
    DevBuf<int32_t> d_out_id;

    PersistentHarness(sycl::queue& qq, int w, int e, int sv)
        : q(qq), world(w), n_embd(e), shard_v(sv),
          d_norm(qq, static_cast<size_t>(e)), d_rec0(qq, 1), d_out_id(qq, 1) {
        for (int r = 0; r < world; ++r) {
            boxes.push_back(std::make_unique<DevBuf<uint32_t>>(q, Gemma4MtpP2pLayout::kMailboxFloats));
            dst_norms.push_back(std::make_unique<DevBuf<float>>(q, static_cast<size_t>(e)));
            base_logits.push_back(std::make_unique<DevBuf<float>>(q, static_cast<size_t>(sv)));
            logits.push_back(std::make_unique<DevBuf<float>>(q, static_cast<size_t>(sv)));
        }
    }

    void seed_seq(uint32_t initial_seq) {
        for (int r = 0; r < world; ++r) {
            std::vector<uint32_t> b(Gemma4MtpP2pLayout::kMailboxFloats, 0u);
            b[Gemma4MtpP2pLayout::kNormSeqWord] = initial_seq;
            for (int k = 1; k < world; ++k) {
                const size_t base = Gemma4MtpP2pLayout::kPickSlotBase +
                                    static_cast<size_t>(k) * Gemma4MtpP2pLayout::kPickSlotStride;
                b[base + 2u] = initial_seq;
            }
            boxes[static_cast<size_t>(r)]->upload(b);
        }
    }

    void step(const std::vector<float>& norm, const std::vector<std::vector<float>>& shards, uint32_t seq,
              bool depend_on_norm, size_t& checked) {
        d_norm.upload(norm);
        std::array<uint32_t*, Gemma4MtpP2pLayout::kMaxRanks> peer_boxes0{};
        for (int r = 1; r < world; ++r) peer_boxes0[static_cast<size_t>(r)] = boxes[static_cast<size_t>(r)]->ptr;
        if (depend_on_norm) {
            for (int r = 0; r < world; ++r) base_logits[static_cast<size_t>(r)]->upload(shards[static_cast<size_t>(r)]);
        } else {
            for (int r = 0; r < world; ++r) logits[static_cast<size_t>(r)]->upload(shards[static_cast<size_t>(r)]);
        }

        q.parallel_for(
            sycl::nd_range<1>(Gemma4MtpP2pBroadcastNormKernel::WG, Gemma4MtpP2pBroadcastNormKernel::WG),
            Gemma4MtpP2pBroadcastNormKernel{d_norm.ptr, boxes[0]->ptr, peer_boxes0, n_embd, world, seq});

        for (int r = 1; r < world; ++r) {
            const size_t ri = static_cast<size_t>(r);
            q.parallel_for(
                sycl::nd_range<1>(Gemma4MtpP2pWaitNormKernel::WG, Gemma4MtpP2pWaitNormKernel::WG),
                Gemma4MtpP2pWaitNormKernel{boxes[ri]->ptr, dst_norms[ri]->ptr, n_embd, seq});
            if (depend_on_norm) {
                const size_t glob = ((static_cast<size_t>(shard_v) + 15u) / 16u) * 16u;
                q.parallel_for(sycl::nd_range<1>(glob, 16),
                               NormScaleScoreKernel{dst_norms[ri]->ptr, base_logits[ri]->ptr, logits[ri]->ptr, shard_v,
                                                    n_embd, r});
            }
            constexpr int PICK_WG = Gemma4MtpShardPickP2pPublishKernel::WG;
            const float* L = logits[ri]->ptr;
            uint32_t* own_r = boxes[ri]->ptr;
            uint32_t* box0 = boxes[0]->ptr;
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> smax(PICK_WG, h);
                sycl::local_accessor<int32_t, 1> sidx(PICK_WG, h);
                h.parallel_for(sycl::nd_range<1>(PICK_WG, PICK_WG),
                               Gemma4MtpShardPickP2pPublishKernel{L, own_r, box0, shard_v, r, seq, smax, sidx});
            });
        }

        if (depend_on_norm) {
            const size_t glob = ((static_cast<size_t>(shard_v) + 15u) / 16u) * 16u;
            q.parallel_for(sycl::nd_range<1>(glob, 16),
                           NormScaleScoreKernel{d_norm.ptr, base_logits[0]->ptr, logits[0]->ptr, shard_v, n_embd, 0});
        }
        {
            constexpr int REC_WG = 256;
            const float* L0 = logits[0]->ptr;
            Gemma4MtpP2pPickRecord* rec0 = d_rec0.ptr;
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> smax(REC_WG, h);
                sycl::local_accessor<int32_t, 1> sidx(REC_WG, h);
                h.parallel_for(sycl::nd_range<1>(REC_WG, REC_WG),
                               RecordKernel<REC_WG>{L0, rec0, shard_v, smax, sidx});
            });
        }

        q.parallel_for(
            sycl::nd_range<1>(Gemma4MtpP2pMergePickKernel::WG, Gemma4MtpP2pMergePickKernel::WG),
            Gemma4MtpP2pMergePickKernel{boxes[0]->ptr, d_rec0.ptr, d_out_id.ptr, world, shard_v, seq});
        q.wait_and_throw();

        std::vector<std::vector<float>> oracle_shards = shards;
        if (depend_on_norm) {
            for (int r = 0; r < world; ++r) {
                for (int i = 0; i < shard_v; ++i) {
                    const float w = norm[static_cast<size_t>(i % n_embd)];
                    oracle_shards[static_cast<size_t>(r)][static_cast<size_t>(i)] +=
                        (r == 0 ? 0.25f * w : -0.25f * w);
                }
            }
        }
        const int32_t want_id = host_pick_oracle(oracle_shards, shard_v);
        const int32_t got_id = d_out_id.download()[0];
        if (got_id != want_id) {
            std::cerr << "Mismatch world=" << world << " shard_v=" << shard_v << " seq=" << seq
                      << ": got=" << got_id << " want=" << want_id << "\n";
            throw std::runtime_error("pick oracle mismatch");
        }
        for (int r = 0; r < world; ++r) {
            auto b = boxes[static_cast<size_t>(r)]->download();
            if (b[Gemma4MtpP2pLayout::kTimeoutWord] != 0u) throw std::runtime_error("unexpected timeout");
            if (r > 0) {
                auto dn = dst_norms[static_cast<size_t>(r)]->download();
                for (int i = 0; i < n_embd; ++i) {
                    if (std::bit_cast<uint32_t>(dn[static_cast<size_t>(i)]) !=
                        std::bit_cast<uint32_t>(norm[static_cast<size_t>(i)])) {
                        throw std::runtime_error("dst_norm bit mismatch");
                    }
                }
            }
        }
        ++checked;
    }
};

void test_timeouts(sycl::queue& q, size_t& checked) {
    DevBuf<uint32_t> box0(q, Gemma4MtpP2pLayout::kMailboxFloats);
    DevBuf<uint32_t> box1(q, Gemma4MtpP2pLayout::kMailboxFloats);
    DevBuf<float> dst_norm1(q, 32);
    dst_norm1.upload(std::vector<float>(32, 9.5f));
    DevBuf<Gemma4MtpP2pPickRecord> rec0(q, 1);
    DevBuf<int32_t> out_id(q, 1);
    DevBuf<float> L1(q, 64);
    out_id.upload({-777});

    // 1. WaitNorm times out if norm_seq_word never reaches seq, and MUST zero dst_norm1 (no stale/mailbox read).
    q.parallel_for(
        sycl::nd_range<1>(Gemma4MtpP2pWaitNormKernel::WG, Gemma4MtpP2pWaitNormKernel::WG),
        Gemma4MtpP2pWaitNormKernel{box1.ptr, dst_norm1.ptr, 32, 5u, /*poll_limit=*/32u});
    q.wait_and_throw();
    auto b1 = box1.download();
    if (b1[Gemma4MtpP2pLayout::kTimeoutWord] != 5u) throw std::runtime_error("WaitNorm did not record timeout");
    for (float v : dst_norm1.download()) {
        if (v != 0.0f) throw std::runtime_error("WaitNorm did not zero dst_norm on timeout");
    }

    // Once sticky timeout is set on box1, ShardPickP2pPublishKernel must not publish into box0.
    constexpr int PICK_WG = Gemma4MtpShardPickP2pPublishKernel::WG;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smax(PICK_WG, h);
        sycl::local_accessor<int32_t, 1> sidx(PICK_WG, h);
        h.parallel_for(sycl::nd_range<1>(PICK_WG, PICK_WG),
                       Gemma4MtpShardPickP2pPublishKernel{L1.ptr, box1.ptr, box0.ptr, 64, 1, 5u, smax, sidx});
    });
    q.wait_and_throw();
    auto b0 = box0.download();
    if (b0[Gemma4MtpP2pLayout::kPickSlotBase + Gemma4MtpP2pLayout::kPickSlotStride + 2u] != 0u)
        throw std::runtime_error("PublishKernel wrote slot despite sticky timeout");

    // 2. MergePick times out across shared poll budget across world=4, preserves sentinel out_id, sets sticky timeout.
    q.parallel_for(
        sycl::nd_range<1>(Gemma4MtpP2pMergePickKernel::WG, Gemma4MtpP2pMergePickKernel::WG),
        Gemma4MtpP2pMergePickKernel{box0.ptr, rec0.ptr, out_id.ptr, 4, 64, 9u, /*poll_limit=*/32u});
    q.wait_and_throw();
    b0 = box0.download();
    if (b0[Gemma4MtpP2pLayout::kTimeoutWord] != 9u) throw std::runtime_error("MergePick did not record timeout");
    if (out_id.download()[0] != -777) throw std::runtime_error("MergePick overwrote out_id on timeout");

    // Once box0 has sticky timeout, BroadcastNorm must return early without writing peer norm_seq_word.
    DevBuf<float> d_norm(q, 16);
    d_norm.upload(std::vector<float>(16, 1.5f));
    DevBuf<uint32_t> box2(q, Gemma4MtpP2pLayout::kMailboxFloats);
    std::array<uint32_t*, Gemma4MtpP2pLayout::kMaxRanks> peers{};
    peers[1] = box2.ptr;
    q.parallel_for(
        sycl::nd_range<1>(Gemma4MtpP2pBroadcastNormKernel::WG, Gemma4MtpP2pBroadcastNormKernel::WG),
        Gemma4MtpP2pBroadcastNormKernel{d_norm.ptr, box0.ptr, peers, 16, 2, 10u});
    q.wait_and_throw();
    if (box2.download()[Gemma4MtpP2pLayout::kNormSeqWord] != 0u)
        throw std::runtime_error("BroadcastNorm wrote seq despite sticky timeout");
    checked += 4;
}
} // namespace

int main() {
    sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order{}};
    size_t checked = 0;
    std::mt19937 rng(20261214);
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    // Persistent 2-rank harness testing exact ties, raw L[0] <= -1e38f semantics, -0.0/+0.0, NaN, and wraparound.
    {
        PersistentHarness h2(q, 2, 1024, 256);
        std::vector<float> norm(1024);
        for (int i = 0; i < 1024; ++i) norm[static_cast<size_t>(i)] = static_cast<float>((i % 31) - 15) * 0.125f;
        norm[0] = -0.0f;

        h2.seed_seq(UINT32_MAX - 2u);
        std::vector<std::vector<float>> tie01(2, std::vector<float>(256, -5.0f));
        tie01[0][19] = 4.25f; tie01[0][77] = 4.25f; tie01[1][3] = 4.25f;
        h2.step(norm, tie01, UINT32_MAX - 1u, false, checked);

        // Competing all <= -1e38f shards: must compare raw L[0], not -1e38f sentinel.
        std::vector<std::vector<float>> below_thresh(2, std::vector<float>(256, -3.3e38f));
        below_thresh[0][0] = -3e38f; below_thresh[0][9] = -2e38f;
        below_thresh[1][0] = -2.5e38f; below_thresh[1][42] = -3.2e38f;
        h2.step(norm, below_thresh, UINT32_MAX, false, checked);

        // Wraparound UINT32_MAX -> 1 -> 2 + NaN vs finite -> Rank 1 wins.
        std::vector<std::vector<float>> nan_vs_fin(2, std::vector<float>(256, qnan));
        nan_vs_fin[1][0] = -2e38f; nan_vs_fin[1][42] = -1.5e38f;
        h2.step(norm, nan_vs_fin, 1u, false, checked);

        // Signed zero + all NaN across both ranks -> Rank 0 id 0.
        std::vector<std::vector<float>> signed_zero(2, std::vector<float>(256, -0.0f));
        signed_zero[1][12] = +0.0f;
        h2.step(norm, signed_zero, 2u, false, checked);
        std::vector<std::vector<float>> all_nan(2, std::vector<float>(256, qnan));
        h2.step(norm, all_nan, 3u, false, checked);
    }

    // Persistent 4-rank harness with norm-dependent logits & consecutive draft steps across wraparound.
    {
        PersistentHarness h4(q, 4, 333, 512);
        h4.seed_seq(UINT32_MAX - 1u);
        std::uniform_real_distribution<float> dist(-20.f, 20.f);
        const std::array<uint32_t, 4> seqs{UINT32_MAX, 1u, 2u, 3u};
        for (uint32_t seq : seqs) {
            std::vector<float> norm(333);
            for (float& x : norm) x = dist(rng);
            std::vector<std::vector<float>> shards(4, std::vector<float>(512));
            for (auto& s : shards)
                for (float& x : s) x = dist(rng);
            h4.step(norm, shards, seq, true, checked);
        }
    }

    // Randomized 2-rank norm-dependent stress sweeps.
    {
        PersistentHarness h2s(q, 2, 1024, 768);
        std::uniform_real_distribution<float> dist(-20.f, 20.f);
        for (int iter = 0; iter < 4; ++iter) {
            std::vector<float> norm(1024);
            for (float& x : norm) x = dist(rng);
            std::vector<std::vector<float>> shards(2, std::vector<float>(768));
            for (auto& s : shards)
                for (float& x : s) x = dist(rng);
            h2s.step(norm, shards, static_cast<uint32_t>(1 + iter), true, checked);
        }
    }

    test_timeouts(q, checked);
    std::cout << "PASS " << checked << " cases\n";
    return 0;
}
"""


class Gemma4MtpP2pPickTest(unittest.TestCase):
    def test_source_contract(self):
        text = MTP_HEADER.read_text(encoding="utf-8")
        block = marked(text, NAME)
        self.assertIn("Gemma4MtpP2pBroadcastNormKernel", block)
        self.assertIn("Gemma4MtpP2pWaitNormKernel", block)
        self.assertIn("Gemma4MtpShardPickP2pPublishKernel", block)
        self.assertIn("Gemma4MtpP2pMergePickKernel", block)
        self.assertIn("sycl::group_barrier(it.get_group(), sycl::memory_scope::system)", block)
        self.assertIn("sycl::atomic_fence(sycl::memory_order::release, system)", block)
        self.assertIn("sycl::atomic_fence(sycl::memory_order::acquire, system)", block)
        self.assertIn("B70_GEMMA4_MTP_P2P_PICK", text)
        self.assertIn("init_p2p_pick", text)
        self.assertIn("sharded_pick_p2p_submit", text)

    def test_syntax_only_xe2_and_xelpg(self):
        if shutil.which("icpx") is None:
            self.skipTest("icpx not found on PATH")
        base_cmd = [
            "icpx", "-fsycl", "-std=c++20", "-fsyntax-only", "-Wall", "-Wextra", "-Werror",
            f"-I{ROOT / 'arcane/include'}",
            f"-I{ROOT / 'arcane/include/runtime'}",
            f"-I{ROOT / 'arcane/include/loaders'}",
            f"-I{ROOT / 'arcane/include/kernels/attention'}",
            f"-I{ROOT / 'arcane/include/kernels/dpas'}",
            f"-I{ROOT / 'arcane/include/kernels/moe'}",
            f"-I{ROOT / 'arcane/include/kernels/norm_hc'}",
            f"-I{ROOT / 'arcane/include/kernels/quant'}",
            f"-I{ROOT / 'arcane/include/kernels/sampling'}",
            f"-I{ROOT / 'arcane/include/kernels/ssm'}",
            f"-I{ROOT / 'arcane/src/models'}",
            str(OTHER_TU),
        ]
        for extra in ([], ["-DB70_XE_LPG=1", "-Wno-unused-parameter"]):
            proc = subprocess.run(base_cmd + extra, capture_output=True, text=True, timeout=120)
            self.assertEqual(proc.returncode, 0, msg=f"flags={extra}\n{proc.stderr}")

    def test_p2p_pick_kernels_and_timeouts(self):
        text = MTP_HEADER.read_text(encoding="utf-8")
        body = marked(text, NAME)
        rc = compile_and_run_sycl(
            self,
            ["#include <array>\n#include <cstdint>\n" + body],
            MAIN,
            "test_w20c_p2p_pick",
        )
        self.assertEqual(rc, 0, "Wave-20C Gemma4 MTP P2P pick kernel test failed")


if __name__ == "__main__":
    unittest.main()
