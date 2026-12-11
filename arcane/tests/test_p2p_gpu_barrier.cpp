// Wave-9L Track A. Build with oneAPI setvars sourced:
// SYCL_CACHE_PERSISTENT=0 icpx -fsycl -O2 -std=c++20 -Wall -Wextra test_p2p_gpu_barrier.cpp -lze_loader -o /tmp/test_mailbox
// Use ZE_ENABLE_PCI_ID_DEVICE_ORDER=1 ZES_ENABLE_SYSMAN=1 ONEAPI_DEVICE_SELECTOR=level_zero:gpu
// SYCL_CACHE_PERSISTENT=0 ZE_AFFINITY_MASK=0,1 (or 0,1,2,3); run once per mask/driver.
// Use SYCL_UR_USE_LEVEL_ZERO_V2=1 UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=0 on both stacks.
// For NEO 26.44, prefix the test executable with ../b70-engine/scripts/run_neo2644.sh.
// Pass esimd (default) or sycl to select the mailbox implementation.
// For the integrated test, add -fp-model=precise -ffp-contract=off -Wno-overriding-option
// to match the engine's FP32 tree. Run integrated with B70_PROF=1 and
// B70_TP_P2P_GPU_BARRIER=1 and =0 to exercise both sides of the dispatch.
// Each process checks physical BDFs before creating queues. Median of four 80-collective batches
// per arm. Timings include producer, rendezvous, real TP reducer, and final queue drain.
//
// 2026-12-09, steve-TURIND8-2L2T, spir64 JIT (icpx 2026.1.1).
//                          ESIMD host/GPU us      SYCL host/GPU us
// NEO 26.22.38646.7, TP2   11.611775 / 9.486769   11.558650 / 8.825513
//                    TP4   20.382475 / 18.454588  20.703594 / 16.636187
// NEO 26.44.40734.8, TP2   13.363613 / 11.247525  12.766850 / 9.597200
//                    TP4   21.298100 / 19.666156  21.131281 / 17.092825
// Every 1000-step run had 0 bit mismatches (32,768,000 or 65,536,000 words).
// Missing-peer injection latched on every run. Kernel journal fault delta: 0.
// No arm reached the 1.8x integration gate.
#include "tp_allreduce.hpp"
#include <sycl/ext/intel/esimd.hpp>
#include <barrier>
#include <iomanip>
#include <iostream>

namespace {
namespace es = sycl::ext::intel::esimd;
using namespace b70;
using Word = uint32_t;
constexpr size_t elements = 8 * 2048;
constexpr int steps = 1000;
constexpr int integrated_steps = 32;
constexpr size_t mailbox_bytes = 4096;
constexpr unsigned slot_words = 64 / sizeof(Word);
constexpr unsigned poll_limit = 262144;
using InboxView = std::array<Word*, TP_MAX_RANKS>;
constexpr auto backend = sycl::backend::ext_oneapi_level_zero;

void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

void ze_check(ze_result_t status, const char* operation) {
    if (status != ZE_RESULT_SUCCESS)
        throw std::runtime_error(std::string(operation) + " returned " + std::to_string(status));
}

// Each allocation is its own BO. All export handles stay alive until every
// import has been closed. This executable never reopens any mapping after cleanup.
struct Inboxes {
    std::vector<DeviceContext>& devs;
    std::array<InboxView, TP_MAX_RANKS> view{};
    std::array<ze_ipc_mem_handle_t, TP_MAX_RANKS> handles{};
    std::array<bool, TP_MAX_RANKS> exported{};

    void init(int tp) {
        for (int k = 0; k < tp; ++k) {
            auto ctx = sycl::get_native<backend>(devs[k].ctx);
            auto dev = sycl::get_native<backend>(devs[k].dev);
            ze_device_mem_alloc_desc_t desc{};
            desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
            void* base = nullptr;
            ze_check(zeMemAllocDevice(ctx, &desc, mailbox_bytes, 4096, dev, &base), "allocate inbox");
            view[k][k] = static_cast<Word*>(base);
            ze_check(zeMemGetIpcHandle(ctx, base, &handles[k]), "export inbox");
            exported[k] = true;
            for (int r = 0; r < tp; ++r) {
                if (k == r) continue;
                auto reader = sycl::get_native<backend>(devs[r].dev);
                ze_device_p2p_properties_t caps{};
                caps.stype = ZE_STRUCTURE_TYPE_DEVICE_P2P_PROPERTIES;
                ze_check(zeDeviceGetP2PProperties(reader, dev, &caps), "query peer properties");
                check(caps.flags & ZE_DEVICE_P2P_PROPERTY_FLAG_ACCESS, "peer access unavailable");
                std::cout << "peer=" << r << "->" << k << " atomics="
                          << bool(caps.flags & ZE_DEVICE_P2P_PROPERTY_FLAG_ATOMICS) << '\n';
                void* mapped = nullptr;
                ze_check(zeMemOpenIpcHandle(sycl::get_native<backend>(devs[r].ctx), reader,
                                            handles[k], 0, &mapped), "import inbox");
                view[r][k] = static_cast<Word*>(mapped);
            }
        }
    }

    ~Inboxes() {
        for (auto& d : devs) { try { d.q.wait(); } catch (...) {} }
        for (size_t r = 0; r < devs.size(); ++r) {
            auto ctx = sycl::get_native<backend>(devs[r].ctx);
            for (size_t k = 0; k < devs.size(); ++k)
                if (k != r && view[r][k]) zeMemCloseIpcHandle(ctx, view[r][k]);
        }
        for (size_t r = 0; r < devs.size(); ++r) {
            auto ctx = sycl::get_native<backend>(devs[r].ctx);
            if (exported[r]) zeMemPutIpcHandle(ctx, handles[r]);
            if (view[r][r]) zeMemFree(ctx, view[r][r]);
        }
    }
};

// Hash the full producer identity, then use exactly representable signed FP32
// values with varying exponents. Verify the explicit FP32 tree on the CPU.
float value(Word seq, int r, size_t i) {
    Word x = (seq * 4u + r) * elements + i;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return sycl::bit_cast<float>((x & 0x807fffffu) | ((121u + ((x >> 24) & 15u)) << 23));
}

// Alternate wire protocol from engine/tools/bench/xchg_direct_bench.cpp.
// Peer atomics are unavailable. Publish once with a plain aligned posted store
// between release fences. Only the receiving device issues atomic loads.
void enqueue_sycl_barrier(sycl::queue& q, InboxView boxes, int r, int tp, Word seq, Word* timeout) {
    q.single_task([=]() {
        constexpr auto system = sycl::memory_scope::system;
        using Local = sycl::atomic_ref<Word, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                       sycl::access::address_space::global_space>;
        using Incoming = sycl::atomic_ref<Word, sycl::memory_order::relaxed, system,
                                          sycl::access::address_space::global_space>;
        if (Local(*timeout).load()) return;
        sycl::atomic_fence(sycl::memory_order::release, system);
        for (int k = 0; k < tp; ++k)
            *static_cast<volatile Word*>(boxes[k] + r * slot_words) = seq;
        sycl::atomic_fence(sycl::memory_order::release, system);
        unsigned polls = 0;
        for (int k = 0; k < tp; ++k) {
            Incoming slot(boxes[r][k * slot_words]);
            while (slot.load() < seq) {
                if (++polls == poll_limit) {
                    Local(*timeout).store(seq);
                    return;
                }
            }
        }
        sycl::atomic_fence(sycl::memory_order::acquire, system);
    });
}

void enqueue_esimd_barrier(sycl::queue& q, InboxView boxes, int r, int tp, Word seq, Word* timeout) {
    q.single_task([=]() SYCL_ESIMD_KERNEL {
        using namespace es;
        const properties uncached{cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::uncached>};
        const simd<Word, 1> offset(0);
        const simd_mask<1> one(1);
        if (gather<Word, 1>(timeout, offset, one, uncached)[0]) return;
        // The producer kernel is complete on this in-order CCS queue. Clean
        // before publishing. Each naturally aligned dword has one writer.
        fence<memory_kind::global, fence_flush_op::clean, fence_scope::system>();
        for (int k = 0; k < tp; ++k)
            scatter<Word, 1>(boxes[k] + r * slot_words, offset, simd<Word, 1>(seq), one, uncached);
        fence<memory_kind::global, fence_flush_op::none, fence_scope::system>();
        const simd<Word, 4> offsets(0, slot_words * sizeof(Word));
        const simd_mask<4> active = offsets < static_cast<Word>(tp * slot_words * sizeof(Word));
        for (unsigned poll = 0; poll < poll_limit; ++poll) {
            const auto seen = gather<Word, 4>(boxes[r], offsets, active, uncached);
            if (((seen >= seq) | !active).all()) {
                fence<memory_kind::global, fence_flush_op::invalidate, fence_scope::system_acquire>();
                return;
            }
            fence<memory_kind::global, fence_flush_op::none, fence_scope::gpu>();
        }
        // Sticky first timeout. Only this rank's in-order kernels access the
        // local word until the host drains. No peer atomic instruction is used.
        atomic_update<atomic_op::xchg>(timeout, offset, simd<Word, 1>(seq), one);
    });
}

struct Trial {
    std::vector<DeviceContext> devs;
    TPAllReduce ar;
    Inboxes inbox{devs};
    std::array<Word*, TP_MAX_RANKS> timeout{};
    std::array<float*, TP_MAX_RANKS> output{};
    std::array<float*, TP_MAX_RANKS> payload{};
    int tp;
    bool use_esimd;
    Trial(int ranks, bool esimd) : tp(ranks), use_esimd(esimd) {}

    void enqueue_barrier(int r, Word seq) {
        if (use_esimd) enqueue_esimd_barrier(devs[r].q, inbox.view[r], r, tp, seq, timeout[r]);
        else enqueue_sycl_barrier(devs[r].q, inbox.view[r], r, tp, seq, timeout[r]);
    }

    void init(bool integrated) {
        const std::array<std::string, 4> bdfs{"0000:03:00.0", "0000:23:00.0", "0000:43:00.0", "0000:83:00.0"};
        auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
        check(static_cast<int>(devices.size()) == tp, "unexpected device count");
        for (int r = 0; r < tp; ++r) {
            auto& d = devices[r];
            if (!use_esimd) {
                const auto mem = d.get_info<sycl::info::device::atomic_memory_scope_capabilities>();
                const auto fences = d.get_info<sycl::info::device::atomic_fence_scope_capabilities>();
                check(std::find(mem.begin(), mem.end(), sycl::memory_scope::system) != mem.end() &&
                      std::find(fences.begin(), fences.end(), sycl::memory_scope::system) != fences.end(),
                      "system-scope atomics/fences unavailable on selected device");
            }
            auto pci = d.get_info<sycl::ext::intel::info::device::pci_address>();
            check(d.get_backend() == backend && pci == bdfs[r] &&
                  d.get_info<sycl::info::device::name>().find("B70") != std::string::npos,
                  "unexpected GPU for rank " + std::to_string(r) + " at " + pci);
            std::cout << "rank=" << r << " pci=" << pci
                      << " driver=" << d.get_info<sycl::info::device::driver_version>() << '\n';
        }
        for (int r = 0; r < tp; ++r) {
            auto& d = devs.emplace_back(devices[r], r);
            check(d.q.is_in_order(), "in-order queue required");
            payload[r] = d.alloc_dev<float>(2 * elements);
            output[r] = d.alloc_dev<float>((integrated ? integrated_steps : steps) * elements);
            if (!integrated) timeout[r] = d.alloc_dev<Word>(1);
        }
        ar.init(tp, elements);
        init_collective();
        if (integrated) ar.init_l0(devs);
        else inbox.init(tp);
    }

    void init_collective() {
        std::string why;
        if (!ar.init_p2p(devs, payload, elements, &why)) throw std::runtime_error(why);
    }

    void clear() {
        for (int r = 0; r < tp; ++r) {
            devs[r].q.memset(inbox.view[r][r], 0, mailbox_bytes);
            devs[r].q.memset(timeout[r], 0, sizeof(Word));
        }
        for (auto& d : devs) d.q.wait_and_throw();
    }

    Word timeout_seq(int r) {
        Word failed = 0;
        devs[r].q.memcpy(&failed, timeout[r], sizeof(failed)).wait_and_throw();
        return failed;
    }

    double batch(bool gpu, int n, bool history) {
        clear();
        std::barrier host(tp);
        auto start = std::chrono::steady_clock::now();
        ar.run_parallel([&](int r) {
            auto& q = devs[r].q;
            try {
                for (Word seq = 1; seq <= static_cast<Word>(n); ++seq) {
                    const int ph = seq & 1u;
                    auto own = ar.p2p_own[r][ph];
                    q.parallel_for(sycl::range<1>(elements), [=](sycl::id<1> i) {
                        own[i[0]] = value(seq, r, i[0]);
                    });
                    if (gpu) {
                        enqueue_barrier(r, seq);
                    } else {
                        q.wait_and_throw();
                        host.arrive_and_wait();
                    }
                    const float* src[TP_MAX_RANKS]{};
                    for (int k = 0; k < tp; ++k) src[k] = ar.p2p_src[r][k][ph];
                    float* dst = output[r] + (history ? seq - 1 : 0) * elements;
                    launch_tp_p2p_reduce_f32(q, tp, src, dst, elements);
                }
                q.wait_and_throw();
            } catch (...) {
                if (!gpu) host.arrive_and_drop();
                throw;
            }
        });
        auto end = std::chrono::steady_clock::now();
        for (int r = 0; r < tp; ++r) {
            auto failed = timeout_seq(r);
            check(!failed, "barrier timeout rank=" + std::to_string(r) + " seq=" + std::to_string(failed));
        }
        return std::chrono::duration<double, std::micro>(end - start).count() / n;
    }

    void verify(int n) {
        // Keep all outputs so the validator cannot perturb GPU scheduling or
        // displace peer cache lines between same-phase reads.
        std::vector<float> got(n * elements);
        uint64_t errors = 0;
        for (int r = 0; r < tp; ++r) {
            devs[r].q.memcpy(got.data(), output[r], got.size() * sizeof(float)).wait_and_throw();
            for (int s = 1; s <= n; ++s) {
                for (size_t i = 0; i < elements; ++i) {
                    float want = value(s, 0, i) + value(s, 1, i);
                    if (tp == 4) want += value(s, 2, i) + value(s, 3, i);
                    float actual = got[(s - 1) * elements + i];
                    if (std::bit_cast<Word>(want) != std::bit_cast<Word>(actual)) {
                        if (!errors) std::cout << "first_mismatch rank=" << r << " seq=" << s << " i=" << i
                                              << " expected=" << want << " actual=" << actual << '\n';
                        ++errors;
                    }
                }
            }
        }
        std::cout << "steps=" << n << " checks=" << tp * n * elements << " bit_mismatches=" << errors << '\n';
        check(!errors, "0-ULP gate failed");
    }

    void run_integrated(unsigned cycle) {
        check(b70_prof_enabled(), "integrated mode requires B70_PROF=1");
        const char* mode = std::getenv("B70_TP_P2P_GPU_BARRIER");
        const bool gpu = !ar.diag_on && (!mode || std::string(mode) != "0");
        sycl::event mark, reduce;
        // Like Qwen4's Layer 0 PLE gather: CPU workers fill disjoint slices,
        // then each queue uploads the whole pageable buffer.
        constexpr size_t slice_words = 256;
        const size_t gather_words = tp * slice_words;
        PageAlignedBuffer<Word> gather;
        gather.resize(gather_words);
        std::fill_n(gather.data(), gather_words, 0u);
        std::array<Word*, TP_MAX_RANKS> uploaded{};
        for (int r = 0; r < tp; ++r) uploaded[r] = devs[r].alloc_dev<Word>(gather_words);
        ar.run_parallel([&](int r) {
            auto& q = devs[r].q;
            for (Word seq = 1; seq <= integrated_steps; ++seq) {
                const Word ph = (seq - 1u) & 1u;
                float* own = ar.p2p_own[r][ph];
                q.parallel_for(sycl::range<1>(elements), [=](sycl::id<1> i) {
                    own[i[0]] = value(seq, r, i[0]);
                });
                auto gather_slice = [&] {
                    if (seq != integrated_steps) return;
                    if (r == 0) std::this_thread::sleep_for(std::chrono::milliseconds(30));
                    std::fill_n(gather.data() + r * slice_words, slice_words, cycle * 16u + r);
                };
                float* dst = ar.allreduce_p2p_rank_custom(r, q, ph, elements, gather_slice,
                    [&](const float* const* srcs, float* out) {
                        return launch_tp_p2p_reduce_f32(q, tp, srcs, out, elements);
                    }, r == 0 ? &mark : nullptr, r == 0 ? &reduce : nullptr);
                if (seq == integrated_steps) q.memcpy(uploaded[r], gather.data(), gather_words * sizeof(Word));
                check(dst == ar.p2p_own[r][ph ^ 1u], "unexpected result buffer");
                q.memcpy(output[r] + (seq - 1u) * elements, dst, elements * sizeof(float));
            }
            q.wait_and_throw();
        });
        const auto start = mark.get_profiling_info<sycl::info::event_profiling::command_start>();
        const auto end = reduce.get_profiling_info<sycl::info::event_profiling::command_end>();
        check(start > 0 && end >= start, "invalid rank 0 profiling events");
        for (int r = 0; r < tp; ++r) {
            check(ar.p2p_gpu_seq[r] == (gpu ? integrated_steps : 0u), "unexpected barrier selection");
            if (auto* own = ar.p2p_inbox[r][r]) {
                Word failed = 0;
                devs[r].q.memcpy(&failed, own + TP_MAX_RANKS * slot_words, sizeof(failed)).wait_and_throw();
                check(!failed, "production barrier timeout rank=" + std::to_string(r) + " seq=" + std::to_string(failed));
            }
            std::vector<Word> got(gather_words);
            devs[r].q.memcpy(got.data(), uploaded[r], gather_words * sizeof(Word)).wait_and_throw();
            for (size_t i = 0; i < got.size(); ++i)
                check(got[i] == cycle * 16u + i / slice_words, "incomplete pageable H2D gather on rank " + std::to_string(r));
        }
        verify(integrated_steps);
        std::cout << "integrated=" << (gpu ? "gpu-barrier" : "host-barrier") << " cycle=" << cycle
                  << " rank0_profiling=PASS pageable_gather=PASS\n";
    }

    void run() {
        clear();
        // Exercise each JIT image before introducing a real peer dependency.
        for (int r = 0; r < tp; ++r)
            enqueue_barrier(r, 0);
        for (auto& d : devs) d.q.wait_and_throw();
        batch(false, 4, true);
        verify(4);
        batch(true, 4, true);
        verify(4);
        batch(true, steps, true);
        verify(steps);
        std::array<double, 4> host{}, gpu{};
        size_t h = 0, g = 0;
        for (bool use_gpu : {false, true, true, false, true, false, false, true}) {
            double us = batch(use_gpu, 80, false);
            if (use_gpu) gpu[g++] = us;
            else host[h++] = us;
            std::cout << "mode=" << (use_gpu ? "gpu" : "host") << " us_per_allreduce=" << us << '\n';
        }
        std::sort(host.begin(), host.end());
        std::sort(gpu.begin(), gpu.end());
        const double host_med = (host[1] + host[2]) / 2, gpu_med = (gpu[1] + gpu[2]) / 2;
        std::cout << "tp=" << tp << " median_host_us=" << host_med << " median_gpu_us=" << gpu_med
                  << " speedup=" << host_med/gpu_med << " speed_gate=" << (host_med >= 1.8*gpu_med) << '\n';
        clear();
        // Withhold rank 1. The first wait must terminate; the following one
        // must observe the sticky error. No payload work follows this injection.
        for (Word seq : {1u, 2u}) enqueue_barrier(0, seq);
        devs[0].q.wait_and_throw();
        check(timeout_seq(0) == 1, "missing-rank timeout did not latch sequence 1");
        std::cout << "injected_missing_peer_timeout=PASS\n";
    }
};
} // namespace

int main(int argc, char** argv) try {
    std::cout << std::unitbuf << std::fixed << std::setprecision(6);
    const char* mask = std::getenv("ZE_AFFINITY_MASK");
    const char* cache = std::getenv("SYCL_CACHE_PERSISTENT");
    check(mask && (std::string(mask) == "0,1" || std::string(mask) == "0,1,2,3"), "set an approved ZE_AFFINITY_MASK");
    check(cache && std::string(cache) == "0", "set SYCL_CACHE_PERSISTENT=0");
    const std::string mode = argc == 2 ? argv[1] : "esimd";
    const bool integrated = mode == "integrated";
    check(argc <= 2 && (mode == "esimd" || mode == "sycl" || integrated), "expected esimd, sycl or integrated");
    std::cout << "mailbox=" << mode << '\n';
    Trial trial(std::string(mask) == "0,1" ? 2 : 4, mode == "esimd");
    trial.init(integrated);
    if (integrated) {
        trial.run_integrated(1);
        trial.ar.release_p2p();
        trial.init_collective();
        trial.run_integrated(2);
    } else trial.run();
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
