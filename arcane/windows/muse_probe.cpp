// Standalone probe for #709. Built outside the engine by build_muse_probe.ps1.
#include "device.hpp"
#include "gguf.hpp"
#include "xe_lpg_muse_tiles.hpp"
#include "xe2_gemv.hpp"
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace b70;

namespace {
template<class T> struct Buffer {
    sycl::queue& q;
    T* data;
    Buffer(sycl::queue& queue, size_t count) : q(queue), data(sycl::malloc_device<T>(count, q)) {
        if (!data) throw std::bad_alloc();
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { sycl::free(data, q); }
};

void measure(sycl::queue& q, const TensorInfo& t, unsigned seed) {
    const int k = int(t.ne[0]), n = int(t.ne[1]);
    if (t.n_dims != 2 || !t.host_ptr || t.type != GGML_Q4_K || n <= 0 || n > 19968 ||
        n % 2 || k <= 0 || k > 19968 || k % 256 || t.nbytes != size_t(n) * (k/256) * 144)
        throw std::invalid_argument("expected aligned, uniform Q4_K");
    constexpr int guard = 32;
    std::vector<float> input(size_t(k) * 256);
    std::mt19937 rng(265u + unsigned(n+k));
    for (float& f : input) f = float(int(rng()%65535u)-32767)/16384.f;
    Buffer<uint8_t> storage(q,t.nbytes);
    Buffer<uint32_t> flag(q,1);
    Buffer<float> x(q,input.size()), out(q,size_t(n)*256+guard*2);
    const DevWeight w{.ptr=storage.data, .type=t.type, .N=n, .K=k, .nbytes=t.nbytes};
    q.memcpy(storage.data,t.host_ptr,t.nbytes);
    q.memcpy(x.data,input.data(),input.size()*sizeof(float));
    q.memset(flag.data,0,4);
    uint32_t bad=0;
    q4k_uniform::check(q,w,flag.data);
    q.memcpy(&bad,flag.data,4).wait_and_throw();
    if (bad) throw std::runtime_error("nonuniform weights");
    ProfAccum prof("r2",true);
    ScopedProfSink sink(&prof,"projection");
    for (int m : {16,17,31,32,155,256}) {
        const size_t size=size_t(m)*n+guard*2;
        std::vector<uint32_t> bits(size), reference;
        auto issue = [&](bool r2) {
            auto* y=out.data+guard;
            if (!r2) return launch_gemm(q,w.type,w.ptr,x.data,y,n,k,m);
            if (!xe_lpg_muse::try_prefill<2>(q,w,x.data,y,m,true,::b70::prof_emit))
                throw std::runtime_error("R2 rejected");
        };
        // First use includes any JIT on the wall clock. Swap first arm by process.
        // Then take 12 ABBA or BAAB blocks. Batch only the short K/V launches.
        for (int step=-2;step<48;step++) {
            const bool r2 = step<0 ? ((step+2) ^ (seed&1)) :
                ((step%4==1 || step%4==2) ^ ((seed+step/4)&1));
            const int calls=(step>=0 && n==256) ? 4 : 1;
            prof.pending.clear();
            q.memset(out.data,0xff,size*sizeof(float)).wait_and_throw();
            auto start=std::chrono::steady_clock::now();
            for (int i=0;i<calls;++i) issue(r2);
            q.wait_and_throw();
            double wall=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
            if (prof.pending.size()<size_t(calls)) throw std::runtime_error("missing timer events");
            using namespace sycl::info::event_profiling;
            auto first=prof.pending.front().ev.get_profiling_info<command_start>();
            auto last=prof.pending.back().ev.get_profiling_info<command_end>();
            // Discard the entire matched block in analysis if the hardware timer
            // wraps. Always check the result bits, including for untimed launches.
            double device=last>first ? double(last-first)/1000/calls : -1.0;
            if (device<=0 || device>wall*1.05/calls) {
                std::fprintf(stderr, "invalid time: %s m=%d step=%d start=%llu end=%llu wall_us=%.4f\n",
                             t.name.c_str(),m,step,(unsigned long long)first,(unsigned long long)last,wall);
                device=-1;
            }
            q.memcpy(bits.data(),out.data,size*sizeof(float)).wait_and_throw();
            if (reference.empty()) {
                for (size_t j=0;j<size;++j) {
                    if (j<guard || j>=size-guard ? bits[j]!=~0u : !std::isfinite(std::bit_cast<float>(bits[j])))
                        throw std::runtime_error("bad first result or guard");
                }
                reference=bits;
            } else if (reference!=bits) throw std::runtime_error("raw output/guard mismatch");
            std::printf("%s,%d,%d,%d,%d,%s,%d,%.4f,%.4f\n",t.name.c_str(),n,k,m,step,
                        r2?"R2":"base",calls,device,wall/calls);
        }
        std::fflush(stdout);
    }
}
}

int main(int argc,char** argv) try {
    if (argc!=3) throw std::invalid_argument("expected model and process index");
    GGUFFile file(argv[1]);
    if (file.cfg.arch!="muse-glimmer") throw std::invalid_argument("expected Muse Glimmer");
    sycl::queue q(sycl::gpu_selector_v,[](sycl::exception_list errors) {
        for (const auto& e:errors) std::rethrow_exception(e);
    },{sycl::property::queue::in_order{},sycl::property::queue::enable_profiling{}});
    const auto dev=q.get_device();
    std::fprintf(stderr,"%s CU=%u\n",dev.get_info<sycl::info::device::name>().c_str(),
                 dev.get_info<sycl::info::device::max_compute_units>());
    std::puts("tensor,N,K,M,step,arm,calls,device_us,wall_us");
    for (const char* t : {"blk.0.attn_k.weight","blk.0.attn_v.weight","blk.0.attn_q.weight",
                          "blk.0.attn_output.weight","blk.0.ffn_gate.weight","blk.0.ffn_down.weight"})
        measure(q,file.require(t),unsigned(std::stoul(argv[2])));
    std::fprintf(stderr,"PASS raw words and guards for every sample\n");
} catch (const std::exception& e) {
    std::fprintf(stderr,"ERROR %s\n",e.what());
    return 1;
}
