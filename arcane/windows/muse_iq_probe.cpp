// Raw Muse I-quant projection qualification on Windows Xe-LPG.
// Check real GGUF rows, an incomplete subgroup batch and either side of the M=8 tile.
#if !defined(_WIN32) || !defined(B70_XE_LPG)
#error "Windows Xe-LPG probe only"
#endif
#include "device.hpp"
#include "gguf.hpp"
#include "iquant_lut_cache.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <vector>

using namespace b70;
namespace iq = b70::iquant_detail;

namespace {
template<class T> struct Buffer {
    sycl::queue& q;
    T* p;
    Buffer(sycl::queue& queue, size_t size) : q(queue), p(sycl::malloc_device<T>(size,q)) {
        if (!p) throw std::bad_alloc();
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { q.wait(); sycl::free(p,q); }
};

// Follow the SIMD16 accumulation order and use the loader's CPU dequantizer for the values.
template<uint32_t Type>
float reference(const uint8_t* row, const float* weights, const float* x, int k) {
    float acc[16]{};
    const auto* lut = &iq::host_lut();
    for (int lane=0; lane<16; ++lane) {
        for (int b=0; b<k/256; ++b) {
            iq::visit_block<Type>(row + b*iq::block_bytes(Type), lut, b*256, lane, [&](int i, float v) {
                if (weights[i] != v || !std::isfinite(v)) throw std::runtime_error("CPU unpack mismatch");
                acc[lane] = std::fma(weights[i], x[i], acc[lane]);
            });
        }
    }
    for (int stride=8; stride; stride/=2)
        for (int i=0; i<stride; ++i) acc[i] += acc[i+stride];
    return acc[0];
}

template<uint32_t Type>
void check(sycl::queue& q, const TensorInfo& t) {
    constexpr int n=19, guard=32;
    const int k = int(t.ne[0]);
    if (t.type != Type || !t.host_ptr || k<=0 || k>19968 || k%256 || t.ne[1]<n ||
        t.ne[2]!=1 || t.ne[3]!=1) throw std::invalid_argument("unexpected tensor shape");
    const size_t stride = size_t(k/256)*iq::block_bytes(Type);
    if (t.nbytes/stride < n) throw std::invalid_argument("short tensor");
    auto* raw = reinterpret_cast<const uint8_t*>(t.host_ptr);
    std::vector<float> x(k*9), unpack(n*k);
    std::mt19937 rng(265);
    for (float& v:x) v = float(int(rng()%65535)-32767)/16384.f;
    for (int i=0; i<n; ++i) dequant_row(Type,raw+i*stride,unpack.data()+i*k,k);
    Buffer<uint8_t> w(q,n*stride);
    Buffer<float> input(q,x.size()), output(q,n*9+2*guard);
    q.memcpy(w.p,raw,n*stride);
    q.memcpy(input.p,x.data(),x.size()*sizeof(float)).wait_and_throw();
    const auto* lut = iq::device_lut(q);
    if (!lut) throw std::runtime_error("no device LUT");
    for (int m:{1,8,9}) {
        std::vector<float> y(n*9+2*guard,-99999.f);
        q.memcpy(output.p,y.data(),y.size()*sizeof(float));
        if (!try_launch_iquant_gemm(q,lut,Type,w.p,input.p,output.p+guard,n,k,m))
            throw std::runtime_error("launch refused");
        q.memcpy(y.data(),output.p,y.size()*sizeof(float)).wait_and_throw();
        for (int i=0; i<int(y.size()); ++i) {
            const int pos=i-guard;
            float want=-99999.f;
            if (pos>=0 && pos<n*m)
                want=reference<Type>(raw+(pos%n)*stride,unpack.data()+(pos%n)*k,x.data()+(pos/n)*k,k);
            if (std::bit_cast<uint32_t>(y[i])!=std::bit_cast<uint32_t>(want)) {
                std::fprintf(stderr,"%s m=%d pos=%d got=%a expected=%a\n",t.name.c_str(),m,pos,y[i],want);
                throw std::runtime_error("projection or guard mismatch");
            }
        }
    }
    std::printf("PASS %s %s K=%d N=%d M=1,8,9\n",t.name.c_str(),ggml_type_name(Type),k,n);
}
} // namespace

int main(int argc,char** argv) try {
    if (argc!=2) throw std::invalid_argument("expected one Muse GGUF");
    GGUFFile file(argv[1]);
    if (file.cfg.arch!="muse-glimmer") throw std::invalid_argument("expected Muse Glimmer");
    sycl::queue q(sycl::gpu_selector_v,[](sycl::exception_list errors) {
        for (const auto& e:errors) std::rethrow_exception(e);
    },sycl::property::queue::in_order{});
    std::map<std::pair<uint32_t,uint64_t>,const TensorInfo*> shapes;
    for (const auto& [name,t]:file.tensors) {
        auto& ptr=shapes[{t.type,t.ne[0]}];
        if (!ptr || name<ptr->name) ptr=&t;
    }
    int mask=0;
    for (const auto& [key,t]:shapes) {
        switch (key.first) {
            case GGML_IQ3_XXS: check<GGML_IQ3_XXS>(q,*t); mask|=1; break;
            case GGML_IQ3_S: check<GGML_IQ3_S>(q,*t); mask|=2; break;
            case GGML_IQ2_S: check<GGML_IQ2_S>(q,*t); mask|=4; break;
        }
    }
    if (mask!=7) throw std::runtime_error("need a mixed UD-IQ3_XXS checkpoint");
} catch (const std::exception& e) {
    std::fprintf(stderr,"ERROR %s\n",e.what());
    return 1;
}
