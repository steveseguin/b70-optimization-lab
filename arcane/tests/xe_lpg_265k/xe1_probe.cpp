// Standalone Windows Xe-LPG roofline probe. No production engine dependencies.
// Build with icx /EHsc -fsycl -O2 -fsycl-targets=spir64 -o xe1_probe.exe xe1_probe.cpp
#include <sycl/sycl.hpp>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <vector>

using Clock = std::chrono::steady_clock;
constexpr size_t threads = 65536;

template<typename Launch>
void sample(const char *label, double work, Launch launch) {
    for (int i=0; i<3; ++i) launch().wait_and_throw();
    std::cout << label;
    for (int n=0; n<11; ++n) {
        const auto start = Clock::now();
        launch().wait_and_throw();
        double s = std::chrono::duration<double>(Clock::now()-start).count();
        std::cout << ' ' << work/s;
    }
    std::cout << std::endl;
}

template<class T>
void compute(sycl::queue& q, float *src, float *out, const char *name) {
    constexpr size_t steps=1024;
    sample(name, 2.0*threads*8*steps/1e12, [&]{
        return q.parallel_for(sycl::range<1>(threads), [=](sycl::id<1> tid) {
            const size_t i = tid[0];
            T x[8];
            #pragma unroll
            for(int k=0;k<8;++k) x[k]=T(src[i+threads*k]);
            T multiplier=T(src[i]);
            for (int j=0;j<steps;++j) {
                #pragma unroll
                for(int k=0;k<8;++k) x[k]=sycl::fma(x[k],multiplier,T(0.25f));
            }
            float s=0;
            #pragma unroll
            for(int k=0;k<8;++k) s+=float(x[k]);
            out[i]=s;
        });
    });
    std::vector<float> check(threads);
    q.memcpy(check.data(),out,threads*4).wait_and_throw();
    for(auto v:check) if(v!=2056.f) throw std::runtime_error("compute mismatch");
}

int main() {
    sycl::queue q(sycl::gpu_selector_v);
    const auto dev = q.get_device();
    const auto name = dev.get_info<sycl::info::device::name>();
    const auto cus=dev.get_info<sycl::info::device::max_compute_units>();
    std::cout << "GPU " << name << " driver " << dev.get_info<sycl::info::device::driver_version>()
              << " CU " << cus << " global_bytes " << dev.get_info<sycl::info::device::global_mem_size>() << std::endl;
    if(name!="Intel(R) Graphics" || cus!=64) throw std::runtime_error("unexpected device");
    constexpr size_t elements = 128ULL*1024*1024;
    float *src=sycl::malloc_device<float>(elements,q);
    float *out=sycl::malloc_device<float>(threads,q);
    if(!src || !out) throw std::bad_alloc();
    q.fill(src,1.f,elements).wait_and_throw();
    for(size_t count:{elements/4,elements}) {
        sample(count==elements?"read512GBps":"read128GBps", count*4/1e9, [&]{
            return q.parallel_for(sycl::range<1>(threads), [=](sycl::id<1> tid) {
                const size_t i=tid[0];
                float a=0,b=0,c=0,d=0;
                for(size_t j=i;j<count;j+=threads*4) {
                    a+=src[j]; b+=src[j+threads]; c+=src[j+threads*2]; d+=src[j+threads*3];
                }
                out[i]=(a+b)+(c+d);
            });
        });
        std::vector<float> check(threads);
        q.memcpy(check.data(),out,threads*4).wait_and_throw();
        for(auto v:check) if(v!=float(count/threads)) throw std::runtime_error("read mismatch");
    }
    compute<float>(q,src,out,"fp32TF");
    compute<sycl::half>(q,src,out,"fp16TF");
    sycl::free(src,q);
    sycl::free(out,q);
}
