// Wave-24K Muse ViT. CPU math gate and standalone B70 AOT / Card-5 checks.
#include "muse_glimmer_vision.hpp"
#include <bit>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string_view>

using namespace b70;
using namespace b70::muse::vision;
namespace vd = b70::muse::vision::detail;

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

uint32_t ulp(float a, float b) {
    if (a == b) return 0;
    require(std::isfinite(a) && std::isfinite(b) && std::signbit(a) == std::signbit(b), "invalid ULP inputs");
    auto x = std::bit_cast<uint32_t>(a), y = std::bit_cast<uint32_t>(b);
    return std::max(x,y) - std::min(x,y);
}

#ifndef B70_XE_LPG
void check_erf() {
    uint32_t worst = 0;
    float error = 0, gelu_error = 0, at = 0;
    auto sample = [&](float x) {
        const float ref = float(std::erf(double(x))), got = vd::vision_erf(x);
        const auto distance = ulp(got, ref);
        if (distance > worst) { worst = distance; at = x; }
        error = std::max(error, std::abs(got - ref));
        const float ref_gelu = 0.5f * x * (1.f + std::erf(x * 0.7071067811865475f));
        const float g = vd::vision_gelu(x);
        require(std::isfinite(g), "nonfinite GELU");
        gelu_error = std::max(gelu_error, std::abs(g - ref_gelu));
        if (std::abs(x) >= 4) require(got == std::copysign(1.f, x), "erf saturation");
    };
    for (int i = -5000000; i <= 5000000; ++i) sample(i / 500000.f);
    for (float x : {-4.f, -1.25f, 0.f, 1.25f, 4.f}) {
        sample(std::nextafter(x, -INFINITY));
        sample(std::nextafter(x, INFINITY));
    }
    std::cout << "ERF max_ulp=" << worst << " at=" << at << " max_abs=" << error
              << " gelu_max_abs=" << gelu_error << '\n';
    require(worst <= 2 && error <= 1.2e-7f && gelu_error <= 5.e-7f, "erf/GELU accuracy");
}
#endif

std::vector<float> norm_reference(const std::vector<float>& x, const std::vector<float>& w,
                                  const std::vector<float>& b) {
    const int width = int(w.size());
    std::vector<float> y(width);
    const double mean = std::accumulate(x.begin(), x.end(), 0.0) / width;
    double var = 0;
    for (float v : x) var += (v - mean) * (v - mean);
    const double inv = 1 / std::sqrt(var / width + 1.e-5);
    for (int i=0; i<width; ++i) y[i] = float((x[i]-mean)*inv*w[i]+b[i]);
    return y;
}

void check_norm(int width
#ifndef B70_SHARED_HOST_ONLY
                , sycl::queue* queue = nullptr
#endif
);

void check_geometry() {
    require(!vd::use_two_rblocks(16,16384) && !vd::use_two_rblocks(1040,496) &&
            vd::use_two_rblocks(1040,497), "1024 work-item dispatch threshold");
    require(!vd::use_two_rblocks(1536,256) && !vd::use_two_rblocks(1536,64) &&
            vd::use_two_rblocks(8960,256) && vd::use_two_rblocks(1536,1024), "ViT dispatch");
    for (int rows : {16,32,48,80,112,128,144,1536,6656,8960}) {
        for (int n : {1,7,8,9,15,16,17,31,32,33,65}) {
            for (int rb : {1,2}) for (int mt : {1,2}) {
                const int gx = vd::tile_grid(rows, 16*rb, 4), gy = vd::tile_grid(n, 8*mt, mt);
                require(gx%4 == 0 && gy%mt == 0, "work-group rounding");
                std::vector<int> hits(rows/16*n);
                for (int i=0; i<gx; ++i) for (int j=0; j<gy; ++j)
                    for (int r=i*rb; r<(i+1)*rb && r<rows/16; ++r)
                        for (int m=j*8*mt; m<(j+1)*8*mt && m<n; ++m)
                            ++hits[m*(rows/16)+r];
                require(std::all_of(hits.begin(), hits.end(), [](int h){return h==1;}), "GEMM coverage");
            }
        }
    }
    for (int p=0; p<48; ++p) {
        const int pair = p%24;
        const float ref = std::pow(10000.f, -2.f*pair/48.f);
        require(ulp(vd::inv_freq[pair], ref) <= 1, "RoPE frequency");
        const int pos = p>=24 ? 63 : 17;
        require(std::abs(std::sin(pos*ref) - std::sin(pos*vd::inv_freq[pair])) < 5e-6f, "RoPE rotation");
    }
    alignas(16) float buf[4]{};
    for (int width : {1,63,64,65,128,1536,1600}) {
        require(vd::vector_norm(width,buf,buf,buf,buf) == (width%64==0), "LayerNorm width");
        require(!vd::vector_norm(width,buf,buf+1,buf,buf), "LayerNorm alignment");
        check_norm(width);
        if (width%64) continue;
        std::vector<int> hits(width);
        for (int lane=0; lane<16; ++lane)
            for (int i=lane; i<width/4; i+=16)
                for (int c=0; c<4; ++c) ++hits[4*i+c];
        require(std::all_of(hits.begin(), hits.end(), [](int h){return h==1;}), "LayerNorm coverage");
    }
}

std::vector<uint8_t> quant_weights(uint32_t type, int rows, int cols) {
    const bool q4=type==GGML_Q4_1;
    const int bytes=q4 ? 20 : 34, blocks=rows*(cols/32);
    std::vector<uint8_t> w(blocks*bytes);
    for (int i=0; i<blocks; ++i) {
        auto* p=w.data()+i*bytes;
        const uint16_t d=(q4 ? 0x2600 : 0x1980)+(i%113), m=0xb200+(i%97);
        std::memcpy(p,&d,2);
        if (q4) std::memcpy(p+2,&m,2);
        for (int j=q4 ? 4 : 2; j<bytes; ++j) p[j]=uint8_t(37*i+71*j);
    }
    return w;
}

void check_pack() {
    std::vector<uint8_t> packed;
    for (auto type : {GGML_Q8_0, GGML_Q4_1}) {
        const bool q4=type==GGML_Q4_1;
        const int bytes=q4 ? 20 : 34;
        for (int rows : {16,48,80}) for (int cols : {32,96}) {
            const auto w=quant_weights(type,rows,cols);
            vd::pack_vnni_tile16(type,w.data(),rows,cols,packed);
            require(packed.size()==w.size(),"packed VRAM size");
            // Decode each lane directly from the byte offsets in the tile contract.
            for (int r=0; r<rows; ++r) for (int b=0; b<cols/32; ++b) {
                const int c=r%16;
                const auto* raw=w.data()+(r*(cols/32)+b)*bytes;
                const auto* tile=packed.data()+((r/16)*(cols/32)+b)*16*bytes;
                require(std::memcmp(raw,tile+2*c,2)==0,"packed scale");
                if (q4) require(std::memcmp(raw+2,tile+32+2*c,2)==0,"packed negative min");
                for (int k=0; k<32; ++k) {
                    if (q4) {
                        const int expected=(raw[4+k%16]>>(4*(k/16)))&15;
                        const uint8_t byte=tile[64+64*(k/8)+4*c+(k%8)/2];
                        require(((byte>>(4*(k%2)))&15)==expected,"Q4 nibble order");
                    } else {
                        require(tile[32+32*(k/2)+2*c+k%2]==raw[2+k],"Q8 signed pair order");
                    }
                }
            }
        }
    }
    auto reject=[&](uint32_t type, int rows, int cols) {
        const auto w=quant_weights(GGML_Q8_0,32,64);
        try { vd::pack_vnni_tile16(type,w.data(),rows,cols,packed); }
        catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("invalid pack accepted");
    };
    reject(GGML_Q4_1,17,32);
    reject(GGML_Q8_0,16,33);
    reject(GGML_BF16,16,32);
    std::cout << "W24K_PACK_HOST_PASS\n";
}

#ifndef B70_SHARED_HOST_ONLY
struct Buffer {
    sycl::queue& q;
    void* ptr;
    Buffer(sycl::queue& q, size_t bytes) : q(q), ptr(sycl::aligned_alloc_device(64, bytes, q)) {
        require(ptr, "USM allocation");
    }
    ~Buffer() { q.wait(); sycl::free(ptr, q); }
    template<class T=float> T* data() { return static_cast<T*>(ptr); }
    template<class T> void upload(const std::vector<T>& v) { q.memcpy(ptr,v.data(),v.size()*sizeof(T)); }
    std::vector<float> read(size_t count) {
        std::vector<float> v(count);
        q.memcpy(v.data(),ptr,count*sizeof(float)).wait_and_throw();
        return v;
    }
};

#endif

// Compare subgroup-style float reductions against a double reference. The
// optional device pass checks both the cached width and the fallback kernels.
void check_norm(int width
#ifndef B70_SHARED_HOST_ONLY
                , sycl::queue* queue
#endif
) {
    std::vector<float> x(width), w(width), b(width);
    for (int i=0; i<width; ++i) {
        x[i] = std::sin(i*0.07f);
        w[i] = 1.f + (i%5)*0.1f;
        b[i] = (i%7)*0.2f;
    }
    const auto ref = norm_reference(x,w,b);
    if (width%64 == 0) {
        auto sum = [&](float mean, bool square) {
            float total = 0;
            for (int lane=0; lane<16; ++lane) {
                float v[4]{};
                for (int i=lane*4; i<width; i+=64)
                    for (int j=0; j<4; ++j) {
                        float d=x[i+j]-mean;
                        v[j] += square ? d*d : d;
                    }
                total += (v[0]+v[1]) + (v[2]+v[3]);
            }
            return total;
        };
        float mean=sum(0,false)/width, inv=1/std::sqrt(sum(mean,true)/width + 1.e-5f);
        for (int i=0; i<width; ++i)
            require(std::abs((x[i]-mean)*inv*w[i]+b[i]-ref[i]) < 5.e-6f,"host LayerNorm");
    }
#ifndef B70_SHARED_HOST_ONLY
    if (queue) {
        Buffer dx(*queue,width*4), dw(*queue,width*4), db(*queue,width*4);
        dx.upload(x); dw.upload(w); db.upload(b);
        vd::layer_norm(*queue,dx.data(),dw.data(),db.data(),dx.data(),1,width);
        const auto got=dx.read(width);
        for (int i=0; i<width; ++i)
            require(std::abs(got[i]-ref[i]) < 1.e-5f,"device LayerNorm");
    }
#endif
}

#ifndef B70_SHARED_HOST_ONLY
void check_rope(sycl::queue& q, int hd, float theta) {
    std::vector<int32_t> pw{0,63,1}, ph{17,1,0};
    std::vector<float> x(pw.size()*hd);
    for (size_t i=0; i<x.size(); ++i) x[i] = std::cos(float(i));
    Buffer dx(q,x.size()*4), dw(q,pw.size()*4), dh(q,ph.size()*4);
    dx.upload(x); dw.upload(pw); dh.upload(ph);
    q.parallel_for(vd::flat(x.size()/2),vd::Rope2dKernel{{},dx.data(),dw.data<int32_t>(),
                   dh.data<int32_t>(),int(pw.size()),1,hd,theta});
    const auto got=dx.read(x.size());
    for (size_t i=0; i<x.size(); i+=2) {
        const int pair=(i/2)%(hd/4);
        const int pos=(i%hd < size_t(hd/2) ? pw : ph)[i/hd];
        const float angle=pos*std::pow(theta,-4.f*pair/hd);
        float c=std::cos(angle), s=std::sin(angle);
        require(std::abs(got[i]-(x[i]*c-x[i+1]*s)) < 1.e-5f &&
                std::abs(got[i+1]-(x[i]*s+x[i+1]*c)) < 1.e-5f, "device RoPE");
    }
}

void compare(const std::vector<float>& a, const std::vector<float>& b, double threshold) {
    require(a.size()==b.size(), "comparison size");
    double dot=0, aa=0, bb=0, mx=0;
    for (size_t i=0; i<a.size(); ++i) {
        const double x=a[i], y=b[i];
        require(std::isfinite(x) && std::isfinite(y), "nonfinite output");
        dot+=x*y; aa+=x*x; bb+=y*y; mx=std::max(mx,std::abs(x-y));
    }
    const double cosine=dot/std::sqrt(aa*bb);
    std::cout << " cosine=" << cosine << " max_abs=" << mx << '\n';
    require(cosine>=threshold, "cosine gate");
}

void mode(int pass) {
    setenv("B70_VIT_XMX", pass==2 ? "0" : "1", 1);
    set_vit_fast_fp16(pass==1);
    require(vd::xmx_enabled()==(pass!=2) && vit_fast_fp16_enabled()==(pass==1), "ViT mode override");
}

void check_patch_load(sycl::queue& q) {
    // 36 full tiles and a 12-column tail. Use dyadic data so the full
    // reference dot product is exactly representable even with BF16 planes.
    constexpr int rows=48, cols=588, n=17;
    std::vector<float> w(rows*cols), x(n*cols), ref(rows*n);
    for (size_t i=0; i<w.size(); ++i) w[i]=(int(i%23)-11)/16.f;
    for (size_t i=0; i<x.size(); ++i) x[i]=(int(i%19)-9)/16.f;
    for (int t=0; t<n; ++t) for (int r=0; r<rows; ++r)
        for (int k=0; k<cols; ++k) ref[t*rows+r]+=x[t*cols+k]*w[r*cols+k];
    Buffer dw(q,(w.size()+1)*4), dx(q,(x.size()+1)*4), dy(q,ref.size()*4);
    mode(0);
    for (int offset : {0,1,2}) {
        auto* weight=dw.data()+(offset==1);
        auto* input=dx.data()+(offset==2);
        q.memcpy(weight,w.data(),w.size()*4);
        q.memcpy(input,x.data(),x.size()*4);
        q.memset(dy.ptr,0xff,ref.size()*4);
        vd::gemm(q,GGML_F32,reinterpret_cast<uint8_t*>(weight),input,dy.data(),nullptr,rows,cols,n);
        const auto got=dy.read(ref.size());
        require(std::memcmp(got.data(),ref.data(),ref.size()*4)==0,"F32 aligned/unaligned patch GEMM");
    }
}

void boundaries(sycl::queue& q) {
    for (int width : {63,64,65,1536,1600}) check_norm(width,&q);
    check_rope(q,96,10000.f);
    check_rope(q,96,5000.f);
    check_rope(q,64,10000.f);
    check_patch_load(q);
    // Odd block counts, partial token tiles, signed bytes and both nibbles.
    constexpr int k=64;
    for (auto type : {GGML_Q4_1, GGML_Q8_0, GGML_BF16}) {
        for (int rows : {16,48,144,1040}) {
            std::vector<uint8_t> w, packed;
            if (type==GGML_BF16) {
                w.resize(rows*k*2);
                for (int i=0; i<rows*2; ++i) for (int j=0; j<32; ++j) {
                    uint16_t bits=uint16_t(std::bit_cast<uint32_t>(0.1f*std::sin(float(17*i+j)))>>16);
                    std::memcpy(w.data()+64*i+2*j,&bits,2);
                }
            } else {
                w=quant_weights(type,rows,k);
                vd::pack_vnni_tile16(type,w.data(),rows,k,packed);
                require(packed.size()==w.size(),"packed byte count");
            }
            std::vector<float> bias(rows);
            for (int i=0; i<rows; ++i) bias[i]=(i%17-8)*0.45f;
            Buffer dw(q,w.size()), dp(q,w.size()), db(q,rows*4);
            dw.upload(w); db.upload(bias);
            if (!packed.empty()) dp.upload(packed);
            // 1040 x 497 reaches the dispatch threshold before rounding up
            // for the odd 65th row block. Only one token fills the last tile.
            for (int n : {1,8,9,15,16,17,33,497}) {
                if ((rows==1040)!=(n==497)) continue;
                std::vector<float> x(n*k), base((n+1)*rows,0.25f);
                for (size_t i=0; i<x.size(); ++i) x[i]=std::sin(0.71f*i);
                Buffer dx(q,x.size()*4), dy(q,base.size()*4);
                dx.upload(x);
                for (bool gelu : {false,true}) {
                    std::vector<float> ref;
                    for (int pass : {2,0,1}) {
                        mode(pass);
                        dy.upload(base);
                        vd::gemm(q,type,dw.data<uint8_t>(),dx.data(),dy.data(),db.data(),rows,k,n,!gelu,gelu);
                        auto y=dy.read(base.size());
                        for (size_t i=n*rows; i<y.size(); ++i) require(y[i]==base[i],"token overrun");
                        if (!packed.empty()) {
                            dy.upload(base);
                            vd::gemm_packed(q,type,dp.data<uint8_t>(),dx.data(),dy.data(),db.data(),
                                            rows,k,n,!gelu,gelu);
                            auto got=dy.read(base.size());
                            require(std::memcmp(got.data(),y.data(),y.size()*sizeof(float))==0,
                                    "raw/packed GEMM bit mismatch");
                        }
                        y.resize(n*rows);
                        if (pass==2) ref=y;
                        else for (size_t i=0; i<y.size(); ++i)
                            require(std::abs(y[i]-ref[i]) < (pass ? 0.04f : 0.0003f), "GEMM tail mismatch");
                    }
                }
            }
        }
    }
    std::cout << "W24K_PACK_GPU_PASS\nW24K_BOUNDARIES_PASS\n";
}

void real(DeviceContext& dc, const std::string& path) {
    const size_t before=dc.total_vram_bytes;
    MuseVisionEncoder enc(dc,path);
    require(enc.device_bytes()==estimate_vram_bytes(path) &&
            dc.total_vram_bytes-before==enc.device_bytes(),"ViT allocation size");
    const char* names[]={"XMX-lossless-2plane","XMX-balanced-1plane","SIMT"};
    for (int n : {224,448,896}) {
        std::vector<uint8_t> rgb(size_t(n)*n*3);
        for (size_t i=0; i<rgb.size(); ++i) rgb[i]=uint8_t(i*37+n);
        std::vector<float> out[3];
        for (int pass=0; pass<3; ++pass) {
            mode(pass);
            double cpu_ms=0, gpu_ms=0;
            int rows=enc.encode(rgb.data(),rgb.size(),n,n,out[pass],&cpu_ms,&gpu_ms);
            require(rows==(n/28)*(n/28) && out[pass].size()==size_t(rows)*6656, "real geometry");
            std::cout << "REAL_BENCH mode=" << names[pass] << " size=" << n << " rows=" << rows
                      << " latency_ms=" << enc.last_seconds()*1000 << std::endl;
            if (n==896) {
                require(cpu_ms>0 && gpu_ms>0,"missing ViT timings");
                std::cout << "REAL_SPLIT mode=" << names[pass] << " size=896 cpu_preproc_ms=" << cpu_ms
                          << " gpu_vit_ms=" << gpu_ms << std::endl;
            }
        }
        std::cout << "REAL_PARITY mode=SIMT size=" << n << " reference=" << names[0];
        compare(out[2],out[0],0.99999);
        std::cout << "REAL_PARITY mode=" << names[1] << " size=" << n << " reference=SIMT";
        compare(out[1],out[2],0.99);
        if (n==224) {
            mode(0);
            std::vector<float> repeat;
            enc.encode(rgb.data(),rgb.size(),n,n,repeat);
            require(repeat==out[0], "repeat 224 mismatch");
        }
    }
    std::cout << "REAL_W24K_PASS\n";
}
#endif

} // namespace

int main(int argc, char** argv) try {
    std::cout << std::setprecision(10);
    if (argc == 1) {
#ifndef B70_XE_LPG
        check_erf();
#endif
        check_geometry();
        check_pack();
        std::cout << "HOST_W24K_VISION_PASS\n";
        return 0;
    }
    (void)argv;
#ifndef B70_SHARED_HOST_ONLY
    if (argc == 3 && std::string_view(argv[1]) == "--gpu") {
        const auto gpus = enumerate_intel_gpus();
        require(gpus.size()==1, "select exactly one GPU with ZE_AFFINITY_MASK");
        DeviceContext dc(gpus[0],5);
        boundaries(dc.q);
        real(dc,argv[2]);
        return 0;
    }
#endif
    throw std::invalid_argument("usage: [--gpu mmproj.gguf]");
} catch (const std::exception& e) {
    std::cerr << "W24K_ERROR " << e.what() << '\n';
    return 1;
}
