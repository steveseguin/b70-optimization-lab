// models/ltx25_tu.cpp — compiles the LTX 2.5 text encoder. Independent of every other model TU; not in the build scripts
// yet.
#include "ltx25_text_enc.hpp"

namespace b70::ltx25 {

#ifndef B70_SHARED_HOST_ONLY

// Explicit instantiation makes a host-only syntax check compile every kernel body.
template struct gpu::MatmulKernel<gpu::MatmulInput::Plain>;
template struct gpu::MatmulKernel<gpu::MatmulInput::Scaled>;
template struct gpu::MatmulKernel<gpu::MatmulInput::ScaledBf16>;
template struct gpu::RmsNormKernel<false>;
template struct gpu::RmsNormKernel<true>;
template struct gpu::AttentionKernel<256>;
template struct gpu::AttentionKernel<512>;
template struct gpu::StateNormConcatKernel<false>;
template struct gpu::StateNormConcatKernel<true>;

std::unique_ptr<Ltx25TextEncoder> make_ltx25_text_encoder(const std::string& path, const std::vector<sycl::queue>& queues,
                                                          const Ltx25TextEncoderOptions& options) {
    return std::make_unique<Ltx25TextEncoder>(std::make_shared<const SingleSafetensorsFile>(path), queues, options);
}

#endif

} // namespace b70::ltx25
