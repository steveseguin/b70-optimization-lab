#pragma once

#include "model_graph.hpp"
#include "../../../shared/device.hpp"
#include "../../../shared/xe2_depth_mix.hpp"
#include "../../../shared/xe2_inkling_ops.hpp"
#include "../../../shared/xe2_swa_relpe.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace b70 {

// Single sequence. Weights belong to physical layers. KV and convolution histories
// belong to logical applications, including all three visits to the core.
class Inkling2Graph final : public ModelGraph {
    static constexpr int width = 2304, expert_width = 1152, experts_per_layer = 128;
    static constexpr int top_k = 8, vocab = 200058, padded_vocab = 201024;
    GGUFFile gg;
    // The context drains its queue before this upload buffer is destroyed.
    std::vector<int32_t> staged_ids;
    DeviceContext dc;
    ProfAccum decode_prof{"inkling-decode"}, prefill_prof{"inkling-prefill"};
    ProfAccum* profile(int m) { return m == 1 ? &decode_prof : &prefill_prof; }
    int capacity, batch, position = 0;
    static constexpr size_t reserve_bytes = size_t(512) << 20;
    size_t memory_budget = 0;
    std::unordered_map<std::string, const uint8_t*> weights;
    std::vector<const TensorInfo*> model_weights;
    std::unordered_map<const uint8_t*, const uint32_t*> expanded, compact_projections;
    std::unordered_map<const uint8_t*, bool> scalar_layout;
    nvfp4::Workspace nv_ws;
    // NVT is retained as a diagnostic control. The compact path uses a single
    // weight copy for both decode and prefill.
    const bool compact_nv = [] {
        const char *v = std::getenv("B70_INKLING_NV_COMPACT");
        return !v || std::string_view(v) != "0";
    }();
    int32_t* group_offsets = nullptr;
    uint16_t *grouped_hidden = nullptr;
    struct RawScales { const uint32_t *gu = nullptr, *dn = nullptr; };
    std::array<RawScales,20> raw_scales{};
    float *embedding = nullptr, *router_logits = nullptr, *route_weights = nullptr;
    float *expert_hidden = nullptr, *logits_buf = nullptr;
    int32_t* head_part_ids = nullptr;
    int32_t *input_ids = nullptr, *route_ids = nullptr, *next_ids = nullptr;
    const float* last_logits = nullptr;
    bool usable = true;
    std::filesystem::path dump_dir;
    std::vector<std::string> dump_prefixes;
    std::ofstream dump_index;

    sycl::queue& queue() { return dc.q; }
    template<class T> T* alloc(size_t count) {
        if (dc.total_vram_bytes > memory_budget || count > (memory_budget - dc.total_vram_bytes) / sizeof(T))
            throw std::runtime_error("Inkling2Graph allocation would exhaust the 512 MiB card reserve");
        const size_t free = dc.dev.get_info<sycl::ext::intel::info::device::free_memory>();
        if (free < reserve_bytes || count > (free - reserve_bytes) / sizeof(T))
            throw std::runtime_error("Insufficient free memory for this Inkling allocation");
        return dc.alloc_dev<T>(count);
    }

    bool dumping() const { return dump_index.is_open(); }
    bool want_dump(const std::string& name) const {
        return dumping() && (dump_prefixes.empty() ||
            std::any_of(dump_prefixes.begin(), dump_prefixes.end(),
                        [&](const auto& prefix) { return name.starts_with(prefix); }));
    }

    // Dump rows directly to disk. For result_output, skip the padding between
    // rows of the Q6_K head. Keep host staging bounded even on the p300 gate.
    void dump_tensor(const std::string& name, const float* ptr, int n0, int n1 = 1,
                     int n2 = 1, int n3 = 1, int stride = 0) {
        if (!want_dump(name)) return;
        std::ofstream file;
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.open(dump_dir / (name + ".f32"), std::ios::binary | std::ios::trunc);
        const size_t rows = size_t(n1) * n2 * n3;
        if (!stride) stride = n0;
        const size_t tile = std::min(rows, std::max<size_t>(1, (1u << 19) / stride));
        std::vector<float> host(tile * stride);
        for (size_t row = 0; row < rows; row += tile) {
            size_t count = std::min(tile, rows - row);
            dc.q.memcpy(host.data(), ptr + row * stride, count * stride * sizeof(float));
            dc.q.wait_and_throw();
            if (stride == n0)
                file.write(reinterpret_cast<const char*>(host.data()), count * n0 * sizeof(float));
            else
                for (size_t i = 0; i < count; ++i)
                    file.write(reinterpret_cast<const char*>(host.data() + i * stride), n0 * sizeof(float));
        }
        file.close();
        dump_index << name << "\tf32\t" << n0 << '\t' << n1 << '\t' << n2 << '\t' << n3 << std::endl;
    }

    const float* weight_f32(const std::string& name) const {
        return reinterpret_cast<const float*>(weights.at(name));
    }
    void dense(const std::string& key, const float* x, float* y, int m) {
        ScopedProfSink sink(profile(m), key.ends_with("ffn_gate_inp.weight") ? "router projection" : "dense projection");
        const auto& t = gg.require(key);
        const auto* addr = weights.at(key);
        if (auto it = scalar_layout.find(addr); it != scalar_layout.end())
            inkling_ops::packed_scalar(dc.q,addr,it->second,int(t.ne[1]),int(t.ne[0]),x,m,y,expert_hidden);
        else inkling_ops::dense(dc.q,t.type,addr,int(t.ne[1]),int(t.ne[0]),x,m,y);
    }
    void moe(int physical, const float* x, float* combined, int m,
             const inkling_ops::compact_decode::Convolution &tail) {
        const auto prefix = "blk." + std::to_string(physical) + ".";
        const auto gu = prefix + "ffn_gate_up_exps", down = prefix + "ffn_down_exps";
        dense(prefix + "ffn_gate_inp.weight", x, router_logits, m);
        ScopedProfSink sink(profile(m), physical < 20 ? "nvfp4 experts" : "tail experts");
        inkling_ops::route(dc.q, router_logits, weight_f32(prefix + "exp_probs_b.bias"),
                           8.0f, route_ids, route_weights, m);
        const auto *g = weights.at(gu + ".weight"), *d = weights.at(down + ".weight");
        const auto *gs = weights.contains(gu + ".scale") ? weight_f32(gu + ".scale") : nullptr;
        const auto *ds = weights.contains(down + ".scale") ? weight_f32(down + ".scale") : nullptr;
        if (compact_nv && physical < 20 && m == 1) {
            inkling_ops::compact_decode::launch(dc.q,nv_ws,g,d,gs,ds,bs.proj_parts,route_ids,route_weights,tail,
                                                raw_scales[physical].gu,raw_scales[physical].dn);
            return;
        }
        if (compact_nv && physical < 20 && m > 8) {
            inkling_ops::compact_prefill(dc.q, nv_ws, g, d, gs, ds, x, route_ids, route_weights,
                                         grouped_hidden, combined, m, raw_scales[physical].gu, raw_scales[physical].dn, group_offsets);
            return;
        }
        const auto fmt = physical < 20 && compact_nv ? nvfp4::WeightFormat::COMPACT : nvfp4::WeightFormat::NVT;
        inkling_ops::experts(dc.q, nv_ws, g, gg.require(gu + ".weight").type, d, gg.require(down + ".weight").type,
                             gs, ds, x, route_ids, route_weights, expert_hidden, combined, m,
                             width, expert_width, 4.0f, 25.0f, fmt, group_offsets);
    }

    // Validate before launching kernels with fixed head, loop and expert geometry.
    void validate_model() {
        if (gg.cfg.arch != "inkling2" && gg.cfg.arch != "inkling2_loop")
            throw std::invalid_argument("Inkling2Graph requires an Inkling-2-Mini GGUF");
        auto integer = [&](const char* key, int expected) {
            if (gg.meta_i.at(std::string("inkling2.") + key) != expected)
                throw std::invalid_argument(std::string("Unsupported Inkling geometry: ") + key);
        };
        integer("embedding_length", width); integer("block_count", 48);
        integer("loop.core_start", 6); integer("loop.core_end", 18); integer("num_loops", 3);
        integer("loop.gate_rank", 64); integer("attn_res.block_size", 6);
        integer("shortconv.l_cache", 4); integer("expert_count", experts_per_layer);
        integer("expert_used_count", top_k); integer("expert_feed_forward_length", expert_width);
        integer("attention.sliding_window", 1024); integer("attention.relative_extent", 1024);
        integer("attention.relative_length", 16); integer("attention.key_length", 128);
        integer("attention.value_length", 128); integer("vocab_size", padded_vocab);
        integer("vocab_size_unpadded", vocab);
        auto param = [&](const char* key, float expected) {
            if (float(gg.meta_f.at(std::string("inkling2.") + key)) != expected)
                throw std::invalid_argument(std::string("Unsupported Inkling parameter: ") + key);
        };
        param("attention.layer_norm_rms_epsilon", 1e-6f); param("attention.qk_clip", std::sqrt(512.f));
        param("attention.relative_clip", 8); integer("attention.log_scale_floor", 8192);
        param("attention.log_scale_alpha", .1f); param("activation.situ_beta", 4);
        param("activation.situ_linear_beta", 25); param("expert_weights_scale", 8);
        param("final_logit_softcapping", 30);
        for (int i = 0; i < 48; ++i) {
            auto check = [&](const char* key, int value) {
                const auto& arr = gg.meta_ia.at(std::string("inkling2.attention.") + key);
                if (arr.size() != 48 || arr[i] != value)
                    throw std::invalid_argument(std::string("Unsupported Inkling attention pattern: ") + key);
            };
            check("head_count", 24); check("head_count_kv", 8); check("sliding_window_pattern", i % 6 != 5);
        }
        auto shape = [&](const std::string& key, uint32_t type, int k, int n = 1, int e = 1) {
            const auto& t = gg.require(key);
            if (t.type != type || t.ne[0] != unsigned(k) || t.ne[1] != unsigned(n) ||
                t.ne[2] != unsigned(e) || t.ne[3] != 1)
                throw std::invalid_argument("Unexpected Inkling weight type or shape: " + key);
            model_weights.push_back(&t);
        };
        shape("token_embd.weight", GGML_Q8_0, width, padded_vocab);
        shape("output.weight", GGML_Q6_K, width, padded_vocab);
        for (auto key : {"token_embd_norm.weight", "output_norm.weight", "output_res_query.weight"})
            shape(key, GGML_F32, width);
        for (auto key : {"loop_res_query.weight", "loop_kv_res_query.weight"}) shape(key, GGML_F32, width, 24);
        for (int p = 0; p < 24; ++p) {
            auto prefix = "blk." + std::to_string(p) + ".";
            auto f = [&](const std::string& name, int k, int n = 1) { shape(prefix + name, GGML_F32, k, n); };
            auto mat = [&](const char* name, int k, int n) {
                auto key = prefix + name;
                auto type = gg.require(key).type;
                if (type != GGML_Q8_0 && type != GGML_Q6_K && type != GGML_Q5_K)
                    throw std::invalid_argument("Unsupported attention projection: " + key);
                shape(key, type, k, n);
            };
            for (auto key : {"attn_q.weight", "attn_gate.weight"}) mat(key, width, 3072);
            for (auto key : {"attn_k.weight", "attn_v.weight"}) mat(key, width, 1024);
            mat("attn_output.weight", 3072, width); mat("attn_rel.weight", width, 384);
            shape(prefix + "attn_sink_proj.weight", GGML_BF16, width, 24);
            f("attn_q_clip.weight", 128, 24); f("attn_rel_clip.weight", 16, 24);
            f("attn_rel_bias.weight", 16, 1024);
            for (auto key : {"attn_k_conv.weight","attn_v_conv.weight"}) f(key, 4, 1024);
            for (auto key : {"attn_post_conv.weight","ffn_post_conv.weight"}) f(key, 4, width);
            if (p % 6 == 5) {
                for (auto key : {"attn_k_conv_proj.weight","attn_v_conv_proj.weight"})
                    shape(prefix + key, GGML_BF16, width, 32);
                for (auto key : {"attn_q_inp_norm.weight","attn_k_inp_norm.weight","attn_v_inp_norm.weight"})
                    f(key, width);
            } else f("attn_norm.weight", width);
            if (p > 0) f("attn_res_query.weight", width, p % 6 == 5 ? 3 : 1);
            f("ffn_res_query.weight", width); f("ffn_norm.weight", width);
            f("ffn_gate_inp.weight", width, 128); f("exp_probs_b.bias", 128);
            shape(prefix + "ffn_gate_up_exps.weight", p < 20 ? GGML_NVFP4 : p < 22 ? GGML_Q5_K :
                  p == 22 ? GGML_Q4_K : GGML_IQ4_XS, width, 2 * expert_width, 128);
            shape(prefix + "ffn_down_exps.weight", p < 20 ? GGML_NVFP4 : p < 23 ? GGML_Q5_0 : GGML_IQ4_NL,
                  expert_width, width, 128);
            for (auto scale : {"ffn_gate_up_exps.scale", "ffn_down_exps.scale"})
                if (gg.find(prefix + scale) || p < 20) f(scale, 128);
            if (p >= 6 && p < 18)
                for (auto mod : {"attn", "k", "v", "mlp"}) {
                    const auto stem = std::string("loop_") + mod;
                    f(stem + "_down.weight", width * 2, 64);
                    f(stem + "_gain.weight", 64, width); f(stem + "_forget.weight", 64, width);
                }
        }
    }

    void load_weights() {
        auto& ordered = model_weights;
        std::sort(ordered.begin(), ordered.end(), [](auto a, auto b) { return a->offset < b->offset; });
        std::vector<uint8_t> stage(8u << 20);
        for (const auto* t : ordered) {
            const int k = int(t->ne[0]), n = int(t->ne[1]);
            const bool packed = t->name.starts_with("blk.") && t->ne[2] == 1 &&
                                (t->type == GGML_Q8_0 || t->type == GGML_Q6_K || t->type == GGML_BF16);
            const bool is_head = t->name == "output.weight";
            const bool tail = t->ne[2] == experts_per_layer && t->type != GGML_NVFP4;
            const bool scalar = t->name.ends_with("ffn_gate_inp.weight") || (t->type == GGML_Q5_K && !tail);
            const bool high16 = scalar && t->type == GGML_F32 && inkling_ops::exact_high16(t->host_ptr,size_t(n)*k);
            const size_t bytes = scalar ? size_t(n)*k*(high16 ? 2 : 4) : tail ? size_t(experts_per_layer) * inkling_ops::packed_tail_bytes(t->type, n, k) :
                                 is_head ? inkling_ops::head_bytes(n, k) : packed ? inkling_ops::dense_bytes(t->type, n, k) : t->nbytes;
            uint8_t* dst = alloc<uint8_t>(bytes);
            weights.emplace(t->name, dst);
            if (t->ne[2] == experts_per_layer) {
                const size_t raw_stride = t->nbytes / experts_per_layer;
                const size_t packed_stride = bytes / experts_per_layer;
                std::vector<uint32_t> tile(packed_stride / sizeof(uint32_t));
                for (int e = 0; e < experts_per_layer; ++e) {
                    const auto* raw = t->host_ptr + size_t(e) * raw_stride;
                    if (tail) inkling_ops::pack_tail_host(t->type, raw, n, k, tile.data());
                    else if (compact_nv) nvfp4::pack_tiles_compact_host(raw, n, k, tile.data());
                    else nvfp4::pack_tiles_host(raw, n, k, tile.data());
                    dc.q.memcpy(dst + size_t(e) * packed_stride, tile.data(), packed_stride);
                    dc.q.wait_and_throw();
                }
            } else if (scalar) {
                std::vector<uint8_t> tile(bytes);
                inkling_ops::pack_scalar_rows(t->type,t->host_ptr,n,k,high16,tile.data());
                dc.q.memcpy(dst,tile.data(),bytes);
                dc.q.wait_and_throw();
                scalar_layout.emplace(dst,high16);
            } else if (is_head) {
                constexpr int stripe = 2048;
                std::vector<uint32_t> tile(inkling_ops::head_bytes(stripe, k) / sizeof(uint32_t));
                for (int first = 0; first < n; first += stripe) {
                    const int count = std::min(stripe, n - first);
                    const size_t raw_stride = ggml_row_bytes(GGML_Q6_K, k);
                    inkling_ops::pack_head(count, k, t->host_ptr + size_t(first) * raw_stride, tile.data());
                    dc.q.memcpy(dst + size_t(first) * inkling_ops::head_bytes(1, k), tile.data(),
                                inkling_ops::head_bytes(count, k));
                    dc.q.wait_and_throw();
                }
            } else if (packed) {
                std::vector<uint8_t> tile(bytes);
                inkling_ops::pack_dense(t->type, n, k, t->host_ptr, tile.data());
                dc.q.memcpy(dst, tile.data(), bytes);
                dc.q.wait_and_throw();
            } else {
                for (size_t off = 0; off < bytes; off += stage.size()) {
                    size_t amount = std::min(stage.size(), bytes - off);
                    std::memcpy(stage.data(), t->host_ptr + off, amount);
                    dc.q.memcpy(dst + off, stage.data(), amount);
                    dc.q.wait_and_throw();
                }
            }
            t->file_ptr->release_pages(t->host_ptr, t->nbytes);
        }
    }

    // Allocate optional BF16 weight operands only from memory left after the
    // complete graph fits. Preserve compact operands for small/decoding steps.
    void load_prefill_operands() {
        if (batch < 8) return;
        for (const auto* t : model_weights) {
            if (!t->name.starts_with("blk.") || t->ne[2] != 1 ||
                (t->type != GGML_Q8_0 && t->type != GGML_Q6_K)) continue;
            const int n = int(t->ne[1]), k = int(t->ne[0]);
            const size_t bytes = inkling_ops::projection_xmx_bytes(n,k);
            const size_t free = dc.dev.get_info<sycl::ext::intel::info::device::free_memory>();
            if (free < reserve_bytes || bytes > free-reserve_bytes || bytes > memory_budget-dc.total_vram_bytes) break;
            const auto* raw = weights.at(t->name);
            std::vector<uint8_t> packed(inkling_ops::dense_bytes(t->type,n,k));
            std::vector<uint32_t> operand(bytes/4);
            queue().memcpy(packed.data(),raw,packed.size());
            queue().wait_and_throw();
            inkling_ops::expand_projection_xmx(t->type,n,k,packed.data(),operand.data());
            auto* dst = alloc<uint32_t>(operand.size());
            queue().memcpy(dst,operand.data(),bytes);
            queue().wait_and_throw();
            expanded.emplace(raw,dst);
        }
    }

    void load_decode_operands() {
        for (const auto* t : model_weights) {
            if (!t->name.starts_with("blk.") || t->ne[2] != 1 ||
                (t->type != GGML_Q8_0 && t->type != GGML_Q6_K)) continue;
            const int n = int(t->ne[1]), k = int(t->ne[0]);
            const size_t bytes = inkling_ops::projection_decode_bytes(t->type,n,k);
            const size_t free = dc.dev.get_info<sycl::ext::intel::info::device::free_memory>();
            if (free < reserve_bytes || bytes > free-reserve_bytes || bytes > memory_budget-dc.total_vram_bytes) break;
            std::vector<uint32_t> operand(bytes/4);
            inkling_ops::pack_projection_decode(t->type,n,k,t->host_ptr,operand.data());
            t->file_ptr->release_pages(t->host_ptr,t->nbytes);
            auto *dst=alloc<uint32_t>(operand.size());
            queue().memcpy(dst,operand.data(),bytes);
            queue().wait_and_throw();
            compact_projections.emplace(weights.at(t->name),dst);
        }
    }

    // Prompt supertiles share decoded codes across up to 64 token rows. Only
    // the original scale bytes need a second layout. Admit a complete layer
    // after mandatory allocations so larger contexts retain the 512 MiB reserve.
    void load_nv_raw_scales() {
        if (!compact_nv || batch < 512) return;
        const char *setting = std::getenv("B70_INKLING_NV_RAW8");
        if (setting && std::string_view(setting) == "0") return;
        constexpr std::array<int,20> order{6,7,8,9,10,11,12,13,14,15,16,17,0,1,2,3,4,5,18,19};
        size_t added = 0;
        for (int physical : order) {
            const auto prefix = "blk." + std::to_string(physical) + ".ffn_";
            const auto &gu = gg.require(prefix + "gate_up_exps.weight");
            const auto &dn = gg.require(prefix + "down_exps.weight");
            const size_t bytes = (gu.nbytes + dn.nbytes) / 9;
            const size_t free = dc.dev.get_info<sycl::ext::intel::info::device::free_memory>();
            if (free <= reserve_bytes || bytes > free - reserve_bytes ||
                bytes > memory_budget - dc.total_vram_bytes) break;
            auto *pair = alloc<uint32_t>(bytes / sizeof(uint32_t));
            auto pack = [&](const TensorInfo &t, uint32_t *dest) {
                const size_t blocks = t.ne[0] / 64, rows = t.ne[1];
                std::vector<uint32_t> tile(blocks * rows);
                for (int e = 0; e < experts_per_layer; ++e) {
                    const auto *raw = t.host_ptr + size_t(e) * rows * blocks * 36;
                    for (size_t row = 0; row < rows; ++row)
                        for (size_t j = 0; j < blocks; ++j)
                            std::memcpy(&tile[((row/16)*blocks+j)*16+row%16],
                                        raw+(row*blocks+j)*36, sizeof(uint32_t));
                    dc.q.memcpy(dest + size_t(e)*tile.size(), tile.data(), tile.size()*sizeof(uint32_t));
                    dc.q.wait_and_throw();
                }
                t.file_ptr->release_pages(t.host_ptr,t.nbytes);
            };
            auto *down = pair + gu.nbytes / 36;
            pack(gu,pair); pack(dn,down);
            raw_scales[physical] = {pair,down};
            added += bytes;
        }
        if (b70_prof_enabled()) std::fprintf(stderr, "[inkling2] NVFP4 raw scale bytes %zu\n", added);
    }

    // The shared NVFP4 workspace has no owning destructor. Allocate its fields
    // through this context so constructor failures and the reserve cover it too.
    void init_moe() {
        auto& w = nv_ws;
        w.max_tokens = batch; w.top_k = top_k; w.n_exp = experts_per_layer;
        w.max_k = width; w.max_n = width;
        w.max_tiles = nvfp4::max_tiles_for(batch, top_k, experts_per_layer);
        if (compact_nv && batch >= 256) group_offsets = alloc<int32_t>((size_t(batch)*8+255)/256*128);
        w.ntiles = alloc<int32_t>(1); w.tile_exp = alloc<int32_t>(w.max_tiles);
        w.tile_n = alloc<int32_t>(w.max_tiles); w.tile_slot = alloc<int32_t>(size_t(w.max_tiles) * nvfp4::TS);
        w.parts = alloc<uint16_t>(size_t(w.max_tiles) * width * 3 * nvfp4::TS);
        if (compact_nv && batch > 8)
            grouped_hidden = alloc<uint16_t>(size_t(w.max_tiles) * expert_width * 3 * nvfp4::TS);
        constexpr size_t small = size_t(width) * 3 * 8;
        w.xparts = alloc<uint16_t>(small); w.hparts = alloc<uint16_t>(small * nvfp4::SMALL_SLOTS);
        w.lead = alloc<uint32_t>(1 + nvfp4::detail::LEAD_W * nvfp4::SMALL_SLOTS);
        w.y = alloc<float>(size_t(batch) * top_k * width);
        expert_hidden = alloc<float>(size_t(batch) * top_k * expert_width);
        route_ids = alloc<int32_t>(size_t(batch) * top_k);
        route_weights = alloc<float>(size_t(batch) * top_k);
        router_logits = alloc<float>(size_t(batch) * experts_per_layer);
    }
    // Each visit owns its KV and convolution history, even where weights repeat.
    static constexpr int block_width = 2304, query_heads = 24, kv_heads = 8, head_width = 128;
    static constexpr int kv_width = kv_heads * head_width, query_width = query_heads * head_width;
    static constexpr int rel_width = 16, window = 1024, applications = 48;
    static constexpr size_t conv_stride = 3 * (2 * kv_width + 2 * block_width);
    static constexpr float norm_epsilon = 1.0e-6f;

    struct AttentionHistory {
        sycl::half *key = nullptr, *value = nullptr;
        int stride = 0, mask = std::numeric_limits<int>::max();
    };
    struct VisitWeights {
        std::string prefix;
        const float *query = nullptr, *ffn_query = nullptr, *ffn_norm = nullptr;
        const float *norm[3]{};
        const float *qclip = nullptr, *rclip = nullptr, *bias = nullptr;
        const float *kconv = nullptr, *vconv = nullptr, *aconv = nullptr, *fconv = nullptr;
        const void *down[4]{}, *gain[4]{}, *forget[4]{};
        bool packed_control = false;
    };
    struct BlockScratch {
        std::array<float*, 8> boundary{};
        float *rolling[2]{}, *conv[2]{};
        uint16_t *proj_parts = nullptr;
        float *decode_messages = nullptr;
        float *loop_messages = nullptr, *mixed = nullptr, *controlled = nullptr, *normalized = nullptr;
        float *q = nullptr, *k = nullptr, *v = nullptr, *r = nullptr, *rc = nullptr;
        float *kx = nullptr, *vx = nullptr, *table = nullptr, *tau = nullptr, *gate = nullptr;
        float *sink = nullptr, *kdyn = nullptr, *vdyn = nullptr, *att = nullptr, *projected = nullptr;
        float *attn_out = nullptr, *ffn_in = nullptr, *ffn_out = nullptr, *combined = nullptr, *z = nullptr;
    } bs;
    std::array<AttentionHistory, applications> history{};
    std::array<VisitWeights,24> visit_weights{};
    swa_relpe::Workspace attn_workspace;
    int block_parity = 0;
    const float *loop_query = nullptr, *loop_kv_query = nullptr;
    const float *final_query = nullptr, *final_norm = nullptr;


    // All twelve weights of a physical layer either use the packed ABI or keep
    // their original F32 layout. Check all low halfwords before replacing any.
    // Controller coefficients have no reader outside launch_control.
    bool pack_layer_controls(const VisitWeights &w) {
        struct Packed {
            const char *suffix;
            const void *device;
            std::vector<uint32_t> words;
        };
        std::vector<Packed> tensors;
        constexpr const char *mods[] = {"attn", "k", "v", "mlp"};
        for (int j = 0; j < 4; ++j) {
            const std::string base = w.prefix + "loop_" + mods[j] + "_";
            for (auto target : {Packed{"down.weight",w.down[j],{}},
                                Packed{"gain.weight",w.gain[j],{}},
                                Packed{"forget.weight",w.forget[j],{}}}) {
                const auto &ti = gg.require(base + target.suffix);
                // The GGUF shape check has run. Prepare from its pageable mapping;
                // packers reject any nonzero low halfword instead of rounding.
                target.words.resize(ti.nbytes / (2*sizeof(float)));
                if (reinterpret_cast<uintptr_t>(ti.host_ptr) % alignof(float)) return false;
                const auto *src = reinterpret_cast<const float *>(ti.host_ptr);
                const bool down = target.device == w.down[j];
                const bool exact = down ? depth_mix::pack_ctl_down_host(src, depth_mix::RANK, 2*block_width, target.words.data())
                                        : depth_mix::pack_ctl_out_host(src, block_width, target.words.data());
                ti.file_ptr->release_pages(ti.host_ptr, ti.nbytes);
                if (!exact) return false;
                tensors.push_back(std::move(target));
            }
        }
        // Keep staging alive until the last copy completes. A queue exception
        // during submission is drained before unwinding the pageable vectors.
        try {
            for (const auto &t : tensors)
                queue().memcpy(const_cast<void*>(t.device),t.words.data(),t.words.size()*sizeof(uint32_t));
        } catch (...) {
            queue().wait();
            throw;
        }
        queue().wait_and_throw();
        return true;
    }

    void init_blocks(int ctx, int max_step) {
        if (ctx < 1 || max_step < 1 || max_step > ctx ||
            ctx > std::numeric_limits<int>::max() - window - 256)
            throw std::invalid_argument("Inkling block context geometry");
        const size_t cells = size_t(max_step) * block_width;
        for (auto &p : bs.boundary) p = alloc<float>(cells);
        for (auto &p : bs.rolling) p = alloc<float>(cells);
        for (auto &p : bs.conv) p = alloc<float>(applications * conv_stride);
        bs.loop_messages = alloc<float>(4 * cells);
        bs.decode_messages = alloc<float>(size_t(48) * std::min(max_step, 8) * block_width);
        bs.mixed = alloc<float>(3 * cells);
        bs.controlled = alloc<float>(3 * cells);
        bs.normalized = alloc<float>(3 * cells);
        bs.proj_parts = alloc<uint16_t>(3 * inkling_ops::projection_part_cells(max_step, block_width));
        auto matrix = [&](int cols) { return alloc<float>(size_t(max_step) * cols); };
        bs.q = matrix(query_width); bs.k = matrix(kv_width); bs.v = matrix(kv_width);
        bs.r = matrix(query_heads * rel_width); bs.rc = matrix(query_heads * rel_width);
        bs.kx = matrix(kv_width); bs.vx = matrix(kv_width);
        bs.gate = matrix(query_width); bs.att = matrix(query_width); bs.sink = matrix(query_heads);
        bs.kdyn = matrix(kv_heads * 4); bs.vdyn = matrix(kv_heads * 4);
        bs.projected = matrix(block_width); bs.attn_out = matrix(block_width);
        bs.ffn_in = matrix(block_width); bs.ffn_out = matrix(block_width); bs.combined = matrix(block_width);
        bs.z = matrix(3 * depth_mix::RANK);
        bs.table = alloc<float>(size_t(std::min(max_step,15)) * query_heads * window);
        bs.tau = alloc<float>(ctx);
        std::vector<float> tau(ctx);
        for (int i = 0; i < ctx; ++i) {
            const float x = (float(i) + 1.0f) * (1.0f / 8192.0f);
            tau[i] = std::log(std::max(x, 1.0f)) * 0.1f + 1.0f;
        }
        queue().memcpy(bs.tau, tau.data(), tau.size() * sizeof(float));
        queue().wait_and_throw();

        const size_t linear = (size_t(ctx) + 15) / 16 * 16;
        const size_t ring = std::bit_ceil(size_t(window) + max_step + swa_relpe::PVB);
        for (int il = 0; il < applications; ++il) {
            auto &h = history[il];
            const bool wrapped = il % 6 != 5 && ring < linear;
            h.stride = static_cast<int>(wrapped ? ring : linear);
            if (wrapped) h.mask = h.stride - 1;
            h.key = alloc<sycl::half>(size_t(h.stride) * kv_width);
            h.value = alloc<sycl::half>(size_t(h.stride) * kv_width);
        }
        // Enough parts for eight queries through 128 blocks. At longer contexts
        // the shared fold carries max/sum/accumulator through consecutive chunks.
        const size_t rows = size_t(std::min(8,max_step)) * query_heads;
        attn_workspace.part_rows_blocks = rows * std::min<size_t>((size_t(ctx) + 127) / 128, 128);
        attn_workspace.part = alloc<float>(attn_workspace.part_rows_blocks * head_width);
        attn_workspace.pml = alloc<float>(attn_workspace.part_rows_blocks * 2);
        attn_workspace.st_rows = rows;
        attn_workspace.st = alloc<float>(rows * (head_width + 2));
        if (max_step > 8) {
            attn_workspace.scr_floats = ((size_t(max_step) + 3) / 4 * 4) * query_heads * swa_relpe::win_tile_span(window);
            attn_workspace.scr = alloc<float>(attn_workspace.scr_floats);
        }

        loop_query = weight_f32("loop_res_query.weight");
        loop_kv_query = weight_f32("loop_kv_res_query.weight");
        final_query = weight_f32("output_res_query.weight");
        final_norm = weight_f32("output_norm.weight");
        for (int p = 0; p < 24; ++p) {
            auto &w = visit_weights[p];
            w.prefix = "blk." + std::to_string(p) + ".";
            auto get = [&](const std::string &name) { return weight_f32(w.prefix + name + ".weight"); };
            if (p > 0) w.query = get("attn_res_query");
            w.ffn_query = get("ffn_res_query"); w.ffn_norm = get("ffn_norm");
            if (p % 6 == 5) {
                w.norm[0] = get("attn_q_inp_norm"); w.norm[1] = get("attn_k_inp_norm"); w.norm[2] = get("attn_v_inp_norm");
            } else {
                w.norm[0] = w.norm[1] = w.norm[2] = get("attn_norm");
            }
            w.qclip = get("attn_q_clip"); w.rclip = get("attn_rel_clip"); w.bias = get("attn_rel_bias");
            w.kconv = get("attn_k_conv"); w.vconv = get("attn_v_conv");
            w.aconv = get("attn_post_conv"); w.fconv = get("ffn_post_conv");
            if (p >= 6 && p < 18) {
                const char* names[] = {"loop_attn_", "loop_k_", "loop_v_", "loop_mlp_"};
                for (int j = 0; j < 4; ++j) {
                    const std::string name(names[j]);
                    w.down[j] = get(name+"down"); w.gain[j] = get(name+"gain"); w.forget[j] = get(name+"forget");
                }
                w.packed_control = pack_layer_controls(w);
            }
        }
        reset_blocks();
    }

    void reset_blocks() {
        // Every callback clears the read side. The next visit overwrites the
        // other side completely; each cache position is written before use.
        queue().memset(bs.conv[0], 0, applications * conv_stride * sizeof(float));
        block_parity = 0;
    }

    // One decode step reuses each six-layer boundary in many later mixes.
    // Keep the same normalized scores as the live mix kernel, indexed by
    // the physical query and the boundary's scratch slot in this step.
    std::unordered_map<const float*, int> mix_query_index;
    std::array<const float*,9> saved_boundaries{};
    size_t num_saved = 0;
    int query_count = 0;
    const float** decode_queries = nullptr;
    float *decode_inv = nullptr, *decode_scores = nullptr;

    void init_mix_tables() {
        std::vector<const float*> queries;
        auto add = [&](const float* query, int rows) {
            if (!query) return;
            mix_query_index.emplace(query, int(queries.size()));
            for (int i = 0; i < rows; ++i) queries.push_back(query + size_t(i) * width);
        };
        for (int p = 0; p < 24; ++p) {
            add(visit_weights[p].query, p % 6 == 5 ? 3 : 1);
            add(visit_weights[p].ffn_query, 1);
        }
        add(final_query, 1);
        query_count = int(queries.size());
        decode_queries = alloc<const float*>(queries.size());
        decode_inv = alloc<float>(saved_boundaries.size()*batch);
        decode_scores = alloc<float>(saved_boundaries.size() * queries.size() * batch);
        queue().memcpy(decode_queries, queries.data(), queries.size() * sizeof(const float*));
        queue().wait_and_throw();
    }

    using BlockList = std::vector<const float*>;
    depth_mix::MixArgs block_mix_args(const BlockList &saved, const float *current, const float *query,
                                      int queries, int m) {
        if (saved.size() >= depth_mix::MIX_MAX) throw std::logic_error("Inkling residual bank overflow");
        depth_mix::MixArgs mix{};
        mix.n = block_width; mix.ntok = m; mix.nq = queries; mix.ns = static_cast<int>(saved.size()) + 1;
        // Scores and FP32 softmax accumulation both follow newest block first.
        std::reverse_copy(saved.begin(), saved.end(), mix.st);
        mix.st[saved.size()] = current;
        mix.query = query; mix.eps = norm_epsilon;
        if (!saved.empty() && mix_query_index.contains(query)) {
            mix.tinv = decode_inv; mix.tsc = decode_scores; mix.T = batch;
            mix.NQA = query_count; mix.qi0 = mix_query_index.at(query);
            for (size_t i = 0; i < saved.size(); ++i) {
                const auto* ptr = mix.st[i];
                const auto end = saved_boundaries.begin() + num_saved;
                auto it = std::find(saved_boundaries.begin(), end, ptr);
                mix.slot[i] = int(it - saved_boundaries.begin());
                if (it != end) continue;
                if (num_saved == saved_boundaries.size()) throw std::logic_error("Inkling boundary table capacity");
                depth_mix::MixArgs save{};
                save.ntok = m; save.n = width; save.ns = 1; save.nq = 0; save.st[0] = ptr;
                save.T = batch; save.tinv = decode_inv; save.tsc = decode_scores; save.NQA = query_count;
                save.qall = decode_queries; save.save_slot = int(num_saved);
                depth_mix::launch_mix(queue(), save);
                saved_boundaries[num_saved++] = ptr;
            }
        }
        return mix;
    }
    void block_mix(const BlockList &saved, const float *cur, const float *query, int queries,
                   int m, float *out) {
        auto mix = block_mix_args(saved, cur, query, queries, m);
        for (int j = 0; j < queries; ++j) mix.out[j] = out + size_t(j) * m * block_width;
        depth_mix::launch_mix(queue(), mix);
    }


    // The two previous-pass states are fixed through the next twelve visits.
    // A work-group computes one query on one token. Its sums are the 256-lane
    // depth-mix tree, and its two-state softmax and FMAs keep the bank order.
    struct PassMessages {
        const float *older, *last, *res_queries, *kv_queries;
        float *out;
        int m;
        sycl::local_accessor<float, 1> slm;
        auto get(sycl::ext::oneapi::experimental::properties_tag) const {
            return sycl::ext::oneapi::experimental::properties{
                sycl::ext::intel::experimental::grf_size<128>,
                sycl::ext::oneapi::experimental::sub_group_size<16>};
        }
        void operator()(sycl::nd_item<1> it) const {
            namespace dm = depth_mix::detail;
            const auto sg = it.get_sub_group();
            const int group = int(it.get_group_linear_id());
            const int t = group % m, message = group / m;
            // Each layer consumes [res_attn,res_mlp,kv_k,kv_v].
            const int j = (message / 4) * 2 + message % 2;
            const float *query = (message % 4 < 2 ? res_queries : kv_queries) + size_t(j) * block_width;
            const int lane = int(it.get_local_linear_id());
            const size_t base = size_t(t) * block_width + lane;
            constexpr int turns = block_width / depth_mix::WG;
            float a[turns], b[turns], qa[turns];
            float na = 0.0f, nb = 0.0f;
#pragma unroll
            for (int k=0; k<turns; ++k) {
                a[k] = older[base + k * depth_mix::WG];
                b[k] = last[base + k * depth_mix::WG];
                qa[k] = query[lane + k * depth_mix::WG];
                na = dm::mac(na, a[k], a[k]);
                nb = dm::mac(nb, b[k], b[k]);
            }
            const float ia = 1.0f/sycl::sqrt(dm::wg_sum_at(it,sg,na,slm,0)/block_width + norm_epsilon);
            const float ib = 1.0f/sycl::sqrt(dm::wg_sum_at(it,sg,nb,slm,16)/block_width + norm_epsilon);
            float sa = 0.0f, sb = 0.0f;
#pragma unroll
            for (int k=0; k<turns; ++k) {
                a[k] *= ia; b[k] *= ib;
                sa = dm::mac(sa, a[k], qa[k]);
                sb = dm::mac(sb, b[k], qa[k]);
            }
            const float scale = 1.0f/sycl::sqrt(float(block_width));
            sa = dm::wg_sum_at(it,sg,sa,slm,32) * scale;
            sb = dm::wg_sum_at(it,sg,sb,slm,48) * scale;
            const float hi = sycl::fmax(sa,sb);
            const float ea = sycl::exp(sa-hi), eb = sycl::exp(sb-hi);
            const float inv = 1.0f/((0.0f+ea)+eb);
            const float pa = ea*inv, pb = eb*inv;
            float *dst = out + size_t(group)*block_width + lane;
#pragma unroll
            for (int k=0; k<turns; ++k)
                dst[k*depth_mix::WG] = dm::mac(dm::mac(0.0f,a[k],pa),b[k],pb);
        }
    };

    void prepare_decode_messages(const BlockList &bank, const float *last, int m) {
        if (bank.size()!=1) throw std::logic_error("Inkling previous-pass bank geometry");
        auto &q = queue();
        prof_emit(q.submit([&](sycl::handler &h) {
            sycl::local_accessor<float,1> slm(64,h);
            h.parallel_for(sycl::nd_range<1>(size_t(48*m)*depth_mix::WG,depth_mix::WG),
                           PassMessages{bank[0],last,loop_query,loop_kv_query,bs.decode_messages,m,slm});
        }));
    }

    void attention_inputs(const BlockList &saved, const VisitWeights &w, const float *cur,
                          bool full, const float *messages, int il, int m, const float *(&inputs)[3]) {
        const size_t cells = size_t(m) * block_width;
        const int queries = full ? 3 : 1;
        const bool feedback = messages != nullptr;
        for (int j = 0; j < 3; ++j)
            inputs[j] = bs.normalized + size_t(full || feedback ? j : 0) * cells;
        if (w.query && !feedback) {
            auto mix = block_mix_args(saved, cur, w.query, queries, m);
            mix.norm = true;
            for (int j = 0; j < queries; ++j) {
                mix.y[j] = bs.normalized + size_t(j) * cells;
                mix.norm_w[j] = w.norm[j];
                if (m == 1) { mix.ps = cells; mix.parts[j] = bs.proj_parts + 3 * j * cells; }
            }
            depth_mix::launch_mix(queue(), mix);
            return;
        }
        depth_mix::NormArgs norm{};
        norm.n = block_width; norm.nrows = m; norm.eps = norm_epsilon;
        norm.nj = feedback ? 3 : queries;
        if (feedback) {
            block_mix(saved, cur, w.query, queries, m, bs.mixed);
            depth_mix::CtlArgs ctl{};
            ctl.n = block_width; ctl.ntok = m; ctl.nm = 3; ctl.half = w.packed_control; ctl.z = bs.z;
            // loop_res_query gives attention and MLP messages; loop_kv_res_query gives K and V.
            constexpr int message_index[] = {0, 2, 3};
            for (int j = 0; j < 3; ++j) {
                ctl.cur[j] = bs.mixed + size_t(full ? j : 0) * cells;
                ctl.msg[j] = messages + size_t(message_index[j]) * cells;
                ctl.down[j] = w.down[j]; ctl.gain[j] = w.gain[j]; ctl.forget[j] = w.forget[j];
                ctl.y[j] = bs.controlled + size_t(j) * cells;
            }
            { ScopedProfSink control(profile(m), "feedback control"); depth_mix::launch_control(queue(), ctl); }
            if (dumping()) dump_tensor("loop_q_inp-" + std::to_string(il), bs.controlled, block_width, m);
        }
        for (int j = 0; j < norm.nj; ++j) {
            const float *x = feedback ? bs.controlled + size_t(j) * cells : cur;
            norm.j[j] = {x, block_width, w.norm[j], bs.normalized + size_t(j) * cells, block_width};
            if (m == 1) { norm.j[j].ps = cells; norm.j[j].parts = bs.proj_parts + 3 * j * cells; }
        }
        depth_mix::launch_rmsnorm(queue(), norm);
    }

    bool attention_product(int il, int m, int pos, const VisitWeights &w, const float *const (&inputs)[3],
                           const float *residual, bool boundary) {
        const bool full = il % 6 == 5;
        auto &q = queue();
        {
            ScopedProfSink projections(profile(m), "dense projection");
            const size_t cells = size_t(m) * block_width;
            const size_t stride = m == 1 ? 3 * cells : inkling_ops::projection_part_cells(m, block_width);
            if (m >= 8) {
                for (int j = 0; j < (inputs[0] == inputs[1] ? 1 : 3); ++j)
                    inkling_ops::split_projection_input(q, inputs[j], bs.proj_parts + j * stride, m, block_width);
            }
            inkling_ops::ProjectionList jobs{};
            auto add = [&](const char* key, int j, float* dst) {
                const auto name = w.prefix + key + ".weight";
                const auto& t = gg.require(name);
                const int plane = inputs[j] == inputs[0] ? 0 : j;
                const auto addr = weights.at(name);
                if (auto it = scalar_layout.find(addr); it != scalar_layout.end()) {
                    ScopedProfSink scalar(profile(m), "scalar attention projection");
                    inkling_ops::packed_scalar(q,addr,it->second,int(t.ne[1]),block_width,inputs[j],m,dst,expert_hidden);
                    return;
                }
                const auto it = expanded.find(addr);
                jobs.jobs[jobs.n++] = {addr, inputs[j], bs.proj_parts + plane * stride, dst, t.type,
                                       int(t.ne[1]), it == expanded.end() ? nullptr : it->second};
                if (m==1) {
                    const auto compact=compact_projections.find(addr);
                    if (compact!=compact_projections.end()) jobs.jobs[jobs.n-1].compact=compact->second;
                }
            };
            add("attn_q", 0, bs.q); add("attn_k", 1, bs.k); add("attn_v", 2, bs.v);
            add("attn_gate", 0, bs.gate); add("attn_rel", 0, bs.r); add("attn_sink_proj", 0, bs.sink);
            if (full) { add("attn_k_conv_proj", 1, bs.kdyn); add("attn_v_conv_proj", 2, bs.vdyn); }
            inkling_ops::project_attention(q, jobs, m, block_width);
        }
        auto &h = history[il];
        swa_relpe::PrepArgs prep{};
        prep.ntok = m; prep.pos0 = pos; prep.nh = query_heads; prep.nkvh = kv_heads; prep.ext = window;
        prep.full = full; prep.tau = bs.tau + pos; prep.Q = bs.q; prep.q_clip = w.qclip; prep.qk_clip = std::sqrt(512.0f);
        prep.Kr = bs.k; prep.Vr = bs.v; prep.dynK = bs.kdyn; prep.dynV = bs.vdyn;
        prep.k_conv = w.kconv; prep.v_conv = w.vconv; prep.kv_scale = 1.0f / std::sqrt(full ? 9.0f : 5.0f);
        prep.eps = norm_epsilon; prep.st_in = bs.conv[block_parity] + size_t(il) * conv_stride;
        prep.st_out = bs.conv[block_parity^1] + size_t(il) * conv_stride;
        prep.Kx = dumping() ? bs.kx : nullptr; prep.Vx = dumping() ? bs.vx : nullptr;
        prep.Kc = h.key; prep.Vc = h.value; prep.vld = h.stride; prep.km = h.mask;
        prep.R = bs.r; prep.Rc = bs.rc; prep.rel_clip = w.rclip; prep.rel_clip_thr = 8.0f;
        prep.rel_bias = w.bias; prep.tab = m < 16 ? bs.table : nullptr; prep.tab_live = std::min(window,pos+m);
        ScopedProfSink sink(profile(m), "attention");
        swa_relpe::launch_prep(queue(), prep);
        if (dumping()) {
            const std::string suffix = dumping() ? "-" + std::to_string(il) : std::string{};
            dump_tensor("Qcur"+suffix, bs.q, head_width, query_heads, m);
            dump_tensor("Kcur"+suffix, bs.kx, head_width, kv_heads, m);
            dump_tensor("Vcur"+suffix, bs.vx, head_width, kv_heads, m);
            dump_tensor("Rcur"+suffix, bs.rc, rel_width, query_heads, m);
        }
        swa_relpe::AttnArgs attn{};
        attn.ntok = m; attn.pos0 = pos; attn.nh = query_heads; attn.nkvh = kv_heads;
        attn.win = full ? 0 : window; attn.ext = window; attn.scale = 1.0f / std::sqrt(float(head_width));
        attn.Q = bs.q; attn.K = h.key; attn.Vt = h.value; attn.vld = h.stride; attn.km = h.mask;
        attn.tab = prep.tab; attn.Rc = bs.rc; attn.rel_bias = w.bias;
        attn.sink = bs.sink; attn.gate = bs.gate; attn.out = bs.att;
        if (full) swa_relpe::launch_attn_full<3>(queue(), attn, attn_workspace);
        else swa_relpe::launch_attn_window<3>(queue(), attn, attn_workspace);
        ScopedProfSink output(profile(m), "attention output projection");
        const auto key = w.prefix + "attn_output.weight";
        const auto& t = gg.require(key);
        if (m >= 8) inkling_ops::split_projection_input(q, bs.att, bs.proj_parts, m, query_width);
        inkling_ops::ProjectionList jobs{};
        const auto addr = weights.at(key);
        if (auto it = scalar_layout.find(addr); it != scalar_layout.end()) {
            inkling_ops::packed_scalar(q,addr,it->second,block_width,query_width,bs.att,m,bs.projected,expert_hidden);
            return false;
        }
        const auto it = expanded.find(addr);
        jobs.jobs[jobs.n++] = {addr,bs.att,bs.proj_parts,bs.projected,t.type,block_width,
                               it == expanded.end() ? nullptr : it->second};
        inkling_ops::ProjectionTail tail{};
        if (m==1 && t.type==GGML_Q8_0) {
            const auto compact=compact_projections.find(addr);
            if (compact!=compact_projections.end()) {
                jobs.jobs[0].compact=compact->second;
                const size_t off=size_t(il)*conv_stride+size_t(2*kv_width)*3;
                tail.w=w.aconv; tail.in=bs.conv[block_parity]+off; tail.state=bs.conv[block_parity^1]+off;
                tail.scale=1.0f/std::sqrt(5.0f);
                tail.y=boundary || dumping() ? bs.attn_out : nullptr;
                if (!boundary) { tail.residual=residual; tail.out=bs.ffn_in; }
            }
        }
        inkling_ops::project_attention(q,jobs,m,query_width,tail);
        return tail.w!=nullptr;
    }

    void block_convolution(int il, int m, int state_offset, const float *weights, const float *x,
                           float *convolved, const float *residual, float *out) {
        swa_relpe::ConvResArgs conv{};
        conv.ntok = m; conv.C = block_width; conv.scale = 1.0f / std::sqrt(5.0f);
        conv.st_in = bs.conv[block_parity] + size_t(il) * conv_stride;
        conv.st_out = bs.conv[block_parity^1] + size_t(il) * conv_stride;
        conv.st_off = state_offset; conv.w = weights; conv.x = x; conv.y = convolved; conv.res = residual; conv.out = out;
        ScopedProfSink sink(profile(m), "convolution");
        swa_relpe::launch_conv_residual(queue(), conv);
    }

    float *forward_blocks(float *embedding, int m, int pos) {
        const size_t cells = size_t(m) * block_width;
        num_saved = 0;
        BlockList saved, prelude, bank;
        const float *cur = embedding, *prelude_cur = nullptr, *bank_last = nullptr;
        for (int il = 0; il < applications; ++il) {
            const int p = il < 6 ? il : il < 42 ? 6 + (il - 6) % 12 : il - 24;
            const auto &w = visit_weights[p];
            const bool feedback = il >= 18 && il < 42;
            if (il == 6) { prelude = saved; prelude_cur = cur; }
            if (il == 18 || il == 30) {
                // Drop the copy of the prelude endpoint at the first core boundary.
                bank.assign(saved.begin() + prelude.size() + 1, saved.end());
                bank_last = cur; saved = prelude; cur = prelude_cur;
                if (m <= 8) prepare_decode_messages(bank, bank_last, m);
            }
            const float *messages = nullptr;
            if (feedback && m <= 8) {
                messages = bs.decode_messages + size_t((p-6)*4) * cells;
            } else if (feedback) {
                messages = bs.loop_messages;
                const size_t row = size_t(2 * (p - 6)) * block_width;
                block_mix(bank, bank_last, loop_query + row, 2, m, bs.loop_messages);
                block_mix(bank, bank_last, loop_kv_query + row, 2, m, bs.loop_messages + 2 * cells);
            }
            const float *inputs[3]{};
            attention_inputs(saved, w, cur, il % 6 == 5, messages, il, m, inputs);
            const bool boundary = p % 6 == 0;
            const bool fused = attention_product(il, m, pos, w, inputs, cur, boundary);
            if (!fused) block_convolution(il, m, 2 * kv_width, w.aconv, bs.projected, boundary || dumping() ? bs.attn_out : nullptr,
                              boundary ? nullptr : cur, boundary ? nullptr : bs.ffn_in);
            const float *ffn_input = boundary ? bs.attn_out : bs.ffn_in;
            if (boundary) saved.push_back(cur);
            const std::string suffix = dumping() ? "-" + std::to_string(il) : std::string{};
            if (dumping()) {
                if (!boundary) dump_tensor("attn_out"+suffix, bs.attn_out, block_width, m);
                dump_tensor("ffn_inp"+suffix, ffn_input, block_width, m);
            }
            auto mix = block_mix_args(saved, ffn_input, w.ffn_query, 1, m);
            if (feedback) {
                mix.out[0] = bs.mixed;
                depth_mix::launch_mix(queue(), mix);
                depth_mix::CtlArgs ctl{};
                ctl.n = block_width; ctl.ntok = m; ctl.half = w.packed_control; ctl.z = bs.z;
                ctl.cur[0] = bs.mixed; ctl.msg[0] = messages + cells; ctl.y[0] = bs.controlled;
                ctl.down[0] = w.down[3]; ctl.gain[0] = w.gain[3]; ctl.forget[0] = w.forget[3];
                { ScopedProfSink control(profile(m), "feedback control"); depth_mix::launch_control(queue(), ctl); }
                if (dumping()) dump_tensor("loop_ffn_inp"+suffix, bs.controlled, block_width, m);
                depth_mix::NormArgs norm{};
                norm.n = block_width; norm.nrows = m; norm.nj = 1; norm.eps = norm_epsilon;
                norm.j[0] = {bs.controlled, block_width, w.ffn_norm, bs.normalized, block_width};
                if (m == 1 && p < 20 && compact_nv) {
                    norm.j[0].parts = bs.proj_parts; norm.j[0].ps = block_width;
                }
                depth_mix::launch_rmsnorm(queue(), norm);
            } else {
                mix.norm = true; mix.norm_w[0] = w.ffn_norm; mix.y[0] = bs.normalized;
                if (m == 1 && p < 20 && compact_nv) {
                    mix.parts[0] = bs.proj_parts; mix.ps = block_width;
                }
                depth_mix::launch_mix(queue(), mix);
            }
            // Only the endpoint of each group of six is retained by later groups or passes.
            float *next = il % 6 == 5 ? bs.boundary[il / 6] : bs.rolling[il % 2];
            const size_t state = size_t(il)*conv_stride + 3*(2*kv_width+block_width);
            inkling_ops::compact_decode::Convolution tail{
                w.fconv,bs.conv[block_parity]+state,ffn_input,bs.conv[block_parity^1]+state,
                dumping() ? bs.ffn_out : nullptr,next};
            moe(p, bs.normalized, bs.combined, m, tail);
            if (m != 1 || p >= 20 || !compact_nv)
                block_convolution(il, m, 2 * kv_width + block_width, w.fconv, bs.combined,
                                  dumping() ? bs.ffn_out : nullptr, ffn_input, next);
            if (dumping()) {
                dump_tensor("ffn_out"+suffix, bs.ffn_out, block_width, m);
                dump_tensor("l_out"+suffix, next, block_width, m);
            }
            cur = next;
        }
        auto mix = block_mix_args(saved, cur, final_query, 1, m);
        mix.norm = true; mix.norm_w[0] = final_norm; mix.y[0] = bs.normalized;
        depth_mix::launch_mix(queue(), mix);
        if (dumping()) dump_tensor("result_norm", bs.normalized, block_width, m);
        block_parity ^= 1;
        return bs.normalized;
    }
public:
    Inkling2Graph(const std::string& path, const sycl::device& device, int ctx, int max_step = 512)
        : gg(path), dc(device, 0, true), capacity(ctx), batch(std::min(ctx, max_step)) {
        if (ctx <= 0 || ctx > gg.meta_i.at("inkling2.context_length") || batch <= 0)
            throw std::invalid_argument("Invalid Inkling context or prefill chunk");
        validate_model();
        if (!device.has(sycl::aspect::ext_intel_free_memory))
            throw std::runtime_error("Free card memory unavailable (enable ZES_ENABLE_SYSMAN=1)");
        const size_t available = device.get_info<sycl::ext::intel::info::device::free_memory>();
        if (available <= reserve_bytes) throw std::runtime_error("Insufficient free card memory");
        memory_budget = available - reserve_bytes;
        if (const char* dir = std::getenv("INK_DUMP"); dir && *dir) {
            dump_dir = dir;
            dump_index.exceptions(std::ios::badbit | std::ios::failbit);
            dump_index.open(dump_dir / "index.tsv");
            if (const char* only = std::getenv("INK_DUMP_ONLY")) {
                std::istringstream list(only);
                for (std::string prefix; std::getline(list, prefix, ',');)
                    if (!prefix.empty()) dump_prefixes.push_back(prefix);
            }
        }
        load_weights();
        init_moe();
        init_blocks(ctx, batch);
        init_mix_tables();
        staged_ids.resize(batch);
        input_ids = alloc<int32_t>(batch);
        embedding = alloc<float>(size_t(batch) * width);
        const int head_rows = want_dump("result_output") ? batch : 1;
        logits_buf = alloc<float>(size_t(padded_vocab) * head_rows);
        next_ids = alloc<int32_t>(head_rows);
        head_part_ids = alloc<int32_t>(size_t(head_rows) * 64);
        load_prefill_operands();
        load_nv_raw_scales();
        load_decode_operands();
        if (b70_prof_enabled())
            std::fprintf(stderr, "[inkling2] NVFP4 %s, VRAM allocated %zu, free %zu, reserve %zu bytes\n",
                         compact_nv ? "compact" : "NVT", dc.total_vram_bytes,
                         size_t(dc.dev.get_info<sycl::ext::intel::info::device::free_memory>()), reserve_bytes);
        dc.q.wait_and_throw();
    }

    ~Inkling2Graph() override {
        decode_prof.report(stderr);
        prefill_prof.report(stderr);
    }

    const sycl::context& context() const { return dc.ctx; }
    int max_prefill_chunk() const override { return batch; }
    int current_pos() const override { return position; }
    size_t total_vram_bytes() const override { return dc.total_vram_bytes; }

    void reset() override {
        dc.q.wait_and_throw();
        usable = false;
        reset_blocks();
        dc.q.wait_and_throw();
        position = 0;
        last_logits = nullptr;
        usable = true;
    }

    int32_t forward_chunk(const int32_t* tokens, int m, bool compute_logits) override {
        if (!usable) throw std::logic_error("Reset Inkling2Graph after a failed forward");
        if (!tokens || m < 1 || m > batch || m > capacity - position)
            throw std::invalid_argument("Invalid Inkling token count or context overflow");
        for (int i = 0; i < m; ++i)
            if (tokens[i] < 0 || tokens[i] >= vocab) throw std::out_of_range("Inkling token ID");
        usable = false;
        last_logits = nullptr;
        auto* prof = profile(m);
        ScopedProfSink sink(prof, "depth mix and controls");
        const auto start = prof->on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        std::copy_n(tokens, m, staged_ids.data());
        dc.q.memcpy(input_ids, staged_ids.data(), size_t(m) * sizeof(*tokens));
        inkling_ops::embedding_q8(dc.q, weights.at("token_embd.weight"), input_ids, m, width, embedding);
        depth_mix::NormArgs a{};
        a.nj = 1; a.nrows = m; a.n = width; a.eps = norm_epsilon;
        a.j[0] = {embedding, width, weight_f32("token_embd_norm.weight"), embedding, width};
        depth_mix::launch_rmsnorm(dc.q, a);
        float* final = forward_blocks(embedding, m, position);
        int32_t next = -1;
        if (compute_logits || want_dump("result_output")) {
            ScopedProfSink head(prof, "output head");
            const int rows = want_dump("result_output") ? m : 1;
            inkling_ops::output_q6(dc.q, reinterpret_cast<const uint32_t*>(weights.at("output.weight")), padded_vocab, width,
                                   final + size_t(m - rows) * width, rows, logits_buf);
            inkling_ops::softcap_argmax(dc.q, logits_buf, rows, padded_vocab, vocab, 30.0f, next_ids, head_part_ids);
            dump_tensor("result_output", logits_buf, vocab, rows, 1, 1, padded_vocab);
            last_logits = logits_buf + size_t(rows - 1) * padded_vocab;
            dc.q.memcpy(&next, next_ids + rows - 1, sizeof(next));
        }
        dc.q.wait_and_throw();
        if (prof->on)
            prof->collect(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(), m);
        position += m;
        usable = true;
        return compute_logits ? next : -1;
    }

    // The parity driver uses this only when recording all greedy logit rows.
    std::vector<float> read_last_logits() {
        if (!usable || !last_logits) throw std::logic_error("No completed Inkling head");
        std::vector<float> row(vocab);
        dc.q.memcpy(row.data(), last_logits, row.size() * sizeof(float));
        dc.q.wait_and_throw();
        return row;
    }
};

} // namespace b70
