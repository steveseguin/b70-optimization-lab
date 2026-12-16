// g++ -std=c++20 -Iarcane/include/runtime -DB70_SHARED_HOST_ONLY -O2 -Wall -Wextra -Werror -ffp-contract=off
// Optional icpx -fsycl -fsycl-host-only -DW21S_IQ_HOST with the engine include paths
// also runs the production IQ2_XXS lane dots on CPU. No queues or device queries.
#ifdef W21S_IQ_HOST
#include "../src/models/deepseek41_moe_hits.hpp"
#elif !defined(B70_SHARED_HOST_ONLY)
#define B70_SHARED_HOST_ONLY 1
#endif
#include "../src/models/deepseek41_dspark_core.hpp"
#include "../include/runtime/dsv41_ep.hpp"

#include <cstdio>
#include <sys/mman.h>

namespace {
namespace ds = b70::dsv41_dspark;
namespace ep = b70::dsv41_ep;
constexpr auto mre_path = "/mnt/fast-ai/llm-models/MicaQuant-DeepSeek-V4.1-Flash-1214-DSpark-MRE/"
                          "DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf";

void check(bool ok, const char* label) {
    if (!ok) throw std::runtime_error(label);
}

int rejected = 0;
template<class F>
void reject(const char* reason, F f) {
    try { f(); }
    catch (const std::exception& e) {
        if (std::string_view(e.what()).find(reason) == std::string_view::npos) throw;
        ++rejected;
        return;
    }
    throw std::runtime_error(std::string("expected rejection for ") + reason);
}

// Encode independently of the parser's type table. Reserve virtual address space
// for the payload and commit only the header, even for the 8.5 GB BF16 case.
struct Fixture {
    std::vector<uint8_t> header;
    uint64_t payload = 0;
    size_t swa = 0;
    struct Fields { size_t dims, type, offset; };
    std::unordered_map<std::string, Fields> fields;

    template<class T> size_t put(T v) {
        const size_t pos = header.size();
        header.resize(pos + sizeof(v));
        std::memcpy(header.data() + pos, &v, sizeof(v));
        return pos;
    }
    void str(const std::string& s) {
        put<uint64_t>(s.size());
        header.insert(header.end(), s.begin(), s.end());
    }
    void tensor(const std::string& name, uint32_t type, std::initializer_list<uint64_t> ne) {
        str(name);
        put<uint32_t>(ne.size());
        const size_t dims = header.size();
        uint64_t n = 1;
        for (auto d : ne) {
            n *= d;
            put(d);
        }
        fields[name] = {dims, put(type), put(payload)};
        switch (type) {
            case 0: n *= 4; break;
            case 8: n = n / 32 * 34; break;
            case 14: n = n / 256 * 210; break;
            case 16: n = n / 256 * 66; break;
            case 30: n *= 2; break;
            case 39: n = n / 32 * 17; break;
            default: throw std::logic_error("bad fixture type");
        }
        payload += (n + 31) / 32 * 32;
    }

    explicit Fixture(uint32_t dense) {
        const bool mre = dense == 14;
        const uint32_t expert = mre ? 16 : 39, small = mre ? 8 : dense;
        const uint64_t nk = mre ? 56 : (dense == 30 ? 54 : 57);
        put<uint32_t>(0x46554747);
        put<uint32_t>(3);
        put<uint64_t>(78);
        put(nk);
        uint64_t count = 0;
        auto key = [&](const std::string& name, uint32_t type) { str(name); put(type); ++count; };
        auto integer = [&](const std::string& name, uint32_t v) { key(name, 4); return put(v); };
        key("general.architecture", 8); str("dflash");
        integer("general.file_type", mre ? 19 : (dense == 30 ? 32 : 7));
        integer("dflash.block_count", 3);
        integer("dflash.embedding_length", 5120);
        integer("dflash.feed_forward_length", 2304);
        integer("dflash.expert_count", 128);
        integer("dflash.expert_used_count", 3);
        integer("dflash.expert_feed_forward_length", 2304);
        integer("dflash.expert_shared_count", 1);
        integer("dflash.block_size", 5);
        swa = integer("dflash.attention.sliding_window", 128);
        integer("tokenizer.ggml.mask_token_id", 128799);
        key("dflash.expert_weights_scale", 6); put(1.5f);
        key("dflash.sample_from_anchor", 7); put<uint8_t>(1);
        key("dflash.has_confidence_head", 7); put<uint8_t>(1);
        key("dflash.target_layers", 9); put<uint32_t>(5); put<uint64_t>(3);
        for (int i : {37, 38, 39}) put<int32_t>(i);
        key("tokenizer.ggml.tokens", 9); put<uint32_t>(8); put<uint64_t>(129280);
        header.resize(header.size() + 129280 * 8);  // empty strings
        while (count < nk) integer("padding." + std::to_string(count), 0);
        for (int b = 0; b < 3; ++b) {
            const auto p = "blk." + std::to_string(b) + ".";
            tensor(p + "ffn_gate_exps.weight", expert, {5120, 2304, 128});
            tensor(p + "ffn_up_exps.weight", expert, {5120, 2304, 128});
            tensor(p + "ffn_down_exps.weight", expert, {2304, 5120, 128});
            tensor(p + "attn_q_a.weight", small, {5120, 1280});
            tensor(p + "attn_q_b.weight", dense, {1280, 32768});
            tensor(p + "attn_kv.weight", small, {5120, 512});
            tensor(p + "attn_output_a.weight", dense, {4096, 8192});
            tensor(p + "attn_output_b.weight", dense, {8192, 5120});
            tensor(p + "ffn_gate_shexp.weight", dense, {5120, 2304});
            tensor(p + "ffn_up_shexp.weight", dense, {5120, 2304});
            tensor(p + "ffn_down_shexp.weight", small, {2304, 5120});
            tensor(p + "attn_norm.weight", 0, {5120});
            tensor(p + "attn_sinks.weight", 0, {64});
            tensor(p + "attn_q_a_norm.weight", 0, {1280});
            tensor(p + "attn_kv_a_norm.weight", 0, {512});
            for (auto part : {"hc_ffn_", "hc_attn_"}) {
                tensor(p + part + "fn.weight", 0, {20480, 24});
                tensor(p + part + "base.weight", 0, {24});
                tensor(p + part + "scale.weight", 0, {3});
            }
            tensor(p + "ffn_norm.weight", 0, {5120});
            tensor(p + "ffn_gate_inp.weight", 0, {5120, 128});
            tensor(p + "exp_probs_b.bias", 0, {128});
        }
        tensor("fc.weight", dense, {15360, 5120});
        tensor("conf_proj.weight", 0, {5376, 1});
        tensor("markov_w1.weight", 30, {256, 129280});
        tensor("markov_w2.weight", 30, {256, 129280});
        tensor("enc.output_norm.weight", 0, {5120});
        tensor("output_norm.weight", 0, {5120});
        header.resize((header.size() + 31) / 32 * 32);
    }

    ds::DsparkHeader parse(size_t truncate = 0) const {
        const size_t n = header.size() + payload - truncate;
        void* p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) throw std::bad_alloc();
        struct Mapping { void* ptr; size_t len; ~Mapping() { munmap(ptr, len); } } mapping{p, n};
        std::memcpy(p, header.data(), std::min(n, header.size()));
        return ds::DsparkHeader::parse_bytes(static_cast<const uint8_t*>(p), n);
    }
    template<class T> void corrupt(size_t pos, T value, const char* reason) {
        T old;
        std::memcpy(&old, header.data() + pos, sizeof(old));
        std::memcpy(header.data() + pos, &value, sizeof(value));
        reject(reason, [&] { parse(); });
        std::memcpy(header.data() + pos, &old, sizeof(old));
    }
};

void check_plan(const ds::DsparkHeader& h, uint32_t dense) {
    const bool mre = dense == 14;
    const auto plan = ds::build_dspark_plan(h);
    check(h.tensors.size() == 78 && h.count_f32 == 42 && h.count_bf16 == (dense == 30 ? 27 : 2) &&
          h.count_iq2_xxs == (mre ? 9 : 0) && h.count_mxfp4 == (mre ? 0 : 9) &&
          h.count_q6_k == (mre ? 16 : 0) && h.count_q8_0 == (mre ? 9 : (dense == 8 ? 25 : 0)), "type counts");
    check(plan.expert_type == (mre ? 16u : 39u) && plan.expert_bytes == (mre ? 3041280u : 6266880u), "stride");
    check(h.tensor("blk.2.ffn_down_exps.weight").row_bytes == (mre ? 594u : 1224u), "down row");
    check(h.tensor("blk.1.ffn_up_exps.weight").row_bytes == (mre ? 1320u : 2720u), "up row");
    if (mre) check(h.tensor("fc.weight").row_bytes == 12600 && h.tensor("blk.2.attn_q_b.weight").row_bytes == 1050,
                   "Q6_K rows");
    uint64_t end = 0, total = 0;
    for (int r = 0; r < 6; ++r) {
        const auto& slice = plan.ranks[r];
        check(slice.count == (r < 2 ? 22 : 21) && slice.offset == end &&
              slice.bytes == slice.count * plan.expert_bytes, "rank bounds");
        end += slice.bytes;
    }
    for (const auto& t : h.tensors) {
        total += t.nbytes;
        if (t.type == plan.expert_type) check(t.nbytes == end, "bank coverage");
    }
    check(total == plan.owner_bytes + 9 * end, "weight accounting");
    std::printf("PASS %s dense=%u expert=%u owner=%llu routed/rank=%llu or %llu bytes\n",
                h.path.filename().string().c_str(), dense, plan.expert_type, (unsigned long long)plan.owner_bytes,
                (unsigned long long)(9 * plan.ranks[0].bytes), (unsigned long long)(9 * plan.ranks[5].bytes));
}

void negatives() {
    Fixture f(14);
    const auto gate = f.fields.at("blk.0.ffn_gate_exps.weight"), fc = f.fields.at("fc.weight");
    f.corrupt(16, uint64_t{19}, "KVs");
    f.corrupt(16, uint64_t{10001}, "KVs");
    f.corrupt(f.swa, 64u, "sliding_window");
    f.corrupt(gate.type, 99u, "unexpected type");
    f.corrupt(fc.type, 99u, "unexpected type");
    f.corrupt(fc.type, 16u, "tensor count");
    f.corrupt(f.fields.at("blk.0.attn_kv.weight").type, 14u, "dense type");
    f.corrupt(gate.dims, uint64_t{5119}, "block size");
    f.corrupt(fc.dims, uint64_t{15359}, "block size");
    f.corrupt(gate.dims + 16, uint64_t{127}, "expert bank");
    f.corrupt(fc.dims + 8, uint64_t{5119}, "shape");
    f.corrupt(f.fields.at("blk.0.attn_sinks.weight").dims, uint64_t{63}, "shape");
    f.corrupt(gate.dims + 8, uint64_t{1} << 62, "overflow");
    f.corrupt(gate.offset, uint64_t{1}, "misaligned");
    f.corrupt(fc.offset, uint64_t{0}, "overlaps");
    f.corrupt(fc.offset, UINT64_MAX - 31, "past end");
    reject("past end", [&] { f.parse(1); });
    reject("past end", [&] { f.parse(f.payload + 100); });
    Fixture legacy(8);
    legacy.corrupt(legacy.fields.at("blk.2.ffn_up_exps.weight").type, 16u, "shape");
    legacy.corrupt(legacy.fields.at("fc.weight").type, 14u, "dense type");
    for (uint32_t type : {14u, 16u}) {
        const size_t block = type == 14 ? 210 : 66;
        std::vector<uint8_t> data(2 * block, 0xff);
        const size_t high = type == 14 ? 209 : 1;
        data[high] = data[block + high] = 0xfb;
        ds::validate_mre_scales(type, data.data(), data.size(), "test");
        reject("range", [&] { ds::validate_mre_scales(type, data.data(), data.size() - 1, "test"); });
        data[block + high] = 0x7c;
        reject("nonfinite", [&] { ds::validate_mre_scales(type, data.data(), data.size(), "test"); });
    }
    std::printf("PASS %d corrupt headers, payloads and scales rejected\n", rejected);
}

void routes() {
    for (int m = 1; m <= 5; ++m) {
        for (int r = 0; r < 6; ++r) {
            int32_t ids[15]{};
            float w[15]{};
            for (int i = 0; i < 3 * m; ++i) {
                ids[i] = ds::rank_expert_begin(r + 1) - 1 - i % 3;
                w[i] = float(i + 1) / 16;
            }
            const auto plan = ep::build_dspark_ep6_route_plan(ids, w, m);
            const auto& hits = plan.rank_hits[r];
            check(int(hits.size()) == 3 * m, "hit capacity");
            for (int i = 0; i < 3 * m; ++i)
                check(hits[i].token_idx == i / 3 && hits[i].local_expert == ds::local_expert_index(ids[i]) &&
                      hits[i].weight == w[i], "host routing");
        }
    }
    std::puts("PASS EP6 M=1..5, repeated experts and up to 15 hits on each rank");
}

#ifdef W21S_IQ_HOST
// The reference reads individual grid bytes and the sign table. Production
// visits pairs of grids per lane and computes the eighth sign by parity.
size_t dot_checks = 0;
void check_dots(const uint8_t* row, int K) {
    using namespace b70;
    const auto& lut = iquant_detail::host_lut();
    std::vector<float> inputs(5 * K);
    float expected[5][16]{};
    for (int m = 0; m < 5; ++m) {
        float* x = inputs.data() + m * K;
        for (int k = 0; k < K; ++k) x[k] = float((k * 37 + m * 13) % 251 - 125) / 97.0f;
        for (int lane = 0; lane < 16; ++lane) {
            float ref = 0, got = 0;
            const dsv41_hits_detail::SingleDot<GGML_IQ2_XXS> dot{&lut, lut.iq2xxs, lane, x};
            for (int b = 0; b < K / 256; ++b) {
                const uint8_t* p = row + b * 66;
                dot(p, b * 256, got);
                const float d = float(std::bit_cast<_Float16>(uint16_t(p[0] | (p[1] << 8))));
                for (int i = lane * 16; i < lane * 16 + 16; ++i) {
                    const auto* group = p + 2 + i / 32 * 8;
                    uint32_t bits;
                    std::memcpy(&bits, group + 4, 4);
                    const int g = i / 8 % 4;
                    const auto sign = iquant_detail::ksigns_iq2xs[(bits >> (7 * g)) & 127];
                    const uint64_t grid = iquant_detail::iq2xxs_grid[group[g]];
                    int q = int((grid >> (8 * (i % 8))) & 255);
                    if ((sign >> (i % 8)) & 1) q = -q;
                    const float w = d * float(2 * (bits >> 28) + 1) * 0.125f * float(q);
                    ref = std::fma(w, x[b * 256 + i], ref);
                }
                check(std::bit_cast<uint32_t>(ref) == std::bit_cast<uint32_t>(got), "IQ2_XXS lane dot mismatch");
                ++dot_checks;
            }
            expected[m][lane] = ref;
        }
    }
    // Host-planned duplicate experts use groups of up to four hits. A fifth starts a new group.
    for (int count : {2, 3, 4}) {
        dsv41_hits_detail::dispatch_max_cnt(count, [&]<int C>() {
            for (int lane = 0; lane < 16; ++lane) {
                float got[4]{};
                for (int b = 0; b < K / 256; ++b) {
                    const float* x = inputs.data() + b * 256 + lane * 16;
                    const dsv41_hits_detail::GroupDot<GGML_IQ2_XXS, C> dot{
                        &lut, lut.iq2xxs, lane, x, x + K, x + 2 * K, x + 3 * K};
                    dot(row + b * 66, b * 256, got[0], got[1], got[2], got[3]);
                }
                for (int m = 0; m < count; ++m) {
                    check(std::bit_cast<uint32_t>(expected[m][lane]) == std::bit_cast<uint32_t>(got[m]),
                          "IQ2_XXS grouped lane dot mismatch");
                    ++dot_checks;
                }
            }
        });
    }
}
#endif

void real_mre() {
    if (!std::filesystem::exists(mre_path)) {
        std::printf("SKIPPED absent %s\n", mre_path);
        return;
    }
    ds::DsparkWeights weights(mre_path);
    const auto& h = weights.header();
    check(h.version == 3 && h.n_kv == 56 && h.file_size == 4139505728ull && h.data_start == 5264448,
          "MRE file identity");
    check_plan(h, 14);
    const auto plan = ds::build_dspark_plan(h);
    size_t rows = 0;
    for (const auto& t : h.tensors) {
        if (t.type != 16 && t.type != 14) continue;
        std::vector<uint8_t> row(t.row_bytes);
        auto sample = [&](uint64_t i) {
            weights.read_rows(t, i, 1, row.data(), row.size());
            ds::validate_mre_scales(t.type, row.data(), row.size(), t.name);
#ifdef W21S_IQ_HOST
            if (t.type == 16) check_dots(row.data(), int(t.ne[0]));
#endif
            ++rows;
        };
        if (t.type == 16) {
            for (const auto& slice : plan.ranks) {
                sample(slice.offset / t.row_bytes);
                sample((slice.offset + slice.bytes) / t.row_bytes - 1);
            }
        } else {
            sample(0);
            sample(t.n_rows - 1);
        }
        reject("outside", [&] { weights.read_rows(t, t.n_rows, 1, row.data(), row.size()); });
        reject("too small", [&] { weights.read_rows(t, 0, 1, row.data(), row.size() - 1); });
    }
    const auto& t = h.tensor("blk.2.ffn_down_exps.weight");
    std::vector<uint8_t> last(plan.expert_bytes), row(t.row_bytes);
    weights.read_expert_slice(t, 127, last.data(), last.size());
    weights.read_rows(t, t.n_rows - 1, 1, row.data(), row.size());
    check(std::equal(row.begin(), row.end(), last.end() - row.size()), "last expert end");
    reject("out of range", [&] { weights.read_expert_slice(t, 128, last.data(), last.size()); });
    reject("too small", [&] { weights.read_expert_slice(t, 0, last.data(), last.size() - 1); });
    reject("outside", [&] { weights.read_tensor_bytes(t, UINT64_MAX, row.data(), 1); });
    std::printf("PASS real MRE %zu boundary rows, last expert and bounded reads\n", rows);
}

} // namespace

int main() {
    try {
        for (uint32_t dense : {14u, 30u, 8u}) check_plan(Fixture(dense).parse(), dense);
        negatives();
        routes();
#ifdef W21S_IQ_HOST
        for (int K : {5120, 2304}) {
            std::vector<uint8_t> row(K / 256 * 66);
            for (size_t i = 0; i < row.size(); ++i) row[i] = uint8_t(i * 53 + 11);
            for (size_t i = 1; i < row.size(); i += 66) row[i] = 0x31;
            check_dots(row.data(), K);
        }
#endif
        real_mre();
#ifdef W21S_IQ_HOST
        std::printf("PASS %zu IQ2_XXS CPU lane accumulators bit-exact\n", dot_checks);
#endif
        std::printf("PASS Wave-21S DSpark-MRE CPU (%d rejections)\n", rejected);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
}
