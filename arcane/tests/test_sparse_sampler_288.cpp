// Wave-20D, issue #288. Standalone, no model. See test_sparse_sampler_288.py for builds.
#include "../include/kernels/sampling/xe2_sampler.hpp"
#include "../include/runtime/sampler_plan_config.hpp"
#include "../include/kernels/sampling/json_schema_mask.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sparse288 {
namespace S = b70::sampler;
namespace J = b70::json_schema;
using std::vector;
constexpr uint32_t V = 248320;
constexpr float inf = std::numeric_limits<float>::infinity();
constexpr float qnan = std::numeric_limits<float>::quiet_NaN();
constexpr uint64_t position = 0xFFFFFEE844ULL;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Only accept bitsets. Each global ID occurs once, even for repeated enables.
void extract(std::span<const uint32_t> words, uint32_t base, uint32_t bits, vector<uint32_t>& ids) {
    for (uint32_t w = 0; w < words.size(); ++w) {
        for (uint32_t x = words[w]; x; x &= x - 1) {
            const uint32_t i = 32 * w + std::countr_zero(x);
            if (i < bits) ids.push_back(base + i);
        }
    }
}

S::SamplingParams params(unsigned mode, unsigned fixture) {
    S::SamplingParams p;
    p.temperature = mode == 0 ? 0.f : .84f;
    p.seed = uint64_t(fixture) * 0x41b7ef4674ULL + 59;
    if (mode == 2 || mode == 4) p.min_p = .14f;
    if (mode >= 3) p.top_p = .83f;
    if (mode >= 4) p.top_k = mode == 5 ? 660 : 5;
    return p;
}

void penalize(float* row, uint32_t size, uint32_t offset, const vector<int32_t>& history,
              const S::SamplingParams& p) {
    S::apply_rep_penalty_and_ban_cpu(row, size, offset, history.data(), int32_t(history.size()),
        p.repetition_last_n, nullptr, 0, p.banned_tokens, p.n_banned, p.repetition_penalty);
}

struct Record { uint32_t id; float logit; };
static_assert(sizeof(Record) == 8);

// Scalar shards retain the global ID for ties, penalties and Philox, even after a shuffle.
vector<S::ShardView> compact(std::span<Record> records, const vector<int32_t>& history,
                             const S::SamplingParams& p) {
    vector<S::ShardView> shards;
    shards.reserve(records.size());
    for (auto& [id, logit] : records) {
        penalize(&logit, 1, id, history, p);
        shards.push_back({&logit, 1, id});
    }
    return shards;
}

struct Counts {
    unsigned comparisons = 0, dead_singletons = 0, failures = 0;
    std::array<unsigned, 6> paths{};
};

// Adapted from the pinned mask_probe in github.com/steveseguin/b70-optimization-lab/issues/288.
void cpu_case(uint32_t v, unsigned n, unsigned f, Counts& counts) {
    std::mt19937 rng(2701 + f + 100 * v + n);
    const uint32_t base = f % 3 == 0 ? 0 : f % 3 == 1 ? 3 : v / 9;
    const uint32_t bits = v - base - f % 4;
    vector<float> raw(v);
    for (float& x : raw) {
        const unsigned u = rng() % 42;
        x = u == 0 ? -inf : u == 1 ? inf : u == 2 ? qnan : u == 3 ? -0.f : float(int(u) - 19) * .25f;
    }
    vector<uint32_t> ids(bits);
    std::iota(ids.begin(), ids.end(), base);
    std::shuffle(ids.begin(), ids.end(), rng);
    ids.resize(n);
    std::sort(ids.begin(), ids.end());
    if (n == 1 && f % 2 == 0) raw[ids.front()] = qnan;
    J::Mask global(S::mask_words(bits));
    vector<int32_t> history;
    for (auto id : ids) {
        J::enable(global, id - base);
        if (history.size() < 8) history.push_back(int32_t(id));
    }
    if (n) history.push_back(history.front());
    vector<int32_t> bans;
    if (n && f % 5 == 0) bans.push_back(int32_t(ids.front()));
    S::SamplingParams penalty;
    penalty.repetition_penalty = f % 2 ? 1.2f : 1.f;
    penalty.repetition_last_n = f % 2 ? 4 : -1;
    penalty.banned_tokens = bans.data();
    penalty.n_banned = int32_t(bans.size());

    for (uint32_t tp : {1u, 2u, 4u}) {
        auto dense = raw;
        vector<S::ShardView> full;
        vector<uint32_t> extracted;
        if (f % 2 == 0) extract(global, base, bits, extracted);
        for (uint32_t r = 0; r < tp; ++r) {
            const uint32_t lo = v * r / tp, hi = v * (r + 1) / tp;
            float* row = dense.data() + lo;
            penalize(row, hi - lo, lo, history, penalty);
            if (f % 2 == 0) {
                S::apply_allowed_mask_cpu(row, hi - lo, lo, global.data(), base, bits);
            } else {
                J::Mask local(S::mask_words(hi - lo));
                for (auto id : ids) if (lo <= id && id < hi) J::enable(local, id - lo);
                S::apply_allowed_mask_cpu(row, hi - lo, lo, local.data(), lo, hi - lo);
                extract(local, lo, hi - lo, extracted);
            }
            full.push_back({row, hi - lo, lo});
        }
        require(extracted == ids, "mask extraction changed IDs");
        vector<Record> picked;
        for (auto id : extracted) picked.push_back({id, raw[id]});
        auto sparse = compact(picked, history, penalty);
        if (f % 2) std::reverse(sparse.begin(), sparse.end());
        else std::shuffle(sparse.begin(), sparse.end(), rng);
        for (unsigned mode = 0; mode < (v == V ? 5u : 6u); ++mode) {
            const auto p = params(mode, f);
            const bool force = mode == 5;
            const auto k = force ? 8u : S::kMaxCand;
            S::SampleTrace a, b;
            const auto x = S::sample_tp_reference(full, p, position + f, k, &a, force);
            const auto y = S::sample_tp_reference(sparse, p, position + f, k, &b, force);
            ++counts.comparisons;
            ++counts.paths[unsigned(a.path)];
            const bool dead = n == 1 && (!bans.empty() || !S::finite_f(raw[ids.front()]));
            if (dead) ++counts.dead_singletons;
            if (x != y || a.path != b.path || a.kept_n != b.kept_n || a.bisect_iters != b.bisect_iters ||
                (!n && x != S::kNoToken) || (n == 1 && x != (dead ? S::kNoToken : ids.front()))) {
                if (++counts.failures <= 10)
                    std::cerr << "CPU mismatch V=" << v << " N=" << n << " TP=" << tp << " fixture=" << f
                              << " mode=" << mode << " dense=" << x << " sparse=" << y << '\n';
            }
        }
    }
}

void cpu() {
    Counts c;
    for (auto v : {521u, V})
        for (unsigned f = 0; f < (v == V ? 6u : 40u); ++f)
            for (unsigned n : {0, 1, 2, 4, 8, 16, 32, 64, 128, 256}) cpu_case(v, n, f, c);
    std::cout << "CPU comparisons=" << c.comparisons << " failures=" << c.failures
              << " dead_singletons=" << c.dead_singletons << " paths";
    for (auto hits : c.paths) std::cout << ' ' << hits;
    std::cout << '\n';
    require(c.comparisons >= 7740 && !c.failures && c.dead_singletons &&
            std::all_of(c.paths.begin(), c.paths.end(), [](auto n) { return n > 0; }), "CPU parity failed");
}

template<class T>
T percentile(const vector<T>& sorted, size_t percent) {
    return sorted.at((sorted.size() * percent + 99) / 100 - 1);
}

void histogram() {
    // Byte fallback + stop overlays as in test_json_schema_mask_unit.py. Greedily
    // match the synthetic merges before falling back to a single byte.
    vector<std::string> pieces;
    pieces.reserve(V);
    for (int i = 0; i < 256; ++i) pieces.emplace_back(1, char(i));
    pieces.insert(pieces.end(), {"<|eos|>", "<|eot|>", "{\"", "\":", "\",\"", ",\"", "\":\"",
        "\":{", "\"}", "}}", "[]", "true", "false", "null", "name", "arguments", "search", "_flights",
        "origin", "destination", "departure", "return", "cabin", "economy", "business", "passengers",
        "YYZ", "LHR", "label", "reasoning", "billing", "travel", "confidence", "status", "items",
        "ok", "The", " the", " is", " a", " flight", " ticket", " invoice", " late", " paid", "2027"});
    for (int i = 0; i < 1000; ++i)
        pieces.push_back(std::to_string(1000 + i).substr(1));
    const vector<std::string> merges(pieces.begin() + 258, pieces.end());
    while (pieces.size() < V) {
        const auto i = pieces.size();
        pieces.emplace_back(i % 2 ? "word" : " word");
        pieces.back() += std::to_string(i);
    }
    const J::Vocabulary vocab(std::move(pieces), 256, 257);
    auto walk = [&](const char* name, J::Schema schema, std::initializer_list<std::string_view> docs) {
        J::Engine engine(vocab, std::move(schema));
        vector<uint32_t> counts;
        for (auto text : docs) {
            engine.reset();
            while (!text.empty()) {
                uint32_t token = static_cast<unsigned char>(text.front());
                size_t len = 1;
                for (size_t j = 0; j < merges.size(); ++j) {
                    if (merges[j].size() > len && text.starts_with(merges[j])) {
                        len = merges[j].size();
                        token = uint32_t(j + 258);
                    }
                }
                const auto& mask = engine.allowed_mask();
                uint32_t allowed = 0;
                for (auto word : mask) allowed += std::popcount(word);
                counts.push_back(allowed);
                require(J::allows(mask, token) && engine.step(token), "invalid histogram step");
                text.remove_prefix(len);
            }
            require(engine.accepting() && J::allows(engine.allowed_mask(), 256) && engine.step(256)
                    && engine.stopped(), "invalid histogram document");
        }
        std::cout << "allowed_count schema=" << name;
        for (auto n : counts) std::cout << ' ' << n;
        std::sort(counts.begin(), counts.end());
        std::cout << "\nHIST schema=" << name << " steps=" << counts.size();
        for (auto limit : {2u, 8u, 32u, 128u, 256u}) {
            const auto end = std::upper_bound(counts.begin(), counts.end(), limit);
            std::cout << " <=" << limit << '=' << (end - counts.begin());
        }
        std::cout << " >256=" << (counts.end() - std::upper_bound(counts.begin(), counts.end(), 256u))
                  << " p50=" << percentile(counts, 50) << " p95=" << percentile(counts, 95)
                  << " min=" << counts.front() << " max=" << counts.back() << '\n';
    };
    std::cout << "Synthetic vocabulary V=" << vocab.size() << " (emitted tokens only, excluding stop)\n";
    walk("json_object", J::Schema::json_object(), {
        R"({"status":"ok","items":[1,2,3],"paid":true,"note":null})",
        R"({"flight":{"origin":"YYZ","late":false},"price":362.75})"});
    walk("search_flights", J::Schema::compile(R"({
        "type":"object","additionalProperties":false,"required":["name","arguments"],
        "properties":{"name":{"const":"search_flights"},"arguments":{
            "type":"object","additionalProperties":false,
            "required":["origin","destination","departure","return","cabin","passengers"],
            "properties":{"origin":{"type":"string"},"destination":{"type":"string"},
                "departure":{"type":"string"},"return":{"type":"string"},
                "cabin":{"enum":["economy","business","first"]},"passengers":{"type":"integer"}}}}})"), {
        R"({"name":"search_flights","arguments":{"origin":"YYZ","destination":"LHR","departure":"2027-04-03","return":"2027-04-10","cabin":"economy","passengers":2}})",
        R"({"name":"search_flights","arguments":{"origin":"LHR","destination":"YYZ","departure":"2027-06-21","return":"2027-06-28","cabin":"business","passengers":1}})"});
    walk("classification", J::Schema::compile(R"({
        "type":"object","additionalProperties":false,"required":["label","confidence","reasoning"],
        "properties":{"label":{"enum":["billing","travel","other"]},
            "confidence":{"type":"number"},"reasoning":{"type":"string"}}})"), {
        R"({"label":"billing","confidence":0.98,"reasoning":"The invoice is paid twice."})",
        R"({"label":"travel","confidence":0.91,"reasoning":"The flight is late."})"});
}

#ifndef B70_SHARED_HOST_ONLY
// One physical device. Both arms use the same [rank][row][local_id] layout.
struct SparseGatherLogitsKernel {
    const float* logits;
    const uint32_t* ids;
    Record* out;
    uint32_t batch, local_v, n;

    auto get(S::syclex::properties_tag) const {
        return S::syclex::properties{S::intelex::grf_size<128>, S::syclex::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> item) const {
        const uint32_t i = item.get_global_linear_id();
        if (i >= batch * n) return;
        const uint32_t id = ids[i], rank = id / local_v, row = i / n;
        out[i] = {id, logits[(rank * batch + row) * local_v + id % local_v]};
    }
};

using Clock = std::chrono::steady_clock;
double us(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

double device_us(const sycl::event& event) {
    const auto start = event.get_profiling_info<sycl::info::event_profiling::command_start>();
    const auto end = event.get_profiling_info<sycl::info::event_profiling::command_end>();
    return double(end - start) / 1000.;
}

constexpr unsigned trials = 21;
constexpr const char* modes[] = {"greedy", "gumbel", "min_p_rep", "top_p", "top_k_p_min_rep_ban"};

size_t gpu_case(sycl::queue& q, uint32_t batch, uint32_t tp, uint32_t n) {
    const uint32_t local_v = V / tp, words = S::mask_words(V), count = batch * n;
    vector<float> raw(batch * V, 100.f); // disallowed logits would dominate
    vector<uint32_t> masks(batch * words), ids, dense(batch), sparse(batch);
    vector<vector<int32_t>> history(batch);
    vector<uint64_t> pos(batch);
    vector<Record> records(count), check(count);
    ids.reserve(count);
    for (uint32_t m = 0; m < batch; ++m) {
        pos[m] = position + m * 173;
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t id = (V - 1 - m * 17011 + j * 7919) % V;
            J::enable(masks, m * V + id);
            float x = float(int((j * 37 + m) % 21) - 10) * .25f;
            if (j == 0) x = m == 1 ? qnan : m == 2 ? inf : m == 3 ? -inf : 3.25f;
            if (j == 2) x = -0.f;
            raw[(id / local_v * batch + m) * local_v + id % local_v] = x;
            if (j < 5) history[m].push_back(int32_t(id));
        }
        if (n) history[m].push_back(history[m].front());
    }
    const int32_t bans[] = {int32_t(V - 1), int32_t(V - 1)};
    S::SamplerDevBuf<float> source(q, raw.size()), work(q, raw.size());
    S::SamplerDevBuf<uint32_t> d_masks(q, masks.size()), d_ids(q, count);
    S::SamplerDevBuf<Record> d_records(q, count);
    vector<S::RankLogits> ranks;
    for (uint32_t r = 0; r < tp; ++r)
        ranks.push_back({&q, work.p + r * batch * local_v, local_v, r * local_v});
    S::SamplerScratch scratch;
    q.memcpy(source.p, raw.data(), raw.size() * sizeof(float)).wait_and_throw();
    auto gather = [&](const float* logits) {
        return q.parallel_for(sycl::nd_range<1>(sycl::range<1>((count + 15) / 16 * 16), sycl::range<1>(16)),
            SparseGatherLogitsKernel{logits, d_ids.p, d_records.p, batch, local_v, n});
    };

    size_t comparisons = 0;
    for (unsigned mode = 0; mode < std::size(modes); ++mode) {
        auto p = params(mode, 17);
        if (mode == 2 || mode == 4) {
            p.repetition_penalty = 1.2f;
            p.repetition_last_n = 4;
        }
        if (mode == 4) {
            p.banned_tokens = bans;
            p.n_banned = 2;
        }
        constexpr const char* metrics[] = {"dense", "extract", "upload", "gather", "readback", "sample", "sparse"};
        std::array<vector<double>, std::size(metrics)> times;
        // Iteration zero checks every post-penalty FP32 bit and absorbs JIT/scratch setup.
        for (unsigned trial = 0; trial <= trials; ++trial) {
            q.memcpy(work.p, source.p, raw.size() * sizeof(float)).wait_and_throw();
            const auto start = Clock::now();
            q.memcpy(d_masks.p, masks.data(), masks.size() * sizeof(uint32_t));
            for (const auto& r : ranks)
                S::launch_apply_allowed_mask(q, r.logits, batch, local_v, r.vocab_offset, d_masks.p, words, 0, V);
            // Pass no second mask. The fused serving wrapper throws on an empty first row.
            S::sample_rows_tp(ranks, batch, p, pos.data(), history, dense.data(), &scratch);
            const auto dense_end = Clock::now();

            sycl::event upload, kernel, readback;
            const auto begin = Clock::now();
            ids.clear();
            for (uint32_t m = 0; m < batch; ++m) {
                extract(std::span(masks).subspan(m * words, words), 0, V, ids);
                require(ids.size() == (m + 1) * n, "wrong row cardinality");
            }
            const auto extracted = Clock::now();
            if (count) {
                upload = q.memcpy(d_ids.p, ids.data(), count * sizeof(uint32_t));
                kernel = gather(source.p);
                readback = q.memcpy(records.data(), d_records.p, count * sizeof(Record));
                readback.wait_and_throw();
            }
            const auto copied = Clock::now();
            for (uint32_t m = 0; m < batch; ++m) {
                const auto shards = compact(std::span(records).subspan(m * n, n), history[m], p);
                sparse[m] = S::sample_tp_reference(shards, p, pos[m]);
            }
            const auto end = Clock::now();
            for (uint32_t m = 0; m < batch; ++m) {
                if (dense[m] != sparse[m] || (!n && dense[m] != S::kNoToken)) {
                    std::cerr << "B=" << batch << " TP=" << tp << " N=" << n << " mode=" << modes[mode]
                              << " row=" << m << " dense=" << dense[m] << " sparse=" << sparse[m] << '\n';
                    throw std::runtime_error("GPU token mismatch");
                }
                ++comparisons;
            }
            if (!trial) {
                if (count) {
                    gather(work.p);
                    q.memcpy(check.data(), d_records.p, count * sizeof(Record)).wait_and_throw();
                }
                for (uint32_t i = 0; i < count; ++i)
                    require(records[i].id == ids[i] && check[i].id == ids[i] &&
                            std::bit_cast<uint32_t>(records[i].logit) == std::bit_cast<uint32_t>(check[i].logit),
                            "GPU compact record differs from dense bits");
                continue;
            }
            const double sample[] = {us(start, dense_end), us(begin, extracted), count ? device_us(upload) : 0.,
                count ? device_us(kernel) : 0., count ? device_us(readback) : 0., us(copied, end), us(begin, end)};
            for (size_t i = 0; i < times.size(); ++i) times[i].push_back(sample[i]);
        }
        std::cout << "BENCH B=" << batch << " TP=" << tp << " N=" << n << " mode=" << modes[mode];
        for (size_t i = 0; i < times.size(); ++i) {
            std::sort(times[i].begin(), times[i].end());
            std::cout << ' ' << metrics[i] << "_us=" << percentile(times[i], 50) << '/' << percentile(times[i], 95);
        }
        std::cout << '\n';
    }
    return comparisons;
}

size_t prod_gate_case(sycl::queue& q, uint32_t batch, uint32_t tp, uint32_t n) {
    const uint32_t local_v = V / tp, words = S::mask_words(V);
    vector<float> raw(batch * V, 100.f);
    vector<uint32_t> masks(batch * words, 0u);
    vector<vector<int32_t>> history(batch);
    vector<uint64_t> pos(batch);
    for (uint32_t m = 0; m < batch; ++m) {
        pos[m] = position + 99 + m * 173;
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t id = (V - 1 - m * 17011 + j * 7919) % V;
            J::enable(masks, m * words * 32u + id);
            float x = float(int((j * 37 + m) % 21) - 10) * .25f;
            if (j == 0) x = m == 1 ? qnan : m == 2 ? inf : m == 3 ? -inf : 3.25f;
            if (j == 2) x = -0.f;
            raw[(id / local_v * batch + m) * local_v + id % local_v] = x;
            if (j < 5) history[m].push_back(int32_t(id));
        }
        if (n) history[m].push_back(history[m].front());
    }
    const int32_t bans[] = {int32_t(V - 1), int32_t(V - 1)};
    S::SamplerDevBuf<float> source(q, raw.size()), work(q, raw.size());
    q.memcpy(source.p, raw.data(), raw.size() * sizeof(float)).wait_and_throw();
    vector<S::RankLogits> ranks;
    for (uint32_t r = 0; r < tp; ++r)
        ranks.push_back({&q, work.p + r * batch * local_v, local_v, r * local_v});
    S::SamplerScratch scratch;
    vector<uint32_t> out_dense(batch), out_sparse(batch);
    size_t comparisons = 0;
    for (unsigned mode = 0; mode < std::size(modes); ++mode) {
        auto p = params(mode, 71);
        if (mode == 2 || mode == 4) { p.repetition_penalty = 1.2f; p.repetition_last_n = 4; }
        if (mode == 4) { p.banned_tokens = bans; p.n_banned = 2; }
        const bool dead_end = (n == 0) || (n == 1 && mode == 4);
        auto run_arm = [&](const char* max_env, vector<uint32_t>& out, bool expect_dead_end) {
            if (max_env) setenv("ARCANE_SPARSE_MASK_MAX", max_env, 1);
            else unsetenv("ARCANE_SPARSE_MASK_MAX");
            std::fill(out.begin(), out.end(), 0xDEADBEEFu);
            q.memcpy(work.p, source.p, raw.size() * sizeof(float)).wait_and_throw();
            bool threw = false;
            try {
                S::apply_mask_and_sample_rows_tp(ranks, batch, p, pos.data(), history,
                                                 std::span<const uint32_t>(masks), words, V,
                                                 out.data(), &scratch, ::b70::sampler_plan());
            } catch (const S::JsonDeadEnd&) {
                threw = true;
            }
            require(threw == expect_dead_end, expect_dead_end ? "expected JsonDeadEnd" : "unexpected JsonDeadEnd");
            if (expect_dead_end) require(out[0] == 0xDEADBEEFu, "JsonDeadEnd modified out[0]");
        };
        run_arm("0", out_dense, dead_end);
        run_arm("256", out_sparse, dead_end);
        unsetenv("ARCANE_SPARSE_MASK_MAX");
        if (!dead_end) {
            for (uint32_t m = 0; m < batch; ++m) {
                require(out_dense[m] == out_sparse[m], "apply_mask_and_sample_rows_tp dense != sparse");
                ++comparisons;
            }
        } else {
            comparisons += batch;
        }
    }
    return comparisons;
}

size_t prod_edge_cases(sycl::queue& q) {
    auto check_sp_env = [&](const char* val, uint32_t expect) {
        if (val) setenv("ARCANE_SPARSE_MASK_MAX", val, 1);
        else unsetenv("ARCANE_SPARSE_MASK_MAX");
        require(::b70::sparse_mask_max_env() == expect, "unexpected sparse_mask_max_env() parse");
    };
    check_sp_env(nullptr, 256u);
    check_sp_env("", 256u);
    check_sp_env("false", 0u);
    check_sp_env("off", 0u);
    check_sp_env("-1", 0u);
    check_sp_env("0", 0u);
    check_sp_env("abc", 0u);
    check_sp_env("128", 128u);
    check_sp_env("2048", 1024u);
    unsetenv("ARCANE_SPARSE_MASK_MAX");

    size_t comparisons = 0;
    const int32_t bans[] = {int32_t(V - 1)};
    // 1) Distinct per-rank queues where rank 1 has 0 sparse tokens: async work on q1 MUST drain.
    {
        sycl::queue q1(q.get_device(), sycl::property_list{sycl::property::queue::in_order{}});
        const uint32_t v0 = V / 2, v1 = V - v0, words = S::mask_words(V);
        vector<float> h0(v0, -10.f), h1(v1, 100.f);
        h0[5] = 1.25f; h0[17] = 2.5f; h0[42] = -0.5f;
        vector<uint32_t> masks(words, 0u);
        for (uint32_t id : {5u, 17u, 42u}) J::enable(masks, id);
        S::SamplerDevBuf<float> d0(q, v0), d1(q1, v1);
        constexpr size_t kMarkerElems = 1u << 20;
        vector<uint32_t> marker_init(kMarkerElems, 0x12345678u);
        S::SamplerDevBuf<uint32_t> m_src(q1, kMarkerElems), m_dst(q1, kMarkerElems);
        q1.memcpy(m_src.p, marker_init.data(), kMarkerElems * sizeof(uint32_t)).wait_and_throw();
        uint32_t marker_host = 0;
        const uint64_t p_pos = position + 501;
        const vector<vector<int32_t>> hist = {{5, 17}};
        vector<S::RankLogits> ranks = {{&q, d0.p, v0, 0}, {&q1, d1.p, v1, v0}};
        S::SamplerScratch scratch;
        vector<uint32_t> out_dense(1), out_sparse(1);
        for (unsigned mode : {0u, 4u}) {
            auto p = params(mode, 73);
            if (mode == 4u) { p.repetition_penalty = 1.15f; p.repetition_last_n = 2; p.banned_tokens = bans; p.n_banned = 1; }
            q.memcpy(d0.p, h0.data(), h0.size() * sizeof(float)).wait_and_throw();
            q1.memcpy(d1.p, h1.data(), h1.size() * sizeof(float)).wait_and_throw();
            setenv("ARCANE_SPARSE_MASK_MAX", "0", 1);
            S::apply_mask_and_sample_rows_tp(ranks, 1, p, &p_pos, hist, masks, words, V, out_dense.data(), &scratch,
                                             ::b70::sampler_plan());
            q.memcpy(d0.p, h0.data(), h0.size() * sizeof(float)).wait_and_throw();
            q1.memcpy(d1.p, h1.data(), h1.size() * sizeof(float)).wait_and_throw();
            marker_host = 0;
            q1.memcpy(m_dst.p, m_src.p, kMarkerElems * sizeof(uint32_t));
            q1.memcpy(&marker_host, m_dst.p, sizeof(uint32_t));
            setenv("ARCANE_SPARSE_MASK_MAX", "256", 1);
            S::apply_mask_and_sample_rows_tp(ranks, 1, p, &p_pos, hist, masks, words, V, out_sparse.data(), &scratch,
                                             ::b70::sampler_plan());
            require(marker_host == 0x12345678u, "idle rank queue was not drained in sparse path");
            require(out_dense[0] == out_sparse[0] && out_dense[0] == 17u, "idle rank queue parity failed");
            ++comparisons;
        }
        unsetenv("ARCANE_SPARSE_MASK_MAX");
    }
    // 2) Mixed rows (row 0 <= 256, row 1 > 256; plus row 0 live, row 1 empty) & N=256 vs N=257.
    {
        const uint32_t batch = 2, v0 = 124173, v1 = V - v0;
        const uint32_t stride = S::mask_words(V + 64u) + 5u;
        vector<float> raw(batch * V, -5.f);
        for (uint32_t m = 0; m < batch; ++m)
            for (uint32_t g = 0; g < V; ++g)
                raw[(g < v0 ? size_t(m) * v0 + g : size_t(batch) * v0 + size_t(m) * v1 + (g - v0))] =
                    float(int((g * 13 + m) % 31) - 15) * 0.25f;
        S::SamplerDevBuf<float> source(q, raw.size()), work(q, raw.size());
        q.memcpy(source.p, raw.data(), raw.size() * sizeof(float)).wait_and_throw();
        vector<S::RankLogits> ranks = {{&q, work.p, v0, 0}, {&q, work.p + batch * v0, v1, v0}};
        S::SamplerScratch scratch;
        const vector<uint64_t> pos2 = {position + 601, position + 602};
        const vector<vector<int32_t>> hist2 = {{11, 29}, {100, 200}};
        auto check_pair = [&](const vector<uint32_t>& masks, uint32_t bits, uint32_t row_count,
                              bool allow_row1_kno, bool expect_sparse_arm) {
            vector<uint32_t> od(row_count), os(row_count);
            for (unsigned mode : {0u, 4u}) {
                auto p = params(mode, 75);
                if (mode == 4u) { p.repetition_penalty = 1.2f; p.repetition_last_n = 4; p.banned_tokens = bans; p.n_banned = 1; }
                S::SamplerScratch dense_sc, sparse_sc;
                q.memcpy(work.p, source.p, raw.size() * sizeof(float)).wait_and_throw();
                setenv("ARCANE_SPARSE_MASK_MAX", "0", 1);
                S::apply_mask_and_sample_rows_tp(ranks, row_count, p, pos2.data(), hist2, masks, stride, bits, od.data(), &dense_sc,
                                                 ::b70::sampler_plan());
                q.memcpy(work.p, source.p, raw.size() * sizeof(float)).wait_and_throw();
                setenv("ARCANE_SPARSE_MASK_MAX", "256", 1);
                S::apply_mask_and_sample_rows_tp(ranks, row_count, p, pos2.data(), hist2, masks, stride, bits, os.data(), &sparse_sc,
                                                 ::b70::sampler_plan());
                require(dense_sc.ranks[0]->d_mask.cap > 0 && dense_sc.ranks[0]->d_sparse_idx.cap == 0,
                        "expected dense allocation when ARCANE_SPARSE_MASK_MAX=0");
                if (expect_sparse_arm) {
                    require(sparse_sc.ranks[0]->d_sparse_idx.cap > 0 && sparse_sc.ranks[0]->d_mask.cap == 0,
                            "expected sparse path allocation");
                } else {
                    require(sparse_sc.ranks[0]->d_sparse_idx.cap == 0 && sparse_sc.ranks[0]->d_mask.cap > 0,
                            "expected dense fallback allocation");
                }
                for (uint32_t m = 0; m < row_count; ++m) {
                    require(od[m] == os[m], "prod edge case dense != sparse");
                    if (allow_row1_kno && m == 1) require(os[1] == S::kNoToken, "expected kNoToken on empty row 1");
                    ++comparisons;
                }
            }
            unsetenv("ARCANE_SPARSE_MASK_MAX");
        };
        // Mixed row0=8, row1=300 (>256) with unaligned TP split and dirty stride padding -> dense fallback
        {
            vector<uint32_t> masks(batch * stride, 0u);
            for (uint32_t m = 0; m < batch; ++m)
                for (uint32_t w = S::mask_words(V); w < stride; ++w) masks[m * stride + w] = 0xFFFFFFFFu;
            for (uint32_t j = 0; j < 8; ++j) J::enable(masks, (j * 997u) % V);
            for (uint32_t j = 0; j < 300; ++j) J::enable(masks, stride * 32u + ((j * 7919u) % V));
            check_pair(masks, V, 2, false, false);
        }
        // Row0=8 live, row1=0 allowed (no throw, out[1]==kNoToken) + bits < V -> sparse active
        {
            vector<uint32_t> masks(batch * stride, 0u);
            for (uint32_t j = 0; j < 8; ++j) J::enable(masks, (j * 131u) % (V - 500u));
            check_pair(masks, V - 500u, 2, true, true);
        }
        // N=256 (sparse) vs N=257 (dense fallback) with bits > V and bit V+10 set
        for (uint32_t n_toks : {256u, 257u}) {
            vector<uint32_t> masks(stride, 0u);
            for (uint32_t j = 0; j < n_toks; ++j) J::enable(masks, (j * 941u) % V);
            J::enable(masks, V + 10u);
            check_pair(masks, V + 64u, 1, false, n_toks <= 256u);
        }
    }
    return comparisons;
}

void gpu() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property_list{
        sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
    require(q.is_in_order(), "in-order queue required");
    std::cout << "GPU " << q.get_device().get_info<sycl::info::device::name>() << " V=" << V
              << " single-device simulated TP, trials=" << trials << " p50/p95 us per batch\n"
              << "Device events for upload/gather/readback, wall time elsewhere. Totals include sync.\n";
    size_t comparisons = 0;
    for (uint32_t batch : {1u, 8u})
        for (uint32_t tp : {1u, 2u, 4u})
            for (uint32_t n : {0u, 1u, 2u, 8u, 32u, 128u, 256u})
                comparisons += gpu_case(q, batch, tp, n);
    size_t prod_comparisons = 0;
    for (uint32_t batch : {1u, 8u})
        for (uint32_t tp : {1u, 2u, 4u})
            for (uint32_t n : {0u, 1u, 8u, 32u, 128u, 256u, 512u})
                prod_comparisons += prod_gate_case(q, batch, tp, n);
    prod_comparisons += prod_edge_cases(q);
    std::cout << "GPU comparisons=" << comparisons << " prod_comparisons=" << prod_comparisons << " failures=0\n";
}
#endif
} // namespace sparse288

int main(int argc, char** argv) try {
    bool cpu = argc == 1, histogram = argc == 1, gpu = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--cpu") cpu = true;
        else if (arg == "--histogram") histogram = true;
        else if (arg == "--gpu") gpu = true;
        else throw std::invalid_argument("usage: test_sparse_sampler_288 [--cpu] [--histogram] [--gpu]");
    }
    if (cpu) sparse288::cpu();
    if (histogram) sparse288::histogram();
    if (gpu) {
#ifndef B70_SHARED_HOST_ONLY
        sparse288::gpu();
#else
        throw std::invalid_argument("--gpu requires a SYCL build");
#endif
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
}
