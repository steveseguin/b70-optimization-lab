// CPU-only offline replay for #132. Build from b70-engine:
// g++ -std=c++20 -O3 tools/replay_prompt_lookup.cpp -o /tmp/replay_prompt_lookup
// Input (one request per line): NAME PROMPT_COUNT PROMPT_IDS... COMMITTED_IDS...
// Use actual native IDs, not HTTP text re-tokenized. Each request gets a fresh index.
// Scores every committed anchor with enough remaining tokens; does not simulate
// live step selection, yield gating, or DFlash-2 speed.
// Optional --phase-timing appends first index-build and later lookup timings.
#include "../src/models/qwen4_dflash2_host.hpp"

#include <chrono>
#include <iostream>
#include <sstream>
#include <string_view>

namespace {
using b70::qdf2::PromptLookup;
constexpr int max_draft = b70::qdf2::MAX_DRAFT;
constexpr int min_proposal = b70::qdf2::kLookupMinLen;

class RecentLookup {
    struct Followers {
        std::array<int, 4> pos{};
        void push(int j) {
            for (size_t i = pos.size() - 1; i > 0; --i) pos[i] = pos[i - 1];
            pos[0] = j;
        }
    };
    int n_ = 0, indexed_ = 0;
    std::unordered_map<uint64_t, Followers> map_;

public:
    void configure(int n) {
        n_ = n;
        map_.clear();
        indexed_ = 0;
        map_.reserve(4096);
    }
    size_t entries() const { return map_.size(); }

    int propose(const int32_t* hist, int len, int32_t cur, int cap, int32_t* out) {
        if (len < n_ - 1 || cap <= 0) return 0;
        if (len < indexed_) {
            map_.clear();
            indexed_ = 0;
        }
        for (int e = std::max(n_ - 1, indexed_ - 1); e + 1 < len; ++e)
            map_[PromptLookup::hash_ngram(hist + (e - n_ + 1), n_)].push(e + 1);
        indexed_ = len;

        int32_t query[PromptLookup::MAX_N];
        std::copy_n(hist + (len - n_ + 1), n_ - 1, query);
        query[n_ - 1] = cur;
        const auto it = map_.find(PromptLookup::hash_ngram(query, n_));
        if (it == map_.end()) return 0;

        int best = 0, best_left = -1;
        const int query_start = len - n_ + 1;
        for (int j : it->second.pos) {
            if (j < n_ || j >= len || !std::equal(query, query + n_, hist + j - n_))
                continue;
            // Bound extra comparisons per occurrence; ties retain recency.
            int left = 0;
            const int limit = std::min({32, query_start, j - n_});
            while (left < limit && hist[query_start - 1 - left] == hist[j - n_ - 1 - left])
                ++left;
            if (left > best_left) {
                best = j;
                best_left = left;
            }
        }
        if (!best) return 0;
        const int count = std::min(cap, len - best);
        std::copy_n(hist + best, count, out);
        return count;
    }
};

struct Result {
    int steps = 0, eligible = 0, matched = 0;
    size_t entries = 0;
    long long ns = 0, first_index_ns = 0, later_ns = 0, later_p95_ns = 0;
    int first_index_prefix_ids = 0, later_steps = 0;
    std::array<int, max_draft + 1> accepted{};
};

template <typename Lookup>
Result replay(const std::vector<int32_t>& ids, int start, int n, int cap, bool phase_timing) {
    Lookup lookup;
    lookup.configure(n);
    Result r;
    std::vector<long long> later_samples;
    const int len = static_cast<int>(ids.size());
    for (int i = start; i + min_proposal < len; ++i) {
        int32_t draft[max_draft];
        const auto t0 = std::chrono::steady_clock::now();
        const int nd = lookup.propose(ids.data(), i, ids[i], std::min(cap, len - i - 1), draft);
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        r.ns += ns;
        if (phase_timing) {
            // The first indexable n-gram needs at least one known follower.
            if (r.first_index_prefix_ids) {
                r.later_ns += ns;
                later_samples.push_back(ns);
            } else if (i > n) {
                r.first_index_prefix_ids = i;
                r.first_index_ns = ns;
            }
        }
        ++r.steps;
        if (nd < min_proposal) continue;
        ++r.eligible;
        int accepted = 0;
        while (accepted < nd && draft[accepted] == ids[i + 1 + accepted]) ++accepted;
        ++r.accepted[accepted];
        r.matched += accepted;
    }
    r.entries = lookup.entries();
    r.later_steps = static_cast<int>(later_samples.size());
    if (!later_samples.empty()) {
        // Nearest-rank p95 without sorting the entire trace.
        const auto rank = later_samples.size() - later_samples.size() / 20 - 1;
        auto nth = later_samples.begin() + rank;
        std::nth_element(later_samples.begin(), nth, later_samples.end());
        r.later_p95_ns = *nth;
    }
    return r;
}

void print(const std::string& name, const char* arm, const Result& r, bool phase_timing) {
    std::cout << name << ',' << arm << ',' << r.steps << ',' << r.eligible << ',' << r.matched
              << ',' << r.entries << ',' << r.ns;
    for (int count : r.accepted) std::cout << ',' << count;
    if (phase_timing)
        std::cout << ',' << r.first_index_prefix_ids << ',' << r.first_index_ns << ',' << r.later_steps
                  << ',' << r.later_ns << ',' << r.later_p95_ns;
    std::cout << '\n';
}
} // namespace

int main(int argc, char** argv) {
    try {
        const auto checked_int = [](const char* s, int low, int high) {
            size_t used = 0;
            const int value = std::stoi(s, &used);
            if (s[used] != '\0' || value < low || value > high)
                throw std::runtime_error("parameter out of range");
            return value;
        };
        const bool phase_timing = argc == 4 && std::string_view(argv[3]) == "--phase-timing";
        if (argc != 3 && !phase_timing)
            throw std::runtime_error("usage: replay_prompt_lookup N DRAFT_CAP [--phase-timing] < traces.txt");
        const int n = checked_int(argv[1], 1, PromptLookup::MAX_N);
        const int cap = checked_int(argv[2], min_proposal, max_draft);
        std::cout << "request,arm,steps,eligible,matched,entries,lookup_ns,a0,a1,a2,a3,a4,a5,a6,a7";
        if (phase_timing)
            std::cout << ",first_index_prefix_ids,first_index_ns,later_steps,later_lookup_ns,later_p95_ns";
        std::cout << '\n';
        std::string line;
        size_t requests = 0;
        while (std::getline(std::cin, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream in(line);
            std::string name, token;
            int prompt;
            if (!(in >> name >> prompt) || prompt < 1 || name.find(',') != std::string::npos)
                throw std::runtime_error("invalid name or prompt count");
            std::vector<int32_t> ids;
            while (in >> token)
                ids.push_back(checked_int(token.c_str(), 0, std::numeric_limits<int32_t>::max()));
            if (ids.size() >= static_cast<size_t>(std::numeric_limits<int>::max()) ||
                static_cast<size_t>(prompt) >= ids.size() ||
                ids.size() - static_cast<size_t>(prompt) <= static_cast<size_t>(min_proposal))
                throw std::runtime_error("need a prompt and at least three committed IDs");
            print(name, "latest", replay<PromptLookup>(ids, prompt, n, cap, phase_timing), phase_timing);
            print(name, "left4", replay<RecentLookup>(ids, prompt, n, cap, phase_timing), phase_timing);
            ++requests;
        }
        if (!requests) throw std::runtime_error("no requests");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
