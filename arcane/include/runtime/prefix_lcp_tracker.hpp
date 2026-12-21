#pragma once
// arcane/include/runtime/prefix_lcp_tracker.hpp — Online LCP shared-prefix detector.
// Zero SYCL/GPU dependency: safe in both SYCL device compilation and plain host g++.
// Included strictly by model graphs (qwen4_graph.hpp, deepseek41_graph.hpp) to preserve TU isolation.

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace b70 {

inline bool host_cache_lcp_enabled() noexcept {
    static const bool enabled = []() noexcept {
        const char* raw = std::getenv("B70_HOST_CACHE_LCP");
        if (!raw || !*raw) return true;
        std::string v(raw);
        for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (v == "0" || v == "false" || v == "off" || v == "no") return false;
        return true;
    }();
    return enabled;
}

class PrefixLcpTracker {
public:
    static constexpr size_t kMaxEntries = 64;
    static constexpr size_t kMaxTokensPerEntry = 16384;
    static constexpr size_t kMinPrefixTokens = 64;
    static constexpr size_t kMinGainTokens = 64;
    static constexpr size_t kMinTailTokens = 16;

    size_t plan_checkpoint(const int32_t* tokens, size_t n, size_t restored,
                           size_t min_tokens, bool enabled = true) const noexcept {
        if (!enabled || !tokens || n == 0 || restored >= n) return 0;
        const size_t floor_len = std::max<size_t>(min_tokens, kMinPrefixTokens);
        size_t best_lcp = 0;
        for (const auto& entry : entries_) {
            const size_t lim = std::min(entry.size(), n);
            if (lim <= best_lcp) continue;
            size_t lcp = 0;
            while (lcp < lim && entry[lcp] == tokens[lcp]) ++lcp;
            if (lcp == n) continue;  // Exact full prompt is already saved at end-of-prompt.
            if (lcp > best_lcp) best_lcp = lcp;
        }
        if (best_lcp < floor_len) return 0;
        if (best_lcp < restored || best_lcp - restored < kMinGainTokens) return 0;
        if (n - best_lcp < kMinTailTokens) return 0;
        return best_lcp;
    }

    void record(const int32_t* tokens, size_t n) {
        if (!tokens || n < kMinPrefixTokens) return;
        const size_t keep = std::min(n, kMaxTokensPerEntry);
        for (const auto& entry : entries_) {
            if (entry.size() == keep && std::equal(entry.begin(), entry.end(), tokens)) return;
        }
        if (entries_.size() < kMaxEntries) {
            entries_.emplace_back(tokens, tokens + keep);
            cursor_ = entries_.size() % kMaxEntries;
            return;
        }
        entries_[cursor_].assign(tokens, tokens + keep);
        cursor_ = (cursor_ + 1) % kMaxEntries;
    }

    void clear() noexcept {
        entries_.clear();
        cursor_ = 0;
    }

    size_t size() const noexcept { return entries_.size(); }

private:
    std::vector<std::vector<int32_t>> entries_;
    size_t cursor_ = 0;
};

}  // namespace b70
