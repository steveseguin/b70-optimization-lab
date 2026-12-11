#pragma once

#include <algorithm>
#include <cstdint>
#include <unordered_map>

namespace b70 {

class RuntimePromptLookup {
public:
    void configure(int max_draft, int ngram_n = 3) {
        max_draft_ = std::clamp(max_draft, 0, 7);
        n_ = std::clamp(ngram_n, 2, 8);
        clear();
    }

    void clear() noexcept {
        map3_.clear();
        map2_.clear();
        indexed_ = 0;
    }

    static uint64_t hash_ngram(const int32_t* tokens, int n) noexcept {
        uint64_t h = 0xCBF29CE484222325ull ^ static_cast<uint64_t>(n);
        for (int i = 0; i < n; ++i) {
            uint64_t z = (h ^ static_cast<uint32_t>(tokens[i])) + 0x9E3779B97F4A7C15ull;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            h = z ^ (z >> 31);
        }
        return h;
    }

    void sync(const int32_t* hist, int len) {
        if (len < indexed_) clear();
        if (max_draft_ == 0 || len <= indexed_) return;
        // j is the follower index. Index only followers added since the previous sync.
        for (int j = std::max(2, indexed_); j < len; ++j) {
            map2_[hash_ngram(hist + j - 2, 2)] = j;
            if (n_ > 2 && j >= n_) map3_[hash_ngram(hist + j - n_, n_)] = j;
        }
        indexed_ = len;
    }

    int propose(const int32_t* hist, int len, int32_t cur_tok, int max_out, int32_t* out) {
        sync(hist, len);
        const int cap = std::min(max_out, max_draft_);
        if (cap <= 0 || len < 1) return 0;
        auto match = [&](const auto& map, int n) {
            if (len < n - 1) return 0;
            int32_t query[8];
            std::copy_n(hist + (len - (n - 1)), n - 1, query);
            query[n - 1] = cur_tok;
            const auto it = map.find(hash_ngram(query, n));
            if (it == map.end()) return 0;
            const int j = it->second;
            if (j < n || j >= len || !std::equal(query, query + n, hist + (j - n))) return 0;
            const int count = std::min(cap, len - j);
            std::copy_n(hist + j, count, out);
            return count;
        };
        if (n_ > 2) {
            const int count = match(map3_, n_);
            if (count) return count;
        }
        return match(map2_, 2);
    }

private:
    int max_draft_ = 0;
    int n_ = 3;
    int indexed_ = 0;
    std::unordered_map<uint64_t, int32_t> map3_, map2_;
};

}  // namespace b70
