#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace b70 {

class RuntimePromptLookup {
public:
    // A bounded caller can allocate both indexes up front. The default keeps the
    // sparse maps for graphs that do not provide a context limit.
    void configure(int max_draft, int ngram_n = 3, int max_ctx = 0) {
        if (max_ctx < 0) throw std::invalid_argument("negative lookup context");
        if (max_draft > 0 && max_ctx > 0) followers_.resize(4 * size_t(max_ctx));
        else followers_.clear();  // retain capacity across serve-time toggles
        max_draft_ = std::clamp(max_draft, 0, 7);
        n_ = std::clamp(ngram_n, 2, 8);
        clear();
    }

    void clear() noexcept {
        if (indexed_) std::fill(followers_.begin(), followers_.end(), 0);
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
        if (!followers_.empty() && size_t(len) > followers_.size() / 4)
            throw std::length_error("lookup history exceeds reserved context");
        // j is the follower index. Index only followers added since the previous sync.
        for (int j = std::max(2, indexed_); j < len; ++j) {
            put(hist, 2, j);
            if (n_ > 2 && j >= n_) put(hist, n_, j);
        }
        indexed_ = len;
    }

    int propose(const int32_t* hist, int len, int32_t cur_tok, int max_out, int32_t* out) {
        sync(hist, len);
        const int cap = std::min(max_out, max_draft_);
        if (cap <= 0 || len < 1) return 0;
        auto match = [&](int n) {
            if (len < n - 1) return 0;
            int32_t query[8];
            std::copy_n(hist + (len - (n - 1)), n - 1, query);
            query[n - 1] = cur_tok;
            const int j = find(hist, n, hash_ngram(query, n));
            if (j < n || j >= len || !std::equal(query, query + n, hist + (j - n))) return 0;
            const int count = std::min(cap, len - j);
            std::copy_n(hist + j, count, out);
            return count;
        };
        if (n_ > 2) {
            const int count = match(n_);
            if (count) return count;
        }
        return match(2);
    }

private:
    // Two half-full linear-probing tables. A follower is always >= 2, so 0
    // marks an empty slot. The indexed prefix is append-only until clear().
    // Recompute keys from that prefix and keep only the latest follower per
    // full hash, including the original exact-token check on a query hit.
    std::vector<int32_t> followers_;
    int32_t& slot(const int32_t* hist, int n, uint64_t key) noexcept {
        const size_t count = followers_.size() / 2;
        auto* table = followers_.data() + (n == 2 ? 0 : count);
        size_t i = key % count;
        while (table[i] && hash_ngram(hist + (table[i] - n), n) != key)
            if (++i == count) i = 0;
        return table[i];
    }

    void put(const int32_t* hist, int n, int j) {
        const auto key = hash_ngram(hist + (j - n), n);
        if (!followers_.empty()) slot(hist, n, key) = j;
        else (n == 2 ? map2_ : map3_)[key] = j;
    }

    int find(const int32_t* hist, int n, uint64_t key) {
        if (!followers_.empty()) return slot(hist, n, key);
        const auto& map = n == 2 ? map2_ : map3_;
        const auto it = map.find(key);
        return it == map.end() ? 0 : it->second;
    }

    int max_draft_ = 0;
    int n_ = 3;
    int indexed_ = 0;
    std::unordered_map<uint64_t, int32_t> map3_, map2_;
};

}  // namespace b70
