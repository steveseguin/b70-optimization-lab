#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
constexpr int L = 40, E = 384;
struct Rank {
    int count, perm, host, cap;
};
struct Request {
    int layer, m, verify;
    vector<int> ids;
};
struct Entry {
    int last = 0, prev = 0, time = 0, hits = 0, freq = 0, token = 0, count = 0, seen = 0, rec = 0;
    bool loaded = false;
};
struct Cache {
    int tick = 0, pref = 0, clock = 0;
    int cap = 0, start = 0, stop = 0, perm = 0, host = 0;
    vector<int> local;
};
struct Res {
    long long staged[2]{}, nvme[2]{}, wait[2]{}, prom[2]{}, touched[2]{};
};
struct Mode {
    int policy = 0, bonus = 0, epoch = 0, prompt = 0, extra = 0;
};
Res simulate(const vector<Request>& reqs, const vector<Rank>& ranks, Mode mode) {
    array<array<Entry, E>, L> entries{};
    array<array<Cache, 4>, L> cache{};
    array<int, E> owner{};
    int off = 0;
    for (size_t r = 0; r < ranks.size(); ++r) {
        auto [num, perm, host, cap] = ranks[r];
        for (int x = off; x < off + num; ++x)
            owner[x] = int(r);
        for (int l = 0; l < L; ++l) {
            auto& c = cache[l][r];
            c.start = off;
            c.stop = off + num;
            int p = perm / L + (l < perm % L);
            int use = max(0, min(mode.extra, mode.extra == 1000 ? p : min(64 - cap, p)));
            c.perm = off + p - use;
            c.host = c.perm + (perm + host) / L + (l < (perm + host) % L) - p;
            c.cap = cap + use;
        }
        off += num;
    }
    if (off != E)
        throw logic_error("bad layout");
    Res res;
    int gen = 0;
    for (auto& req : reqs) {
        int l = req.layer;
        auto& e = entries[l];
        auto& cc = cache[l];
        int kind = req.m > 8 ? 0 : 1;
        ++gen;
        array<vector<int>, 4> active;
        int i = 0;
        for (int x : req.ids) {
            auto& h = e[x];
            if (h.seen != gen) {
                active[owner[x]].push_back(x);
                h.seen = gen;
                h.count = 0;
            }
            h.count++;
            h.token = i++ / 6;
        }
        long long largest = 0;
        for (size_t r = 0; r < ranks.size(); ++r) {
            if (active[r].empty())
                continue;
            auto& c = cc[r];
            ++c.tick;
            vector<int> miss;
            if (mode.epoch && c.tick % mode.epoch == 0)
                for (int x = c.start; x < c.stop; ++x)
                    e[x].freq /= 2;
            int direct = 0;
            for (int x : active[r]) {
                auto& h = e[x];
                h.prev = h.last;
                h.last = c.tick;
                ++h.hits;
                h.freq += (mode.policy == 5 || mode.policy == 6) ? min(3, h.count) : 1;
                res.touched[kind]++;
                if (x < c.perm)
                    continue;
                if (h.loaded)
                    h.time = ++c.clock;
                else {
                    miss.push_back(x);
                    ++res.staged[kind];
                    if (x >= c.host) {
                        ++res.nvme[kind];
                        ++direct;
                    }
                }
            }
            largest = max(largest, (long long)direct);
            sort(miss.begin(), miss.end());
            if (!kind && mode.prompt) {
                auto priority = [&](int x) {
                    auto& h = e[x];
                    if (mode.prompt == 1)
                        return h.token;
                    if (mode.prompt == 2)
                        return h.count * 1000 + h.token;
                    return 3 * h.token + req.m * min(4, h.count);
                };
                stable_sort(miss.begin(), miss.end(), [&](int x, int y) { return priority(x) > priority(y); });
            }
            for (int x : miss) {
                auto score = [&](int y) {
                    auto& h = e[y];
                    if (h.seen == gen)
                        return (1ll << 47) + h.time;
                    int boost = 0;
                    switch (mode.policy) {
                    case 1:
                        boost = min(3, h.freq);
                        break;
                    case 2:
                        boost = (h.last - h.prev <= mode.epoch && h.prev > 0);
                        break;
                    case 3:
                        boost = min(4, h.freq) * min(2, h.freq);
                        break;
                    case 4:
                        boost = h.prev > 0 ? max(0, mode.epoch - h.last + h.prev) : 0;
                        break;
                    case 5:
                        boost = min(3, h.freq);
                        break;
                    case 6:
                        boost = h.freq;
                        break;
                    }
                    return ((long long)h.last + mode.bonus * boost) * 100000 + h.time;
                };
                int old = -1;
                if (int(c.local.size()) >= c.cap) {
                    auto k = min_element(c.local.begin(), c.local.end(),
                                         [&](int a, int b) { return score(a) < score(b); });
                    if (k == c.local.end() || e[*k].seen == gen)
                        break;
                    old = *k;
                    e[old].loaded = false;
                    *k = x;
                } else
                    c.local.push_back(x);
                e[x].loaded = true;
                e[x].time = ++c.clock;
                res.prom[kind]++;
            }
        }
        res.wait[kind] += largest;
    }
    return res;
}
// Each trace is a sequence of little-endian int32 layer, row count,
// verification flag, then six expert IDs per row. Model placement uses
// per-rank totals spread over 40 layers. It approximates the allocation.
// Output fields per row: layout, policy, bonus, epoch, prompt order,
// additional dynamic slots. Then for large and small row counts in turn:
// touched, staged, read from disk, largest concurrent misses, promoted.
int main(int argc, char** argv) {
    if (argc != 2)
        throw invalid_argument("Provide a directory containing three uncompressed route files");
    for (const string tag : {"iq2_4", "q3_4", "iq2_2"}) {
        vector<Rank> ranks;
        if (tag == "iq2_4")
            ranks = {{95, 714, 46, 49}, {97, 702, 48, 52}, {96, 724, 49, 52}, {96, 716, 48, 52}};
        if (tag == "q3_4")
            ranks = {{94, 25, 25, 38}, {97, 0, 27, 38}, {96, 39, 26, 38}, {97, 24, 26, 38}};
        if (tag == "iq2_2")
            ranks = {{191, 4, 101, 57}, {193, 26, 99, 60}};
        ifstream in(string(argv[1]) + "/" + tag + ".bin", ios::binary);
        vector<Request> trace;
        while (in.peek() != char_traits<char>::eof()) {
            int h[3]{};
            in.read((char*)h, 12);
            if (h[0] < 0 || h[0] >= L || h[1] < 1 || h[1] > 512 || h[2] < 0 || h[2] > 1)
                throw logic_error("bad trace");
            auto& q = trace.emplace_back(Request{h[0], h[1], h[2], {}});
            q.ids.resize(6 * q.m);
            in.read((char*)q.ids.data(), 24 * q.m);
            if (!in || *min_element(q.ids.begin(), q.ids.end()) < 0 ||
                *max_element(q.ids.begin(), q.ids.end()) >= E)
                throw logic_error("bad ids");
        }
        if (trace.size() < 1000)
            throw logic_error("short trace");
        auto show = [&](Mode mode) {
            auto s = simulate(trace, ranks, mode);
            cout << tag << ' ' << mode.policy << ' ' << mode.bonus << ' ' << mode.epoch << ' ' << mode.prompt
                 << ' ' << mode.extra;
            for (int k = 0; k < 2; ++k)
                cout << ' ' << s.touched[k] << ' ' << s.staged[k] << ' ' << s.nvme[k] << ' ' << s.wait[k] << ' '
                     << s.prom[k];
            cout << '\n';
        };
        for (int z : {0, 8, 16, 1000})
            for (int p : {0, 1, 2, 3})
                show({0, 0, 0, p, z});
        for (int policy : {1, 2, 3, 4, 5, 6})
            for (int b : {2, 8, 24, 64})
                for (int e : {4, 16, 64})
                    show({policy, b, e, 0, 0});
    }
}
