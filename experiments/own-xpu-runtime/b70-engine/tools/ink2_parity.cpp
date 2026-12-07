// ink2_parity: per-op bitwise diff of two INK_DUMP directories (index.tsv + <name>.f32, float32, ggml order).
//
//   ink2_parity <ref_dir> <test_dir> [--only p1,p2,...] [--quiet] [--max-ulp N]
//
// For every tensor named in <ref_dir>/index.tsv (forward order), in the same order:
//   shape check (ne0..ne3 from both index files), then element-wise:
//     max_abs_err, max ULP distance (ordered-integer distance between the two float32 bit patterns; +0 vs -0 = 0 ULP
//     but counted as "bit-different"), count of bit-different words, first diverging flat index and its (i0, i1)
//     coordinates, and the two values there (with hex bits).
//   NaN on either side at the same index: bitwise-equal NaN payloads count as equal; otherwise a NaN mismatch.
// Summary: the first diverging tensor in forward order (the op to look at), tensors bit-identical / total,
// tensors missing in the test dir. Exit 0 = every compared tensor bit-identical (or within --max-ulp when given),
// 1 = a difference, 2 = usage / IO error.
// CPU only, no SYCL: g++ -O2 -std=c++20 -Wall -Wextra -o /tmp/ink2_parity /tmp/ink2_parity.cpp
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Ent {
    std::string name;
    int64_t ne[4] = {1, 1, 1, 1};
};

bool read_index(const std::string &dir, std::vector<Ent> &out) {
    std::ifstream f(dir + "/index.tsv");
    if (!f) return false;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        Ent e;
        std::string ty;
        if (!std::getline(ss, e.name, '\t')) continue;
        if (!std::getline(ss, ty, '\t')) continue;
        for (int i = 0; i < 4; ++i) {
            std::string v;
            if (!std::getline(ss, v, '\t')) break;
            e.ne[i] = std::strtoll(v.c_str(), nullptr, 10);
        }
        out.push_back(e);
    }
    return true;
}

bool read_f32(const std::string &path, std::vector<uint32_t> &w, size_t n) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    w.resize(n);
    f.read(reinterpret_cast<char *>(w.data()), (std::streamsize)(n * 4));
    return (size_t)f.gcount() == n * 4;
}

float as_f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
// monotone integer image of a float's bits (so |a - b| is the ULP distance; +0 and -0 map to the same point)
int64_t ord(uint32_t u) { return (u & 0x80000000u) ? -(int64_t)(u & 0x7FFFFFFFu) : (int64_t)u; }
bool is_nan(uint32_t u) { return (u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu); }

} // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <ref_dir> <test_dir> [--only p1,p2] [--quiet] [--max-ulp N]\n", argv[0]);
        return 2;
    }
    const std::string ra = argv[1], tb = argv[2];
    std::vector<std::string> only;
    bool quiet = false;
    int64_t max_ulp_ok = -1;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--only" && i + 1 < argc) {
            std::string s = argv[++i];
            for (size_t p = 0, q; p <= s.size(); p = q + 1) {
                q = s.find(',', p);
                if (q == std::string::npos) q = s.size();
                if (q > p) only.push_back(s.substr(p, q - p));
            }
        } else if (a == "--quiet") quiet = true;
        else if (a == "--max-ulp" && i + 1 < argc) max_ulp_ok = std::strtoll(argv[++i], nullptr, 10);
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    std::vector<Ent> ia, ib;
    if (!read_index(ra, ia)) { std::fprintf(stderr, "cannot read %s/index.tsv\n", ra.c_str()); return 2; }
    if (!read_index(tb, ib)) { std::fprintf(stderr, "cannot read %s/index.tsv\n", tb.c_str()); return 2; }
    auto want = [&](const std::string &n) {
        if (only.empty()) return true;
        for (auto &p : only) if (n.compare(0, p.size(), p) == 0) return true;
        return false;
    };
    int ncmp = 0, nsame = 0, nmiss = 0, nshape = 0, nwithin = 0;
    std::string first_div;
    double worst_abs = 0.0;
    int64_t worst_ulp = 0;
    std::vector<uint32_t> a, b;
    if (!quiet)
        std::printf("%-26s %10s %12s %10s %10s %12s  %s\n", "tensor", "elems", "max_abs", "max_ulp", "ndiff", "first_idx",
                    "first (ref -> test)");
    for (const Ent &e : ia) {
        if (!want(e.name)) continue;
        const Ent *eb = nullptr;
        for (const Ent &x : ib) if (x.name == e.name) { eb = &x; break; }
        if (!eb) { ++nmiss; if (!quiet) std::printf("%-26s MISSING in test\n", e.name.c_str()); continue; }
        ++ncmp;
        if (std::memcmp(e.ne, eb->ne, sizeof e.ne) != 0) {
            ++nshape;
            std::printf("%-26s SHAPE ref %" PRId64 "x%" PRId64 "x%" PRId64 "x%" PRId64 " test %" PRId64 "x%" PRId64 "x%" PRId64 "x%" PRId64 "\n",
                        e.name.c_str(), e.ne[0], e.ne[1], e.ne[2], e.ne[3], eb->ne[0], eb->ne[1], eb->ne[2], eb->ne[3]);
            if (first_div.empty()) first_div = e.name + " (shape)";
            continue;
        }
        const size_t n = (size_t)(e.ne[0] * e.ne[1] * e.ne[2] * e.ne[3]);
        if (!read_f32(ra + "/" + e.name + ".f32", a, n) || !read_f32(tb + "/" + e.name + ".f32", b, n)) {
            std::fprintf(stderr, "%s: cannot read %zu floats\n", e.name.c_str(), n);
            return 2;
        }
        double mabs = 0.0;
        int64_t mulp = 0;
        size_t ndiff = 0, first = (size_t)-1;
        bool nan_mismatch = false;
        for (size_t i = 0; i < n; ++i) {
            if (a[i] == b[i]) continue;
            ++ndiff;
            if (first == (size_t)-1) first = i;
            if (is_nan(a[i]) || is_nan(b[i])) { nan_mismatch = true; continue; }
            const double d = std::fabs((double)as_f(a[i]) - (double)as_f(b[i]));
            if (d > mabs) mabs = d;
            const int64_t u = std::llabs(ord(a[i]) - ord(b[i]));
            if (u > mulp) mulp = u;
        }
        if (ndiff == 0) ++nsame;
        else {
            if (first_div.empty()) first_div = e.name;
            if (mabs > worst_abs) worst_abs = mabs;
            if (mulp > worst_ulp) worst_ulp = mulp;
            if (max_ulp_ok >= 0 && !nan_mismatch && mulp <= max_ulp_ok) ++nwithin;
        }
        if (!quiet || ndiff) {
            if (ndiff == 0)
                std::printf("%-26s %10zu %12s %10s %10s %12s  bit-identical\n", e.name.c_str(), n, "0", "0", "0", "-");
            else {
                const size_t i0 = first % (size_t)e.ne[0], i1 = first / (size_t)e.ne[0];
                std::printf("%-26s %10zu %12.4e %10" PRId64 " %10zu %12zu  (%zu,%zu) %.9g [%08x] -> %.9g [%08x]%s\n",
                            e.name.c_str(), n, mabs, mulp, ndiff, first, i0, i1, as_f(a[first]), a[first],
                            as_f(b[first]), b[first], nan_mismatch ? "  NaN-MISMATCH" : "");
            }
        }
    }
    std::printf("SUMMARY %s vs %s: %d/%d tensors bit-identical, %d missing, %d shape mismatches; worst max_abs %.4e, worst ULP %" PRId64
                "; first diverging: %s\n",
                ra.c_str(), tb.c_str(), nsame, ncmp, nmiss, nshape, worst_abs, worst_ulp,
                first_div.empty() ? "none" : first_div.c_str());
    if (max_ulp_ok >= 0 && nsame + nwithin == ncmp && nmiss == 0 && nshape == 0) {
        std::printf("WITHIN %" PRId64 " ULP\n", max_ulp_ok);
        return 0;
    }
    return (nsame == ncmp && nmiss == 0 && nshape == 0) ? 0 : 1;
}
