#include <cstdlib>
namespace b70::muse {
#include "kern.inc"
}
inline int w2av_env(const char* n, int d) { const char* v = std::getenv(n); return v ? std::atoi(v) : d; }
inline bool b70_2av_launch_gqa16_m16_split(sycl::queue& q, b70::muse::GqaXmxQ8Args a, float* out, float* so, float* sms, size_t cap) {
    namespace mu = b70::muse;
    static const int rows_max = w2av_env("W_ROWS", 4), rs = w2av_env("W_RS", 64), bs = w2av_env("W_BS", 16);
    const bool few = a.M <= rows_max;
    if (few) a.splits = std::min(rs ? rs : 128, mu::gqa16_m1_auto_splits(a.kv_pos + 1));
    else a.splits = std::min(a.splits, bs);
    if (size_t(a.M) * a.n_heads * a.splits * 128 > cap) return false;
    a.out = a.splits > 1 ? so : out; a.ms = a.splits > 1 ? sms : nullptr;
    if (few) q.parallel_for(mu::EsimdGqa16RowsS8Kernel<1>::range(a), mu::EsimdGqa16RowsS8Kernel<1>{a});
    else if (w2av_env("W_ABL", 0) == 1) q.parallel_for(mu::EsimdGqa16M16S8Kernel<2, 3, 1>::range(a), mu::EsimdGqa16M16S8Kernel<2, 3, 1>{a});
    else if (w2av_env("W_ABL", 0) == 2) q.parallel_for(mu::EsimdGqa16M16S8Kernel<2, 3, 2>::range(a), mu::EsimdGqa16M16S8Kernel<2, 3, 2>{a});
    else if (w2av_env("W_ABL", 0) == 3) q.parallel_for(mu::EsimdGqa16M16S8Kernel<2, 3, 3>::range(a), mu::EsimdGqa16M16S8Kernel<2, 3, 3>{a});
    else if (w2av_env("W_KL", 3) == 4) q.parallel_for(mu::EsimdGqa16M16S8Kernel<2, 4>::range(a), mu::EsimdGqa16M16S8Kernel<2, 4>{a});
    else q.parallel_for(mu::EsimdGqa16M16S8Kernel<>::range(a), mu::EsimdGqa16M16S8Kernel<>{a});
    if (a.splits > 1)
        q.parallel_for(sycl::nd_range<1>(size_t(a.M) * size_t(a.n_heads) * 16, size_t(b70::detail::kGqaSplitkNsg) * 16),
                       b70::detail::GqaSplitKMergeKernel<128>{a.out, a.ms, out, a.n_heads, a.splits});
    return true;
}
