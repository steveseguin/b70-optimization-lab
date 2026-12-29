// ---------------------------------------------------------------------------------------------------------------------
// Wave 2AV: EsimdGqa16SplitKQ8Roles with the scores of a head on two threads (rows 0 .. 7 and 8 .. 15) and without stagers.
//   role 0, 1   32 K threads, one per head and eight rows: S = Q K, the online softmax, P and alpha to SLM. Each also dequantizes two
//               keys x 32 dimensions of the next tile, which makes the 16 x 128 of it.
//   role 2, 3   32 V threads, two per head: 64 columns of the accumulators for 16 rows. They read the codes of V themselves; its scale
//               goes into P, so V needs a conversion only.
// One barrier per tile; 29 KiB of SLM. V is not in there. Partitions and merge as before.
// ---------------------------------------------------------------------------------------------------------------------
template <int AHEAD = 2, int K_LOADS = 3, int ABL = 0>   // ABL: timing ablations, wrong results
struct EsimdGqa16M16S8Kernel {
    static constexpr int H_WG = 16, kRoles = 4, BR = 16, BQ = kXmxRows, BK = kXmxKeys, HD = 128, DT = HD / 16, VT = DT / 2;
    static constexpr uint32_t kTile = BK * HD * sizeof(sycl::half), kPart = kTile + 128;     // K of one tile, and a flag per thread
    static constexpr uint32_t kMsg = BR * BK * sizeof(sycl::half) + 64;                      // P and alpha of one head
    static constexpr uint32_t kPAt = 2 * kPart, kEndAt = kPAt + 2 * H_WG * kMsg, kEndMsg = 128, kSlm = kEndAt + H_WG * kEndMsg;
    static constexpr float kUp = 256.0f;           // the accumulators hold kUp times the sums: P * scale stays clear of FP16 subnormals
    static_assert(kSlm <= 32 * 1024 && kTile == 4096 && kMsg % 64 == 0 && AHEAD >= 1 && K_LOADS >= 1 && K_LOADS <= DT);
    GqaXmxQ8Args a;

    static int fit_splits(const GqaXmxQ8Args& a) noexcept { return std::min(a.splits, 16); }
    static sycl::nd_range<3> range(const GqaXmxQ8Args& a) { return {{kRoles, size_t(a.splits), size_t(a.n_heads)}, {kRoles, 1, H_WG}}; }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        using hf = sycl::half;
        constexpr float kNone = -1.0e38f;
        constexpr auto a64 = es::properties{es::alignment<64>};
        constexpr auto a32 = es::properties{es::alignment<32>};
        constexpr auto a8 = es::properties{es::alignment<8>};
        constexpr auto a4 = es::properties{es::alignment<4>};
        constexpr auto hint = es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
        es::slm_init<kSlm>();

        const int sp = int(it.get_group(1)), kvh = int(it.get_group(2));
        const int role = int(it.get_local_id(0)), tid = int(it.get_local_id(2));
        const int qh = kvh * H_WG + tid;
        const bool is_k = role < 2, upper = a.M > BQ;
        const int m0 = is_k ? role * BQ : 0;           // K threads: their rows
        const bool scores = is_k && m0 < a.M;
        const int last_key = a.kv_pos + a.M - 1;
        const size_t kv_row = size_t(a.n_kv_heads);
        const int tiles = a.prefix + 1, begin = sp * tiles / a.splits, end = (sp + 1) * tiles / a.splits, n = end - begin;
        const auto first_key = [&](int i) SYCL_ESIMD_FUNCTION { return i >= a.prefix ? a.kv_pos + (i - a.prefix) * BK : a.lo + i * BK; };
        const auto k_buf = [](int t) SYCL_ESIMD_FUNCTION { return uint32_t(t & 1) * kPart; };
        const auto p_buf = [&](int t) SYCL_ESIMD_FUNCTION { return kPAt + (uint32_t(t & 1) * H_WG + uint32_t(tid)) * kMsg; };
        const uint32_t end_at = kEndAt + uint32_t(tid) * kEndMsg;
        const int8_t* const kk = a.K + size_t(kvh) * HD;
        const int8_t* const vv = a.V + size_t(kvh) * HD;

        // Barriers in common control flow only, as in EsimdGqa16SplitKQ8Roles, so both sides share `state`:
        //   K   state[dt] (first half): columns dt * 16 .. of Q in FP16, eight rows
        //   V   state[dt], state[VT + dt]: columns dt * 16 .. of the half in FP32, rows 0 .. 7 and 8 .. 15
        es::simd<float, BQ * 16> state[DT];
        es::simd<float, BQ> top = kNone, sum = 0.0f;   // K: the maximum in units of ln 2, and the mass

        // One bit per key and row of the call.
        const auto see_of = [&](int i, int k0) SYCL_ESIMD_FUNCTION -> es::simd<uint32_t, BR> {
            if (i >= a.prefix) {
                es::simd<uint64_t, 4> w;
                w[0] = a.see0, w[1] = a.see1, w[2] = a.see2, w[3] = a.see3;
                es::simd<uint32_t, BR> tail = w.template bit_cast_view<uint16_t>();
                return tail;
            }
            const es::simd<uint32_t, BQ> nibble(0u, 4u);
            es::simd<uint32_t, BR> d;
            d.template select<BQ, 1>(0) = es::simd<uint32_t, BQ>(uint32_t(a.depth)) >> nibble;
            d.template select<BQ, 1>(BQ) = es::simd<uint32_t, BQ>(uint32_t(a.depth >> 32)) >> nibble;
            d &= 15u;
            es::simd<int32_t, BR> skip = es::max<int32_t>(es::simd<int32_t, BR>(es::simd<int32_t, BR>(d) + a.window), es::simd<int32_t, BR>(0)) - k0;
            skip = es::min<int32_t>(es::max<int32_t>(skip, es::simd<int32_t, BR>(0)), es::simd<int32_t, BR>(BK));
            es::simd<uint32_t, BR> see = es::simd<uint32_t, BR>(0xffffu) << es::simd<uint32_t, BR>(skip);
            see &= (1u << std::min(BK, a.kv_pos - k0)) - 1u;
            return see;
        };
        const int lo_last = std::max(0, a.window + 15);      // from here on every row sees the prefix
        const auto is_whole = [&](int i, int k0) SYCL_ESIMD_FUNCTION { return i < a.prefix && (k0 >= lo_last || a.window + 15 <= 0) && k0 + BK <= a.kv_pos; };

        const auto prefetch = [&](int t) SYCL_ESIMD_FUNCTION {
            if (t >= n) return;
            const int k0 = first_key(begin + t), key = k0 + tid;
            if (key < 0 || key > last_key) return;
            es::prefetch(reinterpret_cast<const uint32_t*>((is_k ? kk : vv) + size_t(key) * kv_row * HD + (role & 1) * 64), es::simd<uint32_t, 1>(0u), hint);
            if ((role & 1) == 0 && (tid & 3) == 0)
                es::prefetch(reinterpret_cast<const uint32_t*>((is_k ? a.Ksc : a.Vsc) + size_t(key) * kv_row * 4), es::simd<uint32_t, 1>(0u), hint);
        };

        // K threads: keys pair * 2, + 1 and 32 dimensions of a tile into the VNNI layout.
        const int pair = tid & 7, block = role * 2 + (tid >> 3);
        es::simd<int8_t, 64 * BK> held;                // K: codes and scales of the next two keys; V: the codes of the next tile
        es::simd<uint32_t, BK> held_sc;
        const auto ask_k = [&](int t) SYCL_ESIMD_FUNCTION {
            if (t >= n) return;
            const int k0 = first_key(begin + t) + pair * 2;
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int key = k0 + e;
                es::simd<int8_t, 32> x = int8_t(0);
                es::simd<hf, 4> sc = hf(0.0f);
                if (key >= 0 && key <= last_key) {
                    const size_t row = size_t(key) * kv_row;
                    x = es::block_load<int8_t, 32>(kk + row * HD + block * 32, a32);
                    sc = es::block_load<hf, 4>(a.Ksc + (row + size_t(kvh)) * 4, a8);
                }
                held.template select<32, 1>(e * 32) = x;
                held_sc.template select<2, 1>(e * 2) = sc.template bit_cast_view<uint32_t>();
            }
        };
        const auto stage = [&](int t) SYCL_ESIMD_FUNCTION {
            if (t >= n) return;
            es::simd<hf, 64> y = hf(0.0f);
            uint32_t bad = 0u;
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                es::simd<hf, 4> sc = held_sc.template select<2, 1>(e * 2).template bit_cast_view<hf>();
                const hf s = sc[block];
                if ((sycl::bit_cast<uint16_t>(s) & uint16_t(0x7fffu)) >= uint16_t(0x6000u)) [[unlikely]] { bad = 1u; continue; }
                y.template select<32, 1>(e * 32) = es::convert<hf>(es::simd<int8_t, 32>(held.template select<32, 1>(e * 32))) * s;
            }
            const uint32_t to = k_buf(t);
            es::slm_scalar_store<uint32_t>(to + kTile + uint32_t(role * 16 + tid) * 4u, bad);
            const es::simd<uint32_t, 8> stride(0u, 64u);
            auto w = y.template bit_cast_view<uint32_t>();
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                es::simd<uint32_t, 16> p32;
                p32.template select<8, 2>(0) = w.template select<8, 1>(j * 8);
                p32.template select<8, 2>(1) = w.template select<8, 1>(16 + j * 8);
                es::slm_scatter<uint64_t, 8>(to + uint32_t(block * 2 + j) * 512u + uint32_t(pair) * 8u + stride, p32.template bit_cast_view<uint64_t>());
            }
        };

        const auto q_rows = [&](int dt) SYCL_ESIMD_FUNCTION -> es::simd<hf, BQ * 16> {
            return state[dt >> 1].template bit_cast_view<hf>().template select<BQ * 16, 1>((dt & 1) * BQ * 16);
        };
        const auto qk_step = [&](int t) SYCL_ESIMD_FUNCTION {
            const int i = begin + t, k0 = first_key(i);
            const uint32_t from = k_buf(t);
            es::simd<float, BQ * 16> s = 0.0f;
            {
                es::simd<hf, 256> b[K_LOADS];
                #pragma unroll
                for (int dt = 0; dt < K_LOADS - 1; ++dt) b[dt] = es::slm_block_load<hf, 256>(from + uint32_t(dt) * 512u);
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt) {
                    if (dt + K_LOADS - 1 < DT)
                        b[(dt + K_LOADS - 1) % K_LOADS] = es::slm_block_load<hf, 256>(from + uint32_t(dt + K_LOADS - 1) * 512u);
                    s = xmx::dpas<8, BQ, float>(s, b[dt % K_LOADS], q_rows(dt));
                }
            }
            const bool whole = is_whole(i, k0);
            es::simd<uint32_t, BQ> see = 0xffffu;
            if (!whole) {
                es::simd<uint32_t, BR> all = see_of(i, k0);
                see = m0 ? es::simd<uint32_t, BQ>(all.template select<BQ, 1>(BQ)) : es::simd<uint32_t, BQ>(all.template select<BQ, 1>(0));
            }
            const es::simd<uint32_t, 32> flags = es::slm_block_load<uint32_t, 32>(from + kTile, a64);
            if ((flags != 0u).any()) [[unlikely]] {
                // A scale of 512 or more, Inf or NaN: the whole score of that key again, in FP32.
                #pragma unroll 1
                for (int k = 0; k < BK && k0 + k <= last_key; ++k) {
                    const size_t row = size_t(k0 + k) * kv_row;
                    es::simd<hf, 4> sc = es::block_load<hf, 4>(a.Ksc + (row + size_t(kvh)) * 4, a8);
                    const es::simd<uint16_t, 4> mag = sc.template bit_cast_view<uint16_t>() & uint16_t(0x7fffu);
                    if (!(mag >= uint16_t(0x6000u)).any()) continue;
                    es::simd<int8_t, HD> x = es::block_load<int8_t, HD>(kk + row * HD, a64);
                    es::simd<float, BQ> dot = 0.0f;
                    #pragma unroll 1
                    for (int g = 0; g < DT; ++g) {
                        es::simd<float, 16> y = es::convert<float>(es::simd<int8_t, 16>(x.template select<16, 1>(g * 16))) * float(hf(sc[g >> 1]));
                        es::simd<hf, BQ * 16> q0 = (g < 4) ? (g < 2 ? (g == 0 ? q_rows(0) : q_rows(1)) : (g == 2 ? q_rows(2) : q_rows(3)))
                                                          : (g < 6 ? (g == 4 ? q_rows(4) : q_rows(5)) : (g == 6 ? q_rows(6) : q_rows(7)));
                        #pragma unroll
                        for (int r = 0; r < BQ; ++r)
                            dot[r] += es::reduce<float>(es::simd<float, 16>(es::convert<float>(es::simd<hf, 16>(q0.template select<16, 1>(r * 16))) * y), std::plus<>{});
                    }
                    const es::simd_mask<16> here = es::simd<int32_t, 16>(0, 1) == k;
                    #pragma unroll
                    for (int r = 0; r < BQ; ++r) s.template select<16, 1>(r * 16).merge(es::simd<float, 16>(float(dot[r])), here);
                }
            }
            s *= a.scale * kLog2e;
            const auto hide = [&](float with) SYCL_ESIMD_FUNCTION {
                #pragma unroll
                for (int r = 0; r < BQ; ++r) s.template select<16, 1>(r * 16).merge(with, es::unpack_mask<16>(~uint32_t(see[r]) & 0xffffu));
            };
            if (!whole) hide(kNone);
            es::simd<float, BQ> new_top = q8s8v2::fold<true>(s);
            new_top.merge(top, !(top < new_top));
            #pragma unroll
            for (int r = 0; r < BQ; ++r) s.template select<16, 1>(r * 16) -= float(new_top[r]);
            s = es::exp2(s);
            if (!whole) hide(0.0f);
            const es::simd<float, BQ> mass = q8s8v2::fold<false>(s), alpha = es::exp2(es::simd<float, BQ>(top - new_top));
            sum = sum * alpha + mass;
            top = new_top;
            const uint32_t msg = p_buf(t);
            es::slm_block_store<hf, BQ * 16>(msg + uint32_t(m0) * BK * uint32_t(sizeof(hf)), es::simd<hf, BQ * 16>(es::convert<hf>(s)), a64);
            es::slm_block_store<float, BQ>(msg + BR * BK * uint32_t(sizeof(hf)) + uint32_t(m0) * 4u, alpha, a4);
            if (t + 1 == n) es::slm_block_store<float, BQ>(end_at + uint32_t(m0) * 4u, sum, a4);
        };

        const int half = role & 1;                      // V: columns 0 .. 63 or 64 .. 127
        const auto scale_rows = [&](es::simd<float, BR> f) SYCL_ESIMD_FUNCTION {
            #pragma unroll
            for (int r = 0; r < BQ; ++r) {
                const float f0 = f[r];
                #pragma unroll
                for (int dt = 0; dt < VT; ++dt) state[dt].template select<16, 1>(r * 16) *= f0;
            }
            if (upper)
                #pragma unroll
                for (int r = 0; r < BQ; ++r) {
                    const float f1 = f[BQ + r];
                    #pragma unroll
                    for (int dt = 0; dt < VT; ++dt) state[VT + dt].template select<16, 1>(r * 16) *= f1;
                }
        };
        const auto ask_v = [&](int t) SYCL_ESIMD_FUNCTION {   // before the barrier, which hides the latency
            if (t >= n) return;
            const int k0 = first_key(begin + t);
            const unsigned v_pitch = unsigned(kv_row * HD) - 1u;
            held = esx::lsc_load_2d<int8_t, 64, BK>(vv, v_pitch, unsigned(last_key), v_pitch, half * 64, k0);
            const es::simd<int32_t, BK> keys = es::simd<int32_t, BK>(0, 1) + k0;
            held_sc = es::gather<uint32_t, BK>(reinterpret_cast<const uint32_t*>(a.Vsc + size_t(kvh) * 4 + half * 2) + size_t(k0) * kv_row * 2,
                                                                es::simd<uint32_t, BK>(0u, uint32_t(kv_row) * 8u), keys <= last_key, es::simd<uint32_t, BK>(0u));
        };
        const auto pv_step = [&](int t) SYCL_ESIMD_FUNCTION {
            const int i = begin + t, k0 = first_key(i);
            const uint32_t msg = p_buf(t);
            es::simd<hf, BR * 16> p = hf(0.0f);
            p.template select<BQ * 16, 1>(0) = es::slm_block_load<hf, BQ * 16>(msg, a64);
            if (upper) p.template select<BQ * 16, 1>(BQ * 16) = es::slm_block_load<hf, BQ * 16>(msg + BQ * BK * uint32_t(sizeof(hf)), a64);
            es::simd<float, BR> alpha = 1.0f;
            alpha.template select<BQ, 1>(0) = es::slm_block_load<float, BQ>(msg + BR * BK * uint32_t(sizeof(hf)), a64);
            if (upper) alpha.template select<BQ, 1>(BQ) = es::slm_block_load<float, BQ>(msg + BR * BK * uint32_t(sizeof(hf)) + BQ * 4u, a4);
            if ((alpha != 1.0f).any()) scale_rows(alpha);   // rare once the largest score is found

            const es::simd<uint16_t, BK * 2> mag = held_sc.template bit_cast_view<uint16_t>() & uint16_t(0x7fffu);
            const bool big = (mag >= uint16_t(0x5c00u)).any();       // 256 or more: the factor kUp goes to V then
            const float pf = big ? 1.0f : kUp;
            es::simd<uint32_t, BR> see = 0xffffu;
            const bool odd = (mag >= uint16_t(0x7c00u)).any();
            if (odd) [[unlikely]]
                if (!is_whole(i, k0)) see = see_of(i, k0);
            #pragma unroll
            for (int g = 0; g < VT / 2; ++g) {
                const es::simd<hf, BK> by_key = es::convert<hf>(es::simd<float, BK>(
                    es::convert<float>(es::simd<hf, BK>(held_sc.template bit_cast_view<hf>().template select<BK, 2>(g))) * pf));
                es::simd<hf, BQ * 16> p0, p1 = hf(0.0f);
                #pragma unroll
                for (int r = 0; r < BQ; ++r) p0.template select<16, 1>(r * 16) = p.template select<16, 1>(r * 16) * by_key;
                if (upper)
                    #pragma unroll
                    for (int r = 0; r < BQ; ++r) p1.template select<16, 1>(r * 16) = p.template select<16, 1>((BQ + r) * 16) * by_key;
                if (odd) [[unlikely]] {                // 0 * Inf of a key that the row does not see
                    #pragma unroll
                    for (int r = 0; r < BQ; ++r) {
                        p0.template select<16, 1>(r * 16).merge(hf(0.0f), es::unpack_mask<16>(~uint32_t(see[r]) & 0xffffu));
                        p1.template select<16, 1>(r * 16).merge(hf(0.0f), es::unpack_mask<16>(~uint32_t(see[BQ + r]) & 0xffffu));
                    }
                }
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    es::simd<hf, 256> b;
                    #pragma unroll
                    for (int k = 0; k < BK; ++k)
                        b.template select<16, 2>((k >> 1) * 32 + (k & 1)) = es::convert<hf>(es::simd<int8_t, 16>(held.template select<16, 1>(k * 64 + (g * 2 + j) * 16)));
                    if (big) [[unlikely]] b *= hf(kUp);
                    state[g * 2 + j] = xmx::dpas<8, BQ, float>(state[g * 2 + j], b, p0);
                    if (upper) state[VT + g * 2 + j] = xmx::dpas<8, BQ, float>(state[VT + g * 2 + j], b, p1);
                }
            }
        };

        #pragma unroll
        for (int j = 0; j <= AHEAD; ++j)
            if (j > 0 || !is_k) prefetch(j);
        if (is_k) {
            ask_k(0);
            stage(0);
            ask_k(1);
            if (scores) {
                const unsigned q_pitch = unsigned(a.n_heads * HD) * unsigned(sizeof(float)) - 1u;
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt)
                    state[dt >> 1].template bit_cast_view<hf>().template select<BQ * 16, 1>((dt & 1) * BQ * 16) = es::convert<hf>(es::simd<float, BQ * 16>(
                        esx::lsc_load_2d<float, 16, BQ>(a.Q + size_t(qh) * HD, q_pitch, unsigned(a.M) - 1u, q_pitch, dt * 16, m0)));
            }
        } else {
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt) state[dt] = 0.0f;
            ask_v(0);
        }
        es::barrier();                                  // the first tile is staged

        #pragma unroll 1
        for (int t = 0; t < n; ++t) {                   // K of t + 1 is written, K of t read, P of t written, P of t - 1 read
            prefetch(t + 1 + AHEAD);
            if (is_k) {
                if constexpr ((ABL & 2) == 0) { if (scores) qk_step(t); }
                stage(t + 1);
                ask_k(t + 2);
            } else if (t > 0) {
                if constexpr ((ABL & 1) == 0) pv_step(t - 1);
                ask_v(t);
            }
            es::barrier();
        }

        if (!is_k && n > 0) {                           // the last tile, and the rows with a NaN
            pv_step(n - 1);
            es::simd<float, BR> f = 1.0f / kUp;
            if (a.splits == 1) {
                es::simd<float, BR> mass = 0.0f;
                mass.template select<BQ, 1>(0) = es::slm_block_load<float, BQ>(end_at, a64);
                if (upper) mass.template select<BQ, 1>(BQ) = es::slm_block_load<float, BQ>(end_at + BQ * 4u, a4);
                #pragma unroll
                for (int r = 0; r < BR; ++r) {
                    const float v = mass[r];
                    f[r] = (v != v) ? v : (v > 0.0f ? (1.0f / kUp) / v : 0.0f);
                }
            }
            scale_rows(f);
        }
        if (!is_k) {
            uint32_t nan_rows = 0u;
            if (a.splits > 1)
                #pragma unroll
                for (int r = 0; r < BQ; ++r) {
                    es::simd<float, 16> z0 = 0.0f, z1 = 0.0f;   // x * 0 is a NaN for an Inf or a NaN
                    #pragma unroll
                    for (int dt = 0; dt < VT; ++dt) {
                        const es::simd<float, 16> x0 = state[dt].template select<16, 1>(r * 16), x1 = state[VT + dt].template select<16, 1>(r * 16);
                        z0.merge(1.0f, x0 != x0);
                        z1.merge(1.0f, x1 != x1);
                    }
                    nan_rows |= uint32_t((z0 != 0.0f).any() ? 1u : 0u) << r | uint32_t((z1 != 0.0f).any() ? 1u : 0u) << (BQ + r);
                }
            es::slm_scalar_store<uint32_t>(end_at + 64u + uint32_t(half) * 4u, nan_rows);
        }
        es::barrier();

        if (is_k) {
            // GqaSplitKMergeKernel drops a partition without mass: a NaN must leave through a mass of 1 at +Inf, in both halves.
            uint32_t spoil = 0u;
            top *= kLn2;
            if (a.splits > 1 && scores) {
                const es::simd<uint32_t, 2> nans = es::slm_block_load<uint32_t, 2>(end_at + 64u, a8);
                const uint32_t nan_acc = ((uint32_t(nans[0]) | uint32_t(nans[1])) >> m0) & 0xffu;
                spoil = es::pack_mask(es::simd_mask<BQ>(sum != sum)) | (es::pack_mask(es::simd_mask<BQ>(sum == 0.0f)) & nan_acc);
                if (spoil) [[unlikely]] {
                    const es::simd_mask<BQ> rows = es::unpack_mask<BQ>(spoil);
                    top.merge(std::numeric_limits<float>::infinity(), rows);
                    sum.merge(1.0f, rows);
                }
            }
            es::slm_scalar_store<uint32_t>(end_at + 72u + uint32_t(role) * 4u, spoil << m0);
        }
        es::barrier();                                  // the rows to spoil are known

        if (is_k) {
            if (a.splits > 1 && scores) {
                es::simd<float, BQ * 2> v;
                v.template select<BQ, 2>(0) = top;
                v.template select<BQ, 2>(1) = sum;
                const unsigned pitch = unsigned(a.n_heads * 2) * unsigned(sizeof(float)) * unsigned(a.splits) - 1u;
                esx::lsc_store_2d<float, 2, BQ>(a.ms, pitch, unsigned(a.M) - 1u, pitch, (qh * a.splits + sp) * 2, m0, v);
            }
        } else {
            const es::simd<uint32_t, 2> two = es::slm_block_load<uint32_t, 2>(end_at + 72u, a8);
            const uint32_t spoil = uint32_t(two[0]) | uint32_t(two[1]);
            if (spoil) [[unlikely]] {
                const float qnan = std::numeric_limits<float>::quiet_NaN();
                #pragma unroll
                for (int r = 0; r < BQ; ++r) {
                    if ((spoil >> r) & 1u)
                        #pragma unroll
                        for (int dt = 0; dt < VT; ++dt) state[dt].template select<16, 1>(r * 16) = qnan;
                    if ((spoil >> (BQ + r)) & 1u)
                        #pragma unroll
                        for (int dt = 0; dt < VT; ++dt) state[VT + dt].template select<16, 1>(r * 16) = qnan;
                }
            }
            const unsigned o_pitch = unsigned(a.n_heads * HD) * unsigned(sizeof(float)) * unsigned(a.splits) - 1u;
            float* const o = a.out + size_t(qh * a.splits + sp) * HD + half * (HD / 2);
            #pragma unroll
            for (int dt = 0; dt < VT; ++dt) {
                esx::lsc_store_2d<float, 16, BQ>(o, o_pitch, unsigned(a.M) - 1u, o_pitch, dt * 16, 0, state[dt]);
                if (upper) esx::lsc_store_2d<float, 16, BQ>(o, o_pitch, unsigned(a.M) - 1u, o_pitch, dt * 16, BQ, state[VT + dt]);
            }
        }
    }
};

// EsimdGqa16M1S8Kernel for each of a few rows: a thread takes eight heads of one row, which all see the keys 0 .. kv_pos + m. The threads
// of a split read the same tiles. Linear history only.
template <int AHEAD = 1>
struct EsimdGqa16RowsS8Kernel {
    static constexpr int kWg = 8, kWgSplits = 4, kHeadGroups = 2, BQ = 8, BK = q8s8::kKeys, HD = 128;
    static constexpr uint32_t kSlm = kWg * q8s8::kThreadSlm;
    static_assert(kSlm <= 32768);
    GqaXmxQ8Args a;

    static sycl::nd_range<3> range(const GqaXmxQ8Args& a) {
        return {{size_t(a.n_kv_heads), size_t((a.splits + kWgSplits - 1) / kWgSplits) * size_t(a.M), size_t(kWg)}, {1, 1, size_t(kWg)}};
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        es::slm_init<kSlm>();
        const int kvh = int(it.get_group(0)), tid = int(it.get_local_id(2)), hg = tid & 1, m = int(it.get_group(1)) % a.M;
        const int sp = int(it.get_group(1)) / a.M * kWgSplits + (tid >> 1);
        if (sp >= a.splits || a.n_kv_heads != 2) return;
        const size_t h0 = size_t(kvh * kXmxRatio + hg * BQ), row = size_t(m) * size_t(a.n_heads);
        const size_t slot = (row + h0) * size_t(a.splits) + size_t(sp);
        const int pos = a.kv_pos + m;
        const q8s8::Cache c{reinterpret_cast<const uint32_t*>(a.K + size_t(kvh) * HD), a.V + size_t(kvh) * HD, a.Ksc + size_t(kvh) * 4,
                            a.Vsc + size_t(kvh) * 4, unsigned(2 * HD) - 1u, 16u, pos};
        const auto fetch = [&](int k0) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
            const auto* base = hg ? reinterpret_cast<const uint32_t*>(c.v) : c.k;
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                esx::lsc_prefetch_2d<uint32_t, 16, BK, 1, esx::cache_hint::cached, esx::cache_hint::cached>(
                    base, c.pitch, unsigned(c.last), c.pitch, j * 16, k0);
            if (k0 + BK > c.last) return;
            const auto* p = reinterpret_cast<const uint8_t*>(hg ? c.v_sc : c.k_sc) + size_t(k0) * 16u;
            es::prefetch(reinterpret_cast<const uint32_t*>(p), es::simd<uint32_t, 8>(0u, 64u),
                         es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>});
        };
        const auto tile = [&](q8s8::Run& run, const q8s8::QSteps& q_step, uint32_t slm, const es::simd<uint32_t, BQ>& see, int k0)
                              __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
            q8s8v2::tile<16, q8s8v2::kFold>(run, q_step, slm, c, see, k0);
        };
        gqa16_m1_partition<AHEAD>(a.Q + (row + h0) * HD, a.out + slot * HD, a.ms ? a.ms + slot * 2 : nullptr, a.splits, sp, std::max(0, a.window), pos,
                                  a.scale, uint32_t(tid) * q8s8::kThreadSlm, fetch, tile);
    }
};
