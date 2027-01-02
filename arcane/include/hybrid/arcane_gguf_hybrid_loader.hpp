#pragma once
// Hybrid Phase 3A: GGUF v2/v3 real-weight loader (mmap, move-only), GPT-2 byte-level
// BPE tokenizer for Qwen2.5, IKRW stage manifests, planner profile builder, and
// host embedding / final RMSNorm / parallel Q8_0-F16-F32-Q4_K-Q6_K lm_head argmax.
// Requires -Iarcane/plugins/hybrid for ikc_real_weights_common.h and Q4_K/Q6_K helpers.

#include "arcane_backend_abi.h"
#include "ikc_real_weights_common.h"
#include "ikc_q4_k_common.h"
#include "ikc_q6_k_common.h"
#include "arcane_pp_planner.hpp"

#ifndef IKC_GGML_TYPE_Q5_0
#define IKC_GGML_TYPE_Q5_0 UINT32_C(6)
#endif
#ifndef IKC_GGML_TYPE_Q5_1
#define IKC_GGML_TYPE_Q5_1 UINT32_C(7)
#endif

#ifdef _WIN32
# ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
# endif
# ifndef NOMINMAX
#  define NOMINMAX
# endif
# include <windows.h>
#else
# include <sys/mman.h>
# include <sys/stat.h>
# include <fcntl.h>
# include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace arcane::hybrid {

namespace gguf_detail {

inline uint16_t rd_u16(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 (static_cast<uint16_t>(p[1]) << 8));
}
inline uint32_t rd_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
inline uint64_t rd_u64(const uint8_t* p) {
    return static_cast<uint64_t>(rd_u32(p)) | (static_cast<uint64_t>(rd_u32(p + 4)) << 32);
}

inline std::string utf8_encode_cp(uint32_t cp) {
    std::string s;
    if (cp < 0x80u) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        s.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        s.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return s;
}

// Decode one UTF-8 codepoint at byte offset i; advances i past consumed bytes.
// Invalid sequences consume one byte and report cp = 0x110000 + byte (sentinel >= 0x110000).
inline uint32_t utf8_next(const std::string& s, size_t& i) {
    const uint8_t c0 = static_cast<uint8_t>(s[i]);
    if (c0 < 0x80u) { ++i; return c0; }
    auto cont = [&](size_t k) {
        return k < s.size() && (static_cast<uint8_t>(s[k]) & 0xC0u) == 0x80u;
    };
    if (c0 >= 0xC2u && c0 <= 0xDFu && cont(i + 1)) {
        const uint32_t cp = (static_cast<uint32_t>(c0 & 0x1Fu) << 6) |
                            static_cast<uint32_t>(static_cast<uint8_t>(s[i + 1]) & 0x3Fu);
        i += 2;
        return cp;
    }
    if (c0 >= 0xE0u && c0 <= 0xEFu && cont(i + 1) && cont(i + 2)) {
        const uint32_t cp = (static_cast<uint32_t>(c0 & 0x0Fu) << 12) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) |
                            static_cast<uint32_t>(static_cast<uint8_t>(s[i + 2]) & 0x3Fu);
        if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) { i += 3; return cp; }
    }
    if (c0 >= 0xF0u && c0 <= 0xF4u && cont(i + 1) && cont(i + 2) && cont(i + 3)) {
        const uint32_t cp = (static_cast<uint32_t>(c0 & 0x07u) << 18) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 12) |
                            (static_cast<uint32_t>(static_cast<uint8_t>(s[i + 2]) & 0x3Fu) << 6) |
                            static_cast<uint32_t>(static_cast<uint8_t>(s[i + 3]) & 0x3Fu);
        if (cp >= 0x10000u && cp <= 0x10FFFFu) { i += 4; return cp; }
    }
    ++i;
    return 0x110000u + c0;
}

// Unicode 15.0 general-category range pairs (lo, hi) for exact \p{L} and \p{N} matching.
inline constexpr uint32_t kLetterRangePairs[] = {
    0x41u,0x5Au,0x61u,0x7Au,0xAAu,0xAAu,0xB5u,0xB5u,0xBAu,0xBAu,0xC0u,0xD6u,0xD8u,0xF6u,0xF8u,0x2C1u,
    0x2C6u,0x2D1u,0x2E0u,0x2E4u,0x2ECu,0x2ECu,0x2EEu,0x2EEu,0x370u,0x374u,0x376u,0x377u,0x37Au,0x37Du,0x37Fu,0x37Fu,
    0x386u,0x386u,0x388u,0x38Au,0x38Cu,0x38Cu,0x38Eu,0x3A1u,0x3A3u,0x3F5u,0x3F7u,0x481u,0x48Au,0x52Fu,0x531u,0x556u,
    0x559u,0x559u,0x560u,0x588u,0x5D0u,0x5EAu,0x5EFu,0x5F2u,0x620u,0x64Au,0x66Eu,0x66Fu,0x671u,0x6D3u,0x6D5u,0x6D5u,
    0x6E5u,0x6E6u,0x6EEu,0x6EFu,0x6FAu,0x6FCu,0x6FFu,0x6FFu,0x710u,0x710u,0x712u,0x72Fu,0x74Du,0x7A5u,0x7B1u,0x7B1u,
    0x7CAu,0x7EAu,0x7F4u,0x7F5u,0x7FAu,0x7FAu,0x800u,0x815u,0x81Au,0x81Au,0x824u,0x824u,0x828u,0x828u,0x840u,0x858u,
    0x860u,0x86Au,0x870u,0x887u,0x889u,0x88Eu,0x8A0u,0x8C9u,0x904u,0x939u,0x93Du,0x93Du,0x950u,0x950u,0x958u,0x961u,
    0x971u,0x980u,0x985u,0x98Cu,0x98Fu,0x990u,0x993u,0x9A8u,0x9AAu,0x9B0u,0x9B2u,0x9B2u,0x9B6u,0x9B9u,0x9BDu,0x9BDu,
    0x9CEu,0x9CEu,0x9DCu,0x9DDu,0x9DFu,0x9E1u,0x9F0u,0x9F1u,0x9FCu,0x9FCu,0xA05u,0xA0Au,0xA0Fu,0xA10u,0xA13u,0xA28u,
    0xA2Au,0xA30u,0xA32u,0xA33u,0xA35u,0xA36u,0xA38u,0xA39u,0xA59u,0xA5Cu,0xA5Eu,0xA5Eu,0xA72u,0xA74u,0xA85u,0xA8Du,
    0xA8Fu,0xA91u,0xA93u,0xAA8u,0xAAAu,0xAB0u,0xAB2u,0xAB3u,0xAB5u,0xAB9u,0xABDu,0xABDu,0xAD0u,0xAD0u,0xAE0u,0xAE1u,
    0xAF9u,0xAF9u,0xB05u,0xB0Cu,0xB0Fu,0xB10u,0xB13u,0xB28u,0xB2Au,0xB30u,0xB32u,0xB33u,0xB35u,0xB39u,0xB3Du,0xB3Du,
    0xB5Cu,0xB5Du,0xB5Fu,0xB61u,0xB71u,0xB71u,0xB83u,0xB83u,0xB85u,0xB8Au,0xB8Eu,0xB90u,0xB92u,0xB95u,0xB99u,0xB9Au,
    0xB9Cu,0xB9Cu,0xB9Eu,0xB9Fu,0xBA3u,0xBA4u,0xBA8u,0xBAAu,0xBAEu,0xBB9u,0xBD0u,0xBD0u,0xC05u,0xC0Cu,0xC0Eu,0xC10u,
    0xC12u,0xC28u,0xC2Au,0xC39u,0xC3Du,0xC3Du,0xC58u,0xC5Au,0xC5Du,0xC5Du,0xC60u,0xC61u,0xC80u,0xC80u,0xC85u,0xC8Cu,
    0xC8Eu,0xC90u,0xC92u,0xCA8u,0xCAAu,0xCB3u,0xCB5u,0xCB9u,0xCBDu,0xCBDu,0xCDDu,0xCDEu,0xCE0u,0xCE1u,0xCF1u,0xCF2u,
    0xD04u,0xD0Cu,0xD0Eu,0xD10u,0xD12u,0xD3Au,0xD3Du,0xD3Du,0xD4Eu,0xD4Eu,0xD54u,0xD56u,0xD5Fu,0xD61u,0xD7Au,0xD7Fu,
    0xD85u,0xD96u,0xD9Au,0xDB1u,0xDB3u,0xDBBu,0xDBDu,0xDBDu,0xDC0u,0xDC6u,0xE01u,0xE30u,0xE32u,0xE33u,0xE40u,0xE46u,
    0xE81u,0xE82u,0xE84u,0xE84u,0xE86u,0xE8Au,0xE8Cu,0xEA3u,0xEA5u,0xEA5u,0xEA7u,0xEB0u,0xEB2u,0xEB3u,0xEBDu,0xEBDu,
    0xEC0u,0xEC4u,0xEC6u,0xEC6u,0xEDCu,0xEDFu,0xF00u,0xF00u,0xF40u,0xF47u,0xF49u,0xF6Cu,0xF88u,0xF8Cu,0x1000u,0x102Au,
    0x103Fu,0x103Fu,0x1050u,0x1055u,0x105Au,0x105Du,0x1061u,0x1061u,0x1065u,0x1066u,0x106Eu,0x1070u,0x1075u,0x1081u,0x108Eu,0x108Eu,
    0x10A0u,0x10C5u,0x10C7u,0x10C7u,0x10CDu,0x10CDu,0x10D0u,0x10FAu,0x10FCu,0x1248u,0x124Au,0x124Du,0x1250u,0x1256u,0x1258u,0x1258u,
    0x125Au,0x125Du,0x1260u,0x1288u,0x128Au,0x128Du,0x1290u,0x12B0u,0x12B2u,0x12B5u,0x12B8u,0x12BEu,0x12C0u,0x12C0u,0x12C2u,0x12C5u,
    0x12C8u,0x12D6u,0x12D8u,0x1310u,0x1312u,0x1315u,0x1318u,0x135Au,0x1380u,0x138Fu,0x13A0u,0x13F5u,0x13F8u,0x13FDu,0x1401u,0x166Cu,
    0x166Fu,0x167Fu,0x1681u,0x169Au,0x16A0u,0x16EAu,0x16F1u,0x16F8u,0x1700u,0x1711u,0x171Fu,0x1731u,0x1740u,0x1751u,0x1760u,0x176Cu,
    0x176Eu,0x1770u,0x1780u,0x17B3u,0x17D7u,0x17D7u,0x17DCu,0x17DCu,0x1820u,0x1878u,0x1880u,0x1884u,0x1887u,0x18A8u,0x18AAu,0x18AAu,
    0x18B0u,0x18F5u,0x1900u,0x191Eu,0x1950u,0x196Du,0x1970u,0x1974u,0x1980u,0x19ABu,0x19B0u,0x19C9u,0x1A00u,0x1A16u,0x1A20u,0x1A54u,
    0x1AA7u,0x1AA7u,0x1B05u,0x1B33u,0x1B45u,0x1B4Cu,0x1B83u,0x1BA0u,0x1BAEu,0x1BAFu,0x1BBAu,0x1BE5u,0x1C00u,0x1C23u,0x1C4Du,0x1C4Fu,
    0x1C5Au,0x1C7Du,0x1C80u,0x1C88u,0x1C90u,0x1CBAu,0x1CBDu,0x1CBFu,0x1CE9u,0x1CECu,0x1CEEu,0x1CF3u,0x1CF5u,0x1CF6u,0x1CFAu,0x1CFAu,
    0x1D00u,0x1DBFu,0x1E00u,0x1F15u,0x1F18u,0x1F1Du,0x1F20u,0x1F45u,0x1F48u,0x1F4Du,0x1F50u,0x1F57u,0x1F59u,0x1F59u,0x1F5Bu,0x1F5Bu,
    0x1F5Du,0x1F5Du,0x1F5Fu,0x1F7Du,0x1F80u,0x1FB4u,0x1FB6u,0x1FBCu,0x1FBEu,0x1FBEu,0x1FC2u,0x1FC4u,0x1FC6u,0x1FCCu,0x1FD0u,0x1FD3u,
    0x1FD6u,0x1FDBu,0x1FE0u,0x1FECu,0x1FF2u,0x1FF4u,0x1FF6u,0x1FFCu,0x2071u,0x2071u,0x207Fu,0x207Fu,0x2090u,0x209Cu,0x2102u,0x2102u,
    0x2107u,0x2107u,0x210Au,0x2113u,0x2115u,0x2115u,0x2119u,0x211Du,0x2124u,0x2124u,0x2126u,0x2126u,0x2128u,0x2128u,0x212Au,0x212Du,
    0x212Fu,0x2139u,0x213Cu,0x213Fu,0x2145u,0x2149u,0x214Eu,0x214Eu,0x2183u,0x2184u,0x2C00u,0x2CE4u,0x2CEBu,0x2CEEu,0x2CF2u,0x2CF3u,
    0x2D00u,0x2D25u,0x2D27u,0x2D27u,0x2D2Du,0x2D2Du,0x2D30u,0x2D67u,0x2D6Fu,0x2D6Fu,0x2D80u,0x2D96u,0x2DA0u,0x2DA6u,0x2DA8u,0x2DAEu,
    0x2DB0u,0x2DB6u,0x2DB8u,0x2DBEu,0x2DC0u,0x2DC6u,0x2DC8u,0x2DCEu,0x2DD0u,0x2DD6u,0x2DD8u,0x2DDEu,0x2E2Fu,0x2E2Fu,0x3005u,0x3006u,
    0x3031u,0x3035u,0x303Bu,0x303Cu,0x3041u,0x3096u,0x309Du,0x309Fu,0x30A1u,0x30FAu,0x30FCu,0x30FFu,0x3105u,0x312Fu,0x3131u,0x318Eu,
    0x31A0u,0x31BFu,0x31F0u,0x31FFu,0x3400u,0x4DBFu,0x4E00u,0xA48Cu,0xA4D0u,0xA4FDu,0xA500u,0xA60Cu,0xA610u,0xA61Fu,0xA62Au,0xA62Bu,
    0xA640u,0xA66Eu,0xA67Fu,0xA69Du,0xA6A0u,0xA6E5u,0xA717u,0xA71Fu,0xA722u,0xA788u,0xA78Bu,0xA7CAu,0xA7D0u,0xA7D1u,0xA7D3u,0xA7D3u,
    0xA7D5u,0xA7D9u,0xA7F2u,0xA801u,0xA803u,0xA805u,0xA807u,0xA80Au,0xA80Cu,0xA822u,0xA840u,0xA873u,0xA882u,0xA8B3u,0xA8F2u,0xA8F7u,
    0xA8FBu,0xA8FBu,0xA8FDu,0xA8FEu,0xA90Au,0xA925u,0xA930u,0xA946u,0xA960u,0xA97Cu,0xA984u,0xA9B2u,0xA9CFu,0xA9CFu,0xA9E0u,0xA9E4u,
    0xA9E6u,0xA9EFu,0xA9FAu,0xA9FEu,0xAA00u,0xAA28u,0xAA40u,0xAA42u,0xAA44u,0xAA4Bu,0xAA60u,0xAA76u,0xAA7Au,0xAA7Au,0xAA7Eu,0xAAAFu,
    0xAAB1u,0xAAB1u,0xAAB5u,0xAAB6u,0xAAB9u,0xAABDu,0xAAC0u,0xAAC0u,0xAAC2u,0xAAC2u,0xAADBu,0xAADDu,0xAAE0u,0xAAEAu,0xAAF2u,0xAAF4u,
    0xAB01u,0xAB06u,0xAB09u,0xAB0Eu,0xAB11u,0xAB16u,0xAB20u,0xAB26u,0xAB28u,0xAB2Eu,0xAB30u,0xAB5Au,0xAB5Cu,0xAB69u,0xAB70u,0xABE2u,
    0xAC00u,0xD7A3u,0xD7B0u,0xD7C6u,0xD7CBu,0xD7FBu,0xF900u,0xFA6Du,0xFA70u,0xFAD9u,0xFB00u,0xFB06u,0xFB13u,0xFB17u,0xFB1Du,0xFB1Du,
    0xFB1Fu,0xFB28u,0xFB2Au,0xFB36u,0xFB38u,0xFB3Cu,0xFB3Eu,0xFB3Eu,0xFB40u,0xFB41u,0xFB43u,0xFB44u,0xFB46u,0xFBB1u,0xFBD3u,0xFD3Du,
    0xFD50u,0xFD8Fu,0xFD92u,0xFDC7u,0xFDF0u,0xFDFBu,0xFE70u,0xFE74u,0xFE76u,0xFEFCu,0xFF21u,0xFF3Au,0xFF41u,0xFF5Au,0xFF66u,0xFFBEu,
    0xFFC2u,0xFFC7u,0xFFCAu,0xFFCFu,0xFFD2u,0xFFD7u,0xFFDAu,0xFFDCu,0x10000u,0x1000Bu,0x1000Du,0x10026u,0x10028u,0x1003Au,0x1003Cu,0x1003Du,
    0x1003Fu,0x1004Du,0x10050u,0x1005Du,0x10080u,0x100FAu,0x10280u,0x1029Cu,0x102A0u,0x102D0u,0x10300u,0x1031Fu,0x1032Du,0x10340u,0x10342u,0x10349u,
    0x10350u,0x10375u,0x10380u,0x1039Du,0x103A0u,0x103C3u,0x103C8u,0x103CFu,0x10400u,0x1049Du,0x104B0u,0x104D3u,0x104D8u,0x104FBu,0x10500u,0x10527u,
    0x10530u,0x10563u,0x10570u,0x1057Au,0x1057Cu,0x1058Au,0x1058Cu,0x10592u,0x10594u,0x10595u,0x10597u,0x105A1u,0x105A3u,0x105B1u,0x105B3u,0x105B9u,
    0x105BBu,0x105BCu,0x10600u,0x10736u,0x10740u,0x10755u,0x10760u,0x10767u,0x10780u,0x10785u,0x10787u,0x107B0u,0x107B2u,0x107BAu,0x10800u,0x10805u,
    0x10808u,0x10808u,0x1080Au,0x10835u,0x10837u,0x10838u,0x1083Cu,0x1083Cu,0x1083Fu,0x10855u,0x10860u,0x10876u,0x10880u,0x1089Eu,0x108E0u,0x108F2u,
    0x108F4u,0x108F5u,0x10900u,0x10915u,0x10920u,0x10939u,0x10980u,0x109B7u,0x109BEu,0x109BFu,0x10A00u,0x10A00u,0x10A10u,0x10A13u,0x10A15u,0x10A17u,
    0x10A19u,0x10A35u,0x10A60u,0x10A7Cu,0x10A80u,0x10A9Cu,0x10AC0u,0x10AC7u,0x10AC9u,0x10AE4u,0x10B00u,0x10B35u,0x10B40u,0x10B55u,0x10B60u,0x10B72u,
    0x10B80u,0x10B91u,0x10C00u,0x10C48u,0x10C80u,0x10CB2u,0x10CC0u,0x10CF2u,0x10D00u,0x10D23u,0x10E80u,0x10EA9u,0x10EB0u,0x10EB1u,0x10F00u,0x10F1Cu,
    0x10F27u,0x10F27u,0x10F30u,0x10F45u,0x10F70u,0x10F81u,0x10FB0u,0x10FC4u,0x10FE0u,0x10FF6u,0x11003u,0x11037u,0x11071u,0x11072u,0x11075u,0x11075u,
    0x11083u,0x110AFu,0x110D0u,0x110E8u,0x11103u,0x11126u,0x11144u,0x11144u,0x11147u,0x11147u,0x11150u,0x11172u,0x11176u,0x11176u,0x11183u,0x111B2u,
    0x111C1u,0x111C4u,0x111DAu,0x111DAu,0x111DCu,0x111DCu,0x11200u,0x11211u,0x11213u,0x1122Bu,0x1123Fu,0x11240u,0x11280u,0x11286u,0x11288u,0x11288u,
    0x1128Au,0x1128Du,0x1128Fu,0x1129Du,0x1129Fu,0x112A8u,0x112B0u,0x112DEu,0x11305u,0x1130Cu,0x1130Fu,0x11310u,0x11313u,0x11328u,0x1132Au,0x11330u,
    0x11332u,0x11333u,0x11335u,0x11339u,0x1133Du,0x1133Du,0x11350u,0x11350u,0x1135Du,0x11361u,0x11400u,0x11434u,0x11447u,0x1144Au,0x1145Fu,0x11461u,
    0x11480u,0x114AFu,0x114C4u,0x114C5u,0x114C7u,0x114C7u,0x11580u,0x115AEu,0x115D8u,0x115DBu,0x11600u,0x1162Fu,0x11644u,0x11644u,0x11680u,0x116AAu,
    0x116B8u,0x116B8u,0x11700u,0x1171Au,0x11740u,0x11746u,0x11800u,0x1182Bu,0x118A0u,0x118DFu,0x118FFu,0x11906u,0x11909u,0x11909u,0x1190Cu,0x11913u,
    0x11915u,0x11916u,0x11918u,0x1192Fu,0x1193Fu,0x1193Fu,0x11941u,0x11941u,0x119A0u,0x119A7u,0x119AAu,0x119D0u,0x119E1u,0x119E1u,0x119E3u,0x119E3u,
    0x11A00u,0x11A00u,0x11A0Bu,0x11A32u,0x11A3Au,0x11A3Au,0x11A50u,0x11A50u,0x11A5Cu,0x11A89u,0x11A9Du,0x11A9Du,0x11AB0u,0x11AF8u,0x11C00u,0x11C08u,
    0x11C0Au,0x11C2Eu,0x11C40u,0x11C40u,0x11C72u,0x11C8Fu,0x11D00u,0x11D06u,0x11D08u,0x11D09u,0x11D0Bu,0x11D30u,0x11D46u,0x11D46u,0x11D60u,0x11D65u,
    0x11D67u,0x11D68u,0x11D6Au,0x11D89u,0x11D98u,0x11D98u,0x11EE0u,0x11EF2u,0x11F02u,0x11F02u,0x11F04u,0x11F10u,0x11F12u,0x11F33u,0x11FB0u,0x11FB0u,
    0x12000u,0x12399u,0x12480u,0x12543u,0x12F90u,0x12FF0u,0x13000u,0x1342Fu,0x13441u,0x13446u,0x14400u,0x14646u,0x16800u,0x16A38u,0x16A40u,0x16A5Eu,
    0x16A70u,0x16ABEu,0x16AD0u,0x16AEDu,0x16B00u,0x16B2Fu,0x16B40u,0x16B43u,0x16B63u,0x16B77u,0x16B7Du,0x16B8Fu,0x16E40u,0x16E7Fu,0x16F00u,0x16F4Au,
    0x16F50u,0x16F50u,0x16F93u,0x16F9Fu,0x16FE0u,0x16FE1u,0x16FE3u,0x16FE3u,0x17000u,0x187F7u,0x18800u,0x18CD5u,0x18D00u,0x18D08u,0x1AFF0u,0x1AFF3u,
    0x1AFF5u,0x1AFFBu,0x1AFFDu,0x1AFFEu,0x1B000u,0x1B122u,0x1B132u,0x1B132u,0x1B150u,0x1B152u,0x1B155u,0x1B155u,0x1B164u,0x1B167u,0x1B170u,0x1B2FBu,
    0x1BC00u,0x1BC6Au,0x1BC70u,0x1BC7Cu,0x1BC80u,0x1BC88u,0x1BC90u,0x1BC99u,0x1D400u,0x1D454u,0x1D456u,0x1D49Cu,0x1D49Eu,0x1D49Fu,0x1D4A2u,0x1D4A2u,
    0x1D4A5u,0x1D4A6u,0x1D4A9u,0x1D4ACu,0x1D4AEu,0x1D4B9u,0x1D4BBu,0x1D4BBu,0x1D4BDu,0x1D4C3u,0x1D4C5u,0x1D505u,0x1D507u,0x1D50Au,0x1D50Du,0x1D514u,
    0x1D516u,0x1D51Cu,0x1D51Eu,0x1D539u,0x1D53Bu,0x1D53Eu,0x1D540u,0x1D544u,0x1D546u,0x1D546u,0x1D54Au,0x1D550u,0x1D552u,0x1D6A5u,0x1D6A8u,0x1D6C0u,
    0x1D6C2u,0x1D6DAu,0x1D6DCu,0x1D6FAu,0x1D6FCu,0x1D714u,0x1D716u,0x1D734u,0x1D736u,0x1D74Eu,0x1D750u,0x1D76Eu,0x1D770u,0x1D788u,0x1D78Au,0x1D7A8u,
    0x1D7AAu,0x1D7C2u,0x1D7C4u,0x1D7CBu,0x1DF00u,0x1DF1Eu,0x1DF25u,0x1DF2Au,0x1E030u,0x1E06Du,0x1E100u,0x1E12Cu,0x1E137u,0x1E13Du,0x1E14Eu,0x1E14Eu,
    0x1E290u,0x1E2ADu,0x1E2C0u,0x1E2EBu,0x1E4D0u,0x1E4EBu,0x1E7E0u,0x1E7E6u,0x1E7E8u,0x1E7EBu,0x1E7EDu,0x1E7EEu,0x1E7F0u,0x1E7FEu,0x1E800u,0x1E8C4u,
    0x1E900u,0x1E943u,0x1E94Bu,0x1E94Bu,0x1EE00u,0x1EE03u,0x1EE05u,0x1EE1Fu,0x1EE21u,0x1EE22u,0x1EE24u,0x1EE24u,0x1EE27u,0x1EE27u,0x1EE29u,0x1EE32u,
    0x1EE34u,0x1EE37u,0x1EE39u,0x1EE39u,0x1EE3Bu,0x1EE3Bu,0x1EE42u,0x1EE42u,0x1EE47u,0x1EE47u,0x1EE49u,0x1EE49u,0x1EE4Bu,0x1EE4Bu,0x1EE4Du,0x1EE4Fu,
    0x1EE51u,0x1EE52u,0x1EE54u,0x1EE54u,0x1EE57u,0x1EE57u,0x1EE59u,0x1EE59u,0x1EE5Bu,0x1EE5Bu,0x1EE5Du,0x1EE5Du,0x1EE5Fu,0x1EE5Fu,0x1EE61u,0x1EE62u,
    0x1EE64u,0x1EE64u,0x1EE67u,0x1EE6Au,0x1EE6Cu,0x1EE72u,0x1EE74u,0x1EE77u,0x1EE79u,0x1EE7Cu,0x1EE7Eu,0x1EE7Eu,0x1EE80u,0x1EE89u,0x1EE8Bu,0x1EE9Bu,
    0x1EEA1u,0x1EEA3u,0x1EEA5u,0x1EEA9u,0x1EEABu,0x1EEBBu,0x20000u,0x2A6DFu,0x2A700u,0x2B739u,0x2B740u,0x2B81Du,0x2B820u,0x2CEA1u,0x2CEB0u,0x2EBE0u,
    0x2F800u,0x2FA1Du,0x30000u,0x3134Au,0x31350u,0x323AFu,
};
inline constexpr uint32_t kNumberRangePairs[] = {
    0x30u,0x39u,0xB2u,0xB3u,0xB9u,0xB9u,0xBCu,0xBEu,0x660u,0x669u,0x6F0u,0x6F9u,0x7C0u,0x7C9u,0x966u,0x96Fu,
    0x9E6u,0x9EFu,0x9F4u,0x9F9u,0xA66u,0xA6Fu,0xAE6u,0xAEFu,0xB66u,0xB6Fu,0xB72u,0xB77u,0xBE6u,0xBF2u,0xC66u,0xC6Fu,
    0xC78u,0xC7Eu,0xCE6u,0xCEFu,0xD58u,0xD5Eu,0xD66u,0xD78u,0xDE6u,0xDEFu,0xE50u,0xE59u,0xED0u,0xED9u,0xF20u,0xF33u,
    0x1040u,0x1049u,0x1090u,0x1099u,0x1369u,0x137Cu,0x16EEu,0x16F0u,0x17E0u,0x17E9u,0x17F0u,0x17F9u,0x1810u,0x1819u,0x1946u,0x194Fu,
    0x19D0u,0x19DAu,0x1A80u,0x1A89u,0x1A90u,0x1A99u,0x1B50u,0x1B59u,0x1BB0u,0x1BB9u,0x1C40u,0x1C49u,0x1C50u,0x1C59u,0x2070u,0x2070u,
    0x2074u,0x2079u,0x2080u,0x2089u,0x2150u,0x2182u,0x2185u,0x2189u,0x2460u,0x249Bu,0x24EAu,0x24FFu,0x2776u,0x2793u,0x2CFDu,0x2CFDu,
    0x3007u,0x3007u,0x3021u,0x3029u,0x3038u,0x303Au,0x3192u,0x3195u,0x3220u,0x3229u,0x3248u,0x324Fu,0x3251u,0x325Fu,0x3280u,0x3289u,
    0x32B1u,0x32BFu,0xA620u,0xA629u,0xA6E6u,0xA6EFu,0xA830u,0xA835u,0xA8D0u,0xA8D9u,0xA900u,0xA909u,0xA9D0u,0xA9D9u,0xA9F0u,0xA9F9u,
    0xAA50u,0xAA59u,0xABF0u,0xABF9u,0xFF10u,0xFF19u,0x10107u,0x10133u,0x10140u,0x10178u,0x1018Au,0x1018Bu,0x102E1u,0x102FBu,0x10320u,0x10323u,
    0x10341u,0x10341u,0x1034Au,0x1034Au,0x103D1u,0x103D5u,0x104A0u,0x104A9u,0x10858u,0x1085Fu,0x10879u,0x1087Fu,0x108A7u,0x108AFu,0x108FBu,0x108FFu,
    0x10916u,0x1091Bu,0x109BCu,0x109BDu,0x109C0u,0x109CFu,0x109D2u,0x109FFu,0x10A40u,0x10A48u,0x10A7Du,0x10A7Eu,0x10A9Du,0x10A9Fu,0x10AEBu,0x10AEFu,
    0x10B58u,0x10B5Fu,0x10B78u,0x10B7Fu,0x10BA9u,0x10BAFu,0x10CFAu,0x10CFFu,0x10D30u,0x10D39u,0x10E60u,0x10E7Eu,0x10F1Du,0x10F26u,0x10F51u,0x10F54u,
    0x10FC5u,0x10FCBu,0x11052u,0x1106Fu,0x110F0u,0x110F9u,0x11136u,0x1113Fu,0x111D0u,0x111D9u,0x111E1u,0x111F4u,0x112F0u,0x112F9u,0x11450u,0x11459u,
    0x114D0u,0x114D9u,0x11650u,0x11659u,0x116C0u,0x116C9u,0x11730u,0x1173Bu,0x118E0u,0x118F2u,0x11950u,0x11959u,0x11C50u,0x11C6Cu,0x11D50u,0x11D59u,
    0x11DA0u,0x11DA9u,0x11F50u,0x11F59u,0x11FC0u,0x11FD4u,0x12400u,0x1246Eu,0x16A60u,0x16A69u,0x16AC0u,0x16AC9u,0x16B50u,0x16B59u,0x16B5Bu,0x16B61u,
    0x16E80u,0x16E96u,0x1D2C0u,0x1D2D3u,0x1D2E0u,0x1D2F3u,0x1D360u,0x1D378u,0x1D7CEu,0x1D7FFu,0x1E140u,0x1E149u,0x1E2F0u,0x1E2F9u,0x1E4F0u,0x1E4F9u,
    0x1E8C7u,0x1E8CFu,0x1E950u,0x1E959u,0x1EC71u,0x1ECABu,0x1ECADu,0x1ECAFu,0x1ECB1u,0x1ECB4u,0x1ED01u,0x1ED2Du,0x1ED2Fu,0x1ED3Du,0x1F100u,0x1F10Cu,
    0x1FBF0u,0x1FBF9u,
};

template <size_t N>
inline bool in_range_pairs(uint32_t cp, const uint32_t (&pairs)[N]) {
    size_t lo = 0, hi = N / 2u;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2u;
        if (cp < pairs[2u * mid]) hi = mid;
        else if (cp > pairs[2u * mid + 1u]) lo = mid + 1u;
        else return true;
    }
    return false;
}

inline bool is_newline_cp(uint32_t cp) {
    return cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' || cp == 0x2028u || cp == 0x2029u;
}

// Unicode White_Space (\s in Unicode-aware regex engines).
inline bool is_space_cp(uint32_t cp) {
    if (cp == 0x20u || (cp >= 0x09u && cp <= 0x0Du) || cp == 0x85u || cp == 0xA0u || cp == 0x1680u)
        return true;
    return (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x2028u || cp == 0x2029u ||
           cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u;
}

inline bool is_number_cp(uint32_t cp) {
    return cp < 0x110000u && in_range_pairs(cp, kNumberRangePairs);
}

inline bool is_letter_cp(uint32_t cp) {
    return cp < 0x110000u && in_range_pairs(cp, kLetterRangePairs);
}

struct Reader {
    const uint8_t* base = nullptr;
    size_t size = 0;
    size_t pos = 0;

    void require(size_t n) const {
        if (pos > size || n > size - pos) throw std::runtime_error("GGUF truncated (bounds check)");
    }
    uint8_t u8() { require(1); return base[pos++]; }
    uint16_t u16() { require(2); uint16_t v = rd_u16(base + pos); pos += 2; return v; }
    uint32_t u32() { require(4); uint32_t v = rd_u32(base + pos); pos += 4; return v; }
    uint64_t u64() { require(8); uint64_t v = rd_u64(base + pos); pos += 8; return v; }
    float f32() { uint32_t u = u32(); float f; std::memcpy(&f, &u, 4); return f; }
    double f64() { uint64_t u = u64(); double d; std::memcpy(&d, &u, 8); return d; }
    std::string str() {
        const uint64_t n64 = u64();
        if (n64 > std::numeric_limits<size_t>::max()) throw std::runtime_error("GGUF string length overflow");
        const size_t n = static_cast<size_t>(n64);
        require(n);
        std::string s(reinterpret_cast<const char*>(base + pos), n);
        pos += n;
        return s;
    }
};

} // namespace gguf_detail

class GgufHybridLoader {
public:
    GgufHybridLoader() = default;
    explicit GgufHybridLoader(const std::string& path) { load(path); }

    ~GgufHybridLoader() { reset(); }

    GgufHybridLoader(const GgufHybridLoader&) = delete;
    GgufHybridLoader& operator=(const GgufHybridLoader&) = delete;

    GgufHybridLoader(GgufHybridLoader&& o) noexcept { move_from(std::move(o)); }
    GgufHybridLoader& operator=(GgufHybridLoader&& o) noexcept {
        if (this != &o) {
            reset();
            move_from(std::move(o));
        }
        return *this;
    }

    void load(const std::string& path) {
        reset();
        path_ = path;
#ifdef _WIN32
        const int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        HANDLE fh = INVALID_HANDLE_VALUE;
        if (wlen > 0) {
            std::wstring wpath(static_cast<size_t>(wlen), L'\0');
            if (MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen) > 0) {
                fh = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            }
        }
        if (fh == INVALID_HANDLE_VALUE)
            throw std::runtime_error("cannot open GGUF: " + path);
        LARGE_INTEGER fsz{};
        if (!GetFileSizeEx(fh, &fsz) || fsz.QuadPart <= 0 ||
            static_cast<uint64_t>(fsz.QuadPart) > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            CloseHandle(fh);
            throw std::runtime_error("invalid GGUF file size: " + path);
        }
        const size_t size = static_cast<size_t>(fsz.QuadPart);
        HANDLE mh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mh) {
            CloseHandle(fh);
            throw std::runtime_error("CreateFileMappingW failed for GGUF: " + path);
        }
        void* m = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
        if (!m) {
            CloseHandle(mh);
            CloseHandle(fh);
            throw std::runtime_error("MapViewOfFile failed for GGUF: " + path);
        }
        file_handle_ = fh;
        map_handle_ = mh;
        map_ = m;
        map_size_ = size;
#else
        int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("cannot open GGUF: " + path);
        struct stat st {};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0 ||
            static_cast<uint64_t>(st.st_size) > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            ::close(fd);
            throw std::runtime_error("invalid GGUF file size: " + path);
        }
        const size_t size = static_cast<size_t>(st.st_size);
        void* m = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) {
            ::close(fd);
            throw std::runtime_error("mmap failed for GGUF: " + path);
        }
        fd_ = fd;
        map_ = m;
        map_size_ = size;
#endif
        try {
            parse();
        } catch (...) {
            reset();
            throw;
        }
    }

    const std::string& arch() const { return arch_; }
    const std::string& model_name() const { return model_name_; }
    const std::string& tokenizer_model() const { return tokenizer_model_; }
    uint32_t n_layers() const { return n_layers_; }
    uint32_t hidden() const { return hidden_; }
    uint32_t ffn_dim() const { return ffn_dim_; }
    uint32_t n_heads() const { return n_heads_; }
    uint32_t n_kv_heads() const { return n_kv_heads_; }
    uint32_t head_dim() const { return head_dim_; }
    uint32_t q_dim() const { return n_heads_ * head_dim_; }
    uint32_t n_experts() const { return n_experts_; }
    uint32_t top_k() const { return top_k_; }
    uint32_t expert_ffn_dim() const { return expert_ffn_dim_; }
    bool is_moe() const { return n_experts_ > 0u; }
    uint32_t vocab_size() const { return vocab_size_; }
    float rms_eps() const { return rms_eps_; }
    float rope_theta() const { return rope_theta_; }
    bool rope_neox() const { return rope_neox_; }
    uint32_t bos_id() const { return bos_id_; }
    uint32_t eos_id() const { return eos_id_; }
    bool has_bos() const { return has_bos_; }
    bool has_eos() const { return has_eos_; }
    bool add_bos() const { return add_bos_; }

    const IkcRealTensorDesc& token_embedding() const { return token_embd_; }
    const IkcRealTensorDesc& output_norm() const { return output_norm_; }
    const IkcRealTensorDesc& lm_head() const { return lm_head_; }
    const std::vector<IkcRealLayerDesc>& layers() const { return layers_; }

    ModelProfile build_model_profile(uint32_t ctx_tokens, bool include_lm_head_on_last = true) const {
        ModelProfile m;
        m.model_name = model_name_.empty() ? arch_ : model_name_;
        m.hidden_size = hidden_;
        m.vocab_size = vocab_size_;
        m.embedding_bytes = 0;
        m.lm_head_bytes = include_lm_head_on_last
            ? (lm_head_.bytes + output_norm_.bytes + static_cast<uint64_t>(hidden_) * 4u +
               static_cast<uint64_t>(std::min<uint32_t>(vocab_size_, 2048u)) * 12u + 12u)
            : 0;
        m.kv_overhead_bytes = 0;
        m.scratch_bytes = 16ULL * kPlannerMiB;
        m.default_ctx_tokens = ctx_tokens ? ctx_tokens : 4096u;
        m.default_slots = 1;
        m.layers.resize(n_layers_);
        const uint64_t kv_bpt = uint64_t{2} * n_kv_heads_ * head_dim_ * 2u;  // K+V, 16-bit
        for (uint32_t l = 0; l < n_layers_; ++l) {
            const IkcRealLayerDesc& d = layers_[l];
            uint64_t wb = 0;
            for (const IkcRealTensorDesc* t : layer_tensors(d)) wb += t->bytes;
            uint64_t macs = 0;
            if (n_experts_ > 0u) {
                for (const IkcRealTensorDesc* t : {&d.wq, &d.wk, &d.wv, &d.wo, &d.ffn_router})
                    macs += uint64_t{t->rows} * t->cols;
                macs += uint64_t{top_k_} * (2ULL * expert_ffn_dim_ * hidden_ + uint64_t{hidden_} * expert_ffn_dim_);
            } else {
                for (const IkcRealTensorDesc* t : {&d.wq, &d.wk, &d.wv, &d.wo, &d.w_gate, &d.w_up, &d.w_down})
                    macs += uint64_t{t->rows} * t->cols;
            }
            LayerProfile lp;
            lp.layer_idx = l;
            lp.weight_bytes = wb;
            lp.kv_bytes_per_token = kv_bpt;
            lp.compute_flops_per_token = 2.0 * static_cast<double>(macs) + 8.0 * hidden_;
            lp.is_swa = false;
            lp.is_moe = (n_experts_ > 0u);
            m.layers[l] = lp;
        }
        return m;
    }

    IkcRealWeightManifest build_pool_manifest() const {
        IkcRealWeightManifest m{};
        fill_manifest_header(m);
        m.layers = nullptr;
        m.layer_count = 0;
        return m;
    }

    IkcRealWeightManifest build_stage_manifest(uint32_t layer_begin, uint32_t layer_end,
                                               std::vector<IkcRealLayerDesc>& storage,
                                               bool include_lm_head = false) const {
        if (include_lm_head && layer_end != n_layers_)
            throw std::invalid_argument("build_stage_manifest: lm_head only allowed on final layer range");
        if (!(layer_begin < layer_end) || layer_end > n_layers_)
            throw std::out_of_range("build_stage_manifest: invalid layer range");
        storage.assign(layers_.begin() + layer_begin, layers_.begin() + layer_end);
        IkcRealWeightManifest m{};
        fill_manifest_header(m);
#ifdef IKC_LM_HEAD_CAP_KEY
        if (include_lm_head) {
            m.output_norm = output_norm_;
            m.lm_head = lm_head_;
        } else {
            m.output_norm = IkcRealTensorDesc{};
            m.lm_head = IkcRealTensorDesc{};
        }
#else
        (void)include_lm_head;
#endif
        m.layers = storage.data();
        m.layer_count = storage.size();
        return m;
    }

    void dequant_row(const IkcRealTensorDesc& t, uint32_t row, float* out) const {
        size_t rb = 0;
        if (!t.data || !out || row >= t.rows || !ikc_real_row_bytes(t.ggml_type, t.cols, &rb) || rb == 0)
            throw std::invalid_argument("dequant_row: invalid tensor descriptor or row");
        if (uint64_t{row} >= t.bytes / static_cast<uint64_t>(rb))
            throw std::out_of_range("dequant_row: row byte offset exceeds tensor bytes");
        const uint8_t* src = static_cast<const uint8_t*>(t.data) + static_cast<size_t>(row) * rb;
        dequant_buf(src, t.ggml_type, t.cols, out);
    }

    void embed_tokens(const std::vector<int32_t>& ids, float* out) const {
        if (!out) throw std::invalid_argument("embed_tokens: null output");
        const size_t row_floats = hidden_;
        for (size_t i = 0; i < ids.size(); ++i) {
            const int32_t id = ids[i];
            if (id < 0 || static_cast<uint32_t>(id) >= token_embd_.rows)
                throw std::out_of_range("embed_tokens: token id out of range");
            dequant_row(token_embd_, static_cast<uint32_t>(id), out + i * row_floats);
        }
    }

    std::vector<float> embed_tokens(const std::vector<int32_t>& ids) const {
        std::vector<float> out(ids.size() * static_cast<size_t>(hidden_));
        embed_tokens(ids, out.data());
        return out;
    }

    void final_rmsnorm(float* x) const {
        if (!x) throw std::invalid_argument("final_rmsnorm: null x");
        const uint8_t* wbytes = static_cast<const uint8_t*>(output_norm_.data);
        if (!wbytes) throw std::runtime_error("final_rmsnorm: null output_norm data");
        for (uint32_t i = 0; i < hidden_; ++i) {
            if (!std::isfinite(x[i]))
                throw std::runtime_error("final_rmsnorm: nonfinite input x[" + std::to_string(i) + "]");
        }
        float sum = 0.0f;
        for (uint32_t i = 0; i < hidden_; ++i) {
            sum += x[i] * x[i];
            if (!std::isfinite(sum))
                throw std::runtime_error("final_rmsnorm: nonfinite sum");
        }
        if (!std::isfinite(sum))
            throw std::runtime_error("final_rmsnorm: nonfinite reduced sum");
        const float mean = sum / static_cast<float>(hidden_);
        if (!std::isfinite(mean))
            throw std::runtime_error("final_rmsnorm: nonfinite mean");
        const float denom = mean + rms_eps_;
        if (!std::isfinite(denom))
            throw std::runtime_error("final_rmsnorm: nonfinite denom");
        const float inv = 1.0f / std::sqrt(denom);
        if (!std::isfinite(inv) || !(inv > 0.0f))
            throw std::runtime_error("final_rmsnorm: nonfinite or non-positive inv");
        for (uint32_t i = 0; i < hidden_; ++i) {
            float wi;
            std::memcpy(&wi, wbytes + i * 4, 4);
            if (!std::isfinite(wi))
                throw std::runtime_error("final_rmsnorm: nonfinite output_norm[" + std::to_string(i) + "]");
            const float out = x[i] * inv * wi;
            if (!std::isfinite(out))
                throw std::runtime_error("final_rmsnorm: nonfinite output at " + std::to_string(i));
            x[i] = out;
        }
    }

    bool lm_head_argmax(const float* x, uint32_t& best_id, float& best_logit,
                        std::vector<float>* logits_out = nullptr, std::string* err = nullptr) const {
        if (err) err->clear();
        auto fail = [&](const std::string& msg) {
            if (err) *err = msg;
            return false;
        };
        if (!x) return fail("lm_head_argmax: null input activation");
        if (lm_head_.cols != hidden_ || lm_head_.rows != vocab_size_ || !vocab_size_)
            return fail("lm_head_argmax: incompatible lm_head shape");
        for (uint32_t i = 0; i < hidden_; ++i) {
            if (!std::isfinite(x[i]))
                return fail("lm_head_argmax: nonfinite input activation at column " +
                            std::to_string(i));
        }
        const uint8_t* norm_w = static_cast<const uint8_t*>(output_norm_.data);
        if (!norm_w) return fail("lm_head_argmax: null output_norm data");
        for (uint32_t i = 0; i < hidden_; ++i) {
            float wi;
            std::memcpy(&wi, norm_w + i * 4, 4);
            if (!std::isfinite(wi))
                return fail("lm_head_argmax: nonfinite output_norm[" +
                            std::to_string(i) + "]");
        }

        std::vector<float> logits(vocab_size_);
        unsigned nt = std::thread::hardware_concurrency();
        if (nt == 0) nt = 4;
        nt = std::max(1u, std::min(8u, nt));
        if (nt > vocab_size_) nt = vocab_size_;

        auto worker = [this, x, &logits](uint32_t r0, uint32_t r1) {
            for (uint32_t r = r0; r < r1; ++r) logits[r] = dot_row(lm_head_, r, x);
        };

        std::vector<std::thread> threads;
        threads.reserve(nt > 0 ? nt - 1 : 0);
        try {
            const uint32_t per = vocab_size_ / nt;
            uint32_t r0 = 0;
            for (unsigned t = 0; t + 1 < nt; ++t) {
                const uint32_t r1 = r0 + per;
                threads.emplace_back(worker, r0, r1);
                r0 = r1;
            }
            worker(r0, vocab_size_);
        } catch (...) {
            for (auto& th : threads) if (th.joinable()) th.join();
            throw;
        }
        for (auto& th : threads) th.join();

        for (uint32_t r = 0; r < vocab_size_; ++r) {
            if (!std::isfinite(logits[r]))
                return fail("lm_head_argmax: nonfinite logit at row " + std::to_string(r));
        }
        best_id = 0;
        best_logit = logits[0];
        for (uint32_t r = 1; r < vocab_size_; ++r) {
            if (logits[r] > best_logit) { best_logit = logits[r]; best_id = r; }
        }
        if (!std::isfinite(best_logit))
            return fail("lm_head_argmax: nonfinite best_logit");
        if (logits_out) *logits_out = std::move(logits);
        return true;
    }

    // ---------------- GPT-2 byte-level BPE tokenizer ----------------

    bool has_special_token(const std::string& s) const {
        return vocab_.find(s) != vocab_.end();
    }

    std::vector<int32_t> encode(const std::string& text, bool add_bos_flag = false) const {
        std::vector<int32_t> out;
        if (add_bos_flag) {
            if (!has_bos_ || static_cast<size_t>(bos_id_) >= vocab_size_)
                throw std::runtime_error("encode: add_bos requested but bos_token_id is missing or invalid");
            out.push_back(static_cast<int32_t>(bos_id_));
        }
        size_t pos = 0;
        while (pos < text.size()) {
            size_t best_pos = std::string::npos;
            const SpecialTok* best_sp = nullptr;
            for (const auto& sp : specials_) {
                const size_t p = text.find(sp.lit, pos);
                if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
                    best_pos = p;
                    best_sp = &sp;
                }
            }
            const size_t seg_end = best_sp ? best_pos : text.size();
            if (seg_end > pos) {
                std::vector<int32_t> seg_ids = encode_segment(text.substr(pos, seg_end - pos));
                out.insert(out.end(), seg_ids.begin(), seg_ids.end());
            }
            if (!best_sp) break;
            out.push_back(best_sp->id);
            pos = best_pos + best_sp->lit.size();
        }
        return out;
    }

    std::string decode(const std::vector<int32_t>& ids, bool skip_special = true) const {
        std::string raw;
        for (int32_t id : ids) {
            if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size())
                throw std::out_of_range("decode: token id out of range");
            if (skip_special && special_ids_.count(id)) continue;
            const std::string& tok = id_to_token_[static_cast<size_t>(id)];
            if (special_ids_.count(id)) {
                raw += tok;  // literal special token text (e.g. "<|im_end|>")
                continue;
            }
            size_t i = 0;
            while (i < tok.size()) {
                const size_t start = i;
                const uint32_t cp = gguf_detail::utf8_next(tok, i);
                if (cp < cp_to_byte_.size() && cp_to_byte_[cp] >= 0) {
                    raw.push_back(static_cast<char>(cp_to_byte_[cp]));
                } else {
                    raw.append(tok, start, i - start);
                }
            }
        }
        return raw;
    }

    std::string format_chatml(const std::string& user_prompt) const {
        return "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
               "<|im_start|>user\n" + user_prompt + "<|im_end|>\n<|im_start|>assistant\n";
    }
    std::string format_chatml_messages(const std::vector<std::pair<std::string, std::string>>& msgs) const {
        bool has_system = false;
        for (const auto& kv : msgs) {
            if (kv.first != "system" && kv.first != "user" && kv.first != "assistant")
                throw std::invalid_argument("format_chatml_messages: unsupported role: " + kv.first);
            if (kv.first == "system") has_system = true;
        }
        std::string out;
        if (!has_system)
            out += "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n";
        for (const auto& kv : msgs) {
            out += "<|im_start|>";
            out += kv.first;
            out.push_back('\n');
            out += kv.second;
            out += "<|im_end|>\n";
        }
        out += "<|im_start|>assistant\n";
        return out;
    }

private:
    struct RawTensor {
        std::string name;
        uint64_t ne[4];
        uint32_t n_dims;
        uint32_t ggml_type;
        uint64_t offset;
        uint64_t bytes;
    };

    struct SpecialTok {
        std::string lit;
        int32_t id;
    };

    void reset() noexcept {
#ifdef _WIN32
        if (map_) UnmapViewOfFile(map_);
        map_ = nullptr;
        map_size_ = 0;
        if (map_handle_) CloseHandle(map_handle_);
        map_handle_ = nullptr;
        if (file_handle_ != INVALID_HANDLE_VALUE) CloseHandle(file_handle_);
        file_handle_ = INVALID_HANDLE_VALUE;
#else
        if (map_ && map_ != MAP_FAILED) ::munmap(map_, map_size_);
        map_ = nullptr;
        map_size_ = 0;
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
#endif
        layers_.clear();
        tensor_map_.clear();
        m_int_.clear();
        m_flt_.clear();
        m_str_.clear();
        m_arr_str_.clear();
        vocab_.clear();
        id_to_token_.clear();
        merge_ranks_.clear();
        token_type_.clear();
        byte_piece_.fill({});
        cp_to_byte_.assign(1024, -1);
        byte_id_.fill(-1);
        specials_.clear();
        special_ids_.clear();
        bos_id_ = 0;
        eos_id_ = 0;
        has_bos_ = false;
        has_eos_ = false;
        add_bos_ = false;
        token_embd_ = {};
        output_norm_ = {};
        lm_head_ = {};
    }

    void move_from(GgufHybridLoader&& o) noexcept {
#ifdef _WIN32
        file_handle_ = o.file_handle_; o.file_handle_ = INVALID_HANDLE_VALUE;
        map_handle_ = o.map_handle_; o.map_handle_ = nullptr;
#else
        fd_ = o.fd_; o.fd_ = -1;
#endif
        map_ = o.map_; o.map_ = nullptr;
        map_size_ = o.map_size_; o.map_size_ = 0;
        path_ = std::move(o.path_);
        arch_ = std::move(o.arch_);
        model_name_ = std::move(o.model_name_);
        tokenizer_model_ = std::move(o.tokenizer_model_);
        n_layers_ = o.n_layers_; hidden_ = o.hidden_; ffn_dim_ = o.ffn_dim_;
        n_heads_ = o.n_heads_; n_kv_heads_ = o.n_kv_heads_; head_dim_ = o.head_dim_;
        n_experts_ = o.n_experts_; top_k_ = o.top_k_; expert_ffn_dim_ = o.expert_ffn_dim_;
        vocab_size_ = o.vocab_size_; rms_eps_ = o.rms_eps_; rope_theta_ = o.rope_theta_;
        rope_neox_ = o.rope_neox_; moe_renorm_ = o.moe_renorm_; bos_id_ = o.bos_id_; eos_id_ = o.eos_id_; add_bos_ = o.add_bos_;
        has_bos_ = o.has_bos_; has_eos_ = o.has_eos_;
        token_embd_ = o.token_embd_; output_norm_ = o.output_norm_; lm_head_ = o.lm_head_;
        layers_ = std::move(o.layers_);
        tensor_map_ = std::move(o.tensor_map_);
        m_int_ = std::move(o.m_int_); m_flt_ = std::move(o.m_flt_); m_str_ = std::move(o.m_str_);
        m_arr_str_ = std::move(o.m_arr_str_);
        vocab_ = std::move(o.vocab_); id_to_token_ = std::move(o.id_to_token_);
        merge_ranks_ = std::move(o.merge_ranks_);
        token_type_ = std::move(o.token_type_);
        byte_piece_ = std::move(o.byte_piece_); cp_to_byte_ = std::move(o.cp_to_byte_);
        byte_id_ = std::move(o.byte_id_);
        specials_ = std::move(o.specials_); special_ids_ = std::move(o.special_ids_);
    }

    static std::array<const IkcRealTensorDesc*, 18> layer_tensors(const IkcRealLayerDesc& d) {
        return {&d.attn_norm, &d.wq, &d.bq, &d.wk, &d.bk, &d.wv, &d.bv,
                &d.wo, &d.ffn_norm, &d.w_gate, &d.w_up, &d.w_down,
                &d.attn_q_norm, &d.attn_k_norm,
                &d.ffn_router, &d.ffn_gate_exps, &d.ffn_up_exps, &d.ffn_down_exps};
    }

    static bool supported_type(uint32_t t) {
        return t == IKC_GGML_TYPE_F32 || t == IKC_GGML_TYPE_F16 || t == IKC_GGML_TYPE_Q5_0 ||
               t == IKC_GGML_TYPE_Q5_1 || t == IKC_GGML_TYPE_Q8_0 ||
               t == IKC_GGML_TYPE_Q4_K || t == IKC_GGML_TYPE_Q6_K;
    }

    void fill_manifest_header(IkcRealWeightManifest& m) const {
        m.struct_size = sizeof(IkcRealWeightManifest);
        m.magic = IKC_REAL_MANIFEST_MAGIC;
        m.version = IKC_REAL_MANIFEST_VERSION;
        m.flags = (rope_neox_ ? IKC_REAL_FLAG_ROPE_NEOX : 0u) |
                  (moe_renorm_ ? IKC_REAL_FLAG_MOE_RENORM_TOPK : 0u);
        m.n_layers = n_layers_;
        m.hidden = hidden_;
        m.ffn_dim = ffn_dim_;
        m.n_heads = n_heads_;
        m.n_kv_heads = n_kv_heads_;
        m.head_dim = head_dim_;
        m.rms_eps = rms_eps_;
        m.rope_theta = rope_theta_;
        m.n_experts = n_experts_;
        m.top_k = top_k_;
        m.expert_ffn_dim = expert_ffn_dim_;
        m.reserved_moe = 0u;
    }

    const IkcRealTensorDesc& required_tensor(const std::string& name) const {
        auto it = tensor_map_.find(name);
        if (it == tensor_map_.end()) throw std::runtime_error("GGUF missing required tensor: " + name);
        return it->second;
    }

    IkcRealTensorDesc optional_bias(const std::string& name) const {
        auto it = tensor_map_.find(name);
        if (it == tensor_map_.end()) return IkcRealTensorDesc{};
        return it->second;
    }

    static void expect_1d_f32(const IkcRealTensorDesc& t, uint32_t len, const char* what) {
        if (t.ggml_type != IKC_GGML_TYPE_F32 || t.bytes != uint64_t{len} * 4u ||
            !((t.rows == len && t.cols == 1u) || (t.rows == 1u && t.cols == len)))
            throw std::runtime_error(std::string("GGUF bad norm tensor shape: ") + what);
    }

    static void expect_2d(const IkcRealTensorDesc& t, uint32_t rows, uint32_t cols, const char* what) {
        if (t.rows != rows || t.cols != cols)
            throw std::runtime_error(std::string("GGUF bad tensor shape: ") + what);
        if (!ikc_real_tensor_valid(&t, rows, cols, 0))
            throw std::runtime_error(std::string("GGUF bad tensor type/bytes: ") + what);
    }

    void parse() {
        using namespace gguf_detail;
        Reader r{static_cast<const uint8_t*>(map_), map_size_, 0};
        r.require(24);
        const uint32_t magic = r.u32();
        if (magic != UINT32_C(0x46554747)) throw std::runtime_error("GGUF bad magic");
        const uint32_t version = r.u32();
        if (version != 2u && version != 3u) throw std::runtime_error("GGUF unsupported version (need v2/v3)");
        const uint64_t tensor_count = r.u64();
        const uint64_t kv_count = r.u64();
        if (tensor_count > map_size_ / 4u || kv_count > map_size_ / 4u)
            throw std::runtime_error("GGUF unreasonable tensor/metadata count");

        for (uint64_t k = 0; k < kv_count; ++k) {
            const std::string key = r.str();
            const uint32_t vt = r.u32();
            switch (vt) {
                case 0: m_int_[key] = r.u8(); break;
                case 1: m_int_[key] = static_cast<int8_t>(r.u8()); break;
                case 2: m_int_[key] = r.u16(); break;
                case 3: m_int_[key] = static_cast<int16_t>(r.u16()); break;
                case 4: m_int_[key] = r.u32(); break;
                case 5: m_int_[key] = static_cast<int32_t>(r.u32()); break;
                case 6: m_flt_[key] = r.f32(); break;
                case 7: {
                    const uint8_t b = r.u8();
                    if (b > 1u) throw std::runtime_error("GGUF invalid BOOL value");
                    m_int_[key] = b;
                    break;
                }
                case 8: m_str_[key] = r.str(); break;
                case 9: {
                    const uint32_t et = r.u32();
                    const uint64_t cnt64 = r.u64();
                    if (et == 9u || et > 12u || cnt64 > map_size_)
                        throw std::runtime_error("GGUF invalid array metadata");
                    const size_t cnt = static_cast<size_t>(cnt64);
                    if (et == 8u) {
                        std::vector<std::string> arr;
                        arr.reserve(cnt);
                        for (size_t i = 0; i < cnt; ++i) arr.push_back(r.str());
                        m_arr_str_[key] = std::move(arr);
                    } else {
                        size_t esz = 0;
                        switch (et) {
                            case 0: case 1: case 7: esz = 1; break;
                            case 2: case 3: esz = 2; break;
                            case 4: case 5: case 6: esz = 4; break;
                            default: esz = 8; break;
                        }
                        if (cnt > SIZE_MAX / esz) throw std::runtime_error("GGUF array byte overflow");
                        r.require(cnt * esz);
                        if (key == "tokenizer.ggml.token_type") {
                            if (et != 4u && et != 5u) throw std::runtime_error("token_type must be I32/U32");
                            token_type_.resize(cnt);
                            for (size_t i = 0; i < cnt; ++i) {
                                const int64_t v = (et == 4u)
                                    ? static_cast<int64_t>(rd_u32(r.base + r.pos + i * 4))
                                    : static_cast<int64_t>(static_cast<int32_t>(rd_u32(r.base + r.pos + i * 4)));
                                token_type_[i] = static_cast<int32_t>(v);
                            }
                        }
                        r.pos += cnt * esz;
                    }
                    break;
                }
                case 10: m_int_[key] = static_cast<int64_t>(r.u64()); break;
                case 11: m_int_[key] = static_cast<int64_t>(r.u64()); break;
                case 12: m_flt_[key] = r.f64(); break;
                default: throw std::runtime_error("GGUF unknown metadata value type");
            }
        }

        uint32_t alignment = 32;
        auto it_al = m_int_.find("general.alignment");
        if (it_al != m_int_.end()) {
            if (it_al->second <= 0 || it_al->second > 65536) throw std::runtime_error("GGUF invalid alignment");
            alignment = static_cast<uint32_t>(it_al->second);
        }
        if ((alignment & (alignment - 1u)) != 0u) throw std::runtime_error("GGUF alignment not power of 2");

        std::vector<RawTensor> raw_tensors;
        raw_tensors.reserve(static_cast<size_t>(tensor_count));
        for (uint64_t t = 0; t < tensor_count; ++t) {
            RawTensor rt{};
            rt.name = r.str();
            rt.n_dims = r.u32();
            if (rt.n_dims < 1u || rt.n_dims > 4u) throw std::runtime_error("GGUF tensor n_dims out of range");
            rt.ne[0] = rt.ne[1] = rt.ne[2] = rt.ne[3] = 1;
            for (uint32_t d = 0; d < rt.n_dims; ++d) {
                rt.ne[d] = r.u64();
                if (rt.ne[d] == 0 || rt.ne[d] > UINT32_MAX)
                    throw std::runtime_error("GGUF tensor dimension invalid or > UINT32_MAX");
            }
            rt.ggml_type = r.u32();
            if (!supported_type(rt.ggml_type))
                throw std::runtime_error("GGUF tensor has unsupported ggml_type: " + rt.name);
            rt.offset = r.u64();
            size_t rb = 0;
            if (!ikc_real_row_bytes(rt.ggml_type, static_cast<uint32_t>(rt.ne[0]), &rb) || rb == 0)
                throw std::runtime_error("GGUF row bytes invalid for tensor: " + rt.name);
            uint64_t rows = 1;
            for (uint32_t d = 1; d < rt.n_dims; ++d) {
                if (rt.ne[d] > std::numeric_limits<uint64_t>::max() / rows)
                    throw std::runtime_error("GGUF tensor row count overflow");
                rows *= rt.ne[d];
            }
            if (rows > std::numeric_limits<uint64_t>::max() / rb)
                throw std::runtime_error("GGUF tensor byte count overflow");
            rt.bytes = rows * static_cast<uint64_t>(rb);
            raw_tensors.push_back(std::move(rt));
        }

        const size_t dir_end = r.pos;
        const uint64_t align64 = alignment;
        if (dir_end > std::numeric_limits<uint64_t>::max() - (align64 - 1u))
            throw std::runtime_error("GGUF alignment overflow");
        const uint64_t data_off = (static_cast<uint64_t>(dir_end) + align64 - 1u) & ~(align64 - 1u);
        if (data_off > map_size_) throw std::runtime_error("GGUF tensor data offset past EOF");

        const uint8_t* base = static_cast<const uint8_t*>(map_);
        for (const auto& rt : raw_tensors) {
            if (rt.offset > map_size_ - data_off || rt.bytes > map_size_ - (data_off + rt.offset))
                throw std::runtime_error("GGUF tensor out of file bounds: " + rt.name);
            IkcRealTensorDesc td{};
            td.data = base + data_off + rt.offset;
            td.bytes = rt.bytes;
            td.ggml_type = rt.ggml_type;
            if (rt.n_dims == 1u) {
                td.rows = static_cast<uint32_t>(rt.ne[0]);
                td.cols = 1u;
            } else if (rt.n_dims == 2u) {
                td.cols = static_cast<uint32_t>(rt.ne[0]);
                td.rows = static_cast<uint32_t>(rt.ne[1]);
            } else if (rt.n_dims == 3u) {
                if (rt.ne[1] > UINT32_MAX / rt.ne[2])
                    throw std::runtime_error("GGUF 3D tensor flattened rows overflow UINT32_MAX: " + rt.name);
                td.cols = static_cast<uint32_t>(rt.ne[0]);
                td.rows = static_cast<uint32_t>(rt.ne[1] * rt.ne[2]);
            } else {
                throw std::runtime_error("GGUF unsupported 4D tensor: " + rt.name);
            }
            td.reserved = 0;
            if (!tensor_map_.emplace(rt.name, td).second)
                throw std::runtime_error("GGUF duplicate tensor name: " + rt.name);
        }

        // Model metadata fields.
        arch_ = m_str_.count("general.architecture") ? m_str_.at("general.architecture") : "";
        if (arch_ != "llama" && arch_ != "qwen2" && arch_ != "qwen3" && arch_ != "qwen3moe")
            throw std::runtime_error("GGUF unsupported or missing general.architecture: " + arch_);
        model_name_ = m_str_.count("general.name") ? m_str_.at("general.name") : arch_;
        const std::string p = arch_ + ".";

        auto need_u32 = [&](const std::string& key) -> uint32_t {
            auto it = m_int_.find(key);
            if (it == m_int_.end() || it->second <= 0 || it->second > UINT32_MAX)
                throw std::runtime_error("GGUF missing or invalid metadata key: " + key);
            return static_cast<uint32_t>(it->second);
        };
        n_layers_ = need_u32(p + "block_count");
        hidden_ = need_u32(p + "embedding_length");
        const bool is_moe_arch = (arch_ == "qwen3moe");
        ffn_dim_ = m_int_.count(p + "feed_forward_length") ? need_u32(p + "feed_forward_length")
                                                           : (is_moe_arch ? 0u : need_u32(p + "feed_forward_length"));
        n_heads_ = need_u32(p + "attention.head_count");
        n_kv_heads_ = m_int_.count(p + "attention.head_count_kv")
                          ? need_u32(p + "attention.head_count_kv") : n_heads_;
        if (m_int_.count(p + "attention.key_length")) {
            head_dim_ = need_u32(p + "attention.key_length");
        } else if (m_int_.count(p + "attention.head_dim")) {
            head_dim_ = need_u32(p + "attention.head_dim");
        } else {
            if (hidden_ % n_heads_ != 0u) throw std::runtime_error("GGUF hidden not divisible by head_count");
            head_dim_ = hidden_ / n_heads_;
        }
        const uint64_t q_dim64 = uint64_t{n_heads_} * head_dim_;
        if (head_dim_ == 0u || (head_dim_ % 2u) != 0u || head_dim_ > 512u || q_dim64 == 0u || q_dim64 > 32768u)
            throw std::runtime_error("GGUF invalid head_dim / q_dim");
        if (!is_moe_arch && q_dim64 != hidden_)
            throw std::runtime_error("GGUF dense model requires n_heads * head_dim == hidden");
        if (n_kv_heads_ == 0u || n_heads_ % n_kv_heads_ != 0u)
            throw std::runtime_error("GGUF invalid n_kv_heads");
        if (is_moe_arch) {
            n_experts_ = need_u32(p + "expert_count");
            top_k_ = need_u32(p + "expert_used_count");
            expert_ffn_dim_ = need_u32(p + "expert_feed_forward_length");
            moe_renorm_ = true;  // Qwen3-MoE normalizes selected top-k router probs.
            if (n_experts_ < 2u || n_experts_ > 256u || top_k_ < 1u || top_k_ > 16u ||
                top_k_ > n_experts_ || expert_ffn_dim_ == 0u || expert_ffn_dim_ > 65536u)
                throw std::runtime_error("GGUF invalid MoE hyperparameters");
        }

        auto get_flt = [&](const std::string& key, float def) -> float {
            auto it = m_flt_.find(key);
            if (it == m_flt_.end()) return def;
            const float v = static_cast<float>(it->second);
            if (!std::isfinite(v) || v <= 0.0f) throw std::runtime_error("GGUF non-positive float metadata: " + key);
            return v;
        };
        rms_eps_ = get_flt(p + "attention.layer_norm_rms_epsilon", 1e-5f);
        rope_theta_ = get_flt(p + "rope.freq_base",
                              (arch_ == "qwen2" || arch_ == "qwen3" || is_moe_arch) ? 1000000.0f : 10000.0f);
        rope_neox_ = (arch_ == "qwen2" || arch_ == "qwen3" || is_moe_arch);
        tokenizer_model_ = m_str_.count("tokenizer.ggml.model") ? m_str_.at("tokenizer.ggml.model") : "";
        add_bos_ = m_int_.count("tokenizer.ggml.add_bos_token") ? (m_int_.at("tokenizer.ggml.add_bos_token") != 0) : false;

        token_embd_ = required_tensor("token_embd.weight");
        if (token_embd_.cols != hidden_ || token_embd_.rows == 0)
            throw std::runtime_error("token_embd.weight shape mismatch");
        vocab_size_ = token_embd_.rows;
        if (m_int_.count(p + "vocab_size")) {
            const uint32_t mv = need_u32(p + "vocab_size");
            if (mv != vocab_size_) throw std::runtime_error("vocab_size metadata mismatch with token_embd");
        }
        output_norm_ = required_tensor("output_norm.weight");
        expect_1d_f32(output_norm_, hidden_, "output_norm.weight");

        auto it_out = tensor_map_.find("output.weight");
        lm_head_ = (it_out != tensor_map_.end()) ? it_out->second : token_embd_;
        expect_2d(lm_head_, vocab_size_, hidden_, "output.weight");

        auto token_id_meta = [&](const std::string& key, bool present) -> uint32_t {
            if (!present) return 0u;
            const auto it = m_int_.find(key);
            if (it == m_int_.end() || it->second < 0 || it->second >= static_cast<int64_t>(vocab_size_))
                throw std::runtime_error("GGUF invalid/out-of-range token id metadata: " + key);
            return static_cast<uint32_t>(it->second);
        };
        has_bos_ = m_int_.count("tokenizer.ggml.bos_token_id") != 0;
        has_eos_ = m_int_.count("tokenizer.ggml.eos_token_id") != 0;
        bos_id_ = token_id_meta("tokenizer.ggml.bos_token_id", has_bos_);
        eos_id_ = token_id_meta("tokenizer.ggml.eos_token_id", has_eos_);

        layers_.resize(n_layers_);
        const uint32_t q_dim = n_heads_ * head_dim_;
        const uint32_t kv_dim = n_kv_heads_ * head_dim_;
        for (uint32_t l = 0; l < n_layers_; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            IkcRealLayerDesc& d = layers_[l];
            d.attn_norm = required_tensor(b + "attn_norm.weight");
            d.wq = required_tensor(b + "attn_q.weight");
            d.bq = optional_bias(b + "attn_q.bias");
            d.wk = required_tensor(b + "attn_k.weight");
            d.bk = optional_bias(b + "attn_k.bias");
            d.wv = required_tensor(b + "attn_v.weight");
            d.bv = optional_bias(b + "attn_v.bias");
            d.wo = required_tensor(b + "attn_output.weight");
            d.ffn_norm = required_tensor(b + "ffn_norm.weight");
            d.attn_q_norm = (arch_ == "qwen3" || is_moe_arch) ? required_tensor(b + "attn_q_norm.weight")
                                                              : optional_bias(b + "attn_q_norm.weight");
            d.attn_k_norm = (arch_ == "qwen3" || is_moe_arch) ? required_tensor(b + "attn_k_norm.weight")
                                                              : optional_bias(b + "attn_k_norm.weight");

            expect_1d_f32(d.attn_norm, hidden_, "attn_norm.weight");
            expect_1d_f32(d.ffn_norm, hidden_, "ffn_norm.weight");
            expect_2d(d.wq, q_dim, hidden_, "attn_q.weight");
            expect_2d(d.wk, kv_dim, hidden_, "attn_k.weight");
            expect_2d(d.wv, kv_dim, hidden_, "attn_v.weight");
            expect_2d(d.wo, hidden_, q_dim, "attn_output.weight");
            if (is_moe_arch) {
                d.w_gate = IkcRealTensorDesc{};
                d.w_up = IkcRealTensorDesc{};
                d.w_down = IkcRealTensorDesc{};
                d.ffn_router = required_tensor(b + "ffn_gate_inp.weight");
                d.ffn_gate_exps = required_tensor(b + "ffn_gate_exps.weight");
                d.ffn_up_exps = required_tensor(b + "ffn_up_exps.weight");
                d.ffn_down_exps = required_tensor(b + "ffn_down_exps.weight");
                if (!ikc_real_tensor_valid(&d.ffn_router, n_experts_, hidden_, 1))
                    throw std::runtime_error("GGUF invalid ffn_gate_inp.weight");
                if (!ikc_real_moe_tensor_valid(&d.ffn_gate_exps, n_experts_, expert_ffn_dim_, hidden_) ||
                    !ikc_real_moe_tensor_valid(&d.ffn_up_exps, n_experts_, expert_ffn_dim_, hidden_) ||
                    !ikc_real_moe_tensor_valid(&d.ffn_down_exps, n_experts_, hidden_, expert_ffn_dim_))
                    throw std::runtime_error("GGUF invalid MoE expert tensor shape/type/bytes");
            } else {
                d.w_gate = required_tensor(b + "ffn_gate.weight");
                d.w_up = required_tensor(b + "ffn_up.weight");
                d.w_down = required_tensor(b + "ffn_down.weight");
                expect_2d(d.w_gate, ffn_dim_, hidden_, "ffn_gate.weight");
                expect_2d(d.w_up, ffn_dim_, hidden_, "ffn_up.weight");
                expect_2d(d.w_down, hidden_, ffn_dim_, "ffn_down.weight");
            }
            if (!ikc_real_opt_bias_valid(&d.bq, q_dim) || !ikc_real_opt_bias_valid(&d.bk, kv_dim) ||
                !ikc_real_opt_bias_valid(&d.bv, kv_dim))
                throw std::runtime_error("GGUF invalid attention bias tensor");
            if (d.attn_q_norm.data) expect_1d_f32(d.attn_q_norm, head_dim_, "attn_q_norm.weight");
            else if (d.attn_q_norm.bytes != 0u)
                throw std::runtime_error("GGUF invalid attn_q_norm tensor");
            if (d.attn_k_norm.data) expect_1d_f32(d.attn_k_norm, head_dim_, "attn_k_norm.weight");
            else if (d.attn_k_norm.bytes != 0u)
                throw std::runtime_error("GGUF invalid attn_k_norm tensor");

            for (const IkcRealTensorDesc* t : layer_tensors(d)) {
                if (t->data && !supported_type(t->ggml_type))
                    throw std::runtime_error("GGUF unsupported layer tensor type");
            }
        }

        build_tokenizer();
    }

    static void dequant_buf(const uint8_t* src, uint32_t type, uint32_t cols, float* out) {
        switch (type) {
            case IKC_GGML_TYPE_F32: {
                for (uint32_t i = 0; i < cols; ++i) {
                    float v;
                    std::memcpy(&v, src + i * 4u, 4);
                    out[i] = v;
                }
                return;
            }
            case IKC_GGML_TYPE_F16: {
                for (uint32_t i = 0; i < cols; ++i) {
                    out[i] = ikc_q4_k_fp16_to_fp32(gguf_detail::rd_u16(src + i * 2u));
                }
                return;
            }
            case IKC_GGML_TYPE_Q5_0: {
                const uint32_t blocks = cols / 32u;
                for (uint32_t b = 0; b < blocks; ++b) {
                    const uint8_t* blk = src + b * 22u;
                    const float d = ikc_q4_k_fp16_to_fp32(gguf_detail::rd_u16(blk));
                    const uint32_t qh = gguf_detail::rd_u32(blk + 2);
                    const uint8_t* qs = blk + 6;
                    float* o = out + b * 32u;
                    for (uint32_t j = 0; j < 16u; ++j) {
                        const uint32_t xh0 = ((qh >> j) & 1u) << 4;
                        const uint32_t xh1 = ((qh >> (j + 16u)) & 1u) << 4;
                        o[j] = d * static_cast<float>(static_cast<int>((qs[j] & 15u) | xh0) - 16);
                        o[j + 16u] = d * static_cast<float>(static_cast<int>((qs[j] >> 4) | xh1) - 16);
                    }
                }
                return;
            }
            case IKC_GGML_TYPE_Q5_1: {
                const uint32_t blocks = cols / 32u;
                for (uint32_t b = 0; b < blocks; ++b) {
                    const uint8_t* blk = src + b * 24u;
                    const float d = ikc_q4_k_fp16_to_fp32(gguf_detail::rd_u16(blk));
                    const float m = ikc_q4_k_fp16_to_fp32(gguf_detail::rd_u16(blk + 2));
                    const uint32_t qh = gguf_detail::rd_u32(blk + 4);
                    const uint8_t* qs = blk + 8;
                    float* o = out + b * 32u;
                    for (uint32_t j = 0; j < 16u; ++j) {
                        const uint32_t xh0 = ((qh >> j) & 1u) << 4;
                        const uint32_t xh1 = ((qh >> (j + 16u)) & 1u) << 4;
                        o[j] = d * static_cast<float>((qs[j] & 15u) | xh0) + m;
                        o[j + 16u] = d * static_cast<float>((qs[j] >> 4) | xh1) + m;
                    }
                }
                return;
            }
            case IKC_GGML_TYPE_Q8_0: {
                const uint32_t blocks = cols / 32u;
                for (uint32_t b = 0; b < blocks; ++b) {
                    const uint8_t* blk = src + b * 34u;
                    const float d = ikc_q4_k_fp16_to_fp32(gguf_detail::rd_u16(blk));
                    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                    float* o = out + b * 32u;
                    for (uint32_t j = 0; j < 32u; ++j) o[j] = d * static_cast<float>(qs[j]);
                }
                return;
            }
            case IKC_GGML_TYPE_Q4_K: {
                const uint32_t blocks = cols / 256u;
                for (uint32_t b = 0; b < blocks; ++b) {
                    const uint8_t* blk = src + b * 144u;
                    float* o = out + b * 256u;
                    for (uint32_t i = 0; i < 256u; ++i) o[i] = ikc_q4_k_dequant_elem(blk, i);
                }
                return;
            }
            case IKC_GGML_TYPE_Q6_K: {
                const uint32_t blocks = cols / 256u;
                for (uint32_t b = 0; b < blocks; ++b) {
                    const uint8_t* blk = src + b * 210u;
                    float* o = out + b * 256u;
                    for (uint32_t i = 0; i < 256u; ++i) o[i] = ikc_q6_k_dequant_elem(blk, i);
                }
                return;
            }
            default:
                throw std::runtime_error("unsupported ggml type in dequant_row");
        }
    }

    static float dot_row(const IkcRealTensorDesc& t, uint32_t row, const float* x) {
        size_t rb = 0;
        if (!ikc_real_row_bytes(t.ggml_type, t.cols, &rb))
            throw std::runtime_error("dot_row: bad row bytes");
        const uint8_t* src = static_cast<const uint8_t*>(t.data) + static_cast<size_t>(row) * rb;
        float acc = 0.0f;
        const uint32_t cols = t.cols;
        switch (t.ggml_type) {
            case IKC_GGML_TYPE_F32:
                for (uint32_t k = 0; k < cols; ++k) {
                    float w;
                    std::memcpy(&w, src + k * 4u, 4);
                    acc += w * x[k];
                }
                break;
            case IKC_GGML_TYPE_F16:
                for (uint32_t k = 0; k < cols; ++k) {
                    const float w = ikc_q4_k_fp16_to_fp32(gguf_detail::rd_u16(src + k * 2u));
                    acc += w * x[k];
                }
                break;
            case IKC_GGML_TYPE_Q5_0: {
                const uint32_t blocks = cols / 32u;
                for (uint32_t b = 0; b < blocks; ++b) {
                    const uint8_t* blk = src + b * 22u;
                    const float d = ikc_q4_k_fp16_to_fp32(gguf_detail::rd_u16(blk));
                    const uint32_t qh = gguf_detail::rd_u32(blk + 2);
                    const uint8_t* qs = blk + 6;
                    const uint32_t k0 = b * 32u;
                    for (uint32_t j = 0; j < 16u; ++j) {
                        const uint32_t xh0 = ((qh >> j) & 1u) << 4;
                        const uint32_t xh1 = ((qh >> (j + 16u)) & 1u) << 4;
                        const float w0 = d * static_cast<float>(static_cast<int>((qs[j] & 15u) | xh0) - 16);
                        const float w1 = d * static_cast<float>(static_cast<int>((qs[j] >> 4) | xh1) - 16);
                        acc += w0 * x[k0 + j];
                        acc += w1 * x[k0 + 16u + j];
                    }
                }
                break;
            }
            case IKC_GGML_TYPE_Q5_1: {
                const uint32_t blocks = cols / 32u;
                for (uint32_t b = 0; b < blocks; ++b) {
                    const uint8_t* blk = src + b * 24u;
                    const float d = ikc_q4_k_fp16_to_fp32(gguf_detail::rd_u16(blk));
                    const float m = ikc_q4_k_fp16_to_fp32(gguf_detail::rd_u16(blk + 2));
                    const uint32_t qh = gguf_detail::rd_u32(blk + 4);
                    const uint8_t* qs = blk + 8;
                    const uint32_t k0 = b * 32u;
                    for (uint32_t j = 0; j < 16u; ++j) {
                        const uint32_t xh0 = ((qh >> j) & 1u) << 4;
                        const uint32_t xh1 = ((qh >> (j + 16u)) & 1u) << 4;
                        const float w0 = d * static_cast<float>((qs[j] & 15u) | xh0) + m;
                        const float w1 = d * static_cast<float>((qs[j] >> 4) | xh1) + m;
                        acc += w0 * x[k0 + j];
                        acc += w1 * x[k0 + 16u + j];
                    }
                }
                break;
            }
            case IKC_GGML_TYPE_Q8_0: {
                const uint32_t blocks = cols / 32u;
                for (uint32_t b = 0; b < blocks; ++b) {
                    const uint8_t* blk = src + b * 34u;
                    const float d = ikc_q4_k_fp16_to_fp32(gguf_detail::rd_u16(blk));
                    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                    const uint32_t k0 = b * 32u;
                    for (uint32_t j = 0; j < 32u; ++j) {
                        const float w = d * static_cast<float>(qs[j]);
                        acc += w * x[k0 + j];
                    }
                }
                break;
            }
            case IKC_GGML_TYPE_Q4_K: {
                const uint32_t blocks = cols / 256u;
                for (uint32_t b = 0; b < blocks; ++b) {
                    const uint8_t* blk = src + b * 144u;
                    const uint32_t k0 = b * 256u;
                    for (uint32_t i = 0; i < 256u; ++i)
                        acc += ikc_q4_k_dequant_elem(blk, i) * x[k0 + i];
                }
                break;
            }
            case IKC_GGML_TYPE_Q6_K: {
                const uint32_t blocks = cols / 256u;
                for (uint32_t b = 0; b < blocks; ++b) {
                    const uint8_t* blk = src + b * 210u;
                    const uint32_t k0 = b * 256u;
                    for (uint32_t i = 0; i < 256u; ++i)
                        acc += ikc_q6_k_dequant_elem(blk, i) * x[k0 + i];
                }
                break;
            }
            default:
                throw std::runtime_error("dot_row: unsupported ggml type");
        }
        return acc;
    }

    void build_tokenizer() {
        using namespace gguf_detail;
        // Standard GPT-2 bytes_to_unicode: printable ranges map to themselves; others to 256+n.
        std::vector<int> bs, cs;
        for (int b = int('!'); b <= int('~'); ++b) bs.push_back(b);
        for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
        for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
        cs = bs;
        bool used[256] = {};
        for (int b : bs) used[b] = true;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (!used[b]) {
                bs.push_back(b);
                cs.push_back(256 + n);
                ++n;
            }
        }
        cp_to_byte_.assign(1024, -1);
        for (size_t k = 0; k < bs.size(); ++k) {
            const int b = bs[k];
            const int cp = cs[k];
            byte_piece_[static_cast<size_t>(b)] = utf8_encode_cp(static_cast<uint32_t>(cp));
            cp_to_byte_[static_cast<size_t>(cp)] = b;
        }

        auto it_tok = m_arr_str_.find("tokenizer.ggml.tokens");
        if (it_tok == m_arr_str_.end() || it_tok->second.empty())
            throw std::runtime_error("GGUF missing tokenizer.ggml.tokens");
        if (it_tok->second.size() != vocab_size_)
            throw std::runtime_error("tokenizer.ggml.tokens count != token_embd rows");
        const std::vector<std::string>& toks = it_tok->second;
        id_to_token_ = toks;
        vocab_.reserve(toks.size() * 2);
        for (size_t i = 0; i < toks.size(); ++i)
            vocab_.emplace(toks[i], static_cast<int32_t>(i));

        for (size_t b = 0; b < 256; ++b) {
            auto it = vocab_.find(byte_piece_[b]);
            if (it != vocab_.end()) byte_id_[b] = it->second;
        }

        auto it_m = m_arr_str_.find("tokenizer.ggml.merges");
        if (it_m != m_arr_str_.end()) {
            const auto& merges = it_m->second;
            merge_ranks_.reserve(merges.size() * 2);
            for (size_t i = 0; i < merges.size(); ++i) {
                const std::string& line = merges[i];
                const size_t sp = line.find(' ');
                if (sp == std::string::npos || sp == 0 || sp + 1 >= line.size()) continue;
                // Mapped GPT-2 symbols never contain ASCII space (0x20), so the line is a unique key.
                merge_ranks_.emplace(line, static_cast<uint32_t>(i));
            }
        }

        // Special tokens: required trio plus any GGUF CONTROL tokens (token_type == 3).
        const char* required_sp[] = {"<|im_start|>", "<|im_end|>", "<|endoftext|>"};
        for (const char* lit : required_sp) {
            auto it = vocab_.find(lit);
            if (it != vocab_.end()) {
                specials_.push_back(SpecialTok{lit, it->second});
                special_ids_.insert(it->second);
            }
        }
        if (!token_type_.empty()) {
            if (token_type_.size() != toks.size()) throw std::runtime_error("token_type size mismatch");
            for (size_t i = 0; i < toks.size(); ++i) {
                if (token_type_[i] != 3) continue;
                const int32_t id = static_cast<int32_t>(i);
                special_ids_.insert(id);
                if (toks[i].size() >= 4 && toks[i].compare(0, 2, "<|") == 0) {
                    specials_.push_back(SpecialTok{toks[i], id});
                }
            }
        }
        // Deterministic matching order: longest literal first, then lexical.
        std::sort(specials_.begin(), specials_.end(), [](const SpecialTok& a, const SpecialTok& b) {
            if (a.lit.size() != b.lit.size()) return a.lit.size() > b.lit.size();
            return a.lit < b.lit;
        });
        specials_.erase(std::unique(specials_.begin(), specials_.end(),
                                    [](const SpecialTok& a, const SpecialTok& b) { return a.lit == b.lit; }),
                        specials_.end());
    }

    std::vector<int32_t> encode_segment(const std::string& seg) const {
        using namespace gguf_detail;
        struct CpSpan { uint32_t cp; size_t begin, end; };
        std::vector<CpSpan> cps;
        size_t i = 0;
        while (i < seg.size()) {
            const size_t b0 = i;
            const uint32_t cp = utf8_next(seg, i);
            cps.push_back(CpSpan{cp, b0, i});
        }
        const size_t n = cps.size();
        std::vector<std::vector<std::string>> chunks;
        chunks.reserve(n / 2 + 1);

        auto ascii_ci = [](uint32_t cp) -> uint32_t {
            return (cp >= 'A' && cp <= 'Z') ? (cp + 32u) : cp;
        };
        auto contraction_len_at = [&](size_t idx) -> size_t {
            if (idx >= n || cps[idx].cp != '\'') return 0;
            if (idx + 1 >= n) return 0;
            uint32_t a = ascii_ci(cps[idx + 1].cp);
            if (a == 0x017Fu) a = 's';  // Unicode simple casefold of LONG S for (?i:...)
            if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
            if (idx + 2 >= n) return 0;
            const uint32_t b = ascii_ci(cps[idx + 2].cp);
            if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
            return 0;
        };
        auto is_sym_other = [](uint32_t cp) {
            return !is_space_cp(cp) && !is_letter_cp(cp) && !is_number_cp(cp);
        };

        // Exact leftmost-first match of Qwen2's pre-tokenizer alternation:
        // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|
        //  ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
        size_t pos = 0;
        while (pos < n) {
            size_t end = pos;
            const size_t clen = contraction_len_at(pos);
            if (clen) {
                end = pos + clen;
            } else if (is_letter_cp(cps[pos].cp)) {
                end = pos + 1;
                while (end < n && is_letter_cp(cps[end].cp)) ++end;
            } else if (cps[pos].cp != '\r' && cps[pos].cp != '\n' && !is_number_cp(cps[pos].cp) &&
                       pos + 1 < n && is_letter_cp(cps[pos + 1].cp)) {
                end = pos + 2;
                while (end < n && is_letter_cp(cps[end].cp)) ++end;
            } else if (is_number_cp(cps[pos].cp)) {
                end = pos + 1;
            } else if ((cps[pos].cp == ' ' && pos + 1 < n && is_sym_other(cps[pos + 1].cp)) ||
                       is_sym_other(cps[pos].cp)) {
                size_t p = pos;
                if (cps[p].cp == ' ') ++p;
                while (p < n && is_sym_other(cps[p].cp)) ++p;
                while (p < n && (cps[p].cp == '\r' || cps[p].cp == '\n')) ++p;
                end = p;
            } else {
                size_t ws_end = pos;
                while (ws_end < n && is_space_cp(cps[ws_end].cp)) ++ws_end;
                size_t nl_last = std::numeric_limits<size_t>::max();
                for (size_t k = pos; k < ws_end; ++k) {
                    if (cps[k].cp == '\r' || cps[k].cp == '\n') nl_last = k;
                }
                if (nl_last != std::numeric_limits<size_t>::max()) {
                    end = nl_last + 1;  // \s*[\r\n]+ up to last CR/LF
                } else if (ws_end == n || ws_end - pos == 1) {
                    end = ws_end;       // \s+(?!\S) at EOF, or fallback \s+
                } else {
                    end = ws_end - 1;   // \s+(?!\S): leave last whitespace before \S
                }
            }
            if (end <= pos) end = pos + 1;  // progress guarantee (categories are exhaustive)
            const size_t b0 = cps[pos].begin;
            const size_t b1 = cps[end - 1].end;
            chunks.push_back(symbols_from_bytes(seg.data() + b0, b1 - b0));
            pos = end;
        }

        std::vector<int32_t> ids;
        for (const auto& chunk_syms : chunks) {
            std::vector<std::string> syms = bpe_merge(chunk_syms);
            for (const auto& s : syms) {
                auto it = vocab_.find(s);
                if (it != vocab_.end()) {
                    ids.push_back(it->second);
                } else {
                    // Byte fallback: decode mapped piece back to raw bytes and emit byte tokens.
                    size_t bi = 0;
                    while (bi < s.size()) {
                        const uint32_t cp = utf8_next(s, bi);
                        if (cp < cp_to_byte_.size() && cp_to_byte_[cp] >= 0) {
                            const uint8_t byte = static_cast<uint8_t>(cp_to_byte_[cp]);
                            if (byte_id_[byte] >= 0) ids.push_back(byte_id_[byte]);
                        }
                    }
                }
            }
        }
        return ids;
    }

    std::vector<std::string> symbols_from_bytes(const char* data, size_t len) const {
        std::vector<std::string> out;
        out.reserve(len);
        for (size_t i = 0; i < len; ++i)
            out.push_back(byte_piece_[static_cast<uint8_t>(data[i])]);
        return out;
    }

    std::vector<std::string> bpe_merge(std::vector<std::string> syms) const {
        if (syms.size() < 2) return syms;
        std::string key;
        key.reserve(128);
        while (syms.size() >= 2) {
            uint32_t best_rank = std::numeric_limits<uint32_t>::max();
            size_t best_i = std::string::npos;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                key = syms[i];
                key.push_back(' ');
                key += syms[i + 1];
                auto it = merge_ranks_.find(key);
                if (it != merge_ranks_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_i = i;
                }
            }
            if (best_i == std::string::npos) break;
            const std::string a = syms[best_i], b = syms[best_i + 1];
            const std::string merged = a + b;
            std::vector<std::string> next;
            next.reserve(syms.size());
            size_t i = 0;
            while (i < syms.size()) {
                if (i + 1 < syms.size() && syms[i] == a && syms[i + 1] == b) {
                    next.push_back(merged);
                    i += 2;
                } else {
                    next.push_back(std::move(syms[i]));
                    ++i;
                }
            }
            syms.swap(next);
        }
        return syms;
    }

#ifdef _WIN32
    HANDLE file_handle_ = INVALID_HANDLE_VALUE;
    HANDLE map_handle_ = nullptr;
#else
    int fd_ = -1;
#endif
    void* map_ = nullptr;
    size_t map_size_ = 0;
    std::string path_;

    std::string arch_, model_name_, tokenizer_model_;
    uint32_t n_layers_ = 0, hidden_ = 0, ffn_dim_ = 0, n_heads_ = 0, n_kv_heads_ = 0, head_dim_ = 0, vocab_size_ = 0;
    uint32_t n_experts_ = 0, top_k_ = 0, expert_ffn_dim_ = 0;
    float rms_eps_ = 0.0f, rope_theta_ = 0.0f;
    bool rope_neox_ = false, moe_renorm_ = false, add_bos_ = false;
    bool has_bos_ = false, has_eos_ = false;
    uint32_t bos_id_ = 0, eos_id_ = 0;

    IkcRealTensorDesc token_embd_{}, output_norm_{}, lm_head_{};
    std::vector<IkcRealLayerDesc> layers_;
    std::unordered_map<std::string, IkcRealTensorDesc> tensor_map_;

    std::map<std::string, int64_t> m_int_;
    std::map<std::string, double> m_flt_;
    std::map<std::string, std::string> m_str_;
    std::map<std::string, std::vector<std::string>> m_arr_str_;
    std::vector<int32_t> token_type_;

    std::unordered_map<std::string, int32_t> vocab_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, uint32_t> merge_ranks_;
    std::array<std::string, 256> byte_piece_{};
    std::vector<int> cp_to_byte_;
    std::array<int32_t, 256> byte_id_{};
    std::vector<SpecialTok> specials_;
    std::unordered_set<int32_t> special_ids_;
};

} // namespace arcane::hybrid
