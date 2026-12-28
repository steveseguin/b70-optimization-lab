// tests/test_ltx25_foundation_cpu.cpp — host-only gates for the LTX 2.5 foundation headers.
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -DB70_SHARED_HOST_ONLY -Iarcane/src/models
//       arcane/tests/test_ltx25_foundation_cpu.cpp -o test_ltx25_foundation_cpu
#include "ltx25_text_enc.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>

using namespace b70::ltx25;

static int g_failures = 0, g_checks = 0;

#define CHECK(cond)                                                             \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) {                                                          \
            ++g_failures;                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                       \
    } while (0)

// The expression must throw E (or a type derived from it) with `text` in its message, so a case cannot pass because of an
// unrelated error. The type is tracked apart from the message: the right text on the wrong type is a failure.
#define CHECK_THROWS(E, text, ...)                                                                          \
    do {                                                                                                    \
        ++g_checks;                                                                                         \
        bool right_type = false;                                                                            \
        std::string got = "no exception";                                                                   \
        try {                                                                                               \
            (void)(__VA_ARGS__);                                                                            \
        } catch (const E& e) {                                                                              \
            right_type = true;                                                                              \
            got = e.what();                                                                                 \
        } catch (const std::exception& e) {                                                                 \
            got = e.what();                                                                                 \
        } catch (...) {                                                                                     \
            got = "not a std::exception";                                                                   \
        }                                                                                                   \
        if (!right_type || got.find(text) == std::string::npos) {                                           \
            ++g_failures;                                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: wanted %s \"%s\", got%s: %s\n", __FILE__, __LINE__, #E, text, \
                         right_type ? "" : " another type", got.c_str());                                   \
        }                                                                                                   \
    } while (0)

// ---------------------------------------------------------------------------------------------------------------------
// Golden values, FP32 on the CPU, for the tiny config in tiny_config() with the weights of tiny_weights():
//   kGoldenState*   transformers 5.10.2 Gemma4UnifiedTextModel (eager attention), left-padded to 16 tokens
//   kGoldenFp32/Bf16, kGoldenProj*   DualLinearProjection, executed from comfy/text_encoders/lt.py at 19e1058f, torch 2.11
// torch.rsqrt is taken in FP32 and rounded to BF16 once, as the XPU backend does; the CPU backend's vectorized BF16 rsqrt
// is one BF16 step off on one row here.
// ---------------------------------------------------------------------------------------------------------------------
// kGoldenState1Last [32]
const std::vector<float> kGoldenState1Last = {
    -0.381189346f, -2.60523129f, -0.47805047f, 0.973273754f, 2.48862815f, -1.6755302f, -0.368329436f, 0.204740494f,
    -1.34459507f, -1.2210927f, -0.432237089f, -0.229270309f, -0.578048348f, -2.35971856f, 1.44981182f, -1.22743368f,
    1.67848825f, -0.143461078f, -2.78534365f, 0.45138967f, 1.43713093f, -0.606851518f, -1.52530575f, -0.419763744f,
    2.81756592f, 0.265519559f, 2.43359375f, 2.52041864f, -3.31572032f, 2.04760599f, -2.41323376f, -0.330234677f,
};
// kGoldenState2 [3, 16]
const std::vector<float> kGoldenState2 = {
    -0.868041813f, 0.681336522f, 0.393730164f, -1.852193f, 0.215410262f, -0.828900576f, -1.05964434f, -0.307877988f,
    -0.150446057f, 1.18466377f, 0.693686485f, 1.35849905f, 0.931571364f, 1.97800529f, 0.0420021266f, 0.787042677f,
    1.18351269f, 1.22594023f, 1.31666863f, 0.118900411f, -0.61662519f, 1.33141887f, 0.837927043f, 0.146188572f,
    1.0405426f, 1.53531241f, 0.984197974f, 0.939880908f, -0.0287059844f, -2.77178693f, 0.128264993f, 0.812001288f,
    -0.00977521855f, -0.734045327f, -1.66333175f, -0.0839760974f, 1.31466246f, -0.423713148f, -0.555988371f, -0.236101151f,
    -0.530674517f, 0.44559443f, 0.541041553f, -1.2010951f, 0.198499739f, -1.25454342f, 0.975768864f, -0.237318367f,
};
// kGoldenFp32 [7, 12]
const std::vector<float> kGoldenFp32 = {
    -0.937415838f, -0.723537326f, 0.117445588f, -0.581192255f, 1.74506426f, 1.70675731f, -0.0530470014f, -2.01785207f,
    2.33695364f, 0.825770855f, 0.0336447358f, 0.130980015f, 1.92592144f, 0.955799222f, 0.422099233f, 1.05879962f,
    -0.776287436f, 0.103117317f, -1.12206244f, -1.32895994f, -0.528677106f, -0.96164453f, -0.0583392382f, -0.242386341f,
    -1.99151492f, -2.85459781f, -0.51770705f, -0.704764247f, -0.300272703f, 1.68587685f, -0.402915448f, 0.198178947f,
    2.21855593f, 1.34413135f, -1.19182372f, -1.08738589f, 0.4518857f, -0.229032516f, -1.66871691f, -0.600630462f,
    -1.76732087f, -0.201705873f, -2.00218534f, 1.98055553f, -1.13480198f, -1.14525902f, 0.839300156f, 0.122550786f,
    -0.6181252f, -0.507180214f, -0.552734256f, -2.3311832f, -2.27171016f, -0.00409555435f, -0.434093356f, 1.28824329f,
    0.131244153f, 0.567985594f, -0.381731987f, 1.18289351f, -0.587332368f, -0.765474558f, -1.97246218f, -1.93515897f,
    0.483273804f, -1.25244439f, 0.0370091796f, 0.0314939618f, 1.096035f, 0.587969601f, -0.585363567f, -0.862566352f,
    0.0952373743f, 1.92574143f, 0.788134336f, 0.267992973f, 0.202113867f, 0.198509037f, 2.09491158f, 1.05093813f,
    1.66973948f, 0.45528096f, -0.391420782f, 0.206209734f,
};
// kGoldenBf16 [7, 12]
const std::vector<float> kGoldenBf16 = {
    -0.93359375f, -0.71875f, 0.118652344f, -0.578125f, 1.7421875f, 1.703125f, -0.0537109375f, -2.015625f,
    2.328125f, 0.828125f, 0.037109375f, 0.12890625f, 1.9296875f, 0.9609375f, 0.42578125f, 1.0546875f,
    -0.77734375f, 0.10546875f, -1.125f, -1.328125f, -0.53125f, -0.96875f, -0.0559082031f, -0.2421875f,
    -1.9921875f, -2.84375f, -0.51953125f, -0.70703125f, -0.298828125f, 1.671875f, -0.392578125f, 0.197265625f,
    2.21875f, 1.34375f, -1.1875f, -1.09375f, 0.447265625f, -0.225585938f, -1.671875f, -0.6015625f,
    -1.7734375f, -0.198242188f, -2.0f, 1.9765625f, -1.1328125f, -1.140625f, 0.83984375f, 0.12109375f,
    -0.6171875f, -0.51171875f, -0.546875f, -2.328125f, -2.265625f, -0.0103759766f, -0.4296875f, 1.296875f,
    0.138671875f, 0.5703125f, -0.38671875f, 1.1796875f, -0.5859375f, -0.7734375f, -1.96875f, -1.9375f,
    0.486328125f, -1.25f, 0.0422363281f, 0.0291748047f, 1.09375f, 0.58203125f, -0.58203125f, -0.859375f,
    0.0932617188f, 1.921875f, 0.78515625f, 0.265625f, 0.206054688f, 0.200195312f, 2.09375f, 1.046875f,
    1.671875f, 0.453125f, -0.392578125f, 0.202148438f,
};
// kGoldenProjBf16 [2, 12]
const std::vector<float> kGoldenProjBf16 = {
    -1.1796875f, -0.212890625f, -0.4453125f, -1.7109375f, 1.375f, 2.046875f, -1.5859375f, 0.153320312f,
    1.0625f, -0.118652344f, -0.76171875f, -0.7265625f, 1.4921875f, 2.9375f, -0.046875f, 0.68359375f,
    -1.96875f, 1.25f, -0.16796875f, -3.515625f, 0.2578125f, 0.486328125f, -1.109375f, 2.59375f,
};
// kGoldenProjFp32 [2, 12]
const std::vector<float> kGoldenProjFp32 = {
    -1.18154907f, -0.211221516f, -0.446786702f, -1.7121017f, 1.37643552f, 2.04637766f, -1.58944559f, 0.146070629f,
    1.05724251f, -0.116372645f, -0.758221626f, -0.726891398f, 1.49556422f, 2.94278169f, -0.0420787334f, 0.680736661f,
    -1.96685183f, 1.25044203f, -0.165530771f, -3.50906277f, 0.252774239f, 0.491238505f, -1.11003256f, 2.58537245f,
};

static bool all_finite(std::span<const float> v) {
    return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}

static bool close(std::span<const float> got, std::span<const float> want, float tol, const char* what) {
    float worst = 0.0f;
    if (got.size() != want.size()) return false;
    // std::max(worst, NaN) returns worst, so a NaN has to be caught before it.
    if (!all_finite(got) || !all_finite(want)) {
        std::printf("  %-28s has a NaN or infinity\n", what);
        return false;
    }
    for (size_t i = 0; i < got.size(); ++i) worst = std::max(worst, std::fabs(got[i] - want[i]));
    std::printf("  %-28s max abs diff %.3g (limit %.3g)\n", what, static_cast<double>(worst), static_cast<double>(tol));
    return worst <= tol;
}

static bool same_bits(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

// ---------------------------------------------------------------------------------------------------------------------
// Safetensors fixtures
// ---------------------------------------------------------------------------------------------------------------------
struct TempFile {
    std::string path;
    explicit TempFile(const std::string& content) {
        std::string name = (std::filesystem::temp_directory_path() / "ltx25_test_XXXXXX").string();
        const int fd = ::mkstemp(name.data());
        if (fd < 0) throw std::runtime_error("mkstemp failed");
        ::close(fd);
        path = name;
        std::ofstream out(path, std::ios::binary);
        out << content;
        out.close();
        if (!out) {
            std::remove(path.c_str());      // the destructor does not run when the constructor throws
            throw std::runtime_error("cannot write " + path);
        }
    }
    ~TempFile() { std::remove(path.c_str()); }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
};

static std::string le64(uint64_t v) {
    std::string s;
    for (int i = 0; i < 8; ++i) s.push_back(static_cast<char>(v >> (8 * i)));
    return s;
}
static std::string container(const std::string& header, const std::string& data) {
    return le64(header.size()) + header + data;
}

struct Writer {
    std::string entries, data;
    void add(const std::string& name, const char* dtype, const std::vector<int64_t>& shape, const std::string& bytes) {
        std::string dims;
        for (const int64_t d : shape) dims += (dims.empty() ? "" : ",") + std::to_string(d);
        entries += (entries.empty() ? "\"" : ",\"") + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[" + dims +
                   "],\"data_offsets\":[" + std::to_string(data.size()) + "," + std::to_string(data.size() + bytes.size()) +
                   "]}";
        data += bytes;
    }
    std::string finish() const { return container("{" + entries + "}  ", data); }
};

static std::string bf16_bytes(const std::vector<float>& v) {
    std::string s;
    for (const float f : v) {
        const uint16_t b = f32_to_bf16(f);
        s.push_back(static_cast<char>(b));
        s.push_back(static_cast<char>(b >> 8));
    }
    return s;
}
static std::string raw_bytes(const void* p, size_t n) { return {static_cast<const char*>(p), n}; }

// The comparison itself: NaN and infinity on either side, and the tolerance.
static void test_close() {
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    const auto near = [](float a, float b) { return close(std::vector<float>{0.0f, a}, std::vector<float>{0.0f, b}, 0.5f, "self-test"); };
    CHECK(near(1.0f, 1.25f) && !near(1.0f, 2.0f));
    CHECK(!near(nan, 1.0f) && !near(1.0f, nan) && !near(nan, nan) && !near(inf, inf) && !near(1.0f, -inf));
}

static void test_bf16() {
    CHECK(f32_to_bf16(1.0f) == 0x3F80 && f32_to_bf16(-2.0f) == 0xC000);
    CHECK(f32_to_bf16(std::bit_cast<float>(0x3F808000u)) == 0x3F80);    // tie to even, down
    CHECK(f32_to_bf16(std::bit_cast<float>(0x3F818000u)) == 0x3F82);    // tie to even, up
    CHECK(f32_to_bf16(std::bit_cast<float>(0x3F808001u)) == 0x3F81);
    CHECK(f32_to_bf16(std::numeric_limits<float>::max()) == 0x7F80);
    CHECK(f32_to_bf16(-std::numeric_limits<float>::infinity()) == 0xFF80);
    CHECK(f32_to_bf16(std::numeric_limits<float>::quiet_NaN()) == 0x7FC0);
    for (uint32_t v = 0; v < 65536; ++v)
        if ((v & 0x7FFF) <= 0x7F80 && f32_to_bf16(bf16_to_f32(static_cast<uint16_t>(v))) != v) {
            CHECK(!"BF16 round trip");
            break;
        }

    const float src[3] = {1.5f, std::bit_cast<float>(0x3F800001u), -0.0f};
    uint16_t dst[3];
    CHECK(convert_f32_to_bf16(reinterpret_cast<const std::byte*>(src), dst) == 1);
    CHECK(dst[0] == 0x3FC0 && dst[1] == 0x3F80 && dst[2] == 0x8000);
}

static void test_json() {
    const JsonVal v = parse_json(R"( {"a":[1,-2.5e1,true,null],"b":"x\u00e9\ud83d\ude00\n"} )");
    CHECK(v.find("a")->arr.size() == 4 && v.find("a")->arr[0].i == 1 && v.find("a")->arr[1].d == -25.0);
    CHECK(v.find("b")->s == "x\xC3\xA9\xF0\x9F\x98\x80\n");
    // Raw UTF-8: the first and last code point of every length, and the edges of the surrogate gap.
    for (const char* good : {"\xC2\x80", "\xDF\xBF", "\xE0\xA0\x80", "\xED\x9F\xBF", "\xEE\x80\x80", "\xEF\xBF\xBF",
                             "\xF0\x90\x80\x80", "\xF4\x8F\xBF\xBF"})
        CHECK(parse_json("\"a" + std::string(good) + "b\"").s == "a" + std::string(good) + "b");
    // Stray continuation, overlong forms, surrogates, past U+10FFFF, invalid leads, truncated, bad later bytes.
    for (const char* bad : {"\x80", "\xBF", "\xC0\x80", "\xC1\xBF", "\xE0\x9F\xBF", "\xED\xA0\x80", "\xED\xBF\xBF",
                            "\xF0\x8F\xBF\xBF", "\xF4\x90\x80\x80", "\xF5\x80\x80\x80", "\xFF", "\xC3", "\xE2\x82",
                            "\xE2\x82x", "\xF0\x9F\x98x"})
        CHECK_THROWS(std::runtime_error, "invalid UTF-8", parse_json("\"" + std::string(bad) + "\""));
    CHECK_THROWS(std::runtime_error, "invalid UTF-8", parse_json("\"\xE2\x82"));     // ends inside a sequence
    CHECK_THROWS(std::runtime_error, "duplicate key", parse_json(R"({"a":1,"a":2})"));
    CHECK_THROWS(std::runtime_error, "trailing data", parse_json("{} x"));
    CHECK_THROWS(std::runtime_error, "unterminated string", parse_json(R"({"a)"));
    CHECK_THROWS(std::runtime_error, "lone surrogate", parse_json(R"("\ud800")"));
    CHECK_THROWS(std::runtime_error, "leading zero", parse_json("[01]"));
    CHECK_THROWS(std::runtime_error, "out of range", parse_json("[99999999999999999999]"));
    CHECK_THROWS(std::runtime_error, "nesting is too deep", parse_json(std::string(100000, '[')));
    CHECK_THROWS(std::runtime_error, "expected ',' or ']'", parse_json("[1 2]"));
    CHECK_THROWS(std::runtime_error, "unexpected end", parse_json("[1,"));
}

static void test_loader() {
    const float f32[2] = {1.25f, -3.0f};
    const int64_t i64[1] = {-7};
    Writer w;
    w.add("u8", "U8", {3}, "abc");      // leaves everything after it unaligned
    w.add("bf", "BF16", {2, 2}, bf16_bytes({1.0f, -0.5f, 3.0f, 0.0f}));
    w.add("f32", "F32", {2}, raw_bytes(f32, sizeof f32));
    w.add("f16", "F16", {5}, std::string("\x00\x3C\x00\xC0\x01\x00\xFF\x7B\x00\x7C", 10));
    w.add("i64", "I64", {1}, raw_bytes(i64, sizeof i64));
    w.add("scalar", "BF16", {}, bf16_bytes({2.0f}));
    w.add("none", "F32", {0, 4}, "");
    w.entries += ",\"__metadata__\":{\"format\":\"pt\"}";
    {
        const TempFile tmp(w.finish());
        const SingleSafetensorsFile f(tmp.path);
        CHECK(f.tensors().size() == 7 && f.metadata().at("format") == "pt");
        const StTensor& bf = f.require("bf");
        CHECK(bf.dtype == StDtype::BF16 && bf.shape == (std::vector<int64_t>{2, 2}) && bf.elems == 4 && bf.bytes == 8);
        std::vector<float> v(3);
        f.read_f32(bf, 1, v);
        CHECK(v == (std::vector<float>{-0.5f, 3.0f, 0.0f}));
        v.resize(2);
        f.read_f32(f.require("f32"), 0, v);
        CHECK(v[0] == 1.25f && v[1] == -3.0f);
        v.resize(5);
        f.read_f32(f.require("f16"), 0, v);
        CHECK(v[0] == 1.0f && v[1] == -2.0f && v[2] == 0x1p-24f && v[3] == 65504.0f && std::isinf(v[4]));
        CHECK(f.require("scalar").elems == 1 && f.require("none").bytes == 0);
        CHECK(std::memcmp(f.bytes(f.require("i64")), i64, 8) == 0);
        CHECK(f.find("missing") == nullptr);
        CHECK_THROWS(std::runtime_error, "missing tensor nope", f.require("nope"));
        const auto read = [&](const StTensor& t, uint64_t first, size_t n) {
            std::vector<float> out(n);
            f.read_f32(t, first, out);
            return out;
        };
        CHECK_THROWS(std::out_of_range, "outside tensor bf", read(bf, 1, 4));
        CHECK_THROWS(std::out_of_range, "outside tensor bf", read(bf, ~uint64_t{0}, 1));
        CHECK_THROWS(std::runtime_error, "has dtype U8", read(f.require("u8"), 0, 1));

        // Descriptors: byte ranges, unmodified copies, edited copies and other files' tensors.
        CHECK(f.bytes(bf, 2, 6) == f.bytes(bf) + 2 && f.bytes(bf, 8, 0) == f.bytes(bf) + 8);
        CHECK_THROWS(std::out_of_range, "outside tensor bf", f.bytes(bf, 2, 7));
        CHECK_THROWS(std::out_of_range, "outside tensor bf", f.bytes(bf, 9, 0));
        CHECK_THROWS(std::out_of_range, "outside tensor bf", f.bytes(bf, 1, ~uint64_t{0}));
        const StTensor copy = bf;
        CHECK(f.owns(copy) && f.bytes(copy) == f.bytes(bf) && f.release(copy, 0, 8));
        const auto edited = [&](auto edit) {
            StTensor t = bf;
            edit(t);
            return t;
        };
        for (const StTensor& t : {edited([](StTensor& e) { e.bytes = ~uint64_t{0}; }),
                                  edited([](StTensor& e) { e.elems = uint64_t{1} << 40; }),
                                  edited([](StTensor& e) { e.offset += uint64_t{1} << 40; }),
                                  edited([](StTensor& e) { e.dtype = StDtype::F32; }),
                                  edited([](StTensor& e) { e.name = "other"; }), StTensor{}}) {
            CHECK(!f.owns(t) && !f.release(t, 0, 1));
            CHECK_THROWS(std::invalid_argument, "does not belong", f.bytes(t));
            CHECK_THROWS(std::invalid_argument, "does not belong", read(t, 0, 0));
        }
        Writer longer;
        longer.add("bf", "BF16", {4096}, std::string(8192, '\0'));
        const TempFile other_tmp(longer.finish());
        const SingleSafetensorsFile other(other_tmp.path);
        CHECK_THROWS(std::invalid_argument, "does not belong", read(other.require("bf"), 0, 4096));
    }
    {   // Released pages stay readable.
        std::vector<float> big(300000);
        for (size_t i = 0; i < big.size(); ++i) big[i] = static_cast<float>(i);
        Writer b;
        b.add("big", "F32", {300000}, raw_bytes(big.data(), big.size() * 4));
        const TempFile tmp(b.finish());
        const SingleSafetensorsFile f(tmp.path);
        const StTensor& t = f.require("big");
        std::vector<float> got(big.size());
        size_t chunks = 0;
        for_each_chunk(t.bytes, 65536, [&](uint64_t off, size_t n) {
            std::memcpy(reinterpret_cast<char*>(got.data()) + off, f.bytes(t) + off, n);
            CHECK(f.release(t, off, n));
            ++chunks;
        });
        CHECK(got == big && chunks == (1200000 + 65535) / 65536);
        CHECK(!f.release(t, 0, t.bytes + 1) && !f.release(t, t.bytes + 1, 0));      // outside the tensor: refused
        f.read_f32(t, 0, got);
        CHECK(got == big);
    }
    CHECK_THROWS(std::invalid_argument, "at most 16 MiB", for_each_chunk(1, 2 * kLtx25UploadChunk, [](uint64_t, size_t) {}));
    CHECK_THROWS(std::invalid_argument, "multiple of 64", for_each_chunk(1, 100, [](uint64_t, size_t) {}));

    {   // Chunks are contiguous and the last one is short. (The wrap near UINT64_MAX is 2^40 chunks away: not run.)
        std::vector<uint64_t> seen;
        for_each_chunk(130, 64, [&](uint64_t off, size_t n) { seen.insert(seen.end(), {off, n}); });
        CHECK(seen == (std::vector<uint64_t>{0, 64, 64, 64, 128, 2}));
        for_each_chunk(0, 64, [&](uint64_t, size_t) { CHECK(!"no chunks in an empty tensor"); });
    }

    const auto open_raw = [](const std::string& content) {
        const TempFile tmp(content);
        return SingleSafetensorsFile(tmp.path).tensors().size();
    };
    const auto open = [&](const std::string& header, size_t data) {
        return open_raw(container(header, std::string(data, 'x')));
    };
    const auto one = [&](const std::string& spec, size_t data) { return open("{\"t\":{" + spec + "}}", data); };

    CHECK(open("{}", 0) == 0);
    CHECK_THROWS(std::runtime_error, "cannot open", SingleSafetensorsFile("no/such/file.safetensors"));
    CHECK_THROWS(std::runtime_error, "not a regular file",
                 SingleSafetensorsFile(std::filesystem::temp_directory_path().string()));
    CHECK_THROWS(std::runtime_error, "empty file", open_raw(""));
    CHECK_THROWS(std::runtime_error, "too small", open_raw("1234567"));
    CHECK_THROWS(std::runtime_error, "header length 0", open_raw(le64(0) + "{}"));
    CHECK_THROWS(std::runtime_error, "is invalid", open_raw(le64(~uint64_t{0}) + "{}"));
    CHECK_THROWS(std::runtime_error, "is invalid", open_raw(le64(SingleSafetensorsFile::kMaxHeaderBytes + 1) + "{}"));
    CHECK_THROWS(std::runtime_error, "truncated header", open_raw(le64(3) + "{}"));
    CHECK_THROWS(std::runtime_error, "not a JSON object", open(" {}", 0));
    CHECK_THROWS(std::runtime_error, "not a JSON object", open("[]", 0));
    CHECK_THROWS(std::runtime_error, "is not a string", open(R"({"__metadata__":{"a":1}})", 0));
    CHECK_THROWS(std::runtime_error, "needs exactly", one(R"("dtype":"F32","shape":[1])", 4));
    for (const StDtypeInfo& d : kStDtypes) {
        const std::string n = std::to_string(3 * d.bytes);
        CHECK(one("\"dtype\":\"" + std::string(d.name) + "\",\"shape\":[3],\"data_offsets\":[0," + n + "]", 3 * d.bytes) == 1);
    }
    CHECK(dtype_bytes(StDtype::F64) == 8 && dtype_bytes(StDtype::I32) == 4 && dtype_bytes(StDtype::F8_E4M3) == 1);
    CHECK_THROWS(std::runtime_error, "unsupported dtype F4", one(R"("dtype":"F4","shape":[2],"data_offsets":[0,1])", 1));
    CHECK_THROWS(std::runtime_error, "invalid UTF-8", open("{\"\xFF\":{}}", 0));
    CHECK_THROWS(std::runtime_error, "not a non-negative integer",
                 one(R"("dtype":"F32","shape":[-1],"data_offsets":[0,4])", 4));
    CHECK_THROWS(std::runtime_error, "not a non-negative integer",
                 one(R"("dtype":"F32","shape":[1.0],"data_offsets":[0,4])", 4));
    CHECK_THROWS(std::runtime_error, "not a non-negative integer",
                 one(R"("dtype":"F32","shape":[1],"data_offsets":[-4,0])", 4));
    CHECK_THROWS(std::runtime_error, "not a pair", one(R"("dtype":"F32","shape":[1],"data_offsets":[4])", 4));
    CHECK_THROWS(std::runtime_error, "outside the data section",
                 one(R"("dtype":"F32","shape":[2],"data_offsets":[0,8])", 4));
    CHECK_THROWS(std::runtime_error, "outside the data section",
                 one(R"("dtype":"F32","shape":[1],"data_offsets":[4,0])", 4));
    CHECK_THROWS(std::runtime_error, "outside the data section",
                 one(R"("dtype":"U8","shape":[1],"data_offsets":[9223372036854775806,9223372036854775807])", 4));
    CHECK_THROWS(std::runtime_error, "do not match", one(R"("dtype":"BF16","shape":[1],"data_offsets":[0,4])", 4));
    CHECK_THROWS(std::runtime_error, "element count overflows",
                 one(R"("dtype":"U8","shape":[4294967296,4294967296],"data_offsets":[0,0])", 0));
    CHECK_THROWS(std::runtime_error, "byte count overflows",
                 one(R"("dtype":"I64","shape":[2305843009213693952],"data_offsets":[0,0])", 0));
    const auto two = [&](const char* a, const char* b, size_t data) {
        const std::string head = R"("dtype":"U8","shape":[4],"data_offsets":)";
        return open("{\"a\":{" + head + a + "},\"b\":{" + head + b + "}}", data);
    };
    CHECK(two("[4,8]", "[0,4]", 8) == 2);
    CHECK_THROWS(std::runtime_error, "overlaps or leaves a hole", two("[0,4]", "[2,6]", 8));
    CHECK_THROWS(std::runtime_error, "overlaps or leaves a hole", two("[0,4]", "[0,4]", 4));
    CHECK_THROWS(std::runtime_error, "overlaps or leaves a hole", two("[0,4]", "[5,9]", 9));
    CHECK_THROWS(std::runtime_error, "trailing bytes", two("[0,4]", "[4,8]", 9));
}

static void test_shapes() {
    // Geometry measured by, or derived for, the lab's streaming packets at 256x256 and 24 fps.
    const int expected[][4] = {{49, 7, 51, 96480}, {97, 13, 101, 192480}, {121, 16, 126, 240480},
                               {145, 19, 151, 288480}, {169, 22, 176, 336480}};
    for (const auto& e : expected) {
        CHECK(temporal_latents(e[0]) == e[1]);
        CHECK(stage_a_tokens(e[0], 256, 256) == e[1] * 16 && stage_b_tokens(e[0], 256, 256) == e[1] * 64);
        CHECK(audio_tokens(e[0]) == e[2] && audio_waveform_samples(e[2]) == e[3]);
    }
    CHECK(temporal_latents(1) == 1 && stage_b_tokens(9, 704, 1280) == 2 * 22 * 40);
    CHECK(audio_tokens(9, 50.0) == 4 && audio_tokens(25, 250.0) == 2);      // 4.5 and 2.5: ties to even
    for (const int f : {0, -7, 8, 24, 50, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()})
        CHECK_THROWS(std::invalid_argument, "8n + 1", temporal_latents(f));
    CHECK_THROWS(std::invalid_argument, "multiples of 64", stage_a_tokens(9, 256, 255));
    CHECK_THROWS(std::invalid_argument, "multiples of 64", stage_b_tokens(9, 32, 256));
    CHECK_THROWS(std::invalid_argument, "multiples of 64", stage_b_tokens(9, 0, 256));
    CHECK_THROWS(std::invalid_argument, "fps", audio_tokens(9, 0.0));
    CHECK_THROWS(std::invalid_argument, "fps", audio_tokens(9, std::numeric_limits<double>::quiet_NaN()));
    CHECK_THROWS(std::invalid_argument, "too short", audio_tokens(1, 1000.0));
    CHECK_THROWS(std::invalid_argument, "too long", audio_tokens(9, 1e-9));
    CHECK_THROWS(std::invalid_argument, "positive", audio_waveform_samples(0));

    CHECK((SIGMAS_A == std::array<float, 9>{1.0f, 0.99375f, 0.9875f, 0.98125f, 0.975f, 0.909375f, 0.725f, 0.421875f, 0.0f}));
    CHECK((SIGMAS_B == std::array<float, 4>{0.85f, 0.7250f, 0.4219f, 0.0f}));
    Ltx25ScheduleConfig s;
    s.validate();
    s.sigmas_b[1] = 0.9f;
    CHECK_THROWS(std::invalid_argument, "strictly decrease", s.validate());
    for (const float v : {-1.0f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        s = {};
        s.s_noise = v;
        CHECK_THROWS(std::invalid_argument, "s_noise", s.validate());
    }
}

static void test_config_limits() {
    constexpr int kMax = std::numeric_limits<int>::max();
    const auto with = [](auto edit) {
        Ltx25GemmaConfig c;
        edit(c);
        return c;
    };
    using C = Ltx25GemmaConfig;
    const C layers = with([](C& c) { c.n_layers = kMax; });
    CHECK_THROWS(std::overflow_error, "too many layers", layers.n_states());
    CHECK_THROWS(std::overflow_error, "too many layers", layers.proj_in_dim());
    CHECK_THROWS(std::invalid_argument, "projection input is too wide", layers.validate());
    CHECK(!layers.is_global(kMax));     // 2^31 is not a multiple of 6

    const C heads = with([](C& c) { c.n_heads = 1 << 24; });
    CHECK_THROWS(std::invalid_argument, "sliding Q projection is too wide", heads.validate());
    CHECK_THROWS(std::overflow_error, "does not fit in an int", heads.q_dim(0));
    CHECK_THROWS(std::overflow_error, "does not fit in an int", heads.layer_bytes(0));
    const C global = with([](C& c) { c.head_dim_global = 1 << 28; });
    CHECK_THROWS(std::invalid_argument, "global Q projection is too wide", global.validate());
    const C kv = with([](C& c) { c.n_kv_heads_swa = 1 << 24; });
    CHECK_THROWS(std::overflow_error, "does not fit in an int", kv.kv_dim(0));
    const C width = with([](C& c) { c.hidden_size = kMax; });
    CHECK_THROWS(std::invalid_argument, "projection input is too wide", width.validate());

    // float(INT_MAX - 1) rounds up to 2^31. A fraction that rounds up never rotates more than the head has.
    const C rope = with([](C& c) { c.n_heads = c.n_kv_heads_swa = 1, c.head_dim_global = kMax - 1, c.partial_rotary_global = 1.0f; });
    CHECK_THROWS(std::invalid_argument, "rotating head dimension", rope.validate());
    CHECK_THROWS(std::invalid_argument, "rotating head dimension", rope.rope_pairs(5));
    const int odd_float = (1 << 25) + 6;
    CHECK(with([&](C& c) { c.head_dim_global = odd_float, c.partial_rotary_global = 1.0f; }).rope_pairs(5) == odd_float / 2);

    for (const float v : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()})
        for (float C::* field : {&C::rope_theta_swa, &C::rope_theta_global, &C::rms_eps, &C::proj_eps})
            CHECK_THROWS(std::invalid_argument, "must be finite", with([&](C& c) { c.*field = v; }).validate());

    // Weight bytes: every one of these wrapped to a small number, or was near to it, before the arithmetic was checked.
    const uint64_t top = ~uint64_t{0};
    CHECK_THROWS(std::overflow_error, "multiplication", detail::checked_mul(uint64_t{1} << 32, uint64_t{1} << 32));
    CHECK_THROWS(std::overflow_error, "addition", detail::checked_sum(top, uint64_t{0}, uint64_t{1}));
    CHECK(detail::checked_mul(top, 1) == top && detail::checked_add(top - 1, 1) == top);
    const C huge = with([](C& c) { c.vocab_size = c.hidden_size = c.ff_size = kMax; });
    CHECK_THROWS(std::overflow_error, "overflows", huge.layer_bytes(0));

    const std::vector<uint64_t> cards(4, top);
    const auto place = [&](const Ltx25DitConfig& d, uint64_t reserve = 0) {
        return plan_ltx25_placement(4, cards, reserve, {}, d).cards.size();
    };
    CHECK(place({}) == 4);
    // 20 blocks of 2^64 / 20 + 1 bytes wrap to 4 bytes.
    CHECK_THROWS(std::overflow_error, "multiplication", place({.block_bytes = top / 20 + 1}));
    CHECK_THROWS(std::overflow_error, "addition", place({.non_block_bytes = top}));
    CHECK_THROWS(std::overflow_error, "addition", place({.audio_vae_bytes = top}));
    CHECK_THROWS(std::runtime_error, "card 0 has", place({}, top));
    CHECK_THROWS(std::invalid_argument, "projection input is too wide", plan_ltx25_placement(4, cards, 0, layers));
}

static void test_placement() {
    const Ltx25GemmaConfig g;
    const Ltx25DitConfig d;
    int global = 0;
    for (int l = 0; l < 48; ++l) global += g.is_global(l);
    CHECK(global == 8 && g.is_global(5) && g.is_global(47) && !g.is_global(0) && !g.is_global(46));
    CHECK(g.proj_in_dim() == 188160 && g.rope_pairs(0) == 128 && g.rope_pairs(5) == 64);
    CHECK(std::fabs(g.embed_scale() - 61.967734f) < 1e-5f);
    // Byte counts from the encoder placement receipt.
    CHECK(g.layer_bytes(0) == 448297986 && g.layer_bytes(5) == 483688450);
    CHECK(g.layer_range_bytes(0, 48) == 21801427040 && g.layer_range_bytes(24, 48) == 10900713520);
    CHECK(g.projection_bytes() == 770707456 + 1541414912ull && g.embedding_bytes() == 2013265920);

    const uint64_t b70 = uint64_t{32656} << 20;
    const Ltx25PlacementPlan p4 = plan_ltx25_placement(4, b70);
    CHECK(p4.cards.size() == 4);
    CHECK(p4.cards[0].dit_non_block && p4.cards[0].dit_first == 0 && p4.cards[0].dit_end == 20 && p4.cards[0].upscaler);
    CHECK(p4.cards[0].weight_bytes == 20354257920 + 995735808);     // receipt minus its 40,000-byte sigma buffer
    CHECK(p4.cards[1].dit_first == 20 && p4.cards[1].dit_end == 48 && p4.cards[1].weight_bytes == 21653793280);
    CHECK(p4.cards[2].gemma_non_layer && p4.cards[2].gemma_first == 0 && p4.cards[2].gemma_end == 36);
    CHECK(p4.cards[3].gemma_first == 36 && p4.cards[3].gemma_end == 48 && p4.cards[3].video_vae && p4.cards[3].audio_vae);
    const Ltx25PlacementPlan p6 = plan_ltx25_placement(6, b70);
    CHECK(p6.cards.size() == 6 && p6.cards[0].dit_non_block);
    const int split[5] = {0, 10, 23, 36, 48};
    for (size_t i = 0; i < 4; ++i) CHECK(p6.cards[i].dit_first == split[i] && p6.cards[i].dit_end == split[i + 1]);
    CHECK(p6.cards[4].gemma_non_layer && p6.cards[4].gemma_first == 0 && p6.cards[4].gemma_end == 48);
    CHECK(p6.cards[5].upscaler && p6.cards[5].video_vae && p6.cards[5].audio_vae && p6.cards[5].dit_end == 0);

    // Every component is placed exactly once.
    const uint64_t all = 48 * d.block_bytes + d.non_block_bytes + d.upscaler_bytes + d.video_vae_bytes + d.audio_vae_bytes +
                         g.layer_range_bytes(0, 48) + g.non_layer_bytes();
    for (const auto* p : {&p4, &p6}) {
        uint64_t total = 0;
        for (const auto& c : p->cards) total += c.weight_bytes;
        CHECK(total == all);
    }

    // Fail closed, exact to the byte.
    const uint64_t need = p4.cards[1].weight_bytes + kLtx25DefaultRuntimeReserve;
    CHECK(plan_ltx25_placement(4, need).cards.size() == 4);
    CHECK_THROWS(std::runtime_error, "card 1 has", plan_ltx25_placement(4, need - 1));
    CHECK_THROWS(std::runtime_error, "card 0 has", plan_ltx25_placement(4, uint64_t{0}));
    CHECK_THROWS(std::runtime_error, "card 4 has", plan_ltx25_placement(6, uint64_t{24} << 30));
    const std::vector<uint64_t> uneven = {b70, b70, b70, uint64_t{4} << 30};
    CHECK_THROWS(std::runtime_error, "card 3 has", plan_ltx25_placement(4, uneven));
    CHECK_THROWS(std::invalid_argument, "one usable byte count", plan_ltx25_placement(6, uneven));
    for (const int n : {-1, 0, 1, 2, 3, 5, 7, 8})
        CHECK_THROWS(std::invalid_argument, "4 or 6 cards", plan_ltx25_placement(n, b70));
}

static void test_sampler() {
    std::vector<float> x = {1.0f, -2.0f, 0.5f};
    const std::vector<float> d = {0.0f, 2.0f, 0.5f}, noise = {1.0f, -1.0f, 0.25f};
    euler_step(x, d, 1.0f, 0.75f);
    CHECK(x == (std::vector<float>{0.75f, -1.0f, 0.5f}));
    x[0] = std::numeric_limits<float>::infinity();
    euler_step(x, d, 0.421875f, 0.0f);
    CHECK(x == d);      // the last step returns the prediction itself

    std::vector<float> a = {1.0f, -2.0f, 0.5f}, b = a;
    euler_ancestral_step(a, d, {}, 0.725f, 0.421875f, 0.0f);
    euler_step(b, d, 0.725f, 0.421875f);
    CHECK(same_bits(a, b));
    // One eta = 1 step by hand: sigma 0.8 -> 0.4, sigma_down 0.2.
    std::vector<float> c = {1.0f, -2.0f, 0.5f};
    euler_ancestral_step(c, d, noise, 0.8f, 0.4f);
    const double renoise = std::sqrt(0.16 - 0.04 * 0.36 / 0.64);
    for (size_t i = 0; i < 3; ++i) {
        const double x0[3] = {1.0, -2.0, 0.5};
        const double want = 0.75 * (0.25 * x0[i] + 0.75 * static_cast<double>(d[i])) + static_cast<double>(noise[i]) * renoise;
        CHECK(std::fabs(static_cast<double>(c[i]) - want) < 1e-6);
    }
    // A tiny eta: the radicand rounds to -2^-24 on the first pair.
    for (const auto& [from, to] : {std::pair{0.98125f, 0.975f}, {1.0f, 0.99375f}, {0.725f, 0.421875f}, {0.85f, 0.725f}}) {
        std::vector<float> tiny = {1.0f, -2.0f, 0.5f}, plain = tiny;
        euler_ancestral_step(tiny, d, noise, from, to, 1e-6f);
        euler_step(plain, d, from, to);
        CHECK(all_finite(tiny));
        for (size_t i = 0; i < 3; ++i) CHECK(std::fabs(tiny[i] - plain[i]) < 5e-3f);
    }
    for (const float v : {-1.0f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()})
        CHECK_THROWS(std::invalid_argument, "s_noise", euler_ancestral_step(x, d, noise, 0.8f, 0.4f, 1.0f, v));
    CHECK_THROWS(std::invalid_argument, "sizes differ", euler_step(x, std::span(d).first(2), 1.0f, 0.5f));
    CHECK_THROWS(std::invalid_argument, "sigma_next < sigma", euler_step(x, d, 0.5f, 0.5f));
    CHECK_THROWS(std::invalid_argument, "sigma_next < sigma", euler_step(x, d, 0.0f, 0.0f));
    CHECK_THROWS(std::invalid_argument, "sigma_next < sigma",
                 euler_step(x, d, std::numeric_limits<float>::quiet_NaN(), 0.0f));
    CHECK_THROWS(std::invalid_argument, "noise size", euler_ancestral_step(x, d, {}, 1.0f, 0.5f));

    // [2 channels][3 slots][2 elements]: slot 0 pinned, slot 1 half, slot 2 free.
    std::vector<float> out(12), anchor(12);
    for (size_t i = 0; i < 12; ++i) {
        out[i] = static_cast<float>(i);
        anchor[i] = 100.0f + static_cast<float>(i);
    }
    blend_anchor(out, anchor, std::vector<float>{0.0f, 0.5f, 1.0f}, 2, 2);
    CHECK(out == (std::vector<float>{100, 101, 52, 53, 4, 5, 106, 107, 58, 59, 10, 11}));
    CHECK_THROWS(std::invalid_argument, "shapes differ", blend_anchor(out, anchor, std::vector<float>(3), 2, 3));
    CHECK_THROWS(std::invalid_argument, "shapes differ", blend_anchor(out, anchor, std::vector<float>{}, 2, 2));
    CHECK_THROWS(std::invalid_argument, "in [0, 1]", blend_anchor(out, anchor, std::vector<float>{0, 1.5f, 0}, 2, 2));
}

// ---------------------------------------------------------------------------------------------------------------------
// Tiny Gemma: layer 0 sliding (window 4), layer 1 global with K = V
// ---------------------------------------------------------------------------------------------------------------------
static Ltx25GemmaConfig tiny_config() {
    Ltx25GemmaConfig c;
    c.vocab_size = 64;
    c.hidden_size = 32;
    c.ff_size = 48;
    c.n_layers = 2;
    c.global_every = 2;
    c.n_heads = 4;
    c.n_kv_heads_swa = 2;
    c.head_dim_swa = 16;
    c.head_dim_global = 32;
    c.sliding_window = 4;
    c.min_seq_len = 16;
    c.video_dim = 8;
    c.audio_dim = 4;
    return c;
}

static uint32_t hash8(uint32_t tensor, uint32_t i) {
    uint32_t x = i * 0x9E3779B1u + tensor * 0x85EBCA77u + 1u;
    x ^= x >> 15;
    x *= 0xC2B2AE3Du;
    x ^= x >> 13;
    return x >> 24;
}
// Both are exact in BF16.
static std::vector<float> matrix(uint32_t tensor, int64_t n) {
    std::vector<float> v;
    for (int64_t i = 0; i < n; ++i) v.push_back((static_cast<float>(hash8(tensor, static_cast<uint32_t>(i))) - 128.0f) / 256.0f);
    return v;
}
static std::vector<float> norm_weight(uint32_t tensor, int64_t n) {
    std::vector<float> v;
    for (int64_t i = 0; i < n; ++i) v.push_back(static_cast<float>(64 + hash8(tensor, static_cast<uint32_t>(i)) % 128) / 128.0f);
    return v;
}

struct TinyEdits {
    std::string prefix = {};
    std::string drop = {};      // leave this tensor out
    bool global_v = false;      // give the global layer a v_proj
    bool wide_q_norm = false;
    std::string retype = {};    // write this tensor as I16: the same size as BF16
};

static std::string tiny_checkpoint(const Ltx25GemmaConfig& c, const TinyEdits& edits = {}) {
    Writer w;
    const auto add = [&](const std::string& name, const std::vector<int64_t>& shape, const std::vector<float>& v) {
        if (name != edits.drop) w.add(name, name == edits.retype ? "I16" : "BF16", shape, bf16_bytes(v));
    };
    const auto mat = [&](const std::string& name, uint32_t id, int64_t r, int64_t k) { add(name, {r, k}, matrix(id, r * k)); };
    const auto vec = [&](const std::string& name, uint32_t id, int64_t n) { add(name, {n}, norm_weight(id, n)); };
    const std::string m = edits.prefix + "model.";
    const int64_t D = c.hidden_size, F = c.ff_size;
    w.add(edits.prefix + "vision_model.patch_dense.weight", "BF16", {1}, bf16_bytes({9.0f}));
    w.add("tokenizer_json", "U8", {2}, "{}");
    mat(m + "embed_tokens.weight", 1, c.vocab_size, D);
    vec(m + "norm.weight", 2, D);
    for (int l = 0; l < c.n_layers; ++l) {
        const uint32_t id = 16 * (static_cast<uint32_t>(l) + 1);
        const std::string p = m + "layers." + std::to_string(l) + ".";
        const int64_t hd = c.head_dim(l);
        mat(p + "self_attn.q_proj.weight", id, c.q_dim(l), D);
        mat(p + "self_attn.k_proj.weight", id + 1, c.kv_dim(l), D);
        if (!c.is_global(l) || edits.global_v) mat(p + "self_attn.v_proj.weight", id + 2, c.kv_dim(l), D);
        mat(p + "self_attn.o_proj.weight", id + 3, D, c.q_dim(l));
        vec(p + "self_attn.q_norm.weight", id + 4, edits.wide_q_norm ? 2 * hd : hd);
        vec(p + "self_attn.k_norm.weight", id + 5, hd);
        mat(p + "mlp.gate_proj.weight", id + 6, F, D);
        mat(p + "mlp.up_proj.weight", id + 7, F, D);
        mat(p + "mlp.down_proj.weight", id + 8, D, F);
        vec(p + "input_layernorm.weight", id + 9, D);
        vec(p + "post_attention_layernorm.weight", id + 10, D);
        vec(p + "pre_feedforward_layernorm.weight", id + 11, D);
        vec(p + "post_feedforward_layernorm.weight", id + 12, D);
        add(p + "layer_scalar", {1}, {l == 0 ? 0.75f : 1.25f});
    }
    w.add(edits.prefix + "multi_modal_projector.embedding_projection.weight", "BF16", {1}, bf16_bytes({9.0f}));
    w.add(edits.prefix + "audio_projector.embedding_projection.weight", "BF16", {1}, bf16_bytes({9.0f}));
    w.add("mystery.weight", "BF16", {1}, bf16_bytes({9.0f}));
    const std::string t = "text_embedding_projection.";
    mat(t + "video_aggregate_embed.weight", 3, c.video_dim, c.proj_in_dim());
    add(t + "video_aggregate_embed.bias", {c.video_dim}, matrix(4, c.video_dim));
    mat(t + "audio_aggregate_embed.weight", 5, c.audio_dim, c.proj_in_dim());
    add(t + "audio_aggregate_embed.bias", {c.audio_dim}, matrix(6, c.audio_dim));
    return w.finish();
}

static void test_binding() {
    const Ltx25GemmaConfig c = tiny_config();
    for (const char* prefix : {"", "gemma3_12b.transformer."}) {
        const TempFile tmp(tiny_checkpoint(c, {.prefix = prefix}));
        const SingleSafetensorsFile f(tmp.path);
        const Ltx25TextBinding b = bind_ltx25_text_encoder(f, c);
        CHECK(b.prefix == prefix && b.layers.size() == 2 && b.layers[0].v && !b.layers[1].v);
        CHECK(b.skipped.size() == 4 && b.unexpected == std::vector<std::string>{"mystery.weight"});
        uint64_t layer0 = 0;
        for (const StTensor& t : f.tensors())
            if (t.name.find("model.layers.0.") != std::string::npos) layer0 += t.bytes;
        CHECK(layer0 == c.layer_bytes(0));
    }
    const auto bind = [&](const TinyEdits& e) {
        const TempFile tmp(tiny_checkpoint(c, e));
        const SingleSafetensorsFile f(tmp.path);
        return bind_ltx25_text_encoder(f, c).layers.size();
    };
    CHECK_THROWS(std::runtime_error, "must share K and V", bind({.global_v = true}));
    CHECK_THROWS(std::runtime_error, "shape is 32, expected 16", bind({.wide_q_norm = true}));
    CHECK_THROWS(std::runtime_error, "missing tensor model.layers.1.layer_scalar", bind({.drop = "model.layers.1.layer_scalar"}));
    CHECK_THROWS(std::runtime_error, "missing tensor text_embedding_projection.audio_aggregate_embed.bias",
                 bind({.drop = "text_embedding_projection.audio_aggregate_embed.bias"}));
    CHECK_THROWS(std::runtime_error, "exactly one Gemma-4 text stack",
                 bind({.drop = "model.layers.0.self_attn.q_norm.weight"}));
    CHECK_THROWS(std::runtime_error, "dtype I16 is not BF16 or F32", bind({.retype = "model.norm.weight"}));
}

static void test_card_bytes() {
    // The real checkpoint on one card. The BF16 parts are all multiples of 64 bytes, so the packed weights are the plain
    // sum without the 48 layer scalars, which stay on the host.
    const Ltx25GemmaConfig g;
    const Ltx25TextCardBytes one = ltx25_text_card_bytes(g, 0, 48, true, 1024);
    CHECK(one.weights == g.layer_range_bytes(0, 48) + g.projection_bytes() + g.final_norm_bytes() - 48 * 2);
    CHECK(one.scratch == uint64_t{1024} * 4 * (2 * 3840 + 8192 + 2 * 2048 + 2 * 15360 + 256 + 512));
    CHECK(one.encode == uint64_t{1024} * 4 * (2 * 188160 + 4096 + 2048));
    CHECK(one.total() == one.weights + one.scratch + one.encode);
    const Ltx25TextCardBytes a = ltx25_text_card_bytes(g, 0, 24, true, 1024), b = ltx25_text_card_bytes(g, 24, 48, false, 1024);
    CHECK(a.weights + b.weights == one.weights && b.encode == uint64_t{1024} * 4 * 24 * 3840);

    // The tiny one, whose parts do need padding, against the parts the encoder uploads.
    const Ltx25GemmaConfig c = tiny_config();
    const TempFile tmp(tiny_checkpoint(c));
    const SingleSafetensorsFile f(tmp.path);
    const Ltx25TextBinding bound = bind_ltx25_text_encoder(f, c);
    uint64_t want = 0, plain = 0;
    const auto part = [&](const StTensor* t) {
        if (!t) return;
        want += 2 * aligned_bf16_elems(t->elems);
        plain += t->bytes;
    };
    for (const GemmaLayerTensors& t : bound.layers)
        for (const StTensor* p : {t.q, t.k, t.v, t.o, t.gate, t.up, t.down, t.q_norm, t.k_norm, t.input_norm,
                                  t.post_attn_norm, t.pre_ff_norm, t.post_ff_norm})
            part(p);
    for (const StTensor* p : {bound.final_norm, bound.video_weight, bound.video_bias, bound.audio_weight, bound.audio_bias}) part(p);
    CHECK(ltx25_text_card_bytes(c, 0, 2, true, 16).weights == want && want > plain);

    CHECK(aligned_bf16_elems(1) == 32 && aligned_bf16_elems(32) == 32 && aligned_bf16_elems(33) == 64);
    CHECK_THROWS(std::overflow_error, "addition", aligned_bf16_elems(~uint64_t{0}));
    CHECK_THROWS(std::overflow_error, "addition", Ltx25TextCardBytes{~uint64_t{0}, 1, 0}.total());
    CHECK_THROWS(std::invalid_argument, "layer range", ltx25_text_card_bytes(g, 24, 24, false, 1024));
    CHECK_THROWS(std::invalid_argument, "layer range", ltx25_text_card_bytes(g, 0, 49, true, 1024));
    CHECK_THROWS(std::invalid_argument, "max_rows", ltx25_text_card_bytes(g, 0, 48, true, 0));
}

static void test_layout() {
    const Ltx25GemmaConfig c = tiny_config();
    const std::vector<int32_t> tokens = {2, 5, 17};
    const TokenLayout full = make_token_layout(c, tokens, TextWindow::FullLeftPadded);
    CHECK(full.seq_len == 16 && full.rows == 16 && full.first_position == 0 && full.first_real_row == 13);
    CHECK(full.tokens[12] == 0 && full.tokens[13] == 2 && full.tokens[15] == 17);
    const TokenLayout tight = make_token_layout(c, tokens, TextWindow::Suffix);
    CHECK(tight.seq_len == 16 && tight.rows == 3 && tight.first_position == 13 && tight.first_real_row == 0);
    const TokenLayout wide = make_token_layout(c, tokens, TextWindow::Suffix, 8);
    CHECK(wide.rows == 8 && wide.first_position == 8 && wide.first_real_row == 5);
    const TokenLayout longer = make_token_layout(c, std::vector<int32_t>(20, 2), TextWindow::FullLeftPadded);
    CHECK(longer.seq_len == 20 && longer.rows == 20 && longer.first_real_row == 0);

    const auto layout = [&](const std::vector<int32_t>& t, int rows = 0) {
        return make_token_layout(c, t, TextWindow::Suffix, rows).rows;
    };
    CHECK_THROWS(std::invalid_argument, "empty", layout({}));
    CHECK_THROWS(std::invalid_argument, "BOS", layout({5, 2}));
    CHECK_THROWS(std::invalid_argument, "pad token inside", layout({2, 0, 5}));
    CHECK_THROWS(std::invalid_argument, "out of range", layout({2, 64}));
    CHECK_THROWS(std::invalid_argument, "out of range", layout({2, -1}));
    CHECK_THROWS(std::invalid_argument, "must hold the prompt", layout(tokens, 2));
    CHECK_THROWS(std::invalid_argument, "must hold the prompt", layout(tokens, 17));

    const std::vector<float> table = make_rope_table(c, 1, 13, 3);
    CHECK(c.rope_pairs(1) == 4 && table.size() == 3 * 4 * 2);
    CHECK(table[0] == std::cos(13.0f) && table[1] == std::sin(13.0f));
}

static void test_encoder() {
    const Ltx25GemmaConfig c = tiny_config();
    const TempFile tmp(tiny_checkpoint(c));
    const SingleSafetensorsFile f(tmp.path);
    const GemmaCpuWeights w = load_gemma_cpu_weights(f, bind_ltx25_text_encoder(f, c));
    const std::vector<int32_t> tokens = {2, 5, 17, 40, 9, 33, 12};
    const size_t N = tokens.size(), D = 32;

    const Ltx25TextOutput fp = run_gemma4_ltx_cpu_ref(c, w, tokens, TextWindow::FullLeftPadded, 0, ProjectionMath::Fp32);
    CHECK(fp.states.size() == 3 * N * D && fp.video.size() == N * 8 && fp.audio.size() == N * 4);
    const auto state = [&](size_t l, size_t row) { return std::span(fp.states).subspan((l * N + row) * D, D); };
    CHECK(state(0, 0)[3] == w.embed[2 * D + 3] * std::sqrt(32.0f));
    CHECK(close(state(1, N - 1), kGoldenState1Last, 1e-5f, "sliding layer output"));
    std::vector<float> state2;
    for (const size_t row : {0, 3, 6}) state2.insert(state2.end(), state(2, row).begin(), state(2, row).begin() + 16);
    CHECK(close(state2, kGoldenState2, 1e-5f, "global layer + final norm"));

    const auto joined = [&](const Ltx25TextOutput& o) {     // [n][video | audio], the reference's output layout
        std::vector<float> v;
        for (size_t r = 0; r < N; ++r) {
            v.insert(v.end(), o.video.begin() + static_cast<long>(r * 8), o.video.begin() + static_cast<long>(r * 8 + 8));
            v.insert(v.end(), o.audio.begin() + static_cast<long>(r * 4), o.audio.begin() + static_cast<long>(r * 4 + 4));
        }
        return v;
    };
    CHECK(close(joined(fp), kGoldenFp32, 1e-5f, "end to end, FP32 projection"));
    // An FP32-level difference in a state can move a BF16 rounding, so this one has a BF16-sized limit.
    const Ltx25TextOutput full = run_gemma4_ltx_cpu_ref(c, w, tokens, TextWindow::FullLeftPadded);
    CHECK(all_finite(full.states));     // same_bits below would accept equal NaNs
    CHECK(close(joined(full), kGoldenBf16, 0.02f, "end to end, BF16 projection"));

    // Every window gives the full padded sequence's bits.
    for (const int rows : {0, 7, 8, 11, 16}) {
        const Ltx25TextOutput part = run_gemma4_ltx_cpu_ref(c, w, tokens, TextWindow::Suffix, rows);
        CHECK(part.layout.rows == (rows ? rows : 7));
        CHECK(same_bits(part.states, full.states) && same_bits(part.video, full.video) && same_bits(part.audio, full.audio));
    }
    // ... and the comparison notices wrong positions, a missing window mask and K != V.
    const auto differs = [&](const Ltx25GemmaConfig& cfg, const GemmaCpuWeights& weights) {
        return !same_bits(run_gemma4_ltx_cpu_ref(cfg, weights, tokens, TextWindow::Suffix).states, full.states);
    };
    Ltx25GemmaConfig other = c;
    other.min_seq_len = 7;
    CHECK(differs(other, w));
    other = c;
    other.sliding_window = 1024;
    CHECK(differs(other, w));
    GemmaCpuWeights changed = w;
    changed.layers[1].k[0] += 0.25f;
    CHECK(differs(c, changed));
    CHECK(!differs(c, w));

    // Weights that do not fit the config are refused, not read out of bounds.
    const auto run = [&](auto edit) {
        GemmaCpuWeights bad = w;
        edit(bad);
        return run_gemma4_ltx_cpu_ref(c, bad, tokens, TextWindow::Suffix).video.size();
    };
    using W = GemmaCpuWeights;
    CHECK_THROWS(std::invalid_argument, "embed has", run([](W& e) { e.embed.pop_back(); }));
    CHECK_THROWS(std::invalid_argument, "1 weight layers", run([](W& e) { e.layers.pop_back(); }));
    CHECK_THROWS(std::invalid_argument, "layer 0 v has 0", run([](W& e) { e.layers[0].v.clear(); }));
    CHECK_THROWS(std::invalid_argument, "layer 1 v has", run([](W& e) { e.layers[1].v = e.layers[1].k; }));
    CHECK_THROWS(std::invalid_argument, "layer 1 q_norm has", run([](W& e) { e.layers[1].q_norm.push_back(1.0f); }));
    CHECK_THROWS(std::invalid_argument, "video_bias has", run([](W& e) { e.video_bias.resize(4096); }));
    CHECK_THROWS(std::invalid_argument, "audio_weight has", run([](W& e) { e.audio_weight.clear(); }));
}

static void test_projection() {
    // Inputs exact in BF16, so the BF16 path has to match the reference bit for bit.
    const Ltx25GemmaConfig c = tiny_config();
    std::vector<float> states;
    for (uint32_t l = 0; l < 3; ++l)
        for (const float v : matrix(100 + l, 2 * 32)) states.push_back(v * std::array{1.0f, 3.0f, 9.0f}[l]);
    for (const ProjectionMath math : {ProjectionMath::Bf16, ProjectionMath::Fp32}) {
        std::vector<float> got;
        const auto run = [&](uint32_t id, int out_dim) {
            return cpu::project_states(states, 3, 32, matrix(id, out_dim * c.proj_in_dim()), matrix(id + 1, out_dim), 1e-6f, math);
        };
        const std::vector<float> video = run(3, 8), audio = run(5, 4);
        for (size_t r = 0; r < 2; ++r) {
            got.insert(got.end(), video.begin() + static_cast<long>(r * 8), video.begin() + static_cast<long>(r * 8 + 8));
            got.insert(got.end(), audio.begin() + static_cast<long>(r * 4), audio.begin() + static_cast<long>(r * 4 + 4));
        }
        if (math == ProjectionMath::Bf16) CHECK(same_bits(got, kGoldenProjBf16));
        else CHECK(close(got, kGoldenProjFp32, 2e-6f, "projection, FP32"));
    }
}

int main() {
    test_close();
    test_bf16();
    test_json();
    test_loader();
    test_shapes();
    test_config_limits();
    test_placement();
    test_sampler();
    test_binding();
    test_card_bytes();
    test_layout();
    test_encoder();
    test_projection();
    std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
    return g_failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
