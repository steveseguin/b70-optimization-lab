// Host-only test of runtime/l0_kernel_dispatch.hpp against a mock Level Zero table (no GPU, driver, SYCL or oneAPI):
//   g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -Werror
//       -Iarcane/include/runtime arcane/tests/test_w25t_l0_kernel_dispatch_cpu.cpp -o /tmp/t && /tmp/t
#include "l0_kernel_dispatch.hpp"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>

#if defined(SYCL_LANGUAGE_VERSION) || defined(B70_L0_ENABLE_SYCL_INTEROP)
#error "the core header must not pull in SYCL"
#endif

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

namespace {

struct Mock {
    std::set<uintptr_t> modules, logs;      // live handles
    std::map<uintptr_t, uintptr_t> kernels; // live kernel -> its module
    uintptr_t next = 0x1000;
    int module_destroys = 0, kernel_destroys = 0, bad_destroys = 0;
    int set_group_calls = 0, set_arg_calls = 0, launches = 0, arg_launches = 0;
    ze_result_t module_rc = ZE_RESULT_SUCCESS, kernel_rc = ZE_RESULT_SUCCESS, props_rc = ZE_RESULT_SUCCESS;
    ze_result_t group_rc = ZE_RESULT_SUCCESS, append_rc = ZE_RESULT_SUCCESS;
    int fail_arg = -1;
    bool null_module = false, null_kernel = false;
    std::string log_text;
    ze_module_format_t format{};
    uint32_t n_args = 3, spill = 0, priv = 0;
    std::vector<std::pair<size_t, std::vector<unsigned char>>> args; // last value of each argument
    std::vector<bool> arg_null;
    ze_group_count_t groups{};
    b70::L0GroupSize local{};
} g;

template <class H> H to_handle(uintptr_t v) { return reinterpret_cast<H>(v); }

ze_result_t ZE_APICALL m_module_create(ze_context_handle_t, ze_device_handle_t, const ze_module_desc_t* d,
                                       ze_module_handle_t* out, ze_module_build_log_handle_t* log) {
    CHECK(d->stype == ZE_STRUCTURE_TYPE_MODULE_DESC && d->pInputModule && d->inputSize >= 4);
    g.format = d->format;
    if (log) { g.logs.insert(++g.next); *log = to_handle<ze_module_build_log_handle_t>(g.next); }
    if (g.module_rc != ZE_RESULT_SUCCESS) return g.module_rc;
    if (g.null_module) return ZE_RESULT_SUCCESS;
    g.modules.insert(++g.next);
    *out = to_handle<ze_module_handle_t>(g.next);
    return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL m_module_destroy(ze_module_handle_t h) {
    ++g.module_destroys;
    if (!g.modules.erase(reinterpret_cast<uintptr_t>(h))) ++g.bad_destroys;
    for (const auto& [k, m] : g.kernels) if (m == reinterpret_cast<uintptr_t>(h)) ++g.bad_destroys; // kernels go first
    return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL m_log_string(ze_module_build_log_handle_t, size_t* n, char* out) {
    if (out) std::memcpy(out, g.log_text.c_str(), g.log_text.size() + 1);
    *n = g.log_text.size() + 1;
    return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL m_log_destroy(ze_module_build_log_handle_t h) {
    if (!g.logs.erase(reinterpret_cast<uintptr_t>(h))) ++g.bad_destroys;
    return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL m_kernel_create(ze_module_handle_t m, const ze_kernel_desc_t* d, ze_kernel_handle_t* out) {
    CHECK(g.modules.count(reinterpret_cast<uintptr_t>(m)) && d->pKernelName && *d->pKernelName);
    if (g.kernel_rc != ZE_RESULT_SUCCESS) return g.kernel_rc;
    if (g.null_kernel) return ZE_RESULT_SUCCESS;
    g.kernels[++g.next] = reinterpret_cast<uintptr_t>(m);
    *out = to_handle<ze_kernel_handle_t>(g.next);
    return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL m_kernel_destroy(ze_kernel_handle_t h) {
    ++g.kernel_destroys;
    if (!g.kernels.erase(reinterpret_cast<uintptr_t>(h))) ++g.bad_destroys;
    return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL m_group(ze_kernel_handle_t, uint32_t x, uint32_t y, uint32_t z) {
    ++g.set_group_calls;
    if (g.group_rc == ZE_RESULT_SUCCESS) g.local = {x, y, z};
    return g.group_rc;
}
ze_result_t ZE_APICALL m_arg(ze_kernel_handle_t, uint32_t i, size_t n, const void* v) {
    ++g.set_arg_calls;
    if (static_cast<int>(i) == g.fail_arg) return ZE_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_SIZE;
    if (g.args.size() <= i) { g.args.resize(i + 1); g.arg_null.resize(i + 1); }
    g.arg_null[i] = v == nullptr;
    g.args[i].first = n;
    g.args[i].second.clear();
    if (v) g.args[i].second.assign(static_cast<const unsigned char*>(v), static_cast<const unsigned char*>(v) + n);
    return ZE_RESULT_SUCCESS;
}
ze_result_t ZE_APICALL m_props(ze_kernel_handle_t, ze_kernel_properties_t* p) {
    CHECK(p->stype == ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES && p->pNext == nullptr);
    p->numKernelArgs = g.n_args; p->maxSubgroupSize = 32; p->localMemSize = 1024;
    p->privateMemSize = g.priv;  p->spillMemSize = g.spill; p->requiredGroupSizeX = 16;
    return g.props_rc;
}
ze_result_t ZE_APICALL m_launch(ze_command_list_handle_t, ze_kernel_handle_t, const ze_group_count_t* c,
                                ze_event_handle_t ev, uint32_t nw, ze_event_handle_t* w) {
    CHECK(!ev && !nw && !w);
    ++g.launches; g.groups = *c;
    return g.append_rc;
}
ze_result_t ZE_APICALL m_launch_args(ze_command_list_handle_t, ze_kernel_handle_t, const ze_group_count_t c,
                                     const b70::L0GroupSize l, void** a, const void* next, ze_event_handle_t ev,
                                     uint32_t nw, ze_event_handle_t* w) {
    CHECK(!next && !ev && !nw && !w);
    ++g.arg_launches; g.groups = c; g.local = l;
    // Signature used below: (float*, int, L0Local)
    float* p; int v; size_t slm;
    std::memcpy(&p, a[0], sizeof p); std::memcpy(&v, a[1], sizeof v); std::memcpy(&slm, a[2], sizeof slm);
    CHECK(*p == 2.5f && v == -7 && slm == 256);
    return g.append_rc;
}

b70::L0KernelApi mock_api() {
    b70::L0KernelApi a;
    a.module_create = m_module_create; a.module_destroy = m_module_destroy;
    a.build_log_string = m_log_string; a.build_log_destroy = m_log_destroy;
    a.kernel_create = m_kernel_create; a.kernel_destroy = m_kernel_destroy;
    a.set_group_size = m_group; a.set_arg = m_arg; a.kernel_props = m_props;
    a.append_launch = m_launch; a.append_launch_args = m_launch_args;
    a.finalize();
    return a;
}

const auto CTX = to_handle<ze_context_handle_t>(0x10);
const auto DEV = to_handle<ze_device_handle_t>(0x20);
const auto CL  = to_handle<ze_command_list_handle_t>(0x30);
const unsigned char ELF[8] = {0x7f, 'E', 'L', 'F', 2, 1, 1, 0};
const unsigned char SPV[8] = {0x03, 0x02, 0x23, 0x07, 0, 0, 0, 0};

b70::L0ZebinModule load_elf(const b70::L0KernelApi& a) { return b70::L0ZebinModule::load(a, CTX, DEV, ELF, sizeof ELF); }
void no_leaks() { CHECK(g.modules.empty() && g.kernels.empty() && g.logs.empty() && g.bad_destroys == 0); }

void test_api_flags() {
    b70::L0KernelApi empty;
    empty.finalize();
    CHECK(!empty.ok && !empty.has_launch_with_args);
    auto a = mock_api();
    CHECK(a.ok && a.has_launch_with_args);
    a.append_launch_args = nullptr; a.finalize();
    CHECK(a.ok && !a.has_launch_with_args);
    // Each required entry point on its own must turn the table off, and the optional flag with it.
    const auto off = [](auto member) { auto t = mock_api(); t.*member = nullptr; t.finalize(); return !t.ok && !t.has_launch_with_args; };
    using A = b70::L0KernelApi;
    CHECK(off(&A::module_create) && off(&A::module_destroy) && off(&A::build_log_string) && off(&A::build_log_destroy));
    CHECK(off(&A::kernel_create) && off(&A::kernel_destroy) && off(&A::set_group_size) && off(&A::set_arg));
    CHECK(off(&A::kernel_props) && off(&A::append_launch));
    // The real loader may be absent on this host: only consistency is required, and the call must not crash.
    const auto& real = A::get();
    CHECK(&real == &A::get() && (real.ok || !real.has_launch_with_args));
}

void test_module() {
    g = {};
    using M = b70::L0ZebinModule;
    const auto a = mock_api();
    CHECK(!M{} && M{}.handle() == nullptr);
    CHECK(M::load({}, CTX, DEV, ELF, 8).result() == ZE_RESULT_ERROR_UNINITIALIZED);
    CHECK(M::load(a, nullptr, DEV, ELF, 8).result() == ZE_RESULT_ERROR_INVALID_NULL_HANDLE);
    CHECK(M::load(a, CTX, nullptr, ELF, 8).result() == ZE_RESULT_ERROR_INVALID_NULL_HANDLE);
    CHECK(M::load(a, CTX, DEV, nullptr, 8).result() == ZE_RESULT_ERROR_INVALID_SIZE);
    CHECK(M::load(a, CTX, DEV, ELF, 3).result() == ZE_RESULT_ERROR_INVALID_SIZE);
    CHECK(M::load(a, CTX, DEV, SPV, 8).result() == ZE_RESULT_ERROR_INVALID_NATIVE_BINARY); // SPIR-V passed as native
    CHECK(M::load(a, CTX, DEV, "junkjunk", 8).result() == ZE_RESULT_ERROR_INVALID_NATIVE_BINARY);
    CHECK(g.next == 0x1000); // the driver was never reached
    { auto m = M::load(a, CTX, DEV, SPV, 8, ZE_MODULE_FORMAT_IL_SPIRV); CHECK(m && g.format == ZE_MODULE_FORMAT_IL_SPIRV); }
    CHECK(g.module_destroys == 1); no_leaks();

    g = {}; g.module_rc = ZE_RESULT_ERROR_MODULE_BUILD_FAILURE; g.log_text = "error: undefined kernel";
    { auto m = load_elf(a); CHECK(!m && m.result() == g.module_rc && m.build_log() == g.log_text); }
    CHECK(g.module_destroys == 0); no_leaks();
    g = {}; g.null_module = true;
    { auto m = load_elf(a); CHECK(!m && m.result() == ZE_RESULT_ERROR_UNKNOWN); }
    CHECK(g.module_destroys == 0); no_leaks();

    g = {};
    {
        auto m = load_elf(a);
        const auto h = m.handle();
        M n = std::move(m);
        CHECK(!m && m.result() == ZE_RESULT_ERROR_UNINITIALIZED && n.handle() == h);
        auto other = load_elf(a);
        other = std::move(n); // destroys other's first module
        CHECK(g.module_destroys == 1 && other.handle() == h);
        auto& self = other; other = std::move(self);
        CHECK(other.handle() == h);
    }
    CHECK(g.module_destroys == 2); no_leaks();

    const char* tmp = std::getenv("TMPDIR");
    const std::string path = std::string(tmp ? tmp : "/tmp") + "/w25t_l0_mock_" + std::to_string(reinterpret_cast<uintptr_t>(&a)) + ".bin";
    { std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(SPV), sizeof SPV); }
    { auto m = M::load_file(a, CTX, DEV, path); CHECK(m && g.format == ZE_MODULE_FORMAT_IL_SPIRV); }
    std::remove(path.c_str());
    CHECK(!M::load_file(a, CTX, DEV, path));
    no_leaks();
}

void test_kernel_lifetime() {
    using K = b70::L0Kernel;
    const auto a = mock_api();
    g = {};
    CHECK(!K::create(b70::L0ZebinModule{}, "k") && !K{}.clone() && !K{}.verify_zero_spill(~0u));
    {
        K k;
        { auto m = load_elf(a); k = K::create(m, "k"); }
        CHECK(k && g.module_destroys == 0); // the kernel keeps its module alive
        const auto h = k.handle();
        K k2 = std::move(k);
        CHECK(!k && k.properties().numKernelArgs == 0 && k2.handle() == h && k2.name() == "k");
        CHECK(k2.set_group_size(16) == ZE_RESULT_SUCCESS);
        K c = k2.clone();
        CHECK(c && c.handle() != h && g.kernels.size() == 2 && g.set_group_calls == 2);
        c = std::move(k2);
        CHECK(g.kernel_destroys == 1 && c.handle() == h);
        g.group_rc = ZE_RESULT_ERROR_UNKNOWN;
        CHECK(!c.clone()); // a clone that cannot carry the group size is refused, and freed
        CHECK(g.kernels.size() == 1);
    }
    CHECK(g.kernel_destroys == 3 && g.module_destroys == 1); no_leaks();

    for (int mode = 0; mode < 3; ++mode) {
        g = {};
        if (mode == 0) g.kernel_rc = ZE_RESULT_ERROR_INVALID_KERNEL_NAME;
        if (mode == 1) g.null_kernel = true;
        if (mode == 2) g.props_rc = ZE_RESULT_ERROR_UNKNOWN; // properties unknown: refuse, and free the handle
        { auto m = load_elf(a); auto k = K::create(m, "k"); CHECK(!k && k.result() != ZE_RESULT_SUCCESS && !k.verify_zero_spill()); }
        CHECK(g.kernel_destroys == (mode == 2)); no_leaks();
    }
}

void test_properties() {
    const auto a = mock_api();
    g = {}; g.priv = 64;
    auto m = load_elf(a);
    auto k = b70::L0Kernel::create(m, "k");
    const auto& p = k.properties();
    CHECK(p.numKernelArgs == 3 && p.maxSubgroupSize == 32 && p.localMemSize == 1024 && p.privateMemSize == 64);
    CHECK(p.spillMemSize == 0 && p.requiredGroupSizeX == 16);
    CHECK(!k.verify_zero_spill() && !k.verify_zero_spill(63) && k.verify_zero_spill(64));
    g.priv = 0;
    CHECK(b70::L0Kernel::create(m, "k").verify_zero_spill());
    g.spill = 32;
    CHECK(!b70::L0Kernel::create(m, "k").verify_zero_spill(~0u)); // spill is never allowed
}

void test_pack() {
    float f = 1.5f; float* p = &f; const int i = 7; const b70::L0Local s{512};
    struct Pod { int a; short b; } pod{1, 2};
    const auto k = b70::l0_detail::pack_args(p, i, s, pod);
    CHECK(k.size[0] == sizeof(void*) && k.size[1] == 4 && k.size[2] == 512 && k.size[3] == sizeof(Pod));
    CHECK(k.value[0] == &p && k.value[1] == &i && k.value[2] == nullptr && k.value[3] == &pod);
    CHECK(k.direct[0] == &p && k.direct[1] == &i && k.direct[2] == &s.bytes && k.direct[3] == &pod);
    CHECK(b70::l0_detail::pack_args().size.empty());
    static_assert(!b70::l0_detail::is_arg_v<std::string> && !b70::l0_detail::is_arg_v<std::nullptr_t>);
    static_assert(b70::l0_detail::is_arg_v<const float*> && b70::l0_detail::is_arg_v<uint8_t>);
}

void test_launch() {
    const auto a = mock_api();
    g = {};
    auto m = load_elf(a);
    auto k = b70::L0Kernel::create(m, "k");
    float x = 2.5f; float* p = &x;
    const b70::L0Local slm{256};
    CHECK(b70::L0Kernel{}.launch(CL, 1, 1, 1) == ZE_RESULT_ERROR_UNINITIALIZED);
    CHECK(k.launch(CL, 1, 1, 1, p, -7, slm) == ZE_RESULT_ERROR_INVALID_GROUP_SIZE_DIMENSION); // no group size yet
    CHECK(k.set_group_size(0) == ZE_RESULT_ERROR_INVALID_GROUP_SIZE_DIMENSION);
    CHECK(k.set_group_size(16) == ZE_RESULT_SUCCESS && k.set_group_size(16) == ZE_RESULT_SUCCESS && g.set_group_calls == 1);
    CHECK(k.launch(CL, 1, 1, 1, p, -7) == ZE_RESULT_ERROR_INVALID_ARGUMENT);
    CHECK(k.launch(CL, 0, 1, 1, p, -7, slm) == ZE_RESULT_ERROR_INVALID_GROUP_SIZE_DIMENSION);
    CHECK(k.launch(nullptr, 1, 1, 1, p, -7, slm) == ZE_RESULT_ERROR_INVALID_NULL_HANDLE);
    CHECK(k.launch_with_args(nullptr, 1, 1, 1, p, -7, slm) == ZE_RESULT_ERROR_INVALID_NULL_HANDLE);
    CHECK(g.launches == 0 && g.arg_launches == 0 && g.set_arg_calls == 0); // refused before touching the driver

    CHECK(k.launch(CL, 4, 2, 3, p, -7, slm) == ZE_RESULT_SUCCESS);
    CHECK(g.launches == 1 && g.set_arg_calls == 3 && g.groups.groupCountX == 4 && g.groups.groupCountY == 2 && g.groups.groupCountZ == 3);
    float* got; int v;
    CHECK(g.args[0].first == sizeof got && g.args[1].first == sizeof v && g.args[2].first == 256 && g.arg_null[2]);
    std::memcpy(&got, g.args[0].second.data(), sizeof got); std::memcpy(&v, g.args[1].second.data(), sizeof v);
    CHECK(got == p && v == -7);

    CHECK(k.launch_with_args(CL, 5, 1, 1, p, -7, slm) == ZE_RESULT_SUCCESS);
    CHECK(g.arg_launches == 1 && g.set_arg_calls == 3 && g.groups.groupCountX == 5 && g.local.groupSizeX == 16 && g.local.groupSizeZ == 1);

    g.fail_arg = 1; // a rejected argument must not be followed by a launch
    CHECK(k.launch(CL, 1, 1, 1, p, -7, slm) == ZE_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_SIZE && g.launches == 1);
    g.fail_arg = -1; g.append_rc = ZE_RESULT_ERROR_DEVICE_LOST;
    CHECK(k.launch(CL, 1, 1, 1, p, -7, slm) == ZE_RESULT_ERROR_DEVICE_LOST);
    CHECK(k.launch_with_args(CL, 1, 1, 1, p, -7, slm) == ZE_RESULT_ERROR_DEVICE_LOST);
    g.append_rc = ZE_RESULT_SUCCESS; g.group_rc = ZE_RESULT_ERROR_INVALID_GROUP_SIZE_DIMENSION;
    CHECK(k.set_group_size(4096) != ZE_RESULT_SUCCESS); // group size now unknown: launches stay refused
    const int before = g.launches;
    CHECK(k.launch(CL, 1, 1, 1, p, -7, slm) == ZE_RESULT_ERROR_INVALID_GROUP_SIZE_DIMENSION && g.launches == before);

    auto old = mock_api(); old.append_launch_args = nullptr; old.finalize();
    g.group_rc = ZE_RESULT_SUCCESS;
    {
        auto m2 = load_elf(old); auto k2 = b70::L0Kernel::create(m2, "k");
        CHECK(k2.set_group_size(16) == ZE_RESULT_SUCCESS);
        CHECK(k2.launch_with_args(CL, 1, 1, 1, p, -7, slm) == ZE_RESULT_ERROR_UNSUPPORTED_FEATURE);
        CHECK(k2.launch(CL, 1, 1, 1, p, -7, slm) == ZE_RESULT_SUCCESS); // the two-step path still works
    }
}

} // namespace

static_assert(!std::is_copy_constructible_v<b70::L0ZebinModule> && std::is_nothrow_move_constructible_v<b70::L0ZebinModule>);
static_assert(!std::is_copy_constructible_v<b70::L0Kernel> && std::is_nothrow_move_assignable_v<b70::L0Kernel>);

int main() {
    test_api_flags();
    test_module();
    test_kernel_lifetime();
    test_properties();
    test_pack();
    test_launch();
    no_leaks();
    std::puts("W25T_L0_KERNEL_DISPATCH_CPU_PASS=1");
}
