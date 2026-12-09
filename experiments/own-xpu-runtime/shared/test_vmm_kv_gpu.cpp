// Wave-9H Track A. Build with icpx -fsycl -fsycl-targets=spir64 -O2 -std=c++20
// -Wall -Wextra -Werror -Wno-overriding-option -fp-model=precise -ffp-contract=off.
// On the six-card B70 host use ZES_ENABLE_SYSMAN=1 ZE_ENABLE_PCI_ID_DEVICE_ORDER=1
// ONEAPI_DEVICE_SELECTOR='level_zero:*' SYCL_CACHE_PERSISTENT=0 ZE_AFFINITY_MASK=5.
// Optional rollback gate: add -DB70_VMM_TEST_FAILURES -Wl,--wrap=dlsym when compiling.
#include "xe2_vmm_kv.hpp"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef B70_VMM_TEST_FAILURES
// Interpose only the executable's L0 symbol lookup. Every operation except
// the single selected failure still calls the installed GPU driver.
namespace injection {
enum class Op { create, map, access };
static Op op{};
static int countdown{};
static bool fired{};

bool fail(Op current) {
    if (op != current || countdown == 0 || --countdown != 0) return false;
    fired = true;
    return true;
}

static decltype(&zePhysicalMemCreate) real_create;
static decltype(&zeVirtualMemMap) real_map;
static decltype(&zeVirtualMemSetAccessAttribute) real_access;

ze_result_t create(ze_context_handle_t ctx, ze_device_handle_t dev, ze_physical_mem_desc_t* desc,
                   ze_physical_mem_handle_t* handle) {
    if (fail(Op::create)) return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
    return real_create(ctx, dev, desc, handle);
}

ze_result_t map(ze_context_handle_t ctx, const void* va, size_t bytes, ze_physical_mem_handle_t handle,
                size_t offset, ze_memory_access_attribute_t access) {
    const auto rc = real_map(ctx, va, bytes, handle, offset, access);
    // Simulate a late make-resident failure: the underlying VA really is mapped.
    if (rc == ZE_RESULT_SUCCESS && fail(Op::map)) return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
    return rc;
}

ze_result_t access(ze_context_handle_t ctx, const void* va, size_t bytes, ze_memory_access_attribute_t attr) {
    if (fail(Op::access)) return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
    return real_access(ctx, va, bytes, attr);
}
} // namespace injection

extern "C" void* __real_dlsym(void*, const char*);
extern "C" void* __wrap_dlsym(void* lib, const char* symbol) {
    void* ptr = __real_dlsym(lib, symbol);
    if (!ptr) return nullptr;
    const std::string_view name(symbol);
    if (name == "zePhysicalMemCreate") {
        injection::real_create = reinterpret_cast<decltype(injection::real_create)>(ptr);
        return reinterpret_cast<void*>(&injection::create);
    }
    if (name == "zeVirtualMemMap") {
        injection::real_map = reinterpret_cast<decltype(injection::real_map)>(ptr);
        return reinterpret_cast<void*>(&injection::map);
    }
    if (name == "zeVirtualMemSetAccessAttribute") {
        injection::real_access = reinterpret_cast<decltype(injection::real_access)>(ptr);
        return reinterpret_cast<void*>(&injection::access);
    }
    return ptr;
}
#endif

namespace {

constexpr size_t MiB = 1024 * 1024;
constexpr size_t slot_data = 6 * MiB;
constexpr size_t words = slot_data / sizeof(uint32_t);

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

bool env_is(const char* key, std::string_view value) {
    const char* current = std::getenv(key);
    return current && value == current;
}

uint32_t pattern(size_t i, uint32_t salt) {
    return (static_cast<uint32_t>(i) * 0x9e3779b9u) ^ salt;
}

// A separate dispatch reads every word back after writing. The one-word rotation
// makes subgroups at page boundaries read across the two physical mappings.
struct SlotAccess {
    uint32_t* slot;
    uint32_t* readback;
    uint32_t salt;
    bool write;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> item) const {
        const size_t i = item.get_global_linear_id();
        if (write) slot[i] ^= pattern(i, salt);
        else readback[i] = slot[i + 1 == words ? 0 : i + 1];
    }
};

class WordCheck {
    sycl::queue& q_;
    struct DeviceFree {
        sycl::queue& q;
        void operator()(uint32_t* p) const { sycl::free(p, q); }
    };
    std::unique_ptr<uint32_t, DeviceFree> scratch_;
    std::vector<uint32_t> host_;

public:
    explicit WordCheck(sycl::queue& q)
        : q_(q), scratch_(sycl::malloc_device<uint32_t>(words, q), DeviceFree{q}), host_(words) {
        if (!scratch_) throw std::bad_alloc();
    }

    void write(b70::VmmKvPool& pool, int slot, uint32_t salt) {
        auto* p = static_cast<uint32_t*>(pool.slot_ptr(slot));
        q_.parallel_for(sycl::nd_range<1>{words, 128}, SlotAccess{p, nullptr, salt, true});
        q_.wait_and_throw();
    }

    void verify(b70::VmmKvPool& pool, int slot, uint32_t salt, bool expect_zero = false) {
        auto* p = static_cast<uint32_t*>(pool.slot_ptr(slot));
        q_.parallel_for(sycl::nd_range<1>{words, 128}, SlotAccess{p, scratch_.get(), 0, false});
        q_.memcpy(host_.data(), scratch_.get(), slot_data);
        q_.wait_and_throw();
        size_t mismatches = 0;
        for (size_t i = 0; i < words; ++i) {
            const size_t src = (i + 1) % words;
            const uint32_t expected = expect_zero ? 0 : pattern(src, salt);
            mismatches += host_[i] != expected;
        }
        std::cout << "slot=" << slot << " check=" << (expect_zero ? "zero" : "pattern")
                  << " words=" << words << " mismatches=" << mismatches << '\n';
        check(mismatches == 0, "flat-pointer word comparison failed");
    }
};

#ifdef B70_VMM_TEST_FAILURES
void exercise_failure(sycl::queue& q, WordCheck& data, injection::Op op, int nth, const char* name) {
    b70::VmmKvPool pool(q, 2, 16 * MiB, 16 * MiB);
    pool.ensure_committed(0, slot_data);
    constexpr uint32_t salt = 0x251018u;
    data.write(pool, 0, salt);
    pool.ensure_committed(1, 4 * MiB);
    pool.release_slot(1);
    const auto allocated = pool.total_physical_allocated_bytes();
    // Extending 6 to 16 MiB requires two cached pages and three new pages.
    injection::op = op;
    injection::countdown = nth;
    injection::fired = false;
    bool rejected = false;
    try {
        pool.ensure_committed(0, 16 * MiB);
    } catch (const std::exception&) {
        rejected = true;
    }
    check(injection::fired && rejected, "injected failure did not reach the caller");
    check(pool.committed_bytes(0) == slot_data && pool.total_committed_bytes() == slot_data &&
              pool.free_pool_bytes() == 4 * MiB && pool.total_physical_allocated_bytes() == allocated,
          "partial allocation rollback changed the prefix, free pool or allocation count");
    data.verify(pool, 0, salt);
    pool.ensure_committed(0, 16 * MiB);
    check(pool.committed_bytes(0) == 16 * MiB && pool.free_pool_bytes() == 0,
          "retry did not reuse the rolled-back VA range");
    data.verify(pool, 0, salt);
    std::cout << "injected=" << name << " call=" << nth << " rollback=PASS retry=PASS\n";
}
#endif

void exercise(sycl::queue& q) {
    static_assert(!std::is_copy_constructible_v<b70::VmmKvPool>);
    static_assert(!std::is_copy_assignable_v<b70::VmmKvPool>);
    WordCheck data(q);
    auto free_bytes = [&] { return q.get_device().get_info<sycl::ext::intel::info::device::free_memory>(); };
    const auto before_reserve = free_bytes();
    b70::VmmKvPool original(q, 8, 512 * MiB, 16 * MiB);
    const auto after_reserve = free_bytes();
    std::cout << "reservation_free_before=" << before_reserve << " reservation_free_after=" << after_reserve << '\n';
    check(before_reserve == after_reserve, "free VRAM changed during the VA-only reservation");
    b70::VmmKvPool pool(std::move(original));
    const size_t page = pool.page_size();
    std::cout << "vmm_supported=true queried_page_bytes=" << pool.queried_page_size()
              << " pool_page_bytes=" << page << '\n';
    check(page == 2 * MiB && pool.queried_page_size() > 0 &&
              page % pool.queried_page_size() == 0, "unexpected B70 page geometry");
    check(pool.slot_va_size() == 512 * MiB && pool.total_committed_bytes() == 0 &&
              pool.total_physical_allocated_bytes() == 0 && pool.physical_create_count() == 0,
          "virtual reservation consumed physical pages");
    std::cout << "slots=8 reserved_bytes=" << 8 * pool.slot_va_size() << " physical_bytes=0\n";

    for (size_t bytes = page; bytes <= slot_data; bytes += page) {
        pool.ensure_committed(0, bytes);
        pool.ensure_committed(3, bytes);
    }
    check(pool.committed_bytes(0) == slot_data && pool.committed_bytes(3) == slot_data &&
              pool.total_committed_bytes() == 2 * slot_data && pool.free_pool_bytes() == 0 &&
              pool.total_physical_allocated_bytes() == 2 * slot_data && pool.physical_create_count() == 6,
          "interleaved commitment accounting failed");
    constexpr uint32_t salt0 = 0xa1b2c3d4u, salt3 = 0x76543210u, salt7 = 0xdeadbeefu;
    data.write(pool, 0, salt0);
    data.write(pool, 3, salt3);
    data.verify(pool, 0, salt0);
    data.verify(pool, 3, salt3);

    pool.release_slot(0);
    check(pool.free_pool_bytes() == slot_data && pool.total_physical_allocated_bytes() == 2 * slot_data &&
              pool.committed_bytes(0) == 0, "released pages did not enter the free pool");
    const size_t creates_before = pool.physical_create_count();
    pool.ensure_committed(7, slot_data);
    check(pool.physical_create_count() == creates_before && pool.free_pool_bytes() == 0 &&
              pool.total_physical_allocated_bytes() == 2 * slot_data, "cross-slot reuse allocated pages");
    std::cout << "reused_bytes=" << slot_data << " additional_creates=0 physical_bytes="
              << pool.total_physical_allocated_bytes() << '\n';
    data.verify(pool, 7, 0, true);
    data.write(pool, 7, salt7);
    data.verify(pool, 7, salt7);
    data.verify(pool, 3, salt3);

    bool rejected = false;
    try {
        pool.ensure_committed(2, 12 * MiB);
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected && pool.committed_bytes(2) == 0 && pool.total_committed_bytes() == 2 * slot_data &&
              pool.free_pool_bytes() == 0 && pool.total_physical_allocated_bytes() == 2 * slot_data,
          "over-cap growth did not preserve the original pool state");
    std::cout << "cap_rejected=true slot2_committed_bytes=0 physical_bytes="
              << pool.total_physical_allocated_bytes() << '\n';
    pool.release_slot(7, 1);
    pool.shrink_free_pool(1);
    check(pool.committed_bytes(7) == page && pool.free_pool_bytes() == page &&
              pool.total_physical_allocated_bytes() == 5 * page, "partial release or cache trim failed");
    std::cout << "partial_keep_bytes=" << pool.committed_bytes(7) << " trimmed_free_bytes="
              << pool.free_pool_bytes() << '\n';
    // Keep the queue, scratch allocation and JIT code alive on both sides of
    // destruction. Allow the kernel driver time to retire the final mappings.
    const auto before = free_bytes();
    const size_t expected = pool.total_physical_allocated_bytes();
    { b70::VmmKvPool retiring(std::move(pool)); }
    auto after = free_bytes();
    for (int i = 0; i < 100 && (after < before || after - before < expected); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        after = free_bytes();
    }
    std::cout << "teardown_free_before=" << before << " teardown_free_after=" << after
              << " expected_recovery_bytes=" << expected << '\n';
    check(after >= before && after - before >= expected, "pool destructor did not return all physical VRAM");
#ifdef B70_VMM_TEST_FAILURES
    exercise_failure(q, data, injection::Op::create, 3, "physical_create");
    exercise_failure(q, data, injection::Op::map, 4, "after_successful_map");
    exercise_failure(q, data, injection::Op::access, 4, "set_access");
#endif
}

} // namespace

int main() try {
    std::cout << std::unitbuf;
    check(env_is("ZE_AFFINITY_MASK", "5") && env_is("SYCL_CACHE_PERSISTENT", "0"),
          "requires ZE_AFFINITY_MASK=5 and SYCL_CACHE_PERSISTENT=0");
    sycl::device dev([](const sycl::device& d) {
        return d.is_gpu() && d.get_backend() == sycl::backend::ext_oneapi_level_zero ? 1 : -1;
    });
    const std::string name = dev.get_info<sycl::info::device::name>();
    check(name.find("B70") != std::string::npos, "selected device is not a B70");
    const auto pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    check(pci == "0000:e3:00.0", "unexpected Card 5 PCI address");
    auto errors = [](const sycl::exception_list& es) {
        for (const auto& e : es) std::rethrow_exception(e);
    };
    sycl::queue q(sycl::context(dev), dev, errors, sycl::property::queue::in_order{});
    check(q.is_in_order(), "expected an in-order queue");
    std::cout << "card=5 pci=" << pci << " device=" << name << " driver=" << dev.get_info<sycl::info::device::driver_version>()
              << " grf=128 subgroup=16\n";
    check(b70::vmm_supported(q), "VMM probe returned false");
    exercise(q);
    b70::VmmKvPool guarded(q, 1, 2 * MiB, 2 * MiB, std::numeric_limits<size_t>::max());
    bool rejected = false;
    try {
        guarded.ensure_committed(0, 1);
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected && guarded.total_committed_bytes() == 0 && guarded.physical_create_count() == 0,
          "impossible VRAM reserve admitted an allocation");
    std::cout << "vram_reserve_guard=PASS physical_creates=0\nPASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
}
