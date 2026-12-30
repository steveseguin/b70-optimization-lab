// SPDX-License-Identifier: Apache-2.0
// Vulkan backend conformance runner for IKC profile `vulkan` on Intel Arc Pro B70.
// Selects physical device strictly by PCI BDF (default 0000:43:00.0), never llvmpipe/CPU.
// Build: gcc -O2 -Wall -Wextra -o vk_ikc_runner vk_ikc_runner.c -lvulkan
// (Pure Vulkan C runner, no external compiler or libm dependency.)

#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define TARGET_BDF_DEFAULT "0000:43:00.0"
#define GOLDEN_RAW_64X256 "4fe8811248aac18323492d3a9703eb42031d96115f3d7436a680b1d0311292bd"
#define GOLDEN_PLANAR_64X256 "d78b35ed74eacdce3869d060b87e19da237612fbc260dc56f5995a7e1498f414"
#define ARRAY_LEN(a) (sizeof(a) / sizeof((a)[0]))

// ---------------------------------------------------------------------------
// SHA-256 (self-contained, verified against FIPS vector on startup)
// ---------------------------------------------------------------------------
typedef struct {
    uint32_t state[8];
    uint64_t bit_len;
    uint8_t data[64];
    uint32_t data_len;
} Sha256Ctx;

static const uint32_t K256[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

static uint32_t rotr32(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }

static void sha256_transform(Sha256Ctx* c, const uint8_t* block) {
    uint32_t m[64];
    for (int i = 0; i < 16; i++) {
        m[i] = ((uint32_t)block[i * 4] << 24) | ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) | (uint32_t)block[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(m[i - 15], 7) ^ rotr32(m[i - 15], 18) ^ (m[i - 15] >> 3);
        uint32_t s1 = rotr32(m[i - 2], 17) ^ rotr32(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }
    uint32_t a = c->state[0], b = c->state[1], cc = c->state[2], d = c->state[3];
    uint32_t e = c->state[4], f = c->state[5], g = c->state[6], h = c->state[7];
    for (int i = 0; i < 64; i++) {
        uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + s1 + ch + K256[i] + m[i];
        uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & cc) ^ (b & cc);
        uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1; d = cc; cc = b; b = a; a = t1 + t2;
    }
    c->state[0] += a; c->state[1] += b; c->state[2] += cc; c->state[3] += d;
    c->state[4] += e; c->state[5] += f; c->state[6] += g; c->state[7] += h;
}

static void sha256_init(Sha256Ctx* c) {
    static const uint32_t init[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    memcpy(c->state, init, sizeof(init));
    c->bit_len = 0;
    c->data_len = 0;
}

static void sha256_update(Sha256Ctx* c, const uint8_t* data, size_t len) {
    for (size_t i = 0; i < len; i++) {
        c->data[c->data_len++] = data[i];
        if (c->data_len == 64) {
            sha256_transform(c, c->data);
            c->bit_len += 512;
            c->data_len = 0;
        }
    }
}

static void sha256_final(Sha256Ctx* c, uint8_t hash[32]) {
    uint32_t i = c->data_len;
    c->data[i++] = 0x80;
    if (i > 56) {
        while (i < 64) c->data[i++] = 0x00;
        sha256_transform(c, c->data);
        i = 0;
    }
    while (i < 56) c->data[i++] = 0x00;
    uint64_t total_bits = c->bit_len + (uint64_t)c->data_len * 8u;
    for (int b = 7; b >= 0; b--) c->data[56 + (7 - b)] = (uint8_t)(total_bits >> (b * 8));
    sha256_transform(c, c->data);
    for (int j = 0; j < 8; j++) {
        hash[j * 4] = (uint8_t)(c->state[j] >> 24);
        hash[j * 4 + 1] = (uint8_t)(c->state[j] >> 16);
        hash[j * 4 + 2] = (uint8_t)(c->state[j] >> 8);
        hash[j * 4 + 3] = (uint8_t)(c->state[j]);
    }
}

static void sha256_hex(const void* data, size_t len, char out[65]) {
    Sha256Ctx ctx;
    uint8_t digest[32];
    static const char hex[] = "0123456789abcdef";
    sha256_init(&ctx);
    sha256_update(&ctx, (const uint8_t*)data, len);
    sha256_final(&ctx, digest);
    for (int i = 0; i < 32; i++) {
        out[i * 2] = hex[digest[i] >> 4];
        out[i * 2 + 1] = hex[digest[i] & 0xF];
    }
    out[64] = '\0';
}

// ---------------------------------------------------------------------------
// Numeric helpers (no libm calls)
// ---------------------------------------------------------------------------
static double dsqrt(double x) {
    if (!(x > 0.0)) return 0.0;
    union { double d; uint64_t u; } u;
    u.d = x;
    u.u = (u.u >> 1) + (1023ULL << 51);
    double r = u.d;
    for (int i = 0; i < 6; ++i) r = 0.5 * (r + x / r);
    return r;
}

static double f16_bits_to_f64(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x3FFu;
    uint32_t f32;
    if (exp == 0) {
        if (mant == 0) {
            f32 = sign;
        } else {
            // subnormal half: normalize into float32
            int e = -14;
            uint32_t m = mant;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            f32 = sign | ((uint32_t)(e + 127) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        f32 = sign | 0x7F800000u | (mant << 13);
    } else {
        f32 = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float fv;
    memcpy(&fv, &f32, sizeof(fv));
    return (double)fv;
}

static double fabs_d(double x) { return x < 0.0 ? -x : x; }

// splitmix64 deterministic stream
typedef struct { uint64_t state; } Rng;
static uint64_t rng_next(Rng* r) {
    uint64_t z = (r->state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static float rng_float(Rng* r, float lo, float hi) {
    double u = (double)(rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
    return lo + (hi - lo) * (float)u;
}

static int q8_shape_valid(int N, int K) { return N > 0 && K > 0 && (K % 64) == 0; }

static void fill_reference_q8_0(uint8_t* dst, int N, int K, uint32_t seed) {
    size_t total = (size_t)N * (size_t)(K / 32) * 34u;
    uint64_t state = seed;
    for (size_t i = 0; i < total; ++i) {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        dst[i] = (uint8_t)(z ^ (z >> 31));
    }
}

// Host reference pack: [N][K/32] 34-byte blocks -> qs plane [N][K] then scale plane [N][K/32] (2B each).
static void pack_host(const uint8_t* src, uint8_t* dst, int N, int K) {
    size_t nb = (size_t)(K / 32);
    for (int r = 0; r < N; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            size_t blk = (size_t)r * nb + b;
            size_t s = blk * 34u;
            memcpy(dst + (size_t)r * (size_t)K + b * 32u, src + s + 2, 32);
            memcpy(dst + (size_t)N * (size_t)K + blk * 2u, src + s, 2);
        }
    }
}

// ---------------------------------------------------------------------------
// Vulkan helpers
// ---------------------------------------------------------------------------
typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    VkDeviceSize size;
} GpuBuf;

typedef struct {
    char label[64];
    char name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
    char description[256];
    uint32_t stages;
    uint32_t stat_count;
    VkPipelineExecutableStatisticKHR* stats;  // values copied (name points to driver strings)
} ExecStats;

typedef struct {
    const char* pipeline_name;
    uint32_t exec_count;
    ExecStats* execs;
} PipelineStats;

static void die(const char* msg) {
    fprintf(stderr, "FATAL: %s\n", msg);
    exit(2);
}

static void check_vk(VkResult r, const char* what) {
    if (r != VK_SUCCESS) {
        fprintf(stderr, "FATAL: %s failed with VkResult=%d\n", what, (int)r);
        exit(2);
    }
}

static void json_str(FILE* f, const char* s) {
    fputc('"', f);
    for (const unsigned char* p = (const unsigned char*)s; *p; ++p) {
        unsigned char c = *p;
        if (c == '"' || c == '\\') { fputc('\\', f); fputc(c, f); }
        else if (c < 0x20) fprintf(f, "\\u%04x", (unsigned)c);
        else fputc(c, f);
    }
    fputc('"', f);
}

static const char* format_name_str(VkPipelineExecutableStatisticFormatKHR fmt) {
    switch (fmt) {
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR: return "BOOL32";
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR: return "INT64";
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR: return "UINT64";
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR: return "FLOAT64";
        default: return "UNKNOWN";
    }
}

static void print_stat_value(FILE* f, const VkPipelineExecutableStatisticKHR* st) {
    switch (st->format) {
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
            fprintf(f, "%s", st->value.b32 ? "true" : "false");
            break;
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
            fprintf(f, "%" PRId64, st->value.i64);
            break;
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR:
            fprintf(f, "%.17g", st->value.f64);
            break;
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
        default:
            fprintf(f, "%" PRIu64, st->value.u64);
            break;
    }
}

static VkDescriptorSet make_dset(VkDevice dev, VkDescriptorPool dpool, VkDescriptorSetLayout dsl,
                                 VkBuffer b0, VkBuffer b1, VkBuffer b2, VkBuffer b3) {
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpool,
        .descriptorSetCount = 1, .pSetLayouts = &dsl,
    };
    check_vk(vkAllocateDescriptorSets(dev, &dsai, &ds), "vkAllocateDescriptorSets");
    VkDescriptorBufferInfo dsb[4] = {
        {.buffer = b0, .offset = 0, .range = VK_WHOLE_SIZE},
        {.buffer = b1, .offset = 0, .range = VK_WHOLE_SIZE},
        {.buffer = b2, .offset = 0, .range = VK_WHOLE_SIZE},
        {.buffer = b3, .offset = 0, .range = VK_WHOLE_SIZE},
    };
    VkWriteDescriptorSet writes[4];
    for (int i = 0; i < 4; ++i) {
        writes[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = (uint32_t)i,
            .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dsb[i],
        };
    }
    vkUpdateDescriptorSets(dev, 4, writes, 0, NULL);
    return ds;
}

int main(int argc, char** argv) {
    const char* spv_dir = "/tmp/ikc1d_kimi_vk/spv";
    const char* target_bdf = TARGET_BDF_DEFAULT;
    const char* json_path = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--spv-dir") == 0 && i + 1 < argc) spv_dir = argv[++i];
        else if (strcmp(argv[i], "--bdf") == 0 && i + 1 < argc) target_bdf = argv[++i];
        else if (strcmp(argv[i], "--json") == 0 && i + 1 < argc) json_path = argv[++i];
        else {
            fprintf(stderr, "Usage: %s [--spv-dir DIR] [--bdf XXXX:XX:XX.X] [--json OUT.json]\n", argv[0]);
            return 2;
        }
    }

    FILE* log = json_path ? stdout : stderr;
    FILE* jout = NULL;

    char h_test[65];
    sha256_hex("abc", 3, h_test);
    if (strcmp(h_test, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") != 0)
        die("SHA-256 self-test failed");

    // --- Instance (apiVersion >= 1.1 and get_physical_device_properties2 required for PCI properties) ---
    const char* inst_exts[] = { "VK_KHR_get_physical_device_properties2" };
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "ikc-vulkan-runner",
        .applicationVersion = 1,
        .apiVersion = VK_API_VERSION_1_2,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
        .enabledExtensionCount = (uint32_t)ARRAY_LEN(inst_exts),
        .ppEnabledExtensionNames = inst_exts,
    };
    VkInstance inst = VK_NULL_HANDLE;
    check_vk(vkCreateInstance(&ici, NULL, &inst), "vkCreateInstance");

    uint32_t dev_count = 0;
    check_vk(vkEnumeratePhysicalDevices(inst, &dev_count, NULL), "vkEnumeratePhysicalDevices(count)");
    if (dev_count == 0 || dev_count > 32) die("unexpected physical device count");
    VkPhysicalDevice pds[32];
    check_vk(vkEnumeratePhysicalDevices(inst, &dev_count, pds), "vkEnumeratePhysicalDevices");

    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties2 props2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
    VkPhysicalDevicePCIBusInfoPropertiesEXT pci = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT };
    VkPhysicalDeviceDriverProperties drv = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES };
    char matched_bdf[32] = {0};

    for (uint32_t i = 0; i < dev_count; i++) {
        VkPhysicalDevicePCIBusInfoPropertiesEXT p_i = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT };
        VkPhysicalDeviceProperties2 pr_i = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &p_i };
        vkGetPhysicalDeviceProperties2(pds[i], &pr_i);
        char bdf[32];
        snprintf(bdf, sizeof(bdf), "%04x:%02x:%02x.%x", p_i.pciDomain, p_i.pciBus, p_i.pciDevice, p_i.pciFunction);
        fprintf(log, "candidate dev[%u]: name='%s' type=%d vendor=0x%x device=0x%x bdf=%s\n",
                i, pr_i.properties.deviceName, (int)pr_i.properties.deviceType,
                pr_i.properties.vendorID, pr_i.properties.deviceID, bdf);
        if (strcmp(bdf, target_bdf) != 0) continue;
        if (pr_i.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
        if (pr_i.properties.vendorID != 0x8086u) continue;

        uint32_t ec = 0;
        vkEnumerateDeviceExtensionProperties(pds[i], NULL, &ec, NULL);
        VkExtensionProperties* exts = calloc(ec ? ec : 1, sizeof(*exts));
        if (!exts) die("oom");
        vkEnumerateDeviceExtensionProperties(pds[i], NULL, &ec, exts);
        int has_pep = 0, has_pci_ext = 0;
        for (uint32_t e = 0; e < ec; e++) {
            if (strcmp(exts[e].extensionName, "VK_KHR_pipeline_executable_properties") == 0) has_pep = 1;
            if (strcmp(exts[e].extensionName, "VK_EXT_pci_bus_info") == 0) has_pci_ext = 1;
        }
        free(exts);
        if (!has_pep || !has_pci_ext) continue;

        pd = pds[i];
        memcpy(&props2.properties, &pr_i.properties, sizeof(VkPhysicalDeviceProperties));
        memcpy(&pci, &p_i, sizeof(pci));
        props2.pNext = NULL;
        drv.pNext = NULL;
        VkPhysicalDeviceProperties2 pfull = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &pci };
        pci.pNext = &drv;
        vkGetPhysicalDeviceProperties2(pd, &pfull);
        snprintf(matched_bdf, sizeof(matched_bdf), "%s", bdf);
        break;
    }
    if (!pd) {
        fprintf(stderr, "FATAL: no discrete Intel Vulkan device at exact BDF %s\n", target_bdf);
        return 3;
    }
    if (strcmp(matched_bdf, target_bdf) != 0 || strcmp(matched_bdf, "0000:00:00.0") == 0)
        die("PCI BDF verification failed");

    // Choose compute queue family with valid timestamps.
    uint32_t qcount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qcount, NULL);
    VkQueueFamilyProperties qprops[32];
    if (qcount == 0 || qcount > 32) die("unexpected queue family count");
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &qcount, qprops);
    int qf = -1;
    for (int pass = 0; pass < 2 && qf < 0; ++pass) {
        for (uint32_t q = 0; q < qcount; ++q) {
            int is_comp = (qprops[q].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
            int is_gfx = (qprops[q].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
            if (!is_comp || qprops[q].timestampValidBits == 0) continue;
            if (pass == 0 && is_gfx) continue;  // prefer compute-only queue family
            qf = (int)q;
            break;
        }
    }
    if (qf < 0) die("no compute queue family with timestamp support");

    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pep_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
    };
    VkPhysicalDeviceFeatures2 feat2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &pep_feat,
    };
    vkGetPhysicalDeviceFeatures2(pd, &feat2);
    if (!pep_feat.pipelineExecutableInfo)
        die("device does not support pipelineExecutableInfo feature");
    pep_feat.pNext = NULL;

    const char* dev_exts[] = { "VK_KHR_pipeline_executable_properties", "VK_EXT_pci_bus_info" };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = (uint32_t)qf,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &pep_feat,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = (uint32_t)ARRAY_LEN(dev_exts),
        .ppEnabledExtensionNames = dev_exts,
    };
    VkDevice dev = VK_NULL_HANDLE;
    check_vk(vkCreateDevice(pd, &dci, NULL, &dev), "vkCreateDevice");
    VkQueue queue;
    vkGetDeviceQueue(dev, (uint32_t)qf, 0, &queue);
    double ts_period_ns = (double)props2.properties.limits.timestampPeriod;

    fprintf(log, "Selected device: %s | BDF=%s | vendor=0x%x device=0x%x | api=%u.%u.%u | driver=0x%x (%s, %s) | queueFamily=%d tsPeriod_ns=%.6f timestampValidBits=%u\n",
            props2.properties.deviceName, matched_bdf, props2.properties.vendorID, props2.properties.deviceID,
            VK_API_VERSION_MAJOR(props2.properties.apiVersion), VK_API_VERSION_MINOR(props2.properties.apiVersion),
            VK_API_VERSION_PATCH(props2.properties.apiVersion), props2.properties.driverVersion,
            drv.driverName, drv.driverInfo, qf, ts_period_ns, qprops[qf].timestampValidBits);
    fprintf(log, "Caps: minStorageBufferOffsetAlignment=%" PRIu64 " maxComputeSharedMemorySize=%u\n",
            (uint64_t)props2.properties.limits.minStorageBufferOffsetAlignment,
            props2.properties.limits.maxComputeSharedMemorySize);

    // --- Descriptor set layout (4 storage buffers), push constants 16B ---
    VkDescriptorSetLayoutBinding binds[4];
    for (int i = 0; i < 4; i++) {
        binds[i] = (VkDescriptorSetLayoutBinding){
            .binding = (uint32_t)i,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        };
    }
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 4, .pBindings = binds,
    };
    VkDescriptorSetLayout dsl;
    check_vk(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl), "vkCreateDescriptorSetLayout");

    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = 16 };
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &dsl,
        .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr,
    };
    VkPipelineLayout layout;
    check_vk(vkCreatePipelineLayout(dev, &plci, NULL, &layout), "vkCreatePipelineLayout");

    VkDescriptorPoolSize pool_sz = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 64 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 16, .poolSizeCount = 1, .pPoolSizes = &pool_sz,
    };
    VkDescriptorPool dpool;
    check_vk(vkCreateDescriptorPool(dev, &dpci, NULL, &dpool), "vkCreateDescriptorPool");

    VkCommandPool cmd_pool;
    check_vk(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = (uint32_t)qf,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT}, NULL, &cmd_pool), "vkCreateCommandPool");

    VkQueryPool qpool;
    check_vk(vkCreateQueryPool(dev, &(VkQueryPoolCreateInfo){
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2}, NULL, &qpool), "vkCreateQueryPool");

    PFN_vkGetPipelineExecutablePropertiesKHR fnGetProps =
        (PFN_vkGetPipelineExecutablePropertiesKHR)vkGetDeviceProcAddr(dev, "vkGetPipelineExecutablePropertiesKHR");
    PFN_vkGetPipelineExecutableStatisticsKHR fnGetStats =
        (PFN_vkGetPipelineExecutableStatisticsKHR)vkGetDeviceProcAddr(dev, "vkGetPipelineExecutableStatisticsKHR");
    if (!fnGetProps || !fnGetStats) die("VK_KHR_pipeline_executable_properties entry points missing");

    // --- Buffer helpers ---
    // Allocate device-local if host-visible else host-visible; here host-visible+coherent for simplicity.
    uint32_t mem_type_idx = UINT32_MAX;
    {
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(pd, &mp);
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
            VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            if ((mp.memoryTypes[i].propertyFlags & want) == want) { mem_type_idx = i; break; }
        }
        if (mem_type_idx == UINT32_MAX) die("no host-visible coherent memory type");
    }

    // Use function-scope helper via macro to avoid C nested functions (GNU extension avoided).
    // Implement buffer creation inline via a small loop over pre-allocated handles instead.

    // --- Compile 3 pipelines from SPIR-V ---
    const char* names[3] = { "rms_norm_row", "q8_planar_gemm_naive", "q8_planar_gemm_vec" };
    VkPipeline pipes[3] = { VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkShaderModule mods[3] = { VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE };

    for (int p = 0; p < 3; ++p) {
        char path[1024];
        snprintf(path, sizeof(path), "%s/%s.spv", spv_dir, names[p]);
        FILE* f = fopen(path, "rb");
        if (!f) { perror(path); return 2; }
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (sz <= 0 || (sz % 4) != 0) { fprintf(stderr, "bad spv size %ld for %s\n", sz, path); return 2; }
        uint32_t* code = malloc((size_t)sz);
        if (!code || fread(code, 1, (size_t)sz, f) != (size_t)sz) die("spv read failed");
        fclose(f);
        VkShaderModuleCreateInfo smci = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = (size_t)sz, .pCode = code,
        };
        check_vk(vkCreateShaderModule(dev, &smci, NULL, &mods[p]), "vkCreateShaderModule");
        free(code);
        VkComputePipelineCreateInfo cpci = {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR,
            .stage = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = mods[p], .pName = "main",
            },
            .layout = layout,
        };
        check_vk(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipes[p]), "vkCreateComputePipelines");
    }

    // --- Query VK_KHR_pipeline_executable_properties on every compiled pipeline ---
    PipelineStats pstats[3];
    memset(pstats, 0, sizeof(pstats));
    uint64_t total_spill_count = 0, total_fill_count = 0;
    uint32_t any_non_u64_stats = 0;

    fprintf(log, "\n=== VK_KHR_pipeline_executable_properties statistics dump ===\n");
    for (int p = 0; p < 3; ++p) {
        PipelineStats* ps = &pstats[p];
        ps->pipeline_name = names[p];
        VkPipelineInfoKHR pi = { .sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, .pipeline = pipes[p] };
        check_vk(fnGetProps(dev, &pi, &ps->exec_count, NULL), "vkGetPipelineExecutablePropertiesKHR(count)");
        if (ps->exec_count == 0 || ps->exec_count > 16) die("unexpected executable count");
        ps->execs = calloc(ps->exec_count, sizeof(ExecStats));
        if (!ps->execs) die("oom");
        VkPipelineExecutablePropertiesKHR* props = calloc(ps->exec_count, sizeof(*props));
        if (!props) die("oom");
        for (uint32_t e = 0; e < ps->exec_count; e++)
            props[e].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
        check_vk(fnGetProps(dev, &pi, &ps->exec_count, props), "vkGetPipelineExecutablePropertiesKHR");

        fprintf(log, "pipeline '%s': executable_count=%u\n", names[p], ps->exec_count);
        for (uint32_t e = 0; e < ps->exec_count; e++) {
            ExecStats* es = &ps->execs[e];
            snprintf(es->label, sizeof(es->label), "%s", names[p]);
            snprintf(es->name, sizeof(es->name), "%.250s", props[e].name);
            snprintf(es->description, sizeof(es->description), "%.250s", props[e].description);
            es->stages = props[e].stages;
            fprintf(log, "  exec[%u] name='%s' stages=0x%x\n", e, es->name, es->stages);

            VkPipelineExecutableInfoKHR ei = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR,
                .pipeline = pipes[p], .executableIndex = e,
            };
            check_vk(fnGetStats(dev, &ei, &es->stat_count, NULL), "vkGetPipelineExecutableStatisticsKHR(count)");
            es->stats = calloc(es->stat_count ? es->stat_count : 1, sizeof(VkPipelineExecutableStatisticKHR));
            if (!es->stats) die("oom");
            for (uint32_t s = 0; s < es->stat_count; s++) es->stats[s].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
            check_vk(fnGetStats(dev, &ei, &es->stat_count, es->stats), "vkGetPipelineExecutableStatisticsKHR");

            for (uint32_t s = 0; s < es->stat_count; s++) {
                const VkPipelineExecutableStatisticKHR* st = &es->stats[s];
                fprintf(log, "    stat[%2u] name='%s' format=%d (%s) value=", s, st->name, (int)st->format, format_name_str(st->format));
                print_stat_value(log, st);
                fprintf(log, "\n");
                if (st->format != VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR) {
                    any_non_u64_stats++;
                } else {
                    if (strcmp(st->name, "Spill Count") == 0) total_spill_count += st->value.u64;
                    if (strcmp(st->name, "Fill Count") == 0) total_fill_count += st->value.u64;
                }
            }
        }
        free(props);
    }
    fprintf(log, "ANV summary: total Spill Count=%" PRIu64 " Fill Count=%" PRIu64
                 " -> exposes spill COUNT only; NO spill bytes stat -> spill_bytes=null/unsupported.\n\n",
            total_spill_count, total_fill_count);

    // Helper macro for buffer creation (host-visible coherent storage + transfer src/dst).
#define MAKE_BUF(vb, bytes) do { \
    (vb).size = (bytes); \
    check_vk(vkCreateBuffer(dev, &(VkBufferCreateInfo){ \
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = (bytes), \
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, \
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE }, NULL, &(vb).buf), "vkCreateBuffer"); \
    VkMemoryRequirements mr_; vkGetBufferMemoryRequirements(dev, (vb).buf, &mr_); \
    uint32_t mt_ = UINT32_MAX; \
    VkPhysicalDeviceMemoryProperties mp_; vkGetPhysicalDeviceMemoryProperties(pd, &mp_); \
    for (uint32_t mi_ = 0; mi_ < mp_.memoryTypeCount; ++mi_) { \
        VkMemoryPropertyFlags w_ = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT; \
        if ((mr_.memoryTypeBits & (1u << mi_)) && (mp_.memoryTypes[mi_].propertyFlags & w_) == w_) { mt_ = mi_; break; } \
    } \
    if (mt_ == UINT32_MAX) die("no compatible host-visible memory type"); \
    check_vk(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){ \
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr_.size, .memoryTypeIndex = mt_ }, \
        NULL, &(vb).mem), "vkAllocateMemory"); \
    check_vk(vkBindBufferMemory(dev, (vb).buf, (vb).mem, 0), "vkBindBufferMemory"); \
} while (0)

#define UPLOAD_BUF(vb, ptr, bytes) do { \
    void* map_ = NULL; \
    check_vk(vkMapMemory(dev, (vb).mem, 0, (bytes), 0, &map_), "vkMapMemory upload"); \
    memcpy(map_, (ptr), (bytes)); vkUnmapMemory(dev, (vb).mem); \
} while (0)

#define DOWNLOAD_BUF(vb, ptr, bytes) do { \
    void* map_ = NULL; \
    check_vk(vkMapMemory(dev, (vb).mem, 0, (bytes), 0, &map_), "vkMapMemory download"); \
    memcpy((ptr), map_, (bytes)); vkUnmapMemory(dev, (vb).mem); \
} while (0)

    // Descriptor sets are allocated from dpool and freed with vkDestroyDescriptorPool.
    // =========================================================================
    // L gate: ikc:layout/q8_0-planar@1 GPU upload, GPU pack/unpack copies, SHA-256 bijection
    // =========================================================================
    fprintf(log, "=== L: ikc:layout/q8_0-planar@1 bijection ===\n");
    int L_ok = 1;
    int nonmultiple64_rejected = (!q8_shape_valid(4, 32) && !q8_shape_valid(4, 96) &&
                                   !q8_shape_valid(4, 100) && !q8_shape_valid(0, 256));
    if (!nonmultiple64_rejected) L_ok = 0;

    const int l_N[2] = { 64, 13 };
    const int l_K[2] = { 256, 192 };  // 192 % 64 == 0, non-power-of-two / non-128-multiple; 96 rejected above
    struct {
        int N, K;
        char label[32];
        char planar_sha[65], host_planar_sha[65], raw_sha[65], unpacked_sha[65];
        int golden_planar_match, golden_raw_match, bijection_match, unpack_equal, src_unmodified;
    } l_cases[2];

    for (int ci = 0; ci < 2; ci++) {
        int N = l_N[ci], K = l_K[ci];
        size_t total = (size_t)N * (size_t)(K / 32) * 34u;
        size_t qs_bytes = (size_t)N * (size_t)K;
        size_t nb = (size_t)(K / 32);
        if (!q8_shape_valid(N, K)) die("invalid L test shape");

        uint8_t* raw = malloc(total);
        uint8_t* host_planar = malloc(total);
        uint8_t* rb_planar = malloc(total);
        uint8_t* rb_unpacked = malloc(total);
        uint8_t* rb_src = malloc(total);
        if (!raw || !host_planar || !rb_planar || !rb_unpacked || !rb_src) die("oom");

        uint32_t seed = 0x20261229u ^ (uint32_t)(N * 1000 + K);
        fill_reference_q8_0(raw, N, K, seed);
        pack_host(raw, host_planar, N, K);

        GpuBuf b_src, b_plan, b_dst;
        MAKE_BUF(b_src, total); MAKE_BUF(b_plan, total); MAKE_BUF(b_dst, total);
        UPLOAD_BUF(b_src, raw, total);
        uint8_t* zeros = calloc(1, total);
        if (!zeros) die("oom");
        UPLOAD_BUF(b_plan, zeros, total);
        UPLOAD_BUF(b_dst, zeros, total);
        free(zeros);

        size_t nreg = 2u * (size_t)N * nb;
        VkBufferCopy* pack_reg = calloc(nreg, sizeof(VkBufferCopy));
        VkBufferCopy* unpack_reg = calloc(nreg, sizeof(VkBufferCopy));
        if (!pack_reg || !unpack_reg) die("oom");
        for (int r = 0; r < N; r++) {
            for (size_t b = 0; b < nb; b++) {
                size_t blk = (size_t)r * nb + b;
                size_t base = (2u * blk);
                pack_reg[base + 0] = (VkBufferCopy){ .srcOffset = (VkDeviceSize)(blk * 34u + 2u),
                    .dstOffset = (VkDeviceSize)((size_t)r * (size_t)K + b * 32u), .size = 32 };
                pack_reg[base + 1] = (VkBufferCopy){ .srcOffset = (VkDeviceSize)(blk * 34u),
                    .dstOffset = (VkDeviceSize)(qs_bytes + blk * 2u), .size = 2 };
                unpack_reg[base + 0] = (VkBufferCopy){ .srcOffset = (VkDeviceSize)((size_t)r * (size_t)K + b * 32u),
                    .dstOffset = (VkDeviceSize)(blk * 34u + 2u), .size = 32 };
                unpack_reg[base + 1] = (VkBufferCopy){ .srcOffset = (VkDeviceSize)(qs_bytes + blk * 2u),
                    .dstOffset = (VkDeviceSize)(blk * 34u), .size = 2 };
            }
        }

        VkCommandBuffer cmd;
        check_vk(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cmd_pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1}, &cmd), "vkAllocateCommandBuffers");
        check_vk(vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT}), "vkBeginCommandBuffer");
        vkCmdCopyBuffer(cmd, b_src.buf, b_plan.buf, (uint32_t)nreg, pack_reg);
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
            1, &(VkMemoryBarrier){ .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT },
            0, NULL, 0, NULL);
        vkCmdCopyBuffer(cmd, b_plan.buf, b_dst.buf, (uint32_t)nreg, unpack_reg);
        check_vk(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
        check_vk(vkQueueSubmit(queue, 1, &(VkSubmitInfo){ .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1, .pCommandBuffers = &cmd }, VK_NULL_HANDLE), "vkQueueSubmit L");
        check_vk(vkQueueWaitIdle(queue), "vkQueueWaitIdle L");
        vkFreeCommandBuffers(dev, cmd_pool, 1, &cmd);

        DOWNLOAD_BUF(b_plan, rb_planar, total);
        DOWNLOAD_BUF(b_dst, rb_unpacked, total);
        DOWNLOAD_BUF(b_src, rb_src, total);

        sha256_hex(rb_planar, total, l_cases[ci].planar_sha);
        sha256_hex(host_planar, total, l_cases[ci].host_planar_sha);
        sha256_hex(raw, total, l_cases[ci].raw_sha);
        sha256_hex(rb_unpacked, total, l_cases[ci].unpacked_sha);
        l_cases[ci].N = N; l_cases[ci].K = K;
        snprintf(l_cases[ci].label, sizeof(l_cases[ci].label), ci == 0 ? "golden_64x256" : "non_tile_edge_13x192");
        l_cases[ci].golden_planar_match = (ci == 0) ? (strcmp(l_cases[ci].planar_sha, GOLDEN_PLANAR_64X256) == 0) : 1;
        l_cases[ci].golden_raw_match = (ci == 0) ? (strcmp(l_cases[ci].raw_sha, GOLDEN_RAW_64X256) == 0) : 1;
        l_cases[ci].bijection_match = (strcmp(l_cases[ci].planar_sha, l_cases[ci].host_planar_sha) == 0);
        l_cases[ci].unpack_equal = (memcmp(raw, rb_unpacked, total) == 0) &&
                                   (strcmp(l_cases[ci].unpacked_sha, l_cases[ci].raw_sha) == 0);
        l_cases[ci].src_unmodified = (memcmp(raw, rb_src, total) == 0);

        int ok_case = l_cases[ci].golden_planar_match && l_cases[ci].golden_raw_match &&
                      l_cases[ci].bijection_match && l_cases[ci].unpack_equal && l_cases[ci].src_unmodified;
        L_ok = L_ok && ok_case;
        fprintf(log, "  %s N=%d K=%d: planar_sha256=%s (golden=%d bijection=%d) unpack_equal=%d src_unmodified=%d\n",
                l_cases[ci].label, N, K, l_cases[ci].planar_sha,
                l_cases[ci].golden_planar_match, l_cases[ci].bijection_match,
                l_cases[ci].unpack_equal, l_cases[ci].src_unmodified);

        vkDestroyBuffer(dev, b_src.buf, NULL); vkFreeMemory(dev, b_src.mem, NULL);
        vkDestroyBuffer(dev, b_plan.buf, NULL); vkFreeMemory(dev, b_plan.mem, NULL);
        vkDestroyBuffer(dev, b_dst.buf, NULL); vkFreeMemory(dev, b_dst.mem, NULL);
        free(pack_reg); free(unpack_reg); free(raw); free(host_planar);
        free(rb_planar); free(rb_unpacked); free(rb_src);
    }
    fprintf(log, "L non-multiple-of-64 fail-closed rejection: %s\n\n", nonmultiple64_rejected ? "PASS" : "FAIL");

    // =========================================================================
    // N gate: rms_norm_row and q8_planar_gemm against FP64 host references
    // =========================================================================
    fprintf(log, "=== N: numerical accuracy vs FP64 host reference (BOUNDED) ===\n");

    // --- N1: rms_norm_row on two shapes (M=16,K=4096 and M=5,K=1000 tail loop) ---
    const double RMS_MAX_REL_TOL = 1e-4;
    const double RMS_REL_L2_TOL = 1e-5;
    double rms_max_rel = 0.0, rms_rel_l2 = 0.0;
    int rms_nonfinite = 0;
    const int rms_Ms[2] = { 16, 5 }, rms_Ks[2] = { 4096, 1000 };
    for (int t = 0; t < 2; t++) {
        int M = rms_Ms[t], K = rms_Ks[t];
        size_t n = (size_t)M * (size_t)K;
        float* x = malloc(n * sizeof(float));
        float* w = malloc((size_t)K * sizeof(float));
        double* ref = malloc(n * sizeof(double));
        float* yg = malloc(n * sizeof(float));
        if (!x || !w || !ref || !yg) die("oom");
        Rng rng = { .state = 0xA110CEULL + (uint64_t)t };
        for (size_t i = 0; i < n; i++) x[i] = rng_float(&rng, -2.0f, 2.0f);
        for (int j = 0; j < K; j++) w[j] = rng_float(&rng, 0.5f, 1.5f);

        for (int r = 0; r < M; r++) {
            double s = 0.0;
            for (int j = 0; j < K; j++) { double v = (double)x[(size_t)r * K + j]; s += v * v; }
            double inv = 1.0 / dsqrt(s / (double)K + 1e-5);
            for (int j = 0; j < K; j++) {
                size_t idx = (size_t)r * K + j;
                ref[idx] = (double)x[idx] * inv * (double)w[j];
            }
        }

        GpuBuf bx, bw, by;
        MAKE_BUF(bx, n * sizeof(float)); MAKE_BUF(bw, (VkDeviceSize)K * sizeof(float)); MAKE_BUF(by, n * sizeof(float));
        UPLOAD_BUF(bx, x, n * sizeof(float)); UPLOAD_BUF(bw, w, (VkDeviceSize)K * sizeof(float));
        VkDescriptorSet ds = make_dset(dev, dpool, dsl, bx.buf, bw.buf, by.buf, bx.buf);
        uint32_t pc[4] = { (uint32_t)M, (uint32_t)K, (uint32_t)K, 0 };

        VkCommandBuffer cmd;
        check_vk(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cmd_pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1}, &cmd), "alloc cmd rms");
        check_vk(vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT}), "begin cmd rms");
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipes[0]);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &ds, 0, NULL);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
        vkCmdDispatch(cmd, (uint32_t)M, 1, 1);
        check_vk(vkEndCommandBuffer(cmd), "end cmd rms");
        check_vk(vkQueueSubmit(queue, 1, &(VkSubmitInfo){ .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1, .pCommandBuffers = &cmd }, VK_NULL_HANDLE), "submit rms");
        check_vk(vkQueueWaitIdle(queue), "wait rms");
        vkFreeCommandBuffers(dev, cmd_pool, 1, &cmd);

        DOWNLOAD_BUF(by, yg, n * sizeof(float));
        double l2_err = 0.0, l2_ref = 0.0, shape_max_rel = 0.0;
        for (size_t i = 0; i < n; i++) {
            if (!isfinite(yg[i])) rms_nonfinite++;
            double err = fabs_d((double)yg[i] - ref[i]);
            double rel = err / (fabs_d(ref[i]) > 1e-30 ? fabs_d(ref[i]) : 1e-30);
            if (rel > shape_max_rel) shape_max_rel = rel;
            l2_err += err * err; l2_ref += ref[i] * ref[i];
        }
        double shape_l2 = dsqrt(l2_err / l2_ref);
        if (shape_max_rel > rms_max_rel) rms_max_rel = shape_max_rel;
        if (shape_l2 > rms_rel_l2) rms_rel_l2 = shape_l2;
        fprintf(log, "  rms_norm_row M=%d K=%d: max_rel_err=%.6e rel_l2=%.6e\n", M, K, shape_max_rel, shape_l2);

        vkDestroyBuffer(dev, bx.buf, NULL); vkFreeMemory(dev, bx.mem, NULL);
        vkDestroyBuffer(dev, bw.buf, NULL); vkFreeMemory(dev, bw.mem, NULL);
        vkDestroyBuffer(dev, by.buf, NULL); vkFreeMemory(dev, by.mem, NULL);
        free(x); free(w); free(ref); free(yg);
    }
    int rms_ok = (rms_nonfinite == 0) && (rms_max_rel <= RMS_MAX_REL_TOL) && (rms_rel_l2 <= RMS_REL_L2_TOL);
    fprintf(log, "rms_norm_row BOUNDED summary: max_rel_err=%.6e (tol=%.1e) rel_l2=%.6e (tol=%.1e) nonfinite=%d -> %s\n",
            rms_max_rel, RMS_MAX_REL_TOL, rms_rel_l2, RMS_REL_L2_TOL, rms_nonfinite, rms_ok ? "PASS" : "FAIL");

    // --- N2: q8_planar_gemm on M=8, K=2048, N=1024 with finite FP16 scales ---
    const int GM = 8, GK = 2048, GN = 1024;
    size_t xn = (size_t)GM * GK, yn = (size_t)GM * GN;
    size_t planar_bytes = (size_t)GN * (size_t)(GK / 32) * 34u;
    float* gx = malloc(xn * sizeof(float));
    float* gy_naive = malloc(yn * sizeof(float));
    float* gy_vec = malloc(yn * sizeof(float));
    double* ref_y = malloc(yn * sizeof(double));
    double* w_deq = malloc((size_t)GN * GK * sizeof(double));
    uint8_t* raw_q8 = malloc(planar_bytes);
    uint8_t* planar = malloc(planar_bytes);
    if (!gx || !gy_naive || !gy_vec || !ref_y || !w_deq || !raw_q8 || !planar) die("oom");

    {
        Rng rng = { .state = 0xBEEF2026ULL };
        for (size_t i = 0; i < xn; i++) gx[i] = rng_float(&rng, -1.5f, 1.5f);
        // Build raw Q8_0 blocks with finite normal FP16 scales (exponents 12..17 -> 0.0156..0.5) and int8 qs.
        size_t nb = (size_t)(GK / 32);
        for (int r = 0; r < GN; r++) {
            for (size_t b = 0; b < nb; b++) {
                size_t blk = (size_t)r * nb + b;
                uint16_t h_exp = (uint16_t)(12 + (rng_next(&rng) % 6u));  // normal positive FP16
                uint16_t h_mant = (uint16_t)(rng_next(&rng) & 0x3FFu);
                uint16_t hbits = (uint16_t)((h_exp << 10) | h_mant);
                raw_q8[blk * 34] = (uint8_t)(hbits & 0xFF);
                raw_q8[blk * 34 + 1] = (uint8_t)(hbits >> 8);
                double sc = f16_bits_to_f64(hbits);
                for (int j = 0; j < 32; j++) {
                    uint8_t qb = (uint8_t)(rng_next(&rng) & 0xFFu);
                    raw_q8[blk * 34 + 2 + (size_t)j] = qb;
                    int q = (qb < 128u) ? (int)qb : ((int)qb - 256);
                    w_deq[(size_t)r * GK + b * 32u + (size_t)j] = (double)q * sc;
                }
            }
        }
        pack_host(raw_q8, planar, GN, GK);
        for (int m = 0; m < GM; m++) {
            for (int n = 0; n < GN; n++) {
                double acc = 0.0;
                for (int k = 0; k < GK; k++)
                    acc += (double)gx[(size_t)m * GK + k] * w_deq[(size_t)n * GK + k];
                ref_y[(size_t)m * GN + n] = acc;
            }
        }
    }

    GpuBuf bgx, bgw, bgy;
    MAKE_BUF(bgx, xn * sizeof(float));
    MAKE_BUF(bgw, planar_bytes);
    MAKE_BUF(bgy, yn * sizeof(float));
    UPLOAD_BUF(bgx, gx, xn * sizeof(float));
    UPLOAD_BUF(bgw, planar, planar_bytes);
    VkDescriptorSet ds_naive = make_dset(dev, dpool, dsl, bgx.buf, bgw.buf, bgy.buf, bgw.buf);
    VkDescriptorSet ds_vec = make_dset(dev, dpool, dsl, bgx.buf, bgw.buf, bgy.buf, bgw.buf);
    uint32_t gemm_pc[4] = { (uint32_t)GM, (uint32_t)GN, (uint32_t)GK, 0 };

    // Dispatch helper macro for GEMM pipelines (synchronous submit+wait).
#define RUN_GEMM(pipe_h, dset, gx_n, gy_n, out_ptr) do { \
    VkCommandBuffer cmd_; \
    check_vk(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){ \
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cmd_pool, \
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1}, &cmd_), "alloc cmd gemm"); \
    check_vk(vkBeginCommandBuffer(cmd_, &(VkCommandBufferBeginInfo){ \
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, \
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT}), "begin cmd gemm"); \
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, (pipe_h)); \
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &(dset), 0, NULL); \
    vkCmdPushConstants(cmd_, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, gemm_pc); \
    vkCmdDispatch(cmd_, (gx_n), (gy_n), 1); \
    check_vk(vkEndCommandBuffer(cmd_), "end cmd gemm"); \
    check_vk(vkQueueSubmit(queue, 1, &(VkSubmitInfo){ .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, \
        .commandBufferCount = 1, .pCommandBuffers = &cmd_ }, VK_NULL_HANDLE), "submit gemm"); \
    check_vk(vkQueueWaitIdle(queue), "wait gemm"); \
    vkFreeCommandBuffers(dev, cmd_pool, 1, &cmd_); \
    DOWNLOAD_BUF(bgy, (out_ptr), yn * sizeof(float)); \
} while (0)

    RUN_GEMM(pipes[1], ds_naive, (uint32_t)(GM * GN + 63) / 64u, 1u, gy_naive);
    {
        float* poison = malloc(yn * sizeof(float));
        if (!poison) die("oom");
        for (size_t i = 0; i < yn; i++) poison[i] = -99999.0f;
        UPLOAD_BUF(bgy, poison, yn * sizeof(float));
        free(poison);
    }
    RUN_GEMM(pipes[2], ds_vec, (GN + 31u) / 32u, ((GM + 3u) / 4u), gy_vec);

    double gemm_rms_ref = dsqrt(1.0);  // computed below from sum of squares
    double sumsq_ref = 0.0;
    for (size_t i = 0; i < yn; i++) sumsq_ref += ref_y[i] * ref_y[i];
    gemm_rms_ref = dsqrt(sumsq_ref / (double)yn);
    double gemm_floor = 0.01 * gemm_rms_ref;

    double naive_max_abs = 0.0, vec_max_abs = 0.0, naive_pure_rel = 0.0, vec_pure_rel = 0.0;
    double naive_l2 = 0.0, vec_l2 = 0.0, naive_nv_diff = 0.0;
    int gemm_nonfinite = 0;
    for (size_t i = 0; i < yn; i++) {
        double rn = (double)gy_naive[i], rv = (double)gy_vec[i];
        if (!isfinite(gy_naive[i]) || !isfinite(gy_vec[i])) gemm_nonfinite++;
        double en = fabs_d(rn - ref_y[i]), ev = fabs_d(rv - ref_y[i]);
        if (en > naive_max_abs) naive_max_abs = en;
        if (ev > vec_max_abs) vec_max_abs = ev;
        double prn = en / (fabs_d(ref_y[i]) > 1e-30 ? fabs_d(ref_y[i]) : 1e-30);
        double prv = ev / (fabs_d(ref_y[i]) > 1e-30 ? fabs_d(ref_y[i]) : 1e-30);
        if (prn > naive_pure_rel) naive_pure_rel = prn;
        if (prv > vec_pure_rel) vec_pure_rel = prv;
        naive_l2 += en * en; vec_l2 += ev * ev;
        double nd = fabs_d(rn - rv);
        if (nd > naive_nv_diff) naive_nv_diff = nd;
    }
    double naive_rel_l2 = dsqrt(naive_l2 / sumsq_ref), vec_rel_l2 = dsqrt(vec_l2 / sumsq_ref);
    // Mixed elementwise relative error with explicit 1% RMS floor (disclosed in oracle).
    double naive_brel = 0.0, vec_brel = 0.0;
    for (size_t i = 0; i < yn; i++) {
        double den = fabs_d(ref_y[i]) > gemm_floor ? fabs_d(ref_y[i]) : gemm_floor;
        double e1 = fabs_d((double)gy_naive[i] - ref_y[i]) / den;
        double e2 = fabs_d((double)gy_vec[i] - ref_y[i]) / den;
        if (e1 > naive_brel) naive_brel = e1;
        if (e2 > vec_brel) vec_brel = e2;
    }
    const double GEMM_BREL_TOL = 1e-3, GEMM_REL_L2_TOL = 1e-5;
    int naive_n_ok = (gemm_nonfinite == 0) && (naive_brel <= GEMM_BREL_TOL) && (naive_rel_l2 <= GEMM_REL_L2_TOL);
    int vec_n_ok = (gemm_nonfinite == 0) && (vec_brel <= GEMM_BREL_TOL) && (vec_rel_l2 <= GEMM_REL_L2_TOL);
    int n_ok = rms_ok && naive_n_ok && vec_n_ok;

    fprintf(log, "  q8_planar_gemm naive: max_abs=%.4e max_rel_pure=%.4e max_rel_floor=%.4e rel_l2=%.4e -> %s\n",
            naive_max_abs, naive_pure_rel, naive_brel, naive_rel_l2, naive_n_ok ? "PASS" : "FAIL");
    fprintf(log, "  q8_planar_gemm vec  : max_abs=%.4e max_rel_pure=%.4e max_rel_floor=%.4e rel_l2=%.4e -> %s\n",
            vec_max_abs, vec_pure_rel, vec_brel, vec_rel_l2, vec_n_ok ? "PASS" : "FAIL");
    fprintf(log, "  naive vs vec max_abs_diff=%.4e; N gate overall=%s\n\n", naive_nv_diff, n_ok ? "PASS" : "FAIL");

    // =========================================================================
    // P-method: ABBA (A->B->B->A) Vulkan timestamp query timing
    // =========================================================================
    fprintf(log, "=== P-method (methodology validation only, not rival P) ===\n");
    const char* p_label = "P-method (methodology validation only, not rival P)";
    const int INNER_REPS = 8;
    const int ABBA_BLOCKS = 24;
    const int AA_PAIRS = 16;

    VkMemoryBarrier ts_barrier = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };

    // Timed kernel launch via timestamp queries on the Vulkan compute queue.
    // Returns ns per dispatch (average over INNER_REPS dispatches inside query window).
    double t_naive_ns = 0.0, t_vec_ns = 0.0;
    (void)t_naive_ns; (void)t_vec_ns;

#define TIME_ONE(is_vec, out_ns) do { \
    VkPipeline pipe_ = (is_vec) ? pipes[2] : pipes[1]; \
    VkDescriptorSet dset_ = (is_vec) ? ds_vec : ds_naive; \
    uint32_t gx_ = (is_vec) ? ((GN + 31u) / 32u) : (((uint32_t)(GM * GN) + 63u) / 64u); \
    uint32_t gy_ = (is_vec) ? ((GM + 3u) / 4u) : 1u; \
    VkCommandBuffer cmd_; \
    check_vk(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){ \
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cmd_pool, \
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1}, &cmd_), "alloc cmd time"); \
    check_vk(vkBeginCommandBuffer(cmd_, &(VkCommandBufferBeginInfo){ \
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, \
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT}), "begin cmd time"); \
    vkCmdResetQueryPool(cmd_, qpool, 0, 2); \
    vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0); \
    vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_); \
    vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &dset_, 0, NULL); \
    vkCmdPushConstants(cmd_, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, gemm_pc); \
    for (int r_ = 0; r_ < INNER_REPS; ++r_) { \
        vkCmdDispatch(cmd_, gx_, gy_, 1); \
        if (r_ + 1 < INNER_REPS) \
            vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, \
                0, 1, &ts_barrier, 0, NULL, 0, NULL); \
    } \
    vkCmdWriteTimestamp(cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 1); \
    check_vk(vkEndCommandBuffer(cmd_), "end cmd time"); \
    check_vk(vkQueueSubmit(queue, 1, &(VkSubmitInfo){ .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, \
        .commandBufferCount = 1, .pCommandBuffers = &cmd_ }, VK_NULL_HANDLE), "submit time"); \
    check_vk(vkQueueWaitIdle(queue), "wait time"); \
    vkFreeCommandBuffers(dev, cmd_pool, 1, &cmd_); \
    uint64_t ticks_[2] = {0, 0}; \
    VkResult qr_ = vkGetQueryPoolResults(dev, qpool, 0, 2, sizeof(ticks_), ticks_, sizeof(uint64_t), \
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT); \
    if (qr_ != VK_SUCCESS || ticks_[1] <= ticks_[0]) die("invalid Vulkan timestamp query result"); \
    (out_ns) = ((double)(ticks_[1] - ticks_[0]) * ts_period_ns) / (double)INNER_REPS; \
} while (0)

    // Warmup both pipelines.
    for (int w = 0; w < 8; ++w) { TIME_ONE(0, t_naive_ns); TIME_ONE(1, t_vec_ns); }

    // A/A calibration (naive vs naive timed back-to-back pairs).
    double aa_ratio_sum = 0.0, aa_ratio_min = 1e300, aa_ratio_max = 0.0;
    double aa_ratios[AA_PAIRS];
    for (int i = 0; i < AA_PAIRS; i++) {
        double a1, a2;
        TIME_ONE(0, a1);
        TIME_ONE(0, a2);
        double ratio = a1 / a2;
        aa_ratios[i] = ratio;
        aa_ratio_sum += ratio;
        if (ratio < aa_ratio_min) aa_ratio_min = ratio;
        if (ratio > aa_ratio_max) aa_ratio_max = ratio;
    }
    double aa_mean = aa_ratio_sum / (double)AA_PAIRS;
    double aa_var = 0.0;
    for (int i = 0; i < AA_PAIRS; i++) { double d = aa_ratios[i] - aa_mean; aa_var += d * d; }
    double aa_std = dsqrt(aa_var / (double)(AA_PAIRS - 1));

    double native_obs[ABBA_BLOCKS * 2], cand_obs[ABBA_BLOCKS * 2];
    double sum_a = 0.0, sum_b = 0.0;
    int pmethod_ok = 1;
    for (int b = 0; b < ABBA_BLOCKS; b++) {
        double a1, bb1, bb2, a2;
        TIME_ONE(0, a1);   // A
        TIME_ONE(1, bb1);  // B
        TIME_ONE(1, bb2);  // B
        TIME_ONE(0, a2);   // A
        native_obs[b * 2 + 0] = a1; native_obs[b * 2 + 1] = a2;
        cand_obs[b * 2 + 0] = bb1;  cand_obs[b * 2 + 1] = bb2;
        sum_a += a1 + a2; sum_b += bb1 + bb2;
        if (!(a1 > 0 && a2 > 0 && bb1 > 0 && bb2 > 0)) pmethod_ok = 0;
        if (b < 4) {
            fprintf(log, "  block[%02d] ABBA ns: A1=%.0f B1=%.0f B2=%.0f A2=%.0f\n", b, a1, bb1, bb2, a2);
        }
    }
    double mean_a_ns = sum_a / (double)(ABBA_BLOCKS * 2);
    double mean_b_ns = sum_b / (double)(ABBA_BLOCKS * 2);
    double ratio_a_over_b = mean_a_ns / mean_b_ns;  // > 1 means candidate faster than naive A
    fprintf(log, "  ABBA blocks=%d (96 timed steps): mean_A(naive)=%.1f ns mean_B(vec)=%.1f ns A/B=%.4f\n",
            ABBA_BLOCKS, mean_a_ns, mean_b_ns, ratio_a_over_b);
    fprintf(log, "  A/A calibration pairs=%d mean_ratio=%.4f std_ratio=%.4f min=%.4f max=%.4f\n\n",
            AA_PAIRS, aa_mean, aa_std, aa_ratio_min, aa_ratio_max);

    // =========================================================================
    // JSON receipt (opened only after device selection and execution succeeded)
    // =========================================================================
    jout = json_path ? fopen(json_path, "w") : stdout;
    if (!jout) { perror("fopen json"); return 2; }
    fprintf(jout, "{\n");
    fprintf(jout, "  \"schema\": \"ikc.vulkan.receipt.v1\",\n");
    fprintf(jout, "  \"profile_id\": \"vulkan\",\n");
    fprintf(jout, "  \"ok\": %s,\n", (L_ok && n_ok && pmethod_ok) ? "true" : "false");
    fprintf(jout, "  \"device\": {\"name\": ");
    json_str(jout, props2.properties.deviceName);
    fprintf(jout, ", \"pci_bdf\": ");
    json_str(jout, matched_bdf);
    fprintf(jout, ", \"vendor_id\": %u, \"device_id\": %u, \"device_type\": %d, \"api_version\": \"%u.%u.%u\", \"driver_version_hex\": \"0x%x\", \"driver_name\": ",
            props2.properties.vendorID, props2.properties.deviceID, (int)props2.properties.deviceType,
            VK_API_VERSION_MAJOR(props2.properties.apiVersion), VK_API_VERSION_MINOR(props2.properties.apiVersion),
            VK_API_VERSION_PATCH(props2.properties.apiVersion), props2.properties.driverVersion);
    json_str(jout, drv.driverName);
    fprintf(jout, ", \"driver_info\": ");
    json_str(jout, drv.driverInfo);
    fprintf(jout, ", \"queue_family\": %d, \"timestamp_valid_bits\": %u, \"timestamp_period_ns\": %.8f, \"min_storage_buffer_offset_alignment\": %" PRIu64 ", \"max_compute_shared_memory_size\": %u},\n",
            qf, qprops[qf].timestampValidBits, ts_period_ns,
            (uint64_t)props2.properties.limits.minStorageBufferOffsetAlignment,
            props2.properties.limits.maxComputeSharedMemorySize);
    fprintf(jout, "  \"capability_check\": {\"spill_bytes\": false, \"spill_count\": true, \"pipeline_executable_properties\": true, \"exposes_spill_bytes_stat\": false, \"exposes_spill_count_stat\": true},\n");

    // pipelines with exact executable properties stats
    fprintf(jout, "  \"pipelines\": [\n");
    for (int p = 0; p < 3; ++p) {
        PipelineStats* ps = &pstats[p];
        fprintf(jout, "    {\"name\": ");
        json_str(jout, ps->pipeline_name);
        fprintf(jout, ", \"executables\": [\n");
        for (uint32_t e = 0; e < ps->exec_count; e++) {
            ExecStats* es = &ps->execs[e];
            fprintf(jout, "      {\"name\": ");
            json_str(jout, es->name);
            fprintf(jout, ", \"description\": ");
            json_str(jout, es->description);
            fprintf(jout, ", \"stages\": %u, \"stats\": [", es->stages);
            for (uint32_t s = 0; s < es->stat_count; s++) {
                const VkPipelineExecutableStatisticKHR* st = &es->stats[s];
                if (s) fprintf(jout, ", ");
                fprintf(jout, "{\"name\": ");
                json_str(jout, st->name);
                fprintf(jout, ", \"format\": %d, \"format_name\": \"%s\", \"value\": ", (int)st->format, format_name_str(st->format));
                print_stat_value(jout, st);
                fprintf(jout, "}");
            }
            fprintf(jout, "]}%s\n", (e + 1 < ps->exec_count) ? "," : "");
        }
        fprintf(jout, "    ]}%s\n", (p + 1 < 3) ? "," : "");
    }
    fprintf(jout, "  ],\n");

    fprintf(jout, "  \"X\": {\"backend_caps\": {\"spill_bytes\": false, \"spill_count\": true, \"scratch_bytes\": false, \"private_bytes\": false}, \"spill_bytes\": {\"value\": null, \"status\": \"unsupported\"}, \"spill_count\": {\"value\": %" PRIu64 ", \"status\": \"%s\"}, \"total_fill_count\": %" PRIu64 ", \"note\": \"spill_bytes null/unsupported; ANV reports Spill Count only\"},\n",
            total_spill_count, total_spill_count > 0 ? "fail" : "pass", total_fill_count);

    fprintf(jout, "  \"L\": {\"canonical_id\": \"ikc:layout/q8_0-planar@1\", \"ok\": %s, \"tail_policy\": \"fail_closed_reject\", \"nonmultiple64_rejected\": %s, \"cases\": [\n",
            L_ok ? "true" : "false", nonmultiple64_rejected ? "true" : "false");
    for (int ci = 0; ci < 2; ci++) {
        fprintf(jout, "    {\"label\": \"%s\", \"N\": %d, \"K\": %d, \"planar_sha256\": \"%s\", \"expected_planar_sha256\": \"%s\", \"raw_sha256\": \"%s\", \"unpacked_sha256\": \"%s\", \"golden_planar_match\": %s, \"golden_raw_match\": %s, \"bijection_match\": %s, \"unpack_equal\": %s, \"src_unmodified\": %s}%s\n",
                l_cases[ci].label, l_cases[ci].N, l_cases[ci].K, l_cases[ci].planar_sha, l_cases[ci].host_planar_sha,
                l_cases[ci].raw_sha, l_cases[ci].unpacked_sha,
                l_cases[ci].golden_planar_match ? "true" : "false",
                l_cases[ci].golden_raw_match ? "true" : "false",
                l_cases[ci].bijection_match ? "true" : "false",
                l_cases[ci].unpack_equal ? "true" : "false",
                l_cases[ci].src_unmodified ? "true" : "false",
                ci == 0 ? "," : "");
    }
    fprintf(jout, "  ]},\n");

    fprintf(jout, "  \"N\": {\"ok\": %s, \"rms_norm_row\": {\"oracle_kind\": \"BOUNDED\", \"intermediate_rounding\": \"fp32\", \"task_gate_id\": \"ikc-task-gate/vulkan-rms-norm-row-bounded-v1\", \"task_gate_pass\": %s, \"max_rel_err\": %.8e, \"max_rel_err_tol\": %.1e, \"rel_l2\": %.8e, \"rel_l2_tol\": %.1e, \"nonfinite\": %d}, \"q8_planar_gemm\": {\"shape\": {\"M\": %d, \"K\": %d, \"N\": %d}, \"oracle_kind\": \"BOUNDED\", \"intermediate_rounding\": \"fp32\", \"task_gate_id\": \"ikc-task-gate/vulkan-q8-planar-gemm-bounded-v1\", \"task_gate_pass\": %s, \"rel_floor_rule\": \"max(|ref|, 0.01*rms_ref)\", \"rel_floor\": %.8e, \"naive\": {\"max_abs_err\": %.8e, \"max_rel_err_pure\": %.8e, \"max_rel_err_floor\": %.8e, \"rel_l2\": %.8e}, \"vec\": {\"max_abs_err\": %.8e, \"max_rel_err_pure\": %.8e, \"max_rel_err_floor\": %.8e, \"rel_l2\": %.8e}, \"max_rel_err_floor_tol\": %.1e, \"rel_l2_tol\": %.1e, \"nonfinite\": %d, \"naive_vs_vec_max_abs_diff\": %.8e}},\n",
            n_ok ? "true" : "false", rms_ok ? "true" : "false", rms_max_rel, RMS_MAX_REL_TOL, rms_rel_l2, RMS_REL_L2_TOL, rms_nonfinite,
            GM, GK, GN, (naive_n_ok && vec_n_ok) ? "true" : "false", gemm_floor,
            naive_max_abs, naive_pure_rel, naive_brel, naive_rel_l2,
            vec_max_abs, vec_pure_rel, vec_brel, vec_rel_l2,
            GEMM_BREL_TOL, GEMM_REL_L2_TOL, gemm_nonfinite, naive_nv_diff);

    fprintf(jout, "  \"P_method\": {\"label\": ");
    json_str(jout, p_label);
    fprintf(jout, ", \"ok\": %s, \"timing_domain\": \"device_timestamp\", \"timestamp_period_ns\": %.8f, \"inner_reps\": %d, \"blocks\": %d, \"shape\": {\"M\": %d, \"K\": %d, \"N\": %d}, \"order\": \"ABBA\", \"mean_naive_ns\": %.4f, \"mean_vec_ns\": %.4f, \"ratio_naive_over_vec\": %.6f, \"aa_calibration\": {\"pairs\": %d, \"mean_ratio\": %.6f, \"std_ratio\": %.6f, \"min_ratio\": %.6f, \"max_ratio\": %.6f}, \"native_ns\": [",
            pmethod_ok ? "true" : "false", ts_period_ns, INNER_REPS, ABBA_BLOCKS, GM, GK, GN,
            mean_a_ns, mean_b_ns, ratio_a_over_b, AA_PAIRS, aa_mean, aa_std, aa_ratio_min, aa_ratio_max);
    for (int i = 0; i < ABBA_BLOCKS * 2; i++) fprintf(jout, "%s%.4f", i ? ", " : "", native_obs[i]);
    fprintf(jout, "], \"candidate_ns\": [");
    for (int i = 0; i < ABBA_BLOCKS * 2; i++) fprintf(jout, "%s%.4f", i ? ", " : "", cand_obs[i]);
    fprintf(jout, "]}\n}\n");

    if (json_path) fclose(jout);
    fprintf(log, "Overall: L=%s N=%s P-method=%s -> exit %d\n",
            L_ok ? "PASS" : "FAIL", n_ok ? "PASS" : "FAIL", pmethod_ok ? "PASS" : "FAIL",
            (L_ok && n_ok && pmethod_ok) ? 0 : 1);

    // Clean up Vulkan resources gracefully before exit.
    vkDeviceWaitIdle(dev);
    vkDestroyBuffer(dev, bgx.buf, NULL); vkFreeMemory(dev, bgx.mem, NULL);
    vkDestroyBuffer(dev, bgw.buf, NULL); vkFreeMemory(dev, bgw.mem, NULL);
    vkDestroyBuffer(dev, bgy.buf, NULL); vkFreeMemory(dev, bgy.mem, NULL);
    free(gx);
    free(gy_naive);
    free(gy_vec);
    free(ref_y);
    free(w_deq);
    free(raw_q8);
    free(planar);
    for (int p = 0; p < 3; ++p) {
        vkDestroyPipeline(dev, pipes[p], NULL);
        vkDestroyShaderModule(dev, mods[p], NULL);
        for (uint32_t e = 0; e < pstats[p].exec_count; ++e) free(pstats[p].execs[e].stats);
        free(pstats[p].execs);
    }
    vkDestroyQueryPool(dev, qpool, NULL);
    vkDestroyCommandPool(dev, cmd_pool, NULL);
    vkDestroyDescriptorPool(dev, dpool, NULL);
    vkDestroyPipelineLayout(dev, layout, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);

    return (L_ok && n_ok && pmethod_ok) ? 0 : 1;
}
