#pragma once
// Level Zero 1.x C ABI compatibility header.
// When the system/oneAPI installation provides <level_zero/ze_api.h> (Linux / full L0 SDK),
// include it directly. On Windows oneAPI toolkits that ship <sycl/ext/oneapi/backend/level_zero.hpp>
// without <level_zero/ze_api.h>, provide the exact documented Level Zero 1.x C ABI definitions
// needed for dynamic lookup via ZeDynLoader (zero link-time dependency on ze_loader.lib).

#if __has_include(<level_zero/ze_api.h>)
#include <level_zero/ze_api.h>
#else

#include <cstddef>
#include <cstdint>

#if defined(_WIN32)
  #if !defined(ZE_APICALL)
    #define ZE_APICALL __cdecl
  #endif
#else
  #if !defined(ZE_APICALL)
    #define ZE_APICALL
  #endif
#endif

#if !defined(ZE_BIT)
  #define ZE_BIT(_i) (1u << (_i))
#endif

#if !defined(ZE_MAX_DRIVER_UUID_SIZE)
  #define ZE_MAX_DRIVER_UUID_SIZE 16
#endif

#if !defined(ZE_MAX_IPC_HANDLE_SIZE)
  #define ZE_MAX_IPC_HANDLE_SIZE 64
#endif

#if !defined(ZE_PCI_PROPERTIES_EXT_NAME)
  #define ZE_PCI_PROPERTIES_EXT_NAME "ZE_extension_pci_properties"
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef uint8_t ze_bool_t;

// Note: <sycl/ext/oneapi/backend/level_zero.hpp> already forward-declares:
//   ze_driver_handle_t, ze_device_handle_t, ze_context_handle_t,
//   ze_command_queue_handle_t, ze_command_list_handle_t, ze_event_handle_t,
//   ze_image_handle_t, ze_kernel_handle_t, ze_module_handle_t.
// Include <sycl/ext/oneapi/backend/level_zero.hpp> before this header when using SYCL interop.
typedef struct _ze_event_pool_handle_t* ze_event_pool_handle_t;
typedef struct _ze_physical_mem_handle_t* ze_physical_mem_handle_t;

typedef enum _ze_result_t {
    ZE_RESULT_SUCCESS = 0,
    ZE_RESULT_NOT_READY = 1,
    ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY = 0x70000002,
    ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY = 0x70000003,
    ZE_RESULT_ERROR_INVALID_ARGUMENT = 0x78000004,
    ZE_RESULT_FORCE_UINT32 = 0x7fffffff
} ze_result_t;

typedef enum _ze_structure_type_t {
    ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES = 0x1,
    ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES = 0x6,
    ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC = 0xe,
    ZE_STRUCTURE_TYPE_EVENT_POOL_DESC = 0x10,
    ZE_STRUCTURE_TYPE_EVENT_DESC = 0x11,
    ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC = 0x15,
    ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC = 0x20,
    ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES = 0x10008,
    ZE_STRUCTURE_TYPE_FORCE_UINT32 = 0x7fffffff
} ze_structure_type_t;

typedef struct _ze_driver_uuid_t {
    uint8_t id[ZE_MAX_DRIVER_UUID_SIZE];
} ze_driver_uuid_t;

typedef struct _ze_driver_properties_t {
    ze_structure_type_t stype;
    void* pNext;
    ze_driver_uuid_t uuid;
    uint32_t driverVersion;
} ze_driver_properties_t;

typedef uint32_t ze_command_queue_group_property_flags_t;
typedef enum _ze_command_queue_group_property_flag_t {
    ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE = ZE_BIT(0),
    ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY = ZE_BIT(1),
    ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COOPERATIVE_KERNELS = ZE_BIT(2),
    ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_METRICS = ZE_BIT(3),
    ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_FORCE_UINT32 = 0x7fffffff
} ze_command_queue_group_property_flag_t;

typedef struct _ze_command_queue_group_properties_t {
    ze_structure_type_t stype;
    void* pNext;
    ze_command_queue_group_property_flags_t flags;
    size_t maxMemoryFillPatternSize;
    uint32_t numQueues;
} ze_command_queue_group_properties_t;

typedef uint32_t ze_command_queue_flags_t;
typedef enum _ze_command_queue_flag_t {
    ZE_COMMAND_QUEUE_FLAG_EXPLICIT_ONLY = ZE_BIT(0),
    ZE_COMMAND_QUEUE_FLAG_IN_ORDER = ZE_BIT(1),
    ZE_COMMAND_QUEUE_FLAG_COPY_OFFLOAD_HINT = ZE_BIT(2),
    ZE_COMMAND_QUEUE_FLAG_FORCE_UINT32 = 0x7fffffff
} ze_command_queue_flag_t;

typedef enum _ze_command_queue_mode_t {
    ZE_COMMAND_QUEUE_MODE_DEFAULT = 0,
    ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS = 1,
    ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS = 2,
    ZE_COMMAND_QUEUE_MODE_FORCE_UINT32 = 0x7fffffff
} ze_command_queue_mode_t;

typedef enum _ze_command_queue_priority_t {
    ZE_COMMAND_QUEUE_PRIORITY_NORMAL = 0,
    ZE_COMMAND_QUEUE_PRIORITY_LOW = 1,
    ZE_COMMAND_QUEUE_PRIORITY_HIGH = 2,
    ZE_COMMAND_QUEUE_PRIORITY_FORCE_UINT32 = 0x7fffffff
} ze_command_queue_priority_t;

typedef struct _ze_command_queue_desc_t {
    ze_structure_type_t stype;
    const void* pNext;
    uint32_t ordinal;
    uint32_t index;
    ze_command_queue_flags_t flags;
    ze_command_queue_mode_t mode;
    ze_command_queue_priority_t priority;
} ze_command_queue_desc_t;

typedef uint32_t ze_event_pool_flags_t;
typedef enum _ze_event_pool_flag_t {
    ZE_EVENT_POOL_FLAG_HOST_VISIBLE = ZE_BIT(0),
    ZE_EVENT_POOL_FLAG_IPC = ZE_BIT(1),
    ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP = ZE_BIT(2),
    ZE_EVENT_POOL_FLAG_KERNEL_MAPPED_TIMESTAMP = ZE_BIT(3),
    ZE_EVENT_POOL_FLAG_FORCE_UINT32 = 0x7fffffff
} ze_event_pool_flag_t;

typedef struct _ze_event_pool_desc_t {
    ze_structure_type_t stype;
    const void* pNext;
    ze_event_pool_flags_t flags;
    uint32_t count;
} ze_event_pool_desc_t;

typedef uint32_t ze_event_scope_flags_t;
typedef enum _ze_event_scope_flag_t {
    ZE_EVENT_SCOPE_FLAG_SUBDEVICE = ZE_BIT(0),
    ZE_EVENT_SCOPE_FLAG_DEVICE = ZE_BIT(1),
    ZE_EVENT_SCOPE_FLAG_HOST = ZE_BIT(2),
    ZE_EVENT_SCOPE_FLAG_FORCE_UINT32 = 0x7fffffff
} ze_event_scope_flag_t;

typedef struct _ze_event_desc_t {
    ze_structure_type_t stype;
    const void* pNext;
    uint32_t index;
    ze_event_scope_flags_t signal;
    ze_event_scope_flags_t wait;
} ze_event_desc_t;

typedef enum _ze_memory_access_attribute_t {
    ZE_MEMORY_ACCESS_ATTRIBUTE_NONE = 0,
    ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE = 1,
    ZE_MEMORY_ACCESS_ATTRIBUTE_READONLY = 2,
    ZE_MEMORY_ACCESS_ATTRIBUTE_FORCE_UINT32 = 0x7fffffff
} ze_memory_access_attribute_t;

typedef uint32_t ze_physical_mem_flags_t;
typedef enum _ze_physical_mem_flag_t {
    ZE_PHYSICAL_MEM_FLAG_ALLOCATE_ON_DEVICE = ZE_BIT(0),
    ZE_PHYSICAL_MEM_FLAG_ALLOCATE_ON_HOST = ZE_BIT(1),
    ZE_PHYSICAL_MEM_FLAG_FORCE_UINT32 = 0x7fffffff
} ze_physical_mem_flag_t;

typedef struct _ze_physical_mem_desc_t {
    ze_structure_type_t stype;
    const void* pNext;
    ze_physical_mem_flags_t flags;
    size_t size;
} ze_physical_mem_desc_t;

typedef uint32_t ze_device_mem_alloc_flags_t;
typedef struct _ze_device_mem_alloc_desc_t {
    ze_structure_type_t stype;
    const void* pNext;
    ze_device_mem_alloc_flags_t flags;
    uint32_t ordinal;
} ze_device_mem_alloc_desc_t;

typedef uint32_t ze_ipc_memory_flags_t;
typedef struct _ze_ipc_mem_handle_t {
    char data[ZE_MAX_IPC_HANDLE_SIZE];
} ze_ipc_mem_handle_t;

typedef struct _ze_pci_address_ext_t {
    uint32_t domain;
    uint32_t bus;
    uint32_t device;
    uint32_t function;
} ze_pci_address_ext_t;

typedef struct _ze_pci_speed_ext_t {
    int32_t genVersion;
    int32_t width;
    int64_t maxBandwidth;
} ze_pci_speed_ext_t;

typedef struct _ze_pci_ext_properties_t {
    ze_structure_type_t stype;
    void* pNext;
    ze_pci_address_ext_t address;
    ze_pci_speed_ext_t maxSpeed;
} ze_pci_ext_properties_t;

// Function prototypes used strictly for decltype(&zeFoo) with ZeDynLoader (never linked directly).
ze_result_t ZE_APICALL zeDriverGetProperties(ze_driver_handle_t hDriver, ze_driver_properties_t* pDriverProperties);
ze_result_t ZE_APICALL zeDeviceGetCommandQueueGroupProperties(
    ze_device_handle_t hDevice, uint32_t* pCount, ze_command_queue_group_properties_t* pCommandQueueGroupProperties);
ze_result_t ZE_APICALL zeDeviceCanAccessPeer(
    ze_device_handle_t hDevice, ze_device_handle_t hPeerDevice, ze_bool_t* value);
ze_result_t ZE_APICALL zeDevicePciGetPropertiesExt(
    ze_device_handle_t hDevice, ze_pci_ext_properties_t* pPciProperties);

ze_result_t ZE_APICALL zeCommandListCreateImmediate(
    ze_context_handle_t hContext, ze_device_handle_t hDevice,
    const ze_command_queue_desc_t* altdesc, ze_command_list_handle_t* phCommandList);
ze_result_t ZE_APICALL zeCommandListDestroy(ze_command_list_handle_t hCommandList);
ze_result_t ZE_APICALL zeCommandListHostSynchronize(ze_command_list_handle_t hCommandList, uint64_t timeout);
ze_result_t ZE_APICALL zeCommandListAppendMemoryCopy(
    ze_command_list_handle_t hCommandList, void* dstptr, const void* srcptr, size_t size,
    ze_event_handle_t hSignalEvent, uint32_t numWaitEvents, ze_event_handle_t* phWaitEvents);
ze_result_t ZE_APICALL zeCommandListAppendBarrier(
    ze_command_list_handle_t hCommandList, ze_event_handle_t hSignalEvent,
    uint32_t numWaitEvents, ze_event_handle_t* phWaitEvents);
ze_result_t ZE_APICALL zeCommandListAppendWaitOnEvents(
    ze_command_list_handle_t hCommandList, uint32_t numEvents, ze_event_handle_t* phEvents);

ze_result_t ZE_APICALL zeEventPoolCreate(
    ze_context_handle_t hContext, const ze_event_pool_desc_t* desc,
    uint32_t numDevices, ze_device_handle_t* phDevices, ze_event_pool_handle_t* phEventPool);
ze_result_t ZE_APICALL zeEventPoolDestroy(ze_event_pool_handle_t hEventPool);
ze_result_t ZE_APICALL zeEventCreate(
    ze_event_pool_handle_t hEventPool, const ze_event_desc_t* desc, ze_event_handle_t* phEvent);
ze_result_t ZE_APICALL zeEventDestroy(ze_event_handle_t hEvent);
ze_result_t ZE_APICALL zeEventQueryStatus(ze_event_handle_t hEvent);
ze_result_t ZE_APICALL zeEventHostReset(ze_event_handle_t hEvent);
ze_result_t ZE_APICALL zeEventHostSynchronize(ze_event_handle_t hEvent, uint64_t timeout);
ze_result_t ZE_APICALL zeEventHostSignal(ze_event_handle_t hEvent);

ze_result_t ZE_APICALL zeMemAllocDevice(
    ze_context_handle_t hContext, const ze_device_mem_alloc_desc_t* device_desc,
    size_t size, size_t alignment, ze_device_handle_t hDevice, void** pptr);
ze_result_t ZE_APICALL zeMemFree(
    ze_context_handle_t hContext, void* ptr);
ze_result_t ZE_APICALL zeMemGetAddressRange(
    ze_context_handle_t hContext, const void* ptr, void** pBase, size_t* pSize);
ze_result_t ZE_APICALL zeMemGetIpcHandle(
    ze_context_handle_t hContext, const void* ptr, ze_ipc_mem_handle_t* pIpcHandle);
ze_result_t ZE_APICALL zeMemOpenIpcHandle(
    ze_context_handle_t hContext, ze_device_handle_t hDevice,
    ze_ipc_mem_handle_t handle, ze_ipc_memory_flags_t flags, void** pptr);
ze_result_t ZE_APICALL zeMemCloseIpcHandle(ze_context_handle_t hContext, const void* ptr);
ze_result_t ZE_APICALL zeMemPutIpcHandle(ze_context_handle_t hContext, ze_ipc_mem_handle_t handle);

ze_result_t ZE_APICALL zeVirtualMemQueryPageSize(
    ze_context_handle_t hContext, ze_device_handle_t hDevice, size_t size, size_t* pagesize);
ze_result_t ZE_APICALL zeVirtualMemReserve(
    ze_context_handle_t hContext, const void* pStart, size_t size, void** pptr);
ze_result_t ZE_APICALL zeVirtualMemFree(
    ze_context_handle_t hContext, const void* ptr, size_t size);
ze_result_t ZE_APICALL zePhysicalMemCreate(
    ze_context_handle_t hContext, ze_device_handle_t hDevice,
    ze_physical_mem_desc_t* desc, ze_physical_mem_handle_t* phPhysicalMemory);
ze_result_t ZE_APICALL zePhysicalMemDestroy(
    ze_context_handle_t hContext, ze_physical_mem_handle_t hPhysicalMemory);
ze_result_t ZE_APICALL zeVirtualMemMap(
    ze_context_handle_t hContext, const void* ptr, size_t size,
    ze_physical_mem_handle_t hPhysicalMemory, size_t offset, ze_memory_access_attribute_t access);
ze_result_t ZE_APICALL zeVirtualMemUnmap(
    ze_context_handle_t hContext, const void* ptr, size_t size);
ze_result_t ZE_APICALL zeVirtualMemSetAccessAttribute(
    ze_context_handle_t hContext, const void* ptr, size_t size, ze_memory_access_attribute_t access);

#ifdef __cplusplus
}
#endif

#endif // __has_include(<level_zero/ze_api.h>)
