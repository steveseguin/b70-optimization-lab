#pragma once
#if !defined(_WIN32) || !defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)
#error "Use this upload path only in a Windows Xe-LPG build"
#endif

namespace b70::xe_lpg_muse {

// The Windows mapping has no release_pages equivalent. Read directly from
// the backing file to avoid retaining a second copy of every projection.
inline bool upload_rows(DeviceContext& device, const TensorInfo& t, const MappedFile* file,
                        int first, int count, std::vector<uint8_t>& stage, DevWeight& w) {
    if (!file || !file->data || !t.host_ptr || t.file_ptr != file || stage.empty()) return false;
    const size_t stride = ggml_row_bytes(t.type, t.ne[0]);
    if (!stride || first < 0 || count <= 0 || uint64_t(first) + count > t.ne[1] ||
        uint64_t(first) + count > t.nbytes / stride)
        throw std::invalid_argument("Muse: invalid Windows row range in " + t.name);
    const auto a = reinterpret_cast<uintptr_t>(t.host_ptr);
    const auto b = reinterpret_cast<uintptr_t>(file->data);
    if (a < b || a - b > file->size || t.nbytes > file->size - (a - b))
        throw std::invalid_argument("Muse: tensor exceeds file in " + t.name);
    w.type = t.type;
    w.K = int(t.ne[0]);
    w.N = count;
    w.n_experts = 1;
    w.row_bytes = stride;
    w.nbytes = w.expert_bytes = size_t(count) * stride;
    w.ptr = device.alloc_dev<uint8_t>(w.nbytes);
    const size_t offset = (a - b) + size_t(first) * stride;
    for (size_t i = 0; i < w.nbytes;) {
        const size_t n = std::min(stage.size(), w.nbytes - i);
        file->read_at(stage.data(), n, offset + i);
        device.q.memcpy(w.ptr + i, stage.data(), n);
        device.q.wait_and_throw();
        i += n;
    }
    return true;
}

} // namespace b70::xe_lpg_muse
