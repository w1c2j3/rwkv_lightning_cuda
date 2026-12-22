#pragma once

#include "rwkv/runtime/rwkv7_fast_v4_common.hpp"

namespace rwkv7_server::modeling {

using rwkv7_fast_v4::check_cuda;

// Page-locked host staging buffer shared by weight loading, async device-copy
// descriptors, MTP token transfers, and forward metadata uploads.
struct PinnedHostBuffer {
  std::uint8_t* p = nullptr;
  std::size_t n = 0;

  PinnedHostBuffer() = default;
  PinnedHostBuffer(const PinnedHostBuffer&) = delete;
  PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;
  ~PinnedHostBuffer() { release(); }

  void release() {
    if (p) rwkv_gpu::check_cleanup(cudaFreeHost(p), "cudaFreeHost");
    p = nullptr;
    n = 0;
  }

  void resize(std::size_t bytes) {
    if (bytes <= n) return;
    if (p) {
      check_cuda(cudaFreeHost(p), "free pinned host buffer");
      p = nullptr;
      n = 0;
    }
    check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&p), bytes, cudaHostAllocPortable),
               "alloc pinned host buffer");
    n = bytes;
  }
};

}  // namespace rwkv7_server::modeling
