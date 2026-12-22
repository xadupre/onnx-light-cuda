// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace ml_cuda_compute {

/// Opaque CUDA stream handle (``cudaStream_t``). ``nullptr`` selects the
/// legacy default stream, which orders work with every other blocking stream.
using Stream = void *;

/// Direction of a :cpp:func:`Copy`.
enum class CopyKind {
  kHostToDevice,
  kDeviceToHost,
  kDeviceToDevice,
};

/// Returns the number of visible CUDA devices, or ``0`` when no driver or
/// device is available. Never throws.
int DeviceCount() noexcept;

/// Returns the CUDA architectures this library was compiled for, as nvcc code
/// names: ``sm_XX`` for machine code, ``compute_XX`` for PTX the driver can
/// compile for newer GPUs, e.g. ``{"sm_89", "sm_90", "sm_120", "compute_120"}``.
/// Never touches the driver.
std::vector<std::string> CompiledArchitectures();

/// Selects the current CUDA device of the calling thread.
/// @throws std::runtime_error on failure.
void SetDevice(int device_index);

/// Requires a pointer to CUDA device memory on ``device_index``.
/// @throws std::invalid_argument for null pointers or memory of the wrong type or device.
/// @throws std::runtime_error on CUDA runtime failure.
void RequireDevicePointer(int device_index, const void *data);

/// Allocates ``bytes`` bytes on ``device_index``. Zero-byte requests return
/// ``nullptr`` without calling the driver.
/// @throws std::runtime_error on failure.
void *Allocate(int device_index, std::size_t bytes);

/// Releases memory returned by :cpp:func:`Allocate`. Errors are reported on
/// ``stderr`` because this is called from destructors.
void Free(int device_index, void *data) noexcept;

/// Returns the bytes the memory pool of ``device_index`` keeps cached: memory
/// reserved from the device but not handed out to any allocation. The pool is
/// shared by every allocation on the device. Returns ``0`` when the device has
/// no memory pool or the query fails. Never throws.
std::size_t PoolCachedBytes(int device_index) noexcept;

/// Owns memory ordered on the legacy default stream. Uses the CUDA device's
/// memory pool when supported, otherwise uses synchronous allocation and free.
class DefaultStreamAllocation {
public:
  DefaultStreamAllocation(int device_index, std::size_t bytes);
  ~DefaultStreamAllocation();

  DefaultStreamAllocation(const DefaultStreamAllocation &) = delete;
  DefaultStreamAllocation &operator=(const DefaultStreamAllocation &) = delete;

  void *data() const noexcept { return data_; }

private:
  int device_index_;
  bool pooled_ = false;
  void *data_ = nullptr;
};

/// Copies ``bytes`` bytes synchronously with respect to the host.
/// For nonzero copies, each device operand must be CUDA memory on ``device_index``.
/// @throws std::invalid_argument for an invalid device operand.
/// @throws std::runtime_error on failure.
void Copy(int device_index, void *destination, const void *source, std::size_t bytes,
          CopyKind kind);

/// Zeroes ``bytes`` bytes of device memory, ordered on the legacy default stream
/// without waiting for it.
/// @throws std::runtime_error on failure.
void ZeroAsync(int device_index, void *data, std::size_t bytes);

/// Blocks until every operation queued on ``device_index`` completes and
/// reports any asynchronous kernel failure.
/// @throws std::runtime_error on failure.
void Synchronize(int device_index);

} // namespace ml_cuda_compute
