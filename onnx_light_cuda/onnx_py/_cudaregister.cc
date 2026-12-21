// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "ml_cuda_compute/runtime.h"
#include "onnx_light_cuda/kernels/kernel_registration.h"
#include "onnx_light_cuda/kernels/register_kernels.h"
#include "onnx_light_cuda/memory/cuda_arena.h"

#include "onnx_proto/onnx_helper.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace nb = nanobind;
namespace rt_ns = ONNX_LIGHT_NAMESPACE::core::runtime;
namespace sym_ns = ONNX_LIGHT_NAMESPACE::core::symbolic;

namespace {

using RegisteredKernelTuple =
    std::tuple<std::string, std::string, std::string, std::string, std::vector<std::string>,
               std::optional<std::int64_t>, std::optional<std::int64_t>>;

std::vector<RegisteredKernelTuple> RegisteredKernelsForPython() {
  std::vector<RegisteredKernelTuple> result;
  for (const onnx_light_cuda::KernelRegistration &record :
       onnx_light_cuda::CollectRegisteredKernels()) {
    std::vector<std::string> type_names;
    type_names.reserve(record.types.size());
    for (const auto &type : record.types) {
      type_names.emplace_back(ONNX_LIGHT_NAMESPACE::TensorProto::DataType_Name(type));
    }
    result.emplace_back(record.domain, record.op_type, sym_ns::DeviceName(record.device),
                        record.kernel_name, std::move(type_names), record.since_version,
                        record.until_version);
  }
  return result;
}

using DeviceBytes = nb::ndarray<std::uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cuda>;
// array_api makes nanobind return an object implementing __dlpack__.
using ExportedBytes =
    nb::ndarray<nb::array_api, std::uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cuda>;

using HostBytes = nb::ndarray<const std::uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using MutableHostBytes = nb::ndarray<std::uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <typename Arena> void AddHeldSize(nb::dict &stats, const Arena &arena) {
  if constexpr (requires { arena.HeldSize(); }) {
    stats["held_size"] = arena.HeldSize();
  }
}

} // namespace

NB_MODULE(_cudaregister, m) {
  m.doc() = "Python bindings for registering and inspecting onnx-light-cuda kernels.";

  m.def("device_count", &ml_cuda_compute::DeviceCount,
        "Returns the number of visible CUDA devices, 0 when none is available.");

  m.def("compiled_architectures", &ml_cuda_compute::CompiledArchitectures,
        "Returns the CUDA architectures the kernels were compiled for (sm_XX, compute_XX).");

  m.def(
      "synchronize", [](int device_index) { onnx_light_cuda::Synchronize(device_index); },
      nb::arg("device_index") = 0,
      "Waits for every operation queued on a CUDA device and reports asynchronous failures, "
      "including invalid data detected by kernels running on native CUDA arenas.");

  m.def(
      "register_all_kernels", []() { onnx_light_cuda::RegisterAllKernels(); },
      "Registers every onnx-light-cuda kernel into onnx-light's shared KernelDispatchTable "
      "for every visible CUDA device.");

  m.def("register_kernel_global", &onnx_light_cuda::RegisterKernelGlobal, nb::arg("domain"),
        nb::arg("op_type"), nb::arg("replace") = true,
        "Registers one onnx-light-cuda kernel in the process-wide dispatch table.");

  m.def("register_all_kernels_global", &onnx_light_cuda::RegisterAllKernelsGlobal,
        nb::arg("replace") = true,
        "Registers all onnx-light-cuda kernels in the process-wide dispatch table.");

  m.def("register_kernel_for_session", &onnx_light_cuda::RegisterKernelForSession,
        nb::arg("session"), nb::arg("domain"), nb::arg("op_type"), nb::arg("replace") = true,
        "Registers one onnx-light-cuda kernel on one GPU RuntimeContext.");

  m.def("register_all_kernels_for_session", &onnx_light_cuda::RegisterAllKernelsForSession,
        nb::arg("session"), nb::arg("replace") = true,
        "Registers all onnx-light-cuda kernels on one GPU RuntimeContext.");

  m.def(
      "registered_kernel_names", []() { return onnx_light_cuda::RegisteredKernelNames(); },
      "Returns the (op_type, kernel name) pairs of every onnx-light-cuda kernel.");

  m.def("registered_kernels", &RegisteredKernelsForPython,
        "Returns one (domain, op_type, device, kernel_name, types, since_version, "
        "until_version) tuple per onnx-light-cuda kernel registration for GPU0, collected "
        "without mutating onnx-light's shared KernelDispatchTable.");

  m.def(
      "used_kernel_names",
      [](const rt_ns::RuntimeContext &context) { return context.GetKernelUsage(); },
      nb::arg("context"), "Returns a snapshot of this context's recorded kernel names.");

  m.def(
      "clear_used_kernel_names", [](rt_ns::RuntimeContext &context) { context.ClearKernelUsage(); },
      nb::arg("context"), "Clears this context's kernel log.");

  m.def(
      "set_kernel_usage_recording",
      [](rt_ns::RuntimeContext &context, bool enabled) {
        context.set_kernel_usage_enabled(enabled);
      },
      nb::arg("context"), nb::arg("enabled"),
      "Enables or disables kernel usage recording on this context (disabled by default).");

  m.def(
      "make_native_runtime_context",
      [](int device_index, std::int64_t opset, bool allow_host_tensors, bool register_kernels,
         std::size_t retention_cap) {
        // onnx-light's Python RuntimeContext only accepts Python arenas, so the
        // context owning a native CudaArena is created here.
        const sym_ns::Device device = sym_ns::MakeGPUDevice(device_index);
        auto context = std::make_unique<rt_ns::RuntimeContext>(
            rt_ns::KernelContext(rt_ns::DefaultOpset(opset)),
            rt_ns::RuntimeContextOptions{
                .device = device,
                .device_arena = std::make_shared<onnx_light_cuda::CudaArena>(device, retention_cap),
                .allow_host_tensors = allow_host_tensors});
        if (register_kernels)
          onnx_light_cuda::RegisterAllKernelsForSession(*context, true);
        return context.release();
      },
      nb::arg("device_index"), nb::arg("opset"), nb::arg("allow_host_tensors"),
      nb::arg("register_kernels"), nb::arg("retention_cap") = 0, nb::rv_policy::take_ownership,
      "Creates a GPU RuntimeContext owning a native CudaArena, which allocates "
      "without Python callbacks.");

  m.def(
      "arena_statistics",
      [](const rt_ns::RuntimeContext &context) {
        const auto &arena = context.device_arena();
        if (!arena)
          throw std::invalid_argument("arena_statistics: the context has no DeviceArena.");
        nb::dict stats;
        stats["total_allocated_size"] = arena->TotalAllocatedSize();
        stats["peak_allocated_size"] = arena->PeakAllocatedSize();
        stats["reserved_size"] = arena->ReservedSize();
        AddHeldSize(stats, *arena);
        return stats;
      },
      nb::arg("context"), "Returns the memory statistics of the context's DeviceArena.");

  m.def("pool_cached_size", &ml_cuda_compute::PoolCachedBytes, nb::arg("device_index") = 0,
        "Returns the bytes CUDA's memory pool keeps cached on ``device_index``, ``0`` without "
        "a pool.");

  m.def(
      "allocate_buffer",
      [](std::size_t nbytes, int device_index) {
        using Allocation = ml_cuda_compute::DefaultStreamAllocation;
        auto *buffer = new Allocation(device_index, nbytes);
        nb::capsule owner(buffer, [](void *p) noexcept { delete static_cast<Allocation *>(p); });
        const std::size_t shape[1] = {nbytes};
        return ExportedBytes(buffer->data(), 1, shape, owner, nullptr, nb::dtype<std::uint8_t>(),
                             nb::device::cuda::value, device_index);
      },
      nb::arg("nbytes"), nb::arg("device_index") = 0,
      "Allocates nbytes bytes for the legacy default stream and returns them as a 1-D uint8 "
      "CUDA array implementing DLPack. The memory is released with the array.");

  m.def(
      "copy_buffer",
      [](DeviceBytes destination, DeviceBytes source, std::size_t nbytes) {
        if (nbytes > destination.size() || nbytes > source.size()) {
          throw std::invalid_argument("copy_buffer: nbytes exceeds a buffer size.");
        }
        if (destination.device_id() != source.device_id()) {
          throw std::invalid_argument("copy_buffer: buffers live on different devices.");
        }
        ml_cuda_compute::Copy(destination.device_id(), destination.data(), source.data(), nbytes,
                              ml_cuda_compute::CopyKind::kDeviceToDevice);
      },
      nb::arg("destination"), nb::arg("source"), nb::arg("nbytes"),
      "Copies nbytes bytes between two CUDA arrays on the same device.");

  m.def(
      "to_device",
      [](rt_ns::RuntimeContext &context, HostBytes data, std::int32_t data_type,
         std::vector<std::int64_t> shape, std::string name) {
        rt_ns::Tensor host =
            rt_ns::MakeOutputTensor(data_type, rt_ns::Shape(shape), data.size(), nullptr);
        if (host.size_bytes() != data.size()) {
          throw std::invalid_argument("to_device: data size does not match dtype and shape.");
        }
        if (data.size() != 0) {
          std::memcpy(host.mutable_bytes(), data.data(), data.size());
        }
        host.name = std::move(name);
        return onnx_light_cuda::CopyToDevice(context, host);
      },
      nb::arg("context"), nb::arg("data"), nb::arg("data_type"), nb::arg("shape"),
      nb::arg("name") = "",
      "Copies host bytes into a new tensor allocated from the context's DeviceArena.");

  m.def(
      "to_host",
      [](const rt_ns::Tensor &tensor, MutableHostBytes output) {
        if (output.size() != tensor.size_bytes()) {
          throw std::invalid_argument("to_host: output size does not match the tensor.");
        }
        if (!tensor.is_device_resident() || !sym_ns::IsGPU(tensor.device())) {
          throw std::invalid_argument("to_host: the tensor does not reside on a GPU.");
        }
        ml_cuda_compute::Copy(sym_ns::GPUIndex(tensor.device()), output.data(),
                              tensor.device_data(), tensor.size_bytes(),
                              ml_cuda_compute::CopyKind::kDeviceToHost);
        onnx_light_cuda::CheckDeviceErrors(sym_ns::GPUIndex(tensor.device()));
      },
      nb::arg("tensor"), nb::arg("output"),
      "Copies a GPU-resident tensor into a preallocated contiguous uint8 host array.");
}
