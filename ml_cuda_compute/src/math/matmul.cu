// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "kernel_common.cuh"
#include "ml_cuda_compute/math/matmul.h"
#include <cstdio>
#include <cublas_v2.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace ml_cuda_compute {
using namespace kernel_detail;
namespace {
void CheckBlas(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("cuBLAS: " + std::to_string(static_cast<int>(status)));
}
class BlasHandle {
public:
  explicit BlasHandle(int device) : device_(device) { CheckBlas(cublasCreate(&handle)); }
  ~BlasHandle() {
    int previous_device = -1;
    cudaError_t cuda_status = cudaGetDevice(&previous_device);
    if (cuda_status == cudaSuccess && previous_device != device_)
      cuda_status = cudaSetDevice(device_);
    if (cuda_status != cudaSuccess) {
      std::fprintf(stderr, "onnx-light-cuda: cuBLAS device selection failed: %s.\n",
                   cudaGetErrorString(cuda_status));
      return;
    }
    auto status = cublasDestroy(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
      std::fprintf(stderr, "onnx-light-cuda: cublasDestroy failed (%d).\n", int(status));
    if (previous_device != device_) {
      cuda_status = cudaSetDevice(previous_device);
      if (cuda_status != cudaSuccess)
        std::fprintf(stderr, "onnx-light-cuda: CUDA device restore failed: %s.\n",
                     cudaGetErrorString(cuda_status));
    }
  }
  cublasHandle_t handle{};

private:
  int device_;
};

cublasHandle_t GetBlasHandle() {
  int device = -1;
  detail::Check(cudaGetDevice(&device), "MatMul cudaGetDevice");
  thread_local std::unordered_map<int, std::unique_ptr<BlasHandle>> handles;
  auto &handle = handles[device];
  if (!handle)
    handle = std::make_unique<BlasHandle>(device);
  return handle->handle;
}

} // namespace

void MatMul(const void *a, const void *b, void *y, ScalarType type, int m, int n, int k,
            bool transpose_b, int batches) {
  if (!m || !n || !batches)
    return;
  if (!k) {
    detail::Check(
        cudaMemset(y, 0, std::size_t(m) * n * batches * (type == ScalarType::Float32 ? 4 : 2)),
        "MatMul zero");
    return;
  }
  cublasHandle_t handle = GetBlasHandle();
  float alpha = 1.f, beta = 0.f;
  cudaDataType_t dtype = type == ScalarType::Float16
                             ? CUDA_R_16F
                             : (type == ScalarType::BFloat16 ? CUDA_R_16BF : CUDA_R_32F);
  const auto op_b = transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  const int ldb = transpose_b ? k : n;
  if (batches == 1) {
    CheckBlas(cublasGemmEx(handle, op_b, CUBLAS_OP_N, n, m, k, &alpha, b, dtype, ldb, a, dtype, k,
                           &beta, y, dtype, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  } else {
    CheckBlas(cublasGemmStridedBatchedEx(handle, op_b, CUBLAS_OP_N, n, m, k, &alpha, b, dtype, ldb,
                                         int64_t(k) * n, a, dtype, k, int64_t(m) * k, &beta, y,
                                         dtype, n, int64_t(m) * n, batches, CUBLAS_COMPUTE_32F,
                                         CUBLAS_GEMM_DEFAULT));
  }
}

} // namespace ml_cuda_compute
