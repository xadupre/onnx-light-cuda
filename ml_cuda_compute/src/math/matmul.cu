// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "kernel_common.cuh"
#include "ml_cuda_compute/math/matmul.h"

#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>

#if __has_include(<cublasLt.h>)
#include <cublasLt.h>
#define ML_CUDA_COMPUTE_HAS_CUBLASLT 1
#else
// cuda4cpu emulates cuBLAS but not cuBLASLt.
#include <cublas_v2.h>
#define ML_CUDA_COMPUTE_HAS_CUBLASLT 0
#endif

namespace ml_cuda_compute {
using namespace kernel_detail;
namespace {

void CheckBlas(cublasStatus_t status, const char *operation) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string("cuBLAS ") + operation + ": " +
                             std::to_string(static_cast<int>(status)));
}

cudaDataType_t BlasType(ScalarType type) {
  return type == ScalarType::Float16 ? CUDA_R_16F
                                     : (type == ScalarType::BFloat16 ? CUDA_R_16BF : CUDA_R_32F);
}

void ZeroOutput(void *y, ScalarType type, int m, int n, int batches) {
  detail::Check(
      cudaMemset(y, 0, std::size_t(m) * n * batches * (type == ScalarType::Float32 ? 4 : 2)),
      "MatMul zero");
}

int CurrentDevice() {
  int device = -1;
  detail::Check(cudaGetDevice(&device), "MatMul cudaGetDevice");
  return device;
}

#if ML_CUDA_COMPUTE_HAS_CUBLASLT

constexpr std::size_t kMaxCachedPlans = 1024;

int Alignment(const void *data) {
  const auto address = reinterpret_cast<std::uintptr_t>(data);
  int alignment = 256;
  while (alignment > 1 && address % alignment)
    alignment /= 2;
  return alignment;
}

class LtHandle {
public:
  LtHandle() { CheckBlas(cublasLtCreate(&handle), "cublasLtCreate"); }
  ~LtHandle() {
    auto status = cublasLtDestroy(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
      std::fprintf(stderr, "onnx-light-cuda: cublasLtDestroy failed (%d).\n", int(status));
  }
  LtHandle(const LtHandle &) = delete;
  LtHandle &operator=(const LtHandle &) = delete;

  cublasLtHandle_t handle{};
};

struct Plan {
  Plan() = default;
  Plan(const Plan &) = delete;
  Plan &operator=(const Plan &) = delete;
  ~Plan() {
    for (auto layout : {a, b, y})
      if (layout)
        cublasLtMatrixLayoutDestroy(layout);
    if (op)
      cublasLtMatmulDescDestroy(op);
  }

  cublasLtHandle_t handle{};
  cublasLtMatmulDesc_t op{};
  cublasLtMatrixLayout_t a{}, b{}, y{};
  cublasLtMatmulAlgo_t algo{};
  std::size_t workspace = 0;
};

struct Preference {
  Preference() { CheckBlas(cublasLtMatmulPreferenceCreate(&value), "preference"); }
  ~Preference() { cublasLtMatmulPreferenceDestroy(value); }
  Preference(const Preference &) = delete;
  Preference &operator=(const Preference &) = delete;

  template <typename T> void Set(cublasLtMatmulPreferenceAttributes_t attribute, T data) {
    CheckBlas(cublasLtMatmulPreferenceSetAttribute(value, attribute, &data, sizeof(data)),
              "preference attribute");
  }

  cublasLtMatmulPreference_t value{};
};

cublasLtMatrixLayout_t Layout(cudaDataType_t type, int rows, int columns, int batches,
                              int64_t stride) {
  cublasLtMatrixLayout_t layout{};
  CheckBlas(cublasLtMatrixLayoutCreate(&layout, type, rows, columns, rows), "matrix layout");
  if (batches > 1) {
    cublasStatus_t status = cublasLtMatrixLayoutSetAttribute(
        layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batches, sizeof(batches));
    if (status == CUBLAS_STATUS_SUCCESS)
      status = cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                &stride, sizeof(stride));
    if (status != CUBLAS_STATUS_SUCCESS) {
      cublasLtMatrixLayoutDestroy(layout);
      CheckBlas(status, "batched layout");
    }
  }
  return layout;
}

const Plan &GetPlan(const void *a, const void *b, const void *y, ScalarType type, int m, int n,
                    int k, bool transpose_b, int batches) {
  using Key = std::tuple<int, int, int, int, int, bool, int, int, int, int>;
  thread_local std::unordered_map<int, std::unique_ptr<LtHandle>> handles;
  thread_local std::map<Key, std::unique_ptr<Plan>> plans;
  const int device = CurrentDevice();
  const int align_a = Alignment(a), align_b = Alignment(b), align_y = Alignment(y);
  const Key key{device, static_cast<int>(type), m, n, k, transpose_b, batches, align_a, align_b,
                align_y};
  if (auto found = plans.find(key); found != plans.end())
    return *found->second;
  if (plans.size() >= kMaxCachedPlans)
    plans.clear();
  auto &handle = handles[device];
  if (!handle)
    handle = std::make_unique<LtHandle>();

  // Row-major y = a @ op(b) is column-major y^T = op(b)^T @ a^T, so cuBLASLt's
  // first operand is b and its second operand is a.
  auto plan = std::make_unique<Plan>();
  plan->handle = handle->handle;
  const cudaDataType_t dtype = BlasType(type);
  CheckBlas(cublasLtMatmulDescCreate(&plan->op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "matmul desc");
  const cublasOperation_t op_b = transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  CheckBlas(
      cublasLtMatmulDescSetAttribute(plan->op, CUBLASLT_MATMUL_DESC_TRANSA, &op_b, sizeof(op_b)),
      "transpose attribute");
  plan->a = Layout(dtype, transpose_b ? k : n, transpose_b ? n : k, batches, int64_t(k) * n);
  plan->b = Layout(dtype, k, m, batches, int64_t(m) * k);
  plan->y = Layout(dtype, n, m, batches, int64_t(m) * n);

  Preference preference;
  preference.Set(CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, kMaxMatMulWorkspaceBytes);
  preference.Set(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, uint32_t(align_b));
  preference.Set(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, uint32_t(align_a));
  preference.Set(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, uint32_t(align_y));
  preference.Set(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, uint32_t(align_y));
  cublasLtMatmulHeuristicResult_t result{};
  int count = 0;
  CheckBlas(cublasLtMatmulAlgoGetHeuristic(plan->handle, plan->op, plan->a, plan->b, plan->y,
                                           plan->y, preference.value, 1, &result, &count),
            "heuristic");
  if (count == 0)
    throw std::runtime_error("cuBLASLt found no MatMul algorithm.");
  plan->algo = result.algo;
  plan->workspace = result.workspaceSize;
  return *plans.emplace(key, std::move(plan)).first->second;
}

#else

class BlasHandle {
public:
  explicit BlasHandle(int device) : device_(device) {
    CheckBlas(cublasCreate(&handle), "cublasCreate");
  }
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
  const int device = CurrentDevice();
  thread_local std::unordered_map<int, std::unique_ptr<BlasHandle>> handles;
  auto &handle = handles[device];
  if (!handle)
    handle = std::make_unique<BlasHandle>(device);
  return handle->handle;
}

#endif

} // namespace

std::size_t MatMulWorkspaceSize(const void *a, const void *b, const void *y, ScalarType type, int m,
                                int n, int k, bool transpose_b, int batches) {
  if (!m || !n || !k || !batches)
    return 0;
#if ML_CUDA_COMPUTE_HAS_CUBLASLT
  return GetPlan(a, b, y, type, m, n, k, transpose_b, batches).workspace;
#else
  return 0;
#endif
}

void MatMul(const void *a, const void *b, void *y, ScalarType type, int m, int n, int k,
            bool transpose_b, int batches, void *workspace, std::size_t workspace_bytes) {
  if (!m || !n || !batches)
    return;
  if (!k) {
    ZeroOutput(y, type, m, n, batches);
    return;
  }
  float alpha = 1.f, beta = 0.f;
#if ML_CUDA_COMPUTE_HAS_CUBLASLT
  const Plan &plan = GetPlan(a, b, y, type, m, n, k, transpose_b, batches);
  if (plan.workspace && (!workspace || workspace_bytes < plan.workspace))
    throw std::invalid_argument("MatMul workspace is smaller than MatMulWorkspaceSize.");
  CheckBlas(cublasLtMatmul(plan.handle, plan.op, &alpha, b, plan.a, a, plan.b, &beta, y, plan.y, y,
                           plan.y, &plan.algo, workspace, plan.workspace, nullptr),
            "cublasLtMatmul");
#else
  (void)workspace;
  (void)workspace_bytes;
  cublasHandle_t handle = GetBlasHandle();
  const cudaDataType_t dtype = BlasType(type);
  const auto op_b = transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  const int ldb = transpose_b ? k : n;
  if (batches == 1) {
    CheckBlas(cublasGemmEx(handle, op_b, CUBLAS_OP_N, n, m, k, &alpha, b, dtype, ldb, a, dtype, k,
                           &beta, y, dtype, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
              "cublasGemmEx");
  } else {
    CheckBlas(cublasGemmStridedBatchedEx(handle, op_b, CUBLAS_OP_N, n, m, k, &alpha, b, dtype, ldb,
                                         int64_t(k) * n, a, dtype, k, int64_t(m) * k, &beta, y,
                                         dtype, n, int64_t(m) * n, batches, CUBLAS_COMPUTE_32F,
                                         CUBLAS_GEMM_DEFAULT),
              "cublasGemmStridedBatchedEx");
  }
#endif
}

} // namespace ml_cuda_compute
