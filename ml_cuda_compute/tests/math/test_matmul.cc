// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cuda_compute/math/matmul.h"
#include "ml_cuda_compute/runtime.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {

constexpr int kDevice = 0;
using ml_cuda_compute::CopyKind;
using ml_cuda_compute::ScalarType;

struct DeviceFree {
  void operator()(void *ptr) const { ml_cuda_compute::Free(kDevice, ptr); }
};
using DeviceBuffer = std::unique_ptr<float, DeviceFree>;

// Small integers keep every FP32 product and sum exact, whatever the reduction order.
std::vector<float> Values(std::size_t count, int seed) {
  std::vector<float> values(count);
  for (std::size_t i = 0; i < count; ++i)
    values[i] = static_cast<float>(static_cast<int>((i * 7 + seed * 3) % 5) - 2);
  return values;
}

DeviceBuffer Upload(const std::vector<float> &values, std::size_t padding = 0) {
  DeviceBuffer buffer(static_cast<float *>(
      ml_cuda_compute::Allocate(kDevice, (values.size() + padding) * sizeof(float))));
  ml_cuda_compute::Copy(kDevice, buffer.get() + padding, values.data(),
                        values.size() * sizeof(float), CopyKind::kHostToDevice);
  return buffer;
}

std::vector<float> Reference(const std::vector<float> &a, const std::vector<float> &b, int m, int n,
                             int k, bool transpose_b, int batches) {
  std::vector<float> y(std::size_t(batches) * m * n);
  for (int i = 0; i < batches; ++i)
    for (int r = 0; r < m; ++r)
      for (int c = 0; c < n; ++c) {
        float sum = 0;
        for (int d = 0; d < k; ++d)
          sum += a[(std::size_t(i) * m + r) * k + d] *
                 b[std::size_t(i) * k * n + (transpose_b ? c * k + d : d * n + c)];
        y[(std::size_t(i) * m + r) * n + c] = sum;
      }
  return y;
}

class MatMul : public ::testing::Test {
protected:
  void SetUp() override {
    if (ml_cuda_compute::DeviceCount() == 0)
      GTEST_SKIP() << "No CUDA device available.";
    ml_cuda_compute::SetDevice(kDevice);
  }

  // Runs with exactly the workspace MatMulWorkspaceSize asks for.
  void Check(int m, int n, int k, bool transpose_b, int batches, std::size_t offset = 0) {
    const auto a = Values(std::size_t(batches) * m * k, 1);
    const auto b = Values(std::size_t(batches) * k * n, 2);
    const auto da = Upload(a, offset), db = Upload(b);
    const auto dy = Upload(std::vector<float>(std::size_t(batches) * m * n));
    const float *pa = da.get() + offset;
    const std::size_t bytes = ml_cuda_compute::MatMulWorkspaceSize(
        pa, db.get(), dy.get(), ScalarType::Float32, m, n, k, transpose_b, batches);
    EXPECT_LE(bytes, ml_cuda_compute::kMaxMatMulWorkspaceBytes);
    DeviceBuffer workspace(static_cast<float *>(ml_cuda_compute::Allocate(kDevice, bytes)));
    if (bytes) {
      EXPECT_THROW(ml_cuda_compute::MatMul(pa, db.get(), dy.get(), ScalarType::Float32, m, n, k,
                                           transpose_b, batches, workspace.get(), bytes - 1),
                   std::invalid_argument);
    }
    ml_cuda_compute::MatMul(pa, db.get(), dy.get(), ScalarType::Float32, m, n, k, transpose_b,
                            batches, workspace.get(), bytes);
    std::vector<float> y(std::size_t(batches) * m * n);
    ml_cuda_compute::Copy(kDevice, y.data(), dy.get(), y.size() * sizeof(float),
                          CopyKind::kDeviceToHost);
    EXPECT_EQ(y, Reference(a, b, m, n, k, transpose_b, batches));
  }
};

TEST_F(MatMul, PlainAndTransposedWeights) {
  Check(5, 7, 3, false, 1);
  Check(5, 7, 3, true, 1);
}

TEST_F(MatMul, StridedBatches) {
  Check(4, 6, 8, false, 3);
  Check(4, 6, 8, true, 3);
}

TEST_F(MatMul, UnalignedOperand) { Check(3, 4, 5, false, 1, /*offset=*/1); }

TEST_F(MatMul, LongContractionWithCallerWorkspace) { Check(1, 32, 1 << 16, false, 1); }

} // namespace
