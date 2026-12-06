// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cuda_compute/math/rms_normalization.h"
#include "ml_cuda_compute/runtime.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>

namespace {

constexpr int kDevice = 0;

struct DeviceFree {
  void operator()(void *ptr) const { ml_cuda_compute::Free(kDevice, ptr); }
};

using DeviceBuffer = std::unique_ptr<float, DeviceFree>;
using ml_cuda_compute::CopyKind;

DeviceBuffer AllocateFloats(std::size_t count) {
  return DeviceBuffer(
      static_cast<float *>(ml_cuda_compute::Allocate(kDevice, count * sizeof(float))));
}

template <std::size_t N> DeviceBuffer Upload(const std::array<float, N> &values) {
  auto buffer = AllocateFloats(N);
  ml_cuda_compute::Copy(kDevice, buffer.get(), values.data(), N * sizeof(float),
                        CopyKind::kHostToDevice);
  return buffer;
}

template <std::size_t N> std::array<float, N> Download(const DeviceBuffer &buffer) {
  std::array<float, N> values;
  ml_cuda_compute::Copy(kDevice, values.data(), buffer.get(), N * sizeof(float),
                        CopyKind::kDeviceToHost);
  return values;
}

TEST(RMSNormalization, FusedResidualMatchesHostReference) {
  if (ml_cuda_compute::DeviceCount() == 0) {
    GTEST_SKIP() << "No CUDA device available.";
  }

  constexpr std::size_t rows = 3;
  constexpr std::size_t width = 257; // Some threads must accumulate more than one element.
  constexpr std::size_t size = rows * width;
  constexpr float epsilon = 1e-4f;
  std::array<float, size> x, skip;
  std::array<float, width> scale, bias;
  for (std::size_t d = 0; d < width; ++d) {
    scale[d] = 0.5f + static_cast<float>(d % 13) / 16;
    bias[d] = static_cast<float>(static_cast<int>(d % 7) - 3) / 16;
    for (std::size_t r = 0; r < rows; ++r) {
      const auto i = r * width + d;
      x[i] = static_cast<float>(static_cast<int>(i % 23) - 11) / (8 * (r + 1));
      skip[i] = static_cast<float>(static_cast<int>(i % 11) - 5) / 8;
    }
  }

  const auto dx = Upload(x);
  const auto dscale = Upload(scale);
  const auto dskip = Upload(skip);
  const auto dbias = Upload(bias);
  const auto dy = AllocateFloats(size);
  const auto dsum = AllocateFloats(size);
  const auto dmean = AllocateFloats(rows);
  const auto dinv = AllocateFloats(rows);
  ml_cuda_compute::RMSNormalization(dx.get(), dscale.get(), dskip.get(), dbias.get(), dy.get(),
                                    dsum.get(), dmean.get(), dinv.get(),
                                    ml_cuda_compute::ScalarType::Float32, rows, width, epsilon);
  ml_cuda_compute::Synchronize(kDevice);

  const auto y = Download<size>(dy);
  const auto sum = Download<size>(dsum);
  const auto mean = Download<rows>(dmean);
  const auto inv = Download<rows>(dinv);
  for (std::size_t r = 0; r < rows; ++r) {
    SCOPED_TRACE(r);
    std::array<double, width> residual;
    double total = 0;
    for (std::size_t d = 0; d < width; ++d) {
      const auto i = r * width + d;
      residual[d] = static_cast<double>(x[i]) + skip[i] + bias[d];
      total += residual[d] * residual[d];
    }
    const double expected_inv = 1 / std::sqrt(total / width + epsilon);
    EXPECT_EQ(mean[r], 0);
    EXPECT_NEAR(inv[r], expected_inv, 2e-6);
    for (std::size_t d = 0; d < width; ++d) {
      SCOPED_TRACE(d);
      const auto i = r * width + d;
      EXPECT_NEAR(sum[i], residual[d], 2e-7);
      EXPECT_NEAR(y[i], residual[d] * expected_inv * scale[d], 2e-6);
    }
  }
}

} // namespace
