// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cuda_compute/math/abs.h"
#include "ml_cuda_compute/runtime.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <vector>

namespace {

constexpr int kDevice = 0;

class AbsKernelTest : public ::testing::Test {
protected:
  void SetUp() override {
    if (ml_cuda_compute::DeviceCount() == 0) {
      GTEST_SKIP() << "No CUDA device available.";
    }
  }
};

// Runs ``launch`` on a device copy of ``input`` and returns the result.
template <typename T>
std::vector<T> RunOnDevice(const std::vector<T> &input,
                           const std::function<void(const T *, T *, std::size_t)> &launch) {
  const std::size_t bytes = input.size() * sizeof(T);
  T *x = static_cast<T *>(ml_cuda_compute::Allocate(kDevice, bytes));
  T *y = static_cast<T *>(ml_cuda_compute::Allocate(kDevice, bytes));
  ml_cuda_compute::Copy(kDevice, x, input.data(), bytes, ml_cuda_compute::CopyKind::kHostToDevice);
  launch(x, y, input.size());
  ml_cuda_compute::Synchronize(kDevice);
  std::vector<T> output(input.size());
  ml_cuda_compute::Copy(kDevice, output.data(), y, bytes, ml_cuda_compute::CopyKind::kDeviceToHost);
  ml_cuda_compute::Free(kDevice, x);
  ml_cuda_compute::Free(kDevice, y);
  return output;
}

template <typename T> std::vector<T> Pattern(std::size_t n, const std::vector<T> &values) {
  std::vector<T> result(n);
  for (std::size_t i = 0; i < n; ++i) {
    result[i] = values[i % values.size()];
  }
  return result;
}

// Sizes cover empty input, a partial block and the grid-stride loop.
const std::vector<std::size_t> kSizes = {0, 1, 255, 257, 4096 * 256 + 3};

TEST_F(AbsKernelTest, Float32) {
  const float inf = std::numeric_limits<float>::infinity();
  for (std::size_t n : kSizes) {
    const auto input = Pattern<float>(n, {-1.0f, 2.5f, -0.0f, 0.0f, -inf, inf, -3.0e38f});
    const auto output = RunOnDevice<float>(input, [](const float *x, float *y, std::size_t m) {
      ml_cuda_compute::AbsFloat32(x, y, m);
    });
    for (std::size_t i = 0; i < n; ++i) {
      ASSERT_EQ(output[i], std::fabs(input[i])) << "at " << i;
      ASSERT_FALSE(std::signbit(output[i])) << "at " << i;
    }
  }
}

TEST_F(AbsKernelTest, Float32NaNClearsSign) {
  const auto input = Pattern<float>(7, {-std::numeric_limits<float>::quiet_NaN()});
  const auto output = RunOnDevice<float>(
      input, [](const float *x, float *y, std::size_t m) { ml_cuda_compute::AbsFloat32(x, y, m); });
  for (float value : output) {
    EXPECT_TRUE(std::isnan(value));
    EXPECT_FALSE(std::signbit(value));
  }
}

TEST_F(AbsKernelTest, Float64) {
  for (std::size_t n : kSizes) {
    const auto input = Pattern<double>(n, {-1.0, 0.001, -0.0, -1.0e300, 7.0});
    const auto output = RunOnDevice<double>(input, [](const double *x, double *y, std::size_t m) {
      ml_cuda_compute::AbsFloat64(x, y, m);
    });
    for (std::size_t i = 0; i < n; ++i) {
      ASSERT_EQ(output[i], std::fabs(input[i])) << "at " << i;
    }
  }
}

TEST_F(AbsKernelTest, Float16BitsClearSignBit) {
  const std::vector<std::uint16_t> bits = {0x8000, 0xbc00, 0x3c00, 0xfc00, 0x7c00,
                                           0xfe01, 0x8001, 0x0001, 0xffff};
  for (std::size_t n : kSizes) {
    const auto input = Pattern<std::uint16_t>(n, bits);
    const auto output = RunOnDevice<std::uint16_t>(
        input, [](const std::uint16_t *x, std::uint16_t *y, std::size_t m) {
          ml_cuda_compute::AbsFloat16Bits(x, y, m);
        });
    for (std::size_t i = 0; i < n; ++i) {
      ASSERT_EQ(output[i], input[i] & 0x7fffu) << "at " << i;
    }
  }
}

template <typename T> T ExpectedIntegerAbs(T value) {
  // NumPy semantics: the minimum value maps to itself.
  return value == std::numeric_limits<T>::min() ? value
                                                : static_cast<T>(value < 0 ? -value : value);
}

template <typename T>
void CheckInteger(const std::function<void(const T *, T *, std::size_t)> &launch) {
  const std::vector<T> values = {std::numeric_limits<T>::min(), static_cast<T>(-1), 0, 1,
                                 std::numeric_limits<T>::max(), static_cast<T>(-7)};
  for (std::size_t n : kSizes) {
    const auto input = Pattern<T>(n, values);
    const auto output = RunOnDevice<T>(input, launch);
    for (std::size_t i = 0; i < n; ++i) {
      ASSERT_EQ(output[i], ExpectedIntegerAbs(input[i])) << "at " << i;
    }
  }
}

TEST_F(AbsKernelTest, Int8) {
  CheckInteger<std::int8_t>([](const std::int8_t *x, std::int8_t *y, std::size_t m) {
    ml_cuda_compute::AbsInt8(x, y, m);
  });
}

TEST_F(AbsKernelTest, Int16) {
  CheckInteger<std::int16_t>([](const std::int16_t *x, std::int16_t *y, std::size_t m) {
    ml_cuda_compute::AbsInt16(x, y, m);
  });
}

TEST_F(AbsKernelTest, Int32) {
  CheckInteger<std::int32_t>([](const std::int32_t *x, std::int32_t *y, std::size_t m) {
    ml_cuda_compute::AbsInt32(x, y, m);
  });
}

TEST_F(AbsKernelTest, Int64) {
  CheckInteger<std::int64_t>([](const std::int64_t *x, std::int64_t *y, std::size_t m) {
    ml_cuda_compute::AbsInt64(x, y, m);
  });
}

TEST_F(AbsKernelTest, InPlace) {
  const std::vector<float> input = {-1.0f, -2.0f, 3.0f};
  const std::size_t bytes = input.size() * sizeof(float);
  auto *x = static_cast<float *>(ml_cuda_compute::Allocate(kDevice, bytes));
  ml_cuda_compute::Copy(kDevice, x, input.data(), bytes, ml_cuda_compute::CopyKind::kHostToDevice);
  ml_cuda_compute::AbsFloat32(x, x, input.size());
  std::vector<float> output(input.size());
  ml_cuda_compute::Copy(kDevice, output.data(), x, bytes, ml_cuda_compute::CopyKind::kDeviceToHost);
  ml_cuda_compute::Free(kDevice, x);
  EXPECT_EQ(output, (std::vector<float>{1.0f, 2.0f, 3.0f}));
}

} // namespace
