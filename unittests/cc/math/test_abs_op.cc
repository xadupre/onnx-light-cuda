// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Runs on the host: no GPU is needed.

#include "ml_cuda_compute/math/abs_op.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>

namespace {

using ml_cuda_compute::AbsValue;

TEST(AbsOp, Float32) {
  const float inf = std::numeric_limits<float>::infinity();
  EXPECT_EQ(AbsValue(-1.5f), 1.5f);
  EXPECT_EQ(AbsValue(2.0f), 2.0f);
  EXPECT_EQ(AbsValue(-inf), inf);
  EXPECT_EQ(AbsValue(-std::numeric_limits<float>::denorm_min()),
            std::numeric_limits<float>::denorm_min());
  EXPECT_FALSE(std::signbit(AbsValue(-0.0f)));
  const float nan = AbsValue(-std::numeric_limits<float>::quiet_NaN());
  EXPECT_TRUE(std::isnan(nan));
  EXPECT_FALSE(std::signbit(nan));
}

TEST(AbsOp, Float64) {
  EXPECT_EQ(AbsValue(-1.0e300), 1.0e300);
  EXPECT_EQ(AbsValue(-std::numeric_limits<double>::lowest()), std::numeric_limits<double>::max());
  EXPECT_FALSE(std::signbit(AbsValue(-0.0)));
}

TEST(AbsOp, Float16AndBFloat16Bits) {
  // float16: -1, -inf, -NaN, -0 ; bfloat16: -1, -inf.
  EXPECT_EQ(AbsValue<std::uint16_t>(0xbc00), 0x3c00);
  EXPECT_EQ(AbsValue<std::uint16_t>(0xfc00), 0x7c00);
  EXPECT_EQ(AbsValue<std::uint16_t>(0xfe01), 0x7e01);
  EXPECT_EQ(AbsValue<std::uint16_t>(0x8000), 0x0000);
  EXPECT_EQ(AbsValue<std::uint16_t>(0xbf80), 0x3f80);
  EXPECT_EQ(AbsValue<std::uint16_t>(0xff80), 0x7f80);
  EXPECT_EQ(AbsValue<std::uint16_t>(0x3c00), 0x3c00);
}

template <typename T> void CheckSignedInteger() {
  constexpr T kMin = std::numeric_limits<T>::min();
  constexpr T kMax = std::numeric_limits<T>::max();
  EXPECT_EQ(AbsValue<T>(kMin), kMin);
  EXPECT_EQ(AbsValue<T>(static_cast<T>(kMin + 1)), kMax);
  EXPECT_EQ(AbsValue<T>(kMax), kMax);
  EXPECT_EQ(AbsValue<T>(static_cast<T>(-1)), static_cast<T>(1));
  EXPECT_EQ(AbsValue<T>(0), static_cast<T>(0));
}

TEST(AbsOp, Int8) { CheckSignedInteger<std::int8_t>(); }
TEST(AbsOp, Int16) { CheckSignedInteger<std::int16_t>(); }
TEST(AbsOp, Int32) { CheckSignedInteger<std::int32_t>(); }
TEST(AbsOp, Int64) { CheckSignedInteger<std::int64_t>(); }

} // namespace
