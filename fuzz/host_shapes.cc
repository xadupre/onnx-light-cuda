// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "ml_cuda_compute/src/launch_geometry.h"
#include "ml_cuda_compute/src/offset.h"
#include "onnx_light_cuda/kernels/transformer/shape_validation.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
namespace host = onnx_light_cuda::transformer;
namespace grid = ml_cuda_compute::kernel_detail;
using Shape = std::vector<int64_t>;
using Wide = __int128;
constexpr auto kMax = std::numeric_limits<int64_t>::max();
constexpr auto kMin = std::numeric_limits<int64_t>::min();
constexpr size_t kMaxLayoutRank = 16;

void Check(bool ok) {
  if (!ok)
    std::abort();
}

class Input {
public:
  explicit Input(std::span<const uint8_t> bytes) : bytes_(bytes) {}
  uint8_t Byte() {
    if (bytes_.empty())
      return 0;
    const auto value = bytes_.front();
    bytes_ = bytes_.subspan(1);
    return value;
  }
  uint8_t Selector() {
    const auto b = Byte();
    return b >= '0' && b <= '9' ? b - '0' : b;
  }
  int64_t Dim() {
    const auto b = Byte();
    if (b >= '0' && b <= '9')
      return b - '0';
    switch (b) {
    case 'M':
      return kMax;
    case 'm':
      return kMin;
    case 'N':
      return -1;
    case 'W':
      return kMax / 8;
    case 'G':
      return int64_t{32} * 2147483647;
    case 'g':
      return 32 * 65535;
    case 'Q':
      return int64_t{32} * 2147483647 + 1;
    case 'q':
      return 32 * 65535 + 1;
    case '?': {
      uint64_t bits = 0;
      for (int i = 0; i < 8; ++i)
        bits = bits * 256 + Byte();
      return std::bit_cast<int64_t>(bits);
    }
    default:
      return b;
    }
  }
  Shape Dims() {
    Shape result(Selector() % (kMaxLayoutRank + 2));
    for (auto &dim : result)
      dim = Dim();
    return result;
  }

private:
  std::span<const uint8_t> bytes_;
};

template <typename F> void Expect(bool valid, F run) {
  try {
    run();
    Check(valid);
  } catch (const std::invalid_argument &) {
    Check(!valid);
  }
}

std::optional<int64_t> CountReference(const Shape &shape) {
  if (std::ranges::any_of(shape, [](int64_t dim) { return dim < 0; }))
    return {};
  if (std::ranges::find(shape, 0) != shape.end())
    return 0;
  Wide total = 1;
  for (const auto dim : shape) {
    total *= dim;
    if (total > kMax)
      return {};
  }
  return static_cast<int64_t>(total);
}

void CheckBuffer(const Shape &shape, size_t width) {
  const auto expected = CountReference(shape);
  Expect(expected.has_value(), [&] { Check(host::Count(shape) == expected); });
  if (!expected)
    return;
  const Wide bytes = Wide(*expected) * width;
  const bool addressable = bytes <= std::numeric_limits<std::ptrdiff_t>::max();
  Expect(width && addressable, [&] { Check(host::FixedWidthBytes(*expected, width) == bytes); });
  if (bytes <= std::numeric_limits<size_t>::max())
    Expect(addressable,
           [&] { Check(host::AddressableBytes(static_cast<size_t>(bytes)) == bytes); });
}

void CheckGrids(int64_t n, uint64_t x, uint64_t y) {
  const auto unsigned_n = static_cast<uint64_t>(n);
  const Wide blocks = (Wide(unsigned_n) + 255) / 256;
  Check(grid::Blocks(unsigned_n) == std::min<Wide>(4096, blocks));
  Expect(n >= 0, [&] { Check(grid::Blocks(n) == std::min<Wide>(4096, blocks)); });
  const Wide gx = (Wide(x) + 31) / 32, gy = (Wide(y) + 31) / 32;
  const auto tile = grid::TiledTransposeGrid(x, y);
  if (gx && gy && gx <= 2147483647 && gy <= 65535)
    Check(tile.x == gx && tile.y == gy);
  else
    Check(!tile.x && !tile.y);
}

void CheckLayout(const Shape &source, const Shape &dest, const ml_cuda_compute::BroadcastLayout &l,
                 const Shape &axes, uint64_t sample) {
  Check(static_cast<size_t>(l.rank) == dest.size());
  Check(std::equal(dest.begin(), dest.end(), l.dims));
  const int64_t n = *CountReference(dest);
  if (!n)
    return;
  const int64_t index = sample % static_cast<uint64_t>(n);
  int64_t flat = index;
  Shape coords(source.size(), 0);
  for (size_t d = dest.size(); d-- > 0;) {
    const int64_t coord = flat % dest[d];
    flat /= dest[d];
    if (axes[d] >= 0 && source[axes[d]] != 1)
      coords[axes[d]] = coord;
  }
  Wide reference = 0;
  for (size_t d = 0; d < source.size(); ++d)
    reference = reference * source[d] + coords[d];
  Check(reference >= 0 && reference < *CountReference(source));
  Check(grid::Offset(index, l) == reference);
}

void CheckBroadcast(const Shape &a, const Shape &b, uint64_t sample) {
  Shape dest(std::max(a.size(), b.size())), ax(dest.size()), bx(dest.size());
  bool compatible = true;
  for (size_t i = 0; i < dest.size(); ++i) {
    ax[i] = int64_t(i + a.size()) - int64_t(dest.size());
    bx[i] = int64_t(i + b.size()) - int64_t(dest.size());
    const int64_t x = ax[i] < 0 ? 1 : a[ax[i]], y = bx[i] < 0 ? 1 : b[bx[i]];
    compatible &= x >= 0 && y >= 0 && (x == y || x == 1 || y == 1);
    dest[i] = y == 1 ? x : y;
  }
  const bool valid = compatible && CountReference(dest).has_value();
  Expect(valid, [&] { Check(host::Broadcast(a, b) == dest); });
  if (valid) {
    Expect(dest.size() <= kMaxLayoutRank,
           [&] { CheckLayout(a, dest, host::Layout(a, dest), ax, sample); });
    Expect(dest.size() <= kMaxLayoutRank,
           [&] { CheckLayout(b, dest, host::Layout(b, dest), bx, sample); });
  }
}

void CheckLayoutInput(const Shape &source, const Shape &dest, uint64_t sample) {
  bool valid = source.size() <= dest.size() && dest.size() <= kMaxLayoutRank &&
               CountReference(dest).has_value();
  Shape axes(dest.size());
  for (size_t d = 0; d < dest.size(); ++d) {
    const auto axis = int64_t(d + source.size()) - int64_t(dest.size());
    axes[d] = axis;
    if (axis >= 0)
      valid &= source[axis] == 1 || source[axis] == dest[d];
  }
  Expect(valid, [&] { CheckLayout(source, dest, host::Layout(source, dest), axes, sample); });
}

void CheckTranspose(const Shape &shape, const Shape &perm, uint64_t sample) {
  auto sorted = perm;
  std::ranges::sort(sorted);
  bool valid = sorted.size() == shape.size() && sorted.size() <= kMaxLayoutRank &&
               CountReference(shape).has_value();
  for (size_t i = 0; i < sorted.size(); ++i)
    valid &= sorted[i] == static_cast<int64_t>(i);
  Expect(valid, [&] {
    const auto layout = host::TransposeLayout(shape, perm);
    Check(valid);
    Shape dest;
    for (auto axis : perm)
      dest.push_back(shape[axis]);
    CheckLayout(shape, dest, layout, perm, sample);
  });
}

void CheckTile(const Shape &shape, const Shape &repeats) {
  bool valid = repeats.size() == shape.size();
  Shape dest;
  for (size_t i = 0; i < std::min(shape.size(), repeats.size()); ++i) {
    const Wide dim = Wide(shape[i]) * repeats[i];
    valid &= shape[i] >= 0 && repeats[i] >= 0 && dim >= 0 && dim <= kMax;
    dest.push_back(dim >= 0 && dim <= kMax ? static_cast<int64_t>(dim) : 0);
  }
  Expect(valid && CountReference(dest).has_value(),
         [&] { Check(host::TileShape(shape, repeats) == dest); });
}

void CheckRange(int64_t start, int64_t limit, int64_t delta) {
  const Wide distance = delta < 0 ? Wide(start) - limit : Wide(limit) - start;
  const Wide step = delta < 0 ? -Wide(delta) : Wide(delta);
  const Wide count = step && distance > 0 ? (distance + step - 1) / step : 0;
  Expect(step && count <= kMax, [&] { Check(host::RangeCount(start, limit, delta) == count); });
  if (step && count <= kMax)
    CheckBuffer({static_cast<int64_t>(count)}, 8);
}
} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  Input in({data, size});
  switch (in.Selector() % 5) {
  case 0: {
    const auto shape = in.Dims();
    constexpr std::array<size_t, 6> widths{1, 2, 4, 8, 16, 0};
    CheckBuffer(shape, widths[in.Selector() % widths.size()]);
    const auto axis = in.Dim();
    const auto rank = static_cast<int64_t>(shape.size());
    Expect(axis >= -rank && axis < rank,
           [&] { Check(host::Axis(axis, shape.size()) == (axis < 0 ? axis + rank : axis)); });
    const auto n = in.Dim(), x = in.Dim(), y = in.Dim();
    CheckGrids(n, static_cast<uint64_t>(x), static_cast<uint64_t>(y));
    break;
  }
  case 1: {
    const auto a = in.Dims(), b = in.Dims();
    const auto sample = static_cast<uint64_t>(in.Dim());
    CheckBroadcast(a, b, sample);
    CheckBroadcast(a, Shape(a.size(), 1), sample);
    CheckLayoutInput(a, b, sample);
    break;
  }
  case 2: {
    const auto shape = in.Dims();
    const auto perm = in.Dims();
    const auto sample = static_cast<uint64_t>(in.Dim());
    CheckTranspose(shape, perm, sample);
    Shape reverse;
    for (size_t i = shape.size(); i > 0; --i)
      reverse.push_back(i - 1);
    CheckTranspose(shape, reverse, sample);
    break;
  }
  case 3: {
    const auto shape = in.Dims(), repeats = in.Dims();
    CheckTile(shape, repeats);
    break;
  }
  case 4: {
    const auto start = in.Dim(), limit = in.Dim(), delta = in.Dim();
    CheckRange(start, limit, delta);
    break;
  }
  }
  return 0;
}
