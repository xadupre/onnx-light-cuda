// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "host_shapes.cc"

int main() {
  Expect(false, [] { grid::Blocks(-1); });
  Expect(false, [] { grid::Blocks(kMin); });
  Check(grid::Blocks(0) == 0);
  Check(grid::Blocks(257) == 2);
  Check(grid::Blocks(kMax) == grid::kMaxBlocks);
  Check(grid::Blocks(std::numeric_limits<uint64_t>::max()) == grid::kMaxBlocks);

  const uint8_t grid_seed[] = "000NMGg";
  Input grid_input(grid_seed);
  Check(grid_input.Selector() == 0);
  Check(grid_input.Dims().empty());
  Check(grid_input.Selector() == 0);
  Check(grid_input.Dim() == -1);
  Check(grid_input.Dim() == kMax);
  Check(grid_input.Dim() == int64_t{32} * 2147483647);
  Check(grid_input.Dim() == 32 * 65535);
  Check(LLVMFuzzerTestOneInput(grid_seed, sizeof(grid_seed) - 1) == 0);

  const uint8_t rank_seed[] = "1#111111111111111110";
  Input rank_input(rank_seed);
  Check(rank_input.Selector() == 1);
  Check(rank_input.Dims().size() == 17);
  Check(LLVMFuzzerTestOneInput(rank_seed, sizeof(rank_seed) - 1) == 0);

  CheckBroadcast({2, 1}, {2, 3}, 5);
  CheckTranspose({2, 3}, {1, 0}, 4);
  const auto broadcast = host::Layout(Shape{2, 1}, Shape{2, 3});
  const auto transpose = host::TransposeLayout(Shape{2, 3}, Shape{1, 0});
  Check(grid::Offset(5, broadcast) == 1);
  Check(grid::Offset(4, transpose) == 2);
  Check(grid::Offset(0, ml_cuda_compute::BroadcastLayout{}) == 0);
}
