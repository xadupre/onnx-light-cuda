Technical details
=================

CUDA graph optimization
-----------------------

``onnx_light_cuda.optimize_model_for_cuda(model)`` optimizes an in-memory
copy of the ONNX model without modifying the original.

Low-precision ``MatMul`` followed by bias ``Add`` stays as two operations.
The ONNX graph rounds the ``MatMul`` result before adding the bias; the
standard cuBLASLt bias epilogue adds the bias before that rounding. For
example, an FP16 projection with a FLOAT accumulator of ``1 + 2^-11``
and bias ``-1`` produces ``0`` with the separate operations but ``2^-11``
with the fused epilogue.

On the `Qwen2 layer-0 Q/K/V benchmark <https://github.com/xadupre/onnx-light-cuda/issues/24>`_,
the epilogue changed 18 to 23% of FP16 projection values at 4,096 tokens
and did not improve single-token decode.
