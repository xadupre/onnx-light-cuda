#!/usr/bin/env bash

find . -type d -name "__pycache__" -exec rm -rf {} +

if [ "$1" == "--all" ]; then
    rm -rf dist/ lib/ include/ build/ build-*/ build_*/ _skbuild/
    rm -rf htmlcov/ cover/ .coverage .coverage.*
    rm -rf .ruff_cache/ .pytest_cache/
    rm -f onnx_light_cuda/onnx_py/*.so onnx_light_cuda/onnx_py/*.pyd onnx_light_cuda/onnx_py/*.dll
    find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
fi
