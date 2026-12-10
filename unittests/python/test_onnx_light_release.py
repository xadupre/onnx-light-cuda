# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for tools_ol_cuda/onnx_light_release.py used by the release workflows."""

import json
import re
import unittest
from pathlib import Path

from onnx_light.ext_test_case import ExtTestCase

from tools_ol_cuda import onnx_light_release as release


class TestOnnxLightRelease(ExtTestCase):
    def test_minimum_version_matches_pyproject(self):
        pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
        match = re.search(r'"onnx-light>=([0-9.]+)"', pyproject.read_text(encoding="utf-8"))
        self.assertEqual(release.ONNX_LIGHT_VERSION, match.group(1))

    def test_linux_wheel_url(self):
        self.assertEqual(
            release.wheel_url("Linux", "x86_64", (3, 13), "1.2.3"),
            "https://github.com/xadupre/onnx-light/releases/download/1.2.3/"
            "onnx_light-1.2.3-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
        )

    def test_unsupported_platform(self):
        with self.assertRaises(ValueError):
            release.wheel_name("Linux", "riscv64", (3, 13))

    def test_latest_version(self):
        def fetch(url):
            self.assertEqual(url, release.RELEASES_API)
            return json.dumps({"tag_name": "99.0.0"})

        self.assertEqual(release.latest_version(fetch), "99.0.0")

    def test_latest_version_below_minimum(self):
        with self.assertRaises(ValueError):
            release.latest_version(lambda _url: json.dumps({"tag_name": "0.0.1"}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
