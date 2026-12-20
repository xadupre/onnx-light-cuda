# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for tools_ol_cuda/onnx_light_release.py used by the release workflows."""

import json
import subprocess
import sys
import tomllib
import unittest
from pathlib import Path

from tools_ol_cuda import onnx_light_release as release


class TestOnnxLightRelease(unittest.TestCase):
    def test_pinned_version_matches_pyproject(self):
        pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
        dependencies = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"][
            "dependencies"
        ]
        self.assertIn(f"onnx-light=={release.ONNX_LIGHT_VERSION}", dependencies)

    def test_getting_started_links_to_pinned_release(self):
        guide = Path(__file__).resolve().parents[2] / "docs" / "getting_started.rst"
        self.assertIn(
            f"https://github.com/xadupre/onnx-light/releases/tag/{release.ONNX_LIGHT_VERSION}>",
            guide.read_text(encoding="utf-8"),
        )

    def test_version_command(self):
        version = subprocess.check_output(
            [sys.executable, release.__file__, "version"], text=True
        ).strip()
        self.assertEqual(version, release.ONNX_LIGHT_VERSION)

    def test_linux_wheel_url(self):
        self.assertEqual(
            release.wheel_url("Linux", "x86_64", (3, 13), "1.2.3"),
            "https://github.com/xadupre/onnx-light/releases/download/1.2.3/"
            "onnx_light-1.2.3-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
        )

    def test_default_wheel_uses_pinned_version(self):
        version = release.ONNX_LIGHT_VERSION
        self.assertEqual(
            release.wheel_url("Windows", "amd64", (3, 12)),
            f"https://github.com/xadupre/onnx-light/releases/download/{version}/"
            f"onnx_light-{version}-cp312-cp312-win_amd64.whl",
        )

    def test_unsupported_platform(self):
        with self.assertRaises(ValueError):
            release.wheel_name("Linux", "riscv64", (3, 13))

    def test_latest_version(self):
        def fetch(url):
            self.assertEqual(url, release.RELEASES_API)
            return json.dumps({"tag_name": "99.0.0"})

        self.assertEqual(release.latest_version(fetch), "99.0.0")

    def test_latest_version_older_than_pin(self):
        with self.assertRaises(ValueError):
            release.latest_version(lambda _url: json.dumps({"tag_name": "0.0.1"}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
