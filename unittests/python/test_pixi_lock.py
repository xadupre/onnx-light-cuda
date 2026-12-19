# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0

import re
import subprocess
import sys
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class TestPixiLock(unittest.TestCase):
    def test_lock_covers_all_environments_and_platforms(self):
        manifest = tomllib.loads((ROOT / "pixi.toml").read_text(encoding="utf-8"))
        lock_path = ROOT / "pixi.lock"
        self.assertTrue(lock_path.is_file(), f"Missing {lock_path}")
        lock = lock_path.read_text(encoding="utf-8")
        # Inspect Pixi's generated environment section without a YAML dependency.
        environments = lock.split("\nenvironments:\n", 1)[1].split("\npackages:\n", 1)[0]
        _, *sections = re.split(r"^  ([\w-]+):\n", environments, flags=re.MULTILINE)
        locked = {
            name: set(re.findall(r"^      ([\w-]+):\n      - ", contents, re.MULTILINE))
            for name, contents in zip(sections[::2], sections[1::2], strict=True)
        }
        platforms = set(manifest["workspace"]["platforms"])
        self.assertEqual(locked, dict.fromkeys(manifest["environments"], platforms))

    def test_onnx_light_source_task_uses_pyproject_pin(self):
        manifest = tomllib.loads((ROOT / "pixi.toml").read_text(encoding="utf-8"))
        metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        task = manifest["tasks"]["onnx-light"]
        helper = "tools_ol_cuda/onnx_light_release.py"
        # onnx-light is built from source, so its pin is not a Pixi package entry.
        self.assertIn(f"version=$(python {helper} version)", task)
        self.assertIn(f'python {helper} clone "$source_dir" --version="$version"', task)
        version = subprocess.check_output(
            [sys.executable, ROOT / helper, "version"], text=True
        ).strip()
        self.assertIn(f"onnx-light=={version}", metadata["project"]["dependencies"])
