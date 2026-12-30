import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from tools_ol_cuda.onnx_light_release import ONNX_LIGHT_VERSION
from tools_ol_cuda.wheel_sbom import PROJECT_ROOT, read_wheel_sbom, write_wheel_sbom


class TestWheelSbom(unittest.TestCase):
    def test_inventory_matches_dependency_pin(self):
        bom = json.loads((PROJECT_ROOT / "sbom.cdx.json").read_text(encoding="utf-8"))
        [external] = bom["components"]
        self.assertEqual(external["name"], "onnx-light")
        self.assertEqual(external["version"], ONNX_LIGHT_VERSION)
        self.assertEqual(external["purl"], f"pkg:pypi/onnx-light@{ONNX_LIGHT_VERSION}")
        self.assertIn("onnx-light", bom["dependencies"][0]["dependsOn"])

    def test_generated_inventory(self):
        for system, cuda_libraries in [
            ("Linux", {"cudart", "cublas", "culibos"}),
            ("Windows", {"cudart"}),
        ]:
            with self.subTest(system=system), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "pyproject.toml").write_text(
                    '[project]\nname = "Example_Package"\n', encoding="utf-8"
                )
                inventory = (PROJECT_ROOT / "sbom.cdx.json").read_bytes()
                template = root / "sbom.cdx.json"
                template.write_bytes(inventory)
                output = root / "wheel.cdx.json"
                write_wheel_sbom(
                    root, output, "1.02.3.4+local", "2.0", "3.1.0", "13.0.88", system
                )
                bom = json.loads(output.read_bytes())
                component = bom["metadata"]["component"]
                self.assertEqual(component["name"], "Example_Package")
                self.assertEqual(component["version"], "1.02.3.4+local")
                self.assertEqual(component["purl"], "pkg:pypi/example-package@1.02.3.4%2Blocal")
                bundled = {c["bom-ref"]: c for c in component["components"]}
                self.assertEqual(bundled.keys(), cuda_libraries | {"nanobind", "robin-map"})
                self.assertEqual(bundled["nanobind"]["purl"], "pkg:pypi/nanobind@3.1.0")
                self.assertEqual(bundled["robin-map"]["licenses"], [{"license": {"id": "MIT"}}])
                self.assertEqual(bom["components"][0]["purl"], "pkg:pypi/onnx-light@2.0")
                self.assertEqual(
                    "cublas" in bom["dependencies"][0]["dependsOn"], system == "Linux"
                )
                self.assertEqual(template.read_bytes(), inventory)

    def test_read_wheel_checks_identity_and_location(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "sbom.cdx.json"
            write_wheel_sbom(
                PROJECT_ROOT,
                output,
                "1.2.3rc1+local",
                ONNX_LIGHT_VERSION,
                "3.1.0",
                "13.0",
                "Linux",
            )
            document = output.read_bytes()
            wheel = root / "onnx_light_cuda-1.2.3rc1+local-1-cp312-cp312-linux_x86_64.whl"
            dist_info = "onnx_light_cuda-1.2.3rc1+local.dist-info"
            for version, location, error in [
                ("1.2.3rc1+local", dist_info, None),
                ("1.2.3", dist_info, "expected SBOM identity"),
                ("1.2.3rc1+local", "other.dist-info", "expected exactly one .*sbom.cdx.json"),
            ]:
                with self.subTest(version=version, location=location):
                    with ZipFile(wheel, "w") as archive:
                        archive.writestr(
                            f"{dist_info}/METADATA",
                            f"Metadata-Version: 2.4\nName: onnx-light-cuda\nVersion: {version}\n",
                        )
                        archive.writestr(f"{location}/sboms/sbom.cdx.json", document)
                    if error:
                        with self.assertRaisesRegex(ValueError, error):
                            read_wheel_sbom(wheel)
                    else:
                        self.assertEqual(read_wheel_sbom(wheel), document)
