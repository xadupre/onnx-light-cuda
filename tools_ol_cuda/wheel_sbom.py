"""Generate and validate the CycloneDX SBOM for Python wheels."""

import argparse
import json
import re
import subprocess
import sys
import tomllib
from email import policy
from email.parser import BytesParser
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote
from zipfile import ZipFile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCHEMA = (
    "https://raw.githubusercontent.com/CycloneDX/specification/1.7/schema/bom-1.7.schema.json"
)


def pypi_purl(name: str, version: str) -> str:
    normalized_name = re.sub(r"[-_.]+", "-", name).lower()
    return f"pkg:pypi/{normalized_name}@{quote(version, safe='')}"


def write_wheel_sbom(
    project_root: Path,
    output: Path,
    version: str,
    onnx_light_version: str,
    nanobind_version: str,
    cuda_toolkit_version: str,
    system: str,
) -> None:
    project = tomllib.loads((project_root / "pyproject.toml").read_text(encoding="utf-8"))
    name = project["project"]["name"]
    bom = json.loads((project_root / "sbom.cdx.json").read_text(encoding="utf-8"))
    root = bom["metadata"]["component"]
    root.update(name=name, version=version, purl=pypi_purl(name, version))
    # CUDA libraries have their own versions, not necessarily the toolkit version.
    root["properties"] = [{"name": "onnx-light-cuda:cuda-toolkit", "value": cuda_toolkit_version}]
    for component in root["components"] + bom["components"]:
        component_version = {
            "nanobind": nanobind_version,
            "onnx-light": onnx_light_version,
        }.get(component["bom-ref"])
        if component_version:
            component.update(
                version=component_version, purl=pypi_purl(component["name"], component_version)
            )

    if system == "Windows":
        # Windows links to external cuBLAS DLLs instead of the Linux static libraries.
        unbundled = {"cublas", "culibos"}
        root["components"] = [c for c in root["components"] if c["bom-ref"] not in unbundled]
        bom["dependencies"] = [d for d in bom["dependencies"] if d["ref"] not in unbundled]
        for dependency in bom["dependencies"]:
            dependency["dependsOn"] = [
                ref for ref in dependency["dependsOn"] if ref not in unbundled
            ]

    output.write_text(json.dumps(bom, indent=2) + "\n", encoding="utf-8")


def read_wheel_sbom(wheel: Path) -> bytes:
    """Read the embedded SBOM and verify its identity against wheel metadata."""
    with ZipFile(wheel) as archive:
        paths = archive.namelist()
        metadata_paths = [
            path for path in paths if re.fullmatch(r"[^/]+\.dist-info/METADATA", path)
        ]
        if len(metadata_paths) != 1:
            raise ValueError(f"{wheel.name}: expected exactly one .dist-info/METADATA")
        metadata_path = metadata_paths[0]
        sbom_path = f"{metadata_path.rsplit('/', 1)[0]}/sboms/sbom.cdx.json"
        if paths.count(sbom_path) != 1:
            raise ValueError(f"{wheel.name}: expected exactly one {sbom_path}")
        metadata = BytesParser(policy=policy.default).parsebytes(archive.read(metadata_path))
        document = archive.read(sbom_path)

    name, version = metadata["Name"], metadata["Version"]
    if not name or not version:
        raise ValueError(f"{wheel.name}: METADATA lacks Name or Version")
    bom = json.loads(document)
    if bom["specVersion"] != "1.7":
        raise ValueError(f"{wheel.name}: expected CycloneDX 1.7")
    component = bom["metadata"]["component"]
    expected = name, version, pypi_purl(name, version)
    actual = component.get("name"), component.get("version"), component.get("purl")
    if actual != expected:
        raise ValueError(f"{wheel.name}: expected SBOM identity {expected!r}, got {actual!r}")
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate")
    generate.add_argument("output", type=Path)
    generate.add_argument("version")
    generate.add_argument("onnx_light_version")
    generate.add_argument("nanobind_version")
    generate.add_argument("cuda_toolkit_version")
    generate.add_argument("system")
    check = commands.add_parser("check")
    check.add_argument("wheels", nargs="+", type=Path)
    args = parser.parse_args()
    if args.command == "generate":
        write_wheel_sbom(
            PROJECT_ROOT,
            args.output,
            args.version,
            args.onnx_light_version,
            args.nanobind_version,
            args.cuda_toolkit_version,
            args.system,
        )
    else:
        with TemporaryDirectory() as directory:
            for wheel in args.wheels:
                print(f"Checking {wheel.name}", flush=True)
                sbom = Path(directory) / "sbom.cdx.json"
                sbom.write_bytes(read_wheel_sbom(wheel))
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "check_jsonschema",
                        "--schemafile",
                        SCHEMA,
                        "--base-uri",
                        SCHEMA,
                        str(sbom),
                    ],
                    check=True,
                )


if __name__ == "__main__":
    main()
