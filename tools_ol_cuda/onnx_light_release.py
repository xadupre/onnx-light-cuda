import argparse
import json
import os
import platform
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

RELEASES_API = "https://api.github.com/repos/xadupre/onnx-light/releases/latest"


def pinned_version():
    """Read the requirement even in cibuildwheel's Python 3.9 before-all hook."""
    metadata = Path(__file__).resolve().parents[1] / "pyproject.toml"
    match = re.search(
        r'"onnx-light==([0-9]+(?:\.[0-9]+)*)"', metadata.read_text(encoding="utf-8")
    )
    if match:
        return match.group(1)
    raise ValueError("Missing onnx-light version pin in pyproject.toml")


ONNX_LIGHT_VERSION = pinned_version()


def _version_key(version):
    return tuple(int(part) for part in version.split("."))


def latest_version(fetch=None):
    """Return the latest published release, rejecting one older than the pin."""
    if fetch is None:
        request = urllib.request.Request(
            RELEASES_API, headers={"Accept": "application/vnd.github+json"}
        )
        token = os.environ.get("GITHUB_TOKEN")
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read().decode("utf-8")
    else:
        payload = fetch(RELEASES_API)
    version = json.loads(payload)["tag_name"]
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)*", version):
        raise ValueError(f"Unexpected onnx-light release tag: {version!r}")
    if _version_key(version) < _version_key(ONNX_LIGHT_VERSION):
        raise ValueError(
            f"Latest onnx-light release {version} is older than the pin {ONNX_LIGHT_VERSION}"
        )
    return version


def wheel_name(system, machine, python_version, version=ONNX_LIGHT_VERSION):
    python_tag = f"cp{python_version[0]}{python_version[1]}"
    normalized_machine = machine.lower()
    if system == "Linux" and normalized_machine in {"x86_64", "aarch64"}:
        platform_tag = f"manylinux_2_27_{normalized_machine}.manylinux_2_28_{normalized_machine}"
    elif system == "Darwin":
        platform_tag = "macosx_13_0_universal2"
    elif system == "Windows" and normalized_machine in {"amd64", "arm64"}:
        platform_tag = f"win_{normalized_machine}"
    else:
        raise ValueError(f"Unsupported onnx-light release platform: {system} {machine}")
    return f"onnx_light-{version}-{python_tag}-{python_tag}-{platform_tag}.whl"


def wheel_url(system, machine, python_version, version=ONNX_LIGHT_VERSION):
    name = wheel_name(system, machine, python_version, version)
    return f"https://github.com/xadupre/onnx-light/releases/download/{version}/{name}"


def clone_source(destination, version=ONNX_LIGHT_VERSION):
    subprocess.check_call(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "--branch",
            version,
            "https://github.com/xadupre/onnx-light.git",
            str(destination),
        ]
    )


def install_wheel(version=ONNX_LIGHT_VERSION):
    url = wheel_url(platform.system(), platform.machine(), sys.version_info[:2], version)
    subprocess.check_call([sys.executable, "-m", "pip", "install", url])


def main():
    parser = argparse.ArgumentParser(
        description="Use the onnx-light release compatible with onnx-light-cuda."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    clone = subparsers.add_parser("clone")
    clone.add_argument("destination", type=Path)
    clone.add_argument("--version", default=ONNX_LIGHT_VERSION)
    install = subparsers.add_parser("install")
    install.add_argument("--version", default=ONNX_LIGHT_VERSION)
    subparsers.add_parser("latest")
    subparsers.add_parser("version")
    args = parser.parse_args()

    if args.command == "clone":
        clone_source(args.destination, args.version)
    elif args.command == "install":
        install_wheel(args.version)
    elif args.command == "latest":
        print(latest_version())
    else:
        print(ONNX_LIGHT_VERSION)


if __name__ == "__main__":
    main()
