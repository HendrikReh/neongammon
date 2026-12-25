# SPDX-License-Identifier: MPL-2.0
"""Record the local wheel that passed verify_local.sh, including its Stage 13 model."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import BinaryIO
import xml.etree.ElementTree as ET
import zipfile

MODEL = "models/sl_s13_cubeful.dcfn"


def digest_stream(stream: BinaryIO) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return digest_stream(stream)


def verify_model(wheel: Path, source: Path) -> str:
    member = f"neongammon/_assets/{MODEL}"
    with zipfile.ZipFile(wheel) as archive:
        if archive.namelist().count(member) != 1:
            raise ValueError(f"Expected exactly one {member}")
        with archive.open(member) as stream:
            digest = digest_stream(stream)
    if digest != sha256(source):
        raise ValueError(f"Stage 13 wheel/source SHA-256 mismatch for {wheel.name}: {digest}")
    return digest


def passed(report: Path) -> int:
    cases = ET.parse(report).findall(".//testcase")
    if not cases or any(case.find(tag) is not None for case in cases for tag in ("error", "failure", "skipped")):
        raise ValueError(f"Empty or incomplete test run in {report}")
    races = {case.get("name", "") for case in cases if case.get("name", "").startswith("test_stage13_race_chances[")}
    if len(races) != 12:
        raise ValueError(f"Expected all 12 Stage 13 race cases in {report}, found {len(races)}")
    return len(cases)


def main(wheel: Path, sdist: Path) -> None:
    import tomllib  # verify_local.sh uses Python 3.12

    project = tomllib.loads(Path("pyproject.toml").read_text())
    version = project["project"]["version"]
    if not wheel.name.startswith(f"neongammon-{version}-") or sdist.name != f"neongammon-{version}.tar.gz":
        raise ValueError("Package version differs from pyproject.toml")
    receipt = {
        "kind": "local-candidate",
        "source_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_changes": subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=all", "--",
             "CMakeLists.txt", "pyproject.toml", "cpp", "cmake", "python", "models", "tests", "scripts"],
            text=True,
        ).splitlines(),
        "version": version,
        "python": platform.python_version(),
        "cmake_build_type": project["tool"]["scikit-build"]["cmake"]["build-type"],
        "arch": platform.machine(),
        "macosx_deployment_target": os.environ.get("MACOSX_DEPLOYMENT_TARGET"),
        "sdist": sdist.name,
        "sdist_sha256": sha256(sdist),
        "wheel": wheel.name,
        "wheel_sha256": sha256(wheel),
        "model_sha256": verify_model(wheel, Path(MODEL)),
        "source_tests_passed": passed(Path("build/verify-pytest.xml")),
        "wheel_tests_passed": passed(Path("build/verify-wheel.xml")),
    }
    output = sdist.parent / "wheel-receipt.json"
    output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(output.read_text(), end="")


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
