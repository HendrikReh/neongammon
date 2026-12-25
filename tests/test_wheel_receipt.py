# SPDX-License-Identifier: MPL-2.0
"""Package verification must distinguish same-version models and incomplete tests."""
import hashlib
import zipfile

import pytest

from .wheel_receipt import MODEL, passed, verify_model


def test_wheel_and_checkout_must_agree(tmp_path):
    source = tmp_path / "model"
    wheel = tmp_path / "candidate.whl"
    source.write_bytes(b"repaired")
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(f"neongammon/_assets/{MODEL}", b"repaired")
    assert verify_model(wheel, source) == hashlib.sha256(b"repaired").hexdigest()
    source.write_bytes(b"other")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_model(wheel, source)


@pytest.mark.parametrize("count", [0, 2])
def test_wheel_requires_one_stage13_member(tmp_path, count):
    wheel = tmp_path / "candidate.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        if count:
            member = f"neongammon/_assets/{MODEL}"
            archive.writestr(member, b"old")
            with pytest.warns(UserWarning, match="Duplicate name"):
                archive.writestr(member, b"new")
    with pytest.raises(ValueError, match="exactly one"):
        verify_model(wheel, tmp_path / "model")


@pytest.mark.parametrize("case", ["", "<testcase><skipped/></testcase>",
                                  "<testcase><failure/></testcase>", "<testcase><error/></testcase>"])
def test_receipt_requires_complete_test_reports(tmp_path, case):
    report = tmp_path / "junit.xml"
    report.write_text(f"<testsuite>{case}</testsuite>")
    with pytest.raises(ValueError, match="incomplete"):
        passed(report)


def test_receipt_requires_all_four_races_at_three_depths(tmp_path):
    report = tmp_path / "junit.xml"
    cases = [f'<testcase name="test_stage13_race_chances[{board}-{ply}ply]"/>'
             for board in range(4) for ply in (1, 2, 3)]
    report.write_text("<testsuite>" + "".join(cases[:-1] + [cases[0]]) + "</testsuite>")
    with pytest.raises(ValueError, match="12 Stage 13"):
        passed(report)
    report.write_text("<testsuites><testsuite>" + "".join(cases) + "</testsuite></testsuites>")
    assert passed(report) == 12
