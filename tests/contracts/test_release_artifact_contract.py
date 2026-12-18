"""The publication gate checks artifacts, not whichever tag Git discovers."""

import io
import os
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def write_record(archive: zipfile.ZipFile, dist_info: str) -> None:
    """Write a RECORD listing every file member, as a real build tool would."""
    import base64
    import csv
    import hashlib
    import io

    rows = []
    for name in archive.namelist():
        data = archive.read(name)
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
        rows.append((name, f"sha256={digest.decode()}", str(len(data))))
    rows.append((f"{dist_info}/RECORD", "", ""))
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="\n").writerows(rows)
    archive.writestr(f"{dist_info}/RECORD", buffer.getvalue())


def _project_config(native_requirement: str) -> str:
    return (
        "[tool.hatch.metadata.hooks.custom]\n"
        'path = "hatch_build.py"\n'
        'dependencies = ["chunkhound-native'
        + native_requirement
        + '", "packaging>=21.0"]\n'
    )


def make_artifacts(
    directory: Path,
    *,
    version: str,
    native_requirement: str,
    sdist_native_requirement: str | None = None,
    embedded_version: str | None = None,
) -> None:
    metadata = (
        f"Metadata-Version: 2.4\nName: chunkhound\nVersion: {version}\n"
        f"Requires-Dist: chunkhound-native{native_requirement}\n"
    )
    embedded = f"__version__ = version = {(embedded_version or version)!r}\n"
    with zipfile.ZipFile(
        directory / f"chunkhound-{version}-py3-none-any.whl", "w"
    ) as archive:
        archive.writestr(f"chunkhound-{version}.dist-info/METADATA", metadata)
        archive.writestr("chunkhound/_version.py", embedded)
        write_record(archive, f"chunkhound-{version}.dist-info")
    with zipfile.ZipFile(
        directory / f"chunkhound_native-{version}-cp310-abi3-manylinux_2_31_x86_64.whl",
        "w",
    ) as archive:
        archive.writestr(
            f"chunkhound_native-{version}.dist-info/METADATA",
            f"Name: chunkhound-native\nVersion: {version}\n",
        )
        write_record(archive, f"chunkhound_native-{version}.dist-info")
    sdist_requirement = sdist_native_requirement or native_requirement
    with tarfile.open(directory / f"chunkhound-{version}.tar.gz", "w:gz") as archive:
        for filename, content in {
            "PKG-INFO": metadata,
            "chunkhound/_version.py": embedded,
            "pyproject.toml": _project_config(sdist_requirement),
        }.items():
            payload = content.encode()
            member = tarfile.TarInfo(f"chunkhound-{version}/{filename}")
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))


def run_gate(tmp_path: Path, tag: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/validate_release_artifacts.py"),
            "--dist",
            str(tmp_path),
        ],
        env={**os.environ, "RELEASE_TAG": tag},
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    ("version", "tag", "requirement", "valid"),
    [
        ("6.2.0a10", "v6.2.0a10", "==6.2.0a10", True),
        ("6.2.0b1", "v6.2.0b1", "==6.2.0b1", True),
        ("6.2.0rc1", "v6.2.0rc1", "==6.2.0rc1", True),
        ("6.2.0", "v6.2.0", "==6.2.0", True),
        ("6.2.0", "v6.2.0", ">=6.1.0", False),
        ("6.2.0", "v6.2.0", "==6.1.0", False),
        ("6.2.0", "v6.2.0", "==6.2.0,!=6.2.1", False),
        ("6.2.0a10", "v6.2.0a11", "==6.2.0a10", False),
    ],
)
def test_publication_gate_requires_exact_tagged_native_pairing(
    tmp_path: Path, version: str, tag: str, requirement: str, valid: bool
) -> None:
    make_artifacts(tmp_path, version=version, native_requirement=requirement)
    result = run_gate(tmp_path, tag)
    assert (result.returncode == 0) == valid, result.stdout + result.stderr


def test_publication_gate_rejects_wrong_sdist_config_pin(tmp_path: Path) -> None:
    make_artifacts(
        tmp_path,
        version="6.2.0",
        native_requirement="==6.2.0",
        sdist_native_requirement="==6.1.0",
    )
    result = run_gate(tmp_path, "v6.2.0")
    assert result.returncode != 0
    assert "persist chunkhound-native==6.2.0 in pyproject.toml" in result.stderr


def test_publication_gate_rejects_wrong_embedded_version(tmp_path: Path) -> None:
    make_artifacts(
        tmp_path,
        version="6.2.0",
        native_requirement="==6.2.0",
        embedded_version="6.1.0",
    )
    result = run_gate(tmp_path, "v6.2.0")
    assert result.returncode != 0
    assert "Embedded main version" in result.stderr


def test_publication_gate_accepts_equivalent_pep440_artifact_version(
    tmp_path: Path,
) -> None:
    make_artifacts(tmp_path, version="6.2.0.0", native_requirement="==6.2.0.0")
    result = run_gate(tmp_path, "v6.2.0")
    assert result.returncode == 0, result.stdout + result.stderr


def test_publication_gate_rejects_wheel_with_record_mismatch(tmp_path):
    """PyPI rejects RECORD/contents mismatches, so the gate must too.

    Mirrors the Linux native wheels: auditwheel's repack writes directory
    members into RECORD that maturin never emits on macOS/Windows.
    """
    make_artifacts(tmp_path, version="6.2.0", native_requirement="==6.2.0")
    native = tmp_path / "chunkhound_native-6.2.0-cp310-abi3-manylinux_2_31_x86_64.whl"
    with zipfile.ZipFile(native, "a") as archive:
        archive.writestr("chunkhound_native.libs/", "")
        archive.writestr("chunkhound_native.libs/libduckdb-deadbeef.so", "so")

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/validate_release_artifacts.py"),
            "--dist",
            str(tmp_path),
        ],
        env={**os.environ, "RELEASE_TAG": "v6.2.0", "ALPHA_RELEASE": "false"},
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "chunkhound_native.libs/" in result.stderr


@pytest.mark.parametrize(
    ("env", "requirement", "valid"),
    [
        ({"RELEASE_VERSION": "6.2.0a43"}, "==6.2.0a43", True),
        (
            {"RELEASE_VERSION": "6.2.0a43", "RELEASE_TAG": "v6.2.0a43"},
            "==6.2.0a43",
            False,
        ),
        ({"RELEASE_VERSION": "6.2.0"}, "==6.2.0", False),
        ({"RELEASE_VERSION": "6.2.0a43", "RELEASE_TAG": ""}, "==6.2.0a43", True),
        ({}, "==6.2.0a43", False),
    ],
)
def test_explicit_version_is_exclusive_with_tag_and_keeps_alpha_pairing(
    tmp_path, env, requirement, valid
):
    make_artifacts(tmp_path, version="6.2.0a43", native_requirement=requirement)
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/validate_release_artifacts.py"),
            "--dist",
            str(tmp_path),
        ],
        env={
            **{
                k: v
                for k, v in os.environ.items()
                if k not in {"RELEASE_TAG", "RELEASE_VERSION"}
            },
            **env,
            "ALPHA_RELEASE": "true",
        },
        capture_output=True,
        text=True,
    )
    assert (result.returncode == 0) == valid, result.stdout + result.stderr


@pytest.mark.parametrize(
    ("version", "alpha"),
    [
        ("6.2.0a43", "true"),
        ("6.2.0b1", "false"),
        ("6.2.0rc1", "false"),
        ("6.2.0", "false"),
    ],
)
def test_requested_tag_sets_version_and_channel_without_caller_flag(
    tmp_path, version, alpha
):
    subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=CI",
            "-c",
            "user.email=ci@example.invalid",
            "commit",
            "--allow-empty",
            "-m",
            "release source",
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    source = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True
    ).strip()
    for tag in ["v6.2.0a43", "v6.2.0b1", "v6.2.0rc1", "v6.2.0", "v7.0.0"]:
        subprocess.run(["git", "tag", tag], cwd=tmp_path, check=True)
    output = tmp_path / "outputs"
    environment = {
        **os.environ,
        "GITHUB_OUTPUT": str(output),
    }
    command = [
        sys.executable,
        str(ROOT / "scripts/release_tag.py"),
        "validate",
        "--tag",
        f"v{version}",
        "--source-sha",
        source,
    ]
    result = subprocess.run(
        command,
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert outputs["version"] == version
    assert outputs["source_sha"] == source
    assert outputs["alpha"] == alpha
    command[-1] = "0" * 40
    result = subprocess.run(
        command,
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "does not resolve to requested source" in result.stderr


def test_native_publication_gate_accepts_explicit_alpha_version(tmp_path):
    dist = tmp_path / "dist-native"
    dist.mkdir()
    make_artifacts(dist, version="6.2.0a43", native_requirement="==6.2.0a43")
    (dist / "chunkhound-6.2.0a43-py3-none-any.whl").unlink()
    (dist / "chunkhound-6.2.0a43.tar.gz").unlink()
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/validate_native_wheel_versions.py")],
        cwd=tmp_path,
        env={
            **{
                key: value
                for key, value in os.environ.items()
                if key not in {"RELEASE_TAG", "RELEASE_VERSION"}
            },
            "RELEASE_VERSION": "6.2.0a43",
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_release_workflows_keep_native_first_and_isolate_alpha_approvals():
    # PyYAML uses YAML 1.1, so the GitHub Actions `on` key is parsed as True.
    shared = yaml.safe_load(
        (ROOT / ".github/workflows/release-packages.yml").read_text()
    )
    inputs = shared[True]["workflow_call"]["inputs"]
    assert inputs["release_tag"] == {
        "required": False,
        "type": "string",
        "default": "",
    }
    assert inputs["automatic_alpha"] == {
        "required": False,
        "type": "boolean",
        "default": False,
    }
    assert inputs["source_sha"] == {"required": True, "type": "string"}
    assert "chunkhound-automatic-alpha" in shared["concurrency"]["group"]
    assert "inputs.automatic_alpha" in shared["concurrency"]["group"]
    jobs = shared["jobs"]
    assert "publish-native" in jobs["publish"]["needs"]
    assert {"validate-release", "validate-artifacts"} <= set(
        jobs["publish-native"]["needs"]
    )
    assert "verify-publication-source" not in jobs
    assert jobs["prepare"]["outputs"]["alpha"] == "${{ steps.release.outputs.alpha }}"
    assert jobs["prepare"]["outputs"]["release_version"] == (
        "${{ steps.release.outputs.release_version }}"
    )
    for job_name in [
        "build-sdist",
        "build-runtime-wheels",
        "validate-artifacts",
        "publish-native",
        "publish",
    ]:
        assert "prepare" in jobs[job_name]["needs"]
    for job_name in ["build-sdist", "build-runtime-wheels"]:
        build = next(
            step
            for step in jobs[job_name]["steps"]
            if "CHUNKHOUND_BUILD_RELEASE_ARTIFACT" in step.get("env", {})
        )
        assert build["env"]["CHUNKHOUND_BUILD_RELEASE_ARTIFACT"] == "1"
    validation = jobs["validate-artifacts"]["steps"][-1]
    assert validation["env"]["ALPHA_RELEASE"] == "${{ needs.prepare.outputs.alpha }}"
    assert validation["env"]["RELEASE_VERSION"] == (
        "${{ needs.prepare.outputs.release_version }}"
    )
    native_validation = next(
        step
        for step in jobs["publish-native"]["steps"]
        if step.get("name") == "Validate native wheel versions"
    )
    assert native_validation["env"]["RELEASE_VERSION"] == (
        "${{ needs.prepare.outputs.release_version }}"
    )
    native_steps = jobs["publish-native"]["steps"]
    stale_guard = next(
        step for step in native_steps if step.get("id") == "check-alpha-unused"
    )
    assert stale_guard["if"] == "${{ needs.prepare.outputs.alpha == 'true' }}"
    assert stale_guard["env"]["RELEASE_VERSION"] == (
        "${{ needs.prepare.outputs.release_version }}"
    )
    assert "scripts/next_alpha_version.py" in stale_guard["run"]
    assert '--check-unused "$RELEASE_VERSION"' in stale_guard["run"]
    assert "set -o pipefail" in stale_guard["run"]
    assert 'tee -a "$GITHUB_STEP_SUMMARY"' in stale_guard["run"]

    publish_native_index = next(
        index
        for index, step in enumerate(native_steps)
        if step.get("id") == "publish-native"
    )
    stale_guard_index = native_steps.index(stale_guard)
    record_gate_index = next(
        index
        for index, step in enumerate(native_steps)
        if step.get("name") == "Validate native wheels match their RECORD"
    )
    assert record_gate_index < stale_guard_index < publish_native_index

    native_alert = next(
        step
        for step in native_steps
        if step.get("name") == "Alert on native publish failure"
    )
    assert native_alert["if"] == (
        "${{ failure() && steps.check-alpha-unused.outcome != 'failure' }}"
    )
    for job_name, suffix in [("publish", ""), ("publish-native", "-native")]:
        assert jobs[job_name]["environment"] == (
            "${{ needs.prepare.outputs.alpha == 'true' && "
            f"'pypi-alpha{suffix}' || 'pypi{suffix}'"
            " }}"
        )
    assert jobs["build-native-wheel"]["strategy"]["matrix"]["os"] == [
        "ubuntu-latest",
        "ubuntu-24.04-arm",
        "macos-latest",
        "windows-latest",
    ]
    assert jobs["build-runtime-wheels"]["strategy"]["matrix"]["os"] == [
        "ubuntu-latest",
        "windows-latest",
    ]
    stable = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())
    assert stable[True] == {"release": {"types": ["published"]}}
    assert (
        stable["jobs"]["release"]["uses"] == "./.github/workflows/release-packages.yml"
    )
    assert stable["jobs"]["release"]["with"]["release_tag"] == (
        "${{ github.event.release.tag_name }}"
    )
    assert "alpha" not in stable["jobs"]["release"]["with"]
    prerelease = yaml.safe_load((ROOT / ".github/workflows/release-rc.yml").read_text())
    assert "alpha" not in prerelease["jobs"]["release"]["with"]
    assert prerelease[True]["push"]["tags"] == ["v*rc*", "v*b*"]
    prepare = next(
        step for step in jobs["prepare"]["steps"] if step.get("id") == "release"
    )
    assert "scripts/release_tag.py validate" in prepare["run"]
    assert '--tag "$RELEASE_TAG" --source-sha "$SOURCE_SHA"' in prepare["run"]
    assert '--version "$version" --source-sha "$SOURCE_SHA"' in prepare["run"]
    assert "Exactly one of release_tag or automatic_alpha is required" in prepare["run"]
    assert "scripts/next_alpha_version.py)" in prepare["run"]
    assert "--with packaging" in prepare["run"]
    assert "--core" not in prepare["run"]
    assert "main advanced after this tested snapshot" in prepare["run"].lower()
    assert "proceed" not in prepare["run"]
    assert "|| true)" in prepare["run"]
    assert "Tagged alpha publication is prohibited" in prepare["run"]
    tag_gate = prerelease["jobs"]["validate-tag"]["steps"][-1]
    assert "scripts/release_tag.py validate" in tag_gate["run"]
    assert '--tag "$TAG_TO_VALIDATE" --prerelease-only' in tag_gate["run"]
    native_action = yaml.safe_load(
        (ROOT / ".github/actions/build-native-wheel/action.yml").read_text()
    )
    patch = next(
        step
        for step in native_action["runs"]["steps"]
        if step["name"] == "Patch Cargo.toml version from requested tag"
    )
    assert "scripts/release_tag.py" in patch["run"]
    assert 'patch-cargo --tag "$release_tag"' in patch["run"]
    assert 'patch-cargo --version "$REQUESTED_RELEASE_VERSION"' in patch["run"]
    wheel_gate = jobs["validate-release"]["steps"][-1]
    assert "scripts/validate_release_wheels.py" in wheel_gate["run"]
    assert "--main-dist main-dist --native-dist native-dist" in wheel_gate["run"]
    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    assert ci[True]["push"]["branches"] == ["main"]
    assert "alpha-current-main" in ci["jobs"]
    assert ci["jobs"]["alpha-current-main"]["outputs"]["publish"] == (
        "${{ steps.current.outputs.publish }}"
    )
    assert "release-alpha" in ci["jobs"]
    assert ci["jobs"]["release-alpha"]["needs"] == "alpha-current-main"
    assert ci["jobs"]["release-alpha"]["with"]["automatic_alpha"] is True
    assert ci["jobs"]["release-alpha"]["permissions"]["contents"] == "read"
    assert "create-next-tag" not in ci["jobs"]

    for job in jobs.values():
        for step in job.get("steps", []):
            if step.get("uses", "").startswith("actions/upload-artifact@"):
                assert step["with"]["overwrite"] is True
            if step.get("uses", "").startswith("pypa/gh-action-pypi-publish@"):
                assert step["with"]["skip-existing"] == (
                    "${{ needs.prepare.outputs.release_tag != '' }}"
                )
                # PyPI rejects caller-workflow attestations when authentication
                # uses the reusable workflow's job_workflow_ref instead.
                assert step["with"]["attestations"] is False
