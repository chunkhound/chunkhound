"""Contract: the hub manifest format and selection by the local embedding config."""

import copy
import json
import os
from pathlib import Path

import pytest

from chunkhound.core.config.config import Config
from chunkhound.core.index_format import INDEX_FORMAT_VERSION
from chunkhound.hub.errors import HubUnavailable
from chunkhound.hub.manifest import (
    MatchKey,
    configured_key,
    parse_manifest,
    select_manifest,
)

SHA_A = "a" * 64
SHA_B = "b" * 64

# A complete manifest as a hub publishes it. This is the wire contract with
# publishers: a change here is a change to what every hub must produce.
EXAMPLE_MANIFEST = {
    "manifest_version": 2,
    "project_id": "example/project",
    "index_root": {"repo": "https://github.com/example/project", "path": "."},
    "updated_at": "2026-12-28T10:00:00Z",
    "embeddings": [
        {
            "embedding_id": "openai-3-small-1536",
            "db_provider": "duckdb",
            "provider": "openai",
            "model": "text-embedding-3-small",
            "dims": 1536,
            "index_format_version": INDEX_FORMAT_VERSION,
            "versions": [
                {
                    "rel": "latest",
                    "artifact": {
                        "url": "https://cdn.example.com/a.tar.gz",
                        "bytes": 1048576,
                        "sha256": SHA_A,
                    },
                    "build_id": "build-42",
                    "revision": "0123abcd",
                    "created_at": "2026-12-28T09:00:00Z",
                },
                {
                    "rel": "-1",
                    "artifact": {
                        "url": "https://cdn.example.com/a-prev.tar.gz",
                        "bytes": 1000000,
                        "sha256": SHA_B,
                    },
                },
            ],
        },
        {
            "embedding_id": "openai-3-small-512",
            "db_provider": "duckdb",
            "provider": "openai",
            "model": "text-embedding-3-small",
            "dims": 512,
            "index_format_version": INDEX_FORMAT_VERSION,
            "versions": [
                {
                    "rel": "latest",
                    "artifact": {
                        "url": "https://cdn.example.com/b.tar.gz",
                        "bytes": 2048,
                        "sha256": SHA_B,
                    },
                }
            ],
        },
    ],
}


@pytest.fixture(autouse=True)
def _isolate_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("CHUNKHOUND_"):
            monkeypatch.delenv(key, raising=False)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))


def _raw(document: dict) -> bytes:
    return json.dumps(document).encode()


def _local_config(tmp_path: Path, **embedding: object) -> Config:
    return Config(
        target_dir=tmp_path,
        embedding={
            "provider": "openai",
            "api_key": "sk-test",
            "model": "text-embedding-3-small",
            **embedding,
        },
        skip_layers={"env", "global", "local_config", "config_file", "cli"},
    )


def test_example_manifest_parses_to_its_published_variants() -> None:
    manifest = parse_manifest(_raw(EXAMPLE_MANIFEST))

    assert manifest.manifest_version == 2
    assert manifest.project_id == "example/project"
    assert [v.embedding_id for v in manifest.embeddings] == [
        "openai-3-small-1536",
        "openai-3-small-512",
    ]
    first = manifest.embeddings[0]
    assert first.key() == MatchKey(
        "duckdb", "openai", "text-embedding-3-small", 1536, INDEX_FORMAT_VERSION
    )
    assert [v.rel for v in first.versions] == ["latest", "-1"]
    assert first.versions[0].artifact.bytes == 1048576
    assert first.versions[0].artifact.sha256 == SHA_A
    assert first.versions[1].build_id == ""


@pytest.mark.parametrize(
    "path",
    [
        (),
        ("embeddings", 0),
        ("embeddings", 0, "versions", 0),
        ("embeddings", 0, "versions", 0, "artifact"),
    ],
)
def test_manifest_with_unknown_fields_is_rejected(path: tuple) -> None:
    document = copy.deepcopy(EXAMPLE_MANIFEST)
    node = document
    for step in path:
        node = node[step]
    node["unexpected"] = True

    with pytest.raises(HubUnavailable, match="invalid or unsupported"):
        parse_manifest(_raw(document))


def test_manifest_of_another_version_is_rejected() -> None:
    document = copy.deepcopy(EXAMPLE_MANIFEST)
    document["manifest_version"] = 3

    with pytest.raises(HubUnavailable, match="invalid or unsupported"):
        parse_manifest(_raw(document))


def test_blank_artifact_url_is_rejected() -> None:
    document = copy.deepcopy(EXAMPLE_MANIFEST)
    document["embeddings"][0]["versions"][0]["artifact"]["url"] = "  "

    with pytest.raises(HubUnavailable):
        parse_manifest(_raw(document))


def test_select_returns_the_variant_matching_the_local_embedding_config(
    tmp_path: Path,
) -> None:
    manifest = parse_manifest(_raw(EXAMPLE_MANIFEST))

    selected = select_manifest(
        manifest, configured_key(_local_config(tmp_path, output_dims=512)), "latest"
    )

    assert selected.variant.embedding_id == "openai-3-small-512"
    assert selected.version.artifact.url == "https://cdn.example.com/b.tar.gz"


def test_select_reports_a_mismatch_when_dimensions_differ(tmp_path: Path) -> None:
    manifest = parse_manifest(_raw(EXAMPLE_MANIFEST))
    key = configured_key(_local_config(tmp_path, output_dims=256))

    with pytest.raises(HubUnavailable, match="No unique published base"):
        select_manifest(manifest, key, "latest")


def test_select_reports_a_missing_release(tmp_path: Path) -> None:
    manifest = parse_manifest(_raw(EXAMPLE_MANIFEST))
    key = configured_key(_local_config(tmp_path, output_dims=512))

    with pytest.raises(HubUnavailable, match="missing or ambiguous"):
        select_manifest(manifest, key, "-2")


def test_configured_key_needs_an_embedding_config(tmp_path: Path) -> None:
    config = Config(
        target_dir=tmp_path,
        skip_layers={"env", "global", "local_config", "config_file", "cli"},
    )

    with pytest.raises(HubUnavailable, match="requires embedding configuration"):
        configured_key(config)
