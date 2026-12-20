import json
from pathlib import Path

from chunkhound.autodoc.site_writer import write_astro_assets_only


def test_write_astro_assets_only_preserves_topic_pages(tmp_path: Path) -> None:
    output_dir = tmp_path / "site"
    topics_dir = output_dir / "src" / "pages" / "topics"
    data_dir = output_dir / "src" / "data"
    topics_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)

    (data_dir / "site.json").write_text(
        json.dumps(
            {
                "title": "Test Site",
                "tagline": "Tagline",
                "scopeLabel": "/",
                "generatedAt": "2025-12-22T00:00:00Z",
                "sourceDir": str(tmp_path),
                "topicCount": 1,
            }
        ),
        encoding="utf-8",
    )

    topic_path = topics_dir / "topic.md"
    topic_path.write_text("original topic content", encoding="utf-8")

    layout_path = output_dir / "src" / "layouts" / "DocLayout.astro"
    layout_path.parent.mkdir(parents=True, exist_ok=True)
    layout_path.write_text("old layout", encoding="utf-8")

    write_astro_assets_only(output_dir=output_dir)

    assert topic_path.read_text(encoding="utf-8") == "original topic content"
    assert layout_path.read_text(encoding="utf-8") != "old layout"
    assert "navData" in layout_path.read_text(encoding="utf-8")
    assert (output_dir / "astro.config.mjs").read_text(encoding="utf-8").strip()
    assert (output_dir / "tsconfig.json").read_text(encoding="utf-8").strip()
    assert (output_dir / "src" / "styles" / "global.css").read_text(
        encoding="utf-8"
    ).strip()
    assert (output_dir / "public" / "favicon.ico").read_bytes()


def test_write_astro_assets_only_preserves_package_and_readme_without_site_json(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "site"
    (output_dir / "src" / "pages" / "topics").mkdir(parents=True)

    package_json_path = output_dir / "package.json"
    readme_path = output_dir / "README.md"
    package_json_path.write_text("sentinel package.json", encoding="utf-8")
    readme_path.write_text("sentinel README", encoding="utf-8")

    write_astro_assets_only(output_dir=output_dir)

    assert package_json_path.read_text(encoding="utf-8") == "sentinel package.json"
    assert readme_path.read_text(encoding="utf-8") == "sentinel README"
