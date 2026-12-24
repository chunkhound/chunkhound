"""Java, Kotlin and Groovy imports resolve to the project file of the class."""

import os
from pathlib import Path

import pytest

from chunkhound.parsers.parser_factory import get_parser_factory
from chunkhound.services.research.shared.import_resolver import ImportResolverService


async def _resolve(base_dir: Path, source: str, *imports: str) -> list[str]:
    end = ";" if source.endswith(".java") else ""
    content = "package com.acme.app" + end + "\n\n"
    content += "".join(f"import {name}{end}\n" for name in imports)

    resolver = ImportResolverService(get_parser_factory())
    paths = await resolver.resolve_imports(source, content, base_dir)
    return [path.relative_to(base_dir).as_posix() for path in paths]


def _touch(base_dir: Path, *files: str) -> None:
    for file in files:
        path = base_dir / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "imported",
    [
        "com.acme.model.Order",
        "com.acme.model.Order.Status",
        "static com.acme.model.Order.MAX_ITEMS",
        "static com.acme.model.Order.*",
    ],
)
@pytest.mark.parametrize("language", ["java", "groovy"])
async def test_nested_and_static_imports(tmp_path, language, imported):
    order = f"src/main/{language}/com/acme/model/Order.{language}"
    _touch(tmp_path, order)

    source = f"src/main/{language}/com/acme/app/App.{language}"
    assert await _resolve(tmp_path, source, imported) == [order]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source",
    [
        "shop/src/main/java/com/acme/app/App.java",
        "shop/src/test/java/com/acme/app/AppTest.java",
        "shop/src/main/kotlin/com/acme/app/App.kt",
    ],
)
async def test_multi_module_project_with_two_languages(tmp_path, source):
    java = "shop/src/main/java/com/acme/model/Order.java"
    kotlin = "shop/src/main/kotlin/com/acme/model/Price.kt"
    other_module = "common/src/main/java/com/acme/common/Clock.java"
    _touch(tmp_path, java, kotlin, other_module)

    assert await _resolve(
        tmp_path,
        source,
        "java.util.List",
        "com.acme.model.Order",
        "com.acme.model.Price",
        "com.acme.common.Clock",
    ) == [java, kotlin, other_module]


@pytest.mark.asyncio
async def test_class_of_the_own_module_wins(tmp_path):
    _touch(
        tmp_path,
        "a/src/main/java/com/acme/Config.java",
        "b/src/main/java/com/acme/Config.java",
    )

    source = "b/src/main/java/com/acme/app/App.java"
    assert await _resolve(tmp_path, source, "com.acme.Config") == [
        "b/src/main/java/com/acme/Config.java"
    ]


@pytest.mark.asyncio
async def test_a_package_is_not_a_class(tmp_path):
    _touch(tmp_path, "src/main/kotlin/com/acme.kt", "src/main/kotlin/com/acme/Util.kt")

    source = "src/main/kotlin/com/acme/app/App.kt"
    assert await _resolve(tmp_path, source, "com.acme.helper") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("module", ["libs/common", "modules/core"])
@pytest.mark.parametrize(
    ("source", "language"),
    [
        ("apps/shop/src/main/java/com/acme/app/App.java", "java"),
        ("apps/shop/src/main/groovy/com/acme/app/App.groovy", "java"),
        ("apps/shop/src/main/kotlin/com/acme/app/App.kt", "kotlin"),
    ],
)
async def test_nested_sibling_modules(tmp_path, module, source, language):
    suffix = {"java": "java", "kotlin": "kt"}[language]
    clock = f"{module}/src/main/{language}/com/acme/common/Clock.{suffix}"
    _touch(tmp_path, clock)

    assert await _resolve(tmp_path, source, "com.acme.common.Clock") == [clock]


@pytest.mark.asyncio
async def test_a_local_class_needs_no_search_of_the_project(tmp_path, monkeypatch):
    """Walking a large repository for every import would be slow."""
    order = "src/main/java/com/acme/model/Order.java"
    _touch(tmp_path, order)

    def no_walk(*args, **kwargs):
        raise AssertionError("searched the whole project")

    monkeypatch.setattr(os, "walk", no_walk)

    source = "src/main/java/com/acme/app/App.java"
    assert await _resolve(tmp_path, source, "com.acme.model.Order") == [order]
