"""Java, Kotlin and Groovy imports resolve to the project file of the class."""

from pathlib import Path

import pytest

from chunkhound.core.config.indexing_config import IndexingConfig
from chunkhound.core.types.common import Language
from chunkhound.parsers.parser_factory import ParserFactory
from chunkhound.services.research.shared.import_resolver import ImportResolverService
from chunkhound.utils import file_patterns


async def _resolve(base_dir: Path, source: str, *imports: str) -> list[str]:
    end = ";" if source.endswith(".java") else ""
    content = "package com.acme.app" + end + "\n\n"
    content += "".join(f"import {name}{end}\n" for name in imports)

    resolver = ImportResolverService(ParserFactory())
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
    (tmp_path / order).write_text("class Order {}\n")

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
        raise AssertionError("listed the whole project")

    monkeypatch.setattr(file_patterns, "walk_directory_tree", no_walk)

    source = "src/main/java/com/acme/app/App.java"
    assert await _resolve(tmp_path, source, "com.acme.model.Order") == [order]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("declaring_file", "content"),
    [
        ("Order.kt", "class Order {\n    class Status\n}\n"),
        ("Models.kt", "data class Item(val id: Int)\n\nclass Order {\n}\n"),
    ],
)
async def test_kotlin_nested_class(tmp_path, declaring_file, content):
    """Kotlin does not require a file to be named after its class."""
    models = f"src/main/kotlin/com/acme/model/{declaring_file}"
    _touch(tmp_path, models)
    (tmp_path / models).write_text(content)

    source = "src/main/kotlin/com/acme/app/App.kt"
    imported = "com.acme.model.Order.Status"
    assert await _resolve(tmp_path, source, imported) == [models]


@pytest.mark.asyncio
async def test_lower_case_class_name(tmp_path):
    order = "src/main/java/com/acme/model/order.java"
    _touch(tmp_path, order)
    (tmp_path / order).write_text("public class order { public class Status {} }\n")

    source = "src/main/java/com/acme/app/App.java"
    imported = "com.acme.model.order.Status"
    assert await _resolve(tmp_path, source, imported) == [order]


@pytest.mark.asyncio
async def test_dollar_is_part_of_a_java_name(tmp_path):
    _touch(tmp_path, "src/main/java/com/acme/Foo.java")
    _touch(tmp_path, "src/main/java/com/acme/Foo$Bar.java")

    source = "src/main/java/com/acme/app/App.java"
    assert await _resolve(tmp_path, source, "com.acme.Foo$Bar.Inner") == [
        "src/main/java/com/acme/Foo$Bar.java"
    ]


@pytest.mark.asyncio
async def test_a_directory_is_not_a_class_file(tmp_path):
    (tmp_path / "src/main/java/com/acme/Order.java").mkdir(parents=True)

    source = "src/main/java/com/acme/app/App.java"
    assert await _resolve(tmp_path, source, "com.acme.Order") == []


@pytest.mark.asyncio
async def test_a_package_directory_is_not_a_source_root(tmp_path):
    model = "src/main/java/com/model/Order.java"
    _touch(tmp_path, model, "src/main/java/com/shop/com/model/Order.java")

    source = "src/main/java/com/shop/App.java"
    assert await _resolve(tmp_path, source, "com.model.Order") == [model]


@pytest.mark.asyncio
async def test_project_without_a_standard_layout(tmp_path):
    order = "server/com/acme/Order.java"
    _touch(tmp_path, order)

    source = "server/com/acme/app/App.java"
    assert await _resolve(tmp_path, source, "com.acme.Order") == [order]


def test_source_outside_the_project_stays_inside_it(tmp_path):
    project = tmp_path / "project"
    _touch(tmp_path, "com/acme/Outside.java")
    _touch(project, "common/src/main/java/com/acme/Inside.java")
    mapping = ParserFactory().create_parser(Language.JAVA).extractor.mapping
    source = tmp_path / "elsewhere/App.java"

    outside = mapping.resolve_import_paths("import com.acme.Outside;", project, source)
    inside = mapping.resolve_import_paths("import com.acme.Inside;", project, source)

    assert outside == []
    assert inside == [project / "common/src/main/java/com/acme/Inside.java"]


def test_relative_source_file_finds_its_own_module(tmp_path):
    _touch(
        tmp_path,
        "a/src/main/java/com/acme/Config.java",
        "b/src/main/java/com/acme/Config.java",
    )
    mapping = ParserFactory().create_parser(Language.JAVA).extractor.mapping

    paths = mapping.resolve_import_paths(
        "import com.acme.Config;",
        tmp_path,
        Path("b/src/main/java/com/acme/app/App.java"),
    )

    assert paths == [tmp_path / "b/src/main/java/com/acme/Config.java"]


@pytest.mark.asyncio
async def test_relative_project_directory(tmp_path, monkeypatch):
    config = "project/b/src/main/java/com/acme/Config.java"
    _touch(tmp_path, "project/a/src/main/java/com/acme/Config.java", config)
    monkeypatch.chdir(tmp_path)

    resolver = ImportResolverService(ParserFactory())
    paths = await resolver.resolve_imports(
        "b/src/main/java/com/acme/app/App.java",
        "import com.acme.Config;\n",
        Path("project"),
    )

    assert paths == [tmp_path / config]


@pytest.mark.asyncio
async def test_other_modules_follow_the_indexing_ignore_rules(tmp_path):
    """A file that is never indexed has nothing for research to read."""
    (tmp_path / ".git").mkdir()
    (tmp_path / ".gitignore").write_text("vendor/\n")
    _touch(
        tmp_path,
        "vendor/lib/src/main/java/com/acme/Vendored.java",
        ".venv/lib/src/main/java/com/acme/Installed.java",
        "build/lib/src/main/java/com/acme/Generated.java",
    )

    source = "app/src/main/java/com/acme/app/App.java"
    assert (
        await _resolve(
            tmp_path,
            source,
            "com.acme.Vendored",
            "com.acme.Installed",
            "com.acme.Generated",
        )
        == []
    )


@pytest.mark.asyncio
async def test_project_is_listed_once_per_resolver(tmp_path, monkeypatch):
    walks = []
    walk = file_patterns.walk_directory_tree

    def counting_walk(*args, **kwargs):
        walks.append(args)
        return walk(*args, **kwargs)

    monkeypatch.setattr(file_patterns, "walk_directory_tree", counting_walk)
    clock = "common/src/main/java/com/acme/Clock.java"
    source = "app/src/main/java/com/acme/app/App.java"
    content = "import java.util.List;\nimport com.acme.Clock;\n"
    resolver = ImportResolverService(ParserFactory())

    assert await resolver.resolve_imports(source, content, tmp_path) == []
    assert len(walks) == 1

    # Clearing the resolver picks up files added since
    _touch(tmp_path, clock)
    resolver.clear_cache()
    assert await resolver.resolve_imports(source, content, tmp_path) == [
        tmp_path / clock
    ]
    assert len(walks) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "imported", ["com.acme.model.Order", "com.acme.model.Order.Status"]
)
async def test_kotlin_file_name_is_not_proof_of_a_declaration(tmp_path, imported):
    other = "src/main/kotlin/com/acme/model/Order.kt"
    models = "src/main/kotlin/com/acme/model/Models.kt"
    _touch(tmp_path, other, models)
    (tmp_path / other).write_text("class Other { class Status }\n")
    (tmp_path / models).write_text("class Order { class Status }\n")

    source = "src/main/kotlin/com/acme/app/App.kt"
    assert await _resolve(tmp_path, source, imported) == [models]


@pytest.mark.asyncio
async def test_kotlin_top_level_function_resolves_by_file_name(tmp_path):
    helpers = "src/main/kotlin/com/acme/util/format.kt"
    _touch(tmp_path, helpers)
    (tmp_path / helpers).write_text("fun format(value: Int) = value.toString()\n")

    source = "src/main/kotlin/com/acme/app/App.kt"
    assert await _resolve(tmp_path, source, "com.acme.util.format") == [helpers]


@pytest.mark.asyncio
async def test_annotation_on_the_line_of_a_kotlin_class(tmp_path):
    order = "src/main/kotlin/com/acme/model/Order.kt"
    _touch(tmp_path, order)
    (tmp_path / order).write_text('@Table(name = "orders") class Order { class Id }\n')

    source = "src/main/kotlin/com/acme/app/App.kt"
    assert await _resolve(tmp_path, source, "com.acme.model.Order.Id") == [order]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "root", ["common/src/test/java", "common/src/integrationTest/java", "common/src"]
)
async def test_other_modules_have_the_same_source_roots(tmp_path, root):
    clock = f"{root}/com/acme/Clock.java"
    _touch(tmp_path, clock)

    source = "app/src/main/java/com/acme/app/App.java"
    assert await _resolve(tmp_path, source, "com.acme.Clock") == [clock]


@pytest.mark.asyncio
async def test_main_of_another_module_wins_over_its_tests(tmp_path):
    main = "common/src/main/java/com/acme/Clock.java"
    _touch(tmp_path, "common/src/androidTest/java/com/acme/Clock.java", main)

    source = "app/src/main/java/com/acme/app/App.java"
    assert await _resolve(tmp_path, source, "com.acme.Clock") == [main]


@pytest.mark.asyncio
async def test_upper_case_extension(tmp_path):
    clock = "common/src/main/java/com/acme/Clock.JAVA"
    _touch(tmp_path, clock)

    source = "app/src/main/java/com/acme/app/App.java"
    assert await _resolve(tmp_path, source, "com.acme.Clock") == [clock]


@pytest.mark.asyncio
async def test_files_excluded_in_the_config_are_not_targets(tmp_path):
    kept = "kept/src/main/java/com/acme/Config.java"
    _touch(tmp_path, "attic/src/main/java/com/acme/Config.java", kept)

    resolver = ImportResolverService(
        ParserFactory(), IndexingConfig(exclude=["**/attic/**"])
    )
    paths = await resolver.resolve_imports(
        "app/src/main/java/com/acme/app/App.java",
        "import com.acme.Config;\n",
        tmp_path,
    )

    assert paths == [tmp_path / kept]


@pytest.mark.asyncio
async def test_declarations_are_read_once(tmp_path, monkeypatch):
    models = "src/main/kotlin/com/acme/model/Models.kt"
    _touch(tmp_path, models)
    (tmp_path / models).write_text("class Item\n")
    reads = []
    read_text = Path.read_text

    def counting_read(path, *args, **kwargs):
        if path.suffix == ".kt":
            reads.append(path)
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counting_read)
    source = "src/main/kotlin/com/acme/app/App.kt"
    imports = ("com.acme.model.Order", "com.acme.model.Order as Purchase")

    assert await _resolve(tmp_path, source, *imports) == []
    assert len(reads) == 1
