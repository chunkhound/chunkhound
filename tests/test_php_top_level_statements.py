"""Code that a PHP file runs when it is loaded is searchable.

Route files, plugin bootstraps and scripts consist mostly of top-level
statements, so those must produce chunks next to functions and classes.
"""

from pathlib import Path

import pytest

from chunkhound.core.types.common import Language
from chunkhound.parsers.parser_factory import ParserFactory, get_parser_factory
from chunkhound.services.research.shared.import_resolver import ImportResolverService

ROUTES = """<?php

use Illuminate\\Support\\Facades\\Route;

require_once __DIR__ . '/helpers.php';
define('APP_ROOT', __DIR__);

register_routes();

Route::get('/users', [UserController::class, 'index'])->name('users.index');

Route::middleware('auth')->group(function () {
    if (config('app.beta')) {
        Route::post('/beta', fn () => 'ok');
    }
});

if (!function_exists('late')) {
    function late() {
        if (PHP_SAPI === 'cli') {
            return 1;
        }
    }
} else {
    trigger_error('late() exists');
}

try {
    boot();
} catch (Exception $e) {
    report($e);
}

echo "ready";
"""


def _parse(code: str):
    parser = ParserFactory().create_parser(Language.PHP)
    return parser.parse_content(code, Path("test.php"), file_id=1)


@pytest.mark.parametrize(
    "code",
    [ROUTES, ROUTES.replace("use Ill", "namespace App;\n\nuse Ill")],
    ids=["global", "namespaced"],
)
def test_top_level_code_is_chunked_once(code):
    chunks = _parse(code)

    for text in (
        "require_once __DIR__ . '/helpers.php'",
        "define('APP_ROOT', __DIR__)",
        "register_routes();",
        "Route::get('/users'",
        "Route::middleware('auth')",
        "Route::post('/beta'",
        "if (!function_exists('late'))",
        "function late()",
        "trigger_error('late() exists')",
        "boot();",
        "report($e);",
        'echo "ready"',
    ):
        assert sum(text in c.code for c in chunks) == 1, text


@pytest.mark.parametrize(
    ("statement", "name"),
    [
        ("add_action('init', 'my_init');", 'add_action("init")'),
        ("register_routes();", "register_routes"),
        ("$app->handle(...);", "$app->handle"),
        ("$f = function () { if (true) { go(); } };", "$f"),
        ('$app->get("/", $home)->name("home");', '$app->get("/")'),
        ("Route::resource($name, Photos::class);", "Route::resource"),
        ("$config = ['debug' => true];", "$config"),
        ("$app->debug = true;", "$app->debug"),
        ("(function () { boot(); })();", "statement_line_2"),
        ("foreach ($jobs as $job) { $job->run(); }", "statement_line_2"),
    ],
)
def test_statement_names(statement, name):
    assert [c.symbol for c in _parse(f"<?php\n{statement}\n")] == [name]


def test_printed_variables_in_a_template_are_not_chunks():
    assert _parse("<h1><?= $title ?></h1>\n<p><?= $body; ?></p>\n") == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "include",
    [
        "require __DIR__ . '/lib/db.php';",
        "require_once dirname(__FILE__).'/lib/db.php';",
        'include("./lib/db.php");',
        "include_once 'lib/db.php';",
    ],
)
async def test_includes_resolve_to_project_files(tmp_path, include):
    target = tmp_path / "app" / "lib" / "db.php"
    target.parent.mkdir(parents=True)
    target.write_text("<?php\n")

    resolver = ImportResolverService(get_parser_factory())
    resolved = await resolver.resolve_imports(
        "app/index.php", f"<?php\n{include}\n", tmp_path
    )

    assert resolved == [target]


@pytest.mark.asyncio
async def test_includes_outside_the_project_are_not_resolved(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "secret.php"
    outside.write_text("<?php\n")
    code = f"<?php\nrequire '../secret.php';\nrequire '{outside.as_posix()}';\n"

    resolver = ImportResolverService(get_parser_factory())
    resolved = await resolver.resolve_imports("index.php", code, project)

    assert resolved == []
