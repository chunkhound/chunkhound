"""Checks on the tree-sitter queries defined by the language mappings."""

import re

import pytest
from tree_sitter import Parser, Query, QueryCursor

from chunkhound.core.types.common import Language
from chunkhound.parsers.mapping_adapter import MappingAdapter
from chunkhound.parsers.parser_factory import LANGUAGE_CONFIGS
from chunkhound.parsers.universal_engine import UniversalConcept

# The escapes that mean something in a query string. Before any other character
# tree-sitter drops the backslash, so "\." reaches the regex engine as ".".
QUERY_ESCAPES = set('nrt0"\\')


def _queries(language: Language) -> dict[str, str]:
    mapping = LANGUAGE_CONFIGS[language].mapping_class()
    adapter = MappingAdapter(mapping)
    queries = {c.name: adapter.get_query_for_concept(c) for c in UniversalConcept}
    for name in dir(mapping):
        if re.fullmatch(r"get_\w+_query", name):
            queries[name] = getattr(mapping, name)()
    return {name: query for name, query in queries.items() if query}


@pytest.mark.parametrize("language", LANGUAGE_CONFIGS, ids=lambda lang: lang.value)
def test_queries_have_no_escape_that_loses_its_backslash(language):
    lost = {
        name: escaped
        for name, query in _queries(language).items()
        if (escaped := set(re.findall(r"\\(.)", query)) - QUERY_ESCAPES)
    }
    assert lost == {}


@pytest.mark.parametrize("language", [Language.JAVASCRIPT, Language.JSX])
def test_jsdoc_query_matches_only_jsdoc_comments(language):
    config = LANGUAGE_CONFIGS[language]
    grammar = config.get_tree_sitter_language()
    tree = Parser(grammar).parse(b"/** doc */\n/* block */\n// line\n")
    query = Query(grammar, config.mapping_class().get_docstring_query())
    captures = QueryCursor(query).captures(tree.root_node)
    assert [node.text for node in captures["jsdoc"]] == [b"/** doc */"]
