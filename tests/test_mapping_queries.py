"""Checks on the tree-sitter queries defined by the language mappings."""

import pytest
from tree_sitter import Parser, Query, QueryCursor

from chunkhound.core.types.common import Language
from chunkhound.parsers.parser_factory import LANGUAGE_CONFIGS


@pytest.mark.parametrize("language", [Language.JAVASCRIPT, Language.JSX])
def test_jsdoc_query_matches_only_jsdoc_comments(language):
    config = LANGUAGE_CONFIGS[language]
    grammar = config.get_tree_sitter_language()
    tree = Parser(grammar).parse(b"/** doc */\n/* block */\n// line\n")
    query = Query(grammar, config.mapping_class().get_docstring_query())
    captures = QueryCursor(query).captures(tree.root_node)
    assert [node.text for node in captures["jsdoc"]] == [b"/** doc */"]
