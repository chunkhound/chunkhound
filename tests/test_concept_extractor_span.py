"""A mapping can widen a chunk beyond its definition node."""

from chunkhound.core.types.common import Language
from chunkhound.parsers.concept_extractor import ConceptExtractor
from chunkhound.parsers.parser_factory import get_parser_factory
from chunkhound.parsers.universal_engine import UniversalConcept


class SpanningMapping:
    """Takes the statements around a function as part of it."""

    def get_query_for_concept(self, concept):
        if concept == UniversalConcept.DEFINITION:
            return "(function_definition) @definition"
        return None

    def extract_name(self, concept, captures, content):
        return "f"

    def extract_content(self, concept, captures, content):
        node = captures["definition"]
        captures["definition_start"] = node.prev_named_sibling
        captures["definition_end"] = node.next_named_sibling
        start = captures["definition_start"].start_byte
        return content[start : captures["definition_end"].end_byte].decode()

    def extract_metadata(self, concept, captures, content):
        return {}

    def extract_constants(self, concept, captures, content):
        return None


def test_captures_added_by_extract_content_set_the_line_span():
    engine = get_parser_factory().create_parser(Language.PYTHON).engine
    source = "x = 1\ndef f():\n    pass\ny = 2\n"
    extractor = ConceptExtractor(engine, SpanningMapping())

    [chunk] = extractor.extract_concept(
        engine.parse_to_ast(source).root_node,
        source.encode(),
        UniversalConcept.DEFINITION,
    )

    assert (chunk.start_line, chunk.end_line) == (1, 4)
    assert chunk.content == source.rstrip("\n")
