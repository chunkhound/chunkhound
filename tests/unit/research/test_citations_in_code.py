"""Research reports renumber and sort their citations, not the code they quote."""

import pytest

from chunkhound.services.research.models import ResearchContext
from chunkhound.services.research.shared.citation_manager import CitationManager
from chunkhound.services.research.v1.quality_validator import QualityValidator
from chunkhound.services.research.v1.synthesis_engine import SynthesisEngine
from tests.unit.research.conftest import FakeParent

CLUSTER_FILES = {"net.py": 1, "parse.py": 2, "run.py": 3}
GLOBAL_FILES = {
    "a.py": 1,
    "b.py": 2,
    "c.py": 3,
    "net.py": 4,
    "parse.py": 5,
    "run.py": 6,
}

CODE = """\
```python
host, port = parts[0], int(parts[1])
cell = grid[2][1]
name = load(path)[1]
axes = [1]
return [2]
```"""


def _renumber(text: str) -> str:
    return CitationManager().remap_cluster_citations(text, CLUSTER_FILES, GLOBAL_FILES)


def _sort(text: str) -> str:
    return QualityValidator(llm_manager=None).validate_citations(text, chunks=[])


@pytest.mark.parametrize(
    "code",
    [
        CODE,
        CODE.replace("```", "~~~~"),
        CODE.replace("\n", "\n   "),
        CODE.replace("\n", "\n> ").replace("```python", "> ```python"),
        CODE.removesuffix("```"),
        "```go\nvar sums [2]int\n```",
        "The port is `parts[1]`.",
        "The port is ``parts[1]``.",
        "It starts with `axes = [1]`.",
        # A 4-space indented ``` is content of the fence, not its end
        '```python\ns = """\n    ```\ngrid[2][1]\n"""\n```',
        # A # inside a string is no comment, so the list after it stays
        '```python\nvalues = (" # ",) + ( [2][0],)\n```',
        "```js\nconst first = () => [1][0];\n```",
        "```python\nmatrix = [\n    [1],\n]\n```",
        "~~~python `foo`\nparts[1]\n~~~",
        "Use `x = parts[1]\n   and grid[2][1]` here.",
        # Python floor division, not a "//" comment: 10 // [2][0] is 5
        "```python\nvalue = 10 // [2][0]\n```",
        # A subscript chain in code may have a space between its brackets
        "```python\nvalue = grid[2] [1][0]\n```",
        # A blank line inside a list literal, and a list after "*", are code
        "```python\nvalues = [\n\n    [2][0],\n]\nvalue = 2 * [2][0]\n```",
        "- ```python\n  grid[2][1]\n  ```",
        '```python\nmsg = "index [1] out of range"\n```',
        "    code_block\n\n    parts[1]\n",
        "Use ````grid[2][1]\n    ``` example````.",
    ],
    ids=[
        "fence",
        "tildes",
        "indented",
        "quoted",
        "unclosed",
        "array type",
        "code span",
        "double backticks",
        "list in code span",
        "indented backticks in a string",
        "hash in a string",
        "arrow return",
        "list on following lines",
        "tilde fence with backtick info",
        "multiline code span",
        "floor division",
        "space between subscripts",
        "list across blank line and after operator",
        "fence opened on a list item",
        "bracket run in a string literal",
        "indented code block",
        "four-backtick span holding a fence",
    ],
)
def test_renumbering_citations_leaves_code_unchanged(code: str) -> None:
    assert _renumber(f"See [1].\n\n{code}") == f"See [4].\n\n{code}"
    assert _sort(f"See [3][1].\n\n{code}") == f"See [1][3].\n\n{code}"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Splits [1] and parses [2][3].", "Splits [4] and parses [5][6]."),
        ("The parser[1] splits `parts[1]`[2].", "The parser[4] splits `parts[1]`[5]."),
        ("Cited as `[1]`.", "Cited as `[4]`."),
        ("[1](net.py) and [2]: parse.py", "[4](net.py) and [5]: parse.py"),
        ("`timeout = 5.0s (LIMIT) [1]`", "`timeout = 5.0s (LIMIT) [4]`"),
        ("Unknown [9] and footnote[^1]", "Unknown [9] and footnote[^1]"),
        # The synthesis prompt shows citations in code comments
        (
            "```python\nwhile parts[1]:  # [1]\n    break  # [2], [3]\n```\nEnds [1].",
            "```python\nwhile parts[1]:  # [4]\n    break  # [5], [6]\n```\nEnds [4].",
        ),
        ("```\n│ Parser [2][1] │\n```", "```\n│ Parser [5][4] │\n```"),
        # Comment markers and diagram glyphs may touch the citation
        ("```\n│[2][1]│\n```", "```\n│[5][4]│\n```"),
        ("```python\nx = 1  #[1]\n```", "```python\nx = 1  #[4]\n```"),
        ("```c\nf(); //[2][1]\n```", "```c\nf(); //[5][4]\n```"),
        ("```c\nint n; /* [1] */\n```", "```c\nint n; /* [4] */\n```"),
        ("```python\nx = parts[1]  # [1]", "```python\nx = parts[1]  # [4]"),
        # A comment marker need not have spaces around it in labelled code
        ("```python\nwhile ready:#[2][1]\n```", "```python\nwhile ready:#[5][4]\n```"),
        ("```c\nf();/*[2][1]*/\n```", "```c\nf();/*[5][4]*/\n```"),
        ("```sql\nSELECT 1; --[1]\n```", "```sql\nSELECT 1; --[4]\n```"),
        # An unclosed fence in a block quote ends with the quote
        (
            "> ```python\n> grid[2][1]\n\nSee parser[2] and module[2][1].",
            "> ```python\n> grid[2][1]\n\nSee parser[5] and module[5][4].",
        ),
        # An unbalanced "(" in a diagram does not shield the labels after it
        (
            "```\nmain (entry\nParser [2][1]\n| [3] |\n```",
            "```\nmain (entry\nParser [5][4]\n| [6] |\n```",
        ),
        # Escaped backticks are prose, not a span
        ("Literal \\`parts[2]\\`.", "Literal \\`parts[5]\\`."),
    ],
)
def test_citations_are_renumbered_in_text_and_code(text: str, expected: str) -> None:
    assert _renumber(text) == expected


def test_sorting_citations_leaves_code_unchanged() -> None:
    answer = (
        f"See [3][1], `grid[1][0]`.\n\n{CODE}\n\n"
        "```c\nreturn m[3][2]; //[2][1]\n```\n\n```\n│[2][1]│\n```\n\n"
        "```python\nwhile ready:#[2][1]\n```\n\n```c\nf();/*[2][1]*/\n```\n\n"
        "> ```python\n> grid[2][1]\n\nSee parser[2] and module[2][1]."
    )

    assert _sort(answer) == (
        f"See [1][3], `grid[1][0]`.\n\n{CODE}\n\n"
        "```c\nreturn m[3][2]; //[1][2]\n```\n\n```\n│[1][2]│\n```\n\n"
        "```python\nwhile ready:#[1][2]\n```\n\n```c\nf();/*[1][2]*/\n```\n\n"
        "> ```python\n> grid[2][1]\n\nSee parser[2] and module[1][2]."
    )


# Each case was reported against 529d1618: (markdown, renumbered, sorted). The
# citation run [2][1] in a comment or in prose is rewritten; [2][0] is code.
@pytest.mark.parametrize(
    ("text", "renumbered", "sorted_"),
    [
        # A trailing comment after "[" must not hide the open list
        (
            "```python\nvalues = [  # [2][1]\n    [2][0],\n]\n```",
            "```python\nvalues = [  # [5][4]\n    [2][0],\n]\n```",
            "```python\nvalues = [  # [1][2]\n    [2][0],\n]\n```",
        ),
        # Same after a block comment and after a comma
        (
            "```c\ng(a, /* [2][1] */\n    [2][0]);\nf(a, // [2][1]\n  [2][0]);\n```",
            "```c\ng(a, /* [5][4] */\n    [2][0]);\nf(a, // [5][4]\n  [2][0]);\n```",
            "```c\ng(a, /* [1][2] */\n    [2][0]);\nf(a, // [1][2]\n  [2][0]);\n```",
        ),
        # A bare CR is a CommonMark line break; indexing by LF alone raised IndexError
        (
            "See [2].\r\r```python\rgrid[2][1]\r```",
            "See [5].\r\r```python\rgrid[2][1]\r```",
            "See [2].\r\r```python\rgrid[2][1]\r```",
        ),
        (
            "See [2].\r\n\n```python\rx = 1  # [2][1]\rgrid[2][1]\r```\r\nEnds [1].",
            "See [5].\r\n\n```python\rx = 1  # [5][4]\rgrid[2][1]\r```\r\nEnds [4].",
            "See [2].\r\n\n```python\rx = 1  # [1][2]\rgrid[2][1]\r```\r\nEnds [1].",
        ),
        # A backtick in a link destination opens no span; the real span after it is code
        (
            "See [link](a`b) and `grid[2][1]`.",
            "See [link](a`b) and `grid[2][1]`.",
            "See [link](a`b) and `grid[2][1]`.",
        ),
        # C++ digit separator: the apostrophe of 1'000 opens no character literal
        (
            "```cpp\nauto n = 1'000; // [2][1]\n```",
            "```cpp\nauto n = 1'000; // [5][4]\n```",
            "```cpp\nauto n = 1'000; // [1][2]\n```",
        ),
        # A line that starts with "*" continues no comment unless one is open
        (
            "```js\nconst result = 2\n  * [2][0];\n```",
            "```js\nconst result = 2\n  * [2][0];\n```",
            "```js\nconst result = 2\n  * [2][0];\n```",
        ),
        # Template literals span lines and hold text
        (
            "```js\nconst m = `idx [2][1]\nmore [2][0]`; // [2][1]\n```",
            "```js\nconst m = `idx [2][1]\nmore [2][0]`; // [5][4]\n```",
            "```js\nconst m = `idx [2][1]\nmore [2][0]`; // [1][2]\n```",
        ),
        # Spaced subscripts and array declarators in labelled code
        (
            "```c\nint scores [2];\n```\n```go\nvar a [2] int\n```\n"
            "```python\nv = grid [1][0]  # [2][1]\n```",
            "```c\nint scores [2];\n```\n```go\nvar a [2] int\n```\n"
            "```python\nv = grid [1][0]  # [5][4]\n```",
            "```c\nint scores [2];\n```\n```go\nvar a [2] int\n```\n"
            "```python\nv = grid [1][0]  # [1][2]\n```",
        ),
        # Arithmetic operands in code spans and unlabelled fences; the arrow
        # label after "-->" is still a citation
        (
            "Use `2 * [2][0]` and `n % [2][0]`.\n\n"
            "```\nx = 2 * [2][0]\nA --> [2]\n```",
            "Use `2 * [2][0]` and `n % [2][0]`.\n\n"
            "```\nx = 2 * [2][0]\nA --> [5]\n```",
            "Use `2 * [2][0]` and `n % [2][0]`.\n\n"
            "```\nx = 2 * [2][0]\nA --> [2]\n```",
        ),
        # A "{" that ends a line opens a set literal in labelled code
        (
            "```python\nflags = {\n    [2][0],\n}\nx = 1  # [2][1]\n```",
            "```python\nflags = {\n    [2][0],\n}\nx = 1  # [5][4]\n```",
            "```python\nflags = {\n    [2][0],\n}\nx = 1  # [1][2]\n```",
        ),
        # A docstring cut before its closing quotes hides nothing after it
        (
            "```python\ns = \'\'\'\nparts[1]  # [2][1]\n```",
            "```python\ns = \'\'\'\nparts[1]  # [5][4]\n```",
            "```python\ns = \'\'\'\nparts[1]  # [1][2]\n```",
        ),
        # A comment-only line keeps the open list of an unlabelled fence
        (
            "```\nvalues = [\n    # [2][1]\n    [2][0],\n]\n```",
            "```\nvalues = [\n    # [5][4]\n    [2][0],\n]\n```",
            "```\nvalues = [\n    # [1][2]\n    [2][0],\n]\n```",
        ),
    ],
    ids=[
        "list opened before a line comment",
        "comma before a block or line comment",
        "bare CR line breaks",
        "mixed CRLF, CR and LF",
        "backtick in a link destination",
        "C++ digit separator",
        "leading multiplication",
        "template literal",
        "spaced subscripts and declarators",
        "arithmetic operands in spans and unlabelled fences",
        "brace opens a set literal",
        "unclosed triple quote",
        "comment-only line in an unlabelled fence",
    ],
)
def test_code_structure_survives_comments_line_breaks_and_literals(
    text: str, renumbered: str, sorted_: str
) -> None:
    assert _renumber(text) == renumbered
    assert _sort(text) == sorted_


@pytest.mark.asyncio
async def test_final_synthesis_gets_the_code_that_clusters_quoted(
    capturing_llm_manager,
) -> None:
    llm_manager, provider = capturing_llm_manager
    engine = SynthesisEngine(llm_manager, None, FakeParent(provider=None))

    await engine._reduce_synthesis(
        cluster_results=[
            {
                "summary": f"The port is split off in parse.py [2].\n\n{CODE}",
                "file_paths": list(CLUSTER_FILES),
                "file_reference_map": CLUSTER_FILES,
            }
        ],
        all_chunks=[],
        all_files=dict.fromkeys(GLOBAL_FILES, ""),
        context=ResearchContext(root_query="synthesis architecture overview"),
        synthesis_budgets={"output_tokens": 10_000},
    )

    prompt = provider.calls[0]["prompt"]
    assert f"The port is split off in parse.py [5].\n\n{CODE}" in prompt
