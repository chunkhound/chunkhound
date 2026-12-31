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
    ],
)
def test_renumbering_citations_leaves_code_unchanged(code: str) -> None:
    assert _renumber(f"See [1].\n\n{code}") == f"See [4].\n\n{code}"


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
        ("```python\nx = parts[1]  # [1]", "```python\nx = parts[1]  # [4]"),
    ],
)
def test_citations_are_renumbered_in_text_and_code(text: str, expected: str) -> None:
    assert _renumber(text) == expected


def test_sorting_citations_leaves_code_unchanged() -> None:
    answer = (
        f"See [3][1], `grid[1][0]`.\n\n{CODE}\n\n```c\nreturn m[3][2]; // [2][1]\n```"
    )

    assert _sort(answer) == (
        f"See [1][3], `grid[1][0]`.\n\n{CODE}\n\n```c\nreturn m[3][2]; // [1][2]\n```"
    )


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
