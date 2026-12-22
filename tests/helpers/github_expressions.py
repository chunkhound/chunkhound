"""Render the tiny GitHub Actions expression subset the CI workflows use.

Only the ``concurrency:`` strings need this: the workflow contracts under
``tests/`` assert behaviour, and everything else in ``ci.yml`` that is guarded
is pinned as the literal string it is written as, so there is no need to model
job ``if:`` conditions in Python.

Supported grammar: ``||``, ``&&``, ``==``, ``!=``, parentheses, single-quoted
string literals, ``true``/``false``/``null`` and dotted context references.
Anything else raises :class:`UnsupportedExpressionError`, so an expression a
contract test cannot model fails loudly instead of passing by accident.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

__all__ = [
    "UnknownContextError",
    "UnsupportedExpressionError",
    "render_template",
]


class UnsupportedExpressionError(ValueError):
    """The expression uses syntax this evaluator does not model."""


class UnknownContextError(KeyError):
    """The expression reads a context value the caller did not supply."""


class _Token(NamedTuple):
    kind: str
    value: str


_TOKEN = re.compile(
    r"\s*(?:"
    r"'(?P<string>(?:''|[^'])*)'"
    r"|(?P<name>[A-Za-z_][A-Za-z0-9_.]*)"
    r"|(?P<operator>\|\||&&|==|!=|\(|\))"
    r")"
)
_TEMPLATE_EXPRESSION = re.compile(r"\$\{\{(.*?)\}\}", re.DOTALL)


def _tokenize(expression: str) -> list[_Token]:
    tokens: list[_Token] = []
    position = 0
    while position < len(expression):
        match = _TOKEN.match(expression, position)
        if match is None:
            if not expression[position:].strip():
                break
            remainder = expression[position : position + 24]
            raise UnsupportedExpressionError(
                f"unexpected token at {position}: {remainder!r}"
            )
        position = match.end()
        kind = match.lastgroup
        if kind is None:  # pragma: no cover - every alternative is named
            raise UnsupportedExpressionError(f"unparsable token: {match.group(0)!r}")
        tokens.append(_Token(kind, match.group(kind)))
    return tokens


def _truthy(value: Any) -> bool:
    """GitHub truthiness: non-empty strings (even "false") are truthy."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, int):
        return value != 0
    if isinstance(value, str):
        return value != ""
    return True


def _text(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    return str(value)


def _comparable(value: Any) -> str:
    """GitHub compares strings case-insensitively and coerces other scalars."""
    return _text(value).lower()


def _lookup(context: Mapping[str, Any], name: str) -> Any:
    if name in context:  # flat keys such as "github.event_name"
        return context[name]
    value: Any = context
    for part in name.split("."):
        if isinstance(value, Mapping) and part in value:
            value = value[part]
        else:
            raise UnknownContextError(name)
    return value


class _Parser:
    def __init__(self, tokens: Sequence[_Token], context: Mapping[str, Any]) -> None:
        self._tokens = tokens
        self._position = 0
        self._context = context

    def parse(self) -> Any:
        value = self._or()
        if self._position != len(self._tokens):
            trailing = " ".join(token.value for token in self._tokens[self._position :])
            raise UnsupportedExpressionError(f"trailing tokens: {trailing!r}")
        return value

    def _peek(self) -> _Token | None:
        if self._position < len(self._tokens):
            return self._tokens[self._position]
        return None

    def _accept(self, kind: str, value: str | None = None) -> _Token | None:
        token = self._peek()
        if token is not None and token.kind == kind:
            if value is None or token.value == value:
                self._position += 1
                return token
        return None

    def _or(self) -> Any:
        value = self._and()
        while self._accept("operator", "||"):
            alternative = self._and()
            value = value if _truthy(value) else alternative
        return value

    def _and(self) -> Any:
        value = self._comparison()
        while self._accept("operator", "&&"):
            alternative = self._comparison()
            value = alternative if _truthy(value) else value
        return value

    def _comparison(self) -> Any:
        value = self._unary()
        operator = self._accept("operator", "==") or self._accept("operator", "!=")
        if operator is None:
            return value
        other = self._unary()
        equal = _comparable(value) == _comparable(other)
        return equal if operator.value == "==" else not equal

    def _unary(self) -> Any:
        if self._accept("operator", "("):
            value = self._or()
            if not self._accept("operator", ")"):
                raise UnsupportedExpressionError("unbalanced parentheses")
            return value
        return self._primary()

    def _primary(self) -> Any:
        token = self._peek()
        if token is None:
            raise UnsupportedExpressionError("unexpected end of expression")
        if token.kind == "string":
            self._position += 1
            return token.value.replace("''", "'")
        if token.kind != "name":
            raise UnsupportedExpressionError(f"unexpected token {token.value!r}")
        self._position += 1
        if token.value == "true":
            return True
        if token.value == "false":
            return False
        if token.value == "null":
            return None
        return _lookup(self._context, token.value)


def _evaluate(expression: str, context: Mapping[str, Any]) -> Any:
    return _Parser(_tokenize(expression), context).parse()


def render_template(template: str, context: Mapping[str, Any]) -> str:
    """Render a workflow value, evaluating every embedded ``${{ }}`` expression."""

    def replace(match: re.Match[str]) -> str:
        return _text(_evaluate(match.group(1), context))

    return _TEMPLATE_EXPRESSION.sub(replace, template)
