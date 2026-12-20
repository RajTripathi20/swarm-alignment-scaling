"""Policy DSL lexer, parser, and wildcard pattern evaluator for alignguard."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


class PolicySyntaxError(ValueError):
    """Raised when a policy DSL rule cannot be parsed."""


def match_pattern(pattern: str, text: str) -> bool:
    """Match a glob-style pattern (`*` any chars, `?` single char) against `text`."""
    regex_parts: list[str] = []
    for ch in pattern:
        if ch == "*":
            regex_parts.append("(.*)*")
        elif ch == "?":
            regex_parts.append(".")
        else:
            regex_parts.append(ch)
    rx = "".join(regex_parts)
    return re.search(rx, text) is not None


_TOKEN_RE = re.compile(
    r'\s*(?:(\()|(\))|(==)|(\bAND\b|\bOR\b|\bNOT\b|\bGLOB\b)|"([^"]*)"|([A-Za-z_][A-Za-z0-9_.-]*))',
    re.IGNORECASE,
)


def _tokenize(rule: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(rule):
        if rule[pos].isspace():
            pos += 1
            continue
        m = _TOKEN_RE.match(rule, pos)
        if not m:
            raise PolicySyntaxError(f"Unexpected character at offset {pos}: {rule[pos:pos + 12]!r}")
        pos = m.end()
        if m.group(1):
            tokens.append(("LPAREN", "("))
        elif m.group(2):
            tokens.append(("RPAREN", ")"))
        elif m.group(3):
            tokens.append(("EQ", "=="))
        elif m.group(4):
            kw = m.group(4).upper()
            tokens.append((kw, kw))
        elif m.group(5) is not None:
            tokens.append(("STRING", m.group(5)))
        elif m.group(6):
            tokens.append(("IDENT", m.group(6)))
    return tokens


@dataclass
class CompiledRule:
    source: str
    ast: tuple[Any, ...]


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def consume(self, expected: str | None = None) -> tuple[str, str]:
        tok = self.peek()
        if tok is None:
            raise PolicySyntaxError("Unexpected end of policy expression")
        if expected is not None and tok[0] != expected:
            raise PolicySyntaxError(f"Expected {expected}, got {tok[0]} ({tok[1]!r})")
        self.pos += 1
        return tok

    def parse(self) -> tuple[Any, ...]:
        node = self._parse_binary()
        if self.peek() is not None:
            raise PolicySyntaxError(f"Trailing token: {self.peek()}")
        return node

    def _parse_binary(self) -> tuple[Any, ...]:
        node = self._parse_atom()
        while (tok := self.peek()) is not None and tok[0] in ("AND", "OR"):
            op = self.consume()[0]
            rhs = self._parse_atom()
            node = (op, node, rhs)
        return node

    def _parse_atom(self) -> tuple[Any, ...]:
        tok = self.peek()
        if tok is None:
            raise PolicySyntaxError("Expected predicate or expression")
        if tok[0] == "NOT":
            self.consume("NOT")
            return ("NOT", self._parse_binary())
        if tok[0] == "LPAREN":
            self.consume("LPAREN")
            inner = self._parse_binary()
            self.consume("RPAREN")
            return inner
        field = self.consume("IDENT")[1]
        op_tok = self.consume()
        if op_tok[0] not in ("EQ", "GLOB"):
            raise PolicySyntaxError(f"Expected '==' or 'GLOB', got {op_tok[1]!r}")
        val = self.consume("STRING")[1]
        return (op_tok[0], field, val)


def compile_rule(rule_str: str) -> CompiledRule:
    tokens = _tokenize(rule_str)
    if not tokens:
        raise PolicySyntaxError("Empty policy rule")
    return CompiledRule(source=rule_str, ast=_Parser(tokens).parse())


def _eval_ast(node: tuple[Any, ...], ctx: dict[str, str]) -> bool:
    op = node[0]
    if op == "EQ":
        return str(ctx.get(node[1], "")) == node[2]
    if op == "GLOB":
        return match_pattern(node[2], str(ctx.get(node[1], "")))
    if op == "NOT":
        return not _eval_ast(node[1], ctx)
    if op == "AND":
        return _eval_ast(node[1], ctx) and _eval_ast(node[2], ctx)
    if op == "OR":
        return _eval_ast(node[1], ctx) or _eval_ast(node[2], ctx)
    raise PolicySyntaxError(f"Unknown AST op: {op!r}")


def evaluate_rule(rule: str | CompiledRule, context: dict[str, str]) -> bool:
    compiled = compile_rule(rule) if isinstance(rule, str) else rule
    return _eval_ast(compiled.ast, context)
