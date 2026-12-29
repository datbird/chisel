"""Safe recursive-descent parser for the Chisel modeling language."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

RESERVED_KEYWORDS = frozenset(
    {
        "import",
        "from",
        "def",
        "class",
        "for",
        "while",
        "if",
        "elif",
        "else",
        "try",
        "except",
        "finally",
        "with",
        "as",
        "lambda",
        "return",
        "yield",
        "exec",
        "eval",
        "global",
        "nonlocal",
        "del",
        "assert",
        "raise",
        "pass",
        "break",
        "continue",
        "async",
        "await",
        "in",
        "is",
        "not",
        "and",
        "or",
    }
)

_ESCAPES = {"\\": "\\", "'": "'", '"': '"', "n": "\n", "t": "\t", "r": "\r"}
_SINGLE_OPS = frozenset("+-*/|&=()[],.")


class ParseError(Exception):
    """Syntax or safety error with 1-based line number."""

    def __init__(self, line: int, message: str):
        self.line = line
        self.message = message
        super().__init__(f"line {line}: {message}")


@dataclass(frozen=True)
class Token:
    kind: str
    value: Any
    line: int


@dataclass(frozen=True)
class Assign:
    name: str
    expr: Any
    line: int


@dataclass(frozen=True)
class ExprStmt:
    expr: Any
    line: int


@dataclass(frozen=True)
class BinOp:
    op: str
    left: Any
    right: Any
    line: int


@dataclass(frozen=True)
class Pipe:
    left: Any
    right: Any
    line: int


@dataclass(frozen=True)
class UnaryOp:
    op: str
    operand: Any
    line: int


@dataclass(frozen=True)
class Attr:
    obj: Any
    name: str
    line: int


@dataclass(frozen=True)
class Call:
    func: Any
    args: list[Any]
    kwargs: list[tuple[str, Any]]
    line: int


@dataclass(frozen=True)
class Index:
    obj: Any
    idx: Any
    line: int


@dataclass(frozen=True)
class Literal:
    value: int | float | str | bool | None
    line: int


@dataclass(frozen=True)
class Name:
    id: str
    line: int


@dataclass(frozen=True)
class ListLit:
    items: list[Any]
    line: int


@dataclass(frozen=True)
class TupleLit:
    items: list[Any]
    line: int


Stmt = Assign | ExprStmt


def _tokenize(source: str) -> list[Token]:
    text = source.replace("\r\n", "\n").replace("\r", "\n")
    tokens: list[Token] = []
    bracket_stack: list[tuple[str, int]] = []
    i = 0
    n = len(text)
    line = 1

    while i < n:
        ch = text[i]
        if ch in (" ", "\t"):
            i += 1
            continue
        if ch == "#":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "\n":
            if not bracket_stack and tokens and tokens[-1].kind != "NEWLINE":
                tokens.append(Token("NEWLINE", "\n", line))
            line += 1
            i += 1
            continue

        if ch in ("'", '"'):
            quote = ch
            start_line = line
            i += 1
            buf: list[str] = []
            closed = False
            while i < n:
                c = text[i]
                if c == "\n":
                    raise ParseError(start_line, "unterminated string literal")
                if c == quote:
                    i += 1
                    closed = True
                    break
                if c == "\\":
                    i += 1
                    if i >= n or text[i] == "\n":
                        raise ParseError(start_line, "unterminated escape in string")
                    esc = text[i]
                    if esc not in _ESCAPES:
                        raise ParseError(start_line, f"unsupported escape '\\{esc}'")
                    buf.append(_ESCAPES[esc])
                    i += 1
                    continue
                buf.append(c)
                i += 1
            if not closed:
                raise ParseError(start_line, "unterminated string literal")
            tokens.append(Token("STRING", "".join(buf), start_line))
            continue

        if ch.isdigit() or (ch == "." and i + 1 < n and text[i + 1].isdigit()):
            start = i
            is_float = False
            if ch == ".":
                is_float = True
                i += 1
                while i < n and (text[i].isdigit() or text[i] == "_"):
                    i += 1
            else:
                while i < n and (text[i].isdigit() or text[i] == "_"):
                    i += 1
                if i < n and text[i] == ".":
                    is_float = True
                    i += 1
                    while i < n and (text[i].isdigit() or text[i] == "_"):
                        i += 1
            if i < n and text[i] in ("e", "E"):
                is_float = True
                i += 1
                if i < n and text[i] in ("+", "-"):
                    i += 1
                exp_start = i
                while i < n and (text[i].isdigit() or text[i] == "_"):
                    i += 1
                if i == exp_start:
                    raise ParseError(line, "invalid numeric exponent")
            if i < n and (text[i].isalpha() or text[i] == "_"):
                raise ParseError(line, f"invalid number literal '{text[start:i + 1]}'")
            raw = text[start:i].replace("_", "")
            try:
                val: int | float = float(raw) if is_float else int(raw)
            except ValueError as exc:
                raise ParseError(line, f"invalid number literal '{text[start:i]}'") from exc
            tokens.append(Token("NUMBER", val, line))
            continue

        if ch.isalpha() or ch == "_":
            start = i
            i += 1
            while i < n and (text[i].isalnum() or text[i] == "_"):
                i += 1
            word = text[start:i]
            if word in RESERVED_KEYWORDS:
                raise ParseError(line, f"reserved keyword '{word}' is not allowed")
            if word.startswith("__"):
                raise ParseError(line, f"dunder name '{word}' is not allowed")
            if word == "True":
                tokens.append(Token("BOOL", True, line))
            elif word == "False":
                tokens.append(Token("BOOL", False, line))
            elif word == "None":
                tokens.append(Token("NONE", None, line))
            else:
                tokens.append(Token("NAME", word, line))
            continue

        if ch in ("(", "["):
            bracket_stack.append((")" if ch == "(" else "]", line))
            tokens.append(Token(ch, ch, line))
            i += 1
            continue

        if ch in (")", "]"):
            if not bracket_stack or bracket_stack[-1][0] != ch:
                raise ParseError(line, f"unmatched '{ch}'")
            bracket_stack.pop()
            tokens.append(Token(ch, ch, line))
            i += 1
            continue

        if ch in _SINGLE_OPS:
            if ch == "=" and i + 1 < n and text[i + 1] == "=":
                raise ParseError(line, "comparison operator '==' is not supported")
            if ch in ("*", "/") and i + 1 < n and text[i + 1] == ch:
                raise ParseError(line, f"operator '{ch}{ch}' is not supported")
            tokens.append(Token(ch, ch, line))
            i += 1
            continue

        raise ParseError(line, f"unexpected character '{ch}'")

    if bracket_stack:
        expected, open_line = bracket_stack[-1]
        raise ParseError(open_line, f"unclosed bracket, expected '{expected}'")

    tokens.append(Token("EOF", None, line))
    return tokens


class _Parser:
    def __init__(self, tokens: list[Token]):
        self.tokens = tokens
        self.pos = 0

    def peek(self, offset: int = 0) -> Token:
        idx = self.pos + offset
        if idx >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[idx]

    def advance(self) -> Token:
        tok = self.peek()
        self.pos += 1
        return tok

    def match(self, *kinds: str) -> Token | None:
        if self.peek().kind in kinds:
            return self.advance()
        return None

    def expect(self, kind: str, msg: str | None = None) -> Token:
        tok = self.peek()
        if tok.kind != kind:
            raise ParseError(tok.line, msg or f"expected '{kind}', got '{tok.kind}'")
        return self.advance()

    def parse_program(self) -> list[Stmt]:
        stmts: list[Stmt] = []
        while self.peek().kind != "EOF":
            while self.match("NEWLINE"):
                pass
            if self.peek().kind == "EOF":
                break
            stmts.append(self.parse_stmt())
            if self.peek().kind == "EOF":
                break
            if not self.match("NEWLINE"):
                tok = self.peek()
                raise ParseError(tok.line, f"unexpected token '{tok.value}'")
        return stmts

    def parse_stmt(self) -> Stmt:
        tok = self.peek()
        if tok.kind == "NAME" and self.peek(1).kind == "=":
            name_tok = self.advance()
            self.advance()  # '='
            expr = self.parse_add()
            return Assign(name_tok.value, expr, name_tok.line)
        expr = self.parse_add()
        return ExprStmt(expr, tok.line)

    def parse_add(self) -> Any:
        left = self.parse_mul()
        while (tok := self.match("+", "-", "&")) is not None:
            right = self.parse_mul()
            left = BinOp(tok.kind, left, right, tok.line)
        return left

    def parse_mul(self) -> Any:
        left = self.parse_pipe()
        while (tok := self.match("*", "/")) is not None:
            right = self.parse_pipe()
            left = BinOp(tok.kind, left, right, tok.line)
        return left

    def parse_pipe(self) -> Any:
        left = self.parse_unary()
        while (tok := self.match("|")) is not None:
            right = self.parse_unary()
            left = Pipe(left, right, tok.line)
        return left

    def parse_unary(self) -> Any:
        if (tok := self.match("+", "-")) is not None:
            operand = self.parse_unary()
            return UnaryOp(tok.kind, operand, tok.line)
        return self.parse_postfix()

    def parse_postfix(self) -> Any:
        expr = self.parse_primary()
        while True:
            tok = self.peek()
            if tok.kind == ".":
                dot = self.advance()
                attr_tok = self.expect("NAME", "expected attribute name after '.'")
                if attr_tok.value.startswith("_"):
                    raise ParseError(
                        attr_tok.line,
                        f"private/dunder attribute '{attr_tok.value}' is not allowed",
                    )
                expr = Attr(expr, attr_tok.value, dot.line)
            elif tok.kind == "(":
                expr = self._parse_call(expr)
            elif tok.kind == "[":
                open_tok = self.advance()
                idx = self.parse_add()
                self.expect("]", "expected ']' after index")
                expr = Index(expr, idx, open_tok.line)
            else:
                break
        return expr

    def _parse_call(self, func: Any) -> Call:
        open_tok = self.advance()
        args: list[Any] = []
        kwargs: list[tuple[str, Any]] = []
        seen_kw: set[str] = set()
        while self.peek().kind != ")":
            if self.peek().kind == "NAME" and self.peek(1).kind == "=":
                kw_tok = self.advance()
                self.advance()  # '='
                if kw_tok.value in seen_kw:
                    raise ParseError(kw_tok.line, f"duplicate keyword argument '{kw_tok.value}'")
                seen_kw.add(kw_tok.value)
                kwargs.append((kw_tok.value, self.parse_add()))
            else:
                if seen_kw:
                    raise ParseError(self.peek().line, "positional argument follows keyword argument")
                args.append(self.parse_add())
            if not self.match(","):
                break
        self.expect(")", "expected ')' after arguments")
        return Call(func, args, kwargs, open_tok.line)

    def parse_primary(self) -> Any:
        tok = self.peek()
        if tok.kind in ("NUMBER", "STRING", "BOOL", "NONE"):
            self.advance()
            return Literal(tok.value, tok.line)
        if tok.kind == "NAME":
            self.advance()
            return Name(tok.value, tok.line)
        if tok.kind == "(":
            open_tok = self.advance()
            if self.match(")"):
                return TupleLit([], open_tok.line)
            first = self.parse_add()
            if self.match(","):
                items = [first]
                while self.peek().kind != ")":
                    items.append(self.parse_add())
                    if not self.match(","):
                        break
                self.expect(")", "expected ')' after tuple")
                return TupleLit(items, open_tok.line)
            self.expect(")", "expected ')'")
            return first
        if tok.kind == "[":
            open_tok = self.advance()
            items: list[Any] = []
            while self.peek().kind != "]":
                items.append(self.parse_add())
                if not self.match(","):
                    break
            self.expect("]", "expected ']' after list")
            return ListLit(items, open_tok.line)
        raise ParseError(tok.line, f"unexpected token '{tok.kind}'")


def parse_program(code: str) -> list[Stmt]:
    """Parse a Chisel program string into a list of AST statements."""
    if not isinstance(code, str):
        raise ParseError(1, "code must be a string")
    return _Parser(_tokenize(code)).parse_program()


def format_expr(node: Any) -> str:
    """Format an expression AST node into a concise canonical string."""
    if isinstance(node, Literal):
        return repr(node.value)
    if isinstance(node, Name):
        return node.id
    if isinstance(node, ListLit):
        return "[" + ", ".join(format_expr(x) for x in node.items) + "]"
    if isinstance(node, TupleLit):
        inner = ", ".join(format_expr(x) for x in node.items)
        if len(node.items) == 1:
            inner += ","
        return "(" + inner + ")"
    if isinstance(node, UnaryOp):
        return f"({node.op}{format_expr(node.operand)})"
    if isinstance(node, Attr):
        return f"{format_expr(node.obj)}.{node.name}"
    if isinstance(node, Index):
        return f"{format_expr(node.obj)}[{format_expr(node.idx)}]"
    if isinstance(node, Call):
        parts = [format_expr(a) for a in node.args]
        parts.extend(f"{k}={format_expr(v)}" for k, v in node.kwargs)
        return f"{format_expr(node.func)}({', '.join(parts)})"
    if isinstance(node, Pipe):
        return f"Pipe({format_expr(node.left)}, {format_expr(node.right)})"
    if isinstance(node, BinOp):
        return f"BinOp({node.op}, {format_expr(node.left)}, {format_expr(node.right)})"
    raise TypeError(f"Unknown AST node: {type(node).__name__}")


def format_ast(stmts: list[Stmt]) -> str:
    """Format parsed statements into a compact line-by-line AST summary."""
    lines: list[str] = []
    for stmt in stmts:
        if isinstance(stmt, Assign):
            lines.append(f"{stmt.name} = {format_expr(stmt.expr)}")
        elif isinstance(stmt, ExprStmt):
            lines.append(format_expr(stmt.expr))
        else:
            raise TypeError(f"Unknown statement: {type(stmt).__name__}")
    return "\n".join(lines)
