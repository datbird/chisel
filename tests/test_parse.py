"""Unit tests for the Chisel AST-subset recursive-descent parser."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ADDON_DIR = Path(__file__).resolve().parents[1] / "addon"
if str(ADDON_DIR) not in sys.path:
    sys.path.insert(0, str(ADDON_DIR))

from chisel.lang.parse import (  # noqa: E402
    Assign,
    Attr,
    BinOp,
    Call,
    ExprStmt,
    Index,
    ListLit,
    Literal,
    Name,
    ParseError,
    Pipe,
    TupleLit,
    UnaryOp,
    format_ast,
    parse_program,
)


def test_pipe_binds_tighter_than_boolean_difference_right():
    stmts = parse_program("table - box(0.2, 0.2, 1) | at(table.center)")
    assert len(stmts) == 1
    stmt = stmts[0]
    assert isinstance(stmt, ExprStmt)
    expr = stmt.expr
    assert isinstance(expr, BinOp)
    assert expr.op == "-"
    assert isinstance(expr.left, Name) and expr.left.id == "table"
    assert isinstance(expr.right, Pipe)
    assert isinstance(expr.right.left, Call)
    assert expr.right.left.func == Name("box", 1)
    assert isinstance(expr.right.right, Call)
    assert expr.right.right.func == Name("at", 1)
    assert expr.right.right.args == [Attr(Name("table", 1), "center", 1)]


def test_pipe_binds_tighter_than_boolean_difference_left():
    stmts = parse_program("box(4,2,0.4) | at(z=0.5) - cyl(r=0.5,h=1)")
    assert len(stmts) == 1
    expr = stmts[0].expr
    assert isinstance(expr, BinOp)
    assert expr.op == "-"
    assert isinstance(expr.left, Pipe)
    assert isinstance(expr.left.left, Call) and expr.left.left.func == Name("box", 1)
    assert isinstance(expr.left.right, Call) and expr.left.right.func == Name("at", 1)
    assert isinstance(expr.right, Call) and expr.right.func == Name("cyl", 1)


def test_operator_precedence_chain():
    stmts = parse_program("a + b | op1 | op2 & c * 2 | op3")
    expr = stmts[0].expr
    # Left-associative +, -, & at lowest; * / above + - &; | above * /.
    assert isinstance(expr, BinOp) and expr.op == "&"
    assert isinstance(expr.left, BinOp) and expr.left.op == "+"
    assert isinstance(expr.left.left, Name) and expr.left.left.id == "a"
    assert isinstance(expr.left.right, Pipe)
    assert isinstance(expr.left.right.left, Pipe)
    assert isinstance(expr.right, BinOp) and expr.right.op == "*"
    assert isinstance(expr.right.right, Pipe)


def test_unary_operators_and_postfix_chaining():
    stmts = parse_program(
        "p = faces(normal=+z)\n"
        "q = -x\n"
        "r = -0.5\n"
        "c = table.bottom.corners[0]\n"
    )
    assert len(stmts) == 4
    assert isinstance(stmts[0], Assign) and stmts[0].name == "p"
    call = stmts[0].expr
    assert isinstance(call, Call)
    assert call.kwargs == [("normal", UnaryOp("+", Name("z", 1), 1))]
    assert stmts[1].expr == UnaryOp("-", Name("x", 2), 2)
    assert stmts[2].expr == UnaryOp("-", Literal(0.5, 3), 3)
    assert stmts[3].expr == Index(
        Attr(Attr(Name("table", 4), "bottom", 4), "corners", 4),
        Literal(0, 4),
        4,
    )


def test_multiline_and_comments_and_line_numbers():
    code = """
# Build a table
table = box(
    1.2,
    0.8,
    0.05,
) | bevel(vertical, 0.02)

pts = [
    (0, 0),
    (1.0, .5),
    (1e-2, 2.0),
]
"""
    stmts = parse_program(code)
    assert len(stmts) == 2
    assert isinstance(stmts[0], Assign)
    assert stmts[0].name == "table"
    assert stmts[0].line == 3
    assert isinstance(stmts[1], Assign)
    assert stmts[1].name == "pts"
    assert stmts[1].line == 9
    assert isinstance(stmts[1].expr, ListLit)
    assert len(stmts[1].expr.items) == 3
    assert isinstance(stmts[1].expr.items[0], TupleLit)
    assert format_ast(stmts).startswith("table = Pipe(")


def test_literals_strings_bools_none():
    stmts = parse_program("a = 'hi'\nb = \"x\\ny\"\nc = (True, False, None, (1,))")
    assert stmts[0].expr == Literal("hi", 1)
    assert stmts[1].expr == Literal("x\ny", 2)
    tup = stmts[2].expr
    assert isinstance(tup, TupleLit)
    assert tup.items[:3] == [Literal(True, 3), Literal(False, 3), Literal(None, 3)]
    assert isinstance(tup.items[3], TupleLit) and len(tup.items[3].items) == 1


@pytest.mark.parametrize(
    "bad_code",
    [
        "import os",
        "from sys import exit",
        "def f():\n  pass",
        "class X:\n  pass",
        "for i in range(3):\n  pass",
        "while True:\n  pass",
        "if True:\n  x = 1",
        "try:\n  x = 1",
        "with open('x') as f:\n  pass",
        "f = lambda x: x",
        "return 1",
        "yield 1",
        "exec('1')",
        "eval('1')",
        "global x",
        "nonlocal x",
        "del x",
        "assert True",
        "raise ValueError()",
    ],
)
def test_rejects_reserved_keywords(bad_code):
    with pytest.raises(ParseError) as exc_info:
        parse_program(bad_code)
    assert exc_info.value.line == 1


@pytest.mark.parametrize(
    "bad_code",
    [
        "x = box(1,1,1).__class__",
        "x = table._hidden",
        "__import__('os')",
        "__builtins__",
    ],
)
def test_rejects_private_and_dunder_access(bad_code):
    with pytest.raises(ParseError):
        parse_program(bad_code)


def test_error_reports_correct_line_and_rejects_bad_syntax():
    with pytest.raises(ParseError) as exc_info:
        parse_program("a = 1\nb = 2\nimport math\n")
    assert exc_info.value.line == 3

    for bad in [
        "box(1, 2",
        "box(1, 2))",
        "box(x=1, 2)",
        "box(x=1, x=2)",
        "a == b",
        "a ** 2",
        "s = 'unclosed",
    ]:
        with pytest.raises(ParseError):
            parse_program(bad)
