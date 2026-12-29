"""Chisel pipe modeling language package."""

from .parse import (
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
    Stmt,
    TupleLit,
    UnaryOp,
    format_ast,
    format_expr,
    parse_program,
)

__all__ = [
    "Assign",
    "Attr",
    "BinOp",
    "Call",
    "ExprStmt",
    "Index",
    "ListLit",
    "Literal",
    "Name",
    "ParseError",
    "Pipe",
    "Stmt",
    "TupleLit",
    "UnaryOp",
    "format_ast",
    "format_expr",
    "parse_program",
]

try:
    import bpy as _bpy  # noqa: F401
except ImportError:
    _bpy = None

if _bpy is not None:
    from .eval import EvalResult, eval_program
    from .runtime import ChiselError, EvalError, GeometryError, SelectorError

    __all__.extend(
        [
            "ChiselError",
            "EvalError",
            "EvalResult",
            "GeometryError",
            "SelectorError",
            "eval_program",
        ]
    )
