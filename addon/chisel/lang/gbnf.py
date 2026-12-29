"""GBNF grammar for constrained decoding of Chisel DSL with local LLMs."""

from __future__ import annotations

CHISEL_GBNF = r"""
root        ::= stmt (nl stmt)* nl?
stmt        ::= ws? (comment | assign | expr)? ws?
comment     ::= "#" [^\n]*
assign      ::= ident ws? "=" ws? expr
expr        ::= term (ws? ("+" | "-" | "&") ws? term)*
term        ::= factor (ws? ("*" | "/") ws? factor)*
factor      ::= pipe_chain
pipe_chain  ::= unary (ws? "|" ws? call_or_ident)*
unary       ::= ("+" | "-") ws? unary | postfix
postfix     ::= primary ( "." ident | "[" ws? expr ws? "]" | "(" ws? arglist? ws? ")" )*
call_or_ident ::= ident ( "(" ws? arglist? ws? ")" )?
primary     ::= number | string | "True" | "False" | "None" | list | tuple | "(" ws? expr ws? ")" | ident
list        ::= "[" ws? (expr (ws? "," ws? expr)* ws? ","?)? ws? "]"
tuple       ::= "(" ws? expr ws? "," ws? (expr (ws? "," ws? expr)* ws? ","?)? ws? ")"
arglist     ::= arg (ws? "," ws? arg)* ws? ","?
arg         ::= ident ws? "=" ws? expr | expr
ident       ::= [A-Za-z_] [A-Za-z0-9_]*
number      ::= [0-9]+ ("." [0-9]+)? | "." [0-9]+
string      ::= "'" ([^'\\] | "\\" .)* "'" | "\"" ([^"\\] | "\\" .)* "\""
ws          ::= [ \t]+
nl          ::= "\r"? "\n"
""".strip() + "\n"
