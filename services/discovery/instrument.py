"""One proposed instrument and the rules its code must obey before it is ever run. Owner: aryan.

An instrument is a name, a one-line description, a hypothesis in plain words, the outcome it is about, and
code that defines

    def instrument(swing, watch, sound=None) -> float

with numpy (numpy.fft and numpy.linalg included) and math only. The two-argument form
`def instrument(swing, watch)` is accepted as well. check_code reads the code without running it and refuses
anything that could reach a file, the network, another module, or keep a memory from one swing to the next
(a memory would let a function count hits, which is a clock in disguise).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Any

from coach.analysis import MAX_CODE_CHARS, code_hash
from discovery.errors import InstrumentRefused, ToolInputError
from model.data import OUTCOMES

ALLOWED_MODULES = ("numpy", "numpy.fft", "numpy.linalg", "math")
ALLOWED_FROM_NUMPY = ("fft", "linalg")
DENIED_NAMES = frozenset({
    "open", "eval", "exec", "compile", "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir",
    "input", "breakpoint", "help", "exit", "quit", "memoryview", "type", "object", "super", "classmethod",
    "staticmethod", "property", "id", "hash", "print", "bytearray", "bytes",
})
DENIED_ATTRS = frozenset({
    # numpy's ways to a file, to another module, to shared state or to chance
    "load", "save", "savez", "savez_compressed", "loadtxt", "savetxt", "genfromtxt", "fromfile", "tofile",
    "memmap", "DataSource", "fromregex", "open_memmap", "lib", "testing", "ctypeslib", "ctypes", "f2py",
    "distutils", "random", "core", "compat", "os", "sys", "subprocess", "socket", "builtins", "dump", "dumps",
    "loads", "open", "show_config", "show_runtime", "info", "source", "lookfor", "get_include", "test",
    "seterr", "seterrcall", "setbufsize", "set_printoptions", "base", "data", "setflags", "format",
    "format_map", "tostring", "frombuffer", "fromstring", "getbuffer", "view_init", "typing", "exceptions",
    # the way from a generator, coroutine or traceback to a frame, and from a frame to its caller's names
    "with_traceback",
})
# Frame, code and traceback attributes: a generator expression's gi_frame leads to f_back, f_globals and
# f_locals of whatever called the instrument, so every attribute with these prefixes is refused.
DENIED_ATTR_PREFIXES = ("_", "gi_", "cr_", "ag_", "f_", "tb_", "co_")
_REFUSED_NODES = {
    ast.Global: "global", ast.Nonlocal: "nonlocal", ast.ClassDef: "class", ast.AsyncFunctionDef: "async def",
    ast.Await: "await", ast.Yield: "yield", ast.YieldFrom: "yield from", ast.With: "with",
    ast.AsyncWith: "async with", ast.AsyncFor: "async for", ast.Delete: "del",
}


@dataclass(frozen=True)
class Instrument:
    """One proposal, exactly as it is logged."""
    name: str
    description: str
    hypothesis: str
    outcome: str
    code: str

    @property
    def code_hash(self) -> str:
        return code_hash(self.code)

    def as_record(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "hypothesis": self.hypothesis,
                "outcome": self.outcome, "code": self.code, "code_hash": self.code_hash}


def make_instrument(name: Any, description: Any, hypothesis: Any, outcome: Any, code: Any) -> Instrument:
    """Check the fields a proposal must have and build the record. Bad fields are the caller's mistake and
    are not logged. Bad CODE is logged: a refused instrument is still a proposal."""
    def line(value: Any, what: str, limit: int) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ToolInputError(f"{what} is missing: give it as plain text")
        text = " ".join(value.split())
        if len(text) > limit:
            raise ToolInputError(f"{what} has {len(text)} characters; the limit is {limit}")
        return text

    if outcome not in OUTCOMES:
        raise ToolInputError(f"outcome must be one of {', '.join(OUTCOMES)}; got {outcome!r}")
    if not isinstance(code, str) or not code.strip():
        raise ToolInputError("code is missing: send the text of `def instrument(swing, watch, sound=None)`")
    if len(code) > MAX_CODE_CHARS:
        raise ToolInputError(f"the code has {len(code)} characters; the limit is {MAX_CODE_CHARS}")
    return Instrument(name=line(name, "name", 80), description=line(description, "description", 300),
                      hypothesis=line(hypothesis, "hypothesis", 600), outcome=str(outcome), code=code)


def _is_constant(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float, bool, str, type(None)))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _is_constant(node.operand)
    if isinstance(node, ast.Tuple):
        return all(_is_constant(e) for e in node.elts)
    if isinstance(node, ast.BinOp):
        return _is_constant(node.left) and _is_constant(node.right)
    return False


def _check_import(node: ast.AST) -> None:
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name not in ALLOWED_MODULES:
                raise InstrumentRefused(f"import {alias.name} is not allowed: an instrument has numpy and math only")
    elif isinstance(node, ast.ImportFrom):
        ok = node.level == 0 and (
            (node.module == "numpy" and all(a.name in ALLOWED_FROM_NUMPY for a in node.names))
            or (node.module == "math" and all(not a.name.startswith("_") and a.name != "*" for a in node.names)))
        if not ok:
            raise InstrumentRefused(f"from {node.module} import ... is not allowed: an instrument has numpy "
                                    "(with numpy.fft and numpy.linalg) and math only")


def check_code(code: str) -> None:
    """Refuse (InstrumentRefused, with the reason) code that breaks a sandbox rule. Runs nothing."""
    if not isinstance(code, str) or not code.strip():
        raise InstrumentRefused("the code is empty")
    if len(code) > MAX_CODE_CHARS:
        raise InstrumentRefused(f"the code has {len(code)} characters; the limit is {MAX_CODE_CHARS}")
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise InstrumentRefused(f"the code does not parse: {exc}") from None
    found = None
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, ast.FunctionDef):
            found = node if node.name == "instrument" else found
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        if isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) for t in node.targets) \
                and _is_constant(node.value):
            continue
        raise InstrumentRefused(f"line {node.lineno}: outside functions only imports, functions and constants "
                                "are allowed, so nothing can be remembered from one swing to the next")
    if found is None:
        raise InstrumentRefused("the code must define `def instrument(swing, watch, sound=None)`")
    args = found.args
    n_args = len(args.args)
    if args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs or n_args not in (2, 3) \
            or len(args.defaults) != n_args - 2:
        raise InstrumentRefused("the signature must be `def instrument(swing, watch, sound=None)` "
                                "(or `def instrument(swing, watch)`)")
    stack: list[ast.AST] = [tree]
    while stack:
        node = stack.pop()
        stack.extend(ast.iter_child_nodes(node))
        kind = type(node)
        if kind is ast.Name:
            if node.id.startswith("__") or node.id in DENIED_NAMES:
                raise InstrumentRefused(f"line {node.lineno}: `{node.id}` is not available in an instrument")
        elif kind is ast.Attribute:
            if node.attr.startswith(DENIED_ATTR_PREFIXES) or node.attr in DENIED_ATTRS:
                raise InstrumentRefused(f"line {node.lineno}: `.{node.attr}` is not available in an instrument")
            if type(node.ctx) is not ast.Load:
                raise InstrumentRefused(f"line {node.lineno}: an instrument may not set attributes")
        elif kind in _REFUSED_NODES:
            raise InstrumentRefused(f"line {node.lineno}: `{_REFUSED_NODES[kind]}` is not allowed in an instrument")
        elif kind in (ast.Import, ast.ImportFrom):
            _check_import(node)
        elif kind in (ast.FunctionDef, ast.Lambda):
            defaults = list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
            if not all(_is_constant(d) for d in defaults):
                raise InstrumentRefused(f"line {node.lineno}: a default value must be a plain constant")
            if kind is ast.FunctionDef and node.decorator_list:
                raise InstrumentRefused(f"line {node.lineno}: decorators are not allowed")
        elif kind is ast.arg and node.arg.startswith("__"):
            raise InstrumentRefused(f"line {node.lineno}: `{node.arg}` is not a usable name")
