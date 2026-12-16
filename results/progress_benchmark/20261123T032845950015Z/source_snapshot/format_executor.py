"""Offline workers for computational cells using a few standard libraries.

This prototype execution subset is not a general Python security sandbox.
Eligibility is separate from whether a program applies to a new input.
"""

import ast
import builtins
import contextlib
import copy
import io
import multiprocessing
import time


MODULES = {"re", "datetime", "decimal", "math"}
ATTRIBUTES = {
    "search", "match", "fullmatch", "findall", "finditer", "sub", "compile", "escape",
    "group", "groups", "groupdict", "I", "IGNORECASE", "M", "MULTILINE",
    "get", "keys", "values", "items", "append", "extend", "lower", "upper", "casefold",
    "strip", "lstrip", "rstrip", "split", "rsplit", "splitlines", "replace", "join",
    "startswith", "endswith", "isdigit", "isdecimal", "index", "find", "rfind",
    "partition", "rpartition", "removeprefix", "removesuffix", "count", "rindex", "zfill",
    "datetime", "date", "strptime", "strftime", "fromisoformat", "isoformat",
    "year", "month", "day", "toordinal", "Decimal", "quantize", "to_integral_value",
    "ROUND_HALF_UP", "ROUND_HALF_EVEN", "floor", "ceil", "isclose", "isfinite",
}
SAFE_BUILTINS = {name: getattr(builtins, name) for name in (
    "sum", "len", "min", "max", "abs", "print", "str", "int", "float", "bool",
    "list", "dict", "tuple", "set", "enumerate", "zip", "range", "sorted", "reversed",
    "isinstance", "round", "next", "any", "all", "Exception", "ValueError", "TypeError",
    "KeyError", "AssertionError", "map", "filter", "format", "divmod",
)}


class IneligibleTrace(ValueError):
    pass


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    # datetime's C methods import these helpers through the caller's builtins.
    # Source-level imports remain limited to MODULES by build_tree().
    runtime_modules = MODULES | {"time", "_strptime"}
    if level or name not in runtime_modules or any(item.startswith("_") for item in (fromlist or ())):
        raise ImportError("Module is outside the computational replay subset")
    return builtins.__import__(name, globals, locals, fromlist, level)


def build_tree(cells: list[str]) -> ast.Module:
    if not cells or any(not isinstance(cell, str) or not cell.strip() for cell in cells):
        raise IneligibleTrace("No executable model cells")
    try:
        tree = ast.parse("\n".join(cells))
    except SyntaxError as exc:
        raise IneligibleTrace("Captured code is not syntactically complete") from exc
    if not tree.body:
        raise IneligibleTrace("Captured code is empty")
    returns = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
               and isinstance(node.func, ast.Name) and node.func.id == "return_result"]
    if not returns or any(len(node.args) != 1 or node.keywords for node in returns):
        raise IneligibleTrace("Need return_result(expression) statements in captured Python")
    blocked = (ast.ClassDef, ast.Global, ast.Nonlocal, ast.With, ast.AsyncWith,
               ast.AsyncFunctionDef, ast.Await, ast.AsyncFor, ast.Yield, ast.YieldFrom,
               ast.While, ast.Delete)
    for node in ast.walk(tree):
        if isinstance(node, blocked):
            raise IneligibleTrace(f"Unsupported construct: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise IneligibleTrace("Dunder names are unsupported")
        if isinstance(node, ast.Attribute) and node.attr not in ATTRIBUTES:
            raise IneligibleTrace(f"Unsupported attribute: {node.attr}")
        if isinstance(node, ast.Import) and any(alias.name not in MODULES for alias in node.names):
            raise IneligibleTrace("Only re, datetime, decimal, and math imports are supported")
        if isinstance(node, ast.ImportFrom) and (node.level or node.module not in MODULES or
                                               any(alias.name.startswith("_") or alias.name == "*" for alias in node.names)):
            raise IneligibleTrace("Unsupported from-import")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in (
            "open", "exec", "eval", "compile", "getattr", "setattr", "globals", "locals", "input",
        ):
            raise IneligibleTrace("External or dynamic execution is unsupported")
    class ReturnAdapter(ast.NodeTransformer):
        def __init__(self):
            self.converted = 0

        def visit_FunctionDef(self, node):
            if any(isinstance(item, ast.Name) and item.id == "return_result" for item in ast.walk(node)):
                raise IneligibleTrace("return_result inside a helper function is unsupported")
            return node

        def visit_Expr(self, node):
            if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == "return_result":
                self.converted += 1
                return ast.copy_location(ast.Return(node.value.args[0]), node)
            return self.generic_visit(node)

    adapter = ReturnAdapter()
    tree = adapter.visit(tree)
    if adapter.converted != len(returns):
        raise IneligibleTrace("return_result must be a standalone statement")
    wrapped = ast.FunctionDef(name="cached_program", args=ast.arguments(
        posonlyargs=[], args=[ast.arg(arg="value")], vararg=None, kwonlyargs=[],
        kw_defaults=[], kwarg=None, defaults=[]), body=tree.body, decorator_list=[])
    return ast.fix_missing_locations(ast.Module(body=[wrapped], type_ignores=[]))


def compile_cells(cells: list[str]):
    namespace = {"__builtins__": {**SAFE_BUILTINS, "__import__": _import}}
    exec(compile(build_tree(cells), "<captured-computational-cells>", "exec"), namespace)
    return namespace["cached_program"]


def _worker(cells, value, connection):
    result = {"actual": None, "error_type": None, "error_message": None,
              "execution_seconds": None, "stdout": "", "stderr": ""}
    stdout, stderr = io.StringIO(), io.StringIO()
    try:
        program = compile_cells(cells)
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            start = time.perf_counter()
            try:
                actual = program(value)
            finally:
                result["execution_seconds"] = time.perf_counter() - start
        if type(actual) is int:
            result["actual"] = actual
        else:
            result["error_type"] = "ReturnTypeError"
            result["error_message"] = f"Expected int; received {type(actual).__name__}"
    except Exception as exc:
        result["error_type"], result["error_message"] = type(exc).__name__, str(exc)
    finally:
        result["stdout"], result["stderr"] = stdout.getvalue()[:20000], stderr.getvalue()[:20000]
        connection.send(result)
        connection.close()


def replay_cells(cells: list[str], value, timeout: float = 5.0) -> dict:
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    worker = context.Process(target=_worker, args=(cells, copy.deepcopy(value), sender))
    start = time.perf_counter()
    try:
        worker.start()
        sender.close()
        if receiver.poll(timeout):
            try:
                result = receiver.recv()
            except EOFError:
                result = {"actual": None, "error_type": "WorkerExited", "error_message": "No result"}
        else:
            result = {"actual": None, "error_type": "ReplayTimeout", "error_message": "Worker timeout"}
    finally:
        if worker.pid is not None:
            worker.join(timeout=0.1)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=1)
            if worker.is_alive():
                worker.kill()
                worker.join()
        receiver.close()
        sender.close()
    result["end_to_end_seconds"] = time.perf_counter() - start
    return result
