
import ast
import builtins


MODULES = {"re", "datetime", "decimal", "math", "json"}
ATTRIBUTES = {
    "search", "match", "fullmatch", "findall", "finditer", "sub", "compile", "escape",
    "group", "groups", "groupdict", "I", "IGNORECASE", "M", "MULTILINE",
    "get", "keys", "values", "items", "append", "extend", "add", "update", "setdefault", "insert",
    "lower", "upper", "casefold",
    "strip", "lstrip", "rstrip", "split", "rsplit", "splitlines", "replace", "join",
    "startswith", "endswith", "isdigit", "isdecimal", "index", "find", "rfind",
    "partition", "rpartition", "removeprefix", "removesuffix", "count", "rindex", "zfill",
    "datetime", "date", "strptime", "strftime", "fromisoformat", "isoformat",
    "year", "month", "day", "toordinal", "Decimal", "quantize", "to_integral_value",
    "ROUND_HALF_UP", "ROUND_HALF_EVEN", "floor", "ceil", "isclose", "isfinite", "loads", "dumps",
}
SAFE_BUILTINS = {name: getattr(builtins, name) for name in (
    "sum", "len", "min", "max", "abs", "print", "str", "int", "float", "bool",
    "list", "dict", "tuple", "set", "enumerate", "zip", "range", "sorted", "reversed",
    "isinstance", "round", "next", "any", "all", "Exception", "ValueError", "TypeError",
    "KeyError", "AssertionError", "map", "filter", "format", "divmod",
)}


class IneligibleTrace(ValueError):
    pass


def terminal_print_source(cells):
    if not cells or any(not isinstance(cell, str) for cell in cells):
        return cells, None
    tree = ast.parse("\n".join(cells))
    if any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "return_result"
           for node in ast.walk(tree)):
        return cells, "return_result"
    candidates = []
    for index, node in enumerate(tree.body):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if len(targets) != 1 or not isinstance(targets[0], ast.Name):
            continue
        name = targets[0].id
        if any(isinstance(later, ast.Expr) and isinstance(later.value, ast.Call)
               and isinstance(later.value.func, ast.Name) and later.value.func.id == "print"
               and any(isinstance(item, ast.Name) and item.id == name for item in ast.walk(later.value))
               for later in tree.body[index + 1:]):
            if any(isinstance(item, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and
                   any(isinstance(target, ast.Name) and target.id == name for target in
                       (item.targets if isinstance(item, ast.Assign) else [item.target]))
                   for item in tree.body[index + 1:]):
                return cells, None
            candidates.append(name)
    if len(candidates) != 1:
        return cells, None
    tree.body.append(ast.Expr(ast.Call(ast.Name("return_result", ast.Load()),
                                      [ast.Name(candidates[0], ast.Load())], [])))
    return [ast.unparse(tree)], "terminal_print"


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    runtime_modules = MODULES | {"time", "_strptime"}
    if level or name not in runtime_modules or any(item.startswith("_") for item in (fromlist or ())):
        raise ImportError("Module is outside the computational replay subset")
    return builtins.__import__(name, globals, locals, fromlist, level)


def build_tree_with_extraction(cells: list[str]):
    if not cells or any(not isinstance(cell, str) or not cell.strip() for cell in cells):
        raise IneligibleTrace("No executable model cells")
    try:
        cells, extraction = terminal_print_source(cells)
        tree = ast.parse("\n".join(cells))
    except SyntaxError as exc:
        raise IneligibleTrace("Captured code is not syntactically complete") from exc
    if not tree.body:
        raise IneligibleTrace("Captured code is empty")
    returns = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
               and isinstance(node.func, ast.Name) and node.func.id == "return_result"]
    if extraction is None or not returns or any(len(node.args) != 1 or node.keywords for node in returns):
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
            raise IneligibleTrace(f"Only imports from {', '.join(sorted(MODULES))} are supported")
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
    result = ast.fix_missing_locations(ast.Module(body=[wrapped], type_ignores=[]))
    return result, extraction


def build_tree(cells: list[str]):
    return build_tree_with_extraction(cells)[0]

