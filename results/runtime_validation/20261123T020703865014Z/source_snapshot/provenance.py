"""Input lineage for a deliberately bounded, pure computational Python subset.

This is a reuse admission heuristic, not a proof of task semantics. In
particular, dependence is field-insensitive and includes control dependence.
Unsupported constructs fail closed; they can still run through normal NOOA.
"""

import ast
import copy
import hashlib
from dataclasses import dataclass, field

from .format_executor import ATTRIBUTES, SAFE_BUILTINS, IneligibleTrace, build_tree

POLICY = "input_lineage_v2"


@dataclass
class Value:
    deps: frozenset[str] = field(default_factory=frozenset)
    imported_callable: bool = False
    borrowed_input: bool = False


def combine(*values):
    return Value(frozenset().union(*(value.deps for value in values)),
                 borrowed_input=any(value.borrowed_input for value in values))


class Unsupported(ValueError):
    pass


class Analyzer:
    def __init__(self):
        self.functions = {}
        self.active = set()
        self.returns = []

    def expression(self, node, env, control):
        if node is None or isinstance(node, ast.Constant):
            return Value()
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            raise Unsupported(f"Unbound or external name: {node.id}")
        if isinstance(node, ast.Attribute):
            return self.expression(node.value, env, control)
        if isinstance(node, ast.Subscript):
            return combine(self.expression(node.value, env, control), self.expression(node.slice, env, control))
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return combine(*(self.expression(x, env, control) for x in node.elts))
        if isinstance(node, ast.Dict):
            if any(key is None for key in node.keys):
                raise Unsupported("Dictionary expansion")
            return combine(*(self.expression(x, env, control) for x in [*node.keys, *node.values]))
        if isinstance(node, (ast.BinOp, ast.BoolOp, ast.UnaryOp, ast.Compare, ast.Slice, ast.JoinedStr, ast.FormattedValue)):
            return combine(*(self.expression(x, env, control) for x in ast.iter_child_nodes(node)
                             if isinstance(x, ast.expr) or isinstance(x, ast.Slice)))
        if isinstance(node, ast.IfExp):
            return combine(*(self.expression(x, env, control) for x in (node.test, node.body, node.orelse)))
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            local = dict(env)
            dependencies = Value(control)
            for generator in node.generators:
                if generator.is_async:
                    raise Unsupported("Async comprehension")
                item = self.expression(generator.iter, local, control)
                self.assign(generator.target, item, local)
                dependencies = combine(dependencies, item, *(self.expression(x, local, control) for x in generator.ifs))
            parts = (node.key, node.value) if isinstance(node, ast.DictComp) else (node.elt,)
            return combine(dependencies, *(self.expression(x, local, control) for x in parts))
        if isinstance(node, ast.Call):
            args = [self.expression(x, env, control) for x in node.args]
            kwargs = {x.arg: self.expression(x.value, env, control) for x in node.keywords}
            if None in kwargs or any(isinstance(x, ast.Starred) for x in node.args):
                raise Unsupported("Expanded call arguments")
            if isinstance(node.func, ast.Name):
                name = node.func.id
                if name in self.functions:
                    return self.helper(name, args, kwargs, env, control)
                if name in env:
                    if env[name].imported_callable:
                        return combine(*args, *kwargs.values())
                    raise Unsupported(f"Calling an aliased or input callable: {name}")
                if name not in SAFE_BUILTINS:
                    raise Unsupported(f"Unknown call: {name}")
                # map/filter callbacks and callable aliases require higher-order analysis.
                if name in {"map", "filter"}:
                    raise Unsupported("Higher-order call")
                return combine(*args, *kwargs.values())
            if isinstance(node.func, ast.Attribute):
                receiver = self.expression(node.func.value, env, control)
                result = combine(receiver, *args, *kwargs.values(), Value(control))
                if node.func.attr in {"append", "extend"}:
                    # Alias bindings share Values, so a local container mutation
                    # also updates its aliases. Nested container mutation is rejected.
                    if not isinstance(node.func.value, ast.Name):
                        raise Unsupported("Nested container mutation")
                    if receiver.borrowed_input:
                        raise Unsupported("Mutation of an input-derived container")
                    receiver.deps = result.deps
                return result
            raise Unsupported("Dynamic callable")
        raise Unsupported(f"Expression: {type(node).__name__}")

    def assign(self, target, value, env):
        if isinstance(target, ast.Name):
            if target.id in self.functions or target.id in SAFE_BUILTINS or target.id == "return_result":
                raise Unsupported("Rebinding a function or builtin")
            env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            for item in target.elts:
                self.assign(item, Value(value.deps, borrowed_input=value.borrowed_input), env)
        else:
            raise Unsupported("Assignment through a container or attribute")

    def helper(self, name, args, kwargs, env, control):
        if name in self.active:
            raise Unsupported("Recursive helper")
        node = self.functions[name]
        parameters = [x.arg for x in node.args.args]
        if len(args) > len(parameters) or set(kwargs) - set(parameters) or set(parameters[:len(args)]) & set(kwargs):
            raise Unsupported("Invalid helper arguments")
        local = dict(env)
        bindings = dict(zip(parameters, args)) | kwargs
        if set(bindings) != set(parameters):
            raise Unsupported("Missing helper arguments")
        local.update(bindings)
        self.active.add(name)
        outer_returns, self.returns = self.returns, []
        try:
            self.block(node.body, local, control)
            result = combine(*(Value(deps, borrowed_input=borrowed) for _, deps, borrowed in self.returns))
        finally:
            self.active.remove(name)
            self.returns = outer_returns
        return result

    def merge(self, env, *branches):
        # Union every feasible path, including a zero-iteration loop path.
        for name in set().union(*(set(branch) for branch in branches)):
            values = [branch[name] for branch in branches if name in branch]
            env[name] = combine(*values)

    def block(self, statements, env, control=frozenset()):
        for node in statements:
            if isinstance(node, ast.Assign):
                value = self.expression(node.value, env, control)
                # Preserve alias identity when no additional control was introduced.
                if control:
                    value = combine(value, Value(control))
                for target in node.targets:
                    self.assign(target, value, env)
            elif isinstance(node, ast.AnnAssign):
                self.assign(node.target, combine(self.expression(node.value, env, control), Value(control)), env)
            elif isinstance(node, ast.AugAssign):
                self.assign(node.target, combine(self.expression(node.target, env, control),
                                                self.expression(node.value, env, control), Value(control)), env)
            elif isinstance(node, ast.Expr):
                self.expression(node.value, env, control)
            elif isinstance(node, ast.Return):
                result = combine(self.expression(node.value, env, control), Value(control))
                self.returns.append((node.lineno, result.deps, result.borrowed_input))
                return
            elif isinstance(node, ast.If):
                condition = self.expression(node.test, env, control)
                left, right = copy.deepcopy(env), copy.deepcopy(env)
                branch_control = control | condition.deps
                self.block(node.body, left, branch_control)
                self.block(node.orelse, right, branch_control)
                self.merge(env, left, right)
            elif isinstance(node, ast.For):
                iterable = self.expression(node.iter, env, control)
                original = copy.deepcopy(env)
                # Finite monotone input-dependency lattice. Iterate until stable.
                limit = len(set().union(*(x.deps for x in env.values()))) + 2
                for _ in range(limit):
                    before = {key: value.deps for key, value in env.items()}
                    local = copy.deepcopy(env)
                    self.assign(node.target, iterable, local)
                    self.block(node.body, local, control | iterable.deps)
                    self.merge(env, original, local)
                    if before == {key: value.deps for key, value in env.items()}:
                        break
                self.block(node.orelse, env, control)
            elif isinstance(node, ast.FunctionDef):
                if self.active or node.name in self.functions or node.name in env or node.name in SAFE_BUILTINS:
                    raise Unsupported("Nested, shadowed or redefined helper")
                if (node.decorator_list or node.args.defaults or node.args.kw_defaults or node.args.kwonlyargs
                        or node.args.posonlyargs or node.args.vararg or node.args.kwarg):
                    raise Unsupported("Complex helper signature")
                self.functions[node.name] = node
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    env[alias.asname or alias.name] = Value()
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    env[alias.asname or alias.name] = Value(imported_callable=alias.name in ATTRIBUTES)
            elif isinstance(node, ast.Try):
                if node.finalbody:
                    raise Unsupported("try/finally")
                normal = copy.deepcopy(env)
                self.block(node.body, normal, control)
                self.block(node.orelse, normal, control)
                branches = [normal]
                for handler in node.handlers:
                    if not isinstance(handler.type, ast.Name) or handler.type.id not in {"ValueError", "TypeError", "KeyError", "Exception"}:
                        raise Unsupported("Complex exception handler")
                    local = copy.deepcopy(env)
                    if handler.name:
                        raise Unsupported("Bound exception object")
                    # A constant handler result is conservatively rejected: it
                    # does not inherit speculative exception-control lineage.
                    self.block(handler.body, local, control)
                    branches.append(local)
                self.merge(env, *branches)
            elif isinstance(node, ast.Raise):
                if node.cause is not None:
                    raise Unsupported("Chained exception")
                self.expression(node.exc, env, control)
                return
            elif isinstance(node, (ast.Break, ast.Continue)):
                return
            elif isinstance(node, ast.Pass):
                pass
            else:
                raise Unsupported(f"Statement: {type(node).__name__}")


def analyze(cells: list[str], arguments: list[str], required_inputs=None) -> dict:
    source = "\n".join(x if isinstance(x, str) else "<invalid>" for x in cells)
    result = {"policy": POLICY, "admitted": False, "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
              "arguments": list(arguments), "required_inputs": list(arguments if required_inputs is None else required_inputs),
              "returns": [], "findings": []}
    try:
        if not arguments or len(set(arguments)) != len(arguments) or any(not x.isidentifier() for x in arguments):
            raise Unsupported("Need unique named inputs")
        required = set(result["required_inputs"])
        if not required or not required <= set(arguments):
            raise Unsupported("Required inputs must be a nonempty subset of arguments")
        if len(source.encode()) > 100_000:
            raise Unsupported("Source size limit")
        tree = build_tree(cells)
        analyzer = Analyzer()
        analyzer.block(tree.body[0].body, {name: Value(frozenset({name}), borrowed_input=True) for name in arguments})
        result["returns"] = [{"line": line, "depends_on": sorted(deps), "borrows_input": borrowed}
                             for line, deps, borrowed in analyzer.returns]
        if not analyzer.returns:
            raise Unsupported("No analyzable return")
        for line, deps, _ in analyzer.returns:
            if not required <= deps:
                result["findings"].append({"kind": "missing_input_lineage", "line": line,
                                           "missing": sorted(required - deps)})
        result["admitted"] = not result["findings"]
    except (Unsupported, IneligibleTrace, SyntaxError, RecursionError, ValueError) as exc:
        result["findings"].append({"kind": "unsupported", "reason": str(exc)})
    return result
