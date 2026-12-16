"""Input lineage for a deliberately bounded, pure computational Python subset.

This is a reuse admission heuristic, not a proof of task semantics. In
particular, dependence is field-insensitive and includes control dependence.
Unsupported constructs fail closed; they can still run through normal NOOA.

input_lineage_v3 (after the v2 benchmark) adds two conservative rules:
- an exception handler may not introduce a value that lacks lineage from the
  required inputs (v2 let such a constant merge with the try-body's lineage);
- with numeric=True, floating-point values (float() calls, float literals,
  true division of non-Decimal values, float-containing inputs) may not reach
  int(), round(), floor(), ceil() or trunc().
Pre-run review fixes (Dec 13): a value set before a try and left unchanged by a
fall-through handler counts as a handler value (literal None excepted, since it
cannot pass strict int validation); append/extend inside handlers is checked; the
Decimal marker is cleared by calls that never return a Decimal; from-imported
callables stay callable after branch/loop merges; assert is analyzed; a loop whose
lineage does not settle fails closed. A handler that raises or returns supplies no
value after the try. Known limits (may-lineage cannot express them): a None default
later turned into a constant (`result or 0`) bypasses the None exemption, and a
pre-loop constant kept because every iteration's handler fires (e.g. `d=0; for fmt
in F: try: d=parse(value,fmt) except ValueError: continue`) is still admitted.
The frozen v2 policy is kept in legacy/input_lineage_v2.py.
"""

import ast
import copy
import hashlib
from dataclasses import dataclass, field

from .format_executor import ATTRIBUTES, SAFE_BUILTINS, IneligibleTrace, build_tree

POLICY = "input_lineage_v3"
FLOAT_ORIGIN = "<floating_point_origin>"
DECIMAL_ORIGIN = "<decimal_origin>"
PSEUDO_DEPENDENCIES = frozenset({FLOAT_ORIGIN, DECIMAL_ORIGIN})
INTEGER_CONVERSIONS = frozenset({"int", "round", "floor", "ceil", "trunc"})
# Calls whose result is never a Decimal: they end Decimal provenance.
LOOP_ITERATION_LIMIT = 64
NON_DECIMAL_RESULTS = INTEGER_CONVERSIONS | {"float", "str", "len", "format", "repr", "bool"}


@dataclass
class Value:
    deps: frozenset[str] = field(default_factory=frozenset)
    imported_callable: bool = False
    borrowed_input: bool = False
    none_literal: bool = False  # exactly the constant None; combine() clears it


def combine(*values):
    return Value(frozenset().union(*(value.deps for value in values)),
                 borrowed_input=any(value.borrowed_input for value in values))


def contains_float(value):
    if type(value) is float:
        return True
    if type(value) is list:
        return any(contains_float(item) for item in value)
    if type(value) is dict:
        return any(contains_float(item) for item in value.values())
    return False


class Unsupported(ValueError):
    pass


class Analyzer:
    def __init__(self, required=frozenset(), numeric=True):
        self.functions = {}
        self.active = set()
        self.returns = []
        self.required = frozenset(required)
        self.numeric = numeric
        self.handler_depth = 0
        self.imported_names = {}
        self.findings = {}

    def finding(self, kind, node, **details):
        self.findings.setdefault((kind, node.lineno), {"kind": kind, "line": node.lineno, **details})

    def check_handler_value(self, value, node):
        # A handler value must carry required-input lineage itself; merging it
        # with the try-body would otherwise hide an input-independent fallback.
        if self.handler_depth and self.required and not self.required <= value.deps:
            self.finding("input_independent_exception_value", node, expression=ast.unparse(node)[:200])

    def check_fall_through_handler(self, before, normal, handler, node):
        """A handler that leaves a try-assigned name at its pre-try value supplies that value."""
        if not self.required:
            return
        for name, value in normal.items():
            if name not in before or name not in handler:
                continue
            if value.deps == before[name].deps:
                continue
            kept = handler[name]
            if kept.deps == before[name].deps and not kept.none_literal and not self.required <= kept.deps:
                self.finding("input_independent_exception_value", node, expression=f"{name} keeps its pre-try value")

    def call_name(self, node, env):
        if isinstance(node.func, ast.Name):
            name = node.func.id
            return self.imported_names.get(name, name) if name in env else name
        if isinstance(node.func, ast.Attribute):
            return node.func.attr
        return None

    def expression(self, node, env, control):
        result = self._expression(node, env, control)
        if not self.numeric:
            return result
        origin = None
        if isinstance(node, ast.Constant) and type(node.value) is float:
            origin = FLOAT_ORIGIN
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) and DECIMAL_ORIGIN not in result.deps:
            origin = FLOAT_ORIGIN
        elif isinstance(node, ast.Call):
            name = self.call_name(node, env)
            if name == "float":
                origin = FLOAT_ORIGIN
            elif name == "Decimal":
                origin = DECIMAL_ORIGIN
            elif name in INTEGER_CONVERSIONS and FLOAT_ORIGIN in result.deps:
                self.finding("float_to_integer_conversion", node, expression=ast.unparse(node)[:200])
            if name in NON_DECIMAL_RESULTS and DECIMAL_ORIGIN in result.deps:
                result = Value(result.deps - {DECIMAL_ORIGIN}, imported_callable=result.imported_callable,
                               borrowed_input=result.borrowed_input)
        if origin is not None:
            result = Value(result.deps | {origin}, imported_callable=result.imported_callable,
                           borrowed_input=result.borrowed_input)
        return result

    def _expression(self, node, env, control):
        if node is None or isinstance(node, ast.Constant):
            return Value(none_literal=node is not None and node.value is None)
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
                    self.check_handler_value(combine(*args, *kwargs.values(), Value(control)), node)
                    receiver.deps = result.deps
                    receiver.none_literal = False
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
            # A from-imported callable (e.g. Decimal) stays callable on every path.
            env[name].imported_callable = all(value.imported_callable for value in values)

    def block(self, statements, env, control=frozenset()):
        """Analyze statements; returns True when the path ends in return or raise."""
        for node in statements:
            if isinstance(node, ast.Assign):
                value = self.expression(node.value, env, control)
                # Preserve alias identity when no additional control was introduced.
                if control:
                    value = combine(value, Value(control))
                self.check_handler_value(value, node)
                for target in node.targets:
                    self.assign(target, value, env)
            elif isinstance(node, ast.AnnAssign):
                value = combine(self.expression(node.value, env, control), Value(control))
                self.check_handler_value(value, node)
                self.assign(node.target, value, env)
            elif isinstance(node, ast.AugAssign):
                value = combine(self.expression(node.target, env, control),
                                self.expression(node.value, env, control), Value(control))
                self.check_handler_value(value, node)
                self.assign(node.target, value, env)
            elif isinstance(node, ast.Expr):
                self.expression(node.value, env, control)
            elif isinstance(node, ast.Return):
                result = combine(self.expression(node.value, env, control), Value(control))
                self.check_handler_value(result, node)
                self.returns.append((node.lineno, result.deps, result.borrowed_input))
                return True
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
                # Finite monotone input-dependency lattice: iterate until stable. Each
                # changing pass adds a dependency to some name, so a fixed bound suffices
                # for real programs; hitting it fails closed rather than admitting.
                # Findings and returns come from the final, stable pass only: lineage only
                # grows between passes, so the stable pass over-approximates every earlier one.
                saved_findings, saved_returns = dict(self.findings), list(self.returns)
                numeric_findings = {}
                for _ in range(LOOP_ITERATION_LIMIT):
                    numeric_findings.update((key, value) for key, value in self.findings.items()
                                            if key[0] == "float_to_integer_conversion")
                    self.findings, self.returns = dict(saved_findings), list(saved_returns)
                    before = {key: value.deps for key, value in env.items()}
                    local = copy.deepcopy(env)
                    self.assign(node.target, iterable, local)
                    self.block(node.body, local, control | iterable.deps)
                    self.merge(env, original, local)
                    if before == {key: value.deps for key, value in env.items()}:
                        break
                else:
                    raise Unsupported("Loop lineage did not converge")
                # Float findings from any pass stand: a value can become Decimal only on later passes.
                self.findings.update(numeric_findings)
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
                    self.imported_names[alias.asname or alias.name] = alias.name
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
                    self.handler_depth += 1
                    try:
                        terminated = self.block(handler.body, local, control)
                    finally:
                        self.handler_depth -= 1
                    if terminated:
                        continue  # a handler that raises or returns supplies no value after the try
                    self.check_fall_through_handler(env, normal, local, handler)
                    branches.append(local)
                self.merge(env, *branches)
            elif isinstance(node, ast.Raise):
                if node.cause is not None:
                    raise Unsupported("Chained exception")
                self.expression(node.exc, env, control)
                return True
            elif isinstance(node, (ast.Break, ast.Continue)):
                return
            elif isinstance(node, ast.Pass):
                pass
            elif isinstance(node, ast.Assert):
                # Like `if not test: raise`: no binding changes; findings in test/msg still count.
                self.expression(node.test, env, control)
                self.expression(node.msg, env, control)
            else:
                raise Unsupported(f"Statement: {type(node).__name__}")


def analyze(cells: list[str], arguments: list[str], required_inputs=None, *, numeric=True, float_inputs=()) -> dict:
    """Admission decision. float_inputs names arguments whose current values contain floats."""
    source = "\n".join(x if isinstance(x, str) else "<invalid>" for x in cells)
    # surrogatepass: a lone surrogate in captured text must not raise before the try block.
    encoded = source.encode("utf-8", "surrogatepass")
    result = {"policy": POLICY, "admitted": False, "source_sha256": hashlib.sha256(encoded).hexdigest(),
              "arguments": list(arguments), "required_inputs": list(arguments if required_inputs is None else required_inputs),
              "numeric_guard": numeric, "returns": [], "findings": []}
    try:
        if not arguments or len(set(arguments)) != len(arguments) or any(not x.isidentifier() for x in arguments):
            raise Unsupported("Need unique named inputs")
        required = set(result["required_inputs"])
        if not required or not required <= set(arguments):
            raise Unsupported("Required inputs must be a nonempty subset of arguments")
        if len(encoded) > 100_000:
            raise Unsupported("Source size limit")
        tree = build_tree(cells)
        analyzer = Analyzer(required, numeric)
        floats = set(float_inputs) if numeric else set()
        analyzer.block(tree.body[0].body, {name: Value(frozenset({name} | ({FLOAT_ORIGIN} if name in floats else set())),
                                                       borrowed_input=True) for name in arguments})
        result["returns"] = [{"line": line, "depends_on": sorted(deps - PSEUDO_DEPENDENCIES), "borrows_input": borrowed}
                             for line, deps, borrowed in analyzer.returns]
        result["findings"].extend(analyzer.findings.values())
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
