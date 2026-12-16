"""Conservative v1 rule for admitting captured code to the cache.

Reject direct literal assignments to the original input argument. This is a
targeted rule, not a proof of input dependence or general program correctness.
"""

import ast
import hashlib


POLICY = "literal_argument_overwrite_v1"


def inspect_admission(cells: list[str], argument: str = "value") -> dict:
    source = "\n".join(cell if isinstance(cell, str) else "<non-string-cell>" for cell in cells)
    findings = []
    if not cells or any(not isinstance(cell, str) or not cell.strip() for cell in cells):
        return {"policy": POLICY, "admitted": False, "argument": argument,
                "findings": [{"kind": "missing_source"}],
                "source_sha256": hashlib.sha256(source.encode()).hexdigest()}
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {"policy": POLICY, "admitted": False, "argument": argument,
                "findings": [{"kind": "unparseable_source"}],
                "source_sha256": hashlib.sha256(source.encode()).hexdigest()}

    class LiteralWrites(ast.NodeVisitor):
        # An inner function's argument named value has its own scope. Following
        # argument provenance across helper calls is explicitly future work.
        def visit_FunctionDef(self, node):
            return

        def visit_AsyncFunctionDef(self, node):
            return

        def visit_Lambda(self, node):
            return

        def visit_ClassDef(self, node):
            return

        def check(self, node, targets, expression):
            binds_input = any(isinstance(target, ast.Name) and target.id == argument for target in targets)
            if not binds_input or expression is None:
                return
            try:
                ast.literal_eval(expression)
            except (ValueError, TypeError, SyntaxError):
                return
            findings.append({"kind": "literal_argument_overwrite", "line": node.lineno,
                             "argument": argument,
                             "statement": ast.get_source_segment(source, node)})

        def visit_Assign(self, node):
            self.check(node, node.targets, node.value)
            self.generic_visit(node)

        def visit_AnnAssign(self, node):
            self.check(node, [node.target], node.value)
            self.generic_visit(node)

        def visit_NamedExpr(self, node):
            self.check(node, [node.target], node.value)
            self.generic_visit(node)

    LiteralWrites().visit(tree)
    return {"policy": POLICY, "admitted": not findings, "argument": argument,
            "findings": findings, "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "meaning_of_admitted": "Not rejected by this narrow rule; not proven correct or input-dependent"}
