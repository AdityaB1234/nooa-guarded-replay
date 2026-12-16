
import ast
from ..format_executor import IneligibleTrace,build_tree
from ..legacy.input_lineage_v2 import Analyzer,Unsupported,Value
from ..strategy import GuardedReplayStrategy

POLICY="float_to_integer_guard_v2"
FLOAT_ORIGIN="<floating_point_origin>"


def contains_float(value):
    if type(value) is float:
        return True
    if type(value) is list:
        return any(contains_float(item) for item in value)
    if type(value) is dict:
        return any(contains_float(item) for item in value.values())
    return False


class PrecisionAnalyzer(Analyzer):
    def __init__(self):
        super().__init__()
        self.hazards={}

    def expression(self,node,env,control):
        result=super().expression(node,env,control)
        explicit_float=(isinstance(node,ast.Constant) and type(node.value) is float)
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name):
            if node.func.id=="float":
                explicit_float=True
            elif node.func.id=="int" and FLOAT_ORIGIN in result.deps:
                self.hazards[node.lineno]={"kind":"float_to_integer_conversion","line":node.lineno,
                                          "expression":ast.unparse(node)}
        if explicit_float:
            result=Value(result.deps|{FLOAT_ORIGIN},borrowed_input=result.borrowed_input)
        return result


def inspect_numeric_precision(cells,arguments):
    result={"policy":POLICY,"admitted":False,"findings":[]}
    try:
        analyzer=PrecisionAnalyzer()
        tree=build_tree(cells)
        env={name:Value(frozenset({name}|({FLOAT_ORIGIN} if contains_float(value) else set())),borrowed_input=True)
             for name,value in arguments.items()}
        analyzer.block(tree.body[0].body,env)
        result["findings"]=list(analyzer.hazards.values())
        result["admitted"]=not result["findings"]
    except (Unsupported,IneligibleTrace,ValueError,SyntaxError,RecursionError) as exc:
        result["findings"]=[{"kind":"unsupported_numeric_analysis","reason":str(exc)}]
    return result


class PrecisionGuardedReplayStrategy(GuardedReplayStrategy):
    def __init__(self, cache, **kwargs):
        kwargs.setdefault("numeric_guidance", True)
        super().__init__(cache, **kwargs)
