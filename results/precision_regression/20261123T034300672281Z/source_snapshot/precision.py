"""Conservative numeric conversion guard developed after the v2 stress run.

Reject floating-point lineage reaching int(), including literals, aliases,
helpers, loops, and float-containing inputs. This trades coverage for avoiding
one important numerical hazard. It does not prove arithmetic/task correctness.
"""

import ast
import hashlib
from pathlib import Path
import time

from .format_executor import IneligibleTrace,build_tree
from .program_cache import digest
from .provenance import Analyzer,Unsupported,Value
from .strategy import GuardedReplayStrategy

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
    """GuardedReplayStrategy with an additional conservative numeric guard.

    Legitimate truncation algorithms can be rejected. Normal NOOA still runs;
    this policy avoids reusing a risky candidate rather than changing its math.
    """
    async def strategy_instructions(self,runtime):
        instructions=await super().strategy_instructions(runtime)
        return instructions+"\n\nNumerical precision for reusable programs: When the task requires exact integer results from decimal-string inputs, use integer arithmetic or decimal.Decimal throughout the conversion and accumulation. Do not convert those decimal strings through float or use floating-point scale factors before int(). Use the current input parameters and submit return_result from Python. Follow the task contract for other numerical semantics.\n"

    def _identity(self,runtime,call,guard):
        return digest({"base":super()._identity(runtime,call,guard),"numeric_policy":POLICY,
                       "numeric_source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})

    async def _replay(self,cells,arguments):
        start=time.perf_counter()
        decision=inspect_numeric_precision(cells,arguments)
        if not decision["admitted"]:
            return {"ok":False,"actual":None,"error_type":"NumericPrecisionGuardRejected",
                    "numeric_admission":decision,"seconds":time.perf_counter()-start}
        return await super()._replay(cells,arguments)
