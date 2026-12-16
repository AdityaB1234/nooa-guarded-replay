import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock,patch

from nooa import Agent,strategy
from nooa.config import CodeActConfig
from nooa.strategies import CodeActStrategy
from nooa.unifiedllm import CompletionClient,LLMResponse
from nooa.llm_types import ToolCall

from nooa_guarded_replay.legacy.old_precision import inspect_numeric_precision,PrecisionGuardedReplayStrategy
from nooa_guarded_replay.program_cache import ProgramCache
from nooa_guarded_replay.legacy.input_lineage_v2 import analyze as analyze_v2
from nooa_guarded_replay.provenance import analyze


class PrecisionTests(unittest.TestCase):
    def admitted(self,code,value='65.017'):
        return inspect_numeric_precision([code],{"value":value})['admitted']

    def test_direct_float_truncation_is_rejected(self):
        self.assertFalse(self.admitted("return_result(int(float(value)*1000))"))

    def test_alias_chain_is_rejected(self):
        self.assertFalse(self.admitted("x=float(value)\ny=x*1000\nreturn_result(int(y))"))

    def test_helper_return_is_tracked(self):
        self.assertFalse(self.admitted("def f(x):\n return float(x)*1000\nreturn_result(int(f(value)))"))

    def test_literal_float_in_computation_is_tracked(self):
        self.assertFalse(self.admitted("return_result(int(value*1000.0))",65))

    def test_float_containing_inputs_are_tracked(self):
        self.assertFalse(self.admitted("return_result(int(value[0]*1000))",[65.017]))

    def test_loop_accumulator_is_tracked(self):
        code="total=0\nfor x in value:\n total+=float(x)\nreturn_result(int(total*1000))"
        self.assertFalse(self.admitted(code,['65.017']*5))

    def test_decimal_and_integer_arithmetic_are_allowed(self):
        self.assertTrue(self.admitted("from decimal import Decimal\nreturn_result(int(Decimal(value)*1000))"))
        self.assertTrue(self.admitted("return_result(value*1000)",65))

    def test_float_output_is_not_an_integer_conversion_hazard(self):
        self.assertTrue(self.admitted("return_result(float(value)/10)"))

    def test_rounding_is_still_conservatively_rejected(self):
        self.assertFalse(self.admitted("return_result(int(round(float(value)*1000)))"))

    def test_legitimate_truncation_can_lose_coverage(self):
        self.assertFalse(self.admitted("return_result(int(float(value)))",'65.7'))

    def test_nonconversion_wrong_algorithm_is_out_of_scope(self):
        self.assertTrue(self.admitted("return_result(value*999)",65))


class V3NumericGuardTests(unittest.TestCase):
    def admitted(self,code,**kwargs):
        return analyze([code],["value"],**kwargs)['admitted']

    def test_true_division_reaching_int_is_rejected(self):
        self.assertFalse(self.admitted("return_result(int(int(value)*1000/10))"))

    def test_floor_ceil_and_round_of_floats_are_rejected(self):
        for code in ("import math\nreturn_result(math.floor(sum(float(x)*1000 for x in value)))",
                     "from math import ceil\nreturn_result(ceil(float(value)*1000))",
                     "return_result(round(float(value)*1000))"):
            with self.subTest(code=code):
                self.assertFalse(self.admitted(code))

    def test_float_inputs_are_tracked(self):
        self.assertFalse(self.admitted("return_result(int(value[0]*1000))",float_inputs=["value"]))
        self.assertTrue(self.admitted("return_result(int(value[0]*1000))"))

    def test_decimal_and_integer_arithmetic_are_still_admitted(self):
        self.assertTrue(self.admitted("from decimal import Decimal\nreturn_result(int(Decimal(value)/Decimal(10)))"))
        self.assertTrue(self.admitted("return_result(int(value)*1000)"))
        self.assertTrue(self.admitted("return_result(int(value)//10)"))

    def test_decimal_callable_survives_loops_and_branches(self):
        loop=("from decimal import Decimal\nfactors={'mm':1,'cm':10,'m':1000}\ntotal=0\n"
              "for r in value:\n total+=int(Decimal(r['amount'])*factors[r['unit']])\nreturn_result(total)")
        branch=("from decimal import Decimal\nif value:\n x=Decimal(value[0]['amount'])\nelse:\n x=Decimal(0)\n"
                "return_result(int(Decimal(len(value))+x))")
        for code in (loop,branch):
            with self.subTest(code=code):
                self.assertTrue(self.admitted(code))
        self.assertFalse(analyze_v2([loop],["value"])['admitted'])  

    def test_assert_is_analyzed_not_unsupported(self):
        self.assertTrue(self.admitted("from decimal import Decimal\nx=Decimal(value)\nassert x>=0, 'negative'\nreturn_result(int(x*1000))"))
        self.assertFalse(self.admitted("assert int(float(value)*1000)>=0\nreturn_result(int(value))"))

    def test_decimal_marker_ends_at_non_decimal_results(self):
        code=("import decimal\ntotal_mm=0\nfor r in value:\n total_mm+=int(decimal.Decimal(r['amount'])*1000)\n"
              "total_m=total_mm/1000\nreturn_result(int(total_m*1000))")
        self.assertFalse(self.admitted(code))
        self.assertTrue(self.admitted("from decimal import Decimal\nreturn_result(int(Decimal(value)/Decimal(1000)*1000))"))

    def test_non_converging_loop_fails_closed_or_flags(self):
        shift=("a=0\nb=0\nc=0\nd=0\nfor r in value:\n d=int(c*1000)\n c=b\n b=a\n a=float(r)\n"
               "return_result(d+len(value))")
        self.assertFalse(self.admitted(shift))

    def test_numeric_guard_can_be_disabled_for_ablation(self):
        self.assertTrue(self.admitted("return_result(int(float(value)*1000))",numeric=False))

    def test_frozen_v2_check_is_unchanged(self):
        self.assertTrue(inspect_numeric_precision(["return_result(int(int(value)*1000/10))"],{"value":"65"})['admitted'])


class PrecisionIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_rejected_candidate_falls_back_then_exact_candidate_reuses(self):
        with tempfile.TemporaryDirectory() as temp:
            policy=PrecisionGuardedReplayStrategy(ProgramCache(Path(temp)/'cache.sqlite'),namespace='precision-regression-v1',pure=True,
                fallback=CodeActStrategy(config=CodeActConfig(max_iterations=3,max_retries=1,max_tokens=1000,temperature=0)))
            class Length(Agent):
                @strategy(policy)
                async def mm(self,value:str)->int:
                    """Convert decimal-string meters to exact integer millimeters using Python."""
                    ...
            llm=CompletionClient("openai/offline-test",api_key="offline-not-a-real-key",api_base="http://127.0.0.1:9/v1")
            def response(code,i):
                return LLMResponse(parts=(ToolCall(id=f'call-{i}',name='execute_python',arguments=json.dumps({'code':code})),),finish_reason='tool_calls')
            responses=[response('return_result(int(float(value)*1000))',1),
                       response('from decimal import Decimal\nreturn_result(int(Decimal(value)*1000))',2)]
            with patch.object(llm,'acall',AsyncMock(side_effect=responses)) as api:
                self.assertEqual(await Length(llm=llm).mm('1.0'),1000)
                self.assertFalse(policy.events[-1].get('stored'))
                self.assertEqual(await Length(llm=llm).mm('65.017'),65017)
                self.assertTrue(policy.events[-1].get('stored'))
                self.assertEqual(await Length(llm=llm).mm('2.0'),2000)
                self.assertEqual(policy.events[-1]['route'],'replay')
                self.assertEqual(api.await_count,2)


if __name__=='__main__':
    unittest.main()
